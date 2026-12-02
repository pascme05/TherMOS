#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         fitFoster
# Date:         01.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
This function fits the Foster networks from Nin losses to one temperature rise (output-error fit on any loss profiles
and any time grid):

    ΔT(t) = Σ_i Σ_k R_ik · h(t; τ_ik, P_i),      h: response of one RC pair with R = 1 K/W to P_i (simFoster)

The response is linear in the resistances R and nonlinear in the time constants τ. The fit therefore works in steps:

1) Spectrum start: R is solved on a dense log grid of τ (10 per decade from 0.5·Δt_min to 3·t_end, non-negative
   least squares with a small ridge term). The peaks of this time-constant spectrum give the K start values of τ.
2) Variable projection: only the ordered log time constants are optimised,
       ln τ_1 = v_1,   ln τ_k = ln τ_(k-1) + ln(1.2) + exp(v_k)   →   τ_1 < τ_2 < … < τ_K by construction (at
       least a factor 1.2 apart, so two pairs cannot merge into a cancelling pair R, -R with almost equal τ),
   and for every candidate τ the resistances are the linear least-squares solution (R ≥ 0, or bounded
   |R| ≤ 100·R_scale if negative resistances are allowed).
3) Multi-start: the spectrum start, a log-spaced start and random log-uniform starts; the start with the smallest
   validation error is kept.

Every residual sample is weighted with w_i ∝ Δln(t_i) (its share of the logarithmic time axis) if the time grid is
not uniform or the profile is a loss step (wLog = 2, auto) or always (wLog = 1). Then the short time constants of a
curve from µs to ks are fitted as well as the long ones.

If selected resistances depend on one or two operating parameters x (fitFosterDep) the dependent pairs follow
R_k(x) = R0_k·f(x; b) and τ_k(x) = τ0_k·f(x; b) with f = Π_v f_v(x_v; b_v) (constant capacitance C_k = τ0_k/R0_k,
see calcDep). The start values of R0 and b come from a regression of ln R of every training profile on its mean x
(two variables: both together and each one alone, the best refined start is kept); the law is only fitted if the
training profiles span enough independent operating points (rank check), strongly correlated variables are reported.

Inputs:     1) prof:    list of profiles {'t': (Nt), 'P': (Nt x Nin), 'y': (Nt), 'x': (Nt x V) or None}
            2) K:       number of RC pairs per input
            3) opt:     options {'neg', 'wLog', 'nStart', 'iterMax', 'val' (validation profiles or None)}
Outputs:    1) fit:     {'R': (Nin x K), 'tau': (Nin x K), 'cost', 'rmse', 'success', 'msg'}

V1.1: 02.12.2026, Pascal Schirmer
- Resistances that depend on two operating parameters (product law), rank check of the operating points
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.numeric.simFoster import simFoster, isUniform
from src.py.general.calcDep import depFacN, depNum, depNb, depNorm, LAWS

# ==============================================================================
# External
# ==============================================================================
import numpy as np
from scipy.optimize import least_squares, nnls, lsq_linear


#######################################################################################################################
# Additional Functions
#######################################################################################################################
# ==============================================================================
# Weights and Scales
# ==============================================================================
def _isStep(P):
    P = np.atleast_2d(np.asarray(P, dtype=float).T).T
    if len(P) < 3:
        return True
    return bool(np.max(np.abs(np.diff(P[1:], axis=0))) <= 1e-9 * max(np.max(np.abs(P)), 1e-300))


def weights(t, P, mode):
    """Square root of the residual weights of one profile (mean weight 1)."""
    t = np.asarray(t, dtype=float)
    if mode == 0 or (mode == 2 and isUniform(t) and not _isStep(P)) or len(t) < 3:
        return np.ones(len(t))
    tt = t - t[0]
    dt = np.diff(tt)
    t0 = np.min(dt[dt > 0]) if np.any(dt > 0) else 1.0
    w = np.gradient(np.log(tt + t0))
    w = np.maximum(w, 1e-12)
    return np.sqrt(w / np.mean(w))


def _range(prof):
    dt = np.concatenate([np.diff(p['t']) for p in prof])
    dtMin = float(np.min(dt[dt > 0])) if np.any(dt > 0) else 1.0
    tEnd = float(max(p['t'][-1] - p['t'][0] for p in prof))
    return dtMin, max(tEnd, 10 * dtMin)


def _Rscale(prof):
    r = [np.max(np.abs(p['y'])) / max(np.max(np.abs(np.sum(np.atleast_2d(p['P'].T).T, axis=1))), 1e-12)
         for p in prof]
    return float(max(max(r), 1e-12))


# ==============================================================================
# Linear Part
# ==============================================================================
def _design(prof, tau, w):
    """Weighted regressors A (Ntot x Nin·K) and target b for the time constants tau (Nin x K)."""
    A, b = [], []
    for p, s in zip(prof, w):
        cols = [simFoster(np.ones(tau.shape[1]), tau[i], p['P'][:, i], p['t'])[1] for i in range(0, tau.shape[0])]
        A.append(np.concatenate(cols, axis=1) * s[:, None])
        b.append(p['y'] * s)
    return np.concatenate(A, axis=0), np.concatenate(b)


def _solveR(A, b, neg, Rmax, ridge=1e-10):
    n = A.shape[1]
    lam = np.sqrt(ridge * max(np.trace(A.T @ A) / max(n, 1), 1e-300))
    Aa = np.vstack([A, lam * np.eye(n)])
    ba = np.r_[b, np.zeros(n)]
    if neg == 0:
        return nnls(Aa, ba, maxiter=50 * n)[0]
    return lsq_linear(Aa, ba, bounds=(-Rmax, Rmax), method='bvls').x


# ==============================================================================
# Parametrisation (ordered time constants)
# ==============================================================================
GAP = np.log(1.2)                                                       # minimum ratio τ_k/τ_(k-1) = 1.2


def tau2v(tau):
    lt = np.log(np.sort(tau, axis=1))
    v = np.empty_like(lt)
    v[:, 0] = lt[:, 0]
    v[:, 1:] = np.log(np.maximum(np.diff(lt, axis=1) - GAP, 1e-3))
    return v


def v2tau(v):
    lt = np.cumsum(np.c_[v[:, 0:1], GAP + np.exp(v[:, 1:])], axis=1)
    return np.exp(lt)


# ==============================================================================
# Start Values
# ==============================================================================
def _peaks(s, lg, K):
    """Centroids (ln τ) of the K largest peaks of the spectrum s over the grid lg; gaps are filled log-uniformly."""
    s = np.convolve(np.r_[s[0], s, s[-1]], [0.25, 0.5, 0.25], mode='valid')
    cand = []
    if np.max(s) > 0:
        mins = [0] + [i for i in range(1, len(s) - 1) if s[i] <= s[i - 1] and s[i] <= s[i + 1]] + [len(s) - 1]
        for a, e in zip(mins[0:-1], mins[1:]):
            m = np.sum(s[a:e + 1])
            if m > 1e-6 * np.sum(s):
                cand.append((m, np.sum(s[a:e + 1] * lg[a:e + 1]) / m))
    cand = [c for _, c in sorted(cand, reverse=True)][0:K]
    while len(cand) < K:
        d = np.min(np.abs(lg[:, None] - np.array(cand)[None, :]), axis=1) if len(cand) > 0 else -np.abs(lg - lg.mean())
        cand.append(lg[int(np.argmax(d))])
    return np.sort(np.array(cand))


def _spectrum(prof, w, Nin, K, dtMin, tEnd):
    lg = np.log(np.logspace(np.log10(0.5 * dtMin), np.log10(3 * tEnd),
                            int(np.clip(10 * np.log10(6 * tEnd / dtMin), 20, 120))))
    tau = np.repeat(np.exp(lg)[None, :], Nin, axis=0)
    A, b = _design(prof, tau, w)
    s = _solveR(A, b, 0, np.inf, ridge=1e-6).reshape(Nin, len(lg))
    return np.exp(np.vstack([_peaks(s[i], lg, K) for i in range(0, Nin)]))


# ==============================================================================
# Checks
# ==============================================================================
def checks(R, tau, dtMin, tEnd, name=''):
    for i in range(0, tau.shape[0]):
        pre = "WARN: %s input %d: " % (name, i + 1)
        if np.any(tau[i] < dtMin):
            print(pre + "τ = %.3g s is shorter than the smallest time step (%.3g s), it is not resolved by the data"
                  % (np.min(tau[i]), dtMin))
        if np.any(tau[i] > 3 * tEnd):
            print(pre + "τ = %.3g s is longer than 3x the profile length (%.3g s), the steady state is not reached"
                  % (np.max(tau[i]), tEnd))
        if tau.shape[1] > 1 and np.any(tau[i, 1:] / tau[i, 0:-1] < 1.21):
            print(pre + "two time constants at the minimum spacing (factor 1.2): with Rth >= 0 a smaller order K is "
                  "sufficient, with negative Rth the pair (R, -R) forms a delayed rise")
        Rs = np.sum(np.abs(R[i]))
        if Rs > 0 and np.any(np.abs(R[i]) < 1e-6 * Rs):
            print(pre + "%d RC pair(s) with R ≈ 0 are not needed, a smaller order K is sufficient"
                  % int(np.sum(np.abs(R[i]) < 1e-6 * Rs)))


#######################################################################################################################
# Main Functions
#######################################################################################################################
def fitFoster(prof, K, opt):
    ###################################################################################################################
    # Initialisation
    ###################################################################################################################
    neg = int(opt.get('neg', 0))
    wLog = int(opt.get('wLog', 2))
    nStart = max(int(opt.get('nStart', 5)), 1)
    iterMax = int(opt.get('iterMax', 2000))
    val = opt.get('val') or None
    Nin = prof[0]['P'].shape[1]
    dtMin, tEnd = _range(prof)
    Rmax = 100 * _Rscale(prof)
    w = [weights(p['t'], p['P'], wLog) for p in prof]
    wVl = [weights(p['t'], p['P'], wLog) for p in val] if val is not None else None
    lo, hi = np.log(0.1 * dtMin), np.log(10 * tEnd)

    ###################################################################################################################
    # Calculation
    ###################################################################################################################
    # ==============================================================================
    # Start Values
    # ==============================================================================
    starts = [_spectrum(prof, w, Nin, K, dtMin, tEnd)]
    if nStart > 1:
        starts.append(np.repeat(np.logspace(np.log10(dtMin), np.log10(tEnd), K)[None, :], Nin, axis=0))
    rng = np.random.default_rng(0)
    for _ in range(2, nStart):
        starts.append(np.exp(np.sort(rng.uniform(np.log(dtMin), np.log(tEnd), (Nin, K)), axis=1)))

    # ==============================================================================
    # Variable Projection
    # ==============================================================================
    lb = np.c_[np.full((Nin, 1), lo), np.full((Nin, K - 1), np.log(1e-3))].ravel()
    ub = np.c_[np.full((Nin, 1), hi), np.full((Nin, K - 1), np.log(hi - lo + 1))].ravel()

    def res(v):
        tau = v2tau(v.reshape(Nin, K))
        A, b = _design(prof, tau, w)
        return A @ _solveR(A, b, neg, Rmax) - b

    best = None
    for n, t0 in enumerate(starts):
        v0 = np.clip(tau2v(np.clip(t0, np.exp(lo), np.exp(hi))).ravel(), lb + 1e-9, ub - 1e-9)
        sol = least_squares(res, v0, bounds=(lb, ub), method='trf', x_scale='jac', max_nfev=iterMax,
                            ftol=1e-10, xtol=1e-10)
        tau = v2tau(sol.x.reshape(Nin, K))
        A, b = _design(prof, tau, w)
        R = _solveR(A, b, neg, Rmax).reshape(Nin, K)
        if val is not None:
            Av, bv = _design(val, tau, wVl)
            e = float(np.sum((Av @ R.ravel() - bv) ** 2))
        else:
            e = float(np.sum(sol.fun ** 2))
        if best is None or e < best['err']:
            best = {'R': R, 'tau': tau, 'err': e, 'cost': float(np.sum(sol.fun ** 2)), 'success': bool(sol.success),
                    'msg': sol.message, 'start': n, 'nfev': sol.nfev}

    ###################################################################################################################
    # Post-Processing
    ###################################################################################################################
    yAll = np.concatenate([np.sum([simFoster(best['R'][i], best['tau'][i], p['P'][:, i], p['t'])[0]
                                   for i in range(0, Nin)], axis=0) - p['y'] for p in prof])
    best['rmse'] = float(np.sqrt(np.mean(yAll ** 2)))
    best['dtMin'], best['tEnd'] = dtMin, tEnd

    ###################################################################################################################
    # Return
    ###################################################################################################################
    return best


def _depFeat(xm, dep):
    """Regressors (E x (1 + nb)) of ln R vs. the mean values xm (E x V) of the profiles (start values of the law)."""
    cols = [np.ones(len(xm))]
    for v, law in enumerate(dep['law']):
        if law == 2:
            cols.append(np.log(np.maximum(xm[:, v], 1e-12) / max(abs(dep['x0'][v]), 1e-12)))
        else:
            d = xm[:, v] - dep['x0'][v]
            cols += [d, d ** 2] if law == 3 else [d]
    return np.stack(cols, axis=1)


def _depStart(r, xm, dep, F, use=None):
    """
    Start values R0 and b (nb) of one resistance from the per-profile resistances r (E); use: index of the only
    variable used (the coefficients of the other variable start at 0) or None (all variables).
    """
    law = dep['law']
    if len(law) == 1 and law[0] != 2:                                       # one variable: polynomial in R (exact)
        nb = depNum(law[0])
        c = np.polyfit(xm[:, 0] - dep['x0'][0], r, nb)[::-1]
        R0 = max(c[0], 1e-12)
        return R0, c[1:nb + 1] / R0
    pos = np.cumsum([1] + [depNum(v) for v in law])                         # first column of every variable in F
    cols = [0] + [c for v in range(0, len(law)) if use is None or v == use for c in range(pos[v], pos[v + 1])]
    c = np.zeros(F.shape[1])
    c[cols] = np.linalg.lstsq(F[:, cols], np.log(r), rcond=None)[0]         # ln R = ln R0 + sum ln f_v (1st order)
    b = []
    for v in range(0, len(law)):
        a = pos[v]
        b += [c[a], c[a + 1] + c[a] ** 2 / 2] if law[v] == 3 else [c[a]]
    return float(np.exp(c[0])), np.array(b)


def fitFosterDep(prof, fit, dep, opt):
    ###################################################################################################################
    # Initialisation
    ###################################################################################################################
    neg = int(opt.get('neg', 0))
    wLog = int(opt.get('wLog', 2))
    iterMax = int(opt.get('iterMax', 2000))
    Nin, K = fit['R'].shape
    dep = depNorm(dep)
    idx = dep['idx']
    nb = depNb(dep)
    nd = len(idx)
    w = [weights(p['t'], p['P'], wLog) for p in prof]
    X = [np.asarray(p['x'], dtype=float).reshape(len(p['t']), -1) for p in prof]
    x0 = [float(v) for v in np.mean(np.concatenate(X, axis=0), axis=0)]
    xm = np.array([np.mean(x, axis=0) for x in X])                          # mean x of every profile (E x V)
    Rmax = 100 * _Rscale(prof)
    dep = dict(dep, x0=x0, xRange=[[float(np.min(v)), float(np.max(v))] for v in xm.T])
    prof = [dict(p, x=x) for p, x in zip(prof, X)]

    def store(b):
        return b[:, :, 0] if nb == 1 else b

    ###################################################################################################################
    # Start Values (per-profile resistances vs. mean x of the profile)
    ###################################################################################################################
    R0 = fit['R'].copy()
    b0 = np.zeros((Nin, nd, nb))
    F = _depFeat(xm, dep)
    if np.linalg.matrix_rank(F) < nb + 1:
        pts = np.unique(np.round(xm, 6), axis=0)
        print("WARN: The dependence variable(s) %s do not vary enough between the training profiles (%d distinct "
              "operating points%s, %d independent ones needed), the law is not fitted (b = 0)" %
              (', '.join(dep['var']), len(pts), '' if len(dep['var']) == 1 else
               ' or the variables change together', nb + 1))
        return dict(fit, dep=dict(dep, b=store(b0), fitted=0))
    if len(dep['var']) > 1:
        rho = np.corrcoef(xm.T)[0, 1] if np.all(np.ptp(xm, axis=0) > 0) else 0.0
        if abs(rho) > 0.9:
            print("WARN: The mean values of %s and %s of the training profiles are strongly correlated (r = %.2f): the "
                  "two laws are hard to separate, add profiles where only one of them changes" %
                  (dep['var'][0], dep['var'][1], rho))
    Re = np.zeros((len(prof), Nin, K))
    for e, p in enumerate(prof):
        A, b = _design([p], fit['tau'], [w[e]])
        Re[e] = _solveR(A, b, neg, Rmax).reshape(Nin, K)
    starts = []                                                             # all variables, then one at a time
    for use in [None] + (list(range(0, len(dep['var']))) if len(dep['var']) > 1 else []):
        Rs, bs = R0.copy(), b0.copy()
        for i in range(0, Nin):
            for n, k in enumerate(idx):
                Rs[i, k], bs[i, n] = _depStart(np.maximum(Re[:, i, k], 1e-12), xm, dep, F, use)
        starts.append((Rs, bs))

    ###################################################################################################################
    # Joint Output-Error Refinement
    ###################################################################################################################
    # p = [v (ordered ln tau0), R0 (ln for positive / dependent pairs, signed otherwise), b]
    isLog = np.ones((Nin, K), dtype=bool) if neg == 0 else np.zeros((Nin, K), dtype=bool)
    isLog[:, idx] = True
    if np.any(starts[0][0][:, idx] <= 0):
        raise SystemExit('ERROR: A dependent RC pair has a negative resistance; select a pair with R > 0 in depIdx')
    nv = Nin * K

    def unpack(p):
        tau = v2tau(p[0:nv].reshape(Nin, K))
        rp = p[nv:2 * nv].reshape(Nin, K)
        R = np.where(isLog, np.exp(rp), rp)
        b = p[2 * nv:].reshape(Nin, nd, nb)
        return R, tau, b

    def res(p):
        R, tau, b = unpack(p)
        d = dict(dep, b=store(b))
        return np.concatenate([(simDep(R, tau, q['P'], q['t'], q['x'], d) - q['y']) * s for q, s in zip(prof, w)])

    sol = None
    for Rs, bs in starts:
        rp0 = np.where(isLog, np.log(np.maximum(np.abs(Rs), 1e-12)), Rs)
        p0 = np.r_[tau2v(fit['tau']).ravel(), rp0.ravel(), bs.ravel()]
        s1 = least_squares(res, p0, method='trf', x_scale='jac', max_nfev=iterMax, ftol=1e-10, xtol=1e-10)
        if sol is None or s1.cost < sol.cost:
            sol = s1
    R, tau, b = unpack(sol.x)
    print("INFO: Dependence law %s of %s fitted for pair(s) %s: x0 = %s, b = %s" %
          (' x '.join(LAWS[v] for v in dep['law']), ', '.join(dep['var']), ', '.join(str(k + 1) for k in idx),
           ', '.join('%.4g' % v for v in x0), np.array2string(b.squeeze(), precision=4)))

    ###################################################################################################################
    # Return
    ###################################################################################################################
    out = dict(fit, R=R, tau=tau, cost=float(np.sum(sol.fun ** 2)), success=bool(sol.success), msg=sol.message)
    out['dep'] = dict(dep, b=store(b), fitted=1)
    yAll = np.concatenate([simDep(R, tau, q['P'], q['t'], q['x'], out['dep']) - q['y'] for q in prof])
    out['rmse'] = float(np.sqrt(np.mean(yAll ** 2)))
    return out


def simDep(R0, tau0, P, t, x, dep):
    """
    Response of the Foster networks (Nin x K); the pairs dep['idx'] follow f(x), x: (Nt x V) (one variable: (Nt)),
    b: (Nin x nd [x nb]).
    """
    Nin, K = R0.shape
    T = np.zeros(len(t))
    if dep is not None and x is not None:
        x = np.asarray(x, dtype=float).reshape(len(t), -1)
    for i in range(0, Nin):
        f = np.ones((len(t), K))
        if dep is not None and x is not None:
            for n, k in enumerate(dep['idx']):
                f[:, k] = depFacN(x, dep, dep['b'][i, n])
            T = T + simFoster(R0[i][None, :] * f, tau0[i][None, :] * f, P[:, i], t)[0]
        else:
            T = T + simFoster(R0[i], tau0[i], P[:, i], t)[0]
    return T


#######################################################################################################################
# References
#######################################################################################################################
# [1] Golub, G., Pereyra, V. "Separable nonlinear least squares: the variable projection method and its
#     applications." Inverse Problems 19.2 (2003): R1.
# [2] Székely, V. "Identification of RC networks by deconvolution: chances and limits." IEEE Transactions on
#     Circuits and Systems I 45.3 (1998): 244-258.
