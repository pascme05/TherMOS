#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         sfFit
# Date:         07.11.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.1
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
This function fits the nodal thermal network of M coupled heat sources (SF mode, 'structure function' model in the
MATLAB version). Two methods are available (sel):

(1) Nodal Foster model from single-source experiments (MATLAB method)

    C·dT/dt = P(t) - G·T

    a) For every node k a Foster network with Nr RC pairs is fitted to the self-heating curve Zth_kk(t) = ΔT_k/P_k of
       experiment k (only node k is heated). The RC pairs give the branch capacitances C (diagonal, M·Nr) and the
       weights w_ik = R_ik / Σ_k R_ik.
    b) The steady-state resistance matrix Rth_ik = ΔT_i(end)/P_k(end) is calculated from the last samples of every
       experiment, symmetrised and inverted (G = Rth⁻¹).
    This requires one single-source experiment per node (number of profiles ≥ M). In the ODE (sfSol) the branch time
    constants are C_ik/(w_ik·G_ii) and not the fitted R_ik·C_ik, so the dynamics are not identical to the Foster fit
    (F-F1). If there are fewer profiles than nodes, method (2) is used.

(2) Coupled Cauer network fitted to any profiles (see sfNet)

    Every source has a Cauer ladder of Nr RC stages to the reference, the stages k of the sources are coupled
    (Mdl.sf.cplTyp): (0) by the resistances R_ijk, (1) by a shared node per stage with a capacitance to the
    reference, (2) by an RC T-section per pair and stage (see sfNet). All R and C are found by an output-error fit
    (bounded nonlinear least squares, trust region reflective)

        min_p Σ_n ‖T(n) - T̂(n; p)‖²,      p = log[R_ik, C_ik, coupling],      p0 - ln(bnd) ≤ p ≤ p0 + ln(bnd)

    The log-parameters keep every R and C positive, so every candidate network is passive and stable. The bounds
    limit every parameter to a factor bnd around its initial value: R_ik = R_th,i/Nr (R_th,i: diagonal of the
    least-squares fit ΔT(end) ≈ Rth·P(end) of the last fifth of every profile),
    τ_ik log-spaced between Ts/2 and a third of the profile length, coupling 1/R_ijk = 0.1/mean(R_th,i) (types 1, 2:
    warm start from the fitted network with resistance coupling: two conductances of twice its value in series, small
    coupling capacitances, so the richer coupling starts at the optimum of the simpler one). Long data are
    decimated to at most Nmax samples for the fit. The resistance matrix of the fitted network is Rth = [G⁻¹]_jj.

Inputs:     1) data:    training data
            2) val:     validation data (not used)
            3) para:    all simulation parameters (Mdl.rc.K stages, Mdl.sf.bnd, Mdl.sf.Nmax, Mdl.gen.iterMax)
            4) legacy:  (0): corrected behaviour, (1): MATLAB behaviour
            5) sel:     (1): nodal Foster model, (2): coupled Cauer network
Outputs:    1) mdl:     model (Rth, Gth, Cth, Nr, type and the parameters of the method)

V1.1: 07.11.2026, Pascal Schirmer
- Coupled Cauer network fitted to any profiles (sel = 2); the Foster method falls back to it instead of stopping
  when there are fewer single-source experiments than nodes

V1.2: 01.12.2026, Pascal Schirmer
- Any time grid (time vector per profile, start values of τ from the smallest step) and ladder resistances that
  depend on an operating parameter x (Mdl.sf.dep, depIdx, depLaw, setup['dep']): R_ik(x) = R_ik·f(x; b_ik), the
  law coefficients b are fitted together with the network (b appended to p, |b| ≤ 5)

V1.3: 02.12.2026, Pascal Schirmer
- Ladder resistances that depend on two operating parameters (product law, see calcDep)
- Coupling by a shared node with capacitance (Mdl.sf.cplTyp = 1) or an RC section per pair (cplTyp = 2)
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.model.SF.sfNet import sfNet, cplNum
from src.py.general.calcDep import depCfg, depNb, depNorm, depX, LAWS

# ==============================================================================
# External
# ==============================================================================
import sys
import numpy as np
from scipy.optimize import least_squares


#######################################################################################################################
# Additional Functions
#######################################################################################################################
def _fncZth(p, t, K):
    R, tau = np.exp(p[0:K]), np.exp(p[K:])
    return np.sum(R[:, None] * (1 - np.exp(-t[None, :] / tau[:, None])), axis=0)


def _fitFoster(Pv, Tm, Tc, t, M, E, Nr, maxIter, tol):
    # ==============================================================================
    # Self-Heating
    # ==============================================================================
    Rf = np.zeros((M, Nr))
    tauf = np.zeros((M, Nr))
    for k in range(0, M):
        Pk = Pv[k][:, k]
        dT = Tm[k][:, k] - Tc[k][:, k]
        tk = np.asarray(t[k], dtype=float).ravel()
        Zth = dT / np.maximum(Pk, 1e-9)
        Zth = Zth - Zth[0]
        w = 1 / (tk + 1e-6)
        tau0 = np.logspace(np.log10(tk[1]), np.log10(tk[-1]), Nr)
        p0 = np.log(np.concatenate([np.full(Nr, max(Zth[-1], 1e-9) / Nr), tau0]))
        sol = least_squares(lambda p: (_fncZth(p, tk, Nr) - Zth) * w, p0, method='lm', max_nfev=maxIter,
                            ftol=tol, xtol=tol)
        R, tau = np.exp(sol.x[0:Nr]), np.exp(sol.x[Nr:])
        idx = np.argsort(tau)
        Rf[k], tauf[k] = R[idx], tau[idx]

    # ==============================================================================
    # Resistance Matrix
    # ==============================================================================
    Cf = tauf / Rf
    Rth = np.zeros((M, M))
    for k in range(0, min(M, E)):
        Rth[:, k] = (Tm[k][-1, :] - Tc[k][-1, :]) / Pv[k][-1, k]
    Rth = (Rth + Rth.T) / 2
    Gth = np.linalg.inv(Rth)
    Gth = (Gth + Gth.T) / 2
    return {'type': 'foster', 'weights': Rf / Rf.sum(axis=1, keepdims=True), 'Rth_rc': Rf, 'tau_rc': tauf,
            'Cth_rc': Cf, 'Rth': Rth, 'Gth': Gth, 'Cth': np.diag(Cf.ravel()), 'Nr': Nr}


def _endIdx(p):
    """
    Samples of a profile for the start values ΔT ≈ Rth·P: the last fifth; if the losses are (almost) off there (e.g.
    heating followed by cooling), the last fifth of the samples with high losses (end of the heating).
    """
    n = len(p)
    s = np.sum(np.abs(p), axis=1)
    idx = np.arange(n - max(n // 5, 1), n)
    if np.mean(s[idx]) < 0.1 * max(np.max(s), 1e-12):
        on = np.where(s > 0.5 * np.max(s))[0]
        idx = on[-max(len(on) // 5, 1):] if len(on) > 0 else idx
    return idx


def _cpl0(M, Nr, cpl, g0, C0):
    """Start values of the coupling parameters (not logarithmic): conductance g0 (W/K), C0 (M x Nr) ladder capacitances."""
    nP = M * (M - 1) // 2
    Cs = np.mean(C0, axis=0)                                                # mean capacitance of every stage
    if cpl == 1:
        return np.r_[np.full(Nr * M, 2 * g0), Cs]
    if cpl == 2:
        return np.concatenate([np.tile([2 * g0, 2 * g0, Cs[k]], nP) for k in range(0, Nr)])
    return np.full(Nr * nP, g0)


def _cplWarm(p, M, Nr, cpl, eps=1e-3):
    """
    Coupling parameters (not logarithmic) of type cpl from the parameters p of a network with resistance coupling:
    type 2: g_a = g_b = 2·g (same series resistance), type 1: g_ik = 2·mean of the couplings of source i at stage k;
    the coupling capacitances start at eps times the mean ladder capacitance of the stage.
    """
    n = M * Nr
    g = np.exp(p[2 * n:2 * n + Nr * M * (M - 1) // 2]).reshape(Nr, -1)
    Cs = eps * np.mean(np.exp(p[n:2 * n]).reshape(M, Nr), axis=0)
    pairs = [(i, j) for i in range(0, M) for j in range(i + 1, M)]
    if cpl == 2:
        return np.concatenate([np.concatenate([[2 * g[k, c], 2 * g[k, c], Cs[k]] for c in range(0, len(pairs))])
                               for k in range(0, Nr)])
    gs = np.array([[2 * np.mean([g[k, c] for c, ij in enumerate(pairs) if i in ij]) for i in range(0, M)]
                   for k in range(0, Nr)])
    return np.r_[gs.ravel(), Cs]


def _cplOut(p, M, Nr, cpl):
    """Effective steady-state coupling resistances Rcpl (Nr x M x M) and the coupling capacitances (or None)."""
    n = M * Nr
    q = np.exp(p[2 * n:2 * n + cplNum(M, Nr, cpl)[0]])
    Rcpl = np.full((Nr, M, M), np.inf)
    Ccpl = None
    if cpl == 1:
        Ccpl = q[Nr * M:]
        for k in range(0, Nr):
            for i in range(0, M):
                for j in range(i + 1, M):
                    Rcpl[k, i, j] = Rcpl[k, j, i] = 1 / q[k * M + i] + 1 / q[k * M + j]
        return Rcpl, Ccpl
    if cpl == 2:
        Ccpl = np.zeros((Nr, M, M))
    c = 0
    for k in range(0, Nr):
        for i in range(0, M):
            for j in range(i + 1, M):
                if cpl == 2:
                    Rcpl[k, i, j] = Rcpl[k, j, i] = 1 / q[3 * c] + 1 / q[3 * c + 1]
                    Ccpl[k, i, j] = Ccpl[k, j, i] = q[3 * c + 2]
                else:
                    Rcpl[k, i, j] = Rcpl[k, j, i] = 1 / q[c]
                c = c + 1
    return Rcpl, Ccpl


def _fitNet(Pv, Tm, Tc, t2, M, Nr, maxIter, bnd, Nmax, dep=None, cpl=0):
    # ==============================================================================
    # Data (temperature rises, decimated)
    # ==============================================================================
    dep = depNorm(dep)
    Y2 = [np.asarray(y, dtype=float) - np.asarray(r, dtype=float) for y, r in zip(Tm, Tc)]
    P2 = [np.asarray(p, dtype=float) for p in Pv]
    if np.isscalar(t2):                                                    # uniform sampling time Ts (V1.0 call)
        t2 = [np.arange(len(p)) * float(t2) for p in P2]
    L = sum(len(p) for p in P2)
    ds = max(1, int(np.ceil(L / max(Nmax, 100))))
    P2d = [p[::ds] for p in P2]
    Y2d = [y[::ds] for y in Y2]
    t2d = [np.asarray(t, dtype=float)[::ds] for t in t2]
    X2d = [np.asarray(x, dtype=float)[::ds] for x in dep['x2']] if dep is not None else None
    T0 = [y[0] for y in Y2d]
    yAll = np.concatenate(Y2d)
    if ds > 1:
        print("INFO: Data decimated by %d for the fit (%d samples)" % (ds, len(yAll)))

    # ==============================================================================
    # Initial Values
    # ==============================================================================
    yEnd = np.concatenate([y[_endIdx(p)] for y, p in zip(Y2, P2)])
    pEnd = np.concatenate([p[_endIdx(p)] for p in P2])
    Rls = np.linalg.lstsq(pEnd, yEnd, rcond=1e-6)[0].T                      # end values ΔT ≈ Rth·P
    Rsum = np.mean(yEnd, axis=0) / max(np.mean(np.sum(pEnd, axis=1)), 1e-9)
    Rtot = np.where(np.diag(Rls) > 0, np.diag(Rls), Rsum)
    Rtot = np.where(np.isfinite(Rtot) & (Rtot > 0), Rtot, 1.0)
    dt = np.concatenate([np.diff(np.asarray(t, dtype=float)) for t in t2])
    Ts = float(np.min(dt[dt > 0])) if np.any(dt > 0) else 1.0
    tEnd = np.mean([float(t[-1] - t[0]) for t in t2])
    tau = np.logspace(np.log10(0.5 * Ts), np.log10(max(tEnd / 3, 30 * Ts)), Nr)
    R0 = np.repeat((Rtot / Nr)[:, None], Nr, axis=1)
    C0 = tau[None, :] / R0
    p0 = np.log(np.concatenate([R0.ravel(), C0.ravel(), _cpl0(M, Nr, cpl, 0.1 / np.mean(Rtot), C0)]))
    bWarm = None
    if cpl != 0:
        # warm start: network with resistance coupling (and its law), its coupling conductances split into two
        # halves (type 2) or into the connections to the shared node (type 1) and a small coupling capacitance
        print("INFO: Warm start of the coupling type %d from the network with resistance coupling" % cpl)
        m0 = _fitNet(Pv, Tm, Tc, t2, M, Nr, maxIter, bnd, Nmax, None if dep is None else dict(dep, x2=dep['x2']), 0)
        p0 = np.r_[m0['p'][0:2 * M * Nr], np.log(_cplWarm(m0['p'], M, Nr, cpl))]
        bWarm = None if m0['dep'] is None else np.asarray(m0['dep']['b'], dtype=float).ravel()

    # ==============================================================================
    # Output-Error Fit (bounded)
    # ==============================================================================
    nP = len(p0)
    nb = 0 if dep is None else M * len(dep['idx']) * depNb(dep)

    def depOf(p, X):
        if dep is None:
            return None
        b = p[nP:].reshape(M, len(dep['idx']), depNb(dep))
        return dict(dep, b=b, x2=X)

    def res(p):
        return (np.concatenate(sfNet(p[0:nP], M, Nr, P2d, t2d, T0, depOf(p, X2d), cpl)) - yAll).ravel()

    lb = np.r_[p0 - np.log(bnd), np.full(nb, -5.0)]
    ub = np.r_[p0 + np.log(bnd), np.full(nb, 5.0)]
    if nb == 0:
        sol = least_squares(res, p0, bounds=(lb, ub), method='trf', x_scale='jac', max_nfev=min(maxIter, 2000))
    else:
        # stage 1: constant network (b = 0), stage 2: law coefficients free, several start values of b
        # (warm start: the network and law of the resistance coupling)
        x1 = p0
        if bWarm is None:
            x1 = least_squares(lambda q: res(np.r_[q, np.zeros(nb)]), p0, bounds=(lb[0:nP], ub[0:nP]),
                               method='trf', x_scale='jac', max_nfev=min(maxIter, 2000)).x
        # start values of b scaled to the range of every variable (power: ±0.5, linear: ±0.5 per range of x, b2 = 0)
        Xa = np.concatenate([x.reshape(len(x), M, -1) for x in X2d]).reshape(-1, len(dep['var']))
        sc, one = [], []
        for v, law in enumerate(dep['law']):
            w = 1.0 if law == 2 else 1 / max(float(np.ptp(Xa[:, v])), 1e-12)
            sc += [w, 0.0] if law == 3 else [w]
            one += [1.0 if v == 0 else 0.0] * (2 if law == 3 else 1)
        sc = np.tile(np.asarray(sc), M * len(dep['idx']))
        one = np.tile(np.asarray(one), M * len(dep['idx']))
        b0s = [0 * sc, -0.5 * sc, 0.5 * sc] + ([-0.5 * sc * one] if len(dep['var']) > 1 else [])
        b0s = b0s if bWarm is None else [bWarm]
        best = None
        for b0 in b0s:
            s2 = least_squares(res, np.clip(np.r_[x1, b0], lb + 1e-9, ub - 1e-9), bounds=(lb, ub),
                               method='trf', x_scale='jac', max_nfev=min(maxIter, 2000))
            if best is None or s2.cost < best.cost:
                best = s2
        sol = best
    pAll = sol.x
    p = pAll[0:nP]
    lb, ub = lb[0:nP], ub[0:nP]
    atB = np.isclose(p, lb, atol=1e-6) | np.isclose(p, ub, atol=1e-6)
    nAct = int(np.sum(atB[0:2 * M * Nr]))                                   # R and C at the bounds
    nOff = int(np.sum(np.isclose(p[2 * M * Nr:], lb[2 * M * Nr:], atol=1e-6)))
    print("INFO: Network fitted in %d evaluations, RMSE %.4f K (decimated data)" %
          (sol.nfev, np.sqrt(np.mean(sol.fun ** 2))))
    if nOff > 0:
        print("INFO: %d of %d coupling parameters at the lower bound (negligible coupling)" % (nOff, len(p) - 2 * M * Nr))
    if nAct > 0:
        print("WARN: %d resistances/capacitances at their bounds (factor %.0e), increase Mdl.sf.bnd" % (nAct, bnd))

    # ==============================================================================
    # Network
    # ==============================================================================
    [G, C, E] = sfNet(p, M, Nr, cpl=cpl)
    n = M * Nr
    rows = np.arange(0, M) * Nr
    Rth = np.linalg.inv(G)[rows][:, rows]
    Rlad = np.exp(p[0:n]).reshape(M, Nr)
    Clad = np.exp(p[n:2 * n]).reshape(M, Nr)
    Rcpl, Ccpl = _cplOut(p, M, Nr, cpl)
    mdl = {'type': 'net', 'p': p, 'p0': p0, 'bnd': bnd, 'nAct': nAct, 'Rth': Rth, 'Gth': G, 'Cth': np.diag(C),
           'Rlad': Rlad, 'Clad': Clad, 'Rcpl': Rcpl, 'Ccpl': Ccpl, 'cpl': cpl, 'Nr': Nr, 'M': M, 'dep': None}
    if dep is not None:
        d = depOf(pAll, None)
        d.pop('x2')
        Xa = np.concatenate([x.reshape(len(x), M, -1) for x in X2d]).reshape(-1, len(d['var']))
        d['xRange'] = [[float(np.min(v)), float(np.max(v))] for v in Xa.T]
        mdl['dep'] = d
        print("INFO: Dependence law %s of %s, stage(s) %s fitted (x0 = %s), b per source: %s" %
              (' x '.join(LAWS[v] for v in d['law']), ', '.join(d['var']), ', '.join(str(k + 1) for k in d['idx']),
               ', '.join('%.4g' % v for v in d['x0']), np.array2string(d['b'].squeeze(), precision=4)))
    return mdl


def _depX(d, dep, M):
    """Dependence variables per profile (Nt x M x V): the data columns setup['dep'], the same for every source."""
    out = []
    for p in d['p2']:
        x = depX(dep, p)
        out.append(np.repeat(x[:, None, :], M, axis=1))
    return out


#######################################################################################################################
# Main Function
#######################################################################################################################
def sfFit(data, val, para, legacy=0, sel=1, setup=None):
    ###################################################################################################################
    # MSG IN
    ###################################################################################################################
    print("------------------------------------------")
    print("START: Fitting nodal thermal network")
    print("------------------------------------------")

    ###################################################################################################################
    # Initialisation
    ###################################################################################################################
    # ==============================================================================
    # Parameters
    # ==============================================================================
    M = data['y'].shape[1]
    E = len(data['y2'])
    Nr = int(para['Mdl']['rc']['K'])
    maxIter = int(para['Mdl']['gen']['iterMax'])
    tol = max(para['Mdl']['gen']['eps'], 1e-15)
    sf = para['Mdl'].get('sf', {})
    bnd = float(sf.get('bnd', 1e4) or 1e4)
    Nmax = int(sf.get('Nmax', 4000) or 4000)
    cpl = int(sf.get('cplTyp', 0) or 0)

    # ==============================================================================
    # Variables
    # ==============================================================================
    Pv, Tc, Tm, t = data['X2'], data['r2'], data['y2'], data['t2']
    if legacy == 0 and para['Exp']['gen']['init'] != 1:
        Tc = [np.zeros_like(r) for r in Tc]                                     # offset already removed (F-F2)
    if sel == 1 and E < M:
        print("WARN: The nodal Foster model needs one single-source experiment per node (%d < %d), the coupled "
              "Cauer network is fitted instead" % (E, M))
        sel = 2

    ###################################################################################################################
    # Calculation
    ###################################################################################################################
    if sel == 1:
        if setup is not None and depCfg(para, 'sf', setup, Nr) is not None:
            print("WARN: Dependent resistances are only available for the coupled Cauer network (selSF = 2)")
        mdl = _fitFoster(Pv, Tm, Tc, t, M, E, Nr, maxIter, tol)
    else:
        if cpl not in (0, 1, 2):
            sys.exit('ERROR: Mdl.sf.cplTyp must be 0 (resistance), 1 (shared node) or 2 (RC section)')
        if cpl != 0 and (M < 2 or legacy == 1):
            print("WARN: Coupling type %d needs at least two sources and legacy = 0, resistance coupling is used" % cpl)
            cpl = 0
        dep = depCfg(para, 'sf', setup, Nr) if (setup is not None and legacy == 0) else None
        if dep is not None:
            dep['x2'] = _depX(data, dep, M)
            dep['x0'] = [float(v) for v in np.mean(np.concatenate(dep['x2']).reshape(-1, len(dep['var'])), axis=0)]
        print("INFO: Coupling of the ladders: %s, %d coupling parameters, %d extra nodes" %
              (['resistances', 'shared node per stage', 'RC section per pair'][cpl], *cplNum(M, Nr, cpl)))
        mdl = _fitNet(Pv, Tm, Tc, data['t2'], M, Nr, maxIter, bnd, Nmax, dep, cpl)

    ###################################################################################################################
    # Post-Processing
    ###################################################################################################################
    print("INFO: Thermal resistance matrix Rth (K/W) and node capacitances Cth (Ws/K)")
    print(np.array2string(mdl['Rth'], precision=4))
    print(np.array2string(np.diag(mdl['Cth']), precision=4))

    ###################################################################################################################
    # MSG Out
    ###################################################################################################################
    print("DONE: Fitting nodal thermal network")

    ###################################################################################################################
    # Return
    ###################################################################################################################
    return mdl


#######################################################################################################################
# References
#######################################################################################################################
