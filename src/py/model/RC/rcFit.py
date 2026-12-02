#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         rcFit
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
This function fits the thermal resistances (Rth) and capacitances (Cth) of Foster networks with K RC pairs. The
transient thermal impedance of one network is

    Zth(t) = Σ_k Rth_k · (1 - exp(-t/τ_k)),     τ_k = Rth_k · Cth_k

Corrected version (legacy=0): the network response to the measured losses is fitted to the measured temperature rise
ΔT(t) = T(t) - T(0) of all training profiles (output-error fit on any loss profile and any time grid, see
fitFoster): spectrum start, variable projection over the ordered time constants τ_1 < … < τ_K with the resistances as
linear least-squares solution, log-time weighting and several starts. Options (para['Mdl']['rc']):
    mimo    (1) pairs: one network per channel Pv_i → T_i, (2) matrix: T_j = Σ_i Zth_ji * Pv_i (self/cross heating)
    neg     (0) Rth ≥ 0, (1) negative Rth allowed (better fits of cross-coupling or non-monotonic Zth, not physical)
    wLog    residual weight (0) uniform, (1) log time, (2) auto (log time for non-uniform grids and loss steps)
    nStart  number of starts of the nonlinear fit
    dep     (1) the pairs depIdx depend on the variable(s) setup['dep'] (one or two data columns, e.g. 'Vdot;Tc1') with the law(s)
            depLaw (one per variable, product of the factors, see calcDep)
Legacy version (legacy=1): the profiles are averaged, Zth = ΔT/Pv is calculated and the Foster function is fitted to
Zth of the first channel (only valid for a constant loss step, F-R2), start values Rth = τ = 1, bounds as in MATLAB.
If para['Mdl']['gen']['opt'] = 1 the order K = 1..Kmax with the smallest validation error is selected.
Inputs:     1) data:    training data
            2) val:     validation data
            3) para:    all simulation parameters
            4) legacy:  (0): corrected behaviour, (1): MATLAB behaviour
            5) setup:   includes all simulation variables (dependence variable setup['dep'])
Outputs:    1) mdl:     model with Rth (K/W), tau (sec), Cth (Ws/K) of the first channel, Rm/taum (Nout x Nin x K)
                        of all channels, ch (output, inputs and order of every channel), dep (dependence laws), K, Ts

V1.1: 01.12.2026, Pascal Schirmer
- Robust fit (fitFoster) on any time grid, several channels (pairs or matrix), negative Rth and Rth that depend on an
  operating parameter (volume flow, temperature)

V1.2: 02.12.2026, Pascal Schirmer
- Rth that depend on two operating parameters (e.g. volume flow and temperature)
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.numeric.fitFoster import fitFoster, fitFosterDep, checks
from src.py.general.calcDep import depCfg, depX

# ==============================================================================
# External
# ==============================================================================
import numpy as np
from scipy.optimize import least_squares


#######################################################################################################################
# Additional Functions
#######################################################################################################################
# ==============================================================================
# Legacy (MATLAB behaviour)
# ==============================================================================
def _fncZth(p, t, K):
    return np.sum(p[0:K, None] * (1 - np.exp(-t[None, :] / p[K:2 * K, None])), axis=0)


def _avgZth(d):
    Nt = min(d['Nt'])
    Pv = np.mean([x[0:Nt, 0] for x in d['X2']], axis=0)
    T = np.mean([y[0:Nt, 0] for y in d['y2']], axis=0)
    t = np.arange(Nt) * d['Ts']
    with np.errstate(divide='ignore', invalid='ignore'):
        Zth = (T - T[0]) / Pv
    Zth = np.nan_to_num(Zth, nan=0.0, posinf=0.0, neginf=0.0)
    return t, Zth


def _fitLegacy(t, Zth, K, bc, iterMax, tol):
    if bc > 0:
        lb2 = np.array([[bc] * K, [bc] * K])
        ub2 = np.array([[np.max(Zth)] * K, [np.max(t)] * K])
        lb, ub = lb2.ravel(order='F'), ub2.ravel(order='F')
    else:
        lb, ub = np.zeros(2 * K), np.full(2 * K, np.inf)
    p0 = np.clip(np.ones(2 * K), lb, ub)
    sol = least_squares(lambda p: _fncZth(p, t, K) - Zth, p0, bounds=(lb, ub), max_nfev=iterMax,
                        ftol=tol, xtol=tol)
    return sol.x, sol


def _legacy(data, val, para, K, bc, iterMax, tol, Kmax, Ts):
    t, Zth = _avgZth(data)
    tVl, ZthVl = _avgZth(val)
    if para['Mdl']['gen']['opt'] == 1:
        best = np.inf
        for k in range(1, Kmax + 1):
            p, _ = _fitLegacy(t, Zth, k, bc, iterMax, tol)
            e = np.sum((_fncZth(p, tVl, k) - ZthVl) ** 2)
            print("INFO: Order K = %d, validation residual = %.4e" % (k, e))
            if e < best:
                best, K = e, k
    p, sol = _fitLegacy(t, Zth, K, bc, iterMax, tol)
    if sol.success:
        print("INFO: Optimized Rth (K/W): " + np.array2string(p[0:K], precision=4))
        print("INFO: Optimized tau (sec): " + np.array2string(p[K:], precision=4))
    else:
        print("WARN: Optimization did not converge: " + sol.message)
    return {'Rth': p[0:K], 'tau': p[K:2 * K], 'Cth': p[K:2 * K] / p[0:K], 'K': K, 'Ts': Ts,
            'res': sol.fun, 'resnorm': float(2 * sol.cost)}


# ==============================================================================
# Channels and Profiles
# ==============================================================================
def _channels(data, mimo):
    Nin, Nout = np.asarray(data['X2'][0]).shape[1], np.asarray(data['y2'][0]).shape[1]
    if mimo == 2:
        return [(j, list(range(0, Nin))) for j in range(0, Nout)]
    if Nin != Nout:
        print("WARN: Pairs mode needs the same number of inputs (%d) and outputs (%d), the first %d are used"
              % (Nin, Nout, min(Nin, Nout)))
    return [(j, [j]) for j in range(0, min(Nin, Nout))]


def _prof(d, j, ins, dep):
    out = []
    for e in range(0, len(d['y2'])):
        y = np.asarray(d['y2'][e], dtype=float)[:, j]
        x = None
        if dep is not None:
            x = depX(dep, d['p2'][e])
        t = np.asarray(d['t2'][e], dtype=float) if 't2' in d else np.arange(len(y)) * float(d['Ts'])
        out.append({'t': t, 'P': np.asarray(d['X2'][e], dtype=float)[:, ins],
                    'y': y - y[0], 'x': x})
    return out


#######################################################################################################################
# Main Function
#######################################################################################################################
def rcFit(data, val, para, legacy=0, setup=None):
    ###################################################################################################################
    # MSG IN
    ###################################################################################################################
    print("------------------------------------------")
    print("START: Fitting Foster Network")
    print("------------------------------------------")

    ###################################################################################################################
    # Initialisation
    ###################################################################################################################
    # ==============================================================================
    # Parameters
    # ==============================================================================
    K = int(para['Mdl']['rc']['K'])
    bc = para['Mdl']['rc']['bc']
    iterMax = int(para['Mdl']['gen']['iterMax'])
    tol = max(para['Mdl']['gen']['eps'], 1e-15)
    Kmax = int(para['Mdl']['gen']['Kmax'])
    Ts = data['Ts']

    # ==============================================================================
    # Legacy (MATLAB behaviour)
    # ==============================================================================
    if legacy == 1:
        mdl = _legacy(data, val, para, K, bc, iterMax, tol, Kmax, Ts)
        print("DONE: Fitting Foster Network")
        return mdl

    # ==============================================================================
    # Options
    # ==============================================================================
    rc = para['Mdl']['rc']
    mimo = int(rc.get('mimo', 1) or 1)
    opt = {'neg': int(rc.get('neg', 0) or 0), 'wLog': int(rc.get('wLog', 2)), 'nStart': int(rc.get('nStart', 5) or 5),
           'iterMax': min(iterMax, 2000)}
    chs = _channels(data, mimo)
    Nin, Nout = np.asarray(data['X2'][0]).shape[1], np.asarray(data['y2'][0]).shape[1]
    print("INFO: %s mode, %d channel(s), %s Rth, residual weight: %s" %
          ('Matrix' if mimo == 2 else 'Pairs', len(chs), 'signed' if opt['neg'] else 'positive',
           ['uniform', 'log time', 'auto'][opt['wLog']]))

    ###################################################################################################################
    # Calculation
    ###################################################################################################################
    fits = []
    for (j, ins) in chs:
        name = "T%d" % (j + 1)
        dep = depCfg(para, 'rc', setup or {}, Kmax if para['Mdl']['gen']['opt'] == 1 else K)
        tr, vl = _prof(data, j, ins, dep), _prof(val, j, ins, dep)

        # ==============================================================================
        # Optimal Order
        # ==============================================================================
        Kc = K
        if para['Mdl']['gen']['opt'] == 1:
            best = np.inf
            for k in range(1, Kmax + 1):
                f = fitFoster(tr, k, dict(opt, val=vl))
                print("INFO: %s order K = %d, validation residual = %.4e" % (name, k, f['err']))
                if f['err'] < best:
                    best, Kc = f['err'], k

        # ==============================================================================
        # Fixed Order
        # ==============================================================================
        f = fitFoster(tr, Kc, dict(opt, val=vl))
        checks(f['R'], f['tau'], f['dtMin'], f['tEnd'], name)

        # ==============================================================================
        # Dependence
        # ==============================================================================
        f['dep'] = None
        if dep is not None:
            f = fitFosterDep(tr, f, depCfg(para, 'rc', setup, Kc), opt)
        fits.append((j, ins, Kc, f))

        # ==============================================================================
        # Messages
        # ==============================================================================
        for n, i in enumerate(ins):
            print("INFO: %s <- Pv%d: Rth (K/W) = %s, tau (sec) = %s" % (name, i + 1, np.array2string(
                f['R'][n], precision=4), np.array2string(f['tau'][n], precision=4)))
        print("INFO: %s training RMSE = %.4g K (best of %d starts)" % (name, f['rmse'], opt['nStart']))
        if not f['success']:
            print("WARN: %s optimization did not converge: %s" % (name, f['msg']))
        if opt['neg'] == 1 and np.any(f['R'] < 0):
            print("WARN: %s has negative Rth: the Foster network fits Zth but is not a physical network, "
                  "Cth = tau/Rth is not a capacitance and no Cauer network can be derived" % name)

    ###################################################################################################################
    # Post-Processing
    ###################################################################################################################
    Km = max(k for _, _, k, _ in fits)
    Rm = np.zeros((Nout, Nin, Km))
    tm = np.ones((Nout, Nin, Km))
    for (j, ins, k, f) in fits:
        Rm[j, ins, 0:k] = f['R']
        tm[j, ins, 0:k] = f['tau']
    j0, i0, K0 = fits[0][0], fits[0][1][0], fits[0][2]
    R1, t1 = Rm[j0, i0, 0:K0], tm[j0, i0, 0:K0]
    mdl = {'Rth': R1, 'tau': t1, 'Cth': t1 / np.where(R1 != 0, R1, np.inf), 'K': K0, 'Ts': Ts,
           'Rm': Rm, 'taum': tm, 'mimo': mimo, 'neg': opt['neg'],
           'ch': [(j, list(ins), k) for (j, ins, k, _) in fits], 'dep': [f['dep'] for (_, _, _, f) in fits],
           'rmse': [f['rmse'] for (_, _, _, f) in fits], 'resnorm': float(sum(f['cost'] for (_, _, _, f) in fits))}

    ###################################################################################################################
    # MSG Out
    ###################################################################################################################
    print("DONE: Fitting Foster Network")

    ###################################################################################################################
    # Return
    ###################################################################################################################
    return mdl


#######################################################################################################################
# References
#######################################################################################################################
# [1] Touzelbaev, Maxat N., et al. "High-efficiency transient temperature calculations for applications in dynamic
#     thermal management of electronic devices." Journal of Electronic Packaging 135.3 (2013): 031001.
