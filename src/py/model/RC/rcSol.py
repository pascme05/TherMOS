#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         rcSol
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
This function calculates the temperature response of the fitted Foster networks.

Corrected version (legacy=0): every testing profile is simulated separately on its own time grid with the exact
zero-order-hold update (simFoster); for every channel j the responses of all its inputs are superposed,
T_j = Σ_i Zth_ji * Pv_i. Resistances that depend on one or two operating parameters x follow R_k(x) = R0_k·f(x) (see
calcDep); x are the data columns setup['dep'] (e.g. volume flow and coolant temperature). If the losses
depend on temperature (Rohm ≠ 0) they are scaled with θ(T + Toff) (see calcTheta) in a fixed-point iteration
(at most Mdl.gen.nSub iterations, stop at Mdl.gen.err).
Legacy version (legacy=1): first channel, trapezoidal rule (rcSim) on the concatenated data, temperature dependent
losses explicit per step.
Inputs:     1) mdl:     fitted model (Rth, tau / Rm, taum, ch, dep)
            2) data:    testing data
            3) para:    all simulation parameters
            4) legacy:  (0): corrected behaviour, (1): MATLAB behaviour
Outputs:    1) out:     prediction (y: temperature of the channels, yN: temperature of every RC pair of the first
                        channel, X: losses used, chOut: output index of every channel)

V1.1: 01.12.2026, Pascal Schirmer
- Several channels (pairs or matrix), any time grid, dependent resistances; profiles are simulated separately

V1.2: 02.12.2026, Pascal Schirmer
- Resistances that depend on two operating parameters
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.model.RC.rcSim import rcSim
from src.py.numeric.simFoster import simFoster
from src.py.numeric.fitFoster import simDep
from src.py.general.calcTheta import calcTheta
from src.py.general.calcDep import depNorm, depX

# ==============================================================================
# External
# ==============================================================================
import numpy as np


#######################################################################################################################
# Additional Functions
#######################################################################################################################
def _legacy(mdl, data, para, legacy):
    Ts = data['Ts']
    Rth, tau, K = mdl['Rth'], mdl['tau'], mdl['K']
    Pv = np.array(data['X'][:, 0], dtype=float)
    Toff = data['r'][:, 0]
    Nt = len(Pv)
    out = dict(data)
    if para['Par']['loss']['Rohm'] == 0:
        [Tj, Tn] = rcSim(Rth, tau, Pv, Ts)
    else:
        a = (2 * tau - Ts) / (2 * tau + Ts)
        b = Rth * Ts / (2 * tau + Ts)
        Tn = np.zeros((Nt, K))
        Tj = np.zeros(Nt)
        for i in range(1, Nt):
            Pv[i] = Pv[i] * calcTheta(Tj[i - 1] + Toff[i - 1], para, legacy)
            Tn[i] = a * Tn[i - 1] + b * (Pv[i] + Pv[i - 1])
            Tj[i] = np.sum(Tn[i])
    if para['Exp']['gen']['init'] == 1:
        Tj = Tj + Toff
    out['y'] = Tj[:, None]
    out['yN'] = Tn
    out['X'] = Pv[:, None]
    return out


def _channels(mdl):
    """Channels (output, inputs, order, R, tau, dep) of a model (models of V1.0 have one channel)."""
    if 'ch' not in mdl:
        R, tau = np.atleast_1d(mdl['Rth']), np.atleast_1d(mdl['tau'])
        return [(0, [0], len(R), R[None, :], tau[None, :], None)]
    out = []
    for n, (j, ins, k) in enumerate(mdl['ch']):
        out.append((j, ins, k, mdl['Rm'][j, ins, 0:k], mdl['taum'][j, ins, 0:k], depNorm(mdl['dep'][n])))
    return out


def _simCh(R, tau, P, t, x, dep):
    if dep is not None and dep.get('fitted', 0) == 1:
        return simDep(R, tau, P, t, x, dep)
    return np.sum([simFoster(R[n], tau[n], P[:, n], t)[0] for n in range(0, R.shape[0])], axis=0)


#######################################################################################################################
# Main Function
#######################################################################################################################
def rcSol(mdl, data, para, legacy=0):
    ###################################################################################################################
    # MSG IN
    ###################################################################################################################
    print("------------------------------------------")
    print("START: Solving Foster Network")
    print("------------------------------------------")

    ###################################################################################################################
    # Legacy
    ###################################################################################################################
    if legacy == 1:
        out = _legacy(mdl, data, para, legacy)
        print("DONE: Solving Foster Network")
        return out

    ###################################################################################################################
    # Initialisation
    ###################################################################################################################
    init = para['Exp']['gen']['init']
    Rohm = para['Par']['loss']['Rohm']
    nIt = max(int(para['Mdl']['gen']['nSub']), 1)
    chs = _channels(mdl)
    X2 = [np.asarray(x, dtype=float) for x in data.get('X2', [data['X']])]
    r2 = [np.asarray(r, dtype=float) for r in data.get('r2', [data['r']])]
    t2 = [np.asarray(t, dtype=float) for t in data.get('t2', [data['t']])]
    o2 = [np.asarray(o, dtype=float) for o in data.get('off2', [np.zeros_like(data['y'])])]
    p2 = data.get('p2')
    out = dict(data)

    ###################################################################################################################
    # Calculation
    ###################################################################################################################
    Y, Pall = [], []
    for e in range(0, len(X2)):
        # ==============================================================================
        # Offset (absolute temperature = rise + offset)
        # ==============================================================================
        Toff = np.stack([r2[e][:, j] if init == 1 else o2[e][:, j] for (j, *_) in chs], axis=1)
        P = X2[e].copy()
        T = np.zeros((len(t2[e]), len(chs)))

        # ==============================================================================
        # Fixed-Point Iteration (temperature dependent losses)
        # ==============================================================================
        for it in range(0, nIt if Rohm != 0 else 1):
            Pj = P.copy()
            if Rohm != 0:
                for c, (j, ins, *_) in enumerate(chs):
                    if len(ins) == 1:
                        Pj[:, ins[0]] = P[:, ins[0]] * calcTheta(T[:, c] + Toff[:, c], para, legacy)
            Tn = np.zeros_like(T)
            for c, (j, ins, k, R, tau, dep) in enumerate(chs):
                x = None
                if dep is not None:
                    x = depX(dep, p2[e])
                Tn[:, c] = _simCh(R, tau, Pj[:, ins], t2[e], x, dep)
            err = np.mean(np.abs(Tn - T))
            T = Tn
            if it > 0 and err < para['Mdl']['gen']['err']:
                break
        if Rohm != 0:
            print("INFO: Fixed-point iteration finished after %d iterations" % (it + 1))
        Y.append(T + Toff if init == 1 else T)
        Pall.append(Pj)

    ###################################################################################################################
    # Post-Processing
    ###################################################################################################################
    j0, ins0, k0, R0, tau0, _ = chs[0]
    out['y'] = np.concatenate(Y, axis=0)
    out['yN'] = simFoster(R0[0], tau0[0], np.concatenate(Pall, axis=0)[:, ins0[0]], t2[0] if len(t2) == 1 else
                          np.asarray(data['t'], dtype=float))[1]
    out['X'] = np.concatenate(Pall, axis=0)
    out['chOut'] = [j for (j, *_) in chs]

    ###################################################################################################################
    # MSG Out
    ###################################################################################################################
    print("DONE: Solving Foster Network")

    ###################################################################################################################
    # Return
    ###################################################################################################################
    return out


#######################################################################################################################
# References
#######################################################################################################################
