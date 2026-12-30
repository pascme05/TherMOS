#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         test_cauer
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
Unit tests of the coupled Cauer network extensions (run with 'python -m pytest src/tests'): simulation on any time grid,
dependent ladder resistances and the fit of a flow law.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
from src.py.model.SF.sfNet import sfNet, cplNum
from src.py.model.SF.sfFit import _fitNet

import numpy as np


#######################################################################################################################
# Data
#######################################################################################################################
M, NR = 2, 2
P_TRUE = np.log(np.r_[[0.2, 0.5, 0.25, 0.4], [0.5, 20.0, 0.4, 30.0], [0.5, 0.2]])
DEP = {'idx': [1], 'law': 2, 'x0': 4.0, 'b': np.array([[-0.8], [-0.8]])}


#######################################################################################################################
# Tests
#######################################################################################################################
def test_grid():
    t = np.arange(0, 300, 0.5)
    P = np.c_[10 + 5 * np.sin(t / 20), np.full(len(t), 5.0)]
    a = sfNet(P_TRUE, M, NR, [P], 0.5)[0]
    b = sfNet(P_TRUE, M, NR, [P], [t + 0 * t])[0]
    assert np.allclose(a, b, atol=1e-10)
    # irregular grid: same values at the shared samples (piece-wise constant losses)
    tl = np.r_[0, np.logspace(-3, 2.5, 100)]
    Pl = np.full((len(tl), 2), 7.0)
    Tl = sfNet(P_TRUE, M, NR, [Pl], [tl])[0]
    tf = np.arange(0, tl[-1] + 1e-9, 1e-3)
    Tf = sfNet(P_TRUE, M, NR, [np.full((len(tf), 2), 7.0)], 1e-3)[0]
    assert np.allclose(Tl[-1], Tf[-1], rtol=1e-4)


def test_dep_constant():
    # dependent network at x = x0 equals the constant network; step solver equals the modal solver
    t = np.arange(0, 200, 1.0)
    P = np.c_[np.full(len(t), 10.0), np.zeros(len(t))]
    T0 = sfNet(P_TRUE, M, NR, [P], 1.0)[0]
    T1 = sfNet(P_TRUE, M, NR, [P], 1.0, None, dict(DEP, x2=[np.full((len(t), 1), 4.0)]))[0]
    assert np.allclose(T0, T1, atol=1e-10)
    x = np.full((len(t), 1), 8.0)
    x[0, 0] = 8.0 * (1 + 1e-6)                                          # forces the step solver
    T2 = sfNet(P_TRUE, M, NR, [P], 1.0, None, dict(DEP, x2=[np.full((len(t), 1), 8.0)]))[0]
    T3 = sfNet(P_TRUE, M, NR, [P], 1.0, None, dict(DEP, x2=[x]))[0]
    assert np.allclose(T2, T3, atol=1e-4)


def test_fit_flow():
    t = np.arange(0, 400, 1.0)
    P2, Y2, X2 = [], [], []
    for V, P in ((2.0, (10, 0)), (4.0, (0, 10)), (8.0, (10, 10)), (4.0, (10, 0))):
        Pv = np.tile(np.array(P, dtype=float), (len(t), 1))
        x = np.full((len(t), M), V)
        Y2.append(sfNet(P_TRUE, M, NR, [Pv], 1.0, None, dict(DEP, x2=[x]))[0])
        P2.append(Pv)
        X2.append(x)
    Tc = [np.zeros_like(y) for y in Y2]
    dep = {'idx': [1], 'law': 2, 'x0': float(np.mean(np.concatenate(X2))), 'x2': X2, 'var': 'Vdot'}
    mdl = _fitNet(P2, Y2, Tc, [t] * 4, M, NR, 2000, 1e4, 4000, dep)
    assert np.allclose(mdl['dep']['b'].ravel(), -0.8, atol=0.08)


def test_fit_two_variables():
    # stage 2 follows the flow (power law) and the coolant temperature (linear law); the variables vary independently
    dep2 = {'idx': [1], 'law': [2, 1], 'x0': [4.0, 50.0], 'b': np.array([[[-0.8, 0.005]], [[-0.8, 0.005]]]),
            'var': ['Vdot', 'Tc']}
    t = np.arange(0, 400, 1.0)
    P2, Y2, X2 = [], [], []
    for V, Tc, P in ((2.0, 30.0, (10, 0)), (4.0, 70.0, (0, 10)), (8.0, 30.0, (10, 10)), (8.0, 70.0, (10, 0)),
                     (2.0, 70.0, (0, 10))):
        Pv = np.tile(np.array(P, dtype=float), (len(t), 1))
        x = np.stack([np.full((len(t), M), V), np.full((len(t), M), Tc)], axis=2)
        Y2.append(sfNet(P_TRUE, M, NR, [Pv], 1.0, None, dict(dep2, x2=[x]))[0])
        P2.append(Pv)
        X2.append(x)
    Tc = [np.zeros_like(y) for y in Y2]
    x0 = list(np.mean(np.concatenate(X2).reshape(-1, 2), axis=0))
    dep = {'idx': [1], 'law': [2, 1], 'x0': x0, 'x2': X2, 'var': ['Vdot', 'Tc']}
    mdl = _fitNet(P2, Y2, Tc, [t] * 5, M, NR, 2000, 1e4, 4000, dep)
    b = mdl['dep']['b'].reshape(M, 2)
    assert np.allclose(b[:, 0], -0.8, atol=0.08) and np.allclose(b[:, 1], 0.005, atol=1e-3)


def test_coupling_types():
    # shared node (1) and RC section (2): passive network, steady-state resistance = series of the two conductances
    M3, n = 3, 3 * NR
    base = np.log(np.r_[np.full(n, 0.3), np.full(n, 10.0)])
    for cpl in (1, 2):
        nc, ne = cplNum(M3, NR, cpl)
        p = np.r_[base, np.log(np.full(nc, 0.5))]
        G, C, E = sfNet(p, M3, NR, cpl=cpl)
        assert G.shape == (n + ne, n + ne) and np.all(C > 0)
        assert np.allclose(G, G.T) and np.all(np.linalg.eigvalsh(G) > 0)
    # RC section with a tiny capacitance equals the resistance coupling with R = 1/g_a + 1/g_b
    pR = np.r_[base, np.log(np.full(NR * 3, 1 / (1 / 0.8 + 1 / 0.4)))]
    pT = np.r_[base, np.log(np.tile([0.8, 0.4, 1e-9], NR * 3))]
    t = np.arange(0, 200, 1.0)
    P = np.c_[np.full(len(t), 10.0), np.zeros((len(t), 2))]
    assert np.allclose(sfNet(pR, M3, NR, [P], 1.0)[0], sfNet(pT, M3, NR, [P], 1.0, cpl=2)[0], atol=1e-6)


def test_fit_rc_coupling():
    # cross-heating through a mass between the chips (delayed, S-shaped): the RC section fits it, R alone cannot
    p = np.r_[P_TRUE[0:2 * M * NR], np.log(np.tile([0.5, 0.5, 60.0], NR))]
    t = np.arange(0, 600, 1.0)
    P2 = [np.c_[np.full(len(t), 10.0), np.zeros(len(t))], np.c_[np.zeros(len(t)), np.full(len(t), 10.0)]]
    Y2 = sfNet(p, M, NR, P2, 1.0, cpl=2)
    Tc = [np.zeros_like(y) for y in Y2]
    err = []
    for cpl in (0, 2):
        mdl = _fitNet(P2, Y2, Tc, [t] * 2, M, NR, 2000, 1e4, 4000, None, cpl)
        Yf = sfNet(mdl['p'], M, NR, P2, 1.0, cpl=cpl)
        err.append(np.sqrt(np.mean((np.concatenate(Yf) - np.concatenate(Y2)) ** 2)))
        assert mdl['cpl'] == cpl and mdl['Rcpl'].shape == (NR, M, M)
    assert err[1] < 1e-2 and err[1] < 0.2 * err[0]
