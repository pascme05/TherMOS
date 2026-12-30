#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         test_foster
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
Unit tests of the Foster model extensions (run with 'python -m pytest src/tests'): exact simulation on any time grid,
robust fit on log-spaced data, negative resistances, the Zth matrix and resistances that depend on a volume flow.
Every test uses synthetic data of a known network.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
from src.py.numeric.simFoster import simFoster
from src.py.numeric.fitFoster import fitFoster, fitFosterDep, simDep
from src.py.general.calcDep import depFac, depParse, depCfg

import numpy as np
import pytest


#######################################################################################################################
# Data
#######################################################################################################################
R_TRUE = np.array([0.05, 0.2, 0.4, 0.8])
TAU_TRUE = np.array([1e-5, 1e-3, 1e-1, 1e2])
T_LOG = np.r_[0, np.logspace(-6, 3, 181)]


def _zth(R, tau, t):
    return np.sum(R[None, :] * (1 - np.exp(-t[:, None] / tau[None, :])), axis=1)


#######################################################################################################################
# Tests
#######################################################################################################################
def test_simFoster_grids():
    # uniform grid: lfilter path equals the step-by-step path (time-varying parameters with constant values)
    t = np.arange(400) * 0.5
    P = np.sin(t / 7) + 1.5
    R, tau = np.array([0.1, 0.5, 1.0]), np.array([1.0, 10.0, 80.0])
    a = simFoster(R, tau, P, 0.5)[0]
    b = simFoster(np.tile(R, (len(t), 1)), tau, P, t)[0]
    assert np.allclose(a, b, atol=1e-12)
    # log grid: exact step response
    T = simFoster(R_TRUE, TAU_TRUE, np.full(len(T_LOG), 2.0), T_LOG)[0]
    assert np.allclose(T, 2 * _zth(R_TRUE, TAU_TRUE, T_LOG), atol=1e-12)
    # piece-wise constant losses on an irregular grid against a fine uniform grid with the same held losses
    ti = np.sort(np.r_[0, np.random.default_rng(3).uniform(0, 50, 300), 50])
    Pi = np.random.default_rng(4).uniform(0, 10, len(ti))
    tf = np.linspace(0, 50, 500001)
    Pf = Pi[np.clip(np.searchsorted(ti, tf, side='right') - 1, 0, len(ti) - 1)]
    ref = np.interp(ti, tf, simFoster(R, tau, Pf, tf[1])[0])
    assert np.allclose(simFoster(R, tau, Pi, ti)[0], ref, atol=1e-3)


def test_fit_log_grid():
    y = _zth(R_TRUE, TAU_TRUE, T_LOG) * (1 + 0.002 * np.random.default_rng(1).standard_normal(len(T_LOG)))
    f = fitFoster([{'t': T_LOG, 'P': np.ones((len(T_LOG), 1)), 'y': y}], 4, {'neg': 0, 'wLog': 2, 'nStart': 3})
    assert np.allclose(f['tau'][0], TAU_TRUE, rtol=0.02)
    assert np.allclose(f['R'][0], R_TRUE, rtol=0.02)
    assert np.all(np.diff(f['tau'][0]) > 0)


def test_fit_negative():
    # cross-coupling impedance with a delayed rise (difference of two exponentials)
    t = np.r_[0, np.logspace(-2, 3, 120)]
    y = 0.5 * (1 - np.exp(-t / 50)) - 0.5 * (1 - np.exp(-t / 5)) + 0.3 * (1 - np.exp(-t / 300))
    p = [{'t': t, 'P': np.ones((len(t), 1)), 'y': y}]
    fp = fitFoster(p, 2, {'neg': 0, 'nStart': 3})
    fn = fitFoster(p, 2, {'neg': 1, 'nStart': 3})
    assert fn['rmse'] < 0.2 * fp['rmse']
    assert np.any(fn['R'] < 0)


def test_fit_matrix():
    Rm = np.array([[[0.5, 1.0], [0.0, 0.3]], [[0.0, 0.3], [0.4, 1.2]]])
    tm = np.array([[[2.0, 40.0], [1.0, 60.0]], [[1.0, 60.0], [3.0, 50.0]]])
    t = np.arange(0, 600, 1.0)
    prof = []
    for P in (np.c_[np.ones(len(t)) * 10, np.zeros(len(t))], np.c_[np.zeros(len(t)), np.ones(len(t)) * 10],
              np.c_[5 + 5 * np.sin(t / 30), 5 + 5 * np.cos(t / 45)]):
        y = [sum(simFoster(Rm[j, i], tm[j, i], P[:, i], t)[0] for i in range(2)) for j in range(2)]
        prof.append((P, y))
    for j in range(2):
        f = fitFoster([{'t': t, 'P': P, 'y': y[j]} for P, y in prof], 2, {'neg': 0, 'nStart': 3})
        assert np.allclose(np.sum(f['R'], axis=1), np.sum(Rm[j], axis=1), rtol=0.02, atol=0.01)
        assert f['rmse'] < 1e-3


def test_fit_flow_dependence():
    R, tau = np.array([[0.1, 0.3, 0.2]]), np.array([[2.0, 30.0, 300.0]])
    dep = {'idx': [2], 'law': 2, 'x0': 4.0, 'b': np.array([[-0.8]]), 'var': 'Vdot'}
    t = np.arange(0, 2000, 2.0)
    prof = []
    for V in (2.0, 4.0, 8.0):
        P = np.ones((len(t), 1)) * 20
        x = np.full(len(t), V)
        prof.append({'t': t, 'P': P, 'y': simDep(R, tau, P, t, x, dep), 'x': x})
    f = fitFoster(prof, 3, {'neg': 0, 'nStart': 3})
    fd = fitFosterDep(prof, f, {'idx': [2], 'law': 2, 'var': 'Vdot'}, {'neg': 0})
    x0 = fd['dep']['x0'][0]
    assert abs(fd['dep']['b'][0, 0] - (-0.8)) < 0.05
    assert np.isclose(fd['R'][0, 2] * depFac(4.0, x0, fd['dep']['b'][0], 2), 0.2, rtol=0.03)
    assert fd['rmse'] < 0.1 * f['rmse']


def test_fit_two_variables():
    # flow (power law) and coolant temperature (linear law) acting on the slowest pair
    R, tau = np.array([[0.1, 0.3, 0.2]]), np.array([[2.0, 30.0, 300.0]])
    dep = {'idx': [2], 'law': [2, 1], 'x0': [4.0, 50.0], 'b': np.array([[[-0.8, 0.004]]]), 'var': ['Vdot', 'Tc']}
    t = np.arange(0, 2000, 2.0)
    prof = []
    for V, Tc in ((2.0, 30.0), (4.0, 70.0), (8.0, 30.0), (8.0, 70.0), (4.0, 50.0)):
        P = np.ones((len(t), 1)) * 20
        x = np.column_stack([np.full(len(t), V), np.full(len(t), Tc)])
        prof.append({'t': t, 'P': P, 'y': simDep(R, tau, P, t, x, dep), 'x': x})
    f = fitFoster(prof, 3, {'neg': 0, 'nStart': 3})
    fd = fitFosterDep(prof, f, {'idx': [2], 'law': [2, 1], 'var': ['Vdot', 'Tc']}, {'neg': 0})
    b = fd['dep']['b'][0, 0]
    assert abs(b[0] - (-0.8)) < 0.05 and abs(b[1] - 0.004) < 5e-4
    assert fd['rmse'] < 0.1 * f['rmse']


def test_two_variables_collinear():
    # flow and temperature always change together: the law is not identifiable and is not fitted
    R, tau = np.array([[0.1, 0.3]]), np.array([[2.0, 100.0]])
    t = np.arange(0, 1000, 2.0)
    prof = []
    for V in (2.0, 4.0, 8.0):
        P = np.ones((len(t), 1)) * 20
        x = np.column_stack([np.full(len(t), V), np.full(len(t), 10 * V)])
        prof.append({'t': t, 'P': P, 'y': simDep(R, tau, P, t, None, None), 'x': x})
    f = fitFoster(prof, 2, {'neg': 0, 'nStart': 2})
    fd = fitFosterDep(prof, f, {'idx': [1], 'law': [2, 2], 'var': ['Vdot', 'Tc']}, {'neg': 0})
    assert fd['dep']['fitted'] == 0


def test_depCfg_two():
    para = {'Mdl': {'rc': {'dep': 1, 'depIdx': 'last', 'depLaw': '2;1'}}}
    d = depCfg(para, 'rc', {'dep': 'Vdot;Tc1'}, 3)
    assert d == {'idx': [2], 'law': [2, 1], 'var': ['Vdot', 'Tc1']}
    assert depCfg(para, 'rc', {'dep': ['Vdot']}, 3)['law'] == [2]
    para['Mdl']['rc']['depLaw'] = 2.1                                   # Excel: '2,1' read as 2.1
    assert depCfg(para, 'rc', {'dep': 'Vdot;Tc1'}, 3)['law'] == [2, 1]
    para['Mdl']['rc']['depLaw'] = 3
    assert depCfg(para, 'rc', {'dep': 'Vdot;Tc1'}, 3)['law'] == [3, 3]
    with pytest.raises(SystemExit):                                     # own temperature not allowed
        depCfg(para, 'rc', {'dep': 'Vdot;T'}, 3)


def test_depParse():
    assert depParse(3, 4) == [2]
    assert depParse('1;3', 4) == [0, 2]
    assert depParse(1.3, 4) == [0, 2]
    assert depParse('last', 5) == [4]
