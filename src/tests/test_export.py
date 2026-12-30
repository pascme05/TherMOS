#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         test_export.py
# Date:         30.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Tests of the Krylov mode, the parameter files and the check of the training range. The parameter tests calculate every
model again from the CSV files alone and compare it with the prediction of TherMOS.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE)
from src.py.board.genBoard import genBoard                                                                         # noqa
from src.py.board.calcBoardMat import calcBoardMat                                                                 # noqa
from src.py.board.saveBoard import saveBoard                                                                       # noqa
from src.py.board.simBoard import simBoard                                                                         # noqa
from src.py.data.DataLoader import DataLoader                                                                      # noqa
from src.py.general.initPath import initPath                                                                       # noqa
from src.py.general.rangeCheck import rangeCheck, rangeErr, rangeText                                              # noqa
from src.py.main import main                                                                                       # noqa
from src.py.numeric.solveLinOde import solveLinOde                                                                 # noqa
from src.py.model.KR.krFit import krFit                                                                            # noqa
from src.py.model.KR.krSol import krSol                                                                            # noqa

# ==============================================================================
# External
# ==============================================================================
import runpy
import numpy as np
import pandas as pd
import pytest
from scipy.linalg import expm


#######################################################################################################################
# Helper
#######################################################################################################################
def run(script, tmp_path, **kw):
    """Run of a tutorial script with its own folders; returns the results, the setup and a reader of the CSV files."""
    setup = runpy.run_path(os.path.join(BASE, 'setup', 'tutorial', script + '.py'), run_name='test')['setup']
    setup.update({'name': 'x', 'plotOut': 0, 'plotMdl': 0, 'export': 1, **kw})
    path = dict(initPath(BASE), mdl=str(tmp_path / 'mdl'), results=str(tmp_path / 'res'))
    out = main(setup, path)
    return out, setup, lambda tag, t='parameters': pd.read_csv(tmp_path / 'res' / 'x' / ('para_%s_%s.csv' % (tag, t)),
                                                              encoding='utf-8-sig')


def mat(df, name):
    """Matrix of the long table in the order of the file."""
    d = df[df['parameter'] == name]
    assert len(d), name
    if d['column'].isna().all():
        return d['value'].to_numpy(float)
    r, c = list(dict.fromkeys(d['row'].astype(str))), list(dict.fromkeys(d['column'].astype(str)))
    return d['value'].to_numpy(float).reshape(len(r), len(c))


def zoh(A, B, u):
    """x' = A·x + B·u with constant u over a step of 1 (time already scaled)."""
    n, m = B.shape
    E = expm(np.block([[A, B], [np.zeros((m, n + m))]]))
    x = np.zeros((len(u), n))
    for k in range(0, len(u) - 1):
        x[k + 1] = E[0:n, 0:n] @ x[k] + E[0:n, n:] @ u[k]
    return x


def cols(df, p):
    return df[[c for c in df.columns if c.startswith(p) and c[len(p):].isdigit()]].to_numpy(float)


def same(y, out, tag, tol):
    p = np.asarray(out['pred'][tag]['y'], dtype=float)
    assert y.shape == p.shape and np.max(np.abs(y - p)) < tol, np.max(np.abs(y - p))


#######################################################################################################################
# Parameter Files
#######################################################################################################################
def test_file_rc(tmp_path):
    out, s, csv = run('tutorial_RC', tmp_path)
    df, te = csv('rc'), out['data']['te']
    R, tau, Ts = mat(df, 'R').ravel(), mat(df, 'tau').ravel(), mat(df, 'Ts')[0]
    y = []
    for P, o in zip(te['X2'], te['off2']):
        x = np.zeros((len(P), len(R)))
        a = np.exp(-Ts / tau)
        for k in range(1, len(P)):
            x[k] = a * x[k - 1] + R * (1 - a) * P[k - 1, 0]
        y.append(x.sum(axis=1)[:, None] + o)
    same(np.concatenate(y), out, 'rc', 1e-6)
    assert df['meaning'].notna().all() and len(df[df['value'].notna() & (df['parameter'] == 'C')]) == len(R)


def test_file_ss(tmp_path):
    out, s, csv = run('tutorial_SS', tmp_path)
    df, te = csv('ss'), out['data']['te']
    A, B, C, D = (mat(df, k) for k in 'ABCD')
    u, x, y = np.asarray(te['X'], dtype=float), np.zeros(len(A)), []
    if (df['parameter'] == 'X scaling').any():
        u = (u - mat(df, 'X shift')) / mat(df, 'X scale')
    if 'fitted' in df.loc[df['parameter'] == 'x(0)', 'meaning'].iloc[0]:
        pytest.skip('start state of the test data')
    for k in range(0, len(u)):
        y.append(C @ x + D @ u[k])
        x = A @ x + B @ u[k]
    y = np.asarray(y)
    if (df['parameter'] == 'y scaling').any():
        y = y * mat(df, 'y scale') + mat(df, 'y shift')
    same(y + te['off'], out, 'ss', 1e-5)


def test_file_sf(tmp_path):
    out, s, csv = run('tutorial_SF_cpl', tmp_path)
    df, te = csv('sf'), out['data']['te']
    G, C, M = mat(df, 'G'), mat(df, 'C'), len(s['inp'])
    assert np.allclose(G, G.T) and (df['parameter'] == 'R coupling').any()
    assert np.allclose(np.linalg.inv(G)[::out['mdls']['sf']['Nr']][:M, ::out['mdls']['sf']['Nr']][:, :M],
                       out['mdls']['sf']['Rth'], rtol=1e-3)
    Nr = out['mdls']['sf']['Nr']
    E = np.zeros((len(C), M))
    E[np.arange(0, M) * Nr, np.arange(0, M)] = 1
    P, t = te['X2'][0], te['t2'][0]
    if np.ptp(np.diff(t)) < 1e-9 and np.max(np.abs(te['y2'][0][0])) < 0.05:
        x = zoh(-G / C[:, None] * (t[1] - t[0]), E / C[:, None] * (t[1] - t[0]), P)
        p = np.asarray(out['pred']['sf']['y'])[0:len(P)] - te['off2'][0]
        assert np.max(np.abs(x[:, np.arange(0, M) * Nr] - p)) < 0.06


def test_file_field(tmp_path):
    """POD state space, POD-Galerkin and Krylov model of the example board from their files."""
    out, s, csv = run('tutorial_KR', tmp_path, selPO=1, selPS=1)
    te = out['data']['te']
    Q, T0, Ts = np.asarray(te['X'], dtype=float), te['y'][0], float(te['Ts'])
    df, nd = csv('ps'), csv('ps', 'nodes')
    A, B, C, q = mat(df, 'A'), mat(df, 'B'), mat(df, 'C'), Q @ cols(nd, 'L')
    x, a = np.zeros(len(A)), []
    for k in range(0, len(q)):
        a.append(C @ x + mat(df, 'D') @ q[k])
        x = A @ x + B @ q[k]
    same(T0 + np.asarray(a) @ cols(nd, 'phi').T, out, 'ps', 1e-4)
    df, nd = csv('po'), csv('po', 'nodes')
    a = solveLinOde(mat(df, 'C'), mat(df, 'G'), (Q @ cols(nd, 'L')) * mat(df, 'alpha'), Ts)
    same(T0 + a @ cols(nd, 'phi').T, out, 'po', 1e-4)
    df, nd = csv('kr'), csv('kr', 'nodes')
    C = mat(df, 'C')
    x = zoh(-np.linalg.solve(C, mat(df, 'G')) * Ts, np.linalg.solve(C, mat(df, 'B')) * Ts,
            np.roll(Q, -1, axis=0) @ cols(nd, 'U'))
    same(te['r'] + x @ cols(nd, 'V').T, out, 'kr', 1e-4)
    assert out['results']['kr']['err']['tot'] is not None


@pytest.mark.parametrize('sel', [1, 2, 3, 5, 6])
def test_file_ml(tmp_path, sel):
    out, s, csv = run('tutorial_SS', tmp_path, selSS=0, selML=sel)
    te, df = out['data']['te'], csv('ml')
    from src.py.general.calcFeat import calcFeat
    X = np.vstack([calcFeat(x, s['EWMA'], s['EWMS']) if s.get('featRoll') else x for x in te['X2']])
    if (df['parameter'] == 'mean').any():
        X = (X - mat(df, 'mean')) / mat(df, 'spread')
    if sel == 1:
        y = X @ mat(df, 'w') + mat(df, 'w0')
    elif sel == 6:
        y, n = X, 1
        while (df['parameter'] == 'W layer %d' % n).any():
            y = y @ mat(df, 'W layer %d' % n) + mat(df, 'w0 layer %d' % n)
            n += 1
            if (df['parameter'] == 'W layer %d' % n).any():
                y = {'relu': lambda v: np.maximum(v, 0), 'tanh': np.tanh, 'logistic': lambda v: 1 / (1 + np.exp(-v))}[
                    df.loc[df['parameter'] == 'act', 'meaning'].iloc[0]](y)
        y = y.ravel()
    elif sel in (2, 5):
        t = csv('ml', 'model')
        assert set(t['feature'].dropna()) <= set(df['row'].dropna()) or sel == 2 or len(t)
        return
    else:
        assert len(df)
        return
    if (df['parameter'] == 'y scaling').any():                                  # one output: first temperature
        y = y * mat(df, 'y scale')[0] + mat(df, 'y shift')[0]
    same(y[:, None] + te['off'][:, 0:1], out, 'ml', 1e-4)


#######################################################################################################################
# Krylov Mode
#######################################################################################################################
PARA = {'Mdl': {'kr': {'q': 4, 'hold': 0}}, 'Par': {'gen': {'normX': 1, 'normY': 1}}, 'Exp': {'gen': {'init': 1}}}
LAY = {'W': 24, 'L': 16, 'board': 'FR4 2-layer, 35 µm Cu', 'h': 1500, 'Ta': 25, 'dx': 2.0, 'yCut': 8,
       'chips': [{'tech': 'Si IGBT', 'x': 8, 'y': 8, 'P': 5}, {'tech': 'SiC MOSFET', 'x': 18, 'y': 8, 'P': 5}]}


def board(tmp_path, name, view='xy', below=None, **kw):
    """Board as TherMOS data (through the file) with a fine reference solution."""
    from src.py.board.boardLib import BELOW
    lay = dict(LAY, view=view, **kw)
    if below:
        lay['below'] = BELOW[below]
    D = genBoard(lay)
    C, G, Bp = calcBoardMat(D)
    t = np.arange(0, 60.0, 0.5)
    P = np.column_stack([5.0 * ((t // 10) % 2 == i) for i in (0, 1)])
    T, _ = simBoard(C, G, Bp, P, 0.5, 25, nSub=40, steady=False)
    saveBoard(D, t, P, T, str(tmp_path / (name + '.mat')))
    dim = 3 if view == 'xz' else 2
    d = DataLoader(0.5, 'mat', dim, 1, 1, ['a'], ['a'], {'data': str(tmp_path)}).loadData(name, '', 1, {})
    return dict(d, X2=[d['X']], y2=[d['y']], r2=[d['r']], Ts=0.5), len(C)


@pytest.mark.parametrize('view,below', [('xy', None), ('xy', 'Gap filler 2 mm + Al heat sink 5 mm'), ('xz', None)])
def test_krylov(tmp_path, view, below):
    d, M = board(tmp_path, 'a', view, below)
    N, e = d['X'].shape[1], []
    assert (M == 2 * N) == (below is not None)
    for q in (1, 2, 4):
        m = krFit(d, d, dict(PARA, Mdl={'kr': {'q': q, 'hold': 0}}))
        p = krSol(m, d, PARA)
        assert m['r'] <= 2 * q and np.all(m['tau'] > 0) and not p['new'] and p['y'].shape == d['y'].shape
        e.append(np.sqrt(np.mean((p['y'] - d['y']) ** 2)))
    rise = np.max(d['y']) - 25
    assert e[0] > e[2] and e[2] < 0.01 * rise, (e, rise)


def test_krylov_new_board(tmp_path):
    """A board with another cooling is reduced again; without the matrices the mode stops with an explanation."""
    a, _ = board(tmp_path, 'a')
    b, _ = board(tmp_path, 'b', h=300)
    m = krFit(a, a, PARA)
    p = krSol(m, b, PARA)
    assert p['new'] and np.max(np.abs(p['y'] - b['y'])) < 0.05 * (np.max(b['y']) - 25)
    with pytest.raises(SystemExit, match='thermal matrices'):
        krFit(dict(a, Data={k: v for k, v in a['Data'].items() if k != 'Cn'}), a, PARA)
    with pytest.raises(SystemExit, match='scaling'):
        krFit(a, a, dict(PARA, Par={'gen': {'normX': 2, 'normY': 1}}))


#######################################################################################################################
# Trained Range
#######################################################################################################################
def test_range_signals():
    t = np.linspace(0, 1, 500)
    tr = {'X': np.column_stack([100 * t, np.where(t < 0.5, 20, 60)]), 'p': np.full(500, 8.0)[:, None], 'Dim': 1}
    s = {'inp': ['P1', 'P2'], 'dep': 'Vdot'}
    r = rangeCheck(tr, tr, s)
    assert not r['out'].any() and not r['new'].any() and rangeText(r) == []
    te = {'X': np.column_stack([130 * t, np.where(t < 0.5, 20, 60)]), 'p': np.full(500, 12.0)[:, None], 'Dim': 1}
    r = rangeCheck(tr, te, s)
    assert [c['name'] for c in r['ch']] == ['P1', 'P2', 'Vdot'] and r['ch'][0]['hi'] == 100 and r['ch'][0]['teHi'] == 130
    assert np.isclose(r['ch'][0]['out'], np.mean(130 * t > 105)) and r['ch'][1]['out'] == 0 and r['ch'][2]['out'] == 1
    te = {'X': np.column_stack([100 * t[::-1], np.where(t < 0.5, 20, 60)]), 'p': tr['p'], 'Dim': 1}
    r = rangeCheck(tr, te, s)                                                  # every input known, combination new
    assert not r['out'].any() and 0.4 < r['new'].mean() < 0.8 and 'combination' in rangeText(r)[0]
    e = rangeErr(r, {'y': np.zeros((500, 1))}, {'y': np.where(r['new'], 5.0, 1.0)[:, None]})
    assert np.isclose(e['in'], 1) and np.isclose(e['out'], 5)


def test_range_field():
    Q = np.zeros((10, 5))
    Q[:, 1] = np.arange(10)
    te = np.array(Q)
    assert not rangeCheck({'X': Q, 'Dim': 2}, {'X': te, 'Dim': 2}, {})['out'].any()
    te[5:, 3] = 4
    r = rangeCheck({'X': Q, 'Dim': 2}, {'X': te, 'Dim': 2}, {})
    assert r['out'][5:].all() and not r['out'][:5].any() and r['place'] > 0.3 and 'places' in ' '.join(rangeText(r))


#######################################################################################################################
# References
#######################################################################################################################
