#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         test_design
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
Model designer (src/py/design, gui/core/designer.py) and Study of the Simple view (gui/core/tune.py): heat balance, comparison with
a formula, exactness of the small model, convergence of the mesh, all choices of all kinds, and the files of the reference data.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import adapter as A
from gui.core import compare as C
from gui.core import config as conf
from gui.core import designer as D
from gui.core import tune as T
from gui.core import tutorials as tut
from gui.look.chart_rules import simple_problems
from gui.simple import study as page
from gui.views.designer import _bcRow
from src.py.design import designLib as dl
from src.py.design import designSim as ds
from src.py.design.designMesh import designMesh
from src.py.tools import partModel as pm

# ==============================================================================
# External
# ==============================================================================
import numpy as np
import os
import pytest
import shutil
from scipy.sparse import diags
from scipy.sparse.linalg import splu


#######################################################################################################################
# Functions
#######################################################################################################################
@pytest.fixture
def files():
    """Name of a data set whose files are removed after the test."""
    name = f"part_test{os.getpid()}"
    yield name
    shutil.rmtree(os.path.join(A.ROOT, 'data', 'parts', name), ignore_errors=True)
    for f in (f"config/parts/{name}.xlsx", f"setup/parts/{name}.py", f"{A.CONFIG_DIR}/{name}.json"):
        if os.path.isfile(os.path.join(A.ROOT, f)):
            os.remove(os.path.join(A.ROOT, f))


def example(name):
    return conf.merge(conf.default_config(), tut.load(name))


#######################################################################################################################
# Engine
#######################################################################################################################
@pytest.mark.parametrize('kind', list(dl.KINDS))
def test_model(kind):
    """Heat balance, exact steady state of the small model, and a picture that follows the chart rules."""
    d = dl.defaults(kind)
    s = D.solve(d, 'coarse')
    M, S = s['M'], s['S']
    assert np.isclose(sum(S['q'].values()), S['P'].sum(), rtol=1e-6)
    assert (S['T'] >= M['Ta'] - 1e-9).all() and S['P'].sum() > 0
    Z = ds.zth(s['net'], np.array([s['net']['tauMax'] * 40]))[..., 0]
    assert np.allclose(Z, S['Rth'], rtol=1e-4, atol=1e-6)
    assert np.allclose(S['Rth'], S['Rth'].T, rtol=0.35, atol=0.2 * S['Rth'].max())      # hottest cell and mean of a source differ a little
    a = D.answer(d, s)
    assert not simple_problems(a.fig) and not simple_problems(D.heating(s))
    assert np.isclose(sum(v for _, v in D.path(s)), s['T'].max() - M['Ta'], rtol=0.1)


@pytest.mark.parametrize('kind', list(dl.KINDS))
def test_choices(kind):
    """Every choice and both ends of every number give a model or a sentence."""
    n = 0
    for k, p in dl.PARS[kind].items():
        for v in p['opts'] or (p['lo'], p['hi']):
            d = dl.defaults(kind)
            d['par'][k] = v
            try:
                g = dl.geometry(d)
            except ValueError as e:
                assert len(str(e)) > 20, (k, v)
                continue
            assert g['boxes'] and g['src'], (k, v)
            n += 1
    assert n > len(dl.PARS[kind])


def test_mesh():
    """The normal mesh is close to the fine one."""
    for kind in ('board', 'module', 'sink'):
        a, b = (D.solve(dl.defaults(kind), v, False) for v in ('normal', 'fine'))
        assert abs(a['T'].max() - b['T'].max()) < 0.04 * (b['T'].max() - b['M']['Ta']), kind


def test_formula():
    """A slab with a loss on its whole upper layer: layers in series."""
    A_, P, h = 0.02 * 0.02, 10.0, 1000.0
    box = lambda name, z, mat: dict(name=name, part=name, x=(0.0, 20.0), y=(0.0, 20.0), z=z, mat=mat, k=None, props=None)
    g = dl.geometry(dl.defaults('module'))
    keys = set(g['boxes'][0])
    B = [{**{k: g['boxes'][0][k] for k in keys}, **box('Plate', (0.0, 10.0), 'Al alloy (6063)')},
         {**{k: g['boxes'][0][k] for k in keys}, **box('Layer', (10.0, 11.0), 'Al alloy (6063)')}]
    geo = {'kind': 'module', 'boxes': B, 'src': [{'name': 'Q', 'boxes': ['Layer'], 'P': P, 'Tmax': 150.0, 'text': ''}],
           'bc': {'bottom': {'type': 'h', 'h': h, 'T': 20.0}}, 'main': ('bottom', ''), 'Ta': 20.0}
    S = ds.steady(designMesh(geo, 'fine'))
    k = dl.matProps('Al alloy (6063)')[0]
    want = 20 + P / A_ * (1 / h + 0.010 / k + 0.001 / (2 * k))          # the loss lies in the last millimetre
    assert abs(S['T'].max() - want) < 0.02 * (want - 20)
    geo['bc']['bottom'] = {'type': 'T', 'T': 50.0}                      # constant temperature: no resistance at the surface
    S = ds.steady(designMesh(geo, 'fine'))
    want = 50 + P / A_ * (0.010 / k + 0.001 / (2 * k))
    assert abs(S['T'].max() - want) < 0.02 * (want - 50)
    geo['bc'] = {'bottom': {'type': 'T', 'T': 50.0}, 'top': {'type': 'q', 'q': 5000.0}}                  # 2 W of 10 W leave above
    S = ds.steady(designMesh(geo, 'fine'))
    assert np.isclose(S['q']['top'], 2.0) and np.isclose(S['q']['bottom'], 8.0)
    want = 50 + (P - 2.0) / A_ * (0.010 / k + 0.001 / (2 * k))
    assert abs(S['T'].max() - want) < 0.03 * (want - 50)


@pytest.mark.parametrize('kind', list(dl.KINDS))
@pytest.mark.parametrize('bc', list(dl.BCS))
def test_boundary(kind, bc):
    """Every kind of boundary condition: heat balance, values of the inputs, answer with the condition in words."""
    d = dl.defaults(kind)
    d['par']['bc'] = bc
    t = dl.BCS[bc]
    assert [k for k in dl.shown(kind, d['par'], 'cool') if k in 'hTq'] == ([t] if t != '0' else [])
    assert sum(len(dl.shown(kind, d['par'], g, True)) for g in dl.GROUPS) <= 8
    s = D.solve(d, 'coarse')
    assert np.isclose(sum(s['S']['q'].values()), s['S']['P'].sum(), rtol=1e-6)
    b = s['M']['bc'][s['M']['main'][0]]
    assert b['type'] == t and (t == '0' or b[t] == d['par'][t])
    a = D.answer(d, s)
    assert dl.bcText(b) in a.text and not simple_problems(a.fig) and not simple_problems(D.heating(s))
    if t == 'T':                                                        # the surface has the temperature that was entered
        i = s['M']['gs'][s['M']['main'][0]] > 0
        assert s['S']['T'][i].min() > min(b['T'], 40.0) - 1e-6
    d['par'][{'h': 'h', 'T': 'T', 'q': 'q', '0': 'Ta'}[t]] *= 0.95     # the entered value has an effect
    assert abs(D.solve(d, 'coarse', False)['T'].max() - s['T'].max()) > 0.1


def test_own_surfaces():
    """Own conditions of single surfaces; a model without h and without a temperature is refused."""
    d = dl.defaults('board')
    d['bc'] = {'bottom': {'type': 'T', 'T': 80.0}, 'top': {'type': 'h', 'h': 50.0, 'T': 20.0}, 'open': {'type': '0'}}
    S = D.solve(d, 'coarse')['S']
    assert set(S['q']) == {'bottom', 'top'} and 20 < S['T0'].min() < S['T0'].max() <= 80.0
    row = lambda kind, **v: {'surface': 'x', 'kind': list(dl.BCS)[kind], 'h': np.nan, 'T': np.nan, 'q': np.nan, **v}
    assert _bcRow(row(0), {'type': '0'}, 40.0) == {'type': 'h', 'h': 10.0, 'T': 40.0}       # a new kind starts with usual values
    assert _bcRow(row(1, T=40.0, h=10.0), {}, 40.0) == {'type': 'T', 'T': 40.0}
    assert _bcRow(row(2), {}, 40.0) == {'type': 'q', 'q': 0.0} and _bcRow(row(3, h=5.0), {}, 40.0) == {'type': '0'}
    d['bc'] = {k: {'type': 'q', 'q': 100.0} for k in ('bottom', 'top', 'open')}
    with pytest.raises(ValueError, match="constant temperature"):
        D.solve(d, 'coarse')
    old = {'kind': 'system', 'par': {'air': 'Weak fan', 'W': 90.0}, 'cool': {'top': 12.0}}
    new = dl.upgrade(old)
    assert new['par'] == {'W': 90.0, 'h': 25.0, 'hLow': 15.0} and new['bc'] == {'top': {'type': 'h', 'h': 12.0}} and 'air' in old['par']
    assert dl.geometry(new)['bc']['top'] == {'type': 'h', 'h': 12.0, 'T': 40.0}


def test_transient():
    """The small model follows the full one after a change of the losses."""
    s = D.solve(dl.defaults('sink'), 'coarse')
    M, P = s['M'], np.array([5.0, 20.0])
    dt = s['net']['tauMax'] / 400
    lu, x = splu((diags(M['C'] / dt) + M['G'] / 2).tocsc()), np.zeros(len(M['C']))
    for _ in range(0, 200):                                             # trapezoidal rule with all cells
        x = lu.solve(M['C'] / dt * x - M['G'] @ x / 2 + M['B'] @ P)
    y = np.einsum('ist,s->i', ds.zth(s['net'], np.array([200 * dt])), P)
    assert np.allclose(y, x[s['S']['hot']], rtol=0.01)


def test_ideas():
    """The proposed changes lower the temperature of the critical part."""
    d = dl.defaults('system')
    base = D.solve(d, 'coarse', False)
    assert D.rate(d, base)[0] == 'bad'
    what, ch, dT, left = D.ideas(d)[0]
    d['par'].update(ch)
    assert dT > 5 and left > 0 and D.rate(d, D.solve(d, 'coarse', False))[0] != 'bad'


def test_cycle_of_many_parts():
    net = D.solve(dl.defaults('module'), 'coarse')['net']
    P = pm.genLoad('cycle', net, np.full(4, 50.0), np.arange(400) * 0.1, seed=3)
    assert P.shape == (400, 4) and P.min() >= 0 and P.max() <= 50 * 1.001 and np.linalg.matrix_rank(P - P.mean(0)) >= 2


#######################################################################################################################
# Reference Data
#######################################################################################################################
def run(cfg, mode):
    r = C.evaluate(cfg, mode, conf.load_schema())
    assert not r['error'], r['error']
    return r


def test_two_temperatures(files):
    """Surfaces with different temperatures: every part has its own reference, and the models still fit."""
    d = dl.defaults('board')
    d['bc'] = {'open': {'type': 'h', 'h': 200.0, 'T': 80.0}, 'bottom': {'type': 'T', 'T': 30.0}}
    _, cfg, _ = D.make(d, files, 'curves', Nt=1200, mode='SF')
    assert cfg['Run']['ref'] == ['T_ref_' + n for n in ('Q1', 'Q2', 'L1', 'U1')]
    assert run(conf.merge(conf.default_config(), cfg), 'SF')['rel'] < 3


def test_curves(files):
    f, cfg, _ = D.make(dl.defaults('sink'), files, 'curves', Nt=1200, mode='SF')
    assert all(os.path.isfile(os.path.join(A.ROOT, x)) for x in f)
    assert run(conf.merge(conf.default_config(), cfg), 'SF')['rel'] < 3


@pytest.mark.parametrize('mode, bc', [('KR', 'Heat transfer coefficient'), ('PS', 'Heat transfer coefficient'), ('KR', 'Constant temperature')])
def test_map(files, mode, bc, monkeypatch):
    monkeypatch.setattr(D, 'NMAP', (80, 40))
    d = dl.defaults('module')
    d['par']['bc'] = bc
    _, cfg, _ = D.make(d, files, 'map', mode=mode)
    assert run(conf.merge(conf.default_config(), cfg), mode)['rel'] < 5


def test_store(tmp_path, monkeypatch):
    monkeypatch.setattr(D, 'FOLDER', str(tmp_path))
    monkeypatch.setattr(A, 'ROOT', str(tmp_path))
    d = dl.defaults('trafo')
    d['mat'] = {}
    D.store(d, "My core")
    assert D.load(D.stored()[0]) == d
    d['par']['unknown'] = 1
    D.store(d, "bad")
    with pytest.raises(ValueError):
        D.load('bad')


#######################################################################################################################
# Compare and Study
#######################################################################################################################
def test_compare_without_dependence():
    """Resistances that follow a flow need a column of the flow; the comparison goes on with constant ones."""
    cfg = example('design_study')
    cfg['Mdl']['rc']['dep'], cfg['Run']['dep'] = 1, ''
    for m in ('RC', 'SF'):
        assert C.config(cfg, m)['Mdl']['rc']['dep'] == 0
    cfg['Mdl']['rc']['K'] = 1
    for m in ('RC', 'SF'):
        r = C.evaluate(cfg, m, conf.load_schema())
        assert not r['error'] and np.isfinite(r['mae']) and r['fix'] == (m == 'RC')


@pytest.mark.parametrize('q', list(page.Q))
def test_values(q):
    """Every question has values for its example, and every value changes the configuration."""
    cfg = example(page.Q[q]['tut'])
    m = page.Q[q]['mode']
    assert T.fits(cfg, q)[m] == ''
    L = T.values(cfg, q, m)
    assert len(L) >= 3
    try:
        S = {str(T.change(cfg, q, m, v)) for v, _ in L}
    finally:
        shutil.rmtree(os.path.join(A.ROOT, 'data', T.TMP), ignore_errors=True)
    assert len(S) == len(L)


def test_pick():
    row = lambda rel, err=None: dict(name=f"{rel}", value=rel, error=err, mae=rel / 2, rel=rel, max=rel, span=50.0, time=1.0)
    assert T.pick([row(9), row(2), row(1)], 5) == (1, True)
    assert T.pick([row(2), row(9), row(1), row(1)], 5) == (2, True)     # the first value was good by chance
    assert T.pick([row(9), row(7)], 5) == (1, False)
    assert T.pick([row(9, 'x')], 5) == (None, False)
    assert T.weak([row(1), row(9), row(2), row(1.5)], 5) == [3, 2]


@pytest.mark.parametrize('q', list(page.Q))
@pytest.mark.parametrize('tol', [0.5, 5.0])
def test_answer(q, tol):
    """Texts and chart for good and for bad results."""
    rows = [dict(name=n, value=n, error=None, mae=v, rel=2 * v, max=3 * v, span=50.0, time=1.0) for n, v in (('a', 2.0), ('b', 1.0), ('c', 0.9))]
    a, _ = page.answer({'rows': rows, 'mode': 'SF', 'use': True}, q, tol)
    assert a.level == ('good' if tol > 1 else 'bad') and not simple_problems(a.fig), simple_problems(a.fig)


def test_study():
    """The example of the first question: two RC pairs are enough."""
    cfg = example('design_study')
    L = T.values(cfg, 'detail', 'SF')[:3]
    rows, use = T.study(cfg, 'detail', 'SF', L, conf.load_schema())
    assert use and T.pick(rows, 3.0) == (1, True), rows


#######################################################################################################################
# References
#######################################################################################################################
