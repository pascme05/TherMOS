#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         test_compress.py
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
Tests of the step "make the model smaller": the smaller models keep the steady state, the networks keep their output when
nothing is removed, 8-bit models survive the file, and a complete run stores a model that a second run can load.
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
from src.py.general.initPath import initPath                                                                       # noqa
from src.py.main import main                                                                                       # noqa
from src.py.model import compress as cp                                                                            # noqa
from src.py.model.DL.dlNet import ARCHS, dlNet                                                                     # noqa
from src.py.numeric.simSS import simSS                                                                             # noqa
from src.py.tools import partLib as pl, partModel as pm                                                            # noqa

# ==============================================================================
# External
# ==============================================================================
import shutil
import numpy as np
import pytest
import torch


#######################################################################################################################
# Physical Models
#######################################################################################################################
def test_rc_pairs():
    R, tau = np.array([0.1, 0.2, 0.3, 0.25, 0.15]), np.array([1e-3, 5e-3, 0.05, 0.08, 1.0])
    t = np.logspace(-4, 1, 100)
    last = 0
    for K in (4, 3, 2, 1):
        r, ta = cp.mergeRC(R, tau, K)
        e = np.max(np.abs(cp._z(r, ta, t) - cp._z(R, tau, t)))
        assert len(r) == K and np.isclose(r.sum(), R.sum()) and np.all(r > 0) and np.all(ta > 0) and e >= last - 1e-3
        last = e
    r, ta = cp.mergeRC(R, tau, 4)
    assert np.max(np.abs(cp._z(r, ta, t) - cp._z(R, tau, t))) < 0.005
    r, _ = cp.mergeRC([0.5, -0.2, 0.3], [1.0, 0.2, 0.05], 2)                    # opposite pair (coupling)
    assert np.isclose(r.sum(), 0.6)


def test_balanced_truncation():
    rng = np.random.default_rng(1)
    Q = np.linalg.qr(rng.normal(size=(5, 5)))[0]
    s = {'A': Q @ np.diag([0.99, 0.95, 0.8, 0.3, 0.1]) @ Q.T, 'B': rng.normal(size=(5, 2)), 'C': rng.normal(size=(3, 5)),
         'D': np.zeros((3, 2))}
    dc = lambda q: q['C'] @ np.linalg.solve(np.eye(len(q['A'])) - q['A'], q['B']) + q['D']
    u = rng.uniform(size=(500, 2))
    y0, e = simSS(s['A'], s['B'], s['C'], s['D'], u)[0], []
    for n in (4, 3, 2, 1):
        q, h = cp.truncSS(s, n)
        assert q['A'].shape == (n, n) and np.allclose(dc(q), dc(s)) and np.all(np.diff(h) <= 1e-12)
        e.append(np.sqrt(np.mean((simSS(q['A'], q['B'], q['C'], q['D'], u)[0] - y0) ** 2)))
    assert e[0] < e[-1] and e[0] < 0.1 * np.std(y0)
    with pytest.raises(ValueError):
        cp.truncSS(dict(s, A=np.eye(5) * 1.01), 2)


def test_ladder():
    M, Nr = 2, 3
    p = np.log(np.r_[0.1, 0.3, 1.0, 0.2, 0.3, 0.8, 0.1, 1.0, 20.0, 0.1, 2.0, 30.0, 1e-3, 0.05, 0.5])
    m = {'type': 'net', 'p': p, 'Nr': Nr, 'M': M, 'dep': None, 'cpl': 0, 'Rth': np.zeros((2, 2))}
    c, _ = cp._sf(m)
    t = np.logspace(-2, 3, 40)
    z0 = cp._sfStep(p, M, Nr, t)
    assert [n for n, _ in c] == ['2 stages', '1 stage']
    e = [np.max(np.abs(cp._sfStep(a['p'], M, a['Nr'], t) - z0)) / z0.max() for _, a in c]
    assert e[0] < 0.07 and e[1] < 0.25                                         # optimum of 12 starts: 0.064 and 0.21
    assert cp._sf(dict(m, cpl=2))[0] == []


#######################################################################################################################
# Neural Networks
#######################################################################################################################
def _nets():
    for sel in (1, 2, 3):
        for seq in (0, 4):
            yield f"{sel}-{seq}", dlNet(sel, 3, 2, seq, np.zeros(3), np.ones(3))
    for n, a in ARCHS.items():
        yield n, dlNet(1, 3, 2, 0, np.zeros(3), np.ones(3), arch=a)
    yield 'GRU norm', dlNet(1, 3, 2, 4, np.zeros(3), np.ones(3), arch={'body': [
        dict(ARCHS['GRU']['body'][0], norm=True), dict(ARCHS['CNN']['body'][0]), dict(ARCHS['CNN']['body'][1], type='dense', norm=True)],
        'head': [16, 8], 'pool': 'max'})


@pytest.mark.parametrize('name,net', list(_nets()), ids=lambda x: x if isinstance(x, str) else '')
def test_prune(name, net):
    net.eval()
    x = torch.randn(5, 20, 3)
    n = lambda q: sum(p.numel() for p in q.parameters())
    with torch.no_grad():
        full = cp.pruneNet(net, 1.0)
        assert torch.allclose(full(x), net(x), atol=1e-5)                      # nothing removed: same output
        small = cp.pruneNet(net, 0.25)
        assert small(x).shape == net(x).shape and n(small) < n(net)
        assert cp.pruneNet(small, 0.5)(x).shape == net(x).shape                # twice in a row


def test_dead_channels():
    """Channels without weight are removed first and the output stays the same."""
    net = dlNet(1, 3, 2, 0, np.zeros(3), np.ones(3), arch={'body': [dict(ARCHS['LSTM']['body'][0], units=8)], 'head': [8]})
    with torch.no_grad():
        net.head[0].weight[:, [1, 3, 5, 6]] = 0
        c = net.body[0].core
        c.weight_hh_l0[:, [1, 3, 5, 6]] = 0
        net.head[2].weight[:, [0, 2, 4, 7]] = 0
        x = torch.randn(2, 12, 3)
        assert torch.allclose(cp.pruneNet(net, 0.5)(x), net(x), atol=1e-5)


def test_eight_bits(tmp_path):
    net = dlNet(3, 3, 2, 0, np.zeros(3), np.ones(3)).eval()
    m = cp.quantize({'sys': net, 'W': 20, 'seq': 0})
    x = torch.randn(4, 20, 3)
    f8, f32 = str(tmp_path / 'a.pt'), str(tmp_path / 'b.pt')
    torch.save(cp.pack(m), f8)
    torch.save({'sys': net}, f32)
    q = cp.unpack(torch.load(f8, weights_only=False))
    with torch.no_grad():
        assert torch.allclose(q['sys'](x), m['sys'](x), atol=1e-6)
        assert torch.max(torch.abs(m['sys'](x) - net(x))) < 0.05
    assert os.path.getsize(f8) < 0.45 * os.path.getsize(f32)
    assert cp._kB('dl', m, 0) < 0.3 * cp._kB('dl', {}, sum(p.numel() for p in net.parameters()))


#######################################################################################################################
# Complete Runs
#######################################################################################################################
@pytest.fixture(scope='module')
def root(tmp_path_factory):
    """Toolkit folder with one data set of the part library."""
    r = str(tmp_path_factory.mktemp('small'))
    for f in ('config/default/default.xlsx', 'setup/start.py'):
        os.makedirs(os.path.dirname(os.path.join(r, f)), exist_ok=True)
        shutil.copyfile(os.path.join(BASE, f), os.path.join(r, f))
    for d in ('mdl', 'results'):
        os.makedirs(os.path.join(r, d))
    n = pm.partNet(pl.load('switch')['2MBI300XBE120'])
    Ts, P = pm.timeStep(n), pm.nomLoss(n)
    t = np.arange(600) * Ts
    sets = {s: pm.genData(n, pm.genLoad('random', n, P, t, seed=i), t, seed=i) for i, s in enumerate(pm.SETS)}
    para = {**pm.trainPara(n, Ts), ('Mdl', 'ss', 'K'): 5, ('Mdl', 'rc', 'K'): 2, ('Mdl', 'rc', 'mimo'): 2,
            ('Mdl', 'dl', 'W'): 40, ('Mdl', 'dl', 'epoch'): 20, ('Par', 'gen', 'normY'): 1, ('Mdl', 'dl', 'batch'): 64, ('Mdl', 'dl', 'stride'): 2,
            ('Mdl', 'dl', 'seq'): 0, ('Mdl', 'dl', 'valFreq'): 5, ('Mdl', 'dl', 'initLr'): 3e-3}
    pm.writeData('demo', n, sets, pm.runSetup('demo', n), para, r)
    return r, pm.runSetup('demo', n, plotOut=0, small=1, smallErr=1.0, smallEp=1), pm.quickModel(n, Ts)


@pytest.mark.parametrize('tag,sel', [('rc', {'selRC': 1}), ('ss', {'selSS': 1}), ('sf', {'selSF': 2}), ('dl', {'selDL': 2}),
                                     ('pi', {'selPI': 1})])
def test_run(root, tag, sel):
    r, run, ready = root
    run = dict(run, selSS=0, **{k: v for k, v in sel.items() if k != 'selSS'}) if 'selSS' not in sel else dict(run)
    run = dict(run, smallErr=30.0 if tag in ('dl', 'pi') else 3.0)
    res = main(dict(run), initPath(r))
    s = res['small'][tag]
    rows, i = s['rows'], s['pick']
    assert len(rows) > 1 and s['own'] and i is not None
    assert np.isclose(rows[0]['errTest'], np.sqrt(np.mean((res['pred'][tag]['y'] - res['grt'][tag]['y']) ** 2)), rtol=1e-3)
    assert rows[i]['kB'] == min(q['kB'] for q in rows[1:] if q['errVal'] <= s['limit']) < rows[0]['kB']
    ext = '.pt' if tag in ('dl', 'pi') else '.pkl'
    src = os.path.join(r, 'mdl', f'mdl_{tag}_demo_small{ext}')
    assert os.path.isfile(src)
    res2 = main(dict(run, name='demo_small', train=0, small=0), initPath(r))
    e = np.sqrt(np.mean((res2['pred'][tag]['y'] - res2['grt'][tag]['y']) ** 2))
    assert np.isclose(e, rows[i]['errTest'], rtol=1e-2, atol=1e-4) and res2['small'] == {}


@pytest.mark.parametrize('mode,limit', [('PO', 3.0), ('PS', 3.0)])
def test_field(mode, limit, tmp_path):
    """Temperature field with three patterns: two patterns stay within the limit, one pattern does not."""
    from gui import adapter as A
    from gui.core import config as conf
    cfg, paths = conf.read_config('start2D'), initPath(BASE)
    os.makedirs(tmp_path / 'gui')
    conf.to_xlsx(cfg, conf.load_schema(), str(tmp_path / 'gui' / 'run.xlsx'))
    paths.update(mdl=str(tmp_path), results=str(tmp_path / 'res'), config=str(tmp_path))
    run = dict(A.flat_setup(cfg, mode), name='x', config='/gui/run', small=1, smallErr=limit, plotOut=0, plotMdl=0)
    s = main(dict(run), paths)['small'][mode.lower()]
    assert [r['name'] for r in s['rows']] == ['Present model', '2 patterns', '1 pattern'] and s['pick'] == 1
    assert s['rows'][0]['errVal'] < s['rows'][1]['errVal'] < limit < s['rows'][2]['errVal']
    res = main(dict(run, name='x_small', train=0, small=0), paths)
    d, g = res['pred'][mode.lower()]['y'], res['grt'][mode.lower()]['y']
    assert np.isclose(np.sqrt(np.mean((d - g) ** 2)), s['rows'][1]['errTest'], rtol=1e-3)
