#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         test_library.py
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
Tests of the part library: every file is complete and explained, the thermal networks match the data of the part, the
ready models give the same temperatures as the network, and the written data set can be used without the GUI.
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
from src.py.model.RC.rcSol import rcSol                                                                            # noqa
from src.py.model.SF.sfSol import sfSol                                                                            # noqa
from src.py.tools import partLib as pl, partModel as pm, thermStack as ts, toolData as td                           # noqa

# ==============================================================================
# External
# ==============================================================================
import glob
import json
import re
import shutil
import numpy as np
import pytest

NETS = [(k, n) for k in pm.KINDS for n, p in pl.load(k).items() if pm.hasNet(p)]
PARA = {'Exp': {'gen': {'init': 2}}, 'Par': {'loss': {'Rohm': 0}, 'gen': {'err': 1e-3}},
        'Mdl': {'gen': {'nSub': 1, 'err': 1e-3}}}


#######################################################################################################################
# Files
#######################################################################################################################
def test_files():
    n = 0
    for k in pl.KINDS:
        names = []
        for f in glob.glob(os.path.join(pl.FOLDER, k, '*.json')):
            p = json.load(open(f, encoding='utf-8'))
            assert pl.problems(p) == [], f
            assert p['kind'] == k and p['source'].get('From'), f
            names.append(p['name'])
            for key, v in p['values'].items():
                assert (v['unit'], v['meaning']) == pl.VALUES[k][key], (f, key)
                assert v['source'], (f, key)
        assert len(set(names)) == len(names) > 0
        n += len(names)
    assert n == sum(len(pl.load(k)) for k in pl.KINDS) - sum(p['own'] for k in pl.KINDS for p in pl.load(k).values())


def test_texts():
    """Simplified Technical English: at most 20 words in a sentence."""
    for t in [m for d in pl.VALUES.values() for _, m in d.values()] + list(pl.QUALITY.values()):
        assert t.endswith('.'), t
        for s in re.split(r'(?<=[.:;]) ', t):
            assert len(s.split()) <= 20, s


def test_real_parts_have_a_source():
    for p in pl.load('switch').values():
        if p['quality'] == 'datasheet':
            assert p['source']['Datasheet'].startswith('http') and 'MIT' in p['source']['Licence'], p['name']
    for p in pl.load('transformer').values():
        assert p['quality'] == 'estimate' and p['source']['Datasheet'].startswith('http')


def test_own_part(tmp_path, monkeypatch):
    monkeypatch.setattr(pl, 'OWN', str(tmp_path))
    monkeypatch.setattr(pl, 'ROOT', str(tmp_path))
    p = json.loads(json.dumps(pl.load('material')['Cu']))
    p.update(name='My copper')
    p['values']['k']['value'] = 350.0
    f = pl.save(p)
    assert os.path.dirname(f) == os.path.join(str(tmp_path), 'material')
    q = pl.load('material')['My copper']
    assert q['own'] and pl.flat(q)['k'] == 350.0 and pl.materials()['My copper'][0] == 350.0
    q2 = dict(q, name='My-copper')                                             # same file name, other part
    assert pl.save(q2) != f
    pl.remove(pl.load('material')['My copper'])
    assert 'My copper' not in pl.load('material')
    with pytest.raises(ValueError):
        pl.remove(pl.load('material')['Cu'])
    with pytest.raises(ValueError):
        pl.save({'kind': 'material', 'name': 'x'})
    monkeypatch.undo()
    pl.load('material', fresh=True)


#######################################################################################################################
# Networks
#######################################################################################################################
def test_steady_state():
    p = pl.load('switch')['2MBI300XBE120']
    v = pl.flat(p)
    n = pm.partNet(p, R_ca=0.2)
    assert np.isclose(n['Rtot'][0, 0], sum(v['Z_T']['R']) + 0.2) and np.isclose(n['Rtot'][0, 1], 0.2)
    for name in td.PACKAGES:
        main_, sec = td.preset_spec(name)
        n = pm.partNet(pl.load('module')[name])
        R = ts.stackModel(main_, td.MATERIALS, sec)['R_ja']
        assert n['Rtot'][0, 0] <= R * 1.001                                    # housing and pins only help
        assert n['Rtot'][0, 0] > 0.6 * R
    for p in pl.load('transformer').values():
        v = pl.flat(p)
        for c, R in v['R_hs'].items():
            n = pm.partNet(p, cool=c)
            assert np.isclose(np.max(n['Rtot'] @ n['share']), R)
            assert np.allclose(n['Rtot'], n['Rtot'].T)


@pytest.mark.parametrize('kind,name', NETS)
def test_ready_model(kind, name):
    n = pm.partNet(pl.load(kind)[name])
    Ts = pm.timeStep(n)
    t = np.arange(800) * Ts
    P = pm.nomLoss(n)
    for load in pm.LOADS:
        X = pm.genLoad(load, n, P, t, seed=3)
        assert X.shape == (800, len(P)) and X.min() >= 0 and np.all(X.max(axis=0) <= P * 1.0001) and X.max() > 0
        assert not X[0].any()
    y = pm.sim(n, X, t)
    assert y.max() < n['Tmax'] - 25 and np.all(y > -1e-9)
    d = {'X': X, 'y': y, 'r': np.zeros_like(y), 't': t, 'Ts': Ts}
    m = pm.quickModel(n, Ts)
    assert np.allclose(rcSol(m['rc'], d, PARA)['y'], y, atol=1e-9)
    assert ('sf' in m) == (kind == 'transformer')
    if 'sf' in m:
        assert np.allclose(sfSol(m['sf'], d, PARA)['y'], y, atol=1e-6)


#######################################################################################################################
# Data Set
#######################################################################################################################
def test_data_set(tmp_path):
    root = str(tmp_path)
    for f in ('config/default/default.xlsx', 'setup/start.py'):
        os.makedirs(os.path.dirname(os.path.join(root, f)), exist_ok=True)
        shutil.copyfile(os.path.join(BASE, f), os.path.join(root, f))
    for d in ('mdl', 'results', 'src/py'):
        os.makedirs(os.path.join(root, d))
    n = pm.partNet(pl.load('transformer')['ETD49/25/16 core, 3C95, wire winding'])
    Ts, P = pm.timeStep(n), pm.nomLoss(n)
    t = np.arange(1500) * Ts
    sets = {s: pm.genData(n, pm.genLoad('cycle' if s == 'test' else 'steps', n, P, t, seed=i), t, 40.0, 0.05, seed=i)
            for i, s in enumerate(pm.SETS)}
    run = pm.runSetup('demo', n, plotOut=0)
    files = pm.writeData('demo', n, sets, run, {('Exp', 'gen', 'Ts'): Ts, ('Mdl', 'ss', 'K'): 2}, root)
    assert len(files) == 5 and all(os.path.isfile(os.path.join(root, f)) for f in files)
    txt = open(os.path.join(root, files[-1]), encoding='utf-8').read()
    env = {'__name__': 'x', '__file__': os.path.join(root, files[-1])}
    exec(compile(txt.replace('main(setup, path)', 'pass'), files[-1], 'exec'), env)
    assert all(env['setup'][k] == v for k, v in run.items())
    assert txt.count('# (0)') == open(os.path.join(BASE, 'setup', 'start.py'), encoding='utf-8').read().count('# (0)')
    res = main(dict(env['setup']), initPath(root))
    e = res['pred']['ss']['y'] - res['grt']['ss']['y']
    assert np.sqrt(np.mean(e ** 2)) < 0.15                                     # noise 0.05 K
    pm.writeModels('demo', pm.quickModel(n, Ts), root)
    res = main(dict(env['setup'], selSS=0, selRC=1, selSF=2, train=0), initPath(root))
    for tag in ('rc', 'sf'):
        e = res['pred'][tag]['y'] - res['grt'][tag]['y']
        assert np.sqrt(np.mean(e ** 2)) < 0.12, tag
