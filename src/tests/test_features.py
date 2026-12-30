#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         test_features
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
Tests of the features around a run in the GUI: preview of the data, range of the training data, export of the parameters and
comparison of the models.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Path
# ==============================================================================
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

# ==============================================================================
# Internal
# ==============================================================================
from gui import adapter as A                                                                                          # noqa
from gui.core import compare, config as conf, exports, preview, ranges                                                # noqa
from gui.core.runner import LogStream                                                                                 # noqa
from gui.look.chart_rules import problems                                                                             # noqa
from gui.views import compare as page                                                                                 # noqa

# ==============================================================================
# External
# ==============================================================================
import copy                                                                                                           # noqa
import threading                                                                                                      # noqa

import numpy as np                                                                                                    # noqa
import pandas as pd                                                                                                   # noqa
import pytest                                                                                                         # noqa
from streamlit.testing.v1 import AppTest                                                                              # noqa


#######################################################################################################################
# Functions
#######################################################################################################################
def channel(name, kind, lo, hi, a, b, out, high):
    return dict(name=name, kind=kind, lo=lo, hi=hi, teLo=a, teHi=b, out=out, high=high)


def rng(*ch, new=0.0, place=0.0):
    return dict(ch=list(ch), place=place, nNew=new, nOut=max(c['out'] for c in ch), nHigh=max(c['high'] for c in ch), err={})


#######################################################################################################################
# Preview
#######################################################################################################################
@pytest.mark.parametrize('name', ['tutorial_RC', 'tutorial_SF_cpl', 'tutorial_SS', 'tutorial_PO', 'tutorial_KR', 'start3D'])
def test_preview(name):
    """The preview shows the records of a run; the charts follow the rules."""
    D = preview.load(conf.read_config(name))
    assert D['tr'] is not None and D['te'] is not None and D['rng']
    for fig in [preview.curves(D)] + ([preview.maps(D)] if D['dim'] > 1 else []):
        assert problems(fig) == []


def test_preview_missing():
    cfg = conf.read_config('tutorial_SS')
    cfg['Run']['inp'] = ['no such column']
    assert preview.load(cfg) is None
    cfg['Run']['trFile'] = ['no such file']
    assert preview.load(cfg) is None and preview.warn(cfg) == []


def test_same_record():
    G = {'datSep': 1, 'trFile': ['a', 'b'], 'teFile': 'b'}
    assert preview.same(G) and not preview.same(dict(G, teFile='c')) and not preview.same(dict(G, datSep=4))
    assert preview.same({'datSep': 2, 'trSheet': ['x'], 'teSheet': 'x', 'trFile': ['a'], 'teFile': 'a'})
    assert not preview.same({'datSep': 3, 'trID': [1, 2], 'teID': [3], 'trFile': ['a'], 'teFile': 'a'})


#######################################################################################################################
# Range
#######################################################################################################################
def test_range_texts():
    low, high = channel('P1', 'input', 5, 10, 1, 10, 0.3, 0.0), channel('P1', 'input', 0, 10, 0, 20, 0.4, 0.4)
    assert ranges.texts(rng(low), 'SS') == [] and 'falls to 1' in ranges.texts(rng(low), 'ML')[0]     # a lower load
    for m in A.MODES:
        a, b = ranges.texts(rng(high), m)
        assert 'reaches 20' in a and '40 %' in a
        assert ('only guesses' in b) == (m in ranges.LEARNED)
        assert ranges.level(rng(high), m) == ('info' if m == 'KR' else 'warn')
    flow = channel('flow', 'dep', 2, 8, 1, 8, 0.1, 0.1)
    assert 'operating' in ranges.texts(rng(flow), 'RC')[1]
    inside = channel('P1', 'input', 0, 10, 0, 10, 0.0, 0.0)
    assert ranges.texts(rng(inside), 'DL') == [] and ranges.texts(rng(inside, new=0.2), 'DL') and not ranges.texts(
        rng(inside, new=0.2), 'RC')
    assert 'cold' in ranges.texts(rng(inside, place=0.5), 'PO')[0]


def test_log_of_another_page():
    """Output of another page while a run is active does not reach the log of the run."""
    seen = []
    log = LogStream(seen.append, every=-1)
    t = threading.Thread(target=log.write, args=("other page\n",))
    t.start()
    t.join()
    log.write("run\n")
    assert log.text() == "run\n" and seen == ["run\n"]


#######################################################################################################################
# Comparison
#######################################################################################################################
def test_candidates():
    use = lambda n: [k['mode'] for k in compare.candidates(conf.read_config(n)) if k['ok']]
    assert use('tutorial_SS') == ['RC', 'SS', 'SF', 'ML', 'DL']
    assert use('tutorial_KR') == ['PO', 'PS', 'KR'] and use('tutorial_PO') == ['PO', 'PS'] and use('start3D') == ['PS']
    assert 'PI' in use('tutorial_PI')
    assert all(k['why'] for k in compare.candidates(conf.read_config('tutorial_SS')) if not k['ok'])


def test_best():
    row = lambda mae, kB, err=None: dict(mode='RC', mae=mae, rel=mae, kB=kB, span=100.0, error=err)
    assert compare.best([row(1, 10), row(1.5, 1), row(4, 0.1)], 5) == (1, 'small')                    # small and close
    assert compare.best([row(8, 10), row(9, 1)], 5) == (0, 'none')
    assert compare.best([row(0, 0, 'stopped')], 5) == (None, 'none')


def test_compare_page():
    """Runs two models, recommends one, leaves no files behind and offers the run and its table."""
    code = "import streamlit as st\nst.session_state.setdefault('runs', {})\nfrom gui import look\nfrom gui.core import config as conf, " \
           "forms, present\npresent.reset()\nlook.setup()\nif 'cfg' not in st.session_state:\n    " \
           "forms.set_config(conf.read_config('tutorial_SS'), 'tutorial_SS')\nfrom gui.views import compare\ncompare.page()"
    at = AppTest.from_string(code, default_timeout=100).run()
    assert not at.exception
    for m in ('SF', 'RC'):
        at.checkbox(key=f'cmp|use|{m}').uncheck()
    at.button(key='run|cmp').click().run()
    assert not at.exception
    rows = at.session_state['cmp|res']['rows']
    assert [r['mode'] for r in rows] == ['SS', 'ML'] and not any(r['error'] for r in rows)
    assert rows[1]['parts'] == 3 and all(np.isfinite(r[k]) for r in rows for k in ('mae', 'kB', 'train', 'test', 'max'))
    assert any('State space fits best' in m.value for m in at.markdown)
    left = [f for d in ('mdl', 'results') for f in os.listdir(os.path.join(A.ROOT, d)) if compare.SUFFIX in f]
    assert left == []
    T, _ = exports.tables(rows[0]['run'])
    assert list(T) == ['tutorial_SS_ss_parameters.csv'] and len(next(iter(T.values()))) > 10
    good = sorted(rows, key=lambda r: r['mae'])
    assert problems(page._scatter(good, 0, 5.0)) == []


#######################################################################################################################
# Export
#######################################################################################################################
def test_export_missing():
    assert exports.tables({'data': {}})[0] == {} and 'again' in exports.tables({'data': {}})[1]
    run = {'data': {'export': {'ml': {'tables': {}, 'note': "too large"}}}, 'setup': {'Run': {'name': 'a'}}}
    assert exports.tables(run) == ({}, "too large") and exports.interpret(run) == ["too large"]
    run['data']['export'] = {'rc': {'tables': {'parameters': pd.DataFrame({'parameter': ['R'], 'value': [1.0]})}}}
    assert list(exports.tables(copy.deepcopy(run))[0]) == ['a_rc_parameters.csv']


#######################################################################################################################
# References
#######################################################################################################################
