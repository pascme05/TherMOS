#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         test_gui
# Date:         23.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Opens the pages of the GUI without a browser and checks that they show no exception. No simulation is started.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import adapter as A
from gui.core.config import ROOT
from gui.simple.topics import TOPICS
from src.py.tools import partLib as pl
from gui.views.tools import _common as cm
from src.tests.eq_symbols import missing

# ==============================================================================
# External
# ==============================================================================
import numpy as np
import os
import pytest
import shutil
from streamlit.testing.v1 import AppTest

#######################################################################################################################
# Settings
#######################################################################################################################
APP = os.path.join(ROOT, 'gui', 'app.py')
PRE = """
import streamlit as st
st.session_state.setdefault('expert', True)
st.session_state.setdefault('runs', {})
from gui import look
from gui.core import forms, present, theory, tutorials
present.reset()
look.setup()
"""


#######################################################################################################################
# Functions
#######################################################################################################################
def clean(at):
    assert not at.exception, [x.message for x in at.exception]
    return at


def page(body):
    return clean(AppTest.from_string(PRE + body, default_timeout=170).run())


@pytest.fixture
def equations(monkeypatch):
    """Records all equations of a page and checks that the symbol table below them is complete."""
    seen, org = [], cm.equations

    def record(steps, sym=None, *a, **k):
        tex = [e for s in steps for e in ([s[1]] if isinstance(s[1], str) else s[1])]
        seen.append((steps[0][0], missing(tex, [r[0] for r in sym or []])))
        return org(steps, sym, *a, **k)
    monkeypatch.setattr(cm, 'equations', record)
    yield seen
    assert not [s for s in seen if s[1]], "symbols without a row in the symbol table"


#######################################################################################################################
# Tests
#######################################################################################################################
def test_start():
    at = clean(AppTest.from_file(APP, default_timeout=170).run())
    assert at.session_state['expert'] is False
    assert at.title[0].value == 'What do you want to know?'


@pytest.mark.parametrize('topic', list(TOPICS))
def test_simple(topic):
    at = AppTest.from_file(APP, default_timeout=170).run()
    clean(at.button(key=f'open|{topic}').click().run())
    for step in ('Inputs', 'Results'):
        at.session_state[f'goto|{topic}'] = step
        clean(at.run())


@pytest.mark.parametrize('name', list(A.TEST_PAGES))
def test_tools(name, equations):
    page(A.TEST_PAGES[name])


LIB = "from gui.views.tools import library\nlibrary.page()"


@pytest.mark.parametrize('kind', list(pl.KINDS))
def test_library(kind):
    """Every kind opens, also for the parts of different types."""
    at = page(LIB)
    at.session_state['tl|lib|kind'] = kind
    clean(at.run())
    P = pl.load(kind)
    types = {(p['quality'], tuple(p['values'])): n for n, p in P.items()}
    for n in list(types.values())[:6]:
        at.session_state['tl|lib|part'] = n
        clean(at.run())
        assert at.session_state['tl|lib|part'] == n


@pytest.mark.parametrize('kind,name,mode', [('switch', '2MBI300XBE120', 'RC'),
                                            ('transformer', 'Payton planar size 250', 'SF')])
def test_library_use(kind, name, mode):
    """Both buttons write the files; the ready model matches the test data."""
    at = page(LIB)
    for k, x in (('kind', kind), ('part', name)):
        at.session_state['tl|lib|' + k] = x
        clean(at.run())
    at.text_input(key=f'tl|lib|{name}|name').set_value('part_test_' + kind)
    files = []
    try:
        clean(at.button(key='tl|lib|quick').click().run())
        files = list(at.session_state['tl|lib|made']['files'])
        assert len(files) == 5 and all(os.path.isfile(os.path.join(ROOT, f)) for f in files)
        run = at.session_state['runs'][mode]
        tag = mode.lower()
        d = run['data']
        assert run['error'] is None and abs(d['pred'][tag]['y'] - d['grt'][tag]['y']).max() < 1e-3
        small = page(f"from gui.views import mode\nmode.results_view('{mode}')")
        forms = at.session_state['cfg']
        small.session_state['cfg'], small.session_state['runs'] = forms, {mode: run}
        clean(small.run())
        small.number_input(key=f'res|{mode}|{mode}|small|lim').set_value(5.0)
        clean(small.button(key=f'res|{mode}|{mode}|small|go').click().run())
        s = small.session_state['runs'][mode]['data']['small'][tag]
        assert (s['pick'] is None) == (mode == 'SF')                           # two nodes cannot become fewer
        if s['pick']:
            assert s['rows'][s['pick']]['errVal'] < 5 and s['own']
            clean(small.button(key=f'res|{mode}|{mode}|small|use').click().run())
            d = small.session_state['runs'][mode]['data']
            e = np.sqrt(np.mean((d['pred'][tag]['y'] - d['grt'][tag]['y']) ** 2))
            assert small.session_state['cfg_name'].endswith('_small') and 1e-6 < e < 10
        clean(at.button(key='tl|lib|make').click().run())
        clean(at.button(key='tl|lib|go').click().run())
        assert at.session_state['cfg']['Run']['trFile'][0].endswith(kind + '_train')
    finally:
        for t in ('rc', 'sf'):
            files.append(f'mdl/mdl_{t}_part_test_{kind}_small.pkl')
        shutil.rmtree(os.path.join(ROOT, f'results/part_test_{kind}_small'), ignore_errors=True)
        for f in files + [f'config/gui/part_test_{kind}.json', f'mdl/mdl_rc_part_test_{kind}.pkl', f'mdl/mdl_sf_part_test_{kind}.pkl']:
            if os.path.isfile(os.path.join(ROOT, f)):
                os.remove(os.path.join(ROOT, f))
        for f in (f'data/parts/part_test_{kind}', f'results/part_test_{kind}'):
            shutil.rmtree(os.path.join(ROOT, f), ignore_errors=True)


def test_runs_wait(monkeypatch):
    """Two runs that start together do not overlap: they share the workbook, the console output and the figures."""
    import threading
    import time
    from gui.core import runner
    active, most = [], []

    def run(*a):
        active.append(1)
        most.append(len(active))
        time.sleep(0.05)
        active.pop()

    monkeypatch.setattr(runner, '_run', run)
    T = [threading.Thread(target=runner.run_mode, args=({}, 'RC', {})) for _ in range(4)]
    [t.start() for t in T], [t.join() for t in T]
    assert most == [1, 1, 1, 1]


@pytest.mark.parametrize('name', ['project', 'inputs', 'results', 'tutorials', 'docs', 'study'])
def test_pages(name):
    page(f"from gui.views import {name}\n{name}.page()")


@pytest.mark.parametrize('mode', list(A.MODES))
def test_theory(mode, equations):
    at = page(f"theory.THEORY['{mode}'](forms.cfg())")
    assert equations and not at.session_state['_no_interp']


@pytest.mark.parametrize('mode', list(A.MODES))
def test_parameters(mode):
    """The example of the mode opens with words in all selectors and without a mark in the names."""
    script = os.path.splitext(os.path.basename(A.MODES[mode]['script']))[0]
    at = page(f"from gui.core import config\nfrom gui.views import mode\n"
              f"if 'cfg' not in st.session_state:\n    forms.set_config(config.read_config('{script}'), '{script}')\n"
              f"mode.parameters('{mode}')")
    words = [o for s in at.selectbox for o in s.options]
    assert words and not [w for w in words if w[:1].isdigit() and ')' in w[:3]]
    assert not [w.label for w in list(at.selectbox) + list(at.number_input) if 'inactive' in w.label]
