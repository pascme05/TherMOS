#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         present.py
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
Structure of the pages of the Expert view and of the tools pages, on top of the boxes of gui/look:

    panel, panel_tabs     box of a topic; tab row whose content sits in one box per tab (title = the question)
    interpretation        last line of a panel: what the numbers mean and what to do
    step, close_steps     numbered steps of a tools page: every step is a box that ends where the next one starts
    theory_tabs           the steps of a theory page as one flat tab row (Overview | Explorer | ...)

Steps are boxes that are opened by a function call and not by a 'with' block, so that long calculators do not have to
be indented. Their place is kept in session_state['_steps'] as the container stack before the box was opened.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import look

# ==============================================================================
# External
# ==============================================================================
from contextlib import contextmanager

import streamlit as st
from streamlit.delta_generator_singletons import context_dg_stack


#######################################################################################################################
# State of one script run
#######################################################################################################################
def reset():
    """Layout state, once at the top of every script run (gui/app.py)."""
    st.session_state.update({'_boxes': [], '_steps': [], '_box_n': 0, '_step_n': 0, '_theory': None, '_tools_page': False,
                             '_interp_n': 0, '_no_interp': []})


def _ss(k, default=None):
    return st.session_state.get(k, default)


def _name():
    n = _ss('_box_n', 0) + 1
    st.session_state['_box_n'] = n
    return str(n)


def _inside(stack):
    """True if the present position lies in the container stack 'stack'."""
    return context_dg_stack.get()[:len(stack)] == stack


def in_box():
    """True inside any box: helpers that box themselves then draw plainly (no box in a box)."""
    return any(_inside(s) for s in _ss('_boxes', [])) or any(_inside(s[1]) for s in _ss('_steps', []))


#######################################################################################################################
# Boxes
#######################################################################################################################
@contextmanager
def box(title, sub='', icon='article', kind='panel', num=None, foot=None):
    """Box of a topic; inside another box a small heading with a rule. foot: grey line at the end, how to read it."""
    if in_box():
        look.line()
        look._html(f"<div class='gt'><div><b>{look.html.escape(title)}</b><span>{look.html.escape(sub or '')}</span>"
                   f"</div></div>")
        yield
        footer(foot)
        return
    with look.box(_name(), title, sub or '', icon, num=num, kind=kind):
        boxes = _ss('_boxes', [])
        boxes.append(context_dg_stack.get())
        try:
            yield
            footer(foot)
        finally:
            boxes.pop()


def panel(title, sub='', icon='insights'):
    return box(title, sub, icon)


@contextmanager
def group():
    """Things that belong together inside a box: a thin rule above, no second frame."""
    if in_box():
        look.line()
        with st.container():
            yield
    else:
        with st.container(key=f"tbox-{_name()}"):
            boxes = _ss('_boxes', [])
            boxes.append(context_dg_stack.get())
            try:
                yield
            finally:
                boxes.pop()


def footer(text):
    if text:
        look._html(f"<div class='tbox-foot'>{look.bold(text)}</div>")


#######################################################################################################################
# Interpretation
#######################################################################################################################
def interpretation(text):
    """What the numbers mean and what to do: markdown text or a list of findings."""
    items = [t for t in ([text] if isinstance(text, str) else text or []) if t]
    if not items:
        return
    st.session_state['_interp_n'] = _ss('_interp_n', 0) + 1
    look.read_box("**Interpretation:** " + items[0] if len(items) == 1 else
                  "**Interpretation:**\n" + "\n".join(f"- {t}" for t in items))


def _missing(label, n0):
    """Records a tab without an interpretation (used by the tests)."""
    if _ss('_interp_n', 0) == n0:
        st.session_state.setdefault('_no_interp', []).append(label)


#######################################################################################################################
# Tabs
#######################################################################################################################
class Tab:
    """Tab whose steps end with the tab: a function may return early without shifting what follows."""

    def __init__(self, tab):
        self.tab, self.stack = tab, None

    def __enter__(self):
        self.stack = context_dg_stack.get()
        st.session_state['_step_n'] = 0                                       # every tab numbers its own steps
        self.tab.__enter__()
        return self

    def __exit__(self, *a):
        context_dg_stack.set(self.stack)
        st.session_state['_steps'] = [s for s in _ss('_steps', []) if _inside(s[1])]
        return False


def tabs(names):
    return [Tab(t) for t in st.tabs(names)]


class PanelTab(Tab):
    """Tab with its content in one box; a tab without an interpretation is noted unless it needs none."""

    def __init__(self, tab, label, title, sub, icon, track):
        super().__init__(tab)
        self.label, self.args, self.track, self.box, self.n0 = label, (title, sub, icon), track, None, 0

    def __enter__(self):
        super().__enter__()
        self.n0 = _ss('_interp_n', 0)
        self.box = panel(*self.args)
        self.box.__enter__()
        return self

    def __exit__(self, typ, val, tb):
        self.box.__exit__(typ, val, tb)
        if self.track and typ is None:
            _missing(self.label, self.n0)
        return super().__exit__(typ, val, tb)


def panel_tabs(T, skip=()):
    """One tab row, one box per tab. T = {tab label: (question, one line of explanation, icon)}; skip: labels without an
    interpretation (or True for all)."""
    return [PanelTab(t, k, q, sub, icon, not (skip is True or k in skip))
            for t, (k, (q, sub, icon)) in zip(st.tabs(list(T)), T.items())]


#######################################################################################################################
# Steps
#######################################################################################################################
def _open(tab, title, sub, icon, num, kind):
    """Opens a box that stays open after this function; close_steps or the next step ends it."""
    before = context_dg_stack.get()
    if tab is not None:
        context_dg_stack.set((*before, tab))
    with look.box(_name(), title, sub, icon, num=num, kind=kind):
        inner = context_dg_stack.get()
    context_dg_stack.set(inner)
    st.session_state.setdefault('_steps', []).append((before, inner))


def close_steps():
    """Ends the open step if the present position is directly in it. True if one was closed."""
    steps = _ss('_steps', [])
    if steps and context_dg_stack.get() == steps[-1][1]:
        context_dg_stack.set(steps.pop()[0])
        return True
    return False


def step(n, title, text=''):
    """Numbered step of a tools page; on a theory page the next tab; inside a box a small heading."""
    th = _ss('_theory')
    if th and th['open'] and context_dg_stack.get() == _ss('_steps')[-1][1]:
        if th['i'] + 1 < len(th['names']):
            return _theory_next(title, text)
        th['left'].append(title)
    else:
        close_steps()
    if n is None:
        n = _ss('_step_n', 0) + 1
    if isinstance(n, int):
        st.session_state['_step_n'] = n
    if in_box():
        look.line()
        look._html(f"<div class='gt'><div><b>{look.html.escape(title)}</b></div></div>")
        if text:
            st.caption(text)
    else:
        _open(None, title, text, '', n, 'tbox')


#######################################################################################################################
# Theory
#######################################################################################################################
@contextmanager
def theory_tabs(names):
    """The steps of a theory function as one flat tab row: names[0] holds the question and the equations, every further
    step opens the next tab. The row is drawn by the question (theory_start), so that the question stands above it."""
    stack = context_dg_stack.get()
    st.session_state['_theory'] = th = {'names': names, 'tabs': None, 'i': -1, 'open': False, 'left': [], 'n0': 0}
    try:
        yield th
        if th['open'] and th['i'] > 0:
            _missing(names[th['i']], th['n0'])
    finally:
        context_dg_stack.set(stack)
        st.session_state['_steps'] = [s for s in _ss('_steps', []) if _inside(s[1])]
        st.session_state['_theory'] = None


def theory_start():
    """Draws the tab row of a theory page and opens its first tab."""
    th = _ss('_theory')
    if not th or th['open']:
        return
    th['tabs'], th['open'] = st.tabs(th['names']), True
    _theory_next("How does the model work?", "The equations in the order of the calculation and their symbols.")


def _theory_next(title, text):
    th = st.session_state['_theory']
    if th['i'] > 0:
        _missing(th['names'][th['i']], th['n0'])
    close_steps()
    th['i'], th['n0'] = th['i'] + 1, _ss('_interp_n', 0)
    _open(th['tabs'][th['i']], title, text or '', 'function' if th['i'] == 0 else 'science', None, 'panel')
