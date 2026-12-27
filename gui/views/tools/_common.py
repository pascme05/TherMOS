#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Theory & Tools
# File:         _common.py
# Date:         05.11.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Shared building blocks of the Theory & Tools pages: the question a tool answers, symbol tables, the box 'What the
result means', literature lines, key figures and export buttons. Every tool follows the same order: question →
inputs → equation with symbols → key figures → charts with 'How to read' → what the result means → export.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import io
import json
from contextlib import contextmanager, nullcontext

import numpy as np
import pandas as pd
import streamlit as st

from gui.core import present
from gui.core.present import footer as foot, group, tabs                # noqa: F401  (used by the tools pages)
from gui.core.style import table, fmt
from gui.core import literature as lit

KEY = 'tl'                                                                     # prefix of all widget keys


#######################################################################################################################
# Functions
#######################################################################################################################
def page_head(title, text):
    st.session_state['_tools_page'] = True                                     # chart help below the chart (style.show)
    st.title(title)
    st.caption(text + " The tools are self-contained calculators: they do not change the configuration or the "
                      "workbooks. Results can be exported and copied into the input workbooks of the modes. Typical "
                      "values are taken from the literature and must be checked for the specific part.")


def question(q, text=None, art=None):
    """
    The engineering question the tool answers (first line of every tool); art: name of a task picture
    (gui/views/tools/task_art.py) shown next to it.
    """
    pic = ''
    if art:
        from gui.views.tools import task_art
        pic = task_art.svg(art)
    cols = st.columns([3, 2], vertical_alignment='center') if pic else [st.container()]
    with cols[0].container(key=f"qx-{present._name()}"):
        st.markdown(f":blue[:material/help:] **Question.** {q}")
        if text:
            st.caption(text)
    if pic:
        cols[1].markdown(pic, unsafe_allow_html=True)
    present.theory_start()                                                     # theory page: the tab row follows


def section(n, title, text=None, divider=True):
    """
    Numbered step (n = None: next number, e.g. 'Result'): a box with title and one line of explanation that holds
    everything up to the next step. On a theory page a step is the next tab (gui/core/present.py).
    """
    present.step(n, title, text)


@contextmanager
def _maybe_box(title, sub, icon):
    """Own box after the open step; plain inside a tab or column of a step."""
    present.close_steps()
    if present.in_box():
        yield
    else:
        with present.box(title, sub, icon, kind='tbox'):
            yield


def expert():
    """True when the global sidebar toggle 'Expert mode' is on (advanced inputs are shown)."""
    return bool(st.session_state.get('expert', False))


def hidden(n, what="advanced inputs"):
    """Caption for inputs that are hidden outside the expert mode (they keep their default values)."""
    if n and not expert():
        st.caption(f":material/visibility_off: {n} {what} use their default values — switch to the *Expert* view in "
                   f"the sidebar to change them.")


def _theory():
    return bool(st.session_state.get('_theory'))


def _equation_box():
    """The equations stand in their own box on a tools page and directly in the tab on a theory page."""
    return nullcontext() if _theory() else \
        _maybe_box("Equations and symbols", "How the result follows from the inputs, step by step.", 'function')


def equations(steps, sym=None, title="Equations", expanded=False):
    """
    Numbered equation steps [(title, latex, meaning)] in the order input → intermediate → result, followed by the
    symbol table (rows symbol, meaning, unit).
    """
    with _equation_box(), st.expander(title, icon=':material/function:', expanded=expanded or _theory()):
        for i, s in enumerate(steps, 1):
            st.markdown(f"**{i} · {s[0]}**")
            for tex in ([s[1]] if isinstance(s[1], str) else s[1]):
                st.latex(tex)
            if len(s) > 2 and s[2]:
                st.caption(s[2])
        if sym:
            st.markdown("**Symbols**")
            table(pd.DataFrame(sym, columns=['symbol', 'meaning', 'unit']), hide_index=True,
                  column_config={'meaning': st.column_config.TextColumn(width='large')})


def interpret(paragraphs, title="Interpretation"):
    """
    Plain-language interpretation at the bottom of a tool: a few paragraphs of prose built from the current results
    (what was computed, the key number and its meaning, which input drives it, what to do).
    """
    if _theory():
        present.interpretation([p for p in paragraphs if p])
        return
    with _maybe_box(title, "What the result means and what to do.", 'lightbulb'):
        for p in paragraphs:
            if p:
                st.markdown(p)


def symbols(rows, title="Symbols of the equation", expanded=False):
    """Symbol table (symbol, meaning, unit) below an equation."""
    with st.expander(title, icon=':material/function:', expanded=expanded):
        table(pd.DataFrame(rows, columns=['symbol', 'meaning', 'unit']), hide_index=True,
              column_config={'meaning': st.column_config.TextColumn(width='large')})


def findings(lines, title="What the result means"):
    """Plain-language interpretation of the result (list of markdown sentences)."""
    if present.in_box():
        present.interpretation([x for x in lines if x])
        return
    with present.box(title, "Built from the current results.", 'lightbulb', kind='tbox'):
        st.markdown("\n".join(f"- {x}" for x in lines if x))


def refs(keys, prefix="Literature: "):
    """Linked literature line."""
    keys = [k for k in dict.fromkeys(keys) if k in lit.REFS]
    if keys:
        st.caption(prefix + " · ".join(f"[{lit.label(k)}]({lit.url(k)})" for k in keys))


def tiles(items):
    """Row of key figures [(label, value, help)], more than five in two rows; outside a box in their own box."""
    per = len(items) if len(items) <= 5 else (len(items) + 1) // 2
    with nullcontext() if present.in_box() else present.box("Key figures", "The answer for the current inputs.", 'speed',
                                                          kind='tbox'):
        for i in range(0, len(items), per):
            for c, it in zip(st.columns(per), items[i:i + per]):
                c.metric(it[0], it[1], help=it[2] if len(it) > 2 else None)


def num(c, label, value, key, help=None, **kw):
    """Number input with the generic %g format (integer input for format '%d')."""
    f = kw.pop('format', '%g')
    cast = int if f == '%d' else float
    kw = {k: cast(v) if k in ('min_value', 'max_value', 'step') else v for k, v in kw.items()}
    if f == '%d':
        return c.number_input(label, value=int(value), key=f"{KEY}|{key}", help=help, format=f, **kw)
    return c.number_input(label, value=float(value), key=f"{KEY}|{key}", help=help, format=f, **kw)


def export(df, name, label="Download CSV", key=None, note=None):
    """CSV download of a table (with an optional note on where to paste it)."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    st.download_button(label, buf.getvalue(), file_name=f"{name}.csv", mime='text/csv',
                       icon=':material/download:', key=key or f"{KEY}|dl|{name}")
    if note:
        st.caption(note)


def export_json(obj, name, label="Download JSON", key=None):
    st.download_button(label, json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o)), file_name=f"{name}.json",
                       mime='application/json', icon=':material/download:', key=key or f"{KEY}|dj|{name}")


def chain():
    """Hand-over between the tools (losses → thermal → lifetime → test) in the session."""
    return st.session_state.setdefault(f"{KEY}|chain", {})


def f_life(x, unit):
    """Life with its unit and a conversion to years for hours."""
    if unit == 'h' and np.isfinite(x):
        return f"{fmt(x)} h ({fmt(x / 8760)} a)"
    return f"{fmt(x)} {unit}"
