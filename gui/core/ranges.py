#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         ranges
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
Range of the training data in the GUI: sentences and pictures for the question 'does the test load lie in the range that the
model knows?'. The numbers come from src/py/general/rangeCheck.py. They are shown before the run (checks, preview of the
data) and in the results of both views.
Linear models (RC, SS, SF, PO, PS, KR) scale with the load, learned models (ML, DL, PI) are only reliable inside.
Functions:  far(rng, mode):         True if the test data leave the trained range in a way that matters for the mode
            texts(rng, mode):       [what lies outside, what it means for this model], [] if nothing lies outside
            view(data, setup, key): bars of the trained and tested range, table and errors inside / outside
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import look
from gui.core.style import fmt, table

# ==============================================================================
# External
# ==============================================================================
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

LEARNED = ('ML', 'DL', 'PI')                                            # models that only follow the training data
HEAD = ("Does the model know this load?", "Range of the training data against the range of the test data.", 'straighten')


#######################################################################################################################
# Sentences
#######################################################################################################################
def _two(x):
    return fmt(x, digits=2)


def _share(c, mode):
    """Share of the test time outside; for linear models only loads above the trained ones."""
    return c['out'] if mode in LEARNED else c.get('high', c['out'])


def _out(rng, mode):
    return [c for c in rng['ch'] if _share(c, mode) > 0]


def far(rng, mode):
    if not rng:
        return False
    return bool(_out(rng, mode)) or rng['place'] > 0.05 or (mode in LEARNED and rng.get('nNew', 0) > 0.01)


def _where(c, mode):
    """One sentence on a channel: how far the test data lie outside."""
    u = ' %' if c['kind'] == 'heat' else ''
    name = {'heat': "The total heat", 'dep': f"The operating value {c['name']}"}.get(c['kind'], f"The input {c['name']}")
    if c['teHi'] - c['hi'] >= c['lo'] - c['teLo']:
        s = f"{name} reaches {_two(c['teHi'])}{u} in the test data, but only {_two(c['hi'])}{u} in the training data"
    else:
        s = f"{name} falls to {_two(c['teLo'])}{u} in the test data, but only to {_two(c['lo'])}{u} in the training data"
    return s + f" ({_two(100 * _share(c, mode))} % of the test time)."


def texts(rng, mode):
    if not far(rng, mode):
        return []
    out = sorted(_out(rng, mode), key=lambda c: (c['kind'] != 'dep', -_share(c, mode)))
    if out:
        a = _where(out[0], mode) + (f" {len(out) - 1} more signal{'s leave' if len(out) > 2 else ' leaves'} the range." if len(out) > 1 else '')
    elif rng['place'] > 0.05:
        a = f"Up to {_two(100 * rng['place'])} % of the heat is at places that were cold in the training data."
    else:
        a = f"{_two(100 * rng['nNew'])} % of the test time has a combination of inputs that the training data do not contain."
    if mode in LEARNED:
        b = "A learned model only guesses there. Add a record with such a load to the training data."
    elif any(c['kind'] == 'dep' for c in out):
        b = "The law of the heat path was not measured there. Add a record at this operating point."
    elif mode == 'KR':
        b = "This model comes from the matrices of the board and scales with the load. It needs no training at this load."
    elif rng['place'] > 0.05:
        b = "The patterns of the model do not describe heat at new places. Add a record that heats them."
    else:
        b = "This model scales the temperature with the load. That holds as long as losses and material values do not change with the temperature."
    return [a, b]


def level(rng, mode):
    """'good' inside, 'info' outside without a risk, 'warn' outside."""
    return 'good' if not far(rng, mode) else 'info' if mode == 'KR' else 'warn'


#######################################################################################################################
# Expert View
#######################################################################################################################
def _bars(rng, mode):
    """Trained range of every signal as a light bar, tested range as a blue line, red outside; 100 % is the largest training value."""
    ch = rng['ch'][0:20]
    n = len(ch)
    sc = [(lambda v, c=c: 100 * v / max(abs(c['lo']), abs(c['hi']), 1e-12)) for c in ch]
    y = list(range(n))
    fig = go.Figure(go.Bar(y=y, x=[max(s(c['hi']) - s(c['lo']), 1.0) for s, c in zip(sc, ch)], base=[s(c['lo']) for s, c in zip(sc, ch)], orientation='h', width=0.6, name='training', marker=dict(color=look.QUIET, cornerradius=4),
                           customdata=[[fmt(c['lo']), fmt(c['hi'])] for c in ch],
                           hovertemplate='training %{customdata[0]} to %{customdata[1]}<extra></extra>'))
    for i, c in enumerate(ch):
        a, b = sc[i](c['teLo']), sc[i](c['teHi'])
        fig.add_trace(go.Scatter(x=[a, b], y=[i, i], mode='lines+markers', name='test', line=dict(color=look.LIMIT if _share(c, mode) > 0 else look.MAIN,
                                 width=4), marker=dict(size=9), customdata=[fmt(c['teLo']), fmt(c['teHi'])],
                                 hovertemplate='test %{customdata}<extra></extra>'))
    look.layout(fig, "", 110 + 40 * n, "share of the largest training value [%]")
    fig.update_layout(margin=dict(t=16))
    fig.update_yaxes(tickvals=y, ticktext=[c['name'] for c in ch], range=[n - 0.5, -0.5], showgrid=False)
    fig.update_xaxes(showgrid=True, rangemode='tozero')
    return fig


def view(data, setup, key):
    rng, mode = data.get('range'), key.split('|')[-1]
    if not rng:
        st.info("This run holds no range of the training data. Run the model with test data to see it.")
        return
    err = next(iter((rng.get('err') or {}).values()), {})
    c = st.columns(3)
    share = rng['nOut'] + rng['nNew'] if mode in LEARNED else rng.get('nHigh', rng['nOut'])
    c[0].metric("Test time outside", f"{_two(100 * share)} %", help="Share of the test samples outside the trained range. 5 % of the range "
                                                                   "are allowed as a margin.")
    ok = lambda v: f"{_two(v)} K" if v is not None and np.isfinite(v) else "–"
    c[1].metric("Error inside", ok(err.get('in')), help="Mean absolute error of the samples inside the trained range.")
    c[2].metric("Error outside", ok(err.get('out')), help="Mean absolute error of the samples outside the trained range.")
    look.draw(_bars(rng, mode), f"{key}|range")
    st.caption("Light bar: range of the training data. Line: range of the test data, red if it leaves the bar by more than 5 %. " +
               ("" if mode in LEARNED else "A smaller load is no risk for this model, so it stays blue."))
    table(pd.DataFrame([{'signal': x['name'], 'training from': x['lo'], 'training to': x['hi'], 'test from': x['teLo'], 'test to': x['teHi'],
                         'outside (%)': 100 * _share(x, mode)} for x in rng['ch']]), hide_index=True)


def interpret(F, rng, mode):
    """Sentences for the interpretation of the tab."""
    if not rng:
        return ["Choose a test record that the model does not know from the training."]
    out = texts(rng, mode) or ["All test data lie in the range of the training data. The error of this run is a fair measure for such loads."]
    e = next(iter((rng.get('err') or {}).values()), {})
    a, b = e.get('in', np.nan), e.get('out', np.nan)
    if a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and a > 0:
        out.append(f"Outside the range the error is {_two(b)} K, inside it is {_two(a)} K." +
                   (" The model does not lose accuracy there." if b < 1.2 * a else f" That is {_two(b / a)} times as much."))
    return out


#######################################################################################################################
# References
#######################################################################################################################
