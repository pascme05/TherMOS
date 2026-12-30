#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         compare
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
Page 'Compare models': trains and tests every suitable model with the present data and recommends the smallest one with an
accepted error. Engine: gui/core/compare.py. The page is the same in the Simple and in the Expert view; the table of all
numbers is open in the Expert view.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import adapter as A
from gui import look
from gui.core import compare as C
from gui.core import facts, forms, preview
from gui.core.style import fmt, table
from gui.core.terms import tip

# ==============================================================================
# External
# ==============================================================================
import json
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

K = 'cmp'


def two(x, unit=''):
    return fmt(x, unit, 2)


def _kel(x):
    return "less than 0.01 K" if x < 0.01 else two(x, 'K')


def _size(kB):
    return "–" if not np.isfinite(kB) else f"{two(kB / 1024)} MB" if kB > 1024 else f"{two(kB)} kB"


def _sec(t):
    return "–" if not np.isfinite(t) else f"{two(1e3 * t)} ms" if t < 1 else f"{two(t)} s"


def _title(m):
    return A.MODES[m]['title'].split(' (')[0]


def _stamp(cfg):
    """Everything that changes the comparison, without the names, the model and the limits."""
    G = {k: v for k, v in cfg[A.RUN_SECTION].items() if k not in ('name', 'user', 'config', 'mode', 'limT', 'errT', 'plotOut', 'plotMdl',
                                                                  'plotLog', 'save', 'export', 'small', 'smallErr', 'smallEp', 'featRank')}
    return json.dumps([G, {k: cfg[k] for k in ('Exp', 'Dat', 'Mdl', 'Par')}], sort_keys=True, default=str)


#######################################################################################################################
# Inputs
#######################################################################################################################
def _data(cfg):
    G = cfg[A.RUN_SECTION]
    with look.box('cmp-data', "Your measurements", "All models learn from the same training data and are checked with the same test data.",
                  'database'):
        c1, c2 = st.columns([3, 2], gap='large')
        with c1:
            good = preview.show(cfg, f"{K}|prev")
        with c2:
            fs = list(dict.fromkeys(C._files(G)))
            look.listing([('folder', facts.listed(fs) or "no file", "File in the folder data/."),
                          ('input', facts.listed(G.get('inp') or []) or "none", "Inputs, usually the losses."),
                          ('thermostat', facts.listed(G.get('out') or []) or "none", "Temperatures to predict.")]
                         if int(G.get('datDim', 1) or 1) == 1 else
                         [('folder', facts.listed(fs) or "no file", "File in the folder data/."),
                          ('grid_on', "All points of the map", "Heat sources and temperatures.")])
            st.caption("The page uses the data of the active configuration. Choose other data on the page of a model or on the start page.")
    return good


def _choice(cfg):
    """Check boxes of the suitable models; the others with the reason."""
    L = C.candidates(cfg)
    with look.box('cmp-pick', "Which models should compete?", "Only models that can use these data can be chosen.", 'checklist'):
        ok = [k for k in L if k['ok']]
        pick = []
        for i in range(0, len(ok), 3):
            for c, k in zip(st.columns(3, gap='medium'), ok[i:i + 3]):
                m = k['mode']
                with c:
                    if st.checkbox(f"{_title(m)} ({m})", value=k['on'], key=f"{K}|use|{m}", help=A.MODES[m]['text'] + " " + A.MODES[m]['use']):
                        pick.append(m)
                    if m == 'DL':
                        n = int(cfg['Mdl'].get('dl', {}).get('epoch', 0) or 0)
                        st.caption(f"Takes minutes to hours ({n} training rounds).")
        no = [k for k in L if not k['ok']]
        if no:
            with st.expander(f"{len(no)} models do not fit these data"):
                for k in no:
                    st.markdown(f"**{_title(k['mode'])} ({k['mode']}):** {k['why']}")
    return pick


#######################################################################################################################
# Run
#######################################################################################################################
def _run(cfg, pick):
    rows = []
    with st.status("Comparing the models …", expanded=True) as status:
        bar, box = st.progress(0.0), st.empty()
        for i, m in enumerate(pick):
            bar.progress(i / len(pick), text=f"{i + 1} of {len(pick)}: {_title(m)}")
            rows.append(C.evaluate(cfg, m, forms.schema(), lambda s: box.code(s[-2000:], language=None, height=180)))
        bar.progress(1.0, text="Finished")
        status.update(label="Finished", state='complete', expanded=False)
    st.session_state[f'{K}|res'] = {'rows': rows, 'stamp': _stamp(cfg), 'time': time.strftime('%H:%M'), 'far': preview.warn(cfg)}


#######################################################################################################################
# Results
#######################################################################################################################
def _open(row):
    """Shows the run of one model on its own page."""
    m = row['mode']
    st.session_state.runs[m] = row['run']
    st.session_state[f"goto|{m}"], st.session_state[f"res|latest|{m}"] = 'Results', True
    st.session_state[f'{K}|go'] = m


def _scatter(good, i, tol):
    """Error over size: good models are at the bottom left."""
    s = [r['kB'] for r in good]
    fig = go.Figure(go.Scatter(x=s, y=[r['mae'] for r in good], mode='markers', name='models',
                               marker=dict(size=13, color=[look.MAIN if k == i else look.WORST for k in range(0, len(good))]),
                               customdata=[_title(r['mode']) for r in good], hovertemplate='%{customdata}: %{x:.3g} kB, %{y:.3g} K<extra></extra>'))
    look.layout(fig, "Small and accurate models are at the bottom left", 340, "size of the model [kB]", "average error [K]")
    lo, hi = np.log10(min(s)), np.log10(max(s))
    pad = 0.12 * max(hi - lo, 0.6)
    top = max(r['mae'] for r in good)
    fig.update_xaxes(type='log', range=[lo - pad, hi + 3 * pad], showgrid=True, dtick=1)
    fig.update_yaxes(range=[-0.08 * top, 1.25 * top], zeroline=True)
    done = []
    for k, r in enumerate(good):                                        # labels that would lie on each other go up
        near = sum(abs(np.log10(r['kB']) - a) < 0.07 * (hi - lo + 4 * pad) and abs(r['mae'] - b) < 0.09 * top for a, b in done)
        done.append((np.log10(r['kB']), r['mae']))
        look.label(fig, float(np.log10(r['kB'])), r['mae'], r['mode'], look.INK if k == i else look.INK2, 'top', dy=8 + 15 * near)
    return fig


def results(state, cfg):
    rows = state['rows']
    G = cfg[A.RUN_SECTION]
    tol = float(G.get('errT') or facts.TOL)
    good = sorted([r for r in rows if not r['error']], key=lambda r: r['mae'])
    bad = [r for r in rows if r['error']]
    i, why = C.best(good, tol)
    if i is None:
        look.verdict('bad', "No model could be calculated", f"The first message was: {bad[0]['error'].splitlines()[0]}", "No result")
        return
    b, a = good[i], good[0]
    lim = tol / 100 * b['span']
    if why == 'none':
        head, lv, tag = "No model is accurate enough yet", 'bad', "Not good enough"
        txt = (f"The best one, {_title(b['mode'])}, is off by **{_kel(b['mae'])}** on average, {two(b['rel'])} % of the heating "
               f"(accepted: {two(tol)} %). Add training data or more detail to the model.")
    else:
        head, lv, tag = f"{_title(b['mode'])} fits best", 'good', "Recommendation"
        txt = f"It is off by **{_kel(b['mae'])}** on average, {two(b['rel'])} % of the heating (accepted: {two(tol)} %), and needs {_size(b['kB'])}."
        if b is not a:
            txt += f" {_title(a['mode'])} is a little more accurate ({_kel(a['mae'])}) but needs {_size(a['kB'])}."
    look.verdict(lv, head, txt, tag, "The smallest model with an accepted error that is close to the most accurate one.")
    st.space('xsmall')
    c = st.columns(3, gap='medium')
    c[0].metric("Average error", _kel(b['mae']), help="Mean absolute error of the test data, average over all temperatures.")
    c[1].metric("Largest error", two(b['max'], 'K'), help="The worst single moment of the test data; keep it as a margin.")
    c[2].metric("Size of the model", _size(b['kB']), help="Memory for the numbers of the model with 32 bits each.")

    c1, c2 = st.columns(2, gap='medium')
    with c1, look.box('cmp-err', "How accurate is each model?", "Average error of the test data, the best one on top.", 'bar_chart'):
        top = max(r['mae'] for r in good)
        look.draw(look.bars([_title(r['mode']) for r in good], [r['mae'] for r in good],
                            f"{_title(a['mode'])} has the smallest error" if len(good) > 1 else "Error of the model", "average error [K]", unit=' K',
                            strong=(i,), texts=[_kel(r['mae']) for r in good], limit=(lim, f"accepted: {two(lim)} K") if lim < 2 * top else None), f"{K}|bars")
    with c2, look.box('cmp-size', "What does the accuracy cost?", "A small model runs on a small controller.", 'memory'):
        P = [r for r in good if np.isfinite(r['kB']) and r['kB'] > 0]
        if P:
            look.draw(_scatter(P, next((k for k, r in enumerate(P) if r is b), -1), tol), f"{K}|size")

    with look.box('cmp-why', "What the result means", "For your data and the present settings.", 'lightbulb'):
        S = []
        if len(good) > 1:
            z = good[-1]
            S.append(f"**{_title(z['mode'])}** has the largest error ({_kel(z['mae'])}" + (f", {two(z['mae'] / a['mae'])} times the best one"
                                                                                       if a['mae'] >= 0.01 else '') + ").")
        ml = next((r for r in good if r['mode'] in ('ML', 'DL')), None)
        ph = next((r for r in good if r['mode'] not in ('ML', 'DL', 'PI')), None)
        if ml and ph:
            S.append("The models with a physical structure follow these data better than the learned models." if ph['mae'] < ml['mae'] else
                     "The learned model finds effects that a linear heat path cannot describe.")
        if state.get('far'):
            S.append(f"**Outside the training:** {state['far'][0]} Learned models are at a disadvantage there.")
        if any(r.get('fix') for r in good):
            S.append("**Constant resistances:** the settings ask for resistances that follow a measured value such as the coolant flow, but "
                     "the data have no such column. The comparison used constant resistances instead.")
        if any(r.get('parts') for r in good):
            S.append("Machine learning has one model for each temperature; its size and time are the sums.")
        if good[0]['src'] != 'train' and preview.same(G):
            S.append("**Training and test use the same record.** Choose another test record to see how good the models are for a new load.")
        if good[0]['src'] == 'train':
            S.append("**No test data are chosen.** The errors only show how well the models repeat the training data.")
        S.append("Every model uses the present settings. Fine tuning can change the order, for example with the page *" + ("Study" if st.session_state.get('expert') else "Which setting is best?") + "*.")
        S.append("The test data chose the model. Check the final model with one more record that no model has seen.")
        st.markdown('\n'.join(f"- {s}" for s in S))
        for r in bad:
            st.markdown(f":orange[:material/warning:] **{_title(r['mode'])}** stopped: {r['error'].splitlines()[0][0:300]}")

    with look.box('cmp-all', "All numbers", "Open a model to see its curves, its parameters and the export.", 'table_chart'):
        table(pd.DataFrame([{'model': f"{_title(r['mode'])} ({r['mode']})", 'average error (K)': r['mae'], 'share of the heating (%)': r['rel'],
                             'largest error (K)': r['max'], 'size (kB)': r['kB'], 'training (s)': r['train'], 'prediction (ms)': 1e3 * r['test']}
                            for r in good]), hide_index=True)
        c1, c2 = st.columns([2, 1], vertical_alignment='bottom', gap='medium')
        k = c1.selectbox("Model to open", range(0, len(good)), i, format_func=lambda v: f"{_title(good[v]['mode'])} ({good[v]['mode']})",
                         key=f"{K}|one|{state['time']}", help=tip("Model to open"))
        c2.button("Open the result", icon=':material/open_in_new:', on_click=_open, args=(good[k],), width='stretch', key=f"{K}|open")


#######################################################################################################################
# Page
#######################################################################################################################
def page():
    ss = st.session_state
    m = ss.pop(f'{K}|go', None)
    if m:                                                               # button 'Open the result'
        from gui.simple.topics import topic_of
        from gui.views.registry import PAGES
        if m in PAGES and ss.get('expert'):
            forms.cfg()[A.RUN_SECTION]['mode'] = m
            st.switch_page(PAGES[m])
        elif PAGES:
            t, q = topic_of(m, forms.cfg())
            forms.cfg()[A.RUN_SECTION]['mode'] = m
            ss[f"topic|{t}"], ss[f"goto|{t}"] = q, 'Results'
            ss.pop(f"pick|{m}", None)
            st.switch_page(PAGES[t])
    cfg = forms.cfg()
    st.title("Which model fits best?")
    st.caption("Trains and checks all suitable models with your data and recommends the smallest one that is accurate enough.")
    good = _data(cfg)
    pick = _choice(cfg)
    state = ss.get(f'{K}|res')
    if ss.pop(f'start|{K}', False) and pick and good:
        _run(cfg, pick)
        st.rerun()
    fresh = bool(state) and state['stamp'] == _stamp(cfg)
    if state:
        if not fresh:
            st.markdown(":orange[:material/refresh:] **The inputs have changed** since this comparison. Press Run to repeat it.")
        results(state, cfg)
    say = ":red[:material/error:] **The data cannot be read.** Choose them on the start page first." if not good else \
        ":red[:material/error:] **Choose at least one model.**" if not pick else \
        ":green[:material/check_circle:] The result belongs to these inputs." if fresh else \
        f":green[:material/check_circle:] **Ready.** {len(pick)} model{'s' if len(pick) > 1 else ''} will be trained one after the other."
    look.run_bar(K, say, lambda: ss.update({f'start|{K}': True}), ready=bool(good and pick), again=bool(state), fresh=fresh)


#######################################################################################################################
# References
#######################################################################################################################
