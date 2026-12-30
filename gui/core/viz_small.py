#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         viz_small.py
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
Results tab "Smaller model": the user sets the permitted error, the toolkit builds smaller candidates of the trained model
(src/py/model/compress.py) and the tab shows their error over their size and the smallest one that is good enough.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import copy

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gui.core import files, forms, present
from gui.core.style import MUTED, STATUS, color, show, table
from gui.core.terms import tip

HEAD = ("Can the model be smaller?", "Smaller candidates of this model, their error and their size.", 'compress')
MODES = ('RC', 'SS', 'SF', 'PO', 'PS', 'DL', 'PI')
HOW = {'RC': "The toolkit joins RC pairs with similar time constants.",
       'SS': "The toolkit removes states that hardly change the temperature.",
       'SF': "The toolkit joins stages of the ladders.",
       'PO': "The toolkit removes temperature patterns with little energy.",
       'PS': "The toolkit removes temperature patterns with little energy.",
       'DL': "The toolkit removes weak channels, trains small networks and stores weights with 8 bits.",
       'PI': "The toolkit removes weak channels, trains small networks and stores weights with 8 bits."}


#######################################################################################################################
# Helper
#######################################################################################################################
def _k(x):
    """Temperature with two significant digits."""
    return "less than 0.001" if x < 1e-3 else f"{x:.2g}" if x < 10 else f"{x:.0f}"


def start_limit(F):
    """Permitted error at the start: 1.5 times the present error, at least 1 % of the temperature rise."""
    e, y = F['yT'] - F['yP'], F['yT']
    v = max(1.5 * float(np.sqrt(np.nanmean(e ** 2))), 0.01 * float(np.nanmax(y) - np.nanmin(y)), 1e-3)
    return float(f"{v:.2g}")


def _run(run, change, spin):
    """Runs the toolkit with changed run settings, without a new training of the present model."""
    from gui.core.runner import run_mode
    cfg = copy.deepcopy(run['setup'])
    cfg['Run'].update(change, train=0)
    with st.spinner(spin):
        r = run_mode(cfg, run['mode'], forms.schema())
    if r['error']:
        st.error(r['error'].split('\n')[0] + " Run the model again if its file is missing.")
        return None
    files.save_run(r)
    return r


def finding(s):
    """Sentences about the candidates."""
    rows, i = s['rows'], s['pick']
    if len(rows) < 2:
        return [s['note']]
    a = rows[0]
    same = [] if s.get('own', True) else ["The validation data are the same as the training data. Use other validation data for a "
                                          "safe choice."]
    if i is None:
        b = min(rows[1:], key=lambda r: r['errVal'])
        out = [f"No smaller model has an error below {_k(s['limit'])} K. The best one, *{b['name']}*, has {_k(b['errVal'])} K."]
        if a['errVal'] > s['limit']:
            out.append(f"The present model itself has {_k(a['errVal'])} K. Permit a larger error, or train a better model first.")
        return out + same
    r = rows[i]
    out = [f"Take **{r['name']}**: it needs {100 * r['kB'] / a['kB']:.0f} % of the memory, {_k(r['kB'])} kB instead of {_k(a['kB'])} kB.",
           f"Its error on the validation data is {_k(r['errVal'])} K. The present model has {_k(a['errVal'])} K."]
    if r['errTest'] > 1.5 * s['limit']:
        out.append(f"Be careful: on the test data its error is {_k(r['errTest'])} K, above the permitted {_k(s['limit'])} K. The test "
                   "load differs from the validation data.")
    return out + same


#######################################################################################################################
# View
#######################################################################################################################
def view(run, F, key):
    m, data = run['mode'], run['data']
    s = next(iter((data.get('small') or {}).values()), None)
    net = m in ('DL', 'PI')
    st.markdown(HOW[m] + " It then takes the smallest one whose error you permit.")
    c = st.columns([1, 1, 1.2] if net else [1, 1.2, 1], vertical_alignment='bottom')
    lim = c[0].number_input("Permitted error [K]", 0.0001, 1000.0, float(s['limit']) if s else start_limit(F), key=f"{key}|lim",
                            format='%g', help=tip("Permitted error [K]"))
    ep = int(c[1].number_input("Epochs for each small network", 1, 500, 10, key=f"{key}|ep",
                               help=tip("Epochs for each small network"))) if net else 5
    if c[2 if net else 1].button("Make it smaller", type='primary', icon=':material/compress:', key=f"{key}|go", width='stretch',
                                 help="Builds the smaller models and tests each of them. The present model stays as it is."):
        r = _run(run, dict(small=1, smallErr=lim, smallEp=ep), "Building and testing smaller models …")
        if r:
            st.session_state.setdefault('runs', {})[m] = r
            st.session_state[f"res|latest|{m}"] = True                         # the results view changes its selection
            st.rerun()
    if not s:
        present.interpretation([f"A good start for the permitted error is {_k(start_limit(F))} K. This is 1.5 times the present error, "
                                "but at least 1 % of the temperature rise."])
        return
    rows, i = s['rows'], s['pick']
    if len(rows) > 1:
        _chart(s, key)
        df = pd.DataFrame([{'model': ("✓ " if n == i else "") + r['name'], 'method': r['how'], 'size [kB]': r['kB'],
                            'values': r['par'], 'error validation [K]': r['errVal'], 'error test [K]': r['errTest'],
                            'time of the test [ms]': 1e3 * r['time']} for n, r in enumerate(rows)])
        table(df, hide_index=True, column_config={
            'size [kB]': st.column_config.NumberColumn(format='%.3g', help="Memory for the numbers of the model."),
            'values': st.column_config.NumberColumn(help="How many numbers the model has."),
            'error validation [K]': st.column_config.NumberColumn(format='%.3g', help="This error decides (RMSE)."),
            'error test [K]': st.column_config.NumberColumn(format='%.3g', help="Only for information, it does not decide."),
            'time of the test [ms]': st.column_config.NumberColumn(format='%.1f', help="Calculation time for the test data.")})
        present.footer(s['note'] + " The error is the RMSE, the typical difference from the measurement.")
    present.interpretation(finding(s))
    if i is not None:
        name = run['setup']['Run']['name'] + '_small'
        if st.button("Use the smaller model", icon=':material/check:', key=f"{key}|use",
                     help=f"Opens the results of the smaller model under the name {name}."):
            r = _run(run, dict(name=name, small=0), "The smaller model calculates the test data …")
            if r:
                forms.set_config(r['setup'], name)
                st.session_state.setdefault('runs', {})[m] = r
                st.session_state[f"goto|{m}"] = 'Results'
                st.session_state[f"res|latest|{m}"] = True
                st.rerun()


def _chart(s, key):
    rows, i = s['rows'], s['pick']
    fig = go.Figure()
    G = [("Present model", [0], MUTED, 'square', 13), ("Smaller models", [n for n in range(1, len(rows)) if n != i], color(0), 'circle', 9)]
    if i is not None:
        G.append(("Smallest good model", [i], STATUS['good'], 'star', 17))
    near, low = set(), s['limit'] / 1000                                       # an error of almost zero stays on the chart
    err = [max(r['errVal'], low) for r in rows]
    for n, idx, col, sym, size in G:
        fig.add_trace(go.Scatter(x=[rows[k]['kB'] for k in idx], y=[err[k] for k in idx], mode='markers', name=n,
                                 marker=dict(color=col, symbol=sym, size=size), customdata=[[rows[k]['name'], _k(rows[k]['errVal'])] for k in idx],
                                 hovertemplate='%{customdata[0]}<br>%{x:.3g} kB<br>%{customdata[1]} K<extra></extra>'))
        near |= {k for k in idx if n != "Smaller models"}
    for k in near:
        fig.add_annotation(x=np.log10(rows[k]['kB']), y=np.log10(err[k]), text=rows[k]['name'], showarrow=False,
                           yshift=-20, font=dict(size=12))
    fig.add_hline(y=s['limit'], line=dict(color=STATUS['critical'], dash='dash', width=1.5))
    fig.add_annotation(x=1, xref='paper', y=np.log10(s['limit']), text="permitted error", showarrow=False, xanchor='right', yshift=10,
                       font=dict(color=STATUS['critical'], size=12))
    lo, hi = min(min(err), s['limit']), max(max(err), s['limit'])
    fig.update_layout(title="Error and size of the models", xaxis=dict(type='log', title='size [kB]'),
                      yaxis=dict(type='log', title='error of the validation data [K]', range=[np.log10(lo) - 0.35, np.log10(hi) + 0.3]))
    show(fig, 380, key=f"{key}|chart", info="Each point is one model. Left is smaller, down is better. Points below the dashed line "
                                            "are good enough. Errors below a thousandth of the permitted error stand at the "
                                            "lower edge.")


#######################################################################################################################
# References
#######################################################################################################################
