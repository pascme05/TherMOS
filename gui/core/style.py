#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         style.py
# Date:         07.11.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
This function defines small helpers of the GUI charts and tables. Colours, chart template and boxes are in gui/look. Categorical colours are assigned in fixed order and follow the entity (e.g. a component keeps
its colour on every chart).
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import re
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gui import look
from gui.core import present
from gui.look import SERIES, SEQ, DIV, INK, INK2                      # colours and chart template: gui/look/look.py

#######################################################################################################################
# Colours
#######################################################################################################################
TEMP = 'RdBu_r'                                                         # every temperature field: blue cold, red hot
STATUS = {'good': '#0ca30c', 'warning': '#fab219', 'serious': '#ec835a', 'critical': '#d03b3b'}
MUTED = '#898781'
SYS_COLOR = INK2                                                       # the system total is drawn neutral


def color(i):
    """Categorical colour of slot i (folded onto the eight slots, callers keep series counts small)."""
    return SERIES[i % len(SERIES)]


def entity_colors(names):
    """Fixed colour per entity name; 'Sys' is drawn neutral."""
    out, k = {}, 0
    for n in names:
        if str(n) == 'Sys':
            out[n] = SYS_COLOR
        else:
            out[n] = color(k)
            k += 1
    return out


#######################################################################################################################
# Helpers
#######################################################################################################################
def show(fig, height=380, key=None, legend_below=False, info=None):
    """
    Renders a figure with the GUI template and a consistent height (legend below for narrow columns). An
    explanation of the chart (argument info or gui/core/chart_help.py for the calling view) is shown on hover over
    the info line above the chart, on the tools and theory pages as a grey line below it.
    """
    if info is None:
        from gui.core.chart_help import lookup
        info = lookup(sys._getframe(1).f_code.co_name, key)
    tools = st.session_state.get('_tools_page', False)                         # tools and theory: help below the chart
    title = re.sub(r'<[^>]+>', ' ', str(fig.layout.title.text or '')).strip()
    if tools and not present.in_box():                                         # chart alone: own box, title on top
        fig.update_layout(title=None, margin=dict(t=30))
        with present.box(title or "Chart", icon='show_chart', kind='tbox'):
            _draw(fig, height, key, legend_below)
            present.footer(info)
        return
    if info and not tools:
        st.caption(":material/info: How to read this chart", help=info)
    _draw(fig, height, key, legend_below)
    if tools:
        present.footer(info)


def _draw(fig, height, key, legend_below):
    fig.update_layout(height=height)
    if not fig.layout.title.text:                                              # no empty space where the title would be
        top = any((a.y or 0) >= 0.9 and a.yref == 'paper' for a in fig.layout.annotations or [])
        n = sum(bool(d.name) and d.showlegend is not False for d in fig.data)
        fig.update_layout(margin=dict(t=44 if top or (n > 1 and not legend_below) else 16))
    if legend_below or any(a.yanchor == 'bottom' and (a.y or 0) >= 0.9 for a in fig.layout.annotations or []):
        fig.update_layout(legend=dict(y=-60 / max((height or 420) - 180, 90), yanchor='top'), margin=dict(b=100))      # subplot titles on top
    st.plotly_chart(fig, theme=None, key=key, config={'displaylogo': False, 'toImageButtonOptions': {'scale': 2}})


def line(x, y, name, i=0, dash=None, width=2, **kw):
    return go.Scatter(x=x, y=y, name=name, mode=kw.pop('mode', 'lines'),
                      line=dict(color=kw.pop('c', color(i)), width=width, dash=dash), **kw)


def stem(x, y, name, i=0, hover='%{x:.2f}<br>%{y:.4g}', base=0.0):
    """Stem plot (vertical line from base with a dot on top) as two traces; base > 0 for log axes."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    xs = np.column_stack([x, x, np.full_like(x, np.nan)]).ravel()
    ys = np.column_stack([np.full_like(y, base), y, np.full_like(y, np.nan)]).ravel()
    c = color(i)
    return [go.Scatter(x=xs, y=ys, mode='lines', line=dict(color=c, width=1.2), hoverinfo='skip',
                       showlegend=False, connectgaps=False),
            go.Scatter(x=x, y=y, mode='markers', name=name, marker=dict(color=c, size=6),
                       hovertemplate=hover + '<extra></extra>')]


def band(x, lo, hi, name, c, opacity=0.18, showlegend=True):
    """Filled confidence band between lo and hi (two traces)."""
    rgba = _rgba(c, opacity)
    return [go.Scatter(x=x, y=hi, mode='lines', line=dict(width=0), hoverinfo='skip', showlegend=False),
            go.Scatter(x=x, y=lo, mode='lines', line=dict(width=0), fill='tonexty', fillcolor=rgba, name=name,
                       hoverinfo='skip', showlegend=showlegend)]


_rgba = look._rgba


def downsample(n, max_points=4000):
    """Stride that keeps long time series responsive in the browser."""
    return max(1, int(n // max_points))


SCI_HI, SCI_LO = 1e6, 1e-3                                  # outside this range numbers are shown scientifically


def fmt(x, unit='', digits=3):
    """
    Number for tiles, captions and labels: `digits` significant digits, thousands separators, no exponent between
    1e-3 and 1e6 (1,192 · 0.0959 · 146), compact scientific notation outside (4.36e-8, 2.5e6).
    """
    try:
        x = float(x)
    except (TypeError, ValueError):
        return '–'
    if not np.isfinite(x):
        return '–' if x != x else ('∞' if x > 0 else '−∞')
    if x == 0:
        s = '0'
    elif abs(x) >= SCI_HI or abs(x) < SCI_LO:
        m, e = f"{x:.{max(digits - 1, 0)}e}".split('e')
        m = m.rstrip('0').rstrip('.') if '.' in m else m
        s = f"{m}e{int(e)}"
    else:
        d = max(0, digits - 1 - int(np.floor(np.log10(abs(x)))))
        s = f"{round(x, d):,.{d}f}"
        if '.' in s:
            s = s.rstrip('0').rstrip('.')
    return f"{s} {unit}".strip()


GENERIC = {None, '%g', '%.2g', '%.3g', '%.4g', '%.5g', '%.6g'}


def num_format(values, digits=4):
    """printf format for a numeric table column: integers, fixed decimals or scientific (see fmt)."""
    v = pd.to_numeric(pd.Series(values), errors='coerce').to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    if not v.size:
        return None
    a = np.abs(v)
    amax = a.max()
    nz = a[a > 0]
    amin = nz.min() if nz.size else 0.0
    if np.all(v == np.round(v)) and amax < SCI_HI:                    # exact integers only
        return '%d'
    if amax >= SCI_HI or (amin and amin < SCI_LO) or (amin and amax / amin > 1e5):
        return f"%.{digits - 2}e"
    d = int(np.clip(digits - 1 - np.floor(np.log10(amax)), 0, digits))
    return f"%.{d}f"


def table(df, column_config=None, **kw):
    """st.dataframe with an automatic number format per numeric column (explicit formats are kept)."""
    cfg = dict(column_config or {})
    if isinstance(df, pd.DataFrame):
        for c in df.columns:
            col = df[c]
            if not (pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)):
                continue
            entry = cfg.get(c)
            if isinstance(entry, dict):
                tc = entry.get('type_config') or {}
                if tc.get('type') not in (None, 'number') or tc.get('format') not in GENERIC:
                    continue
                f = num_format(col)
                if f:
                    cfg[c] = {**entry, 'type_config': {**tc, 'type': 'number', 'format': f}}
            elif entry is None:
                f = num_format(col)
                if f:
                    cfg[c] = st.column_config.NumberColumn(format=f)
    return st.dataframe(df, column_config=cfg, **kw)


def status_badge(text, level):
    """Status shown as icon + label (colour never carries the meaning alone)."""
    icon = {'good': ':material/check_circle:', 'warning': ':material/warning:', 'serious': ':material/error:',
            'critical': ':material/cancel:'}[level]
    col = {'good': 'green', 'warning': 'orange', 'serious': 'orange', 'critical': 'red'}[level]
    st.markdown(f":{col}-badge[{icon} {text}]")
