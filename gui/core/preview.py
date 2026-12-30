#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         preview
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
Preview of the chosen data for the page 'Inputs': training data and test data side by side, with the loss above and the
temperature below (curves over time), or the hottest moment of both (temperature maps). The data come from the loader of
the toolkit (loadData), so the preview shows exactly the records, samples and channels that a run uses. The same data
answer the question before the run: do the test data lie in the range of the training data?
Functions:  load(cfg):          thinned data {'tr', 'te', 'rng', ...} or None if the data cannot be read
            same(G):            True if a test record is also a training record
            warn(cfg):          sentences if the test data leave the trained range
            show(cfg, key):     picture of the preview, returns False if there is nothing to show
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import adapter as A
from gui import look
from gui.core import dataset, ranges

# ==============================================================================
# External
# ==============================================================================
import copy
import json
import os

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.spatial import cKDTree

NMAX = 700                                                              # samples per curve
CURVES = 3                                                              # curves per picture
SHADE = 'rgba(240,165,0,0.16)'                                          # test samples outside the trained range


#######################################################################################################################
# Data
#######################################################################################################################
def same(G):
    """True if a test record is also a training record: the check then says nothing about new loads."""
    sep = int(G.get('datSep', 1) or 1)
    if sep == 1:
        return G.get('teFile') in (G.get('trFile') or [])
    te, tr = (G.get('teSheet'), G.get('trSheet')) if sep == 2 else (G.get('teID'), G.get('trID')) if sep == 3 else (None, None)
    te = te if isinstance(te, (list, tuple)) else [te] if te not in (None, '') else []
    return bool(set(te) & set(tr or []))


def _names(G):
    te = [G.get('teFile')] if int(G.get('datSep', 1) or 1) == 1 else []
    return [str(n) for n in [*(G.get('trFile') or []), *te] if n]


@st.cache_data(show_spinner="Reading the data …", max_entries=12)
def _load(key, _cfg):
    """key: all settings that change the data (JSON); the configuration itself is not part of the cache key."""
    from src.py.data.loadData import loadData
    from src.py.general.rangeCheck import rangeCheck, rangeMask
    cfg = copy.deepcopy(_cfg)
    G = A.flat_setup({**cfg, A.RUN_SECTION: {'legacy': 0, **cfg[A.RUN_SECTION], 'vlFile': [], 'vlSheet': [], 'vlID': []}},
                     cfg[A.RUN_SECTION].get('mode', 'SS'))
    try:
        data = loadData({k: cfg[k] for k in ('Exp', 'Dat', 'Mdl', 'Par')}, G, A.paths())
        tr, te = data['tr'], data['te']
        rng = rangeCheck(tr, te, G) if te is not None else None
        out = {'dim': int(tr.get('Dim', 1)), 'inp': list(G.get('inp') or []), 'out': list(G.get('out') or [])}
        for k, d in (('tr', tr), ('te', te)):
            if d is None:
                out[k] = None
                continue
            X, y, t = np.asarray(d['X'], dtype=float), np.asarray(d['y'], dtype=float), np.asarray(d['t'], dtype=float).ravel()
            s = max(1, int(np.ceil(len(X) / NMAX)))
            out[k] = {'t': t[::s] - t[0], 'n': len(d['X2']), 'ends': np.cumsum([len(x) for x in d['X2']])[:-1] // s}
            if out['dim'] == 1:
                out[k].update(X=X[::s], y=y[::s])
            else:
                i = int(np.argmax(np.max(y, axis=1)))
                out[k].update(q=np.sum(X, axis=1)[::s], hot=np.max(y, axis=1)[::s], map=y[i].astype(np.float32), at=float(t[i] - t[0]))
                out['geo'] = {q: d['Data'][q] for q in ('geo', 'dx', 'dy', 'dz', 'Lx', 'Ly', 'Lz') if q in d['Data']}
        if rng is not None:
            s = max(1, int(np.ceil(len(rng['out']) / NMAX)))
            m = rangeMask(rng, str(cfg[A.RUN_SECTION].get('mode')).lower())
            out['far'] = np.logical_or.reduceat(m, np.arange(0, len(m), s))
            out['rng'] = A.compact_range(rng)
        return out
    except (SystemExit, Exception):                                     # wrong files or columns: the checks explain it
        return None


def load(cfg):
    G = cfg[A.RUN_SECTION]
    use = {k: G.get(k) for k in (*A.DATA_FIELDS, 'mode')}
    age = [(n, dataset._mtime(n, G.get('format', 'mat'))) for n in _names(G)]
    if not age or any(a == 0 for _, a in age):
        return None
    return _load(json.dumps([use, cfg['Exp'], age], sort_keys=True, default=str), cfg)


#######################################################################################################################
# Picture
#######################################################################################################################
def spans(t, far):
    """Time spans [(start, end)] of the samples outside the trained range, at most 40."""
    m = np.r_[False, np.asarray(far, dtype=bool)[0:len(t)], False].astype(int)
    a, b = np.flatnonzero(np.diff(m) == 1), np.flatnonzero(np.diff(m) == -1) - 1
    gap = (t[-1] - t[0]) / 150
    out = []
    for i, j in zip(a, b):
        if out and t[i] - out[-1][1] < gap:                             # close spans become one
            out[-1][1] = t[j]
        else:
            out.append([t[i], t[j]])
    return [(x, max(y, x + gap)) for x, y in out][0:40]


def _unit(t):
    return (3600, 'h') if t > 7200 else (60, 'min') if t > 300 else (1, 's')


def _head(fig, names, more, ref, colors=look.SERIES):
    """Names of the curves in their colours above a row."""
    txt = ' · '.join(f"<span style='color:{colors[i]}'><b>{n}</b></span>" for i, n in enumerate(names))
    fig.add_annotation(xref='paper', yref=f'{ref} domain', x=0, y=1.03, xanchor='left', yanchor='bottom', showarrow=False,
                       text=txt + (f" and {more} more" if more > 0 else ''), font=dict(size=12, color=look.INK2))


def curves(D):
    """Loss and temperature of the training data (left) and of the test data (right)."""
    parts = [k for k in ('tr', 'te') if D[k] is not None]
    field = D['dim'] > 1
    if field:                                                           # total heat and hottest point over time
        top = max(float(np.max(D['tr']['q'])), 1e-300)
        rows = [(["heat"], {k: 100 * D[k]['q'][:, None] / top for k in parts}, "heat [%]"),
                (["hottest point"], {k: D[k]['hot'][:, None] for k in parts}, "°C")]
    else:
        X = {k: D[k]['X'] for k in parts}
        span = np.max(np.abs(X['tr']), axis=0)
        lab = "input"
        if len(span) > 1 and np.min(span[span > 0], initial=np.inf) < np.max(span) / 30:       # different units
            X, lab = {k: 100 * X[k] / np.where(span > 0, span, 1) for k in parts}, "input [% of max.]"
        rows = [(D['inp'], X, lab), (D['out'], {k: D[k]['y'] for k in parts}, "°C")]
    n = len(parts)
    fig = make_subplots(rows=2, cols=n, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.07, vertical_spacing=0.13)
    k0 = {k: _unit(D[k]['t'][-1]) for k in parts}
    for r, (names, V, lab) in enumerate(rows, 1):
        for c, k in enumerate(parts, 1):
            for i in range(0, min(V[k].shape[1], CURVES)):
                nm = names[i] if i < len(names) else f"{i + 1}"
                fig.add_trace(go.Scatter(x=D[k]['t'] / k0[k][0], y=V[k][:, i], mode='lines', name=nm, line=dict(color=look.SERIES[i], width=1.6),
                                         hovertemplate=nm + ' %{y:.4g}<extra></extra>'), r, c)
            for e in D[k]['ends'][0:40]:
                fig.add_vline(x=D[k]['t'][min(e, len(D[k]['t']) - 1)] / k0[k][0], line=dict(color='#d9e4f3', width=1), row=r, col=c)
            if k == 'te' and D.get('far') is not None:
                for a, b in spans(D['te']['t'], D['far']):
                    fig.add_vrect(x0=a / k0[k][0], x1=b / k0[k][0], fillcolor=SHADE, line_width=0, layer='below', row=r, col=c)
        fig.update_yaxes(title_text=lab, rangemode='tozero' if r == 1 else 'normal', row=r, col=1)
        _head(fig, [str(v) for v in names[0:CURVES]], len(names) - CURVES, 'y' if r == 1 else f'y{n + 1}')
    for c, k in enumerate(parts, 1):
        rec = f" · {D[k]['n']} records" if D[k]['n'] > 1 else ''
        fig.add_annotation(xref='x domain' if c == 1 else f'x{c} domain', yref='paper', x=0, y=1.23 if field else 1.17, xanchor='left', showarrow=False, font=dict(size=14, color=look.INK),
                           text=f"<b>{'Training' if k == 'tr' else 'Test'}</b>{rec}")
        fig.update_xaxes(title_text=f"time [{k0[k][1]}]", row=2, col=c)
    fig.update_layout(height=300 if field else 370, showlegend=False, margin=dict(l=10, r=10, t=58, b=10), plot_bgcolor='rgba(0,0,0,0)', hovermode='closest')
    fig.update_xaxes(showgrid=False, exponentformat='none')
    fig.update_yaxes(exponentformat='none', nticks=5)
    return fig


def _layer(v, geo, z):
    """Temperatures of the layer at the height z on a regular grid: mean of the nearest nodes, weighted with the distance. Much
    faster than the 3D mesh of the results and accurate enough for a preview."""
    n = max(2, int(140 / max(np.ptp(geo[:, 0]) / max(np.ptp(geo[:, 1]), 1e-12), 1.0)))
    x, y = np.linspace(0, np.ptp(geo[:, 0]), 140), np.linspace(0, np.ptp(geo[:, 1]), min(n, 140))
    P = np.stack([*np.meshgrid(x, y), np.full((len(y), len(x)), z)], axis=-1)
    d, i = cKDTree(geo - geo.min(axis=0)).query(P, k=min(6, len(geo)))
    w = 1 / np.maximum(d, 1e-9) ** 2
    return np.sum(w * np.asarray(v, dtype=float)[i], axis=-1) / np.sum(w, axis=-1), x, y


def maps(D):
    """Hottest moment of the training data and of the test data on one colour scale (3D: layer of the hottest point)."""
    from gui.core.viz_thermos import _grid
    parts = [k for k in ('tr', 'te') if D[k] is not None]
    lo, hi = min(float(D[k]['map'].min()) for k in parts), max(float(D[k]['map'].max()) for k in parts)
    geo = np.asarray(D['geo']['geo'], dtype=float)
    z = 0.0
    if geo.shape[1] > 2:
        z = float(geo[int(np.argmax(D['tr']['map'])), 2] - geo[:, 2].min())
    fig = make_subplots(rows=1, cols=len(parts), horizontal_spacing=0.04, shared_yaxes=True)
    for c, k in enumerate(parts, 1):
        [F, x, y] = _layer(D[k]['map'], geo, z) if geo.shape[1] > 2 else _grid(D[k]['map'], D['geo'])
        fig.add_trace(go.Heatmap(z=F[0] if F.ndim == 3 else F, x=1e3 * x, y=1e3 * y, colorscale=look.SEQ, zmin=lo, zmax=hi,
                                 showscale=c == len(parts), colorbar=dict(title='°C', thickness=12),
                                 hovertemplate='%{x:.1f} / %{y:.1f} mm: %{z:.1f} °C<extra></extra>'), 1, c)
        u = _unit(D[k]['at'])
        fig.add_annotation(xref='x domain' if c == 1 else f'x{c} domain', yref='paper', x=0, y=1.02, xanchor='left', yanchor='bottom',
                           showarrow=False, font=dict(size=13, color=look.INK),
                           text=f"<b>{'Training' if k == 'tr' else 'Test'}</b> · {D[k]['map'].max():.1f} °C after "
                                f"{look.fmt(D[k]['at'] / u[0])} {u[1]}")
        fig.update_xaxes(title_text="x [mm]", showgrid=False, row=1, col=c)
    r = (y[-1] - y[0]) / max(x[-1] - x[0], 1e-12)
    if 0.3 < r < 3:
        for c in range(1, len(parts) + 1):
            fig.update_yaxes(scaleanchor='x' if c == 1 else f'x{c}', constrain='domain', row=1, col=c)
        fig.update_xaxes(constrain='domain')
    fig.update_yaxes(title_text="y [mm]", showgrid=False, row=1, col=1)
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=34, b=10), plot_bgcolor='rgba(0,0,0,0)', showlegend=False)
    return fig


def warn(cfg):
    """[what lies outside, what it means], [] if nothing does or if the data cannot be read."""
    D = load(cfg)
    return ranges.texts(D['rng'], cfg[A.RUN_SECTION].get('mode')) if D and D.get('rng') else []


def show(cfg, key):
    D = load(cfg)
    if D is None:
        st.markdown(":gray[:material/hourglass_empty: The preview appears here as soon as the files and columns fit together.]")
        return False
    if D['dim'] > 1:
        look.draw(maps(D), f"{key}|map")
    look.draw(curves(D), f"{key}|cur")
    note = ["Training and test use the same record."] if same(cfg[A.RUN_SECTION]) else []
    if D['te'] is None:
        note.append("No test data chosen.")
    elif D.get('far') is not None and np.any(D['far']):
        note.append("Orange: test samples outside the range of the training data.")
    if any(D[k] is not None and len(D[k]['ends']) for k in ('tr', 'te')):
        note.append("Thin vertical lines separate the records.")
    if note:
        st.caption(' '.join(note))
    return True


#######################################################################################################################
# References
#######################################################################################################################
