#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         view3d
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
3D view of a design (src/py/design): bodies in the colour of their material, or the temperature on all visible surfaces.
    1) scene(geo | M, hide):    visible faces of every region and the edges of the bodies
    2) figure(sc, ...):         picture; T: temperature of every cell, sel: marked region
    3) viewer(fig, key):        the same picture that reports a click on a body to the page (taken over from the project SGA,
                                gui/viewer.py); plotly.js comes from the folder gui/static and is copied there on first use
A cell face is drawn if the neighbour is air or a hidden region, so no two faces lie on top of each other.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import look
from gui.core.style import TEMP
from src.py.design.designMesh import paint

# ==============================================================================
# External
# ==============================================================================
import json
import os
import shutil

import numpy as np
import plotly.graph_objects as go
import streamlit as st

#######################################################################################################################
# Settings
#######################################################################################################################
STATIC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'static')
COLOR = {'Cu': '#d9a06f', 'FR4': '#7fb09f', 'Si': '#c4443a', 'SiC (4H)': '#c4443a', 'GaN': '#c4443a', 'Ferrite (MnZn)': '#5b6770',
         'Mold compound (EMC)': '#46586b', 'Winding (round wire)': '#c98f5a', 'Winding (litz)': '#c98f5a', 'Steel': '#9aa5b1',
         'Al2O3 (96 %)': '#e9e3d5', 'AlN': '#dcd9cf', 'Si3N4': '#cfd3cf', 'Coil former (PBT)': '#eef2f6', 'Plastic (PC-ABS)': '#6b7683',
         'Closed air gap': '#dceafb', 'Potting (epoxy, filled)': '#8d9cab', 'Aramid paper (Nomex)': '#f3e7c9', 'Al die-cast (A380)': '#aebac6',
         'Thermal grease': '#dfe6ee', 'Gap pad': '#b9c8da', 'Gap filler (dispensed)': '#b9c8da', 'Insulating foil': '#e3d9a8'}
STEEL, MARK = '#9fb0c2', '#f0a500'
NAME = {'Copper tracks': '#7fb09f', 'Copper planes': '#7fb09f', 'Secondary': '#e0b88f', 'Solder balls': '#9aa5b1'}   # green lacquer of a board
COVER = {'board': ('Package',), 'sink': ('Package',), 'system': ('Housing', 'Filling', 'Gap filler', 'Package'), 'trafo': ('Potting',),
         'module': (), 'planar': ()}                                    # regions that hide the warm parts
CAMERA = dict(projection=dict(type='orthographic'), eye=dict(x=1.25, y=-1.55, z=1.15), center=dict(x=0, y=0, z=-0.08))

JS = """
export default function(component) {
    const { data, setTriggerValue, parentElement } = component;
    let el = parentElement.querySelector('.view3d');
    if (!el) {
        el = document.createElement('div');
        el.className = 'view3d';
        parentElement.appendChild(el);
    }
    el.style.height = data.h + 'px';
    el.style.width = '100%';
    window.__view3d = window.__view3d || {};
    const draw = () => {
        const cam = window.__view3d[data.key];
        if (cam) { data.fig.layout.scene.camera = cam; }
        window.Plotly.react(el, data.fig.data, data.fig.layout, {displayModeBar: false, responsive: true});
        if (el._ready) { return; }
        el._ready = true;
        el.on('plotly_relayout', () => {
            const s = el._fullLayout && el._fullLayout.scene;
            if (s && s.camera) { window.__view3d[data.key] = JSON.parse(JSON.stringify(s.camera)); }
        });
        el.on('plotly_click', (ev) => {
            const m = ev.points[0].data.meta;
            if (m) { setTriggerValue('click', {id: m, t: Date.now()}); }
        });
    };
    if (window.Plotly) { draw(); return; }
    if (!document.getElementById('view3d-plotly')) {
        const s = document.createElement('script');
        s.id = 'view3d-plotly';
        s.src = '/app/static/plotly.min.js';
        document.head.appendChild(s);
    }
    const wait = setInterval(() => { if (window.Plotly) { clearInterval(wait); draw(); } }, 50);
}
"""


#######################################################################################################################
# Scene
#######################################################################################################################
def _open(lab, names, kind, hide, inside):
    """Regions without the hidden ones; an open housing keeps its floor."""
    gone = [i for i, n in enumerate(names) if n in hide or (inside and n in COVER[kind])]
    out = np.where(np.isin(lab, gone), -1, lab)
    if inside and kind == 'system' and 'Housing' not in hide:
        k = int(np.nonzero(np.isin(lab, [i for i, n in enumerate(names) if n == 'Filling']).any(axis=(0, 1)))[0][0])
        out[:, :, :k] = lab[:, :, :k]
    return out


def _faces(E, lab):
    """Visible faces: corners (f x 4 node numbers), region, cell index and direction of every face."""
    n = [len(e) for e in E]
    ext = np.full([s + 2 for s in lab.shape], -1)
    ext[1:-1, 1:-1, 1:-1] = lab
    core = ext[1:-1, 1:-1, 1:-1]
    num = lambda i, j, k: (i * n[1] + j) * n[2] + k
    out = []
    for a in range(3):
        for s in (0, 1):
            nb = [slice(1, -1)] * 3
            nb[a] = slice(0, -2) if s == 0 else slice(2, None)
            I = list(np.nonzero((core >= 0) & (ext[tuple(nb)] < 0)))
            u, v = [b for b in range(3) if b != a]
            q = []
            for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                c = [x.copy() for x in I]
                c[a] = c[a] + s
                c[u], c[v] = c[u] + du, c[v] + dv
                q.append(num(*c))
            out.append((np.column_stack(q), core[tuple(I)], np.column_stack(I), np.full(len(I[0]), 2 * a + s)))
    return [np.concatenate([o[i] for o in out]) for i in range(4)]


def _edges(q, reg, way):
    """Edges between two faces that are not in one plane or not of one region."""
    e = np.sort(np.concatenate([q[:, [i, (i + 1) % 4]] for i in range(4)]), axis=1)
    tag = np.tile(reg * 6 + way, 4)
    o = np.lexsort((tag, e[:, 1], e[:, 0]))
    e, tag = e[o], tag[o]
    same = np.r_[False, (e[1:] == e[:-1]).all(axis=1) & (tag[1:] == tag[:-1])]
    return e[~(same | np.r_[same[1:], False])]


def scene(X, inside=False, hide=()):
    """Drawable bodies of a geometry (designLib) or of a mesh (designMesh); inside: without the covers of the warm parts."""
    if 'grid' in X:
        E, ids = [X['grid'][k] for k in ('xe', 'ye', 'ze')], X['grid']['id']
        lab = np.where(ids >= 0, X['reg'][np.maximum(ids, 0)], -1)
        names, parts, mats = X['names'], X['parts'], X['mats']
    else:
        E, lab, _, reg, _ = paint(X)
        ids, (names, parts, mats) = None, ([r[i] for r in reg] for i in range(3))
    q, reg, cell, way = _faces(E, _open(lab, names, X['kind'], hide, inside))
    use, inv = np.unique(q, return_inverse=True)
    n = [len(e) for e in E]
    xyz = np.column_stack([E[0][use // (n[1] * n[2])], E[1][use // n[2] % n[1]], E[2][use % n[2]]])
    q = inv.reshape(q.shape)
    return {'xyz': xyz, 'q': q, 'reg': reg, 'cell': None if ids is None else ids[tuple(cell.T)], 'edges': _edges(q, reg, way),
            'names': names, 'parts': parts, 'mats': mats, 'size': [float(e[-1] - e[0]) for e in E]}


#######################################################################################################################
# Picture
#######################################################################################################################
def _mesh(sc, m, **kw):
    q = sc['q'][m]
    use, inv = np.unique(q, return_inverse=True)
    q, v = inv.reshape(q.shape), sc['xyz'][use]
    t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    return go.Mesh3d(x=v[:, 0].round(4), y=v[:, 1].round(4), z=v[:, 2].round(4), i=t[:, 0], j=t[:, 1], k=t[:, 2], flatshading=True,
                     showscale=kw.pop('showscale', False), lighting=dict(ambient=0.86, diffuse=0.42, specular=0.04, roughness=0.9),
                     lightposition=dict(x=2000, y=-6000, z=9000), **kw)


def figure(sc, T=None, title='', height=380, sel=None, lines=False, labels=()):
    """Bodies in the colour of their material, or with T the temperature on all visible surfaces. labels: [(x, y, z, text)], with a fifth value: distance of the text in pixels, positive below."""
    fig, seen = go.Figure(), sorted(set(sc['reg'].tolist()))
    if T is None:
        for r in seen:
            name, mat = sc['names'][r], sc['mats'][r]
            fig.add_trace(_mesh(sc, sc['reg'] == r, color=MARK if name == sel else NAME.get(name) or COLOR.get(mat, STEEL), name=name, meta=name,
                                hovertemplate=f"<b>{name}</b><br>{mat}<extra></extra>"))
    else:
        v = np.tile(T[sc['cell']], 2)
        fig.add_trace(_mesh(sc, np.ones(len(sc['q']), bool), intensity=v.round(2), intensitymode='cell', colorscale=TEMP, cmin=float(T.min()),
                            cmax=float(max(T.max(), T.min() + 0.1)), showscale=True, name='temperature',
                            text=None, hovertemplate="%{intensity:.1f} °C<extra></extra>",
                            colorbar=dict(title='°C', thickness=12, len=0.7, x=1.0, outlinewidth=0)))
    e = sc['edges']
    if lines:
        e = np.unique(np.sort(np.concatenate([sc['q'][:, [i, (i + 1) % 4]] for i in range(4)]), axis=1), axis=0)
    P = np.full((len(e), 3, 3), np.nan)
    P[:, 0], P[:, 1] = sc['xyz'][e[:, 0]], sc['xyz'][e[:, 1]]
    P = P.reshape(-1, 3)
    fig.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode='lines', line=dict(color='#33414f', width=1.4), hoverinfo='skip', connectgaps=False))
    notes = [dict(x=p[0], y=p[1], z=p[2], text=f"<b>{p[3]}</b>", ax=0, ay=p[4] if len(p) > 4 else -38, arrowhead=0, arrowwidth=1.2, arrowcolor=look.INK, borderpad=3,
                  bgcolor='rgba(255,255,255,0.88)', font=dict(size=13, color=look.INK)) for p in labels]
    ax = dict(visible=False)
    if title:
        look.layout(fig, title, height)
    fig.update_layout(height=height, showlegend=False, margin=dict(l=0, r=0, t=50 if title else 0, b=0), uirevision='keep',
                      scene=dict(aspectmode='data', camera=CAMERA, xaxis=ax, yaxis=ax, zaxis=ax, dragmode='turntable', annotations=notes))
    return fig


#######################################################################################################################
# Picture with Clicks
#######################################################################################################################
@st.cache_resource
def _component():
    dst = os.path.join(STATIC, 'plotly.min.js')
    if not os.path.isfile(dst):
        import plotly
        os.makedirs(STATIC, exist_ok=True)
        shutil.copyfile(os.path.join(os.path.dirname(plotly.__file__), 'package_data', 'plotly.min.js'), dst)
    return st.components.v2.component('thermos_view3d', js=JS, isolate_styles=False)


def viewer(fig, key, height=460):
    """Shows the picture and returns the name of the body that was clicked in this run, else None."""
    if not st.get_option('server.enableStaticServing'):                 # without the served folder: picture only
        look.draw(fig, key)
        return None
    res = _component()(data={'fig': json.loads(fig.to_json()), 'h': int(height), 'key': key}, key=key, on_click_change=lambda: None,
                       height=int(height) + 6)
    c = getattr(res, 'click', None) if res is not None else None
    return c.get('id') if isinstance(c, dict) else None


#######################################################################################################################
# References
#######################################################################################################################
