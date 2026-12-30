#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         designer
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
Model designer: what the Simple and the Expert view share (engine: src/py/design).
    design()            design of the session; both views and all their inputs work on it
    solve(d, level)     mesh, steady state, small model and network of a design (stored for repeated calls)
    ideas(d, ...)       changes that lower the hottest temperature, each one calculated
    answer(d, s)        result as traffic light, key figures, picture, next steps and reasons
    make(...)           reference data: curves of all parts or complete temperature maps, with a ready configuration
    store, stored       designs as JSON files in data/design
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import adapter as A
from gui import look
from gui.core import config as conf
from gui.core import view3d
from src.py.design import designLib as dl
from src.py.design import designSim as ds
from src.py.design.designMesh import designMesh
from src.py.design.saveDesign import saveDesign
from src.py.tools import partLib as pl
from src.py.tools import partModel as pm

# ==============================================================================
# External
# ==============================================================================
import glob
import json
import os

import numpy as np
import plotly.graph_objects as go
import streamlit as st

#######################################################################################################################
# Settings
#######################################################################################################################
FOLDER = os.path.join(A.ROOT, 'data', 'design')
DATA = {'curves': "Curves of all parts", 'map': "Complete temperature map"}
USE = {'curves': ('RC', 'SF', 'SS', 'ML', 'DL'), 'map': ('KR', 'PS')}           # models that can learn from the data
ZERO = -273.15                                                          # °C: no temperature is lower
SAFE = 10.0                                                             # K: smaller distances to the limit are amber
NMAP = (160, 100)                                                       # time steps of the training and of the test map


#######################################################################################################################
# Design
#######################################################################################################################
def design():
    ss = st.session_state
    if not isinstance(ss.get('design'), dict) or ss['design'].get('kind') not in dl.KINDS:
        ss['design'] = dl.defaults('board')
    return ss['design']


def pick(kind):
    """New design of a kind; the last design of every kind is kept for this session."""
    ss, d = st.session_state, design()
    if kind != d['kind']:
        ss.setdefault('design_all', {})[d['kind']] = d
        replace(ss['design_all'].get(kind) or dl.defaults(kind))


def replace(d):
    """Sets the design; the fields get new keys, so that they show the new values."""
    st.session_state['design'] = {**dl.defaults(d['kind']), **d}
    st.session_state['design_n'] = st.session_state.get('design_n', 0) + 1


def wk(name):
    return f"dsg|{st.session_state.get('design_n', 0)}|{name}"


def text(d):
    """Fingerprint of a design."""
    return json.dumps(d, sort_keys=True)


@st.cache_resource(max_entries=24, show_spinner=False)
def _solve(key, level, small):
    d = json.loads(key)
    M = designMesh(dl.geometry(d), level)
    S = ds.steady(M)
    out = {'M': M, 'S': S, 'T': np.array([S['T'][i] for i in S['hot']])}
    if small:
        R = ds.reduce(M, S)
        out.update(R=R, net=ds.network(M, S, R, d['kind']))
    return out


def solve(d, level='normal', small=True):
    return _solve(text(d), level, small)


def called(x):
    """Name of a source inside a sentence: 'Q1', but 'the core'."""
    return {'Core': "the core", 'Primary': "the primary winding", 'Secondary': "the secondary winding"}.get(x, x)


def ideas(d, level='coarse', n=3):
    """Changes with their effect on the hottest part: [(what, change of the inputs, K lower, smallest distance to the limit)]."""
    lim = np.array([s['Tmax'] for s in dl.geometry(d)['src']])
    base, out = solve(d, level, False)['T'], []
    for what, ch in dl.levers(d):
        try:
            e = {**d, 'par': {**d['par'], **ch}}
            T = solve(e, level, False)['T']
        except ValueError:                                              # the change does not fit into the model
            continue
        k = int(np.argmin(lim - base))
        out.append((what, ch, float(base[k] - T[k]), float(np.min(lim - T)) if len(T) == len(lim) else np.nan))
    return sorted([o for o in out if o[2] > 0.3], key=lambda o: -o[2])[:n]


#######################################################################################################################
# Pictures
#######################################################################################################################
def picture(d, height=360, inside=None, sel=None, title='', geo=None, note=False):
    """The design in the colours of its materials; note: with the boundary condition of the main surface."""
    inside = d['kind'] == 'system' if inside is None else inside
    g, L = geo or dl.geometry(d), []
    if note:
        e = {a: (min(b[a][0] for b in g['boxes']), max(b[a][1] for b in g['boxes'])) for a in ('x', 'y', 'z')}
        up = g['main'][0] == 'top'
        L = [(sum(e['x']) / 2, sum(e['y']) / 2 if up else e['y'][0], e['z'][int(up)], f"{g['main'][1]}: {main(g)}", -34 if up else 64)]
    return view3d.figure(view3d.scene(g, inside), None, title, height, sel, labels=L)


def main(g):
    """Boundary condition of the main surface in words; g: geometry or mesh."""
    return dl.bcText(g['bc'][g['main'][0]])


def heat(s, title, height=430, inside=True, T=None, lines=False):
    """Temperature on all visible surfaces with the name of the hottest part."""
    M, S = s['M'], s['S']
    T = S['T'] if T is None else T
    i = int(S['hot'][int(np.argmax(T[S['hot']]))])
    p = [1e3 * M[k][i] for k in ('x', 'y', 'z')]
    name = M['src'][int(np.argmax(T[S['hot']]))]['name']
    top = float(M['grid']['ze'][-1]) if M['kind'] != 'system' else p[2]
    return view3d.figure(view3d.scene(M, inside), T, title, height, lines=lines,
                         labels=[(p[0], p[1], top + 0.02 * max(M['grid']['xe'][-1] - M['grid']['xe'][0], 1), f"{name}: {T[i]:.0f} °C")])


def _time(t):
    return look.fmt(t * 1e3, 'ms', 2) if t < 1 else look.fmt(t, 's', 2) if t < 120 else look.fmt(t / 60, 'min', 2) if t < 7200 else \
        look.fmt(t / 3600, 'h', 2)


def heating(s, height=330):
    """Heating of the hottest part after all losses are switched on."""
    net, P = s['net'], s['S']['P']
    t95 = ds.settle(net, P)
    t = np.linspace(0, 2 * t95, 240)
    k = int(np.argmax(s['T']))
    y = s['S']['T0'][s['S']['hot'][k]] + np.einsum('it,i->t', ds.zth(net, t)[k], P)
    f, u = (3600, 'h') if t[-1] > 7200 else (60, 'min') if t[-1] > 300 else (1, 's')
    fig = go.Figure(go.Scatter(x=t / f, y=y, mode='lines', line=dict(color=look.MAIN, width=3), hovertemplate="%{x:.3g} " + u +
                               ": %{y:.1f} °C<extra></extra>"))
    look.layout(fig, f"{net['out'][k][2:]} is almost steady after {_time(t95)}", height, f"time [{u}]", "temperature [°C]")
    fig.add_vline(x=t95 / f, line=dict(color=look.WORST, width=1, dash='dot'))
    return fig


def path(s):
    """Temperature differences straight down from the hottest cell to the coolant or to the last surface: [(region, K)]."""
    M, S = s['M'], s['S']
    i = int(S['hot'][int(np.argmax(s['T']))])
    I = np.argwhere(M['grid']['id'] == i)[0]
    col = M['grid']['id'][I[0], I[1], :I[2] + 1][::-1]
    col = col[:int(np.argmax(col < 0))] if (col < 0).any() else col     # an opening ends the way through the material
    T = S['T'][col]
    ze = np.diff(M['grid']['ze'])[I[2]::-1][:len(col)]
    half = ze / M['kz'][col]                                            # share of a layer in the drop between two centres
    out, names = {}, [M['names'][r] for r in M['reg'][col]]
    for a in range(len(col) - 1):
        w = half[a] / (half[a] + half[a + 1])
        out[names[a]] = out.get(names[a], 0) + w * (T[a] - T[a + 1])
        out[names[a + 1]] = out.get(names[a + 1], 0) + (1 - w) * (T[a] - T[a + 1])
    k, X = I[2] - len(col), M['grid']                                   # what lies below the last cell
    v = X['void'][I[0], I[1], k] if k >= 0 else -1
    b = M['bc'].get('bottom' if k < 0 else X['holes'][v] if v >= 0 else 'open', {'type': '0'})
    end = float(T[-1])
    if b['type'] == 'h':
        end = b['T']
        out['Surface to the coolant'] = T[-1] - end
    elif b['type'] != '0':                                              # half a cell remains to the surface
        end = b['T'] if b['type'] == 'T' else end - b['q'] * half[-1] / 2 * 1e-3
        out[names[-1]] = out.get(names[-1], 0) + T[-1] - end
    return sorted(((k, float(v)) for k, v in out.items() if v > 0.02 * (T[0] - end)), key=lambda x: -x[1]) or [(names[0], 0.0)]


#######################################################################################################################
# Answer
#######################################################################################################################
def rate(d, s):
    """Traffic light of the design: (level, index of the critical part, its limit, distance to the limit)."""
    lim = np.array([q['Tmax'] for q in s['M']['src']])
    k = int(np.argmin(lim - s['T']))
    gap = float(lim[k] - s['T'][k])
    return ('good' if gap >= SAFE else 'warn' if gap >= 0 else 'bad'), k, float(lim[k]), gap


def flux(s):
    """Sentence about a given heat flux: which part of the losses it takes, and what this means without losses."""
    M, S = s['M'], s['S']
    q, P = sum(v.sum() for v in M['qs'].values()), float(S['P'].sum())
    if not M['qs']:
        return ''
    if q < 0:
        return f" The heat flux adds {look.fmt(-q, 'W', 3)} to the losses."
    low = float(S['T0'].min())
    return f" The heat flux takes {look.fmt(q, 'W', 3)} of the {look.fmt(P, 'W', 3)}; " + (
        "the other surfaces must take the rest." if q <= P else "the missing heat comes in through the other surfaces.") + (
        f" Without losses the model would cool down to {low:.0f} °C." if low > ZERO else " This heat flux only fits these losses: without them the "
        "model would cool down without an end.")


def answer(d, s):
    """Result page of the Simple view."""
    M, S = s['M'], s['S']
    lv, k, lim, gap = rate(d, s)
    n, T, T0, P = called(M['src'][k]['name']), float(s['T'][k]), S['T0'][S['hot']], float(S['P'].sum())
    N = n[0].upper() + n[1:]
    head = {'good': "All parts stay cool enough", 'warn': f"{N} is just below its limit: {T:.0f} °C", 'bad': f"{N} gets too hot: {T:.0f} °C"}[lv]
    txt = f"{N} reaches {T:.0f} °C and has a limit of {lim:.0f} °C, so " + (f"**{gap:.0f} K are left**" if gap >= 0 else f"it is **{-gap:.0f} K too hot**") + \
        f". The model carries {look.fmt(P, 'W')} in total. {M['main'][1]}: {main(M)}." + flux(s)
    rise = np.maximum(s['T'] - T0, 1e-9)
    fac = max(float(np.min((np.array([q['Tmax'] for q in M['src']]) - T0) / rise)), 0.0)
    t95 = ds.settle(s['net'], S['P']) if P > 0 else 0.0
    kpi = [("Hottest part", f"{float(s['T'].max()):.0f} °C", f"{M['src'][int(np.argmax(s['T']))]['name']} in the steady state."),
           ("Time until steady", _time(t95), "Until the hottest part has reached 95 % of its heating."),
           ("Possible load", f"{100 * fac:.0f} %" if fac < 10 else "over 1,000 %",
            "All losses together could change to this share until the first part reaches its limit.")]
    I, steps = ideas(d), []
    for what, _, dT, left in I:
        steps.append(f"**{what}.** {N} gets {look.fmt(dT, 'K', 2)} colder" + (" and stays below its limit." if gap < 0 <= left else "."))
    if not steps:
        steps = ["**Lower the losses.** The other inputs have little influence here."]
    if lv == 'good':
        steps = ["**Make reference data** below and train a small model that calculates any load at once.", *steps[:2]]
    way, all_ = path(s), max(sum(v for v in S['q'].values() if v > 0), 1e-9)      # more than P if heat comes in through a surface
    out = sorted(((dl.FACES.get(a, a), v / all_) for a, v in S['q'].items() if v > 5e-3 * all_), key=lambda x: -x[1])
    own = [float(S['Rth'][int(np.argmax(s['T'])), i] * S['P'][i]) for i in range(len(S['P']))]
    j = int(np.argmax(s['T']))
    hot = called(M['src'][j]['name'])
    order = sorted(range(len(own)), key=lambda i: -own[i])[:6]

    def f_path(key):
        look.draw(look.bars([a for a, _ in way[:6]], [v for _, v in way[:6]], f"{way[0][0]} causes the largest temperature difference",
                            "temperature difference [K]", unit=' K'), f"{key}|p")
        st.caption(f"Straight down from the hottest point of {hot} to the coolant or to the last surface. Work on the longest bar first.")

    def f_out(key):
        look.draw(look.bars([a for a, _ in out], [100 * v for _, v in out], f"{100 * out[0][1]:.0f} % of the heat leaves here: {out[0][0].lower()}",
                            "share of the heat [%]"), f"{key}|o")

    def f_time(key):
        look.draw(heating(s), f"{key}|t")

    def f_who(key):
        look.draw(look.bars([M['src'][i]['name'] for i in order], [own[i] for i in order], f"Who heats {hot}?", f"heating of {hot} [K]", unit=' K',
                            strong=(order.index(j),) if j in order else (0,)), f"{key}|w")
        st.caption("Blue: its own loss. Light: heat that comes from the other parts.")
    oth = 1 - own[j] / max(sum(own), 1e-9)
    why = [("Where is the heat stopped?", f"Mostly here: {way[0][0].lower()} ({way[0][1]:.0f} K).", f_path),
           ("Where does the heat go?", f"{100 * out[0][1]:.0f} % through: {out[0][0].lower()}.", f_out),
           ("How fast does it warm up?", f"Almost steady after {_time(t95)}.", f_time)] if P > 0 else []
    if len(own) > 1 and P > 0:
        why.append(("Do the parts heat each other?", f"{100 * oth:.0f} % of the heating of {hot} comes from its neighbours.", f_who))
    return look.Answer(lv, head, txt, kpi, heat(s, f"{hot[0].upper() + hot[1:]} is the hottest part. {M['main'][1]}: {main(M)}"), steps, why,
                       rule=f"Green: at least {SAFE:.0f} K below the limit. Amber: less. Red: above the limit.",
                       tag={'good': "Cool enough", 'warn': "Close to the limit", 'bad': "Too hot"}[lv])


#######################################################################################################################
# Reference Data
#######################################################################################################################
def make(d, name, what='curves', load=1.0, mode=None, noise=0.0, ltr='random', lte='cycle', Nt=3000, level='coarse', Ts=None):
    """
    Writes training, validation and test data of a design with a configuration.
    Inputs:     1) what:    'curves' (losses and hottest temperature of every part) or 'map' (all cells)
                2) load:    largest losses as a share of the losses of the design
                3) mode:    model of the configuration
    Outputs:    1) files, configuration (dict), its name
    """
    from gui.core.runner import LOCK
    from gui.views.tools.library import gui_config
    name = pl.slug(name)[:40]
    name = name if name.startswith('part_') else 'part_' + name
    s = solve(d, 'normal' if what == 'curves' else level)
    net, P = s['net'], np.where(s['S']['P'] > 0, s['S']['P'], 0.0) * load
    if not P.sum() > 0:
        raise ValueError("The design has no losses. Give at least one part a loss.")
    if s['S']['T0'].min() < ZERO:
        raise ValueError("The heat flux only fits the losses of the design, but reference data have other losses at every time. Use a heat "
                         "transfer coefficient or a constant temperature.")
    if what == 'curves':
        Ts = float(Ts or pm.timeStep(net))
        t = np.arange(int(Nt)) * Ts
        T0 = s['S']['T0'][s['S']['hot']]
        sets = {q: pm.genData(net, pm.genLoad(lte if q == 'test' else ltr, net, P, t, seed=i), t, T0, noise, seed=i)
                for i, q in enumerate(pm.SETS, 1)}
        para, run = pm.trainPara(net, Ts), pm.runSetup(name, net, ref=pm.refs(net, T0))
        para[('Mdl', 'rc', 'neg')] = int(len(P) > 1)
        with LOCK:
            files = pm.writeData(name, net, sets, run, para)
        cfg = gui_config(run, para, mode or ('SS' if len(P) > 1 else 'RC'), 1)
        if mode == 'SF':
            cfg['Run']['selSF'] = 2
    else:
        Ts = float(Ts or pm._nice(6 * net['tauMax'] / NMAP[0]))
        folder, files = os.path.join(A.ROOT, 'data', 'parts', name), []
        for q, kind, n, seed in (('train', ltr, NMAP[0], 1), ('test', lte, NMAP[1], 3)):
            t = np.arange(n) * Ts
            f = os.path.join(folder, f"{name}_{q}.mat")
            saveDesign(s['M'], s['R'], t, pm.genLoad(kind, net, P, t, seed=seed), f)
            files.append(os.path.relpath(f, A.ROOT).replace(os.sep, '/'))
        mode = mode or 'KR'
        cfg = conf.read_config('tutorial_KR' if mode == 'KR' else 'start3D')
        f = f"parts/{name}/{name}_"
        cfg['Run'].update(name=name, mode=mode, format='mat', datDim=3, datSep=1, trFile=[f + 'train'], vlFile=[f + 'train'], teFile=f + 'test',
                          train=1, test=1, selPS=2, dep='')
        cfg['Dat']['gen']['dOut'] = 3
        cfg['Exp']['gen']['Ts'] = Ts
        if mode == 'PS':
            cfg['Mdl']['pod'].update(K=4, protocol=2)                   # best of several values for board, module and heat sink
            cfg['Mdl']['ss']['K'] = 4
    cfg['Run']['limT'] = float(min(q['Tmax'] for q in s['M']['src']))
    conf.save_config(cfg, name)
    return files + [f"{A.CONFIG_DIR}/{name}.json"], cfg, name


#######################################################################################################################
# Files
#######################################################################################################################
def store(d, name):
    os.makedirs(FOLDER, exist_ok=True)
    f = os.path.join(FOLDER, pl.slug(name)[:60] + '.json')
    with open(f, 'w', encoding='utf-8', newline='\n') as h:
        json.dump(d, h, indent=2, ensure_ascii=False)
    return os.path.relpath(f, A.ROOT).replace(os.sep, '/')


def stored():
    return sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(FOLDER, '*.json')))


def load(name):
    """Reads a stored design; a file with unknown inputs is refused."""
    with open(os.path.join(FOLDER, name + '.json'), encoding='utf-8') as h:
        d = json.load(h)
    d = dl.upgrade(d)
    if d.get('kind') not in dl.KINDS or set(d.get('par', {})) - set(dl.PARS[d['kind']]):
        raise ValueError("The file does not hold a design of this version.")
    d = {**dl.defaults(d['kind']), **d}
    dl.geometry(d)
    return d


#######################################################################################################################
# References
#######################################################################################################################
