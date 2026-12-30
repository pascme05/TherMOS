#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         library.py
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
Page Library: choose a part of data/library (switch, module, board, transformer, chip, cooling, material), look at its
values and their sources, use it (ready model without training, training data, calculators), compare parts and save an own
copy. Files and calculations: src/py/tools/partLib.py and partModel.py.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import copy
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gui import adapter as A
from gui.core import config as conf
from gui.core import files, forms
from gui.core.style import color, fmt, line, show, status_badge, table
from gui.core.terms import tip
from gui.views.registry import PAGES
from gui.views.tools import _common as cm
from src.py.board.boardLib import layerProps
from src.py.tools import partLib as pl
from src.py.tools import partModel as pm

K = cm.KEY + '|lib'
ICONS = {'switch': 'toggle_on', 'module': 'memory', 'pcb': 'developer_board', 'transformer': 'electrical_services',
         'chip': 'crop_square', 'cooling': 'ac_unit', 'material': 'texture'}
QUALITY = {'datasheet': ("Data sheet", 'good'), 'typical': ("Typical values", 'warning'),
           'estimate': ("With estimates", 'serious'), 'example': ("Example", 'serious')}
COLS = {'switch': ['V_rated', 'I_rated', 'Rth_jh'], 'module': ['h', 'T_max'], 'pcb': [],
        'transformer': ['P_nom', 'T_max', 'f'], 'chip': ['t', 'w', 'l', 'P', 'Tjmax'], 'cooling': ['h'],
        'material': ['k', 'rho', 'cp']}                                        # values in the list of parts
OPEN = {'switch': ('tools-losses', "Open in Power losses", lambda n: {f"{cm.KEY}|ls|dev": n}),
        'module': ('tools-thermal', "Open in Thermal stack", lambda n: {f"{cm.KEY}|th|pk": n}),
        'pcb': ('tools-board', "Open in Board designer", lambda n: {f"{cm.KEY}|board|tech": n})}
MODELS = ['SS', 'RC', 'SF', 'ML', 'DL', 'PI']


#######################################################################################################################
# Values
#######################################################################################################################
def _short(v):
    """Value as short text for the table."""
    if isinstance(v, bool) or v is None:
        return "–"
    if isinstance(v, (int, float)):
        return f"{v:.0f}" if 1e4 <= abs(v) < 1e7 else f"{v:.4g}"
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        if v and isinstance(v[0], dict):
            return f"{len(v)} layers"
        return ' / '.join(_short(x) for x in v)
    if 'I' in v:
        return f"{len(v['I'])} currents, {len(v['T'])} temperatures"
    if 'tau' in v:
        return f"{len(v['R'])} RC pairs, {_short(sum(v['R']))} K/W in total"
    if 'inner' in v:
        return f"{len(v['inner'])} + {len(v['outer'])} layers"
    return ', '.join(f"{k} {_short(x)}" for k, x in v.items()) or "–"


def _frame(v):
    """Table of a value that is not a single number (None for a single number or text)."""
    if isinstance(v, list):
        return pd.DataFrame(v) if v and isinstance(v[0], dict) else pd.DataFrame({'value': v})
    if isinstance(v, dict) and 'I' in v:
        y = next(k for k in ('V', 'E') if k in v)
        return pd.DataFrame(v[y], columns=[f"{T:g} °C" for T in v['T']]).assign(**{'I [A]': v['I']}).set_index('I [A]').reset_index()
    if isinstance(v, dict) and 'tau' in v:
        return pd.DataFrame({'R [K/W]': v['R'], 'τ [s]': v['tau']})
    if isinstance(v, dict) and 'inner' not in v and v:
        return pd.DataFrame({'name': list(v), 'value': list(v.values())})
    return None


def _plain(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else x.item() if hasattr(x, 'item') else x


def _unframe(df, v):
    """Edited table back to the form of the value v."""
    if isinstance(v, list):
        if v and isinstance(v[0], dict):
            return [{k: _plain(x) for k, x in r.items() if _plain(x) is not None or k in v[0]} for r in df.to_dict('records')]
        return [_plain(x) for x in df['value']]
    if 'I' in v:
        d = df.dropna().sort_values('I [A]')
        y = next(k for k in ('V', 'E') if k in v)
        return {'I': [float(x) for x in d['I [A]']], 'T': v['T'], y: d.drop(columns='I [A]').astype(float).values.tolist()}
    if 'tau' in v:
        d = df.dropna()
        return {'R': [float(x) for x in d['R [K/W]']], 'tau': [float(x) for x in d['τ [s]']]}
    return {str(r['name']): _plain(r['value']) for _, r in df.iterrows() if _plain(r['value']) is not None}


#######################################################################################################################
# Charts
#######################################################################################################################
def _zth(name, part, cool=None):
    """Heating curve Zth(t) of the hottest output for 1 W in total."""
    n = pm.partNet(part, cool=cool)
    j = int(np.argmax(n['Rtot'] @ np.array(n['share'])))
    t = np.logspace(np.log10(max(n['tauMax'] * 1e-5, 1e-5)), np.log10(8 * n['tauMax']), 160)
    z = sum(s * np.sum(np.asarray(R) * (1 - np.exp(-t[:, None] / np.asarray(tau))), axis=1)
            for s, R, tau in zip(n['share'], n['R'][j], n['tau'][j]) if len(R))
    return t, z, n


def _von(v, I):
    """Voltage of the transistor (or diode) when it conducts, at the highest temperature of the data."""
    if 'curve_on' in v:
        c = v['curve_on']
        return np.interp(I, c['I'], [r[-1] for r in c['V']], right=np.nan), c['T'][-1]
    if v['type'] == 'IGBT':
        return v['V0'] + v['r'] * I, v['T_ref']
    if v['type'] == 'Diode':
        return v['VF0'] + v['rF'] * I, v['T_ref']
    return v['R25'] * ((125 + 273.15) / 298.15) ** v['kR'] * I, 125.0


def _bars(names, val, title, x, log=False, info=None, key=None):
    o = np.argsort(val)
    fig = go.Figure(go.Bar(x=np.array(val)[o], y=[names[i] for i in o], orientation='h', marker_color=color(0),
                           text=[fmt(val[i]) for i in o], textposition='auto', hovertemplate='%{y}: %{x:.3g}<extra></extra>'))
    fig.update_layout(title=title, xaxis_title=x)
    if log:
        fig.update_xaxes(type='log')
    show(fig, max(220, 60 + 34 * len(names)), key=key, info=info)


def _board(v):
    """(thickness mm, resistance through the board K mm²/W, conductivity along the board W/(m K))"""
    L = [{'mat': l.get('mat', l.get('material')), 't': l.get('t', l.get('t [mm]')), 'cov': l.get('cov'),
          'kxy': l.get('kxy', l.get('k [W/mK]')), 'kz': l.get('kz', l.get('k [W/mK]'))} for l in v.get('layers', v.get('stack', []))]
    p, t = [layerProps(l) for l in L], np.array([l['t'] for l in L])
    return float(t.sum()), float(sum(1e3 * a / q[1] for a, q in zip(t, p))), \
        float(sum(a * q[0] for a, q in zip(t, p)) / t.sum())


def charts(kind, names, key):
    """Charts of one part or of several parts of one kind."""
    P = pl.load(kind)
    V = {n: pl.flat(P[n]) for n in names}
    if kind == 'switch':
        c1, c2 = st.columns(2, gap='medium')
        with c1:
            fig = go.Figure()
            Imax = max(v['I_rated'] for v in V.values())
            for i, (n, v) in enumerate(V.items()):
                I = np.linspace(0, Imax if len(V) == 1 else v['I_rated'], 80)
                U, T = _von(v, I)
                fig.add_trace(line(I, U, f"{n} ({T:g} °C)", i))
            fig.update_layout(title="Voltage when the switch conducts", xaxis_title='current I [A]', yaxis_title='voltage V [V]')
            show(fig, 340, key=f"{key}|von", legend_below=len(V) > 1,
                 info="Lower is better: the loss is voltage times current. Each curve is for the hot chip.")
        N = {n: P[n] for n in names if pm.hasNet(P[n])}
        with c2:
            if not N:
                st.info("The generic switches have one thermal resistance and no heating curve. Choose a part with a data "
                        "sheet to see the curve.", icon=':material/info:')
            else:
                _zth_chart(N, key, names)
    elif kind in ('module', 'transformer'):
        _zth_chart({n: P[n] for n in names}, key)
    elif kind == 'pcb':
        b = {n: _board(v) for n, v in V.items()}
        c1, c2 = st.columns(2, gap='medium')
        with c1:
            _bars(names, [x[1] for x in b.values()], "Resistance through the board", 'R [K mm²/W]', key=f"{key}|bz",
                  info="Resistance of 1 mm² from top to bottom, without vias. Smaller: the heat passes more easily.")
        with c2:
            _bars(names, [x[2] for x in b.values()], "Conductivity along the board", 'k [W/(m K)]', key=f"{key}|bx",
                  info="Mean value of all layers. Larger: the heat spreads over a larger area.")
    elif kind == 'chip':
        _bars(names, [v['P'] / v['w'] / v['l'] for v in V.values()], "Typical loss for each area of the chip", 'P/A [W/mm²]',
              key=f"{key}|chip", info="A larger value makes the cooling more difficult.")
    elif kind == 'cooling':
        H = {n: v['h'] for n, v in V.items() if v.get('h')}
        if H:
            _bars(list(H), list(H.values()), "Heat transfer coefficient", 'h [W/(m² K)]', True, key=f"{key}|cool",
                  info="Larger: colder part. The axis is logarithmic, one step of the grid is a factor of 10.")
        elif len(names) == 1 and V[names[0]].get('layers'):
            table(pd.DataFrame(V[names[0]]['layers']), hide_index=True)
        else:
            st.caption("No heat leaves this side, or there are no layers below the board.")
    else:
        _bars(names, [v['k'] for v in V.values()], "Thermal conductivity", 'k [W/(m K)]', True, key=f"{key}|mat",
              info="Larger: the heat passes more easily. The axis is logarithmic, one step of the grid is a factor of 10.")


def _zth_chart(P, key, names=None):
    fig, names = go.Figure(), names or list(P)
    for n, p in P.items():
        t, z, _ = _zth(n, p)
        fig.add_trace(line(t, z, n, names.index(n)))
    fig.update_layout(title="Heating curve", xaxis_title='time t [s]', yaxis_title='heating Zth [K/W]')
    fig.update_xaxes(type='log')
    fig.update_yaxes(type='log' if len(P) > 1 else 'linear')
    show(fig, 340, key=f"{key}|zth", legend_below=len(names) > 1,
         info="Heating of the hottest place for 1 W, from the start of the loss. The end of the curve is the resistance in "
              "steady operation.")


#######################################################################################################################
# Steps
#######################################################################################################################
def _picked(names):
    """Selection in the list of parts (callback)."""
    r = st.session_state[f"{K}|list"].selection.rows
    if r and r[0] < len(names):
        st.session_state[f"{K}|part"] = names[r[0]]


def choose():
    cm.section(1, "Choose a part", "Click a line of the list, or choose the name.", divider=False)
    kind = st.segmented_control("Kind of part", list(pl.KINDS), default='switch', key=f"{K}|kind", required=True,
                                format_func=lambda k: f":material/{ICONS[k]}: {pl.KINDS[k]}", help=tip("Kind of part"))
    P = pl.load(kind)
    c = st.columns([1.4, 1.4, 2.2], vertical_alignment='bottom')
    grp = c[0].selectbox("Group", ['All'] + sorted({p['group'] for p in P.values()}), key=f"{K}|grp|{kind}", help=tip("Group"))
    txt = c[1].text_input("Search", key=f"{K}|find", placeholder="name, maker or text", help=tip("Search"))
    names = [n for n, p in P.items() if grp in ('All', p['group'])
             and txt.lower() in ' '.join([n, p['text'], p['source'].get('Maker', '')]).lower()]
    if not names:
        st.info("No part fits. Clear the search or choose another group.", icon=':material/search_off:')
        return None
    if st.session_state.get(f"{K}|part") not in names:
        st.session_state[f"{K}|part"] = next((n for n in names if pm.hasNet(P[n])), names[0])
    name = c[2].selectbox("Part", names, key=f"{K}|part", help=tip("Part"))
    rows = [{'part': n, 'group': P[n]['group'], **{f"{k} [{pl.VALUES[kind][k][0]}]": P[n]['values'].get(k, {}).get('value')
                                                   for k in COLS[kind]},
             **(dict(zip(('thickness [mm]', 'R through [K mm²/W]'), _board(pl.flat(P[n]))[:2])) if kind == 'pcb' else {}),
             'data': QUALITY[P[n]['quality']][0] + (", own part" if P[n]['own'] else ''), 'description': P[n]['text']}
            for n in names]
    table(pd.DataFrame(rows), hide_index=True, height=min(38 + 35 * len(rows), 290), key=f"{K}|list", selection_mode='single-row',
          on_select=lambda: _picked(names),
          column_config={'description': st.column_config.TextColumn(width='large'), 'part': st.column_config.TextColumn(width=290)})
    cm.foot(f"{len(names)} of {len(P)} parts. *Data* says where the values come from: data sheet, typical values, or values "
            "with estimates.")
    return P[name]


def part_view(p):
    kind = p['kind']
    cm.section(2, p['name'], p['text'])
    c1, c2 = st.columns([1.5, 1], gap='medium')
    with c2:
        w, lv = QUALITY[p['quality']]
        status_badge(w, lv)
        st.caption(pl.QUALITY[p['quality']])
        for k, v in p['source'].items():
            if v and v != '-':
                st.markdown(f"**{k}:** " + (f"[{re.split('/', v)[2]}]({v})" if str(v).startswith('http') else str(v)))
        st.caption(f"File: `{p['file']}`")
    with c1:
        rows = [{'value of': k, 'value': _short(v['value']), 'unit': v['unit'], 'meaning': v['meaning'], 'source': v['source']}
                for k, v in p['values'].items()]
        table(pd.DataFrame(rows), hide_index=True, height=min(38 + 35 * len(rows), 390),
              column_config={'meaning': st.column_config.TextColumn(width='large')})
    tabs = {k: _frame(v['value']) for k, v in p['values'].items()}
    tabs = {k: d for k, d in tabs.items() if d is not None and len(d)}
    charts(kind, [p['name']], f"{K}|one")
    if tabs:
        with st.expander("Tables: layers, networks and curves", icon=':material/table_chart:'):
            for t, (k, d) in zip(st.tabs(list(tabs)), tabs.items()):
                with t:
                    st.caption(p['values'][k]['meaning'])
                    table(d, hide_index=True)


def _name(p):
    return 'part_' + pl.slug(p['name'])[:40]


def _start(m, view, runs=None):
    """Opens a mode page in the given view."""
    st.session_state[f"goto|{m}"] = view
    st.session_state[f"view|{m}"] = view
    if m in PAGES:
        st.switch_page(PAGES[m])


def _gui_config(run, para, mode, train):
    """Configuration of the GUI for a data set."""
    cfg = conf.default_config()
    cfg['Run'].update({k: v for k, v in run.items() if not k.startswith('sel') and k != 'config'})
    cfg['Run'].update(mode=mode, train=train)
    for (s, c, v), x in para.items():
        cfg[s][c][v] = x
    cfg['Run'].update(selDL=2, selPI=2)                                        # LSTM: it needs a memory for slow heating
    if mode == 'DL':                                                           # the network predicts values around 0
        cfg['Par']['gen']['normY'] = 4
    if mode == 'ML':                                                           # memory for models without a state
        cfg['Run'].update(featRoll=1, EWMA=[10, 40], EWMS=[10, 40])
    return cfg


def use(p):
    cm.section(3, "Use the part", "Get a ready model, or make data to train your own model.")
    if p['kind'] in OPEN and ('Eon' in p['values'] if p['kind'] == 'switch' else 'layers' in p['values'] if p['kind'] == 'pcb'
                              else True):
        url, txt, state = OPEN[p['kind']]
        if url in PAGES and st.button(txt, icon=':material/open_in_new:', key=f"{K}|open",
                                      help="Opens the calculator with this part."):
            st.session_state.update(state(p['name']))
            st.switch_page(PAGES[url])
    if not pm.hasNet(p):
        st.info({'switch': "This generic switch has only one thermal resistance. It has no heating curve, so there is no ready "
                           "model. Choose a part with a data sheet.",
                 'pcb': "The Board designer calculates the board with your chips and makes the training data."}.get(
                     p['kind'], "Use this entry in the calculators and in the Board designer. It is no complete part, so there is "
                                "no ready model."), icon=':material/info:')
        return
    v, k = pl.flat(p), f"{K}|{p['name']}"

    # ------------------------------------------
    # Operation
    # ------------------------------------------
    c = st.columns(4, vertical_alignment='bottom')
    cool, Rca = None, None
    if p['kind'] == 'transformer':
        cool = c[0].selectbox("Cooling of the part", list(v['R_hs']), key=f"{k}|cool", help=tip("Cooling of the part"))
    elif v.get('Z_to') == 'case':
        Rca = c[0].number_input("Case to coolant [K/W]", 0.0, 100.0, float(v['R_ca']), key=f"{k}|Rca", format='%g',
                                help=tip("Case to coolant [K/W]"))
    else:
        c[0].text_input("Cooling of the part", "as in the part", disabled=True, key=f"{k}|cool0", help=tip("Cooling of the part"))
    Tref = c[1].number_input("Coolant temperature [°C]", -40.0, p['values'].get('T_max', {}).get('value', 150.0) - 5.0, 25.0,
                             key=f"{k}|Tref", format='%g', help=tip("Coolant temperature [°C]"))
    level = c[2].slider("Largest load [%]", 10, 100, 60, 5, key=f"{k}|level", help=tip("Largest load [%]"))
    net = pm.partNet(p, cool=cool, R_ca=Rca)
    Ts0 = pm.timeStep(net)
    Ts = c[3].number_input("Time step [s]", Ts0 / 1000, Ts0 * 100, Ts0, key=f"{k}|Ts|{cool}|{Rca}", format='%g',
                           help=tip("Time step [s]"))
    c = st.columns(4, vertical_alignment='bottom')
    names = list(pm.LOADS)
    ltr = c[0].selectbox("Load for the training", names, index=names.index('random'), format_func=pm.LOADS.get, key=f"{k}|ltr",
                         help=tip("Load for the training"))
    lte = c[1].selectbox("Load for the test", names, index=names.index('cycle'), format_func=pm.LOADS.get, key=f"{k}|lte",
                         help=tip("Load for the test"))
    Nt = int(c[2].number_input("Samples in each file", 200, 200000, 3000, 500, key=f"{k}|Nt", help=tip("Samples in each file")))
    noise = c[3].number_input("Noise of the sensor [K]", 0.0, 20.0, 0.0, 0.1, key=f"{k}|noise", format='%g',
                              help=tip("Noise of the sensor [K]"))
    P = pm.nomLoss(net, Tref, level / 100)
    t = np.arange(Nt) * Ts
    X = pm.genLoad(lte, net, P, t, seed=3)
    d = pm.genData(net, X, t, Tref, noise, seed=3)
    _preview(net, d, k)
    hot = max(net['out'], key=lambda n: d[n].max())
    st.caption(f"{net['text']} With {' and '.join(f'{x:.3g} W' for x in P)} at most, `{hot}` reaches {d[hot].max():.0f} °C. The "
               f"limit is {net['Tmax']:g} °C.")
    if Ts > net['tauMax'] / 5:
        st.warning(f"The time step is large for a time constant of {net['tauMax']:.3g} s. Fast heating is lost.",
                   icon=':material/warning:')

    # ------------------------------------------
    # Actions
    # ------------------------------------------
    c = st.columns([1.6, 1.3, 1.3], vertical_alignment='bottom')
    name = pl.slug(c[0].text_input("Name of the data set", _name(p), key=f"{k}|name", help=tip("Name of the data set")))
    name = name if name.startswith('part_') else 'part_' + name
    quick = c[1].button("Quick model", type='primary', icon=':material/bolt:', width='stretch', key=f"{K}|quick",
                        help="Opens a ready model of this part. It needs no training.")
    make = c[2].button("Make data", icon=':material/dataset:', width='stretch', key=f"{K}|make",
                       help="Writes files for training, validation and test, and a setup in the style of start.py.")
    if quick or make:
        sets = {s: d if s == 'test' else pm.genData(net, pm.genLoad(ltr, net, P, t, seed=i), t, Tref, noise, seed=i)
                for i, s in enumerate(pm.SETS, 1)}
        para = pm.trainPara(net, Ts)
        run = pm.runSetup(name, net)
        from gui.core.runner import LOCK
        with LOCK:                                                             # a second window may write the same files
            out = pm.writeData(name, net, sets, run, para)
            st.session_state[f"{K}|made"] = {'part': p['name'], 'name': name, 'files': out, 'run': run, 'para': para}
            conf.save_config(_gui_config(run, para, 'SS', 1), name)
            if quick:
                _quick(name, net, Ts, run, para)
    made = st.session_state.get(f"{K}|made")
    if made and made['part'] == p['name']:
        st.success("Written: " + ', '.join(f"`{f}`" for f in made['files']), icon=':material/check_circle:')
        c = st.columns([1.6, 1.3, 1.3], vertical_alignment='bottom')
        m = c[0].selectbox("Model to train", MODELS, format_func=lambda x: A.MODES[x]['title'], key=f"{K}|mode",
                           help=tip("Model to train"))
        if c[1].button("Open the model", icon=':material/arrow_forward:', width='stretch', key=f"{K}|go",
                       help="Loads the settings of this data set and opens the page of the model."):
            forms.set_config(_gui_config(made['run'], made['para'], m, 1), made['name'])
            _start(m, 'Parameters')


def _quick(name, net, Ts, run, para):
    """Writes the ready model, runs it on the test load and opens the results."""
    from gui.core.runner import run_mode
    pm.writeModels(name, pm.quickModel(net, Ts))
    m = 'SF' if net['nodal'] is not None else 'RC'
    cfg = _gui_config(run, para, m, 0)
    cfg['Run']['plotMdl'] = 1
    with st.spinner("The ready model calculates the test load …"):
        r = run_mode(cfg, m, forms.schema())
    if r['error']:
        st.error(r['error'])
        return
    forms.set_config(cfg, name)
    st.session_state.setdefault('runs', {})[m] = r
    files.save_run(r)
    _start(m, 'Results')


def _preview(net, d, k):
    c1, c2 = st.columns(2, gap='medium')
    s, T = max(1, len(d['time']) // 3000), d['time'][-1]
    f, u = (3600, 'h') if T > 7200 else (60, 'min') if T > 300 else (1, 's') if T > 1 else (1e-3, 'ms')
    for c, cols, title, y, key in ((c1, net['inp'], "Losses of the test file", 'loss P [W]', 'P'),
                                   (c2, net['out'], "Temperatures of the test file", 'temperature T [°C]', 'T')):
        fig = go.Figure([line(d['time'][::s] / f, d[n][::s], n, i) for i, n in enumerate(cols)])
        fig.update_layout(title=title, showlegend=True, xaxis_title=f'time t [{u}]', yaxis_title=y)
        with c:
            show(fig, 280, key=f"{k}|pre{key}", info="The training file has another load, so the test shows what the model has "
                                                     "learned." if key == 'P' else "Calculated with the network of the part.")


def compare(p):
    kind = p['kind']
    cm.section(4, "Compare", f"Up to six entries of the kind {pl.KINDS[kind].lower()} side by side.")
    P = pl.load(kind)
    same = [n for n in P if P[n]['group'] == p['group'] and n != p['name']]
    key = f"{K}|cmp|{kind}"
    if key not in st.session_state:
        st.session_state[key] = [p['name']] + same[:2]
    st.session_state[key] = [n for n in st.session_state[key] if n in P]
    names = st.multiselect("Parts to compare", list(P), max_selections=6, key=key, help=tip("Parts to compare"))
    if len(names) < 2:
        st.caption("Choose two parts or more.")
        return
    charts(kind, names, f"{K}|cmpc")
    V = {n: P[n]['values'] for n in names}
    keys = [k for k in pl.VALUES[kind] if any(k in v and not isinstance(v[k]['value'], (dict, list)) for v in V.values())]
    table(pd.DataFrame([{'value of': k, 'unit': pl.VALUES[kind][k][0], **{n: _short(V[n][k]['value']) if k in V[n] else "–"
                                                                          for n in names},
                         'meaning': pl.VALUES[kind][k][1]} for k in keys]), hide_index=True,
          height=min(38 + 35 * len(keys), 390), column_config={'meaning': st.column_config.TextColumn(width='large')})
    _finding(kind, names, P)


def _finding(kind, names, P):
    V = {n: pl.flat(P[n]) for n in names}
    if kind in ('module', 'transformer') or (kind == 'switch' and sum(pm.hasNet(P[n]) for n in names) > 1):
        R = {n: _zth(n, P[n])[1][-1] for n in names if pm.hasNet(P[n])}
        a, b = min(R, key=R.get), max(R, key=R.get)
        txt = f"**{a}** carries the heat away best: {R[a]:.3g} K/W. **{b}** heats up {R[b] / R[a]:.2g} times as much for the same loss."
        if kind == 'switch' and len({V[n]['Z_to'] for n in R}) > 1:
            txt += " Do not compare them directly: some values end at the ambient, others at a cooled case."
    elif kind == 'switch':
        U = {n: float(_von(v, np.array([v['I_rated'] / 2]))[0][0]) for n, v in V.items()}
        a = min(U, key=U.get)
        txt = f"**{a}** has the lowest voltage at half of its rated current: {U[a]:.2g} V."
    elif kind == 'pcb':
        R = {n: _board(v)[1] for n, v in V.items()}
        a, b = min(R, key=R.get), max(R, key=R.get)
        txt = f"Heat passes **{a}** best: {R[a]:.3g} K mm²/W. **{b}** has {R[b] / R[a]:.2g} times this resistance."
    else:
        q = {'material': 'k', 'cooling': 'h', 'chip': 'P'}[kind]
        X = {n: v[q] for n, v in V.items() if v.get(q)}
        if len(X) < 2:
            return
        a, b = max(X, key=X.get), min(X, key=X.get)
        txt = f"**{a}** has the largest value of {q}, {X[a]:.3g} {pl.VALUES[kind][q][0]}. This is {X[a] / X[b]:.2g} times " \
              f"the value of **{b}**."
    cm.findings([txt])


def own(p):
    cm.section(5, "Copy and edit", "Make your own part from this one. Your part appears in all calculators.")
    k = f"{K}|own|{p['name']}"
    c = st.columns([1.4, 2.6], vertical_alignment='bottom')
    name = c[0].text_input("Name of the part", p['name'] + ('' if p['own'] else " (own)"), key=f"{k}|name", help=tip("Name of the part"))
    text = c[1].text_input("Description", p['text'], key=f"{k}|text", help=tip("Description"))
    q = copy.deepcopy(p)
    V = q['values']
    num = [x for x, v in V.items() if isinstance(v['value'], (int, float))]
    if num:
        df = st.data_editor(pd.DataFrame([{'value of': x, 'value': float(V[x]['value']), 'unit': V[x]['unit'],
                                           'meaning': V[x]['meaning'], 'source': V[x]['source']} for x in num]),
                            key=f"{k}|num", hide_index=True, disabled=['value of', 'unit', 'meaning'], width='stretch',
                            height=min(38 + 35 * len(num), 320),
                            column_config={'value': st.column_config.NumberColumn(format='%g', required=True),
                                           'meaning': st.column_config.TextColumn(width='large'),
                                           'source': st.column_config.TextColumn(help="Where the value comes from.")})
        for x, r in zip(num, df.to_dict('records')):
            if pd.notna(r['value']) and float(r['value']) != float(V[x]['value']):
                V[x]['source'] = r['source'] if r['source'] != V[x]['source'] else 'own value'
                V[x]['value'] = float(r['value'])
            elif r['source']:
                V[x]['source'] = str(r['source'])
    tabs = [x for x, v in V.items() if _frame(v['value']) is not None]
    if tabs:
        with st.expander("Edit the tables: layers, networks and curves", icon=':material/table_chart:'):
            for t, x in zip(st.tabs(tabs), tabs):
                with t:
                    st.caption(V[x]['meaning'])
                    d0 = _frame(V[x]['value'])
                    d = st.data_editor(d0, key=f"{k}|tab|{x}", hide_index=True, num_rows='dynamic', width='stretch')
                    if not d.equals(d0):
                        try:
                            V[x].update(value=_unframe(d, V[x]['value']), source='own value')
                        except (ValueError, KeyError, TypeError):
                            st.warning("The table is not complete. Fill all cells.", icon=':material/warning:')
    name = name.strip()
    q.update(name=name, text=text.strip(), order=1000)
    q['source'] = dict(q['source'], From=p['source'].get('From', '') if p['own'] else f"Copy of '{p['name']}'")
    c = st.columns([1.2, 1.2, 2.6], vertical_alignment='bottom')
    clash = name in pl.load(p['kind']) and not pl.load(p['kind'])[name]['own']
    if clash:
        st.caption(":material/info: The library has a part with this name. Choose another name.")
    if c[0].button("Save own part", type='primary', icon=':material/save:', key=f"{K}|save", disabled=not name or clash,
                   width='stretch', help="Writes the part to data/library/own."):
        try:
            _check(q)
            f = pl.save(q)
        except Exception as e:                                                 # wrong values must not reach the library
            st.error(f"The part was not saved: {e}")
        else:
            st.session_state[f"{K}|pick"] = name
            st.toast(f"Saved: {f[len(pl.ROOT) + 1:]}", icon=':material/check:')
            st.rerun()
    if p['own'] and c[1].button("Delete own part", icon=':material/delete:', key=f"{K}|del", width='stretch',
                                help="Deletes the file of this own part."):
        pl.remove(p)
        st.rerun()


def _check(q):
    """The calculators must be able to use the part."""
    bad = pl.problems(q)
    if bad:
        raise ValueError('; '.join(bad))
    v = pl.flat(q)
    if pm.hasNet(q):
        pm.partNet(q)
    if q['kind'] == 'pcb':
        _board(v)
    if q['kind'] == 'switch':
        _von(v, np.array([1.0]))
    for k in ('k', 'rho', 'cp', 'V_rated', 'I_rated', 'w', 'l', 't'):
        if k in v and not v[k] > 0:
            raise ValueError(f"'{k}' must be larger than 0")


#######################################################################################################################
# Page
#######################################################################################################################
def page():
    cm.page_head("Library", "Ready parts with their data: choose one, use it in a model, or make your own copy.")
    if f"{K}|pick" in st.session_state:                                        # part that was just saved
        st.session_state[f"{K}|part"] = st.session_state.pop(f"{K}|pick")
    p = choose()
    if p is None:
        return
    part_view(p)
    use(p)
    compare(p)
    own(p)
