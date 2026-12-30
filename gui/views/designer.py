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
Model designer (Project): 3D models of circuits, components and small devices for a first temperature and as reference for the
operating modes. The page follows the tree of a simulation tool, as in the project SGA:
    Geometry → Materials → Cooling → Losses → Mesh → Results → Reference data
The picture beside the inputs shows the model; a click on a body selects it. The kind 'Bare chips on a layered board' opens the
Board designer (gui/views/tools/board.py) with its own reduced models. Engine: src/py/design, logic: gui/core/designer.py.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import adapter as A
from gui import look
from gui.core import designer as D
from gui.core import forms, present, view3d
from gui.core.style import line, show, table
from gui.core.terms import tip
from gui.views.registry import PAGES
from gui.views.tools import _common as cm
from src.py.design import designLib as dl
from src.py.design import designSim as ds
from src.py.tools import partLib as pl
from src.py.tools import partModel as pm

# ==============================================================================
# External
# ==============================================================================
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

K = 'dsgx'
LAYERED = 'layers'
KINDS = {**{k: v['title'] for k, v in dl.KINDS.items()}, LAYERED: "Bare chips on a layered board"}
STEPS = {'Geometry': ":material/straighten: Geometry", 'Materials': ":material/texture: Materials", 'Boundary': ":material/ac_unit: Boundary conditions",
         'Losses': ":material/bolt: Losses", 'Mesh': ":material/grid_4x4: Mesh", 'Results': ":material/insights: Results",
         'Data': ":material/dataset: Reference data"}
LEVELS = {'coarse': "Coarse", 'normal': "Normal", 'fine': "Fine"}


#######################################################################################################################
# Shared by both Views
#######################################################################################################################
def _changed(k):
    """A new value of a group replaces the single values that were set for this group."""
    d = D.design()
    g = dl.PARS[d['kind']][k]['group']
    if k == 'circuit':
        d.update(parts=None, P={}, lim={})
    elif g == 'loss':
        d['P'] = {}
        d['parts'] = None if d['kind'] != 'board' else [{**p, 'P': q['P']} for p, q in zip(d['parts'], dl.circuitParts(d['par']))] \
            if d['parts'] and len(d['parts']) == len(dl.circuitParts(d['par'])) else d['parts']
    elif g == 'cool':
        d['bc'] = {}


def field(d, k):
    """One input of the design."""
    p, key = dl.PARS[d['kind']][k], D.wk(f"{d['kind']}|{k}")
    v = d['par'].get(k, p['val'])
    if p['opts']:
        new = st.selectbox(p['label'], p['opts'], index=p['opts'].index(v) if v in p['opts'] else 0, key=key, help=p['help'])
    elif isinstance(p['val'], int):
        new = int(st.number_input(p['label'], p['lo'], p['hi'], int(v), p['step'], key=key, help=p['help']))
    else:
        new = float(st.number_input(p['label'], p['lo'], p['hi'], float(v), p['step'], format='%g', key=key, help=p['help']))
    if new != v:
        d['par'][k] = new
        _changed(k)
        if any((q['when'] or ('',))[0] == k for q in dl.PARS[d['kind']].values()):
            st.rerun()                                                  # another kind of boundary condition has another value


def files_box(d):
    """Save and open designs."""
    with look.more('dsg-files', "keep several versions side by side", "Save or open a design", 'folder_open'):
        c = st.columns([2, 1, 2, 1], vertical_alignment='bottom', gap='medium')
        name = c[0].text_input("Name of the design", d['kind'], key=D.wk('name'), help=tip("Name of the design"))
        if c[1].button("Save", icon=':material/save:', width='stretch', key='dsg|save', disabled=not name.strip()):
            st.toast(f"Saved: {D.store(d, name)}", icon=':material/check:')
        L = D.stored()
        one = c[2].selectbox("Saved designs", L, key='dsg|pick', placeholder="none yet", help=tip("Saved designs"))
        c[3].button("Open", icon=':material/folder_open:', width='stretch', key='dsg|open', disabled=not one, on_click=_open, args=(one,))


def _open(name):
    try:
        D.replace(D.load(name))
    except (OSError, ValueError, KeyError, TypeError) as e:
        st.toast(f"The design could not be opened: {e}", icon=':material/error:')


def _word(m, n):
    """Model of the data in the words of the present view."""
    if forms.expert():
        return f"{m} · {A.MODES[m]['title']}"
    return {'RC': "How warm does it get?", 'SF': "How much do they heat each other?", 'SS': "How fast do they react together?",
            'ML': "Is a simple model enough?", 'DL': "Can a neural network do better?", 'KR': "Can I skip the training?",
            'PS': "What about a whole body?"}[m]


def data_box(d, s):
    """Writes reference data and opens a model with them."""
    ss, n = st.session_state, len(s['M']['src'])
    with look.box('dsg-data', "Reference data", "Losses and temperatures over time, as if the part had been measured. The test has another load "
                  "than the training.", 'dataset'):
        c = st.columns([1.5, 1.3, 1.5, 1.2], vertical_alignment='bottom', gap='medium')
        what = c[0].selectbox("What to write", list(D.DATA), format_func=D.DATA.get, key='dsg|what', help=tip("What to write"))
        load = c[1].slider("Largest load [%]", 20, 200, 100, 10, key='dsg|load', help=tip("Largest load [%]"))
        name = c[2].text_input("Name of the data set", f"design_{d['kind']}", key=D.wk('data'), help=tip("Name of the data set"))
        kw = {}
        if forms.expert():
            e = st.columns(4, vertical_alignment='bottom', gap='medium')
            L = list(pm.LOADS)
            kw['ltr'] = e[0].selectbox("Load for the training", L, index=L.index('random'), format_func=pm.LOADS.get, key='dsg|ltr',
                                       help=tip("Load for the training"))
            kw['lte'] = e[1].selectbox("Load for the test", L, index=L.index('cycle'), format_func=pm.LOADS.get, key='dsg|lte',
                                       help=tip("Load for the test"))
            if what == 'curves':
                kw['Ts'] = e[2].number_input("Time step [s]", 1e-6, 1e5, pm.timeStep(s['net']), format='%g', key=D.wk(f"Ts|{s['net']['tauMax']:.3g}"),
                                             help=tip("Time step [s]"))
                kw['noise'] = e[3].number_input("Noise of the sensor [K]", 0.0, 20.0, 0.0, 0.1, format='%g', key='dsg|noise',
                                                help=tip("Noise of the sensor [K]"))
            else:
                kw['level'] = e[2].selectbox("Cells of the map", ['coarse', 'normal'], format_func=LEVELS.get, key='dsg|lev', help=tip("Cells of the map"))
        if c[3].button("Make data", type='primary', icon=':material/dataset:', width='stretch', key='dsg|make', disabled=not name.strip()):
            try:
                with st.spinner("Writing the files …"):
                    files, cfg, nm = D.make(d, name, what, load / 100, **kw)
                ss['dsg|made'] = {'files': files, 'name': nm, 'what': what, 'n': n, 'args': (dict(d), name, what, load / 100, kw)}
            except (ValueError, OSError) as e:
                st.error(str(e), icon=':material/error:')
        made = ss.get('dsg|made')
        if made and made['what'] == what:
            look.line()
            st.markdown(f":green[:material/check_circle:] **The data are ready:** `{made['files'][0].rsplit('/', 1)[0]}/`, "
                        f"{len(made['files'])} files with the settings of the model.")
            U = [m for m in D.USE[what] if (made['n'] > 1 or m not in ('SF', 'SS')) and (made['n'] == 1 or m != 'RC' or forms.expert())]
            c = st.columns([3, 1.2], vertical_alignment='bottom', gap='medium')
            m = c[0].selectbox("Use them for", U, format_func=lambda x: _word(x, made['n']), key=f"dsg|use{what}{made['n']}", help=tip("Use them for"))
            if c[1].button("Open the model", icon=':material/arrow_forward:', width='stretch', key='dsg|go'):
                go_to(made, m)


def go_to(made, m):
    """Loads the settings of the data for a model and opens its page."""
    from gui.simple.topics import apply, topic_of, TOPICS
    d, name, what, load, kw = made['args']
    _, cfg, nm = D.make(d, name, what, load, m, **kw)
    ss = st.session_state
    if ss.get('expert'):
        forms.set_config(cfg, nm)
        ss[f"goto|{m}"] = 'Parameters'
        page_ = m
    else:
        t, q = topic_of(m, cfg)
        apply(cfg, TOPICS[t]['questions'][q])
        forms.set_config(cfg, nm)
        ss[f"topic|{t}"], ss[f"goto|{t}"] = q, 'Inputs'
        page_ = t
    if page_ in PAGES:
        st.switch_page(PAGES[page_])


#######################################################################################################################
# Inputs
#######################################################################################################################
def _view(d, g, sel=None, s=None, note=False):
    """Picture beside the inputs; a click on a body selects its region."""
    with present.box("Model", "Click a body to select it. Drag to turn, scroll to zoom.", 'view_in_ar', foot="Orange: selected region." if sel else None):
        can = bool(view3d.COVER[d['kind']])
        inside = st.toggle("Look inside", d['kind'] == 'system', key=f"{K}|in|{d['kind']}", help=tip("Look inside")) if can else False
        hit = view3d.viewer(D.picture(d, 440, inside, sel, geo=g, note=note) if s is None else
                            D.heat(s, "", 440, inside, lines=True), f"{K}|view|{d['kind']}|{s is None}", 440)
        if hit and hit != st.session_state.get(f"{K}|sel"):
            st.session_state[f"{K}|hit"] = hit                           # the field of the region exists already: set before the next run
            st.rerun()


def _fields(d, group):
    P = dl.shown(d['kind'], d['par'], group)
    for i in range(0, len(P), 2):
        for c, k in zip(st.columns(2, gap='medium', vertical_alignment='bottom'), P[i:i + 2]):
            with c:
                field(d, k)


def _regions(g):
    """{region: (part, material, k_xy, k_z, density, specific heat)}"""
    out = {}
    for b in g['boxes']:
        if b['mat'] is not None:
            m = dl.matProps(b['mat'])
            out[b['name']] = (b['part'], b['mat'], *(b['k'] or m[:2]), *(b['props'] or m[2:]))
    return out


def geometry(d, g):
    with present.box("Dimensions", "Size and build-up of the model.", 'straighten', foot="A new circuit replaces the list of parts."):
        _fields(d, 'size')
    n = len(_regions(g))
    present.interpretation(f"The model has {n} regions and {len(g['src'])} parts with a loss. Change the regions on the next page.")


def parts(d, g):
    """Table of the parts of a board, below the picture."""
    if d['kind'] == 'board':
        with present.box("Parts", "Centre of every part from the lower left corner. Add or delete lines as you like.", 'list'):
            df = pd.DataFrame(d['parts'] or dl.circuitParts(d['par']))
            C = st.column_config
            new = st.data_editor(df, key=D.wk('parts'), num_rows='dynamic', hide_index=True, width='stretch', column_config={
                'name': C.TextColumn('name', help="Short name of the part.", required=True),
                'pack': C.SelectboxColumn('package', options=list(dl.PACKS), help="Housing with its size and its die.", required=True),
                'x': C.NumberColumn('x [mm]', help="Centre along the width of the board.", format='%g', required=True),
                'y': C.NumberColumn('y [mm]', help="Centre along the length of the board.", format='%g', required=True),
                'P': C.NumberColumn('loss [W]', help="Heat of the part.", format='%g', min_value=0.0, required=True)})
            new = new.dropna()
            if len(new) and new['name'].is_unique and not new.reset_index(drop=True).equals(df):
                rows = new.to_dict('records')
                if rows != (d['parts'] or dl.circuitParts(d['par'])):
                    d['parts'], d['P'] = rows, {}
                    st.rerun()
            elif not new['name'].is_unique:
                st.markdown(":orange[:material/warning:] Two parts have the same name. Every part needs its own name.")


def materials(d, g):
    R = _regions(g)
    sel = st.session_state.get(f"{K}|sel")
    with present.box("Material of a region", "Choose a region here or click it in the picture.", 'texture'):
        names = list(R)
        ks = f"{K}|sel"
        if sel not in names:
            st.session_state[ks] = names[0]
        r = st.selectbox("Region", names, key=ks, help=tip("Region"))
        M = dl.materials()
        cur = R[r][1]
        new = st.selectbox("Material", M, index=M.index(cur) if cur in M else 0, key=D.wk(f"mat|{r}|{cur}"), help=tip("design:Material"))
        if new != cur:
            d['mat'][r] = new
            st.rerun()
        if d['mat'] and st.button("Back to the standard materials", icon=':material/undo:', key=f"{K}|mat0"):
            d['mat'] = {}
            D.replace(d)
            st.rerun()
    w = min(R, key=lambda k: R[k][3])
    present.interpretation(f"*{w}* conducts heat worst ({R[w][3]:.2g} W/mK upwards). A thin or better layer there helps most if the heat has to pass it.")


def regions(d, g):
    """Table of all regions, below the picture."""
    R = _regions(g)
    with present.box("All regions", "Values that the calculation uses.", 'table_chart',
                     foot="k xy: heat conduction in the plane, k z: upwards. Copper layers and vias are averages of copper and laminate."):
        table(pd.DataFrame([{'region': k, 'material': v[1], 'k xy [W/mK]': v[2], 'k z [W/mK]': v[3], 'density [kg/m³]': v[4],
                             'heat capacity [J/kgK]': v[5]} for k, v in R.items()]), hide_index=True, height=min(38 + 35 * len(R), 600))


def _bcRow(b, old, Ta):
    """Boundary condition from a row of the table; a new kind starts with a usual value."""
    t = dl.BCS[b['kind']]
    num = lambda v, x: float(x if v is None or pd.isna(v) else v)
    if t == 'h':
        return {'type': t, 'h': max(num(b['h'], 10.0), 0.0), 'T': num(b['T'], Ta)}
    return {'type': t, **({'T': num(b['T'], old.get('T', Ta))} if t == 'T' else {'q': num(b['q'], 0.0)} if t == 'q' else {})}


def boundary(d, g):
    with present.box("Boundary conditions", "What happens at the surfaces of the model.", 'ac_unit',
                     foot="The table below holds every surface with its own condition."):
        _fields(d, 'cool')


def surfaces(d, g):
    """Table of the boundary conditions of all surfaces, below the picture."""
    ss, bc, names = st.session_state, g['bc'], {v: k for k, v in dl.BCS.items()}
    with present.box("Every surface", "Own values replace the inputs above.", 'tune',
                     foot="h: heat transfer coefficient. The temperature is the one of the coolant, or of the surface itself if it is constant. "
                          "A dash: this value has no meaning for the kind."):
        c = [k for k in dl.FACES if k in bc]
        df = pd.DataFrame({'surface': [dl.FACES[k] for k in c], 'kind': [names[bc[k]['type']] for k in c],
                           **{v: pd.Series([bc[k].get(v) for k in c], dtype=float) for v in ('h', 'T', 'q')}})
        C = st.column_config
        key = D.wk(f"bc{ss.get(f'{K}|bcn', 0)}{D.text(bc)}")
        new = st.data_editor(df, key=key, hide_index=True, width='stretch', disabled=['surface'], placeholder='–', column_config={
            'surface': C.TextColumn('surface', help="Part of the outside of the model."),
            'kind': C.SelectboxColumn('kind', options=list(dl.BCS), required=True, width='medium', help=dl.H_BC),
            'h': C.NumberColumn('h [W/m²K]', min_value=0.0, format='%g', help=dl.H_H),
            'T': C.NumberColumn('temperature [°C]', format='%g', help="Coolant temperature, or constant temperature of the surface."),
            'q': C.NumberColumn('heat flux out [W/m²]', format='%g', help=dl.H_Q)})
        if not new.equals(df):
            for k, a, b in zip(c, df.to_dict('records'), new.to_dict('records')):
                if str(a) != str(b):
                    d['bc'][k] = _bcRow(b, bc[k], g['Ta'])
            ss[f'{K}|bcn'] = ss.get(f'{K}|bcn', 0) + 1                  # an entry without a meaning disappears again
            st.rerun()
        if d['bc'] and st.button("Back to the inputs above", icon=':material/undo:', key=f"{K}|bc0", help="Removes the own values of the surfaces."):
            d['bc'] = {}
            st.rerun()
    on = [f"{dl.FACES[k].lower()} ({dl.bcText(bc[k])})" for k in c if bc[k]['type'] != '0']
    off = [dl.FACES[k].lower() for k in c if bc[k]['type'] == '0']
    present.interpretation("Heat can pass these surfaces: " + ', '.join(on) + "." + (f" Insulated: {', '.join(off)}." if off else ""))


def losses(d, g):
    with present.box("Losses", "Heat of the parts at the working point.", 'bolt'):
        _fields(d, 'loss')
    with present.box("Loss and limit of every part", "Own values replace the inputs above.", 'list'):
        df = pd.DataFrame({'part': [s['name'] for s in g['src']], 'P': [float(s['P']) for s in g['src']],
                           'lim': [float(s['Tmax']) for s in g['src']]})
        C = st.column_config
        new = st.data_editor(df, key=D.wk('loss' + str(df.values.tolist())), hide_index=True, width='stretch', disabled=['part'], column_config={
            'P': C.NumberColumn('loss [W]', min_value=0.0, format='%g', required=True, help="Heat of the part."),
            'lim': C.NumberColumn('limit [°C]', min_value=0.0, format='%g', required=True, help="Highest permitted temperature.")})
        if not new.equals(df):
            for k, c in (('P', 'P'), ('lim', 'lim')):
                d[k].update({n: float(v) for n, v, o in zip(df['part'], new[c], df[c]) if v != o})
            st.rerun()
    P = sum(s['P'] for s in g['src'])
    top = max(g['src'], key=lambda s: s['P'])
    present.interpretation(f"All parts together make {look.fmt(P, 'W')}. {top['name']} has the largest share, {100 * top['P'] / max(P, 1e-9):.0f} %.")


def circuit(d, g):
    """Losses of the switches from the working point of the circuit, below the picture."""
    if d['kind'] != 'board' or dl.CIRCUITS[d['par']['circuit']]['topo'] == 'Device':
        return
    topo = dl.CIRCUITS[d['par']['circuit']]['topo']
    P = {n: pl.flat(p) for n, p in pl.load('switch').items() if 'Eon' in p['values'] and p['values']['type']['value'] in ('IGBT', 'MOSFET')}
    with present.box("Losses from the circuit", "Uses the data sheet of a switch from the library and the working point.", 'electrical_services'):
        c = st.columns(3, gap='medium', vertical_alignment='bottom') + st.columns(3, gap='medium', vertical_alignment='bottom')
        name = c[0].selectbox("Switch", sorted(P, key=lambda n: P[n]['V_rated']), key=f"{K}|sw", help=tip("Switch"))
        v = P[name]
        num = lambda i, lab, x, k: float(c[i].number_input(lab, 0.0, None, float(x), format='%g', key=f"{K}|op|{k}|{name}", help=tip(lab)))
        U = 0.5 * v['V_rated']
        if topo == 'Buck':
            op = dict(Vin=num(1, "Input voltage [V]", U, 'Vin'), Vout=num(2, "Output voltage [V]", U / 4, 'Vout'),
                      I=num(3, "Output current [A]", 0.2 * v['I_rated'], 'I'), fs=1e3 * num(4, "Switching frequency [kHz]", 100, 'f'),
                      L=1e-6 * num(5, "Inductance [µH]", 47, 'L'), sync=True)
            good = 0 < op['Vout'] < op['Vin'] and op['L'] > 0 and op['fs'] > 0
        else:
            op = dict(Vdc=num(1, "Input voltage [V]", U, 'Vin'), I=num(2, "Peak current [A]", 0.2 * v['I_rated'], 'Ip'), M=0.9, cosphi=0.9,
                      fs=1e3 * num(3, "Switching frequency [kHz]", 20, 'f'))
            good = op['Vdc'] > 0
        if not good:
            st.markdown(":orange[:material/warning:] The output voltage must be smaller than the input voltage, and no value may be 0.")
            return
        L = dl.circuitLoss(d['par']['circuit'], v, op)
        st.markdown("Loss of the switches: " + ', '.join(f"**{n}** {look.fmt(x, 'W', 2)}" for n, x in L.items()) + ".")
        if st.button("Use these losses", icon=':material/check:', key=f"{K}|useP"):
            known = {s['name'] for s in dl.geometry(d)['src']}
            d['P'].update({n: round(x, 3) for n, x in L.items() if n in known})
            st.rerun()
        if topo != 'Buck':
            st.caption("Inverter with a modulation of 0.9 and a power factor of 0.9; 80 °C at the case.")


def mesh(d, g, s):
    M, lv = s['M'], st.session_state.get(f"{K}|lv", 'normal')
    with present.box("Cells", "More cells are more accurate and slower.", 'grid_4x4'):
        st.segmented_control("Mesh", list(LEVELS), format_func=LEVELS.get, default='normal' if f"{K}|lv" not in st.session_state else None, key=f"{K}|lv", required=True,
                             help=tip("Mesh"))
        E = [np.diff(M['grid'][k]) for k in ('xe', 'ye', 'ze')]
        look.listing([('apps', f"{len(M['C']):,} cells", "Every cell has one temperature."),
                      ('grid_on', ' × '.join(str(len(e)) for e in E), "Cells along x, y and z, with the empty ones."),
                      ('compress', look.fmt(min(e.min() for e in E), 'mm', 2), "Smallest cell. The thinnest layer sets this value.")])
    with present.box("Is the mesh good enough?", "Calculates the steady state with all three meshes.", 'fact_check'):
        if st.button("Compare the meshes", icon=':material/play_arrow:', key=f"{K}|chk", help="Takes a few seconds."):
            st.session_state[f"{K}|conv"] = (D.text(d), {k: (len(x['M']['C']), float(x['T'].max())) for k in LEVELS for x in (D.solve(d, k, False),)})
        key, R = st.session_state.get(f"{K}|conv", ('', None))
        if R and key == D.text(d):
            table(pd.DataFrame([{'mesh': LEVELS[k], 'cells': n, 'hottest part [°C]': T, 'to fine [K]': T - R['fine'][1]} for k, (n, T) in
                                R.items()]), hide_index=True)
            e = abs(R[lv][1] - R['fine'][1])
            rise = R['fine'][1] - float(s['S']['T0'].max())
            present.interpretation(f"The mesh *{LEVELS[lv].lower()}* differs from the fine one by {look.fmt(e, 'K', 2)}, "
                                   f"{look.pct(e / max(rise, 1e-9))} of the heating. " +
                                   ("This is good enough." if e < 0.03 * rise else "Use the fine mesh for the final values."))
        else:
            present.interpretation("Two meshes with nearly the same temperature show that the cells are small enough. Press the button to check it.")


#######################################################################################################################
# Results
#######################################################################################################################
def results(d, g, s):
    M, S, net = s['M'], s['S'], s['net']
    a = D.answer(d, s)
    look.verdict_line(a.level, f"**{a.head}.** {a.text}")
    st.space('xsmall')
    c1, c2 = st.columns([3, 2], gap='medium')
    with c1, present.box("Temperature", "On all visible surfaces in the steady state.", 'local_fire_department'):
        names = list(dict.fromkeys(M['names']))
        c = st.columns([1, 2], vertical_alignment='bottom')
        inside = c[0].toggle("Look inside", True, key=f"{K}|rin|{d['kind']}", help=tip("Look inside")) if view3d.COVER[d['kind']] else False
        hide = c[1].multiselect("Hidden regions", names, key=f"{K}|hide|{d['kind']}", help=tip("Hidden regions"))
        if set(hide) >= set(names):
            st.caption("All regions are hidden.")
        else:
            f = view3d.figure(view3d.scene(M, inside, tuple(hide)), S['T'], height=430)
            look.draw(f, f"{K}|T")
    with c2, present.box("Key figures", "Steady state with all losses.", 'speed'):
        for q, T in zip(M['src'], s['T']):
            st.markdown(f"**{q['name']}** {T:.1f} °C, limit {q['Tmax']:.0f} °C, "
                        f"{':green' if T <= q['Tmax'] - D.SAFE else ':orange' if T <= q['Tmax'] else ':red'}[{q['Tmax'] - T:+.0f} K left]")
        look.line()
        st.markdown(f"Heat balance: {sum(S['q'].values()):.4g} W leave the model, {S['P'].sum():.4g} W are produced.")
        for k, v in S['q'].items():
            st.caption(f"{dl.FACES.get(k, k)} ({dl.bcText(M['bc'][k])}): {look.fmt(v, 'W', 2)}" + (" come in" if v < 0 else ""))
    if S['P'].sum() <= 0:
        return
    T = present.panel_tabs({
        'Heat path': ("Where is the heat stopped?", "Temperature differences straight down from the hottest point.", 'stacked_bar_chart'),
        'Coupling': ("How much do the parts heat each other?", "Thermal resistance from every loss to every part.", 'hub'),
        'Heating': ("How fast does it warm up?", "Step response of every part to its own loss, on a logarithmic time axis.", 'timeline'),
        'Improve': ("What helps most?", "Every change is calculated with the coarse mesh.", 'auto_fix_high'),
        'Equations': ("How is it calculated?", "Finite volumes and a small model by Krylov projection.", 'function')}, skip=('Equations',))
    W = D.path(s)
    with T[0]:
        look.draw(look.bars([x for x, _ in W[:8]], [v for _, v in W[:8]], "", "temperature difference [K]", unit=' K'), f"{K}|path")
        present.interpretation(f"{W[0][0]} causes {W[0][1]:.1f} K, {100 * W[0][1] / max(sum(v for _, v in W), 1e-9):.0f} % of the differences on this way. Start there.")
    with T[1]:
        n = [q['name'] for q in M['src']]
        R = pd.DataFrame(S['Rth'], index=n, columns=[f"loss of {x}" for x in n]).round(4)
        fig = go.Figure(go.Heatmap(z=S['Rth'], x=n, y=n, colorscale=look.SEQ, texttemplate='%{z:.3g}', colorbar=dict(title='K/W')))
        fig.update_layout(xaxis_title="loss of", yaxis_title="temperature of")
        fig.update_yaxes(autorange='reversed')
        show(fig, 330, key=f"{K}|R")
        cm.export(R.reset_index(names='temperature of'), f"Rth_{d['kind']}", "Download the matrix (CSV)", key=f"{K}|dlR")
        if len(n) > 1:
            off = S['Rth'] - np.diag(np.diag(S['Rth']))
            i, j = np.unravel_index(np.argmax(off), off.shape)
            present.interpretation(f"Strongest coupling: {n[j]} heats {n[i]} with {off[i, j]:.3g} K/W, {100 * off[i, j] / S['Rth'][j, j]:.0f} % of its own "
                                   f"{S['Rth'][j, j]:.3g} K/W.")
        else:
            present.interpretation(f"The part heats up by {S['Rth'][0, 0]:.3g} K for each watt.")
    with T[2]:
        t = np.geomspace(net['tauMax'] * 1e-5, net['tauMax'] * 8, 160)
        Z = ds.zth(net, t)
        fig = go.Figure([line(t, Z[i, i], q['name'], i) for i, q in enumerate(M['src'])])
        fig.update_layout(xaxis_title="time [s]", yaxis_title="heating for each watt [K/W]", showlegend=True)
        fig.update_xaxes(type='log')
        show(fig, 330, key=f"{K}|Z")
        cm.export(pd.DataFrame({'t [s]': t, **{f"Z {a} from {b} [K/W]": Z[i, j] for i, a in enumerate(n) for j, b in enumerate(n)}}),
                  f"Zth_{d['kind']}", "Download the curves (CSV)", key=f"{K}|dlZ")
        present.interpretation(f"{net['text']} The slowest one is {look.fmt(net['tauMax'], 's')}. The hottest part is almost steady after "
                               f"{D._time(ds.settle(net, S['P']))}.")
    with T[3]:
        I = D.ideas(d, n=6)
        if I:
            look.draw(look.bars([x for x, *_ in I], [x[2] for x in I], "", "colder by [K]", unit=' K'), f"{K}|ideas")
        present.interpretation(f"{I[0][0]}: the critical part gets {I[0][2]:.1f} K colder. " + (
            "This keeps every part below its limit." if I[0][3] >= 0 else "This is not enough alone.") if I else "No single change helps by more than 0.3 K.")
    with T[4]:
        equations()


def equations():
    cm.equations([
        ("Heat balance of every cell", r"C_i\,\dot{\theta}_i = \sum_j G_{ij}\,(\theta_j - \theta_i) - Q_i + \sum_s B_{is}\,P_s,\qquad \theta = T - T_a",
         "The body is divided into cells along the faces of all regions."),
        ("Conductance between two cells", r"G_{ij} = \frac{A}{\dfrac{d_i}{2 k_i} + \dfrac{d_j}{2 k_j}}", "Two half cells in series."),
        ("Boundary conditions", r"Q_i = \begin{cases} A\,(T_i - T_f)\,\Big/\left(\dfrac{d_i}{2 k_i} + \dfrac{1}{h}\right) & \text{heat transfer coefficient}\\[2mm] "
         r"A\,(T_i - T_f)\,\Big/\,\dfrac{d_i}{2 k_i} & \text{constant temperature}\\[2mm] A\,q & \text{heat flux}\\[1mm] 0 & \text{insulated}\end{cases}",
         "Heat that leaves a cell at a surface. All parts with the unknown temperature belong to G. The "
         "constant parts give the temperature T_0 without losses."),
        ("Steady state", r"T = T_0 + G^{-1} B\,P,\qquad R_{js} = \left(G^{-1} B\right)_{js}", "R holds the heating of part j for each watt in source s."),
        ("Small model", r"V = \mathrm{span}\{(G + s_k C)^{-1} B\},\qquad Z_{js}(t) = \sum_m R_{jsm}\left(1 - e^{-t/\tau_m}\right)",
         "The projection on a few answers keeps the steady state exactly and gives RC pairs, which are used for the reference data.")],
        sym=[('C_i, C', 'heat capacity of a cell, all capacities', 'Ws/K'), ('θ, T, T_a', 'temperature rise, temperature, temperature of air and coolant', 'K, °C'),
             ('Q_i, T_0', 'heat out of a cell at a surface, temperature without losses', 'W, °C'),
             ('T_f', 'coolant at this surface, or its constant temperature', '°C'), ('q', 'heat flux out of the model', 'W/m²'),
             ('G_ij, G', 'conductance between two cells, matrix with all of them and the surfaces', 'W/K'), ('B_is, B', 'share of loss s in cell i', '–'),
             ('P_s, P', 'loss of a source', 'W'), ('A, d_i, d_j', 'common area and thickness of two cells', 'm², m'),
             ('k_i, k_j', 'thermal conductivity in the direction of the heat', 'W/(m K)'), ('h', 'heat transfer coefficient', 'W/(m² K)'),
             ('R_js, R_jsm', 'thermal resistance, share of the RC pair m', 'K/W'), ('Z_js, t', 'heating curve for each watt, time', 'K/W, s'),
             ('τ_m', 'time constant of the RC pair m', 's'), ('V, s_k', 'basis of the small model, rates of its answers', '–, 1/s'),
             ('i, j, s, m, k', 'numbers of cell or part, neighbour, source, RC pair, rate', '–')], title="Equations and symbols", expanded=True)


#######################################################################################################################
# Page
#######################################################################################################################
def page(kind=None):
    ss = st.session_state
    st.title("Model designer")
    st.caption("3D models of circuits, components and small devices: a first temperature without a measurement, and reference data for all operating modes.")
    if kind:
        ss[f"{K}|kind"] = kind
    ss.setdefault(f"{K}|kind", D.design()['kind'])
    if ss[f"{K}|kind"] != LAYERED and kind is None and ss.get(f"{K}|was") != LAYERED:
        ss[f"{K}|kind"] = D.design()['kind']                            # changed in the Simple view
    k = st.segmented_control("Kind of model", list(KINDS), format_func=KINDS.get, key=f"{K}|kind", required=True, help=tip("Kind of model"), on_change=_pick)
    ss[f"{K}|was"] = k
    if k == LAYERED:
        from gui.views.tools import board
        st.session_state['_tools_page'] = True
        board.body()
        return
    d = D.design()
    if f"{K}|hit" in ss:
        ss[f"{K}|sel"] = ss.pop(f"{K}|hit")
    present.close_steps()
    step = st.segmented_control("Step of the model", list(STEPS), format_func=STEPS.get, default='Geometry' if f"{K}|step" not in ss else None,
                                key=f"{K}|step", required=True, width='stretch', label_visibility='collapsed',
                                help="Steps from the drawing to the data. You can go back at any time.")
    try:
        g = dl.geometry(d)
        s = D.solve(d, ss.get(f"{K}|lv", 'normal')) if step in ('Mesh', 'Results', 'Data') else None
    except ValueError as e:
        g, s = None, None
        st.error(str(e), icon=':material/error:')
    if g is None:
        with present.box("Dimensions", "Correct the inputs.", 'straighten'):
            _fields(d, 'size')
            _fields(d, 'cool')
        return
    if step == 'Results':
        results(d, g, s)
    elif step == 'Data':
        data_box(d, s)
        present.interpretation([
            "*Curves of all parts* suit the modes RC, SF, SS, ML, DL and PI. *Complete temperature map* suits KR and PS.",
            f"The curves come from the small model. Its steady state equals the 3D model with {len(s['M']['C']):,} cells."])
    else:
        c1, c2 = st.columns([2, 3], gap='medium')
        with c1:
            {'Geometry': geometry, 'Materials': materials, 'Boundary': boundary, 'Losses': losses}.get(step, lambda *a: mesh(*a, s))(d, g)
        with c2:
            _view(d, g, ss.get(f"{K}|sel") if step == 'Materials' else None, s if step == 'Mesh' else None, step == 'Boundary')
        {'Geometry': parts, 'Materials': regions, 'Boundary': surfaces, 'Losses': circuit}.get(step, lambda *a: None)(d, g)
    files_box(d)


def _pick():
    k = st.session_state[f"{K}|kind"]
    if k != LAYERED:
        D.pick(k)


#######################################################################################################################
# References
#######################################################################################################################
