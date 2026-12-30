#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Theory & Tools
# File:         thermal.py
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
Theory & Tools › Thermal: thermal stack designer for power semiconductors, organised like a datasheet:
    inside the package   junction → case: datasheet Foster network Z_th,jc or the layers of the package
    outside the package  case → coolant: freely configurable N layers (TIM, insulation, board, housing, ...) + cooling
    optional             extra paths (plastic housing, pins / board) and the second side of a double-side cooled part
The inside Foster network is converted into a Cauer ladder, so that it can be connected in series with the outside
layers; the result is the exact Foster network of Z_th,ja, Z_th(t) of the inside, the outside and the whole stack,
and the junction temperature for a power profile.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gui.core.style import table, SERIES, STATUS, INK, INK2, MUTED, SEQ, show, line, fmt, _rgba
from gui.views.tools import _common as cm
from gui.views.tools import pkg_art
from gui.core.terms import tip
from src.py.tools import handCalc as hc
from src.py.tools import thermStack as ts
from src.py.tools import toolData as td

K = cm.KEY + '|th'
COLS = ['layer', 'role', 'material', 't [mm]', 'w [mm]', 'l [mm]', 'k [W/mK]', 'rho [kg/m³]', 'cp [J/kgK]',
        'angle [°]']
PROPS = ['k [W/mK]', 'rho [kg/m³]', 'cp [J/kgK]']
COL_HELP = {
    'layer': "Name of the layer (free text).",
    'role': "attach: solder / sinter · package: leadframe, substrate · iso: electrical insulation · board: PCB · "
            "tim: thermal interface material · housing · cooler: heat sink / cold plate (the last layer is cooled by "
            "h on its outer face).",
    'material': "Material of the library; changing it fills k, ρ and c_p with the library values (you can then "
                "overwrite them).",
    't [mm]': "Thickness of the layer in the heat flow direction z.",
    'w [mm]': "Width of the layer footprint (0 = unlimited, the heat spreads freely).",
    'l [mm]': "Length of the layer footprint (0 = unlimited).",
    'k [W/mK]': "Thermal conductivity (prefilled from the material; estimates for TIMs and pads — use the value of "
                "your datasheet).",
    'rho [kg/m³]': "Density (only for the heat capacity, i.e. the transient).",
    'cp [J/kgK]': "Specific heat capacity (only for the transient).",
    'angle [°]': "Spreading angle θ: the heated area grows by 2 t tan θ per side (45° rule).",
}
ROLES = ['attach', 'package', 'iso', 'board', 'tim', 'housing', 'cooler', 'chip']
ATTACH_MAT = {'SAC305 solder': (58.0, 1.67e6, 70.0), 'SnPb solder': (50.0, 1.5e6, 70.0),
              'Silver sinter': (200.0, 2.5e6, 30.0), 'Conductive adhesive': (3.0, 2.0e6, 25.0)}  # k, ρc, t [µm]
EXTRA_DEF = {'R_jtop': 30.0, 'A_top': 100.0, 'h_top': 10.0, 'R_jpins': 20.0, 'R_pins_amb': 40.0}


#######################################################################################################################
# Helpers
#######################################################################################################################
def _df(layers):
    return pd.DataFrame([{c: x.get(c) for c in COLS} for x in layers], columns=COLS)


def _layers(df):
    out = []
    for _, r in df.iterrows():
        if r['material'] not in td.MATERIALS or pd.isna(r['t [mm]']) or float(r['t [mm]']) <= 0:
            continue
        m = td.MATERIALS[r['material']]
        x = {'layer': str(r['layer']) if pd.notna(r['layer']) and r['layer'] else r['material'],
             'role': str(r['role']) if pd.notna(r['role']) else '', 'material': r['material'],
             't [mm]': float(r['t [mm]'])}
        for c in ('w [mm]', 'l [mm]'):
            x[c] = float(r[c]) if pd.notna(r[c]) else 0.0
        x['angle [°]'] = float(r['angle [°]']) if pd.notna(r['angle [°]']) else 45.0
        for c, v in zip(PROPS, m[:3]):
            x[c] = float(r[c]) if pd.notna(r[c]) and float(r[c]) > 0 else float(v)
        out.append(x)
    return out


def _editor(layers, key, height='auto'):
    """
    Layer table with add / delete rows. When the material of a row changes and its k, ρ, c_p were not edited, they
    are replaced by the library values of the new material (the table is re-drawn with a new revision key).
    """
    bk, rk = f"{key}|base", f"{key}|rev"
    if bk not in st.session_state:
        st.session_state[bk] = _df(layers)
    base = st.session_state[bk]
    rev = st.session_state.get(rk, 0)
    cfg = {c: st.column_config.Column(help=COL_HELP[c]) for c in COLS}
    cfg['material'] = st.column_config.SelectboxColumn('material', options=list(td.MATERIALS), required=True,
                                                       help=COL_HELP['material'], width='medium')
    cfg['role'] = st.column_config.SelectboxColumn('role', options=ROLES, help=COL_HELP['role'])
    for c in COLS[3:]:
        cfg[c] = st.column_config.NumberColumn(c, help=COL_HELP[c], min_value=0.0, format='%g')
    order = COLS if cm.expert() else [c for c in COLS if c != 'angle [°]']
    kw = {} if height == 'auto' else {'height': height}
    df = st.data_editor(base, key=f"{key}|ed{rev}", num_rows='dynamic', hide_index=True, column_config=cfg,
                        column_order=order, width='stretch', **kw)
    new, fill = df.copy(), False
    for i in new.index:
        mat = new.at[i, 'material']
        if mat not in td.MATERIALS:
            continue
        lib = td.MATERIALS[mat][:3]
        if i in base.index and base.at[i, 'material'] != mat and base.at[i, 'material'] in td.MATERIALS:
            old = td.MATERIALS[base.at[i, 'material']][:3]
            for c, vo, vn in zip(PROPS, old, lib):
                if pd.isna(new.at[i, c]) or abs(float(new.at[i, c]) - float(base.at[i, c] if pd.notna(
                        base.at[i, c]) else vo)) < 1e-12:
                    new.at[i, c] = vn
                    fill = True
        for c, vn in zip(PROPS, lib):
            if pd.isna(new.at[i, c]):
                new.at[i, c] = vn
                fill = True
    if fill:
        st.session_state[bk] = new.reset_index(drop=True)
        st.session_state[rk] = rev + 1
        st.rerun()
    return _layers(df)


def _with_board(layers, board):
    """Replaces the first contiguous run of 'board' layers by the board technology."""
    if board is None:
        return [dict(x) for x in layers]
    idx = [i for i, x in enumerate(layers) if x['role'] == 'board']
    if not idx:
        return [dict(x) for x in layers]
    i0 = i1 = idx[0]
    while i1 + 1 < len(layers) and layers[i1 + 1]['role'] == 'board':
        i1 += 1
    return [dict(x) for x in layers[:i0]] + [dict(x) for x in board] + [dict(x) for x in layers[i1 + 1:]]


@st.cache_data(show_spinner=False)
def _typical_foster(pk_name, which='main', N=4):
    """Typical Foster Z_th,jc of a preset, derived from its inside layers (case ideally cooled)."""
    main, sec = td.preset_spec(pk_name, dsc=True)
    spec = main if which == 'main' else sec
    sd = ts.side(dict(spec, outer=[], h=0.0, R_sa=1e-9), td.MATERIALS)
    R, tau, R0 = sd['zjc']
    Rf, tf = ts.foster_fit(R, tau, R0, N=N)
    return [float(f"{x:.3g}") for x in Rf], [float(f"{x:.3g}") for x in tf], float(f"{sd['A_case']:.3g}")


def _side_ui(key, pk_name, which, chip, inner, outer, h, label):
    """Inputs of one cooled side: inside (Foster or layers), outside layers, cooling. Returns the side spec."""
    ex = cm.expert()

    # ------------------------------------------
    # Inside the package
    # ------------------------------------------
    st.markdown(f"**Inside the package ({label}): junction → case**")
    mode = st.radio("Inside model", ['foster', 'layers'], horizontal=True, key=f"{key}|mode",
                    format_func={'foster': "Datasheet Foster network Z_th,jc",
                                 'layers': "Layers inside the package (chip, attach, leadframe / substrate)"}.get,
                    help=tip("Inside model"),
                    label_visibility='collapsed')
    Rf, tf, A0 = _typical_foster(pk_name, which)
    if mode == 'foster':
        c1, c2 = st.columns([3, 2])
        with c1:
            fd = st.data_editor(pd.DataFrame({'R_i [K/W]': Rf, 'τ_i [s]': tf}), key=f"{key}|fst", num_rows='dynamic',
                                hide_index=False, width='stretch', column_config={
                    'R_i [K/W]': st.column_config.NumberColumn(min_value=0.0, format='%g', help="Thermal resistance "
                                                               "of the Foster term i (datasheet table or fit)."),
                    'τ_i [s]': st.column_config.NumberColumn(min_value=0.0, format='%g', help="Time constant τ_i = "
                                                             "R_i C_i of the term i.")})
        fd = fd.dropna()
        fd = fd[(fd['R_i [K/W]'] > 0) & (fd['τ_i [s]'] > 0)]
        with c2:
            A_case = cm.num(st, "Cooling area of the case A_case [mm²]", A0, f"{key}|Ac", min_value=0.01,
                            help=tip("Cooling area of the case A_case [mm²]"))
            st.caption(f"R_th,jc = Σ R_i = **{fd['R_i [K/W]'].sum():.3g} K/W**. Prefilled with the typical Z_th,jc of "
                       f"the preset (derived from its inside layers) — replace it with the datasheet values.")
        if fd.empty:
            st.warning("Enter at least one Foster term with R_i > 0 and τ_i > 0.")
            st.stop()
        inn = {'mode': 'foster', 'R': fd['R_i [K/W]'].to_numpy(float), 'tau': fd['τ_i [s]'].to_numpy(float)}
    else:
        c = st.columns(3)
        mats = list(td.MATERIALS)
        cmat = c[0].selectbox("Chip material", mats, index=mats.index(chip['material']), key=f"{key}|cm",
                              help=tip("Chip material"))
        ct = cm.num(c[1], "Chip thickness [mm]", chip['t'], f"{key}|ct", min_value=1e-4, help=tip("Chip thickness [mm]"))
        cA = cm.num(c[2], "Active chip area A_chip [mm²]", chip['A'], f"{key}|cA", min_value=0.01,
                    help=tip("Active chip area A_chip [mm²]"))
        inner_l = _editor(inner, f"{key}|in")
        inn = {'mode': 'layers', 'chip': {'material': cmat, 't': ct, 'A': cA}, 'layers': inner_l}
        A_case = None

    # ------------------------------------------
    # Outside the package
    # ------------------------------------------
    st.markdown(f"**Outside the package ({label}): case → coolant**")
    outer_l = _editor(outer, f"{key}|out")
    c = st.columns([2.2, 1.3, 1.3])
    cool = c[0].selectbox("Cooling of the last layer", list(td.COOLING), key=f"{key}|cool",
                          help="Heat transfer to the coolant at the last layer. The value includes the effect of "
                               "fins.\n\n" + "\n".join(f"- {k}: {v}" for k, v in td.COOLING_RANGE.items()))
    h0 = h if td.COOLING[cool] is None else td.COOLING[cool]
    use_rsa = c[2].toggle("Given cooler R_th", value=False, key=f"{key}|rsa_on",
                          help=tip("Given cooler R_th"))
    if use_rsa:
        R_sa = cm.num(c[1], "R_th,sa [K/W]", 0.5, f"{key}|rsa", min_value=1e-6, help=tip("R_th,sa [K/W]"))
        hh = 0.0
    else:
        hh = cm.num(c[1], "h [W/m²K]", h0, f"{key}|{cool}|h", min_value=0.0, help=tip("h [W/m²K]"))
        R_sa = None
    spec = {'inner': inn, 'outer': outer_l, 'h': hh, 'R_sa': R_sa}
    if A_case is not None:
        spec['A_case'] = A_case
    return spec


def _cross_section(res):
    """Schematic cross-section: one row per layer (heights not to scale), width = footprint, heated area inside."""
    shapes, annos = [], []
    allR = []
    rows = {}
    for k, sd in res['sides'].items():
        rr = []
        if sd['mode'] == 'layers':
            rr += [(r['layer'], r['A_in [mm²]'], r['A_out [mm²]'], r['R [K/W]'], r['t [mm]'], 'in') for r in sd['inner']]
        else:
            a = sd['A_case']
            rr.append(("Datasheet Z_th,jc", a * 0.3, a, sd['R_jc'], None, 'in'))
        rr += [(r['layer'], r['A_in [mm²]'], r['A_out [mm²]'], r['R [K/W]'], r['t [mm]'], 'out') for r in sd['outer']]
        rows[k] = rr
        allR += [x[3] for x in rr]
    rmax = max(allR) if allR else 1.0
    for k, sign in (('main', -1), ('second', 1)):
        if k not in rows:
            continue
        y = 0.0
        prev = 'in'
        for lab, a_in, a_out, R, t, part in rows[k]:
            if part != prev:
                annos.append(dict(x=0, y=y, showarrow=False, text="– – – case – – –", yshift=0,
                                  font=dict(size=11, color=STATUS['critical'])))
                prev = part
            a_in, a_out = np.sqrt(a_in), np.sqrt(a_out)
            wfoot = max(a_out, a_in) * 1.15
            y0, y1 = (y - 1, y) if sign < 0 else (y, y + 1)
            col = SEQ[int(np.clip(round(R / rmax * 4), 0, 4))][1]
            shapes.append(dict(type='rect', x0=-wfoot / 2, x1=wfoot / 2, y0=y0, y1=y1, fillcolor='#f3f2ee',
                               line=dict(color=INK2, width=0.5)))
            ys, ye = (y1, y0) if sign < 0 else (y0, y1)
            shapes.append(dict(type='path', path=f"M {-a_in / 2},{ys} L {a_in / 2},{ys} L {a_out / 2},{ye} "
                                                 f"L {-a_out / 2},{ye} Z", fillcolor=col, opacity=0.85,
                               line=dict(color=INK2, width=0.5)))
            annos.append(dict(x=wfoot / 2 + 0.5, y=(y0 + y1) / 2, xanchor='left', showarrow=False,
                              text=f"{lab}" + (f" · {t:g} mm" if t else "") + f" · {R:.3g} K/W",
                              font=dict(size=11, color=INK)))
            y = y0 if sign < 0 else y1
        Rc = res['sides'][k]['R_conv']
        if np.isfinite(Rc):
            annos.append(dict(x=0, y=y + (-0.45 if sign < 0 else 0.45), showarrow=False,
                              text=f"coolant · R_conv = {Rc:.3g} K/W", font=dict(size=11, color=SERIES[0])))
    W = max([np.sqrt(x[2]) for rr in rows.values() for x in rr] + [10])
    annos.append(dict(x=-W * 0.62, y=0, xanchor='left', showarrow=False, text="junction ▸",
                      font=dict(size=12, color=STATUS['critical'])))
    nb, nt = len(rows.get('main', [])), len(rows.get('second', []))
    fig = go.Figure()
    fig.update_layout(shapes=shapes, annotations=annos, showlegend=False,
                      title="Stack cross-section (layer heights not to scale)", xaxis=dict(visible=False,
                                                                                           range=[-W * 0.7, W * 0.9]),
                      yaxis=dict(visible=False, range=[-nb - 1, nt + 1]), margin=dict(l=10, r=260, t=60, b=10))
    return fig, 60 + 34 * (nb + nt + 2)


#######################################################################################################################
# Stack designer
#######################################################################################################################
def stack_designer():
    cm.question("What is the thermal resistance from the junction to the coolant of my part, which layer dominates, "
                "and how hot does the junction get?",
                "The model follows the datasheet: inside the package the junction-to-case network Z_th,jc (datasheet "
                "Foster network or the layers of the package), outside the package any number of layers (TIM, "
                "insulation, board, housing, …) up to the cooling. Heat flows in z and spreads in every layer.")
    ex = cm.expert()

    # ==============================================================================
    # 1 Package and operating point
    # ==============================================================================
    cm.section(1, "Package and operating point")
    c1, c2 = st.columns([3, 2])
    with c1:
        pk_name = st.selectbox("Package / module", list(td.PACKAGES), key=f"{K}|pk", help=tip("Package / module"))
        pk = td.PACKAGES[pk_name]
        st.caption(pk['note'])
        c = st.columns(2)
        P = cm.num(c[0], "Power loss P [W]", 50.0, "th|P", min_value=0.0, help=tip("Power loss P [W]"))
        Tc = cm.num(c[1], "Coolant / ambient [°C]", 40.0, "th|Tc", help=tip("Coolant / ambient [°C]"))
    with c2:
        st.markdown(pkg_art.svg(pk['kind']), unsafe_allow_html=True)

    # ==============================================================================
    # 2 Main cooled side
    # ==============================================================================
    cm.section(2, "Cooled side", "Inside the package (junction → case) and outside (case → coolant). The table rows "
                                 "can be added, deleted and edited; k, ρ and c_p follow the material.")
    has_board = any(x['role'] == 'board' for x in pk['outer'])
    bd_name = 'Keep the board of the package preset'
    if has_board:
        bd_name = st.selectbox("Board technology", list(td.BOARDS), key=f"{K}|bd",
                               help=tip("Board technology"))
    outer = _with_board(pk['outer'], td.BOARDS[bd_name])
    with cm.group():
        main = _side_ui(f"{K}|{pk_name}|{bd_name}|m", pk_name, 'main', pk['chip'], pk['inner'], outer, pk['h'],
                        "cooled side")

    # ==============================================================================
    # 3 Options
    # ==============================================================================
    cm.section(3, "Further heat paths (optional)", "Single-side cooling is the default. Switch on the paths that "
                                                   "your design has.")
    xd = dict(EXTRA_DEF, **pk.get('extra', {}))
    c = st.columns(3)
    dsc = c[0].toggle("Double-side cooling", value='second' in pk, key=f"{K}|{pk_name}|dsc",
                      help=tip("Double-side cooling"))
    top_on = c[1].toggle("Path through the plastic housing", value=False, key=f"{K}|{pk_name}|top",
                         help=tip("Path through the plastic housing"))
    pin_on = c[2].toggle("Path through the pins / board", value=False, key=f"{K}|{pk_name}|pin",
                         help=tip("Path through the pins / board"))
    second, extra = None, []
    if dsc:
        sec = pk.get('second') or {'inner': pk['inner'], 'outer': pk['outer'], 'h': pk['h']}
        with cm.group():
            second = _side_ui(f"{K}|{pk_name}|s", pk_name, 'second', dict(pk['chip'], t=1e-3), sec['inner'],
                              sec['outer'], sec['h'], "second side")
    if top_on or pin_on:
        with cm.group():
            c = st.columns(5)
            if top_on:
                Rjt = cm.num(c[0], "R_th,j-top [K/W]", xd['R_jtop'], f"th|{pk_name}|rjt", min_value=1e-6,
                             help=tip("R_th,j-top [K/W]"))
                At = cm.num(c[1], "Top area [mm²]", xd['A_top'], f"th|{pk_name}|at", min_value=0.01,
                            help=tip("Top area [mm²]"))
                ht = cm.num(c[2], "h top [W/m²K]", xd['h_top'], f"th|{pk_name}|ht", min_value=1e-3,
                            help=tip("h top [W/m²K]"))
                extra.append({'name': 'housing (top)', 'R': Rjt + 1 / (ht * At * 1e-6)})
            if pin_on:
                Rjp = cm.num(c[3], "R_th,j-pins [K/W]", xd['R_jpins'], f"th|{pk_name}|rjp", min_value=1e-6,
                             help=tip("R_th,j-pins [K/W]"))
                Rpa = cm.num(c[4], "R_th pins → ambient [K/W]", xd['R_pins_amb'], f"th|{pk_name}|rpa",
                             min_value=1e-6, help=tip("R_th pins → ambient [K/W]"))
                extra.append({'name': 'pins / board', 'R': Rjp + Rpa})
    spread, lee, Nf = 'angle', True, 5
    if ex:
        c = st.columns([2, 2, 1])
        spread = c[0].radio("Heat spreading in the layers", ['angle', 'ratio'], horizontal=True, key=f"{K}|sp",
                            format_func={'angle': 'fixed angle (column)', 'ratio': 'conductivity ratio'}.get,
                            help=tip("Heat spreading in the layers"))
        lee = c[1].toggle("Lee spreading in the cooled plate", value=True, key=f"{K}|lee",
                          help=tip("Lee spreading in the cooled plate"))
        Nf = int(cm.num(c[2], "Foster terms", 5, "th|N", min_value=1, max_value=8, format='%d',
                        help=tip("Foster terms")))
    cm.hidden(0 if ex else 3, "model settings (spreading rule, Lee spreading, Foster terms)")
    try:
        res = ts.stackModel(main, td.MATERIALS, second, extra, P=P, T_cool=Tc, N_fit=Nf, spread=spread,
                            lee_last=lee)
    except (ValueError, np.linalg.LinAlgError, KeyError) as e:
        st.error(f"The stack cannot be computed: {e}")
        return None
    st.session_state[f"{K}|res"] = res
    f = res['fit']
    tau_eq = float(np.sum(f['R'] * f['tau']) / np.sum(f['R']))
    sm = res['sides']['main']
    tim = next((r for r in sm['outer'] if r.get('role') in ('tim', 'iso')), None)          # first interface layer
    cm.chain()['thermal'] = {'R_ja': res['R_ja'], 'R': f['R'].tolist(), 'tau': f['tau'].tolist(),
                             'package': pk_name, 'kind': td.PACKAGES[pk_name].get('kind', ''), 'T_cool': Tc, 'R_jc': sm['R_jc'], 'R_ca': sm['R_ca'],
                             'tim': None if tim is None else {'layer': tim['layer'], 'material': tim['material'],
                                                              't_um': 1e3 * tim['t [mm]'], 'k': tim['k [W/mK]'],
                                                              'A': tim['A_in [mm²]'], 'R': tim['R [K/W]']},
                             'paths': len(res['sides']) + len(res.get('extra') or [])}

    # ==============================================================================
    # Result
    # ==============================================================================
    cm.section(None, "Result")
    cm.tiles([("R_th junction → coolant", f"{res['R_ja']:.3g} K/W", "All paths in parallel: 1/R = Σ 1/R_path."),
              ("Junction temperature", f"{res['Tj']:.1f} °C", f"T_j = T_coolant + P R_th = {Tc:g} + {P:g} · "
                                                               f"{res['R_ja']:.3g}"),
              ("Inside R_th,jc", f"{sm['R_jc']:.3g} K/W", "Junction → case of the cooled side (datasheet value)."),
              ("Outside R_th,ca", f"{sm['R_ca']:.3g} K/W", "Case → coolant: outside layers and cooling."),
              ("Case temperature", f"{res['profile']['main']['T_case']:.1f} °C", "Temperature of the cooling area "
                                                                                 "of the package."),
              ("Mean time constant", f"{fmt(tau_eq)} s", "R-weighted mean τ: the junction reaches ≈ 63 % of its "
                                                         "rise after about this time.")])
    tabs = cm.tabs(["Z_th inside / outside / total", "Cross-section", "Resistance per layer", "Temperature profile",
                    "Equations & materials"])
    with tabs[0]:
        fo = res['foster']
        taus = np.r_[fo['tau'], sm['zjc'][1], sm['zca'][1] if len(sm['zca'][1]) else []]
        tt = np.logspace(np.log10(max(taus.min() / 10, 1e-7)), np.log10(taus.max() * 10), 300)
        z_ex = ts.zth(tt, fo['R'], fo['tau'], fo['R0'])
        z_fit = ts.zth(tt, f['R'], f['tau'])
        z_jc = ts.zth(tt, sm['zjc'][0], sm['zjc'][1], sm['zjc'][2])
        tr = [line(tt, z_jc, "inside Z_th,jc (case ideally cooled)", 0),
              line(tt, z_ex, "total Z_th,ja (exact)", 1, width=3),
              line(tt, z_fit, f"total, Foster fit ({len(f['R'])} terms)", 1, dash='dash')]
        if len(sm['zca'][1]):
            tr.insert(1, line(tt, ts.zth(tt, sm['zca'][0], sm['zca'][1], 0.0), "outside Z_th,ca (heat into the "
                                                                               "case)", 2))
        if 'second' in res['sides']:
            s2 = res['sides']['second']
            tr.append(line(tt, ts.zth(tt, s2['zjc'][0], s2['zjc'][1], s2['zjc'][2]), "second side Z_th,jc", 3,
                           dash='dot'))
        c1, c2 = st.columns([3, 2])
        with c1:
            fig = go.Figure(tr)
            fig.update_layout(title="Thermal impedance: inside, outside and the whole stack",
                              xaxis=dict(title="t [s]", type='log'), yaxis=dict(title="Z_th [K/W]", type='log'),
                              hovermode='x unified')
            show(fig, 380, key=f"{K}|zth", legend_below=True, info=(
                "Z_th(t): temperature rise of the junction per watt after a power step. Blue: the inside of the "
                "package alone (the datasheet curve, case held at the coolant temperature). Green: the outside stack "
                "alone when the heat is fed into the case. Orange: the whole stack. Up to the time constant of the "
                "package the total follows the inside curve; at long times it reaches R_th,jc + R_th,ca. In between "
                "the total is smaller than the sum of both curves, because the outside layers only heat up once the "
                "heat has passed the package."))
        with c2:
            ft = pd.DataFrame({'term': np.arange(1, len(f['R']) + 1), 'R_i [K/W]': f['R'], 'τ_i [s]': f['tau'],
                               'C_i [Ws/K]': f['C']})
            table(ft, hide_index=True)
            m = z_ex > 0.02 * res['R_ja']
            err = float(np.max(np.abs(z_fit - z_ex)[m] / z_ex[m]))
            st.caption(f"Foster network of Z_th,ja junction → coolant. Largest deviation of the fit: {100 * err:.1f} % "
                       f"(above 2 % of R_th). Σ R_i = {f['R'].sum():.4g} K/W.")
            cm.export(ft.rename(columns={'R_i [K/W]': 'Rth [K/W]', 'C_i [Ws/K]': 'Cth [Ws/K]'})[
                          ['term', 'Rth [K/W]', 'Cth [Ws/K]']], "foster_network", label="Foster Z_th,ja (CSV)",
                      note="Use R_i and C_i as an RC network in your own simulation.")
            Rj, tj = (sm['zjc'][0], sm['zjc'][1]) if sm['mode'] == 'foster' else ts.foster_fit(*sm['zjc'], N=4)
            cm.export(pd.DataFrame({'term': np.arange(1, len(Rj) + 1), 'Rth [K/W]': Rj, 'tau [s]': tj}),
                      "foster_zthjc", label="Foster Z_th,jc (CSV)", key=f"{K}|dljc")
            prow = pd.DataFrame([{'Rth[K/W]': res['R_ja'], 'Cth[Ws/K]': tau_eq / res['R_ja']}])
            cm.export(prow, "parts_rth_cth", label="Lumped R_th/C_th (CSV)",
                      note="One RC pair for a quick estimate.")
            cm.export_json({'package': pk_name, 'board': bd_name, 'main': main, 'second': second, 'extra': extra},
                           "thermal_stack", label="Stack (JSON)")
    with tabs[1]:
        fig, hgt = _cross_section(res)
        show(fig, max(hgt, 320), key=f"{K}|xs", info=(
            "Each row is a layer (heights equal for readability, the thickness is in the label). The grey box is the "
            "footprint of the layer, the coloured trapezoid the area that the heat uses: it starts at the heated area "
            "of the layer above and grows with the spreading angle. Darker = larger resistance. The red dashed line "
            "is the case: above it the inside of the package (datasheet Z_th,jc), below it the outside stack."))
    with tabs[2]:
        rows = []
        for k, sd in res['sides'].items():
            nm = 'cooled side' if k == 'main' else 'second side'
            if sd['mode'] == 'layers':
                rows += [{'path': nm, 'part': 'inside', 'layer': r['layer'], 'material': r['material'],
                          't [mm]': r['t [mm]'], 'k [W/mK]': r['k [W/mK]'], 'A_in [mm²]': r['A_in [mm²]'],
                          'A_out [mm²]': r['A_out [mm²]'], 'R [K/W]': r['R [K/W]'], 'C [J/K]': r['C [J/K]']}
                         for r in sd['inner']]
            else:
                rows.append({'path': nm, 'part': 'inside', 'layer': 'datasheet Z_th,jc', 'material': '–',
                             't [mm]': np.nan, 'k [W/mK]': np.nan, 'A_in [mm²]': np.nan,
                             'A_out [mm²]': sd['A_case'], 'R [K/W]': sd['R_jc'],
                             'C [J/K]': float(np.sum(sd['foster_in'][1] / sd['foster_in'][0]))})
            rows += [{'path': nm, 'part': 'outside', 'layer': r['layer'], 'material': r['material'],
                      't [mm]': r['t [mm]'], 'k [W/mK]': r['k [W/mK]'], 'A_in [mm²]': r['A_in [mm²]'],
                      'A_out [mm²]': r['A_out [mm²]'], 'R [K/W]': r['R [K/W]'], 'C [J/K]': r['C [J/K]']}
                     for r in sd['outer']]
            if np.isfinite(sd['R_conv']):
                rows.append({'path': nm, 'part': 'outside', 'layer': 'cooling (1/hA or R_sa)', 'material': '–',
                             't [mm]': np.nan, 'k [W/mK]': np.nan, 'A_in [mm²]': np.nan, 'A_out [mm²]': np.nan,
                             'R [K/W]': sd['R_conv'], 'C [J/K]': 0.0})
        for e in res['extra']:
            rows.append({'path': e['name'], 'part': 'extra', 'layer': 'lumped path', 'material': '–',
                         't [mm]': np.nan, 'k [W/mK]': np.nan, 'A_in [mm²]': np.nan, 'A_out [mm²]': np.nan,
                         'R [K/W]': e['R'], 'C [J/K]': 0.0})
        df = pd.DataFrame(rows)
        for p_ in df['path'].unique():
            m = df['path'] == p_
            df.loc[m, 'share of path [%]'] = 100 * df.loc[m, 'R [K/W]'] / df.loc[m, 'R [K/W]'].sum()
        c1, c2 = st.columns([2, 3])
        with c1:
            fig = go.Figure()
            for i, part in enumerate(('inside', 'outside', 'extra')):
                d = df[df['part'] == part]
                if len(d):
                    fig.add_trace(go.Bar(y=[f"{a}: {b}" for a, b in zip(d['path'], d['layer'])], x=d['R [K/W]'],
                                         orientation='h', name=part, marker=dict(color=SERIES[i], cornerradius=3)))
            fig.update_layout(title="Thermal resistance per layer", xaxis_title="R [K/W]",
                              yaxis=dict(autorange='reversed'))
            show(fig, 80 + 24 * len(df), key=f"{K}|rbar", legend_below=True, info=(
                "Resistance of every layer: blue inside the package, orange outside, green the extra paths. The "
                "layers of one path are in series, so the longest bars set the junction temperature."))
        with c2:
            table(df, hide_index=True, height=60 + 35 * len(df))
    with tabs[3]:
        fig = go.Figure()
        for i, (k, pr) in enumerate(res['profile'].items()):
            sgn = -1 if k == 'main' else 1
            z = np.array(pr['z [mm]']) * sgn
            fig.add_trace(go.Scatter(x=np.r_[z, z[-1]], y=np.r_[pr['T [°C]'], Tc], mode='lines+markers',
                                     name='cooled side' if k == 'main' else 'second side',
                                     line=dict(color=SERIES[i], width=2), text=pr['interface'] + ['coolant'],
                                     hovertemplate="%{text}<br>z = %{x:.3f} mm<br>T = %{y:.1f} °C<extra></extra>"))
        fig.update_layout(title=f"Steady temperature at the layer interfaces (P = {P:g} W)",
                          xaxis_title="z from the junction [mm] (cooled side < 0)", yaxis_title="T [°C]")
        show(fig, 340, key=f"{K}|prof", info=(
            "Temperature at every interface for the steady power P: the drop over a layer is the heat through it × "
            "its resistance. With a datasheet Z_th,jc the inside is one step from the junction to the case. The last "
            "step is the cooling to the coolant."))
    with tabs[4]:
        cm.equations([
            ("Layer resistance and capacity with heat spreading",
             [r"A(z)=\big(w_0+2z\tan\theta\big)\big(l_0+2z\tan\theta\big)",
              r"R_i=\int_0^{t_i}\frac{dz}{k_i\,A(z)},\qquad C_i=\rho_i c_{p,i}\int_0^{t_i}A(z)\,dz"],
             "The heated area grows from the footprint of the layer above with the spreading angle θ, limited by the "
             "footprint of the layer."),
            ("Cooling of the last layer (Lee et al.)",
             [r"R=\frac{\psi}{\sqrt{\pi}\,k\,a}+\frac{t}{kA_p}+\frac{1}{hA_p}",
              r"\psi=\frac{\varepsilon\tau}{\sqrt{\pi}}+\tfrac12(1-\varepsilon)^{3/2}\Phi_c,\quad "
              r"\Phi_c=\frac{\tanh(\lambda_c\tau)+\lambda_c/Bi}{1+\lambda_c/Bi\,\tanh(\lambda_c\tau)}"],
             "Spreading in a plate heated by a smaller source and cooled by h on its full area A_p."),
            ("Inside: datasheet Foster network → Cauer ladder",
             [r"Z_{th,jc}(s)=\sum_i\frac{R_i}{1+s\tau_i}=\cfrac{1}{sC_1+\cfrac{1}{R_1+\cfrac{1}{sC_2+\dots}}}"],
             "A Foster network is a curve fit, its nodes are not physical; only the equivalent Cauer ladder (Lanczos "
             "tridiagonalisation, exact) can be connected in series with the outside layers."),
            ("Whole stack", [r"\frac{1}{R_{th,ja}}=\sum_{paths}\frac{1}{R_{jc}+R_{ca}},\qquad "
                             r"Z_{th,ja}(t)=\sum_i R_i\left(1-e^{-t/\tau_i}\right),\ \tau_i=1/\lambda_i"],
             "The paths (cooled side, second side, housing, pins) are in parallel. The eigenvalues λ of the network "
             "give the exact Foster network of the junction, Σ R_i = R_th,ja."),
        ], [('t_i, k_i', "thickness and thermal conductivity of layer i", 'm, W/(m K)'),
            ('ρ_i, c_p,i', "density and specific heat", 'kg/m³, J/(kg K)'),
            ('A(z), w_0, l_0', "heated area at depth z, its width and length at the top of the layer", 'm²'),
            ('θ', "spreading angle", '°'), ('h', "heat transfer coefficient to the coolant", 'W/(m² K)'),
            ('R_i, C_i, τ_i', "Foster terms: resistance, capacity, time constant", 'K/W, J/K, s'),
            ('R_jc, R_ca', "junction → case (inside), case → coolant (outside)", 'K/W'),
            ('a, b, A_p', "radii of the heat source and the plate (equal-area circles), plate area", 'm, m²'),
            ('ε, τ, Bi, λ_c', "a/b, t/b, h b/k, π + 1/(√π ε) (Lee et al.)", '-'),
            ('Z_th,jc, Z_th,ja', 'thermal impedance from the junction to the case and to the coolant', 'K/W'),
            ('s', 'Laplace variable', '1/s'),
            ('ψ, Φ_c', 'spreading resistance without unit, effect of plate thickness and cooling', '–')], expanded=True)
        mats = pd.DataFrame([{'material': k, 'k [W/mK]': v[0], 'ρ [kg/m³]': v[1], 'c_p [J/kgK]': v[2],
                              'group': v[3], 'note': v[4]} for k, v in td.MATERIALS.items()])
        st.markdown("**Material library** (TIM, pad and potting values are estimates — use your datasheet)")
        table(mats, hide_index=True, column_config={'note': st.column_config.TextColumn(width='large')})
        st.caption(f"Effective k of the default via field (0.3 mm drill, 1 mm pitch, 25 µm plating, unfilled): "
                   f"{td.via_k(1.0, 0.3, 25):.2f} W/(m K).")
        cm.refs(td.MATERIAL_REFS + td.PACKAGE_REFS + ['Gerstenmaier2007'])

    # ==============================================================================
    # Interpretation
    # ==============================================================================
    lay = [(r['layer'], r['R [K/W]'], r['role'], 'inside') for r in sm['inner']] + \
          [(r['layer'], r['R [K/W]'], r['role'], 'outside') for r in sm['outer']]
    worst = max(lay, key=lambda x: x[1]) if lay else None
    R_main = sm['R']
    s_in = sm['R_jc'] / R_main
    p1 = (f"With {P:g} W the junction of the {pk_name} reaches {res['Tj']:.1f} °C, i.e. {res['Tj'] - Tc:.1f} K above "
          f"the coolant at {Tc:g} °C. The thermal resistance from the junction to the coolant is "
          f"{res['R_ja']:.3g} K/W, of which {sm['R_jc']:.3g} K/W ({100 * s_in:.0f} %) lie inside the package and "
          f"{sm['R_ca']:.3g} K/W ({100 * (1 - s_in):.0f} %) outside. The case, i.e. the cooling area of the package, "
          f"runs at {res['profile']['main']['T_case']:.1f} °C.")
    if s_in < 0.3:
        p2 = ("The outside stack dominates: the package itself is not the bottleneck, and the junction temperature "
              "is set by the interface materials, the board and the cooling. A better TIM, a thinner insulation or a "
              "larger cooled area pays off more than a better package.")
    elif s_in > 0.6:
        p2 = ("The inside of the package dominates: the outside stack is already good, and further improvements of "
              "the cooling have little effect. A package with a lower R_th,jc (sintered attach, better substrate, "
              "larger chip) is the lever.")
    else:
        p2 = "Inside and outside contribute similarly, so both the package and the outside stack matter."
    if worst:
        p2 += (f" The largest single resistance is the layer '{worst[0]}' ({worst[3]}, {worst[1]:.3g} K/W, "
               f"{100 * worst[1] / R_main:.0f} % of the cooled side).")
    sh = res['share']
    p3 = ""
    if len(sh) > 1:
        p3 = ("The heat splits over the paths as follows: " + ", ".join(
            f"{'cooled side' if k == 'main' else 'second side' if k == 'second' else k} {100 * v:.0f} %"
            for k, v in sh.items()) + ". ")
        if any(k not in ('main', 'second') and v < 0.05 for k, v in sh.items()):
            p3 += ("It should be noted that the extra paths through the housing or the pins carry only a few percent: "
                   "they matter for small SMD parts without a heat sink, but not for a cooled power part. ")
    p3 += (f"Thermally, the stack settles after about {fmt(3 * tau_eq)} s (three mean time constants). Power pulses "
           f"shorter than {fmt(f['tau'][0])} s only heat the chip and its attach; such pulses are covered by the "
           f"datasheet Z_th,jc alone, whereas load changes in the range of seconds to minutes also heat the outside "
           f"stack.")
    cm.interpret([p1, p2, p3])
    return res


#######################################################################################################################
# Transient junction temperature
#######################################################################################################################
def transient():
    cm.question("How does the junction temperature follow a power profile (step, pulse train, own profile), and how "
                "large are the temperature swings that drive the lifetime?",
                "Uses the Foster network of the stack designer (tab 'Stack designer').")
    res = st.session_state.get(f"{K}|res")
    if res is None:
        st.info("Open the tab 'Stack designer' first: its Foster network is used here.")
        return
    f = res['fit']
    c = st.columns(5)
    kind = c[0].selectbox("Power profile", ['Pulse train', 'Step', 'Own CSV (t [s], P [W])'], key=f"{K}|tr|k",
                          help=tip("Power profile"))
    P = cm.num(c[1], "Power in the pulse [W]", 50.0, "tr|P", min_value=0.0, help=tip("Power in the pulse [W]"))
    ton = cm.num(c[2], "On-time t_on [s]", 2.0, "tr|on", min_value=1e-6, help=tip("On-time t_on [s]"))
    per = cm.num(c[3], "Period [s]", 6.0, "tr|per", min_value=1e-6, help=tip("Period [s]"))
    Tc = cm.chain().get('thermal', {}).get('T_cool', 40.0)                     # coolant of the stack designer
    tmax = max(10 * per, 5 * float(np.max(f['tau'])))
    t = np.linspace(0, tmax, 4000)
    if kind == 'Step':
        Pt = np.full_like(t, P)
    elif kind == 'Pulse train':
        Pt = np.where((t % per) < ton, P, 0.0)
    else:
        up = c[4].file_uploader("CSV", type=['csv'], key=f"{K}|tr|up", label_visibility='collapsed')
        if up is None:
            st.info("Upload a CSV with the columns t [s] and P [W].")
            return
        d = pd.read_csv(up)
        t, Pt = d.iloc[:, 0].to_numpy(float), d.iloc[:, 1].to_numpy(float)
    dT = ts.response(t, Pt, f['R'], f['tau'])
    Tj = Tc + dT
    last = t >= t[-1] - per if kind == 'Pulse train' else t >= 0
    Tmax, Tmin = float(Tj[last].max()), float(Tj[last].min())
    cm.tiles([("T_j,max", f"{Tmax:.1f} °C"), ("T_j,min (periodic)", f"{Tmin:.1f} °C"),
              ("ΔT_j swing", f"{Tmax - Tmin:.1f} K", "Swing of the junction temperature in the settled pulse train: "
                                                    "the ΔT_j of the power cycling models (LESIT, CIPS08)."),
              ("Mean T_j", f"{float(np.mean(Tj[last])):.1f} °C")])
    s = max(1, len(t) // 3000)
    fig = go.Figure([line(t[::s], Tj[::s], 'T_j', 1)])
    fig.add_trace(go.Scatter(x=t[::s], y=Pt[::s], name='P', yaxis='y2', line=dict(color=MUTED, width=1, shape='hv')))
    fig.update_layout(title="Junction temperature for the power profile", xaxis_title="t [s]",
                      yaxis_title="T_j [°C]", yaxis2=dict(title="P [W]", overlaying='y', side='right',
                                                          showgrid=False), hovermode='x unified')
    show(fig, 360, key=f"{K}|tr", info=(
        "Junction temperature (orange) computed with the Foster network of the stack for the power profile (grey, "
        "right axis). Each Foster term heats up and cools down with its time constant; short pulses only lift the "
        "fast terms (die, attach), long ones the whole stack."))
    cm.chain()['swing'] = {'dTj': Tmax - Tmin, 'Tjmin': Tmin, 'Tjmax': Tmax, 'ton': ton}
    cm.interpret([
        f"For the chosen profile the junction swings by {Tmax - Tmin:.1f} K between {Tmin:.1f} °C and {Tmax:.1f} °C "
        f"once the pulse train has settled. This swing ΔT_j, together with T_j,min and the on-time t_on = {ton:g} s, "
        f"is the load of the power cycling models (LESIT, CIPS08).",
        f"A longer on-time at the same power heats more of the slow Foster terms (substrate, baseplate, cooler) and "
        f"therefore increases ΔT_j, whereas pulses much shorter than the smallest time constant ({fmt(f['tau'][0])} s) "
        f"are filtered by the chip and hardly change its temperature. It should be noted that the swing, not the "
        f"mean temperature, drives bond wire and solder fatigue.",
    ])


#######################################################################################################################
# Die attach & voids
#######################################################################################################################
def die_attach():
    cm.question("How much do voids in the die attach raise the junction temperature — on average and locally above "
                "the largest void — and does a part pass the X-ray void limits?",
                "Voids take away a part of the attach area (average effect, 1D). A single large void is worse: the "
                "heat above it must flow sideways through the thin die, which makes a local hot spot. Power cycling "
                "grows cracks and voids, which is why R_th / Z_th is the end-of-life criterion of power cycling tests.")
    cm.section(1, "Die and attach layer")
    with cm.group():
        c = st.columns(5)
        a = cm.num(c[0], "Die edge a [mm]", 10.0, "da|a", min_value=0.1, help=tip("Die edge a [mm]"))
        tdie = cm.num(c[1], "Die thickness t_d [µm]", 120.0, "da|td", min_value=10.0,
                    help=tip("Die thickness t_d [µm]"))
        kd = cm.num(c[2], "Die conductivity k_d [W/(m K)]", 130.0, "da|kd", min_value=1.0,
                    help=tip("Die conductivity k_d [W/(m K)]"))
        mat = c[3].selectbox("Attach material", list(ATTACH_MAT), key=f"{K}|da|mat",
                             help=tip("Attach material"))
        P = cm.num(c[4], "Power per die P [W]", 150.0, "da|P", min_value=0.0, help=tip("Power per die P [W]"))
        k0, rc_a, t0 = ATTACH_MAT[mat]
        c = st.columns(5)
        t = cm.num(c[0], "Attach thickness t [µm]", t0, f"da|t|{mat}", min_value=1.0,
                   help=tip("Attach thickness t [µm]"))
        k = cm.num(c[1], "Attach conductivity k [W/(m K)]", k0, f"da|k|{mat}", min_value=0.01,
                   help=tip("Attach conductivity k [W/(m K)]"))
        v = cm.num(c[2], "Total void fraction φ [%]", 8.0, "da|v", min_value=0.0, max_value=95.0,
                   help=tip("Total void fraction φ [%]")) / 100
        dmax = cm.num(c[3], "Largest void diameter d_max [mm]", 1.5, "da|dmax", min_value=0.0,
                      help=tip("Largest void diameter d_max [mm]"))
        cv = cm.num(c[4], "Spread of the void sizes (CV)", 0.8, "da|cv", min_value=0.05, max_value=3.0,
                    help=tip("Spread of the void sizes (CV)"))
        c = st.columns(3)
        lim_t = cm.num(c[0], "X-ray limit total [%]", 10.0, "da|lt", min_value=0.0,
                       help=tip("X-ray limit total [%]")) / 100
        lim_s = cm.num(c[1], "X-ray limit single void [% of die]", 2.0, "da|ls", min_value=0.0,
                       help=tip("X-ray limit single void [% of die]")) / 100
    A = (a * 1e-3) ** 2
    R0 = t * 1e-6 / (k * A)
    Rv = R0 / (1 - v)
    q = P / A
    r_v = dmax * 1e-3 / 2
    dT_spot = float(hc.void_spot(q, r_v, kd, tdie * 1e-6))
    s_single = np.pi * r_v ** 2 / A
    ok_t, ok_s = v <= lim_t, s_single <= lim_s

    # ------------------------------------------
    # Void population (lognormal diameters scaled to the total fraction, largest = d_max)
    # ------------------------------------------
    rng = np.random.default_rng(3)
    sl = np.sqrt(np.log1p(cv ** 2))
    d = np.sort(rng.lognormal(0, sl, 400))[::-1]
    d = d / d[0] * max(dmax, 1e-6)
    area = np.cumsum(np.pi * d ** 2 / 4) * 1e-6
    nv = int(np.clip(np.searchsorted(area, v * A) + 1, 1, len(d))) if v > 0 else 0
    d = d[:nv]
    xy = rng.uniform(-a / 2, a / 2, (nv, 2))
    xy = np.clip(xy, -a / 2 + d[:, None] / 2, a / 2 - d[:, None] / 2) if nv else xy
    spots = hc.void_spot(q, d * 1e-3 / 2, kd, tdie * 1e-6) if nv else np.array([0.0])

    cm.section(None, "Result")
    cm.tiles([("R attach without voids", f"{1e3 * R0:.2f} mK/W"),
              ("R attach with voids", f"{1e3 * Rv:.2f} mK/W", f"+{100 * (Rv / R0 - 1):.0f} % → +{P * (Rv - R0):.2f} K "
                                                              f"average T_j at {P:g} W"),
              ("Hot spot above the largest void", f"+{dT_spot:.1f} K", "q'' r_v²/(4 k_d t_d): local rise of the die "
                                                                      "above a void of diameter d_max"),
              ("X-ray check", ("pass" if ok_t and ok_s else "fail"),
               f"total {100 * v:.1f} % vs {100 * lim_t:g} % · single {100 * s_single:.1f} % vs {100 * lim_s:g} %")])
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_shape(type='rect', x0=-a / 2, y0=-a / 2, x1=a / 2, y1=a / 2, line=dict(color=INK2),
                      fillcolor=_rgba(SERIES[0], 0.12))
        for (x, y), dd, s in zip(xy, d, spots):
            col = STATUS['critical'] if s > 0.5 * max(dT_spot, 1e-9) else STATUS['warning'] if s > 0.1 * dT_spot \
                else MUTED
            fig.add_shape(type='circle', x0=x - dd / 2, x1=x + dd / 2, y0=y - dd / 2, y1=y + dd / 2,
                          line=dict(color=col, width=1), fillcolor=_rgba(col, 0.5))
        fig.add_trace(go.Scatter(x=xy[:, 0] if nv else [], y=xy[:, 1] if nv else [], mode='markers',
                                 marker=dict(size=1, color='rgba(0,0,0,0)'), showlegend=False,
                                 text=[f"d = {dd:.2f} mm, hot spot +{s:.2f} K" for dd, s in zip(d, spots)],
                                 hoverinfo='text'))
        fig.update_layout(title=f"X-ray view: {nv} voids, φ = {100 * v:.1f} %",
                          xaxis=dict(title='x [mm]', range=[-a / 2 * 1.05, a / 2 * 1.05], scaleanchor='y'),
                          yaxis=dict(title='y [mm]', range=[-a / 2 * 1.05, a / 2 * 1.05]))
        show(fig, 360, key=f"{K}|da|xray", info="A drawn void population with the given total fraction, the largest "
             "void d_max and the size spread (positions random). Colour: hot spot of the void — red > 50 % of the "
             "largest, orange > 10 %, grey small. A few large voids hurt much more than many small ones of the same "
             "total area, because the hot spot grows with d².")
    with c2:
        dd = np.linspace(0, max(3 * dmax, 1.0), 200)
        fig = go.Figure([line(dd, hc.void_spot(q, dd * 1e-3 / 2, kd, tdie * 1e-6), f"die {tdie:g} µm", 0),
                         line(dd, hc.void_spot(q, dd * 1e-3 / 2, kd, 2 * tdie * 1e-6), f"die {2 * tdie:g} µm", 1,
                              dash='dot')])
        d_lim = 2 * np.sqrt(lim_s * A / np.pi) * 1e3
        fig.add_vline(x=d_lim, line=dict(color=STATUS['warning'], dash='dash'), annotation_text='single-void limit')
        fig.add_vline(x=dmax, line=dict(color=MUTED, dash='dot'), annotation_text='d_max')
        fig.update_layout(title="Hot spot over the void diameter", xaxis_title="void diameter d [mm]",
                          yaxis_title="local ΔT above the void [K]", hovermode='x unified')
        show(fig, 360, key=f"{K}|da|spot", info="Local temperature rise of the die above a single void: the heat "
             "over the void flows sideways through the die. It grows with d² and falls with the die thickness — "
             "thin dies (IGBT) are more sensitive than thick SiC dies of the same area. The dashed line is the "
             "diameter allowed by the single-void X-ray limit.")

    # ------------------------------------------
    # Z_th of die + attach
    # ------------------------------------------
    cm.section(2, "Effect on Z_th(t)", "Die and attach as two Foster terms; voids raise the attach term. Power cycling "
                                       "and the production test read ΔZ_th at a short heating time.")
    tz = np.geomspace(1e-5, 10, 300)
    Rn, tn = hc.die_foster(A, tdie * 1e-6, kd, 1.63e6, t * 1e-6, k, rc_a, 0.0)
    Ra, ta = hc.die_foster(A, tdie * 1e-6, kd, 1.63e6, t * 1e-6, k, rc_a, v)
    Zn, Za = hc.foster_Z(Rn, tn, tz), hc.foster_Z(Ra, ta, tz)
    fig = go.Figure([line(tz, 1e3 * Zn, "no voids", 0), line(tz, 1e3 * Za, f"φ = {100 * v:.1f} %", 3),
                     go.Scatter(x=tz, y=1e3 * (Za - Zn), name='ΔZ_th', yaxis='y2',
                                line=dict(color=MUTED, dash='dot'))])
    fig.update_layout(title="Z_th of die and attach", xaxis=dict(type='log', title='heating time t [s]'),
                      yaxis_title='Z_th [mK/W]', yaxis2=dict(title='ΔZ_th [mK/W]', overlaying='y', side='right',
                                                              showgrid=False), hovermode='x unified')
    show(fig, 320, key=f"{K}|da|zth", info="Thermal impedance of die + attach (the rest of the stack adds on top). "
         f"Below ≈ {fmt(tn[0])} s only the die heats and voids do not show; after ≈ {fmt(3 * tn[1])} s the attach is "
         "fully heated and ΔZ_th reaches its final value. A production test with a heating pulse in between "
         "detects voids; a datasheet R_th alone hides them.")
    cm.equations([("Average (1D)", r"R=\frac{t}{k\,A},\qquad R_{void}=\frac{t}{k\,A\,(1-\varphi)}",
                   "Voids evenly spread; the heat has only the area A(1 − φ)."),
                  ("Hot spot above a void", r"\Delta T_{spot}=\frac{q''\,r_v^2}{4\,k_d\,t_d},\qquad q''=\frac{P}{A}",
                   "The heat over the void flows sideways through the die (disc with uniform heating, adiabatic "
                   "below); an upper estimate, the attach around the void helps a little."),
                  ("Z_th of a layer", r"Z(t)=R\left(1-e^{-t/\tau}\right),\quad \tau=\frac{4}{\pi^2}\,R\,C,\quad "
                                      r"C=\rho c\,t\,A", "First eigenvalue of a slab heated on one face.")],
                 [('t, k', "thickness and conductivity of the attach", 'm, W/(m K)'),
                  ('t_d, k_d', "thickness and conductivity of the die", 'm, W/(m K)'),
                  ('A', "die area a²", 'm²'), ('φ', "total void fraction of the area", '-'),
                  ('r_v', "radius of a void (d/2)", 'm'), ('q″', "heat flux through the die P/A", 'W/m²'),
                  ('ρc', "volumetric heat capacity", 'J/(m³ K)'),
                  ('R, C, τ', "resistance, capacitance and time constant of a layer", 'K/W, J/K, s'),
                  ('P', 'loss of the chip', 'W'),
                  ('ΔT_spot', 'extra temperature above the void', 'K'),
                  ('Z(t)', 'thermal impedance of one layer', 'K/W')])
    cm.interpret([
        f"Spread over the die, {100 * v:.1f} % voids raise the attach resistance from {1e3 * R0:.2f} to "
        f"{1e3 * Rv:.2f} mK/W, i.e. only +{P * (Rv - R0):.2f} K at {P:g} W. The largest void of {dmax:g} mm is "
        f"what matters: the die above it runs {dT_spot:.1f} K hotter than its surroundings.",
        ("The part passes both X-ray limits." if ok_t and ok_s else
         "The part fails the X-ray check: " + " and ".join(x for x, ok in (("the total void fraction", ok_t),
                                                                          ("the largest single void", ok_s))
                                                         if not ok) + " is above the limit.") +
        " The single-void limit is the more important one for power dies, because the hot spot grows with d².",
        "Power cycling grows cracks from the die corners and lets voids coalesce; R_th rises until the end-of-life "
        "criterion (+20 %). The start value set by the production voids decides how much of this margin is left.",
    ])
    cm.refs(['Wintrich2015', 'AQG324', 'JESD51-14', 'Incropera2007'])


#######################################################################################################################
# Page
#######################################################################################################################
def page():
    cm.page_head("Thermal stack", "Thermal resistance and junction temperature from the chip to the coolant.")
    tabs = cm.tabs(["Stack designer", "Transient T_j", "Die attach & voids"])
    with tabs[0]:
        stack_designer()
    with tabs[1]:
        transient()
    with tabs[2]:
        die_attach()
