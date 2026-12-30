#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        GUI
# File:         theory_lumped.py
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
Theory views of the lumped models: RC (Foster network fitted with the toolkit's robust fit fitFoster and simulated
with simFoster), SS (state space identified with fitN4sid from a known 3-node network) and SF (nodal Foster
model C·dT/dt = P − G·T with self- and cross-heating). Each view: question, equations with symbols, an explorer on a
known reference system (so the identified model can be compared with the truth) and an interpretation.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.linalg import expm

from gui.core.style import table, show, line, fmt
from gui.views.tools import _common as cm
from gui.views.tools import sketch
from gui.core.terms import tip
from src.py.numeric.simFoster import simFoster
from src.py.numeric.fitFoster import fitFoster
from src.py.numeric.fitN4sid import fitN4sid

#######################################################################################################################
# Settings
#######################################################################################################################
R_TRUE = np.array([0.02, 0.05, 0.08, 0.10])                                      # K/W, reference heat path
TAU_TRUE = np.array([0.01, 0.1, 1.0, 10.0])                                      # s


#######################################################################################################################
# Helpers
#######################################################################################################################
def num(c, label, value, key, **kw):
    """Number input of a theory explorer (key 'th…', not bound to the config)."""
    f = kw.pop('format', '%g')
    cast = int if f == '%d' else float
    kw = {k: cast(v) if k in ('min_value', 'max_value', 'step') else v for k, v in kw.items()}
    return c.number_input(label, value=cast(value), key=key, format=f, **kw)


def intro(text):
    st.caption(text + " The explorer uses a known reference system so that the identified model can be compared "
                      "with the truth; it does not change the configuration.")


def _get(cfg, *path, default=None):
    d = cfg
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return default if d is None else d


#######################################################################################################################
# RC
#######################################################################################################################
@st.cache_data(show_spinner=False)
def _rc_fit(kind, noise, Kmax):
    Ts, tEnd = 0.005, 40.0
    t = np.arange(0, tEnd, Ts)
    P = np.full(len(t), 10.0) if kind == 'step' else np.where((t % 8.0) < 4.0, 10.0, 0.0)
    T, _ = simFoster(R_TRUE, TAU_TRUE, P, Ts)
    Tm = T + np.random.default_rng(42).normal(0, noise, len(t))
    out = {}
    prof = [{'t': t, 'P': P[:, None], 'y': Tm}]
    for K in range(1, Kmax + 1):
        fit = fitFoster(prof, K, {'neg': 0, 'wLog': 2, 'nStart': 2})
        R, tau = fit['R'][0], fit['tau'][0]
        Tf, _ = simFoster(R, tau, P, Ts)
        out[K] = {'R': R, 'tau': tau, 'T': Tf, 'rmse': float(np.sqrt(np.mean((Tf - T) ** 2)))}
    return t, P, T, Tm, out


def theory_rc(cfg):
    intro("RC mode: a Foster network of K parallel RC pairs in series is fitted to the measured temperature rise.")
    cm.question("How many RC pairs does the heat path need, and what do the fitted R_i and τ_i mean?")
    sketch.show(sketch.heat_path(int(_get(cfg, 'Mdl', 'rc', 'K', default=4))))
    cm.equations([
        ("Foster network", r"Z_{th}(t) = \sum_{k=1}^{K} R_k\left(1 - e^{-t/\tau_k}\right),\quad \tau_k = R_k C_k",
         "Thermal impedance: temperature rise per watt after a loss step."),
        ("Response to any loss profile on any time grid (simFoster)",
         r"T_k(i) = e^{-\Delta t_i/\tau_k}\,T_k(i-1) + R_k\left(1 - e^{-\Delta t_i/\tau_k}\right)P(i-1),\quad "
         r"T(i) = T_{ref}(i) + \sum_k T_k(i)",
         "Exact update of every RC pair for losses held over the step Δt_i = t(i) − t(i−1): works on uniform, "
         "log-spaced and irregular grids."),
        ("Robust fit (rcFit, legacy = 0)", r"\min_{\tau_1<\dots<\tau_K}\;\min_{R}\; \sum_i w_i\left("
                                           r"\sum_k R_k h_k(t_i;\tau_k) - \Delta T_{meas}(i)\right)^2,\quad "
                                           r"w_i \propto \Delta \ln t_i",
         "For fixed τ the response is linear in R (h_k = response of pair k with R_k = 1), so R is solved exactly "
         "(R ≥ 0, or signed if you allow negative resistances) and only the ordered τ are searched (start values from the "
         "time-constant spectrum, nStart starts). The log-time weight gives every decade of time the same share."),
        ("Zth matrix (losses: all to all)", r"\Delta T_j(t) = \sum_i Z_{th,ji} * P_i,\quad "
                                       r"Z_{th,ji}(t) = \sum_k R_{jik}\left(1 - e^{-t/\tau_{jik}}\right)",
         "Self- (i = j) and cross-heating (i ≠ j) of several sources; *One to one* fits only the pairs P_j → T_j."),
        ("Resistance that depends on operation",
         r"R_k(x) = R_{k0}\,f_1(x_1;b_1)\,f_2(x_2;b_2),\quad f = 1 + b(x - x_0)"
                                         r"\;|\;(x/x_0)^b\;|\;1 + b_1(x-x_0) + b_2(x-x_0)^2,\quad "
                                         r"C_k = \tau_{k0}/R_{k0}",
         "Only the chosen pairs follow the operating parameters x (one or two, e.g. volume flow and "
         "temperature, Setup › Data › Dependence variables); one law per variable, the "
         "factors are multiplied. C_k stays constant, so τ_k = R_k(x)·C_k changes with x too."),
    ], sym=[('R_k, τ_k, C_k', 'resistance, time constant, capacitance of RC pair k', 'K/W, s, Ws/K'),
            ('K', 'number of RC pairs', '–'), ('Δt_i', 'time step of sample i', 's'),
            ('P, P_i', 'power loss (of source i)', 'W'), ('T_ref', 'reference temperature (e.g. coolant)', '°C'),
            ('h_k', 'temperature rise of pair k with R_k = 1 for the measured losses', 'K·W/K'),
            ('w_i', 'weight of sample i', '–'),
            ('Z_th,ji', 'impedance from the losses of source i to temperature j', 'K/W'),
            ('x, x_0, b', 'operating parameter, its mean in the training data, law coefficient(s)', 'unit of x, –'),
            ('f, f₁, f₂', 'factor of the resistance for the operating parameter x (linear, power or quadratic)', '–')],
                 expanded=True)

    cm.section(None, "Explorer: fit a Foster network to a known heat path")
    c = st.columns(3)
    kind = c[0].segmented_control("Loss profile", ['step', 'pulses'], default='step', key='thRC|kind',
                                  help=tip("Loss profile")) or 'step'
    noise = num(c[1], "Measurement noise σ (K)", 0.02, 'thRC|noise', min_value=0.0, max_value=1.0, step=0.01)
    K = c[2].slider("RC pairs K", 1, 6, int(min(max(_get(cfg, 'Mdl', 'rc', 'K', default=3), 1), 6)), key='thRC|K',
                    help=tip("RC pairs K"))
    with st.spinner("Fitting K = 1 … 6 …"):
        t, P, T, Tm, fits = _rc_fit(kind, float(noise), 6)
    f = fits[K]
    cm.tiles([("R_th fitted", f"{fmt(f['R'].sum())} K/W", f"true {fmt(R_TRUE.sum())} K/W"),
              ("RMSE of the fit", f"{fmt(f['rmse'])} K", f"noise σ = {fmt(noise)} K"),
              ("Slowest τ", f"{fmt(f['tau'].max())} s", f"true {fmt(TAU_TRUE.max())} s")])
    tabs = cm.tabs(["Z_th(t)", "Temperature", "Error over K", "Parameters"])
    tt = np.logspace(-3, 2, 300)
    zt = np.sum(R_TRUE[None, :] * (1 - np.exp(-tt[:, None] / TAU_TRUE[None, :])), axis=1)
    zf = np.sum(f['R'][None, :] * (1 - np.exp(-tt[:, None] / f['tau'][None, :])), axis=1)
    with tabs[0]:
        fig = go.Figure([line(tt, zt, 'true (4 RC pairs)', 0, width=3), line(tt, zf, f'fitted, K = {K}', 1,
                                                                              dash='dot')])
        fig.update_layout(xaxis=dict(type='log', title='t (s)'), yaxis_title='Z_th (K/W)')
        show(fig, key='thRC|z')
    with tabs[1]:
        n = slice(0, len(t), max(len(t) // 2000, 1))
        fig = go.Figure([line(t[n], Tm[n], 'measured (with noise)', 0, width=1),
                         line(t[n], f['T'][n], f'Foster K = {K}', 1, dash='dot')])
        fig.update_layout(xaxis_title='t (s)', yaxis_title='ΔT (K)')
        show(fig, key='thRC|T')
    with tabs[2]:
        e = [fits[k]['rmse'] for k in fits]
        fig = go.Figure(line(list(fits), e, 'RMSE vs. truth', 0, mode='lines+markers'))
        fig.update_layout(xaxis_title='RC pairs K', yaxis=dict(type='log', title='RMSE (K)'))
        show(fig, key='thRC|eK')
    with tabs[3]:
        table(pd.DataFrame({'pair': np.arange(1, K + 1), 'R_k (K/W)': f['R'], 'τ_k (s)': f['tau'],
                            'C_k = τ_k/R_k (Ws/K)': f['tau'] / f['R']}), hide_index=True)
    e = [fits[k]['rmse'] for k in fits]
    Kb = int(np.argmin(np.array(e) > 1.2 * min(e)) + 1)
    cm.interpret([
        f"The reference heat path has 4 time constants from {fmt(TAU_TRUE.min())} s to {fmt(TAU_TRUE.max())} s. With "
        f"K = {K} RC pairs the fit reaches an RMSE of {fmt(f['rmse'])} K; from K ≈ {Kb} on, more pairs do not "
        f"improve the fit noticeably (the rest is noise or time constants the profile does not excite).",
        "The total R_th is well determined by any K, the split into pairs is not unique: a Foster network is a fit, "
        "its inner nodes have no physical meaning (see Theory & Tools › Thermal networks for the Cauer form).",
        "A pulse profile excites the fast time constants better than a step; profiles shorter than the slowest τ "
        "cannot identify it. Several sources: pairs or the full Zth matrix; a negative Rth "
        "can describe the delayed rise of a cross-coupling Zth — see the tutorials 'Zth matrix' and 'Negative "
        "Rth'."])
    theory_rc_opts(cfg)


#######################################################################################################################
# RC: Foster options (grid, negative Rth, Zth matrix, dependent Rth)
#######################################################################################################################
R_LOG = np.array([0.05, 0.2, 0.4, 0.8])                                          # K/W, tutorial 'RC over nine decades'
TAU_LOG = np.array([1e-5, 1e-3, 1e-1, 1e2])                                      # s


@st.cache_data(show_spinner=False, max_entries=16)
def _rc_neg(tauA, tauB, K):
    """Cross-coupling Zth with a delayed rise, fitted with R ≥ 0 and with signed R (K pairs)."""
    t = np.r_[0, np.logspace(-2, 3.3, 140)]
    y = 0.6 * (1 - np.exp(-t / tauB)) - 0.6 * (1 - np.exp(-t / tauA)) + 0.3 * (1 - np.exp(-t / (8 * tauB)))
    p = [{'t': t, 'P': np.ones((len(t), 1)), 'y': y}]
    out = {}
    for neg in (0, 1):
        fit = fitFoster(p, int(K), {'neg': neg, 'wLog': 1, 'nStart': 3})
        R, tau = fit['R'][0], fit['tau'][0]
        out[neg] = {'R': R, 'tau': tau, 'z': np.sum(R[None, :] * (1 - np.exp(-t[:, None] / tau[None, :])), axis=1)}
        out[neg]['rmse'] = float(np.sqrt(np.mean((out[neg]['z'] - y) ** 2)))
    return t, y, out


def _rcOpts(cfg):
    """Settings of the Foster options in the current configuration (rows option, value, effect)."""
    from gui.adapter import RUN_SECTION
    from src.py.general.calcDep import LAWS
    rc = _get(cfg, 'Mdl', 'rc', default={}) or {}
    grid = int(_get(cfg, 'Exp', 'gen', 'grid', default=1) or 1)
    var = (_get(cfg, RUN_SECTION, 'dep', default='') or '')
    var = ', '.join(str(v) for v in var) if isinstance(var, (list, tuple)) else str(var).replace(';', ', ')
    laws = [int(v) for v in re.findall(r'[123]', str(rc.get('depLaw', 2) or 2))] or [2]
    neg, mimo, dep = int(rc.get('neg', 0) or 0), int(rc.get('mimo', 1) or 1), int(rc.get('dep', 0) or 0)
    nIn = len(_get(cfg, RUN_SECTION, 'inp', default=[]) or [])
    rows = [
        ("Time grid", "as measured" if grid == 2 else "equal steps",
         "every sample is used where it was measured (log-spaced data keep their µs samples)" if grid == 2 else
         "all profiles are interpolated to the uniform Ts — fast time constants below Ts are lost"),
        ("Negative resistances", "allowed" if neg else "R ≥ 0",
         "R may be negative: better fits of delayed (cross-coupling) responses, but no physical network" if neg else
         "every pair is a physical RC element (convertible to Cauer)"),
        ("Assignment of losses", "all to all" if mimo == 2 else "one to one",
         f"every output from all {nIn} losses (self- and cross-heating)" if mimo == 2 else
         "output j only from loss j (cross-heating ignored)"),
        ("Resistance depends on operation", "on" if dep else "off",
         (f"pairs {rc.get('depIdx', '')} follow x = {var or '— (Setup › Data › Dependence variables)'} with the "
          f"{' × '.join(LAWS.get(v, '?') for v in laws)} law") if dep else "all R and τ are constant"),
        ("Weight of the samples", {0: 'uniform', 1: 'log time'}.get(int(rc.get('wLog', 2) or 2), 'auto'),
         "share of every sample in the fit (log time: every decade of time counts the same)"),
    ]
    return rows, rc, var, neg, mimo, dep, nIn


def theory_rc_opts(cfg):
    from src.py.general.calcDep import depFac, depParse, LAWS
    cm.section(None, "Foster options: what the settings change in the model",
               "The basic network above is extended by five settings. The table shows how they are set in the "
               "current configuration; the tabs explain each one with a picture, the equation and a small example.")
    rows, rc, var, neg, mimo, dep, nIn = _rcOpts(cfg)
    table(pd.DataFrame(rows, columns=['option', 'current setting', 'effect on the model']), hide_index=True,
          column_config={'effect on the model': st.column_config.TextColumn(width='large')})
    tabs = cm.tabs(["Log time grid", "Negative Rth", "Several sources (Zth matrix)", "Dependent Rth (flow, T)"])

    # ==============================================================================
    # Log time grid
    # ==============================================================================
    with tabs[0]:
        st.markdown("**Why a native (log-spaced) time grid?** A Zth measurement from 1 µs to 1000 s spans nine "
                    "decades. Resampling it to one uniform Ts either needs 10⁹ samples or throws away all samples "
                    "below Ts — and with them every time constant shorter than Ts.")
        st.latex(r"T_k(i) = e^{-\Delta t_i/\tau_k}\,T_k(i-1) + R_k\left(1 - e^{-\Delta t_i/\tau_k}\right)P(i-1),"
                 r"\qquad \Delta t_i = t_i - t_{i-1}\ \text{(any spacing)}")
        st.latex(r"w_i \propto \ln t_{i+1} - \ln t_{i-1}\quad\text{(every decade of time has the "
                 r"same weight)}")
        st.caption("The update is exact for losses held constant over each step, whatever Δt_i is, so no resampling "
                   "is needed. The weight w_i stops a long, densely sampled steady state from "
                   "dominating the fit.")
        cm.symbols([('T_k, T', "temperature rise of RC pair k, of all pairs", 'K'), ('R_k, τ_k', "resistance and time constant of RC pair k", 'K/W, s'),
                    ('t_i, Δt_i', "time of sample i, time step before it", 's'), ('P', "losses", 'W'),
                    ('w_i', "weight of sample i in the fit", '–')])
        c = st.columns(2)
        Ts = c[0].select_slider("Uniform Ts of the resampled grid (s)", [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0], 1e-2,
                                key='thRCo|Ts', format_func=lambda v: f"{v:g}",
                                help=tip("Uniform Ts of the resampled grid (s)"))
        ppd = c[1].slider("Native samples per decade", 5, 40, 20, key='thRCo|ppd', help=tip("Native samples per decade"))
        tl = np.logspace(-6, 3, 9 * ppd + 1)
        tu = np.arange(Ts, 1e3 + Ts / 2, Ts) if 1e3 / Ts <= 2e5 else np.logspace(np.log10(Ts), 3, 200)
        zf = np.logspace(-6.5, 3.5, 400)
        z = lambda t: np.sum(R_LOG[None, :] * (1 - np.exp(-t[:, None] / TAU_LOG[None, :])), axis=1)  # noqa: E731
        fig = go.Figure([line(zf, z(zf), 'true Zth (4 pairs)', 0, width=2.5)])
        fig.add_trace(go.Scatter(x=tl, y=z(tl), mode='markers', name=f'native log grid ({len(tl)} samples)',
                                 marker=dict(size=5)))
        su = max(1, len(tu) // 400)
        fig.add_trace(go.Scatter(x=tu[::su], y=z(tu[::su]), mode='markers',
                                 name=f'resampled Ts = {Ts:g} s ({len(tu):,} samples)', marker=dict(size=5,
                                                                                                    symbol='x')))
        for k in TAU_LOG:
            fig.add_vline(x=k, line=dict(dash='dot', width=1, color='grey'))
        fig.update_layout(xaxis=dict(type='log', title='t (s)'), yaxis_title='Zth (K/W)')
        lost = int(np.sum(TAU_LOG < Ts))
        show(fig, key='thRCo|grid', info="**Samples of a log-spaced Zth measurement.** Dotted lines: the true time "
             "constants. The uniform grid has no sample before t = Ts, so the time constants below Ts cannot be "
             "identified.")
        cm.findings([f"With Ts = {Ts:g} s, {lost} of the 4 time constants lie below the first resampled sample "
                     f"and {len(tu):,} samples are needed; the native grid has {len(tl)} samples and covers all "
                     "four." if lost else f"Ts = {Ts:g} s resolves all time constants but needs {len(tu):,} "
                     f"samples instead of {len(tl)}.",
                     "Tutorial 'RC over nine decades' fits exactly this curve both ways."])

    # ==============================================================================
    # Negative Rth
    # ==============================================================================
    with tabs[1]:
        sketch.show(sketch.foster_dep(3, (), var, (1,)),
                    "A pair with a negative R (violet) subtracts a fast rise: together with a positive pair of the "
                    "same size it gives a curve that starts flat — the delayed heating of a neighbouring chip.")
        st.latex(r"Z_{th,21}(t) = R_a\left(1-e^{-t/\tau_a}\right) - R_b\left(1-e^{-t/\tau_b}\right) + \dots,"
                 r"\qquad R_k \in \mathbb{R}")
        st.caption("With R ≥ 0 every Foster curve rises fastest at t = 0. A cross-coupling impedance (heat of chip 1 "
                   "measured at chip 2) rises only after the heat has crossed the substrate: its slope is zero at "
                   "t = 0. Only a negative pair can cancel the initial slope. The fit solves R by bounded least "
                   "squares (|R| ≤ 10·ΣR) instead of NNLS.")
        cm.symbols([('Z_th,21', "thermal impedance: temperature of chip 2 for 1 W in chip 1", 'K/W'),
                    ('R_a, τ_a', "positive pair: the heat that arrives in the end", 'K/W, s'),
                    ('R_b, τ_b', "negative pair: the delay of this heat", 'K/W, s')])
        c = st.columns(3)
        tB = num(c[0], "Delay τ_a of the crossing heat (s)", 5.0, 'thRCo|ta', min_value=0.1, max_value=100.0)
        tA = num(c[1], "Main rise τ_b (s)", 50.0, 'thRCo|tb', min_value=1.0, max_value=500.0)
        Kn = c[2].slider("Pairs K", 2, 4, 2, key='thRCo|Kn', help=tip("Pairs K"))
        if tB >= tA:
            st.warning("Choose τ_a < τ_b (the delay is faster than the main rise).")
        else:
            with st.spinner("Fitting with R ≥ 0 and with signed R …"):
                t, y, o = _rc_neg(float(tB), float(tA), int(Kn))
            fig = go.Figure([line(t, y, 'reference Z_th,21', 0, width=2.5),
                             line(t, o[0]['z'], f"R ≥ 0 (RMSE {fmt(o[0]['rmse'])} K/W)", 1, dash='dot'),
                             line(t, o[1]['z'], f"signed R (RMSE {fmt(o[1]['rmse'])} K/W)", 2, dash='dash')])
            fig.update_layout(xaxis=dict(type='log', title='t (s)'), yaxis_title='Z_th,21 (K/W)')
            show(fig, key='thRCo|neg', info="**Cross-coupling impedance with a delayed rise.** The R ≥ 0 fit "
                 "rises too early; the signed fit follows the flat start.")
            table(pd.DataFrame({'pair': np.arange(1, Kn + 1), 'R (R ≥ 0)': o[0]['R'], 'τ (R ≥ 0)': o[0]['tau'],
                                'R (signed)': o[1]['R'], 'τ (signed)': o[1]['tau']}).round(4), hide_index=True)
            cm.findings([f"Signed R lowers the error from {fmt(o[0]['rmse'])} to {fmt(o[1]['rmse'])} K/W with the "
                         f"same K = {Kn}.",
                         "A negative R has no capacitance (C = τ/R < 0): use it to describe Zth, not to build a "
                         "physical or Cauer network. Tutorial 'Negative Rth' compares both on a test profile."])

    # ==============================================================================
    # Zth matrix
    # ==============================================================================
    with tabs[2]:
        n = int(min(max(nIn, 2), 3))
        c = st.columns(2)
        with c[0]:
            sketch.show(sketch.zth_matrix(n, 1))
        with c[1]:
            sketch.show(sketch.zth_matrix(n, 2))
        st.latex(r"\Delta T_j(t) = \sum_{i=1}^{N_{in}} \int_0^t \frac{dZ_{th,ji}}{dt}(t-s)\,P_i(s)\,ds,\qquad "
                 r"Z_{th,ji}(t) = \sum_{k=1}^{K} R_{jik}\left(1 - e^{-t/\tau_{jik}}\right)")
        st.caption("Coupling: temperature j is the sum of the responses to all losses i. *One to one* keeps "
                   "only the diagonal Z_jj — right when the sources are thermally far apart or only one is heated. "
                   "*All to all* fits one Foster network per entry; all R_jik of one output are solved together "
                   "(stacked regressors), the τ of each entry are searched separately. The training profiles must "
                   "heat the sources independently (e.g. one at a time), otherwise the entries cannot be separated.")
        cm.symbols([('ΔT_j', "temperature rise of output j", 'K'), ('P_i', "loss of source i", 'W'), ('N_in', "number of sources", '–'),
                    ('Z_th,ji', "thermal impedance from source i to temperature j", 'K/W'),
                    ('R_jik, τ_jik', "resistance and time constant of RC pair k in this entry", 'K/W, s'),
                    ('K', "number of RC pairs", '–'), ('s', "earlier time at which the heat enters", 's')])
        cm.findings([f"Current configuration: {nIn} input(s), mimo = {mimo} → "
                     + (f"{nIn}×{nIn} = {nIn * nIn} Foster networks (self- and cross-heating)." if mimo == 2 else
                        f"{nIn} Foster network(s), one per pair P_j → T_j."),
                     "Tutorial 'Zth matrix of three chips' shows the error of the pair model when the chips heat "
                     "each other."])

    # ==============================================================================
    # Dependent Rth
    # ==============================================================================
    with tabs[3]:
        K = int(rc.get('K', 3) or 3)
        try:
            idx = depParse(rc.get('depIdx', K), K)
        except Exception:
            idx = [K - 1]
        sketch.show(sketch.foster_dep(min(K, 6), idx, var if var else 'Vdot'),
                    f"Pairs {', '.join(str(k + 1) for k in idx)} follow the dependence variable x = "
                    f"{var or 'Vdot (example; set Setup › Data › Dependence variable)'}"
                    + ("" if dep else " — currently switched off") + ".")
        st.latex(r"R_k(x) = R_{k0}\,f(x;b),\qquad C_k = \frac{\tau_{k0}}{R_{k0}}\ \text{const.},\qquad "
                 r"\tau_k(x) = R_k(x)\,C_k")
        st.latex(r"f = \underbrace{1 + b\,(x-x_0)}_{\text{linear}}\;\Big|\;\underbrace{(x/x_0)^b}_{\text{power}}"
                 r"\;\Big|\;\underbrace{1 + b_1(x-x_0) + b_2(x-x_0)^2}_{\text{quadratic}},\qquad x_0 = "
                 r"\overline{x}_{\text{training}}")
        st.caption("Only the selected pairs change, e.g. the heat sink → coolant pair with the volume flow: forced "
                   "convection gives R ∝ V̇^−0.8 (power law, b ≈ −0.8). The capacitance (thermal mass) does not "
                   "depend on the flow, so the time constant of the pair changes with R. x is always a measured "
                   "data column (flow, coolant or reference temperature), so the fit needs no iteration; x may "
                   "change within a profile and the network is updated every step.")
        st.latex(r"\text{two variables:}\quad R_k(x_1, x_2) = R_{k0}\,f_1(x_1; b_1)\,f_2(x_2; b_2),\qquad "
                 r"\text{e.g. } \mathrm{Nu} \propto \mathrm{Re}^{0.8}\,\mathrm{Pr}^{0.4}:\ "
                 r"R \propto \dot V^{-0.8}\cdot(1 + b_2\,(T_c - T_{c0}))")
        st.caption("With two dependence variables (Setup › Data › Dependence variables, e.g. Vdot and Tc1) every "
                   "variable gets its own law (2;1: power law of the flow, linear law of the "
                   "temperature) and the two factors are multiplied — the flow acts through the Reynolds number, the "
                   "temperature through the fluid properties (viscosity, conductivity). Both laws can only be "
                   "separated if the training profiles vary the two variables independently: if flow and "
                   "temperature always rise together the fit cannot tell b₁ from b₂, warns, and keeps R constant "
                   "(b = 0).")
        cm.symbols([('x, x_1, x_2', "operating parameters: data columns such as flow and coolant temperature", 'column'),
                    ('x_0', "average of x in the training data", 'as x'),
                    ('R_k(x), R_k0', "resistance of pair k at x and at x_0", 'K/W'),
                    ('C_k, τ_k, τ_k0', "capacitance and time constants of pair k", 'Ws/K, s'),
                    ('f, f_1, f_2', "factor of the resistance", '–'), ('b, b_1, b_2', "strength of the effect", '1/x or –'),
                    ('Nu, Re, Pr', "Nusselt, Reynolds and Prandtl number of the coolant", '–'),
                    ('V̇, T_c', "volume flow and temperature of the coolant", 'l/min, °C')])
        cc = st.columns([1, 2])
        bT = num(cc[0], "b₂ of the coolant temperature (1/K)", -0.006, 'thRCo|bT', min_value=-0.05, max_value=0.05,
                 step=0.001, format="%.3f")
        xv = np.linspace(1.0, 10.0, 200)
        fig = go.Figure([line(xv, (xv / 4.0) ** -0.8 * (1 + bT * (tc - 40.0)), f"T_c = {tc:g} °C", n_,
                              dash=['dash', None, 'dot'][n_]) for n_, tc in enumerate((25.0, 40.0, 55.0))])
        fig.add_vline(x=4.0, line=dict(dash='dot', color='grey'))
        fig.update_layout(xaxis_title='volume flow x₁ = V̇ (l/min)', yaxis_title='R / R0 (-)')
        with cc[1]:
            show(fig, height=280, key='thRCo|R2', info="**Two variables: R/R0 = (V̇/x₀₁)^−0.8 · (1 + b₂·(T_c − "
                 "x₀₂)).** One curve per coolant temperature T_c (x₀ = 4 l/min, 40 °C). The flow sets the shape "
                 "(power law), the temperature shifts every curve by the same factor — that is what 'separable' "
                 "means. The rest of this tab shows one variable.")
        f25, f55 = 1 + bT * (25.0 - 40.0), 1 + bT * (55.0 - 40.0)
        cc[0].caption(f"At 25 °C R is {100 * (f25 - 1):+.0f} %, at 55 °C {100 * (f55 - 1):+.0f} % of R0 at the same "
                      "flow. Tutorial 'Two operating parameters' (SF) recovers b₁ = −0.80 and b₂ = −0.0062 1/K.")
        c = st.columns(3)
        law0 = ([int(v) for v in re.findall(r'[123]', str(rc.get('depLaw', 2) or 2))] or [2])[0]
        law = c[0].selectbox("Law", [1, 2, 3], index=law0 - 1, format_func=LAWS.get,
                             key='thRCo|law', help=tip("Law"))
        b1 = num(c[1], "b (b₁)", -0.8 if law == 2 else -0.15, f'thRCo|b{law}', min_value=-3.0, max_value=3.0,
                 step=0.05)
        b2 = num(c[2], "b₂ (quadratic)", 0.01, 'thRCo|b2', min_value=-1.0, max_value=1.0, step=0.01) if law == 3 \
            else 0.0
        bb = [b1, b2] if law == 3 else [b1]
        x0 = 4.0
        xs = np.linspace(1.0, 10.0, 200)
        Rk, Tk = R_TRUE * 10, TAU_TRUE * 10
        kd = min(idx[-1] if idx else 3, len(Rk) - 1)
        cc = st.columns(2)
        with cc[0]:
            fig = go.Figure(line(xs, Rk[kd] * depFac(xs, x0, bb, law), f"R{kd + 1}(x)", 0))
            fig.add_vline(x=x0, line=dict(dash='dot', color='grey'))
            fig.update_layout(xaxis_title='x (e.g. volume flow, l/min)', yaxis_title=f'R{kd + 1} (K/W)')
            show(fig, height=300, key='thRCo|Rx', info=f"**R{kd + 1}(x) of the example network.** Dotted: x0 = "
                 f"{x0:g} (mean of x in the training data, R = R0 there).")
        with cc[1]:
            tt = np.logspace(-2, 3, 300)
            fig = go.Figure()
            for n_, xv in enumerate((2.0, 4.0, 8.0)):
                fac = np.ones(len(Rk))
                fac[kd] = float(depFac(np.array([xv]), x0, bb, law)[0])
                R, tau = Rk * fac, Tk * fac
                fig.add_trace(line(tt, np.sum(R[None, :] * (1 - np.exp(-tt[:, None] / tau[None, :])), axis=1),
                                   f"x = {xv:g}", n_))
            fig.update_layout(xaxis=dict(type='log', title='t (s)'), yaxis_title='Zth (K/W)')
            show(fig, height=300, key='thRCo|Zx', info="**Zth at three values of x.** Only the dependent pair "
                 "changes: its height (R) and, through τ = R·C, the time where it rises.")
        f2, f8 = (float(depFac(np.array([v]), x0, bb, law)[0]) for v in (2.0, 8.0))
        cm.findings([f"Example: doubling x from 4 to 8 changes R{kd + 1} by a factor {f8:.2f} "
                     f"({100 * (f8 - 1):+.0f} %), halving it to 2 by {f2:.2f}. The total Rth changes by "
                     f"{fmt(Rk[kd] * (f8 - 1))} K/W.",
                     "To identify b the training profiles must cover different x (e.g. three flows); a single x "
                     "only gives R0. Tutorials 'Rth over the volume flow' (Foster) and 'Cauer network with a "
                     "changing flow' (SF) recover b = −0.8.",
                     "Temperature appears in two places: the losses P(T) (ohmic losses rise "
                     "with T, fixed-point iteration) and the resistances R_k(T_c) of the coolant / reference "
                     "temperature T_c (a data column, e.g. Tc1). The temperature of the node itself is "
                     "not used as x: it would need the iteration inside every step of the fit."])


#######################################################################################################################
# SS
#######################################################################################################################
def _chain(n=3):
    """3-node thermal chain: inputs at node 1 and node 3, outputs T1 and T3, cooling at node 3."""
    Cn = np.array([2.0, 8.0, 40.0])
    g = np.array([0.5, 0.8])
    G = np.zeros((n, n))
    for i, gi in enumerate(g):
        G[i, i] += gi
        G[i + 1, i + 1] += gi
        G[i, i + 1] -= gi
        G[i + 1, i] -= gi
    G[2, 2] += 1.5
    A = -G / Cn[:, None]
    B = np.zeros((n, 2))
    B[0, 0], B[2, 1] = 1 / Cn[0], 1 / Cn[2]
    C = np.zeros((2, n))
    C[0, 0], C[1, 2] = 1.0, 1.0
    return A, B, C


def _disc(A, B, Ts):
    n = len(A)
    M = expm(np.block([[A, B], [np.zeros((B.shape[1], n + B.shape[1]))]]) * Ts)
    return M[0:n, 0:n], M[0:n, n:]


def _simd(A, B, C, u):
    x = np.zeros(len(A))
    y = np.zeros((len(u), C.shape[0]))
    for i in range(len(u)):
        y[i] = C @ x
        x = A @ x + B @ u[i]
    return y


@st.cache_data(show_spinner=False)
def _ss_id(order, noise):
    Ac, Bc, Cc = _chain()
    Ts = 1.0
    Ad, Bd = _disc(Ac, Bc, Ts)
    rng = np.random.default_rng(42)
    u = np.repeat(rng.uniform(0, 10, (60, 2)), 25, axis=0)
    y = _simd(Ad, Bd, Cc, u) + rng.normal(0, noise, (len(u), 2))
    sysA = fitN4sid([u], [y], list(range(1, 7)))
    sys = fitN4sid([u], [y], int(order))
    ut = np.zeros((600, 2))
    ut[50:, 0], ut[300:, 1] = 10.0, 5.0
    return {'Ad': Ad, 'Bd': Bd, 'C': Cc, 'sv': np.asarray(sysA['sv']), 'nAuto': int(sysA['n']), 'sys': sys,
            'ut': ut, 'yt': _simd(Ad, Bd, Cc, ut), 'yp': _simd(sys['A'], sys['B'], sys['C'], ut), 'Ts': Ts}


def theory_ss(cfg):
    intro("SS mode: a linear state-space model of order n is identified from the losses and temperatures (subspace "
          "method N4SID/MOESP, optionally refined by an output-error fit).")
    cm.question("Which model order does the data support, and how do the poles of the identified model relate to "
                "the thermal time constants?")
    cm.equations([
        ("Discrete state space", r"x(k+1) = A\,x(k) + B\,u(k),\qquad y(k) = C\,x(k)",
         "u: losses (all inputs), y: temperatures (all outputs), x: n internal states. Cross-coupling is included."),
        ("Subspace identification", r"Y_f = \Gamma_n X_f + H_n U_f,\quad \Gamma_n = \begin{bmatrix} C \\ CA \\ "
                                    r"\vdots \end{bmatrix},\quad \text{SVD}\Rightarrow n,\;\Gamma_n\Rightarrow A, C",
         "The singular values of the projected Hankel matrix show the order: a gap after σ_n."),
        ("Poles and time constants", r"z_i = \text{eig}(A),\quad \tau_i = -\frac{T_s}{\ln z_i}",
         "A stable thermal model has real poles 0 < z_i < 1."),
    ], sym=[('A, B, C', 'state, input and output matrix', '–'), ('n', 'order of the model', '–'),
            ('Γ_n', 'extended observability matrix', '–'), ('z_i, τ_i', 'discrete poles, time constants', '–, s'),
            ('T_s', 'sampling time', 's'),
            ('x, u, y', 'states, losses (inputs) and temperature rises (outputs)', '–, W, K'),
            ('X_f, U_f, Y_f', 'future states, inputs and outputs, written as block matrices', '–, W, K'),
            ('H_n', 'effect of the future inputs on the future outputs', 'K/W')], expanded=True)
    cm.section(None, "Explorer: identify a 3-node chain (2 heat sources, 2 sensors)")
    c = st.columns(2)
    n = c[0].slider("Model order n", 1, 6, int(min(max(_get(cfg, 'Mdl', 'ss', 'K', default=3), 1), 6)), key='thSS|n',
                    help=tip("Model order n"))
    noise = num(c[1], "Sensor noise σ (K)", 0.05, 'thSS|noise', min_value=0.0, max_value=2.0, step=0.05)
    with st.spinner("Identifying …"):
        r = _ss_id(n, float(noise))
    zt = np.sort(np.linalg.eigvals(r['Ad']).real)
    zp = np.linalg.eigvals(r['sys']['A'])
    err = np.abs(r['yp'] - r['yt'])
    cm.tiles([("Order from the SVD gap", f"{r['nAuto']}", "true order 3"),
              ("Max. error (test steps)", f"{fmt(err.max())} K", f"rise {fmt(r['yt'].max())} K"),
              ("Time constants (true)", ', '.join(fmt(-r['Ts'] / np.log(z)) for z in zt) + " s", None)])
    tabs = cm.tabs(["Singular values", "Poles", "Step test"])
    with tabs[0]:
        sv = r['sv'][0:12]
        fig = go.Figure(go.Bar(x=np.arange(1, len(sv) + 1), y=sv))
        fig.update_layout(xaxis_title='index i', yaxis=dict(type='log', title='singular value σ_i'))
        show(fig, key='thSS|sv')
    with tabs[1]:
        th = np.linspace(0, np.pi / 2, 50)
        fig = go.Figure([line(np.cos(th), np.sin(th), 'unit circle', 6, width=1, dash='dot'),
                         go.Scatter(x=zt, y=0 * zt, mode='markers', name='true', marker=dict(size=12,
                                                                                            symbol='circle-open')),
                         go.Scatter(x=zp.real, y=zp.imag, mode='markers', name=f'identified, n = {n}',
                                    marker=dict(size=9, symbol='x'))])
        fig.update_layout(xaxis_title='Re z', yaxis_title='Im z')
        show(fig, key='thSS|poles')
    with tabs[2]:
        t = np.arange(len(r['ut'])) * r['Ts']
        fig = go.Figure([line(t, r['yt'][:, j], f'true T{2 * j + 1}', j, width=3) for j in range(2)] +
                        [line(t, r['yp'][:, j], f'model T{2 * j + 1}', j, dash='dot') for j in range(2)])
        fig.update_layout(xaxis_title='t (s)', yaxis_title='ΔT (K)')
        show(fig, key='thSS|step')
    cm.interpret([
        f"The singular values drop after index {r['nAuto']}: the data support a model of this order (the reference "
        f"chain has 3 nodes, i.e. 3 time constants). With n = {n} the step test is reproduced with a maximum error "
        f"of {fmt(err.max())} K.",
        "Too small an order merges time constants (the slow tail or the fast rise is missed); too large an order "
        "fits noise and can produce complex or unstable poles. Poles close to 1 are slow modes, poles near 0 fast "
        "ones.",
        "Unlike the RC mode, one state-space model covers all inputs and outputs, so cross-heating (P2 heats T1) is "
        "part of the model."])


#######################################################################################################################
# SF
#######################################################################################################################
@st.cache_data(show_spinner=False, max_entries=16)
def _sf_case(Rj, Rn, Rd, Rhs, exc, K, noise):
    """
    Reference: four chips of a full bridge (2 x 2) on a DBC, each with a 3-stage Cauer ladder (chip, DBC, heat sink);
    junction couplings Rn (neighbours) and Rd (diagonal), heat sink couplings Rhs. Profiles: single-chip steps or a
    full-bridge operation (high side and low side of each leg alternate); the coupled network with K stages is fitted
    (sfFit) to the steps or to the first 70 % of the operation and tested on the rest.
    """
    from src.py.model.SF.sfNet import sfNet
    from src.py.model.SF.sfFit import _fitNet
    M, Nr = 4, 3
    Ts, N = 0.1, 1200
    R = np.tile(np.array([0.25, 0.35, 0.4]) * Rj, (M, 1))
    tau = np.array([0.05, 0.8, 12.0])
    C = tau[None, :] / R
    pair = [(i, j) for i in range(M) for j in range(i + 1, M)]
    diag = {(0, 3), (1, 2)}
    g = []
    for k in range(Nr):
        for i, j in pair:
            if k == 0:
                g.append(1 / (Rd if (i, j) in diag else Rn))
            elif k == Nr - 1:
                g.append(1 / Rhs)
            else:
                g.append(1e-9)
    p = np.log(np.concatenate([R.ravel(), C.ravel(), np.asarray(g)]))
    rng = np.random.default_rng(42)
    t = np.arange(N) * Ts
    if exc == 'single-chip steps':
        P2 = []
        for i in range(M):
            P = np.zeros((N // M, M))
            P[:, i] = 20.0
            P2.append(P)
    else:
        P = np.zeros((N, M))
        per = int(4 / Ts)
        on = (np.arange(N) // per) % 2 == 0
        amp = 20 * (1 + 0.5 * np.sin(2 * np.pi * t / 60))
        P[:, 0], P[:, 3] = np.where(on, amp, 2), np.where(on, amp, 2)
        P[:, 1], P[:, 2] = np.where(on, 2, amp * 0.8), np.where(on, 2, amp * 0.8)
        P2 = [P[:int(0.7 * N)], P[int(0.7 * N):]]
    T0 = [None] * len(P2)
    Y2 = sfNet(p, M, Nr, P2[0:1], Ts)
    if exc != 'single-chip steps':
        [G, Cv, E] = sfNet(p, M, Nr)
        Yall = sfNet(p, M, Nr, [P], Ts)[0]
        Y2 = [Yall[:int(0.7 * N)], Yall[int(0.7 * N):]]
        T0 = [None, Yall[int(0.7 * N)]]
    else:
        Y2 = sfNet(p, M, Nr, P2, Ts)
    Ym = [y + noise * rng.standard_normal(y.shape) for y in Y2]
    n = len(P2) if exc == 'single-chip steps' else 1
    mdl = _fitNet(P2[0:n], Ym[0:n], [np.zeros_like(y) for y in Ym[0:n]], Ts, M, int(K), 400, 1e4, 1500)
    Yf = sfNet(mdl['p'], M, int(K), P2, Ts, [None if v is None else v for v in T0])
    [G, _, _] = sfNet(p, M, Nr)
    Rtrue = np.linalg.inv(G)[0::Nr][:, 0::Nr]
    return {'P2': P2, 'Y2': Y2, 'Ym': Ym, 'Yf': Yf, 'Rtrue': Rtrue, 'Rfit': mdl['Rth'], 'Ts': Ts, 'mdl': mdl,
            'test': 1 if exc != 'single-chip steps' else None}


def _cpl_step(Rc, Cm, typ, tt):
    """
    Zth_11 and Zth_21 (step of 1 W in chip 1) of two chips with two ladder stages each, coupled at stage 1 by a
    resistance Rc (type 0) or an RC section Rc/2 - node with Cm - Rc/2 (type 2); stage 2 practically uncoupled.
    """
    from scipy.linalg import eigh
    from src.py.model.SF.sfNet import sfNet
    R, C = [0.3, 0.6, 0.3, 0.6], [5.0, 400.0, 5.0, 400.0]
    q = [1 / Rc, 1e-9] if typ == 0 else [2 / Rc, 2 / Rc, Cm, 1e-9, 1e-9, 1e-3]
    G, Cv, E = sfNet(np.log(np.r_[R, C, q]), 2, 2, cpl=typ)
    lam, V = eigh(G, np.diag(Cv))
    w = V @ np.diag(V.T @ E[:, 0])
    Z = (w / lam[None, :]) @ (1 - np.exp(-np.outer(lam, tt)))
    return Z[0], Z[2]


def _cpl_explorer(cfg):
    """Explorer: cross-heating through a resistance vs. through a mass (RC section)."""
    typ = int(_get(cfg, 'Mdl', 'sf', 'cplTyp', default=0) or 0)
    cm.section(None, "Coupling through a mass: when does the coupling need a capacitance?",
               "Connection of the parts. The sketch shows the coupling element between stage k of two chips i and "
               "j; the chart compares the cross-heating of a resistance and of an RC section with the same "
               "steady-state resistance.")
    sketch.show(sketch.coupling_types(typ),
                f"Current setting: Coupling Type = {typ}. (0) a resistance R_ij between the stages — no heat "
                "storage. (1) one shared node s per stage with the capacitance C_s, connected to all M chips "
                "(common base plate). (2) one RC section per pair: R_a, node m with C_m, R_b (copper bar or "
                "substrate between two chips). For two chips (1) and (2) are the same network.")
    c = st.columns(2)
    Rc = num(c[0], "Coupling resistance R_ij = R_a + R_b (K/W)", 4.0, 'thSFc|R', min_value=0.5, max_value=50.0,
             step=0.5)
    Cm = c[1].select_slider("Coupling capacitance C_m (Ws/K)", [1, 10, 100, 1000, 10000], value=1000,
                            key='thSFc|C', help=tip("Coupling capacitance C_m (Ws/K)"))
    tt = np.logspace(-2, 5.2, 400)
    Z0 = _cpl_step(Rc, Cm, 0, tt)
    Z2 = _cpl_step(Rc, Cm, 2, tt)
    fig = go.Figure([line(tt, Z0[0], "Zth,11 (self), resistance", 0), line(tt, Z0[1], "Zth,21 (cross), resistance", 1),
                     line(tt, Z2[0], "Zth,11 (self), RC section", 0, dash='dot'),
                     line(tt, Z2[1], "Zth,21 (cross), RC section", 1, dash='dot')])
    tau = Rc * Cm / 4
    fig.add_vline(x=tau, line=dict(dash='dash', color='grey'))
    fig.update_layout(xaxis=dict(type='log', title='t (s)'), yaxis_title='Zth (K/W)')
    show(fig, height=330, key='thSFc|Z', info="**Step of 1 W in chip 1.** Zth,11: rise of chip 1 (self-heating), "
         "Zth,21: rise of chip 2 (cross-heating). Solid: resistance coupling, dotted: RC section with the same "
         "R_ij. Dashed line: τ_m ≈ R_a·R_b/(R_a + R_b)·C_m = R_ij·C_m/4 (equal halves), the time the mass needs "
         "to charge. Example: two chips with R' = 0.3 + 0.6 K/W and C' = 5 + 400 Ws/K.")

    def t50(z):
        return float(np.interp(0.5 * z[-1], z, tt))
    a, b = t50(Z0[1]), t50(Z2[1])
    cm.findings([f"Steady state: both couplings give Zth,21(∞) = {fmt(Z0[1][-1])} vs. {fmt(Z2[1][-1])} K/W — a "
                 "capacitance only changes the dynamics, never R_th.",
                 f"Half of the cross-heating is reached after {fmt(a)} s with the resistance and after {fmt(b)} s "
                 f"with the RC section ({b / a:.1f}×). " +
                 ("The mass is small against the ladders: the two couplings are practically the same and the "
                  "resistance (type 0, fewer parameters) is enough." if b / a < 1.3 else
                  "The mass delays the cross-heating: a resistance coupling predicts the neighbour too warm after "
                  "a load step and too cold after the load is switched off — use type 1 or 2."),
                 "The RC section adds a node m with C_m to the reference: heat flowing to the neighbour is partly "
                 "stored in the material between them and partly flows to the heat sink. Tutorial 'Coupling through "
                 "a mass' fits both types to the same data (T1 test MAE 0.23 K vs. 0.02 K)."])


def theory_sf(cfg):
    intro("SF mode: thermal network of M coupled heat sources (chips). Every chip has an RC ladder to the heat sink, "
          "the chips heat each other through coupling resistances.")
    cm.question("How strongly do neighbouring chips heat each other, and how is a coupled network found from "
                "measured or simulated profiles?")
    K = int(min(max(_get(cfg, 'Mdl', 'rc', 'K', default=2), 1), 3))
    sketch.show(sketch.coupled(4, K, ['T1', 'T2', 'T3', 'T4']),
                "Left: the four switches of a full bridge (high side HS and low side LS of the legs A and B) on one "
                "substrate; R_ij are the coupling resistances (neighbours solid, diagonal dashed). Right: the coupled "
                f"Cauer network of the SF mode with K = {K} stage(s) per chip. Stage 1 is the "
                "junction; the couplings of deeper stages describe heat that spreads through the substrate and the "
                "heat sink and reaches the neighbour later.")
    cm.equations([
        ("Nodal network", r"C\,\dot T = E\,P(t) - G\,T,\qquad T_{j} = [T]_{\text{junctions}},\qquad "
                          r"\Delta T_j(\infty) = R_{th}\,P,\quad R_{th} = [G^{-1}]_{jj}",
         "C diagonal (one capacitance per node), G symmetric: ladders plus couplings. E puts the loss of chip i into "
         "its junction node."),
        ("Conductance matrix", r"G = \sum_{i,k} \frac{1}{R'_{ik}}\,(e_{ik}-e_{i,k+1})(e_{ik}-e_{i,k+1})^T + "
                               r"\sum_{i<j,\,k} \frac{1}{R_{ij,k}}\,(e_{ik}-e_{jk})(e_{ik}-e_{jk})^T",
         "Every resistor adds its conductance to the two nodes it connects (the last ladder stage connects to "
         "T_ref). Positive R and C → G positive definite → the network is passive and stable."),
        ("Connection of the parts",
         r"(0)\ i \overset{R_{ij,k}}{\text{—}} j\qquad (1)\ i \overset{R_{ik}}{\text{—}} s_k "
         r"\overset{R_{jk}}{\text{—}} j,\ \ C_{s,k}\ \text{to}\ T_{ref}\qquad (2)\ i "
         r"\overset{R_{a}}{\text{—}} m_{ij,k} \overset{R_{b}}{\text{—}} j,\ \ C_{m}\ \text{to}\ T_{ref}",
         "0: a resistance between stage k of chips i and j — the cross-heating follows the time constants of the "
         "ladders. 1: one shared node per stage with its own heat capacity (common base plate / heat spreader); "
         "every chip is connected to it, M + 1 parameters per stage. 2: an RC section per pair — the material "
         "between two chips stores heat, so the neighbour heats up later (S-shaped cross-heating of distant chips); "
         "3 parameters per pair and stage, identifiable only if the chips are heated separately. In steady state "
         "both act like R_ij = R_a + R_b. A capacitor directly between two nodes is not offered: the stored heat "
         "C·(T − T_ref) of a mass always refers to the reference, so every C connects a node to T_ref."),
        ("Coupled Cauer network (selSF = 2): output-error fit with bounds",
         r"\min_{p}\sum_n \lVert T(n) - \hat T(n;p)\rVert^2,\quad p = \log[R'_{ik},\,C'_{ik},\,"
         r"\text{coupling}],"
         r"\quad p_0 - \ln b \le p \le p_0 + \ln b",
         "Works with any profiles (single-chip steps or all chips loaded). The log-parameters keep every R and C "
         "positive; the bounds b stop poorly excited parameters from drifting. Couplings that end "
         "at the lower bound are negligible."),
        ("Exact simulation (sfNet)", r"S=C^{1/2},\; S^{-1}GS^{-1}=V\Lambda V^T:\quad z_k[n+1] = "
                                     r"e^{-\lambda_k \Delta t_n}z_k[n] + \frac{1-e^{-\lambda_k \Delta t_n}}"
                                     r"{\lambda_k}\,b_k[n]",
         "Decoupled modes, exact for losses that are constant within a sample (zero-order hold); Δt_n may change "
         "from step to step (time grid as measured)."),
        ("Ladder resistances that depend on operation",
         r"R'_{ik}(x) = R'_{ik,0}\,f_1(x_1;b_{ik,1})\,f_2(x_2;b_{ik,2}),\quad k \in \text{depIdx}:\qquad "
         r"G(x)\ \text{rebuilt},\quad "
         r"T[n+1] = e^{-C^{-1}G(x_n)\Delta t_n}\,T[n] + \dots",
         "The selected stages of every chip (e.g. 'last' = heat sink → coolant) follow x (volume flow, coolant "
         "temperature); the "
         "couplings and capacitances stay constant. When x changes the network is integrated with exact matrix "
         "exponentials (cached per x), so a flow step inside a profile is simulated exactly. Fitted are ln R'_ik,0 "
         "and the law coefficients b per chip and stage (one or two variables, one law for each)."),
        ("Nodal Foster (selSF = 1, MATLAB)", r"R_{th,ik} = \frac{\Delta T_i(\infty)}{P_k}\Big|_{\text{only } k "
                                             r"\text{ heated}}",
         "Needs one single-source experiment per chip; the ODE time constants differ from the fitted Foster pairs "
         "(F-F1). With fewer experiments than chips the coupled network is used."),
    ], sym=[('T, P', 'node temperature rises, chip losses', 'K, W'),
            ('C, G', 'capacitance and conductance matrix', 'Ws/K, W/K'),
            ("R'_ik, C'_ik", 'resistance / capacitance of stage k of chip i', 'K/W, Ws/K'),
            ('R_ij,k', 'coupling resistance between stage k of chips i and j (steady state)', 'K/W'),
            ('s_k, C_s,k', 'shared coupling node of stage k and its capacitance (cplTyp = 1)', '–, Ws/K'),
            ('m_ij,k, C_m, R_a, R_b', 'node of the RC section between chips i and j, its capacitance and the two '
                                      'half resistances (cplTyp = 2)', '–, Ws/K, K/W'),
            ('R_th', 'steady-state resistance matrix of the junctions', 'K/W'),
            ('b', 'range of the fit', '–'),
            ('x₁, x₂, f(x; b_ik)', "dependence variables (Setup › Data › dep: at most two data columns, e.g. "
                                   "flow and coolant temperature) and law of a dependent stage (one per "
                                   "variable)", 'unit of x, –'),
            ('R_a, R_b, C_m', 'RC section between two chips (connection with delay): halves of the coupling resistance '
                              'and capacitance of the node m between them', 'K/W, Ws/K'),
            ('C_s', 'capacitance of the shared node of a stage', 'Ws/K'),
            ('Δt_n', 'time step n (uniform: T_s)', 's'),
            ('E', 'input matrix: puts the loss of chip i into its junction node', '–'),
            ('e_ik', 'unit vector of the node at stage k of chip i', '–'),
            ('p, p_0', 'logarithms of all R and C of the network, start values', '–'),
            ('S', 'square root of the capacitance matrix', '(Ws/K)^½'),
            ('V, Λ, λ_k', 'modes and decay rates of the network, λ_k = 1/time constant', '–, 1/s'),
            ('z_k, b_k', 'amplitude and excitation of mode k', '–')], expanded=True)

    cm.section(None, "Explorer: full bridge with four chips — fit the coupled network to a known reference")
    c = st.columns(5)
    Rj = num(c[0], "R_th chip → heat sink (K/W)", 1.0, 'thSF|Rj', min_value=0.05)
    Rn = num(c[1], "Coupling neighbours R_n (K/W)", 4.0, 'thSF|Rn', min_value=0.1)
    Rd = num(c[2], "Coupling diagonal R_d (K/W)", 12.0, 'thSF|Rd', min_value=0.1)
    Rhs = num(c[3], "Coupling via heat sink (K/W)", 2.0, 'thSF|Rhs', min_value=0.1)
    noise = num(c[4], "Noise σ (K)", 0.02, 'thSF|n', min_value=0.0, max_value=1.0, step=0.01)
    c = st.columns([2, 1])
    exc = c[0].segmented_control("Training profiles", ['single-chip steps', 'full-bridge operation'],
                                 default='full-bridge operation', key='thSF|exc',
                                 help=tip("Training profiles")) or 'full-bridge operation'
    Kf = c[1].slider("Fitted stages K", 1, 3, 2, key='thSF|K', help=tip("Fitted stages K"))
    with st.spinner("Fitting the coupled network …"):
        r = _sf_case(float(Rj), float(Rn), float(Rd), float(Rhs), exc, int(Kf), float(noise))
    Rt, Rf = r['Rtrue'], r['Rfit']
    ev = r['test'] if r['test'] is not None else 0
    Y, Yf = r['Y2'][ev], r['Yf'][ev]
    mae = float(np.mean(np.abs(Y - Yf)))
    cm.tiles([("Self-heating R_th,11", f"{fmt(Rt[0, 0])} K/W", f"fitted {fmt(Rf[0, 0])} K/W"),
              ("Cross-heating R_th,21", f"{fmt(Rt[1, 0])} K/W", f"{100 * Rt[1, 0] / Rt[0, 0]:.0f} % of R_th,11 · "
                                                                 f"fitted {fmt(Rf[1, 0])}"),
              ("MAE " + ("test part" if r['test'] is not None else "chip 1 step"), f"{fmt(mae)} K",
               f"network with K = {Kf} stage(s)")])
    tabs = cm.tabs(["Temperatures", "R_th matrix", "Fitted network", "Losses"])
    names = ['T1 (HS A)', 'T2 (LS A)', 'T3 (HS B)', 'T4 (LS B)']
    tt = np.arange(len(Y)) * r['Ts']
    with tabs[0]:
        fig = go.Figure()
        for i in range(4):
            fig.add_trace(line(tt, Y[:, i], names[i] + ' reference', i, width=2.5))
            fig.add_trace(line(tt, Yf[:, i], names[i] + ' network', i, dash='dot', showlegend=False))
        fig.update_layout(xaxis_title='t (s)', yaxis_title='ΔT (K)')
        show(fig, key='thSF|T', info="**Junction temperature rises.** Solid: reference, dotted: fitted coupled "
             "network. With single-chip steps the plot shows the step of chip 1: the other chips only heat up via "
             "the couplings (cross-heating starts flat).")
    with tabs[1]:
        cc = st.columns(2)
        with cc[0]:
            st.caption("Reference R_th (K/W): column k = temperature rises for 1 W in chip k")
            table(pd.DataFrame(Rt, index=names, columns=['P1', 'P2', 'P3', 'P4']).round(4))
        with cc[1]:
            st.caption("Fitted R_th = [G⁻¹]_jj of the coupled network (K/W)")
            table(pd.DataFrame(Rf, index=names, columns=['P1', 'P2', 'P3', 'P4']).round(4))
    with tabs[2]:
        m = r['mdl']
        sketch.show(sketch.network(4, Kf, 0, names),
                    "Fitted network with the symbols of the tables: row i = ladder of chip i (R'_ik, C'_ik, stage 1 = "
                    "junction), R_ij,k couples stage k of the chips i and j (only neighbours drawn, the table lists "
                    "all pairs). All elements are constant in this explorer.")
        table(pd.DataFrame(np.column_stack([m['Rlad'], m['Clad']]), index=names,
                           columns=[f"R'i{k + 1} (K/W)" for k in range(Kf)] + [f"C'i{k + 1} (Ws/K)" for k in range(Kf)])
              .round(4))
        rows = []
        for k in range(Kf):
            for i in range(4):
                for j in range(i + 1, 4):
                    rows.append({'symbol': f"R{i + 1}{j + 1},{k + 1}".translate(str.maketrans('0123456789',
                                                                                         '₀₁₂₃₄₅₆₇₈₉')),
                                 'stage': k + 1, 'pair': f"{i + 1}-{j + 1}", 'R_ij (K/W)': m['Rcpl'][k, i, j]})
        st.caption("Coupling resistances per stage (large values = negligible coupling)")
        table(pd.DataFrame(rows).round(3), hide_index=True)
    with tabs[3]:
        P = r['P2'][ev]
        fig = go.Figure([line(tt, P[:, i], names[i], i) for i in range(4)])
        fig.update_layout(xaxis_title='t (s)', yaxis_title='P (W)')
        show(fig, key='thSF|P')
    cm.interpret([
        f"Heating chip 1 with 1 W raises chip 2 by {fmt(Rt[1, 0])} K ({100 * Rt[1, 0] / Rt[0, 0]:.0f} % of its "
        f"self-heating): with all four chips loaded, chip 1 sees ΔT = Σ_k R_th,1k·P_k, i.e. "
        f"{fmt(Rt[0].sum() / Rt[0, 0])}× the self-heating for equal losses.",
        f"The fitted network reproduces the reference with MAE = {fmt(mae)} K. In full-bridge operation all chips are "
        "loaded at the same time — the Foster method of the MATLAB version cannot use these data, the coupled "
        "network can, because it fits all couplings at once (output error).",
        ("Full-bridge operation: the diagonal switches (HS A with LS B) always carry the same loss, so the data only "
         "show sums such as R_th,11 + R_th,14. The network predicts this operation well, but its individual R_th "
         f"entries are not unique (fitted R_th,11 = {fmt(Rf[0, 0])} vs. {fmt(Rt[0, 0])} K/W). To identify every "
         "coupling, add single-chip steps (one profile per chip) to the training data."
         if exc != 'single-chip steps' else
         "Single-chip steps excite every chip on its own: self- and cross-heating are separated and the fitted "
         f"R_th matrix matches the reference (R_th,21 = {fmt(Rf[1, 0])} vs. {fmt(Rt[1, 0])} K/W)."),
        "One stage (K = 1) gives a single time constant per chip; the fast chip and the slow heat sink dynamics need "
        "K ≥ 2. Couplings at deeper stages delay the cross-heating — the reason why the curves of the neighbours "
        "start flat."])
    _cpl_explorer(cfg)
