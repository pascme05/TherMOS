#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         theory_kr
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
Theory view of the Krylov mode (KR): a board with two chips is reduced from its thermal matrices; the page shows the error
over the number of moment blocks for a moved chip and another cooling.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui.core.style import SERIES, fmt, line, show
from gui.core.terms import tip
from gui.core.theory_lumped import _get, intro
from gui.core.theory_pod import LAYOUT
from gui.views.tools import _common as cm
from src.py.board.calcBoardMat import calcBoardMat
from src.py.board.genBoard import genBoard
from src.py.board.genProfile import genProfile
from src.py.board.simBoard import simBoard
from src.py.model.KR.calcKrylov import basis, simulate

# ==============================================================================
# External
# ==============================================================================
import numpy as np
import plotly.graph_objects as go
import streamlit as st

QS = (1, 2, 3, 4, 6, 8)


#######################################################################################################################
# Calculation
#######################################################################################################################
@st.cache_data(show_spinner="Reducing the board …", max_entries=20)
def _order(x, h):
    """Full model of the board and its Krylov models for all q; x: place of T1 (mm), h: cooling (W/m²K)."""
    lay = dict(LAYOUT, h=h, chips=[dict(LAYOUT['chips'][0], x=x), LAYOUT['chips'][1]])
    D = genBoard(lay)
    C, G, Bp = calcBoardMat(D)
    t = np.arange(0, 201.0)
    P = np.column_stack([genProfile('pulse', c['P'], t, {'period': 40 + 30 * i, 'duty': 0.5}) for i, c in enumerate(D['chips'])])
    T = simBoard(C, G, Bp, P, 1.0, 0.0, nSub=10, steady=False)[0]
    rows = []
    for q in QS:
        R = basis(C, G, np.asarray(Bp, dtype=float), q)
        e = simulate(R, P, 1.0) @ R['V'].T - T
        rows.append(dict(q=q, r=R['r'], rmse=float(np.sqrt(np.mean(e ** 2))), max=float(np.abs(e).max()), ms=1e3 * R['tRed'],
                         tau=R['tau']))
    return dict(N=len(C), rows=rows, rise=float(T.max()))


#######################################################################################################################
# Page
#######################################################################################################################
def theory_kr(cfg):
    intro("KR mode: the thermal matrices of a board become a small model. Temperatures are not needed.")
    cm.question("How few states describe a board if its thermal matrices are known?")
    st.markdown(
        "1. **Steady state.** For a constant loss of 1 W the temperature map of every heat source follows from one solution of "
        "the matrix G. These maps are the first patterns.\n"
        "2. **Delay.** The matrix M = G⁻¹·C describes how the temperature lags behind the loss. Every further block multiplies the "
        "patterns by M.\n"
        "3. **Projection.** The heat equation is written with these patterns only. q blocks for S heat sources give r = q·S states.")
    cm.equations([
        ("Full model of the board", r"C\,\dot\theta = -G\,\theta + B\,p(t)", "One equation for every node (finite volumes)."),
        ("Transfer function and moments", r"H(s) = (G + s\,C)^{-1}B = \sum_{j \ge 0} (-s)^j M^j X,\quad X = G^{-1}B,\quad "
                                          r"M = G^{-1}C", "Series around s = 0: slow changes come first."),
        ("Krylov patterns", r"V = \mathrm{orth}\left[X,\ M X,\ \dots,\ M^{q-1} X\right],\quad r = q\,S",
         "G is factorised once; every block needs one more solution."),
        ("Reduced model", [r"C_r = V^T C\,V,\quad G_r = V^T G\,V,\quad B_r = V^T B",
                           r"C_r\,\dot x = -G_r\,x + B_r\,p,\quad \theta \approx V x"],
         "C_r and G_r stay symmetric and positive definite, so the model is stable for every q."),
    ], sym=[('θ', 'temperature rise of the nodes over the reference', 'K'), ('C', 'heat capacities of the nodes', 'Ws/K'),
            ('G', 'conductance matrix with the cooling', 'W/K'), ('B', 'places of the heat sources', '–'),
            ('p', 'strength of the heat sources', 'W'), ('H', 'temperature rise per loss for the frequency s', 'K/W'),
            ('s', 'Laplace variable', '1/s'), ('j', 'number of the moment', '–'),
            ('X', 'steady temperature maps for 1 W', 'K/W'), ('M', 'delay matrix', 's'),
            ('V', 'patterns (nodes × states)', '–'), ('q', 'number of moment blocks (parameter)', '–'),
            ('S', 'number of heat sources', '–'), ('r', 'number of states', '–'),
            ('C_r, G_r, B_r', 'matrices of the reduced model', '–'), ('x', 'states of the reduced model', 'K')], expanded=True)
    cm.refs(['Odabasioglu1998', 'Antoulas2005'])
    cm.interpret(["The Krylov patterns follow from the matrices, the POD patterns from measured or simulated temperatures. "
                  "Use KR if the board comes from the board designer. Use PO or PS if you only have temperature maps."])

    cm.section(None, "Explorer: move a chip and change the cooling", "Every position and every cooling is a new board. The "
                                                                     "toolkit repeats the reduction for it.")
    q0 = int(_get(cfg, 'Mdl', 'kr', 'q', default=4) or 4)
    c = st.columns(3)
    x = c[0].slider("Position of chip T1 [mm]", 8, 20, 12, 2, key='thKR|x', help=tip("Position of chip T1 [mm]"))
    h = c[1].select_slider("Cooling h [W/m²K]", [100, 300, 1000, 3000, 10000], 1000, key='thKR|h', help=tip("Cooling h [W/m²K]"))
    q = c[2].select_slider("Moment blocks q", QS, q0 if q0 in QS else 4, key='thKR|q', help=tip("Moment blocks q"))
    R = _order(float(x), float(h))
    a = next(r for r in R['rows'] if r['q'] == q)
    cm.tiles([("States", f"{a['r']} instead of {R['N']:,}", "q blocks for 2 heat sources"),
              ("Typical error", f"{fmt(a['rmse'], digits=2)} K", f"{fmt(100 * a['rmse'] / R['rise'], digits=2)} % of the rise of "
                                                                f"{fmt(R['rise'])} K"),
              ("Largest error", f"{fmt(a['max'], digits=2)} K", "at the steps of the load"),
              ("Time for the reduction", f"{fmt(a['ms'], digits=2)} ms", None)])
    fig = go.Figure([line([r['q'] for r in R['rows']], [r['rmse'] for r in R['rows']], 'typical error', 0, mode='lines+markers'),
                     line([r['q'] for r in R['rows']], [r['max'] for r in R['rows']], 'largest error', 1, mode='lines+markers'),
                     go.Scatter(x=[q], y=[a['rmse']], mode='markers', name='chosen q', marker=dict(size=13, color=SERIES[0]))])
    fig.update_layout(xaxis_title='moment blocks q', yaxis=dict(type='log', title='error (K)'))
    show(fig, height=330, key='thKR|fig', info="**Error against the full model** over the number of moment blocks, on a log scale. "
                                               "The curve becomes flat at the accuracy of the time steps of the full model.")
    one = R['rows'][0]
    cm.interpret([f"One block (only the steady state) is wrong by {fmt(one['rmse'], digits=2)} K, {q} blocks by "
                  f"{fmt(a['rmse'], digits=2)} K. " + ("More blocks hardly help." if a['rmse'] < 0.01 * R['rise'] else
                                                       "Take more blocks for fast loads."),
                  f"The slowest time constant is {fmt(a['tau'][0])} s. It hardly depends on q, because the first blocks hold the "
                  f"slow changes.",
                  "A new position or another cooling changes the matrices. The old model is then wrong and the reduction must be "
                  "repeated; the toolkit does this by itself if the test file belongs to another board."])
