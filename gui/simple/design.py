#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         design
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
Model designer in the Simple view: choose a kind of model, enter a few values, see how warm the parts get, and make data that
train any model of the toolkit. The design is shared with the Expert view (gui/views/designer.py).
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import look
from gui.core import designer as D
from gui.core.terms import tip
from gui.simple import art
from gui.views.designer import data_box, field, files_box
from src.py.design import designLib as dl

# ==============================================================================
# External
# ==============================================================================
import streamlit as st

K = 'design'
PIC = {'board': art.d_board, 'module': art.d_module, 'trafo': art.d_trafo, 'planar': art.d_planar, 'sink': art.d_sink, 'system': art.d_system}
CARDS = {
    'board': dict(simple="Heat spreads through the copper and leaves below the board or at its surface.",
                  example="Buck converter with two switches, a coil and a control chip.", need="Circuit, copper, losses, boundary conditions.",
                  result="Temperature of every part and of the whole board."),
    'module': dict(simple="Dies heat each other through the common substrate and the cooler.",
                   example="Half bridge with four dies of 60 W and h = 5,000 W/m²K below.", need="Dies, ceramic, losses, boundary conditions.",
                   result="Temperature of every die and the weakest layer."),
    'trafo': dict(simple="Winding and core share the way to the air and to the surface below.",
                  example="E 42 core with 3 W in the windings.", need="Core, losses and boundary conditions.",
                  result="Temperature of both windings and of the core."),
    'planar': dict(simple="Thin copper layers in a flat core; the heat leaves through the core.",
                   example="E 43 core with four copper layers for each winding.", need="Core, copper layers, losses, boundary conditions.",
                   result="Temperature of both windings and of the core."),
    'sink': dict(simple="The base spreads the heat to the fins, the air takes it away.",
                 example="Two devices of 10 W on ten fins.", need="Size, fins, losses and boundary conditions.",
                 result="Temperature of every device and the effect of more fins or air."),
    'system': dict(simple="The heat must pass the board, the air inside and the wall of the housing.",
                   example="Closed aluminium box with a board of 3.5 W.", need="Size, material, losses, boundary conditions.",
                   result="Temperature of the parts inside and the best improvement.")}


#######################################################################################################################
# Concept
#######################################################################################################################
def _try():
    c1, c2 = st.columns([1, 2], gap='large', vertical_alignment='center')
    with c1:
        P = st.slider("Loss of each die [W]", 10, 120, 60, 10, key='try|dsgP', help=tip("Loss of each die [W]"))
        h = st.select_slider("Heat transfer below the module [W/m²K]", [300, 1000, 2000, 5000, 12000, 20000], 5000, key='try|dsgC',
                             help=dl.H_H)
        d = dl.defaults('module')
        d['par'].update(Pd=float(P), h=float(h))
        s = D.solve(d, 'coarse')
        lv, k, lim, gap = D.rate(d, s)
        st.markdown(f"The dies reach **{s['T'][k]:.0f} °C**. " + (f"{gap:.0f} K are left to the limit of {lim:.0f} °C." if gap >= 0 else
                    f"The limit of {lim:.0f} °C is **exceeded by {-gap:.0f} K**."))
    with c2:
        fig = D.heat(s, "", 290)
        fig.update_layout(margin=dict(t=0))
        look.draw(fig, 'try|dsg')


def concept():
    look.concept(K, "How it works", "From a drawing to a model with temperatures, without any measurement.", [
        (art.s_choose(), "Choose a model", "Six ready bodies, from a circuit board to a complete device in a housing."),
        (art.s_enter(), "Enter your values", "Size, material, **losses** and the **boundary conditions**. The picture follows at once."),
        (art.s_cells(), "It is divided into cells", "The heat balance of thousands of small cells gives the temperature at every point."),
        (art.s_data(), "Use it as reference", "Make **data for training and test**, as if you had measured the part.")],
        ("How warm does a power module get with your loss and your heat transfer?", _try),
        [('straighten', "Rough dimensions", "Sizes and materials; the examples are ready to use."),
         ('bolt', "Loss of every part", "From a data sheet, or from the tool Power losses."),
         ('ac_unit', "Boundary conditions", "Heat transfer coefficient, constant temperature or heat flux at the surfaces.")],
        [('traffic', "A clear answer", "Does every part stay below its limit?"),
         ('view_in_ar', "Temperatures in 3D", "Turn the model and look inside."),
         ('dataset', "Reference data", "Files for training and test, ready for every question of this tool.")],
        [("Boundary condition", "what is known at a surface: how the heat leaves, or which temperature it has."),
         ("Heat transfer coefficient h", "heat in watts that passes 1 m² for each kelvin between surface and coolant. Large: strong cooling."),
         ("Heat flux", "heat in watts that passes each square metre of a surface."),
         ("Loss", "electrical power that turns into heat, in watts."), ("Substrate", "ceramic plate with copper on both sides below the dies."),
         ("Heat sink", "metal body with fins that gives the heat to the air."), ("Vias", "small copper holes that carry heat through a board."),
         ("Gap pad", "soft sheet that fills the space between a board and a metal plate."),
         ("Steady", "the temperature no longer changes because as much heat leaves as is produced."),
         ("Reference data", "calculated losses and temperatures that a small model learns from."),
         ("Cell", "small block of the body with one temperature.")])


#######################################################################################################################
# Inputs
#######################################################################################################################
def _reset():
    D.replace(dl.defaults(D.design()['kind']))


def _others(g):
    """Boundary conditions of the surfaces beside the main one."""
    top = dl.bcText(g['bc']['bottom' if g['main'][0] == 'top' else 'top'])
    return f"{'Lower' if g['main'][0] == 'top' else 'Upper'} surface: {top}."


def inputs():
    """Settings and picture; returns the message if the model cannot be built."""
    d = D.design()
    look.questions(K, {k: {**v, **CARDS[k], 'picture': PIC[k]()} for k, v in dl.KINDS.items()}, d['kind'], D.pick, _reset, per=3,
                   title="What do you want to model?")
    place, bad = st.container(), ''
    groups, more = ([(i, n, t, [lambda k=k: field(d, k) for k in dl.shown(d['kind'], d['par'], g, x)]) for g, (i, n, t) in dl.GROUPS.items()]
                    for x in (True, False))
    look.settings(K, groups, [m for m in more if m[3]], "layers and dimensions that rarely change")
    with place, look.box('dsg-view', "Your model", "Drag to turn, scroll to zoom. The picture follows the settings below.", 'view_in_ar'):
        try:
            g = dl.geometry(d)
        except ValueError as e:
            bad = str(e)
            st.markdown(f":red[:material/error:] {bad}")
        else:
            c1, c2 = st.columns([3, 2], gap='large', vertical_alignment='center')
            with c1:
                look.draw(D.picture(d, 330, geo=g, note=True), 'dsg|view')
            with c2:
                ext = [max(b[a][1] for b in g['boxes']) - min(b[a][0] for b in g['boxes']) for a in ('x', 'y', 'z')]
                P = [s for s in g['src'] if s['P'] > 0]
                look.listing([('straighten', f"{ext[0]:.0f} × {ext[1]:.0f} × {look.fmt(ext[2], 'mm', 2)}", "Width, length and height."),
                              ('local_fire_department', f"{look.fmt(sum(s['P'] for s in P), 'W')} in total",
                               ', '.join(f"{s['name']} {look.fmt(s['P'], 'W', 2)}" for s in P) or "No part has a loss."),
                              ('ac_unit', f"{g['main'][1]}: {D.main(g)}", _others(g))])
                if d['P'] or d['mat'] or d['bc'] or d['parts'] or d['lim']:
                    st.markdown(":blue[:material/info:] Some values were changed in the Expert view. *Load example* removes them.")
            if not P:
                bad = "No part has a loss."
    files_box(d)
    return bad


#######################################################################################################################
# Results
#######################################################################################################################
def _use(change, before):
    d = D.design()
    d['par'].update(change)
    D.replace(d)
    st.session_state['dsg|before'] = before


def results():
    d, ss = D.design(), st.session_state
    try:
        with st.spinner("Calculating the temperatures …"):
            s = D.solve(d)
            a = D.answer(d, s)
    except ValueError as e:
        with look.box('dsg-none', "No result", "The model cannot be built with these inputs.", 'error'):
            st.markdown(f":red[:material/error:] {e}")
        return
    key = f"dsg-{abs(hash(D.text(d))) % 10 ** 8}"
    old = ss.pop('dsg|before', None)
    if old is not None:
        st.markdown(f":green[:material/check_circle:] **The change is applied.** The hottest part had {old:.0f} °C before and has "
                    f"{s['T'].max():.0f} °C now.")
    look.result(a, key)
    I = D.ideas(d)
    if I:
        with look.box('dsg-ideas', "Try an improvement", "One click changes the model and calculates it again.", 'auto_fix_high'):
            for c, (what, ch, dT, _) in zip(st.columns(3, gap='medium'), I):
                c.markdown(f"**{what}**  \n:blue[{look.fmt(dT, 'K', 2)} colder]")
                c.button("Apply", key=f"dsg|use|{what}", icon=':material/check:', width='stretch', on_click=_use, args=(ch, float(s['T'].max())))
    data_box(d, s)


#######################################################################################################################
# Page
#######################################################################################################################
def page():
    ss = st.session_state
    st.title("Design a model")
    st.caption("Calculates the temperatures of a circuit, a component or a small device, and makes reference data for the other questions.")
    step, bad = look.tabs(K), ''
    if step == 'Concept':
        concept()
        look.run_bar(K, ":blue[:material/arrow_forward:] **Next:** choose a model and enter your values.",
                     lambda: ss.update({f'goto|{K}': 'Inputs'}), label="To the inputs")
        return
    if step == 'Inputs':
        bad = inputs()
        say = f":red[:material/error:] **The model cannot be calculated.** {bad}" if bad else \
            ":green[:material/check_circle:] **Ready.** Press Run; it takes a few seconds."
        look.run_bar(K, say, lambda: ss.update({f'goto|{K}': 'Results'}), ready=not bad)
        return
    results()
    look.run_bar(K, ":green[:material/check_circle:] The result belongs to the present inputs.", lambda: ss.update({f'goto|{K}': 'Inputs'}),
                 label="Change the inputs", fresh=True)


#######################################################################################################################
# References
#######################################################################################################################
