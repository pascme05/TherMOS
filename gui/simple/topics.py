#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         topics.py
# Date:         23.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Content of the four topics of the Simple view: questions, examples, key settings, experiments and words. Every question
belongs to one model (mode) of the toolkit; 'set' are the settings the question needs, 'key' its key settings.

    TOPICS      topic -> title, text, start tile, concept, questions
    topic_of    question of a mode page and back (switch between Simple and Expert)
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import adapter as A
from gui import look
from gui.simple import art
from gui.core.terms import tip

# ==============================================================================
# External
# ==============================================================================
import numpy as np
import plotly.graph_objects as go
import streamlit as st


#######################################################################################################################
# Experiments of the concept pages
#######################################################################################################################
def try_part():
    c1, c2 = st.columns([1, 2], gap='large', vertical_alignment='center')
    with c1:
        P = st.slider("Loss of the part [W]", 1, 50, 20, key='try|P', help=tip("Loss of the part [W]"))
        R = st.slider("Heat path to the coolant [K/W]", 0.5, 6.0, 3.2, 0.1, key='try|R',
                      help=tip("Heat path to the coolant [K/W]"))
        T = 25 + P * R
        st.markdown(f"The part ends at **{T:.0f} °C**: {P} W × {R:.1f} K/W = {P * R:.0f} K above the coolant of 25 °C.")
    t = np.linspace(0, 30, 200)
    y = 25 + P * R * (1 - 0.3 * np.exp(-t / 0.5) - 0.7 * np.exp(-t / 6))
    fig = go.Figure(go.Scatter(x=t, y=y, mode='lines', line=dict(color=look.MAIN, width=3)))
    look.layout(fig, "", 240, "time [min]", "part [°C]")
    fig.add_hline(y=125, line=dict(color=look.LIMIT, width=1.5, dash='dash'))
    look.label(fig, 0.3, 125, "limit 125 °C", look.LIMIT, 'top', size=12)
    fig.update_layout(margin=dict(t=20))
    fig.update_yaxes(range=[0, max(160, 1.15 * T)])
    with c2:
        look.draw(fig, 'try|part')


def try_several():
    c1, c2 = st.columns([1, 2], gap='large', vertical_alignment='center')
    with c1:
        P = st.slider("Loss of chip 1 [W]", 0, 20, 10, key='try|P1', help=tip("Loss of chip 1 [W]"))
        k = st.slider("Heating of a neighbour, share of the own heating [%]", 0, 60, 30, key='try|k',
                      help=tip("Heating of a neighbour, share of the own heating [%]"))
        own, by = 6.1 * P, 6.1 * P * k / 100
        st.markdown(f"Chip 2 has no loss of its own and still gets **{by:.0f} K** warmer, because chip 1 heats up by "
                    f"{own:.0f} K.")
    with c2:
        look.draw(look.bars(["Chip 1", "Chip 2"], [own, by], "How much each chip heats up", "heating [K]", unit=' K'), 'try|several')


def try_map():
    c1, c2 = st.columns([1, 2], gap='large', vertical_alignment='center')
    x = np.linspace(0, 1, 120)
    A = np.array([np.exp(-((x - 0.3) / (0.06 + 0.05 * s)) ** 2) * (1 - np.exp(-3 * s)) * 60 +
                  np.exp(-((x - 0.72) / (0.05 + 0.07 * s)) ** 2) * (1 - np.exp(-1.2 * s)) * 45 + 25 for s in np.linspace(0.05, 2, 40)])
    m = A.mean(axis=0)
    U, S, V = np.linalg.svd(A - m, full_matrices=False)
    with c1:
        K = st.slider("Number of patterns", 1, 5, 2, key='try|K', help=tip("Number of patterns"))
        y = m + (U[-1, :K] * S[:K]) @ V[:K]
        st.markdown(f"With {K} pattern{'s' if K > 1 else ''} the map is wrong by at most "
                    f"**{np.max(np.abs(A[-1] - y)):.1f} K**, with {K} number{'s' if K > 1 else ''} instead of 120.")
    fig = go.Figure([go.Scatter(x=100 * x, y=A[-1], mode='lines', line=dict(color=look.QUIET, width=8)),
                     go.Scatter(x=100 * x, y=y, mode='lines', line=dict(color=look.MAIN, width=2.5))])
    look.layout(fig, "", 250, "place on the board [mm]", "temperature [°C]")
    fig.update_layout(margin=dict(t=20))
    look.label(fig, 52, 80, "light: full map, blue: patterns", look.INK2, 'top', size=12)
    with c2:
        look.draw(fig, 'try|map')


def try_learn():
    c1, c2 = st.columns([1, 2], gap='large', vertical_alignment='center')
    P = np.repeat([0, 8, 3, 10, 5, 0, 9, 2, 6, 10], 30).astype(float)

    def memory(tau):
        y, out = 0.0, []
        for p in P:
            y += (p - y) / max(tau, 1)
            out.append(y)
        return np.array(out)
    T = 25 + 7 * memory(25)
    with c1:
        tau = st.slider("Memory of the model [min]", 1, 60, 5, key='try|mem', help=tip("Memory of the model [min]"))
        X = np.column_stack([memory(tau), np.ones(len(P))])
        y = X @ np.linalg.lstsq(X, T, rcond=None)[0]
        st.markdown(f"The model is wrong by **{np.mean(np.abs(T - y)):.1f} K** on average. It works best when it remembers the "
                    f"load as long as the part does (25 min here).")
    fig = go.Figure([go.Scatter(y=T, mode='lines', line=dict(color=look.QUIET, width=8)),
                     go.Scatter(y=y, mode='lines', line=dict(color=look.MAIN, width=2.5))])
    look.layout(fig, "", 250, "time [min]", "temperature [°C]")
    fig.update_layout(margin=dict(t=20))
    look.label(fig, 4, float(max(T.max(), y.max())), "light: measured, blue: model", look.INK2, size=12)
    with c2:
        look.draw(fig, 'try|learn')


#######################################################################################################################
# Parameter
#######################################################################################################################
# key settings: (section, category, variable, label, explanation); section 'Run': run setting
_K = ('Mdl', 'rc', 'K', "Number of RC pairs", "Steps of the heat path from the part to the coolant. 2 to 4 are usual; more "
      "follow fast changes better, but need cleaner data.")
_TS = ('Exp', 'gen', 'Ts', "Time step [s]", "Distance of two calculated moments. It should be shorter than the fastest change "
       "that matters, for example 0.1 s for a chip and 10 s for a motor.")
_KR = ('Mdl', 'kr', 'q', "Detail of the model", "Every step adds one equation for each heat source. 2 to 6 are usual; more follow "
                                                   "load steps better.")
_POD = ('Mdl', 'pod', 'K', "Number of patterns", "The map is a sum of this many patterns. 3 to 6 are usual.")
_ROLL = ('Run', None, 'featRoll', "Remember the load history", "Adds averages of the load over the past. Without them the "
         "model only knows the present moment.")
_EP = ('Mdl', 'dl', 'epoch', "Training rounds", "How often the network sees the data. More rounds take longer and usually fit "
       "better.")
_W = ('Mdl', 'dl', 'W', "Length of the memory [samples]", "How far the network looks back. It should cover the slowest heating.")
_DEV = ('Mdl', 'gen', 'dev', "Calculate on", "A graphics card trains a network many times faster than the processor.")

_MEASURE = (art.c_measure, "Bring your data", "One record of loss and temperature for training, a second one for the check.")
_CHECK = (art.c_answer, "Get the answer", "The model predicts the second record. You see **how warm** it gets and **how far off** "
                                          "the model is.")
_NEED = [('bolt', "Loss of every part", "Over time, in watts."), ('thermostat', "Temperature of every part", "At the same times."),
         ('table_chart', "As a workbook or MATLAB file", "In the folder data/ of the toolkit.")]
_GET = [('traffic', "A clear answer", "Is the model good enough, and does the part stay below its limit?"),
        ('show_chart', "The temperature over time", "Predicted and measured in one chart."),
        ('checklist', "What to do next", "Up to three steps with their effect.")]
_WORDS = [("Loss", "electrical power that turns into heat, in watts."),
          ("Training data", "the record from which the model learns."),
          ("Test data", "a second record that the model has not seen; it shows how well the model predicts."),
          ("Typical error", "average distance between predicted and measured temperature."),
          ("K/W", "how many degrees the part heats up per watt; smaller is better."),
          ("Steady", "the temperature no longer changes because as much heat leaves as is produced.")]

TOPICS = {
    'part': dict(
        title="One part", icon=':material/memory:', ask="How warm does my part get?", picture=art.q_warm,
        text="Predicts the temperature of one part from its loss.",
        sub="From a measured heating curve to a temperature for any load.",
        steps=[(art.c_part, "One warm part", "A chip, a winding or a heat sink produces a loss. The heat flows to the coolant."),
               _MEASURE,
               (art.c_rc, "The heat path is found", "The curve shows how large the resistances are and how fast each layer warms "
                                                    "up."), _CHECK],
        ask_try="How warm does a part get with your loss and your cooling?", try_=try_part, need=_NEED, get=_GET, words=_WORDS,
        questions={
            'flow': dict(mode='RC', set={'Mdl.rc.dep': 1}, tut='rc_flow', limit=125.0, key=[_K, _TS],
                         title="What does the cooling flow change?", get="Heat path at every flow", picture=art.q_flow,
                         simple="More coolant cools better, but less and less. The model finds this law from a few measured flows.",
                         example="Power module: measured at 2, 4 and 8 l/min, checked at 6 l/min.",
                         need="Records at two or more flows and a column with the flow.",
                         result="Heat path for each flow and the temperature at a new one."),
            'warm': dict(mode='RC', set={'Mdl.rc.dep': 0}, tut='rc_basics', limit=155.0, key=[_K, _TS],
                         title="How warm does it get?", get="Hottest temperature and heat path", picture=art.q_warm,
                         simple="The temperature of one part for a load that was not measured.",
                         example="Transformer winding: trained with a small loss, checked with 20 W.",
                         need="Loss and temperature over time, two records.",
                         result="Hottest temperature, typical error, resistance of the heat path.")}),
    'several': dict(
        title="Several parts", icon=':material/hub:', ask="How much do my parts heat each other?", picture=art.q_heat,
        text="Predicts all temperatures when several heat sources sit close together.",
        sub="Every part is heated by its own loss and by its neighbours.",
        steps=[(art.c_several, "Parts side by side", "Chips on one substrate or windings on one core share the way to the "
                                                     "coolant."), _MEASURE,
               (art.c_couple, "Heat paths and coupling", "The model finds the path of every part and **how much a neighbour adds**."),
               _CHECK],
        ask_try="How much does a neighbour without a loss of its own heat up?", try_=try_several, need=_NEED, get=_GET,
        words=[*_WORDS, ("Coupling", "heat of one part that warms another one."),
               ("Order", "number of memory cells of the model; more describe faster changes.")],
        questions={
            'heat': dict(mode='SF', set={'Run.selSF': 2}, tut='sf_nodes', limit=125.0, key=[_K, _TS],
                         title="How much do they heat each other?", get="Heating by every neighbour", picture=art.q_heat,
                         simple="Separates the own heating of each part from what its neighbours add.",
                         example="Full bridge with four chips on one substrate.",
                         need="Losses and temperatures of all parts; each part should be loaded differently.",
                         result="All temperatures and the strongest neighbour."),
            'fast': dict(mode='SS', set={}, tut='ss_order', limit=155.0,
                         key=[('Mdl', 'ss', 'K', "Order of the model", "Number of memory cells. Start with the number of parts."), _TS],
                         title="How fast do they react together?", get="Time until steady", picture=art.q_fast,
                         simple="Finds how quickly the whole system follows a change of the load.",
                         example="Transformer with two windings and a core.",
                         need="Losses and temperatures of all parts over a long enough time.",
                         result="All temperatures and the time until nothing changes any more.")}),
    'map': dict(
        title="Temperature map", icon=':material/grid_on:', ask="Where is the hot spot?", picture=art.q_map,
        text="Turns a slow field simulation into a model that answers at once.",
        sub="Thousands of points become a handful of patterns.",
        steps=[(art.c_map, "A detailed map", "A field simulation gives the temperature at thousands of points."),
               (art.c_measure, "Bring two simulations", "One for training, a second one with another load for the check."),
               (art.c_modes, "A few patterns", "Every map is a **sum of a few patterns**. Only their strength changes with time."),
               (art.c_answer, "Get the answer", "The complete map for a new load, the hot spot, and how far off the model is.")],
        ask_try="How many patterns does a temperature map need?", try_=try_map,
        need=[('grid_on', "Two field simulations", "Temperatures and heat sources at all points over time."),
              ('layers', "Materials", "Part of the MATLAB file of the simulation."), ('folder', "MATLAB files", "In the folder data/.")],
        get=[('local_fire_department', "The hot spot", "Where it is and how hot it gets."), _GET[0],
             ('speed', "A fast model", "A few numbers instead of thousands of points.")],
        words=[*_WORDS[:4], ("Pattern", "a typical distribution of the temperature; engineers call it a mode."),
               ("Hot spot", "the hottest point of the map.")],
        questions={
            'spot': dict(mode='PO', set={'Dat.gen.dOut': 2, 'Run.datDim': 2}, tut='po_fem', limit=175.0, key=[_POD],
                         title="Where is the hot spot?", get="Map of a board or plate", picture=art.q_map,
                         simple="The temperature map of a flat part for a new load.",
                         example="Plate with three heat sources, 7,521 points.",
                         need="Two field simulations of the same part with different loads.",
                         result="Map, hot spot and error at every point."),
            'body': dict(mode='PS', set={'Dat.gen.dOut': 3, 'Run.datDim': 3, 'Run.selPS': 2}, tut='ps_3d', limit=105.0, key=[_POD],
                         title="What about a whole body?", get="Map through all layers", picture=art.q_body,
                         simple="The same for a body with height, for example a circuit board with its layers.",
                         example="Circuit board: trained with 5 W, checked with 10 W.",
                         need="Two 3D field simulations with different loads.",
                         result="Map of the hottest layer, hot spot and error."),
            'board': dict(mode='KR', set={}, tut='kr_board', limit=105.0, key=[_KR],
                          title="Can I skip the training?", get="Fast model of a designed board", picture=art.q_board,
                          simple="Makes the model straight from the board designer, without any measured temperature.",
                          example="Circuit board with three chips on a heat sink, 1,302 equations.",
                          need="A map from *Design a model* (Reference data).",
                          result="Map, hot spot and a model that is ready in less than a second.")}),
    'learn': dict(
        title="Learned models", icon=':material/neurology:', ask="Can a model learn from my records?", picture=art.q_deep,
        text="Learns the temperature from long records, even if the loss is unknown.",
        sub="Useful if speed, voltage or current were recorded instead of the loss.",
        steps=[(art.c_record, "Long records", "Hours of operation: current, voltage, speed and the temperature."),
               (art.c_measure, "Split them", "Most records train the model, one is kept for the check."),
               (art.c_net, "The model learns", "It finds out which history of the inputs leads to which temperature."), _CHECK],
        ask_try="How long must a model remember the load?", try_=try_learn,
        need=[('history', "Many records", "The more different the load, the better."),
              ('sensors', "Signals that decide the heat", "For example current, voltage, speed, coolant."), _NEED[1]],
        get=_GET, words=[*_WORDS[1:4], ("Neural network", "a formula with many adjustable numbers that are set by the training."),
                         ("Training round", "one pass through all training data.")],
        questions={
            'quick': dict(mode='ML', set={}, tut='ml_features', limit=140.0,
                          key=[('Run', None, 'selML', "Kind of model", "A regression is fast and hard to fool; a tree or a "
                                "network follows bends, but needs more data."), _ROLL],
                          title="Is a simple model enough?", get="Answer in seconds", picture=art.q_learn,
                          simple="Learns the relation between the inputs and the temperature within seconds.",
                          example="Stator winding of an electric motor.",
                          need="Records with the inputs and the temperature.", result="Temperature over time and typical error."),
            'long': dict(mode='DL', set={}, tut='dl_window', limit=140.0,
                         key=[('Run', None, 'selDL', "Kind of network", "CNN: fast changes, LSTM: slow heating, both: combination."),
                              _EP, _W, _DEV],
                         title="Can a neural network do better?", get="Learns from long records", picture=art.q_deep,
                         simple="Looks back over a long time. The training takes minutes to hours.",
                         example="Four temperatures of an electric motor; three short training rounds.",
                         need="Long records with different loads.", result="All temperatures and typical errors."),
            'physics': dict(mode='PI', set={}, tut='pi_physics', limit=140.0,
                            key=[('Run', None, 'selPI', "Kind of network", "CNN: fast changes, LSTM: slow heating, both: combination."),
                                 _EP, _W, _DEV,
                                 ('Mdl', 'pinn', 'beta', "Weight of the physics", "0: only the data count. 0.01 is a good start; a "
                                  "large value pulls the answer towards the simple heat path.")],
                            title="And with physics added?", get="Network that knows the heat balance", picture=art.q_physics,
                            simple="A neural network that is corrected by a simple heat path. Helps if data are scarce.",
                            example="Stator winding of an electric motor with its copper loss.",
                            need="Long records and a formula for the loss.", result="Temperature and typical error.")}),
}


#######################################################################################################################
# Functions
#######################################################################################################################
def topic_of(mode, cfg=None):
    """(topic, question) of a mode; if a mode has two questions, the one that matches the settings."""
    hits = [(t, q) for t, d in TOPICS.items() for q, x in d['questions'].items() if x['mode'] == mode]
    if cfg is not None and len(hits) > 1:
        return next((h for h in hits if matches(cfg, TOPICS[h[0]]['questions'][h[1]])), hits[0])
    return hits[0]


def _slot(cfg, path):
    k = path.split('.')
    d = cfg
    for p in k[:-1]:
        d = d.setdefault(p, {})
    return d, k[-1]


def matches(cfg, x):
    """True if the settings of a question are active."""
    return all(d.get(k) == v for d, k, v in ((*_slot(cfg, p), v) for p, v in x['set'].items()))


def apply(cfg, x):
    """Activates a question in the configuration; the data settings stay as they are."""
    cfg['Run']['mode'] = x['mode']
    for p, v in x['set'].items():
        if p != 'Run.datDim':
            d, k = _slot(cfg, p)
            d[k] = v
    if x['mode'] not in A.FIELD_MODES:
        cfg['Dat']['gen']['dOut'] = 1
    elif x['mode'] == 'KR' and int(cfg['Run'].get('datDim', 1) or 1) > 1:   # flat maps and maps with height
        cfg['Dat']['gen']['dOut'] = int(cfg['Run']['datDim'])
