#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         start.py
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
Start page of the Simple view: one tile per question. A tile opens a ready example; own inputs are never replaced.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
from gui import look
from gui.core import forms
from gui.simple import art
from gui.simple.page import example, example_topic
from gui.simple.topics import TOPICS, topic_of
from gui.views.registry import PAGES

import streamlit as st

TOOLS = {'designer': ("Design", "I have no measurement. Can I calculate one?", "Build a circuit, a component or a small device and make data from it.",
                      art.d_start),
         'study': ("Study", "Which setting is best?", "How detailed, how fast and with how much data your model must work.", art.t_detail),
         'compare': ("Compare", "Which model fits best?", "Trains several models with your data and names the best one.", art.t_models),
         'tools-library': ("Library", "Which parts are ready to load?", "Switches, modules, boards and transformers with their data.", art.d_module),
         'tools-thermal': ("Estimate", "How good is my cooling?", "Layers from the chip to the coolant, without any measurement.",
                           art.q_body)}


#######################################################################################################################
# Functions
#######################################################################################################################
def _open(p):
    """Opens a page; the example of a topic is loaded if no own inputs would be lost."""
    if p in TOPICS:
        cur, cfg = example_topic(), forms.cfg()
        if cur is not None and cur != p:
            example(p, next(iter(TOPICS[p]['questions'])), say=False)
        elif cur is None and topic_of(cfg['Run'].get('mode', 'SS'))[0] != p:
            st.toast("Your inputs are kept. *Load example* replaces them by a ready example.", icon=':material/info:')
    st.session_state['_open'] = p


def page():
    st.title("What do you want to know?")
    st.caption("Choose a question. It opens with an example that is ready to run; then put in your own data.")
    p = st.session_state.pop('_open', None)
    if p in PAGES:
        st.switch_page(PAGES[p])
    tiles = [(t, d['title'], d['ask'], d['text'], d['picture']) for t, d in TOPICS.items()] + \
            [(u, *v) for u, v in TOOLS.items() if u in PAGES]
    for r in range(0, len(tiles), 3):
        for (k, small, ask, text, pic), c in zip(tiles[r:r + 3], st.columns(3, gap='medium')):
            with c:
                look.question_card(f"open|{k}", pic(), f"<small>{small}</small><b>{ask}</b><span>{text}</span>"
                                   f"<div class='go'>Open →</div>", f"Open: {ask}", _open, (k,), 'big')
        st.space('xsmall')
    if 'tutorials' in PAGES:
        st.page_link(PAGES['tutorials'], label="Tutorials: complete cases, explained step by step", icon=':material/school:')
