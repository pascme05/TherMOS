#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         theory.py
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
Theory of the operating modes with interactive examples (view 'Theory' of a mode page, shown when the mode has an
entry in THEORY). Each function gets the current config and renders equations (st.latex), a short explanation and
explorers: widgets with keys 'th<mode>|…' (not bound to the config), key-figure tiles and charts via style.show.
Use the functions of the toolkit (pre-processing, models, loaders) instead of re-implementing them, cache expensive
calls (st.cache_resource / st.cache_data on a JSON dump of the config) and state units in every label and table.
Reference: PyPowerSim gui/core/theory.py (+ gui/core/toolkit.py), OPTELIA gui/core/theory.py.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
from gui.core import present

import streamlit as st


def _intro(text):
    st.caption(text + " Values start from the current configuration; changes here do not modify it.")


#######################################################################################################################
# Theory per mode: mode -> function(cfg)
#######################################################################################################################
def _lazy(module, fn, *tabs):
    """Imports the theory module only when the view is opened (torch, sklearn, board model). tabs: names of the tabs
    after 'Overview', one per step (cm.section) of the theory function."""
    def run(cfg):
        import importlib
        with present.theory_tabs(['Overview', *tabs]):
            getattr(importlib.import_module(f"gui.core.{module}"), fn)(cfg)
    return run


THEORY = {
    'RC': _lazy('theory_lumped', 'theory_rc', 'Explorer', 'Options'),
    'SS': _lazy('theory_lumped', 'theory_ss', 'Explorer'),
    'SF': _lazy('theory_lumped', 'theory_sf', 'Explorer', 'Coupling'),
    'PO': _lazy('theory_pod', 'theory_po', 'Explorer'),
    'PS': _lazy('theory_pod', 'theory_ps', 'Explorer'),
    'KR': _lazy('theory_kr', 'theory_kr', 'Explorer'),
    'ML': _lazy('theory_dl', 'theory_ml', 'Explorer'),
    'DL': _lazy('theory_dl', 'theory_dl', 'Architecture', 'Windows'),
    'PI': _lazy('theory_dl', 'theory_pi', 'Architecture', 'Example'),
}

