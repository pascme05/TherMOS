#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         inputs.py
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
Input data page: the input files of the configuration (grouped as in adapter.FILE_GROUPS, the group used by the
current settings first) and a browser of any workbook of the input folders (adapter.FOLDERS).
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
from gui import look
from gui.core import forms, present
from gui.core.viz_data import view
from gui.views.project import data_form

import streamlit as st


#######################################################################################################################
# Page
#######################################################################################################################
def page():
    st.title("Input data")
    st.caption("The data sets selected on the Setup page, as stored in data/ (before resampling and normalisation).")
    cfg = forms.cfg()
    with look.more('data', "files, sheets and channels of training and testing", "Data selection", 'database'):
        data_form(cfg)
    with present.panel("What do the data look like?", "Losses and temperatures of the selected data set.", 'table_chart'):
        view(cfg, key='in')
