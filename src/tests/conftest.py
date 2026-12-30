#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         conftest.py
# Date:         29.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Settings of the test suite (run with 'python -m pytest src/tests'): the root folder of the repository is on the search
path, matplotlib opens no windows.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use('Agg')

import pytest


@pytest.fixture(autouse=True)
def _no_pages():
    """The list of the GUI pages belongs to one session; without it a button of a single page does not change the page."""
    yield
    if 'gui.views.registry' in sys.modules:
        sys.modules['gui.views.registry'].PAGES.clear()
