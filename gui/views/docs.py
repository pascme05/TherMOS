#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         docs.py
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
Documentation page: renders the README (one tab per chapter) and a searchable reference of all parameters.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
from gui import adapter as A
from gui.core import forms
from gui.core.config import ROOT
from gui.core.help import BASIC, key as help_key
from gui.core import present
from gui.core.style import table
from gui.core.terms import tip

import os
import re
from urllib.parse import unquote

import pandas as pd
import streamlit as st

DOC = os.path.join(ROOT, getattr(A, 'DOC', 'README.md'))


#######################################################################################################################
# Functions
#######################################################################################################################
def text(md):
    """Markdown with the pictures of the repository; the browser cannot open local files."""
    md = re.sub(r'(?m)^(#+) ', r'#\1 ', md)                                              # smaller than the box title
    for i, part in enumerate(re.split(r'(?m)^!\[.*?\]\((.+?)\)\s*$', md)):
        if i % 2 == 0:
            st.markdown(re.sub(r'\[([^\]]+)\]\(#[^)]*\)', r'*\1*', part))                 # links to other chapters
        elif os.path.isfile(os.path.join(ROOT, unquote(part))):
            st.image(os.path.join(ROOT, unquote(part)), width=720)


#######################################################################################################################
# Page
#######################################################################################################################
def page():
    st.title("Documentation")
    chapters = []
    if os.path.isfile(DOC):
        chapters = re.split(r'(?m)^# ', open(DOC, encoding='utf-8').read())[1:]
    titles = [c.split('\n', 1)[0].strip() for c in chapters] + ['Parameter reference']
    tabs = st.tabs(titles)
    for tab, c in zip(tabs, chapters):
        with tab, present.panel(c.split('\n', 1)[0].strip(), "Chapter of the README.", 'menu_book'):
            text(c.split('\n', 1)[1] if '\n' in c else '')
    with tabs[-1], present.panel("Parameter reference", "Every setting with its meaning. The numbers after the options stand in the setup file.", 'manage_search'):
        q = st.text_input("Search", placeholder="name, variable or text", key='doc|q', help=tip("Search"))
        rows = []
        for sec, ps in forms.schema().items():
            for p in ps:
                k = help_key(sec, p)
                rows.append({'key': k, 'name': p['name'], 'unit': '%' if p['percent'] else (p['unit'] or ''),
                             'level': 'basic' if not BASIC or k in BASIC else 'expert',
                             'options': '; '.join(f"{b} = {a}" for a, b in p['options'].items()) if p['options']
                             else '', 'help': p['desc'] or ''})
        df = pd.DataFrame(rows)
        if q:
            df = df[df.apply(lambda r: q.lower() in ' '.join(map(str, r.values)).lower(), axis=1)]
        st.caption(f"{len(df)} parameters")
        table(df, hide_index=True, height=560, column_config={
            'help': st.column_config.TextColumn('help', width='large'),
            'options': st.column_config.TextColumn('options', width='medium')})
