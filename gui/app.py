#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         app.py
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
Browser GUI of the toolkit (runs locally). Start with 'python start_gui.py' or 'streamlit run gui/app.py' from the
root folder of the repository.
One switch in the sidebar selects the view, both use the same configuration and the same calculation:
    Simple:     start page, one page per topic (gui/simple) with concept, inputs and results, data, results, tools, help
    Expert:     1) Project:     run settings, input files, shared parameters; input data
                2) Modes:       workflow, parameters, inputs, theory, run and results of every operating mode
                3) Tools:       theory and calculators, comparison of the models, study
                4) Results:     browser of all results folders
                5) Help:        tutorials, documentation (README.md) and parameter reference
The configuration is saved and loaded as JSON (sidebar); config workbooks can be imported. Look: gui/look.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from gui import adapter as A
for p in [os.path.normpath(os.path.join(ROOT, s)) for s in A.SRC_PATHS]:
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st
from streamlit.delta_generator_singletons import context_dg_stack

from gui import look
from gui.core import config as conf
from gui.core import forms, present
from gui.core import tutorials as tut
from gui.simple import design
from gui.simple import page as simple
from gui.simple import start
from gui.simple import study as study1
from gui.simple.topics import TOPICS, topic_of
from gui.views import project, inputs, mode, results, docs, tutorials, study, compare, designer
from gui.views.registry import PAGES
from gui.core.terms import tip

#######################################################################################################################
# Page
#######################################################################################################################
_logo = os.path.join(ROOT, A.LOGO) if A.LOGO else ''
_icon = '_icon'.join(os.path.splitext(_logo)) if _logo else ''
_icon = _icon if os.path.isfile(_icon) else None
st.set_page_config(page_title=A.NAME, page_icon=_icon, layout='wide', initial_sidebar_state='expanded')
if os.path.isfile(_logo):
    st.logo(_logo, size='large', icon_image=_icon)
look.setup()
present.reset()
forms.cfg()
st.session_state.setdefault('runs', {})
st.session_state.setdefault('expert', False)                                  # Simple view first


#######################################################################################################################
# Sidebar: configuration
#######################################################################################################################
def _import(upload):
    """Imports an uploaded JSON config or config workbook (once per file)."""
    if upload is None or st.session_state.get('imported') == upload.file_id:
        return
    try:
        name = os.path.splitext(upload.name)[0]
        if upload.name.lower().endswith('.json'):
            cfg = conf.from_json(upload.getvalue().decode('utf-8'))
        else:
            cfg = conf.from_xlsx(upload.getvalue(), forms.schema())
        forms.set_config(cfg, name)
        st.session_state.imported = upload.file_id
        st.toast(f"Configuration '{name}' imported", icon=':material/check:')
        st.rerun()
    except Exception as e:
        st.session_state.imported = upload.file_id
        st.sidebar.error(f"Import failed: {e}")


def _config():
    """Load, save, import and reset of the configuration."""
    saved = conf.list_configs()
    c1, c2 = st.columns([3, 2], vertical_alignment='bottom')
    with c1:
        pick = st.selectbox("Saved configs", saved, index=saved.index(st.session_state.cfg_name)
                            if st.session_state.cfg_name in saved else 0, key=forms.wk('sb|pick'), help=tip("Saved configs"))
    with c2:
        if st.button("Load", icon=':material/folder_open:', width='stretch', disabled=not saved):
            forms.set_config(conf.read_config(pick), pick)
            st.toast(f"Configuration '{pick}' loaded", icon=':material/check:')
            st.rerun()
    c1, c2 = st.columns([3, 2], vertical_alignment='bottom')
    with c1:
        name = st.text_input("Save as", value=st.session_state.cfg_name, key=forms.wk('sb|name'), help=tip("Save as"))
    with c2:
        if st.button("Save", icon=':material/save:', width='stretch', type='primary'):
            f = conf.save_config(st.session_state.cfg, name)
            st.session_state.cfg_name = os.path.splitext(os.path.basename(f))[0]
            st.toast(f"Saved to {A.CONFIG_DIR}/{os.path.basename(f)}", icon=':material/check:')
            st.rerun()
    st.download_button("Download JSON", conf.to_json(st.session_state.cfg),
                       file_name=f"{st.session_state.cfg_name}.json", mime='application/json',
                       icon=':material/download:', width='stretch')
    _import(st.file_uploader("Import config (.json or .xlsx)", type=['json', 'xlsx'], key='sb|up',
                             help=tip("Import config (.json or .xlsx)")))
    if st.button("Reset all to defaults", icon=':material/restart_alt:', type='tertiary'):
        forms.set_config(conf.default_config(), 'default')
        st.rerun()


#######################################################################################################################
# Sidebar: menu and view
#######################################################################################################################
def _links(pages):
    for p in pages:
        st.page_link(p)


def _head(text):
    st.markdown(f"<div class='nav-head'>{text}</div>", unsafe_allow_html=True)


def _switch():
    """One switch for the whole GUI; the open topic or mode stays open in the other view."""
    ss = st.session_state

    def pick():
        ss['expert'] = ss['view_mode'] == 'Expert'

    ss['view_mode'] = 'Expert' if ss['expert'] else 'Simple'
    st.segmented_control("View", ['Simple', 'Expert'], key='view_mode', on_change=pick, required=True, width='stretch',
                         label_visibility='collapsed',
                         help="**Simple:** the question, the key settings and one clear answer.\n\n**Expert:** all parameters, "
                              "charts, tables and equations. The numbers are the same in both views.")


def _sidebar(P, cur):
    ex, runs = st.session_state['expert'], st.session_state.runs
    with st.sidebar:
        with st.container(key='nav', gap=None):
            if ex:
                _head("Project")
                _links([P[k] for k in ('home', 'data', 'designer', 'tools-library', 'results') if k in P])
                _head("Operating modes")
                _links([P[m] for m in A.MODES] + [P['compare'], P['study']])
            else:
                _links([P['home']])
                _head("Questions")
                _links([P[t] for t in TOPICS] + [P['compare'], P['study']])
                _head("Project")
                _links([P[k] for k in ('designer', 'data', 'tools-library', 'results') if k in P])
            for title, group in (('Theory & Tools' if ex else 'Tools', [P[u] for u in A.TOOLS if u in P and u not in ('tools-library', 'tools-board')]),
                                 ('Help', [P[k] for k in ('tutorials', 'docs') if k in P])):
                with st.expander(title, expanded=any(p.url_path == cur.url_path for p in group)):
                    _links(group)
        _head("Configuration" if ex else "Saved inputs")
        with st.popover(st.session_state.cfg_name, icon=':material/tune:', width='stretch',
                        help="Active configuration: load, save, import or reset."):
            _config()
        _head("View")
        _switch()
        if runs and ex:
            _head("Runs in this session")
            for m, r in sorted(runs.items()):
                icon = ':material/error:' if r.get('error') else ':material/check_circle:'
                st.caption(f"{icon} {conf.MODE_TITLES[m]} · {r['time'][11:]} · {r['duration']:.0f} s")
        st.caption(f"**{A.NAME}** · {A.TITLE}  \n{getattr(A, 'COPYRIGHT', '')}")


#######################################################################################################################
# Navigation
#######################################################################################################################
def _pages():
    """Pages of this session; both views register the same pages, so every address works in both."""
    ex = st.session_state['expert']
    P = {'home': st.Page(project.page if ex else start.page, title='Setup' if ex else 'Start', default=True,
                         icon=':material/settings:' if ex else ':material/home:')}
    P.update({t: st.Page(simple.make_page(t), title=d['title'], icon=d['icon'], url_path=f"topic-{t}")
              for t, d in TOPICS.items()})
    P.update({m: st.Page(mode.make_page(m), title=f"{m} · {d['title']}", icon=d['icon'], url_path=f"mode{m}")
              for m, d in A.MODES.items()})
    P['compare'] = st.Page(compare.page, title='Compare models' if ex else 'Which model fits best?', icon=':material/leaderboard:',
                           url_path='compare')
    P['study'] = st.Page(study.page if ex else study1.page, title='Study' if ex else 'Which setting is best?', icon=':material/tune:', url_path='study')
    P['designer'] = st.Page(designer.page if ex else design.page, title='Model designer' if ex else 'Design a model',
                            icon=':material/view_in_ar:', url_path='designer')
    P['data'] = st.Page(inputs.page, title='Input data' if ex else 'Data', icon=':material/table_chart:', url_path='data')
    P['results'] = st.Page(results.page, title='Results browser' if ex else 'Results', icon=':material/folder_data:',
                           url_path='results')
    for url, (mod, title, icon) in A.TOOLS.items():
        try:
            P[url] = st.Page(__import__(f"gui.views.tools.{mod}", fromlist=['page']).page, title=title, icon=icon, url_path=url)
        except ImportError as e:                                              # a tool page that is not available is skipped
            st.sidebar.caption(f"{title}: {e}")
    if tut.TUTORIALS:
        P['tutorials'] = st.Page(tutorials.page, title='Tutorials', icon=':material/school:', url_path='tutorials')
    P['docs'] = st.Page(docs.page, title='Documentation', icon=':material/menu_book:', url_path='docs')
    return P


def _other(P, cur):
    """Page of the present view that belongs to a page of the other view: topic and mode show the same model."""
    ss = st.session_state
    if ss['expert']:
        t = next((t for t in TOPICS if P[t].url_path == cur.url_path), None)
        if t:
            m = TOPICS[t]['questions'][simple.current(t)]['mode']
            ss[f"goto|{m}"] = {'Results': 'Results', 'Inputs': 'Parameters'}.get(ss.get(f"at|{t}"), 'Workflow')
            return P[m]
        return None
    m = next((m for m in A.MODES if P[m].url_path == cur.url_path), None)
    if m:
        t, q = topic_of(m, forms.cfg())
        ss[f"topic|{t}"] = q
        ss[f"goto|{t}"] = {'Results': 'Results', 'Parameters': 'Inputs', 'Inputs': 'Inputs',
                           'Run': 'Inputs'}.get(ss.get(f"view|{m}"), 'Concept')
        return P[t]
    return None


P = _pages()
PAGES.clear()
PAGES.update(P)
cur = st.navigation(list(P.values()), position='hidden')
to = _other(P, cur)
if to is not None:
    st.switch_page(to)
_sidebar(P, cur)
_stack = context_dg_stack.get()
try:
    cur.run()
finally:                                                                      # steps of a tools page that are still open
    context_dg_stack.set(_stack)
if st.session_state['expert']:
    st.caption(f"{A.NAME} — {A.TITLE} · {getattr(A, 'COPYRIGHT', '')}")
