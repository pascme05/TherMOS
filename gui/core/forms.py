#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         forms.py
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
This function generates the parameter forms of the GUI from the schema. Every parameter is edited in place in the
session configuration (st.session_state.cfg). Values with unit '%' are fractions in the configuration and shown as
percent in the form. With the expert mode off only the basic parameters that have an effect for the current
settings are shown; hidden parameters keep their value.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import adapter as A
from gui import look
from gui.core import terms
from gui.core.config import default_config, load_schema, merge, slot
from gui.core.help import CATEGORY_TITLES, RELEVANT, key as help_key, is_basic, is_active

# ==============================================================================
# External
# ==============================================================================
import math

import streamlit as st

WIDGET_PREFIXES = ('p|', 'g|', 'sb|name', 'sb|pick', 'sq|', 'topic|')
# (section, category) -> role (colour), title and purpose of the card; other categories: green card of a model
CARDS = {
    ('Exp', 'gen'): ('orange', "Time and start values", "Time step of the data and start value of the temperatures."),
    ('Dat', 'gen'): ('orange', "Position of heat source and probe", "Points where the toolkit reads the field data."),
    ('Par', 'gen'): ('grey', "Scaling", "How the toolkit scales the data before the training."),
    ('Par', 'loss'): ('orange', "Losses that change with temperature", "Correction of the losses with the temperature."),
    ('Mdl', 'gen'): ('grey', "Fit and search", "When the fit stops and if it searches for the best order."),
    ('Mdl', 'rc'): ('green', "RC network", "Number of RC pairs and how the losses heat each temperature."),
    ('Mdl', 'ss'): ('green', "State space", "Order of the linear model and how the toolkit fits it."),
    ('Mdl', 'sf'): ('green', "Coupled network", "How the heat sources are connected and fitted."),
    ('Mdl', 'pod'): ('green', "Temperature patterns (POD)", "Number of patterns and how the toolkit fits them."),
    ('Mdl', 'kr'): ('green', "Krylov reduction", "Size of the reduced model and the load between two samples."),
    ('Mdl', 'dl'): ('violet', "Training of the network", "Window, training rounds, learning rate and patience."),
}


#######################################################################################################################
# Session
#######################################################################################################################
def schema():
    if 'schema' not in st.session_state:
        st.session_state.schema = load_schema()
    return st.session_state.schema


def set_config(cfg, name):
    """Replaces the session configuration; the widgets are re-initialised from it."""
    st.session_state.cfg = merge(default_config(), cfg)
    st.session_state.cfg_name = name
    _renew()
    for k in [k for k in st.session_state if isinstance(k, str) and k.startswith(WIDGET_PREFIXES)]:
        del st.session_state[k]


def _renew():
    """New widget keys: the browser keeps the old value of a field as long as its key stays the same."""
    st.session_state['_wk'] = st.session_state.get('_wk', 0) + 1


def wk(key):
    """Key of a widget that shows a value of the configuration; it changes when a configuration is loaded."""
    return f"{key}|{st.session_state.get('_wk', 0)}"


def cfg():
    if 'cfg' not in st.session_state:
        set_config(default_config(), 'default')
    return st.session_state.cfg


def expert():
    """Expert mode: all parameters are shown (toggle in the sidebar)."""
    return bool(st.session_state.get('expert', False))


def find(section, cat, var):
    for p in schema()[section]:
        if p['cat'] == cat and p['var'] == var:
            return p
    raise KeyError(f"{section}.{cat}.{var}")


#######################################################################################################################
# Widgets
#######################################################################################################################
def _step(v):
    """Step size of a number input in the order of magnitude of the value."""
    if not v:
        return 0.01
    return 10.0 ** math.floor(math.log10(abs(v))) / 10


def words(p, v):
    """Value of a parameter as the user reads it: word of the option, percent, unit."""
    if v in (None, ''):
        return 'empty'
    if p['options'] and v in p['options']:
        return p['options'][v]
    if p['type'] == 'bool':
        return 'on' if v else 'off'
    if isinstance(v, (int, float)):
        return f"{100 * v:g} %" if p['percent'] else f"{v:g}" + (f" {p['unit']}" if p['unit'] else '')
    return str(v)


def _help(section, p, active=True):
    """Question mark of a parameter: explanation, words of the options, default and name in the setup file."""
    txt = [p['desc'] or str(p['name'])]
    if p.get('means'):
        txt.append(terms.option_lines(p['means']))
    if p['optional']:
        txt.append("You can leave this field empty.")
    if not active:
        txt.append("**Not used now.** The present settings do not need this value.")
    txt.append(f"Default: **{words(p, p['default'])}**. Name in the setup file: `{help_key(section, p)}`")
    return '\n\n'.join(txt)


def param(section, p, c=None, disabled=False):
    """Widget of one parameter, the value is written back into the configuration."""
    c = c or cfg()
    store = slot(c, section, p)
    cur = store.get(p['var'], p['default'])
    key = wk(f"p|{section}|{p['cat']}|{p['var']}")
    unit = '%' if p['percent'] else p['unit']
    label = str(p['name']) + (f" [{unit}]" if unit else '')
    hlp = _help(section, p, is_active(section, p, c))

    # Options
    if p['options']:
        keys = list(p['options'])
        if cur not in keys:
            keys = [cur] + keys
        val = st.selectbox(label, keys, index=keys.index(cur), key=key, help=hlp, disabled=disabled,
                           format_func=lambda k: p['options'].get(k, f"Unknown value ({k})"))

    # Boolean
    elif p['type'] == 'bool':
        val = st.toggle(label, value=bool(cur), key=key, help=hlp, disabled=disabled)

    # Integer
    elif p['type'] == 'int':
        v = None if cur is None else int(round(float(cur)))
        val = st.number_input(label, value=v, step=1, key=key, help=hlp, disabled=disabled)

    # Float
    elif p['type'] == 'float':
        try:
            v = None if cur is None else float(cur) * (100 if p['percent'] else 1)
        except (TypeError, ValueError):
            v = None
        if v is None and not p['optional']:
            v = 0.0
        val = st.number_input(label, value=v, step=_step(v), format='%g', key=key, help=hlp, disabled=disabled)
        if val is not None and p['percent']:
            val = round(val / 100, 12)

    # Text
    else:
        val = st.text_input(label, value='' if cur is None else str(cur), key=key, help=hlp, disabled=disabled)
        val = val.strip() or (None if p['optional'] else '')

    store[p['var']] = val
    return val


def visible(name, p, c=None):
    """Parameter shown in the form (all in the expert mode, else the basic ones that have an effect)."""
    c = c or cfg()
    return expert() or (is_basic(name, p) and is_active(name, p, c))


def section(name, cats=None, cols=3, exclude=()):
    """
    Form of a config section grouped by category. Parameters that have no effect with the present settings are in one
    folded box at the end (expert mode) or hidden (basic mode).
    """
    c = cfg()
    if name not in schema():
        st.info(f"No parameters for section '{name}' in the schema (adapter.SHEETS).")
        return
    params = [p for p in schema()[name] if (cats is None or p['cat'] in cats) and p['var'] not in exclude
              and not (name == A.RUN_SECTION and p['var'] in A.RUN)]
    shown = [p for p in params if visible(name, p, c)]
    hidden = len(params) - len(shown)
    n, rest = 0, []
    order = dict.fromkeys(p['cat'] for p in params)
    for cat in sorted(order, key=lambda k: k == 'gen') if name == 'Mdl' else order:      # the model first
        rel = RELEVANT.get(name, {}).get(cat)
        used = True if rel is None else bool(rel(c))
        cat_params = [p for p in shown if p['cat'] == cat]
        off = [p for p in cat_params if not used or not is_active(name, p, c)]
        if off:
            rest.append((CARDS.get((name, cat), (0, CATEGORY_TITLES.get(cat, cat)))[1], off))
        cat_params = [p for p in cat_params if p not in off]
        if not cat_params:
            continue
        role, title, sub = CARDS.get((name, cat), ('green', CATEGORY_TITLES.get(cat, cat), 'Settings of this model.'))
        n += 1
        with look.card(role, f"{name}-{cat}", title, sub, num=n):
            _rows(name, cat_params, cols, c)
    if rest and expert():
        num = sum(len(ps) for _, ps in rest)
        with look.more(f"{name}-off", f"{num} settings without effect on this model at present",
                       "Not used now", 'visibility_off'):
            for title, ps in rest:
                st.markdown(f"**{title}**")
                _rows(name, ps, cols, c)
    elif hidden or rest:
        num = hidden + sum(len(ps) for _, ps in rest)
        st.caption(f":material/visibility_off: {num} more settings keep their present values. The *Expert* view in the "
                   f"sidebar shows them.")


def _rows(name, params, cols, c):
    """Fields of a card on one grid."""
    for i in range(0, len(params), cols):
        for g, p in zip(st.columns(cols, gap='medium', vertical_alignment='bottom'), params[i:i + cols]):
            with g:
                param(name, p, c)


def reset_section(name, label='Reset to defaults'):
    """Button restoring the defaults of a section (run settings are kept)."""
    if st.button(label, key=f"reset|{name}", icon=':material/restart_alt:', type='tertiary'):
        d = default_config().get(name, {})
        if name == A.RUN_SECTION:
            d = {**d, **{k: v for k, v in st.session_state.cfg[name].items() if k in A.RUN}}
        st.session_state.cfg[name] = d
        for k in [k for k in st.session_state if isinstance(k, str) and k.startswith(f"p|{name}|")]:
            del st.session_state[k]
        _renew()
        st.rerun()


def value(section, cat, var):
    return slot(cfg(), section, find(section, cat, var))[var]


def option_label(section, cat, var):
    """Label of the selected option of a parameter, e.g. for summaries and workflow charts."""
    p = find(section, cat, var)
    v = value(section, cat, var)
    return p['options'].get(v, str(v)) if p['options'] else str(v)
