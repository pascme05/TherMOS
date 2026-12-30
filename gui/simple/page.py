#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         page.py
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
Pages of the Simple view: one page per topic (gui/simple/topics.py) with the tabs Concept, Inputs and Results. The
calculation is the same as in the Expert view (gui/core/runner.py); the configuration is shared by both views.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import adapter as A
from gui import look
from gui.core import config as conf
from gui.core import dataset, exports, facts, files, forms, preview
from gui.core import tutorials as tut
from gui.core import viz_results as vr
from gui.simple import answer as ans
from gui.simple.topics import TOPICS, apply, matches, topic_of
from gui.views.registry import PAGES

# ==============================================================================
# External
# ==============================================================================
import hashlib
import json
import os

import streamlit as st

NOT_INPUT = ('user', 'name', 'config', 'mode', 'plotOut', 'plotMdl', 'plotLog', 'save', 'featRank', 'limT', 'errT')


#######################################################################################################################
# Configuration
#######################################################################################################################
def signature(cfg, mode):
    """Fingerprint of everything that changes the numbers of a mode (settings and data files, not names or limits)."""
    G = cfg[A.RUN_SECTION]
    R = {k: v for k, v in G.items() if k not in NOT_INPUT and k not in A.SEL.values()}
    age = []
    for n in dict.fromkeys(_files(G)):
        try:
            age.append((n, os.path.getmtime(dataset.path(n, G.get('format', 'mat')))))
        except (OSError, TypeError):
            age.append((n, None))
    rest = {k: v for k, v in cfg.items() if k != A.RUN_SECTION}
    return hashlib.md5(json.dumps([mode, G.get(A.SEL[mode]), R, rest, age], sort_keys=True, default=str).encode()).hexdigest()


def _files(G):
    lst = [G.get('teFile'), *(G.get('trFile') or []), *(G.get('vlFile') or [])]
    return [str(n) for n in lst if n]


def example_topic():
    """Topic of the unchanged example of the session, '' for the unchanged standard inputs, None for own inputs."""
    name, cfg = str(st.session_state.get('cfg_name')), forms.cfg()
    try:
        if name == 'default':
            m = cfg['Run'].get('mode', 'SS')
            ref = conf.default_config()
            apply(ref, _question(*topic_of(m, cfg)))
            return '' if signature(cfg, m) == signature(ref, m) else None
        t, q = next((t, q) for t, d in TOPICS.items() for q, x in d['questions'].items() if name == f"tutorials/{x['tut']}")
        x, ref = _question(t, q), conf.merge(conf.default_config(), tut.load(_question(t, q)['tut']))
        apply(ref, x)
        return t if signature(cfg, x['mode']) == signature(ref, x['mode']) else None
    except (StopIteration, KeyError, OSError, ValueError):
        return None


def _question(t, q):
    return TOPICS[t]['questions'][q]


def example(t, q, say=True):
    """Loads the example of a question."""
    x = _question(t, q)
    cfg = tut.load(x['tut'])
    cfg['Run']['limT'] = x['limit']
    apply(cfg, x)
    forms.set_config(cfg, f"tutorials/{x['tut']}")
    st.session_state[f"topic|{t}"] = q
    if say:
        st.session_state[f"goto|{t}"] = 'Inputs'
        st.toast("Example loaded. Press Run.", icon=':material/check:')


def _pick(t, q):
    st.session_state[f"topic|{t}"] = q
    apply(forms.cfg(), _question(t, q))


def current(t):
    """Question of the topic: the chosen one, else the one that fits the configuration, else the first."""
    Q, cfg = TOPICS[t]['questions'], forms.cfg()
    q = st.session_state.get(f"topic|{t}")
    if q in Q:
        return q
    fit = topic_of(cfg['Run'].get('mode', 'SS'), cfg)
    return fit[1] if fit[0] == t else next(iter(Q))


#######################################################################################################################
# Checks
#######################################################################################################################
def checks(cfg, x):
    """What is missing, in plain words: [(level, text)]; an error locks Run."""
    from gui.views.mode import _checks
    G, out, m = cfg[A.RUN_SECTION], [], x['mode']
    want, dim = {'PO': 2, 'PS': 3, 'KR': 2}.get(m, 1), int(G.get('datDim', 1) or 1)
    if not _files(G):
        return [('error', "No data chosen. Choose a file under *Your measurements*, or press *Load example*.")]
    miss = [n for n in _files(G) if dataset.info(n, G.get('format', 'mat'))['kind'] in ('missing', 'error')]
    if miss:
        return [('error', f"The file {facts.listed(miss)} is not in the folder data/. Choose another one, or press *Load example*.")]
    if (want == 1) != (dim == 1) or (m == 'PO' and dim == 3):
        have = {1: "curves over time", 2: "a flat temperature map", 3: "a map with height"}
        return [('error', f"This question needs {have[want]}, but the chosen data are {have[dim]}. Press *Load example* to see "
                          f"suitable data, or choose another file.")]
    if dim == 1:
        inf = dataset.info(_files(G)[0], G.get('format', 'mat'))
        gone = [c for c in [*(G.get('inp') or []), *(G.get('out') or [])] if inf.get('cols') and c not in inf['cols']]
        if gone:
            out.append(('error', f"The column {facts.listed(gone)} is not in the file. Choose the columns under *Your measurements*."))
        if not G.get('inp') or not G.get('out'):
            out.append(('error', "Choose at least one loss and one temperature under *Your measurements*."))
        if m == 'SF' and len(G.get('inp') or []) != len(G.get('out') or []):
            out.append(('error', "Every part needs one loss and one temperature; the numbers of columns differ."))
        elif topic_of(m)[0] == 'several' and len(G.get('out') or []) < 2:
            out.append(('error' if m == 'SF' else 'warning', "This question is about several parts, but only one temperature is chosen."))
        if x['set'].get('Mdl.rc.dep') and not G.get('dep'):
            out.append(('error', "Choose the column with the flow under *Your measurements* (field *Dependence variables*)."))
    if not out:                                                              # everything else the model itself checks
        out = [('error', t) for k, t in _checks(m) if k == 'error']
    if not any(k == 'error' for k, _ in out):
        far = preview.warn(cfg)
        if far:
            out.append(('warning' if m != 'KR' else 'info', ' '.join(far)))
    if preview.same(G):
        out.append(('warning', "Training and test use the same record. The error then does not show how good the model is for another load."))
    if not G.get('teFile'):
        out.append(('warning', "No test data chosen: the model is only compared with the data it learned from."))
    return out


def _notes(notes):
    for lv, text in notes:
        c, i = {'error': ('red', 'error'), 'info': ('blue', 'info')}.get(lv, ('orange', 'warning'))
        st.markdown(f":{c}[:material/{i}:] {text}")


#######################################################################################################################
# Inputs
#######################################################################################################################
def _field(cfg, sec, cat, var, label, hlp):
    """Function drawing one key setting with a plain label."""
    key = forms.wk(f"sq|{sec}|{cat}|{var}")

    def draw():
        if sec == A.RUN_SECTION:
            G = cfg[A.RUN_SECTION]
            if var == 'featRoll':
                G[var] = int(st.toggle(label, bool(G.get(var)), key=key, help=hlp))
                return
            opts = next(d['pick'][1] for d in A.MODES.values() if d.get('pick') and d['pick'][0] == var)
            cur = int(G.get(var) or 1)
            G[var] = st.selectbox(label, list(opts), index=list(opts).index(cur) if cur in opts else 0, format_func=opts.get,
                                  key=key, help=hlp)
            return
        p, G = forms.find(sec, cat, var), conf.slot(cfg, sec, forms.find(sec, cat, var))
        if p['options']:
            opts, cur = list(p['options']), G.get(var, p['default'])
            G[var] = st.selectbox(label, opts, index=opts.index(cur) if cur in opts else 0, key=key, help=hlp,
                                  format_func=lambda k: {0: 'Processor', 1: 'Graphics card, if there is one'}.get(k, k)
                                  if var == 'dev' else p['options'][k])
        elif p['type'] == 'int':
            G[var] = int(st.number_input(label, 1, None, max(int(G.get(var) or 1), 1), key=key, help=hlp))
        else:
            G[var] = float(st.number_input(label, 0.0, None, float(G.get(var) or 0), step=forms._step(float(G.get(var) or 0)),
                                           format='%g', key=key, help=hlp))
    return draw


def _rating(cfg, var, label, default, hlp, step):
    def draw():
        G = cfg[A.RUN_SECTION]
        G[var] = float(st.number_input(label, 0.1, None, float(G.get(var) or default), step=step, format='%g', key=forms.wk(f"sq|Run|{var}"),
                                       help=hlp))
    return draw


def _summary(cfg, x):
    """What the chosen data are: files, sheets, channels."""
    G = cfg[A.RUN_SECTION]
    sheet = int(G.get('datSep', 1) or 1) == 2
    tr, te = (G.get('trSheet'), G.get('teSheet')) if sheet else (G.get('trID'), G.get('teID')) \
        if int(G.get('datSep', 1) or 1) == 3 else (G.get('trFile'), G.get('teFile'))
    te = facts.listed(te) if isinstance(te, (list, tuple)) else te
    tr = [str(v) for v in tr or []]
    look.listing([
        ('folder', facts.listed(dict.fromkeys(_files(G))) or "no file", "File in the folder data/."),
        ('school', f"Learns from {facts.listed(tr) if len(tr) < 7 else f'{len(tr)} records'}" if tr else "Learns from all other records",
         "Training data."),
        ('fact_check', f"Is checked with {te}" if te else "Is not checked with a second record", "Test data, also used for the training." if preview.same(G) else "Test data, unknown to the model.")] +
        ([('input', facts.listed(G.get('inp') or []) or "none", "Inputs, usually the losses."),
          ('thermostat', facts.listed(G.get('out') or []) or "none", "Temperatures to predict.")]
         if int(G.get('datDim', 1) or 1) == 1 else [('grid_on', "All points of the map", "Heat sources and temperatures.")]))


def inputs(t, q):
    from gui.views.project import data_form
    cfg, T, x = forms.cfg(), TOPICS[t], _question(t, q)
    look.questions(t, {k: {**v, 'picture': v['picture']()} for k, v in T['questions'].items()}, q, lambda v: _pick(t, v),
                   lambda: example(t, q))
    place = st.container()                                                   # what is missing, above the fields
    with look.box(f"data-{t}", "Your measurements", "What the model learns from and what it is checked with.", 'database'):
        c1, c2 = st.columns([3, 2], gap='large')
        with c1:
            preview.show(cfg, f"prev-{t}")
        with c2:
            _summary(cfg, x)
            st.caption("The files lie in the folder **data/** of the toolkit: " + ("one table per sheet with the columns *time*, *id*, the "
                       "losses and the temperatures." if int(cfg['Run'].get('datDim', 1) or 1) == 1 else "one .mat file for each field simulation."))
            if 'data' in PAGES:
                st.page_link(PAGES['data'], label="Look at the data", icon=':material/show_chart:')
    with look.more(f"form-{t}", "files, records and columns", "Choose other data", 'folder_open'):
        data_form(cfg)

    key = [k[:3] for k in x['key']]
    groups = [('tune', "Model", "How detailed the model is.", [_field(cfg, *k) for k in x['key']]),
              ('verified', "When is the answer good?", "Sets the traffic light; no new calculation is needed.",
               [_rating(cfg, 'limT', "Highest allowed temperature [°C]", facts.LIMIT, "Limit of the part, for example 125 °C for a "
                        "chip or 155 °C for a winding.", 5.0),
                _rating(cfg, 'errT', "Accepted error [% of the heating]", facts.TOL, "Average error the model may have. 5 % of a "
                        "heating of 60 K are 3 K.", 1.0)])]
    further = []
    d = A.MODES[x['mode']]
    for sec, cats in ((d['section'], d.get('cats')), *((s, None) for s in d.get('extra', []))):
        for cat in dict.fromkeys(p['cat'] for p in forms.schema()[sec]):
            ps = [p for p in forms.schema()[sec] if p['cat'] == cat and (cats is None or cat in cats)
                  and (sec, cat, p['var']) not in key and (sec, cat, p['var']) != ('Dat', 'gen', 'dOut')
                  and forms.visible(sec, p, cfg)]
            if ps:
                _, title, sub = forms.CARDS.get((sec, cat), ('', forms.CATEGORY_TITLES.get(cat, cat), 'Settings of this model.'))
                further.append(('settings', title, sub, [lambda s=sec, p=p: forms.param(s, p, cfg) for p in ps]))
    look.settings(t, groups, further, "rarely needed; the values of the example work for most cases")
    notes = checks(cfg, x)
    with place:
        _notes(notes)
    return notes


#######################################################################################################################
# Results
#######################################################################################################################
def _runs(m):
    """Results of a mode that can be opened: {key: label}, the one of this session first."""
    r = st.session_state.runs.get(m)
    out = {'session': f"Latest result · {r['time'][11:16]}"} if r and not r.get('error') else {}
    own = {os.path.normpath(f) for f in (r or {}).get('folders') or []} if out else set()
    root = A.results_root(forms.cfg())
    for f in files.list_runs('', root=root) if os.path.isdir(root) else []:
        meta = files.run_meta(f)
        if meta and meta.get('mode') == m and not meta.get('error') and os.path.normpath(f) not in own:
            out[f] = f"{os.path.basename(root)} · {str(meta.get('time', ''))[:16]}"
    return out


def result(run, q, cfg, key):
    """Answer of one run; a run that cannot be shown is explained instead."""
    try:
        a = ans.answer(run, q, cfg)
    except Exception as e:
        st.warning(f"This result cannot be shown in the Simple view ({type(e).__name__}: {e}). Run it again, or open it in the "
                   f"Expert view.", icon=':material/warning:')
        return
    key = f"{key}|{abs(hash(run.get('time'))) % 10 ** 8}"                     # charts of another run are not reused
    look.result(a, key)
    with look.box(f"export-{key.replace('|', '-')}", "Use the model in another program", exports.HEAD[1], 'download'):
        c1, c2 = st.columns([3, 1], vertical_alignment='center')
        c1.markdown("Every row holds one number with its unit and its meaning. The numbers belong to the time step and the units of the "
                    "training data.")
        with c2:
            exports.button(run, key)
    with look.more(f"files-{key.replace('|', '-')}", "for reports and for experts", "Figures, files and log", 'folder'):
        vr.gallery(run, key=f"{key}|gal")
        if run.get('log'):
            st.code(run['log'], language=None, height=300)


def results(t, x, cfg, side):
    m = x['mode']
    opts = _runs(m)
    if not opts:
        with look.box(f"none-{t}", "No result yet", "The answer appears here.", 'hourglass_empty'):
            st.markdown("Press **Run** at the bottom.")
        return
    with side:
        pick = st.selectbox("Result", list(opts), format_func=opts.get, key=f"pick|{m}", label_visibility='collapsed',
                            help="Earlier results of this project.") if len(opts) > 1 else next(iter(opts))
    run = st.session_state.runs[m] if pick == 'session' else files.load_run(pick)
    if run and run.get('data') is not None:
        result(run, x, cfg, f"r-{m}")
    else:
        st.info("This result holds figures only; open it in the Expert view, or run it again.")


#######################################################################################################################
# Run
#######################################################################################################################
def _run(t, x, cfg):
    """Calculates in this page run; afterwards the page shows the result."""
    from gui.core.runner import run_mode
    m = x['mode']
    with st.status(f"Calculating: {x['title']}", expanded=True) as status:
        box = st.empty()
        run = run_mode(cfg, m, forms.schema(), stream=lambda s: box.code(s[-3000:], language=None, height=220))
        status.update(label="Finished" if not run['error'] else "The calculation stopped", expanded=False,
                      state='error' if run['error'] else 'complete')
    st.session_state.runs[m] = run
    try:
        files.save_run(run)
    except Exception as e:
        st.toast(f"The result could not be stored: {e}", icon=':material/warning:')
    if not run['error']:
        st.session_state[f"goto|{t}"] = 'Results'
        st.session_state.pop(f"pick|{m}", None)
        st.rerun()


def _bar(t, x, cfg, step, notes):
    ss, m = st.session_state, x['mode']
    if step == 'Concept':
        look.run_bar(t, ":blue[:material/arrow_forward:] **Next:** choose your question and check the inputs.",
                     lambda: ss.update({f"goto|{t}": 'Inputs'}), label="To the inputs")
        return
    last = ss.runs.get(m)
    last = None if last and last.get('error') else last
    n = sum(lv == 'error' for lv, _ in notes)
    fresh = bool(last) and signature(last['setup'], m) == signature(cfg, m)
    if n:
        say = f":red[:material/error:] **{n} input{'s' if n > 1 else ''} to correct** before the calculation can start" + \
              (" (see above)." if step == 'Inputs' else " (see Inputs).")
    elif fresh:
        say = ":green[:material/check_circle:] The latest result belongs to these inputs."
    elif last:
        say = ":orange[:material/refresh:] **The inputs have changed** since the latest result."
    elif m in ('DL', 'PI'):
        say = ":green[:material/check_circle:] **Ready.** The training takes minutes; with many rounds it can take hours."
    else:
        say = ":green[:material/check_circle:] **Ready.** Press Run; it takes a few seconds, for a large map some minutes."
    look.run_bar(t, say, lambda: ss.update({f"start|{t}": True}), ready=not n, again=bool(last), fresh=fresh)


#######################################################################################################################
# Page
#######################################################################################################################
def make_page(t):
    def page():
        T, cfg, ss = TOPICS[t], forms.cfg(), st.session_state
        q = current(t)
        x = _question(t, q)
        if cfg['Run'].get('mode') != x['mode'] or not matches(cfg, x) or x['mode'] == 'KR':
            apply(cfg, x)
        st.title(T['title'])
        st.caption(T['text'])
        top = st.container()
        with top:
            step = look.tabs(t)
        notes = []
        if ss.pop(f"start|{t}", False) and not any(lv == 'error' for lv, _ in checks(cfg, x)):
            _run(t, x, cfg)
        last = ss.runs.get(x['mode'])
        if last and last.get('error') and signature(last['setup'], x['mode']) == signature(cfg, x['mode']):
            st.error(f"The calculation stopped: {last['error'].splitlines()[0]}", icon=':material/error:')
            with st.expander("Details"):
                st.code(last['error'] + "\n\n" + (last.get('log') or '')[-5000:], language=None)
        if step == 'Concept':
            look.concept(t, "How it works", T['sub'], [(p(), a, b) for p, a, b in T['steps']], (T['ask_try'], T['try_']), T['need'],
                         T['get'], T['words'])
        elif step == 'Inputs':
            notes = inputs(t, q)
        else:
            notes = checks(cfg, x)
            results(t, x, cfg, st.columns([4, 2])[1])
        _bar(t, x, cfg, step, notes)

    page.__name__ = f"topic_{t}"
    return page
