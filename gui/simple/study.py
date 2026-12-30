#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         study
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
Study in the Simple view: which setting is good enough? One setting changes, the model is trained and checked with every value,
and the page names the cheapest value with an accepted error. Calculation: gui/core/tune.py; the Study of the Expert view has
grids, optimisation and feature selection.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import adapter as A
from gui import look
from gui.core import compare as C
from gui.core import facts, forms, preview
from gui.core import tune as T
from gui.core import tutorials as tut
from gui.core.terms import tip
from gui.simple import art
from gui.views.compare import _kel, _sec, _stamp, _title, two
from gui.views.registry import PAGES

# ==============================================================================
# External
# ==============================================================================
import time

import numpy as np
import plotly.graph_objects as go
import streamlit as st

K = 'study'
Q = {
    'detail': dict(title="How detailed must my model be?", get="Smallest model that is accurate enough", picture=art.t_detail,
                   simple="A detailed model needs more memory and cleaner data. Often a few RC pairs are enough.",
                   example="Heat sink with two devices: from 1 to 6 RC pairs.", need="Your data and the accepted error.",
                   result="The smallest number with an accepted error.", tut='design_study', mode='SF', axis="detail of the model"),
    'step': dict(title="How large may the time step be?", get="Longest step that is accurate enough", picture=art.t_step,
                 simple="A long time step saves computing time on the controller, but it misses fast changes of the load.",
                 example="Heat sink with two devices: one point every 2 to 100 s.", need="Your data and the accepted error.",
                 result="The longest time step with an accepted error.", tut='design_study', mode='SF', axis="time step"),
    'data': dict(title="How long must I measure?", get="Shortest training with a good result", picture=art.t_data,
                 simple="A thermal test takes hours. See how much of your record the model really needs.",
                 example="Heat sink with two devices: 10 to 100 % of the record.", need="Your data and the accepted error.",
                 result="The smallest amount of training data with an accepted error.", tut='design_study', mode='SF', axis="training data"),
    'inputs': dict(title="Which signals do I need?", get="Inputs that matter and inputs you can save", picture=art.t_inputs,
                   simple="Every input needs a sensor or a loss model. The study leaves out one input at a time.",
                   example="Transformer: loss of both windings and of the core.", need="Data with at least two inputs.",
                   result="How much the error grows without each input.", tut='ss_order', mode='SS', axis="input that is left out")}


#######################################################################################################################
# Concept
#######################################################################################################################
def _try():
    """Heat path with four time constants, copied by a model with fewer RC pairs."""
    from scipy.optimize import nnls
    t = np.geomspace(0.02, 1500, 160)
    y = sum(r * (1 - np.exp(-t / a)) for r, a in ((12, 0.2), (18, 3), (14, 30), (16, 300)))
    c1, c2 = st.columns([1, 2], gap='large', vertical_alignment='center')
    with c1:
        n = st.slider("Number of RC pairs", 1, 6, 1, key='try|studyK', help="Steps of the copied heat path. Every pair adds one resistance and one heat store.")
        tau = np.array([25.0]) if n == 1 else np.geomspace(0.2, 300, n)
        B = 1 - np.exp(-t[:, None] / tau)
        m = B @ nnls(B, y)[0]
        e = float(np.mean(np.abs(m - y)))
        st.markdown(f"With **{n} RC pair{'s' if n > 1 else ''}** the model is off by **{two(e, 'K')}** on average, {two(100 * e / 60)} % of the heating. " +
                    ("Take more pairs." if e > 1.8 else "This is enough; more pairs change little."))
    with c2:
        fig = go.Figure([go.Scatter(x=t, y=y, mode='lines', line=dict(color=look.QUIET, width=8), name='part', hoverinfo='skip'),
                         go.Scatter(x=t, y=m, mode='lines', line=dict(color=look.MAIN, width=2.5), name='model', hoverinfo='skip')])
        look.layout(fig, "", 250, "time after switching on [s]", "heating [K]")
        fig.update_xaxes(type='log', dtick=1)
        fig.update_layout(margin=dict(t=8))
        look.label(fig, float(np.log10(t[-1])), y[-1], "real part", look.INK2, 'top', dy=8)
        look.label(fig, float(np.log10(t[60])), m[60], "model", look.MAIN, 'right', dy=-10)
        look.draw(fig, 'try|study')


def concept():
    look.concept(K, "How it works", "The page tries several values for you and names the cheapest one that is good enough.", [
        (art.r_base(), "Start with your data", "The study uses the data and the model of your **present inputs**."),
        (art.r_change(), "Change one setting", "The detail, the time step, the amount of data, or the inputs."),
        (art.r_runs(), "Calculate every value", "Each value gets its **own training** and its own check with data the model has not seen."),
        (art.r_best(), "Take the cheapest good one", "It lies **below the accepted error**. More effort brings little.")],
        ("How many RC pairs does a heat path need?", _try),
        [('database', "Data for training and check", "From your measurement, or from *Design a model*."),
         ('verified', "Accepted error", "For example 3 % of the heating.")],
        [('traffic', "A clear answer", "The smallest value that is good enough."), ('bar_chart', "The error of every value", "See what more effort brings."),
         ('check', "One click", "Puts the value into your inputs.")],
        [("RC pair", "one resistance and one heat store; several of them describe a heat path."),
         ("Accepted error", "average error that you allow, in percent of the heating."),
         ("Training data", "records from which the model learns."), ("Validation data", "records that choose the setting. The model has not learned from them."),
         ("Test data", "records for the final check."), ("Time step", "time between two calculated points.")])


#######################################################################################################################
# Inputs
#######################################################################################################################
def _example():
    q = st.session_state[f"{K}|q"]
    forms.set_config(tut.load(Q[q]['tut']), f"tutorials/{Q[q]['tut']}")
    st.toast("Example loaded. Press Run.", icon=':material/check:')


def _pick(q):
    st.session_state[f"{K}|q"] = q


def _has(cfg):
    try:
        return bool(C._files(cfg[A.RUN_SECTION])) and preview.load(cfg) is not None
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _setup(cfg, q):
    """(model, values, message): model and values of the study, or the reason why it cannot start."""
    ss = st.session_state
    if not _has(cfg):
        return None, [], "No data chosen. Press *Load example*, or choose your data on the page of a question."
    try:
        ok = [m for m, why in T.fits(cfg, q).items() if not why]
        if not ok:
            why = next(iter(sorted((w for w in T.fits(cfg, q).values() if w), key=len)), "The data do not fit.")
            return None, [], f"These data do not fit this question. {why} Press *Load example* to see suitable data."
        cur = cfg[A.RUN_SECTION].get('mode')
        m = ss.get(forms.wk(f"study|mode|{q}"))
        m = m if m in ok else cur if cur in ok else ok[0]
        return m, T.values(cfg, q, m, int(ss.get(forms.wk(f"study|n|{q}"), 6))), ''
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, [], f"The data cannot be read ({type(e).__name__}). Choose another file."


def inputs(cfg, q, m, L, bad):
    G = cfg[A.RUN_SECTION]
    look.questions(K, {k: {**v, 'picture': v['picture']()} for k, v in Q.items()}, q, _pick, _example)
    if bad:
        st.markdown(f":red[:material/error:] {bad}")
        return
    with look.box('study-data', "Your measurements", "The data of your present inputs. The study does not change them.", 'database'):
        c1, c2 = st.columns([3, 2], gap='large')
        with c1:
            preview.show(cfg, f"{K}|prev")
        with c2:
            _, use = T.base(cfg)
            look.listing([('folder', facts.listed(list(dict.fromkeys(C._files(G)))), "File in the folder data/."),
                          ('fact_check', "Validation data decide" if use else "Test data decide",
                           "The test data stay untouched for the final check." if use else "There is no separate validation record.")])
            st.caption("Choose other data on the page of a question.")
    ok = [k for k, w in T.fits(cfg, q).items() if not w]

    def model():
        st.selectbox("Model", ok, index=ok.index(m), format_func=lambda k: f"{_title(k)} ({k})", key=forms.wk(f"study|mode|{q}"),
                     help=tip("study:Model"))

    def number():
        st.number_input("Largest value to try", 2, 12, 6, key=forms.wk(f"study|n|{q}"), help=tip("Largest value to try"))

    def error():
        G['errT'] = float(st.number_input("Accepted error [% of the heating]", 0.1, None, float(G.get('errT') or facts.TOL), step=0.5, format='%g',
                                          key=forms.wk('study|errT'), help=tip("Accepted error [% of the heating]")))
    look.settings(K, [('tune', "Study", "What is calculated.", [model] + ([number] if q == 'detail' and m != 'DL' else [])),
                      ('verified', "When is it good enough?", "Sets the line in the chart.", [error])])
    with look.box('study-plan', "What will be calculated", f"{len(L)} models, one after the other.", 'checklist'):
        st.markdown(' · '.join(f"**{n}**" for _, n in L))
        if m == 'DL':
            st.markdown(f":orange[:material/schedule:] A neural network takes minutes to hours for each value ({int(cfg['Mdl']['dl'].get('epoch', 0) or 0)} "
                        f"training rounds).")


#######################################################################################################################
# Run
#######################################################################################################################
def _run(cfg, q, m, L):
    with st.status("Calculating all values …", expanded=True) as status:
        bar = st.progress(0.0)
        rows, use = T.study(cfg, q, m, L, forms.schema(), lambda i, n: bar.progress(i / len(L), text=f"{i + 1} of {len(L)}: {n}"))
        bar.progress(1.0, text="Finished")
        status.update(label="Finished", state='complete', expanded=False)
    st.session_state[f"{K}|res|{q}"] = {'rows': rows, 'mode': m, 'use': use, 'stamp': _key(cfg, m, L), 'time': time.strftime('%H:%M')}
    st.session_state[f"goto|{K}"] = 'Results'
    st.rerun()


def _key(cfg, m, L):
    return f"{_stamp(cfg)}|{m}|{L}"


#######################################################################################################################
# Results
#######################################################################################################################
def chart(rows, k, title, xlabel, tol):
    """Error of every value with the accepted line; the recommended value is dark."""
    ok = [r for r in rows if not r['error']]
    y, lim = [r['mae'] for r in ok], tol / 100 * ok[0]['span']
    top = max(max(y), lim if lim < 3 * max(y) else 0)
    fig = go.Figure(go.Bar(x=[r['name'] for r in ok], y=y, marker_color=[look.MAIN if r is rows[k] else look.QUIET for r in ok], width=0.62,
                           text=[_kel(v) for v in y], textposition='outside', cliponaxis=False, hovertemplate='%{x}: %{y:.3g} K<extra></extra>'))
    look.layout(fig, title, 380, xlabel, "average error [K]")
    fig.update_yaxes(range=[0, 1.18 * top])
    if lim <= 1.1 * top:
        fig.add_hline(y=lim, line=dict(color=look.LIMIT, width=1.6, dash='dash'))
        fig.add_annotation(x=1, xref='paper', y=lim, text=f"accepted: {two(lim)} K", showarrow=False, xanchor='right', yanchor='bottom',
                           font=dict(color=look.LIMIT, size=13), bgcolor='rgba(255,255,255,0.8)')
    return fig


def _table(rows, key):
    import pandas as pd
    look.table(pd.DataFrame([{'value': r['name'], 'average error [K]': r['mae'], 'share of the heating [%]': r['rel'], 'largest error [K]': r['max'],
                              'calculation [s]': r['time'], 'message': (r['error'] or '').splitlines()[0] if r['error'] else ''} for r in rows]).round(3))


def answer(state, q, tol):
    """Verdict of a study."""
    rows, m = state['rows'], state['mode']
    k, good = T.pick(rows, tol)
    if k is None:
        return None, None
    r, ok = rows[k], [x for x in rows if not x['error']]
    b = min(ok, key=lambda x: x['mae'])
    rule = "The cheapest value from which on every error lies below the accepted one."
    total = float(np.nansum([x['time'] for x in rows]))
    why = [("What are the numbers of every value?", f"{len(ok)} values, {_sec(total)} in total.", lambda key: _table(rows, key)),
           ("Can I trust the result?", "The values were compared with " + ("validation data." if state['use'] else "the test data."),
            lambda key: st.markdown("The model did not learn from these data. " + ("Your test data were not used, so they can still show the final error."
                                    if state['use'] else "The test data chose the setting. Check the final model with one more record.")))]
    if m in ('DL', 'ML'):
        why.append(("Does it come out the same again?", "Not exactly.", lambda key: st.markdown(
            "This model starts its training with random numbers. Treat differences of a few percent as equal.")))
    if q == 'inputs':
        W = T.weak(rows, tol)
        a, z = rows[0], max(ok[1:] or ok, key=lambda x: x['mae'])
        names = [rows[i]['value'] for i in W]
        lv = 'good' if a['rel'] <= tol else 'bad'
        if W:
            head = f"You can save one input: {names[0]}" if len(W) == 1 else "You can save one input"
            txt = f"The error stays below {two(tol)} % of the heating without **{facts.listed(names).replace(' and ', ' or ')}**."
        elif lv == 'good':
            head, txt = "You need all inputs", f"Without {z['value']} the error grows from {_kel(a['mae'])} to **{_kel(z['mae'])}**."
        else:
            head, txt = "The model is not accurate enough yet", f"It is off by **{_kel(a['mae'])}** with all inputs, {two(a['rel'])} % of the heating."
        steps = [f"**Leave out {names[0]}** and run the study again to see if a second input can go."] if W else ["**Keep all sensors.**"] if lv == 'good' else \
            ["**Add training data** with other loads.", "**Try another model** with *Which model fits best?*"]
        if len(W) > 1:
            steps.append("**Do not leave out all of them.** Inputs that rise together can replace each other, but one must stay.")
        if lv == 'good' and z['value']:
            steps.append(f"**Take most care of {z['value']}.** Without it the error is the largest.")
        kpi = [("With all inputs", _kel(a['mae']), "Average error with every input."),
               ("Most important input", str(z['value']), f"Without it the average error is {_kel(z['mae'])}."),
               ("Inputs to save", f"{len(W)} of {len(rows) - 1}", "Inputs that can be left out one at a time.")]
        t = f"Without {z['value']} the error is the largest" if z is not a and z['value'] else "Error without each input"
        i = next((i for i, x in enumerate(rows) if x is z), 0)
        return look.Answer(lv, head, txt, kpi, chart(rows, i, t, Q[q]['axis'], tol), steps, why,
                           "An input can go if the error without it stays below the accepted one.",
                           "Accurate enough" if lv == 'good' else "Not good enough"), (names[0] if W else None)
    noun = {'detail': r['name'], 'step': f"A time step of {r['name']}", 'data': f"{r['name']} of the training" if '%' in r['name'] else
            f"{r['name']} training records"}[q]
    if good:
        head = f"{noun} {'is' if q == 'step' or (q == 'detail' and r['value'] == 1) else 'are'} enough"
        txt = f"The model is off by **{_kel(r['mae'])}** on average, {two(r['rel'])} % of the heating (accepted: {two(tol)} %)."
        if b['mae'] < 0.9 * r['mae']:
            txt += f" The best value, {b['name']}, reaches {_kel(b['mae'])}."
        steps = {'detail': [f"**Use {r['name']}.** More detail lowers the error by {_kel(max(r['mae'] - b['mae'], 0))} at most."],
                 'step': [f"**Use {r['name']}** on the controller. A shorter step lowers the error by {_kel(max(r['mae'] - b['mae'], 0))} at most."],
                 'data': ["**Shorten the next test** to this amount, with load steps of the same kind."]}[q]
        if k == 0:
            steps.append("**The cheapest value is already good.** Lower the accepted error if you want to see a difference.")
        steps += ["**Check the setting** with your test data on the page of the model.", "**Ask the next question** above, for example about the " +
                  {'detail': "time step.", 'step': "length of the measurement.", 'data': "detail of the model."}[q]]
    else:
        head = "No value is accurate enough"
        txt = f"The best one, {r['name']}, is off by **{_kel(r['mae'])}** on average, {two(r['rel'])} % of the heating (accepted: {two(tol)} %)."
        steps = ["**Add training data** with other loads." if q != 'data' else "**Measure longer** or with more load steps.",
                 "**Try another model** with *Which model fits best?*", "**Accept a larger error** if your part has enough margin."]
    kpi = [("Recommended" if good else "Best value", r['name'], "The cheapest value with an accepted error." if good else "The value with the smallest error."),
           ("Average error", _kel(r['mae']), "Average distance between the model and the data."),
           ("Largest error", two(r['max'], 'K'), "The worst single moment; keep it as a margin.")]
    title = f"{r['name']}: {'below the accepted error' if good else 'the smallest error, still too large'}"
    return look.Answer('good' if good else 'bad', head[0].upper() + head[1:], txt, kpi, chart(rows, k, title, Q[q]['axis'], tol), steps, why, rule,
                       "Good enough" if good else "Not good enough"), (r['value'] if good and q in ('detail', 'step') else None)


def _use(q, m, v):
    """Puts the value into the inputs."""
    cfg = T.change(forms.cfg(), q, m, v)
    cfg[A.RUN_SECTION]['mode'] = m
    name = str(st.session_state.get('cfg_name', 'default')).split('/')[-1]
    forms.set_config(cfg, name)
    st.session_state[f"{K}|used"] = m


def _open_model(m):
    from gui.simple.topics import apply, topic_of, TOPICS
    t, x = topic_of(m, forms.cfg())
    apply(forms.cfg(), TOPICS[t]['questions'][x])
    st.session_state[f"topic|{t}"], st.session_state[f"goto|{t}"] = x, 'Inputs'
    st.session_state[f"{K}|go"] = t


def results(cfg, q, m, L):
    ss, state = st.session_state, st.session_state.get(f"{K}|res|{q}")
    if not state:
        with look.box('study-none', "No result yet", Q[q]['title'], 'hourglass_empty'):
            st.markdown("Press **Run** at the bottom.")
        return
    a, v = answer(state, q, float(cfg[A.RUN_SECTION].get('errT') or facts.TOL))
    if a is None:
        look.verdict('bad', "No value could be calculated", f"The first message was: {state['rows'][0]['error'].splitlines()[0]}", "No result")
        return
    look.result(a, f"{K}|{q}|{state['time']}")
    used = ss.get(f"{K}|used")
    if v is not None or used:
        with look.box('study-use', "Use the result", "Puts the setting into your inputs, so that the model works with it.", 'check'):
            c = st.columns([3, 1.4, 1.4], vertical_alignment='center')
            name = {'inputs': f"Leave out {v}"}.get(q, next((n for w, n in L if w == v), str(v)))
            c[0].markdown(":green[:material/check_circle:] The setting is in your inputs." if used else f"**{name}** for the model *{_title(state['mode'])}*.")
            c[1].button("Use this value", icon=':material/check:', width='stretch', key=f"{K}|use", on_click=_use, args=(q, state['mode'], v),
                        disabled=bool(used) or v is None)
            c[2].button("Open the model", icon=':material/arrow_forward:', width='stretch', key=f"{K}|open", on_click=_open_model, args=(state['mode'],))


#######################################################################################################################
# Page
#######################################################################################################################
def page():
    cfg, ss = forms.cfg(), st.session_state
    p = ss.pop(f"{K}|go", None)
    if p in PAGES:
        st.switch_page(PAGES[p])
    q = ss.setdefault(f"{K}|q", 'detail')
    st.title("Which setting is best?")
    st.caption("Tries several values of one setting and names the cheapest one that is accurate enough.")
    step = look.tabs(K)
    if step == 'Concept':
        concept()
        look.run_bar(K, ":blue[:material/arrow_forward:] **Next:** choose your question and check the inputs.",
                     lambda: ss.update({f"goto|{K}": 'Inputs'}), label="To the inputs")
        return
    m, L, bad = _setup(cfg, q)
    if ss.pop(f"{K}|start", False) and not bad:
        ss.pop(f"{K}|used", None)
        _run(cfg, q, m, L)
    if step == 'Inputs':
        inputs(cfg, q, m, L, bad)
    else:
        q2 = st.segmented_control("Question", list(Q), format_func=lambda k: Q[k]['title'], default=q, key=f"{K}|show|{q}", required=True,
                                  label_visibility='collapsed', help="Shows the result of another question.")
        if q2 != q:
            ss[f"{K}|q"] = q2
            st.rerun()
        results(cfg, q, m, L)
    state = ss.get(f"{K}|res|{q}")
    fresh = bool(state) and not bad and state['stamp'] == _key(cfg, m, L)
    say = f":red[:material/error:] **The study cannot start.** {bad}" if bad else \
        ":green[:material/check_circle:] The latest result belongs to these inputs." if fresh else \
        ":orange[:material/refresh:] **The inputs have changed** since the latest result." if state else \
        f":green[:material/check_circle:] **Ready.** {len(L)} models are trained and checked, usually within a minute."
    look.run_bar(K, say, lambda: ss.update({f"{K}|start": True}), ready=not bad, again=bool(state), fresh=fresh)


#######################################################################################################################
# References
#######################################################################################################################
