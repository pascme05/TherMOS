#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         answer.py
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
Answer of the Simple view: traffic light, three key figures, one chart and the next steps of a stored run.

Inputs:     1) run:     stored run (gui/core/runner.py, gui/core/files.py)
            2) q:       question of the topic (gui/simple/topics.py), None: the question that fits the mode
            3) cfg:     current configuration with the limit temperature and the accepted error (Run.limT, Run.errT)
Outputs:    1) answer:  look.Answer
All numbers come from gui/core/facts.py, which is also used by the Expert view.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import look
from gui.core import facts as fc
from gui.core import present, ranges
from gui.look import fmt

# ==============================================================================
# External
# ==============================================================================
import numpy as np
import plotly.graph_objects as go


def two(x, unit=''):
    return fmt(x, unit, 2)


#######################################################################################################################
# Charts
#######################################################################################################################
def _curve(F, i, limit, title):
    """Measured and predicted temperature of one output; the limit only if it is near the curves."""
    s = max(1, len(F['t']) // 1500)
    t, a, b = F['t'][::s], F['yT'][::s, i], F['yP'][::s, i]
    k, u = (3600, 'h') if t[-1] > 7200 else (60, 'min') if t[-1] > 300 else (1, 's')
    t = t / k
    fig = go.Figure([go.Scatter(x=t, y=a, mode='lines', name='measured', line=dict(color=look.QUIET, width=7),
                                hovertemplate='measured %{y:.1f} °C<extra></extra>'),
                     go.Scatter(x=t, y=b, mode='lines', name='predicted', line=dict(color=look.MAIN, width=2.2),
                                hovertemplate='predicted %{y:.1f} °C<extra></extra>')])
    look.layout(fig, title, 380, f"time [{u}]", "temperature [°C]")
    if F.get('risk') and F['far'] is not None:                                # the model does not know these loads
        from gui.core.preview import SHADE, spans
        S = spans(t, F['far'][::s])
        for v, w in S:
            fig.add_vrect(x0=v, x1=w, fillcolor=SHADE, line_width=0, layer='below')
        if S:
            fig.add_annotation(xref='paper', yref='paper', x=1, y=1, yanchor='bottom', xanchor='right', showarrow=False,
                               text="orange: load outside the training", font=dict(size=12, color=look.INK2))
    lo, hi = float(np.nanmin([a, b])), float(np.nanmax([a, b]))
    near = limit < hi + 0.8 * (hi - lo)
    top = max(hi, limit if near else hi)
    fig.update_yaxes(range=[lo - 0.06 * (top - lo), top + 0.2 * (top - lo)])
    if near:
        fig.add_hline(y=limit, line=dict(color=look.LIMIT, width=1.5, dash='dash'))
        look.label(fig, float(t[0]), limit, f"limit {fmt(limit)} °C", look.LIMIT, 'top', size=12)
        fig.layout.annotations[-1].update(xanchor='left', bgcolor='white')
    n, m = int(0.62 * (len(t) - 1)), int(0.9 * (len(t) - 1))
    over = b[n] >= a[n]
    look.label(fig, float(t[n]), float(b[n]), "predicted", look.MAIN, 'top' if over else 'bottom', dy=5 if over else -5)
    over = a[m] > b[m]
    look.label(fig, float(t[m]), float(a[m]), "measured", look.INK2, 'top' if over else 'bottom', dy=6 if over else -6)
    return fig


def _map(F, title):
    """Predicted temperature map at the hottest moment with the hot spot; 3D: the layer of the hot spot."""
    from gui.core.viz_thermos import _grid
    D = F['D']
    z = F['pos'][2] / 1e3 if len(F['pos']) > 2 else 0.0
    G, x, y = _grid(F['yP'][F['step']], D, z)
    fig = go.Figure(go.Heatmap(z=G[0] if G.ndim == 3 else G, x=1e3 * x, y=1e3 * y, colorscale=look.SEQ,
                               colorbar=dict(title='°C', thickness=14), hovertemplate='%{x:.1f} / %{y:.1f} mm: %{z:.1f} °C<extra></extra>'))
    look.layout(fig, title, 400, "x [mm]", "y [mm]")
    px, py = float(F['pos'][0]), float(F['pos'][1])
    fig.add_trace(go.Scatter(x=[px], y=[py], mode='markers', name='hot spot', hoverinfo='skip',
                             marker=dict(symbol='circle-open', size=16, color=look.LIMIT, line=dict(width=3))))
    left = px > 0.6 * 1e3 * x[-1]
    look.label(fig, px, py, f"<b>{fmt(F['peak'])} °C</b>", look.LIMIT, 'left' if left else 'right', bg='rgba(255,255,255,0.85)')
    r = (y[-1] - y[0]) / max(x[-1] - x[0], 1e-12)
    if 0.3 < r < 3:
        fig.update_yaxes(scaleanchor='x', constrain='domain')
        fig.update_xaxes(constrain='domain')
    return fig


def _flow(F, dep):
    """Heat path over the flow (first dependence variable)."""
    from gui.core.viz_thermos import _depCurves
    x, y = dep['x'], dep['y']
    lo, hi = dep['range']
    less = 100 * (1 - np.interp(hi, x, y) / np.interp(lo, x, y))
    fig = go.Figure(go.Scatter(x=x, y=y, mode='lines', name='heat path', line=dict(color=look.MAIN, width=3),
                               hovertemplate='%{x:.3g}: %{y:.3g} K/W<extra></extra>'))
    look.layout(fig, f"From the lowest to the highest flow the heat path gets {two(abs(less))} % "
                     f"{'better' if less > 0 else 'worse'}", 380, f"flow ({dep['var']}, unit of your data)", "heat path [K/W]")
    fig.update_yaxes(range=[0, 1.2 * float(np.max(y))])
    for v, s in ((lo, 'right'), (hi, 'top')):
        r = float(np.interp(v, x, y))
        fig.add_trace(go.Scatter(x=[v], y=[r], mode='markers', name='heat path', marker=dict(color=look.MAIN, size=11), hoverinfo='skip'))
        look.label(fig, v, r, f"{fmt(r)} K/W at {fmt(v)}", look.INK, s, dy=12 if s == 'right' else 8)
    return fig


def _dep(F):
    """Heat path in total over the first dependence variable, None if the model has no such law."""
    from gui.core.viz_thermos import _depCurves, _fosterChannels
    from src.py.general.calcDep import depNorm
    ch = _fosterChannels(F['model'])
    if not ch or ch[0][4] is None or ch[0][4].get('fitted', 0) != 1:
        return None
    _, _, R, _, d = ch[0]
    d, y, x = depNorm(d), float(np.sum(R[0])), None
    y = np.full(200, y - sum(R[0][k] for k in d['idx']))
    for q, k in enumerate(d['idx']):
        c = _depCurves('R', R[0][k], d, np.atleast_1d(np.asarray(d['b'], dtype=float)[0, q]))
        c = c[len(c) // 2]                                                    # second variable at its mean
        x, y = np.asarray(c[1]), y + np.asarray(c[2])
    return dict(x=x, y=y, var=d['var'][0], range=d.get('xRange', [[x[0], x[-1]]])[0])


#######################################################################################################################
# Next steps
#######################################################################################################################
def _steps(F, level, why, limit, tol, mode, dep):
    out, T0 = [], float(np.nanmin(F['yP'][0]))
    rise = F['peak'] - T0
    physical = mode not in ('ML', 'DL', 'PI')
    bad = F['relWorst'] > tol
    if bad:
        w = '' if F['field'] or len(F['names']) < 2 else f" {F['names'][F['worst']]} is off by {two(F['maes'][F['worst']], 'K')} " \
                                                         f"on average."
        if mode == 'KR':
            out.append("**Use more moment blocks or a shorter time step.** The model comes from the matrices of the board, so more "
                       "training data do not help.")
        elif mode in ('DL', 'PI'):
            n = int(F['setup'].get('Mdl', {}).get('dl', {}).get('epoch', 0) or 0)
            out.append(f"**Train longer.** This network was trained for at most {n} rounds; 30 to 100 are usual.{w}")
        elif mode == 'ML':
            out.append("**Let the model remember the load** and compare another kind of model." + w if not
                       int(F['setup'].get('Run', {}).get('featRoll', 0) or 0) else
                       "**Compare another kind of model** on the page *Which model fits best?*, or add records with loads like the one of the check." + w)
        elif np.isfinite(F['ss']) and np.isfinite(F['tr']) and F['tr'] > 1.5 * F['ss']:
            out.append(f"**Use a more detailed model or a shorter time step.** The model misses fast changes: it is off by "
                       f"{two(F['tr'], 'K')} while the temperature moves and by {two(F['ss'], 'K')} when it is steady.{w}")
        else:
            out.append(f"**Add training data with a load like the one of the check.** The heat path found from the present "
                       f"training data gives temperatures that are {two(abs(F['bias']), 'K')} too {'high' if F['bias'] > 0 else 'low'}"
                       f" on average.{w}")
    if physical and F['peak'] + F['max'] > limit and rise > 0:
        need = 100 * min(1 - (limit - F['max'] - T0) / rise, 1)
        if limit - F['max'] > T0:
            out.append(f"**Reduce the loss by {two(need)} %** or improve the cooling by the same share. The part then stays below "
                       f"{fmt(limit)} °C even with the largest error of the model.")
        else:
            out.append(f"**Check the limit of {fmt(limit)} °C.** The part starts at {fmt(T0)} °C; with the largest error of the "
                       f"model ({two(F['max'], 'K')}) no load is safe.")
    x = fc.rc_numbers(F) if F['tag'] == 'rc' else None
    if dep:
        lo, hi = dep['range']
        out.append(f"**Use the model between {fmt(lo)} and {fmt(hi)}** (column {dep['var']}). Outside the measured flows the law is only a "
                   f"guess; one more record there makes it reliable.")
    elif x:
        out.append(f"**Improve section {x['k'] + 1} of the heat path first.** It holds {two(100 * x['share'])} % of the resistance: "
                   f"20 % less there makes the part about {two(0.2 * x['share'] * rise, 'K')} cooler.")
    c = fc.coupling(F)
    if c and np.isfinite(c[3]):
        inp = fc.names(F['setup'], c[1] + 1, 'inp', 'P')[c[1]]
        o = fc.names(F['setup'], c[0] + 1)[c[0]]
        out.append(f"**Move {inp} and {o} apart** or split the load. Each watt of {inp} heats {o} by {two(c[2], 'K')}, "
                   f"{two(100 * c[3])} % of its own effect." if c[3] > 0.05 else
                   f"**The parts can be treated one by one.** The strongest neighbour adds only {two(100 * c[3])} %.")
    if F['field']:
        out.append(f"**Cool the hot spot** at {fc.place(F)}: this point decides, all others are cooler.")
        p = fc.pod_numbers(F)
        if p:
            out.append(f"**Keep {p['K']} patterns.** They hold {fc.share(p['E'])} of the variation." if p['E'] > 99.9 and not bad else
                       f"**Try {p['K'] + 2} patterns** instead of {p['K']}; they hold {fc.share(p['E'])} of the variation so far.")
    if not bad:
        out.append(f"**Use the model for your own load.** Choose the record as test data under Inputs; keep a margin of "
                   f"{two(F['max'], 'K')}, the largest error seen here.")
    if F.get('risk'):
        out.insert(0 if F['risk'][2] else 1, f"**Add training data with such a load.** {F['risk'][0]}")
    if F['src'] == 'train':
        out.insert(0, "**Choose a second record as test data.** So far the model was only compared with the data it learned from.")
    if len(out) < 2:
        out.append(f"**Keep a margin of {two(F['max'], 'K')}**, the largest error seen here, when you check a limit.")
    return out[:3]


#######################################################################################################################
# Answer
#######################################################################################################################
def _why(run, F):
    """The charts of the Expert view, one closed line each."""
    from gui.core.viz_results import RENDER

    def draw(v):
        def fn(key):
            v[3](run['data'], run.get('setup'), key)
            for s in v[4](F):
                if s:
                    look.st.markdown(f"- {s}")
        return fn
    return [(v[0], next((s for s in v[4](F) if s), ''), draw(v)) for v in RENDER.get(run['mode'], {}).values()]


def answer(run, q=None, cfg=None):
    F = fc.facts(run['data'], run.get('setup'))
    F['D'] = run['data']['grt'][F['tag']].get('Data')
    G, mode = (cfg or run.get('setup') or {}).get('Run', {}), run['mode']
    limit, tol = float(G.get('limT') or fc.LIMIT), float(G.get('errT') or fc.TOL)
    level, why = fc.verdict(F, limit, tol)
    rng = run['data'].get('range')
    if ranges.level(rng, mode) == 'warn':
        a, b = ranges.texts(rng, mode)
        F['risk'] = (a, b, mode in ranges.LEARNED or any(c['kind'] == 'dep' and c['out'] > 0 for c in rng['ch']))
    where = "The hot spot" if F['field'] else F['names'][F['out']] if len(F['names']) > 1 else "The part"

    # Answer
    acc = f"The model is off by **{two(F['mae'], 'K')}** on average, {two(F['rel'])} % of the heating (accepted: {two(tol)} %)."
    top = f"{where} reaches **{fmt(F['peak'])} °C**"
    if level == 'bad' and why == 'accuracy':
        head, tag = "The model is not accurate enough yet", "Do not use it yet"
        text = f"{acc} It predicts {fmt(F['peak'])} °C, measured were {fmt(F['peakT'])} °C."
    elif level == 'bad':
        head, tag = f"It gets too hot: {fmt(F['peak'])} °C", "Too hot"
        text = f"{top}, {two(F['peak'] - limit, 'K')} above the limit of {fmt(limit)} °C. {acc}"
    elif why == 'limit':
        head, tag = "It gets close to the limit", "Little margin"
        text = f"{top}; with the largest error of the model it could exceed the limit of {fmt(limit)} °C. {acc}"
    elif level == 'warn':
        head, tag = "Good on average, but not for every part", "Use with care"
        text = f"{acc} {F['names'][F['worst']]} is off by {two(F['relWorst'])} % of its heating. {top}."
    else:
        head, tag = f"It stays cool enough: {fmt(F['peak'])} °C", "Good"
        text = f"{top}, {two(limit - F['peak'], 'K')} below the limit of {fmt(limit)} °C. {acc}"
    if F.get('risk'):
        text += f" **Note:** {F['risk'][0]} {F['risk'][1]}"
        if F['risk'][2] and level == 'good':
            level, head, tag = 'warn', f"Cool enough at {fmt(F['peak'])} °C, but the model does not know this load", "Use with care"
    if F['src'] == 'train':
        text += " This compares the model with its own training data."

    # Third key figure and chart
    dep = _dep(F) if F['tag'] == 'rc' else None
    thing = 'hottest part' if len(F['names']) > 1 else 'temperature'
    own = two(F['maes'][F['out']] if not F['field'] else F['mae'], 'K')
    follow = f"The model misses the {thing} by {own} on average" if fc.accuracy_level(F, tol) == 'bad' else \
        f"The model follows the {thing} within {own} on average"
    kpi, fig = ("Largest error", two(F['max'], 'K'), "The worst single moment; keep it as a margin."), None
    if dep:
        lo, hi = (float(np.interp(v, dep['x'], dep['y'])) for v in dep['range'])
        kpi, fig = ("Heat path", f"{two(lo)} → {two(hi)} K/W", "From the lowest to the highest measured flow."), _flow(F, dep)
    elif F['tag'] == 'rc' and fc.rc_numbers(F):
        kpi = ("Heat path", f"{fmt(fc.rc_numbers(F)['R'])} K/W", "Heating of the part per watt when it is steady.")
    elif F['tag'] == 'sf' and fc.coupling(F):
        R, i = fc.matrix(F), F['out'] if F['out'] < len(fc.matrix(F)) else 0
        r = R[i]
        o = [i, *[j for j in np.argsort(-r) if j != i]][:6]
        inp = fc.names(F['setup'], R.shape[1], 'inp', 'P')
        add = 100 * (r.sum() - r[i]) / r[i]
        kpi = ("Added by all neighbours", f"{two(add)} %", "Heating by the neighbours in percent of the own heating, if every part has "
                                                            "the same loss.")
        fig = look.bars([f"{inp[j]}{' (own loss)' if j == i else ''}" for j in o], r[o],
                        f"With equal losses the neighbours add {two(add)} % to the heating of the hottest part",
                        f"heating of {F['names'][i].replace('_', ' ')} per watt [K]", unit=' K')
    elif F['tag'] == 'ss' and fc.ss_numbers(F):
        t = 4 * fc.ss_numbers(F)['tau'][0]
        long = t > F['t'][-1]
        kpi = ("Steady after", f"more than {fc.seconds(F['t'][-1])}" if long else fc.seconds(t),
               "Time after a change of the load until nothing changes any more (4 times the slowest time constant)"
               + (": longer than your record." if long else "."))
        if not long:
            follow = f"After a change of the load the parts need about {fc.seconds(t)} until they are steady"
    elif F['field'] and fc.pod_numbers(F):
        p = fc.pod_numbers(F)
        kpi = ("Size of the model", f"{p['K']} instead of {p['nodes']:,}", "Patterns instead of points of the map.")
        fig = _map(F, f"The hottest point reaches {fmt(F['peak'])} °C after {fc.seconds(F['at'])}")
    elif fc.kr_numbers(F):
        p = fc.kr_numbers(F)
        kpi = ("Size of the model", f"{p['r']} instead of {p['M']:,}", "Equations of the small model instead of the full one.")
        fig = _map(F, f"The hottest point reaches {fmt(F['peak'])} °C after {fc.seconds(F['at'])}")
    fig = fig or _curve(F, F['out'], limit, follow)
    kpis = [("Hottest temperature", f"{fmt(F['peak'])} °C", f"Highest predicted temperature; measured: {fmt(F['peakT'])} °C."),
            ("Typical error", two(F['mae'], 'K'), "Average distance between predicted and measured temperature."), kpi]
    return look.Answer(level, head, text, kpis, fig, _steps(F, level, why, limit, tol, mode, dep), _why(run, F),
                       f"Red: the typical error is above {two(tol)} % of the heating, or the limit of {fmt(limit)} °C is exceeded. "
                       f"Amber: one part is predicted worse, or the limit lies within the largest error.", tag)
