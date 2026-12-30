#######################################################################################################################
#######################################################################################################################
# Title:        Toolkit GUI
# Topic:        Common look
# File:         look.py
# Date:         22.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Look of the toolkit GUIs (OPTELIA look): everything of a page stands in white boxes with a light blue heading band.
The module needs only Streamlit, Plotly, NumPy and the style sheet look.css next to it.

    setup          style sheet and chart template, once per script run
    box, card      box with icon, title and one line; numbered card in the light colour of its role (Expert view)
    tabs           the three steps of a page: 1 · Concept, 2 · Inputs, 3 · Results
    questions      one picture card per question, the explanation opens while the mouse is on the card
    settings       key settings on one grid and the folded further settings
    concept        four small pictures, an experiment, what goes in and what comes out, the words used
    result         answer with traffic light, key figures, one chart, next steps, reasons (closed)
    run_bar        always visible at the bottom: what to do next and the Run button
    layout, bars   charts with one message, labelled directly
    pct, people    numbers in plain words
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import contextlib
import html
import os
import re
import textwrap
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import pandas as pd                                # loaded here: plotly fails if two sessions load it at the same time
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

#######################################################################################################################
# Colours
#######################################################################################################################
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']    # fixed per entity
SEQ = [[0.0, '#cde2fb'], [0.25, '#86b6ef'], [0.5, '#3987e5'], [0.75, '#1c5cab'], [1.0, '#0d366b']]
DIV = [[0.0, '#1c5cab'], [0.25, '#86b6ef'], [0.5, '#f0efec'], [0.75, '#ec8a85'], [1.0, '#b32d2d']]
INK, INK2, GRID, AXIS, SURFACE = '#0b0b0b', '#52514e', '#e1e0d9', '#c3c2b7', '#fcfcfb'
MAIN, WORST, QUIET, LIMIT = SERIES[0], '#8a8984', '#c9d8ec', '#b3261e'    # message, worst case, other bars, limit
LAMP = {'good': '#1e8e3e', 'warn': '#f0a500', 'bad': '#c5221f', 'info': '#5f6368'}                # traffic light
TINT = {'good': '#f1f9f3', 'warn': '#fff9ec', 'bad': '#fdf3f2', 'info': '#f7f7f5'}                # and its background
TAG = {'good': 'Low risk', 'warn': 'Some risk', 'bad': 'High risk', 'info': 'Note'}
ROLES = ('blue', 'amber', 'violet', 'green', 'red', 'orange', 'grey')
TABS = {'Concept': ":material/lightbulb: 1 · Concept", 'Inputs': ":material/edit_note: 2 · Inputs",
        'Results': ":material/insights: 3 · Results"}

_axis = dict(gridcolor=GRID, gridwidth=1, linecolor=AXIS, zerolinecolor=AXIS, ticks='outside', tickcolor=AXIS,
             exponentformat='power', separatethousands=True, tickfont=dict(color=INK2, size=12),
             title=dict(font=dict(color=INK2, size=13)), automargin=True)
pio.templates['toolkit'] = go.layout.Template(layout=dict(
    font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', color=INK, size=13),
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor=SURFACE, colorway=SERIES, xaxis=_axis, yaxis=_axis,
    margin=dict(l=10, r=10, t=84, b=10), bargap=0.25, colorscale=dict(sequential=SEQ, diverging=DIV),
    legend=dict(orientation='h', yanchor='bottom', y=1.01, xanchor='left', x=0, font=dict(color=INK2)),
    hoverlabel=dict(bgcolor='white', bordercolor=AXIS, font=dict(color=INK)),
    title=dict(font=dict(size=15, color=INK), x=0, xanchor='left', xref='paper', y=1, yref='container',
               yanchor='top', pad=dict(t=10))))


def setup():
    """Style sheet of the page; call it once at the top of every script run (after st.set_page_config)."""
    pio.templates.default = 'toolkit'
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'look.css'), encoding='utf-8') as f:
        css = f.read()
    if re.search(r'<[/\w]', css):                                             # Streamlit would silently drop the sheet
        raise ValueError("look.css must not contain anything that looks like an HTML tag")
    st.html(f"<style>{css}</style>")


#######################################################################################################################
# Numbers and texts
#######################################################################################################################
def fmt(x, unit='', digits=3):
    """Number with the given significant digits and thousands separators: 1,192 · 0.0959 · 146."""
    x = float(x)
    if not np.isfinite(x):
        return '–'
    d = max(0, digits - 1 - int(np.floor(np.log10(abs(x))))) if x else 0
    s = f"{round(x, d):,.{d}f}"
    return f"{s.rstrip('0').rstrip('.') if '.' in s else s} {unit}".strip()


def pct(p):
    """Share in percent with two significant digits: 14 %, 0.49 %, below 0.0001 % '< 0.0001 %'."""
    v = 100 * float(p)
    if not np.isfinite(v):
        return '–'
    return '< 0.0001 %' if 0 < v < 1e-4 else '> 99 %' if 99 < v < 100 else f"{fmt(v, digits=2)} %"


def people(p):
    """Share as counted units: 0.14 -> '14 of 100', 0.0049 -> '5 of 1,000'."""
    p = float(p)
    if not np.isfinite(p):
        return '–'
    base = next((b for b in (100, 1000, 10000) if p * b >= (9.5 if b == 100 else 0.95)), 1000000)
    n = p * base
    if 0 < n < 0.5:
        return f"less than 1 of {base:,}"
    return f"{int(base if n >= base else min(round(n), base - 1)):,} of {base:,}"     # 'all' only if it is really all


def bold(s):
    """Text with **bold** and *italic* as safe HTML."""
    s = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', html.escape(str(s)))
    return re.sub(r'\*(.+?)\*', r'<i>\1</i>', s)


def _html(s):
    st.markdown(s, unsafe_allow_html=True)


def _rgba(c, a):
    return f"rgba({int(c[1:3], 16)},{int(c[3:5], 16)},{int(c[5:7], 16)},{a})"


#######################################################################################################################
# Boxes
#######################################################################################################################
def head_html(title, sub='', icon='', num=None):
    """Heading of a box: number or icon (name of a Material symbol), title and one line of explanation."""
    mark = f"<i class='n'>{num}</i>" if num not in (None, '') else f"<i>{icon}</i>" if icon else ''
    return f"<div class='bt'>{mark}<div><b>{html.escape(str(title))}</b>" + \
           (f"<span>{html.escape(str(sub))}</span>" if sub else '') + "</div></div>"


@contextmanager
def box(name, title, sub='', icon='', side=None, num=None, kind='bx'):
    """White box with the light heading band; name: unique on the page, side: function that draws one widget on the right
    of the heading, kind: 'bx', 'panel' (result or theory of the Expert view) or 'tbox' (tools page)."""
    with st.container(key=f"{kind}-{name}"):
        with st.container(key=f"bxh-{kind}-{name}"):
            if side:
                c1, c2 = st.columns([4, 1], vertical_alignment='center')
                with c1:
                    _html(head_html(title, sub, icon, num))
                with c2:
                    side()
            else:
                _html(head_html(title, sub, icon, num))
        yield


def card(role, name, title, sub='', num=None, icon=''):
    """Card with many parameters (Expert view): a white box whose heading, border and number have the light colour of the
    role: blue question, amber decision, violet sizing, green models, red risk, orange environment, grey numerics."""
    return box(f"{role if role in ROLES else 'grey'}-{name}", title, sub, icon, num=num, kind='card')


@contextmanager
def more(name, text, title="More settings", icon='tune'):
    """Folded box, for example for the settings that rarely change; text: what it holds."""
    with st.container(key=f"bxm-{name}"), st.expander(f"**{title}** · {text}", icon=f":material/{icon}:"):
        yield


def line():
    """Thin rule between two groups inside a box."""
    _html("<div class='ln'></div>")


def read_box(text):
    """What the result means (markdown), on a light background at the end of a box."""
    _html(f"<div class='panel-read'></div>\n\n:material/lightbulb: {text}")


def listing(items):
    """Short list: [(icon, title, one line)]."""
    _html(''.join(f"<div class='li'><i>{i}</i><div><b>{html.escape(t)}</b><span>{html.escape(s)}</span></div></div>"
                  for i, t, s in items))


#######################################################################################################################
# Steps and questions
#######################################################################################################################
def tabs(key, tabs_=None):
    """Tab row of a page; returns the open tab. The tab stays open while another page is visited, and it is switched by
    st.session_state[f'goto|{key}'] = 'Results' before the next script run."""
    ss, T = st.session_state, tabs_ or TABS
    if f"goto|{key}" in ss:
        ss[f"step|{key}"] = ss.pop(f"goto|{key}")
    ss.setdefault(f"step|{key}", ss.get(f"at|{key}", next(iter(T))))
    c, _ = st.columns([4, 3.2])
    with c, st.container(key=f"tabs-{key}"):
        step = st.segmented_control("Step", list(T), format_func=T.get, key=f"step|{key}", required=True,
                                    label_visibility='collapsed', width='stretch')
    ss[f"at|{key}"] = step
    return step


def question_card(key, picture, body, label, on_click, args=(), cls='', tip=''):
    """Card with a picture (SVG text) that is one large button. body: HTML below the picture; cls: 'on' chosen, 'big' tile of
    the start page, 'row' picture beside the text; label: text of the button for screen readers."""
    with st.container(key=f"qc-{key}"):
        _html(f"<div class='qc {cls}'><div class='pic'>{picture}</div>{body}</div>{tip}")
        st.button(label, key=key, on_click=on_click, args=args)


def questions(key, Q, cur, on_pick, on_example=None, per=None, title="What do you want to know?"):
    """What do you want to know? Q = {q: dict(title, get, picture, simple, example, need, result)}; one card each, per: cards
    in one row."""
    def side():
        st.button("Load example", icon=':material/lightbulb:', key=f"ex|{key}", width='stretch', on_click=on_example,
                  help="Fills in a complete example for this question. It replaces the current inputs.")
    n, items = per or len(Q), list(Q.items())
    with box(f"q{key}", title, ("Choose one. " if per else "Choose a question. ") + "Rest the mouse on a card for an explanation.",
             'help', side if on_example else None):
        with st.container(key=f"qgrid-{key}") if per else contextlib.nullcontext():
            cells = [c for r in range(0, len(items), n) for c in st.columns(n, gap='small')]
        for i, (c, (q, d)) in enumerate(zip(cells, items)):
            info = ''.join(f"<dt>{k}</dt><dd>{html.escape(d[v])}</dd>" for k, v in
                           (("Example", 'example'), ("You enter", 'need'), ("You get", 'result')))
            right = ' rt' if i % n >= n / 2 else ''                          # the explanation stays on the screen
            tip = f"<div class='qp{right}'><div class='hd'>{html.escape(d['title'])}</div>" \
                  f"<p>{html.escape(d['simple'])}</p><dl>{info}</dl></div>"
            with c:
                question_card(f"q|{key}|{q}", d['picture'],
                              f"<b>{html.escape(d['title'])}</b><span>{html.escape(d['get'])}</span>",
                              f"{d['title']} {d['simple']}", on_pick, (q,), 'on' if q == cur else '', tip)


#######################################################################################################################
# Inputs
#######################################################################################################################
def rows(groups):
    """Settings on one grid: name and purpose of the group on the left, up to three fields per row on the right.
    groups = [(icon, name, purpose, [function that draws one field, ...])]."""
    for n, (icon, name, purpose, items) in enumerate(groups):
        if n:
            line()
        c1, c2 = st.columns([1.1, 3], gap='large')
        with c1:
            _html(f"<div class='gt'><i>{icon}</i><div><b>{html.escape(name)}</b><span>{html.escape(purpose)}</span>"
                  f"</div></div>")
        with c2:
            for r in range(0, len(items), 3):
                for c, f in zip(st.columns(3, gap='medium', vertical_alignment='bottom'), items[r:r + 3]):
                    with c:
                        f()


def calc(label, value):
    """Calculated value next to the fields it follows from (looks like a field, but cannot be edited)."""
    _html(f"<div class='calc'>{html.escape(label)}<div>{html.escape(value)}</div></div>")


def settings(key, groups, further=(), text=''):
    """Box 'Key settings' (at most eight fields) and the folded box with all others."""
    with box(f"key{key}", "Key settings", "These change the result the most.", 'instant_mix'):
        rows(groups)
    if further:
        with more(key, text):
            rows(further)


#######################################################################################################################
# Concept
#######################################################################################################################
def concept(key, title, sub, steps, try_, need, get, words):
    """What the tool does. steps: four (picture, title, one or two sentences), try_: (question, function drawing the
    experiment), need / get: [(icon, title, one line)], words: [(word, explanation in one sentence)]."""
    with box(f"c{key}", title, sub, 'route'):
        for i, (c, (pic, head, text)) in enumerate(zip(st.columns(len(steps), gap='small'), steps), start=1):
            with c:
                _html(f"<div class='cs'><div class='pic'>{pic}</div><div class='tx'><div class='hd'><em>{i}</em>"
                      f"<div>{html.escape(head)}</div></div><p>{bold(text)}</p></div></div>")
    with box(f"t{key}", "Try it yourself", try_[0], 'touch_app'):
        try_[1]()
    c1, c2 = st.columns(2, gap='medium')
    with c1, box(f"n{key}", "What you need", "Everything can be loaded as an example first.", 'input'):
        listing(need)
    with c2, box(f"g{key}", "What you get", "One answer first, the reasons below it.", 'output'):
        listing(get)
    with more(f"w{key}", "in one sentence each", "Words used here", 'dictionary'):
        for i, (c, part) in enumerate(zip(st.columns(2, gap='large'), (words[::2], words[1::2]))):
            for w, t in part:
                c.markdown(f"**{w}**: {t}")


def meter(label, share):
    """Small bar with a percentage, for example the used life of a part."""
    _html(f"<div class='meter'>{html.escape(label)}<div><i style='width:{min(100 * share, 100):.0f}%'></i></div>"
          f"<b>{100 * share:.0f} %</b></div>")


#######################################################################################################################
# Results
#######################################################################################################################
@dataclass
class Answer:
    level: str                                  # traffic light: good, warn, bad or info
    head: str                                   # the answer in a few words
    text: str                                   # one or two sentences with the numbers (**bold**)
    kpis: list                                  # up to three (label, value, help)
    fig: object                                 # the one chart, its title is the message
    steps: list                                 # what to do next, up to three, in the order of their effect
    why: list = field(default_factory=list)     # closed reasons: (question, short answer, function drawing them)
    rule: str = ''                              # how the traffic light is set (shown on hover)
    tag: str = ''                               # text above the answer, e.g. 'High risk'


def _lamp(level):
    if level == 'info':
        return "<i class='sv-i'>info</i>"
    on = (f"<i style='background:{LAMP[k]}'></i>" if k == level else '<i></i>' for k in ('bad', 'warn', 'good'))
    return f"<div class='sv-l' aria-hidden='true'>{''.join(on)}</div>"


def _back(level):
    return "background:var(--band);border:1px solid var(--edge)" if level == 'info' else \
        f"background:{TINT[level]};border:1px solid {_rgba(LAMP[level], 0.35)}"


def verdict(level, head, text, tag='', rule=''):
    """Traffic light, short rating, the answer as a heading and one sentence with the numbers."""
    ink = {'warn': '#8a5a00'}.get(level, LAMP[level])                         # amber as text needs more contrast
    _html(f"<div class='sv' style='{_back(level)}' title='{html.escape(rule, quote=True)}'>{_lamp(level)}<div>"
          f"<div class='sv-g' style='color:{ink}'>{html.escape(tag or TAG[level])}</div>"
          f"<div class='sv-h'>{html.escape(head)}</div><div class='sv-t'>{bold(text)}</div></div></div>")


def verdict_line(level, text):
    """The answer in one sentence (markdown) with a small traffic light, for a summary of the Expert view."""
    _html(f"<div class='sv sm' style='{_back(level)}'>{_lamp(level)}<div>\n\n{text}\n\n</div></div>")


def result(a, key):
    """Result page of an Answer: answer, key figures, chart beside the next steps, reasons."""
    verdict(a.level, a.head, a.text, a.tag, a.rule)
    st.space('xsmall')
    for c, (lab, val, hlp) in zip(st.columns(max(len(a.kpis[:3]), 1), gap='medium'), a.kpis[:3]):
        c.metric(lab, val, help=hlp)
    c1, c2 = st.columns([5, 3], gap='medium')
    with c1, box(f"chart{key}", "The result in one picture", "Move the mouse over the chart to read the values.",
                 'insights'):
        draw(a.fig, f"{key}|main")
    with c2, box(f"next{key}", "What to do next", "In the order of their effect.", 'checklist'):
        _html(''.join(f"<div class='nx'><em>{i}</em><div>{bold(s)}</div></div>" for i, s in
                      enumerate(a.steps[:3], start=1)))
    if a.why:
        with box(f"why{key}", "Why?", "Open a line to see the reason.", 'search'):
            for i, (q, short, fn) in enumerate(a.why):
                with st.expander(f"**{q}** {short}"):
                    fn(f"{key}|why{i}")


def table(df, **kw):
    """Table with short numbers and thousands separators; the full precision belongs into the exported file."""
    df, cc = pd.DataFrame(df), {}
    for c in df.select_dtypes('number').columns:
        m = float(df[c].abs().max()) if df[c].notna().any() else 0
        nd = 0 if m >= 100 or (df[c].dropna() % 1 == 0).all() else 1 if m >= 10 else 2
        df[c], cc[c] = df[c].round(nd), st.column_config.NumberColumn(format='%,d' if nd == 0 else f"%.{nd}f")
    st.dataframe(df, hide_index=True, column_config=cc, placeholder='–', **kw)


def run_bar(key, message, on_run, ready=True, again=False, fresh=False, label=None):
    """Always visible at the bottom: what to do next (markdown with an icon) and the button. fresh: the latest result
    belongs to the inputs, so the button is not highlighted."""
    with st.bottom:
        c1, c2 = st.columns([4, 1], vertical_alignment='center')
        c1.markdown(message)
        c2.button(label or ("Run again" if again else "Run"), type='secondary' if fresh else 'primary',
                  icon=None if label else ':material/play_arrow:', width='stretch', key=f"run|{key}",
                  disabled=not ready, on_click=on_run)                        # a callback: no click gets lost


#######################################################################################################################
# Charts
#######################################################################################################################
def layout(fig, title, height=360, xlabel='', ylabel=''):
    """The message as title, no legend, plain numbers at the axes."""
    two = len(title) > 60                                                     # two lines: pushed down by one line
    fig.update_layout(title=dict(text='<br>'.join(textwrap.wrap(title, 60)), font=dict(size=16), xref='container', x=0,
                                 pad=dict(t=30 if two else 10, l=2)), showlegend=False, height=height + 22 * two,
                      margin=dict(l=10, r=20, t=80 if two else 58, b=10), plot_bgcolor='rgba(0,0,0,0)',
                      hovermode='closest')
    fig.update_xaxes(exponentformat='none', separatethousands=True, showgrid=False, title=xlabel or None)
    fig.update_yaxes(exponentformat='none', separatethousands=True, title=ylabel or None)
    return fig


def label(fig, x, y, text, color=INK, side='right', dy=0, size=13, bg=None):
    """Direct label of a curve or point instead of a legend (side: where the text stands)."""
    fig.add_annotation(x=x, y=y, text=text, showarrow=False, font=dict(color=color, size=size), yshift=dy, bgcolor=bg,
                       xanchor={'right': 'left', 'left': 'right'}.get(side, 'center'),
                       xshift={'right': 8, 'left': -8}.get(side, 0),
                       yanchor={'top': 'bottom', 'bottom': 'top'}.get(side, 'middle'))


def bars(names, values, title, xlabel, texts=None, strong=(0,), hi=None, limit=None, unit=' %'):
    """Horizontal bars, first on top; the strong ones carry the message, the others are quiet. hi: worst case per bar as a
    thin line, limit: (value, text) as a vertical line."""
    n, v = len(names), [float(x) for x in values]
    h, y = [float(x) for x in hi or v], list(range(len(names)))
    fig = go.Figure(go.Bar(y=y, x=v, orientation='h', width=0.55, customdata=[[str(a)] for a in names],
                           marker=dict(color=[MAIN if i in strong else QUIET for i in y], cornerradius=4),
                           error_x=dict(type='data', symmetric=False, array=[b - a for a, b in zip(v, h)],
                                        arrayminus=[0] * n, color=WORST, thickness=1.5, width=5) if hi else None,
                           hovertemplate="%{customdata[0]}: %{x:.3g}" + unit + "<extra></extra>"))
    for i in y:
        label(fig, max(v[i], h[i]), i, texts[i] if texts else f"{fmt(v[i], digits=2)}{unit}",
              INK if i in strong else INK2, bg='white' if limit and max(v[i], h[i]) < limit[0] else None)
    top = max([*h, limit[0] if limit else 0, 1e-12])
    layout(fig, title, 110 + 44 * n + (24 if limit else 0), xlabel)
    fig.update_yaxes(tickvals=y, ticktext=[str(a) for a in names], range=[n - 0.5, -0.5 - (0.35 if limit else 0)],
                     showgrid=False, ticklen=6, tickcolor='rgba(0,0,0,0)', tickfont=dict(size=13, color=INK))
    fig.update_xaxes(range=[0, (1.55 if hi else 1.22) * top], showgrid=True, ticksuffix=unit)
    if limit:
        fig.add_vline(x=limit[0], line=dict(color=LIMIT, width=1.5, dash='dash'))
        label(fig, limit[0], -0.62, limit[1], LIMIT, 'left' if limit[0] > 0.75 * top else 'right', size=12)
    return fig


def draw(fig, key):
    """Shows a chart without the tool bar."""
    st.plotly_chart(fig, theme=None, key=key, config={'displayModeBar': False})
