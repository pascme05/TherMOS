#######################################################################################################################
#######################################################################################################################
# Title:        Toolkit GUI
# Topic:        Chart rules
# File:         chart_rules.py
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
Rules that every chart of the GUI has to follow; check them in the tests of the toolkit:
assert chart_rules.simple_problems(fig) == [].

Every chart (correct):
    band        a filled band is only shown together with its other edge (else it is drawn down to zero)
    overlap     no two subplots lie on top of each other (the upper background covers the curves below)

Charts of the Simple view (to the point), in addition:
    title       the title is the message of the chart: a sentence, short enough for the width of the chart
    curves      at most three named curves
    legend      no legend, the curves are labelled directly
    words       no symbols such as P_fail or R_min in the title and at the axes
    numbers     no powers of ten at the axes

Inputs:     figure of plotly (go.Figure) or its JSON dictionary
Outputs:    list of texts 'rule: what is wrong', empty if the chart follows the rules
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import re

#######################################################################################################################
# Parameter
#######################################################################################################################
MAX_CURVES = 3
MAX_TITLE = 95                                                                # characters in the full width of a page
SYMBOL = re.compile(r'\b[A-Za-z]{1,3}_[A-Za-z{]\w*|\bC_?pk\b|\bη|\bβ|\bFIT\b')


#######################################################################################################################
# Additional Functions
#######################################################################################################################
def _dict(fig):
    return fig if isinstance(fig, dict) else fig.to_plotly_json()


def _text(t):
    t = t.get('text') if isinstance(t, dict) else t
    return re.sub(r'<[^>]+>', ' ', str(t or '')).strip()


def _axes(layout, kind):
    return {kind + k[5:]: (v or {}) for k, v in layout.items() if re.fullmatch(kind + r'axis\d*', k)}


#######################################################################################################################
# Main functions
#######################################################################################################################
def problems(fig):
    """Rules of every chart: what is drawn must be right."""
    f = _dict(fig)
    data, layout, out = list(f.get('data') or []), f.get('layout') or {}, []
    shown = lambda t: t.get('visible', True) in (None, True)
    ax = lambda t: (t.get('xaxis') or 'x', t.get('yaxis') or 'y')

    # Bands
    for i, t in enumerate(data):
        if shown(t) and str(t.get('fill') or '').startswith('tonext'):
            j = next((j for j in range(i - 1, -1, -1) if ax(data[j]) == ax(t)), None)
            if j is None or not shown(data[j]):
                out.append(f"band: '{t.get('name')}' is shown without its other edge")

    # Subplots on top of each other
    X, Y = _axes(layout, 'x'), _axes(layout, 'y')
    dom = lambda a: tuple((a or {}).get('domain') or (0, 1))
    pairs = {ax(t) for t in data if t.get('type') not in ('pie', 'sunburst', 'treemap', 'table', 'scatter3d', 'mesh3d')}
    pairs |= {(x, a.get('anchor')) for x, a in X.items() if a.get('anchor') in Y}
    box = {p: (dom(X.get(p[0])), dom(Y.get(p[1]))) for p in pairs
           if not (X.get(p[0]) or {}).get('overlaying') and not (Y.get(p[1]) or {}).get('overlaying')}
    cut = lambda a, b: min(a[1], b[1]) - max(a[0], b[0]) > 1e-6
    P = sorted(box, key=str)
    for i, p in enumerate(P):
        for q in P[i + 1:]:
            if p[0] != q[0] and p[1] != q[1] and cut(box[p][0], box[q][0]) and cut(box[p][1], box[q][1]) \
                    or (p[0] == q[0]) != (p[1] == q[1]) and cut(box[p][0], box[q][0]) and cut(box[p][1], box[q][1]):
                out.append(f"overlap: the subplots {p} and {q} lie on top of each other")
    return out


def simple_problems(fig):
    """Rules of a chart of the Simple view: one message, readable without a legend."""
    f = _dict(fig)
    data, layout, out = list(f.get('data') or []), f.get('layout') or {}, problems(fig)
    shown = [t for t in data if t.get('visible', True) in (None, True)]
    title = _text(layout.get('title'))
    if len(title.split()) < 4:
        out.append(f"title: '{title}' is not a message")
    if len(title) > MAX_TITLE:
        out.append(f"title: {len(title)} characters are too long")
    names = {t.get('name') for t in shown if t.get('name') and not str(t.get('fill') or '').startswith('tonext')}
    if len(names) > MAX_CURVES:
        out.append(f"curves: {len(names)} named curves ({', '.join(map(str, sorted(names)))})")
    if layout.get('showlegend') is not False:
        out.append("legend: the chart shows a legend")
    for k, v in {**_axes(layout, 'x'), **_axes(layout, 'y')}.items():
        if v.get('exponentformat') != 'none' and v.get('type') not in ('category',) and v.get('visible') is not False:
            out.append(f"numbers: axis {k} may show powers of ten")
        if SYMBOL.search(_text(v.get('title'))):
            out.append(f"words: symbol in the title of axis {k}: {_text(v.get('title'))}")
    if SYMBOL.search(title):
        out.append(f"words: symbol in the title: {title}")
    return out
