#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         tune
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
Study of the Simple view: one setting at a time, a few calculated values, and the cheapest one that is good enough.
    detail      model order (number of RC pairs, patterns, states, ...)
    step        time step
    data        amount of training data
    inputs      every input is left out once
The error is measured on the validation data if they are no training data, otherwise on the test data.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import adapter as A
from gui.core import compare as C
from gui.core import dataset
from gui.core import study as S

# ==============================================================================
# External
# ==============================================================================
import copy
import os
import shutil

import numpy as np

TMP = '_study'                                                          # folder in data/ for shortened records, removed after the study
ORDER = {'RC': ('rc', 'K', "RC pair", "RC pairs"), 'SF': ('rc', 'K', "RC pair", "RC pairs"), 'SS': ('ss', 'K', "state", "states"),
         'PO': ('pod', 'K', "pattern", "patterns"), 'PS': ('pod', 'K', "pattern", "patterns"),
         'KR': ('kr', 'q', "equation for each source", "equations for each source"), 'DL': ('dl', 'W', "sample of memory", "samples of memory")}
MODES = {'detail': tuple(ORDER), 'step': ('RC', 'SF', 'SS', 'ML', 'DL'), 'data': ('RC', 'SF', 'SS', 'PO', 'PS', 'ML', 'DL'),
         'inputs': ('SS', 'ML', 'DL')}


#######################################################################################################################
# Data
#######################################################################################################################
def base(cfg):
    """Configuration of the study and the data that decide."""
    G = cfg[A.RUN_SECTION]
    sep = int(G.get('datSep', 1) or 1)
    tr = {1: G.get('trFile'), 2: G.get('trSheet')}.get(sep)
    vl = {1: G.get('vlFile'), 2: G.get('vlSheet'), 3: G.get('vlID')}.get(sep)
    use = bool(vl) and (sep == 3 or vl[0] not in (tr or []))
    c, _ = S.study_cfg(cfg, G['mode'], use)
    return c, use


def fits(cfg, q):
    """Models for the question and these data: {mode: why not ('' = possible)}."""
    L = {k['mode']: k['why'] for k in C.candidates(cfg) if k['mode'] in MODES[q]}
    G = cfg[A.RUN_SECTION]
    if q == 'inputs' and len(G.get('inp') or []) < 2:
        L = {m: w or "The data have only one input." for m, w in L.items()}
    if q == 'step' and int(G.get('datDim', 1) or 1) > 1:
        L = {m: w or "The time step of a temperature map is fixed." for m, w in L.items()}
    if q == 'data' and not records(cfg):
        L = {m: w or "The data have only one training record, and a map cannot be shortened." for m, w in L.items()}
    return L


def _ids(cfg):
    G = cfg[A.RUN_SECTION]
    if G.get('trID'):
        return list(G['trID'])
    ids = set()
    for f in G.get('trFile') or []:
        for s in (G.get('trSheet') or [None]) if G.get('format') == 'xlsx' else [None]:
            df = dataset.table(f, G.get('format', 'mat'), s)
            ids |= set(np.unique(df['id'].dropna()).astype(int).tolist()) if df is not None and 'id' in df else set()
    return sorted(ids - {int(i) for i in [*(G.get('vlID') or []), *(G.get('teID') or [])]})


def records(cfg):
    """('files' | 'sheets' | 'ids' | 'ratio' | 'cut', list of training records) or None."""
    G = cfg[A.RUN_SECTION]
    sep = int(G.get('datSep', 1) or 1)
    if sep == 4:
        return 'ratio', []
    k, L = {1: ('files', G.get('trFile')), 2: ('sheets', G.get('trSheet')), 3: ('ids', None)}[sep]
    L = _ids(cfg) if sep == 3 else list(L or [])
    if len(L) > 1:
        return k, L
    return ('cut', L) if int(G.get('datDim', 1) or 1) == 1 and sep != 3 else None


def _step(cfg):
    G = cfg[A.RUN_SECTION]
    sheet = (G.get('trSheet') or [None])[0]
    t = np.asarray(dataset.table((G.get('trFile') or [''])[0], G.get('format', 'mat'), sheet)['time'], dtype=float)
    d = np.diff(t[np.isfinite(t)])
    return float(np.median(d[d > 0])), int(len(t))


#######################################################################################################################
# Values
#######################################################################################################################
def _nice(x):
    return float(f"{x:.3g}")


def values(cfg, q, mode, n=6):
    """Values of the study, the cheapest first: [(value, name)]."""
    G = cfg[A.RUN_SECTION]
    if q == 'detail':
        _, _, one, many = ORDER[mode]
        L = [25, 50, 100, 200] if mode == 'DL' else list(range(1, n + 1))
        return [(v, f"{v} {one if v == 1 else many}") for v in L]
    if q == 'step':
        d, N = _step(cfg)
        L = [_nice(d * k) for k in (1, 2, 5, 10, 20, 50, 100, 200) if N / k >= 40][-n:]
        return [(v, f"{v:g} s") for v in sorted(L, reverse=True)]
    if q == 'data':
        k, L = records(cfg)
        if k in ('cut', 'ratio'):
            return [(v, f"{v} %") for v in (10, 25, 50, 75, 100)]
        return [(int(v), f"{v} of {len(L)}") for v in sorted({int(round(x)) for x in np.geomspace(1, len(L), min(5, len(L)))})]
    return [('', "all inputs")] + [(i, f"without {i}") for i in G.get('inp') or []]


def change(cfg, q, mode, v):
    """Configuration with one value."""
    c = copy.deepcopy(cfg)
    G = c[A.RUN_SECTION]
    if q == 'detail':
        cat, var = ORDER[mode][:2]
        c['Mdl'][cat][var] = int(v)
    elif q == 'step':
        c['Exp']['gen']['Ts'] = float(v)
    elif q == 'inputs':
        G['inp'] = [i for i in G['inp'] if i != v]
    else:
        k, L = records(cfg)
        if k == 'ratio':
            G['rVl'] = 1 - v / 100 * (1 - float(G.get('rVl') or 0))
        elif k != 'cut':
            G[{'files': 'trFile', 'sheets': 'trSheet', 'ids': 'trID'}[k]] = L[:int(v)]
            if k == 'files' and G.get('trSheet') and len(G['trSheet']) == len(L):
                G['trSheet'] = G['trSheet'][:int(v)]
        elif v < 100:
            G['trFile'] = [_cut(G, v)]
    return c


def _cut(G, v):
    """Writes the first v % of the only training record."""
    import scipy.io as sio
    fmt_, sheet = G.get('format', 'mat'), (G.get('trSheet') or [None])[0]
    df = dataset.table(G['trFile'][0], fmt_, sheet)
    df = df.iloc[:max(int(len(df) * v / 100), 10)]
    folder = os.path.join(A.ROOT, 'data', TMP)
    os.makedirs(folder, exist_ok=True)
    name = os.path.join(folder, f"train_{v}")
    if fmt_ == 'xlsx':
        df.to_excel(name + '.xlsx', sheet_name=str(sheet), index=False)
    elif fmt_ == 'csv':
        df.to_csv(name + '.csv', index=False)
    else:
        sio.savemat(name + '.mat', {'data': {c: df[c].to_numpy() for c in df}})
    return f"{TMP}/train_{v}"


#######################################################################################################################
# Study
#######################################################################################################################
def study(cfg, q, mode, vals, schema, tell=None):
    """Calculates all values: [{value, name, mae, rel, max, span, time, error, run}]."""
    b, use = base(cfg)
    keep, rows = cfg[A.RUN_SECTION].get('mode') == mode, []
    try:
        for i, (v, name) in enumerate(vals):
            if tell:
                tell(i, name)
            try:
                r = C.evaluate(change(b, q, mode, v), mode, schema, keep=keep)
            except (OSError, ValueError, KeyError) as e:
                r = {'error': f"{type(e).__name__}: {e}"}
            rows.append({'value': v, 'name': name, 'error': r.get('error'),
                         **{k: float(r.get(k, np.nan)) for k in ('mae', 'rel', 'max', 'span', 'time', 'kB')}})
    finally:
        shutil.rmtree(os.path.join(A.ROOT, 'data', TMP), ignore_errors=True)
    return rows, use


def pick(rows, tol):
    """Cheapest value from which on every error is accepted: (index, accepted); without one the value with the smallest error."""
    ok = [i for i, r in enumerate(rows) if not r['error'] and np.isfinite(r['mae'])]
    if not ok:
        return None, False
    b = min(ok, key=lambda i: rows[i]['mae'])
    good = [i for i in ok if rows[i]['rel'] <= tol]
    sure = [i for i in good if all(j in good for j in ok if j > i)]
    return ((sure or good)[0], True) if good else (b, False)


def weak(rows, tol):
    """Inputs that can be left out one at a time, the one with the smallest error first."""
    return sorted((i for i, r in enumerate(rows) if i and not r['error'] and r['rel'] <= tol), key=lambda i: rows[i]['mae'])


#######################################################################################################################
# References
#######################################################################################################################
