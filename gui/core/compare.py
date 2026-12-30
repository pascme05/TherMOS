#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         compare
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
Comparison of the models on one data set: every suitable model is trained and tested with the present data, one after the
other, and the smallest model with an accepted error is recommended.
Functions:  candidates(cfg):    [{'mode', 'ok', 'why', 'on'}] suitable models and the reason for the others
            config(cfg, mode):  configuration of one run
            evaluate(...):      one run: errors, size, times and the run itself
            best(rows, tol):    (index of the recommendation, reason)
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import adapter as A
from gui.core import dataset, facts

# ==============================================================================
# External
# ==============================================================================
import contextlib
import copy
import glob
import os

import numpy as np

SUFFIX = f'_compare{os.getpid()}'                                       # name of the runs, so that no stored model is replaced
ORDER = ('RC', 'SS', 'SF', 'PO', 'PS', 'KR', 'ML', 'DL', 'PI')


#######################################################################################################################
# Models
#######################################################################################################################
def _files(G):
    return [n for n in [*(G.get('trFile') or []), G.get('teFile')] if n]


def candidates(cfg):
    G, out = cfg[A.RUN_SECTION], []
    dim, n, m = int(G.get('datDim', 1) or 1), len(G.get('inp') or []), len(G.get('out') or [])
    for k in ORDER:
        why, on = '', k not in ('DL', 'PI')
        if dim == 1 and k in A.FIELD_MODES:
            why = "It needs a temperature map; the data are curves over time."
        elif dim > 1 and k not in A.FIELD_MODES:
            why = "It works with curves over time; the data are a temperature map."
        elif dim == 3 and k == 'PO':
            why = "It works with flat temperature maps only."
        elif k == 'SF' and n != m:
            why = f"It needs one loss for each temperature; the data have {n} losses and {m} temperatures."
        elif k == 'KR' and not all(dataset.info(f, 'mat').get('mat') for f in _files(G)):
            why = "It needs the thermal matrices of the board, which are not in the data file."
        elif k == 'PI' and G.get('mode') != 'PI':
            why = "It needs its physics settings. Open the page of this model first and start the comparison from there."
        out.append({'mode': k, 'ok': not why, 'why': why, 'on': on and not why})
    return out


def config(cfg, mode, keep=False):
    """Present data and settings; the scaling fits the model (keep: stays as it is), no figures and no stored files."""
    cfg = copy.deepcopy(cfg)
    G, dim = cfg[A.RUN_SECTION], int(cfg[A.RUN_SECTION].get('datDim', 1) or 1)
    G.update({'mode': mode, 'name': f"{G.get('name', '')}{SUFFIX}", 'train': 1, 'test': 1, 'save': 0, 'plotOut': 0, 'plotMdl': 0,
              'featRank': 0, 'small': 0, 'export': 0, 'legacy': 0})
    cfg['Dat']['gen']['dOut'] = dim if mode in A.FIELD_MODES else 1
    if mode == 'PS':
        G['selPS'] = 2 if dim == 3 else 1
    if keep:
        pass
    elif mode in ('RC', 'SF', 'PO', 'PS', 'KR'):                        # physical units
        cfg['Par']['gen'].update(normX=1, normY=1)
    if not G.get('dep'):                                                # no measured operating value: constant resistances
        for k in ('rc', 'sf'):
            cfg['Mdl'].get(k, {})['dep'] = 0
    if mode == 'ML' and not keep:                                       # without the past of the load no regression can follow
        G['featRoll'] = 1
    if mode == 'DL' and not keep and int(cfg['Par']['gen'].get('normX', 1) or 1) == 1:
        cfg['Par']['gen'].update(normX=3, normY=3)
    return cfg


def _clean(name, mode):
    """Removes the model file and the empty results folder of a comparison run."""
    for f in glob.glob(os.path.join(A.ROOT, 'mdl', f"mdl_{mode.lower()}_{glob.escape(name)}.*")):
        os.remove(f)
    for d in (os.path.join(A.ROOT, A.RESULTS_DIR, name, f"gui_{mode}"), os.path.join(A.ROOT, A.RESULTS_DIR, name)):
        with contextlib.suppress(OSError):                              # only empty folders
            os.rmdir(d)


def evaluate(cfg, mode, schema, stream=None, keep=False):
    """One model on all temperatures. A machine learning model has one output, so every temperature gets its own model."""
    G = cfg[A.RUN_SECTION]
    n = len(G.get('out') or []) if mode == 'ML' else 1
    if n < 2:
        return _one(cfg, mode, schema, stream, keep)
    rows = []
    for i in range(0, n):
        c = copy.deepcopy(cfg)
        ref = list(G.get('ref') or [])
        c[A.RUN_SECTION].update(out=[G['out'][i]], ref=[ref[i]] if i < len(ref) else ref[0:1])
        rows.append(_one(c, mode, schema, stream, keep))
        if rows[-1]['error']:
            return rows[-1]
    out = dict(rows[0], **{k: float(np.mean([r[k] for r in rows])) for k in ('mae', 'span')},
               **{k: float(np.sum([r[k] for r in rows])) for k in ('kB', 'train', 'test', 'time')}, max=max(r['max'] for r in rows))
    out.update(rel=100 * out['mae'] / max(out['span'], 1e-9), parts=n)
    return out


def _one(cfg, mode, schema, stream, keep=False):
    from gui.core.runner import run_mode
    c = config(cfg, mode, keep)
    name = c[A.RUN_SECTION]['name']
    run = run_mode(c, mode, schema, stream)
    _clean(name, mode)
    row = {'mode': mode, 'error': run.get('error'), 'run': run, 'time': run['duration'],
           'fix': mode in ('RC', 'SF') and int(cfg['Mdl'].get(mode.lower(), {}).get('dep', 0) or 0) == 1 and not cfg[A.RUN_SECTION].get('dep')}
    if run['error'] is None:
        try:
            F, r = facts.facts(run['data'], run['setup']), next(iter(run['data']['results'].values()))
            t = r.get('time', {})
            row.update(mae=F['mae'], rel=F['rel'], max=F['max'], span=F['span'], src=F['src'], train=float(t.get('train', np.nan)),
                       test=float(t.get('test', np.nan)), kB=float(next(iter(run['data']['kB'].values()), np.nan)))
            if not np.isfinite(row['mae']):
                row['error'] = "The temperatures of this model are not finite numbers."
        except Exception as e:
            row['error'] = f"{type(e).__name__}: {e}"
    run['setup'][A.RUN_SECTION]['name'] = cfg[A.RUN_SECTION].get('name', '')      # the run opens like any other run
    run['folders'] = []
    return row


#######################################################################################################################
# Recommendation
#######################################################################################################################
def best(rows, tol):
    """(index, 'small' | 'close' | 'only' | 'none'): smallest model with an accepted error, else the most accurate one."""
    ok = [i for i, r in enumerate(rows) if not r['error']]
    if not ok:
        return None, 'none'
    acc = min(ok, key=lambda i: rows[i]['mae'])
    good = [i for i in ok if rows[i]['rel'] <= tol]
    if not good:
        return acc, 'none'
    near = [i for i in good if rows[i]['mae'] <= max(2 * rows[acc]['mae'], 0.2 * tol / 100 * rows[i]['span'])]
    return min(near, key=lambda i: (rows[i]['kB'] if np.isfinite(rows[i]['kB']) else np.inf, rows[i]['mae'])), 'small'


#######################################################################################################################
# References
#######################################################################################################################
