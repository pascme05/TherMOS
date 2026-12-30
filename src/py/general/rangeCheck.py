#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         rangeCheck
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
This file compares the testing data with the range of the training data. A model knows only what it was trained with:
    1) signal:      an input (or the operating parameter x of a dependent resistance) lies below the smallest or above
                    the largest training value; 5 % of the trained range are allowed as a margin
    2) combination: every input lies in its range, but no training sample has a similar combination of the inputs. The
                    distance of two samples is the largest difference of any input, relative to its trained range; more
                    than 25 % counts as new
    3) field data:  the total heat lies outside the trained range, or heat appears at places without heat in the training
RC, SS, SF, PO, PS and KR models are linear in the losses: a larger loss is scaled correctly as long as the material
values stay the same; a smaller load is no risk for them, so only 'high' counts. ML, DL and PI models follow the training data only and are unreliable outside.
Functions:  rangeCheck(tr, te, setup):  see below
            rangeMask(rng, tag):            samples that the model 'tag' does not know
            rangeErr(rng, grt, pred, tag):  mean absolute error (K) of the samples inside and outside the trained range
Inputs:     1) tr:      training data (X, p, Data)
            2) te:      testing data (X, p, Data)
            3) setup:   all setup variables (names of the inputs and of the operating parameters)
Outputs:    1) rng:     {'ch': [{'name', 'kind': 'input' | 'dep' | 'heat', 'lo', 'hi' (training), 'teLo', 'teHi' (testing),
                        'out': share of the testing samples outside, 'high': share above the largest trained value}],
                        'out': samples outside (Nt), 'high': samples above the largest trained load or outside the trained
                        operating range (Nt), 'new': samples with a new combination (Nt), 'place': largest share of the heat at new places}

V1.0: 30.12.2026, Pascal Schirmer
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.general.calcDep import depVars

# ==============================================================================
# External
# ==============================================================================
import numpy as np
from scipy.spatial import cKDTree

#######################################################################################################################
# Settings
#######################################################################################################################
MARGIN = 0.05                                                           # allowed excess, share of the trained range
FAR = 0.25                                                              # distance of a new combination
NMAX = 20000                                                            # largest number of samples in the search
LEARNED = ('ml', 'dl', 'pi')                                            # models that only follow the training data


#######################################################################################################################
# Additional Functions
#######################################################################################################################
def _arr(x):
    return np.atleast_2d(np.asarray(x, dtype=float).T).T


def _channel(name, kind, a, b):
    """Range of one signal in the training (a) and testing (b) data; returns the entry and the samples outside."""
    lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
    top = max(abs(lo), abs(hi), 1e-12)
    span = hi - lo if hi - lo > 1e-6 * top else top                     # constant in the training: 5 % of the value
    out = (b < lo - MARGIN * span) | (b > hi + MARGIN * span)
    return {'name': name, 'kind': kind, 'lo': lo, 'hi': hi, 'teLo': float(np.nanmin(b)), 'teHi': float(np.nanmax(b)),
            'out': float(np.mean(out)), 'high': 0.0}, out


def _newCombination(A, B):
    """Samples of B that are far away from every sample of A."""
    span = np.ptp(A, axis=0)
    use = span > 0
    if np.sum(use) < 2:
        return np.zeros(len(B), dtype=bool)
    A, B = A[:, use] / span[use], B[:, use] / span[use]
    A = np.unique(np.round(A, 3), axis=0)
    if len(A) > NMAX:
        A = A[np.linspace(0, len(A) - 1, NMAX).astype(int)]
    step = max(1, int(np.ceil(len(B) / NMAX)))
    d = cKDTree(A).query(B[::step], p=np.inf)[0]
    return np.repeat(d > FAR, step)[0:len(B)]


#######################################################################################################################
# Main Function
#######################################################################################################################
def rangeCheck(tr, te, setup):
    ###################################################################################################################
    # Initialisation
    ###################################################################################################################
    A, B = _arr(tr['X']), _arr(te['X'])
    names = [str(n) for n in setup.get('inp') or []]
    ch, place = [], 0.0
    out, new, high = (np.zeros(len(B), dtype=bool) for _ in range(0, 3))
    field = int(te.get('Dim', 1) or 1) > 1

    ###################################################################################################################
    # Calculation
    ###################################################################################################################
    # ==============================================================================
    # Field Data (total heat and place of the heat)
    # ==============================================================================
    if field:
        qa, qb = np.sum(A, axis=1), np.sum(B, axis=1)
        c, m = _channel('Total heat', 'heat', np.append(qa, 0.0), qb)   # no heat is known: the start of every record
        top = max(abs(c['lo']), abs(c['hi']), 1e-300)                   # in percent of the largest training heat
        c.update({k: 100 * c[k] / top for k in ('lo', 'hi', 'teLo', 'teHi')})
        c['high'] = c['out']
        ch.append(c)
        out |= m
        if A.shape[1] == B.shape[1]:
            cold = np.max(np.abs(A), axis=0) <= 1e-9 * max(np.max(np.abs(A)), 1e-300)
            s = np.sum(np.abs(B[:, cold]), axis=1) / np.maximum(np.sum(np.abs(B), axis=1), 1e-300)
            place = float(np.max(s))
            out |= s > MARGIN
        high = out.copy()

    # ==============================================================================
    # Signals
    # ==============================================================================
    else:
        for i in range(0, min(A.shape[1], B.shape[1])):
            c, m = _channel(names[i] if i < len(names) and A.shape[1] == len(names) else 'Input %d' % (i + 1), 'input',
                            A[:, i], B[:, i])
            h = np.abs(B[:, i]) > (1 + MARGIN) * max(abs(c['lo']), abs(c['hi']))
            c['high'] = float(np.mean(h))
            ch.append(c)
            out |= m
            high |= h
        if tr.get('p') is not None and te.get('p') is not None:
            pa, pb = _arr(tr['p']), _arr(te['p'])
            for i, v in enumerate(depVars(setup.get('dep', ''))[0:pa.shape[1]]):
                c, m = _channel(v, 'dep', pa[:, i], pb[:, i])
                c['high'] = c['out']
                ch.append(c)
                out |= m
                high |= m
        if A.shape[1] == B.shape[1]:
            new = _newCombination(A, B) & ~out

    ###################################################################################################################
    # Return
    ###################################################################################################################
    return {'ch': ch, 'out': out, 'high': high, 'new': new, 'place': place, 'nOut': float(np.mean(out)),
            'nHigh': float(np.mean(high)), 'nNew': float(np.mean(new))}


def rangeMask(rng, tag):
    """Samples that a model does not know (linear models: a new combination or a smaller load is no risk)."""
    return rng['out'] | rng['new'] if tag in LEARNED else rng['high']


def rangeErr(rng, grt, pred, tag='ml'):
    """Mean absolute error (K) over all outputs for the samples inside and outside the trained range (NaN: no sample)."""
    e = np.abs(np.asarray(grt['y'], dtype=float) - np.asarray(pred['y'], dtype=float))
    e = np.mean(e.reshape(len(e), -1), axis=1)
    m = rangeMask(rng, tag)
    if len(m) != len(e):
        return {'in': np.nan, 'out': np.nan}
    return {'in': float(np.mean(e[~m])) if np.any(~m) else np.nan, 'out': float(np.mean(e[m])) if np.any(m) else np.nan}


def rangeText(rng, learned=True):
    """Lines for the console, empty if nothing lies outside; learned = False: only what matters for linear models."""
    k = 'out' if learned else 'high'
    txt = ["%s: testing %.4g ... %.4g, training %.4g ... %.4g, %.1f %% of the samples outside" %
           (c['name'], c['teLo'], c['teHi'], c['lo'], c['hi'], 100 * c[k]) for c in rng['ch'] if c[k] > 0]
    if rng['place'] > MARGIN:
        txt.append("up to %.0f %% of the heat is at places without heat in the training data" % (100 * rng['place']))
    if learned and np.any(rng['new']):
        txt.append("%.1f %% of the samples have a combination of inputs that the training data do not contain" %
                   (100 * np.mean(rng['new'])))
    return txt


#######################################################################################################################
# References
#######################################################################################################################
