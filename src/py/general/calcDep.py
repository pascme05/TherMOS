#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         calcDep
# Date:         02.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.1
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
This file holds the dependence of selected thermal resistances on one or two operating parameters x_v (e.g. the
volume flow of the coolant in l/min and the coolant temperature in °C). A dependent resistance is

    R(x) = R0 · Π_v f_v(x_v; b_v)

with R0 the resistance at the reference point x0 (mean of every x_v over the training data) and the law f_v of every
variable selected with depLaw (one entry per variable, e.g. '2;1'; a single entry is used for all variables):

    (1) linear:     f = 1 + b1·(x - x0)                     b1 in 1/[x]
    (2) power:      f = (x/x0)^b1                           b1 (-), e.g. b1 ≈ -0.8 for forced convection vs. flow
    (3) quadratic:  f = 1 + b1·(x - x0) + b2·(x - x0)²      b1 in 1/[x], b2 in 1/[x]²

The factors are multiplied (separable law, e.g. Nu ∝ Re^0.8·Pr^0.4 for forced convection: the flow enters through
Re, the temperature through the fluid properties). Every factor is limited to ≥ 1e-3 so that R stays positive. The
coefficients of all variables are stored one after the other (b = [b_1, b_2]). The variables are the data columns of
setup['dep'] ('Vdot', 'Vdot;Tc1' or ['Vdot', 'Tc1']): measured operating parameters such as the volume flow or the
coolant / reference temperature. The temperature of the node itself ('T') is not allowed: R(T) would need a
fixed-point iteration inside every evaluation of the fit, which makes the fit very slow. The functions are used by the
Foster model (rcFit, rcSol) and the coupled Cauer network (sfFit, sfNet).
Functions:  1) depFac(x, x0, b, law):   factor f of one variable (same shape as x)
            2) depNum(law):             number of law coefficients b of one variable
            3) depParse(val, K):        list of 0-based indices from the config entry depIdx
            4) depVars(val):            list of the dependence variables of setup['dep'] (at most two)
            5) depCfg(para, cat, setup): dependence settings of a model category ('rc' or 'sf') or None
            6) depNorm(dep):            settings of V1.0 models (one variable) in the form of V1.1 (lists)
            7) depNb(dep):              number of law coefficients of all variables
            8) depFacN(X, dep, b):      factor Π_v f_v of all variables, X: (... x V)
            9) depX(dep, p):            values of the variables (Nt x V) from the data columns p
           10) depSweep(dep, b, n):     curves of f over the first variable at three levels of the second (plots)

V1.1: 02.12.2026, Pascal Schirmer
- Two dependence variables with one law each (product of the factors); only data columns (no 'T')
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================

# ==============================================================================
# External
# ==============================================================================
import re
import sys
import numpy as np


#######################################################################################################################
# Functions
#######################################################################################################################
LAWS = {1: 'linear', 2: 'power', 3: 'quadratic'}
VMAX = 2                                                                        # maximum number of variables


def depNum(law):
    return 2 if int(law) == 3 else 1


def depFac(x, x0, b, law):
    x = np.asarray(x, dtype=float)
    b = np.atleast_1d(np.asarray(b, dtype=float))
    law = int(law)
    if law == 2:
        f = (np.maximum(x, 1e-12) / max(abs(x0), 1e-12)) ** b[0]
    elif law == 3:
        d = x - x0
        f = 1 + b[0] * d + b[1] * d ** 2
    else:
        f = 1 + b[0] * (x - x0)
    return np.maximum(f, 1e-3)


def _split(val):
    """Entries of a list given as text ('1;3', '1 3', '1,3') or as list."""
    if val is None:
        return []
    if isinstance(val, (list, tuple, np.ndarray)):
        return [str(v).strip() for v in val if str(v).strip() != '']
    return [v for v in re.split(r'[;,\s]+', str(val).strip()) if v != '']


def depParse(val, K):
    """
    Indices (0-based) of the dependent resistances from depIdx: a number (3), a list as text ('1;3', '1 3', '1,3';
    note that Excel may convert '1,3' to 1.3, which is read as 1 and 3) or 'last' (the last pair / stage).
    """
    if val is None:
        return []
    if isinstance(val, (list, tuple, np.ndarray)):
        idx = [int(v) for v in val]
    else:
        s = str(val).strip().lower()
        if s in ('', '0', 'none', 'nan'):
            return []
        s = s.replace('last', str(K))
        idx = [int(v) for v in re.split(r'[;,.\s]+', s) if v != '']
    bad = [i for i in idx if i < 1 or i > K]
    if len(bad) > 0:
        sys.exit('ERROR: depIdx ' + str(bad) + ' outside 1..' + str(K) + ' (1-based index of the RC pair / stage)')
    return sorted(set(i - 1 for i in idx))


def depVars(val):
    """Dependence variables of setup['dep'] ('Vdot', 'Vdot;T', ['Vdot', 'T']; '' or None: none)."""
    out = []
    for v in _split(val):
        if v.lower() not in ('none', 'nan') and v not in out:
            out.append(v)
    if 'T' in out:
        sys.exit("ERROR: setup['dep'] = 'T' (temperature of the node itself) is not supported, it needs a slow "
                 "fixed-point iteration in the fit; use the coolant or reference temperature column (e.g. 'Tc1')")
    if len(out) > VMAX:
        sys.exit('ERROR: setup["dep"] has %d variables %s, at most %d are possible' % (len(out), out, VMAX))
    return out


def _laws(val, V):
    """Law of every variable from depLaw: one entry for all variables or one per variable ('2;1')."""
    if isinstance(val, (int, np.integer)) or (isinstance(val, float) and float(val).is_integer()):
        s = [str(int(val))]
    elif isinstance(val, float):
        s = str(val).split('.')                                                 # Excel: '2,1' read as 2.1
    else:
        s = [v for x in _split(val) for v in x.split('.')]
    s = [v for v in s if v != ''] or ['2']
    try:
        law = [int(float(v)) for v in s]
    except ValueError:
        sys.exit('ERROR: depLaw "%s" is not a list of 1 (linear), 2 (power) or 3 (quadratic)' % str(val))
    if len(law) == 1:
        law = law * V
    if len(law) > V:
        print("WARN: depLaw has %d entries but setup['dep'] has %d variable(s), the first %d are used"
              % (len(law), V, V))
        law = law[0:V]
    if len(law) != V:
        sys.exit('ERROR: depLaw has %d entries but setup["dep"] has %d variables' % (len(law), V))
    if any(v not in LAWS for v in law):
        sys.exit('ERROR: depLaw must be 1 (linear), 2 (power) or 3 (quadratic) for every variable')
    return law


def depCfg(para, cat, setup, K):
    """Dependence settings {'idx', 'law': [..], 'var': [..]} of the model category cat, or None if switched off."""
    c = para['Mdl'].get(cat, {})
    if int(c.get('dep', 0) or 0) != 1:
        return None
    var = depVars(setup.get('dep', ''))
    if len(var) == 0:
        sys.exit('ERROR: Mdl.' + cat + '.dep = 1 but setup["dep"] (data column of the dependence variable) is empty')
    idx = depParse(c.get('depIdx', 'last'), K)
    if len(idx) == 0:
        print("WARN: Mdl.%s.dep = 1 but depIdx selects no resistance, dependence switched off" % cat)
        return None
    return {'idx': idx, 'law': _laws(c.get('depLaw', 2), len(var)), 'var': var}


def depNorm(dep):
    """Settings in the form of V1.1 (var, law, x0 and xRange as lists, one entry per variable); None stays None."""
    if dep is None:
        return None
    d = dict(dep)
    if 'var' not in d:                                                          # variables not named (tests, tools)
        d['var'] = ['x%d' % (v + 1) for v in range(0, len(np.atleast_1d(d.get('x0', 0.0))))]
    d['var'] = [d['var']] if isinstance(d['var'], str) else list(d['var'])
    V = len(d['var'])
    law = d.get('law', 2)
    d['law'] = [int(v) for v in law] if isinstance(law, (list, tuple, np.ndarray)) else [int(law)] * V
    if 'x0' in d:
        d['x0'] = [float(v) for v in np.atleast_1d(d['x0'])]
    if 'xRange' in d:
        r = np.asarray(d['xRange'], dtype=float)
        d['xRange'] = [list(map(float, r))] if r.ndim == 1 else [list(map(float, v)) for v in r]
    return d


def depNb(dep):
    return int(sum(depNum(v) for v in depNorm(dep)['law']))


def depFacN(X, dep, b):
    """Factor Π_v f_v(x_v; b_v) for X (... x V) (one variable: X may also be (...)), b: all coefficients in a row."""
    d = depNorm(dep)
    X = np.asarray(X, dtype=float)
    V = len(d['var'])
    if V == 1 and (X.ndim == 0 or X.shape[-1] != 1):
        X = X[..., None]
    b = np.atleast_1d(np.asarray(b, dtype=float)).ravel()
    f, a = 1.0, 0
    for v in range(0, V):
        nb = depNum(d['law'][v])
        f = f * depFac(X[..., v], d['x0'][v], b[a:a + nb], d['law'][v])
        a = a + nb
    return np.maximum(f, 1e-3)


def depX(dep, p):
    """Values of the variables (Nt x V): the data columns p (Nt x V, in the order of setup['dep'])."""
    d = depNorm(dep)
    if 'T' in d['var']:
        sys.exit("ERROR: The model depends on 'T' (temperature of the node itself), which is no longer supported; "
                 "train it again with a data column (e.g. the coolant temperature)")
    p = np.asarray(p, dtype=float)
    return p.reshape(len(p), -1)[:, 0:len(d['var'])]


def depSweep(dep, b, n=200):
    """
    Curves of the factor over the first variable (training range ± 10 %), for two variables at the minimum, x0 and
    maximum of the second: list of (label of the level, x, f).
    """
    d = depNorm(dep)
    rng = d.get('xRange', [[v * 0.5, v * 1.5] for v in d['x0']])
    lo, hi = rng[0]
    x = np.linspace(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo), n)
    if len(d['var']) == 1:
        return [('', x, depFacN(x[:, None], d, b))]
    out = []
    for v in (rng[1][0], d['x0'][1], rng[1][1]):
        out.append(("%s = %.4g" % (d['var'][1], v), x, depFacN(np.column_stack([x, np.full(n, v)]), d, b)))
    return out


#######################################################################################################################
# References
#######################################################################################################################
