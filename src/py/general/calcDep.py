#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         calcDep
# Date:         01.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
This file holds the dependence of selected thermal resistances on an operating parameter x (e.g. the volume flow of
the coolant in l/min or a temperature in °C). A dependent resistance is

    R(x) = R0 · f(x; b)

with R0 the resistance at the reference point x0 (mean of x over the training data) and the law f selected with
depLaw:

    (1) linear:     f = 1 + b1·(x - x0)                     b1 in 1/[x]
    (2) power:      f = (x/x0)^b1                           b1 (-), e.g. b1 ≈ -0.8 for forced convection vs. flow
    (3) quadratic:  f = 1 + b1·(x - x0) + b2·(x - x0)²      b1 in 1/[x], b2 in 1/[x]²

f is limited to ≥ 1e-3 so that R stays positive. The functions are used by the Foster model (rcFit, rcSol) and the
coupled Cauer network (sfFit, sfNet).
Functions:  1) depFac(x, x0, b, law):   factor f (same shape as x)
            2) depNum(law):             number of law coefficients b
            3) depParse(val, K):        list of 0-based indices from the config entry depIdx
            4) depCfg(para, cat, setup): dependence settings of a model category ('rc' or 'sf') or None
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


def depCfg(para, cat, setup, K):
    """Dependence settings {'idx', 'law', 'var'} of the model category cat, or None if switched off."""
    c = para['Mdl'].get(cat, {})
    var = setup.get('dep', '')
    var = var[0] if isinstance(var, (list, tuple)) and len(var) > 0 else var
    if int(c.get('dep', 0) or 0) != 1:
        return None
    if var is None or str(var).strip() == '':
        sys.exit('ERROR: Mdl.' + cat + '.dep = 1 but setup["dep"] (data column of the dependence variable) is empty')
    idx = depParse(c.get('depIdx', 'last'), K)
    if len(idx) == 0:
        print("WARN: Mdl.%s.dep = 1 but depIdx selects no resistance, dependence switched off" % cat)
        return None
    law = int(c.get('depLaw', 2) or 2)
    if law not in LAWS:
        sys.exit('ERROR: Mdl.' + cat + '.depLaw must be 1 (linear), 2 (power) or 3 (quadratic)')
    return {'idx': idx, 'law': law, 'var': str(var)}


#######################################################################################################################
# References
#######################################################################################################################
