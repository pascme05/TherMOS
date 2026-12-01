#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         concatData
# Date:         07.11.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
This function concatenates multiple profiles of one split (training, testing or validation). The structured data
(one entry per profile) are kept in X2, y2, r2 and t2, the concatenated data in X, y, r and t. Additionally, the
input/output data for system identification (idData) are created: for 1D data all channels, for 2D/3D data the
input node (inpX/Y/Z) and output node (outX/Y/Z).
Inputs:     1) data:    split with lists X, y, r, t (one entry per profile)
            2) setup:   includes all simulation variables
            3) para:    all simulation parameters
Outputs:    1) out:     concatenated data

V1.0: 07.11.2026, Pascal Schirmer
- Python port of concatData.m, idData is a dictionary {'u': [...], 'y': [...], 'Ts': Ts} (one entry per profile)

V1.1: 01.12.2026, Pascal Schirmer
- Non-uniform time grids: the concatenated time t is the cumulative real time of the profiles (uniform grids as
  before); the dependence variable p (setup['dep']) is concatenated like the inputs (p2 per profile)
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.general.findNode import findNode

# ==============================================================================
# External
# ==============================================================================
import numpy as np


#######################################################################################################################
# Additional Functions
#######################################################################################################################
def calcIdData(X2, y2, Ts, Data, dim, para, legacy):
    # 1D data
    if dim == 1:
        return {'u': [np.atleast_2d(x.T).T for x in X2], 'y': [np.atleast_2d(y.T).T for y in y2], 'Ts': Ts}

    # 2D/3D data
    gen = para['Dat']['gen']
    if dim == 2:
        idInp = findNode(Data['geo'], [gen['inpX'], gen['inpY']], legacy)
        idOut = findNode(Data['geo'], [gen['outX'], gen['outY']], legacy)
    else:
        idInp = findNode(Data['geo'], [gen['inpX'], gen['inpY'], gen['inpZ']], legacy)
        idOut = findNode(Data['geo'], [gen['outX'], gen['outY'], gen['outZ']], legacy)

    return {'u': [x[:, [idInp]] for x in X2], 'y': [y[:, [idOut]] for y in y2], 'Ts': Ts}


#######################################################################################################################
# Main Function
#######################################################################################################################
def concatData(data, setup, para):
    ###################################################################################################################
    # MSG IN
    ###################################################################################################################
    print("INFO: Concatenating data")

    ###################################################################################################################
    # Initialisation
    ###################################################################################################################
    # ==============================================================================
    # Parameters
    # ==============================================================================
    N = len(data['y'])
    Ts = data['Ts']

    # ==============================================================================
    # Variables
    # ==============================================================================
    out = {k: v for k, v in data.items() if k not in ('X', 'y', 'r', 't', 'sid', 'p')}

    ###################################################################################################################
    # Calculation
    ###################################################################################################################
    # ==============================================================================
    # Structured Data
    # ==============================================================================
    out['X2'] = data['X']
    out['y2'] = data['y']
    out['r2'] = data['r']
    out['t2'] = data['t']

    # ==============================================================================
    # Concatenated Data
    # ==============================================================================
    out['X'] = np.concatenate(data['X'], axis=0)
    out['y'] = np.concatenate(data['y'], axis=0)
    out['r'] = np.concatenate(data['r'], axis=0)
    out['Nt'] = [len(t) for t in data['t']]
    out['id'] = np.concatenate([(i + 1) * np.ones(out['Nt'][i], dtype=int) for i in range(0, N)])
    if data.get('uni', True):
        out['t'] = np.arange(sum(out['Nt'])) * Ts
    else:
        tEnd = np.cumsum([0.0] + [float(t[-1]) + Ts for t in data['t'][0:-1]])
        out['t'] = np.concatenate([np.asarray(t, dtype=float) + t0 for t, t0 in zip(data['t'], tEnd)])
    if data.get('p') is not None:
        out['p2'] = data['p']
        out['p'] = np.concatenate(data['p'], axis=0)
    if data.get('sid') is not None and len(data['sid']) == N:              # session (e.g. motor ID) per sample
        out['sid'] = np.concatenate([np.asarray(s, dtype=float) + 1e6 * (i + 1) for i, s in enumerate(data['sid'])])

    ###################################################################################################################
    # Post-Processing
    ###################################################################################################################
    out['idData'] = calcIdData(out['X2'], out['y2'], Ts, out.get('Data'), setup['datDim'], para, setup['legacy'])

    ###################################################################################################################
    # Return
    ###################################################################################################################
    return out


#######################################################################################################################
# References
#######################################################################################################################
