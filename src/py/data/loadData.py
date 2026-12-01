#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         loadData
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
This function loads the training, testing and validation data from data/. Each split consists of one or more
profiles (files, sheets or IDs). Every profile is resampled to the target sampling period and afterwards all profiles
are concatenated (concatData).
Inputs:     1) para:    all simulation parameters
            2) setup:   includes all simulation variables
            3) path:    includes all path variables
Outputs:    1) data:    dictionary with the splits 'tr', 'te' and 'vl'

V1.0: 07.11.2026, Pascal Schirmer
- Python port of loadData.m, one loading routine for all three splits (F-D13)
- A warning is given if the profiles have different sampling periods

V1.1: 01.12.2026, Pascal Schirmer
- Testing and validation data are optional: an empty file/sheet list ([] or '') skips the split (data[key] = None),
  main.py then uses the training data instead
- Native time grids (Exp.gen.grid = 2): the sampling time is the median step and the flag 'uni' tells if the grid
  is uniform; the dependence variable p (setup['dep']) is kept per profile
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.data.DataLoader import DataLoader
from src.py.data.resmpData import resmpData
from src.py.data.concatData import concatData
from src.py.numeric.simFoster import isUniform

# ==============================================================================
# External
# ==============================================================================
import numpy as np
import sys


#######################################################################################################################
# Additional Functions
#######################################################################################################################
def _toList(val):
    if val is None:
        return []
    if isinstance(val, str):
        return [val] if val.strip() != '' else []
    return [v for v in list(val) if not (isinstance(v, str) and v.strip() == '')]


def _isEmpty(setup, fKey, sKey, key):
    # File and sheet based: an empty list of files (file based) or sheets (sheet based) skips the split
    if setup['datSep'] == 1:
        return len(_toList(setup.get(fKey))) == 0
    if setup['datSep'] == 2:
        return len(_toList(setup.get(sKey))) == 0
    # ID based: no testing / validation IDs
    if setup['datSep'] == 3:
        return key != 'tr' and len(list(np.atleast_1d(setup.get(key + 'ID', [])))) == 0
    # Ratio based: no testing (rTr = 1) or no validation (rVl = 0) data
    if key == 'te':
        return float(setup.get('rTr', 0.7)) >= 1
    if key == 'vl':
        return float(setup.get('rVl', 0.2)) <= 0
    return False


def _loadSplit(loader, files, sheets, stat, para, setup):
    # Selection of the profiles
    if setup['datSep'] == 1:
        items = [(f, sheets[0]) for f in files]
    elif setup['datSep'] == 2:
        items = [(files[0], s) for s in sheets]
    else:
        items = [(files[0], sheets[0])]

    # Loading and resampling
    out = None
    for (f, s) in items:
        temp = loader.loadData(f, s, stat, setup)
        [xOut, yOut, rOut, tOut, pOut] = resmpData(temp, para, setup['legacy'])
        if out is None:
            out = {k: v for k, v in temp.items() if k not in ('X', 'y', 'r', 't', 'sid', 'p')}
            out.update({'X': [], 'y': [], 'r': [], 't': [], 'sid': [], 'p': []})
        sid = temp.get('sid')
        if sid is not None and len(sid) == len(temp['t']):                  # session of every resampled sample
            tDat = np.asarray(temp['t'], dtype=float) - float(temp['t'][0])
            k = np.clip(np.searchsorted(tDat, np.asarray(tOut) + 1e-9, side='right') - 1, 0, len(sid) - 1)
            out['sid'].append(np.asarray(sid)[k])
        else:
            out['sid'].append(np.zeros(len(tOut)))
        out['X'].append(xOut)
        out['y'].append(yOut)
        out['r'].append(rOut)
        out['t'].append(tOut)
        out['p'].append(pOut)
    if any(p is None for p in out['p']):
        out.pop('p')

    # Sampling time
    out['uni'] = all(isUniform(t) for t in out['t'])
    if out['uni']:
        TsList = [t[1] - t[0] for t in out['t'] if len(t) > 1]
        if len(TsList) > 0 and (max(TsList) - min(TsList)) > 1e-6 * max(TsList):
            print('WARN: Profiles have different sampling periods ' + str(TsList))
        out['Ts'] = TsList[-1] if len(TsList) > 0 else para['Exp']['gen']['Ts']
    else:
        out['Ts'] = float(np.median(np.concatenate([np.diff(t) for t in out['t'] if len(t) > 1])))
        print('INFO: Non-uniform time grid (median step %.3g sec)' % out['Ts'])

    return out


#######################################################################################################################
# Main Function
#######################################################################################################################
def loadData(para, setup, path):
    ###################################################################################################################
    # Initialisation
    ###################################################################################################################
    loader = DataLoader(para['Exp']['gen']['Ts'], setup['format'], setup['datDim'], setup['datSep'],
                        para['Exp']['gen']['samp'], setup['inp'], setup['out'], path, setup['legacy'])
    data = {}
    names = {'tr': ('Training', 'trFile', 'trSheet', 1),
             'te': ('Testing', 'teFile', 'teSheet', 2),
             'vl': ('Validation', 'vlFile', 'vlSheet', 3)}

    ###################################################################################################################
    # Loading Data
    ###################################################################################################################
    for key, (txt, fKey, sKey, stat) in names.items():
        print("------------------------------------------")
        print("Loading " + txt + " Data")
        print("------------------------------------------")
        if _isEmpty(setup, fKey, sKey, key):
            if key == 'tr':
                sys.exit('ERROR: No training data selected')
            print("INFO: No " + txt.lower() + " data selected, the training data is used instead")
            data[key] = None
            continue
        files = _toList(setup.get(fKey)) or _toList(setup.get('trFile'))       # sheet based: file of the training data
        sheets = _toList(setup.get(sKey)) or _toList(setup.get('trSheet')) or ['Sheet1']
        data[key] = _loadSplit(loader, files, sheets, stat, para, setup)

    ###################################################################################################################
    # Post-Processing
    ###################################################################################################################
    print("------------------------------------------")
    print("Concatenating Data")
    print("------------------------------------------")
    for key in names:
        if data[key] is not None:
            data[key] = concatData(data[key], setup, para)

    ###################################################################################################################
    # MSG Out
    ###################################################################################################################
    print("DONE: Loading input data")

    ###################################################################################################################
    # Return
    ###################################################################################################################
    return data


#######################################################################################################################
# References
#######################################################################################################################
