#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         genBoardKR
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
This script writes the example data of the Krylov mode (KR): the temperature maps of a control board with three chips on
a heat sink, calculated with the finite-volume model of the board designer. The board is one layer (2D); the heat sink
below is a second plane that the files contain only in the thermal matrices.
1) data/tutorial/board_train.mat: random load of every chip
2) data/tutorial/board_test.mat:  designed load of every chip (pulse, pulse, sine)
Both files hold the thermal matrices (Cn, Gi, Gj, Gv, Vn), so that the KR mode works, and the material values for the
PO and PS modes. The temperatures are rounded to 1 mK, which keeps the files small.
Usage:      python setup/tutorial/genBoardKR.py
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Path
# ==============================================================================
from os.path import dirname, abspath, isdir, join as pjoin
import sys

base = dirname(abspath(__file__))
while not isdir(pjoin(base, 'src', 'py')) and dirname(base) != base:
    base = dirname(base)
sys.path.insert(0, base)

# ==============================================================================
# Internal
# ==============================================================================
from src.py.board.boardLib import BELOW
from src.py.board.calcBoardMat import calcBoardMat
from src.py.board.genBoard import genBoard
from src.py.board.genProfile import genProfile
from src.py.board.saveBoard import saveBoard
from src.py.board.simBoard import simBoard

# ==============================================================================
# External
# ==============================================================================
import numpy as np

#######################################################################################################################
# Layout
#######################################################################################################################
LAYOUT = {'view': 'xy', 'W': 60, 'L': 40, 'board': 'FR4 6-layer, 70 µm Cu', 'h': 500, 'Ta': 25, 'dx': 2.0, 'yCut': 20,
          'below': BELOW['Gap filler 2 mm + Al heat sink 5 mm'],
          'chips': [{'name': 'T1', 'tech': 'Si IGBT', 'x': 16, 'y': 20, 'w': 8, 'l': 8, 'P': 8, 'profile': 'pulse'},
                    {'name': 'D1', 'tech': 'Si diode', 'x': 34, 'y': 26, 'w': 6, 'l': 6, 'P': 4, 'profile': 'pulse'},
                    {'name': 'M1', 'tech': 'SiC MOSFET', 'x': 48, 'y': 12, 'w': 6, 'l': 6, 'P': 5, 'profile': 'sine'}]}
TS = 1.0                                                                # time step (sec)
RUNS = {'train': (400.0, 'random', 20.0), 'test': (400.0, None, 100.0)}  # duration, load, period (sec)


#######################################################################################################################
# Main Function
#######################################################################################################################
def main():
    ###################################################################################################################
    # Pre-Processing
    ###################################################################################################################
    D = genBoard(LAYOUT)
    [C, G, Bp] = calcBoardMat(D)
    print("INFO: %d nodes in the files, %d in the thermal matrices" % (len(D['geo']), len(C)))

    ###################################################################################################################
    # Calculation
    ###################################################################################################################
    for tag, (T, kind, period) in RUNS.items():
        t = np.arange(0.0, T + TS * 1e-9, TS)
        P = np.column_stack([genProfile(kind or c['profile'], c['P'], t, {'period': period * (1 + 0.6 * i), 'duty': 0.5,
                                                                         'amp': 0.5, 'hold': period}, seed=11 + i)
                             for i, c in enumerate(D['chips'])])
        [Y, _] = simBoard(C, G, Bp, P, TS, LAYOUT['Ta'], 4, steady=False)
        print("INFO: %s: %d samples, hottest place %.1f °C" % (tag, len(t), np.max(Y)))
        saveBoard(D, t, P, np.round(Y, 3), pjoin(base, 'data', 'tutorial', 'board_' + tag + '.mat'))


#######################################################################################################################
# Calculations
#######################################################################################################################
if __name__ == '__main__':
    main()
