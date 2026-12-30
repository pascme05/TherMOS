#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         krSol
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
This function predicts the testing data with the Krylov model (KR mode):

    C_r·dx/dt = −G_r·x + B_r·p(t),      T(t) ≈ T_ref + V·x(t)

The model of krFit is used if the testing data belong to the same board and heat the same places. Otherwise the
reduction is repeated with the matrices of the testing file, so that a new layout, material or cooling is covered as
well. Every profile starts at the reference temperature (θ = 0).
Inputs:     1) mdl:     model of krFit
            2) data:    testing data (X2: heat generation (W/m³), Data: geometry and matrices)
            3) para:    all simulation parameters
            4) legacy:  not used
Outputs:    1) out:     prediction (y: temperatures of the nodes, theta_hat: reduced states, odeTime, tRed, r, new:
                        True if the reduction was repeated)

V1.0: 30.12.2026, Pascal Schirmer
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.model.KR.calcKrylov import simulate
from src.py.model.KR.krFit import KEYS, matrices, reduce, signature, sources

# ==============================================================================
# External
# ==============================================================================
import time
import numpy as np


#######################################################################################################################
# Additional Functions
#######################################################################################################################
def _same(mdl, data):
    """True if the model of the training board describes the testing data: same matrices, same heated places."""
    D, U = data.get('Data') or {}, mdl['U']
    if all(k in D for k in KEYS) and signature(matrices(D)) != mdl['sig']:
        return False
    for Q in data['X2']:
        Q = np.asarray(Q, dtype=float)
        if Q.shape[1] != len(U) or np.linalg.norm(Q - (Q @ U) @ U.T) > 1e-3 * max(np.linalg.norm(Q), 1e-300):
            return False
    return True


#######################################################################################################################
# Main Function
#######################################################################################################################
def krSol(mdl, data, para, legacy=0):
    ###################################################################################################################
    # MSG IN
    ###################################################################################################################
    print("------------------------------------------")
    print("START: Solving Krylov Model")
    print("------------------------------------------")

    ###################################################################################################################
    # Initialisation
    ###################################################################################################################
    Ts = float(np.ravel(data['Ts'])[0])
    absT = int(para['Exp']['gen'].get('init', 1) or 1) == 1             # reference not removed by offRemove
    out = dict(data)
    tStart = time.time()

    ###################################################################################################################
    # Calculation
    ###################################################################################################################
    if _same(mdl, data):
        U, R = mdl['U'], {'V': mdl['V'], 'C': mdl['Cr'], 'G': mdl['Gr'], 'B': mdl['Br'], 'r': mdl['r'], 'tRed': 0.0}
        out['new'] = False
        print("INFO: The testing data belong to the board of the model")
    else:
        U = sources(data['X2'])
        R = reduce(matrices(data.get('Data')), U, mdl['q'])
        out['new'] = True
        print("INFO: New board or new heat sources: %d states, reduction in %.3f sec" % (R['r'], R['tRed']))
    x2 = [simulate(R, np.asarray(Q, dtype=float) @ U, Ts, mdl['hold']) for Q in data['X2']]
    y2 = [x @ R['V'].T + (np.asarray(r, dtype=float) if absT else 0.0) for x, r in zip(x2, data['r2'])]

    ###################################################################################################################
    # Post-Processing
    ###################################################################################################################
    out['odeTime'] = time.time() - tStart
    out['tRed'] = R['tRed']
    out['r'] = R['r']
    out['y'] = np.concatenate(y2)
    out['theta_hat'] = np.concatenate(x2)

    ###################################################################################################################
    # MSG Out
    ###################################################################################################################
    print("DONE: Solving Krylov Model")

    ###################################################################################################################
    # Return
    ###################################################################################################################
    return out


#######################################################################################################################
# References
#######################################################################################################################
