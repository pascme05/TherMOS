#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         krFit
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
This function builds the Krylov model (KR mode): a block Krylov reduction (calcKrylov) of the thermal matrices of a
board. The board designer writes these matrices into the data file:

    C·dθ/dt = −G·θ + V·Q(t),       θ = T − T_ref

    Cn (M) heat capacities (Ws/K), Gi, Gj, Gv triplets of the conductance matrix (M x M) incl. the cooling (W/K),
    Vn (N) control volumes (m³). M = N, or M > N if the board has nodes that the file does not show (heat sink plane
    below a board that is described by one layer); they carry no loss.

No temperature is needed: the basis follows from the matrices and from the places of the heat sources. The heat
generation Q (Nt x N) (W/m³) of all profiles is written as Q = p(t)·Uᵀ (singular value decomposition); S = number of
independent heat sources, U (N x S) their places, p (Nt x S) their strength.
Inputs:     1) data:    training data (X2: heat generation per profile, Data: geometry and matrices)
            2) val:     validation data (not used)
            3) para:    all simulation parameters (Mdl.kr.q: moment blocks, Mdl.kr.hold: load between two samples)
            4) legacy:  not used
Outputs:    1) mdl:     model (q, hold, U, S, N, r, tau, V, Cr, Gr, Br, tRed, sig)
Functions:  krPara(para):       settings with defaults
            matrices(D):        C, G, V of a data file, or exit with an explanation
            reduce(op, U, q):   reduced model of one board
            signature(op):      short fingerprint of the matrices; krSol uses it to recognise the same board

V1.0: 30.12.2026, Pascal Schirmer
- Krylov mode of the branch 2D2D_PINN; boards with a heat sink plane (hidden nodes)
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.model.KR.calcKrylov import basis

# ==============================================================================
# External
# ==============================================================================
import hashlib
import sys
import numpy as np
import scipy.sparse as sp

#######################################################################################################################
# Settings
#######################################################################################################################
KEYS = ('Cn', 'Gi', 'Gj', 'Gv', 'Vn')                                   # matrices in the data file
TOL = 1e-6                                                              # smallest source that counts (relative)
SMAX = 32                                                               # largest number of heat sources


#######################################################################################################################
# Additional Functions
#######################################################################################################################
def krPara(para):
    """Settings of the KR mode; config workbooks without the category 'kr' use the defaults."""
    kr = para.get('Mdl', {}).get('kr', {}) or {}
    q, hold = kr.get('q', 4), kr.get('hold', 0)
    return {'q': max(int(4 if q is None else q), 1), 'hold': int(hold or 0)}


def matrices(D):
    """Matrices {'C' (M), 'G' (sparse M x M), 'V' (N)} of a data file."""
    if not isinstance(D, dict) or not all(k in D for k in KEYS):
        sys.exit("ERROR: The KR mode needs the thermal matrices of the board in the data file (Cn, Gi, Gj, Gv, Vn). The "
                 "board designer writes them. Use the PO or PS mode for data without these matrices")
    C, V = np.ravel(D['Cn']).astype(float), np.ravel(D['Vn']).astype(float)
    ij = (np.ravel(D['Gi']).astype(int), np.ravel(D['Gj']).astype(int))
    return {'C': C, 'G': sp.coo_matrix((np.ravel(D['Gv']).astype(float), ij), shape=(len(C), len(C))).tocsr(), 'V': V}


def sources(X2, tol=TOL):
    """Places U (N x S, orthonormal columns) of the independent heat sources of all profiles."""
    Q = np.concatenate([np.asarray(q, dtype=float) for q in X2])
    U = np.zeros((Q.shape[1], 0))
    act = np.flatnonzero(np.max(np.abs(Q), axis=0) > 0)
    if len(act) == 0:
        return U
    Qa = Q[:, act]
    if len(Qa) > 4000:                                                  # the rank follows from a part of the samples
        Qa = Qa[np.linspace(0, len(Qa) - 1, 4000).astype(int)]
    [_, sv, Vt] = np.linalg.svd(Qa, full_matrices=False)
    S = int(min(np.sum(sv > tol * sv[0]), SMAX))
    U = np.zeros((Q.shape[1], S))
    U[act] = Vt[0:S].T
    sgn = np.sign(np.sum(U, axis=0))
    return U * np.where(sgn == 0, 1.0, sgn)[None, :]


def reduce(op, U, q):
    """Reduced model of a board; the basis V is returned for the N visible nodes."""
    if U.shape[1] == 0:
        sys.exit("ERROR: KR mode: the data contain no heat source")
    N = len(op['V'])
    B = np.zeros((len(op['C']), U.shape[1]))
    B[0:N] = op['V'][:, None] * U
    R = basis(op['C'], op['G'], B, q)
    R['V'] = R['V'][0:N]
    return R


def signature(op):
    h = hashlib.md5()
    for a in (op['C'], op['G'].tocsr().data, op['V']):
        h.update(np.asarray([f"{v:.8e}" for v in a[::max(len(a) // 2000, 1)]] + [f"{np.sum(a):.8e}"]).tobytes())
    return h.hexdigest()


#######################################################################################################################
# Main Function
#######################################################################################################################
def krFit(data, val, para, legacy=0):
    ###################################################################################################################
    # MSG IN
    ###################################################################################################################
    print("------------------------------------------")
    print("START: Reducing Krylov Model")
    print("------------------------------------------")

    ###################################################################################################################
    # Initialisation
    ###################################################################################################################
    kp = krPara(para)
    gen = para['Par']['gen']
    if int(gen.get('normX', 1) or 1) != 1 or int(gen.get('normY', 1) or 1) != 1:
        sys.exit("ERROR: The KR mode works with physical units: switch the scaling of the inputs and outputs off "
                 "(Par.gen.normX = 1, Par.gen.normY = 1)")
    op = matrices(data.get('Data'))
    if np.shape(data['X2'][0])[1] != len(op['V']):
        sys.exit("ERROR: The KR mode needs the heat at all nodes: set Dat.gen.dOut to the dimension of the data")

    ###################################################################################################################
    # Calculation
    ###################################################################################################################
    U = sources(data['X2'])
    R = reduce(op, U, kp['q'])

    ###################################################################################################################
    # Post-Processing
    ###################################################################################################################
    mdl = dict(kp, U=U, S=int(U.shape[1]), N=len(op['V']), M=len(op['C']), r=R['r'], tau=R['tau'], V=R['V'], Cr=R['C'],
               Gr=R['G'], Br=R['B'], tRed=R['tRed'], sig=signature(op))
    print("INFO: %d nodes, %d heat sources, %d moment blocks -> %d states" % (mdl['M'], mdl['S'], kp['q'], R['r']))
    print("INFO: Slowest time constant %.3g sec, fastest %.3g sec, reduction in %.3f sec (no temperature data used)" %
          (R['tau'][0], R['tau'][-1], R['tRed']))

    ###################################################################################################################
    # MSG Out
    ###################################################################################################################
    print("DONE: Reducing Krylov Model")

    ###################################################################################################################
    # Return
    ###################################################################################################################
    return mdl


#######################################################################################################################
# References
#######################################################################################################################
