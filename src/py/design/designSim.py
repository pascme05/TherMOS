#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         designSim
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
Temperatures of a design and its small model.
The boundary conditions give the temperature T_0 of the model without losses, G·(T_0 − T_a) = g. It equals T_a if all surfaces have
the same coolant. Every loss adds its own heating to T_0; all calculations over time start at T_0.
1) steady:   temperatures that no longer change, T = T_0 + G⁻¹·B·P, by one factorisation; heat through every surface
2) reduce:   small model by rational Krylov projection: the basis V holds the answers (G + s_k·C)⁻¹·B at a few rates s_k between
             zero (steady state) and the fastest change of interest. The projection of the symmetric matrices and the solution of
             the small eigenvalue problem give independent natural modes,

                 da_m/dt = −λ_m·a_m + b_m·P,      T_j(t) = T_0j + Σ_m c_jm·a_m(t)

3) network:  the same as a Foster matrix. The step response of output j to the loss i is a sum of RC pairs,

                 Z_ji(t) = Σ_m R_jim·(1 − exp(−t/τ_m)),      R_jim = c_jm·b_mi/λ_m,   τ_m = 1/λ_m

             in the format of partModel.partNet, so that ready models and training data are made in the same way as for a library
             part. Output of a source: its hottest cell in the steady state with all losses.
4) field:    temperature of all cells over time, exact for losses that are constant within a time step
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# External
# ==============================================================================
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

#######################################################################################################################
# Settings
#######################################################################################################################
RATES = (1.0, 12.0, 150.0, 2500.0)                                      # rates s_k in multiples of the slowest natural rate
CUT = 1e-3                                                              # RC pairs with a smaller share are joined
LU = dict(permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))


#######################################################################################################################
# Functions
#######################################################################################################################
def factor(A):
    """Factorisation of a symmetric positive definite matrix."""
    return spl.splu(sp.csc_matrix(A), **LU)


def steady(M, P=None):
    """
    Steady state for the losses P (default: losses of the design).
    Outputs:    'T' (N) (°C), 'T0' (N) (°C, without losses), 'Rth' (outputs x sources, K/W), 'hot' (cell of every
                output), 'q' {surface: heat out of the model (W)}, 'lu', 'X' (N x sources, K/W), 'P'
    """
    P = np.array([s['P'] for s in M['src']] if P is None else P, dtype=float)
    lu = factor(M['G'])
    X = lu.solve(M['B'])
    th = X @ (P if P.sum() > 0 else np.ones(len(P)))
    hot = np.array([(lambda m: m[np.argmax(th[m])])(np.nonzero(M['B'][:, j])[0]) for j in range(len(P))])
    th = X @ P
    T0 = M['Ta'] + (lu.solve(M['g']) if np.abs(M['g']).max() > 0 else np.zeros(len(th)))
    T = T0 + th
    if T.min() < -273.15:
        raise ValueError("The heat flux takes more heat than the parts produce, and the model gets colder than −273 °C. Use a smaller heat flux.")
    q = {**{k: float(g @ (T - M['bc'][k]['T'])) for k, g in M['gs'].items()}, **{k: float(v.sum()) for k, v in M['qs'].items()}}
    return {'T': T, 'T0': T0, 'Rth': X[hot], 'hot': hot, 'q': q, 'lu': lu, 'X': X, 'P': P}


def _ortho(V, W, c):
    """Adds the columns of W to the basis V, orthonormal with the heat capacities c as weights."""
    for w in W.T:
        n0 = np.sqrt(w @ (c * w))
        for _ in range(2):
            if V:
                Q = np.column_stack(V)
                w = w - Q @ (Q.T @ (c * w))
        n = np.sqrt(w @ (c * w))
        if n > 1e-9 * n0:
            V.append(w / n)
    return V


def reduce(M, S):
    """Small model: natural rates 'lam' (n), 'V' (N x n), 'b' (n x sources)."""
    c, V = M['C'], []
    W = S['X']
    for _ in range(3):                                                  # steady state and the slow changes
        V = _ortho(V, W, c)
        W = S['lu'].solve(c[:, None] * W)
    Q = np.column_stack(V)
    s0 = float(np.linalg.eigvalsh(Q.T @ (M['G'] @ Q))[0])
    for r in RATES:
        lu = factor(M['G'] + sp.diags(r * s0 * c))
        W = lu.solve(M['B'])
        V = _ortho(V, W, c)
        V = _ortho(V, lu.solve(c[:, None] * W), c)
    Q = np.column_stack(V)
    A = Q.T @ (M['G'] @ Q)
    lam, U = np.linalg.eigh((A + A.T) / 2)
    Q = Q @ U
    return {'lam': lam, 'V': Q, 'b': Q.T @ M['B'], 'T0': S['T0']}


def network(M, S, R, name='design'):
    """Foster matrix of the outputs in the format of partModel.partNet."""
    c, n = R['V'][S['hot']], len(M['src'])
    r = c[:, None, :] * R['b'].T[None, :, :] / R['lam']                 # outputs x sources x modes
    tau = 1 / R['lam']
    keep = np.max(np.abs(r) / np.maximum(S['Rth'].max(), 1e-30), axis=(0, 1)) > CUT
    keep[np.argmax(tau)] = True
    i = np.nonzero(keep)[0]
    near = i[np.argmin(np.abs(np.log(tau[:, None] / tau[i][None, :])), axis=1)]
    rr = np.stack([r[:, :, near == k].sum(axis=2) for k in i], axis=2)  # a small pair joins the nearest large one
    names = [s['name'] for s in M['src']]
    P = S['P'] if S['P'].sum() > 0 else np.ones(n)
    net = {'name': name, 'kind': 'design', 'Tmax': float(min(s['Tmax'] for s in M['src'])), 'nodal': None,
           'inp': ['P_' + k for k in names], 'out': ['T_' + k for k in names], 'share': list(P / P.sum()),
           'R': [[rr[a, b] for b in range(n)] for a in range(n)], 'tau': [[tau[i] for _ in range(n)] for _ in range(n)],
           'text': f"3D model with {len(M['C']):,} cells, reduced to {len(i)} time constants."}
    net['Rtot'] = rr.sum(axis=2)
    net['tauMax'] = float(max(t for t, v in zip(tau[i], np.abs(rr).max(axis=(0, 1))) if v > 0.02 * net['Rtot'].max()))
    return net


def zth(net, t):
    """Step response (outputs x sources x len(t)) (K/W)."""
    n, m = len(net['out']), len(net['inp'])
    return np.array([[(1 - np.exp(-np.outer(t, 1 / net['tau'][j][i]))) @ net['R'][j][i] for i in range(m)] for j in range(n)])


def field(R, P, Ts, cells=None):
    """Temperature (Nt x cells) (°C) for the losses P (Nt x sources), constant within a time step, start at T_0."""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    e = np.exp(-R['lam'] * Ts)
    g = ((1 - e) / R['lam'])[:, None] * R['b']
    a = np.zeros((len(P), len(e)))
    for k in range(1, len(P)):
        a[k] = e * a[k - 1] + g @ P[k]
    i = slice(None) if cells is None else cells
    return a @ R['V'][i].T + R['T0'][i]


def settle(net, P, share=0.95):
    """Time until the hottest output has reached this share of its final heating (s)."""
    t = np.geomspace(net['tauMax'] * 1e-3, net['tauMax'] * 12, 400)
    th = np.einsum('jit,i->jt', zth(net, t), P)
    y = th[np.argmax(th[:, -1])]
    return float(t[np.argmax(y >= share * y[-1])])


#######################################################################################################################
# References
#######################################################################################################################
# [1] A. C. Antoulas, Approximation of Large-Scale Dynamical Systems, SIAM, 2005.
# [2] T. Bechtold, E. B. Rudnyi, J. G. Korvink, Fast Simulation of Electro-Thermal MEMS, Springer, 2006.
