#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         sfNet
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
This function builds and simulates the coupled Cauer network of the SF mode. Every heat source i (chip) has a Cauer
ladder of Nr RC stages from its junction node to the reference (heat sink / ambient); the junction nodes of all
sources are coupled stage by stage (k = 1 couples the junctions directly, deeper stages couple through the substrate /
heat sink, which delays the cross-heating). The coupling type cpl selects the element between stage k of the sources:

    (0) resistance:   R_ijk = 1/g_ijk between stage k of source i and stage k of source j (no extra node)
    (1) shared node:  one node s_k per stage with the capacitance Cs_k to the reference; every source is connected to it
                      with g_ik (common heat spreader / base plate; R_ijk = 1/g_ik + 1/g_jk in steady state)
    (2) RC section:   a T-section per pair and stage: g_ijk,a - node m_ijk with C_ijk to the reference - g_ijk,b (material
                      between two chips with its own heat capacity, R_ijk = 1/g_a + 1/g_b in steady state)

The extra nodes of (1) and (2) are appended after the ladder nodes. A capacitance between two nodes is not used: the
stored heat C·(T - T_ref) of a mass always refers to the reference, so every C connects a node to the reference.

    C·dT/dt = E·P(t) - G·T,      T_j = T[junction nodes]

    G = Σ_i,k (1/R_ik)·(e_ik - e_i,k+1)(e_ik - e_i,k+1)ᵀ + Σ_couplings g·(e_a - e_b)(e_a - e_b)ᵀ

with the ladder resistances R_ik (K/W), capacitances C_ik (Ws/K), the input matrix E (losses enter at the junction
nodes) and the unit vectors e of the nodes (the last stage of every ladder is connected to the reference). G is
symmetric and positive definite, so the network is passive and stable for any positive parameters. The simulation is
exact for piece-wise constant losses (zero-order hold) on any time grid: with S = C^½, the symmetric matrix
S⁻¹·G·S⁻¹ = V·Λ·Vᵀ gives decoupled modes z = Vᵀ·S·T,

    z_k[n] = exp(-λ_k·Δt_n)·z_k[n-1] + (1 - exp(-λ_k·Δt_n))/λ_k · b_k[n-1],      b = Vᵀ·S⁻¹·E·P

(uniform grid: one scipy.signal.lfilter per mode, otherwise a loop over the steps). Ladder resistances can depend on
one or two operating parameters x (dep): R_ik(x) = R_ik·f(x; b_ik) (see calcDep). For x constant within a profile the modal
solution is used with the resistances at that x; otherwise the steps are grouped into segments of constant x (x of
the step start) and every segment is solved with the modal solution of its network, carrying
the full node state from one segment to the next (exact for piece-wise constant x and losses).
Inputs:     1) p:       log-parameters [log R (M·Nr), log C (M·Nr), coupling (stage by stage, see cplNum):
                        (0) log g (Nr·M(M-1)/2), (1) log g (Nr·M), log Cs (Nr), (2) [log g_a, log g_b, log C]
                        per pair (3·Nr·M(M-1)/2)]
            2) M:       number of heat sources (junction nodes)
            3) Nr:      number of Cauer stages per source
            4) P2:      list of loss profiles (Nt x M) (W), None returns the matrices only
            5) Ts:      sampling time (sec) or list of time vectors (one per profile)
            6) T0:      list of initial junction temperature rises (M) per profile or None (zero, steady start)
            7) dep:     None or {'idx': stages (0-based), 'law', 'x0', 'b': (M x nd [x nb]), 'x2': list of
                        (Nt x M) or (Nt x M x V) (V: number of variables)}
            8) cpl:     coupling type (0) resistance, (1) shared node per stage, (2) RC section per pair and stage
Outputs:    1) out:     list of junction temperature rises (Nt x M) (K) per profile, or [G, C, E] for P2 = None

V1.1: 01.12.2026, Pascal Schirmer
- Any time grid (time vector per profile) and ladder resistances that depend on an operating parameter

V1.2: 02.12.2026, Pascal Schirmer
- Two dependence variables; coupling by a shared node with capacitance (cpl = 1) or by an RC section (cpl = 2)
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.general.calcDep import depFacN, depNorm

# ==============================================================================
# External
# ==============================================================================
import numpy as np
from scipy.signal import lfilter


#######################################################################################################################
# Additional Functions
#######################################################################################################################
def cplNum(M, Nr, cpl=0):
    """Number of coupling parameters and of extra nodes of the coupling type cpl."""
    nP = M * (M - 1) // 2
    if int(cpl) == 1:
        return Nr * M + Nr, Nr
    if int(cpl) == 2:
        return 3 * Nr * nP, Nr * nP
    return Nr * nP, 0


def _add(G, a, b, g):
    G[a, a] += g
    G[b, b] += g
    G[a, b] -= g
    G[b, a] -= g


def _matrices(p, M, Nr, cpl=0):
    n = M * Nr
    nc, ne = cplNum(M, Nr, cpl)
    N = n + ne
    R = np.exp(p[0:n]).reshape(M, Nr)
    C = np.r_[np.exp(p[n:2 * n]), np.zeros(ne)]
    q = np.exp(p[2 * n:2 * n + nc])
    G = np.zeros((N, N))

    # Ladders
    for i in range(0, M):
        for k in range(0, Nr):
            a = i * Nr + k
            if k < Nr - 1:
                _add(G, a, a + 1, 1 / R[i, k])                              # stage k to stage k + 1
            else:
                G[a, a] += 1 / R[i, k]                                      # last stage to the reference

    # Coupling (stage by stage)
    if int(cpl) == 1:
        for k in range(0, Nr):
            for i in range(0, M):
                _add(G, i * Nr + k, n + k, q[k * M + i])
        C[n:n + Nr] = q[Nr * M:Nr * M + Nr]
    else:
        c = 0
        for k in range(0, Nr):
            for i in range(0, M):
                for j in range(i + 1, M):
                    a, b = i * Nr + k, j * Nr + k
                    if int(cpl) == 2:
                        _add(G, a, n + c, q[3 * c])
                        _add(G, n + c, b, q[3 * c + 1])
                        C[n + c] = q[3 * c + 2]
                    else:
                        _add(G, a, b, q[c])
                    c = c + 1

    # Input
    E = np.zeros((N, M))
    E[np.arange(0, M) * Nr, np.arange(0, M)] = 1
    return [G, C, E]


def _logF(dep, x, i, n):
    """ln f of dependent stage n of source i for the values x (... x V)."""
    return np.log(depFacN(x, dep, np.atleast_1d(dep['b'][i, n])))


def depLogF(dep, x, M, Nr):
    """Log factors ln f (M x Nr) of the ladder resistances for the dependence values x (M x V)."""
    lf = np.zeros((M, Nr))
    for i in range(0, M):
        for n, k in enumerate(dep['idx']):
            lf[i, k] = _logF(dep, x[i], i, n)
    return lf


def _x0(G, E, rows, T0):
    Rjj = np.linalg.inv(G)[rows][:, rows]
    return np.linalg.solve(G, E @ np.linalg.solve(Rjj, np.asarray(T0, dtype=float)))


def _simModal(G, C, E, P, t, T0, rows):
    S = np.sqrt(C)
    lam, V = np.linalg.eigh(G / S[:, None] / S[None, :])
    lam = np.maximum(lam, 1e-300)
    Bz = V.T @ (E / S[:, None])
    z0 = np.zeros(len(lam)) if T0 is None else V.T @ (S * _x0(G, E, rows, T0))
    b = np.asarray(P, dtype=float) @ Bz.T
    Z = np.zeros_like(b)
    if np.ndim(t) == 0:
        a = np.exp(-lam * t)
        gain = -np.expm1(-lam * t) / lam
        for k in range(0, len(lam)):
            Z[:, k] = lfilter([0.0, gain[k]], [1.0, -a[k]], b[:, k], zi=[z0[k]])[0]
    else:
        dt = np.diff(np.asarray(t, dtype=float))
        a = np.exp(-lam[None, :] * dt[:, None])
        gain = -np.expm1(-lam[None, :] * dt[:, None]) / lam[None, :]
        u = gain * b[0:-1]
        z = z0.copy()
        Z[0] = z
        for n in range(1, len(b)):
            z = a[n - 1] * z + u[n - 1]
            Z[n] = z
    T = (Z @ V.T) / S[None, :]
    return T[:, rows]


def _simSeg(p, M, Nr, P, t, T0, rows, dep, x, cpl=0):
    """
    Network with x changing over time: the steps are grouped into segments of constant ln f (exact values, so that
    the fit has smooth derivatives with respect to the law coefficients); every
    segment is solved exactly with the modal solution of its network, the full node state is carried over.
    """
    n = M * Nr
    N = n + cplNum(M, Nr, cpl)[1]
    Nt = len(P)
    P = np.asarray(P, dtype=float)
    dt = np.full(Nt - 1, float(t)) if np.ndim(t) == 0 else np.diff(np.asarray(t, dtype=float))
    LF = np.zeros((Nt, M, Nr))
    for i in range(0, M):
        for q, k in enumerate(dep['idx']):
            LF[:, i, k] = _logF(dep, x[:, i, :], i, q)
    LF = LF.reshape(Nt, n)
    T = np.zeros((Nt, M))
    cache = {}

    def modes(key):
        if key not in cache:
            pq = np.array(p, dtype=float)
            pq[0:n] = pq[0:n] + np.asarray(key)
            G, C, E = _matrices(pq, M, Nr, cpl)
            S = np.sqrt(C)
            lam, V = np.linalg.eigh(G / S[:, None] / S[None, :])
            cache[key] = (G, E, S, np.maximum(lam, 1e-300), V, V.T @ (E / S[:, None]))
        return cache[key]

    # initial state (network of the first sample)
    G, E, S, lam, V, Bz = modes(tuple(LF[0]))
    state = np.zeros(N) if T0 is None else _x0(G, E, rows, T0)
    T[0] = state[rows]

    # segments of steps j = 1..Nt-1 (step j uses x and P of sample j-1)
    chg = np.r_[0, np.where(np.any(np.diff(LF[0:Nt - 1], axis=0) != 0, axis=1))[0] + 1, Nt - 1]
    for a, e in zip(chg[0:-1], chg[1:]):
        if e <= a:
            continue
        G, E, S, lam, V, Bz = modes(tuple(LF[a]))
        z0 = V.T @ (S * state)
        u = P[a:e] @ Bz.T                                                   # inputs of the steps a+1 .. e
        h = dt[a:e]
        if np.ptp(h) <= 1e-9 * max(h[0], 1e-300):
            ak, gk = np.exp(-lam * h[0]), -np.expm1(-lam * h[0]) / lam
            Z = np.empty((e - a, N))
            for k in range(0, N):
                Z[:, k] = lfilter([0.0, gk[k]], [1.0, -ak[k]], np.r_[u[:, k], 0.0], zi=[z0[k]])[0][1:]
        else:
            ak = np.exp(-lam[None, :] * h[:, None])
            gk = -np.expm1(-lam[None, :] * h[:, None]) / lam[None, :]
            Z = np.empty((e - a, N))
            z = z0
            for m in range(0, e - a):
                z = ak[m] * z + gk[m] * u[m]
                Z[m] = z
        Tf = (Z @ V.T) / S[None, :]
        T[a + 1:e + 1] = Tf[:, rows]
        state = Tf[-1]
    return T


#######################################################################################################################
# Main Function
#######################################################################################################################
def sfNet(p, M, Nr, P2=None, Ts=1.0, T0=None, dep=None, cpl=0):
    ###################################################################################################################
    # Initialisation
    ###################################################################################################################
    p = np.asarray(p, dtype=float)
    cpl = int(cpl or 0)
    [G, C, E] = _matrices(p, M, Nr, cpl)
    if P2 is None:
        return [G, C, E]
    out = []
    rows = np.arange(0, M) * Nr                                         # junction nodes
    n = M * Nr
    dep = depNorm(dep)

    ###################################################################################################################
    # Calculation
    ###################################################################################################################
    for e, P in enumerate(P2):
        # ==============================================================================
        # Time Grid and Initial State
        # ==============================================================================
        t = Ts[e] if isinstance(Ts, (list, tuple)) else Ts
        if np.ndim(t) > 0:
            tv = np.asarray(t, dtype=float)
            d = np.diff(tv)
            if len(d) > 0 and np.max(d) - np.min(d) <= 1e-6 * np.max(np.abs(d)):
                t = float(d[0])
        T0e = None if T0 is None or T0[e] is None else T0[e]

        # ==============================================================================
        # Constant Network
        # ==============================================================================
        if dep is None:
            out.append(_simModal(G, C, E, P, t, T0e, rows))
            continue

        # ==============================================================================
        # Dependent Resistances
        # ==============================================================================
        x = np.asarray(dep['x2'][e], dtype=float)
        x = x[:, :, None] if x.ndim == 2 else x                             # (Nt x M x V)
        x = np.repeat(x[:, 0:1, :], M, axis=1) if x.shape[1] == 1 else x
        if np.all(np.ptp(x, axis=0) <= 1e-9 * np.maximum(np.max(np.abs(x), axis=0), 1e-12)):
            pq = p.copy()
            pq[0:n] = pq[0:n] + depLogF(dep, x[0], M, Nr).ravel()
            [Gq, Cq, Eq] = _matrices(pq, M, Nr, cpl)
            out.append(_simModal(Gq, Cq, Eq, P, t, T0e, rows))
        else:
            out.append(_simSeg(p, M, Nr, P, t, T0e, rows, dep, x, cpl))

    ###################################################################################################################
    # Return
    ###################################################################################################################
    return out


#######################################################################################################################
# References
#######################################################################################################################
