#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         simFoster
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
This function simulates a Foster network with K RC pairs on any time grid (uniform, log-spaced or irregular). The
losses are held constant between two samples (zero-order hold, P(i-1) from t(i-1) to t(i), as in the coupled Cauer
network sfNet), and every RC pair is solved exactly over every step Δt_i = t(i) - t(i-1):

    T_k(i) = a·T_k(i-1) + R_k·(1 - a)·P(i-1),     a = exp(-Δt_i/τ_k),     T(i) = Σ_k T_k(i),     T_k(0) = 0

with R_k the thermal resistance (K/W), τ_k the time constant (sec) and P the losses (W). The step response of the
network is therefore the exact Foster impedance Zth(t) = Σ_k R_k·(1 - exp(-t/τ_k)) on every grid. On a uniform grid
the recursion is evaluated with scipy.signal.lfilter (fast path). R and τ can also change over time (array Nt x K,
e.g. a resistance that depends on the volume flow); the values at the start of every step are used.
Inputs:     1) R:       thermal resistances (K) or (Nt x K) (K/W)
            2) tau:     time constants (K) or (Nt x K) (sec)
            3) P:       losses (Nt) (W)
            4) t:       sampling time Ts (sec) for a uniform grid or time vector (Nt) (sec)
Outputs:    1) T:       temperature rise (Nt) (K)
            2) Tn:      temperature rise of every RC pair (Nt x K) (K)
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
import numpy as np
from scipy.signal import lfilter


#######################################################################################################################
# Additional Functions
#######################################################################################################################
def stepCoef(h):
    """Coefficients a = exp(-h), g = 1 - a and the first-order-hold term c = 1 - (1 - a)/h of a step (h = Δt/τ)."""
    h = np.asarray(h, dtype=float)
    a = np.exp(-h)
    g = -np.expm1(-h)
    with np.errstate(divide='ignore', invalid='ignore'):
        c = np.where(h < 1e-4, h / 2 - h ** 2 / 6, 1 - g / np.where(h > 0, h, 1))
    return a, g, c


def isUniform(t, rtol=1e-6):
    """True if the time vector t has a constant step (relative tolerance rtol)."""
    t = np.asarray(t, dtype=float).ravel()
    if len(t) < 3:
        return True
    d = np.diff(t)
    return bool(np.max(d) - np.min(d) <= rtol * max(np.max(np.abs(d)), 1e-300))


#######################################################################################################################
# Main Function
#######################################################################################################################
def simFoster(R, tau, P, t):
    ###################################################################################################################
    # Initialisation
    ###################################################################################################################
    P = np.asarray(P, dtype=float).ravel()
    Nt = len(P)
    R = np.asarray(R, dtype=float)
    tau = np.asarray(tau, dtype=float)
    vary = R.ndim == 2 or tau.ndim == 2
    K = R.shape[-1] if R.ndim > 0 else 1
    R = np.broadcast_to(R if R.ndim == 2 else np.atleast_1d(R)[None, :], (Nt, K)) if vary else np.atleast_1d(R)
    tau = np.broadcast_to(tau if tau.ndim == 2 else np.atleast_1d(tau)[None, :], (Nt, K)) if vary else \
        np.atleast_1d(tau)
    tau = np.maximum(tau, 1e-300)
    Tn = np.zeros((Nt, K))
    if Nt < 2:
        return [Tn.sum(axis=1), Tn]

    # ==============================================================================
    # Time Grid
    # ==============================================================================
    if np.ndim(t) == 0:
        Ts, tv = float(t), None
    else:
        tv = np.asarray(t, dtype=float).ravel()[0:Nt]
        Ts = float(tv[1] - tv[0]) if isUniform(tv) else None

    ###################################################################################################################
    # Calculation
    ###################################################################################################################
    # ==============================================================================
    # Uniform Grid and Constant Parameters (lfilter)
    # ==============================================================================
    if Ts is not None and not vary:
        for k in range(0, K):
            a, g, _ = stepCoef(Ts / tau[k])
            Tn[:, k] = lfilter([0.0, R[k] * g], [1.0, -a], P)

    # ==============================================================================
    # Any Grid (step by step, vectorised over K)
    # ==============================================================================
    else:
        dt = np.full(Nt - 1, Ts) if Ts is not None else np.diff(tv)
        Rs = R[0:Nt - 1] if vary else R[None, :]
        ts = tau[0:Nt - 1] if vary else tau[None, :]
        a, g, _ = stepCoef(dt[:, None] / ts)
        u = Rs * g * P[0:Nt - 1, None]
        x = np.zeros(K)
        for i in range(1, Nt):
            x = a[i - 1] * x + u[i - 1]
            Tn[i] = x

    ###################################################################################################################
    # Return
    ###################################################################################################################
    return [Tn.sum(axis=1), Tn]


#######################################################################################################################
# References
#######################################################################################################################
