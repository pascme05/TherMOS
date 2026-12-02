#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         genFosterData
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
This script generates the synthetic data of the Foster and Cauer tutorials (data/tutorial/data_Tutorial_Foster.xlsx).
Every sheet is simulated with a known network, so the tutorials can compare the fitted parameters with the true ones.
The true values are listed in the sheet 'truth'. Sheets (columns time, time_id, id, losses Pv (W), temperatures
T (°C), references Tc (°C), volume flow Vdot (l/min)):

    Zth_log         one source, 10 W step, log-spaced time 1 µs ... 1000 s (20 points per decade), Foster network with
                    R = 0.05/0.2/0.4/0.8 K/W, τ = 1e-5/1e-3/0.1/100 s, noise 0.2 % + 1 mK            (rc_logtime)
    Zth_cross       two coupled sources (Cauer, 3 stages), only source 1 heated (10 W), log time 10 ms ... 3000 s;
                    T2 shows the delayed cross-heating                                                 (rc_negative)
    Mat-1 … Mat-3   three coupled sources (Cauer, 3 stages), source i heated alone (10 W), Ts = 1 s, 1500 s
    Mat-mix         all three sources with independent loss profiles (test), Ts = 1 s, 1500 s          (rc_matrix)
    Flow-2/4/8/6    one source, Foster R = 0.1/0.3/0.2 K/W, τ = 2/30/300 s; pair 3 (heat sink to coolant) depends on
                    the volume flow: R_3 = 0.2·(V/4)^-0.8, τ_3 = 300·(V/4)^-0.8; 20 W for 1000 s, then 5 W; Ts = 1 s;
                    V = 2/4/8 l/min training, 6 l/min testing                                         (rc_flow)
    FlowVar-1 … 3   two coupled sources (Cauer, 3 stages), stage 3 (to the coolant) of both sources follows
                    R = R0·(V/4)^-0.8; the flow changes within the profile (steps between 2 and 8 l/min) (sf_flow)
    FlowTc-1 … 4    two coupled sources (Cauer, 3 stages), stage 3 follows the flow and the coolant temperature:
                    R = R0·(V/4)^-0.8·(1 - 0.006·(Tc - 40)); flow steps every 300 s (2 … 8 l/min) and coolant
                    temperature steps every 420 s (25/40/55 °C) independent of each other; the coolant temperature
                    is also the reference Tc1, Tc2 of the outputs; 1-3 training, 4 testing             (sf_flowtc)
    CplRC-1, -2     two sources coupled through a mass between them (RC section at stage 2: 2 K/W - 2000 Ws/K - 2 K/W,
                    τ ≈ 2000 s), only source 1 / 2 heated (20 W for 1500 s, then off), 3000 s
    CplRC-mix       both sources with independent load profiles (test)                                  (sf_rccpl)

Usage:      python setup/tutorial/genFosterData.py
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
from src.py.numeric.simFoster import simFoster
from src.py.numeric.fitFoster import simDep
from src.py.model.SF.sfNet import sfNet

# ==============================================================================
# External
# ==============================================================================
import numpy as np
import pandas as pd

#######################################################################################################################
# Parameters
#######################################################################################################################
TC = 25.0                                                                                    # coolant temperature (°C)
RNG = np.random.default_rng(42)

# Foster network of the log-spaced step response
R_LOG = np.array([0.05, 0.2, 0.4, 0.8])                                                                         # (K/W)
TAU_LOG = np.array([1e-5, 1e-3, 1e-1, 1e2])                                                                     # (sec)

# Cauer networks: p = log[R (M·Nr), C (M·Nr), g (Nr·M(M-1)/2)]
P_CROSS = np.log(np.r_[[0.3, 0.6, 0.5, 0.3, 0.6, 0.5], [0.5, 20.0, 400.0, 0.5, 20.0, 400.0],
                       [0.02, 1.0, 5.0]])                                                                   # 2 sources
P_MAT = np.log(np.r_[[0.3, 0.8, 0.4, 0.25, 0.7, 0.4, 0.35, 0.9, 0.4], [1.0, 30.0, 300.0, 1.2, 30.0, 300.0, 0.8, 25.0,
                     300.0], [0.01, 0.01, 0.01, 0.5, 0.2, 0.5, 2.0, 1.0, 2.0]])                             # 3 sources
P_FV = np.log(np.r_[[0.2, 0.5, 0.3, 0.25, 0.5, 0.3], [1.0, 40.0, 500.0, 1.0, 40.0, 500.0], [0.01, 0.5, 3.0]])

# Foster network with a flow-dependent pair
R_FL = np.array([[0.1, 0.3, 0.2]])                                                                              # (K/W)
TAU_FL = np.array([[2.0, 30.0, 300.0]])                                                                         # (sec)
B_FL = -0.8                                                                                    # power law exponent (-)
V0 = 4.0                                                                                       # reference flow (l/min)

# Cauer network with flow and coolant temperature dependent stage 3
TC0 = 40.0                                                                        # reference coolant temperature (°C)
B_TC = -0.006                                                                           # linear coefficient (1/K)

# Cauer network with an RC section between the sources (sfNet cpl = 2): coupling [g_a, g_b, C] per stage
P_RC = np.log(np.r_[[0.2, 0.5, 0.3, 0.25, 0.5, 0.3], [1.0, 40.0, 500.0, 1.0, 40.0, 500.0],
                    [0.005, 0.005, 0.01, 0.5, 0.5, 2000.0, 0.01, 0.01, 1.0]])


#######################################################################################################################
# Functions
#######################################################################################################################
def _sheet(t, cols, sid=1):
    df = pd.DataFrame({'time': t, 'time_id': t, 'id': np.full(len(t), sid), **cols})
    units = {'time': 'sec', 'time_id': 'sec', 'id': '-'}
    for c in cols:
        units[c] = 'W' if c.startswith('Pv') else ('l/min' if c == 'Vdot' else 'degC')
    return pd.concat([pd.DataFrame([units]), df], ignore_index=True)


def _noise(T, rel=0.0, ab=0.02):
    return T + rel * (T - TC) * RNG.standard_normal(T.shape) + ab * RNG.standard_normal(T.shape)


def _cols(P, T, M):
    out = {}
    for i in range(0, M):
        out['Pv%d' % (i + 1)] = P[:, i]
    for i in range(0, M):
        out['T%d' % (i + 1)] = np.round(T[:, i], 5)
    for i in range(0, M):
        out['Tc%d' % (i + 1)] = np.full(len(P), TC)
    return out


def _profile(t, levels, seed):
    """Piece-wise constant random loss profile (drive-cycle like), one level per 60 s."""
    r = np.random.default_rng(seed)
    n = int(np.ceil(t[-1] / 60)) + 1
    v = r.choice(levels, n)
    return v[np.minimum((t // 60).astype(int), n - 1)]


#######################################################################################################################
# Calculation
#######################################################################################################################
def main():
    sheets = {}

    # ==============================================================================
    # Log-spaced step response (one source)
    # ==============================================================================
    t = np.r_[0, np.logspace(-6, 3, 181)]
    P = np.full((len(t), 1), 10.0)
    T = TC + simFoster(R_LOG, TAU_LOG, P[:, 0], t)[0][:, None]
    sheets['Zth_log'] = _sheet(t, _cols(P, _noise(T, 0.002, 0.001), 1))

    # ==============================================================================
    # Cross-heating (two coupled sources, only source 1 heated)
    # ==============================================================================
    t = np.r_[0, np.logspace(-2, np.log10(3000), 120)]
    P = np.c_[np.full(len(t), 10.0), np.zeros(len(t))]
    T = TC + sfNet(P_CROSS, 2, 3, [P], [t])[0]
    sheets['Zth_cross'] = _sheet(t, _cols(P, _noise(T, 0.002, 0.001), 2))

    # ==============================================================================
    # Zth matrix (three coupled sources)
    # ==============================================================================
    t = np.arange(0, 1501, 1.0)
    for i in range(0, 3):
        P = np.zeros((len(t), 3))
        P[:, i] = 10.0
        T = TC + sfNet(P_MAT, 3, 3, [P], 1.0)[0]
        sheets['Mat-%d' % (i + 1)] = _sheet(t, _cols(P, _noise(T), 3))
    P = np.c_[_profile(t, [0, 5, 10, 15], 1), _profile(t, [0, 5, 10], 2), _profile(t, [0, 10, 20], 3)].astype(float)
    T = TC + sfNet(P_MAT, 3, 3, [P], 1.0)[0]
    sheets['Mat-mix'] = _sheet(t, _cols(P, _noise(T), 3))

    # ==============================================================================
    # Flow-dependent Foster network (one source, constant flow per sheet)
    # ==============================================================================
    t = np.arange(0, 2001, 1.0)
    P = np.where(t < 1000, 20.0, 5.0)[:, None]
    dep = {'idx': [2], 'law': 2, 'x0': V0, 'b': np.array([[B_FL]])}
    for V in (2, 4, 8, 6):
        x = np.full(len(t), float(V))
        T = TC + simDep(R_FL, TAU_FL, P, t, x, dep)[:, None]
        cols = _cols(P, _noise(T), 1)
        cols['Vdot'] = x
        sheets['Flow-%d' % V] = _sheet(t, cols)

    # ==============================================================================
    # Cauer network with a time-varying flow (two sources)
    # ==============================================================================
    t = np.arange(0, 3001, 1.0)
    depC = {'idx': [2], 'law': 2, 'x0': V0, 'b': np.array([[B_FL], [B_FL]])}
    for e in range(0, 3):
        r = np.random.default_rng(10 + e)
        V = r.choice([2.0, 3.0, 4.0, 6.0, 8.0], 10)[np.minimum((t // 300).astype(int), 9)]
        P = np.c_[_profile(t, [0, 10, 20], 20 + e), _profile(t, [0, 10, 20], 30 + e)].astype(float)
        T = TC + sfNet(P_FV, 2, 3, [P], 1.0, None, dict(depC, x2=[V[:, None]]))[0]
        cols = _cols(P, _noise(T), 2)
        cols['Vdot'] = V
        sheets['FlowVar-%d' % (e + 1)] = _sheet(t, cols)

    # ==============================================================================
    # Cauer network with flow and coolant temperature (two dependence variables)
    # ==============================================================================
    t = np.arange(0, 3601, 1.0)
    depT = {'idx': [2], 'law': [2, 1], 'x0': [V0, TC0], 'b': np.array([[[B_FL, B_TC]], [[B_FL, B_TC]]]),
            'var': ['Vdot', 'Tc']}
    for e in range(0, 4):
        r = np.random.default_rng(40 + e)
        V = r.choice([2.0, 3.0, 4.0, 6.0, 8.0], 12)[np.minimum((t // 300).astype(int), 11)]
        Tc = r.choice([25.0, 40.0, 55.0], 9)[np.minimum((t // 420).astype(int), 8)]
        P = np.c_[_profile(t, [0, 10, 20], 60 + e), _profile(t, [0, 10, 20], 70 + e)].astype(float)
        x = np.stack([np.repeat(V[:, None], 2, axis=1), np.repeat(Tc[:, None], 2, axis=1)], axis=2)
        T = Tc[:, None] + sfNet(P_FV, 2, 3, [P], 1.0, None, dict(depT, x2=[x]))[0]
        cols = _cols(P, _noise(T), 2)
        cols['Tc1'], cols['Tc2'] = Tc, Tc
        cols['Vdot'] = V
        sheets['FlowTc-%d' % (e + 1)] = _sheet(t, cols)

    # ==============================================================================
    # Cauer network with an RC section between the sources
    # ==============================================================================
    t = np.arange(0, 3001, 1.0)
    for i in range(0, 2):
        P = np.zeros((len(t), 2))
        P[t < 1500, i] = 20.0
        T = TC + sfNet(P_RC, 2, 3, [P], 1.0, cpl=2)[0]
        sheets['CplRC-%d' % (i + 1)] = _sheet(t, _cols(P, _noise(T), 2))
    P = np.c_[_profile(t, [0, 10, 20], 1), _profile(t, [0, 10, 20], 2)].astype(float)
    T = TC + sfNet(P_RC, 2, 3, [P], 1.0, cpl=2)[0]
    sheets['CplRC-mix'] = _sheet(t, _cols(P, _noise(T), 2))

    # ==============================================================================
    # Truth
    # ==============================================================================
    truth = pd.DataFrame({'Sheet': ['Zth_log'] * 2 + ['Flow-*'] * 3 + ['FlowTc-*'] * 2 + ['CplRC-*'] * 3,
                          'Parameter': ['R (K/W)', 'tau (sec)', 'R0 (K/W) at V0 = 4 l/min', 'tau0 (sec) at V0',
                                        'power law exponent b of pair 3',
                                        'stage 3: R = R0*(V/4)^b1*(1 + b2*(Tc - 40)), R0 (K/W) of source 1 / 2',
                                        'b1 (-), b2 (1/K)',
                                        'ladder R (K/W) source 1 / 2 (stage 1..3)',
                                        'ladder C (Ws/K) source 1 / 2 (stage 1..3)',
                                        'coupling per stage [R_a, R_b (K/W), C (Ws/K)]'],
                          'Value': [', '.join('%g' % v for v in R_LOG), ', '.join('%g' % v for v in TAU_LOG),
                                    ', '.join('%g' % v for v in R_FL[0]), ', '.join('%g' % v for v in TAU_FL[0]),
                                    '%g' % B_FL, '0.3 / 0.3', '%g, %g' % (B_FL, B_TC),
                                    '0.2, 0.5, 0.3 / 0.25, 0.5, 0.3', '1, 40, 500 / 1, 40, 500',
                                    '[200, 200, 0.01], [2, 2, 2000], [100, 100, 1]']})

    ###################################################################################################################
    # Saving
    ###################################################################################################################
    name = pjoin(base, 'data', 'tutorial', 'data_Tutorial_Foster.xlsx')
    with pd.ExcelWriter(name) as w:
        truth.to_excel(w, sheet_name='truth', index=False)
        for k, df in sheets.items():
            df.to_excel(w, sheet_name=k, index=False)
    print("DONE: %d sheets written to %s" % (len(sheets), name))


if __name__ == '__main__':
    main()
