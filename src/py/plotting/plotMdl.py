#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         plotMdl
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
This function plots the structure of the trained models:
RC:     transient thermal impedance Zth(t) = Σ Rth_k·(1 - exp(-t/τ_k)) (K/W) and the RC pairs (Rth, τ, Cth).
SS/PS:  poles of the discrete system in the complex plane (unit circle = stability limit).
SF:     resistance matrix Rth (K/W) and the dependent ladder resistances R(x).
KR:     time constants of the reduced model and the first patterns (columns of V).
PO/PS:  singular values σ_i of the POD (log scale), captured energy and the first spatial modes φ_i (-).
DL/PI:  training and validation loss over the iterations/epochs.
Inputs:     1) data:    training, validation and testing data
            2) mdls:    dictionary of the models {tag: mdl}
            3) setup:   includes all simulation variables
Outputs:    None

V1.0: 07.11.2026, Pascal Schirmer
- Python port of plotMdl.m; one figure per model, also for multiple selected models

V1.1: 01.12.2026, Pascal Schirmer
- Foster: Zth_ji of all channels (log time) with the measured Zth = ΔT/P of loss-step training profiles, table of
  all RC pairs (negative Rth marked), dependent resistances R(x) over the training range of x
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
import matplotlib.pyplot as plt


# ==============================================================================
# Internal
# ==============================================================================
from src.py.general.calcDep import depNorm, depSweep, LAWS


#######################################################################################################################
# Additional Functions
#######################################################################################################################
def _isStep(P, i):
    P = np.asarray(P, dtype=float)
    Pi = P[1:, i]
    if len(Pi) < 3 or abs(Pi[0]) == 0 or np.ptp(Pi) > 1e-9 * abs(Pi[0]):
        return False
    others = np.delete(P, i, axis=1) if P.shape[1] > 1 else np.zeros((len(P), 1))
    return bool(np.max(np.abs(others)) <= 1e-9 * abs(Pi[0]))


def _plotDep(ax, items, dep, title):
    """
    Dependent resistances R(x1) on the axis ax: items = [(label, R0, b)]; two variables: one curve per level of x2
    (dashed: minimum, solid: x0, dotted: maximum of x2 in the training data).
    """
    d = depNorm(dep)
    ls = ['--', '-', ':']
    for c, (lab, R0, b) in enumerate(items):
        for n, (lv, x, f) in enumerate(depSweep(d, b)):
            ax.plot(x, R0 * f, color='C%d' % (c % 10), ls=ls[n] if len(d['var']) > 1 else '-',
                    label=lab + ', b = %s' % ', '.join('%.3g' % v for v in np.atleast_1d(b)) + (' (%s)' % lv
                                                                                              if lv else ''))
    lo, hi = d.get('xRange', [[v * 0.5, v * 1.5] for v in d['x0']])[0]
    ax.axvspan(lo, hi, color='0.9', zorder=0)
    ax.set_title('%s (%s law, grey: training range of %s)' % (title, ' x '.join(LAWS[v] for v in d['law']),
                                                              d['var'][0]), fontsize=9)
    ax.set_xlabel('Dependence variable x1 = %s' % d['var'][0])
    ax.set_ylabel('Rth (K/W)')
    ax.grid(True)
    ax.legend(fontsize=7)


def _plotFoster(data, m, setup):
    # ==============================================================================
    # Channels (models of V1.0 have one channel)
    # ==============================================================================
    if 'ch' in m:
        chs = [(j, ins, k, m['Rm'][j, ins, 0:k], m['taum'][j, ins, 0:k], m['dep'][n])
               for n, (j, ins, k) in enumerate(m['ch'])]
    else:
        chs = [(0, [0], m['K'], np.atleast_2d(m['Rth']), np.atleast_2d(m['tau']), None)]
    nIn, nOut = list(setup.get('inp', [])), list(setup.get('out', []))
    name = lambda lst, i, p: lst[i] if i < len(lst) else p + str(i + 1)
    tauAll = np.concatenate([np.ravel(c[4]) for c in chs])
    d = data.get('tr') if isinstance(data, dict) else None
    dtMin = m['Ts']
    if d is not None and 't2' in d:
        dt = np.concatenate([np.diff(np.asarray(t, dtype=float)) for t in d['t2']])
        dtMin = float(np.min(dt[dt > 0])) if np.any(dt > 0) else dtMin
    t = np.logspace(np.log10(min(dtMin, np.min(tauAll)) / 3), np.log10(np.max(tauAll) * 10), 400)
    hasDep = any(c[5] is not None and c[5].get('fitted', 0) == 1 for c in chs)

    # ==============================================================================
    # Zth (model and measured ΔT/P of loss-step training profiles)
    # ==============================================================================
    fig, ax = plt.subplots(1, 3 if hasDep else 2, figsize=(19 if hasDep else 14, 5),
                           gridspec_kw={'width_ratios': [2, 1.4, 1.2] if hasDep else [2, 1.4]})
    fig.suptitle('Foster Network (%s, K = %s)' % ('matrix' if m.get('mimo', 1) == 2 else 'pairs',
                                                 ', '.join(str(c[2]) for c in chs)))
    rows, neg = [], False
    for (j, ins, k, R, tau, dep) in chs:
        for n, i in enumerate(ins):
            Z = np.sum(R[n][:, None] * (1 - np.exp(-t[None, :] / tau[n][:, None])), axis=0)
            lab = 'Zth %s <- %s' % (name(nOut, j, 'T'), name(nIn, i, 'P'))
            ln = ax[0].semilogx(t, Z, label=lab + (' (x = x0)' if dep is not None else ''))[0]
            if d is not None and 'X2' in d:
                for x2, y2, t2 in zip(d['X2'], d['y2'], d['t2']):
                    if _isStep(x2, i):
                        y = np.asarray(y2, dtype=float)[:, j]
                        tt = np.asarray(t2, dtype=float) - float(t2[0])
                        P0 = float(np.asarray(x2, dtype=float)[1, i])
                        ax[0].semilogx(tt[1:], (y[1:] - y[0]) / P0, '.', ms=3, color=ln.get_color(), alpha=0.5)
            for q in range(0, k):
                neg = neg or R[n][q] < 0
                rows.append([name(nOut, j, 'T') + ' <- ' + name(nIn, i, 'P'), '%d' % (q + 1),
                             '%.4g%s' % (R[n][q], ' (neg.)' if R[n][q] < 0 else ''), '%.4g' % tau[n][q],
                             '%.4g' % (tau[n][q] / R[n][q]) if R[n][q] > 0 else '-'])
    ax[0].set_xlabel('Time t (sec, log scale)')
    ax[0].set_ylabel('Zth (K/W)')
    ax[0].set_title('Transient Thermal Impedance (lines: model, dots: measured ΔT/P of loss steps)', fontsize=9)
    ax[0].grid(True, which='both')
    ax[0].legend(fontsize=6, ncol=2 if len(rows) > 24 else 1, loc='upper left')
    if len(rows) <= 16:
        ax[1].axis('off')
        tb = ax[1].table(rows, colLabels=['Channel', 'k', 'Rth (K/W)', 'τ (sec)', 'Cth (Ws/K)'], loc='center')
        tb.auto_set_font_size(False)
        tb.set_fontsize(7)
        if neg:
            ax[1].set_title('Negative Rth: Foster fit only, Cth = τ/Rth is not physical', fontsize=8)
    else:
        S = np.sum(m['Rm'], axis=2)                                         # steady-state Rth_ji = Σ_k R_jik
        im = ax[1].imshow(S, cmap='viridis')
        for (r, c), v in np.ndenumerate(S):
            ax[1].text(c, r, '%.3g' % v, ha='center', va='center', fontsize=7,
                       color='w' if v < 0.6 * np.max(S) else 'k')
        ax[1].set_xticks(range(S.shape[1]), [name(nIn, i, 'P') for i in range(S.shape[1])], fontsize=7)
        ax[1].set_yticks(range(S.shape[0]), [name(nOut, i, 'T') for i in range(S.shape[0])], fontsize=7)
        ax[1].set_title('Steady-state Rth_ji = Σ_k R_jik (K/W)%s; %d RC pairs (see console)' %
                        (', with negative R' if neg else '', len(rows)), fontsize=8)
        fig.colorbar(im, ax=ax[1], label='Rth (K/W)')

    # ==============================================================================
    # Dependent Resistances R(x)
    # ==============================================================================
    if hasDep:
        for (j, ins, k, R, tau, dep) in chs:
            if dep is None or dep.get('fitted', 0) != 1:
                continue
            items = [('R%d %s <- %s' % (kk + 1, name(nOut, j, 'T'), name(nIn, i, 'P')), R[n][kk],
                      np.atleast_1d(dep['b'][n, q])) for n, i in enumerate(ins) for q, kk in enumerate(dep['idx'])]
            _plotDep(ax[2], items, dep, 'Dependent Rth')
    fig.tight_layout()


#######################################################################################################################
# Main Function
#######################################################################################################################
def plotMdl(data, mdls, setup):
    ###################################################################################################################
    # Calculation
    ###################################################################################################################
    for tag, m in mdls.items():
        # ==============================================================================
        # Foster
        # ==============================================================================
        if tag == 'rc':
            _plotFoster(data, m, setup)

        # ==============================================================================
        # State Space
        # ==============================================================================
        if 'sys' in m and isinstance(m['sys'], dict) and 'A' in m['sys']:
            lam = np.linalg.eigvals(m['sys']['A'])
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.plot(np.cos(np.linspace(0, 2 * np.pi, 200)), np.sin(np.linspace(0, 2 * np.pi, 200)), 'k--', lw=0.8)
            ax.plot(np.real(lam), np.imag(lam), 'rx', ms=8)
            ax.set_xlabel('Real Part (-)')
            ax.set_ylabel('Imaginary Part (-)')
            ax.set_title('Poles of the discrete %s model (n = %d)' % (tag.upper(), len(lam)))
            ax.set_aspect('equal')
            ax.grid(True)

        # ==============================================================================
        # Nodal Foster
        # ==============================================================================
        if tag == 'sf':
            d = m.get('dep')
            fig, axs = plt.subplots(1, 2 if d else 1, figsize=(12 if d else 6, 5), squeeze=False)
            ax = axs[0, 0]
            im = ax.imshow(m['Rth'], cmap='viridis')
            fig.colorbar(im, ax=ax, label='Rth (K/W)')
            ax.set_title('Thermal Resistance Matrix' + (' (x = x0)' if d else ''))
            ax.set_xlabel('Heated Node (-)')
            ax.set_ylabel('Node (-)')
            if d:
                items = [('R source %d, stage %d' % (i + 1, k + 1), m['Rlad'][i, k], np.atleast_1d(d['b'][i, q]))
                         for i in range(0, m['M']) for q, k in enumerate(d['idx'])]
                _plotDep(axs[0, 1], items, d, 'Dependent ladder resistances')
            fig.tight_layout()

        # ==============================================================================
        # Proper Orthogonal Decomposition
        # ==============================================================================
        if 'rPhi' in m:
            K = m['K']
            n = min(K, 4)
            fig, ax = plt.subplots(2, max(n, 2), figsize=(4 * max(n, 2), 7))
            fig.suptitle('POD of the %s model (K = %d, E = %.4f %%)' % (tag.upper(), K, m['E'] * 100))
            sv = np.asarray(m['lam'])
            ax[0, 0].semilogy(np.arange(1, len(sv) + 1), sv, 'o-')
            ax[0, 0].axvline(K, color='r', ls='--')
            ax[0, 0].set_xlabel('Mode i (-)')
            ax[0, 0].set_ylabel('Singular Value σ_i (K)')
            ax[0, 0].grid(True)
            ax[0, 1].plot(np.arange(1, len(sv) + 1), np.cumsum(sv ** 2) / np.sum(sv ** 2) * 100, 'o-')
            ax[0, 1].set_xlabel('Number of Modes K (-)')
            ax[0, 1].set_ylabel('Captured Energy Σσ² (%)')
            ax[0, 1].grid(True)
            for a in ax[0, 2:]:
                a.axis('off')
            S = m['sPhi']
            for i in range(0, n):
                F = S[..., S.shape[2] // 2, i] if S.ndim == 4 else S[..., i]
                im = ax[1, i].imshow(F, origin='lower', cmap='RdBu_r')
                ax[1, i].set_title('Spatial Mode φ_%d (-)' % (i + 1))
                fig.colorbar(im, ax=ax[1, i])
            for a in ax[1, n:]:
                a.axis('off')
            fig.tight_layout()

        # ==============================================================================
        # Krylov Reduction
        # ==============================================================================
        if tag == 'kr':
            geo = np.asarray(data['tr']['Data']['geo'], dtype=float)
            n = min(m['r'], 3)
            fig, ax = plt.subplots(1, n + 1, figsize=(4.2 * (n + 1), 4), squeeze=False)
            fig.suptitle('Krylov model: %d nodes -> %d states (%d heat sources, %d blocks)' % (m['M'], m['r'], m['S'],
                                                                                              m['q']))
            ax[0, 0].semilogy(np.arange(1, m['r'] + 1), m['tau'], 'o-')
            ax[0, 0].set_xlabel('State (-)')
            ax[0, 0].set_ylabel('Time constant (sec)')
            ax[0, 0].grid(True)
            for i in range(0, n):
                v = m['V'][:, i]
                s = np.ones(len(geo), dtype=bool) if geo.shape[1] < 3 else geo[:, 2] == geo[np.argmax(np.abs(v)), 2]
                im = ax[0, i + 1].scatter(geo[s, 0] * 1e3, geo[s, 1] * 1e3, c=v[s], s=8, marker='s', cmap='RdBu_r')
                ax[0, i + 1].set_aspect('equal')
                ax[0, i + 1].set_title('Pattern v_%d' % (i + 1))
                ax[0, i + 1].set_xlabel('x (mm)')
                fig.colorbar(im, ax=ax[0, i + 1])
            fig.tight_layout()

        # ==============================================================================
        # Deep Learning
        # ==============================================================================
        if tag in ('dl', 'pi'):
            info = m['info']
            fig, ax = plt.subplots(figsize=(9, 4.5))
            if 'iter' in info:
                ax.semilogy(info['iter'], info['loss'], lw=0.6, label='Training')
                ax.semilogy(info['valIter'], info['valLoss'], 'o-', label='Validation')
                ax.set_xlabel('Iteration (-)')
            else:
                ax.semilogy(np.arange(1, len(info['loss']) + 1), info['loss'], label='Training')
                ax.semilogy(np.arange(1, len(info['valLoss']) + 1), info['valLoss'], label='Validation')
                ax.set_xlabel('Epoch (-)')
            ax.set_ylabel('Loss (normalised units)')
            ax.set_title('Convergence of the %s model' % tag.upper())
            ax.legend()
            ax.grid(True, which='both')


#######################################################################################################################
# References
#######################################################################################################################
