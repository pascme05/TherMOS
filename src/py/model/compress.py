#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         compress.py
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
Makes a trained model smaller (setup['small'] = 1). For every selected model several smaller candidates are built and
tested on the validation data; the smallest one within the permitted error setup['smallErr'] (RMSE in K) is stored as
mdl/mdl_<tag>_<name>_small. The test data are only used to report the error, not for the choice.
    1) RC:      merge the two RC pairs with the closest effect, then adjust all pairs to the heating curve
    2) SF:      merge two stages of every ladder, then adjust the network to its step responses
    3) SS:      balanced truncation: remove the states with the smallest effect, the steady state is kept [1]
    4) PO, PS:  fewer temperature patterns (modes); PS also balanced truncation of the state-space system
    5) DL, PI:  a) remove whole channels with small weights in steps, with a short training after each step [2]
                b) small new network that learns from the measurement and from the large network [3]
                c) weights with 8 bits instead of 32 bits
Inputs:     1) mdls:    trained models {tag: model}
            2) data:    data['tr'], data['vl'], data['te'] after the pre-processing
            3) setup:   all setup variables ('small', 'smallErr', 'smallEp')
            4) para:    all simulation parameters
            5) path:    includes all path variables
Outputs:    1) out:     {tag: {'rows': candidates, 'limit': K, 'pick': row or None, 'note': text,
                        'own': True if the validation data differ from the training data}}
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.data.normData import normData
from src.py.model.mdlReg import mdlReg
from src.py.model.DL.dlNet import ARCHS, BUILTIN, dlNet

# ==============================================================================
# External
# ==============================================================================
from os.path import join as pjoin
import contextlib
import copy
import io
import pickle
import time
import numpy as np
import torch
from scipy.linalg import cholesky, solve_discrete_lyapunov, svd
from scipy.optimize import least_squares

#######################################################################################################################
# Settings
#######################################################################################################################
SHARES = (0.75, 0.5, 0.25, 0.125)                                      # kept part of the channels
ONE = "The model has one pattern only. It cannot become smaller."
LEARN = (0.25,)                                                        # size of the network that learns from the large one


#######################################################################################################################
# RC Pairs
#######################################################################################################################
def _z(R, tau, t):
    return (1 - np.exp(-t[:, None] / tau)) @ R


def mergeRC(R, tau, K):
    """
    Foster chain with K pairs that follows the heating curve of the given chain. Two pairs a, b become one pair with
    R = Ra + Rb and R tau = Ra taua + Rb taub (same steady state and same area below it); afterwards all pairs are
    adjusted, the steady state stays the same.
    """
    R, tau = np.asarray(R, float).copy(), np.asarray(tau, float).copy()
    use = R != 0
    R, tau = R[use], tau[use]
    if len(R) <= K:
        return R, tau
    t = np.logspace(np.log10(tau.min() / 10), np.log10(tau.max() * 10), 200)
    z0, Rs = _z(R, tau, t), R.sum()
    while len(R) > K:
        best = None
        for a in range(len(R)):
            for b in range(a + 1, len(R)):
                r = R[a] + R[b]
                tm = (R[a] * tau[a] + R[b] * tau[b]) / r if r != 0 else 0
                if not (tm > 0 and np.isfinite(tm)):
                    continue
                keep = [i for i in range(len(R)) if i not in (a, b)]
                Rn, tn = np.r_[R[keep], r], np.r_[tau[keep], tm]
                e = np.sum((_z(Rn, tn, t) - z0) ** 2)
                if best is None or e < best[0]:
                    best = (e, Rn, tn)
        if best is None:                                                     # opposite pairs: drop the weakest one
            i = int(np.argmin(np.abs(R)))
            best = (0, np.delete(R, i), np.delete(tau, i))
        R, tau = best[1], best[2]

    def full(p):
        r = p[0:K - 1]
        return np.r_[r, Rs - r.sum()], np.exp(p[K - 1:])
    lo, hi = np.log(t[0]), np.log(t[-1])
    s = least_squares(lambda p: _z(*full(p), t) - z0, np.r_[R[:-1], np.clip(np.log(tau), lo, hi)], x_scale='jac', max_nfev=200,
                      bounds=(np.r_[np.full(K - 1, -np.inf), np.full(K, lo - 1e-9)], np.r_[np.full(K - 1, np.inf), np.full(K, hi + 1e-9)]))
    Rn, tn = full(s.x)
    if np.all(R > 0) and not np.all(Rn > 0):                                 # a passive chain stays passive
        Rn, tn = R, tau
    o = np.argsort(tn)
    return Rn[o], tn[o]


def _rc(m):
    if 'ch' not in m:
        m = dict(m, Rm=np.reshape(m['Rth'], (1, 1, -1)), taum=np.reshape(m['tau'], (1, 1, -1)),
                 ch=[(0, [0], int(np.size(m['Rth'])))], dep=[None], mimo=1)
    if any(d is not None for d in m['dep']):
        return [], "The resistances of this model depend on an operating value. Fewer RC pairs need a new fit."
    out, Kmax = [], max(k for _, _, k in m['ch'])
    for K in range(Kmax - 1, 0, -1):
        n = copy.deepcopy(m)
        n['Rm'], n['taum'] = np.zeros(m['Rm'].shape[:2] + (K,)), np.ones(m['Rm'].shape[:2] + (K,))
        n['ch'] = [(j, ins, min(k, K)) for j, ins, k in m['ch']]
        for j, ins, k in m['ch']:
            for i in ins:
                R, tau = mergeRC(m['Rm'][j, i, 0:k], m['taum'][j, i, 0:k], K)
                n['Rm'][j, i, 0:len(R)], n['taum'][j, i, 0:len(R)] = R, tau
        j, ins, k = n['ch'][0]
        n.update(K=K, Rth=n['Rm'][j, ins[0], 0:k], tau=n['taum'][j, ins[0], 0:k])
        n['Cth'] = n['tau'] / np.where(n['Rth'] != 0, n['Rth'], np.inf)
        out.append((f"{K} RC pair{'s' if K > 1 else ''}", n))
    return out, "Two RC pairs with a similar time constant become one." if out else "The model has one RC pair only."


#######################################################################################################################
# Ladder Networks
#######################################################################################################################
def _sfStep(p, M, Nr, t):
    """Heating curves of all sources for 1 W in each source (len(t) x M x M)."""
    from src.py.model.SF.sfNet import _matrices
    G, C, _ = _matrices(p, M, Nr)
    s = 1 / np.sqrt(C)
    lam, U = np.linalg.eigh(s[:, None] * G * s)
    j = np.arange(M) * Nr
    V = (s[:, None] * U)[j]
    return np.einsum('tn,in,jn->tij', (1 - np.exp(-np.outer(t, lam))) / lam, V, V)


def _sfMerge(p, M, Nr, k):
    """Start values: stages k and k + 1 of every ladder become one stage."""
    nP, n = M * (M - 1) // 2, M * Nr
    R, C = np.exp(p[0:n]).reshape(M, Nr), np.exp(p[n:2 * n]).reshape(M, Nr)
    g = np.exp(p[2 * n:]).reshape(Nr, nP)
    Rn, Cn, gn = np.delete(R, k, 1), np.delete(C, k, 1), np.delete(g, k, 0)
    Rn[:, k] = R[:, k + 1] + R[:, k] / 2                                    # half of the removed resistance to each side
    if k > 0:
        Rn[:, k - 1] += R[:, k] / 2
    Cn[:, k] = C[:, k] + C[:, k + 1]
    gn[k] = g[k] + g[k + 1]
    return np.log(np.r_[Rn.ravel(), Cn.ravel(), gn.ravel()])


def _sf(m):
    from src.py.model.SF.sfNet import _matrices
    if m.get('type') != 'net' or m.get('dep') is not None or int(m.get('cpl', 0) or 0) != 0:
        return [], "This step works for the coupled Cauer network with direct coupling and constant resistances."
    p, Nr = np.asarray(m['p'], float), int(m['Nr'])
    M = int(m.get('M', np.asarray(m['Rth']).shape[0]))
    if Nr < 2:
        return [], "The network has one stage for each source. It cannot become smaller."
    G, C, _ = _matrices(p, M, Nr)
    tau = 1 / np.linalg.eigvals(G / C[:, None]).real
    t = np.logspace(np.log10(max(tau.min(), tau.max() * 1e-6)), np.log10(tau.max() * 8), 60)
    z0 = _sfStep(p, M, Nr, t)
    w = 1 / np.max(np.abs(z0))
    out = []
    for n in range(Nr - 1, 0, -1):
        c = [_sfMerge(p, M, n + 1, k) for k in range(n)]
        c = min(c, key=lambda q: np.sum((_sfStep(q, M, n, t) - z0) ** 2))
        s = least_squares(lambda q: ((_sfStep(q, M, n, t) - z0) * w).ravel(), c, max_nfev=60, bounds=(c - 12, c + 12))
        p = s.x
        G, C, _ = _matrices(p, M, n)
        a = copy.deepcopy(m)
        a.update(p=p, Nr=n, M=M, Gth=G, Cth=np.diag(C))
        a['Rth'] = _sfStep(p, M, n, np.array([1e4 * tau.max()]))[0] if np.shape(m['Rth']) == (M, M) else \
            np.exp(p[0:M * n]).reshape(M, n)
        if 'Rlad' in a:
            a.update(Rlad=np.exp(p[0:M * n]).reshape(M, n), Clad=np.exp(p[M * n:2 * M * n]).reshape(M, n))
        if 'Rcpl' in a:
            a['Rcpl'] = np.exp(-p[2 * M * n:]).reshape(n, -1) if np.ndim(a['Rcpl']) == 2 else np.exp(-p[2 * M * n:])
        for k in ('p0', 'bnd', 'nAct'):
            a.pop(k, None)
        out.append((f"{n} stage{'s' if n > 1 else ''}", a))
    return out, "Two stages of every ladder become one."


#######################################################################################################################
# State Space
#######################################################################################################################
def truncSS(sys, n):
    """
    Balanced truncation of a stable discrete system to n states; the removed states follow without delay, so that the
    steady state stays the same. Returns the system and the Hankel singular values.
    """
    A, B, C, D = [np.atleast_2d(np.asarray(sys[k], float)) for k in ('A', 'B', 'C', 'D')]
    N = len(A)
    if np.max(np.abs(np.linalg.eigvals(A))) >= 1 - 1e-12:
        raise ValueError("the system is not stable")
    Wc, Wo = solve_discrete_lyapunov(A, B @ B.T), solve_discrete_lyapunov(A.T, C.T @ C)

    def root(W):
        W = (W + W.T) / 2
        return cholesky(W + np.eye(N) * 1e-14 * max(np.trace(W), 1e-300), lower=True)
    Lc, Lo = root(Wc), root(Wo)
    U, h, Vt = svd(Lo.T @ Lc)
    T, Ti = Lc @ Vt.T / np.sqrt(h), (U / np.sqrt(h)).T @ Lo.T
    A, B, C = Ti @ A @ T, Ti @ B, C @ T
    X = np.linalg.inv(np.eye(N - n) - A[n:, n:])
    out = dict(sys, A=A[:n, :n] + A[:n, n:] @ X @ A[n:, :n], B=B[:n] + A[:n, n:] @ X @ B[n:], C=C[:, :n] + C[:, n:] @ X @ A[n:, :n],
               D=D + C[:, n:] @ X @ B[n:])
    for k in ('Ac', 'Bc', 'x0'):
        out.pop(k, None)
    return out, h


def _ss(m):
    N, out = len(np.atleast_2d(m['sys']['A'])), []
    for n in range(N - 1, 0, -1):
        try:
            out.append((f"{n} state{'s' if n > 1 else ''}", dict(copy.deepcopy(m), sys=truncSS(m['sys'], n)[0])))
        except (ValueError, np.linalg.LinAlgError) as e:
            return [], f"The states cannot be removed: {e}."
    return out, "States with a small effect on the temperature are removed." if N > 1 else "The model has one state only."


#######################################################################################################################
# Temperature Patterns
#######################################################################################################################
def _modes(m, k):
    n, K = copy.deepcopy(m), m['K']
    n['K'], n['rPhi'], n['sPhi'] = k, m['rPhi'][:, :k], np.asarray(m['sPhi']).reshape(np.shape(m['sPhi'])[:-1] + (K,))[..., :k]
    if 'theta' in n:
        n['theta'] = m['theta'][:, :k]
    return n


def _po(m):
    out = []
    for k in range(m['K'] - 1, 0, -1):
        n = _modes(m, k)
        n['Gth'], n['Cth'] = m['Gth'][:k, :k], m['Cth'][:k, :k]
        n['alpha'] = m['alpha'][:k] if np.ndim(m['alpha']) else m['alpha']     # factor of the load of each pattern
        out.append((f"{k} pattern{'s' if k > 1 else ''}", n))
    return out, "The patterns with the smallest energy are removed." if out else ONE


def _ps(m):
    out, N = [], len(m['sys']['A'])
    for k in range(m['K'] - 1, 0, -1):
        n, s = _modes(m, k), m['sys']
        n['uPhi'] = np.asarray(m.get('uPhi', m['sPhi'])).reshape(-1, np.shape(s['B'])[1])       # the load keeps all patterns
        c = dict(s, C=s['C'][:k], D=np.atleast_2d(s['D'])[:k])
        ns = max(int(np.ceil(N * k / m['K'])), 1)
        try:
            n['sys'] = truncSS(c, ns)[0] if ns < N else c
        except (ValueError, np.linalg.LinAlgError):
            n['sys'] = {q: v for q, v in c.items() if q not in ('Ac', 'Bc', 'x0')}
        out.append((f"{k} pattern{'s' if k > 1 else ''}", n))
    return out, "The patterns with the smallest energy and the states with a small effect are removed." if out else ONE


#######################################################################################################################
# Neural Networks
#######################################################################################################################
def archOf(net):
    """Architecture (list of layers) of a dlNet; the built-in networks have the same layers as ARCHS."""
    if net.arch:
        return copy.deepcopy(net.arch)
    a = copy.deepcopy(ARCHS[BUILTIN[net.sel]])
    if net.seq == 0:
        a['pool'] = 'auto'
    return a


def _asArch(net):
    """Built-in network as network with an architecture (same weights, same output)."""
    if net.arch:
        return net
    names = {1: {'conv.0': 'body.0.core', 'conv.1': 'body.0.norm', 'conv.3': 'body.1.core'},
             2: {'lstm': 'body.0.core', 'head.1': 'head.0', 'head.3': 'head.2'},
             3: {'conv.0': 'body.0.core', 'lstm': 'body.1.core'}}[net.sel if net.sel in (1, 2) else 3]
    sd = {}
    for k, v in net.state_dict().items():
        a = next((o for o in names if k.startswith(o + '.')), None)
        sd[names[a] + k[len(a):] if a else k] = v
    F, M = len(net.mu), net.head[-1].out_features
    new = dlNet(net.sel, F, M, net.seq, net.mu.clone(), net.sd.clone(), arch=archOf(net))
    new.load_state_dict(sd)
    return new.eval()


def _slice(sd, pre, typ, kin, kout, u):
    """Weights of one layer for the kept inputs kin and outputs kout (u: units before)."""
    out = {}
    g = {'lstm': 4, 'gru': 3}.get(typ, 1)
    rows = torch.cat([kout + i * u for i in range(g)])
    for k, v in sd.items():
        if not k.startswith(pre):
            continue
        n = k[len(pre):]
        if typ in ('lstm', 'gru') and n.startswith('core.'):
            out[k] = v[rows][:, kin] if 'weight_ih' in n else v[rows][:, kout] if 'weight_hh' in n else v[rows]
        elif n.endswith('num_batches_tracked'):
            out[k] = v
        elif n in ('core.weight', 'weight') and v.dim() >= 2:
            out[k] = v[kout][:, kin]
        else:
            out[k] = v[kout]                                                  # bias and normalisation
    return out


def pruneNet(net, share):
    """
    Smaller copy of a dlNet: every layer keeps the part 'share' of its channels, those with the largest product of
    incoming and outgoing weights. Self-attention layers and the layers that feed them directly stay as they are.
    """
    net = _asArch(net)
    sd, arch = net.state_dict(), archOf(net)
    B, H = arch.get('body') or [], list(arch.get('head') or [])
    lin = [(f'head.{2 * i}.', 'dense') for i in range(len(H) + 1)]
    L = [(f'body.{i}.', l['type']) for i, l in enumerate(B)] + lin
    U = [int(l['units']) for l in B] + [int(h) for h in H] + [net.head[-1].out_features]
    bi = [bool(l.get('bidir')) and l['type'] in ('lstm', 'gru') for l in B] + [False] * len(lin)
    new, keepIn = {k: sd[k] for k in ('mu', 'sd')}, torch.arange(len(net.mu))
    for i, ((pre, typ), u) in enumerate(zip(L, U)):
        fixed = i == len(L) - 1 or typ == 'transformer' or bi[i] or \
            (i + 1 < len(L) and L[i + 1][1] == 'transformer' and L[i + 1][0] + 'proj.weight' not in sd)
        if fixed:
            keep = torch.arange(u)
        else:
            k = max(int(round(share * u)), 2)
            w = [v for n, v in sd.items() if n.startswith(pre) and ('weight' in n) and v.dim() >= 2 and 'weight_hh' not in n][0]
            g = {'lstm': 4, 'gru': 3}.get(typ, 1)
            s = w.reshape(g, u, -1).pow(2).sum(dim=(0, 2)).sqrt()
            if pre + 'norm.weight' in sd and typ == 'conv':
                s = s * sd[pre + 'norm.weight'].abs()
            nx = L[i + 1][0]
            wo = [v for n, v in sd.items() if n.startswith(nx) and v.dim() >= 2 and ('weight_ih' in n or n.endswith(
                ('core.weight', 'proj.weight')) or n == nx + 'weight')]
            if wo and wo[0].shape[1] == u:
                s = s * wo[0].transpose(0, 1).reshape(u, -1).pow(2).sum(dim=1).sqrt()
            keep = torch.sort(torch.topk(s, min(k, u)).indices).values
        if typ == 'transformer':
            for n, v in sd.items():
                if n.startswith(pre):
                    new[n] = v[:, keepIn] if n == pre + 'proj.weight' else v
        elif bi[i]:
            for n, v in sd.items():
                if n.startswith(pre):
                    new[n] = v[:, keepIn] if 'weight_ih' in n else v
        else:
            new.update(_slice(sd, pre, typ, keepIn, keep, u))
        if i < len(B):
            B[i]['units'] = len(keep)
        elif i < len(L) - 1:
            H[i - len(B)] = len(keep)
        keepIn = torch.arange(2 * u) if bi[i] else keep
    arch['body'], arch['head'] = B, H
    out = dlNet(net.sel, len(net.mu), U[-1], net.seq, net.mu.clone(), net.sd.clone(), arch=arch)
    out.load_state_dict({k: v.clone() for k, v in new.items()})
    return out.eval()


def _freshNet(net, share):
    """New network with random weights and the part 'share' of the units."""
    p = pruneNet(net, share)
    torch.manual_seed(42)
    return dlNet(p.sel, len(p.mu), p.head[-1].out_features, p.seq, p.mu.clone(), p.sd.clone(), arch=archOf(p))


def quantize(mdl):
    """Copy of a DL or PI model whose weights are rounded to 8 bits, one scale for each channel."""
    m = copy.deepcopy(mdl)
    with torch.no_grad():
        for p in m['sys'].parameters():
            if p.dim() >= 2:
                s = p.abs().reshape(len(p), -1).amax(dim=1).clamp(min=1e-12) / 127
                s = s.reshape((-1,) + (1,) * (p.dim() - 1))
                p.copy_(torch.round(p / s).clamp(-127, 127) * s)
    m['bits'] = 8
    return m


def pack(mdl):
    """Form of an 8-bit model for the file: whole numbers and scales instead of the weights."""
    if mdl.get('bits') != 8:
        return mdl
    m, q = copy.deepcopy(mdl), {}
    for n, p in m['sys'].named_parameters():
        if p.dim() >= 2:
            s = p.detach().abs().reshape(len(p), -1).amax(dim=1).clamp(min=1e-12) / 127
            q[n] = (torch.round(p.detach() / s.reshape((-1,) + (1,) * (p.dim() - 1))).to(torch.int8), s)
            p.data = torch.zeros(0)
    m['q8'] = q
    return m


def unpack(mdl):
    """Model from the file ready for the prediction (see pack)."""
    q = mdl.pop('q8', None) if isinstance(mdl, dict) else None
    if q:
        par = dict(mdl['sys'].named_parameters())
        for n, (w, s) in q.items():
            par[n].data = w.float() * s.reshape((-1,) + (1,) * (w.dim() - 1))
        for m in mdl['sys'].modules():
            if isinstance(m, torch.nn.RNNBase):
                m.flatten_parameters()
    return mdl


def _kB(tag, mdl, size):
    """Size of the numbers of a model in kB (32 bits each, weights of an 8-bit network 8 bits)."""
    if mdl.get('bits') == 8:
        P = list(mdl['sys'].parameters())
        return sum(p.numel() + 4 * len(p) if p.dim() >= 2 else 4 * p.numel() for p in P) / 1024
    return 4 * size / 1024


#######################################################################################################################
# Main Function
#######################################################################################################################
def compress(mdls, data, setup, para, path):
    ###################################################################################################################
    # MSG IN
    ###################################################################################################################
    print("------------------------------------------")
    print("START: Making the models smaller")
    print("------------------------------------------")

    ###################################################################################################################
    # Initialisation
    ###################################################################################################################
    limit, lg = float(setup.get('smallErr', 1.0)), setup['legacy']
    norm = para['Par']['gen']['normX'] != 1 or para['Par']['gen']['normY'] != 1
    rest = {}

    def inK(d):
        return np.asarray(normData(dict(d), para, 3, lg)[0]['y'] if norm else d['y'], float)

    def err(sol, mdl, s):
        d = data[s]
        with contextlib.redirect_stdout(io.StringIO()):                         # one line for each candidate is enough
            t0 = time.perf_counter()
            y = sol(mdl, d, para)
            dt = time.perf_counter() - t0
            yt = np.asarray(d['y'])[:, y['chOut']] if 'chOut' in y else d['y']
            e = inK({**d, 'y': y['y']}) - inK({**d, 'y': yt})
        return float(np.sqrt(np.mean(e ** 2))), dt

    ###################################################################################################################
    # Calculation
    ###################################################################################################################
    for m in mdlReg(setup):
        tag = m['tag']
        if tag not in mdls:
            continue
        base = mdls[tag]
        rows, models = [], []

        def add(name, how, mdl, sol=m['sol'], size=m['size']):
            mdl['size'] = size(mdl)
            try:
                (ev, _), (et, dt) = err(sol, mdl, 'vl'), err(sol, mdl, 'te')
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as e:
                print("WARN: %s: %s" % (name, e))
                return
            if not np.isfinite(ev):
                return
            rows.append({'name': name, 'how': how, 'par': int(mdl['size']), 'kB': _kB(tag, mdl, mdl['size']), 'errVal': ev,
                         'errTest': et, 'time': dt})
            models.append(mdl)
            print("INFO: %-28s %9d values %9.2f kB, RMSE validation %.4g K, test %.4g K" % (name, mdl['size'], rows[-1]['kB'],
                                                                                          ev, et))
        add("Present model", 'as trained', copy.deepcopy(base))

        # ==============================================================================
        # Physical Models
        # ==============================================================================
        if tag in ('rc', 'ss', 'sf', 'po', 'ps'):
            cand, note = {'rc': _rc, 'ss': _ss, 'sf': _sf, 'po': _po, 'ps': _ps}[tag](base)
            for name, mdl in cand:
                add(name, 'fewer terms', mdl)

        # ==============================================================================
        # Neural Networks
        # ==============================================================================
        elif tag in ('dl', 'pi') and (tag == 'dl' or hasattr(base['sys'], 'outputs')):
            note = "Weak channels are removed, small networks learn from the large one, and the weights use 8 bits."
            add("Present model, 8 bits", '8 bits', quantize(base))
            body = base['sys'] if tag == 'dl' else base['sys'].body
            dl = para['Mdl']['dl']
            ep = max(int(setup.get('smallEp', 5)), 1)
            nTr = sum(max(len(x) - int(base['W']), 1) for x in data['tr']['X2']) // max(int(dl['stride']), 1)
            it = max(nTr // max(int(dl['batch']), 1), 1)

            def fit(net, tr, lr, n):
                p = copy.deepcopy(para)
                p['Mdl']['dl'].update(epoch=n, initLr=lr, valFreq=max(min(int(dl['valFreq']), it // 2), 1))
                s = dict(setup, _net=net, **{'archDL' if tag == 'dl' else 'archPI': archOf(net)})
                r = next(q for q in mdlReg(s) if q['tag'] == tag)
                return r['fit'](tr, data['vl'], p)
            data['tr']['_te'] = data.get('te')
            last, before = body, 1.0                                           # step by step: 100 % -> 75 % -> 50 % ...
            for sh in SHARES:
                new = fit(pruneNet(last, sh / before), data['tr'], 0.5 * dl['initLr'], ep)
                last, before = new['sys'] if tag == 'dl' else new['sys'].body, sh
                add("%g %% of the channels" % (100 * sh), 'fewer channels', new)
                add("%g %% of the channels, 8 bits" % (100 * sh), 'fewer channels, 8 bits', quantize(new))
            big = m['sol'](copy.deepcopy(base), data['tr'], para)['y']         # mean of both targets = sum of both losses
            cut = np.cumsum([len(y) for y in data['tr']['y2']])[:-1]
            soft = dict(data['tr'], y2=[(np.asarray(y) + b) / 2 for y, b in zip(data['tr']['y2'], np.split(big, cut))])
            for sh in LEARN:
                new = fit(_freshNet(body, sh), soft, dl['initLr'], 3 * ep)
                add("New network, %g %% of the size" % (100 * sh), 'learns from the large one', new)
                add("New network, %g %%, 8 bits" % (100 * sh), 'learns from the large one, 8 bits', quantize(new))
            data['tr'].pop('_te', None)
        else:
            cand, note = [], "There is no smaller form of this model. Choose fewer inputs or another model."

        # ==============================================================================
        # Choice
        # ==============================================================================
        ok = [i for i, r in enumerate(rows) if i > 0 and r['errVal'] <= limit and r['kB'] < rows[0]['kB']]
        pick = min(ok, key=lambda i: (rows[i]['kB'], rows[i]['errVal'])) if ok else None
        rest[tag] = {'rows': rows, 'limit': limit, 'pick': pick, 'note': note, 'own': not np.array_equal(data['vl']['y'], data['tr']['y'])}
        if pick is None:
            print("INFO: No smaller model has an error below %.4g K" % limit)
            continue
        name = pjoin(path['mdl'], 'mdl_' + tag + '_' + setup['name'] + '_small')
        models[pick]['timeTrain'] = models[pick].get('timeTrain', 0.0)
        if tag in ('dl', 'pi'):
            torch.save(pack(models[pick]), name + '.pt')
        else:
            with open(name + '.pkl', 'wb') as f:
                pickle.dump(models[pick], f)
        print("INFO: Smallest model within %.4g K: %s, %.2f kB instead of %.2f kB, stored as %s" %
              (limit, rows[pick]['name'], rows[pick]['kB'], rows[0]['kB'], 'mdl_' + tag + '_' + setup['name'] + '_small'))

    ###################################################################################################################
    # MSG Out
    ###################################################################################################################
    print("DONE: Making the models smaller")

    ###################################################################################################################
    # Return
    ###################################################################################################################
    return rest


#######################################################################################################################
# References
#######################################################################################################################
# [1] B. Moore, "Principal component analysis in linear systems: Controllability, observability, and model reduction,"
#     IEEE Trans. Autom. Control, vol. 26, no. 1, pp. 17-32, 1981, doi: 10.1109/TAC.1981.1102568.
# [2] H. Li et al., "Pruning filters for efficient ConvNets," ICLR 2017, arXiv:1608.08710.
# [3] G. Hinton, O. Vinyals, and J. Dean, "Distilling the knowledge in a neural network," 2015, arXiv:1503.02531.
