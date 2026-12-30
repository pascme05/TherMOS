#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         partModel.py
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
Thermal model and training data of a part of the library (partLib): switch, module or transformer.
    1) partNet(part, ...):   thermal network of the part as Foster matrix: the rise of output j caused by the losses of
                             input i is a sum of RC pairs R[j][i], tau[j][i]
    2) quickModel(net):      ready model for the RC mode; for a transformer also for the SF mode (exact two-node network)
    3) genLoad(kind, ...):   losses over time: steps, pulses, random levels or a drive cycle
    4) genData(net, load):   time, losses, temperatures and reference temperatures of one profile
    5) writeData(...):       training, validation and test file, config workbook and setup script like setup/start.py
The networks are linear: the resistances do not depend on the temperature.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.numeric.simFoster import simFoster
from src.py.tools import partLib as pl
from src.py.tools import toolData as td
from src.py.tools import thermStack as ts

# ==============================================================================
# External
# ==============================================================================
import os
import pickle
import re
import shutil
import numpy as np
import openpyxl
import scipy.io as sio

#######################################################################################################################
# Settings
#######################################################################################################################
LOADS = {'steps': "Steps", 'pulses': "Pulses", 'random': "Random levels", 'cycle': "Drive cycle"}
KINDS = ('switch', 'module', 'transformer')                            # parts with a thermal network
SETS = ('train', 'val', 'test')


#######################################################################################################################
# Thermal Network
#######################################################################################################################
def _nodal(G, C, inp):
    """Foster matrix of a node network C dT/dt = -G T + P (exact, by its natural modes)."""
    s = 1 / np.sqrt(C)
    lam, U = np.linalg.eigh(s[:, None] * G * s[None, :])
    n = len(inp)
    R = [[U[j] * U[i] * s[j] * s[i] / lam for i in range(n)] for j in range(n)]
    return R, [[1 / lam for _ in range(n)] for _ in range(n)]


def hasNet(part):
    """True if a thermal network can be built; the generic switches have only a resistance."""
    return part['kind'] in KINDS and (part['kind'] != 'switch' or 'Z_T' in part['values'])


def partNet(part, cool=None, R_ca=None, N=5):
    """
    Thermal network of a part.
    Inputs:     1) part:    part of the library
                2) cool:    transformer: kind of cooling (key of R_hs)
                3) R_ca:    switch: resistance from the case to the coolant (K/W), None: value of the part
                4) N:       module: number of RC pairs
    Outputs:    1) net:     R, tau [output][input] (arrays), inp, out (names), share (part of the losses for each input),
                            Tmax (°C), nodal (G, C of a node network or None), text (how the network was made)
    """
    if not hasNet(part):
        raise ValueError(f"'{part['name']}' has no thermal network.")
    v = pl.flat(part)
    net = {'name': part['name'], 'kind': part['kind'], 'Tmax': float(v.get('T_max', 150.0)), 'nodal': None}

    # ==============================================================================
    # Switch
    # ==============================================================================
    if part['kind'] == 'switch':
        z = [v['Z_T']] + ([v['Z_D']] if 'Z_D' in v else [])
        Rz, tz = [np.array(x['R'], float) for x in z], [np.array(x['tau'], float) for x in z]
        if v['Z_to'] == 'case':
            Rs = float(v['R_ca'] if R_ca is None else R_ca)
            tc = Rs * float(v.get('C_ca', 0.1))
            Rs, tc = (np.array([Rs]), np.array([tc])) if Rs > 0 else (np.zeros(0), np.zeros(0))
            txt = "Foster networks of the data sheet from the junction to the case, plus one RC pair from the case to the " \
                  "coolant."
        else:
            Rs, tc = np.zeros(0), np.zeros(0)
            txt = "Foster network of the data sheet from the junction to the ambient."
        n = len(z)
        R = [[np.r_[Rz[j], Rs] if i == j else Rs for i in range(n)] for j in range(n)]
        tau = [[np.r_[tz[j], tc] if i == j else tc for i in range(n)] for j in range(n)]
        first = 'diode' if v['type'] == 'Diode' else 'transistor'
        net.update(inp=['P_' + first, 'P_diode'][:n], out=['T_' + first, 'T_diode'][:n], share=[0.7, 0.3] if n == 2 else [1.0])

    # ==============================================================================
    # Module
    # ==============================================================================
    elif part['kind'] == 'module':
        main, sec = td.preset_spec(part['name']) if part['name'] in td.PACKAGES else _spec(v)
        x = v.get('extra', {})
        ex = []
        if x.get('R_jtop') and x.get('A_top') and x.get('h_top'):
            ex.append({'name': 'top', 'R': x['R_jtop'] + 1e6 / (x['h_top'] * x['A_top'])})
        if x.get('R_jpins'):
            ex.append({'name': 'pins', 'R': x['R_jpins'] + (x.get('R_pins_amb') or 0.0)})
        r = ts.stackModel(main, td.MATERIALS, sec, ex, N_fit=N)
        R, tau = [[np.array(r['fit']['R'], float)]], [[np.array(r['fit']['tau'], float)]]
        txt = f"Heat path through all layers, reduced to {len(R[0][0])} RC pairs."
        net.update(inp=['P_chip'], out=['T_chip'], share=[1.0])

    # ==============================================================================
    # Transformer (winding, core)
    # ==============================================================================
    else:
        cool = cool or next(iter(v['R_hs']))
        a_cs, a_ws, a_wc = [float(x) for x in v['split']]
        sh = [float(v['share']), 1 - float(v['share'])]

        def cond(x):
            gc, gw, g = 1 / (x * a_cs), 1 / (x * a_ws), 1 / (x * a_wc)
            return np.array([[gw + g, -g], [-g, gc + g]])
        x = float(v['R_hs'][cool]) / np.max(np.linalg.solve(cond(1.0), sh))                  # hotter node = R_hs
        G = cond(x)
        C = np.array([v['m_cu'] * v['cp_cu'], v['m_core'] * v['cp_core']], float)
        R, tau = _nodal(G, C, [0, 1])
        txt = f"Two nodes, winding and core, scaled to {v['R_hs'][cool]:g} K/W for the hotter node ({cool.lower()})."
        net.update(inp=['P_winding', 'P_core'], out=['T_winding', 'T_core'], share=sh, nodal=(G, C))

    net.update(R=R, tau=tau, text=txt)
    net['Rtot'] = np.array([[float(np.sum(r)) for r in row] for row in R])
    net['tauMax'] = float(max(np.max(t[np.abs(r) > 0.02 * np.sum(np.abs(r))]) for rr, tt in zip(R, tau)
                              for r, t in zip(rr, tt) if len(r)))
    return net


def _spec(v):
    main = {'inner': {'mode': 'layers', 'chip': dict(v['chip']), 'layers': v['inner']}, 'outer': v['outer'], 'h': v['h']}
    if 'second' not in v:
        return main, None
    s = v['second']
    return main, {'inner': {'mode': 'layers', 'chip': dict(v['chip'], t=1e-3), 'layers': s['inner']}, 'outer': s['outer'],
                  'h': s['h']}


def nomLoss(net, Tref=25.0, use=0.6):
    """Losses for each input (W) for which the hottest output uses the part 'use' of its permitted rise."""
    sh = np.array(net['share'], float)
    return use * max(net['Tmax'] - Tref, 1.0) / float(np.max(net['Rtot'] @ sh)) * sh


#######################################################################################################################
# Ready Models
#######################################################################################################################
def quickModel(net, Ts):
    """Ready models {tag: model} in the format of rcFit and sfFit."""
    M, N = len(net['out']), len(net['inp'])
    K = max(len(r) for row in net['R'] for r in row)
    Rm, tm, ch = np.zeros((M, N, K)), np.ones((M, N, K)), []
    for j in range(M):
        for i in range(N):
            k = len(net['R'][j][i])
            if k:
                Rm[j, i, 0:k], tm[j, i, 0:k] = net['R'][j][i], net['tau'][j][i]
        ch.append((j, list(range(N)), K))
    R1, t1 = Rm[0, 0], tm[0, 0]
    out = {'rc': {'Rth': R1, 'tau': t1, 'Cth': t1 / np.where(R1 != 0, R1, np.inf), 'K': K, 'Ts': Ts, 'Rm': Rm, 'taum': tm,
                  'mimo': 1 if M == 1 else 2, 'neg': int(np.any(Rm < 0)), 'ch': ch, 'dep': [None] * M, 'rmse': [0.0] * M,
                  'resnorm': 0.0, 'timeTrain': 0.0, 'size': 2 * M * N * K}}
    if net['nodal'] is not None:
        G, C = net['nodal']
        Rs = 1 / np.sum(G, axis=1)
        out['sf'] = {'type': 'net', 'p': np.log(np.r_[Rs, C, -G[0, 1]]), 'Nr': 1, 'Rth': Rs[:, None], 'Cth': np.diag(C),
                     'Gth': G, 'cpl': 0, 'dep': None, 'timeTrain': 0.0, 'size': 5}
    return out


#######################################################################################################################
# Loads and Data
#######################################################################################################################
def _nice(x):
    e = 10.0 ** np.floor(np.log10(x))
    return float(f"{e * min((1, 2, 5, 10), key=lambda m: abs(np.log(x / e / m))):.6g}")


def timeStep(net):
    """Time step (s): 40 samples in the longest time constant, rounded to 1, 2 or 5."""
    return _nice(net['tauMax'] / 40)


def _levels(rng, t, tMin, tMax):
    """Random levels 0..1 that hold for random times between tMin and tMax."""
    p, a = np.zeros(len(t)), 0.0
    while a < t[-1]:
        b = a + np.exp(rng.uniform(np.log(tMin), np.log(tMax)))
        p[(t >= a) & (t < b)] = rng.uniform(0, 1)
        a = b
    return p


def _cycle(rng, t, T):
    """Speed 0..1 of a drive cycle: accelerate, cruise, brake, stand; returns traction and braking power 0..1."""
    v, a, k = np.zeros(len(t)), 0.0, 0
    while a < t[-1]:
        top = rng.uniform(0.35, 1.0)
        d = np.array([rng.uniform(0.15, 0.4) * top, rng.uniform(0.3, 1.2), rng.uniform(0.1, 0.3) * top,
                      rng.uniform(0.05, 0.3)]) * T
        e = a + np.r_[0, np.cumsum(d)]
        m = (t >= a) & (t < e[-1])
        v[m] = np.interp(t[m], e, [0, top, top, 0, 0])
        a, k = e[-1], k + 1
    acc = np.gradient(v, t) * T
    p = v * acc / 4 + 0.35 * v ** 2                                          # inertia and drag
    return np.clip(p, 0, None), np.clip(-p, 0, None), v


def genLoad(kind, net, P, t, seed=1):
    """
    Losses over time (len(t) x inputs, W); P: largest losses for each input. Every profile starts with one time step
    without losses, so that the start temperature is the reference temperature.
        steps:   first each input alone, then all together, each until the temperature is constant; then random levels
        pulses:  on/off with a new period and duty cycle for each block
        random:  levels that hold for a random time, separately for each input
        cycle:   accelerate, cruise, brake and stand; the transistor has more losses in traction, the diode in braking
    """
    rng, N, tm = np.random.default_rng(seed), len(P), net['tauMax']
    t = np.asarray(t, float)
    x, Ts = np.zeros((len(t), N)), t[1] - t[0]
    if kind == 'steps':
        on = [np.eye(N)[i] for i in range(N)] + ([np.ones(N)] if N > 1 else [])
        T = min(6 * tm, t[-1] / (2 * len(on) + 2))
        k = np.minimum((t / T).astype(int), int(t[-1] / T))
        lev = np.array([on[j // 2] * rng.uniform(0.8, 1) if j % 2 == 0 and j // 2 < len(on) else
                        np.zeros(N) if j // 2 < len(on) else rng.uniform(0, 1, N) for j in range(k.max() + 1)])
        x = lev[k]
    elif kind == 'pulses':
        for i in range(N):
            a = 0.0
            while a < t[-1]:
                per = np.exp(rng.uniform(np.log(max(tm / 20, 6 * Ts)), np.log(4 * tm)))
                d, n = rng.uniform(0.2, 0.8), rng.integers(2, 7)
                m = (t >= a) & (t < a + n * per)
                x[m, i] = rng.uniform(0.4, 1) * (((t[m] - a) % per) < d * per)
                a += n * per
    elif kind == 'random':
        for i in range(N):
            x[:, i] = _levels(rng, t, max(tm / 20, 3 * Ts), 4 * tm)
    elif kind == 'cycle':
        up, dn, v = _cycle(rng, t, 6 * tm)
        s = [up + 0.35 * dn, 0.35 * up + dn] if net['kind'] == 'switch' else [up + dn, 0.3 * (v > 0) + 0.7 * v]
        if N > 2:                                                       # every further part follows its own mixture of both
            s += [w * s[0] + (1 - w) * s[1] for w in rng.uniform(0.1, 0.9, N - 2)]
        x = np.stack(s[:N], axis=1)
        x = x / np.maximum(x.max(axis=0), 1e-12)
    else:
        raise ValueError(f"The load '{kind}' is not known.")
    x[0] = 0.0
    return x * np.asarray(P, float)


def sim(net, X, t):
    """Temperature rises (K) of all outputs, exact for losses that are constant within one time step."""
    return np.stack([np.sum([simFoster(net['R'][j][i], net['tau'][j][i], X[:, i], t)[0] for i in range(X.shape[1])
                             if len(net['R'][j][i])], axis=0) for j in range(len(net['out']))], axis=1)


def genData(net, X, t, Tref=25.0, noise=0.0, seed=1):
    """One profile as table {column: values}: time, id, losses, temperatures, reference temperature."""
    T0 = np.broadcast_to(np.asarray(Tref, dtype=float), len(net['out']))    # one value or one for every output
    T = sim(net, X, t) + T0
    if noise > 0:
        T = T + np.random.default_rng(1000 + seed).normal(0, noise, T.shape)
    d = {'time': t, 'time_id': t, 'id': np.ones(len(t))}
    d.update({n: X[:, i] for i, n in enumerate(net['inp'])})
    d.update({n: T[:, j] for j, n in enumerate(net['out'])})
    d.update({n: np.full(len(t), v) for n, v in zip(refs(net, T0), T0)})
    return d


def refs(net, Tref):
    """Names of the reference temperatures: one for all outputs, or one for every output if they differ."""
    one = np.ptp(Tref) < 1e-6
    return ['T_ref' if one else 'T_ref_' + n[2:] for n in net['out']]


#######################################################################################################################
# Files
#######################################################################################################################
def _setup(name, run, root):
    """Text of setup/start.py with the settings of this run; every line and its explanation stay in place."""
    with open(os.path.join(root, 'setup', 'start.py'), 'r', encoding='utf-8') as f:
        txt = f.read().replace('\r\n', '\n')
    txt = re.sub(r'(# File: +)start\.py', lambda m: f"{m.group(1)}{name}.py", txt)
    txt = txt.replace('(Python version of start.m)', '(data made from the part library)')
    for k, v in run.items():
        pat = re.compile(r"^(setup\['" + k + r"'\] = )(.*?)( +)# ", re.M)
        if not pat.search(txt):
            raise KeyError(f"start.py has no setting '{k}'")

        def line(m, v=repr(v)):
            left = m.group(1) + v
            return left + ' ' * max(len(m.group(0)) - 2 - len(left), 1) + '# '
        txt = pat.sub(line, txt, count=1)
    return txt


def runSetup(name, net, **kw):
    """Settings of the run (names as in start.py)."""
    f = 'parts/' + name + '/' + name + '_'
    run = {'name': name, 'config': '/parts/' + name, 'plotOut': 1, 'train': 1, 'test': 1, 'format': 'mat', 'datDim': 1,
           'datSep': 1, 'trFile': [f + 'train'], 'teFile': f + 'test', 'vlFile': [f + 'val'], 'inp': list(net['inp']),
           'out': list(net['out']), 'ref': ['T_ref'] * len(net['out']), 'dep': '', 'selRC': 0, 'selSS': 1, 'selSF': 0,
           'selPO': 0, 'selPS': 0, 'selML': 0, 'selDL': 0, 'selPI': 0, 'legacy': 0}
    run.update(kw)
    return run


def trainPara(net, Ts):
    """
    Settings that fit the data of this part {(sheet, category, variable): value}: number of RC pairs and states from the
    network, windows of the neural networks about four times the longest time constant.
    """
    n, K = len(net['out']), max(len(r) for row in net['R'] for r in row)
    W = int(np.clip(round(4 * net['tauMax'] / Ts), 40, 400))
    R = float(net['Rtot'][0, 0])
    return {('Exp', 'gen', 'Ts'): Ts, ('Exp', 'gen', 'init'): 2, ('Mdl', 'rc', 'K'): int(np.clip(K, 2, 3)),
            ('Mdl', 'rc', 'mimo'): 2 if n > 1 else 1, ('Mdl', 'rc', 'neg'): int(net['nodal'] is not None),
            ('Mdl', 'ss', 'K'): 2 * n if n > 1 else 3, ('Mdl', 'dl', 'W'): W, ('Mdl', 'dl', 'seq'): W,
            ('Mdl', 'dl', 'stride'): 4, ('Mdl', 'dl', 'batch'): 32, ('Mdl', 'dl', 'epoch'): 80, ('Mdl', 'dl', 'shu'): 3,
            ('Mdl', 'dl', 'initLr'): 3e-3, ('Mdl', 'dl', 'lrDropPr'): 25, ('Mdl', 'dl', 'lrDropFa'): 0.4,
            ('Mdl', 'dl', 'valFreq'): 40, ('Mdl', 'dl', 'valPat'): 15, ('Mdl', 'pinn', 'Rth'): R,
            ('Mdl', 'pinn', 'Cth'): net['tauMax'] / R, ('Mdl', 'pinn', 'PvSrc'): 0, ('Mdl', 'pinn', 'PvEq'): 'x1',
            ('Mdl', 'pinn', 'beta'): 0.01, ('Mdl', 'pinn', 'warm'): 0}


def writeData(name, net, sets, run, para, root=pl.ROOT):
    """
    Writes the files of one data set.
    Inputs:     1) name:    name of the data set (letters, digits, _)
                2) sets:    {'train' | 'val' | 'test': table of genData}
                3) run:     settings of the run (runSetup)
                4) para:    changed config values {(sheet, category, variable): value}
    Outputs:    1) files:   data files, config workbook, setup script (relative to the toolkit folder)
    """
    d = os.path.join(root, 'data', 'parts', name)
    cf, sf = os.path.join(root, 'config', 'parts', name + '.xlsx'), os.path.join(root, 'setup', 'parts', name + '.py')
    for p in (d, os.path.dirname(cf), os.path.dirname(sf)):
        os.makedirs(p, exist_ok=True)
    out = []
    for s, tab in sets.items():
        out.append(os.path.join(d, f"{name}_{s}.mat"))
        sio.savemat(out[-1], {'data': tab}, do_compression=True)
    shutil.copyfile(os.path.join(root, 'config', 'default', 'default.xlsx'), cf)
    wb, left = openpyxl.load_workbook(cf), dict(para)
    for ws in wb.worksheets:
        head = {c.value: i for i, c in enumerate(ws[1])}
        if 'Variable' not in head:
            continue
        for row in ws.iter_rows(min_row=2):
            k = (ws.title, row[head['Category']].value, row[head['Variable']].value)
            if k in left:
                row[head['Value']].value = left.pop(k)
    if left:
        raise KeyError(f"The config workbook has no parameter {list(left)[0]}")
    wb.save(cf)
    with open(sf, 'w', encoding='utf-8', newline='\n') as f:
        f.write(_setup(name, run, root))
    return [os.path.relpath(x, root).replace(os.sep, '/') for x in out + [cf, sf]]


def writeModels(name, mdls, root=pl.ROOT):
    """Writes ready models so that a run with train = 0 loads them."""
    for tag, m in mdls.items():
        with open(os.path.join(root, 'mdl', f"mdl_{tag}_{name}.pkl"), 'wb') as f:
            pickle.dump(m, f)


#######################################################################################################################
# References
#######################################################################################################################
