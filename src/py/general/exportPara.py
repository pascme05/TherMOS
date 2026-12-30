#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         exportPara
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
This function writes the parameters of the trained models as plain tables (CSV files), so that a model can be used
without TherMOS, e.g. in Excel, MATLAB, PLECS or in the software of a controller. The first table 'parameters' has the
same columns for every model:

    parameter   symbol, e.g. R, tau, A
    row, column position in a matrix, or the names of the signals
    value       number in physical units
    unit        unit of the value
    meaning     what the number is; the rows without a value explain how the model is calculated

Field models (PO, PS, KR) have a second table 'nodes' with one row per node (position, patterns, weights of the load).
ML models have a second table 'model' (trees or support vectors). Networks above NMAX numbers are not exported.
Inputs:     1) mdls:    dictionary of the trained models {tag: mdl}
            2) data:    training, validation and testing data
            3) setup:   includes all setup variables
            4) para:    all simulation parameters
Outputs:    1) out:     {tag: {'tables': {name: DataFrame}, 'note': reason if there is no table}}
Functions:  exportPara(mdls, data, setup, para):    see above
            writePara(out, setup, path):            CSV files results/<name>/para_<tag>_<table>.csv

V1.0: 30.12.2026, Pascal Schirmer
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.general.calcDep import LAWS, depNorm, depNum
from src.py.model.PO.calcPodQuad import calcPodQuad
from src.py.model.SF.sfNet import sfNet

# ==============================================================================
# External
# ==============================================================================
from os.path import join as pjoin
import os
import numpy as np
import pandas as pd

#######################################################################################################################
# Settings
#######################################################################################################################
COLS = ['parameter', 'row', 'column', 'value', 'unit', 'meaning']
NMAX = 100000                                                           # largest number of values of a network


#######################################################################################################################
# Additional Functions
#######################################################################################################################
# ==============================================================================
# Table
# ==============================================================================
class _Rows(list):
    """Rows of the table 'parameters'."""

    def text(self, name, meaning):
        self.append([name, '', '', None, '', meaning])

    def num(self, name, value, unit, meaning, row='', col=''):
        self.append([name, row, col, float(value), unit, meaning])

    def mat(self, name, M, unit, meaning, rows=None, cols=None):
        """All values of a vector or matrix; the positions start at 1."""
        M = np.asarray(M, dtype=float)
        for i, r in enumerate(np.atleast_2d(M.T).T if M.ndim == 1 else M):
            for j, v in enumerate(np.atleast_1d(r)):
                self.num(name, v, unit, meaning, rows[i] if rows else i + 1,
                         '' if M.ndim == 1 else cols[j] if cols else j + 1)

    def table(self):
        return pd.DataFrame(list(self), columns=COLS)


def _names(lst, n, p):
    lst = [str(v) for v in lst or []]
    return lst if len(lst) == n else ['%s%d' % (p, i + 1) for i in range(0, n)]


# ==============================================================================
# General Rows
# ==============================================================================
def _general(rows, data, setup, para, field):
    """Rows that every model needs: time step, start temperature, scaling, losses that depend on the temperature."""
    init = int(para['Exp']['gen'].get('init', 1) or 1)
    rows.num('Ts', np.ravel(data['te']['Ts'])[0], 's', 'time step of the calculation')
    if field:
        return
    rows.text('T0', {2: 'start value: first measured temperature of the record, constant',
                     3: 'start value: measured reference temperature at the same time'}.get(
        init, 'start value: reference temperature at the same time'))
    if init == 3 or init == 1:
        rows.text('T0 channel', 'references: ' + ', '.join(str(r) for r in setup.get('ref') or []))
    for ax, d, key in (('X', 'input', 'normX'), ('y', 'output', 'normY')):
        sel = int(para['Par']['gen'].get(key, 1) or 1)
        s = para.get('Dat', {}).get('normVal', {}).get(ax)
        if sel not in (2, 3, 4) or not isinstance(s, dict) or 'min' not in s:
            continue
        shift = np.atleast_1d(s['min'] if sel == 2 else s['avg'])
        scale = np.atleast_1d(s['std'] if sel == 4 else s['max'] - s['min'])
        n = _names(setup.get('inp' if ax == 'X' else 'out'), len(shift), d + ' ')
        rows.text(ax + ' scaling', 'the model works with the scaled %s (%s - shift)/scale' % (d, d))
        rows.mat(ax + ' shift', shift, '', 'shift of the ' + d, n)
        rows.mat(ax + ' scale', scale, '', 'scale of the ' + d, n)
    if para['Par']['loss'].get('Rohm', 0) != 0:
        rows.text('losses', 'the losses were scaled with the temperature during the calculation (see calcTheta)')
        for k in ('Rslope', 'Rcon', 'Rohm', 'Tref'):
            rows.mat(k, np.atleast_1d(para['Par']['loss'].get(k, 0)), '', 'loss parameter Par.loss.' + k)


def _law(rows, dep):
    """Law of a dependent resistance."""
    f = {'linear': '1 + b·(x - x0)', 'power': '(x/x0)^b', 'quadratic': '1 + b1·(x - x0) + b2·(x - x0)²'}
    rows.text('f', 'a dependent resistance is R·' + '·'.join('f_%s' % v for v in dep['var']))
    for v, (n, law) in enumerate(zip(dep['var'], dep['law'])):
        rows.text('f_' + n, 'f = %s, x = %s, at least 0.001' % (f[LAWS[law]], n))
        rows.num('x0', dep['x0'][v], '', 'reference value of %s' % n, n)
        if 'xRange' in dep:
            rows.num('x min', dep['xRange'][v][0], '', 'smallest training value of %s' % n, n)
            rows.num('x max', dep['xRange'][v][1], '', 'largest training value of %s' % n, n)


def _coef(rows, dep, b, row, col):
    """Law coefficients of one resistance; the coefficients of all variables stand one after the other."""
    b, a = np.ravel(b), 0
    for n, law in zip(dep['var'], dep['law']):
        for i in range(0, depNum(law)):
            rows.num('b' if depNum(law) == 1 else 'b%d' % (i + 1), b[a], '', 'coefficient of f_%s' % n, row, col)
            a += 1


def _load(sPhi, D, legacy, protocol, th):
    """Weights L (N x K) of the load: q = Lᵀ·Q with the heat generation Q at the nodes."""
    quad = calcPodQuad(D, legacy, protocol, th) if th is not None else calcPodQuad(D, legacy, protocol)
    phiQ = quad['Rq'] @ np.asarray(sPhi).reshape(-1, np.shape(sPhi)[-1])
    w = quad['W'] * (quad['J'] * quad['alpha'] / quad['k'] if legacy == 1 else 1.0)
    return quad['Mg'].T @ (quad['Rq'].T @ (w[:, None] * phiQ))


def _nodes(D, cols):
    """Table of the nodes: position and the columns {name: (N x K)}."""
    geo = np.asarray(D['geo'], dtype=float)
    out = {'node': np.arange(1, len(geo) + 1)}
    out.update({n + ' (m)': geo[:, i] for i, n in enumerate('xyz'[0:geo.shape[1]])})
    for k, M in cols.items():
        out.update({'%s%d' % (k, j + 1): np.asarray(M)[:, j] for j in range(0, np.shape(M)[1])})
    return pd.DataFrame(out)


# ==============================================================================
# Models
# ==============================================================================
def _rc(m, R, data, setup, para):
    chs = m['ch'] if 'ch' in m else [(0, [0], len(np.atleast_1d(m['Rth'])))]
    nI = _names(setup.get('inp'), np.shape(data['te']['X'])[1], 'P')
    nO = _names(setup.get('out'), max(np.shape(data['te']['y'])[1], max(c[0] for c in chs) + 1), 'T')
    R.text('equation', 'T = T0 + sum of T_k over all pairs k and all inputs of the output')
    R.text('step', 'T_k(i) = a·T_k(i-1) + R·(1 - a)·P(i-1), a = exp(-dt/tau), T_k(0) = 0')
    R.text('Zth', 'Zth(t) = sum of R·(1 - exp(-t/tau)); C = tau/R is a Foster value without a place in the device')
    law = False
    for n, (j, ins, k) in enumerate(chs):
        dep = depNorm(m['dep'][n]) if 'dep' in m else None
        dep = dep if dep is not None and dep.get('fitted', 0) == 1 else None
        if dep is not None and not law:
            _law(R, dep)
            law = True
        for q, i in enumerate(ins):
            r = np.atleast_1d(m['Rm'][j, i, 0:k] if 'Rm' in m else m['Rth'])
            t = np.atleast_1d(m['taum'][j, i, 0:k] if 'taum' in m else m['tau'])
            for a in range(0, k):
                pos = ('%s <- %s' % (nO[j], nI[i]), 'pair %d' % (a + 1))
                R.num('R', r[a], 'K/W', 'thermal resistance of the pair', *pos)
                R.num('tau', t[a], 's', 'time constant of the pair', *pos)
                R.num('C', t[a] / r[a] if r[a] != 0 else np.nan, 'Ws/K', 'thermal capacitance tau/R', *pos)
                if dep is not None and a in dep['idx']:
                    _coef(R, dep, np.asarray(dep['b'], dtype=float).reshape(len(ins), len(dep['idx']), -1)[
                        q, list(dep['idx']).index(a)], *pos)
    return {}


def _ss(m, R, data, setup, para):
    s = m['sys']
    n, nI, nO = np.shape(s['A'])[0], np.shape(s['B'])[1], np.shape(s['C'])[0]
    inp, out = _names(setup.get('inp'), nI, 'P'), _names(setup.get('out'), nO, 'T')
    R.text('equation', 'x(k+1) = A·x(k) + B·u(k), y(k) = C·x(k) + D·u(k), T = T0 + y, u: inputs')
    R.text('x(0)', 'start with x = 0' if int(para['Mdl']['ss'].get('sol', 1) or 1) != 2 or
           int(para['Mdl']['ss'].get('init', 1) or 1) != 2 else 'start state fitted to the measured temperature')
    x = ['x%d' % (i + 1) for i in range(0, n)]
    R.mat('A', s['A'], '', 'state matrix', x, x)
    R.mat('B', s['B'], '', 'input matrix', x, inp)
    R.mat('C', s['C'], '', 'output matrix', out, x)
    R.mat('D', np.zeros((nO, nI)) if s.get('D') is None else s['D'], '', 'direct path', out, inp)
    return {}


def _sf(m, R, data, setup, para):
    M, Nr = np.shape(m['Rth'])[0], int(m['Nr'])
    src, st = _names(setup.get('inp'), M, 'P'), ['stage %d' % (k + 1) for k in range(0, Nr)]
    if m.get('type') != 'net':
        w = np.asarray(m['weights'])
        R.text('equation', 'C_ik·dT_ik/dt = w_ik·(P_i - sum_j G_ij·T_j), T_i = T0 + sum of T_ik over all stages k')
        R.mat('w', w, '', 'share of the stage in the temperature of the node', src, st)
        R.mat('C', np.diag(m['Cth']).reshape(M, Nr), 'Ws/K', 'capacitance of the stage', src, st)
        R.mat('G', m['Gth'], 'W/K', 'conductance matrix', src, src)
        R.mat('Rth', m['Rth'], 'K/W', 'steady rise of the row for 1 W in the column', src, src)
        return {}
    cpl = int(m.get('cpl', 0) or 0)
    [G, C, E] = sfNet(m['p'], M, Nr, cpl=cpl)
    node = ['%s %s' % (s, k) for s in src for k in st]
    pairs = [(i, j) for i in range(0, M) for j in range(i + 1, M)]
    if cpl == 1:
        node += ['shared ' + k for k in st]
    elif cpl == 2:
        node += ['between %s and %s %s' % (src[i], src[j], k) for k in st for (i, j) in pairs]
    R.text('equation', 'C·dT/dt = E·P - G·T with the nodes of the table; T_i = T0 + T(stage 1 of source i)')
    R.text('E', 'the loss of source i enters at its stage 1; the last stage is connected to the reference')
    dep = depNorm(m.get('dep'))
    if dep is not None:
        _law(R, dep)
    p = np.exp(np.asarray(m['p'], dtype=float))
    R.mat('R', p[0:M * Nr].reshape(M, Nr), 'K/W', 'resistance from the stage to the next one', src, st)
    R.mat('C', C, 'Ws/K', 'capacitance from the node to the reference', node)
    if dep is not None:
        for i in range(0, M):
            for q, k in enumerate(dep['idx']):
                _coef(R, dep, np.asarray(dep['b'])[i, q], src[i], st[k])
    n = M * Nr
    for a in range(0, len(G)):
        for b in range(max(a + 1, 0), len(G)):
            if G[a, b] != 0 and (b >= n or a // Nr != b // Nr):
                R.num('R coupling', -1 / G[a, b], 'K/W', 'resistance between two nodes', node[a], node[b])
    R.mat('G', G, 'W/K', 'conductance matrix' + (' at x0' if dep is not None else ''), node, node)
    return {}


def _po(m, R, data, setup, para):
    D, K = data['te']['Data'], m['K']
    a = ['a%d' % (i + 1) for i in range(0, K)]
    R.text('equation', 'C·da/dt = -G·a + q, q = alpha·(L^T·Q), T = T0 + phi·a, a(0) = 0')
    R.text('Q', 'heat generation at the nodes in W/m³; linear between two samples')
    R.text('T0', 'temperature of the nodes at the start of the record')
    R.mat('C', m['Cth'], 'Ws/K', 'capacitance matrix of the patterns', a, a)
    R.mat('G', m['Gth'], 'W/K', 'conductance matrix of the patterns', a, a)
    R.mat('alpha', np.broadcast_to(np.ravel(m['alpha']), (K,)), '', 'correction of the load', a)
    return {'nodes': _nodes(D, {'phi': m['rPhi'], 'L': _load(m['sPhi'], D, setup.get('legacy', 0), m['protocol'],
                                                             None)})}


def _ps(m, R, data, setup, para):
    D, s = data['te']['Data'], m['sys']
    x = ['x%d' % (i + 1) for i in range(0, np.shape(s['A'])[0])]
    q = ['q%d' % (i + 1) for i in range(0, np.shape(s['B'])[1])]
    a = ['a%d' % (i + 1) for i in range(0, np.shape(s['C'])[0])]
    R.text('equation', 'x(k+1) = A·x(k) + B·q(k), a(k) = C·x(k) + D·q(k), q = L^T·Q, T = T0 + phi·a, x(0) = 0')
    R.text('Q', 'heat generation at the nodes in W/m³')
    R.text('T0', 'temperature of the nodes at the start of the record')
    R.mat('A', s['A'], '', 'state matrix', x, x)
    R.mat('B', s['B'], '', 'input matrix', x, q)
    R.mat('C', s['C'], '', 'output matrix', a, x)
    R.mat('D', np.zeros((len(a), len(q))) if s.get('D') is None else s['D'], '', 'direct path', a, q)
    return {'nodes': _nodes(D, {'phi': m['rPhi'], 'L': _load(m.get('uPhi', m['sPhi']), D, setup.get('legacy', 0), 5,
                                                             m['th'])})}


def _kr(m, R, data, setup, para):
    x, p = ['x%d' % (i + 1) for i in range(0, m['r'])], ['p%d' % (i + 1) for i in range(0, m['S'])]
    R.text('equation', 'C·dx/dt = -G·x + B·p, p = U^T·Q, T = T0 + V·x, x(0) = 0')
    R.text('Q', 'heat generation at the nodes in W/m³; ' + ('linear between two samples' if m['hold'] == 1 else
                                                            'the value of a sample acts during the step before it'))
    R.text('T0', 'reference temperature of the nodes')
    R.mat('tau', m['tau'], 's', 'time constant of the reduced model')
    R.mat('C', m['Cr'], '', 'reduced capacitance matrix', x, x)
    R.mat('G', m['Gr'], '', 'reduced conductance matrix', x, x)
    R.mat('B', m['Br'], '', 'reduced load matrix', x, p)
    return {'nodes': _nodes(data['tr']['Data'], {'V': m['V'], 'U': m['U']})}


def _ml(m, R, data, setup, para):
    est, scale = m['sys'], None
    if hasattr(est, 'steps'):                                           # scaled inputs
        scale, est = est.steps[0][1], est.steps[-1][1]
    roll = setup.get('featRoll', 0) != 0
    inp = _names(setup.get('inp'), np.shape(data['tr']['X'])[1], 'P')
    if roll:
        inp = inp + ['%s mean %s' % (i, s) for s in np.atleast_1d(setup['EWMA']) if s > 0 for i in inp] + \
            ['%s spread %s' % (i, s) for s in np.atleast_1d(setup['EWMS']) if s > 0 for i in inp]
        R.text('inputs', 'mean s and spread s: moving mean and standard deviation, weight 2/(s + 1) (see calcFeat)')
    R.text('output', 'the model has one output: ' + _names(setup.get('out'), 1, 'T')[0])
    if scale is not None:
        R.text('u', 'the model works with u = (input - mean)/spread')
        R.mat('mean', scale.mean_, '', 'mean of the input', inp)
        R.mat('spread', scale.scale_, '', 'standard deviation of the input', inp)
    name = type(est).__name__

    def trees(lst, how):
        R.text('equation', how + ' Start at node 0; go left if input <= threshold, else right; feature empty: result')
        rows = []
        for n, e in enumerate(lst):
            t = e.tree_
            for i in range(0, t.node_count):
                leaf = t.children_left[i] < 0
                rows.append([n + 1, i, '' if leaf else inp[t.feature[i]], None if leaf else t.threshold[i],
                             None if leaf else int(t.children_left[i]), None if leaf else int(t.children_right[i]),
                             t.value[i].ravel()[0]])
        return {'model': pd.DataFrame(rows, columns=['tree', 'node', 'feature', 'threshold', 'left', 'right',
                                                     'value'])}

    if name == 'LinearRegression' or (name == 'SVR' and est.kernel == 'linear'):
        R.text('equation', 'T = T0 + w0 + sum of w·' + ('u' if scale is not None else 'input'))
        R.num('w0', np.ravel(est.intercept_)[0], 'K', 'constant')
        R.mat('w', np.ravel(est.coef_), '', 'weight of the input', inp)
        return {}
    if name == 'SVR':
        R.text('equation', 'T = T0 + w0 + sum over all rows of the table: weight·k(u, support vector)')
        R.text('k', {'rbf': 'exp(-gamma·|u - v|²)', 'poly': '(gamma·u·v)^3'}[est.kernel])
        R.num('w0', est.intercept_[0], 'K', 'constant')
        R.num('gamma', est._gamma, '', 'width of the kernel')
        return {'model': pd.DataFrame(np.column_stack([est.dual_coef_.ravel(), est.support_vectors_]),
                                      columns=['weight'] + inp)}
    if name == 'DecisionTreeRegressor':
        return trees([est], 'T = T0 + result of the tree.')
    if name == 'BaggingRegressor':
        return trees(est.estimators_, 'T = T0 + mean of the results of all trees.')
    if name == 'GradientBoostingRegressor':
        R.num('w0', np.ravel(est.init_.constant_)[0], 'K', 'constant')
        R.num('rate', est.learning_rate, '', 'factor of every tree')
        return trees(est.estimators_.ravel(), 'T = T0 + w0 + rate·(sum of the results of all trees).')
    if name == 'MLPRegressor':
        R.text('equation', 'h = u; every layer: h = act(h·W + w0); last layer without act: T = T0 + h')
        R.text('act', est.activation)
        for i, (W, b) in enumerate(zip(est.coefs_, est.intercepts_)):
            R.mat('W layer %d' % (i + 1), W, '', 'weight from the unit (row) to the unit (column)')
            R.mat('w0 layer %d' % (i + 1), b, '', 'constant of the unit')
        return {}
    return 'A Gaussian process keeps all training samples; TherMOS has no table for it.' if name.startswith('Gauss') \
        else 'TherMOS has no table for this kind of model.'


def _net(m, R, data, setup, para):
    sd = {k: v.detach().cpu().numpy() for k, v in m['sys'].state_dict().items() if v.numel() > 0}
    n = int(sum(v.size for v in sd.values()))
    if n > NMAX:
        return 'The network has %s numbers, too many for a table. The file mdl/mdl_<model>_%s.pt holds them.' % (
            '{:,}'.format(n), setup['name'])
    R.num('window', m['W'], 'samples', 'length of the input window')
    R.text('inputs', ', '.join(_names(setup.get('inp'), np.shape(data['tr']['X'])[1], 'P')))
    R.text('network', ' / '.join(str(v).replace('\n', ' ') for v in m['sys'].children())[0:2000])
    R.text('position', 'row: first index of the weight; column: all further indices in one row (PyTorch order)')
    for k, v in sd.items():
        v = v.astype(float)
        R.mat(k, v if v.ndim < 2 else v.reshape(len(v), -1), '', 'weights of shape ' + 'x'.join(map(str, v.shape)))
    return {}


FNC = {'rc': _rc, 'ss': _ss, 'sf': _sf, 'po': _po, 'ps': _ps, 'kr': _kr, 'ml': _ml, 'dl': _net, 'pi': _net}


#######################################################################################################################
# Main Function
#######################################################################################################################
def exportPara(mdls, data, setup, para):
    ###################################################################################################################
    # Calculation
    ###################################################################################################################
    out = {}
    for tag, m in mdls.items():
        if tag not in FNC:
            continue
        rows = _Rows()
        rows.text('model', '%s, %s' % (tag.upper(), setup['name']))
        try:
            _general(rows, data, setup, para, tag in ('po', 'ps', 'kr'))
            more = FNC[tag](m, rows, data, setup, para)
        except (KeyError, IndexError, ValueError, AttributeError, TypeError) as e:
            more = 'The table could not be written (%s: %s).' % (type(e).__name__, e)
        if isinstance(more, str):
            out[tag] = {'tables': {}, 'note': more}
        else:
            out[tag] = {'tables': {'parameters': rows.table(), **more}, 'note': ''}

    ###################################################################################################################
    # Return
    ###################################################################################################################
    return out


def writePara(out, setup, path):
    """Writes all tables as CSV files (UTF-8 with mark, so that Excel shows all characters); returns the file names."""
    folder = pjoin(path['results'], setup['name'])
    files = []
    for tag, e in out.items():
        if e['note']:
            print("WARN: No parameter file of the %s model: %s" % (tag.upper(), e['note']))
        for name, df in e['tables'].items():
            os.makedirs(folder, exist_ok=True)
            f = pjoin(folder, 'para_%s_%s.csv' % (tag, name))
            df.to_csv(f, index=False, encoding='utf-8-sig')
            files.append(f)
            print("INFO: Parameters saved to " + f)
    return files


#######################################################################################################################
# References
#######################################################################################################################
