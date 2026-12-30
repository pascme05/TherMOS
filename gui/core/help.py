#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         help.py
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
This function holds the parameters of the basic (non-expert) mode and the conditions under which a parameter or category
is used at all. The conditions follow the Python implementation (src/py). The names and explanations of the parameters are
in gui/core/terms.py.

BASIC:           parameters shown when the expert mode is off (empty: all parameters are basic)
ACTIVE:          'Section.Category.Variable' -> function(cfg) that is False if the parameter has no effect with the
                 current settings (hidden in the basic mode, folded under 'Not used now' in the expert mode)
RELEVANT:        section -> {category: function(cfg)} False if the category is not used by the selected model
CATEGORY_TITLES: category -> title of its expander
"""

#######################################################################################################################
# Basic parameters (expert mode off)
#######################################################################################################################
BASIC = {
    'Exp.gen.init', 'Exp.gen.Ts', 'Exp.gen.samp',
    'Dat.gen.dOut', 'Dat.gen.inpX', 'Dat.gen.inpY', 'Dat.gen.inpZ', 'Dat.gen.outX', 'Dat.gen.outY', 'Dat.gen.outZ',
    'Mdl.gen.opt', 'Mdl.gen.Kmax', 'Mdl.gen.Emax',
    'Exp.gen.grid', 'Mdl.rc.mimo', 'Mdl.rc.neg', 'Mdl.rc.dep', 'Mdl.rc.depIdx', 'Mdl.rc.depLaw',
    'Mdl.sf.dep', 'Mdl.sf.depIdx', 'Mdl.sf.depLaw',
    'Mdl.rc.K', 'Mdl.ss.K', 'Mdl.ss.dis', 'Mdl.ss.init', 'Mdl.ss.sta',
    'Mdl.pod.K', 'Mdl.pod.sel', 'Mdl.pod.protocol', 'Mdl.kr.q', 'Mdl.kr.hold',
    'Mdl.dt.leaf', 'Mdl.dt.split', 'Mdl.svm.kernel', 'Mdl.svm.C', 'Mdl.gpr.kernel', 'Mdl.en.method', 'Mdl.en.cycle',
    'Mdl.nn.layer', 'Mdl.nn.nodes', 'Mdl.nn.act',
    'Mdl.dl.epoch', 'Mdl.dl.initLr', 'Mdl.dl.batch', 'Mdl.dl.W', 'Mdl.dl.seq', 'Mdl.dl.loss',
    'Mdl.dl.lrAdapt', 'Mdl.dl.lrDropPr', 'Mdl.dl.lrDropFa', 'Mdl.dl.valPat', 'Mdl.dl.stride',
    'Mdl.pinn.phys', 'Mdl.pinn.alpha', 'Mdl.pinn.beta', 'Mdl.pinn.gamma', 'Mdl.pinn.warm', 'Mdl.pinn.pred',
    'Mdl.pinn.x0', 'Mdl.pinn.col', 'Mdl.pinn.TrefSrc', 'Mdl.pinn.Tref', 'Mdl.pinn.node', 'Mdl.gen.dev',
    'Par.gen.normX', 'Par.gen.normY', 'Par.loss.fw', 'Par.loss.bw',
}


#######################################################################################################################
# Activity rules
#######################################################################################################################
def _run(c, k, d=0):
    return c.get('Run', {}).get(k, d)


def _mode(c):
    return _run(c, 'mode', '')


def _ml(c):
    return int(_run(c, 'selML', 1) or 1)


def _probe(c):
    return int(_run(c, 'datDim', 1)) > 1 and int(c['Dat']['gen']['dOut']) == 1


def _single(c):
    """PINN with the single RC term of the scalar parameters (no structure in setup physPI)."""
    p = c['Mdl'].get('pinn', {})
    st = _run(c, 'physPI', None) or {}
    return int(p.get('phys', 1) or 0) != 0 and not (st.get('type') == {1: 'foster', 2: 'cauer'}.get(
        int(p.get('phys', 1) or 0)) and st.get('src'))


def _loss(c):
    return c['Par']['loss']['bw'] == 1 or c['Par']['loss']['fw'] == 1


def _iter(c, modes):
    """The solver of the mode repeats the prediction with corrected losses."""
    return _mode(c) in modes and c['Par']['loss']['bw'] == 1 and c['Par']['loss']['Rohm'] != 0


def _net(c):
    """Coupled Cauer network of the SF mode."""
    return _mode(c) == 'SF' and int(_run(c, 'selSF', 2) or 2) == 2


_UNUSED = ['Exp.gen.dx', 'Exp.gen.dy', 'Exp.gen.dz', 'Dat.gen.cut', 'Dat.gen.cutVal', 'Mdl.gen.sol', 'Mdl.ss.noise',
           'Mdl.knn.K', 'Mdl.knn.ns', 'Mdl.knn.dist', 'Mdl.gpr.iterMax', 'Mdl.gpr.basis', 'Par.gen.inter']
ACTIVE = {
    **{k: (lambda c: False) for k in _UNUSED},
    'Dat.gen.inpX': _probe, 'Dat.gen.inpY': _probe, 'Dat.gen.outX': _probe, 'Dat.gen.outY': _probe,
    'Dat.gen.inpZ': lambda c: int(_run(c, 'datDim', 1)) == 3,
    'Dat.gen.outZ': lambda c: int(_run(c, 'datDim', 1)) == 3 and int(c['Dat']['gen']['dOut']) == 1,
    'Dat.gen.dOut': lambda c: int(_run(c, 'datDim', 1)) > 1,
    'Mdl.gen.Kmax': lambda c: (c['Mdl']['gen']['opt'] == 1 and _mode(c) in ('RC', 'SS')) or
    (c['Mdl']['pod']['sel'] == 2 and _mode(c) in ('PO', 'PS')),
    'Mdl.gen.Emax': lambda c: c['Mdl']['pod']['sel'] == 2 and _mode(c) in ('PO', 'PS'),
    'Mdl.gen.iterMax': lambda c: _mode(c) in ('RC', 'SF') or (_mode(c) in ('SS', 'PS') and c['Mdl']['ss']['dis'] == 2),
    'Mdl.gen.eps': lambda c: _mode(c) in ('RC', 'SF', 'PO', 'PS'),
    'Mdl.gen.opt': lambda c: _mode(c) in ('RC', 'SS', 'ML'),
    'Mdl.gen.nSub': lambda c: _iter(c, ('RC', 'SF', 'SS', 'DL', 'PI')),
    'Mdl.gen.err': lambda c: _iter(c, ('RC', 'SF', 'DL', 'PI')),
    'Mdl.rc.bc': lambda c: int(_run(c, 'legacy', 0)) == 1,
    'Mdl.rc.mimo': lambda c: _mode(c) == 'RC' and max(len(_run(c, 'inp', []) or []),
                                                      len(_run(c, 'out', []) or [])) > 1,
    'Mdl.rc.neg': lambda c: _mode(c) == 'RC' and int(_run(c, 'legacy', 0)) == 0,
    'Mdl.rc.wLog': lambda c: _mode(c) == 'RC' and int(_run(c, 'legacy', 0)) == 0,
    'Mdl.rc.nStart': lambda c: _mode(c) == 'RC' and int(_run(c, 'legacy', 0)) == 0,
    'Mdl.rc.dep': lambda c: _mode(c) == 'RC' and int(_run(c, 'legacy', 0)) == 0,
    'Mdl.rc.depIdx': lambda c: _mode(c) == 'RC' and int(c['Mdl']['rc'].get('dep', 0) or 0) == 1,
    'Mdl.rc.depLaw': lambda c: _mode(c) == 'RC' and int(c['Mdl']['rc'].get('dep', 0) or 0) == 1,
    'Mdl.sf.dep': _net,
    'Mdl.sf.depIdx': lambda c: _net(c) and int(c['Mdl']['sf'].get('dep', 0) or 0) == 1,
    'Mdl.sf.depLaw': lambda c: _net(c) and int(c['Mdl']['sf'].get('dep', 0) or 0) == 1,
    'Mdl.ss.sol': lambda c: c['Mdl']['ss']['init'] == 2,
    'Mdl.pod.K': lambda c: c['Mdl']['pod']['sel'] != 2,
    'Mdl.pod.protocol': lambda c: _mode(c) == 'PO',
    'Mdl.svm.kernel': lambda c: _ml(c) == 3,
    'Mdl.svm.C': lambda c: _ml(c) == 3,
    'Mdl.svm.eps': lambda c: _ml(c) == 3,
    'Mdl.en.split': lambda c: _ml(c) == 5 and c['Mdl']['en']['method'] == 1,
    'Mdl.dl.seq': lambda c: _mode(c) == 'DL',
    'Mdl.dl.loss': lambda c: _mode(c) == 'DL',
    'Mdl.dl.valFreq': lambda c: _mode(c) == 'DL',
    'Mdl.gen.dev': lambda c: _mode(c) in ('DL', 'PI'),
    'Mdl.pinn.PvEq': lambda c: _single(c) and int(c['Mdl']['pinn'].get('PvSrc', 0) or 0) == 0,
    'Mdl.pinn.PvSrc': _single,
    'Mdl.pinn.Rth': _single, 'Mdl.pinn.Cth': _single,
    'Mdl.pinn.beta': lambda c: int(c['Mdl']['pinn'].get('phys', 1) or 0) != 0,
    'Mdl.pinn.col': lambda c: int(c['Mdl']['pinn'].get('phys', 1) or 0) != 0 and
    float(c['Mdl']['pinn'].get('beta', 0) or 0) > 0,
    'Mdl.pinn.Tref': lambda c: int(c['Mdl']['pinn'].get('TrefSrc', 0) or 0) == 0,
    'Mdl.sf.bnd': _net, 'Mdl.sf.Nmax': _net, 'Mdl.sf.cplTyp': _net,
    'Par.gen.err': lambda c: _iter(c, ('SS',)),
    'Par.gen.eps': _loss,
    'Par.loss.Rslope': _loss, 'Par.loss.Rcon': _loss, 'Par.loss.Rohm': _loss, 'Par.loss.Tref': _loss,
}

#######################################################################################################################
# Categories
#######################################################################################################################
RELEVANT = {
    'Mdl': {'rc': lambda c: _mode(c) in ('RC', 'SF'),
            'ss': lambda c: _mode(c) in ('SS', 'PS'),
            'pod': lambda c: _mode(c) in ('PO', 'PS'),
            'kr': lambda c: _mode(c) == 'KR',
            'knn': lambda c: False,
            'dt': lambda c: _mode(c) == 'ML' and _ml(c) == 2,
            'svm': lambda c: _mode(c) == 'ML' and _ml(c) == 3,
            'gpr': lambda c: _mode(c) == 'ML' and _ml(c) == 4,
            'en': lambda c: _mode(c) == 'ML' and _ml(c) == 5,
            'nn': lambda c: _mode(c) == 'ML' and _ml(c) == 6,
            'dl': lambda c: _mode(c) in ('DL', 'PI'),
            'pinn': lambda c: _mode(c) == 'PI',
            'sf': lambda c: _mode(c) == 'SF'},
}
CATEGORY_TITLES = {'gen': 'General', 'rc': 'RC network', 'ss': 'State space', 'pod': 'POD', 'kr': 'Krylov reduction',
                   'knn': 'K nearest neighbours', 'dt': 'Regression tree', 'svm': 'Support vector regression',
                   'gpr': 'Gaussian process', 'en': 'Ensemble', 'nn': 'Neural network (MLP)', 'dl': 'Deep learning',
                   'pinn': 'Physics (PINN)', 'loss': 'Temperature-dependent losses', 'sf': 'Coupled network (SF)'}


#######################################################################################################################
# Helper
#######################################################################################################################
def key(section, p):
    return f"{section}.{p['cat']}.{p['var']}"


def is_basic(section, p):
    return not BASIC or key(section, p) in BASIC


def is_active(section, p, cfg):
    rule = ACTIVE.get(key(section, p))
    if rule is None:
        return True
    try:
        return bool(rule(cfg))
    except (KeyError, TypeError, ValueError):
        return True
