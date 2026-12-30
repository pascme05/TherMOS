#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         facts.py
# Date:         23.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Numbers behind the answers and interpretations of a run, used by the results of the Expert view and of the Simple view.

    facts(data, setup)    accuracy, peak temperature, model figures of a stored run
    verdict(F, limit, tol) traffic light: accuracy against the accepted error, hottest temperature against the limit
    summary, prediction, errors, rc, ss, sf, modes, field, training    sentences with the numbers
Every sentence comes from the data of the run; a number that is not stored is left out.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
from gui.core.style import fmt

import numpy as np

LIMIT, TOL = 125.0, 5.0                              # limit temperature (°C), accepted error (% of the temperature rise)


#######################################################################################################################
# Helper
#######################################################################################################################
def names(setup, n, key='out', pre='T'):
    lst = list((setup or {}).get('Run', {}).get(key) or [])
    return [str(lst[i]) if i < len(lst) else f"{pre}{i + 1}" for i in range(n)]


def listed(items):
    """'a', 'a and b', 'a, b and c'."""
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1] if items else ''


def seconds(t):
    """Duration in the unit a person would use."""
    t = float(t)
    if not np.isfinite(t):
        return '–'
    return f"{fmt(t, digits=2)} s" if t < 120 else f"{fmt(t / 60, digits=2)} min" if t < 7200 else \
        f"{fmt(t / 3600, digits=2)} h"


#######################################################################################################################
# Facts
#######################################################################################################################
def facts(data, setup):
    """Accuracy, peak and model figures of a run; field data: 'node' and 'pos' (mm) of the hot spot."""
    tag = next(iter(data['results']))
    p, g, err = data['pred'][tag], data['grt'][tag], data['results'][tag]['err']
    yT, yP = np.asarray(g['y'], dtype=float), np.asarray(p['y'], dtype=float)
    yT, yP = yT.reshape(len(yT), -1), yP.reshape(len(yP), -1)
    D = g.get('Data')
    field = isinstance(D, dict) and 'geo' in D and yT.shape[1] > 20
    mae, mx = np.atleast_1d(err['tot']['MAE']).astype(float), np.atleast_1d(err['tot']['MAX']).astype(float)
    t = g.get('t')
    t = np.asarray(t, dtype=float) if t is not None and len(t) == len(yT) else np.arange(len(yT)) * float(g.get('Ts', 1))
    ch = list(p.get('chOut') or [])
    lab = names(setup, max(yT.shape[1], max(ch or [0]) + 1)) if not field else []
    lab = [lab[c] for c in ch] if len(ch) == yT.shape[1] and not field else lab[:yT.shape[1]]
    rise = np.nanmax(yT, axis=0) - np.nanmin(yT, axis=0)
    span = float(np.nanmax(yT) - np.nanmin(yT)) if field else float(np.nanmean(rise))
    F = dict(tag=tag, field=field, names=lab, t=t, yT=yT, yP=yP, mae=float(np.nanmean(mae)), max=float(np.nanmax(mx)),
             span=span, rel=100 * float(np.nanmean(mae)) / max(span, 1e-9), src=g.get('src', 'test'),
             bias=float(np.nanmean(yP - yT)), maes=mae, model=data['mdls'].get(tag, {}) or {}, setup=setup or {})
    far = p.get('far')
    F['ptp'], F['new'] = rise, bool(p.get('new'))
    F['far'] = np.asarray(far, dtype=bool) if far is not None and len(far) == len(yT) else None
    k, i = np.unravel_index(int(np.nanargmax(yP)), yP.shape)
    F.update(peak=float(yP[k, i]), peakT=float(np.nanmax(yT)), at=float(t[k]), out=int(i), step=int(k))
    F['worst'] = int(np.nanargmax(mae / np.maximum(rise, 1e-9))) if not field else int(np.nanargmax(mae))
    F['relWorst'] = F['rel'] if field else 100 * float(mae[F['worst']] / max(rise[F['worst']], 1e-9))
    for s in ('tr', 'ss'):
        v = np.atleast_1d(err.get(s, {}).get('MAE', np.nan)).astype(float)
        F[s] = float(np.nanmean(v)) if np.any(np.isfinite(v)) else np.nan
    if field:
        G = np.asarray(D['geo'], dtype=float)
        F['pos'] = (G[i] - G.min(axis=0)) * 1e3
    return F


def accuracy_level(F, tol=TOL):
    return 'bad' if F['rel'] > tol else 'warn' if F['relWorst'] > tol else 'good'


def verdict(F, limit=LIMIT, tol=TOL):
    """(level, reason): 'accuracy' or 'limit' names what decides."""
    acc = accuracy_level(F, tol)
    if acc == 'bad':
        return 'bad', 'accuracy'
    if F['peak'] + F['max'] > limit:                               # the largest error is the margin of the model
        return ('bad' if F['peak'] > limit else 'warn'), 'limit'
    return (acc, 'accuracy') if acc == 'warn' else ('good', '')


#######################################################################################################################
# Sentences
#######################################################################################################################
def what(F):
    return "node " + str(F['out']) if F['field'] else F['names'][F['out']]


def summary(F):
    """One sentence for the head of the results."""
    kind = "On its training data the model" if F['src'] == 'train' else "The model"
    return f"{kind} is wrong by **{fmt(F['mae'], digits=2)} K** on average, that is **{fmt(F['rel'], digits=2)} %** of the " \
           f"temperature rise of {fmt(F['span'])} K; the largest error is **{fmt(F['max'], digits=2)} K**. It predicts at " \
           f"most **{fmt(F['peak'], digits=3)} °C** ({what(F)}), measured are {fmt(F['peakT'], digits=3)} °C."


def cause(F):
    """Where the error comes from, or None."""
    tr, ss = F['tr'], F['ss']
    if not (np.isfinite(tr) and np.isfinite(ss)) or max(tr, ss) < 1e-9:
        return None
    if max(tr, ss) < 0.01 * F['span']:
        return f"The error is below 1 % of the heating, while the temperature changes ({fmt(tr, digits=2)} K) and in steady state " \
               f"({fmt(ss, digits=2)} K). A more detailed model is not needed."
    if tr > 1.5 * ss:
        return f"The error is larger while the temperature changes ({fmt(tr, digits=2)} K) than in steady state " \
               f"({fmt(ss, digits=2)} K): the resistances fit, the time constants do not. A higher model order or a smaller " \
               f"sampling time helps."
    if ss > 1.5 * tr:
        return f"The error is larger in steady state ({fmt(ss, digits=2)} K) than while the temperature changes " \
               f"({fmt(tr, digits=2)} K): the total resistance does not fit this operating point. Train with data near it."
    return f"The error is similar while the temperature changes ({fmt(tr, digits=2)} K) and in steady state " \
           f"({fmt(ss, digits=2)} K)."


def prediction(F, tol=TOL):
    out = [f"The model reaches {fmt(F['peak'])} °C at {seconds(F['at'])} ({what(F)}), the measurement at most "
           f"{fmt(F['peakT'])} °C."]
    if not F['field'] and len(F['names']) > 1:
        w = F['worst']
        out.append(f"{F['names'][w]} fits worst: {fmt(F['maes'][w], digits=2)} K on average, {fmt(F['relWorst'], digits=2)} % "
                   f"of its rise" + (f" (accepted: {fmt(tol)} %)." if F['relWorst'] > tol else "."))
    out.append(cause(F))
    if F['src'] == 'train':
        out.append("No testing data was selected: this shows how well the model fits, not how well it predicts.")
    return out


def errors(F):
    b, m = F['bias'], F['mae']
    if abs(b) > 0.7 * m:
        txt = f"The prediction is on average {fmt(abs(b), digits=2)} K too {'high' if b > 0 else 'low'}: nearly the whole error " \
              f"is an offset, so check the thermal resistance, the reference temperature and the start value."
    else:
        txt = f"The prediction is on average {fmt(abs(b), digits=2)} K too {'high' if b > 0 else 'low'}, against a mean error of " \
              f"{fmt(m, digits=2)} K: the model is hardly biased, the errors come from single moments."
    return [txt, f"Use the largest error of {fmt(F['max'], digits=2)} K as a margin when a limit temperature is checked."]


def rc_numbers(F):
    """Total resistance, strongest pair and slowest time constant of the channel with the largest resistance."""
    m = F['model']
    if m.get('Rm') is None and m.get('Rth') is None:
        return None
    R = np.atleast_1d(np.asarray(m.get('Rm') if m.get('Rm') is not None else m['Rth'], dtype=float))
    tau = np.atleast_1d(np.asarray(m.get('taum') if m.get('taum') is not None else m['tau'], dtype=float))
    R, tau = R.reshape(-1, R.shape[-1]), tau.reshape(-1, tau.shape[-1])
    n = int(np.argmax(np.nansum(R, axis=1)))
    r, tt = np.nan_to_num(R[n]), np.nan_to_num(tau[n])
    k = int(np.argmax(r))
    return dict(R=float(r.sum()), k=k, share=float(r[k] / max(r.sum(), 1e-12)), tauK=float(tt[k]), slow=float(tt.max()),
                pairs=len(r), r=r, tau=tt)


def rc(F):
    x = rc_numbers(F)
    if x is None:
        return ["The network is not stored in this run; run again to see it."]
    return [f"The heat path has {fmt(x['R'])} K/W in total: 10 W more heat it up by {fmt(10 * x['R'])} K.",
            f"Pair {x['k'] + 1} holds {fmt(100 * x['share'], digits=2)} % of the resistance (time constant "
            f"{seconds(x['tauK'])}): a better heat path pays off there first.",
            f"After about {seconds(4 * x['slow'])} (4 times the slowest time constant) the temperature is steady."]


def ss_numbers(F):
    sysd = F['model'].get('sys')
    if not isinstance(sysd, dict) or 'A' not in sysd:
        return None
    A, B, C = (np.atleast_2d(np.asarray(sysd[k], dtype=float)) for k in ('A', 'B', 'C'))
    Ts = float(sysd.get('Ts') or F['setup'].get('Exp', {}).get('gen', {}).get('Ts', 1) or 1)
    lam = np.linalg.eigvals(A)
    tau = -Ts / np.log(np.clip(np.abs(lam), 1e-12, 1 - 1e-12))
    odd = int(np.sum((np.abs(lam.imag) > 1e-9) | (lam.real < 0) | (np.abs(lam) >= 1)))
    try:
        G = C @ np.linalg.solve(np.eye(len(A)) - A, B)
    except np.linalg.LinAlgError:
        G = None
    return dict(tau=np.sort(tau)[::-1], odd=odd, order=len(A), G=G)


def ss(F):
    x = ss_numbers(F)
    if x is None:
        return ["The model matrices are not stored in this run; run again to see them."]
    out = [f"The model has {x['order']} states; the slowest time constant is {seconds(x['tau'][0])}, the fastest "
           f"{seconds(x['tau'][-1])}."]
    out.append(f"{x['odd']} of {x['order']} poles are complex, negative or outside the unit circle. A real thermal system "
               f"has none: reduce the model order." if x['odd'] else
               "All poles are real and between 0 and 1, as expected for a thermal system.")
    return out


def matrix(F):
    """Resistance matrix output x input (K/W) of the coupled models, or None."""
    if F['tag'] == 'sf' and F['model'].get('Rth') is not None:
        return np.atleast_2d(np.asarray(F['model']['Rth'], dtype=float))
    x = ss_numbers(F) if F['tag'] == 'ss' else None
    return None if x is None else x['G']


def coupling(F):
    """Strongest cross-heating: (output, input, K/W, share of the self-heating of the output) or None."""
    R = matrix(F)
    if R is None or R.shape[0] != R.shape[1] or len(R) < 2:
        return None
    O = np.where(np.eye(len(R), dtype=bool), -np.inf, R)
    i, j = np.unravel_index(int(np.argmax(O)), R.shape)
    return int(i), int(j), float(R[i, j]), float(R[i, j] / R[i, i]) if R[i, i] > 0 else np.nan


def sf(F):
    R, c = matrix(F), coupling(F)
    if R is None or c is None:
        return ["The resistance matrix is not stored in this run; run again to see it."]
    inp, out = names(F['setup'], R.shape[1], 'inp', 'P'), names(F['setup'], R.shape[0])
    s = int(np.argmax(np.diag(R)))
    return [f"{out[s]} has the largest own resistance ({fmt(R[s, s])} K/W).",
            f"The strongest neighbour is {inp[c[1]]}: each watt there heats {out[c[0]]} by {fmt(c[2])} K, "
            f"{fmt(100 * c[3], digits=2)} % of what its own loss does. "
            + ("Leaving the coupling out would give wrong temperatures." if c[3] > 0.05 else "It could be left out.")]


def pod_numbers(F):
    lam, K = np.asarray(F['model'].get('lam', []), dtype=float), int(F['model'].get('K', 0) or 0)
    if not len(lam) or not K:
        return None
    return dict(K=K, E=100 * float(np.sum(lam[:K] ** 2) / np.sum(lam ** 2)), nodes=F['yT'].shape[1])


def share(E):
    """Captured variation; 'all' only if it is really all."""
    return "more than 99.99 %" if E > 99.99 else f"{E:.4g} %"


def modes(F):
    x = pod_numbers(F)
    if x is None:
        return ["The modes are not stored in this run; run again to see them."]
    return [f"{x['K']} modes describe {x['nodes']:,} temperatures and hold {share(x['E'])} of the variation of the training "
            f"data. " + ("More modes would hardly change the field." if x['E'] > 99.9 else
                         "Add modes if the error is too large.")]


def kr_numbers(F):
    m = F['model']
    if F['tag'] != 'kr' or m.get('tau') is None:
        return None
    tau = np.asarray(m['tau'], dtype=float)
    return dict(r=int(m['r']), M=int(m['M']), S=int(m['S']), q=int(m['q']), tau=tau, ms=1e3 * float(m.get('tRed', 0)))


def krylov(F):
    x = kr_numbers(F)
    if x is None:
        return ["The model is not stored in this run; run again to see it."]
    return [f"{x['r']} states replace {x['M']:,} nodes: {x['q']} blocks for {x['S']} heat source{'s' if x['S'] > 1 else ''}. The "
            f"reduction took {fmt(x['ms'], digits=2)} ms.",
            f"The slowest time constant is {seconds(x['tau'][0])}: the map is steady about {seconds(4 * x['tau'][0])} after a load step.",
            "The model belongs to this board. A new layout or another cooling needs the matrices of the new board." if not F.get('new')
            else "The test file belongs to another board or heats other places: the toolkit repeated the reduction for it."]


def place(F):
    return ' / '.join(f"{a} = {v:.3g}" for a, v in zip('xyz', F['pos'])) + ' mm'


def field(F):
    e = np.nanmax(np.abs(F['yT'] - F['yP']), axis=0)
    return [f"The hot spot lies at {place(F)} and reaches {fmt(F['peak'])} °C after {seconds(F['at'])}.",
            f"The largest error of any stored moment is {fmt(float(np.nanmax(e)), digits=2)} K; at the hot spot it is "
            f"{fmt(float(e[F['out']]), digits=2)} K."]


def training(F):
    info = F['model'].get('info') or {}
    loss = np.asarray(info.get('loss') or [], dtype=float)
    if not len(loss):
        return ["The training history is not stored in this run; run again to see it."]
    out = [f"The training loss fell from {fmt(loss[0])} to {fmt(loss[-1])}."]
    val = np.asarray(info.get('valLoss') or [], dtype=float)
    if len(val):
        b = int(np.nanargmin(val))
        out.append(f"The lowest validation error is check {b + 1} of {len(val)}. " +
                   ("It was still falling at the end: more epochs help." if b == len(val) - 1 else
                    "After that it no longer improved: more epochs alone do not help."))
    return out
