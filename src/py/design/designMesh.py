#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         designMesh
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
This function divides the 3D body of a design into cells and builds its thermal matrices (finite volumes, cell-centred):

    C·dθ/dt = −G·θ + B·P(t) + g,      θ = T − T_a

The grid lines follow the faces of all boxes, so every region is resolved; the space between two lines is divided into cells of
at most hMax. Two neighbouring cells i, j with the common area A are joined by the conductances of their halves in series,

    G_ij = A / (d_i/(2·k_i) + d_j/(2·k_j))

with k_xy in the board plane and k_z across it. Heat Q_i that leaves cell i through a surface, by its boundary condition:

    heat transfer coefficient h:    Q_i = A·(T_i − T_f) / (d_i/(2·k_i) + 1/h),      T_f: coolant
    constant temperature:           Q_i = A·(T_i − T_f) / (d_i/(2·k_i)),            T_f: surface
    heat flux q:                    Q_i = A·q       (positive: out of the model)
    insulated:                      Q_i = 0

The part with T_i belongs to G, all constant parts to the vector g: C·dθ/dt = −G·θ + B·P + g. The loss of a source is spread evenly
over the volume of its boxes. The matrix G is symmetric and positive definite if at least one surface has a heat transfer
coefficient or a constant temperature. The method follows the tensor grid of the project SGA
(hex3d.py), but with volumes instead of finite elements, as in genBoard.
Inputs:     1) geo:     geometry of designLib
            2) level:   'coarse', 'normal' or 'fine' (cells along the longest side), or the largest cell size in mm
Outputs:    1) M:       'C' (N), 'G' (N x N sparse), 'B' (N x sources), 'V' (N, m³), 'x', 'y', 'z' (N, m), 'reg' (region of
                        every cell), 'names', 'parts' (part of every region), 'src', 'gs' {surface: conductance to T_f per
                        cell}, 'qs' {surface: given heat out of every cell, W}, 'g' (N, W), 'bc', 'main', 'grid' (lines xe, ye,
                        ze in mm, 'id': cell number or -1, 'void', 'holes': openings), 'kx', 'kz', 'rho', 'cp', 'Ta'
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.design.designLib import matProps

# ==============================================================================
# External
# ==============================================================================
import numpy as np
import scipy.sparse as sp

#######################################################################################################################
# Settings
#######################################################################################################################
LEVEL = {'coarse': 14, 'normal': 24, 'fine': 40}                        # cells along the longest side of the model
SNAP = 0.12                                                             # mm: closer grid lines in x and y become one line
SIDES = {(0, 0): 'sides', (0, 1): 'sides', (1, 0): 'sides', (1, 1): 'sides', (2, 0): 'bottom', (2, 1): 'top'}


#######################################################################################################################
# Additional Functions
#######################################################################################################################
def _lines(cuts, hMax, snap):
    """Grid lines of one axis: all box faces, larger distances divided evenly."""
    c = np.unique(np.round(cuts, 6))
    keep = [c[0]]
    for v in c[1:]:
        if v - keep[-1] > snap:
            keep.append(v)
        elif v == c[-1]:                                                # the outer face keeps its place
            keep[-1] = v
    out = [keep[0]]
    for a, b in zip(keep[:-1], keep[1:]):
        n = max(int(np.ceil((b - a) / hMax - 1e-9)), 1)
        out += list(a + (b - a) * np.arange(1, n + 1) / n)
    return np.array(out)


def paint(geo, hMax=1e9, hz=None):
    """Grid lines (mm), region of every cell (-1: air), names of the regions and of the surfaces of openings."""
    B = geo['boxes']
    solid = [b for b in B if b['mat'] is not None]
    E = [_lines([v for b in solid for v in b[a]], h, s) for a, h, s in (('x', hMax, SNAP), ('y', hMax, SNAP), ('z', hz or hMax, 1e-4))]
    c = [(e[1:] + e[:-1]) / 2 for e in E]
    lab, void = np.full([len(v) for v in c], -1), np.full([len(v) for v in c], -1)
    reg, holes = [], []
    for b in B:
        s = np.ix_(*[(v > b[a][0]) & (v < b[a][1]) for v, a in zip(c, ('x', 'y', 'z'))])
        if b['mat'] is None:
            if b['name'] not in holes:
                holes.append(b['name'])
            lab[s], void[s] = -1, holes.index(b['name'])
            continue
        r = (b['name'], b['part'], b['mat'], b['k'], b['props'])
        if r not in reg:
            reg.append(r)
        lab[s], void[s] = reg.index(r), -1
    return E, lab, void, reg, holes


#######################################################################################################################
# Main Function
#######################################################################################################################
def designMesh(geo, level='normal'):
    ###################################################################################################################
    # Initialisation
    ###################################################################################################################
    size = max(max(b[a][1] for b in geo['boxes']) - min(b[a][0] for b in geo['boxes']) for a in ('x', 'y'))
    hMax = float(level) if not isinstance(level, str) else size / LEVEL[level]
    [E, lab, void, reg, holes] = paint(geo, hMax, hMax)
    d = [np.diff(e) * 1e-3 for e in E]                                  # cell sizes (m)
    act = lab >= 0
    ids = np.full(lab.shape, -1)
    ids[act] = np.arange(int(act.sum()))
    N = int(act.sum())
    P = np.array([(*(r[3] or matProps(r[2])[0:2]), *(r[4] or matProps(r[2])[2:4])) for r in reg])                  # kxy, kz, rho, cp
    L = lab[act]
    k = [np.where(act, P[lab, j], 1.0) for j in (0, 0, 1)]              # conductivity of every cell along x, y, z
    dd = np.meshgrid(*d, indexing='ij')
    V = (dd[0] * dd[1] * dd[2])[act]
    gs, qs = ({n: np.zeros(N) for n in ('bottom', 'top', 'sides', *holes, 'open')} for _ in range(2))

    def surface(name, cell, area, half):
        """Adds the boundary condition of a surface to its cells."""
        b = geo['bc'].get(name, {'type': '0'})
        if b['type'] == 'q':
            np.add.at(qs[name], cell, area * b['q'])
        elif b['type'] == 'T' or (b['type'] == 'h' and b['h'] > 0):
            np.add.at(gs[name], cell, area / (half + (1 / b['h'] if b['type'] == 'h' else 0.0)))

    ###################################################################################################################
    # Calculation
    ###################################################################################################################
    # ==============================================================================
    # Conductances
    # ==============================================================================
    I, J, G = [], [], []
    for a in range(3):
        area = dd[(a + 1) % 3] * dd[(a + 2) % 3]
        half = dd[a] / (2 * k[a])                                       # resistance of half a cell times its area
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[a], hi[a] = slice(0, -1), slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        both = act[lo] & act[hi]
        I.append(ids[lo][both])
        J.append(ids[hi][both])
        G.append((area[lo] / (half[lo] + half[hi]))[both])
        for e, (me, you) in enumerate(((hi, lo), (lo, hi))):            # surfaces to openings, then the outer faces
            m = act[me] & ~act[you]
            f = void[you][m]
            for n, name in [(-1, 'open'), *enumerate(holes)]:
                s = f == n
                surface(name, ids[me][m][s], area[me][m][s], half[me][m][s])
            end = [slice(None)] * 3
            end[a] = 0 if e == 0 else -1
            end = tuple(end)
            m = act[end]
            surface(SIDES[(a, e)], ids[end][m], area[end][m], half[end][m])
    I, J, G = np.concatenate(I), np.concatenate(J), np.concatenate(G)
    out = np.sum(list(gs.values()), axis=0)
    if not out.sum() > 0:
        raise ValueError("The temperature is not defined. At least one surface needs a heat transfer coefficient or a constant temperature.")
    A = sp.coo_matrix((np.concatenate([-G, -G]), (np.concatenate([I, J]), np.concatenate([J, I]))), shape=(N, N))
    A = (A + sp.diags(-np.asarray(A.sum(axis=1)).ravel() + out)).tocsc()

    # ==============================================================================
    # Losses
    # ==============================================================================
    B = np.zeros((N, len(geo['src'])))
    names = [r[0] for r in reg]
    for j, s in enumerate(geo['src']):
        m = np.isin(L, [i for i, n in enumerate(names) if n in s['boxes']])
        if not m.any():
            raise ValueError(f"The part {s['name']} lies outside the model.")
        B[m, j] = V[m] / V[m].sum()

    # ==============================================================================
    # Parts that float in the air
    # ==============================================================================
    n, comp = sp.csgraph.connected_components(A)
    if any(out[comp == i].sum() <= 0 for i in range(n)):
        raise ValueError("A part of the model has no contact to a surface with a heat transfer coefficient or a constant temperature.")

    ###################################################################################################################
    # Return
    ###################################################################################################################
    gs, qs = ({k_: v for k_, v in x.items() if v.any()} for x in (gs, qs))
    g = np.sum([v * (geo['bc'][k_]['T'] - geo['Ta']) for k_, v in gs.items()] + [-v for v in qs.values()], axis=0)
    c = np.meshgrid(*[(e[1:] + e[:-1]) / 2 * 1e-3 for e in E], indexing='ij')
    return {'C': P[L, 2] * P[L, 3] * V, 'G': A, 'B': B, 'V': V, 'x': c[0][act], 'y': c[1][act], 'z': c[2][act], 'reg': L, 'names': names,
            'parts': [r[1] for r in reg], 'mats': [r[2] for r in reg], 'src': geo['src'], 'gs': gs, 'qs': qs, 'g': g,
            'bc': geo['bc'], 'main': geo['main'], 'grid': {'xe': E[0], 'ye': E[1], 'ze': E[2], 'id': ids, 'void': void, 'holes': holes},
            'kx': P[L, 0], 'kz': P[L, 1], 'rho': P[L, 2], 'cp': P[L, 3],
            'Ta': geo['Ta'], 'kind': geo['kind']}


#######################################################################################################################
# References
#######################################################################################################################
# [1] S. V. Patankar, Numerical Heat Transfer and Fluid Flow, Hemisphere, 1980.
