#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         boardLib
# Date:         07.11.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.2
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
This file holds the technology library of the board designer: board stack-ups (layers with material, thickness and
copper coverage), chip technologies (die material, thickness, size, die attach, typical loss and maximum junction
temperature), cooling conditions (heat transfer coefficient on the bottom of the board) and the averaged thermal vias.
Material values are taken from src/py/tools/toolData.py (OPTELIA library, Incropera 2007, Wintrich 2015).
Layer:  dict(layer (name), mat (material or 'FR4'), t (mm), cov (copper coverage of a Cu layer, %), kxy/kz (W/mK,
        optional overrides))
Chip:   dict(mat, t (mm), w (mm), l (mm), attach (material), t_att (mm), P (W), Tjmax (°C), note)

A patterned copper layer (coverage c < 100 %, rest filled with laminate) is homogenised [3]:

    k_xy = c·k_Cu + (1 − c)·k_FR4,xy        (parallel, in-plane)
    k_z  = 1 / (c/k_Cu + (1 − c)/k_FR4,z)    (series, through-plane)

Thermal vias are averaged over their array (pitch p, drill d, plating t_pl): the FR4 layers in the via region get the
through-plane conductivity k_z,eff = φ_Cu·k_Cu + φ_hole·k_fill + (1 − φ_Cu − φ_hole)·k_z,FR4 with the area fractions
φ_Cu = π(r² − (r − t_pl)²)/p² of the copper barrel and φ_hole = π(r − t_pl)²/p² of the hole (toolData.via_k); k_xy is
not changed.

V1.1: 07.11.2026, Pascal Schirmer
- Layers as dicts with copper coverage, 4-layer 70 µm and 6-layer 35/70 µm FR4 boards, averaged thermal vias

V1.2: 07.11.2026, Pascal Schirmer
- Presets of the layers below the board (interface material and heat sink / housing)
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.tools import partLib as pl
from src.py.tools.toolData import MATERIALS, via_k

# ==============================================================================
# External
# ==============================================================================


#######################################################################################################################
# Settings
#######################################################################################################################
FR4 = {'kxy': MATERIALS['FR4 (in-plane)'][0], 'kz': MATERIALS['FR4 (through-plane)'][0],
       'rho': MATERIALS['FR4 (in-plane)'][1], 'cp': MATERIALS['FR4 (in-plane)'][2]}
LAYER_MATS = ['FR4'] + [m for m, v in MATERIALS.items() if v[3] in ('Metal', 'Ceramic', 'Joining', 'Board', 'TIM')
                        and not m.startswith('FR4')]
VIA_FILL = {'open (air)': 0.026, 'plugged (epoxy)': 0.3, 'filled (Cu paste)': 15.0, 'filled (solid Cu)': 390.0}


#######################################################################################################################
# Additional Functions
#######################################################################################################################
def _num(v):
    """Float or None for empty table cells."""
    try:
        v = float(v)
        return None if v != v else v
    except (TypeError, ValueError):
        return None


def layerProps(l):
    """
    Properties of one layer (dict, see above): returns (kxy, kz, rho, cp) with the copper coverage and the optional
    overrides kxy/kz applied.
    """
    if l['mat'] == 'FR4':
        kxy, kz, rho, cp = FR4['kxy'], FR4['kz'], FR4['rho'], FR4['cp']
    else:
        k, rho, cp = MATERIALS[l['mat']][0:3]
        kxy, kz = k, k
        c = _num(l.get('cov'))
        c = 1.0 if c is None else min(max(c, 0.0), 100.0) / 100.0
        if l['mat'] == 'Cu' and c < 1.0:
            kxy = c * k + (1 - c) * FR4['kxy']
            kz = 1.0 / (c / k + (1 - c) / FR4['kz']) if c > 0 else FR4['kz']
            rc = c * rho * cp + (1 - c) * FR4['rho'] * FR4['cp']
            rho = c * rho + (1 - c) * FR4['rho']
            cp = rc / rho
    kxy = kxy if _num(l.get('kxy')) is None else _num(l['kxy'])
    kz = kz if _num(l.get('kz')) is None else _num(l['kz'])
    return kxy, kz, rho, cp


def viaK(vias, kz):
    """Through-plane conductivity of an FR4 layer (kz, W/mK) in the via region; vias: dict(d (mm), tpl (µm), pitch
    (mm), fill)."""
    kFill = VIA_FILL.get(vias.get('fill', 'open (air)'), 0.026)
    return via_k(float(vias['pitch']), float(vias['d']), float(vias['tpl']), filled=True, k_board=kz, k_fill=kFill)


#######################################################################################################################
# Board technologies (top → bottom)
#######################################################################################################################
BOARDS = pl.follow(lambda: pl.boards('layers'))                         # files in data/library/pcb

#######################################################################################################################
# Chip technologies
#######################################################################################################################
CHIPS = pl.follow(pl.chips)                                            # files in data/library/chip

#######################################################################################################################
# Layers below the board (top → bottom): interface material and heat sink / housing; the cooling h acts on the
# bottom of the last layer
BELOW = pl.follow(lambda: pl.coolings('layers'))                         # files in data/library/cooling

# Cooling (h on the bottom of the board or of the last layer below it, W/m²K)
#######################################################################################################################
COOL = pl.follow(lambda: {k: v for k, v in pl.coolings('h').items() if v > 0})
H_TOP = 10.0                                                                                     # natural convection top


#######################################################################################################################
# References
#######################################################################################################################
# [1] F. P. Incropera et al., Fundamentals of Heat and Mass Transfer, 6th ed., Wiley, 2007.
# [2] U. Scheuermann, A. Wintrich et al., Application Manual Power Semiconductors, SEMIKRON, 2015.
# [3] Y. Shabany, Heat Transfer: Thermal Management of Electronics, CRC Press, 2010.
