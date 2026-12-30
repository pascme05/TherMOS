#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Theory & Tools
# File:         toolData.py
# Date:         05.11.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Parts of the Theory & Tools pages, read from the part library data/library (see partLib):
    1) MATERIALS:   thermal conductivity k [W/(m K)], density rho [kg/m3] and specific heat cp [J/(kg K)]
    2) PACKAGES:    typical power semiconductor packages and modules: chip, layers inside the package (junction →
                    case), layers outside (case → coolant), cooling, extra paths (housing, pins), second side (DSC)
    3) BOARDS:      board technologies that replace the layers with the role 'board' of a stack
    4) COOLING:     heat transfer coefficients h [W/(m2 K)] of typical cooling methods
    5) DEVICES:     loss parameters of Si IGBT/diode, Si MOSFET, SiC MOSFET and GaN HEMT
The values are typical values for orientation (room temperature, datasheet test points); they must be checked for the
specific part, material grade and temperature before they are used for a design decision.

Copied from OPTELIA (RAISE, src/tools) for the Theory & Tools pages of the TherMOS GUI.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.tools import partLib as pl

# ==============================================================================
# External
# ==============================================================================
import math

#######################################################################################################################
# Materials
#######################################################################################################################
# name: (k [W/(m K)], rho [kg/m3], cp [J/(kg K)], group, note), files in data/library/material
MATERIALS = pl.follow(pl.materials)
MATERIAL_REFS = ['Incropera2007', 'Wintrich2015']


def material(name):
    """Dictionary of a library material."""
    k, rho, cp, group, note = MATERIALS[name]
    return {'k': k, 'rho': rho, 'cp': cp, 'group': group, 'note': note}


def via_k(pitch_mm, drill_mm, plating_um, filled=False, k_board=0.3, k_cu=390.0, k_fill=0.3):
    """
    Effective through-plane conductivity of a PCB area with a square array of plated thermal vias (parallel
    conduction of the copper barrels, the filling and the laminate):
        k_eff = phi_cu k_Cu + phi_fill k_fill + (1 - phi_cu - phi_fill) k_board
    with the area fractions phi of the copper barrel and the filling of one via cell pitch x pitch.
    """
    r_o, t = drill_mm / 2, plating_um / 1000
    r_i = max(r_o - t, 0.0)
    a_cell = pitch_mm ** 2
    phi_cu = math.pi * (r_o ** 2 - r_i ** 2) / a_cell
    phi_hole = math.pi * r_i ** 2 / a_cell
    k_hole = k_fill if filled else 0.026
    return phi_cu * k_cu + phi_hole * k_hole + (1 - phi_cu - phi_hole) * k_board


#######################################################################################################################
# Layer stacks (packages, boards, cooling)
#######################################################################################################################
# a layer: name, role, material, t [mm], w x l footprint [mm] (0 = unlimited), spreading angle [deg], k, rho, cp
# role: attach | package | board | tim | iso | housing | cooler
def L(name, role, mat, t, w=0.0, l=0.0, ang=45.0, k=None, rho=None, cp=None):
    m = MATERIALS[mat]
    return {'layer': name, 'role': role, 'material': mat, 't [mm]': t, 'w [mm]': w, 'l [mm]': l,
            'angle [°]': ang, 'k [W/mK]': m[0] if k is None else k, 'rho [kg/m³]': m[1] if rho is None else rho,
            'cp [J/kgK]': m[2] if cp is None else cp}


# Every package: the chip (heat source on its top surface = junction), the layers inside the package from the chip to
# the case (= the cooling area of the datasheet, junction-to-case Z_th,jc), the layers outside the package from the
# case to the coolant, the cooling (h on the outer face of the last outside layer) and the optional extra paths
# (estimates): R_jtop junction → top of the plastic housing (A_top cooled by h_top), R_jpins junction → pins / board
# and R_pins_amb board → ambient. 'second': the other side of a double-side cooled package. 'kind' selects the
# picture.
PACKAGES = pl.follow(pl.packages)                                       # files in data/library/module
PACKAGE_REFS = ['Wintrich2015', 'JESD51-14', 'Lee1995']


def preset_spec(name, dsc=None):
    """
    Side specifications of a package preset for thermStack.stackModel (inside modelled by its layers): returns
    (main, second or None). dsc: None = second side only for double-side cooled presets, True / False = force.
    """
    pk = PACKAGES[name]
    main = {'inner': {'mode': 'layers', 'chip': dict(pk['chip']), 'layers': [dict(x) for x in pk['inner']]},
            'outer': [dict(x) for x in pk['outer']], 'h': pk['h']}
    use = ('second' in pk) if dsc is None else dsc
    if not use:
        return main, None
    sec = pk.get('second') or {'inner': pk['inner'], 'outer': pk['outer'], 'h': pk['h']}
    second = {'inner': {'mode': 'layers', 'chip': dict(pk['chip'], t=1e-3), 'layers': [dict(x) for x in
                                                                                       sec['inner']]},
              'outer': [dict(x) for x in sec['outer']], 'h': sec['h']}
    return main, second


# board technologies: replace the layers with the role 'board' of a package stack
BOARDS = pl.follow(lambda: {'Keep the board of the package preset': None, **pl.boards('stack')})     # data/library/pcb

# cooling: heat transfer coefficient h on the outer surface of the last layer [W/(m2 K)] (typical range)
COOLING = pl.follow(lambda: {'Keep the h of the package preset': None, **pl.coolings('h')})          # data/library/cooling
COOLING_RANGE = pl.follow(lambda: pl.coolings('range'))

#######################################################################################################################
# Semiconductor devices (generic loss parameters)
#######################################################################################################################
# type: 'IGBT' (V0 + r I, antiparallel diode) or 'MOSFET' (R_ds,on, channel conducts both directions)
# V0/r and VF0/rF at T_ref; R(T) = R25 ((T + 273.15) / 298.15)^kR; E(V, I, T) = E_ref (V/V_ref)^Kv (I/I_ref)^Ki
# (1 + TcE (T - T_ref)); E_rec of the antiparallel or body diode (0 for GaN: no reverse recovery)
DEVICES = pl.follow(pl.devices)                                         # files in data/library/switch
DEVICE_REFS = ['Wintrich2015', 'Bierhoff2004', 'Graovac2009', 'Baliga2019', 'Lidow2019']

DEVICE_PARAMS = [  # (key, symbol, unit, explanation)
    ('V0', 'V_CE0', 'V', "IGBT threshold voltage of the on-state characteristic V_CE = V_CE0 + r_CE · I at T_ref"),
    ('r', 'r_CE', 'Ω', "IGBT differential on-resistance at T_ref"),
    ('dV0', 'dV_CE0/dT', 'V/K', "temperature coefficient of V_CE0 (negative: threshold falls with T)"),
    ('dr', 'dr_CE/dT', 'Ω/K', "temperature coefficient of r_CE (positive)"),
    ('VF0', 'V_F0', 'V', "diode threshold voltage at T_ref"),
    ('rF', 'r_F', 'Ω', "diode differential resistance at T_ref"),
    ('dVF0', 'dV_F0/dT', 'V/K', "temperature coefficient of V_F0"),
    ('drF', 'dr_F/dT', 'Ω/K', "temperature coefficient of r_F"),
    ('R25', 'R_ds,on(25 °C)', 'Ω', "MOSFET/HEMT on-resistance at 25 °C"),
    ('kR', 'k_R', '-', "R_ds,on(T) = R25 ((T + 273.15)/298.15)^k_R; Si ≈ 2.3–2.5, SiC ≈ 1–1.5, GaN ≈ 2"),
    ('VSD', 'V_SD', 'V', "reverse (body diode / third quadrant) voltage during the dead time"),
    ('t_dead', 't_dead', 's', "dead time per switching transition"),
    ('Eon', 'E_on', 'J', "turn-on energy at V_ref, I_ref, T_ref (datasheet, includes the recovery current)"),
    ('Eoff', 'E_off', 'J', "turn-off energy at V_ref, I_ref, T_ref"),
    ('Erec', 'E_rec', 'J', "reverse recovery energy of the diode at V_ref, I_ref, T_ref (0 for GaN)"),
    ('V_ref', 'V_ref', 'V', "test voltage of the switching energies"),
    ('I_ref', 'I_ref', 'A', "test current of the switching energies"),
    ('T_ref', 'T_ref', '°C', "test temperature of the switching energies and of V0/r"),
    ('Kv', 'K_v', '-', "voltage exponent of E_on/E_off (≈ 1.2–1.4)"),
    ('Ki', 'K_i', '-', "current exponent of E_on/E_off (≈ 1)"),
    ('Kv_rec', 'K_v,rec', '-', "voltage exponent of E_rec (≈ 0.6)"),
    ('Ki_rec', 'K_i,rec', '-', "current exponent of E_rec (≈ 0.6)"),
    ('TcE', 'TC_E', '1/K', "relative temperature coefficient of the switching energies"),
    ('Rth_jh', 'R_th,jh', 'K/W', "thermal resistance junction–heat sink per switch (from the stack designer)"),
]
