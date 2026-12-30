#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         designLib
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
Kinds of models of the model designer: a few inputs become a 3D body made of boxes. The idea and the first dimensions come
from the 3D templates of the project SGA (templates3d.py); material values are taken from the part library.
    board       circuit on a board: packages with die, copper pads, vias, board layers, plate below the board
    module      power module: dies on a ceramic substrate, base plate, thermal grease, cold plate
    trafo       transformer: E core, bobbin and two windings around the centre leg
    planar      planar transformer: windings as copper layers of a board inside a flat core
    sink        heat sink with fins below the base and devices on top
    system      housing with a board on standoffs, filled with air, gap filler below the lid or potting
Geometry:   {'boxes': [{'name', 'part', 'x', 'y', 'z' ([from, to] in mm, z up), 'mat', 'k' ((k_xy, k_z) or None)}],
            'src': [{'name', 'boxes' (names that share the loss), 'P' (W), 'Tmax' (°C), 'text'}],
            'cool': {surface: h (W/m²K)}, 'Ta': coolant temperature (°C)}
            Later boxes replace earlier ones; mat None is an opening whose walls belong to the surface with its name.
Functions:  1) defaults(kind):          inputs of a kind with their standard values
            2) geometry(design):        design {'kind', 'par', 'parts', 'mat', 'P', 'lim', 'cool'} -> geometry
            3) levers(design):          changes that can lower the temperature, for the next steps of the result
            4) circuitLoss(...):        losses of the switches of a circuit (lossCalc)
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from src.py.tools.toolData import MATERIALS, via_k

# ==============================================================================
# External
# ==============================================================================
import copy

#######################################################################################################################
# Settings
#######################################################################################################################
AIR = 0.12                                                              # W/(m K): closed air gap with convection and radiation
SPECIAL = {'FR4': (0.8, 0.3, 1850.0, 1100.0), 'Closed air gap': (AIR, AIR, 1.2, 1005.0)}                 # k_xy, k_z, rho, cp
BCS = {'Heat transfer coefficient': 'h', 'Constant temperature': 'T', 'Heat flux': 'q', 'Insulated': '0'}  # boundary conditions
HS = (10.0, 40.0, 300.0, 1000.0, 5000.0, 12000.0)                       # W/(m² K): steps of the improvements at a solid or a liquid
HAIR = (8.0, 25.0, 60.0)                                                # W/(m² K): steps of the improvements in air
KINDS = {
    'board': dict(title="Circuit on a board", get="Switches, coil and controller", limit=125.0,
                  text="A small circuit: packages on a circuit board, with or without a plate below."),
    'module': dict(title="Power module", get="Dies on a ceramic substrate", limit=150.0,
                   text="Bare dies on a ceramic substrate, a base plate and a cooler."),
    'trafo': dict(title="Transformer", get="Windings around a core", limit=130.0,
                  text="E core with a primary and a secondary winding around the centre leg."),
    'planar': dict(title="Planar transformer", get="Windings inside a board", limit=130.0,
                   text="Flat core; the windings are copper layers of a circuit board."),
    'sink': dict(title="Heat sink", get="Devices on a base with fins", limit=125.0,
                 text="Packages on a base plate with fins, cooled by air."),
    'system': dict(title="Device in a housing", get="Board inside a closed box", limit=105.0,
                   text="A complete small device: housing, board and warm parts inside.")}


def _p(label, val, lo=None, hi=None, step=None, group='size', simple=True, opts=None, help='', when=None):
    return dict(label=label, val=val, lo=lo, hi=hi, step=step, group=group, simple=simple, opts=opts, help=help, when=when)


H_BC = ("What is known at this surface:\n\n"
        "- **Heat transfer coefficient:** air, water or a contact takes the heat away. You enter h.\n"
        "- **Constant temperature:** the surface always keeps the temperature that you enter.\n"
        "- **Heat flux:** a fixed heat leaves each square metre. The result is only useful if it fits the losses.\n"
        "- **Insulated:** no heat passes this surface.")
H_H = ("Heat in watts that passes 1 m² for each kelvin between the surface and the coolant.\n\nTypical values:\n\n"
       "- still air: 5 to 10\n- air from a fan: 25 to 100\n- contact to a metal housing: about 300\n- water-cooled plate: 2000 to 5000\n"
       "- pin fins in water: 10,000 to 20,000")
H_T = ("The surface keeps this temperature for every loss, as on a very strong cooler.\n\nTypical values:\n\n"
       "- cold plate in the laboratory: 20 to 25\n- cooling water in a car: 65\n- housing near an engine: 85 to 105")
H_Q = ("Heat that leaves each square metre. A negative value heats the model. 1 W/cm² is 10,000 W/m².\n\nTypical values at 50 K:\n\n"
       "- still air: 500\n- fan: 2000\n- metal housing: 15,000\n- water-cooled plate: 200,000\n- sunlight on a surface: −1000")
H_AIR = ("Heat in watts that passes 1 m² for each kelvin between the surface and the air.\n\nTypical values:\n\n"
         "- still air: 5 to 10\n- weak fan: 25\n- strong fan: 60 to 100\n- no air, insulated: 0")


def _bc(where, h, T, q):
    """Inputs of the main surface: kind of the boundary condition and its value."""
    return {'bc': _p(f"Surface {where}", list(BCS)[0], group='cool', opts=list(BCS), help=H_BC),
            'h': _p("Heat transfer coefficient h [W/m²K]", h, 0.0, 1e5, 10.0, 'cool', help=H_H, when=('bc', list(BCS)[0])),
            'T': _p("Surface temperature [°C]", T, -40.0, 200.0, 5.0, 'cool', help=H_T, when=('bc', list(BCS)[1])),
            'q': _p("Heat flux out [W/m²]", q, -1e6, 1e6, 100.0, 'cool', help=H_Q, when=('bc', list(BCS)[2]))}


_TA = _p("Coolant temperature [°C]", 40.0, -40.0, 120.0, 5.0, 'cool',
         help="Temperature of the air or the liquid at every surface with a heat transfer coefficient.")
_AIR = _p("h of the air around it [W/m²K]", 8.0, 0.0, 1000.0, 1.0, 'cool', help=H_AIR)
_TOP = _p("h of the air on top [W/m²K]", 10.0, 0.0, 1000.0, 1.0, 'cool', False, help=H_AIR)
_PLATE = _p("Metal plate below the model", 'Yes', group='cool', simple=False, opts=['Yes', 'No'])
GROUPS = {'size': ('straighten', "Design", "What the model looks like."), 'loss': ('bolt', "Losses", "Heat of the parts."),
          'cool': ('ac_unit', "Boundary conditions", "How the heat leaves.")}

# ==============================================================================
# Circuits and Packages of the Board
# ==============================================================================
# package: w, l, h (mm), tab thickness (mm), die w (mm), die t (mm), body material, limit (°C); die 0: loss in the whole body
PACKS = {
    'Large switch (D²PAK)': dict(w=10.0, l=9.0, h=4.4, tab=1.3, die=4.0, td=0.25, body='Mold compound (EMC)', Tmax=150.0),
    'Small switch (PQFN)': dict(w=5.0, l=6.0, h=1.0, tab=0.25, die=3.0, td=0.15, body='Mold compound (EMC)', Tmax=150.0),
    'Control chip (QFN)': dict(w=5.0, l=5.0, h=0.9, tab=0.2, die=2.5, td=0.2, body='Mold compound (EMC)', Tmax=125.0),
    'Coil': dict(w=12.0, l=12.0, h=6.0, tab=0.0, die=0.0, td=0.0, body='Ferrite (MnZn)', Tmax=125.0),
    'Shunt': dict(w=6.4, l=3.2, h=0.6, tab=0.0, die=0.0, td=0.0, body='Al2O3 (96 %)', Tmax=155.0),
    'Capacitor': dict(w=5.7, l=5.0, h=2.5, tab=0.0, die=0.0, td=0.0, body='Al2O3 (96 %)', Tmax=125.0)}
_S, _Q, _U, _L, _R, _C = list(PACKS)[1], list(PACKS)[0], 'Control chip (QFN)', 'Coil', 'Shunt', 'Capacitor'
# circuit: board W, L (mm) and parts (name, package, x, y of the centre in mm, role: 'sw' switch or share of the other losses)
CIRCUITS = {
    'Buck converter': dict(W=50.0, L=40.0, topo='Buck', parts=[
        ('Q1', _S, 15.0, 27.0, 'sw'), ('Q2', _S, 15.0, 13.0, 'sw'), ('L1', _L, 32.0, 20.0, 0.75), ('U1', _U, 6.0, 20.0, 0.25),
        ('C1', _C, 44.5, 28.0, 0.0)]),
    'Half bridge': dict(W=50.0, L=40.0, topo='B4', parts=[
        ('Q1', _Q, 16.0, 28.0, 'sw'), ('Q2', _Q, 34.0, 28.0, 'sw'), ('R1', _R, 25.0, 14.0, 0.7), ('U1', _U, 10.0, 11.0, 0.3)]),
    'Motor driver': dict(W=80.0, L=50.0, topo='B6', parts=[
        *[(f"Q{i + 1}", _S, 16.0 + 24.0 * (i // 2), 36.0 - 14.0 * (i % 2), 'sw') for i in range(6)],
        ('R1', _R, 40.0, 10.0, 0.5), ('U1', _U, 14.0, 8.0, 0.5)]),
    'Single part': dict(W=30.0, L=30.0, topo='Device', parts=[('Q1', _Q, 15.0, 15.0, 'sw')])}
CORES = {'E 25 (small)': (25.0, 25.6, 7.5, 7.5), 'E 42 (medium)': (42.0, 42.0, 12.2, 15.0), 'E 55 (large)': (55.0, 55.0, 17.2, 21.0),
         'E 65 (very large)': (65.0, 65.6, 20.0, 27.4)}                                            # width, height, centre leg, depth
PLANARS = {'E 32 (small)': (31.8, 9.5, 6.4, 20.3, 3.2), 'E 43 (medium)': (43.2, 12.6, 8.1, 27.9, 4.1),
           'E 58 (large)': (58.4, 14.6, 8.1, 38.1, 4.1)}                                    # width, height, centre leg, depth, yoke

# ==============================================================================
# Inputs of all Kinds
# ==============================================================================
PARS = {
    'board': {
        'circuit': _p("Circuit", 'Buck converter', opts=list(CIRCUITS), help="Sets the parts and the size of the board."),
        'cu': _p("Copper thickness [µm]", 35.0, 10.0, 210.0, 35.0, simple=False, help="Thickness of the copper layers. More copper spreads the heat "
                 "better."),
        'nCu': _p("Copper layers", '4', opts=['2', '4'], help="The two inner layers of a board with four layers are full copper planes."),
        'vias': _p("Vias below the switches", 'Yes', opts=['Yes', 'No'], help="Small copper holes that carry the heat through the board."),
        'Psw': _p("Loss of one switch [W]", 1.2, 0.0, 200.0, 0.1, 'loss', help="Heat of each switch. *Power losses* calculates it from a data sheet."),
        'Prest': _p("Loss of the other parts [W]", 1.0, 0.0, 200.0, 0.1, 'loss', help="Heat of the coil, the shunt and the control chip together."),
        **_bc("below the board", 300.0, 60.0, 1500.0),
        'Ta': _TA,
        'plate': dict(_PLATE, help="Yes: the board lies on a gap pad and a metal plate. The boundary condition holds below this plate."),
        't': _p("Board thickness [mm]", 1.6, 0.4, 5.0, 0.1, simple=False, help="Thickness of the insulation of the board."),
        'pad': _p("Copper pad around a switch [mm]", 2.0, 0.0, 20.0, 0.5, simple=False, help="Width of the full copper around each switch."),
        'tPad': _p("Gap pad [mm]", 0.5, 0.05, 5.0, 0.1, 'cool', False, help="Thickness of the gap pad between the board and the plate."),
        'tPl': _p("Plate below the pad [mm]", 3.0, 0.5, 30.0, 0.5, 'cool', False, help="Thickness of the metal plate."),
        'hTop': _TOP},
    'module': {
        'n': _p("Number of dies", '4', opts=['1', '2', '4', '6'], help="Dies side by side on one substrate."),
        'die': _p("Edge of a die [mm]", 5.0, 1.0, 20.0, 0.5, help="Length of the square die. A larger die stays colder."),
        'cer': _p("Ceramic", 'Al2O3 (96 %)', opts=['Al2O3 (96 %)', 'Si3N4', 'AlN'], help="Insulating layer of the substrate. AlN conducts best."),
        'base': _p("Base plate [mm]", 3.0, 0.0, 10.0, 0.5, help="Thickness of the copper base plate. 0: the substrate lies on the cooler."),
        'Pd': _p("Loss of one die [W]", 60.0, 0.0, 2000.0, 5.0, 'loss', help="Heat of each die at the working point."),
        **_bc("below the module", 5000.0, 70.0, 184800.0),
        'Ta': dict(_TA, val=60.0),
        'plate': dict(_PLATE, help="Yes: thermal grease and an aluminium plate lie below the module. No: water touches the base plate."),
        'gap': _p("Gap between two dies [mm]", 4.0, 0.5, 30.0, 0.5, simple=False, help="Closer dies heat each other more."),
        'mat': _p("Material of the dies", 'SiC (4H)', opts=['SiC (4H)', 'Si', 'GaN'], simple=False, help="Semiconductor of the dies."),
        'att': _p("Layer below the dies", 'SAC305 solder', opts=['SAC305 solder', 'Sintered Ag'], simple=False, help="Joint between die and substrate."),
        'tim': _p("Thermal grease [mm]", 0.08, 0.01, 1.0, 0.01, 'cool', False, help="Thickness of the grease between the module and the cooler."),
        'tPl': _p("Cooler plate [mm]", 5.0, 0.5, 30.0, 0.5, 'cool', False, help="Thickness of the aluminium plate of the cooler."),
        'hTop': dict(_TOP, val=5.0)},
    'trafo': {
        'core': _p("Core", 'E 42 (medium)', opts=list(CORES), help="Two E halves of ferrite; the number is the width in mm."),
        'wire': _p("Winding", 'Winding (round wire)', opts=['Winding (round wire)', 'Winding (litz)'], simple=False, help="Litz wire has less loss at high "
                   "frequency, but conducts heat worse."),
        'pot': _p("Potted", 'No', opts=['Yes', 'No'], help="Potting fills the space around the windings and carries heat to the core."),
        'Pw': _p("Loss of the windings [W]", 3.0, 0.0, 500.0, 0.5, 'loss', help="Primary and secondary winding together."),
        'Pc': _p("Loss of the core [W]", 1.2, 0.0, 500.0, 0.5, 'loss', help="Heat of the ferrite at the working point."),
        **_bc("below the core", 300.0, 60.0, 3000.0),
        'hA': _AIR,
        'Ta': _TA,
        'bob': _p("Coil former [mm]", 1.0, 0.1, 5.0, 0.1, simple=False, help="Wall of the plastic body that holds the windings."),
        'ins': _p("Insulation between the windings [mm]", 0.3, 0.05, 5.0, 0.05, simple=False, help="Paper between primary and secondary."),
        'fill': _p("Filled part of the window [%]", 80.0, 20.0, 100.0, 5.0, simple=False, help="How much of the winding window is used.")},
    'planar': {
        'core': _p("Core", 'E 43 (medium)', opts=list(PLANARS), help="Flat ferrite core; the number is the width in mm."),
        'nL': _p("Copper layers of each winding", 4, 1, 12, 1, help="The winding is spread over these layers of the board."),
        'cu': _p("Copper thickness [µm]", 70.0, 10.0, 210.0, 35.0, simple=False, help="Thickness of each copper layer."),
        'Pw': _p("Loss of the windings [W]", 6.0, 0.0, 500.0, 0.5, 'loss', help="Primary and secondary winding together."),
        'Pc': _p("Loss of the core [W]", 2.0, 0.0, 500.0, 0.5, 'loss', help="Heat of the ferrite at the working point."),
        **_bc("below the core", 300.0, 60.0, 5500.0),
        'hA': _AIR,
        'Ta': _TA,
        'pre': _p("Insulation between two layers [mm]", 0.15, 0.05, 1.0, 0.05, simple=False, help="Glass fibre between two copper layers."),
        'gap': _p("Gap pad below the core [mm]", 0.5, 0.05, 5.0, 0.1, 'cool', False, help="Soft pad between the core and the cooled surface.")},
    'sink': {
        'n': _p("Number of devices", '2', opts=['1', '2', '3', '4'], help="Devices side by side on the base."),
        'W': _p("Width [mm]", 80.0, 20.0, 400.0, 5.0, help="Width across the fins."),
        'nF': _p("Number of fins", 10, 2, 40, 1, help="More fins give more surface, as long as the air can pass."),
        'H': _p("Height of the fins [mm]", 25.0, 2.0, 100.0, 5.0, help="Higher fins give more surface."),
        'Pd': _p("Loss of one device [W]", 10.0, 0.0, 1000.0, 1.0, 'loss', help="Heat of each device at the working point."),
        **_bc("at the fins", 25.0, 50.0, 540.0),
        'Ta': _TA,
        'hTop': dict(_TOP, val=8.0),
        'L': _p("Length [mm]", 60.0, 20.0, 400.0, 5.0, simple=False, help="Length along the fins."),
        'base': _p("Base [mm]", 5.0, 1.0, 40.0, 0.5, simple=False, help="Thickness of the base. A thick base spreads the heat to all fins."),
        'tF': _p("Thickness of a fin [mm]", 1.5, 0.3, 10.0, 0.1, simple=False, help="Thin fins leave more room for the air."),
        'tim': _p("Layer below the devices", 'Insulating foil', opts=['Insulating foil', 'Thermal grease', 'Gap pad'], group='cool',
                  simple=False, help="Material between the device and the base."),
        'tTim': _p("Thickness of this layer [mm]", 0.2, 0.02, 3.0, 0.05, 'cool', False, help="A thin layer carries the heat better.")},
    'system': {
        'W': _p("Width [mm]", 100.0, 40.0, 400.0, 5.0, help="Outer width of the housing."),
        'H': _p("Height [mm]", 25.0, 14.0, 150.0, 5.0, simple=False, help="Outer height of the housing."),
        'wall': _p("Housing", 'Al die-cast (A380)', opts=['Al die-cast (A380)', 'Steel', 'Plastic (PC-ABS)'], help="Material of the housing."),
        'fill': _p("Inside", 'Air', opts=['Air', 'Gap filler to the lid', 'Potted'], help="Gap filler joins the warm parts and the lid."),
        'Pm': _p("Loss of the main part [W]", 2.0, 0.0, 500.0, 0.5, 'loss', help="Heat of the largest part, for example the processor."),
        'Prest': _p("Loss of the other parts [W]", 1.5, 0.0, 500.0, 0.5, 'loss', help="Heat of the converter and the driver together."),
        **_bc("of the housing", 8.0, 50.0, 200.0),
        'Ta': _TA,
        'hLow': _p("h at the lower surface [W/m²K]", 5.0, 0.0, 1e5, 1.0, 'cool', False, help=H_H),
        'L': _p("Length [mm]", 80.0, 40.0, 400.0, 5.0, simple=False, help="Outer length of the housing."),
        'tw': _p("Wall [mm]", 2.0, 0.5, 10.0, 0.5, simple=False, help="Thickness of the housing."),
        'cu': _p("Copper thickness [µm]", 35.0, 10.0, 210.0, 35.0, simple=False, help="Four copper layers of this thickness.")}}


#######################################################################################################################
# Additional Functions
#######################################################################################################################
def shown(kind, par, group, simple=None):
    """Inputs of a group that have an effect: of the boundary condition only the value of the chosen kind."""
    P = PARS[kind]
    return [k for k, p in P.items() if p['group'] == group and simple in (None, p['simple']) and
            (p['when'] is None or par.get(p['when'][0], P[p['when'][0]]['val']) == p['when'][1])]


def _h(v):
    return {'type': 'h', 'h': float(v)}


def _main(p):
    """Boundary condition of the main surface from the inputs."""
    t = BCS[p['bc']]
    return {'type': t, **({t: float(p[t])} if t != '0' else {})}


def bcText(b):
    """Boundary condition in words: 'h = 300 W/m²K to 40 °C', 'constant 60 °C', 'heat flux of 500 W/m²', 'insulated'."""
    return {'h': lambda: f"h = {b['h']:,.4g} W/m²K to {b['T']:.4g} °C", 'T': lambda: f"constant {b['T']:.4g} °C",
            'q': lambda: f"heat flux of {abs(b['q']):,.6g} W/m² {'out' if b['q'] >= 0 else 'in'}", '0': lambda: "insulated"}[b['type']]()


def matProps(name):
    """k_xy, k_z (W/mK), density (kg/m³), specific heat (J/kgK) of a material."""
    if name in SPECIAL:
        return SPECIAL[name]
    k, rho, cp = MATERIALS[name][0:3]
    return k, k, rho, cp


def materials():
    """Names of all materials that a region can have."""
    return [*SPECIAL, *[m for m in MATERIALS if MATERIALS[m][3] not in ('Fluid', 'Gas') and not m.startswith('FR4')]]


def _b(name, part, x, y, z, mat, k=None, props=None):
    return dict(name=name, part=part, x=[float(v) for v in x], y=[float(v) for v in y], z=[float(v) for v in z], mat=mat, k=k, props=props)


def _mid(c, w):
    return [c - w / 2, c + w / 2]


def _cu(cov):
    """Copper layer with the coverage cov (0 … 1), filled with laminate: k_xy parallel, k_z in series."""
    a, f = MATERIALS['Cu'][0], SPECIAL['FR4']
    return cov * a + (1 - cov) * f[0], 1 / (cov / a + (1 - cov) / f[1])


def _package(out, name, c, x, y, z0):
    """Package on the height z0: solder, metal tab, die and housing. Returns the box that carries the loss."""
    out.append(_b('Solder', name, _mid(x, 0.9 * c['w']), _mid(y, 0.9 * c['l']), [z0, z0 + 0.1], 'SAC305 solder'))
    z = z0 + 0.1
    if not c['die']:
        out.append(_b(name, name, _mid(x, c['w']), _mid(y, c['l']), [z, z + c['h']], c['body']))
        return name
    out.append(_b('Package', name, _mid(x, c['w']), _mid(y, c['l']), [z, z + c['h']], c['body']))
    out.append(_b('Metal tab', name, _mid(x, 0.9 * c['w']), _mid(y, 0.9 * c['l']), [z, z + c['tab']], 'Cu'))
    out.append(_b(name, name, _mid(x, c['die']), _mid(y, c['die']), [z + c['tab'], z + c['tab'] + c['td']], 'Si'))
    return name


def _laminate(out, W, L, z, t, cu, nCu, pads, vias, x0=0.0, y0=0.0):
    """Circuit board from the height z upwards; returns the height of its top."""
    c = cu * 1e-3
    X, Y = [x0, x0 + W], [y0, y0 + L]
    n = nCu - 1
    gap = max(t - nCu * c, 0.05) / n
    vk = via_k(1.0, 0.3, 25.0)                                          # 0.3 mm holes every 1 mm, 25 µm copper
    for i in range(nCu):
        inner = 0 < i < nCu - 1
        out.append(_b('Copper planes' if inner else 'Copper tracks', 'Board', X, Y, [z, z + c], 'Cu', _cu(0.9 if inner else 0.5)))
        if i == nCu - 1:
            for (px, py) in pads:
                out.append(_b('Copper pads', 'Board', px, py, [z, z + c], 'Cu'))
        z += c
        if i < n:
            out.append(_b('Board insulation', 'Board', X, Y, [z, z + gap], 'FR4'))
            if vias:
                for (px, py) in vias:
                    out.append(_b('Vias', 'Board', px, py, [z, z + gap], 'FR4', (SPECIAL['FR4'][0], vk)))
            z += gap
    return z


def circuitParts(par):
    """Parts of the chosen circuit: [{name, pack, x, y, P}] (mm, W)."""
    c = CIRCUITS[par['circuit']]
    return [dict(name=n, pack=k, x=x, y=y, P=float(par['Psw']) if r == 'sw' else float(par['Prest']) * r) for n, k, x, y, r in c['parts']]


#######################################################################################################################
# Kinds
#######################################################################################################################
def _board(p, parts):
    c = CIRCUITS[p['circuit']]
    W, L, out, z = c['W'], c['L'], [], 0.0
    parts = parts or circuitParts(p)
    if p['plate'] == 'Yes':
        out += [_b('Plate', 'Cooler', [0, W], [0, L], [0, p['tPl']], 'Al alloy (6063)'),
                _b('Gap pad', 'Cooler', [0, W], [0, L], [p['tPl'], p['tPl'] + p['tPad']], 'Gap pad')]
        z = p['tPl'] + p['tPad']
    sw = [q for q in parts if PACKS[q['pack']]['die'] and q['pack'] != _U]
    clip = lambda r, e: [max(r[0], 0.0), min(r[1], e)]
    pads = [(clip(_mid(q['x'], PACKS[q['pack']]['w'] + 2 * p['pad']), W), clip(_mid(q['y'], PACKS[q['pack']]['l'] + 2 * p['pad']), L)) for q in sw]
    vias = [(_mid(q['x'], 0.9 * PACKS[q['pack']]['w']), _mid(q['y'], 0.9 * PACKS[q['pack']]['l'])) for q in sw] if p['vias'] == 'Yes' else []
    z = _laminate(out, W, L, z, p['t'], p['cu'], int(p['nCu']), pads, vias)
    src = []
    for q in parts:
        box = _package(out, q['name'], PACKS[q['pack']], q['x'], q['y'], z)
        if q['P'] > 0 or q['pack'] != _C:
            src.append(dict(name=q['name'], boxes=[box], P=float(q['P']), Tmax=PACKS[q['pack']]['Tmax'], text=q['pack']))
    return out, src, {'bottom': _main(p), 'top': _h(p['hTop']), 'sides': {'type': '0'}}


def _module(p, parts):
    n, d, g = int(p['n']), p['die'], p['gap']
    nx, ny = {1: (1, 1), 2: (2, 1), 4: (2, 2), 6: (3, 2)}[n]
    ws, ls = nx * d + (nx + 1) * g + 4, ny * d + (ny + 1) * g + 4                                     # substrate
    m = 5.0 if p['base'] > 0 else 2.0
    W, L, z, out = ws + 2 * m, ls + 2 * m, 0.0, []

    def layer(name, part, t, mat, x, y):
        nonlocal z
        if t > 0:
            out.append(_b(name, part, x, y, [z, z + t], mat))
            z += t
    F, D = ([0, W], [0, L]), (_mid(W / 2, ws), _mid(L / 2, ls))
    if p['plate'] == 'Yes':
        layer('Cooler plate', 'Cooler', p['tPl'], 'Al alloy (6063)', *F)
        layer('Thermal grease', 'Cooler', p['tim'], 'Thermal grease', *(F if p['base'] > 0 else D))
    if p['base'] > 0:
        layer('Base plate', 'Module', p['base'], 'Cu', *F)
        layer('Solder below the substrate', 'Module', 0.2, 'SAC305 solder', *D)
    layer('Lower copper', 'Substrate', 0.3, 'Cu', *D)
    layer('Ceramic', 'Substrate', {'Al2O3 (96 %)': 0.38, 'Si3N4': 0.32, 'AlN': 0.63}.get(p['cer'], 0.38), p['cer'], *D)
    layer('Upper copper', 'Substrate', 0.3, 'Cu', _mid(W / 2, ws - 2), _mid(L / 2, ls - 2))
    src = []
    for i in range(n):
        x, y = W / 2 + (i % nx - (nx - 1) / 2) * (d + g), L / 2 + ((ny - 1) / 2 - i // nx) * (d + g)
        out += [_b('Layer below the dies', f"T{i + 1}", _mid(x, d), _mid(y, d), [z, z + 0.05], p['att']),
                _b(f"T{i + 1}", f"T{i + 1}", _mid(x, d), _mid(y, d), [z + 0.05, z + 0.25], p['mat'])]
        src.append(dict(name=f"T{i + 1}", boxes=[f"T{i + 1}"], P=float(p['Pd']), Tmax=150.0 if p['mat'] != 'SiC (4H)' else 175.0, text="Die"))
    return out, src, {'bottom': _main(p), 'top': _h(p['hTop']), 'sides': {'type': '0'}}


def _ring(name, x, y, ri, ro, z, mat, **kw):
    """Outer body of a ring around the leg x, y; the inner body follows as the next smaller ring."""
    return _b(name, name, [x[0] - ro, x[1] + ro], [y[0] - ro, y[1] + ro], z, mat, **kw)


def _trafo(p, parts):
    W, H, c, D = CORES[p['core']]
    leg, yoke = c / 2, c / 2
    win = (W - c - 2 * leg) / 2                                         # width of the window
    tb, ti = min(p['bob'], 0.25 * win), min(p['ins'], 0.15 * win)
    w = max(p['fill'] / 100 * win - tb - ti, 0.2 * win) / 2             # width of one winding
    R = tb + ti + 2 * w
    R = min(R, win)
    w = (R - tb - ti) / 2
    y, x, zw = [R, R + D], [W / 2 - c / 2, W / 2 + c / 2], [yoke, H - yoke]
    zi = [zw[0] + tb, zw[1] - tb]
    fill = 'Potting (epoxy, filled)' if p['pot'] == 'Yes' else None
    out = [_b('Core', 'Core', [0, W], y, [0, H], 'Ferrite (MnZn)')]
    if fill:
        out.append(_b('Potting', 'Potting', [0, W], [0, D + 2 * R], [0, H], fill))
        out.append(_b('Core', 'Core', [0, W], y, [0, H], 'Ferrite (MnZn)'))
    for a in ([leg, leg + win], [W - leg - win, W - leg]):
        out.append(_b('window', 'Potting', a, y, zw, None) if not fill else _b('Potting', 'Potting', a, y, zw, fill))
    out += [_ring('Coil former', x, y, 0, tb, zw, 'Coil former (PBT)'),
            _ring('Secondary', x, y, 0, R, zi, p['wire']), _ring('Insulation', x, y, 0, tb + w + ti, zi, 'Aramid paper (Nomex)'),
            _ring('Primary', x, y, 0, tb + w, zi, p['wire']), _ring('Coil former', x, y, 0, tb, zw, 'Coil former (PBT)'),
            _b('Core', 'Core', x, y, [0, H], 'Ferrite (MnZn)')]
    src = [dict(name='Primary', boxes=['Primary'], P=p['Pw'] / 2, Tmax=130.0, text="Winding"),
           dict(name='Secondary', boxes=['Secondary'], P=p['Pw'] / 2, Tmax=130.0, text="Winding"),
           dict(name='Core', boxes=['Core'], P=float(p['Pc']), Tmax=120.0, text="Ferrite")]
    h = _h(p['hA'])
    return out, src, {'bottom': _main(p), 'top': h, 'sides': dict(h), 'window': _h(0.6 * p['hA']), 'open': dict(h)}


def _planar(p, parts):
    W, H, c, D, yoke = PLANARS[p['core']]
    leg, cu, n = c / 2, p['cu'] * 1e-3, int(p['nL'])
    win = (W - c - 2 * leg) / 2
    hw = H - 2 * yoke
    t = n * cu + (n + 1) * p['pre']                                     # height of one winding
    if 2 * t > 0.96 * hw:
        raise ValueError(f"The windings need {2 * t:.2g} mm, but the window is only {hw:.2g} mm high. Use fewer or thinner layers.")
    R, g = 0.94 * win, p['gap']
    y, x = [R, R + D], [W / 2 - c / 2, W / 2 + c / 2]
    f, a = n * cu / t, MATERIALS['Cu'][0]
    k = (0.8 * f * a + (1 - 0.8 * f) * 0.8, 1 / (f / a + (1 - f) / 0.3))   # 80 % of each layer is copper
    pr = (f * 8960 + (1 - f) * 1850, (f * 8960 * 385 + (1 - f) * 1850 * 1100) / (f * 8960 + (1 - f) * 1850))
    z1 = g + yoke + (hw - 2 * t) / 2
    out = [_b('Gap pad', 'Cooler', [0, W], y, [0, g], 'Gap pad'), _b('Core', 'Core', [0, W], y, [g, g + H], 'Ferrite (MnZn)')]
    for a_ in ([leg, leg + win], [W - leg - win, W - leg]):
        out.append(_b('window', 'Core', a_, y, [g + yoke, g + H - yoke], None))
    out += [_b('Spacer', 'Core', [x[0] - 0.7 * win, x[1] + 0.7 * win], y, [g + yoke, z1], 'Gap filler (dispensed)'),
            _ring('Secondary', x, y, 0, R, [z1, z1 + t], 'Cu', k=k, props=pr), _ring('Primary', x, y, 0, R, [z1 + t, z1 + 2 * t], 'Cu', k=k, props=pr),
            _b('window', 'Core', [x[0] - 0.05 * win, x[1] + 0.05 * win], [y[0] - 0.05 * win, y[1] + 0.05 * win], [z1, z1 + 2 * t], None),
            _b('Core', 'Core', x, y, [g, g + H], 'Ferrite (MnZn)')]
    src = [dict(name='Primary', boxes=['Primary'], P=p['Pw'] / 2, Tmax=130.0, text="Winding"),
           dict(name='Secondary', boxes=['Secondary'], P=p['Pw'] / 2, Tmax=130.0, text="Winding"),
           dict(name='Core', boxes=['Core'], P=float(p['Pc']), Tmax=120.0, text="Ferrite")]
    h = _h(p['hA'])
    return out, src, {'bottom': _main(p), 'top': h, 'sides': dict(h), 'window': _h(0.6 * p['hA']), 'open': dict(h)}


def _sink(p, parts):
    W, L, H, n = p['W'], p['L'], p['H'], int(p['n'])
    nF, tF = int(p['nF']), p['tF']
    w, l = 16.0, 20.0
    if n * w > 0.98 * W or l > L:
        raise ValueError(f"{n} devices need {n * w:.0f} mm × {l:.0f} mm. Make the heat sink larger or use fewer devices.")
    if nF * tF > 0.8 * W:
        raise ValueError(f"{nF} fins of {tF:g} mm leave no room for the air. Use fewer or thinner fins.")
    z = H + p['base']
    out = [_b('fins', 'Heat sink', [0, W], [0, L], [0, H], None)]
    for i in range(nF):
        a = i * (W - tF) / (nF - 1)
        out.append(_b('Fins', 'Heat sink', [a, a + tF], [0, L], [0, H], 'Al alloy (6063)'))
    out.append(_b('Base', 'Heat sink', [0, W], [0, L], [H, z], 'Al alloy (6063)'))
    src = []
    for i in range(n):
        x, y, nm = W * (i + 0.5) / n, L / 2, f"Q{i + 1}"
        out += [_b('Layer below the devices', nm, _mid(x, w), _mid(y, l), [z, z + p['tTim']], p['tim']),
                _b('Package', nm, _mid(x, w), _mid(y, l), [z + p['tTim'], z + p['tTim'] + 5], 'Mold compound (EMC)'),
                _b('Metal tab', nm, _mid(x, 14), _mid(y, 17), [z + p['tTim'], z + p['tTim'] + 2], 'Cu'),
                _b(nm, nm, _mid(x, 5), _mid(y, 5), [z + p['tTim'] + 2, z + p['tTim'] + 2.3], 'Si')]
        src.append(dict(name=nm, boxes=[nm], P=float(p['Pd']), Tmax=150.0, text="TO-247 package"))
    b = _main(p)
    return out, src, {'fins': b, 'bottom': dict(b), 'top': _h(p['hTop']), 'sides': dict(b)}


def _system(p, parts):
    W, L, H, tw = p['W'], p['L'], p['H'], p['tw']
    g, t = 5.0, 1.6                                                      # standoffs and board (mm)
    fill = {'Potted': 'Potting (epoxy, filled)'}.get(p['fill'], 'Closed air gap')
    if H - 2 * tw < g + t + 4.5:
        raise ValueError(f"The board and its parts need {g + t + 4.5 + 2 * tw:.0f} mm. Make the housing higher.")
    out = [_b('Housing', 'Housing', [0, W], [0, L], [0, H], p['wall']),
           _b('Filling', 'Filling', [tw, W - tw], [tw, L - tw], [tw, H - tw], fill)]
    m = tw + 3.0
    for x in (m + 2, W - m - 2):
        for y in (m + 2, L - m - 2):
            out.append(_b('Standoffs', 'Housing', _mid(x, 4), _mid(y, 4), [tw, tw + g], 'Steel'))
    parts = parts or [dict(name='U1', w=14.0, l=14.0, h=2.0, x=0.42, y=0.55, P=float(p['Pm'])),
                      dict(name='U2', w=7.0, l=7.0, h=1.5, x=0.74, y=0.68, P=0.6 * p['Prest']),
                      dict(name='U3', w=6.0, l=6.0, h=1.5, x=0.74, y=0.32, P=0.4 * p['Prest'])]
    z = _laminate(out, W - 2 * m, L - 2 * m, tw + g, t, p['cu'], 4, [], [], m, m)
    src = []
    for q in parts:
        x, y = q['x'] * W, q['y'] * L
        out += [_b('Solder balls', q['name'], _mid(x, q['w']), _mid(y, q['l']), [z, z + 0.3], 'SnPb solder', (1.0, 8.0)),
                _b('Package', q['name'], _mid(x, q['w']), _mid(y, q['l']), [z + 0.3, z + 0.3 + q['h']], 'Mold compound (EMC)'),
                _b(q['name'], q['name'], _mid(x, 0.6 * q['w']), _mid(y, 0.6 * q['l']), [z + 0.6, z + 0.9], 'Si')]
        if p['fill'] == 'Gap filler to the lid':
            out.append(_b('Gap filler', 'Filling', _mid(x, q['w']), _mid(y, q['l']), [z + 0.3 + q['h'], H - tw], 'Gap filler (dispensed)'))
        src.append(dict(name=q['name'], boxes=[q['name']], P=float(q['P']), Tmax=105.0 if q['name'] == 'U1' else 125.0,
                        text={'U1': "Main part", 'U2': "Converter", 'U3': "Driver"}.get(q['name'], "Part")))
    b = _main(p)
    return out, src, {'bottom': _h(p['hLow']), 'top': b, 'sides': dict(b)}


BUILD = {'board': _board, 'module': _module, 'trafo': _trafo, 'planar': _planar, 'sink': _sink, 'system': _system}
FACES = {'bottom': "Lower surface", 'top': "Upper surface", 'sides': "Side surfaces", 'fins': "Fins", 'window': "Inside the core window",
         'open': "All other surfaces"}
MAIN = {'sink': ('fins', "Fins"), 'system': ('top', "Outer surfaces")}    # main surface and its name; all others: lower surface


#######################################################################################################################
# Main Functions
#######################################################################################################################
def defaults(kind):
    """New design of a kind with the standard values."""
    return {'kind': kind, 'par': {k: d['val'] for k, d in PARS[kind].items()}, 'parts': None, 'mat': {}, 'P': {}, 'bc': {}, 'lim': {}}


def geometry(design):
    """
    3D body of a design. Changes of the Expert view: 'parts' (own list of parts of a board), 'mat' {region: material},
    'P' {source: W}, 'lim' {source: °C}, 'bc' {surface: boundary condition}.
    Boundary conditions {surface: dict}: 'type' 'h' (heat transfer coefficient, 'h' in W/m²K, 'T' coolant in °C), 'T' (constant
    temperature, 'T' in °C), 'q' (heat flux, 'q' in W/m², positive out of the model) or '0' (insulated).
    """
    kind = design['kind']
    par = {**{k: d['val'] for k, d in PARS[kind].items()}, **design.get('par', {})}
    boxes, src, bc = BUILD[kind](par, copy.deepcopy(design.get('parts')))
    for b in boxes:
        m = (design.get('mat') or {}).get(b['name'])
        if m and b['mat'] is not None and m != b['mat']:
            b.update(mat=m, k=None, props=None)
    for s in src:
        s['Tmax'] = float((design.get('lim') or {}).get(s['name'], s['Tmax']))
        s['P'] = float((design.get('P') or {}).get(s['name'], s['P']))
    bc.setdefault('open', dict(bc['top']))
    bc.update({k: dict(v) for k, v in (design.get('bc') or {}).items() if k in bc})
    for k, b in bc.items():
        if b['type'] == 'h':
            b.setdefault('T', float(par['Ta']))
            bc[k] = b if b['h'] > 0 else {'type': '0'}
    return {'kind': kind, 'boxes': boxes, 'src': src, 'bc': bc, 'main': MAIN.get(kind, ('bottom', FACES['bottom'])), 'Ta': float(par['Ta'])}


def upgrade(design):
    """Design of an older file: the names of a cooling become a heat transfer coefficient."""
    d = copy.deepcopy(design)
    p, kind = d.get('par', {}), d.get('kind')
    cool = {'Still air': 10.0, 'Air from a fan': 40.0, 'Metal housing': 300.0, 'Water-cooled plate': 5000.0, 'Direct water cooling': 12000.0}
    air = {'Still air': 8.0, 'Weak fan': 25.0, 'Strong fan': 60.0}
    if 'cool' in p:
        w = p.pop('cool')
        p['h'] = cool[w]
        if kind in ('board', 'module'):
            p['plate'] = 'No' if w == 'Direct water cooling' or (kind == 'board' and w in list(cool)[:2]) else 'Yes'
    if 'air' in p:
        h = air[p.pop('air')]
        p.update({'h': h} if kind in ('sink', 'system') else {'hA': h})
        if kind == 'system':
            p['hLow'] = 0.6 * h
    if d.pop('cool', None) and not d.get('bc'):
        d['bc'] = {k: _h(v) for k, v in design['cool'].items()}
    return d


def levers(design):
    """Changes that can lower the temperature: [(what to do, {input: new value})]; only changes that are possible."""
    kind, p, out = design['kind'], {**{k: d['val'] for k, d in PARS[design['kind']].items()}, **design['par']}, []

    def up(k, opts, text):
        o = list(opts)
        i = o.index(p[k]) if p[k] in o else len(o)
        if i + 1 < len(o):
            out.append((text.format(o[i + 1]), {k: o[i + 1]}))

    def bound(where, steps=HS):
        """Next step of the main boundary condition; a given heat flux stays as it is."""
        t = BCS[p['bc']]
        v = next((x for x in steps if x > 1.2 * p['h']), None)
        if t == 'h' and v:
            out.append((f"Raise the heat transfer {where} to {v:,.0f} W/m²K", {'h': v}))
        elif t == 'T':
            out.append((f"Cool the surface {where} to {p['T'] - 10:.4g} °C", {'T': p['T'] - 10}))

    def air():
        v = next((x for x in HAIR if x > 1.2 * p['hA']), None)
        if v:
            out.append((f"Raise h of the air to {v:.0f} W/m²K", {'hA': v}))
    if kind == 'board':
        if p['vias'] == 'No':
            out.append(("Add vias below the switches", {'vias': 'Yes'}))
        if p['nCu'] == '2':
            out.append(("Use a board with four copper layers", {'nCu': '4'}))
        if p['cu'] < 105:
            out.append((f"Use {2 * p['cu']:.0f} µm copper", {'cu': 2 * p['cu']}))
        bound("below the board")
        if p['plate'] == 'Yes' and p['tPad'] > 0.25:
            out.append((f"Use a gap pad of {p['tPad'] / 2:.2g} mm", {'tPad': p['tPad'] / 2}))
    elif kind == 'module':
        if p['cer'] != 'AlN':
            out.append(("Use the ceramic AlN", {'cer': 'AlN'}))
        out.append((f"Use larger dies: {1.25 * p['die']:.3g} mm", {'die': 1.25 * p['die']}))
        bound("below the module")
        if p['plate'] == 'Yes' and p['tim'] > 0.04:
            out.append((f"Apply the grease thinner: {p['tim'] / 2:.2g} mm", {'tim': p['tim'] / 2}))
    elif kind in ('trafo', 'planar'):
        if kind == 'trafo' and p['pot'] == 'No':
            out.append(("Pot the transformer", {'pot': 'Yes'}))
        air()
        up('core', CORES if kind == 'trafo' else PLANARS, "Use the larger core {}")
        bound("below the core")
    elif kind == 'sink':
        bound("at the fins", HAIR)
        out.append((f"Use fins of {1.5 * p['H']:.3g} mm", {'H': 1.5 * p['H']}))
        if p['tim'] != 'Thermal grease':
            out.append(("Use thermal grease below the devices", {'tim': 'Thermal grease', 'tTim': 0.08}))
        out.append((f"Use a base of {2 * p['base']:.3g} mm", {'base': 2 * p['base']}))
    else:
        if p['fill'] != 'Gap filler to the lid':
            out.append(("Join the warm parts and the lid with gap filler", {'fill': 'Gap filler to the lid'}))
        if p['wall'] != 'Al die-cast (A380)':
            out.append(("Use a housing of aluminium", {'wall': 'Al die-cast (A380)'}))
        bound("around the housing", HAIR)
        out.append((f"Use a wider housing: {1.3 * p['W']:.3g} mm", {'W': 1.3 * p['W']}))
    return [(t[0].upper() + t[1:], c) for t, c in out]


def circuitLoss(circuit, dev, op, T=80.0):
    """Loss of every switch of a circuit (W) from the data of a switch and its working point (lossCalc)."""
    from src.py.tools.lossCalc import lossCalc
    c = CIRCUITS[circuit]
    names = [q[0] for q in c['parts'] if q[4] == 'sw']
    r = lossCalc(dev, c['topo'], op, T_hs=T)
    P = [float(sum(v.values())) for v in r['pos'].values()]
    return {n: P[min(i % 2, len(P) - 1)] for i, n in enumerate(names)}


#######################################################################################################################
# References
#######################################################################################################################
# [1] F. P. Incropera et al., Fundamentals of Heat and Mass Transfer, 6th ed., Wiley, 2007.
# [2] A. Wintrich et al., Application Manual Power Semiconductors, 2nd ed., ISLE, 2015.
