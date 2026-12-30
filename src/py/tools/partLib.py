#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         partLib.py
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
Part library: one JSON file per part in data/library/<kind>/. The tools, the board designer and the page Library read
all their parts from here. Own parts are stored in data/library/own/<kind>/ and replace a part with the same name.

    {"kind": "switch", "name": "...", "group": "IGBT", "order": 1, "quality": "datasheet", "text": "one line",
     "source": {"Maker": "...", "Datasheet": "https://...", "From": "...", "Licence": "...", "Notes": "..."},
     "values": {"V_rated": {"value": 1200, "unit": "V", "meaning": "Largest ...", "source": "datasheet"}, ...}}

Kinds:      switch (transistors and diodes), chip (dies of the board designer), module (packages with all layers), pcb
            (boards), transformer (winding and core), cooling (heat transfer and layers below a board), material
Quality:    where the values come from, see QUALITY; every value has its own source as well
Functions:  1) load(kind):          all parts of a kind, {name: part}
            2) flat(part):          only the values, {key: value}
            3) save(part):          writes an own part and returns the file
            4) problems(part):      what is wrong or missing in a part
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# External
# ==============================================================================
import copy
import glob
import json
import os
import re

#######################################################################################################################
# Settings
#######################################################################################################################
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
FOLDER = os.path.join(ROOT, 'data', 'library')
OWN = os.path.join(FOLDER, 'own')
KINDS = {'switch': "Switches and diodes", 'module': "Packages and modules", 'pcb': "Boards",
         'transformer': "Transformers", 'chip': "Chips", 'cooling': "Cooling", 'material': "Materials"}
QUALITY = {'datasheet': "Values of the maker.", 'typical': "Typical values from the literature. Check them for your part.",
           'estimate': "Some values are estimates. Check them before you use the part.",
           'example': "Example values without a real part behind them."}

# key: (unit, meaning) of all values; one meaning per key, the files repeat it so that each file can be read on its own
_L = "Layers with material, thickness t, width w, length l, spreading angle and material values."
VALUES = {
    'switch': {
        'type': ('', "Loss model: IGBT = threshold voltage and resistance, MOSFET = resistance, Diode = diode only."),
        'package': ('', "Housing of the part."),
        'V_rated': ('V', "Largest voltage that the switch can block."),
        'I_rated': ('A', "Largest continuous current."),
        'T_max': ('°C', "Highest permitted junction temperature."),
        'V0': ('V', "Threshold voltage of the IGBT at T_ref."),
        'r': ('Ω', "Resistance of the IGBT at T_ref."),
        'dV0': ('V/K', "Change of V0 for each kelvin. Negative: V0 falls when the chip gets hotter."),
        'dr': ('Ω/K', "Change of r for each kelvin."),
        'VF0': ('V', "Threshold voltage of the diode at T_ref."),
        'rF': ('Ω', "Resistance of the diode at T_ref."),
        'dVF0': ('V/K', "Change of VF0 for each kelvin."),
        'drF': ('Ω/K', "Change of rF for each kelvin."),
        'R25': ('Ω', "On-resistance of the MOSFET at 25 °C."),
        'kR': ('-', "Exponent of the on-resistance over temperature. Larger: more loss in a hot chip."),
        'VSD': ('V', "Voltage in reverse direction during the dead time."),
        't_dead': ('s', "Dead time for each switching event."),
        'Eon': ('J', "Turn-on energy at V_ref, I_ref and T_ref."),
        'Eoff': ('J', "Turn-off energy at V_ref, I_ref and T_ref."),
        'Erec': ('J', "Recovery energy of the diode at V_ref, I_ref and T_ref."),
        'V_ref': ('V', "Test voltage of the switching energies."),
        'I_ref': ('A', "Test current of the switching energies."),
        'T_ref': ('°C', "Temperature that belongs to the loss values."),
        'Kv': ('-', "Exponent of Eon and Eoff over the voltage."),
        'Ki': ('-', "Exponent of Eon and Eoff over the current."),
        'Kv_rec': ('-', "Exponent of Erec over the voltage."),
        'Ki_rec': ('-', "Exponent of Erec over the current."),
        'TcE': ('1/K', "Relative change of the switching energies for each kelvin."),
        'Rth_jh': ('K/W', "Thermal resistance from the junction to the heat sink, for one switch."),
        'Z_T': ('K/W, s', "Foster network of the transistor (or diode): resistances R and time constants tau."),
        'Z_D': ('K/W, s', "Foster network of the diode in the same housing: resistances R and time constants tau."),
        'Z_to': ('', "Where the Foster networks end: case or ambient."),
        'R_ca': ('K/W', "Thermal resistance from the case to the coolant."),
        'C_ca': ('Ws/K', "Heat capacity that belongs to R_ca."),
        'C_iss': ('F', "Input capacitance."), 'C_oss': ('F', "Output capacitance."),
        'C_rss': ('F', "Capacitance between gate and drain."), 'Q_g': ('C', "Gate charge."),
        'Q_rr': ('C', "Recovery charge of the diode."), 'Q_oss': ('C', "Charge of the output capacitance."),
        'R_g': ('Ω', "Gate resistor of the test."), 'V_g': ('V', "Gate voltage of the test."),
        'curve_on': ('A, °C, V', "Forward voltage V over the current I (rows) and the temperature T (columns)."),
        'curve_diode': ('A, °C, V', "Diode voltage V over the current I (rows) and the temperature T (columns)."),
        'curve_Eon': ('A, °C, J', "Turn-on energy E over the current I (rows) and the temperature T (columns)."),
        'curve_Eoff': ('A, °C, J', "Turn-off energy E over the current I (rows) and the temperature T (columns)."),
        'curve_Erec': ('A, °C, J', "Recovery energy E over the current I (rows) and the temperature T (columns).")},
    'module': {
        'picture': ('', "Picture that the page Thermal stack shows."),
        'chip': ('mm, mm²', "Chip: material, thickness t and area A. The heat enters at its top."),
        'inner': ('mm, W/(m K)', "Inside the housing, from the chip to the case. " + _L),
        'outer': ('mm, W/(m K)', "Outside the housing, from the case to the coolant. " + _L),
        'h': ('W/(m² K)', "Heat transfer coefficient at the last layer. Larger: colder chip."),
        'extra': ('K/W, mm²', "Extra heat paths: R_jtop to the top of the housing, R_jpins to the pins."),
        'second': ('mm, W/(m K)', "Second cooled side: its layers and its heat transfer coefficient."),
        'T_max': ('°C', "Highest permitted junction temperature.")},
    'pcb': {
        'layers': ('mm, %', "Layers from top to bottom: material mat, thickness t, copper coverage cov."),
        'stack': ('mm, W/(m K)', "Layers of the board under one package. " + _L)},
    'transformer': {
        'P_nom': ('W', "Typical losses in full operation, winding and core together."),
        'share': ('-', "Part of the losses in the winding at full operation."),
        'R_hs': ('K/W', "Thermal resistance from the hottest spot to the coolant for each kind of cooling."),
        'split': ('-', "Ratio of the paths core to coolant, winding to coolant and winding to core."),
        'm_core': ('kg', "Mass of the core."), 'm_cu': ('kg', "Mass of the copper."),
        'cp_core': ('J/(kg K)', "Specific heat capacity of the core."),
        'cp_cu': ('J/(kg K)', "Specific heat capacity of the winding."),
        'V_core': ('m³', "Effective volume of the core."),
        'T_max': ('°C', "Highest permitted temperature of the hottest spot."),
        'f': ('Hz', "Usual operating frequency.")},
    'chip': {
        'mat': ('', "Material of the die."), 't': ('mm', "Thickness of the die."), 'w': ('mm', "Width of the die."),
        'l': ('mm', "Length of the die."), 'attach': ('', "Material between the die and the board."),
        't_att': ('mm', "Thickness of the layer between the die and the board."), 'P': ('W', "Typical loss."),
        'Tjmax': ('°C', "Highest permitted junction temperature."),
        'alpha': ('1/K', "Relative change of the loss for each kelvin.")},
    'cooling': {
        'h': ('W/(m² K)', "Heat transfer coefficient at the cooled surface. Larger: colder part."),
        'range': ('W/(m² K)', "Usual range of the heat transfer coefficient."),
        'layers': ('mm', "Layers below the board from top to bottom: material mat and thickness t.")},
    'material': {
        'k': ('W/(m K)', "Thermal conductivity. Larger: the heat passes more easily."),
        'rho': ('kg/m³', "Density."), 'cp': ('J/(kg K)', "Specific heat capacity.")}}
NEED = {'switch': ['type', 'V_rated', 'I_rated'], 'module': ['chip', 'inner', 'outer', 'h'], 'pcb': [], 'cooling': [],
        'transformer': ['R_hs', 'split', 'm_core', 'm_cu', 'cp_core', 'cp_cu', 'share', 'P_nom'],
        'chip': ['mat', 't', 'w', 'l', 'attach', 't_att', 'P', 'Tjmax'], 'material': ['k', 'rho', 'cp']}
_CACHE = {}
_LISTS = []                                                             # (dict, function): lists of the tools that follow changes


#######################################################################################################################
# Functions
#######################################################################################################################
def slug(name):
    """File name of a part."""
    s = name.translate(str.maketrans({'₀': '0', '₂': '2', '₃': '3', '₄': '4', 'µ': 'u', 'Ω': 'Ohm', '²': '2'}))
    return re.sub(r'[^A-Za-z0-9]+', '_', s).strip('_') or 'part'


def _read(folder, own):
    out = []
    for f in sorted(glob.glob(os.path.join(folder, '*.json'))):
        try:
            with open(f, 'r', encoding='utf-8') as h:
                p = json.load(h)
            bad = problems(p)
        except (OSError, ValueError) as e:
            p, bad = None, [str(e)]
        if bad:
            print(f"WARN: part {os.path.relpath(f, ROOT)} skipped: {'; '.join(bad)}")
            continue
        p['own'], p['file'] = own, os.path.relpath(f, ROOT).replace(os.sep, '/')
        out.append(p)
    return out


def load(kind, fresh=False):
    """All parts of a kind in their order, own parts last: {name: part}."""
    if fresh or kind not in _CACHE:
        P = _read(os.path.join(FOLDER, kind), False) + _read(os.path.join(OWN, kind), True)
        P.sort(key=lambda p: (p['own'], p.get('order', 1e9), p['name']))
        _CACHE[kind] = {p['name']: p for p in P}
    return _CACHE[kind]


def flat(part):
    """Values of a part without unit, meaning and source."""
    return {k: copy.deepcopy(v['value']) for k, v in part['values'].items()}


def value(kind, key, val, source):
    """One entry of 'values' with the unit and the meaning of the list VALUES."""
    unit, meaning = VALUES[kind][key]
    return {'value': val, 'unit': unit, 'meaning': meaning, 'source': source}


def problems(part):
    """What is wrong or missing in a part (list of sentences)."""
    if not isinstance(part, dict) or part.get('kind') not in KINDS:
        return [f"the kind must be one of {', '.join(KINDS)}"]
    out = [f"'{k}' is missing" for k in ('name', 'group', 'quality', 'text', 'source', 'values') if not part.get(k)]
    if part.get('quality') and part['quality'] not in QUALITY:
        out.append(f"the quality must be one of {', '.join(QUALITY)}")
    V = part.get('values') or {}
    out += [f"the value '{k}' is missing" for k in NEED[part['kind']] if k not in V]
    if part['kind'] == 'pcb' and not {'layers', 'stack'} & set(V):
        out.append("the layers are missing")
    if part['kind'] == 'cooling' and not {'layers', 'h'} & set(V):
        out.append("h or the layers are missing")
    for k, v in V.items():
        if k not in VALUES[part['kind']]:
            out.append(f"the value '{k}' is not known")
        elif not isinstance(v, dict) or any(x not in v for x in ('value', 'unit', 'meaning', 'source')):
            out.append(f"the value '{k}' needs value, unit, meaning and source")
    return out


def _text(o, ind=0):
    """JSON text with short entries on one line."""
    one = json.dumps(o, ensure_ascii=False)
    if not isinstance(o, (dict, list)) or len(one) + ind <= 118:
        return one
    pad = ' ' * (ind + 2)
    if isinstance(o, list):
        return '[\n' + ',\n'.join(pad + _text(v, ind + 2) for v in o) + '\n' + ' ' * ind + ']'
    return '{\n' + ',\n'.join(f"{pad}{json.dumps(k, ensure_ascii=False)}: {_text(v, ind + 2)}"
                             for k, v in o.items()) + '\n' + ' ' * ind + '}'


def follow(fun):
    """List of a tool that is read from the library now and again after each saved or deleted part."""
    d = fun()
    _LISTS.append((d, fun))
    return d


def _changed(kind):
    _CACHE.pop(kind, None)
    for d, fun in _LISTS:
        new = fun()
        d.clear()
        d.update(new)


def save(part, folder=None):
    """Writes a part (own part if no folder is given); returns the file name."""
    p = {k: copy.deepcopy(v) for k, v in part.items() if k not in ('own', 'file')}
    bad = problems(p)
    if bad:
        raise ValueError('; '.join(bad))
    folder = folder or os.path.join(OWN, p['kind'])
    os.makedirs(folder, exist_ok=True)
    f, n = os.path.join(folder, slug(p['name']) + '.json'), 1
    while os.path.isfile(f) and json.load(open(f, encoding='utf-8')).get('name') != p['name']:       # other part, same file
        n += 1
        f = os.path.join(folder, f"{slug(p['name'])}_{n}.json")
    with open(f, 'w', encoding='utf-8', newline='\n') as h:
        h.write(_text(p) + '\n')
    _changed(p['kind'])
    return f


def remove(part):
    """Deletes the file of an own part."""
    if not part.get('own'):
        raise ValueError("Only own parts can be deleted.")
    os.remove(os.path.join(ROOT, part['file']))
    _changed(part['kind'])


#######################################################################################################################
# Lists for the tools
#######################################################################################################################
def materials():
    """{name: (k, rho, cp, group, note)}"""
    return {n: (*[flat(p)[k] for k in ('k', 'rho', 'cp')], p['group'], p['text']) for n, p in load('material').items()}


def packages():
    """{name: dict(kind, note, chip, inner, outer, h, extra[, second])}"""
    out = {}
    for n, p in load('module').items():
        v = flat(p)
        out[n] = {'kind': v.get('picture', 'smd'), 'note': p['text'], 'chip': v['chip'], 'inner': v['inner'],
                  'outer': v['outer'], 'h': v['h'], 'extra': v.get('extra', {}),
                  **({'second': v['second']} if 'second' in v else {})}
    return out


def boards(key):
    """{name: layers}; key 'layers' for the board designer, 'stack' for the board under one package."""
    return {n: flat(p)[key] for n, p in load('pcb').items() if key in p['values']}


def coolings(key='h'):
    """{name: h}, {name: usual range} or {name: layers below the board}"""
    return {n: flat(p)[key] for n, p in load('cooling').items() if key in p['values']}


def devices():
    """{name: loss values, src: where they come from} of all transistors with a complete loss model."""
    out = {}
    for n, p in load('switch').items():
        v = flat(p)
        if v['type'] in ('IGBT', 'MOSFET') and 'Eon' in v:
            keys = [k for k in VALUES['switch'] if k in v and not isinstance(v[k], (dict, list))]
            out[n] = {'tech': p['group'], **{k: 0.0 for k in ('V0', 'r', 'dV0', 'dr', 'VF0', 'rF', 'dVF0', 'drF', 'R25',
                                                             'kR', 'VSD')}, **{k: v[k] for k in keys}, 'src': p['text']}
    return out


def chips():
    """{name: dict(mat, t, w, l, attach, t_att, P, Tjmax, alpha, note)}"""
    return {n: {**flat(p), 'note': p['text']} for n, p in load('chip').items()}


#######################################################################################################################
# References
#######################################################################################################################
