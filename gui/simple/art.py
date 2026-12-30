#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         art.py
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
Pictures of the Simple view, built from the 3D bodies of gui/look/shapes.py. The numbers belong to the examples.

Inputs:     1) name:    name of the picture (function of this file)
Outputs:    1) svg:     SVG text (look.question_card, look.concept)
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import math

from gui.look.shapes import (BLUE, BOARD, CARD, COPPER, DEEP, GREY, INK, LIGHT, RED, SKY, STEEL, STEP, View, arrow, card,
                             circle, line, svg, text, trace)

HEAT = [1 - 0.35 * math.exp(-i / 2) - 0.65 * math.exp(-i / 14) for i in range(60)]          # heating after a load step
LOAD = [0, 0, 6, 6, 6, 2, 2, 9, 9, 9, 9, 4, 4, 4, 0, 0, 7, 7, 7, 3, 3, 3, 8, 8, 8, 8, 1, 1]  # load over time
HOT = ['#9dbfe6', '#c9d8ec', '#f0c9a8', '#e58f5c', '#c4443a']                               # cold to hot


#######################################################################################################################
# Bodies
#######################################################################################################################
def _warm():
    """Temperature that follows the load LOAD."""
    v, out = 0.0, []
    for p in LOAD:
        v += 0.35 * (p - v)
        out.append(v + 0.5)
    return out


def _cooler(ox, oy, s, dx=100, dy=76):
    V = View(ox, oy, s)
    n = int(dx // 13)
    return V, ''.join(V.box(4 + 13 * i, 0, 0, 5, dy, 14, '#5e7389') for i in range(n)) + V.box(0, 0, 14, dx, dy, 6, '#7f93a8')


def _part(ox, oy, s):
    """One chip on a cooler."""
    V, b = _cooler(ox, oy, s)
    return V, b + V.box(16, 12, 20, 68, 52, 4, COPPER) + V.box(32, 22, 24, 36, 32, 5, RED)


def _four(ox, oy, s, hot=(0,)):
    """Four chips on a common substrate."""
    V = View(ox, oy, s)
    b = V.box(0, 0, 0, 112, 96, 8, STEEL) + V.box(6, 6, 8, 100, 84, 4, COPPER)
    for i, (x, y) in enumerate(((16, 14), (64, 14), (16, 54), (64, 54))):
        b += V.box(x, y, 12, 32, 28, 5, RED if i in hot else '#46586b')
    return V, b


def _field(ox, oy, s, n=8, m=6, centre=(2.4, 2.2), k=2.6):
    """Board as a temperature map."""
    V = View(ox, oy, s)
    b = V.box(0, 0, 0, 14 * n, 14 * m, 5, BOARD)
    for i in range(n):
        for j in range(m):
            d = math.hypot(i - centre[0], j - centre[1]) / k
            b += V.flat(14 * i, 14 * j, 5, 14, 14, HOT[max(0, 4 - int(2 * d))])
    return V, b


def _net(ox, oy, s=1.0):
    """Network with three layers."""
    L = ((0, 3), (34, 4), (68, 2))
    P = [[(ox + x * s, oy + (i - (n - 1) / 2) * 17 * s) for i in range(n)] for x, n in L]
    b = ''.join(line(*p, *q, '#b9c8da', 0.8) for A, B in zip(P, P[1:]) for p in A for q in B)
    return b + ''.join(circle(*p, 5 * s, (SKY, BLUE, RED)[k], DEEP, 0.6) for k, l in enumerate(P) for p in l)


#######################################################################################################################
# Question cards
#######################################################################################################################
def q_warm():
    V, b = _part(62, 32, 0.52)
    return svg(CARD, b + card(116, 14, 74, 56) + trace(122, 21, 62, 42, HEAT, BLUE, 1.8, 1.1, LIGHT) +
               text(153, 85, "+64 K", 13, INK, b=True), "Chip on a cooler and its heating curve")


def q_flow():
    V, b = _part(100, 32, 0.52)
    b += ''.join(arrow(18, 30 + 14 * i, 48, 47 + 14 * i, BLUE, 2.2) for i in range(3))
    return svg(CARD, b + text(170, 50, "6 l/min", 13, DEEP, b=True), "Coolant flows through the cooler of a chip")


def q_heat():
    V, b = _four(76, 16, 0.56)
    p, q = V.P(48, 28, 18), V.P(66, 28, 18)
    b += arrow(*p, *q, RED, 1.8)
    return svg(CARD, b + text(166, 44, "30 %", 17, RED, b=True) + text(166, 59, "from the", 11) + text(166, 72, "neighbour", 11),
               "Four chips on a substrate, one heats its neighbours")


def q_fast():
    b = card(16, 8, 168, 62) + trace(24, 16, 152, 46, HEAT, RED, 1.8, 1.08) + trace(24, 16, 152, 46, [0.72 * a ** 1.6 for a in
                                                                                                HEAT], BLUE, 1.8, 1.08)
    return svg(CARD, b + text(100, 86, "how long until steady?", 12, INK), "Heating curves of two parts")


def q_map():
    V, b = _field(84, 10, 0.62)
    p = V.P(38, 34, 5)
    return svg(CARD, b + circle(*p, 4, 'none', INK, 1.4) + line(p[0], p[1], 146, 20, INK, 0.8) +
               text(150, 24, "hot spot", 12, INK, 'start', True), "Temperature map of a board with its hot spot")


def q_body():
    V = View(100, 26, 0.6)
    b = V.box(0, 0, 0, 124, 62, 12, BOARD) + V.box(0, 0, 12, 124, 62, 3, COPPER) + V.box(40, 16, 15, 34, 30, 8, RED)
    b += V.flat(28, 6, 15.2, 58, 50, 'none', RED, 1.0)
    return svg(CARD, b, "Board with copper and a hot device as a 3D body")


def q_board():
    """Board on a finned cooler and the small model that replaces it."""
    V, b = _cooler(66, 24, 0.5, 118, 62)
    b += V.box(4, 4, 20, 110, 54, 4, BOARD) + V.box(14, 14, 24, 26, 24, 5, RED) + V.box(56, 28, 24, 20, 18, 5, '#46586b') + \
        V.box(86, 12, 24, 18, 18, 5, '#46586b')
    return svg(CARD, b + arrow(118, 48, 136, 48, GREY) + text(166, 46, "12", 24, BLUE, b=True) + text(166, 62, "equations", 11),
               "Board on a cooler becomes a model with 12 equations")


def q_learn():
    b = card(12, 10, 78, 56) + ''.join(circle(18 + 2.5 * i, 58 - 1.45 * i + 7 * math.sin(2.4 * i), 1.9, BLUE) for i in range(27))
    b += line(20, 58, 84, 20, RED, 1.6) + arrow(98, 38, 116, 38, GREY) + card(122, 10, 66, 56)
    return svg(CARD, b + trace(128, 18, 54, 40, _warm(), BLUE, 1.7, 9) + text(100, 85, "learned in seconds", 12, INK),
               "Points with a fitted line and the predicted temperature")


def q_deep():
    b = card(8, 18, 54, 46) + trace(13, 25, 44, 32, LOAD, '#7f93a8', 1.4, 10) + _net(82, 41, 0.86)
    return svg(CARD, b + arrow(64, 41, 74, 41, GREY) + arrow(150, 41, 160, 41, GREY) + text(178, 46, "°C", 17, RED, b=True) +
               text(100, 86, "learns from long records", 12, INK), "Neural network between load and temperature")


def q_physics():
    V, p = _part(158, 34, 0.38)
    b = _net(16, 38, 0.8) + text(97, 47, "+", 26, DEEP, b=True)
    return svg(CARD, b + p + text(100, 86, "network and heat balance", 12, INK), "Neural network combined with the physics of a part")


#######################################################################################################################
# Concept
#######################################################################################################################
def c_part():
    V, b = _part(74, 38, 0.72)
    p = V.P(66, 38, 29)
    return svg(STEP, b + line(*p, 142, 30, GREY, 0.7) + text(146, 34, "20 W", 15, RED, 'start', True) +
               text(146, 48, "loss", 11, GREY, 'start'), "Chip with a loss of 20 W on a cooler")


def c_several():
    V, b = _four(82, 28, 0.72, (0, 3))
    return svg(STEP, b + text(178, 34, "4", 24, INK, b=True) + text(178, 48, "chips", 11), "Four chips on one substrate")


def c_map():
    V, b = _field(92, 20, 0.78)
    return svg(STEP, b + text(178, 26, "7,521", 14, INK, b=True) + text(178, 40, "points", 11), "Temperature map with 7,521 points")


def c_record():
    b = card(14, 8, 172, 44) + trace(20, 14, 160, 34, LOAD, '#7f93a8', 1.5, 14, LIGHT)
    return svg(STEP, b + card(14, 60, 172, 44) + trace(20, 66, 160, 34, _warm(), RED, 1.7, 14) + text(24, 22, "load", 11, INK,
               'start') + text(24, 74, "temperature", 11, INK, 'start'), "Load and temperature over time")


def c_measure():
    b = card(14, 10, 172, 78) + trace(22, 20, 156, 60, HEAT, BLUE, 2, 1.08, LIGHT)
    b += ''.join(circle(22 + 156 * i / 59, 20 + 60 * (1 - HEAT[i] / 1.08), 2.2, 'white', BLUE, 1.2) for i in (1, 3, 6, 11, 18, 28, 42,
                                                                                                         58))
    return svg(STEP, b + text(100, 106, "measured or simulated", 12, INK), "Measured heating curve")


def c_rc():
    b, x = arrow(8, 40, 26, 40, RED, 1.8), 28
    for i, (r, t) in enumerate(((22, "9 s"), (36, "1.6 min"), (46, "5 min"))):
        b += View(0, 0).box(0, 0, 0, 0.1, 0.1, 0.1, STEEL) + f"<rect x='{x}' y='32' width='{r}' height='16' rx='3' fill='{SKY}' " \
             f"stroke='{DEEP}' stroke-width='0.8'/>" + text(x + r / 2, 66, t, 11) + line(x + r, 40, x + r + 10, 40, DEEP)
        x += r + 10
    return svg(STEP, b + text(178, 45, "air", 13, INK, b=True) + text(100, 96, "three resistances", 12.5, INK, b=True),
               "Heat path as three resistances in a row")


def c_couple():
    b = ''
    for i, y in enumerate((30, 84)):
        b += circle(38, y, 11, (RED, '#46586b')[i]) + line(49, y, 76, y, DEEP) + line(116, y, 146, y, DEEP)
        b += f"<rect x='76' y='{y - 8}' width='40' height='16' rx='3' fill='{SKY}' stroke='{DEEP}' stroke-width='0.8'/>"
    b += line(38, 41, 38, 73, RED, 1.6, '4 3') + line(146, 30, 146, 84, DEEP) + text(158, 61, "air", 13, INK, 'start', True)
    return svg(STEP, b + text(48, 61, "coupling", 11, RED, 'start'), "Two heat paths that are coupled")


def c_modes():
    b = ''
    for i, (c, k) in enumerate((((2.4, 2.2), 2.6), ((0.5, 2.5), 2.0), ((5.5, 1.0), 1.7))):
        b += _field(36 + 64 * i, 34, 0.27, centre=c, k=k)[1] + (text(68 + 64 * i, 54, "+", 17, DEEP, b=True) if i < 2 else '')
    return svg(STEP, b + text(100, 100, "3 patterns", 14, INK, b=True), "Temperature map as the sum of three patterns")


def c_net():
    return svg(STEP, card(6, 34, 52, 44) + trace(11, 41, 42, 30, LOAD, '#7f93a8', 1.4, 10) + arrow(60, 56, 70, 56, GREY) +
               _net(82, 56, 1.0) + arrow(158, 56, 168, 56, GREY) + text(184, 62, "°C", 16, RED, b=True), "Network from load to temperature")


def c_answer():
    b = card(14, 8, 172, 84) + line(20, 26, 180, 26, RED, 1.4, dash='5 4') + trace(22, 34, 156, 50, HEAT, SKY, 5, 1.08)
    b += trace(22, 34, 156, 50, HEAT, BLUE, 1.6, 1.08)
    return svg(STEP, b + text(24, 21, "limit", 11, RED, 'start') + text(100, 110, "checked with unseen data", 12, INK),
               "Predicted temperature on top of the measured one, below the limit")


#######################################################################################################################
# Model Designer
#######################################################################################################################
def d_board(ox=100, oy=20, s=0.62, size=CARD):
    V = View(ox, oy, s)
    b = V.box(0, 0, 0, 124, 84, 5, BOARD) + V.flat(8, 8, 5.2, 46, 66, COPPER)
    b += V.box(16, 14, 5, 22, 18, 6, '#46586b') + V.box(16, 48, 5, 22, 18, 6, '#46586b') + V.box(64, 24, 5, 36, 36, 18, '#5b6770')
    b += V.box(108, 14, 5, 8, 14, 7, '#e9e3d5') + V.box(106, 54, 5, 12, 12, 4, '#46586b')
    return b if size is None else svg(size, b, "Circuit board with two switches, a coil and a control chip")


def d_module():
    V = View(100, 18, 0.62)
    b = V.box(0, 0, 0, 128, 92, 9, STEEL) + V.box(6, 6, 9, 116, 80, 4, COPPER) + V.box(14, 12, 13, 100, 68, 4, '#f3efe4') + \
        V.box(18, 16, 17, 92, 60, 2, COPPER)
    b += ''.join(V.box(30 + 42 * (i % 2), 22 + 28 * (i // 2), 19, 24, 18, 3, RED) for i in range(4))
    return svg(CARD, b, "Four dies on a ceramic substrate and a base plate")


def _core(V, w=100, d=34, h=62, c='#5b6770'):
    """E core with a winding around its centre leg, seen from the front."""
    b = V.box(0, -14, 14, w - 20, 14, h - 24, '#c98f5a')
    b += V.box(-10, 0, 0, w, d, 13, c) + V.box(-10, 0, 13, 14, d, h - 24, c)
    return b + V.box(8, 0, 13, w - 36, d + 16, h - 24, '#c98f5a') + V.box(w - 24, 0, 13, 14, d, h - 24, c) + \
        V.box(-10, 0, h - 11, w, d, 13, c)


def d_trafo():
    return svg(CARD, _core(View(92, 40, 0.58)), "Transformer with an E core and its windings")


def d_planar():
    V = View(96, 26, 0.62)
    b = V.box(16, -26, 12, 92, 30, 7, COPPER) + V.box(0, 0, 0, 124, 62, 12, '#5b6770') + V.box(0, 0, 12, 20, 62, 7, '#5b6770') + \
        V.box(104, 0, 12, 20, 62, 7, '#5b6770') + V.box(0, 0, 19, 124, 62, 12, '#5b6770')
    b += V.box(16, 62, 12, 92, 28, 4, BOARD) + V.box(16, 62, 16, 92, 28, 3, COPPER)
    return svg(CARD, b, "Flat core with windings inside a circuit board")


def d_sink():
    V2 = View(88, 20, 0.6)
    b = ''.join(V2.box(3 + 13.5 * i, 0, -10, 5, 78, 26, '#5e7389') for i in range(10)) + V2.box(0, 0, 16, 128, 78, 7, '#9fb0c2')
    b += V2.box(20, 24, 23, 32, 30, 8, '#46586b') + V2.box(76, 24, 23, 32, 30, 8, '#46586b')
    return svg(CARD, b, "Heat sink with fins and two devices")


def d_system():
    V = View(94, 24, 0.55)
    c = '#aebac6'
    b = V.box(0, 0, 0, 134, 92, 4, c) + V.box(0, 0, 4, 134, 5, 28, c) + V.box(0, 5, 4, 5, 87, 28, c)
    b += V.box(14, 14, 12, 110, 68, 4, BOARD) + V.box(34, 28, 16, 34, 32, 6, RED) + V.box(86, 24, 16, 18, 16, 5, '#46586b') + \
        V.box(86, 54, 16, 18, 14, 5, '#46586b')
    return svg(CARD, b + V.box(129, 5, 4, 5, 87, 10, c) + V.box(5, 87, 4, 124, 5, 10, c), "Open housing with a board and three parts")


def d_start():
    """Tile of the start page: parts that become a model."""
    return svg(CARD, d_board(74, 22, 0.52, None) + arrow(134, 46, 150, 46, GREY) + _field(176, 28, 0.24, 8, 6)[1] +
               text(172, 78, "model", 12, INK, b=True), "Circuit board becomes a temperature map")


def s_choose():
    b = d_board(66, 34, 0.42, None)
    V = View(150, 30, 0.42)
    b += V.box(0, 0, 0, 90, 76, 8, STEEL) + V.box(8, 8, 8, 74, 60, 4, COPPER) + ''.join(
        V.box(18 + 32 * (i % 2), 16 + 26 * (i // 2), 12, 20, 16, 3, RED) for i in range(4))
    return svg(STEP, b + text(100, 108, "six ready models", 12.5, INK, b=True), "Circuit board and power module")


def s_enter():
    V, b = _part(70, 40, 0.72)
    p = V.P(66, 38, 29)
    b += line(*p, 134, 28, GREY, 0.7) + text(138, 32, "60 W", 15, RED, 'start', True) + arrow(150, 100, 112, 88, BLUE, 2) + \
        text(121, 114, "5,000 W/m²K", 11.5, DEEP, 'start', True)
    return svg(STEP, b, "Chip with a loss of 60 W and the heat transfer coefficient h below it")


def s_cells():
    V = View(92, 24, 0.8)
    b = ''
    for i in range(7):
        for j in range(5):
            d = math.hypot(i - 2.3, j - 1.9) / 2.3
            b += V.box(16 * i, 16 * j, 0, 16, 16, 12, HOT[max(0, 4 - int(2 * d))])
    return svg(STEP, b + text(100, 114, "about 10,000 cells", 12.5, INK, b=True), "Body divided into small cells with their temperatures")


def s_data():
    b = card(12, 12, 86, 66) + trace(18, 20, 74, 24, LOAD, '#7f93a8', 1.4, 10) + trace(18, 48, 74, 24, _warm(), RED, 1.6, 10)
    b += arrow(104, 45, 122, 45, GREY) + _net(134, 45, 0.72)
    return svg(STEP, b + text(100, 104, "data for every model", 12.5, INK, b=True), "Load and temperature train a model")


#######################################################################################################################
# Study
#######################################################################################################################
def _stairs(x, y, w, h, v, best, c=SKY):
    """Standing bars with one marked."""
    n, k = len(v), w / len(v)
    return ''.join(f"<rect x='{x + i * k + 0.12 * k:.1f}' y='{y + h * (1 - a / max(v)):.1f}' width='{0.76 * k:.1f}' height='{h * a / max(v):.1f}' "
                   f"rx='2' fill='{BLUE if i == best else c}'/>" for i, a in enumerate(v))


def t_detail():
    b = card(16, 8, 168, 60) + _stairs(24, 16, 152, 48, [9, 4.2, 1.6, 1.4, 1.35, 1.3], 2) + line(20, 53, 180, 53, RED, 1.3, '5 3')
    return svg(CARD, b + text(100, 86, "3 are enough", 12.5, INK, b=True), "Error of six models, the third one is good enough")


def t_models():
    b = ''
    for i, (n, w) in enumerate((("network", 30), ("patterns", 62), ("learned", 92))):
        b += text(70, 21 + 22 * i, n, 12, INK, 'end') + f"<rect x='78' y='{10 + 22 * i}' width='{w}' height='14' rx='3' " \
             f"fill='{SKY if i else BLUE}'/>"
    return svg(CARD, b + text(100, 86, "smallest error wins", 12.5, INK, b=True), "Error of three models as bars, the first one is the best")


def t_step():
    b = card(16, 8, 168, 60) + trace(24, 16, 152, 44, _warm(), SKY, 4, 9.5)
    P = _warm()
    b += ''.join(circle(24 + 152 * i / 27, 16 + 44 * (1 - P[i] / 9.5), 2.6, 'white', BLUE, 1.4) for i in range(0, 28, 3))
    return svg(CARD, b + text(100, 86, "one point every 10 s?", 12.5, INK), "Temperature curve with a few calculated points")


def t_data():
    b = card(16, 8, 168, 44)
    for i, c in enumerate((BLUE, BLUE, '#dfe6ee', '#dfe6ee')):
        b += f"<rect x='{24 + 39 * i}' y='16' width='35' height='28' rx='3' fill='{LIGHT if c == BLUE else '#f4f6f9'}'/>"
        b += trace(26 + 39 * i, 20, 31, 20, LOAD[5 * i:5 * i + 12], c if c == BLUE else '#b9c8da', 1.5, 9.5)
    return svg(CARD, b + text(62, 70, "enough", 13, DEEP, b=True) + text(141, 70, "not needed", 12, GREY), "Half of a long record is enough")


def t_inputs():
    b = ''
    for i, (n, w) in enumerate((("current", 84), ("speed", 52), ("coolant", 24))):
        b += text(62, 18 + 21 * i, n, 12, INK, 'end') + f"<rect x='70' y='{7 + 21 * i}' width='{w}' height='14' rx='3' " \
             f"fill='{BLUE if i < 2 else SKY}'/>"
    return svg(CARD, b + text(100, 86, "which one matters?", 12.5, INK), "Influence of three inputs as bars")


def r_base():
    b = card(14, 14, 172, 62) + trace(22, 22, 156, 46, _warm(), SKY, 5, 9.5) + trace(22, 22, 156, 46, [v * 0.93 + 0.3 for v in _warm()], BLUE,
                                                                                1.7, 9.5)
    return svg(STEP, b + text(100, 98, "your model and your data", 12.5, INK, b=True), "Predicted temperature on top of the measured one")


def r_change():
    b = ''
    for i, k in enumerate((0.25, 0.5, 0.8)):
        y = 24 + 28 * i
        b += line(40, y, 160, y, '#b9c8da', 3) + line(40, y, 40 + 120 * k, y, BLUE, 3) + circle(40 + 120 * k, y, 6, 'white', BLUE, 2)
    return svg(STEP, b + text(100, 108, "one setting at a time", 12.5, INK, b=True), "Three sliders for the settings of a model")


def r_runs():
    b = ''
    for i in range(6):
        x, y = 14 + 60 * (i % 3), 10 + 42 * (i // 3)
        b += card(x, y, 52, 36) + trace(x + 5, y + 6, 42, 24, _warm(), RED, 1.2, 9.5) + \
            trace(x + 5, y + 6, 42, 24, [v * (0.55 + 0.09 * i) for v in _warm()], BLUE, 1.2, 9.5)
    return svg(STEP, b + text(100, 110, "six models in one go", 12.5, INK, b=True), "Six models with rising accuracy")


def r_best():
    b = card(14, 8, 172, 76) + _stairs(24, 18, 152, 60, [9, 4.2, 1.6, 1.4, 1.35, 1.3], 2) + line(18, 64, 182, 64, RED, 1.3, '5 3')
    return svg(STEP, b + text(178, 24, "accepted", 11, RED, 'end') + text(100, 104, "the smallest good value", 12.5, INK, b=True),
               "Bars of the error with the best setting marked")
