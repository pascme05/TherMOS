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
