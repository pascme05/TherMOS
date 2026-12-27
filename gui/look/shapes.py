#######################################################################################################################
#######################################################################################################################
# Title:        Toolkit GUI
# Topic:        Pictures
# File:         shapes.py
# Date:         22.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Shapes of the pictures in the Simple view: basic SVG elements, shaded bodies in a parallel view from above, and the objects
that the pictures share (inverter, chip package, test chamber, standing bars). One set of colours: blue for the product
and the result, grey for housings, red only for failed, too hot or too much, amber for one value that is pointed at.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import math

#######################################################################################################################
# Parameter
#######################################################################################################################
NAVY, INK, GREY, LINE, PANEL, WHITE = '#1f3a5f', '#1e2a35', '#5b6770', '#c9d3dd', '#eef2f6', '#ffffff'
BLUE, DEEP, LIGHT, RED, AMBER = '#2a78d6', '#1c5cab', '#dceafb', '#b3261e', '#b86e00'
STEEL, COOL, COPPER, SKY, ROSE, BOARD = '#8fa3b8', '#5e7389', '#d9a06f', '#9dbfe6', '#c4443a', '#7fb09f'    # bodies


#######################################################################################################################
# Basic shapes
#######################################################################################################################
def rect(x, y, w, h, f=WHITE, s=None, r=0, sw=1.0):
    e = f" stroke='{s}' stroke-width='{sw}'" if s else ''
    return f"<rect x='{x:.1f}' y='{y:.1f}' width='{w:.1f}' height='{h:.1f}' rx='{r}' fill='{f}'{e}/>"


def circle(x, y, r, f=WHITE, s=None, sw=1.0):
    e = f" stroke='{s}' stroke-width='{sw}'" if s else ''
    return f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{r:.1f}' fill='{f}'{e}/>"


def path(d, s=NAVY, sw=1.2, f='none', dash=None):
    e = f" stroke-dasharray='{dash}'" if dash else ''
    return f"<path d='{d}' stroke='{s}' stroke-width='{sw}' fill='{f}' stroke-linecap='round' stroke-linejoin='round'{e}/>"


def line(x0, y0, x1, y1, s=NAVY, sw=1.2, dash=None):
    return path(f"M{x0:.1f} {y0:.1f}L{x1:.1f} {y1:.1f}", s, sw, dash=dash)


def poly(p, f=WHITE, s=None, sw=0.7):
    e = f" stroke='{s}' stroke-width='{sw}' stroke-linejoin='round'" if s else ''
    return f"<polygon points='{' '.join(f'{a:.1f},{b:.1f}' for a, b in p)}' fill='{f}'{e}/>"


def text(x, y, t, size=11, c=GREY, a='middle', b=False):
    w = " font-weight='650'" if b else ''
    return f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' fill='{c}' text-anchor='{a}'{w}>{t}</text>"


def arrow(x0, y0, x1, y1, c=NAVY, sw=1.2, h=3.4, both=False):
    """Straight arrow with a slim filled head, both: a head at each end (dimension line)."""
    def tip(x, y, a):
        p = [(x - h * 1.9 * math.cos(a + k * 0.4), y - h * 1.9 * math.sin(a + k * 0.4)) for k in (1, -1)]
        return poly([(x, y), *p], c)
    a, g = math.atan2(y1 - y0, x1 - x0), h if both else 0
    return line(x0 + g * math.cos(a), y0 + g * math.sin(a), x1 - h * math.cos(a), y1 - h * math.sin(a), c, sw) + \
        tip(x1, y1, a) + (tip(x0, y0, a + math.pi) if both else '')


def trace(x, y, w, h, v, c=BLUE, sw=1.5, top=None, fill=None):
    """Values v as a line in the box (x, y, w, h), 0 at the bottom."""
    top = top or max(v)
    p = [(x + w * i / (len(v) - 1), y + h * (1 - a / top)) for i, a in enumerate(v)]
    d = 'M' + 'L'.join(f"{a:.1f} {b:.1f}" for a, b in p)
    return (path(d + f"L{x + w:.1f} {y + h:.1f}L{x:.1f} {y + h:.1f}Z", 'none', 0, fill) if fill else '') + \
        path(d, c, sw)


def card(x, y, w, h):
    """White card for a small chart."""
    return rect(x, y, w, h, WHITE, LINE, 5)


def tint(c, k):
    """Colour c, lighter for k > 0 and darker for k < 0 (−1 … 1)."""
    v = [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f"{round(a + (255 - a) * k if k > 0 else a * (1 + k)):02x}" for a in v)


#######################################################################################################################
# Bodies
#######################################################################################################################
class View:
    """Parallel view: origin (ox, oy) in the picture, scale s; x points to the right front, y to the left front, z up."""

    def __init__(self, ox, oy, s=1.0):
        self.ox, self.oy, self.s = ox, oy, s

    def P(self, x, y, z=0.0):
        return self.ox + (x - y) * 0.866 * self.s, self.oy + ((x + y) * 0.5 - z) * self.s

    def flat(self, x, y, z, dx, dy, f, s=None, sw=0.7):
        """Rectangle lying at the height z."""
        return poly([self.P(x, y, z), self.P(x + dx, y, z), self.P(x + dx, y + dy, z), self.P(x, y + dy, z)], f, s, sw)

    def prism(self, p, z, h, c):
        """Upright body on the footprint p (points clockwise seen from above, x to the right and y down)."""
        e, out = tint(c, -0.35), ''
        for (a, b), (d, g) in zip(p, p[1:] + p[:1]):
            nx, ny = g - b, a - d                                             # outward normal of the side
            if nx + ny > 1e-9:
                k = nx / (math.hypot(nx, ny) or 1)                            # the right front is darker
                out += poly([self.P(a, b, z), self.P(d, g, z), self.P(d, g, z + h), self.P(a, b, z + h)],
                    tint(c, -0.17 * max(k, 0)),
                            e if len(p) < 9 else None, 0.6)
        return out + poly([self.P(a, b, z + h) for a, b in p], tint(c, 0.28), e, 0.6)

    def box(self, x, y, z, dx, dy, dz, c):
        return self.prism([(x, y), (x + dx, y), (x + dx, y + dy), (x, y + dy)], z, dz, c)

    def rod(self, x, y, z, length, width, h, angle, c):
        """Long body with the centre (x, y), turned by the angle [°]."""
        a = math.radians(angle)
        u, v = (math.cos(a) * length / 2, math.sin(a) * length / 2), (-math.sin(a) * width / 2,
            math.cos(a) * width / 2)
        return self.prism([(x + i * u[0] + j * v[0], y + i * u[1] + j * v[1]) for i,
            j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], z, h, c)

    def can(self, x, y, z, r, h, c):
        """Upright cylinder."""
        return self.prism([(x + r * math.cos(k * math.pi / 14), y +
            r * math.sin(k * math.pi / 14)) for k in range(28)], z, h, c)


def inverter(ox, oy, s=1.0, c=STEEL, cool=COOL):
    """Inverter: cooler with fins, housing with lid, three motor terminals and two battery terminals."""
    V = View(ox, oy, s)
    b = ''.join(V.box(8 + 13 * i, 0, 0, 5, 84, 12, cool) for i in range(9)) + \
        V.box(0, 0, 12, 126, 84, 6, tint(cool, 0.12))
    b += V.box(8, 8, 18, 110, 68, 26, c) + V.flat(16, 15, 44, 94, 54, tint(c, 0.45), tint(c, -0.1))
    b += ''.join(V.box(26 + 28 * i, 76, 24, 16, 9, 9, '#c98f5a') for i in range(3))
    b += ''.join(V.box(118, 22 + 24 * i, 24, 8, 13, 9, ('#3f6ea8', '#a4483f')[i]) for i in range(2))
    return b + ''.join(circle(*V.P(p, q, 44), 2.4 * s, tint(c, -0.3)) for p in (21, 105) for q in (20, 64))


def chip(V, x, y, z=0, dx=40, dy=32, h=9, c='#46586b', pins=4):
    """Chip package with its pins on the two long sides."""
    p = dx / pins
    b = ''.join(V.box(x + p * (i + 0.3), y - 6, z, 0.4 * p, 6, 3, '#c3cad2') for i in range(pins)) + \
        V.box(x, y, z + 1, dx, dy, h, c)
    b += ''.join(V.box(x + p * (i + 0.3), y + dy, z, 0.4 * p, 6, 3, '#c3cad2') for i in range(pins))
    return b + circle(*V.P(x + 0.16 * dx, y + 0.8 * dy, z + h + 1), 1.8 * V.s, tint(c, 0.6))


def chamber(V, dx, dy, h, inside, hot=True):
    """Test chamber, open to the front, with the body inside (SVG text)."""
    c = '#dba08f' if hot else '#c3cfdb'
    return V.box(0, 0, 0, dx, dy, 4, '#8d9cab') + V.box(0, 0, 4, 4, dy, h, tint(c, 0.1)) + \
        V.box(4, 0, 4, dx - 4, 4, h, c) + inside


def columns(V, v, c, w=12, gap=5, top=60.0, depth=14):
    """Row of standing bars, heights v relative to the largest value; c: colour or one colour per bar."""
    m = max(v)
    b = V.box(-4, -4, -3, len(v) * (w + gap) - gap + 8, depth + 8, 3, '#dfe6ee')
    return b + ''.join(V.box(i * (w + gap), 0, 0, w, depth, max(top * a / m, 0.8),
        c if isinstance(c, str) else c[i]) for i, a in enumerate(v))


#######################################################################################################################
# Picture
#######################################################################################################################
STEP, CARD = (200, 120), (200, 92)                                    # size of a picture: concept step, question card


def svg(size, body, title):
    """Picture that fills the width of its box; title is read by screen readers."""
    w, h = size
    title = title.replace("'", "’")
    return (f"<svg viewBox='0 0 {w} {h}' width='100%' role='img' aria-label='{title}' style='display:block' "
            f"xmlns='http://www.w3.org/2000/svg' font-family='Source Sans Pro, Source Sans, sans-serif'>{body}</svg>")
