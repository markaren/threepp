"""TR 240: a six-axis foundry robot that welds. Every part of it is computed here; it is no maker's.

Base on the floor at the origin, y up, facing +x with all joints at zero: the lower arm stands
upright and the forearm lies level. Metres and radians.
"""

from __future__ import annotations

import math
import pathlib

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import threepp as tp

import solid as s
from solid import both, box, capsule, cone, cut, cyl, fbm, linear, noise, ramp, smooth, union, vec

REPO = pathlib.Path(__file__).resolve().parents[3]
FONT = str(REPO / "src" / "resources" / "fonts" / "Roboto-Bold.ttf")

SHOULDER = (0.35, 0.80)  # joint 2 from the base: forward, up
UPPER = 1.10             # joint 2 to joint 3
OFFSET = 0.17            # the forearm's axis over joint 3
FORE = 1.17              # joint 3 to the wrist's centre, along the forearm
ARM_Z = 0.20             # the lower arm stands beside the middle

# The torch, in the last link's frame: where its wire ends and where that points.
BEND = math.radians(38)
TIP = np.array([0.415 + 0.165 * math.cos(BEND), -0.165 * math.sin(BEND), 0.0])
AIM = np.array([math.cos(BEND), -math.sin(BEND), 0.0])

GREEN = linear(0x3D5A4B)
PRIMER = linear(0x6E4A3A)
STEEL = np.array([0.30, 0.295, 0.29], np.float32)
CREAM = linear(0xE9E4D2)


# --------------------------------------------------------------------------- #
# Fields, each in its own link's frame
# --------------------------------------------------------------------------- #

def base(p):
    plate = box(p, (0, 0.03, 0), (0.40, 0.03, 0.40), 0.012)
    corner = (np.abs(p[:, 0]) + np.abs(p[:, 2])) / math.sqrt(2) - 0.475
    plate = both(plate, corner, 0.014)
    drum = cone(p, (0, 0.03, 0), (0, 0.30, 0), 0.315, 0.275, 0.01)
    collar = cyl(p, (0, 0.318, 0), 1, 0.315, 0.036, 0.008)
    d = smooth(0.05, plate, drum)
    for k in range(8):
        a = math.pi / 8 + k * math.pi / 4
        c, sn = math.cos(a), math.sin(a)
        q = np.stack([p[:, 0] * c + p[:, 2] * sn, p[:, 1], -p[:, 0] * sn + p[:, 2] * c], 1)
        rib = box(q, (0.31, 0.13, 0), (0.09, 0.13, 0.015), 0.009)
        slope = (q[:, 0] - 0.315) * 0.86 + (q[:, 1] - 0.24) * 0.5
        d = smooth(0.025, d, both(rib, slope, 0.018))
    d = smooth(0.03, d, collar)
    panel = box(p, (-0.33, 0.17, 0), (0.08, 0.10, 0.15), 0.014)
    return smooth(0.02, d, panel)


def turret(p):
    ring = cyl(p, (0, 0.392, 0), 1, 0.318, 0.034, 0.009)
    waist = cone(p, (0, 0.40, 0), (0.07, 0.62, -0.02), 0.285, 0.215, 0.03)
    neck = box(p, (0.19, 0.64, -0.05), (0.20, 0.17, 0.135), 0.06)
    barrel = cyl(p, (0.35, 0.80, -0.055), 2, 0.225, 0.15, 0.014)
    d = smooth(0.10, waist, neck)
    d = smooth(0.09, d, barrel)
    d = smooth(0.035, d, ring)
    # Stiffeners under the barrel, and a seat for the motor of joint 1.
    for z in (-0.13, 0.03):
        rib = box(p, (0.26, 0.55, z), (0.17, 0.12, 0.016), 0.010)
        d = smooth(0.035, d, both(rib, (p[:, 0] - 0.31) * 0.72 - (p[:, 1] - 0.52) * 0.69, 0.018))
    d = smooth(0.05, d, cyl(p, (-0.175, 0.50, 0.0), 1, 0.095, 0.07, 0.01))
    # The lug of the balancer.
    lug = both(capsule(p, (0.0, 0.55, 0.20), (-0.235, 0.60, 0.20), 0.085, 0.046), np.abs(p[:, 2] - 0.20) - 0.030, 0.014)
    d = smooth(0.035, d, lug)
    r = np.sqrt((p[:, 0] - 0.35) ** 2 + (p[:, 1] - 0.80) ** 2)
    groove = np.sqrt((r - 0.227) ** 2 + (p[:, 2] + 0.055) ** 2) - 0.010
    return cut(d, groove, 0.008)


def _taper(p, y0, y1, r0, r1):
    """Distance in x, y to a strip with round ends."""
    t = np.clip((p[:, 1] - y0) / (y1 - y0), 0, 1)
    return np.sqrt(p[:, 0] ** 2 + (p[:, 1] - y0 - t * (y1 - y0)) ** 2) - (r0 + (r1 - r0) * t)


def _slab(d2, dz, r):
    a, b = d2 + r, dz + r
    return np.minimum(np.maximum(a, b), 0) + np.sqrt(np.maximum(a, 0) ** 2 + np.maximum(b, 0) ** 2) - r


def lower(p):
    z = p[:, 2] - ARM_Z
    web = _slab(_taper(p, 0.0, UPPER, 0.185, 0.128), np.abs(z) - 0.068, 0.016)
    d = smooth(0.05, web, cyl(p, (0, 0, ARM_Z), 2, 0.212, 0.088, 0.012))
    d = smooth(0.05, d, cyl(p, (0, UPPER, ARM_Z), 2, 0.162, 0.084, 0.012))
    # A pocket on either side leaves an I-beam, with cross ribs standing in it.
    pocket = _slab(_taper(p, 0.33, 0.83, 0.118, 0.082), -(np.abs(z) - 0.030), 0.012)
    ribs = None
    for y, a in ((0.42, 0.55), (0.60, -0.55), (0.77, 0.55)):
        u = -(p[:, 0]) * math.sin(a) + (p[:, 1] - y) * math.cos(a)
        rib = both(np.abs(u) - 0.012, np.abs(z) - 0.058, 0.014)
        ribs = rib if ribs is None else np.minimum(ribs, rib)
    d = cut(d, both(pocket, -ribs, 0.016), 0.022)
    lug = both(capsule(p, (-0.10, 0.29, ARM_Z), (-0.225, 0.33, ARM_Z), 0.075, 0.044), np.abs(z) - 0.030, 0.014)
    return smooth(0.035, d, lug)


def elbow(p):
    barrel = cyl(p, (0, 0, -0.045), 2, 0.180, 0.155, 0.014)
    house = box(p, (-0.02, OFFSET, 0), (0.215, 0.142, 0.150), 0.05)
    d = smooth(0.09, barrel, house)
    front = cyl(p, (0.215, OFFSET, 0), 0, 0.158, 0.045, 0.010)
    d = smooth(0.05, d, front)
    back = box(p, (-0.235, OFFSET + 0.005, 0), (0.022, 0.150, 0.165), 0.012)
    d = smooth(0.03, d, back)
    # The seat of the wire drum.
    d = smooth(0.05, d, box(p, (-0.06, OFFSET + 0.155, 0), (0.09, 0.03, 0.07), 0.012))
    pocket = box(p, (-0.02, OFFSET + 0.02, 0.165), (0.12, 0.075, 0.03), 0.02)
    return cut(d, pocket, 0.018)


def forearm(p):
    ring = cyl(p, (0.288, 0, 0), 0, 0.150, 0.025, 0.007)
    tube = cone(p, (0.29, 0, 0), (0.93, 0, 0), 0.130, 0.088, 0.02)
    d = smooth(0.05, ring, tube)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        c, sn = math.cos(a), math.sin(a)
        v, w = p[:, 1] * c + p[:, 2] * sn, -p[:, 1] * sn + p[:, 2] * c
        q = np.stack([p[:, 0], v, w], 1)
        rib = box(q, (0.42, 0.115, 0), (0.14, 0.033, 0.012), 0.008)
        d = smooth(0.026, d, both(rib, (q[:, 0] - 0.33) * 0.20 + (q[:, 1] - 0.143) * 0.98, 0.014))
    yoke = box(p, (0.965, 0, 0), (0.062, 0.084, 0.119), 0.014)
    d = smooth(0.028, d, yoke)
    for sgn in (-1, 1):
        cheek = smooth(0.010, box(p, (1.07, 0, sgn * 0.094), (0.10, 0.074, 0.025), 0.007),
                       cyl(p, (FORE, 0, sgn * 0.094), 2, 0.090, 0.027, 0.008))
        d = smooth(0.018, d, cheek)
    return cut(d, np.minimum(cyl(p, (FORE, 0, 0), 2, 0.112, 0.067), box(p, (1.2, 0, 0), (0.11, 0.2, 0.067))), 0.012)


def wrist(p):
    d = cyl(p, (0, 0, 0), 2, 0.082, 0.0635, 0.008)
    d = smooth(0.04, d, cone(p, (0.02, 0, 0), (0.108, 0, 0), 0.068, 0.072, 0.008))
    return d


def motor(p):
    """A servo motor along -y from its flange at y = 0."""
    body = box(p, (0, -0.125, 0), (0.062, 0.105, 0.062), 0.014)
    y = p[:, 1]
    for k in range(9):
        c = -0.055 - 0.0165 * k
        fin = both(box(p, (0, c, 0), (0.071, 0.0042, 0.071), 0.0038), -box(p, (0.0, c, 0.07), (0.03, 0.02, 0.02), 0.004), 0.004)
        body = np.minimum(body, fin)
    flange = box(p, (0, -0.012, 0), (0.075, 0.012, 0.075), 0.006)
    cap = box(p, (0, -0.255, 0), (0.056, 0.030, 0.056), 0.012)
    plug = smooth(0.01, cyl(p, (0, -0.075, 0.078), 1, 0.017, 0.028, 0.004), box(p, (0, -0.075, 0.068), (0.022, 0.024, 0.012), 0.004))
    plug2 = cyl(p, (0, -0.255, 0.070), 2, 0.014, 0.026, 0.004)
    return union(smooth(0.008, body, flange), smooth(0.006, cap, body), plug, plug2)


def bolt(p):
    """A socket-head screw, its head on y = 0."""
    d = cyl(p, (0, 0.006, 0), 1, 0.0095, 0.006, 0.0012)
    hexagon = np.max([np.abs(p[:, 0] * math.cos(a) + p[:, 2] * math.sin(a)) for a in (0, math.pi / 3, 2 * math.pi / 3)], 0) - 0.0042
    d = cut(d, np.maximum(hexagon, 0.005 - p[:, 1]), 0.0006)
    return np.minimum(d, cyl(p, (0, 0.0005, 0), 1, 0.0135, 0.0011, 0.0004))


def cover(p):
    """A round lid, r = 1 dm, its foot on y = 0."""
    d = cyl(p, (0, 0.006, 0), 1, 0.120, 0.006, 0.003)
    d = smooth(0.012, d, cyl(p, (0, 0.012, 0), 1, 0.080, 0.010, 0.005))
    return cut(d, cyl(p, (0, 0.024, 0), 1, 0.045, 0.006), 0.006)


def torch_body(p):
    d = smooth(0.012, cyl(p, (0.170, 0, 0), 0, 0.066, 0.012, 0.004), box(p, (0.215, 0, 0), (0.040, 0.034, 0.036), 0.008))
    d = smooth(0.006, d, cyl(p, (0.270, 0, 0), 0, 0.030, 0.050, 0.006))
    for x in (0.235, 0.300):
        d = np.minimum(d, cyl(p, (x, 0, 0), 0, 0.034, 0.005, 0.002))
    return np.minimum(d, box(p, (0.215, 0.040, 0), (0.028, 0.010, 0.016), 0.004))


# --------------------------------------------------------------------------- #
# Paint
# --------------------------------------------------------------------------- #

def lettering(text, height=256):
    font = ImageFont.truetype(FONT, height)
    x0, y0, x1, y1 = font.getbbox(text)
    img = Image.new("L", (x1 - x0 + 16, y1 - y0 + 16))
    ImageDraw.Draw(img).text((8 - x0, 8 - y0), text, font=font, fill=255)
    return np.asarray(img, np.float32) / 255


def stencil(img, u, v, centre, tall, turn=0.0):
    """How much of the lettering lies at (u, v): `tall` high, reading along +u, turned by `turn`."""
    du, dv = u - centre[0], v - centre[1]
    c, sn = math.cos(turn), math.sin(turn)
    a, b = du * c + dv * sn, -du * sn + dv * c
    h, w = img.shape
    x = np.rint(a / tall * h + w / 2).astype(int)
    y = np.rint(h / 2 - b / tall * h).astype(int)
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    out = np.zeros(len(u), np.float32)
    out[ok] = img[y[ok], x[ok]]
    return out


def painted(colour=GREEN, marks=None, wear=1.0, seed=0, soot=None, up=1, foot=None):
    """Enamel that has worked for years: sound on the flats, flaked where it sticks out, streaked below what
    drips, dusty on top. `foot`: the height of the floor it stands on, where boots and trolleys reach it."""

    def f(x):
        p, n = x.p, x.n
        k = len(p)
        big, mid = fbm(p, 4.0, 4, seed), fbm(p, 34.0, 4, seed + 10)
        fine = fbm(p, 210.0, 3, seed + 20)

        def over(col, tone, a):
            return col * (1 - a)[:, None] + tone * a[:, None]
        # The coats went on unevenly, and light has bleached what it reaches.
        col = np.repeat(colour[None], k, 0) * (0.88 + 0.24 * big)[:, None]
        pale = 0.14 * ramp(n[:, 1], 0.0, 0.8) + 0.18 * ramp(big + 0.3 * (mid - 0.5), 0.45, 0.75)
        col = over(col, np.full(3, colour.mean() * 1.15 + 0.02, np.float32), pale)
        rough = 0.37 + 0.12 * big + 0.12 * (mid - 0.5)
        metal = np.zeros(k, np.float32)
        height = 0.000020 * fbm(p, 330.0, 2, seed + 30)  # the skin of an orange
        if wear > 0:
            height = height + 0.00020 * fbm(p, 80.0, 3, seed + 33)  # and the sand of the mould under it

        if marks is not None:
            m = marks(p, n) * ramp(fbm(p, 120.0, 3, seed + 40), 0.24, 0.40)
            col = over(col, CREAM * 0.86, m)

        # Flakes: only where it stands out. Primer shows round the iron.
        knock = 0.62 * x.fine + 0.30 * x.edge + 0.85 * (fbm(p, 85.0, 3, seed + 50) - 0.5) + 0.45 * (big - 0.5)
        limit = 1.05 - 0.12 * wear
        bare, under = ramp(knock, limit, limit + 0.012), ramp(knock, limit - 0.034, limit - 0.022)
        col = over(col, PRIMER * (0.7 + 0.6 * fine)[:, None], under)
        rough = rough * (1 - under) + 0.72 * under
        rust = ramp(fbm(p, 60.0, 3, seed + 60), 0.46, 0.62) * 0.7
        iron = over(STEEL * (0.45 + 0.6 * mid)[:, None], linear(0x5A3320), rust)
        col = over(col, iron, bare)
        rough = rough * (1 - bare) + (0.42 + 0.35 * rust + 0.15 * fine) * bare
        metal = bare * (1 - 0.85 * rust)
        height = height * (1 - 0.6 * bare) - 0.00016 * under - 0.00008 * bare

        # Scratches, thin and mostly one way.
        q = p.copy()
        q[:, up] *= 0.08
        scratch = ramp(noise(q, 700.0, seed + 70), 0.93, 0.96) * ramp(mid, 0.5, 0.6)
        col = over(col, linear(0x9FB3A6), 0.22 * scratch)

        # What ran down it: oil and water with dust in them.
        if up == 1:
            q[:, 1] = p[:, 1] * 0.07
            run = ramp(0.6 * noise(q, 70.0, seed + 80) + 0.4 * noise(q, 190.0, seed + 83), 0.55, 0.85) * ramp(1 - np.abs(n[:, 1]), 0.5, 0.9)
            run = run * (0.2 + 1.0 * big)
            col = over(col, linear(0x2A241D), 0.36 * run)
            rough = rough + 0.18 * run
        # Dirt in the corners, a veil of dust on all of it and more on what faces up.
        grime = np.clip((ramp(x.cavity, 0.12, 0.75) * 0.80 + ramp(x.wide, 0.2, 0.9) * 0.35) * (0.55 + 0.8 * mid), 0, 0.9)
        col = over(col, linear(0x2B2620), grime)
        rough = rough + (0.74 - rough) * grime
        metal = metal * (1 - grime)
        dust = np.clip(0.05 + 0.12 * big + ramp(n[:, 1], 0.30, 0.95) * (0.20 + 0.75 * big) * 0.72, 0, 0.8)
        col = over(col, linear(0x857C6E), dust)
        rough = rough + (0.85 - rough) * dust
        if foot is not None:
            low = np.exp(-np.maximum(p[:, 1] - foot, 0) / 0.17)
            q = p * np.array([1.0, 7.0, 1.0], np.float32)
            scuff = ramp(0.45 * fbm(q, 42.0, 4, seed + 90) + 0.55 * fbm(q, 170.0, 3, seed + 94) + 0.10 * low, 0.56, 0.78) * ramp(low, 0.12, 0.55)
            col = over(over(col, linear(0x6F675B), 0.42 * low * (0.4 + 0.9 * mid)), linear(0x23211F), 0.40 * scuff)
            rough = rough + (0.75 - rough) * 0.6 * low
        if soot is not None:
            a = np.clip(soot(p) * (0.5 + mid), 0, 0.92)
            col = over(col, linear(0x1C1A18), a)
            rough = rough + (0.8 - rough) * a
        return col, rough, metal, height

    return f


def bare_metal(colour, roughness, seed=0, tint=0.12, heat=None):
    def f(x):
        p = x.p
        a, b = fbm(p, 14.0, 4, seed), fbm(p, 160.0, 3, seed + 5)
        col = np.repeat(np.asarray(colour, np.float32)[None], len(p), 0) * (1 - tint + 2 * tint * a)[:, None]
        rough = roughness * (0.75 + 0.5 * a) + 0.10 * (b - 0.5)
        metal = np.ones(len(p), np.float32)
        grime = np.clip(ramp(x.cavity, 0.1, 0.7) * 0.8, 0, 0.9)
        col = col * (1 - grime)[:, None] + linear(0x1E1B18) * grime[:, None]
        rough = rough + (0.7 - rough) * grime
        metal = metal * (1 - 0.8 * grime)
        if heat is not None:
            h = heat(p)
            col = col * (1 - h)[:, None] + linear(0x2A1D22) * h[:, None]
            rough = rough + (0.62 - rough) * h
        return col, rough, metal, 0.00005 * b

    return f


def moulded(colour, roughness=0.55, seed=0, wear=1.0):
    """Plastic and anodised housings."""

    def f(x):
        p = x.p
        a, b = fbm(p, 18.0, 4, seed), fbm(p, 500.0, 2, seed + 5)
        col = np.repeat(linear(colour)[None], len(p), 0) * (0.85 + 0.3 * a)[:, None]
        worn = ramp(x.fine + 0.6 * (fbm(p, 90.0, 3, seed + 7) - 0.5), 0.98, 1.14) * wear
        col = col * (1 - worn)[:, None] + linear(0x8D8D8B) * worn[:, None]
        dust = ramp(x.n[:, 1], 0.3, 0.9) * 0.35 * a
        col = col * (1 - dust)[:, None] + linear(0x8B8375) * dust[:, None]
        return col, roughness + 0.2 * (a - 0.5) + 0.2 * dust - 0.12 * worn, 0.7 * worn, 0.00006 * b

    return f


def _marks_forearm(name):
    img = lettering(name)

    def f(p, n):
        out = np.zeros(len(p), np.float32)
        for sgn in (1, -1):
            face = ramp(sgn * n[:, 2], 0.35, 0.5)
            out = np.maximum(out, stencil(img, sgn * p[:, 0], p[:, 1], (sgn * 0.69, 0.0), 0.078) * face)
        return out

    return f


def _marks_elbow():
    img = lettering("TR 240")

    def f(p, n):
        out = np.zeros(len(p), np.float32)
        for sgn in (1, -1):
            face = ramp(sgn * n[:, 2], 0.75, 0.9)
            out = np.maximum(out, stencil(img, sgn * p[:, 0], p[:, 1], (sgn * -0.02, OFFSET + 0.02), 0.052) * face)
        return out

    return f


# --------------------------------------------------------------------------- #
# Joints
# --------------------------------------------------------------------------- #

def rot(axis, a):
    c, sn = math.cos(a), math.sin(a)
    m = np.eye(3)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -sn, sn, c
    return m


def pose(axis_dir, up):
    """The rotation of the last link that points the wire along `axis_dir`, with the torch's back towards `up`."""
    a = np.asarray(axis_dir, float)
    a = a / np.linalg.norm(a)
    b = np.asarray(up, float)
    b = b - (b @ a) * a
    b /= np.linalg.norm(b)
    world = np.stack([a, b, np.cross(a, b)], 1)
    x = AIM
    y = np.array([math.sin(BEND), math.cos(BEND), 0.0])
    local = np.stack([x, y, np.cross(x, y)], 1)
    return world @ local.T


def solve(tip, R, near=None):
    """Joint angles that put the wire's end at `tip` with the last link turned by R, in the robot's frame.
    None when out of reach. Of the two ways to hold the wrist, the one next to `near`."""
    c = np.asarray(tip, float) - R @ TIP
    q1 = math.atan2(-c[2], c[0])
    x = math.hypot(c[0], c[2]) - SHOULDER[0]
    y = c[1] - SHOULDER[1]
    fore = math.hypot(FORE, OFFSET)
    d = math.hypot(x, y)
    if d > UPPER + fore - 1e-6 or d < abs(UPPER - fore) + 1e-6:
        return None
    k = (UPPER ** 2 + d * d - fore ** 2) / (2 * UPPER * d)
    elev = math.atan2(y, x) + math.acos(np.clip(k, -1, 1))  # elbow up
    q2 = elev - math.pi / 2
    ex, ey = UPPER * math.cos(elev), UPPER * math.sin(elev)
    q3 = math.atan2(y - ey, x - ex) - math.atan2(OFFSET, FORE) - q2
    A = rot(1, q1) @ rot(2, q2 + q3)
    M = A.T @ R  # = Rx(q4) Rz(q5) Rx(q6)
    q5 = math.acos(np.clip(M[0, 0], -1, 1))
    options = []
    for sgn in (1, -1):
        t = sgn * q5
        if abs(math.sin(t)) < 1e-6:
            q4, q6 = 0.0, math.atan2(M[2, 1], M[1, 1])
        else:
            q4 = math.atan2(M[2, 0] / math.sin(t), M[1, 0] / math.sin(t))
            q6 = math.atan2(M[0, 2] / math.sin(t), -M[0, 1] / math.sin(t))
        options.append(np.array([q1, q2, q3, q4, t, q6]))
    if near is None:
        return min(options, key=lambda q: abs(q[3]))
    near = np.asarray(near)
    for q in options:
        q[[0, 3, 5]] += 2 * math.pi * np.round((near - q) / (2 * math.pi))[[0, 3, 5]]
    return min(options, key=lambda q: float((np.abs(q - near) * [3, 3, 3, 1, 1, 1]).sum()))


def frames(q):
    """(rotation, origin) of the seven links, in the robot's frame."""
    R1 = rot(1, q[0])
    o2 = R1 @ np.array([SHOULDER[0], SHOULDER[1], 0])
    R2 = R1 @ rot(2, q[1])
    o3 = o2 + R2 @ np.array([0, UPPER, 0])
    R3 = R2 @ rot(2, q[2])
    o4 = o3 + R3 @ np.array([0, OFFSET, 0])
    R4 = R3 @ rot(0, q[3])
    o5 = o4 + R4 @ np.array([FORE, 0, 0])
    R5 = R4 @ rot(2, q[4])
    R6 = R5 @ rot(0, q[5])
    return [(np.eye(3), np.zeros(3)), (R1, np.zeros(3)), (R2, o2), (R3, o3), (R4, o4), (R5, o5), (R6, o5)]


# --------------------------------------------------------------------------- #
# The machine
# --------------------------------------------------------------------------- #

def lathe(profile, segments=48, crease=0.6):
    """A surface of revolution round x from (x, radius) points; sharp where the outline turns by more than `crease`."""
    pts = np.asarray(profile, float)
    d = np.diff(pts, axis=0)
    nrm = np.stack([-d[:, 1], d[:, 0]], 1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
    P, N = [], []
    a = np.linspace(0, 2 * math.pi, segments + 1)
    tri = []
    for i in range(len(d)):
        ends = []
        for j, o in ((i, i - 1), (i + 1, i + 1)):
            n = nrm[i]
            if 0 <= o < len(d) and nrm[i] @ nrm[o] > math.cos(crease):
                n = nrm[i] + nrm[o]
                n = n / np.linalg.norm(n)
            ends.append((pts[j], n))
        k = sum(len(x) for x in P)
        for pt, n in ends:
            P.append(np.stack([np.full_like(a, pt[0]), pt[1] * np.cos(a), pt[1] * np.sin(a)], 1))
            N.append(np.stack([np.full_like(a, n[0]), n[1] * np.cos(a), n[1] * np.sin(a)], 1))
        m = segments + 1
        s0 = np.arange(segments)
        tri.append(np.concatenate([np.stack([k + s0, k + s0 + 1, k + m + s0], 1), np.stack([k + s0 + 1, k + m + s0 + 1, k + m + s0], 1)]))
    P, N, T = np.concatenate(P), np.concatenate(N), np.concatenate(tri)
    f = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    flip = np.einsum("ij,ij->i", f, N[T].sum(1)) < 0
    T[flip] = T[flip][:, ::-1]
    uv = np.stack([P[:, 0] * 10, np.arctan2(P[:, 2], P[:, 1]) / (2 * math.pi)], 1)
    return P, T, N, uv


def tube(path, radius, sides=14, rings=0.0, pitch=0.0):
    """Points, normals and triangles of a hose along `path` (N, 3); `rings` deep corrugations every `pitch`."""
    path = np.asarray(path, float)
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    u = np.empty_like(t)
    ref = np.array([0, 0, 1.0]) if abs(t[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    v = ref - (ref @ t[0]) * t[0]
    for i in range(len(t)):
        v = v - (v @ t[i]) * t[i]
        v /= np.linalg.norm(v)
        u[i] = v
    w = np.cross(t, u)
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    r = np.full(len(path), radius)
    slope = np.zeros(len(path))
    if rings > 0:
        r = radius - rings * (0.5 - 0.5 * np.cos(2 * math.pi * arc / pitch))
        slope = -rings * math.pi / pitch * np.sin(2 * math.pi * arc / pitch)
    a = np.linspace(0, 2 * math.pi, sides + 1)
    ring = u[:, None] * np.cos(a)[None, :, None] + w[:, None] * np.sin(a)[None, :, None]
    P = path[:, None] + ring * r[:, None, None]
    N = ring - t[:, None] * slope[:, None, None]
    N /= np.linalg.norm(N, axis=2)[..., None]
    return P.reshape(-1, 3).astype(np.float32), N.reshape(-1, 3).astype(np.float32)


def tube_index(n, sides=14):
    m = sides + 1
    i, j = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij")
    a = (i * m + j).reshape(-1)
    return np.concatenate([np.stack([a, a + 1, a + m], 1), np.stack([a + 1, a + m + 1, a + m], 1)]).astype(np.uint32)


def hermite(points, tangents, n):
    """A smooth line through `points` with the given tangents, `n` points in all, evenly spaced."""
    P, T = np.asarray(points, float), np.asarray(tangents, float)
    out = []
    for i in range(len(P) - 1):
        t = np.linspace(0, 1, 60, endpoint=i == len(P) - 2)[:, None]
        out.append((2 * t ** 3 - 3 * t ** 2 + 1) * P[i] + (t ** 3 - 2 * t ** 2 + t) * T[i]
                   + (-2 * t ** 3 + 3 * t ** 2) * P[i + 1] + (t ** 3 - t ** 2) * T[i + 1])
    c = np.concatenate(out)
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    s_ = np.linspace(0, arc[-1], n)
    return np.stack([np.interp(s_, arc, c[:, k]) for k in range(3)], 1)


def standard(colour, roughness, metalness=0.0, **k):
    return tp.MeshStandardMaterial(color=colour, roughness=roughness, metalness=metalness, **k)


def _solid(geometry, material):
    m = tp.Mesh(geometry, material)
    m.cast_shadow = m.receive_shadow = True
    return m


_SHARED = {}


def _part(name, f, lo, hi, paint, cell, off, size, **material):
    """The baked part as a mesh. A second robot shares the first one's geometry and textures."""
    if name not in _SHARED:
        _SHARED[name] = s.to_mesh(s.bake(name, f, lo, hi, paint, cell, off, size, _stamp(name)), **material)
    return _solid(_SHARED[name].geometry, _SHARED[name].material)


def bolts(items):
    """Bolts with their washers: (where, which way up, scale, turn) each."""
    if "bolt" not in _SHARED:
        p, t = s.mesh(bolt, (-0.014, -0.001, -0.014), (0.014, 0.0125, 0.014), 0.0005)
        p, t = s.simplify(p, t, 0.00007, 0.03)
        _SHARED["bolt"] = s.geometry(p, t, s.gradient(bolt, p, 1e-4)), standard(0x85827A, 0.42, 1.0)
    mats = np.zeros((len(items), 4, 4), np.float32)
    for i, (at, up, k, spin) in enumerate(items):
        y = up / np.linalg.norm(up)
        r = np.array([1.0, 0, 0]) if abs(y[0]) < 0.9 else np.array([0, 1.0, 0])
        x = r - (r @ y) * y
        x /= np.linalg.norm(x)
        z = np.cross(x, y)
        x, z = x * math.cos(spin) + z * math.sin(spin), -x * math.sin(spin) + z * math.cos(spin)
        mats[i, :3, 0], mats[i, :3, 1], mats[i, :3, 2], mats[i, :3, 3], mats[i, 3, 3] = x * k, y * k, z * k, at, 1
    m = tp.InstancedMesh(*_SHARED["bolt"], len(items))
    m.set_matrices(mats)
    m.cast_shadow = m.receive_shadow = True
    return m


class Robot(tp.Group):

    def __init__(self, size=2048):
        super().__init__()
        self.links = [tp.Group() for _ in range(7)]
        for g in self.links:
            self.add(g)
        glossy = dict(clearcoat=0.25, clearcoat_roughness=0.35)
        weld = lambda p: ramp(p[:, 0], 0.80, 1.25) * 0.55
        parts = [
            ("base", base, (-0.48, -0.005, -0.48), (0.48, 0.36, 0.48), painted(wear=0.7, seed=1, foot=0.0), 0),
            ("turret", turret, (-0.35, 0.35, -0.34), (0.60, 1.05, 0.32), painted(seed=2, wear=0.4), 1),
            ("lower", lower, (-0.30, -0.24, 0.09), (0.24, 1.29, 0.31), painted(seed=3, wear=0.4), 2),
            ("elbow", elbow, (-0.28, -0.20, -0.23), (0.28, 0.38, 0.18), painted(marks=_marks_elbow(), seed=4, wear=0.4), 3),
            ("forearm", forearm, (0.24, -0.17, -0.17), (1.28, 0.17, 0.17), painted(seed=5, wear=0.3, soot=weld, up=0), 4),
            ("wrist", wrist, (-0.09, -0.09, -0.08), (0.12, 0.09, 0.08), painted(seed=6, wear=0.1, soot=lambda p: 0.6 + 0 * p[:, 0]), 5),
        ]
        cells = dict(base=0.005, turret=0.005, lower=0.0045, elbow=0.0045, forearm=0.0042, wrist=0.002)
        for name, f, lo, hi, paint, link in parts:
            self.links[link].add(_part(name, f, lo, hi, paint, cells[name], 0.0003, size if name != "wrist" else size // 2, **glossy))

        # Motors: one mesh, seven places.
        proto = _part("motor", motor, (-0.08, -0.29, -0.08), (0.08, 0.005, 0.11), moulded(0x25282B, 0.5, 11), 0.0018, 0.00025, 1024)
        for link, at, r, k in ((1, (-0.175, 0.57, 0.0), (math.pi, 0, 0), 1.0), (1, (0.35, 0.80, -0.205), (math.pi / 2, 0, 0), 1.35),
                               (3, (0, 0, -0.20), (math.pi / 2, 0, 0), 1.15), (3, (-0.257, 0.10, -0.085), (0, 0, -math.pi / 2), 0.82),
                               (3, (-0.257, 0.10, 0.085), (0, 0, -math.pi / 2), 0.82), (3, (-0.257, 0.245, 0.0), (0, 0, -math.pi / 2), 0.82)):
            m = _solid(proto.geometry, proto.material)
            m.position.set(*at)
            m.rotation.set(*r)
            m.scale.set(k, k, k)
            self.links[link].add(m)

        # Lids over the joints.
        proto = _part("cover", cover, (-0.125, -0.003, -0.125), (0.125, 0.025, 0.125), moulded(0x3A3F42, 0.45, 12), 0.0016, 0.0002, 1024)
        for link, at, r, k in ((2, (0, 0, ARM_Z + 0.0875), (math.pi / 2, 0, 0), 1.35), (2, (0, UPPER, ARM_Z + 0.0835), (math.pi / 2, 0, 0), 1.0),
                               (4, (FORE, 0, 0.1205), (math.pi / 2, 0, 0), 0.58), (4, (FORE, 0, -0.1205), (-math.pi / 2, 0, 0), 0.58)):
            m = _solid(proto.geometry, proto.material)
            m.position.set(*at)
            m.rotation.set(*r)
            m.scale.set(k, k, k)
            self.links[link].add(m)

        self._bolts()
        self._balancer()
        self._torch()
        self._drum()
        self._hoses()
        self.set_joints([0, 0, 0, 0, 0, 0])

    def _bolts(self):
        put = [[] for _ in range(7)]

        def circle(link, c, axis, radius, count, k=1.0, sign=1, phase=0.0):
            o = [i for i in range(3) if i != axis]
            up = np.zeros(3)
            up[axis] = sign
            for i in range(count):
                a = phase + 2 * math.pi * i / count
                at = np.array(c, float)
                at[o[0]] += radius * math.cos(a)
                at[o[1]] += radius * math.sin(a)
                put[link].append((at, up, k, a * 1.7))

        for x in (-1, 1):
            for z in (-1, 1):
                for a, b in ((0.355, 0.20), (0.20, 0.355)):
                    put[0].append((np.array([x * a, 0.0595, z * b]), np.array([0, 1.0, 0]), 2.1, x + z * a))
        circle(1, (0, 0.4255, 0), 1, 0.302, 24, 0.85)
        circle(2, (0, 0, ARM_Z + 0.088), 2, 0.193, 18, 1.0)
        circle(2, (0, UPPER, ARM_Z + 0.084), 2, 0.144, 16, 0.85)
        circle(3, (0.260, OFFSET, 0), 0, 0.153, 0, 0.7)
        circle(4, (0.3125, 0, 0), 0, 0.141, 16, 0.7)
        circle(2, (0, 0, ARM_Z + 0.099), 2, 0.146, 10, 0.8)
        circle(2, (0, UPPER, ARM_Z + 0.0945), 2, 0.107, 8, 0.75)
        circle(4, (FORE, 0, 0.1265), 2, 0.062, 6, 0.5)
        circle(4, (FORE, 0, -0.1265), 2, 0.062, 6, 0.5, -1)
        for y in (-0.10, 0.10):
            for z in (-0.145, 0.145):
                put[3].append((np.array([-0.2565, OFFSET + 0.005 + y * 1.3, z]), np.array([-1.0, 0, 0]), 0.9, y))
        circle(6, (0.1825, 0, 0), 0, 0.053, 6, 0.6)
        for link, items in enumerate(put):
            if items:
                self.links[link].add(bolts(items))

    def _balancer(self):
        """A gas strut between the turret and the lower arm."""
        steel, dark = standard(0xA6A6A2, 0.20, 1.0), standard(0x33383B, 0.42)
        self.strut, self.rod = tp.Group(), tp.Group()
        P = lathe([(-0.03, 0.0), (-0.03, 0.030), (0.03, 0.030), (0.035, 0.042), (0.30, 0.042), (0.305, 0.036), (0.315, 0.036), (0.317, 0.022), (0.317, 0)])
        self.strut.add(_solid(s.geometry(P[0], P[1], P[2], P[3]), dark))
        P = lathe([(-0.30, 0.0), (-0.30, 0.018), (-0.03, 0.018), (-0.03, 0.026), (0.02, 0.026), (0.02, 0)])
        self.rod.add(_solid(s.geometry(P[0], P[1], P[2], P[3]), steel))
        for g in (self.strut, self.rod):
            eye = _solid(tp.CylinderGeometry(0.034, 0.034, 0.05, 32), steel if g is self.rod else dark)
            eye.rotation.x = math.pi / 2
            g.add(eye)
            pin = _solid(tp.CylinderGeometry(0.0195, 0.0195, 0.155, 24), steel)
            pin.rotation.x = math.pi / 2
            g.add(pin)
            self.add(g)

    def _torch(self):
        g = self.links[6]
        g.add(_part("torch", torch_body, (0.15, -0.07, -0.07), (0.33, 0.07, 0.07), moulded(0x232527, 0.46, 13), 0.0016, 0.0002, 1024))
        flange = lathe([(0.105, 0), (0.105, 0.058), (0.108, 0.061), (0.156, 0.061), (0.158, 0.059), (0.158, 0)], 64)
        g.add(_solid(s.geometry(flange[0], flange[1], flange[2], flange[3]), standard(0x55554F, 0.36, 1.0)))
        # The swan neck.
        a = np.linspace(0, 1, 40)
        line = hermite([(0.31, 0, 0), TIP - AIM * 0.095], [(0.13, 0, 0), AIM * 0.13], 48)
        P, N = tube(line, 0.0135, 28)
        neck = tp.MeshPhysicalMaterial(color=0x15171A, roughness=0.42, clearcoat=0.3, clearcoat_roughness=0.3)
        g.add(_solid(s.geometry(P, tube_index(48, 28), N), neck))
        # Insulator, nozzle, contact tip and wire, along the aim.
        head = tp.Group()
        head.position.set(*(TIP - AIM * 0.11))
        head.rotation.z = -BEND
        dark = standard(0x1D1F21, 0.6)
        for prof, mat in (([(-0.004, 0), (-0.004, 0.017), (0.0, 0.019), (0.020, 0.019), (0.022, 0.0175), (0.022, 0)], dark),
                          ([(0.018, 0.0150), (0.018, 0.0155), (0.020, 0.0165), (0.060, 0.0165), (0.080, 0.0125), (0.092, 0.0120), (0.0925, 0.0115),
                            (0.0925, 0.0095), (0.091, 0.0090), (0.03, 0.0090)], None),
                          ([(0.03, 0.0038), (0.083, 0.0038), (0.089, 0.0022), (0.089, 0.0009)], None),
                          ([(0.08, 0.0008), (0.1085, 0.0008), (0.1085, 0)], standard(0xDDBE93, 0.34, 1.0))):
            if mat is None:
                mat = self.copper = getattr(self, "copper", None) or _copper()
            P = lathe(prof, 48)
            head.add(_solid(s.geometry(P[0], P[1], P[2], P[3]), mat))
        g.add(head)

    def _drum(self):
        """The spool of bronze wire on the elbow, and the feeder before it."""
        g = tp.Group()
        g.position.set(-0.06, OFFSET + 0.185, 0)
        dark, steel = standard(0x24282B, 0.5), standard(0xB4B4B0, 0.35, 1.0)
        for z in (-0.066, 0.066):
            leg = _solid(tp.BoxGeometry(0.05, 0.20, 0.010), dark)
            leg.position.set(0, 0.09, z * 1.06)
            g.add(leg)
        spool = tp.Group()
        spool.position.set(0, 0.185, 0)
        rim = [(-0.054, 0.024), (-0.054, 0.142), (-0.052, 0.146), (-0.049, 0.146), (-0.047, 0.142), (-0.047, 0.055), (0.047, 0.055),
               (0.047, 0.142), (0.049, 0.146), (0.052, 0.146), (0.054, 0.142), (0.054, 0.024)]
        P = lathe(rim, 72)
        shell = _solid(s.geometry(P[0], P[1], P[2], P[3]), standard(0x2B2E30, 0.38))
        # The wire, wound turn by turn.
        turns = np.linspace(-0.0468, 0.0468, 40 * 6 + 1)
        wound = [(x, 0.121 + 0.0012 * abs(math.sin((x + 0.0468) / 0.0936 * 40 * math.pi))) for x in turns]
        P = lathe(wound, 72, 3.2)
        wire = _solid(s.geometry(P[0], P[1], P[2], P[3]), standard(0xCFB184, 0.38, 1.0))
        axle = _solid(tp.CylinderGeometry(0.014, 0.014, 0.165, 24), steel)
        axle.rotation.x = math.pi / 2
        for m in (shell, wire):
            m.rotation.y = -math.pi / 2
            spool.add(m)
        for k in range(5):  # holes in the flanges show that it turns
            a = 2 * math.pi * k / 5
            for z in (-0.0545, 0.0545):
                hole = _solid(tp.CylinderGeometry(0.017, 0.017, 0.0012, 24), standard(0x0B0C0D, 0.9))
                hole.rotation.x = math.pi / 2
                hole.position.set(0.09 * math.cos(a), 0.09 * math.sin(a), z)
                spool.add(hole)
        spool.add(axle)
        self.spool = spool
        g.add(spool)
        feeder = _solid(tp.BoxGeometry(0.13, 0.085, 0.10), standard(0x9A9A92, 0.5))
        feeder.position.set(0.20, 0.035, 0)
        g.add(feeder)
        lid = _solid(tp.BoxGeometry(0.105, 0.062, 0.004), standard(0x2B2E30, 0.4))
        lid.position.set(0.20, 0.035, 0.052)
        g.add(lid)
        self.links[3].add(g)

    def _hoses(self):
        rubber = standard(0x17191A, 0.62)
        orange = standard(0x8E4521, 0.6)
        self.hoses = []
        for radius, rings, pitch, n, mat in ((0.021, 0.0035, 0.0090, 900, rubber), (0.0165, 0, 0, 220, rubber), (0.0085, 0, 0, 220, orange), (0.021, 0.0035, 0.0090, 900, rubber)):
            sides = 14
            g = s.geometry(np.zeros((n * (sides + 1), 3), np.float32) + np.random.default_rng(1).random((n * (sides + 1), 3)), tube_index(n, sides),
                           np.zeros((n * (sides + 1), 3), np.float32) + vec(0, 1, 0))
            m = _solid(g, mat)
            m.frustum_culled = False
            self.add(m)
            self.hoses.append((m, radius, rings, pitch, n))
        clamp = standard(0x2F3437, 0.45)
        for link, at in ((2, (-0.03, 0.62, ARM_Z - 0.105)), (4, (0.55, 0.150, 0.0)), (4, (0.86, 0.128, 0.0))):
            c = _solid(tp.BoxGeometry(0.035, 0.055, 0.10), clamp)
            c.position.set(*at)
            self.links[link].add(c)

    def _place_hoses(self, F):
        at = lambda k, p: F[k][0] @ np.asarray(p, float) + F[k][1]
        along = lambda k, d: F[k][0] @ np.asarray(d, float)
        lines = [
            # Base to shoulder to elbow, inside the lower arm.
            ([(0, (-0.41, 0.19, 0.05)), (1, (-0.22, 0.66, -0.13)), (2, (-0.03, 0.62, 0.075)), (3, (-0.24, 0.02, 0.05))],
             [(0, (-0.55, 0.05, 0)), (1, (0.25, 0.75, 0.1)), (2, (0, 0.75, 0)), (3, (0.10, 0.5, 0))]),
            # Feeder to torch: the wire's liner and the gas.
            ([(3, (0.20, OFFSET + 0.215, 0.0)), (4, (0.55, 0.150, 0.012)), (4, (0.86, 0.128, 0.012)), (6, (0.215, 0.048, 0.0))],
             [(3, (0.30, 0.02, 0)), (4, (0.32, 0, 0)), (4, (0.36, 0.02, 0)), (6, (0.10, -0.30, 0))]),
            ([(3, (0.20, OFFSET + 0.200, 0.035)), (4, (0.55, 0.150, 0.036)), (4, (0.86, 0.128, 0.036)), (6, (0.235, 0.044, 0.018))],
             [(3, (0.30, 0.06, 0)), (4, (0.32, 0, 0)), (4, (0.42, 0.04, 0.02)), (6, (0.10, -0.34, 0))]),
            ([(3, (-0.24, 0.05, -0.04)), (3, (-0.36, 0.32, -0.12)), (3, (-0.10, 0.40, -0.12)), (4, (0.55, 0.150, -0.030)), (4, (0.86, 0.128, -0.030)), (6, (0.20, 0.050, -0.018))],
             [(3, (-0.2, 0.05, 0)), (3, (0.05, 0.35, 0)), (3, (0.35, -0.05, 0.03)), (4, (0.34, 0, 0)), (4, (0.38, 0.05, -0.03)), (6, (0.10, -0.32, 0))]),
        ]
        for (m, radius, rings, pitch, n), (pts, tans) in zip(self.hoses, lines):
            line = hermite([at(k, p) for k, p in pts], [along(k, d) for k, d in tans], n)
            P, N = tube(line, radius, 14, rings, pitch)
            m.geometry.update_attribute("position", P)
            m.geometry.update_attribute("normal", N)
            m.geometry.compute_bounding_sphere()

    def set_joints(self, q, spool=0.0):
        self.q = np.asarray(q, float)
        F = frames(self.q)
        for g, (R, o) in zip(self.links, F):
            _place(g, R, o)
        a = F[1][0] @ np.array([-0.235, 0.60, 0.20])
        b = F[2][0] @ np.array([-0.225, 0.33, 0.20]) + F[2][1]
        x = (b - a) / np.linalg.norm(b - a)
        z = F[1][0] @ np.array([0, 0, 1.0])
        R = np.stack([x, np.cross(z, x), z], 1)
        _place(self.strut, R, a)
        _place(self.rod, R, b)
        self.spool.rotation.z = -spool
        self._place_hoses(F)


def _copper():
    """A nozzle that has seen a few hours: dark at its mouth."""
    img = np.zeros((8, 256, 3), np.uint8)
    x = np.linspace(0, 1, 256)
    tones = np.stack([linear(c) for c in (0xBE9079, 0xB08468, 0x96704F, 0x6C5560, 0x4B4645, 0x3A3633)])
    a = np.stack([np.interp(x, (0.20, 0.45, 0.60, 0.73, 0.84, 0.925), tones[:, i]) for i in range(3)], 1)
    img[:] = np.clip(s.srgb(a) * 255, 0, 255).astype(np.uint8)
    m = standard(0xFFFFFF, 0.34, 1.0)
    m.map = s.texture(img, True)
    return m


def _place(obj, R, o):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = R, o
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-3:
        x, y, z = (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        t = math.sqrt(max(1e-12, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
        v = [0.0] * 3
        v[i], v[j], v[k] = t / 4, (R[j, i] + R[i, j]) / t, (R[k, i] + R[i, k]) / t
        w = (R[k, j] - R[j, k]) / t
        x, y, z = v
    obj.quaternion.set(x, y, z, w)
    obj.position.set(*map(float, o))


def _stamp(name):
    """The source of what a part is made of, so that a change bakes it again."""
    import hashlib
    import inspect
    fields = dict(base=base, turret=turret, lower=lower, elbow=elbow, forearm=forearm, wrist=wrist, motor=motor, cover=cover, torch=torch_body)
    text = "".join(inspect.getsource(f) for f in (fields[name], painted, bare_metal, moulded, stencil, _taper, _slab, _marks_forearm, _marks_elbow))
    text += f"{GREEN}{PRIMER}{STEEL}{CREAM}" + "".join(l for l in inspect.getsource(Robot.__init__).splitlines() if f'"{name}"' in l)
    return hashlib.sha1(text.encode()).hexdigest()
