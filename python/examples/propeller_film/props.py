"""What makes a workshop look used: a bench with tools, services on the walls, a crane, stock, trees outside."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import threepp as tp

import robot as rb
import solid as s
from solid import both, box, capsule, cone, cut, cyl, fbm, linear, noise, ramp, smooth


def stamp(*fs):
    import hashlib
    import inspect
    return hashlib.sha1("".join(inspect.getsource(f) for f in fs).encode()).hexdigest()


def clean(colour, seed, wear=-3.2):
    return rb.painted(linear(colour), seed=seed, wear=wear)


def baked(name, f, lo, hi, paint, cell, size=1024, off=0.0003, by=()):
    return s.to_mesh(s.bake(name, f, lo, hi, paint, cell, off, size, stamp(f, rb.painted, rb.bare_metal, rb.moulded, *by)))


def again(mesh):
    """The same mesh once more, sharing what it is made of."""
    m = tp.Mesh(mesh.geometry, mesh.material)
    m.cast_shadow = m.receive_shadow = True
    return m


def at(group, o, x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0, k=1.0):
    o.position.set(x, y, z)
    o.rotation.set(rx, ry, rz)
    if k != 1.0:
        o.scale.set(k, k, k)
    group.add(o)
    return o


# --------------------------------------------------------------------------- #
# The bench
# --------------------------------------------------------------------------- #

def bench_f(p):
    """Its frame, a chest of drawers with gaps between them, a shelf and an upstand."""
    d = box(p, (0, 0.865, 0), (1.05, 0.018, 0.36), 0.004)
    for x in (-1.00, 1.00):
        for z in (-0.32, 0.32):
            d = np.minimum(d, box(p, (x, 0.43, z), (0.032, 0.43, 0.032), 0.005))
        d = np.minimum(d, box(p, (x, 0.16, 0), (0.022, 0.025, 0.31), 0.004))
    d = np.minimum(d, box(p, (0, 0.16, -0.32), (1.0, 0.025, 0.02), 0.004))
    d = np.minimum(d, box(p, (-0.30, 0.19, 0), (0.68, 0.010, 0.33), 0.003))
    d = np.minimum(d, box(p, (0.68, 0.50, -0.01), (0.285, 0.345, 0.325), 0.006))
    d = cut(d, box(p, (0.68, 0.51, 0.330), (0.262, 0.322, 0.030), 0.004), 0.003)
    y = 0.822
    for h in (0.045, 0.045, 0.060, 0.075, 0.085):
        y -= h
        drawer = box(p, (0.68, y, 0.318), (0.256, h - 0.004, 0.018), 0.004)
        lip = box(p, (0.68, y + h - 0.014, 0.344), (0.215, 0.006, 0.013), 0.004)
        d = np.minimum(d, np.minimum(drawer, lip))
        y -= h
    return d


def vice_f(p):
    base = cyl(p, (0, 0.018, 0), 1, 0.082, 0.018, 0.005)
    body = smooth(0.030, box(p, (0, 0.075, -0.045), (0.050, 0.050, 0.075), 0.014), cyl(p, (0, 0.045, -0.02), 1, 0.055, 0.03, 0.006))
    d = smooth(0.012, base, body)
    d = smooth(0.012, d, box(p, (0, 0.135, 0.022), (0.075, 0.034, 0.016), 0.006))
    d = smooth(0.012, d, box(p, (0, 0.128, -0.085), (0.035, 0.012, 0.040), 0.005))
    slide = box(p, (0, 0.075, 0.09), (0.026, 0.024, 0.12), 0.005)
    front = smooth(0.018, box(p, (0, 0.135, 0.088), (0.075, 0.034, 0.015), 0.006), box(p, (0, 0.085, 0.110), (0.040, 0.048, 0.028), 0.012))
    screw = cyl(p, (0, 0.075, 0.185), 2, 0.013, 0.055, 0.004)
    bar = smooth(0.004, capsule(p, (-0.085, 0.105, 0.225), (0.085, 0.045, 0.225), 0.006), np.minimum(s.length(p - s.vec(-0.088, 0.106, 0.225)), s.length(p - s.vec(0.088, 0.044, 0.225))) - 0.011)
    return s.union(d, slide, front, screw, bar)


def spanner_f(p):
    """An open ring spanner a decimetre and a half long, flat on z = 0."""
    x, y = p[:, 0], p[:, 1]
    shank = both(np.maximum(np.abs(x) - 0.0062 - 0.012 * np.abs(y) * 0.2, np.abs(y) - 0.066), np.abs(p[:, 2]) - 0.0024, 0.003)
    ring = both(np.hypot(x, y - 0.075) - 0.0125, np.abs(p[:, 2]) - 0.0042, 0.002)
    d = smooth(0.008, shank, ring)
    jaw = both(np.hypot(x, y + 0.075) - 0.0155, np.abs(p[:, 2]) - 0.0036, 0.002)
    d = smooth(0.008, d, jaw)
    d = cut(d, np.hypot(x, y - 0.075) - 0.0080, 0.0008)
    c, sn = math.cos(0.26), math.sin(0.26)
    u, v = x * c - (y + 0.075) * sn, x * sn + (y + 0.075) * c
    return cut(d, np.maximum(np.abs(u) - 0.0072, v - 0.0055), 0.0008)


def hammer_f(p):
    head = smooth(0.006, cyl(p, (0.030, 0.130, 0), 0, 0.0150, 0.020, 0.003), box(p, (0, 0.130, 0), (0.018, 0.0125, 0.0125), 0.004))
    peen = both(box(p, (-0.036, 0.130, 0), (0.024, 0.012, 0.012), 0.004), np.abs(p[:, 1] - 0.130) - 0.013 + (-p[:, 0] - 0.02) * 0.32, 0.004)
    return smooth(0.005, head, peen)


def shaft_f(p):
    q = p * [1, 1, 1.5]
    return (capsule(q, (0, -0.150, 0), (0, 0.120, 0), 0.0135, 0.0095)) * 0.75


def grinder_f(p):
    """An angle grinder lying on its side."""
    body = cone(p, (-0.13, 0, 0), (0.05, 0, 0), 0.030, 0.036, 0.008)
    head = smooth(0.012, box(p, (0.085, 0.0, 0), (0.035, 0.030, 0.032), 0.010), cyl(p, (0.095, -0.03, 0), 1, 0.024, 0.018, 0.004))
    d = smooth(0.015, body, head)
    guard = both(np.hypot(p[:, 0] - 0.095, p[:, 2]) - 0.068, np.abs(p[:, 1] + 0.052) - 0.011, 0.003)
    guard = cut(guard, np.maximum(np.hypot(p[:, 0] - 0.095, p[:, 2]) - 0.064, -p[:, 1] - 0.0605), 0.001)
    guard = np.maximum(guard, p[:, 0] - 0.105)
    grip = capsule(p, (0.085, 0.0, 0.03), (0.085, 0.004, 0.135), 0.0135, 0.0165)
    for k in range(6):
        d = cut(d, box(p, (-0.10 + 0.013 * k, 0, 0.033), (0.0028, 0.016, 0.01), 0.001), 0.001)
    return s.union(d, guard, grip, cyl(p, (0.095, -0.056, 0), 1, 0.0615, 0.0022, 0.0008))


def helmet_f(p):
    """A welder's shell with its window."""
    q = p / np.array([0.112, 0.155, 0.125], np.float32)
    shell = (s.length(q) - 1.0) * 0.112
    face = box(p, (0, -0.010, 0.085), (0.080, 0.115, 0.045), 0.035)
    d = smooth(0.05, shell, face)
    d = np.maximum(d, -(d + 0.006))
    d = both(d, -p[:, 2] - 0.030, 0.004)
    d = both(d, -p[:, 1] - 0.120, 0.006)
    frame = box(p, (0, 0.028, 0.122), (0.062, 0.042, 0.016), 0.008)
    d = smooth(0.006, d, frame)
    return cut(d, box(p, (0, 0.028, 0.139), (0.052, 0.032, 0.008), 0.004), 0.002)


def bin_f(p):
    """An open-fronted parts bin, 100 x 60 x 140."""
    outer = both(box(p, (0, 0.034, 0), (0.050, 0.034, 0.072), 0.004), (p[:, 1] - 0.036) * 0.82 + (p[:, 2] - 0.050) * 0.57, 0.004)
    inner = box(p, (0, 0.045, 0), (0.0475, 0.042, 0.0690), 0.003)
    lip = box(p, (0, 0.034, 0.069), (0.044, 0.004, 0.004), 0.002)
    return np.minimum(cut(outer, inner, 0.001), lip)


def roller_f(p):
    """A tool cabinet on castors."""
    d = box(p, (0, 0.55, 0), (0.36, 0.42, 0.23), 0.010)
    d = cut(d, box(p, (0, 0.55, 0.235), (0.325, 0.390, 0.030), 0.005), 0.003)
    y = 0.932
    for h in (0.036, 0.036, 0.036, 0.055, 0.055, 0.080, 0.080):
        y -= h
        d = np.minimum(d, box(p, (0, y, 0.215), (0.318, h - 0.004, 0.022), 0.005))
        d = np.minimum(d, box(p, (0, y + h - 0.013, 0.243), (0.290, 0.005, 0.011), 0.004))
        y -= h
    d = np.minimum(d, box(p, (0, 0.978, 0), (0.365, 0.010, 0.235), 0.006))
    for x in (-0.30, 0.30):
        for z in (-0.17, 0.17):
            d = np.minimum(d, cyl(p, (x, 0.058, z), 0, 0.058, 0.018, 0.008))
            d = np.minimum(d, box(p, (x, 0.112, z), (0.03, 0.018, 0.045), 0.004))
    grip = capsule(p, (0.415, 0.86, -0.16), (0.415, 0.86, 0.16), 0.012)
    for z in (-0.15, 0.15):
        grip = np.minimum(grip, capsule(p, (0.35, 0.86, z), (0.415, 0.86, z), 0.010))
    return np.minimum(d, grip)


def wood_material():
    n = 1024
    x, y = np.meshgrid(np.linspace(0, 2.1, n), np.linspace(0, 0.76, n))
    q = np.stack([x * 0.10, y, 0 * x], -1).reshape(-1, 3).astype(np.float32)
    plank = np.floor(y / 0.095).astype(int)
    rng = np.random.default_rng(2)
    q = q + np.stack([rng.random(9)[plank.reshape(-1)] * 9, 0 * x.reshape(-1), 0 * x.reshape(-1)], 1).astype(np.float32)
    grain, fine = fbm(q, 60.0, 4, 400).reshape(n, n), fbm(q, 420.0, 3, 410).reshape(n, n)
    stain = fbm(np.stack([x, y, 0 * x], -1).reshape(-1, 3).astype(np.float32), 7.0, 5, 420).reshape(n, n)
    col = linear(0xB0895A) * (0.62 + 0.45 * grain + 0.25 * fine)[..., None] * (rng.uniform(0.82, 1.1, 9)[plank])[..., None]
    dark = np.clip(ramp(stain, 0.50, 0.68) * 0.75, 0, 1)[..., None]
    col = col * (1 - dark) + linear(0x3A2C20) * dark
    gap = (np.abs(y / 0.095 - np.round(y / 0.095)) < 0.012)[..., None]
    col = np.where(gap, col * 0.25, col)
    rough = 0.52 + 0.3 * fine - 0.15 * dark[..., 0]
    m = tp.MeshStandardMaterial(color=0xffffff, roughness=1.0)
    m.map = s.texture(np.clip(np.rint(s.srgb(col) * 255), 0, 255).astype(np.uint8), True)
    m.roughness_map = s.texture(np.clip(np.rint(np.stack([rough] * 3, -1) * 255), 0, 255).astype(np.uint8), False)
    return m


def pegboard_material(w=2.1, h=0.95):
    nx, ny = 2048, 1024
    x, y = np.meshgrid((np.arange(nx) + .5) / nx * w, (np.arange(ny) + .5) / ny * h)
    p = 0.038
    r = np.hypot(x - (np.floor(x / p) + .5) * p, y - (np.floor(y / p) + .5) * p)
    hole = 1 - ramp(r, 0.0044, 0.0060)
    q = np.stack([x, y, 0 * x], -1).reshape(-1, 3).astype(np.float32)
    a = fbm(q, 8.0, 5, 430).reshape(x.shape)
    col = linear(0x8C979A) * (0.75 + 0.45 * a)[..., None]
    col = col * (1 - hole)[..., None] + 0.012 * hole[..., None]
    rim = np.exp(-((r - 0.0062) / 0.0012) ** 2) * 0.10
    m = tp.MeshStandardMaterial(color=0xffffff, roughness=0.5)
    m.map = s.texture(np.clip(np.rint(s.srgb(col + rim[..., None]) * 255), 0, 255).astype(np.uint8), True)
    return m


def drawing():
    """A sheet with the propeller drawn on it."""
    import propeller as pr
    img = Image.new("RGB", (1190, 842), (236, 234, 224))
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(rb.FONT, 26)
    ink = (38, 52, 84)
    d.rectangle((24, 24, 1166, 818), outline=ink, width=3)
    d.rectangle((800, 700, 1166, 818), outline=ink, width=3)
    d.text((816, 712), "PROPELLER  4 BLADES", font=font, fill=ink)
    d.text((816, 746), "D 1800   P 1550   NAB", font=font, fill=ink)
    d.text((816, 780), "SCALE 1:5", font=font, fill=ink)
    c, k = np.array([400, 420]), 370
    for b in range(4):
        r = np.linspace(pr.HUB, pr.TIP_R, 60)
        a, e = pr.section(r, 0.0), pr.section(r[::-1], 0.5)
        o = np.concatenate([a, e])[:, [0, 2]]
        t = b * math.pi / 2
        o = o @ np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
        d.line([tuple(v) for v in (c + o * k)], fill=ink, width=3)
        for q in (0.35, 0.5, 0.65, 0.8):
            u = np.linspace(0, 0.5, 20)
            o = pr.section(q, u)[:, [0, 2]] @ np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
            d.line([tuple(v) for v in (c + o * k)], fill=(120, 130, 150), width=1)
    for r in (pr.HUB, 0.075):
        d.ellipse((*(c - r * k), *(c + r * k)), outline=ink, width=3)
    d.line((40, 420, 780, 420), fill=(150, 60, 50), width=1)
    d.line((400, 45, 400, 800), fill=(150, 60, 50), width=1)
    for i in range(6):
        u = np.linspace(0, 1, 60)
        o = pr.section(0.25 + 0.12 * i, u)
        a = np.stack([np.arctan2(o[:, 2], o[:, 0]) * (0.25 + 0.12 * i), -o[:, 1]], 1)
        d.line([tuple(v) for v in (np.array([980, 110 + 95 * i]) + (a - a.mean(0)) * 330)], fill=ink, width=2)
    m = tp.MeshStandardMaterial(color=0xffffff, roughness=0.85, side=tp.Side.Double)
    m.map = s.texture(np.asarray(img)[::-1], True)
    return m


def bench():
    g = tp.Group()
    at(g, baked("bench", bench_f, (-1.06, -0.002, -0.37), (1.06, 0.89, 0.37), clean(0x3E5664, 71, -1.5), 0.0060, 2048))
    top = rb._solid(tp.BoxGeometry(2.14, 0.042, 0.76), wood_material())
    at(g, top, 0, 0.904, 0)
    board = rb._solid(tp.BoxGeometry(2.1, 0.95, 0.012), pegboard_material())
    at(g, board, 0, 1.47, -0.372)
    steel, dark = rb.standard(0x596469, 0.45, 0.4), rb.standard(0x23272A, 0.5)
    for x in (-1.03, 1.03):
        at(g, rb._solid(tp.BoxGeometry(0.045, 1.14, 0.05), steel), x, 1.49, -0.375)
    at(g, rb._solid(tp.BoxGeometry(2.12, 0.035, 0.05), steel), 0, 1.96, -0.375)
    chrome = rb.bare_metal((0.60, 0.60, 0.60), 0.26, 72)
    front = -0.366

    def peg(x, y):
        at(g, rb._solid(tp.CylinderGeometry(0.0028, 0.0028, 0.045, 10), rb.standard(0xB9B9B5, 0.3, 1.0)), x, y, front + 0.022, math.pi / 2 - 0.12)

    sp = baked("spanner", spanner_f, (-0.018, -0.093, -0.006), (0.018, 0.090, 0.006), chrome, 0.0009, 512, 0.0001)
    for k in range(11):
        size = 0.85 + 0.105 * k
        x = -0.98 + 0.052 * k + 0.0019 * k * k
        peg(x, 1.875)
        at(g, again(sp), x, 1.875 - 0.071 * size, front + 0.020, 0.03, 0, 0.012 * (-1) ** k, size)
    head = baked("hammer", hammer_f, (-0.065, 0.110, -0.018), (0.055, 0.150, 0.018), rb.bare_metal((0.42, 0.42, 0.43), 0.38, 73), 0.0012, 512, 0.0001)
    ash = baked("shaft", shaft_f, (-0.016, -0.168, -0.012), (0.016, 0.135, 0.012), rb.moulded(0xA87B48, 0.55, 74), 0.0016, 512, 0.0001)
    for k, (x, size) in enumerate(((0.06, 1.0), (0.20, 1.18), (0.36, 0.85))):
        peg(x - 0.03, 1.795)
        peg(x + 0.03, 1.795)
        for m in (head, ash):
            at(g, again(m), x, 1.82 - 0.13 * size, front + 0.034, 0, 0, 0.02 * (k - 1), size)
    # Screwdrivers in a rack.
    at(g, rb._solid(tp.BoxGeometry(0.42, 0.012, 0.045), steel), 0.72, 1.80, front + 0.025)
    for k in range(8):
        x, col = 0.55 + 0.048 * k, (0xB3261E, 0xB3261E, 0xD99A1B, 0x1F1F1F, 0xB3261E, 0x24517A, 0xD99A1B, 0x1F1F1F)[k]
        P = rb.lathe([(0, 0), (0, 0.006), (0.004, 0.0095), (0.03, 0.0125), (0.075, 0.0110), (0.088, 0.0125), (0.095, 0.010), (0.097, 0)], 20, 0.5)
        h = rb._solid(s.geometry(P[0], P[1], P[2]), rb.standard(col, 0.35))
        at(g, h, x, 1.806, front + 0.027, 0, 0, math.pi / 2, 0.9 + 0.05 * (k % 3))
        at(g, rb._solid(tp.CylinderGeometry(0.0030, 0.0030, 0.12 + 0.012 * k, 10), rb.standard(0xC9C9C6, 0.25, 1.0)), x, 1.745 - 0.006 * k, front + 0.027)
    # Bins in two rows.
    cup = {c: baked(f"bin_{c:06x}", bin_f, (-0.052, -0.002, -0.074), (0.052, 0.070, 0.075), rb.moulded(c, 0.42, 75), 0.0014, 512, 0.0002) for c in (0xA32A20, 0x1F4E79, 0xC98A12)}
    rng = np.random.default_rng(6)
    for row in range(2):
        for k in range(9):
            c = (0xA32A20, 0x1F4E79, 0xC98A12)[(k // 3 + row) % 3]
            x, y = 0.02 + 0.112 * k, 1.34 - 0.135 * row
            at(g, again(cup[c]), x, y, front + 0.082, 0.10)
            for _ in range(7):
                b = rb._solid(tp.CylinderGeometry(0.007, 0.007, 0.03, 6), rb.standard(0xA9A59A, 0.35, 1.0))
                at(g, b, x + rng.uniform(-.034, .034), y + rng.uniform(.012, .034), front + 0.082 + rng.uniform(-.03, .04), rng.uniform(0, 3), rng.uniform(0, 3), rng.uniform(0, 3))
    # The drawing, held by magnets, a corner come loose.
    n = 14
    v, u = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    lift = 0.045 * np.clip(u + (1 - v) - 1.25, 0, 1) ** 1.5 * 2 + 0.003 * np.sin(5 * u + 3 * v)
    P = np.stack([(u - .5) * 0.594, (v - .5) * 0.42, lift + 0.002], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    q = (i * n + j).reshape(-1)
    idx = np.concatenate([np.stack([q, q + 1, q + n], 1), np.stack([q + 1, q + n + 1, q + n], 1)])
    at(g, rb._solid(s.geometry(P, idx, None, np.stack([u, v], -1).reshape(-1, 2)), drawing()), -0.62, 1.33, front + 0.008, 0, 0, 0.015)
    for dx, dy in ((-0.28, 0.19), (0.28, 0.19), (-0.28, -0.19)):
        at(g, rb._solid(tp.CylinderGeometry(0.011, 0.011, 0.008, 20), rb.standard(0xB3261E, 0.35)), -0.62 + dx, 1.33 + dy, front + 0.014, math.pi / 2)

    # On the top.
    y = 0.925
    at(g, baked("vice", vice_f, (-0.105, -0.002, -0.13), (0.105, 0.172, 0.245), clean(0x2B5C86, 76, 0.4), 0.0024, 1024, 0.0002), -0.80, y, 0.175, 0, 0, 0, 1.25)
    at(g, baked("grinder", grinder_f, (-0.14, -0.064, -0.07), (0.17, 0.04, 0.155), rb.moulded(0x2E6E78, 0.45, 77), 0.0016, 1024, 0.0002), 0.12, y + 0.066, 0.10, 0, 0.6)
    shell = at(g, baked("helmet", helmet_f, (-0.13, -0.13, -0.035), (0.13, 0.165, 0.145), rb.moulded(0x1B1D20, 0.30, 78, 0.0), 0.0022, 1024, 0.0002), 0.62, y + 0.120, 0.02, -0.18, -0.35)
    glass = tp.MeshPhysicalMaterial(color=0x06140C, roughness=0.05, clearcoat=1.0, clearcoat_roughness=0.03)
    at(shell, rb._solid(tp.BoxGeometry(0.102, 0.062, 0.002), glass), 0, 0.028, 0.1325)
    for k, (x, z, r, h, c) in enumerate(((-0.42, -0.22, 0.036, 0.15, 0x9FA3A0), (-0.33, -0.25, 0.033, 0.20, 0xA32A20), (-0.25, -0.21, 0.033, 0.20, 0x24517A), (0.36, -0.24, 0.045, 0.12, 0xC9A227), (0.93, -0.2, 0.05, 0.17, 0x4A5A4E))):
        P = rb.lathe([(0, 0), (0, r - 0.003), (0.003, r), (h - 0.012, r), (h - 0.004, r * 0.90), (h, r * 0.55), (h + 0.018, r * 0.5), (h + 0.020, 0)], 40, 0.5)
        at(g, rb._solid(s.geometry(P[0], P[1], P[2]), rb.standard(c, 0.32, 0.2)), x, y, z, 0, 0, math.pi / 2)
    P = rb.lathe([(0, 0), (0, 0.036), (0.004, 0.040), (0.092, 0.041), (0.095, 0.039), (0.093, 0.0365), (0.010, 0.0355), (0.009, 0)], 48, 0.6)
    at(g, rb._solid(s.geometry(P[0], P[1], P[2]), rb.standard(0xDAD8CE, 0.22)), -0.10, y, 0.22, 0, 0, math.pi / 2)
    at(g, rb._solid(tp.TorusGeometry(0.024, 0.005, 12, 32), rb.standard(0xDAD8CE, 0.22)), -0.057, y + 0.048, 0.22)
    for k in range(4):
        at(g, again(sp), -0.32 + 0.09 * k, y + 0.006, 0.24 + 0.02 * (k % 2), math.pi / 2, 0, 0.5 + 0.35 * k, 1.1 + 0.12 * k)
    # Under it: a crate, wire on its drum, and a cylinder of blocks.
    at(g, rb._solid(tp.BoxGeometry(0.42, 0.20, 0.36), rb.standard(0x8A6A45, 0.75)), -0.68, 0.302, 0.02, 0, 0.06)
    P = rb.lathe([(-0.10, 0.02), (-0.10, 0.15), (-0.09, 0.15), (-0.09, 0.11), (0.09, 0.11), (0.09, 0.15), (0.10, 0.15), (0.10, 0.02)], 56, 0.5)
    at(g, rb._solid(s.geometry(P[0], P[1], P[2]), rb.standard(0xA9763B, 0.38, 0.9)), -0.12, 0.352, 0.04, 0, 0.5)
    # A lamp on an arm.
    joints = [(0.98, y, -0.30), (0.98, y + 0.32, -0.32), (0.70, y + 0.58, -0.12)]
    for a, b in zip(joints, joints[1:]):
        P, N = rb.tube(np.linspace(a, b, 6), 0.008, 14)
        g.add(rb._solid(s.geometry(P, rb.tube_index(6), N), dark))
    P = rb.lathe([(-0.02, 0.012), (0.0, 0.028), (0.05, 0.036), (0.12, 0.085), (0.123, 0.085), (0.118, 0.080), (0.05, 0.030)], 48, 0.5)
    hood = rb._solid(s.geometry(P[0], P[1], P[2]), rb.standard(0x2D6A4A, 0.32))
    at(g, hood, 0.70, y + 0.58, -0.12, 0, 0, -math.pi / 2 - 0.35)
    glow = tp.MeshStandardMaterial(color=0x111111)
    glow.emissive, glow.emissive_intensity = tp.Color(1.0, 0.80, 0.55), 30.0
    at(hood, tp.Mesh(tp.SphereGeometry(0.026, 20, 14), glow), 0.055, 0, 0)
    return g


# --------------------------------------------------------------------------- #
# Printed things
# --------------------------------------------------------------------------- #

def font(size):
    return ImageFont.truetype(rb.FONT, max(int(size), 6))


def decal(w, h, paint, dots=1400, rough=0.45, clear=False, glow=0.0, dirt=0.25, seed=0):
    """A printed sheet w by h metres. `paint(draw, W, H)` draws it; `clear` leaves only the print, `glow` lights it."""
    W, H = int(w * dots), int(h * dots)
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0) if clear else (226, 226, 220, 255))
    paint(ImageDraw.Draw(img), W, H)
    a = np.asarray(img)[::-1].astype(np.float32)
    if dirt and not glow:
        y, x = np.mgrid[0:H, 0:W].astype(np.float32) / dots
        n = fbm(np.stack([x + seed, y, 0 * x], -1).reshape(-1, 3), 30.0, 4, 700 + seed).reshape(H, W, 1)
        a[..., :3] = a[..., :3] * (1 - dirt * ramp(n, 0.4, 0.8)) + 60 * dirt * ramp(n, 0.4, 0.8)
        if clear:
            a[..., 3:] *= 1 - 0.8 * ramp(n, 0.62, 0.68)
    a = np.clip(np.rint(a), 0, 255).astype(np.uint8)
    m = tp.MeshStandardMaterial(color=0xffffff, roughness=rough)
    if glow:
        m.color = tp.Color(0.012, 0.013, 0.015)
        m.emissive, m.emissive_intensity = tp.Color(1, 1, 1), glow
        m.emissive_map = s.texture(np.ascontiguousarray(a[..., :3]), True)
    else:
        m.map = s.texture(a if clear else np.ascontiguousarray(a[..., :3]), True)
    if clear:
        m.transparent, m.depth_write = True, False
        m.polygon_offset, m.polygon_offset_factor, m.polygon_offset_units = True, -2, -2
    out = tp.Mesh(tp.PlaneGeometry(w, h), m)
    out.receive_shadow = True
    return out


def hmi(which=0):
    """What the controller shows: the program, the weld's current and voltage, soft keys."""
    rng = np.random.default_rng(40 + which)

    def paint(d, W, H):
        ink, dim, ground, field = (206, 214, 218), (112, 126, 134), (20, 27, 33), (33, 43, 51)
        d.rectangle((0, 0, W, H), fill=ground)
        u = H / 100
        d.rectangle((0, 0, W, 11 * u), fill=(46, 60, 71))
        d.text((3 * u, 1.6 * u), "TR 240" if which == 0 else "POSITIONER", font=font(7.5 * u), fill=ink)
        d.rectangle((W * .36, 1.8 * u, W * .52, 9.4 * u), fill=(54, 122, 74))
        d.text((W * .39, 2.1 * u), "AUTO", font=font(6.4 * u), fill=(232, 240, 232))
        d.text((W * .80, 2.1 * u), "07:42", font=font(6.4 * u), fill=ink)
        d.rectangle((2 * u, 14 * u, W * .50, 84 * u), fill=field)
        rows = ["12  PTP HOME", "13  ARC ON  S=14", "14  LIN P118  V=8", "15  WEAVE  A=1.8", "16  LIN P119  V=8", "17  LIN P120  V=8", "18  LAYER +1", "19  LOOP 184", "20  ARC OFF"]
        for i, r in enumerate(rows):
            y = (16 + 7.4 * i) * u
            if i == 4:
                d.rectangle((2 * u, y - .4 * u, W * .50, y + 6.8 * u), fill=(168, 112, 28))
            d.text((4 * u, y), r, font=font(5.2 * u), fill=(250, 246, 236) if i == 4 else ink if i > 1 else dim)
        for k, (name, value, c) in enumerate((("CURRENT  A", "186", (222, 160, 54)), ("VOLTAGE  V", "21.4", (96, 176, 206)))):
            y0 = (14 + 36 * k) * u
            d.rectangle((W * .53, y0, W - 2 * u, y0 + 34 * u), fill=field)
            d.text((W * .55, y0 + 1.5 * u), name, font=font(4.8 * u), fill=dim)
            d.text((W * .80, y0 + 1.0 * u), value, font=font(8 * u), fill=c)
            x = np.linspace(W * .55, W - 4 * u, 90)
            z = np.convolve(rng.normal(size=98), np.ones(9) / 9, "valid")
            d.line([(a, y0 + (22 - 9 * b) * u) for a, b in zip(x, z)], fill=c, width=max(int(.7 * u), 1))
        for k, name in enumerate(("PROG", "JOG", "WELD", "TOOL", "ALARM")):
            x0 = (2 + 32.2 * k) * u * (W / H) / 1.64
            d.rectangle((x0, 87 * u, x0 + 28 * u * (W / H) / 1.64, 98 * u), fill=(62, 78, 90))
            d.text((x0 + 3 * u, 89.2 * u), name, font=font(5.4 * u), fill=ink)
    return decal(0.30, 0.19, paint, 2400, 0.10, glow=0.62)


def rating(lines, w=0.10, h=0.06):
    """A plate of rolled aluminium with the maker's figures."""
    def paint(d, W, H):
        d.rectangle((0, 0, W, H), fill=(150, 151, 148))
        d.rectangle((W * .03, H * .05, W * .97, H * .95), outline=(40, 42, 44), width=max(W // 120, 1))
        for i, r in enumerate(lines):
            d.text((W * .07, H * (.10 + .84 * i / len(lines))), r, font=font(H * (.70 if i == 0 else .56) / len(lines)), fill=(28, 30, 32))
    return decal(w, h, paint, 4000, 0.38)


def warning(size, text="!"):
    def paint(d, W, H):
        d.rectangle((0, 0, W, H), fill=(206, 158, 34))
        k = W / 100
        d.polygon([(50 * k, 10 * k), (92 * k, 86 * k), (8 * k, 86 * k)], fill=(24, 24, 24))
        d.polygon([(50 * k, 24 * k), (80 * k, 79 * k), (20 * k, 79 * k)], fill=(206, 158, 34))
        d.polygon([(54 * k, 36 * k), (41 * k, 60 * k), (50 * k, 60 * k), (45 * k, 76 * k), (61 * k, 53 * k), (52 * k, 53 * k), (58 * k, 36 * k)], fill=(24, 24, 24))
    return decal(size, size, paint, 3000, 0.45)


def pictogram(kind, size):
    """The signs every works has: where the extinguisher hangs, and that a mask is worn."""
    def paint(d, W, H):
        k = W / 100
        white = (222, 221, 214)
        if kind == "extinguisher":
            d.rectangle((0, 0, W, H), fill=(148, 34, 28))
            d.rounded_rectangle((46 * k, 36 * k, 70 * k, 90 * k), 6 * k, fill=white)
            d.pieslice((46 * k, 25 * k, 70 * k, 49 * k), 180, 360, fill=white)
            d.rectangle((54 * k, 17 * k, 62 * k, 28 * k), fill=white)
            d.line((56 * k, 19 * k, 78 * k, 12 * k), fill=white, width=int(4 * k))
            d.line((56 * k, 22 * k, 78 * k, 24 * k), fill=white, width=int(4 * k))
            d.arc((30 * k, 18 * k, 62 * k, 74 * k), 95, 268, fill=white, width=int(4 * k))
            d.polygon([(20 * k, 88 * k), (10 * k, 70 * k), (17 * k, 54 * k), (20 * k, 66 * k), (25 * k, 46 * k), (31 * k, 62 * k), (35 * k, 56 * k), (38 * k, 74 * k), (32 * k, 88 * k)], fill=white)
        else:
            d.rectangle((0, 0, W, H), fill=(214, 213, 206))
            d.ellipse((3 * k, 3 * k, 97 * k, 97 * k), fill=(34, 74, 112))
            d.ellipse((33 * k, 14 * k, 67 * k, 54 * k), fill=white)
            d.pieslice((18 * k, 58 * k, 82 * k, 122 * k), 180, 360, fill=white)
            d.rounded_rectangle((33 * k, 26 * k, 67 * k, 70 * k), 5 * k, fill=(34, 74, 112), outline=white, width=int(3 * k))
            d.rectangle((40 * k, 34 * k, 60 * k, 45 * k), fill=white)
    g = tp.Group()
    at(g, rb._solid(tp.BoxGeometry(size + 0.008, size + 0.008, 0.003), rb.standard(0x9A9C97, 0.45)))
    at(g, decal(size, size, paint, 900, 0.42), 0, 0, 0.0022)
    return g


def lettered(text, tall, colour, dots=2400, seed=0):
    """Letters on their own, as cut from film."""
    f = font(tall * dots * 1.35)
    x0, y0, x1, y1 = f.getbbox(text)
    return decal((x1 - x0 + 8) / dots, (y1 - y0 + 8) / dots, lambda d, W, H: d.text((4 - x0, 4 - y0), text, font=f, fill=colour + (255,)), dots, 0.5, True, seed=seed)


def paper(seed, w=0.21, h=0.297):
    """A sheet of the day's work: a heading, a table filled in by hand."""
    rng = np.random.default_rng(seed)

    def paint(d, W, H):
        d.rectangle((0, 0, W, H), fill=(218, 217, 208))
        d.text((W * .08, H * .05), ("WELD LOG", "PROPELLER 4B-1800", "WPS 7-114")[seed % 3], font=font(H * .038), fill=(40, 42, 46))
        for i in range(17):
            y = H * (.14 + .046 * i)
            d.line((W * .08, y, W * .92, y), fill=(140, 142, 144), width=1)
            if i < 10 + seed % 5:
                for j in range(4):
                    x = W * (.10 + .21 * j)
                    pts = [(x + W * .014 * q, y + H * (.024 + .008 * rng.normal())) for q in range(int(rng.integers(3, 8)))]
                    d.line(pts, fill=(44, 58, 116), width=max(int(W * .004), 1))
        for j in range(5):
            x = W * (.08 + .21 * j)
            d.line((x, H * .14, x, H * .876), fill=(140, 142, 144), width=1)
    return decal(w, h, paint, 1500, 0.8, seed=seed)


class Clock(tp.Group):
    """A works clock. ``set(hours)``."""

    def __init__(self, radius=0.17):
        super().__init__()

        def paint(d, W, H):
            c, r = W / 2, W * .487
            for k in range(60):
                a = k * math.pi / 30
                q = .86 if k % 5 else .78
                d.line((c + r * q * math.sin(a), c - r * q * math.cos(a), c + r * .93 * math.sin(a), c - r * .93 * math.cos(a)), fill=(30, 30, 30), width=int(W * (.005 if k % 5 else .013)))
            for k in range(1, 13):
                a, f = k * math.pi / 6, font(W * .085)
                x0, y0, x1, y1 = f.getbbox(str(k))
                d.text((c + r * .63 * math.sin(a) - (x0 + x1) / 2, c - r * .63 * math.cos(a) - (y0 + y1) / 2), str(k), font=f, fill=(30, 30, 30))
        face = decal(2 * radius, 2 * radius, paint, 1500, 0.35, True, dirt=0.0)
        case = rb.lathe([(-0.03, 0), (-0.03, radius), (0.012, radius + 0.004), (0.016, radius), (0.014, radius - 0.008), (0.0, radius - 0.012)], 64, 0.5)
        at(self, rb._solid(s.geometry(case[0], case[1], case[2]), rb.standard(0x2A2D30, 0.4)), 0, 0, 0, 0, -math.pi / 2)
        disc = rb._solid(tp.CylinderGeometry(radius - 0.004, radius - 0.004, 0.002, 64), rb.standard(0xC9C8C0, 0.5))
        at(self, disc, 0, 0, 0.002, math.pi / 2)
        at(self, face, 0, 0, 0.0045)
        self.hands = []
        for long, wide, z in ((radius * .52, 0.012, 0.006), (radius * .80, 0.008, 0.008)):
            g = tp.Group()
            at(g, rb._solid(tp.BoxGeometry(wide, long, 0.0015), rb.standard(0x151617, 0.5)), 0, long * .40, z)
            self.add(g)
            self.hands.append(g)

    def set(self, hours):
        for g, a in zip(self.hands, (hours / 12, hours)):
            g.rotation.z = -2 * math.pi * a


# --------------------------------------------------------------------------- #
# Up the walls and under the roof
# --------------------------------------------------------------------------- #

def pipe(points, radius, material, corner=0.12):
    """A pipe round square corners."""
    pts = [np.asarray(p, float) for p in points]
    line = [pts[0]]
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        u, v = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
        t = np.linspace(0, 1, 9)[:, None]
        line += list((1 - t) ** 2 * (b + u * corner) + 2 * t * (1 - t) * b + t ** 2 * (b + v * corner))
    line = np.array(line + [pts[-1]])
    P, N = rb.tube(line, radius, 18)
    return rb._solid(s.geometry(P, rb.tube_index(len(line), 18), N), material)


def sign(text, colour, w=0.32, h=0.32, shape="round"):
    k = 512
    img = Image.new("RGB", (k, int(k * h / w)), (238, 238, 234))
    d = ImageDraw.Draw(img)
    H = img.size[1]
    if shape == "round":
        d.ellipse((26, 26, k - 26, k - 26), fill=colour)
        f = ImageFont.truetype(rb.FONT, 190)
    elif shape == "warn":
        d.rectangle((0, 0, k, H), fill=(210, 164, 40))
        d.polygon([(k // 2, 40), (k - 40, k - 60), (40, k - 60)], outline=(20, 20, 20), width=30)
        f = ImageFont.truetype(rb.FONT, 230)
    else:
        d.rectangle((0, 0, k, H), fill=colour)
        f = ImageFont.truetype(rb.FONT, int(H * 0.5))
    x0, y0, x1, y1 = f.getbbox(text)
    c = (20, 20, 20) if shape == "warn" else (245, 245, 240)
    d.text(((k - x1 - x0) / 2, (H - y1 - y0) / 2 + (34 if shape == "warn" else 0)), text, font=f, fill=c)
    m = tp.MeshStandardMaterial(color=0xffffff, roughness=0.4)
    m.map = s.texture(np.asarray(img)[::-1], True)
    g = tp.Group()
    at(g, rb._solid(tp.BoxGeometry(w + 0.01, h + 0.01, 0.004), rb.standard(0xBFC0BC, 0.4)))
    at(g, tp.Mesh(tp.PlaneGeometry(w, h), m), 0, 0, 0.0025)
    return g


def services(z=-9.84, x0=-17.4, x1=17.4):
    """Along the back wall under the windows: a cable ladder, pipes with drops, boxes, an extinguisher."""
    g = tp.Group()
    galv = rb.standard(0xA7ABA9, 0.42, 0.85)
    L = x1 - x0
    for dz in (0.02, 0.32):
        at(g, rb._solid(tp.BoxGeometry(L, 0.055, 0.006), galv), (x0 + x1) / 2, 2.78, z + dz)
    n = int(L / 0.30)
    rung = tp.InstancedMesh(tp.BoxGeometry(0.03, 0.012, 0.30), galv, n)
    M = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
    M[:, 0, 3], M[:, 1, 3], M[:, 2, 3] = x0 + 0.15 + 0.30 * np.arange(n), 2.762, z + 0.17
    rung.set_matrices(M)
    rung.cast_shadow = rung.receive_shadow = True
    g.add(rung)
    rng = np.random.default_rng(31)
    X = np.linspace(x0, x1, 120)
    for k in range(9):
        r = rng.uniform(0.008, 0.017)
        line = np.stack([X, 2.77 + r + 0.006 * np.sin(X * 1.7 + k) * 0 + 0 * X, z + 0.05 + 0.029 * k + 0.006 * np.sin(X * rng.uniform(.5, 1.4) + k)], 1)
        P, N = rb.tube(line, r, 10)
        g.add(rb._solid(s.geometry(P, rb.tube_index(120, 10), N), rb.standard(int(rng.choice([0x17191A, 0x222527, 0x2A2D2F, 0x7A3A18, 0x3C4A55])), 0.6)))
    blue, green, yellow = (rb.standard(c, 0.48) for c in (0x3A627F, 0x557258, 0xAA8A34))
    for y, r, m in ((2.52, 0.030, blue), (2.40, 0.038, green), (2.27, 0.024, yellow)):
        g.add(pipe([(x0, y, z + 0.09), (x1, y, z + 0.09)], r, m))
        for x in np.arange(x0 + 0.8, x1, 2.0):
            at(g, rb._solid(tp.BoxGeometry(0.03, 2.5 * r, 0.12), galv), x, y, z + 0.05)
    brass = rb.standard(0xB9A779, 0.38, 1.0)
    for x, y, r, m in ((-5.2, 2.52, 0.018, blue), (-0.9, 2.52, 0.018, blue), (0.9, 2.27, 0.018, yellow), (5.6, 2.52, 0.018, blue), (6.3, 2.40, 0.022, green), (-10.6, 2.40, 0.022, green)):
        g.add(pipe([(x, y, z + 0.09), (x, y, z + 0.17), (x, 1.20, z + 0.17)], r, m, 0.05))
        at(g, rb._solid(tp.SphereGeometry(r * 1.7, 20, 14), brass), x, 1.36, z + 0.17)
        at(g, rb._solid(tp.BoxGeometry(0.10, 0.012, 0.018), rb.standard(0xA3231B, 0.4)), x + 0.04, 1.36 + r * 1.9, z + 0.17)
        at(g, rb._solid(tp.CylinderGeometry(r * 0.8, r * 1.2, 0.07, 16), brass), x, 1.17, z + 0.17)
    grey = rb.standard(0x9FA29D, 0.5)
    for x, w, h in ((-5.55, 0.36, 0.5), (-4.3, 0.36, 0.5), (2.0, 0.6, 0.8), (3.0, 0.4, 0.5), (7.6, 0.5, 0.8)):
        at(g, rb._solid(tp.BoxGeometry(w, h, 0.18), grey), x, 1.55, z + 0.10)
        at(g, rb._solid(tp.BoxGeometry(w - 0.03, h - 0.03, 0.012), rb.standard(0xA9ACA6, 0.46)), x, 1.55, z + 0.198)
        at(g, rb._solid(tp.CylinderGeometry(0.016, 0.016, 0.02, 18), rb.standard(0x222527, 0.4)), x + w / 2 - 0.05, 1.55, z + 0.21, math.pi / 2)
        g.add(pipe([(x, 1.55 + h / 2, z + 0.10), (x, 2.72, z + 0.10)], 0.016, galv))
        at(g, warning(0.11), x - w / 4 + 0.02, 1.55 + h / 4, z + 0.2055)
    for x in (-3.4, 8.7):
        P = rb.lathe([(0, 0), (0, 0.07), (0.02, 0.08), (0.42, 0.08), (0.50, 0.035), (0.54, 0.03), (0.58, 0.03), (0.58, 0)], 40, 0.6)
        at(g, rb._solid(s.geometry(P[0], P[1], P[2]), rb.standard(0x94241D, 0.34)), x, 0.85, z + 0.13, 0, 0, math.pi / 2)
        g.add(pipe([(x, 1.40, z + 0.13), (x + 0.10, 1.40, z + 0.16), (x + 0.11, 0.98, z + 0.17)], 0.009, rb.standard(0x151617, 0.5), 0.03))
        at(g, pictogram("extinguisher", 0.24), x, 1.90, z + 0.03)
    at(g, pictogram("mask", 0.40), -2.1, 2.02, z + 0.03)
    at(g, sign("CELL 2", (28, 74, 116), 1.1, 0.34, "plate"), 0.45, 1.98, z + 0.03)
    return g


def duct():
    """A spiral duct on hangers, and the arm that draws the fume off."""
    g = tp.Group()
    zinc = rb.standard(0xB9BEBE, 0.34, 0.9)
    prof = []
    x = -17.0
    while x < 17.0:
        prof += [(x, 0.26), (x + 0.115, 0.26), (x + 0.120, 0.265), (x + 0.130, 0.265), (x + 0.135, 0.26)]
        x += 0.14
    P = rb.lathe(prof, 48, 0.3)
    at(g, rb._solid(s.geometry(P[0], P[1], P[2]), zinc), 0, 6.02, -8.55)
    for x in np.arange(-16, 17, 2.0):
        at(g, rb._solid(tp.CylinderGeometry(0.006, 0.006, 0.7, 8), zinc), x, 6.55, -8.55)
        P = rb.lathe([(-0.02, 0.272), (0.02, 0.272)], 48)
        at(g, rb._solid(s.geometry(P[0], P[1], P[2]), zinc), x, 6.02, -8.55)
    # The extraction arm: two pipes and a hood over the table's far side.
    a = [np.array(v) for v in ((3.1, 5.78, -8.55), (3.1, 3.75, -8.3), (2.75, 3.35, -6.5), (2.35, 2.55, -5.35))]
    skin = rb.standard(0x8D9292, 0.42, 0.7)
    black = rb.standard(0x1B1D1F, 0.6)
    for p, q in zip(a, a[1:]):
        P, N = rb.tube(np.linspace(p, q, 12), 0.080, 28)
        g.add(rb._solid(s.geometry(P, rb.tube_index(12, 28), N), skin))
    for p, q, c in zip(a, a[1:], a[2:]):
        u, v = (p - q) / np.linalg.norm(p - q), (c - q) / np.linalg.norm(c - q)
        t = np.linspace(0, 1, 90)[:, None]
        line = (1 - t) ** 2 * (q + u * 0.22) + 2 * t * (1 - t) * q + t ** 2 * (q + v * 0.22)
        P, N = rb.tube(line, 0.096, 28, 0.010, 0.022)
        g.add(rb._solid(s.geometry(P, rb.tube_index(90, 28), N), black))
    P = rb.lathe([(-0.06, 0.082), (0.0, 0.085), (0.16, 0.21), (0.20, 0.215), (0.202, 0.210), (0.16, 0.203), (0.0, 0.078)], 56, 0.4)
    hood = rb._solid(s.geometry(P[0], P[1], P[2]), rb.standard(0x2B3136, 0.5))
    d = np.array([-0.42, -0.86, 0.30])
    d /= np.linalg.norm(d)
    y = np.cross([0, 0, 1.0], d)
    y /= np.linalg.norm(y)
    rb._place(hood, np.stack([d, y, np.cross(d, y)], 1), a[-1])
    g.add(hood)
    return g


def crane(x=6.4):
    """An overhead crane that spans the hall, its hook hanging."""
    g = tp.Group()
    yellow, dark, steel = rb.standard(0xB58A24, 0.5), rb.standard(0x2B2F32, 0.5), rb.standard(0x55626A, 0.5)
    for z in (-9.45, 9.45):
        for y, w, h in ((5.92, 0.20, 0.02), (6.05, 0.014, 0.24), (6.18, 0.20, 0.02)):
            at(g, rb._solid(tp.BoxGeometry(34.8, h, w), steel), 0, y, z)
        at(g, rb._solid(tp.BoxGeometry(34.8, 0.03, 0.05), rb.standard(0x9B9D9B, 0.3, 1.0)), 0, 6.205, z)
        at(g, rb._solid(tp.BoxGeometry(2.6, 0.24, 0.20), yellow), x, 6.36, z)
        for dx in (-1.05, 1.05):
            at(g, rb._solid(tp.CylinderGeometry(0.11, 0.11, 0.09, 32), dark), x + dx, 6.33, z, math.pi / 2)
    for dx in (-0.42, 0.42):
        at(g, rb._solid(tp.BoxGeometry(0.24, 0.50, 18.8), yellow), x + dx, 6.24, 0)
        for y in (5.98, 6.50):
            at(g, rb._solid(tp.BoxGeometry(0.30, 0.018, 18.8), yellow), x + dx, y, 0)
    zt = -2.6
    at(g, rb._solid(tp.BoxGeometry(1.15, 0.10, 1.0), yellow), x, 6.56, zt)
    at(g, rb._solid(tp.CylinderGeometry(0.20, 0.20, 0.75, 40), dark), x, 6.30, zt, math.pi / 2)
    for dx in (-0.045, 0.045):
        for dz in (-0.05, 0.05):
            at(g, rb._solid(tp.CylinderGeometry(0.006, 0.006, 2.35, 8), rb.standard(0x3A3C3D, 0.5, 0.8)), x + dx, 5.02, zt + dz)
    at(g, baked("hook", hook_f, (-0.13, -0.46, -0.10), (0.13, 0.16, 0.10), clean(0xD7A016, 81, -1.0), 0.0040, 1024), x, 3.82, zt)
    text = sign("SWL 5 t", (30, 30, 30), 1.3, 0.32, "plate")
    at(g, text, x - 0.545, 6.24, 1.6, 0, -math.pi / 2)
    return g


def hook_f(p):
    block = box(p, (0, 0.04, 0), (0.095, 0.115, 0.060), 0.03)
    block = smooth(0.01, block, cyl(p, (0, 0.05, 0), 2, 0.075, 0.085, 0.010))
    neck = cyl(p, (0, -0.125, 0), 1, 0.024, 0.085, 0.004)
    q = p - s.vec(0, -0.300, 0)
    a = np.arctan2(q[:, 1], q[:, 0])
    ring = np.hypot(np.hypot(q[:, 0], q[:, 1]) - 0.080, q[:, 2]) - (0.024 - 0.006 * np.cos(a + 1.6))
    mouth = np.maximum(0.028 - q[:, 0], -q[:, 1])  # the quarter that is left open
    return smooth(0.012, smooth(0.02, block, neck), cut(ring, mouth, 0.006))


def grime_map(runs=False):
    """Dust and handling for whatever stands still, laid on from three sides: 0.5 changes nothing. `runs`: with
    what water and years have drawn down a wall."""
    n = 1024
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    u, v = np.meshgrid(a, a)  # noise on a torus has no seams
    q = np.stack([np.cos(u) * (3 + np.cos(v)), np.sin(u) * (3 + np.cos(v)), np.sin(v) + 7], -1).reshape(-1, 3).astype(np.float32)
    big, mid, fine = (fbm(q, f, 5, 960 + i).reshape(n, n) for i, f in enumerate((0.8, 4.0, 22.0)))
    d = 0.5 + 0.55 * (big - 0.5) + 0.45 * (mid - 0.5) + 0.30 * (fine - 0.5)
    d -= 0.22 * ramp(mid + 0.4 * (fine - 0.5), 0.60, 0.70)
    if runs:
        c = np.stack([np.cos(a), np.sin(a), 0 * a + 3], -1).astype(np.float32)
        streak = np.repeat((0.6 * fbm(c, 9.0, 3, 975) + 0.4 * fbm(c, 40.0, 3, 978))[None], n, 0)
        d = 0.5 + 0.7 * (d - 0.5) - 0.50 * ramp(streak + 0.35 * (big - 0.5), 0.54, 0.74) * (0.35 + 0.9 * mid)
    out = np.stack([d * 1.02, d, d * 0.97], -1)
    return s.texture(np.clip(np.rint(out * 255), 0, 255).astype(np.uint8), False)


def drum(colour, seed):
    prof = [(0, 0), (0, 0.270), (0.010, 0.290), (0.022, 0.290), (0.028, 0.283)]
    for c in (0.30, 0.58):
        prof += [(c - 0.022, 0.283), (c - 0.008, 0.294), (c + 0.008, 0.294), (c + 0.022, 0.283)]
    prof += [(0.852, 0.283), (0.858, 0.290), (0.870, 0.290), (0.878, 0.284), (0.876, 0.276), (0.858, 0.272), (0.858, 0)]
    P, T, N, _ = rb.lathe(prof, 72, 0.5)
    y = np.linspace(0, 0.88, 512)
    a = np.linspace(0, 2 * math.pi, 1024)
    A, Y = np.meshgrid(a, y)
    q = np.stack([0.29 * np.cos(A), Y, 0.29 * np.sin(A)], -1).reshape(-1, 3).astype(np.float32)
    n, m2 = fbm(q, 9.0, 5, seed).reshape(A.shape), fbm(q, 55.0, 4, seed + 5).reshape(A.shape)
    col = linear(colour) * (0.75 + 0.5 * n)[..., None]
    rust = ramp(n + 0.35 * (m2 - 0.5) + 0.12 * (Y < 0.05), 0.66, 0.72)[..., None]
    col = col * (1 - rust) + linear(0x5E3A24) * (0.7 + 0.6 * m2)[..., None] * rust
    mat = tp.MeshStandardMaterial(color=0xffffff, roughness=0.42)
    mat.map = s.texture(np.clip(np.rint(s.srgb(col) * 255), 0, 255).astype(np.uint8), True)
    V = np.stack([np.tile(np.linspace(0, 1, 73), len(P) // 73), P[:, 0] / 0.88], 1)
    g = tp.Group()
    at(g, rb._solid(s.geometry(P, T, N, V), mat), 0, 0, 0, 0, 0, math.pi / 2)
    return g


def finished_propeller(blade, hub, material):
    """One that is done, waiting on its pallet."""
    g = tp.Group()
    at(g, tp.create_pallet(tp.LoadKind.Empty, 0.0, 3))
    for dx in (-0.25, 0.25):
        at(g, rb._solid(tp.BoxGeometry(0.10, 0.10, 0.7), rb.standard(0x9A7748, 0.8)), dx, 0.195, 0)
    body = tp.Group()
    at(g, body, 0, 0.435, 0)
    h = again(hub)
    h.rotation.z = math.pi / 2
    body.add(h)
    for k in range(4):
        arm = tp.Group()
        arm.rotation.y = k * math.pi / 2
        for x in blade:
            arm.add(rb._solid(x, material))
        body.add(arm)
    return g


def trees(seed=5):
    """The tops of birches and spruces beyond the windows."""
    g = tp.Group()
    rng = np.random.default_rng(seed)
    kinds = []
    for preset, sd in ((2, 4), (1, 9), (2, 11), (4, 6)):
        p = tp.TreeParams()
        tp.apply_tree_preset(preset, p)
        if hasattr(p, "seed"):
            p.seed = sd
        level = tp.make_tree(p)[1]
        box3 = level["trunk"].get_attribute("position")
        kinds.append((level, float(box3[:, 1].max())))
    spots = [[] for _ in kinds]
    for side in (-1, 1):
        for x in np.arange(-44, 45, 3.4):
            k = int(rng.integers(len(kinds)))
            tall = rng.uniform(6.8, 9.6)
            spots[k].append((x + rng.uniform(-1.2, 1.2), side * rng.uniform(27, 40), tall / kinds[k][1], rng.uniform(0, 6.28)))
    for (level, _), where in zip(kinds, spots):
        M = np.zeros((len(where), 4, 4), np.float32)
        for i, (x, z, k, a) in enumerate(where):
            c, sn = math.cos(a) * k, math.sin(a) * k
            M[i] = [[c, 0, sn, x], [0, k, 0, -0.05], [-sn, 0, c, z], [0, 0, 0, 1]]
        for part in ("trunk", "foliage"):
            if level[part] is None or not len(where):
                continue
            if part == "foliage":
                level[part + "_material"].color = tp.Color(0.66, 0.60, 0.52)
            m = tp.InstancedMesh(level[part], level[part + "_material"], len(where))
            m.set_matrices(M)
            m.cast_shadow = False
            g.add(m)
    return g
