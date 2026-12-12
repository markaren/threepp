"""The longship's timber: hull, posts, ribs, deck, mast and fittings as meshes by material.

Lines after the Gokstad ship (built about 890, found 1880): 23 m long, 5.2 m broad, 2.1 m from keel to rail, clinker
planking of thin strakes riveted along their laps on light ribs, the same at both ends. Her own frame: +z toward the
bow, +y up, y = 0 the waterline she is drawn for, x across (+x is her port side).
"""
import math

import numpy as np

from meshkit import Kit, smooth_path, unit

STRAKES, PLANK, LAP = 14, 0.028, 0.045
# The midship half section from keel to rail (x, y), and where each of those lines ends on the stem (z, y).
SECTION = np.array([[0.07, -0.93], [0.36, -0.87], [0.86, -0.75], [1.36, -0.56], [1.81, -0.28], [2.16, 0.07], [2.40, 0.46],
                    [2.53, 0.84], [2.59, 1.16]])
STEM = np.array([[8.1, -0.95], [8.85, -0.89], [9.60, -0.69], [10.27, -0.32], [10.82, 0.19], [11.24, 0.84], [11.50, 1.52],
                 [11.65, 2.16], [11.71, 2.72]])
DECK = 0.22
BAYS = np.arange(-8, 9) * 1.0            # the ribs' places along her
MAST_Z = 0.5


_U = np.linspace(0, 1, 400)
_smoothed = {}                           # SECTION and STEM, once


def _curve(table, v):
    """A table's rows over its own length, read at v in 0..1 (monotone cubic by Catmull-Rom, resampled)."""
    c = _smoothed.get(id(table))
    if c is None:
        c = _smoothed[id(table)] = smooth_path(table, 400)
    return np.stack([np.interp(v, _U, c[:, k]) for k in range(2)], -1)


def surface(v, w):
    """The moulded surface: v from keel (0) to rail (1), w from the stern post (-1) to the stem (1), the +x side."""
    v, w = np.broadcast_arrays(np.asarray(v, float), np.asarray(w, float))
    m, e = _curve(SECTION, np.clip(v, 0, 1.2)), _curve(STEM, np.clip(v, 0, 1.2))
    a = np.abs(w)
    p = 1.75 + 0.75 * v                     # the low strakes are finer at the ends than the high ones
    x = m[..., 0] * np.maximum(1 - a ** p, 0) ** (1.22 - 0.22 * v) + 0.045 * a ** 10
    y = m[..., 1] + (e[..., 1] - m[..., 1]) * a ** (3.1 - 0.3 * v)
    return np.stack([x, y, w * e[..., 0]], -1)


def normal(v, w, h=1e-3):
    v, w = np.broadcast_arrays(np.asarray(v, float), np.asarray(w, float))
    a = surface(np.minimum(v + h, 1), w) - surface(np.maximum(v - h, 0), w)
    b = surface(v, np.minimum(w + h, 0.9995)) - surface(v, np.maximum(w - h, -0.9995))
    n = unit(np.cross(a, b))
    return np.where(n[..., :1] < 0, -n, n)


def at_height(y, z, inside=PLANK + 0.01):
    """The half breadth inside the planking at height y and length z."""
    v = np.linspace(0.02, 1, 200)
    e = _curve(STEM, v)[:, 0]
    s = surface(v, np.clip(z / e, -0.999, 0.999))
    return max(float(np.interp(y, s[:, 1], s[:, 0])) - inside, 0.0)


def mirror(P, side):
    return P * np.array([side, 1, 1])


def planking(kit, rng):
    w = np.sin(np.linspace(-1, 1, 141) * np.pi / 2) * 0.35 + np.linspace(-1, 1, 141) * 0.65
    edge = np.linspace(0, 1, STRAKES + 1) ** 0.94
    rivets = []
    for side in (1, -1):
        for k in range(STRAKES):
            v0, v1 = edge[k], edge[k + 1]
            lap = 0.012 if k == 0 else LAP / 3.9
            rows = np.array([v0 - lap, v0 + 0.25 * (v1 - v0), v0 + 0.62 * (v1 - v0), v1])
            off = np.array([PLANK * 1.02, PLANK * 0.72, PLANK * 0.34, 0.0])
            V, W = np.meshgrid(np.clip(rows, 0, 1), w, indexing="ij")
            S, N = surface(V, W), normal(V, W)
            fade = (1 - np.abs(w) ** 14)[None, :, None]               # flush into the rabbet at the posts
            O = S + N * off[:, None, None] * fade
            # Planks: three or four lengths to a strake, each its own timber.
            cuts = np.sort(rng.uniform(-0.75, 0.75, 3))
            piece = np.searchsorted(cuts, w)
            tone = 0.80 + 0.34 * rng.random(5)[piece]
            shift = rng.uniform(0, 9, (5, 2))[piece]
            z = S[0, :, 2]
            uv = np.stack([np.linspace(0, 0.3, 4)[:, None] + shift[None, :, 0], (z + shift[:, 1])[None, :].repeat(4, 0)], -1) / 1.6
            # A scarf between two lengths is a dark line across the strake.
            near = np.min(np.abs(w[:, None] - cuts[None, :]), 1)
            tone = np.where(near < 0.006, tone * 0.45, tone)
            C = np.repeat(tone[None, :], 4, 0) * np.array([0.78, 1.0, 1.04, 0.92])[:, None]   # the lap shades the plank under it
            kit.grid("hull", mirror(O, side), uv, C, out=mirror(N, side))
            if k:                                                      # the plank's lower edge, proud of the strake below
                E = np.stack([S[0] - N[0] * 0.002 * fade[0], O[0]])
                down = np.broadcast_to(np.array([0.0, -1.0, 0.0]), E.shape)
                kit.grid("hull", mirror(E, side), uv[:2] + 0.37, np.full(E.shape[:2], 0.42), out=mirror(down, side))
                # Clench nails along the lap, a hand and a half apart.
                s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(O[0], axis=0), axis=1))])
                at = np.interp(np.arange(0.25, s[-1] - 0.2, 0.19) + 0.05 * rng.random(), s, w)
                vr = np.full_like(at, v0 + 0.10 * (v1 - v0))
                nr = normal(vr, at)
                rivets.append(np.concatenate([mirror(surface(vr, at) + nr * PLANK * 0.95, side), mirror(nr, side)], 1))
        # Inside: one skin (the laps hardly show past the ribs and the dark).
        V, W = np.meshgrid(np.linspace(0, 1, 30), w, indexing="ij")
        S, N = surface(V, W), normal(V, W)
        uv = np.stack([V * 4.0, S[..., 2] / 1.0], -1) / 1.6
        band = (np.floor(V * STRAKES) * 0.618) % 1
        kit.grid("hull", mirror(S - N * PLANK * 0.6, side), uv, 0.55 + 0.25 * band, out=mirror(-N, side))
        # The rail along the top strake.
        R = surface(np.full_like(w, 1.0), w)
        path = mirror(R, side) + np.array([side * 0.004, 0.012, 0])
        kit.sweep("timber", path[2:-2], [(-0.062, -0.03), (0.062, -0.03), (0.066, 0.0), (0.05, 0.034), (-0.05, 0.034), (-0.066, 0.0)],
                  tile=1.6, C=(0.95, 0.95, 0.95))
    return np.concatenate(rivets)


def posts(kit):
    """Keel and the two posts. Returns where the head and the tail stand on them."""
    z = np.linspace(-8.3, 8.3, 60)
    path = np.stack([np.zeros(60), -1.02 + 0.0011 * z ** 2 * 0, z], 1)
    kit.sweep("timber", path, [(-0.075, -0.11), (0.075, -0.11), (0.095, 0.10), (-0.095, 0.10)], tile=1.6, C=(0.7,) * 3)
    bow = np.array([[8.0, -1.03], [8.9, -0.98], [9.72, -0.76], [10.42, -0.36], [10.98, 0.18], [11.40, 0.84], [11.67, 1.54], [11.82, 2.20],
                    [11.90, 2.85], [11.92, 3.40], [11.98, 3.85]])
    stern = np.array([[8.0, -1.03], [8.9, -0.98], [9.72, -0.76], [10.42, -0.36], [10.98, 0.18], [11.40, 0.84], [11.67, 1.54], [11.84, 2.20],
                      [11.93, 2.85], [11.90, 3.45], [11.72, 4.00], [11.36, 4.42], [10.88, 4.58], [10.42, 4.42], [10.22, 4.02],
                      [10.36, 3.66], [10.68, 3.58], [10.84, 3.80], [10.72, 4.00]])
    for pts, sign in ((bow, 1), (stern, -1)):
        c = smooth_path(pts, 150)
        path = np.stack([np.zeros(150), c[:, 1], sign * c[:, 0]], 1)
        s = np.linspace(0, 1, 150)
        if sign > 0:
            deep = np.interp(s, [0, 0.35, 0.8, 1], [1.0, 1.15, 0.92, 0.80])
            wide = np.interp(s, [0, 0.35, 0.8, 1], [1.0, 1.0, 0.95, 0.92])
        else:
            deep = np.interp(s, [0, 0.25, 0.55, 0.75, 1], [1.0, 1.15, 0.85, 0.55, 0.20])
            wide = np.interp(s, [0, 0.25, 0.55, 0.75, 1], [1.0, 1.0, 0.9, 0.8, 0.5])
        # Eased edges and a carved hollow down each flank.
        sec = np.array([(-0.045, -0.17), (0.045, -0.17), (0.085, -0.11), (0.066, -0.05), (0.066, 0.05), (0.085, 0.11), (0.045, 0.17), (-0.045, 0.17),
                        (-0.085, 0.11), (-0.066, 0.05), (-0.066, -0.05), (-0.085, -0.11)])
        kit.sweep("timber", path, sec, up=np.stack([np.zeros(150), -np.gradient(path[:, 2]), np.gradient(path[:, 1])], 1), tile=1.6,
                  C=(0.9,) * 3, scale=np.stack([wide, deep], 1))
    return (0.0, 3.85, 11.98), (0.0, 4.0, -10.72)


def inside(kit, rng):
    tone = lambda lo=0.75, hi=1.1: np.full(3, rng.uniform(lo, hi))
    for z in np.concatenate([BAYS, [-9.0, 9.0]]):
        e = lambda v: _curve(STEM, v)[..., 0]
        v = np.linspace(0.03, 0.97 if int(round(z)) % 2 == 0 else 0.70, 34)
        w = np.clip(z / e(v), -0.99, 0.99)
        S = surface(v, w) - normal(v, w) * (PLANK + 0.055)
        S[:, 2] = z
        half = S[S[:, 0] > 0.04]
        path = smooth_path(np.vstack([mirror(half[::-1], -1), half]), 60)
        kit.sweep("timber", path, [(-0.045, -0.06), (0.045, -0.06), (0.045, 0.05), (0.03, 0.065), (-0.03, 0.065), (-0.045, 0.05)],
                  up=(0, 0, 1), tile=1.6, C=tone())
        yb = DECK - 0.10 + (0.30 if abs(z) > 7.5 else 0.0)
        b = at_height(yb, z) - 0.03
        if b > 0.25:
            kit.board("timber", (-b, yb, z), (b, yb, z), 0.15, 0.16, tile=1.6, C=tone(), chamfer=0.015, uv0=rng.uniform(0, 5, 2), bow=0.015, n=8)
            # Knees up the sides from the beam's ends.
            if int(round(z)) % 2 == 0:
                for s in (-1, 1):
                    ys = np.linspace(yb + 0.04, yb + 0.72, 9)
                    k = np.array([[s * (at_height(y, z) - 0.05 - 0.16 * (1 - t) ** 2), y, z] for y, t in zip(ys, np.linspace(0, 1, 9))])
                    kit.sweep("timber", k, [(-0.04, -0.05), (0.04, -0.05), (0.04, 0.05), (-0.04, 0.05)], up=(0, 0, 1), tile=1.6, C=tone())
    # Under the deck: the bilge, ballast stones and bottom boards in the dark (a closed floor: what is under it is the sea).
    for z0, z1, y in ((-7.02, 7.02, DECK - 0.045), (-10.95, -6.98, DECK + 0.255), (6.98, 10.95, DECK + 0.255)):
        z = np.linspace(z0, z1, 60)
        b = np.array([at_height(y, q) for q in z]) + 0.02
        across = np.linspace(-1, 1, 7)
        kit.grid("timber", np.stack([np.stack([s * b, np.full_like(b, y), z], -1) for s in across], 0),
                 np.stack([np.stack([s * b, z], -1) for s in across], 0), out=np.tile([0, 1.0, 0], (7, 60, 1)), C=(0.16, 0.14, 0.12))
    for s in (-1, 1):                                                # and a board across the step at each end
        zc = s * 7.0
        b = at_height(DECK + 0.14, zc) - 0.03
        kit.board("deck", (-b, DECK + 0.14, zc), (b, DECK + 0.14, zc), 0.03, 0.33, tile=1.6, C=tone(0.7, 0.9), uv0=rng.uniform(0, 5, 2))
    # The deck: loose boards from beam to beam, a step up at each end.
    for z0, z1 in [(-9.4, -8.0), *zip(BAYS[:-1], BAYS[1:]), (8.0, 9.4)]:
        zc = 0.5 * (z0 + z1)
        y = DECK + (0.30 if abs(zc) > 7.4 else 0.0)
        b = min(at_height(y, z0), at_height(y, z1)) - 0.04
        x = -b
        while x < b - 0.09:
            wide = min(rng.uniform(0.17, 0.29), b - x)
            xc = x + wide / 2
            if not (abs(xc) < 0.34 and abs(zc - MAST_Z) < 2.0):
                j = rng.uniform(-0.006, 0.006, 2)
                kit.board("deck", (xc, y + j[0], z0 + 0.012), (xc, y + j[1], z1 - 0.012), wide - rng.uniform(0.006, 0.016), 0.026, tile=1.6,
                          C=tone(0.62, 1.12), chamfer=0.004, uv0=rng.uniform(0, 7, 2))
            x += wide
    # The mast fish: the great block on the deck beams the mast steps through, like a fish with its tail split.
    z = np.linspace(MAST_Z - 2.0, MAST_Z + 2.0, 40)
    s = (z - MAST_Z) / 2.0
    wide = 0.33 * np.sqrt(np.clip(1 - np.abs(s) ** 2.4, 0.02, 1))
    high = 0.22 * np.clip(1 - 0.75 * np.abs(s) ** 1.6, 0.1, 1)
    kit.sweep("timber", np.stack([np.zeros(40), np.full(40, DECK + 0.02), z], 1),
              [(-1, -0.2), (1, -0.2), (1, 0.45), (0.72, 0.9), (0.3, 1.0), (-0.3, 1.0), (-0.72, 0.9), (-1, 0.45)],
              tile=1.6, C=(0.85,) * 3, scale=np.stack([wide, high], 1))


def spars(kit):
    """The mast, in the ship's frame. (The yard swings: sail.py builds it.)"""
    y = np.linspace(-0.7, 11.6, 60)
    r = np.interp(y, [-0.7, 0.4, 6, 11.2, 11.6], [0.165, 0.165, 0.145, 0.095, 0.07])
    a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    kit.sweep("spar", np.stack([0 * y, y, np.full_like(y, MAST_Z)], 1), np.stack([np.cos(a), np.sin(a)], 1), up=(0, 0, 1), tile=1.6, flat=False,
              scale=r, C=(1.0,) * 3)
    for yb in (1.6, 4.4, 7.4, 10.4):                                  # rope bindings
        for k in range(5):
            t = np.linspace(0, 2 * np.pi, 25)
            rr = np.interp(yb, y, r) + 0.008
            kit.tube("rope", np.stack([rr * np.cos(t), np.full(25, yb + 0.022 * k), MAST_Z + rr * np.sin(t)], 1), 0.011, 6, 0.1, caps=False)


def steering_oar(kit):
    """On her starboard quarter (-x), where the word comes from: a broad blade, its shaft to the rail, the tiller inboard."""
    z0 = -8.0
    b = -at_height(0.9, z0, inside=-0.16)
    top, foot = np.array([b - 0.02, 2.05, z0 + 0.10]), np.array([b - 0.06, -1.95, z0 - 0.75])
    ax = unit(foot - top)
    fore = unit(np.array([0, 0, 1.0]) - ax * ax[2])
    t = np.linspace(0, 1, 50)
    path = top + (foot - top) * t[:, None]
    broad = np.interp(t, [0, 0.10, 0.42, 0.60, 0.92, 1.0], [0.085, 0.085, 0.10, 0.30, 0.34, 0.24])
    thick = np.interp(t, [0, 0.42, 0.60, 1.0], [0.08, 0.075, 0.045, 0.022])
    a = np.linspace(0, 2 * np.pi, 18, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    sec = np.stack([np.sign(c) * np.abs(c) ** 0.8, np.sign(s) * np.abs(s) ** 0.8], 1)
    side = np.cross(fore, ax)
    path = path - fore * np.interp(t, [0, 0.42, 1], [0, 0, 0.10])[:, None]
    kit.sweep("timber", path, sec[:, ::-1], up=np.broadcast_to(fore, path.shape), tile=1.6, flat=False, scale=np.stack([thick, broad], 1), C=(0.85,) * 3)
    tiller = np.array([top + ax * 0.16, top + ax * 0.16 + np.array([0.45, 0.05, 0.10]), top + ax * 0.18 + np.array([1.05, 0.02, 0.16])])
    kit.tube("timber", smooth_path(tiller, 14), np.linspace(0.035, 0.024, 14), 10, 1.6)
    for y in (0.95, 1.18):                                            # the withy and the boss it bears on
        q = top + ax * (top[1] - y) / -ax[1]
        r = np.array([0.10, 0.12])
        th = np.linspace(0, 2 * np.pi, 22)
        kit.tube("rope", q + np.stack([r[0] * np.cos(th), 0.03 * np.sin(th * 2), r[1] * np.sin(th)], 1), 0.018, 7, 0.1, caps=False)
    kit.tube("timber", np.array([[b + 0.10, 1.06, z0 + 0.02], [b - 0.02 + 0.09, 1.06, z0 + 0.02], [b + 0.30, 1.06, z0 + 0.02]]), [0.10, 0.12, 0.15], 12, 1.6)
    return top + ax * 0.18 + np.array([1.05, 0.02, 0.16])


def gear(kit, rng):
    """Oars lashed along the middle, the rowers' chests, a cask or two, a coil of line."""
    for k in range(10):
        x, y = -0.62 - 0.085 * (k % 5) + rng.normal(0, 0.012), DECK + 0.06 + 0.085 * (k // 5) + rng.normal(0, 0.006)
        z = -5.6 + rng.uniform(-0.35, 0.35)
        kit.tube("spar", np.stack([np.linspace(x, x + rng.normal(0, 0.05), 12), np.full(12, y), np.linspace(z, z + 4.6, 12)], 1),
                 np.linspace(0.036, 0.028, 12), 9, 1.6, C=(rng.uniform(0.8, 1.05),) * 3)
        kit.board("spar", (x, y, z + 4.55), (x + 0.02, y, z + 5.35), 0.145, 0.022, up=(0.25, 1, 0), tile=1.6, C=(rng.uniform(0.8, 1.05),) * 3)
    for side in (-1, 1):
        for z in np.arange(-6.5, 7.0, 1.0):
            if abs(z - MAST_Z) < 0.9 or rng.random() < 0.12:
                continue
            b = at_height(DECK + 0.1, z) - 0.36
            if b < 0.75:
                continue
            c = np.array([side * b, DECK + 0.02, z + rng.normal(0, 0.04)])
            tone = rng.uniform(0.6, 1.0)
            h, d, l = 0.33, 0.30, 0.62
            for dx, s in ((-d / 2, 1), (d / 2, -1)):
                kit.board("deck", c + (dx, h / 2, -l / 2), c + (dx, h / 2, l / 2), 0.02, h, tile=1.6, C=(tone,) * 3, uv0=rng.uniform(0, 5, 2))
            for dz in (-l / 2, l / 2):
                kit.board("deck", c + (-d / 2, h / 2, dz), c + (d / 2, h / 2, dz), 0.02, h, tile=1.6, C=(tone * 0.9,) * 3, uv0=rng.uniform(0, 5, 2))
            kit.board("deck", c + (0, h + 0.012, -l / 2 - 0.02), c + (0, h + 0.012, l / 2 + 0.02), d + 0.05, 0.026, tile=1.6, C=(tone * 1.1,) * 3,
                      uv0=rng.uniform(0, 5, 2), bow=0.012, n=5)
            for dz in (-0.2, 0.2):
                kit.board("iron", c + (-d / 2 - 0.012, h * 0.55, dz), c + (-d / 2 - 0.012, h + 0.026, dz), 0.032, 0.005, up=(1, 0, 0), tile=0.5)
    for x, z in ((0.62, 2.9), (0.95, 3.45), (-0.9, -2.2 + 5.6)):
        y = np.linspace(0, 0.62, 12)
        r = 0.20 + 0.055 * np.sin(np.pi * np.linspace(0, 1, 12))
        kit.tube("deck", np.stack([np.full(12, x), DECK + 0.015 + y, np.full(12, z)], 1), r, 22, 1.6, C=(0.72,) * 3, up=(0, 0, 1))
        for yy in (0.08, 0.20, 0.42, 0.54):
            rr = np.interp(yy, y, r) + 0.004
            kit.tube("iron", np.stack([np.full(2, x), DECK + 0.015 + yy + np.array([-0.018, 0.018]), np.full(2, z)], 1), rr, 22, 0.5, caps=False, up=(0, 0, 1))
    th = np.linspace(0, 2 * np.pi * 9, 260)
    r = 0.16 + 0.014 * (th / (2 * np.pi)) + 0.008 * np.sin(5.3 * th)
    kit.tube("rope", np.stack([0.75 + r * np.cos(th), DECK + 0.035 + 0.012 * np.sin(1.7 * th) + 0.006 * (th / 6.28), 6.0 + r * np.sin(th)], 1), 0.016, 6, 0.1)


def shields():
    """Where they hang: outside the rail, overlapping, yellow and black by turns as at Gokstad. (position, outward, kind)"""
    out = []
    rng = np.random.default_rng(890)
    e = float(_curve(STEM, 0.93)[0])
    for side in (1, -1):
        for k, z in enumerate(np.arange(-6.3, 6.4, 0.80)):
            if (side, k) in ((1, 11), (-1, 4)) or (side < 0 and z < -7):
                continue
            w = z / e
            n = normal(0.93, w)
            p = surface(0.93, w) + n * (PLANK + 0.075 + 0.02 * (k % 2))
            out.append((mirror(p, side), mirror(n, side), k % 2, rng.uniform(-0.25, 0.25)))
    return out
