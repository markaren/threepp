"""The hall the robot works in, on an early morning: its cell, its table and what stands about."""

from __future__ import annotations

import math
import os
import pathlib

import cv2
import numpy as np

import threepp as tp

import propeller as pr
import props
import robot as rb
import solid as s
from solid import both, box, capsule, cut, cyl, fbm, linear, ramp, smooth


def _data():
    """threepp_data's checkout. THREEPP_DATA_DIR wins; otherwise one beside this repository, or above it (a worktree)."""
    for p in [os.environ.get("THREEPP_DATA_DIR")] + [d / n for d in rb.REPO.parents for n in ("threepp_data", "threepp-data")]:
        if p and os.path.isdir(p):
            return pathlib.Path(p)
    raise SystemExit("no threepp_data beside this repository; set THREEPP_DATA_DIR to its checkout")


DATA = _data()

ROBOT = np.array([-1.15, 0.0, -4.0])   # its foot
PROP = np.array([1.20, 0.990, -4.0])   # the propeller's middle


# --------------------------------------------------------------------------- #
# The rotary table
# --------------------------------------------------------------------------- #

def pedestal(p):
    """Welded up of thick plate: a foot, a drum, gussets round it and a flange on top."""
    foot = box(p, (0, 0.0175, 0), (0.46, 0.0175, 0.46), 0.003)
    foot = both(foot, (np.abs(p[:, 0]) + np.abs(p[:, 2])) / math.sqrt(2) - 0.55, 0.003)
    d = smooth(0.012, foot, cyl(p, (0, 0.27, 0), 1, 0.235, 0.245, 0.002))
    d = smooth(0.009, d, cyl(p, (0, 0.512, 0), 1, 0.335, 0.014, 0.003))
    for k in range(8):
        a = k * math.pi / 4 + math.pi / 8
        c, sn = math.cos(a), math.sin(a)
        q = np.stack([p[:, 0] * c + p[:, 2] * sn, p[:, 1], -p[:, 0] * sn + p[:, 2] * c], 1)
        rib = both(box(q, (0.30, 0.27, 0), (0.125, 0.24, 0.0085), 0.002), (q[:, 0] - 0.425) * 0.968 + (q[:, 1] - 0.085) * 0.2506, 0.003)
        d = smooth(0.009, d, rib)
    d = np.minimum(d, cyl(p, (0, 0.552, 0), 1, 0.300, 0.026, 0.004))
    gear = np.minimum(box(p, (0.0, 0.25, 0.33), (0.13, 0.11, 0.07), 0.004), box(p, (0.0, 0.25, 0.3985), (0.121, 0.101, 0.005), 0.0015))
    return smooth(0.006, d, gear)


def plate(p):
    r = np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2)
    d = cyl(p, (0, 0.615, 0), 1, 0.46, 0.035, 0.0025)
    d = np.minimum(d, cyl(p, (0, 0.592, 0), 1, 0.40, 0.014, 0.004))
    a = np.arctan2(p[:, 2], p[:, 0])
    k = np.round(a / (math.pi / 4)) * math.pi / 4
    w = np.abs(-p[:, 0] * np.sin(k) + p[:, 2] * np.cos(k))
    slot = both(w - 0.011, 0.628 - p[:, 1], 0.001)
    slot = both(slot, 0.235 - r, 0.002)
    d = cut(d, slot, 0.0012)
    return cut(d, np.sqrt((r - 0.345) ** 2 + (p[:, 1] - 0.651) ** 2) - 0.005, 0.003)


def chuck(p):
    d = cyl(p, (0, 0.705, 0), 1, 0.205, 0.055, 0.003)
    d = smooth(0.006, d, cyl(p, (0, 0.665, 0), 1, 0.222, 0.015, 0.005))
    for k in range(3):
        a = k * 2 * math.pi / 3 + 0.4
        c, sn = math.cos(a), math.sin(a)
        q = np.stack([p[:, 0] * c + p[:, 2] * sn, p[:, 1], -p[:, 0] * sn + p[:, 2] * c], 1)
        d = cut(d, box(q, (0.14, 0.765, 0), (0.09, 0.03, 0.030), 0.003), 0.003)
        jaw = np.minimum(box(q, (0.165, 0.775, 0), (0.050, 0.030, 0.026), 0.0018), box(q, (0.196, 0.795, 0), (0.0185, 0.046, 0.024), 0.0018))
        d = np.minimum(d, jaw)
        d = cut(d, cyl(p, (0.21 * math.cos(a + 1.05), 0.71, 0.21 * math.sin(a + 1.05)), 1, 0.012, 0.012), 0.002)
    return d


def table_iron(x):
    """A machine's table: scraped iron, turned in rings, oiled and wiped for years, spattered with bronze."""
    p, n = x.p, x.n
    r = np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2)
    q = np.stack([r, 0 * r, 0 * r], 1).astype(np.float32)
    fine, wide = fbm(q, 900.0, 2, 200), fbm(q, 60.0, 3, 203)
    a, b, c = fbm(p, 5.0, 4, 201), fbm(p, 34.0, 4, 206), fbm(p, 210.0, 3, 208)
    col = np.array([0.235, 0.228, 0.215]) * (0.86 + 0.20 * a + 0.16 * (wide - 0.5) + 0.14 * (c - 0.5))[:, None]
    rough = 0.40 + 0.16 * (a - 0.5) + 0.14 * (fine - 0.5) + 0.16 * (b - 0.5)
    metal = np.ones(len(p), np.float32)
    height = 0.000012 * fine

    def lay(tone, k, rg, mt):
        nonlocal col, rough, metal
        col, rough, metal = col * (1 - k)[:, None] + tone * k[:, None], rough + (rg - rough) * k, metal + (mt - metal) * k
    # Brown where the rag does not reach, a film of oil and soot that thins outwards.
    lay(linear(0x3A2C20), np.clip(ramp(b + 0.5 * (a - 0.5), 0.52, 0.70) * 0.55 * np.exp(-np.maximum(r - 0.20, 0) / 0.30), 0, 0.7), 0.55, 0.45)
    lay(linear(0x241E18), np.clip(ramp(x.cavity, 0.10, 0.70) * 0.9, 0, 0.92), 0.70, 0.15)
    # Dragged over, this way and that.
    for i, t in enumerate((0.3, 1.1, 1.9, 2.6)):
        u, v = p[:, 0] * math.cos(t) + p[:, 2] * math.sin(t), p[:, 2] * math.cos(t) - p[:, 0] * math.sin(t)
        line = ramp(s.noise(np.stack([u * 9, v * 520, 0 * u + i], 1).astype(np.float32), 1.0, 214 + i), 0.94, 0.97) * ramp(n[:, 1], 0.6, 0.9)
        lay(np.array([0.42, 0.41, 0.39]), 0.55 * line, 0.30, 1.0)
        height = height - 0.00003 * line
    # Spatter from the weld.
    dots = ramp(s.noise(p, 190.0, 210), 0.885, 0.915) * ramp(n[:, 1], 0.5, 0.9)
    lay(np.array([0.36, 0.22, 0.11]), dots, 0.42, 1.0)
    height = height + 0.00035 * dots
    lay(np.array([0.46, 0.45, 0.43]), 0.75 * ramp(x.fine + 0.6 * (b - 0.5), 0.75, 0.95), 0.27, 1.0)
    return col, rough, metal, height


def black_steel(x):
    """The chuck: blackened, bright again where hands and shafts have worn it; its jaws ground."""
    p, n = x.p, x.n
    r = np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2)
    ring = fbm(np.stack([r, p[:, 1], 0 * r], 1).astype(np.float32) * [1, 0.0, 1], 700.0, 2, 220)
    a, b, c = fbm(p, 9.0, 4, 221), fbm(p, 55.0, 4, 225), fbm(p, 240.0, 3, 229)
    col = np.array([0.105, 0.100, 0.096]) * (0.75 + 0.35 * a + 0.30 * (c - 0.5))[:, None]
    rough = 0.36 + 0.22 * (a - 0.5) + 0.14 * (b - 0.5) + 0.10 * (ring - 0.5)
    metal = np.ones(len(p), np.float32)

    def lay(tone, k, rg, mt):
        nonlocal col, rough, metal
        col, rough, metal = col * (1 - k)[:, None] + tone * k[:, None], rough + (rg - rough) * k, metal + (mt - metal) * k
    jaw = ((p[:, 1] > 0.7605) & (r > 0.11)).astype(np.float32)
    lines = fbm(p * np.array([90, 900, 90], np.float32), 1.0, 2, 233)
    lay(np.array([0.30, 0.292, 0.275]) * (0.80 + 0.40 * b)[:, None], jaw, 0.33, 1.0)
    rough = rough + 0.10 * (lines - 0.5) * jaw
    worn = ramp(x.fine + 0.35 * x.edge + 0.7 * (b - 0.5), 0.72, 0.98)
    lay(np.array([0.43, 0.42, 0.40]), 0.85 * worn, 0.28, 1.0)
    lay(linear(0x5A3A24), 0.45 * ramp(b + 0.4 * (a - 0.5), 0.60, 0.72) * (1 - worn), 0.62, 0.3)
    lay(linear(0x1C1713), np.clip(ramp(x.cavity, 0.10, 0.70) * 0.9, 0, 0.92), 0.70, 0.1)
    dots = ramp(s.noise(p, 230.0, 236), 0.90, 0.925) * ramp(n[:, 1], 0.4, 0.8)
    lay(np.array([0.36, 0.22, 0.11]), dots, 0.42, 1.0)
    dust = ramp(n[:, 1], 0.5, 0.95) * (0.12 + 0.35 * a)
    lay(linear(0x6E655A), dust, 0.75, 0.2)
    return col, rough, metal, 0.00025 * dots + 0.000008 * ring + 0.00001 * c


class Table(tp.Group):
    """The table under the propeller; ``turn`` is what goes round with it."""

    def __init__(self):
        super().__init__()
        paint = rb.painted(linear(0x545E61), seed=21, wear=0.9, foot=0.0)
        self.add(s.to_mesh(s.bake("pedestal", pedestal, (-0.47, -0.005, -0.47), (0.47, 0.58, 0.47), paint, 0.0042, 0.0002, 3072, _stamp(pedestal, rb.painted)),
                           clearcoat=0.2, clearcoat_roughness=0.4))
        put = props.at
        put(self, props.rating(("ROTARY TABLE  RT 1500", "MAX  1500 kg    0.8 rpm", "Nr  0417      1998"), 0.14, 0.075), 0.0, 0.29, 0.4045)
        put(self, props.warning(0.055), -0.085, 0.20, 0.4045)
        up, out = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
        hold = [(np.array([x * a, 0.035, z * b]), up, 1.9, 5 * x + 3 * z + a) for x in (-1, 1) for z in (-1, 1) for a, b in ((0.385, 0.215), (0.215, 0.385))]
        hold += [(np.array([0.318 * math.cos(a), 0.526, 0.318 * math.sin(a)]), up, 0.75, 1.9 * a) for a in np.arange(24) * math.pi / 12]
        hold += [(np.array([x * 0.108, 0.25 + y * 0.088, 0.4035]), out, 0.45, x + 2 * y) for x in (-1, 1) for y in (-1, 1)]
        self.add(rb.bolts(hold))
        self.turn = tp.Group()
        self.add(self.turn)
        self.turn.add(s.to_mesh(s.bake("plate", plate, (-0.47, 0.575, -0.47), (0.47, 0.655, 0.47), table_iron, 0.0026, 0.0002, 3072, _stamp(plate, table_iron))))
        self.turn.add(s.to_mesh(s.bake("chuck", chuck, (-0.23, 0.645, -0.23), (0.23, 0.88, 0.23), black_steel, 0.0018, 0.0002, 2048, _stamp(chuck, black_steel))))


def _stamp(*fs):
    import hashlib
    import inspect
    return hashlib.sha1("".join(inspect.getsource(f) for f in fs).encode()).hexdigest()


# --------------------------------------------------------------------------- #
# Things round the cell
# --------------------------------------------------------------------------- #

def cabinet_f(p):
    """The controller: a cupboard with a door, a vent and a plinth."""
    d = box(p, (0, 0.95, 0), (0.40, 0.85, 0.28), 0.008)
    door = box(p, (0, 0.97, 0.285), (0.375, 0.79, 0.012), 0.006)
    d = np.minimum(d, door)
    d = np.minimum(d, box(p, (0, 0.06, 0), (0.37, 0.06, 0.25), 0.004))
    for k in range(9):
        d = cut(d, box(p, (0.0, 0.32 + 0.026 * k, 0.300), (0.22, 0.0055, 0.008), 0.003), 0.003)
    d = smooth(0.004, d, box(p, (0.335, 1.05, 0.305), (0.014, 0.075, 0.012), 0.006))
    return smooth(0.004, d, box(p, (-0.08, 1.42, 0.298), (0.19, 0.13, 0.008), 0.004))


def source_f(p):
    """The welding power source on its trolley."""
    d = box(p, (0, 0.52, 0), (0.17, 0.33, 0.33), 0.020)
    d = cut(d, box(p, (0, 0.70, 0.335), (0.135, 0.10, 0.012), 0.008), 0.004)
    for k in range(10):
        d = cut(d, box(p, (0.17, 0.36 + 0.028 * k, -0.02), (0.006, 0.007, 0.21), 0.003), 0.003)
        d = cut(d, box(p, (-0.17, 0.36 + 0.028 * k, -0.02), (0.006, 0.007, 0.21), 0.003), 0.003)
    for z in (-0.24, 0.24):
        d = smooth(0.012, d, capsule(p, (0, 0.85, z), (0, 0.92, z), 0.014))
    d = smooth(0.012, d, capsule(p, (0, 0.92, -0.24), (0, 0.92, 0.24), 0.015))
    d = np.minimum(d, box(p, (0, 0.165, 0), (0.20, 0.02, 0.38), 0.008))
    for x in (-0.19, 0.19):
        for z in (-0.28, 0.28):
            d = np.minimum(d, cyl(p, (x, 0.075, z), 0, 0.075, 0.022, 0.012))
    for x in (-0.07, 0.07):
        d = np.minimum(d, cyl(p, (x, 0.36, 0.345), 2, 0.026, 0.022, 0.005))
    return d


def drive_f(p):
    """The table's drive: a cupboard with two doors and louvres high up."""
    d = box(p, (0, 0.95, 0), (0.40, 0.85, 0.28), 0.006)
    for x in (-0.19, 0.19):
        d = np.minimum(d, box(p, (x, 0.97, 0.284), (0.1835, 0.79, 0.012), 0.004))
        for k in range(7):
            d = cut(d, box(p, (x, 1.44 + 0.024 * k, 0.298), (0.11, 0.0050, 0.008), 0.002), 0.002)
    for x in (-0.034, 0.034):
        d = smooth(0.003, d, box(p, (x, 1.02, 0.301), (0.011, 0.085, 0.010), 0.005))
    return np.minimum(d, box(p, (0, 0.06, 0), (0.37, 0.06, 0.25), 0.004))


def placed(paint, *others):
    """`paint`, and another one wherever its place says: (where, paint)..."""
    def f(x):
        out = list(paint(x))
        for where, other in others:
            k = np.broadcast_to(np.asarray(where(x.p), np.float32), (len(x.p),))
            out = [a * (1 - (k[:, None] if a.ndim == 2 else k)) + b * (k[:, None] if a.ndim == 2 else k) for a, b in zip(out, other(x))]
        return tuple(out)
    return f


def source_paint():
    black, rubber = rb.moulded(0x1B1D1F, 0.50, 43), rb.moulded(0x1C1C1B, 0.80, 44, 0.0)
    brass = rb.bare_metal((0.62, 0.52, 0.29), 0.38, 45)
    return placed(two_tone(0x24282A, 0x7A382C, 0.245, 41),
                  (lambda p: (np.abs(p[:, 0]) < 0.139) & (p[:, 2] > 0.300) & (np.abs(p[:, 1] - 0.70) < 0.104), black),
                  (lambda p: (p[:, 1] > 0.858) | (p[:, 2] > 0.3315) & (p[:, 1] > 0.3), black),
                  (lambda p: (p[:, 2] > 0.3315) & (np.hypot(np.abs(p[:, 0]) - 0.07, p[:, 1] - 0.36) < 0.013), brass),
                  (lambda p: (p[:, 1] < 0.143) & (np.abs(p[:, 0]) > 0.160), rubber))


def two_tone(low, high, y, seed):
    a, b = rb.painted(linear(low), seed=seed, wear=-3.2, foot=0.0), rb.painted(linear(high), seed=seed, wear=-3.2, foot=0.10)

    def f(x):
        A, B = a(x), b(x)
        k = (x.p[:, 1] > y).astype(np.float32)
        return A[0] * (1 - k)[:, None] + B[0] * k[:, None], A[1] * (1 - k) + B[1] * k, A[2] * (1 - k) + B[2] * k, A[3]
    return f


def bottle(shoulder, seed, in_use=False):
    prof = [(0.0, 0), (0.0, 0.095), (0.012, 0.113), (0.03, 0.115), (1.32, 0.115)]
    a = np.linspace(0, math.pi / 2, 14)[1:]
    prof += [(1.32 + 0.14 * math.sin(t), 0.033 + 0.082 * math.cos(t)) for t in a]
    prof += [(1.485, 0.033), (1.485, 0.041), (1.510, 0.041)]
    prof += [(1.510, 0.0)] if in_use else [(1.590, 0.040), (1.612, 0.033), (1.622, 0.020), (1.625, 0.0)]  # the cap over the valve
    P, T, N, V = rb.lathe(prof, 64, 0.7)
    h = 1024
    y = (np.arange(h) + .5) / h * 1.6
    x = np.arange(512) / 512 * 2 * math.pi
    X, Y = np.meshgrid(x, y)
    q = np.stack([0.115 * np.cos(X), Y, 0.115 * np.sin(X)], -1).reshape(-1, 3).astype(np.float32)
    n = fbm(q, 24.0, 4, seed).reshape(X.shape)
    col = np.where((Y > 1.30)[..., None], linear(shoulder), linear(0x8C8F8C)) * (0.8 + 0.4 * n)[..., None]
    # Bare where they rub each other and are rolled along the floor; dull all over.
    fine = fbm(q * [1, 4, 1], 60.0, 3, seed + 3).reshape(X.shape)
    rub = 0.30 * np.exp(-((Y - 0.06) / 0.05) ** 2) + 0.22 * np.exp(-((Y - 1.31) / 0.018) ** 2) + 0.16 * np.exp(-((Y - 0.62) / 0.03) ** 2)
    scuff = ramp(0.6 * n + 0.4 * fine + rub, 0.70, 0.76)
    col = col * (1 - scuff)[..., None] + np.array([0.15, 0.125, 0.105]) * scuff[..., None]
    dirt = 0.30 * np.exp(-Y / 0.22) + 0.22 * ramp(n, 0.45, 0.8)
    col = col * (1 - dirt)[..., None] + linear(0x5E564A) * dirt[..., None]
    # A label, as wide as it is read.
    text = ("ARGON 4.6", "ARGON 4.6", "Ar / He 30")[seed // 10 % 3]
    img = props.Image.new("L", (190, 116), 255)
    d = props.ImageDraw.Draw(img)
    d.rectangle((0, 0, 190, 26), fill=70)
    d.text((8, 32), text, font=props.font(29), fill=20)
    d.text((8, 68), "200 bar   50 l", font=props.font(17), fill=40)
    d.text((8, 90), "UN 1006   2.2", font=props.font(17), fill=40)
    face = np.asarray(img, np.float32)[::-1] / 255
    y0, x0 = int(0.985 * h / 1.6), 128 - 95
    paper = col[y0:y0 + 116, x0:x0 + 190]
    paper[:] = linear(0xC8C7BC) * (0.10 + 0.90 * face)[..., None] * (0.80 + 0.25 * n[y0:y0 + 116, x0:x0 + 190])[..., None]
    m = tp.MeshPhysicalMaterial(color=0xffffff, roughness=0.48, clearcoat=0.1)
    m.map = s.texture(np.clip(np.rint(s.srgb(col) * 255), 0, 255).astype(np.uint8), True)
    V = np.stack([V[:, 1] % 1.0, P[:, 0] / 1.6], 1)
    V[:, 0] = np.tile(np.linspace(0, 1, 65), len(P) // 65)
    out = tp.Group()
    b = rb._solid(s.geometry(P, T, N, V), m)
    b.rotation.z = math.pi / 2
    out.add(b)
    if in_use:
        # The valve, its wheel, and the regulator with a dial for each side of it.
        put, brass, dark = props.at, rb.standard(0xC2AE7C, 0.36, 1.0), rb.standard(0x1B1D1E, 0.5)
        put(out, rb._solid(tp.CylinderGeometry(0.013, 0.017, 0.075, 24), brass), 0, 1.545, 0)
        put(out, rb._solid(tp.CylinderGeometry(0.012, 0.012, 0.055, 6), brass), 0, 1.540, 0.030, math.pi / 2)
        put(out, rb._solid(tp.TorusGeometry(0.026, 0.0062, 14, 32), dark), 0, 1.600, 0, math.pi / 2)
        put(out, rb._solid(tp.CylinderGeometry(0.020, 0.020, 0.008, 6), dark), 0, 1.600, 0)
        prof = rb.lathe([(0, 0), (0, 0.022), (0.006, 0.027), (0.030, 0.027), (0.036, 0.020), (0.060, 0.017), (0.062, 0.014), (0.080, 0.014), (0.082, 0)], 40, 0.5)
        put(out, rb._solid(s.geometry(prof[0], prof[1], prof[2]), brass), 0, 1.540, 0.055, 0, -math.pi / 2)
        for x, y, turn in ((-0.047, 1.578, 0.9), (0.047, 1.578, -0.5)):
            put(out, rb._solid(tp.CylinderGeometry(0.0045, 0.0045, 0.055, 12), brass), x * 0.55, 1.560, 0.072, 0, 0, math.copysign(0.9, -x))
            put(out, rb._solid(tp.CylinderGeometry(0.027, 0.027, 0.020, 40), dark), x, y, 0.078, math.pi / 2)

            def dial(d, W, H, turn=turn):
                d.ellipse((0, 0, W, H), fill=(216, 215, 206))
                for i in range(25):
                    a, q = -2.3 + 4.6 * i / 24, 0.33 if i % 6 else 0.27
                    d.line((W / 2 + W * q * math.sin(a), H / 2 - H * q * math.cos(a), W / 2 + W * .42 * math.sin(a), H / 2 - H * .42 * math.cos(a)), fill=(30, 30, 30), width=2)
                d.line((W / 2, H / 2, W / 2 + W * .36 * math.sin(turn), H / 2 - H * .36 * math.cos(turn)), fill=(150, 30, 24), width=5)
            put(out, props.decal(0.048, 0.048, dial, 4000, 0.15, True, dirt=0.05), x, y, 0.0885)
        put(out, rb._solid(tp.CylinderGeometry(0.006, 0.006, 0.05, 14), brass), 0, 1.500, 0.075)
    return out


def cell_floor(hall, things, x0=-6.0, z0=-9.9, wide=13.0, n=4096):
    """The floor of the cell, 3 mm to a texel: the hall's own concrete, joints and lines, with what trolleys, trucks,
    spills and the welding have left on it. Opaque, so that it takes the hall's light as the rest of the floor does.
    `things`: (x0, z0, x1, z1) of what stands there and gathers dirt round its feet."""
    dots = n / wide
    base, rough, bump = np.full((n * n, 3), 0.33, np.float32), np.full(n * n, 0.5, np.float32), np.full((n * n, 3), (0.5, 0.5, 1.0), np.float32)
    for name in ("floor", "floor markings"):
        mesh = hall.get_object_by_name(name)
        g, m = mesh.geometry, mesh.material
        P, V = np.asarray(g.get_attribute("position")), np.asarray(g.get_attribute("uv"))
        T = np.asarray(g.get_index()).reshape(-1, 3) if g.get_index() is not None else np.arange(len(P)).reshape(-1, 3)
        xy = np.stack([(P[:, 0] - x0) / wide, (P[:, 2] - z0) / wide], 1).astype(np.float32)
        t = xy[T]
        T = T[(t.max(1) > 0).all(1) & (t.min(1) < 1).all(1)]
        at, hit = s.rasterise(xy, T, n, V.astype(np.float32))
        at, hit = at.reshape(n * n, -1), hit.reshape(-1)
        # As coarse a tile as there are texels for.
        e = np.linalg.norm(V[T[:, 0]] - V[T[:, 1]], axis=1) / np.maximum(np.linalg.norm(P[T[:, 0]] - P[T[:, 1]], axis=1), 1e-6)
        for k, a in enumerate((m.map.to_numpy(), m.roughness_map.to_numpy(), m.normal_map.to_numpy())):
            size = int(np.clip(dots / np.median(e), 256, a.shape[0]))
            a = cv2.resize(a[..., :3].astype(np.float32) / 255, (size, size), interpolation=cv2.INTER_AREA)
            uv = (at[hit] % 1.0 * size - 0.5).astype(np.float32)
            got = np.concatenate([cv2.remap(a, uv[i:i + 30000, 0][None], uv[i:i + 30000, 1][None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[0] for i in range(0, len(uv), 30000)])
            if k == 0:
                base[hit] = np.where(got <= 0.04045, got / 12.92, ((got + 0.055) / 1.055) ** 2.4)
            elif k == 1:
                rough[hit] = got[:, 1]
            else:
                bump[hit] = got
    base, rough, bump = base.reshape(n, n, 3), rough.reshape(n, n), bump.reshape(n, n, 3)

    x, z = np.meshgrid(x0 + (np.arange(n, dtype=np.float32) + .5) / dots, z0 + (np.arange(n, dtype=np.float32) + .5) / dots)
    q4 = np.stack([x[::4, ::4], 0 * x[::4, ::4], z[::4, ::4]], -1).reshape(-1, 3)
    cloud = lambda freq, octaves, seed: cv2.resize(fbm(q4, freq, octaves, seed).reshape(n // 4, n // 4).astype(np.float32), (n, n), interpolation=cv2.INTER_LINEAR)
    big, mid, fine = cloud(0.7, 5, 900), cloud(4.5, 4, 905), cloud(30.0, 3, 910)
    grit = cv2.GaussianBlur(np.random.default_rng(3).standard_normal((n, n), np.float32), (0, 0), 0.8)
    dirt = 0.10 + 0.62 * ramp(big + 0.35 * (mid - 0.5), 0.42, 0.70) * (0.45 + 0.7 * mid) + 0.22 * ramp(mid + 0.4 * (fine - 0.5), 0.50, 0.66)
    rng = np.random.default_rng(19)
    px = lambda pts: np.rint(np.stack([(pts[:, 0] - x0) * dots, (pts[:, 1] - z0) * dots], 1) * 16).astype(np.int32)

    def draw(pts, w, soft, much):
        img = np.zeros((n, n), np.float32)
        cv2.polylines(img, [px(pts)], False, 1.0, max(1, int(w * dots)), cv2.LINE_AA, 4)
        return (cv2.GaussianBlur(img, (0, 0), soft * dots) if soft else img) * much
    # Soot that settled round the weld, and what boots have trodden on from there.
    d1, d2 = np.hypot(x - PROP[0], z - PROP[2]), np.hypot(x - ROBOT[0], z - ROBOT[2])
    dirt += 0.80 * np.exp(-np.maximum(d1 - 0.50, 0) / 0.55) * (0.30 + 0.9 * mid) + 0.45 * np.exp(-np.maximum(d2 - 0.45, 0) / 0.30) * (0.3 + 0.9 * mid)
    dirt += 0.55 * ramp(fine + 0.05 * grit, 0.67, 0.73) * np.exp(-d1 / 1.3)
    for a, b, c, d in things:
        out = np.hypot(np.maximum(np.maximum(a - x, x - c), 0), np.maximum(np.maximum(b - z, z - d), 0))
        dirt += (0.65 * np.exp(-out / 0.035) + 0.28 * np.exp(-out / 0.16)) * (0.35 + 0.9 * mid)
    # Tyres, two wheels at a time.
    for _ in range(9):
        c, r, t0, t1 = rng.uniform([-4, -6], [5, 2]), rng.uniform(1.4, 4.5), rng.uniform(0, 6.3), rng.uniform(0.5, 1.5)
        a = np.linspace(t0, t0 + t1, 60)
        for dr in (0, 0.92):
            dirt += draw(np.stack([c[0] + (r + dr) * np.cos(a), c[1] + (r + dr) * np.sin(a)], 1), 0.085, 0.010, rng.uniform(0.10, 0.30)) * (0.15 + 1.3 * mid)
    # What was dragged, what dripped.
    for _ in range(34):
        c, t0, r = rng.uniform([x0, z0], [x0 + wide, z0 + wide]), rng.uniform(0, 6.3), rng.uniform(0.15, 1.2)
        a = np.linspace(-r, r, 20)
        dirt += draw(np.stack([c[0] + a * math.cos(t0) + 0.06 * a ** 2, c[1] + a * math.sin(t0)], 1), 0.004, 0.0, rng.uniform(0.15, 0.45)) * (fine > 0.44)
    oil = np.zeros((n, n), np.float32)
    for _ in range(190):
        c, r = rng.uniform([x0 + .3, z0 + .3], [x0 + wide - .3, z0 + wide - .3]), 0.005 + 0.055 * rng.random() ** 3
        i, j, k = int((c[0] - x0) * dots), int((c[1] - z0) * dots), int(3 * r * dots) + 3
        w = (slice(max(j - k, 0), j + k), slice(max(i - k, 0), i + k))
        e = np.hypot(x[w] - c[0], z[w] - c[1]) / r + 1.3 * (fine[w] - 0.5)
        spot = 1 - ramp(e, 0.72, 1.10)
        dirt[w] = np.maximum(dirt[w], rng.uniform(0.35, 0.85) * spot)
        oil[w] = np.maximum(oil[w], spot * (rng.random() < 0.4))
    dirt = np.clip(dirt * (0.72 + 0.55 * fine) + 0.03 * grit, 0, 0.90)
    edge = np.minimum(np.minimum(x - x0, x0 + wide - x), np.minimum(z - z0 + 1.0, z0 + wide - z))
    dirt *= ramp(edge, 0.0, 1.2)
    base = base * (1 - dirt)[..., None] + np.array([0.066, 0.058, 0.049], np.float32) * dirt[..., None]
    rough = np.clip(rough + (0.66 - rough) * 0.8 * dirt, 0.05, 1) * (1 - oil) + 0.24 * oil
    m = tp.MeshStandardMaterial(color=0xffffff, roughness=1.0)
    m.name = "concrete floor"
    m.map = s.texture(np.clip(np.rint(s.srgb(base) * 255), 0, 255).astype(np.uint8), True)
    m.roughness_map = s.texture(np.clip(np.rint(np.stack([rough] * 3, -1) * 255), 0, 255).astype(np.uint8), False)
    m.normal_map = s.texture(np.clip(np.rint(bump * 255), 0, 255).astype(np.uint8), False)
    P = np.array([(x0, 0, z0), (x0 + wide, 0, z0), (x0 + wide, 0, z0 + wide), (x0, 0, z0 + wide)], np.float32)
    mesh = tp.Mesh(s.geometry(P, np.array([(0, 2, 1), (0, 3, 2)], np.uint32), np.tile(np.array([(0, 1, 0)], np.float32), (4, 1)), np.array([(0, 0), (1, 0), (1, 1), (0, 1)], np.float32)), m)
    mesh.position.y = 0.0015
    mesh.receive_shadow = True
    return mesh


def cable(points, radius, colour=0x1A1C1D):
    pts = np.asarray(points, float)
    tan = np.gradient(pts, axis=0)
    line = rb.hermite(pts, tan, 40 * len(pts))
    P, N = rb.tube(line, radius, 12)
    return rb._solid(s.geometry(P, rb.tube_index(len(line), 12), N), rb.standard(colour, 0.72))


# --------------------------------------------------------------------------- #
# The whole of it
# --------------------------------------------------------------------------- #

def hall_params():
    K, S = tp.FactoryHallOpeningKind, tp.FactoryHallSide
    p = tp.FactoryHallParams()
    p.bays, p.span, p.clear_height, p.docks = 6, 20.0, 6.6, 0
    p.aisle_width = 0.0
    p.lamp_rows, p.lamps_per_bay = 2, 1
    p.lamp_intensity = 20.0
    p.daylight = 4.5
    p.paint_color = tp.Color(0xBE9A34)
    p.steel_color, p.wall_color = tp.Color(0x4E6470), tp.Color(0xD2D3CE)
    p.standard = False
    o = []
    for i in range(6):
        at = -15.0 + 6.0 * i
        for side in (S.Front, S.Back):
            o.append(tp.FactoryHallOpening(K.Window, side, at, 5.0, 3.0, 2.7))
    o.append(tp.FactoryHallOpening(K.Gate, S.Right, 0.0, 5.0, 4.6, 0.0, 0.0))
    o.append(tp.FactoryHallOpening(K.Gate, S.Left, 0.0, 5.0, 4.6, 0.0, 0.0))
    p.openings = o
    x0, x1, z0, z1, w = -3.35, 4.75, -7.65, -0.95, 0.09
    p.markings = [tp.FactoryHallArea(x0, x1, z1 - w, z1), tp.FactoryHallArea(x0, x0 + w, z0, z1 - w), tp.FactoryHallArea(x1 - w, x1, z0, z1 - w),
                  tp.FactoryHallArea(-17.0, 17.0, 0.9, 0.99), tp.FactoryHallArea(-17.0, 17.0, 4.3, 4.39)]
    return p


class Stage:

    def __init__(self, gl=False):
        sc = self.scene = tp.Scene()
        self.gl = gl
        env = str(DATA / "textures" / "env") + "/"
        sky = tp.RGBELoader().load(env + "kloofendal_48d_partly_cloudy_puresky_2k.hdr")
        sc.background = sky
        sc.environment = tp.RGBELoader().load(env + "empty_warehouse_01_2k.hdr") if gl else sky
        self.hall = tp.FactoryHall(hall_params())
        sc.add(self.hall)
        if not gl:
            sc.environment_intensity, sc.background_intensity = 4.0, 8.0
        if gl:
            sc.environment_intensity = 0.5
            sc.add(self.hall.create_lights(True))
        ground = tp.Mesh(tp.PlaneGeometry(400, 400), rb.standard(0x77756C, 0.95))
        ground.rotation.x = -math.pi / 2
        ground.position.y = -0.04
        sc.add(ground)

        self.sun = tp.DirectionalLight(tp.Color(1.0, 0.81, 0.58), 17.0 if gl else 26.0)
        self.sun.cast_shadow = True
        self.set_sun(28.0, 24.0)
        sc.add(self.sun)

        self.robot = rb.Robot()
        self.robot.position.set(*ROBOT)
        sc.add(self.robot)
        self.table = Table()
        self.table.position.set(PROP[0], 0, PROP[2])
        sc.add(self.table)
        self._propeller()
        self._cell()
        self._weather()
        self._arc()

    def _weather(self):
        """Dust and handling on whatever stands still and has one flat colour, and the paints a shade duller."""
        dust, runs, moving = props.grime_map(), props.grime_map(True), (self.robot, self.table)
        calm = {"truck_paint": (0.55, 0.285, 0.040), "truck_signal": (0.62, 0.34, 0.05), "concrete floor": (0.66, 0.65, 0.625)}

        seen = set()

        def visit(o):
            if o in moving:
                return
            m = getattr(o, "material", None)
            if isinstance(m, tp.MeshStandardMaterial):
                if m.name in calm:
                    m.color = tp.Color(*calm[m.name])
                e = m.emissive
                if m.map is None and not m.transparent and (e.r + e.g + e.b) * m.emissive_intensity == 0:
                    wall = m.name in ("wall lining", "gate", "trim")
                    m.detail_map, m.detail_repeat, m.detail_strength = (runs, 0.40, 0.55) if wall else (dust, 0.55, 0.45)
                    if m.metalness < 0.5 and id(m) not in seen:
                        # No paint swallows a colour whole: even the purest sends some of all of it back.
                        seen.add(id(m))
                        c = m.color
                        grey = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b
                        m.color = tp.Color(*(0.88 * v + 0.10 * grey + 0.010 for v in (c.r, c.g, c.b)))
            for c in o.children:
                visit(c)
        visit(self.scene)

    def set_sun(self, elevation, azimuth):
        """Degrees over the horizon, and from -z towards -x."""
        e, a = math.radians(elevation), math.radians(azimuth)
        d = np.array([-math.cos(e) * math.sin(a), math.sin(e), -math.cos(e) * math.cos(a)])
        self.sun.position.set(*(60 * d + [0, 0, -4]))
        t = self.sun.get_target() if hasattr(self.sun, "get_target") else None
        if t is not None:
            t.position.set(0, 0, -4)
            t.update_matrix_world()

    def _propeller(self):
        self.maps = pr.raw_textures()
        raw, polished = [pr.raw_material(m) for m in self.maps], pr.polished_material()
        g = self.prop = tp.Group()
        g.position.y = PROP[1]
        self.table.turn.add(g)
        self.hub = pr.Hub()
        g.add(self.hub)
        self.slots, self.raw, self.polished = [], [], []
        A, B = pr.finished_blade(), pr.ground_blade()
        for k in range(4):
            slot = tp.Group()
            slot.rotation.y = k * math.pi / 2
            g.add(slot)
            a, b = tp.Group(), tp.Group()
            for x, m in zip(A, raw):
                a.add(pr._solid(x, m))
            b.add(pr._solid(B, polished))
            b.visible = False
            slot.add(a)
            slot.add(b)
            self.slots.append(slot)
            self.raw.append(a)
            self.polished.append(b)
        self.blade = pr.GrowingBlade(self.maps)
        self.blade_at = None
        self.put_growing(0)

    def put_growing(self, k):
        if self.blade_at == k:
            return
        if self.blade_at is not None:
            self.slots[self.blade_at].remove(self.blade)
        self.blade_at = k
        if k is not None:
            self.slots[k].add(self.blade)

    def _arc(self):
        self.arc = tp.PointLight(tp.Color(0.62, 0.78, 1.0), 0.0, 12.0, 2.0)
        self.arc.cast_shadow = True
        self.scene.add(self.arc)
        m = tp.MeshStandardMaterial(color=0x000000, roughness=1.0)
        m.emissive = tp.Color(0.72, 0.86, 1.0)
        m.emissive_intensity = 260.0
        # From the wire's end, x = 0, to the pool, x = 1, where it is widest.
        P, T, N, V = rb.lathe([(0, 0), (0.0, 0.22), (0.25, 0.42), (0.6, 0.80), (0.85, 1.0), (1.0, 0.92), (1.06, 0.5), (1.08, 0)], 28, 1.0)
        self.flame = tp.Mesh(s.geometry(P, T, N, V), m)
        self.flame.visible = False
        self.scene.add(self.flame)

    def _cell(self):
        sc = self.scene
        fp = tp.SafetyFenceParams.cell(7.6, 6.4)
        O, K = tp.SafetyFenceOpening, tp.SafetyFenceOpeningKind
        fp.openings = [O(K.SlidingDoor if hasattr(K, "SlidingDoor") else K.Door, 0, 3.8, 1.8)]
        # Open towards the lane, where the camera walks.
        fp.closed = False
        fp.path = [tp.Vector2(3.9, 3.2), tp.Vector2(3.9, -3.2), tp.Vector2(-3.7, -3.2), tp.Vector2(-3.7, 3.2)] if _wants_vectors() else [(3.9, 3.2), (3.9, -3.2), (-3.7, -3.2), (-3.7, 3.2)]
        fp.openings = []
        fence = tp.SafetyFence(fp)
        fence.position.set(0.6, 0, -4.2)
        paint_posts(fence)
        sc.add(fence)

        def put(o, x, z, yaw=0.0, y=0.0):
            o.position.set(x, y, z)
            o.rotation.y = yaw
            sc.add(o)
            return o
        grey = two_tone(0x33393C, 0xB9BBB4, 0.13, 31)
        cab = s.to_mesh(s.bake("cabinet", cabinet_f, (-0.41, -0.005, -0.29), (0.41, 1.81, 0.33), grey, 0.007, 0.0004, 2048, _stamp(cabinet_f, two_tone, rb.painted)))
        put(cab, -2.55, -6.75)
        cab2 = s.to_mesh(s.bake("drive", drive_f, (-0.41, -0.005, -0.29), (0.41, 1.81, 0.33), two_tone(0x33393C, 0xB3B5AE, 0.13, 77), 0.007, 0.0004, 2048, _stamp(drive_f, two_tone, rb.painted)))
        put(cab2, -1.70, -6.75)
        put(props.hmi(0), -2.55 - 0.08, -6.75 + 0.3075, 0, 1.42)
        put(props.lettered("THREEPP", 0.046, (44, 74, 62), seed=9), -2.55 - 0.08, -6.75 + 0.2985, 0, 1.225)
        for side, x in enumerate((-2.55, -1.70)):
            front = -6.75 + (0.2985, 0.2970)[side]
            put(props.lettered(("TR 240", "RT 1500")[side], 0.034, (52, 58, 62), seed=side), x - 0.18, front, 0, 1.655)
            put(props.rating(((("TR 240 CONTROLLER", "400 V  50 Hz  63 A", "Nr 24-0117   2019")), ("RT 1500 DRIVE", "400 V  50 Hz  32 A", "Nr 24-0118   2019"))[side]), x + 0.24, front, 0, 1.655)
            put(props.warning(0.075), x + 0.245, front, 0, 0.92 + 0.02 * side)
            put(props.paper(1 + side), x - 0.13 - 0.05 * side, front + 0.001, 0, 0.99).rotation.set(0, 0, 0.018 - 0.045 * side)
            # The stop that must be hit, and the main switch.
            for y, plate, knob, r in (((1.245, 0xC29A2A, 0x97201A, 0.022), (1.545, 0xC29A2A, 0x97201A, 0.017)), ((1.28, 0xC29A2A, 0x97201A, 0.024),))[side]:
                put(rb._solid(tp.CylinderGeometry(0.036, 0.036, 0.004, 32), rb.standard(plate, 0.45)), x + 0.255, front + 0.002, 0, y).rotation.set(math.pi / 2, 0, 0)
                put(rb._solid(tp.CylinderGeometry(r, r * 0.92, 0.022, 28), rb.standard(knob, 0.4)), x + 0.255, front + 0.016, 0, y).rotation.set(math.pi / 2, 0, 0)
            for i, c in enumerate((0x2F6B41, 0x8E2A24, 0xA8842A)):
                b = rb._solid(tp.CylinderGeometry(0.017, 0.017, 0.02, 24), rb.standard(c, 0.35))
                b.rotation.x = math.pi / 2
                put(b, x + 0.19, -6.75 + 0.305, 0, 1.50 - 0.07 * i).rotation.set(math.pi / 2, 0, 0)
        src = s.to_mesh(s.bake("source", source_f, (-0.23, -0.002, -0.39), (0.23, 0.95, 0.39), source_paint(), 0.0048, 0.0003, 2048, _stamp(source_f, two_tone, source_paint, placed, rb.painted, rb.moulded, rb.bare_metal)))
        put(src, -0.65, -6.35, 0.25)
        face(src)
        for k, (x, z) in enumerate(((0.20, -6.95), (0.47, -6.98), (0.74, -6.93))):
            put(bottle((0x2C5A40, 0x2C5A40, 0x64402B)[k], 60 + 10 * k, k == 1), x, z, (0.5, 0.0, -0.9)[k])
        rack = rb.standard(0xA98A33, 0.55)
        for y in (0.45, 1.05):
            for dz in (-0.14, 0.14):
                bar = rb._solid(tp.BoxGeometry(0.90, 0.035, 0.02), rack)
                put(bar, 0.47, -6.95 + dz, 0, y)
        for x in (0.02, 0.92):
            put(rb._solid(tp.BoxGeometry(0.04, 1.2, 0.04), rack), x, -7.08, 0, 0.6)
        sc.add(cell_floor(self.hall, ((-2.95, -7.03, -1.30, -6.47), (-0.86, -6.74, -0.44, -5.96), (0.0, -7.1, 0.94, -6.80), (-3.62, -7.15, -3.22, -6.46), (-5.32, -9.7, -4.58, -9.2), (1.98, -9.7, 2.72, -9.2))))
        self.clock = props.Clock()
        put(self.clock, 1.62, -9.79, 0, 2.02)
        # What stood out as missing behind the robot.
        put(props.bench(), -7.45, -9.35)
        roller = put(props.baked("roller", props.roller_f, (-0.37, -0.002, -0.24), (0.435, 0.995, 0.26), props.clean(0x7A3A33, 91, -2.0), 0.0050, 2048), -4.95, -9.45, 0.05)
        put(props.again(roller), 2.35, -9.45, -0.04)
        sc.add(props.services())
        sc.add(props.duct())
        sc.add(props.crane(6.0))
        for x, z, c, n in ((-9.3, -9.3, 0x24517A, 500), (-9.95, -9.35, 0x24517A, 510), (-9.6, -8.72, 0x8E3A1E, 520), (5.5, -9.2, 0x24517A, 530), (6.15, -9.3, 0x2F5D46, 540)):
            put(props.drum(c, n), x, z, n * 0.7)
        rest = pr.finished_blade()
        raw = pr.raw_material(self.maps[0])
        hub = self.hub.still()
        for x, z, yaw in ((-7.9, -6.3, 0.3), (6.4, -7.4, 0.9), (-11.6, -7.6, 1.2)):
            put(props.finished_propeller(rest, hub, raw), x, z, yaw)
        self.idle = rb.Robot()
        self.idle.set_joints(np.radians([-35, 24, -78, 0, 48, 0]))
        put(self.idle, -10.2, -4.3)
        far = tp.SafetyFenceParams()
        far.path = [(-2.4, 3.0), (2.4, 3.0), (2.4, -3.0)]
        paint_posts(put(tp.SafetyFence(far), -10.2, -4.6))
        sc.add(props.trees())

        sc.add(cable([(-1.56, 0.17, -4.08), (-1.95, 0.03, -4.3), (-2.3, 0.024, -5.2), (-2.35, 0.024, -6.1), (-2.5, 0.10, -6.5)], 0.024))
        sc.add(cable([(-1.56, 0.12, -3.95), (-2.05, 0.024, -4.15), (-2.15, 0.02, -5.3), (-1.6, 0.02, -6.0), (-0.75, 0.05, -5.95), (-0.70, 0.36, -5.99)], 0.018, 0x2B2F31))
        sc.add(cable([(1.2, 0.2, -4.40), (1.15, 0.02, -4.9), (0.4, 0.018, -5.4), (-0.35, 0.018, -5.8), (-0.60, 0.36, -5.99)], 0.016, 0x1D1F20))
        sc.add(cable([(0.47, 1.478, -6.905), (0.455, 1.20, -6.80), (0.36, 0.62, -6.66), (0.16, 0.10, -6.52), (-0.10, 0.012, -6.46), (-0.32, 0.10, -6.52), (-0.46, 0.42, -6.62)], 0.0065, 0x7A2A20))
        sc.add(cable([(0.02, 1.02, -7.06), (0.06, 1.12, -6.86), (0.20, 1.10, -6.828), (0.47, 1.085, -6.857), (0.74, 1.10, -6.808), (0.88, 1.12, -6.86), (0.92, 1.02, -7.06)], 0.0055, 0x8A8C88))

        # Left where it was used last: a lead in a heap, boxes of wire, a broom.
        turn = np.linspace(0, 6.6 * 2 * math.pi, 27)
        heap = [(2.62 + (0.24 + 0.012 * math.sin(3.1 * a)) * math.cos(a) + 0.02 * math.sin(1.7 * a), 0.013 + 0.0035 * a / 2, -7.02 + (0.20 + 0.012 * math.cos(2.3 * a)) * math.sin(a)) for a in turn]
        sc.add(cable(heap + [(2.30, 0.012, -7.30), (1.70, 0.010, -7.42), (1.10, 0.010, -7.35)], 0.0085, 0x8A4A1E))
        for k, (x, y, z, yaw) in enumerate(((-3.42, 0.0, -6.98, 0.10), (-3.40, 0.235, -6.96, -0.06), (-3.44, 0.0, -6.62, 0.32))):
            carton = rb._solid(tp.BoxGeometry(0.32, 0.23, 0.31), rb.standard(0x8C7150, 0.85))
            put(carton, x, z, yaw, y + 0.116)
            props.at(carton, props.rating(("CuAl8Ni2Fe2", "1.2 mm   15 kg", "EN ISO 24373"), 0.15, 0.09), 0.02, 0.02, 0.1555)
        stick = rb._solid(tp.CylinderGeometry(0.0125, 0.0125, 1.45, 14), rb.standard(0x9B7C52, 0.6))
        put(stick, 3.98, -9.66, 0, 0.80).rotation.set(-0.16, 0, 0.05)
        put(rb._solid(tp.BoxGeometry(0.42, 0.045, 0.065), rb.standard(0x5B4630, 0.7)), 3.945, -9.545, 0, 0.115)
        put(rb._solid(tp.BoxGeometry(0.41, 0.085, 0.055), rb.standard(0x2B2824, 0.95)), 3.945, -9.545, 0, 0.048)

        # Beyond the cell.
        q = tp.PalletRackParams()
        q.bays, q.seed = 4, 3
        put(tp.PalletRack(q), 11.2, -8.8)
        q2 = tp.PalletRackParams()
        q2.bays, q2.seed = 4, 8
        put(tp.PalletRack(q2), 10.6, 8.7, math.pi)
        q3 = tp.PalletRackParams()
        q3.bays, q3.seed = 3, 12
        put(tp.PalletRack(q3), -11.5, 8.7, math.pi)
        L = tp.LoadKind
        for kind, h, x, z, yaw, seed in ((L.Crates, 1.1, 6.6, -6.4, 0.1, 5), (L.EmptyPallets, 1.0, 6.7, -4.6, 1.5, 6), (L.Crates, 0.9, -5.5, -6.9, 0.05, 7), (L.Sacks, 0.7, -6.0, 6.8, 0.3, 8)):
            put(tp.create_pallet(kind, h, seed), x, z, yaw)
        put(tp.ReachTruck(), 9.6, -2.2, -1.9)
        gp = tp.GuardRailParams.barrier(1)
        gp.path = [(-3.2, 0.0), (-6.4, 0.0)] if not _wants_vectors() else [tp.Vector2(-3.2, 0), tp.Vector2(-6.4, 0)]
        put(tp.GuardRail(gp), -0.6, -0.8)


def paint_posts(fence):
    """Enamel as it is: no paint sends back nine tenths of the red and none of the blue."""
    def tone(o):
        if isinstance(o, tp.Mesh) and o.material is not None and o.material.name == "post paint":
            o.material.color, o.material.roughness = tp.Color(0.50, 0.295, 0.055), 0.55
    fence.traverse(tone)


def face(source):
    """The welding source's front and sides: two readings, knobs, its name."""
    def panel(d, W, H):
        k = H / 100
        d.rectangle((0, 0, W, H), fill=(34, 37, 40))
        d.text((6 * k, 5 * k), "LYSBUE 500", font=props.font(13 * k), fill=(206, 206, 200))
        for i, (v, unit) in enumerate((("186", "A"), ("21.4", "V"))):
            x = (6 + 62 * i) * k
            d.rectangle((x, 26 * k, x + 54 * k, 52 * k), fill=(12, 6, 6))
            d.text((x + 6 * k, 26 * k), v, font=props.font(21 * k), fill=(214, 74, 40))
            d.text((x + 44 * k, 38 * k), unit, font=props.font(9 * k), fill=(180, 180, 176))
        for i, name in enumerate(("WIRE", "TRIM", "PULSE")):
            d.text(((8 + 42 * i) * k, 88 * k), name, font=props.font(8 * k), fill=(180, 180, 176))
    props.at(source, props.decal(0.262, 0.192, panel, 2200, 0.4), 0, 0.70, 0.3242)
    for i in range(3):
        props.at(source, rb._solid(tp.CylinderGeometry(0.012, 0.014, 0.016, 28), rb.standard(0x15171A, 0.45)), -0.088 + 0.080 * i, 0.655, 0.332, math.pi / 2)
    for sgn in (-1, 1):
        props.at(source, props.lettered("LYSBUE 500", 0.050, (205, 203, 194), 1600, 7), sgn * 0.1706, 0.755, 0.0, 0, sgn * math.pi / 2)


def _wants_vectors():
    try:
        p = tp.SafetyFenceParams()
        p.path = [(0.0, 0.0), (1.0, 0.0)]
        return False
    except TypeError:
        return True


# --------------------------------------------------------------------------- #
# What the torch does
# --------------------------------------------------------------------------- #

def weld_target(height, u, blade_yaw=math.pi, tilt=38.0, stick=0.0065, lean=0.0):
    """Where the wire's end goes to lay metal at u in layer `height` of a blade that points along
    `blade_yaw` (pi: at the robot), and which way it aims: (tip, last link's rotation), in the robot's frame."""
    p, q = (pr.section(pr.ROOT + height * pr.LAYER, w) for w in (u, 1 - u))
    wide = np.linalg.norm(q - p)
    p = p + (q - p) * min(0.5 * pr.BEAD / max(wide, 1e-9), 0.5)  # the middle of the outermost pass
    c, sn = math.cos(blade_yaw), math.sin(blade_yaw)
    M = np.array([[c, 0, sn], [0, 1, 0], [-sn, 0, c]])
    at = M @ p + PROP - ROBOT
    out = at - (PROP - ROBOT)
    out[1] = 0
    out /= np.linalg.norm(out)
    t = math.radians(tilt)
    # From outside and above, leaning a little along z.
    back = out * math.cos(t) + np.array([0, math.sin(t), 0]) + np.array([0, 0, lean])
    back /= np.linalg.norm(back)
    return at + back * stick, rb.pose(-back, [0, 1, 0]), at
