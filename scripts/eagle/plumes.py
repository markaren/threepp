"""The large feathers of the perched bird: folded wings, scapulars, tail and trousers.

The folded wing is designed flat in the side view (z, y), traced over a photograph, and
lifted onto the body: x = outline of the trunk at (z, y) + the height of its layer.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, maximum_filter

import feathers as F
from geo import Builder, Curve, lin, norm, smoothstep

Z0, Z1, Y0, Y1, CELL = -0.52, 0.28, -0.14, 0.52, 0.003


class Shell:
    """x of the trunk's left side over the (z, y) plane."""

    def __init__(self, loft):
        s = np.linspace(loft.keys[4] - 0.02, loft.S, 520)
        th = np.linspace(-np.pi / 2, np.pi / 2, 420)
        S, T = np.meshgrid(s, th, indexing="ij")
        P = loft.point(S, T).reshape(-1, 3)
        nz, ny = int((Z1 - Z0) / CELL) + 1, int((Y1 - Y0) / CELL) + 1
        H = np.zeros((ny, nz))
        iz = np.clip(((P[:, 2] - Z0) / CELL).astype(int), 0, nz - 1)
        iy = np.clip(((P[:, 1] - Y0) / CELL).astype(int), 0, ny - 1)
        np.maximum.at(H, (iy, iz), np.maximum(P[:, 0], 0))
        H = maximum_filter(H, 3)
        # outside the silhouette carry the nearest edge value, then round it off
        _, idx = distance_transform_edt(H <= 0, return_indices=True)
        self.H = np.maximum(gaussian_filter(H[tuple(idx)], 4.0) + 0.0025, 0.006)
        self.gy, self.gz = np.gradient(self.H, CELL)

    def _at(self, grid, q):
        coords = np.stack([(q[..., 1] - Y0) / CELL, (q[..., 0] - Z0) / CELL])
        return map_coordinates(grid, coords, order=1, mode="nearest")

    def place(self, q, off, side=1, tuck=True):
        """q: (..., 2) of (z, y) -> points and outward normals on side +1 (left) or -1."""
        if tuck:  # at the front the wing lies close in, under the breast feathers
            off = off * (1 - 0.72 * smoothstep(0.040, 0.118, q[..., 0]))
        x = self._at(self.H, q) + off
        P = np.stack([x * side, q[..., 1], q[..., 0]], -1)
        n = norm(np.stack([np.full(x.shape, float(side)), -self._at(self.gy, q), -self._at(self.gz, q)], -1)
                 * np.array((1.0, 0.8, 0.8)))
        return P, n


def row(b, shell, side, rng, base, tip, n, width, off, kind, color, sag=0.0, jitter=0.28, lift=0.0015,
        spread=0.16, pale=0.0, roll=0.09, camber=0.22, k=10, tuck=True, group=None):
    """n feathers from the curve `base` to the curve `tip` (both lists of (z, y))."""
    base, tip = Curve(base), Curve(tip)
    u = np.linspace(0, 1, k)
    for i in range(n):
        a = np.clip((i + rng.uniform(-jitter, jitter)) / max(n - 1, 1), 0, 1)
        if hasattr(b, "tags"):
            b.tags.append((group, float(a), i))
        B = base.at(a) + rng.normal(0, 0.0032, 2)
        T = tip.at(a) + rng.normal(0, 0.0045, 2)
        d = T - B
        perp = np.array((-d[1], d[0]))
        T = T + d * rng.uniform(-0.05, 0.05)
        mid = (B + T) / 2 + perp * (sag + rng.uniform(-0.025, 0.025))
        q = ((1 - u) ** 2)[:, None] * B + (2 * (1 - u) * u)[:, None] * mid + (u ** 2)[:, None] * T
        P, N = shell.place(q, off + lift * u + rng.uniform(-0.0006, 0.0006), side, tuck)
        tone = 1 + rng.uniform(-spread, spread) + (rng.uniform(0.4, 1.0) if rng.random() < pale else 0.0)
        col = np.clip(lin(*color) * tone, 0, 1)
        grow = 0.7 + 0.3 * smoothstep(0.0, 0.3, u)
        F.card(b, P, N, width * 0.5 * grow * rng.uniform(0.9, 1.1), kind, col, camber=camber,
               roll=roll * side + rng.normal(0, 0.05))


def patch(b, shell, side, top, bottom, off, color):
    """A dark sheet under the wing feathers, so no gap shows the body or the sky."""
    a = np.linspace(0, 1, 40)
    w = np.linspace(0, 1, 18)
    q = Curve(top).at(a)[:, None, :] * (1 - w)[None, :, None] + Curve(bottom).at(a)[:, None, :] * w[None, :, None]
    P, N = shell.place(q, off, side)
    if hasattr(b, "tags"):
        b.tags.append(("patch", 0.0, 0))
    uv = np.stack(np.broadcast_arrays((F.TILE["contour"] + 0.5) / len(F.KINDS), np.full(q.shape[:2], 0.5)), -1)
    b.grid(P, uv, lin(*color), outward=N)


def folded_wing(shell, side, seed):
    rng = np.random.default_rng(seed)
    b = Builder()
    b.tags = []
    r = lambda *a, **k: row(b, shell, side, rng, *a, **k)
    patch(b, shell, side,
          [(0.112, 0.258), (0.066, 0.322), (-0.02, 0.312), (-0.11, 0.228), (-0.19, 0.135), (-0.27, 0.048)],
          [(0.100, 0.218), (0.042, 0.150), (-0.060, 0.098), (-0.130, 0.072), (-0.200, 0.058), (-0.270, 0.038)],
          0.004, (66, 49, 37))
    # primaries: the long black blades crossing over the tail, their tips stepped apart
    for k, (bz, by, tz, ty, off) in enumerate((
            (-0.010, 0.158, -0.250, 0.052, 0.0050), (-0.022, 0.166, -0.285, 0.016, 0.0056),
            (-0.036, 0.174, -0.300, 0.038, 0.0062), (-0.050, 0.182, -0.336, -0.002, 0.0068),
            (-0.062, 0.188, -0.352, 0.022, 0.0074), (-0.076, 0.190, -0.384, -0.020, 0.0080),
            (-0.090, 0.190, -0.396, 0.006, 0.0086), (-0.104, 0.188, -0.418, -0.034, 0.0092),
            (-0.060, 0.205, -0.330, 0.050, 0.0100), (-0.100, 0.186, -0.372, 0.016, 0.0106))):
        r([(bz, by), (bz - 0.001, by)], [(tz, ty), (tz - 0.001, ty)], 1, 0.030, off, "primary", (60, 48, 42),
          sag=0.035, spread=0.30, lift=-0.0008, roll=0.20, jitter=0.0, group=f"prim{k}")
    # secondaries, two interleaved layers
    for off, shift in ((0.0105, 0.0), (0.0125, 0.008)):
        r([(0.062 - shift, 0.212), (-0.020, 0.250), (-0.110 - shift, 0.240)],
          [(-0.030 - shift, 0.086), (-0.135, 0.060), (-0.245 - shift, 0.070)],
          12, 0.044, off, "secondary", (66, 50, 41), sag=-0.04, group="sec")
    r([(-0.060, 0.280), (-0.095, 0.258), (-0.130, 0.222)], [(-0.225, 0.112), (-0.275, 0.082), (-0.320, 0.048)],
      6, 0.052, 0.0178, "secondary", (84, 65, 49), sag=-0.03, spread=0.2, group="tert")
    # fill the front of the wing, below the bend
    for off, shift in ((0.0140, 0.0), (0.0162, 0.010)):
        r([(0.098 - shift, 0.236), (0.058, 0.222), (0.012 - shift, 0.200)],
          [(0.048 - shift, 0.140), (-0.010, 0.115), (-0.070 - shift, 0.104)],
          11, 0.030, off, "covert", (98, 75, 54), spread=0.25, group="greater")
    # greater, median and lesser coverts
    for off, shift in ((0.0175, 0.0), (0.0195, 0.009)):
        r([(0.085 - shift, 0.232), (0.000, 0.282), (-0.100 - shift, 0.265)],
          [(0.018 - shift, 0.122), (-0.080, 0.110), (-0.190 - shift, 0.142)],
          15, 0.029, off, "covert", (108, 83, 61), sag=-0.05, pale=0.12, spread=0.28, lift=0.0030, group="greater")
    for off, shift in ((0.0210, 0.0), (0.0228, 0.007)):
        r([(0.106 - shift, 0.258), (0.040, 0.310), (-0.065 - shift, 0.300)],
          [(0.050 - shift, 0.165), (-0.040, 0.178), (-0.145 - shift, 0.192)],
          17, 0.025, off, "covert", (136, 107, 79), sag=-0.05, pale=0.20, spread=0.34, lift=0.0030, group="median")
    for off, shift in ((0.0238, 0.0), (0.0252, 0.006)):
        r([(0.114 - shift, 0.266), (0.062, 0.325), (-0.042 - shift, 0.325)],
          [(0.072 - shift, 0.204), (0.000, 0.232), (-0.102 - shift, 0.250)],
          20, 0.020, off, "covert", (132, 104, 78), sag=-0.04, pale=0.18, spread=0.38, lift=0.0028, group="lesser")
        r([(0.119 - shift, 0.268), (0.078, 0.322), (0.000 - shift, 0.342)],
          [(0.090 - shift, 0.230), (0.036, 0.275), (-0.052 - shift, 0.288)],
          21, 0.016, off + 0.0012, "covert", (126, 100, 76), pale=0.15, spread=0.38, lift=0.0025, group="lesser")
    r([(0.116, 0.250), (0.118, 0.283), (0.093, 0.322), (0.052, 0.344), (-0.002, 0.346)],
      [(0.092, 0.222), (0.088, 0.252), (0.062, 0.292), (0.020, 0.316), (-0.034, 0.318)],
      30, 0.012, 0.0272, "contour", (104, 82, 62), spread=0.22, group="leading")
    # scapulars lying over the shoulder
    r([(0.070, 0.350), (0.000, 0.346), (-0.080, 0.292)], [(-0.012, 0.288), (-0.092, 0.262), (-0.172, 0.196)],
      11, 0.036, 0.0262, "covert", (124, 100, 77), pale=0.18, spread=0.30, lift=0.0050, group="scap")
    r([(0.040, 0.356), (-0.030, 0.332), (-0.110, 0.258)], [(-0.060, 0.280), (-0.132, 0.240), (-0.205, 0.168)],
      10, 0.030, 0.0292, "covert", (116, 93, 72), pale=0.16, spread=0.30, lift=0.0060, group="scap")
    r([(0.085, 0.340), (0.030, 0.362), (-0.050, 0.322)], [(0.030, 0.305), (-0.040, 0.305), (-0.118, 0.255)],
      16, 0.020, 0.0300, "contour", (128, 103, 79), pale=0.12, spread=0.2, group="scap")
    # breast and flank feathers lapping over the lower edge
    r([(0.122, 0.230), (0.085, 0.165), (0.000, 0.108)], [(0.082, 0.152), (0.030, 0.098), (-0.072, 0.062)],
      20, 0.026, 0.0205, "contour", (88, 66, 47), spread=0.25, pale=0.05, group="flank")
    r([(0.100, 0.172), (0.050, 0.115), (-0.045, 0.092)], [(0.040, 0.104), (-0.020, 0.068), (-0.125, 0.050)],
      18, 0.030, 0.0165, "contour2", (68, 49, 35), spread=0.22, group="flank")
    r([(0.140, 0.272), (0.132, 0.215), (0.080, 0.130)], [(0.088, 0.222), (0.072, 0.152), (0.020, 0.088)],
      22, 0.020, 0.0085, "contour2", (112, 85, 60), spread=0.25, tuck=False, group="flank")
    return b


def tail(seed=21):
    rng = np.random.default_rng(seed)
    b = Builder()
    u = np.linspace(0, 1, 14)
    for i in range(12):
        t = (i - 5.5) / 5.5
        side = np.sign(t)
        yaw = np.radians(t * 14.0 + rng.uniform(-1.2, 1.2))
        pitch = np.radians(-33.0 + rng.uniform(-1.5, 1.5))
        L = 0.268 - 0.050 * abs(t) ** 1.4 + rng.uniform(-0.006, 0.006)  # a wedge
        d = np.array((np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)))
        up = norm((0.0, np.cos(pitch), np.sin(pitch)))
        base = np.array((t * 0.024, 0.092 - 0.024 * abs(t) ** 1.6, -0.158))
        spine = base + d * (u * L)[:, None] - up * ((0.010 + 0.018 * t * t) * u ** 1.4)[:, None]
        F.card(b, spine, np.tile(norm(up + np.array((side * 0.9 * abs(t), 0, 0))), (len(u), 1)), 0.0275, "tail",
               lin(240, 235, 221) * rng.uniform(0.84, 1.05), camber=0.30, roll=-0.13 * side)
    # upper coverts over the root, mottled
    for i in range(30):
        t = rng.uniform(-1, 1)
        base = np.array((t * 0.040, 0.128 - 0.016 * abs(t) + rng.uniform(-0.008, 0.008), -0.125 - rng.uniform(0, 0.03)))
        d = norm((t * 0.16, -0.50, -0.87))
        L = rng.uniform(0.070, 0.115)
        spine = base + d * (u * L)[:, None]
        col = lin(64, 49, 36) * rng.uniform(0.75, 1.2)
        F.card(b, spine, np.tile(norm((t * 1.4, 0.75, -0.35)), (len(u), 1)), 0.015, "contour", col, camber=0.2,
               roll=rng.normal(0, 0.08))
    # dark fluff under the root
    for i in range(80):
        t = rng.uniform(-1, 1)
        base = np.array((t * 0.052, 0.078 - 0.010 * abs(t) + rng.uniform(-0.012, 0.018), -0.070 - rng.uniform(0, 0.075)))
        d = norm((t * 0.12, -0.34 - rng.uniform(0, 0.25), -0.92))
        L = rng.uniform(0.060, 0.100)
        spine = base + d * (u * L)[:, None]
        F.card(b, spine, np.tile(norm((t * 0.9, -0.75 + abs(t), 0.35)), (len(u), 1)), 0.014,
               "contour2" if rng.random() < 0.5 else "fluff", lin(60, 43, 31) * rng.uniform(0.75, 1.3),
               camber=0.25, roll=rng.normal(0, 0.15))
    return b


def trousers(seed=31):
    """The shaggy feathered thighs, down to just above the toes."""
    rng = np.random.default_rng(seed)
    b = Builder()
    u = np.linspace(0, 1, 7)
    for sx in (1, -1):
        for y, z, radius, length, n in ((0.150, -0.012, 0.036, 0.085, 26), (0.130, -0.016, 0.034, 0.080, 24),
                                        (0.108, -0.016, 0.027, 0.066, 22), (0.087, -0.012, 0.019, 0.047, 18),
                                        (0.070, -0.006, 0.0145, 0.030, 14)):
            for i in range(n):
                a = 2 * np.pi * (i + rng.uniform(-0.3, 0.3)) / n
                radial = np.array((np.sin(a), 0.0, np.cos(a)))
                base = np.array((sx * 0.044, y + rng.uniform(-0.008, 0.008), z)) + radial * radius
                d = norm(np.array((0.0, -1.0, -0.30)) + radial * 0.10 + rng.normal(0, 0.07, 3))
                L = length * rng.uniform(0.8, 1.2)
                spine = base + d * (u * L)[:, None] + radial * (0.005 * np.sin(u * np.pi) - 0.004 * u ** 2)[:, None]
                F.card(b, spine, np.tile(radial, (len(u), 1)), 0.0100,
                       "contour" if rng.random() < 0.65 else "fluff",
                       lin(74, 54, 38) * rng.uniform(0.7, 1.35), camber=0.3, roll=rng.normal(0, 0.15))
    return b
