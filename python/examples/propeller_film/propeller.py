"""A four-bladed ship's propeller laid down bead by bead.

The propeller's axis is y and its hub's middle the origin. A blade is built outwards from the hub:
every layer is one bead wide and follows the blade's section on a cylinder round the axis, as wire
arc additive manufacturing does it on a shaft. Blade 0 points along +x.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import threepp as tp

import solid as s
from solid import ramp

HUB = 0.170     # radius
HUB_TALL = 0.36
TIP_R = 0.90
PITCH = 1.55    # metres a turn
ROOT = HUB - 0.006
LAYERS = 123
LAYER = (TIP_R - ROOT) / LAYERS  # 6 mm
BEAD = 0.0085   # from one pass to the next on the face


def chord(r):
    x = np.clip((np.asarray(r, float) - ROOT) / (TIP_R - ROOT), 0, 1)
    body = np.interp(x, [0, .15, .3, .45, .6, .72, .82, .9, .95, .98, 1.0], [.300, .360, .435, .500, .540, .540, .500, .425, .335, .230, .070])
    return body


# The table above has corners; smoothed once and kept.
_X = np.linspace(ROOT, TIP_R, 1200)
_C = np.convolve(np.pad(chord(_X), 60, mode="edge"), np.hanning(121) / np.hanning(121).sum(), "valid")
_C[-60:] = np.minimum(_C[-60:], 0.050 + np.sqrt(np.maximum(1 - np.linspace(0, 1, 60) ** 2, 0)) * (_C[-60] - 0.050))


def section(r, u, less=0.0, thin=1.0):
    """Points of the blade's section at radius r, u = 0..1 round it from its leading edge. Arrays that broadcast.
    `less` is taken off its length, and its thickness is multiplied by `thin`."""
    r, u = np.broadcast_arrays(np.asarray(r, float), np.asarray(u, float))
    x = np.clip((r - ROOT) / (TIP_R - ROOT), 0, 1)
    c = np.maximum(np.interp(r, _X, _C) - less, 0)
    thick = (0.050 * (1 - x) ** 1.25 + 0.0105) * thin
    psi = 2 * math.pi * u
    along = 0.5 * np.cos(psi)
    # Fuller near the edges than an ellipse, and a little arched.
    n = 0.5 * thick * np.sign(np.sin(psi)) * np.abs(np.sin(psi)) ** 0.85 + 0.030 * c * (1 - 4 * along ** 2)
    a = along * c
    phi = np.arctan2(PITCH, 2 * math.pi * r)
    skew = math.radians(26) * x ** 2 - math.radians(5) * np.sin(math.pi * x)
    theta = (a * np.cos(phi) - n * np.sin(phi)) / r + skew
    y = a * np.sin(phi) + n * np.cos(phi) + 0.045 * x
    return np.stack([r * np.cos(theta), y, r * np.sin(theta)], -1)


def _wander(u, layer, seed):
    """How a bead strays from its line, -1..1, smooth along u and other in every layer."""
    rng = np.random.default_rng(seed)
    k = np.arange(1, 13)
    ph = rng.random((LAYERS + 2, 12)) * 2 * math.pi
    am = rng.normal(size=(LAYERS + 2, 12)) / np.sqrt(k)
    return (np.sin(2 * math.pi * k[None] * u[:, None] * 2.0 + ph[layer]) * am[layer]).sum(1) / 3.2


def _cross(a, b):
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1)


WORKERS = min(8, os.cpu_count() or 1)
_POOL = ThreadPoolExecutor(WORKERS)


class Beads:
    """The grid of one blade's skin: rows from the hub outwards, `rows` to a layer."""

    def __init__(self, around=320, rows=9, seed=0):
        self.around, self.rows = around, rows
        u = np.arange(around + 1) / around
        # Closer together at the edges, where the section bends.
        self.u = u - 0.055 * np.sin(4 * math.pi * u) / (4 * math.pi) * 4
        n = LAYERS * rows + 1
        self.h = np.arange(n) / rows  # height in layers
        U, H = np.meshgrid(self.u, self.h)
        self.U, self.H = U, H
        lay = np.minimum(H.astype(int), LAYERS - 1)
        f = H - lay
        dome = np.sqrt(np.maximum(1 - (2 * f - 1) ** 2, 0)) ** 0.8
        stray = _wander(U.reshape(-1), lay.reshape(-1), seed).reshape(U.shape)
        stray2 = _wander(U.reshape(-1) + 0.37, lay.reshape(-1), seed + 1).reshape(U.shape)
        # Where the arc was struck and where it went out, metal is heaped up.
        rng = np.random.default_rng(seed + 50)
        lump = np.zeros_like(U)
        for wide, much in ((0.0060, 1.0), (0.0045, 0.8)):
            start = rng.random(LAYERS)[lay]
            lump += much * np.exp(-((((U - start) + 0.5) % 1.0 - 0.5) / wide) ** 2)
        # Out of the skin: the bead's round, its own stray, its ends. The ripples the arc leaves are finer than this grid.
        self.out = 0.00185 * dome * (1 + 0.28 * stray) + 0.00045 * stray2 + 0.00080 * lump * dome
        self.rise = 0.18 * stray * (H > 0) * (H < LAYERS)
        i, j = np.meshgrid(np.arange(n - 1), np.arange(around), indexing="ij")
        a = (i * (around + 1) + j).reshape(-1)
        m = around + 1
        self.index = np.concatenate([np.stack([a, a + m, a + 1], 1), np.stack([a + 1, a + m, a + m + 1], 1)]).astype(np.uint32)
        self.uv = np.stack([U, H / LAYERS], -1).reshape(-1, 2).astype(np.float32)

    @staticmethod
    def _frame(r, u):
        """The blade's section at (r, u) and the skin's own normal there, from neighbours along u and r."""
        p = section(r, u)
        n = _cross(section(r, u + 1e-3) - section(r, u - 1e-3), section(r + 1e-3, u) - section(r - 1e-3, u))
        n /= np.maximum(np.sqrt((n * n).sum(-1)), 1e-12)[..., None]
        return p, n

    def _bumpy(self, p, n, rows, at, last):
        """Normals of the bumpy surface for grid rows `rows`; p and n start at grid row `at`."""
        i, j = rows.start - at, rows.stop - at
        q, n = p[i:j], n[i:j]
        gu = np.empty_like(q)
        gu[:, 1:-1] = q[:, 2:] - q[:, :-2]
        gu[:, 0] = gu[:, -1] = q[:, 1] - q[:, -2]
        k = np.arange(rows.start, rows.stop)
        gr = p[np.minimum(k + 1, last) - at] - p[np.maximum(k - 1, 0) - at]
        m = _cross(gu, gr)
        size = np.sqrt((m * m).sum(-1))
        m = np.where((size > 1e-13)[..., None], m / np.maximum(size, 1e-20)[..., None], n)
        return np.where(((m * n).sum(-1) < 0)[..., None], -m, m)

    def _whole(self):
        """The finished blade, computed once: metal that has been laid does not move again."""
        self.full = np.clip(self.H + self.rise, 0, LAYERS)
        self.base, self.normal = self._frame(ROOT + self.full * LAYER, self.U)
        self.sign = -1.0 if self.normal[len(self.normal) // 3, self.around // 4, 1] < 0 else 1.0
        self.normal *= self.sign
        p = self.base + self.normal * self.out[..., None]
        self.P = p.astype(np.float32)
        self.N = self._bumpy(p, self.normal, range(0, len(p)), 0, len(p) - 1).astype(np.float32)
        self.p, self.n = self.P.copy(), self.N.copy()
        self.dirty = len(p)  # the first row of p and n that differs from the whole blade's

    def points(self, front=None):
        """Positions and normals as grids. `front` is the height in layers the blade has reached, for each u:
        what lies beyond is folded onto it. The arrays are the grid's own and are written again by the next call."""
        if not hasattr(self, "full"):
            self._whole()
        if front is None:
            return self.P.copy(), self.N.copy()
        last = len(self.full) - 1
        over = self.full > front[None]
        folded = over.any(1)
        first = max(int(folded.argmax()) - 1, 0) if folded.any() else last + 1  # a normal reaches one row down
        if self.dirty < first:
            self.p[self.dirty:first], self.n[self.dirty:first] = self.P[self.dirty:first], self.N[self.dirty:first]
        self.dirty = first
        if first > last:
            return self.p, self.n
        # Folded points depend on their column alone, up to how far the bead stands out.
        cp, cn = self._frame(ROOT + front * LAYER, self.u)
        cn = cn * self.sign
        step = max(24, math.ceil((last + 1 - first) / WORKERS))

        def strip(a):
            rows = range(a, min(a + step, last + 1))
            lo, hi = max(rows.start - 1, 0), min(rows.stop + 1, last + 1)
            o = over[lo:hi, :, None]
            n = np.where(o, cn[None], self.normal[lo:hi])
            p = np.where(o, cp[None], self.base[lo:hi]) + n * self.out[lo:hi, :, None]
            self.p[rows.start:rows.stop] = p[rows.start - lo:rows.stop - lo]
            self.n[rows.start:rows.stop] = self._bumpy(p, n, rows, lo, last)
        list(_POOL.map(strip, range(first, last + 1, step)))
        return self.p, self.n


PASSES = 4  # rows of the face's textures: no side has more passes before it meets the other


def cap(front, at=None, across=40):
    """The face the next layer goes on: passes side by side along the outline, from both sides to the middle.
    `front` is the height in layers at each u of `at`; where one side is higher, that is a pass on top of the others.
    (positions, normals, uv, index); u goes on round the outline and v is the way in, in units of PASSES beads."""
    at = np.linspace(0, 1, len(front)) if at is None else at
    half = (len(at) - 1) // 2
    u = np.asarray(at)[:half + 1, None]
    hs = [np.interp(w[:, 0], at, front)[:, None] for w in (u, 1 - u)]
    low = np.minimum(*hs)
    wide = np.linalg.norm(section(ROOT + low * LAYER, u) - section(ROOT + low * LAYER, 1 - u), axis=-1)
    v = np.linspace(0, 1, across + 1)[None]
    m = 0.5 * wide * v
    P, N, V, I = [], [], [], []
    for side, (w, h) in enumerate(zip((u, 1 - u), hs)):
        x = m / BEAD
        level = low + (h - low) * (1 - ramp(x, 0.78, 1.10))
        near, far = section(ROOT + level * LAYER, w), section(ROOT + level * LAYER, 1 - w)
        p = near + (far - near) * (0.5 * v)[..., None]
        # Each pass strays a little, but the outermost keeps to the edge.
        stray = 0.11 * np.sin(23 * w + 1.0 + 40 * m + side) + 0.07 * np.sin(61 * w + 2.2 + 90 * m)
        q = np.maximum(x + ramp(x, 0.0, 1.0) * stray, 0)
        f = q - np.floor(q)
        dome = np.sqrt(np.maximum(1 - (2 * f - 1) ** 2, 0)) ** 0.8
        lift = 0.0017 * dome * (1 + 0.22 * np.sin(37 * w + 5 * np.floor(q) + side)) * ramp(wide, 0.0, 0.006) * ramp(0.5 * wide - m, 0.0, 0.0022)
        axis = p * [1, 0, 1]
        axis /= np.linalg.norm(axis, axis=-1)[..., None]
        p = p + axis * lift[..., None]
        n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))
        k = np.linalg.norm(n, axis=-1)
        n = np.where((k > 1e-13)[..., None], n / np.maximum(k, 1e-20)[..., None], axis)
        n = np.where((np.einsum("...i,...i->...", n, axis) < 0)[..., None], -n, n)
        i, j = np.meshgrid(np.arange(half), np.arange(across), indexing="ij")
        q = (i * (across + 1) + j).reshape(-1)
        idx = np.concatenate([np.stack([q, q + 1, q + across + 1], 1), np.stack([q + 1, q + across + 2, q + across + 1], 1)])
        R = p.reshape(-1, 3)
        face = np.cross(R[idx[:, 1]] - R[idx[:, 0]], R[idx[:, 2]] - R[idx[:, 0]])
        if (face * axis.reshape(-1, 3)[idx[:, 0]]).sum() < 0:
            idx = idx[:, ::-1]
        I.append(idx + sum(len(z) for z in P))
        P.append(R)
        N.append(n.reshape(-1, 3))
        V.append(np.stack(np.broadcast_arrays(w, x / PASSES), -1).reshape(-1, 2))
    return tuple(np.concatenate(z).astype(k) for z, k in ((P, np.float32), (N, np.float32), (V, np.float32), (I, np.uint32)))


# --------------------------------------------------------------------------- #
# Bronze
# --------------------------------------------------------------------------- #

# Reflectance of nickel aluminium bronze: as it is ground bright, and under the films welding leaves on it, thin to thick.
POLISHED = np.array([0.87, 0.64, 0.395], np.float32)
FILMS = np.array([(0.00, 0.64, 0.475, 0.300), (0.10, 0.580, 0.415, 0.250), (0.24, 0.500, 0.345, 0.200), (0.42, 0.375, 0.240, 0.135), (0.60, 0.270, 0.165, 0.115),
                  (0.76, 0.200, 0.142, 0.138), (0.88, 0.172, 0.168, 0.182), (1.00, 0.200, 0.168, 0.132)], np.float32)
SMUT = np.array([0.070, 0.062, 0.056], np.float32)


def film_colour(d):
    d = np.clip(d, 0, 1)
    return np.stack([np.interp(d, FILMS[:, 0], FILMS[:, k]) for k in (1, 2, 3)], -1).astype(np.float32)


def _u8(z):
    return np.clip(np.rint(z * 255), 0, 255).astype(np.uint8)


def _maps(col, rough, metal, hx, hy):
    """Textures of colour, roughness and metalness, and the normals of a surface that rises hx and hy a metre each way."""
    k = 1 / np.sqrt(1 + hx * hx + hy * hy)
    n = np.stack([-hx * k, -hy * k, k], -1)
    orm = np.stack([np.ones_like(rough), np.clip(rough, 0.05, 1), np.clip(metal, 0, 1)], -1)
    return s.texture(_u8(s.srgb(col)), True), s.texture(_u8(orm), False), s.texture(_u8(n * 0.5 + 0.5), False)


def _slope(H, wide, tall):
    """How a height map rises along x and y; it closes along x."""
    h, w = H.shape
    x = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) * (0.5 * w / wide)
    y = np.empty_like(H)
    y[1:-1] = (H[2:] - H[:-2]) * (0.5 * h / tall)
    y[0], y[-1] = y[1], y[-2]
    return x, y


def _welds(w, h, tall, beads, seed, smoky=0.75, warm=0.17):
    """Metal as it was laid, `beads` rows of it one above the other over `tall` metres, a metre round: textures of
    colour, roughness and metalness, and normals."""
    rng = np.random.default_rng(seed)
    u, y = (np.arange(w, dtype=np.float32) + .5) / w, (np.arange(h, dtype=np.float32) + .5) / h
    lay = np.minimum((y * beads).astype(int), beads - 1)
    f = (y * beads - lay).astype(np.float32)[:, None]

    def cloud(freq, octaves, sd, n=768):
        # Noise that closes round the section.
        k = max(int(n * tall / 0.736), 48)
        a, b = np.meshgrid(2 * math.pi * (np.arange(n) + .5) / n, (np.arange(k) + .5) / k * tall)
        q = np.stack([np.cos(a) * 0.16, b, np.sin(a) * 0.16], -1).reshape(-1, 3).astype(np.float32)
        return cv2.resize(s.fbm(q, freq, octaves, sd + seed).reshape(k, n).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    def beadwise(cells):
        # Another line of noise along every bead.
        r = rng.random((beads, cells), np.float32)
        r = cv2.resize(np.concatenate([r, r[:, :1]], 1), (w, beads), interpolation=cv2.INTER_CUBIC)
        return np.clip(r, 0, 1)[lay]

    big, mid, soot = cloud(8.0, 4, 80), cloud(60.0, 4, 90), cloud(5.0, 5, 86)
    long, short = beadwise(9), beadwise(60)
    # How hot the blade was as it grew: it wanders over many beads, and jumps a little from one to the next.
    band = np.cumsum(rng.normal(size=beads + 1))[1:]
    if beads > 20:
        band = cv2.GaussianBlur((band - np.linspace(band[0], band[-1], beads)).astype(np.float32)[:, None], (0, 0), 2.6)[:, 0]
    band = (band - band.mean()) / max(band.std(), 1e-6) * 0.13 + rng.normal(size=beads) * 0.05
    edge = np.exp(-np.minimum(np.minimum(u, 1 - u), np.abs(u - .5)) / 0.022)[None]
    d = warm + 0.45 * band[lay][:, None].astype(np.float32) + 0.70 * (big - 0.5) + 0.12 * (long - 0.5) + 0.30 * edge
    dome = np.sqrt(np.maximum(1 - (2 * f - 1) ** 2, 0))
    valley = (1 - dome) ** 1.3

    # The pool froze in ripples, round crests with sharp lines between them, bent back from where it was going;
    # every other bead goes the other way.
    way = np.where(lay % 2, 1.0, -1.0).astype(np.float32)[:, None]
    phase = u[None] * 385 + way * 1.05 * (2 * f - 1) ** 2 + 1.7 * short + 6.0 * long + rng.random(beads).astype(np.float32)[lay][:, None]
    crest = np.abs(np.cos(math.pi * phase))
    deep = 0.25 + 1.0 * short * (0.4 + mid)
    H = 1.75e-4 * crest * dome ** 0.6 * deep
    line = (1 - crest) ** 3 * np.minimum(deep, 1) * dome
    grain = cv2.GaussianBlur(rng.standard_normal((h, w), np.float32), (0, 0), 1.1)
    H += grain / grain.std() * 5.0e-6

    col = film_colour(d + 0.10 * line) * (0.88 + 0.16 * mid + 0.08 * short)[..., None]
    smut = np.clip(smoky * 0.55 * ramp(soot + 0.35 * (mid - 0.5), 0.46, 0.88) * (0.3 + 0.9 * mid) + 0.98 * valley * (0.65 + 0.5 * mid) + 0.30 * line, 0, 0.94)
    # Spatter that stuck.
    px, py = w / 1.0, h / tall
    for _ in range(int(900 * tall / 0.736) + 60):
        r = 0.00024 + 0.00085 * rng.random() ** 3
        cx, cy = rng.random() * w, rng.random() * h
        i, j = int(cx), int(cy)
        a, b = int(4 * r * px) + 2, int(4 * r * py) + 2
        ys = np.arange(max(j - b, 0), min(j + b, h))
        xs = np.arange(i - a, i + a)
        e = np.sqrt(((xs[None] + .5 - cx) / px) ** 2 + ((ys[:, None] + .5 - cy) / py) ** 2) / r
        at = np.ix_(ys, xs % w)
        H[at] += (0.55 * r * np.sqrt(np.maximum(1 - e * e, 0))).astype(np.float32)
        halo = np.clip(np.exp(-(e / 2.0) ** 2) * 0.55, 0, 1).astype(np.float32)
        smut[at] = np.maximum(smut[at], halo)
        col[at] = np.where((e < 1)[..., None], film_colour(np.full(1, 0.15 + 0.5 * rng.random())), col[at])
    col = col * (1 - smut)[..., None] + SMUT * smut[..., None]
    rough = 0.215 + 0.12 * np.clip(d, 0, 1) + 0.12 * (mid - 0.5) + 0.08 * (short - 0.5) + 0.42 * smut
    return _maps(col, rough, 1 - 0.60 * smut, *_slope(H, 1.0, tall))


def raw_textures(seed=0):
    """For a blade's skin, over (u, height), and for the face on top of it, over (u, the way in)."""
    return _welds(4096, 4096, TIP_R - ROOT, LAYERS, seed), _welds(4096, 512, PASSES * BEAD, PASSES, seed + 7, 0.6, 0.15)


def raw_material(maps, **k):
    m = tp.MeshStandardMaterial(color=0xffffff, roughness=0.75, metalness=1.0, **k)
    m.map, m.roughness_map, m.metalness_map, m.normal_map = maps[0], maps[1], maps[1], maps[2]
    return m


def polished_material(w=2048):
    """Ground by hand and buffed: a mirror that is not quite flat, with a few hands on it. The wheel's lines show in how
    dull it is, not in its normals: below a roughness of 0.25 the renderer follows one ray, and lines tear what it meets."""
    rng = np.random.default_rng(5)
    a, b = np.meshgrid(2 * math.pi * np.arange(512) / 512, np.arange(512) / 512 * 0.74)
    q = np.stack([np.cos(a) * 0.16, b, np.sin(a) * 0.16], -1).reshape(-1, 3).astype(np.float32)
    up = lambda z: cv2.resize(z.reshape(512, 512).astype(np.float32), (w, w), interpolation=cv2.INTER_CUBIC)
    wave, cloud, wipe = up(s.fbm(q, 17.0, 2, 120)), up(s.fbm(q, 9.0, 4, 130)), up(s.fbm(q * [0.35, 2.4, 0.35], 14.0, 4, 140))
    # The wheel went along the section, in passes that swing a little.
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(w, dtype=np.float32))
    line = rng.standard_normal((w, 1), np.float32)
    line = np.repeat(0.7 * line + 0.3 * cv2.GaussianBlur(line, (1, 0), 1.5), 64, 1) + 0.6 * rng.standard_normal((w, 64), np.float32)
    line = cv2.resize(line, (w, w), interpolation=cv2.INTER_LINEAR)
    line = cv2.remap(line, x, y + 26 * np.sin(2 * math.pi * x / w * 2) + 60 * (wave - 0.5), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    smear = ramp(wipe, 0.56, 0.72)
    rough = 0.105 + 0.020 * np.abs(line) * (0.3 + cloud) + 0.035 * ramp(cloud, 0.45, 0.75) + 0.045 * smear
    for _ in range(26):  # fingers
        cx, cy, t = rng.random() * w, rng.random() * w, rng.random() * 3.1
        dx, dy = (x - cx) * 1000 / w, (y - cy) * 740 / w
        p, r = dx * math.cos(t) + dy * math.sin(t), -dx * math.sin(t) + dy * math.cos(t)
        rough += 0.06 * np.clip(1.4 - np.sqrt((p / 9) ** 2 + (r / 6) ** 2), 0, 1)
    rough = np.minimum(rough, 0.235)  # still a mirror to the renderer everywhere
    dull = (0.30 * smear + 0.35 * ramp(cloud, 0.55, 0.8))[..., None]
    col = np.array([0.87, 0.615, 0.355], np.float32) * (1 - dull) + np.array([0.76, 0.525, 0.295], np.float32) * dull
    m = tp.MeshStandardMaterial(color=0xffffff, roughness=1.0, metalness=1.0)
    m.map, m.roughness_map, m.normal_map = _maps(col, rough, np.ones_like(rough), 0 * rough, 0 * rough)
    m.metalness_map = m.roughness_map
    return m


def _solid(g, m):
    out = tp.Mesh(g, m)
    out.cast_shadow = out.receive_shadow = True
    return out


def finished_blade(seed=0, off=0.00012):
    """Geometry of a whole blade as it was welded, with its tip closed: (skin, tip)."""
    path = s.CACHE / f"blade_{seed}_{off}_{_source()}.npz"
    if path.exists():
        z = np.load(path)
        P, T, N, V = z["p"], z["t"], z["n"], z["v"]
    else:
        b = Beads(seed=seed)
        p, n = b.points()
        extent = float(np.ptp(p.reshape(-1, 3), axis=0).max())
        g = tp.simplify_geometry(s.geometry(p.reshape(-1, 3), b.index, n.reshape(-1, 3), b.uv), 0.02, off / extent)
        T = g.get_index().reshape(-1, 3)
        used, T = np.unique(T, return_inverse=True)
        T = T.reshape(-1, 3)
        P, V = g.get_attribute("position")[used], g.get_attribute("uv")[used]
        # No vertex was moved, so each still has the normal it had.
        from scipy.spatial import cKDTree
        N = n.reshape(-1, 3)[cKDTree(np.concatenate([p.reshape(-1, 3), b.uv], 1)).query(np.concatenate([P, V], 1))[1]]
        print(f"blade: {len(b.index)} -> {len(T)} triangles", flush=True)
        s.CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(path, p=P, t=T, n=N, v=V)
    tip = cap(np.full(321, float(LAYERS)))
    return s.geometry(P, T, N, V), s.geometry(tip[0], tip[3], tip[1], tip[2])


FILLET = 0.026


def ground_blade(around=720, waves=0.0055):
    """A blade as it leaves the grinder: a round edge all the way about its tip, a fillet where it leaves the hub,
    and the hand that held the wheel."""
    u = np.arange(around + 1) / around
    u = (u - 0.055 * np.sin(4 * math.pi * u) / math.pi)[None]
    # Rows close together where it bends: in the fillet, from the shaft up, and round the tip.
    a = np.linspace(0, math.pi / 2, 30)
    end, edge = 0.037, 0.005  # where its outline and its thickness begin to close
    y, z = np.sin(np.linspace(0, math.asin(1 - edge / end), 45)), np.sin(np.linspace(0, math.pi / 2, 30))
    r = np.concatenate([[HUB - 0.006], HUB + FILLET * (1 - np.cos(a)), np.linspace(HUB + FILLET, TIP_R - end, 190)[1:], TIP_R - end * (1 - y[1:]), TIP_R - edge * (1 - z[1:])])[:, None]
    out = np.concatenate([[FILLET + 0.004], FILLET * (1 - np.sin(a)), np.zeros(len(r) - 31)])[:, None]
    less, thin = 0.050 * ramp(r, TIP_R - 0.110, TIP_R - end), np.sqrt(np.maximum(1 - ((r - (TIP_R - edge)).clip(0) / edge) ** 2, 0))
    p = section(r, u, less, thin)
    n = _cross(section(r, u + 1e-3) - section(r, u - 1e-3), section(r + 1e-3, u) - section(r - 1e-3, u))
    n /= np.sqrt((n * n).sum(-1))[..., None]
    k = around // 4
    n *= np.sign(((p[60, k] - p[60, around - k]) * n[60, k]).sum())
    p = p + n * out[..., None]
    # The fillet lies against the shaft, which is round.
    p[..., [0, 2]] *= (r / np.hypot(p[..., 0], p[..., 2]))[..., None]
    rng = np.random.default_rng(8)
    w = np.zeros(p.shape[:2])
    for _ in range(48):
        q = rng.normal(size=3)
        q *= 2 * math.pi / rng.uniform(0.05, 0.16) / np.linalg.norm(q)
        w += waves / np.linalg.norm(q) / 48 ** 0.5 * 1.41 * np.sin(p @ q + rng.random() * 6.3)
    p = p + n * w[..., None]
    p[-1] = p[-1].mean(0)
    p[:, -1] = p[:, 0]
    du, dr = np.empty_like(p), np.gradient(p, axis=0)
    du[:, 1:-1] = p[:, 2:] - p[:, :-2]
    du[:, 0] = du[:, -1] = p[:, 1] - p[:, -2]
    m = _cross(du, dr)
    size = np.sqrt((m * m).sum(-1))[..., None]
    m = np.where(size > 1e-14, m / np.maximum(size, 1e-20), n)
    m *= np.sign((m[60] * n[60]).sum())
    tip = p[-1, 0] * [1, 0, 1]
    m[-1] = tip / np.linalg.norm(tip)
    rows = len(r)
    i, j = np.meshgrid(np.arange(rows - 1), np.arange(around), indexing="ij")
    a, c = (i * (around + 1) + j).reshape(-1), around + 1
    T = np.concatenate([np.stack([a, a + c, a + 1], 1), np.stack([a + 1, a + c, a + c + 1], 1)]).astype(np.uint32)
    P, N = p.reshape(-1, 3).astype(np.float32), m.reshape(-1, 3).astype(np.float32)
    if (np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]) * N[T[:, 0]]).sum() < 0:
        T = T[:, ::-1]
    V = np.stack(np.broadcast_arrays(u, (r - ROOT) / (TIP_R - ROOT)), -1).reshape(-1, 2).astype(np.float32)
    return s.geometry(P, np.ascontiguousarray(T), N, V)


def _source():
    import hashlib
    import inspect
    text = "".join(inspect.getsource(f) for f in (section, chord, _wander, _cross, Beads, finished_blade)) + repr((HUB, TIP_R, PITCH, LAYER, ROOT, LAYERS))
    return hashlib.sha1(text.encode() + _X.tobytes() + _C.tobytes()).hexdigest()[:10]


def heat_colour(t):
    """What metal at t = 0..1 (dull red to melting) sends out."""
    t = np.clip(np.asarray(t, np.float32), 0, 1)[..., None]
    lo, mid, hi = np.array([0.50, 0.022, 0.0]), np.array([1.0, 0.150, 0.012]), np.array([1.0, 0.52, 0.17])
    c = np.where(t < 0.5, lo + (mid - lo) * t * 2, mid + (hi - mid) * (t * 2 - 1))
    return c * t ** 2.0


class GrowingBlade(tp.Group):
    """The blade under the torch. ``grow(front, u_torch)`` takes the height reached in layers, for each u."""

    GLOW = (512, 128)

    def __init__(self, maps, around=320, rows=9, seed=0):
        super().__init__()
        maps, face = maps
        self.beads = Beads(around, rows, seed)
        self.glow = s.texture(np.zeros((LAYERS, 512, 3), np.uint8), True)
        self.glow.mag_filter = tp.Filter.Linear
        self.cap_glow = s.texture(np.zeros((32, 512, 3), np.uint8), True)
        for t in (self.glow, self.cap_glow):
            t.generate_mipmaps = False
            t.min_filter = tp.Filter.Linear
            t.wrap_t = tp.TextureWrapping.ClampToEdge
        self.materials = []
        p, n = self.beads.points()
        self.skin = _solid(s.geometry(p.reshape(-1, 3), self.beads.index, n.reshape(-1, 3), self.beads.uv), self._material(maps, self.glow))
        P, N, V, I = cap(np.full(around + 1, float(LAYERS)), self.beads.u)
        self.top = _solid(s.geometry(P, I, N, V), self._material(face, self.cap_glow))
        for m in (self.skin, self.top):
            m.frustum_culled = False
            self.add(m)

    def _material(self, maps, glow):
        m = raw_material(maps)
        m.emissive = tp.Color(1, 1, 1)
        m.emissive_map = glow
        m.emissive_intensity = 11.0
        self.materials.append(m)
        return m

    def grow(self, front, u_torch=None, trail=None):
        """`trail(u)` is the heat 0..1 of the metal laid last at u; it fades over the layers below."""
        front = np.clip(np.asarray(front, float), 0.02, LAYERS)
        p, n = self.beads.points(front)
        self.skin.geometry.update_attribute("position", p.reshape(-1, 3))
        self.skin.geometry.update_attribute("normal", n.reshape(-1, 3))
        P, N, _, _ = cap(front, self.beads.u)
        self.top.geometry.update_attribute("position", P)
        self.top.geometry.update_attribute("normal", N)
        img = np.zeros((LAYERS, 512, 3), np.float32)
        capimg = np.zeros((32, 512, 3), np.float32)
        if trail is not None:
            u = (np.arange(512) + 0.5) / 512
            f = np.interp(u, self.beads.u, front)
            heat = trail(u)
            # More than ten layers down the glow is less than one step of the texture.
            lo, hi = max(int(f.min()) - 10, 0), min(int(f.max()) + 3, LAYERS)
            below = f[None] - (np.arange(lo, hi) + 0.5)[:, None]
            img[lo:hi] = heat_colour(heat[None] * np.exp(-np.maximum(below, 0) / 1.3) * (below > -1.5))
            into = (np.arange(32) + 0.5)[:, None] / 32 * PASSES
            capimg = heat_colour(heat[None] * np.exp(-np.maximum(into - 0.8, 0) / 0.55))
        for t, a in ((self.glow, img), (self.cap_glow, capimg)):
            t.update_data(np.clip(np.rint(s.srgb(a) * 255), 0, 255).astype(np.uint8))


def _digit(k):
    """A figure as a hand draws it, strokes within 0..1."""
    return {1: [(.30, .70), (.55, 1.0), (.52, 0.0)], 2: [(.12, .74), (.35, 1.0), (.72, .90), (.66, .55), (.15, .04), (.88, .08)],
            3: [(.15, .92), (.60, 1.0), (.72, .74), (.38, .54), (.78, .40), (.66, .06), (.12, .06)], 4: [(.62, 0.0), (.66, 1.0), (.10, .34), (.92, .38)]}[k]


class Hub(tp.Group):
    """The turned shaft the blades stand on. ``welded(n, ground)``: how many blades have left their heat on it,
    and which one's root has been ground bright again."""

    def __init__(self, blades=4, w=2048, h=2048):
        super().__init__()
        import robot as rb
        from scipy.spatial import cKDTree
        t = HUB_TALL / 2
        prof = [(-t, 0.060), (-t, HUB - 0.012), (-t + 0.004, HUB - 0.008), (-t + 0.030, HUB - 0.002), (-t + 0.034, HUB)]
        prof += [(t - 0.034, HUB), (t - 0.030, HUB - 0.002), (t - 0.004, HUB - 0.008), (t, HUB - 0.012), (t, 0.078), (t - 0.004, 0.074), (t - 0.06, 0.066), (t - 0.06, 0.0)]
        prof = np.array(prof)
        P, T, N, _ = rb.lathe(prof, 160, 0.35)
        # Unrolled: round it, and along its outline.
        run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))])
        ring = np.repeat(np.stack([run[:-1], run[1:]], 1).reshape(-1), 161) / run[-1]
        V = np.stack([np.tile(np.linspace(0, 1, 161), len(P) // 161), ring], 1)
        a, r = np.meshgrid(2 * math.pi * (np.arange(w) + .5) / w, (np.arange(h) + .5) / h * run[-1])
        X, R = np.interp(r, run, prof[:, 0]), np.interp(r, run, prof[:, 1])
        q = np.stack([-R * np.cos(a), X, R * np.sin(a)], -1).reshape(-1, 3).astype(np.float32)  # as it stands
        rng = np.random.default_rng(3)
        small = lambda freq, o, sd: cv2.resize(s.fbm(q.reshape(h, w, 3)[::4, ::4].reshape(-1, 3), freq, o, sd).reshape(h // 4, w // 4).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        big, mid, wipe = small(7.0, 4, 150), small(55.0, 4, 155), small(16.0, 4, 160)
        line = rng.standard_normal((h, 1), np.float32)
        line = np.repeat(0.8 * line + 0.7 * cv2.GaussianBlur(line, (1, 0), 2.0), w, 1)
        d = 0.07 + 0.16 * (big - 0.45) + 0.05 * (mid - 0.5)
        # Coolant that dried, oil from gloves, dust from the weld on what faces up.
        stain = ramp(wipe + 0.3 * (mid - 0.5), 0.52, 0.80) * 0.16
        inside = (R < 0.0785).astype(np.float32)
        dust = np.where((X > t - 0.002) & (R > 0.079), 0.30 + 0.5 * mid, 0.0)
        base = film_colour(d) * (0.97 + 0.012 * line + 0.10 * (mid - 0.5))[..., None]
        grey = np.clip(stain + 0.55 * inside, 0, 0.85)[..., None]
        base = base * (1 - grey) + np.array([0.19, 0.145, 0.095], np.float32) * grey
        base = base * (1 - 0.45 * dust[..., None]) + SMUT * 1.6 * 0.45 * dust[..., None]
        rough = 0.275 + 0.008 * line + 0.18 * np.clip(d, 0, 1) + 0.30 * stain + 0.25 * inside + 0.35 * dust
        metal = 1 - 0.35 * stain - 0.5 * dust - 0.4 * inside
        # A mark over every root, in paint pen, before anything was welded.
        paint = np.zeros((h, w), np.float32)
        for k in range(4):
            at = (0.5 - k * 0.25) % 1.0 + 0.035
            pts = np.array(_digit(k + 1)) + rng.normal(size=(len(_digit(k + 1)), 2)) * 0.03
            y0 = np.interp(t - 0.072, prof[4:6, 0], run[4:6]) / run[-1] * h
            pts = np.stack([(at * w + pts[:, 0] * 0.026 / (2 * math.pi * HUB) * w), y0 + pts[:, 1] * 0.034 / run[-1] * h], 1)
            for shift in (-w, 0, w):
                cv2.polylines(paint, [np.rint((pts + [shift, 0]) * 16).astype(np.int32)], False, 1.0, max(2, int(0.0036 / run[-1] * h)), cv2.LINE_AA, 4)
        paint = cv2.GaussianBlur(paint, (0, 0), 1.0) * (0.70 + 0.5 * mid).clip(0, 0.95)
        near = np.stack([cKDTree(self._root(k)).query(q, workers=-1)[0].reshape(h, w) for k in range(blades)]).astype(np.float32)
        side = ((R > HUB - 0.0125) & (np.abs(X) < t - 0.001)).astype(np.float32)
        hx, hy = _slope(cv2.GaussianBlur((mid - 0.5) * 6e-5, (0, 0), 2.0), 2 * math.pi * HUB, run[-1])
        hy = hy + 0.030 * line
        self.maps = []
        for n in range(blades + 2):
            heat, bright = np.zeros_like(rough), np.zeros_like(rough)
            for k in range(min(n, blades)):
                e = near[k] * (1 + 0.20 * (big - 0.5) + 0.06 * (mid - 0.5))
                if n > blades and k == 0:
                    bright = np.maximum(bright, side * (1 - ramp(e, 0.034, 0.050)))
                else:
                    # From the weld outwards: grey scale, blue, violet, brown, straw.
                    heat = np.maximum(heat, side * np.interp(e, [0.0, 0.006, 0.013, 0.022, 0.036, 0.055, 0.080], [1.0, 0.95, 0.80, 0.62, 0.40, 0.20, 0.0]).astype(np.float32))
            has = ramp(heat, 0.0, 0.25)[..., None]
            col = base * (1 - has) + film_colour(np.maximum(heat, d)) * (0.85 + 0.3 * mid)[..., None] * has
            rg = np.maximum(rough, 0.262) + 0.16 * heat
            col = col * (1 - bright[..., None]) + POLISHED * 0.94 * bright[..., None]
            rg = rg * (1 - bright) + np.maximum(0.275 + 0.008 * line, 0.262) * bright
            col = col * (1 - paint[..., None]) + np.array([0.74, 0.73, 0.68], np.float32) * paint[..., None]
            self.maps.append(_maps(col, rg * (1 - paint) + 0.55 * paint, metal * (1 - paint), hx, hy))
        self.material = tp.MeshStandardMaterial(color=0xffffff, roughness=1.0, metalness=1.0)
        self.body = _solid(s.geometry(P, T, N, V), self.material)
        self.body.rotation.z = math.pi / 2
        self.add(self.body)
        self.n = None
        self.welded(blades)

    def still(self):
        """Another one like it, done and left alone."""
        m = tp.MeshStandardMaterial(color=0xffffff, roughness=1.0, metalness=1.0)
        m.map, m.roughness_map, m.metalness_map, m.normal_map = (self.maps[4][i] for i in (0, 1, 1, 2))
        out = _solid(self.body.geometry, m)
        out.rotation.z = math.pi / 2
        return out

    @staticmethod
    def _root(k):
        """The line blade k meets the shaft on."""
        p = section(HUB, np.linspace(0, 1, 600))
        c, sn = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
        return np.stack([p[:, 0] * c + p[:, 2] * sn, p[:, 1], -p[:, 0] * sn + p[:, 2] * c], 1)

    def welded(self, n, ground=False):
        n = n + 1 if ground else n
        if n != self.n:
            self.n = n
            m = self.material
            m.map, m.roughness_map, m.metalness_map, m.normal_map = (self.maps[n][i] for i in (0, 1, 1, 2))
            m.needs_update()
