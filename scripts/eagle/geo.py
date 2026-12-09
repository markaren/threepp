"""Small geometry and noise helpers shared by the eagle parts."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator


def norm(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def srgb_to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def lin(r, g, b):
    """A colour picked in sRGB bytes, as the linear vertex colour."""
    return srgb_to_linear(np.array((r, g, b)) / 255.0)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


class Curve:
    """A monotone cubic through control rows; `at(a)` with a in [0, 1] over the keys."""

    def __init__(self, rows, keys=None):
        rows = np.asarray(rows, float)
        if keys is None:
            d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(rows, axis=0), axis=1))]
            keys = d / d[-1]
        self.f = PchipInterpolator(np.asarray(keys, float), rows, axis=0)

    def at(self, a):
        return self.f(np.clip(a, 0.0, 1.0))


def _hash(ix, iy, iz, seed):
    h = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ np.int64(seed * 2654435761 % (2 ** 31))
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float64) / 0xFFFFFF


def noise(p, scale, seed=0):
    """Value noise in [-1, 1] at points (..., 3)."""
    q = np.asarray(p, float) / scale
    i = np.floor(q).astype(np.int64)
    f = q - i
    f = f * f * (3 - 2 * f)
    out = 0.0
    for dx in (0, 1):
        wx = f[..., 0] if dx else 1 - f[..., 0]
        for dy in (0, 1):
            wy = f[..., 1] if dy else 1 - f[..., 1]
            for dz in (0, 1):
                wz = f[..., 2] if dz else 1 - f[..., 2]
                out = out + wx * wy * wz * _hash(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz, seed)
    return out * 2 - 1


def fbm(p, scale, octaves=4, seed=0, gain=0.5):
    out, amp, total = 0.0, 1.0, 0.0
    for o in range(octaves):
        out = out + amp * noise(p, scale / 2 ** o, seed + 17 * o)
        total += amp
        amp *= gain
    return out / total


class Builder:
    """Collects grids into one indexed mesh."""

    def __init__(self):
        self.P, self.N, self.UV, self.C, self.I = [], [], [], [], []
        self.count = 0

    def add(self, P, N, UV, C, I):
        self.P.append(P)
        self.N.append(N)
        self.UV.append(UV)
        self.C.append(C)
        self.I.append(I + self.count)
        self.count += len(P)

    def grid(self, P, uv=None, color=(1.0, 1.0, 1.0), outward=None, wrap=False):
        """P: (a, b, 3). wrap: the b direction closes on itself (uv then has b + 1 columns)."""
        P = np.asarray(P, float)
        a, b = P.shape[:2]
        du = np.gradient(P, axis=0)
        dv = (np.roll(P, -1, 1) - np.roll(P, 1, 1)) * 0.5 if wrap else np.gradient(P, axis=1)
        N = np.cross(du, dv)
        flip = False
        if outward is not None:
            outward = np.broadcast_to(outward, P.shape)
            flip = float(np.sum(N * outward)) < 0
        if flip:
            N = -N
        length = np.linalg.norm(N, axis=-1, keepdims=True)
        N = N / np.maximum(length, 1e-12)
        if outward is not None:
            bad = length[..., 0] < 1e-10
            N[bad] = norm(outward[bad])
        C = np.broadcast_to(np.asarray(color, float), P.shape)
        if wrap:
            P = np.concatenate([P, P[:, :1]], 1)
            N = np.concatenate([N, N[:, :1]], 1)
            C = np.concatenate([C, C[:, :1]], 1)
            b += 1
        if uv is None:
            uv = np.stack(np.meshgrid(np.linspace(0, 1, b), np.linspace(0, 1, a)), -1)
        i = np.arange(a * b).reshape(a, b)
        q00, q10, q11, q01 = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]
        tri = np.stack([q00, q10, q11, q00, q11, q01], -1).reshape(-1, 3)
        if flip:
            tri = tri[:, ::-1]
        self.add(P.reshape(-1, 3), N.reshape(-1, 3), np.asarray(uv, float).reshape(-1, 2), np.array(C).reshape(-1, 3), tri)

    def extend(self, other):
        if other.count:
            self.add(*other.arrays())

    def mirrored(self):
        """The same mesh reflected through x = 0."""
        out = Builder()
        if self.count:
            P, N, UV, C, I = self.arrays()
            s = np.array((-1.0, 1.0, 1.0))
            out.add(P * s, N * s, UV, C, I[:, ::-1])
        return out

    def arrays(self):
        return (np.concatenate(self.P), np.concatenate(self.N), np.concatenate(self.UV),
                np.concatenate(self.C), np.concatenate(self.I))


def tube(builder, path, radii, color=(1, 1, 1), n=14, squash=1.0, up=(0.0, 1.0, 0.0), uv_scale=None, cap=True):
    """A tube along `path` (k, 3) with per-point radii; squash flattens it along the frame's side."""
    path = np.asarray(path, float)
    radii = np.broadcast_to(np.asarray(radii, float), len(path)).copy()
    color = np.broadcast_to(np.asarray(color, float), (len(path), 3))
    t = norm(np.gradient(path, axis=0))
    ups = np.empty_like(path)
    u = np.asarray(up, float)
    for k in range(len(path)):
        u = u - t[k] * np.dot(u, t[k])
        if np.linalg.norm(u) < 1e-6:
            u = np.cross(t[k], (1.0, 0.0, 0.0))
        u = u / np.linalg.norm(u)
        ups[k] = u
    side = norm(np.cross(t, ups))
    if cap:  # close both ends to a point
        path = np.vstack([path[:1], path, path[-1:]])
        radii = np.r_[radii[0] * 0.02, radii, radii[-1] * 0.02]
        ups = np.vstack([ups[:1], ups, ups[-1:]])
        side = np.vstack([side[:1], side, side[-1:]])
        color = np.vstack([color[:1], color, color[-1:]])
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = side[:, None, :] * (np.cos(a) * squash)[None, :, None] + ups[:, None, :] * np.sin(a)[None, :, None]
    P = path[:, None, :] + ring * radii[:, None, None]
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    su, sv = uv_scale if uv_scale else (1.0, 1.0 / max(length[-1], 1e-6))
    uv = np.stack(np.broadcast_arrays(np.linspace(0, su, n + 1)[None, :], (length * sv)[:, None]), -1)
    builder.grid(P, uv, np.repeat(color[:, None, :], n, 1), outward=ring, wrap=True)
