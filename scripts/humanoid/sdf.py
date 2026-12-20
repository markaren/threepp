"""Signed distance shapes on the GPU (torch) and their meshing.

A shape is a function from points (N, 3) to distances (N,), negative inside, metres. mesh() samples
one on a grid, extracts the surface, moves every vertex onto the exact zero set, takes the normals
from the distance gradient and simplifies with meshoptimizer. Shading therefore follows the shape
itself and not the triangles.
"""
import ctypes
import os

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def T(v):
    return torch.as_tensor(np.asarray(v, dtype=np.float32), device=DEV)


# ------------------------------------------------------------------------------- combining

def smin(a, b, k):
    """Union with a soft blend about k wide."""
    h = torch.clamp(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def rmax(a, b, r):
    """Intersection whose edge is a circular bevel of radius r."""
    return torch.minimum(torch.maximum(a, b), torch.full_like(a, -r)) + \
        torch.sqrt(torch.clamp(a + r, min=0) ** 2 + torch.clamp(b + r, min=0) ** 2 + 1e-14)


def rmin(a, b, r):
    return -rmax(-a, -b, r)


def cut(a, b, r):
    """a with b removed, edge bevelled with radius r."""
    return rmax(a, -b, r)


# ------------------------------------------------------------------------------- primitives

def sphere(p, c, r):
    return torch.linalg.norm(p - T(c), dim=1) - r


def ellipsoid(p, c, r):
    r = T(r)
    q = p - T(c)
    k0 = torch.linalg.norm(q / r, dim=1)
    k1 = torch.linalg.norm(q / (r * r), dim=1)
    return k0 * (k0 - 1.0) / torch.clamp(k1, min=1e-6)


def capsule(p, a, b, ra, rb=None):
    rb = ra if rb is None else rb
    a, b = T(a), T(b)
    ab = b - a
    h = torch.clamp(((p - a) @ ab) / (ab @ ab), 0, 1)
    return torch.linalg.norm(p - a - h[:, None] * ab, dim=1) - (ra + (rb - ra) * h)


def halfspace(p, c, n):
    """Negative on the side the normal points away from."""
    n = np.asarray(n, float)
    return (p - T(c)) @ T(n / np.linalg.norm(n))


def disc(p, c, axis, r, half, bevel):
    """A flat cylinder with bevelled rims."""
    axis = np.asarray(axis, float)
    ax = T(axis / np.linalg.norm(axis))
    q = p - T(c)
    h = q @ ax
    rad = torch.linalg.norm(q - h[:, None] * ax, dim=1)
    return rmax(rad - r, torch.abs(h) - half, bevel)


def ring(p, c, axis, r, w, half, bevel):
    """A flat ring of radius r and width w."""
    axis = np.asarray(axis, float)
    ax = T(axis / np.linalg.norm(axis))
    q = p - T(c)
    h = q @ ax
    rad = torch.linalg.norm(q - h[:, None] * ax, dim=1)
    return rmax(torch.abs(rad - r) - 0.5 * w, torch.abs(h) - half, bevel)


class Loft:
    """A limb drawn like a blueprint: super-elliptic cross-sections along the axis.

    keys: rows of (v, cu, cw, ru, rw, n) in the frame (origin, U, V, W): position along the axis,
    centre, half-widths and exponent (2 = ellipse, larger = squarer). Interpolated monotonically.
    """

    def __init__(self, origin, U, V, W, keys, samples=2048):
        self.o, self.U, self.V, self.W = T(origin), T(U), T(V), T(W)
        k = np.asarray(keys, float)
        self.v0, self.v1 = k[0, 0], k[-1, 0]
        v = np.linspace(self.v0, self.v1, samples)
        self.tab = T(np.stack([PchipInterpolator(k[:, 0], k[:, i])(v) for i in range(1, 6)], 1))
        self.n = samples

    def coords(self, p):
        q = p - self.o
        return q @ self.U, q @ self.V, q @ self.W

    def __call__(self, p, grow=0.0, grow_v=None):
        u, v, w = self.coords(p)
        x = torch.clamp((v - self.v0) / (self.v1 - self.v0), 0, 1) * (self.n - 1)
        i = torch.clamp(x.long(), max=self.n - 2)
        f = (x - i)[:, None]
        s = self.tab[i] * (1 - f) + self.tab[i + 1] * f
        g = grow if grow_v is None else grow + grow_v(v)
        ru, rw, n = s[:, 2] + g, s[:, 3] + g, s[:, 4]
        a = torch.clamp(torch.abs(u - s[:, 0]) / ru, min=1e-5)
        b = torch.clamp(torch.abs(w - s[:, 1]) / rw, min=1e-5)
        e = a ** n + b ** n
        m = e ** (1.0 / n)
        c = e ** (1.0 / n - 1.0)
        grad = torch.sqrt((c * a ** (n - 1) / ru) ** 2 + (c * b ** (n - 1) / rw) ** 2)
        d = (m - 1.0) / torch.clamp(grad, min=1.0)
        return torch.maximum(d, torch.maximum(self.v0 - v, v - self.v1))


# ------------------------------------------------------------------------------- meshing

def gradient(f, p, eps):
    g = torch.zeros_like(p)
    for a in range(3):
        d = torch.zeros(3, device=DEV)
        d[a] = eps
        g[:, a] = (f(p + d) - f(p - d)) / (2 * eps)
    return g


def evaluate(f, p, chunk=3_000_000):
    return torch.cat([f(p[i:i + chunk]) for i in range(0, len(p), chunk)])


_lib = None


def meshopt():
    """The vendored meshoptimizer as a shared library; README.md has the compile line."""
    global _lib
    if _lib is None:
        path = os.environ.get("MESHOPT_DLL")
        if not path:
            raise SystemExit("set MESHOPT_DLL to the compiled meshoptimizer library (see README.md)")
        _lib = ctypes.CDLL(path)
        _lib.meshopt_simplifyWithAttributes.restype = ctypes.c_size_t
        for n in ("meshopt_encodeVertexBuffer", "meshopt_encodeVertexBufferBound",
                  "meshopt_encodeIndexBuffer", "meshopt_encodeIndexBufferBound"):
            getattr(_lib, n).restype = ctypes.c_size_t
        _lib.meshopt_simplifyScale.restype = ctypes.c_float
    return _lib


def simplify(pos, nrm, tri, error, normal_dev=0.016, target=0):
    """Edge collapse to `error` metres, or `normal_dev` radians of shading error, whichever is
    reached first. Without the second limit long triangles run from a bevel into the flat panel
    beside it and carry the bevel's normal along."""
    lib = meshopt()
    pos = np.ascontiguousarray(pos, np.float32)
    nrm = np.ascontiguousarray(nrm, np.float32)
    ind = np.ascontiguousarray(tri.reshape(-1), np.uint32)
    out = np.zeros_like(ind)
    scale = float(lib.meshopt_simplifyScale(pos.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(len(pos)), ctypes.c_size_t(12)))
    k = error / scale / normal_dev
    w = (ctypes.c_float * 3)(k, k, k)
    err = ctypes.c_float(0)
    vp = ctypes.c_void_p
    n = lib.meshopt_simplifyWithAttributes(
        out.ctypes.data_as(vp), ind.ctypes.data_as(vp), ctypes.c_size_t(len(ind)),
        pos.ctypes.data_as(vp), ctypes.c_size_t(len(pos)), ctypes.c_size_t(12),
        nrm.ctypes.data_as(vp), ctypes.c_size_t(12), w, ctypes.c_size_t(3), None,
        ctypes.c_size_t(target * 3), ctypes.c_float(error), ctypes.c_uint(4),  # ErrorAbsolute
        ctypes.byref(err))
    out = out[:n].reshape(-1, 3)
    used, inv = np.unique(out, return_inverse=True)
    return used, inv.reshape(-1, 3)


def mesh(f, lo, hi, h=0.002, error=0.00025, normal_eps=0.0006, normal_dev=0.016, keep=None, tries=4):
    """Returns positions, normals, triangles of the zero set of f inside the box lo..hi."""
    from skimage.measure import marching_cubes

    lo, hi = np.asarray(lo, float) - 2 * h, np.asarray(hi, float) + 2 * h
    n = np.ceil((hi - lo) / h).astype(int) + 1
    ax = [torch.linspace(lo[i], lo[i] + h * (n[i] - 1), int(n[i]), device=DEV) for i in range(3)]
    vol = np.empty(n, np.float32)
    step = max(1, 4_000_000 // int(n[1] * n[2]))
    Y, Z = torch.meshgrid(ax[1], ax[2], indexing="ij")
    for i in range(0, n[0], step):
        xs = ax[0][i:i + step]
        p = torch.stack([xs[:, None, None].expand(-1, *Y.shape), Y.expand(len(xs), -1, -1), Z.expand(len(xs), -1, -1)], -1)
        vol[i:i + step] = f(p.reshape(-1, 3)).reshape(p.shape[:3]).cpu().numpy()
    if vol.min() >= 0 or vol.max() <= 0:
        raise ValueError("the surface does not cross the box")
    edge = min(vol[0].min(), vol[-1].min(), vol[:, 0].min(), vol[:, -1].min(), vol[:, :, 0].min(), vol[:, :, -1].min())
    if edge < 0:  # the shape sticks out of its box
        if tries == 0:
            raise ValueError("the shape has no end")
        return mesh(f, lo - 0.02, hi + 0.02, h, error, normal_eps, normal_dev, keep, tries - 1)
    v, tri, _, _ = marching_cubes(vol, 0.0, spacing=(h, h, h))
    tri = tri[:, ::-1]
    p = T(v + lo)
    for _ in range(4):
        g = gradient(f, p, 0.0003)
        d = f(p)
        s = d / torch.clamp((g * g).sum(1), min=0.05)
        p = p - torch.clamp(s, -h, h)[:, None] * g
    nrm = gradient(f, p, normal_eps)
    nrm = nrm / torch.clamp(torch.linalg.norm(nrm, dim=1, keepdim=True), min=1e-8)
    pos, nrm = p.cpu().numpy(), nrm.cpu().numpy()
    if keep is not None:  # drop triangles nobody sees
        k = evaluate(keep, p).cpu().numpy() > 0
        tri = tri[k[tri].any(1)]
    used, tri = simplify(pos, nrm, tri, error, normal_dev)
    pos, nrm = pos[used], nrm[used]
    # outward winding
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    if (fn * nrm[tri].sum(1)).sum() < 0:
        tri = tri[:, ::-1]
    return pos, nrm, tri
