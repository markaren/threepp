"""Solid parts from distance fields, and the textures that go on them.

A part is a function of points, f(p) -> distance (negative inside), built from the primitives here.
``build`` turns it into a mesh in four steps:

  1. marching cubes on a grid, and the vertices pulled onto the surface f = 0;
  2. ``tp.simplify_geometry``, so that triangles stand where the surface bends;
  3. exact normals from the field's gradient, which keep the shading smooth on few triangles;
  4. an unwrap into flat charts, and textures baked at every texel's own place on the surface, where
     the field also tells edges (worn paint) from corners (dirt).

Lengths are in metres. Results are cached by the source of this package.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import threepp as tp

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE.parent / "out" / "propeller_film" / "cache"

# --------------------------------------------------------------------------- #
# Fields. Points are (N, 3) float32.
# --------------------------------------------------------------------------- #


def vec(*v):
    return np.asarray(v, np.float32)


def length(v):
    return np.sqrt(np.einsum("...i,...i->...", v, v))


def box(p, c, half, r=0.0):
    q = np.abs(p - vec(*c)) - (vec(*half) - r)
    return length(np.maximum(q, 0.0)) + np.minimum(q.max(-1), 0.0) - r


def cyl(p, c, axis, radius, half, r=0.0):
    """A cylinder along axis 0, 1 or 2, `half` long to either side, its rims rounded by r."""
    q = p - vec(*c)
    o = [i for i in range(3) if i != axis]
    d = np.sqrt(q[:, o[0]] ** 2 + q[:, o[1]] ** 2) - (radius - r)
    e = np.abs(q[:, axis]) - (half - r)
    return np.minimum(np.maximum(d, e), 0.0) + np.sqrt(np.maximum(d, 0.0) ** 2 + np.maximum(e, 0.0) ** 2) - r


def cone(p, a, b, ra, rb, r=0.0):
    """A cone's frustum from a (radius ra) to b (radius rb), its rims rounded by r."""
    a, b = vec(*a), vec(*b)
    ab = b - a
    h = float(np.sqrt(ab @ ab))
    n = ab / h
    q = p - a
    t = q @ n
    rad = length(q - t[:, None] * n)
    slope = (rb - ra) / h
    d = (rad - (ra + slope * t)) / np.sqrt(1.0 + slope * slope) + r
    e = np.abs(t - h * 0.5) - (h * 0.5 - r)
    return np.minimum(np.maximum(d, e), 0.0) + np.sqrt(np.maximum(d, 0.0) ** 2 + np.maximum(e, 0.0) ** 2) - r


def capsule(p, a, b, ra, rb=None):
    a, b = vec(*a), vec(*b)
    rb = ra if rb is None else rb
    ab = b - a
    t = np.clip(((p - a) @ ab) / float(ab @ ab), 0.0, 1.0)
    return length(p - a - t[:, None] * ab) - (ra + (rb - ra) * t)


def union(*d):
    out = d[0]
    for x in d[1:]:
        out = np.minimum(out, x)
    return out


def smooth(k, *d):
    """The union with a fillet about k wide: what makes a casting look cast."""
    out = d[0]
    for x in d[1:]:
        h = np.maximum(k - np.abs(out - x), 0.0) / k
        out = np.minimum(out, x) - h * h * k * 0.25
    return out


def both(a, b, k):
    """Where a and b overlap, the edge eased over k."""
    return -smooth(k, -a, -b)


def cut(a, b, k=0.0):
    """a without b, the edge eased over k."""
    if k <= 0:
        return np.maximum(a, -b)
    h = np.maximum(k - np.abs(a + b), 0.0) / k
    return np.maximum(a, -b) + h * h * k * 0.25


# --------------------------------------------------------------------------- #
# Noise in space, the same wherever it is asked for
# --------------------------------------------------------------------------- #


def _lattice(seed):
    return np.random.default_rng(seed).random((64, 64, 64), np.float32)


_LATTICES = {}


def noise(p, freq, seed=0):
    """Smooth noise in 0..1 with `freq` cells a metre."""
    if seed not in _LATTICES:
        _LATTICES[seed] = _lattice(seed)
    g = _LATTICES[seed]
    q = p * freq + 17.31
    i = np.floor(q).astype(np.int32)
    f = (q - i).astype(np.float32)
    f = f * f * (3.0 - 2.0 * f)
    i &= 63
    j = (i + 1) & 63
    x0, y0, z0, x1, y1, z1 = i[:, 0], i[:, 1], i[:, 2], j[:, 0], j[:, 1], j[:, 2]
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    a = g[x0, y0, z0] * (1 - fx) + g[x1, y0, z0] * fx
    b = g[x0, y1, z0] * (1 - fx) + g[x1, y1, z0] * fx
    c = g[x0, y0, z1] * (1 - fx) + g[x1, y0, z1] * fx
    d = g[x0, y1, z1] * (1 - fx) + g[x1, y1, z1] * fx
    return (a * (1 - fy) + b * fy) * (1 - fz) + (c * (1 - fy) + d * fy) * fz


def fbm(p, freq, octaves=4, seed=0):
    out, amp, total = 0.0, 1.0, 0.0
    for o in range(octaves):
        out = out + amp * noise(p, freq * 2.03 ** o, seed + o)
        total += amp
        amp *= 0.5
    return out / total


def ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# --------------------------------------------------------------------------- #
# Meshing
# --------------------------------------------------------------------------- #


def _evaluate(f, p, chunk=400_000):
    return np.concatenate([f(p[i:i + chunk]).astype(np.float32) for i in range(0, len(p), chunk)])


def gradient(f, p, h=4e-4):
    """Unit normals of the field at p."""
    k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], np.float32)
    g = sum(k[i] * _evaluate(f, p + h * k[i])[:, None] for i in range(4))
    return g / np.maximum(length(g), 1e-12)[:, None]


def mesh(f, lo, hi, cell):
    """(positions, triangles) of f = 0 inside the box lo..hi."""
    lo, hi = vec(*lo) - 2 * cell, vec(*hi) + 2 * cell
    n = np.ceil((hi - lo) / cell).astype(int) + 1
    xs, ys, zs = (lo[i] + cell * np.arange(n[i], dtype=np.float32) for i in range(3))
    # A coarse pass first: only near the surface is the field asked for at every node.
    field = np.empty((n[2], n[1], n[0]), np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    for k0 in range(0, n[2], 8):
        zz = zs[k0:k0 + 8]
        p = np.empty((len(zz),) + xx.shape + (3,), np.float32)
        p[..., 0], p[..., 1], p[..., 2] = xx, yy, zz[:, None, None]
        field[k0:k0 + 8] = _evaluate(f, p.reshape(-1, 3)).reshape(p.shape[:-1])
    grid = tp.ScalarField.from_numpy(-field, tp.Vector3(*map(float, lo)), float(cell))
    iso = tp.iso_mesh_to_geometry(tp.marching_cubes(grid, 0.0))
    p = iso.get_attribute("position").astype(np.float32)
    idx = iso.get_index()
    tri = (np.arange(len(p)) if idx is None else idx).reshape(-1, 3)
    # Weld, then pull every vertex onto the surface.
    key = np.round((p - lo) / (cell * 1e-3)).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    p, tri = p[first], inverse.reshape(-1)[tri]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 2] != tri[:, 0])]
    for _ in range(3):
        d = _evaluate(f, p)
        p = p - np.clip(d, -cell, cell)[:, None] * gradient(f, p)
    # Outward winding.
    a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
    face = np.cross(b - a, c - a)
    if np.einsum("ij,ij->i", face, gradient(f, (a + b + c) / 3)).sum() < 0:
        tri = tri[:, ::-1]
    return p, tri


def geometry(p, tri, n=None, uv=None):
    g = tp.BufferGeometry()
    g.set_attribute("position", np.ascontiguousarray(p, np.float32))
    if n is not None:
        g.set_attribute("normal", np.ascontiguousarray(n, np.float32))
    if uv is not None:
        g.set_attribute("uv", np.ascontiguousarray(uv, np.float32))
    g.set_index(np.ascontiguousarray(tri, np.uint32).reshape(-1))
    if n is None:
        g.compute_vertex_normals()
    return g


def simplify(p, tri, off, ratio=0.01):
    """The mesh in as few triangles as stay within about `off` metres of it."""
    extent = float((p.max(0) - p.min(0)).max())
    g = tp.simplify_geometry(geometry(p, tri), ratio, off / extent)
    q, t = g.get_attribute("position"), g.get_index().reshape(-1, 3)
    used, t = np.unique(t, return_inverse=True)
    return q[used], t.reshape(-1, 3)


# --------------------------------------------------------------------------- #
# Unwrapping: every connected patch that faces the same way is one flat chart
# --------------------------------------------------------------------------- #

_PLANES = {0: (2, 1), 1: (0, 2), 2: (0, 1)}  # the axes that u and v run along, by the axis a chart faces


def unwrap(p, tri, n, size, margin=4):
    """Vertices split along the charts' borders: (positions, normals, triangles, uv, triangle's axis, sign)."""
    face = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    face /= np.maximum(length(face), 1e-20)[:, None]
    # The mean of the corners' normals wavers less than thin triangles' own.
    mean = n[tri].sum(1)
    mean /= np.maximum(length(mean), 1e-9)[:, None]
    m = 0.5 * face + 0.5 * mean
    axis = np.abs(m).argmax(1)
    side = m[np.arange(len(m)), axis] < 0
    label = axis * 2 + side

    # Neighbours over an edge with the same label belong together.
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(tri)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    e, o = edges[order], owner[order]
    same = np.all(e[1:] == e[:-1], axis=1)

    def patches(label):
        a, b = o[:-1][same], o[1:][same]
        keep = label[a] == label[b]
        a, b = a[keep], b[keep]
        return connected_components(coo_matrix((np.ones(len(a)), (a, b)), (len(tri),) * 2), directed=False)[1]

    # Slivers join whichever neighbour they share most edges with.
    for _ in range(6):
        chart = patches(label)
        count = np.bincount(chart)
        small = count[chart] < 6
        if not small.any():
            break
        a, b = o[:-1][same], o[1:][same]
        new = label.copy()
        for x, y in ((a, b), (b, a)):
            hit = small[x] & (count[chart[y]] > count[chart[x]]) & (np.abs(m[x, label[y] // 2]) > 0.25)
            new[x[hit]] = label[y[hit]]
        if (new == label).all():
            break
        label = new
    chart = patches(label)
    axis = label // 2

    # One vertex per chart it lies in.
    corner = tri.reshape(-1).astype(np.int64)
    key = corner * (chart.max() + 1) + np.repeat(chart, 3)
    uniq, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    q, qn = p[corner[first]], n[corner[first]]
    t = inverse.reshape(-1, 3)
    vchart = np.repeat(chart, 3)[first]
    vaxis = np.repeat(axis, 3)[first]
    flat = np.empty((len(q), 2), np.float32)
    for a, (u, v) in _PLANES.items():
        s = vaxis == a
        flat[s, 0], flat[s, 1] = q[s, u], q[s, v]

    nc = chart.max() + 1
    lo = np.full((nc, 2), 1e9)
    hi = np.full((nc, 2), -1e9)
    np.minimum.at(lo, vchart, flat)
    np.maximum.at(hi, vchart, flat)
    extent = hi - lo

    # Shelves, tallest first, at the largest scale that fits.
    def pack(scale):
        w = np.ceil(extent * scale).astype(int) + 2 * margin
        turn = w[:, 1] > w[:, 0]
        w[turn] = w[turn][:, ::-1]
        if w[:, 0].max() > size:
            return None
        at = np.empty((nc, 2), int)
        x = y = shelf = 0
        for c in np.lexsort((-w[:, 0], -w[:, 1])):
            if x + w[c, 0] > size:
                x, y, shelf = 0, y + shelf, 0
            shelf = max(shelf, w[c, 1])
            if y + shelf > size:
                return None
            at[c] = x, y
            x += w[c, 0]
        return at, turn

    a, b = 1.0, 40000.0
    for _ in range(28):
        mid = np.sqrt(a * b)
        if pack(mid) is None:
            b = mid
        else:
            a = mid
    at, turn = pack(a)
    px = (flat - lo[vchart]) * a
    tv = turn[vchart]
    px[tv] = px[tv][:, ::-1]
    px = px + margin + at[vchart]
    # The directions u and v run in, for each vertex.
    frame = np.zeros((len(q), 6), np.float32)
    for ax, (u, v) in _PLANES.items():
        for k, turned in ((vaxis == ax) & ~tv, False), ((vaxis == ax) & tv, True):
            frame[k, v if turned else u] = 1
            frame[k, 3 + (u if turned else v)] = 1
    return q, qn, t, (px / size).astype(np.float32), a, frame


def rasterise(uv, tri, size, values):
    """`values` of the vertices spread over the texels: (H, W, C) and the mask of the texels covered."""
    out = np.zeros((size * size, values.shape[1]), np.float32)
    hit = np.zeros(size * size, bool)
    xy = uv * size - 0.5
    a, b, c = xy[tri[:, 0]], xy[tri[:, 1]], xy[tri[:, 2]]
    lo = np.floor(np.minimum(np.minimum(a, b), c)).astype(int) - 1
    hi = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int) + 1
    lo, hi = np.clip(lo, 0, size - 1), np.clip(hi, 0, size - 1)
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    ok = np.abs(det) > 1e-9
    wh = hi - lo + 1
    area = wh[:, 0] * wh[:, 1]
    # Batches of triangles with like many texels.
    order = np.flatnonzero(ok)
    order = order[np.argsort(-area[order], kind="stable")]
    i = 0
    while i < len(order):
        n = max(1, min(len(order) - i, int(2_000_000 // max(area[order[i]], 1))))
        s = order[i:i + n]
        i += n
        cnt = area[s]
        t = np.repeat(np.arange(len(s)), cnt)
        k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        T = s[t]
        x = lo[T, 0] + k % wh[T, 0]
        y = lo[T, 1] + k // wh[T, 0]
        dx, dy = x - a[T, 0], y - a[T, 1]
        w1 = (dx * (c[T, 1] - a[T, 1]) - dy * (c[T, 0] - a[T, 0])) / det[T]
        w2 = (dy * (b[T, 0] - a[T, 0]) - dx * (b[T, 1] - a[T, 1])) / det[T]
        inside = (w1 >= -1e-4) & (w2 >= -1e-4) & (w1 + w2 <= 1 + 1e-4)
        T, w1, w2 = T[inside], w1[inside, None], w2[inside, None]
        at = y[inside] * size + x[inside]
        v = tri[T]
        out[at] = values[v[:, 0]] * (1 - w1 - w2) + values[v[:, 1]] * w1 + values[v[:, 2]] * w2
        hit[at] = True
    return out, hit


def bleed(img, hit, size, steps=6):
    """Colours carried over the charts' borders, for the mip levels."""
    img, hit = img.reshape(size, size, -1).copy(), hit.reshape(size, size).copy()
    for _ in range(steps):
        total = np.zeros_like(img)
        count = np.zeros((size, size), np.float32)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            h = np.roll(hit, (dy, dx), (0, 1))
            total += np.roll(img, (dy, dx), (0, 1)) * h[..., None]
            count += h
        new = ~hit & (count > 0)
        img[new] = total[new] / count[new][:, None]
        hit |= new
    if (~hit).any():
        img[~hit] = img[hit].mean(0)
    return img


# --------------------------------------------------------------------------- #
# From a field to a finished mesh
# --------------------------------------------------------------------------- #

def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def linear(hexcode):
    c = np.array([(hexcode >> s) & 255 for s in (16, 8, 0)], np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


class Surface:
    """What a paint function is told of each texel."""

    def __init__(self, f, p, n):
        self.p, self.n = p, n
        # Sharp edges stand out: a step inwards comes out of the metal sooner. Corners the other way round.
        self.edge = np.clip(1.35 * (1.0 + _evaluate(f, p - n * 0.026) / 0.026), 0, 1)
        self.fine = np.clip(1.35 * (1.0 + _evaluate(f, p - n * 0.012) / 0.012), 0, 1)
        self.cavity = np.clip(1.0 - _evaluate(f, p + n * 0.020) / 0.020, 0, 1)
        self.wide = np.clip(1.0 - _evaluate(f, p + n * 0.070) / 0.070, 0, 1)


def source_stamp():
    h = hashlib.sha1()
    h.update((HERE / "solid.py").read_bytes())
    return h


def bake(name, f, lo, hi, paint, cell=0.004, off=0.0005, size=2048, stamp=""):
    """A dict of arrays: position, normal, uv, index, albedo, orm, normal_map. `paint(surface)` returns
    (linear albedo, roughness, metalness, height in metres)."""
    h = source_stamp()
    h.update(f"{name}{lo}{hi}{cell}{off}{size}{stamp}".encode())
    path = CACHE / f"{name}_{h.hexdigest()[:12]}.npz"
    if path.exists():
        return dict(np.load(path))
    t0 = time.time()
    p, tri = mesh(f, lo, hi, cell)
    before = len(tri)
    q, t = simplify(p, tri, off)
    n = gradient(f, q)
    q, n, t, uv, scale, frame = unwrap(q, t, n, size)
    texel, hit = rasterise(uv, t, size, np.concatenate([q, n], 1))
    at = np.flatnonzero(hit)
    P, N = texel[at, :3], texel[at, 3:]
    N = N / np.maximum(length(N), 1e-9)[:, None]
    # The field's own normal at each texel, seen from the few triangles' interpolated one.
    d = _evaluate(f, P)
    P = P - np.clip(d, -4 * off, 4 * off)[:, None] * N
    true = gradient(f, P)
    true = np.where((np.einsum("ij,ij->i", true, N) > 0.5)[:, None], true, N)
    albedo, rough, metal, height = paint(Surface(f, P, true))
    layers = np.zeros((size * size, 8), np.float32)
    chart = rasterise(uv, t, size, frame)[0][at]
    T, B = chart[:, :3], chart[:, 3:]
    T = T - np.einsum("ij,ij->i", T, N)[:, None] * N
    B = B - np.einsum("ij,ij->i", B, N)[:, None] * N
    T /= np.maximum(length(T), 1e-6)[:, None]
    B /= np.maximum(length(B), 1e-6)[:, None]
    # T and B need not be square on a slanting chart: solve true = x T + y B + z N.
    tb = np.einsum("ij,ij->i", T, B)
    a, b = np.einsum("ij,ij->i", true, T), np.einsum("ij,ij->i", true, B)
    det = np.maximum(1 - tb * tb, 0.05)
    z = np.maximum(np.einsum("ij,ij->i", true, N), 0.2)
    layers[at, 6], layers[at, 7] = (a - tb * b) / det / z, (b - tb * a) / det / z
    layers[at, :3] = albedo
    layers[at, 3], layers[at, 4], layers[at, 5] = rough, metal, height
    layers = bleed(layers, hit, size)
    # The bumps' slope along u and v is the normal map: a chart keeps the surface's own scale.
    H = layers[..., 5] * scale
    gx = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) * 0.5
    gy = (np.roll(H, -1, 0) - np.roll(H, 1, 0)) * 0.5
    inner = hit.reshape(size, size)
    for s, a in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
        inner = inner & np.roll(hit.reshape(size, size), s, a)
    gx, gy = np.where(inner, gx, 0), np.where(inner, gy, 0)
    nm = np.stack([layers[..., 6] - gx, layers[..., 7] - gy, np.ones_like(gx)], -1)
    nm /= length(nm)[..., None]
    u8 = lambda x: np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)
    orm = np.stack([np.ones_like(H), np.clip(layers[..., 3], 0.03, 1), np.clip(layers[..., 4], 0, 1)], -1)
    out = dict(position=q.astype(np.float32), normal=n.astype(np.float32), uv=uv, index=t.astype(np.uint32),
               albedo=u8(srgb(layers[..., :3])), orm=u8(orm), normal_map=u8(nm * 0.5 + 0.5))
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.npz")
    np.savez(tmp, **out)
    os.replace(tmp, path)
    print(f"{name}: {before} -> {len(t)} triangles, {scale / 1000:.2f} texels/mm, {time.time() - t0:.1f} s", flush=True)
    return out


def texture(img, colour):
    t = tp.data_texture(np.ascontiguousarray(img), srgb=colour)
    t.wrap_s = t.wrap_t = tp.TextureWrapping.Repeat
    t.generate_mipmaps = True
    t.min_filter = tp.Filter.LinearMipmapLinear
    t.anisotropy = 8
    return t


def to_mesh(part, **material):
    m = tp.MeshPhysicalMaterial(color=0xffffff, roughness=1.0, metalness=1.0, **material)
    m.map = texture(part["albedo"], True)
    m.roughness_map = m.metalness_map = texture(part["orm"], False)
    m.normal_map = texture(part["normal_map"], False)
    out = tp.Mesh(geometry(part["position"], part["index"], part["normal"], part["uv"]), m)
    out.cast_shadow = out.receive_shadow = True
    return out
