"""The chameleon's skin: a signed distance field evaluated on the GPU (Warp), every scale a real bump, meshed with
marching cubes in sparse blocks.

    python sculpt.py [--voxel 0.0045]      # build (or load from cache) and print the counts

Each vertex carries uv = (what kind of skin it is, where along the body it sits). skin.py turns those two numbers into
a colour through a small texture, which is how the animal changes colour without touching the mesh. The vertex colour
only holds the shading of the grooves and the difference between one scale and the next.
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp
from scipy import sparse
from scipy.spatial import cKDTree

import anatomy as A

wp.config.log_level = wp.LOG_WARNING
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"

# kinds of skin: the block of the palette a vertex reads
FLANK, STRIPE, BELLY, LIMB, CASQUE, CHEEK, SPOT, LIP, TURRET, SPINE, CLAW, SOLE, RIDGE, THROAT = range(14)
KINDS = 16


@wp.struct
class Cone:
    a: wp.vec3
    b: wp.vec3
    r1: float
    r2: float
    k: float


@wp.struct
class Ell:
    c: wp.vec3
    r: wp.vec3
    k: float


@wp.struct
class Shape:
    x0: float
    x1: float
    trunk: wp.array(dtype=wp.vec4)      # centre y, half height, half width, keel
    hx0: float
    hx1: float
    head: wp.array(dtype=wp.vec4)       # centre y, half height, half width, mouth y
    limbs: wp.array(dtype=Cone)
    toes: wp.array(dtype=Cone)
    ells: wp.array(dtype=Ell)
    ridge: wp.array(dtype=wp.vec4)      # bead centres and radii
    roof: wp.array(dtype=wp.vec4)       # height and half width of the casque's roof
    spines: wp.array(dtype=Cone)
    claws: wp.array(dtype=Cone)
    eye: wp.vec3
    socket: float


@wp.func
def sstep(a: float, b: float, x: float) -> float:
    t = wp.clamp((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@wp.func
def smin(a: float, b: float, k: float) -> float:
    h = wp.clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return wp.lerp(b, a, h) - k * h * (1.0 - h)


@wp.func
def smax(a: float, b: float, k: float) -> float:
    return -smin(-a, -b, k)


@wp.func
def cone(p: wp.vec3, c: Cone) -> float:
    ab = c.b - c.a
    t = wp.clamp(wp.dot(p - c.a, ab) / wp.dot(ab, ab), 0.0, 1.0)
    return wp.length(p - c.a - ab * t) - wp.lerp(c.r1, c.r2, t)


@wp.func
def ellipsoid(p: wp.vec3, r: wp.vec3) -> float:
    k0 = wp.length(wp.vec3(p[0] / r[0], p[1] / r[1], p[2] / r[2]))
    k1 = wp.length(wp.vec3(p[0] / (r[0] * r[0]), p[1] / (r[1] * r[1]), p[2] / (r[2] * r[2])))
    return k0 * (k0 - 1.0) / wp.max(k1, 1.0e-6)


@wp.func
def table(t: wp.array(dtype=wp.vec4), x: float, x0: float, x1: float) -> wp.vec4:
    n = t.shape[0]
    f = wp.clamp((x - x0) / (x1 - x0), 0.0, 1.0) * float(n - 1)
    i = wp.min(int(f), n - 2)
    return wp.lerp(t[i], t[i + 1], f - float(i))


@wp.func
def trunk_d(p: wp.vec3, s: Shape) -> float:
    q = table(s.trunk, p[0], s.x0, s.x1)
    u = (p[1] - q[0]) / q[1]
    up = wp.max(u, 0.0)
    hw = q[2] * (1.0 - q[3] * up * up)
    hw = wp.max(hw, q[2] * 0.25)
    w = p[2] / hw
    k0 = wp.max(wp.sqrt(u * u + w * w), 1.0e-5)
    k1 = wp.sqrt((u / q[1]) * (u / q[1]) + (w / hw) * (w / hw)) / k0
    d = (k0 - 1.0) / wp.max(k1, 1.0e-4)
    over = wp.max(s.x0 - p[0], p[0] - s.x1)
    if over > 0.0:
        d = wp.sqrt(over * over + wp.max(d, 0.0) * wp.max(d, 0.0))
    return d


@wp.func
def head_d(p: wp.vec3, s: Shape) -> float:
    q = table(s.head, p[0], s.hx0, s.hx1)
    u = wp.abs(p[1] - q[0]) / q[1]
    # flat topped, and slanting in toward the throat
    low = wp.clamp((q[0] - p[1]) / q[1], 0.0, 1.3)
    hw = q[2] * (1.0 - 0.30 * low * low)
    w = wp.abs(p[2]) / hw
    e = 2.5
    k0 = wp.max(wp.pow(wp.pow(u, e) + wp.pow(w, e), 1.0 / e), 1.0e-5)
    gu = wp.pow(u / k0, e - 1.0) / q[1]
    gw = wp.pow(w / k0, e - 1.0) / hw
    d = (k0 - 1.0) / wp.max(wp.sqrt(gu * gu + gw * gw), 1.0e-4)
    over = wp.max(s.hx0 - p[0], p[0] - s.hx1)
    if over > 0.0:
        d = wp.sqrt(over * over + wp.max(d, 0.0) * wp.max(d, 0.0))
    return d


@wp.func
def roof_d(p: wp.vec3, s: Shape) -> float:
    # the bony helmet: two ridges with a shallow trough between them, sides falling to the cheeks
    q = table(s.roof, p[0], s.hx0, s.hx1)
    az = wp.abs(p[2])
    u = wp.min(az / wp.max(q[1], 0.02), 1.0)
    lid = p[1] - (q[0] - 0.034 * (1.0 - u * u) * sstep(0.05, 0.15, q[1]))
    side = (az - q[1] - 0.42 * (q[0] - p[1])) * 0.92
    back = 1.185 - p[0] + 0.55 * wp.max(1.42 - p[1], 0.0)
    floor = (q[0] - 0.17) - p[1]
    return smax(smax(lid, side, 0.030), wp.max(floor, wp.max(back, p[0] - 2.45 + 0.8 * wp.max(0.99 - p[1], 0.0))), 0.040)


@wp.struct
class Parts:
    d: float
    spine: float
    claw: float
    trunk: float
    head: float
    limb: float
    toe: float
    ridge: float
    eye: float


@wp.func
def base(p: wp.vec3, s: Shape) -> Parts:
    m = wp.vec3(p[0], p[1], wp.abs(p[2]))
    o = Parts()
    o.trunk = trunk_d(p, s)
    o.head = head_d(p, s)
    for i in range(s.ells.shape[0]):
        e = s.ells[i]
        di = ellipsoid(m - e.c, e.r)
        if e.c[0] > 1.1:
            o.head = smin(o.head, di, e.k)
        else:
            o.trunk = smin(o.trunk, di, e.k)
    o.limb = 1.0e9
    for i in range(s.limbs.shape[0]):
        o.limb = smin(o.limb, cone(m, s.limbs[i]), s.limbs[i].k)
    o.toe = 1.0e9
    for i in range(s.toes.shape[0]):
        o.toe = smin(o.toe, cone(m, s.toes[i]), s.toes[i].k)
    o.head = smin(o.head, roof_d(p, s), 0.055 + 0.05 * sstep(1.45, 1.2, p[0]))
    o.ridge = 1.0e9
    if p[0] > 1.0:
        for i in range(s.ridge.shape[0]):
            b = s.ridge[i]
            o.ridge = smin(o.ridge, wp.length(m - wp.vec3(b[0], b[1], b[2])) - b[3], 0.010)
    o.spine = 1.0e9
    if wp.abs(p[2]) < 0.12:
        for i in range(s.spines.shape[0]):
            o.spine = wp.min(o.spine, cone(p, s.spines[i]))
    o.claw = 1.0e9
    if o.toe < 0.2:
        for i in range(s.claws.shape[0]):
            o.claw = wp.min(o.claw, cone(m, s.claws[i]))
    d = smin(o.trunk, o.head, 0.085)
    # the skin swells up round the eye, which sits in a deep round socket
    d = smin(d, ellipsoid(m - wp.vec3(s.eye[0] - 0.006, s.eye[1] - 0.006, 0.185), wp.vec3(0.232, 0.222, 0.150)), 0.060)
    d = smin(d, o.limb, 0.105)
    d = smin(d, o.toe, 0.035)
    o.eye = wp.length(m - s.eye) - s.socket
    d = smax(d, -o.eye, 0.014)
    d = smin(d, o.ridge, 0.020)
    d = smin(d, o.spine, 0.016)
    d = smin(d, o.claw, 0.006)
    o.d = d
    return o


@wp.struct
class Seeds:
    grid: wp.uint64
    c: wp.array(dtype=wp.vec4)          # centre, size
    amp: wp.array(dtype=float)          # how high it stands
    reach: float


@wp.struct
class Scale:
    h: float
    edge: float        # 0 in the groove, 1 well inside
    i: int


@wp.func
def scale_at(p: wp.vec3, z: Seeds) -> Scale:
    """The scale this point belongs to: each seed owns what is nearest to it, measured in its own size."""
    o = Scale()
    f1 = float(1.0e9)
    f2 = float(1.0e9)
    i1 = int(-1)
    i2 = int(-1)
    q = wp.hash_grid_query(z.grid, p, z.reach)
    j = int(0)
    while wp.hash_grid_query_next(q, j):
        c = z.c[j]
        d = wp.length(p - wp.vec3(c[0], c[1], c[2])) / c[3]
        if d < f1:
            f2 = f1
            i2 = i1
            f1 = d
            i1 = j
        elif d < f2:
            f2 = d
            i2 = j
    o.i = i1
    if i1 < 0:
        return o
    if i2 < 0:
        f2 = f1 + 1.0
    e = wp.clamp((f2 - f1) / 0.62, 0.0, 1.0)
    o.edge = e
    # a bead: steep at the rim and round all the way over
    r = wp.sqrt(wp.max(1.0 - (1.0 - e) * (1.0 - e), 0.0))
    top = wp.max(1.0 - 0.75 * f1 * f1, 0.0)
    o.h = (0.55 * r + 0.45 * r * top) * z.amp[i1]
    return o


@wp.func
def mouth_v(p: wp.vec3, s: Shape) -> float:
    return p[1] - table(s.head, p[0], s.hx0, s.hx1)[3]


@wp.func
def relief(p: wp.vec3, b: Parts, s: Shape, z: Seeds) -> Scale:
    o = scale_at(p, z)
    bare = wp.min(wp.min(b.spine, b.claw), b.ridge)
    o.h *= sstep(0.002, 0.020, bare)
    if p[0] > 1.30 and wp.abs(p[2]) > 0.0:
        v = mouth_v(p, s)
        o.h -= 0.017 * wp.exp(-(v * v) / (0.0062 * 0.0062)) * sstep(1.32, 1.46, p[0])
        o.edge *= 1.0 - 0.9 * wp.exp(-(v * v) / (0.0085 * 0.0085)) * sstep(1.32, 1.42, p[0])
    if b.eye < 0.03:
        o.h *= sstep(-0.004, 0.020, b.eye)
        o.edge *= 0.15 + 0.85 * sstep(-0.004, 0.018, b.eye)
    return o


@wp.func
def ribs(p: wp.vec3) -> float:
    # ribs faint under the flank, and a loose fold or two at the neck
    f = wp.sin((p[0] + 0.22 * p[1]) * 26.0)
    m = sstep(-0.85, -0.5, p[0]) * sstep(0.85, 0.5, p[0]) * sstep(0.22, 0.45, p[1]) * sstep(1.15, 0.85, p[1])
    neck = wp.sin((p[0] - 0.45 * p[1]) * 34.0) * sstep(0.90, 1.0, p[0]) * sstep(1.30, 1.16, p[0]) * sstep(1.05, 0.8, p[1])
    return 0.0048 * f * m + 0.0065 * neck


@wp.kernel
def smooth_k(lo: wp.vec3i, origin: wp.vec3, h: float, s: Shape, field: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    field[i, j, k] = base(origin + wp.vec3(float(lo[0] + i), float(lo[1] + j), float(lo[2] + k)) * h, s).d


@wp.kernel
def field_k(lo: wp.vec3i, origin: wp.vec3, h: float, s: Shape, z: Seeds, field: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    p = origin + wp.vec3(float(lo[0] + i), float(lo[1] + j), float(lo[2] + k)) * h
    b = base(p, s)
    d = b.d
    if d < 0.035 and d > -0.035:
        d = d - ribs(p)
        d = d - relief(p, b, s, z).h
    field[i, j, k] = d


@wp.kernel
def probe_k(p: wp.array(dtype=wp.vec3), s: Shape, out: wp.array(dtype=float)):
    out[wp.tid()] = base(p[wp.tid()], s).d


@wp.kernel
def parts_k(v: wp.array(dtype=wp.vec3), s: Shape, part: wp.array(dtype=wp.vec4), more: wp.array(dtype=wp.vec4)):
    n = wp.tid()
    b = base(v[n], s)
    part[n] = wp.vec4(b.trunk, b.head, b.limb, b.toe)
    more[n] = wp.vec4(b.ridge, wp.min(b.spine, 9.0), wp.min(b.claw, 9.0), b.eye)


@wp.kernel
def owner_k(v: wp.array(dtype=wp.vec3), s: Shape, z: Seeds, i: wp.array(dtype=int), edge: wp.array(dtype=float)):
    n = wp.tid()
    o = relief(v[n], base(v[n], s), s, z)
    i[n] = o.i
    edge[n] = o.edge


def _vec(a):
    return wp.vec3(*[float(x) for x in a])


def beads():
    """Beads along the brow ridge and the crest of the casque, big and small alternating."""
    rng = np.random.default_rng(4)
    out = []
    for path, r, gap in ((A.RIDGE - (0, 0.006, 0), 0.0205, 0.034), (A.PARIETAL - (0, 0.030, 0), 0.016, 0.031)):
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        arc = np.concatenate([[0], np.cumsum(seg)])
        for i, a in enumerate(np.arange(0.0, arc[-1], gap)):
            c = np.array([np.interp(a, arc, path[:, j]) for j in range(3)])
            rr = r * (0.70 + 0.62 * rng.random() ** 1.5)
            out.append((*(c + rng.normal(0, 0.0050, 3)), rr))
    return np.array(out)


def shape() -> Shape:
    s = Shape()
    n = 512
    x = np.linspace(A.TRUNK[0, 0], A.TRUNK[-1, 0], n)
    from scipy.interpolate import PchipInterpolator as P
    f = [P(A.TRUNK[:, 0], A.TRUNK[:, j])(x) for j in range(1, 5)]
    s.x0, s.x1 = float(x[0]), float(x[-1])
    s.trunk = wp.array(np.stack([(f[0] + f[1]) / 2, (f[0] - f[1]) / 2, f[2], f[3]], 1).astype(np.float32), dtype=wp.vec4)
    x = np.linspace(A.HEAD[0, 0], A.HEAD[-1, 0], n)
    f = [P(A.HEAD[:, 0], A.HEAD[:, j])(x) for j in range(1, 4)]
    mouth = P(A.MOUTH[:, 0], A.MOUTH[:, 1])(np.clip(x, A.MOUTH[0, 0], A.MOUTH[-1, 0]))
    s.hx0, s.hx1 = float(x[0]), float(x[-1])
    s.head = wp.array(np.stack([(f[0] + f[1]) / 2, (f[0] - f[1]) / 2, f[2], mouth], 1).astype(np.float32), dtype=wp.vec4)

    roof = [np.interp(x, A.RIDGE[::-1, 0], A.RIDGE[::-1, j]) for j in (1, 2)]
    s.roof = wp.array(np.stack([*roof, 0 * x, 0 * x], 1).astype(np.float32), dtype=wp.vec4)
    limbs, toes, ells, spines, claws = [], [], [], [], []

    def add(to, a, b, r1, r2, k):
        c = Cone()
        c.a, c.b, c.r1, c.r2, c.k = _vec(a), _vec(b), float(r1), float(r2), float(k)
        to.append(c)

    def ell(c, r, k):
        e = Ell()
        e.c, e.r, e.k = _vec(c), _vec(r), float(k)
        ells.append(e)

    for name, L in A.LEGS.items():
        a, m, e = (np.array(L[k]) for k in ("root", "mid", "end"))
        r0, r1, r2 = L["r"]
        add(limbs, a, m, r0, r1, 0.05)
        add(limbs, a + (m - a) * 0.30 + (0, -0.02, 0), a + (m - a) * 0.62 + (0, -0.03, 0), r0 * 0.96, r1 * 0.95, 0.06)
        add(limbs, m, e, r1 * 0.96, r2, 0.05)
        back = np.sign(m[0] - e[0]) * 0.030
        add(limbs, m + (e - m) * 0.14 + (back, 0, 0.012), m + (e - m) * 0.52 + (back * 0.6, 0, 0.01), r1 * 0.93, r2 * 1.02, 0.06)
        # palm, then the two bundles of toes
        c = e - (0, A.GRIP_DROP, 0)
        top = A.BRANCH_R + 0.048
        add(toes, e, c + (L["heel"], top + 0.012, 0), r2 * 0.98, 0.062, 0.05)
        add(toes, c + (L["heel"] - 0.045, top - 0.006, 0), c + (L["heel"] + 0.045, top - 0.006, 0), 0.058, 0.058, 0.04)
        for bundle, pts, rad in A.toe_arcs(name):
            for i in range(len(pts) - 1):
                add(toes, pts[i], pts[i + 1], rad[i], rad[i + 1], 0.026 if i < 2 else 0.013)
    ell((0.86, 0.62, 0.17), (0.26, 0.28, 0.17), 0.10)             # shoulder
    ell((-1.02, 0.56, 0.13), (0.30, 0.25, 0.17), 0.10)            # hip
    ell((1.46, 0.86, 0.22), (0.19, 0.22, 0.135), 0.08)            # jaw muscle behind the eye
    ell((1.36, 0.50, 0.0), (0.34, 0.135, 0.170), 0.12)            # throat
    ell((2.385, 0.915, 0.0), (0.128, 0.084, 0.104), 0.045)        # snout
    for a, b, r in A.spines():
        add(spines, a, b, r, 0.0045, 0.0)
    for pts, rad in A.claws():
        for i in range(2):
            add(claws, pts[i], pts[i + 1], rad[i], rad[i + 1], 0.0)
    s.spines = wp.array(spines, dtype=Cone)
    s.claws = wp.array(claws, dtype=Cone)
    s.limbs = wp.array(limbs, dtype=Cone)
    s.toes = wp.array(toes, dtype=Cone)
    s.ells = wp.array(ells, dtype=Ell)
    s.ridge = wp.array(beads().astype(np.float32), dtype=wp.vec4)
    s.eye, s.socket = _vec(A.EYE), float(A.SOCKET_R)
    return s


def blocks_mesh(kernel, inputs, probe, lo, hi, h, n=96):
    """Marching cubes over the blocks the surface can pass through, welded into one mesh."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    count = np.ceil((hi - lo) / (h * n)).astype(int)
    grid = np.stack(np.meshgrid(*[np.arange(c) for c in count], indexing="ij"), -1).reshape(-1, 3)
    # a few probes per block: the smooth field is close enough to a distance to cull with
    off = np.stack(np.meshgrid(*[(np.arange(3) + 0.5) / 3] * 3, indexing="ij"), -1).reshape(-1, 3)
    pts = lo + (grid[:, None] + off[None]) * n * h
    d = probe(pts.reshape(-1, 3)).reshape(len(grid), -1)
    reach = n * h / 3 * 0.5 * np.sqrt(3) * 1.6 + 0.03
    grid = grid[(np.abs(d) < reach).any(1)]
    dims = (n + 1,) * 3
    field = wp.empty(dims, dtype=float)
    V, F, base_index = [], [], 0
    for g in grid:
        i0 = g * n
        wp.launch(kernel, dim=dims, inputs=[wp.vec3i(*[int(x) for x in i0]), _vec(lo), float(h), *inputs, field])
        a = lo + i0 * h
        mc = wp.MarchingCubes(*dims, domain_bounds_lower_corner=tuple(map(float, a)),
                              domain_bounds_upper_corner=tuple(map(float, a + n * h)))
        mc.surface(field, 0.0)
        v = mc.verts.numpy().astype(np.float64)
        if len(v) == 0:
            continue
        f = mc.indices.numpy().reshape(-1, 3).astype(np.int64)
        V.append(v)
        F.append(f + base_index)
        base_index += len(v)
    v, f = np.concatenate(V), np.concatenate(F)
    # weld: vertices on block faces appear once per block
    t = (v - lo) / (n * h)
    edge = np.nonzero((np.abs(t - np.round(t)) < 1e-3 / n).any(1))[0]
    remap = np.arange(len(v))
    for a, b in cKDTree(v[edge]).query_pairs(h * 0.01, output_type="ndarray"):
        a, b = edge[a], edge[b]
        remap[max(a, b)] = min(remap[a], remap[b], remap[max(a, b)])
    remap = remap[remap]
    f = remap[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    return compact(v, f)


def compact(v, f):
    used = np.zeros(len(v), bool)
    used[f] = True
    remap = np.cumsum(used) - 1
    return v[used], remap[f]


def graph(f, n):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    g = sparse.coo_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    g.data[:] = 1.0
    return g


def biggest(v, f):
    _, lab = sparse.csgraph.connected_components(graph(f, len(v)), directed=False)
    keep = lab == np.bincount(lab).argmax()
    return compact(v, f[keep[f[:, 0]]])


def taubin(v, f, iters=2, lam=0.5, mu=-0.53):
    g = graph(f, len(v))
    deg = np.maximum(np.asarray(g.sum(1)).ravel(), 1.0)[:, None]
    for _ in range(iters):
        for w in (lam, mu):
            v = v + w * (g @ v / deg - v)
    return v


def normals(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    out = np.stack([sum(np.bincount(f[:, k], weights=fn[:, j], minlength=len(v)) for k in range(3)) for j in range(3)], 1)
    return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def parts_at(p, s):
    a, b = wp.empty(len(p), dtype=wp.vec4), wp.empty(len(p), dtype=wp.vec4)
    wp.launch(parts_k, dim=len(p), inputs=[wp.array(p.astype(np.float32), dtype=wp.vec3), s, a, b])
    a, b = a.numpy(), b.numpy()
    return dict(trunk=a[:, 0], head=a[:, 1], limb=a[:, 2], toe=a[:, 3], ridge=b[:, 0], spine=b[:, 1], claw=b[:, 2], eye=b[:, 3])


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mouth_y(x):
    from scipy.interpolate import PchipInterpolator as P
    return P(A.MOUTH[:, 0], A.MOUTH[:, 1])(np.clip(x, A.MOUTH[0, 0], A.MOUTH[-1, 0]))


def zones(p, q):
    """Where on the animal these points are, as 0/1 masks."""
    x, y, az = p[:, 0], p[:, 1], np.abs(p[:, 2])
    toe = q["toe"] < 0.016
    limb = ~toe & (q["limb"] < np.minimum(q["trunk"], q["head"]) + 0.01)
    head = ~toe & ~limb & (x + 0.10 * (y - 0.9) > 1.27)
    er = np.hypot(x - A.EYE[0], y - A.EYE[1])
    crown = head & (y > np.interp(x, A.RIDGE[::-1, 0], A.RIDGE[::-1, 1]) - 0.055)
    cheek = head & ~crown & (x < 1.62) & (y > 0.70) & (y < 1.30) & (er > 0.21)
    return dict(toe=toe, limb=limb, head=head, crown=crown, cheek=cheek, er=er)


def scale_size(p, q):
    """The spacing of the scales here."""
    z = zones(p, q)
    x = p[:, 0]
    r = 0.0262 - 0.0105 * step(-1.2, -4.2, x)
    c, h, _ = A.profile(x)
    r *= 1 - 0.22 * step(-0.55, -0.95, (p[:, 1] - c) / h)
    r = np.where(z["limb"], 0.0248 - 0.005 * step(0.20, -0.15, p[:, 1]), r)
    r = np.where(z["toe"], 0.0178, r)
    neck = step(1.05, 1.25, x) * step(1.50, 1.25, x)
    r = np.where(z["head"], 0.0225, r)
    r = np.where(z["cheek"], 0.0235 + 0.024 * step(0.40, 0.10, np.hypot((x - 1.44) * 1.1, (p[:, 1] - 0.98))), r)
    r = np.where(z["crown"], 0.040, r)
    r = np.where(~z["head"], r * (1 - 0.22 * neck), r)
    return np.where(z["head"] & (z["er"] < 0.215), 0.0165, r)


def sample_seeds(s, probe):
    """One seed per scale, scattered over the smooth surface so that none crowd: lips first, then the big ones."""
    v, f = blocks_mesh(smooth_k, [s], probe, (-5.0, -0.74, -1.10), (2.66, 1.66, 1.10), 0.0125)
    v, f = biggest(v, f)
    rng = np.random.default_rng(21)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    centre = (a + b + c) / 3
    want = area / scale_size(centre, parts_at(centre, s)) ** 2
    t = rng.choice(len(f), 400_000, p=want / want.sum())
    u, w = rng.random((2, len(t)))
    flip = u + w > 1
    u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
    p = a[t] + (b[t] - a[t]) * u[:, None] + (c[t] - a[t]) * w[:, None]
    q = parts_at(p, s)
    r = scale_size(p, q)
    big = rng.random(len(p)) < 0.016
    r = r * np.where(big, 1.50, 0.90 + 0.14 * rng.random(len(p)))
    rank = rng.random(len(p)) + 1.0 * big
    lips = []
    tree = cKDTree(p)
    for side in (1, -1):
        for row, off, shift in ((1, 0.0200, 0.0), (-1, -0.0200, 0.5)):
            for x in np.arange(1.40, 2.42, 0.040) + shift * 0.040:
                hits = [j for j in tree.query_ball_point((x, mouth_y(x) + off, side * 0.2), 0.26) if p[j, 2] * side > 0.01]
                if hits:
                    e = p[hits] - (x, mouth_y(x) + off, 0)
                    lips.append(hits[int(np.argmin(e[:, 0] ** 2 + e[:, 1] ** 2))])
    lips = np.unique(lips)
    rank[lips] = 5 + rng.random(len(lips))
    r[lips] = 0.0390
    is_lip = np.zeros(len(p), bool)
    is_lip[lips] = True
    alive = np.ones(len(p), bool)
    keep = np.zeros(len(p), bool)
    # crowding pairs, found a slice of the animal at a time: all at once is billions of bytes
    order = np.argsort(p[:, 0])
    tree, found = cKDTree(p), []
    for k in range(0, len(p), 4000):
        i = order[k:k + 4000]
        near = tree.query_ball_point(p[i], 0.5 * (r[i] + r.max()))
        j = np.concatenate([np.asarray(n, np.int64) for n in near])
        i = np.repeat(i, [len(n) for n in near])
        m = i < j
        i, j = i[m], j[m]
        m = ((p[i] - p[j]) ** 2).sum(1) < (0.5 * (r[i] + r[j])) ** 2
        found.append(np.stack([i[m], j[m]], 1).astype(np.int32))
    pairs = np.concatenate(found)
    while alive.any():
        pairs = pairs[alive[pairs[:, 0]] & alive[pairs[:, 1]]]
        i, j = pairs.T
        lose = np.where(rank[i] < rank[j], i, j)
        win = alive.copy()
        win[lose] = False
        keep |= win
        alive &= ~win
        near = np.concatenate([i[win[j]], j[win[i]]])
        alive[near] = False
    return p[keep], r[keep], is_lip[keep], rng.random(int(keep.sum()))


def pattern(p, r, lip, rnd, s):
    """(kind, w) of every scale: the bands, the pale line along the flank, the red about the eye."""
    q = parts_at(p, s)
    z = zones(p, q)
    x, y, az = p[:, 0], p[:, 1], np.abs(p[:, 2])
    n1, n2 = noise(p, 0.42, 3), noise(p, 0.115, 4)
    own = np.random.default_rng(12).normal(0, 1, len(p))
    c, h, _ = A.profile(x)
    u = (y - c) / h
    # dark bars, leaning, breaking up into freckles toward the belly and ringing the tail
    along = x + 0.16 * n1 * step(-1.6, -0.9, x) + 0.16 * np.abs(y - 0.95) * step(-1.6, -0.9, x)
    period = np.interp(x, (-4.9, -1.5, 0.4, 1.3), (0.19, 0.30, 0.335, 0.30))
    xs = np.linspace(-5.2, 2.8, 1600)
    phase = np.interp(along, xs, np.cumsum(1 / np.interp(xs, (-4.9, -1.5, 0.4, 1.3), (0.19, 0.30, 0.335, 0.30))) * (xs[1] - xs[0]))
    bar = 0.5 + 0.5 * np.cos(2 * np.pi * phase)
    reach = np.where(x < -1.3, 1.0, step(-0.95, 0.10, u + 0.22 * n1))
    w = step(0.44, 0.84, bar + 0.24 * n2 + 0.095 * own) * reach
    speck = (rnd > 0.80) & (w > 0.4)
    ground = np.clip(0.27 - 0.15 * step(0.1, 0.9, u) + 0.15 * step(-0.1, -0.9, u) + 0.13 * n1 + 0.07 * n2 + 0.055 * own, 0.02, 0.60)
    w = np.clip(ground + (0.97 - ground) * w, 0, 1)
    w = np.where(speck, 0.10 + 0.25 * rnd ** 2, w)
    kind = np.full(len(p), FLANK)
    belly = (u < -0.80 + 0.10 * n2 + 0.05 * own) & (x > -1.7)
    kind[belly], w[belly] = BELLY, rnd[belly]
    line = 1.085 - 0.175 * (x - 0.22) ** 2 - 0.015 * x
    thick = (1 + 0.16 * own) * 0.043 * step(-1.0, -0.45, x) * step(1.22, 1.02, x) * np.clip(1.0 + 0.50 * n2 + 0.25 * n1, 0.2, 1.7)
    m = np.abs(y - line) < thick
    m &= ~((rnd < 0.10) | ((np.abs(y - line) > 0.62 * thick) & (rnd < 0.42)))
    kind[m], w[m] = STRIPE, np.clip(0.9 * rnd + 0.2 * n2, 0, 1)[m]
    m = z["limb"] | z["toe"]
    kind[m], w[m] = LIMB, np.clip(0.42 + 0.30 * n1 + 0.26 * n2 + 0.16 * own, 0, 1)[m]
    m = z["toe"]
    w[m] *= 0.7
    m = z["head"]
    kind[m], w[m] = CHEEK, np.clip(0.34 + 0.26 * n1 + 0.20 * n2 + 0.45 * (rnd - 0.5) + 0.35 * z["cheek"], 0, 1)[m]
    # the head's colours thin out over the neck, scale by scale
    m = z["head"] & (x + 0.10 * (y - 0.9) + 0.045 * own + 0.07 * n2 < 1.375) & (y < 1.34)
    kind[m], w[m] = FLANK, np.clip(0.16 + 0.10 * n1 + 0.06 * own, 0, 0.5)[m]
    m = ~z["head"] & ~z["limb"] & ~z["toe"] & (x + 0.06 * own + 0.10 * n2 > 1.17) & (y > 0.62) & (kind != STRIPE) & (w < 0.6)
    kind[m], w[m] = CHEEK, np.clip(0.42 + 0.3 * n2 + 0.10 * own, 0, 1)[m]
    ang = np.arctan2(y - A.EYE[1], x - A.EYE[0])
    ray = 0.5 + 0.5 * np.sin(ang * 7 + 1.0)
    red = 0.85 * ray * step(0.46, 0.24, z["er"]) + 0.40 * n2 + 0.16 * n1 + 0.10 * own
    m = z["head"] & (red > 0.60) & (y > 0.66)
    kind[m], w[m] = SPOT, rnd[m]
    m = z["crown"]
    kind[m], w[m] = CASQUE, np.clip(0.45 + 0.30 * n1 + 0.5 * (rnd - 0.5), 0, 1)[m]
    m = z["head"] & (y < np.interp(x, A.HEAD[:, 0], A.HEAD[:, 2]) + 0.13 + 0.05 * n2 + 0.02 * own)
    kind[m], w[m] = THROAT, np.clip(0.45 + 0.35 * n2 + 0.4 * (rnd - 0.5), 0, 1)[m]
    # the pale lip runs on past the corner of the mouth
    v = y - mouth_y(x)
    m = z["head"] & (az > 0.05) & (x < 1.98) & (x > 1.24) & (v > -0.006) & (v < 0.062 + 0.02 * step(1.6, 1.3, x))
    kind[m], w[m] = LIP, 0.55 + 0.45 * rnd[m]
    kind[lip] = LIP
    w[lip] = np.where(v[lip] > 0, 0.30 + 0.5 * step(2.2, 1.7, x[lip]), 0.05 + 0.30 * step(2.0, 1.5, x[lip])) + 0.15 * rnd[lip]
    m = q["claw"] < 0.004
    kind[m], w[m] = CLAW, 0.5
    where = np.where(z["limb"] | z["toe"], np.where(x > 0, 0.80, -1.02) - 0.55 * (az - 0.3), x)
    # each scale turns in its own time, so a change of colour spreads as a scatter of scales and not as a smear
    return kind, w, where + 0.50 * (np.random.default_rng(31).random(len(p)) - 0.5)


_LAT = {}


def noise(p, scale, seed):
    """Smooth noise, about -1..1, with blobs of the given size."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    if seed not in _LAT:
        a = gaussian_filter(np.random.default_rng(seed).normal(size=(64, 64, 64)), 1.5, mode="wrap")
        _LAT[seed] = a / a.std() * 0.5
    return map_coordinates(_LAT[seed], (np.asarray(p, float) / scale * 3.0 % 64).T, order=1, mode="wrap")


def uv_of(kind, w, x):
    return np.stack([(kind + 0.06 + 0.88 * np.clip(w, 0, 1)) / KINDS, np.clip((x + 4.90) / 7.42, 0.002, 0.998)], 1).astype(np.float32)


def split_kinds(v, f, n, uv, col):
    """Give a triangle that spans two kinds of skin corners of one kind: otherwise its colour runs through every
    palette block in between, a thin rainbow along each boundary."""
    k = np.floor(uv[:, 0] * KINDS).astype(int)
    f = np.asarray(f, np.int64).copy()
    mixed = np.nonzero((k[f] != k[f[:, :1]]).any(1))[0]
    fm = f[mixed]
    lead = np.where(k[fm[:, 1]] == k[fm[:, 2]], fm[:, 1], fm[:, 0])
    own, extra_uv, new = [np.arange(len(v))], [], len(v)
    for c in range(3):
        odd = k[fm[:, c]] != k[lead]
        idx = new + np.arange(odd.sum())
        own.append(fm[odd, c])
        extra_uv.append(uv[lead[odd]])
        f[mixed[odd], c] = idx
        new += len(idx)
    own = np.concatenate(own)
    uv = np.concatenate([uv, *extra_uv])
    return v[own], f, n[own], uv, col[own], own


def build_body(voxel):
    s = shape()

    def probe(p):
        out = wp.empty(len(p), dtype=float)
        wp.launch(probe_k, dim=len(p), inputs=[wp.array(p.astype(np.float32), dtype=wp.vec3), s, out])
        return out.numpy()

    c, r, lip, rnd = sample_seeds(s, probe)
    kind, w, where = pattern(c, r, lip, rnd, s)
    amp = r * (0.215 + 0.085 * np.random.default_rng(2).random(len(r)))
    amp[kind == CASQUE] *= 0.62
    amp[kind == BELLY] *= 0.75
    grid = wp.HashGrid(128, 128, 128)
    z = Seeds()
    pts = wp.array(c.astype(np.float32), dtype=wp.vec3)
    z.reach = float(r.max() * 1.15)
    grid.build(pts, z.reach)
    z.grid, z.c = grid.id, wp.array(np.column_stack([c, r]).astype(np.float32), dtype=wp.vec4)
    z.amp = wp.array(amp.astype(np.float32), dtype=float)

    v, f = blocks_mesh(field_k, [s, z], probe, (-5.0, -0.74, -1.10), (2.66, 1.66, 1.10), voxel)
    v, f = biggest(v, f)
    v = taubin(v, f, 1)
    n = normals(v, f)
    if np.mean((n * (v - v.mean(0))).sum(1)) < 0:
        f, n = f[:, ::-1], -n
    own, edge = wp.empty(len(v), dtype=int), wp.empty(len(v), dtype=float)
    wp.launch(owner_k, dim=len(v), inputs=[wp.array(v.astype(np.float32), dtype=wp.vec3), s, z, own, edge])
    own, edge = np.maximum(own.numpy(), 0), edge.numpy()
    q = parts_at(v, s)
    tip = step(0.45, 1.0, edge)
    uv = uv_of(kind[own], np.clip(w[own] - np.where(kind[own] == FLANK, 0.34 * tip * w[own] ** 2, 0.10 * tip - 0.05), 0, 1), where[own])
    shade = (0.40 + 0.60 * step(0.0, 0.50, edge)) * (0.76 + 0.40 * rnd[own]) * (1 + 0.13 * noise(v, 0.030, 7))
    # ridge beads, spines and claws are coloured as themselves
    n2 = noise(v, 0.1, 4)
    for key, k, reach, value in (("ridge", RIDGE, 0.007, 0.5 + 0.5 * n2), ("spine", SPINE, 0.006, 0.5), ("claw", CLAW, 0.003, 0.5)):
        m = q[key] < reach
        val = np.broadcast_to(value, len(v))[m]
        if key == "spine":
            cc, hh, _ = A.profile(v[m, 0])
            val = np.where(v[m, 1] > cc, (v[m, 1] - cc - hh) / 0.075, 0.9)
        if key == "claw":
            val = np.clip(1 + q["claw"][m] / 0.018, 0, 1) * 0.8
        uv[m] = uv_of(k, val, v[m, 0])
        shade[m] = 0.45 + 0.55 * step(-0.006, 0.006, reach - q[key][m])
    col = np.repeat(shade[:, None], 3, 1).astype(np.float32)
    # what the skin weights are judged at: a scale follows its centre, so it rides the body stiffly and the grooves give
    solid = np.minimum(np.minimum(q["ridge"], q["spine"]), q["claw"]) < 0.006
    pivot = v + (c[own] - v) * (0.85 * step(0.0, 0.45, edge) * ~solid)[:, None]
    pq = parts_at(pivot, s)
    part = np.stack([pq[k] for k in ("trunk", "head", "limb", "toe")], 1)
    print(f"{len(c):,} scales")
    v, f, n, uv, col, own = split_kinds(v, f, n, uv, col)
    part, pivot = part[own], pivot[own].astype(np.float32)
    return dict(pivot=pivot, v=v.astype(np.float32), f=f.astype(np.int32), n=n, uv=uv, c=col, part=part.astype(np.float32))


# --------------------------------------------------------------------------- #
# The eye turret, gaze along +z, centred on the eyeball
# --------------------------------------------------------------------------- #
@wp.func
def turret_base(p: wp.vec3) -> float:
    d = wp.length(p) - 0.178
    d = smin(d, ellipsoid(p - wp.vec3(0.0, 0.0, 0.070), wp.vec3(0.126, 0.122, 0.150)), 0.050)
    # thick lids round a small opening
    r = wp.length(wp.vec2(p[0], p[1] * 1.12))
    lip = wp.sqrt((r - 0.050) * (r - 0.050) + (p[2] - 0.205) * (p[2] - 0.205)) - 0.0165
    d = smin(d, lip, 0.022)
    d = smax(d, -(wp.length(wp.vec3(p[0], p[1] * 1.12, (p[2] - 0.215) * 0.55)) - 0.041), 0.008)
    return d


@wp.kernel
def turret_k(lo: wp.vec3i, origin: wp.vec3, h: float, z: Seeds, field: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    p = origin + wp.vec3(float(lo[0] + i), float(lo[1] + j), float(lo[2] + k)) * h
    d = turret_base(p)
    if d < 0.02 and d > -0.02:
        r = wp.length(wp.vec2(p[0], p[1]))
        # skin folds in rings round the opening
        d -= 0.0016 * wp.sin(wp.length(p - wp.vec3(0.0, 0.0, 0.20)) * 190.0) * sstep(0.05, 0.08, r)
        d -= scale_at(p, z).h * sstep(0.030, 0.046, r)
    field[i, j, k] = d


@wp.kernel
def turret_smooth_k(lo: wp.vec3i, origin: wp.vec3, h: float, field: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    field[i, j, k] = turret_base(origin + wp.vec3(float(lo[0] + i), float(lo[1] + j), float(lo[2] + k)) * h)


@wp.kernel
def turret_probe_k(p: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    out[wp.tid()] = turret_base(p[wp.tid()])


@wp.kernel
def turret_owner_k(v: wp.array(dtype=wp.vec3), z: Seeds, i: wp.array(dtype=int), edge: wp.array(dtype=float)):
    o = scale_at(v[wp.tid()], z)
    i[wp.tid()] = o.i
    edge[wp.tid()] = o.edge


def build_turret(voxel=0.0022):
    def probe(p):
        out = wp.empty(len(p), dtype=float)
        wp.launch(turret_probe_k, dim=len(p), inputs=[wp.array(p.astype(np.float32), dtype=wp.vec3), out])
        return out.numpy()

    lo, hi = (-0.21, -0.21, -0.21), (0.21, 0.21, 0.26)
    v, f = blocks_mesh(turret_smooth_k, [], probe, lo, hi, 0.004, n=64)
    rng = np.random.default_rng(5)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    t = rng.choice(len(f), 90_000, p=area / area.sum())
    u, w = rng.random((2, len(t)))
    flip = u + w > 1
    u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
    p = a[t] + (b[t] - a[t]) * u[:, None] + (c[t] - a[t]) * w[:, None]
    rad = np.hypot(p[:, 0], p[:, 1])
    size = (0.0105 + 0.0060 * step(0.04, 0.14, rad)) * (0.92 + 0.16 * rng.random(len(p)))
    keep = []
    cell = {}
    for i in range(len(p)):                                   # plain dart throwing: there are few of them
        k = tuple((p[i] // 0.018).astype(int))
        near = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) for j in cell.get((k[0] + dx, k[1] + dy, k[2] + dz), ())]
        if all(((p[i] - p[j]) ** 2).sum() > (0.5 * (size[i] + size[j])) ** 2 for j in near):
            keep.append(i)
            cell.setdefault(k, []).append(i)
    p, size, rnd = p[keep], size[keep], rng.random(len(keep))
    grid, z = wp.HashGrid(64, 64, 64), Seeds()
    z.reach = float(size.max() * 1.3)
    grid.build(wp.array(p.astype(np.float32), dtype=wp.vec3), z.reach)
    z.grid, z.c = grid.id, wp.array(np.column_stack([p, size]).astype(np.float32), dtype=wp.vec4)
    z.amp = wp.array((size * (0.20 + 0.08 * rnd)).astype(np.float32), dtype=float)
    v, f = blocks_mesh(turret_k, [z], probe, lo, hi, voxel, n=64)
    v, f = biggest(v, f)
    v = taubin(v, f, 1)
    n = normals(v, f)
    if np.mean((n * v).sum(1)) < 0:
        f, n = f[:, ::-1], -n
    own, edge = wp.empty(len(v), dtype=int), wp.empty(len(v), dtype=float)
    wp.launch(turret_owner_k, dim=len(v), inputs=[wp.array(v.astype(np.float32), dtype=wp.vec3), z, own, edge])
    own, edge = np.maximum(own.numpy(), 0), edge.numpy()
    # spokes of two colours running out from the pupil
    ph = np.arctan2(p[:, 1], p[:, 0])
    w = np.clip(0.50 + 0.34 * np.sin(ph * 9 + 1.0 + 3.0 * noise(p, 0.16, 3)) + 0.40 * noise(p, 0.05, 4) + 0.45 * (rnd - 0.5), 0, 1)
    w = np.where(np.hypot(p[:, 0], p[:, 1]) < 0.062, 0.1 + 0.2 * rnd, w)
    uv = uv_of(TURRET, w[own], np.full(len(v), A.EYE[0]))
    shade = (0.30 + 0.70 * step(0.0, 0.6, edge)) * (0.82 + 0.32 * rnd[own])
    r = np.hypot(v[:, 0], v[:, 1])
    shade *= 1 - 0.80 * step(0.044, 0.030, r) * (v[:, 2] > 0.1)
    return dict(v=v.astype(np.float32), f=f.astype(np.int32), n=n, uv=uv, c=np.repeat(shade[:, None], 3, 1).astype(np.float32))


def load(voxel=0.0045):
    key = hashlib.sha1((HERE / "sculpt.py").read_bytes() + (HERE / "anatomy.py").read_bytes() + str(voxel).encode()).hexdigest()[:12]
    path = CACHE / f"skin_{key}.npz"
    if path.exists():
        z = np.load(path)
        return {p: {k.split("/")[1]: z[k] for k in z.files if k.startswith(p + "/")} for p in ("body", "turret")}
    CACHE.mkdir(exist_ok=True)
    for old in sorted(CACHE.glob("skin_*.npz"), key=lambda q: q.stat().st_mtime)[:-1]:
        old.unlink()                                          # keep the last one: the rough and the fine build alternate
    t = time.time()
    out = dict(body=build_body(voxel), turret=build_turret())
    np.savez(path, **{f"{p}/{k}": a for p, d in out.items() for k, a in d.items()})
    print(f"sculpted in {time.time() - t:.1f} s")
    return out


if __name__ == "__main__":
    vox = float(sys.argv[sys.argv.index("--voxel") + 1]) if "--voxel" in sys.argv else 0.0045
    for name, d in load(vox).items():
        print(f"{name}: {len(d['v']):,} vertices, {len(d['f']):,} triangles, box {d['v'].min(0).round(2)} {d['v'].max(0).round(2)}")
