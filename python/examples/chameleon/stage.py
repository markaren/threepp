"""Where it lives: a bark-covered branch, a few big leaves, out-of-focus forest behind, and the light."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import numpy as np
import threepp as tp
import warp as wp
from scipy.ndimage import gaussian_filter

import anatomy as A
import sculpt
from sculpt import sstep

HERE = Path(__file__).resolve().parent
REACH = 7.5                         # the branch runs this far each way


def sky():
    """The light from all round: an HDR sky from a threepp_data checkout (THREEPP_DATA_DIR, or one beside this
    repository), or else the painted forest itself, so that the example runs without it."""
    repo = HERE.parents[2]
    for root in (os.environ.get("THREEPP_DATA_DIR"), repo.parent / "threepp_data", repo.parent / "threepp-data"):
        path = Path(root) / "textures" / "env" / "noon_grass_2k.hdr" if root else None
        if path and path.is_file():
            return tp.RGBELoader().load(str(path)), 0.36
    lit = forest(1024, 512)
    up = np.clip(np.linspace(1.6, -0.6, len(lit)), 0, 1)[:, None, None]
    lit = lit * 3.0 + up * np.array([0.50, 0.62, 0.66]) + 0.05
    return tp.float_texture(np.ascontiguousarray(np.dstack([lit, np.ones(lit.shape[:2])])[::-1].astype(np.float32))), 0.28   # its first row is straight down


def branch(x):
    """A point on the axis of the branch and its direction there."""
    y = 0.055 * np.sin(0.55 * x + 0.6) + 0.045 * x
    z = 0.10 * np.sin(0.37 * x - 0.4)
    d = np.array([1.0, 0.055 * 0.55 * np.cos(0.55 * x + 0.6) + 0.045, 0.10 * 0.37 * np.cos(0.37 * x - 0.4)])
    return np.array([x, y, z]), d / np.linalg.norm(d)


# --------------------------------------------------------------------------- #
# Bark
# --------------------------------------------------------------------------- #
@wp.func
def axis_of(x: float) -> wp.vec3:
    return wp.vec3(x, 0.055 * wp.sin(0.55 * x + 0.6) + 0.045 * x, 0.10 * wp.sin(0.37 * x - 0.4))


@wp.func
def nz(p: wp.vec3, seed: int) -> float:
    return wp.noise(wp.rand_init(seed), p)


@wp.func
def bark(p: wp.vec3) -> wp.vec3:
    """(distance, how deep in a crack 0..1, height of the plate)."""
    c = axis_of(p[0])
    d = wp.length(wp.vec2(p[1] - c[1], p[2] - c[2]))
    q = wp.vec3(p[0], p[1] - c[1], p[2] - c[2])
    a = wp.atan2(q[2], q[1])
    # long fibres, wandering, with cracks where two of them part
    warp = 0.5 * nz(q * wp.vec3(1.4, 5.0, 5.0)[0], 3)
    u = wp.vec3(p[0] * 1.5, wp.sin(a) * 3.4 + warp, wp.cos(a) * 3.4)
    n1 = nz(u * 1.0, 11)
    n2 = nz(wp.vec3(u[0] * 1.7, u[1] * 2.6, u[2] * 2.6), 12)
    n3 = nz(wp.vec3(p[0] * 22.0, u[1] * 5.0, u[2] * 5.0), 13)
    crack = wp.exp(-wp.abs(n2 + 0.35 * n1) * 11.0) * sstep(-0.5, 0.2, n1)
    ring = wp.exp(-wp.abs(wp.sin(p[0] * 2.3 + 0.8 * n1)) * 26.0) * 0.6
    plate = 0.5 + 0.5 * n2
    relief = 0.0085 * plate + 0.0030 * n3 - 0.016 * crack - 0.006 * ring
    knot = wp.length(wp.vec3(p[0] - 2.55, (p[1] - c[1] - 0.10) * 1.0, p[2] - c[2] - 0.04))
    r = 0.119 + 0.006 * nz(wp.vec3(p[0] * 0.8, 0.0, 0.0), 14) + relief
    return wp.vec3(wp.min(d - r, knot - 0.070 - relief * 0.6), crack, plate)


@wp.kernel
def bark_k(lo: wp.vec3i, origin: wp.vec3, h: float, field: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    field[i, j, k] = bark(origin + wp.vec3(float(lo[0] + i), float(lo[1] + j), float(lo[2] + k)) * h)[0]


@wp.kernel
def bark_probe_k(p: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    out[wp.tid()] = bark(p[wp.tid()])


def build_branch(voxel=0.0075):
    source = (HERE / "stage.py").read_text(encoding="utf-8")
    source = source[source.index("def branch(x)"):source.index("# Leaves")]         # what the branch is made from
    key = hashlib.sha1(source.encode() + str(voxel).encode()).hexdigest()[:12]
    path = sculpt.CACHE / f"branch_{key}.npz"
    if path.exists():
        return dict(np.load(path))

    def at(p):
        out = wp.empty(len(p), dtype=wp.vec3)
        wp.launch(bark_probe_k, dim=len(p), inputs=[wp.array(p.astype(np.float32), dtype=wp.vec3), out])
        return out.numpy()

    v, f = sculpt.blocks_mesh(bark_k, [], lambda p: at(p)[:, 0], (-REACH, -0.62, -0.36), (REACH, 0.66, 0.36), voxel, n=48)
    v, f = sculpt.biggest(v, f)
    n = sculpt.normals(v, f)
    if np.mean(n[:, 1] * (v[:, 1] - 0.055 * np.sin(0.55 * v[:, 0] + 0.6) - 0.045 * v[:, 0])) < 0:
        f, n = f[:, ::-1], -n
    q = at(v)
    n1, n2, n3 = (sculpt.noise(v, s, k) for s, k in ((0.9, 21), (0.16, 22), (0.05, 23)))
    wood = np.array([0.105, 0.066, 0.042]) * (1 + 0.55 * n2 + 0.35 * n3)[:, None] + np.array([0.075, 0.066, 0.055]) * np.clip(q[:, 2] - 0.35, 0, 1)[:, None]
    col = np.clip(wood, 0.008, 1) * (1 - 0.80 * np.clip(q[:, 1] * 1.3, 0, 1))[:, None]
    lichen = sculpt.step(0.42, 0.62, n1 * 0.55 + n2 * 0.55 + 0.25 * n[:, 1]) * (1 - np.clip(q[:, 1] * 1.6, 0, 1))
    col = col * (1 - 0.8 * lichen[:, None]) + lichen[:, None] * 0.8 * np.array([0.23, 0.27, 0.185]) * (1 + 0.4 * n3)[:, None]
    moss = sculpt.step(0.35, 0.75, n[:, 1] * 0.55 + 0.75 * sculpt.noise(v, 0.7, 24) + 0.3 * n3)
    col = col * (1 - 0.75 * moss[:, None]) + 0.75 * moss[:, None] * np.array([0.075, 0.115, 0.020]) * (1 + 0.6 * n3)[:, None]
    out = dict(v=v.astype(np.float32), f=f.astype(np.int32), n=n, c=np.clip(col, 0.003, 1).astype(np.float32))
    for old in sculpt.CACHE.glob("branch_*.npz"):
        old.unlink()
    sculpt.CACHE.mkdir(exist_ok=True)
    np.savez(path, **out)
    return out


# --------------------------------------------------------------------------- #
# Leaves
# --------------------------------------------------------------------------- #
def leaf(base, along, up, length, width, curl=0.5, seed=0):
    """A broad glossy leaf: midrib in a fold, veins pressed in, the edge waving."""
    rng = np.random.default_rng(seed)
    nu, nv = 72, 41
    u = np.linspace(0, 1, nu)
    v = np.linspace(-1, 1, nv)
    U, V = np.meshgrid(u, v, indexing="ij")
    half = width * np.sin(np.pi * np.clip(U, 0, 1) ** 0.72) ** 0.85 * (1 - 0.25 * U)
    half = np.maximum(half, 0.004)
    phase = rng.uniform(0, 6.28, 3)
    vein = (U * 11 - np.abs(V) * 2.6)
    groove = np.exp(-((vein - np.round(vein)) / 0.085) ** 2) * (1 - np.abs(V) ** 4)
    rib = np.exp(-(V * half / 0.010) ** 2)
    x = U * length
    y = V * half
    z = 0.30 * np.abs(y) - 0.010 * groove * (half / width) + 0.010 * rib + 0.10 * width * np.sin(U * 13 + phase[0] + 1.5 * np.sign(V)) * V ** 2
    # droop along its length
    ang = -curl * u ** 1.4
    cx = np.concatenate([[0], np.cumsum(np.cos(ang[:-1]) * np.diff(u) * length)])
    cz = np.concatenate([[0], np.cumsum(np.sin(ang[:-1]) * np.diff(u) * length)])
    X = cx[:, None] - np.sin(ang)[:, None] * z
    Z = cz[:, None] + np.cos(ang)[:, None] * z
    a = np.asarray(along, float) / np.linalg.norm(along)
    n = np.asarray(up, float) - a * np.dot(up, a)
    n /= np.linalg.norm(n)
    s = np.cross(n, a)
    P = np.asarray(base, float) + X[..., None] * a + y[..., None] * s + Z[..., None] * n
    i = np.arange((nu - 1) * nv).reshape(nu - 1, nv)[:, :-1].ravel()
    f = np.concatenate([np.stack([i, i + nv, i + 1], 1), np.stack([i + 1, i + nv, i + nv + 1], 1)])
    p = P.reshape(-1, 3)
    nrm = sculpt.normals(p, f)
    if (nrm @ n).mean() < 0:
        f, nrm = f[:, ::-1], -nrm
    g = np.array([0.050, 0.145, 0.026]) * (0.8 + 0.5 * rng.random())
    c = g * (1 + 0.5 * groove.ravel()[:, None]) + np.array([0.10, 0.16, 0.045]) * (rib.ravel()[:, None] * 0.8 + 0.22 * groove.ravel()[:, None])
    c = c * (1 + 0.25 * sculpt.noise(p, 0.3, 31) + 0.12 * sculpt.noise(p, 0.06, 32))[:, None]
    edge = np.clip((np.abs(V).ravel() - 0.94) / 0.06, 0, 1)[:, None]
    c = c * (1 - 0.5 * edge) + np.array([0.12, 0.09, 0.02]) * 0.5 * edge
    return p, f, nrm, np.clip(c, 0.002, 1)


def tube(pts, r0, r1, col, seg=14):
    pts = np.asarray(pts, float)
    t = np.linspace(0, 1, 40)
    k = np.linspace(0, 1, len(pts))
    from scipy.interpolate import CubicSpline
    c = CubicSpline(k, pts)(t)
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    s = np.cross(d, (0, 0.2, 1))
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    b = np.cross(d, s)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    r = (r0 + (r1 - r0) * t)[:, None, None] * (1 + 0.10 * np.sin(t * 60)[:, None, None] * 0.4)
    n = np.cos(a)[None, :, None] * s[:, None] + np.sin(a)[None, :, None] * b[:, None]
    p = (c[:, None] + n * r).reshape(-1, 3)
    i = np.arange(39)[:, None] * seg + np.arange(seg)[None]
    j = np.arange(39)[:, None] * seg + (np.arange(seg)[None] + 1) % seg
    f = np.concatenate([np.stack([i, i + seg, j], -1).reshape(-1, 3), np.stack([j, i + seg, j + seg], -1).reshape(-1, 3)])
    nn = n.reshape(-1, 3)
    if (np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]) * nn[f[:, 0]]).sum() < 0:
        f = f[:, ::-1]
    return p, f, nn, np.broadcast_to(np.asarray(col, float), p.shape) * (1 + 0.3 * sculpt.noise(p, 0.1, 33))[:, None]


def foliage():
    """Twigs and leaves: a spray behind the head, one behind the tail, a couple near the lens."""
    out = []
    stem = (0.10, 0.12, 0.045)

    def spray(x, way, seed, count, size, spread):
        rng = np.random.default_rng(seed)
        b, _ = branch(x)
        way = np.asarray(way, float)
        pts = [b, b + way * 0.35 + (0, 0.04, 0), b + way * 0.72 + (0, 0.02, 0), b + way * 1.05 - (0, 0.05, 0)]
        out.append(tube(pts, 0.034, 0.010, stem))
        from scipy.interpolate import CubicSpline
        path = CubicSpline(np.linspace(0, 1, 4), np.array(pts))
        for i in range(count):
            t = 0.35 + 0.65 * (i + 0.6) / count
            p = path(min(t, 1.0))
            d = path(min(t, 1.0), 1)
            d /= np.linalg.norm(d)
            side = np.cross(d, (0, 1, 0)) * (1 if i % 2 else -1)
            a = d * 0.55 + side * spread + np.array([0, rng.uniform(-0.25, 0.35), 0])
            out.append(leaf(p, a, (0.25 + 0.2 * rng.normal(), 0.75, 0.75 + 0.3 * rng.normal()), size * rng.uniform(0.8, 1.15), size * 0.31, rng.uniform(0.25, 0.7), seed * 31 + i))

    spray(3.05, (0.85, 1.15, -1.05), 3, 7, 1.25, 0.95)
    spray(-3.7, (-0.70, 1.25, -1.15), 5, 7, 1.35, 0.95)
    spray(4.6, (0.6, 0.75, 0.75), 8, 4, 1.2, 0.9)
    v, f, n, c, k = [], [], [], [], 0
    for p, t, nn, cc in out:
        v.append(p), f.append(t + k), n.append(nn), c.append(cc)
        k += len(p)
    return dict(v=np.concatenate(v).astype(np.float32), f=np.concatenate(f).astype(np.int32), n=np.concatenate(n).astype(np.float32),
                c=np.clip(np.concatenate(c), 0.002, 1).astype(np.float32))


# --------------------------------------------------------------------------- #
# Forest, far out of focus
# --------------------------------------------------------------------------- #
def forest(w=4096, h=2048, seed=6):
    """An equirect of deep shade with soft discs of lit leaves, painted in linear light."""
    path = sculpt.CACHE / f"forest_{w}_{seed}_d.npy"
    if path.exists():
        return np.load(path)
    rng = np.random.default_rng(seed)
    el = (0.5 - (np.arange(h) + 0.5) / h) * np.pi
    up = np.clip((np.sin(el) + 0.5) / 1.4, 0, 1)[:, None, None]
    img = np.array([0.0065, 0.0120, 0.0070]) * (1 - up) + np.array([0.030, 0.055, 0.020]) * up ** 1.6
    img = np.broadcast_to(img, (h, w, 3)).copy()

    def blotch(sigma, s):
        a = gaussian_filter(rng.normal(size=(h, w)), (sigma, sigma), mode=("nearest", "wrap"))
        return a / a.std() * s

    img *= np.exp(0.95 * blotch(110, 1.0) + 0.55 * blotch(40, 1.0))[..., None]
    tones = np.array([(0.16, 0.30, 0.05), (0.30, 0.36, 0.07), (0.08, 0.21, 0.07), (0.42, 0.40, 0.14), (0.10, 0.25, 0.14)])
    density = np.exp(blotch(120, 1.1))
    yy, xx = np.mgrid[-70:71, -70:71].astype(np.float32)
    for k in range(5200):
        for _ in range(8):
            y, x = int(rng.integers(h)), int(rng.integers(w))
            if rng.random() < density[y, x] * np.clip(0.30 + 0.9 * up[y, 0, 0], 0, 1) / 3:
                break
        r = rng.uniform(5, 19) * (1 if k > 500 else 1.9)
        stretch = 1 / max(np.cos(el[y]), 0.25)
        d = np.sqrt((xx / stretch) ** 2 + yy ** 2) / r
        disc = np.clip((1 - d) * r / 3.0, 0, 1) * (0.80 + 0.20 * d ** 3)
        c = tones[rng.integers(len(tones))] * 0.50 * rng.random() ** 2.6 * (0.35 + 1.1 * up[y, 0, 0])
        ys = np.clip(y + np.arange(-70, 71), 0, h - 1)
        xs = (x + np.arange(-70, 71)) % w
        img[np.ix_(ys, xs)] += disc[..., None] * c
    img = np.stack([gaussian_filter(img[..., i], 2.2, mode=("nearest", "wrap")) for i in range(3)], -1)
    sculpt.CACHE.mkdir(exist_ok=True)
    np.save(path, img.astype(np.float32))
    return img


def surface(d, rough, double=False):
    g = tp.BufferGeometry()
    for key, name in (("v", "position"), ("n", "normal"), ("c", "color")):
        g.set_attribute(name, d[key])
    g.set_index(d["f"].astype(np.uint32).reshape(-1))
    m = tp.MeshPhysicalMaterial()
    m.vertex_colors = True
    m.roughness = rough
    m.metalness = 0.0
    if double:
        m.side = tp.Side.Double
    o = tp.Mesh(g, m)
    o.cast_shadow = o.receive_shadow = True
    o.frustum_culled = False
    return o


# direction to the light (azimuth from the snout toward the left side, elevation), softness in degrees, colour, strength
LIGHTS = (
    ("sun", 38, 54, 5, (1.0, 0.92, 0.78), 4.1),
    ("rim", -128, 32, 9, (0.98, 1.0, 0.80), 3.2),
    ("sky", 85, 60, 55, (0.82, 0.94, 1.0), 0.85),
)


def toward(az, el):
    a, e = math.radians(az), math.radians(el)
    return np.array([math.cos(a) * math.cos(e), math.sin(e), math.sin(a) * math.cos(e)])


class Stage:
    def __init__(self, scene, shadow=4096):
        self.scene = scene
        backdrop = tp.data_texture(np.ascontiguousarray((np.clip(to_srgb(forest()), 0, 1) * 255 + 0.5).astype(np.uint8)), srgb=True)
        m = tp.MeshBasicMaterial()
        m.map = backdrop
        m.side = tp.Side.Back
        m.fog = False
        self.dome = tp.Mesh(tp.SphereGeometry(60, 64, 40), m)
        self.dome.frustum_culled = False
        scene.add(self.dome)
        scene.environment, scene.environment_intensity = sky()
        self.branch = surface(build_branch(), 0.82)
        self.leaves = surface(foliage(), 0.36, double=True)
        scene.add(self.branch)
        scene.add(self.leaves)
        self.aim = tp.Object3D()
        scene.add(self.aim)
        self.lights = []
        for name, az, el, soft, col, power in LIGHTS:
            light = tp.DirectionalLight(tp.Color(*col), power)
            light.cast_shadow = True
            light.shadow.map_size.set(shadow, shadow)
            light.shadow.bias = -0.0003
            light.shadow.normal_bias = 0.005
            light.shadow.radius = 2.5
            light.set_target(self.aim)
            scene.add(light)
            self.lights.append((light, az, el, soft))

    def light(self, centre, reach, u=None):
        """Point the lights at what is in view. u: one (a, b) in 0..1 per light to sample its softness."""
        self.aim.position.set(*[float(x) for x in centre])
        self.aim.update_matrix_world(True)
        for k, (light, az, el, soft) in enumerate(self.lights):
            d = toward(az, el)
            if u is not None:
                a, b = u[k]
                t = np.cross(d, (0, 1, 0))
                t /= np.linalg.norm(t)
                s = np.cross(d, t)
                r, p = math.radians(soft) * math.sqrt(a), 2 * math.pi * b
                d = d * math.cos(r) + (t * math.cos(p) + s * math.sin(p)) * math.sin(r)
            light.position.set(*[float(x) for x in np.asarray(centre) + d * 9])
            light.set_shadow_frustum(-reach, reach, reach, -reach)


def to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
