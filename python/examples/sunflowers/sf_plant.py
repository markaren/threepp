"""Sunflower geometry, built from code. A plant stands at the origin and its head faces +Z.

Parts are keyed by the material they are drawn with: petal, floret, disk, green, leaf, oldleaf.
"""

import math

import numpy as np

from sf_textures import LEAF_BASE, col

PARTS = ("petal", "floret", "disk", "green", "leaf", "oldleaf")
GOLDEN = math.pi * (3.0 - math.sqrt(5.0))


def lin(c):
    """sRGB 0..255 triple to linear, for vertex colours."""
    c = np.asarray(c, np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def normalize(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


class Mesh:
    def __init__(self):
        self.pos, self.nrm, self.uv, self.col, self.idx = [], [], [], [], []
        self.n = 0

    def add(self, pos, idx, uv=None, color=None, nrm=None):
        pos = np.asarray(pos, np.float32).reshape(-1, 3)
        idx = np.asarray(idx, np.uint32).reshape(-1, 3)
        k = len(pos)
        if nrm is None:
            fn = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]])
            nrm = np.zeros_like(pos)
            for c in range(3):
                np.add.at(nrm, idx[:, c], fn)
            nrm = normalize(nrm)
        if color is None:
            color = np.ones((k, 3), np.float32)
        color = np.broadcast_to(np.asarray(color, np.float32), (k, 3))
        if uv is None:
            uv = np.zeros((k, 2), np.float32)
        self.pos.append(pos)
        self.nrm.append(np.asarray(nrm, np.float32).reshape(-1, 3))
        self.uv.append(np.asarray(uv, np.float32).reshape(-1, 2))
        self.col.append(np.array(color, np.float32))
        self.idx.append(idx + self.n)
        self.n += k

    def arrays(self):
        if not self.n:
            return None
        return (np.concatenate(self.pos), np.concatenate(self.nrm), np.concatenate(self.uv),
                np.concatenate(self.col), np.concatenate(self.idx))


def grid_index(nu, nv, flip=False):
    """Triangles of an (nu x nv) vertex grid stored row by row (u outer)."""
    a = (np.arange(nu - 1)[:, None] * nv + np.arange(nv - 1)[None, :]).ravel()
    t = np.stack([a, a + nv, a + 1, a + 1, a + nv, a + nv + 1], 1).reshape(-1, 3)
    return t[:, ::-1] if flip else t


def tube(mesh, pts, radii, sides, color=(1, 1, 1), uv_len=0.16, ridges=0.0, around=2.0):
    pts = np.asarray(pts, np.float32)
    n = len(pts)
    tang = normalize(np.gradient(pts, axis=0))
    ref = np.array([1.0, 0.0, 0.0], np.float32)
    side = normalize(ref - tang * (tang @ ref)[:, None])
    bin_ = np.cross(tang, side)
    a = np.linspace(0, 2 * math.pi, sides + 1)
    rad = np.asarray(radii, np.float32) * np.ones(n, np.float32)
    r = rad[:, None] * (1.0 + ridges * np.cos(a * 9.0))[None, :]
    ring = np.cos(a)[None, :, None] * side[:, None, :] + np.sin(a)[None, :, None] * bin_[:, None, :]
    pos = pts[:, None, :] + ring * r[:, :, None]
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    uv = np.stack([np.broadcast_to(a / (2 * math.pi) * around, (n, sides + 1)),
                   np.broadcast_to((arc / uv_len)[:, None], (n, sides + 1))], -1)
    mesh.add(pos, grid_index(n, sides + 1, flip=True), uv, color, nrm=normalize(ring))


def bezier(p0, p1, p2, p3, n):
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3).astype(np.float32)


# ── petals and bracts ────────────────────────────────────────────────────────


def blade(length, width, nu, nv, lift, curl, cup, twist, sway, ridge=0.0, base_w=0.32, tip=0.85, notch=0.0):
    """A strap-shaped blade from the origin along +X, upper face +Z. Returns (pos[nu,nv,3], uv)."""
    t = np.linspace(0, 1, nu)
    s = np.linspace(-1, 1, nv)
    shape = np.maximum(np.sin(math.pi * np.clip(t, 0, 1) ** tip).clip(0) ** 0.72, base_w * (1 - 1.8 * t))
    theta = lift + curl * t ** 1.6
    dt = length / (nu - 1)
    cx = np.concatenate([[0], np.cumsum(np.cos(theta[:-1]) * dt)])
    cz = np.concatenate([[0], np.cumsum(np.sin(theta[:-1]) * dt)])
    cy = sway * length * t ** 2
    centre = np.stack([cx, cy, cz], -1)
    across = np.stack([np.zeros(nu), np.cos(twist * t), np.sin(twist * t)], -1)
    up = np.stack([-np.sin(theta), -np.sin(twist * t) * np.cos(theta), np.cos(theta) * np.cos(twist * t)], -1)
    hw = 0.5 * width * shape
    off = cup * s[None, :] ** 2 * hw[:, None] + ridge * np.cos(s[None, :] * 2.5 * math.pi) * shape[:, None]
    pos = centre[:, None, :] + across[:, None, :] * (s[None, :] * hw[:, None])[..., None] + up[:, None, :] * off[..., None]
    if notch:
        pos[-1] += (-np.abs(1 - np.abs(s))[:, None] * np.array([notch, 0, 0]))
    uv = np.stack([np.broadcast_to((s * 0.5 + 0.5), (nu, nv)), np.broadcast_to(t[:, None], (nu, nv))], -1)
    return pos.astype(np.float32), uv.astype(np.float32)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)


def petal_ring(mesh, rng, count, radius, z, length, width, lift, curl, res, phase, droop):
    nu, nv = res
    for i in range(count):
        a = phase + 2 * math.pi * i / count + rng.uniform(-0.09, 0.09)
        L = length * rng.uniform(0.74, 1.16)
        stray = rng.random() < 0.09
        pos, uv = blade(L, width * rng.uniform(0.8, 1.15), nu, nv,
                        lift + rng.uniform(-0.2, 0.2) - (0.5 if stray else 0.0),
                        curl + rng.uniform(-0.45, 0.35) - (1.0 if stray else 0.0),
                        rng.uniform(0.2, 0.55), rng.uniform(-0.5, 0.5) * (3.0 if stray else 1.0),
                        rng.uniform(-0.12, 0.12), ridge=0.0009 if nv >= 5 else 0.0)
        R = rot_z(a)
        p = pos.reshape(-1, 3) @ R.T
        p += np.array([math.cos(a) * radius, math.sin(a) * radius, z + rng.uniform(-0.002, 0.002)], np.float32)
        t = np.repeat(np.linspace(0, 1, nu), nv)
        # gravity: the lower and side petals hang, the upper ones lean
        p[:, 1] -= droop * L * t ** 2 * (0.55 + 0.45 * abs(math.cos(a)) + 0.6 * max(0.0, -math.sin(a)))
        shade = rng.uniform(0.86, 1.08)
        warm = rng.uniform(-0.05, 0.06)
        mesh.add(p, grid_index(nu, nv), uv, (shade * (1.0 + warm * 0.3), shade * (1.0 - warm), shade))


# ── head ─────────────────────────────────────────────────────────────────────


def dome_z(rho, R):
    return R * (0.17 * (1 - rho ** 2) - 0.05 * np.exp(-(rho / 0.3) ** 2))


def floret_style(rho, rng):
    """(colour base, colour tip, height factor, width factor, pollen chance) by distance from the centre."""
    if rho < 0.34:
        return (74, 78, 22), (150, 146, 46), 0.8, 1.0, 0.0
    if rho < 0.50:
        return (66, 50, 14), (132, 98, 28), 0.9, 1.0, 0.0
    if rho < 0.70:
        return (38, 22, 8), (96, 56, 14), 1.15, 0.95, 0.08
    if rho < 0.93:
        return (46, 26, 7), (150, 88, 12), 1.35, 0.85, 0.75
    return (58, 40, 12), (112, 92, 30), 0.9, 1.0, 0.0


def florets(mesh, rng, R, count):
    size = R * math.sqrt(math.pi / count) * 1.12
    sides = 5
    ang = np.arange(sides) * 2 * math.pi / sides
    faces = [[i, (i + 1) % sides, sides] for i in range(sides)]
    faces += [[sides + 1 + j for j in f] for f in faces]
    pos, color, idx = [], [], []
    n = 0
    tetra = np.array([[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]])
    pollen_pos, pollen_col, pollen_idx = [], [], []
    m = 0
    for i in range(count):
        rho = math.sqrt((i + 0.5) / count)
        th = i * GOLDEN
        r = rho * R
        p = np.array([r * math.cos(th), r * math.sin(th), float(dome_z(rho, R))])
        dz = R * (-0.34 * rho + 0.1 * rho / 0.09 * math.exp(-(rho / 0.3) ** 2) / 1.0) / R
        nrm = normalize(np.array([-dz * math.cos(th), -dz * math.sin(th), 1.0]))
        nrm = normalize(nrm + rng.normal(0, 0.16, 3))
        t1 = normalize(np.cross(nrm, [0.0, 1.0, 0.0]))
        t2 = np.cross(nrm, t1)
        cb, ct, hf, wf, pollen = floret_style(rho + rng.uniform(-0.03, 0.03), rng)
        shade = rng.uniform(0.75, 1.3)
        w = size * 0.58 * wf * rng.uniform(0.85, 1.15)
        h = size * hf * rng.uniform(0.75, 1.25)
        ring = p + (np.cos(ang)[:, None] * t1 + np.sin(ang)[:, None] * t2) * w
        mid = p + nrm * h * 0.72 + (np.cos(ang + 0.6)[:, None] * t1 + np.sin(ang + 0.6)[:, None] * t2) * w * 0.72
        verts = np.concatenate([ring, [p + nrm * h * 1.05], mid, [p + nrm * h * 1.15]])
        pos.append(verts)
        cbase, ctip = lin(cb) * shade, lin(ct) * shade
        color.append(np.concatenate([np.tile(cbase * 0.6, (sides, 1)), [ctip], np.tile((cbase + ctip) * 0.6, (sides, 1)),
                                     [ctip * 1.15]]))
        f = [[k, (k + 1) % sides, sides + 1 + k] for k in range(sides)]
        f += [[(k + 1) % sides, sides + 1 + (k + 1) % sides, sides + 1 + k] for k in range(sides)]
        f += [[sides + 1 + k, sides + 1 + (k + 1) % sides, 2 * sides + 1] for k in range(sides)]
        idx.append(np.array(f) + n)
        n += len(verts)
        if rng.random() < pollen:
            tip = p + nrm * h * rng.uniform(1.4, 2.3) + rng.normal(0, size * 0.25, 3)
            bright = lin((246, 176, 6) if rng.random() < 0.75 else (255, 204, 40)) * rng.uniform(0.8, 1.15)
            for _ in range(2):
                c = tip + rng.normal(0, size * 0.22, 3)
                q = c + rng.normal(0, size * 0.3, (4, 3))
                pollen_pos.append(q)
                pollen_col.append(np.tile(bright, (4, 1)))
                pollen_idx.append(tetra + m)
                m += 4
    mesh.add(np.concatenate(pos), np.concatenate(idx), color=np.concatenate(color))
    if m:
        p = np.concatenate(pollen_pos)
        mesh.add(p, np.concatenate(pollen_idx), color=np.concatenate(pollen_col))


def disk_surface(mesh, R, rings, sides, lift=0.0, scale=1.0):
    rho = np.linspace(0, 1, rings)
    a = np.linspace(0, 2 * math.pi, sides + 1)
    rr, aa = np.meshgrid(rho, a, indexing="ij")
    pos = np.stack([rr * R * scale * np.cos(aa), rr * R * scale * np.sin(aa), dome_z(rr, R) + lift], -1)
    uv = np.stack([0.5 + 0.5 * rr * np.cos(aa), 0.5 + 0.5 * rr * np.sin(aa)], -1)
    mesh.add(pos, grid_index(rings, sides + 1), uv)


def disk_texture(size=512, seed=2):
    """The florets seen from the front, painted: for the plants too far off to have them built."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.float32) + col(46, 28, 8)
    count = 1100
    cell = math.sqrt(math.pi / count) * size * 0.5
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    for i in range(count):
        rho = math.sqrt((i + 0.5) / count)
        th = i * GOLDEN
        cx = size * 0.5 + rho * math.cos(th) * size * 0.5
        cy = size * 0.5 + rho * math.sin(th) * size * 0.5
        cb, ct, hf, wf, pollen = floret_style(rho, rng)
        r = cell * 0.8
        x0, x1 = max(int(cx - r) - 1, 0), min(int(cx + r) + 2, size)
        y0, y1 = max(int(cy - r) - 1, 0), min(int(cy + r) + 2, size)
        d = np.hypot(xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy) / r
        k = np.clip((1.1 - d) * 2.0, 0, 1)[..., None]
        light = np.clip(1.25 - d * 0.6, 0.5, 1.3)[..., None]
        c = col(*ct) * rng.uniform(0.75, 1.25)
        if rng.random() < pollen:
            c = col(236, 170, 16) * rng.uniform(0.8, 1.15)
        sub = img[y0:y1, x0:x1]
        sub += (c * light - sub) * k
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def head(rng, lod, R, bud=False):
    """A head centred on the origin, facing +Z. bud: not yet open, the rays still drawn in over the disk."""
    out = {k: Mesh() for k in PARTS}
    petals, green = out["petal"], out["green"]
    res = [(14, 7), (6, 3), (3, 3)][lod]
    n1 = int(rng.integers(22, 27)) if lod < 2 else 15
    n2 = int(rng.integers(21, 26)) if lod < 2 else 0
    width = R * (0.50 if lod < 2 else 0.78)
    if bud:
        petal_ring(petals, rng, n1 // 2 + 4, R * 0.95, 0.004, R * 1.05, width, 1.25, 0.75, res,
                   rng.uniform(0, 6.3), 0.0)
        n2 = 0
    else:
        age = rng.random() ** 1.6  # an older flower's rays hang and curl back
        petal_ring(petals, rng, n1, R * 0.95, 0.004, R * 1.45, width, 0.30 - 0.25 * age, -0.25 - 0.8 * age, res,
                   rng.uniform(0, 6.3), 0.06 + 0.24 * age)
        if n2:
            petal_ring(petals, rng, n2, R * 0.97, -0.004, R * 1.30, width * 0.9, -0.04 - 0.2 * age,
                       -0.35 - 0.8 * age, res, rng.uniform(0, 6.3), 0.12 + 0.3 * age)

    if lod == 0:
        florets(out["floret"], rng, R, 950)
        disk_surface(out["disk"], R, 10, 40, lift=-0.001, scale=1.02)
    else:
        disk_surface(out["disk"], R, 4 if lod == 1 else 2, 18 if lod == 1 else 8, lift=0.003, scale=1.02)

    # the green cup behind, and the pointed bracts around it
    rings, sides = [(8, 30), (4, 12), (2, 6)][lod]
    rho = np.linspace(0, 1, rings)
    a = np.linspace(0, 2 * math.pi, sides + 1)
    rr, aa = np.meshgrid(rho, a, indexing="ij")
    cup = np.stack([rr * R * 1.06 * np.cos(aa), rr * R * 1.06 * np.sin(aa), -0.036 * (1 - rr ** 2) - 0.004], -1)
    green.add(cup, grid_index(rings, sides + 1, flip=True),
              np.stack([aa / (2 * math.pi) * 6, rr * 1.5], -1), lin((214, 228, 196)))
    if lod < 2:
        for ring, (count, rad, z, L, W, lift) in enumerate(
                [(24, 0.90, -0.014, 0.80, 0.32, -0.12), (20, 0.74, -0.024, 0.95, 0.38, -0.30),
                 (16, 0.50, -0.033, 0.75, 0.34, -0.55)]):
            if lod == 1 and ring == 2:
                break
            nu, nv = (8, 3) if lod == 0 else (4, 3)
            phase = rng.uniform(0, 6.3)
            for i in range(count if lod == 0 else count // 2 + 3):
                ang = phase + 2 * math.pi * i / (count if lod == 0 else count // 2 + 3) + rng.uniform(-0.1, 0.1)
                pos, uv = blade(R * L * rng.uniform(0.8, 1.2) * (1.35 if bud else 1.0), R * W, nu, nv,
                                lift + rng.uniform(-0.2, 0.2) + (1.0 if bud else 0.0),
                                rng.uniform(-0.8, 0.1) + (0.8 if bud else 0.0), 0.45,
                                rng.uniform(-0.4, 0.4), rng.uniform(-0.1, 0.1),
                                base_w=0.95, tip=0.45)
                p = pos.reshape(-1, 3) @ rot_z(ang).T
                p += np.array([math.cos(ang) * R * rad, math.sin(ang) * R * rad, z], np.float32)
                uv = uv.reshape(-1, 2) * np.array([0.5, 1.0], np.float32)
                green.add(p, grid_index(nu, nv), uv, lin((222, 236, 200)) * rng.uniform(0.8, 1.15))
    return out


# ── leaves ───────────────────────────────────────────────────────────────────

_Q = np.array([0.0, 0.05, 0.12, 0.20, 0.32, 0.48, 0.66, 0.82, 0.91, 0.97, 1.0])
_HW = np.array([0.20, 0.36, 0.455, 0.497, 0.485, 0.405, 0.285, 0.15, 0.075, 0.03, 0.0])


def leaf_blade(mesh, rng, origin, az, L, pitch, droop, res, tint):
    nq, ns = res
    q = np.linspace(0, 1, nq)
    s = np.linspace(-1, 1, ns)
    W = L * rng.uniform(0.86, 1.02)
    hw = np.interp(q, _Q, _HW) * W
    tooth = ((q * 19 + rng.random()) % 1.0) - 0.45
    skew = rng.uniform(-0.06, 0.06)
    x = s[None, :] * hw[:, None] * (1.0 + 0.11 * tooth[:, None] * np.abs(s[None, :]) ** 5 * (nq > 14)
                                    + skew * np.sign(s[None, :]) * (q * (1 - q) * 4)[:, None])
    y = (q[:, None] - LEAF_BASE) * L + LEAF_BASE * L * (1 - np.abs(s[None, :])) ** 1.6 * np.clip(1 - q / 0.24, 0, 1)[:, None]

    uv = np.stack([0.5 + x / (W * 1.04), y / L + LEAF_BASE], -1)

    # midrib path: rises from the petiole, then droops to the tip
    fine = np.linspace(-LEAF_BASE, 1 - LEAF_BASE, 64)
    ang_f = pitch - droop * np.sign(fine) * np.abs(fine) ** 1.25
    step = (fine[1] - fine[0]) * L
    fx = np.cumsum(np.cos(ang_f)) * step
    fz = np.cumsum(np.sin(ang_f)) * step
    fx -= np.interp(0, fine, fx)
    fz -= np.interp(0, fine, fz)
    yy = y / L
    fwd = np.interp(yy, fine, fx)
    hgt = np.interp(yy, fine, fz)

    fold = rng.uniform(0.18, 0.42)
    ax = np.abs(x)
    ph = rng.uniform(0, 6.3, 3)
    lift = (fold * ax - 1.05 * x * x / W
            + 0.055 * L * np.abs(s[None, :]) ** 2.5 * np.sin(q[:, None] * 15 + ph[0] + s[None, :] * 2.0)
            + 0.022 * L * np.abs(s[None, :]) * np.sin(q[:, None] * 29 + ph[1] + np.sign(s[None, :]) * ph[2])
            + 0.012 * L * np.sin(x / L * 31 + ph[2]) * np.sin(y / L * 27 + ph[0]) * np.abs(s[None, :]))
    # normal of the drooping midrib at this y
    a_here = pitch - droop * np.sign(yy) * np.abs(yy) ** 1.25
    ux = -np.sin(a_here)
    uz = np.cos(a_here)
    px = fwd + ux * lift
    py = hgt + uz * lift
    f = np.array([math.cos(az), 0.0, math.sin(az)])
    side = np.array([-math.sin(az), 0.0, math.cos(az)])
    roll = rng.uniform(-0.25, 0.25)
    pos = (origin + f * px[..., None] + side * x[..., None]
           + np.array([0.0, 1.0, 0.0]) * (py + x * math.sin(roll))[..., None])
    mesh.add(pos, grid_index(nq, ns, flip=True), uv, tint)


def plant(seed, lod=0, height=None, bud=False):
    """(parts, head centre, head facing). lod 0 near, 1 middle, 2 far."""
    rng = np.random.default_rng(seed)
    H = height or rng.uniform(1.38, 1.75)
    R = rng.uniform(0.053, 0.072) * (0.55 if bud else 1.0)
    elev = math.radians(rng.uniform(-28, 12) if rng.random() > 0.2 else rng.uniform(-58, -34))
    if bud:
        elev = math.radians(rng.uniform(20, 55))
    yaw = math.radians(rng.uniform(-22, 22))
    n = np.array([math.sin(yaw) * math.cos(elev), math.sin(elev), math.cos(yaw) * math.cos(elev)])
    C = np.array([rng.uniform(-0.04, 0.04), H, rng.uniform(0.04, 0.10)])
    B = C - n * 0.032
    p1 = np.array([rng.uniform(-0.09, 0.09), H * 0.42, rng.uniform(-0.09, 0.05)])
    p2 = B - n * 0.17 + np.array([0.0, 0.035, 0.0])
    segs, sides = [(48, 14), (14, 6), (6, 3)][lod]
    path = bezier(np.zeros(3), p1, p2, B, segs)

    out = head(rng, lod, R, bud)
    # turn the head to face n and set it on the stem
    zax = n / np.linalg.norm(n)
    xax = normalize(np.cross([0.0, 1.0, 0.0], zax))
    yax = np.cross(zax, xax)
    basis = np.stack([xax, yax, zax], 1).astype(np.float32)
    for m in out.values():
        for k in range(len(m.pos)):
            m.pos[k] = m.pos[k] @ basis.T + C.astype(np.float32)
            m.nrm[k] = m.nrm[k] @ basis.T

    green = out["green"]
    t = np.linspace(0, 1, segs)
    radii = np.interp(t, [0, 0.5, 0.9, 0.97, 1.0], [0.019, 0.0148, 0.0118, 0.0145, 0.026])
    tube(green, path, radii, sides, color=lin((236, 244, 214)), ridges=0.05 if lod == 0 else 0.0)

    def stem_at(y):
        i = int(np.argmin(np.abs(path[: segs * 9 // 10, 1] - y)))
        return path[i], float(np.interp(i / (segs - 1), [0, 1], [0.018, 0.011]))

    count = [21, 17, 10][lod]
    res = [(36, 19), (10, 5), (5, 3)][lod]
    top = H - 0.20
    az0 = rng.uniform(0, 6.3)
    for i in range(count):
        u = (i + 0.5) / count
        y = 0.16 + (top - 0.16) * u ** 0.92 + rng.uniform(-0.03, 0.03)
        az = az0 + i * math.radians(137.5) + rng.uniform(-0.3, 0.3)
        L = float(np.interp(u, [0, 0.2, 0.5, 0.75, 1.0], [0.23, 0.36, 0.40, 0.31, 0.15])) * rng.uniform(0.8, 1.15)
        if lod == 2:
            L *= 1.25
        S, sr = stem_at(y)
        fdir = np.array([math.cos(az), 0.0, math.sin(az)])
        pl = L * rng.uniform(0.42, 0.72)
        rise = float(np.interp(u, [0, 1], [0.25, 0.85])) + rng.uniform(-0.2, 0.2)
        a0 = S + fdir * sr * 0.7
        a1 = a0 + (fdir * math.cos(rise) + np.array([0, math.sin(rise), 0])) * pl * 0.55
        end = a0 + fdir * pl * math.cos(rise * 0.6) + np.array([0, pl * math.sin(rise * 0.6), 0])
        if lod < 2:
            tube(green, bezier(a0, (a0 + a1) / 2, a1, end, 7 if lod == 0 else 3), np.linspace(0.0062, 0.0034, 7 if lod == 0 else 3),
                 6 if lod == 0 else 3, color=lin((226, 240, 200)), around=1.0)
        old = u < 0.17 and rng.random() < 0.55
        droop = float(np.interp(u, [0, 0.4, 1], [1.55, 1.5, 1.15])) + rng.uniform(-0.3, 0.45)
        pitch = float(np.interp(u, [0, 0.4, 1], [-0.45, -0.1, 0.3])) + rng.uniform(-0.25, 0.25)
        shade = rng.uniform(0.82, 1.15)
        leaf_blade(out["oldleaf" if old else "leaf"], rng, end, az, L, pitch, droop, res,
                   (shade * rng.uniform(0.94, 1.1), shade, shade * rng.uniform(0.85, 1.1)))
    if lod == 0:
        hairs(green, rng, path, radii)
    return out, C, n


def hairs(mesh, rng, path, radii, count=2600, length=0.0042):
    """Stiff pale hairs standing off a tube."""
    t = rng.random(count) * (len(path) - 1)
    i = t.astype(int)
    f = (t - i)[:, None]
    root = path[i] * (1 - f) + path[i + 1] * f
    axis = normalize(path[i + 1] - path[i])
    d = rng.normal(0, 1, (count, 3))
    d = normalize(d - axis * np.sum(d * axis, 1, keepdims=True))
    root = root + d * np.interp(t, np.arange(len(path)), radii)[:, None]
    tip = root + normalize(d + rng.normal(0, 0.45, (count, 3))) * length * rng.uniform(0.35, 1.3, (count, 1))
    side = normalize(np.cross(d, axis)) * 0.00016
    pos = np.stack([root - side, root + side, tip], 1).reshape(-1, 3)
    nrm = np.repeat(d, 3, 0)
    mesh.add(pos, np.arange(count * 3).reshape(-1, 3), np.full((count * 3, 2), 0.5), (2.6, 2.7, 2.2), nrm=nrm)


def distant_plant(seed):
    """A few dozen triangles: the head as a star with a dark middle, and some leaves, for far off."""
    rng = np.random.default_rng(seed)
    out = {k: Mesh() for k in PARTS}
    H = rng.uniform(1.4, 1.7)
    n = 9
    a = np.linspace(0, 2 * math.pi, 2 * n, endpoint=False)
    r = np.where(np.arange(2 * n) % 2 == 0, 0.13, 0.087)
    ring = np.stack([r * np.cos(a), H + r * np.sin(a), np.full(2 * n, 0.07)], -1)
    pos = np.concatenate([[[0, H, 0.085]], ring])
    idx = [[0, 1 + i, 1 + (i + 1) % (2 * n)] for i in range(2 * n)]
    uv = np.tile([0.5, 0.55], (len(pos), 1))
    out["petal"].add(pos, idx, uv, (0.95, 0.95, 0.95), nrm=np.tile([0.0, 0.1, 1.0], (len(pos), 1)))
    inner = np.stack([0.053 * np.cos(a[::2]), H + 0.053 * np.sin(a[::2]), np.full(n, 0.092)], -1)
    pos = np.concatenate([[[0, H, 0.1]], inner])
    idx = [[0, 1 + i, 1 + (i + 1) % n] for i in range(n)]
    uv = 0.5 + (pos[:, :2] - [0, H]) / 0.12
    out["disk"].add(pos, idx, uv)
    for i in range(6):
        leaf_blade(out["leaf"], rng, np.array([0, 0.3 + i * (H - 0.55) / 6, 0]), i * 2.4 + rng.uniform(0, 1), 0.34,
                   0.3, 1.2, (3, 3), (1, 1, 1))
    tube(out["green"], [[0, 0, 0], [0, H * 0.6, -0.02], [0, H, 0.03]], 0.014, 3, color=lin((230, 240, 200)))
    return out, np.array([0, H, 0.07]), np.array([0, 0, 1.0])
