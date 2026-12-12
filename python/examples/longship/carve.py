"""What is carved or cast rather than sawn: the dragon's head on the stem, and her people in their cloaks.

Each is a signed distance built from capsules, ellipsoids and cuts, meshed once (threepp's marching cubes) and kept in
assets/built.
"""
import os

import numpy as np

import threepp as tp

HERE = os.path.dirname(os.path.abspath(__file__))
BUILT = os.path.join(HERE, "assets", "built")


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def cap(p, a, b, ra, rb=None):
    """A capsule from a to b, its radius going from ra to rb."""
    rb = ra if rb is None else rb
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    d = b - a
    t = np.clip(((p - a) @ d) / (d @ d), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * d, axis=-1) - (ra + (rb - ra) * t)


def chain(p, pts, rr, k=0.02):
    d = None
    for i in range(len(pts) - 1):
        c = cap(p, pts[i], pts[i + 1], rr[i], rr[i + 1])
        d = c if d is None else smin(d, c, k)
    return d


def ell(p, c, r):
    q = (p - np.asarray(c, np.float32)) / np.asarray(r, np.float32)
    k0 = np.linalg.norm(q, axis=-1)
    k1 = np.linalg.norm(q / np.asarray(r, np.float32), axis=-1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-6)


def mesh(name, sdf, lo, hi, cell, version):
    path = os.path.join(BUILT, f"{name}_{version}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["P"], z["N"], z["I"]
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / cell).astype(int) + 1
    axes = [lo[k] + cell * np.arange(n[k]) for k in range(3)]
    val = np.empty((n[2], n[1], n[0]), np.float32)
    for z0 in range(0, n[2], 24):
        Z, Y, X = np.meshgrid(axes[2][z0:z0 + 24], axes[1], axes[0], indexing="ij")
        val[z0:z0 + 24] = -sdf(np.stack([X, Y, Z], -1).astype(np.float32))
    iso = tp.marching_cubes(tp.ScalarField.from_numpy(val, tp.Vector3(*map(float, lo)), float(cell)), 0.0)
    P = np.asarray(iso.positions)
    key = np.round(P / (cell * 1e-3)).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    P, I = P[first], inv.reshape(-1, 3)
    I = I[(I[:, 0] != I[:, 1]) & (I[:, 1] != I[:, 2]) & (I[:, 0] != I[:, 2])]
    e = cell * 0.7
    G = np.stack([sdf((P + np.eye(3)[k] * e).astype(np.float32)) - sdf((P - np.eye(3)[k] * e).astype(np.float32)) for k in range(3)], 1)
    N = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
    f = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
    if np.sum(f * N[I[:, 0]]) < 0:
        I = I[:, ::-1]
    os.makedirs(BUILT, exist_ok=True)
    np.savez_compressed(path, P=P.astype(np.float32), N=N.astype(np.float32), I=I.astype(np.uint32))
    return P, N, I


def dragon_sdf(p):
    """+z the way she looks, +y up; the origin where the neck leaves the stem post."""
    q = p.copy()
    q[..., 0] = np.abs(q[..., 0])
    # The neck: the post's own thickness, drawn up into an S.
    neck_pts = [(0, -0.22, -0.02), (0, 0.10, 0.00), (0, 0.36, 0.08), (0, 0.58, 0.20), (0, 0.76, 0.30)]
    flat = q * np.array([1.35, 1, 1], np.float32)
    d = chain(flat, neck_pts, [0.165, 0.160, 0.150, 0.145, 0.150], 0.05)
    # Grooves running up it, cut as a plait would be.
    run = p[..., 1] + 0.35 * p[..., 2]
    d = d + 0.0075 * np.sin(run * 46.0 + 5.0 * np.sin(p[..., 2] * 17.0)) * np.clip((0.66 - p[..., 1]) * 6, 0, 1) * np.clip((q[..., 0] - 0.03) * 22, 0, 1)
    skull = ell(q, (0, 0.86, 0.40), (0.135, 0.135, 0.215))
    d = smin(d, skull, 0.06)
    # The upper jaw, long and lifted at the nose; the lower one dropped open.
    d = smin(d, chain(q * np.array([1.12, 1, 1], np.float32), [(0, 0.86, 0.50), (0, 0.83, 0.70), (0, 0.845, 0.90), (0, 0.90, 1.02)], [0.105, 0.080, 0.062, 0.050], 0.04), 0.04)
    d = smin(d, ell(q, (0.030, 0.935, 1.00), (0.030, 0.030, 0.045)), 0.02)
    low = chain(q * np.array([1.1, 1, 1], np.float32), [(0, 0.76, 0.42), (0, 0.63, 0.62), (0, 0.565, 0.80), (0, 0.575, 0.90)], [0.070, 0.050, 0.038, 0.026], 0.03)
    d = smin(d, low, 0.035)
    # The roof of the mouth, the throat, the nostrils and the eye sockets.
    d = smax(d, -chain(q, [(0, 0.735, 0.50), (0, 0.735, 0.70), (0, 0.755, 0.92)], [0.045, 0.040, 0.030], 0.02), 0.015)
    d = smax(d, -ell(q, (0.030, 0.935, 1.045), (0.011, 0.014, 0.022)), 0.008)
    d = smax(d, -ell(q, (0.125, 0.905, 0.52), (0.040, 0.042, 0.060)), 0.012)
    d = np.minimum(d, ell(q, (0.098, 0.905, 0.525), (0.030, 0.034, 0.040)))
    d = smin(d, chain(q, [(0.085, 0.955, 0.40), (0.118, 0.965, 0.53), (0.075, 0.945, 0.66)], [0.018, 0.024, 0.014], 0.01), 0.018)
    # A lip rolled back along the jaw.
    d = smin(d, chain(q, [(0.085, 0.79, 0.52), (0.074, 0.775, 0.72), (0.058, 0.79, 0.90)], [0.016, 0.014, 0.011], 0.01), 0.012)
    # Teeth.
    for z, y, r, l in ((0.60, 0.775, 0.013, 0.050), (0.68, 0.770, 0.012, 0.045), (0.76, 0.772, 0.012, 0.045), (0.84, 0.782, 0.012, 0.050), (0.91, 0.80, 0.015, 0.085)):
        d = smin(d, cap(q, (0.058, y, z), (0.052, y - l, z + 0.006), r, 0.002), 0.006)
    for z, y, l in ((0.64, 0.665, 0.040), (0.72, 0.625, 0.040), (0.80, 0.600, 0.042), (0.87, 0.595, 0.060)):
        d = smin(d, cap(q, (0.036, y, z), (0.036, y + l, z + 0.004), 0.011, 0.002), 0.006)
    # The tongue, curling out.
    d = np.minimum(d, chain(q * np.array([0.75, 1, 1], np.float32), [(0, 0.69, 0.50), (0, 0.665, 0.74), (0, 0.69, 0.90), (0, 0.755, 0.985), (0, 0.745, 1.03)], [0.022, 0.020, 0.017, 0.013, 0.007], 0.01))
    # Horns swept back, ears, and the mane: a row of curls down the back of the neck.
    d = smin(d, chain(q, [(0.065, 0.96, 0.36), (0.095, 1.05, 0.24), (0.125, 1.09, 0.08), (0.135, 1.07, -0.06)], [0.036, 0.030, 0.021, 0.006], 0.02), 0.02)
    d = smin(d, chain(q, [(0.11, 0.88, 0.34), (0.175, 0.90, 0.24), (0.205, 0.95, 0.15)], [0.030, 0.026, 0.006], 0.015), 0.02)
    for k in range(7):
        t = k / 6
        y, z = 0.90 - 0.98 * t, 0.17 - 0.30 * np.sin(1.25 * t) - 0.02
        s = 1.0 - 0.35 * t
        d = smin(d, chain(q, [(0, y, z + 0.06), (0, y + 0.015, z - 0.035 * s), (0, y - 0.045 * s, z - 0.085 * s), (0, y - 0.085 * s, z - 0.060 * s)],
                          [0.044 * s, 0.038 * s, 0.027 * s, 0.013], 0.015), 0.015)
    return d


def _man(p, pose):
    """The parts of a man in a hooded cloak, apart: cloak, fur, face, beard. Sitting hunched on his chest (pose 0, 1) or
    standing at the helm (2). +z is his front, y = 0 the deck."""
    q = p
    stand = pose == 2
    y = q[..., 1]
    hip = 0.92 if stand else 0.36
    chest = hip + (0.40 if stand else 0.36)
    zc = (0.15, 0.22, 0.06)[pose]                            # how far his shoulders are ahead of his hips
    turn = (0.18, -0.10, 0.0)[pose]                          # the head, to one side
    zh, head = zc + 0.10, chest + 0.235
    xh = turn * 0.25
    # The cloak: one heavy cloth from the shoulders to the deck. Its folds start at the shoulders as nothing and hang
    # deeper all the way down, round ridges and sharp valleys, none straight.
    ang = np.arctan2(q[..., 0], q[..., 2] - 0.10)
    h = np.clip((chest + 0.04 - y) / (chest + 0.04), 0, 1)
    wob = 0.55 * np.sin(2.3 * y + 1.7 * pose) + 0.35 * np.sin(2 * ang + pose) + 0.2 * np.sin(6.1 * y + 3 * ang)
    fold = (0.5 - np.abs(np.sin(4.0 * ang + wob))) * 0.052 * h ** 0.8 + (0.5 - np.abs(np.sin(7.5 * ang - 1.6 * wob + 1.0))) * 0.026 * h ** 0.6
    fold = fold + 0.006 * np.sin(13 * y + 5 * np.sin(3 * ang)) * np.clip(1.5 - 2 * h, 0, 1)
    if stand:
        body = chain(q, [(0, 0.06, -0.02), (0, 0.60, 0.0), (0, hip + 0.06, 0.01), (0, chest, zc)], [0.315, 0.250, 0.215, 0.185], 0.1)
        body = smin(body, chain(q, [(-0.15, chest + 0.02, zc), (-0.22, chest - 0.22, zc + 0.20), (-0.20, chest - 0.16, 0.48)], [0.095, 0.085, 0.060], 0.05), 0.09)
        body = smin(body, chain(q, [(0.15, chest + 0.02, zc), (0.23, chest - 0.24, zc + 0.14), (0.02, chest - 0.18, 0.46)], [0.095, 0.085, 0.060], 0.05), 0.09)
    else:
        body = chain(q, [(0, 0.04, -0.06), (0, hip, -0.02), (0, chest, zc)], [0.330, 0.270, 0.185], 0.1)
        # Over the knees it hangs like a tent.
        body = smin(body, chain(q, [(0, hip + 0.02, 0.10), (0.01, hip + 0.12, 0.40), (0, 0.02, 0.50)], [0.215, 0.185, 0.235], 0.08), 0.12)
    body = smin(body, chain(q, [(-0.165, chest + 0.01, zc - 0.01), (0.165, chest + 0.01, zc - 0.01)], [0.112, 0.112]), 0.10)
    cloak = body + fold
    # The hood: a point hanging back, a deep opening with a rolled edge.
    c = q - np.array([xh, 0, 0], np.float32)
    ca, sa = np.cos(turn), np.sin(turn)
    c = np.stack([ca * c[..., 0] - sa * (c[..., 2] - zh), c[..., 1], sa * c[..., 0] + ca * (c[..., 2] - zh) + zh], -1)
    hood = smin(ell(c, (0, head + 0.01, zh), (0.130, 0.152, 0.150)), cap(c, (0, head + 0.075, zh - 0.06), (0, head + 0.01, zh - 0.235), 0.085, 0.028), 0.07)
    hood = smin(hood, cap(q, (0, chest + 0.06, zc - 0.01), (xh, head - 0.07, zh - 0.02), 0.128, 0.110), 0.06)
    hood = hood + 0.006 * np.sin(21 * c[..., 1] + 9 * np.abs(c[..., 0])) * np.clip(1 - 4 * np.maximum(c[..., 2] - zh, 0), 0, 1)
    hood = smax(hood, -ell(c, (0, head - 0.022, zh + 0.135), (0.084, 0.122, 0.135)), 0.020)
    cloak = smin(cloak, hood, 0.03)
    # A fur over his shoulders, hair by hair as far as the cells go.
    tuft = 0.5 * np.sin(83 * q[..., 0] + 4 * np.sin(31 * y)) * np.sin(71 * q[..., 2] + 3 * np.sin(37 * q[..., 0])) + 0.5 * np.sin(47 * y + 5 * np.sin(29 * ang))
    fur = chain(q, [(-0.215, chest + 0.035, zc - 0.02), (-0.13, chest + 0.075, zc + 0.125), (0.13, chest + 0.075, zc + 0.125), (0.215, chest + 0.035, zc - 0.02), (0.10, chest + 0.09, zc - 0.15),
                    (-0.10, chest + 0.09, zc - 0.15), (-0.215, chest + 0.035, zc - 0.02)], [0.082] * 7, 0.03) + 0.017 * tuft
    face = smin(ell(c, (0, head - 0.015, zh + 0.030), (0.070, 0.095, 0.080)), cap(c, (0, head + 0.012, zh + 0.103), (0, head - 0.028, zh + 0.126), 0.010, 0.016), 0.014)
    face = smax(face, -ell(c, (0.029, head + 0.008, zh + 0.112), (0.018, 0.012, 0.020)), 0.010)
    face = smax(face, -ell(c, (-0.029, head + 0.008, zh + 0.112), (0.018, 0.012, 0.020)), 0.010)
    beard = chain(c, [(0, head - 0.070, zh + 0.085), (0, head - 0.130, zh + 0.105), (0, head - 0.215, zh + 0.085)], [0.056, 0.050, 0.014], 0.03) + 0.006 * np.sin(95 * c[..., 0] + 6 * np.sin(23 * y))
    return cloak, fur, face, beard


def man_sdf(p, pose):
    cloak, fur, face, beard = _man(p, pose)
    return np.minimum(np.minimum(smin(cloak, fur, 0.012), face), beard)


def dragon():
    return mesh("dragon", dragon_sdf, (-0.26, -0.40, -0.42), (0.26, 1.16, 1.10), 0.0075, 2)


def man(pose):
    """Points, normals, triangles, and what each point is of: 0 cloak, 1 fur, 2 face, 3 beard."""
    P, N, I = mesh(f"man{pose}", lambda p: man_sdf(p, pose), (-0.50, 0.0, -0.50), (0.50, 1.80 if pose == 2 else 1.25, 0.85), 0.0115, 4)
    return P, N, I, np.argmin(np.stack(_man(P.astype(np.float32), pose), 1), 1)
