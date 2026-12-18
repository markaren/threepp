"""Procedural textures for the sunflower field: leaves, petals, stems, soil. numpy only."""

import hashlib
import inspect
import os
import tempfile

import numpy as np

rng_global = np.random.default_rng(11)


def cached(fn, *args):
    """fn(*args), kept on disk: the textures and the sky take longer to make than a picture takes to draw.

    The name holds a hash of fn's module source, so a change to the code makes them anew (and drops the old)."""
    def short(text):
        return hashlib.sha1(text.encode()).hexdigest()[:12]

    folder = os.path.join(tempfile.gettempdir(), "threepp_sunflowers")
    stem = f"{fn.__name__}-{short(repr(args))}-"
    path = os.path.join(folder, stem + short(inspect.getsource(inspect.getmodule(fn))) + ".npz")
    if os.path.exists(path):
        with np.load(path) as f:
            out = [f[k] for k in sorted(f.files, key=lambda k: int(k[1:]))]
    else:
        out = fn(*args)
        out = list(out) if isinstance(out, tuple) else [out]
        os.makedirs(folder, exist_ok=True)
        part = f"{path}.{os.getpid()}.npz"
        np.savez(part, **{f"a{i}": a for i, a in enumerate(out)})
        os.replace(part, path)  # whole or not at all: two shots may be rendering side by side
        for old in os.listdir(folder):
            if old.startswith(stem) and old.count(".") == 1 and old != os.path.basename(path):
                os.remove(os.path.join(folder, old))
    return out[0] if len(out) == 1 else tuple(out)


def smooth_noise(h, w, cells_y, cells_x, seed):
    """Tileable value noise in 0..1."""
    rng = np.random.default_rng(seed)
    g = rng.random((cells_y, cells_x)).astype(np.float32)
    y = np.arange(h, dtype=np.float32) * cells_y / h
    x = np.arange(w, dtype=np.float32) * cells_x / w
    y0, x0 = y.astype(np.int64), x.astype(np.int64)
    fy, fx = y - y0, x - x0
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    y0 %= cells_y
    x0 %= cells_x
    y1, x1 = (y0 + 1) % cells_y, (x0 + 1) % cells_x
    fy = fy[:, None]
    fx = fx[None, :]
    a = g[np.ix_(y0, x0)] * (1 - fx) + g[np.ix_(y0, x1)] * fx
    b = g[np.ix_(y1, x0)] * (1 - fx) + g[np.ix_(y1, x1)] * fx
    return a * (1 - fy) + b * fy


def fbm(h, w, cells, octaves, seed, gain=0.5):
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        c = cells * (2 ** o)
        out += amp * smooth_noise(h, w, max(1, int(c * h / max(h, w))), max(1, int(c * w / max(h, w))), seed + 17 * o)
        total += amp
        amp *= gain
    return out / total


def worley(h, w, cells, seed):
    """(F1, F2) distances, in cell units."""
    rng = np.random.default_rng(seed)
    pts = rng.random((cells + 2, cells + 2, 2)).astype(np.float32)
    y = (np.arange(h, dtype=np.float32) + 0.5) * cells / h
    x = (np.arange(w, dtype=np.float32) + 0.5) * cells / w
    yy, xx = np.meshgrid(y, x, indexing="ij")
    iy, ix = yy.astype(np.int64), xx.astype(np.int64)
    f1 = np.full((h, w), 9.0, np.float32)
    f2 = np.full((h, w), 9.0, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cy, cx = iy + dy, ix + dx
            p = pts[cy % cells, cx % cells]
            d = np.hypot(yy - (cy + p[..., 0]), xx - (cx + p[..., 1])).astype(np.float32)
            closer = d < f1
            f2 = np.where(closer, f1, np.minimum(f2, d))
            f1 = np.where(closer, d, f1)
    return f1, f2


def normal_from_height(height, strength):
    """Tangent-space normal map from a height field (rows = v)."""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5
    n = np.stack([-dx * strength, -dy * strength, np.ones_like(height)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return to_u8(n * 0.5 + 0.5)


def to_u8(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def mix(a, b, t):
    return a + (b - a) * t


def col(r, g, b):
    return np.array([r, g, b], np.float32) / 255.0


def _splat_curve(field, pts, widths):
    """Max-blend a soft line of varying width (pixels) along a polyline into field."""
    h, w = field.shape
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        r = max(widths[i], widths[i + 1]) + 2.0
        x0, x1 = int(max(min(p0[0], p1[0]) - r, 0)), int(min(max(p0[0], p1[0]) + r + 1, w))
        y0, y1 = int(max(min(p0[1], p1[1]) - r, 0)), int(min(max(p0[1], p1[1]) + r + 1, h))
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d = p1 - p0
        L2 = float(d @ d) + 1e-6
        t = np.clip(((xx - p0[0]) * d[0] + (yy - p0[1]) * d[1]) / L2, 0, 1)
        dist = np.hypot(xx - (p0[0] + t * d[0]), yy - (p0[1] + t * d[1]))
        wid = widths[i] + (widths[i + 1] - widths[i]) * t
        v = np.clip(1.0 - dist / np.maximum(wid, 0.3), 0, 1)
        v = np.sqrt(v)  # rounded cross-section
        sub = field[y0:y1, x0:x1]
        np.maximum(sub, v.astype(np.float32), out=sub)


def leaf_veins(size, seed):
    """Vein height field in the leaf's flat frame. u: across (0.5 = midrib), v: base (0) to tip (1).

    The blade is drawn as if 1 wide and 1 long; the petiole joins at v = LEAF_BASE."""
    rng = np.random.default_rng(seed)
    main = np.zeros((size, size), np.float32)
    s = size
    base = np.array([0.5 * s, LEAF_BASE * s], np.float32)

    def curve(p0, p1, p2, w0, w1, n=14):
        t = np.linspace(0, 1, n)[:, None]
        pts = ((1 - t) ** 2 * p0 + 2 * t * (1 - t) * p1 + t ** 2 * p2).astype(np.float32)
        pts[1:-1] += rng.normal(0, s * 0.0015, (n - 2, 2)).astype(np.float32)
        _splat_curve(main, pts, np.linspace(w0, w1, n).astype(np.float32))
        return pts

    mid = curve(base, np.array([0.5 * s, 0.55 * s]), np.array([0.5 * s, 0.99 * s]), s * 0.012, s * 0.0025, 24)
    laterals = []
    # the two strong veins from the base of a heart-shaped leaf
    for side in (-1, 1):
        pts = curve(base, base + np.array([side * 0.20 * s, 0.12 * s]), base + np.array([side * 0.33 * s, 0.50 * s]),
                    s * 0.0085, s * 0.0015, 22)
        laterals.append((pts, side))
        curve(base, base + np.array([side * 0.20 * s, -0.02 * s]), base + np.array([side * 0.40 * s, 0.06 * s]),
              s * 0.005, s * 0.001, 14)
    for k, v in enumerate(np.linspace(0.30, 0.80, 5)):
        for side in (-1, 1):
            vv = v + rng.uniform(-0.025, 0.025) + (0.02 if side > 0 else -0.02)
            p0 = np.array([0.5 * s, vv * s], np.float32)
            reach = 0.42 * (1.0 - 0.55 * (vv - 0.3) / 0.6)
            p2 = p0 + np.array([side * reach * s, (0.17 - 0.03 * k) * s])
            pts = curve(p0, p0 + np.array([side * 0.20 * s, 0.035 * s]), p2, s * 0.0058, s * 0.001, 18)
            laterals.append((pts, side))
    # secondary veins branching off the laterals toward the margin
    for pts, side in laterals:
        for i in range(3, len(pts) - 2, 3):
            p0 = pts[i]
            ang = rng.uniform(0.2, 0.9)
            d = np.array([side * np.cos(ang), np.sin(ang) * rng.choice([1.0, 0.4, -0.3])], np.float32)
            L = s * rng.uniform(0.05, 0.11)
            curve(p0, p0 + d * L * 0.5 + rng.normal(0, s * 0.008, 2), p0 + d * L, s * 0.0028, s * 0.0007, 8)
    return main


LEAF_BASE = 0.16


def leaf_maps(size=1024, seed=3, hue=0.0):
    """(albedo sRGB u8, normal u8, roughness u8). hue 0 = fresh green, 1 = old and yellowing."""
    main = leaf_veins(size, seed)
    f1, f2 = worley(size, size, 46, seed + 5)
    net = np.clip(1.0 - (f2 - f1) / 0.16, 0, 1)           # fine vein network
    f1b, f2b = worley(size, size, 15, seed + 9)
    net2 = np.clip(1.0 - (f2b - f1b) / 0.10, 0, 1)
    mott = fbm(size, size, 6, 5, seed + 1)
    fine = fbm(size, size, 120, 3, seed + 2)

    dark = col(50, 82, 26)
    light = col(84, 118, 38)
    base = mix(dark, light, np.clip((mott - 0.3) * 2.0, 0, 1)[..., None])
    base = base * (0.9 + 0.2 * fine)[..., None]
    base = mix(base, col(118, 148, 66), (net * 0.30 + net2 * 0.35)[..., None])
    base = mix(base, col(152, 172, 90), np.clip(main * 0.95, 0, 1)[..., None])

    # ageing: yellow patches, brown crisp edges and spots
    u = (np.arange(size) + 0.5) / size
    v = (np.arange(size) + 0.5) / size
    edge = np.clip((np.abs(u - 0.5)[None, :] - 0.24) * 4.5, 0, 1) * np.ones((size, 1))
    patch = fbm(size, size, 5, 4, seed + 31)
    yellow = np.clip((patch + 0.22 * edge - (0.84 - 0.46 * hue)) * 5.0, 0, 1)
    base = mix(base, col(184, 166, 48) * (0.9 + 0.2 * fine)[..., None], (yellow * (1 - 0.5 * main))[..., None])
    brown = np.clip((fbm(size, size, 9, 4, seed + 41) + 0.20 * edge - (0.90 - 0.26 * hue)) * 9.0, 0, 1)
    base = mix(base, col(112, 78, 34) * (0.8 + 0.4 * fine)[..., None], brown[..., None])
    s1, _ = worley(size, size, 23, seed + 51)
    spots = np.clip(1.0 - s1 / 0.13, 0, 1) * (fbm(size, size, 4, 3, seed + 52) > 0.55)
    base = mix(base, col(96, 70, 30), (spots * 0.8)[..., None])

    # relief: veins sunk into the upper face, the blade puckered between them
    pucker = 1.0 - np.clip(f1b * 1.3, 0, 1) ** 2
    height = (-main * 1.6 - net2 * 0.45 - net * 0.18 + pucker * 0.9 + fine * 0.28 + mott * 0.6).astype(np.float32)
    normal = normal_from_height(height, 3.6 * size / 1024)
    rough = 0.62 + 0.14 * fine - 0.08 * pucker + 0.2 * brown

    # where something has eaten: a few ragged holes with a dry rim
    rng = np.random.default_rng(seed + 61)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    ragged = (fbm(size, size, 40, 3, seed + 62) - 0.5) * size * 0.022
    alpha = np.ones((size, size), np.float32)
    for _ in range(int(6 + 16 * hue)):
        cx, cy = rng.uniform(0.12, 0.88, 2) * size
        r = size * rng.uniform(0.004, 0.015) * (1.0 + hue)
        d = np.hypot(xx - cx, (yy - cy) * rng.uniform(0.6, 1.6)) + ragged
        rim = np.clip(1.0 - np.abs(d - r) / (size * 0.006), 0, 1)
        base = mix(base, col(118, 92, 36), (rim * 0.85)[..., None])
        alpha[d < r] = 0.0
    albedo = np.concatenate([to_u8(base), to_u8(alpha[..., None])], -1)
    return albedo, normal, to_u8(np.repeat(rough[..., None], 3, -1))


def petal_maps(w=256, h=1024, seed=5):
    """Ray floret: u across (0..1), v from base to tip. White-ish where vertex colour decides the hue."""
    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h
    uu, vv = np.meshgrid(u, v)
    rng = np.random.default_rng(seed)
    warp = (fbm(h, w, 8, 3, seed + 1) - 0.5) * 0.05
    height = np.zeros((h, w), np.float32)
    lines = np.zeros((h, w), np.float32)
    for c in np.linspace(0.08, 0.92, 9):
        c2 = c + rng.uniform(-0.02, 0.02)
        d = np.abs(uu + warp - c2)
        strong = 1.6 if 0.25 < c < 0.75 and rng.random() < 0.6 else 1.0
        lines += np.exp(-(d / 0.012) ** 2) * strong
        height -= np.exp(-(d / 0.028) ** 2).astype(np.float32) * strong
    streak = smooth_noise(h, w, 40, 90, seed + 2) - 0.5
    mott = fbm(h, w, 10, 4, seed + 3)

    orange = col(233, 150, 0)
    yellow = col(248, 204, 0)
    pale = col(252, 224, 16)
    t = np.clip(vv / 0.45, 0, 1)
    base = mix(orange, yellow, (t * t * (3 - 2 * t))[..., None])
    base = mix(base, pale, np.clip((vv - 0.6) / 0.4, 0, 1)[..., None])
    base = base * (1.0 - 0.14 * np.clip(lines, 0, 1.3))[..., None]
    base = base * (0.93 + 0.14 * mott + 0.09 * streak)[..., None]
    base = mix(base, col(168, 122, 12), (np.clip((0.12 - vv) / 0.12, 0, 1) * 0.7)[..., None])
    height += (streak * 0.6 + mott * 0.4).astype(np.float32)
    return to_u8(base), normal_from_height(height.astype(np.float32), 1.5)


def stem_maps(size=512, seed=7):
    """Stem and bract skin: lengthwise ribs and pale hairs. u around, v along."""
    rng = np.random.default_rng(seed)
    ribs = smooth_noise(size, size, 3, 48, seed)
    mott = fbm(size, size, 6, 4, seed + 1)
    fine = fbm(size, size, 90, 3, seed + 2)
    base = mix(col(82, 112, 40), col(126, 150, 62), np.clip(ribs * 1.3 - 0.15, 0, 1)[..., None])
    base = base * (0.82 + 0.36 * mott)[..., None] * (0.9 + 0.2 * fine)[..., None]
    height = ribs * 1.6 + fine * 0.5
    hairs = np.zeros((size, size), np.float32)
    n = 2600
    xs, ys = rng.integers(0, size, n), rng.integers(0, size, n)
    ang = rng.uniform(-0.7, 0.7, n)
    for k in range(int(size * 0.018)):
        px = (xs + np.cos(ang) * k).astype(np.int64) % size
        py = (ys + np.sin(ang) * k).astype(np.int64) % size
        hairs[py, px] = np.maximum(hairs[py, px], 1.0 - k / (size * 0.022))
    base = mix(base, col(196, 208, 160), (hairs * 0.55)[..., None])
    height = height + hairs * 0.6
    return to_u8(base), normal_from_height(height.astype(np.float32), 1.6)


def soil_maps(size=2048, seed=9):
    """Dry tilled earth with clods, pebbles, straw and fallen scraps. Tiles. (albedo, normal, height)."""
    f1, f2 = worley(size, size, 34, seed)
    g1, g2 = worley(size, size, 110, seed + 1)
    rough = fbm(size, size, 7, 6, seed + 2, gain=0.6)
    fine = fbm(size, size, 256, 3, seed + 3)
    clod = np.clip(1.0 - f1 * 1.35, 0, 1) ** 0.7
    keep = np.clip((fbm(size, size, 11, 3, seed + 4) - 0.4) * 4, 0, 1)
    crumb = np.clip(1.0 - g1 * 1.5, 0, 1)
    height = clod * keep * 1.0 + crumb * 0.35 + rough * 1.4 + fine * 0.16
    tone = fbm(size, size, 5, 5, seed + 5)
    base = mix(col(94, 70, 48), col(150, 120, 86), np.clip((tone - 0.3) * 2.0, 0, 1)[..., None])
    base = base * (0.62 + 0.5 * np.clip(height / 2.2, 0, 1))[..., None] * (0.82 + 0.36 * fine)[..., None]
    crack = np.clip(1.0 - (f2 - f1) / 0.07, 0, 1) * (1 - keep)
    base *= (1 - 0.45 * crack)[..., None]
    height -= crack * 0.3
    p1, _ = worley(size, size, 80, seed + 6)
    stone = (p1 < 0.16) & (fbm(size, size, 23, 3, seed + 7) > 0.62)
    base[stone] = col(168, 154, 130) * (0.8 + 0.4 * fine[stone])[..., None]
    height[stone] += 0.45
    # straw and dry stalk bits
    rng = np.random.default_rng(seed + 8)
    straw = np.zeros((size, size), np.float32)
    for _ in range(900):
        p = rng.uniform(0, size, 2).astype(np.float32)
        a = rng.uniform(0, 6.283)
        L = rng.uniform(14, 90) * size / 2048
        q = p + np.array([np.cos(a), np.sin(a)], np.float32) * L
        _splat_curve(straw, np.stack([p, (p + q) * 0.5 + rng.normal(0, 4, 2), q]).astype(np.float32),
                     np.array([1.6, 2.4, 1.0], np.float32) * rng.uniform(0.7, 1.6) * size / 2048)
    base = mix(base, col(186, 160, 108) * (0.75 + 0.5 * fine)[..., None], np.clip(straw * 1.5, 0, 1)[..., None])
    height += straw * 0.35
    return to_u8(base), normal_from_height(height.astype(np.float32), 5.0 * size / 2048), height.astype(np.float32)
