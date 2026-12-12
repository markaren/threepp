"""The feather atlas (painted here) and the card geometry that carries it.

Tiles are laid side by side, row 0 is the quill, the last row the tip. The colour of a
feather comes from its vertex colour; the tile only shades it (pale margin, dark shaft).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from geo import Builder, linear_to_srgb, norm, smoothstep

TW, TH = 256, 1024
KINDS = ("primary", "secondary", "tail", "covert", "contour", "contour2", "hackle", "fluff")
TILE = {k: i for i, k in enumerate(KINDS)}

# aspect: length over full tile width (sets the barb angle); barbs: count down the shaft
SPEC = dict(
    primary=dict(aspect=7.5, barbs=210, rag=0.05, split=0.035, shaft=0.050),
    secondary=dict(aspect=5.0, barbs=170, rag=0.06, split=0.040, shaft=0.045),
    tail=dict(aspect=5.0, barbs=150, rag=0.05, split=0.030, shaft=0.040),
    covert=dict(aspect=2.6, barbs=90, rag=0.13, split=0.070, shaft=0.050),
    contour=dict(aspect=2.8, barbs=64, rag=0.26, split=0.16, shaft=0.045),
    contour2=dict(aspect=2.8, barbs=58, rag=0.32, split=0.20, shaft=0.040),
    hackle=dict(aspect=4.5, barbs=52, rag=0.44, split=0.22, shaft=0.070),
    fluff=dict(aspect=2.4, barbs=46, rag=0.45, split=0.30, shaft=0.030),
)


def _tip(u, start, power=2.0):
    """1 up to `start`, then a rounded closing to 0 at u = 1."""
    t = np.clip((u - start) / (1 - start), 0, 1)
    return np.sqrt(np.clip(1 - t ** power, 0, 1))


def _outline(kind, u):
    """Rachis position and the two half widths, in tile units (-1..1)."""
    z = np.zeros_like(u)
    base = smoothstep(0.03, 0.22, u)
    if kind == "primary":
        r = -0.16 + 0.05 * u
        notch = smoothstep(0.52, 0.70, u)  # the vanes narrow into the "finger"
        left = (0.46 - 0.20 * notch) * base * _tip(u, 0.84, 1.8)
        right = (0.98 - 0.38 * notch) * base * _tip(u, 0.84, 1.8)
    elif kind == "secondary":
        r = -0.10 + 0.04 * u
        left = 0.74 * base * _tip(u, 0.84, 2.4)
        right = 0.98 * base * _tip(u, 0.86, 2.4)
    elif kind == "tail":
        r = z + 0.0
        left = 0.92 * base * _tip(u, 0.72, 1.7)
        right = 0.92 * base * _tip(u, 0.72, 1.7)
    elif kind == "covert":
        r = z + 0.02
        left = (0.45 + 0.50 * smoothstep(0.0, 0.5, u)) * smoothstep(0.02, 0.18, u) * _tip(u, 0.66, 2.0)
        right = left.copy()
    elif kind in ("contour", "contour2"):
        r = z + (0.03 if kind == "contour" else -0.04)
        left = (0.55 + 0.42 * smoothstep(0.05, 0.5, u)) * smoothstep(0.0, 0.12, u) * _tip(u, 0.50, 1.7)
        right = left.copy()
    elif kind == "hackle":
        r = z + 0.0
        left = 0.92 * smoothstep(0.0, 0.2, u) * np.clip(1 - np.clip((u - 0.3) / 0.7, 0, 1) ** 1.5, 0, 1)
        right = left.copy()
    else:  # fluff
        r = z + 0.0
        left = 0.95 * smoothstep(0.0, 0.15, u) * _tip(u, 0.40, 1.4)
        right = left.copy()
    return r, left, right


def paint_tile(kind, seed):
    """-> (linear multiplier rgb, alpha, height)."""
    rng = np.random.default_rng(seed)
    s = SPEC[kind]
    u = (np.arange(TH) + 0.5) / TH
    x = (np.arange(TW) + 0.5) / TW * 2 - 1
    U, X = np.meshgrid(u, x, indexing="ij")
    r, left, right = _outline(kind, u)
    side = X - r[:, None]
    d = np.abs(side)
    width = np.where(side < 0, left[:, None], right[:, None])

    slope = 1.0 / (2 * s["aspect"] * 0.62)  # barbs leave the shaft at about 35 degrees
    b = U - d * slope * (0.75 + 0.45 * d)
    nb = s["barbs"]
    bi = (b + 1.0) * nb
    k = np.floor(bi).astype(np.int64) + np.where(side < 0, 0, 4096)
    table = lambda: rng.random(16384)
    tone_t = gaussian_filter1d(table() * 2 - 1, 0.6)
    edge_t = gaussian_filter1d(table() * 2 - 1, 1.2) * 1.8
    split_t = table()
    split_from = table()
    k = k % 16384
    frac = bi - np.floor(bi)

    edge = width * (1 + s["rag"] * np.clip(edge_t[k], -1, 1))
    px = 2.0 / TW
    alpha = smoothstep(-px * 1.4, px * 1.4, edge - d)
    gap = (split_t[k] < s["split"]) & (d > width * (0.25 + 0.5 * split_from[k])) & (frac < 0.62)
    alpha = np.where(gap, 0.0, alpha)
    # barbs fray apart toward the outline on the soft feathers
    if kind in ("contour", "contour2", "fluff", "hackle"):
        fray = smoothstep(0.45, 1.0, d / np.maximum(edge, 1e-3))
        fray = np.maximum(fray, 1 - smoothstep(0.05, 0.30, U))
        alpha = alpha * (1 - fray * smoothstep(0.55, 0.9, np.abs(frac - 0.5) * 2))

    m = np.ones((TH, TW))
    m *= 1 + 0.10 * tone_t[k] + 0.05 * (np.abs(frac - 0.5) < 0.2)
    rel = np.clip(d / np.maximum(width, 1e-3), 0, 1.3)
    tint = np.ones((TH, TW, 3))
    shaft_tone = 0.55
    if kind in ("primary", "secondary"):
        m *= 1.0 - 0.18 * smoothstep(0.55, 1.0, U)
        m *= 1.0 + 0.22 * smoothstep(0.65, 1.0, rel) * (side > 0)  # a worn, paler trailing edge
        if kind == "secondary":
            m *= 1.0 + 0.55 * smoothstep(0.93, 0.995, U)
        shaft_tone = np.where(U < 0.55, 2.3, 2.3 - 1.7 * smoothstep(0.55, 0.9, U))
    elif kind == "tail":
        base_stain = (1 - smoothstep(0.34, 0.50, U + 0.08 * tone_t[k]))
        m *= 1 - 0.93 * base_stain
        tint[..., 1] *= 1 - 0.14 * base_stain
        tint[..., 2] *= 1 - 0.30 * base_stain
        # each blade shades off toward its edges, so a closed tail still shows its feathers
        m *= 1 - 0.26 * smoothstep(0.55, 1.0, rel)
        shaft_tone = 0.60
    elif kind == "covert":
        margin = np.maximum(smoothstep(0.55, 0.92, rel), smoothstep(0.74, 0.93, U))
        m *= 0.44 + 0.62 * margin
        m *= 1 - 0.25 * (1 - smoothstep(0.15, 0.55, U))
        tint[..., 2] *= 1 - 0.08 * margin
        shaft_tone = 0.22
    elif kind in ("contour", "contour2"):
        margin = np.maximum(smoothstep(0.40, 0.95, rel), smoothstep(0.78, 0.96, U))
        m *= 0.52 + 0.52 * margin
        m *= 0.55 + 0.45 * smoothstep(0.1, 0.45, U)
        shaft_tone = 0.40 if kind == "contour" else 1.35
    elif kind == "hackle":
        m *= 0.76 + 0.26 * smoothstep(0.15, 0.7, rel)
        m *= 0.42 + 0.58 * smoothstep(0.10, 0.88, U)  # dark at the root, bleached at the tip
        shaft_tone = 0.50
    else:
        m *= 0.7 + 0.3 * smoothstep(0.1, 0.8, U)
        shaft_tone = 0.8

    shaft_w = s["shaft"] * (1 - 0.86 * U)
    shaft = smoothstep(px, -px, d - shaft_w) * (U < 0.96)
    m = m * (1 - shaft) + shaft_tone * shaft
    alpha = np.maximum(alpha, shaft * smoothstep(0.0, 0.03, U))

    height = (1 - np.abs(frac * 2 - 1)) * 0.55 * smoothstep(0.0, 0.05, d - shaft_w)
    height += 2.2 * np.exp(-(d / np.maximum(shaft_w * 1.2, 0.012)) ** 2) * (1 - 0.7 * U)
    rgb = np.clip(m[..., None] * tint, 0, 1)
    return rgb, alpha, height


def atlas():
    """-> (RGBA uint8 albedo, RGBA uint8 normal map), both TH x (TW * 8)."""
    albedo = np.zeros((TH, TW * len(KINDS), 4), np.uint8)
    normal = np.zeros((TH, TW * len(KINDS), 4), np.uint8)
    for i, kind in enumerate(KINDS):
        rgb, alpha, height = paint_tile(kind, 100 + i)
        sl = slice(i * TW, (i + 1) * TW)
        albedo[:, sl, :3] = (linear_to_srgb(rgb) * 255 + 0.5).astype(np.uint8)
        albedo[:, sl, 3] = (np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)
        gy, gx = np.gradient(height)
        n = norm(np.stack([-gx * 1.6, -gy * 1.6, np.ones_like(gx)], -1))
        normal[:, sl, :3] = ((n * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8)
        normal[:, sl, 3] = 255
    return albedo, normal


def tile_uv(kind, n_along, v):
    """UVs of a card with n_along rows and columns at v in [-1, 1]."""
    i = TILE[kind]
    uu = (i + 0.015 + 0.97 * (v + 1) / 2) / len(KINDS)
    vv = np.linspace(0.002, 0.998, n_along)
    return np.stack(np.broadcast_arrays(uu[None, :], vv[:, None]), -1)


def card(builder: Builder, spine, normal, half_width, kind, color, camber=0.28, nv=5, roll=0.0):
    """One feather: spine (k, 3) quill to tip, normal (k, 3) of its upper side."""
    spine = np.asarray(spine, float)
    k = len(spine)
    t = norm(np.gradient(spine, axis=0))
    normal = norm(np.asarray(normal, float) - t * np.sum(normal * t, -1, keepdims=True))
    side = norm(np.cross(t, normal))
    if roll:
        c, s = np.cos(roll), np.sin(roll)
        side, normal = side * c + normal * s, normal * c - side * s
    v = np.linspace(-1, 1, nv)
    hw = np.broadcast_to(np.asarray(half_width, float), k)
    P = (spine[:, None, :] + side[:, None, :] * (v[None, :] * hw[:, None])[..., None]
         - normal[:, None, :] * (camber * hw[:, None] * v[None, :] ** 2)[..., None])
    color = np.asarray(color, float)
    if color.ndim == 2:
        color = color[:, None, :]
    builder.grid(P, tile_uv(kind, k, v), color, outward=np.repeat(normal[:, None, :], nv, 1))
