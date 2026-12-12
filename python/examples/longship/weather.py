"""The sky: Poly Haven's overcast_soil_puresky (CC0), made the storm it nearly is: heavier where it is heavy, and open
only where the sun is, low over the sea."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # python/examples
import threepp as tp
from demo_common import read_radiance_hdr


def _noise(v, u, cells, seed):
    rng = np.random.default_rng(seed)
    cy, cx = cells
    g = rng.uniform(-1, 1, (cy + 1, cx)).astype(np.float32)
    y, x = v * cy, u * cx
    j, i = np.minimum(y.astype(int), cy - 1), x.astype(int) % cx
    fy, fx = y - j, x - np.floor(x)
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    k = (i + 1) % cx
    return (g[j, i] * (1 - fx) + g[j, k] * fx) * (1 - fy) + (g[j + 1, i] * (1 - fx) + g[j + 1, k] * fx) * fy


def sky(path, sun, size=4096):
    img = np.asarray(read_radiance_hdr(path), np.float32)[..., :3]
    h, w = img.shape[:2]
    # Twice the picture's own size, with cloud detail of a finer grain where there is cloud to have it.
    H, W = size // 2, size
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    v, u = (v + 0.5) / H, (u + 0.5) / W
    y, x = v * h - 0.5, u * w - 0.5
    j, i = np.clip(np.floor(y).astype(int), 0, h - 2), np.floor(x).astype(int)
    fy, fx = np.clip(y - j, 0, 1)[..., None], (x - i)[..., None]
    a, b = i % w, (i + 1) % w
    big = (img[j, a] * (1 - fx) + img[j, b] * fx) * (1 - fy) + (img[j + 1, a] * (1 - fx) + img[j + 1, b] * fx) * fy
    el = (0.5 - v) * math.pi
    az = (u - 0.5) * 2 * math.pi
    lum = big @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    mid = float(np.median(lum[: H // 2]))
    up = np.clip(el / 0.35, 0, 1)
    wx, wy = 0.004 * _noise(v, u, (40, 80), 1), 0.004 * _noise(v, u, (40, 80), 2)
    uu, vv = (u + wx) % 1.0, np.clip(v + wy, 0, 0.9999)
    fine = sum(g * _noise(vv, uu, (c, 2 * c), 10 + k) for k, (c, g) in enumerate(((90, 0.5), (190, 0.32), (400, 0.2), (800, 0.12))))
    # Contrast about the middle, so that the thick cloud goes dark and the thin stays.
    deep = mid * (lum / mid) ** 1.75 * (1 + 0.10 * fine * up)
    off = np.arctan2(np.sin(az - sun), np.cos(az - sun))
    gap = np.exp(-(off / 0.85) ** 2) * np.exp(-((el - 0.10) / 0.16) ** 2)
    far = 0.5 - 0.5 * np.cos(off)                            # 0 toward the sun, 1 away from it
    gain = (0.80 - 0.26 * far) * (1 + 0.95 * gap)
    out = big * (deep / np.maximum(lum, 1e-4) * gain)[..., None]
    cold = np.array([0.965, 0.99, 1.03], np.float32)
    warm = np.array([1.09, 0.99, 0.84], np.float32)
    out *= cold + (warm - cold) * np.clip(gap * 1.1, 0, 1)[..., None]
    # Under the horizon: the sea's own dark, which is what would be there.
    below = np.clip(-el / 0.06, 0, 1)[..., None]
    level = out[H // 2 - 6:H // 2 - 1].mean(0, keepdims=True)
    out = out * (1 - below) + level * np.array([0.30, 0.33, 0.35], np.float32) * below
    rgba = np.concatenate([out, np.ones((H, W, 1), np.float32)], -1).astype(np.float32)
    return tp.float_texture(rgba[::-1].copy())
