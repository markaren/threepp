"""A summer sky with fair-weather cumulus and a far blue ridge, as a linear HDR equirect. numpy only."""

import numpy as np

_GRID = np.random.default_rng(21).random((512, 512)).astype(np.float32)


def vnoise(x, y):
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    x0 %= 512
    y0 %= 512
    x1, y1 = (x0 + 1) % 512, (y0 + 1) % 512
    a = _GRID[y0, x0] * (1 - fx) + _GRID[y0, x1] * fx
    b = _GRID[y1, x0] * (1 - fx) + _GRID[y1, x1] * fx
    return a * (1 - fy) + b * fy


def fbm(x, y, octaves, gain=0.55):
    out = np.zeros(x.shape, np.float32)
    amp, total, f = 1.0, 0.0, 1.0
    for o in range(octaves):
        out += amp * vnoise(x * f + 37.1 * o, y * f + 11.7 * o)
        total += amp
        amp *= gain
        f *= 2.03
    return out / total


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


ZENITH = np.array([0.055, 0.155, 0.47], np.float32)
MID = np.array([0.17, 0.35, 0.72], np.float32)
HORIZON = np.array([0.50, 0.63, 0.80], np.float32)


def clouds(dx, dy, dz, sun):
    """(coverage, lit colour) of the cloud deck seen along the directions."""
    k = 1.0 / (dy + 0.10)
    px, pz = dx * k * 2.1, dz * k * 2.1
    wx = fbm(px * 1.7 + 5.0, pz * 1.7, 4) - 0.5
    wz = fbm(px * 1.7, pz * 1.7 + 9.0, 4) - 0.5

    def density(ox, oz):
        x, z = px + ox + wx * 0.9, pz + oz + wz * 0.9
        clump = smooth(0.40, 0.66, fbm(x * 0.55 + 3.0, z * 0.55 + 8.0, 3))
        return clump * 0.55 + fbm(x * 1.35, z * 1.35, 7, 0.58) - 0.74

    d = density(0.0, 0.0)
    cover = smooth(0.0, 0.20, d)
    s = np.array([sun[0], sun[2]], np.float32)
    s /= np.linalg.norm(s)
    toward = density(s[0] * 0.20, s[1] * 0.20)
    lit = np.clip(0.62 + (d - toward) * 3.4, 0, 1)
    thick = smooth(0.06, 0.34, d)
    lit = np.clip(lit - thick * 0.28, 0, 1)
    shade = np.array([0.36, 0.43, 0.56], np.float32)
    white = np.array([1.12, 1.06, 0.98], np.float32)
    colour = shade + (white - shade) * lit[..., None]
    # thin edges take the sky's blue
    colour = colour * (0.82 + 0.18 * smooth(0.0, 0.14, d))[..., None]
    return cover, colour


def sky_image(sun, width=4096, height=2048):
    """Row 0 is the nadir, as tp.float_texture wants it."""
    img = np.zeros((height, width, 3), np.float32)
    el = ((np.arange(height) + 0.5) / height - 0.5) * np.pi
    az = ((np.arange(width) + 0.5) / width - 0.5) * 2 * np.pi
    first = height // 2 - 8
    for r0 in range(first, height, 256):
        e = el[r0:r0 + 256].astype(np.float32)
        ee, aa = np.meshgrid(e, az.astype(np.float32), indexing="ij")
        dx, dy, dz = np.cos(ee) * np.cos(aa), np.sin(ee), np.cos(ee) * np.sin(aa)
        up = np.clip(dy, 0, 1)[..., None]
        col = np.where(up < 0.2, HORIZON + (MID - HORIZON) * smooth(0.0, 0.2, up),
                       MID + (ZENITH - MID) * smooth(0.2, 0.95, up))
        cos_sun = np.clip(dx * sun[0] + dy * sun[1] + dz * sun[2], -1, 1)
        col = col + np.array([1.0, 0.82, 0.55], np.float32) * (0.22 * np.clip(cos_sun, 0, 1) ** 8)[..., None]
        cover, ccol = clouds(dx, np.maximum(dy, 0.0), dz, sun)
        haze = smooth(0.0, 0.14, dy)
        ccol = HORIZON * 1.12 + (ccol - HORIZON * 1.12) * (0.35 + 0.65 * haze)[..., None]
        col = col + (ccol - col) * (cover * (0.25 + 0.75 * smooth(0.004, 0.07, dy)))[..., None]
        # two far ridges, faded by the air between
        for base, rough, colour, seed in ((0.020, 0.030, (0.34, 0.45, 0.62), 3.0),
                                           (0.009, 0.016, (0.27, 0.36, 0.48), 17.0)):
            top = base + rough * (fbm(np.cos(aa) * 4 + seed, np.sin(aa) * 4 + seed, 6) - 0.45)
            k = smooth(-0.0012, 0.0012, top - dy)[..., None]
            tex = (0.93 + 0.14 * fbm(aa * 180, dy * 500, 3))[..., None]
            col = col + (np.array(colour, np.float32) * tex - col) * k
        col = np.where((dy < -0.035)[..., None], np.array([0.12, 0.13, 0.07], np.float32), col)
        img[r0:r0 + 256] = col
    img[:first] = np.array([0.12, 0.10, 0.06], np.float32)
    return img.astype(np.float16)
