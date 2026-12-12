"""Her materials: tarred oak and pine (Poly Haven's rough_wood, CC0), iron (rust_coarse_01, CC0), and what is drawn
here: the woollen sail, the shields' paint, rope and cloth."""
import os

import numpy as np

import threepp as tp
from threepp.utils import fetch_file

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
_TEX = "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/{0}/{0}_{1}_2k.jpg"


def haven(name, kind):
    path = fetch_file(_TEX.format(name, kind), os.path.join(ASSETS, name))
    t = tp.TextureLoader().load(path, tp.ColorSpace.SRGB) if kind == "diff" else tp.TextureLoader().load(path)
    t.wrap_s = t.wrap_t = tp.TextureWrapping.Repeat
    t.anisotropy = 16
    return t


def noise(shape, cells, seed, octaves=5, gain=0.55):
    """Tiling value noise, -1..1: `cells` (rows, columns) of the first octave over the picture."""
    rng = np.random.default_rng(seed)
    out, amp, total = np.zeros(shape, np.float32), 1.0, 0.0
    for o in range(octaves):
        cy, cx = cells[0] << o, cells[1] << o
        if cy > shape[0] or cx > shape[1]:
            break
        g = rng.uniform(-1, 1, (cy, cx)).astype(np.float32)
        y, x = np.arange(shape[0]) * cy / shape[0], np.arange(shape[1]) * cx / shape[1]
        iy, ix = y.astype(int), x.astype(int)
        fy, fx = y - iy, x - ix
        fy, fx = (fy * fy * (3 - 2 * fy))[:, None].astype(np.float32), (fx * fx * (3 - 2 * fx))[None].astype(np.float32)
        a, b = g[iy][:, ix], g[iy][:, (ix + 1) % cx]
        c, d = g[(iy + 1) % cy][:, ix], g[(iy + 1) % cy][:, (ix + 1) % cx]
        out += amp * ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)
        total += amp
        amp *= gain
    return out / total


def to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def texture(img, srgb=True, repeat=True):
    t = tp.data_texture((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), srgb)
    if repeat:
        t.wrap_s = t.wrap_t = tp.TextureWrapping.Repeat
    t.generate_mipmaps = True
    t.min_filter = tp.Filter.LinearMipmapLinear
    t.mag_filter = tp.Filter.Linear
    t.anisotropy = 16
    return t


def bumps(h, strength):
    """A height picture as an OpenGL normal map (rows run up)."""
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strength
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * strength
    n = np.stack([-dx, -dy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


def wood(colour, rough, normal=1.0, wet=None):
    m = tp.MeshPhysicalMaterial()
    m.map, m.normal_map, m.roughness_map = haven("rough_wood", "diff"), haven("rough_wood", "nor_gl"), haven("rough_wood", "arm")
    m.color = tp.Color(*colour)
    m.roughness = rough
    m.normal_scale = tp.Vector2(normal, normal)
    m.vertex_colors = True
    if wet:                                # a film of sea water over the tar
        m.clearcoat, m.clearcoat_roughness = wet
    return m


def iron():
    m = tp.MeshStandardMaterial()
    m.map, m.normal_map, m.roughness_map = haven("rust_coarse_01", "diff"), haven("rust_coarse_01", "nor_gl"), haven("rust_coarse_01", "arm")
    m.color = tp.Color(0.42, 0.36, 0.34)
    m.roughness, m.metalness = 0.75, 0.55
    m.vertex_colors = True
    return m


def rope(colour=(0.34, 0.27, 0.19)):
    n = 128
    y, x = np.mgrid[0:n, 0:n] / n
    s = (x * 1.0 + y * 2.0) % 1.0                       # strands laid round it
    round_ = np.sqrt(np.clip(1 - (2 * ((s * 3) % 1) - 1) ** 2, 0, 1))
    yarn = 0.5 + 0.5 * np.sin(2 * np.pi * (x * 9 - y * 5))
    h = round_ + 0.10 * yarn + 0.10 * noise((n, n), (16, 16), 3, 3)
    tone = (0.45 + 0.55 * round_) * (0.86 + 0.14 * yarn) * (1 + 0.22 * noise((n, n), (8, 8), 4, 4))
    m = tp.MeshStandardMaterial()
    m.map = texture(to_srgb(tone[..., None] * np.array(colour)))
    m.normal_map = texture(bumps(h, 1.6), srgb=False)
    m.roughness = 0.82
    m.vertex_colors = True
    return m


def sail(stripes=9):
    """Wool, woven in long narrow cloths sewn side by side, every other one dyed with madder: faded, stained, wet below."""
    H, W = 1536, 2048
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    v, u = (v + 0.5) / H, (u + 0.5) / W                  # v = 0 at the foot
    k = np.floor(u * stripes).astype(int)
    f = (u * stripes) % 1
    red = (k % 2 == 0)
    rng = np.random.default_rng(5)
    each = rng.uniform(0.86, 1.10, stripes)[np.minimum(k, stripes - 1)]
    madder, wool = np.array([0.175, 0.030, 0.024]), np.array([0.400, 0.350, 0.275])
    c = np.where(red[..., None], madder, wool) * each[..., None]
    fade = noise((H, W), (3, 4), 1, 6)
    run = noise((H, W), (2, 64), 2, 5)                   # rain and salt running down it
    c = c * (1 + 0.16 * fade + 0.12 * run)[..., None]
    c = c + (np.array([0.36, 0.32, 0.26]) - c) * (0.22 * np.clip(noise((H, W), (4, 12), 8, 6) + 0.15, 0, 1))[..., None] * 1.0
    soak = np.clip(0.30 - v + 0.10 * noise((H, W), (4, 10), 3, 5), 0, 0.30) / 0.30   # wet toward the foot
    c = c * (1 - 0.46 * soak)[..., None]
    seam = np.exp(-((np.minimum(f, 1 - f)) / 0.018) ** 2)
    c = c * (1 - 0.38 * seam)[..., None]
    weave = 0.5 + 0.25 * np.sin(u * W * np.pi * 0.5) + 0.25 * np.sin(v * H * np.pi * 0.5)
    c = c * (0.94 + 0.10 * weave)[..., None]
    h = 0.7 * seam + 0.10 * noise((H, W), (96, 128), 9, 3)
    # Reef bands: a doubled strip of cloth across it, with its points.
    for band in (0.36, 0.64):
        b = np.exp(-((v - band) / 0.010) ** 4)
        c = c * (1 - 0.20 * b)[..., None]
        h += 0.5 * b
        pt = np.exp(-((((u * stripes * 2) % 1) - 0.5) / 0.035) ** 2) * ((v < band) & (v > band - 0.055))
        c = c * (1 - 0.55 * pt)[..., None] + (np.array([0.30, 0.25, 0.18]) * 0.6) * (0.55 * pt)[..., None]
        h += 1.2 * pt
    rough = 0.92 - 0.34 * soak
    return texture(to_srgb(c), repeat=False), texture(bumps(h, 1.1), srgb=False, repeat=False), \
        texture(np.stack([np.ones_like(v), rough, np.zeros_like(v)], -1), srgb=False, repeat=False)


def shield(kind):
    """Lime boards across, painted, hide-edged: yellow, or black, knocked about and wet."""
    n = 512
    y, x = np.mgrid[0:n, 0:n] / n * 2 - 1
    r = np.hypot(x, y)
    boards = (x + 1) * 3.5
    edge = np.minimum(boards % 1, 1 - boards % 1)
    tone = np.random.default_rng(40 + kind).uniform(0.82, 1.1, 8)[np.clip(boards.astype(int), 0, 7)]
    paint = np.array([[0.270, 0.165, 0.045], [0.026, 0.025, 0.025]][kind])
    bare = np.array([0.150, 0.110, 0.074])
    grain = noise((n, n), (4, 96), 11 + kind, 4)
    worn = np.clip((noise((n, n), (5, 9), 21 + kind, 6) + 0.35 * grain + 0.55 * np.clip(r - 0.55, 0, 1) - 0.20) * 4, 0, 1)
    c = (paint * (1 - worn[..., None]) + bare * worn[..., None]) * (tone * (1 + 0.15 * grain))[..., None]
    c = c * (1 - 0.65 * np.exp(-(edge / 0.028) ** 2))[..., None]
    rim = np.clip((r - 0.915) / 0.02, 0, 1)[..., None]
    c = c * (1 - rim) + np.array([0.115, 0.075, 0.048]) * (0.8 + 0.4 * noise((n, n), (24, 24), 5, 3))[..., None] * rim
    cuts = np.exp(-((y - 0.35 * x - 0.21) / 0.006) ** 2) * (x > 0.1) * (x < 0.75) + np.exp(-((y + 0.9 * x + 0.35) / 0.006) ** 2) * (x < -0.15) * (x > -0.6)
    c = c * (1 - 0.6 * np.clip(cuts, 0, 1))[..., None]
    h = -0.8 * np.exp(-(edge / 0.03) ** 2) + 0.9 * rim[..., 0] + 0.10 * grain - 0.7 * np.clip(cuts, 0, 1) + 0.12 * worn
    rough = np.clip(0.46 + 0.28 * worn + 0.1 * grain, 0.2, 1)
    m = tp.MeshPhysicalMaterial()
    m.map = texture(to_srgb(c), repeat=False)
    m.normal_map = texture(bumps(h, 2.2), srgb=False, repeat=False)
    m.roughness_map = texture(np.stack([np.ones_like(r), rough, np.zeros_like(r)], -1), srgb=False, repeat=False)
    m.clearcoat, m.clearcoat_roughness = 0.35, 0.25
    return m


def cloak(colour):
    n = 256
    h = noise((n, n), (48, 48), 31, 3) + 0.5 * noise((n, n), (6, 6), 32, 3)
    m = tp.MeshStandardMaterial()
    m.color = tp.Color(*colour)
    m.normal_map = texture(bumps(h, 1.4), srgb=False)
    m.roughness = 0.86
    m.vertex_colors = True
    return m
