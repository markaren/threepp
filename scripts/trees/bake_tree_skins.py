"""Tree skins from scans and photographs, for threepp::vegetation::loadTreeSkin.

    python bake_tree_skins.py SOURCES OUT [--only oak,spruce,birch,pine]

Per species, in OUT: <name>_leaf.png (4 x 4 cells, sRGB + coverage), <name>_leaf_n.png (its normals, +y up),
<name>_bark.png and <name>_bark_n.png (one tile, 0.5 x 1 m, v up the trunk). Every cell has the stalk at its bottom
edge and the tip on top, as TreeGenerator lays the leaves out (LeafStyle::Blade, Tuft and Frond).

  oak     leaves: the six of ambientCG LeafSet016;  bark: Poly Haven jolcham_oak_bark_01
  spruce  shoots and bark: Poly Haven fir_tree_01
  pine    needles: Poly Haven pine_tree_01, set round a stem;  bark: Poly Haven pine_bark
  birch   leaves cut out of a photographed sprig, bark from a photographed trunk, both Wikimedia Commons:
          "Leaf leaves branch birch alpha.jpg" (public domain), "Birch trunk with bark in Norrkila.jpg" (CC0)

All of them CC0 or public domain. SOURCES holds one folder per source, named as above (the photographs in birch_sprig/
and birch_bark/); a Poly Haven model folder holds its .gltf, .bin and textures/.

The fir's scan has every needle as a polygon, so its cells are pictures of real branch tips: the point of the
foliage furthest out in a band of height and azimuth, and the wood behind it, drawn from above with depth.
"""
import argparse
import glob
import json
import math
import os

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

CELLS, PX = 4, 256                  # cells a side, pixels a cell
BARK = (512, 1024)
Image.MAX_IMAGE_PIXELS = None


def linear(a): return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
def srgb(a): return np.where(a <= 0.0031308, a * 12.92, 1.055 * np.clip(a, 1e-9, None) ** (1 / 2.4) - 0.055)
def to8(a): return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def find(*pattern):
    hits = sorted(glob.glob(os.path.join(*pattern)))
    if not hits: raise SystemExit("no file matches " + os.path.join(*pattern))
    return hits[0]


def load(path): return np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0


def spread(values, alpha, solid=0.5):
    """The values of the solid texels carried out under the cut-away ones, so no background bleeds into the mips."""
    idx = ndi.distance_transform_edt(~(alpha > solid), return_distances=False, return_indices=True)
    return values[idx[0], idx[1]]


def write_leaf(out, name, cells, mean, saturation=1.0, opaque=False):
    """The atlas of `cells` (linear colour, alpha, normal), its mean leaf colour brought to `mean` (linear)."""
    n = CELLS * PX
    colour, alpha, normal = np.zeros((n, n, 3), np.float32), np.zeros((n, n), np.float32), np.zeros((n, n, 3), np.float32)
    for i in range(CELLS * CELLS):
        rgb, a, nrm = cells[i % len(cells)]
        at = np.s_[(CELLS - 1 - i // CELLS) * PX:(CELLS - i // CELLS) * PX, i % CELLS * PX:(i % CELLS + 1) * PX]
        colour[at], alpha[at] = spread(rgb, a), a
        normal[at] = spread(nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-5), a)
    grey = colour.mean(-1, keepdims=True)
    colour = grey + (colour - grey) * saturation
    colour *= np.asarray(mean) / colour[alpha > 0.5].mean(0)
    if opaque: alpha[:] = 1
    Image.fromarray(to8(np.dstack([srgb(np.clip(colour, 0, 1)), alpha])), "RGBA").save(os.path.join(out, name + "_leaf.png"))
    Image.fromarray(to8(normal * 0.5 + 0.5)).save(os.path.join(out, name + "_leaf_n.png"))


def write_bark(out, name, image, mean, relief):
    rgb = np.asarray(Image.fromarray(to8(image)).resize(BARK, Image.LANCZOS), np.float32) / 255
    h = ndi.gaussian_filter(rgb.mean(2), 1.2)
    h -= ndi.gaussian_filter(h, 40, mode="wrap")
    n = np.dstack([-ndi.sobel(h, 1, mode="wrap") * relief, ndi.sobel(h, 0, mode="wrap") * relief, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    colour = linear(rgb)
    colour *= np.asarray(mean) / colour.reshape(-1, 3).mean(0)
    Image.fromarray(to8(srgb(np.clip(colour, 0, 1)))).save(os.path.join(out, name + "_bark.png"))
    Image.fromarray(to8(n * 0.5 + 0.5)).save(os.path.join(out, name + "_bark_n.png"))


def oak(src, out):
    d = os.path.join(src, "LeafSet016")
    colour, opacity, normal = (load(find(d, f"*_{k}.jpg")) for k in ("Color", "Opacity", "NormalGL"))
    colour, opacity, normal = linear(colour), opacity[..., 0], normal * 2 - 1
    lab, _ = ndi.label(opacity > 0.5)
    cells = []
    for i, box in sorted(enumerate(ndi.find_objects(lab)), key=lambda q: -(lab[q[1]] == q[0] + 1).sum())[:6]:
        a = ndi.gaussian_filter(ndi.binary_erosion(lab == i + 1, iterations=3)[box].astype(np.float32), 0.8)
        h, w = a.shape
        s = max(h, w) + 16
        def square(q, fill):
            pad = ((s - h - 4, 4), ((s - w) // 2, s - w - (s - w) // 2))
            return np.asarray(Image.fromarray(np.pad(q.astype(np.float32), pad, constant_values=fill)).resize((PX, PX), Image.BOX))
        c = spread(colour[box], a)
        cells.append((np.dstack([square(c[..., k], c[..., k].mean()) for k in range(3)]), square(a, 0),
                      np.dstack([square(normal[box][..., k], float(k == 2)) for k in range(3)])))
    write_leaf(out, "oak", cells, (0.068, 0.108, 0.026))
    write_bark(out, "oak", load(find(src, "jolcham_oak_bark_01", "*diff*")), (0.105, 0.088, 0.062), 5)


def tufts(leaves, count=CELLS * CELLS):
    """One short shoot per cell with eight to ten of `leaves` alternating off it, small in the cell and apart, each
    turned its own way and shading the ones behind it."""
    # Whole, single leaves only, a little inside their outline: the photograph's white shines through at the very edge.
    whole = []
    for c, a, nrm in leaves:
        lab, _ = ndi.label(a > 0.5)
        size = np.bincount(lab.ravel())
        size[0] = 0
        body = ndi.binary_fill_holes(lab == size.argmax())
        hull = ndi.binary_closing(np.pad(body, 60), iterations=45)[60:-60, 60:-60]
        if body.mean() < 0.42 or body.sum() / hull.sum() < 0.93: continue
        inner = ndi.binary_erosion(body, iterations=5)
        whole.append((spread(c, inner), ndi.gaussian_filter(inner.astype(np.float32), 1.0), nrm))
    cells = []
    v, u = np.mgrid[0:PX, 0:PX] / (PX - 1.0)
    v = 1 - v
    for i in range(count):
        rng = np.random.default_rng(500 + i)
        rgb, cover, normal = np.zeros((PX, PX, 3), np.float32), np.zeros((PX, PX), np.float32), np.zeros((PX, PX, 3), np.float32)
        normal[..., 2] = 1
        n, bow = int(rng.integers(8, 11)), rng.uniform(-0.10, 0.10)
        def shoot(t): return 0.5 + bow * np.sin(2.6 * t), 0.80 * t
        along = np.clip(v / 0.80, 0, 1)
        twig = np.clip((0.0055 - 0.002 * along - np.hypot(u - shoot(along)[0], v - shoot(along)[1])) * PX + 0.5, 0, 1)
        rgb += np.float32([0.055, 0.035, 0.018]) * twig[..., None]
        cover = np.maximum(cover, twig)
        for j in rng.permutation(n):
            foot = np.array(shoot((j + rng.uniform(0.1, 0.9)) / n))
            lean = (0.2 if j == n - 1 else 1 if j % 2 else -1) * rng.uniform(0.45, 1.25)
            d = np.array([math.sin(lean), math.cos(lean)])
            stalk, length = rng.uniform(0.05, 0.10), rng.uniform(0.26, 0.35)
            turned = rng.uniform(0.45, 1.0)                     # seen from the side, narrower
            base = foot + d * stalk
            base[1] = min(base[1], 0.97 - d[1] * length)
            t = np.clip(((u - foot[0]) * d[0] + (v - foot[1]) * d[1]) / stalk, 0, 1)
            near = np.hypot(u - foot[0] - d[0] * stalk * t, v - foot[1] - d[1] * stalk * t)
            stem = np.clip((0.0045 - near) * PX + 0.5, 0, 1)
            rgb = rgb * (1 - stem[..., None]) + np.float32([0.10, 0.11, 0.04]) * stem[..., None]
            cover = np.maximum(cover, stem)
            # cell -> leaf: s along it from the stalk, w across it
            s = ((u - base[0]) * d[0] + (v - base[1]) * d[1]) / length
            w = (-(u - base[0]) * d[1] + (v - base[1]) * d[0]) / (length * 0.84 * turned)
            c, a, nrm = whole[int(rng.integers(len(whole)))]
            at = [(1 - s) * (PX - 1), (0.5 - w if rng.random() < 0.5 else 0.5 + w) * (PX - 1)]
            a = ndi.map_coordinates(a, at, order=1, cval=0.0)
            c = np.dstack([ndi.map_coordinates(c[..., k], at, order=1, mode="nearest") for k in range(3)])
            shadow = ndi.gaussian_filter(ndi.shift(a, (5, 2), order=0), 5)
            rgb = rgb * (1 - 0.45 * shadow[..., None])
            tilt = rng.uniform(-0.6, 0.6)
            rgb = rgb * (1 - a[..., None]) + c / max(c[a > 0.5].mean(), 1e-4) * 0.1 * rng.uniform(0.70, 1.25) * a[..., None]
            lit = np.float32([-d[1] * tilt, d[0] * tilt, 1.0])
            normal = normal * (1 - a[..., None]) + (lit / np.linalg.norm(lit) + nrm * [0.3, 0.3, 0]) * a[..., None]
            cover = 1 - (1 - cover) * (1 - a)
        cells.append((rgb, cover.astype(np.float32), normal))
    return cells


def birch(src, out):
    image = load(find(src, "birch_sprig", "*.jpg"))
    colour, shape = linear(image), image.min(-1) < 0.62
    # Single leaves: what is left of the sprig when everything as thin as a stalk is opened away.
    lab, _ = ndi.label(ndi.binary_opening(shape, np.hypot(*np.mgrid[-6:7, -6:7]) < 6.5))
    leaves = []
    for i, box in enumerate(ndi.find_objects(lab)):
        q = lab[box] == i + 1
        hull = ndi.binary_fill_holes(ndi.binary_closing(np.pad(q, 20), iterations=14))
        if not 1500 < q.sum() < 9000 or q.sum() / hull.sum() < 0.90: continue
        ys, xs = np.nonzero(q)
        p = np.stack([xs + box[1].start, ys + box[0].start], 1).astype(float)
        middle = p.mean(0)
        axis = np.linalg.eigh(np.cov((p - middle).T))[1][:, 1]
        if axis[1] < 0: axis = -axis                            # the sprig hangs, so a tip is the lower end
        t, s = (p - middle) @ axis, (p - middle) @ [-axis[1], axis[0]]
        length = np.ptp(t)
        def width(lo, hi): return np.ptp(s[(t > t.min() + lo * length) & (t < t.min() + hi * length)])
        if width(0.1, 0.25) < width(0.75, 0.9): axis, t, s = -axis, -t, -s    # ... unless it is the blunt one
        if 0.50 < np.ptp(s) / length < 1.05: leaves.append((q.sum(), middle, axis, t.min(), t.max(), s.min(), s.max()))
    cells = []
    for _, middle, axis, t0, t1, s0, s1 in sorted(leaves, key=lambda o: -o[0])[:16]:
        v, u = np.mgrid[0:PX, 0:PX] / (PX - 1.0)
        t, s = t0 + (t1 - t0) * ((1 - v) * 1.02 - 0.01), s0 + (s1 - s0) * u
        at = [middle[1] + axis[1] * t + axis[0] * s, middle[0] + axis[0] * t - axis[1] * s]
        a = ndi.map_coordinates(ndi.binary_erosion(shape).astype(np.float32), at, order=1)
        rgb = np.dstack([ndi.map_coordinates(colour[..., k], at, order=1) for k in range(3)])
        h = ndi.gaussian_filter(spread(rgb, a).mean(-1), 3)
        gy, gx = np.gradient(h / h.mean())
        cells.append((rgb / rgb[a > 0.5].mean() ** 0.5, a, np.dstack([-gx * 14, gy * 14, np.ones_like(h)])))
    write_leaf(out, "birch", tufts(cells), (0.092, 0.115, 0.047), 0.95)

    # The trunk: a strip of its white bark, the roundness taken out of the light, its edges blended into each other.
    strip = Image.open(find(src, "birch_bark", "*.jpg")).convert("RGB").crop((760, 60, 2560, 4860)).resize((900, 2400), Image.LANCZOS)
    a = np.asarray(strip, np.float32) / 255
    across = np.maximum(ndi.gaussian_filter1d(np.median(a.mean(2), 0), 60, mode="nearest"), 0.05)
    a = np.clip(a / across[None, :, None] * np.median(across), 0, 1)
    for axis in (1, 0):
        a = np.moveaxis(a, axis, 0)
        k = int(len(a) * 0.16)
        t = np.linspace(0, 1, k)[:, None, None]
        t = t * t * (3 - 2 * t)
        a = np.moveaxis(np.concatenate([a[:k] * t + a[-k:] * (1 - t), a[k:-k]]), 0, axis)
    write_bark(out, "birch", a, (0.60, 0.585, 0.55), 3.5)


def shoots(folder, band, size, mean, name, out):
    """Branch tips of the scanned conifer in `folder`, from the heights in `band`, each cell `size` metres."""
    gltf = json.load(open(find(folder, "*.gltf")))
    names = [m["name"] for m in gltf["materials"]]
    prim = next(p for p in gltf["meshes"][0]["primitives"] if names[p["material"]].endswith("twig"))
    buf = np.memmap(find(folder, "*.bin"), np.uint8, "r")
    def accessor(i, n):
        a = gltf["accessors"][i]
        start = gltf["bufferViews"][a["bufferView"]].get("byteOffset", 0) + a.get("byteOffset", 0)
        kind = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]]
        return np.frombuffer(buf, kind, a["count"] * n, start).reshape(-1, n)
    pos, nrm, uv = (accessor(prim["attributes"][k], n) for k, n in (("POSITION", 3), ("NORMAL", 3), ("TEXCOORD_0", 2)))
    tri = accessor(prim["indices"], 1).reshape(-1, 3).astype(np.int64)
    tex = linear(load(find(folder, "textures", "*twig_diff*")))
    th, tw = tex.shape[:2]

    at = pos[tri[:, 0]]                                         # one corner places a needle well enough
    centre, tree = at.mean(0), cKDTree(at)
    reach, azimuth = np.hypot(*(at - centre)[:, [0, 2]].T), np.arctan2(*(at - centre)[:, [2, 0]].T)
    tips = []
    for y in np.linspace(*band, 22):
        for az in np.linspace(-math.pi, math.pi, 16, endpoint=False):
            q = np.flatnonzero((np.abs(at[:, 1] - y) < 0.30) & (np.abs((azimuth - az + math.pi) % (2 * math.pi) - math.pi) < 0.2))
            if len(q) < 200: continue
            tip = at[q[np.argmax(reach[q])]]
            near = np.array(tree.query_ball_point(tip, size))
            middle = at[near].mean(0)
            along = tip - middle
            if np.linalg.norm(along) < size * 0.2: continue
            along /= np.linalg.norm(along)
            flat = np.linalg.eigh(np.cov((at[near] - middle).T))[1][:, 0]
            up = flat - along * (flat @ along)
            up /= np.linalg.norm(up)
            if up[1] < 0: up = -up
            side, rel = np.cross(along, up), at[near] - tip
            keep = near[(rel @ along > -size) & (np.abs(rel @ side) < size * 0.5) & (np.abs(rel @ up) < size * 0.4)]
            tips.append((len(keep), tip, np.stack([side, along, up], 1), keep))
    tips.sort(key=lambda q: -q[0])
    tips = tips[len(tips) // 12:len(tips) // 2]                 # full ones, without the few that hold two branches
    rng = np.random.default_rng(3)
    rng.shuffle(tips)

    cells, px = [], PX * 4
    for _, tip, frame, q in tips:
        if len(cells) == CELLS * CELLS: break
        scale = px / (size * 1.06)
        corners = [(pos[tri[q, k]] - tip) @ frame for k in range(3)]
        edges = corners[1] - corners[0], corners[2] - corners[0]
        longest = np.maximum(*(np.linalg.norm(e, axis=1) for e in edges)) * scale
        area = 0.5 * np.linalg.norm(np.cross(*edges), axis=1) * scale * scale
        rep = np.repeat(np.arange(len(q)), np.clip(np.ceil(area * 3 + longest), 3, 6000).astype(int))
        b1, b2 = rng.random(len(rep)), rng.random(len(rep))
        over = b1 + b2 > 1
        b1[over], b2[over] = 1 - b1[over], 1 - b2[over]
        def mix(c): return c[0][rep] * (1 - b1 - b2)[:, None] + c[1][rep] * b1[:, None] + c[2][rep] * b2[:, None]
        p, n, t = mix(corners), mix([nrm[tri[q, k]] for k in range(3)]) @ frame, mix([uv[tri[q, k]] for k in range(3)])
        x, y = ((p[:, 0] + size * 0.53) * scale).astype(int), ((p[:, 1] + size) * scale).astype(int)
        inside = (x >= 0) & (x < px) & (y >= 0) & (y < px)
        p, n, t, x, y = p[inside], n[inside], t[inside], x[inside], y[inside]
        order = np.argsort(p[:, 2])                             # the highest sample of a pixel is written last
        pixel = (px - 1 - y[order]) * px + x[order]
        rgb, a, z, normal = np.zeros((px * px, 3), np.float32), np.zeros(px * px, np.float32), np.full(px * px, -size, np.float32), np.zeros((px * px, 3), np.float32)
        rgb[pixel] = tex[(t[order, 1] % 1 * th).astype(int) % th, (t[order, 0] % 1 * tw).astype(int) % tw]
        a[pixel], z[pixel] = 1, p[order, 2]
        n[n[:, 2] < 0] *= -1
        normal[pixel] = n[order]
        rgb, a, z, normal = rgb.reshape(px, px, 3), a.reshape(px, px), z.reshape(px, px), normal.reshape(px, px, 3)
        roof = ndi.gaussian_filter(ndi.maximum_filter(z, 13), 9)    # what lies under other needles is in their shade
        rgb *= np.clip(1 - np.clip(roof - z, 0, 0.03) / 0.03 * 0.5, 0.4, 1)[..., None]
        # Only what hangs together with the stem, and the cut end drawn in round it.
        lab, _ = ndi.label(ndi.binary_dilation(a > 0, iterations=7))
        weight = np.bincount(lab.ravel(), weights=a.ravel())
        weight[0] = 0
        a = np.where(lab == weight.argmax(), a, 0)
        a = a * (np.abs(np.arange(px)[None] / px - 0.5) < 0.06 + 2.2 * np.arange(px)[::-1, None] / px)
        if not 0.10 < a.mean() < 0.42 or a[int(px * 0.9):, int(px * 0.4):int(px * 0.6)].mean() < 0.04: continue
        def down(v): return v.reshape(PX, 4, PX, 4, -1).mean((1, 3))
        cover = down(a[..., None])
        cells.append((down(rgb * a[..., None]) / np.maximum(cover, 1e-4), np.clip(cover[..., 0] * 1.15, 0, 1),
                      down(normal * a[..., None]) / np.maximum(cover, 1e-4)))
    write_leaf(out, name, cells, mean)


def brushes(folder, mean, name, out):
    """Shoots of a pine: a stem with 54 long needles round it, leaning forward, each coloured by a run of texels from the
    scan's needles. Stretched to fill the cell across (the card is half as wide as long: TreeParams::sprayWidth)."""
    gltf = json.load(open(find(folder, "*.gltf")))
    names = [m["name"] for m in gltf["materials"]]
    prim = next(p for p in gltf["meshes"][0]["primitives"] if names[p["material"]].endswith("twig"))
    buf = np.memmap(find(folder, "*.bin"), np.uint8, "r")
    def accessor(i, n, limit):
        a = gltf["accessors"][i]
        start = gltf["bufferViews"][a["bufferView"]].get("byteOffset", 0) + a.get("byteOffset", 0)
        kind = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]]
        return np.frombuffer(buf, kind, min(a["count"], limit) * n, start).reshape(-1, n)
    uv = accessor(prim["attributes"]["TEXCOORD_0"], 2, 10 ** 9)
    tri = accessor(prim["indices"], 1, 900000).reshape(-1, 3).astype(np.int64)
    tex = linear(load(find(folder, "textures", "*twig_diff*")))
    th, tw = tex.shape[:2]
    # What colour the scan's needles are, texel by texel, the green ones: a needle takes a run of them along its length.
    t = uv[tri].mean(1) % 1
    c = tex[(t[:, 1] * th).astype(int) % th, (t[:, 0] * tw).astype(int) % tw]
    green = c[c[:, 1] > c[:, 0] * 1.02]
    rng = np.random.default_rng(11)
    v, u = np.mgrid[0:PX, 0:PX] / (PX - 1.0)
    v = 1 - v
    width, needles = 0.42, 54
    cells = []
    for _ in range(CELLS * CELLS):
        rgb, cover, normal = np.zeros((PX, PX, 3), np.float32), np.zeros((PX, PX), np.float32), np.zeros((PX, PX, 3), np.float32)
        normal[..., 2] = 1
        def strip(middle, half, inside, colour):
            nonlocal rgb, normal, cover
            a = np.clip((half - np.abs(u - middle)) * PX + 0.5, 0, 1) * inside
            shadow = np.clip(1 - np.abs(u - middle - 0.010) / (half * 2.4), 0, 1) * inside
            across = np.clip((u - middle) / np.maximum(half, 1e-4), -1, 1)
            rgb = rgb * (1 - 0.35 * shadow[..., None]) * (1 - a[..., None]) + colour * a[..., None]
            normal = normal * (1 - a[..., None]) + np.dstack([across * 0.7, np.zeros_like(u), np.sqrt(1 - 0.49 * across ** 2)]) * a[..., None]
            cover = np.maximum(cover, a)
        strip(0.5, 0.020 - 0.013 * v, v < 0.74, np.float32([0.11, 0.065, 0.035]))
        for i in range(needles):
            root = 0.72 * (i + rng.random()) / needles
            lean, reach = rng.uniform(0.18, 0.62), rng.uniform(0.26, 0.37)
            side = reach * math.sin(lean) * math.sin(rng.uniform(0, 2 * math.pi)) / width
            ahead, bow = min(reach * math.cos(lean), 0.99 - root), rng.uniform(-0.15, 0.35)
            s = np.clip((v - root) / ahead, 0, 1)
            own = green[rng.integers(len(green), size=6)]
            colour = np.dstack([np.interp(s, np.linspace(0, 1, 6), ndi.gaussian_filter1d(own[:, k], 1.0)) for k in range(3)])
            colour = colour * rng.uniform(0.70, 1.30) * (0.70 + 0.45 * s[..., None])
            if rng.random() < 0.05: colour = colour.mean(-1, keepdims=True) * np.float32([1.9, 1.15, 0.45])     # a dry one
            strip(0.5 + side * s * (1 + bow * (1 - s)), 0.0125 * (1 - 0.5 * s) * math.hypot(1, side * width / ahead),
                  (v >= root) * (v <= root + ahead), colour)
        cells.append((rgb, cover.astype(np.float32), normal))
    write_leaf(out, name, cells, mean)


def spruce(src, out):
    d = os.path.join(src, "fir_tree_01")
    shoots(d, (8, 17), 0.34, (0.050, 0.070, 0.024), "spruce", out)
    bark = load(find(d, "textures", "*_bark_diff*"))
    write_bark(out, "spruce", np.concatenate([bark, bark]), (0.105, 0.080, 0.062), 6)


def pine(src, out):
    brushes(os.path.join(src, "pine_tree_01"), (0.074, 0.101, 0.046), "pine", out)
    bark = load(find(src, "pine_bark", "*diff*"))
    write_bark(out, "pine", np.concatenate([bark, bark]), (0.100, 0.078, 0.060), 6)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources")
    ap.add_argument("out")
    ap.add_argument("--only", default="oak,spruce,birch,pine")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for species in args.only.split(","):
        {"oak": oak, "spruce": spruce, "birch": birch, "pine": pine}[species](args.sources, args.out)
        print(species)
