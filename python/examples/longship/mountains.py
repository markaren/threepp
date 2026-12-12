"""The lee shore: the Lofoten wall by Reine, as it stands, from some two kilometres out in the Vestfjord.

The ground is Kartverket's own elevation model (Nasjonal høydemodell, 10 m, and 1 m by the near shore), (c) Kartverket,
CC BY 4.0. `python mountains.py <folder>` cuts the part of it that can be seen from her course out of a region pack
(far_heights.f32, heights.f32) into assets/built/lofoten.npz, which the scene reads; without that file there is open sea
all round. Rock, snow and heath are painted on by height and steepness: a day in February, low sun from the south.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "assets", "built", "lofoten.npz")
AT = (1700.0, 1780.0)                     # where she sails, as a row and a column of the 10 m grid
TURN = math.radians(-92.0)                # the map's east to the world's +x
EDGE = 30                                 # cells


def _noise(x, z, size, seed):
    x, z = x / size, z / size
    i, j = np.floor(x).astype(np.int64), np.floor(z).astype(np.int64)
    u, v = x - i, z - j
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)

    def at(a, b):
        h = (a * 374761393 + b * 668265263 + seed * 1274126177) & 0xFFFFFFFF
        h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
        return ((h ^ (h >> 16)) & 0xFFFF) / 32767.5 - 1
    return (at(i, j) * (1 - u) + at(i + 1, j) * u) * (1 - v) + (at(i, j + 1) * (1 - u) + at(i + 1, j + 1) * u) * v


def fbm(x, z, size, seed, n=4, gain=0.55):
    out, a, t = 0.0, 1.0, 0.0
    for k in range(n):
        out = out + a * _noise(x, z, size / 2 ** k, seed + 17 * k)
        t += a
        a *= gain
    return out / t


def build(folder):
    """The land as fine as it is seen: at two to nine kilometres a pixel is one to five metres of mountain, so the grid is
    a metre where it is nearest, two to five kilometres, four beyond (the survey's own metre, not smoothed), and the 10 m
    model with the rock's roughness put back outside the survey. Cut by tiles, each a piece of its own to be drawn or not."""
    import json
    from scipy.ndimage import gaussian_filter, map_coordinates
    meta = json.load(open(os.path.join(folder, "far.json")))
    n = meta["dim"]
    far = np.fromfile(os.path.join(folder, "far_heights.f32"), "<f4").reshape(n, n)
    reg = json.load(open(os.path.join(folder, "region.json")))
    m = reg["dim"]
    core = np.memmap(os.path.join(folder, "heights.f32"), "<f4", "r", shape=(m, m))
    c0 = (n - 1) / 2 - (m - 1) / 20                        # the core's first row on the 10 m grid
    x_of, z_of = lambda c: (c - AT[1]) * 10.0, lambda r: (r - AT[0]) * 10.0

    # What can be seen from her course: the highest angle so far along every bearing, from three places on it.
    views = []
    for along in (-500.0, 0.0, 900.0):
        a = -TURN + math.radians(31.0)                      # her heading on the map
        ox, oz = along * math.cos(a), along * math.sin(a)
        th = np.linspace(0, 2 * np.pi, 5400, endpoint=False)
        d = np.arange(200.0, 16000.0, 10.0)
        r = AT[0] + (oz + np.outer(np.sin(th), d)) / 10
        c = AT[1] + (ox + np.outer(np.cos(th), d)) / 10
        ok = (r >= 0) & (r < n - 1) & (c >= 0) & (c < n - 1)
        H = np.where(ok, far[np.clip(r, 0, n - 1).astype(int), np.clip(c, 0, n - 1).astype(int)], 0)
        views.append((ox, oz, np.maximum.accumulate((H - 8.0) / d, 1)))

    def seen(x, z, y):
        s = np.zeros(x.shape, bool)
        for ox, oz, V in views:
            dx, dz = x - ox, z - oz
            d = np.hypot(dx, dz)
            i = (np.arctan2(dz, dx) % (2 * np.pi)) / (2 * np.pi) * V.shape[0]
            j = np.clip((d - 200.0) / 10.0 - 6, 0, V.shape[1] - 1)
            s |= (y - 8.0) / np.maximum(d, 1) > V[i.astype(int) % V.shape[0], j.astype(int)] - 0.006
        return s

    # How much of the sky each place has over it, from the angle to the ridge line in sixteen directions out to half a
    # kilometre: what makes a gully dark under a grey sky. On an 8 m grid, and the 10 m one.
    def openness(H, step):
        H = H.astype(np.float32)
        out = np.zeros_like(H)
        for k in range(16):
            a = math.pi * k / 8
            top = np.zeros_like(H)
            for d in (1, 2, 3, 5, 8, 13, 21, 34, 55):
                dr, dc = int(round(d * math.sin(a))), int(round(d * math.cos(a)))
                q = np.roll(H, (-dr, -dc), (0, 1))
                np.maximum(top, (q - H) / (step * max(math.hypot(dr, dc), 1)), out=top)
            out += 1.0 / (1.0 + top * top)                  # cos^2 of the ridge line's angle
        return out / 16

    sky_core, sky_far = openness(np.asarray(core[::8, ::8]), 8.0), openness(far, 10.0)
    parts = []

    def piece(H, X, Z, step, keep, sky):
        """H has a border of EDGE cells, which is cut off again: slopes and hollows need their neighbours."""
        sx, sz = np.gradient(H, step, axis=1), np.gradient(H, step, axis=0)
        N = np.stack([-sx, np.ones_like(H), -sz], -1)
        N /= np.linalg.norm(N, axis=-1, keepdims=True)
        soft = gaussian_filter(H, max(3.5 / step, 0.8))     # what lies on the ground minds its slope over some metres
        up = 1 / np.sqrt(1 + np.gradient(soft, step, axis=1) ** 2 + np.gradient(soft, step, axis=0) ** 2)
        wide = gaussian_filter(H, 14.0 / step, truncate=2.0)
        hollow, nook = wide - soft, soft - H                # > 0 in a gully, and behind a block
        cut = (slice(EDGE, -EDGE), slice(EDGE, -EDGE))
        H, X, Z, N, up, hollow, nook, keep, sky = (q[cut] for q in (H, X, Z, N, up, hollow, nook, keep, sky))
        land = H > 0.4
        v = land & keep & seen(X, Z, H)
        if not v.any():
            return
        cell = v[:-1, :-1] | v[1:, :-1] | v[:-1, 1:] | v[1:, 1:]
        used = np.zeros_like(v)
        for a in (0, 1):
            for b in (0, 1):
                used[a:used.shape[0] - 1 + a, b:used.shape[1] - 1 + b] |= cell
        idx = np.full(v.shape, -1, np.int64)
        idx[used] = np.arange(used.sum())
        a, b, c, d = idx[:-1, :-1][cell], idx[:-1, 1:][cell], idx[1:, 1:][cell], idx[1:, :-1][cell]
        # (each square is split along the diagonal that bends less, or every ridge would be a saw)
        Y = np.where(land, H, -12.0)
        e = np.abs(Y[:-1, :-1] - Y[1:, 1:])[cell] > np.abs(Y[:-1, 1:] - Y[1:, :-1])[cell]
        one = np.concatenate([np.stack([a, c, b], 1)[~e], np.stack([a, d, c], 1)[~e], np.stack([a, d, b], 1)[e], np.stack([b, d, c], 1)[e]])
        P = np.stack([X[used], Y[used], Z[used]], 1)
        C = paint(X[used], Z[used], H[used], N[used], up[used], hollow[used], nook[used], sky[used])
        parts.append((P.astype(np.float32), N[used].astype(np.float32), C.astype(np.float32), one.astype(np.uint32)))

    size, total = 400, 0
    for i in range(0, m - 1, size):
        for j in range(0, m - 1, size):
            x, z = x_of(c0 + (j + size / 2) / 10), z_of(c0 + (i + size / 2) / 10)
            d = math.hypot(x, z)
            k = 1 if d < 3400 else 2 if d < 5200 else 4
            rows, cols = np.arange(i - EDGE * k, i + size + (EDGE + 1) * k, k), np.arange(j - EDGE * k, j + size + (EDGE + 1) * k, k)
            ri, ci = np.clip(rows, 0, m - 1), np.clip(cols, 0, m - 1)
            H = np.asarray(core[ri[0]:ri[-1] + 1, ci[0]:ci[-1] + 1], np.float64)
            if H.max() < 0.4:
                continue
            if k > 1:
                H = gaussian_filter(H, 0.35 * k)
            H = H[np.ix_(ri - ri[0], ci - ci[0])]
            X, Z = np.meshgrid(x_of(c0 + cols / 10), z_of(c0 + rows / 10))
            R, C = np.meshgrid(rows, cols, indexing="ij")
            sky = map_coordinates(sky_core, [R / 8.0, C / 8.0], order=1, mode="nearest")
            before = len(parts)
            piece(H, X, Z, float(k), np.ones(H.shape, bool), sky)
            total += sum(len(p[0]) for p in parts[before:])
    print("  the survey: %d tiles, %d points" % (len(parts), total))
    size = 100                                             # (cells of the 10 m grid)
    e0, e1 = c0 + 1, c0 + (m - 1) / 10 - 1
    for i in range(0, n - 1, size):
        for j in range(0, n - 1, size):
            x, z = x_of(j + size / 2), z_of(i + size / 2)
            d = math.hypot(x, z)
            if d > 17000 or far[i:i + size + 1, j:j + size + 1].max() < 0.4 or (i >= e0 and i + size <= e1 and j >= e0 and j + size <= e1):
                continue
            k = 0.5 if d < 8000 else 1.0
            rows, cols = np.arange(i - EDGE * k, i + size + (EDGE + 0.5) * k, k), np.arange(j - EDGE * k, j + size + (EDGE + 0.5) * k, k)
            R, C = np.meshgrid(rows, cols, indexing="ij")
            X, Z = x_of(C), z_of(R)
            H = map_coordinates(far, [R, C], order=3, mode="nearest").astype(np.float64)
            steep = np.clip((np.hypot(np.gradient(H, 10 * k, axis=0), np.gradient(H, 10 * k, axis=1)) - 0.35) * 1.6, 0, 1)
            H = H + steep * 9.0 * (fbm(X + 0.7 * H, Z - 0.4 * H, 52.0, 3, 4, 0.6) - 0.1) * np.clip(H / 25, 0, 1)
            inside = (C > e0) & (C < e1) & (R > e0) & (R < e1)
            piece(H, X, Z, 10.0 * k, ~inside, map_coordinates(sky_far, [R, C], order=1, mode="nearest"))
    # Tiles into as many pieces as there are bearings to look along, for what is not in the picture not to be drawn.
    ways = {}
    for part in parts:
        x, z = part[0][:, 0].mean(), part[0][:, 2].mean()
        ways.setdefault((int((math.atan2(z, x) % (2 * math.pi)) / (2 * math.pi) * 24), math.hypot(x, z) > 4600), []).append(part)
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    out, points, faces = {}, 0, 0
    for k, group in enumerate(ways.values()):
        base = np.cumsum([0] + [len(g[0]) for g in group])
        out["P%d" % k] = np.concatenate([g[0] for g in group])
        # (a normal in two bytes and a colour in one a channel are finer than the eye at these distances)
        out["N%d" % k] = np.round(np.concatenate([g[1] for g in group]) * 32767).astype(np.int16)
        out["C%d" % k] = np.round(np.sqrt(np.concatenate([g[2] for g in group])) * 255).astype(np.uint8)
        out["I%d" % k] = np.concatenate([g[3] + b for g, b in zip(group, base)]).astype(np.uint32)
        points, faces = points + base[-1], faces + len(out["I%d" % k])
    np.savez(FILE, **out)
    print("lofoten.npz: %d pieces, %d points, %d triangles" % (len(ways), points, faces))


def paint(x, z, h, N, up, hollow, nook, sky):
    """Rock, snow, heath and scree by height, slope and shelter, in metres: a day in February after a thaw and a gale."""
    s = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
    mix = lambda a, b, t: a * (1 - t)[:, None] + b * t[:, None]
    n1, n2, n3, n4 = fbm(x, z, 420, 1), fbm(x, z, 90, 2), fbm(x, z, 24, 5, 3), fbm(x, z, 7, 6, 3)
    # The rock: dark gneiss and gabbro in sheets that dip to the west, paler where it has broken fresh, black where
    # water runs down it. What stands on end has no plan to speak of, so its marks go by height as well.
    sheet = fbm(x * 0.9 + z * 0.35 + 0.8 * h, h * 1.0 - 0.45 * x, 46, 9, 4)
    runs = fbm(x * 1.0 + z * 0.6, h * 0.10 + 0.1 * z, 11, 14, 3)
    tone = 0.044 * np.exp(0.95 * sheet + 0.40 * n2 + 0.55 * n4)
    rock = tone[:, None] * np.array([1.0, 0.97, 0.955])[None] * (1 + 0.10 * n3[:, None] * np.array([1.0, 0.1, -0.9])[None])
    rock *= (1 - 0.45 * s(0.10, 0.55, runs) * s(0.80, 0.55, up))[:, None]
    # Scree and boulders under the walls, with snow or moss between the blocks.
    scree = s(0.72, 0.79, up) * s(0.90, 0.83, up) * s(0.0, 1.2, hollow + 0.8 * n2)
    rock = mix(rock, np.array([0.068, 0.066, 0.063])[None] * np.exp(0.75 * n4 + 0.25 * n3)[:, None], 0.75 * scree)
    # Heath and bog, russet and wet, to a few hundred metres; birch scrub in the lee of it.
    heath = np.array([0.074, 0.056, 0.030])[None] * np.exp(0.45 * n3 + 0.45 * n4 + 0.2 * n1)[:, None]
    heath = mix(heath, np.array([0.040, 0.040, 0.022])[None] * np.exp(0.5 * n4)[:, None], s(0.0, 0.5, n2 + 0.3 * n3))
    scrub = s(0.15, 0.45, n1 + 0.5 * n3 + 0.06 * hollow) * s(170, 90, h) * s(0.74, 0.86, up)
    heath = mix(heath, np.array([0.036, 0.029, 0.023])[None] * np.exp(0.7 * n4)[:, None], 0.8 * scrub)
    g = s(0.72, 0.86, up + 0.05 * n3 + 0.05 * n4) * s(430, 260, h + 80 * n1 + 25 * n3)
    c = mix(rock, heath, g)
    # Snow: where the ground is not too steep to hold it, deep in the gullies, blown off the ribs; a powder on every
    # ledge of the walls; patches of it down to a hundred metres.
    high = s(70, 330, h + 110 * n1 + 45 * n2 + 10 * n3)
    hold = up + 0.06 * n2 + 0.05 * n3 + 0.05 * n4 + np.clip(0.075 * hollow, -0.14, 0.17) + np.clip(0.16 * nook, -0.12, 0.10)
    lie = s(0.635, 0.715, hold) * high
    ledge = 0.60 * s(0.48, 0.62, hold + 0.10 * n4) * s(240, 520, h + 80 * n1) * s(-0.35, 0.35, n4 + 0.5 * n3)
    w = np.clip(np.maximum(lie, ledge), 0, 1)
    snow = np.array([0.70, 0.735, 0.785])[None] * (1 + 0.05 * n2 + 0.05 * n3)[:, None]
    # What a corner keeps from the sky's light is lost on rock; snow hands some of it on.
    dark = np.clip(sky, 0.15, 1)
    crack = np.exp(-0.75 * np.clip(nook, -0.8, 1.6) - 0.085 * np.clip(hollow, -5, 9))      # and ribs stand out pale
    c = mix(c * (0.12 + 0.88 * dark ** 1.6)[:, None] * np.clip(crack, 0.25, 1.9)[:, None],
            snow * (0.42 + 0.58 * dark)[:, None] * np.clip(0.5 + 0.5 * crack, 0.7, 1.1)[:, None], w)
    # The sea breaking at its foot, and the black band the tide and the surf keep bare over it.
    c *= (1 - 0.55 * s(13, 6, h + 3 * n3))[:, None]
    surf = s(7, 2.5, h + 3 * n3 + 2 * n4) * (0.5 + 0.5 * np.clip(n2 * 3, -1, 1))
    c = mix(c, np.array([0.60, 0.63, 0.65])[None], 0.85 * surf)
    return np.clip(c, 0.004, 1)


def load(tp):
    if not os.path.exists(FILE):
        return None
    z = np.load(FILE)
    m = tp.MeshStandardMaterial()
    m.vertex_colors, m.roughness = True, 0.93
    land = tp.Group()
    for k in range(sum(name[0] == "P" for name in z.files)):
        g = tp.BufferGeometry()
        g.set_attribute("position", z["P%d" % k])
        g.set_attribute("normal", z["N%d" % k].astype(np.float32) / 32767)
        g.set_attribute("color", (z["C%d" % k].astype(np.float32) / 255) ** 2)
        g.set_index(z["I%d" % k].reshape(-1))
        mesh = tp.Mesh(g, m)
        mesh.cast_shadow = mesh.receive_shadow = True
        land.add(mesh)
    land.rotation.y = -TURN
    return land


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    build(sys.argv[1])
