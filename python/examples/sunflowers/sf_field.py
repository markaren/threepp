"""The field: plants in rows with levels by distance, tilled soil, litter and weeds, and a far tree line."""

import math

import numpy as np

import threepp as tp

import sf_plant as sp
import sf_textures as tx

ROW_GAP, IN_ROW = 0.70, 0.30
ROW_ANGLE = math.radians(17.0)  # the rows run off a little to the side of the view
LANE = 18 * ROW_GAP  # a tractor lane: a row left out this often
FIELD_END = 175.0


def row_coords(x, z):
    c, s = math.cos(ROW_ANGLE), math.sin(ROW_ANGLE)
    return c * x + s * z, -s * x + c * z  # across, along


def world_coords(across, along):
    c, s = math.cos(ROW_ANGLE), math.sin(ROW_ANGLE)
    return c * across - s * along, s * across + c * along


def ground_h(x, z):
    across, _ = row_coords(x, z)
    return 0.022 * np.cos(2 * math.pi * across / ROW_GAP) + 0.04 * np.sin(x / 9.0) * np.cos(z / 13.0)


def mesh_of(pos, nrm, uv, col, idx):
    g = tp.BufferGeometry()
    g.set_attribute("position", np.asarray(pos, np.float32))
    g.set_attribute("normal", np.asarray(nrm, np.float32))
    g.set_attribute("uv", np.asarray(uv, np.float32))
    g.set_attribute("color", np.asarray(col, np.float32))
    g.set_index(np.asarray(idx, np.uint32).ravel())
    return g


def instanced(scene, geo, mat, M, colors=None, shadows=True, receive=True):
    im = tp.InstancedMesh(geo, mat, len(M))
    im.set_matrices(M.astype(np.float32))
    if colors is not None:
        im.set_colors(colors.astype(np.float32))
    im.cast_shadow = shadows
    im.receive_shadow = receive
    scene.add(im)
    return im


def matrices(pos, yaw, scale, tilt):
    n = len(pos)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.zeros((n, 3, 3))
    R[:, 0, 0], R[:, 0, 2], R[:, 1, 1], R[:, 2, 0], R[:, 2, 2] = c, s, 1, -s, c
    L = np.tile(np.eye(3), (n, 1, 1))
    ax, az = tilt[:, 0], tilt[:, 1]
    L[:, 0, 1], L[:, 1, 0], L[:, 2, 1], L[:, 1, 2] = -az, az, ax, -ax
    M = np.zeros((n, 4, 4))
    M[:, :3, :3] = (L @ R) * scale[:, None, None]
    M[:, :3, 3] = pos
    M[:, 3, 3] = 1
    return M


# ── plants ───────────────────────────────────────────────────────────────────


def shade_by_height(parts, strength):
    """Darken what sits low in the crop: the light far plants' shadow maps do not reach."""
    for key in ("leaf", "oldleaf", "green"):
        m = parts[key]
        for k in range(len(m.pos)):
            t = np.clip((m.pos[k][:, 1] - 0.15) / 1.25, 0, 1)
            m.col[k] *= (1.0 - strength * (1.0 - t))[:, None].astype(np.float32)


def hero_variant(i):
    return sp.plant(100 + i, lod=0, height=1.42 + 0.33 * ((i * 0.618) % 1.0))


def hero_head(hero):
    """(centre, facing) of a hero plant's head, in the world."""
    hx, hz, _, var, yaw, scale = hero
    _, C, n = hero_variant(var)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([hx, ground_h(hx, hz), hz]) + R @ C * scale, R @ n


def variants(lod, count):
    out = []
    for i in range(count):
        if lod == 3:
            parts, C, n = sp.distant_plant(400 + i)
            shade_by_height(parts, 0.55)
        else:
            parts, C, n = sp.plant(100 * (lod + 1) + i, lod=lod, height=1.42 + 0.33 * ((i * 0.618) % 1.0),
                                   bud=i == count - 1 and count > 8)
            shade_by_height(parts, [0.12, 0.3, 0.5][lod])
        geos = {}
        for key, mesh in parts.items():
            a = mesh.arrays()
            if a is not None:
                geos[key] = mesh_of(*a)
        out.append(geos)
    return out


class Field:
    def __init__(self, scene, mats, eye, look, heroes=(), seed=5):
        self.scene, self.mats = scene, mats
        rng = np.random.default_rng(seed)
        eye2 = np.array([eye[0], eye[2]])
        fwd = np.array([look[0] - eye[0], look[2] - eye[2]])
        fwd /= np.linalg.norm(fwd)
        side = np.array([-fwd[1], fwd[0]])

        # every plant of the crop that the camera, or its shadows, can see
        reach = FIELD_END + 10
        a = np.arange(-reach, reach, ROW_GAP)
        b = np.arange(-reach, reach, IN_ROW)
        aa, bb = np.meshgrid(a, b)
        aa, bb = aa.ravel(), bb.ravel()
        aa = aa + rng.normal(0, 0.045, aa.size)
        bb = bb + rng.uniform(-0.10, 0.10, bb.size)
        nominal = np.round(aa / ROW_GAP).astype(int)
        x, z = world_coords(aa, bb)
        rel = np.stack([x, z], 1) - eye2
        depth = rel @ fwd
        lateral = np.abs(rel @ side)
        keep = (depth > -3.0) & (lateral < 0.66 * np.maximum(depth, 0) + 4.0) & (depth < FIELD_END)
        keep &= np.hypot(rel[:, 0], rel[:, 1]) > 1.25
        keep &= rng.random(x.size) > 0.04  # gaps where a seed did not take
        keep &= (nominal - int(round(LANE / ROW_GAP / 2))) % int(round(LANE / ROW_GAP)) != 0
        dist = np.hypot(rel[:, 0], rel[:, 1])
        keep &= (dist < 60) | (rng.random(x.size) < 0.55)
        for hx, hz, *_ in heroes:
            keep &= np.hypot(x - hx, z - hz) > 0.42
            # nothing between the camera and a hero's head
            h = np.array([hx, hz]) - eye2
            hd = np.linalg.norm(h)
            along = rel @ (h / hd)
            off = np.abs(rel @ np.array([-h[1], h[0]]) / hd)
            keep &= ~((along > 0) & (along < hd) & (off < 0.34))
        x, z, dist, depth = x[keep], z[keep], dist[keep], depth[keep]

        lod = np.select([dist < 6.0, dist < 19.0, dist < 58.0], [0, 1, 2], 3)
        self.counts = {}
        for level, nvar, chunk in ((0, 10, 6.0), (1, 12, 9.0), (2, 10, 24.0), (3, 8, 55.0)):
            m = lod == level
            if not m.any():
                continue
            self.counts[level] = int(m.sum())
            self._place(variants(level, nvar), x[m], z[m], rng, chunk, casts=level < 3)

        if heroes:
            geo = variants(0, max(h[3] for h in heroes) + 1)
            for hx, hz, hy, var, yaw, scale in heroes:
                M = matrices(np.array([[hx, ground_h(hx, hz), hz]]), np.array([yaw]), np.array([scale]),
                             np.zeros((1, 2)))
                for key, g in geo[var].items():
                    instanced(scene, g, mats[key], M)

    def _place(self, geos, x, z, rng, chunk, casts):
        n = x.size
        which = rng.integers(0, len(geos), n)
        if len(geos) > 8:  # few buds among the open heads
            late = (which == len(geos) - 1) & (rng.random(n) < 0.5)
            which[late] = rng.integers(0, len(geos) - 1, int(late.sum()))
        yaw = HEAD_YAW + rng.normal(0, 0.30, n)
        astray = rng.random(n) < 0.035
        yaw[astray] += rng.uniform(-2.2, 2.2, int(astray.sum()))
        size = np.clip(rng.normal(0.98, 0.065, n), 0.78, 1.12)
        size *= 1.0 + 0.05 * np.sin(x / 4.3) * np.cos(z / 6.1)
        late_patch = np.clip(np.sin(x / 13.0 + 2.0 * np.sin(z / 17.0)) * np.sin(z / 23.0 + 1.3) * 2.2 - 0.7, 0, 1)
        size *= 1.0 - 0.10 * late_patch
        if len(geos) > 8:
            which[rng.random(n) < 0.45 * late_patch] = len(geos) - 1
        tilt = rng.normal(0, 0.035, (n, 2))
        pos = np.stack([x, ground_h(x, z), z], 1)
        M = matrices(pos, yaw, size, tilt)
        tint = rng.uniform(0.86, 1.10, (n, 1)) * (1.0 + rng.uniform(-0.05, 0.05, (n, 3)))
        cx, cz = np.floor(x / chunk).astype(int), np.floor(z / chunk).astype(int)
        key = cx * 100003 + cz
        order = np.lexsort((key, which))
        start = 0
        for end in range(1, n + 1):
            if end < n and which[order[end]] == which[order[start]] and key[order[end]] == key[order[start]]:
                continue
            sel = order[start:end]
            for part, g in geos[which[sel[0]]].items():
                instanced(self.scene, g, self.mats[part], M[sel], tint[sel], shadows=casts)
            start = end


HEAD_YAW = -0.62


# ── the ground ───────────────────────────────────────────────────────────────

TILE = 2.4  # m of soil to a texture


def soil_material():
    albedo, normal, height = tx.cached(tx.soil_maps, 2048)
    m = tp.MeshStandardMaterial()
    for tex, srgb, slot in ((albedo, True, "map"), (normal, False, "normal_map")):
        t = tp.data_texture(tex, srgb=srgb)
        t.generate_mipmaps = True
        t.anisotropy = 16
        setattr(m, slot, t)
    m.roughness = 0.96
    m.vertex_colors = True
    return m, height


def sample(height, u, v):
    h, w = height.shape
    return height[(np.floor(v * h).astype(np.int64)) % h, (np.floor(u * w).astype(np.int64)) % w]


def ground(scene, mat, height, eye):
    x0, x1, z0, z1 = eye[0] - 11.0, eye[0] + 11.0, eye[2] - 19.0, eye[2] + 3.0
    step = 0.022
    xs, zs = np.arange(x0, x1, step), np.arange(z0, z1, step)
    zz, xx = np.meshgrid(zs, xs, indexing="ij")
    y = ground_h(xx, zz) + (sample(height, xx / TILE, zz / TILE) - 1.3) * 0.028
    y += (sample(height, xx / 7.3 + 0.3, zz / 7.3 + 0.6) - 1.3) * 0.012
    pos = np.stack([xx, y, zz], -1).reshape(-1, 3)
    dy_dz, dy_dx = np.gradient(y, step)
    nrm = np.stack([-dy_dx, np.ones_like(y), -dy_dz], -1).reshape(-1, 3)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    uv = np.stack([xx / TILE, zz / TILE], -1).reshape(-1, 2)
    patch = 0.86 + 0.28 * (0.5 + 0.5 * np.sin(xx / 3.1 + np.sin(zz / 2.3)) * np.cos(zz / 4.7))
    col = np.repeat(patch.reshape(-1, 1), 3, 1)
    nz, nx = y.shape
    a = (np.arange(nz - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    idx = np.stack([a, a + nx, a + 1, a + 1, a + nx, a + nx + 1], 1)
    mesh = tp.Mesh(mesh_of(pos, nrm, uv, col, idx), mat)
    mesh.receive_shadow = True
    scene.add(mesh)

    # the rest of the land, a flat sheet under it
    def sheet(cx, cz, w, d, y, material, tile, colour=(1.0, 1.0, 1.0)):
        p = np.array([[cx - w / 2, y, cz - d / 2], [cx + w / 2, y, cz - d / 2],
                      [cx - w / 2, y, cz + d / 2], [cx + w / 2, y, cz + d / 2]], np.float32)
        m = tp.Mesh(mesh_of(p, np.tile([0, 1, 0], (4, 1)), p[:, [0, 2]] / tile, np.tile(colour, (4, 1)),
                            [0, 2, 1, 1, 2, 3]), material)
        m.receive_shadow = True
        scene.add(m)

    sheet(eye[0], eye[2] - 80.0, 400.0, 200.0, -0.10, mat, TILE)
    # the neighbours' land: a patchwork of pasture, stubble and crop
    # Its haze is mixed in here, toward a ridge's blue: the fog would turn it sky-pale, and it would read as water.
    rng = np.random.default_rng(17)
    crops = np.array([(0.070, 0.105, 0.028), (0.250, 0.185, 0.065), (0.105, 0.150, 0.040), (0.160, 0.115, 0.060),
                      (0.045, 0.080, 0.025)])
    air = np.array([0.22, 0.30, 0.42])
    land = tp.MeshStandardMaterial()
    land.vertex_colors = True
    land.roughness = 1.0
    land.fog = False
    z = eye[2] - 176.0
    while z > eye[2] - 1500.0:
        deep = rng.uniform(45.0, 160.0)
        x = -1100.0
        while x < 1100.0:
            wide = rng.uniform(120.0, 420.0)
            colour = crops[rng.integers(len(crops))]
            colour = colour + (air - colour) * (1.0 - math.exp(-(eye[2] - z) / 800.0))
            sheet(eye[0] + x + wide / 2, z - deep / 2, wide, deep, -0.05, land, 1.0, colour)
            x += wide
        z -= deep


def litter(scene, mats, soil, eye, seed=12):
    """Clods, fallen leaves and weeds near the camera."""
    rng = np.random.default_rng(seed)

    def spread(n, reach):
        r = reach * rng.random(n) ** 0.7
        a = rng.uniform(-1.35, 1.35, n)
        x, z = eye[0] + r * np.sin(a), eye[2] - r * np.cos(a)
        return x, z

    # clods: lumps of the same earth
    phi = (1 + 5 ** 0.5) / 2
    ico = np.array([(-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0), (0, -1, phi), (0, 1, phi),
                    (0, -1, -phi), (0, 1, -phi), (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1)])
    ico /= np.linalg.norm(ico[0])
    faces = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
                      (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
                      (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    for k in range(4):
        v = ico * rng.uniform(0.65, 1.3, (12, 1)) * np.array([1.0, 0.62, 1.0])
        soup = v[faces].reshape(-1, 3)
        fn = np.cross(soup[1::3] - soup[0::3], soup[2::3] - soup[0::3])
        fn /= np.linalg.norm(fn, axis=1, keepdims=True)
        uv = soup[:, [0, 2]] * 0.02 + rng.random(2)
        g = mesh_of(soup, np.repeat(fn, 3, 0), uv, np.ones((len(soup), 3)), np.arange(len(soup)))
        n = 700
        x, z = spread(n, 11.0)
        s = 0.010 + 0.035 * rng.random(n) ** 3
        pos = np.stack([x, ground_h(x, z) + s * 0.15, z], 1)
        M = matrices(pos, rng.uniform(0, 6.3, n), s, rng.normal(0, 0.3, (n, 2)))
        instanced(scene, g, soil, M, rng.uniform(0.75, 1.25, (n, 1)) * np.ones((n, 3)))

    # fallen leaves, dry and curled
    for k in range(4):
        m = sp.Mesh()
        sp.leaf_blade(m, np.random.default_rng(60 + k), np.array([0.0, 0.0, 0.0]), 0.0, 0.17, 0.12, 0.5, (14, 9),
                      tuple(sp.lin((214, 160, 120)) * 1.5))
        n = 260
        x, z = spread(n, 12.0)
        pos = np.stack([x, ground_h(x, z) + 0.022, z], 1)
        M = matrices(pos, rng.uniform(0, 6.3, n), rng.uniform(0.5, 1.2, n), rng.normal(0, 0.18, (n, 2)))
        instanced(scene, mesh_of(*m.arrays()), mats["oldleaf"], M,
                  rng.uniform(0.55, 1.1, (n, 1)) * np.array([1.0, 0.82, 0.62]))

    # weeds: small tufts of blades
    for k in range(3):
        r2 = np.random.default_rng(80 + k)
        m = sp.Mesh()
        for _ in range(26):
            a = r2.uniform(0, 6.3)
            pos, uv = sp.blade(r2.uniform(0.07, 0.19), r2.uniform(0.006, 0.012), 6, 3, r2.uniform(0.7, 1.45),
                               -r2.uniform(0.3, 1.6), 0.5, r2.uniform(-0.5, 0.5), 0.0, base_w=0.9, tip=0.5)
            p = pos.reshape(-1, 3) @ sp.rot_z(a).T
            p = p[:, [0, 2, 1]]  # the blade's up axis is the world's
            m.add(p, sp.grid_index(6, 3), uv.reshape(-1, 2), sp.lin((225, 240, 190)) * r2.uniform(0.7, 1.3))
        n = 200
        x, z = spread(n, 13.0)
        pos = np.stack([x, ground_h(x, z) - 0.005, z], 1)
        M = matrices(pos, rng.uniform(0, 6.3, n), rng.uniform(0.35, 1.15, n), rng.normal(0, 0.1, (n, 2)))
        instanced(scene, mesh_of(*m.arrays()), mats["green"], M,
                  rng.uniform(0.8, 1.2, (n, 1)) * np.ones((n, 3)))


# ── the far tree line ────────────────────────────────────────────────────────


def tree_geometry(seed, leaves=2600):
    """A broad crown as a cloud of small leaf triangles in lumps; unit height."""
    rng = np.random.default_rng(seed)
    lumps = 16
    c = rng.normal(0, 1, (lumps, 3))
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    c = c * rng.uniform(0.25, 0.85, (lumps, 1)) * np.array([0.42, 0.34, 0.42]) + np.array([0, 0.56, 0])
    r = rng.uniform(0.10, 0.20, lumps)
    which = rng.integers(0, lumps, leaves)
    d = rng.normal(0, 1, (leaves, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    centre = c[which] + d * (r[which] * rng.uniform(0.7, 1.1, leaves))[:, None]
    tri = centre[:, None, :] + rng.normal(0, 0.028, (leaves, 3, 3))
    nrm = (centre - np.array([0, 0.56, 0])) + d * 0.25
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    shade = (0.45 + 0.75 * np.clip((centre[:, 1] - 0.25) / 0.65, 0, 1)) * rng.uniform(0.7, 1.3, leaves)
    colour = np.array([0.040, 0.075, 0.024]) * shade[:, None]
    n = leaves * 3
    return mesh_of(tri.reshape(-1, 3), np.repeat(nrm, 3, 0), np.zeros((n, 2)), np.repeat(colour, 3, 0), np.arange(n))


def tree_line(scene, eye, seed=31, air=None):
    """Belts of trees on the skyline. air: the haze's colour, mixed into each belt's own material by its
    distance (for a renderer that is given no fog). Returns the meshes."""
    rng = np.random.default_rng(seed)

    def material(dist):
        mat = tp.MeshStandardMaterial()
        mat.vertex_colors = True
        mat.side = tp.Side.Double
        mat.roughness = 1.0
        if air is not None:
            k = 1.0 - math.exp(-((0.0019 * dist) ** 2))  # as GL's fog has it
            mat.color = tp.Color(1.0 - k, 1.0 - k, 1.0 - k)
            mat.emissive = tp.Color(*[float(v) * k for v in air])
        return mat

    geos = [tree_geometry(i) for i in range(5)]
    meshes = []
    for dist, count, clumps in ((195.0, 260, 9), (330.0, 420, 16), (500.0, 320, 14)):
        xs, zs, hs = [], [], []
        centres = rng.uniform(-1.0, 1.0, clumps) * dist * 0.9
        for _ in range(count):
            cx = rng.choice(centres) + rng.normal(0, dist * 0.035)
            xs.append(eye[0] + cx)
            zs.append(eye[2] - dist - 12.0 * math.sin(cx / 40.0) + rng.normal(0, 6.0))
            hs.append(rng.uniform(4.0, 11.0) * (1.0 + 0.5 * math.sin(cx / 23.0 + dist)))
        xs, zs, hs = np.array(xs), np.array(zs), np.clip(np.array(hs), 3.0, 14.0)
        which = rng.integers(0, len(geos), xs.size)
        mat = material(dist)
        for k, g in enumerate(geos):
            m = which == k
            n = int(m.sum())
            if not n:
                continue
            pos = np.stack([xs[m], -0.18 * hs[m], zs[m]], 1)
            M = matrices(pos, rng.uniform(0, 6.3, n), hs[m], np.zeros((n, 2)))
            meshes.append(instanced(scene, g, mat, M, rng.uniform(0.75, 1.25, (n, 1)) * np.ones((n, 3)),
                                    shadows=False, receive=False))
    return meshes
