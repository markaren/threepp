"""A honeybee for the close picture, about 17 mm."""

import math

import numpy as np

import threepp as tp

import sf_plant as sp


def _ellipsoid(mesh, centre, radii, colour_of, nu=24, nv=18):
    u = np.linspace(0, math.pi, nu)
    v = np.linspace(0, 2 * math.pi, nv)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    p = np.stack([np.sin(uu) * np.cos(vv), np.sin(uu) * np.sin(vv), np.cos(uu)], -1)
    colour = colour_of(p.reshape(-1, 3))
    mesh.add(p * radii + centre, sp.grid_index(nu, nv), color=colour)


def _fur(mesh, rng, centre, radii, colour, count, length):
    d = sp.normalize(rng.normal(0, 1, (count, 3)))
    root = d * radii + centre
    tip = root + sp.normalize(d + rng.normal(0, 0.35, (count, 3))) * length * rng.uniform(0.5, 1.3, (count, 1))
    side = sp.normalize(np.cross(d, rng.normal(0, 1, (count, 3)))) * 0.00009
    pos = np.stack([root - side, root + side, tip], 1).reshape(-1, 3)
    mesh.add(pos, np.arange(count * 3).reshape(-1, 3), color=colour)


def add(scene, head):
    """Stand the bee on the flower's disk, a little right of the middle and below it."""
    rng = np.random.default_rng(3)
    centre, n = head
    xax = sp.normalize(np.cross([0.0, 1.0, 0.0], n))
    yax = np.cross(n, xax)
    # on the dome, its feet on the florets' tips
    off = xax * 0.026 - yax * 0.026
    rho = np.linalg.norm(off) / 0.064
    at = centre + off + n * (float(sp.dome_z(rho, 0.064)) + 0.0125)

    body, wings = sp.Mesh(), sp.Mesh()
    dark, amber = sp.lin((24, 15, 6)), sp.lin((224, 150, 30))
    thorax, buff = np.array([0.0, 0, 0]), sp.lin((150, 108, 46))
    _ellipsoid(body, thorax, np.array([0.0027, 0.0024, 0.0023]), lambda p: np.tile(buff * 0.5, (len(p), 1)))
    _fur(body, rng, thorax, np.array([0.0027, 0.0024, 0.0023]), buff, 1400, 0.0011)
    head_at = np.array([0.0035, 0, -0.0002])
    _ellipsoid(body, head_at, np.array([0.0015, 0.0019, 0.0017]), lambda p: np.tile(dark, (len(p), 1)))
    for s in (-1, 1):
        _ellipsoid(body, head_at + [0.0005, s * 0.0014, 0.0003], np.array([0.0009, 0.0006, 0.0012]),
                   lambda p: np.tile(sp.lin((14, 8, 6)), (len(p), 1)), 12, 10)
    # the abdomen, banded, dipping behind
    belly = np.array([-0.0057, 0, -0.0006])

    def bands(p):
        k = np.floor((p[:, 0] + 1.0) * 3.4).astype(int)
        return np.where(((k % 2) == 0)[:, None], amber, dark)

    u = np.linspace(0, math.pi, 34)
    v = np.linspace(0, 2 * math.pi, 22)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    p = np.stack([np.cos(uu), np.sin(uu) * np.cos(vv), np.sin(uu) * np.sin(vv)], -1)
    taper = 1.0 - 0.25 * np.clip(-p[..., 0], 0, 1) ** 2
    q = p * np.array([0.0040, 0.0028, 0.0027]) * np.stack([np.ones_like(taper), taper, taper], -1) + belly
    body.add(q, sp.grid_index(34, 22, flip=True), color=bands(p.reshape(-1, 3)))
    _fur(body, rng, belly, np.array([0.0040, 0.0028, 0.0027]), sp.lin((170, 130, 60)), 500, 0.0006)

    def limb(points, r, colour):
        pts = np.array(points)
        t = np.linspace(0, len(pts) - 1, 9)
        path = np.stack([np.interp(t, np.arange(len(pts)), pts[:, i]) for i in range(3)], 1)
        sp.tube(body, path, np.linspace(r, r * 0.55, len(path)), 6, color=colour)

    for s in (-1, 1):
        for x, reach in ((0.0018, 0.0028), (0.0, -0.0002), (-0.0016, -0.0038)):
            limb([(x, s * 0.0014, -0.0015), (x + reach * 0.5, s * 0.0044, -0.0008),
                  (x + reach, s * 0.0052, -0.0046)], 0.00036, dark)
        limb([(0.0046, s * 0.0005, 0.0008), (0.0058, s * 0.0016, 0.0024), (0.0076, s * 0.0028, 0.0012)],
             0.00018, dark)
        # wings, swept back over the abdomen
        for length, width, spread, lift in ((0.0098, 0.0032, 0.42, 0.0040), (0.0066, 0.0022, 0.66, 0.0030)):
            t = np.linspace(0, 1, 14)
            a = np.linspace(-1, 1, 7)
            w = width * 0.5 * np.sin(math.pi * np.clip(t * 0.93 + 0.04, 0, 1)) ** 0.6
            axis = sp.normalize(np.array([-1.0, s * spread, lift / length]))
            across = sp.normalize(np.cross([0, 0, 1], axis))
            pos = (np.array([0.0004, s * 0.0012, 0.0022]) + axis * (t * length)[:, None, None]
                   + across * (w[:, None] * a[None, :])[..., None])
            wings.add(pos, sp.grid_index(14, 7), color=(0.36, 0.30, 0.20))

    group = tp.Group()
    fur = tp.MeshStandardMaterial()
    fur.vertex_colors = True
    fur.roughness = 0.55
    fur.side = tp.Side.Double
    glass = tp.MeshStandardMaterial()
    glass.vertex_colors = True
    glass.roughness = 0.12
    glass.side = tp.Side.Double
    glass.transparent = True
    glass.opacity = 0.24
    glass.depth_write = False
    for mesh, mat in ((body, fur), (wings, glass)):
        pos, nrm, uv, col, idx = mesh.arrays()
        # bee frame: x forward, y left, z up off the flower
        heading = math.radians(148.0)
        fwd = xax * math.cos(heading) + yax * math.sin(heading)
        basis = np.stack([fwd, np.cross(n, fwd), n], 1) * 1.4
        g = tp.BufferGeometry()
        g.set_attribute("position", (pos @ basis.T).astype(np.float32))
        g.set_attribute("normal", sp.normalize(nrm @ basis.T).astype(np.float32))
        g.set_attribute("color", col)
        g.set_index(idx.ravel())
        m = tp.Mesh(g, mat)
        m.cast_shadow = mat is fur
        m.receive_shadow = True
        group.add(m)
    group.position.set(*[float(v) for v in at])
    scene.add(group)
