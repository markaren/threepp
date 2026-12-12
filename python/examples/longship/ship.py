"""The longship put together: every part under one Group in her own frame (hull.py says which way it lies)."""
import math

import numpy as np

import threepp as tp

import carve
import hull
import paint
from meshkit import Kit, unit


def _geometry(P, N, I, UV=None, C=None):
    g = tp.BufferGeometry()
    g.set_attribute("position", np.asarray(P, np.float32))
    g.set_attribute("normal", np.asarray(N, np.float32))
    if UV is not None:
        g.set_attribute("uv", np.asarray(UV, np.float32))
    if C is not None:
        g.set_attribute("color", np.asarray(C, np.float32))
    g.set_index(np.asarray(I, np.uint32).reshape(-1))
    return g


def _box_uv(P, N, tile):
    """UVs for a carved thing: along its length by height, across by the side it faces."""
    a = np.abs(N)
    u = np.where(a[:, 0] > a[:, 2], P[:, 2], P[:, 0])
    return np.stack([u, P[:, 1]], 1) / tile


def quaternion(R):
    """A rotation matrix (columns the turned axes) as (x, y, z, w)."""
    R = np.asarray(R, float)
    q = np.array([1 + R[0, 0] - R[1, 1] - R[2, 2], 1 - R[0, 0] + R[1, 1] - R[2, 2], 1 - R[0, 0] - R[1, 1] + R[2, 2], 1 + R[0, 0] + R[1, 1] + R[2, 2]])
    k = int(np.argmax(q))
    s = 2 * math.sqrt(max(q[k], 1e-12))
    if k == 3:
        v = (R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], s * s / 4)
    elif k == 0:
        v = (s * s / 4, R[0, 1] + R[1, 0], R[0, 2] + R[2, 0], R[2, 1] - R[1, 2])
    elif k == 1:
        v = (R[0, 1] + R[1, 0], s * s / 4, R[1, 2] + R[2, 1], R[0, 2] - R[2, 0])
    else:
        v = (R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], s * s / 4, R[1, 0] - R[0, 1])
    return [float(x / s) for x in v]


def _place(m, at, out, spin=0.0):
    """Stand a thing that faces +z at `at`, facing `out`, turned about that axis."""
    z = unit(out)
    x = unit(np.cross([0, 1, 0], z))
    y = np.cross(z, x)
    c, s = math.cos(spin), math.sin(spin)
    m.position.set(*map(float, at))
    m.quaternion.set(*quaternion(np.stack([c * x + s * y, -s * x + c * y, z], 1)))


def build(log=print):
    rng = np.random.default_rng(793)                     # Lindisfarne
    kit = Kit()
    rivets = hull.planking(kit, rng)
    head_at, _ = hull.posts(kit)
    hull.inside(kit, rng)
    hull.spars(kit)
    tiller = hull.steering_oar(kit)
    hull.gear(kit, rng)
    ship = tp.Group()
    mats = {
        "hull": paint.wood((0.300, 0.212, 0.150), 0.66, 0.55, (0.08, 0.35)),        # tar over oak, and wet
        "timber": paint.wood((0.43, 0.325, 0.24), 0.72, 0.8, (0.08, 0.35)),
        "deck": paint.wood((0.88, 0.77, 0.65), 0.60, 0.9, (0.22, 0.28)),
        "spar": paint.wood((0.72, 0.55, 0.38), 0.78, 0.6),
        "rope": paint.rope(),
        "iron": paint.iron(),
    }
    tris = 0
    for name in kit.groups:
        mesh = tp.Mesh(kit.geometry(name), mats[name])
        mesh.name = name
        mesh.cast_shadow = mesh.receive_shadow = True
        ship.add(mesh)
        tris += sum(len(i) for i in kit.groups[name]["I"])
    # Clench nails.
    dome = tp.SphereGeometry(0.0125, 8, 5)
    nails = tp.InstancedMesh(dome, mats["iron"], len(rivets))
    M = np.tile(np.eye(4), (len(rivets), 1, 1))
    z = rivets[:, 3:]
    x = unit(np.cross(np.tile([0, 1.0, 0.1], (len(z), 1)), z))
    y = np.cross(z, x)
    M[:, :3, 0], M[:, :3, 1], M[:, :3, 2], M[:, :3, 3] = x, y, z * 0.45, rivets[:, :3]
    nails.set_matrices(M.astype(np.float32))
    ship.add(nails)
    # The dragon.
    P, N, I = carve.dragon()
    up = np.clip((P[:, 1] + 0.2) / 1.2, 0, 1)
    tone = 0.80 + 0.25 * up
    head = tp.Mesh(_geometry(P, N, I, _box_uv(P, N, 0.9), np.repeat(tone[:, None], 3, 1)), paint.wood((0.40, 0.285, 0.195), 0.58, 0.8, (0.5, 0.22)))
    head.position.set(head_at[0], head_at[1] - 0.02, head_at[2] + 0.02)
    head.rotation.x = 0.10
    head.cast_shadow = True
    ship.add(head)
    # Shields: a dished disc, its boss and its rim.
    a, r = np.linspace(0, 2 * np.pi, 49), np.linspace(0, 0.45, 9)
    R, A = np.meshgrid(r, a, indexing="ij")
    dish = lambda q: 0.045 * (1 - (q / 0.45) ** 2)
    k = Kit()
    k.grid("face", np.stack([R * np.cos(A), R * np.sin(A), dish(R)], -1), np.stack([0.5 + 0.5 * R / 0.45 * np.cos(A), 0.5 + 0.5 * R / 0.45 * np.sin(A)], -1), out=np.tile([0, 0, 1.0], R.shape + (1,)))
    k.grid("face", np.stack([R * np.cos(A), R * np.sin(A), dish(R) - 0.012], -1), np.stack([0.5 + 0.5 * R / 0.45 * np.cos(A), 0.5 + 0.5 * R / 0.45 * np.sin(A)], -1), 0.4, out=np.tile([0, 0, -1.0], R.shape + (1,)))
    t = np.linspace(0, 2 * np.pi, 49)
    k.tube("rim", np.stack([0.452 * np.cos(t), 0.452 * np.sin(t), 0 * t - 0.004], 1), 0.0125, 7, 0.4, caps=False, C=(0.55, 0.45, 0.38))
    b = np.linspace(0, np.pi / 2, 9)
    B, A2 = np.meshgrid(b, a, indexing="ij")
    k.grid("boss", np.stack([0.083 * np.sin(B) * np.cos(A2), 0.083 * np.sin(B) * np.sin(A2), 0.036 + 0.082 * np.cos(B)], -1), np.stack([A2, B], -1) * 0.2, out=(0, 0, 0))
    rr = np.linspace(0.080, 0.112, 3)
    R3, A3 = np.meshgrid(rr, a, indexing="ij")
    k.grid("boss", np.stack([R3 * np.cos(A3), R3 * np.sin(A3), 0.0 * R3 + 0.047], -1), np.stack([A3, R3 * 5], -1) * 0.2, out=np.tile([0, 0, 1.0], R3.shape + (1,)))
    face, rim, boss = k.geometry("face"), k.geometry("rim"), k.geometry("boss")
    paints = [paint.shield(0), paint.shield(1)]
    for at, out, kind, spin in hull.shields():
        g = tp.Group()
        for geo, mat in ((face, paints[kind]), (rim, mats["timber"]), (boss, mats["iron"])):
            s = tp.Mesh(geo, mat)
            s.cast_shadow = s.receive_shadow = True
            g.add(s)
        _place(g, at, out, spin)
        ship.add(g)
    # Her people: most of them low on their chests with their backs to the weather, one at the tiller.
    wool = np.array([(0.050, 0.045, 0.040), (0.078, 0.055, 0.037), (0.046, 0.050, 0.054), (0.100, 0.084, 0.063), (0.072, 0.036, 0.029), (0.052, 0.057, 0.038)])
    furs = np.array([(0.070, 0.052, 0.038), (0.030, 0.026, 0.024), (0.140, 0.120, 0.098)])
    beards = np.array([(0.120, 0.058, 0.024), (0.040, 0.027, 0.019), (0.200, 0.135, 0.070), (0.200, 0.190, 0.180)])
    cloth = paint.cloak((1, 1, 1))
    shapes = [carve.man(pose) for pose in range(3)]

    def man(pose):
        P, N, I, part = shapes[pose]
        mix = np.stack([wool[rng.integers(len(wool))], furs[rng.integers(len(furs))], np.array([0.30, 0.165, 0.105]), beards[rng.integers(len(beards))]]) * rng.uniform(1.25, 1.75, (4, 1))
        low = 1.0 - 0.45 * np.clip(1 - P[:, 1:2] / 0.35, 0, 1) * (part[:, None] == 0)      # wet and dirty at the hem
        m = tp.Mesh(_geometry(P, N, I, _box_uv(P, N, 0.28), mix[part] * low), cloth)
        m.cast_shadow = m.receive_shadow = True
        return m

    crew = []
    for side in (-1, 1):
        for z in (-5.5, -4.5, -3.5, -2.5, 2.5, 3.5, 4.5, 5.5):
            if rng.random() < (0.30 if side > 0 else 0.12):
                continue
            x = side * (hull.at_height(hull.DECK + 0.1, z) - 0.36)
            m = man(int(rng.integers(0, 2)))
            m.position.set(x, hull.DECK + 0.03, z + rng.normal(0, 0.05))
            m.rotation.y = -side * math.pi / 2 + rng.normal(0, 0.45)
            s = rng.uniform(0.96, 1.06)
            m.scale.set(s, s * rng.uniform(0.97, 1.03), s)
            ship.add(m)
            crew.append(m)
    helm = man(2)
    helm.position.set(float(tiller[0]) + 0.16, hull.DECK + 0.30, float(tiller[2]) - 0.42)
    helm.rotation.y = 0.10
    ship.add(helm)
    crew.append(helm)
    log(f"ship: {tris} triangles of timber, {len(rivets)} nails, {len(crew)} aboard")
    return ship, dict(mats=mats, crew=crew, tiller=tiller)
