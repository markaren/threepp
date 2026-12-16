"""Build the TP-UTV sport side-by-side in Blender from utv_spec.json and export utv.glb.

Blender is a build tool only; threepp loads the .glb and python/examples/rigs/utv_rig.py poses its
nodes every frame with utv_kinematics.UtvKinematics.pose().

Headless (through the machine's GPU queue):
    python ../../../scripts/gpu_run.py --lock blender --label utv_model -- \
        "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" --background --factory-startup \
        --python build_utv_blender.py -- --spec utv_spec.json --out utv.glb [--check] [--stills out]
    python build_utv_blender.py --sheet out      (plain Python + PIL: front-3/4 still beside the reference)

FRAME AND NODES
---------------
All geometry is authored in the spec frame (+Y up, +Z ahead, +X = the car's left, metres, origin on
the ground under mid-wheelbase at static ride), LEFT corners first, mirrored x -> -x for the right,
then moved into each node's local frame with the inverse of the node's rest transform from
UtvKinematics.static_nodes(). The glTF exporter's Y-up conversion maps Blender's Z-up straight back,
so the .glb's numbers are the spec's numbers. Node contract: utv_kinematics' docstring; every node
is one mesh object (one primitive per material) directly under the root `utv` (identity).

Links (tie_rod, axle, rod_upper, rod_lower, spring) run along local +Y from 0 to their rest length;
shock_body hangs from its top eye along +Y (spec coilover.body_length), shock_shaft stands on its
bottom eye along +Y (rest eye-to-eye - body_length + 0.10, so it stays inside the body over the
whole travel).

Two nodes of the body's frame: `body` (everything sprung) and `driver` (a seated driver; the only node
utv_kinematics does not know: the game parents it to the car's root and hides it for the cockpit camera).
Panels are facets with bevelled edges (Part.hard / Part.shell) and face-weighted normals; a material whose
name holds "paint" is recoloured by the game, so nothing else may use that word.

After export the .glb is re-imported into an empty scene and every node is asserted (name exactly
once, transform within 1e-4). --check poses the re-imported nodes at the travel extremes and prints
a BVH overlap table; --stills renders daylight EEVEE stills of the .glb with the panels in signal orange.
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

TAU = 2.0 * math.pi


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- 4x4 matrices in the spec frame
def mat(R=None, t=(0.0, 0.0, 0.0)):
    M = np.eye(4)
    if R is not None:
        M[:3, :3] = R
    M[:3, 3] = t
    return M


def rot(axis, ang):
    from utv_kinematics import qaxis, qmat
    return mat(qmat(qaxis(axis, ang)))


def tr(x, y, z):
    return mat(t=(x, y, z))


def basis_y(d, ref=(1.0, 0.0, 0.0)):
    """Rotation whose local +Y is d and local +Z the ref made square to it."""
    y = unit(d)
    r = np.asarray(ref, float)
    if abs(float(r @ y)) > 0.95:
        r = np.array([0.0, 0.0, 1.0]) if abs(y[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    z = unit(r - (r @ y) * y)
    return np.column_stack([np.cross(y, z), y, z])


def apply(M, v):
    v = np.asarray(v, float).reshape(-1, 3)
    return v @ M[:3, :3].T + M[:3, 3]


Y2X = rot((0, 0, 1), -math.pi / 2)      # local +Y -> +X (revolved parts of the wheel)
Y2Z = rot((1, 0, 0), math.pi / 2)       # local +Y -> +Z


# ---------------------------------------------------------------- mesh accumulator
class Part:
    """Polygons with a material name per face."""

    def __init__(self):
        self.V, self.F, self.M, self.n = [], [], [], 0

    def add(self, vf, mat_name, M=None):
        """mat_name: one name, or one per face."""
        v, f = vf
        v = np.asarray(v, float).reshape(-1, 3)
        if M is not None:
            v = apply(M, v)
        self.V.append(v)
        self.F += [[i + self.n for i in face] for face in f]
        self.M += list(mat_name) if isinstance(mat_name, (list, tuple)) else [mat_name] * len(f)
        self.n += len(v)
        return self

    def hard(self, vf, mat_name, w=0.003, M=None, angle=13.0):
        """A closed faceted solid with its hard edges bevelled by w."""
        mats = list(mat_name) if isinstance(mat_name, (list, tuple)) else [mat_name] * len(vf[1])
        if w > 0.0:
            vf, mats = bevelled(vf, mats, w, angle=angle)
        return self.add(vf, mats, M)

    def shell(self, V, F, t, hint, mat_name, inner, w=0.003):
        """An open panel given thickness: mat_name outside (one, or one per face) and on its cut edges, inner inside."""
        F, outer = facet(V, F, list(mat_name) if isinstance(mat_name, (list, tuple)) else [mat_name] * len(F), hint)
        V2, F2, n, _ = solidify(V, F, t, hint)
        owner = {}
        for f, m in zip(F2[:n], outer):
            for i in range(len(f)):
                owner[(f[i], f[(i + 1) % len(f)])] = m
        mats = outer + [inner] * n + [owner[(f[1], f[0])] for f in F2[2 * n:]]
        return self.hard((V2, F2), mats, min(w, 0.42 * t), angle=8.0)

    def decal(self, pts, mat_name, hint, t=0.0014):
        """A thin plate lying on a facet (a painted graphic as geometry)."""
        P = [np.asarray(p, float) for p in pts]
        n = unit(np.cross(P[1] - P[0], P[2] - P[0]))
        n = -n if n @ np.asarray(hint, float) < 0 else n
        return self.add(loft([[p - n * 0.0015 for p in P], [p + n * t for p in P]]), mat_name)

    def bolt(self, p, n, r, mat_name, M=None):
        B = mat(basis_y(n), p)
        return self.add(revolve([(r * 1.25, -0.002), (r * 1.25, r * 0.22), (r * 0.80, r * 0.30), (r * 0.72, r * 0.70)], 8),
                        mat_name, B if M is None else M @ B)

    def mesh_patch(self, quad, hint, depth, cell, mat_name):
        """A woven grille across a quad's opening, depth behind it, with a thin frame lap."""
        q = [np.asarray(p, float) for p in quad]
        n = unit(np.cross(q[1] - q[0], q[3] - q[0]))
        n = -n if n @ np.asarray(hint, float) < 0 else n
        c = sum(q) / 4
        q = [p - n * depth + 0.10 * (p - c) for p in q]
        P = lambda u, v: (1 - u) * (1 - v) * q[0] + u * (1 - v) * q[1] + u * v * q[2] + (1 - u) * v * q[3]      # noqa: E731
        Lu, Lv = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
        for sgn, dz in ((1, 0.0), (-1, 0.002)):
            k = -Lv + cell
            while k < Lu:
                a, b = (max(0.0, k), max(0.0, -k)), (min(Lu, k + Lv), min(Lv, Lu - k))
                if b[0] - a[0] > 0.2 * cell:
                    uv = [(p[0] / Lu, p[1] / Lv if sgn > 0 else 1 - p[1] / Lv) for p in (a, b)]
                    self.add(sweep([P(*uv[0]) - n * dz, P(*uv[1]) - n * dz], r=0.0026, n=4, up=n), mat_name)
                k += cell
        return self

    def merge(self, other, M=None):
        if other.n:
            self.add((other.verts(), other.F), None, M)
            self.M[-len(other.F):] = other.M
        return self

    def verts(self):
        return np.concatenate(self.V) if self.V else np.zeros((0, 3))

    def transformed(self, M):
        p = Part()
        p.V, p.F, p.M, p.n = [apply(M, self.verts())], [list(f) for f in self.F], list(self.M), self.n
        return p

    def mirrored(self):
        p = self.transformed(np.diag([-1.0, 1.0, 1.0, 1.0]))
        p.F = [f[::-1] for f in p.F]
        return p


# ---------------------------------------------------------------- primitives -> (verts, faces)
def revolve(prof, n=24, closed=False, caps=True, a0=0.0):
    """Profile [(r, y)] revolved about +Y. closed=True joins the last profile point to the first."""
    v, f = [], []
    m = len(prof)
    for (r, y) in prof:
        for i in range(n):
            a = a0 + TAU * i / n
            v.append((r * math.cos(a), y, r * math.sin(a)))
    for j in range(m if closed else m - 1):
        j2 = (j + 1) % m
        for i in range(n):
            i2 = (i + 1) % n
            f.append((j * n + i, j * n + i2, j2 * n + i2, j2 * n + i))
    if caps and not closed:
        if prof[0][0] > 1e-9:
            f.append(tuple(reversed(range(n))))
        if prof[-1][0] > 1e-9:
            f.append(tuple((m - 1) * n + i for i in range(n)))
    return v, f


def cyl(r, y0, y1, n=16):
    return revolve([(r, y0), (r, y1)], n)


def box(c, s):
    hx, hy, hz = 0.5 * s[0], 0.5 * s[1], 0.5 * s[2]
    cx, cy, cz = c
    v = [(cx + x, cy + y, cz + z) for (x, y, z) in
         [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
          (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5)]
    return v, f


def loft(secs, caps=True, closed=False):
    """Sections of equal point count (each a closed polygon) joined in order."""
    S = [np.asarray(s, float) for s in secs]
    k = len(S[0])
    v = np.concatenate(S)
    f = []
    m = len(S)
    for j in range(m if closed else m - 1):
        j2 = (j + 1) % m
        for i in range(k):
            i2 = (i + 1) % k
            f.append((j * k + i, j * k + i2, j2 * k + i2, j2 * k + i))
    if caps and not closed:
        f.append(tuple(reversed(range(k))))
        f.append(tuple((m - 1) * k + i for i in range(k)))
    return v, f


def extrude(poly, z0, z1):
    """Polygon [(x, y)] extruded along +Z."""
    return loft([[(x, y, z0) for (x, y) in poly], [(x, y, z1) for (x, y) in poly]])


def circle2(r, n):
    return [(r * math.cos(TAU * i / n), r * math.sin(TAU * i / n)) for i in range(n)]


def rrect2(w, h, rad, nc=3):
    """Rounded rectangle w x h centred on 0, corner radius rad."""
    pts = []
    for (cx, cy, a0) in ((w / 2 - rad, h / 2 - rad, 0.0), (-w / 2 + rad, h / 2 - rad, 90.0),
                         (-w / 2 + rad, -h / 2 + rad, 180.0), (w / 2 - rad, -h / 2 + rad, 270.0)):
        for k in range(nc + 1):
            a = math.radians(a0 + 90.0 * k / nc)
            pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
    return pts


def chaikin(pts, it=2):
    """Corner-cutting smoothing of a closed 2D polygon (point count doubles per pass)."""
    P = [np.asarray(p, float) for p in pts]
    for _ in range(it):
        Q = []
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            Q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        P = Q
    return [tuple(p) for p in P]


def fillet(path, rad, seg=5):
    """Round a polyline's inner corners with arcs of radius rad (bent tubing)."""
    P = [np.asarray(p, float) for p in path]
    if len(P) < 3:
        return P
    out = [P[0]]
    for i in range(1, len(P) - 1):
        a, b, c = P[i - 1], P[i], P[i + 1]
        u, w = unit(a - b), unit(c - b)
        ang = math.acos(max(-1.0, min(1.0, float(u @ w))))
        if ang > math.pi - 1e-3:
            out.append(b)
            continue
        d = min(rad / math.tan(ang / 2), 0.45 * np.linalg.norm(a - b), 0.45 * np.linalg.norm(c - b))
        p0, p1 = b + u * d, b + w * d
        for k in range(seg + 1):
            t = k / seg
            q = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * b + t * t * p1   # quadratic: close to an arc
            out.append(q)
    out.append(P[-1])
    return out


def sweep(path, prof=None, r=0.02, n=12, caps=True, closed=False, up=None, scale=None):
    """A section (2D points in the (N, B) plane; a circle of radius r by default) swept along a
    polyline with parallel-transported frames. up: hint for the first N. scale: per-point factor."""
    P = np.asarray(path, float)
    m = len(P)
    prof = prof if prof is not None else circle2(r, n)
    T = []
    for i in range(m):
        if closed:
            t = P[(i + 1) % m] - P[i - 1]
        elif i == 0:
            t = P[1] - P[0]
        elif i == m - 1:
            t = P[-1] - P[-2]
        else:
            t = unit(P[i + 1] - P[i]) + unit(P[i] - P[i - 1])
        T.append(unit(t))
    a = np.asarray(up, float) if up is not None else (np.array([0.0, 1.0, 0.0]) if abs(T[0][1]) < 0.9
                                                      else np.array([1.0, 0.0, 0.0]))
    N = unit(a - (a @ T[0]) * T[0])
    secs = []
    for i in range(m):
        if i > 0:
            N = N - (N @ T[i]) * T[i]
            N = unit(N)
        B = np.cross(T[i], N)
        s = 1.0 if scale is None else scale[i]
        secs.append([P[i] + s * (u * N + w * B) for (u, w) in prof])
    return loft(secs, caps=caps, closed=closed)


def tube(p0, p1, r, n=12):
    return sweep([p0, p1], r=r, n=n)


def helix(R, wire, L, turns, n_per=28, nw=8):
    """Coil spring along +Y from 0 to L: closed, ground ends (half a dead turn each)."""
    dead = 0.6
    tot = turns + 2 * dead
    N = int(tot * n_per)
    pts = []
    for i in range(N + 1):
        t = i / N * tot
        if t < dead:
            y = wire
        elif t > tot - dead:
            y = L - wire
        else:
            y = wire + (L - 2 * wire) * (t - dead) / (tot - 2 * dead)
        a = TAU * t
        pts.append((R * math.cos(a), y, R * math.sin(a)))
    return sweep(pts, r=wire, n=nw, up=(0, 1, 0))


def torus(R, r, n=24, m=8):
    """Ring of radius R about +Y, wire radius r."""
    return sweep([(R * math.cos(TAU * i / n), 0.0, R * math.sin(TAU * i / n)) for i in range(n)], r=r, n=m, closed=True,
                 up=(0, 1, 0))


def resample(path, n):
    """A polyline's n points at even spacing."""
    P = np.asarray(path, float)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    return [np.array([np.interp(t, s, P[:, k]) for k in range(3)]) for t in np.linspace(0.0, s[-1], n)]


def rot_about(p, axis, ang):
    return tr(*p) @ rot(axis, ang) @ tr(*(-np.asarray(p, float)))


def grid(G, holes=()):
    """Rows of points -> (verts, quads); holes: (row, column) cells left open."""
    m = len(G[0])
    V = np.array([p for row in G for p in row], float)
    F = [(i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j)
         for i in range(len(G) - 1) for j in range(m - 1) if (i, j) not in holes]
    return V, F


def facet(V, F, mats, hint, tol=4e-4):
    """Twisted quads split along the diagonal that stands proud on the outside, so both skins of a panel (and
    its mirror image) fold the same way. Returns (faces, mats)."""
    V = np.asarray(V, float)
    F2, M2 = [], []
    for f, m in zip(F, mats):
        if len(f) == 4:
            P = V[list(f)]
            n = np.cross(P[2] - P[0], P[3] - P[1])
            if np.linalg.norm(n) > 1e-12:
                n = unit(n)
                n = n if n @ np.asarray(hint(P.mean(0)) if callable(hint) else hint, float) > 0 else -n
                h = 0.5 * (P[0] + P[2] - P[1] - P[3]) @ n
                if abs(h) > tol:
                    a, b, c, d = f
                    F2 += [(a, b, c), (a, c, d)] if h > 0 else [(a, b, d), (b, c, d)]
                    M2 += [m, m]
                    continue
        F2.append(tuple(f))
        M2.append(m)
    return F2, M2


def solidify(V, F, t, hint):
    """An open panel (verts, faces) given thickness t on the side away from hint (a direction, or a function
    of the face's centre): a closed shell. Returns (verts, faces, n): the first n faces are the outer skin."""
    V = np.asarray(V, float)
    used = sorted({i for f in F for i in f})
    remap = {a: k for k, a in enumerate(used)}
    V = V[used]
    F = [[remap[i] for i in f] for f in F]
    fn, out = [], []
    for f in F:
        P = V[f]
        n = np.zeros(3)
        for i in range(len(f)):
            n += np.cross(P[i], P[(i + 1) % len(f)])
        n = unit(n)
        d = np.asarray(hint(P.mean(0)) if callable(hint) else hint, float)
        if n @ d < 0:
            f, n = f[::-1], -n
        out.append(list(f))
        fn.append(n)
    vn = np.zeros_like(V)
    for f, n in zip(out, fn):
        for i in f:
            vn[i] += n
    vn = np.array([unit(v) for v in vn])
    c = np.zeros(len(V))
    k = np.zeros(len(V))
    for f, n in zip(out, fn):
        for i in f:
            c[i] += vn[i] @ n
            k[i] += 1
    W = V - vn * (t / np.maximum(c / k, 0.5))[:, None]
    m = len(V)
    edges = {(f[i], f[(i + 1) % len(f)]) for f in out for i in range(len(f))}
    side = [(b, a, a + m, b + m) for (a, b) in edges if (b, a) not in edges]
    return np.concatenate([V, W]), out + [[i + m for i in f[::-1]] for f in out] + [list(s) for s in side], len(out), edges


def bevelled(vf, mats, w, seg=1, angle=13.0):
    """Bevel every edge sharper than angle of a closed mesh (bmesh): hard panel edges catch the light."""
    import bmesh
    v, f = vf
    names = sorted(set(mats))
    bm = bmesh.new()
    bv = [bm.verts.new(tuple(map(float, p))) for p in v]
    for face, m in zip(f, mats):
        try:
            bm.faces.new([bv[i] for i in face]).material_index = names.index(m)
        except ValueError:
            pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ed = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > math.radians(angle)]
    if ed:
        bmesh.ops.bevel(bm, geom=ed, offset=w, offset_type="OFFSET", segments=seg, profile=0.5, affect="EDGES",
                        clamp_overlap=True, material=-1)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=2e-5)
    bm.verts.index_update()
    V = [tuple(q.co) for q in bm.verts]
    F = [[q.index for q in fc.verts] for fc in bm.faces]
    M = [names[fc.material_index] for fc in bm.faces]
    bm.free()
    return (V, F), M


# ---------------------------------------------------------------- materials (linear RGB, PBR)
MATERIALS = {
    "paint_graphite": dict(color=(0.030, 0.029, 0.028), metallic=0.0, roughness=0.36),
    "trim_red": dict(color=(0.38, 0.014, 0.010), metallic=0.0, roughness=0.40),
    "powder_black": dict(color=(0.013, 0.013, 0.014), metallic=0.0, roughness=0.50),
    "plastic_black": dict(color=(0.018, 0.018, 0.018), metallic=0.0, roughness=0.72),
    "rubber": dict(color=(0.016, 0.016, 0.016), metallic=0.0, roughness=0.92),
    "rim_black": dict(color=(0.020, 0.020, 0.021), metallic=0.0, roughness=0.42),
    "rim_ring": dict(color=(0.09, 0.09, 0.095), metallic=0.85, roughness=0.38),
    "steel": dict(color=(0.55, 0.55, 0.55), metallic=1.0, roughness=0.42),
    "chrome": dict(color=(0.85, 0.85, 0.86), metallic=1.0, roughness=0.12),
    "anodised_black": dict(color=(0.022, 0.022, 0.024), metallic=0.7, roughness=0.32),
    "gold": dict(color=(0.80, 0.52, 0.18), metallic=1.0, roughness=0.30),
    "spring_red": dict(color=(0.55, 0.020, 0.014), metallic=0.0, roughness=0.32),
    "cast_grey": dict(color=(0.10, 0.10, 0.10), metallic=0.6, roughness=0.55),
    "alu": dict(color=(0.40, 0.40, 0.42), metallic=1.0, roughness=0.45),
    "seat_vinyl": dict(color=(0.016, 0.016, 0.017), metallic=0.0, roughness=0.55),
    "seat_fabric": dict(color=(0.045, 0.045, 0.047), metallic=0.0, roughness=0.95),
    "harness": dict(color=(0.022, 0.022, 0.024), metallic=0.0, roughness=0.75),
    "lens_dark": dict(color=(0.01, 0.01, 0.012), metallic=0.0, roughness=0.06),
    "led_white": dict(color=(0.9, 0.92, 1.0), metallic=0.0, roughness=0.2, emissive=(0.9, 0.95, 1.0), strength=3.5),
    "led_red": dict(color=(0.6, 0.02, 0.01), metallic=0.0, roughness=0.2, emissive=(1.0, 0.018, 0.006), strength=2.2),
    "trim_white": dict(color=(0.72, 0.72, 0.70), metallic=0.0, roughness=0.38),
    "lens_red": dict(color=(0.16, 0.006, 0.005), metallic=0.0, roughness=0.10),
    "webbing_red": dict(color=(0.40, 0.016, 0.012), metallic=0.0, roughness=0.80),
    "flag_orange": dict(color=(0.85, 0.16, 0.01), metallic=0.0, roughness=0.75),
    "suit_light": dict(color=(0.50, 0.52, 0.55), metallic=0.0, roughness=0.85),
    "suit_black": dict(color=(0.018, 0.018, 0.021), metallic=0.0, roughness=0.75),
    "suit_orange": dict(color=(0.62, 0.085, 0.010), metallic=0.0, roughness=0.60),
    "glove_black": dict(color=(0.015, 0.015, 0.016), metallic=0.0, roughness=0.80),
    "helmet_white": dict(color=(0.78, 0.78, 0.76), metallic=0.0, roughness=0.22),
    "visor_smoke": dict(color=(0.006, 0.007, 0.010), metallic=0.0, roughness=0.05),
    "screen": dict(color=(0.005, 0.006, 0.008), metallic=0.0, roughness=0.08),
}


def make_materials():
    import bpy
    mats = {}
    for name, d in MATERIALS.items():
        m = bpy.data.materials.new(name)
        try:
            m.use_nodes = True
        except Exception:
            pass
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        c = d["color"]
        bsdf.inputs["Base Color"].default_value = (c[0], c[1], c[2], 1.0)
        bsdf.inputs["Metallic"].default_value = d["metallic"]
        bsdf.inputs["Roughness"].default_value = d["roughness"]
        if "emissive" in d:
            e = d["emissive"]
            bsdf.inputs["Emission Color"].default_value = (e[0], e[1], e[2], 1.0)
            bsdf.inputs["Emission Strength"].default_value = d["strength"]
        mats[name] = m
    return mats


# ================================================================ the car
EXTRA_NODES = ("driver",)         # beside utv_kinematics' nodes: the seated driver, in the body's frame


def all_nodes(rest):
    """The kinematics' rest nodes plus the builder's own, which sit at the body's frame (identity)."""
    out = dict(rest)
    for name in EXTRA_NODES:
        out[name] = tuple(np.copy(v) for v in rest["body"])
    return out


class Builder:
    def __init__(self, spec):
        from utv_kinematics import UtvKinematics
        self.spec = spec
        self.k = UtvKinematics(spec)
        self.rest = all_nodes(self.k.static_nodes())
        self.parts = {}            # node name -> Part in the WORLD (spec) frame at rest

    def P(self, name):
        if name not in self.parts:
            self.parts[name] = Part()
        return self.parts[name]

    def node_matrix(self, name):
        from utv_kinematics import qmat
        p, q, _ = self.rest[name]
        return mat(qmat(q), p)

    def both(self, name_l, part_l):
        """Add a left-side world part to node name_l (…_FL/_RL) and its mirror to the right twin."""
        self.P(name_l).merge(part_l)
        name_r = name_l[:-1] + "R"
        self.P(name_r).merge(part_l.mirrored())

    def body_sym(self, part_l):
        b = self.P("body")
        b.merge(part_l)
        b.merge(part_l.mirrored())

    # ------------------------------------------------------------ wheel (left, hub frame, axis +X)
    def tyre_profile(self):
        w = self.spec["wheels"]
        R = float(w["tyre_radius"])
        lug = 0.024
        rc = R - lug
        half = [(0.100, 0.180), (0.107, 0.195), (0.116, 0.220), (0.123, 0.250), (0.127, 0.280),
                (0.128, 0.303), (0.126, 0.322), (0.121, 0.338), (0.113, 0.351), (0.102, 0.361),
                (0.087, 0.368), (0.066, rc - 0.003), (0.044, rc - 0.001), (0.022, rc), (0.0, rc + 0.0005)]
        pts = [(-x, r) for (x, r) in half] + [(x, r) for (x, r) in reversed(half[:-1])]
        P = np.array(pts)
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        s -= s[len(half) - 1]                      # u = 0 at the crown centre, < 0 toward -x
        return P, s, R, lug

    def tyre(self):
        P, s, R, lug = self.tyre_profile()
        part = Part()
        # carcass: profile (x, r) -> revolve about X. Closed by a line under the bead (inside the rim).
        n = 192
        prof = [(r, x) for (x, r) in P]
        part.add(revolve(prof, n, closed=True), "rubber", Y2X)

        def at(u):
            x = np.interp(u, s, P[:, 0])
            r = np.interp(u, s, P[:, 1])
            i = int(np.clip(np.searchsorted(s, u) - 1, 0, len(s) - 2))
            t = unit(P[i + 1] - P[i])
            nrm = np.array([-t[1], t[0]])         # outward (profile runs -x -> +x over the top)
            if nrm[1] < 0 and abs(u) < 0.05:
                nrm = -nrm
            return x, r, nrm

        def pt(u, th, h):
            x, r, nrm = at(u)
            xx, rr = x + h * nrm[0], r + h * nrm[1]
            return (xx, rr * math.cos(th), rr * math.sin(th))

        pitches = 20
        dp = TAU / pitches

        def lug_block(u0, u1, thc, dth, h0, h1, slope, ns):
            """A chunky lug from u0 to u1 (|u0|<|u1|, same sign), centred on thc - slope*|u|/R."""
            secs = []
            us = np.linspace(u0, u1, ns + 1)
            sg = 1.0 if u1 > 0 else -1.0
            ins = 0.005
            for j, u in enumerate(us):
                f = j / ns
                h = h0 + (h1 - h0) * f
                c = thc - slope * abs(u) / R
                hw = 0.5 * dth
                ue = u
                if j == 0:
                    ue = u + sg * ins
                if j == ns:
                    ue = u - sg * ins
                rr = R - lug + h
                di = ins / rr
                um = 0.5 * (u + ue)
                sec = [pt(u, c - hw, -0.004), pt(u, c + hw, -0.004),
                       pt(u, c + hw - 0.15 * di, 0.55 * h), pt(um, c + hw - 0.6 * di, 0.92 * h),
                       pt(ue, c + hw - 1.3 * di, h), pt(ue, c - hw + 1.3 * di, h),
                       pt(um, c - hw + 0.6 * di, 0.92 * h), pt(u, c - hw + 0.15 * di, 0.55 * h)]
                secs.append(sec)
            return loft(secs)

        for k in range(pitches):
            th = k * dp
            for side in (-1, 1):
                o = th + (0.5 * dp if side > 0 else 0.0)
                # centre block (staggered rows), chevron tip forward at the crown
                part.add(lug_block(side * 0.006, side * 0.062, o + 0.25 * dp, 0.050 / R, lug, lug, 0.55, 4),
                         "rubber")
                # shoulder lug wrapping onto the sidewall, long and short alternately
                ext = 0.165 if k % 2 == 0 else 0.146
                part.add(lug_block(side * 0.072, side * ext, o - 0.02 * dp, 0.058 / R, lug, 0.012, 0.45, 12),
                         "rubber")
                # low sidewall bar between the shoulder lugs
                part.add(lug_block(side * 0.150, side * 0.182, o + 0.45 * dp, 0.030 / R, 0.006, 0.005, 0.0, 2),
                         "rubber")
        # rim guard ring on both sidewalls just above the bead
        for sx in (-1.0, 1.0):
            ring = [(0.190, sx * 0.103), (0.197, sx * 0.113), (0.209, sx * 0.120), (0.216, sx * 0.118),
                    (0.214, sx * 0.109), (0.196, sx * 0.100)]
            part.add(revolve(ring, n, closed=True), "rubber", Y2X)
        return part

    def rim(self):
        w = self.spec["wheels"]
        rr = float(w["rim_radius"])
        hw = 0.5 * float(w["rim_width"])
        rb = float(w["beadlock_ring_radius"])
        part = Part()
        # barrel (closed section): inner flange, bead seat, drop centre, outer lip
        prof = [(rr + 0.012, -hw - 0.003), (rr + 0.012, -hw + 0.006), (rr, -hw + 0.012), (rr - 0.002, -0.03),
                (rr - 0.010, -0.015), (rr - 0.010, 0.02), (rr, 0.035), (rr, hw - 0.004),
                (rr - 0.008, hw + 0.002), (rr - 0.018, hw + 0.002), (rr - 0.018, -hw - 0.003)]
        part.add(revolve(prof, 72, closed=True), "rim_black", Y2X)
        # beadlock ring on the outer lip + its bolt heads
        ring = [(rr - 0.014, hw - 0.001), (rb - 0.002, hw - 0.001), (rb, hw + 0.004), (rb - 0.001, hw + 0.016),
                (rr - 0.012, hw + 0.016)]
        part.add(revolve(ring, 72, closed=True), "rim_ring", Y2X)
        nb = 24
        for i in range(nb):
            a = TAU * (i + 0.5) / nb
            rb_ = 0.5 * (rr + rb) + 0.004
            M = tr(hw + 0.016, rb_ * math.cos(a), rb_ * math.sin(a)) @ Y2X
            part.add(revolve([(0.0065, 0.0), (0.0065, 0.004), (0.004, 0.0065)], 6, a0=a), "steel", M)
        # hub face and centre cap
        part.add(revolve([(0.030, 0.028), (0.098, 0.028), (0.098, 0.046), (0.086, 0.056), (0.030, 0.056)],
                         48, closed=True), "rim_black", Y2X)
        part.add(revolve([(0.040, 0.050), (0.040, 0.062), (0.030, 0.070), (0.018, 0.072)], 32), "rim_ring", Y2X)
        # lug nuts on the 4/156 circle
        for i in range(4):
            a = TAU * i / 4 + math.pi / 4
            M = tr(0.056, 0.078 * math.cos(a), 0.078 * math.sin(a)) @ Y2X
            part.add(revolve([(0.0115, 0.0), (0.0115, 0.014), (0.007, 0.019)], 6), "steel", M)
        # 6 split spokes, dished from the hub (x 0.04) out to the outer lip (x hw - 0.01)
        ns = 6
        for i in range(ns):
            for twin in (-1, 1):
                a = TAU * i / ns + twin * 0.085
                secs = []
                for j, rho in enumerate(np.linspace(0.080, rr - 0.012, 6)):
                    f = j / 5
                    x_front = 0.052 + (hw - 0.012 - 0.052) * f ** 1.4
                    a_j = a + twin * 0.10 * f
                    wdt = 0.016 + 0.010 * f ** 3
                    dep = 0.020 + 0.008 * f
                    e_r = np.array([0.0, math.cos(a_j), math.sin(a_j)])
                    e_t = np.array([0.0, -math.sin(a_j), math.cos(a_j)])
                    c = np.array([x_front, 0, 0]) + rho * e_r
                    secs.append([c + e_t * wdt * 0.6 + np.array([0.003, 0, 0]),
                                 c - e_t * wdt * 0.6 + np.array([0.003, 0, 0]),
                                 c - e_t * wdt - np.array([dep * 0.5, 0, 0]),
                                 c - e_t * wdt * 0.7 - np.array([dep, 0, 0]),
                                 c + e_t * wdt * 0.7 - np.array([dep, 0, 0]),
                                 c + e_t * wdt - np.array([dep * 0.5, 0, 0])])
                part.add(loft(secs), "rim_black")
        # brake disc + hat
        part.add(revolve([(0.066, -0.041), (0.128, -0.041), (0.128, -0.029), (0.066, -0.029)], 64, closed=True),
                 "steel", Y2X)
        part.add(revolve([(0.050, -0.034), (0.072, -0.034), (0.072, 0.029), (0.050, 0.029)], 32, closed=True),
                 "cast_grey", Y2X)
        return part

    def wheels(self):
        tyre = self.tyre()
        rim = self.rim()
        w = Part().merge(tyre).merge(rim)
        for c in ("FL", "RL"):
            hub = self.k.corner[c]["hub"]
            self.both(f"wheel_{c}", w.transformed(tr(*hub)))

    # ------------------------------------------------------------ coil-overs (local frames)
    def coilovers(self):
        co = self.spec["suspension"]["coilover"]
        rb, rs = float(co["body_radius"]), float(co["shaft_radius"])
        Rs, wire = float(co["spring_radius"]), 0.5 * float(co["spring_wire"])
        turns = int(co["spring_turns"])
        Lb = float(co["body_length"])
        for c in ("FL", "RL"):
            d = self.k.corner[c]
            top, bot = d["shock_top"], d["shock_bottom"]
            eye2eye = float(np.linalg.norm(top - bot))
            seat_top = float(co["spring_seat_from_top"])
            seat_bot = float(co["spring_seat_from_bottom"])
            # where is inboard in the body's local frame? (reservoir goes there)
            Mb = self.node_matrix(f"shock_body_{c}")
            inb = Mb[:3, :3].T @ np.array([-1.0, 0.25, 0.0])
            inb[1] = 0.0
            inb = unit(inb)
            body = Part()
            eye = rot((0, 0, 1), math.pi / 2)            # eye bolt along local X
            body.add(revolve([(0.018, -0.016), (0.018, 0.016)], 16), "anodised_black", eye)
            body.add(revolve([(0.010, -0.0161), (0.010, 0.0161)], 12), "steel", eye)
            body.add(revolve([(0.016, 0.012), (0.024, 0.022), (rb + 0.005, 0.030), (rb + 0.005, 0.060),
                              (rb, 0.064)], 24), "anodised_black")
            body.add(revolve([(rb, 0.060), (rb, Lb - 0.012), (rb - 0.004, Lb - 0.004), (rs + 0.004, Lb)], 24),
                     "anodised_black")
            body.add(revolve([(rb + 0.002, Lb - 0.030), (rb + 0.002, Lb - 0.016)], 24), "gold")
            # upper spring seat (its underside at seat_top) + preload ring
            body.add(revolve([(rb + 0.003, seat_top - 0.022), (Rs + 0.010, seat_top - 0.012),
                              (Rs + 0.012, seat_top - 0.006), (Rs + 0.012, seat_top)], 32), "anodised_black")
            body.add(revolve([(rb + 0.006, seat_top - 0.036), (rb + 0.006, seat_top - 0.022)], 24), "rim_ring")
            # piggyback reservoir beside the top, outside the spring
            off = Rs + wire + 0.004 + 0.022
            cpos = inb * off
            Mr = tr(cpos[0], 0.0, cpos[2])
            body.add(revolve([(0.022, -0.010), (0.022, 0.150), (0.019, 0.156)], 20), "anodised_black", Mr)
            body.add(revolve([(0.0225, -0.026), (0.0225, -0.008), (0.016, -0.004)], 20), "gold", Mr)
            body.add(sweep([(0, 0.035, 0), (cpos[0], 0.035, cpos[2])], r=0.014, n=10), "anodised_black")
            self.both(f"shock_body_{c}", body.transformed(Mb))
            # shaft (bottom eye, chrome shaft, lower seat)
            Ls = eye2eye - Lb + 0.10
            sh = Part()
            sh.add(revolve([(0.018, -0.016), (0.018, 0.016)], 16), "anodised_black", eye)
            sh.add(revolve([(0.010, -0.0161), (0.010, 0.0161)], 12), "steel", eye)
            sh.add(revolve([(0.014, 0.012), (0.016, 0.030), (0.016, 0.045)], 16), "anodised_black")
            sh.add(revolve([(rs, 0.040), (rs, Ls)], 16), "chrome")
            sh.add(revolve([(0.016, seat_bot - 0.020), (Rs + 0.010, seat_bot - 0.006), (Rs + 0.010, seat_bot)],
                           32), "anodised_black")
            sh.add(revolve([(0.022, seat_bot), (0.024, seat_bot + 0.03), (0.020, seat_bot + 0.045)], 16),
                   "plastic_black")                     # bump-stop puck on the shaft
            self.both(f"shock_shaft_{c}", sh.transformed(self.node_matrix(f"shock_shaft_{c}")))
            # spring (link): along +Y from the lower seat to the upper seat
            L = self.k.link_length(f"spring_{c}")
            sp = Part().add(helix(Rs, wire, L, turns), "spring_red")
            self.both(f"spring_{c}", sp.transformed(self.node_matrix(f"spring_{c}")))

    # ------------------------------------------------------------ links (local frames)
    def link_rod(self, L, r, eye_r, mat_rod="powder_black", flat=False):
        p = Part()
        e = eye_r
        # rod-end eyes: small, with the bolt along local Z (the car's X made square)
        for y in (0.0, L):
            p.add(revolve([(e, -0.010), (e, 0.010)], 12), "steel", tr(0, y, 0) @ Y2Z)
        p.add(revolve([(0.007, e * 0.8), (0.0085, e + 0.020)], 10), "steel")
        p.add(revolve([(0.0085, L - e - 0.020), (0.007, L - e * 0.8)], 10), "steel")
        p.add(revolve([(r * 1.25, e + 0.016), (r * 1.25, e + 0.028)], 6), "steel")          # jam nuts
        p.add(revolve([(r * 1.25, L - e - 0.028), (r * 1.25, L - e - 0.016)], 6), "steel")
        p.add(revolve([(r, e + 0.028), (r, L - e - 0.028)], 14), mat_rod)
        return p

    def axle_link(self, L):
        p = Part()
        p.add(revolve([(0.030, 0.0), (0.040, 0.012), (0.042, 0.045), (0.036, 0.060)], 24), "cast_grey")
        boot = []
        for i in range(9):
            y = 0.060 + 0.012 * i
            boot.append((0.036 - 0.0022 * i + (0.004 if i % 2 else 0.0), y))
        p.add(revolve(boot, 20), "plastic_black")
        p.add(revolve([(0.014, 0.12), (0.014, L - 0.12)], 14), "steel")
        boot2 = [(r, L - y) for (r, y) in boot]
        p.add(revolve(boot2, 20), "plastic_black")
        p.add(revolve([(0.036, L - 0.060), (0.042, L - 0.045), (0.040, L - 0.012), (0.030, L)], 24), "cast_grey")
        return p

    def links(self):
        for c in ("FL", "RL"):
            names = [f"axle_{c}"] + ([f"tie_rod_{c}"] if c[0] == "F" else [f"rod_upper_{c}", f"rod_lower_{c}"])
            for nm in names:
                L = self.k.link_length(nm)
                if nm.startswith("axle"):
                    p = self.axle_link(L)
                elif nm.startswith("tie"):
                    p = self.link_rod(L, 0.011, 0.012, "steel")
                else:
                    p = self.link_rod(L, 0.017, 0.014)
                self.both(nm, p.transformed(self.node_matrix(nm)))

    # ------------------------------------------------------------ front arms + knuckle (world)
    def front_corner(self):
        c = "FL"
        d = self.k.corner[c]
        lh = [np.array(v, float) for v in self.spec["suspension"]["front"]["lower_hinge"]]
        uh = [np.array(v, float) for v in self.spec["suspension"]["front"]["upper_hinge"]]
        lbj, ubj, hub = d["lower_bj"], d["upper_bj"], d["hub"]
        top, sb = d["shock_top"], d["shock_bottom"]
        r_t = 0.016
        # lower arm: two legs, BJ boss, gusset, shock cross-tube + clevis
        A = Part()
        for h in lh:
            A.add(sweep([h, lbj + unit(h - lbj) * 0.012], r=r_t, n=14), "powder_black")
            A.add(revolve([(0.024, -0.03), (0.024, 0.03)], 16), "powder_black", mat(basis_y(lh[0] - lh[1]), h))
        A.add(revolve([(0.019, -0.020), (0.019, 0.016)], 16), "powder_black", tr(*lbj))
        # gusset plate between the legs near the BJ
        g0 = lbj + unit(lh[0] - lbj) * 0.17
        g1 = lbj + unit(lh[1] - lbj) * 0.17
        nrm = unit(np.cross(lh[0] - lbj, lh[1] - lbj))
        tri = [lbj + unit(lh[0] - lbj) * 0.03, g0, g1, lbj + unit(lh[1] - lbj) * 0.03]
        A.add(loft([[p + nrm * 0.006 for p in tri], [p - nrm * 0.006 for p in tri]]), "powder_black")
        # shock cross tube between the legs at the shock's station, with a clevis
        def on_leg(h, x):
            t = (x - h[0]) / (lbj[0] - h[0])
            return h + (lbj - h) * t
        ct0, ct1 = on_leg(lh[0], sb[0]), on_leg(lh[1], sb[0])
        A.add(sweep([ct0, ct1], r=0.014, n=12), "powder_black")
        sh_dir = unit(top - sb)
        ex = self.node_matrix("shock_shaft_FL")[:3, 0]          # the eye bolt axis
        for sgn in (-1, 1):
            ear_c = sb + ex * sgn * 0.024 - sh_dir * 0.006
            A.add(loft([[ear_c + ex * sgn * 0.003 + q for q in (sh_dir * 0.02 + np.cross(ex, sh_dir) * 0.022,
                                                                   sh_dir * 0.02 - np.cross(ex, sh_dir) * 0.022,
                                                                   -sh_dir * 0.03 - np.cross(ex, sh_dir) * 0.025,
                                                                   -sh_dir * 0.03 + np.cross(ex, sh_dir) * 0.025)],
                        [ear_c - ex * sgn * 0.003 + q for q in (sh_dir * 0.02 + np.cross(ex, sh_dir) * 0.022,
                                                                   sh_dir * 0.02 - np.cross(ex, sh_dir) * 0.022,
                                                                   -sh_dir * 0.03 - np.cross(ex, sh_dir) * 0.025,
                                                                   -sh_dir * 0.03 + np.cross(ex, sh_dir) * 0.025)]]),
                  "powder_black")
        self.both(f"arm_lower_{c}", A)

        # upper arm: legs straddle the coil-over; a leg bends away from the spring where needed
        U = Part()
        co = self.spec["suspension"]["coilover"]
        need = float(co["spring_radius"]) + 0.5 * float(co["spring_wire"]) + r_t + 0.045
        s0, s1 = self.k.spring_seats(top, sb)
        for h in uh:
            path = [h, ubj]
            # closest approach of the straight leg to the spring axis (sampled)
            best = (1e9, None, None)
            for t in np.linspace(0.05, 0.95, 91):
                p = h + (ubj - h) * t
                dd = s1 - s0
                q = s0 + dd * np.clip(((p - s0) @ dd) / (dd @ dd), 0, 1)
                dist = np.linalg.norm(p - q)
                if dist < best[0]:
                    best = (dist, t, p - q)
            if best[0] < need:
                # dog-leg: leave the ball joint sideways (clear of the rim at full lock about the
                # kingpin), then turn back around the spring to the hinge
                sp_pt = s0 + (s1 - s0) * np.clip(((h + (ubj - h) * best[1] - s0) @ (s1 - s0)) / ((s1 - s0) @ (s1 - s0)), 0, 1)
                sg = 1.0 if h[2] > sp_pt[2] else -1.0
                k1 = np.array([ubj[0] - 0.17, ubj[1] + 0.2 * (h[1] - ubj[1]), ubj[2] + 0.08 * (h[2] - ubj[2])])
                k2 = np.array([sp_pt[0] + 0.055, 0.5 * (h[1] + ubj[1]), sp_pt[2] + sg * 0.16])
                path = fillet([h, k2, k1, ubj], 0.05, 5)
            U.add(sweep(path, r=r_t, n=14), "powder_black")
            U.add(revolve([(0.023, -0.028), (0.023, 0.028)], 16), "powder_black", mat(basis_y(uh[0] - uh[1]), h))
        U.add(revolve([(0.019, -0.016), (0.019, 0.006)], 16), "powder_black", tr(*ubj))
        mid = ubj + unit(uh[0] - ubj) * 0.10
        mid2 = ubj + unit(uh[1] - ubj) * 0.10
        U.add(sweep([mid, mid2], r=0.011, n=10), "powder_black")
        self.both(f"arm_upper_{c}", U)

        # knuckle: cast upright BJ to BJ around the spindle, steering arm forward to the tie rod
        K = Part()
        tie_o = d["tie"][1]
        up_prof = rrect2(0.034, 0.052, 0.008)
        path = fillet([lbj + np.array([0, 0.012, 0]), hub + np.array([-0.075, -0.05, 0]),
                       hub + np.array([-0.075, 0.05, 0]), ubj - np.array([0, 0.012, 0])], 0.05, 5)
        K.add(sweep(path, prof=up_prof, up=(1, 0, 0)), "cast_grey")
        K.add(revolve([(0.046, -0.092), (0.048, -0.060), (0.034, -0.046)], 28), "cast_grey", tr(*hub) @ Y2X)
        sa = [hub + np.array([-0.075, 0.04, 0.02]), 0.5 * (hub + np.array([-0.075, 0.05, 0.02]) + tie_o) +
              np.array([0.0, 0.0, 0.0]), tie_o + np.array([0.0, 0.0, -0.012])]
        K.add(sweep(sa, prof=rrect2(0.020, 0.032, 0.006), up=(0, 1, 0)), "cast_grey")
        K.add(revolve([(0.017, -0.018), (0.017, 0.018)], 14), "cast_grey", tr(*tie_o))
        for p, s in ((lbj, 1), (ubj, -1)):
            K.add(revolve([(0.018, 0.0), (0.013, 0.020)], 12), "plastic_black", tr(*p) @ rot((1, 0, 0), 0 if s > 0 else math.pi))
        self.add_caliper(K, hub, rear=True)
        self.both(f"knuckle_{c}", K)

    def add_caliper(self, part, hub, rear=True):
        ang = math.radians(35.0)
        rc = 0.106
        cpos = hub + np.array([-0.035, rc * math.sin(ang), -rc * math.cos(ang)])
        e_r = unit(cpos - hub - np.array([cpos[0] - hub[0], 0, 0]))
        e_t = np.cross(np.array([1.0, 0, 0]), e_r)
        R = np.column_stack([np.array([1.0, 0, 0]), e_r, e_t])
        Mc = mat(R, cpos)
        part.add(box((-0.019, 0.0, 0.0), (0.020, 0.044, 0.105)), "cast_grey", Mc)     # inboard half
        part.add(box((0.018, 0.004, 0.0), (0.016, 0.036, 0.095)), "cast_grey", Mc)     # outboard half
        part.add(box((0.0, 0.029, 0.0), (0.056, 0.012, 0.080)), "cast_grey", Mc)      # bridge over the rim
        part.add(box((-0.045, -0.010, 0.0), (0.032, 0.030, 0.06)), "cast_grey", Mc)   # bracket inboard

    # ------------------------------------------------------------ rear: trailing arm + carrier (world)
    def rear_corner(self):
        c = "RL"
        d = self.k.corner[c]
        piv, te, hub = d["pivot"], d["t_end"], d["hub"]
        sb = d["shock_bottom"]
        ru, rl = d["rod_upper"][1], d["rod_lower"][1]
        A = Part()
        # boxed plate arm, taller toward the hub; stays clear inboard of the tyre's inner sidewall
        tyre_in = hub[0] - 0.5 * float(self.spec["wheels"]["tyre_width"]) - 0.012
        zs = np.linspace(piv[2], hub[2] + 0.075, 16)
        secs = []
        half_w = 0.024
        x_in = min(sb[0] - 0.046, tyre_in - half_w)
        kz = [hub[2] + 0.075, hub[2] + 0.10, hub[2] + 0.19, sb[2], piv[2]]
        kx = [hub[0] - 0.141, hub[0] - 0.141, x_in, x_in, piv[0]]
        for z in zs:
            f = (z - piv[2]) / (hub[2] + 0.075 - piv[2])
            xc = float(np.interp(z, kz, kx))
            yc = piv[1] + (te[1] - piv[1]) * f
            hh = 0.038 + 0.062 * f ** 3
            secs.append([(xc - half_w, yc - hh, z), (xc + half_w, yc - hh, z), (xc + half_w, yc + hh, z),
                         (xc - half_w + 0.006, yc + hh + 0.006, z)])
        A.add(loft(secs), "powder_black")
        A.add(revolve([(0.042, -0.045), (0.042, 0.045)], 20), "powder_black", tr(*piv) @ Y2X)
        A.add(revolve([(0.020, -0.0455), (0.020, 0.0455)], 12), "steel", tr(*piv) @ Y2X)
        # shock clevis (two ears straddling the bottom eye, eye bolt along the shock's local X)
        Ms = self.node_matrix("shock_shaft_RL")
        ex, ey = Ms[:3, 0], Ms[:3, 1]
        ez = np.cross(ex, ey)
        for sgn in (-1, 1):
            ec = sb + ex * sgn * 0.024
            quad = [ey * 0.022 + ez * 0.024, ey * 0.022 - ez * 0.024, -ey * 0.06 - ez * 0.03, -ey * 0.06 + ez * 0.03]
            A.add(loft([[ec + ex * 0.003 + q for q in quad], [ec - ex * 0.003 + q for q in quad]]), "powder_black")
        self.both(f"trailing_arm_{c}", A)
        # carrier: plate from the arm end to both rod ends, spindle housing, caliper
        C = Part()
        xin = hub[0] - 0.145
        poly = [(ru[1] + 0.022, ru[2] + 0.025), (ru[1] + 0.022, ru[2] - 0.045), (hub[1] + 0.02, hub[2] - 0.075),
                (rl[1] - 0.03, rl[2] - 0.035), (rl[1] - 0.03, rl[2] + 0.035), (hub[1] - 0.02, hub[2] + 0.07),
                (ru[1] - 0.02, ru[2] + 0.05)]
        C.add(loft([[(xin - 0.008, y, z) for (y, z) in poly], [(xin + 0.022, y, z) for (y, z) in poly]]), "cast_grey")
        C.add(revolve([(0.048, -0.090), (0.050, -0.060), (0.034, -0.046)], 28), "cast_grey", tr(*hub) @ Y2X)
        for p in (ru, rl):
            for sgn in (-1, 1):
                C.add(box(np.array([xin - 0.004, p[1], p[2] + sgn * 0.018]), (0.03, 0.03, 0.006)), "cast_grey")
        self.add_caliper(C, hub)
        self.both(f"carrier_{c}", C)

    # ------------------------------------------------------------ steering wheel (world)
    def steering_wheel(self):
        st = self.spec["steering"]
        c = np.array(st["wheel_centre"], float)
        ax = unit(st["column_axis"])                 # forward-down into the dash
        R = float(st["wheel_radius"])
        Mw = mat(basis_y(-ax, (1, 0, 0)), c)          # local +Y toward the driver
        p = Part()
        ring = [(R * math.cos(TAU * i / 48), 0.0, R * math.sin(TAU * i / 48)) for i in range(48)]
        p.add(sweep(ring, prof=[(0.016 * math.cos(TAU * i / 10), 0.012 * math.sin(TAU * i / 10)) for i in range(10)],
                    closed=True, up=(0, 1, 0)), "seat_vinyl", Mw)
        # three spokes (left, right, bottom) dished toward the hub
        for a in (math.pi / 2, -math.pi / 2, 0.0):
            pa = [(0.03 * math.cos(a), -0.035, 0.03 * math.sin(a)),
                  ((R - 0.01) * math.cos(a), -0.004, (R - 0.01) * math.sin(a))]
            p.add(sweep(pa, prof=rrect2(0.040 if a != 0.0 else 0.03, 0.012, 0.004), up=(0, 1, 0)),
                  "rim_black", Mw)
        p.add(revolve([(0.045, -0.06), (0.050, -0.035), (0.046, -0.02), (0.03, -0.012)], 24), "rim_black", Mw)
        p.add(revolve([(0.030, -0.0125), (0.030, -0.009)], 24), "rim_ring", Mw)      # thin centre ring
        self.P("steering_wheel").merge(p)
        # column (body): from behind the hub into the dash
        self.P("body").add(sweep([c + ax * 0.06, c + ax * 0.34], r=0.022, n=14), "plastic_black")

    # ------------------------------------------------------------ body (world)
    def body(self):
        """The sprung car: panels in facets with bevelled edges, black flares standing off them, the
        tube frame and cage, the cab, the tail with its lamps, exhaust and bed."""
        B = self.P("body")
        L = Part()                     # left half, mirrored
        self.front_panels(L, B)
        self.nose(L, B)
        self.cab(L, B)
        self.sides(L, B)
        self.tail(L, B)
        self.bed(L, B)
        self.drivetrain(L, B)
        self.frame(L, B)
        self.cage(L, B)
        for s in (1, -1):
            self.seat(B, s, harness=s < 0)      # the driver wears his own belts (node `driver`)
        self.body_sym(L)

    # -- front: hood, painted fender tops, black flares -------------------------------------
    HOOD = np.array([  # z, dome top y, dome half width, outer x, outer y
        (0.660, 1.125, 0.205, 0.470, 1.075), (0.800, 1.118, 0.195, 0.465, 1.068), (1.020, 1.090, 0.175, 0.445, 1.042),
        (1.240, 1.045, 0.150, 0.410, 1.000), (1.440, 0.980, 0.128, 0.360, 0.940), (1.535, 0.922, 0.110, 0.305, 0.898)])

    def flare(self, part, st, w=0.0035):
        """A black fender flare: stations (z, y, x_in, x_out) along the arch, the hub below. Each has a
        flat inner land, a crease, a falling outer facet and a lip turned toward the tyre."""
        pts = np.array([(s[0], s[1]) for s in st])
        hub = np.array([math.copysign(1.15, pts[len(pts) // 2][0]), 0.55])
        G = []
        for i, (z, y, xi, xo) in enumerate(st):
            t = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
            n = unit(np.array([-t[1], t[0]]))
            if n @ (pts[i] - hub) < 0:
                n = -n
            G.append([(xi + f * (xo - xi) + dx, y + n[1] * h, z + n[0] * h)
                      for (f, h, dx) in ((0.0, 0.0, 0), (0.52, 0.014, 0), (1.0, -0.004, 0), (1.0, -0.036, 0.005))])
        V, F = grid(G)
        c = np.array([0.6, 0.45, hub[0]])
        part.shell(V, F, 0.009, lambda p: p - c, "plastic_black", "plastic_black", w)
        for i in range(1, len(G) - 1):                       # screws along the inner land
            a, b = np.array(G[i][0]), np.array(G[i][1])
            p = a + 0.62 * (b - a)
            n = unit(np.cross(np.array(G[i + 1][0]) - a, b - a))
            part.bolt(p, n if n @ (p - c) > 0 else -n, 0.008, "steel")

    def front_panels(self, L, B):
        H = self.HOOD
        # hood: one panel over the full width, a raised centre with stepped flanks, two recesses
        G = []
        for (z, T, dw, xo, yo), (f0, f1) in zip(H, ((0.16, 0.80), (0.16, 0.80), (0.16, 0.80), (0.27, 0.72), (0.42, 0.60), (0.42, 0.60))):
            foot = dw + 0.032
            yf = T - 0.030
            xr = (foot, foot + f0 * (xo - foot), foot + f1 * (xo - foot), xo)
            half = [(dw, T)] + [(x, yf + (yo - yf) * (x - foot) / (xo - foot)) for x in xr]
            G.append([(-x, y, z) for (x, y) in reversed(half)] + [(x, y, z) for (x, y) in half])
        holes = {(1, 1), (1, 7)}                             # columns: -xo .. -dw, dw .. xo
        V, F = grid(G, holes)
        mats = ["trim_white" if j in (1, 7) and i in (2, 3) else "paint_graphite" for i in range(len(G) - 1) for j in range(9)
                if (i, j) not in holes]
        B.shell(V, F, 0.012, (0, 1, 0.3), mats, "plastic_black", 0.0035)
        e = np.array(G[-1])                                  # its turned-down front lip
        V, F = grid([e, e + np.array([0, -0.030, 0.006])])
        B.shell(V, F, 0.010, (0, 0.2, 1), "paint_graphite", "plastic_black", 0.003)
        # recess inserts: a black tray with raked vanes
        q = [np.array(G[1][7]), np.array(G[1][8]), np.array(G[2][8]), np.array(G[2][7])]
        cen = sum(q) / 4
        tray = [p + np.array([0, -0.034, 0]) + 0.12 * (p - cen) for p in q]
        L.hard(loft([tray, [p - np.array([0, 0.006, 0]) for p in tray]]), "plastic_black", 0.002)
        for k in range(6):
            f = (k + 0.6) / 6.4
            a, b = q[0] + (q[3] - q[0]) * f, q[1] + (q[2] - q[1]) * f
            L.hard(loft([[p + np.array(d) for d in ((0, -0.032, 0.014), (0, -0.032, 0.018), (0, 0.001, -0.008), (0, 0.001, -0.012))]
                         for p in (a, b)]), "powder_black", 0.0012)
        zc = 0.91                                            # the number on the dome
        yc = float(np.interp(zc, H[:, 0], H[:, 1]))
        self.number(B, (0, yc, zc), (1, 0, 0), (0.0, H[1][1] - H[2][1], H[1][0] - H[2][0]), 0.165, "trim_white")
        for (x, z) in ((0.40, 0.715), (0.28, 1.46)):          # quarter-turn fasteners
            h = [float(np.interp(z, H[:, 0], H[:, c])) for c in range(1, 5)]
            yy = h[0] - 0.030 + (h[3] - h[0] + 0.030) * (x - h[1] - 0.032) / (h[2] - h[1] - 0.032)
            L.bolt((x, yy, z), (0, 1, 0.15), 0.011, "steel")

        # painted fender top: from the hood seam up to a ridge, then a facet falling to a hard outer edge
        rx = [0.655, 0.660, 0.658, 0.645, 0.605, 0.550]
        ry = [1.108, 1.134, 1.146, 1.128, 1.054, 0.972]
        ox = [0.735, 0.748, 0.752, 0.740, 0.688, 0.612]
        oy = [1.068, 1.098, 1.108, 1.090, 1.018, 0.940]
        sw = [(0, 0), (0, 0), (0, 0), (0, 0), (0.015, 0.030), (0.035, 0.060)]     # the front is swept back
        band = [(0.22, 0.84), (0.24, 0.80), (0.30, 0.74), (0.38, 0.64), (0.48, 0.53), (0.48, 0.53)]      # a stripe widening toward the cab
        G = []
        for i, (z, T, dw, hx, hy) in enumerate(H):
            xi = hx + 0.012
            r_, o_ = np.array([rx[i], ry[i], z - sw[i][0]]), np.array([ox[i], oy[i], z - sw[i][1]])
            G.append([(xi, hy - 0.004, z), (xi + 0.42 * (rx[i] - xi), hy + 0.30 * (ry[i] - hy), z - sw[i][0] * 0.4),
                      r_, r_ + band[i][0] * (o_ - r_), r_ + band[i][1] * (o_ - r_), o_, o_ + (0.006, -0.028, 0)])
        V, F = grid(G)
        mats = ["trim_white" if j == 3 and i < 4 else "paint_graphite" for i in range(len(G) - 1) for j in range(6)]
        L.shell(V, F, 0.010, lambda p: np.array([0.5 if p[0] > 0.6 else 0.0, 1.0, 0.1]), mats, "plastic_black", 0.0035)
        L.add(sweep([(h[3] + 0.006, h[4] - 0.045, min(h[0], 1.485)) for h in H], prof=rrect2(0.012, 0.07, 0.003), up=(0, 1, 0)),
              "plastic_black")                               # the dark seam under the gap
        # black flare standing off below it, from the lamp round to the rocker
        self.flare(L, [(1.505, 0.925, 0.570, 0.690), (1.440, 0.990, 0.600, 0.815), (1.290, 1.062, 0.63, 0.900),
                       (1.060, 1.068, 0.64, 0.908), (0.900, 1.038, 0.66, 0.902), (0.790, 0.940, 0.66, 0.885),
                       (0.728, 0.790, 0.66, 0.850), (0.690, 0.590, 0.66, 0.800)])

    # -- nose: lamps, grille, bumper -------------------------------------------------------
    def nose(self, L, B):
        def slab(part, poly, zf, d0, d1, m, w):
            """A polygon in (x, y) on the plane z = zf(x, y), from d0 behind it to d1 ahead of it."""
            part.hard(loft([[(x, y, zf(x, y) - d0) for (x, y) in poly], [(x, y, zf(x, y) + d1) for (x, y) in poly]]), m, w)
        # dark core behind everything (the radiator), so nothing shows through the openings
        B.hard(box((0, 0.69, 1.395), (0.50, 0.42, 0.05)), "plastic_black", 0.003)
        B.hard(loft([[(-0.17, 0.60, z), (0.17, 0.60, z), (0.17, yt, z), (-0.17, yt, z)] for (z, yt) in ((0.665, 1.05), (1.00, 1.02), (1.39, 0.89))]),
               "plastic_black", 0.006)
        L.hard(loft([[(0.23, 0.50, 1.37), (0.36, 0.52, 1.37), (0.35, 0.86, 1.37), (0.23, 0.88, 1.37)],
                     [(0.23, 0.48, 1.47), (0.35, 0.52, 1.46), (0.36, 0.83, 1.47), (0.23, 0.86, 1.47)]]), "plastic_black", 0.004)
        # lamp housing and lens: a slanted blade reaching back round the corner
        zl = lambda x, y: 1.556 - 0.22 * (x - 0.22)                                         # noqa: E731
        slab(L, [(0.215, 0.895), (0.205, 0.800), (0.300, 0.765), (0.430, 0.792), (0.548, 0.868), (0.560, 0.918), (0.46, 0.922)],
             zl, 0.042, 0.0, "plastic_black", 0.004)
        slab(L, [(0.262, 0.876), (0.275, 0.806), (0.335, 0.795), (0.428, 0.814), (0.532, 0.876), (0.536, 0.900), (0.44, 0.899)],
             zl, 0.004, 0.007, "lens_dark", 0.003)
        L.hard(sweep([(x, y, zl(x, y) + 0.008) for (x, y) in ((0.278, 0.870), (0.44, 0.889), (0.526, 0.891))],
                     prof=rrect2(0.011, 0.010, 0.002), up=(0, 1, 0)), "led_white", 0.001)
        L.hard(sweep([(x, y, zl(x, y) + 0.008) for (x, y) in ((0.278, 0.862), (0.290, 0.814))], prof=rrect2(0.011, 0.010, 0.002), up=(1, 0, 0)),
               "led_white", 0.001)
        for x in (0.334, 0.402):
            M = mat(basis_y((0.215, 0, 0.977)), (x, 0.842, zl(x, 0) + 0.009))
            L.add(revolve([(0.029, 0.0), (0.029, 0.013), (0.024, 0.014), (0.021, 0.006), (0.012, 0.007)], 24), "chrome", M)
            L.add(revolve([(0.0135, 0.004), (0.011, 0.012), (0.005, 0.015)], 16), "led_white", M)
        # cheek under the lamp: black facets; the painted fang frames the grille
        zc = lambda x, y: 1.525 - 0.45 * (x - 0.30) + 0.15 * (y - 0.68)                      # noqa: E731
        slab(L, [(0.300, 0.758), (0.425, 0.782), (0.395, 0.640), (0.365, 0.545), (0.250, 0.545), (0.318, 0.655)], zc, 0.07, 0.0,
             "plastic_black", 0.006)
        slab(L, [(0.335, 0.735), (0.402, 0.748), (0.380, 0.660), (0.345, 0.660)], zc, 0.002, 0.006, "powder_black", 0.003)
        zg = lambda x, y: 1.574 - 0.30 * abs(y - 0.665)                                      # noqa: E731
        for poly in ([(0.196, 0.862), (0.234, 0.862), (0.312, 0.665), (0.262, 0.665)], [(0.262, 0.665), (0.312, 0.665), (0.240, 0.535), (0.200, 0.535)]):
            slab(L, poly, zg, 0.06, 0.0, "paint_graphite", 0.004)
        slab(B, [(-0.200, 0.870), (0.200, 0.870), (0.185, 0.826), (-0.185, 0.826)], lambda x, y: 1.535, 0.06, 0.0, "plastic_black", 0.005)
        # grille: a honeycomb in front of the core, one cross blade
        s = 0.021
        for r_ in range(-1, 12):
            for c_ in range(-8, 9):
                cx = c_ * s * math.sqrt(3) + (0.5 * s * math.sqrt(3) if r_ % 2 else 0.0)
                cy = 0.548 + r_ * 1.5 * s
                P = [np.array([cx + s * math.sin(a), cy + s * math.cos(a)]) for a in (math.pi / 3 * k for k in range(4))]
                for a, b in zip(P[:-1], P[1:]):
                    m = 0.5 * (a + b)
                    if 0.538 < m[1] < 0.832 and abs(m[0]) < float(np.interp(m[1], [0.540, 0.665, 0.828], [0.202, 0.254, 0.196])):
                        B.add(sweep([(a[0], a[1], 1.512), (b[0], b[1], 1.512)],
                                    prof=[(-0.0022, -0.008), (0.0022, -0.008), (0.0022, 0.008), (-0.0022, 0.008)],
                                    up=(-(b - a)[1], (b - a)[0], 0)), "powder_black")
        slab(B, [(-0.262, 0.690), (0.262, 0.690), (0.246, 0.642), (0.12, 0.632), (-0.12, 0.632), (-0.246, 0.642)], lambda x, y: 1.545,
             0.045, 0.0, "plastic_black", 0.005)
        # lower bumper: a chunky black beak with a fairlead, hooks and an aluminium skid under it
        secs = []
        for (x, yb, yt, z1) in ((-0.40, 0.475, 0.555, 1.47), (-0.27, 0.415, 0.545, 1.565), (0.27, 0.415, 0.545, 1.565), (0.40, 0.475, 0.555, 1.47)):
            secs.append([(x, yb, z1 - 0.15), (x, yb, z1 - 0.035), (x, yb + 0.035, z1), (x, yt - 0.025, z1), (x, yt, z1 - 0.03), (x, yt, z1 - 0.15)])
        B.hard(loft(secs), "plastic_black", 0.006)
        B.hard(box((0, 0.475, 1.570), (0.20, 0.056, 0.014)), "alu", 0.004)
        B.hard(box((0, 0.475, 1.578), (0.135, 0.024, 0.004)), "lens_dark", 0.001)
        for x in (-0.085, 0.085):
            B.bolt((x, 0.475, 1.577), (0, 0, 1), 0.008, "steel")
        hook = fillet([(0.20, 0.455, 1.555), (0.20, 0.455, 1.605), (0.20, 0.420, 1.612), (0.20, 0.410, 1.585)], 0.02, 3)
        L.add(sweep(hook, r=0.0085, n=10), "trim_red")
        V, F = grid([[(x * k, y + (0.018 if abs(x) > 0.17 else 0.0), z) for x in (-0.20, -0.16, 0.16, 0.20)]
                     for (z, y, k) in ((1.545, 0.428, 1.1), (1.41, 0.300, 1.0), (1.33, 0.300, 0.60), (0.92, 0.310, 0.60), (0.80, 0.318, 1.0), (0.62, 0.335, 1.0))])
        B.shell(V, F, 0.006, (0, -1, 0.2), "alu", "alu", 0.0015)
        # bent-tube front bumper, tied into the frame
        hoop = fillet([(0.30, 0.44, 1.36), (0.325, 0.525, 1.60), (-0.325, 0.525, 1.60), (-0.30, 0.44, 1.36)], 0.11, 9)
        B.add(sweep(hoop, r=0.021, n=14), "powder_black")
        up = fillet([(0.175, 0.525, 1.602), (0.150, 0.62, 1.632), (0.130, 0.755, 1.618), (-0.130, 0.755, 1.618), (-0.150, 0.62, 1.632),
                     (-0.175, 0.525, 1.602)], 0.06, 7)
        B.add(sweep(up, r=0.016, n=12), "powder_black")

    # -- cab: cowl, dash, floor -------------------------------------------------------------
    def cab(self, L, B):
        bd = self.spec["body"]
        fl = float(bd["floor_pan_y"])
        sw = np.array(self.spec["steering"]["wheel_centre"], float)
        # cowl + low wind deflector: faceted, bolted
        V, F = grid([[(x, y + (0.006 if abs(x) < 0.3 else 0.0), z) for x in (-0.56, -0.30, -0.16, 0.16, 0.30, 0.56)]
                     for (y, z) in ((1.085, 0.700), (1.113, 0.650), (1.100, 0.610))])
        B.shell(V, F, 0.012, (0, 1, 0), "plastic_black", "plastic_black", 0.003)
        d = np.array([0.0, 0.83, -0.55])
        lo = [np.array([x, 1.104, 0.640]) for x in (-0.56, -0.50, -0.20, 0.20, 0.50, 0.56)]
        hi = [p + d * h for p, h in zip(lo, (0.012, 0.042, 0.058, 0.058, 0.042, 0.012))]
        V, F = grid([lo, hi])
        B.shell(V, F, 0.005, (0, 0.5, 1), "lens_dark", "lens_dark", 0.0012)
        for x in (-0.44, -0.20, 0.20, 0.44):
            B.bolt(np.array([x, 1.104, 0.640]) + d * 0.026, (0, 0.55, 0.83), 0.008, "steel")
        # dash: stepped, with a gauge pod, a centre screen, switches and vents
        dash = [[(-0.62, 0.80, 0.64), (0.62, 0.80, 0.64), (0.62, 1.098, 0.64), (-0.62, 1.098, 0.64)],
                [(-0.62, 0.80, 0.45), (0.62, 0.80, 0.45), (0.62, 1.045, 0.45), (-0.62, 1.045, 0.45)],
                [(-0.60, 0.84, 0.385), (0.60, 0.84, 0.385), (0.60, 0.985, 0.385), (-0.60, 0.985, 0.385)]]
        B.hard(loft(dash), "plastic_black", 0.008)
        pod = [(-0.125, 0.0), (0.125, 0.0), (0.105, 0.075), (0.06, 0.092), (-0.06, 0.092), (-0.105, 0.075)]
        B.hard(loft([[(sw[0] + x, 0.995 + y, 0.49) for (x, y) in pod], [(sw[0] + 0.92 * x, 0.995 + 0.95 * y, 0.385) for (x, y) in pod]]),
               "plastic_black", 0.006)
        B.hard(box((sw[0], 1.035, 0.384), (0.17, 0.056, 0.006)), "screen", 0.0015)
        for k in range(10):
            B.add(box((sw[0] + 0.070 - 0.0155 * k, 1.053, 0.3805), (0.010, 0.007, 0.002)), "led_red" if k > 7 else "trim_white")
        B.add(box((sw[0], 1.028, 0.3805), (0.050, 0.014, 0.002)), "trim_white")
        B.hard(loft([[(x, y, 0.40) for (x, y) in ((-0.13, 0.87), (0.13, 0.87), (0.145, 0.985), (-0.145, 0.985))],
                     [(x, y, 0.374) for (x, y) in ((-0.115, 0.882), (0.115, 0.882), (0.13, 0.975), (-0.13, 0.975))]]), "powder_black", 0.004)
        B.hard(box((0.0, 0.930, 0.372), (0.165, 0.072, 0.004)), "screen", 0.001)
        for k in range(6):
            B.hard(box((-0.08 + 0.032 * k, 0.858, 0.384), (0.022, 0.024, 0.012)), "powder_black", 0.002)
            B.add(box((-0.08 + 0.032 * k, 0.862, 0.3775), (0.010, 0.004, 0.002)), "trim_red" if k == 0 else "trim_white")
        for x in (-0.52, -0.22, 0.56):
            M = mat(basis_y((0, 0, -1)), (x, 0.935, 0.386))
            B.add(revolve([(0.038, 0.0), (0.038, 0.010), (0.031, 0.010), (0.030, 0.003), (0.010, 0.003)], 20), "powder_black", M)
        B.add(sweep(fillet([(-0.50, 1.01, 0.44), (-0.50, 1.065, 0.395), (-0.22, 1.065, 0.395), (-0.22, 1.01, 0.44)], 0.02, 4),
                    r=0.013, n=12), "powder_black")                                  # passenger's grab bar
        # firewall, floor, console
        B.add(loft([[(x, y, z) for (x, y) in ((-0.58, fl + 0.06), (0.58, fl + 0.06), (0.58, 0.84), (-0.58, 0.84))] for z in (0.62, 0.66)]),
              "plastic_black")
        B.hard(box((0, fl + 0.03, 0.05), (0.92, 0.06, 1.40)), "plastic_black", 0.006)
        B.hard(box((0, fl + 0.03, -0.86), (0.62, 0.06, 0.42)), "plastic_black", 0.006)
        L.add(box((0.53, fl + 0.085, 0.18), (0.16, 0.03, 0.82)), "plastic_black")
        for k in range(7):
            L.add(box((0.36, fl + 0.064, 0.18 + 0.055 * k), (0.30, 0.008, 0.012)), "powder_black")     # floor ribs
        tun = lambda z, y: [(-0.11, fl + 0.06, z), (0.11, fl + 0.06, z), (0.11, y - 0.04, z), (0.08, y, z), (-0.08, y, z), (-0.11, y - 0.04, z)]  # noqa: E731
        B.hard(loft([tun(-0.42, 0.72), tun(0.20, 0.74), tun(0.42, 0.86)]), "plastic_black", 0.006)
        B.hard(box((0.0, 0.742, 0.08), (0.10, 0.012, 0.20)), "powder_black", 0.004)
        B.add(sweep([(0.0, 0.74, 0.10), (0.0, 0.87, 0.14)], r=0.008, n=10), "steel")
        B.add(revolve([(0.014, 0.0), (0.024, 0.012), (0.026, 0.030), (0.014, 0.048)], 16), "trim_red", tr(0.0, 0.865, 0.14))
        for x in (0.26, 0.36, 0.42):                                                      # pedals
            B.hard(box((x, 0.56, 0.585), (0.055, 0.085, 0.012)), "alu", 0.003, rot_about((x, 0.56, 0.585), (1, 0, 0), 0.5))
        M = tr(0.0, 0.73, -0.36) @ rot((1, 0, 0), -0.2)                                    # fire extinguisher between the seats
        B.add(revolve([(0.030, 0.0), (0.042, 0.010), (0.042, 0.25), (0.026, 0.285), (0.014, 0.29), (0.014, 0.315)], 20), "trim_red", M)
        B.hard(box((0, 0.325, 0.012), (0.022, 0.022, 0.07)), "powder_black", 0.003, M)
        for y in (0.06, 0.20):
            B.add(revolve([(0.0435, y), (0.0435, y + 0.018)], 20), "powder_black", M)

    # -- sides: scuttle, door, rocker, rear quarter ------------------------------------------
    def sides(self, L, B):
        # scuttle panel between the front flare and the door
        a = np.array([[(0.740, 1.040, 0.690), (0.716, 1.022, 0.466)], [(0.744, 0.880, 0.690), (0.7215, 0.815, 0.466)],
                      [(0.720, 0.600, 0.690), (0.702, 0.592, 0.466)]])
        V, F = grid(a[:2])
        L.shell(V, F, 0.010, (1, 0.1, 0), "paint_graphite", "plastic_black", 0.0035)
        V, F = grid([a[1] - (0.004, 0.006, 0), a[2]])
        L.shell(V, F, 0.010, (1, 0.1, 0), "plastic_black", "plastic_black", 0.0035)
        for k in range(4):                                                          # gills
            f = 0.20 + 0.20 * k
            p, q = a[0][0] * (1 - f) + a[0][1] * f, a[1][0] * (1 - f) + a[1][1] * f
            q0, q1 = p + 0.26 * (q - p), p + 0.80 * (q - p)
            dz = np.array([0.0, 0.0, -0.016])
            L.decal([q0, q0 + dz, q1 + dz + (0, 0, 0.024), q1 + (0, 0, 0.024)], "plastic_black", (1, 0, 0), 0.0022)
        L.add(box((0.675, 0.80, 0.575), (0.012, 0.50, 0.22)), "plastic_black")        # inner liner
        L.add(box((0.684, 0.785, 0.458), (0.016, 0.40, 0.06)), "plastic_black")         # door jambs behind the panel gaps
        L.add(box((0.682, 0.810, -0.412), (0.016, 0.46, 0.06)), "plastic_black")

        # lower door: faceted skin, a raked cut-out with mesh behind it, a tube above the dip
        T = [np.array(p, float) for p in ((0.712, 1.005, 0.455), (0.724, 0.912, 0.100), (0.724, 0.915, -0.200), (0.712, 1.065, -0.408))]
        C = [np.array(p, float) for p in ((0.724, 0.805, 0.455), (0.762, 0.735, 0.080), (0.762, 0.752, -0.180), (0.742, 0.868, -0.408))]
        D = [np.array(p, float) for p in ((0.702, 0.590, 0.455), (0.716, 0.562, 0.060), (0.716, 0.562, -0.210), (0.704, 0.590, -0.408))]
        band = [T[i] + f * (C[i] - T[i]) for i in range(3) for f in ((0.14, 0.52), (0.14, 0.38), (0.14, 0.38))[i]]      # 12 .. 17
        V = T + C + D + band
        F = [(4, 5, 9, 8), (5, 6, 10, 9), (6, 7, 11, 10)]
        for i in (0, 1):
            a0, a1, b0, b1 = 12 + 2 * i, 13 + 2 * i, 14 + 2 * i, 15 + 2 * i
            F += [(i, i + 1, b0, a0), (a0, b0, b1, a1), (a1, b1, i + 5, i + 4)]
        mats = ["plastic_black"] * 3 + ["paint_graphite", "trim_white", "paint_graphite"] * 2 + ["paint_graphite"] * 6
        idx = (2, 3, 7, 6)
        cen = sum(V[i] for i in idx) / 4
        inn = [cen + 0.62 * (V[i] - cen) for i in idx]
        F += [(idx[i], idx[(i + 1) % 4], 18 + (i + 1) % 4, 18 + i) for i in range(3)]
        F += [(6, 17, 21), (17, 16, 18, 21), (16, 2, 18)]                              # the edge the stripe ends on
        L.shell(V + inn, F, 0.012, (1, 0.05, 0), mats, "plastic_black", 0.0035)
        L.mesh_patch(inn, (1, 0, 0), 0.014, 0.026, "powder_black")
        card = (T[0], T[1], T[2], T[3], D[3], D[0])
        L.add(loft([[p - np.array([k, 0.012, 0]) for p in card] for k in (0.030, 0.050)]), "plastic_black")
        for k in range(5):                                                            # pressed ribs low on the door
            z = -0.02 - 0.052 * k
            a_, b_ = np.array([0.7605, 0.715, z]), np.array([0.7205, 0.590, z + 0.05])
            L.hard(loft([[p + np.array(d) for d in ((-0.004, 0, 0.011), (-0.004, 0, -0.011), (0.005, 0.001, -0.007), (0.005, 0.001, 0.007))] for p in (a_, b_)]),
                   "powder_black", 0.002)
        rail = fillet([(0.715, 0.975, 0.44), (0.722, 1.020, 0.36), (0.722, 1.050, -0.28), (0.712, 1.050, -0.40)], 0.05, 6)
        L.add(sweep(rail, r=0.014, n=12), "powder_black")
        for (y, x) in ((0.935, 0.726), (0.665, 0.722)):                                  # hinges on the front edge
            L.hard(box((x + 0.006, y, 0.460), (0.016, 0.050, 0.075)), "powder_black", 0.004)
            L.add(cyl(0.010, -0.030, 0.030, 12), "steel", tr(x + 0.012, y, 0.460))
            for z in (0.434, 0.486):
                L.bolt((x + 0.014, y, z), (1, 0, 0), 0.006, "steel")
        L.hard(box((0.736, 1.000, -0.350), (0.022, 0.034, 0.080)), "powder_black", 0.005)                  # latch
        L.hard(box((0.751, 1.000, -0.345), (0.010, 0.016, 0.060)), "steel", 0.003)
        # number plate, bolted flat on the door (its own per side, so it reads right)
        for s in (1, -1):
            u, X = unit((0, 0.10 * s, -1.0 * s)), np.array([s, 0, 0.0])
            v = np.cross(X, u)
            o = np.array([s * 0.772, 0.755, 0.225])
            pts = [o + a_ * u + b_ * v for (a_, b_) in ((-0.150, -0.085), (-0.125, -0.108), (0.125, -0.108), (0.150, -0.085),
                                                        (0.150, 0.085), (0.125, 0.108), (-0.125, 0.108), (-0.150, 0.085))]
            B.hard(loft([[p - X * 0.006 for p in pts], pts]), "trim_white", 0.0015)
            for (a_, b_) in ((-0.134, -0.085), (0.134, -0.085), (0.134, 0.085), (-0.134, 0.085)):
                B.bolt(o + a_ * u + b_ * v, X, 0.006, "steel")
                B.add(cyl(0.006, -0.06, 0.0, 8), "powder_black", mat(basis_y(X), o + a_ * u + b_ * v))
            self.number(B, o, u, v, 0.165, "plastic_black")

        # rocker: black, stepped, sweeping up toward the rear wheel; tread, screws and a nerf tube
        st = [(0.655, 0.560, 0.720, 0.552, 0.742, 0.510, 0.712, 0.440), (0.300, 0.548, 0.712, 0.538, 0.750, 0.500, 0.708, 0.412),
              (-0.100, 0.548, 0.712, 0.538, 0.752, 0.500, 0.708, 0.412), (-0.430, 0.568, 0.722, 0.560, 0.762, 0.515, 0.714, 0.430),
              (-0.640, 0.640, 0.740, 0.632, 0.770, 0.585, 0.725, 0.500)]
        L.hard(loft([[(0.595, yi, z), (x1, y1, z), (x2, y2, z), (x3, y3, z), (0.600, y3 - 0.006, z)]
                     for (z, yi, x1, y1, x2, y2, x3, y3) in st]), "plastic_black", 0.005)
        V, F = grid([[(0.748, 0.498, 0.56), (0.719, 0.442, 0.56)], [(0.756, 0.492, 0.28), (0.721, 0.430, 0.28)],
                     [(0.758, 0.492, -0.10), (0.721, 0.430, -0.10)], [(0.767, 0.506, -0.42), (0.727, 0.448, -0.42)]])
        L.shell(V, F, 0.008, (1, -0.5, 0), "paint_graphite", "plastic_black", 0.002)          # painted blade low on it
        for k in range(9):
            L.hard(box((0.665, 0.552, 0.30 - 0.055 * k), (0.085, 0.010, 0.020)), "powder_black", 0.002)
        for (x, y, z) in ((0.734, 0.530, 0.60), (0.732, 0.520, 0.42), (0.733, 0.519, 0.10), (0.735, 0.522, -0.20), (0.746, 0.555, -0.50)):
            L.bolt((x, y, z), (0.75, 0.6, 0), 0.008, "steel")
        nerf = fillet([(0.60, 0.400, 0.56), (0.770, 0.420, 0.45), (0.770, 0.420, -0.44), (0.60, 0.400, -0.55)], 0.09, 7)
        L.add(sweep(nerf, r=0.019, n=14), "powder_black")
        for z in (0.20, -0.18):
            L.add(sweep([(0.60, 0.395, z), (0.765, 0.418, z)], r=0.014, n=10), "powder_black")

        # rear quarter: a painted skin standing off the cab wall, its leading edge an intake mouth
        V = [np.array(p, float) for p in ((0.716, 1.072, -0.425), (0.752, 1.106, -0.668), (0.784, 0.880, -0.462), (0.812, 0.905, -0.690),
                                          (0.726, 0.610, -0.432), (0.768, 0.665, -0.648))]
        idx = (0, 1, 3, 2)
        cen = sum(V[i] for i in idx) / 4
        inn = [cen + np.array([0, -0.005, -0.010]) + 0.58 * (V[i] - cen) for i in idx]
        F = [(0, 1, 7, 6), (1, 3, 8, 7), (3, 2, 9, 8), (2, 0, 6, 9), (2, 3, 5, 4)]
        L.shell(V + inn, F, 0.011, (1, 0.1, 0.2), ["paint_graphite"] * 4 + ["plastic_black"], "plastic_black", 0.0035)
        for k in range(5):                                                         # raked vanes in the opening
            f = (k + 0.5) / 5
            a_, b_ = inn[0] + f * (inn[3] - inn[0]), inn[1] + f * (inn[2] - inn[1])
            e = 0.02 * (b_ - a_)
            L.hard(loft([[p + np.array(d) for d in ((0.000, 0.010, 0), (-0.028, -0.010, 0), (-0.032, -0.005, 0), (-0.004, 0.015, 0))]
                         for p in (a_ - e, b_ + e)]), "powder_black", 0.001)
        L.add(loft([[(x0, 0.56, -0.415), (x0, 1.066, -0.415), (x1, 1.098, -0.665), (x1, 0.655, -0.640)] for (x0, x1) in ((0.700, 0.722), (0.640, 0.640))]),
              "plastic_black")

        # painted bed side over the rear wheel, kicking up toward the tail
        zz = [-0.432, -0.640, -0.860, -1.100, -1.340, -1.492]
        ix = [0.560, 0.520, 0.510, 0.510, 0.510, 0.500]
        iy = [1.092, 1.165, 1.188, 1.202, 1.215, 1.208]
        rx = [0.640, 0.655, 0.660, 0.655, 0.640, 0.600]
        ry = [1.096, 1.174, 1.206, 1.226, 1.244, 1.234]
        ox = [0.714, 0.752, 0.762, 0.760, 0.745, 0.690]
        oy = [1.070, 1.118, 1.144, 1.156, 1.166, 1.138]
        band = [(0.47, 0.53), (0.47, 0.53), (0.38, 0.62), (0.32, 0.72), (0.26, 0.80), (0.26, 0.80)]
        G = []
        for i, z in enumerate(zz):
            zx = lambda x: -1.506 + 0.22 * (x - 0.33) if i == 5 else z                # the end lies on the lamp housing  # noqa: E731,B023
            r_, o_ = np.array([rx[i], ry[i], zx(rx[i])]), np.array([ox[i], oy[i], zx(ox[i])])
            G.append([(ix[i], iy[i] - 0.02, zx(ix[i])), (ix[i] + 0.012, iy[i], zx(ix[i])), r_, r_ + band[i][0] * (o_ - r_), r_ + band[i][1] * (o_ - r_), o_,
                      o_ + (0.005, -0.032, 0)])
        V, F = grid(G)
        mats = ["trim_white" if j == 3 and i in (1, 2, 3) else "paint_graphite" for i in range(len(G) - 1) for j in range(6)]
        L.shell(V, F, 0.010, lambda p: np.array([0.45 if p[0] > 0.6 else (-0.3 if p[0] < 0.53 else 0.0), 1.0, 0]),
                mats, "plastic_black", 0.0035)
        self.flare(L, [(-0.655, 0.600, 0.66, 0.800), (-0.682, 0.780, 0.66, 0.855), (-0.745, 0.940, 0.66, 0.888),
                       (-0.860, 1.060, 0.66, 0.902), (-1.030, 1.103, 0.66, 0.908), (-1.280, 1.110, 0.66, 0.908),
                       (-1.425, 1.068, 0.70, 0.892), (-1.525, 0.995, 0.70, 0.860)])
        # mud flap behind the rear tyre, hung from the flare
        V, F = grid([[(x, y, z) for x in xs] for (z, y, xs) in ((-1.512, 1.010, (0.715, 0.848)), (-1.568, 0.900, (0.700, 0.848)),
                                                                (-1.600, 0.770, (0.715, 0.830)))])
        L.shell(V, F, 0.005, (0, 0.2, -1), "rubber", "rubber", 0.0012)
        L.hard(loft([[(x, y, z) for (y, z) in ((0.965, -1.538), (0.930, -1.556), (0.926, -1.548), (0.961, -1.530))] for x in (0.715, 0.842)]),
               "alu", 0.001)
        for x in (0.735, 0.822):
            L.bolt((x, 0.947, -1.548), (0, 0.45, -0.89), 0.006, "steel")

    # -- tail: lamps, tailgate, exhaust, bumper -------------------------------------------------
    def tail(self, L, B):
        zt = lambda x: -1.512 + 0.22 * max(0.0, x - 0.33)                                    # noqa: E731

        def slab(poly, d0, d1, m, w=0.004):
            L.hard(loft([[(x, y, zt(x) + d0) for (x, y) in poly], [(x, y, zt(x) - d1) for (x, y) in poly]]), m, w)
        # corner housing (black), the lens, the LED boomerangs
        slab([(0.335, 1.196), (0.590, 1.212), (0.684, 1.112), (0.690, 1.020), (0.600, 0.885), (0.335, 0.885)], 0.05, 0.0, "plastic_black", 0.006)
        slab([(0.355, 1.168), (0.588, 1.184), (0.662, 1.106), (0.664, 1.040), (0.560, 0.965), (0.505, 1.065), (0.355, 1.078)], 0.004, 0.010,
             "lens_dark", 0.003)
        for (pts, w) in (([(0.368, 1.150), (0.578, 1.163), (0.642, 1.095), (0.642, 1.048), (0.572, 0.994)], 0.015),
                         ([(0.368, 1.100), (0.532, 1.100), (0.584, 1.035)], 0.009)):
            L.hard(sweep([(x, y, zt(x) - 0.012) for (x, y) in pts], prof=rrect2(w, 0.010, 0.002), up=(0, 1, 0)), "led_red", 0.001)
        for k in range(5):
            x = 0.385 + 0.032 * k
            L.hard(box((x, 1.125, zt(x) - 0.010), (0.024, 0.020, 0.008)), "lens_red", 0.002)
        # painted fang below the lamp
        slab([(0.350, 1.055), (0.492, 1.044), (0.548, 0.942), (0.586, 0.948), (0.560, 0.900), (0.440, 0.900), (0.350, 0.965)], 0.004, 0.010,
             "paint_graphite", 0.003)
        for p in ((0.375, 0.91), (0.375, 1.185), (0.565, 1.196), (0.625, 0.955)):
            L.bolt((p[0], p[1], zt(p[0])), (0, 0, -1), 0.007, "steel")
        # tailgate: a black plate with painted wings, the number board in the middle
        flat = lambda poly, za, zb: loft([[(x, y, z) for (x, y) in poly] for z in (za, zb)])   # noqa: E731
        B.hard(flat([(-0.325, 0.905), (0.325, 0.905), (0.325, 1.170), (-0.325, 1.170)], -1.455, -1.490), "plastic_black", 0.004)
        L.hard(flat([(0.190, 1.160), (0.318, 1.160), (0.318, 0.955), (0.278, 0.915), (0.175, 0.915), (0.196, 1.035)], -1.488, -1.505),
               "paint_graphite", 0.004)
        for k in range(4):
            L.hard(box((0.262, 1.120 - 0.045 * k, -1.506), (0.075, 0.014, 0.008)), "plastic_black", 0.002)
        B.hard(flat([(-0.150, 0.940), (-0.130, 0.922), (0.130, 0.922), (0.150, 0.940), (0.172, 1.035), (0.150, 1.135), (0.130, 1.152),
                     (-0.130, 1.152), (-0.150, 1.135), (-0.172, 1.035)], -1.489, -1.502), "trim_white", 0.002)
        self.number(B, (0, 1.037, -1.502), (-1, 0, 0), (0, 1, 0), 0.175, "plastic_black")
        # ducktail over the whole width, a slim high lamp under it
        secs = []
        for (x, y0, z1) in ((-0.600, 1.218, -1.520), (-0.32, 1.206, -1.556), (0.32, 1.206, -1.556), (0.600, 1.218, -1.520)):
            secs.append([(x, y0 - 0.034, -1.440), (x, y0 - 0.010, z1 + 0.012), (x, y0 + 0.010, z1), (x, y0 + 0.016, z1 + 0.012), (x, y0, -1.440)])
        B.hard(loft(secs), "plastic_black", 0.004)
        B.hard(box((0, 1.186, -1.512), (0.30, 0.012, 0.016)), "led_red", 0.002)
        # valance under the tailgate
        B.hard(flat([(-0.600, 0.885), (0.600, 0.885), (0.500, 0.800), (0.300, 0.848), (-0.300, 0.848), (-0.500, 0.800)], -1.435, -1.480),
               "plastic_black", 0.005)

        # exhaust: a transverse can under the tail, perforated shield, twin tips
        yc, zc, rc = 0.742, -1.400, 0.078
        M = mat(basis_y((1, 0, 0)), (0.0, yc, zc))
        B.add(revolve([(0.030, -0.300), (0.066, -0.292), (rc, -0.276), (rc, 0.276), (0.066, 0.292), (0.030, 0.300)], 36), "steel", M)
        for x in (-0.262, 0.262):
            B.add(revolve([(rc + 0.003, x - 0.008), (rc + 0.003, x + 0.008)], 36), "cast_grey", M)
        rows = [[(x, yc + (rc + 0.013) * math.sin(a), zc + (rc + 0.013) * math.cos(a)) for x in np.linspace(-0.235, 0.235, 20)]
                for a in np.radians(np.linspace(100, 250, 10))]
        V, F = grid(rows, {(i, j) for i in (1, 3, 5, 7) for j in range(1, 18) if (j + (i // 2) % 2) % 3})
        B.shell(V, F, 0.0025, lambda p: p - np.array([p[0], yc, zc]), "alu", "alu", 0.0)
        for x in (-0.160, -0.085):
            B.add(sweep([(x, yc - 0.004, zc - 0.055), (x, yc - 0.004, zc - 0.17)], r=0.027, n=20), "steel")
            T_ = mat(basis_y((0, 0.10, -1)), (x, yc - 0.004, zc - 0.135))
            B.add(revolve([(0.029, 0.0), (0.034, 0.010), (0.034, 0.075), (0.031, 0.078), (0.029, 0.074), (0.029, 0.037)], 24, closed=True), "chrome", T_)
            B.add(revolve([(0.0288, 0.030), (0.0288, 0.038)], 20), "lens_dark", T_)
        B.add(sweep(fillet([(0.08, 0.80, -0.92), (0.11, 0.855, -1.12), (0.20, 0.850, -1.32), (0.21, yc + 0.03, zc)], 0.07, 7), r=0.026, n=14), "steel")
        for x in (-0.20, 0.20):
            B.hard(box((x, 0.840, zc), (0.030, 0.050, 0.020)), "powder_black", 0.003)

        # rear bumper: two bent hoops joined by uprights, mounts to the frame, a hitch and hooks
        h1 = fillet([(0.360, 0.560, -1.28), (0.470, 0.565, -1.40), (0.440, 0.570, -1.610), (-0.440, 0.570, -1.610), (-0.470, 0.565, -1.40),
                     (-0.360, 0.560, -1.28)], 0.12, 9)
        B.add(sweep(h1, r=0.023, n=16), "powder_black")
        h2 = fillet([(0.395, 0.570, -1.600), (0.330, 0.664, -1.622), (-0.330, 0.664, -1.622), (-0.395, 0.570, -1.600)], 0.06, 7)
        B.add(sweep(h2, r=0.017, n=14), "powder_black")
        for x in (-0.12, 0.12):
            B.add(sweep([(x, 0.572, -1.610), (x, 0.664, -1.622)], r=0.014, n=12), "powder_black")
        B.hard(flat([(-0.120, 0.60), (0.120, 0.60), (0.095, 0.475), (-0.095, 0.475)], -1.585, -1.597), "powder_black", 0.003)
        B.hard(box((0, 0.520, -1.585), (0.064, 0.064, 0.10)), "powder_black", 0.004)
        B.hard(box((0, 0.520, -1.636), (0.046, 0.046, 0.006)), "lens_dark", 0.001)
        hook = fillet([(0.27, 0.565, -1.62), (0.27, 0.540, -1.665), (0.27, 0.500, -1.655), (0.27, 0.495, -1.625)], 0.02, 4)
        L.add(sweep(hook, r=0.009, n=10), "trim_red")
        # frame seen through the tail
        for (p0, p1, r) in (((0.360, 0.560, -1.30), (0.360, 0.900, -1.42), 0.018), ((0.115, 0.370, -1.285), (0.360, 0.560, -1.31), 0.018),
                            ((0.430, 0.960, -1.00), (0.360, 0.875, -1.42), 0.016)):
            L.add(sweep([p0, p1], r=r, n=12), "powder_black")
        # skid plate up the back
        V, F = grid([[(x, y + (0.02 if abs(x) > 0.2 else 0.0), z) for x in (-0.24 * k, -0.19 * k, 0.19 * k, 0.24 * k)]
                     for (z, y, k) in ((-0.80, 0.332, 1.0), (-1.05, 0.318, 0.48), (-1.27, 0.318, 0.48), (-1.31, 0.340, 1.0), (-1.40, 0.400, 1.0), (-1.50, 0.500, 1.0))])
        B.shell(V, F, 0.006, (0, -1, -0.4), "alu", "alu", 0.0015)
        for x in (-0.14, 0.0, 0.14):
            B.bolt((x, 0.373, -1.360), (0, -0.91, -0.41), 0.010, "steel")

    # -- bed -------------------------------------------------------------------------------
    def bed(self, L, B):
        y0 = float(self.spec["body"]["cargo_bed"]["floor_y"])
        z0, z1 = -0.64, -1.455
        zm = 0.5 * (z0 + z1)
        B.hard(box((0, y0, zm), (1.02, 0.018, z0 - z1)), "plastic_black", 0.003)
        for k in range(9):
            B.hard(box((-0.40 + 0.10 * k, y0 + 0.013, zm), (0.035, 0.012, z0 - z1 - 0.06)), "powder_black", 0.003)
        L.hard(box((0.515, 1.085, zm), (0.014, 0.215, z0 - z1)), "plastic_black", 0.003)
        for zz in (-0.70, -1.05, -1.40):
            L.hard(box((0.505, 1.085, zz), (0.022, 0.19, 0.045)), "powder_black", 0.004)             # wall ribs
        B.hard(box((0, 1.075, z0 + 0.012), (1.02, 0.21, 0.024)), "plastic_black", 0.004)
        L.hard(box((0.40, 0.90, -1.12), (0.012, 0.15, 0.56)), "plastic_black", 0.003)                 # wheelhouse liner
        for z in (-0.76, -1.36):                                                                     # tie-down rings
            L.add(torus(0.020, 0.0045, 20, 8), "steel", mat(basis_y((1, 0, 0)), (0.478, 1.135, z)))
            L.hard(box((0.492, 1.155, z), (0.012, 0.020, 0.022)), "steel", 0.002)
        self.spare(B, (0.0, 1.205, -1.035), -0.16)            # the spare lies tilted in the bed, strapped down
        # intake ducts high behind the seats, either side
        secs = []
        for (y, zc, w, d, tilt) in ((1.06, -0.700, 0.09, 0.10, 0.0), (1.18, -0.700, 0.10, 0.10, 0.0), (1.27, -0.690, 0.13, 0.12, 0.03),
                                    (1.335, -0.670, 0.150, 0.13, 0.05)):
            secs.append([(0.445 + sx * w / 2, y - sz * tilt, zc + sz * d / 2) for (sx, sz) in ((-1, 1), (1, 1), (1, -1), (-1, -1))])
        L.hard(loft(secs), "plastic_black", 0.006)
        top = [np.array(p) for p in secs[-1]]
        c = sum(top) / 4
        n = unit(np.cross(top[1] - top[0], top[3] - top[0]))
        n = n if n[1] > 0 else -n
        L.hard(loft([[c + 0.86 * (p - c) + n * k for p in top] for k in (-0.002, 0.002)]), "lens_dark", 0.0)
        for k in range(5):
            f = (k + 0.5) / 5
            L.add(sweep([top[0] + f * (top[1] - top[0]) + n * 0.003, top[3] + f * (top[2] - top[3]) + n * 0.003], r=0.003, n=6), "powder_black")
        # whip antenna with a pennant
        base = np.array([0.585, 1.212, -1.10])
        B.add(revolve([(0.020, -0.004), (0.020, 0.012), (0.011, 0.020), (0.009, 0.075), (0.005, 0.085)], 14), "powder_black", tr(*base))
        pts = [base + np.array([0.0, 0.08 + 1.10 * t, -0.16 * t * t]) for t in np.linspace(0, 1, 9)]
        B.add(sweep(pts, r=0.0040, n=6), "powder_black")
        a = pts[-1]
        fl = []
        for t in np.linspace(0, 1, 8):
            h = 0.075 * (1 - t) + 0.006
            wv = 0.020 * math.sin(5.0 * t) * t
            fl.append([(a[0] + wv, a[1] - 0.085 + h, a[2] - 0.27 * t), (a[0] + wv, a[1] - 0.085 - h, a[2] - 0.27 * t)])
        V, F = grid(fl)
        B.shell(V, F, 0.0016, (1, 0, 0), "flag_orange", "flag_orange", 0.0)

    def spare(self, part, c, tilt):
        """A light stand-in of the road wheel (same size and tread rhythm), strapped down."""
        P, s, R, lug = self.tyre_profile()
        M = tr(*c) @ rot((1, 0, 0), tilt)
        part.add(revolve([(r, x) for (x, r) in P[::2]], 60, closed=True), "rubber", M)
        n = 20
        for k in range(n):
            for sd in (-1, 1):
                th = TAU * (k + (0.5 if sd > 0 else 0.0)) / n
                for (p0, p1, hw) in (((0.006, R - 0.004), (0.062, R - 0.002), 0.030), ((0.072, R - 0.003), (0.130, R - 0.048), 0.033)):
                    sec = []
                    for (x, r), da in ((p0, 0.04), (p1, -0.05)):
                        cr = np.array([math.cos(th + da), 0, math.sin(th + da)])
                        st = np.array([-cr[2], 0, cr[0]])
                        sec.append([cr * rr + st * ww + np.array([0, sd * x, 0])
                                    for (rr, ww) in ((r - 0.034, -hw), (r - 0.034, hw), (r, hw * 0.80), (r, -hw * 0.80))])
                    part.add(loft(sec), "rubber", M)
        rr = float(self.spec["wheels"]["rim_radius"])
        part.add(revolve([(rr + 0.012, -0.095), (rr + 0.012, 0.095), (rr - 0.016, 0.095), (rr - 0.022, 0.02), (0.06, 0.035), (0.06, -0.02),
                          (rr - 0.03, -0.04), (rr - 0.016, -0.095)], 48, closed=True), "rim_black", M)
        part.add(revolve([(rr - 0.012, 0.094), (rr + 0.026, 0.094), (rr + 0.026, 0.108), (rr - 0.010, 0.108)], 48, closed=True), "rim_ring", M)
        for i in range(16):
            a = TAU * i / 16
            part.bolt((0, 0, 0), (0, 1, 0), 0.0065, "steel", M @ tr((rr + 0.008) * math.cos(a), 0.108, (rr + 0.008) * math.sin(a)))
        for i in range(8):
            a = TAU * i / 8
            e, t, up = np.array([math.cos(a), 0, math.sin(a)]), np.array([-math.sin(a), 0, math.cos(a)]), np.array([0, 1.0, 0])
            part.hard(loft([[e * r + t * w + up * y for (w, y) in ((-hw, 0.030), (hw, 0.030), (hw * 0.6, yt), (-hw * 0.6, yt))]
                            for (r, hw, yt) in ((0.055, 0.018, 0.060), (rr - 0.012, 0.026, 0.088))]), "rim_black", 0.003, M)
        part.add(revolve([(0.070, 0.020), (0.070, 0.062), (0.055, 0.074)], 28), "rim_black", M)
        for x in (-0.13, 0.13):                                # webbing across the wheel, each with a ratchet
            path = [np.array([x, y, z]) for (y, z) in ((-0.140, -0.376), (0.070, -0.403), (0.139, -0.362), (0.139, 0.362), (0.070, 0.403), (-0.10, 0.376))]
            part.add(sweep(fillet(path, 0.03, 4), prof=rrect2(0.004, 0.040, 0.001), up=(0, 0, -1)), "webbing_red", M)
            part.hard(box((x, 0.150, -0.22), (0.052, 0.022, 0.085)), "steel", 0.004, M)

    # -- engine, gearbox, diffs, rack ----------------------------------------------------------
    def drivetrain(self, L, B):
        bd = self.spec["body"]
        eg = bd["engine"]
        ec, es = np.array(eg["centre"], float), np.array(eg["size"], float)
        hx, hy = 0.5 * es[0], 0.5 * es[1]
        sec = [(-hx, -hy), (hx, -hy), (hx, hy - 0.16), (hx - 0.10, hy - 0.06), (-hx + 0.10, hy - 0.06), (-hx, hy - 0.16)]
        B.hard(loft([[(ec[0] + x, ec[1] + y, ec[2] + k * es[2]) for (x, y) in sec] for k in (0.5, -0.5)]), "cast_grey", 0.008)
        for k in range(6):                                                         # cylinder fins and the cam cover
            B.hard(box((0, 0.785 + 0.018 * k, -0.86), (0.40, 0.007, 0.26)), "alu", 0.002)
        B.hard(box((0, 0.910, -0.86), (0.38, 0.045, 0.22)), "powder_black", 0.012)
        cvt = [(0.0, -0.13), (0.16, -0.10), (0.20, 0.0), (0.14, 0.12), (-0.05, 0.16), (-0.20, 0.12), (-0.24, -0.02), (-0.18, -0.13)]
        L.hard(loft([[(hx + dx, ec[1] + y * k, ec[2] + z * k) for (z, y) in cvt] for (dx, k) in ((0.002, 1.0), (0.07, 0.90))]), "plastic_black", 0.006)
        fd = np.array(bd["front_diff"], float)
        B.hard(loft([[(fd[0] + x, fd[1] + y, fd[2] + dz) for (x, y) in rrect2(w, h, 0.03, 2)] for (w, h, dz) in ((0.18, 0.14, 0.09), (0.17, 0.12, -0.10))]),
               "alu", 0.006)
        B.add(sweep([fd + np.array([0, 0, -0.10]), np.array([0, 0.40, 0.70])], r=0.025, n=12), "steel")
        # transaxle: ribbed cast case, its round rear cover facing the chase camera
        ta = np.array(bd["rear_transaxle"], float)

        def c8(w, h, ch):
            return [(w, h - ch), (w - ch, h), (-w + ch, h), (-w, h - ch), (-w, -h + ch), (-w + ch, -h), (w - ch, -h), (w, -h + ch)]
        B.hard(loft([[(x, ta[1] + dy + y, z) for (x, y) in c8(w, h, ch)] for (w, h, ch, dy, z) in
                     ((0.115, 0.16, 0.04, 0.03, -0.95), (0.115, 0.13, 0.045, 0.01, -1.14), (0.100, 0.105, 0.04, 0.02, -1.27))]), "alu", 0.006)
        for z in (-1.00, -1.06, -1.18, -1.23):
            B.hard(box((0, ta[1] + 0.085, z), (0.18, 0.12, 0.010)), "alu", 0.003)
        Mz = mat(basis_y((0, 0, -1)), (0, ta[1] + 0.02, -1.262))
        B.add(revolve([(0.092, 0.0), (0.092, 0.016), (0.080, 0.022), (0.045, 0.026), (0.040, 0.046), (0.020, 0.050)], 32), "cast_grey", Mz)
        for i in range(8):
            a = TAU * i / 8
            B.bolt((0.078 * math.cos(a), ta[1] + 0.02 + 0.078 * math.sin(a), -1.283), (0, 0, -1), 0.008, "steel")
        B.hard(box((0.0, 0.640, -1.14), (0.17, 0.10, 0.20)), "cast_grey", 0.010)                  # gear case hump
        for s in (-1, 1):
            B.add(revolve([(0.050, 0.0), (0.050, 0.018), (0.036, 0.026)], 24), "cast_grey", mat(basis_y((s, 0, 0)), (s * 0.112, ta[1], ta[2])))
        # hoses: coolant and breather, so the bay is not a clean void
        for (p, r, m) in (([(0.20, 0.72, -0.95), (0.13, 0.76, -1.10), (0.10, 0.70, -1.28), (-0.06, 0.68, -1.20)], 0.014, "rubber"),
                          ([(-0.22, 0.80, -0.94), (-0.14, 0.78, -1.12), (-0.13, 0.62, -1.30), (-0.07, 0.53, -1.24)], 0.012, "rubber"),
                          ([(-0.05, 0.69, -1.10), (-0.13, 0.82, -1.18), (-0.20, 0.90, -1.22)], 0.007, "webbing_red")):
            B.add(sweep(fillet(p, 0.07, 6), r=r, n=10), m)
        tie_in = self.k.corner["FL"]["tie"][0]
        B.add(sweep([(-tie_in[0] + 0.03, tie_in[1], tie_in[2]), (tie_in[0] - 0.03, tie_in[1], tie_in[2])], r=0.022, n=14), "alu")
        for s in (-1, 1):
            B.add(revolve([(0.024, 0.0), (0.026, 0.012), (0.018, 0.024), (0.022, 0.034), (0.014, 0.05)], 14), "plastic_black",
                  tr(s * (tie_in[0] - 0.03), tie_in[1], tie_in[2]) @ rot((0, 0, 1), -s * math.pi / 2))

    # -- frame: rails, front clip, shock towers, rear subframe and mounts ----------------------
    def frame(self, L, B):
        sp = self.spec
        fr = sp["suspension"]["front"]
        rr = sp["suspension"]["rear"]
        r = 0.020
        lh, uh = fr["lower_hinge"], fr["upper_hinge"]
        # main rails under the cab
        L.add(sweep(fillet([(0.43, 0.42, -1.00), (0.43, 0.42, 0.62), (lh[1][0] - 0.045, lh[1][1], lh[1][2] - 0.10)], 0.1, 5),
                    r=r), "powder_black")
        # front clip: lower-hinge rail, upper-hinge rail, uprights to the shock tower
        lh, uh = fr["lower_hinge"], fr["upper_hinge"]
        st = np.array(fr["shock_top"], float)
        L.add(sweep([(lh[0][0] - 0.045, lh[0][1], lh[0][2] + 0.06), (lh[1][0] - 0.045, lh[1][1], lh[1][2] - 0.10)], r=r),
              "powder_black")
        L.add(sweep([(uh[0][0] - 0.05, uh[0][1], uh[0][2] + 0.06), (uh[1][0] - 0.05, uh[1][1], uh[1][2] - 0.10)], r=r),
              "powder_black")
        for z in (lh[0][2] + 0.05, lh[1][2] - 0.08):
            L.add(sweep([(lh[0][0] - 0.045, lh[0][1], z), (uh[0][0] - 0.05, uh[0][1], z)], r=0.016), "powder_black")
        for h in lh + uh:
            hp = np.array(h, float)
            for dz in (-0.034, 0.034):
                L.add(box(hp + np.array([-0.012, 0.0, dz]), (0.05, 0.05, 0.006)), "powder_black")
        # shock tower: two tubes up to a cross bar above the top eye
        L.add(sweep(fillet([(uh[0][0] - 0.05, uh[0][1], st[2] + 0.12), (st[0] - 0.05, st[1] + 0.05, st[2] + 0.04),
                            (st[0] - 0.05, st[1] + 0.05, st[2] - 0.04), (uh[0][0] - 0.05, uh[0][1], st[2] - 0.14)], 0.05, 4),
                    r=0.016), "powder_black")
        B.add(sweep([(-st[0] + 0.05, st[1] + 0.05, st[2]), (st[0] - 0.05, st[1] + 0.05, st[2])], r=0.018), "powder_black")
        Ms = self.node_matrix("shock_body_FL")
        ex = Ms[:3, 0]
        for sgn in (-1, 1):
            c = st + ex * sgn * 0.024
            L.add(loft([[c + ex * 0.003 + q for q in ((-0.03, 0.075, 0), (0.03, 0.075, 0), (0.025, -0.012, 0), (-0.025, -0.012, 0))],
                        [c - ex * 0.003 + q for q in ((-0.03, 0.075, 0), (0.03, 0.075, 0), (0.025, -0.012, 0), (-0.025, -0.012, 0))]]),
                  "powder_black")
        # rear: cross member over the shock tops (under the bed), rod brackets, pivot brackets
        rt = np.array(rr["shock_top"], float)
        B.add(sweep([(-0.43, 0.42, -1.00), (0.43, 0.42, -1.00)], r=0.02), "powder_black")
        L.add(sweep([(0.43, 0.42, -1.00), (0.43, rt[1] + 0.045, -1.00)], r=0.018), "powder_black")
        B.add(sweep([(-0.52, rt[1] + 0.045, rt[2]), (0.52, rt[1] + 0.045, rt[2])], r=0.02), "powder_black")
        Ms = self.node_matrix("shock_body_RL")
        ex = Ms[:3, 0]
        for sgn in (-1, 1):
            c = rt + ex * sgn * 0.024
            L.add(loft([[c + ex * 0.003 + q for q in ((-0.03, 0.07, 0), (0.03, 0.07, 0), (0.025, -0.012, 0), (-0.025, -0.012, 0))],
                        [c - ex * 0.003 + q for q in ((-0.03, 0.07, 0), (0.03, 0.07, 0), (0.025, -0.012, 0), (-0.025, -0.012, 0))]]),
                  "powder_black")
        ru, rl = np.array(rr["rod_upper"][0], float), np.array(rr["rod_lower"][0], float)
        L.add(loft([[(ru[0] - 0.055, ru[1] + 0.05, ru[2] + 0.06), (ru[0] - 0.055, ru[1] + 0.05, ru[2] - 0.10),
                     (rl[0] - 0.05, rl[1] - 0.04, rl[2] - 0.06), (rl[0] - 0.05, rl[1] - 0.04, rl[2] + 0.12)],
                    [(ru[0] - 0.040, ru[1] + 0.05, ru[2] + 0.06), (ru[0] - 0.040, ru[1] + 0.05, ru[2] - 0.10),
                     (rl[0] - 0.035, rl[1] - 0.04, rl[2] - 0.06), (rl[0] - 0.035, rl[1] - 0.04, rl[2] + 0.12)]]), "powder_black")
        for p in (ru, rl):
            for sgn in (-1, 1):
                L.add(box((p[0] - 0.022, p[1], p[2] + sgn * 0.018), (0.04, 0.034, 0.006)), "powder_black")
        L.add(sweep([(ru[0] - 0.03, ru[1] + 0.05, ru[2]), (0.40, rt[1] + 0.05, rt[2] - 0.05)], r=0.018), "powder_black")
        pv = np.array(rr["trailing_pivot"], float)
        for dx in (-0.052, 0.052):
            L.add(box(pv + np.array([dx, -0.03, 0.0]), (0.006, 0.12, 0.10)), "powder_black")

    # -- cage, roof, light bar, mirrors ------------------------------------------------------
    def cage(self, L, B):
        rf = self.spec["body"]["roof"]
        r = 0.5 * float(rf["tube"])
        yf, yr, zf, zr = rf["front_y"], rf["y"], rf["front_z"], rf["rear_z"]
        wf, wr = 0.5 * rf["front_width"], 0.5 * rf["width"]
        tf, trr = yf - 0.045, yr - 0.045                      # tube centres under the roof
        # A-pillar and roof rail: one raked tube with a big bend
        A = [(0.600, 0.440, 0.600), (0.632, 1.060, 0.655), (wf - 0.045, tf, zf), (wr - 0.045, trr, zr)]
        ap = fillet(A, 0.17, 12)                              # 0, 13 points a bend, the end
        # main hoop behind the seats: one tube over the full width
        hoop = [(0.600, 0.420, -0.470), (0.640, 1.060, -0.500), (wr - 0.050, trr - 0.002, zr), (-wr + 0.050, trr - 0.002, zr),
                (-0.640, 1.060, -0.500), (-0.600, 0.420, -0.470)]
        hb = fillet(hoop, 0.12, 12)
        B.add(sweep(hb, r=r, n=18), "powder_black")
        node = hb[14 + 6]                                     # the middle of the hoop's shoulder: rail and down tube meet it there
        ap[-1] = node
        L.add(sweep(ap, r=r, n=18), "powder_black")
        q = ap[14 + 7]
        B.add(sweep([(-q[0], q[1], q[2]), (q[0], q[1], q[2])], r=r * 0.85, n=16), "powder_black")
        # rear down tubes to the bed corners, bent like a fastback, and their cross tube
        D = [node, (wr - 0.085, trr - 0.145, zr - 0.40), (0.560, 1.225, -1.330)]
        dp = fillet(D, 0.22, 12)
        L.add(sweep(dp, r=r * 0.92, n=16), "powder_black")
        mid = dp[1]                                           # high, so it stays above the helmet from the chase camera
        B.add(sweep([(-mid[0], mid[1], mid[2]), (mid[0], mid[1], mid[2])], r=0.018, n=14), "powder_black")
        L.hard(box((0.560, 1.226, -1.335), (0.085, 0.012, 0.085)), "powder_black", 0.003)
        for (dx, dz) in ((-0.03, 0.03), (0.03, 0.03), (-0.03, -0.03), (0.03, -0.03)):
            L.bolt((0.560 + dx, 1.232, -1.335 + dz), (0, 1, 0), 0.007, "steel")
        # harness bar and the X in the main hoop
        B.add(sweep([(-0.625, 1.300, -0.535), (0.625, 1.300, -0.535)], r=0.021, n=16), "powder_black")
        for s in (-1, 1):
            B.add(sweep([(s * 0.590, 1.312, -0.537), (s * 0.235, trr - 0.004, zr)], r=0.016, n=12), "powder_black")
        B.add(sweep([(-0.60, 0.995, 0.645), (0.60, 0.995, 0.645)], r=0.022, n=14), "powder_black")

        def gus(p, a, b, la, lb, t=0.005):
            """A flat gusset in the corner p between the tubes along a and b."""
            p, a, b = np.array(p, float), unit(a), unit(b)
            n = unit(np.cross(a, b)) * t / 2
            q = [p + a * 0.012 + b * 0.012, p + a * la, p + a * la * 0.55 + b * lb * 0.42, p + b * lb]
            L.hard(loft([[v - n for v in q], [v + n for v in q]]), "powder_black", 0.0012)
        def web(arc):
            """A plate filling the inside of a bend, welded to the tube along the arc."""
            arc = [np.array(p, float) for p in arc]
            a, b = unit(arc[1] - arc[0]), unit(arc[-1] - arc[-2])
            c0, c1 = arc[0] - a * 0.015, arc[-1] + b * 0.015
            m = 0.5 * (c0 + c1) + 0.12 * (arc[len(arc) // 2] - 0.5 * (c0 + c1))
            n = unit(np.cross(a, b)) * 0.0025
            poly = [c0] + arc[::2] + [c1, m]
            L.hard(loft([[p - n for p in poly], [p + n for p in poly]]), "powder_black", 0.0012)
            L.add(revolve([(0.016, -0.0045), (0.016, 0.0045)], 14), "steel", mat(basis_y(n), 0.45 * arc[len(arc) // 2] + 0.55 * m))
        web(ap[14:27])
        web(hb[14:27])
        dn = np.array(hoop[1]) - np.array(hoop[2])
        gus(node + unit(dn) * 0.03, ap[-2] - ap[-1], dn, 0.16, 0.16)
        gus(node + unit(dn) * 0.03, dp[1] - dp[0], dn, 0.17, 0.17)
        gus((0.615, 1.300, -0.535), (-1, 0, 0), (0.05, -1, 0.1), 0.12, 0.12)

        # moulded roof: narrower ahead, channels pressed along it, turned-down edges, a visor lip and a rear kick
        zm = 0.5 * (zf + zr) - 0.1
        st = [(zf + 0.175, yf - 0.020, wf - 0.055), (zf + 0.060, yf + 0.004, wf - 0.005), (zf - 0.16, yf + 0.024, wf + 0.020),
              (zm, 0.5 * (yf + yr) + 0.018, 0.5 * (wf + wr) + 0.020), (zr + 0.10, yr + 0.012, wr + 0.018),
              (zr - 0.10, yr + 0.004, wr - 0.005), (zr - 0.185, yr + 0.022, wr - 0.050)]
        G = []
        for i, (z, y, w) in enumerate(st):
            dp_ = 0.016 if 0 < i < len(st) - 1 else 0.004
            half = [(0.125, y), (0.150, y - dp_), (0.255, y - dp_), (0.280, y - 0.001), (w - 0.055, y - 0.008), (w, y - 0.026), (w + 0.004, y - 0.056)]
            G.append([(-x, yy, z) for (x, yy) in reversed(half)] + [(x, yy, z) for (x, yy) in half])
        V, F = grid(G)
        nc = len(G[0]) - 1
        mats = ["paint_graphite" if j in (2, nc - 3) and 1 <= i <= 4 else "plastic_black" for i in range(len(G) - 1) for j in range(nc)]
        B.shell(V, F, 0.010, lambda p: np.array([1.5 * np.sign(p[0]) if abs(p[0]) > 0.45 else 0.0, 1, 0]), mats, "plastic_black", 0.003)
        sz, sy = [s[0] for s in st][::-1], [s[1] for s in st][::-1]
        for z in (zf - 0.02, zm, zr + 0.06):
            L.bolt((0.2025, float(np.interp(z, sz, sy)) - 0.016, z), (0, 1, 0), 0.012, "steel")
        zc = 0.5 * (st[2][0] + st[3][0])
        self.number(B, (0, float(np.interp(zc, sz, sy)), zc), (-1, 0, 0), (0, st[2][1] - st[3][1], st[2][0] - st[3][0]), 0.27, "trim_white", width=0.225)
        # LED light bar on the roof's front edge, above the visor (out of the driver's view)
        ly, lz, Wb = yf + 0.034, zf + 0.130, 0.36
        sec = [(-0.030, -0.028), (0.024, -0.032), (0.034, -0.024), (0.034, 0.024), (0.024, 0.032), (-0.030, 0.028)]
        B.hard(loft([[(x, ly + y, lz + z) for (z, y) in sec] for x in (-Wb, Wb)]), "powder_black", 0.003)
        B.hard(box((0, ly, lz + 0.035), (2 * Wb - 0.03, 0.044, 0.004)), "lens_dark", 0.001)
        for k in range(18):
            B.hard(box((-Wb + 0.035 + k * (2 * Wb - 0.07) / 17, ly, lz + 0.038), (0.030, 0.030, 0.004)), "led_white", 0.0015)
        for k in range(24):
            B.add(box((-Wb + 0.02 + k * (2 * Wb - 0.04) / 23, ly, lz - 0.036), (0.004, 0.050, 0.016)), "powder_black")
        L.hard(box((Wb + 0.012, ly - 0.012, lz - 0.02), (0.012, 0.075, 0.070)), "powder_black", 0.003)
        # mirrors on the A-pillars
        hub = np.array(A[1]) + 0.385 * (np.array(A[2]) - np.array(A[1]))
        mp = hub + (0.155, 0.030, 0.045)
        L.add(sweep([hub, 0.5 * (hub + mp) + (0, -0.012, 0.01), mp], r=0.009, n=10), "powder_black")
        L.add(revolve([(0.031, -0.018), (0.031, 0.018)], 16), "powder_black", mat(basis_y(np.array(A[2]) - np.array(A[1])), hub))
        sh = [(-0.070, -0.040), (0.062, -0.046), (0.080, -0.020), (0.070, 0.046), (-0.062, 0.040), (-0.076, 0.014)]
        Mm = mat(None, mp + (0.03, 0, 0)) @ rot((0, 1, 0), 0.15)
        L.hard(loft([[(x * k, y * k, z) for (x, y) in sh] for (k, z) in ((0.72, 0.040), (1, 0.010), (1, -0.014))]), "plastic_black", 0.004, Mm)
        L.hard(loft([[(x * 0.90, y * 0.88, z) for (x, y) in sh] for z in (-0.0135, -0.0155)]), "chrome", 0.0005, Mm)

    # -- one seat ----------------------------------------------------------------------------
    def seat(self, B, side, harness=True):
        h = np.array(self.spec["body"]["seat_h_point"], float)
        L = Part()
        xc = h[0]
        fl = self.spec["body"]["floor_pan_y"]
        cy = h[1] - 0.08          # cushion surface under the hip
        L.hard(box((xc, 0.5 * (fl + 0.06 + cy - 0.08), h[2] + 0.14), (0.32, cy - 0.08 - fl - 0.06, 0.30)), "powder_black", 0.006)
        # cushion: U-section lofted fore-aft, a rounded front edge, quilted insert
        secs = []
        zs = np.linspace(h[2] - 0.06, h[2] + 0.38, 14)
        for i, z in enumerate(zs):
            f = i / (len(zs) - 1)
            bol = 0.07 + 0.02 * math.sin(math.pi * f)
            ys = cy - 0.03 * f ** 3
            yb = cy - 0.10
            base2 = [(-0.24, yb), (0.24, yb), (0.245, ys + bol - 0.03), (0.225, ys + bol), (0.19, ys + bol + 0.005),
                     (0.15, ys + 0.012), (0.10, ys), (-0.10, ys), (-0.15, ys + 0.012), (-0.19, ys + bol + 0.005),
                     (-0.225, ys + bol), (-0.245, ys + bol - 0.03)]
            secs.append([(xc + a, b, z) for (a, b) in chaikin(base2, 1)])
        last = np.array(secs[-1])
        cen = last.mean(0)
        for (dz, k) in ((0.016, 0.93), (0.026, 0.74)):
            secs.append([tuple(cen + (q - cen) * k + np.array([0, 0, dz])) for q in last])
        L.add(loft(secs), "seat_vinyl")
        for k in range(4):
            L.hard(box((xc, cy + 0.006, h[2] + 0.02 + 0.085 * k), (0.21, 0.022, 0.078)), "seat_fabric", 0.006)
        # back: an angular shell with hips, waist, shoulder wings and a necked headrest
        base = np.array([xc, cy - 0.02, h[2] - 0.10])
        top = np.array([xc, cy + 0.66, h[2] - 0.30])
        up = unit(top - base)
        X = np.array([1.0, 0, 0])
        fwd = unit(np.cross(X, up))
        fwd = -fwd if fwd[2] < 0 else fwd
        Lb = np.linalg.norm(top - base)
        tab = np.array([(0.00, 0.235, 0.12), (0.22, 0.240, 0.13), (0.42, 0.220, 0.09), (0.60, 0.250, 0.12), (0.70, 0.235, 0.10), (0.77, 0.140, 0.050),
                        (0.82, 0.125, 0.055), (0.90, 0.135, 0.065), (0.97, 0.120, 0.055), (1.02, 0.085, 0.040)])
        secs = []
        for (t, w, wd) in tab:
            o = base + up * (t * Lb)
            b = -0.035 - 0.015 * math.sin(math.pi * min(1.0, t))
            secs.append([o + X * a + fwd * c for (a, c) in (
                (-0.8 * w, b), (0.8 * w, b), (1.0 * w, 0.0), (1.02 * w, wd - 0.02), (0.92 * w, wd + 0.006), (0.62 * w, 0.046), (0.52 * w, 0.040),
                (-0.52 * w, 0.040), (-0.62 * w, 0.046), (-0.92 * w, wd + 0.006), (-1.02 * w, wd - 0.02), (-1.0 * w, 0.0))])
        L.hard(loft(secs), "seat_vinyl", 0.008)
        at = lambda t, x, f: base + up * (t * Lb) + X * x + fwd * f                               # noqa: E731
        for (t0, t1, w0, w1) in ((0.06, 0.20, 0.112, 0.112), (0.215, 0.36, 0.112, 0.105), (0.375, 0.52, 0.105, 0.118), (0.535, 0.66, 0.118, 0.110)):
            L.hard(loft([[at(t0, -w0, f), at(t0, w0, f), at(t1, w1, f), at(t1, -w1, f)] for f in (0.030, 0.052)]), "seat_fabric", 0.006)
        L.hard(loft([[at(0.87, -0.07, f), at(0.87, 0.07, f), at(0.95, 0.06, f), at(0.95, -0.06, f)] for f in (0.040, 0.062)]), "seat_fabric", 0.005)
        for s in (-1, 1):                                                   # accent on the wings
            pp = [at(t, s * 0.97 * float(np.interp(t, tab[:, 0], tab[:, 1])), float(np.interp(t, tab[:, 0], tab[:, 2])) - 0.002) for t in (0.48, 0.60, 0.70)]
            L.hard(sweep(pp, prof=rrect2(0.012, 0.022, 0.002), up=fwd), "trim_red", 0.001)
        for (t, w) in ((0.10, 0.16), (0.40, 0.15), (0.60, 0.17)):           # ribs on the shell's back, seen from behind
            L.hard(loft([[at(t + dt, x, f) for (x, f) in ((-w, -0.044), (w, -0.044), (w * k, -0.066), (-w * k, -0.066))]
                         for (dt, k) in ((0.0, 1.0), (0.05, 0.95))]), "plastic_black", 0.004)
        if harness:
            buckle = np.array([xc, cy + 0.06, h[2] + 0.12])
            strap = rrect2(0.004, 0.046, 0.0015)
            for s in (-1, 1):
                pts = [np.array([xc + s * 0.09, 1.322, -0.535]), at(0.76, s * 0.085, 0.075), at(0.55, s * 0.075, 0.062), at(0.25, s * 0.05, 0.07),
                       buckle + X * s * 0.02 + np.array([0, 0.01, 0])]
                L.add(sweep(fillet(pts, 0.04, 4), prof=strap, up=(0, 1, 0)), "webbing_red")
                L.add(sweep([np.array([xc + s * 0.24, cy - 0.02, h[2] - 0.04]), np.array([xc + s * 0.19, cy + 0.085, h[2] + 0.04]), buckle + X * s * 0.03],
                            prof=strap, up=(0, 1, 0)), "webbing_red")
            L.hard(box(buckle + np.array([0, 0.01, 0]), (0.07, 0.014, 0.07)), "steel", 0.003)
        B.merge(L if side > 0 else L.mirrored())

    # -- race number ----------------------------------------------------------------------------
    def number(self, part, c, u, v, h, m, width=None, digits="27"):
        """Digits as thin plates on a plane: c the middle, u to the reader's right, v up, h the height."""
        D = {"2": [(0.00, 0.78), (0.00, 0.84), (0.16, 1.00), (0.84, 1.00), (1.00, 0.84), (1.00, 0.56), (0.34, 0.20), (1.00, 0.20), (1.00, 0.00),
                   (0.00, 0.00), (0.00, 0.24), (0.68, 0.62), (0.68, 0.76), (0.62, 0.81), (0.38, 0.81), (0.32, 0.76), (0.32, 0.70), (0.00, 0.70)],
             "7": [(0.00, 1.00), (1.00, 1.00), (1.00, 0.76), (0.56, 0.00), (0.20, 0.00), (0.62, 0.80), (0.00, 0.80)]}
        c, u, v = np.array(c, float), unit(u), unit(v)
        n = unit(np.cross(u, v))
        w = 0.60 * h if width is None else 0.5 * (width - 0.10 * h)
        gap = 0.12 * h
        x0 = -0.5 * (len(digits) * w + (len(digits) - 1) * gap)
        for i, d in enumerate(digits):
            pts = [c + u * (x0 + i * (w + gap) + w * a + 0.10 * h * (b - 0.5)) + v * h * (b - 0.5) for (a, b) in D[d]]
            part.add(loft([[p - n * 0.001 for p in pts], [p + n * 0.0026 for p in pts]]), m)

    # ------------------------------------------------------------ the driver (node `driver`)
    def driver(self):
        """A seated driver in a race suit: full-face helmet, gloves on the rim at 9 and 3, belts. Static,
        wholly in his own node (hidden for the cockpit camera), authored in the body's frame."""
        D = self.P("driver")
        xc = float(self.spec["body"]["seat_h_point"][0])
        X = np.array([1.0, 0, 0])
        lean = unit(np.array([0.0, 0.66, -0.175]))
        fw = np.array([0.0, -lean[2], lean[1]])
        hip = np.array([xc, 0.775, -0.195])
        tab = np.array([  # s up the spine, half width, depth back, depth front, shift forward
            (-0.06, 0.120, 0.070, 0.090, 0.01), (-0.03, 0.160, 0.085, 0.115, 0.01), (0.02, 0.172, 0.090, 0.125, 0.01), (0.10, 0.162, 0.085, 0.122, 0.005),
            (0.18, 0.156, 0.084, 0.118, 0.0), (0.27, 0.166, 0.088, 0.122, 0.0), (0.34, 0.178, 0.090, 0.124, 0.0), (0.40, 0.186, 0.086, 0.112, 0.0),
            (0.445, 0.178, 0.076, 0.088, 0.0), (0.475, 0.140, 0.062, 0.068, 0.0), (0.495, 0.085, 0.052, 0.056, 0.005), (0.53, 0.066, 0.050, 0.054, 0.010)])
        n = 32

        def dims(s):
            return [float(np.interp(s, tab[:, 0], tab[:, i])) for i in range(1, 5)]

        def ring(s):
            w, b, f, o = dims(s)
            out = []
            for k in range(n):
                ca, sa = math.cos(TAU * k / n), math.sin(TAU * k / n)
                fold = 0.0022 * math.sin(60 * s + 3 * ca) * max(0.0, 1 - abs(s - 0.14) / 0.14)      # cloth folds over the belly
                out.append(hip + lean * s + fw * o + X * w * np.sign(ca) * abs(ca) ** 0.80 +
                           fw * ((f if sa > 0 else b) * abs(sa) ** 0.80 + fold) * np.sign(sa))
            return out

        def front(s, dx, off=0.006):
            """A point on the chest at s, dx from the middle, off above the cloth."""
            w, b, f, o = dims(s)
            q = min(0.98, abs(dx) / w) ** (1 / 0.80)
            return hip + lean * s + fw * (o + f * max(0.0, 1 - q * q) ** 0.40 + off) + X * dx
        V, F = loft([ring(s) for s in np.concatenate([np.linspace(-0.06, 0.40, 24), tab[8:, 0]])])
        mats = []
        for f in F:
            c = np.mean([V[i] for i in f], axis=0)
            mats.append("suit_black" if len(f) > 4 or abs(c[0] - xc) > 0.78 * dims((c - hip) @ lean)[0] else "suit_light")
        D.add((V, F), mats)
        # arms: shoulder, elbow, wrist in one sleeve, the wrist behind the rim at 9 and 3
        st = self.spec["steering"]
        wc = np.array(st["wheel_centre"], float)
        ax = -unit(st["column_axis"])                       # toward the driver
        R = float(st["wheel_radius"])
        tang = unit(np.cross(ax, X))
        tang = -tang if tang[1] < 0 else tang

        def along(path):
            return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.array(path), axis=0), axis=1))])
        for sd in (1, -1):
            g = wc + X * sd * R
            wrist = g + X * sd * 0.030 + ax * 0.082 - tang * 0.018
            sh = hip + lean * 0.405 + X * sd * 0.175 + fw * 0.005
            el = 0.5 * (sh + wrist) + X * sd * 0.085 + np.array([0, -0.145, -0.02])
            path = resample(fillet([sh + np.array([-sd * 0.06, 0.012, 0]), sh, el, wrist], 0.075, 8), 44)
            Lp = along(path)
            kn = float(Lp[int(np.argmin([np.linalg.norm(p - el) for p in path]))])
            rad = [float(np.interp(d, [0, 0.06, 0.5 * kn, kn, kn + 0.05, Lp[-1] - 0.03, Lp[-1]], [0.056, 0.067, 0.056, 0.051, 0.052, 0.039, 0.035])) +
                   0.0035 * math.sin(150 * d) * math.exp(-((d - kn) / 0.07) ** 2) + 0.002 * math.sin(95 * d) for d in Lp]
            V, F = sweep(path, r=1.0, n=18, scale=rad)
            mats = []
            for k, f in enumerate(F):
                d = Lp[min(k // 18, len(Lp) - 1)] / Lp[-1]
                mats.append("suit_orange" if 0.30 < d < 0.37 and len(f) == 4 else "suit_light")
            D.add((V, F), mats)
            D.add(sweep(path[-4:] + [path[-1] + unit(path[-1] - path[-2]) * 0.012], r=0.041, n=18, scale=[1, 1, 1, 0.98, 0.80]), "glove_black")                            # cuff
            self.glove(D, g, X * sd, ax, tang, wrist)
        # legs and boots
        for sd in (1, -1):
            hipj = hip + X * sd * 0.085 + np.array([0, 0.000, 0.04])
            knee = np.array([xc + sd * 0.120, 0.850, 0.265])
            ank = np.array([xc + sd * 0.085, 0.500, 0.470])
            path = resample(fillet([hipj, knee, ank], 0.085, 10), 40)
            Lp = along(path)
            kn = float(Lp[int(np.argmin([np.linalg.norm(p - knee) for p in path]))])
            rad = [float(np.interp(d, [0, 0.10, kn - 0.06, kn, kn + 0.12, Lp[-1]], [0.084, 0.082, 0.067, 0.063, 0.058, 0.044])) +
                   0.003 * math.sin(130 * d) * math.exp(-((d - kn) / 0.10) ** 2) for d in Lp]
            V, F = sweep(path, r=1.0, n=20, scale=rad)
            mats = []
            for f in F:
                c = np.mean([V[i] for i in f], axis=0)
                i = int(np.argmin([np.linalg.norm(p - c) for p in path]))
                mats.append("suit_black" if (c[0] - path[i][0]) * sd > 0.72 * rad[i] else "suit_light")
            D.add((V, F), mats)
            foot = [ank + (0, 0.03, -0.012), ank + (0, -0.030, -0.004), ank + (0, -0.062, 0.030), ank + (0, -0.040, 0.085), ank + (0, -0.005, 0.125)]
            D.add(sweep(resample(fillet(foot, 0.04, 5), 18), prof=[(0.040 * math.cos(TAU * i / 16), 0.046 * math.sin(TAU * i / 16)) for i in range(16)],
                        up=(0, 0, 1), scale=list(np.interp(np.linspace(0, 1, 18), [0, 0.3, 0.6, 0.9, 1], [1.02, 1.1, 1.0, 0.9, 0.55]))), "glove_black")
        # belts over the chest and lap
        strap = rrect2(0.004, 0.050, 0.0015)
        for sd in (1, -1):
            pts = [np.array([xc + sd * 0.095, 1.322, -0.535]), hip + lean * 0.535 + X * sd * 0.098 - fw * 0.09, hip + lean * 0.500 + X * sd * 0.100 + fw * 0.012]
            pts += [front(s, sd * (0.028 + 0.066 * (s - 0.05) / 0.38), 0.010) for s in np.linspace(0.43, 0.05, 9)]
            D.add(sweep(fillet(pts, 0.03, 4), prof=strap, up=(0, 1, 0)), "webbing_red")
            lp = [np.array([xc + sd * 0.215, 0.740, -0.270])] + [front(0.030 + 0.06 * q, sd * q, 0.012) for q in (0.160, 0.120, 0.070, 0.02)]
            D.add(sweep(lp, prof=strap, up=(0, 1, 0)), "webbing_red")
        D.add(revolve([(0.036, 0.0), (0.036, 0.012), (0.026, 0.018)], 20), "steel", mat(basis_y(fw), front(0.035, 0.0, 0.012)))
        # neck brace and the helmet
        nk = hip + lean * 0.505
        D.add(sweep([nk + X * (0.085 * math.cos(a)) + fw * (0.075 * math.sin(a)) + lean * (0.010 - 0.014 * math.sin(a))
                     for a in np.linspace(0, TAU, 28, endpoint=False)], prof=rrect2(0.034, 0.040, 0.010), closed=True, up=(0, 1, 0)), "glove_black")
        self.helmet(D, np.array([xc, 1.410, -0.205]))

    def glove(self, D, g, r_, a_, t_, wrist):
        """A gloved hand on the rim at g: r_ outward, a_ toward the driver, t_ along the rim (up)."""
        rim = 0.0155

        def at(deg, rad, tt):
            p = math.radians(deg)
            return g + (r_ * math.cos(p) + a_ * math.sin(p)) * rad + t_ * tt
        kn = at(40, rim + 0.020, -0.002)
        d = unit(kn - wrist)
        nrm = unit(np.cross(d, t_))
        nrm = nrm if nrm @ r_ > 0 else -nrm                   # the back of the hand faces out of the wheel
        secs = []
        for (f, w, th) in ((0.0, 0.026, 0.022), (0.18, 0.030, 0.021), (0.45, 0.039, 0.019), (0.80, 0.042, 0.017), (1.0, 0.040, 0.014), (1.10, 0.033, 0.009)):
            c = wrist + (kn - wrist) * f
            secs.append([c + t_ * w * np.sign(math.cos(b)) * abs(math.cos(b)) ** 0.7 + nrm * th * np.sign(math.sin(b)) * abs(math.sin(b)) ** 0.7
                         for b in (TAU * i / 18 for i in range(18))])
        D.add(loft(secs), "glove_black")
        for (tt, fr, end) in ((0.030, 0.0094, -165), (0.0100, 0.0098, -178), (-0.0105, 0.0094, -170), (-0.030, 0.0084, -150)):
            path = [at(p, rim + fr + 0.001, tt) for p in np.linspace(42, end, 16)]
            sc = [fr * (1 - 0.18 * i / 15 + 0.08 * math.exp(-((i - 6) / 1.2) ** 2) + 0.06 * math.exp(-((i - 11) / 1.2) ** 2)) for i in range(16)]
            e = unit(path[-1] - path[-2])
            D.add(sweep(path + [path[-1] + e * 0.005, path[-1] + e * 0.008], r=1.0, n=10, scale=sc + [sc[-1] * 0.75, sc[-1] * 0.35]), "glove_black")
        D.hard(loft([[kn - d * b + t_ * w + nrm * k * h for (w, k) in ((-0.032, 1), (0.032, 1), (0.026, 1.35), (-0.026, 1.35))]
                     for (b, h) in ((0.030, 0.0145), (0.004, 0.0125))]), "suit_orange", 0.002)     # knuckle pad
        th = fillet([wrist + d * 0.030 + t_ * 0.026, at(75, rim + 0.022, 0.044), at(125, rim + 0.013, 0.036), at(165, rim + 0.012, 0.026)], 0.02, 5)
        D.add(sweep(th, r=1.0, n=10, scale=list(np.linspace(0.0135, 0.0085, len(th)))), "glove_black")

    def helmet(self, D, c):
        """Full-face off-road helmet: an ovoid shell drawn out into a chin bar, eye port, visor, peak."""
        M = tr(*c) @ rot((1, 0, 0), 0.05) @ np.diag([0.94, 0.94, 0.94, 1.0])
        nu = 56

        def surf(az, el, off=0.0):
            """Shell point at azimuth az from straight ahead and elevation el (degrees)."""
            ca, sa = math.cos(math.radians(az)), math.sin(math.radians(az))
            ce, se = math.cos(math.radians(el)), math.sin(math.radians(el))
            rx, ry, rz = 0.128, 0.150, 0.152 if ca < 0 else 0.146
            x, y, z = rx * ce * sa, ry * se, rz * ce * ca
            jaw = math.exp(-((el + 34.0) / 17.0) ** 2) * max(0.0, ca) ** 2.2
            z += 0.050 * jaw + 0.008 * math.exp(-((el - 27.0) / 9.0) ** 2) * max(0.0, ca) ** 2
            x *= 1.0 - 0.10 * jaw
            return np.array([x, y, z]) + unit(np.array([x / rx ** 2, y / ry ** 2, z / rz ** 2])) * off
        V, F = loft([[surf(360.0 * k / nu, e) for k in range(nu)] for e in np.append(np.linspace(-58, 84, 33), 89.0)])
        mats = []
        for j, f in enumerate(F):
            p = np.mean([V[i] for i in f], axis=0)
            az = 360.0 * (j % nu + 0.5) / nu                       # by column and row, so the colours part along clean lines
            az = min(az, 360.0 - az)
            el = math.degrees(math.asin(max(-1, min(1, p[1] / 0.150))))
            if (az < 62 and -16 < el < 20 and p[2] > 0) or (len(f) > 4 and p[1] < 0):
                mats.append("glove_black")
            elif az < 75 and el <= -16:
                mats.append("suit_orange" if az > 24 else "suit_black")
            else:
                mats.append("helmet_white")
        D.add((V, F), mats, M)
        P_ = Part()                                              # stripes over the crown, visor, peak
        for (x0, x1, m) in ((-0.050, -0.022, "suit_orange"), (-0.018, 0.018, "suit_black"), (0.022, 0.050, "suit_orange")):
            rows = []
            for a in np.radians(np.linspace(36, 205, 30)):
                rows.append([])
                for x in np.linspace(x0, x1, 4):
                    k = math.sqrt(1 - (x / 0.128) ** 2)
                    z = k * math.cos(a) * (0.152 if math.cos(a) < 0 else 0.148)
                    q = np.array([x, 0.150 * k * math.sin(a), z])
                    rows[-1].append(q + unit(q / np.array([0.128, 0.150, 0.150]) ** 2) * 0.0022)
            V, F = grid(rows)
            P_.shell(V, F, 0.004, lambda p: p, m, m, 0.0)
        V, F = grid([[surf(a, e, 0.0075) for a in np.linspace(-66, 66, 25)] for e in np.linspace(-15.5, 20.5, 9)])
        P_.shell(V, F, 0.004, (0, 0, 1), "visor_smoke", "visor_smoke", 0.0)
        V, F = grid([[surf(a, e, 0.004) + np.array([0, 0.006 * math.cos(math.radians(a)), ext * math.cos(math.radians(a)) ** 0.5])
                      for a in np.linspace(-52, 52, 13)] for (e, ext) in ((30, 0.0), (28, 0.045), (25, 0.085))])
        P_.shell(V, F, 0.004, (0, 1, 0), "suit_black", "suit_black", 0.0)
        D.merge(P_, M)
        for s in (-1, 1):
            D.add(revolve([(0.020, 0.0), (0.020, 0.008), (0.012, 0.011)], 18), "suit_black",
                  M @ mat(basis_y((s, 0, 0.15)), surf(s * 72, 4, 0.003) - np.array([s * 0.004, 0, 0])))
        for k in range(3):                                                        # chin vents
            D.hard(box((-0.026 + 0.026 * k, -0.092, 0.1615), (0.018, 0.012, 0.012)), "anodised_black", 0.002, M)


# ================================================================ Blender side
def C_MAT():
    from mathutils import Matrix
    return Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))


def to_bl(M_gl):
    from mathutils import Matrix
    C = C_MAT()
    return C.inverted() @ Matrix([list(r) for r in M_gl]) @ C


def from_bl(M_bl):
    C = C_MAT()
    return np.array(C @ M_bl @ C.inverted())


HYGIENE = {}
FACETED = ("body",)


def new_mesh_object(name, part, mats, parent, M_gl):
    import bpy
    import bmesh
    used = sorted(set(part.mats if hasattr(part, "mats") else part.M))
    slot = {m: i for i, m in enumerate(used)}
    V = part.verts()
    me = bpy.data.meshes.new(name)
    me.from_pydata([(x, -z, y) for (x, y, z) in V], [], [tuple(f) for f in part.F])
    me.polygons.foreach_set("material_index", [slot[m] for m in part.M])
    for m in used:
        me.materials.append(mats[m])
    me.validate(verbose=False)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    HYGIENE[name] = dict(nonmanifold=sum(1 for e in bm.edges if not e.is_manifold),
                         boundary=sum(1 for e in bm.edges if e.is_boundary),
                         zero_area=sum(1 for f in bm.faces if f.calc_area() < 1e-9),
                         volume=bm.calc_volume(signed=True))
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    try:
        me.set_sharp_from_angle(angle=math.radians(52.0 if name in FACETED else 38.0))
    except Exception:
        pass
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = parent
    obj.matrix_basis = to_bl(M_gl)
    if name in FACETED:                # flat facets keep their own normal, the bevels carry the turn
        mod = obj.modifiers.new("weighted", "WEIGHTED_NORMAL")
        mod.mode, mod.weight, mod.keep_sharp = "FACE_AREA", 50, True
    return obj


def build_scene(spec):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mats = make_materials()
    b = Builder(spec)
    b.wheels()
    b.coilovers()
    b.links()
    b.front_corner()
    b.rear_corner()
    b.steering_wheel()
    b.body()
    b.driver()
    root = bpy.data.objects.new("utv", None)
    bpy.context.scene.collection.objects.link(root)
    root["spec"] = "utv_spec.json"
    root["frame"] = "+Y up, +Z ahead, +X = the car's left; origin on the ground under mid-wheelbase at static ride"
    tris = {}
    for name, (p, q, s) in b.rest.items():
        Mn = b.node_matrix(name)
        part = b.parts[name]
        local = part.transformed(np.linalg.inv(Mn))
        obj = new_mesh_object(name, local, mats, root, Mn)
        tris[name] = sum(len(pp.vertices) - 2 for pp in obj.data.polygons)
    missing = set(b.parts) - set(b.rest)
    assert not missing, missing
    return b, tris


def export(out_path):
    import bpy
    bpy.ops.export_scene.gltf(filepath=out_path, export_format="GLB", export_yup=True, export_apply=True,
                              export_extras=True, export_cameras=False, export_lights=False, use_selection=False,
                              export_animations=False, export_texcoords=False, export_normals=True)


def reimport_and_check(out_path, spec):
    import bpy
    from utv_kinematics import UtvKinematics, qmat
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=out_path)
    rest = all_nodes(UtvKinematics(spec).static_nodes())
    objs = {}
    for ob in bpy.data.objects:
        objs.setdefault(ob.name, []).append(ob)
    bad = []
    root = objs.get("utv", [None])[0]
    assert root is not None, "no root node utv"
    Mr = from_bl(root.matrix_world)
    if np.abs(Mr - np.eye(4)).max() > 1e-4:
        bad.append(("utv", "root not identity"))
    for name, (p, q, s) in rest.items():
        lst = objs.get(name, [])
        if len(lst) != 1:
            bad.append((name, f"found {len(lst)}"))
            continue
        ob = lst[0]
        if ob.parent is None or ob.parent.name != "utv":
            bad.append((name, "parent is not utv"))
        M = from_bl(ob.matrix_world)
        want = mat(qmat(q), p)
        err = np.abs(M - want).max()
        if err > 1e-4:
            bad.append((name, f"transform off by {err:.2e}"))
    print(f"[utv] re-import: {len(rest)} nodes expected, {len(bad)} problems")
    for b in bad:
        print("   ", b)
    assert not bad, bad
    return objs


# ---------------------------------------------------------------- posing + interference
def set_pose(pose):
    import bpy
    from utv_kinematics import qmat
    for name, (p, q, s) in pose.items():
        ob = bpy.data.objects.get(name)
        M = mat(qmat(q) @ np.diag(s), p)
        ob.matrix_basis = to_bl(M)
    bpy.context.view_layer.update()


def world_bvh(ob):
    from mathutils.bvhtree import BVHTree
    mw = ob.matrix_world
    me = ob.data
    verts = [mw @ v.co for v in me.vertices]
    polys = [tuple(p.vertices) for p in me.polygons]
    return BVHTree.FromPolygons(verts, polys, all_triangles=False)


def interference(spec):
    from utv_kinematics import UtvKinematics
    k = UtvKinematics(spec)
    pairs_f = [("wheel", "body"), ("wheel", "arm_upper"), ("wheel", "arm_lower"), ("wheel", "tie_rod"),
               ("wheel", "spring"), ("wheel", "shock_body"), ("wheel", "knuckle"),
               ("spring", "arm_upper"), ("shock_body", "arm_upper"), ("spring", "body"), ("shock_body", "body"),
               ("spring", "axle"), ("shock_shaft", "axle"), ("axle", "arm_lower"), ("axle", "arm_upper"),
               ("tie_rod", "arm_lower"), ("tie_rod", "arm_upper"), ("arm_upper", "body"), ("arm_lower", "body")]
    pairs_r = [("wheel", "body"), ("wheel", "trailing_arm"), ("wheel", "rod_upper"), ("wheel", "rod_lower"),
               ("wheel", "spring"), ("wheel", "carrier"), ("spring", "trailing_arm"), ("spring", "body"),
               ("shock_body", "body"), ("axle", "trailing_arm"), ("axle", "rod_upper"), ("axle", "rod_lower"),
               ("spring", "axle"), ("trailing_arm", "body"), ("rod_upper", "body"), ("rod_lower", "body")]
    rows = []
    import bpy
    for dy in (-0.16, 0.0, 0.15, 0.24, 0.30):
        for st in (-0.62, 0.0, 0.62):
            pose = k.pose([dy] * 4, [st, st, 0.0, 0.0], [0.0] * 4)
            set_pose(pose)
            bv = {}

            def B(n):
                if n not in bv:
                    bv[n] = world_bvh(bpy.data.objects[n])
                return bv[n]
            hits = []
            for c in ("FL", "FR", "RL", "RR"):
                if c[0] == "R" and st != 0.0:
                    continue
                for (a, b_) in (pairs_f if c[0] == "F" else pairs_r):
                    na = f"{a}_{c}"
                    nb = "body" if b_ == "body" else f"{b_}_{c}"
                    ov = B(na).overlap(B(nb))
                    if ov:
                        oba = bpy.data.objects[na]
                        pg = oba.data.polygons[ov[0][0]]
                        wc = from_bl(oba.matrix_world) @ np.array([*(np.array(bl_to_gl(pg.center))), 1.0])
                        hits.append(f"{na}x{nb}:{len(ov)}@({wc[0]:.2f},{wc[1]:.2f},{wc[2]:.2f})")
            rows.append((dy, st, hits))
            print(f"[utv] travel dy={dy:+.2f} steer={st:+.2f}  " + ("clear" if not hits else "  ".join(hits)))
    set_pose(k.static_nodes())
    return rows


def steer_sweep(spec):
    """Tyre/rim vs A-arm overlaps over steer: (a) pose() as the rig does it (vertical axis through the
    hub), (b) the same wheel and knuckle turned about the kingpin through the posed ball joints."""
    import bpy
    from utv_kinematics import UtvKinematics, qmat, qaxis
    k = UtvKinematics(spec)
    d = k.corner["FL"]
    print("[utv] steer sweep FL (overlapping triangle pairs, wheel vs arm_upper+arm_lower+body):")
    for dy in (0.0, 0.15):
        row_a, row_b = [], []
        for st in (0.2, 0.3, 0.4, 0.5, 0.62):
            pose = k.pose([dy] * 4, [st, st, 0, 0], [0.0] * 4)
            set_pose(pose)
            wa = world_bvh(bpy.data.objects["wheel_FL"])
            n_a = sum(len(wa.overlap(world_bvh(bpy.data.objects[n]))) for n in ("arm_upper_FL", "arm_lower_FL", "body"))
            base = k.pose([dy] * 4, [0.0] * 4, [0.0] * 4)
            hub0 = base["knuckle_FL"][0]
            delta = hub0 - d["hub"]
            l1, u1 = d["lower_bj"] + delta, d["upper_bj"] + delta
            R = mat(qmat(qaxis(u1 - l1, st)))
            Mk = tr(*l1) @ R @ tr(*(-l1))
            for nm in ("knuckle_FL", "wheel_FL"):
                p, q, sc = base[nm]
                M = Mk @ mat(qmat(q), p)
                bpy.data.objects[nm].matrix_basis = to_bl(M)
            bpy.context.view_layer.update()
            wb = world_bvh(bpy.data.objects["wheel_FL"])
            n_b = sum(len(wb.overlap(world_bvh(bpy.data.objects[n]))) for n in ("arm_upper_FL", "arm_lower_FL", "body"))
            row_a.append(f"{math.degrees(st):4.1f}deg:{n_a}")
            row_b.append(f"{math.degrees(st):4.1f}deg:{n_b}")
        print(f"   dy={dy:+.2f} hub axis (pose()):   " + "  ".join(row_a))
        print(f"   dy={dy:+.2f} kingpin through BJs: " + "  ".join(row_b))
    set_pose(k.static_nodes())


# ---------------------------------------------------------------- stills
def bl_to_gl(v):
    return (v[0], v[2], -v[1])


def bl_vec(p):
    return (p[0], -p[2], p[1])


STILL_PAINT = (0.42, 0.045, 0.006)      # the game's signal orange (linear): the stills show it, the .glb stays graphite


def setup_studio():
    import bpy
    from mathutils import Vector
    sc = bpy.context.scene
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            sc.render.engine = eng
            break
        except Exception:
            continue
    for k, v in (("taa_render_samples", 48), ("use_raytracing", True)):
        try:
            setattr(sc.eevee, k, v)
        except Exception:
            pass
    sc.render.resolution_x, sc.render.resolution_y = 1280, 900
    sc.render.film_transparent = False
    for m in bpy.data.materials:
        if "paint" in m.name:
            b = m.node_tree.nodes.get("Principled BSDF")
            b.inputs["Base Color"].default_value = (*STILL_PAINT, 1.0)
            b.inputs["Roughness"].default_value = 0.28
    # sky: bright at the horizon, blue above, so the bevels have something to catch
    world = bpy.data.worlds.new("studio")
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    tc, sep, ramp = (nt.nodes.new(t) for t in ("ShaderNodeTexCoord", "ShaderNodeSeparateXYZ", "ShaderNodeValToRGB"))
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], bg.inputs["Color"])
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = 0.0, (0.62, 0.68, 0.74, 1)
    e[1].position, e[1].color = 0.75, (0.16, 0.26, 0.45, 1)
    bg.inputs["Strength"].default_value = 0.75
    sc.world = world
    try:
        sc.view_settings.view_transform = "AgX"
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    me = bpy.data.meshes.new("ground")
    me.from_pydata([(-60, -60, 0), (60, -60, 0), (60, 60, 0), (-60, 60, 0)], [], [(0, 1, 2, 3)])
    g = bpy.data.objects.new("ground", me)
    m = bpy.data.materials.new("ground_mat")
    m.use_nodes = True
    bs = m.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (0.20, 0.19, 0.175, 1.0)
    bs.inputs["Roughness"].default_value = 0.9
    me.materials.append(m)
    sc.collection.objects.link(g)
    ld = bpy.data.lights.new("sun", "SUN")
    ld.energy, ld.angle, ld.color = 3.2, math.radians(1.5), (1.0, 0.95, 0.88)
    lo = bpy.data.objects.new("sun", ld)
    lo.rotation_euler = Vector(bl_vec((0.75, -1.0, 0.35))).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(lo)
    cd = bpy.data.cameras.new("cam")
    cam = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


def shoot(cam, pos, target, lens, path, ortho=None):
    import bpy
    from mathutils import Vector
    cam.location = bl_vec(pos)
    d = Vector(bl_vec(target)) - cam.location
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    if ortho:
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = ortho
    else:
        cam.data.type = "PERSP"
        cam.data.lens = lens
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print(f"[utv] still {path}")


def cockpit_still(cam, spec, path):
    """The rig's cockpit camera: spec body.driver_eye, straight ahead, 6 deg down, 62 deg vertical FOV."""
    import bpy
    from mathutils import Vector
    sc = bpy.context.scene
    rx, ry = sc.render.resolution_x, sc.render.resolution_y
    sc.render.resolution_x, sc.render.resolution_y = 1280, 720
    eye = np.array(spec["body"]["driver_eye"], float)
    tgt = eye + np.array([0.0, -math.tan(math.radians(6.0)), 1.0])
    cam.data.type = "PERSP"
    cam.data.sensor_fit = "VERTICAL"
    cam.data.lens_unit = "FOV"
    cam.data.angle = math.radians(62.0)
    cam.data.clip_start = 0.02
    cam.location = bl_vec(eye)
    d = Vector(bl_vec(tgt)) - cam.location
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print(f"[utv] still {path}")
    sc.render.resolution_x, sc.render.resolution_y = rx, ry
    cam.data.sensor_fit = "AUTO"
    cam.data.lens_unit = "MILLIMETERS"


VIEWS = {  # name: camera, target, lens (mm), orthographic scale
    "chase": ((0.0, 1.75, -4.70), (0.0, 0.85, 0.6), 34, None),
    "rear34": ((3.3, 1.65, -4.1), (0.0, 0.85, -0.25), 44, None),
    "front34": ((-3.35, 0.95, 3.65), (-0.05, 0.85, 0.10), 40, None),
    "front34_high": ((3.1, 2.1, 3.9), (0.0, 0.85, 0.15), 44, None),
    "side": ((8.0, 0.95, 0.0), (0.0, 0.95, 0.0), 0, 3.9),
    "front": ((0.0, 1.0, 6.0), (0.0, 0.95, 0.0), 55, None),
    "rear_close": ((0.9, 1.35, -3.1), (0.0, 0.92, -1.2), 42, None),
    "rear_low": ((-1.5, 0.35, -3.2), (0.0, 0.75, -0.9), 38, None),
    "below": ((-1.9, 0.06, 2.3), (0.0, 0.60, 0.3), 30, None),
    "cab": ((2.1, 1.75, 1.2), (0.2, 1.05, -0.10), 38, None),
    "top": ((1.2, 4.4, -2.6), (0.0, 0.9, 0.0), 45, None),
    "door": ((3.0, 1.1, -0.2), (0.7, 0.85, -0.05), 48, None),
    "driver_l": ((1.75, 1.45, 0.75), (0.34, 1.12, 0.0), 60, None),
    "driver_r": ((-0.75, 1.60, 1.25), (0.34, 1.08, 0.0), 50, None),
    "bed": ((-0.9, 2.1, -2.6), (0.0, 1.2, -0.95), 50, None),
    "nose": ((-1.2, 1.15, 3.2), (-0.1, 0.80, 1.35), 48, None),
}


def stills(out_dir, spec, views=""):
    import bpy
    from utv_kinematics import UtvKinematics
    os.makedirs(out_dir, exist_ok=True)
    cam = setup_studio()
    want = [v for v in views.split(",") if v]
    for name, (pos, tgt, lens, ortho) in VIEWS.items():
        if not want or name in want:
            shoot(cam, pos, tgt, lens, os.path.join(out_dir, name + ".png"), ortho=ortho)
    if not want or "cockpit" in want:
        bpy.data.objects["driver"].hide_render = True
        cockpit_still(cam, spec, os.path.join(out_dir, "cockpit.png"))
        bpy.data.objects["driver"].hide_render = False
    if not want or "posed" in want:
        k = UtvKinematics(spec)
        set_pose(k.pose([0.24, -0.16, -0.16, 0.24], [0.52, 0.52, 0.0, 0.0], [0.0] * 4))
        for name, pos in (("posed_front", (-3.2, 1.0, 3.3)), ("posed_rear", (-3.0, 1.2, -3.6))):
            shoot(cam, pos, (0.0, 0.80, 0.0), 42, os.path.join(out_dir, name + ".png"))
        set_pose(k.static_nodes())


def make_sheet(out_dir):
    from PIL import Image
    ref = Image.open(os.path.join(os.environ.get("UTV_REF", ""), "reference_utv.webp")) if os.environ.get("UTV_REF") \
        else None
    a = Image.open(os.path.join(out_dir, "front34.png")).convert("RGB")
    if ref is None:
        raise SystemExit("set UTV_REF to the folder holding reference_utv.webp")
    ref = ref.convert("RGB")
    w, h = ref.size
    ref = ref.crop((0, int(0.12 * h), w, int(0.88 * h)))
    ref = ref.resize((int(ref.size[0] * a.size[1] / ref.size[1]), a.size[1]))
    sheet = Image.new("RGB", (a.size[0] + ref.size[0] + 10, a.size[1]), (255, 255, 255))
    sheet.paste(a, (0, 0))
    sheet.paste(ref, (a.size[0] + 10, 0))
    p = os.path.join(out_dir, "sheet_front34_vs_reference.png")
    sheet.save(p)
    print("[utv] sheet", p)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="utv_spec.json")
    ap.add_argument("--out", default="utv.glb")
    ap.add_argument("--check", action="store_true", help="BVH interference table at the travel extremes")
    ap.add_argument("--stills", default="", help="render stills of the re-imported .glb into this folder")
    ap.add_argument("--views", default="", help="--stills: only these, comma separated")
    ap.add_argument("--sheet", default="", help="(plain Python) front-3/4 still beside the reference")
    a = ap.parse_args(argv)
    if a.sheet:
        make_sheet(a.sheet if os.path.isabs(a.sheet) else os.path.join(HERE, a.sheet))
        return
    spec_path = a.spec if os.path.isabs(a.spec) else os.path.join(HERE, a.spec)
    out_path = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
    with open(spec_path, "r", encoding="utf-8") as fh:
        spec = json.load(fh)
    b, tris = build_scene(spec)
    groups = {}
    for n, t in tris.items():
        g = n.rsplit("_", 1)[0] if n[-2:] in ("FL", "FR", "RL", "RR") else n
        groups[g] = groups.get(g, 0) + t
    print("[utv] triangles per node group:", ", ".join(f"{g} {t}" for g, t in sorted(groups.items(), key=lambda x: -x[1])))
    print(f"[utv] triangles total {sum(tris.values())}")
    bad = {n: h for n, h in HYGIENE.items() if h["nonmanifold"] or h["boundary"] or h["zero_area"] or h["volume"] <= 0}
    print(f"[utv] mesh hygiene: {len(HYGIENE)} meshes, non-manifold edges {sum(h['nonmanifold'] for h in HYGIENE.values())}, "
          f"open (boundary) edges {sum(h['boundary'] for h in HYGIENE.values())}, zero-area faces "
          f"{sum(h['zero_area'] for h in HYGIENE.values())}, meshes with signed volume <= 0: "
          f"{sum(1 for h in HYGIENE.values() if h['volume'] <= 0)}")
    for n, h in sorted(bad.items()):
        print(f"      {n}: {h}")
    export(out_path)
    print(f"[utv] wrote {out_path}")
    reimport_and_check(out_path, spec)
    if a.check:
        interference(spec)
        steer_sweep(spec)
    if a.stills:
        stills(a.stills if os.path.isabs(a.stills) else os.path.join(HERE, a.stills), spec, a.views)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    main(argv)
