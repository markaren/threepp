"""One eagle out of two: the perched bird and the flying bird made into a single rig.

The bind pose is the flying bird. Every vertex also has a perched position, paired feather by
feather with the perched model. That is stored as one shape target in bind space, chosen so that
with the bones folded the rig is exactly the perched bird, and it opens out as the wings do.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

import body as B
import eagle
import feathers as F
import flight as FL
import parts as P
import plumes as W
from geo import norm, smoothstep

NJ = FL.NJ
J = {name: i for i, name in enumerate(FL.JOINTS)}


# ------------------------------------------------------------------ pairing
class Card:
    """One grid out of a builder."""

    def __init__(self, b, k):
        self.P, self.N, self.UV, self.C = b.P[k], b.N[k], b.UV[k], b.C[k]
        self.I = b.I[k] - b.I[k].min()
        self.tag = b.tags[k] if hasattr(b, "tags") else None

    @property
    def root(self):
        return self.P[:5].mean(0)  # the quill: the first row of a feather


def cards_of(*builders):
    return [Card(b, k) for b in builders for k in range(len(b.P))]


def regrid(card, rows, nv=5):
    """The card's positions, normals, UVs and colours with `rows` rows along it."""
    have = len(card.P) // nv
    if have == rows:
        return card.P.copy(), card.N.copy(), card.UV.copy(), card.C.copy()
    src, dst = np.linspace(0, 1, have), np.linspace(0, 1, rows)

    def r(a):
        a = a.reshape(have, nv, -1)
        out = np.empty((rows, nv, a.shape[2]))
        for j in range(nv):
            for c in range(a.shape[2]):
                out[:, j, c] = np.interp(dst, src, a[:, j, c])
        return out.reshape(rows * nv, -1)

    return r(card.P), norm(r(card.N)), r(card.UV), r(card.C)


class Pair:
    """A feather (or sheet) in both shapes; topology from the flying bird, paint from the perched."""

    def __init__(self, flying, perched, f_copy=0, p_copy=0):
        self.Pf = flying.P + flying.N * 0.0007 * f_copy
        self.Nf, self.I = flying.N, flying.I
        rows = len(flying.P) // 5 if len(flying.P) != len(perched.P) else None
        if rows is None:
            Pp, Np, UV, C = perched.P, perched.N, perched.UV, perched.C
        else:
            Pp, Np, UV, C = regrid(perched, rows)
        self.Pp = Pp + Np * 0.0007 * p_copy
        self.Np, self.UV, self.C = Np, UV, C


def match(flying, perched):
    """Pair two ordered lists, using every card of both at least once."""
    n = max(len(flying), len(perched))
    used_f, used_p, out = {}, {}, []
    for i in range(n):
        fi, pi = int(i * len(flying) / n), int(i * len(perched) / n)
        used_f[fi] = used_f.get(fi, -1) + 1
        used_p[pi] = used_p.get(pi, -1) + 1
        out.append(Pair(flying[fi], perched[pi], used_f[fi], used_p[pi]))
    return out


# ------------------------------------------------------------------ bones
def kabsch(a, b):
    """Rotation R with b ~ a @ R.T (points about their pivot)."""
    U, _, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag((1.0, 1.0, d)) @ U.T


def rigid(a, b):
    """R, t with b ~ a @ R.T + t."""
    ca, cb = a.mean(0), b.mean(0)
    R = kabsch(a - ca, b - cb)
    return R, cb - R @ ca


def to_local(Rw, Tw):
    R, T = [None] * NJ, np.zeros((NJ, 3))
    for j, p in enumerate(FL.PARENT):
        if p < 0:
            R[j], T[j] = Rw[j], Tw[j] - FL.BIND[j]
        else:
            R[j] = Rw[p].T @ Rw[j]
            T[j] = Rw[p].T @ (Tw[j] - Tw[p]) - (FL.BIND[j] - FL.BIND[p])
    return R, T


def to_world(R, T):
    Rw, Tw = [None] * NJ, np.zeros((NJ, 3))
    for j, p in enumerate(FL.PARENT):
        if p < 0:
            Rw[j], Tw[j] = R[j], FL.BIND[j] + T[j]
        else:
            Rw[j] = Rw[p] @ R[j]
            Tw[j] = Tw[p] + Rw[p] @ (FL.BIND[j] - FL.BIND[p] + T[j])
    return Rw, Tw


def slerp(A, C, w):
    """From rotation A toward C the short way."""
    if w <= 0:
        return A
    if w >= 1:
        return C
    v = Rotation.from_matrix(C @ A.T).as_rotvec()
    return Rotation.from_rotvec(v * w).as_matrix() @ A


# which way the folded humerus, forearm and hand point (left side, perched world axes)
FOLD = ((0.12, -0.55, -0.83), (0.0, 0.42, 0.91), (-0.18, -0.72, -0.67))


def basis(along, normal):
    a = norm(np.asarray(along, float))
    n = np.asarray(normal, float)
    n = norm(n - a * (a @ n))
    return np.stack([a, n, np.cross(a, n)], 1)


def from_trunk(local):
    """Wing joint rotations measured from the trunk instead of from the bone before."""
    out = {}
    for first in (J["l_shoulder"], J["r_shoulder"]):
        for j in range(first, first + 4):
            p = FL.PARENT[j]
            out[j] = local[j] if p == 0 else out[p] @ local[j]
    return out


# ------------------------------------------------------------------ the one bird
class Part:
    """One mesh: a material and a region that changes shape together."""

    def __init__(self, name, material, region):
        self.name, self.material, self.region = name, material, region
        self.rows = []

    def add(self, pair, weights):
        self.rows.append((pair, weights))

    def finish(self, Rf, Tf):
        Pf, Nf, Pp, Np, UV, C, I, Wt = [], [], [], [], [], [], [], []
        n = 0
        for pair, w in self.rows:
            Pf.append(pair.Pf), Nf.append(pair.Nf), Pp.append(pair.Pp), Np.append(pair.Np)
            UV.append(pair.UV), C.append(pair.C), I.append(pair.I + n), Wt.append(w)
            n += len(pair.Pf)
        self.P, self.N, self.UV, self.C, self.I, self.W = map(np.concatenate, (Pf, Nf, UV, C, I, Wt))
        Pp, Np = np.concatenate(Pp), np.concatenate(Np)
        # undo the folded bones: what the perched shape is in bind space
        A = np.zeros((n, 3, 3))
        t = np.zeros((n, 3))
        for j in range(NJ):
            w = self.W[:, j]
            if w.any():
                A += w[:, None, None] * Rf[j]
                t += w[:, None] * (Tf[j] - Rf[j] @ FL.BIND[j])
        inv = np.linalg.inv(A)
        U = np.einsum("nij,nj->ni", inv, Pp - t)
        self.dP = U - self.P
        self.dN = norm(np.einsum("nij,nj->ni", inv, Np)) - self.N
        self.active = [(j, np.nonzero(self.W[:, j] > 1e-5)[0]) for j in range(NJ)]
        self.active = [(j, i) for j, i in self.active if len(i)]

    def posed(self, Rw, Tw, mu):
        P0, N0 = self.P + mu * self.dP, self.N + mu * self.dN
        Pn, Nn = np.zeros_like(P0), np.zeros_like(N0)
        for j, i in self.active:
            w = self.W[i, j][:, None]
            Pn[i] += w * ((P0[i] - FL.BIND[j]) @ Rw[j].T + Tw[j])
            Nn[i] += w * (N0[i] @ Rw[j].T)
        return Pn, norm(Nn)


def hot(n, joint):
    W_ = np.zeros((n, NJ))
    W_[:, joint] = 1
    return W_


def wing_joint(x, side):
    ax = abs(x)
    first = J["l_shoulder"] if side > 0 else J["r_shoulder"]
    return J["root"] if ax < 0.085 else first + (0 if ax < 0.29 else 1 if ax < 0.505 else 2)


PRIMARY_PARTNER = {0: 0, 1: 1, 2: 2, 3: 8, 4: 3, 5: 9, 6: 6, 7: 7, 8: 5, 9: 4}


def build(verbose=True):
    t0 = time.time()
    Lp, Lf = B.Loft(B.PERCH), B.Loft(B.FLIGHT)
    colour = B.Colour(Lp)
    atlas, atlas_normal = F.atlas()
    up_map, up_rough = P.beak_textures(True)
    low_map, low_rough = P.beak_textures(False)
    scales, scales_normal = P.toe_maps()
    mats = eagle.materials(dict(atlas=atlas, atlas_normal=atlas_normal, up=up_map, up_rough=up_rough, low=low_map,
                                low_rough=low_rough, iris=P.iris_texture(), scales=scales,
                                scales_normal=scales_normal))
    parts = {}

    def part(material, region):
        key = f"{material}_{region}"
        if key not in parts:
            parts[key] = Part(key, mats[material], region)
        return parts[key]

    # ---- the head moves as one piece between the two lofts
    H = Lp.R.T @ Lf.R
    head_shift = Lp.O - H @ Lf.O

    def to_flying_head(card):
        c = Card.__new__(Card)
        c.__dict__.update(card.__dict__)
        c.P, c.N = (card.P - head_shift) @ H, card.N @ H
        return c

    # ---- the trunk's fold: stations of the flying spine onto the perched one
    stations = []
    for L in (Lf, Lp):
        s = np.concatenate([np.linspace(L.keys[a], L.keys[a + 1], 6) for a in range(5, 10)])
        c = L.center(s)
        stations.append(np.concatenate([c, c + L.frame(s)[3] * 0.06]))
    R_root, d_root = rigid(*stations)

    Rf = [R_root.copy() for _ in range(NJ)]
    Tf = np.array([R_root @ b + d_root for b in FL.BIND])
    Rf[J["head"]], Tf[J["head"]] = H, H @ FL.BIND[J["head"]] + head_shift

    # ---- trunk skin and contour feathers
    core_p, core_f = B.core(Lp, colour), B.core(Lf, B.Colour(Lf))
    eagle.greyer(core_p, 0.10)
    core = Pair(Card(core_f, 0), Card(core_p, 0))
    part("skin", "body").add(core, FL.head_weights(core.Pf[:, 2])[:, :FL.NJ])
    a = B.layout(Lp)
    sf = np.interp(a["s"], Lp.keys, Lf.keys)
    hidden_p = B.under_folded_wing(Lp, a)
    q = Lf.point(sf, a["th"])
    hidden_f = (np.abs(q[:, 0]) > 0.070) & (q[:, 1] > -0.005) & (q[:, 2] > -0.11) & (q[:, 2] < 0.17)
    keep = ~(hidden_p & hidden_f)
    a = {k: v[keep] for k, v in a.items()}
    contour_p = B.cards(Lp, colour, a, tuck=hidden_p[keep])
    contour_f = B.cards(Lf, colour, dict(a, s=sf[keep]), tuck=hidden_f[keep])
    eagle.greyer(contour_p, 0.12)
    for f, p in zip(cards_of(contour_f), cards_of(contour_p)):
        pair = Pair(f, p)
        part("plumage", "body").add(pair, np.repeat(FL.head_weights(pair.Pf[:4, 2].mean()), len(pair.Pf), 0))

    # ---- bill, eyes, bristles
    up, low = P.beak(Lp)
    for material, builder in (("beak_upper", up), ("beak_lower", low), ("eyes", P.eyes(Lp)), ("lids", P.lids(Lp)),
                              ("plumage", B.bristles(Lp))):
        for p in cards_of(builder):
            pair = Pair(to_flying_head(p), p)
            part(material, "body").add(pair, hot(len(pair.Pf), J["head"]))

    # ---- wings
    shell = W.Shell(Lp)
    wings, only_flying, arms = [], [], []
    for side, seed in ((1, 5), (-1, 6)):
        arm_f, spread, primaries = FL.wing(side, seed)
        eagle.greyer(spread, 0.12)
        folded = W.folded_wing(shell, side, seed)
        eagle.greyer(folded, 0.12)
        have = cards_of(folded)
        flying = cards_of(spread)
        group = lambda cards, name: [c for c in cards if c.tag[0] == name]
        for name in ("sec", "tert", "greater", "median", "lesser", "leading", "scap"):
            # wrist (or front) first on both
            fkey = (lambda c: -c.root[2]) if name == "scap" else (lambda c: -abs(c.root[0]))
            for pair in match(sorted(group(flying, name), key=fkey), sorted(group(have, name), key=lambda c: -c.root[2])):
                wings.append((pair, side, None))
        for i, (one, flex) in enumerate(primaries):
            eagle.greyer(one, 0.12)
            wings.append((Pair(Card(one, 0), group(have, f"prim{PRIMARY_PARTNER[i]}")[0]), side, flex))
        only_flying += [(c, side) for c in flying if c.tag[0] in ("hand", "under")]
        arms.append((Card(arm_f, 0), group(have, "patch")[0], side))
        for c in group(have, "flank"):  # perched breast and flank feathers: inside the body in flight
            only_flying.append((c, 0))

    # the folded skeleton: a Z lying flat against the flank
    for side, first in ((1, J["l_shoulder"]), (-1, J["r_shoulder"])):
        outward = np.array((side, 0.15, 0.0))
        joint = Tf[first].copy()
        for k, way in enumerate(FOLD):
            j = first + k
            bone = FL.BIND[j + 1] - FL.BIND[j]
            Rf[j] = basis(np.array(way) * (side, 1, 1), outward) @ basis(bone, (0.0, 1.0, 0.0)).T
            Tf[j] = joint
            joint = joint + Rf[j] @ bone
        Rf[first + 3], Tf[first + 3] = Rf[first + 2].copy(), joint

    for pair, side, flex in wings:
        j = wing_joint(pair.Pf[:5, 0].mean(), side)
        w = hot(len(pair.Pf), j)
        if flex is not None:  # the outer primaries bend toward the tip
            bend = smoothstep(0.30, 0.85, pair.UV[:, 1]) * flex
            wrist = J["l_wrist"] if side > 0 else J["r_wrist"]
            w[:, wrist + 1] = w[:, wrist] * bend
            w[:, wrist] *= 1 - bend
        part("plumage", "wing" if flex is None else "hand").add(pair, w)

    for card, side in only_flying:
        pair = Pair(card, card)
        if side:  # underwing and hand feathers: tucked inside the body when the wing is shut
            j = wing_joint(card.root[0], side)
            at = (card.P - FL.BIND[j]) @ Rf[j].T + Tf[j]
            mid = at.mean(0) * 0.35 + Tf[0] * 0.65  # well inside the trunk
            pair.Pp, pair.Np = mid + (at - at.mean(0)) * 0.04, card.N @ Rf[j].T
        else:  # `card` is a perched one here: shrink it into the flying body
            v = (card.P - d_root) @ R_root
            v[:, :2] *= 0.55
            pair.Pf, pair.Nf = v, card.N @ R_root
            j = J["root"]
        part("plumage", "wing").add(pair, hot(len(pair.Pf), j))

    # the arm under the feathers, against the dark sheet of the folded wing
    for arm, sheet, side in arms:
        nx, na = 90, 40
        xs = np.linspace(0.025, 0.725, nx)
        al = np.linspace(0, 2 * np.pi, na, endpoint=False)
        grid = sheet.P.reshape(40, 18, 3)
        normals = sheet.N.reshape(40, 18, 3)
        at = np.interp(xs, [0.025, 0.29, 0.505, 0.725], [0.2, 0.6, 0.02, 0.7]) * 39
        across = (1 - np.cos(al)) / 2 * 17
        i0, j0 = np.clip(at.astype(int), 0, 38), np.clip(across.astype(int), 0, 16)
        fi, fj = (at - i0)[:, None, None], (across - j0)[None, :, None]

        def sample(g):
            return ((g[i0][:, j0] * (1 - fi) + g[i0 + 1][:, j0] * fi) * (1 - fj)
                    + (g[i0][:, j0 + 1] * (1 - fi) + g[i0 + 1][:, j0 + 1] * fi) * fj)

        pair = Pair(arm, arm)
        pair.Np = norm(sample(normals)).reshape(-1, 3)
        pair.Pp = sample(grid).reshape(-1, 3) + pair.Np * np.tile(0.001 * np.sin(al), nx)[:, None]
        w = np.zeros((nx * na, NJ))
        w[np.arange(nx * na), [wing_joint(x, side) for x in pair.Pf[:, 0]]] = 1
        part("skin", "wing").add(pair, w)

    # ---- tail
    flat = W.tail()
    fan, cover = FL.tail()
    perched, flying = cards_of(flat), cards_of(cover)
    across = lambda c: c.root[0]
    fan_pairs = [Pair(f, p) for f, p in zip(cards_of(fan), perched[:12])]
    j = J["tail"]
    Tf[j] = R_root @ FL.BIND[j] + d_root
    Rf[j] = kabsch(np.concatenate([p.Pf for p in fan_pairs]) - FL.BIND[j],
                   np.concatenate([p.Pp for p in fan_pairs]) - Tf[j])
    for pair in fan_pairs:
        part("plumage", "tail").add(pair, hot(len(pair.Pf), j))
    for pair in (match(sorted(flying[:46], key=across), sorted(perched[12:42], key=across))
                 + match(sorted(flying[46:], key=across), sorted(perched[42:], key=across))):
        part("plumage", "tail").add(pair, hot(len(pair.Pf), J["root"]))

    # ---- thighs and feet
    shag = W.trousers()
    thighs_f, skin_f, claws_f = FL.legs()
    skin_p, claws_p = P.feet()
    for side, thigh, foot in ((1, J["l_thigh"], J["l_foot"]), (-1, J["r_thigh"], J["r_foot"])):
        mine = lambda cards: [c for c in cards if c.P[:, 0].mean() * side > 0]
        feet = ([Pair(f, p) for f, p in zip(mine(cards_of(skin_f)), mine(cards_of(skin_p)))],
                [Pair(f, p) for f, p in zip(mine(cards_of(claws_f)), mine(cards_of(claws_p)))])
        a_ = np.concatenate([p.Pf for group_ in feet for p in group_])
        b_ = np.concatenate([p.Pp for group_ in feet for p in group_])
        R, d = rigid(a_, b_)
        Rf[foot], Tf[foot] = R, R @ FL.BIND[foot] + d
        trousers = match(mine(cards_of(thighs_f)), mine(cards_of(shag)))
        R, d = rigid(np.concatenate([p.Pf for p in trousers]), np.concatenate([p.Pp for p in trousers]))
        Rf[thigh], Tf[thigh] = R, R @ FL.BIND[thigh] + d
        for pair in trousers:
            part("plumage", "legs").add(pair, hot(len(pair.Pf), thigh))
        for material, group_ in zip(("feet", "talons"), feet):
            for pair in group_:
                part(material, "legs").add(pair, hot(len(pair.Pf), foot))

    out = list(parts.values())
    for p in out:
        p.finish(Rf, Tf)
    if verbose:
        print(f"  one bird: {len(out)} meshes, {sum(len(p.I) for p in out)} triangles, {time.time() - t0:.1f} s")
        tilt = math.degrees(math.acos(np.clip((np.trace(R_root) - 1) / 2, -1, 1)))
        print(f"  folded trunk is tipped {tilt:.0f} deg nose up from level")
    return out, Rf, Tf
