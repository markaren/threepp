"""Look at the shape of a model alone, in clay, from the same places and in the same light every time.

    python -m threepp.clay fox.glb                                       # a window; drag to orbit
    python -m threepp.clay fox.glb --out fox.png                         # a picture, without a window
    python -m threepp.clay fox.glb --out run.png --clip Run --at 0,.2,.4 --views side,head --color stretch
    python -m threepp.clay fox.py:body --out body.png                    # what a script has, or what a function in it returns

Or from a script:

    from threepp import clay

    view = clay.Clay(fox)                                     # an object, geometry, sculpture, file, or (positions, triangles)
    view.save("fox.png", ["side", "head"])
    view = clay.Clay(shape, low=(-8, 0, -20), high=(8, 28, 14), cell=.2)      # a solid for tp.sdf.mesh()
    view = clay.Clay("fox.glb", "Run")                        # in motion, by a clip in the file
    view = clay.Clay(eagle, lambda t: eagle.pose(tp.EagleAct.TakeOff, t))      # or by whatever poses it
    view.save("run.png", ["side"], at=[0, .2, .4], color="stretch")
    print(view.report([0, .2, .4]))                           # where the skin suffers, in words
    view.show()                                               # a window
    newer.save("newer.png", ["side"], like=view)              # another version, from exactly where that one was seen

A view is where one stands: front, quarter, side (its left), right, back_quarter, back, top, under. After a colon comes what
to look at: `side:head`, `quarter:feet`, or the name of a bone or of a part, `side:l_knee`. `head`, `face` and `feet` are short
for `quarter:head`, `front:head` and `quarter:feet`. The model looks along +z with y up; `turn` it first if it doesn't. The
camera goes along with a model that moves off, and turns with it, so it is seen from the same side all the time.

The colours show what grey does not:

    clay      the shape alone
    parts     the named parts of an sdf.Parts
    bones     which bones each bit of skin follows, mixed where it follows several
    stretch   what the pose does to the skin: red where it is drawn out, blue where it is pressed together, and yellow where it
              goes through itself

Hair and what else one sees through is left out, and so are lines and points. Morph targets are not applied.
"""

from __future__ import annotations

import argparse
import colorsys
import importlib.util
import math
import os
import sys
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

import threepp as tp

from .capture import write_png

__all__ = ["Clay", "DIRECTIONS", "VIEWS", "COLORS", "stepping"]

# From where: degrees round it from the front towards its left, and degrees up.
DIRECTIONS = {
    "front": (0, 4), "quarter": (40, 10), "side": (90, 4), "back_quarter": (140, 14), "back": (180, 4), "right": (-90, 4),
    "top": (180, 90), "under": (0, -90),
}
# Short names for a direction and what to look at.
VIEWS = {"head": "quarter:head", "face": "front:head", "feet": "quarter:feet"}
COLORS = ("clay", "parts", "bones", "stretch")

FOV = 20.0  # degrees, up and down: from far off, so that near parts are not swollen
CLAY = np.array([0.42, 0.385, 0.345])
DRAWN, PRESSED, THROUGH = np.array([0.85, 0.06, 0.03]), np.array([0.03, 0.16, 0.85]), np.array([0.95, 0.72, 0.0])
# From where on the skin is coloured, and where the colour is full: so many times its length at rest.
STRETCH, SQUEEZE = (1.2, 2.0), (0.8, 0.45)


# --------------------------------------------------------------------------- #
# What there is to see
# --------------------------------------------------------------------------- #

@dataclass
class _Piece:
    """One mesh of the model."""
    mesh: Any  # None for one that stays where it is
    points: np.ndarray  # as they are in its geometry
    normals: np.ndarray
    index: Optional[np.ndarray] = None  # (N, 4): the bones each vertex follows
    weight: Optional[np.ndarray] = None
    bones: Sequence[Any] = ()
    inverses: Optional[np.ndarray] = None
    bind: Optional[np.ndarray] = None
    attached: bool = True
    among: Optional[np.ndarray] = None  # which its bones are, among all there are

    def posed(self):
        """Its points and normals in the world, as it is now."""
        if self.mesh is None:
            return self.points, self.normals
        here = self.mesh.matrix_world.to_numpy().astype(np.float64)
        if self.index is None:
            return _move(self.points, here), _turn(self.normals, here)
        bones = np.stack([b.matrix_world.to_numpy() for b in self.bones]).astype(np.float64) @ self.inverses
        if not self.attached:
            bones = here @ np.linalg.inv(self.bind) @ bones
        at, up = np.zeros_like(self.points), np.zeros_like(self.points)
        points, normals = _move(self.points, self.bind), _turn(self.normals, self.bind)
        for k in range(4):
            m, w = bones[self.index[:, k]], self.weight[:, k, None]
            at += w * (np.einsum("nij,nj->ni", m[:, :3, :3], points) + m[:, :3, 3])
            up += w * np.einsum("nij,nj->ni", m[:, :3, :3], normals)
        return at, _unit(up)

    def rest(self):
        """Its points before any bone moved them."""
        return self.points if self.index is None else _move(self.points, self.bind)


@dataclass
class _Moment:
    """How it is at a moment, brought back to where it came and turned the way it looked then."""
    points: np.ndarray
    normals: np.ndarray
    floor: float


def _move(points, m):
    return points @ m[:3, :3].T + m[:3, 3]


def _turn(normals, m):
    return _unit(normals @ np.linalg.inv(m[:3, :3]))


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


def _standing(view, turn=0.0):
    """Of a view: (right, up, towards the camera) as rows, and what it looks at."""
    way, _, where = VIEWS.get(view, view).partition(":")
    if way not in DIRECTIONS:
        raise ValueError(f"Clay: there is no view {view!r}; there are {', '.join([*DIRECTIONS, *VIEWS])}, and side:head and the like")
    round_, up = (math.radians(a) for a in DIRECTIONS[way])
    s, c, u, v = math.sin(round_ + turn), math.cos(round_ + turn), math.sin(up), math.cos(up)
    return np.array([[c, 0, -s], [-u * s, v, -u * c], [s * v, u, c * v]]), where


def _about_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _hue(i):
    """The i-th of as many colours as there are, those next to each other far apart."""
    return np.array(colorsys.hsv_to_rgb((i * 0.61803) % 1, (0.78, 0.5, 0.9)[i % 3], (0.75, 0.62, 0.42)[i % 3])) ** 1.6


def _smooth(points, triangles):
    """Normals for a mesh that has none."""
    face = np.cross(points[triangles[:, 1]] - points[triangles[:, 0]], points[triangles[:, 2]] - points[triangles[:, 0]])
    _, same = np.unique(points, axis=0, return_inverse=True)
    corner = same.reshape(-1)[triangles].ravel()
    total = np.stack([np.bincount(corner, np.repeat(face[:, k], 3)) for k in range(3)], 1)
    return _unit(total)[same.reshape(-1)]


def stepping(update: Callable[[float], None], start: Optional[Callable[[], None]] = None, dt: float = 1 / 60):
    """A pose for what can only go on from where it is: it calls update(dt) until it is so many seconds into it, and start()
    to begin again when an earlier moment is asked for.

        view = clay.Clay(deer, clay.stepping(deer.update, start))
    """
    steps = [None]

    def pose(t):
        wanted = max(0, round(t / dt))
        if steps[0] is None or wanted < steps[0]:
            if start is not None:
                start()
            elif steps[0] is not None:
                raise ValueError("stepping: an earlier moment needs a start() to begin again from")
            steps[0] = 0
        while steps[0] < wanted:
            update(dt)
            steps[0] += 1

    return pose


class _Strain:
    """How far a pose draws the skin out and presses it together, against how it was at rest."""

    def __init__(self, rest, came, skinned, mesh, triangles):
        """`came`: where the points were to begin with. `skinned`: which of them follow bones. `mesh`: for each triangle, which it is of."""
        self.triangles = triangles
        # What follows no bones may be measured in something else than the skin.
        where = np.concatenate([np.round(p / (np.ptp(p, axis=0).max() * 1e-6)) for p in (rest[skinned], rest[~skinned]) if len(p)])
        where = np.column_stack([where, np.sort(~skinned)])
        where[np.concatenate([np.flatnonzero(skinned), np.flatnonzero(~skinned)])] = where.copy()
        _, weld = np.unique(where, axis=0, return_inverse=True)
        self.weld = weld.reshape(-1)  # those in one place are one, so that a seam of the texture is no edge
        a, b, c = (rest[triangles[:, k]] for k in range(3))
        along, far = _unit(b - a), np.linalg.norm(b - a, axis=1)
        x = np.einsum("ij,ij->i", c - a, along)
        y = np.linalg.norm(c - a - x[:, None] * along, axis=1)
        self.area = far * y / 2
        good = (far > 0) & (y > 1e-4 * far)
        self.area[~good] = 0
        far, y = np.where(good, far, 1), np.where(good, y, 1)
        self.back = np.stack([1 / far, -x / (far * y), 1 / y], 1)
        self.corner = self.weld[triangles]
        self.round_each = np.maximum(np.bincount(self.corner.ravel(), np.repeat(self.area, 3)), 1e-30)
        self.already = np.zeros(len(triangles), bool)
        # Where it went through itself from the start, as an antler goes into its skull, and the triangles next to that.
        some = self._crossing(rest if skinned.all() else came)
        for _ in range(2):
            near = np.zeros(self.weld.max() + 1, bool)
            near[self.corner[some]] = True
            some = near[self.corner].any(1)
        self.already = some
        # It may stand there in another scale than its skin was made in, which draws nothing out.
        self.usual = np.zeros(len(triangles))
        ratio = np.add(*self._drawn(came)) / 2
        for i in np.unique(mesh):
            some = np.flatnonzero((mesh == i) & good)
            if len(some):
                order = some[np.argsort(ratio[some])]
                reached = np.cumsum(self.area[order])
                self.usual[mesh == i] = ratio[order[np.searchsorted(reached, reached[-1] / 2)]]

    def _drawn(self, points):
        """Of each triangle: the logarithms of the most and the least it is drawn out."""
        a, b, c = (points[self.triangles[:, k]] for k in range(3))
        f = (b - a) * self.back[:, :1]
        g = (b - a) * self.back[:, 1:2] + (c - a) * self.back[:, 2:]
        ff, fg, gg = (np.einsum("ij,ij->i", p, q) for p, q in ((f, f), (f, g), (g, g)))
        half, spread = (ff + gg) / 2, np.sqrt(((ff - gg) / 2) ** 2 + fg ** 2)
        return np.log(np.maximum(half + spread, 1e-12)) / 2, np.log(np.maximum(half - spread, 1e-12)) / 2

    def __call__(self, points, crossing=True):
        """For each vertex: the most it is drawn out, the most it is pressed together (each so many times its length at rest),
        and whether it goes through other skin."""
        def mean(v):
            return np.exp(np.bincount(self.corner.ravel(), np.repeat(self.area * (v - self.usual), 3)) / self.round_each)[self.weld]

        long, short = self._drawn(points)
        through = np.zeros(self.weld.max() + 1, bool)
        if crossing:
            through[self.corner[self._crossing(points)]] = True
        return mean(long), mean(short), through[self.weld]

    def _crossing(self, points):
        """The triangles that go through others, without those that have a corner in common, or did so at rest."""
        tree = tp.BVH()
        tree.build_arrays(points.astype(np.float32), self.triangles.astype(np.uint32))
        i, j = (k.astype(np.int64) for k in tp.BVH.intersect_pairs(tree, tree)[:2])
        new = (i < j) & ~(self.already[i] & self.already[j])
        i, j = i[new], j[new]
        apart = ~(self.corner[i][:, :, None] == self.corner[j][:, None, :]).any((1, 2))
        return np.unique(np.concatenate([i[apart], j[apart]]))


class Clay:
    """A model in clay. See the module for what it takes and shows.

    `pose` is the name of a clip in the file, or a function that puts the model as it is so many seconds into what it does.
    `parts` is the sdf.Parts that a skin was made from, for the colours of its parts; a solid that is one brings it along.
    `skip` says of a mesh whether to leave it out. `turn` is in degrees about y, for a model that does not look along +z.
    """

    def __init__(self, model: Any, pose: Any = None, parts: Any = None, *, low=None, high=None, cell: Optional[float] = None,
                 skip: Optional[Callable[[Any], bool]] = None, turn: float = 0.0):
        self.clips: dict = {}
        self.parts, self.turn, self.root = parts, math.radians(turn), None
        self._pieces, self._bones, self._triangles = [], [], []
        self._frames: dict = {}  # where the last pictures were taken from
        self._mixer, self.seconds = None, 0.0  # how long the clip is
        self._skip = skip or _seen_through
        self._add(self._open(model, low, high, cell))
        if not self._pieces:
            raise ValueError("Clay: there is no mesh to see")
        self._triangles = np.concatenate(self._triangles)
        self.names = [b.name or f"bone {i}" for i, b in enumerate(self._bones)]
        self.pose = self._clip(pose) if isinstance(pose, str) else pose

        self._refresh()
        self.points, self._normals = self._now()  # as it came
        face = np.cross(*(self.points[self._triangles[:, k]] - self.points[self._triangles[:, 0]] for k in (1, 2)))
        self._area = np.bincount(self._triangles.ravel(), np.repeat(np.linalg.norm(face, axis=1) / 6, 3), len(self.points)) + 1e-30
        self._middle = self._area @ self.points / self._area.sum()
        self.low, self.high = self.points.min(0), self.points.max(0)
        self.size = float(np.linalg.norm(self.high - self.low))
        self._strain, self._regions, self._shares, self._studio = None, {}, None, None

    # ---- what it is given ---------------------------------------------------

    def _open(self, model, low, high, cell):
        if isinstance(model, (str, os.PathLike)):
            path = os.fspath(model)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Clay: there is no file {path}")
            if path.lower().endswith((".glb", ".gltf")):
                model = tp.GLTFLoader().load(path)
            else:
                model = tp.ModelLoader().load(path)
            if model is None:
                raise ValueError(f"Clay: nothing could be read from {path}")
        if isinstance(model, tp.GLTFResult):
            self.clips = {c.name: c for c in model.animations}
            self._file = model  # its clips live as long as it does
            return model.scene
        if low is not None:
            if self.parts is None and isinstance(model, tp.sdf.Parts):
                self.parts = model
            return tp.sdf.mesh(model, low, high, cell or float(np.max(np.subtract(high, low))) / 160)
        if isinstance(model, tp.sdf.Parts) or (callable(model) and not isinstance(model, tp.Object3D)):
            raise ValueError("Clay: a solid needs the box it is in: low=(x, y, z), high=(x, y, z)")
        return model

    def _add(self, model):
        if isinstance(model, tp.sdf.Surface):
            return self._still(model.positions, model.normals, model.index)
        if isinstance(model, tp.BufferGeometry):
            return self._geometry(None, model)
        if isinstance(model, tuple):
            return self._still(np.asarray(model[0], np.float64).reshape(-1, 3), None, model[1])
        if not isinstance(model, tp.Object3D):
            raise TypeError(f"Clay: cannot show a {type(model).__name__}")
        self.root = model
        self._refresh()
        self._walk(model)

    def _walk(self, thing):
        if isinstance(thing, tp.Mesh) and thing.geometry is not None and not self._skip(thing):
            self._geometry(thing, thing.geometry)
        # Of what has several levels, the finest, whether it is the one that was seen last or not.
        for child in thing.children[:1] if isinstance(thing, tp.LOD) else [c for c in thing.children if c.visible]:
            self._walk(child)

    def _still(self, points, normals, triangles, piece=None):
        points = np.asarray(points, np.float64)
        triangles = np.arange(len(points)) if triangles is None else np.asarray(triangles)
        triangles = triangles.astype(np.int64).reshape(-1, 3)
        if not len(triangles):
            return
        normals = _smooth(points, triangles) if normals is None else np.asarray(normals, np.float64)
        self._triangles.append(triangles + sum(len(p.points) for p in self._pieces))
        self._pieces.append(_Piece(piece, points, normals))

    def _geometry(self, mesh, geometry):
        points = geometry.get_attribute("position")
        if points is None:
            return
        normals, triangles = geometry.get_attribute("normal"), geometry.get_index()
        mirrored = mesh is not None and mesh.matrix_world.determinant() < 0
        if isinstance(mesh, tp.InstancedMesh):  # each of them where it stands
            points = np.asarray(points, np.float64)
            triangles = np.asarray(np.arange(len(points)) if triangles is None else triangles).astype(np.int64).reshape(-1, 3)
            normals = _smooth(points, triangles) if normals is None else np.asarray(normals, np.float64)
            stands = [mesh.get_matrix_at(i).to_numpy().astype(np.float64) for i in range(mesh.count)]
            triangles = np.concatenate([(triangles[:, ::-1] if np.linalg.det(s) < 0 else triangles) + i * len(points) for i, s in enumerate(stands)]
                                       or [triangles[:0]])
            points, normals = (np.concatenate([move(v, s) for s in stands] or [v]) for move, v in ((_move, points), (_turn, normals)))
        before = len(self._pieces)
        self._still(points, normals, triangles, mesh)
        if mirrored and len(self._pieces) > before:  # what was its outside is now wound the other way
            self._triangles[-1] = self._triangles[-1][:, ::-1]
        index, weight = geometry.get_attribute("skinIndex"), geometry.get_attribute("skinWeight")
        if len(self._pieces) == before or not isinstance(mesh, tp.SkinnedMesh) or mesh.skeleton is None or index is None or weight is None:
            return
        piece, skeleton = self._pieces[-1], mesh.skeleton
        piece.bones = skeleton.bones
        known = {b.uuid: i for i, b in enumerate(self._bones)}
        self._bones += [b for b in piece.bones if b.uuid not in known]
        known = {b.uuid: i for i, b in enumerate(self._bones)}
        piece.among = np.array([known[b.uuid] for b in piece.bones])
        piece.index = index.astype(np.int64)
        piece.weight = weight.astype(np.float64) / np.maximum(weight.sum(1, keepdims=True), 1e-12)
        piece.inverses = np.stack([m.to_numpy() for m in skeleton.bone_inverses]).astype(np.float64)
        piece.bind = mesh.bind_matrix.to_numpy().astype(np.float64)
        piece.attached = mesh.bind_mode == tp.SkinnedMeshBindMode.ATTACHED

    def _clip(self, name):
        if name not in self.clips:
            raise ValueError(f"Clay: there is no clip {name!r}" + (f"; there are {', '.join(self.clips)}" if self.clips else ""))
        self._mixer = tp.AnimationMixer(self.root)
        action = self._mixer.clip_action(self.clips[name])
        action.play()

        def pose(t):
            action.time = min(t, self.clips[name].duration * (1 - 1e-6))
            self._mixer.update(0)

        self.seconds = self.clips[name].duration
        return pose

    # ---- how it is at a moment ----------------------------------------------

    def _refresh(self):
        if self.root is not None:
            self.root.update_matrix_world(True)

    def _now(self):
        both = [p.posed() for p in self._pieces]
        return np.concatenate([b[0] for b in both]), np.concatenate([b[1] for b in both])

    def moment(self, t: Optional[float] = None) -> _Moment:
        """Its points and normals so many seconds into what it does; None is as it came, or as it is now."""
        if t is not None and self.pose is not None:
            self.pose(t)
        self._refresh()
        points, normals = self._now()
        middle = self._area @ points / self._area.sum()
        a, b, w = self.points - self._middle, points - middle, self._area
        yaw = math.atan2(w @ (b[:, 0] * a[:, 2] - b[:, 2] * a[:, 0]), w @ (b[:, 0] * a[:, 0] + b[:, 2] * a[:, 2]))
        # It bobs in the picture as it goes, and is only followed up or down when it leaves the ground.
        up, free = middle[1] - self._middle[1], 0.15 * (self.high[1] - self.low[1])
        lifted = math.copysign(max(0.0, abs(up) - free), up)
        middle[1] = self._middle[1] + lifted
        back = _about_y(yaw)
        return _Moment((points - middle) @ back + self._middle, normals @ back, float(self.low[1]) - lifted)

    def region(self, name: str) -> np.ndarray:
        """Which vertices belong to `head`, `feet`, a bone or a part."""
        if name in self._regions:
            return self._regions[name]
        found = None
        if self.parts is not None and name in self.parts:
            found = self._part_shares()[:, self.parts.names.index(name)] > 0.5
        elif self._bones:
            exact = [i for i, n in enumerate(self.names) if n == name]
            near = sorted((i for i, n in enumerate(self.names) if name.lower() in n.lower()), key=lambda i: len(self.names[i]))
            if exact or near:
                share = self._bone_weights([(exact or near)[0]])
                if name == "head" or not share.any():  # with its jaw and ears
                    below = set()
                    self._bones[(exact or near)[0]].traverse(lambda o: below.add(o.uuid))
                    share = self._bone_weights([i for i, b in enumerate(self._bones) if b.uuid in below])
                found = share > 0.5 * share.max() if share.any() else None
        if found is None and name in ("head", "feet"):
            size = self.high - self.low
            at = (self.points - self._middle) @ _about_y(self.turn) + self._middle
            if name == "feet":
                found = at[:, 1] < self.low[1] + 0.12 * size[1]
            else:  # the top of what stands up, and the front of the rest
                axis = 1 if size[1] > 1.2 * max(size[0], size[2]) else 2
                found = at[:, axis] > at[:, axis].max() - 0.18 * np.ptp(at[:, axis])
        if found is None or not found.any():
            known = [*(self.parts.names if self.parts is not None else ()), *self.names]
            raise ValueError(f"Clay: there is no {name!r} to look at" + (f"; there are {', '.join(known)}" if known else ""))
        self._regions[name] = found
        return found

    # ---- colours ------------------------------------------------------------

    def _bone_weights(self, some):
        """How much each vertex follows any of these bones."""
        wanted = np.zeros(len(self._bones))
        wanted[some] = 1
        return np.concatenate([np.zeros(len(p.points)) if p.index is None else (p.weight * wanted[p.among][p.index]).sum(1) for p in self._pieces])

    def _part_shares(self):
        if self._shares is None:
            rest = np.concatenate([p.rest() for p in self._pieces]).astype(np.float32)
            self._shares = np.stack([self.parts.share(n, rest) for n in self.parts.names], 1)
        return self._shares

    def strain(self, t: Optional[float] = None):
        """What a pose does to each vertex: how far the skin is drawn out and pressed together there, so many times its length at
        rest, and whether it goes through other skin."""
        return self._against_rest()(self.moment(t).points)

    def _against_rest(self):
        if self._strain is None:
            skinned = np.concatenate([np.full(len(p.points), p.index is not None) for p in self._pieces])
            mesh = np.concatenate([np.full(len(p.points), i) for i, p in enumerate(self._pieces)])[self._triangles[:, 0]]
            rest = np.where(skinned[:, None], np.concatenate([p.rest() for p in self._pieces]), self.points)
            self._strain = _Strain(rest, self.points, skinned, mesh, self._triangles)
        return self._strain

    def _painted(self, color, m, crossing=True):
        """The colour of each vertex, and what the colours are: [(name, colour)]."""
        grey = np.tile(CLAY, (len(self.points), 1))
        if color == "clay":
            return grey, []
        if color == "parts":
            if self.parts is None:
                raise ValueError("Clay: it has no parts; give the sdf.Parts it was made from as `parts`")
            names, shares = self.parts.names, self._part_shares()
        elif color == "bones":
            if not self._bones:
                raise ValueError("Clay: it has no bones")
            names = self.names
            shares = np.zeros((len(self.points), len(names)))
            first = 0
            for p in self._pieces:
                if p.index is not None:
                    rows = np.repeat(np.arange(first, first + len(p.points)), 4)
                    np.add.at(shares, (rows, p.among[p.index].ravel()), p.weight.ravel())
                first += len(p.points)
        elif color == "stretch":
            long, short, through = self._against_rest()(m.points, crossing)
            red = np.clip((long - STRETCH[0]) / (STRETCH[1] - STRETCH[0]), 0, 1)[:, None]
            blue = np.clip((short - SQUEEZE[0]) / (SQUEEZE[1] - SQUEEZE[0]), 0, 1)[:, None]
            skin = grey * (1 - np.maximum(red, blue)) + np.maximum(red, blue) * (red * DRAWN + blue * PRESSED) / np.maximum(red + blue, 1e-9)
            skin[through] = THROUGH
            return skin, [("drawn out", DRAWN), ("pressed together", PRESSED), ("through itself", THROUGH)]
        else:
            raise ValueError(f"Clay: no colours {color!r}; there are {', '.join(COLORS)}")
        hues = np.stack([_hue(i) for i in range(len(names))])
        known = shares.sum(1, keepdims=True)
        seen = self._area @ (shares > 0.5) > 0.0005 * self._area.sum()
        return shares @ hues + (1 - np.minimum(known, 1)) * grey, [(n, h) for n, h, s in zip(names, hues, seen) if s]

    # ---- pictures -----------------------------------------------------------

    def _frame(self, view, moments, aspect, like=None):
        """Where the camera stands so that the model is in the picture at each of these moments: (right, up and towards the
        camera; what it looks at, for a moment; how far off it is)."""
        axes, where = _standing(view, self.turn)
        some = self.region(where) if where else None

        def anchor(m):
            return self._middle if some is None else self._area[some] @ m.points[some] / self._area[some].sum()

        if like is not None and view in like._frames:
            self._frames[view] = like._frames[view]
        elif view not in self._frames:
            seen = np.concatenate([(m.points if some is None else m.points[some]) - anchor(m) for m in moments]) @ axes.T
            tan = math.tan(math.radians(FOV) / 2) * (0.72 if where else 0.9)  # some of what is round a head is seen as well
            middle = (seen.min(0) + seen.max(0)) / 2

            def away():
                return float(np.max(seen[:, 2] + np.maximum(np.abs(seen[:, 0] - middle[0]) / aspect, np.abs(seen[:, 1] - middle[1])) / tan))

            for _ in range(4):  # what is nearer looks larger, so the middle of the model is not the middle of the picture
                deep = away() - seen[:, 2]
                for k in (0, 1):
                    on = (seen[:, k] - middle[k]) / deep
                    middle[k] += (on.min() + on.max()) / 2 * (away() - middle[2])
            self._frames[view] = axes.T @ (middle[0], middle[1], 0), away()
        off, far = self._frames[view]
        return axes, lambda m: anchor(m) + off, far

    def pictures(self, views: Sequence[str] = ("quarter", "side", "front", "back"), at: Sequence[Optional[float]] = (None,), color: str = "clay",
                 size: tuple = (640, 560), like: Optional["Clay"] = None) -> dict:
        """{(view, moment): the picture}, each an (H, W, 3) array of bytes. One view is taken from the same place at each moment.
        `like`: another Clay, to see this one from where its last pictures were taken, so that the two can be compared."""
        views, at = [views] if isinstance(views, str) else list(views), list(at)
        for v in views:
            _standing(v)
        moments = [self.moment(t) for t in at]
        studio = self._open_studio(size)
        if like is not self:
            self._frames = {}
        out, self._legend = {}, []
        for t, m in zip(at, moments):
            paint, self._legend = self._painted(color, m)
            studio.put(m, paint, self._triangles)
            for v in views:
                studio.aim(*self._frame(v, moments, size[0] / size[1], like), m)
                out[v, t] = studio.shot()
        return out

    def _open_studio(self, size, canvas=None):
        if canvas is not None or self._studio is None or self._studio.size != tuple(size):
            self._studio = _Studio(size, 10 / self.size, canvas)
        return self._studio

    def sheet(self, views: Sequence[str] = ("quarter", "side", "front", "back"), at: Sequence[Optional[float]] = (None,), color: str = "clay",
              size: tuple = (640, 560), like: Optional["Clay"] = None) -> np.ndarray:
        """All of them on one sheet, with their names: a row for each moment, or one after the other if there is only one."""
        shots = self.pictures(views, at, color, size, like)
        columns = len(dict.fromkeys(v for v, _ in shots)) if len(at) > 1 else min(4, len(shots)) if len(shots) != 6 else 3
        labels = [v + ("" if t is None else f"   {t:.2f} s") for v, t in shots]
        words = self._studio.words([*labels, *(n for n, _ in self._legend)])
        w, h, gap = *size, 6
        rows = -(-len(shots) // columns)
        wide, high = columns * (w + gap) - gap, rows * (h + gap) - gap
        # What the colours are, in columns to the right.
        line, tall = 24, words[0].shape[0] if words else 0
        fit = max(1, (high - 16) // line)
        blocks = [self._legend[i:i + fit] for i in range(0, len(self._legend), fit)]
        texts = words[len(labels):]
        widths = [44 + max(t.shape[1] for t in texts[i * fit:i * fit + len(b)]) for i, b in enumerate(blocks)]
        page = np.full((high, wide + sum(widths) + (gap if blocks else 0), 3), 34, np.uint8)

        def write(text, x, y, color=(255, 255, 255)):
            spot = page[y:y + tall, x:x + text.shape[1]]
            on = text[:spot.shape[0], :spot.shape[1], None] / 255
            spot[:] = spot * (1 - on) + np.array(color) * on

        for i, (picture, text) in enumerate(zip(shots.values(), words)):
            y, x = (k * (s + gap) for k, s in zip(divmod(i, columns), (h, w)))
            page[y:y + h, x:x + w] = picture
            write(text, x + 11, y + 9, (0, 0, 0))
            write(text, x + 10, y + 8)
        x = wide + gap
        for i, (block, width) in enumerate(zip(blocks, widths)):
            for k, (_, c) in enumerate(block):
                y = 8 + k * line
                page[y + 3:y + 17, x + 10:x + 24] = np.clip(c, 0, 1) ** (1 / 2.2) * 255
                write(texts[i * fit + k], x + 32, y)
            x += width
        return page

    def save(self, path, views: Sequence[str] = ("quarter", "side", "front", "back"), at: Sequence[Optional[float]] = (None,), color: str = "clay",
             size: tuple = (640, 560), like: Optional["Clay"] = None) -> str:
        """The sheet as a PNG file. Returns the path."""
        path = os.fspath(path)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        write_png(path, self.sheet(views, at, color, size, like))
        return path

    # ---- words --------------------------------------------------------------

    def report(self, at: Sequence[Optional[float]] = (None,)) -> str:
        """Where the skin suffers at each moment, and which bones it follows there."""
        lines = [f"{len(self._triangles):,} triangles, {len(self._bones)} bones"]
        everywhere = self._area.sum()
        weights = np.stack([self._bone_weights([i]) for i in range(len(self._bones))], 1) if self._bones else None

        def worst(v):  # all but a thousandth of the skin stays within it: a sliver of a triangle says nothing
            order = np.argsort(v)
            return v[order[np.searchsorted(np.cumsum(self._area[order]), 0.999 * everywhere)]]

        for t in at:
            long, short, through = self.strain(t)
            said = []
            for bad, how in ((long > 1.5, f"drawn out up to {worst(long):.1f} x, over 1.5 x on"),
                             (short < 0.6, f"pressed down to {-worst(-short):.2f} x, under 0.6 x on"), (through, "through itself on")):
                share = self._area[bad].sum() / everywhere
                if share < 1e-4:
                    continue
                where = ""
                if weights is not None:
                    follows = self._area[bad] @ weights[bad]
                    where = " (" + ", ".join(self.names[i] for i in np.argsort(-follows)[:3] if follows[i] > 0.1 * follows.sum()) + ")"
                said.append(f"{how} {100 * share:.1f} %{where}")
            lines.append(("as it is" if t is None else f"{t:.2f} s") + ": " + ("; ".join(said) or "nothing"))
        return "\n".join(lines)

    # ---- a window -----------------------------------------------------------

    def show(self, color: str = "clay", size: tuple = (1100, 800), frames: Optional[int] = None):
        """A window: drag to orbit, wheel to zoom.

        1 to 4 are the colours, F Q S B T U the views from the front, a quarter, its side, the back, the top and under it, and H
        its head. SPACE stops and starts what it does, and the arrows go on and back by a thirtieth of a second.
        Where the skin goes through itself takes a while to find, and is shown when it stands still.
        `frames`: so many without a window, for a test.
        """
        canvas = tp.Canvas("clay", width=size[0], height=size[1], headless=frames is not None)
        studio = self._open_studio(size, canvas)
        controls = tp.OrbitControls(studio.camera, canvas)
        controls.enable_damping = True
        now = {"t": 0.0, "going": self.pose is not None, "color": color, "due": True}
        hints = "1-4 colours   F Q S B T U H views" + ("   SPACE stop   arrows step" if self.pose else "")
        overlay = tp.TextOverlay(scale=1)
        studio.scene.add(overlay)
        said = overlay.add_text("", size=18)
        overlay.add_text(hints, tp.TextPlace.BottomLeft, size=16, color=0xb8b8b8)
        for name, hue in (("drawn out", DRAWN), ("pressed together", PRESSED), ("through itself", THROUGH)):
            label = overlay.add_text(name, tp.TextPlace.TopRight, size=16, color=tp.Color(*(float(c) for c in hue)))
            now.setdefault("legend", []).append(label)

        def stand(view):
            m = self.moment(now["t"] if self.pose else None)
            self._frames = {}
            studio.aim(*self._frame(view, [m], canvas.aspect()), m)
            controls.target = tp.Vector3(*studio.target)

        def pressed(key, _mods=0):
            views = {"F": "front", "Q": "quarter", "S": "side", "B": "back", "T": "top", "U": "under", "H": "head"}
            if key in views:
                stand(views[key])
            elif key in ("1", "2", "3", "4"):
                wanted = COLORS[int(key) - 1]
                if (wanted == "parts" and self.parts is None) or (wanted == "bones" and not self._bones):
                    said.set_text(f"it has no {wanted}")
                    return
                now["color"] = wanted
            elif key == "SPACE" and self.pose:
                now["going"] = not now["going"]
            elif key in ("LEFT", "RIGHT") and self.pose:
                now["going"], now["t"] = False, max(0.0, now["t"] + (1 / 30 if key == "RIGHT" else -1 / 30))
            now["due"] = True

        canvas.on_key_pressed(pressed)
        canvas.on_window_resize(studio.resize)
        stand("quarter")
        clock = tp.Clock()

        def frame():
            dt = min(clock.get_delta(), 0.1)
            if now["going"]:
                now["t"] += dt
                if self.seconds:
                    now["t"] %= self.seconds
                now["due"] = True
            if now["due"]:
                now["due"] = False
                m = self.moment(now["t"] if self.pose else None)
                studio.put(m, self._painted(now["color"], m, not now["going"])[0], self._triangles)
                said.set_text(now["color"] + (f"   {now['t']:.2f} s" if self.pose else ""))
                for label in now["legend"]:
                    label.visible = now["color"] == "stretch"
            controls.update()
            studio.follow(_xyz(controls.target), _xyz(studio.camera.position))
            studio.render()

        if frames is None:
            canvas.animate(frame)
            return None
        for _ in range(frames):
            canvas.animate_once(frame)
        return studio.read()


def _xyz(v):
    return np.array([v.x, v.y, v.z])


def _seen_through(mesh):
    """Hair, leaves, glass and shadows: what is not a surface of its own."""
    m = mesh.material
    if m is None:
        return False
    return bool(m.transparent or m.alpha_test > 0 or m.opacity < 1 or getattr(m, "hair", 0) > 0 or isinstance(m, tp.ShadowMaterial))


# --------------------------------------------------------------------------- #
# The studio
# --------------------------------------------------------------------------- #

class _Studio:
    """A grey room with lights that go with the camera. Every model is 10 long in it, whatever it is measured in."""

    def __init__(self, size, scale, canvas=None):
        self.size, self.scale = tuple(size), scale
        self.canvas = canvas or tp.Canvas("clay", width=size[0], height=size[1], headless=True)
        self.renderer = r = tp.GLRenderer(self.canvas)
        r.shadow_map_enabled = True
        r.tone_mapping = tp.ToneMapping.ACESFilmic
        self.scene = scene = tp.Scene()
        back = tp.Color(0.115, 0.12, 0.13)
        scene.background = tp.Background(back)
        self.camera = tp.PerspectiveCamera(FOV, size[0] / size[1], 1, 400)
        self.target = np.zeros(3)
        self.material = tp.MeshStandardMaterial(vertex_colors=True, roughness=0.62, side=tp.Side.Double)
        self.mesh = None
        scene.add(tp.HemisphereLight(tp.Color(0.75, 0.85, 1.0), tp.Color(0.38, 0.33, 0.28), 0.85))
        self.key, self.rim = tp.DirectionalLight(tp.Color(1.0, 0.95, 0.88), 2.9), tp.DirectionalLight(tp.Color(0.6, 0.75, 1.0), 1.5)
        self.look = tp.Object3D()
        for light in (self.key, self.rim):
            light.set_target(self.look)
        self.key.cast_shadow = True
        self.key.set_shadow_frustum(-8, 8, 8, -8)
        self.key.shadow.map_size.set(4096, 4096)
        self.key.shadow.bias, self.key.shadow.normal_bias, self.key.shadow.radius = -0.0004, 0.016, 2
        ground = tp.PlaneGeometry(36, 36)
        ground.rotate_x(-math.pi / 2)
        self.floor = tp.Mesh(ground, tp.ShadowMaterial(opacity=0.45))  # from below one looks through it
        self.floor.receive_shadow = True
        scene.add(self.key, self.rim, self.look, self.floor)
        self.composer = tp.EffectComposer(r, samples=4)
        self.composer.add_pass(tp.RenderPass(scene, self.camera))
        hollows = tp.GTAOPass(scene, self.camera, *r.size())
        hollows.update_gtao_material(radius=0.5, thickness=0.2)
        self.composer.add_pass(hollows)

    def put(self, m, paint, triangles):
        """The model as it is at a moment."""
        self.floor.position.y = m.floor * self.scale
        arrays = {"position": m.points * self.scale, "normal": m.normals, "color": paint}
        if self.mesh is not None and len(self.mesh.geometry.get_attribute("position")) == len(m.points):
            for name, a in arrays.items():
                self.mesh.geometry.update_attribute(name, np.ascontiguousarray(a, np.float32))
            return
        if self.mesh is not None:
            self.scene.remove(self.mesh)
        g = tp.BufferGeometry()
        for name, a in arrays.items():
            g.set_attribute(name, np.ascontiguousarray(a, np.float32))
        g.set_index(np.ascontiguousarray(triangles, np.uint32).ravel())
        self.mesh = tp.Mesh(g, self.material)
        self.mesh.cast_shadow = self.mesh.receive_shadow = True
        self.mesh.frustum_culled = False
        self.scene.add(self.mesh)

    def aim(self, axes, target, far, m):
        """`axes`: right, up and towards the camera. `target`: what it looks at, for a moment."""
        self.target, far = target(m) * self.scale, far * self.scale
        eye = self.target + far * axes[2]
        self.camera.up.set(*axes[1])
        self.camera.position.set(*eye)
        self.camera.look_at(*self.target)
        self.follow(self.target, eye)

    def follow(self, target, eye):
        """The lights go with the camera: one from above on the left, and a colder one from behind on the right."""
        far = float(np.linalg.norm(eye - target))
        self.camera.near, self.camera.far = max(far - 30, far * 0.02), far + 400
        self.camera.update_projection_matrix()
        back = _unit(eye - target)
        right = _unit(np.cross(_xyz(self.camera.up), back))
        up = np.cross(back, right)
        self.look.position.set(*target)
        self.key.position.set(*(target + 30 * _unit(0.75 * back - 0.8 * right + 0.95 * up)))
        self.rim.position.set(*(target + 30 * _unit(-0.7 * back + 0.9 * right + 0.6 * up)))

    def resize(self, w, h):
        self.size = (w, h)
        self.camera.aspect = w / max(h, 1)
        self.camera.update_projection_matrix()
        self.renderer.set_size(w, h)
        self.composer.set_size(w, h)

    def render(self):
        self.composer.render()

    def read(self):
        return np.array(self.renderer.read_pixels())[..., :3]

    def shot(self):
        self.render()
        return self.read()

    def words(self, lines, height=20):
        """Each line as an (h, w) picture of how much of it is text."""
        out, fit = [], max(1, self.size[1] // height - 1)
        flat = tp.OrthographicCamera(-1, 1, 1, -1, 0.1, 10)
        for first in range(0, len(lines), fit):
            page = tp.Scene()
            page.background = tp.Background(tp.Color(0, 0, 0))
            text = tp.TextOverlay(scale=1)
            text.margin = 0
            page.add(text)
            some = lines[first:first + fit]
            for line in some:
                text.add_text(line, size=height)
            self.renderer.render(page, flat)
            seen = self.read()[..., 0]
            for i in range(len(some)):
                row = seen[i * height:(i + 1) * height]
                wide = np.flatnonzero(row.max(0) > 8)
                out.append(row[:, :wide[-1] + 2] if len(wide) else row[:, :1])
        return out


# --------------------------------------------------------------------------- #
# From the command line
# --------------------------------------------------------------------------- #

def _from_script(target, box, cell, turn, clip):
    path, _, name = target.rpartition(":")
    spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(module)
    thing = getattr(module, name)
    if box:
        return Clay(thing, low=box[:3], high=box[3:], cell=cell, turn=turn)
    if callable(thing) and not isinstance(thing, (tp.Object3D, tp.sdf.Parts)):
        thing = thing()
    if isinstance(thing, Clay):
        return thing
    return Clay(*thing, turn=turn) if isinstance(thing, tuple) and callable(thing[-1]) else Clay(thing, clip, turn=turn)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m threepp.clay", description="A model in clay, from the same places every time.")
    ap.add_argument("model", help="a .glb, .gltf, .obj, .stl or other model file, or script.py:name: a model, a function that returns one or a "
                                  "Clay, or with --box a solid")
    ap.add_argument("--out", metavar="PNG", help="a picture instead of a window")
    ap.add_argument("--views", default="quarter,side,front,back", help="such as side,head,under,side:l_knee")
    ap.add_argument("--color", default="clay", choices=COLORS)
    ap.add_argument("--clip", help="a clip in the file")
    ap.add_argument("--at", help="moments of it, in seconds: 0,.2,.4")
    ap.add_argument("--box", type=float, nargs=6, metavar=("X", "Y", "Z", "X2", "Y2", "Z2"), help="what a solid is in")
    ap.add_argument("--cell", type=float, help="how fine a solid is meshed")
    ap.add_argument("--turn", type=float, default=0, help="degrees, for a model that does not look along +z")
    ap.add_argument("--size", type=int, nargs=2, default=(640, 560), help="of each picture")
    ap.add_argument("--report", action="store_true", help="say where the skin suffers")
    a = ap.parse_args(argv)
    views = a.views.split(",")
    try:
        for v in views:
            _standing(v)
        if ".py:" in a.model:
            view = _from_script(a.model, a.box, a.cell, a.turn, a.clip)
        else:
            view = Clay(a.model, a.clip, turn=a.turn)
            if a.clip is None and view.clips:
                print("clips: " + ", ".join(f"{n} ({c.duration:.2f} s)" for n, c in view.clips.items()))
        for v in views:
            if ":" in VIEWS.get(v, v):
                view.region(VIEWS.get(v, v).partition(":")[2])
        if (a.color == "parts" and view.parts is None) or (a.color == "bones" and not view.names):
            raise ValueError(f"Clay: it has no {a.color}")
    except (ValueError, FileNotFoundError) as e:
        if ".py:" in a.model and not str(e).startswith("Clay: "):
            raise  # the script's own
        sys.exit(str(e).removeprefix("Clay: "))
    at = [float(t) for t in a.at.split(",")] if a.at else [None if view.pose is None else 0.0]
    if a.report:
        print(view.report(at))
    if a.out:
        print("saved " + view.save(a.out, views, at, a.color, tuple(a.size)))
    elif not a.report:
        view.show(a.color)


if __name__ == "__main__":
    main()
