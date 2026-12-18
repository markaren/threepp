"""Ground cover by distance: grass, heath and other small plants, drawn in detail only near a viewpoint.

A population is one mesh stamped at many places and drawn between two distances from the nearest viewpoint,
cross-faded over a band at each end. Levels of detail are populations whose bands match::

    from threepp.ground_cover import GroundCover, blade_patch, placements

    cover = GroundCover()
    cover.add(tuft, mat, near_m, near_c, fade_out=(12, 19))
    cover.add(blade_patch(mean_colour), blade_mat, far_m, far_c, fade_in=(12, 19), fade_out=(70, 95),
              shadows=False)
    cover.build(scene)
    while running:
        cover.update(camera)                    # every frame

Only the plants within a population's reach of a viewpoint hold a row in the renderer, so the planted area
can be far larger than what is drawn. Several viewpoints (a main camera, a drone camera, a lidar) share the
one set when ``GroundCover(viewpoints=n)`` says how many to make room for: ``cover.update(camera, lidar)``
gives each plant the detail the nearest of them needs. Distance is three-dimensional, so a camera high above
gets the far levels.

Wind: give a population ``sway=tp.InstanceSway(...)`` and set ``scene.wind`` each frame. The sway belongs to
the plant's place, so the levels move together and a reused row takes its new plant's motion.

The cross-fade is the renderer's LOD dither: blended over frames on Vulkan, a fixed screen-door on GL. Exactly one
of the two levels in a band casts a shadow (and, on Vulkan, is seen by rays).
"""
from __future__ import annotations

import math

import numpy as np

import threepp as tp

__all__ = ["GroundCover", "blade_patch", "placements"]

_STEPS = 32                     # fades in 32nds: a still viewpoint uploads nothing
_MARGIN = 6.0                   # metres a viewpoint goes before a row's distance is worked out again, at the latest
_PARTS = 12                     # the rows are gone through in so many parts, each in its turn
_BINS = 24                      # colours a pooled population's rows carry
_SPECK = 1e-4                   # the size of a row that holds no plant


def placements(x, y, z, yaw, scale, height=None) -> np.ndarray:
    """(n, 4, 4) instance matrices: at (x, y, z), turned ``yaw`` about +Y, scaled ``scale`` (``height``, if
    given, is the scale along Y)."""
    x = np.asarray(x, np.float64)
    n = len(x)
    s = np.broadcast_to(np.asarray(scale, np.float64), (n,))
    c, sn = np.cos(yaw), np.sin(yaw)
    M = np.zeros((n, 4, 4), np.float32)
    M[:, 0, 0], M[:, 0, 2] = c * s, sn * s
    M[:, 1, 1] = s if height is None else height
    M[:, 2, 0], M[:, 2, 2] = -sn * s, c * s
    M[:, 0, 3], M[:, 1, 3], M[:, 2, 3] = x, y, z
    M[:, 3, 3] = 1.0
    return M


def blade_patch(colour, *, size=1.0, tufts=7, blades=5, height=(0.07, 0.135), width=(0.032, 0.056),
                lean=(0.3, 1.0), spread=0.07, seed=0) -> tp.BufferGeometry:
    """A far level of grass: ``size`` x ``size`` metres of wide plain blades in ``tufts``, dark at the foot.

    colour: the grass's mean, linear (r, g, b). Draw it with a material that has ``vertex_colors`` set. The
    blades are opaque geometry: they need no texture, keep their cover at any distance and look alike from any
    side, so one set serves every viewpoint. Both faces carry an up normal, so a far blade takes the light the
    ground takes whichever side is seen.
    """
    rng = np.random.default_rng(seed)
    colour = np.asarray(colour, np.float64)
    pos, col, idx = [], [], []
    for _ in range(tufts):
        centre = rng.uniform(-0.5, 0.5, 2) * size
        shade = rng.uniform(0.78, 1.22)
        for _ in range(blades):
            x, z = centre + rng.normal(0.0, spread, 2)
            foot = np.array([x, -0.006, z])
            a = rng.uniform(0.0, 2.0 * math.pi)
            out = np.array([math.cos(a), 0.0, math.sin(a)])
            side = np.array([-math.sin(a), 0.0, math.cos(a)])
            h, t = rng.uniform(*height), rng.uniform(*lean)
            top = foot + (out * math.sin(t) + [0.0, math.cos(t), 0.0]) * h
            half = 0.5 * rng.uniform(*width)
            dry = np.array([1.35, 1.1, 0.8]) if rng.random() < 0.2 else 1.0
            low, high = colour * 0.55 * shade, colour * 1.35 * shade * dry
            quad = [foot - side * half, foot + side * half, top + side * 0.15 * half, top - side * 0.15 * half]
            for order in ((0, 1, 2, 0, 2, 3), (0, 2, 1, 0, 3, 2)):
                base = len(pos)
                pos += quad
                col += [low, low, high, high]
                idx += [base + i for i in order]
    g = tp.BufferGeometry()
    g.set_attribute("position", np.array(pos, np.float32))
    g.set_attribute("normal", np.tile(np.array([0.0, 1.0, 0.0], np.float32), (len(pos), 1)))
    g.set_attribute("color", np.array(col, np.float32))
    g.set_index(np.array(idx, np.uint32))
    return g


def _point(viewpoint) -> np.ndarray:
    get = getattr(viewpoint, "get_world_position", None)
    if get is None:
        return np.asarray(viewpoint, np.float64)[:3]
    p = get()
    return np.array([p.x, p.y, p.z], np.float64)


def _colour_bins(colours: np.ndarray, k: int):
    """k colours and each item's: the items ranked along their colours' main axis and cut into equal runs."""
    centred = colours - colours.mean(axis=0)
    axis = np.linalg.svd(centred[:: max(1, len(centred) // 4000)], full_matrices=False)[2][0]
    order = np.argsort(centred @ axis, kind="stable")
    of_item = np.empty(len(colours), np.int64)
    of_item[order] = np.arange(len(colours)) * k // len(colours)
    count = np.bincount(of_item, minlength=k)
    centres = np.stack([np.bincount(of_item, colours[:, j], k) for j in range(3)], 1) / np.maximum(count, 1)[:, None]
    return centres.astype(np.float32), of_item


class _Population:
    def __init__(self, geometry, material, matrices, colours, fade_in, fade_out, shadows, sway, name):
        self.geometry, self.material = geometry, material
        self.M = np.ascontiguousarray(matrices, np.float32)
        if self.M.ndim != 3 or self.M.shape[1:] != (4, 4) or not len(self.M):
            raise ValueError("matrices must be (n, 4, 4) with n > 0, row-major (see placements)")
        self.colours = None if colours is None else np.ascontiguousarray(colours, np.float32)
        if self.colours is not None and self.colours.shape != (len(self.M), 3):
            raise ValueError("colours must be (n, 3), one a plant")
        for band in (fade_in, fade_out):
            if band is not None and not 0.0 <= band[0] < band[1]:
                raise ValueError(f"a fade band is (from, to) with 0 <= from < to, not {band}")
        if fade_in is not None and fade_out is not None and fade_in[1] > fade_out[0]:
            raise ValueError("a population must be fully in before it starts to fade out")
        self.fade_in, self.fade_out = fade_in, fade_out
        self.shadows, self.sway, self.name = shadows, sway, name
        self.reach = math.inf if fade_out is None else float(fade_out[1])
        # A row that holds no plant waits here, faded out: in the middle of the plants, at the lowest of their feet. It
        # must not wait far off, because what is fitted round the scene (the probe grid) and the ray structure's boxes
        # reach to every row, drawn or not.
        feet = self.M[:, :3, 3]
        self.low, self.high = feet.min(axis=0), feet.max(axis=0)
        self.free_row = np.diag(np.array([_SPECK, _SPECK, _SPECK, 1.0], np.float32))
        self.free_row[:3, 3] = 0.5 * (self.low + self.high)
        self.free_row[1, 3] = self.low[1]
        self.dropped = 0

    # ---- building
    def build(self, parent, viewpoints: int, turn: int = 0):
        n = len(self.M)
        xz = self.M[:, [0, 2], 3].astype(np.float64)
        cap = n
        if math.isfinite(self.reach):
            self.cell = float(np.clip(self.reach / 3.0, 2.0, 32.0))
            k = int(math.ceil(self.reach / self.cell)) + 1
            # populations of one reach cut their cells at different places, or a viewpoint would cross into new cells
            # of all of them on one frame
            self.off = np.mod(turn * np.array([0.618034, 0.754878]), 1.0)
            ij = np.floor(xz / self.cell + self.off).astype(np.int64)
            self.origin = ij.min(axis=0)
            self.nx, self.nz = (ij.max(axis=0) - self.origin + 1).tolist()
            key = (ij[:, 1] - self.origin[1]) * self.nx + (ij[:, 0] - self.origin[0])
            self.order = np.argsort(key, kind="stable")
            self.count = np.bincount(key, minlength=self.nx * self.nz)
            self.start = np.cumsum(self.count) - self.count
            d = np.arange(-k, k + 1)
            DX, DZ = np.meshgrid(d, d)
            near = np.hypot(np.maximum(np.abs(DX) - 1, 0), np.maximum(np.abs(DZ) - 1, 0)) * self.cell < self.reach
            self.window = np.stack([DX[near], DZ[near]], 1)
            # the most plants a window ever holds, over every cell a viewpoint can stand in
            grid = np.pad(self.count.reshape(self.nz, self.nx), k)
            held = np.zeros((self.nz, self.nx), np.int64)
            for dx, dz in self.window:
                held += grid[k + dz:k + dz + self.nz, k + dx:k + dx + self.nx]
            cap = min(n, (int(held.max()) + 8) * viewpoints)
        self.pooled = cap < n
        self.capacity = cap
        self.row_item = np.arange(n) if not self.pooled else np.full(cap, -1, np.int64)
        self.shown = np.full(cap, 255, np.uint8)            # each row's fade as last given
        self.cells = None
        self.rows_to_send = None
        mesh = self.mesh = tp.InstancedMesh(self.geometry, self.material, cap)
        mesh.name = self.name
        if not self.pooled:
            mesh.set_matrices(self.M)
            if self.colours is not None:
                mesh.set_colors(self.colours)
            self.row_pos = self.M[:, :3, 3].copy()
        else:
            self.item_row = np.full(n, -1, np.int64)
            mesh.set_matrices(np.repeat(self.free_row[None], cap, axis=0))
            mesh.bounding_sphere = self._bounds()
            self.row_pos = np.zeros((cap, 3), np.float32)
            if self.colours is not None:
                # colours are written once: the renderer redoes a whole mesh for any colour edit, so the rows
                # carry a fixed spread of colours and a plant takes a free row of its own
                centres, self.item_bin = _colour_bins(self.colours, min(_BINS, n))
                share = np.bincount(self.item_bin, minlength=len(centres)) / n
                self.row_bin = np.searchsorted(np.cumsum(share), (np.arange(cap) + 0.5) / cap)
                mesh.set_colors(centres[self.row_bin])
        mesh.receive_shadow = True
        mesh.cast_shadow = self.shadows
        if not self.shadows:
            mesh.ray_cast_shadow = False
        if self.sway is not None:
            mesh.sway = self.sway
        mesh.set_fades(np.zeros(cap, np.float32))
        self.shown[:] = 0
        parent.add(mesh)

    def _bounds(self):
        """A sphere round every plant, (centre, radius). GLRenderer culls the mesh by one sphere that it works out once, from
        the rows of that moment; the rows move on with the viewpoint."""
        centre = 0.5 * (self.low + self.high)
        points = np.asarray(self.geometry.get_attribute("position"), np.float32).reshape(-1, 3)
        size = np.linalg.norm(points, axis=1).max() * np.linalg.norm(self.M[:, :3, :3], axis=1).max(axis=1)
        radius = (np.linalg.norm(self.M[:, :3, 3] - centre, axis=1) + size).max()
        return tp.Vector3(*map(float, centre)), float(radius)

    # ---- the rows
    def _items_of(self, bins: np.ndarray) -> np.ndarray:
        count = self.count[bins]
        total = int(count.sum())
        if not total:
            return np.zeros(0, np.int64)
        first = self.start[bins] - np.concatenate([[0], np.cumsum(count)[:-1]])
        return self.order[np.repeat(first, count) + np.arange(total)]

    def stream(self, points: np.ndarray) -> np.ndarray | None:
        """Hand rows to the plants that have come within reach and take them from those that have left. The rows
        that changed hands, or None."""
        at = np.floor(points[:, [0, 2]] / self.cell + self.off).astype(np.int64) - self.origin
        cells = at.tobytes()
        if cells == self.cells:
            return None
        self.cells = cells
        wanted = np.zeros(self.nx * self.nz, bool)
        for i, j in at:
            x, z = self.window[:, 0] + i, self.window[:, 1] + j
            ok = (x >= 0) & (x < self.nx) & (z >= 0) & (z < self.nz)
            wanted[z[ok] * self.nx + x[ok]] = True
        items = self._items_of(np.nonzero(wanted)[0])
        held = self.row_item[self.row_item >= 0]
        keep = np.zeros(len(self.M), bool)
        keep[items] = True
        gone = held[~keep[held]]
        came = items[self.item_row[items] < 0]
        if not len(gone) and not len(came):
            return None
        freed = self.item_row[gone]
        self.item_row[gone] = -1
        self.row_item[freed] = -1
        free = np.nonzero(self.row_item < 0)[0]
        if len(came) > len(free):
            self.dropped += len(came) - len(free)
            came = came[:len(free)]
        taken = self._match(came, free)
        self.row_item[taken] = came
        self.item_row[came] = taken
        self.row_pos[taken] = self.M[came, :3, 3]
        changed = np.union1d(freed, taken)
        if not len(changed):
            return None
        a, b = int(changed[0]), int(changed[-1]) + 1
        item = self.row_item[a:b]
        M = self.M[np.maximum(item, 0)]
        M[item < 0] = self.free_row
        self.rows_to_send = (M, a)
        return changed

    def _match(self, came: np.ndarray, free: np.ndarray) -> np.ndarray:
        """A free row for each arriving plant, of its colour where one is to be had."""
        if self.colours is None:
            return free[:len(came)]
        out = np.full(len(came), -1, np.int64)
        row_bin, item_bin = self.row_bin[free], self.item_bin[came]
        used = np.zeros(len(free), bool)
        for b in np.unique(item_bin):
            want = np.nonzero(item_bin == b)[0]
            have = np.nonzero(row_bin == b)[0][:len(want)]
            out[want[:len(have)]] = free[have]
            used[have] = True
        rest = np.nonzero(out < 0)[0]
        # what is left over goes to the nearest colours that have rows to spare
        spare = np.nonzero(~used)[0]
        spare = spare[np.argsort(row_bin[spare], kind="stable")]
        rest = rest[np.argsort(item_bin[rest], kind="stable")]
        out[rest] = free[spare[:len(rest)]]
        return out


class _Fades:
    """What every row of every population shows, worked out together.

    A row's fade changes only while its plant's distance is inside one of its population's bands. The rows are gone
    through once, and those within ``_MARGIN`` of a band noted: until a viewpoint has moved that far no other row can
    change, so a frame looks at those alone. They are gone through a part at a time, so that no frame has them all."""

    def __init__(self, populations):
        self.populations = populations
        self.first = np.cumsum([0] + [p.capacity for p in populations])
        self.of = np.repeat(np.arange(len(populations)), [p.capacity for p in populations])
        # the populations' own arrays become windows of one
        self.pos = np.concatenate([p.row_pos for p in populations]).astype(np.float32)
        self.item = np.concatenate([p.row_item for p in populations])
        self.shown = np.concatenate([p.shown for p in populations])
        for p, a, b in zip(populations, self.first[:-1], self.first[1:]):
            p.row_pos, p.row_item, p.shown = self.pos[a:b], self.item[a:b], self.shown[a:b]
        # fade_out (c, e): 32 (e - d) / (e - c); fade_in (a, b): 32 less 32 (b - d) / (b - a). Without one the line is
        # held where it changes nothing.
        out = [(1e9, 1.0) if p.fade_out is None else (p.fade_out[1], _STEPS / (p.fade_out[1] - p.fade_out[0])) for p in populations]
        into = [(-1e9, 1.0) if p.fade_in is None else (p.fade_in[1], _STEPS / (p.fade_in[1] - p.fade_in[0])) for p in populations]
        self.e, self.ke = np.array(out, np.float32).T
        self.b, self.kb = np.array(into, np.float32).T
        none = (-1e9, -1e9)
        self.bands = [np.array([getattr(p, k) or none for p in populations], np.float32).T for k in ("fade_in", "fade_out")]
        self.at = None
        self.parts = np.linspace(0, len(self.of), min(_PARTS, max(len(self.of), 1)) + 1).astype(np.int64)
        pooled = [i for i, p in enumerate(populations) if p.pooled]
        self.pooled = np.array(pooled, np.int64)
        self.cell = np.array([populations[i].cell for i in pooled])
        self.off = np.array([populations[i].off for i in pooled]).reshape(-1, 2)
        self.cells = None

    def crossed(self, points: np.ndarray) -> np.ndarray:
        """The pooled populations a viewpoint stands in another cell of than at the last call."""
        if not len(self.pooled):
            return self.pooled
        cells = np.floor(points[:, None, [0, 2]] / self.cell[:, None] + self.off)
        new = np.ones(len(self.pooled), bool) if self.cells is None or self.cells.shape != cells.shape else (cells != self.cells).any(axis=(0, 2))
        self.cells = cells
        return self.pooled[new]

    def _distance(self, points, rows):
        pos = self.pos[rows]
        d = None
        for p in points.astype(np.float32):
            v = pos - p
            e = np.einsum("ij,ij->i", v, v)
            d = e if d is None else np.minimum(d, e)
        return np.sqrt(d)

    def update(self, points: np.ndarray, changed: np.ndarray) -> list:
        """[(population, first row, fades, complements)] for what changed."""
        n = len(self.parts) - 1
        if self.at is None or self.at.shape[1:] != points.shape:
            self.at = np.repeat(points[None], n, axis=0)
            self.near = [None] * n
            self.is_near = np.zeros(len(self.of), bool)
            due = np.ones(n, bool)
        else:
            gone = np.linalg.norm(points - self.at, axis=2).max(axis=1)
            due = gone >= _MARGIN
            if not due.any() and gone.max() >= 0.5 * _MARGIN:
                due[gone.argmax()] = True
        if len(changed):                                     # noted too, until their part is gone through again
            new = changed[~self.is_near[changed]]
            self.is_near[new] = True
            part = np.searchsorted(self.parts, new, side="right") - 1
            for q in np.unique(part):
                if not due[q]:
                    self.near[q] = np.concatenate([self.near[q], new[part == q]])
        whole = [np.arange(self.parts[q], self.parts[q + 1]) for q in np.nonzero(due)[0]]
        rows = np.concatenate(whole + [self.near[q] for q in np.nonzero(~due)[0]])
        of = self.of[rows]
        d = self._distance(points, rows)
        if whole:
            all_, o = sum(map(len, whole)), 0
            close = np.zeros(all_, bool)
            for a, b in self.bands:
                close |= (d[:all_] > (a - _MARGIN)[of[:all_]]) & (d[:all_] < (b + _MARGIN)[of[:all_]])
            self.is_near[rows[:all_]] = close
            for q, r in zip(np.nonzero(due)[0], whole):
                self.near[q] = r[close[o:o + len(r)]]
                self.at[q] = points
                o += len(r)
        steps = np.rint(np.clip((self.e[of] - d) * self.ke[of], 0.0, _STEPS)).astype(np.int16)
        # what the level before still draws here, rounded as it rounds it: the two make one picture
        before = np.rint(np.clip((self.b[of] - d) * self.kb[of], 0.0, _STEPS)).astype(np.int16)
        steps = np.where(before > 0, _STEPS - before, steps)
        complement = (before > 0) & (before < _STEPS)
        held = self.item[rows] >= 0
        code = np.where(held & (steps > 0), steps + np.where(complement, 64, 0), 0).astype(np.uint8)
        k = np.nonzero(code != self.shown[rows])[0]
        if not len(k):
            return []
        new = rows[k]
        self.shown[new] = code[k]
        new = np.sort(new)
        of = self.of[new]
        cut = np.nonzero(np.diff(of))[0] + 1
        out = []
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(new)]):
            i = of[a]
            lo, hi = new[a], new[b - 1] + 1
            c = self.shown[lo:hi]
            out.append((i, int(lo - self.first[i]), (c & 63).astype(np.float32) / _STEPS, c >= 64))
        return out


class GroundCover:
    """Populations of plants drawn by distance from the viewpoints; see the module's notes."""

    def __init__(self, viewpoints: int = 1):
        if viewpoints < 1:
            raise ValueError("viewpoints must be at least 1")
        self.viewpoints = int(viewpoints)
        self.populations: list[_Population] = []
        self._built = False
        self._last = None
        self._ready = None

    def add(self, geometry, material, matrices, colours=None, *, fade_in=None, fade_out=None, shadows=True,
            sway=None, name="ground_cover") -> None:
        """One mesh at many places.

        matrices (n, 4, 4) row-major, the translation the plant's foot (see ``placements``); colours (n, 3) or
        None. fade_in, fade_out: (from, to) in metres from the nearest viewpoint over which the population
        appears and disappears; None: drawn from the viewpoint itself, or for ever. A level takes over from
        another when its fade_in equals the other's fade_out. shadows False: it casts none (it still takes
        them), which is what a far level wants. sway: a tp.InstanceSway, moved by ``scene.wind``.
        """
        if self._built:
            raise RuntimeError("add() before build()")
        self.populations.append(_Population(geometry, material, matrices, colours, fade_in, fade_out, shadows,
                                            sway, name))

    def build(self, parent) -> None:
        """Make the meshes and add them to ``parent`` (the scene). Nothing is drawn until ``update``."""
        if self._built:
            raise RuntimeError("build() is called once")
        for k, p in enumerate(self.populations):
            p.build(parent, self.viewpoints, k)
        self._fades = _Fades(self.populations) if self.populations else None
        self._built = True

    def update(self, *viewpoints) -> None:
        """Set what is drawn for these viewpoints: cameras (or any Object3D) or (x, y, z). Call every frame."""
        self.prepare(*viewpoints)
        self.commit()

    def prepare(self, *viewpoints) -> None:
        """The first half of ``update``: works out what is to be drawn and touches no mesh, so it may run on a thread of
        its own while a frame is rendered (VulkanRenderer.render lets other Python threads run). ``commit`` hands it
        over; the two take turns. A loop that has one or two milliseconds to spare does this::

            worker = concurrent.futures.ThreadPoolExecutor(1)
            while running:
                if job: job.result(); cover.commit()
                job = worker.submit(cover.prepare, (x, y, z))          # for the next frame
                renderer.render(scene, camera)
        """
        if not self._built:
            raise RuntimeError("build() before update()")
        if self._ready is not None:
            raise RuntimeError("prepare() again before commit()")
        if not 1 <= len(viewpoints) <= self.viewpoints:
            raise ValueError(f"built for {self.viewpoints} viewpoint(s), given {len(viewpoints)}")
        points = np.stack([_point(v) for v in viewpoints])
        key = points.tobytes()
        if key == self._last or self._fades is None:
            return
        self._last = key
        streamed = [(i, r) for i in self._fades.crossed(points) if (r := self.populations[i].stream(points)) is not None]
        changed = [self._fades.first[i] + r for i, r in streamed]
        self._ready = [i for i, _ in streamed], self._fades.update(points, np.concatenate(changed) if changed else np.zeros(0, np.int64))

    def commit(self) -> None:
        """The second half of ``update``: gives the meshes what ``prepare`` worked out. Not while a frame is rendered."""
        if self._ready is None:
            return
        (streamed, fades), self._ready = self._ready, None
        for i in streamed:
            # placed: these rows hold other plants now, they did not move
            self.populations[i].mesh.set_matrices(*self.populations[i].rows_to_send, placed=True)
        for i, first, steps, complement in fades:
            self.populations[i].mesh.set_fades(steps, first, complement)

    @property
    def meshes(self) -> list:
        return [p.mesh for p in self.populations]

    @property
    def stats(self) -> dict:
        """plants planted, rows the renderer holds, plants left out for want of a row (should be 0)."""
        return dict(plants=sum(len(p.M) for p in self.populations),
                    rows=sum(getattr(p, "capacity", 0) for p in self.populations),
                    dropped=sum(p.dropped for p in self.populations))
