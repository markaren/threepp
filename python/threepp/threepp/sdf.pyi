"""
Solids as functions: how far each of (N, 3) points is from a shape, below zero inside it. And
the triangles of such a solid.

    def pear(p):
        d = sdf.join(sdf.sphere(p, (0, 0, 0), .5), sdf.sphere(p, (0, .6, 0), .3), .25)
        return d + .01 * sdf.fbm(p * 6)

    surface = sdf.mesh(pear, (-1, -1, -1), (1, 1.5, 1), .02)
    mesh = tp.Mesh(surface.geometry(), material)
"""
from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import typing
from . import BufferGeometry as _BufferGeometry, Quaternion as _Quaternion, Vector3 as _Vector3
__all__: list[str] = ['Part', 'Parts', 'Surface', 'box', 'capsule', 'cells', 'cone', 'convexity', 'cut', 'cylinder', 'ellipsoid', 'fbm', 'halfspace', 'join', 'local', 'meet', 'mesh', 'noise', 'normals', 'occlusion', 'ridged', 'sphere', 'torus', 'tube']
class Part:
    """
    What there is to know of one of the Parts.
    """
    def __init__(self, mirrored: bool = False, bones: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex | str] = [], soft: typing.SupportsFloat | typing.SupportsIndex = 1.0, give: typing.SupportsFloat | typing.SupportsIndex = -1.0, cell: typing.SupportsFloat | typing.SupportsIndex = 0.0, detail: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    @property
    def bones(self) -> tuple:
        """
        The bones that hold its skin, by name or number; of a mirrored part those of both sides, and each holds what is on its own. Without any it goes with what it sits on.
        """
    @bones.setter
    def bones(self, arg1: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex | str]) -> None:
        ...
    @property
    def cell(self) -> float:
        """
        How far apart the nodes of the mesh are in the boxes of its shapes, at most. 0: as everywhere else.
        """
    @cell.setter
    def cell(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def detail(self) -> float:
        """
        How many times finer it is than the rest, in the triangles that thinning leaves and in the texture. 0: as what it sits on, and that is 1 for the first.
        """
    @detail.setter
    def detail(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def give(self) -> float:
        """
        Over how far its skin goes over into that of the parts round it. Below 0: as far as its shapes run into them.
        """
    @give.setter
    def give(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def mirrored(self) -> bool:
        """
        It is there once more on the other side of x = 0. Its shapes are the one where x is above 0, and are only asked about that side.
        """
    @mirrored.setter
    def mirrored(self, arg0: bool) -> None:
        ...
    @property
    def soft(self) -> float:
        """
        How softly those go over into each other, as `soft` of skin_weights().
        """
    @soft.setter
    def soft(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Parts:
    """
    A solid made of parts that have names, so that what comes after the sculpting knows what is what: where the mesh has to be finer, which bones hold which skin, and where triangles and texture are worth more.
    
        hare = sdf.Parts()
        hare["body"].bones = ["hips", "back", "chest"]
        hare["ear"] = sdf.Part(mirrored=True, bones=["left ear", "right ear"], cell=.1, detail=2)
        hare.join("body", body, (-6, 3, -14), (6, 16, 8))
        hare.join("ear", ear, (0, 15, 4), (5, 26, 9), blend=1)      # runs into the body
    
        skin = sdf.mesh(hare, (-8, -1, -16), (8, 28, 14), .4).geometry()
        tp.set_skin_weights(skin, tp.skin_weights(skin, skeleton, parts=hare))
        skin = tp.thin_geometry(skin, .02, detail=hare.detail(skin))   # an ear is within half of that
        skin = tp.unwrap(skin, detail=hare.detail(skin)).geometry      # and has twice the texels to its length
    
    `body` and `ear` are functions as mesh() takes. Each is only asked about what is near its box, which is where the time goes. Several may go by one name: together they are the part. All of it is again such a function.
    """
    def __call__(self, points: typing.Any) -> numpy.typing.NDArray[numpy.float32]:
        """
        How far each of (N, 3) points is from all of it.
        """
    def __contains__(self, name: str) -> bool:
        ...
    def __getitem__(self, name: str) -> Part:
        """
        What is known of a part, to be read and changed. If there is none by that name, there is one from now on.
        """
    def __init__(self) -> None:
        ...
    def __setitem__(self, name: str, part: Part) -> None:
        ...
    def cut(self, part: str, distance: collections.abc.Callable, low: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"] | None = None, high: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"] | None = None, blend: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Takes a shape away from what is there already. The skin that this leaves belongs to the part.
        """
    def detail(self, skin: typing.Any) -> numpy.typing.NDArray[numpy.float32]:
        """
        How many times finer than the rest each vertex of a geometry is to be, or each of (N, 3) points: as the part that there is most of. For thin_geometry() and unwrap().
        """
    def join(self, part: str, distance: collections.abc.Callable, low: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"] | None = None, high: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"] | None = None, blend: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Puts a shape to a part. All of it is in the box from `low` to `high`, and it runs into what is there already where they are less than `blend` apart. Without a box it is asked about everything.
        """
    def mark(self, part: str, distance: collections.abc.Callable, low: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"] | None = None, high: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"] | None = None, blend: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Gives a part the skin that is inside of a shape, whose edge is `blend` wide. The solid stays as it is.
        """
    def share(self, part: str, skin: typing.Any) -> numpy.typing.NDArray[numpy.float32]:
        """
        How much of a part there is at each vertex of a geometry, or at each of (N, 3) points on the skin, 0 to 1. All the parts together are 1.
        """
    @property
    def names(self) -> list[str]:
        """
        In the order they were first named in.
        """
class Surface:
    """
    Triangles that share their vertices, wound to be seen from outside.
    """
    def geometry(self) -> _BufferGeometry:
        """
        A BufferGeometry with position, normal and index.
        """
    @property
    def empty(self) -> bool:
        ...
    @property
    def index(self) -> numpy.typing.NDArray[numpy.uint32]:
        """
        (T, 3) uint32.
        """
    @property
    def normals(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        (V, 3) float32, from the slope of the distances.
        """
    @property
    def positions(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        (V, 3) float32.
        """
def box(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], at: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], half: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], rounded: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> numpy.typing.NDArray[numpy.float32]:
    """
    `half` its size along each axis, its edges and corners rounded.
    """
def capsule(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], a: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], b: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], radius: typing.SupportsFloat | typing.SupportsIndex) -> numpy.typing.NDArray[numpy.float32]:
    ...
def cells(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], seed: typing.SupportsInt | typing.SupportsIndex = 0, jitter: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> tuple[numpy.typing.NDArray[numpy.float32], numpy.typing.NDArray[numpy.float32], numpy.typing.NDArray[numpy.float32]]:
    """
    Space parted into cells round points of which there is one to every unit: how far the nearest of them is, how far the next one, and the cell's own number, 0..1.
    """
def cone(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], a: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], b: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], ra: typing.SupportsFloat | typing.SupportsIndex, rb: typing.SupportsFloat | typing.SupportsIndex) -> numpy.typing.NDArray[numpy.float32]:
    """
    Round at both ends, its radius running from `ra` at `a` to `rb` at `b`.
    """
def convexity(distance: collections.abc.Callable, points: typing.Any, size: typing.SupportsFloat | typing.SupportsIndex, batch: typing.SupportsInt | typing.SupportsIndex = 400000) -> numpy.typing.NDArray[numpy.float32]:
    """
    -1 in a crease, 0 where it is flat and 1 on an edge or a knob, those of about the given size: where dirt gathers and where paint wears off.
    """
def cut(a: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], b: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], blend: typing.Annotated[numpy.typing.ArrayLike, numpy.float32] = 0.0) -> typing.Any:
    """
    The first without the second.
    """
def cylinder(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], at: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], radius: typing.SupportsFloat | typing.SupportsIndex, half_height: typing.SupportsFloat | typing.SupportsIndex, rounded: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> numpy.typing.NDArray[numpy.float32]:
    """
    Standing along y.
    """
def ellipsoid(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], at: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], radii: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"]) -> numpy.typing.NDArray[numpy.float32]:
    """
    Exact on the surface, and near enough away from it.
    """
def fbm(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], octaves: typing.SupportsInt | typing.SupportsIndex = 4, seed: typing.SupportsInt | typing.SupportsIndex = 0) -> numpy.typing.NDArray[numpy.float32]:
    """
    Noise on noise, each octave half as large and half as strong.
    """
def halfspace(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], at: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], normal: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"]) -> numpy.typing.NDArray[numpy.float32]:
    """
    All of space on the side the normal points away from.
    """
def join(a: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], b: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], blend: typing.Annotated[numpy.typing.ArrayLike, numpy.float32] = 0.0) -> typing.Any:
    """
    Both of them, running into each other where they are less than `blend` apart.
    """
def local(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], at: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], turn: _Quaternion) -> numpy.typing.NDArray[numpy.float32]:
    """
    The points as a thing sees them that stands `at` a place and is turned by `turn`: any shape about the origin can be put anywhere with it.
    """
def meet(a: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], b: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], blend: typing.Annotated[numpy.typing.ArrayLike, numpy.float32] = 0.0) -> typing.Any:
    """
    Where both are, the edge between them rounded.
    """
@typing.overload
def mesh(parts: Parts, low: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], high: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], cell: typing.SupportsFloat | typing.SupportsIndex, pulls: typing.SupportsInt | typing.SupportsIndex = 2, crumbs: typing.SupportsFloat | typing.SupportsIndex = 0.0, normals: typing.SupportsFloat | typing.SupportsIndex = 0.5, batch: typing.SupportsInt | typing.SupportsIndex = 400000, finer: collections.abc.Sequence[tuple[_Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], typing.SupportsFloat | typing.SupportsIndex]] = []) -> Surface:
    """
    The surface of a solid of named parts, as below. In the boxes of parts with a cell size of their own the grid is that fine.
    """
@typing.overload
def mesh(distance: collections.abc.Callable, low: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], high: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], cell: typing.SupportsFloat | typing.SupportsIndex, pulls: typing.SupportsInt | typing.SupportsIndex = 2, crumbs: typing.SupportsFloat | typing.SupportsIndex = 0.0, normals: typing.SupportsFloat | typing.SupportsIndex = 0.5, batch: typing.SupportsInt | typing.SupportsIndex = 400000, finer: collections.abc.Sequence[tuple[_Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], typing.SupportsFloat | typing.SupportsIndex]] = []) -> Surface:
    """
    The surface of the solid inside the box from `low` to `high`, from a grid with nodes `cell` apart.
    
    `distance` gets (N, 3) float32 points, up to `batch` of them, and gives N distances as anything numpy, torch or Warp calls an array, on the GPU too.
    
    It is closed, every edge belongs to two triangles, and where the solid runs out of the box it ends on the box. Each vertex is pulled onto the exact surface `pulls` times. Loose pieces with less than `crumbs` of the largest one's vertices are left out. The normals are taken over `normals` cells: more is smoother.
    
    `finer` are boxes in which the grid is finer, each as (low, high, cell). Cells are halved as often as that takes, and it is one closed surface all the same.
    """
def noise(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], seed: typing.SupportsInt | typing.SupportsIndex = 0) -> numpy.typing.NDArray[numpy.float32]:
    """
    Smooth and without order, -1..1, with one bump or hollow to about every unit.
    """
def normals(distance: collections.abc.Callable, points: typing.Any, step: typing.SupportsFloat | typing.SupportsIndex | typing.Annotated[numpy.typing.ArrayLike, numpy.float32], batch: typing.SupportsInt | typing.SupportsIndex = 400000) -> numpy.typing.NDArray[numpy.float32]:
    """
    Which way the surface of a solid faces at each of the points on it or near it: where the distance grows fastest, (N, 3) and of unit length. `step` is how far off it is looked at, one for all or one for each, and what is smaller than that isn't seen.
    
    `distance` is a function as in mesh(), here and in the next two.
    """
def occlusion(distance: collections.abc.Callable, points: typing.Any, normals: typing.Any, reach: typing.SupportsFloat | typing.SupportsIndex, batch: typing.SupportsInt | typing.SupportsIndex = 400000) -> numpy.typing.NDArray[numpy.float32]:
    """
    How open it is at each of the points, seen along the normal: 1 on a plain, 0 deep in a slit. What is farther off than `reach` hides nothing. An ao_map wants just this.
    """
def ridged(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], octaves: typing.SupportsInt | typing.SupportsIndex = 4, seed: typing.SupportsInt | typing.SupportsIndex = 0) -> numpy.typing.NDArray[numpy.float32]:
    """
    The same with sharp crests, -1..1.
    """
def sphere(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], at: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], radius: typing.SupportsFloat | typing.SupportsIndex) -> numpy.typing.NDArray[numpy.float32]:
    ...
def torus(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], at: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], radius: typing.SupportsFloat | typing.SupportsIndex, tube: typing.SupportsFloat | typing.SupportsIndex) -> numpy.typing.NDArray[numpy.float32]:
    """
    Lying round y.
    """
def tube(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], line: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], radii: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], blend: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> numpy.typing.NDArray[numpy.float32]:
    """
    A limb through a line of places, each with its own radius.
    """
