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
__all__: list[str] = ['Surface', 'box', 'capsule', 'cells', 'cone', 'convexity', 'cut', 'cylinder', 'ellipsoid', 'fbm', 'halfspace', 'join', 'local', 'meet', 'mesh', 'noise', 'normals', 'occlusion', 'ridged', 'sphere', 'torus', 'tube']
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
def mesh(distance: collections.abc.Callable, low: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], high: _Vector3 | typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], cell: typing.SupportsFloat | typing.SupportsIndex, pulls: typing.SupportsInt | typing.SupportsIndex = 2, crumbs: typing.SupportsFloat | typing.SupportsIndex = 0.0, normals: typing.SupportsFloat | typing.SupportsIndex = 0.5, batch: typing.SupportsInt | typing.SupportsIndex = 400000) -> Surface:
    """
    The surface of the solid inside the box from `low` to `high`, from a grid with nodes `cell` apart.
    
    `distance` gets (N, 3) float32 points, up to `batch` of them, and gives N distances as anything numpy, torch or Warp calls an array, on the GPU too.
    
    It is closed, every edge belongs to two triangles, and where the solid runs out of the box it ends on the box. Each vertex is pulled onto the exact surface `pulls` times. Loose pieces with less than `crumbs` of the largest one's vertices are left out. The normals are taken over `normals` cells: more is smoother.
    """
def noise(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], seed: typing.SupportsInt | typing.SupportsIndex = 0) -> numpy.typing.NDArray[numpy.float32]:
    """
    Smooth and without order, -1..1, with one bump or hollow to about every unit.
    """
def normals(distance: collections.abc.Callable, points: typing.Any, step: typing.SupportsFloat | typing.SupportsIndex, batch: typing.SupportsInt | typing.SupportsIndex = 400000) -> numpy.typing.NDArray[numpy.float32]:
    """
    Which way the surface of a solid faces at each of the points on it or near it: where the distance grows fastest, (N, 3) and of unit length. `step` is how far off it is looked at, and what is smaller than that isn't seen.
    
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
