"""Calibration targets and camera-pose conventions.

A calibration target is three things that must agree to the pixel:

* an IMAGE you could print (``Board.image``, uint8),
* the same pattern as a physically sized 3D object you can put in a scene (``Board.mesh``),
* the 3D positions of its feature points in the target's own frame (``Board.object_points``),
  in exactly the order and units ``cv2.calibrateCamera`` / ``cv2.solvePnP`` expect.

Frames used here (write them on the board!):

OpenCV object frame (``object_points``)
    Origin at the FIRST inner corner (checkerboard) or first circle centre, +X along a row
    (to the right in the image), +Y down the columns (down in the image), +Z INTO the
    board, i.e. away from a camera that looks at the printed side. Units: metres.

threepp mesh frame (``Board.mesh``)
    The mesh is a flat textured plane centred on the board's middle, normal +Z (the printed
    side faces +Z), image top towards +Y, exactly like any ``PlaneGeometry``.
    ``Board.object_to_mesh`` is the 4x4 matrix taking object-frame points to mesh-frame
    points; you rarely need it, because ``place_object`` applies it for you.

Camera frames
    OpenCV camera: +X right, +Y DOWN, +Z FORWARD (into the scene).
    threepp / three.js camera: +X right, +Y UP, looking down -Z.
    The two differ by a 180 degree turn about X: ``F = diag(1, -1, -1)``. A pose
    ``(rvec, tvec)`` from ``cv2.solvePnP`` maps object points into the OpenCV camera frame,
    ``X_cv = R @ X_obj + t``; the same point in the threepp camera frame is ``F @ X_cv``.
    Forgetting ``F`` puts the board BEHIND the camera, the classic first bug.

Pixel coordinates
    OpenCV puts pixel CENTRES on integers: the top-left pixel covers [-0.5, 0.5] and the
    image spans [-0.5, W - 0.5]. So the corner between pixel columns 63 and 64 of a printed
    board is at x = 63.5, not 64. ``Board.image_points`` follows this convention.
    ``renderer.camera_intrinsics`` uses it too (a centred camera has cx = (W - 1) / 2), so
    ``project_points`` with it lands on the pixel that shows the point. MEASURED (calibration
    bench, 960x540, 20 views, Brown-Conrady lens): the detected corners differ from
    ``project_points`` with the reported K and the lens's coefficients by a constant
    (+0.09, -0.06) px, a scale error of 0.02 % and 0.10 px rms. COLMAP / nerfstudio / 3DGS
    count from the pixel EDGE instead (pixel i centred on i + 0.5): add 0.5 to cx, cy for them.

The unlit material
    Under the Vulkan renderer ``MeshBasicMaterial`` is LIT, so a "flat" board would carry
    shading. ``Board.mesh`` instead uses a ``MeshStandardMaterial`` with a black ``color``,
    roughness 1, metalness 0 and the pattern in ``emissive_map`` with emissive white: the
    pixels show the pattern itself, independent of the lights (a light still adds a little
    diffuse on top unless the scene is dark; keep the target scene unlit or dim).
    ``emissive_intensity`` scales white; 1.0 under the default tone mapping reads near full
    scale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "Board", "checkerboard", "circle_grid", "charuco", "aruco_marker",
    "rodrigues", "rodrigues_inverse", "pose_matrix", "CV_TO_THREEPP",
    "opencv_pose_to_threepp", "threepp_pose_to_opencv",
    "place_object", "place_camera", "project_points", "unlit_textured_plane",
]

# OpenCV camera axes -> threepp camera axes (and back: it is its own inverse).
CV_TO_THREEPP = np.diag([1.0, -1.0, -1.0, 1.0])


# --------------------------------------------------------------------------- #
# Board
# --------------------------------------------------------------------------- #

@dataclass
class Board:
    """A calibration target. See the module docstring for the frames.

    Attributes
    ----------
    image : (H, W) or (H, W, 3) uint8
        The printable pattern. Pixel edges fall exactly on square / spacing boundaries.
    object_points : (N, 3) float32
        Feature points in the OpenCV object frame, metres, z = 0, in the order OpenCV's
        detector returns them (row-major: all of row 0 left to right, then row 1, ...).
    image_points : (N, 2) float32
        The same features in ``image`` pixel coordinates, OpenCV convention (pixel centres
        on integers). Handy to test a detector on the flat image.
    pattern_size : (int, int)
        What to pass as ``patternSize`` to ``cv2.findChessboardCorners`` /
        ``cv2.findCirclesGrid``.
    size_m : (float, float)
        Physical width and height of the whole image (border included), metres.
    px_per_m : float
        Image pixels per metre.
    object_to_mesh : (4, 4) float64
        Object frame -> mesh frame.
    kind : str
        "checkerboard", "circles", "acircles" or "charuco".
    """

    image: np.ndarray
    object_points: np.ndarray
    image_points: np.ndarray
    pattern_size: Tuple[int, int]
    size_m: Tuple[float, float]
    px_per_m: float
    object_to_mesh: np.ndarray
    kind: str
    extra: dict = field(default_factory=dict)
    _mesh: object = field(default=None, repr=False)

    @property
    def mesh(self):
        """The board as a flat, unlit, physically sized threepp Mesh (built on first use)."""
        if self._mesh is None:
            self._mesh = unlit_textured_plane(self.image, self.size_m[0], self.size_m[1])
        return self._mesh


def _object_to_mesh(origin_px: Tuple[float, float], img_w: int, img_h: int, px_per_m: float) -> np.ndarray:
    """Object frame (origin at image pixel-edge position origin_px, +y down, +z into the
    board) -> mesh frame (centred, +y up, +z out of the printed face)."""
    ox = origin_px[0] / px_per_m - 0.5 * img_w / px_per_m
    oy = 0.5 * img_h / px_per_m - origin_px[1] / px_per_m
    m = np.eye(4)
    m[:3, :3] = np.diag([1.0, -1.0, -1.0])
    m[:3, 3] = [ox, oy, 0.0]
    return m


def checkerboard(cols: int, rows: int, square: float, *, px_per_square: int = 64,
                 border_squares: int = 1) -> Board:
    """A black-and-white checkerboard of ``cols`` x ``rows`` SQUARES.

    ``square`` is the side of one square in metres. OpenCV detects the INNER corners, so
    ``pattern_size == (cols - 1, rows - 1)``. The top-left square is black. A white border
    of ``border_squares`` squares surrounds the pattern (the detector needs a quiet zone).

    The image is exactly ``(cols + 2 * border) * px_per_square`` pixels wide, so every
    corner sits on a pixel edge: inner corner (i, j) is at
    ``x = (border + 1 + i) * px_per_square - 0.5`` in OpenCV pixel coordinates.

    Use an odd/even pair (e.g. 9 x 6 squares -> 8 x 5 inner corners) so the board has no
    180 degree symmetry and the detector's corner order is unambiguous.
    """
    if cols < 2 or rows < 2:
        raise ValueError("checkerboard: need at least 2 x 2 squares")
    if px_per_square < 2:
        raise ValueError("checkerboard: px_per_square must be >= 2")
    b, p = int(border_squares), int(px_per_square)
    W, H = (cols + 2 * b) * p, (rows + 2 * b) * p
    sq_y, sq_x = np.mgrid[0:rows, 0:cols]
    black = ((sq_x + sq_y) % 2 == 0)
    pattern = np.where(black, 0, 255).astype(np.uint8)
    pattern = np.repeat(np.repeat(pattern, p, axis=0), p, axis=1)
    img = np.full((H, W), 255, np.uint8)
    img[b * p:b * p + rows * p, b * p:b * p + cols * p] = pattern

    nx, ny = cols - 1, rows - 1
    j, i = np.mgrid[0:ny, 0:nx]
    obj = np.zeros((nx * ny, 3), np.float32)
    obj[:, 0] = (i.ravel() * square)
    obj[:, 1] = (j.ravel() * square)
    ipts = np.stack([(b + 1 + i.ravel()) * p - 0.5, (b + 1 + j.ravel()) * p - 0.5], 1).astype(np.float32)
    px_per_m = p / square
    return Board(image=img, object_points=obj, image_points=ipts, pattern_size=(nx, ny),
                 size_m=(W / px_per_m, H / px_per_m), px_per_m=px_per_m,
                 object_to_mesh=_object_to_mesh(((b + 1) * p, (b + 1) * p), W, H, px_per_m),
                 kind="checkerboard", extra={"square": square, "border_squares": b})


def circle_grid(cols: int, rows: int, spacing: float, *, asymmetric: bool = False,
                diameter: Optional[float] = None, px_per_spacing: int = 64,
                border: float = 1.0, supersample: int = 4) -> Board:
    """Black circles on white, as ``cv2.findCirclesGrid`` expects.

    Symmetric (``asymmetric=False``): ``cols`` x ``rows`` circles on a square lattice of
    pitch ``spacing``; object point (i, j) = (i * spacing, j * spacing, 0); pass
    ``pattern_size`` with ``cv2.CALIB_CB_SYMMETRIC_GRID``.

    Asymmetric (``asymmetric=True``): OpenCV's staggered layout (its sample
    ``acircles_pattern.png`` is cols=4, rows=11). Row j holds ``cols`` circles at
    x = (2 i + j % 2) * spacing, y = j * spacing; pass ``pattern_size`` with
    ``cv2.CALIB_CB_ASYMMETRIC_GRID``. The pattern has no 180 degree symmetry, so the point
    order is unambiguous.

    ``diameter`` defaults to half the spacing (symmetric) or 0.7 x spacing (asymmetric,
    whose nearest neighbours are spacing x sqrt(2) apart). Circles are antialiased by
    ``supersample`` x ``supersample`` coverage. ``border`` is the quiet zone in spacings.
    """
    if diameter is None:
        diameter = (0.7 if asymmetric else 0.5) * spacing
    p = int(px_per_spacing)
    px_per_m = p / spacing
    if asymmetric:
        j, i = np.mgrid[0:rows, 0:cols]
        gx = (2 * i + (j % 2)).ravel().astype(np.float64)
        gy = j.ravel().astype(np.float64)
        span_x, span_y = 2 * (cols - 1) + 1, rows - 1
    else:
        j, i = np.mgrid[0:rows, 0:cols]
        gx, gy = i.ravel().astype(np.float64), j.ravel().astype(np.float64)
        span_x, span_y = cols - 1, rows - 1
    margin = border + 0.5  # spacings from the outermost centre to the image edge
    W = int(round((span_x + 2 * margin) * p))
    H = int(round((span_y + 2 * margin) * p))
    # Centres in pixel-EDGE coordinates (0 = left edge of the image).
    cx_e = (margin + gx) * p
    cy_e = (margin + gy) * p
    r_px = 0.5 * diameter * px_per_m
    s = int(supersample)
    cover = np.zeros((H, W), np.float64)
    off = (np.arange(s) + 0.5) / s
    for cxe, cye in zip(cx_e, cy_e):
        x0, x1 = max(int(cxe - r_px) - 1, 0), min(int(cxe + r_px) + 2, W)
        y0, y1 = max(int(cye - r_px) - 1, 0), min(int(cye + r_px) + 2, H)
        ys = (np.arange(y0, y1)[:, None] + off[None, :]).reshape(-1)
        xs = (np.arange(x0, x1)[:, None] + off[None, :]).reshape(-1)
        inside = ((xs[None, :] - cxe) ** 2 + (ys[:, None] - cye) ** 2) <= r_px * r_px
        cov = inside.reshape(y1 - y0, s, x1 - x0, s).mean(axis=(1, 3))
        cover[y0:y1, x0:x1] = np.maximum(cover[y0:y1, x0:x1], cov)
    img = np.round(255.0 * (1.0 - cover)).astype(np.uint8)
    obj = np.zeros((gx.size, 3), np.float32)
    obj[:, 0] = gx * spacing
    obj[:, 1] = gy * spacing
    ipts = np.stack([cx_e - 0.5, cy_e - 0.5], 1).astype(np.float32)
    origin = (margin * p, margin * p)
    return Board(image=img, object_points=obj, image_points=ipts, pattern_size=(cols, rows),
                 size_m=(W / px_per_m, H / px_per_m), px_per_m=px_per_m,
                 object_to_mesh=_object_to_mesh(origin, W, H, px_per_m),
                 kind="acircles" if asymmetric else "circles",
                 extra={"spacing": spacing, "diameter": diameter})


def _aruco():
    try:
        import cv2  # noqa: F401
        from cv2 import aruco
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            "threepp.vision.targets.charuco / aruco_marker need OpenCV with the aruco module "
            "(opencv-contrib-python or opencv-python >= 4.7). The marker dictionaries come "
            "from OpenCV itself; threepp does not ship copies of them.") from e
    return cv2, aruco


def _dictionary(aruco, dictionary):
    if isinstance(dictionary, str):
        dictionary = getattr(aruco, dictionary)
    if isinstance(dictionary, int):
        return aruco.getPredefinedDictionary(dictionary)
    return dictionary


def charuco(cols: int, rows: int, square: float, marker: float, *,
            dictionary="DICT_5X5_100", px_per_square: int = 64, border_squares: int = 1) -> Board:
    """A ChArUco board (``cols`` x ``rows`` squares, ArUco markers in the white squares).

    Needs ``cv2.aruco`` (OpenCV >= 4.7 API). ``object_points`` are the board's chessboard
    corners as ``board.getChessboardCorners()`` gives them (ids 0..N-1 in that order),
    moved to the OpenCV object frame used everywhere in this module (origin at the first
    inner corner). ``extra['cv_board']`` is the ``cv2.aruco.CharucoBoard`` itself, for
    ``cv2.aruco.CharucoDetector``. Note that OpenCV's own board frame has its origin at the
    board's outer corner; ``extra['cv_origin_offset']`` is the shift between the two.
    """
    cv2, aruco = _aruco()
    d = _dictionary(aruco, dictionary)
    cvb = aruco.CharucoBoard((cols, rows), square, marker, d)
    b, p = int(border_squares), int(px_per_square)
    inner = cvb.generateImage((cols * p, rows * p), marginSize=0, borderBits=1)
    W, H = (cols + 2 * b) * p, (rows + 2 * b) * p
    img = np.full((H, W), 255, np.uint8)
    img[b * p:b * p + rows * p, b * p:b * p + cols * p] = inner
    corners = np.asarray(cvb.getChessboardCorners(), np.float64).reshape(-1, 3)
    shift = np.array([square, square, 0.0])  # OpenCV's charuco origin is the outer corner
    obj = (corners - shift).astype(np.float32)
    px_per_m = p / square
    ipts = np.stack([(b * p) + corners[:, 0] * px_per_m - 0.5,
                     (b * p) + corners[:, 1] * px_per_m - 0.5], 1).astype(np.float32)
    return Board(image=img, object_points=obj, image_points=ipts, pattern_size=(cols - 1, rows - 1),
                 size_m=(W / px_per_m, H / px_per_m), px_per_m=px_per_m,
                 object_to_mesh=_object_to_mesh(((b + 1) * p, (b + 1) * p), W, H, px_per_m),
                 kind="charuco", extra={"cv_board": cvb, "cv_origin_offset": shift, "square": square})


def aruco_marker(marker_id: int, size: float, *, dictionary="DICT_5X5_100",
                 px_per_cell: int = 16, border_cells: int = 1) -> Board:
    """A single ArUco marker of side ``size`` metres (black outline included).

    Needs ``cv2.aruco``. ``object_points`` are its four outer corners in the order
    ``cv2.aruco.ArucoDetector`` reports them (top-left, top-right, bottom-right,
    bottom-left), origin at the TOP-LEFT corner, metres. (``cv2.solvePnP`` with
    ``SOLVEPNP_IPPE_SQUARE`` wants the corners centred instead; subtract ``size / 2``.)
    """
    cv2, aruco = _aruco()
    d = _dictionary(aruco, dictionary)
    cells = d.markerSize + 2
    p = int(px_per_cell)
    side = cells * p
    mk = aruco.generateImageMarker(d, int(marker_id), side, borderBits=1)
    b = int(border_cells) * p
    img = np.full((side + 2 * b, side + 2 * b), 255, np.uint8)
    img[b:b + side, b:b + side] = mk
    px_per_m = side / size
    obj = np.array([[0, 0, 0], [size, 0, 0], [size, size, 0], [0, size, 0]], np.float32)
    ipts = (obj[:, :2] * px_per_m + b - 0.5).astype(np.float32)
    H = W = img.shape[0]
    return Board(image=img, object_points=obj, image_points=ipts, pattern_size=(1, 1),
                 size_m=(W / px_per_m, H / px_per_m), px_per_m=px_per_m,
                 object_to_mesh=_object_to_mesh((b, b), W, H, px_per_m),
                 kind="aruco", extra={"marker_id": int(marker_id)})


# --------------------------------------------------------------------------- #
# Mesh
# --------------------------------------------------------------------------- #

def unlit_textured_plane(image: np.ndarray, width_m: float, height_m: float, *,
                         emissive_intensity: float = 1.0):
    """A flat ``width_m`` x ``height_m`` plane showing ``image`` unlit (see module doc).

    The plane is centred on its origin, normal +Z, image top towards +Y. Imports the
    compiled threepp core.
    """
    import threepp as tp

    img = np.asarray(image)
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    img = np.ascontiguousarray(img[:, :, :3], np.uint8)
    # A DataTexture's row 0 is the BOTTOM of the plane (v = 0, three.js flipY = false), so
    # the image is flipped to keep its top row at +Y.
    tex = tp.data_texture(np.ascontiguousarray(img[::-1]), srgb=True)
    mat = tp.MeshStandardMaterial()
    mat.color = 0x000000
    mat.roughness = 1.0
    mat.metalness = 0.0
    mat.emissive = 0xffffff
    mat.emissive_map = tex
    mat.emissive_intensity = float(emissive_intensity)
    return tp.Mesh(tp.PlaneGeometry(float(width_m), float(height_m)), mat)


# --------------------------------------------------------------------------- #
# Rotations and poses (numpy only, no cv2 needed)
# --------------------------------------------------------------------------- #

def rodrigues(rvec) -> np.ndarray:
    """Axis-angle vector (OpenCV ``rvec``) -> 3x3 rotation matrix, like ``cv2.Rodrigues``."""
    r = np.asarray(rvec, np.float64).reshape(3)
    th = float(np.linalg.norm(r))
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def rodrigues_inverse(R) -> np.ndarray:
    """3x3 rotation matrix -> axis-angle ``rvec`` (shape (3,)), like ``cv2.Rodrigues``."""
    R = np.asarray(R, np.float64)
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if math.pi - th < 1e-6:
        # Near 180 degrees: axis from the symmetric part.
        A = (R + np.eye(3)) / 2.0
        k = np.sqrt(np.clip(np.diag(A), 0, None))
        i = int(np.argmax(k))
        k[i] = math.sqrt(max(A[i, i], 0.0))
        for jj in range(3):
            if jj != i:
                k[jj] = A[i, jj] / k[i]
        return k / np.linalg.norm(k) * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def pose_matrix(rvec, tvec) -> np.ndarray:
    """(rvec, tvec) -> 4x4 homogeneous matrix [R t; 0 1]."""
    T = np.eye(4)
    T[:3, :3] = rodrigues(rvec)
    T[:3, 3] = np.asarray(tvec, np.float64).reshape(3)
    return T


def opencv_pose_to_threepp(rvec, tvec) -> np.ndarray:
    """Object pose in the OpenCV camera frame -> the same pose in the threepp camera frame.

    ``(rvec, tvec)`` is what ``cv2.solvePnP`` returns: ``X_cv = R X_obj + t``. The result
    is the 4x4 ``T`` with ``X_threepp_cam = T @ [X_obj, 1]``, i.e. ``CV_TO_THREEPP @ [R t]``.
    The object's own frame is unchanged; only the camera axes are converted.
    """
    return CV_TO_THREEPP @ pose_matrix(rvec, tvec)


def threepp_pose_to_opencv(T) -> Tuple[np.ndarray, np.ndarray]:
    """Inverse of ``opencv_pose_to_threepp``: 4x4 pose in the threepp camera frame ->
    ``(rvec, tvec)`` in the OpenCV camera frame."""
    M = CV_TO_THREEPP @ np.asarray(T, np.float64)
    return rodrigues_inverse(M[:3, :3]), M[:3, 3].copy()


def _np_matrix_world(obj) -> np.ndarray:
    obj.update_matrix_world(True)
    return np.asarray(obj.matrix_world.to_numpy(), np.float64)


def _set_world_pose(obj, M: np.ndarray):
    """Set obj.position / quaternion so its world matrix is M (rigid, parent = scene root
    at identity or no parent; the object's own scale is kept)."""
    R = M[:3, :3]
    t = M[:3, 3]
    # rotation matrix -> quaternion (Shepperd)
    tr = np.trace(R)
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * S, (R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / S, 0.25 * S, (R[0, 1] + R[1, 0]) / S, (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / S, (R[0, 1] + R[1, 0]) / S, 0.25 * S, (R[1, 2] + R[2, 1]) / S
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / S, (R[0, 2] + R[2, 0]) / S, (R[1, 2] + R[2, 1]) / S, 0.25 * S
    parent = getattr(obj, "parent", None)
    if parent is not None:
        P = _np_matrix_world(parent)
        if not np.allclose(P, np.eye(4), atol=1e-6):
            raise ValueError("place_object / place_camera: add the object directly to a scene "
                             "whose transform is identity (or set it before parenting)")
    obj.position.set(float(t[0]), float(t[1]), float(t[2]))
    obj.quaternion.set(float(x), float(y), float(z), float(w))
    obj.update_matrix_world(True)


def place_object(obj, camera, rvec, tvec, *, object_to_local=None):
    """Put ``obj`` where OpenCV says it is: at pose ``(rvec, tvec)`` in ``camera``'s OpenCV
    frame (``X_cv = R X_obj + t``), wherever the camera itself stands in the world.

    ``object_to_local`` maps the pose's object frame into ``obj``'s local frame; for a
    ``Board`` pass ``board.object_to_mesh`` (or use ``place_board``-style
    ``place_object(board.mesh, cam, rvec, tvec, object_to_local=board.object_to_mesh)``).
    World matrix set: ``M = C_world @ F @ [R t] @ inv(object_to_local)``.
    """
    A = np.eye(4) if object_to_local is None else np.asarray(object_to_local, np.float64)
    C = _np_matrix_world(camera)
    M = C @ opencv_pose_to_threepp(rvec, tvec) @ np.linalg.inv(A)
    _set_world_pose(obj, M)
    return M


def place_camera(camera, rvec, tvec, *, world_from_object=None):
    """Put ``camera`` where OpenCV's ``(rvec, tvec)`` says it is RELATIVE TO AN OBJECT whose
    world pose is ``world_from_object`` (4x4, default identity: the object frame IS the
    world). Equivalent to solving for the camera given a fixed board.
    World matrix set: ``C = W @ inv([R t]) @ F``.
    """
    Wm = np.eye(4) if world_from_object is None else np.asarray(world_from_object, np.float64)
    C = Wm @ np.linalg.inv(pose_matrix(rvec, tvec)) @ CV_TO_THREEPP
    _set_world_pose(camera, C)
    return C


def project_points(object_points, rvec, tvec, K, dist=None) -> np.ndarray:
    """``cv2.projectPoints`` in numpy (Brown-Conrady, OpenCV order k1, k2, p1, p2, k3).

    Returns (N, 2) pixel coordinates, OpenCV convention (pixel centres on integers).
    ``K`` is the 3x3 camera matrix or a dict with fx, fy, cx, cy (e.g.
    ``renderer.camera_intrinsics``).
    """
    if isinstance(K, dict):
        K = np.array([[K["fx"], 0, K["cx"]], [0, K["fy"], K["cy"]], [0, 0, 1]], np.float64)
    K = np.asarray(K, np.float64)
    X = np.asarray(object_points, np.float64).reshape(-1, 3)
    Xc = X @ rodrigues(rvec).T + np.asarray(tvec, np.float64).reshape(3)
    x = Xc[:, 0] / Xc[:, 2]
    y = Xc[:, 1] / Xc[:, 2]
    if dist is not None:
        d = list(np.asarray(dist, np.float64).ravel()) + [0.0] * 5
        k1, k2, p1, p2, k3 = d[:5]
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = xd, yd
    return np.stack([K[0, 0] * x + K[0, 2], K[1, 1] * y + K[1, 2]], 1)
