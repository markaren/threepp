"""threepp.vision.targets: the checkerboard geometry is analytic (corners on pixel
edges, object points in OpenCV's order), a board placed with an OpenCV pose projects
through a threepp camera to the same pixels as cv2-style projectPoints, and (Vulkan) the
rendered board is unlit black/white with its squares where the pose says. cv2 parts skip
without OpenCV.
"""

import numpy as np
import pytest

import threepp as tp
from threepp.vision import targets as T


# --------------------------------------------------------------------------- #
# Pure geometry
# --------------------------------------------------------------------------- #

def test_checkerboard_geometry():
    b = T.checkerboard(9, 6, 0.025, px_per_square=20, border_squares=1)
    assert b.image.shape == (8 * 20, 11 * 20) and b.image.dtype == np.uint8
    assert b.pattern_size == (8, 5)
    assert b.object_points.shape == (40, 3) and b.object_points.dtype == np.float32
    # Row-major over inner corners, z = 0, metres.
    assert np.allclose(b.object_points[1], [0.025, 0, 0])
    assert np.allclose(b.object_points[8], [0, 0.025, 0])
    assert np.allclose(b.object_points[-1], [7 * 0.025, 4 * 0.025, 0])
    assert np.all(b.object_points[:, 2] == 0)
    assert b.size_m == pytest.approx((11 * 0.025, 8 * 0.025))
    # Top-left square black, border white.
    assert b.image[0, 0] == 255 and b.image[25, 25] == 0 and b.image[25, 45] == 255
    # Every image point sits on a pixel edge where 4 squares meet: the 2x2 pixels around
    # it are two black and two white, diagonally.
    for (x, y) in b.image_points:
        xe, ye = int(x + 0.5), int(y + 0.5)  # pixel-edge coordinate of the corner
        q = b.image[ye - 1:ye + 1, xe - 1:xe + 1].astype(int)
        assert q[0, 0] == q[1, 1] and q[0, 1] == q[1, 0] and q[0, 0] != q[0, 1]


def _threepp_project(camera, world_points, K):
    """Project world points through a threepp camera by threepp's own convention (looks down
    -Z, +Y up), into OpenCV pixel coordinates."""
    C = np.asarray(camera.matrix_world.to_numpy(), np.float64)
    Pc = (np.linalg.inv(C) @ np.c_[world_points, np.ones(len(world_points))].T).T
    x, y, z = Pc[:, 0], Pc[:, 1], -Pc[:, 2]
    return np.stack([K["cx"] + K["fx"] * x / z, K["cy"] - K["fy"] * y / z], 1)


@pytest.mark.parametrize("cam_pose", [None, "moved"])
def test_place_object_projects_like_opencv(cam_pose):
    """A corner placed with place_object, projected by a threepp camera, lands on the same
    pixel cv2.projectPoints computes from (rvec, tvec) -- wherever the camera stands."""
    b = T.checkerboard(9, 6, 0.03)
    cam = tp.PerspectiveCamera(50, 4 / 3, 0.01, 10)
    if cam_pose:
        cam.position.set(1.0, 2.0, -0.5)
        cam.look_at(0.2, 0.1, 0.3)
    mesh = tp.Object3D()
    rv, tv = [0.35, -0.4, 0.15], [-0.1, -0.05, 0.55]
    T.place_object(mesh, cam, rv, tv, object_to_local=b.object_to_mesh)
    Mw = np.asarray(mesh.matrix_world.to_numpy(), np.float64)
    pm = (b.object_to_mesh @ np.c_[b.object_points, np.ones(40)].T)
    world = (Mw @ pm).T[:, :3]
    K = {"fx": 500.0, "fy": 500.0, "cx": 319.5, "cy": 239.5}
    a = _threepp_project(cam, world, K)
    c = T.project_points(b.object_points, rv, tv, K)
    assert np.abs(a - c).max() < 1e-3  # float32 transforms


def test_project_points_matches_cv2():
    cv2 = pytest.importorskip("cv2")
    b = T.checkerboard(9, 6, 0.03)
    K = np.array([[480.0, 0, 321.3], [0, 482.0, 238.1], [0, 0, 1]])
    dist = np.array([-0.25, 0.08, 0.001, -0.0008, 0.01])
    rv, tv = np.array([0.2, -0.3, 0.1]), np.array([-0.1, -0.05, 0.5])
    ref, _ = cv2.projectPoints(b.object_points, rv, tv, K, dist)
    assert np.abs(T.project_points(b.object_points, rv, tv, K, dist) - ref.reshape(-1, 2)).max() < 1e-4  # cv2 returns float32


def test_project_points_refuses_a_lens_it_does_not_model():
    K, p = {"fx": 500.0, "fy": 500.0, "cx": 319.5, "cy": 239.5}, [[0.1, 0.1, 0.0]]
    with pytest.raises(ValueError, match="0.07"):
        T.project_points(p, [0, 0, 0], [0, 0, 1], K, [0.1, 0, 0, 0, 0, 0.07, 0, 0])
    plain = T.project_points(p, [0, 0, 0], [0, 0, 1], K, [0.1, 0, 0, 0, 0])
    assert np.array_equal(T.project_points(p, [0, 0, 0], [0, 0, 1], K, [0.1, 0, 0, 0, 0, 0, 0, 0]), plain)


def test_pose_of_an_object_that_faces_the_camera():
    """In OpenCV's axes such an object is turned by about 180 degrees, and threepp's matrices are float32."""
    rng = np.random.default_rng(0)
    for tilt in (0.0, 1e-4, 1e-3, 1e-2):
        for _ in range(50):
            cam, obj = tp.PerspectiveCamera(50, 1.5, 0.1, 100), tp.Object3D()
            cam.position.set(*rng.uniform(-3, 3, 3))
            cam.look_at(*rng.uniform(-1, 1, 3))
            cam.add(obj)
            obj.position.set(0, 0, -1)
            obj.rotation.set(tilt, float(rng.uniform(-0.5, 0.5)), 0)
            cam.update_matrix_world(True)
            pose = np.linalg.inv(np.float64(cam.matrix_world.to_numpy())) @ obj.matrix_world.to_numpy()
            rvec, tvec = T.threepp_pose_to_opencv(pose)
            assert np.abs(T.opencv_pose_to_threepp(rvec, tvec) - pose).max() < 1e-5


def test_cv2_finds_the_flat_boards():
    cv2 = pytest.importorskip("cv2")
    b = T.checkerboard(9, 6, 0.03, px_per_square=40)
    ok, c = cv2.findChessboardCorners(b.image, b.pattern_size)
    assert ok
    c = cv2.cornerSubPix(b.image, c, (5, 5), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)).reshape(-1, 2)
    if np.linalg.norm(c[0] - b.image_points[0]) > np.linalg.norm(c[0] - b.image_points[-1]):
        c = c[::-1]
    assert np.abs(c - b.image_points).max() < 0.1
    for asym, flag in [(False, cv2.CALIB_CB_SYMMETRIC_GRID), (True, cv2.CALIB_CB_ASYMMETRIC_GRID)]:
        g = T.circle_grid(4, 5 if not asym else 7, 0.02, asymmetric=asym, px_per_spacing=40)
        ok, c = cv2.findCirclesGrid(g.image, g.pattern_size, flags=flag)
        assert ok
        c = c.reshape(-1, 2)
        if np.linalg.norm(c[0] - g.image_points[0]) > np.linalg.norm(c[0] - g.image_points[-1]):
            c = c[::-1]
        assert np.abs(c - g.image_points).max() < 0.25


def test_charuco_and_aruco():
    cv2 = pytest.importorskip("cv2")
    if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "CharucoDetector"):
        pytest.skip("needs cv2.aruco with the 4.7+ API")
    b = T.charuco(7, 5, 0.04, 0.03, px_per_square=60)
    det = cv2.aruco.CharucoDetector(b.extra["cv_board"])
    cc, ids, _, _ = det.detectBoard(b.image)
    assert ids is not None and len(ids) == 24
    got = cc.reshape(-1, 2)[np.argsort(ids.ravel())]
    assert np.abs(got - b.image_points).max() < 0.25
    m = T.aruco_marker(7, 0.05)
    d = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
    corners, ids, _ = d.detectMarkers(m.image)
    assert ids is not None and np.asarray(ids).ravel().tolist() == [7]
    assert np.abs(np.asarray(corners[0]).reshape(-1, 2) - m.image_points).max() < 1.0


# --------------------------------------------------------------------------- #
# Rendered (Vulkan)
# --------------------------------------------------------------------------- #

W, H = 640, 480


@pytest.fixture(scope="module")
def vk():
    if not tp.HAS_VULKAN:
        pytest.skip("built without the Vulkan backend")
    canvas = tp.Canvas("vision-targets", width=W, height=H, headless=True, vsync=False)
    r = tp.VulkanRenderer(canvas)
    r.render_scale = 1.0
    yield r


def test_rendered_board_is_unlit_and_where_the_pose_says(vk):
    """The emissive-map material reads white >= 0.9 and black <= 0.05 of full scale, with
    a light in the scene, and each square's centre has the colour the pose predicts."""
    scene = tp.Scene()
    scene.background = 0x404040
    scene.add(tp.HemisphereLight(0xffffff, 0x404040, 0.3))
    cam = tp.PerspectiveCamera(50, W / H, 0.01, 100)
    cam.film_gauge = 6.3
    cam.set_focal_length(4.8)
    cam.update_projection_matrix()
    scene.add(cam)
    b = T.checkerboard(9, 6, 0.03)
    scene.add(b.mesh)
    rv, tv = [0.3, -0.25, 0.05], [-0.11, -0.07, 0.48]
    T.place_object(b.mesh, cam, rv, tv, object_to_local=b.object_to_mesh)
    vk.render(scene, cam)
    img = vk.read_pixels().astype(np.float64).mean(axis=2) / 255.0
    K = vk.camera_intrinsics
    s = 0.03
    j, i = np.mgrid[-1:5, -1:8]  # square (i, j) has its top-left corner at inner corner (i, j)
    centres = np.c_[(i.ravel() + 0.5) * s, (j.ravel() + 0.5) * s, np.zeros(i.size)]
    uv = T.project_points(centres, rv, tv, K)
    black = ((i.ravel() + j.ravel()) % 2 == 0)  # square (-1, -1) is the top-left one: black
    vals = img[np.round(uv[:, 1]).astype(int), np.round(uv[:, 0]).astype(int)]
    assert vals[black].max() <= 0.05, vals[black].max()
    assert vals[~black].min() >= 0.9, vals[~black].min()
