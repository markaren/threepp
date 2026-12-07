"""The image-space camera model on tp.GLRenderer: camera_intrinsics, the lens
(set_lens_distortion, lens_overscan), sensor noise, vignetting and chromatic
aberration, with the same names, defaults and dict properties as
tp.VulkanRenderer's, so a vision script runs on either backend.

The analytic checks (centroids within 0.2 px, cos^4, r(1 + k), the noise
model) live in the C++ GLSensorCamera_test; here the API has to behave: values,
round trips, validation, determinism, and a lens that really moves a ball.
"""
import numpy as np
import pytest

import threepp as tp


@pytest.fixture
def gl(renderer):
    """The session's headless GL renderer, every camera-model effect off after."""
    yield renderer
    renderer.set_lens_distortion("none")
    renderer.lens_overscan = 1.0
    renderer.set_sensor_noise(enabled=False)
    renderer.set_vignetting(enabled=False)
    renderer.set_chromatic_aberration(enabled=False)


def _camera(w, h):
    cam = tp.PerspectiveCamera(50, w / h, 0.1, 100)
    cam.film_gauge = 6.3
    cam.set_focal_length(4.8)
    cam.update_projection_matrix()
    return cam


def _ball_scene(x, y, z, radius):
    scene = tp.Scene()
    scene.background = tp.Color(0, 0, 0)
    material = tp.MeshBasicMaterial()
    material.color = tp.Color(1, 1, 1)
    ball = tp.Mesh(tp.SphereGeometry(radius, 24, 12), material)
    ball.position.set(x, y, z)
    scene.add(ball)
    return scene


def _centroid(img, u, v, half=14):
    g = img[..., 1].astype(np.float64)
    y0, x0 = int(round(v)), int(round(u))
    ys = slice(max(y0 - half, 0), min(y0 + half + 1, g.shape[0]))
    xs = slice(max(x0 - half, 0), min(x0 + half + 1, g.shape[1]))
    win = g[ys, xs]
    yy, xx = np.mgrid[ys, xs]
    s = win.sum()
    assert s > 0, "nothing bright near the expected pixel"
    return (win * xx).sum() / s, (win * yy).sum() / s


def test_defaults_and_dicts(gl):
    assert gl.lens_distortion == {"model": "none", "k1": 0.0, "k2": 0.0, "k3": 0.0, "k4": 0.0,
                                  "p1": 0.0, "p2": 0.0}
    assert gl.lens_overscan == 1.0
    assert gl.sensor_noise == {"enabled": False, "full_well": 20000.0, "read_noise": 3.0,
                               "dark_current": 5.0, "prnu_percent": 0.5, "seed": 1}
    assert gl.vignetting == {"enabled": False, "natural": 1.0, "mechanical": 0.0, "radius": 0.5}
    assert gl.chromatic_aberration == {"enabled": False, "red": 0.0, "blue": 0.0}
    assert not hasattr(gl, "set_rolling_shutter")

    gl.set_lens_distortion("brown_conrady", k1=-0.2, k2=0.05, p1=0.001, p2=-0.002, k3=0.01)
    d = gl.lens_distortion
    assert d["model"] == "brown_conrady"
    assert d["k1"] == pytest.approx(-0.2) and d["k3"] == pytest.approx(0.01)
    assert d["p1"] == pytest.approx(0.001) and d["p2"] == pytest.approx(-0.002)
    gl.set_lens_distortion("fisheye", k1=0.03, k4=0.001)
    assert gl.lens_distortion["model"] == "fisheye"

    gl.set_sensor_noise(full_well=5000, read_noise=4, dark_current=1, prnu_percent=1, seed=9)
    n = gl.sensor_noise
    assert n["enabled"] is True and n["full_well"] == 5000.0 and n["seed"] == 9

    gl.set_vignetting(natural=0.5, mechanical=0.25, radius=0.75)
    assert gl.vignetting == {"enabled": True, "natural": 0.5, "mechanical": 0.25, "radius": 0.75}
    gl.set_chromatic_aberration(red=0.002, blue=-0.003)
    a = gl.chromatic_aberration
    assert a["enabled"] is True and a["red"] == pytest.approx(0.002) and a["blue"] == pytest.approx(-0.003)


def test_validation(gl):
    with pytest.raises(ValueError):
        gl.set_lens_distortion("barrel")
    # The setters clamp as Vulkan's do.
    gl.lens_overscan = 0.5
    assert gl.lens_overscan == 1.0
    gl.lens_overscan = 9.0
    assert gl.lens_overscan == 4.0
    gl.set_vignetting(natural=2.0, mechanical=-1.0, radius=1.5)
    assert gl.vignetting == {"enabled": True, "natural": 1.0, "mechanical": 0.0, "radius": 1.0}
    gl.set_chromatic_aberration(red=0.9, blue=-0.9)
    assert gl.chromatic_aberration["red"] == 0.5 and gl.chromatic_aberration["blue"] == -0.5
    # A value that is not finite leaves the setting as it stood.
    gl.lens_overscan = 1.25
    gl.lens_overscan = float("nan")
    assert gl.lens_overscan == 1.25


def test_intrinsics(gl):
    w, h = gl.size()
    cam = _camera(w, h)
    gl.render(tp.Scene(), cam)
    k = gl.camera_intrinsics
    assert k["width"] == w and k["height"] == h
    assert k["cx"] == pytest.approx((w - 1) / 2, abs=1e-3)
    assert k["cy"] == pytest.approx((h - 1) / 2, abs=1e-3)
    # fx = focal length / sensor width * image width, square pixels.
    assert k["fx"] == pytest.approx(4.8 / 6.3 * w, rel=1e-4)
    assert k["fy"] == pytest.approx(k["fx"], rel=1e-4)
    # The overscan widens the rendered field, never the reported camera.
    gl.set_lens_distortion("brown_conrady", k1=-0.2)
    gl.lens_overscan = 1.3
    gl.render(tp.Scene(), cam)
    assert gl.camera_intrinsics == pytest.approx(k)


def test_lens_moves_a_ball(gl):
    w, h = gl.size()
    cam = _camera(w, h)
    gl.render(tp.Scene(), cam)
    k = gl.camera_intrinsics
    u, v, z = 40.0, 30.0, 4.0
    x, y = (u - k["cx"]) / k["fx"], (v - k["cy"]) / k["fy"]
    scene = _ball_scene(x * z, -y * z, -z, 4.0 * z / k["fx"])

    gl.render(scene, cam)
    mx, my = _centroid(gl.read_pixels(), u, v)
    # 0.5 px: the session renderer has 4x MSAA, and llvmpipe (CI) reads back one
    # sample of this frame, not the average, which moves it by (0.125, 0.375) px.
    assert abs(mx - u) < 0.5 and abs(my - v) < 0.5

    k1 = -0.2
    gl.set_lens_distortion("brown_conrady", k1=k1)
    gl.lens_overscan = 1.2
    gl.render(scene, cam)
    r2 = x * x + y * y
    eu, ev = k["fx"] * x * (1 + k1 * r2) + k["cx"], k["fy"] * y * (1 + k1 * r2) + k["cy"]
    mx, my = _centroid(gl.read_pixels(), eu, ev)
    assert abs(mx - eu) < 0.25 and abs(my - ev) < 0.25
    assert abs(mx - u) > 2.0  # it really moved, toward the centre


def test_noise_is_deterministic(gl):
    w, h = gl.size()
    cam = _camera(w, h)
    scene = tp.Scene()
    scene.background = tp.Color(0.5, 0.5, 0.5)
    gl.render(scene, cam)
    clean = gl.read_pixels()

    gl.set_sensor_noise(full_well=2000, seed=5)
    gl.render(scene, cam)
    f0 = gl.read_pixels()
    gl.render(scene, cam)
    f1 = gl.read_pixels()
    assert not np.array_equal(f0, clean)
    assert not np.array_equal(f0, f1)
    gl.reset_sensor_noise()
    gl.render(scene, cam)
    assert np.array_equal(gl.read_pixels(), f0)
    gl.render(scene, cam)
    assert np.array_equal(gl.read_pixels(), f1)

    gl.set_sensor_noise(enabled=False)
    gl.render(scene, cam)
    assert np.array_equal(gl.read_pixels(), clean)


def _fisheye_ball_scene(theta, phi, radius_px, fx, dist=4.0):
    """A ball theta off the axis at image azimuth phi (0 = right, pi/2 = down)."""
    ang = radius_px / fx
    dx, dy, dz = np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
    return _ball_scene(dx * dist, -dy * dist, -dz * dist, dist * np.sin(ang))


def test_fisheye_sees_past_90_degrees(gl):
    # A 110 degree camera: the equidistant fisheye reaches ~109 degrees off
    # axis at the left and right edges, from the side views (as on Vulkan).
    w, h = gl.size()
    cam = tp.PerspectiveCamera(110, w / h, 0.1, 100)
    cam.update_projection_matrix()
    gl.render(tp.Scene(), cam)
    k = gl.camera_intrinsics
    theta = np.radians(95.0)
    scene = _fisheye_ball_scene(theta, 0.0, 3.0, k["fx"])

    gl.render(scene, cam)
    assert gl.read_pixels()[..., 1].max() == 0  # nothing: it is behind the pinhole's plane

    gl.set_lens_distortion("fisheye")
    gl.render(scene, cam)
    eu, ev = k["cx"] + theta * k["fx"], k["cy"]
    mx, my = _centroid(gl.read_pixels(), eu, ev)
    assert abs(mx - eu) < 0.5 and abs(my - ev) < 0.5
    # The camera model stays the camera's own pinhole.
    assert gl.camera_intrinsics == pytest.approx(k)


def test_overscan_does_not_change_a_fisheye(gl):
    w, h = gl.size()
    cam = tp.PerspectiveCamera(110, w / h, 0.1, 100)
    cam.update_projection_matrix()
    gl.render(tp.Scene(), cam)
    scene = _fisheye_ball_scene(np.radians(100.0), np.radians(30.0), 3.0, gl.camera_intrinsics["fx"])
    gl.set_lens_distortion("fisheye", k1=0.02)
    gl.render(scene, cam)
    plain = gl.read_pixels()
    gl.lens_overscan = 1.5
    gl.render(scene, cam)
    assert np.array_equal(gl.read_pixels(), plain)
