"""threepp.Bake: textures for a light mesh out of a detailed shape, and what they look like on it."""
import numpy as np
import pytest

import threepp as tp

sdf = tp.sdf


def bumpy(p):
    """A ball with bumps."""
    x, y, z = p.T
    return .8 * (np.linalg.norm(p, axis=1) - 1 - .03 * np.sin(9 * x) * np.sin(9 * y + 1) * np.sin(9 * z + 2))


def paint(p):
    return .5 + .4 * np.sin(p * (5, 7, 6))


@pytest.fixture(scope="module")
def light():
    return tp.unwrap(tp.IcosahedronGeometry(1, 4), size=512).geometry


@pytest.fixture(scope="module")
def bake(light):
    return tp.Bake(light, 512)


@pytest.fixture(scope="module")
def detailed():
    return sdf.mesh(bumpy, (-1.2,) * 3, (1.2,) * 3, .02).geometry()


def test_each_texel_has_a_place_on_the_surface(light, bake):
    n = len(bake.texels)
    assert bake.size == 512 and 512 ** 2 / 2 < n < 512 ** 2
    assert (np.diff(bake.texels.astype(int)) > 0).all()
    index, p, uv = (np.asarray(a) for a in (light.get_index(), light.get_attribute("position"), light.get_attribute("uv")))
    corner = index.reshape(-1, 3)[bake.triangles]
    np.testing.assert_allclose(bake.weights.sum(1), 1, atol=1e-6)
    np.testing.assert_allclose(np.einsum("nk,nkc->nc", bake.weights, p[corner]), bake.positions, atol=1e-6)
    np.testing.assert_allclose(bake.interpolate(p), bake.positions, atol=1e-6)
    np.testing.assert_allclose(bake.interpolate(p[:, 0]), bake.positions[:, 0], atol=1e-6)
    np.testing.assert_allclose(bake.normals, bake.positions / np.linalg.norm(bake.positions, axis=1, keepdims=True), atol=.01)
    # Its middle, or beside it on the edge of a piece.
    middle = np.stack([bake.texels % 512, bake.texels // 512], 1) + .5
    off = np.linalg.norm(bake.interpolate(uv) * 512 - middle, axis=1)
    assert off.max() < 1.4143 and np.mean(off < 1e-3) > .85
    assert bake.texel_size == pytest.approx((4 * np.pi / np.mean(off < 1e-3) / n) ** .5, rel=.03)


def test_each_texel_knows_how_wide_it_is(bake):
    wide = bake.texel_sizes
    assert wide.dtype == np.float32 and wide.shape == bake.texels.shape
    np.testing.assert_allclose(wide, bake.texel_size, rtol=.35)

    plane = tp.PlaneGeometry(1, 1, 20, 20)
    more = np.where(np.asarray(plane.get_attribute("position"))[:, 0] > .01, 2, 1)
    flat = tp.unwrap(plane, size=256, detail=more)
    half = tp.Bake(flat.geometry, 256)
    x = half.positions[:, 0]
    np.testing.assert_allclose(half.texel_sizes[x < -.06] * flat.density, 1, rtol=.02)
    np.testing.assert_allclose(half.texel_sizes[x > .06] * flat.density, .5, rtol=.02)


def test_a_picture_has_every_value_where_it_belongs(bake):
    number = np.arange(len(bake.texels))
    picture = bake.picture(number)
    assert picture.shape == (512, 512) and picture.dtype == number.dtype
    np.testing.assert_array_equal(picture.ravel()[bake.texels], number)
    assert bake.picture(np.zeros((len(number), 3), np.uint8)).shape == (512, 512, 3)


def test_the_detailed_shape_is_found_as_a_mesh_and_as_a_function(bake, detailed):
    on, solid = bake.onto(detailed, .1), bake.onto(bumpy, .1, batch=50_000)
    assert on.found.dtype == bool and on.found.all() and solid.found.all()
    assert np.abs(bumpy(solid.positions)).max() < 1e-4
    np.testing.assert_allclose(on.positions, solid.positions, atol=1e-3)
    assert (on.normals * solid.normals).sum(1).min() > np.cos(np.radians(1.5))
    np.testing.assert_allclose(on.interpolate(detailed.get_attribute("position")), on.positions, atol=1e-5)
    assert len(on.triangles) == len(on.weights) == len(bake.texels) and len(solid.triangles) == 0
    assert not bake.onto(lambda p: np.linalg.norm(p - (9, 9, 9), axis=1) - 1, .1).found.any()


def test_a_light_mesh_with_textures_looks_like_the_detailed_one(renderer):
    def rough(p):  # low bumps, so that both have their colours in the same places
        x, y, z = p.T
        return .8 * (np.linalg.norm(p, axis=1) - 1 - .005 * np.sin(30 * x) * np.sin(30 * y + 1) * np.sin(30 * z + 2))

    detailed = sdf.mesh(rough, (-1.1,) * 3, (1.1,) * 3, .015).geometry()
    detailed.set_attribute("color", paint(np.asarray(detailed.get_attribute("position"))))
    light = tp.unwrap(tp.IcosahedronGeometry(1, 9), size=1024).geometry
    bake = tp.Bake(light, 1024)
    on = bake.onto(detailed, .05)

    def picture(geometry, **looks):
        scene = tp.Scene()
        sun = tp.DirectionalLight(0xffffff, 3)
        sun.position.set(3, 2, 1)
        scene.add(sun)
        scene.add(tp.AmbientLight(0xffffff, .3))
        scene.add(tp.Mesh(geometry, tp.MeshStandardMaterial(roughness=.6, **looks)))
        camera = tp.PerspectiveCamera(30, 200 / 150, .1, 10)
        camera.position.set(1.5, 1.5, 3.5)
        camera.look_at(0, 0, 0)
        renderer.render(scene, camera)
        return renderer.read_pixels()[30:120, 55:145, :3].astype(float)

    wanted = picture(detailed, vertex_colors=True)
    maps = dict(map=bake.texture(on.interpolate(detailed.get_attribute("color"))))
    plain = np.abs(picture(light, **maps) - wanted).mean()
    baked = np.abs(picture(light, **maps, normal_map=bake.normal_map(on.normals)) - wanted).mean()
    assert baked < .8 and plain > 2.4, f"off by {baked:.2f} with the bumps and {plain:.2f} without"


def test_heights_turn_normals(bake):
    p, n = bake.positions, bake.normals
    height = .01 * np.sin(12 * p[:, 1])
    slope = np.zeros_like(p)
    slope[:, 1] = .12 * np.cos(12 * p[:, 1])
    slope -= n * (slope * n).sum(1, keepdims=True)
    wanted = n - slope
    wanted /= np.linalg.norm(wanted, axis=1, keepdims=True)
    got = bake.relief(height)
    np.testing.assert_array_equal(got, bake.relief(height, p, n))
    assert np.degrees(np.arccos(np.clip((got * wanted).sum(1), -1, 1))).max() < 1.5


def test_textures_hold_what_they_are_given(bake):
    n = len(bake.texels)
    half = bake.texture(np.full((n, 3), .5))
    assert half.color_space == tp.ColorSpace.SRGB and half.generate_mipmaps
    assert (half.to_numpy()[..., :3] == 188).all()
    grey = bake.texture(np.full(n, .5, np.float32), srgb=False)
    assert grey.color_space == tp.ColorSpace.Linear and (grey.to_numpy()[..., :3] == 128).all()
    np.testing.assert_array_equal(bake.texture(np.full(n, .5)[:, None], srgb=False).to_numpy(), grey.to_numpy())
    number = (np.arange(4 * n) % 251).astype(np.uint8).reshape(-1, 4)
    np.testing.assert_array_equal(bake.texture(number).to_numpy(), bake.picture(number))


def test_torch_is_as_good_as_numpy(bake):
    torch = pytest.importorskip("torch")
    ball = lambda p: torch.as_tensor(p).norm(dim=1) - 1  # noqa: E731
    on = bake.onto(ball, .1)
    np.testing.assert_allclose(np.linalg.norm(on.positions, axis=1), 1, atol=1e-4)
    np.testing.assert_array_equal(bake.texture(torch.as_tensor(on.positions)).to_numpy(), bake.texture(on.positions).to_numpy())
    np.testing.assert_allclose(sdf.normals(ball, torch.as_tensor(on.positions), .01), on.positions, atol=1e-3)


def test_a_solid_tells_what_it_is_like_somewhere():
    ball = lambda p: np.linalg.norm(p, axis=1) - .5  # noqa: E731
    p = np.random.default_rng(1).normal(size=(4000, 3))
    p *= .5 / np.linalg.norm(p, axis=1, keepdims=True)
    n = sdf.normals(ball, p, .01, batch=1000)
    np.testing.assert_allclose(n, 2 * p, atol=1e-3)
    np.testing.assert_allclose(sdf.convexity(ball, p, .05), .1, atol=.003)
    np.testing.assert_allclose(sdf.occlusion(ball, p, n, .1), 1, atol=1e-3)
    slit = lambda p: np.maximum(p[:, 1], .005 - np.abs(p[:, 0]))  # noqa: E731
    assert sdf.occlusion(slit, [[0, -.5, 0]], [[0, 1, 0]], .2)[0] < .1


def test_mistakes_are_named(bake):
    plane = tp.PlaneGeometry(1, 1)
    with pytest.raises(ValueError, match="unwrap"):
        tp.Bake(sdf.mesh(lambda p: np.linalg.norm(p, axis=1) - .5, (-1,) * 3, (1,) * 3, .1).geometry())
    with pytest.raises(ValueError, match="texels to a side"):
        tp.Bake(plane, 0)
    with pytest.raises(ValueError, match="reach"):
        bake.onto(plane, 0)
    with pytest.raises(ValueError, match="distances for"):
        bake.onto(lambda p: np.zeros(3), .1)
    with pytest.raises(ZeroDivisionError):
        bake.onto(lambda p: 1 // 0, .1)
    with pytest.raises(ValueError, match="normals"):
        bake.normal_map(np.zeros((4, 3)))
    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        bake.normal_map(np.zeros(4))
    with pytest.raises(ValueError, match="together"):
        bake.relief(np.zeros(len(bake.texels)), bake.positions)
    with pytest.raises(ValueError, match="1, 3 or 4"):
        bake.texture(np.zeros((len(bake.texels), 2)))
    with pytest.raises(ValueError, match="uint8"):
        bake.texture(np.zeros(len(bake.texels), int))
    with pytest.raises(ValueError, match="texels"):
        bake.picture(np.zeros(4))
    with pytest.raises(ValueError, match="vertices"):
        bake.interpolate(np.zeros(4))
