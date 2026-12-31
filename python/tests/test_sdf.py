"""threepp.sdf: solids as distance functions, and their triangles."""
import numpy as np
import pytest

import threepp as tp

sdf = tp.sdf


@pytest.fixture(scope="module")
def points():
    return np.random.default_rng(1).uniform(-2, 2, (5000, 3)).astype(np.float32)


def test_shapes_match_their_formulas(points):
    p = points.astype(np.float64)
    at = np.array([.3, -.2, .1])
    near = dict(rtol=0, atol=1e-5)
    np.testing.assert_allclose(sdf.sphere(points, at, .7), np.linalg.norm(p - at, axis=1) - .7, **near)
    np.testing.assert_array_equal(sdf.sphere(points, tp.Vector3(*at), .7), sdf.sphere(points, at, .7))
    q = np.abs(p - at) - [.5, .6, .7]
    box = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
    np.testing.assert_allclose(sdf.box(points, at, (.5, .6, .7)), box, **near)
    np.testing.assert_allclose(sdf.halfspace(points, at, (0, 5, 0)), p[:, 1] - at[1], **near)
    a, b = np.array([0, -1, 0]), np.array([.5, 1, 0])
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    cone = np.linalg.norm(p - a - t[:, None] * (b - a), axis=1) - (.2 + .3 * t)
    np.testing.assert_allclose(sdf.cone(points, a, b, .2, .5), cone, **near)
    np.testing.assert_allclose(sdf.tube(points, [a, b], [.2, .5]), cone, **near)


def test_blends_take_arrays_and_numbers():
    a, b = np.float32([1, 1, -1]), np.float32([1, 3, 2])
    np.testing.assert_allclose(sdf.join(a, b, .4), [.9, 1, -1], atol=1e-6)
    np.testing.assert_allclose(sdf.meet(a, b), [1, 3, 2])
    np.testing.assert_allclose(sdf.cut(a, 0.), [1, 1, 0])
    assert sdf.join(1., 2.) == 1


def test_noise_is_the_same_every_time_and_in_range(points):
    for f in (sdf.noise, sdf.fbm, sdf.ridged):
        d = f(points * 5, seed=3)
        assert d.shape == (len(points),) and np.abs(d).max() <= 1
        np.testing.assert_array_equal(d, f(points * 5, seed=3))
        assert np.abs(d - f(points * 5, seed=4)).max() > .1
    nearest, after, number = sdf.cells(points * 5)
    assert (nearest <= after).all() and number.min() >= 0 and number.max() <= 1


def test_local_puts_a_shape_anywhere():
    turn = tp.Quaternion(0, 0, 2 ** -.5, 2 ** -.5)  # a quarter turn round z
    np.testing.assert_allclose(sdf.local([[1, 3, 0]], (1, 0, 0), turn), [[3, 0, 0]], atol=1e-5)


def closed(index):
    edges = np.concatenate([index[:, [0, 1]], index[:, [1, 2]], index[:, [2, 0]]]).astype(np.int64)
    there = edges[:, 0] << 32 | edges[:, 1]
    back = edges[:, 1] << 32 | edges[:, 0]
    return len(np.unique(there)) == len(there) and np.array_equal(np.sort(there), np.sort(back))


def test_mesh_of_a_numpy_function():
    asked = []

    def ball(p):
        assert p.dtype == np.float32 and p.shape[1] == 3
        asked.append(len(p))
        p -= (.1, 0, 0)  # its own copy, to do with as it likes
        return np.linalg.norm(p, axis=1) - .6

    s = sdf.mesh(ball, (-1, -1, -1), (1, 1, 1), .04, batch=3000)
    assert max(asked) <= 3000
    assert s.index.shape[1] == 3 and s.index.max() == len(s.positions) - 1
    out = s.positions - np.float32([.1, 0, 0])
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), .6, atol=1e-5)
    np.testing.assert_allclose(s.normals, out / .6, atol=2e-3)
    assert closed(s.index)
    a, b, c = s.positions[s.index].transpose(1, 0, 2)
    assert (np.einsum("ij,ij->i", np.cross(b - a, c - a), s.normals[s.index[:, 0]]) > 0).all()

    g = s.geometry()
    np.testing.assert_array_equal(g.get_attribute("position").reshape(-1, 3), s.positions)
    np.testing.assert_array_equal(np.ravel(g.get_index()), s.index.ravel())
    tp.Mesh(g, tp.MeshStandardMaterial())


def test_what_a_solid_is_made_of_may_come_from_here_or_there():
    def pear(p):
        d = sdf.join(sdf.sphere(p, (0, 0, 0), .5), sdf.sphere(p, (0, .6, 0), .3), .25)
        return d + .01 * sdf.fbm(p * 6)

    s = sdf.mesh(pear, (-1, -1, -1), (1, 1.5, 1), .03)
    assert closed(s.index)
    assert np.abs(pear(s.positions)).max() < 1e-4


def test_mesh_of_a_torch_function():
    torch = pytest.importorskip("torch")
    s = sdf.mesh(lambda p: torch.as_tensor(p).norm(dim=1) - .5, (-1, -1, -1), (1, 1, 1), .1)
    np.testing.assert_allclose(np.linalg.norm(s.positions, axis=1), .5, atol=1e-5)


def test_mistakes_are_named():
    ball = lambda p: np.linalg.norm(p, axis=1) - .5  # noqa: E731
    box = (-1, -1, -1), (1, 1, 1)
    with pytest.raises(ValueError, match="distances for"):
        sdf.mesh(lambda p: ball(p)[:-1], *box, .1)
    with pytest.raises(ValueError, match="no surface"):
        sdf.mesh(ball, (2, 2, 2), (3, 3, 3), .1)
    with pytest.raises(ValueError, match="cell"):
        sdf.mesh(ball, *box, 0)
    with pytest.raises(ValueError):
        sdf.sphere(np.zeros((4, 2)), (0, 0, 0), 1)
    with pytest.raises(ZeroDivisionError):  # what the function raises comes through
        sdf.mesh(lambda p: 1 // 0, *box, .1)


def test_thin_geometry_leaves_out_what_is_flat():
    s = sdf.mesh(lambda p: sdf.box(p, (0, 0, 0), (.5, .5, .5), .1), (-1, -1, -1), (1, 1, 1), .05)
    thin = tp.thin_geometry(s.geometry(), off=.004)
    assert len(thin.get_index()) < len(s.geometry().get_index()) / 3


def test_thin_geometry_goes_further_without_normals():
    g = sdf.mesh(lambda p: .8 * (sdf.sphere(p, (0, 0, 0), 1) + .02 * sdf.noise(p * 16)), (-1.2,) * 3, (1.2,) * 3, .02).geometry()
    whole = len(g.get_index())
    held = len(tp.thin_geometry(g, off=.03).get_index())
    assert held < whole / 40
    assert g.delete_attribute("normal").get_attribute("normal") is None
    assert len(tp.thin_geometry(g, off=.03).get_index()) < .8 * held
