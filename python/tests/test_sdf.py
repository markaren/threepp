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


def test_the_grid_can_be_finer_in_a_box():
    ball = lambda p: np.linalg.norm(p, axis=1) - .6  # noqa: E731
    box = (-1, -1, -1), (1, 1, 1)
    even = sdf.mesh(ball, *box, .1)
    s = sdf.mesh(ball, *box, .1, finer=[((.2, -1, -1), tp.Vector3(1, 1, 1), .03)])
    assert closed(s.index)
    np.testing.assert_allclose(np.linalg.norm(s.positions, axis=1), .6, atol=1e-5)
    # A quarter of the cell: sixteen times the triangles on that side, and as many as before on the other.
    count = lambda s, side: np.sum(side * s.positions[s.index].mean(1)[:, 0] > .35)  # noqa: E731
    assert count(s, 1) > 12 * count(even, 1)
    assert count(s, -1) == count(even, -1)
    with pytest.raises(ValueError):
        sdf.mesh(ball, *box, .1, finer=[((0, 0, 0), (1, 1, 1), 0)])


def test_normals_with_a_step_for_each_point():
    # Waves of a tenth on a plain: close by one sees them, and from far off only the plain.
    waves = lambda p: p[:, 1] - .01 * np.sin(20 * np.pi * p[:, 0])  # noqa: E731
    n = sdf.normals(waves, [[0, 0, 0], [0, 0, 0]], np.float32([.001, .1]))
    np.testing.assert_array_equal(n, np.concatenate([sdf.normals(waves, [[0, 0, 0]], s) for s in (.001, .1)]))
    assert n[0, 1] < .9 and n[1, 1] > .99
    with pytest.raises(ValueError):
        sdf.normals(waves, [[0, 0, 0]], np.float32([.1, .1]))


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


# ---- parts that have names

def body(p):
    return sdf.capsule(p, (0, 0, -.5), (0, 0, .5), .3)


def ear(p):
    return sdf.capsule(p, (.15, .2, .5), (.25, .8, .5), .06)


@pytest.fixture
def hare():
    parts = sdf.Parts()
    parts.join("body", body, (-.3, -.3, -.8), (.3, .3, .8))
    parts.join("ear", ear, (.05, .1, .4), (.35, .9, .6), blend=.1)
    parts["ear"] = sdf.Part(mirrored=True, cell=.02, detail=3)
    return parts


ROOM = (-1, -1, -1.2), (1, 1.2, 1.2)


def test_parts_are_one_solid(hare, points):
    mirrored = points * np.float32([-1, 1, 1])
    whole = sdf.join(sdf.join(body(points), ear(points), .1), ear(mirrored), .1)
    d = hare(points)
    assert d.dtype == np.float32 and d.shape == (len(points),)
    near = np.abs(whole) < .05
    np.testing.assert_allclose(d[near], whole[near], atol=1e-3)
    np.testing.assert_array_equal(d < 0, whole < 0)

    s = sdf.mesh(hare, *ROOM, .08)
    assert closed(s.index)
    a, b, c = s.positions[s.index].transpose(1, 0, 2)
    long = np.linalg.norm(b - a, axis=1)
    high = a[:, 1] > .5
    assert np.median(long[high]) < .5 * np.median(long[a[:, 2] < 0])  # the ears have a grid of their own
    # And it is a function like any other.
    again = sdf.mesh(lambda p: hare(p), *ROOM, .08)
    assert closed(again.index) and len(again.index) < len(s.index)


def test_a_part_is_known_on_the_skin(hare):
    skin = sdf.mesh(hare, *ROOM, .08).geometry()
    p = np.asarray(skin.get_attribute("position"))
    of_ear, of_body = hare.share("ear", skin), hare.share("body", skin)
    np.testing.assert_allclose(of_ear + of_body, 1, atol=1e-5)
    np.testing.assert_array_equal(of_ear, hare.share("ear", p))
    assert of_ear[p[:, 1] > .5].min() == 1 and of_ear[p[:, 2] < 0].max() == 0
    assert ((0 < of_ear) & (of_ear < 1)).any()  # the one goes over into the other
    np.testing.assert_array_equal(hare.detail(skin), np.where(of_ear > .5, 3, 1))

    hare.mark("nose", lambda p: sdf.sphere(p, (0, 0, .8), .2))
    np.testing.assert_array_equal(hare.share("nose", [[0, 0, .8], [0, 0, -.8]]), [1, 0])
    hare.cut("mouth", lambda p: sdf.sphere(p, (0, -.1, .8), .1), (-.1, -.2, .7), (.1, 0, .9))
    np.testing.assert_allclose(hare([[0, -.1, .8]]), .1, atol=1e-5)


def test_what_is_known_of_a_part_can_be_read_and_changed(hare):
    assert hare.names == ["body", "ear"] and "ear" in hare and "tail" not in hare
    one = hare["ear"]
    assert (one.mirrored, one.bones, one.soft, one.cell, one.detail) == (True, (), 1, pytest.approx(.02), 3)
    assert one.give < 0
    one.detail = 2
    one.bones = ["left", 1]
    for i in range(50):
        hare[str(i)]  # there are more now, and it is the same
    one.soft = .5
    assert (hare["ear"].detail, hare["ear"].bones, hare["ear"].soft) == (2, ("left", 1), .5)


def test_mistakes_with_parts_are_named(hare):
    with pytest.raises(ValueError, match="tail.*body, ear"):
        hare.share("tail", [[0, 0, 0]])
    with pytest.raises(ValueError, match="low to high"):
        hare.join("tail", ear, (0, 0, 0))
    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        hare([0, 0, 0])
    hare["eer"].cell = .01
    with pytest.raises(ValueError, match="no shape is of 'eer'"):
        sdf.mesh(hare, *ROOM, .08)

    for wrong, error, says in ((lambda p: np.zeros(3), ValueError, "'nose'.*gave 3 distances"), (lambda p: 1 // 0, ZeroDivisionError, None)):
        parts = sdf.Parts()
        parts.join("nose", wrong)
        with pytest.raises(error, match=says):
            sdf.mesh(parts, *ROOM, .1)


def test_thin_geometry_leaves_more_where_there_is_more_detail():
    g = sdf.mesh(lambda p: sdf.sphere(p, (0, 0, 0), 1), (-1.2,) * 3, (1.2,) * 3, .02).geometry()
    x = np.asarray(g.get_attribute("position"))[:, 0]
    thin = tp.thin_geometry(g, off=.02, detail=np.where(x > 0, 4, 1))
    at = np.asarray(thin.get_attribute("position"))[np.asarray(thin.get_index()).reshape(-1, 3)].mean(1)[:, 0]
    assert np.sum(at > .1) > 2.5 * np.sum(at < -.1)
    for wrong in (np.ones(3), np.zeros(len(x)), np.ones((len(x), 1)), []):
        with pytest.raises(ValueError):
            tp.thin_geometry(g, off=.02, detail=wrong)
