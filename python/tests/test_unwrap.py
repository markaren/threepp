"""threepp.unwrap: any surface laid out flat, and what a texture baked onto it gives back."""
import numpy as np
import pytest

import threepp as tp


def corners(g):
    """position and uv of every triangle's corners."""
    index = np.asarray(g.get_index()).reshape(-1, 3)
    return np.asarray(g.get_attribute("position"))[index], np.asarray(g.get_attribute("uv"))[index]


def signed(uv):
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def test_a_shape_made_of_distances_gets_a_uv():
    sdf = tp.sdf
    shape = sdf.mesh(lambda p: sdf.join(sdf.sphere(p, (0, 0, 0), .6), sdf.capsule(p, (0, 0, 0), (.9, .5, 0), .2), .15),
                     (-1, -1, -1), (1.3, 1, 1), .04)
    flat = tp.unwrap(shape.geometry(), size=1024)
    p, uv = corners(flat.geometry)
    assert 1 <= flat.count <= 5
    assert len(flat.pieces) == len(p) and set(flat.pieces) == set(range(flat.count))
    assert uv.min() >= 0 and uv.max() <= 1
    assert signed(uv).min() > -1e-9  # none is mirrored; those with no area to speak of are a line
    assert flat.used == pytest.approx(signed(uv).sum() / 2, rel=1e-3) and flat.used > .3
    old = np.asarray(shape.geometry().get_attribute("position"))
    np.testing.assert_array_equal(np.asarray(flat.geometry.get_attribute("position")), old[flat.vertices])
    # A length on the sheet is `density` texels for each unit of it on the surface, or close to it.
    a, b = (np.linalg.norm(x[:, 1] - x[:, 0], axis=1) for x in (p, uv))
    assert np.median(b * 1024 / a) == pytest.approx(flat.density, rel=.1)


def test_seams_run_between_parts():
    plane = tp.PlaneGeometry(1, 1, 6, 6)
    parts = np.arange(72) // 24
    flat = tp.unwrap(plane, size=256, parts=parts)
    assert flat.count == 3
    assert all(len(set(flat.pieces[parts == k])) == 1 for k in range(3))
    assert tp.unwrap(plane, size=256).count == 1


def test_some_of_it_gets_more_texels():
    plane = tp.PlaneGeometry(1, 1, 20, 20)
    x = np.asarray(plane.get_attribute("position"))[:, 0]
    flat = tp.unwrap(plane, size=512, detail=np.where(x > .01, 2, 1))
    p, uv = corners(flat.geometry)
    long = np.sqrt(np.abs(signed(uv)) / np.abs(signed(p[:, :, :2]))) * 512
    at = p[:, :, 0].mean(1)
    np.testing.assert_allclose(long[at < -.06], flat.density, rtol=.02)
    np.testing.assert_allclose(long[at > .06], 2 * flat.density, rtol=.02)


def test_what_makes_no_sense_is_refused():
    plane = tp.PlaneGeometry(1, 1)
    for wrong in (dict(stretch=1), dict(size=4), dict(margin=-1), dict(parts=[1, 2, 3]), dict(parts=[[1, 2]]),
                  dict(detail=[1, 1]), dict(detail=[1, 1, 0, 1]), dict(detail=[]), dict(detail=[[1], [1], [1], [1]])):
        with pytest.raises(ValueError):
            tp.unwrap(plane, **wrong)
