"""Curves, 2-D shapes, and the geometries built from them."""

import numpy as np
import pytest

import threepp as tp


# --- array forms of the point API ----------------------------------------------

def _rows(points):
    return np.array([[p.x, p.y] if isinstance(p, tp.Vector2) else [p.x, p.y, p.z] for p in points],
                    dtype=np.float32)


def test_catmullrom_from_array_matches_the_list_constructor():
    rows = np.array([[0, 0, 0], [1, 2, 0], [2, 0, 1], [3, 1, 1]], dtype=np.float32)
    from_list = tp.CatmullRomCurve3([tp.Vector3(*r) for r in rows])
    from_array = tp.CatmullRomCurve3.from_array(rows)
    assert isinstance(from_array, tp.Curve3)
    assert len(from_array.points) == 4
    assert from_array.get_length() == pytest.approx(from_list.get_length())
    u = np.linspace(0.0, 1.0, 9)
    np.testing.assert_allclose(from_array.get_points_at(u),
                               _rows([from_list.get_point_at(float(f)) for f in u]), atol=1e-5)


def test_spline_curve_from_array_matches_the_list_constructor():
    rows = np.array([[0, 0], [5, 5], [10, 0]], dtype=np.float32)
    from_list = tp.SplineCurve([tp.Vector2(*r) for r in rows])
    from_array = tp.SplineCurve.from_array(rows)
    assert isinstance(from_array, tp.Curve2)
    assert from_array.get_length() == pytest.approx(from_list.get_length())
    assert from_array.get_point(0.5).y == pytest.approx(5.0, abs=1e-4)


def test_from_array_rejects_the_wrong_shape():
    with pytest.raises(ValueError):
        tp.CatmullRomCurve3.from_array(np.zeros((4, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        tp.SplineCurve.from_array(np.zeros((4, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        tp.SplineCurve.from_array(np.zeros(6, dtype=np.float32))


def test_array_sampling_matches_the_list_forms():
    curve = tp.CatmullRomCurve3.from_array(np.array([[0, 0, 0], [5, 3, 0], [10, 0, 2]], dtype=np.float32))

    pts = curve.get_points_array(8)
    assert pts.shape == (9, 3) and pts.dtype == np.float32
    np.testing.assert_allclose(pts, _rows(curve.get_points(8)), atol=1e-6)

    spaced = curve.get_spaced_points_array(8)
    assert spaced.shape == (9, 3)
    np.testing.assert_allclose(spaced, _rows(curve.get_spaced_points(8)), atol=1e-6)

    # get_spaced_points is get_point_at on an even grid, so the vectorised form agrees.
    u = np.linspace(0.0, 1.0, 9)
    np.testing.assert_allclose(curve.get_points_at(u), spaced, atol=1e-6)

    tangents = curve.get_tangents_at(u)
    assert tangents.shape == (9, 3)
    np.testing.assert_allclose(tangents, _rows([curve.get_tangent_at(float(f)) for f in u]), atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(tangents, axis=1), 1.0, atol=1e-5)


def test_shape_from_points():
    shape = tp.Shape([tp.Vector2(0, 0), tp.Vector2(10, 0), tp.Vector2(10, 10), tp.Vector2(0, 10)])
    assert isinstance(shape, tp.Path)
    assert shape.holes == []
    outline, holes = shape.extract_points(4)
    assert len(outline) >= 4 and holes == []


def test_tube_geometry_from_a_line():
    curve = tp.LineCurve3(tp.Vector3(0, 0, 0), tp.Vector3(0, 0, 10))
    tube = tp.TubeGeometry(curve, tubular_segments=8, radius=2.0, radial_segments=6)
    assert isinstance(tube, tp.BufferGeometry)
    assert tube.radius == 2.0

    pos = tube.get_attribute("position")
    # A tube of radius 2 about the z axis.
    radii = np.hypot(pos[:, 0], pos[:, 1])
    assert radii.min() == pytest.approx(2.0, abs=1e-4)
    assert radii.max() == pytest.approx(2.0, abs=1e-4)
    assert pos[:, 2].min() == pytest.approx(0.0, abs=1e-4)
    assert pos[:, 2].max() == pytest.approx(10.0, abs=1e-4)


def test_extrude_geometry_accepts_a_list_of_shapes():
    a = tp.Shape([tp.Vector2(0, 0), tp.Vector2(1, 0), tp.Vector2(1, 1)])
    b = tp.Shape([tp.Vector2(5, 5), tp.Vector2(6, 5), tp.Vector2(6, 6)])
    one = tp.ExtrudeGeometry(a, bevel_enabled=False)
    two = tp.ExtrudeGeometry([a, b], bevel_enabled=False)
    assert len(two.get_attribute("position")) == 2 * len(one.get_attribute("position"))


def test_apply_matrix4_swaps_axes():
    """The colnav move: a volume authored in xy gets its time axis onto y."""
    prism = tp.ExtrudeGeometry(
        tp.Shape([tp.Vector2(0, 0), tp.Vector2(10, 0), tp.Vector2(10, 10), tp.Vector2(0, 10)]),
        depth=3.0, bevel_enabled=False)
    before = prism.get_attribute("position")
    assert before[:, 2].max() == pytest.approx(3.0)

    swap = tp.Matrix4()
    swap.set(1, 0, 0, 0,
             0, 0, 1, 0,
             0, 1, 0, 0,
             0, 0, 0, 1)
    prism.apply_matrix4(swap)

    after = prism.get_attribute("position")
    assert after[:, 1].max() == pytest.approx(3.0)
    assert after[:, 2].max() == pytest.approx(10.0)
