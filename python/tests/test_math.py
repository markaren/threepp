import math

import numpy as np
import pytest

import threepp as tp


def test_matrix4_to_numpy_row_major():
    m = tp.Matrix4()
    m.make_translation(1, 2, 3)
    a = m.to_numpy()
    assert a.shape == (4, 4)
    # standard math layout: translation in the last column, [0,0,0,1] bottom row
    assert np.allclose(a[:3, 3], [1, 2, 3])
    assert np.allclose(a[3, :], [0, 0, 0, 1])


def test_vector3_operators():
    assert tp.Vector3(1, 0, 0) + tp.Vector3(0, 1, 0) == tp.Vector3(1, 1, 0)
    assert tp.Vector3(2, 2, 2) - tp.Vector3(1, 1, 1) == tp.Vector3(1, 1, 1)
    assert tp.Vector3(1, 2, 3) * 2 == tp.Vector3(2, 4, 6)
    assert tp.Vector3(1, 0, 0).dot(tp.Vector3(0, 1, 0)) == 0


def test_color_constructors():
    assert tp.Color(0xFF8000).r == 1.0
    assert tp.Color(0xFF8000).b == 0.0
    c = tp.Color(0.5, 0.25, 0.125)
    assert (c.r, c.g, c.b) == (0.5, 0.25, 0.125)
    assert tp.Color("#00ff00").get_hex() == 0x00FF00
    assert tp.Color("blue").get_hex() == 0x0000FF  # a name threepp knows


def test_quaternion_floatview_properties():
    q = tp.Quaternion()
    assert (q.x, q.y, q.z, q.w) == (0, 0, 0, 1)
    q.set_from_axis_angle(tp.Vector3(0, 1, 0), math.pi / 2)
    assert abs(q.y) > 0.6  # ~sin(pi/4)
    q.x = 0.5
    assert q.x == 0.5  # float_view assignment round-trips


def test_euler_floatview_and_order():
    e = tp.Euler(0.1, 0.2, 0.3)
    assert abs(e.x - 0.1) < 1e-6 and abs(e.z - 0.3) < 1e-6
    e.y = 1.0
    assert abs(e.y - 1.0) < 1e-6
    assert e.order == tp.RotationOrder.XYZ


@pytest.mark.parametrize("make, change", [
    (lambda: tp.Vector4(1, 2, 3, 4), lambda v: v.set(1, 2, 3, 5)),
    (lambda: tp.Quaternion(0, 1, 0, 0), lambda q: q.set(0, 1, 0, 0.5)),
    (lambda: tp.Euler(1, 2, 3), lambda e: setattr(e, "order", tp.RotationOrder.ZYX)),
    (lambda: tp.Matrix4(), lambda m: m.set_position(1, 0, 0)),
    (lambda: tp.Box3(tp.Vector3(0, 0, 0), tp.Vector3(1, 1, 1)), lambda b: b.max().set(2, 2, 2)),
], ids=["Vector4", "Quaternion", "Euler", "Matrix4", "Box3"])
def test_values_compare_by_value(make, change):
    assert tp.Matrix3() == tp.Matrix3()
    a, b = make(), make()
    assert a == b and not a != b
    assert a != None  # noqa: E711
    change(b)
    assert a != b
