"""Lists of structs that can be assigned: what is read is a copy.

A list read through pybind11's def_readwrite holds references into the C++ vector. They take on the values of
the next list that is assigned, or point at freed memory when that one does not fit in the vector.
The lists of threepp.extras.industrial are tested in test_industrial.py.
"""
import pytest

import threepp as tp


def _massif(value):
    massif = tp.Massif()
    massif.height = value
    return massif


def _spray():
    config = tp.ParticleField.Config()
    config.capacity = 64
    field = tp.ParticleField.create(config)
    return field, field.spray


def _source(value):
    source = tp.ParticleField.Spray.Source()
    source.rate = value
    return source


def _ahead(value):
    return tp.HumanoidAnimator.Motion.Ahead(value, tp.Vector3(), 0)


# What has the list (with what keeps it alive), the list's name, a struct for a number, and where the number is.
@pytest.mark.parametrize("make, name, item, field", [
    (lambda: tp.CatmullRomCurve3([tp.Vector3(), tp.Vector3(1, 0, 0)]), "points", lambda v: tp.Vector3(v, 0, 0), "x"),
    (lambda: tp.SplineCurve([tp.Vector2(), tp.Vector2(1, 0)]), "points", lambda v: tp.Vector2(v, 0), "x"),
    (tp.MountainBackdropOptions, "massifs", _massif, "height"),
    (_spray, "sources", _source, "rate"),
    (lambda: tp.HumanoidAnimator.Motion(tp.Vector3()), "ahead", _ahead, "time"),
], ids=["CatmullRomCurve3.points", "SplineCurve.points", "MountainBackdropOptions.massifs", "Spray.sources", "Motion.ahead"])
def test_a_list_that_was_read_is_a_copy(make, name, item, field):
    made = make()
    owner = made[-1] if isinstance(made, tuple) else made

    def values(items):
        return [getattr(each, field) for each in items]

    setattr(owner, name, [item(1), item(2)])
    kept = getattr(owner, name)
    setattr(owner, name, [item(7), item(8)])  # as many, so that they take the place of the first ones
    assert values(kept) == [1, 2]

    setattr(kept[0], field, 5)
    assert values(getattr(owner, name)) == [7, 8]

    setattr(owner, name, kept + [item(3)])  # more than there was room for
    assert values(getattr(owner, name)) == [5, 2, 3]
    assert values(kept) == [5, 2]

    getattr(owner, name).clear()
    assert values(getattr(owner, name)) == [5, 2, 3]
