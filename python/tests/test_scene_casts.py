"""Object3D's own fields, from Python, on every subclass: they reach the right part of
the object, and they cost the same whatever the class.

pybind11 would find the Object3D inside a subclass instance by trying Object3D's
registered subclasses one by one (it has to adjust the pointer: Mesh, Points and Line
derive from it virtually, the sensors from Object3D and Sensor, PositionalAudio from
Audio and Object3D). python/src/scene_caster.hpp walks up from the instance's own
class instead.
"""
import timeit

import pytest

import threepp as tp

LONG = "a_name_long_enough_to_force_a_heap_allocation_xxxxxxxxxxxx"


def _mesh_args():
    return tp.BoxGeometry(), tp.MeshStandardMaterial()


class _Lamp(tp.SpotLight):  # a Python class over a bound one
    pass


class _Prop(tp.InstancedMesh):  # and one below the virtual base
    pass


CLASSES = {
    "Object3D": lambda: tp.Object3D(),
    "Group": lambda: tp.Group(),
    "Scene": lambda: tp.Scene(),
    "Bone": lambda: tp.Bone(),
    "Sprite": lambda: tp.Sprite(),
    "Mesh": lambda: tp.Mesh(*_mesh_args()),
    "InstancedMesh": lambda: tp.InstancedMesh(*_mesh_args(), 4),
    "SkinnedMesh": lambda: tp.SkinnedMesh(*_mesh_args()),
    "Sky": lambda: tp.Sky(),
    "Points": lambda: tp.Points(),
    "Line": lambda: tp.Line(tp.BufferGeometry(), tp.LineBasicMaterial()),
    "LineSegments": lambda: tp.LineSegments(tp.BufferGeometry(), tp.LineBasicMaterial()),
    "AxesHelper": lambda: tp.AxesHelper(1.0),
    "ArrowHelper": lambda: tp.ArrowHelper(),
    "PerspectiveCamera": lambda: tp.PerspectiveCamera(),
    "OrthographicCamera": lambda: tp.OrthographicCamera(-1, 1, 1, -1, 0.1, 10),
    "AmbientLight": lambda: tp.AmbientLight(),
    "DirectionalLight": lambda: tp.DirectionalLight(),
    "HemisphereLight": lambda: tp.HemisphereLight(),
    "PointLight": lambda: tp.PointLight(),
    "RectAreaLight": lambda: tp.RectAreaLight(),
    "SpotLight": lambda: tp.SpotLight(),
    "Python SpotLight": _Lamp,
    "Python InstancedMesh": lambda: _Prop(*_mesh_args(), 4),
}

# Vision sensors: an Object3D and a Sensor at once. Which ones exist depends on the build.
SENSORS = {
    name: make
    for name, make in {
        "DepthSensor": lambda: tp.DepthSensor(60.0, 8, 8),
        "PathTracedLidarSensor": lambda: tp.PathTracedLidarSensor(8, 2, 10.0),
        "SonarSensor": lambda: tp.SonarSensor(tp.SonarModel()),
        "ImagingSonar": lambda: tp.ImagingSonar(),
        "MarineRadar": lambda: tp.MarineRadar(),
    }.items()
    if hasattr(tp, name)
}
CLASSES.update(SENSORS)


def _check_object3d_properties(o):
    # Object3D's own descriptors load `self` as an Object3D, whatever the class rebinds.
    base = tp.Object3D
    base.name.__set__(o, LONG)
    base.visible.__set__(o, False)
    base.render_order.__set__(o, 7)
    base.position.__get__(o).set(1, 2, 3)
    assert o.name == LONG
    assert o.visible is False
    assert o.render_order == 7
    assert (o.position.x, o.position.y, o.position.z) == (1, 2, 3)
    o.name = "own"
    assert base.name.__get__(o) == "own"
    # An Object3D method on the subclass, and the tree handing the same object back.
    parent = tp.Object3D()
    parent.add(o)
    assert parent.get_object_by_name("own") is o
    base.remove_from_parent(o)
    assert len(parent.children) == 0


@pytest.mark.parametrize("name", list(CLASSES))
def test_object3d_properties_reach_the_object(name):
    for _ in range(20):  # a wrong pointer corrupts the heap, not always at once
        _check_object3d_properties(CLASSES[name]())


@pytest.mark.skipif(not getattr(tp, "HAS_AUDIO", False), reason="built without audio")
def test_object3d_properties_reach_positional_audio(tmp_path):
    # Audio comes first in its layout, so its Object3D sits at an offset without any
    # virtual base: reinterpreting the pointer would write into the Audio part.
    wav = tmp_path / "tone.wav"
    tp.write_wav(str(wav), [0.0] * 441)
    try:
        listener = tp.AudioListener()
        sound = tp.PositionalAudio(listener, str(wav))
    except RuntimeError as e:
        pytest.skip(f"no audio device: {e}")
    _check_object3d_properties(sound)
    _check_object3d_properties(listener)
    sound.set_volume(0.5)  # the Audio half still answers
    assert sound.is_playing is False


@pytest.mark.parametrize("name", list(SENSORS))
def test_a_vision_sensor_is_still_both(name):
    s = SENSORS[name]()
    assert isinstance(s, tp.Object3D)
    assert isinstance(s, tp.Sensor)
    s.rate_hz = 5.0
    s.visible = False
    assert s.rate_hz == 5.0
    assert s.visible is False
    assert tp.Sensor.rate_hz.__get__(s) == 5.0


def test_an_object3d_field_costs_the_same_on_every_class():
    # A guard on the order of magnitude: searching the subclasses cost 7 (Group) to
    # over 100 (a sensor) times what the same write costs on a plain Object3D.
    def cost(o):
        return min(timeit.repeat("o.visible = True", globals={"o": o}, number=2000, repeat=20))

    plain = cost(tp.Object3D())
    ratios = {name: round(cost(make()) / plain, 2) for name, make in CLASSES.items()}
    assert max(ratios.values()) < 4.0, ratios
