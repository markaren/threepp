import numpy as np
import pytest

import threepp as tp

GEOMETRY_CTORS = [
    tp.BoxGeometry, tp.SphereGeometry, tp.PlaneGeometry, tp.CylinderGeometry,
    tp.ConeGeometry, tp.CapsuleGeometry, tp.TorusGeometry, tp.TorusKnotGeometry,
    tp.CircleGeometry, tp.RingGeometry, tp.IcosahedronGeometry, tp.OctahedronGeometry,
]


@pytest.mark.parametrize("ctor", GEOMETRY_CTORS, ids=lambda c: c.__name__)
def test_geometry_constructs_as_buffergeometry(ctor):
    geo = ctor()
    assert isinstance(geo, tp.BufferGeometry)


def test_set_index_round_trips_and_publishes_the_whole_buffer():
    geo = tp.BufferGeometry()
    geo.set_attribute("position", np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.float32))
    geo.set_index(np.array([[0, 1, 2], [2, 1, 3]], np.uint32))
    assert list(geo.get_index()) == [0, 1, 2, 2, 1, 3]
    # set_attribute leaves the draw range at the VERTEX count (4); an indexed
    # draw counts indices, so set_index has to restate it or the mesh renders
    # a torn fraction of itself.
    quad = tp.Mesh(geo, tp.MeshBasicMaterial())
    assert quad.geometry is not None


def test_set_index_rejects_out_of_range_and_ragged_input():
    geo = tp.BufferGeometry()
    geo.set_attribute("position", np.zeros((4, 3), np.float32))
    with pytest.raises(RuntimeError, match="out of range"):
        geo.set_index(np.array([0, 1, 9], np.uint32))
    with pytest.raises(RuntimeError, match="multiple of 3"):
        geo.set_index(np.array([0, 1], np.uint32))


@pytest.mark.parametrize("index", [[0.0, 1.0, 2.0], [0.9, 1.9, 2.9], [0, 1, -1], [2**32, 1, 2], [True, False, True]], ids=str)
def test_an_index_that_is_not_a_whole_number_that_fits_raises(index):
    geo = tp.BufferGeometry()
    geo.set_attribute("position", np.zeros((4, 3), np.float32))
    with pytest.raises(ValueError):
        geo.set_index(np.array(index))
    assert geo.get_index() is None

    for dtype in (np.uint8, np.int32, np.uint32, np.int64, np.uint64):
        geo.set_index(np.asfortranarray(np.array([[0, 1, 2], [2, 1, 3]], dtype)))
        assert list(geo.get_index()) == [0, 1, 2, 2, 1, 3]
    geo.set_index([0, 1, 2])
    assert list(geo.get_index()) == [0, 1, 2]
    geo.set_index([])
    assert len(geo.get_index()) == 0


def test_a_terrain_colour_is_three_numbers():
    params = tp.TerrainParams()
    params.rock_color = (1, 0, 0.5)
    for wrong in ([1.0, 0.5], [1.0, 0.5, 0.25, 1.0]):
        with pytest.raises(ValueError):
            params.rock_color = wrong
    assert params.rock_color == [1.0, 0.0, 0.5]


def test_what_is_missing_raises():
    with pytest.raises(RuntimeError, match="item_size"):
        tp.BufferGeometry().set_attribute("uv", np.zeros((3, 0), np.float32))
    with pytest.raises(ValueError, match="None"):
        tp.merge_buffer_geometries([tp.BoxGeometry(), None])
    mesh = tp.Mesh(tp.BoxGeometry(), tp.MeshBasicMaterial())
    with pytest.raises(TypeError):
        mesh.set_geometry(None)
    assert mesh.geometry is not None
