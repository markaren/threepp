"""Raycaster bindings: hits, misses, camera rays, recursion and instance ids."""

import threepp as tp


def _box():
    mesh = tp.Mesh(tp.BoxGeometry(), tp.MeshBasicMaterial())
    mesh.update_matrix_world()
    return mesh


def test_recursive_and_instance_id():
    group = tp.Group()
    child = _box()
    group.add(child)
    group.update_matrix_world()
    raycaster = tp.Raycaster(tp.Vector3(0, 0, 5), tp.Vector3(0, 0, -1))
    assert raycaster.intersect_objects([group], recursive=True)[0].object is child
    assert raycaster.intersect_objects([group], recursive=False) == []

    inst = tp.InstancedMesh(tp.BoxGeometry(), tp.MeshBasicMaterial(), 3)
    for i in range(3):
        inst.set_matrix_at(i, tp.Matrix4().make_translation(2.0 * i, 0, 0))
    inst.update_matrix_world()
    ray = tp.Raycaster(tp.Vector3(4, 0, 5), tp.Vector3(0, 0, -1))
    assert ray.intersect_object(inst)[0].instance_id == 2
