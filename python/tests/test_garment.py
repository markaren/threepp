"""tp.Garment and tp.GarmentSkin: cloth worn by a skinned character (extras/cloth/Garment.hpp).

What the solver promises is tested in C++ (tests/extras/Garment_test.cpp); here what Python adds: the
arrays and their checks, a Skeleton from a scene, and a geometry written in place.
"""
import numpy as np
import pytest

import threepp as tp

AROUND, ALONG, LONG = 16, 12, 0.5


def tube(radius):
    """A tube along x, its outer side counter-clockwise, on two bones that meet in its middle."""
    j, i = np.meshgrid(np.arange(ALONG + 1), np.arange(AROUND), indexing="ij")
    x, a = (LONG * j / ALONG).ravel(), (2 * np.pi * i / AROUND).ravel()
    normals = np.stack([0 * a, np.cos(a), np.sin(a)], 1)
    points = normals * radius + np.stack([x, 0 * x, 0 * x], 1)
    k = np.arange(ALONG * AROUND).reshape(ALONG, AROUND)
    a, b, c, d = k, np.roll(k, -1, 1), k + AROUND, np.roll(k, -1, 1) + AROUND
    triangles = np.concatenate([np.stack(t, -1).reshape(-1, 3) for t in ((a, b, c), (b, d, c))])
    far = np.clip((x - LONG / 2) / 0.1 + 0.5, 0, 1)
    bones = np.tile([0, 1, 0, 0], (len(x), 1))
    weights = np.stack([1 - far, far, 0 * far, 0 * far], 1)
    return points, normals, triangles, bones, weights


def sleeve(reach=0.05):
    points, _, triangles, bones, weights = tube(0.062)
    garment = tp.Garment(points, triangles)
    garment.set_skin(bones, weights)
    arm, _, faces, arm_bones, arm_weights = tube(0.05)
    garment.set_body(arm, faces, arm_bones, arm_weights)
    free = np.full(len(points), reach)
    free[:AROUND] = 0
    garment.set_reach(free)
    return garment


def still(bones=2):
    return np.repeat(np.eye(4)[None], bones, 0)


def test_the_sleeve_hangs_on_the_arm():
    garment = sleeve()
    points = tube(0.062)[0]
    assert garment.particle_count() == len(points)
    assert garment.indices.shape == (2 * ALONG * AROUND, 3)
    for _ in range(90):
        garment.step(1 / 60, still())
    x = garment.positions
    assert x.shape == points.shape and x.dtype == np.float32
    assert np.abs(x[:AROUND] - points[:AROUND]).max() < 1e-6  # no reach: sewn on
    off = np.linalg.norm(x - points, axis=1)
    assert 0.002 < off.max() < 0.055  # it came down, within its reach
    assert np.hypot(x[:, 1], x[:, 2]).min() > 0.05 * np.cos(np.pi / AROUND) - 1e-3  # and not into the arm
    assert np.allclose(np.linalg.norm(garment.normals, axis=1), 1, atol=1e-5)


def test_matrices_are_rows_first_and_a_skeleton_does_the_same():
    upper, lower = tp.Bone(), tp.Bone()
    upper.add(lower)
    lower.position.x = LONG / 2
    upper.update_matrix_world(True)
    skeleton = tp.Skeleton([upper, lower])
    inverses = [m.to_numpy() for m in skeleton.bone_inverses]
    a, b = sleeve(), sleeve()
    for k in range(30):
        upper.position.set(0.01 * k, 1, 2)
        upper.rotation.y = 0.02 * k
        lower.rotation.y = -0.03 * k
        upper.update_matrix_world(True)
        a.step(1 / 60, skeleton)
        b.step(1 / 60, np.stack([bone.matrix_world.to_numpy() @ inverse for bone, inverse in zip((upper, lower), inverses)]))
    assert np.abs(a.positions - b.positions).max() < 2e-3
    assert np.abs(a.positions.mean(0) - [0.29 + 0.2, 1, 2]).max() < 0.15  # where the bones took it


def test_a_drawn_mesh_is_written_in_place():
    garment = sleeve(0.0)
    points, normals, triangles, _, _ = tube(0.066)
    skin = tp.GarmentSkin(garment, points, normals)
    assert skin.vertex_count() == len(points)
    geometry = tp.BufferGeometry()
    geometry.set_attribute("position", np.zeros_like(points, np.float32))
    geometry.set_attribute("normal", np.zeros_like(points, np.float32))
    geometry.set_index(triangles.astype(np.uint32).ravel())

    pose = still()
    pose[:, :3, 3] = (3, 1, 0)
    garment.step(1 / 60, pose)
    skin.write(garment, geometry, shift=tp.Vector3(3, 0, 0))
    assert np.abs(geometry.get_attribute("position") - points - (0, 1, 0)).max() < 1e-5
    assert np.abs(geometry.get_attribute("normal") - normals).max() < 1e-3
    x, n = skin.arrays(garment)
    assert np.abs(x - points - (3, 1, 0)).max() < 1e-5 and n.shape == x.shape

    geometry.set_attribute("position", np.zeros((4, 3), np.float32))
    with pytest.raises(ValueError, match="one per vertex"):
        skin.write(garment, geometry)


def test_fitting_and_parameters():
    params = tp.Garment.Params()
    params.bend_stiffness = 5e-3
    points, _, triangles, _, _ = tube(0.062)
    garment = tp.Garment(points, triangles, params)
    assert garment.params.bend_stiffness == pytest.approx(5e-3)
    garment.params.thickness = 0.006
    assert garment.params.thickness == pytest.approx(0.006)
    garment.step(1 / 60, still(1))
    garment.wear_in(folds=1, take_in=0.1)
    garment.let_out(0.05)
    garment.set_layers(np.ones(len(points), np.int64))
    garment.set_regions(np.full(len(points), 0xFFFFFFFF))
    garment.reset()
    garment.step(1 / 60, still(1))
    assert np.isfinite(garment.positions).all()


def test_wrong_arrays_are_refused():
    garment = sleeve()
    points, _, triangles, bones, weights = tube(0.062)
    with pytest.raises(ValueError, match="same place"):
        tp.Garment(np.concatenate([points, points[:1]]), triangles)
    with pytest.raises(ValueError, match="out of range"):
        tp.Garment(points, [[0, 1, len(points)]])
    with pytest.raises(ValueError, match="negative"):
        tp.Garment(points, [[0, 1, -1]])
    with pytest.raises(ValueError, match=r"\(N, 4\)"):
        garment.set_skin(bones.T, weights.T)  # as many numbers, the wrong way round
    with pytest.raises(ValueError, match="four bones"):
        garment.set_skin(bones[:-1], weights[:-1])
    with pytest.raises(ValueError, match="32 bits"):
        garment.set_regions(np.full(len(points), -1))
    with pytest.raises(ValueError, match=r"\(B, 4, 4\)"):
        garment.step(1 / 60, np.eye(4))
    with pytest.raises(ValueError, match="missing"):
        garment.step(1 / 60, still(1))
    with pytest.raises(ValueError, match="not finite"):
        garment.step(1 / 60, still() * np.nan)
