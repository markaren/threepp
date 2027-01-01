"""tp.Hair: strands given as arrays, carried by a skeleton, solved without a renderer."""
import numpy as np
import pytest

import threepp as tp


def tuft(n=300, k=8):
    rng = np.random.default_rng(1)
    v = np.zeros((n, k, 3), np.float32)
    v[..., 0], v[..., 2] = rng.uniform(-0.05, 0.05, (2, n, 1))
    v[..., 1] = -np.linspace(0, 0.2, k)
    return v


def test_follows_its_bone_and_swings():
    v = tuft()
    bone = tp.Bone()
    bone.update_matrix_world(True)
    j, w = np.zeros((*v.shape[:2], 4), np.uint16), np.zeros((*v.shape[:2], 4), np.float32)
    w[..., 0] = 1
    hair = tp.Hair(v, radii=np.full(len(v), 5e-5, np.float32), skin_index=j, skin_weight=w)
    hair.bind(tp.Skeleton([bone]))
    hair.breeze = 0.0
    assert (hair.strand_count, hair.point_count, hair.ball_count) == (300, 8, 0)
    assert hair.reach == pytest.approx(0.03)

    camera = tp.PerspectiveCamera(30, 1, 0.01, 10)
    camera.position.z = 0.5
    camera.update_matrix_world(True)

    def frame():
        bone.update_matrix_world(True)
        hair.step(1 / 60)
        hair.solve(camera, 20000)
        p = np.asarray(hair.geometry.get_attribute("position")).reshape(300, 8, 2, 3).mean(2)
        return p - [bone.position.x, 0, 0]

    rest = frame()
    bone.position.x = 0.02
    swung = frame()
    assert np.allclose(rest[:, 0], swung[:, 0], atol=1e-5)
    assert (rest[:, -1, 0] - swung[:, -1, 0]).min() > 1e-3
    assert hair.drawn_count == 300


def test_says_which_array_does_not_fit():
    v = tuft(10)
    with pytest.raises(ValueError, match="radii"):
        tp.Hair(v, radii=np.ones(9, np.float32))
    with pytest.raises(ValueError, match="positions"):
        tp.Hair(v.reshape(-1, 3))
