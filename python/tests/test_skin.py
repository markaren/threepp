"""threepp.skin_weights: which bones a surface follows, so that a sculpted figure can bend."""
import numpy as np
import pytest

import threepp as tp

sdf = tp.sdf


def skeleton_of(joints):
    """joints: for each bone the one it hangs on and where it starts."""
    bones = {}
    for name, (on, at) in joints.items():
        bone = bones[name] = tp.Bone()
        bone.name = name
        bone.position.set(*(np.subtract(at, joints[on][1]) if on else at))
        if on:
            bones[on].add(bone)
    for name, (on, _) in joints.items():
        if not on:
            bones[name].update_matrix_world(True)
    return tp.Skeleton(list(bones.values()))


def places(geometry):
    return np.asarray(geometry.get_attribute("position"))


def bent(geometry, skeleton):
    """Where a skinned mesh draws the vertices."""
    p = np.c_[places(geometry), np.ones(len(places(geometry)))]
    bones = np.stack([b.matrix_world.to_numpy() @ i.to_numpy() for b, i in zip(skeleton.bones, skeleton.bone_inverses)])
    index, weight = (np.asarray(geometry.get_attribute(n)) for n in ("skinIndex", "skinWeight"))
    return np.einsum("vk,vkij,vj->vi", weight, bones[index.astype(int)], p)[:, :3]


@pytest.fixture
def limb():
    """A round limb from y = 0 to 4."""
    return sdf.mesh(lambda p: sdf.capsule(p, (0, 0, 0), (0, 4, 0), .2), (-1, -1, -1), (1, 5, 1), .03).geometry()


@pytest.fixture
def leg():
    return skeleton_of(dict(thigh=(None, (0, 0, 0)), shin=("thigh", (0, 2, 0))))


def test_one_bone_goes_over_into_the_next(limb, leg):
    w = tp.skin_weights(limb, leg)
    y = places(limb)[:, 1] - 2
    assert w.shape == (len(y), 2) and w.dtype == np.float32 and w.min() >= 0
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-5)
    for soft in (1, 2):
        next_ = .5 * np.exp(-np.abs(y) / (.7 * soft * .2))
        some = np.abs(y) < 1.2
        np.testing.assert_allclose(tp.skin_weights(limb, leg, soft=soft)[some, 1], np.where(y < 0, next_, 1 - next_)[some], atol=.03)


def test_bones_go_by_name_or_number(limb):
    three = skeleton_of(dict(thigh=(None, (0, 0, 0)), knee=("thigh", (0, 1, 0)), shin=("knee", (0, 2, 0))))
    end = (0, 3, 0)
    w = tp.skin_weights(limb, three, ends={"shin": end}, leave_out=["knee"])
    np.testing.assert_array_equal(w, tp.skin_weights(limb, three, ends={2: end}, leave_out=[1]))
    assert w[:, 1].max() == 0 and w[places(limb)[:, 1] < 1.3, 0].min() > .98
    with pytest.raises(ValueError, match="no bone called ankle"):
        tp.skin_weights(limb, three, ends={"ankle": end})
    with pytest.raises(ValueError):
        tp.skin_weights(limb, three, leave_out=[3])


def test_the_caller_can_say_which_bones_hold_what(limb, leg):
    y = places(limb)[:, 1]
    allow = np.c_[y < 3, y >= 3]
    w = tp.skin_weights(limb, leg, allow=allow)
    assert w[y < 2.4, 0].min() > .95 and w[y > 3.6, 1].min() > .95
    np.testing.assert_array_equal(w, tp.skin_weights(limb, leg, allow=allow.astype(int)))
    with pytest.raises(ValueError, match="allow"):
        tp.skin_weights(limb, leg, allow=allow[1:])


def test_the_four_strongest_make_it_bend(limb, leg):
    p = places(limb).copy()
    w = tp.skin_weights(limb, leg)
    tp.set_skin_weights(limb, w)
    np.testing.assert_allclose(tp.get_skin_weights(limb, 2), w, atol=1e-6)
    figure = tp.SkinnedMesh(limb, tp.MeshBasicMaterial())
    figure.add(leg.bones[0])
    figure.bind(leg, tp.Matrix4())
    leg.bones[1].rotation.z = -np.pi / 2
    figure.update_matrix_world(True)
    now, far = bent(limb, leg), np.abs(p[:, 1] - 2) > 1.2
    np.testing.assert_allclose(now[far], np.where(p[:, 1:2] < 2, p, np.c_[p[:, 1] - 2, 2 - p[:, 0], p[:, 2]])[far], atol=.01)

    # What one makes of them counts, and of many bones the four strongest are kept.
    six = np.tile(np.float32([.05, .5, 0, .1, .2, .15]), (len(w), 1))
    six[0] = 0, 0, 0, 0, 0, 3
    tp.set_skin_weights(limb, six)
    back = tp.get_skin_weights(limb, 6)
    np.testing.assert_allclose(back[1], np.array([0, .45, 0, .05, .15, .1]) / .75, atol=1e-6)
    np.testing.assert_array_equal(back[0], [0, 0, 0, 0, 0, 1])
    for wrong in (six[1:], six[0], six * 0):
        with pytest.raises(ValueError):
            tp.set_skin_weights(limb, wrong)
    with pytest.raises(ValueError):
        tp.get_skin_weights(limb, 5)


def test_clothes_and_hair_go_along(limb, leg):
    hose = tp.CylinderGeometry(.22, .22, 3, 24, 60, True)
    hose.translate(0, 2, 0)
    with pytest.raises(ValueError, match="skinIndex"):
        tp.carry_weights(limb, hose)
    tp.set_skin_weights(limb, tp.skin_weights(limb, leg))
    tp.carry_weights(limb, hose)
    y = places(hose)[:, 1] - 2
    next_ = .5 * np.exp(-np.abs(y) / .14)
    np.testing.assert_allclose(tp.get_skin_weights(hose, 2)[:, 1], np.where(y < 0, next_, 1 - next_), atol=.06)

    hair = tp.CylinderGeometry(.01, .01, 3, 6, 20, True)
    root = np.tile(np.float32([.2, 2.1, 0]), (len(places(hair)), 1))
    tp.carry_weights(limb, hair, from_points=root)
    w = tp.get_skin_weights(hair, 2)
    assert (w == w[0]).all() and w[0, 1] == pytest.approx(1 - .5 * np.exp(-.1 / .14), abs=.03)
    with pytest.raises(ValueError):
        tp.carry_weights(limb, hair, from_points=root[1:])

    # Out of reach there is only the rest of it to go by.
    wide = tp.CylinderGeometry(.21, 1.2, 3, 24, 40, True)
    wide.translate(0, 2, 0)
    tp.carry_weights(limb, wide, reach=.1)
    assert tp.get_skin_weights(wide, 2)[:, 1].min() > .99


def test_each_part_is_held_by_its_own_bones():
    # Two legs so close together that by the shape alone the one would go along with the other.
    legs = skeleton_of(dict(root=(None, (0, 3, 0)), left=("root", (.25, 2, 0)), right=("root", (-.25, 2, 0))))
    trunk = lambda p: sdf.capsule(p, (0, 2.4, 0), (0, 4, 0), .5)  # noqa: E731
    leg = lambda p: sdf.capsule(p, (.25, 0, 0), (.25, 2.2, 0), .22)  # noqa: E731
    parts = sdf.Parts()
    parts.join("trunk", trunk)
    parts.join("leg", leg, (0, -.3, -.3), (.6, 2.5, .3), blend=.05)
    parts["trunk"].bones = ["root"]
    parts["leg"] = sdf.Part(mirrored=True, bones=["left", 2], give=.2)
    skin = sdf.mesh(parts, (-1, -1, -1), (1, 5, 1), .05).geometry()
    p = places(skin)

    w = tp.skin_weights(skin, legs, parts=parts)
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-5)
    low = p[:, 1] < 1.2
    np.testing.assert_allclose(w[low], np.c_[0 * p[low, 0], p[low, 0] > 0, p[low, 0] < 0], atol=.01)
    of_trunk = parts.share("trunk", skin)
    np.testing.assert_allclose(w[:, 0], of_trunk, atol=1e-5)
    assert of_trunk[p[:, 1] > 3].min() == 1

    parts["leg"].bones = ["left", "rihgt"]
    with pytest.raises(ValueError, match="no bone called rihgt"):
        tp.skin_weights(skin, legs, parts=parts)
    parts["leg"].bones = parts["trunk"].bones = []
    with pytest.raises(ValueError, match="none of the parts has any bones"):
        tp.skin_weights(skin, legs, parts=parts)
    parts["trunk"].bones = ["root"]
    with pytest.raises(ValueError):
        tp.skin_weights(skin, legs, parts=parts, allow=np.ones((len(p), 3), bool))
