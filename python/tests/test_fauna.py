import pytest

import threepp as tp


def _two_ledges():
    scene = tp.Scene()
    for name, x in (("keep", -8.0), ("skip", 8.0)):
        ledge = tp.Mesh(tp.BoxGeometry(6, 1, 6), tp.MeshStandardMaterial())
        ledge.name = name
        ledge.position.set(x, 2.0, 0.0)
        scene.add(ledge)
    return scene


def test_perch_filter_rejects_by_name():
    scene = _two_ledges()
    params = tp.FlockParams()
    params.bird_count = 4

    flock = tp.Flock(params)
    flock.bake_perches_blocking(scene)
    unfiltered = flock.perch_count()
    assert unfiltered > 0

    seen = []

    def only_keep(mesh):
        seen.append(mesh.name)
        return mesh.name == "keep"

    # The bake used to raise "return_value_policy = copy" here: the binding
    # tried to copy the non-copyable Mesh into Python.
    flock.set_perch_filter(only_keep)
    flock.bake_perches_blocking(scene)
    filtered = flock.perch_count()
    assert {"keep", "skip"} <= set(seen)
    assert 0 < filtered < unfiltered

    flock.set_perch_filter(None)
    flock.bake_perches_blocking(scene)
    assert flock.perch_count() == unfiltered


def test_herring_gulls_have_bodies_and_songbirds_have_none():
    songbirds = tp.Flock(bird_count=4)
    assert songbirds.params.species == tp.BirdSpecies.Songbird
    assert len(songbirds.children) == 0

    params = tp.FlockParams.herring_gull()
    params.bird_count = 4
    params.perching = False
    gulls = tp.Flock(params)
    for _ in range(30):
        gulls.update(1 / 60)
    assert gulls.params.species == tp.BirdSpecies.HerringGull
    assert gulls.flying_count() == 4
    assert sum(c.visible for c in gulls.children) >= 4


def test_a_deer_walks_and_grazes():
    body = tp.DeerBody(tp.DeerKind.Hind, texture=64)
    assert 0.9 < body.height < 1.3
    deer = tp.Deer(body)
    up = deer.joint("head").y
    deer.go([(0, 0, 40)], speed=1.2)
    for _ in range(180):
        deer.update(1 / 60)
    assert deer.speed > 0.8
    assert deer.joint("pelvis").z > 1
    deer.place()
    assert abs(deer.joint("pelvis").x) < 0.05 and not deer.busy
    deer.act(tp.DeerAct.Graze, 60)
    for _ in range(240):
        deer.update(1 / 60)
    assert deer.joint("head").y < up - 0.5

    # On a floor that is lower.
    lower = tp.Deer(body, ground=lambda p: p.y + 1)
    lower.place((1, 0, 2))
    assert -1.05 < lower.joint("l_hoof").y < -0.8
    with pytest.raises(KeyError):
        deer.joint("wing")


def test_an_eagle_takes_off_flies_and_can_be_flown_by_hand():
    body = tp.EagleBody(texture=128)
    eagle = tp.Eagle(body)
    assert eagle.doing == tp.EagleAct.Perch
    grip = eagle.joint("l_foot")
    eagle.act(tp.EagleAct.TakeOff)
    for _ in range(int(60 * (tp.Eagle.length(tp.EagleAct.TakeOff) + 0.5))):
        eagle.update(1 / 60)
    assert eagle.doing == tp.EagleAct.Fly
    assert eagle.joint("l_foot").z > grip.z + 5

    other = tp.Eagle(body)
    other.fly(0.0, 0.0, 1.0)
    up = other.joint("l_wrist").y
    other.fly(0.0, 0.56, 1.0)
    assert other.joint("l_wrist").y < up - 0.2
    turned = other.bone("head").quaternion
    turned.set(0.0, 0.5, 0.0, 0.75 ** 0.5)
    assert other.bone("head").quaternion.y == 0.5

    with pytest.raises(KeyError):
        other.bone("wing")
