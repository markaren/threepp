import math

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


def test_a_gull_is_posed_by_hand():
    gull = tp.Gull()
    pose = tp.BirdPose()
    pose.flap = 0.0
    tips = []
    for fold in (0.0, 1.0):
        pose.fold = fold
        gull.pose(pose)
        gull.update_matrix_world(True)
        skin = next(o for o in gull.children if isinstance(o, tp.SkinnedMesh))
        names = [b.name for b in skin.skeleton.bones]
        assert {"body", "neck", "head", "tail_0", "l_tibia", "r_foot", "l_wing_0", "r_arm_7"} <= set(names)
        assert len(names) == len(set(names))
        box = tp.Box3().set_from_object(gull, True)
        tips.append(box.max().x - box.min().x)
    assert 1.1 < tips[0] < 1.6, "a span of about 1.35 m"
    assert tips[1] < 0.3 * tips[0], "folded against the flanks"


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


def test_butterflies_fly_sit_and_are_put_up():
    flowers = [tp.ButterflyFlower((math.cos(a), 0.3, math.sin(a))) for a in (0.4 * i for i in range(15))]
    butterflies = tp.Butterflies(count=14, radius=2.5, seed=4)
    butterflies.set_ground(lambda x, z: 0.0)
    butterflies.set_flowers(flowers)
    sat = 0
    for _ in range(1200):
        butterflies.update(1 / 60)
        sat += sum(butterflies.flier(i).state == tp.ButterflyState.Settled for i in range(len(butterflies)))
    assert len(butterflies) == 14 and sat > 0
    assert all(butterflies.flier(i).position.y > 0 for i in range(len(butterflies)))

    butterflies.settle(0, 2)
    assert butterflies.flier(0).state == tp.ButterflyState.Settled and butterflies.flier(0).flower == 2
    butterflies.startle(flowers[2].position, 0.5)
    for _ in range(60):
        butterflies.update(1 / 60)
    assert butterflies.flier(0).state != tp.ButterflyState.Settled


def test_a_butterfly_is_posed():
    swallowtail = tp.Butterfly(tp.ButterflySpecies.Swallowtail)
    assert swallowtail.species == tp.ButterflySpecies.Swallowtail and swallowtail.stand > 0
    assert tp.butterfly_traits(swallowtail.species).span > 0.07
    top, bottom = tp.butterfly_beat(swallowtail.species, 0.0), tp.butterfly_beat(swallowtail.species, 0.5)
    assert top.raise_ > 1 and bottom.raise_ < -0.5
    swallowtail.pose(top)
    swallowtail.pose(tp.ButterflyPose(raise_=1.6, hind_raise=1.6, sweep=-0.24))


def test_wild_plants_tell_where_their_flowers_are():
    flowers = tp.wild_plant_flowers(tp.WildPlant.Daisy, 1)
    assert flowers and all(0.2 < at.y < 0.6 for at, up in flowers)
    assert not tp.wild_plant_flowers(tp.WildPlant.Grass, 1)
