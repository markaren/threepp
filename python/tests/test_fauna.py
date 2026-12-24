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
