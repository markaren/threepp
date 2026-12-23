"""threepp.ground_cover: which plants hold rows and what share of each is drawn. No renderer needed."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import threepp as tp
from threepp.ground_cover import GroundCover, blade_patch, placements


def field(side=200.0, step=1.0, seed=1):
    rng = np.random.default_rng(seed)
    g = np.arange(-side / 2, side / 2, step)
    x, z = (a.ravel() for a in np.meshgrid(g, g))
    x = x + rng.uniform(0, step * 0.9, x.size)
    z = z + rng.uniform(0, step * 0.9, z.size)
    return placements(x, np.zeros_like(x), z, rng.uniform(0, 6.28, x.size), 1.0)


def make(viewpoints=1, colours=False, **bands):
    M = field()
    c = np.random.default_rng(2).uniform(0.2, 1.0, (len(M), 3)) if colours else None
    cover = GroundCover(viewpoints)
    geo = tp.BoxGeometry(0.1, 0.1, 0.1)
    mat = tp.MeshStandardMaterial()
    cover.add(geo, mat, M, c, fade_out=bands.get("near", (10.0, 14.0)), name="near")
    cover.add(geo, mat, M, c, fade_in=bands.get("near", (10.0, 14.0)), fade_out=bands.get("far", (30.0, 40.0)),
              name="far")
    cover.build(tp.Scene())
    return cover, M


def drawn(population):
    """plant index -> (share, complement) of the rows that draw anything."""
    out = {}
    for row, item in enumerate(population.row_item):
        if item < 0:
            continue
        share = population.mesh.get_fade_at(row)
        if share > 0:
            out[int(item)] = (share, population.mesh.get_fade_complement_at(row))
    return out


def distance(M, i, eye):
    return float(np.linalg.norm(M[i, :3, 3] - np.asarray(eye)))


def check_picture(cover, M, eyes):
    """Every plant within reach is drawn by the right level, and a hand-over adds up to one."""
    near, far = (drawn(p) for p in cover.populations)
    for i in range(len(M)):
        d = min(distance(M, i, e) for e in eyes)
        a = near.get(i, (0.0, False))[0]
        b = far.get(i, (0.0, False))[0]
        if d < 9.9:
            assert a == 1.0 and b == 0.0, (i, d, a, b)
        elif d < 29.8:
            assert a + b == pytest.approx(1.0, abs=1e-6), (i, d, a, b)
            if 10.5 < d < 13.5:
                assert far[i][1] and not near[i][1], "the incoming level takes the complement"
        elif d > 40.1:
            assert a == 0.0 and b == 0.0, (i, d, a, b)


def test_levels_follow_the_viewpoint():
    cover, M = make()
    for eye in [(0.0, 1.6, 0.0), (3.0, 1.6, 1.0), (47.0, 1.6, -31.0), (-95.0, 1.6, 95.0), (0.0, 1.6, 0.0)]:
        cover.update(eye)
        check_picture(cover, M, [eye])
    assert cover.stats["dropped"] == 0
    assert cover.stats["rows"] < cover.stats["plants"] / 3, "only the plants near the viewpoint hold rows"


def test_two_viewpoints_each_get_their_detail():
    cover, M = make(viewpoints=2)
    eyes = [(-60.0, 1.6, -60.0), (55.0, 1.6, 40.0)]
    cover.update(*eyes)
    check_picture(cover, M, eyes)
    assert cover.stats["dropped"] == 0
    with pytest.raises(ValueError):
        cover.update(eyes[0], eyes[1], (0.0, 1.0, 0.0))


def test_a_walk_keeps_rows_in_place():
    cover, M = make(colours=True)
    cover.update((0.0, 1.6, 0.0))
    near = cover.populations[0]
    before = near.item_row.copy()
    for k in range(1, 40):
        cover.update((0.7 * k, 1.6, 0.0))
    check_picture(cover, M, [(0.7 * 39, 1.6, 0.0)])
    both = (before >= 0) & (near.item_row >= 0)
    assert np.array_equal(before[both], near.item_row[both]), "a plant keeps its row while it holds one"
    # the pooled rows' colours stay close to their plants'
    held = np.nonzero(near.row_item >= 0)[0]
    got = np.array([[c.r, c.g, c.b] for c in (near.mesh.get_color_at(int(r)) for r in held[::40])])
    want = near.colours[near.row_item[held[::40]]]
    assert np.abs(got - want).mean() < 0.2
    assert cover.stats["dropped"] == 0


def test_a_walk_ends_where_a_jump_does():
    """Only the rows near a band are looked at on the way: at every step they show what all of them looked at would."""
    walked, _ = make()
    for k in range(60):
        eye = (1.3 * k - 40.0, 1.6, 0.5 * k)
        walked.update(eye)
        if k % 10 == 9:
            fresh, _ = make()
            fresh.update(eye)
            for a, b in zip(walked.populations, fresh.populations):
                assert drawn(a) == drawn(b), (k, a.name)


def test_prepare_on_a_thread_and_commit_make_an_update():
    once, M = make(colours=True)
    halves, _ = make(colours=True)
    with ThreadPoolExecutor(1) as worker:
        for k in range(12):
            eye = (2.1 * k, 1.6, -0.8 * k)
            once.update(eye)
            job = worker.submit(halves.prepare, eye)
            job.result()
            if k == 5:
                shown = [drawn(p) for p in halves.populations]
                with pytest.raises(RuntimeError):
                    halves.prepare((0.0, 1.6, 0.0))
                assert [drawn(p) for p in halves.populations] == shown, "nothing shows before commit()"
            halves.commit()
            for a, b in zip(once.populations, halves.populations):
                assert drawn(a) == drawn(b), (k, a.name)
    check_picture(halves, M, [eye])
    halves.commit()                         # with nothing prepared, nothing to do


def test_rows_that_hold_no_plant_wait_among_the_plants():
    """Not far below the scene: the probe grid and the ray structure's boxes reach to every row, drawn or not."""
    cover, M = make()
    feet = M[:, :3, 3]
    low, high = feet.min(axis=0) - 1e-3, feet.max(axis=0) + 1e-3
    for eye in [(0.0, 1.6, 0.0), (47.0, 1.6, -31.0), (-95.0, 1.6, 95.0)]:
        cover.update(eye)
        for p in cover.populations:
            free = np.nonzero(p.row_item < 0)[0]
            assert len(free)
            for row in free[:: max(1, len(free) // 50)]:
                e = p.mesh.get_matrix_at(int(row)).elements()
                assert np.all(low <= e[12:15]) and np.all(e[12:15] <= high), (p.name, row, e[12:15])
                assert p.mesh.get_fade_at(int(row)) == 0.0


def test_the_bounds_hold_every_plant():
    cover, M = make()
    for p in cover.populations:
        centre, radius = p.mesh.bounding_sphere
        far = np.linalg.norm(M[:, :3, 3] - [centre.x, centre.y, centre.z], axis=1).max()
        assert far < radius < far + 1.0


def test_a_walk_does_not_leave_the_bounds_on_gl(renderer):
    """GLRenderer culls the mesh whole, by a sphere it works out once: the plants must not vanish on the way."""
    M = field()
    cover = GroundCover()
    cover.add(tp.BoxGeometry(0.3, 2.0, 0.3), tp.MeshBasicMaterial(), M, fade_out=(10.0, 14.0))
    scene = tp.Scene()
    cover.build(scene)
    camera = tp.PerspectiveCamera(60, 200 / 150, 0.1, 100)
    for x in (-90.0, 0.0, 80.0):
        camera.position.set(x, 1.0, 0.0)
        camera.look_at(x + 10.0, 0.5, 0.0)
        camera.update_matrix_world()
        cover.update(camera)
        renderer.render(scene, camera)
        lit = (np.asarray(renderer.read_pixels())[..., 0] > 200).mean()
        assert lit > 0.05, (x, lit)


def test_bad_bands_are_refused():
    cover = GroundCover()
    with pytest.raises(ValueError):
        cover.add(tp.BoxGeometry(), tp.MeshStandardMaterial(), field(side=4.0), fade_out=(5.0, 5.0))
    with pytest.raises(ValueError):
        cover.add(tp.BoxGeometry(), tp.MeshStandardMaterial(), field(side=4.0), fade_in=(5.0, 12.0),
                  fade_out=(10.0, 20.0))


def test_only_a_population_without_shadows_is_kept_from_the_rays():
    M = field(side=20.0)
    cover = GroundCover()
    cover.add(tp.BoxGeometry(), tp.MeshStandardMaterial(), M)
    cover.add(blade_patch((0.1, 0.17, 0.04), tufts=18, blades=6), tp.MeshStandardMaterial(), M, shadows=False)
    cover.build(tp.Scene())
    casting, silent = cover.meshes
    assert casting.cast_shadow and casting.ray_cast_shadow is None and not casting.ray_shadow_stand_in
    assert not silent.cast_shadow and silent.ray_cast_shadow is False


def gone_out(population):
    """The plants whose row a stand-in casts for: not drawn, and on the side that goes out. No row without a plant is one."""
    mesh = population.mesh
    out = [int(i) for r, i in enumerate(population.row_item) if mesh.get_fade_at(r) == 0.0 and not mesh.get_fade_complement_at(r)]
    assert out and min(out) >= 0
    return out


def test_a_level_before_a_flat_picture_keeps_its_rows_out_to_where_it_casts():
    M = field(side=160.0, step=2.0)
    cover = GroundCover()
    cover.add(tp.BoxGeometry(), tp.MeshStandardMaterial(), M, fade_in=(10.0, 14.0), fade_out=(30.0, 40.0),
              shadows_to=60.0, name="model")
    cover.build(tp.Scene())
    model = cover.populations[0]
    assert model.pooled
    for eye in ((3.0, 1.0, -2.0), (28.0, 1.0, 21.0), (-22.0, 1.0, 44.0)):       # the rows change hands on the way
        cover.update(eye)
        d = np.linalg.norm(M[:, :3, 3] - np.asarray(eye), axis=1)
        held = np.zeros(len(M), bool)
        held[model.row_item[model.row_item >= 0]] = True
        assert held[d < 60.0].all() and cover.stats["dropped"] == 0
        shown = drawn(model)
        assert all(9.9 < d[i] < 40.1 for i in shown) and set(np.nonzero((d > 14.0) & (d < 30.0))[0]) <= set(shown)
        out = gone_out(model)
        assert (d[out] > 39.8).all() and (d[out] <= 60.0).all() and set(np.nonzero((d > 40.2) & (d < 60.0))[0]) <= set(out)
    # A plant that has gone out casts, one that has yet to come in must not, nor one farther off than shadows_to: they are
    # told apart by the side they are on.
    assert model.mesh.ray_shadow_stand_in and model.mesh.ray_cast_shadow is None
    yet_to_come = {int(i): model.mesh.get_fade_complement_at(r) for r, i in enumerate(model.row_item) if i >= 0 and i not in shown}
    assert yet_to_come and all(side == (d[i] < 14.0 or d[i] > 60.0) for i, side in yet_to_come.items())


def test_a_plant_near_one_viewpoint_is_not_taken_for_one_gone_out_by_the_other():
    M = field(side=160.0, step=2.0)
    cover = GroundCover(viewpoints=2)
    cover.add(tp.BoxGeometry(), tp.MeshStandardMaterial(), M, fade_in=(10.0, 14.0), fade_out=(30.0, 40.0), shadows_to=60.0)
    cover.build(tp.Scene())
    model = cover.populations[0]
    eyes = np.array([(3.0, 1.0, -2.0), (52.0, 1.0, 10.0)])      # the plants round each are 30 to 60 m from the other
    cover.update(*map(tuple, eyes))
    assert not model.pooled
    d = np.linalg.norm(M[:, None, :3, 3] - eyes, axis=2).min(axis=1)
    out = gone_out(model)
    assert (d[out] > 39.8).all()                                # a step of the fade is 0.3 m wide here
    assert set(out) >= set(np.nonzero((d > 40.2) & (d < 60.0))[0]) and (d[out] <= 60.0).all()


@pytest.mark.parametrize("bands", [dict(shadows_to=50.0), dict(fade_out=(30.0, 40.0), shadows_to=35.0),
                                   dict(fade_out=(30.0, 40.0), shadows_to=40.0),
                                   dict(fade_out=(30.0, 40.0), shadows_to=50.0, shadows=False)])
def test_casting_on_is_for_a_level_that_casts_and_goes_out(bands):
    with pytest.raises(ValueError):
        GroundCover().add(tp.BoxGeometry(), tp.MeshStandardMaterial(), field(side=4.0), **bands)
