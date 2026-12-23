"""Roads and pole lines across a terrain."""
import numpy as np
import pytest
import threepp as tp


def _hills(x, z):
    return 7 * np.sin(x * 0.021 + 0.6) * np.cos(z * 0.017) + 3 * np.sin(x * 0.05 - z * 0.043)


def _terrain(cells=80, size=320.0):
    geometry = tp.PlaneGeometry(size, size, cells, cells)
    geometry.rotate_x(-np.pi / 2)
    p = np.array(geometry.get_attribute("position"), dtype=np.float32).reshape(-1, 3)
    p[:, 1] = _hills(p[:, 0], p[:, 2])
    geometry.set_attribute("position", p)
    geometry.compute_vertex_normals()
    return tp.Mesh(geometry, tp.MeshStandardMaterial())


def test_road_grades_the_ground_and_clears_the_trees():
    terrain = _terrain()
    land = tp.Corridors(terrain)
    road = land.add_road([(-150, 20), (-20, -30), (150, 40)])
    side = land.add_road(np.array([[-20, -30], [0, 60], [-30, 150]], dtype=np.float32), width=4, gravel=True)
    assert (road, side) == (0, 1)
    land.add_crossing(road, (60, 0))
    line = land.add_pole_line(land.beside(road, 8, 40), wires=2)

    middle = land.centreline(road)
    assert middle[0].x == pytest.approx(-150, abs=0.1)
    x, z = np.array([p.x for p in middle]), np.array([p.z for p in middle])
    y = np.array([p.y for p in middle])
    grade = np.diff(y) / np.hypot(np.diff(x), np.diff(z))
    assert np.abs(grade).max() < 0.1
    # The ground is just under the road, one height at a time or many.
    ground = land.height_at(x, z)
    assert ground.shape == x.shape
    assert ((y - ground > 0.05) & (y - ground < 0.15)).all()
    assert land.height_at(float(x[50]), float(z[50])) == pytest.approx(ground[50])
    assert land.blocks(x, z, 0.1).all()
    one = np.array([50.0])  # not taken for a number
    assert land.height_at(one, one).shape == land.blocks(one, one, 1.0).shape == (1,)
    assert not land.blocks(0.0, 140.0, 20.0) or land.blocks(0.0, 140.0, 0.1)

    before = terrain.geometry
    land.shape(terrain)
    after = np.array(terrain.geometry.get_attribute("position")).reshape(-1, 3)
    assert len(after) > len(np.array(before.get_attribute("position")).reshape(-1, 3))  # finer along the road
    np.testing.assert_allclose(after[:, 1], land.height_at(after[:, 0], after[:, 2]), atol=0.01)

    trees = tp.InstancedMesh(tp.ConeGeometry(1, 8), tp.MeshStandardMaterial(), len(x) + 1)
    for i in range(len(x)):
        trees.set_matrix_at(i, tp.Matrix4().make_translation(float(x[i]), float(_hills(x[i], z[i])), float(z[i])))
    trees.set_matrix_at(len(x), tp.Matrix4().make_translation(-100, float(_hills(-100, -120)), -120))
    assert land.clear(trees) == len(x)
    assert trees.count == 1

    names = set()
    land.build().traverse(lambda o: names.add(o.name))
    assert {"road surface", "road marks", "poles", "wires"} <= names
    assert len(land.poles(line)) >= 7


def test_guardrails_and_signs():
    land = tp.Corridors(lambda x, z: 0.5 * z)
    road = land.add_road([(-150, 0), (150, 0)], speed_limit=70)
    land.add_road([(0, 0), (0, 150)])
    rails = land.guardrails()
    assert rails and all(p.z < -4 for rail in rails for p in rail)  # on the lower side
    signs = land.signs()
    give_way = [s for s in signs if s.sign == tp.Sign.GiveWay]
    assert len(give_way) == 1 and give_way[0].road == 1 and give_way[0].facing.z > 0.99
    assert {s.speed for s in signs if s.sign == tp.Sign.SpeedLimit and s.road == road} == {70}
    assert repr(give_way[0]) == "<RoadSign GiveWay on road 1>"
    names = set()
    land.build().traverse(lambda o: names.add(o.name))
    assert {"guardrails", "signs"} <= names

    bare = tp.Corridors(lambda x, z: 0.5 * z)
    bare.add_road([(-150, 0), (150, 0)], guardrails=False, signs=False)
    assert bare.guardrails() == bare.signs() == []


def test_height_function_and_paint():
    land = tp.Corridors(lambda x, z: 0.1 * x)
    land.add_road([(-50, 0), (50, 0)], junction=tp.Junction.Stop)
    assert land.height_at(0.0, 120.0) == pytest.approx(0)
    grey = np.full((128, 128, 4), 100, np.uint8)
    painted = land.paint(grey, 160.0)
    assert (grey == 100).all()
    assert (painted[64] != 100).any() and (painted[0] == 100).all()
    land.build()


def test_error_in_the_height_function_is_raised():
    ground = np.zeros((61, 61))
    land = tp.Corridors(lambda x, z: ground[int(z) + 30, int(x) + 30])
    with pytest.raises(IndexError):
        land.add_road([(-20, 0), (20, 0)])
        land.build()  # its slopes look for the land outside the map
    ground = np.full((201, 201), 3.0)
    assert abs(land.height_at(0.0, 0.0) - 3.0) < 0.3  # nothing is left of what it gave before that
    land = tp.Corridors(lambda x, z: None)
    with pytest.raises(TypeError):
        land.height_at(0.0, 0.0)


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        tp.Corridors(tp.Mesh(tp.SphereGeometry(5), tp.MeshStandardMaterial()))
    land = tp.Corridors(lambda x, z: 0.0)
    with pytest.raises(ValueError):
        land.add_road([(0, 0)])
    with pytest.raises(ValueError):
        land.add_road([(0, 0, 0, 0), (1, 1, 1, 1)])
    with pytest.raises(TypeError):
        land.add_road([(0, 0), (9, 9)], widht=3)
