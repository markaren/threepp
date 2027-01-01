"""Generated rocks and wild plants, and the rocks' PhysX bodies."""
import numpy as np
import pytest
import threepp as tp

needs_physx = pytest.mark.skipif(not tp.HAS_PHYSX, reason="built without the PhysX backend")


def _params(**settings):
    params = tp.RockParams()
    params.texture_size = 64
    params.size = 0.6
    for name, value in settings.items():
        assert hasattr(params, name)
        setattr(params, name, value)
    return params


def _triangles(geometry):
    return len(geometry.get_index()) // 3


def test_rock_has_its_levels_and_textures():
    rock = tp.make_rock(_params(shape=tp.RockShape.Slab, stone=tp.Stone.Basalt, seed=3))
    counts = [_triangles(g) for g in rock.levels]
    grids = [2 * quads**2 for quads in (192, 48, 24, 12)]
    assert len(counts) == len(grids)
    assert all(grid / 60 < count < grid for count, grid in zip(counts, grids))  # thinned where the stone is smooth
    assert counts == sorted(counts, reverse=True)
    assert rock.density == 2900
    assert isinstance(rock.material, tp.MeshStandardMaterial)
    assert rock.material.map is not None and rock.material.normal_map is not None
    longest = max(rock.max.x - rock.min.x, rock.max.z - rock.min.z)
    assert longest == pytest.approx(0.6, rel=0.06)
    assert rock.min.y < 0 < rock.max.y


def test_looks_and_seeds_differ():
    broken = _params().dress(tp.RockLook.Broken)
    assert (broken.wear, broken.moss) == (0, 0)
    mossy = _params()
    assert mossy.dress(tp.RockLook.Mossy) is mossy
    assert mossy.moss > 0.5
    a, b, c = (np.asarray(tp.make_rock(_params(seed=s)).levels[-1].get_attribute("position")) for s in (1, 1, 2))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_create_rock_is_a_lod_node():
    rock = tp.make_rock(_params())
    node = tp.create_rock(rock)
    assert isinstance(node, tp.LOD)
    assert len(node.children) == len(rock.levels) == len(node.distances)
    assert node.distances[0] == 0 and node.distances == sorted(node.distances)
    scene = tp.Scene()
    scene.add(node)
    camera = tp.PerspectiveCamera(50, 1, 0.1, 1000)
    camera.position.set(0, 0, 500)
    camera.update_matrix_world(True)
    node.update_matrix_world(True)
    node.update(camera)
    assert node.current_level == len(rock.levels) - 1
    assert [c.visible for c in node.children] == [False] * (len(rock.levels) - 1) + [True]
    with pytest.raises(TypeError):
        node.update(scene)
    assert len(tp.create_rock(_params()).children) == len(rock.levels)


def test_lod_takes_levels():
    lod = tp.LOD()
    near, far = tp.Object3D(), tp.Object3D()
    lod.add_level(near)
    lod.add_level(far, 10, 0.1)
    assert lod.distances == [0, 10]
    assert far.parent is lod


@pytest.mark.parametrize("plant", list(tp.WildPlant.__members__.values()), ids=lambda p: p.name)
def test_wild_plants_stand_on_their_foot(plant):
    levels = [tp.make_wild_plant(plant, 1, level) for level in range(tp.WILD_PLANT_LEVELS)]
    for geometry in levels:
        y = np.asarray(geometry.get_attribute("position")).reshape(-1, 3)[:, 1]
        assert -0.1 < y.min() < 0.1 and y.min() < y.max() < 1.7
        assert len(np.asarray(geometry.get_attribute("color"))) == len(y)
    assert len(tp.wild_plant_distances(plant)) == len(levels) - 1


@pytest.mark.parametrize("plant", list(tp.WildPlant.__members__.values()), ids=lambda p: p.name)
def test_wild_plants_have_backs(plant):
    # A leaf has two faces, which cancel, or a material that shows it from both sides. The moss stands on an open mound.
    geometry = tp.make_wild_plant(plant, 1, 0)
    at = np.asarray(geometry.get_attribute("position")).reshape(-1, 3)[np.asarray(geometry.get_index()).reshape(-1, 3)]
    faces = np.cross(at[:, 1] - at[:, 0], at[:, 2] - at[:, 0])
    lopsided = np.linalg.norm(faces.sum(0)) / np.linalg.norm(faces, axis=1).sum()
    two_faced = lopsided < 0.1 or plant == tp.WildPlant.Moss
    assert two_faced or tp.make_wild_plant_material(plant).side == tp.Side.Double


def test_moss_is_matt():
    assert tp.make_wild_plant_material(tp.WildPlant.FeatherMoss).roughness > tp.make_wild_plant_material(tp.WildPlant.Bracken).roughness


@needs_physx
def test_static_rock_holds_a_ball_up():
    rock = tp.make_rock(_params(size=2.0))
    node = tp.create_rock(rock)
    node.position.set(3, 0, 1)
    world = tp.PhysxWorld()
    body = world.add_rock(rock, node)
    assert not body.is_dynamic
    ball = tp.Mesh(tp.SphereGeometry(0.1), tp.MeshStandardMaterial())
    ball.position.set(3, rock.max.y + 0.3, 1)
    world.add(ball, 1000)
    for _ in range(30):
        world.step(1 / 60)
    assert ball.position.y > 0.3 * rock.max.y


@needs_physx
def test_loose_rock_falls_onto_the_floor():
    rock = tp.make_rock(_params(shape=tp.RockShape.Block))
    node = tp.create_rock(rock)
    node.position.set(0, 0.2 - rock.min.y, 0)
    world = tp.PhysxWorld()
    floor = tp.Mesh(tp.BoxGeometry(20, 1, 20), tp.MeshStandardMaterial())
    floor.position.set(0, -0.5, 0)
    world.add_static(floor)
    body = world.add_rock(rock, node, dynamic=True)
    assert body.is_dynamic
    size = rock.max - rock.min
    assert 0.3 < body.mass / (rock.density * size.x * size.y * size.z) < 0.85
    start = node.position.y
    for _ in range(300):
        world.step(1 / 60)
    assert 0 < node.position.y < start
    assert body.position.y == pytest.approx(node.position.y, abs=1e-4)


@needs_physx
def test_field_of_rocks():
    rock = tp.make_rock(_params())
    mesh = tp.InstancedMesh(rock.levels[1], rock.material, 3)
    for i in range(3):
        m = tp.Matrix4()
        m.make_translation(2.0 * i, 0, 0)
        mesh.set_matrix_at(i, m)
    hidden = tp.Matrix4()
    hidden.make_scale(0, 0, 0)
    mesh.set_matrix_at(2, hidden)
    world = tp.PhysxWorld()
    bodies = world.add_rocks(rock, mesh)
    assert [b is not None for b in bodies] == [True, True, False]
    assert bodies[1].position.x == pytest.approx(2.0)
    with pytest.raises(ValueError):
        world.add_rocks(rock, mesh, dynamic=True)
