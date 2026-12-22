"""Pallets, pallet racking and the factory hall, and their PhysX bodies."""
import numpy as np
import pytest
import threepp as tp

needs_physx = pytest.mark.skipif(not tp.HAS_PHYSX, reason="built without the PhysX backend")


def _rack(**settings):
    params = tp.PalletRackParams()
    for name, value in settings.items():
        assert hasattr(params, name)
        setattr(params, name, value)
    return tp.PalletRack(params)


def test_rack_has_the_places_its_params_give():
    rack = _rack(bays=4, levels=2, fill=1.0, seed=3)
    assert rack.params.bays == 4
    assert len(rack.places) == 4 * 3 * 3  # bays, pallets to a bay, the floor and two levels
    assert rack.length == pytest.approx(4 * 2.8 + 0.1)
    assert all(p.occupied and p.colliders for p in rack.places)
    assert {p.level for p in rack.places} == {0, 1, 2}
    scene = tp.Scene()
    scene.add(rack)
    assert rack.parent is scene
    assert {c.name for c in rack.children} >= {"uprights", "beams", "bracing", "pallets", "loads"}


def test_pallet_with_goods():
    pallet = tp.create_pallet(tp.LoadKind.Sacks, 1.0, 2)
    assert [c.name for c in pallet.children] == ["pallet", "load"]
    assert tp.make_load_geometry(tp.LoadKind.Empty) is None
    alone = tp.pallet_colliders()
    assert len(tp.pallet_colliders(tp.LoadKind.Sacks, 1.0, 2)) > len(alone)
    mass = sum(b.density * b.size.x * b.size.y * b.size.z for b in alone)
    assert mass == pytest.approx(25.0, rel=1e-3)


@needs_physx
def test_a_pushed_pallet_moves_its_meshes():
    rack = _rack(bays=2, fill=1.0)
    rack.position.set(5, 0, -3)
    world = tp.PhysxWorld()
    steel, pallets = world.add_pallet_rack(rack, loose=True)
    assert not steel.is_dynamic
    assert len(pallets) == len(rack.places)
    top = next(i for i, p in enumerate(rack.places) if p.level == 3)
    place, body = rack.places[top].position, pallets[top]
    assert body.is_dynamic and body.mass > 25
    assert body.position.x == pytest.approx(place.x + 5, abs=1e-4)

    body.set_linear_velocity(tp.Vector3(0, 0, 3))
    for _ in range(120):
        world.step(1 / 60)
    assert body.position.z > place.z - 3 + 0.5
    # The rack is only moved, not turned, so a mesh's instance is its body less the rack's place.
    drawn = []
    for mesh in rack.children:
        if mesh.name == "pallets":
            drawn += [np.asarray(mesh.get_matrix_at(i).elements())[12:15] + (5, 0, -3) for i in range(mesh.count)]
    assert len(drawn) == len(pallets)
    where = np.array([(b.position.x, b.position.y, b.position.z) for b in pallets])
    for at in drawn:
        assert np.linalg.norm(where - at, axis=1).min() < 1e-3


@needs_physx
def test_empty_places_have_no_body_and_fixed_pallets_do_not_move():
    rack = _rack(fill=0.5, seed=4)
    _, pallets = tp.PhysxWorld().add_pallet_rack(rack)
    assert [b is not None for b in pallets] == [p.occupied for p in rack.places]
    assert not any(b.is_dynamic for b in pallets if b is not None)


@needs_physx
def test_single_pallet_falls_onto_the_floor():
    world = tp.PhysxWorld()
    floor = tp.Mesh(tp.BoxGeometry(20, 1, 20), tp.MeshStandardMaterial())
    floor.position.set(0, -0.5, 0)
    world.add_static(floor)
    pallet = tp.create_pallet(tp.LoadKind.Crates, 0.8, 1)
    pallet.position.set(0, 0.5, 0)
    body = world.add_collider_boxes(pallet, tp.pallet_colliders(tp.LoadKind.Crates, 0.8, 1), dynamic=True)
    assert body.is_dynamic
    for _ in range(180):
        world.step(1 / 60)
    assert pallet.position.y == pytest.approx(0.0, abs=0.02)
    with pytest.raises(ValueError):
        world.add_collider_boxes(pallet, [])


def test_ladder():
    params = tp.LadderParams()
    params.height = 5.0
    params.cage = True
    ladder = tp.Ladder(params)
    assert ladder.params.height == 5.0
    assert ladder.rungs[-1].y + ladder.rung_radius == pytest.approx(5.0, abs=1e-4)
    assert ladder.rungs[1].distance_to(ladder.rungs[0]) == pytest.approx(ladder.spacing, abs=1e-4)
    assert len(ladder.colliders()) > len(ladder.rungs)
    leaning = tp.Ladder(tp.LadderParams.leaning(3.4, tp.LadderKind.Timber))
    assert leaning.params.kind == tp.LadderKind.Timber
    assert leaning.params.lean > 5 and not leaning.params.rails
    scene = tp.Scene()
    scene.add(ladder)
    assert ladder.parent is scene


def _hall(**settings):
    params = tp.FactoryHallParams()
    params.bays = 2
    params.span = 12
    for name, value in settings.items():
        assert hasattr(params, name)
        setattr(params, name, value)
    return tp.FactoryHall(params)


def test_hall_has_the_size_and_parts_its_params_give():
    hall = _hall(lamp_rows=2, lamps_per_bay=3)
    assert hall.params.bays == 2
    assert hall.inner_width == 12
    assert hall.outer_width > hall.inner_width
    assert hall.ridge_height > hall.params.clear_height
    assert len(hall.lamps) == 2 * 2 * 3
    scene = tp.Scene()
    scene.add(hall)
    assert hall.parent is scene
    assert {c.name for c in hall.children} >= {"columns", "trusses", "gates", "lamps", "floor"}

    kinds = {type(light).__name__ for light in hall.create_lights().children}
    assert kinds == {"RectAreaLight", "HemisphereLight"}
    assert [type(light).__name__ for light in hall.create_lights(direct=False).children] == ["HemisphereLight"]
    hall.set_lamp_intensity(10)
    assert hall.params.lamp_intensity == 10


def test_hall_with_openings_of_ones_own():
    side, kind = tp.FactoryHallSide, tp.FactoryHallOpeningKind
    gate = tp.FactoryHallOpening(kind.Gate, side.Right, width=3, height=3, open=1)
    door = tp.FactoryHallOpening(kind.Door, side.Front, at=-20, width=1, height=2.1)
    wide = tp.FactoryHallOpening(kind.Gate, side.Front, width=9, height=3)
    hall = _hall(standard=False, openings=[gate, door, wide])
    assert hall.openings[0] == gate
    assert [o.kind for o in hall.openings] == [kind.Gate, kind.Door]  # nine metres fit in no bay of six
    assert -6 < hall.openings[1].at < 0
    assert "Door" in repr(hall.openings[1])
    standard = tp.FactoryHall.standard_openings(tp.FactoryHallParams())
    assert {o.kind for o in standard} == {kind.Gate, kind.Door, kind.Window}


@needs_physx
@pytest.mark.parametrize("gate_open", [0, 1])
def test_a_ball_leaves_a_hall_through_an_open_gate_only(gate_open):
    hall = _hall(gate_open=gate_open)
    hall.position.set(3, 0, 1)
    world = tp.PhysxWorld()
    body = world.add_factory_hall(hall)
    assert not body.is_dynamic
    ball = tp.Mesh(tp.SphereGeometry(0.4), tp.MeshStandardMaterial())
    ball.position.set(3, 0.4, 1)
    world.add(ball, 1000.0).set_linear_velocity(tp.Vector3(8, 0, 0))
    for _ in range(120):
        world.step(1 / 60)
    assert (ball.position.x > 3 + hall.outer_length / 2) == bool(gate_open)
