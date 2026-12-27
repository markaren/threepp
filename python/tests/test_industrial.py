"""Pallets, pallet racking, the factory hall, the warehouse, ladders, fences and guard rails, and their PhysX bodies."""
import math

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
    for make in (tp.make_pallet_geometry, lambda **kw: tp.make_load_geometry(tp.LoadKind.Crates, **kw)):
        near, far = make(seed=2), make(seed=2, afar=True)
        assert len(far.get_index()) < 0.5 * len(near.get_index())
    alone = tp.pallet_colliders()
    assert len(tp.pallet_colliders(tp.LoadKind.Sacks, 1.0, 2)) > len(alone)
    mass = sum(b.density * b.size.x * b.size.y * b.size.z for b in alone)
    assert mass == pytest.approx(25.0, rel=1e-3)


def test_a_rack_of_several_runs():
    params = tp.PalletRackParams()
    params.runs = [tp.PalletRackRun(x=-3, bays=2), tp.PalletRackRun(x=3, z=1, yaw=math.pi, bays=1)]
    assert params.runs[1] == tp.PalletRackRun(3, 1, math.pi, 1)
    params.labels = False
    rack = tp.PalletRack(params)
    assert len(rack.places) == (2 + 1) * 4 * 3
    assert {p.run for p in rack.places} == {0, 1}
    assert all((p.position.x > 0) == (p.run == 1) for p in rack.places)
    assert "labels" not in {c.name for c in rack.children}


def _warehouse(**settings):
    params = tp.WarehouseParams()
    settings = {"length": 23, "width": 32, "docks": 3} | settings
    for name, value in settings.items():
        assert hasattr(params, name)
        setattr(params, name, value)
    return tp.Warehouse(params)


def test_warehouse_places_have_codes_and_ways_to_them():
    house = _warehouse(truck=tp.WarehouseTruck.Reach)
    assert house.params.docks == 3
    places = house.locations
    assert len(places) == len(house.racks.places)
    assert len({p.code for p in places}) == len(places)
    place = house.find("02-05-1-3")
    assert (place.aisle, place.bay, place.level, place.column) == (2, 5, 1, 3)
    assert house.find("77-05-1-3") is None
    # In front of the place, in the middle of its aisle.
    reach = math.hypot(place.position.x - place.stand[0], place.position.z - place.stand[1])
    assert reach == pytest.approx(house.aisle_width / 2 + 0.6, abs=0.03)

    way = house.route(house.docks[0].stand, place.stand)
    assert way[0] == pytest.approx(house.docks[0].stand, abs=1e-3)
    assert way[-1] == pytest.approx(place.stand, abs=1e-3)
    for (x0, z0), (x1, z1) in zip(way, way[1:]):
        assert abs(x1 - x0) < 1e-3 or abs(z1 - z0) < 1e-3  # along the grid of lanes
    out = house.route(place.stand, house.exits[0], on_foot=True)
    assert out[-1] == pytest.approx(house.exits[0], abs=1e-3)
    assert 0 < house.farthest_from_exit <= 50

    ways = {lane.way for lane in house.lanes}
    assert ways >= {tp.WarehouseWay.Aisle, tp.WarehouseWay.Cross, tp.WarehouseWay.Dock, tp.WarehouseWay.Foot}
    assert all(0 <= lane.from_ < len(house.nodes) and 0 <= lane.to < len(house.nodes) for lane in house.lanes)
    assert house.ground_level == pytest.approx(-1.2)
    scene = tp.Scene()
    scene.add(house)
    assert house.hall.parent is house and house.racks.parent is house


@needs_physx
def test_warehouse_bodies():
    house = _warehouse(staging_fill=1.0)
    world = tp.PhysxWorld()
    building, pallets, staged = world.add_warehouse(house, loose=True)
    assert not building.is_dynamic
    assert [b is not None for b in pallets] == [p.occupied for p in house.racks.places]
    assert [b is not None for b in staged] == [p.occupied for p in house.staged]
    first = next(i for i, b in enumerate(staged) if b is not None)
    assert staged[first].is_dynamic
    assert staged[first].position.x == pytest.approx(house.staged[first].position.x, abs=1e-4)


def test_hall_with_columns_inside_and_a_raised_floor():
    params = tp.FactoryHallParams()
    params.inner_columns = [0.0]
    params.raised = 1.2
    params.pits = [tp.FactoryHallArea(-1, 1, 2, 4)]
    params.markings = [tp.FactoryHallArea(-3, 3, 5, 5.1)]
    assert params.pits == [tp.FactoryHallArea(-1, 1, 2, 4)]
    columns = tp.FactoryHall.inner_columns(params)
    assert len(columns) == params.bays + 1  # under every truss
    assert all(c.z == 0 for c in columns)
    lowest = min(b.center.y - b.size.y / 2 for b in tp.FactoryHall(params).colliders())
    assert lowest <= -1.2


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
    for run in rack.children:
        if run.name == "pallets":
            assert isinstance(run, tp.LOD) and run.auto_update
            mesh = run.children[0]  # the one that is drawn, of its two
            drawn += [np.asarray(mesh.get_matrix_at(i).elements())[12:15] + (5, 0, -3) for i in range(mesh.count)]
    assert len(drawn) == len(pallets)
    where = np.array([(b.position.x, b.position.y, b.position.z) for b in pallets])
    for at in drawn:
        assert np.linalg.norm(where - at, axis=1).min() < 1e-3


def test_a_load_in_pieces():
    pieces = tp.make_load_pieces(tp.LoadKind.Crates, 1.2, 5)
    assert len(pieces) >= 4
    assert all(p.geometry is not None and len(p.colliders) == 1 for p in pieces)
    assert {round(p.position.x, 1) for p in pieces} == {-0.3, 0.3}
    assert tp.make_load_pieces(tp.LoadKind.Empty) == []
    place = next(p for p in _rack(seed=2).places if p.load == tp.LoadKind.Sacks)
    top = max(p.position.y + p.colliders[0].size.y for p in tp.make_load_pieces(place.load, place.load_room, place.load_seed))
    assert top == pytest.approx(place.load_height, abs=0.03)


@needs_physx
def test_unpacked_goods_are_bodies():
    rack = _rack(bays=2, fill=1.0)
    world = tp.PhysxWorld()
    _, pallets = world.add_pallet_rack(rack, loose=True)
    pieces = [len(tp.make_load_pieces(p.load, p.load_room, p.load_seed)) for p in rack.places]
    first = next(i for i, n in enumerate(pieces) if n)
    goods = world.unpack(rack, pallets, [first])
    assert [len(g) for g in goods] == [pieces[first]]
    assert pallets[first].mass == pytest.approx(25, rel=0.01)
    before = [b.position.y for b in goods[0]]
    for _ in range(30):
        world.step(1 / 60)
    assert [b.position.y for b in goods[0]] == pytest.approx(before, abs=0.01)
    assert world.unpack(rack, pallets, [first]) == [[]]
    with pytest.raises(IndexError):
        world.unpack(rack, pallets, [len(pallets)])
    with pytest.raises(ValueError):
        world.unpack(rack, pallets[1:], [0])

    house = _warehouse(staging_fill=1.0)
    building, racked, staged = world.add_warehouse(house, loose=True)
    assert any(world.unpack(house.racks, racked, range(6)))
    goods = world.unpack_staged(house, staged, range(len(staged)))
    assert len(goods) == len(staged) and any(goods)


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


def test_safety_fence():
    kind = tp.SafetyFenceOpeningKind
    params = tp.SafetyFenceParams.cell(5, 4)
    assert params.closed and params.path == [(-2.5, 2), (2.5, 2), (2.5, -2), (-2.5, -2)]
    door = tp.SafetyFenceOpening(kind.Door, side=0, at=2.5, open=0.5)
    params.openings = [door, tp.SafetyFenceOpening(kind.Gap, side=1, at=2, height=1), tp.SafetyFenceOpening(side=2, width=9)]
    params.infill = tp.SafetyFenceInfill.Clear
    fence = tp.SafetyFence(params)
    assert fence.openings[0] == door
    assert [o.kind for o in fence.openings] == [kind.Door, kind.Gap]  # nine metres do not fit in five
    assert fence.params.openings == fence.openings
    assert "Door" in repr(door) and "open=0.5" in repr(door)
    assert (-2.5, 2) in fence.posts
    assert len(fence.colliders()) > len(fence.posts)
    assert max(b.center.y + b.size.y / 2 for b in fence.colliders()) == pytest.approx(params.height)
    scene = tp.Scene()
    scene.add(fence)
    assert fence.parent is scene
    assert {c.name for c in fence.children} >= {"posts", "panels", "panes", "doors"}

    params.path = [(0, 0), (3, 0), (3, -2)]
    params.closed = False
    params.openings = []
    assert len(tp.SafetyFence(params).posts) == 5


def test_guard_rail():
    rail = tp.GuardRail()
    assert rail.params.kind == tp.GuardRailKind.Handrail
    assert rail.params.path == [(-2, 0), (2, 0)]
    params = tp.GuardRailParams()
    gate = tp.GuardRailOpening(at=1.2, gate=True)
    params.openings = [gate, tp.GuardRailOpening(at=3, width=tp.GuardRail.LADDER_OPENING)]
    rail = tp.GuardRail(params)
    assert rail.openings[0] == gate and "gate=True" in repr(gate)
    assert rail.openings[1].width == pytest.approx(0.8)
    assert {c.name for c in rail.children} >= {"rail", "gates"}
    barrier = tp.GuardRail(tp.GuardRailParams.barrier(2))
    assert barrier.params.kind == tp.GuardRailKind.Barrier
    assert max(b.center.y + b.size.y / 2 for b in barrier.colliders()) == pytest.approx(1.1)


@pytest.mark.parametrize("style", list(tp.FenceStyle.__members__.values()), ids=lambda s: s.name)
def test_fence_and_its_gates(style):
    params = tp.FenceParams.plot(style, 8, 6)
    assert params.style == style and params.closed
    assert params.path == [(-4, 3), (4, 3), (4, -3), (-4, -3)]
    params.top = tp.FenceTop.Round
    params.seed = 2**63
    gate = tp.FenceGate(side=0, at=4, width=2, two_leaves=True)
    params.gates = [gate, tp.FenceGate(side=1, width=9), tp.FenceGate(side=2, at=3, flipped=True)]
    fence = tp.Fence(params)
    assert [g.side for g in fence.gates] == [0, 2]  # nine metres do not fit in six
    assert fence.gates[0] == gate and "two_leaves=True" in repr(gate)
    assert fence.params.seed == 2**63
    assert (-4, 3) in fence.posts

    leaves = [c for c in fence.children if c.name == "gate leaf"]
    shut = [leaf.rotation.y for leaf in leaves]
    boxes = fence.colliders()
    fence.swing(0, 1)
    assert fence.gates[0].open == 1
    turned = [abs(leaf.rotation.y - before) for leaf, before in zip(leaves, shut)]
    assert turned == pytest.approx([math.radians(100), math.radians(100), 0], abs=1e-3)
    assert max(a.center.distance_to(b.center) for a, b in zip(boxes, fence.colliders())) > 0.5
    with pytest.raises(IndexError):
        fence.swing(2, 1)


def _with_door(opened):
    params = tp.SafetyFenceParams()
    params.openings = [tp.SafetyFenceOpening(at=3, width=1.4, open=opened)]
    return tp.SafetyFence(params)


def _with_gate(opened):
    params = tp.FenceParams.of(tp.FenceStyle.Board)
    params.gates = [tp.FenceGate(at=4, width=1.4, open=opened)]
    return tp.Fence(params)


@needs_physx
@pytest.mark.parametrize("make", [_with_door, _with_gate])
@pytest.mark.parametrize("opened", [0, 1])
def test_a_ball_goes_through_an_open_door_only(make, opened):
    fence = make(opened)
    fence.position.set(4, 0, 1)
    world = tp.PhysxWorld()
    world.add_collider_boxes(fence, fence.colliders())
    ball = tp.Mesh(tp.SphereGeometry(0.2), tp.MeshStandardMaterial())
    ball.position.set(4, 1, 3)
    world.add(ball, 300.0).set_linear_velocity(tp.Vector3(0, 0, -6))
    for _ in range(40):
        world.step(1 / 60)
    assert (ball.position.z < 0) == bool(opened)


def _hall(**settings):
    params = tp.FactoryHallParams()
    params.bays = 2
    params.span = 12
    for name, value in settings.items():
        assert hasattr(params, name)
        setattr(params, name, value)
    return tp.FactoryHall(params)


def _hall_gate(at):
    return tp.FactoryHallOpening(tp.FactoryHallOpeningKind.Gate, tp.FactoryHallSide.Front, at=at)


@pytest.mark.parametrize("params, name, make", [
    (tp.FactoryHallParams, "openings", _hall_gate),
    (tp.SafetyFenceParams, "openings", lambda at: tp.SafetyFenceOpening(at=at)),
    (tp.GuardRailParams, "openings", lambda at: tp.GuardRailOpening(at=at)),
    (tp.FenceParams, "gates", lambda at: tp.FenceGate(at=at)),
], ids=["hall", "safety fence", "rail", "fence"])
def test_the_lists_in_params_are_copies(params, name, make):
    p = params()
    setattr(p, name, [make(1), make(2)])
    kept = getattr(p, name)
    setattr(p, name, [make(7), make(8)])  # as many, so that they take the place of the first ones
    assert [each.at for each in kept] == [1, 2]
    kept[0].at = 5
    assert [each.at for each in getattr(p, name)] == [7, 8]
    setattr(p, name, kept + [make(3)])
    assert [each.at for each in getattr(p, name)] == [5, 2, 3]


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
