import gc
import math

import pytest
import threepp as tp

DT = 1 / 60


def _warehouse():
    params = tp.WarehouseParams()
    params.length, params.width, params.docks, params.staging_fill = 18, 30, 2, 0.0
    warehouse = tp.Warehouse(params)
    warehouse.update_matrix_world(True)
    return warehouse


def _place(warehouse, occupied, level):
    places = warehouse.racks.places
    return next(l for l in warehouse.locations if l.level == level and places[l.place].occupied == occupied)


def test_a_pose_moves_the_forks():
    truck = tp.ReachTruck(paint=0x2A6B8F, number="12")
    pose = truck.pose()
    pose.lift, pose.reach, pose.shift = 5.0, 9.0, 0.02
    truck.set_pose(pose)
    assert truck.pose().lift == pytest.approx(5.0)
    assert truck.pose().reach == pytest.approx(tp.ReachTruck.REACH)  # no further
    assert truck.mast_height(5.0) > truck.mast_height()
    assert tp.Box3().set_from_object(truck).get_size().y == pytest.approx(truck.mast_height(5.0), abs=0.05)
    assert {"body", "mast", "forks"} <= truck.colliders().keys()


def test_the_pilot_uses_the_eyes_it_is_given():
    warehouse = _warehouse()
    pilot = tp.ReachTruckPilot(warehouse)
    assert not pilot.fetch("99-99-9-9")
    asked = []
    pilot.eyes.pallet = lambda place: asked.append(place)  # nothing anywhere
    code = _place(warehouse, True, 0).code
    assert pilot.fetch(code) and pilot.busy
    place = warehouse.find(code)
    state = tp.ReachTruckPilot.State(tp.Vector3(place.stand[0], 0, place.stand[1]), place.heading)
    controls = pilot.step(state, DT)
    assert isinstance(controls, tp.ReachTruck.Controls)
    # a truck that does just as it is told
    for _ in range(3000):
        if not pilot.busy:
            break
        c = pilot.step(state, DT)
        state.speed, state.pose = c.speed, tp.ReachTruck.Pose(steer=c.steer, reach=c.reach, lift=c.lift, shift=c.shift, tilt=c.tilt)
        spin = -c.speed * math.sin(c.steer) / tp.ReachTruck.WHEELBASE
        ahead = c.speed * math.cos(c.steer) - 0.21 * spin
        state.heading += spin * DT
        p = state.position
        state.position = tp.Vector3(p.x + math.sin(state.heading) * ahead * DT, 0, p.z + math.cos(state.heading) * ahead * DT)
    assert not pilot.busy
    assert pilot.problem == f"there is no pallet at {code}"
    assert asked


@pytest.mark.skipif(not tp.HAS_PHYSX, reason="needs a PhysX build")
def test_it_moves_a_pallet_from_one_place_to_another():
    warehouse = _warehouse()
    scene = tp.Scene()
    scene.add(warehouse)
    world = tp.PhysxWorld()
    _, pallets, _ = world.add_warehouse(warehouse, loose=True)
    truck = tp.ReachTruck()
    scene.add(truck)
    drive = tp.ReachTruckPhysics(world, truck)
    source, target = _place(warehouse, True, 1), _place(warehouse, False, 2)
    drive.place(tp.Vector3(source.stand[0], 0, source.stand[1]), 0.0)
    pilot = tp.ReachTruckPilot(warehouse)
    pilot.eyes = drive.eyes()
    pilot.fetch(source.code)
    pilot.store(target.code)

    t, most = 0.0, 0.0
    while pilot.busy and t < 200:
        drive.input = pilot.step(drive.state(), DT)
        world.step(DT)
        drive.update()
        most = max(most, drive.load)
        t += DT
    assert pilot.problem == ""
    assert not pilot.busy
    moved = pallets[source.place]
    assert moved.position.distance_to(target.position) < 0.03
    assert most > 0.7 * moved.mass
    assert truck.position.distance_to(drive.position) < 0.05
    assert drive.truck is truck

    # The pilot keeps what it sees with, and once both are gone the world goes on without them.
    del drive
    gc.collect()
    pilot.fetch(target.code)
    pilot.step(tp.ReachTruckPilot.State(truck.position), DT)
    del pilot
    gc.collect()
    world.step(DT)
