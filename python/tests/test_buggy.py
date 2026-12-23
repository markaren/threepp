import gc
import math
import weakref

import pytest
import threepp as tp

DT = 1 / 60


def _box(size, at):
    mesh = tp.Mesh(tp.BoxGeometry(*size), tp.MeshStandardMaterial())
    mesh.position.set(*at)
    return mesh


def _ground():
    return _box((400, 1, 400), (0, -0.5, 0))


def _drive(**look):
    drive = tp.BuggyDrive(tp.Buggy(**look))
    drive.add_collider(_ground())
    drive.place(tp.Vector3(0, 0, 0))
    return drive


def _run(drive, seconds, throttle=0.0, steer=0.0):
    drive.input.throttle, drive.input.steer = throttle, steer
    for _ in range(round(seconds / DT)):
        drive.update(DT)


def _meshes(node):
    return (isinstance(node, tp.Mesh)) + sum(_meshes(child) for child in node.children)


def test_what_it_is_made_of():
    car = tp.Buggy()
    bare = tp.Buggy(paint=0x2A6B8F, roof=False, spare_wheel=False, flag=False)
    assert _meshes(car) > 50
    size, less = tp.Box3().set_from_object(car).get_size(), tp.Box3().set_from_object(bare).get_size()
    assert 3.5 < size.z < 4.5
    assert less.y < size.y  # the flag stands highest
    assert tp.Buggy.TRACK < less.x < 2.2


def test_a_pose_moves_the_wheels():
    car = tp.Buggy()
    assert car.hub(tp.Buggy.Corner.FrontLeft).y == pytest.approx(tp.Buggy.HUB_HEIGHT, abs=0.005)
    pose = car.pose()
    wheels = pose.wheels
    wheels[tp.Buggy.Corner.FrontLeft.value].lift = 0.1
    wheels[0].steer = wheels[1].steer = 0.3
    pose.wheels = wheels
    pose.brake = 1.0
    car.set_pose(pose)
    assert car.hub(tp.Buggy.Corner.FrontLeft).y == pytest.approx(tp.Buggy.HUB_HEIGHT + 0.1, abs=0.01)
    assert car.hub(tp.Buggy.Corner.RearRight).y == pytest.approx(tp.Buggy.HUB_HEIGHT, abs=0.005)
    assert car.steering_wheel_angle > 1.0  # the steering wheel turns more than the wheels
    assert car.pose().brake == 1.0
    car.headlights = True
    assert car.headlights


def test_shades_the_ground_it_is_given():
    car, sand = tp.Buggy(), tp.MeshStandardMaterial()
    car.shade(sand)
    car.shade(sand)  # once is enough
    with pytest.raises(TypeError):
        car.shade(tp.Mesh(tp.PlaneGeometry(1, 1), sand))


def test_drives_and_steers_and_brakes():
    drive = _drive()
    _run(drive, 1.0)
    at = drive.car.position
    assert math.hypot(at.x, at.z) < 0.005 and abs(at.y) < 0.03  # it settles on its springs
    assert drive.dynamics.wheels_on_ground == 4
    assert sum(w.load for w in drive.dynamics.wheels) == pytest.approx(tp.Buggy.MASS * 9.81, rel=0.02)

    _run(drive, 3.0, throttle=1.0)
    assert drive.dynamics.speed > 8
    assert drive.car.position.z > 10
    assert abs(drive.heading) < 0.02
    _run(drive, 1.0, throttle=0.3, steer=0.4)
    assert drive.heading > 0.1  # to the left, +x
    drive.input = tp.BuggyInput(throttle=-1.0)
    for _ in range(150):
        drive.update(DT)
    assert drive.dynamics.speed < 2


def test_settings_change_how_it_drives():
    slow = tp.BuggyDrive(tp.Buggy(), tp.BuggyDynamics.Settings(top_speed=5.0))
    slow.add_collider(_ground())
    slow.place(tp.Vector3(0, 0, 0))
    _run(slow, 5.0, throttle=1.0)
    assert 3.5 < slow.dynamics.speed < 5.5
    slow.dynamics.settings.top_speed = 20.0
    _run(slow, 5.0, throttle=1.0)
    assert slow.dynamics.speed > 8


def test_steers_to_a_place():
    drive = _drive()
    goal = tp.Vector3(14, 0, 35)
    nearest = math.inf
    for _ in range(round(9 / DT)):
        car = drive.car.position
        nearest = min(nearest, math.hypot(goal.x - car.x, goal.z - car.z))
        if car.z > goal.z:
            break
        drive.input = tp.BuggyInput(0.4 if drive.dynamics.speed < 7 else 0.0, drive.dynamics.steer_to(goal))
        drive.update(DT)
    assert nearest < 1.0


def test_colliders_that_nothing_else_keeps():
    # one after the other they may well be at the same address
    drive = tp.BuggyDrive(tp.Buggy())
    for x in (-300, 0, 300):
        drive.add_collider(_box((200, 1, 200), (x, -0.5, 0)))
    for x in (-300, 0, 300):
        drive.place(tp.Vector3(x, 0, 0))
        _run(drive, 1.0)
        assert abs(drive.car.position.y) < 0.03


def test_the_android_drives_it():
    ground = _ground()
    drive = _drive()
    model = tp.HumanoidModel.create()
    controller = tp.CharacterController()
    controller.add_collider(ground)
    controller.add_vehicle(drive)
    controller.teleport(tp.Vector3(2.2, 0, 1.0), -1.6)
    animator = tp.HumanoidAnimator.create(model)
    animator.set_ground(controller)
    controller.place(model)
    animator.reset(controller.motion())

    def step(**keys):
        controller.update(DT, **keys)
        drive.update(DT)
        controller.place(model)
        animator.update(DT, controller.motion())

    def until(so, seconds, **keys):
        for _ in range(round(seconds / DT)):
            if so():
                return True
            step(**keys)
        return so()

    assert controller.vehicle is None
    assert controller.vehicle_in_reach is drive
    step(use=True)
    assert controller.vehicle is drive
    assert until(lambda: controller.driving, 12)
    for _ in range(180):
        step(forward=1.0)
    assert drive.car.position.z > 10
    assert (controller.position - drive.car.position).length() < 1.5
    step(use=True)
    assert until(lambda: controller.vehicle is None, 10)
    assert controller.grounded and not controller.driving
    assert controller.position.y == pytest.approx(0.0, abs=0.02)

    controller.take_wheel(drive)
    assert controller.driving
    controller.teleport(tp.Vector3(9, 0, 9))
    assert controller.vehicle is None


def test_dust_asks_python_how_dusty_it_is():
    drive = _drive()
    asked = []

    def ground(place):
        asked.append(place.z)
        return 1.0

    dust = tp.BuggyDust(color=0xA08C6E, ground=ground)
    dust.wind = tp.Vector3(1, 0, 0)
    assert dust.wind.x == 1 and dust.amount == 1
    drive.input.throttle = 1.0
    for _ in range(120):
        drive.update(DT)
        dust.update(DT, drive.dynamics)
    assert asked and all(-3 < z < drive.car.position.z + 3 for z in asked)
    dust.clear()


def test_what_is_in_use_is_kept():
    drive = _drive()
    car = drive.car
    assert drive.car is car
    watched = weakref.ref(car)
    del car
    gc.collect()
    assert watched() is not None  # by the drive
    controller = tp.CharacterController()
    controller.add_vehicle(drive)
    drive = weakref.ref(drive)
    gc.collect()
    assert drive() is not None  # by the controller
    controller.take_wheel(drive())
    controller.update(DT, forward=1.0)
    drive().update(DT)


@pytest.mark.skipif(not tp.HAS_PHYSX, reason="needs a PhysX build")
def test_in_a_physx_world_it_pushes_things_about():
    world = tp.PhysxWorld()
    world.add_static(_ground())
    crates = [_box((0.7, 0.7, 0.7), (x, 0.35, 20)) for x in (-0.8, 0.0, 0.8)]
    for crate in crates:
        world.add(crate, density=60.0)
    car = tp.Buggy()
    drive = tp.BuggyPhysics(world, car)
    drive.place(tp.Vector3(0, 0, 0))
    assert drive.body.mass == pytest.approx(tp.Buggy.MASS)
    drive.input.throttle = 1.0
    for _ in range(270):
        world.step(DT)
        drive.update()
    assert car.position.z > 21
    assert drive.dynamics.speed > 5
    assert all(crate.position.z > 20.5 or abs(crate.position.x) > 1.5 for crate in crates)

    # once it is no longer driven it is out of the world, and the world goes on
    del drive
    gc.collect()
    where = car.position.z
    for _ in range(30):
        world.step(DT)
    assert car.position.z == where


@pytest.mark.skipif(not tp.HAS_PHYSX, reason="needs a PhysX build")
def test_the_android_drives_it_in_a_physx_world():
    ground = _ground()
    world = tp.PhysxWorld()
    world.add_static(ground)
    drive = tp.BuggyPhysics(world, tp.Buggy())
    drive.place(tp.Vector3(0, 0, 0))
    controller = tp.CharacterController()
    controller.add_collider(ground)
    controller.add_vehicle(drive)
    controller.teleport(tp.Vector3(2.2, 0, 1.0), -1.6)

    def step(**keys):
        controller.update(DT, **keys)
        world.step(DT)
        drive.update()

    step(use=True)
    for _ in range(round(12 / DT)):
        if controller.driving:
            break
        step()
    assert controller.driving and controller.vehicle is drive
    for _ in range(180):
        step(forward=1.0)
    assert drive.car.position.z > 10
