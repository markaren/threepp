"""PhysxVehicle's tire_force_height (the roll centre), anti-roll bars and chassis_inertia.

A long-travel car whose centre of mass sits under PhysX's own tyre-force point (the wheel's centre at
full compression) leans INTO a turn and loads its inside wheels. tire_force_height puts the point
where a roll centre is, and the car rolls out of the turn as a car does; the anti-roll bars take
some of that roll; chassis_inertia sets the moments of inertia apart from the collider box.

Pure CPU, headless. One world at a time (PhysX allows one foundation per process): every helper
builds its world, runs it and returns plain numbers.
"""
import math

import pytest
import threepp as tp

pytestmark = pytest.mark.skipif(not tp.HAS_PHYSX, reason="built without the PhysX backend")

DT = 1 / 120
G = 9.81
# A sport side-by-side: 760 kg, centre of mass 0.56 m up, 0.40 m wheels, 0.46 m of travel with
# 0.16 of it taken at rest. PhysX's attachment (the hub at full compression) is 0.14 m OVER the
# centre of mass.
MASS, COM, R, TRAVEL, SAG = 760.0, 0.56, 0.40, 0.46, 0.16
K = MASS * G / 4 / SAG
UTV = dict(chassis_width=1.30, chassis_height=0.44, chassis_length=2.36, chassis_mass=MASS,
           wheelbase=2.30, track_width=1.48, wheel_radius=R, wheel_half_width=0.13, wheel_mass=18.0,
           max_throttle_torque=300.0, max_steer_angle=0.62, tire_friction=1.05,
           longitudinal_stiffness=45000.0, lateral_stiffness=48000.0, suspension_travel=TRAVEL,
           suspension_stiffness=K, suspension_damping=2 * 0.38 * math.sqrt(K * MASS / 4),
           suspension_attachment_y=R + TRAVEL - SAG - COM, chassis_linear_damping=0.03,
           chassis_angular_damping=0.15)


def flat_world():
    world = tp.PhysxWorld(fixed_timestep=DT)
    slab = tp.Mesh(tp.BoxGeometry(400, 1, 400), tp.MeshStandardMaterial())
    slab.position.set(0, -0.5, 0)
    world.add_static(slab)
    return world


def roll_in_a_turn(**kw):
    """Roll (degrees, + = the left side up) and the left and right wheels' loads (N) in a steady
    left turn at about 1 g."""
    world = flat_world()
    car = tp.PhysxVehicle(world, position=tp.Vector3(0, COM + 0.05, 0), **UTV, **kw)
    for i in range(1500):
        car.set_throttle(max(0.0, min(1.0, (12.0 - car.forward_speed) * 0.5 + 0.3)))
        car.set_steer(0.0 if i < 360 else 0.30)          # + steers toward +X, the car's left
        world.step(DT)
    q = car.quaternion
    left_y = 2 * (q.x * q.y + q.w * q.z)                 # the car's +X (its left) rotated: its height
    loads = [car.suspension_force(i) for i in range(4)]
    return math.degrees(math.asin(left_y)), loads[0] + loads[2], loads[1] + loads[3]


def test_physx_own_point_leans_a_long_travel_car_into_the_turn():
    roll, inside, outside = roll_in_a_turn()
    assert roll < -1.0, roll                             # the left (inside) side DOWN
    assert inside > outside


def test_tire_force_height_rolls_it_out_and_loads_the_outside():
    roll, inside, outside = roll_in_a_turn(tire_force_height=0.22)
    assert roll > 3.0, roll
    assert outside > 1.5 * inside


def test_anti_roll_bars_take_some_of_the_roll():
    free, _, _ = roll_in_a_turn(tire_force_height=0.22)
    barred, _, _ = roll_in_a_turn(tire_force_height=0.22, anti_roll_front=5500.0, anti_roll_rear=3000.0)
    assert 0.0 < barred < 0.75 * free, (barred, free)


def pitch_after_a_couple(**kw):
    """The pitch (rad) a car high in the air turns through in 0.2 s under a 1000 N m couple."""
    world = tp.PhysxWorld(fixed_timestep=DT, gravity=tp.Vector3(0, 0, 0))
    car = tp.PhysxVehicle(world, position=tp.Vector3(0, 50.0, 0), **UTV, **kw)
    world.step(DT)
    for _ in range(24):
        p = car.position
        car.add_force_at_pos(tp.Vector3(0, 500.0, 0), tp.Vector3(p.x, p.y, p.z + 1.0))
        car.add_force_at_pos(tp.Vector3(0, -500.0, 0), tp.Vector3(p.x, p.y, p.z - 1.0))
        world.step(DT)
    q = car.quaternion
    return 2.0 * math.asin(abs(q.x))


def test_chassis_inertia_sets_the_pitch_response():
    box = MASS / 12 * (0.44 ** 2 + 2.36 ** 2)            # the collider box's pitch inertia
    own = pitch_after_a_couple()
    heavy = pitch_after_a_couple(chassis_inertia=(2 * box, 560.0, 180.0))
    assert heavy == pytest.approx(0.5 * own, rel=0.06), (heavy, own)


def test_chassis_inertia_must_be_positive():
    world = flat_world()
    with pytest.raises(ValueError):
        tp.PhysxVehicle(world, chassis_inertia=(500.0, 0.0, 180.0))
