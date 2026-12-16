"""The TP-UTV example's rig (python/examples/rigs/utv_rig.py) on flat ground: it drives, it turns
the way it is steered, it rolls out of a turn, its drawn suspension follows PhysX's, and a respawn
does not throw it. Pure CPU (no renderer: the stand-in model is only built, never drawn).
"""
import math
import os
import sys

import numpy as np
import pytest
import threepp as tp

pytestmark = pytest.mark.skipif(not tp.HAS_PHYSX, reason="built without the PhysX backend")

RIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "rigs")
sys.path.insert(0, RIGS)

import utv_rig as U  # noqa: E402  (puts examples/utv on the path for its kinematics)

K = U.K


def drive(seconds, throttle=0.0, brake=0.0, steer=0.0, start=(0.0, 0.0, 0.0), heading=0.0, respawn_at=None):
    """A car on a flat slab, driven with fixed inputs: its state after `seconds`, as plain numbers."""
    world = tp.PhysxWorld(fixed_timestep=U.DT)
    slab = tp.Mesh(tp.BoxGeometry(800, 1, 800), tp.MeshStandardMaterial())
    slab.position.set(0, -0.5, 0)
    world.add_static(slab)
    car = U.Utv(world, start, heading)
    vis = U.Visual(car, path=None)
    for i in range(int(seconds / U.DT)):
        if respawn_at is not None and i == int(respawn_at / U.DT):
            car.respawn((100.0, 0.0, -50.0), 1.0)
        car.throttle, car.brake, car.steer = throttle, brake, steer
        car.control()
        world.step(U.DT)
        car.sync()
    vis.pose(car, 1.0)
    pos, q, dy, st, spin = car.drawn(1.0)
    R = K.qmat(q)
    out = dict(pos=pos, kmh=car.kmh, speed_mag=float(np.linalg.norm(car.vel)), yaw_rate=float(car.omega[1]),
               up_y=float(R[1, 1]), roll=math.degrees(math.asin(float(R[1, 0]))), dy=dy, reverse=car.reverse,
               spring_fl=vis.nodes["spring_FL"].scale.y, spring_fr=vis.nodes["spring_FR"].scale.y,
               wheel_fl=np.array([vis.nodes["wheel_FL"].position.x, vis.nodes["wheel_FL"].position.y]))
    return out


def test_settles_at_static_ride():
    s = drive(1.0)
    assert s["pos"][1] == pytest.approx(0.56, abs=0.02)        # the chassis' middle at com_y
    assert np.all(np.abs(s["dy"]) < 0.02)                         # each hub where the model has it


def test_accelerates_and_goes_straight():
    s = drive(4.0, throttle=1.0)
    assert s["kmh"] > 60.0
    assert abs(s["pos"][0]) < 1.0 and s["pos"][2] > 30.0          # ahead is +Z
    assert s["up_y"] > 0.99


def test_steers_left_toward_plus_x_and_rolls_out_of_the_turn():
    s = drive(5.0, throttle=0.45, steer=1.0)
    assert s["yaw_rate"] > 0.2                                    # + about +Y turns +Z toward +X: left
    assert s["roll"] > 1.0                                        # the left (inside) side up
    assert s["spring_fl"] > s["spring_fr"]                        # the inside spring drawn longer


def test_holding_the_brake_at_a_stop_reverses():
    s = drive(3.0, brake=1.0)
    assert s["reverse"]
    assert s["pos"][2] < -1.0


def test_respawn_does_not_throw_the_car():
    s = drive(3.0, respawn_at=1.0)
    assert np.linalg.norm(s["pos"][[0, 2]] - np.array([100.0, -50.0])) < 1.0
    assert s["speed_mag"] < 1.0 and s["up_y"] > 0.99
