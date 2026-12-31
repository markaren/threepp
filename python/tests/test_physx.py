"""PhysX rigid-body world. Skips on a build without the omniverse-physx-sdk.

Physics is pure CPU here — no canvas or renderer needed, so these run headless
anywhere the module was built with PhysX.
"""
import gc

import numpy as np
import pytest
import threepp as tp

pytestmark = pytest.mark.skipif(not tp.HAS_PHYSX, reason="built without the PhysX backend")


def box(size=1.0):
    m = tp.Mesh(tp.BoxGeometry(size, size, size), tp.MeshStandardMaterial())
    return m


def test_static_floor_stops_fall():
    world = tp.PhysxWorld()
    floor = tp.Mesh(tp.BoxGeometry(20, 1, 20), tp.MeshStandardMaterial())
    floor.position.set(0, -0.5, 0)  # top face at y=0
    world.add_static(floor)
    b = box()
    b.position.set(0, 5, 0)
    world.add(b, density=100)
    for _ in range(240):  # 4 s — plenty to settle
        world.step(1 / 60)
    assert b.position.y == pytest.approx(0.5, abs=0.15), "box should rest on the floor (centre ~0.5)"


def test_kinematic_follows_target_and_ignores_gravity():
    world = tp.PhysxWorld()
    b = box()
    b.position.set(0, 5, 0)
    body = world.add(b, density=10)
    body.set_kinematic(True)
    body.set_kinematic_target(tp.Vector3(3, 5, 0))
    for _ in range(30):
        world.step(1 / 60)
    assert b.position.x == pytest.approx(3.0, abs=0.1)
    assert b.position.y == pytest.approx(5.0, abs=0.05), "kinematic body must not fall"


def test_removed_body_raises():
    world = tp.PhysxWorld()
    a = world.add(box(), density=10)
    other = box()
    other.position.set(3, 0, 0)
    b = world.add(other, density=10)
    world.remove(a)
    uses = (
        lambda: a.position,
        lambda: a.quaternion,
        lambda: a.is_dynamic,
        lambda: a.mass,
        lambda: a.linear_velocity,
        lambda: a.set_pose(tp.Vector3()),
        lambda: a.add_force(tp.Vector3(1, 0, 0)),
        # a removed body must not read as "the world" and weld b to it
        lambda: tp.Joint(world, a, b, tp.Vector3()),
    )
    for use in uses:
        with pytest.raises(RuntimeError, match="removed"):
            use()
    world.remove(a)  # a second remove does nothing
    world.step(1 / 60)


def test_substep_callback_fires():
    world = tp.PhysxWorld()
    b = box()
    b.position.set(0, 5, 0)
    world.add(b, density=10)
    calls = {"n": 0}
    world.on_pre_substep(lambda dt: calls.__setitem__("n", calls["n"] + 1))
    for _ in range(10):
        world.step(1 / 60)
    assert calls["n"] == 10, "pre-substep callback should fire once per fixed substep"


def test_substep_callback_removes_itself():
    # A hook may take itself out while it runs. The world lets go of it at the
    # end of that pass, inside step(), which runs without the GIL.
    world = tp.PhysxWorld()
    b = box()
    b.position.set(0, 5, 0)
    world.add(b, density=10)
    calls = {"once": 0, "always": 0}
    handle = {}

    def once(dt):
        calls["once"] += 1
        world.remove_substep_callback(handle["h"])

    handle["h"] = world.on_pre_substep(once)
    world.on_pre_substep(lambda dt: calls.__setitem__("always", calls["always"] + 1))
    for _ in range(5):
        world.step(1 / 60)
    assert calls["once"] == 1, "a hook that removed itself must not run again"
    assert calls["always"] == 5, "the hook after it must still run on every substep"


def test_instanced_bodies():
    world = tp.PhysxWorld()
    im = tp.InstancedMesh(tp.BoxGeometry(1, 1, 1), tp.MeshStandardMaterial(), 8)
    for i in range(8):
        mtx = tp.Matrix4()  # identity
        mtx.set_position(i * 2.0, 5.0 + i, 0.0)
        im.set_matrix_at(i, mtx)
    im.instance_matrix_needs_update()
    bodies = world.add_instanced(im, density=50)
    assert len(bodies) == 8
    y_before = bodies[0].position.y
    for _ in range(60):
        world.step(1 / 60)
    assert bodies[0].position.y < y_before, "instances should have fallen"


# --- The vehicle. The physics of it is tests/extras/PhysxVehicle_test.cpp's; here, that the
# binding reaches it: a car on a slab that climbs 10 % towards +z, nose uphill.

def car_on_a_grade(**settings):
    """(world, vehicle, moved): moved() is how far the chassis has gone along the slab (m)."""
    import math
    a = math.atan(0.10)
    tilt = tp.Quaternion()
    tilt.set_from_axis_angle(tp.Vector3(1, 0, 0), -a)
    up = np.array([0.0, math.cos(a), -math.sin(a)])
    slab = tp.Mesh(tp.BoxGeometry(60, 1, 400), tp.MeshStandardMaterial())
    slab.quaternion.set(tilt.x, tilt.y, tilt.z, tilt.w)
    slab.position.set(*(-0.5 * up))
    world = tp.PhysxWorld()
    world.add_static(slab)
    veh = tp.PhysxVehicle(world, position=tp.Vector3(*(0.996 * up)), rotation=tilt, **settings)   # at its ride height
    start = np.array([veh.position.x, veh.position.y, veh.position.z])

    def moved():
        d = np.array([veh.position.x, veh.position.y, veh.position.z]) - start
        return float(np.linalg.norm(d - up * (d @ up)))
    return world, veh, moved


def test_vehicle_engine_brake_torque_is_a_setting_and_a_property():
    world, veh, _ = car_on_a_grade(engine_brake_torque=40.0)
    assert veh.engine_brake_torque == 40.0
    veh.engine_brake_torque = 75.0
    assert veh.engine_brake_torque == 75.0
    veh.engine_brake_torque = -5.0
    assert veh.engine_brake_torque == 0.0, "a torque that drives is not an engine's brake"


# --- Soft bodies (deformable volumes). GPU-only: PhysX cooks and solves these on
# CUDA, so the world needs gpu_dynamics and the box gets skipped on a CPU-only
# machine rather than failing there.

@pytest.fixture
def gpu_world():
    """One GPU world, torn down before the next test asks for one.

    PhysX allows exactly one PxFoundation per process, so a world that outlives
    its test takes the whole rest of the file down with it -- which is what a
    plain local variable does the moment a test fails and pytest keeps the
    frame alive for the traceback.
    """
    try:
        world = tp.PhysxWorld(gpu_dynamics=True)
    except Exception as e:                       # no CUDA device / no GPU PhysX build
        pytest.skip(f"no GPU PhysX: {e}")
    yield world
    del world
    gc.collect()


def test_soft_body_falls_and_deforms(gpu_world):
    world = gpu_world
    floor = tp.Mesh(tp.BoxGeometry(10, 1, 10), tp.MeshStandardMaterial())
    floor.position.set(0, -0.5, 0)
    world.add_static(floor)
    m = box(0.5)
    m.position.set(0, 2, 0)
    sb = world.add_soft_body(m, voxel_resolution=6, solver_iterations=15)
    p0 = sb.sim_positions()
    for _ in range(60):
        world.step(1 / 60)
    p1 = sb.sim_positions()
    assert p1[:, 1].mean() < p0[:, 1].mean() - 0.5, "soft body did not fall"
    # A rigid drop would move every vertex by the same amount; a deformable one
    # does not, which is the only thing that distinguishes it here.
    assert float(np.ptp((p1 - p0)[:, 1])) > 1e-4, "every vertex moved identically — that is a rigid body"


def test_remove_soft_body_invalidates_handle(gpu_world):
    world = gpu_world
    m = box(0.5)
    sb = world.add_soft_body(m, voxel_resolution=6, solver_iterations=10)
    world.remove_soft_body(sb)
    with pytest.raises(RuntimeError):
        sb.sim_positions()


def test_spherical_joint_twist_range_bounds_a_spin():
    """A ball joint's swing cone alone lets the child spin about its own axis (a ragdoll's arm turning round in
    its socket); twist_lower / twist_upper bound that spin, and left equal keep it free."""
    def twist_after_spin(limited_twist):
        world = tp.PhysxWorld(gravity=tp.Vector3(0, 0, 0))
        base = box(0.2)
        arm = tp.Mesh(tp.CapsuleGeometry(0.05, 0.3), tp.MeshStandardMaterial())
        arm.position.set(0, 0.3, 0)
        a, b = world.add_static(base), world.add(arm, density=1000)
        p = tp.Joint.Params()
        p.type = tp.Joint.Type.SPHERICAL
        p.limited = True
        p.cone_y = p.cone_z = 0.5
        if limited_twist:
            p.twist_lower, p.twist_upper = -0.4, 0.4
        s = np.sqrt(0.5)                                     # the frame's X turned onto +Y, the arm's axis
        j = tp.Joint(world, a, b, tp.Vector3(0, 0.1, 0), tp.Quaternion(0, 0, s, s), p)
        b.angular_velocity = tp.Vector3(0, 6.0, 0)           # a spin about the arm's own axis
        for _ in range(24):                                  # 0.4 s: 2.4 rad if nothing stops it
            world.step(1 / 60)
        q = arm.quaternion
        twist = abs(2.0 * np.arctan2(q.y, q.w))
        del j
        return twist

    assert twist_after_spin(False) > 1.5
    assert twist_after_spin(True) < 0.5


def test_joint_between_articulation_links_closes_a_loop():
    """tp.Joint takes ArticulationLinks: a ball joint between two links of one articulation closes a
    four-bar loop (two bars hanging from a fixed base, a coupler hinged to the first) and holds it
    closed while the loop swings; without the joint the coupler's free end leaves the second bar."""
    def gap_after_swing(closed):
        world = tp.PhysxWorld(gravity=tp.Vector3(4.0, -9.81, 0), fixed_timestep=1 / 240, max_substeps=16)
        art = world.create_articulation(True, 32, True)
        mat = tp.MeshStandardMaterial()

        def bar(sx, sy, x, y):
            m = tp.Mesh(tp.BoxGeometry(sx, sy, 0.05), mat)
            m.position.set(x, y, 0)
            m.update_matrix_world()
            return m
        base = art.add_link(bar(1.2, 0.1, 0.5, 0.05), None, 1000.0)
        left = art.add_link(bar(0.05, 1.0, 0.0, -0.5), base, 500.0, [0, 0, 1], [0, 0, 0])
        right = art.add_link(bar(0.05, 1.0, 1.0, -0.5), base, 500.0, [0, 0, 1], [1, 0, 0])
        coupler = art.add_link(bar(1.0, 0.05, 0.5, -1.0), left, 500.0, [0, 0, 1], [0, -1, 0])
        art.finalize()
        j = None
        if closed:
            p = tp.Joint.Params()
            p.type = tp.Joint.Type.SPHERICAL
            j = tp.Joint(world, coupler, right, tp.Vector3(1, -1, 0), tp.Quaternion(), p)

        def point(link, local):
            v = tp.Vector3(*local)
            v.apply_quaternion(link.quaternion)
            p = link.position
            return np.array([p.x + v.x, p.y + v.y, p.z + v.z])
        worst, moved = 0.0, 0.0
        for _ in range(120):                                  # 2 s
            world.step(1 / 60)
            worst = max(worst, float(np.linalg.norm(point(coupler, (0.5, 0, 0)) - point(right, (0, -0.5, 0)))))
            moved = max(moved, abs(right.position.x - 1.0))
        del j
        return worst, moved

    gap, moved = gap_after_swing(True)
    assert moved > 0.1, "the loop should swing under the sideways gravity"
    assert gap < 0.005, f"the ball joint should hold the loop closed (gap {gap * 1000:.1f} mm)"
    assert gap_after_swing(False)[0] > 0.05, "without the joint the coupler leaves the second bar"


@pytest.mark.parametrize("tolerance, slack", [(None, 0.025), (0.0, 0.0), (0.01, 0.01)])
def test_distance_joint_tolerance_is_the_slack_before_it_pulls(tolerance, slack):
    """A weight on a springy tether hangs at length + tolerance + weight / stiffness."""
    world = tp.PhysxWorld(fixed_timestep=1 / 1200, max_substeps=1)
    ball = tp.Mesh(tp.SphereGeometry(0.02), tp.MeshBasicMaterial())
    ball.position.set(0, 5, 0)
    body = world.add(ball, density=1 / (4 / 3 * np.pi * 0.02**3))
    body.set_linear_damping(5)
    p = tp.Joint.Params()
    assert p.tolerance is None
    p.type, p.upper, p.stiffness, p.damping = tp.Joint.Type.DISTANCE, 0.25, 2000.0, 40.0
    p.tolerance = tolerance
    joint = tp.Joint(world, None, body, tp.Vector3(0, 5, 0), params=p)
    for _ in range(3600):
        world.step(1 / 1200)
    assert joint.position == pytest.approx(0.25 + slack + body.mass * 9.81 / 2000, abs=5e-4)


def test_joint_refuses_a_negative_tolerance():
    world = tp.PhysxWorld()
    body = world.add(box())
    p = tp.Joint.Params()
    p.type, p.upper, p.tolerance = tp.Joint.Type.DISTANCE, 1.0, -0.01
    with pytest.raises(ValueError):
        tp.Joint(world, None, body, tp.Vector3(), params=p)


@pytest.mark.parametrize("kind, default", [("body", 100), ("link", 50)])
def test_max_angular_velocity_caps_the_spin(kind, default):
    """A torque takes a rod up to its cap and no further; raised, the rod goes past the old one."""
    world = tp.PhysxWorld(gravity=tp.Vector3(0, 0, 0), fixed_timestep=1 / 600, max_substeps=1)
    rod = tp.Mesh(tp.CapsuleGeometry(0.01, 0.4), tp.MeshBasicMaterial())
    if kind == "body":
        body = world.add(rod)
    else:
        art = world.create_articulation(fixed_base=False)
        body = art.add_link(rod)
        art.finalize()
    assert body.max_angular_velocity == pytest.approx(default)

    def spin():
        for _ in range(200):  # 1.3 rad/s a step: a link is held before the step's own torque
            body.add_torque(tp.Vector3(0, 0.005, 0))
            world.step(1 / 600)
        return body.angular_velocity.y if kind == "body" else art.root_velocity()[4]

    assert spin() == pytest.approx(default, abs=1.5)
    body.max_angular_velocity = 1000
    assert body.max_angular_velocity == pytest.approx(1000)
    assert default * 1.5 < spin() < 1010
