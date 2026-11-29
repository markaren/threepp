"""PhysX reduced-coordinate articulations (robots): links, revolute joints, motors.

Skips on a build without the omniverse-physx-sdk. Pure CPU, headless.
"""
import threepp as tp
import pytest

pytestmark = pytest.mark.skipif(not tp.HAS_PHYSX, reason="built without the PhysX backend")


def box(sx, sy, sz, pos):
    m = tp.Mesh(tp.BoxGeometry(sx, sy, sz), tp.MeshStandardMaterial())
    m.position.set(*pos)
    return m


def test_two_link_arm_reaches_drive_targets():
    # Fixed-base 2-link arm in zero gravity: the PD drives should bring each joint
    # to its commanded angle (steady-state == target when there's no external load).
    world = tp.PhysxWorld(gravity=tp.Vector3(0, 0, 0))
    art = world.create_articulation(fixed_base=True)
    base = art.add_link(box(0.2, 0.2, 0.2, (0, 2, 0)))
    link1 = art.add_link(box(1.0, 0.2, 0.2, (0.5, 2, 0)), parent=base,
                         axis=(0, 0, 1), anchor=(0.0, 2, 0),
                         lower=-1.6, upper=1.6, stiffness=2e4, damping=2e3, max_force=1e7)
    link2 = art.add_link(box(1.0, 0.2, 0.2, (1.5, 2, 0)), parent=link1,
                         axis=(0, 0, 1), anchor=(1.0, 2, 0),
                         lower=-1.6, upper=1.6, stiffness=2e4, damping=2e3, max_force=1e7)
    art.finalize()

    link1.set_drive_target(0.5)
    link2.set_drive_target(-0.3)
    for _ in range(300):  # 5 s — overdamped drive settles well within this
        world.step(1 / 60)

    assert link1.joint_position == pytest.approx(0.5, abs=0.05)
    assert link2.joint_position == pytest.approx(-0.3, abs=0.05)


def test_fixed_joint_welds_and_takes_no_dof():
    # base -fixed- arm -revolute- tip, under gravity. The weld holds its 1 m cantilever and adds a
    # link but no DOF, so the one joint in the batched I/O is the hinge past it.
    world = tp.PhysxWorld(gravity=tp.Vector3(0, -9.81, 0))
    art = world.create_articulation(fixed_base=True)
    base = art.add_link(box(0.2, 0.2, 0.2, (0, 3, 0)))
    arm = art.add_link(box(1.0, 0.2, 0.2, (0.6, 3, 0)), parent=base, joint_type="fixed",
                       axis=(0, 0, 1), anchor=(0.1, 3, 0))
    tip = art.add_link(box(0.4, 0.2, 0.2, (1.3, 3, 0)), parent=arm,
                       axis=(0, 0, 1), anchor=(1.1, 3, 0),
                       lower=-1.6, upper=1.6, stiffness=2e4, damping=2e3, max_force=1e7)
    art.finalize()

    assert len(art.links) == 3
    assert len(art.joint_positions()) == 1

    art.set_drive_targets([0.5])
    for _ in range(300):
        world.step(1 / 60)

    assert tip.joint_position == pytest.approx(0.5, abs=0.05)
    assert arm.position.x == pytest.approx(0.6, abs=1e-3)
    assert arm.position.y == pytest.approx(3.0, abs=1e-3)


@pytest.mark.parametrize("name", ["fix", "Fixed", "hinge", ""])
def test_unknown_joint_type_raises(name):
    # A name the joint switch does not know must not become a revolute joint: a link meant to be
    # rigid would swing free. Refused before the link exists, so the articulation stays usable.
    world = tp.PhysxWorld()
    art = world.create_articulation(fixed_base=True)
    base = art.add_link(box(0.2, 0.2, 0.2, (0, 2, 0)))
    with pytest.raises(RuntimeError, match="joint_type"):
        art.add_link(box(1.0, 0.2, 0.2, (0.6, 2, 0)), parent=base, joint_type=name,
                     axis=(0, 0, 1), anchor=(0.1, 2, 0))
    assert len(art.links) == 1
    art.finalize()


def test_free_joint_swings_under_gravity():
    # A horizontal arm on a free (undriven) hinge must swing down under gravity.
    world = tp.PhysxWorld(gravity=tp.Vector3(0, -9.81, 0))
    art = world.create_articulation(fixed_base=True)
    base = art.add_link(box(0.2, 0.2, 0.2, (0, 3, 0)))
    arm = art.add_link(box(1.0, 0.2, 0.2, (0.5, 3, 0)), parent=base,
                       axis=(0, 0, 1), anchor=(0.0, 3, 0))  # no stiffness → free
    art.finalize()

    # A frictionless free joint is an undamped pendulum: it swings far, then back through
    # ~its start. Assert on the PEAK swing over the trajectory, not the final angle (which
    # oscillates and can land near the start at any given sample).
    start = arm.joint_position
    max_swing = 0.0
    for _ in range(120):
        world.step(1 / 60)
        max_swing = max(max_swing, abs(arm.joint_position - start))
    assert max_swing > 0.5, "free joint should swing far under gravity"


def test_drive_holds_against_gravity():
    # A strong PD drive holding target=0 keeps the arm horizontal despite gravity
    # (only a tiny steady-state sag).
    world = tp.PhysxWorld(gravity=tp.Vector3(0, -9.81, 0))
    art = world.create_articulation(fixed_base=True)
    base = art.add_link(box(0.2, 0.2, 0.2, (0, 3, 0)))
    arm = art.add_link(box(1.0, 0.2, 0.2, (0.5, 3, 0)), parent=base,
                       axis=(0, 0, 1), anchor=(0.0, 3, 0),
                       lower=-2, upper=2, stiffness=1e5, damping=1e4, max_force=1e7)
    art.finalize()
    arm.set_drive_target(0.0)
    for _ in range(180):
        world.step(1 / 60)
    assert abs(arm.joint_position) < 0.1, "drive should hold the arm near horizontal"


def test_link_impulse_is_timestep_invariant():
    # PhysX takes no impulse on an articulation link ("The force modes eIMPULSE and
    # eVELOCITY_CHANGE can not be applied to articulation links"), so add_impulse goes
    # in as force = impulse / fixed_timestep for the single substep that consumes it.
    # What makes that an impulse rather than a force is that the velocity it imparts is
    # INDEPENDENT of the timestep, where the same call as a force halves when dt does.
    def kick(dt, how, mag):
        world = tp.PhysxWorld(gravity=tp.Vector3(0, 0, 0), fixed_timestep=dt)
        art = world.create_articulation(fixed_base=True)
        base = art.add_link(box(0.2, 0.2, 0.2, (0, 2, 0)))
        arm = art.add_link(box(1.0, 0.2, 0.2, (0.5, 2, 0)), parent=base,
                           axis=(0, 0, 1), anchor=(0.0, 2, 0))  # free hinge, no drive
        art.finalize()
        getattr(arm, how)(tp.Vector3(0, mag, 0))  # straight up, at the far end
        world.step(dt)                            # exactly one substep
        return arm.joint_velocity

    j = kick(1 / 60, "add_impulse", 20.0)
    assert abs(j) > 0.1, "an impulse on the link must spin the joint"
    # The same impulse over half the step must impart the same velocity.
    assert kick(1 / 120, "add_impulse", 20.0) == pytest.approx(j, rel=0.02)
    # And it must equal the force carrying that momentum through one step, J/dt.
    assert kick(1 / 60, "add_force", 20.0 * 60.0) == pytest.approx(j, rel=0.02)
    # A force, unlike an impulse, delivers only half of it in half the step.
    assert kick(1 / 120, "add_force", 20.0 * 60.0) == pytest.approx(j / 2, rel=0.02)


def test_root_link_has_no_joint():
    world = tp.PhysxWorld()
    art = world.create_articulation(fixed_base=True)
    base = art.add_link(box(0.2, 0.2, 0.2, (0, 1, 0)))
    art.finalize()
    assert base.is_root
    with pytest.raises(RuntimeError):
        _ = base.joint_position


def test_free_floating_base_falls():
    # A non-fixed articulation should fall as a whole under gravity.
    world = tp.PhysxWorld(gravity=tp.Vector3(0, -9.81, 0))
    art = world.create_articulation(fixed_base=False)
    base = art.add_link(box(0.4, 0.2, 0.4, (0, 5, 0)), density=200)
    art.add_link(box(0.6, 0.15, 0.15, (0.5, 5, 0)), parent=base,
                 axis=(0, 0, 1), anchor=(0.2, 5, 0), stiffness=500, damping=50)
    art.finalize()
    y0 = base.position.y
    for _ in range(60):
        world.step(1 / 60)
    assert base.position.y < y0 - 1.0, "free-floating articulation should fall"


def _arm(finalize=True):
    """(world, articulation): a fixed base and two driven hinges, so two DOF."""
    world = tp.PhysxWorld(gravity=tp.Vector3(0, 0, 0))
    art = world.create_articulation(fixed_base=True)
    base = art.add_link(box(0.2, 0.2, 0.2, (0, 2, 0)))
    link1 = art.add_link(box(1.0, 0.2, 0.2, (0.5, 2, 0)), parent=base,
                         axis=(0, 0, 1), anchor=(0.0, 2, 0),
                         lower=-1.6, upper=1.6, stiffness=2e4, damping=2e3, max_force=1e7)
    art.add_link(box(1.0, 0.2, 0.2, (1.5, 2, 0)), parent=link1,
                 axis=(0, 0, 1), anchor=(1.0, 2, 0),
                 lower=-1.6, upper=1.6, stiffness=2e4, damping=2e3, max_force=1e7)
    if finalize:
        art.finalize()
    return world, art


@pytest.mark.parametrize("count", [0, 1, 3])
def test_drive_targets_of_the_wrong_length_raise(count):
    # The C++ side took as many values as it had joints and dropped the rest, so a target array
    # one short left the last joint undriven and said nothing.
    world, art = _arm()
    with pytest.raises(ValueError, match=rf"set_drive_targets: expected 2 values.*got {count}"):
        art.set_drive_targets([0.1] * count)
    art.set_drive_targets([0.1, -0.2])  # one per DOF is what it takes


@pytest.mark.parametrize("count", [0, 1, 3])
def test_joint_positions_of_the_wrong_length_raise(count):
    world, art = _arm()
    with pytest.raises(ValueError, match=rf"set_joint_positions: expected 2 values.*got {count}"):
        art.set_joint_positions([0.3] * count)
    art.set_joint_positions([0.3, -0.4])
    assert art.joint_positions() == pytest.approx([0.3, -0.4], abs=1e-4)


def test_joint_positions_before_finalize_still_say_finalize_first():
    world, art = _arm(finalize=False)
    with pytest.raises(RuntimeError, match="finalize"):
        art.set_joint_positions([0.0, 0.0])
    art.finalize()


def test_dof_order_needs_a_finalized_articulation():
    # PhysX numbers the links once the articulation is in a scene; before that every rank was 0.
    world, art = _arm(finalize=False)
    with pytest.raises(RuntimeError, match="finalize"):
        art.dof_order()
    art.finalize()
    assert art.dof_order().tolist() == [0, 1]
