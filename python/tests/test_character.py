import math

import pytest
import threepp as tp

DT = 1 / 60


def _floor():
    level = tp.Group()
    floor = tp.Mesh(tp.BoxGeometry(40, 1, 40), tp.MeshStandardMaterial())
    floor.position.y = -0.5
    level.add(floor)
    step = tp.Mesh(tp.BoxGeometry(4, 0.3, 4), tp.MeshStandardMaterial())
    step.position.set(0, 0.15, 5)
    level.add(step)
    return level


def _character():
    model = tp.HumanoidModel.create()
    controller = tp.CharacterController()
    controller.add_collider(_floor())
    controller.teleport(tp.Vector3(0, 0, 0))
    animator = tp.HumanoidAnimator.create(model)
    animator.set_ground(controller)
    controller.place(model)
    animator.reset(controller.motion())
    return model, controller, animator


def _run(model, controller, animator, seconds, **keys):
    for _ in range(round(seconds / DT)):
        controller.update(DT, **keys)
        controller.place(model)
        animator.update(DT, controller.motion())


def test_walks_onto_a_step():
    model, controller, animator = _character()
    feet = []
    animator.on_footstep(lambda left, at, strength: feet.append((left, at.y)))
    _run(model, controller, animator, 4.0, forward=1.0)
    assert controller.position.z > 4.0
    assert controller.position.y == pytest.approx(0.3, abs=0.02)
    assert {left for left, _ in feet} == {True, False}
    assert feet[0][1] == pytest.approx(0.0, abs=0.02)
    assert feet[-1][1] == pytest.approx(0.3, abs=0.02)


def test_ground_from_python():
    model = tp.HumanoidModel.create()
    animator = tp.HumanoidAnimator.create(model)
    animator.set_ground(lambda start, distance: (tp.Vector3(start.x, 0.25, start.z), tp.Vector3(0, 1, 0)))
    model.position.y = 0.25
    motion = tp.HumanoidAnimator.Motion(tp.Vector3(0, 0.25, 0))
    animator.reset(motion)
    for _ in range(30):
        animator.update(DT, motion)
    assert animator.foot(True).position.y == pytest.approx(0.25, abs=0.02)


def test_gestures():
    model, controller, animator = _character()
    Joint = tp.HumanoidRig.Joint
    hand = animator.rig.node(Joint.HandR)
    low = hand.get_world_position().y
    animator.play(tp.HumanoidGesture.wave())
    assert animator.playing == "wave"
    _run(model, controller, animator, 1.0)
    assert hand.get_world_position().y > low + 0.4
    _run(model, controller, animator, 5.0)
    assert animator.playing == ""
    for name in tp.HumanoidGesture.names():
        assert tp.HumanoidGesture.named(name).name == name
    assert tp.HumanoidGesture.named("no such thing") is None


def test_own_gesture():
    model, controller, animator = _character()

    def pose(moment):
        p = tp.HumanoidGesture.Pose()
        hand = tp.HumanoidGesture.Hand.arm(tp.Vector3(0, 0, 1), tp.Vector3(0, 0, 1))
        hand.palm = tp.Vector3(0, -1, 0)
        p.right = hand
        return p

    animator.play(tp.HumanoidGesture("halt", pose))
    _run(model, controller, animator, 1.0)
    hand = animator.rig.node(tp.HumanoidRig.Joint.HandR).get_world_position()
    assert hand.z > 0.4
    assert hand.x < 0.0                                       # his right, facing +Z
    animator.stop()
    _run(model, controller, animator, 1.0)
    assert animator.playing == ""


def test_build_on_a_gesture():
    model, controller, animator = _character()
    sit = tp.HumanoidGesture.sit(0.45)

    def pose(moment):
        p = sit.pose(moment)
        hand = tp.HumanoidGesture.Hand()
        hand.to = tp.HumanoidGesture.Hand.To.World
        hand.at = tp.Vector3(-0.2, 0.85, 0.0)
        p.right = hand
        return p

    animator.play(tp.HumanoidGesture("sit and write", pose, standing=True))
    _run(model, controller, animator, 2.0)
    Joint = tp.HumanoidRig.Joint
    assert animator.rig.node(Joint.Pelvis).get_world_position().y < 0.7
    hand = animator.rig.node(Joint.HandR).get_world_position()
    assert (hand.x, hand.y, hand.z) == pytest.approx((-0.2, 0.85, 0.0), abs=0.03)


def test_climbs_a_ladder():
    model, controller, animator = _character()
    ladder = tp.Ladder()                                      # 3.6 m, and nothing to stand on up there
    ladder.position.set(0, 0, 1.5)
    ladder.rotation.y = math.pi                               # its front towards him
    assert controller.add_ladder(ladder)
    _run(model, controller, animator, 5.0, forward=1.0)
    assert controller.climbing
    assert controller.position.y > 0.8
    hand = animator.rig.node(tp.HumanoidRig.Joint.HandL).get_world_position()
    assert abs(hand.z - 1.5) < 0.25
    _run(model, controller, animator, 0.1, jump=True)
    assert not controller.climbing
    _run(model, controller, animator, 1.5)
    assert controller.position.y == pytest.approx(0.0, abs=1e-3)

    controller.remove_ladder(ladder)
    _run(model, controller, animator, 3.0, forward=1.0)
    assert not controller.climbing

    own = tp.CharacterController.Climbable()
    own.foot = tp.Vector3(0, 0, 3)
    own.rungs = 3
    assert not controller.add_ladder(own)                     # too few to climb
    own.rungs = 12
    own.landing = tp.CharacterController.Climbable.Landing()
    assert controller.add_ladder(own)


def _box(level, y, z, height, depth):
    mesh = tp.Mesh(tp.BoxGeometry(4, height, depth), tp.MeshStandardMaterial())
    mesh.position.set(0, y + height / 2, z)
    level.add(mesh)


def test_over_a_fence_and_onto_a_block():
    model, controller, animator = _character()
    level = tp.Group()
    _box(level, 0.0, -5.0, 1.0, 0.05)
    _box(level, 0.0, -11.0, 1.4, 4.0)
    controller.add_collider(level)
    controller.teleport(tp.Vector3(0, 0, -2.0), math.pi)
    seen = set()
    for _ in range(round(9.0 / DT)):
        z = controller.position.z
        controller.update(DT, forward=1.0 if z > -10.0 else 0.0, view_yaw=math.pi, jump=-4.6 < z < -3.8 or -8.7 < z < -7.8)
        controller.place(model)
        animator.update(DT, controller.motion())
        seen |= {name for name in ("vaulting", "scrambling") if getattr(controller, name)}
    assert seen == {"vaulting", "scrambling"}
    assert controller.position.y == pytest.approx(1.4, abs=0.01)


def test_along_the_ground():
    model, controller, animator = _character()
    Joint = tp.HumanoidRig.Joint
    head = animator.rig.node(Joint.Head)
    _run(model, controller, animator, 3.0, forward=1.0, crawl=True)
    assert controller.crawling and controller.position.z > 0.5
    assert head.get_world_position().y < 0.9
    _run(model, controller, animator, 2.0, lie=True)
    assert controller.lying and not controller.crawling
    x = controller.position.x
    _run(model, controller, animator, 0.6, lie=True, strafe=1.0)
    _run(model, controller, animator, 2.0, lie=True)
    assert controller.position.x > x + 0.3                    # to his left
    assert head.get_world_position().y < 0.35
    _run(model, controller, animator, 5.0)
    assert not (controller.lying or controller.crawling)
    assert head.get_world_position().y > 1.5
    controller.teleport(tp.Vector3(0, 0, -8))
    _run(model, controller, animator, 0.1, roll=True)
    assert controller.tumbling
    _run(model, controller, animator, 2.0)
    assert not controller.tumbling and controller.position.z > -7.5


def test_not_a_humanoid():
    with pytest.raises(ValueError, match="not a humanoid"):
        tp.HumanoidAnimator.create(tp.Group())


def test_turns_to_the_view():
    model, controller, animator = _character()
    _run(model, controller, animator, 1.5, forward=1.0, view_yaw=math.pi / 2)
    assert controller.yaw == pytest.approx(math.pi / 2, abs=0.1)
    assert controller.position.x > 1.0
