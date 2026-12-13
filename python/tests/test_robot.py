"""URDFLoader + Robot: parse a URDF string, articulate joints, run FK.

Uses inline primitive geometry (box/cylinder) so no external mesh files are
needed — URDFLoader.parse resolves those itself.
"""
import numpy as np
import pytest

import threepp as tp

URDF = """<?xml version="1.0"?>
<robot name="test_arm">
  <link name="base">
    <visual><geometry><box size="0.2 0.2 0.2"/></geometry></visual>
  </link>
  <link name="arm">
    <visual><geometry><cylinder radius="0.05" length="0.5"/></geometry></visual>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/>
    <child link="arm"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.0" upper="1.0" effort="10" velocity="1"/>
  </joint>
</robot>
"""


def _robot():
    return tp.URDFLoader().parse(".", URDF)


def test_urdf_parse_returns_robot():
    robot = _robot()
    assert isinstance(robot, tp.Robot)
    assert isinstance(robot, tp.Object3D)  # inherits the scene-graph base
    assert robot.num_dof == 1


def test_urdf_joint_range_and_clamp():
    robot = _robot()
    rng = robot.get_joint_range(0)
    assert rng.min == pytest.approx(-1.0, abs=1e-4)
    assert rng.max == pytest.approx(1.0, abs=1e-4)
    # values outside the limit are clamped
    robot.set_joint_value(0, 5.0)
    assert robot.get_joint_value(0) == pytest.approx(1.0, abs=1e-4)


def test_urdf_forward_kinematics():
    robot = _robot()
    ee0 = robot.get_end_effector_transform().to_numpy()
    robot.set_joint_value(0, 0.5)
    assert robot.get_joint_value(0) == pytest.approx(0.5, abs=1e-4)
    ee1 = robot.get_end_effector_transform().to_numpy()
    assert ee1.shape == (4, 4)
    assert not np.allclose(ee0, ee1)  # moving the joint moves the end-effector


def test_urdf_compute_fk_is_pure():
    robot = _robot()
    a = robot.compute_end_effector_transform([0.0]).to_numpy()
    b = robot.compute_end_effector_transform([1.0]).to_numpy()
    assert a.shape == (4, 4) and not np.allclose(a, b)  # input changes the pose
    assert robot.get_joint_value(0) == 0.0  # ...without mutating the robot


def test_urdf_joint_info():
    robot = _robot()
    info = robot.get_articulated_joint_info()
    assert len(info) == 1
    assert info[0].type == tp.JointType.Revolute
    assert info[0].name == "j1"
    assert info[0].range is not None


def test_urdf_set_joint_values_vector():
    robot = _robot()
    robot.set_joint_values([0.25])
    assert robot.joint_values() == pytest.approx([0.25], abs=1e-4)


def test_joint_speed_limit():
    robot = _robot()
    assert robot.get_joint_speed_limit(0) == pytest.approx(1.0)
    assert robot.get_articulated_joint_info()[0].max_speed == pytest.approx(1.0)
    robot.set_joint_speed_limit(0, 0.5)
    assert robot.get_joint_speed_limit(0) == pytest.approx(0.5)
    robot.set_joint_speed_limit(0, None)
    assert robot.get_joint_speed_limit(0) is None


def test_ik_solver():
    robot = _robot()
    robot.update_matrix()
    options = tp.IkOptions()
    options.task = tp.IkTask.Pose
    options.tool_link = "arm"
    options.tool_offset = tp.Matrix4().make_translation(0.3, 0.0, 0.0)
    solver = tp.IkSolver(robot, options)
    assert solver.solved_dofs == [0]

    target = solver.tool_transform([0.6])
    q, result = solver.solve([0.0], target)
    assert result.converged and result.restarts == 0
    assert q == pytest.approx([0.6], abs=1e-4)

    # With a dt it is one control step, and the joint may do 1 rad/s.
    q, result = solver.solve([0.0], target, 0.1)
    assert not result.converged
    assert q == pytest.approx([0.1], abs=1e-3)

    options.locked_dofs = [0]
    assert tp.IkSolver(robot, options).solved_dofs == []
    options.tool_link = "nose"
    with pytest.raises(ValueError):
        tp.IkSolver(robot, options)


def test_ik_controller():
    robot = _robot()
    robot.update_matrix()
    options = tp.IkControllerOptions()
    options.max_joint_acceleration = 2.0
    controller = tp.IkController(robot, options)
    tip = tp.Matrix4().make_translation(0.3, 0.0, 0.0)
    goal = controller.add_goal("arm", tp.IkTask.Position, offset=tip)
    assert controller.step(0.01).reached  # it starts out where the link is

    goal.target = tp.Matrix4().make_translation(0.3 * np.cos(0.6), 0.3 * np.sin(0.6), 0.1)
    speed = 0.0
    for _ in range(200):
        step = controller.step(0.01)
        now = controller.joint_speeds()[0]
        assert abs(now - speed) <= 2.0 * 0.01 + 1e-5
        assert abs(now) <= 1.0 + 1e-5
        speed = now
    assert step.reached and goal.position_error < 1e-4
    assert controller.joint_values() == pytest.approx([0.6], abs=1e-3)

    # A post in the way: the arm is half a metre of cylinder 5 cm thick, and stops.
    post = controller.add_obstacle(tp.ConvexShape.sphere(0.05), tp.Matrix4().make_translation(0.2, 0.0, 0.1))
    assert np.isfinite(controller.step(0.01).clearance)
    controller.remove_obstacle(post)
    assert not np.isfinite(controller.step(0.01).clearance)
    assert controller.base_pose().to_numpy() == pytest.approx(np.eye(4))


def test_distance_field():
    surfaces = tp.SurfaceSet()
    surfaces.add_geometry(tp.BoxGeometry(0.4, 0.4, 0.4))
    surfaces.add_points(np.array([[1.0, 0.0, 0.0]]), radius=0.1)
    assert surfaces.distance(tp.Vector3(0, 0, 0)) == pytest.approx(-0.2, abs=1e-5)

    points = np.array([[0.5, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.0]], np.float32)
    exact = surfaces.distance(points)
    assert exact == pytest.approx([0.3, 0.1, -0.2], abs=1e-5)

    field = tp.DistanceField(surfaces, 0.02)
    assert field.distance(points) == pytest.approx(exact, abs=0.02)
    assert field.gradient(points)[1] == pytest.approx([0, 1, 0], abs=1e-3)
    assert field.values.data_numpy().min() < 0

    robot = _robot()
    robot.update_matrix()
    controller = tp.IkController(robot)
    controller.add_goal("arm")
    controller.add_obstacle(field, tp.Matrix4().make_translation(0.4, 0.0, 0.1))
    assert np.isfinite(controller.step(0.01).clearance)
