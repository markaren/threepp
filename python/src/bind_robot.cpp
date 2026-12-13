// URDF robots: URDFLoader parses a URDF/xacro file (or XML string) into a Robot
// — an articulated Object3D with forward kinematics and joint introspection.
// Robot derives non-virtually from Object3D, so it inherits the Object3D base
// bindings (position, traverse, matrix_world, ...) directly.
#include "bindings.hpp"

#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "threepp/extras/kinematics/IkController.hpp"
#include "threepp/extras/kinematics/InverseKinematics.hpp"
#include "threepp/loaders/URDFLoader.hpp"
#include "threepp/objects/Robot.hpp"

#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    // What to raise when a load/parse came back empty.
    //
    // A free function rather than a local: the lambdas below are handed to
    // pybind11 and capture nothing.
    //
    // The loader's own message already names the file it could not read, so
    // this uses it INSTEAD of the generic sentence rather than in front of it -
    // prefixing produced "could not load 'X' - cannot read 'X': ...", which
    // states the path twice and buries the only new word in the line. The
    // generic form is the fallback for the case that cannot happen by contract
    // (lastError is documented never to be empty after a failure) but would be
    // a silent, messageless exception if it ever did.
    std::string loadFailure(const threepp::URDFLoader& loader, const std::string& what) {

        const auto why = loader.lastError();
        return why.empty() ? "URDFLoader: " + what : "URDFLoader: " + why;
    }

}// namespace

namespace threepp_py {

    void init_robot(py::module_& m) {

        // ---- Joint value types ----------------------------------------------
        py::enum_<Robot::JointType>(m, "JointType")
                .value("Revolute", Robot::JointType::Revolute)
                .value("Prismatic", Robot::JointType::Prismatic)
                .value("Fixed", Robot::JointType::Fixed);

        py::class_<Robot::JointRange>(m, "JointRange")
                .def_readonly("min", &Robot::JointRange::min)
                .def_readonly("max", &Robot::JointRange::max)
                .def("mid", &Robot::JointRange::mid)
                .def("clamp", &Robot::JointRange::clamp, py::arg("value"))
                .def("__repr__", [](const Robot::JointRange& r) {
                    std::ostringstream o;
                    o << "JointRange(min=" << r.min << ", max=" << r.max << ")";
                    return o.str();
                });

        py::class_<Robot::JointInfo>(m, "JointInfo")
                .def_readonly("axis", &Robot::JointInfo::axis)
                .def_readonly("type", &Robot::JointInfo::type)
                .def_readonly("name", &Robot::JointInfo::name)
                .def_readonly("parent", &Robot::JointInfo::parent)
                .def_readonly("child", &Robot::JointInfo::child)
                .def_readonly("max_speed", &Robot::JointInfo::maxSpeed,
                              "Speed limit in rad/s or m/s (URDF <limit velocity>), or None.")
                // std::optional<JointRange> -> JointRange or None
                .def_property_readonly("range", [](const Robot::JointInfo& j) -> py::object {
                    if (j.range) return py::cast(*j.range);
                    return py::none();
                })
                .def("__repr__", [](const Robot::JointInfo& j) {
                    return "<threepp.JointInfo name='" + j.name + "'>";
                });

        // ---- Robot (articulated Object3D) -----------------------------------
        // DOF index addresses the articulated (non-Fixed) joints in order. Angles
        // are radians unless deg=True. set/get joint values, query limits, and run
        // forward kinematics to the end-effector.
        py::class_<Robot, Object3D, std::shared_ptr<Robot>>(m, "Robot")
                .def(py::init<>())
                .def_property_readonly("num_dof", &Robot::numDOF)
                .def("set_joint_value", &Robot::setJointValue,
                     py::arg("index"), py::arg("value"), py::arg("deg") = false)
                .def("set_joint_values", [](Robot& r, const std::vector<float>& values, bool deg) { r.setJointValues(values, deg); },
                     py::arg("values"), py::arg("deg") = false)
                .def("get_joint_value", &Robot::getJointValue,
                     py::arg("index"), py::arg("deg") = false)
                .def("joint_values", &Robot::jointValues, py::arg("deg") = false)
                .def("get_joint_range", &Robot::getJointRange,
                     py::arg("index"), py::arg("deg") = false)
                .def("get_joint_ranges", &Robot::getJointRanges, py::arg("deg") = false)
                .def("get_joint_speed_limit", &Robot::getJointSpeedLimit, py::arg("index"),
                     "Speed limit in rad/s or m/s, or None when the joint has none.")
                .def("set_joint_speed_limit", &Robot::setJointSpeedLimit, py::arg("index"), py::arg("limit").none(true),
                     "Set a speed limit the description leaves out, or replace the one it "
                     "gives; None removes it. An IkSolver reads it when it is made.")
                .def("get_articulated_joint_info", &Robot::getArticulatedJointInfo)
                // FK: world transform of the end-effector (last joint). The
                // _transform getter reflects the current joint values; compute_*
                // evaluates a candidate joint vector without mutating the robot.
                .def("get_end_effector_transform", &Robot::getEndEffectorTransform)
                .def("compute_end_effector_transform",
                     [](const Robot& r, const std::vector<float>& values, bool deg, bool enforce_limits) {
                         return r.computeEndEffectorTransform(values, deg, enforce_limits);
                     },
                     py::arg("values"), py::arg("deg") = false, py::arg("enforce_limits") = true)
                .def("show_colliders", &Robot::showColliders, py::arg("flag"))
                // ---- Tool frame -------------------------------------------
                // Which link the FK and the IK solver drive. Defaults to the
                // deepest leaf of the articulated tree (fr3_hand_tcp on a
                // Franka); name a different link to solve for a flange, an
                // elbow, or a tool the URDF happens to carry.
                .def("set_end_effector", &Robot::setEndEffector, py::arg("link_name"),
                     "Retarget FK/IK at the named link. Recomputes the root-to-tool "
                     "path and therefore `chain_dofs`. Raises if the link is unknown.")
                .def_property_readonly("end_effector_link", &Robot::endEffectorLink,
                     "Name of the link FK and IK currently drive.")
                .def_property_readonly("chain_dofs", &Robot::chainDofs,
                     "DOF indices on the root-to-end-effector path, ascending — the "
                     "only ones an IkSolver is allowed to move. A gripper's finger "
                     "joints keep their slots in the joint vector but are not here, "
                     "so closing the hand can never be mistaken for extra reach.");

        // ---- Inverse kinematics (damped least squares) ----------------------
        // Header-only C++ solver, see extras/kinematics/InverseKinematics.hpp.
        // With a dt, solve() is one control step, held to the joint speed limits:
        // a real-time caller runs it once per tick. Without one it searches for
        // a posture, from other starting points too if it has to.
        py::enum_<IkTask>(m, "IkTask", "How much of the tool pose the solve must reproduce.")
                .value("Position", IkTask::Position, "3-DOF: reach the point, any orientation.")
                .value("AxisAlign", IkTask::AxisAlign,
                       "5-DOF: reach the point AND aim the tool axis; spin about that axis "
                       "is left free — what a drill, a suction cup or a symmetric two-finger "
                       "grasp wants.")
                .value("Pose", IkTask::Pose, "6-DOF: reproduce the full target transform.");

        py::class_<IkOptions>(m, "IkOptions")
                .def(py::init<>())
                .def_readwrite("task", &IkOptions::task)
                .def_readwrite("tool_link", &IkOptions::toolLink,
                               "The link the solver drives; empty for the robot's end effector. "
                               "Each solver keeps its own, so one Robot can carry several: a leg "
                               "each on a quadruped, an arm each on a torso. Read when the solver "
                               "is made.")
                .def_readwrite("tool_offset", &IkOptions::toolOffset,
                               "Tool link -> tool centre point (Matrix4). The solve drives the TCP, "
                               "so a tool of any length or mounting is described here rather "
                               "than in the URDF.")
                .def_readwrite("tool_axis", &IkOptions::toolAxis,
                               "AxisAlign only, in the TOOL frame (+Z is the URDF convention "
                               "for an approach direction).")
                .def_readwrite("target_axis", &IkOptions::targetAxis,
                               "AxisAlign only, in WORLD space.")
                .def_readwrite("max_iterations", &IkOptions::maxIterations,
                               "Per attempt. Every solve takes at least one step, so a target that "
                               "creeps by less than the tolerance is still followed smoothly.")
                .def_readwrite("position_tolerance", &IkOptions::positionTolerance, "metres")
                .def_readwrite("orientation_tolerance", &IkOptions::orientationTolerance, "radians")
                .def_readwrite("restarts", &IkOptions::restarts,
                               "How many other starting postures to try when the solve from q does "
                               "not converge. They are the same every time, so a solve repeats "
                               "exactly. If none converges, the answer is the one found from q. "
                               "Never used when a dt is given.")
                .def_readwrite("damping", &IkOptions::damping,
                               "The damping that remains when the error is gone: more follows a "
                               "target through a singularity more calmly, less more exactly. Must "
                               "be > 0.")
                .def_readwrite("orientation_weight", &IkOptions::orientationWeight,
                               "Weight on the orientation rows relative to position. Below 1 the "
                               "solver reaches the point first and straightens up after, which "
                               "reads as natural motion.")
                .def_readwrite("rest_pose_gain", &IkOptions::restPoseGain,
                               "Null-space rest-posture pull: the share of the way to rest_pose that "
                               "one iteration goes; zero disables it. Only does anything on a "
                               "redundant arm. A control loop makes about one pull per call, so the "
                               "faster the loop, the smaller this should be.")
                .def_readwrite("rest_pose", &IkOptions::restPose,
                               "Rest posture, indexed by GLOBAL dof like every other joint vector. "
                               "A list COPY in both directions: assign the property to change it; appending to, or indexing into, what the getter returned changes nothing.")
                .def_readwrite("null_space_damping", &IkOptions::nullSpaceDamping,
                               "Damping for the null-space PROJECTION. Keep it small, or the posture "
                               "bias leaks into the tool pose.")
                .def_readwrite("max_joint_speed", &IkOptions::maxJointSpeed,
                               "Joint speed cap in rad/s or m/s, for running slower than the robot "
                               "can. With a dt, each joint is held to the lower of this and its own "
                               "limit (Robot.get_joint_speed_limit); zero leaves only its own. A tool "
                               "that cannot keep up falls behind on the straight line to the target, "
                               "not off it.")
                .def_readwrite("locked_dofs", &IkOptions::lockedDofs,
                               "Global indices of chain joints the solver must leave where they are, "
                               "such as a waist two arms share. Read when the solver is made. A list "
                               "COPY in both directions, like rest_pose.")
                .def("__repr__", [](const IkOptions& o) {
                    std::ostringstream s;
                    s << "IkOptions(task=" << static_cast<int>(o.task)
                      << ", max_iterations=" << o.maxIterations
                      << ", damping=" << o.damping << ")";
                    return s.str();
                });

        py::class_<IkResult>(m, "IkResult")
                .def_readonly("iterations", &IkResult::iterations, "over all attempts")
                .def_readonly("restarts", &IkResult::restarts, "other starting postures tried")
                .def_readonly("position_error", &IkResult::positionError, "metres")
                .def_readonly("orientation_error", &IkResult::orientationError, "radians")
                .def_readonly("converged", &IkResult::converged,
                              "Both errors are inside tolerance, at the joint values returned: a "
                              "step the speed limits cut short has not converged.")
                .def("__repr__", [](const IkResult& r) {
                    std::ostringstream s;
                    s << "IkResult(iterations=" << r.iterations
                      << ", position_error=" << r.positionError
                      << ", orientation_error=" << r.orientationError
                      << ", converged=" << (r.converged ? "True" : "False") << ")";
                    return s.str();
                });

        py::class_<IkSolver>(m, "IkSolver")
                .def(py::init([](const Robot& robot, IkOptions options) {
                         return std::make_unique<IkSolver>(robot, std::move(options));
                     }),
                     py::arg("robot"), py::arg("options") = IkOptions(), py::keep_alive<1, 2>(),
                     "Damped-least-squares IK over the robot's root-to-tool chain.\n\n"
                     "The chain, the joint ranges and the speed limits are read at construction, so "
                     "a Robot that is re-parsed needs a fresh solver. Raises if `tool_link` is "
                     "unknown.")
                .def("solve", [](const IkSolver& s, std::vector<float> q, const py::object& target, float dt) {
                    // q is copied in and handed back: the C++ solve mutates in
                    // place, which a Python caller passing a list would never
                    // expect, and the copy is 9 floats.
                    IkResult r;
                    if (py::isinstance<Matrix4>(target)) {
                        r = s.solve(q, target.cast<const Matrix4&>(), dt);
                    } else {
                        r = s.solve(q, target.cast<const Vector3&>(), dt);
                    }
                    return py::make_tuple(std::move(q), r);
                },
                     py::arg("q"), py::arg("target"), py::arg("dt") = 0.f,
                     "Move q so that it puts the tool at `target` (Vector3 = point, Matrix4 = "
                     "full pose). q is a FULL joint vector indexed by global dof; only "
                     "`solved_dofs` are modified. Returns (new_q, IkResult) — the input list is "
                     "left alone.\n\n"
                     "With a `dt` in seconds this is one control step: no joint moves faster than "
                     "its limit, and the arm never jumps to another configuration. Without one it "
                     "searches for a posture, which may be far from q.")
                .def("tool_transform", &IkSolver::toolTransform, py::arg("q"),
                     "The tool centre point for a joint vector, in the robot's PARENT frame "
                     "(FK composed with tool_offset). Call robot.update_matrix() first if the "
                     "robot itself has moved.")
                .def_property("options",
                              [](const IkSolver& s) { return s.options(); },
                              [](IkSolver& s, const IkOptions& o) { s.options() = o; },
                              "Solver options. Reading gives a COPY — assign back to change them.")
                .def_property_readonly("solved_dofs", [](const IkSolver& s) { return s.solvedDofs(); },
                                       "The DOF indices this solver is allowed to move: the joints that "
                                       "carry its tool, less locked_dofs.");

        // ---- Control step ---------------------------------------------------
        py::class_<ConvexShape>(m, "ConvexShape",
                                "A convex solid for IkController to keep clear of: the hull of some points, "
                                "grown by a radius.")
                .def_static("sphere", &ConvexShape::sphere, py::arg("radius"))
                .def_static("capsule", &ConvexShape::capsule, py::arg("start"), py::arg("end"), py::arg("radius"))
                .def_static("box", &ConvexShape::box, py::arg("size"),
                            "Centred on the origin, with the given length along each axis.")
                .def_static("hull", [](const BufferGeometry& geometry, const Matrix4& transform) {
                    return ConvexShape::hull(geometry, transform);
                },
                            py::arg("geometry"), py::arg("transform") = Matrix4(),
                            "The hull of a geometry's vertices, moved by `transform` (which may scale).")
                .def_static("hull", [](const std::vector<std::array<float, 3>>& points) {
                    std::vector<Vector3> p;
                    p.reserve(points.size());
                    for (const auto& v : points) p.emplace_back(v[0], v[1], v[2]);
                    return ConvexShape::hull(p);
                },
                            py::arg("points"), "The hull of any number of points, as N x 3 numbers.")
                .def_readonly("radius", &ConvexShape::radius);

        py::class_<IkControllerOptions>(m, "IkControllerOptions")
                .def(py::init<>())
                .def_readwrite("max_joint_acceleration", &IkControllerOptions::maxJointAcceleration,
                               "rad/s^2, or m/s^2 for a slide. A URDF does not say what its joints can do, so the "
                               "default is a guess to replace: about right for a collaborative arm.")
                .def_readwrite("joint_accelerations", &IkControllerOptions::jointAccelerations,
                               "One for each joint instead, by global dof. A list COPY in both directions.")
                .def_readwrite("max_joint_speed", &IkControllerOptions::maxJointSpeed,
                               "A cap for running slower than the robot can; zero leaves its own limits.")
                .def_readwrite("clearance", &IkControllerOptions::clearance,
                               "What the robot keeps between its own parts and between itself and the obstacles, in "
                               "metres. Two of its own parts that are closer than this when it starts are not pushed "
                               "apart: they come no closer.")
                .def_readwrite("free_base", &IkControllerOptions::freeBase, "Whether the base moves too.")
                .def_readwrite("max_base_speed", &IkControllerOptions::maxBaseSpeed, "m/s and rad/s")
                .def_readwrite("max_base_acceleration", &IkControllerOptions::maxBaseAcceleration)
                .def_readwrite("orientation_weight", &IkControllerOptions::orientationWeight)
                .def_readwrite("damping", &IkControllerOptions::damping,
                               "More is calmer near a singularity, less is more exact. Must be > 0.")
                .def_readwrite("rest_pose", &IkControllerOptions::restPose,
                               "A posture to drift toward with whatever the goals leave over, by global dof. A list "
                               "COPY in both directions.")
                .def_readwrite("rest_pose_rate", &IkControllerOptions::restPoseRate,
                               "The share of the way left to rest_pose that goes per second.")
                .def_readwrite("locked_dofs", &IkControllerOptions::lockedDofs,
                               "Joints that stay where they are. A list COPY in both directions.")
                .def_readwrite("position_tolerance", &IkControllerOptions::positionTolerance, "metres")
                .def_readwrite("orientation_tolerance", &IkControllerOptions::orientationTolerance, "radians");

        py::class_<IkGoal>(m, "IkGoal", "Something for the robot to do; made by IkController.add_goal().")
                .def_readwrite("target", &IkGoal::target,
                               "Where the link should be when the next step ends (Matrix4, in the robot's parent "
                               "frame). A Position goal reads only the position of it.")
                .def_readwrite("target_axis", &IkGoal::targetAxis, "AxisAlign only.")
                .def_readwrite("weight", &IkGoal::weight, "Against the other goals.")
                .def_readonly("position_error", &IkGoal::positionError, "metres, after the last step")
                .def_readonly("orientation_error", &IkGoal::orientationError, "radians, after the last step");

        py::class_<IkStep>(m, "IkStep")
                .def_readonly("reached", &IkStep::reached, "Every goal is within the tolerances.")
                .def_readonly("clearance", &IkStep::clearance,
                              "The closest the robot came to itself or to an obstacle, in metres; infinite when "
                              "nothing was near.")
                .def_readonly("closest", &IkStep::closest,
                              "The links that were, or the link and an empty name for an obstacle.");

        py::class_<IkController>(m, "IkController",
                                 "Moves a Robot toward its goals, one control step at a time, inside its limits: "
                                 "joint range, speed and acceleration, and a clearance to itself and to obstacles.\n\n"
                                 "It keeps the joint speeds from one step to the next, looks one step ahead and no "
                                 "further, and only reads the robot: pass joint_values() on to it.")
                .def(py::init([](const Robot& robot, IkControllerOptions options) {
                         return std::make_unique<IkController>(robot, std::move(options));
                     }),
                     py::arg("robot"), py::arg("options") = IkControllerOptions(), py::keep_alive<1, 2>())
                .def("add_goal", &IkController::addGoal, py::return_value_policy::reference_internal,
                     py::arg("link"), py::arg("task") = IkTask::Pose, py::arg("weight") = 1.f,
                     py::arg("offset") = Matrix4(), py::arg("axis") = Vector3(0.f, 0.f, 1.f),
                     "Follow the link's own frame, or a point fixed to it by `offset`. The goal starts out as where "
                     "that is now. `axis` is the link's axis that an AxisAlign goal aims.")
                .def("remove_goal", &IkController::removeGoal, py::arg("goal"),
                     "The goal must not be used afterwards.")
                .def("add_obstacle", py::overload_cast<ConvexShape, const Matrix4&>(&IkController::addObstacle),
                     py::arg("shape"), py::arg("pose") = Matrix4(),
                     "Something to keep clear of, in the robot's parent frame. Returns its number.")
                .def("add_obstacle", [](IkController& self, const std::shared_ptr<DistanceField>& field, const Matrix4& pose) {
                         return self.addObstacle(field, pose);
                     }, py::arg("field"), py::arg("pose") = Matrix4(),
                     "Something of any shape to keep clear of: a shelf, a room, a scan. The robot is kept clear of it "
                     "as the field has it, so the cells should be smaller than the clearance. What lies outside the "
                     "field is not seen.")
                .def("move_obstacle", &IkController::moveObstacle, py::arg("obstacle"), py::arg("pose"),
                     "Where the obstacle will be when the next step ends.")
                .def("remove_obstacle", &IkController::removeObstacle, py::arg("obstacle"))
                .def("allow_contact", py::overload_cast<const std::string&, size_t>(&IkController::allowContact),
                     py::arg("link"), py::arg("obstacle"), "Let a link come as close to an obstacle as it likes.")
                .def("allow_contact", py::overload_cast<const std::string&, const std::string&>(&IkController::allowContact),
                     py::arg("a"), py::arg("b"), "Let two links come as close as they like.")
                .def("reset", &IkController::reset,
                     "Take the posture and the place of the robot as they are, at rest.")
                .def("set_joint_value", &IkController::setJointValue, py::arg("dof"), py::arg("value"),
                     "Set a joint that no goal moves, such as a gripper's.")
                .def("step", &IkController::step, py::arg("dt"), "One control step of `dt` seconds.")
                .def("joint_values", &IkController::jointValues, "By global dof, as Robot.set_joint_values takes them.")
                .def("joint_speeds", &IkController::jointSpeeds)
                .def("base_pose", &IkController::basePose,
                     "Where the base is: the robot's own matrix unless the base is free.");

        // ---- URDFLoader -----------------------------------------------------
        py::class_<URDFLoader>(m, "URDFLoader")
                .def(py::init<>())
                .def("set_args", [](URDFLoader& l, std::map<std::string, std::string> args) { l.setArgs(std::move(args)); },
                     py::arg("args"),
                     "xacro arg overrides (equivalent to name:=value on the xacro CLI).")
                .def("load", [](URDFLoader& l, const std::filesystem::path& path) {
                    auto robot = l.load(path);
                    // The loader spent real effort working out WHY - an xacro
                    // expansion error with a line number, an unreadable
                    // include, a document with no <robot> root - and lastError()
                    // is where it put it. Raising without it throws that away
                    // and leaves a caller with "failed", which is the one thing
                    // they already knew.
                    if (!robot) {
                        const auto u8 = path.u8string();
                        throw std::runtime_error(loadFailure(l, "could not load '" + std::string(u8.begin(), u8.end()) + "'"));
                    }
                    return robot;
                }, py::arg("path"),
                   "Load a .urdf/.xacro file into a Robot (meshes via ModelLoader).\n\n"
                   "Raises RuntimeError carrying the parser's own explanation - the same text "
                   "`last_error` holds, which for a xacro failure includes the file and LINE. "
                   "Read `diagnostics` afterwards for the warnings too, which a load that "
                   "SUCCEEDS can also produce.")
                .def("parse", [](URDFLoader& l, const std::filesystem::path& base_dir, const std::string& xml) {
                    auto robot = l.parse(base_dir, xml);
                    if (!robot) throw std::runtime_error(loadFailure(l, "could not parse the URDF XML"));
                    return robot;
                }, py::arg("base_dir"), py::arg("xml"),
                   "Parse URDF XML from a string; base_dir resolves relative mesh paths.\n\n"
                   "Raises RuntimeError carrying the parser's own explanation, exactly as `load` does. "
                   "This is the call a ROS node makes on /robot_description, where the XML came off a "
                   "topic and there is no file to go and look at.")
                .def_property_readonly("last_error", &URDFLoader::lastError,
                   "Why the most recent load/parse/parse_articulation failed: the errors it "
                   "produced, joined into one message. Empty after a call that succeeded, and "
                   "never empty after one that did not.\n\n"
                   "The raise already carries this. It is here for the caller that wants to "
                   "report rather than propagate - a ROS node logging a bad "
                   "/robot_description and carrying on, say.")
                .def_property_readonly("diagnostics",
                   [](const URDFLoader& l) { return l.diagnostics(); },
                   "Everything the most recent call had to say: warnings first, then errors, "
                   "each group in the order it was produced.\n\n"
                   "Not the same as `last_error`, and the difference is the point: the warnings "
                   "come from the XACRO expansion - a redefined macro, an undeclared attribute "
                   "being ignored, a name resolved as an arg rather than a property - and a "
                   "document that produces them still loads. They only ever went to stderr, "
                   "where a script cannot see them and a GUI has nowhere to show them.\n\n"
                   "Cleared at the start of every call, so an empty list after a success means "
                   "there was genuinely nothing to say.");
    }

}// namespace threepp_py
