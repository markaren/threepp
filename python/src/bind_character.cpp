// threepp's character, exposed to Python: the android, the steps computed for it, its gestures and the
// controller that moves it through a scene (doc/character.md).
//
//   model = tp.HumanoidModel.create()
//   scene.add(model)
//   controller = tp.CharacterController()
//   controller.add_collider(level)
//   animator = tp.HumanoidAnimator.create(model)
//   animator.set_ground(controller)
//   # every frame
//   controller.update(dt, forward=1.0, view_yaw=yaw)
//   controller.place(model)
//   animator.update(dt, controller.motion())
//
// CharacterController::steer() and foresee(), for a body that a physics engine moves, are not bound, nor is
// HumanoidAnimator::Motion::ride: the controller's motion() has it for whoever sits in a car.
#include "bindings.hpp"
#include "list_copies.hpp"

#include "threepp/extras/character/CharacterController.hpp"
#include "threepp/extras/character/HumanoidAnimator.hpp"
#include "threepp/extras/character/HumanoidGesture.hpp"
#include "threepp/extras/character/HumanoidModel.hpp"
#include "threepp/extras/character/HumanoidRig.hpp"
#include "threepp/extras/industrial/Ladder.hpp"
#include "threepp/extras/vehicle/DrivenBuggy.hpp"

#include <pybind11/functional.h>
#include <pybind11/stl.h>

namespace threepp_py {

    void init_character(py::module_& m) {

        using namespace threepp;

        // ---- the skeleton ----------------------------------------------------
        py::class_<HumanoidRig> rig(m, "HumanoidRig", "Which bone of a skinned model is which part of a human body.");

        py::enum_<HumanoidRig::Joint>(rig, "Joint")
                .value("Pelvis", HumanoidRig::Pelvis)
                .value("Spine1", HumanoidRig::Spine1)
                .value("Spine2", HumanoidRig::Spine2)
                .value("Spine3", HumanoidRig::Spine3)
                .value("Neck", HumanoidRig::Neck)
                .value("Head", HumanoidRig::Head)
                .value("ClavicleL", HumanoidRig::ClavicleL)
                .value("UpperArmL", HumanoidRig::UpperArmL)
                .value("LowerArmL", HumanoidRig::LowerArmL)
                .value("HandL", HumanoidRig::HandL)
                .value("ThighL", HumanoidRig::ThighL)
                .value("CalfL", HumanoidRig::CalfL)
                .value("FootL", HumanoidRig::FootL)
                .value("ToeL", HumanoidRig::ToeL)
                .value("ClavicleR", HumanoidRig::ClavicleR)
                .value("UpperArmR", HumanoidRig::UpperArmR)
                .value("LowerArmR", HumanoidRig::LowerArmR)
                .value("HandR", HumanoidRig::HandR)
                .value("ThighR", HumanoidRig::ThighR)
                .value("CalfR", HumanoidRig::CalfR)
                .value("FootR", HumanoidRig::FootR)
                .value("ToeR", HumanoidRig::ToeR);

        rig.def("node", [](const HumanoidRig& r, HumanoidRig::Joint joint) { return node_to_py(r.node(joint), r.root()); },
                py::arg("joint"), "The node of a joint, or None: for its place, or to hang something on.")
                .def("rest_position", [](const HumanoidRig& r, HumanoidRig::Joint joint) { return r.restPosition(joint); },
                     py::arg("joint"), "Where a joint is in the rest pose, in the model's frame.")
                .def_property_readonly("leg_length", &HumanoidRig::legLength, "Hip to ankle.")
                .def_property_readonly("hip_height", &HumanoidRig::hipHeight)
                .def_property_readonly("ankle_height", &HumanoidRig::ankleHeight, "Of the ankle over the sole.");

        // ---- the model -------------------------------------------------------
        py::class_<HumanoidModel>(m, "HumanoidModel", "threepp's own character: an android, 1.77 m tall.")
                .def_static(
                        "create",
                        [](const Color& shell, const Color& accent, const Color& glow) {
                            return HumanoidModel::create(HumanoidModel::Look{shell, accent, glow});
                        },
                        py::arg("shell") = HumanoidModel::Look{}.shell, py::arg("accent") = HumanoidModel::Look{}.accent,
                        py::arg("glow") = HumanoidModel::Look{}.glow,
                        "Standing at its origin, facing +Z. `glow` is the colour of the eyes, the ears and the light on the chest.");

        // ---- gestures --------------------------------------------------------
        using Gesture = HumanoidGesture;
        using Hand = Gesture::Hand;

        py::class_<Gesture> gesture(m, "HumanoidGesture",
                                    "Something a HumanoidAnimator does besides walking. Lengths are those of a person of 1.78 m and "
                                    "follow the model's size; angles are degrees. Places and directions of a hand and a foot are given "
                                    "as for the left one, +X away from the body, +Y up, +Z forward, and mirrored for the right.");

        py::class_<Hand> hand(gesture, "Hand");
        py::enum_<Hand::To>(hand, "To", "What the hand keeps its place to.")
                .value("Shoulder", Hand::To::Shoulder)
                .value("Chest", Hand::To::Chest)
                .value("Head", Hand::To::Head)
                .value("Hips", Hand::To::Hips)
                .value("Thigh", Hand::To::Thigh)
                .value("World", Hand::To::World);
        hand.def(py::init<>())
                .def_static("arm", &Hand::arm, py::arg("upper"), py::arg("fore"), "An arm given by the directions of its two halves.")
                .def("fist", &Hand::fist, py::arg("index") = false, py::arg("thumb") = false, py::return_value_policy::reference_internal,
                     "A fist; the index finger or the thumb may stay out.")
                .def_readwrite("to", &Hand::to)
                .def_readwrite("at", &Hand::at, "The wrist.")
                .def_readwrite("fingers", &Hand::fingers, "The way they point.")
                .def_readwrite("palm", &Hand::palm, "The way it faces.")
                .def_readwrite("elbow", &Hand::elbow, "The way the elbow points.")
                .def_readwrite("raised", &Hand::raise, "The shoulder, up.")
                .def_readwrite("reach", &Hand::reach, "The shoulder, forward.")
                .def_readwrite("curl", &Hand::curl, "Thumb to little finger: 0 straight, 1 closed. Assign the whole list.");

        py::class_<Gesture::Foot>(gesture, "Foot")
                .def(py::init<>())
                .def_readwrite("at", &Gesture::Foot::at, "The sole under the ankle, from the body's place on the ground.")
                .def_readwrite("out", &Gesture::Foot::out, "Turned outwards.")
                .def_readwrite("pitch", &Gesture::Foot::pitch, "Toes up.");

        py::class_<Gesture::Pose>(gesture, "Pose", "How the body differs from what it does anyway.")
                .def(py::init<>())
                .def_readwrite("left", &Gesture::Pose::left)
                .def_readwrite("right", &Gesture::Pose::right)
                .def_readwrite("chest", &Gesture::Pose::chest, "Forward, turned left, leaning left; as the head and the pelvis.")
                .def_readwrite("head", &Gesture::Pose::head)
                .def_readwrite("pelvis", &Gesture::Pose::pelvis)
                .def_readwrite("hips", &Gesture::Pose::hips, "Moved left, up, forward.")
                .def_readwrite("left_foot", &Gesture::Pose::leftFoot)
                .def_readwrite("right_foot", &Gesture::Pose::rightFoot);

        py::class_<Gesture::Moment>(gesture, "Moment", "What a pose may depend on.")
                .def_readonly("time", &Gesture::Moment::time, "Seconds since it began.")
                .def_readonly("weight", &Gesture::Moment::weight, "0 to 1 while it blends in and out.")
                .def_readonly("position", &Gesture::Moment::position)
                .def_readonly("yaw", &Gesture::Moment::yaw)
                .def_readonly("size", &Gesture::Moment::size, "Lengths in the scene for one here.")
                .def("ground", [](const Gesture::Moment& moment, const Vector3& seen) { return moment.ground ? moment.ground(seen) : std::nullopt; },
                     py::arg("seen"), "How high over the feet the scene is below a point the body sees, or None.")
                .def("seen", &Gesture::Moment::seen, py::arg("world"), "A point of the scene as the body sees it: left, up, forward.")
                .def("scene", &Gesture::Moment::scene, py::arg("seen"), "And back.");

        gesture.def(py::init([](std::string name, std::function<Gesture::Pose(const Gesture::Moment&)> pose, float length, float in, float out, bool standing) {
                        Gesture g;
                        g.name = std::move(name);
                        g.pose = std::move(pose);
                        g.length = length;
                        g.in = in;
                        g.out = out;
                        g.standing = standing;
                        return g;
                    }),
                    py::arg("name"), py::arg("pose"), py::arg("length") = 0.f, py::arg("blend_in") = Gesture{}.in, py::arg("blend_out") = Gesture{}.out,
                    py::arg("standing") = false,
                    "pose(moment) -> Pose, asked every frame. length 0: until stop(). standing: it needs the hips or the feet, and ends "
                    "when the body moves off.")
                .def_readwrite("name", &Gesture::name)
                .def_readwrite("pose", &Gesture::pose, "The function of the Moment: call it in a pose of your own to build on a ready-made one.")
                .def_readwrite("length", &Gesture::length)
                .def_readwrite("blend_in", &Gesture::in)
                .def_readwrite("blend_out", &Gesture::out)
                .def_readwrite("standing", &Gesture::standing)
                .def_static("wave", &Gesture::wave)
                .def_static("beckon", &Gesture::beckon)
                .def_static("thumbs_up", &Gesture::thumbsUp)
                .def_static("salute", &Gesture::salute)
                .def_static("clap", &Gesture::clap)
                .def_static("cheer", &Gesture::cheer)
                .def_static("shrug", &Gesture::shrug)
                .def_static("nod", &Gesture::nod)
                .def_static("shake_head", &Gesture::shakeHead)
                .def_static("bow", &Gesture::bow)
                .def_static("stretch", &Gesture::stretch)
                .def_static("point", &Gesture::point, py::arg("target") = py::none(), "Straight ahead, or at a point in the scene.")
                .def_static("pick_up", &Gesture::pickUp)
                .def_static("think", &Gesture::think)
                .def_static("cross_arms", &Gesture::crossArms)
                .def_static("hands_on_hips", &Gesture::handsOnHips)
                .def_static("talk", &Gesture::talk)
                .def_static("dance", &Gesture::dance)
                .def_static("kneel", &Gesture::kneel)
                .def_static("sit", &Gesture::sit, py::arg("seat") = py::none(),
                            "On a seat of this height behind the feet, or on what the animator's ground has there.")
                .def_static("names", &Gesture::names, "The names named() knows.")
                .def_static("named", &Gesture::named, py::arg("name"), "One of the above as it is without arguments, or None.");

        // ---- the steps -------------------------------------------------------
        using Motion = HumanoidAnimator::Motion;
        using Ground = HumanoidAnimator::Ground;

        py::class_<HumanoidAnimator> animator(m, "HumanoidAnimator",
                                              "Walks, runs and stands a humanoid model from nothing but where it is going. There are no clips: "
                                              "every foothold is planned from the velocity and looked up on the ground.");

        py::class_<Motion> motion(animator, "Motion", "What the body does this frame, in world space.");
        py::class_<Motion::Ahead>(motion, "Ahead")
                .def(py::init([](float time, const Vector3& position, float yaw) { return Motion::Ahead{time, position, yaw}; }),
                     py::arg("time"), py::arg("position"), py::arg("yaw"))
                .def_readwrite("time", &Motion::Ahead::time)
                .def_readwrite("position", &Motion::Ahead::position)
                .def_readwrite("yaw", &Motion::Ahead::yaw)
                .def_readwrite("wall", &Motion::Ahead::wall, "Where something is in the way: level, straight out from it.");
        motion.def(py::init([](const Vector3& position, float yaw, const Vector3& velocity, bool grounded, float crouch, std::vector<Motion::Ahead> ahead) {
                       return Motion{position, yaw, velocity, grounded, crouch, std::move(ahead)};
                   }),
                   py::arg("position"), py::arg("yaw") = 0.f, py::arg("velocity") = Vector3(), py::arg("grounded") = true, py::arg("crouch") = 0.f,
                   py::arg("ahead") = std::vector<Motion::Ahead>{})
                .def_readwrite("position", &Motion::position, "On the ground, between the feet.")
                .def_readwrite("yaw", &Motion::yaw, "0 faces +Z, positive turns left.")
                .def_readwrite("velocity", &Motion::velocity)
                .def_readwrite("grounded", &Motion::grounded)
                .def_readwrite("crouch", &Motion::crouch, "0 upright, 1 a deep crouch.")
                .def_readwrite("crawl", &Motion::crawl,
                               "0 on its feet, 1 on hands and knees, and between them on the way down or up. The position is then under the "
                               "middle of the trunk.")
                .def_readwrite("lie", &Motion::lie, "From hands and knees to flat on the ground, 0 to 1; `crawl` stays 1 then.")
                .def_readwrite("rolled", &Motion::rolled, "How far it has rolled over to its left while it lies, radians: 0 on its front, pi on its back.")
                .def_property("ahead", copyOf(&Motion::ahead), assignTo(&Motion::ahead),
                               "Where the body will be over the next second, soonest first: without it the velocity is taken to last. "
                               "A copy: assign a list to change it.");

        py::class_<HumanoidAnimator::Foot>(animator, "Foot")
                .def_readonly("position", &HumanoidAnimator::Foot::position, "On the sole, under the ankle.")
                .def_readonly("planted", &HumanoidAnimator::Foot::planted)
                .def_readonly("pitch", &HumanoidAnimator::Foot::pitch, "Toes up, radians.");

        animator.def_static(
                        "create",
                        [](Object3D& model) {
                            std::string problem;
                            auto made = HumanoidAnimator::create(model, &problem);
                            if (!made) throw py::value_error("not a humanoid: " + problem);
                            return made;
                        },
                        py::arg("model"), py::keep_alive<0, 1>(), "Raises ValueError for a model without a human skeleton.")
                .def("set_ground", [](HumanoidAnimator& a, const CharacterController& controller) { a.setGround(controller.groundProbe()); },
                     py::arg("controller"), py::keep_alive<1, 2>(), "Step on what the controller collides with.")
                .def(
                        "set_ground",
                        [](HumanoidAnimator& a, std::function<std::optional<std::pair<Vector3, Vector3>>(const Vector3&, float)> probe) {
                            if (!probe) {
                                a.setGround(nullptr);
                                return;
                            }
                            a.setGround([probe = std::move(probe)](const Vector3& from, float distance) -> std::optional<Ground> {
                                const auto found = probe(from, distance);
                                if (!found) return std::nullopt;
                                return Ground{found->first, found->second};
                            });
                        },
                        py::arg("probe"),
                        "probe(start, distance) -> (point, normal) of the surface straight below `start`, at most `distance` down, or None "
                        "over a drop. None: flat ground.")
                .def("look_at", &HumanoidAnimator::lookAt, py::arg("target"),
                     "The head, and a little of the chest, turn to a point in world space. None: straight ahead.")
                .def("play", &HumanoidAnimator::play, py::arg("gesture"), "Blends a gesture over whatever the body does, in place of the one before it.")
                .def("stop", &HumanoidAnimator::stop, "Ends it.")
                .def_property_readonly("playing", &HumanoidAnimator::playing, "Its name; empty once it ends or is let go.")
                .def("on_footstep", &HumanoidAnimator::onFootstep, py::arg("callback"),
                     "callback(left, position, strength), when a foot comes down; strength is 0 to 1.")
                .def("update", &HumanoidAnimator::update, py::arg("dt"), py::arg("motion"), "Place the model first.")
                .def("reset", &HumanoidAnimator::reset, py::arg("motion"), "Stand still here, forgetting every motion before.")
                .def_property_readonly("rig", &HumanoidAnimator::rig, py::return_value_policy::reference_internal)
                .def("foot", &HumanoidAnimator::foot, py::arg("left"))
                .def_property_readonly("phase", &HumanoidAnimator::phase, "0 to 1 over a left and a right step; 0 is the left foot coming down.");

        // ---- the controller --------------------------------------------------
        using Controller = CharacterController;

        py::class_<Controller> controller(m, "CharacterController",
                                          "Moves a body through the meshes it is given: walking, running, crouching, crawling and jumping, up "
                                          "stairs and slopes, over fences and up walls, sliding along them. No physics engine needed.");

        py::enum_<Controller::Facing>(controller, "Facing")
                .value("Movement", Controller::Facing::Movement, "Turns towards where it is going.")
                .value("View", Controller::Facing::View, "Always faces along the view, and steps sideways and backwards.");

        py::class_<Controller::Settings>(controller, "Settings", "Metres, seconds and radians.")
                .def(py::init<>())
                .def_readwrite("height", &Controller::Settings::height)
                .def_readwrite("crouched_height", &Controller::Settings::crouchedHeight)
                .def_readwrite("crawling_height", &Controller::Settings::crawlingHeight)
                .def_readwrite("radius", &Controller::Settings::radius)
                .def_readwrite("walk_speed", &Controller::Settings::walkSpeed)
                .def_readwrite("run_speed", &Controller::Settings::runSpeed)
                .def_readwrite("crouch_speed", &Controller::Settings::crouchSpeed)
                .def_readwrite("crawl_speed", &Controller::Settings::crawlSpeed, "Half as fast again with `run`.")
                .def_readwrite("acceleration", &Controller::Settings::acceleration)
                .def_readwrite("braking", &Controller::Settings::braking)
                .def_readwrite("momentum", &Controller::Settings::momentum,
                               "0: speed and direction change at once. 1: a run builds up, takes a few steps to stop and swings wide in a turn.")
                .def_readwrite("climb_slowdown", &Controller::Settings::climbSlowdown, "Share of the speed lost on a stair or a 30 degree slope.")
                .def_readwrite("air_control", &Controller::Settings::airControl)
                .def_readwrite("turn_speed", &Controller::Settings::turnSpeed)
                .def_readwrite("facing", &Controller::Settings::facing)
                .def_readwrite("jump_height", &Controller::Settings::jumpHeight)
                .def_readwrite("gravity", &Controller::Settings::gravity)
                .def_readwrite("step_height", &Controller::Settings::stepHeight, "What it walks up without jumping.")
                .def_readwrite("slope_limit", &Controller::Settings::slopeLimit, "Steeper ground it slides down.")
                .def_readwrite("ladder_speed", &Controller::Settings::ladderSpeed, "Up and down; half as fast again with `run`.");

        using Climbable = Controller::Climbable;
        py::class_<Climbable> climbable(controller, "Climbable", "A ladder to climb, in the scene, for one that is no Ladder.");
        py::class_<Climbable::Landing>(climbable, "Landing",
                                       "Level with the top of the last rung, with a handrail on both sides to walk between.")
                .def(py::init<>())
                .def_readwrite("gap", &Climbable::Landing::gap, "From the rungs to its edge.")
                .def_readwrite("rail_offset", &Climbable::Landing::railOffset)
                .def_readwrite("rail_radius", &Climbable::Landing::railRadius)
                .def_readwrite("rail_height", &Climbable::Landing::railHeight);
        climbable.def(py::init<>())
                .def_readwrite("foot", &Climbable::foot, "On the floor, half way between the stiles and in line with the rungs.")
                .def_readwrite("yaw", &Climbable::yaw, "The way the climber faces.")
                .def_readwrite("lean", &Climbable::lean, "From upright, the top away from the climber; radians.")
                .def_readwrite("first", &Climbable::first, "From the foot along the ladder to the middle of the lowest rung.")
                .def_readwrite("spacing", &Climbable::spacing, "From there to the next one.")
                .def_readwrite("rungs", &Climbable::rungs)
                .def_readwrite("radius", &Climbable::radius, "A rung's.")
                .def_readwrite("width", &Climbable::width, "Clear, between the stiles.")
                .def_readwrite("landing", &Climbable::landing, "None: it leads nowhere, up and down again.");

        const auto orNone = [](vehicle::DrivenBuggy* v) { return v ? std::optional(v) : std::nullopt; };
        controller.def(py::init<>())
                .def(py::init<const Controller::Settings&>(), py::arg("settings"))
                .def_readwrite("settings", &Controller::settings)
                .def("add_collider", &Controller::addCollider, py::arg("object"), py::arg("recursive") = true,
                     "Every mesh under `object`, where it is now, becomes ground and walls. The triangles are copied: remove it and add it "
                     "again after moving it.")
                .def("remove_collider", &Controller::removeCollider, py::arg("object"))
                .def("add_ladder", py::overload_cast<industrial::Ladder&>(&Controller::addLadder), py::arg("ladder"),
                     "One to climb, where it is now. Walked up to, at its foot or on its landing, the body takes hold of it; then forward is up "
                     "and back is down, except that what was held to get on goes on the way it went until it is let go. Jumping lets go of the "
                     "ladder. False if there is no climbing it: too few rungs. It is not a wall for that: see add_collider.")
                .def("add_ladder", py::overload_cast<const Climbable&>(&Controller::addLadder), py::arg("ladder"))
                .def("remove_ladder", &Controller::removeLadder, py::arg("ladder"))
                .def("add_vehicle", &Controller::addVehicle, py::arg("vehicle"), py::keep_alive<1, 2>(),
                     "One to drive: a BuggyDrive or a BuggyPhysics. With `use` within reach of it, while it stands still, the body walks round to "
                     "the driver's side and gets in. Then `forward` is the throttle, and back the brakes and after them the reverse gear, `strafe` "
                     "turns the steering wheel and `jump` is the handbrake. `use` again stops the car and gets out, if there is room to stand "
                     "beside it. `run` hurries it in and out. Outside, the car is in the body's way.")
                .def("remove_vehicle", &Controller::removeVehicle, py::arg("vehicle"))
                .def("take_wheel", &Controller::takeWheel, py::arg("vehicle"), py::keep_alive<1, 2>(), "At its wheel at once, wherever the body is now.")
                .def("teleport", &Controller::teleport, py::arg("position"), py::arg("yaw") = 0.f, "Also gets it off a ladder and out of a car.")
                .def(
                        "update",
                        [](Controller& c, float dt, float forward, float strafe, bool run, bool jump, bool crouch, float viewYaw, bool use, bool crawl, bool lie, bool roll) {
                            Controller::Input input;
                            input.forward = forward;
                            input.strafe = strafe;
                            input.run = run;
                            input.jump = jump;
                            input.crouch = crouch;
                            input.viewYaw = viewYaw;
                            input.use = use;
                            input.crawl = crawl;
                            input.lie = lie;
                            input.roll = roll;
                            c.update(dt, input);
                        },
                        py::arg("dt"), py::arg("forward") = 0.f, py::arg("strafe") = 0.f, py::arg("run") = false, py::arg("jump") = false,
                        py::arg("crouch") = false, py::arg("view_yaw") = 0.f, py::arg("use") = false, py::arg("crawl") = false, py::arg("lie") = false, py::arg("roll") = false,
                        "forward and strafe: -1 to 1, along the view and to its left. view_yaw: where the view looks, 0 along +Z. use: into "
                        "the car within reach, or out of it. jump: with a fence in the way, over that with a hand on it; onto what is higher "
                        "than a step and up to 2.35 m it climbs. crawl: on hands and knees for as long as it is set, or there is no room to "
                        "stand up. lie: flat on the ground, and strafe then rolls it over sideways. roll: forward over a shoulder and up "
                        "again, if there is room.")
                .def_property_readonly("position", [](const Controller& c) { return c.position(); }, "Between the feet.")
                .def_property_readonly("velocity", [](const Controller& c) { return c.velocity(); })
                .def_property_readonly("yaw", &Controller::yaw)
                .def_property_readonly("grounded", &Controller::grounded)
                .def_property_readonly("crouched", &Controller::crouched)
                .def_property_readonly("crawling", &Controller::crawling, "On hands and knees, or on the way down or up.")
                .def_property_readonly("lying", &Controller::lying, "Flat on the ground, or between there and hands and knees.")
                .def_property_readonly("tumbling", &Controller::tumbling, "Rolling forward over a shoulder; that counts as grounded.")
                .def_property_readonly("vaulting", &Controller::vaulting, "On its way over a fence; that counts as grounded.")
                .def_property_readonly("scrambling", &Controller::scrambling, "On its way up onto something; that counts as grounded.")
                .def_property_readonly("climbing", &Controller::climbing, "On a ladder; that counts as grounded.")
                .def_property_readonly("driving", &Controller::driving, "At the wheel, where the input goes to the car.")
                .def_property_readonly("vehicle", [orNone](const Controller& c) { return orNone(c.vehicle()); }, "The car it is in or gets into, or None.")
                .def_property_readonly("vehicle_in_reach", [orNone](const Controller& c) { return orNone(c.vehicleInReach()); },
                                       "The one that `use` would take it to from here, or None.")
                .def("motion", &Controller::motion, "What HumanoidAnimator.update wants to know.")
                .def("clearance", &Controller::clearance, py::arg("a"), py::arg("b"), py::arg("margin") = 0.2f,
                     "The closest thing on the way from a to b, as a share of it: for a camera that must not go through walls.")
                .def("place", &Controller::place, py::arg("node"), "Puts a node where the body is.");
    }

}// namespace threepp_py
