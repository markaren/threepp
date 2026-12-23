// The buggy (extras/vehicle), exposed to Python: a car made of nothing but numbers, and what drives it.
//
//   car = tp.Buggy()
//   scene.add(car)
//   drive = tp.BuggyDrive(car)              # or tp.BuggyPhysics(world, car), with PhysX; see bind_physx.cpp
//   drive.add_collider(ground)
//   drive.place(tp.Vector3(4, 0, 0))
//   # every frame
//   drive.input.throttle, drive.input.steer = 1.0, 0.2
//   drive.update(dt)
//
//   controller.add_vehicle(drive)           # and the android gets in; see bind_character.cpp
//
// Buggy::cockpit(), and BuggyDynamics::step() for a ground that is neither of the two, are not bound.
#include "bindings.hpp"

#include "threepp/extras/vehicle/Buggy.hpp"
#include "threepp/extras/vehicle/BuggyDrive.hpp"
#include "threepp/extras/vehicle/BuggyDust.hpp"
#include "threepp/extras/vehicle/BuggyDynamics.hpp"
#include "threepp/materials/Material.hpp"

#include <pybind11/functional.h>
#include <pybind11/stl.h>

namespace threepp_py {

    void init_vehicle(py::module_& m) {

        using namespace threepp;
        using namespace threepp::vehicle;

        // ---- the car ---------------------------------------------------------
        py::class_<Buggy, Group, std::shared_ptr<Buggy>> buggy(
                m, "Buggy",
                "A 4x4 for rough ground: two seats in a roll cage, long-travel suspension, an engine behind the seats. Every part of it is "
                "computed. It stands with the ground under its middle at its origin and faces +z, with the driver's seat on the left, +x. "
                "BuggyDrive drives it without a physics engine and BuggyPhysics in a PhysxWorld.");

        py::enum_<Buggy::Corner>(buggy, "Corner", "The order of the wheels, wherever there are four of something.")
                .value("FrontLeft", Buggy::FrontLeft)
                .value("FrontRight", Buggy::FrontRight)
                .value("RearLeft", Buggy::RearLeft)
                .value("RearRight", Buggy::RearRight);

        py::class_<Buggy::Pose> pose(buggy, "Pose", "Where its wheels, its pedals and its needles are.");
        py::class_<Buggy::Pose::Wheel>(pose, "Wheel")
                .def(py::init([](float lift, float steer, float spin) { return Buggy::Pose::Wheel{lift, steer, spin}; }),
                     py::arg("lift") = 0.f, py::arg("steer") = 0.f, py::arg("spin") = 0.f)
                .def_readwrite("lift", &Buggy::Pose::Wheel::lift, "Up from where it is on level ground, -Buggy.DROOP to Buggy.BUMP.")
                .def_readwrite("steer", &Buggy::Pose::Wheel::steer, "Radians, to the left.")
                .def_readwrite("spin", &Buggy::Pose::Wheel::spin, "Radians, rolling forwards.");
        pose.def(py::init([](const std::optional<std::array<Buggy::Pose::Wheel, 4>>& wheels, float throttle, float brake, bool reverse, float speed, float revs) {
                    return Buggy::Pose{wheels.value_or(std::array<Buggy::Pose::Wheel, 4>{}), throttle, brake, reverse, speed, revs};
                }),
                 py::arg("wheels") = py::none(), py::arg("throttle") = 0.f, py::arg("brake") = 0.f, py::arg("reverse") = false,
                 py::arg("speed") = 0.f, py::arg("revs") = 0.f, "Without `wheels` all four are as on level ground.")
                .def_readwrite("wheels", &Buggy::Pose::wheels, "Four, in the order of Buggy.Corner. Assign the whole list.")
                .def_readwrite("throttle", &Buggy::Pose::throttle, "0 to 1, of the pedal.")
                .def_readwrite("brake", &Buggy::Pose::brake, "0 to 1, of the pedal; it lights the brake lamps.")
                .def_readwrite("reverse", &Buggy::Pose::reverse, "The lamps for it.")
                .def_readwrite("speed", &Buggy::Pose::speed, "m/s, on the dial.")
                .def_readwrite("revs", &Buggy::Pose::revs, "0 to 1 of what the engine turns at most, on the dial.");

        const Buggy::Params look;
        buggy.def(py::init([](const Color& paint, const Color& frame, const Color& accent, const Color& springs, bool roof, bool spareWheel, bool flag) {
                      return Buggy::create(Buggy::Params{paint, frame, accent, springs, roof, spareWheel, flag});
                  }),
                  py::arg("paint") = look.paint, py::arg("frame") = look.frame, py::arg("accent") = look.accent, py::arg("springs") = look.springs,
                  py::arg("roof") = look.roof, py::arg("spare_wheel") = look.spareWheel, py::arg("flag") = look.flag,
                  "`frame` is the colour of the cage and the suspension, `accent` that of the anodised parts. The roof has a bar of lamps, "
                  "and the flag is on a whip.")
                .def("pose", [](const Buggy& b) { return b.pose(); }, "A copy: hand it to set_pose() after a change.")
                .def("set_pose", [](Buggy& b, const Buggy::Pose& to) { b.pose(to); }, py::arg("pose"),
                     "Moves the wheels, and the arms, springs, shafts and the steering wheel with them. Whatever drives the car does this.")
                .def("hub", &Buggy::hub, py::arg("corner"), "Where a wheel's centre is, in the car's frame.")
                .def("shade", &Buggy::shade, py::arg("ground"),
                     "Darkens the ground under the car by as much of the sky as it hides, for GLRenderer: give it the ground's material, after any "
                     "grain that has. VulkanRenderer traces that and takes no notice.")
                .def_property_readonly("steering_wheel_angle", &Buggy::steeringWheelAngle, "Radians to the left.")
                .def_property("headlights", &Buggy::headlights, &Buggy::setHeadlights, "The lamps in the nose and on the roof, with their beams.")
                .def_static("colliders", &Buggy::colliders,
                            "ColliderBoxes that stand in for the body, without the wheels, in the car's frame. BuggyPhysics needs no help "
                            "with them: they are for a car that only stands there.");

        buggy.attr("WHEELBASE") = Buggy::wheelbase;
        buggy.attr("TRACK") = Buggy::track;
        buggy.attr("WHEEL_RADIUS") = Buggy::wheelRadius;
        buggy.attr("WHEEL_WIDTH") = Buggy::wheelWidth;
        buggy.attr("HUB_HEIGHT") = Buggy::hubHeight;
        buggy.attr("BUMP") = Buggy::bump;
        buggy.attr("DROOP") = Buggy::droop;
        buggy.attr("MAX_STEER") = Buggy::maxSteer;
        buggy.attr("MASS") = Buggy::mass;
        buggy.attr("CLEARANCE") = Buggy::clearance;

        // ---- how it moves ----------------------------------------------------
        py::class_<BuggyInput>(m, "BuggyInput", "What the driver does.")
                .def(py::init([](float throttle, float steer, bool handbrake) { return BuggyInput{throttle, steer, handbrake}; }),
                     py::arg("throttle") = 0.f, py::arg("steer") = 0.f, py::arg("handbrake") = false)
                .def_readwrite("throttle", &BuggyInput::throttle, "1 is full throttle. Below 0 it brakes, and once it stands it backs away.")
                .def_readwrite("steer", &BuggyInput::steer, "1 is all the way to the left, -1 to the right.")
                .def_readwrite("handbrake", &BuggyInput::handbrake);

        using Dynamics = BuggyDynamics;
        using Settings = BuggyDynamics::Settings;
        py::class_<Dynamics> dynamics(m, "BuggyDynamics", "How a buggy moves, of the one that a BuggyDrive or a BuggyPhysics drives.");

        const Settings usual;
        py::class_<Settings>(dynamics, "Settings")
                .def(py::init([](float power, float pull, float topSpeed, float grip, float ride, float damping, float antiRoll, float rearDrive, float help, float gravity) {
                         return Settings{power, pull, topSpeed, grip, ride, damping, antiRoll, rearDrive, help, gravity};
                     }),
                     py::arg("power") = usual.power, py::arg("pull") = usual.pull, py::arg("top_speed") = usual.topSpeed, py::arg("grip") = usual.grip,
                     py::arg("ride") = usual.ride, py::arg("damping") = usual.damping, py::arg("anti_roll") = usual.antiRoll, py::arg("rear_drive") = usual.rearDrive,
                     py::arg("help") = usual.help, py::arg("gravity") = usual.gravity)
                .def_readwrite("power", &Settings::power, "kW")
                .def_readwrite("pull", &Settings::pull, "m/s2 that full throttle speeds it up by, as long as the power lasts.")
                .def_readwrite("top_speed", &Settings::topSpeed, "m/s")
                .def_readwrite("grip", &Settings::grip, "Of the tyres, on ground that has none of its own.")
                .def_readwrite("ride", &Settings::ride, "Hz that the body rises and falls at on its springs: lower is softer.")
                .def_readwrite("damping", &Settings::damping, "A share of what suits it.")
                .def_readwrite("anti_roll", &Settings::antiRoll, "Likewise.")
                .def_readwrite("rear_drive", &Settings::rearDrive, "The rear wheels' share of the drive.")
                .def_readwrite("help", &Settings::help, "How much the car helps, 0 to 1: holds its tail, eases off the gas in a bend and lands a jump on four wheels.")
                .def_readwrite("gravity", &Settings::gravity);

        py::class_<Dynamics::Body>(dynamics, "Body", "The car as a body, in the world.")
                .def_readwrite("position", &Dynamics::Body::position, "Of its origin, on the ground under its middle.")
                .def_readwrite("rotation", &Dynamics::Body::rotation)
                .def_readwrite("velocity", &Dynamics::Body::velocity, "Of the centre of mass.")
                .def_readwrite("spin", &Dynamics::Body::spin, "Radians per second, about the world's axes.");

        py::class_<Dynamics::Wheel>(dynamics, "Wheel", "What a wheel does.")
                .def_readonly("lift", &Dynamics::Wheel::lift, "Up from where it is on level ground.")
                .def_readonly("steer", &Dynamics::Wheel::steer, "Radians, to the left.")
                .def_readonly("spin", &Dynamics::Wheel::spin, "Radians, rolling forwards.")
                .def_readonly("speed", &Dynamics::Wheel::speed, "Radians per second.")
                .def_readonly("load", &Dynamics::Wheel::load, "N, on the ground.")
                .def_readonly("slide", &Dynamics::Wheel::slide, "m/s of the tread over the ground.")
                .def_readonly("grounded", &Dynamics::Wheel::grounded)
                .def_readonly("contact", &Dynamics::Wheel::contact, "Where it touches the ground, in the world.")
                .def_readonly("normal", &Dynamics::Wheel::normal, "Of the ground there.");

        dynamics.def_readwrite("settings", &Dynamics::settings, "They may change at any time.")
                .def_readwrite("body", &Dynamics::body)
                .def_property_readonly("wheels", [](const Dynamics& d) { return d.wheels(); }, "Four, in the order of Buggy.Corner: copies, as they are now.")
                .def_property_readonly("wheels_on_ground", &Dynamics::wheelsOnGround)
                .def_property_readonly("speed", &Dynamics::speed, "m/s along its nose, over the ground.")
                .def_property_readonly("revs", &Dynamics::revs, "0 to 1 of what the engine turns at most.")
                .def_property_readonly("throttle", &Dynamics::throttle)
                .def_property_readonly("brake", &Dynamics::brake)
                .def_property_readonly("acceleration", [](const Dynamics& d) { return d.acceleration(); },
                                       "What a driver feels, m/s2 in the car's axes and without gravity, eased.")
                .def("steer_to", &Dynamics::steerTo, py::arg("place"),
                     "What to steer with to drive through `place`, for a driver who follows a way: aim at a point of it as far ahead as the car "
                     "goes in half a second and a few metres.");

        // ---- who drives it ---------------------------------------------------
        py::class_<DrivenBuggy>(m, "DrivenBuggy", "A Buggy that drives, whatever it drives on: a BuggyDrive or a BuggyPhysics.")
                .def_readwrite("input", &DrivenBuggy::input, "It stays so until it is changed. With a character at the wheel, what the character does.")
                .def_property_readonly("car", &DrivenBuggy::car)
                .def_property_readonly("dynamics", py::overload_cast<>(&DrivenBuggy::dynamics), py::return_value_policy::reference_internal,
                                       "Its speed, what its wheels do, and the settings.")
                .def("place", &DrivenBuggy::place, py::arg("position"), py::arg("heading") = 0.f,
                     "Lets the car stand on what is under `position`, with its nose towards +z turned by `heading` radians.")
                .def("recover", &DrivenBuggy::recover, "Back on its wheels, where it is.")
                .def_property_readonly("heading", &DrivenBuggy::heading, "The way its nose points, around y from +z.")
                .def_property_readonly("overturned", &DrivenBuggy::overturned, "Whether it lies on its side or its roof and will not get up by itself.");

        py::class_<BuggyDrive, DrivenBuggy>(
                m, "BuggyDrive",
                "Drives a Buggy over the meshes of a scene, without a physics engine. The meshes stay where they are and give way to nothing: for "
                "things that move see BuggyPhysics, which drives the same. The car is to be a child of the scene, or of something at the origin.")
                .def(py::init<Buggy&, const Settings&>(), py::arg("car"), py::arg("settings") = Settings{}, py::keep_alive<1, 2>())
                .def("add_collider", &BuggyDrive::addCollider, py::arg("object"), py::arg("grip") = 1.f, py::arg("recursive") = true,
                     "Something to drive on and to run into: every mesh under `object`, where it is now, but not the car itself. The triangles are "
                     "copied: add it again after moving it. `grip` is what tyres find on it: 1 on rock and dry soil, 0.6 on loose gravel, 0.15 "
                     "on ice.")
                .def("remove_collider", &BuggyDrive::removeCollider, py::arg("object"))
                .def("update", &BuggyDrive::update, py::arg("dt"), "Drives on by dt and moves the car.");

        // ---- the dust behind it ----------------------------------------------
        const BuggyDust::Params dry;
        py::class_<BuggyDust, Group, std::shared_ptr<BuggyDust>>(
                m, "BuggyDust",
                "What the wheels of a buggy throw up on dry ground: a cloud that hangs behind it, and grit where a wheel spins or slides. It is to be "
                "a child of the scene, or of something at the origin.")
                .def(py::init([](const Color& color, float amount, const Vector3& wind, std::function<float(const Vector3&)> ground) {
                         return BuggyDust::create(BuggyDust::Params{color, amount, wind, std::move(ground)});
                     }),
                     py::arg("color") = dry.color, py::arg("amount") = dry.amount, py::arg("wind") = dry.wind, py::arg("ground") = py::none(),
                     "ground(place) -> how dusty it is there, 0 to 1. Without it, it is the same everywhere.")
                .def_property("color", [](BuggyDust& d) -> Color& { return d.params.color; }, [](BuggyDust& d, const Color& c) { d.params.color = c; },
                              "Of the ground, dry.")
                .def_property("amount", [](const BuggyDust& d) { return d.params.amount; }, [](BuggyDust& d, float amount) { d.params.amount = amount; },
                              "0 none, 1 dry soil and gravel.")
                .def_property("wind", [](BuggyDust& d) -> Vector3& { return d.params.wind; }, [](BuggyDust& d, const Vector3& wind) { d.params.wind = wind; },
                              "m/s.")
                .def("update", &BuggyDust::update, py::arg("dt"), py::arg("dynamics"), "Once the car has moved: update(dt, drive.dynamics).")
                .def("clear", &BuggyDust::clear, "All of it gone at once, for a car that was put somewhere else.");
    }

}// namespace threepp_py
