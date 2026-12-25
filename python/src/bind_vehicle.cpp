// The buggy and the reach truck (extras/vehicle), exposed to Python: made of nothing but numbers, and what drives them.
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
//   truck = tp.ReachTruck()
//   scene.add(truck)
//   drive = tp.ReachTruckPhysics(world, truck)   # with PhysX; see bind_physx.cpp
//   pilot = tp.ReachTruckPilot(warehouse)
//   pilot.eyes = drive.eyes()
//   pilot.fetch("03-12-2-1"); pilot.store("05-04-0-2")
//   # every frame
//   drive.input = pilot.step(drive.state(), dt)
//   world.step(dt)
//   drive.update()
//
// Buggy::cockpit(), and BuggyDynamics::step() for a ground that is neither of the two, are not bound.
#include "bindings.hpp"

#include "threepp/extras/vehicle/Buggy.hpp"
#include "threepp/extras/vehicle/BuggyDrive.hpp"
#include "threepp/extras/vehicle/BuggyDust.hpp"
#include "threepp/extras/vehicle/BuggyDynamics.hpp"
#include "threepp/extras/vehicle/ReachTruck.hpp"
#include "threepp/extras/vehicle/ReachTruckPilot.hpp"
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

        // ---- the reach truck -------------------------------------------------
        py::class_<ReachTruck, Group, std::shared_ptr<ReachTruck>> truck(
                m, "ReachTruck",
                "An electric reach truck, for the pallets of a Warehouse. Every part of it is computed. Its origin is on the floor under the "
                "middle of the axle of its load wheels, and it faces +z, the way its forks point. ReachTruckPhysics drives it in a PhysxWorld, "
                "where it lifts what its forks are under, and ReachTruckPilot fetches a Warehouse's pallets with it.");

        using Pose = ReachTruck::Pose;
        py::class_<Pose>(truck, "Pose", "Where its wheels, its mast and its forks are.")
                .def(py::init([](float steer, float roll, const std::array<float, 2>& loadRoll, float reach, float lift, float shift, float tilt, float brake, float load) {
                         return Pose{steer, roll, loadRoll, reach, lift, shift, tilt, brake, load};
                     }),
                     py::arg("steer") = 0.f, py::arg("roll") = 0.f, py::arg("load_roll") = std::array<float, 2>{}, py::arg("reach") = 0.f,
                     py::arg("lift") = 0.f, py::arg("shift") = 0.f, py::arg("tilt") = 0.f, py::arg("brake") = 0.f, py::arg("load") = 0.f)
                .def_readwrite("steer", &Pose::steer, "Radians the drive wheel is turned about y, from +z.")
                .def_readwrite("roll", &Pose::roll, "Of the drive wheel, radians forwards.")
                .def_readwrite("load_roll", &Pose::loadRoll, "Of the load wheels, left and right. Assign both.")
                .def_readwrite("reach", &Pose::reach, "Of the mast, 0 to ReachTruck.REACH.")
                .def_readwrite("lift", &Pose::lift, "Of the forks, 0 to what the truck was made with.")
                .def_readwrite("shift", &Pose::shift, "Of the forks to the left, up to ReachTruck.SIDESHIFT each way.")
                .def_readwrite("tilt", &Pose::tilt, "Of the forks, radians, their tips up.")
                .def_readwrite("brake", &Pose::brake, "0 to 1, for the lamps.")
                .def_readwrite("load", &Pose::load, "kg on the forks, for the driver's screen.");

        using Controls = ReachTruck::Controls;
        py::class_<Controls>(truck, "Controls", "What its driver asks of it.")
                .def(py::init([](float speed, float steer, float reach, float lift, float shift, float tilt) { return Controls{speed, steer, reach, lift, shift, tilt}; }),
                     py::arg("speed") = 0.f, py::arg("steer") = 0.f, py::arg("reach") = 0.f, py::arg("lift") = 0.f, py::arg("shift") = 0.f, py::arg("tilt") = 0.f)
                .def_readwrite("speed", &Controls::speed, "m/s of the drive wheel over the floor, less than 0 with the forks behind.")
                .def_readwrite("steer", &Controls::steer, "Radians the drive wheel is to be turned about y, from +z: to 2.1 each way.")
                .def_readwrite("reach", &Controls::reach, "Where the mast is to go, as in Pose. So with the rest.")
                .def_readwrite("lift", &Controls::lift)
                .def_readwrite("shift", &Controls::shift)
                .def_readwrite("tilt", &Controls::tilt);

        const ReachTruck::Params plain;
        truck.def(py::init([](const Color& paint, const Color& frame, float lift, const std::string& number, bool driverless) {
                      return ReachTruck::create(ReachTruck::Params{paint, frame, lift, number, driverless});
                  }),
                  py::arg("paint") = plain.paint, py::arg("frame") = plain.frame, py::arg("lift") = plain.lift, py::arg("number") = plain.number,
                  py::arg("driverless") = plain.driverless,
                  "`lift` is how far up the forks go, in metres. `number` is written on it. `driverless` gives it the scanners and the lamps of one "
                  "that drives itself.")
                .def("pose", [](const ReachTruck& t) { return t.pose(); }, "A copy: hand it to set_pose() after a change.")
                .def("set_pose", [](ReachTruck& t, const Pose& to) { t.pose(to); }, py::arg("pose"),
                     "Moves its wheels, the mast's stages with their chains, and the forks. ReachTruckPhysics does this.")
                .def("mast_height", &ReachTruck::mastHeight, py::arg("lift") = 0.f, "Of the top of the mast, with the forks that far up.")
                .def_property("headlights", &ReachTruck::headlights, &ReachTruck::setHeadlights, "The lamps on the roof, with their beams.")
                .def("colliders", [](const ReachTruck& t) {
                         auto c = t.colliders();
                         return std::map<std::string, std::vector<industrial::ColliderBox>>{
                                 {"body", std::move(c.body)}, {"mast", std::move(c.mast)}, {"middle", std::move(c.middle)},
                                 {"inner", std::move(c.inner)}, {"carriage", std::move(c.carriage)}, {"forks", std::move(c.forks)}};
                     },
                     "ColliderBoxes that stand in for its parts, in its frame with the mast back and the forks let down: \"body\", \"mast\" with its "
                     "stages \"middle\" and \"inner\", \"carriage\" and \"forks\". ReachTruckPhysics needs no help with them.");
        truck.attr("WIDTH") = ReachTruck::width;
        truck.attr("WHEELBASE") = ReachTruck::wheelbase;
        truck.attr("REACH") = ReachTruck::reach;
        truck.attr("SIDESHIFT") = ReachTruck::sideshift;
        truck.attr("FORK_LENGTH") = ReachTruck::forkLength;
        truck.attr("FORK_LOW") = ReachTruck::forkLow;// the top of the forks, let down
        truck.attr("MASS") = ReachTruck::mass;
        truck.attr("CAPACITY") = ReachTruck::capacity;
        truck.attr("TOP_SPEED") = ReachTruck::topSpeed;

        // ---- its pilot -------------------------------------------------------
        using Pilot = ReachTruckPilot;
        py::class_<Pilot> pilot(
                m, "ReachTruckPilot",
                "Drives a ReachTruck through a Warehouse, and moves its pallets by the codes of their places. Every frame: "
                "drive.input = pilot.step(drive.state(), dt). It only gives the controls that a driver has, and knows nothing of what holds the "
                "pallet: before a place it looks how the pallet there really stands, and takes it as it is.");
        py::class_<Pilot::State>(pilot, "State", "Where the truck is and what it does, in the world.")
                .def(py::init([](const Vector3& position, float heading, float speed, const Pose& pose) { return Pilot::State{position, heading, speed, pose}; }),
                     py::arg("position") = Vector3(), py::arg("heading") = 0.f, py::arg("speed") = 0.f, py::arg("pose") = Pose{})
                .def_readwrite("position", &Pilot::State::position)
                .def_readwrite("heading", &Pilot::State::heading, "About y, 0 with the forks to +z.")
                .def_readwrite("speed", &Pilot::State::speed, "Of the drive wheel, m/s.")
                .def_readwrite("pose", &Pilot::State::pose);
        py::class_<Pilot::Eyes>(pilot, "Eyes", "What it sees of the world: functions to set, or those of ReachTruckPhysics.eyes().")
                .def(py::init<>())
                .def_readwrite("pallet", &Pilot::Eyes::pallet,
                               "pallet(place) -> the frame of the pallet that stands at about this place, a Matrix4 under its middle with x along its "
                               "length, or None.")
                .def_readwrite("free", &Pilot::Eyes::free,
                               "free(frame, size) -> whether nothing that can move is in a box of this size about the frame's origin, but for the truck "
                               "and what is on its forks.");
        pilot.def(py::init<const industrial::Warehouse&>(), py::arg("warehouse"), py::keep_alive<1, 2>())
                .def_property("eyes", py::cpp_function([](Pilot& p) -> Pilot::Eyes& { return p.eyes; }, py::return_value_policy::reference_internal),
                              py::cpp_function([](Pilot& p, const Pilot::Eyes& eyes) { p.eyes = eyes; }, py::keep_alive<1, 2>()),
                              "Without them it takes the pallets to stand where the warehouse put them, and its way to be free.")
                .def("fetch", &Pilot::fetch, py::arg("code"),
                     "Takes the pallet at that place on its forks, once all it was told before is done. False if there is no such place.")
                .def("store", &Pilot::store, py::arg("code"), "Sets the one on its forks down there.")
                .def("fetch_staged", &Pilot::fetchStaged, py::arg("index"), "The same with the places on the floor by the docks, Warehouse.staged.")
                .def("store_staged", &Pilot::storeStaged, py::arg("index"))
                .def("go", [](Pilot& p, const std::pair<float, float>& to) { p.go({to.first, to.second}); }, py::arg("to"),
                     "To the place on the lanes nearest to (x, z), in the warehouse's frame: inside the hall.")
                .def("stop", &Pilot::stop, "Forgets what was still to do. The next step() stops the truck and its mast where they are.")
                .def_property_readonly("busy", &Pilot::busy)
                .def_property_readonly("doing", &Pilot::doing, "What it is at, in a few words.")
                .def_property_readonly("problem", &Pilot::problem, "Why it gave up what it was told to do: empty while all is well, and again with the next order.")
                .def_property_readonly("way", [](const Pilot& p) {
                         std::vector<std::pair<float, float>> out;
                         for (const auto& v : p.way()) out.emplace_back(v.x, v.y);
                         return out;
                     }, "The way it is driving, as (x, z) in the warehouse's frame.")
                .def("step", &Pilot::step, py::arg("state"), py::arg("dt"), "What the driver does now, as ReachTruck.Controls. Once for every step of the world.");
    }

}// namespace threepp_py
