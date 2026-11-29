// PhysxVehicle at rest and coasting: what holds a stopped car where it is, and
// what slows one that is let run.
//
// PhysX swaps the slip-based tire force for a "sticky tire" constraint once a
// wheel is nearly at rest, and that constraint is a damper, not a lock: against
// gravity on a grade the car settles at g * sin / damping. At PhysX's stock
// damping a fully braked car backed down a 10 % grade at 0.7 km/h (1.8 m in
// 10 s) and slid sideways parked across it. PhysxVehicleBaseSettings has the
// account, and the two dampings these cases hold to their jobs: the stiff one
// that holds a braked car, and the soft one that lets an unbraked car roll.
//
// Coasting, direct drive has no engine to hold the car back: the engine brake
// (PhysxVehicleSettings::engineBrakeTorque) is that, and off unless asked for.
//
// Two vehicles: a wheel finds the ground through another vehicle's chassis,
// as through its own, rather than standing on its roof and throwing the car.
//
// Physics alone on a tilted slab, a fixed 1/60 s clock (the game's 1/120 s
// for the two-vehicle cases), no renderer.

#include <catch2/catch_test_macros.hpp>

#include "threepp/extras/physx/PhysxVehicle.hpp"
#include "threepp/extras/physx/PhysxWorld.hpp"

#include "threepp/math/MathUtils.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>

using namespace threepp;

namespace {

    constexpr float kDt = 1.f / 60.f;
    // The chassis' middle over the road at rest, for the tuning below.
    constexpr float kRide = 0.996f;

    // The Range Rover Evoque of examples/projects/Vehicle and of the Python
    // binding's defaults, on evoque_rig.py's tires (mu 1.1).
    PhysxVehicle::Settings evoque() {

        PhysxVehicle::Settings s;
        s.chassisWidth = 1.95f;
        s.chassisHeight = 1.4f;
        s.chassisLength = 4.4f;
        s.wheelbase = 2.66f;
        s.trackWidth = 1.65f;
        s.drivenWheels = {true, true, true, true};
        s.maxThrottleTorque = 1500.f;
        s.wheelDampingRate = 1.5f;
        s.tireFriction = 1.1f;
        s.longitudinalStiffness = 100'000.f;
        return s;
    }

    // A slab that climbs `grade` (rise over run) towards +Z, with a car on it
    // facing `heading` radians round the slab's normal from straight uphill.
    struct Hill {
        PhysxWorld world;
        Quaternion tilt;
        Vector3 up;
        std::unique_ptr<PhysxVehicle> car;
        Vector3 start;

        explicit Hill(float grade, float heading = 0.f, float engineBrake = 0.f) {

            const float a = std::atan(grade);
            tilt.setFromAxisAngle({1, 0, 0}, -a);
            up.set(0, 1, 0).applyQuaternion(tilt);

            world.addStatic(::physx::PxBoxGeometry(100.f, 0.5f, 400.f),
                            toPxTransform(up.clone().multiplyScalar(-0.5f), tilt));

            auto s = evoque();
            s.engineBrakeTorque = engineBrake;
            s.spawnPosition = up.clone().multiplyScalar(kRide);
            s.spawnRotation = tilt.clone().multiply(Quaternion().setFromAxisAngle({0, 1, 0}, heading));
            car = std::make_unique<PhysxVehicle>(world, s);
            start = position();
        }

        Vector3 position() const {
            const auto p = car->chassisPose().p;
            return {p.x, p.y, p.z};
        }

        // How far the chassis has moved ALONG the slab since the spawn (m). The
        // suspension settling into the slab is not the car going anywhere.
        float moved() const {
            Vector3 d = position().sub(start);
            return d.addScaledVector(up, -d.dot(up)).length();
        }

        void run(float seconds, float throttle, float brake) {
            car->setThrottle(throttle);
            car->setBrake(brake);
            const int n = static_cast<int>(std::lround(seconds / kDt));
            for (int i = 0; i < n; ++i) world.step(kDt);
        }
    };

}// namespace

TEST_CASE("A vehicle stands on a Y-up height field and falls through a Z-up one", "[physx][vehicle]") {

    // 60 m x 60 m of gentle swell (+-10 cm) at 0.5 m, the car spawned over the
    // middle. PhysxVehicle is Y-up; a Z-up field is a vertical wall in its world,
    // so the car falls past it. The dune-buggy met exactly that (2026-10-15) and
    // built its ground from trimesh tiles instead.
    constexpr int kN = 121;
    constexpr float kCell = 0.5f, kX0 = -30.f;
    std::vector<float> h(static_cast<std::size_t>(kN) * kN);
    for (int iz = 0; iz < kN; ++iz) {
        for (int ix = 0; ix < kN; ++ix) {
            const float x = kX0 + ix * kCell, z = kX0 + iz * kCell;
            h[static_cast<std::size_t>(iz) * kN + ix] = 0.1f * std::sin(0.3f * x) * std::cos(0.2f * z);
        }
    }

    auto restY = [&](PhysxWorld::HeightFieldUp up) {
        PhysxWorld world;
        REQUIRE(world.addStaticHeightField(h, kN, kN, kCell, Vector3(kX0, 0.f, kX0), 0.5f, nullptr, up));
        auto s = evoque();
        s.spawnPosition = Vector3(0, kRide + 0.3f, 0);
        PhysxVehicle car(world, s);
        car.setBrake(1.f);
        for (int i = 0; i < static_cast<int>(std::lround(3.f / kDt)); ++i) world.step(kDt);
        return car.chassisPose().p.y;
    };

    const float onY = restY(PhysxWorld::HeightFieldUp::Y);
    const float onZ = restY(PhysxWorld::HeightFieldUp::Z);
    INFO("chassis y after 3 s: Y-up field " << onY << ", Z-up field " << onZ);
    CHECK(std::abs(onY - kRide) < 0.25f);// resting on the field, at ride height
    CHECK(onZ < -10.f);                  // nothing under it
}


TEST_CASE("A fully braked vehicle stands still on a grade", "[physx][vehicle]") {

    struct Case {
        float grade;
        float heading;
        const char* what;
    };
    const Case cases[] = {
            {0.10f, 0.f, "10 %, nose uphill"},
            {0.10f, math::PI, "10 %, nose downhill"},
            {0.10f, math::PI / 2, "10 %, across the grade"},
            {0.13f, 0.f, "13 %, nose uphill"},
            {0.13f, math::PI, "13 %, nose downhill"},
            {0.13f, math::PI / 2, "13 %, across the grade"},
            {0.13f, math::PI / 4, "13 %, askew"},
            {0.25f, 0.f, "25 %, nose uphill"},
    };

    for (const auto& c : cases) {
        CAPTURE(c.what);
        Hill hill(c.grade, c.heading);
        hill.run(10.f, 0.f, 1.f);
        CHECK(hill.moved() < 0.01f);
        CHECK(std::abs(hill.car->forwardSpeed()) < 1e-3f);
    }
}

TEST_CASE("Any brake at all holds it, as the handbrake does a parked car", "[physx][vehicle]") {

    Hill hill(0.13f);
    hill.run(10.f, 0.f, 0.2f);
    CHECK(hill.moved() < 0.01f);
}

TEST_CASE("Let go on a grade, the vehicle rolls away", "[physx][vehicle]") {

    // The hold is the brake's, not the tires': with the brakes off the wheels
    // are free and nothing may keep the car on the hill.
    SECTION("from a braked stop") {
        Hill hill(0.10f);
        hill.run(1.f, 0.f, 1.f);
        REQUIRE(hill.moved() < 0.01f);
        hill.run(5.f, 0.f, 0.f);
        CHECK(hill.car->forwardSpeed() < -3.f);// 13 km/h backwards, measured
        CHECK(hill.moved() > 8.f);
    }

    SECTION("never braked") {
        Hill hill(0.10f);
        hill.run(5.f, 0.f, 0.f);
        CHECK(hill.car->forwardSpeed() < -3.f);
    }

    // Sideways is the tires' own: parked across the grade there is nothing to
    // roll on, brake or no brake.
    SECTION("but not sideways") {
        Hill hill(0.13f, math::PI / 2);
        hill.run(10.f, 0.f, 0.f);
        CHECK(hill.moved() < 0.01f);
    }
}

TEST_CASE("The hold lets go for the throttle", "[physx][vehicle]") {

    Hill hill(0.10f);
    hill.run(2.f, 0.f, 1.f);
    REQUIRE(hill.moved() < 0.01f);
    hill.run(6.f, 0.5f, 0.f);
    CHECK(hill.car->forwardSpeed() > 15.f);// 59 km/h up the grade, measured
}

TEST_CASE("A vehicle braked to a stop on the flat stays there", "[physx][vehicle]") {

    Hill flat(0.f);
    flat.run(4.f, 1.f, 0.f);
    REQUIRE(flat.car->forwardSpeed() > 25.f);// 110 km/h, measured
    flat.run(6.f, 0.f, 1.f);
    CHECK(std::abs(flat.car->forwardSpeed()) < 1e-3f);
    const float at = flat.moved();
    flat.run(4.f, 0.f, 1.f);
    CHECK(std::abs(flat.moved() - at) < 1e-3f);
}

TEST_CASE("On ground that moves, the hold does not nail the vehicle to the world", "[physx][vehicle]") {

    // The sticky constraint pulls the contact patch towards rest in the WORLD,
    // so on a deck under way the stiff damping would leave the car behind:
    // there both directions stay soft, as they were (see the settings). Soft
    // still drags (the car slips back at some 0.2 m/s, as it always has), and
    // that is the bound here: with the stiff damping it was 5.3 m and 2.1 m.
    const ::physx::PxVec3 ways[] = {{0, 0, 1}, {1, 0, 0}};// ahead, sideways
    const float bounds[] = {2.5f, 1.f};

    for (int k = 0; k < 2; ++k) {
        CAPTURE(k);
        PhysxWorld world;
        auto* deck = world.physics().createRigidDynamic(::physx::PxTransform(::physx::PxVec3(0, -0.5f, 0)));
        auto* shape = world.physics().createShape(::physx::PxBoxGeometry(50.f, 0.5f, 50.f), world.defaultMaterial(), true);
        deck->attachShape(*shape);
        shape->release();
        deck->setRigidBodyFlag(::physx::PxRigidBodyFlag::eKINEMATIC, true);
        world.scene().addActor(*deck);

        auto s = evoque();
        s.spawnPosition = {0, kRide, 0};
        PhysxVehicle car(world, s);
        car.setBrake(1.f);
        // A vehicle asleep is left behind whatever its tires do (PhysX wakes
        // it for the throttle and the steering only): not what is asked here.
        car.chassisActor()->setSleepThreshold(0.f);

        // At rest for a second, up to 1 m/s over two, and on to ten.
        float travelled = 0.f;
        for (int i = 1; i <= 600; ++i) {
            const float v = i <= 60 ? 0.f : std::min(1.f, static_cast<float>(i - 60) / 120.f);
            travelled += v * kDt;
            deck->setKinematicTarget(::physx::PxTransform(ways[k] * travelled + ::physx::PxVec3(0, -0.5f, 0)));
            world.step(kDt);
        }
        REQUIRE(travelled > 8.f);
        CHECK(travelled - car.chassisPose().p.dot(ways[k]) < bounds[k]);
    }
}

TEST_CASE("Engine braking holds a coasting vehicle back", "[physx][vehicle]") {

    constexpr float kTorque = 75.f;// N*m a wheel: 750 N on these four

    // Up to speed for 2 s on the flat, then 4 s with the throttle released:
    // the speed at each end. (One PhysxWorld at a time: PhysX's foundation.)
    struct Coast {
        float before, after;
    };
    const auto coast = [](float torque, bool neutral = false) {
        Hill flat(0.f, 0.f, torque);
        flat.run(2.f, 1.f, 0.f);
        const float before = flat.car->forwardSpeed();
        if (neutral) flat.car->setGear(PhysxVehicle::Gear::Neutral);
        flat.run(4.f, 0.f, 0.f);
        return Coast{before, flat.car->forwardSpeed()};
    };

    SECTION("on the flat") {
        const Coast free = coast(0.f), geared = coast(kTorque);
        // Under the throttle there is none of it: the same car to the bit.
        REQUIRE(free.before > 15.f);
        REQUIRE(geared.before == free.before);
        // 750 N on 1500 kg (and the wheels) over 4 s: some 1.8 m/s the fewer.
        CHECK(free.after - geared.after > 1.2f);
        CHECK(free.after - geared.after < 2.4f);
    }

    SECTION("in neutral there is none") {
        CHECK(coast(kTorque, true).after == coast(0.f).after);
    }

    SECTION("down a grade it settles where the free car is still gathering speed") {
        // Nose downhill on 10 %, let go and never braked. Gravity's 1470 N has
        // only the chassis' damping against it in the free car (150 N s/m: 35
        // km/h in the end); the engine's 750 N leave it some 17.
        {
            Hill free(0.10f, math::PI);
            free.run(30.f, 0.f, 0.f);
            CHECK(free.car->forwardSpeed() > 7.f);// 27 km/h after 30 s, measured
        }
        Hill geared(0.10f, math::PI, kTorque);
        geared.run(30.f, 0.f, 0.f);
        CHECK(geared.car->forwardSpeed() > 3.5f);// it does roll away: nothing of it under the idle speed
        CHECK(geared.car->forwardSpeed() < 6.f);

        // A lower gear, under way.
        geared.car->setEngineBrakeTorque(2.f * kTorque);
        geared.run(20.f, 0.f, 0.f);
        CHECK(geared.car->forwardSpeed() > 1.5f);// the idle speed: under it the engine lets go
        CHECK(geared.car->forwardSpeed() < 3.5f);
    }
}

namespace {

    // The dune-buggy's car: the wheels stand just outside a slim chassis box
    // (track 1.80, box 1.70 wide) and are mounted above the box's middle, so a
    // wheel's road query starts just above the roof of a car alongside.
    constexpr float kBuggyRide = 0.55f;// the chassis' middle over the road at rest

    PhysxVehicle::Settings buggy(bool wheelsHitOtherVehicles) {

        PhysxVehicle::Settings s;
        s.chassisWidth = 1.70f;
        s.chassisHeight = 0.30f;
        s.chassisLength = 3.2f;
        s.chassisMass = 850.f;
        s.wheelbase = 2.64f;
        s.trackWidth = 1.80f;
        s.wheelMass = 28.f;
        s.suspensionTravelDist = 0.55f;
        s.suspensionAttachmentY = 0.205f;
        s.suspensionStiffness = 10'690.f;// a quarter of the weight over 0.195 m of static jounce
        s.suspensionDamping = 1266.f;    // 0.42 of critical
        s.drivenWheels = {true, true, true, true};
        s.maxThrottleTorque = 600.f;
        s.maxBrakeTorque = 590.f;
        s.tireFriction = 1.18f;
        s.longitudinalStiffness = 60'000.f;
        s.lateralStiffness = 52'000.f;
        s.wheelDampingRate = 0.6f;
        s.wheelsHitOtherVehicles = wheelsHitOtherVehicles;
        return s;
    }

    // The game's clock: PhysX at 1/120 s, one step per call.
    constexpr float kBuggyDt = 1.f / 120.f;

    PhysxWorld::Settings buggyClock() {
        PhysxWorld::Settings s;
        s.fixedTimestep = kBuggyDt;
        s.maxSubSteps = 1;
        return s;
    }

    // Two buggies on a flat slab, and the worst either did: how far its
    // chassis rose over the ride height, and how fast it spun.
    struct Pair {
        PhysxWorld world{buggyClock()};
        bool seeEachOther;
        std::unique_ptr<PhysxVehicle> a, b;
        float rise = 0.f, spin = 0.f;

        explicit Pair(bool see): seeEachOther(see) {
            world.addStatic(::physx::PxBoxGeometry(100.f, 0.5f, 100.f),
                            ::physx::PxTransform(::physx::PxVec3(0, -0.5f, 0)));
        }

        std::unique_ptr<PhysxVehicle> spawn(const Vector3& at) {
            auto s = buggy(seeEachOther);
            s.spawnPosition = at;
            return std::make_unique<PhysxVehicle>(world, s);
        }

        void run(float seconds, float throttle, float brake) {
            for (auto* car : {a.get(), b.get()}) {
                if (!car) continue;
                car->setThrottle(throttle);
                car->setBrake(brake);
            }
            const int n = static_cast<int>(std::lround(seconds / kBuggyDt));
            for (int i = 0; i < n; ++i) {
                world.step(kBuggyDt);
                for (auto* car : {a.get(), b.get()}) {
                    if (!car) continue;
                    rise = std::max(rise, car->chassisPose().p.y - kBuggyRide);
                    spin = std::max(spin, car->chassisActor()->getAngularVelocity().magnitude());
                }
            }
        }
    };

}// namespace

TEST_CASE("Two vehicles side by side do not stand on each other's roof", "[physx][vehicle]") {

    // 1.72 m apart: the boxes 2 cm clear of each other, each car's inner
    // wheels over the other's roof. Parked, then driven off together.
    const auto sideBySide = [](bool seeEachOther) {
        Pair p(seeEachOther);
        p.a = p.spawn({0, kBuggyRide, 0});
        p.b = p.spawn({1.72f, kBuggyRide, 0});
        p.run(2.f, 0.f, 1.f);
        p.run(3.f, 0.5f, 0.f);
        return std::pair{p.rise, p.spin};
    };

    SECTION("the wheels find the ground through the other car") {
        const auto [rise, spin] = sideBySide(false);
        INFO("rise " << rise << " m, spin " << spin << " rad/s");
        CHECK(rise < 0.05f);// 0 m, 0.04 rad/s, measured
        CHECK(spin < 0.5f);
    }

    SECTION("a wheel that takes the other car's roof for road throws its own") {
        // 0.13 m and 3.2 rad/s here, measured. The dune-buggy game, with its
        // own tyre forces on top, threw a car 1.1 m up at 34 rad/s.
        const auto [rise, spin] = sideBySide(true);
        INFO("rise " << rise << " m, spin " << spin << " rad/s");
        CHECK(rise > 0.05f);
        CHECK(spin > 1.f);
    }
}

TEST_CASE("A vehicle landing next to another does not launch it", "[physx][vehicle]") {

    // Dropped 1.5 m alongside a parked car, 2 cm clear of it, its inner wheels
    // over the parked car's roof and the parked car's wheels under its box.
    // The drop is the only height either may have.
    const auto landing = [](bool seeEachOther, float x) {
        auto p = std::make_unique<Pair>(seeEachOther);
        p->a = p->spawn({0, kBuggyRide, 0});
        p->run(1.f, 0.f, 1.f);
        p->b = p->spawn({x, kBuggyRide + 1.5f, 0});
        p->run(4.f, 0.f, 1.f);
        return p;
    };

    SECTION("the wheels find the ground through the other car") {
        const auto p = landing(false, 1.72f);
        INFO("rise " << p->rise << " m, spin " << p->spin << " rad/s");
        CHECK(p->rise < 1.55f);
        CHECK(p->spin < 0.5f);// 0 rad/s, measured
    }

    SECTION("on top of the other, its chassis rests on the other's") {
        const auto p = landing(false, 0.f);
        INFO("rise " << p->rise << " m, spin " << p->spin << " rad/s");
        CHECK(p->rise < 1.55f);
        CHECK(p->spin < 0.5f);// 0.007 rad/s, measured
        CHECK(std::abs(p->b->chassisPose().p.y - (p->a->chassisPose().p.y + 0.30f)) < 0.05f);// box on box
    }

    SECTION("a wheel that takes the other car's roof for road throws the cars") {
        // 5.0 rad/s here, measured. In the dune-buggy game the parked car
        // went 22 m up, spinning at 59 rad/s.
        const auto p = landing(true, 1.72f);
        INFO("rise " << p->rise << " m, spin " << p->spin << " rad/s");
        CHECK(p->spin > 1.f);
    }
}

namespace {

    // Dropped over empty space (nothing for a wheel's road query to find): the
    // metres the chassis has fallen after `seconds`, and the world's own pull.
    struct FreeFall {
        float fell;
        float speed;
    };

    FreeFall freeFall(const Vector3& gravity, float seconds, const Vector3* changeTo = nullptr,
                      float changeAfter = 0.f) {

        PhysxWorld::Settings ws;
        ws.gravity = gravity;
        PhysxWorld world(ws);

        auto s = evoque();
        s.spawnPosition = {0, 50.f, 0};
        PhysxVehicle car(world, s);

        const int n = static_cast<int>(std::lround(seconds / kDt));
        const int at = static_cast<int>(std::lround(changeAfter / kDt));
        for (int i = 0; i < n; ++i) {
            if (changeTo && i == at) world.setGravity(*changeTo);
            world.step(kDt);
        }
        return {50.f - car.chassisPose().p.y, -car.chassisActor()->getLinearVelocity().y};
    }

}// namespace

TEST_CASE("A vehicle falls with the world's gravity", "[physx][vehicle]") {

    // The chassis actor has PhysX gravity switched off and the vehicle integrates
    // its own, so a world with another pull reaches it only if the vehicle asks.
    constexpr float kT = 0.4f;
    const auto expected = [](float g) { return 0.5f * g * kT * kT; };

    SECTION("in a world with no gravity it does not fall") {
        const auto r = freeFall({0, 0, 0}, kT);
        INFO("fell " << r.fell << " m");
        CHECK(std::abs(r.fell) < 0.01f);
        CHECK(std::abs(r.speed) < 0.01f);
    }

    SECTION("in a world with twice the gravity it falls twice as far") {
        const auto earth = freeFall({0, -9.81f, 0}, kT);
        const auto twice = freeFall({0, -19.62f, 0}, kT);
        INFO("fell " << earth.fell << " m at 9.81, " << twice.fell << " m at 19.62");
        CHECK(std::abs(earth.fell - expected(9.81f)) < 0.1f * expected(9.81f));
        CHECK(std::abs(twice.fell - expected(19.62f)) < 0.1f * expected(19.62f));
    }

    SECTION("a gravity that is not along -Y pulls it that way") {
        PhysxWorld::Settings ws;
        ws.gravity = Vector3(4.f, 0.f, 0.f);
        PhysxWorld world(ws);
        auto s = evoque();
        s.spawnPosition = {0, 50.f, 0};
        PhysxVehicle car(world, s);
        for (int i = 0; i < static_cast<int>(std::lround(kT / kDt)); ++i) world.step(kDt);
        const auto p = car.chassisPose().p;
        INFO("chassis at " << p.x << ", " << p.y << ", " << p.z);
        CHECK(std::abs(p.y - 50.f) < 0.05f);
        CHECK(std::abs(p.x - 0.5f * 4.f * kT * kT) < 0.05f);
    }

    SECTION("a gravity changed after the vehicle was made is the one it falls with") {
        // 0.2 s at 9.81, then none: the speed it had stays (less the chassis'
        // damping) instead of going on to build up as it did under 9.81.
        const Vector3 none(0, 0, 0);
        const auto r = freeFall({0, -9.81f, 0}, 0.4f, &none, 0.2f);
        INFO("speed " << r.speed << " m/s");
        CHECK(r.speed > 1.7f);
        CHECK(r.speed < 2.1f);// 9.81 for 0.4 s would be 3.9 m/s
    }
}
