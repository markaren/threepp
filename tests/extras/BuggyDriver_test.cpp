// The android and the buggy: the way round the car to its driver's side, into the seat, at the wheel, and out
// again.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/character/CharacterController.hpp"
#include "threepp/extras/character/HumanoidAnimator.hpp"
#include "threepp/extras/character/HumanoidModel.hpp"
#include "threepp/extras/character/HumanoidRig.hpp"
#include "threepp/extras/vehicle/BuggyDrive.hpp"

#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <random>
#include <utility>

using namespace threepp;
using Catch::Matchers::WithinAbs;
using vehicle::Buggy;
using vehicle::BuggyDrive;
using Input = CharacterController::Input;

namespace {

    constexpr float dt = 1.f / 60.f;

    struct Trip {

        std::shared_ptr<Scene> scene = Scene::create();
        std::shared_ptr<Buggy> car = Buggy::create();
        BuggyDrive drive{*car};
        std::shared_ptr<Group> model = HumanoidModel::create();
        std::unique_ptr<HumanoidAnimator> animator = HumanoidAnimator::create(*model);
        CharacterController controller;

        // The ground leans this much to the car's left, in radians.
        explicit Trip(const Vector3& at = {1.8f, 0.f, 1.2f}, float yaw = -1.6f, float lean = 0.f) {
            scene->add(car);
            scene->add(model);
            box({400.f, 1.f, 400.f}, {-0.5f * std::sin(lean), -0.5f * std::cos(lean), 0.f}, lean);
            drive.place({});
            animator->setGround(controller.groundProbe());
            controller.addVehicle(drive);
            controller.teleport(at, yaw);
            controller.place(*model);
            animator->reset(controller.motion());
        }

        std::shared_ptr<Mesh> box(const Vector3& size, const Vector3& at, float lean = 0.f) {
            auto mesh = Mesh::create(BoxGeometry::create(size.x, size.y, size.z));
            mesh->position.copy(at);
            mesh->rotation.z = -lean;
            scene->add(mesh);
            drive.addCollider(*mesh);
            controller.addCollider(*mesh);
            return mesh;
        }

        void step(const Input& input) {
            controller.update(dt, input);
            drive.update(dt);
            controller.place(*model);
            animator->update(dt, controller.motion());
        }
        void run(float seconds, const Input& input = {}, const std::function<void()>& look = {}) {
            for (int i = 0; i < static_cast<int>(std::round(seconds / dt)); ++i) {
                step(input);
                if (look) look();
            }
        }
        // Until it is so; false when that takes too long.
        bool until(const std::function<bool()>& so, float seconds, const Input& input = {}, const std::function<void()>& look = {}) {
            for (int i = 0; i < static_cast<int>(std::round(seconds / dt)); ++i) {
                if (so()) return true;
                step(input);
                if (look) look();
            }
            return so();
        }
        void use(Input input = {}) {
            input.use = true;
            step(input);
        }
        bool getIn() {
            use();
            return until([&] { return controller.driving(); }, 14.f);
        }

        // In the car's frame.
        [[nodiscard]] Vector3 seen(Vector3 p) const {
            car->updateWorldMatrix(true, false);
            return p.applyMatrix4(Matrix4(*car->matrixWorld).invert());
        }
        [[nodiscard]] Vector3 joint(HumanoidRig::Joint j) const {
            Vector3 p;
            animator->rig().node(j)->getWorldPosition(p);
            return seen(p);
        }
        [[nodiscard]] bool outside() const {
            const Vector3 p = seen(controller.position());
            return std::abs(p.x) > 0.95f || std::abs(p.z) > 1.85f;
        }
    };

    Input keys(float forward, float strafe = 0.f, bool jump = false) {

        Input input;
        input.forward = forward;
        input.strafe = strafe;
        input.jump = jump;
        return input;
    }

    // Where the grips of the steering wheel are, turned as it is.
    Vector3 grip(const Buggy& car, bool left) {

        const auto c = Buggy::cockpit();
        const Vector3 arm((left ? 1.f : -1.f) * c.steeringWheelRadius, 0.f, 0.f);
        return c.steeringWheel + Vector3(arm).applyAxisAngle(Vector3(c.column).normalize(), car.steeringWheelAngle());
    }

}// namespace

TEST_CASE("he walks round the buggy from any side and gets in") {

    for (int i = 0; i < 8; ++i) {
        const float a = math::TWO_PI * (static_cast<float>(i) + 0.3f) / 8.f;
        CAPTURE(i);
        Trip trip({3.2f * std::sin(a), 0.f, 3.6f * std::cos(a)}, a);
        CHECK(trip.controller.vehicleInReach() == &trip.drive);
        trip.use();
        CHECK(trip.controller.vehicle() == &trip.drive);
        CHECK_FALSE(trip.controller.driving());
        CHECK(trip.controller.vehicleInReach() == nullptr);
        bool through = false;
        REQUIRE(trip.until([&] { return trip.controller.motion().ride.has_value(); }, 8.f, {}, [&] { through |= !trip.outside(); }));
        CHECK_FALSE(through);
        // beside the seat, and in it
        CHECK(trip.seen(trip.controller.position()).distanceTo({1.12f, 0.f, 0.2f}) < 0.08f);
        REQUIRE(trip.until([&] { return trip.controller.driving(); }, 4.f));
        CHECK(trip.joint(HumanoidRig::ThighL).add(trip.joint(HumanoidRig::ThighR)).multiplyScalar(0.5f).distanceTo(Buggy::cockpit().hips) < 0.02f);
        CHECK(trip.controller.grounded());
        CHECK(trip.car->position.length() < 0.03f);// it stands where it was
    }
}

TEST_CASE("he passes by a buggy, and one that is too far off or drives he does not get into") {

    Trip trip({4.2f, 0.f, 0.f});
    CHECK(trip.controller.vehicleInReach() == nullptr);
    trip.use();
    CHECK(trip.controller.vehicle() == nullptr);

    // into its side: it is in his way
    Input into = keys(1.f);
    into.viewYaw = -math::PI / 2;
    trip.run(4.f, into);
    CHECK(trip.controller.vehicle() == nullptr);
    CHECK(trip.outside());
    CHECK(trip.controller.position().x < 1.4f);

    trip.controller.teleport({2.f, 0.f, 0.f});
    trip.drive.input = {1.f};
    trip.run(0.6f);
    CHECK(trip.controller.vehicleInReach() == nullptr);

    trip.drive.place({});
    trip.drive.input = {};
    trip.run(0.2f);
    trip.use();
    REQUIRE(trip.controller.vehicle() == &trip.drive);
    trip.drive.input = {1.f};
    trip.run(1.5f);
    CHECK(trip.controller.vehicle() == nullptr);// it left without him
    CHECK(trip.outside());
}

TEST_CASE("his hands hold the steering wheel and his feet are at the pedals") {

    Trip trip;
    trip.controller.takeWheel(trip.drive);
    REQUIRE(trip.controller.driving());
    const auto c = Buggy::cockpit();
    for (const auto& input : {keys(0.f), keys(0.f, 1.f), keys(0.f, -1.f), keys(0.6f, 0.3f), keys(1.f), keys(-1.f)}) {
        CAPTURE(input.forward, input.strafe);
        // braking takes no longer than this
        trip.run(input.forward < 0.f ? 0.5f : 1.2f, input);
        const auto& pose = trip.car->pose();
        if (input.strafe != 0.f) CHECK(trip.car->steeringWheelAngle() * input.strafe > 0.f);
        for (const bool left : {true, false}) {
            CAPTURE(left);
            const Vector3 wrist = trip.joint(left ? HumanoidRig::HandL : HumanoidRig::HandR), at = grip(*trip.car, left);
            CHECK_THAT(wrist.distanceTo(at), WithinAbs(0.090, 0.012));
            // on the outside of the rim
            CHECK(wrist.distanceTo(c.steeringWheel) > c.steeringWheelRadius);
        }
        // the ball of the foot is over a pedal's face, or that of the rest
        CHECK(trip.joint(HumanoidRig::ToeL).distanceTo(c.footrest) < 0.075f);
        const bool brakes = pose.brake > 0.2f;
        CHECK(brakes == (input.forward < 0.f));
        const Vector3 ball = trip.joint(HumanoidRig::ToeR);
        CHECK(ball.distanceTo(brakes ? c.brake : c.throttle) < 0.09f);
        CHECK(ball.distanceTo(brakes ? c.throttle : c.brake) > ball.distanceTo(brakes ? c.brake : c.throttle));
        // and the head clear of the cage
        CHECK(trip.joint(HumanoidRig::Head).y < c.header - 0.2f);
    }
}

TEST_CASE("he drives off, stops and gets out beside the buggy") {

    Trip trip;
    REQUIRE(trip.getIn());
    trip.run(3.f, keys(1.f));
    CHECK(trip.drive.dynamics().speed() > 9.f);
    CHECK(trip.controller.velocity().length() > 9.f);
    CHECK(trip.car->position.z > 8.f);
    CHECK(trip.controller.position().distanceTo(trip.car->position) < 1.f);
    trip.run(1.f, keys(1.f, 0.6f));
    CHECK(trip.drive.heading() > 0.1f);

    // braking, as one does, when he wants out: that is no way to go
    trip.use(keys(-1.f));
    REQUIRE(trip.until([&] { return !trip.controller.vehicle(); }, 9.f, keys(-1.f)));
    CHECK(trip.controller.grounded());
    CHECK_THAT(trip.controller.position().y, WithinAbs(0., 0.02));
    CHECK(trip.outside());
    CHECK(trip.seen(trip.controller.position()).distanceTo({1.12f, 0.f, 0.2f}) < 0.25f);
    const Vector3 parked = trip.car->position;
    Input along = keys(1.f);// and not into its side
    along.viewYaw = trip.drive.heading();
    trip.run(3.f, along);
    CHECK(trip.car->position.distanceTo(parked) < 0.02f);// the handbrake is on
    CHECK(trip.controller.position().distanceTo(parked) > 3.f);
}

TEST_CASE("he drives on after all, or turns round on the way in and out") {

    Trip trip;
    REQUIRE(trip.getIn());
    trip.run(2.f, keys(1.f));
    trip.use();
    trip.run(0.3f);
    CHECK_FALSE(trip.controller.driving());
    trip.run(0.2f, keys(1.f));
    CHECK(trip.controller.driving());

    REQUIRE(trip.until([&] { return trip.drive.dynamics().speed() < 0.1f; }, 6.f, keys(0.f, 0.f, true)));
    trip.use();
    REQUIRE(trip.until([&] { return trip.controller.motion().ride && trip.controller.motion().ride->along < 1.2f; }, 5.f));
    trip.use();
    REQUIRE(trip.until([&] { return trip.controller.driving(); }, 3.f));
    trip.use();
    REQUIRE(trip.until([&] { return !trip.controller.vehicle(); }, 5.f));
    CHECK(trip.outside());

    trip.run(0.3f);
    trip.use();
    REQUIRE(trip.until([&] { return trip.controller.motion().ride && trip.controller.motion().ride->along > 1.2f; }, 5.f));
    trip.use();
    REQUIRE(trip.until([&] { return !trip.controller.vehicle(); }, 3.f));
    CHECK(trip.outside());
}

TEST_CASE("he stays at the wheel where there is no room to get out") {

    Trip trip;
    trip.box({0.4f, 2.5f, 6.f}, {1.35f, 1.25f, 0.f});
    trip.controller.takeWheel(trip.drive);
    trip.run(0.5f);
    trip.use();
    trip.run(4.f);
    CHECK(trip.controller.driving());
    // past the wall there is
    REQUIRE(trip.until([&] { return trip.car->position.z > 6.f; }, 6.f, keys(1.f)));
    trip.use();
    CHECK(trip.until([&] { return !trip.controller.vehicle(); }, 9.f));
    CHECK(trip.outside());
    CHECK_THAT(trip.controller.position().y, WithinAbs(0., 0.02));
}

TEST_CASE("he gets in and out where the ground leans") {

    for (const float lean : {-0.21f, 0.21f}) {
        CAPTURE(lean);
        const auto ground = [&](const Vector3& p) { return -std::tan(lean) * p.x; };
        Trip trip({2.2f, -std::tan(lean) * 2.2f, 0.9f}, -1.6f, lean);
        trip.run(1.f);
        REQUIRE(trip.getIn());
        CHECK(trip.car->position.length() < 0.12f);
        // his feet are where the car's are
        CHECK(trip.joint(HumanoidRig::ToeL).distanceTo(Buggy::cockpit().footrest) < 0.075f);
        trip.use();
        REQUIRE(trip.until([&] { return !trip.controller.vehicle(); }, 5.f));
        const Vector3 p = trip.controller.position();
        CHECK_THAT(p.y, WithinAbs(ground(p), 0.03));
        CHECK(trip.outside());
        trip.run(1.f);
        CHECK(trip.animator->foot(true).planted);
        CHECK(trip.animator->foot(false).planted);
    }
}

TEST_CASE("he is at the wheel at once, and gone from it when the buggy or he is taken away") {

    Trip trip({30.f, 0.f, 30.f});
    trip.controller.takeWheel(trip.drive);
    CHECK(trip.controller.driving());
    trip.step({});
    CHECK(trip.seen(trip.controller.position()).length() < 0.6f);
    trip.run(1.5f, keys(1.f));
    CHECK(trip.drive.dynamics().speed() > 4.f);
    trip.controller.teleport({5.f, 0.f, -5.f}, 1.f);
    CHECK_FALSE(trip.controller.driving());
    trip.run(1.f);
    CHECK(trip.controller.position().distanceTo({5.f, 0.f, -5.f}) < 0.01f);
    CHECK(trip.drive.input.handbrake);

    trip.controller.takeWheel(trip.drive);
    trip.run(0.5f);
    trip.controller.removeVehicle(trip.drive);
    CHECK(trip.controller.vehicle() == nullptr);
    trip.run(2.f);
    CHECK(trip.controller.grounded());
    CHECK_THAT(trip.controller.position().y, WithinAbs(0., 0.02));
    trip.controller.teleport({1.8f, 0.f, 0.f});
    CHECK(trip.controller.vehicleInReach() == nullptr);
}

TEST_CASE("nothing an input does about a buggy makes the pose fall apart") {

    for (unsigned int seed = 1; seed <= 4; ++seed) {
        Trip trip;
        // things to drive over and into
        trip.box({3.f, 0.25f, 2.f}, {4.f, 0.f, 9.f});
        trip.box({2.f, 2.f, 2.f}, {-7.f, 1.f, 12.f});
        std::mt19937 random(seed);
        std::uniform_real_distribution<float> one(0.f, 1.f);
        Input input;
        int in = 0, out = 0;
        float longest = 0.f, furthest = 0.f, thrown = 0.f, then = 0.f;
        int which = -1;
        bool was = false, aboard = false;
        std::array<Vector3, HumanoidRig::JointCount> before;
        for (int i = 0; i < 60 * 60; ++i) {
            if (i % 24 == 0) {
                input.forward = std::round(2.6f * one(random) - 1.1f);
                input.strafe = std::round(2.f * one(random) - 1.f);
                input.run = one(random) > 0.5f;
                input.jump = one(random) > 0.9f;
                input.viewYaw = math::TWO_PI * one(random);
                input.use = one(random) > 0.6f;
                // on the way he mostly lets it happen
                if (trip.controller.vehicle() && !trip.controller.driving() && one(random) > 0.1f) {
                    input.forward = input.strafe = 0.f;
                    input.jump = false;
                    input.use = one(random) > 0.93f;
                }
            }
            if (!trip.controller.vehicle() && trip.controller.position().distanceTo(trip.car->position) > 5.f) {
                trip.controller.teleport(trip.car->position + Vector3(2.2f, 0.4f, 0.f).applyQuaternion(trip.car->quaternion), 0.f);
            }
            if (trip.drive.overturned()) trip.drive.recover();
            const bool still = aboard;
            trip.step(input);
            aboard = trip.controller.motion().ride.has_value();
            const bool now = trip.controller.driving();
            if (now != was) ++(now ? in : out);
            was = now;
            std::array<Vector3, HumanoidRig::JointCount> at;
            for (int j = 0; j < HumanoidRig::JointCount; ++j) {
                at[j] = trip.joint(static_cast<HumanoidRig::Joint>(j));
                REQUIRE(std::isfinite(at[j].x + at[j].y + at[j].z));
                if (const float v = at[j].distanceTo(before[j]) / dt; still && aboard && v > thrown) {
                    thrown = v;
                    then = trip.controller.motion().ride->along;
                    which = j;
                }
            }
            for (const auto& [hip, ankle] : {std::pair{HumanoidRig::ThighL, HumanoidRig::FootL}, std::pair{HumanoidRig::ThighR, HumanoidRig::FootR}}) {
                longest = std::max(longest, at[hip].distanceTo(at[ankle]));
            }
            if (now) furthest = std::max(furthest, at[HumanoidRig::ThighL].distanceTo(Buggy::cockpit().hips));
            before = at;
        }
        INFO("seed " << seed << ": at the wheel " << in << " times, left it " << out << ", longest leg " << longest << ", from the seat " << furthest << ", fastest " << thrown
                       << ", joint " << which << " at " << then);
        CHECK(in > 2);
        CHECK(out > 2);
        CHECK(longest < trip.animator->rig().legLength() + 1e-3f);
        CHECK(furthest < 0.16f);// the hips are 0.2 m apart
        CHECK(thrown < 7.f);
    }
}
