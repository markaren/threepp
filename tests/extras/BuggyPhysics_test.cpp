// The buggy in a PhysxWorld: it drives as it does without one, and the world's bodies feel it.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/character/CharacterController.hpp"
#include "threepp/extras/character/HumanoidAnimator.hpp"
#include "threepp/extras/character/HumanoidModel.hpp"
#include "threepp/extras/character/HumanoidRig.hpp"
#include "threepp/extras/vehicle/BuggyDrive.hpp"
#include "threepp/extras/vehicle/BuggyPhysics.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinAbs;
using vehicle::Buggy;
using vehicle::BuggyDrive;
using vehicle::BuggyInput;
using vehicle::BuggyPhysics;

namespace {

    constexpr float kFrame = 1.f / 60.f;

    std::shared_ptr<Mesh> box(const Vector3& size, const Vector3& at) {

        auto mesh = Mesh::create(BoxGeometry::create(size.x, size.y, size.z), MeshBasicMaterial::create());
        mesh->position.copy(at);
        return mesh;
    }

    struct Yard {

        std::shared_ptr<Scene> scene = Scene::create();
        std::shared_ptr<Buggy> car = Buggy::create();
        PhysxWorld world;
        std::unique_ptr<BuggyPhysics> drive;

        Yard() {
            scene->add(car);
            world.addStatic(::physx::PxBoxGeometry(200.f, 0.5f, 1000.f), ::physx::PxTransform(::physx::PxVec3(0.f, -0.5f, 0.f)));
            drive = std::make_unique<BuggyPhysics>(world, *car);
            drive->place({});
        }
        void run(float seconds, const std::function<BuggyInput()>& hands, const std::function<void()>& look = {}) {
            for (int i = 0; i < static_cast<int>(std::round(seconds / kFrame)); ++i) {
                drive->input = hands();
                world.step(kFrame);
                drive->update();
                if (look) look();
            }
        }
        void run(float seconds, const BuggyInput& input) {
            run(seconds, [&] { return input; });
        }
        [[nodiscard]] Vector3 axis(float x, float y, float z) const {
            return Vector3(x, y, z).applyQuaternion(car->quaternion);
        }
    };

}// namespace

TEST_CASE("In PhysX the buggy stands and parks") {

    Yard yard;
    const Vector3 there = yard.car->position;
    CHECK_THAT(there.y, WithinAbs(0.f, 0.03f));
    yard.run(4.f, BuggyInput{});
    CHECK(yard.car->position.distanceTo(there) < 0.005f);
    CHECK(yard.drive->dynamics().wheelsOnGround() == 4);
}

TEST_CASE("The buggy drives the same line with PhysX and without") {

    Yard yard;
    const auto car = Buggy::create();
    BuggyDrive drive(*car);
    const auto ground = box({400.f, 1.f, 2000.f}, {0.f, -0.5f, 0.f});
    drive.addCollider(*ground);
    drive.place({});

    float t = 0.f;
    const auto hands = [&] { return BuggyInput{t < 3.f ? 1.f : 0.3f, t < 2.f ? 0.f : 0.5f * std::sin(t), t > 4.5f && t < 5.f}; };
    yard.run(8.f, hands, [&] {
        drive.input = hands();
        drive.update(kFrame);
        t += kFrame;
    });
    CAPTURE(yard.car->position.x, yard.car->position.z, car->position.x, car->position.z);
    CHECK(car->position.length() > 50.f);
    CHECK(yard.car->position.distanceTo(car->position) < 0.02f * car->position.length());
    CHECK_THAT(yard.drive->dynamics().speed(), WithinAbs(drive.dynamics().speed(), 0.5f));
}

TEST_CASE("The buggy goes through a stack of crates") {

    Yard yard;
    std::vector<std::shared_ptr<Mesh>> crates;
    for (int y = 0; y < 3; ++y) {
        for (int x = -1; x <= 1; ++x) {
            crates.push_back(box({0.7f, 0.7f, 0.7f}, {0.75f * static_cast<float>(x), 0.35f + 0.7f * static_cast<float>(y), 30.f}));
            yard.scene->add(crates.back());
            yard.world.add(*crates.back(), 60.f);// 20 kg
        }
    }
    yard.run(5.f, BuggyInput{1.f});
    CHECK(yard.car->position.z > 31.f);
    CHECK(yard.drive->dynamics().speed() > 8.f);
    int moved = 0;
    for (const auto& crate : crates) moved += std::abs(crate->position.z - 30.f) > 0.5f;
    CHECK(moved >= 5);
    CHECK(yard.axis(0.f, 1.f, 0.f).y > 0.9f);
}

TEST_CASE("In PhysX a wall stops the buggy") {

    Yard yard;
    yard.world.addStatic(::physx::PxBoxGeometry(10.f, 3.f, 0.5f), ::physx::PxTransform(::physx::PxVec3(0.f, 3.f, 90.5f)));
    float fastest = 0.f;
    yard.run(8.f, [] { return BuggyInput{1.f}; }, [&] { fastest = std::max(fastest, yard.drive->dynamics().speed()); });
    CHECK(fastest > 20.f);
    // its nose is 1.8 m before its middle
    CHECK(yard.car->position.z > 85.f);
    CHECK(yard.car->position.z < 90.f - 1.6f);
    CHECK(yard.axis(0.f, 1.f, 0.f).y > 0.9f);
}

TEST_CASE("Over whoops the buggy keeps its speed with PhysX as without") {

    // 0.38 m high and 6 m apart, as triangles
    auto ground = PlaneGeometry::create(20.f, 90.f, 20, 450);
    ground->rotateX(-math::PI / 2.f);
    ground->translate(0.f, 0.f, 35.f);
    auto& place = *ground->getAttribute<float>("position");
    for (int i = 0; i < place.count(); ++i) {
        const float z = place.getZ(i);
        place.setY(i, z > 15.f && z < 57.f ? 0.19f * (1.f - std::cos(math::TWO_PI * (z - 15.f) / 6.f)) : 0.f);
    }
    auto mesh = Mesh::create(ground, MeshBasicMaterial::create());

    const auto slowest = [](vehicle::DrivenBuggy& drive, const std::function<void()>& step) {
        float least = 99.f;
        for (int i = 0; i < 9 * 60; ++i) {
            const float v = drive.dynamics().speed(), z = drive.car().position.z;
            drive.input = {std::clamp(0.45f * (8.5f - v), -1.f, 1.f), drive.dynamics().steerTo({0.f, 0.f, z + 7.f})};
            step();
            if (z > 15.f && z < 57.f) least = std::min(least, v);
        }
        CHECK(drive.car().position.z > 57.f);
        return least;
    };

    auto plainCar = Buggy::create();
    BuggyDrive plain(*plainCar);
    plain.addCollider(*mesh);
    plain.place({});
    CHECK(slowest(plain, [&] { plain.update(kFrame); }) > 4.f);

    auto car = Buggy::create();
    PhysxWorld world;
    world.addStaticTrimesh(*mesh);
    BuggyPhysics drive(world, *car);
    drive.place({});
    CHECK(slowest(drive, [&] {
        world.step(kFrame);
        drive.update();
    }) > 4.f);
}

TEST_CASE("No wall is too thin to stop the buggy") {

    for (const bool triangles : {false, true}) {
        for (const float speed : {8.f, 16.f, 25.f, 36.f}) {
            Yard yard;
            auto wall = triangles ? Mesh::create(PlaneGeometry::create(20.f, 4.f), MeshBasicMaterial::create()) : box({20.f, 4.f, 0.05f}, {});
            wall->position.set(0.f, 2.f, 14.3f);
            if (triangles) wall->rotation.y = math::PI;// its face towards the car
            wall->updateMatrixWorld(true);
            if (triangles) yard.world.addStaticTrimesh(*wall);
            else yard.world.addStatic(*wall);
            yard.drive->dynamics().body.velocity.set(0.f, 0.f, speed);
            float furthest = 0.f;
            yard.run(2.5f, [] { return BuggyInput{1.f}; }, [&] { furthest = std::max(furthest, yard.car->position.z); });
            INFO((triangles ? "triangles" : "a box") << " at " << speed << " m/s");
            CHECK(furthest > 11.f);
            CHECK(furthest < 13.6f);
            CHECK(yard.drive->dynamics().body.velocity.length() < 0.6f * speed + 3.f);
        }
    }
}

TEST_CASE("A wheel knocks a cone aside and does not climb it") {

    Yard yard;
    const auto cone = box({0.3f, 0.6f, 0.3f}, {0.8f, 0.3f, 25.f});
    yard.scene->add(cone);
    yard.world.add(*cone, 60.f);// 3 kg
    float highest = 0.f;
    yard.run(4.5f, [&] { return BuggyInput{std::clamp((10.f - yard.drive->dynamics().speed()) * 0.8f, 0.f, 1.f)}; }, [&] { highest = std::max(highest, yard.car->position.y); });
    CHECK(yard.car->position.z > 24.f);
    CHECK(highest < 0.08f);
    CHECK(cone->position.distanceTo({0.8f, 0.3f, 25.f}) > 1.f);
}

TEST_CASE("What the buggy stands on carries its weight and takes it along") {

    Yard yard;
    // a raft on a spring: it goes down by the car's weight over the spring's rate
    const auto raft = box({4.f, 0.2f, 6.f}, {0.f, 1.f, 100.f});
    yard.scene->add(raft);
    auto* body = yard.world.add(*raft, 200.f);// 960 kg
    body->setRigidDynamicLockFlags(::physx::PxRigidDynamicLockFlag::eLOCK_ANGULAR_X | ::physx::PxRigidDynamicLockFlag::eLOCK_ANGULAR_Y | ::physx::PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z);
    body->setActorFlag(::physx::PxActorFlag::eDISABLE_GRAVITY, true);
    constexpr float rate = 60000.f;
    float along = 0.f;
    yard.world.onPreSubstep([&](float) {
        const auto p = body->getGlobalPose().p;
        const auto v = body->getLinearVelocity();
        body->addForce({0.f, rate * (1.f - p.y) - 9000.f * v.y, 20000.f * (100.f + along - p.z) - 9000.f * v.z});
    });
    yard.drive->place({0.f, 1.f, 100.f});
    yard.run(5.f, BuggyInput{});
    CHECK_THAT(1.f - raft->position.y, WithinAbs(Buggy::mass * 9.81f / rate, 0.02f));
    CHECK_THAT(yard.car->position.y, WithinAbs(raft->position.y + 0.1f, 0.03f));

    const float before = yard.car->position.z - raft->position.z;
    yard.run(4.f, [&] {
        along += kFrame;
        return BuggyInput{};
    });
    CHECK(raft->position.z > 102.f);
    CHECK(std::abs(yard.drive->dynamics().speed()) < 0.2f);// over the raft it does not go
    CHECK_THAT(yard.car->position.z - raft->position.z, WithinAbs(before, 0.15f));
}

TEST_CASE("In PhysX a buggy on its roof lies on its cage until it is put back") {

    Yard yard;
    yard.drive->actor().setGlobalPose(::physx::PxTransform(::physx::PxVec3(0.f, 2.2f, 0.f), ::physx::PxQuat(math::PI, ::physx::PxVec3(0.f, 0.f, 1.f))));
    yard.run(4.f, BuggyInput{});
    CHECK(yard.drive->overturned());
    CHECK(yard.car->position.y > 1.f);
    yard.drive->recover();
    yard.run(1.f, BuggyInput{});
    CHECK_FALSE(yard.drive->overturned());
    CHECK(yard.axis(0.f, 1.f, 0.f).y > 0.999f);
}

TEST_CASE("A slippery material is slippery to the buggy's tyres too") {

    Yard yard;
    yard.run(3.f, BuggyInput{1.f});
    const float dry = yard.drive->dynamics().speed();

    auto* ice = yard.world.physics().createMaterial(0.07f, 0.07f, 0.f);
    yard.world.addStatic(::physx::PxBoxGeometry(200.f, 0.5f, 1000.f), ::physx::PxTransform(::physx::PxVec3(0.f, -0.49f, 0.f)), ice);
    ice->release();
    yard.drive->place({});
    yard.run(3.f, BuggyInput{1.f});
    CHECK(yard.drive->dynamics().speed() > 1.5f);
    CHECK(yard.drive->dynamics().speed() < 0.4f * dry);
}

TEST_CASE("The android gets into the buggy in a PhysxWorld, drives it through crates and gets out") {

    Yard yard;
    const auto ground = box({400.f, 1.f, 400.f}, {0.f, -0.5f, 0.f});
    std::vector<std::shared_ptr<Mesh>> crates;
    for (const float x : {-0.8f, 0.f, 0.8f}) {
        crates.push_back(box({0.7f, 0.7f, 0.7f}, {x, 0.35f, 25.f}));
        yard.scene->add(crates.back());
        yard.world.add(*crates.back(), 60.f);// 20 kg
    }

    auto model = HumanoidModel::create();
    yard.scene->add(model);
    auto animator = HumanoidAnimator::create(*model);
    CharacterController controller;
    controller.addCollider(*ground);
    controller.addVehicle(*yard.drive);
    animator->setGround(controller.groundProbe());
    controller.teleport({-2.f, 0.f, 1.f}, 1.2f);
    controller.place(*model);
    animator->reset(controller.motion());

    const auto step = [&](const CharacterController::Input& input) {
        controller.update(kFrame, input);
        yard.world.step(kFrame);
        yard.drive->update();
        controller.place(*model);
        animator->update(kFrame, controller.motion());
    };
    const auto until = [&](const std::function<bool()>& so, float seconds, const CharacterController::Input& input = {}) {
        for (int i = 0; i < static_cast<int>(seconds / kFrame) && !so(); ++i) step(input);
        return so();
    };
    // Where his hips are, in the car's frame.
    const auto hips = [&] {
        Vector3 left, right;
        animator->rig().node(HumanoidRig::ThighL)->getWorldPosition(left);
        animator->rig().node(HumanoidRig::ThighR)->getWorldPosition(right);
        yard.car->updateWorldMatrix(true, false);
        return Vector3((left + right) * 0.5f).applyMatrix4(Matrix4(*yard.car->matrixWorld).invert());
    };
    CharacterController::Input use, go;
    use.use = true;
    go.forward = 1.f;

    REQUIRE(controller.vehicleInReach() == yard.drive.get());
    step(use);
    REQUIRE(until([&] { return controller.driving(); }, 14.f));
    CHECK(yard.car->position.length() < 0.02f);// it stood still for him

    float loosest = 0.f;
    for (int i = 0; i < 270; ++i) {
        step(go);
        loosest = std::max(loosest, hips().distanceTo(Buggy::cockpit().hips));
    }
    CHECK(yard.car->position.z > 27.f);
    CHECK(loosest < 0.12f);// in his seat, also when it hits them
    int moved = 0;
    for (const auto& crate : crates) moved += crate->position.distanceTo({crate->position.x, 0.35f, 25.f}) > 1.f;
    CHECK(moved == 3);

    step(use);
    REQUIRE(until([&] { return !controller.vehicle(); }, 10.f));
    const Vector3 parked = yard.car->position;
    CHECK_THAT(controller.position().y, WithinAbs(0.f, 0.02f));
    CHECK(controller.position().distanceTo(parked) > 0.95f);
    const Vector3 beside = controller.position();
    for (int i = 0; i < 2 * 60; ++i) step(go);
    CHECK(controller.position().distanceTo(beside) > 1.f);
    CHECK(yard.car->position.distanceTo(parked) < 0.02f);
}

TEST_CASE("The buggy and its world may go in either order") {

    auto car = Buggy::create();
    auto world = std::make_unique<PhysxWorld>();
    auto drive = std::make_unique<BuggyPhysics>(*world, *car);
    world->step(kFrame);
    drive.reset();
    world->step(kFrame);

    drive = std::make_unique<BuggyPhysics>(*world, *car);
    world->step(kFrame);
    world.reset();
    drive.reset();
    SUCCEED();
}
