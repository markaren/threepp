// The reach truck in a PhysxWorld: it drives, lifts what its forks are under, and works in a warehouse.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/industrial/WarehousePhysics.hpp"
#include "threepp/extras/sensors/ContactSensor.hpp"
#include "threepp/extras/sensors/Imu.hpp"
#include "threepp/extras/vehicle/ReachTruckPhysics.hpp"
#include "threepp/extras/vehicle/ReachTruckPilot.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <vector>

using namespace threepp;
using namespace ::physx;
using Catch::Matchers::WithinAbs;
using industrial::Warehouse;
using vehicle::ReachTruck;
using vehicle::ReachTruckPhysics;
using vehicle::ReachTruckPilot;

namespace {

    constexpr float kFrame = 1.f / 60.f;

    struct Yard {

        std::shared_ptr<Scene> scene = Scene::create();
        std::shared_ptr<ReachTruck> truck = ReachTruck::create();
        PhysxWorld world;
        std::unique_ptr<ReachTruckPhysics> drive;

        Yard() {
            scene->add(truck);
            world.addStatic(PxBoxGeometry(100.f, 0.5f, 100.f), PxTransform(PxVec3(0.f, -0.5f, 0.f)));
            drive = std::make_unique<ReachTruckPhysics>(world, *truck);
            drive->place({});
        }
        void run(float seconds) {
            for (int i = 0; i < static_cast<int>(std::round(seconds / kFrame)); ++i) {
                world.step(kFrame);
                drive->update();
            }
        }
        // A pallet of three runners and a deck, with goods on it, so far before the axle.
        PxRigidDynamic* pallet(float kg, float ahead) {
            auto& physics = world.physics();
            auto* body = physics.createRigidDynamic(PxTransform(PxVec3(0.f, 0.f, ahead)));
            auto* wood = physics.createMaterial(0.5f, 0.45f, 0.f);
            const auto add = [&](const PxVec3& half, const PxVec3& at) {
                auto* s = physics.createShape(PxBoxGeometry(half), *wood, true);
                s->setLocalPose(PxTransform(at));
                body->attachShape(*s);
                s->release();
            };
            for (const float x : {-0.35f, 0.f, 0.35f}) add({0.05f, 0.05f, 0.6f}, {x, 0.05f, 0.f});
            add({0.4f, 0.022f, 0.6f}, {0.f, 0.122f, 0.f});
            add({0.38f, 0.4f, 0.58f}, {0.f, 0.544f, 0.f});
            PxRigidBodyExt::setMassAndUpdateInertia(*body, kg);
            world.scene().addActor(*body);
            wood->release();
            return body;
        }
        // Forks in, up, and the mast back.
        void take(float lift) {
            drive->input.lift = 0.016f;
            run(1.f);
            drive->input.reach = ReachTruck::reach;
            run(4.f);
            drive->input.lift = lift;
            run(3.f + 2.f * lift);
        }
    };

}// namespace

TEST_CASE("The truck stands, drives, turns and holds its place") {

    Yard yard;
    yard.run(1.f);
    CHECK_THAT(yard.drive->position().y, WithinAbs(0., 0.005));
    CHECK(yard.drive->position().length() < 0.01f);

    yard.drive->input.speed = 2.f;
    yard.run(5.f);
    CHECK_THAT(yard.drive->speed(), WithinAbs(2., 0.05));
    CHECK(yard.drive->position().z > 6.f);
    CHECK_THAT(yard.drive->position().x, WithinAbs(0., 0.05));

    yard.drive->input.speed = 0.f;
    yard.run(3.f);
    const auto stopped = yard.drive->position();
    yard.run(3.f);
    CHECK(yard.drive->position().distanceTo(stopped) < 0.005f);

    // Nor does it creep the other way when its mast rolls.
    for (const float reach : {ReachTruck::reach, 0.f}) {
        yard.drive->input.reach = reach;
        yard.run(1.5f);
        CHECK(yard.drive->position().distanceTo(stopped) < 0.004f);
        yard.run(3.f);
    }

    // With its wheel turned across it turns about the axle of its load wheels, where its origin is.
    yard.drive->input.steer = std::atan2(ReachTruck::wheelbase, ReachTruck::driveAside);
    yard.run(2.f);
    yard.drive->input.speed = -0.8f;
    yard.run(3.f);
    CHECK(yard.drive->heading() > 0.8f);
    CHECK(yard.drive->position().distanceTo(stopped) < 0.05f);
}

TEST_CASE("The truck can be put somewhere else with its mast up, and is there at once") {

    Yard yard;
    yard.drive->input.lift = 4.f;
    yard.drive->input.reach = ReachTruck::reach;
    yard.run(10.f);
    REQUIRE(yard.drive->pose().lift > 3.9f);
    const Vector3 there(10.f, 0.f, 5.f);
    yard.drive->place(there, 1.f);
    CHECK(yard.drive->pose().lift < 0.001f);
    // a frame too short for the world to go on in
    yard.world.step(1e-4f);
    yard.drive->update();
    CHECK(yard.truck->position.distanceTo(there) < 0.001f);
    yard.run(2.f);
    CHECK(yard.drive->position().distanceTo(there) < 0.005f);
    CHECK_THAT(yard.drive->heading(), WithinAbs(1., 0.005));
}

TEST_CASE("The truck lifts a pallet, weighs it, carries it and sets it down") {

    const float kg = GENERATE(200.f, 900.f);
    Yard yard;
    auto* load = yard.pallet(kg, 0.84f);
    yard.take(2.f);
    CHECK_THAT(load->getGlobalPose().p.y, WithinAbs(2. + ReachTruck::forkLow - 0.1, 0.03));
    CHECK_THAT(yard.drive->load(), WithinAbs(kg, 0.12 * kg));
    yard.drive->input.reach = 0.f;
    yard.run(4.f);
    yard.drive->input.lift = 0.1f;
    yard.run(6.f);
    const auto on = yard.drive->chassis().getGlobalPose().transformInv(load->getGlobalPose().p);
    yard.drive->input.speed = -2.f;
    yard.run(4.f);
    yard.drive->input.speed = 0.f;
    yard.run(2.f);
    const auto still = yard.drive->chassis().getGlobalPose().transformInv(load->getGlobalPose().p);
    CHECK((on - still).magnitude() < 0.02f);
    CHECK(load->getGlobalPose().p.z < -3.f);

    yard.drive->input.lift = 0.f;
    yard.run(2.f);
    CHECK_THAT(load->getGlobalPose().p.y, WithinAbs(0., 0.005));
    CHECK(yard.drive->load() < 30.f);
}

TEST_CASE("The truck does not lift more than it can") {

    Yard yard;
    auto* load = yard.pallet(2600.f, 0.84f);
    yard.take(1.f);
    CHECK(load->getGlobalPose().p.y < 0.05f);
    CHECK(yard.drive->pose().lift < 0.1f);
    CHECK(yard.drive->load() > ReachTruck::capacity);
    CHECK(yard.drive->load() < 1.2f * ReachTruck::capacity);
}

TEST_CASE("The truck is out of the world again when it is gone, and may outlive it") {

    {
        Yard yard;
        auto& scene = yard.world.scene();
        CHECK(scene.getNbArticulations() == 1);
        yard.drive.reset();
        CHECK(scene.getNbArticulations() == 0);
        yard.world.step(kFrame);
    }
    {// what rides on it is told
        Yard yard;
        Imu imu(*yard.truck);
        ContactSensor contacts(*yard.truck);
        yard.world.registerSensor(&imu);
        yard.world.registerSensor(&contacts);
        yard.run(0.2f);
        CHECK(imu.attached());
        yard.drive.reset();
        CHECK_FALSE(imu.attached());
        for (int i = 0; i < 10; ++i) yard.world.step(kFrame);
    }
    auto truck = ReachTruck::create();
    std::optional<PhysxWorld> world;
    world.emplace();
    ReachTruckPhysics drive(*world, *truck);
    world.reset();
}

TEST_CASE("The pilot moves a pallet of loose goods, and they stay on it") {

    Warehouse::Params params;
    params.length = 18.f;
    params.width = 30.f;
    params.docks = 2;
    params.stagingFill = 0.f;
    const auto scene = Scene::create();
    const auto warehouse = Warehouse::create(params);
    scene->add(warehouse);
    scene->updateMatrixWorld(true);
    PhysxWorld world;
    const auto bodies = industrial::addWarehouse(world, *warehouse, true);
    const auto truck = ReachTruck::create();
    scene->add(truck);
    ReachTruckPhysics drive(world, *truck);
    const auto& node = warehouse->nodes()[static_cast<std::size_t>(warehouse->lanes().front().to)];
    drive.place({node.x, 0.f, node.y}, 0.5f * math::PI);
    ReachTruckPilot pilot(*warehouse);
    pilot.eyes = drive.eyes();

    const auto& places = warehouse->racks().places();
    const Warehouse::Location* from = nullptr;
    for (const auto& l : warehouse->locations()) {
        const auto& p = places[l.place];
        if (l.level == 1 && p.load == industrial::LoadKind::Cartons && !industrial::makeLoadPieces(p.load, p.loadRoom, p.loadSeed).empty()) from = &l;
    }
    REQUIRE(from);
    auto* pallet = bodies.pallets[from->place];
    const auto goods = industrial::unpack(world, *warehouse, bodies, {from->place}).at(0);
    REQUIRE(goods.size() > 3);
    std::vector<PxVec3> before;
    for (auto* b : goods) before.push_back(pallet->getGlobalPose().transformInv(b->getGlobalPose().p));

    pilot.fetch(from->code);
    pilot.storeStaged(0);
    for (float t = 0.f; pilot.busy() && t < 200.f; t += kFrame) {
        drive.input = pilot.step(drive.state(), kFrame);
        world.step(kFrame);
        drive.update();
    }
    CHECK(pilot.problem() == "");
    CHECK((pallet->getGlobalPose().p - toPxVec3(warehouse->staged()[0].position)).magnitude() < 0.03f);
    for (std::size_t i = 0; i < goods.size(); ++i) {
        CHECK((pallet->getGlobalPose().transformInv(goods[i]->getGlobalPose().p) - before[i]).magnitude() < 0.05f);
    }
}

TEST_CASE("The pilot moves the pallets of a warehouse, and touches no other") {

    Warehouse::Params params;
    params.length = 18.f;
    params.width = 30.f;
    params.docks = 2;
    params.stagingFill = 0.4f;
    const auto scene = Scene::create();
    const auto warehouse = Warehouse::create(params);
    scene->add(warehouse);
    scene->updateMatrixWorld(true);
    PhysxWorld world;
    const auto bodies = industrial::addWarehouse(world, *warehouse, true);
    const auto truck = ReachTruck::create();
    scene->add(truck);
    ReachTruckPhysics drive(world, *truck);
    const auto& node = warehouse->nodes()[static_cast<std::size_t>(warehouse->lanes().front().to)];
    drive.place({node.x, 0.f, node.y}, 0.5f * math::PI);
    ReachTruckPilot pilot(*warehouse);
    pilot.eyes = drive.eyes();

    // One high up, to a place on the floor by the docks.
    const auto& places = warehouse->racks().places();
    const Warehouse::Location* from = nullptr;
    for (const auto& l : warehouse->locations()) {
        if (l.level == 2 && places[static_cast<std::size_t>(l.place)].occupied) from = &l;
    }
    REQUIRE(from);
    const auto& staged = warehouse->staged();
    std::optional<std::size_t> to;
    for (std::size_t i = 0; i < staged.size(); ++i) {
        const auto& p = staged[i].position;
        const bool open = std::none_of(staged.begin(), staged.end(), [&](const auto& s) { return s.occupied && std::abs(s.position.x - p.x) < 1.1f && s.position.z > p.z - 0.3f; });
        if (open && !to) to = i;
    }
    REQUIRE(to);

    auto* moved = bodies.pallets[static_cast<std::size_t>(from->place)];
    REQUIRE(moved);
    std::vector<std::pair<PxRigidActor*, PxTransform>> others;
    for (const auto* all : {&bodies.pallets, &bodies.staged}) {
        for (auto* b : *all) {
            if (b && b != moved) others.emplace_back(b, b->getGlobalPose());
        }
    }

    const auto work = [&](const char* until = nullptr) {
        float t = 0.f;
        for (; pilot.busy() && t < 200.f && !(until && pilot.doing() == until && drive.pose().reach > 0.3f); t += kFrame) {
            drive.input = pilot.step(drive.state(), kFrame);
            world.step(kFrame);
            drive.update();
        }
        return t;
    };
    pilot.fetch(from->code);
    pilot.storeStaged(*to);
    work("taking the pallet");
    REQUIRE(pilot.busy());
    // Stopped with its forks in the rack, it comes out of there before it does anything else.
    pilot.stop();
    for (int i = 0; i < 60; ++i) {
        drive.input = pilot.step(drive.state(), kFrame);
        world.step(kFrame);
    }
    pilot.fetch(from->code);
    pilot.storeStaged(*to);
    const float t = work();
    CHECK(pilot.problem() == "");
    CHECK(t < 200.f);
    const auto is = moved->getGlobalPose();
    CHECK((is.p - toPxVec3(staged[*to].position)).magnitude() < 0.03f);
    CHECK(is.q.getBasisVector1().y > 0.9999f);
    CHECK(std::all_of(others.begin(), others.end(), [](const auto& o) { return (o.first->getGlobalPose().p - o.second.p).magnitude() < 0.002f; }));

    // Up against something that it does not see, for that is no body that can move, it gets no further, and says so.
    // It is to stand free of the walls: put into one it is thrown out, and where to is anyone's guess.
    const float x = -0.5f * warehouse->hall().innerLength() + 2.f;
    world.addStatic(PxBoxGeometry(0.25f, 0.5f, 1.5f), PxTransform(PxVec3(x + 1.75f, 0.5f, node.y)));
    drive.place({x, 0.f, node.y}, 0.5f * math::PI);
    pilot.fetch(from->code);
    CHECK(work() < 60.f);
    CHECK(pilot.problem() == "something holds it back");
}
