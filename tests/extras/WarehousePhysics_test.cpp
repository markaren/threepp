// The PhysX bodies of a warehouse.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/industrial/WarehousePhysics.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace threepp;
using namespace threepp::industrial;
using Catch::Matchers::WithinAbs;

namespace {

    Warehouse::Params few() {

        Warehouse::Params p;
        p.length = 18.f;
        p.width = 30.f;
        p.docks = 2;
        p.dockOpen = 1.f;
        p.stagingFill = 1.f;
        return p;
    }

    const ::physx::PxRigidActor* below(PhysxWorld& world, const Vector3& from, float& height) {

        ::physx::PxRaycastBuffer hit;
        if (!world.scene().raycast(toPxVec3(from), {0, -1, 0}, 50.f, hit) || !hit.hasBlock) return nullptr;
        height = hit.block.position.y;
        return hit.block.actor;
    }

}// namespace

TEST_CASE("A warehouse's lanes, levellers and yard are floor to stand on, and its pallets are bodies") {

    const auto warehouse = Warehouse::create(few());
    Scene scene;
    scene.add(warehouse);
    PhysxWorld world;
    const auto bodies = addWarehouse(world, *warehouse);
    REQUIRE(bodies.building);

    float height = -9.f;
    for (const auto& l : warehouse->lanes()) {
        const auto &a = warehouse->nodes()[static_cast<std::size_t>(l.from)], &b = warehouse->nodes()[static_cast<std::size_t>(l.to)];
        for (const float t : {0.1f, 0.5f, 0.9f}) {
            const Vector2 p = a + (b - a) * t;
            INFO("way " << static_cast<int>(l.way) << " at " << p.x << ", " << p.y);
            CHECK(below(world, {p.x, 1.9f, p.y}, height) == bodies.building);
            CHECK_THAT(height, WithinAbs(0., 0.02));
        }
    }
    for (const auto& d : warehouse->docks()) {
        CHECK(below(world, {d.x, 1.f, -0.5f * warehouse->hall().innerWidth() + 0.5f}, height) == bodies.building);
        CHECK_THAT(height, WithinAbs(0., 0.02));
        CHECK(below(world, {d.x, 0.5f, -0.5f * warehouse->hall().innerWidth() - 6.f}, height) == bodies.building);
        CHECK_THAT(height, WithinAbs(warehouse->groundLevel(), 0.02));
    }

    const auto& places = warehouse->racks().places();
    REQUIRE(bodies.pallets.size() == places.size());
    REQUIRE(bodies.staged.size() == warehouse->staged().size());
    for (std::size_t i = 0; i < places.size(); ++i) CHECK((bodies.pallets[i] != nullptr) == places[i].occupied);
    for (std::size_t i = 0; i < bodies.staged.size(); ++i) {
        const auto& s = warehouse->staged()[i];
        CHECK((bodies.staged[i] != nullptr) == s.occupied);
        if (s.occupied) CHECK(below(world, {s.position.x, 3.f, s.position.z}, height) == bodies.staged[i]);
    }
}

TEST_CASE("A pallet by the docks that is pushed moves what is drawn of it, and the others stay") {

    const auto warehouse = Warehouse::create(few());
    warehouse->position.set(3.f, 0.f, -2.f);
    Scene scene;
    scene.add(warehouse);
    PhysxWorld world;
    const auto bodies = addWarehouse(world, *warehouse, true);
    // The one that is nearest to the lane, so that it has nothing before it.
    const auto& staged = warehouse->staged();
    std::size_t first = staged.size();
    for (std::size_t i = 0; i < staged.size(); ++i) {
        if (staged[i].occupied && (first == staged.size() || staged[i].position.z > staged[first].position.z)) first = i;
    }
    REQUIRE(first < staged.size());
    auto* pushed = bodies.staged[first]->is<::physx::PxRigidDynamic>();
    REQUIRE(pushed);
    const auto before = pushed->getGlobalPose().p;
    pushed->setLinearVelocity({0.f, 0.f, 2.5f});
    for (int i = 0; i < 90; ++i) world.step(1.f / 60.f);
    CHECK(pushed->getGlobalPose().p.z > before.z + 0.2f);

    std::size_t seen = 0;
    for (const auto& stock : warehouse->stagedStock()) {
        auto& mesh = *warehouse->stagedGoods().children[stock.child]->as<InstancedMesh>();
        for (std::size_t i = 0; i < stock.places.size(); ++i) {
            Matrix4 m;
            mesh.getMatrixAt(i, m);
            const auto p = bodies.staged[stock.places[i]]->getGlobalPose().p;
            CHECK(Vector3(m[12] + 3.f, m[13], m[14] - 2.f).distanceTo({p.x, p.y, p.z}) < 2e-3f);
            if (stock.places[i] == first) ++seen;
        }
    }
    CHECK(seen == 2);// the pallet and its goods
    // Everything else rests where it was put.
    float farthest = 0.f;
    for (std::size_t i = 0; i < staged.size(); ++i) {
        if (!bodies.staged[i] || std::abs(staged[i].position.x - staged[first].position.x) < 2.f) continue;
        const auto p = bodies.staged[i]->getGlobalPose().p;
        farthest = std::max(farthest, std::hypot(p.x - staged[i].position.x - 3.f, p.z - staged[i].position.z + 2.f));
    }
    CHECK(farthest < 5e-3f);
}
