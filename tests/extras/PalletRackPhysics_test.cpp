// The PhysX bodies of pallet racks and pallets, in a plain world and under the editor's play session.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/editor/ObjectFactory.hpp"
#include "threepp/extras/editor/PalletRackConfig.hpp"
#include "threepp/extras/editor/PalletRackPlaySession.hpp"
#include "threepp/extras/editor/PhysicsPlaySession.hpp"
#include "threepp/extras/editor/SceneDocument.hpp"
#include "threepp/extras/industrial/PalletRackPhysics.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace threepp;
using namespace threepp::editor;
using namespace threepp::industrial;
using Catch::Matchers::WithinAbs;

namespace {

    constexpr float kFrame = 1.f / 60.f;

    PalletRack::Params full() {

        PalletRack::Params p;
        p.fill = 1.f;
        return p;
    }

    // Where instance i of a mesh is drawn, in the world.
    Vector3 drawnAt(InstancedMesh& mesh, std::size_t i) {

        Matrix4 m;
        mesh.getMatrixAt(i, m);
        mesh.updateWorldMatrix(true, false);
        return Vector3(m[12], m[13], m[14]).applyMatrix4(*mesh.matrixWorld);
    }

    // The farthest that an instance is drawn from the body that moves it.
    float farthest(const PalletRack& rack, const Object3D& drawn, const PalletRackBodies& bodies) {

        float most = 0.f;
        for (const auto& stock : rack.stock()) {
            for (auto* mesh : meshesOf(stock, drawn)) {
                for (std::size_t i = 0; i < stock.places.size(); ++i) {
                    most = std::max(most, drawnAt(*mesh, i).distanceTo(fromPxVec3(bodies.pallets[stock.places[i]]->getGlobalPose().p)));
                }
            }
        }
        return most;
    }

    // The first thing below a point, or null.
    const ::physx::PxRigidActor* below(PhysxWorld& world, const Vector3& from, float& distance) {

        ::physx::PxRaycastBuffer hit;
        if (!world.scene().raycast(toPxVec3(from), {0, -1, 0}, 50.f, hit) || !hit.hasBlock) return nullptr;
        distance = hit.block.distance;
        return hit.block.actor;
    }

}// namespace

TEST_CASE("A rack's bodies stand where the rack stands") {

    const float size = GENERATE(1.f, 2.f);
    const auto rack = PalletRack::create(full());
    rack->position.set(4.f, 0.5f, -7.f);
    rack->rotation.y = 0.7f;
    rack->scale.set(size, size, size);
    Scene scene;
    scene.add(rack);

    PhysxWorld world;
    const auto bodies = addPalletRack(world, *rack);
    REQUIRE(bodies.steel);
    REQUIRE(bodies.pallets.size() == rack->places().size());

    // Straight down onto each pallet of the top level, and onto a beam's end between two of them.
    rack->updateWorldMatrix(true, true);
    for (std::size_t i = 0; i < rack->places().size(); ++i) {
        const auto& place = rack->places()[i];
        CHECK_FALSE(bodies.pallets[i]->is<::physx::PxRigidDynamic>());
        if (place.level != rack->params().levels) continue;
        // Beside the top layer's middle, where a carton may be missing.
        const auto above = Vector3(place.position).add({0, 5.f, 0}).applyMatrix4(*rack->matrixWorld);
        float distance = 0.f;
        CHECK(below(world, above, distance) == bodies.pallets[i]);
        CHECK(distance > (5.f - kPalletHeight - place.loadHeight) * size - 0.02f);
        CHECK(distance < (5.f - kPalletHeight) * size + 0.02f);
    }
    float distance = 0.f;
    const auto upright = Vector3((rack->length() - 0.1f) * 0.5f, 10.f, rack->params().depth * 0.5f - 0.035f).applyMatrix4(*rack->matrixWorld);
    CHECK(below(world, upright, distance) == bodies.steel);
    CHECK_THAT(distance, WithinAbs((10.f - rack->height()) * size, 0.01));
}

TEST_CASE("Loose pallets rest on the beams, and take their meshes along when pushed") {

    const auto rack = PalletRack::create(full());
    rack->position.set(-3.f, 0.f, 2.f);
    rack->rotation.y = math::PI / 2;
    Scene scene;
    scene.add(rack);
    auto floor = Mesh::create(BoxGeometry::create(60, 1, 60), MeshBasicMaterial::create());
    floor->position.y = -0.5f;
    scene.add(floor);

    PhysxWorld world;
    world.addStatic(*floor);
    const auto bodies = addPalletRack(world, *rack, true);

    std::vector<::physx::PxRigidDynamic*> pallets;
    std::vector<::physx::PxVec3> start;
    for (auto* actor : bodies.pallets) {
        REQUIRE(actor);
        pallets.push_back(actor->is<::physx::PxRigidDynamic>());
        REQUIRE(pallets.back());
        CHECK(pallets.back()->isSleeping());
        CHECK(pallets.back()->getMass() > 40.f);
        CHECK(pallets.back()->getMass() < 1300.f);
        start.push_back(actor->getGlobalPose().p);
    }
    CHECK(farthest(*rack, *rack, bodies) < 1e-4f);

    // Awake, they stay where they are.
    for (auto* body : pallets) body->wakeUp();
    for (int i = 0; i < 180; ++i) world.step(kFrame);
    float moved = 0.f;
    for (std::size_t i = 0; i < pallets.size(); ++i) moved = std::max(moved, (pallets[i]->getGlobalPose().p - start[i]).magnitude());
    CHECK(moved < 0.01f);

    // One from the top level, out into the aisle, which is along +x here.
    const auto top = static_cast<std::size_t>(std::find_if(rack->places().begin(), rack->places().end(), [](const auto& p) { return p.level == 3; }) - rack->places().begin());
    pallets[top]->setLinearVelocity({4.f, 0.5f, 0.f});
    for (int i = 0; i < 240; ++i) world.step(kFrame);
    CHECK(pallets[top]->getGlobalPose().p.x > start[top].x + 1.f);
    CHECK(pallets[top]->getGlobalPose().p.y < 1.5f);
    CHECK(farthest(*rack, *rack, bodies) < 1e-3f);
}

TEST_CASE("A single pallet with its goods falls onto its feet") {

    Scene scene;
    auto floor = Mesh::create(BoxGeometry::create(20, 1, 20), MeshBasicMaterial::create());
    floor->position.y = -0.5f;
    scene.add(floor);
    const auto pallet = createPallet(LoadKind::Sacks, 0.8f, 3);
    pallet->position.set(1.f, 0.4f, 1.f);
    scene.add(pallet);

    PhysxWorld world;
    world.addStatic(*floor);
    REQUIRE(addColliderBoxes(world, palletColliders(LoadKind::Sacks, 0.8f, 3), *pallet, true));
    for (int i = 0; i < 180; ++i) world.step(kFrame);
    CHECK_THAT(pallet->position.y, WithinAbs(0., 0.01));
    CHECK_THAT(pallet->position.x, WithinAbs(1., 0.02));
    CHECK(addColliderBoxes(world, {}, *pallet, true) == nullptr);
}

TEST_CASE("A saved rack gets its bodies at play, and its loose pallets move its meshes") {

    const bool loose = GENERATE(false, true);
    std::string json, error;
    {
        SceneDocument authoring;
        auto node = ObjectFactory::createPalletRack(authoring.scene());
        node->position.set(2.f, 0.f, 0.f);
        auto config = PalletRackConfig::read(*node).value();
        config.fill = 1.f;
        config.loosePallets = loose;
        config.write(*node);
        config.syncDerived(*node);
        // Not used: a rack brings its own colliders.
        PhysicsConfig physics;
        physics.enabled = true;
        physics.body = PhysicsConfig::Body::Static;
        physics.write(*node);
        authoring.scene().add(node);
        json = authoring.toJson(false, &error);
        REQUIRE(error.empty());
    }
    SceneDocument document;
    REQUIRE(document.openJson(json, &error));
    auto& scene = document.scene();
    Object3D* owner = nullptr;
    scene.traverse([&](Object3D& o) {
        if (PalletRackConfig::isRack(o)) owner = &o;
    });
    REQUIRE(owner);

    PhysicsPlaySession physics;
    PalletRackPlaySession racks;
    racks.setPhysics(&physics);
    physics.start(scene);
    CHECK(physics.bodyCount() == 0);
    racks.start(scene);
    CHECK(racks.rackCount() == 1);
    CHECK(racks.loosePalletCount() == (loose ? 24 : 0));

    // A query names the rack, whichever body it hits.
    const auto config = PalletRackConfig::read(*owner).value();
    const auto rack = config.build();
    const auto& place = rack->places().back();
    float distance = 0.f;
    const auto* hit = below(*physics.world(), Vector3(place.position).add({2.f, 5.f, 0.f}), distance);
    REQUIRE(hit);
    CHECK(physics.findObject(hit) == owner);

    auto* drawn = PalletRackConfig::derivedGroup(*owner);
    REQUIRE(drawn);
    REQUIRE(drawsSameStock(*rack, *drawn));
    // The simpler version of a run follows the other in a rack, and is moved by itself in a copy of one.
    CHECK(meshesOf(rack->stock().front(), *rack).size() == 1);
    CHECK(meshesOf(rack->stock().front(), *rack->clone()).size() == 2);
    const auto& last = rack->stock().front();
    auto& mesh = *meshesOf(last, *drawn).at(0);
    const auto before = drawnAt(mesh, 0);
    if (loose) {
        ::physx::PxRigidDynamic* body = nullptr;
        for (const auto* actor : physics.findActors(owner)) {
            if ((fromPxVec3(actor->getGlobalPose().p)).distanceTo(before) < 1e-3f) body = const_cast<::physx::PxRigidActor*>(actor)->is<::physx::PxRigidDynamic>();
        }
        REQUIRE(body);
        body->setLinearVelocity({0.f, 3.f, 0.f});
    }
    for (int i = 0; i < 10; ++i) physics.update(kFrame);
    CHECK((drawnAt(mesh, 0).distanceTo(before) > 0.02f) == loose);

    racks.stop();
    physics.stop();
}

TEST_CASE("A rack without colliders gets no bodies") {

    Scene scene;
    auto node = ObjectFactory::createPalletRack(scene);
    scene.add(node);
    auto config = PalletRackConfig::read(*node).value();
    config.colliders = false;
    config.write(*node);

    PhysicsPlaySession physics;
    PalletRackPlaySession racks;
    racks.setPhysics(&physics);
    physics.start(scene);
    racks.start(scene);
    CHECK(racks.rackCount() == 0);
    CHECK(physics.findActors(node.get()).empty());
    racks.stop();
    physics.stop();
}
