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
#include <map>
#include <utility>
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

TEST_CASE("Unpacked goods are bodies of their own, which stay on their pallet until something moves it") {

    const bool loose = GENERATE(true, false);
    const float size = GENERATE(1.f, 1.5f);
    INFO("loose " << loose << ", size " << size);
    const auto rack = PalletRack::create(full());
    rack->position.set(-3.f, 0.f, 2.f);
    rack->rotation.y = math::PI / 2;
    rack->scale.set(size, size, size);
    Scene scene;
    scene.add(rack);
    auto floor = Mesh::create(BoxGeometry::create(60, 1, 60), MeshBasicMaterial::create());
    floor->position.y = -0.5f;
    scene.add(floor);

    PhysxWorld world;
    world.addStatic(*floor);
    const auto bodies = addPalletRack(world, *rack, loose);
    std::vector<std::size_t> all;
    std::vector<float> before;
    for (std::size_t i = 0; i < bodies.pallets.size(); ++i) {
        all.push_back(i);
        before.push_back(loose ? bodies.pallets[i]->is<::physx::PxRigidDynamic>()->getMass() : 0.f);
    }
    const auto count = rack->children.size();
    const auto goods = unpack(world, *rack, bodies, all);
    REQUIRE(goods.size() == all.size());
    CHECK(rack->children.size() == count + 1);

    std::size_t pieces = 0, whole = 0;
    std::vector<std::pair<::physx::PxRigidDynamic*, ::physx::PxVec3>> start;
    for (std::size_t i = 0; i < all.size(); ++i) {
        const auto& place = rack->places()[i];
        INFO("place " << i << ", load " << static_cast<int>(place.load));
        CHECK(goods[i].size() == makeLoadPieces(place.load, place.loadRoom, place.loadSeed).size());
        if (goods[i].empty()) {
            ++whole;
            continue;
        }
        pieces += goods[i].size();
        float weight = 0.f;
        for (auto* body : goods[i]) {
            CHECK(body->isSleeping());
            weight += body->getMass();
            start.emplace_back(body, body->getGlobalPose().p);
        }
        CHECK(bodies.pallets[i]->getNbShapes() == palletColliders().size());
        if (!loose) continue;
        const auto bare = bodies.pallets[i]->is<::physx::PxRigidDynamic>()->getMass();
        CHECK_THAT(bare / (25.f * size * size * size), WithinAbs(1., 0.01));
        CHECK_THAT((bare + weight) / before[i], WithinAbs(1., 0.06));
    }
    CHECK(pieces > 200);
    CHECK(whole < all.size() / 2);

    // Each is drawn where its body is, and the load it was part of is not drawn.
    const auto check = [&] {
        rack->updateMatrixWorld(true);
        std::map<const ::physx::PxRigidActor*, int> seen;
        std::size_t drawn = 0;
        for (auto* child : rack->children.back()->children) {
            auto& mesh = *child->as<InstancedMesh>();
            CHECK(mesh.castShadow);
            for (std::size_t i = 0; i < mesh.count(); ++i, ++drawn) {
                Matrix4 m;
                mesh.getMatrixAt(i, m);
                Vector3 at, scale;
                Quaternion turn;
                m.premultiply(*mesh.matrixWorld).decompose(at, turn, scale);
                CHECK(std::abs(scale.x - size) < 1e-3f);
                bool found = false;
                for (const auto& [body, was] : start) found = found || fromPxVec3(body->getGlobalPose().p).distanceTo(at) < 2e-3f;
                CHECK(found);
            }
        }
        CHECK(drawn == pieces);
        for (const auto& stock : rack->stock()) {
            // Of its two forms, both.
            for (auto* form : rack->children[stock.child]->children) {
                auto* mesh = form->as<InstancedMesh>();
                REQUIRE(mesh);
                for (std::size_t i = 0; i < stock.places.size(); ++i) {
                    Matrix4 m;
                    mesh->getMatrixAt(i, m);
                    const bool gone = stock.goods && !goods[stock.places[i]].empty();
                    CHECK(std::isfinite(m.elements[12]));
                    CHECK_THAT(m.getMaxScaleOnAxis(), WithinAbs(gone ? 0. : 1., gone ? 0. : 1e-3));
                }
            }
        }
    };
    check();

    // Awake, they stay where they are.
    for (const auto& [body, was] : start) body->wakeUp();
    for (int i = 0; i < 180; ++i) world.step(kFrame);
    float most = 0.f;
    for (const auto& [body, was] : start) most = std::max(most, (body->getGlobalPose().p - was).magnitude());
    CHECK(most < 0.03f * size);
    check();

    // Once more there is nothing left to unpack.
    for (const auto& none : unpack(world, *rack, bodies, all)) CHECK(none.empty());
    CHECK(rack->children.size() == count + 1);
    CHECK(unpack(world, *rack, bodies, {}).empty());
    CHECK_THROWS(unpack(world, *rack, bodies, {all.size()}));

    // A pallet that is thrown off its beams spills its goods, and those of the others stay.
    if (!loose) return;
    const auto top = static_cast<std::size_t>(std::find_if(all.begin(), all.end(), [&](std::size_t i) { return rack->places()[i].level == 3 && goods[i].size() > 10; }) - all.begin());
    REQUIRE(top < all.size());
    bodies.pallets[top]->is<::physx::PxRigidDynamic>()->setLinearVelocity({5.f, 1.5f, 0.f});
    for (auto* body : goods[top]) body->setLinearVelocity({4.f, 1.f, 0.f});
    for (int i = 0; i < 300; ++i) world.step(kFrame);
    Box3 spread;
    for (auto* body : goods[top]) {
        const auto p = fromPxVec3(body->getGlobalPose().p);
        spread.expandByPoint(p);
        CHECK(p.y > -0.05f);
    }
    CHECK(spread.getSize().x > 1.5f * kPalletLength);
}

TEST_CASE("Unpacked goods stand on their pallet in a rack that is stretched") {

    const auto rack = PalletRack::create(full());
    rack->scale.set(1.f, 1.f, 2.f);
    Scene scene;
    scene.add(rack);
    PhysxWorld world;
    const auto bodies = addPalletRack(world, *rack, true);
    std::vector<std::size_t> all;
    std::vector<::physx::PxBounds3> before;
    for (std::size_t i = 0; i < bodies.pallets.size(); ++i) {
        all.push_back(i);
        before.push_back(bodies.pallets[i]->getWorldBounds(1.f));
    }
    const auto goods = unpack(world, *rack, bodies, all);
    std::size_t pieces = 0;
    for (std::size_t i = 0; i < all.size(); ++i) {
        for (auto* body : goods[i]) {
            const auto is = body->getWorldBounds(1.f);
            CHECK(is.minimum.x > before[i].minimum.x - 0.03f);
            CHECK(is.maximum.x < before[i].maximum.x + 0.03f);
            CHECK(is.minimum.z > before[i].minimum.z - 0.03f);
            CHECK(is.maximum.z < before[i].maximum.z + 0.03f);
            ++pieces;
        }
    }
    CHECK(pieces > 200);
}

TEST_CASE("Goods that are unpacked while their pallet moves go on with it") {

    const auto rack = PalletRack::create(full());
    Scene scene;
    scene.add(rack);
    PhysxWorld world;
    const auto bodies = addPalletRack(world, *rack, true);
    std::size_t place = 0;
    const auto& places = rack->places();
    while (makeLoadPieces(places[place].load, places[place].loadRoom, places[place].loadSeed).empty()) ++place;
    auto* pallet = bodies.pallets[place]->is<::physx::PxRigidDynamic>();
    pallet->setLinearVelocity({0.f, 3.f, 2.f});
    pallet->setAngularVelocity({0.f, 1.f, 0.f});
    const auto goods = unpack(world, *rack, bodies, {place, place});
    REQUIRE(goods.size() == 2);
    REQUIRE_FALSE(goods[0].empty());
    CHECK(goods[1].empty());
    for (auto* body : goods[0]) {
        CHECK_FALSE(body->isSleeping());
        const auto from = body->getGlobalPose().p - pallet->getGlobalPose().p;
        const auto v = body->getLinearVelocity();
        CHECK_THAT(v.y, WithinAbs(3., 1e-3));
        CHECK_THAT(v.x, WithinAbs(from.z, 0.01));
        CHECK_THAT(v.z, WithinAbs(2.f - from.x, 0.01));
        CHECK_THAT(body->getAngularVelocity().y, WithinAbs(1., 1e-3));
    }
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
