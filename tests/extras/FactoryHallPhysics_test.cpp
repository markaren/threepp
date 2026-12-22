// The PhysX body of a factory hall, in a plain world and under the editor's play session.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/editor/FactoryHallConfig.hpp"
#include "threepp/extras/editor/FactoryHallPlaySession.hpp"
#include "threepp/extras/editor/ObjectFactory.hpp"
#include "threepp/extras/editor/PhysicsPlaySession.hpp"
#include "threepp/extras/editor/SceneDocument.hpp"
#include "threepp/extras/industrial/FactoryHallPhysics.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include <cmath>
#include <string>

using namespace threepp;
using namespace threepp::editor;
using namespace threepp::industrial;
using Catch::Matchers::WithinAbs;

namespace {

    constexpr float kFrame = 1.f / 60.f;

    const ::physx::PxRigidActor* hit(PhysxWorld& world, const Vector3& from, const Vector3& towards, float& distance) {

        Vector3 dir = towards;
        dir.sub(from).normalize();
        ::physx::PxRaycastBuffer out;
        if (!world.scene().raycast(toPxVec3(from), toPxVec3(dir), 200.f, out) || !out.hasBlock) return nullptr;
        distance = out.block.distance;
        return out.block.actor;
    }

    std::shared_ptr<Mesh> ball(float radius) { return Mesh::create(SphereGeometry::create(radius), MeshBasicMaterial::create()); }

    ::physx::PxRigidDynamic* throwBall(PhysxWorld& world, Mesh& ball, const Vector3& from, const Vector3& velocity) {

        ball.position.copy(from);
        ball.updateMatrixWorld(true);
        auto* body = world.add(ball, 1000.f);
        body->setLinearVelocity(toPxVec3(velocity));
        return body;
    }

}// namespace

TEST_CASE("A hall's body stands where the hall stands") {

    const float size = GENERATE(1.f, 1.5f);
    const auto hall = FactoryHall::create();
    hall->position.set(14.f, 0.5f, -7.f);
    hall->rotation.y = 0.7f;
    hall->scale.set(size, size, size);
    Scene scene;
    scene.add(hall);

    PhysxWorld world;
    const auto* body = addFactoryHall(world, *hall);
    REQUIRE(body);
    CHECK(body->is<::physx::PxRigidStatic>());

    hall->updateWorldMatrix(true, true);
    const auto to = [&](float x, float y, float z) { return Vector3(x, y, z).applyMatrix4(*hall->matrixWorld); };
    const float X = hall->innerLength() * 0.5f, Z = hall->innerWidth() * 0.5f;
    float distance = 0.f;
    // Floor, walls between the windows' and the gates' heights, and the ridge from above.
    CHECK(hit(world, to(1.f, 2.f, 1.f), to(1.f, 0.f, 1.f), distance) == body);
    CHECK_THAT(distance, WithinAbs(2.f * size, 1e-3));
    CHECK(hit(world, to(7.f, 2.95f, 0.f), to(7.f, 2.95f, 30.f), distance) == body);
    CHECK(distance > (Z - 0.2f) * size);
    CHECK(distance < (Z + 0.01f) * size);
    CHECK(hit(world, to(0.f, 4.9f, 2.f), to(50.f, 4.9f, 2.f), distance) == body);
    CHECK(distance > (X - 0.6f) * size);
    CHECK(distance < (X + 0.01f) * size);
    CHECK(hit(world, to(1.f, 30.f, 0.f), to(1.f, 0.f, 0.f), distance) == body);
    CHECK_THAT(distance, WithinAbs((30.f - hall->ridgeHeight()) * size, 0.1 * size));
}

TEST_CASE("A ball rolls out through a gate that is open, and stops at one that is shut") {

    FactoryHall::Params params;
    params.bays = 2;
    params.gateOpen = GENERATE(0.f, 1.f);
    const auto hall = FactoryHall::create(params);
    Scene scene;
    scene.add(hall);

    PhysxWorld world;
    REQUIRE(addFactoryHall(world, *hall));
    auto thrown = ball(0.4f), dropped = ball(0.4f), corner = ball(0.4f);
    for (const auto& b : {thrown, dropped, corner}) scene.add(b);
    const float X = hall->innerLength() * 0.5f, Z = hall->innerWidth() * 0.5f;
    // Along the aisle; onto the roof, clear of the ridge; and into the wall beside the gate.
    throwBall(world, *thrown, {0.f, 0.401f, 0.f}, {8.f, 0.f, 0.f});
    throwBall(world, *dropped, {1.f, hall->ridgeHeight() + 1.f, 1.f}, {});
    throwBall(world, *corner, {0.f, 1.f, Z - 2.f}, {12.f, 0.f, 3.f});

    float lowest = 10.f;
    for (int i = 0; i < 150; ++i) {
        world.step(kFrame);
        lowest = std::min(lowest, corner->position.y);
        if (dropped->position.z < Z) CHECK(dropped->position.y > params.clearHeight);
    }
    if (params.gateOpen > 0.f) {
        CHECK(thrown->position.x > X + 1.f);
    } else {
        CHECK(thrown->position.x < X);
        CHECK_THAT(thrown->position.y, WithinAbs(0.4, 0.05));
    }
    CHECK(std::abs(corner->position.x) < X);
    CHECK(std::abs(corner->position.z) < Z);
    CHECK(lowest > 0.38f);
}

TEST_CASE("A saved hall gets its body at play") {

    std::string json, error;
    {
        SceneDocument authoring;
        auto node = ObjectFactory::createFactoryHall(authoring.scene());
        node->position.set(2.f, 0.f, 0.f);
        auto config = FactoryHallConfig::read(*node).value();
        config.bays = 2;
        config.write(*node);
        config.syncDerived(*node);
        // Not used: a hall brings its own colliders.
        PhysicsConfig physics;
        physics.enabled = true;
        physics.body = PhysicsConfig::Body::Static;
        physics.write(*node);
        physics.write(*FactoryHallConfig::derivedGroup(*node)->children.front());
        authoring.scene().add(node);
        json = authoring.toJson(false, &error);
        REQUIRE(error.empty());
    }
    SceneDocument document;
    REQUIRE(document.openJson(json, &error));
    Object3D* owner = nullptr;
    document.scene().traverse([&](Object3D& o) {
        if (FactoryHallConfig::isHall(o)) owner = &o;
    });
    REQUIRE(owner);

    for (const bool colliders : {true, false}) {
        auto config = FactoryHallConfig::read(*owner).value();
        config.colliders = colliders;
        config.write(*owner);
        PhysicsPlaySession physics;
        FactoryHallPlaySession halls;
        halls.setPhysics(&physics);
        physics.start(document.scene());
        CHECK(physics.bodyCount() == 0);
        halls.start(document.scene());
        CHECK(halls.hallCount() == (colliders ? 1 : 0));
        CHECK(physics.findActors(owner).size() == (colliders ? 1 : 0));
        if (colliders) {
            float distance = 0.f;
            const auto* body = hit(*physics.world(), {2.f, 1.f, 0.5f}, {2.f, 0.f, 0.5f}, distance);
            REQUIRE(body);
            CHECK(physics.findObject(body) == owner);
            CHECK_THAT(distance, WithinAbs(1., 1e-3));
            for (int i = 0; i < 5; ++i) physics.update(kFrame);
        }
        halls.stop();
        physics.stop();
    }
}
