// The PhysX bodies of safety fences and guard rails, in a plain world and under the editor's play session.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/editor/CharacterPlaySession.hpp"
#include "threepp/extras/editor/GuardingPlaySession.hpp"
#include "threepp/extras/editor/ObjectFactory.hpp"
#include "threepp/extras/editor/PhysicsPlaySession.hpp"
#include "threepp/extras/industrial/PalletRackPhysics.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include <memory>

using namespace threepp;
using namespace threepp::editor;
using industrial::GuardRail;
using industrial::SafetyFence;
using Catch::Matchers::WithinAbs;

namespace {

    constexpr float kFrame = 1.f / 60.f;

    const ::physx::PxRigidActor* hit(PhysxWorld& world, const Vector3& from, const Vector3& towards, float& distance) {

        const Vector3 dir = Vector3(towards).sub(from).normalize();
        ::physx::PxRaycastBuffer out;
        if (!world.scene().raycast(toPxVec3(from), toPxVec3(dir), 200.f, out) || !out.hasBlock) return nullptr;
        distance = out.block.distance;
        return out.block.actor;
    }

    // Where a ball that is thrown along -z from in front of `guard`, 0.5 m over the floor, gets to.
    float thrown(Group& guard, float radius) {

        PhysxWorld world;
        industrial::addColliderBoxes(world, dynamic_cast<SafetyFence*>(&guard) ? static_cast<SafetyFence&>(guard).colliders() : static_cast<GuardRail&>(guard).colliders(),
                                     guard, false);
        auto ball = Mesh::create(SphereGeometry::create(radius), MeshBasicMaterial::create());
        ball->position.set(0.f, 0.5f, 2.f);
        ball->updateMatrixWorld(true);
        auto* body = world.add(*ball, 300.f);
        body->setActorFlag(::physx::PxActorFlag::eDISABLE_GRAVITY, true);
        body->setLinearVelocity({0.f, 0.f, -6.f});
        for (int i = 0; i < 60; ++i) world.step(kFrame);
        return ball->position.z;
    }

}// namespace

TEST_CASE("A fence's body stands where the fence stands") {

    const auto fence = SafetyFence::create(SafetyFence::Params::cell(5.f, 4.f));
    fence->position.set(14.f, 0.5f, -7.f);
    fence->rotation.y = 0.7f;
    Scene scene;
    scene.add(fence);
    PhysxWorld world;
    const auto* body = industrial::addColliderBoxes(world, fence->colliders(), *fence, false);
    REQUIRE(body);
    CHECK(body->is<::physx::PxRigidStatic>());

    fence->updateWorldMatrix(true, true);
    const auto to = [&](float x, float y, float z) { return Vector3(x, y, z).applyMatrix4(*fence->matrixWorld); };
    float distance = 0.f;
    // from inside at all four sides, and over it
    CHECK(hit(world, to(0.4f, 1.f, 0.f), to(0.4f, 1.f, 9.f), distance) == body);
    CHECK_THAT(distance, WithinAbs(1.99, 1e-3));
    CHECK(hit(world, to(0.4f, 1.f, 0.f), to(0.4f, 1.f, -9.f), distance) == body);
    CHECK_THAT(distance, WithinAbs(1.99, 1e-3));
    CHECK(hit(world, to(0.f, 1.f, 0.3f), to(9.f, 1.f, 0.3f), distance) == body);
    CHECK_THAT(distance, WithinAbs(2.49, 1e-3));
    CHECK(hit(world, to(0.f, 1.f, 0.3f), to(-9.f, 1.f, 0.3f), distance) == body);
    CHECK_THAT(distance, WithinAbs(2.49, 1e-3));
    CHECK(hit(world, to(0.4f, 2.5f, 0.f), to(0.4f, 2.5f, 9.f), distance) == nullptr);
}

TEST_CASE("A ball goes through a door or a gate that is open, and is stopped by one that is shut") {

    const float open = GENERATE(0.f, 1.f);
    INFO("open " << open);
    SafetyFence::Params f;
    f.openings = {SafetyFence::Opening{.kind = GENERATE(SafetyFence::Opening::Kind::Door, SafetyFence::Opening::Kind::DoubleDoor, SafetyFence::Opening::Kind::SlidingDoor), .at = 3.f, .width = 1.4f, .open = open}};
    CHECK((thrown(*SafetyFence::create(f), 0.2f) < -1.f) == (open == 1.f));

    GuardRail::Params r;
    r.openings = {{0, 2.f, 1.f, true, open}};
    CHECK((thrown(*GuardRail::create(r), 0.3f) < -1.f) == (open == 1.f));
}

TEST_CASE("A barrier and a handrail stop a ball, and a small one goes between the rails") {

    CHECK(thrown(*GuardRail::create(GuardRail::Params::barrier(2)), 0.2f) > 0.f);
    CHECK(thrown(*GuardRail::create(), 0.3f) > 0.f);
    CHECK(thrown(*GuardRail::create(), 0.05f) < -1.f);
}

TEST_CASE("At Play a fence and a rail each get one body, which answers with them") {

    Scene scene;
    auto fence = ObjectFactory::createSafetyFence(scene);
    scene.add(fence);
    auto rail = ObjectFactory::createGuardRail(scene);
    rail->position.x = 20.f;
    scene.add(rail);
    // A Physics entry on them or their meshes makes no second body.
    PhysicsConfig entry;
    entry.enabled = true;
    entry.body = PhysicsConfig::Body::Static;
    entry.write(*fence);
    entry.write(*SafetyFenceConfig::derivedGroup(*fence)->children.front());
    entry.write(*GuardRailConfig::derivedGroup(*rail)->children.front());

    const bool colliders = GENERATE(true, false);
    auto config = SafetyFenceConfig::read(*fence).value();
    config.colliders = colliders;
    config.write(*fence);

    PhysicsPlaySession physics;
    GuardingPlaySession guarding;
    guarding.setPhysics(&physics);
    physics.start(scene);
    guarding.start(scene);
    CHECK(physics.bodyCount() == 0);
    CHECK(guarding.fenceCount() == (colliders ? 1 : 0));
    CHECK(guarding.railCount() == 1);
    CHECK(physics.findActors(fence.get()).size() == (colliders ? 1 : 0));

    float distance = 0.f;
    const auto* front = hit(*physics.world(), {0.f, 1.f, 5.f}, {0.f, 1.f, 0.f}, distance);
    CHECK((front && physics.findObject(front) == fence.get()) == colliders);
    const auto* bar = hit(*physics.world(), {20.3f, 1.1f, 5.f}, {20.3f, 1.1f, 0.f}, distance);
    CHECK((bar && physics.findObject(bar) == rail.get()));
    guarding.stop();
    physics.stop();
}

TEST_CASE("A character walks into a cell through its open door only") {

    const float open = GENERATE(0.f, 1.f);
    Scene scene;
    auto ground = Mesh::create(BoxGeometry::create(30.f, 0.5f, 30.f), MeshBasicMaterial::create());
    ground->position.y = -0.25f;
    PhysicsConfig entry;
    entry.enabled = true;
    entry.body = PhysicsConfig::Body::Static;
    entry.shape = PhysicsConfig::Shape::Box;
    entry.write(*ground);
    scene.add(ground);
    auto fence = ObjectFactory::createSafetyFence(scene);
    auto config = SafetyFenceConfig::read(*fence).value();
    config.openings.front().open = open;
    config.write(*fence);
    config.syncDerived(*fence);
    scene.add(fence);
    auto hero = ObjectFactory::createCharacter(scene);
    hero->position.set(0.f, 0.f, 4.f);
    scene.add(hero);

    PhysicsPlaySession physics;
    GuardingPlaySession guarding;
    CharacterPlaySession characters;
    guarding.setPhysics(&physics);
    characters.setPhysics(&physics);
    physics.start(scene);
    guarding.start(scene);
    characters.start(scene);
    REQUIRE(characters.characterCount() == 1);
    for (int i = 0; i < 240 && hero->position.z > 0.f; ++i) {
        characters.drive({.forward = 1.f, .viewYaw = math::PI});
        physics.update(kFrame);
        characters.update(kFrame);
    }
    INFO("at " << hero->position.z);
    CHECK((hero->position.z <= 0.f) == (open == 1.f));
    if (open == 0.f) CHECK(hero->position.z > 2.f);
    characters.stop();
    guarding.stop();
    physics.stop();
}
