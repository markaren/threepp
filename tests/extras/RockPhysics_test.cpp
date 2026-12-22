// The PhysX bodies of generated rocks, in a plain world and under the editor's play session.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/Raycaster.hpp"
#include "threepp/extras/editor/PhysicsConfig.hpp"
#include "threepp/extras/editor/PhysicsPlaySession.hpp"
#include "threepp/extras/editor/RockConfig.hpp"
#include "threepp/extras/editor/RockPlaySession.hpp"
#include "threepp/extras/terrain/RockPhysics.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

using namespace threepp;
using namespace threepp::editor;
using namespace threepp::terrain;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

    constexpr float kFrame = 1.f / 60.f;

    Rock make(RockShape shape, float size, std::uint64_t seed = 3) {

        RockParams p;
        p.shape = shape;
        p.size = size;
        p.seed = seed;
        p.textureSize = 64;
        return makeRock(p);
    }

    // The first body straight below a point, and the height it is hit at.
    const ::physx::PxRigidActor* below(PhysxWorld& world, const Vector3& from, float& y) {

        ::physx::PxRaycastBuffer hit;
        if (!world.scene().raycast(toPxVec3(from), {0, -1, 0}, 100.f, hit) || !hit.hasBlock) return nullptr;
        y = hit.block.position.y;
        return hit.block.actor;
    }

    std::shared_ptr<Mesh> floorUnder(Scene& scene, PhysxWorld& world) {

        auto floor = Mesh::create(BoxGeometry::create(60, 1, 60), MeshBasicMaterial::create());
        floor->position.y = -0.5f;
        scene.add(floor);
        world.addStatic(*floor);
        return floor;
    }

    float speed(const ::physx::PxRigidActor& actor) {

        return actor.is<::physx::PxRigidDynamic>()->getLinearVelocity().magnitude();
    }

}// namespace

TEST_CASE("a rock's body has the surface that is drawn") {

    for (const auto shape : {RockShape::Boulder, RockShape::Block, RockShape::Slab, RockShape::Outcrop}) {
        INFO("shape " << static_cast<int>(shape));
        const auto rock = make(shape, 1.5f);
        const auto drawn = createRock(rock);
        drawn->position.set(4.f, 0.5f, -7.f);
        drawn->rotation.y = 0.7f;
        drawn->scale.set(2.f, 1.5f, 2.f);
        Scene scene;
        scene.add(drawn);

        PhysxWorld world;
        const auto* body = addRock(world, rock, *drawn);
        REQUIRE(body);
        CHECK_FALSE(body->is<::physx::PxRigidDynamic>());

        // Against the finest level, seen from above.
        drawn->updateWorldMatrix(true, true);
        auto& finest = *drawn->getLevels().front().object->as<Mesh>();
        Raycaster caster;
        int hits = 0;
        float most = 0.f;
        for (int i = -4; i <= 4; ++i) {
            for (int j = -4; j <= 4; ++j) {
                const Vector3 from(4.f + 0.3f * static_cast<float>(i), 20.f, -7.f + 0.3f * static_cast<float>(j));
                caster.set(from, {0, -1, 0});
                const auto seen = caster.intersectObject(finest, false);
                float y = 0.f;
                const auto* hit = below(world, from, y);
                if (seen.empty() || !hit) continue;
                ++hits;
                CHECK(hit == body);
                most = std::max(most, std::abs(y - seen.front().point.y));
            }
        }
        CHECK(hits > 30);
        // The edge of a step can fall on either side of a ray.
        CHECK(most < 0.25f);
    }
}

TEST_CASE("a loose rock weighs what its stone does and comes to rest on the ground") {

    for (const auto shape : {RockShape::Boulder, RockShape::Block, RockShape::Cobble}) {
        INFO("shape " << static_cast<int>(shape));
        const float size = shape == RockShape::Cobble ? 0.2f : 0.8f;
        const auto rock = make(shape, size);
        const auto drawn = createRock(rock);
        drawn->position.set(1.f, 0.3f - rock.min.y, 2.f);
        Scene scene;
        scene.add(drawn);

        PhysxWorld world;
        floorUnder(scene, world);
        auto* body = addRock(world, rock, *drawn, true);
        auto* dynamic = body->is<::physx::PxRigidDynamic>();
        REQUIRE(dynamic);
        const auto extent = Vector3(rock.max).sub(rock.min);
        const float box = extent.x * extent.y * extent.z * rock.density;
        CHECK(dynamic->getMass() > 0.3f * box);
        CHECK(dynamic->getMass() < 0.85f * box);

        for (int i = 0; i < 480; ++i) world.step(kFrame);
        CHECK(speed(*body) < 0.05f);
        // The object went with it, and its lowest point is at the floor.
        CHECK(drawn->position.distanceTo(fromPxVec3(body->getGlobalPose().p)) < 1e-3f);
        drawn->updateWorldMatrix(true, true);
        Box3 bounds;
        bounds.setFromObject(*drawn->getLevels().front().object, true);
        CHECK_THAT(bounds.min().y, WithinAbs(0.f, 0.03f * size + 0.01f));
        CHECK(drawn->position.distanceTo({1.f, drawn->position.y, 2.f}) < 2.f * size);
    }
}

TEST_CASE("a scaled rock weighs its scale, mirrored or not") {

    const auto rock = make(RockShape::Block, 0.8f);
    const auto weigh = [&](const Vector3& scale) {
        const auto drawn = createRock(rock);
        drawn->scale.copy(scale);
        Scene scene;
        scene.add(drawn);
        PhysxWorld world;
        return addRock(world, rock, *drawn, true)->is<::physx::PxRigidDynamic>()->getMass();
    };
    const float mass = weigh({1, 1, 1});
    CHECK_THAT(weigh({2, 1, 1.5f}), WithinRel(3.f * mass, 1e-3f));
    CHECK_THAT(weigh({-1, 1, 1}), WithinRel(mass, 1e-3f));
    CHECK_THROWS(weigh({1, 0, 1}));
}

TEST_CASE("a field of instances gets a body each") {

    const auto rock = make(RockShape::Boulder, 0.6f);
    auto mesh = InstancedMesh::create(rock.levels[2], rock.material, 4);
    for (std::size_t i = 0; i < 4; ++i) {
        Quaternion turn;
        turn.setFromAxisAngle({0, 1, 0}, static_cast<float>(i));
        const float size = 1.f + 0.5f * static_cast<float>(i);
        mesh->setMatrixAt(i, Matrix4().compose({3.f * static_cast<float>(i), -rock.min.y * size + 0.02f, 0.f}, turn, {size, size, size}));
    }
    mesh->position.z = 5.f;
    Scene scene;
    scene.add(mesh);

    SECTION("static ones stand where the instances are drawn") {
        mesh->setMatrixAt(3, Matrix4().makeScale(0, 0, 0));
        PhysxWorld world;
        const auto bodies = addRocks(world, rock, *mesh);
        REQUIRE(bodies.size() == 4);
        CHECK(bodies[3] == nullptr);
        for (std::size_t i = 0; i < 3; ++i) {
            const float size = 1.f + 0.5f * static_cast<float>(i);
            float y = 0.f;
            CHECK(below(world, {3.f * static_cast<float>(i), 20.f, 5.f}, y) == bodies[i]);
            CHECK(y > 0.5f * (rock.max.y - rock.min.y) * size);
            CHECK(y < (rock.max.y - rock.min.y) * size + 0.03f);
        }
        CHECK_THROWS(addRocks(world, rock, *mesh, true));
    }
    SECTION("loose ones take their instances along") {
        PhysxWorld world;
        floorUnder(scene, world);
        const auto bodies = addRocks(world, rock, *mesh, true);
        REQUIRE(bodies.size() == 4);
        bodies[1]->is<::physx::PxRigidDynamic>()->setLinearVelocity({0, 0, 3});
        for (int i = 0; i < 120; ++i) world.step(kFrame);
        CHECK(bodies[1]->getGlobalPose().p.z > 5.2f);
        mesh->updateWorldMatrix(true, false);
        for (std::size_t i = 0; i < 4; ++i) {
            Matrix4 m;
            mesh->getMatrixAt(i, m);
            m.premultiply(*mesh->matrixWorld);
            CHECK(Vector3(m[12], m[13], m[14]).distanceTo(fromPxVec3(bodies[i]->getGlobalPose().p)) < 1e-3f);
        }
    }
}

TEST_CASE("RockPlaySession: authored rocks collide at Play") {

    Scene scene;
    RockConfig config;
    config.textureSize = 64;
    config.size = 1.f;
    const auto add = [&](bool loose, bool colliders, float x) {
        auto rock = Group::create();
        auto c = config;
        c.loose = loose;
        c.colliders = colliders;
        c.write(*rock);
        c.syncDerived(*rock);
        rock->position.set(x, 0.f, 0.f);
        scene.add(rock);
        return rock;
    };
    const auto fixed = add(false, true, 0.f), loose = add(true, true, 5.f), ghost = add(false, false, 10.f);
    // A body authored on a rock, or on its mesh, is not made as well.
    PhysicsConfig physics;
    physics.enabled = true;
    physics.write(*fixed);
    physics.write(*RockConfig::derived(*loose)->getLevels().front().object);

    auto floor = Mesh::create(BoxGeometry::create(60, 1, 60), MeshBasicMaterial::create());
    floor->position.y = -0.5f;
    PhysicsConfig ground;
    ground.enabled = true;
    ground.body = PhysicsConfig::Body::Static;
    ground.write(*floor);
    scene.add(floor);
    scene.updateMatrixWorld(true);

    PhysicsPlaySession session;
    RockPlaySession rocks;
    rocks.setPhysics(&session);
    session.start(scene);
    rocks.start(scene);
    CHECK(rocks.rockCount() == 2);
    CHECK(rocks.looseRockCount() == 1);
    REQUIRE(session.world());
    CHECK(session.world()->scene().getNbActors(::physx::PxActorTypeFlag::eRIGID_STATIC | ::physx::PxActorTypeFlag::eRIGID_DYNAMIC) == 3);

    float y = 0.f;
    CHECK(below(*session.world(), {0.f, 20.f, 0.f}, y));
    CHECK(y > 0.2f);
    CHECK(below(*session.world(), {10.f, 20.f, 0.f}, y));
    CHECK_THAT(y, WithinAbs(0.f, 1e-3));

    for (int i = 0; i < 240; ++i) {
        session.update(kFrame);
        rocks.update(kFrame);
    }
    CHECK(fixed->position.y == 0.f);
    CHECK(ghost->position.y == 0.f);
    // It lay on the floor from the start, with its underside at its origin.
    CHECK(loose->position.distanceTo({5.f, 0.f, 0.f}) < 0.4f);
    loose->updateWorldMatrix(true, true);
    Box3 bounds;
    bounds.setFromObject(*RockConfig::derived(*loose)->getLevels().front().object, true);
    CHECK_THAT(bounds.min().y, WithinAbs(0.f, 0.04f));
    rocks.stop();
    session.stop();
}
