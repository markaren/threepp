// The export path, end to end: a conveyor authored as scene content, saved to
// the document format, loaded back with NO editor application anywhere, and
// rebuilt into working belt physics against a plain PhysxWorld. This is the
// contract that lets an external consumer (a soft-body sim, a headless data
// generator) run editor-authored conveyors — the fish-simulation workflow,
// with the scene document in place of layout.json.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/conveyor/ConveyorGeometry.hpp"
#include "threepp/extras/conveyor/ConveyorPhysics.hpp"
#include "threepp/extras/editor/ConveyorConfig.hpp"
#include "threepp/extras/editor/ConveyorPlaySession.hpp"
#include "threepp/extras/editor/ObjectFactory.hpp"
#include "threepp/extras/editor/PhysicsPlaySession.hpp"
#include "threepp/extras/editor/SceneDocument.hpp"

#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/scenes/Scene.hpp"

#include <PxPhysicsAPI.h>

#include <cmath>
#include <vector>

using namespace threepp;
using namespace threepp::editor;

namespace {

    // Author a straight belt at working height, save it, load it into a fresh
    // document, and resolve every conveyor to a world-space spec — exactly the
    // walk an external consumer performs.
    std::vector<conveyor::ConveyorSpec> exportedSpecs(float speed, bool reverse) {

        SceneDocument authoring;
        auto conveyorNode = ObjectFactory::createConveyor(authoring.scene());
        authoring.scene().add(conveyorNode);

        auto config = ConveyorConfig::read(*conveyorNode).value();
        config.speed = speed;
        config.reverse = reverse;
        config.write(*conveyorNode);
        config.syncDerived(*conveyorNode);

        std::string error;
        const auto json = authoring.toJson(false, &error);
        REQUIRE(error.empty());

        auto loaded = std::make_shared<SceneDocument>();
        REQUIRE(loaded->openJson(json, &error));

        std::vector<conveyor::ConveyorSpec> specs;
        loaded->scene().updateMatrixWorld(true);
        loaded->scene().traverse([&](Object3D& object) {
            const auto found = ConveyorConfig::read(object);
            if (!found) return;
            auto spec = found->spec(object);
            object.updateWorldMatrix(true, false);
            for (auto& wp : spec.waypoints) wp.pos.applyMatrix4(*object.matrixWorld);
            specs.push_back(std::move(spec));
        });
        return specs;
    }

    ::physx::PxRigidDynamic* dropCargo(PhysxWorld& world, float x, float y, float z) {

        using namespace ::physx;

        auto* material = world.physics().createMaterial(0.6f, 0.6f, 0.f);
        auto* box = world.physics().createRigidDynamic(PxTransform(PxVec3(x, y, z)));
        auto* shape = world.physics().createShape(PxBoxGeometry(0.2f, 0.2f, 0.2f), *material, true);
        box->attachShape(*shape);
        shape->release();
        PxRigidBodyExt::setMassAndUpdateInertia(*box, 5.f);
        world.scene().addActor(*box);
        return box;
    }

}// namespace


TEST_CASE("a station on a climb is arc length, so a wall runs to the point it was set to") {

    const float climb = 10.f * std::sin(math::PI / 6.f), run = 10.f * std::cos(math::PI / 6.f);
    const std::vector<Vector3> belt{{0, 0, 0}, {run, climb, 0}};

    CHECK(conveyor::projectOntoPath(belt.back(), belt).station == Catch::Approx(10.f));
    const auto back = conveyor::projectOntoPath(conveyor::pointOnPath(belt, 5.f, 0.2f), belt);
    CHECK(back.station == Catch::Approx(5.f));
    CHECK(back.offset == Catch::Approx(0.2f));
    CHECK(conveyor::followWall(belt, belt).back().distanceTo(belt.back()) < 1e-3f);
}

TEST_CASE("a belt keeps its width through a sharp corner, whatever the lengths of the legs") {

    const std::vector<Vector3> belt{{0, 0, 0}, {10, 0, 0}, {10, 0, 1}};
    const auto geometry = conveyor::ribbonGeometry(belt, 0.6f);
    const auto& p = geometry->getAttribute<float>("position")->array();
    // the cross-section at the corner, measured across each of the two legs
    CHECK(std::abs(p[9] - p[6]) == Catch::Approx(0.6f));
    CHECK(std::abs(p[11] - p[8]) == Catch::Approx(0.6f));
}

TEST_CASE("a rail is closed, its end caps facing out") {

    conveyor::FrameProfile profile;
    const auto rail = conveyor::railGeometry({{0, 1, 0}, {5, 1, 0}}, 0.6f, 1, profile);
    const auto& p = rail->getAttribute<float>("position")->array();
    const auto& index = rail->getIndex()->array();
    const auto corner = [&](std::size_t i) {
        const std::size_t v = index[i] * 3;
        return Vector3(p[v], p[v + 1], p[v + 2]);
    };
    float volume = 0.f;// of the solid the triangles enclose: less if one faces in
    for (std::size_t i = 0; i < index.size(); i += 3) {
        volume += corner(i).dot(corner(i + 1).cross(corner(i + 2))) / 6.f;
    }
    CHECK(volume == Catch::Approx(5.f * profile.railHeight * profile.railThickness).epsilon(0.001));
}

TEST_CASE("a saved conveyor rebuilds belt physics that conveys, without the editor") {

    const auto specs = exportedSpecs(1.f, false);
    REQUIRE(specs.size() == 1);
    REQUIRE(specs[0].waypoints.size() == 3);
    CHECK(specs[0].speed == Catch::Approx(1.f));

    PhysxWorld world;
    conveyor::ConveyorPhysics belts(world, specs);
    CHECK(belts.beltCount() >= 2);

    // Dropped a hair over the upstream end (belt surface y = 0.75, travel +x).
    auto* cargo = dropCargo(world, -1.2f, 1.f, 0.f);

    // Sampled DURING the run: the belt ends at x = 1.5 and cargo that conveys
    // to the end falls off it — which is correct behaviour, not the assertion.
    bool conveyed = false;
    for (int i = 0; i < 300 && !conveyed; ++i) {
        world.step(1.f / 60.f);
        const auto p = cargo->getGlobalPose().p;
        // A metre of travel while ON the belt and still centred — the surface
        // dragged it, nothing pushed it sideways.
        if (p.x > -1.2f + 0.8f && p.y > 0.6f && std::abs(p.z) < 0.3f) conveyed = true;
    }
    CHECK(conveyed);
}

TEST_CASE("a rollers run conveys on REAL roller colliders, with no belt box underneath") {

    // Author a conveyor whose every segment is a roller bed, straight to the
    // spec (no document round-trip needed — the schema is covered elsewhere).
    SceneDocument authoring;
    auto conveyorNode = ObjectFactory::createConveyor(authoring.scene());
    authoring.scene().add(conveyorNode);
    auto config = ConveyorConfig::read(*conveyorNode).value();
    config.speed = 1.f;
    config.write(*conveyorNode);
    ConveyorWaypointConfig rollers;
    rollers.segKind = conveyor::SegKind::Rollers;
    for (auto* node : ConveyorConfig::waypointNodes(*conveyorNode)) rollers.write(*node);

    auto spec = config.spec(*conveyorNode);

    // Scoped: only one PhysX foundation may exist, so the forward world must
    // be gone before the reversed one comes up.
    {
        PhysxWorld world;
        conveyor::ConveyorPhysics belts(world, {spec});

        // The claim in numbers: rollers exist, drag boxes do not — whatever
        // carries the cargo below can only be the spinning capsules.
        CHECK(belts.beltCount() == 0);
        CHECK(belts.rollerCount() >= 10);

        auto* cargo = dropCargo(world, -1.2f, 1.f, 0.f);
        bool conveyed = false;
        for (int i = 0; i < 300 && !conveyed; ++i) {
            world.step(1.f / 60.f);
            const auto p = cargo->getGlobalPose().p;
            // Riding AT roller height (top of the bed = the authored surface),
            // carried along by rolling contact alone.
            if (p.x > -1.2f + 0.8f && p.y > 0.6f && std::abs(p.z) < 0.3f) conveyed = true;
        }
        CHECK(conveyed);
    }

    // And reverse spins the same rollers the other way.
    spec.reverse = true;
    PhysxWorld reversedWorld;
    conveyor::ConveyorPhysics reversedBelts(reversedWorld, {spec});
    auto* back = dropCargo(reversedWorld, 1.2f, 1.f, 0.f);
    bool conveyedBack = false;
    for (int i = 0; i < 300 && !conveyedBack; ++i) {
        reversedWorld.step(1.f / 60.f);
        const auto p = back->getGlobalPose().p;
        if (p.x < 1.2f - 0.8f && p.y > 0.6f) conveyedBack = true;
    }
    CHECK(conveyedBack);
}

TEST_CASE("the default wall is a passive edge guide; an inward offset makes it FEED") {

    SceneDocument authoring;
    auto conveyorNode = ObjectFactory::createConveyor(authoring.scene());
    authoring.scene().add(conveyorNode);
    auto config = ConveyorConfig::read(*conveyorNode).value();
    config.speed = 1.f;
    config.write(*conveyorNode);
    auto wall = ObjectFactory::createConveyorWall(*conveyorNode);
    conveyorNode->add(wall);

    // As authored, the wall follows the outer edge — centre cargo must ride
    // straight past it, untouched.
    {
        const auto spec = config.spec(*conveyorNode);
        REQUIRE(spec.walls.size() == 1);
        PhysxWorld world;
        conveyor::ConveyorPhysics belts(world, {spec});
        CHECK(belts.wallCount() >= 1);

        auto* cargo = dropCargo(world, -1.2f, 1.f, 0.f);
        bool conveyedStraight = false;
        for (int i = 0; i < 400 && !conveyedStraight; ++i) {
            world.step(1.f / 60.f);
            const auto p = cargo->getGlobalPose().p;
            if (std::abs(p.z) > 0.1f) break;// the guide touched it — it must not
            if (p.x > 0.6f && p.y > 0.6f) conveyedStraight = true;
        }
        CHECK(conveyedStraight);
    }

    // The USER's edit: drag the far point toward the middle, and that stretch
    // sweeps inward into a plow. Centre cargo now exits pushed across —
    // the wall put it where it should go.
    {
        const auto points = ConveyorWallConfig::pointNodes(*wall);
        REQUIRE(points.size() == 2);
        points[0]->position.set(-0.6f, 0.75f, 0.33f);
        points[1]->position.set(0.6f, 0.75f, -0.15f);

        const auto spec = config.spec(*conveyorNode);
        PhysxWorld world;
        conveyor::ConveyorPhysics belts(world, {spec});

        auto* cargo = dropCargo(world, -1.2f, 1.f, 0.f);
        bool diverted = false;
        for (int i = 0; i < 400 && !diverted; ++i) {
            world.step(1.f / 60.f);
            const auto p = cargo->getGlobalPose().p;
            if (p.y < 0.4f) break;// fell off — that is a failure, not a divert
            if (p.x > 0.7f && p.z < -0.15f) diverted = true;
        }
        CHECK(diverted);
    }
}

TEST_CASE("reverse flips the travel direction, same document") {

    const auto specs = exportedSpecs(1.f, true);
    REQUIRE(specs.size() == 1);

    PhysxWorld world;
    conveyor::ConveyorPhysics belts(world, specs);

    auto* cargo = dropCargo(world, 1.2f, 1.f, 0.f);
    bool conveyed = false;
    for (int i = 0; i < 300 && !conveyed; ++i) {
        world.step(1.f / 60.f);
        const auto p = cargo->getGlobalPose().p;
        if (p.x < 1.2f - 0.8f && p.y > 0.6f) conveyed = true;
    }
    CHECK(conveyed);
}

TEST_CASE("tearing the belts down mid-run leaves a healthy world") {

    const auto specs = exportedSpecs(1.f, false);

    PhysxWorld world;
    auto* cargo = dropCargo(world, -1.2f, 1.f, 0.f);

    {
        conveyor::ConveyorPhysics belts(world, specs);
        for (int i = 0; i < 60; ++i) world.step(1.f / 60.f);
    }
    // The belts unregistered their substep hooks and released their actors on
    // destruction; the world must keep stepping without them (the cargo now
    // simply falls, which is not the assertion — not crashing is).
    for (int i = 0; i < 60; ++i) world.step(1.f / 60.f);
    CHECK(cargo->getGlobalPose().p.y < 1.f);
}

TEST_CASE("a conveyor session started again without a stop starts clean") {

    // The controller stops only the sessions that did start, so one whose own
    // start() threw is started again on the next Play over what it left: rollers
    // and drums in a play copy that is gone, cleat bars, scrolled belts.
    SceneDocument document;
    auto conveyorNode = ObjectFactory::createConveyor(document.scene());
    document.scene().add(conveyorNode);
    const auto waypoints = ConveyorConfig::waypointNodes(*conveyorNode);
    REQUIRE_FALSE(waypoints.empty());
    ConveyorWaypointConfig cleats;
    cleats.segKind = conveyor::SegKind::Cleats;
    cleats.write(*waypoints.front());
    ConveyorConfig::read(*conveyorNode).value().syncDerived(*conveyorNode);

    const auto playBars = [&] {
        int count = 0;
        document.scene().traverse([&](Object3D& object) { count += object.name == "Cleat (play)"; });
        return count;
    };

    PhysicsPlaySession physics;
    ConveyorPlaySession conveyors;
    conveyors.setPhysics(&physics);
    physics.start(document.scene());

    conveyors.start(document.scene());
    const int bars = playBars();
    REQUIRE(bars > 0);

    conveyors.start(document.scene());
    CHECK(playBars() == bars);
    CHECK(conveyors.conveyorCount() == 1);

    conveyors.stop();
    physics.stop();
    CHECK(playBars() == 0);
}
