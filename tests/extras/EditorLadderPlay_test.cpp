// Ladders at Play: their bodies, and characters that climb them, by the PhysX capsule and on visible meshes.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/editor/CharacterPlaySession.hpp"
#include "threepp/extras/editor/LadderPlaySession.hpp"
#include "threepp/extras/editor/ObjectFactory.hpp"
#include "threepp/extras/editor/PhysicsPlaySession.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cmath>
#include <memory>

using namespace threepp;
using namespace threepp::editor;
using Catch::Matchers::WithinAbs;

namespace {

    constexpr float kFrame = 1.f / 60.f;

    // A floor, a platform whose front is at z = 0, a ladder up to it and a character.
    struct Site {

        std::shared_ptr<Scene> scene = Scene::create();
        std::shared_ptr<Group> ladder, hero;
        PhysicsPlaySession physics;
        LadderPlaySession ladders;
        CharacterPlaySession characters;
        float jolt = 0.f;// the farthest it went in one frame

        Site(const LadderConfig& config, const Vector3& at, float yaw, bool solid = true, float radius = 0.f) {

            box({0.f, -0.25f, 0.f}, {30.f, 0.5f, 30.f}, solid);
            box({0.f, 0.5f * config.height, -2.f}, {3.f, config.height, 4.f}, solid);
            ladder = ObjectFactory::createLadder(*scene);
            ladder->position.z = config.height * std::tan(config.lean * math::DEG2RAD) + config.standoff;
            config.write(*ladder);
            config.syncDerived(*ladder);
            scene->add(ladder);

            hero = ObjectFactory::createCharacter(*scene);
            hero->position.copy(at);
            hero->rotation.y = yaw;
            if (radius > 0.f) {
                auto wide = CharacterConfig::read(*hero).value();
                wide.autoGeometry = false;
                wide.height = 1.8f;
                wide.radius = radius;
                wide.write(*hero);
            }
            scene->add(hero);

            ladders.setPhysics(&physics);
            characters.setPhysics(&physics);
            physics.start(*scene);
            ladders.start(*scene);
            characters.start(*scene);
        }

        ~Site() {
            characters.stop();
            ladders.stop();
            physics.stop();
        }

        void box(const Vector3& at, const Vector3& size, bool solid) {
            auto mesh = Mesh::create(BoxGeometry::create(size.x, size.y, size.z), MeshBasicMaterial::create());
            mesh->position.copy(at);
            if (solid) {
                PhysicsConfig config;
                config.enabled = true;
                config.body = PhysicsConfig::Body::Static;
                config.shape = PhysicsConfig::Shape::Box;
                config.write(*mesh);
            }
            scene->add(mesh);
        }

        [[nodiscard]] const CharacterPlaySession::Played& played() const { return *characters.player(); }

        void step(const CharacterPlaySession::Input& input) {
            const Vector3 was = hero->position;
            characters.drive(input);
            physics.update(kFrame);
            characters.update(kFrame);
            jolt = std::max(jolt, hero->position.distanceTo(was));
        }

        // Goes on until `done`, for `seconds` at most.
        template<class F>
        bool until(const CharacterPlaySession::Input& input, float seconds, F&& done) {
            for (int i = 0; i < static_cast<int>(seconds / kFrame); ++i) {
                step(input);
                if (done()) return true;
            }
            return false;
        }
    };

    constexpr CharacterPlaySession::Input in{.forward = 1.f, .viewYaw = math::PI};// towards the platform
    constexpr CharacterPlaySession::Input out{.forward = 1.f, .viewYaw = 0.f};

    LadderConfig low() {

        LadderConfig config;
        config.height = 2.4f;
        return config;
    }

}// namespace

TEST_CASE("a ladder gets one body at Play, which answers with the ladder") {

    auto config = low();
    config.colliders = GENERATE(true, false);
    Site site(config, {5.f, 0.f, 5.f}, 0.f);
    CHECK(site.ladders.ladderCount() == (config.colliders ? 1 : 0));
    CHECK(site.physics.findActors(site.ladder.get()).size() == (config.colliders ? 1 : 0));

    // From in front, at a rung.
    const Vector3 rung = config.build()->rungs()[3];
    ::physx::PxRaycastBuffer hit;
    REQUIRE(site.physics.world()->scene().raycast({0.f, rung.y, 3.f}, {0.f, 0.f, -1.f}, 10.f, hit));
    CHECK((site.physics.findObject(hit.block.actor) == site.ladder.get()) == config.colliders);
}

TEST_CASE("a Physics entry on a ladder or its meshes makes no second body") {

    Scene scene;
    auto ladder = ObjectFactory::createLadder(scene);
    scene.add(ladder);
    PhysicsConfig entry;
    entry.enabled = true;
    entry.body = PhysicsConfig::Body::Static;
    entry.write(*ladder);
    entry.write(*LadderConfig::derivedGroup(*ladder)->children.front());

    PhysicsPlaySession physics;
    physics.start(scene);
    CHECK(physics.bodyCount() == 0);
    physics.stop();
}

TEST_CASE("a character climbs a ladder of the scene, up to its landing and down again") {

    const bool solid = GENERATE(true, false);// or on the visible meshes
    const float radius = GENERATE(0.f, 0.38f);// its own, or wider than the handrails are apart
    if (!solid && radius > 0.f) return;
    INFO((solid ? "capsule" : "visible meshes") << ", radius " << radius);

    const auto config = low();
    Site site(config, {0.05f, 0.f, 1.7f}, math::PI, solid, radius);
    REQUIRE(site.characters.characterCount() == 1);
    CHECK((site.played().controller != nullptr) == solid);

    REQUIRE(site.until(in, 3.f, [&] { return site.played().climbing(); }));
    REQUIRE(site.until(in, 12.f, [&] { return !site.played().climbing(); }));
    CHECK_THAT(site.hero->position.y, WithinAbs(config.height, 0.03));
    site.until(in, 1.f, [] { return false; });
    CHECK(site.played().grounded);
    CHECK_THAT(site.hero->position.y, WithinAbs(config.height, 0.03));
    CHECK(site.hero->position.z < -1.f);

    // To the edge, where it turns round and climbs down backwards.
    REQUIRE(site.until(out, 5.f, [&] { return site.played().climbing(); }));
    REQUIRE(site.until(out, 12.f, [&] { return !site.played().climbing(); }));
    CHECK_THAT(site.hero->position.y, WithinAbs(0.f, 0.03));
    site.until(out, 1.5f, [] { return false; });
    CHECK(site.played().grounded);
    CHECK_THAT(site.hero->position.y, WithinAbs(0.f, 0.03));
    CHECK(site.hero->position.z > 1.5f);
    // never faster than it walks
    CHECK(site.jolt < 1.3f * kFrame * site.played().walkSpeed);
}

TEST_CASE("a character lets go of a ladder with a jump, and falls to the floor") {

    Site site(low(), {0.f, 0.f, 1.5f}, math::PI);
    REQUIRE(site.until(in, 8.f, [&] { return site.played().climbing() && site.hero->position.y > 0.8f; }));
    auto jump = in;
    jump.forward = 0.f;
    jump.jump = true;
    site.step(jump);
    CHECK_FALSE(site.played().climbing());
    CHECK_FALSE(site.played().grounded);
    REQUIRE(site.until(jump, 2.f, [&] { return site.played().grounded; }));
    CHECK_THAT(site.hero->position.y, WithinAbs(0.f, 0.03));
    CHECK(site.hero->position.z > 0.5f);
    site.until({}, 0.5f, [] { return false; });
    CHECK(site.played().grounded);
}

TEST_CASE("walked past, a ladder is an obstacle like any other") {

    // from the side, close along the platform's front: round it, or through one without colliders
    auto config = low();
    config.colliders = GENERATE(true, false);
    Site site(config, {2.f, 0.f, 0.35f}, -math::PI / 2);
    float passed = 0.f;
    REQUIRE(site.until({.forward = 1.f, .viewYaw = -math::PI / 2}, 4.f, [&] {
        if (std::abs(site.hero->position.x) < 0.1f) passed = site.hero->position.z;
        return site.hero->position.x < -1.f;
    }));
    CHECK_FALSE(site.played().climbing());
    CHECK(site.hero->position.y < 0.05f);
    const float stile = config.standoff + 0.03f;
    if (config.colliders) {
        CHECK(passed > stile + site.played().radius - 0.02f);
    } else {
        CHECK_THAT(passed, WithinAbs(0.35, 0.03));
    }
}
