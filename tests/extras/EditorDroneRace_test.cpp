// The shipped Drone Race, opened as File ▸ Open Example opens it and flown through
// the sessions the editor plays it with, with held keys and nothing else.
//
// What it asks is whether the example works: the drone holds its height with nobody
// at the keys, leans to go and rears up to stop, and a lap can be flown round all
// nine gates, which the race times and reports. A pilot that looks ahead along the
// line through the gates and presses W, A, D, S, Space and C does the flying.

#include <catch2/catch_test_macros.hpp>

#include "ExampleScenes.hpp"
#include "Scripting.hpp"

#include "threepp/extras/editor/PhysicsConfig.hpp"
#include "threepp/extras/editor/PhysicsPlaySession.hpp"
#include "threepp/extras/editor/SceneDocument.hpp"
#include "threepp/extras/editor/ScriptConfig.hpp"
#include "threepp/extras/editor/SoundConfig.hpp"
#include "threepp/extras/editor/TerrainConfig.hpp"

#ifdef THREEPP_WITH_AUDIO
#include "threepp/audio/Audio.hpp"
#endif
#include "threepp/core/Object3D.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::editor;

namespace {

    constexpr float kStep = 1.f / 60.f;
    constexpr int kGates = 9;

    // About up, the way an object looks along -Z.
    float headingOf(const Object3D& object) {

        return 2.f * std::atan2(static_cast<float>(object.quaternion.y), static_cast<float>(object.quaternion.w));
    }

    struct Race {

        SceneDocument document;
        PhysicsPlaySession physics;
        ScriptPlaySession scripts;
        std::set<std::string> held;
        bool simulated = true;
        Vector3 velocity;

        explicit Race(bool withPhysics = true): simulated(withPhysics) {

            REQUIRE(examples::open("drone-race", document));
            scripting::keyStateProvider() = [this](const std::string& key) { return held.contains(key); };
            if (simulated) physics.start(document.scene());
            scripts.start(document.scene());
        }

        ~Race() {

            scripts.stop();
            if (simulated) physics.stop();
            scripting::keyStateProvider() = nullptr;
        }

        Object3D& node(const std::string& name) {

            auto* found = document.scene().getObjectByName(name);
            REQUIRE(found);
            return *found;
        }

        Object3D& drone() { return node("Drone"); }

        void step() {

            const Vector3 before = drone().position;
            if (simulated) physics.update(kStep);
            scripts.update(kStep);
            velocity.subVectors(drone().position, before).multiplyScalar(1.f / kStep);
        }

        void fly(float seconds, std::set<std::string> keys) {

            held = std::move(keys);
            for (int i = 0; i < static_cast<int>(seconds / kStep + 0.5f); ++i) step();
            held.clear();
        }

        [[nodiscard]] float pace() const { return std::hypot(velocity.x, velocity.z); }

        // Degrees from upright, and whether the nose is under the tail.
        float lean() {

            Vector3 up(0, 1, 0);
            up.applyQuaternion(drone().quaternion);
            return math::radToDeg(std::acos(std::clamp(up.y, -1.f, 1.f)));
        }
        bool noseDown() {

            Vector3 nose(0, 0, -1);
            nose.applyQuaternion(drone().quaternion);
            return nose.y < 0.f;
        }

        const scripting::ShownText& shown() { return scripting::shownText(); }
    };

    // Looks some way ahead on a smooth line through the gates and holds the keys
    // that bring the drone there.
    class Pilot {

    public:
        explicit Pilot(Race& race): race_(race) {

            for (int i = 0; i < kGates; ++i) gates_.push_back(&race.node("Gate " + std::to_string(i + 1)));
            for (int i = 0; i < kGates; ++i) {
                const auto &a = *gates_[i], &b = *gates_[(i + 1) % kGates];
                const float d = 1.15f * std::hypot(b.position.x - a.position.x, b.position.z - a.position.z);
                const float from = headingOf(a), to = headingOf(b);
                for (int k = 0; k < static_cast<int>(d); ++k) {
                    const float u = static_cast<float>(k) / std::floor(d);
                    const float p = 2 * u * u * u - 3 * u * u + 1, q = u * u * u - 2 * u * u + u;
                    const float r = 3 * u * u - 2 * u * u * u, s = u * u * u - u * u;
                    line_.emplace_back(p * a.position.x - q * d * std::sin(from) + r * b.position.x - s * d * std::sin(to), 0.f,
                                       p * a.position.z - q * d * std::cos(from) + r * b.position.z - s * d * std::cos(to));
                }
            }
        }

        void press() {

            const auto& here = race_.drone().position;
            const float pace = std::max(race_.pace(), 3.f);
            at_ = nearest(here);

            // The bend that leads to the point ahead, as a rate of turning.
            const float reach = std::max(5.f, 0.5f * pace);
            const auto target = ahead(reach);
            const float heading = headingOf(race_.node("Chase Point"));
            const float turning = std::remainder(heading - heading_, math::TWO_PI) / kStep;
            heading_ = heading;
            const float way = race_.pace() > 2.f ? std::atan2(-race_.velocity.x, -race_.velocity.z) : heading;
            const float bend = std::remainder(std::atan2(here.x - target.x, here.z - target.z) - way, math::TWO_PI);
            const float wanted = 2.4f * pace * std::sin(bend) / reach;

            race_.held = {"W"};
            if (wanted > turning + 0.04f) race_.held.insert("A");
            if (wanted < turning - 0.04f) race_.held.insert("D");

            // The gate coming up may stand on legs.
            auto& gate = *gates_[next_];
            const float h = headingOf(gate);
            const float along = -(here.x - gate.position.x) * std::sin(h) - (here.z - gate.position.z) * std::cos(h);
            const bool close = std::hypot(here.x - gate.position.x, here.z - gate.position.z) < 40.f;
            if (close && along > 0.f) next_ = (next_ + 1) % kGates;
            float opening = 0.f;
            if (const auto* volume = gate.getObjectByName(gate.name + " Volume")) opening = volume->position.y - 2.f;
            const float wish = (close ? opening : 0.f) + gate.position.y + 1.7f + (opening > 0.f ? 0.3f : 0.f);
            if (close && opening > 0.f && here.y < wish - 0.5f && race_.velocity.y < 4.f) race_.held.insert("SPACE");
            if (!close || opening <= 0.f) {
                if (here.y - ground_ > 2.6f) race_.held.insert("C");
            }
        }

        // The ground under the drone, from whoever knows it.
        void setGround(float y) { ground_ = y; }

    private:
        Race& race_;
        std::vector<Object3D*> gates_;
        std::vector<Vector3> line_;
        std::size_t at_ = 0;
        int next_ = 0;
        float heading_ = 0.f, ground_ = 0.f;

        [[nodiscard]] std::size_t nearest(const Vector3& p) const {

            return static_cast<std::size_t>(std::min_element(line_.begin(), line_.end(), [&](const Vector3& a, const Vector3& b) {
                                                return std::hypot(a.x - p.x, a.z - p.z) < std::hypot(b.x - p.x, b.z - p.z);
                                            }) -
                                            line_.begin());
        }

        [[nodiscard]] Vector3 ahead(float metres) const {

            auto i = at_;
            while (metres > 0.f) {
                const auto &a = line_[i], &b = line_[(i + 1) % line_.size()];
                metres -= std::hypot(b.x - a.x, b.z - a.z);
                i = (i + 1) % line_.size();
            }
            return line_[i];
        }
    };

    // Heights of the terrain mesh, between its vertices.
    class Ground {

    public:
        explicit Ground(Object3D& ground)
            : config_(TerrainConfig::read(ground).value()), heights_(TerrainConfig::heightsOf(*ground.geometry())) {}

        [[nodiscard]] float at(float x, float z) const {

            const int n = config_.dim();
            const float cell = config_.params.worldSize / static_cast<float>(n - 1);
            const float u = std::clamp(x / cell + 0.5f * static_cast<float>(n - 1), 0.f, static_cast<float>(n) - 1.001f);
            const float v = std::clamp(z / cell + 0.5f * static_cast<float>(n - 1), 0.f, static_cast<float>(n) - 1.001f);
            const int i = static_cast<int>(u), j = static_cast<int>(v);
            const float s = u - static_cast<float>(i), t = v - static_cast<float>(j);
            const auto h = [&](int a, int b) { return heights_[static_cast<std::size_t>(b * n + a)]; };
            return (h(i, j) * (1 - s) + h(i + 1, j) * s) * (1 - t) + (h(i, j + 1) * (1 - s) + h(i + 1, j + 1) * s) * t;
        }

    private:
        TerrainConfig config_;
        std::vector<float> heights_;
    };

}// namespace


TEST_CASE("the shipped Drone Race is what it claims to be", "[editor][example]") {

    REQUIRE(examples::find("drone-race"));
    SceneDocument document;
    std::string error;
    REQUIRE(examples::open("drone-race", document, &error));
    auto& scene = document.scene();

    // Untitled, so that Save asks where to put it.
    CHECK_FALSE(document.hasPath());
    CHECK_FALSE(document.dirty());

    SECTION("a scripted body, over ground that can be edited") {
        auto* drone = scene.getObjectByName("Drone");
        REQUIRE(drone);
        const auto body = PhysicsConfig::read(*drone);
        REQUIRE(body);
        CHECK(body->body == PhysicsConfig::Body::Dynamic);
        const auto script = ScriptConfig::read(*drone);
        REQUIRE(script);
        CHECK(script->path.empty());
        CHECK(script->source.find("class RacingDrone") != std::string::npos);

        auto* ground = scene.getObjectByName("Ground");
        REQUIRE(ground);
        CHECK(TerrainConfig::isTerrain(*ground));
        CHECK(PhysicsConfig::read(*ground));
    }

    SECTION("nine gates that know who comes through") {
        for (int i = 1; i <= kGates; ++i) {
            const auto name = "Gate " + std::to_string(i);
            INFO(name);
            REQUIRE(scene.getObjectByName(name));
            REQUIRE(scene.getObjectByName(name + " Pads"));
            auto* volume = scene.getObjectByName(name + " Volume");
            REQUIRE(volume);
            CHECK_FALSE(volume->visible);
            const auto physics = PhysicsConfig::read(*volume);
            REQUIRE(physics);
            CHECK(physics->trigger);
            CHECK(ScriptConfig::read(*volume));
        }
        CHECK_FALSE(scene.getObjectByName("Gate " + std::to_string(kGates + 1)));
    }

    SECTION("it says how it is to be looked at") {
        REQUIRE(scene.userData.count("editorFollow") == 1);
        const auto follow = std::any_cast<const std::string&>(scene.userData.at("editorFollow"));
        CHECK(scene.getObjectByName(follow));
        CHECK(scene.userData.count("editorView") == 1);
    }

#ifdef THREEPP_WITH_AUDIO
    SECTION("its sounds are in it, and can be played") {
        for (const auto* name : {"Motor", "Thump", "Chime"}) {
            INFO(name);
            auto* node = scene.getObjectByName(name);
            REQUIRE(node);
            const auto stored = SoundConfig::file(*node);
            REQUIRE(SoundConfig::isEmbedded(stored));
            const auto sound = AudioBuffer::loadDataUri(stored);
            CHECK(sound->duration() > 0.2f);
            CHECK(sound->duration() < 1.f);
            const auto& samples = sound->samples();
            const float most = std::abs(*std::max_element(samples.begin(), samples.end(), [](float a, float b) { return std::abs(a) < std::abs(b); }));
            CHECK(most > 0.5f);
            CHECK(most < 0.95f);
        }
        // The motor loops: the step over the seam is no larger than those within.
        const auto motor = AudioBuffer::loadDataUri(SoundConfig::file(*scene.getObjectByName("Motor")));
        const auto& samples = motor->samples();
        float largest = 0.f;
        for (std::size_t i = 1; i < samples.size(); ++i) largest = std::max(largest, std::abs(samples[i] - samples[i - 1]));
        CHECK(std::abs(samples.front() - samples.back()) <= largest);
    }
#endif
}

TEST_CASE("the racing drone leans to go, and to stop", "[editor][example]") {

    Race race;
    const auto home = race.drone().position;

    // With nobody at the keys it stays where it is.
    race.fly(2.f, {});
    CHECK(race.drone().position.distanceTo(home) < 0.15f);
    CHECK(race.lean() < 2.f);

    race.fly(0.6f, {"W"});
    CHECK(race.lean() > 40.f);
    CHECK(race.noseDown());
    race.fly(1.6f, {"W"});
    CHECK(race.pace() > 15.f);
    CHECK(race.pace() < 20.f);
    // Cruising, it leans into the air it flies against.
    CHECK(race.lean() > 15.f);
    CHECK(race.lean() < 60.f);

    race.fly(0.5f, {"S"});
    CHECK_FALSE(race.noseDown());
    race.fly(0.6f, {"S"});
    CHECK(race.pace() < 6.f);

    // Up, and it keeps the height it was let go at.
    race.fly(2.f, {});
    const float low = race.drone().position.y;
    race.fly(0.6f, {"SPACE"});
    race.fly(1.5f, {});
    const float high = race.drone().position.y;
    CHECK(high > low + 1.5f);
    race.fly(1.f, {});
    CHECK(std::abs(race.drone().position.y - high) < 0.4f);

    // R puts it back.
    race.fly(0.1f, {"R"});
    race.fly(0.5f, {});
    CHECK(race.drone().position.distanceTo(home) < 0.15f);
    CHECK(race.scripts.errorCount() == 0);
}

TEST_CASE("a lap of the Drone Race can be flown with the keys", "[editor][example]") {

    Race race;
    Pilot pilot(race);
    const Ground ground(race.node("Ground"));
    race.step();
    CHECK(race.shown().text == "Fly through the start gate");

    const auto& pads = [&](int gate) -> const MeshStandardMaterial& {
        return *dynamic_cast<const MeshStandardMaterial*>(race.node("Gate " + std::to_string(gate) + " Pads").as<Mesh>()->material().get());
    };
    // The one to fly through next is lit.
    CHECK(pads(1).emissive.r > 0.5f);
    CHECK(pads(2).emissive.r == 0.f);

    std::string done;
    int steps = 0;
    for (; steps < 45 * 60 && done.empty(); ++steps) {
        pilot.setGround(ground.at(race.drone().position.x, race.drone().position.z));
        pilot.press();
        race.step();
        if (race.shown().text.find("best lap") != std::string::npos) done = race.shown().text;
    }
    INFO("after " << static_cast<float>(steps) * kStep << " s: " << race.shown().text << " | " << race.shown().note);
    REQUIRE_FALSE(done.empty());

    // "0:28.02   best lap"
    const float seconds = 60.f * std::stof(done.substr(0, done.find(':'))) + std::stof(done.substr(done.find(':') + 1));
    CHECK(seconds > 24.f);
    CHECK(seconds < 35.f);
    CHECK(race.shown().note.find("Lap 2") != std::string::npos);

    // And now there is somebody to fly against.
    for (int i = 0; i < 60; ++i) {
        pilot.press();
        race.step();
    }
    CHECK(race.node("Ghost").visible);

    // Started over, nothing of it is left but the best time.
    race.fly(0.1f, {"R"});
    race.fly(0.2f, {});
    CHECK_FALSE(race.node("Ghost").visible);
    CHECK(race.shown().text == "Fly through the start gate");
    CHECK(pads(1).emissive.r > 0.5f);
    CHECK(race.scripts.errorCount() == 0);
}

TEST_CASE("a gate that was left out has to be flown through yet", "[editor][example]") {

    Race race;
    const auto flyUntil = [&](const std::set<std::string>& keys, const auto& there) {
        for (int i = 0; i < 6 * 60 && !there(); ++i) race.fly(kStep, keys);
        return there();
    };

    // Through the start by holding W, and past the second gate beside it.
    REQUIRE(flyUntil({"W"}, [&] { return race.shown().note.find("gate 1 of 9") != std::string::npos; }));
    race.fly(0.4f, {"W", "E"});
    const auto& gate = race.node("Gate 2");
    const float heading = headingOf(gate);
    const auto past = [&] {
        const auto& here = race.drone().position;
        return -(here.x - gate.position.x) * std::sin(heading) - (here.z - gate.position.z) * std::cos(heading) > 3.f;
    };
    REQUIRE(flyUntil({"W"}, past));
    CHECK(race.shown().note.find("gate 1 of 9") != std::string::npos);
    CHECK(race.scripts.errorCount() == 0);
}

TEST_CASE("without a physics world the Drone Race stands still and raises nothing", "[editor][example]") {

    Race race(/*withPhysics*/ false);
    const auto home = race.drone().position;
    race.fly(1.f, {"W"});
    CHECK(race.drone().position.equals(home));
    CHECK(race.scripts.errorCount() == 0);
    CHECK(race.scripts.instanceCount() == kGates + 2);
}
