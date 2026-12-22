// The factory hall as document content: its config, its generated meshes and lights, saving and loading.
// Its body is FactoryHallPhysics_test's.

#include <catch2/catch_test_macros.hpp>

#include "threepp/extras/editor/FactoryHallConfig.hpp"
#include "threepp/extras/editor/ObjectFactory.hpp"
#include "threepp/extras/editor/SceneDocument.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/lights/RectAreaLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/Texture.hpp"

#include <cmath>
#include <string>

using namespace threepp;
using namespace threepp::editor;
using Opening = FactoryHallConfig::Opening;
using Kind = Opening::Kind;
using Wall = industrial::FactoryHall::Side;
using Lights = FactoryHallConfig::Lights;

namespace {

    FactoryHallConfig small() {

        FactoryHallConfig c;
        c.bays = 1;
        c.span = 8.f;
        c.clearHeight = 4.f;
        c.docks = 0;
        c.lampRows = 1;
        return c;
    }

    std::shared_ptr<Group> hallOf(const FactoryHallConfig& config) {

        auto node = Group::create();
        config.write(*node);
        config.syncDerived(*node);
        return node;
    }

    Mesh* part(const Object3D& hall, const std::string& name) {

        return FactoryHallConfig::derivedGroup(hall)->getObjectByName<Mesh>(name);
    }

    float glow(const Object3D& hall, const std::string& name) {

        return std::dynamic_pointer_cast<MeshStandardMaterial>(part(hall, name)->material())->emissiveIntensity;
    }

    // Area lights, and hemisphere lights.
    std::pair<int, int> lights(Object3D& hall) {

        std::pair<int, int> out;
        hall.traverse([&](Object3D& o) {
            if (o.as<RectAreaLight>()) ++out.first;
            if (o.as<HemisphereLight>()) ++out.second;
        });
        return out;
    }

}// namespace

TEST_CASE("FactoryHallConfig: userData round trip preserves every field") {

    FactoryHallConfig c;
    c.bays = 7;
    c.bayLength = 5.5f;
    c.span = 24.5f;
    c.clearHeight = 7.25f;
    c.roofPitch = 0.2f;
    c.standard = false;
    c.openings = {{Kind::Gate, Wall::Left, -2.5f, 3.f, 3.5f, 0.f, 0.4f}, {Kind::Door, Wall::Back, 8.1f, 1.f, 2.1f, 0.f, 0.f}, {Kind::Window, Wall::Right, 0.f, 2.f, 1.f, 1.3f, 0.f}};
    c.gateWidth = 3.5f;
    c.gateHeight = 3.75f;
    c.gateOpen = 0.6f;
    c.docks = 4;
    c.windows = false;
    c.rooflights = false;
    c.lampRows = 2;
    c.lampsPerBay = 3;
    c.lampIntensity = 45.f;
    c.daylight = 1.5f;
    c.aisleWidth = 3.f;
    c.steelColor = Color(0x102030);
    c.wallColor = Color(0xffee00);
    c.outsideColor = Color(0x00ff7f);
    c.gateColor = Color(0x112233);
    c.doorColor = Color(0x445566);
    c.paintColor = Color(0x778899);
    c.seed = 99;
    c.lights = Lights::Bounced;
    c.colliders = false;
    c.friction = 0.35f;

    auto node = Group::create();
    REQUIRE_FALSE(FactoryHallConfig::isHall(*node));
    c.write(*node);
    REQUIRE(FactoryHallConfig::isHall(*node));
    CHECK(FactoryHallConfig::read(*node) == c);
    CHECK(FactoryHallConfig::decode(FactoryHallConfig{}.encode()) == FactoryHallConfig{});
    FactoryHallConfig::erase(*node);
    CHECK_FALSE(FactoryHallConfig::isHall(*node));

    // The parameters are the hall's own, by the same names.
    CHECK(FactoryHallConfig{}.params() == industrial::FactoryHall::Params{});
    CHECK(c.params().openings == c.openings);

    // Unknown keys and unreadable values leave the defaults, also in a part of an opening.
    const auto odd = FactoryHallConfig::decode("bays=3;storeys=9;wallColor=white;lights=candles;openings=,gate,door:left:2:wide:2,hatch:roof;span=nan");
    FactoryHallConfig expected;
    expected.bays = 3;
    expected.openings = {{Kind::Door, Wall::Left, 2.f, 1.f, 2.f, 0.f, 0.f}, {}};
    CHECK(odd == expected);
}

TEST_CASE("FactoryHallConfig: a hall of any numbers is within the inspector's limits") {

    const auto p = FactoryHallConfig::decode("bays=-4;span=1e9;clearHeight=-1;roofPitch=7;lampRows=100000;standard=0;openings=gate:front:1e20:1e20:1e20:-5:3")->params();
    CHECK(p.bays == 1);
    CHECK(p.span == 60.f);
    CHECK(p.clearHeight == 3.f);
    CHECK(p.roofPitch == 0.5f);
    CHECK(p.lampRows == 12);
    REQUIRE(p.openings.size() == 1);
    CHECK(p.openings[0] == Opening{Kind::Gate, Wall::Front, 200.f, 12.f, 20.f, 0.f, 1.f});
}

TEST_CASE("FactoryHallConfig: the generated group follows the config and stays the same node") {

    auto config = small();
    auto hall = hallOf(config);
    auto* group = FactoryHallConfig::derivedGroup(*hall);
    REQUIRE(group);
    CHECK(group->name == "Hall Parts");
    CHECK(part(*hall, "columns")->as<InstancedMesh>()->count() == 4);
    CHECK(lights(*hall) == std::pair{2, 1});

    auto helper = Object3D::create();
    hall->add(helper);
    CHECK(FactoryHallConfig::hallOf(*hall) == hall.get());
    CHECK(FactoryHallConfig::hallOf(*part(*hall, "floor")) == hall.get());
    CHECK(FactoryHallConfig::hallOf(*helper) == nullptr);

    config.bays = 2;
    config.lights = Lights::None;
    config.syncDerived(*hall);
    CHECK(FactoryHallConfig::derivedGroup(*hall) == group);
    CHECK(part(*hall, "columns")->as<InstancedMesh>()->count() == 6);
    CHECK(lights(*hall) == std::pair{0, 0});
    CHECK(hall->children.size() == 2);
}

TEST_CASE("FactoryHallConfig: light and collisions take no new hall") {

    const auto config = small();
    auto changed = config;
    changed.lampIntensity = 20.f;
    changed.daylight = 7.f;
    changed.lights = Lights::Bounced;
    changed.colliders = false;
    changed.friction = 0.1f;
    CHECK(config.sameBuilding(changed));
    auto other = config;
    other.gateOpen = 0.5f;
    CHECK_FALSE(config.sameBuilding(other));

    auto hall = hallOf(config);
    const auto twin = hall->clone();
    const auto* floor = part(*hall, "floor");
    changed.syncLight(*hall);
    CHECK(part(*hall, "floor") == floor);
    CHECK(glow(*hall, "lamps") == 20.f);
    CHECK(glow(*hall, "rooflights") == 7.f);
    CHECK(lights(*hall) == std::pair{0, 1});
    // A duplicate keeps its own light.
    CHECK(glow(*twin, "lamps") == config.lampIntensity);
    CHECK(lights(*twin) == std::pair{2, 1});
    // Whose area lights show nothing, as the hall's.
    twin->traverse([&](Object3D& o) {
        if (const auto* light = o.as<RectAreaLight>()) CHECK_FALSE(light->mesh()->visible);
    });
}

TEST_CASE("FactoryHallConfig: a saved hall loads with its meshes, textures and lights") {

    SceneDocument authoring;
    auto hall = ObjectFactory::createFactoryHall(authoring.scene());
    CHECK(hall->name == "Factory Hall");
    CHECK(hall->position.y > 0.f);
    const auto config = small();
    config.write(*hall);
    config.syncDerived(*hall);
    authoring.scene().add(hall);

    std::string error;
    const auto json = authoring.toJson(false, &error);
    REQUIRE(error.empty());

    SceneDocument loaded;
    REQUIRE(loaded.openJson(json, &error));
    Object3D* found = nullptr;
    loaded.scene().traverse([&](Object3D& o) {
        if (FactoryHallConfig::isHall(o)) found = &o;
    });
    REQUIRE(found);
    CHECK(FactoryHallConfig::read(*found) == config);
    REQUIRE(FactoryHallConfig::derivedGroup(*found));
    CHECK(lights(*found) == std::pair{2, 1});
    CHECK(glow(*found, "lamps") == config.lampIntensity);

    const auto& before = FactoryHallConfig::derivedGroup(*hall)->children;
    const auto& after = FactoryHallConfig::derivedGroup(*found)->children;
    REQUIRE(after.size() == before.size());
    for (std::size_t i = 0; i < before.size(); ++i) {
        const auto* a = before[i]->as<Mesh>();
        if (!a) continue;
        const auto* b = after[i]->as<Mesh>();
        REQUIRE(b);
        INFO(a->name);
        CHECK(b->name == a->name);
        CHECK(b->geometry()->getAttribute<float>("position")->count() == a->geometry()->getAttribute<float>("position")->count());
        CHECK(b->material()->side == a->material()->side);
        const auto m = std::dynamic_pointer_cast<MeshStandardMaterial>(a->material()), n = std::dynamic_pointer_cast<MeshStandardMaterial>(b->material());
        REQUIRE(m);
        REQUIRE(n);
        CHECK(!n->map == !m->map);
        CHECK(!n->normalMap == !m->normalMap);
        CHECK(n->vertexColors == m->vertexColors);
        CHECK(n->shadowSide == m->shadowSide);
    }
    // The area lights' own quads stay hidden.
    found->traverse([&](Object3D& o) {
        if (const auto* light = o.as<RectAreaLight>()) CHECK_FALSE(light->mesh()->visible);
    });
}
