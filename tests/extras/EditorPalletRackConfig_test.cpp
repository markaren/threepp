// The pallet rack as document content: its config, its generated meshes, saving and loading. Its bodies are
// PalletRackPhysics_test's.

#include <catch2/catch_test_macros.hpp>

#include "threepp/extras/editor/ObjectFactory.hpp"
#include "threepp/extras/editor/PalletRackConfig.hpp"
#include "threepp/extras/editor/SceneDocument.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <string>

using namespace threepp;
using namespace threepp::editor;

namespace {

    std::size_t instances(const Object3D& rack, const std::string& name) {

        std::size_t count = 0;
        for (const auto* child : PalletRackConfig::derivedGroup(rack)->children) {
            if (child->name == name) count += dynamic_cast<const InstancedMesh&>(*child).count();
        }
        return count;
    }

}// namespace

TEST_CASE("PalletRackConfig: userData round trip preserves every field") {

    PalletRackConfig config;
    config.bays = 7;
    config.levels = 5;
    config.bayWidth = 1.8f;
    config.depth = 0.9f;
    config.levelHeight = 1.25f;
    config.headroom = 0.3f;
    config.floorPallets = false;
    config.guards = false;
    config.fill = 0.4f;
    config.seed = 99;
    config.uprightColor = Color(0x102030);
    config.beamColor = Color(0xffee00);
    config.guardColor = Color(0x00ff7f);
    config.colliders = false;
    config.loosePallets = true;
    config.friction = 0.35f;

    auto node = Group::create();
    REQUIRE_FALSE(PalletRackConfig::isRack(*node));
    config.write(*node);
    REQUIRE(PalletRackConfig::isRack(*node));
    CHECK(PalletRackConfig::read(*node) == config);
    PalletRackConfig::erase(*node);
    CHECK_FALSE(PalletRackConfig::isRack(*node));

    // Unknown keys and unreadable values leave the defaults.
    const auto odd = PalletRackConfig::decode("bays=3;height=9;beamColor=orange;levels=many");
    PalletRackConfig expected;
    expected.bays = 3;
    CHECK(odd == expected);
}

TEST_CASE("PalletRackConfig: the generated group follows the config and stays the same node") {

    Scene scene;
    auto rack = ObjectFactory::createPalletRack(scene);
    scene.add(rack);
    CHECK(rack->name == "Pallet Rack");
    auto* group = PalletRackConfig::derivedGroup(*rack);
    REQUIRE(group);
    CHECK(instances(*rack, "uprights") == 6);

    auto helper = Object3D::create();
    rack->add(helper);
    CHECK(PalletRackConfig::rackOf(*rack) == rack.get());
    CHECK(PalletRackConfig::rackOf(*group->children.front()) == rack.get());
    CHECK(PalletRackConfig::rackOf(*helper) == nullptr);

    auto config = PalletRackConfig::read(*rack).value();
    config.bays = 4;
    config.fill = 1.f;
    config.syncDerived(*rack);
    CHECK(PalletRackConfig::derivedGroup(*rack) == group);
    CHECK(instances(*rack, "uprights") == 10);
    CHECK(instances(*rack, "pallets") == 48);
    CHECK(rack->children.size() == 2);
}

TEST_CASE("PalletRackConfig: a saved rack loads with its meshes") {

    SceneDocument authoring;
    auto rack = ObjectFactory::createPalletRack(authoring.scene());
    authoring.scene().add(rack);
    const auto config = PalletRackConfig::read(*rack).value();

    std::string error;
    const auto json = authoring.toJson(false, &error);
    REQUIRE(error.empty());

    SceneDocument loaded;
    REQUIRE(loaded.openJson(json, &error));
    const Object3D* found = nullptr;
    loaded.scene().traverse([&](Object3D& o) {
        if (PalletRackConfig::isRack(o)) found = &o;
    });
    REQUIRE(found);
    CHECK(PalletRackConfig::read(*found) == config);
    const auto& before = PalletRackConfig::derivedGroup(*rack)->children;
    REQUIRE(PalletRackConfig::derivedGroup(*found));
    const auto& after = PalletRackConfig::derivedGroup(*found)->children;
    REQUIRE(after.size() == before.size());
    for (std::size_t i = 0; i < before.size(); ++i) {
        const auto& a = dynamic_cast<const InstancedMesh&>(*before[i]);
        const auto* b = dynamic_cast<const InstancedMesh*>(after[i]);
        REQUIRE(b);
        CHECK(b->name == a.name);
        CHECK(b->count() == a.count());
        CHECK(b->geometry()->getAttribute<float>("position")->count() == a.geometry()->getAttribute<float>("position")->count());
    }
}
