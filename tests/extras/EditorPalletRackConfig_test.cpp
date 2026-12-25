// The pallet rack as document content: its config, its generated meshes, saving and loading. Its bodies are
// PalletRackPhysics_test's.

#include <catch2/catch_test_macros.hpp>

#include "threepp/extras/editor/ObjectFactory.hpp"
#include "threepp/extras/editor/PalletRackConfig.hpp"
#include "threepp/extras/editor/SceneDocument.hpp"

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <map>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::editor;

namespace {

    // The meshes of a part of a rack, one for each level of detail, the one that is drawn close to first.
    std::vector<const InstancedMesh*> levels(const Object3D& part) {

        const auto* lod = part.as<LOD>();
        if (!lod) return {&dynamic_cast<const InstancedMesh&>(part)};
        std::vector<const InstancedMesh*> out;
        for (const auto& level : lod->getLevels()) out.push_back(&dynamic_cast<const InstancedMesh&>(*level.object));
        return out;
    }

    std::size_t instances(const Object3D& rack, const std::string& name) {

        std::size_t count = 0;
        for (const auto* child : PalletRackConfig::derivedGroup(rack)->children) {
            if (child->name == name) count += levels(*child).at(0)->count();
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

    // Saved while it is far away, when it is drawn simpler.
    PerspectiveCamera camera;
    camera.position.set(0.f, 2.f, 100.f);
    camera.updateMatrixWorld();
    rack->updateMatrixWorld();
    std::map<std::string, int> triangles;
    for (auto* part : PalletRackConfig::derivedGroup(*rack)->children) {
        auto* lod = part->as<LOD>();
        if (!lod) continue;
        triangles[part->name] = levels(*part).at(0)->geometry()->getIndex()->count();
        lod->update(camera);
        REQUIRE(lod->getCurrentLevel() == 1);
    }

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
        const auto wrote = levels(*before[i]), read = levels(*after[i]);
        REQUIRE(read.size() == wrote.size());
        for (std::size_t k = 0; k < wrote.size(); ++k) {
            const auto &a = *wrote[k], &b = *read[k];
            CHECK(b.name == a.name);
            CHECK(b.count() == a.count());
            CHECK(b.geometry()->getAttribute<float>("position")->count() == a.geometry()->getAttribute<float>("position")->count());
        }
        const auto *a = before[i]->as<LOD>(), *b = after[i]->as<LOD>();
        REQUIRE(bool(a) == bool(b));
        if (!a) continue;
        CHECK(b->getLevels().at(1).distance == a->getLevels().at(1).distance);
        CHECK(read.at(0)->geometry()->getIndex()->count() > read.at(1)->geometry()->getIndex()->count());
        if (before[i]->name == "uprights") CHECK(read.at(0)->geometry()->getIndex()->count() == triangles["uprights"]);
    }
}
