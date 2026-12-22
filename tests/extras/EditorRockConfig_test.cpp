// The generated rock as document content: its config, its generated meshes, saving and loading. Its bodies
// are RockPhysics_test's.

#include <catch2/catch_test_macros.hpp>

#include "threepp/extras/editor/RockConfig.hpp"
#include "threepp/extras/editor/SceneDocument.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/Texture.hpp"

#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::editor;

namespace {

    RockConfig small() {

        RockConfig c;
        c.size = 0.4f;
        c.textureSize = 64;
        return c;
    }

    const std::vector<float>& finest(const Object3D& rock) {

        return RockConfig::derived(rock)->getLevels().front().object->geometry()->getAttribute<float>("position")->array();
    }

}// namespace

TEST_CASE("RockConfig: userData round trip preserves every field") {

    RockConfig config;
    config.shape = terrain::RockShape::Outcrop;
    config.stone = terrain::Stone::Sandstone;
    config.seed = 99;
    config.size = 4.25f;
    config.wear = 0.1f;
    config.weathering = 0.2f;
    config.coarseness = 0.3f;
    config.moss = 0.45f;
    config.lichen = 0.55f;
    config.textureSize = 512;
    config.loose = true;
    config.colliders = false;
    config.friction = 0.35f;

    auto node = Group::create();
    REQUIRE_FALSE(RockConfig::isRock(*node));
    config.write(*node);
    REQUIRE(RockConfig::isRock(*node));
    CHECK(RockConfig::read(*node) == config);
    RockConfig::erase(*node);
    CHECK_FALSE(RockConfig::isRock(*node));

    // Unknown keys and unreadable values leave the defaults.
    const auto odd = RockConfig::decode("shape=slab;colour=red;stone=cheese;size=big");
    RockConfig expected;
    expected.shape = terrain::RockShape::Slab;
    CHECK(odd == expected);

    // The defaults are the generator's.
    terrain::RockParams params;
    params.seed = 1;
    CHECK(RockConfig{}.params() == params);
    CHECK(RockConfig{}.dress(terrain::RockLook::Mossy).params() == params.dress(terrain::RockLook::Mossy));
}

TEST_CASE("RockConfig: the generated node follows the config and stays the same") {

    auto rock = Group::create();
    auto config = small();
    config.write(*rock);
    config.syncDerived(*rock);
    auto* node = RockConfig::derived(*rock);
    REQUIRE(node);
    CHECK(node->getLevels().size() == 4);
    CHECK(node->children.size() == 4);
    CHECK(node->position.y == 0.f);

    auto helper = Object3D::create();
    rock->add(helper);
    CHECK(RockConfig::rockOf(*rock) == rock.get());
    CHECK(RockConfig::rockOf(*node->children.front()) == rock.get());
    CHECK(RockConfig::rockOf(*helper) == nullptr);

    // Loose, it is the same rock with its underside at the origin.
    const auto before = finest(*rock);
    config.loose = true;
    config.place(*rock);
    CHECK(node->position.y > 0.f);
    CHECK(finest(*rock) == before);
    config.loose = false;
    config.place(*rock);
    CHECK(node->position.y == 0.f);

    config.size = 0.8f;
    config.syncDerived(*rock);
    CHECK(RockConfig::derived(*rock) == node);
    CHECK(node->getLevels().size() == 5);
    CHECK(node->children.size() == 5);
    CHECK(rock->children.size() == 2);
    CHECK(finest(*rock) != before);
}

TEST_CASE("RockConfig: a saved rock loads with its meshes and textures") {

    SceneDocument authoring;
    auto rock = Group::create();
    auto config = small();
    config.loose = true;
    config.write(*rock);
    config.syncDerived(*rock);
    authoring.scene().add(rock);

    std::string error;
    const auto json = authoring.toJson(false, &error);
    REQUIRE(error.empty());

    SceneDocument loaded;
    REQUIRE(loaded.openJson(json, &error));
    const Object3D* found = nullptr;
    loaded.scene().traverse([&](Object3D& o) {
        if (RockConfig::isRock(o)) found = &o;
    });
    REQUIRE(found);
    CHECK(RockConfig::read(*found) == config);
    const auto* a = RockConfig::derived(*rock);
    const auto* b = RockConfig::derived(*found);
    REQUIRE(b);
    CHECK(b->position.y == a->position.y);
    REQUIRE(b->getLevels().size() == a->getLevels().size());
    Material* material = nullptr;
    for (std::size_t i = 0; i < a->getLevels().size(); ++i) {
        CHECK(b->getLevels()[i].distance == a->getLevels()[i].distance);
        const auto* mesh = b->getLevels()[i].object->as<Mesh>();
        REQUIRE(mesh);
        CHECK(mesh->geometry()->getIndex()->count() == a->getLevels()[i].object->geometry()->getIndex()->count());
        if (material) CHECK(mesh->material().get() == material);
        material = mesh->material().get();
    }
    CHECK(finest(*found) == finest(*rock));
    auto* standard = material->as<MeshStandardMaterial>();
    REQUIRE(standard);
    REQUIRE(standard->map);
    REQUIRE(standard->normalMap);
    CHECK(standard->map->image().width() == 64);
}
