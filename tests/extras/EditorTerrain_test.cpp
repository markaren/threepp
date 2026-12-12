// Terrains in a scene together: a duplicate starts out sharing the original's
// geometry and albedo map, and sculpting writes both in place.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "threepp/extras/editor/TerrainConfig.hpp"
#include "threepp/extras/editor/TerrainSculpt.hpp"
#include "threepp/loaders/ObjectExporter.hpp"
#include "threepp/loaders/ObjectLoader.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/Texture.hpp"

#include <filesystem>
#include <memory>
#include <vector>

using namespace threepp;
using namespace threepp::editor;

namespace {

    TerrainConfig smallConfig() {

        auto config = TerrainConfig::makeDefault();
        config.params.resolution = 32;
        return config;
    }

    std::shared_ptr<Mesh> makeTerrain(const TerrainConfig& config) {

        const auto bake = config.bake();
        auto mesh = Mesh::create(bake.geometry, MeshStandardMaterial::create());
        config.write(*mesh);
        TerrainConfig::applyAlbedo(*mesh, bake.albedo, bake.dim);
        return mesh;
    }

    // As EditorApp::duplicateSelected: a clone with materials of its own.
    std::shared_ptr<Mesh> duplicate(Mesh& mesh) {

        auto copy = mesh.clone<Mesh>();
        copy->setMaterial(mesh.material()->clone());
        return copy;
    }

    std::vector<unsigned char> albedoOf(const Object3D& object) {

        return TerrainConfig::albedoTexture(object)->image().data<unsigned char>();
    }

    // One stroke of the raise brush, press to release, as the viewport does it.
    void sculpt(Mesh& mesh, const TerrainConfig& config) {

        TerrainConfig::ownGeometry(mesh);

        const auto lattice = TerrainLattice::of(*mesh.geometry(), config.dim());
        REQUIRE(lattice.valid());
        auto heights = TerrainConfig::heightsOf(*mesh.geometry());

        TerrainBrush brush;
        brush.kind = TerrainBrush::Kind::Raise;
        brush.radius = config.params.worldSize * 0.25f;
        brush.strength = 400.f;
        const auto touched = TerrainSculpt::apply(heights, lattice, brush, 0.f, 0.f, 0.1f, 0.f);
        REQUIRE_FALSE(touched.empty());

        TerrainSculpt::refresh(*mesh.geometry(), heights, lattice, touched);
        TerrainConfig::applyAlbedo(mesh, config.bakeAlbedo(config.fieldOf(*mesh.geometry(), heights)), config.dim());
    }

}// namespace

TEST_CASE("Sculpting a duplicated terrain leaves the original as it was", "[editor]") {

    const auto config = smallConfig();
    auto scene = Scene::create();
    auto original = makeTerrain(config);
    scene->add(original);
    auto copy = duplicate(*original);
    scene->add(copy);
    REQUIRE(copy->geometry() == original->geometry());

    const auto heights = TerrainConfig::heightsOf(*original->geometry());
    const auto albedo = albedoOf(*original);

    // whichever of the two is sculpted, the other does not move
    auto& sculpted = GENERATE(false, true) ? *original : *copy;
    auto& other = &sculpted == copy.get() ? *original : *copy;
    sculpt(sculpted, config);

    CHECK(TerrainConfig::heightsOf(*sculpted.geometry()) != heights);
    CHECK(albedoOf(sculpted) != albedo);
    CHECK(TerrainConfig::heightsOf(*other.geometry()) == heights);
    CHECK(albedoOf(other) == albedo);
}

TEST_CASE("A terrain of its own is sculpted in place", "[editor]") {

    const auto config = smallConfig();
    auto scene = Scene::create();
    auto terrain = makeTerrain(config);
    scene->add(terrain);

    const auto geometry = terrain->geometry();
    const auto texture = TerrainConfig::albedoTexture(*terrain);
    sculpt(*terrain, config);

    // the renderer's buffers and texture stay the ones it has
    CHECK(terrain->geometry() == geometry);
    CHECK(TerrainConfig::albedoTexture(*terrain) == texture);
}

TEST_CASE("Two terrains that share their surface in a saved document come apart when one is sculpted", "[editor]") {

    const auto config = smallConfig();
    auto scene = Scene::create();
    auto original = makeTerrain(config);
    original->name = "original";
    scene->add(original);
    auto copy = duplicate(*original);
    copy->name = "copy";
    scene->add(copy);

    const auto file = std::filesystem::temp_directory_path() / "threepp_terrain_pair.tpz";
    ObjectExporter().save(*scene, file);
    auto loaded = ObjectLoader().load(file);
    REQUIRE(loaded);

    auto* first = loaded->getObjectByName<Mesh>("original");
    auto* second = loaded->getObjectByName<Mesh>("copy");
    REQUIRE(first);
    REQUIRE(second);
    const auto heights = TerrainConfig::heightsOf(*first->geometry());

    sculpt(*second, config);
    CHECK(TerrainConfig::heightsOf(*first->geometry()) == heights);
    CHECK(TerrainConfig::heightsOf(*second->geometry()) != heights);

    // and the next save has the sculpted surface's colours, not the picture
    // the archive was opened with
    const auto painted = albedoOf(*second);
    ObjectExporter().save(*loaded, file);
    auto again = ObjectLoader().load(file);
    REQUIRE(again);
    CHECK(albedoOf(*again->getObjectByName<Mesh>("copy")) == painted);
    CHECK(albedoOf(*again->getObjectByName<Mesh>("original")) == albedoOf(*first));
    std::filesystem::remove(file);
}
