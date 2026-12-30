
#include <catch2/catch_test_macros.hpp>

#include "threepp/extras/vegetation/CanopyForest.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <cmath>
#include <vector>

using namespace threepp;

namespace {

    // Checks every switch of every LOD node under `root`, and counts them.
    int checkHysteresis(Object3D& root) {
        int switches = 0;
        root.traverse([&](Object3D& object) {
            if (auto* lod = object.as<LOD>()) {
                const auto& levels = lod->getLevels();
                for (size_t i = 1; i < levels.size(); ++i, ++switches) {
                    CAPTURE(object.name, i, levels[i].distance);
                    CHECK(levels[i].hysteresis == vegetation::kLodHysteresis);
                }
            }
        });
        return switches;
    }

}// namespace

TEST_CASE("every switch of the forest and its bushes has hysteresis", "[vegetation]") {
    const auto box = BoxGeometry::create(1.f, 1.f, 1.f);
    const auto material = MeshStandardMaterial::create();
    const vegetation::TreeVariant plain{box, box, material, material, {}, {}, 10.f};
    // A tree of needles also has close meshes, which adds a nested switch: from a stand to one pair of meshes.
    const vegetation::TreeVariant needles{box, box, material, material, box, box, 10.f};
    std::array<vegetation::SpeciesVariants, 3> species;
    for (auto& s : species) s = {{needles}, {plain}};

    std::vector<vegetation::TreeSite> sites;
    for (int i = 0; i < 20; ++i) sites.push_back({5.f * static_cast<float>(i), 5.f * static_cast<float>(i), 12.f, 12.f});

    constexpr int dim = 100;
    const terrain::HeightGrid canopy(std::vector<float>(dim * dim, 10.f), dim, 400.f);
    const terrain::HeightGrid dem(std::vector<float>(dim * dim, 50.f), dim, 400.f);
    const auto ground = [](float, float) { return 50.f; };

    // A thinned far level.
    {
        const auto forest = Group::create();
        const auto st = vegetation::buildCanopyForestLod(*forest, sites, species, nullptr, canopy, dem, ground, {});
        REQUIRE(st.l2Meshes > 0);
        REQUIRE(st.cells == 1);
        // near, far and thinned
        REQUIRE(forest->children.front()->as<LOD>()->getLevels().size() == 3);
        REQUIRE(checkHysteresis(*forest) > 2);// more than the cell's own: the needles' nested ones
    }
    // Impostors, and the canopy surface past them.
    {
        vegetation::ForestLodOptions options;
        options.farImpostors = [](const std::vector<vegetation::FarTree>&) { return Group::create(); };
        options.buildCanopyMesh = true;
        const auto forest = Group::create();
        const auto st = vegetation::buildCanopyForestLod(*forest, sites, species, material, canopy, dem, ground, options);
        REQUIRE(st.canopyTris > 0);
        // near, far, impostors and the surface
        REQUIRE(forest->children.front()->as<LOD>()->getLevels().size() == 4);
        REQUIRE(checkHysteresis(*forest) > 3);
    }
    {
        const auto bushes = Group::create();
        const auto st = vegetation::buildBushField(*bushes, sites, {plain}, ground, {});
        REQUIRE(st.cells > 0);
        REQUIRE(checkHysteresis(*bushes) == st.cells);
    }
}

// The detector's whole contract: one site per crown. A synthetic canopy height
// model with N well-separated Gaussian bumps must yield exactly N sites — not
// N·(cells per bump), which is what a naive "canopy > threshold" scan gives.
TEST_CASE("detectTreeSites finds one site per planted canopy peak", "[vegetation]") {
    constexpr int dim = 200;
    constexpr float world = 200.f;// ~1 m cells, like a 1 m DTM pack

    std::vector<float> chm(static_cast<size_t>(dim) * dim, 0.f);
    std::vector<float> dem(static_cast<size_t>(dim) * dim, 50.f);// flat, well above sea

    const int px[] = {30, 70, 110, 150};
    const int pz[] = {40, 90, 140};
    int planted = 0;
    for (int cz : pz)
        for (int cx : px) {
            ++planted;
            // sigma 2 cells: the bump falls below the 2.5 m gate ~3.3 cells out,
            // so no two bumps touch and each is the max of its own 5×5 window.
            for (int iz = cz - 8; iz <= cz + 8; ++iz)
                for (int ix = cx - 8; ix <= cx + 8; ++ix) {
                    const float d2 = static_cast<float>((ix - cx) * (ix - cx) + (iz - cz) * (iz - cz));
                    chm[static_cast<size_t>(iz) * dim + ix] += 10.f * std::exp(-d2 / 8.f);
                }
        }

    const terrain::HeightGrid canopy(chm, dim, world);
    const terrain::HeightGrid ground(dem, dim, world);

    const auto sites = vegetation::detectTreeSites(canopy, ground, {});

    REQUIRE(static_cast<int>(sites.size()) == planted);
}

// The prototypes the terrain forest instances. The needles of a spruce and the
// leaves of a birch have no map near and their colour in the vertices; far, a
// tree is a picture.
TEST_CASE("the forest's tree prototypes have sound meshes and their own colour", "[vegetation]") {
    for (const auto species : {vegetation::TreeSpecies::Spruce, vegetation::TreeSpecies::Birch}) {
        for (const bool far : {false, true}) {
            const auto variant = vegetation::makeForestTreeVariant(species, 20260905u, far);
            CAPTURE(static_cast<int>(species), far, variant.height);
            REQUIRE(variant.height > 5.f);
            for (const auto& geometry : {variant.trunkGeo, variant.leafGeo}) {
                REQUIRE(geometry);
                const auto* position = geometry->getAttribute<float>("position");
                REQUIRE(position);
                REQUIRE(position->count() > 0);
                bool finite = true;
                for (const float v : position->array()) finite = finite && std::isfinite(v);
                REQUIRE(finite);
            }
            // foliage of geometry also has the mesh that is drawn close by
            if (!far) {
                REQUIRE(variant.closeLeafGeo);
                REQUIRE(variant.closeLeafGeo->getIndex()->count() > 2 * variant.leafGeo->getIndex()->count());
                REQUIRE(!variant.leafMat->map);
                REQUIRE(variant.leafMat->vertexColors);
                REQUIRE(variant.leafGeo->hasAttribute("color"));
            } else {
                REQUIRE(!variant.closeLeafGeo);
                REQUIRE(variant.leafMat->map);
            }
        }
    }
}

TEST_CASE("every tree of the forest casts a shadow", "[vegetation]") {
    const auto box = BoxGeometry::create(1.f, 1.f, 1.f);
    const auto material = MeshStandardMaterial::create();
    const vegetation::TreeVariant cards{box, box, material, material, {}, {}, 10.f}, needles{box, box, material, material, box, box, 10.f};
    // Birches of cards beside spruces of needles, which are drawn as stands.
    const std::array<vegetation::SpeciesVariants, 3> species{{{{cards}, {cards}}, {{cards}, {cards}}, {{needles}, {cards}}}};
    std::vector<vegetation::TreeSite> sites;
    for (int i = 0; i < 20; ++i) sites.push_back({5.f * static_cast<float>(i), 0.f, i % 2 ? 10.f : 20.f, 12.f});
    const auto ground = [](float, float) { return 50.f; };
    const auto grid = terrain::HeightGrid(std::vector<float>(100 * 100, 10.f), 100, 400.f);

    const auto forest = Group::create(), levels = Group::create();
    REQUIRE(vegetation::buildCanopyForest(*forest, sites, species, ground, {}).planted == 20);
    REQUIRE(vegetation::buildCanopyForestLod(*levels, sites, species, nullptr, grid, grid, ground, {}).planted == 20);
    for (const auto& root : {forest, levels}) {
        int meshes = 0;
        root->traverseType<InstancedMesh>([&](InstancedMesh& mesh) {
            ++meshes;
            CHECK(mesh.castShadow);
            CHECK(mesh.receiveShadow);
        });
        REQUIRE(meshes > 4);
    }
}

// Past the far trees the forest is one surface. It takes their colours, and the
// species rule that planted them.
TEST_CASE("the canopy surface has the colour of the trees it stands for", "[vegetation]") {
    const auto box = BoxGeometry::create(1.f, 1.f, 1.f);
    const auto material = MeshStandardMaterial::create();
    // A far tree as the forest makes it: a white material and the colour in its
    // picture. Half of this one is cut away, and what is there does not count.
    const auto far = [&](size_t channel) {
        auto map = DataTexture::create(4, 2, 2);
        auto& texels = map->image().data<unsigned char>();
        for (size_t i = 0; i < 4; ++i) {
            for (size_t k = 0; k < 4; ++k) texels[4 * i + k] = i < 2 ? (k == channel || k == 3 ? 204 : 0) : (k == 3 ? 0 : 255);
        }
        const auto leaves = MeshStandardMaterial::create();
        leaves->map = map;
        return vegetation::TreeVariant{box, box, material, leaves, {}, {}, 10.f};
    };
    const vegetation::TreeVariant near{box, box, material, material, {}, {}, 10.f};
    // scrub red, birch green, spruce blue
    const std::array<vegetation::SpeciesVariants, 3> species{{{{near}, {far(0)}}, {{near}, {far(1)}}, {{near}, {far(2)}}}};

    constexpr int dim = 101;// a cell to the metre
    const terrain::HeightGrid dem(std::vector<float>(dim * dim, 50.f), dim, 100.f);
    const auto ground = [](float, float) { return 50.f; };
    // The brightest red, green and blue of the surface over this canopy.
    const auto surface = [&](const std::vector<float>& heights, float minElevation, float minStand, const std::shared_ptr<Texture>& grain = nullptr) {
        vegetation::ForestLodOptions options;
        options.buildCanopyMesh = true;
        options.spruceMinElevation = minElevation;
        options.spruceMinStandHeight = minStand;
        const auto forest = Group::create();
        const auto canopyMaterial = MeshStandardMaterial::create();
        canopyMaterial->map = grain;
        vegetation::buildCanopyForestLod(*forest, {{20.f, 20.f, 20.f, 20.f}}, species, canopyMaterial, terrain::HeightGrid(heights, dim, 100.f), dem, ground, options);
        auto* mesh = forest->getObjectByName("canopy_surface");
        REQUIRE(mesh != nullptr);
        const auto& colour = mesh->geometry()->getAttribute<float>("color")->array();
        std::array<float, 3> most{};
        for (size_t i = 0; i < colour.size(); ++i) most[i % 3] = std::max(most[i % 3], colour[i]);
        return most;
    };
    const float shown = 0.8f * vegetation::CanopyMeshOptions{}.texGain;

    const std::vector<float> tall(dim * dim, 20.f);
    const auto spruce = surface(tall, 0.f, 0.f);
    CHECK(spruce[0] == 0.f);
    CHECK(spruce[1] == 0.f);
    CHECK(std::abs(spruce[2] - shown) < 1e-3f);

    // The surface is drawn uncut, so a grain of leaves half white and half black
    // darkens it by half: it starts out twice as bright.
    auto grain = DataTexture::create(4, 2, 2);
    auto& texels = grain->image().data<unsigned char>();
    for (size_t i = 0; i < 16; ++i) texels[i] = i < 8 ? 255 : 0;
    CHECK(std::abs(surface(tall, 0.f, 0.f, grain)[2] - 2.f * shown) < 1e-3f);

    // The ground is at 50 m: too low here for a spruce, so these are birches.
    const auto low = surface(tall, 60.f, 0.f);
    CHECK(std::abs(low[1] - shown) < 1e-3f);
    CHECK(low[2] == 0.f);

    // A stand of twenty metres is spruce, and one such tree in the scrub is not.
    CHECK(surface(tall, 0.f, 12.f)[2] > 0.5f * shown);
    std::vector<float> lone(dim * dim, 5.f);
    lone[70 * dim + 70] = 20.f;
    CHECK(surface(lone, 0.f, 0.f)[2] > 0.5f * shown);
    const auto garden = surface(lone, 0.f, 12.f);
    CHECK(garden[0] > 0.5f * shown);
    CHECK(garden[1] > 0.5f * shown);
    CHECK(garden[2] == 0.f);
}
