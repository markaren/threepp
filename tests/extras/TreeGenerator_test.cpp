#include <catch2/catch_test_macros.hpp>

#include "threepp/extras/editor/TreeConfig.hpp"
#include "threepp/extras/vegetation/TreeGenerator.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/BoxGeometry.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::vegetation;

namespace {

    TreeParams species(int preset, unsigned int seed = 1337u) {
        TreeParams p;
        applyPreset(preset, p);
        p.seed = seed;
        return p;
    }

    size_t triangles(const BufferGeometry& g) { return static_cast<size_t>(g.getIndex()->count()) / 3; }

    // Finite vertices, and no index past the last of them.
    void requireSound(const BufferGeometry& g) {
        REQUIRE(g.getIndex() != nullptr);
        const auto* position = g.getAttribute<float>("position");
        REQUIRE(position != nullptr);
        for (const char* name : {"position", "normal", "uv"}) {
            if (!g.hasAttribute(name)) {
                REQUIRE(std::string(name) == "uv");// needles have no map
                continue;
            }
            const auto& values = g.getAttribute<float>(name)->array();
            REQUIRE(std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }));
        }
        const auto& index = g.getIndex()->array();
        REQUIRE(static_cast<int>(*std::max_element(index.begin(), index.end())) < position->count());
    }

}// namespace

TEST_CASE("every species grows a sound tree, the same one every time", "[vegetation]") {
    for (int preset = 0; preset < kTreePresetCount; ++preset) {
        const auto p = species(preset);
        TreeGenerator a(p.seed), b(p.seed);
        a.buildSkeleton(p);
        b.buildSkeleton(p);
        const auto trunk = a.makeTrunkGeometry(p), leaves = a.makeLeafGeometry(p);
        requireSound(*trunk);
        requireSound(*leaves);
        REQUIRE(trunk->getAttribute<float>("position")->array() == b.makeTrunkGeometry(p)->getAttribute<float>("position")->array());
        REQUIRE(leaves->getAttribute<float>("position")->array() == b.makeLeafGeometry(p)->getAttribute<float>("position")->array());

        TreeGenerator c(7u);
        c.buildSkeleton(species(preset, 7u));
        REQUIRE(c.makeTrunkGeometry(species(preset, 7u))->getAttribute<float>("position")->array() !=
                trunk->getAttribute<float>("position")->array());
    }
}

TEST_CASE("branches thin toward the tips and never carry a thicker one", "[vegetation]") {
    for (int preset = 0; preset < kTreePresetCount; ++preset) {
        const auto p = species(preset);
        TreeGenerator g(p.seed);
        g.buildSkeleton(p);
        for (const auto& n : g.nodes()) {
            if (n.terminal && !n.dead) REQUIRE(n.radius <= p.minBranchRadius * 1.001f);// a dead limb has broken off
            if (n.parent >= 0) REQUIRE(n.radius <= g.nodes()[static_cast<size_t>(n.parent)].radius * 1.001f);
        }
    }
}

TEST_CASE("the trunk runs to its tip however thin the branches left out", "[vegetation]") {
    const auto top = [](const std::shared_ptr<BufferGeometry>& g) {
        g->computeBoundingBox();
        return g->boundingBox->max().y;
    };
    for (int preset = 0; preset < kTreePresetCount; ++preset) {
        const auto p = species(preset);
        TreeGenerator g(p.seed);
        g.buildSkeleton(p);
        // Nothing but the trunk, and the trunk with the thickest limbs: a far level's.
        const float alone = top(g.makeTrunkGeometry(p, TreeDetail{1e6f}));
        const float distant = top(g.makeTrunkGeometry(p, TreeDetail{p.trunkRadius * 0.45f, 1.f, 0.2f, 0.35f}));
        const float full = top(g.makeTrunkGeometry(p));
        CAPTURE(preset, alone, distant, full);
        REQUIRE(distant >= alone - 0.05f * full);
        REQUIRE(alone > 0.5f * full);
        // A conifer has one leader, the top of the tree.
        if (preset == 1 || preset == 4) REQUIRE(distant > 0.95f * full);
    }
}

TEST_CASE("the levels of a tree are cheaper forms of the same tree", "[vegetation]") {
    for (int preset = 0; preset < kTreePresetCount; ++preset) {
        const auto p = species(preset);
        const auto levels = buildTreeLevels(p, makeTreeSkin(p));
        REQUIRE(levels.size() == 4);
        REQUIRE(levels[0].distance == 0.f);
        REQUIRE(levels[1].distance > 0.f);
        REQUIRE(levels[2].distance > levels[1].distance);
        REQUIRE(levels[3].distance > levels[2].distance);
        // A tree of needles is geometry one level longer, and carries no map
        // until its one picture.
        const bool needles = p.leafStyle == LeafStyle::Needle;
        for (size_t i = 0; i < levels.size(); ++i) {
            const auto& l = levels[i];
            requireSound(*l.trunk);
            requireSound(*l.foliage);
            if (needles && i < 3) {
                REQUIRE(!l.foliageMaterial->map);
                REQUIRE(l.foliageMaterial->alphaTest == 0.f);
            } else {
                REQUIRE(l.foliageMaterial->map);
            }
        }
        REQUIRE(triangles(*levels[1].foliage) < triangles(*levels[0].foliage) / 2);
        if (needles) {
            REQUIRE(levels[2].triangles() < levels[1].triangles() / 4);
            REQUIRE(levels[3].triangles() < 600);
        } else {
            REQUIRE(levels[2].triangles() < 600);
            REQUIRE(levels[3].triangles() < levels[2].triangles() / 2);
        }

        // Each stands where the full one stands. The far level is cut into a few
        // large cards, whose empty corners reach farther out than the leaves.
        Box3 full = *levels[0].foliage->boundingBox;
        REQUIRE(full.min().y > -0.1f);// no leaves under the ground
        for (size_t i = 1; i < levels.size(); ++i) {
            const Box3& box = *levels[i].foliage->boundingBox;
            const float slack = (i == 3 ? 0.25f : 0.15f) * full.max().y;
            REQUIRE(box.min().distanceTo(full.min()) < slack);
            REQUIRE(box.max().distanceTo(full.max()) < slack);
        }
    }
}

TEST_CASE("a spruce's needles are geometry, and its thinner meshes are the same crown", "[vegetation]") {
    const auto p = species(1);
    REQUIRE(p.leafStyle == LeafStyle::Needle);
    REQUIRE(makeFoliageTexture(p) == nullptr);
    REQUIRE(foliageAlphaTest(p) == 0.f);

    TreeGenerator g(p.seed);
    g.buildSkeleton(p);
    const auto full = g.makeLeafGeometry(p);
    const auto reduced = g.makeLeafGeometry(p, TreeLodOptions{}.reduced);// the cores, and a share of the shoots
    const auto stand = g.makeLeafGeometry(p, standDetail(p));             // a plate a twig
    for (const auto& mesh : {full, reduced, stand}) {
        requireSound(*mesh);
        REQUIRE(!mesh->hasAttribute("uv"));
        REQUIRE(mesh->hasAttribute("color"));// the needles' whole colour
    }
    REQUIRE(triangles(*full) > 200000);
    REQUIRE(triangles(*reduced) < triangles(*full) / 5);
    REQUIRE(triangles(*stand) < 20000);
    for (const auto& mesh : {reduced, stand}) {
        REQUIRE(mesh->boundingBox->min().distanceTo(full->boundingBox->min()) < 0.3f);
        REQUIRE(mesh->boundingBox->max().distanceTo(full->boundingBox->max()) < 0.3f);
    }

    // A shoot leaves its twig between two of the twig's nodes, and its wood is
    // inside its needles: none of it in the mesh.
    size_t shoots = 0;
    for (const auto& n : g.nodes()) {
        if (n.order < 3) continue;
        ++shoots;
        REQUIRE(n.sheathed);
        REQUIRE(n.along < 1.f);
    }
    REQUIRE(shoots > 5000);
    REQUIRE(triangles(*g.makeTrunkGeometry(p)) < 40000);
}

// One seed tells little: a slip that hits one branch in ten thousand still costs
// that tree its whole mesh, since a geometry with a NaN in it is not drawn.
TEST_CASE("no seed grows a branch without a finite radius and position", "[vegetation]") {
    for (int preset = 0; preset < kTreePresetCount; ++preset) {
        const unsigned int seeds = preset == 1 ? 200u : 12u;// the spruce's builder sets its own radii
        for (unsigned int seed = 1u; seed <= seeds; ++seed) {
            const auto p = species(preset, seed);
            TreeGenerator g(seed);
            g.buildSkeleton(p);
            const bool sound = std::all_of(g.nodes().begin(), g.nodes().end(), [](const auto& n) {
                return std::isfinite(n.radius) && std::isfinite(n.position.x) && std::isfinite(n.position.y) && std::isfinite(n.position.z);
            });
            CAPTURE(preset, seed);
            REQUIRE(sound);
        }
    }
}

TEST_CASE("a stand draws every tree once, at the level its distance asks for", "[vegetation]") {
    const auto close = MeshStandardMaterial::create(), far = MeshStandardMaterial::create();
    const auto box = BoxGeometry::create(1.f, 1.f, 1.f);
    const std::vector<TreeLevel> levels{{box, box, close, close, 0.f}, {box, box, far, far, 50.f}};
    std::vector<Matrix4> places;
    for (int x = 0; x < 10; ++x) {
        for (int z = 0; z < 10; ++z) places.push_back(Matrix4().makeTranslation(x * 23.f, 3.f, z * 17.f));
    }
    const auto stand = makeStand(levels, places, 20.f);

    PerspectiveCamera camera;
    camera.position.set(0.f, 3.f, 0.f);
    camera.updateMatrixWorld();
    stand->updateMatrixWorld(true);

    size_t trees = 0, near = 0;
    for (const auto& child : stand->children) {
        auto* cell = child->as<LOD>();
        REQUIRE(cell != nullptr);
        cell->update(camera);
        REQUIRE(cell->getLevels().size() == 2);
        const float distance = cell->position.distanceTo(camera.position);
        for (size_t i = 0; i < 2; ++i) {
            auto* group = cell->getLevels()[i].object;
            // a node's first update already holds its far level, see LOD::update
            REQUIRE(group->visible == (i == (distance >= 50.f * (1.f - kLodHysteresis) ? 1u : 0u)));
            auto* trunk = group->children.front()->as<InstancedMesh>();
            REQUIRE(trunk != nullptr);
            if (i == 0) trees += trunk->count();
            if (i == 0 && group->visible) near += trunk->count();
            // every instance stands where its tree was placed
            for (size_t k = 0; k < trunk->count(); ++k) {
                Matrix4 local;
                trunk->getMatrixAt(k, local);
                Vector3 p;
                p.setFromMatrixPosition(local).add(cell->position);
                const bool placed = std::any_of(places.begin(), places.end(), [&](const Matrix4& m) {
                    Vector3 q;
                    return q.setFromMatrixPosition(m).distanceTo(p) < 1e-3f;
                });
                REQUIRE(placed);
            }
        }
    }
    REQUIRE(trees == places.size());
    REQUIRE(near > 0);
    REQUIRE(near < places.size());
}

TEST_CASE("a tree does not flip back and forth on a switching distance", "[vegetation]") {
    const auto material = MeshStandardMaterial::create();
    const auto box = BoxGeometry::create(1.f, 1.f, 1.f);
    const auto tree = makeTree({{box, box, material, material, 0.f}, {box, box, material, material, 50.f}});
    tree->updateMatrixWorld(true);

    PerspectiveCamera camera;
    const auto levelAt = [&](float distance) {
        camera.position.set(distance, 0.f, 0.f);
        camera.updateMatrixWorld();
        tree->update(camera);
        return tree->getCurrentLevel();
    };
    REQUIRE(levelAt(10.f) == 0);
    REQUIRE(levelAt(49.f) == 0);
    REQUIRE(levelAt(51.f) == 1);
    REQUIRE(levelAt(48.f) == 1);// the far form holds down to 47.5 m
    REQUIRE(levelAt(47.f) == 0);
    REQUIRE(levelAt(49.f) == 0);
}

TEST_CASE("the editor saves every tree parameter", "[vegetation][editor]") {
    for (int preset = 0; preset < kTreePresetCount; ++preset) {
        editor::TreeConfig config;
        config.params = species(preset, 99u);
        const auto back = editor::TreeConfig::decode(config.encode());
        REQUIRE(back.has_value());
        REQUIRE(back->params == config.params);
    }
}
