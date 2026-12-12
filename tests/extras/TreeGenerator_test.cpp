#include <catch2/catch_test_macros.hpp>

#include "threepp/extras/editor/TreeConfig.hpp"
#include "threepp/extras/vegetation/TreeGenerator.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"

#include <algorithm>
#include <cmath>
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

TEST_CASE("the levels of a tree are cheaper forms of the same tree", "[vegetation]") {
    for (int preset = 0; preset < kTreePresetCount; ++preset) {
        const auto p = species(preset);
        const auto levels = buildTreeLevels(p, makeTreeSkin(p));
        REQUIRE(levels.size() == 4);
        REQUIRE(levels[0].distance == 0.f);
        REQUIRE(levels[1].distance > 0.f);
        REQUIRE(levels[2].distance > levels[1].distance);
        REQUIRE(levels[3].distance > levels[2].distance);
        for (const auto& l : levels) {
            requireSound(*l.trunk);
            requireSound(*l.foliage);
            REQUIRE(l.foliageMaterial->map);
        }
        REQUIRE(triangles(*levels[1].foliage) < triangles(*levels[0].foliage) / 2);
        REQUIRE(levels[2].triangles() < 600);
        REQUIRE(levels[3].triangles() < levels[2].triangles() / 2);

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

TEST_CASE("the editor saves every tree parameter", "[vegetation][editor]") {
    for (int preset = 0; preset < kTreePresetCount; ++preset) {
        editor::TreeConfig config;
        config.params = species(preset, 99u);
        const auto back = editor::TreeConfig::decode(config.encode());
        REQUIRE(back.has_value());
        REQUIRE(back->params == config.params);
    }
}
