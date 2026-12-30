// The rules that say which tree stands where.

#include <catch2/catch_test_macros.hpp>

#include "threepp/extras/terrain/Land.hpp"
#include "threepp/extras/vegetation/ForestPlan.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace threepp;
using namespace threepp::terrain;
using namespace threepp::vegetation;

namespace {

    Land landOf(const std::function<float(float, float)>& height, float size = 600.f) {
        const int n = static_cast<int>(size / 2.f) + 1;
        std::vector<float> h(static_cast<std::size_t>(n) * n);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) h[static_cast<std::size_t>(j) * n + i] = height(static_cast<float>(i) * 2.f - 0.5f * size, static_cast<float>(j) * 2.f - 0.5f * size);
        }
        return {std::move(h), size};
    }

    float valley(float x, float z) { return 0.22f * std::sqrt(x * x + 400.f) - 0.03f * z + 2.f * std::sin(x * 0.05f) * std::sin(z * 0.04f); }

    // The share of them that `is` holds for.
    template<class Is>
    float shareOf(const std::vector<PlannedTree>& trees, const Is& is) {
        return trees.empty() ? 0.f : static_cast<float>(std::count_if(trees.begin(), trees.end(), is)) / static_cast<float>(trees.size());
    }

    template<class Is>
    std::vector<PlannedTree> those(const std::vector<PlannedTree>& trees, const Is& is) {
        std::vector<PlannedTree> out;
        std::copy_if(trees.begin(), trees.end(), std::back_inserter(out), is);
        return out;
    }

}// namespace

TEST_CASE("A wood is the same for the same seed and another for another", "[forest]") {

    const auto land = landOf(valley);
    const auto a = planForest(land, {.seed = 2}), b = planForest(land, {.seed = 2}), c = planForest(land, {.seed = 3});
    REQUIRE(a.trees.size() > 800);
    REQUIRE(a.trees.size() == b.trees.size());
    REQUIRE(a.bushes.size() == b.bushes.size());
    bool same = true;
    for (std::size_t i = 0; i < a.trees.size(); ++i) same &= a.trees[i].foot == b.trees[i].foot && a.trees[i].species == b.trees[i].species;
    CHECK(same);
    CHECK((c.trees.size() != a.trees.size() || !(c.trees[0].foot == a.trees[0].foot)));
}

TEST_CASE("Trees stand on the ground with room between them", "[forest]") {

    const auto land = landOf(valley);
    const auto plan = planForest(land);
    float off = 0, near = 1e9f;
    for (std::size_t i = 0; i < plan.trees.size(); ++i) {
        const auto& t = plan.trees[i];
        off = std::max(off, std::abs(t.foot.y - land.heightAt(t.foot.x, t.foot.z)));
        for (std::size_t k = i + 1; k < plan.trees.size(); ++k) near = std::min(near, std::hypot(t.foot.x - plan.trees[k].foot.x, t.foot.z - plan.trees[k].foot.z));
        CHECK(t.height > 1.f);
        CHECK(t.height < 45.f);
        CHECK(t.trunk < 0.06f * t.height);
        CHECK(land.at(t.foot.x, t.foot.z).slope <= ForestRules{}.steepest);
    }
    CHECK(off < 0.05f);
    CHECK(near >= 1.19f);// two stems of one birch clump
    // Every one of them comes out in places(), and none twice.
    std::size_t count = 0;
    for (const auto species : kSpecies) {
        for (int v = 0; v < variantsOf(species); ++v) count += plan.places(species, v).size();
    }
    CHECK(count == plan.trees.size() + plan.bushes.size());
    CHECK(plan.trunks().size() == plan.trees.size());
}

TEST_CASE("Each kind has the ground it likes", "[forest]") {

    const auto land = landOf(valley, 1000.f);
    std::vector<PlannedTree> trees;// of several woods: one of them has its stands where they happen to be
    for (std::uint64_t seed = 1; seed <= 6; ++seed) {
        const auto plan = planForest(land, {.seed = seed});
        trees.insert(trees.end(), plan.trees.begin(), plan.trees.end());
    }
    const auto wetAt = [&](const PlannedTree& t) { return land.at(t.foot.x, t.foot.z).wet; };
    const auto wet = those(trees, [&](const PlannedTree& t) { return wetAt(t) > 0.6f; }), dry = those(trees, [&](const PlannedTree& t) { return wetAt(t) < 0.25f; });
    REQUIRE(wet.size() > 100);
    REQUIRE(dry.size() > 100);
    const auto is = [](Species s) { return [s](const PlannedTree& t) { return t.species == s; }; };
    CHECK(shareOf(wet, is(Species::Spruce)) > 1.5f * shareOf(dry, is(Species::Spruce)));
    CHECK(shareOf(dry, is(Species::Pine)) > 1.5f * shareOf(wet, is(Species::Pine)));
    CHECK(shareOf(trees, is(Species::Oak)) < 0.05f);// now and then one
    for (const auto s : {Species::Spruce, Species::Birch, Species::Pine}) CHECK(shareOf(trees, is(s)) > 0.12f);
}

TEST_CASE("The wood ends at the tree line and sooner on a ridge", "[forest]") {

    const auto land = landOf([](float x, float z) { return 0.3f * (x + 300.f) + 14.f * std::exp(-z * z / 900.f); });// up to 180 m, with a ridge along x
    const ForestRules rules{.treeline = 130.f, .thins = 50.f};
    const auto plan = planForest(land, rules);
    REQUIRE(plan.trees.size() > 300);
    float highest = 0, tallLow = 0, tallHigh = 0;
    int low = 0, high = 0;
    for (const auto& t : plan.trees) {
        highest = std::max(highest, t.foot.y);
        if (t.foot.y < 60.f) tallLow += t.height, ++low;
        else if (t.foot.y > 95.f) tallHigh += t.height, ++high;
    }
    CHECK(highest < 145.f);
    REQUIRE(low > 50);
    REQUIRE(high > 20);
    CHECK(tallHigh / static_cast<float>(high) < 0.8f * tallLow / static_cast<float>(low));
    std::vector<PlannedTree> trees;
    for (std::uint64_t seed = 1; seed <= 5; ++seed) {
        const auto some = planForest(land, {.seed = seed, .treeline = 130.f, .thins = 50.f});
        trees.insert(trees.end(), some.trees.begin(), some.trees.end());
    }
    const auto on = those(trees, [](const PlannedTree& t) { return std::abs(t.foot.z) < 12.f; });
    const auto beside = those(trees, [](const PlannedTree& t) { return std::abs(std::abs(t.foot.z) - 90.f) < 12.f; });// twice as wide
    const auto top = [](const std::vector<PlannedTree>& trees) {
        float out = 0;
        for (const auto& t : trees) out = std::max(out, t.foot.x);
        return out;
    };
    CHECK(top(on) < top(beside));
    CHECK(2.f * static_cast<float>(on.size()) < 0.5f * static_cast<float>(beside.size()));
}

TEST_CASE("Nothing grows on a road or in a stream, and willow and birch do beside one", "[forest]") {

    auto land = landOf(valley);
    auto ways = std::make_shared<Corridors>(valley, 2.f);
    ways->addStream({{0, 0, -290}, {0, 0, 290}}, {.width = 2.5f});
    ways->addRoad({{40, 0, -299}, {60, 0, 0}, {40, 0, 299}});
    land.lay(ways);
    const auto plan = planForest(land);
    REQUIRE(plan.trees.size() > 500);
    for (const auto* all : {&plan.trees, &plan.bushes}) {
        for (const auto& t : *all) CHECK_FALSE(ways->blocks(t.foot.x, t.foot.z, t.height));
    }
    const auto bank = those(plan.bushes, [&](const PlannedTree& t) { return land.waterDistance(t.foot.x, t.foot.z) < 9.f; });
    CHECK(bank.size() > 20);
    CHECK(shareOf(bank, [](const PlannedTree& t) { return t.species == Species::GreyWillow; }) > 0.8f);
    const auto isBirch = [](const PlannedTree& t) { return t.species == Species::Birch; };
    CHECK(shareOf(those(plan.trees, [&](const PlannedTree& t) { return land.waterDistance(t.foot.x, t.foot.z) < 10.f; }), isBirch) > shareOf(plan.trees, isBirch));
}

TEST_CASE("Models are numbered as they are planned", "[forest]") {

    CHECK_THROWS_AS(treeOf(Species::Oak, 1), std::invalid_argument);
    CHECK_THROWS_AS(treeOf(Species::Pine, -1), std::invalid_argument);
    CHECK(treeOf(Species::Spruce, 0).seed != treeOf(Species::Spruce, 1).seed);
    CHECK(treeOf(Species::Spruce, 0).leafStyle == LeafStyle::Needle);
    CHECK(treeOf(Species::Hazel, 0).branchingMode == BranchingMode::Bush);
    CHECK_THROWS_AS(planForest(landOf(valley), {.spacing = 0.f}), std::invalid_argument);
}
