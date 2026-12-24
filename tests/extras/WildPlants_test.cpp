#include <catch2/catch_test_macros.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/vegetation/WildPlants.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/Quaternion.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::vegetation;

namespace {

    Vector3 at(const std::vector<float>& a, unsigned int i) {
        return {a[3 * i], a[3 * i + 1], a[3 * i + 2]};
    }

    size_t triangles(const BufferGeometry& g) {
        return g.getIndex()->count() / 3;
    }

    std::string name(WildPlant plant, int level) {
        return "plant " + std::to_string(static_cast<int>(plant)) + ", level " + std::to_string(level);
    }

    struct Mass {
        Vector3 areaVector;// summed over the triangles
        Vector3 centre;    // of the area
        float area = 0.f;
        float reach = 0.f;// the farthest from the axis
    };

    Mass massOf(const BufferGeometry& g) {
        const auto& position = g.getAttribute<float>("position")->array();
        const auto& index = g.getIndex()->array();
        Mass m;
        for (size_t t = 0; t + 2 < index.size(); t += 3) {
            const Vector3 a = at(position, index[t]), b = at(position, index[t + 1]), c = at(position, index[t + 2]);
            const Vector3 v = Vector3().crossVectors(b - a, c - a);
            const float area = v.length();
            m.areaVector += v;
            m.centre += (a + b + c) * (area / 3.f);
            m.area += area;
            m.reach = std::max(m.reach, std::hypot(a.x, a.z));
        }
        m.centre *= 1.f / m.area;
        return m;
    }

}// namespace

TEST_CASE("a wild plant stands on its foot, one of its own for every seed") {

    for (const auto plant : wildPlants) {
        for (int level = 0; level < kWildPlantLevels; ++level) {
            INFO(name(plant, level));
            const auto a = makeWildPlant(plant, 1, level);
            const auto& position = a->getAttribute<float>("position")->array();
            CHECK(position == makeWildPlant(plant, 1, level)->getAttribute<float>("position")->array());
            CHECK(position != makeWildPlant(plant, 2, level)->getAttribute<float>("position")->array());
            a->computeBoundingBox();
            CHECK(a->boundingBox->min().y > -0.1f);
            CHECK(a->boundingBox->min().y < 0.1f);
            CHECK(a->boundingBox->max().y > (plant == WildPlant::Moss || plant == WildPlant::FeatherMoss ? 0.02f : plant == WildPlant::WoodSorrel ? 0.05f : 0.1f));
            CHECK(a->boundingBox->max().y < 1.7f);
        }
    }
}

TEST_CASE("a wild plant's vertices are finite and its normals of length one") {

    for (const auto plant : wildPlants) {
        for (int level = 0; level < kWildPlantLevels; ++level) {
            const int seeds = level < 2 ? 4 : 100;
            for (int seed = 0; seed < seeds; ++seed) {
                const auto g = makeWildPlant(plant, seed, level);
                const auto& position = g->getAttribute<float>("position")->array();
                const auto& normal = g->getAttribute<float>("normal")->array();
                const auto& color = g->getAttribute<float>("color")->array();
                bool good = position.size() == normal.size() && position.size() == color.size();
                for (unsigned int i = 0; good && i < position.size() / 3; ++i) {
                    good = std::isfinite(at(position, i).lengthSq()) && std::abs(at(normal, i).length() - 1.f) < 1e-3f &&
                           color[3 * i] > 0.f && color[3 * i] < 1.f;
                }
                INFO(name(plant, level) << ", seed " << seed);
                REQUIRE(good);
            }
        }
    }
}

TEST_CASE("a leaf shows from both sides") {

    // Either the material shows a sheet from both sides, or the leaf has two faces: what its front adds to the sum of the area
    // vectors, its back takes away. The moss and the sedge stand on a mound that is open underneath.
    for (const auto plant : wildPlants) {
        if (makeWildPlantMaterial(plant)->side == Side::Double || plant == WildPlant::Moss || plant == WildPlant::SedgeTussock) continue;
        for (int level = 0; level < kWildPlantLevels; ++level) {
            const Mass m = massOf(*makeWildPlant(plant, 3, level));
            INFO(name(plant, level));
            CHECK(m.areaVector.length() < 0.02f * m.area);
        }
    }
    // Two faces in one place, shown from both sides, would flicker.
    CHECK(makeWildPlantMaterial(WildPlant::Grass)->side == Side::Front);
    CHECK(makeWildPlantMaterial(WildPlant::Bilberry)->side == Side::Double);
    CHECK(makeWildPlantMaterial(WildPlant::Bilberry)->vertexColors);
}

TEST_CASE("a wild plant's levels are one plant, each much lighter than the last") {

    for (const auto plant : wildPlants) {
        for (int seed = 0; seed < 3; ++seed) {
            const auto near = makeWildPlant(plant, seed, 0);
            const Mass full = massOf(*near);
            near->computeBoundingBox();
            const float height = near->boundingBox->max().y;
            size_t before = triangles(*near);
            for (int level = 1; level < kWildPlantLevels; ++level) {
                const auto g = makeWildPlant(plant, seed, level);
                g->computeBoundingBox();
                INFO(name(plant, level) << ", seed " << seed);
                CHECK(triangles(*g) < before);
                before = triangles(*g);
                // The far moss leaves out the thin stalks that stand over its cushion.
                CHECK(g->boundingBox->max().y > 0.65f * height);
                CHECK(g->boundingBox->max().y < 1.3f * height);
                // The pieces are thinned evenly: no side of the plant is left bare. The last level has a handful.
                const Mass m = massOf(*g);
                CHECK(std::hypot(m.centre.x - full.centre.x, m.centre.z - full.centre.z) < (level < 3 ? 0.2f : 0.3f) * full.reach);
            }
            CHECK(before < 1000);
        }
    }
}

TEST_CASE("a stand holds so many plants, all within its radius") {

    for (const auto plant : wildPlants) {
        INFO(name(plant, 3));
        size_t most = 0;
        float reach = 0.f;
        for (int k = 0; k < 3; ++k) {
            const auto one = makeWildPlant(plant, 6 + k, 3);
            most = std::max(most, triangles(*one));
            reach = std::max(reach, massOf(*one).reach);
        }
        const auto stand = makeWildPlantStand(plant, 2, 12, 0.8f);
        const Mass m = massOf(*stand);
        CHECK(triangles(*stand) > 6 * most);
        CHECK(triangles(*stand) <= 12 * most);
        CHECK(m.reach > 0.5f);
        CHECK(m.reach < 0.8f + 1.15f * reach + 1e-4f);
        CHECK(std::hypot(m.centre.x, m.centre.z) < 0.25f);
        const auto& normal = stand->getAttribute<float>("normal")->array();
        for (unsigned int i = 0; i < normal.size() / 3; ++i) REQUIRE(std::abs(at(normal, i).length() - 1.f) < 1e-3f);
        CHECK(triangles(*makeWildPlantStand(plant, 2, 1, 0.8f)) == triangles(*makeWildPlant(plant, 6, 3)));
    }
}

TEST_CASE("merged plants stand where the single ones do, and are the same") {

    for (const auto plant : wildPlants) {
        INFO(name(plant, 3));
        std::vector<WildPlantPlace> places(3);
        for (int i = 0; i < 3; ++i) {
            places[i].seed = i % 2;
            Quaternion q;
            q.setFromAxisAngle({0.f, 1.f, 0.f}, 0.4f + 1.9f * static_cast<float>(i));
            const float size = 0.8f + 0.2f * static_cast<float>(i);
            places[i].at.compose({0.7f * static_cast<float>(i), 0.1f, -0.3f * static_cast<float>(i)}, q, {size, size, size});
        }
        const auto merged = mergeWildPlants(plant, places);
        const auto& position = merged->getAttribute<float>("position")->array();
        const auto& normal = merged->getAttribute<float>("normal")->array();
        const auto& color = merged->getAttribute<float>("color")->array();
        const auto& index = merged->getIndex()->array();
        unsigned int v = 0;
        size_t k = 0;
        bool same = true;
        for (const auto& [seed, at_] : places) {
            const auto one = makeWildPlant(plant, seed, 3);
            const auto& p = one->getAttribute<float>("position")->array();
            const auto& n = one->getAttribute<float>("normal")->array();
            const auto& c = one->getAttribute<float>("color")->array();
            REQUIRE(position.size() >= 3 * v + p.size());
            REQUIRE(index.size() >= k + one->getIndex()->array().size());
            for (const unsigned int i : one->getIndex()->array()) same = same && index[k++] == v + i;
            for (unsigned int i = 0; i < p.size() / 3; ++i, ++v) {
                same = same && at(position, v).distanceTo(at(p, i).applyMatrix4(at_)) < 1e-5f &&
                       at(normal, v).distanceTo(at(n, i).transformDirection(at_)) < 1e-4f && at(color, v).distanceTo(at(c, i)) < 1e-6f;
            }
        }
        CHECK(same);
        CHECK(position.size() == 3 * static_cast<size_t>(v));
        CHECK(index.size() == k);
    }
    CHECK(mergeWildPlants(WildPlant::Grass, {})->getIndex()->count() == 0);
}

TEST_CASE("a wild plant's levels change farther and farther off") {

    for (const auto plant : wildPlants) {
        const auto d = wildPlantDistances(plant);
        CHECK(d[0] > 1.f);
        CHECK(d[1] > 1.5f * d[0]);
        CHECK(d[2] > 1.5f * d[1]);
    }
}

TEST_CASE("what a level leaves out moves nothing else of the plant") {

    // How far off, at most, a point of `a` is from the nearest of `b` (m).
    const auto astray = [](const std::vector<Vector3>& a, const std::vector<Vector3>& b) {
        float most = 0.f;
        for (const auto& p : a) {
            float nearest = 1e9f;
            for (const auto& q : b) nearest = std::min(nearest, p.distanceToSquared(q));
            most = std::max(most, nearest);
        }
        return std::sqrt(most);
    };
    const auto points = [](const BufferGeometry& g, bool white) {
        const auto& position = g.getAttribute<float>("position")->array();
        const auto& color = g.getAttribute<float>("color")->array();
        std::vector<Vector3> found;
        for (unsigned int i = 0; i < position.size() / 3; ++i) {
            if (!white || (color[3 * i] > 0.45f && color[3 * i + 1] > 0.45f && color[3 * i + 2] > 0.35f)) found.push_back(at(position, i));
        }
        return found;
    };

    // The plants whose near levels draw parts, flowers and hairs and tassels, that a far one leaves out before it goes on.
    struct Switch {
        WildPlant plant;
        int to;
        bool white;// only the flowers
        float within;
    };
    for (const auto& s : {Switch{WildPlant::CowParsley, 2, true, 0.04f}, Switch{WildPlant::CowParsley, 3, true, 0.05f},
                          Switch{WildPlant::CottonGrass, 1, true, 0.014f}, Switch{WildPlant::Nettle, 2, false, 0.035f}}) {
        for (int seed = 1; seed <= 4; ++seed) {
            const auto before = points(*makeWildPlant(s.plant, seed, s.to - 1), s.white), after = points(*makeWildPlant(s.plant, seed, s.to), s.white);
            INFO(name(s.plant, s.to) << ", seed " << seed);
            REQUIRE(!before.empty());
            REQUIRE(!after.empty());
            CHECK(astray(after, before) < s.within);
            if (s.white) CHECK(astray(before, after) < s.within);
        }
    }
}
