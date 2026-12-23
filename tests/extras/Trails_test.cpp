// The walkways and the forest trails of Corridors.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "CorridorsTesting.hpp"

#include "threepp/extras/terrain/Corridors.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Group.hpp"

#include <limits>
#include <stdexcept>

using namespace threepp;
using namespace threepp::terrain;
using namespace threepp::terrain::testing;
using Catch::Matchers::WithinAbs;

namespace {

    float toLine(const std::vector<Vector3>& line, float x, float z) {
        float nearest = 1e9f;
        for (std::size_t i = 1; i < line.size(); ++i) {
            const float ux = line[i].x - line[i - 1].x, uz = line[i].z - line[i - 1].z;
            const float t = std::clamp(((x - line[i - 1].x) * ux + (z - line[i - 1].z) * uz) / std::max(ux * ux + uz * uz, 1e-9f), 0.f, 1.f);
            nearest = std::min(nearest, std::hypot(x - line[i - 1].x - ux * t, z - line[i - 1].z - uz * t));
        }
        return nearest;
    }

    float lengthOf(const std::vector<Vector3>& line) {
        float out = 0;
        for (std::size_t i = 1; i < line.size(); ++i) out += std::hypot(line[i].x - line[i - 1].x, line[i].z - line[i - 1].z);
        return out;
    }

    // How steep each stretch of `run` metres is on the whole, from the least to the most.
    std::vector<float> grades(const std::vector<Vector3>& line, float run) {
        std::vector<float> out;
        const auto n = static_cast<std::size_t>(std::lround(run / (lengthOf(line) / static_cast<float>(line.size() - 1))));
        for (std::size_t i = n; i < line.size(); ++i) out.push_back(std::abs(line[i].y - line[i - n].y) / run);
        std::ranges::sort(out);
        return out;
    }

    // A wood with a tree to every 14 m2 or so.
    std::vector<Vector3> wood(float half) {
        std::vector<Vector3> out;
        math::Rng rng(3);
        for (int i = 0; i < 40000; ++i) {
            const Vector3 p(rng.nextFloat(-half, half), 0.f, rng.nextFloat(-half, half));
            if (std::ranges::none_of(out, [&](const Vector3& q) { return std::hypot(p.x - q.x, p.z - q.z) < 3.1f; })) out.push_back(p);
        }
        return out;
    }

    int zebras(const Corridors& land) {
        const auto built = land.build();
        int stripes = 0;
        for (auto* m : named(*built, "road marks")) stripes += static_cast<int>(m->geometry()->getIndex()->count());
        return stripes;
    }

}// namespace

TEST_CASE("A walkway gives way to a road, whichever was added first", "[corridors][walkway]") {

    const std::vector<Vector3> street{{-100, 0, 5}, {0, 0, 0}, {100, 0, 10}}, path{{20, 0, -70}, {0, 0, 0}, {-25, 0, 80}};
    RoadOptions road;
    road.speedLimit = 50;
    Corridors one(hills), other(hills), alone(hills);
    const int r1 = one.addRoad(street, road), w1 = one.addWalkway(path);
    const int w2 = other.addWalkway(path), r2 = other.addRoad(street, road);
    alone.addRoad(street, road);

    // The road is as if there were none, and the walkway comes level with it.
    const auto a = one.centreline(r1), b = other.centreline(r2), c = alone.centreline(0);
    REQUIRE(a.size() == c.size());
    REQUIRE(b.size() == c.size());
    float off = 0;
    for (std::size_t i = 0; i < c.size(); ++i) off = std::max({off, a[i].distanceTo(c[i]), b[i].distanceTo(c[i])});
    CHECK(off < 1e-3f);
    const auto p = one.centreline(w1), q = other.centreline(w2);
    CHECK_THAT(lengthOf(p), WithinAbs(lengthOf(q), 0.01));
    CHECK(lengthOf(p) > 140.f);
}

TEST_CASE("There is a zebra crossing where a walkway goes over a slow road with asphalt", "[corridors][walkway]") {

    const auto marks = [](RoadOptions road, WalkwayOptions walkway, bool isAcross = true) {
        Corridors land(flat);
        land.addRoad({{-60, 0, 0}, {60, 0, 0}}, road);
        land.addWalkway({{4, 0, -40}, {0, 0, isAcross ? 40.f : -2.f}}, walkway);
        return zebras(land);
    };
    RoadOptions slow, fast, gravel;
    slow.speedLimit = 50;
    fast.speedLimit = 60;
    gravel.speedLimit = 50;
    gravel.gravel = true;
    CHECK(marks(slow, {}) > 0);
    CHECK(marks(slow, {.gravel = true}) > 0);
    CHECK(marks(slow, {.crossings = false}) == 0);
    CHECK(marks(fast, {}) == 0);
    CHECK(marks(gravel, {}) == 0);
    CHECK(marks(slow, {}, false) == 0);// it ends there
}

TEST_CASE("A walkway is no steeper than it may be", "[corridors][walkway]") {

    Corridors land(hills);
    const int gentle = land.addWalkway({{-120, 0, -100}, {-60, 0, 20}, {40, 0, 60}, {130, 0, 20}});
    const int chair = land.addWalkway({{-120, 0, 110}, {0, 0, 130}, {130, 0, 100}}, {.maxGrade = 0.05f});
    CHECK(grades(land.centreline(gentle), 3.f).back() < 1.03f / 12.f);
    CHECK(grades(land.centreline(chair), 3.f).back() < 0.052f);
    CHECK_FALSE(land.blocks(-60, 45, 10.f));
    const Vector3 on = land.centreline(gentle)[60];
    CHECK(land.blocks(on.x, on.z, 0.2f));
}

TEST_CASE("A trail goes round the trees", "[corridors][trail]") {

    const auto trees = wood(60.f);
    INFO(trees.size() << " trees");
    Corridors land(hills);
    const int number = land.addTrail({{-50, 0, -40}, {10, 0, 5}, {45, 0, 48}}, {.trees = trees});
    const auto line = land.trail(number);
    CHECK_THAT(line.front().x, WithinAbs(-50, 1e-3));
    CHECK_THAT(line.back().z, WithinAbs(48, 1e-3));
    CHECK(toLine(line, 10, 5) < 1.f);
    int close = 0, felled = 0;
    for (const auto& t : trees) {
        if (std::hypot(t.x - 10.f, t.z - 5.f) < 2.f || std::hypot(t.x + 50.f, t.z + 40.f) < 2.f || std::hypot(t.x - 45.f, t.z - 48.f) < 2.f) continue;// it was told to go here
        close += toLine(line, t.x, t.z) < 0.9f;
        felled += land.blocks(t.x, t.z, 10.f);
    }
    CHECK(close == 0);
    CHECK(felled == 0);
    // It winds, but it gets there.
    CHECK(lengthOf(line) < 1.45f * (std::hypot(60.f, 45.f) + std::hypot(35.f, 43.f)));
}

TEST_CASE("A trail goes along a slope and not straight up it", "[corridors][trail]") {

    Corridors land(hillside);
    const auto up = land.trail(land.addTrail({{0, 0, -30}, {10, 0, 30}}));
    const float rise = std::abs(up.back().y - up.front().y);
    CHECK(rise > 30.f);
    CHECK(lengthOf(up) > 0.9f * rise / 0.2f);
    const auto g = grades(up, 4.f);
    INFO("steepest " << g.back() << ", nine tenths below " << g[g.size() * 9 / 10]);
    CHECK(g[g.size() * 9 / 10] < 0.26f);// of 0.58
    CHECK(g.back() < 0.36f);
}

TEST_CASE("Without wandering a trail goes evenly through its points", "[corridors][trail]") {

    Corridors land(hills);
    const std::vector<Vector3> points{{-40, 0, 0}, {-10, 0, 12}, {20, 0, 4}, {50, 0, 20}};
    const auto line = land.trail(land.addTrail(points, {.wander = 0.f}));
    for (const auto& p : points) CHECK(toLine(line, p.x, p.z) < 0.1f);
}

TEST_CASE("No ground shows through a trail and it does not stand above the ground", "[corridors][trail]") {

    const auto height = GENERATE(as<Height>{}, hills, hillside);
    const int cells = GENERATE(160, 68);
    INFO((height == hills ? "hills, " : "hillside, ") << cells << " cells across");
    const auto terrain = terrainOf(height, cells, 160.f);
    Corridors land(*terrain);
    const auto trees = wood(60.f);
    land.addTrail({{-50, 0, -20}, {45, 0, 30}}, {.trees = trees});
    land.addTrail({{-30, 0, 40}, {50, 0, -35}}, {.width = 1.4f, .trees = trees});// they cross
    land.shape(*terrain);
    CHECK(watertight(*terrain->geometry(), 80.f));

    const Seen ground(*terrain);
    const auto built = land.build();
    REQUIRE(named(*built, "trail surface").size() == 2);
    REQUIRE_FALSE(named(*built, "trail roots").empty());
    int through = 0, checked = 0;
    float highest = 0, down = 0;
    std::vector<float> gap;
    for (auto* mesh : named(*built, "trail surface")) {
        const auto g = mesh->geometry();
        const auto *p = g->getAttribute<float>("position"), *uv = g->getAttribute<float>("uv");
        const auto& index = g->getIndex()->array();
        for (std::size_t t = 0; t + 2 < index.size(); t += 3) {
            float x = 0, y = 0, z = 0, u = 0;
            for (int k = 0; k < 3; ++k) {
                x += p->getX(index[t + k]) / 3.f;
                y += p->getY(index[t + k]) / 3.f;
                z += p->getZ(index[t + k]) / 3.f;
                u += uv->getX(index[t + k]) / 3.f;
            }
            const float above = y - ground.at(x, z).first, aside = std::abs(u - 0.5f);
            ++checked;
            if (aside < 0.36f) through += above < 0.f;// where the picture has earth all over
            if (aside > 0.36f && aside < 0.42f) gap.push_back(above);// and where it ends
            highest = std::max(highest, above);
        }
        down += static_cast<float>(Seen(*mesh).down);
    }
    INFO("terrain of " << terrain->geometry()->getIndex()->count() / 3 << " triangles");
    std::ranges::sort(gap);
    INFO(checked << " triangles, " << through << " under the ground, at most " << highest << " over it, " << gap.back() << " at the edge, folded " << down);
    CHECK(through <= checked / 1000);
    CHECK(gap[gap.size() * 98 / 100] < 0.025f);
    CHECK(gap.back() < 0.05f);
    CHECK(highest < 0.07f);
    CHECK(down < 0.05f);
}

TEST_CASE("Ground beside a trail is as it was", "[corridors][trail]") {

    Corridors land(hills);
    const auto line = land.trail(land.addTrail({{-60, 0, -30}, {60, 0, 40}}));
    int beside = 0;
    float most = 0, step = 0;
    for (float z = -60; z <= 60; z += 0.9f) {
        for (float x = -70; x <= 70; x += 0.9f) {
            const float moved = std::abs(land.heightAt(x, z) - hills(x, z));
            if (toLine(line, x, z) > 2.8f) beside += moved != 0.f;
            most = std::max(most, moved);
        }
    }
    CHECK(beside == 0);
    CHECK(most < 0.45f);
    // And there is no step on the way there.
    for (std::size_t i = 5; i + 5 < line.size(); i += 5) {
        const float dx = line[i + 1].x - line[i - 1].x, dz = line[i + 1].z - line[i - 1].z, l = std::hypot(dx, dz);
        const auto at = [&](float a) { return land.heightAt(line[i].x - dz / l * a, line[i].z + dx / l * a); };
        for (float a = -2.5f; a < 2.5f; a += 0.01f) {
            const float here = std::abs(at(a + 0.02f) - 2.f * at(a + 0.01f) + at(a));
            if (here > 0.002f) UNSCOPED_INFO("point " << i << " of " << line.size() << ", " << a << " m to the side: " << here);
            step = std::max(step, here);
        }
    }
    CHECK(step < 0.002f);
}

TEST_CASE("A trail begins at a road's edge", "[corridors][trail]") {

    const auto terrain = terrainOf(hills, 200, 200.f);
    Corridors land(*terrain), without(*terrain);
    const std::vector<Vector3> street{{-90, 0, 0}, {0, 0, 5}, {90, 0, 0}};
    land.addTrail({{0, 0, 5}, {20, 0, 60}});
    land.addRoad(street);
    without.addRoad(street);
    const auto shaped = terrainOf(hills, 200, 200.f);
    land.shape(*shaped);
    const auto built = land.build();
    std::vector<Seen> road;
    for (const auto* name : {"road surface", "road shoulder"}) {
        for (auto* m : named(*built, name)) road.emplace_back(*m);
    }
    // It never lies on the asphalt or the gravel, and starts no further away than that.
    float above = -1.f, nearest = 1e9f;
    for (auto* mesh : named(*built, "trail surface")) {
        const auto* p = mesh->geometry()->getAttribute<float>("position");
        for (const auto i : mesh->geometry()->getIndex()->array()) {
            const float x = p->getX(i), z = p->getZ(i), from = toLine(land.centreline(0), x, z);
            nearest = std::min(nearest, from);
            for (const auto& s : road) {
                if (const auto [top, n] = s.at(x, z); n > 0 && from < 4.f) above = std::max(above, p->getY(i) - top);
            }
        }
    }
    CHECK(nearest < 4.6f);
    CHECK(above < 0.f);
    // The road does not notice.
    const auto a = land.centreline(0), b = without.centreline(0);
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); i += 7) CHECK(a[i].y == b[i].y);
}

TEST_CASE("Trails are the same whether or not something is asked in between", "[corridors][trail]") {

    const auto trees = wood(50.f);
    Corridors one(hills), other(hills);
    for (auto* land : {&one, &other}) {
        land->addRoad({{-90, 0, -60}, {90, 0, -50}});
        if (land == &other) (void) land->heightAt(0, 0);
        land->addTrail({{-40, 0, -58}, {30, 0, 40}}, {.trees = trees});
        if (land == &other) (void) land->trail(0);
        land->addTrail({{-40, 0, 40}, {40, 0, 0}}, {.trees = trees});
        if (land == &other) (void) land->trail(1);
        land->addWalkway({{-80, 0, 45}, {80, 0, 50}});
    }
    float off = 0;
    for (float z = -60; z < 60; z += 1.3f) {
        for (float x = -60; x < 60; x += 1.3f) off = std::max(off, std::abs(one.heightAt(x, z) - other.heightAt(x, z)));
    }
    CHECK(off == 0.f);
}

TEST_CASE("Trodden earth is painted along a trail and only there", "[corridors][trail]") {

    Corridors land(hills);
    const auto line = land.trail(land.addTrail({{-40, 0, -10}, {40, 0, 10}}));
    constexpr int size = 1024;
    constexpr float world = 100.f;
    std::vector<unsigned char> map(size * size * 4, 200);
    land.paint(map, size, world);
    const auto changed = [&](float x, float z) {
        const int column = static_cast<int>((x / world + 0.5f) * size), row = static_cast<int>((0.5f - z / world) * size);
        return map[(static_cast<std::size_t>(row) * size + column) * 4] != 200;
    };
    int bare = 0, stray = 0, n = 0;
    for (std::size_t i = 10; i + 10 < line.size(); i += 4, ++n) bare += !changed(line[i].x, line[i].z);
    for (float z = -45; z < 45; z += 0.7f) {
        for (float x = -45; x < 45; x += 0.7f) stray += toLine(line, x, z) > 1.5f && changed(x, z);
    }
    CHECK(bare == 0);
    CHECK(stray == 0);
}

TEST_CASE("What a trail or a walkway cannot be is refused", "[corridors][trail]") {

    Corridors land(flat);
    const float no = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_AS(land.addTrail({{0, 0, 0}}), std::invalid_argument);
    CHECK_THROWS_AS(land.addTrail({{0, 0, 0}, {0.1f, 0, 0}}), std::invalid_argument);
    CHECK_THROWS_AS(land.addTrail({{0, 0, 0}, {no, 0, 10}}), std::invalid_argument);
    CHECK_THROWS_AS(land.addTrail({{0, 0, 0}, {10, 0, 0}}, {.width = no}), std::invalid_argument);
    CHECK_THROWS_AS(land.addWalkway({{0, 0, 0}}), std::invalid_argument);
    CHECK_THROWS(land.trail(0));
}
