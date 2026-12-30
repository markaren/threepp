// What a piece of land knows of itself, and the streams and roads it finds.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/terrain/Land.hpp"
#include "threepp/extras/terrain/TerrainGenerator.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Mesh.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

using namespace threepp;
using namespace threepp::terrain;
using Catch::Matchers::WithinAbs;

namespace {

    Land landOf(const std::function<float(float, float)>& height, int n = 201, float size = 400.f) {
        std::vector<float> h(static_cast<std::size_t>(n) * n);
        const float cell = size / static_cast<float>(n - 1);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) h[static_cast<std::size_t>(j) * n + i] = height(static_cast<float>(i) * cell - 0.5f * size, static_cast<float>(j) * cell - 0.5f * size);
        }
        return {std::move(h), size};
    }

    // Worn hills, 720 m of them.
    TerrainParams hills(unsigned int seed) {
        TerrainParams p;
        p.seed = seed;
        applyPreset(1, p);
        p.worldSize = 720.f;
        p.resolution = 240;
        p.featureScale = 420.f;
        p.amplitude = 110.f;
        return p;
    }

    struct Country {
        TerrainParams params;
        TerrainGenerator generator;
        std::shared_ptr<Mesh> mesh;
        explicit Country(unsigned int seed): params(hills(seed)), generator(seed) {
            generator.buildField(params);
            generator.erode(params);
            mesh = Mesh::create(generator.makeGeometry(params), MeshBasicMaterial::create());
        }
    };

    float lengthOf(const std::vector<Vector3>& line) {
        float out = 0;
        for (std::size_t i = 1; i < line.size(); ++i) out += std::hypot(line[i].x - line[i - 1].x, line[i].z - line[i - 1].z);
        return out;
    }

}// namespace

TEST_CASE("The land is as high as the terrain that is drawn, erosion and all", "[land]") {

    const Country c(3);
    const Land land(c.generator, c.params);
    const Corridors drawn(*c.mesh);// reads the mesh's triangles
    math::Rng rng(1);
    float worst = 0, raw = 0;
    for (int i = 0; i < 4000; ++i) {
        const float x = rng.nextFloatSpread(710.f), z = rng.nextFloatSpread(710.f);
        worst = std::max(worst, std::abs(land.heightAt(x, z) - drawn.heightAt(x, z)));
        raw = std::max(raw, std::abs(land.heightAt(x, z) - c.generator.heightAt(x, z, c.params)));
    }
    CHECK(worst < 2e-3f);
    CHECK(raw > 5.f);// the generator's own heightAt() has no erosion in it: the test would see it
}

TEST_CASE("Slope, sun and rise are those of the ground", "[land]") {

    const auto south = landOf([](float, float z) { return -0.3f * z; });// falls toward +z, which is south
    const auto north = landOf([](float, float z) { return 0.3f * z; });
    const auto flat = landOf([](float, float) { return 5.f; });
    CHECK_THAT(south.at(10, 20).slope, WithinAbs(0.3f, 1e-3f));
    CHECK_THAT(south.at(10, 20).normal.z, WithinAbs(0.3f / std::hypot(1.f, 0.3f), 1e-3f));
    CHECK_THAT(flat.at(10, 20).sun, WithinAbs(1.f, 1e-3f));
    CHECK(south.at(10, 20).sun > 1.15f);
    CHECK(north.at(10, 20).sun < 0.8f);

    // A wall to the south keeps the sun off what lies under it, and off nothing on its other side.
    const auto wall = landOf([](float, float z) { return z > 0.f && z < 20.f ? 60.f : 0.f; });
    CHECK(wall.at(0, -12).sun < 0.35f);
    CHECK(wall.at(0, 60).sun > 0.9f);

    const auto ridge = landOf([](float x, float) { return 40.f * std::exp(-x * x / 1800.f); });
    CHECK(ridge.at(0, 0).crest > 5.f);
    CHECK(ridge.at(0, 0).rise > 0.5f);
    CHECK(ridge.at(90, 0).crest < 0.f);
    CHECK(ridge.at(0, 0).low < 0.05f);
    CHECK(ridge.at(190, 0).low > 0.95f);
}

TEST_CASE("Water gathers in the valley and leaves the ridges dry", "[land]") {

    const auto valley = [](float x, float z) { return 0.25f * std::abs(x) - 0.04f * z; };
    const auto land = landOf(valley);
    const auto floor = land.at(0, 150), side = land.at(60, 150), top = land.at(195, 150);
    CHECK(floor.catchment > 50.f * side.catchment);
    CHECK(floor.wet > 0.8f);
    CHECK(side.wet < 0.5f);
    CHECK(top.wet < 0.15f);

    const auto streams = land.streams({.catchment = 20000.f});
    REQUIRE(streams.size() == 1);
    const auto& s = streams.front();
    CHECK(s.into == -1);
    for (const auto& p : s.points) CHECK(std::abs(p.x) < 6.f);
    for (std::size_t i = 1; i < s.points.size(); ++i) CHECK(s.points[i].z > s.points[i - 1].z);
    CHECK(s.points.back().z > 198.f);// out of the land
    CHECK(s.points.front().z > -198.f);// and not before enough of it drains there
    CHECK(s.catchment > 0.9f * 400.f * 400.f);
    // More rain, a wider stream.
    CHECK(land.streams({.catchment = 20000.f, .rain = 4.f}).front().options.width > 1.8f * s.options.width);
}

TEST_CASE("Water gets on past a hollow without a way out, which is wet", "[land]") {

    const auto land = landOf([](float x, float z) {
        return 0.2f * std::abs(x) - 0.05f * z - 6.f * std::exp(-(x * x + z * z) / 200.f);
    });
    CHECK(land.at(0, 0).wet > 0.95f);
    CHECK(land.at(0, 150).catchment > 0.6f * 400.f * 350.f);// what comes from above the hollow too
    const auto streams = land.streams({.catchment = 20000.f});
    REQUIRE(streams.size() == 1);
    CHECK(streams[0].points.front().z < 0.f);
}

TEST_CASE("Streams over worn hills join each other and leave the land", "[land]") {

    for (const unsigned int seed : {1u, 2u, 3u}) {
        const Country c(seed);
        const Land land(c.generator, c.params);
        const StreamSearch search{.catchment = 15000.f, .shortest = 80.f, .most = 12};
        const auto streams = land.streams(search);
        REQUIRE(streams.size() >= 2);
        int joined = 0;
        for (std::size_t k = 0; k < streams.size(); ++k) {
            const auto& s = streams[k];
            CHECK(s.points.size() >= 3);
            CHECK(lengthOf(s.points) > 0.8f * search.shortest);
            CHECK(s.catchment >= search.catchment);
            CHECK(s.points.front().y > s.points.back().y);
            CHECK(s.into < static_cast<int>(k));
            if (s.into >= 0) {
                ++joined;
                CHECK(streams[s.into].catchment > s.catchment);
            } else {
                const auto& e = s.points.back();
                CHECK(std::max(std::abs(e.x), std::abs(e.z)) > 355.f);
            }
        }
        CHECK(joined > 0);

        const auto again = Land(c.generator, c.params).streams(search);
        REQUIRE(again.size() == streams.size());
        for (std::size_t k = 0; k < streams.size(); ++k) CHECK(again[k].points == streams[k].points);

        // Laid, each side stream ends in the one it joins, at the level of its water.
        Corridors ways(*c.mesh);
        const auto numbers = addStreams(ways, streams);
        REQUIRE(numbers.size() == streams.size());
        CHECK(numbers[0] == 0);
        for (std::size_t k = 0; k < streams.size(); ++k) {
            if (streams[k].into < 0 || numbers[k] < 0) continue;
            const auto line = ways.stream(numbers[k]), other = ways.stream(numbers[streams[k].into]);
            float off = 1e9f, step = 1e9f;
            for (const auto& p : other) {
                if (const float d = std::hypot(p.x - line.back().x, p.z - line.back().z); d < off) {
                    off = d;
                    step = line.back().y - p.y;
                }
            }
            CHECK(off < 0.5f * streams[streams[k].into].options.width + 0.3f);
            CHECK(std::abs(step) < 0.15f);
            // And at the side of it already, with no fall over its bank.
            const float half = 0.5f * streams[streams[k].into].options.width;
            for (const auto& p : line) {
                float past = 1e9f, up = 0.f;
                for (const auto& q : other) {
                    if (const float d = std::hypot(p.x - q.x, p.z - q.z) - half; d < past) {
                        past = d;
                        up = p.y - q.y;
                    }
                }
                const float left = std::hypot(p.x - line.back().x, p.z - line.back().z) - half;
                if (left < 4.f && past < 1.f) CHECK(up < 0.25f);
            }
            for (std::size_t i = 1; i < line.size(); ++i) CHECK(line[i].y <= line[i - 1].y + 1e-3f);// all the way down to it
        }
    }
}

TEST_CASE("The land knows how far it is to a road and to water", "[land]") {

    const auto hill = [](float x, float z) { return 0.06f * std::abs(x) - 0.03f * z + 0.5f * std::sin(0.05f * z); };
    auto land = landOf(hill);
    CHECK(land.roadDistance(0, 0) == std::numeric_limits<float>::infinity());
    CHECK(land.waterDistance(0, 0) == std::numeric_limits<float>::infinity());
    CHECK_FALSE(land.blocks(0, 0, 10.f));
    CHECK(land.blocks(230, 0, 10.f));// outside

    auto ways = std::make_shared<Corridors>(hill, 2.f);
    ways->addStream({{0, 0, -190}, {0, 0, 190}}, {.width = 2.f});
    ways->addRoad({{-190, 0, 40}, {-60, 0, 20}, {60, 0, 60}, {190, 0, 40}}, {.width = 6.f});
    ways->addTrail({{-120, 0, -150}, {-60, 0, -60}, {-70, 0, 10}});
    land.lay(ways);

    const auto laid = ways->ways();
    REQUIRE(laid.size() == 3);
    CHECK(laid[0].kind == LaidWay::Kind::Road);
    CHECK(laid[0].width == 6.f);
    CHECK(laid[1].kind == LaidWay::Kind::Trail);
    CHECK(laid[2].kind == LaidWay::Kind::Stream);
    const auto true_ = [&](float x, float z, bool water) {
        float out = std::numeric_limits<float>::infinity();
        for (const auto& w : laid) {
            if ((w.kind == LaidWay::Kind::Stream) != water) continue;
            for (std::size_t i = 1; i < w.middle.size(); ++i) {
                const auto &p = w.middle[i - 1], &q = w.middle[i];
                const float dx = q.x - p.x, dz = q.z - p.z, t = std::clamp(((x - p.x) * dx + (z - p.z) * dz) / std::max(dx * dx + dz * dz, 1e-6f), 0.f, 1.f);
                out = std::min(out, std::hypot(x - p.x - t * dx, z - p.z - t * dz) - 0.5f * w.width);
            }
        }
        return out;
    };
    math::Rng rng(4);
    float worst = 0;
    for (int i = 0; i < 1500; ++i) {
        const float x = rng.nextFloatSpread(398.f), z = rng.nextFloatSpread(398.f);
        worst = std::max({worst, std::abs(land.roadDistance(x, z) - true_(x, z, false)), std::abs(land.waterDistance(x, z) - true_(x, z, true))});
        CHECK(land.heightAt(x, z) == ways->heightAt(x, z));
    }
    CHECK(worst < 0.25f);
    const auto middle = ways->centreline(0)[60];
    CHECK(land.roadDistance(middle.x, middle.z) < -2.f);
    CHECK(land.blocks(middle.x, middle.z, 0.3f));
    const auto bed = ways->stream(0)[500];
    CHECK(land.waterDistance(bed.x, bed.z) < -0.8f);
    CHECK(land.at(bed.x, bed.z).wet > 0.5f);

    land.lay(nullptr);// all of it gone again
    CHECK(land.roadDistance(0, 0) == std::numeric_limits<float>::infinity());
    CHECK_THAT(land.heightAt(12, 14), WithinAbs(hill(12, 14), 0.02f));
}

TEST_CASE("A road finds its way through the land", "[land]") {

    // Two hills with a pass between them.
    const auto pass = landOf([](float x, float z) { return 45.f * std::exp(-(x * x) / 5000.f) * (1.f - 0.95f * std::exp(-(z - 60.f) * (z - 60.f) / 1500.f)) + 0.12f * std::abs(z - 60.f); });
    const auto way = pass.road();
    REQUIRE(way.size() > 4);
    CHECK(std::abs(way.front().x) > 199.f);
    CHECK(std::abs(way.back().x) > 199.f);
    CHECK(way.front().x * way.back().x < 0.f);
    for (const auto& p : way) {
        if (std::abs(p.x) < 40.f) CHECK(std::abs(p.z - 60.f) < 25.f);
    }

    for (const unsigned int seed : {1u, 2u, 3u, 4u, 5u, 6u}) {
        const Country c(seed);
        Land land(c.generator, c.params);
        auto ways = std::make_shared<Corridors>(*c.mesh);
        addStreams(*ways, land.streams({.catchment = 20000.f}));
        land.lay(ways);
        const auto road = land.road();
        CHECK(road == land.road());
        const auto &a = road.front(), &b = road.back();
        CHECK(std::max(std::abs(a.x), std::abs(a.z)) > 359.f);
        CHECK(std::max(std::abs(b.x), std::abs(b.z)) > 359.f);
        CHECK(std::hypot(a.x - b.x, a.z - b.z) > 700.f);// from edge to edge across
        int number = -1;
        REQUIRE_NOTHROW(number = ways->addRoad(road, {.width = 6.f, .maxGrade = 0.09f, .minRadius = 25.f}));
        std::vector<Vector3> line;
        REQUIRE_NOTHROW(line = ways->centreline(number));// and it does not run along in a stream
        int beside = 0;
        for (const auto& p : line) beside += land.waterDistance(p.x, p.z) < 3.f;
        CHECK(static_cast<float>(beside) < 0.12f * static_cast<float>(line.size()));
    }
}

TEST_CASE("What stands on the land is told by class, with what one runs into", "[land]") {

    const auto hill = [](float x, float z) { return -0.05f * z + 7.f * std::sin(x * 0.04f); };
    auto ways = std::make_shared<Corridors>(hill, 1.f);
    ways->addStream({{20, 0, -150}, {20, 0, 150}}, {.width = 2.5f});
    ways->addRoad({{-150, 0, 0}, {150, 0, 10}});
    ways->addTrail({{-100, 0, 100}, {-50, 0, 2}});
    ways->addPoleLine({{-150, 0, -50}, {150, 0, -40}}, {.height = 9.f});
    const auto built = ways->build();
    const auto things = ways->things(built);
    std::map<LandClass, const OnLand*> by;
    for (const auto& t : things) {
        CHECK(t.object);
        by[t.what] = &t;
    }
    CHECK(things.size() == built->children.size());// nothing that is built goes without a class
    for (const auto what : {LandClass::Road, LandClass::Trail, LandClass::Streambed, LandClass::Bridge, LandClass::Pole}) CHECK(by.contains(what));
    CHECK(by.at(LandClass::Road)->bodies.surface);
    const auto feet = ways->poles(0);
    const auto& posts = by.at(LandClass::Pole)->bodies.posts;
    REQUIRE(posts.size() == feet.size());
    CHECK(posts[0].foot == feet[0]);
    CHECK(posts[0].height == 9.f);
    if (by.contains(LandClass::Guardrail)) {
        const auto rails = ways->guardrails();
        const auto& boxes = by.at(LandClass::Guardrail)->bodies.boxes;
        CHECK_FALSE(boxes.empty());
        float along = 0, length = 0;
        for (const auto& b : boxes) along += b.size.z;
        for (const auto& r : rails) length += lengthOf(r);
        CHECK_THAT(along / length, WithinAbs(1.f, 0.1f));
    }
    if (by.contains(LandClass::Sign)) {
        for (const auto& p : by.at(LandClass::Sign)->bodies.posts) CHECK((p.height > 1.f && p.height < 5.f));
    }

    Land land = landOf(hill);
    for (const auto& t : things) land.place(t);
    CHECK(land.placed().size() == things.size());
    CHECK_THROWS_AS(land.place(nullptr, LandClass::Rock), std::invalid_argument);
}

TEST_CASE("What is no land is refused", "[land]") {

    CHECK_THROWS_AS(Land(std::vector<float>(10, 0.f), 100.f), std::invalid_argument);
    CHECK_THROWS_AS(Land(std::vector<float>(4, 0.f), 100.f), std::invalid_argument);
    CHECK_THROWS_AS(Land(std::vector<float>(25, 0.f), 0.f), std::invalid_argument);
    CHECK_THROWS_AS(Land(std::vector<float>(25, std::numeric_limits<float>::quiet_NaN()), 100.f), std::invalid_argument);
    CHECK_THROWS_AS(landOf([](float, float) { return 0.f; }).road({.maxGrade = 0.f}), std::invalid_argument);
    CHECK(landOf([](float, float) { return 0.f; }).streams().empty());// nothing runs on dead flat ground
}
