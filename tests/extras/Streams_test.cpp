// The streams of Corridors, and what goes over them.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "CorridorsTesting.hpp"

#include "threepp/core/Raycaster.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/extras/terrain/Corridors.hpp"
#include "threepp/extras/vegetation/ScatterField.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/River.hpp"

#include <limits>
#include <map>
#include <stdexcept>
#include <string>

using namespace threepp;
using namespace threepp::terrain;
using namespace threepp::terrain::testing;
using Catch::Matchers::WithinAbs;

namespace {

    // A wide valley that falls 1 in 40 towards +x, its bottom winding about z = 0.
    float valley(float x, float z) {
        const float off = z - 8.f * std::sin(x * 0.03f);
        return -0.025f * x + 0.0035f * off * off / (1.f + 0.02f * std::abs(off)) + 0.25f * std::sin(x * 0.11f) * std::sin(z * 0.13f);
    }

    // A hillside down which water falls, 1 in 5.
    float steep(float x, float z) { return -0.2f * x + 0.02f * z * z / (1.f + 0.1f * std::abs(z)) + 0.3f * std::sin(x * 0.09f + z * 0.07f); }

    const std::vector<Vector3> kAlong{{-140, 0, 7}, {140, 0, -7}};

    Vector3 nearest(const std::vector<Vector3>& line, float x, float z) {
        return *std::ranges::min_element(line, {}, [&](const Vector3& p) { return std::hypot(p.x - x, p.z - z); });
    }

    float awayFrom(const std::vector<Vector3>& line, float x, float z) {
        const Vector3 p = nearest(line, x, z);
        return std::hypot(p.x - x, p.z - z);
    }

}// namespace

TEST_CASE("Corridors: a stream finds the bottom of the valley, falls all the way and has banks", "[stream]") {

    const Height height = GENERATE(valley, steep);
    const float width = GENERATE(0.8f, 2.5f, 6.f);
    Corridors land(height);
    StreamOptions options;
    options.width = width;
    const int number = land.addStream({kAlong[1], kAlong[0]}, options);// from the higher end, whichever is given first
    const auto line = land.stream(number);

    REQUIRE(line.size() > 400);
    CHECK(line.front().x < -135.f);
    CHECK(line.back().x > 135.f);
    float worst = -1e9f, climbs = -1e9f, least = 1e9f;
    for (std::size_t i = 1; i < line.size(); ++i) {
        climbs = std::max(climbs, line[i].y - line[i - 1].y);
        worst = std::max(worst, std::hypot(line[i].x - line[i - 1].x, line[i].z - line[i - 1].z));
    }
    CHECK(climbs <= 0.f);
    CHECK(worst < 0.5f);
    for (std::size_t i = 40; i + 40 < line.size(); i += 7) {
        const auto& p = line[i];
        const float tx = line[i + 1].x - line[i - 1].x, tz = line[i + 1].z - line[i - 1].z, l = std::hypot(tx, tz);
        CHECK(land.heightAt(p.x, p.z) < p.y - 0.02f);// there is water
        for (const float side : {-1.f, 1.f}) {// and it stays in there
            const float out = side * (0.75f * width + 1.2f), x = p.x - tz / l * out, z = p.z + tx / l * out;
            if (awayFrom(line, x, z) < 0.6f * width + 0.9f) continue;
            float level = p.y;// its falls lie at a slant: that of the water beside, which may be past the next one
            for (std::size_t k = i; k < line.size() && std::hypot(line[k].x - p.x, line[k].z - p.z) < 0.5f * width; ++k) level = line[k].y;
            least = std::min(least, land.heightAt(x, z) - level);
        }
    }
    CHECK(least > 0.15f);

    // It has dug one bed: nowhere beside its banks is the ground lower than the water.
    int ghosts = 0;
    for (std::size_t i = 40; i + 40 < line.size(); i += 19) {
        for (float out = 0.6f * width + 0.9f; out < 6.f; out += 0.3f) {
            for (float a = 0; a < 6.f; a += 0.7f) {
                const float x = line[i].x + out * std::cos(a), z = line[i].z + out * std::sin(a);
                if (awayFrom(line, x, z) < 0.6f * width + 0.9f || height(x, z) < line[i].y) continue;
                float lowest = line[i].y;
                for (const auto& p : line) {
                    if (std::hypot(p.x - x, p.z - z) < out + width) lowest = std::min(lowest, p.y);
                }
                ghosts += land.heightAt(x, z) < lowest;
            }
        }
    }
    CHECK(ghosts == 0);
}

TEST_CASE("Corridors: a stream goes round a hill and digs through what it cannot go round", "[stream]") {

    const auto hill = [](float x, float z) { return -0.02f * x + 6.f * std::exp(-(x * x + z * z) / 200.f); };
    Corridors round(hill);
    float highest = -1e9f;
    for (const auto& p : round.stream(round.addStream({{-90, 0, 3}, {90, 0, 0}}))) highest = std::max(highest, hill(p.x, p.z) + 0.02f * p.x);
    CHECK(highest < 1.2f);

    const auto ridge = [](float x, float) { return -0.02f * x + 1.5f * std::exp(-x * x / 60.f); };
    Corridors through(ridge);
    const auto line = through.stream(through.addStream({{-60, 0, 0}, {60, 0, 0}}));
    for (std::size_t i = 1; i < line.size(); ++i) REQUIRE(line[i].y <= line[i - 1].y);
    const auto top = nearest(line, 0, 0);
    CHECK(top.y < ridge(0, 0) - 1.2f);
}

TEST_CASE("Corridors: a road goes over a stream", "[stream][bridge]") {

    const float width = GENERATE(1.f, 2.4f, 7.f);
    const float skew = GENERATE(0.f, 45.f);
    const bool isFirst = GENERATE(true, false);
    CAPTURE(width, skew, isFirst);
    Corridors land(valley);
    StreamOptions options;
    options.width = width;
    const std::vector<Vector3> across{{-skew, 0, -90}, {skew, 0, 90}};
    int road = 0;
    if (isFirst) road = land.addRoad(across, {.width = 6.5f});
    land.addStream(kAlong, options);
    if (!isFirst) road = land.addRoad(across, {.width = 6.5f});

    const auto crossings = land.streamCrossings();
    REQUIRE(crossings.size() == 1);
    const auto& c = crossings[0];
    CHECK(c.way == road);
    CHECK_FALSE(c.isTrail);
    CHECK(c.passage == (width > 1.6f ? Passage::Bridge : Passage::Culvert));
    const auto water = nearest(land.stream(0), c.position.x, c.position.z);
    CHECK(std::hypot(water.x - c.position.x, water.z - c.position.z) < 0.5f);
    const auto on = nearest(land.centreline(road), c.position.x, c.position.z);
    CHECK_THAT(on.y, WithinAbs(c.position.y, 0.1));
    const auto line = land.stream(0);
    for (std::size_t i = 1; i < line.size(); ++i) REQUIRE(line[i].y <= line[i - 1].y + 1e-4f);

    if (c.passage == Passage::Bridge) {
        CHECK(c.span > width + 1.f);
        CHECK(c.clearance > 0.5f);// also over the banks, which are higher than the water
        // Under it there is the stream, and beside it the road's own ground.
        CHECK(land.heightAt(c.position.x, c.position.z) < water.y);
        const auto middle = land.centreline(road);
        float under = 0;
        int changes = 0;
        bool was = false;
        for (std::size_t i = 1; i < middle.size(); ++i) {
            const auto& p = middle[i];
            const float below = p.y - land.heightAt(p.x, p.z);
            const bool is = below > 0.6f;
            if (!is) CHECK_THAT(below, WithinAbs(0.1, 0.06));
            under += is ? std::hypot(p.x - middle[i - 1].x, p.z - middle[i - 1].z) : 0.f;
            changes += is != was;
            was = is;
        }
        CHECK(changes == 2);
        CHECK_THAT(under, WithinAbs(c.span + 1.f, 1.2));// and half a metre behind each abutment's face
    } else {
        CHECK(c.span >= 0.8f);
        CHECK(c.clearance > 0.1f);
        CHECK_THAT(on.y - land.heightAt(on.x, on.z), WithinAbs(0.1, 0.06));// the road lies on the ground
    }
}

TEST_CASE("Corridors: water gets through a culvert and under a bridge", "[stream][bridge]") {

    const float width = GENERATE(1.2f, 2.4f);
    CAPTURE(width);
    Corridors land(valley);
    StreamOptions options;
    options.width = width;
    options.stones = 0.f;
    land.addRoad({{0, 0, -90}, {0, 0, 90}}, {.width = 6.5f});
    land.addStream({{-18, 0, -4}, {18, 0, 4}}, options);
    const auto river = land.river(0);
    river->solve();
    const auto line = land.stream(0);
    int wet = 0, all = 0;
    for (std::size_t i = 16; i + 16 < line.size(); i += 5) {
        const auto water = river->at(line[i].x, line[i].z);
        CAPTURE(line[i].x, line[i].z, line[i].y, water.level, water.depth);
        ++all;
        wet += water.depth > 0.05f;
        CHECK_THAT(water.level, WithinAbs(line[i].y, 0.35));
    }
    CHECK(wet == all);
}

TEST_CASE("Corridors: a trail goes over a stream on logs", "[stream][bridge]") {

    Corridors land(valley);
    StreamOptions options;
    options.width = GENERATE(1.5f, 6.f);
    land.addStream(kAlong, options);
    const int number = land.addTrail({{-30, 0, -60}, {20, 0, 60}});
    const auto crossings = land.streamCrossings();
    REQUIRE(crossings.size() == 1);
    CHECK(crossings[0].isTrail);
    CHECK(crossings[0].way == number);
    CHECK(crossings[0].passage == (options.width < 2.f ? Passage::Logs : Passage::Bridge));
    CHECK(crossings[0].clearance > 0.15f);
    const auto water = land.stream(0);
    const auto line = land.trail(number);
    float steepest = 0;
    for (std::size_t i = 0; i < line.size(); ++i) {
        if (awayFrom(water, line[i].x, line[i].z) < 0.5f * options.width) CHECK(line[i].y > nearest(water, line[i].x, line[i].z).y + 0.2f);
        if (i > 2) steepest = std::max(steepest, std::abs(line[i].y - line[i - 3].y) / 1.5f);
    }
    CHECK(steepest < 0.5f);
}

TEST_CASE("Corridors: what is built of a stream and its crossings lies where it should", "[stream][bridge]") {

    const float width = GENERATE(1.2f, 3.f);
    CAPTURE(width);
    Corridors land(valley, 2.f);
    land.addRoad({{0, 0, -60}, {0, 0, 60}});
    land.addStream({{-30, 0, -6}, {30, 0, 6}}, {.width = width});
    const auto line = land.stream(0), road = land.centreline(0);

    // Coarse cells, which it cuts finer along the stream and before the walls.
    auto geometry = PlaneGeometry::create(140, 140, 70, 70);
    geometry->rotateX(-math::PI / 2);
    auto& flat = *geometry->getAttribute<float>("position");
    for (std::size_t i = 0; i < flat.count(); ++i) flat.setY(i, valley(flat.getX(i), flat.getZ(i)));
    const auto terrain = Mesh::create(geometry, MeshStandardMaterial::create());
    land.shape(*terrain);
    Raycaster ray;
    const auto groundBelow = [&](float x, float y, float z) {
        ray.set({x, y, z}, {0, -1, 0});
        const auto hits = ray.intersectObject(*terrain, false);
        return hits.empty() ? -1e9f : hits.front().point.y;
    };

    std::map<std::string, int> names;
    int strays = 0, above = 0, seen = 0, holes = 0, stones = 0, onRoad = 0;
    const auto built = land.build();
    built->updateMatrixWorld(true);
    built->traverse([&](Object3D& o) {
        ++names[o.name];
        if (const auto* many = dynamic_cast<vegetation::Stand*>(&o)) {
            for (Matrix4 m : many->places()) {
                m.premultiply(*o.matrixWorld);
                const Vector3 p = Vector3().setFromMatrixPosition(m);
                ++stones;
                strays += std::abs(p.y - land.heightAt(p.x, p.z)) > 0.6f;
                if (width < 2.f) onRoad += awayFrom(road, p.x, p.z) < 3.25f;
            }
            return;
        }
        auto* mesh = dynamic_cast<Mesh*>(&o);
        if (!mesh || o.name != "stream bed") return;
        const auto& at = *mesh->geometry()->getAttribute<float>("position");
        for (std::size_t i = 0; i < at.count(); ++i) {
            const Vector3 p(at.getX(i), at.getY(i), at.getZ(i));
            REQUIRE(std::isfinite(p.x + p.y + p.z));
            if (awayFrom(line, p.x, p.z) > 0.4f * width || awayFrom(road, p.x, p.z) < (width < 2.f ? 14.f : 0.f)) continue;
            ++seen;
            const float ground = groundBelow(p.x, p.y + 1.f, p.z);
            above += ground > p.y;
            holes += ground < p.y - 0.4f;
        }
    });
    CHECK(names["stream bed"] == 1);
    CHECK(names["stream edge"] == 2);
    CHECK(names[width < 2.f ? "culvert" : "bridge"] == 1);
    CHECK(seen > 100);
    CHECK(above == 0);// the terrain is nowhere seen through the bed
    CHECK(holes == 0);
    CHECK(stones > 60);
    CHECK(strays == 0);
    CHECK(onRoad == 0);

    // The road's surface is free, and before a bridge's abutments there is no ground up to it.
    for (const auto& p : road) CHECK(groundBelow(p.x, p.y + 3.f, p.z) < p.y);
}

TEST_CASE("Corridors: the stones of a stream change level without anything being put in or out of the scene", "[stream]") {

    Corridors land(valley, 2.f);
    land.addStream(kAlong, {.width = 2.f});
    const auto built = land.build();
    built->updateMatrixWorld(true);

    std::vector<vegetation::Stand*> stands;
    std::vector<std::pair<Object3D*, bool>> before;
    int levels = 0, dark = 0;
    built->traverse([&](Object3D& o) {
        before.emplace_back(&o, o.visible);
        auto* stand = dynamic_cast<vegetation::Stand*>(&o);
        levels += !stand && dynamic_cast<LOD*>(&o);
        if (!stand) return;
        stands.push_back(stand);
        REQUIRE(stand->colors().size() == stand->places().size());
        dark += static_cast<int>(std::ranges::count_if(stand->colors(), [](const Color& c) { return c.r < 0.95f; }));
    });
    CHECK(levels == 0);
    REQUIRE_FALSE(stands.empty());
    CHECK(stands.size() < 60);// however long the stream is
    CHECK(dark > 0);          // the wet ones

    PerspectiveCamera camera;
    std::map<std::size_t, std::size_t> most;// by level
    std::size_t changes = 0, last = 0;
    for (float x = -120.f; x <= 120.f; x += 2.f) {
        camera.position.set(x, land.heightAt(x, 3.f) + 1.7f, 3.f);
        camera.updateMatrixWorld();
        std::size_t finest = 0;
        for (auto* stand : stands) {
            stand->update(camera);
            std::size_t drawn = 0;
            for (std::size_t l = 0; l < stand->field()->meshes().size(); ++l) {
                drawn += stand->field()->drawn(l);
                most[l] = std::max(most[l], stand->field()->drawn(l));
            }
            REQUIRE(drawn <= stand->places().size());
            finest += stand->field()->drawn(0);
        }
        changes += finest != last;
        last = finest;
    }
    CHECK(changes > 20);
    for (const auto& [level, drawn] : most) CHECK(drawn > 0);

    std::size_t k = 0;
    built->traverse([&](Object3D& o) {
        REQUIRE(k < before.size());
        CHECK(before[k].first == &o);
        CHECK(before[k++].second == o.visible);
    });
    CHECK(k == before.size());
}

TEST_CASE("Corridors: a bridge is so long that there is room for a slope where the stream turns along the road", "[stream][bridge]") {

    const float turn = GENERATE(5.f, 9.f, 14.f);
    CAPTURE(turn);
    Corridors land([](float x, float z) { return 10.f - 0.03f * (x + z); }, 1.f);
    land.addWalkway({{0, 0, -50}, {0, 0, 50}});
    land.addStream({{-35, 0, -14}, {0, 0, 0}, {turn, 0, 9}, {turn + 6.f, 0, 40}}, {.width = 2.6f, .wander = 0.f});
    const auto line = land.stream(0);
    const auto crossings = land.streamCrossings();
    REQUIRE(crossings.size() == 1);
    REQUIRE(crossings[0].passage == Passage::Bridge);

    // Nowhere does what holds up the walkway stand as a wall in the water.
    float steepest = 0;
    for (std::size_t i = 1; i + 1 < line.size(); ++i) {
        const float dx = line[i + 1].x - line[i - 1].x, dz = line[i + 1].z - line[i - 1].z, d = std::hypot(dx, dz);
        if (std::hypot(line[i].x - crossings[0].position.x, line[i].z - crossings[0].position.z) > 14.f) continue;
        for (const float side : {-1.f, 1.f}) {
            const auto ground = [&](float out) { return land.heightAt(line[i].x - side * dz / d * out, line[i].z + side * dx / d * out); };
            for (float out = 1.6f; out < 5.f; out += 0.2f) {
                const float x = line[i].x - side * dz / d * out, z = line[i].z + side * dx / d * out;
                if (std::abs(x) < 3.2f && std::abs(z - crossings[0].position.z) < 9.f) continue;// under the bridge and at its abutments
                steepest = std::max(steepest, (ground(out + 0.5f) - ground(out)) / 0.5f);
            }
        }
    }
    CHECK(steepest < 2.4f);// 3 where it is too short
}

TEST_CASE("Corridors: what cannot be a stream or a bridge says so", "[stream][bridge]") {

    Corridors land(valley);
    CHECK_THROWS_AS(land.addStream({{0, 0, 0}}), std::invalid_argument);
    CHECK_THROWS_AS(land.addStream({{0, 0, 0}, {0.1f, 0, 0}}), std::invalid_argument);
    CHECK_THROWS_AS(land.addStream({{0, 0, 0}, {std::numeric_limits<float>::infinity(), 0, 0}}), std::invalid_argument);
    CHECK_THROWS_AS(land.addStream(kAlong, {.width = std::numeric_limits<float>::quiet_NaN()}), std::invalid_argument);
    CHECK_THROWS_AS(land.stream(0), std::out_of_range);

    land.addStream(kAlong, {.width = 4.f});
    const auto line = land.stream(0);
    std::vector<Vector3> in;
    for (std::size_t i = 100; i < line.size(); i += 40) in.push_back(line[i]);
    land.addRoad(in, {.minRadius = 5.f});
    CHECK_THROWS_AS(land.heightAt(0, 0), std::invalid_argument);
}
