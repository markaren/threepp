#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/terrain/Corridors.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace threepp;
using namespace threepp::terrain;
using Catch::Matchers::WithinAbs;

namespace {

    using Height = float (*)(float, float);

    float flat(float, float) { return 0.f; }

    float hills(float x, float z) {
        return 9.f * std::sin(x * 0.021f + 0.6f) * std::cos(z * 0.017f) + 4.f * std::sin(x * 0.05f - z * 0.043f) +
               1.2f * std::sin(x * 0.13f) * std::sin(z * 0.11f + 1.f);
    }

    float hillside(float x, float z) {// 30 degrees, with folds
        return 0.577f * z + 2.f * std::sin(x * 0.06f) + 0.8f * std::sin(z * 0.2f + x * 0.1f);
    }

    std::shared_ptr<Mesh> terrainOf(Height height, int cells, float size = 320.f) {
        auto g = PlaneGeometry::create(size, size, cells, cells);
        g->rotateX(-math::PI / 2);
        auto* p = g->getAttribute<float>("position");
        for (int i = 0; i < p->count(); ++i) p->setY(i, height(p->getX(i), p->getZ(i)));
        g->computeVertexNormals();
        return Mesh::create(g, MeshBasicMaterial::create());
    }

    // A main road, a side road and a gravel road across both hills.
    void threeRoads(Corridors& land) {
        land.addRoad({{-150, 0, 20}, {-60, 0, -40}, {20, 0, -10}, {80, 0, 40}, {150, 0, 30}});
        land.addRoad({{-40, 0, -34}, {-30, 0, 30}, {-70, 0, 90}, {-20, 0, 140}});
        land.addRoad({{60, 0, -140}, {50, 0, -60}, {60, 0, 20}, {40, 0, 100}, {80, 0, 145}}, {.width = 4.f, .gravel = true});
    }

    std::vector<Vector3> circle(float r) {
        std::vector<Vector3> out;
        for (int i = 0; i < 12; ++i) out.emplace_back(r * std::cos(i * math::TWO_PI / 12), 0.f, r * std::sin(i * math::TWO_PI / 12));
        out.push_back(out.front());
        return out;
    }

    // The steepest the ground is, in degrees, over a square of the map. Leaves out what `skip` says to.
    template<class F>
    float steepest(const Corridors& land, float half, F&& skip) {
        float most = 0;
        for (float z = -half; z < half; z += 1.f) {
            for (float x = -half; x < half; x += 1.f) {
                if (skip(x, z)) continue;
                const float h = land.heightAt(x, z);
                most = std::max(most, std::hypot(land.heightAt(x + 1, z) - h, land.heightAt(x, z + 1) - h));
            }
        }
        return math::radToDeg(std::atan(most));
    }

    // A mesh's triangles by where they are on the map.
    class Seen {

    public:
        explicit Seen(Mesh& mesh) {
            mesh.updateWorldMatrix(true, false);
            const auto g = mesh.geometry();
            const auto* p = g->getAttribute<float>("position");
            const auto& index = g->getIndex()->array();
            for (std::size_t t = 0; t + 2 < index.size(); t += 3) {
                std::array<Vector3, 3> v;
                for (int k = 0; k < 3; ++k) {
                    p->setFromBufferAttribute(v[k], index[t + k]);
                    v[k].applyMatrix4(*mesh.matrixWorld);
                }
                add(v);
            }
        }

        // The height there of the highest triangle, and how many there are.
        std::pair<float, int> at(float x, float z) const {
            float top = -1e9f;
            int n = 0;
            const auto found = squares_.find({of(x), of(z)});
            if (found == squares_.end()) return {top, n};
            for (const int t : found->second) {
                const auto& [a, b, c] = triangles_[t];
                const float d = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z);
                if (std::abs(d) < 1e-9f) continue;
                const float u = ((b.z - c.z) * (x - c.x) + (c.x - b.x) * (z - c.z)) / d;
                const float v = ((c.z - a.z) * (x - c.x) + (a.x - c.x) * (z - c.z)) / d;
                if (u < 0 || v < 0 || u + v > 1) continue;
                top = std::max(top, u * a.y + v * b.y + (1 - u - v) * c.y);
                ++n;
            }
            return {top, n};
        }

        // The area on the map, with its sign: a triangle that faces down counts against it.
        double area = 0, down = 0;

    private:
        std::vector<std::array<Vector3, 3>> triangles_;
        std::map<std::pair<int, int>, std::vector<int>> squares_;

        static int of(float v) { return static_cast<int>(std::floor(v / 4.f)); }

        void add(const std::array<Vector3, 3>& v) {
            const auto& [a, b, c] = v;
            const double s = 0.5 * (static_cast<double>(b.z - a.z) * (c.x - a.x) - static_cast<double>(b.x - a.x) * (c.z - a.z));
            area += s;
            if (s < 0) down -= s;
            const auto [x0, x1] = std::minmax({a.x, b.x, c.x});
            const auto [z0, z1] = std::minmax({a.z, b.z, c.z});
            for (int iz = of(z0); iz <= of(z1); ++iz) {
                for (int ix = of(x0); ix <= of(x1); ++ix) squares_[{ix, iz}].push_back(static_cast<int>(triangles_.size()));
            }
            triangles_.push_back(v);
        }
    };

    // Each edge inside the terrain has a triangle on both sides, so there is no gap between fine cells and coarse.
    bool watertight(const BufferGeometry& g, float half) {
        const auto* p = g.getAttribute<float>("position");
        const auto& index = g.getIndex()->array();
        std::map<std::pair<unsigned int, unsigned int>, int> edges;
        for (std::size_t t = 0; t + 2 < index.size(); t += 3) {
            for (int k = 0; k < 3; ++k) {
                const unsigned int a = index[t + k], b = index[t + (k + 1) % 3];
                ++edges[{std::min(a, b), std::max(a, b)}];
            }
        }
        return std::all_of(edges.begin(), edges.end(), [&](const auto& e) {
            const auto [a, b] = e.first;
            const auto rim = [&](auto get) { return std::abs(std::abs(get(a)) - half) < 1e-2f && std::abs(get(a) - get(b)) < 1e-2f; };
            const bool border = rim([&](auto i) { return p->getX(i); }) || rim([&](auto i) { return p->getZ(i); });
            return e.second == (border ? 1 : 2);
        });
    }

    std::vector<Mesh*> named(Object3D& in, const std::string& name) {
        std::vector<Mesh*> out;
        in.traverseType<Mesh>([&](Mesh& m) {
            if (m.name == name) out.push_back(&m);
        });
        return out;
    }

    float turn(const Vector3& a, const Vector3& b, const Vector3& c) {// the radius of the bend through them
        const float ab = std::hypot(b.x - a.x, b.z - a.z), bc = std::hypot(c.x - b.x, c.z - b.z), ca = std::hypot(a.x - c.x, a.z - c.z);
        const float s = std::abs((b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x));
        return s < 1e-6f ? 1e9f : ab * bc * ca / (2.f * s);
    }

}// namespace

TEST_CASE("A road keeps to its grade, its bends and its crests", "[corridors]") {

    Corridors land(hills);
    const RoadOptions o;
    const int road = land.addRoad({{-150, 0, 20}, {-60, 0, -40}, {20, 0, -10}, {80, 0, 40}, {150, 0, 30}}, o);
    const auto p = land.centreline(road);
    REQUIRE(p.size() > 300);
    CHECK_THAT(p.front().x, WithinAbs(-150.f, 0.1f));
    CHECK_THAT(p.back().z, WithinAbs(30.f, 0.1f));

    constexpr int k = 5;// over ten metres
    for (std::size_t i = k; i + k < p.size(); ++i) {
        const float back = std::hypot(p[i].x - p[i - k].x, p[i].z - p[i - k].z), on = std::hypot(p[i + k].x - p[i].x, p[i + k].z - p[i].z);
        const float g0 = (p[i].y - p[i - k].y) / back, g1 = (p[i + k].y - p[i].y) / on;
        REQUIRE(std::abs(g1) < 1.02f * o.maxGrade);
        REQUIRE(std::abs(g1 - g0) / (0.5f * (back + on)) < 1.1f / o.crestRadius);
        REQUIRE(turn(p[i - k], p[i], p[i + k]) > 0.95f * o.minRadius);
    }
}

TEST_CASE("Sharp corners in the points become bends", "[corridors]") {

    const auto nearest = [](const std::vector<Vector3>& line, float x, float z) {
        float d = 1e9f;
        for (const auto& p : line) d = std::min(d, std::hypot(p.x - x, p.z - z));
        return d;
    };
    SECTION("of the radius asked for") {
        Corridors land(flat);
        const auto p = land.centreline(land.addRoad({{-60, 0, 0}, {0, 0, 0}, {0, 0, 60}, {30, 0, 60}, {30, 0, -40}}, {.minRadius = 12.f}));
        for (std::size_t i = 3; i + 3 < p.size(); ++i) REQUIRE(turn(p[i - 3], p[i], p[i + 3]) > 11.f);
        CHECK(nearest(p, 15, 60) < 6.f);
    }
    SECTION("tighter in a hairpin without the room") {
        Corridors land(flat);
        const auto p = land.centreline(land.addRoad({{-60, 0, 0}, {0, 0, 0}, {0, 0, 60}, {18, 0, 60}, {18, 0, -40}}, {.minRadius = 24.f}));
        for (std::size_t i = 3; i + 3 < p.size(); ++i) REQUIRE(turn(p[i - 3], p[i], p[i + 3]) > 5.f);
        CHECK(nearest(p, 9, 60) < 12.f);
    }
    SECTION("and in a circuit round a narrow block") {
        Corridors land(flat);
        const auto p = land.centreline(land.addRoad({{0, 0, 0}, {60, 0, 0}, {60, 0, 30}, {0, 0, 30}, {0, 0, 0}}));
        CHECK(nearest(p, 60, 15) < 6.f);
        CHECK(nearest(p, 0, 15) < 6.f);
    }
    SECTION("or it is refused") {
        Corridors land(flat);
        CHECK_THROWS_AS(land.addRoad({{-60, 0, 0}, {0, 0, 0}, {0, 0, 60}, {5, 0, 60}, {5, 0, -40}}), std::invalid_argument);
        CHECK_THROWS_AS(land.addRoad({{-60, 0, 0}, {60, 0, 0}, {60, 0, 60}, {0, 0, 60}, {0, 0, -60}}), std::invalid_argument);// crosses itself
        CHECK(land.addRoad({{-60, 0, 0}, {60, 0, 0}}) == 0);
    }
}

TEST_CASE("The ground beside a road has no walls", "[corridors]") {

    SECTION("in hills") {
        Corridors land(hills);
        threeRoads(land);
        CHECK(steepest(land, 158.f, [&](float x, float z) { return land.blocks(x, z, 0.1f); }) < 42.f);
    }
    SECTION("where hairpins climb a steep hillside") {
        Corridors land(hillside);
        land.addRoad({{-140, 0, 80}, {100, 0, 50}, {110, 0, 40}, {90, 0, 25}, {-90, 0, 0}, {-110, 0, -12}, {-90, 0, -25}, {140, 0, -70}},
                     {.width = 5.5f, .minRadius = 12.f});
        CHECK(steepest(land, 158.f, [&](float x, float z) { return land.blocks(x, z, 0.1f); }) < 52.f);
    }
    SECTION("round a roundabout") {
        Corridors land(hills);
        land.addRoad(circle(16.f), {.width = 7.f, .oneWay = true, .minRadius = 10.f});
        land.addRoad({{18, 0, 0}, {80, 0, 10}, {150, 0, -40}});
        land.addRoad({{-9, 0, 15}, {-60, 0, 80}, {-150, 0, 90}});
        CHECK(steepest(land, 158.f, [&](float x, float z) { return land.blocks(x, z, 0.1f); }) < 45.f);
    }
}

TEST_CASE("Ground away from the roads is as it was", "[corridors]") {

    Corridors land(hills);
    land.addRoad({{-150, 0, 0}, {150, 0, 0}});
    for (float x = -150; x <= 150; x += 7.f) {
        REQUIRE(land.heightAt(x, 90.f) == hills(x, 90.f));
        REQUIRE(land.heightAt(x, -90.f) == hills(x, -90.f));
    }
    CHECK(land.heightAt(0, 0) != hills(0, 0));
    CHECK_FALSE(land.blocks(0, 90, 20));
}

TEST_CASE("No terrain shows through a road and none is missing under it", "[corridors]") {

    // Cells of 1, 4.7 and 20 metres: the two coarse ones are given finer cells along the roads.
    const int cells = GENERATE(320, 68, 16);
    INFO(cells << " cells across");
    const auto terrain = terrainOf(hills, cells);
    const auto before = terrain->geometry();
    const int had = before->getAttribute<float>("position")->count();
    const float cell = 320.f / static_cast<float>(cells);

    Corridors land(*terrain);
    threeRoads(land);
    land.shape(*terrain);

    const auto g = terrain->geometry();
    CHECK((g == before) == (cells == 320));
    CHECK(g->hasAttribute("uv"));
    CHECK(watertight(*g, 160.f));
    const Seen ground(*terrain);
    CHECK_THAT(ground.area, WithinAbs(320.0 * 320.0, 1.0));
    CHECK(ground.down == 0.0);

    // The old vertices come first, and where the ground has not moved they have not.
    const auto* p = g->getAttribute<float>("position");
    const auto* n = g->getAttribute<float>("normal");
    REQUIRE(p->count() == n->count());
    CHECK_THAT(p->getY(0), WithinAbs(hills(-160, -160), 1e-3));
    CHECK_THAT(p->getY(had - 1), WithinAbs(hills(160, 160), 1e-3));
    for (int i = 0; i < p->count(); ++i) {
        REQUIRE_THAT(p->getY(i), WithinAbs(land.heightAt(p->getX(i), p->getZ(i)), 0.01));
        REQUIRE_THAT(std::hypot(n->getX(i), n->getY(i), n->getZ(i)), WithinAbs(1.0, 1e-3));
    }

    const auto roads = land.build();
    int looked = 0;
    for (auto* mesh : named(*roads, "road surface")) {
        const Seen road(*mesh);
        for (float z = -150.f; z < 150.f; z += 1.7f) {
            for (float x = -150.f; x < 150.f; x += 1.3f) {
                const auto [surface, layers] = road.at(x, z);
                // Out on the skirt, which goes down into the ground, it does not count.
                if (layers == 0 || !land.blocks(x + 0.6f, z, 0.1f) || !land.blocks(x - 0.6f, z, 0.1f) ||
                    !land.blocks(x, z + 0.6f, 0.1f) || !land.blocks(x, z - 0.6f, 0.1f)) continue;
                const float below = surface - ground.at(x, z).first;
                INFO(x << ", " << z << " cell " << cell);
                REQUIRE(below > 0.f);
                REQUIRE(below < 0.4f);
                ++looked;
            }
        }
    }
    CHECK(looked > 1000);
}

TEST_CASE("There is no step between a road and the ground", "[corridors]") {

    const int cells = GENERATE(320, 200, 68);
    INFO(cells << " cells across");
    const auto terrain = terrainOf(hills, cells);
    Corridors land(*terrain);
    threeRoads(land);
    auto ring = circle(15.f);
    for (auto& p : ring) p += Vector3(-120, 0, 90);
    land.addRoad(ring, {.width = 7.f, .oneWay = true});
    land.addRoad({{-134, 0, 88}, {-150, 0, 60}, {-140, 0, 30}});
    land.addRoad({{100, 0, -120}, {115, 0, -60}});// open at both ends
    land.shape(*terrain);

    std::vector<Seen> seen;
    seen.emplace_back(*terrain);
    const auto roads = land.build();
    for (const auto* name : {"road surface", "road shoulder", "road corner", "road corner edge"}) {
        for (auto* mesh : named(*roads, name)) seen.emplace_back(*mesh);
    }
    const auto top = [&](float x, float z) {
        float most = -1e9f;
        for (const auto& s : seen) most = std::max(most, s.at(x, z).first);
        return most;
    };
    // From the asphalt out over the shoulder and onto the ground, a centimetre at a time: how far each place is from
    // the line between its neighbours. A step is as much off it as it is high, an even slope not at all.
    float worst = 0;
    const auto walk = [&](const Vector3& from, float dx, float dz, float a, float b) {
        const auto at = [&](float l) { return top(from.x + dx * l, from.z + dz * l); };
        float before = at(a), here = at(a + 0.01f);
        for (float l = a + 0.02f; l < b; l += 0.01f) {
            const float next = at(l);
            worst = std::max(worst, std::abs(next - 2.f * here + before));
            before = here;
            here = next;
        }
    };
    const float half[] = {3.25f, 3.25f, 2.f, 3.5f, 3.25f, 3.25f};
    for (int r = 0; r < 6; ++r) {
        const auto p = land.centreline(r);
        for (std::size_t i = 4; i + 4 < p.size(); i += 4) {
            const float x = p[i + 1].x - p[i - 1].x, z = p[i + 1].z - p[i - 1].z, l = std::hypot(x, z);
            for (const float side : {-1.f, 1.f}) walk(p[i], -side * z / l, side * x / l, half[r] - 0.3f, half[r] + 1.8f);
        }
    }
    const auto open = land.centreline(5);
    for (const bool last : {false, true}) {
        const Vector3 a = last ? open.back() : open.front(), b = last ? open[open.size() - 3] : open[2];
        const float l = std::hypot(a.x - b.x, a.z - b.z);
        walk(a, (a.x - b.x) / l, (a.z - b.z) / l, -0.5f, 2.f);
    }
    CHECK(worst < 0.005f);
    // The gravel ends on the ground, not above it.
    float above = 0;
    for (std::size_t i = 4; i + 4 < open.size(); i += 4) {
        const float x = open[i + 1].x - open[i - 1].x, z = open[i + 1].z - open[i - 1].z, l = std::hypot(x, z);
        for (const float side : {-4.1f, 4.1f}) {
            const float px = open[i].x - side * z / l, pz = open[i].z + side * x / l;
            above = std::max(above, top(px, pz) - seen[0].at(px, pz).first);
        }
    }
    CHECK(above < 0.03f);
}

TEST_CASE("A terrain can be shaped again after more roads", "[corridors]") {

    const auto twice = terrainOf(hills, 68), once = terrainOf(hills, 68);
    Corridors a(*twice), b(*once);
    a.addRoad({{-150, 0, 20}, {150, 0, 30}});
    a.shape(*twice);
    a.addRoad({{0, 0, 24}, {10, 0, 140}});
    a.shape(*twice);
    b.addRoad({{-150, 0, 20}, {150, 0, 30}});
    b.addRoad({{0, 0, 24}, {10, 0, 140}});
    b.shape(*once);
    CHECK(twice->geometry()->getAttribute<float>("position")->array() == once->geometry()->getAttribute<float>("position")->array());
    CHECK(twice->geometry()->getIndex()->array() == once->geometry()->getIndex()->array());
}

TEST_CASE("A terrain may be moved and turned", "[corridors]") {

    const auto terrain = terrainOf(hills, 68);
    terrain->position.set(500, 20, -300);
    terrain->rotation.y = math::PI / 2;
    Corridors land(*terrain);
    land.addRoad({{400, 0, -300}, {600, 0, -290}});
    land.shape(*terrain);
    const Seen ground(*terrain);
    CHECK_THAT(ground.area, WithinAbs(320.0 * 320.0, 2.0));
    CHECK(ground.down == 0.0);
    for (float x = 410; x < 590; x += 7.f) CHECK_THAT(ground.at(x, -270.f).first, WithinAbs(land.heightAt(x, -270.f), 0.25));
}

TEST_CASE("What is not a terrain is refused", "[corridors]") {

    const auto ball = Mesh::create(SphereGeometry::create(5), MeshBasicMaterial::create());
    CHECK_THROWS_AS(Corridors(*ball), std::invalid_argument);
    CHECK_THROWS_AS(Corridors(std::function<float(float, float)>{}), std::invalid_argument);
    Corridors land(flat);
    CHECK_THROWS_AS(land.addRoad({{1, 0, 1}}), std::invalid_argument);
    CHECK_THROWS_AS(land.addPoleLine({{1, 0, 1}, {1, 0, 1}}), std::invalid_argument);
    CHECK_THROWS(land.centreline(0));
}

TEST_CASE("A side road comes in level with the road it meets", "[corridors]") {

    Corridors land(hills);
    const int main = land.addRoad({{-150, 0, 20}, {-60, 0, -40}, {20, 0, -10}, {80, 0, 40}, {150, 0, 30}});
    const auto before = land.centreline(main);
    const int side = land.addRoad({{-40, 0, -34}, {-30, 0, 30}, {-70, 0, 90}, {-20, 0, 140}});
    CHECK(land.centreline(main).size() == before.size());
    const auto p = land.centreline(side);

    // It starts on the main road, at its height, and has no step on the way out.
    float away = 1e9f, level = 0;
    for (const auto& q : before) {
        if (const float d = std::hypot(q.x - p[0].x, q.z - p[0].z); d < away) {
            away = d;
            level = q.y;
        }
    }
    CHECK(away < 1.f);
    CHECK_THAT(p[0].y, WithinAbs(level, 0.1));
    for (std::size_t i = 1; i < p.size(); ++i) {
        REQUIRE(std::abs(p[i].y - p[i - 1].y) < 0.11f * std::hypot(p[i].x - p[i - 1].x, p[i].z - p[i - 1].z) + 0.005f);
    }
}

TEST_CASE("A circuit closes", "[corridors]") {

    Corridors land(hills);
    const int ring = land.addRoad(circle(40.f), {.minRadius = 10.f});
    const auto p = land.centreline(ring);
    const float step = p[1].distanceTo(p[0]);
    CHECK_THAT(p.back().distanceTo(p.front()), WithinAbs(step, 0.05));
    for (std::size_t i = 0; i < p.size(); ++i) {
        const auto &a = p[i], &b = p[(i + 1) % p.size()], &c = p[(i + 2) % p.size()];
        REQUIRE(std::abs((c.y - b.y) - (b.y - a.y)) < 0.02f);
    }
}

TEST_CASE("The marks are where the junction wants them", "[corridors]") {

    // A main road along x, 6.5 m wide, and a side road that comes to it from +z.
    const auto marksOf = [](RoadOptions side) {
        Corridors land(flat);
        land.addRoad({{-100, 0, 0}, {100, 0, 0}});
        land.addRoad({{0, 0, 0}, {0, 0, 100}}, side);
        Box3 box;
        int triangles = 0;
        const auto roads = land.build();
        for (auto* m : named(*roads, "road marks")) {
            m->geometry()->computeBoundingBox();
            box.expandByPoint(m->geometry()->boundingBox->min());
            box.expandByPoint(m->geometry()->boundingBox->max());
            triangles += m->geometry()->getIndex()->count() / 3;
        }
        return std::pair{box, triangles};
    };

    SECTION("teeth across the half that drives in, half a metre before the edge") {
        const auto [box, triangles] = marksOf({});
        CHECK(triangles >= 3);
        // Driving towards -z, the right-hand half is the one at +x.
        CHECK(box.min().x > -0.1f);
        CHECK(box.max().x > 2.f);
        CHECK_THAT(box.min().z, WithinAbs(3.25 + 0.5, 0.06));
        CHECK_THAT(box.max().z, WithinAbs(3.25 + 0.5 + 0.6, 0.06));
        CHECK(box.min().y > -0.1f);
    }
    SECTION("one line where they must stop") {
        const auto [box, triangles] = marksOf({.junction = Junction::Stop});
        CHECK(triangles > 0);
        CHECK(box.min().x > -0.1f);
        CHECK_THAT(box.min().z, WithinAbs(3.25 + 0.5, 0.06));
        CHECK_THAT(box.max().z, WithinAbs(3.25 + 1.0, 0.06));
    }
    SECTION("none where nobody has priority, or from a drive") {
        CHECK(marksOf({.junction = Junction::Equal}).second == 0);
        CHECK(marksOf({.width = 3.f, .gravel = true}).second == 0);
    }
}

TEST_CASE("A short road between two others climbs evenly from one to the other", "[corridors]") {

    for (const float gap : {25.f, 40.f, 80.f}) {
        Corridors land([](float, float z) { return 0.15f * z; });
        land.addRoad({{-80, 0, 0}, {80, 0, 0}});
        land.addRoad({{-80, 0, gap}, {80, 0, gap}});
        const auto p = land.centreline(land.addRoad({{0, 0, 0}, {0, 0, gap}}));
        const float needed = (p.back().y - p.front().y) / (gap - 6.5f);
        float most = 0;
        for (std::size_t i = 1; i < p.size(); ++i) most = std::max(most, (p[i].y - p[i - 1].y) / (p[i].z - p[i - 1].z));
        INFO(gap);
        CHECK(needed > 0.12f);
        CHECK(most < 1.6f * needed);
    }
}

TEST_CASE("A road given in short pieces climbs as one", "[corridors]") {

    const auto steepestOf = [](const Corridors& land, int road) {
        const auto p = land.centreline(road);
        float most = 0;
        for (std::size_t i = 1; i < p.size(); ++i) {
            most = std::max(most, std::abs(p[i].y - p[i - 1].y) / std::hypot(p[i].x - p[i - 1].x, p[i].z - p[i - 1].z));
        }
        return most;
    };
    for (const float length : {8.f, 10.f, 12.f, 16.f, 20.f, 30.f, 50.f}) {
        INFO(length);
        Corridors row([](float x, float) { return 0.08f * x; });
        for (int i = 0; i < 4; ++i) row.addRoad({{length * static_cast<float>(i), 0, 0}, {length * static_cast<float>(i + 1), 0, 0}});
        for (int i = 0; i < 4; ++i) CHECK(steepestOf(row, i) < 0.1f);

        if (length < 12.f) continue;
        Corridors street([](float x, float) { return 0.08f * x; });// with others at both its ends
        street.addRoad({{-80, 0, 0}, {0, 0, 0}});
        street.addRoad({{0, 0, 0}, {length, 0, 0}});
        street.addRoad({{length, 0, 0}, {length + 80, 0, 0}});
        street.addRoad({{0, 0, 0}, {0, 0, 70}});
        street.addRoad({{length, 0, 0}, {length, 0, -70}});
        for (int i = 0; i < 5; ++i) CHECK(steepestOf(street, i) < 0.1f);
    }
}

TEST_CASE("The bed goes on evenly from one road to the next", "[corridors]") {

    const float slope = GENERATE(-0.15f, -0.08f, 0.08f, 0.15f);
    Corridors land([slope](float x, float z) { return slope * x + 0.02f * z; });
    land.addRoad({{-60, 0, 4}, {20, 0, 4}}, {.maxGrade = 0.2f});
    land.addRoad({{20, 0, 4}, {100, 0, 4}}, {.maxGrade = 0.2f});
    for (const int r : {0, 1}) {
        for (const auto& p : land.centreline(r)) CHECK_THAT(p.y - land.heightAt(p.x, p.z), WithinAbs(0.1, 0.01));
    }
}

TEST_CASE("Two roads side by side lie clear of each other's ground", "[corridors]") {

    for (const float apart : {9.f, 10.f, 12.f, 15.f, 20.f}) {
        INFO(apart);
        Corridors land([](float, float z) { return 0.12f * z; });
        land.addRoad({{-60, 0, 0}, {60, 0, 0}});
        land.addRoad({{-60, 0, apart}, {60, 0, apart}});
        const auto built = land.build();
        std::vector<Seen> seen;
        for (const auto* name : {"road surface", "road shoulder"}) {
            for (auto* mesh : named(*built, name)) seen.emplace_back(*mesh);
        }
        float over = 0, steep = 0;
        for (float z = -10.f; z < apart + 10.f; z += 0.1f) {
            const float h = land.heightAt(0.3f, z);
            for (const auto& mesh : seen) {
                if (const auto [y, n] = mesh.at(0.3f, z); n > 0) over = std::max(over, h - y);
            }
            steep = std::max(steep, std::abs(land.heightAt(0.3f, z + 0.1f) - h) / 0.1f);
        }
        CHECK(over < 0.02f);
        CHECK(steep < 1.25f);
    }
}

TEST_CASE("Roads that begin where they end, and circles given in pieces", "[corridors]") {

    const auto gives = [](const Corridors& land) {
        std::multiset<int> out;
        for (const auto& s : land.signs()) {
            if (s.sign == Sign::GiveWay) out.insert(s.road);
        }
        return out;
    };
    const std::vector<Vector3> loop{{0, 0, 0}, {40, 0, 25}, {80, 0, 0}, {40, 0, -25}, {0, 0, 0}};
    Corridors through(flat);
    through.addRoad({{0, 0, -80}, {0, 0, 80}});
    through.addRoad(loop);
    CHECK(gives(through) == std::multiset{1, 1});

    Corridors stem(flat);
    stem.addRoad(loop);
    stem.addRoad({{-80, 0, 0}, {0, 0, 0}});
    CHECK(gives(stem) == std::multiset{1});

    // Those that come to the circle give way, not a piece of it.
    for (const float r : {12.f, 14.f, 20.f, 25.f}) {
        INFO(r);
        Corridors land(flat);
        const auto at = [&](float angle, float out) { return Vector3(out * std::cos(angle), 0, out * std::sin(angle)); };
        for (int k = 0; k < 4; ++k) {
            std::vector<Vector3> piece;
            for (int i = 0; i <= 8; ++i) piece.push_back(at(-math::PI * (static_cast<float>(k) / 2 + static_cast<float>(i) / 16), r));
            land.addRoad(piece, {.width = 6.f, .oneWay = true});
        }
        for (int k = 0; k < 4; ++k) land.addRoad({at(static_cast<float>(k) * math::PI / 2, r), at(static_cast<float>(k) * math::PI / 2, 90)});
        CHECK(gives(land) == std::multiset{4, 5, 6, 7});
    }
}

TEST_CASE("What a road cannot be is refused, and what is asked in vain is told", "[corridors]") {

    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    const auto terrain = terrainOf(hills, 32);
    Corridors land(*terrain);
    const int road = land.addRoad({{-100, 0, 0}, {100, 0, 10}});
    CHECK_THROWS_AS(land.addRoad({{0, 0, 0}, {0, 0, 90}}, {.width = nan}), std::invalid_argument);
    CHECK_THROWS_AS(land.addCrossing(road, {nan, 0, 3}), std::invalid_argument);
    CHECK_THROWS_AS(land.addRoad({{-100, 0, 0}, {100, 0, 10}}), std::invalid_argument);// it is there
    CHECK_THROWS_AS(land.addRoad({{100, 0, 10}, {-100, 0, 0}}), std::invalid_argument);
    CHECK(std::isnan(land.heightAt(nan, 0)));
    CHECK(std::isnan(land.heightAt(0, nan)));
    CHECK(land.build()->children.size() == 2);// and its signs

    // Ground that could not be asked the first time leaves nothing half done.
    bool fails = true;
    Corridors late([&fails](float x, float z) {
        if (fails && x > 40.f) throw std::runtime_error("no ground there");
        return hills(x, z);
    });
    Corridors sound(hills);
    for (auto* each : {&late, &sound}) each->addRoad({{-100, 0, 0}, {100, 0, 10}});
    CHECK_THROWS_AS(late.heightAt(0, 0), std::runtime_error);
    fails = false;
    for (const auto& p : sound.centreline(0)) {
        CHECK(late.heightAt(p.x, p.z) == sound.heightAt(p.x, p.z));
        CHECK(late.blocks(p.x, p.z, 1.f));
    }
}

TEST_CASE("The asphalt stays above the lowest it may be, to its edges", "[corridors]") {

    Corridors land([](float, float) { return -2.f; });
    land.addRoad({{-60, 0, 0}, {60, 0, 0}}, {.lowest = 0.5f});
    land.addRoad({{0, 0, 0}, {0, 0, 70}}, {.lowest = 0.5f});
    const auto built = land.build();
    float lowest = 1e9f;
    for (const auto* name : {"road surface", "road corner", "road corner edge"}) {
        for (auto* mesh : named(*built, name)) {
            const auto* p = mesh->geometry()->getAttribute<float>("position");
            for (int i = 0; i < p->count(); ++i) lowest = std::min(lowest, p->getY(i));
        }
    }
    CHECK(lowest > 0.499f);
    CHECK(lowest < 0.6f);
}

TEST_CASE("No ground lies on the gravel, round a corner either", "[corridors]") {

    Corridors land([](float x, float z) { return 0.12f * x + 0.05f * z; });
    land.addRoad({{-80, 0, 0}, {80, 0, 0}});
    land.addRoad({{0, 0, -80}, {8, 0, 80}});
    const auto built = land.build();
    std::vector<Seen> gravel, all;
    for (auto* mesh : named(*built, "road shoulder")) gravel.emplace_back(*mesh);
    for (const auto* name : {"road shoulder", "road surface", "road corner", "road corner edge"}) {
        for (auto* mesh : named(*built, name)) all.emplace_back(*mesh);
    }
    const auto height = [](const std::vector<Seen>& in, float x, float z) {
        float top = -1e9f;
        for (const auto& seen : in) top = std::max(top, seen.at(x, z).first);
        return top;
    };
    int points = 0;
    float most = 0;
    for (float z = -24.f; z < 24.f; z += 0.2f) {
        for (float x = -24.f; x < 24.f; x += 0.2f) {
            const float y = height(gravel, x + 0.013f, z + 0.007f);
            if (y < -1e8f) continue;
            // Its foot goes down into the ground: not that.
            bool inside = true;
            for (int k = 0; k < 8 && inside; ++k) {
                const float t = static_cast<float>(k) * math::PI / 4;
                inside = height(all, x + 0.35f * std::cos(t), z + 0.35f * std::sin(t)) > -1e8f;
            }
            if (!inside) continue;
            ++points;
            most = std::max(most, land.heightAt(x + 0.013f, z + 0.007f) - y);
        }
    }
    CHECK(points > 500);
    CHECK(most < 0.01f);
}

TEST_CASE("A crossing goes from edge to edge", "[corridors]") {

    Corridors land(flat);
    const int road = land.addRoad({{-100, 0, 0}, {100, 0, 0}});
    land.addCrossing(road, {30, 0, 5});
    const auto roads = land.build();
    const auto marks = named(*roads, "road marks");
    REQUIRE(marks.size() == 1);
    marks[0]->geometry()->computeBoundingBox();
    const auto& box = *marks[0]->geometry()->boundingBox;
    CHECK_THAT(box.max().x - box.min().x, WithinAbs(3.0, 0.3));
    CHECK_THAT(0.5 * (box.max().x + box.min().x), WithinAbs(30.0, 0.1));
    CHECK(box.max().z - box.min().z > 5.f);
    CHECK(box.max().z < 3.26f);
    CHECK_THROWS(land.addCrossing(7, {}));
}

TEST_CASE("A road's surface has no folds", "[corridors]") {

    Corridors land(hills);
    threeRoads(land);
    land.addRoad({{100, 0, -140}, {110, 0, -80}, {118, 0, -140}}, {.minRadius = 9.f});
    const auto roads = land.build();
    int meshes = 0;
    for (const auto* name : {"road surface", "road shoulder", "road corner", "road corner edge"}) {
        for (auto* mesh : named(*roads, name)) {
            const Seen seen(*mesh);
            INFO(name);
            CHECK(seen.down < 1e-3 * seen.area);
            ++meshes;
        }
    }
    CHECK(meshes > 6);
}

TEST_CASE("A circuit that crosses earlier roads keeps its shoulders and lines", "[corridors]") {

    const auto area = [](Object3D& in, const char* name) {
        float sum = 0;
        for (auto* mesh : named(in, name)) sum += Seen(*mesh).area;
        return sum;
    };
    Corridors first(flat), later(flat);
    first.addRoad(circle(60.f));
    later.addRoad({{-140, 0, 0}, {140, 0, 0}});
    later.addRoad(circle(60.f));
    const auto a = first.build(), b = later.build();
    const auto straight = [&] {
        Corridors land(flat);
        land.addRoad({{-140, 0, 0}, {140, 0, 0}});
        return land.build();
    }();
    for (const auto* name : {"road surface", "road shoulder"}) {
        INFO(name);
        CHECK(area(*b, name) > 0.85f * (area(*a, name) + area(*straight, name)));
    }
}

TEST_CASE("Two junctions close together share the room between them", "[corridors]") {

    Corridors land(flat);
    land.addRoad({{-100, 0, 0}, {100, 0, 0}});
    land.addRoad({{-100, 0, 12}, {100, 0, 12}});// 5.5 m of grass between the two
    land.addRoad({{0, 0, -80}, {0, 0, 80}});
    // No corner of the third road lies on either of the others.
    const auto built = land.build();
    for (auto* mesh : named(*built, "road corner")) {
        Box3 box;
        box.setFromObject(*mesh);
        CHECK((box.max().z < 6.1f || box.min().z > 5.9f));
    }
}

TEST_CASE("Two side roads close together share the room between them", "[corridors]") {

    const std::vector<Vector3> left{{-6, 0, 0}, {-6, 0, 80}}, right{{6, 0, 80}, {6, 0, 0}};
    for (const auto& order : {std::array{left, right}, std::array{right, left}}) {
        Corridors land(flat);
        land.addRoad({{-100, 0, 0}, {100, 0, 0}});
        for (const auto& points : order) land.addRoad(points);
        const auto built = land.build();
        float west = 0, east = 0;
        for (auto* mesh : named(*built, "road corner")) {
            Box3 box;
            box.setFromObject(*mesh);
            if (std::abs(box.min().x + box.max().x) > 12.f) continue;// one of the outer two
            CHECK((box.max().x < 0.1f || box.min().x > -0.1f));
            (box.max().x < 0.1f ? west : east) += box.max().x - box.min().x;
        }
        CHECK(west > 1.f);
        CHECK_THAT(east, WithinAbs(west, 0.2));
    }
}

TEST_CASE("Roads that end together make one junction, in whatever order they come", "[corridors]") {

    const auto arm = [](float degrees) {
        const float t = math::degToRad(degrees);
        return std::vector<Vector3>{{0, 0, 0}, {90 * std::cos(t), 0, 90 * std::sin(t)}};
    };
    const std::vector<Vector3> across{{-90, 0, 0}, {90, 0, 0}};
    struct Layout {
        const char* name;
        std::vector<std::vector<Vector3>> roads;
        int gives;            // signs that tell to give way
        std::vector<int> main;// these never have to
        bool bend = false;    // and cut the corner, so there is grass on it
    };
    const std::vector<Layout> layouts{
            {"a road and a side road", {across, arm(90)}, 1, {0}},
            {"a road and an arm on either side", {across, arm(90), arm(270)}, 4, {0}},
            {"two halves and a side road", {arm(180), arm(0), arm(90)}, 1, {0, 1}},
            {"askew", {arm(180), arm(10), arm(60)}, 1, {0, 1}},
            {"three alike", {arm(90), arm(210), arm(330)}, 1, {}},
            {"four arms", {arm(180), arm(0), arm(90), arm(270)}, 4, {}},
            {"a side road beside a join", {arm(180), arm(0), {{6, 0, 0}, {6, 0, 90}}}, 1, {0, 1}},
            {"each on the next", {{{-90, 0, -12}, {12, 0, -12}}, {{12, 0, -90}, {12, 0, 12}}, {{90, 0, 12}, {-12, 0, 12}}, {{-12, 0, 90}, {-12, 0, -12}}}, 4, {}},
            {"a road that goes on past it", {{{-90, 0, 0}, {5, 0, 0}}, arm(90)}, 1, {0}},
            {"two halves drawn over each other", {{{-90, 0, 0}, {4, 0, 0}}, {{-4, 0, 0}, {90, 0, 0}}}, 0, {0, 1}},
            {"two halves with a gap between", {arm(180), {{6, 0, 0}, {90, 0, 0}}}, 0, {0, 1}},
            {"a bend", {arm(180), arm(90)}, 0, {0, 1}, true},
            {"a bend and a side road just before it", {arm(180), arm(90), {{-5, 0, 0}, {-5, 0, -90}}}, 1, {0, 1}, true}};

    const Height height = GENERATE(as<Height>{}, flat, hills);
    for (const auto& layout : layouts) {
        std::vector<int> order;
        for (int i = 0; i < static_cast<int>(layout.roads.size()); ++i) order.push_back(i);
        int round = 0;
        do {
            std::string text = layout.name;
            for (const int i : order) text += " " + std::to_string(i);
            INFO(text);
            Corridors land(height);
            for (const int i : order) {
                auto points = layout.roads[i];
                if ((round + i) % 2 == 1) std::reverse(points.begin(), points.end());// drawn either way
                land.addRoad(points);
            }

            // Asphalt all over it, and once. Building takes a while: only with the last road first.
            if (height == flat && !layout.bend && order.front() + 1 == static_cast<int>(order.size()) && std::is_sorted(order.begin() + 1, order.end())) {
                const auto built = land.build();
                std::vector<Seen> seen;
                for (const auto* name : {"road surface", "road corner", "road corner edge"}) {
                    for (auto* mesh : named(*built, name)) seen.emplace_back(*mesh);
                }
                int bare = 0, twice = 0;
                for (float z = -22.f; z <= 22.f; z += 0.5f) {
                    for (float x = -22.f; x <= 22.f; x += 0.5f) {
                        const bool on = std::any_of(layout.roads.begin(), layout.roads.end(), [&](const auto& r) {
                            const Vector3 way = (r[1] - r[0]).normalize();
                            const float dx = x + 0.013f - r[0].x, dz = z + 0.007f - r[0].z, s = dx * way.x + dz * way.z;
                            return s > 0.f && s < r[1].distanceTo(r[0]) && std::abs(dz * way.x - dx * way.z) < 3.f;
                        });
                        if (!on) continue;
                        int n = 0;
                        for (const auto& mesh : seen) n += mesh.at(x + 0.013f, z + 0.007f).second;
                        bare += n == 0;
                        twice += n > 1;
                    }
                }
                CHECK(bare == 0);
                CHECK(twice < 12);// where one surface goes in under another
            }

            int gives = 0;
            for (const auto& s : land.signs()) {
                if (s.sign != Sign::GiveWay) continue;
                ++gives;
                CHECK(std::none_of(layout.main.begin(), layout.main.end(), [&](int i) { return order[s.road] == i; }));
                CHECK(std::hypot(s.position.x, s.position.z) < 40.f);
            }
            CHECK(gives == layout.gives);

            // Each is still one road from there to its end, without a step.
            for (int r = 0; r < static_cast<int>(order.size()); ++r) {
                const auto p = land.centreline(r);
                const auto& ends = layout.roads[order[r]];
                for (const auto& end : ends) {
                    CHECK(std::min(std::hypot(p.front().x - end.x, p.front().z - end.z), std::hypot(p.back().x - end.x, p.back().z - end.z)) < 9.f);
                }
                float worst = 0;
                for (std::size_t i = 1; i < p.size(); ++i) {
                    const float run = std::hypot(p[i].x - p[i - 1].x, p[i].z - p[i - 1].z);
                    CHECK(run < 2.f);
                    worst = std::max(worst, std::abs(p[i].y - p[i - 1].y) / run);
                }
                // Round the smallest of blocks on a hillside there is not the length to be as gentle as was asked.
                CHECK(worst < (layout.main.empty() && layout.roads[0][0].x < 0.f ? 0.35f : 0.12f));
            }
            ++round;
        } while (std::next_permutation(order.begin(), order.end()));
    }
}

TEST_CASE("Roads are the same whether or not something is asked in between, and by whom", "[corridors]") {

    // The streets of six blocks, in no order.
    std::vector<std::vector<Vector3>> streets;
    const auto corner = [](int i, int j) { return Vector3(70.f * i - 105.f + 9.f * std::sin(5.f * i + j), 0, 70.f * j - 70.f + 9.f * std::sin(3.f * j + 2.f * i)); };
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 4; ++i) {
            if (i < 3) streets.push_back({corner(i, j), corner(i + 1, j)});
            if (j < 2) streets.push_back({corner(i, j + 1), corner(i, j)});
        }
    }
    for (std::size_t i = 0; i < streets.size(); ++i) std::swap(streets[i], streets[(7 * i + 3) % streets.size()]);

    Corridors at_once(hills), between(hills), threads(hills);
    for (const auto& s : streets) {
        at_once.addRoad(s);
        threads.addRoad(s);
        between.addRoad(s);
        static_cast<void>(between.heightAt(0, 0));
    }
    std::vector<float> a, b, c(161 * 121);
    for (int k = 0; k < 161 * 121; ++k) {
        const float x = 2.f * static_cast<float>(k % 161 - 80), z = 2.f * static_cast<float>(k / 161 - 60);
        a.push_back(at_once.heightAt(x, z));
        b.push_back(between.heightAt(x, z));
    }
    ThreadPool::shared().parallelFor(0, static_cast<int>(c.size()), [&](int k) {
        c[k] = threads.heightAt(2.f * static_cast<float>(k % 161 - 80), 2.f * static_cast<float>(k / 161 - 60));
    });
    CHECK(a == b);
    CHECK(a == c);
    CHECK(at_once.signs().size() == between.signs().size());
}

TEST_CASE("What is asked of a road holds for the part of it in a junction", "[corridors]") {

    Corridors land(flat);
    land.addRoad({{-100, 0, 0}, {0, 0, 0}});
    land.addRoad({{100, 0, 0}, {0, 0, 0}});
    land.addRoad({{0, 0, 0}, {0, 0, 100}});
    land.addCrossing(1, {13, 0, 1});
    int signs = 0;
    for (const auto& s : land.signs()) {
        if (s.sign != Sign::Crossing) continue;
        ++signs;
        CHECK(s.road == 1);
        CHECK_THAT(s.position.x, WithinAbs(13.0, 6.0));
    }
    CHECK(signs == 4);
    // To the right as each is drawn, and all the way.
    for (const int road : {0, 1}) {
        const auto p = land.beside(road, 8.f, 10.f);
        REQUIRE(p.size() == 11);
        for (const auto& q : p) CHECK_THAT(q.z, WithinAbs(road == 0 ? 8.0 : -8.0, 0.1));
        CHECK(std::abs(p.front().x - p.back().x) > 99.f);
    }
}

TEST_CASE("Guardrails stand along the drops and nowhere else", "[corridors]") {

    SECTION("on the lower side of a road along a hillside") {
        const auto slope = [](float, float z) { return 0.5f * z; };
        Corridors land(slope);
        RoadOptions o;
        const int road = land.addRoad({{-150, 0, 0}, {150, 0, 0}}, o);
        const auto rails = land.guardrails();
        REQUIRE(rails.size() == 1);
        const auto& rail = rails[0];
        CHECK(std::abs(rail.back().x - rail.front().x) > 290.f);
        const float edge = 0.5f * o.width + o.shoulder;
        for (const auto& p : rail) CHECK(-p.z > edge);
        for (const auto& p : {rail.front(), rail.back()}) CHECK(p.y < land.heightAt(p.x, p.z) - 0.1f);
        for (std::size_t i = rail.size() / 4; i < 3 * rail.size() / 4; ++i) {
            CHECK_THAT(rail[i].y - land.heightAt(rail[i].x, rail[i].z), WithinAbs(0.6, 0.1));
            CHECK(-rail[i].z < edge + 0.3f);
        }
        CHECK(land.build()->getObjectByName("guardrails") != nullptr);

        // It stops for a crossing.
        land.addCrossing(road, {10, 0, 0});
        const auto apart = land.guardrails();
        REQUIRE(apart.size() == 2);
        for (const auto& r : apart) {
            for (const auto& p : r) CHECK(std::abs(p.x - 10.f) > 2.f);
        }
    }
    SECTION("on past the place where one road goes on as another") {
        const auto slope = [](float, float z) { return 0.5f * z; };
        for (const bool turned : {false, true}) {// the second one laid towards the first, or away from it
            Corridors land(slope);
            land.addRoad({{-150, 0, 0}, {0, 0, 0}});
            land.addRoad(turned ? std::vector<Vector3>{{150, 0, 0}, {0, 0, 0}} : std::vector<Vector3>{{0, 0, 0}, {150, 0, 0}});
            const auto rails = land.guardrails();
            REQUIRE(rails.size() == 1);
            for (const auto& p : rails[0]) {
                if (std::abs(p.x) < 100.f) CHECK_THAT(p.y - land.heightAt(p.x, p.z), WithinAbs(0.6, 0.1));
            }
        }
    }
    // On a bank everywhere: a rail along each side of every road, and round every corner.
    const auto lengths = [](const std::vector<std::vector<Vector3>>& roads, float width) {
        Corridors land([](float, float) { return -5.f; });
        for (const auto& points : roads) land.addRoad(points, {.width = &points == roads.data() ? width : 6.5f, .lowest = 0.f});
        std::vector<int> out;
        for (const auto& rail : land.guardrails()) {
            float sum = 0;
            for (std::size_t i = 1; i < rail.size(); ++i) sum += std::hypot(rail[i].x - rail[i - 1].x, rail[i].z - rail[i - 1].z);
            out.push_back(static_cast<int>(sum));
        }
        std::sort(out.begin(), out.end());
        return out;
    };
    const auto isAbout = [](const std::vector<int>& a, const std::vector<int>& want) {
        return a.size() == want.size() && std::equal(a.begin(), a.end(), want.begin(), [](int p, int q) { return std::abs(p - q) < 12; });
    };
    SECTION("whichever way a side road is drawn, and however wide the main road is") {
        for (const float width : {6.f, 6.5f, 8.f, 10.f}) {
            INFO(width);
            CHECK(isAbout(lengths({{{-100, 0, 0}, {100, 0, 0}}, {{0, 0, 0}, {0, 0, 80}}}, width), {165, 165, 200}));
            CHECK(isAbout(lengths({{{-100, 0, 0}, {100, 0, 0}}, {{0, 0, 80}, {0, 0, 0}}}, width), {165, 165, 200}));
        }
    }
    SECTION("round all corners of a crossroads of arms") {
        const std::vector<Vector3> across{{-100, 0, 0}, {100, 0, 0}}, west{{-100, 0, 0}, {0, 0, 0}}, east{{0, 0, 0}, {100, 0, 0}}, north{{0, 0, 0}, {0, 0, 100}}, south{{0, 0, -100}, {0, 0, 0}};
        CHECK(isAbout(lengths({across, north, south}, 6.5f), {185, 185, 185, 185}));
        CHECK(isAbout(lengths({south, north, across}, 6.5f), {185, 185, 185, 185}));
        CHECK(isAbout(lengths({north, west, south, east}, 6.5f), {185, 185, 185, 185}));
    }
    SECTION("in one piece opposite a side road at a sharp angle") {
        for (const float degrees : {20.f, 30.f, 150.f, 160.f}) {
            const float t = math::degToRad(degrees);
            INFO(degrees);
            const auto rails = lengths({{{-150, 0, 0}, {150, 0, 0}}, {{0, 0, 0}, {120 * std::cos(t), 0, 120 * std::sin(t)}}}, 6.5f);
            CHECK(rails.size() == 3);
            CHECK(std::abs(rails.back() - 300) < 3);
        }
    }
    SECTION("round the outside of a bend made of two roads") {
        for (const float degrees : {50.f, 90.f}) {
            const float t = math::degToRad(degrees);
            INFO(degrees);
            CHECK(lengths({{{-100, 0, 0}, {0, 0, 0}}, {{0, 0, 0}, {100 * std::cos(t), 0, 100 * std::sin(t)}}}, 6.5f).size() == 2);
        }
    }
    SECTION("on past a side road on the other side, in whatever order they were laid") {
        const std::vector<Vector3> west{{-150, 0, 0}, {0, 0, 0}}, east{{0, 0, 0}, {150, 0, 0}}, north{{0, 0, 120}, {0, 0, 0}};
        for (const auto& order : {std::array{west, east, north}, std::array{west, north, east}, std::array{north, west, east}, std::array{east, north, west}}) {
            Corridors land([](float, float z) { return 0.5f * z; });
            for (const auto& points : order) land.addRoad(points);
            int below = 0;
            for (const auto& rail : land.guardrails()) {
                if (rail[rail.size() / 2].z > 0.f) continue;
                ++below;
                for (const auto& p : rail) {
                    if (std::abs(p.x) < 100.f) CHECK_THAT(p.y - land.heightAt(p.x, p.z), WithinAbs(0.6, 0.15));
                }
            }
            CHECK(below == 1);
        }
    }
    SECTION("and round both corners between two side roads") {
        // A pit between them, and hardly a straight piece from the one corner to the other.
        Corridors land([](float x, float z) { return -6.f * math::smoothstep(4.f, 6.f, 10.f - std::abs(x - 10.f)) * math::smoothstep(5.f, 7.f, z); }, 0.5f);
        land.addRoad({{-150, 0, 0}, {150, 0, 0}});
        land.addRoad({{0, 0, 0}, {0, 0, 120}});
        land.addRoad({{20, 0, 0}, {20, 0, 120}});
        const auto rails = land.guardrails();
        CHECK(!rails.empty());
        for (const auto& rail : rails) {
            for (const auto& p : {rail.front(), rail.back()}) CHECK_FALSE((p.x > 0.f && p.x < 20.f && p.z < 50.f));
        }
    }
    SECTION("evenly all the way round a circuit") {
        Corridors land([](float x, float z) { return 0.07f * z - 8.f * math::smoothstep(66.f, 86.f, std::hypot(x, z)); });
        land.addRoad(circle(60.f));
        const auto rails = land.guardrails();
        REQUIRE(rails.size() == 1);
        CHECK((rails[0].front() - rails[0].back()).length() < 0.01f);
        for (const auto& p : rails[0]) CHECK_THAT(p.y - land.heightAt(p.x, p.z), WithinAbs(0.6, 0.04));
    }
    SECTION("longer on the side the traffic comes from") {
        // A pit on the left of a one-way road, and one on the right.
        for (const float side : {-1.f, 1.f}) {
            Corridors land([side](float x, float z) { return -5.f * math::smoothstep(5.f, 12.f, side * z) * (1.f - math::smoothstep(24.f, 26.f, std::abs(x))); });
            RoadOptions o;
            o.oneWay = true;
            o.speedLimit = 80;
            land.addRoad({{-250, 0, 0}, {250, 0, 0}}, o);
            const auto rails = land.guardrails();
            REQUIRE(rails.size() == 1);
            const auto [from, to] = std::minmax(rails[0].front().x, rails[0].back().x);
            CHECK(rails[0][rails[0].size() / 2].z * side > 0.f);
            CHECK_THAT(-from - to, WithinAbs(30.0, 6.0));// 60 m before it and 30 after
        }
    }
    SECTION("and never through each other in a corner") {
        for (float from = 40.f; from < 80.f; from += 4.f) {
            // A pit beside the main road before the corner, and one beside the side road after it.
            Corridors land([from](float x, float z) {
                const float a = math::smoothstep(5.f, 10.f, z) * math::smoothstep(26.f, 28.f, -x) * (1.f - math::smoothstep(58.f, 60.f, -x)) * (1.f - math::smoothstep(20.f, 22.f, z));
                const float b = math::smoothstep(5.f, 10.f, -x) * math::smoothstep(from, from + 2.f, z) * (1.f - math::smoothstep(20.f, 22.f, -x));
                return -5.f * std::max(a, b);
            });
            land.addRoad({{-150, 0, 0}, {150, 0, 0}});
            land.addRoad({{0, 0, 0}, {0, 0, 150}});
            const auto rails = land.guardrails();
            CHECK(!rails.empty());
            float nearest = 1e9f;
            for (std::size_t i = 0; i < rails.size(); ++i) {
                for (std::size_t j = 0; j < i; ++j) {
                    for (const auto& p : rails[i]) {
                        for (const auto& q : rails[j]) nearest = std::min(nearest, std::hypot(p.x - q.x, p.z - q.z));
                    }
                }
            }
            CHECK(nearest > 0.7f);
        }
    }
    SECTION("none on level ground, or when not asked for") {
        Corridors level(flat);
        threeRoads(level);
        CHECK(level.guardrails().empty());
        CHECK(level.build()->getObjectByName("guardrails") == nullptr);
        Corridors without(hillside);
        without.addRoad({{-150, 0, 0}, {150, 0, 0}}, {.guardrails = false});
        CHECK(without.guardrails().empty());
    }
    SECTION("never on a road") {
        // Roads that cross, a roundabout with arms, and hairpins.
        Corridors land(hills);
        threeRoads(land);
        auto ring = circle(16.f);
        for (auto& p : ring) p += Vector3(100, 0, -90);
        RoadOptions oneWay;
        oneWay.oneWay = true;
        land.addRoad(ring, oneWay);
        land.addRoad({{116, 0, -90}, {150, 0, -80}});
        land.addRoad({{100, 0, -74}, {100, 0, 37}});
        Corridors climb(hillside);
        climb.addRoad({{-120, 0, -60}, {100, 0, -25}, {-100, 0, 10}, {120, 0, 45}});
        for (const auto& [on, roads] : {std::pair{&land, 6}, std::pair{&climb, 1}}) {
            const auto rails = on->guardrails();
            CHECK(rails.size() > 1);
            std::vector<std::pair<std::vector<Vector3>, float>> middles;
            for (int r = 0; r < roads; ++r) middles.emplace_back(on->centreline(r), on == &land && r == 2 ? 2.f : 3.25f);
            float nearest = 1e9f;
            for (const auto& rail : rails) {
                for (const auto& p : rail) {
                    for (const auto& [line, half] : middles) {
                        for (const auto& q : line) nearest = std::min(nearest, std::hypot(p.x - q.x, p.z - q.z) - half);
                    }
                }
            }
            CHECK(nearest > 0.35f);
        }
    }
}

TEST_CASE("Signs tell drivers what comes", "[corridors]") {

    const auto of = [](const Corridors& land, Sign sign) {
        std::vector<RoadSign> out;
        for (const auto& s : land.signs()) {
            if (s.sign == sign) out.push_back(s);
        }
        return out;
    };

    SECTION("at a junction, to those who come from the side road") {
        const auto meet = [](RoadOptions side) {
            Corridors land(flat);
            land.addRoad({{-150, 0, 0}, {150, 0, 0}});
            land.addRoad({{0, 0, 0}, {0, 0, 150}}, side);
            return land;
        };
        const auto land = meet({});
        const auto give = of(land, Sign::GiveWay);
        REQUIRE(give.size() == 1);
        CHECK(give[0].road == 1);
        CHECK(give[0].facing.z > 0.99f);// they drive towards -z, and their right is +x
        CHECK_THAT(give[0].position.x, WithinAbs(3.25 + 0.8 + 1.0, 0.1));
        CHECK(give[0].position.z > 4.f);
        CHECK(give[0].position.z < 20.f);
        CHECK(give[0].position.y - 0.5f * give[0].height > 1.9f);
        // The main road goes first, and says so on both sides of it.
        const auto first = of(land, Sign::Priority);
        REQUIRE(first.size() == 2);
        for (const auto& s : first) CHECK(s.road == 0);
        CHECK(first[0].facing.x * first[1].facing.x < -0.99f);
        CHECK(of(land, Sign::SpeedLimit).size() == 3);
        CHECK(of(land, Sign::SpeedLimit)[0].speed == 60);

        CHECK(of(meet({.junction = Junction::Stop}), Sign::Stop).size() == 1);
        CHECK(of(meet({.junction = Junction::Stop}), Sign::GiveWay).empty());
        CHECK(of(meet({.junction = Junction::Equal}), Sign::Priority).empty());
        CHECK(of(meet({.width = 3.f, .gravel = true}), Sign::GiveWay).empty());
        CHECK(of(meet({.signs = false}), Sign::GiveWay).empty());
    }
    SECTION("at a roundabout and a crossing, and none in the road") {
        Corridors land(flat);
        RoadOptions oneWay;
        oneWay.oneWay = true;
        land.addRoad(circle(18.f), oneWay);
        const int arm = land.addRoad({{18, 0, 0}, {150, 0, 0}});
        land.addRoad({{-9, 0, 15.6f}, {-60, 0, 130}});
        land.addRoad({{-9, 0, -15.6f}, {-60, 0, -130}});
        land.addCrossing(arm, {60, 0, 0});
        const auto give = of(land, Sign::GiveWay), round = of(land, Sign::Roundabout), cross = of(land, Sign::Crossing);
        REQUIRE(give.size() == 3);
        REQUIRE(round.size() == 3);
        for (std::size_t i = 0; i < 3; ++i) {
            CHECK(std::hypot(give[i].position.x - round[i].position.x, give[i].position.z - round[i].position.z) < 0.01f);
            CHECK(round[i].position.y < give[i].position.y);// under it
            CHECK(give[i].position.dot(give[i].facing) > 18.f);// looks outwards
        }
        // On both sides, seen from both.
        REQUIRE(cross.size() == 4);
        float x = 0, z = 0;
        for (const auto& s : cross) {
            x += s.facing.x;
            z += s.position.z;
            CHECK(std::abs(s.position.x - 60.f) < 5.f);
        }
        CHECK_THAT(x, WithinAbs(0, 0.01));
        CHECK_THAT(z, WithinAbs(0, 0.1));
        for (const auto& s : land.signs()) {
            CHECK_FALSE(land.blocks(s.position.x, s.position.z, 0.1f));
            CHECK(std::hypot(s.position.x, s.position.z) > 18.f);
        }
    }
    SECTION("once on each arm of a roundabout, drawn from its middle, before or after it") {
        for (const bool after : {false, true}) {
            Corridors land(flat);
            const auto ring = [&] { land.addRoad(circle(16.f), {.width = 7.f, .oneWay = true, .speedLimit = 40}); };
            if (!after) ring();
            for (int i = 0; i < 4; ++i) {
                const float t = static_cast<float>(i) * math::PI / 2;
                land.addRoad({{0, 0, 0}, {150 * std::cos(t), 0, 150 * std::sin(t)}}, {.speedLimit = i == 2 ? 40 : 60});
            }
            if (after) ring();
            const int first = after ? 0 : 1;
            std::array<int, 4> limits{}, gives{};
            for (const auto& s : land.signs()) {
                if (s.sign == Sign::SpeedLimit) ++limits.at(s.road - first);
                if (s.sign == Sign::GiveWay) ++gives.at(s.road - first);
            }
            for (int i = 0; i < 4; ++i) {
                CHECK(limits[i] == 1);
                CHECK(gives[i] == 1);
                const auto p = land.centreline(first + i);
                CHECK(std::hypot(p[0].x, p[0].z) > 15.f);// there is no road over the island
            }
        }
    }
    SECTION("in a short street too") {
        for (const float length : {50.f, 80.f, 140.f}) {
            Corridors land(flat);
            land.addRoad({{-200, 0, 0}, {200, 0, 0}});
            land.addRoad({{0, 0, 0}, {0, 0, length}}, {.speedLimit = 30});
            int told = 0;
            for (const auto& s : of(land, Sign::SpeedLimit)) told += s.speed == 30;
            CHECK(told == 1);
        }
    }
    SECTION("at a crossing right by a junction, without hiding who gives way") {
        Corridors land(flat);
        land.addRoad({{-150, 0, 0}, {150, 0, 0}});
        land.addRoad({{0, 0, 0}, {0, 0, 150}});
        land.addCrossing(1, {0, 0, 8.25f});
        const auto give = of(land, Sign::GiveWay), cross = of(land, Sign::Crossing);
        REQUIRE(give.size() == 1);
        REQUIRE(cross.size() == 4);
        int in = 0;
        for (const auto& s : cross) {
            if (s.position.x > 0.f) CHECK(s.position.z - give[0].position.z > 5.5f);// both on the right of those who drive out
            else if (s.facing.z < -0.9f) ++in;
            CHECK_FALSE(land.blocks(s.position.x, s.position.z, 0.1f));
        }
        CHECK(in == 1);// and one on the right of those who turn in
    }
    SECTION("where a road goes on as another") {
        for (const bool turned : {false, true}) {
            Corridors land(flat);
            land.addRoad({{-300, 0, 0}, {0, 0, 0}}, {.speedLimit = 80});
            std::vector<Vector3> points{{0, 0, 0}, {40, 0, 0}, {40, 0, 200}};// a bend to the right soon after
            if (turned) std::reverse(points.begin(), points.end());
            land.addRoad(points, {.speedLimit = 50});
            const auto right = of(land, Sign::BendRight), left = of(land, Sign::BendLeft), limits = of(land, Sign::SpeedLimit);
            REQUIRE(right.size() == 1);
            CHECK(right[0].road == 0);
            CHECK(right[0].facing.x < -0.99f);
            CHECK(right[0].position.z > 4.f);
            REQUIRE(left.size() == 1);
            CHECK(left[0].road == 1);
            CHECK(of(land, Sign::ArrowRight).size() >= 3);// for those who come from the faster road
            CHECK(of(land, Sign::ArrowLeft).empty());
            REQUIRE(limits.size() == 2);
            for (const auto& s : limits) {
                CHECK(s.speed == (s.road == 0 ? 80 : 50));
                CHECK((s.road == 0 ? s.facing.x : -s.facing.x) > 0.99f);// each as one enters it
            }
        }
    }
    SECTION("round each of several bends") {
        Corridors land(flat);
        land.addRoad({{-150, 0, 0}, {0, 0, 0}, {0, 0, 70}, {70, 0, 70}, {70, 0, 220}}, {.minRadius = 25.f});
        CHECK(of(land, Sign::BendsRight).size() == 1);
        CHECK(of(land, Sign::BendsLeft).size() == 1);// from the other end the first is to the left
    }
    SECTION("with arrows for one direction in each bend") {
        const float apart = GENERATE(70.f, 46.f);// or one right after the other
        const bool oneWay = GENERATE(false, true);
        INFO(apart << " m between them, " << (oneWay ? "one way" : "both ways"));
        Corridors land(flat);
        const std::array corners{Vector3(0, 0, 0), Vector3(0, 0, apart), Vector3(apart, 0, apart)};
        land.addRoad({{-150, 0, 0}, corners[0], corners[1], corners[2], {apart, 0, 220}}, {.oneWay = oneWay, .minRadius = 25.f});
        std::array<std::array<int, 2>, 3> arrows{};
        for (const auto& s : land.signs()) {
            if (s.sign != Sign::ArrowRight && s.sign != Sign::ArrowLeft) continue;
            const auto nearest = std::min_element(corners.begin(), corners.end(), [&](const Vector3& a, const Vector3& b) {
                return std::hypot(s.position.x - a.x, s.position.z - a.z) < std::hypot(s.position.x - b.x, s.position.z - b.z);
            });
            ++arrows[nearest - corners.begin()][s.sign == Sign::ArrowRight ? 0 : 1];
        }
        // For those who come faster: at both ends the ones who drive in from there.
        const std::array<int, 3> told{0, 1, oneWay ? 0 : 1};
        for (int i = 0; i < 3; ++i) {
            CHECK(arrows[i][told[i]] >= 3);
            CHECK(arrows[i][1 - told[i]] == 0);
        }
    }
    SECTION("once, where a circuit is crossed at its first point") {
        Corridors land(flat);
        land.addRoad(circle(60.f));
        land.addRoad({{120, 0, 9}, {60, 0, 0}, {0, 0, -9}});
        std::array<int, 2> count{};
        for (const auto& s : of(land, Sign::Priority)) ++count[s.facing.z > 0.f ? 1 : 0];
        CHECK(count == std::array{1, 1});
    }
    SECTION("that another limit has ended") {
        for (const bool mainFirst : {true, false}) {
            Corridors land(flat);
            const std::vector<Vector3> along{{-150, 0, 0}, {150, 0, 0}}, across{{0, 0, -150}, {0, 0, 150}};
            land.addRoad(mainFirst ? along : across, {.speedLimit = mainFirst ? 80 : 50});
            land.addRoad(mainFirst ? across : along, {.speedLimit = mainFirst ? 50 : 80});
            int general = 0;
            for (const auto& s : of(land, Sign::SpeedLimit)) general += s.speed == 80 ? 1 : 0;
            CHECK(general == 2);
        }
        Corridors same(flat);
        same.addRoad({{-150, 0, 0}, {150, 0, 0}}, {.speedLimit = 80});
        same.addRoad({{0, 0, 0}, {0, 0, 150}}, {.speedLimit = 80});
        CHECK(of(same, Sign::SpeedLimit).empty());
        CHECK(of(same, Sign::Priority).size() == 2);
    }
    SECTION("before a sharp bend and round it") {
        const std::vector<Vector3> points{{-200, 0, 0}, {0, 0, 0}, {0, 0, 200}};// driving on, it bends to the right
        Corridors land(flat);
        land.addRoad(points, {.speedLimit = 70, .minRadius = 30.f});
        const auto right = of(land, Sign::BendRight), left = of(land, Sign::BendLeft);
        REQUIRE(right.size() == 1);
        REQUIRE(left.size() == 1);
        CHECK(right[0].facing.x < -0.99f);
        CHECK(right[0].position.z > 4.f);
        CHECK(right[0].position.x < -120.f);
        CHECK(left[0].facing.z > 0.99f);
        CHECK(left[0].position.x > 4.f);
        // Both come as fast. The arrows are for those who have the outside on their own side, and turn their backs on the others.
        const auto arrows = of(land, Sign::ArrowLeft);
        CHECK(arrows.size() >= 3);
        CHECK(of(land, Sign::ArrowRight).empty());
        for (const auto& s : arrows) {
            CHECK((s.position.z < -4.f || s.position.x > 4.f));// on the outside
            CHECK(s.facing.z > 0.5f);
        }
        // Not where the speed suits it.
        Corridors slow(flat);
        slow.addRoad(points, {.speedLimit = 30, .minRadius = 60.f});
        CHECK(slow.signs().empty());
        CHECK_THROWS_AS(slow.addRoad({{0, 0, 50}, {50, 0, 90}}, {.speedLimit = 0}), std::invalid_argument);
    }
}

TEST_CASE("Rails and signs are closed towards those who see them", "[corridors]") {

    Corridors land(hillside);
    land.addRoad({{-120, 0, -60}, {100, 0, -25}, {-100, 0, 10}, {120, 0, 45}});
    land.addRoad({{0, 0, 27}, {-20, 0, 100}}, {.junction = Junction::Stop});
    land.addCrossing(0, {30, 0, 35});
    const auto built = land.build();
    int seen = 0;
    for (const auto* name : {"guardrails", "signs"}) {
        auto* group = built->getObjectByName(name);
        REQUIRE(group != nullptr);
        group->traverseType<Mesh>([&](Mesh& m) {
            const auto g = m.geometry();
            const auto *p = g->getAttribute<float>("position"), *n = g->getAttribute<float>("normal");
            const auto& index = g->getIndex()->array();
            int wrong = 0;
            for (std::size_t t = 0; t + 2 < index.size(); t += 3) {
                std::array<Vector3, 3> v;
                Vector3 normal, one;
                for (int k = 0; k < 3; ++k) {
                    p->setFromBufferAttribute(v[k], index[t + k]);
                    n->setFromBufferAttribute(one, index[t + k]);
                    normal += one;
                }
                Vector3 face = v[1] - v[0];
                face.cross(v[2] - v[0]);
                if (face.length() > 1e-7f && face.dot(normal) < 0.f) ++wrong;
                ++seen;
            }
            CHECK(wrong == 0);
        });
    }
    CHECK(seen > 1000);
}

TEST_CASE("Poles stand off the roads and hold the wires up", "[corridors]") {

    Corridors land(hills);
    threeRoads(land);
    const PoleLineOptions o;
    const int line = land.addPoleLine({{-150, 0, -90}, {-30, 0, -70}, {60, 0, 10}, {150, 0, 100}}, o);
    const auto feet = land.poles(line);
    REQUIRE(feet.size() > 7);
    CHECK_THAT(feet.front().x, WithinAbs(-150.0, 0.01));
    for (std::size_t i = 0; i < feet.size(); ++i) {
        CHECK_FALSE(land.blocks(feet[i].x, feet[i].z, 0.1f));
        CHECK_THAT(feet[i].y, WithinAbs(land.heightAt(feet[i].x, feet[i].z), 0.01));
        if (i == 0) continue;
        const auto &a = feet[i - 1], &b = feet[i];
        const float span = std::hypot(b.x - a.x, b.z - a.z);
        CHECK(span < 1.25f * o.spacing);
        for (float t = 0.05f; t < 1.f; t += 0.05f) {
            const float wire = a.y + (b.y - a.y) * t + o.height - 0.35f - 4.f * o.sag * span * t * (1 - t);
            CHECK(wire - land.heightAt(a.x + (b.x - a.x) * t, a.z + (b.z - a.z) * t) > o.headroom - 0.5f);
        }
    }

    const auto built = land.build();
    CHECK(named(*built, "poles").size() == 1);
    CHECK(named(*built, "insulators").size() == 1);
    CHECK(named(*built, "wires").size() == 1);
}

TEST_CASE("Trees go from the path, low growth stays under the wires", "[corridors]") {

    Corridors land(flat);
    land.addRoad({{-100, 0, 0}, {100, 0, 0}});
    land.addPoleLine({{-100, 0, 50}, {100, 0, 50}});
    CHECK(land.blocks(0, 0, 0.1f));
    CHECK(land.blocks(0, 6.5f, 10.f));// beside the road
    CHECK_FALSE(land.blocks(0, 6.5f, 0.5f));
    CHECK_FALSE(land.blocks(0, 20, 10.f));
    CHECK(land.blocks(0, 53, 10.f));
    CHECK_FALSE(land.blocks(0, 53, 1.f));
    CHECK_FALSE(land.blocks(0, 55, 10.f));
}

TEST_CASE("Nothing tall stands inside a roundabout", "[corridors]") {

    RoadOptions oneWay;
    oneWay.oneWay = true;
    for (const float radius : {15.f, 40.f}) {// the middle of the larger one is far from any road
        Corridors land(flat);
        land.addRoad(circle(radius), oneWay);
        for (float r = 0.f; r < radius; r += 1.f) {
            CHECK(land.blocks(r, 0, 10.f));
            CHECK(land.blocks(0, -r, 2.f));
        }
        CHECK_FALSE(land.blocks(0, 0, 0.4f));// low growth may
        CHECK_FALSE(land.blocks(radius + 12.f, 0, 10.f));

        std::vector<Matrix4> trees(1);
        CHECK(land.clear(trees, 8.f) == 1);

        // Nor does a pole.
        const int line = land.addPoleLine({{-100, 0, 0}, {0, 0, 0}, {100, 0, 0}}, {.headroom = radius < 20.f ? 6.8f : 4.5f});
        const auto feet = land.poles(line);
        CHECK(feet.size() < 12);
        for (const auto& p : feet) CHECK(std::hypot(p.x, p.z) > radius);
    }

    // The woods inside a two-way circuit and inside a race track stay.
    Corridors around(flat);
    around.addRoad(circle(40.f));
    CHECK_FALSE(around.blocks(0, 0, 10.f));
    CHECK_THROWS_AS(around.addRoad(circle(4.f)), std::invalid_argument);// no room for a road in it
    Corridors track(flat);
    track.addRoad(circle(150.f), oneWay);
    CHECK_FALSE(track.blocks(0, 0, 10.f));
}

TEST_CASE("Clearing fells whole trees and leaves the others on the new ground", "[corridors]") {

    const auto terrain = terrainOf(hills, 320);
    Corridors land(*terrain);
    threeRoads(land);

    // Trunks and crowns in one mesh each, in a group that is moved, as cells of a stand are.
    std::vector<Matrix4> places;
    const Vector3 off(10, 3, -20);
    for (float z = -140; z <= 140; z += 7.f) {
        for (float x = -140; x <= 140; x += 7.f) {
            Matrix4 m;
            const float s = 0.8f + 0.02f * std::fmod(std::abs(x), 13.f);
            m.compose(Vector3(x, hills(x, z), z).sub(off), Quaternion(), Vector3(s, s, s));
            places.push_back(m);
        }
    }
    const auto grove = Group::create();
    grove->position.copy(off);
    std::array<std::shared_ptr<InstancedMesh>, 2> parts;
    for (int k = 0; k < 2; ++k) {
        auto g = BoxGeometry::create(1, k == 0 ? 3.f : 8.f, 1);
        g->translate(0, k == 0 ? 1.5f : 6.f, 0);
        parts[k] = InstancedMesh::create(g, MeshBasicMaterial::create(), places.size());
        for (std::size_t i = 0; i < places.size(); ++i) {
            parts[k]->setMatrixAt(i, places[i]);
            parts[k]->setColorAt(i, Color(static_cast<float>(i) / 2048.f, 0, 0));
        }
        grove->add(parts[k]);
    }

    const std::size_t gone = land.clear(*grove);
    CHECK(gone > 100);
    REQUIRE(parts[0]->count() == places.size() - gone);
    REQUIRE(parts[1]->count() == places.size() - gone);
    int moved = 0;
    for (std::size_t i = 0; i < parts[0]->count(); ++i) {
        Matrix4 a, b;
        parts[0]->getMatrixAt(i, a);
        parts[1]->getMatrixAt(i, b);
        REQUIRE(a.elements == b.elements);
        const Vector3 p = Vector3().setFromMatrixPosition(a).add(off);
        REQUIRE_FALSE(land.blocks(p.x, p.z, 10.f));
        REQUIRE_THAT(p.y, WithinAbs(land.heightAt(p.x, p.z), 0.05));
        if (std::abs(p.y - hills(p.x, p.z)) > 0.1f) ++moved;
        // Each has kept its own colour.
        Color c;
        parts[0]->getColorAt(i, c);
        const auto was = static_cast<std::size_t>(std::lround(c.r * 2048.f));
        REQUIRE_THAT(places[was].elements[12], WithinAbs(a.elements[12], 1e-3));
        REQUIRE_THAT(places[was].elements[14], WithinAbs(a.elements[14], 1e-3));
    }
    CHECK(moved > 0);

    // The same for a list.
    auto list = places;
    for (auto& m : list) {
        m.elements[12] += off.x;
        m.elements[13] += off.y;
        m.elements[14] += off.z;
    }
    CHECK(land.clear(list, 10.f) == gone);
    CHECK(list.size() == places.size() - gone);
}

TEST_CASE("Paint goes along the roads only", "[corridors]") {

    Corridors land(hills);
    land.addRoad({{-150, 0, 0}, {150, 0, 0}});
    constexpr int size = 256;
    std::vector<unsigned char> map(size * size * 4, 100);
    land.paint(map, size, 320.f);
    const auto at = [&](float x, float z) {// rows run against z
        const int column = static_cast<int>((x / 320.f + 0.5f) * size), row = static_cast<int>((0.5f - z / 320.f) * size);
        return map[(row * size + column) * 4];
    };
    CHECK(at(0, 0) != 100);
    CHECK(at(0, 140) == 100);
    CHECK(at(0, -140) == 100);
    CHECK_THROWS_AS(land.paint(map, 128, 320.f), std::invalid_argument);
}
