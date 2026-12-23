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

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <set>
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
        CHECK((box.max().z < 9.5f || box.min().z > 2.5f));
    }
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
