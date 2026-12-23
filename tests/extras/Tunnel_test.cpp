#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/terrain/Corridors.hpp"
#include "threepp/extras/terrain/Tunnel.hpp"
#include "threepp/extras/terrain/TunnelShape.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/lights/PointLight.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/textures/Texture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace threepp;
using namespace threepp::terrain;
using Catch::Matchers::WithinAbs;

namespace {

    float ridge(float x, float z) {// 26 m high, along z
        return 26.f * std::exp(-std::pow(std::abs(x + 0.15f * z) / 62.f, 2.6f)) + 1.5f * std::sin(x * 0.05f + 1.f) * std::cos(z * 0.06f);
    }

    const std::vector<Vector3> kAcross{{-155, 0, -8}, {-60, 0, 4}, {50, 0, -5}, {155, 0, 10}};
    const Vector3 kIn{-62, 0, 0}, kOut{62, 0, 0};

    std::shared_ptr<Mesh> terrainOf(const std::function<float(float, float)>& height, int cells, float size = 320.f) {
        auto g = PlaneGeometry::create(size, size, cells, cells);
        g->rotateX(-math::PI / 2);
        auto* p = g->getAttribute<float>("position");
        for (int i = 0; i < p->count(); ++i) p->setY(i, height(p->getX(i), p->getZ(i)));
        g->computeVertexNormals();
        return Mesh::create(g, MeshBasicMaterial::create());
    }

    // Places by a road, whose points are about a metre apart.
    class Beside {

    public:
        struct At {
            float along, side, up;// from its start, to the right of its middle, and over it
        };

        explicit Beside(std::vector<Vector3> middle): middle_(std::move(middle)), along_(middle_.size(), 0.f) {
            for (std::size_t i = 1; i < middle_.size(); ++i) along_[i] = along_[i - 1] + std::hypot(middle_[i].x - middle_[i - 1].x, middle_[i].z - middle_[i - 1].z);
        }

        [[nodiscard]] At at(const Vector3& p) const {
            constexpr std::size_t kStep = 10;// the nearest of so many first, then what is round it
            std::size_t first = 0;
            float nearest = std::numeric_limits<float>::max();
            for (std::size_t i = 0; i < middle_.size(); i += kStep) {
                const float dx = p.x - middle_[i].x, dz = p.z - middle_[i].z;
                if (const float d = dx * dx + dz * dz; d < nearest) {
                    nearest = d;
                    first = i;
                }
            }
            At out{};
            nearest = std::numeric_limits<float>::max();
            for (std::size_t i = std::max(first, kStep + 1) - kStep; i < std::min(first + kStep + 1, middle_.size()); ++i) {
                const Vector3 &a = middle_[i - 1], &b = middle_[i];
                const float ux = b.x - a.x, uz = b.z - a.z, l = along_[i] - along_[i - 1];
                if (l < 1e-6f) continue;
                const float t = std::clamp(((p.x - a.x) * ux + (p.z - a.z) * uz) / (l * l), 0.f, 1.f);
                const float dx = p.x - a.x - ux * t, dz = p.z - a.z - uz * t, d = dx * dx + dz * dz;
                if (d < nearest) {
                    nearest = d;
                    out = {along_[i - 1] + t * l, (dz * ux - dx * uz) / l, p.y - a.y - (b.y - a.y) * t};
                }
            }
            return out;
        }

        [[nodiscard]] Vector3 place(const At& at) const {
            const auto next = std::lower_bound(along_.begin() + 1, along_.end() - 1, at.along) - along_.begin();
            const Vector3 &a = middle_[next - 1], &b = middle_[next];
            const float l = along_[next] - along_[next - 1], t = (at.along - along_[next - 1]) / l;
            return {a.x + (b.x - a.x) * t - (b.z - a.z) / l * at.side, a.y + (b.y - a.y) * t + at.up, a.z + (b.z - a.z) * t + (b.x - a.x) / l * at.side};
        }

    private:
        std::vector<Vector3> middle_;
        std::vector<float> along_;
    };

    // Calls `f` with places all over the triangles of everything in it, no further apart than so. Only triangles with a
    // corner that `wanted` takes count.
    template<class W, class F>
    void overAll(Object3D& in, float apart, W&& wanted, F&& f) {
        in.updateMatrixWorld(true);
        in.traverseType<Mesh>([&](Mesh& mesh) {
            const auto g = mesh.geometry();
            const auto* p = g->getAttribute<float>("position");
            const auto* index = g->getIndex();
            auto* many = dynamic_cast<InstancedMesh*>(&mesh);
            const int corners = index ? index->count() : p->count();
            for (std::size_t k = 0; k < (many ? many->count() : 1); ++k) {
                Matrix4 m = *mesh.matrixWorld;
                if (many) {
                    Matrix4 own;
                    many->getMatrixAt(k, own);
                    m.multiply(own);
                }
                for (int t = 0; t + 2 < corners; t += 3) {
                    std::array<Vector3, 3> v;
                    for (int c = 0; c < 3; ++c) {
                        p->setFromBufferAttribute(v[c], index ? index->getX(t + c) : t + c);
                        v[c].applyMatrix4(m);
                    }
                    if (std::none_of(v.begin(), v.end(), wanted)) continue;
                    const int n = std::max(1, static_cast<int>(std::ceil(std::max({v[0].distanceTo(v[1]), v[1].distanceTo(v[2]), v[2].distanceTo(v[0])}) / apart)));
                    for (int a = 0; a <= n; ++a) {
                        for (int b = 0; a + b <= n; ++b) {
                            f((v[0] * static_cast<float>(a) + v[1] * static_cast<float>(b) + v[2] * static_cast<float>(n - a - b)) * (1.f / static_cast<float>(n)));
                        }
                    }
                }
            }
        });
    }

    // One of a road's tunnels, with the road.
    struct Seen {
        Beside by;
        RoadTunnel tunnel;
        TunnelShape shape;
        float half, from, to;// the road's, and the openings along it

        Seen(const Corridors& land, int number, const RoadOptions& road, const TunnelOptions& options)
            : by(land.centreline(land.tunnels().at(number).road)), tunnel(land.tunnels().at(number)), shape(road.width, options),
              half(0.5f * road.width), from(by.at(tunnel.openings[0]).along), to(by.at(tunnel.openings[1]).along) {}

        // How far in from the legs of the nearer end.
        [[nodiscard]] float in(float along) const { return std::min(along - from, to - along); }

        // How many places on `what` are on the road or over it, no higher than one can drive.
        [[nodiscard]] int inTheWay(Object3D& what, float headroom) const {
            int n = 0;
            const auto isNear = [&](const Vector3& p) {
                const auto at = by.at(p);
                return in(at.along) > -20.f && std::abs(at.side) < 12.f && at.up < 14.f;
            };
            overAll(what, 0.25f, isNear, [&](const Vector3& p) {
                const auto at = by.at(p);
                // The road's own surface leans a little in its bends.
                if (in(at.along) > -15.f && std::abs(at.side) < half - 0.08f && at.up > 0.25f && at.up < headroom) ++n;
            });
            return n;
        }
    };

    // Straight across it lies along x = 0, 30 m high.
    float hump(float x, float) { return 30.f * std::exp(-std::pow(std::abs(x) / 65.f, 4.f)); }

    // How much a road turns for each metre, so far along it: above 0 to the right.
    float turningAt(const Beside& by, float along) {
        const auto way = [&](float s) {
            const Vector3 a = by.place({s - 2.f, 0.f, 0.f}), b = by.place({s + 2.f, 0.f, 0.f});
            return std::atan2(b.z - a.z, b.x - a.x);
        };
        return std::remainder(way(along + 4.f) - way(along - 4.f), math::TWO_PI) / 8.f;
    }

    // The ends of the terrain's edges that have a triangle on one side only, but for those round the map.
    std::vector<Vector3> cutsIn(const Mesh& terrain, float half) {
        const auto g = terrain.geometry();
        const auto* p = g->getAttribute<float>("position");
        const auto& index = g->getIndex()->array();
        std::map<std::pair<unsigned int, unsigned int>, int> edges;
        for (std::size_t t = 0; t + 2 < index.size(); t += 3) {
            for (int k = 0; k < 3; ++k) {
                const unsigned int a = index[t + k], b = index[t + (k + 1) % 3];
                ++edges[{std::min(a, b), std::max(a, b)}];
            }
        }
        std::vector<Vector3> out;
        for (const auto& [ends, count] : edges) {
            CHECK(count <= 2);
            if (count != 1) continue;
            for (const auto i : {ends.first, ends.second}) {
                const Vector3 at(p->getX(i), p->getY(i), p->getZ(i));
                if (std::max(std::abs(at.x), std::abs(at.z)) < half - 0.01f) out.push_back(at);
            }
        }
        return out;
    }

    std::vector<Mesh*> named(Object3D& in, const std::string& name) {
        std::vector<Mesh*> out;
        in.traverseType<Mesh>([&](Mesh& m) {
            if (m.name == name) out.push_back(&m);
        });
        return out;
    }

    // Level, straight along x.
    Tunnel::Road straight(float length, float width = 6.5f) { return {.middle = {{0, 0, 0}, {length / 2, 0, 0}, {length, 0, 0}}, .bank = {}, .width = width}; }

}// namespace

TEST_CASE("Through a tunnel a road runs straight or in one even bend", "[tunnel]") {

    // For two thirds of the way it takes to stop, in and out, and no sharper than one can see so far round.
    struct Case {
        std::string name;
        std::vector<Vector3> points;
        Vector3 from, to;
        int speedLimit;
        float before, radius;
    };
    const std::vector<Vector3> winding{{-200, 0, 0}, {-120, 0, 10}, {-50, 0, -30}, {0, 0, 0}, {50, 0, 30}, {120, 0, -10}, {200, 0, 0}};
    const std::vector<Vector3> round{{-200, 0, -60}, {-60, 0, -50}, {0, 0, -30}, {40, 0, 20}, {60, 0, 60}, {80, 0, 200}};
    const std::vector<Vector3> corner{{-260, 0, -60}, {-100, 0, -60}, {0, 0, -50}, {50, 0, 0}, {60, 0, 100}, {60, 0, 260}};
    std::vector<Vector3> back{{-160, 0, -45}, {-80, 0, -45}};
    for (int i = 0; i <= 9; ++i) back.emplace_back(45.f * std::sin(i * math::PI / 9), 0.f, -45.f * std::cos(i * math::PI / 9));
    back.insert(back.end(), {{-80, 0, 45}, {-160, 0, 45}});
    const auto c = GENERATE_COPY(Case{"winding at 60", winding, {-62, 0, 0}, {62, 0, 0}, 60, 43.f, 180.f}, Case{"winding at 80", winding, {-62, 0, 0}, {62, 0, 0}, 80, 73.f, 500.f},
                                 Case{"winding at 30", winding, {-62, 0, 0}, {62, 0, 0}, 30, 14.f, 20.f}, Case{"a bend at 60", round, {-62, 0, -50}, {62, 0, 60}, 60, 43.f, 180.f},
                                 Case{"a bend at 30", round, {-62, 0, -50}, {62, 0, 60}, 30, 14.f, 20.f}, Case{"and back at 30", back, {-62, 0, -45}, {-62, 0, 45}, 30, 14.f, 20.f},
                                 Case{"far from where it was drawn", corner, {-75, 0, -60}, {58, 0, 75}, 90, 90.f, 780.f});
    INFO(c.name);
    Corridors land(hump);
    const int road = land.addRoad(c.points, {.speedLimit = c.speedLimit});
    land.addTunnel(road, c.from, c.to);
    const auto line = land.centreline(road);
    CHECK_THAT(std::hypot(line.front().x - c.points.front().x, line.front().z - c.points.front().z), WithinAbs(0.0, 0.05));
    CHECK_THAT(std::hypot(line.back().x - c.points.back().x, line.back().z - c.points.back().z), WithinAbs(0.0, 0.05));

    const Seen seen(land, 0, {}, {});
    CHECK(seen.from < seen.to);
    const float middle = turningAt(seen.by, 0.5f * (seen.from + seen.to));
    float most = 0, steepest = 0;
    for (float s = seen.from - c.before + 6.f; s <= seen.to + c.before - 6.f; s += 1.f) most = std::max(most, std::abs(turningAt(seen.by, s) - middle));
    CHECK(most < 4e-4f);
    CHECK(std::abs(middle) < 1.f / c.radius);
    for (float s = seen.from; s <= seen.to; s += 1.f) steepest = std::max(steepest, std::abs(seen.by.place({s + 0.5f, 0, 0}).y - seen.by.place({s - 0.5f, 0, 0}).y));
    CHECK(steepest < 0.051f);
}

TEST_CASE("In a tunnel the road leans one way all through", "[tunnel]") {

    // 3 cm for each metre or more, down to the inside of its bend, and where it is straight to the right.
    const float bulge = GENERATE(0.f, 60.f, -60.f);
    Corridors land(hump);
    const int road = land.addRoad({{-180, 0, 0}, {0, 0, bulge}, {180, 0, 0}});
    land.addTunnel(road, {-62, 0, 0.8f * bulge}, {62, 0, 0.8f * bulge});
    const Seen seen(land, 0, {}, {});
    const float right = bulge > 0.f ? -1.f : 1.f;// one that bulges to the right bends to the left
    CHECK(turningAt(seen.by, 0.5f * (seen.from + seen.to)) * right * std::abs(bulge) >= 0.f);
    const auto built = land.build();
    const auto kerbs = named(*built, "kerbs");
    REQUIRE(kerbs.size() == 1);
    struct Side {
        float up = 0;
        int count = 0;
        void add(float v) { up += v, ++count; }
        [[nodiscard]] float mean() const { return up / static_cast<float>(count); }
    };
    std::map<int, std::pair<Side, Side>> parts;// along it, to the left and to the right
    overAll(*kerbs[0], 0.5f, [](const Vector3&) { return true; }, [&](const Vector3& p) {
        const auto at = seen.by.at(p);
        if (seen.in(at.along) < 1.f || std::abs(at.side) > seen.half + 0.2f) return;
        auto& [l, r] = parts[static_cast<int>(at.along / 10.f)];
        (at.side < 0.f ? l : r).add(at.up);
    });
    CHECK(parts.size() > 9);
    for (const auto& [part, sides] : parts) CHECK((sides.first.mean() - sides.second.mean()) * right > 0.028f * 2.f * seen.half);
}

TEST_CASE("Two tunnels with little between them share one bend", "[tunnel]") {

    Corridors land([](float x, float z) { return hump(1.4f * (x + 75.f), z) + hump(1.4f * (x - 75.f), z); });
    const int road = land.addRoad({{-250, 0, 0}, {-120, 0, 15}, {-30, 0, -15}, {30, 0, 15}, {120, 0, -15}, {250, 0, 0}});
    land.addTunnel(road, {30, 0, 10}, {120, 0, -10});// in whatever order
    land.addTunnel(road, {-120, 0, 10}, {-30, 0, -10});
    REQUIRE(land.tunnels().size() == 2);
    const Seen a(land, 1, {}, {}), b(land, 0, {}, {});
    REQUIRE(a.to < b.from);
    for (float s = a.from - 37.f; s <= b.to + 37.f; s += 1.f) REQUIRE_THAT(turningAt(a.by, s), WithinAbs(turningAt(a.by, a.to), 4e-4));
}

TEST_CASE("Others still meet a road that its tunnel has moved", "[tunnel]") {

    Corridors land(hump);
    const std::vector<Vector3> winding{{-160, 0, 0}, {-115, 0, 26}, {-60, 0, 8}, {0, 0, -10}, {60, 0, 6}, {110, 0, -20}, {160, 0, 0}};
    const int road = land.addRoad(winding);
    land.addTunnel(road, {-62, 0, 0}, {62, 0, 0});
    const int first = land.addRoad({{-160, 0, -140}, {-160, 0, 140}}), second = land.addRoad({{160, 0, -140}, {160, 0, 140}});
    const int side = land.addRoad({{-110, 0, 140}, {-115, 0, 26}});
    const auto line = land.centreline(road);
    const auto awayFrom = [&](int other, const Vector3& p) { return std::abs(Beside(land.centreline(other)).at(p).side); };
    CHECK(awayFrom(road, winding[1]) > 5.f);
    CHECK(awayFrom(road, land.centreline(side).back()) < 0.1f);
    CHECK(awayFrom(first, line.front()) < 0.1f);
    CHECK(awayFrom(second, line.back()) < 0.1f);
    int giveWay = 0;
    for (const auto& s : land.signs()) giveWay += s.sign == Sign::GiveWay;
    CHECK(giveWay == 3);
}

TEST_CASE("A tunnel leaves its road free from end to end", "[tunnel]") {

    const int cells = GENERATE(320, 80);
    const auto climb = GENERATE(0.f, 0.06f);
    const bool isBend = GENERATE(false, true);
    INFO(cells << " cells across, " << climb << " up" << (isBend ? ", in a bend" : ""));
    if (cells == 320 && isBend) return;
    const auto terrain = terrainOf([&](float x, float z) { return ridge(x, z) + climb * x; }, cells);

    Corridors land(*terrain);
    const RoadOptions road;
    const TunnelOptions options;
    const int number = land.addRoad(isBend ? std::vector<Vector3>{{-155, 0, 60}, {-60, 0, -8}, {60, 0, -8}, {155, 0, 60}} : kAcross, road);
    land.addTunnel(number, kIn, kOut, options);
    land.shape(*terrain);
    const auto built = land.build();

    REQUIRE(land.tunnels().size() == 1);
    const Seen seen(land, 0, road, options);
    CHECK(seen.tunnel.road == number);
    CHECK_THAT(seen.to - seen.from, WithinAbs(seen.tunnel.length, 0.5));
    CHECK(seen.tunnel.length > 80.f);
    CHECK(seen.tunnel.length < 140.f);
    for (const int k : {0, 1}) {
        const auto at = seen.by.at(seen.tunnel.openings[k]);
        CHECK_THAT(at.side, WithinAbs(0.0, 0.02));
        CHECK_THAT(at.up, WithinAbs(0.0, 0.02));
        const auto& in = seen.tunnel.inward[k];
        CHECK_THAT(in.length(), WithinAbs(1.0, 1e-3));
        const auto further = seen.by.at(seen.tunnel.openings[k] + in * 3.f);
        CHECK_THAT(seen.in(further.along), WithinAbs(3.0, 0.1));
    }

    // In a bend the road leans, and what is free over it with it.
    const float headroom = options.headroom - (isBend ? 0.3f : 0.f);
    CHECK(seen.inTheWay(*terrain, headroom) == 0);
    CHECK(seen.inTheWay(*built, headroom) == 0);
    CHECK(seen.inTheWay(*built, options.headroom + 0.5f) > 0);// where the lamps are

    // The road keeps to its grade.
    const auto p = land.centreline(number);
    for (std::size_t i = 5; i < p.size(); ++i) {
        REQUIRE(std::abs(p[i].y - p[i - 5].y) < 1.02f * road.maxGrade * std::hypot(p[i].x - p[i - 5].x, p[i].z - p[i - 5].z));
    }
}

TEST_CASE("The hill comes down to the concrete of a tunnel's ends all the way round", "[tunnel]") {

    const int cells = GENERATE(320, 80);
    INFO(cells << " cells across");
    const auto terrain = terrainOf(ridge, cells);
    Corridors land(*terrain);
    const RoadOptions road;
    const TunnelOptions options;
    land.addTunnel(land.addRoad(kAcross, road), kIn, kOut, options);
    land.shape(*terrain);
    const Seen seen(land, 0, road, options);
    const auto& shape = seen.shape;

    // The terrain ends in the shell, or under the road.
    std::array<std::vector<float>, 2> round;
    for (const auto& p : cutsIn(*terrain, 160.f)) {
        const auto at = seen.by.at(p);
        INFO("along " << at.along - seen.from << ", side " << at.side << ", up " << at.up);
        REQUIRE(seen.in(at.along) > -1.f);
        REQUIRE(seen.in(at.along) < shape.run + TunnelShape::kStepMost + 0.5f);
        const float above = at.up - shape.centre, out = above > 0.f ? std::hypot(at.side, above) : std::abs(at.side);
        REQUIRE(out < shape.outer());
        if (at.up < 0.2f && out < shape.radius) continue;// under the road, which leans a little
        REQUIRE(out > shape.radius);
        if (above > 0.f) round[at.along - seen.from < seen.to - at.along ? 0 : 1].push_back(std::atan2(at.side, above));
    }
    for (auto& angles : round) {
        REQUIRE(angles.size() > 20);
        std::sort(angles.begin(), angles.end());
        float widest = std::max(angles.front() + math::PI / 2, math::PI / 2 - angles.back());
        for (std::size_t i = 1; i < angles.size(); ++i) widest = std::max(widest, angles[i] - angles[i - 1]);
        CHECK(widest < 0.12f);
    }

    // None of it hangs into the opening.
    int before = 0;
    const auto isNear = [&](const Vector3& p) {
        const auto at = seen.by.at(p);
        return std::abs(at.side) < 8.f && seen.in(at.along) > -3.f && seen.in(at.along) < 14.f;
    };
    overAll(*terrain, 0.1f, isNear, [&](const Vector3& p) {
        const auto at = seen.by.at(p);
        if (std::abs(at.side) > shape.radius || at.up < 0.2f || seen.in(at.along) < 0.f) return;
        if (seen.in(at.along) < TunnelShape::edgeAt(shape.over(at.side)) - 0.05f) ++before;
    });
    CHECK(before == 0);

    // The concrete stands a little proud. Out from its edge, along the slope that it is cut off by, the ground is close by.
    for (const bool isFar : {false, true}) {
        for (float a = -1.4f; a <= 1.41f; a += 0.1f) {
            float out = 0.f, over = 1e9f;
            while (over > 2.f && out < 2.f) {
                out += 0.05f;
                const float r = shape.outer() + out, up = shape.centre + r * std::cos(a), in = TunnelShape::edgeAt(up);
                const auto p = seen.by.place({isFar ? seen.to - in : seen.from + in, r * std::sin(a), up});
                over = p.y - land.heightAt(p.x, p.z);
            }
            INFO((isFar ? "far" : "near") << " end, " << math::radToDeg(a) << " degrees round");
            CHECK(out < 1.f);
            CHECK(over > 0.1f);
            CHECK(over < 1.3f);
        }
    }
}

TEST_CASE("Over a tunnel the hill stays as it was", "[tunnel]") {

    const auto options = GENERATE(TunnelOptions{}, TunnelOptions{.headroom = 3.f}, TunnelOptions{.verge = 2.5f});
    const auto terrain = terrainOf(ridge, 160);
    const auto before = std::dynamic_pointer_cast<BufferGeometry>(terrain->geometry()->clone());
    const int had = before->getAttribute<float>("position")->count();
    Corridors land(ridge);
    const int road = land.addRoad(kAcross);
    land.addTunnel(road, kIn, kOut, options);
    land.shape(*terrain);

    const auto *was = before->getAttribute<float>("position"), *is = terrain->geometry()->getAttribute<float>("position");
    int looked = 0;
    for (int i = 0; i < had; ++i) {
        if (std::abs(was->getX(i)) > 25.f) continue;
        REQUIRE_THAT(is->getY(i), WithinAbs(was->getY(i), 1e-4));
        ++looked;
    }
    CHECK(looked > 3000);
    for (float x = -20.f; x <= 20.f; x += 5.f) {
        for (float z = -12.f; z <= 12.f; z += 1.5f) {
            REQUIRE(land.heightAt(x, z) == ridge(x, z));
            CHECK_FALSE(land.blocks(x, z, 20.f));
        }
    }
    std::vector<Matrix4> trees(2);
    trees[0].setPosition(Vector3(0, ridge(0, 0), 0));
    trees[1].setPosition(Vector3(-100, ridge(-100, -1), -1));
    CHECK(land.clear(trees, 12.f) == 1);
    CHECK_THAT(trees[0].elements[13], WithinAbs(ridge(0, 0), 1e-3));

    constexpr int size = 256;
    std::vector<unsigned char> map(size * size * 4, 100);
    land.paint(map, size, 320.f);
    const auto isPainted = [&](float x, float z) {// rows run against z
        const int column = static_cast<int>((x / 320.f + 0.5f) * size), row = static_cast<int>((0.5f - z / 320.f) * size);
        return map[(row * size + column) * 4] != 100;
    };
    const auto line = land.centreline(road);
    CHECK(isPainted(line[line.size() / 8].x, line[line.size() / 8].z));
    for (float x = -20.f; x <= 20.f; x += 2.f) CHECK_FALSE(isPainted(x, 0));
}

TEST_CASE("Nothing grows in the mouth of a tunnel", "[tunnel]") {

    Corridors land(ridge);
    const RoadOptions road;
    const TunnelOptions options;
    land.addTunnel(land.addRoad(kAcross, road), kIn, kOut, options);
    const Seen seen(land, 0, road, options);
    int stand = 0;
    for (const bool isFar : {false, true}) {
        for (float in = -6.f; in < 14.f; in += 0.07f) {
            for (float side = -8.f; side < 8.f; side += 0.07f) {
                const auto p = seen.by.place({isFar ? seen.to - in : seen.from + in, side, 0.f});
                if (land.blocks(p.x, p.z, 0.2f)) continue;
                const float up = land.heightAt(p.x, p.z) - p.y;
                INFO("in " << in << ", side " << side << ", up " << up);
                // Beside the road and the concrete, or on the hill over it.
                REQUIRE((std::abs(side) > (in < 0.f ? seen.half + road.shoulder : seen.shape.outer()) || up > seen.shape.over(side) - 0.2f));
                ++stand;
            }
        }
    }
    CHECK(stand > 10000);
}

TEST_CASE("A road can go over a tunnel", "[tunnel]") {

    const auto terrain = terrainOf(ridge, 160);
    Corridors land(*terrain);
    const RoadOptions road;
    const TunnelOptions options;
    land.addTunnel(land.addRoad(kAcross, road), kIn, kOut, options);
    const int over = land.addRoad({{22, 0, -150}, {0, 0, 0}, {-22, 0, 150}});
    land.shape(*terrain);
    const auto built = land.build();

    const auto top = land.centreline(over);
    const auto crossing = std::min_element(top.begin(), top.end(), [](const Vector3& a, const Vector3& b) { return std::abs(a.z) < std::abs(b.z); });
    const Seen seen(land, 0, road, options);
    CHECK(seen.by.at(*crossing).up > 15.f);
    CHECK_THAT(land.heightAt(crossing->x, crossing->z), WithinAbs(crossing->y, 0.2));
    CHECK(land.blocks(crossing->x, crossing->z, 0.1f));
    for (const auto& s : land.signs()) CHECK((s.sign != Sign::GiveWay && s.sign != Sign::Priority));// they do not meet
    CHECK(seen.inTheWay(*terrain, options.headroom) == 0);
    CHECK(seen.inTheWay(*built, options.headroom) == 0);
}

TEST_CASE("A road on its bank is as wide as ever away from its tunnel", "[tunnel]") {

    // Where the ground at its side has fallen by a hand's width.
    const auto widthAt = [](const Corridors& land, float x) {
        const float level = land.heightAt(x, 3.6f);
        float out = 3.6f;
        while (out < 20.f && land.heightAt(x, out) > level - 0.1f) out += 0.01f;
        return out;
    };
    const RoadOptions road{.lowest = 4.f};
    Corridors with(hump, 2.f), without(hump, 2.f);
    with.addTunnel(with.addRoad({{-300, 0, 0}, {300, 0, 0}}, road), kIn, kOut);
    without.addRoad({{-300, 0, 0}, {300, 0, 0}}, road);
    for (const float x : {-250.f, -130.f, 130.f, 250.f}) CHECK_THAT(widthAt(with, x), WithinAbs(widthAt(without, x), 0.05));
}

TEST_CASE("Between two tunnels that cross there is rock", "[tunnel]") {

    const auto hill = [](float high) { return [high](float x, float z) { return high * std::exp(-std::pow(std::hypot(x, z) / 65.f, 4.f)); }; };
    const auto add = [](Corridors& land) {
        const int a = land.addRoad({{-170, 0, 0}, {170, 0, 0}}), b = land.addRoad({{0, 0, -170}, {0, 0, 170}});
        land.addTunnel(a, {-62, 0, 0}, {62, 0, 0});
        land.addTunnel(b, {0, 0, -62}, {0, 0, 62});
        const auto middleOf = [&](int road) {
            const auto line = land.centreline(road);
            return std::min_element(line.begin(), line.end(), [](const Vector3& p, const Vector3& q) { return std::hypot(p.x, p.z) < std::hypot(q.x, q.z); })->y;
        };
        return std::abs(middleOf(a) - middleOf(b));
    };
    Corridors land(hill(45.f)), low(hill(12.f));
    CHECK(add(land) > TunnelShape(6.5f, {}).crown + 2.f);
    CHECK(land.tunnels().size() == 2);
    CHECK_THROWS_AS(add(low), std::invalid_argument);
}

TEST_CASE("Two tunnels lie side by side", "[tunnel]") {

    const auto terrain = terrainOf(ridge, 80);
    Corridors land(*terrain);
    const RoadOptions road{.oneWay = true};
    const TunnelOptions options;
    for (const float z : {-8.f, 8.f}) land.addTunnel(land.addRoad({{-155, 0, z}, {155, 0, z}}, road), {-62, 0, z}, {62, 0, z}, options);
    land.shape(*terrain);
    const auto built = land.build();
    REQUIRE(land.tunnels().size() == 2);
    for (const int k : {0, 1}) {
        const Seen seen(land, k, road, options);
        CHECK(seen.tunnel.road == k);
        CHECK(seen.inTheWay(*terrain, options.headroom) == 0);
        CHECK(seen.inTheWay(*built, options.headroom) == 0);
    }
}

TEST_CASE("A circuit goes through the hill where it is told to", "[tunnel]") {

    std::vector<Vector3> ring;
    for (int i = 0; i <= 12; ++i) ring.emplace_back(100.f * std::cos(i * math::TWO_PI / 12), 0.f, 100.f * std::sin(i * math::TWO_PI / 12));
    Corridors land([](float x, float) { return 26.f * std::exp(-std::pow(std::abs(x) / 50.f, 2.6f)); });
    const RoadOptions road;
    const TunnelOptions options;
    const int number = land.addRoad(ring, road);
    land.addTunnel(number, {64, 0, 77}, {-64, 0, 77}, options);// the way the points go
    land.addTunnel(number, {-64, 0, -77}, {64, 0, -77}, options);
    const auto tunnels = land.tunnels();
    REQUIRE(tunnels.size() == 2);
    for (const auto& t : tunnels) {
        CHECK(t.length > 60.f);
        CHECK(t.length < 150.f);
        CHECK(t.openings[0].z * t.openings[1].z > 0.f);
        CHECK(t.openings[0].x * t.openings[1].x < 0.f);
    }
    CHECK(tunnels[0].openings[0].x * tunnels[0].openings[0].z > 0.f);
    const auto p = land.centreline(number);
    CHECK_THAT(p.front().distanceTo(p.back()), WithinAbs(0.0, 1.2));
}

TEST_CASE("Rails lead past the concrete, and signs stand clear of it", "[tunnel]") {

    Corridors land(ridge);
    const RoadOptions road;
    const TunnelOptions options;
    land.addTunnel(land.addRoad(kAcross, road), kIn, kOut, options);
    const Seen seen(land, 0, road, options);
    std::array<int, 4> ends{};// at both sides of both openings
    for (const auto& rail : land.guardrails()) {
        for (const auto& p : rail) {
            const auto at = seen.by.at(p);
            REQUIRE(seen.in(at.along) < 4.f);
            REQUIRE(std::abs(at.side) > seen.half);
            if (seen.in(at.along) > 0.5f) ++ends[(at.along > seen.from + 10.f ? 2 : 0) + (at.side > 0.f ? 1 : 0)];
        }
    }
    for (const int n : ends) CHECK(n > 0);
    for (const auto& s : land.signs()) CHECK(seen.in(seen.by.at(s.position).along) < -5.f);
}

TEST_CASE("The same tunnel comes out every time", "[tunnel]") {

    const auto make = [](Mesh& terrain, bool again) {
        Corridors land(ridge);
        land.addTunnel(land.addRoad(kAcross), kIn, kOut);
        land.shape(terrain);
        if (again) land.shape(terrain);
        return land.build();
    };
    const auto one = terrainOf(ridge, 80), two = terrainOf(ridge, 80);
    const auto a = make(*one, false), b = make(*two, true);
    CHECK(one->geometry()->getAttribute<float>("position")->array() == two->geometry()->getAttribute<float>("position")->array());
    CHECK(one->geometry()->getIndex()->array() == two->geometry()->getIndex()->array());

    int compared = 0;
    for (const auto* name : {"rims", "rim edges", "barrels", "barrel ends", "rock", "rock bolts", "kerbs", "verges", "cable ladder", "cables", "lamps"}) {
        const auto p = named(*a, name), q = named(*b, name);
        INFO(name);
        REQUIRE_FALSE(p.empty());
        REQUIRE(p.size() == q.size());
        for (std::size_t i = 0; i < p.size(); ++i) {
            CHECK(p[i]->geometry()->getAttribute<float>("position")->array() == q[i]->geometry()->getAttribute<float>("position")->array());
            const auto *m = p[i]->materialAs<MeshStandardMaterial>(), *n = q[i]->materialAs<MeshStandardMaterial>();
            REQUIRE((m && n));
            if (!m->map) continue;
            CHECK(m->map->image().data() == n->map->image().data());
            ++compared;
        }
    }
    CHECK(compared >= 3);
}

TEST_CASE("What a tunnel cannot be is refused", "[tunnel]") {

    SECTION("by the roads") {
        Corridors land(ridge);
        const int road = land.addRoad(kAcross);
        CHECK_THROWS(land.addTunnel(5, kIn, kOut));
        CHECK_THROWS_AS(land.addTunnel(road, {std::numeric_limits<float>::quiet_NaN(), 0, 0}, kOut), std::invalid_argument);
        CHECK(land.tunnels().empty());
        const auto refused = [](const std::function<void(Corridors&)>& add, float high = 1.f) {
            Corridors land([high](float x, float z) { return high * ridge(x, z); });
            add(land);
            CHECK_THROWS_AS(land.tunnels(), std::invalid_argument);
        };
        refused([](Corridors& land) { land.addTunnel(land.addRoad(kAcross), kIn, kOut); }, 0.2f);         // hardly a hill
        refused([](Corridors& land) { land.addTunnel(land.addRoad(kAcross), {-1, 0, 0}, {1, 0, 0}); });   // no way between them
        refused([](Corridors& land) { land.addTunnel(land.addRoad(kAcross), {-150, 0, 0}, {-90, 0, 0}); });// beside the hill
        refused([](Corridors& land) { land.addTunnel(land.addRoad({{0, 0, 0}, {155, 0, 10}}), {12, 0, 0}, kOut); });// it begins under it
        refused([](Corridors& land) { land.addTunnel(land.addRoad({{-155, 0, -20}, {0, 0, -20}, {30, 0, 0}, {0, 0, 20}, {-155, 0, 20}}), {-62, 0, -20}, {-62, 0, 20}); });// a hairpin
        refused([](Corridors& land) { land.addTunnel(land.addRoad({{100, 0, 0}, {0, 0, 100}, {-100, 0, 0}, {0, 0, -100}, {100, 0, 0}}), {62, 0, 80}, {62, 0, 80}); });// all the way round, or none of it
        CHECK_THROWS_AS(land.addTunnel(land.addRoad({{-155, 0, 60}, {0, 0, 60}}), {-62, 0, 60}, {62, 0, 60}), std::invalid_argument);// beyond the road's end
        for (const float x : {0.f, 55.f, 72.f}) {// a side road in it, in its end, and right before it
            refused([x](Corridors& land) {
                land.addTunnel(land.addRoad(kAcross), kIn, kOut);
                land.addRoad({{x, 0, -4}, {x, 0, 140}});
            });
            refused([x](Corridors& land) {
                land.addRoad({{x, 0, -4}, {x, 0, 140}});
                land.addTunnel(land.addRoad(kAcross), kIn, kOut);
            });
        }
    }
    SECTION("by itself") {
        CHECK_THROWS_AS(Tunnel({.middle = {{0, 0, 0}}}), std::invalid_argument);
        CHECK_THROWS_AS(Tunnel(straight(12.f)), std::invalid_argument);
        auto road = straight(40.f);
        road.bank = {0.f, 0.f};
        CHECK_THROWS_AS(Tunnel(road), std::invalid_argument);
        CHECK_THROWS_AS(Tunnel(straight(40.f, 0.f)), std::invalid_argument);
        CHECK_THROWS_AS(Tunnel(straight(40.f), {.wet = std::numeric_limits<float>::quiet_NaN()}), std::invalid_argument);
        road.bank.clear();
        road.middle[1].y = std::numeric_limits<float>::quiet_NaN();
        CHECK_THROWS_AS(Tunnel(road), std::invalid_argument);
    }
}

TEST_CASE("A tunnel by itself is as wide and as high as it is told to be", "[tunnel]") {

    const float width = GENERATE(4.f, 6.5f, 10.f);
    const float headroom = GENERATE(3.5f, 5.5f);
    INFO(width << " m wide, " << headroom << " m high");
    const TunnelOptions options{.headroom = headroom, .verge = 0.7f};
    Tunnel tunnel(straight(45.f, width), options);
    CHECK_THAT(tunnel.length(), WithinAbs(45.0, 1e-3));
    int inside = 0;
    Vector3 least(1e9f, 1e9f, 1e9f), most = least * -1.f;
    overAll(tunnel, 0.2f, [](const Vector3&) { return true; }, [&](const Vector3& p) {
        if (std::abs(p.z) < 0.5f * width - 0.11f && p.y > 0.02f && p.y < headroom) ++inside;// but for the kerbs
        least.min(p);
        most.max(p);
    });
    CHECK(inside == 0);
    CHECK(least.x > -0.5f);
    CHECK(most.x < 45.5f);
    CHECK(most.z > 0.5f * width + 0.7f);
    CHECK(most.y > headroom + 0.3f);
}

TEST_CASE("A tunnel's lamps can be dimmed, and left out", "[tunnel]") {

    Tunnel tunnel(straight(75.f), {.lampSpacing = 12.f});
    REQUIRE(tunnel.lamps().size() >= 4);
    for (std::size_t i = 1; i < tunnel.lamps().size(); ++i) CHECK_THAT(tunnel.lamps()[i].x - tunnel.lamps()[i - 1].x, WithinAbs(12.0, 2.0));
    for (const auto& p : tunnel.lamps()) CHECK(p.y >= TunnelOptions{}.headroom);
    Tunnel low(straight(40.f), {.headroom = 0.f});// never lower than one can walk
    for (const auto& p : low.lamps()) CHECK(p.y > 2.5f);

    const auto glass = named(tunnel, "lamp glass");
    REQUIRE(glass.size() == 1);
    const auto* glow = glass[0]->materialAs<MeshStandardMaterial>();
    REQUIRE(glow);
    const float bright = glow->emissiveIntensity;
    CHECK(bright > 0.f);
    const auto lightOf = [&] {
        const auto lights = tunnel.createLights();
        CHECK(lights->children.size() == tunnel.lamps().size());
        return lights->children.front()->as<PointLight>()->intensity;
    };
    const float strong = lightOf();
    tunnel.setLampIntensity(0.5f);
    CHECK_THAT(glow->emissiveIntensity, WithinAbs(0.5 * bright, 1e-3 * bright));
    CHECK_THAT(lightOf(), WithinAbs(0.5 * strong, 1e-3 * strong));

    Tunnel dark(straight(40.f), {.lampSpacing = 0.f});
    CHECK(dark.lamps().empty());
    CHECK(named(dark, "lamp glass").empty());
    CHECK(dark.createLights()->children.empty());
}
