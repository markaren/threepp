// Solids as distance functions, and their triangles: held against formulas, and against what a
// closed surface has to be whatever the solid looks like.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/geometry/Sdf.hpp"
#include "threepp/math/MathUtils.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

    const Box3 kRoom({-1.f, -1.f, -1.f}, {1.f, 1.f, 1.f});

    struct Shape {
        std::size_t open = 0;   // edges with one triangle
        std::size_t crowded = 0;// edges with more than two, or two that run the same way
        std::size_t pinched = 0;// vertices at which more than one fan of triangles meets
        std::size_t turned = 0; // triangles that face away from their corners' normals
        std::size_t pieces = 0;
        float area = 0.f, volume = 0.f;
        std::set<unsigned int> rim;// the vertices on open edges
    };

    Shape study(const sdf::Surface& s) {
        Shape r;
        std::map<std::pair<unsigned int, unsigned int>, int> ways;
        std::vector<unsigned int> piece(s.positions.size());
        for (unsigned int v = 0; v < piece.size(); ++v) piece[v] = v;
        const auto root = [&](unsigned int v) {
            while (piece[v] != v) v = piece[v] = piece[piece[v]];
            return v;
        };
        // Round each vertex, the far edges of its triangles: from one neighbour to the next.
        std::vector<std::map<unsigned int, unsigned int>> next(s.positions.size());
        for (std::size_t i = 0; i < s.index.size(); i += 3) {
            const unsigned int t[3]{s.index[i], s.index[i + 1], s.index[i + 2]};
            const Vector3 &a = s.positions[t[0]], &b = s.positions[t[1]], &c = s.positions[t[2]];
            Vector3 n;
            n.crossVectors(b - a, c - a);
            r.area += 0.5f * n.length(), r.volume += a.dot(n) / 6.f;
            r.turned += n.dot(s.normals[t[0]] + s.normals[t[1]] + s.normals[t[2]]) < 0.f;
            for (int k = 0; k < 3; ++k) {
                ++ways[{t[k], t[(k + 1) % 3]}];
                piece[root(t[k])] = root(t[0]);
                next[t[k]][t[(k + 1) % 3]] = t[(k + 2) % 3];
            }
        }
        for (const auto& [edge, n] : ways) {
            const auto back = ways.find({edge.second, edge.first});
            r.crowded += n > 1;
            if (back == ways.end()) ++r.open, r.rim.insert(edge.first), r.rim.insert(edge.second);
        }
        for (unsigned int v = 0; v < next.size(); ++v) {
            r.pieces += root(v) == v;
            if (next[v].empty() || r.rim.count(v)) continue;
            std::size_t steps = 0;
            unsigned int at = next[v].begin()->first;
            const unsigned int from = at;
            do {
                const auto to = next[v].find(at);
                if (to == next[v].end()) break;
                at = to->second, ++steps;
            } while (at != from && steps <= next[v].size());
            r.pinched += steps != next[v].size();
        }
        return r;
    }

}// namespace

TEST_CASE("The shapes are as far away as their formulas say") {

    CHECK_THAT(sdf::sphere({3.f, 4.f, 0.f}, {}, 2.f), WithinAbs(3.f, 1e-5f));
    CHECK_THAT(sdf::ellipsoid({0.f, 0.f, 3.f}, {}, {1.f, 2.f, 3.f}), WithinAbs(0.f, 1e-5f));
    CHECK_THAT(sdf::ellipsoid({}, {}, {1.f, 2.f, 3.f}), WithinAbs(-1.f, 1e-5f));
    CHECK_THAT(sdf::cone({0.f, 1.f, 5.f}, {}, {0.f, 2.f, 0.f}, 1.f, 3.f), WithinAbs(3.f, 1e-5f));
    CHECK_THAT(sdf::capsule({0.f, 5.f, 0.f}, {}, {0.f, 2.f, 0.f}, 1.f), WithinAbs(2.f, 1e-5f));
    CHECK_THAT(sdf::box({4.f, 5.f, 0.f}, {}, {1.f, 1.f, 1.f}), WithinAbs(5.f, 1e-5f));
    CHECK_THAT(sdf::box({}, {}, {1.f, 2.f, 3.f}, 0.5f), WithinAbs(-1.f, 1e-5f));
    CHECK_THAT(sdf::cylinder({4.f, 5.f, 0.f}, {}, 1.f, 1.f), WithinAbs(5.f, 1e-5f));
    CHECK_THAT(sdf::torus({3.f, 4.f, 0.f}, {}, 3.f, 1.f), WithinAbs(3.f, 1e-5f));
    CHECK_THAT(sdf::halfspace({0.f, 2.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 1.f, 0.f}), WithinAbs(1.f, 1e-5f));
    CHECK_THAT(sdf::tube({0.f, 1.f, 3.f}, {{{0.f, 0.f, 0.f}, 1.f}, {{0.f, 2.f, 0.f}, 1.f}, {{4.f, 2.f, 0.f}, 1.f}}), WithinAbs(2.f, 1e-5f));

    // A quarter turn round z: what was along x is along y.
    const Quaternion turn(0.f, 0.f, std::sqrt(0.5f), std::sqrt(0.5f));
    const Vector3 q = sdf::local({1.f, 3.f, 0.f}, {1.f, 0.f, 0.f}, turn);
    CHECK((q - Vector3(3.f, 0.f, 0.f)).length() < 1e-5f);
}

TEST_CASE("A blend is felt only where the two are near each other") {

    CHECK(sdf::join(1.f, 2.f, 0.5f) == 1.f);
    CHECK_THAT(sdf::join(1.f, 1.f, 0.4f), WithinAbs(0.9f, 1e-6f));
    CHECK(sdf::join(1.f, 2.f) == 1.f);
    CHECK(sdf::meet(1.f, 2.f) == 2.f);
    CHECK_THAT(sdf::meet(1.f, 1.f, 0.4f), WithinAbs(1.1f, 1e-6f));
    CHECK(sdf::cut(-1.f, -3.f) == 3.f);
    CHECK(sdf::cut(-1.f, 3.f) == -1.f);
}

TEST_CASE("Noise is smooth, fills its range and hangs on its seed") {

    float low = 0.f, high = 0.f, jump = 0.f, apart = 0.f, cells = 0.f;
    for (int i = 0; i < 20000; ++i) {
        const Vector3 p = Vector3(0.0137f, 0.0071f, -0.0093f) * static_cast<float>(i - 10000);
        for (const float v : {sdf::noise(p), sdf::fbm(p), sdf::ridged(p)}) low = std::min(low, v), high = std::max(high, v);
        jump = std::max(jump, std::abs(sdf::noise(p + Vector3(1e-3f, 0.f, 0.f)) - sdf::noise(p)));
        apart += std::abs(sdf::noise(p, 1) - sdf::noise(p, 2)) / 20000.f;
        const auto c = sdf::cells(p);
        cells = std::max(cells, c.nearest);
        if (!(c.nearest <= c.next && c.number >= 0.f && c.number <= 1.f)) FAIL("a cell that is none");
    }
    CHECK(low >= -1.f);
    CHECK(high <= 1.f);
    CHECK(low < -0.7f);
    CHECK(high > 0.7f);
    CHECK(jump < 0.01f);
    CHECK(apart > 0.2f);
    CHECK(cells < 1.8f);
}

TEST_CASE("A ball's surface is round, closed, in one piece and faces out") {

    const float cell = 0.05f;
    const auto s = sdf::mesh([](const Vector3& p) { return sdf::sphere(p, {0.1f, 0.f, -0.1f}, 0.7f); }, kRoom, cell);
    const Shape shape = study(s);
    CHECK(shape.open == 0);
    CHECK(shape.crowded == 0);
    CHECK(shape.pinched == 0);
    CHECK(shape.turned == 0);
    CHECK(shape.pieces == 1);
    CHECK_THAT(shape.area, WithinRel(4.f * math::PI * 0.49f, 0.005f));
    CHECK_THAT(shape.volume, WithinRel(4.f / 3.f * math::PI * 0.343f, 0.005f));
    float off = 0.f, askew = 0.f;
    for (std::size_t i = 0; i < s.positions.size(); ++i) {
        const Vector3 q = s.positions[i] - Vector3(0.1f, 0.f, -0.1f);
        off = std::max(off, std::abs(q.length() - 0.7f)), askew = std::max(askew, (q * (1.f / q.length()) - s.normals[i]).length());
    }
    CHECK(off < 2e-6f);
    CHECK(askew < 1e-3f);

    const auto g = s.geometry();
    CHECK(g->getAttribute<float>("position")->count() == static_cast<int>(s.positions.size()));
    CHECK(g->getIndex()->count() == static_cast<int>(s.index.size()));
}

TEST_CASE("However a solid folds and touches itself, its surface is a proper one") {

    // Noise about as fine as the grid has every kind of cell in it, next to every other.
    for (int seed = 0; seed < 6; ++seed) {
        const auto rough = [&](const Vector3& p) { return 0.1f * sdf::noise(p * 9.f, seed) + 0.1f * std::max(p.length() - 0.8f, 0.f) * 8.f; };
        const auto s = sdf::mesh(rough, {{-1.2f, -1.2f, -1.2f}, {1.2f, 1.2f, 1.2f}}, 0.08f);
        const Shape shape = study(s);
        CAPTURE(seed, s.positions.size());
        CHECK(s.positions.size() > 3000);
        CHECK(shape.open == 0);
        CHECK(shape.crowded == 0);
        CHECK(shape.pinched == 0);
    }
    // And signs without any order at all, which leave no kind of cell out.
    const auto chaos = [](const Vector3& p) {
        const auto h = sdf::detail::hash(static_cast<int>(std::lround(p.x * 10.f)), static_cast<int>(std::lround(p.y * 10.f)), static_cast<int>(std::lround(p.z * 10.f)), 3);
        return p.length() > 0.95f ? 0.1f : (h & 1u ? 0.1f : -0.1f) * (0.2f + static_cast<float>(h >> 8 & 255u) / 255.f);
    };
    sdf::MeshOptions still;
    still.pulls = 0;
    const Shape shape = study(sdf::mesh(chaos, kRoom, 0.1f, still));
    CHECK(shape.open == 0);
    CHECK(shape.crowded == 0);
    CHECK(shape.pinched == 0);
}

TEST_CASE("It is followed wherever it leads, and little else is looked at") {

    // Distances that are four times too large, as noise and stretching can make them.
    const auto thread = [](const Vector3& p) { return 4.f * (std::hypot(p.x - 0.5f * std::sin(6.f * p.y), p.z - 0.5f * std::cos(5.f * p.y)) - 0.03f); };
    const Box3 box({-1.f, -1.f, -1.f}, {1.f, 1.f, 1.f});
    std::atomic<std::size_t> asked{0};
    const auto s = sdf::mesh([&](const Vector3& p) { ++asked; return thread(p); }, box, 0.01f);
    const Shape shape = study(s);
    CHECK(shape.pieces == 1);
    CHECK(shape.crowded == 0);
    float low = 1.f, high = -1.f;
    for (const auto& p : s.positions) low = std::min(low, p.y), high = std::max(high, p.y);
    CHECK(low == -1.f);
    CHECK_THAT(high, WithinAbs(1.f, 1e-5f));
    CHECK(asked.load() < 201u * 201u * 201u / 5u);
}

TEST_CASE("Where a solid runs out of the box its surface ends on the box, so two halves meet") {

    const auto ball = [](const Vector3& p) { return sdf::sphere(p, {}, 0.6f) + 0.02f * std::sin(9.f * p.y) * std::cos(7.f * p.z); };
    const float cell = 0.04f;
    const auto s = sdf::mesh(ball, {{0.f, -1.f, -1.f}, {1.f, 1.f, 1.f}}, cell);
    const Shape shape = study(s);
    CHECK(shape.crowded == 0);
    CHECK(shape.pieces == 1);
    REQUIRE(!shape.rim.empty());
    float off = 0.f;
    std::size_t astray = 0;
    for (std::size_t v = 0; v < s.positions.size(); ++v) {
        const bool rim = shape.rim.count(static_cast<unsigned int>(v)) > 0;
        astray += rim != (s.positions[v].x == 0.f);
        if (rim) off = std::max(off, std::abs(ball(s.positions[v])));
    }
    CHECK(astray == 0);
    CHECK(off < 1e-4f);
    CHECK_THAT(shape.area, WithinRel(2.f * math::PI * 0.36f, 0.02f));
}

TEST_CASE("Where the grid is finer it is one surface all the same") {

    // Boxes anywhere, one in another and across each other, up to three times halved: in noise, and in signs without any order,
    // which leave out no way in which small cells and large ones can meet.
    std::mt19937 random(11);
    const auto any = [&](float from, float to) { return from + (to - from) * static_cast<float>(random() >> 8) / 16777216.f; };
    for (int run = 0; run < 16; ++run) {
        const bool chaos = run % 2 == 1;
        const float cell = 0.1f;
        sdf::MeshOptions o;
        if (chaos) o.pulls = 0;
        for (int k = 0; k <= run % 4; ++k) {
            const Vector3 at(any(-1.f, 1.f), any(-1.f, 1.f), any(-1.f, 1.f)), half(any(0.f, 0.4f), any(0.f, 0.4f), any(0.f, 0.4f));
            o.finer.push_back({{at - half, at + half}, cell / any(1.2f, 7.9f)});
        }
        const auto solid = [&](const Vector3& p) {
            if (!chaos) return 0.1f * sdf::noise(p * 9.f, run) + 0.8f * std::max(p.length() - 0.75f, 0.f);
            const auto h = sdf::detail::hash(static_cast<int>(std::lround(p.x * 80.f)), static_cast<int>(std::lround(p.y * 80.f)), static_cast<int>(std::lround(p.z * 80.f)), static_cast<unsigned int>(run));
            return p.length() > 0.95f ? 0.1f : (h & 1u ? 0.1f : -0.1f) * (0.2f + static_cast<float>(h >> 8 & 255u) / 255.f);
        };
        const auto s = sdf::mesh(solid, kRoom, cell, o);
        const Shape shape = study(s);
        CAPTURE(run, s.positions.size());
        CHECK(s.positions.size() > 2000);
        CHECK(shape.open == 0);
        CHECK(shape.crowded == 0);
        CHECK(shape.pinched == 0);
    }
}

TEST_CASE("The grid is finer in a box, and elsewhere as it was") {

    const auto ball = [](const Vector3& p) { return sdf::sphere(p, {}, 0.7f); };
    const auto with = [](const Box3& box, float cell) {
        sdf::MeshOptions o;
        o.finer.push_back({box, cell});
        return o;
    };
    const float cell = 0.08f;
    const Box3 corner({0.2f, 0.2f, 0.2f}, {1.f, 1.f, 1.f});
    const auto plain = sdf::mesh(ball, kRoom, cell), s = sdf::mesh(ball, kRoom, cell, with(corner, 0.02f));
    const Shape shape = study(s);
    CHECK(shape.open == 0);
    CHECK(shape.pieces == 1);
    CHECK(shape.turned == 0);
    CHECK_THAT(shape.area, WithinRel(4.f * math::PI * 0.49f, 0.01f));
    CHECK_THAT(shape.volume, WithinRel(4.f / 3.f * math::PI * 0.343f, 0.01f));

    float longest = 0.f, off = 0.f;
    for (std::size_t t = 0; t < s.index.size(); t += 3)
        for (std::size_t k = 0; k < 3; ++k) {
            const Vector3 &a = s.positions[s.index[t + k]], &b = s.positions[s.index[t + (k + 1) % 3]];
            if (corner.containsPoint(a) && corner.containsPoint(b)) longest = std::max(longest, a.distanceTo(b));
        }
    CHECK(longest < 3.f * 0.02f);
    for (const auto& p : s.positions) off = std::max(off, std::abs(ball(p)));
    CHECK(off < 1e-5f);
    const auto away = [](const sdf::Surface& of) {
        std::set<std::array<float, 3>> all;
        for (const auto& p : of.positions)
            if (p.x < 0.f) all.insert({p.x, p.y, p.z});
        return all;
    };
    CHECK(away(s).size() > 200);
    CHECK(away(s) == away(plain));

    // One that is no finer, or where nothing is, changes nothing, and neither does asking for many points at once.
    for (const auto& o : {with(corner, 0.1f), with({{0.9f, 0.9f, 0.9f}, {1.f, 1.f, 1.f}}, 0.02f), with({{3.f, 3.f, 3.f}, {4.f, 4.f, 4.f}}, 0.02f)}) {
        const auto same = sdf::mesh(ball, kRoom, cell, o);
        CHECK(same.index == plain.index);
        CHECK(same.positions == plain.positions);
    }
    const auto many = sdf::meshInBatches(sdf::inBatches(ball), kRoom, cell, with(corner, 0.02f), 3000);
    CHECK(many.index == s.index);
    CHECK(many.positions == s.positions);

    // Where the solid runs out of the room its surface still ends there.
    const auto half = sdf::mesh(ball, {{0.f, -1.f, -1.f}, {1.f, 1.f, 1.f}}, cell, with({{-0.2f, 0.4f, -0.3f}, {0.3f, 0.9f, 0.4f}}, 0.01f));
    const Shape open = study(half);
    CHECK(open.crowded == 0);
    CHECK(open.pieces == 1);
    CHECK(open.rim.size() > 80);
    float astray = 0.f;
    for (const auto v : open.rim) astray = std::max({astray, half.positions[v].x, std::abs(ball(half.positions[v]))});
    CHECK(astray < 1e-4f);
}

TEST_CASE("Crumbs are left out, and what is large is not") {

    const auto solid = [](const Vector3& p) {
        return std::min({sdf::sphere(p, {-0.4f, 0.f, 0.f}, 0.4f), sdf::sphere(p, {0.5f, 0.f, 0.f}, 0.3f), sdf::sphere(p, {0.5f, 0.7f, 0.7f}, 0.06f)});
    };
    CHECK(study(sdf::mesh(solid, kRoom, 0.04f)).pieces == 3);
    sdf::MeshOptions swept;
    swept.crumbs = 0.1f;
    const auto s = sdf::mesh(solid, kRoom, 0.04f, swept);
    const Shape shape = study(s);
    CHECK(shape.pieces == 2);
    CHECK(shape.open == 0);
    for (const auto& p : s.positions) REQUIRE(p.y < 0.5f);
}

TEST_CASE("The same solid gives the same triangles, however it is asked for") {

    const auto solid = [](const Vector3& p) { return sdf::torus(p, {}, 0.6f, 0.2f) + 0.03f * sdf::fbm(p * 7.f); };
    const auto a = sdf::mesh(solid, kRoom, 0.03f);
    std::size_t calls = 0, most = 0;
    const auto b = sdf::meshInBatches([&](const Vector3* p, float* d, std::size_t n) {
        ++calls, most = std::max(most, n);
        for (std::size_t i = 0; i < n; ++i) d[i] = solid(p[i]);
    },
                                      kRoom, 0.03f, {}, 5000);
    CHECK(a.index == b.index);
    CHECK(a.positions == b.positions);
    CHECK(a.normals == b.normals);
    CHECK(calls > 10);
    CHECK(most <= 5000);
}

TEST_CASE("A solid tells which way it faces, how open a place is and where it is sharp") {

    const auto ball = sdf::inBatches([](const Vector3& p) { return sdf::sphere(p, {}, 0.5f); });
    std::vector<Vector3> on;
    for (int i = 0; i < 2000; ++i) {
        const float z = 1.f - 2.f * (static_cast<float>(i) + 0.5f) / 2000.f, a = 2.4f * static_cast<float>(i), r = std::sqrt(1.f - z * z);
        on.emplace_back(0.5f * r * std::cos(a), 0.5f * r * std::sin(a), 0.5f * z);
    }
    const auto out = sdf::normals(ball, on, 0.01f, 999);
    const auto round = sdf::convexity(ball, on, 0.05f, 999), open = sdf::occlusion(ball, on, out, 0.1f, 999);
    float turned = 0.f, bent = 0.f, hidden = 0.f;
    for (std::size_t i = 0; i < on.size(); ++i) {
        turned = std::max(turned, out[i].distanceTo(on[i] * 2.f));
        bent = std::max(bent, std::abs(round[i] - 0.1f));// its size over the radius
        hidden = std::max(hidden, 1.f - open[i]);
    }
    CHECK(turned < 1e-3f);
    CHECK(bent < 3e-3f);
    CHECK(hidden < 1e-3f);

    // The floor of a pit, 0.2 wide and deep, in a block.
    const auto pit = sdf::inBatches([](const Vector3& p) {
        return std::max(p.y, -sdf::box(p, {}, {0.1f, 0.2f, 10.f}));
    });
    const std::vector<Vector3> places{{0.7f, 0.f, 0.f}, {0.f, -0.2f, 0.f}, {0.0999f, -0.2f, 0.f}, {0.1f, 0.f, 0.f}};
    const std::vector<Vector3> up(places.size(), Vector3(0.f, 1.f, 0.f));
    const auto light = sdf::occlusion(pit, places, up, 0.2f);
    CHECK_THAT(light[0], WithinAbs(1.f, 1e-4f));
    CHECK(light[1] > 0.3f);
    CHECK(light[1] < 0.95f);
    CHECK(light[2] < 0.05f);
    const auto edge = sdf::convexity(pit, places, 0.02f);
    CHECK_THAT(edge[0], WithinAbs(0.f, 1e-4f));
    CHECK(edge[2] < -0.4f);
    CHECK(edge[3] > 0.4f);

    // Each place may be looked at in its own way: a wave that is as long as twice the step isn't seen.
    const auto waves = sdf::inBatches([](const Vector3& p) { return p.y - 0.01f * std::sin(100.f * p.x); });
    const auto own = sdf::normals(waves, {{}, {}}, std::vector<float>{1e-3f, math::PI / 100.f});
    CHECK_THAT(own[0].x, WithinAbs(-std::sqrt(0.5f), 1e-2f));
    CHECK_THAT(own[1].x, WithinAbs(0.f, 1e-4f));
    CHECK(sdf::normals(ball, on, std::vector<float>(on.size(), 0.01f)) == out);
    CHECK_THROWS_AS(sdf::normals(ball, on, std::vector<float>(3, 0.01f)), std::invalid_argument);
    CHECK_THROWS_AS(sdf::normals(ball, on, std::vector<float>(on.size(), 0.f)), std::invalid_argument);

    CHECK(sdf::normals([](const Vector3*, float* d, std::size_t n) { std::fill_n(d, n, 1.f); }, {{}}, 0.1f).front() == Vector3());
    CHECK(sdf::normals(ball, {}, 0.1f).empty());
    CHECK_THROWS_AS(sdf::normals(ball, on, 0.f), std::invalid_argument);
    CHECK_THROWS_AS(sdf::convexity(ball, on, -1.f), std::invalid_argument);
    CHECK_THROWS_AS(sdf::occlusion(ball, on, out, 0.f), std::invalid_argument);
    CHECK_THROWS_AS(sdf::occlusion(ball, on, up, 0.1f), std::invalid_argument);
}

TEST_CASE("Nothing there is nothing, and what makes no sense is refused") {

    const auto ball = [](const Vector3& p) { return sdf::sphere(p, {}, 0.5f); };
    const auto none = sdf::mesh(ball, {{2.f, 2.f, 2.f}, {3.f, 3.f, 3.f}}, 0.1f);
    CHECK(none.empty());
    CHECK(none.positions.empty());
    CHECK(sdf::mesh([](const Vector3&) { return std::numeric_limits<float>::quiet_NaN(); }, kRoom, 0.1f).empty());
    const float endless = std::numeric_limits<float>::infinity();
    const Shape block = study(sdf::mesh([&](const Vector3& p) { return p.length() < 0.5f ? -endless : endless; }, kRoom, 0.1f));
    CHECK(block.open == 0);
    CHECK_THAT(block.volume, WithinAbs(0.52f, 0.1f));
    CHECK_THROWS_AS(sdf::mesh(ball, kRoom, 0.f), std::invalid_argument);
    CHECK_THROWS_AS(sdf::mesh(ball, Box3(), 0.1f), std::invalid_argument);
    CHECK_THROWS_AS(sdf::mesh(ball, kRoom, 1e-5f), std::length_error);
    const auto finer = [&](const Box3& box, float cell) {
        sdf::MeshOptions o;
        o.finer.push_back({box, cell});
        return sdf::mesh(ball, kRoom, 0.1f, o);
    };
    CHECK_THROWS_AS(finer(kRoom, 0.f), std::invalid_argument);
    CHECK_THROWS_AS(finer(Box3(), 0.05f), std::invalid_argument);
    CHECK_THROWS_AS(finer(kRoom, 1e-5f), std::length_error);
    CHECK_THROWS_AS(finer({{0.f, 0.f, 0.f}, {0.1f, 0.1f, 0.1f}}, 1e-30f), std::length_error);
}
