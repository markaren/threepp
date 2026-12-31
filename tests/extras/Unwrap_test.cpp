// Surfaces laid out flat: whatever the shape, the sheet has to hold every triangle once, the right way round, at about the
// size it has, and with room about each piece.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/geometry/Sdf.hpp"
#include "threepp/extras/geometry/Unwrap.hpp"
#include "threepp/geometries/geometries.hpp"
#include "threepp/math/Vector2.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinRel;

namespace {

    using Geometry = std::shared_ptr<BufferGeometry>;

    struct Layout {
        int turned = 0, outside = 0;
        int shared = 0;     // texels that more than one triangle has the middle of
        int crowded = 0;    // texels nearer to another piece than the margin
        double strained = 0;// the share of the area with a length off by more than the limit
        double worst = 1;
    };

    Layout study(const Unwrapped& u, const UnwrapOptions& o) {
        Layout r;
        const auto& p = u.geometry->getAttribute<float>("position")->array();
        const auto& t = u.geometry->getAttribute<float>("uv")->array();
        const auto& index = u.geometry->getIndex()->array();
        for (const float v : t) r.outside += !(v >= 0.f && v <= 1.f);
        const auto n = static_cast<std::size_t>(o.size);
        std::vector<int> piece(n * n, -1);
        double whole = 0;
        for (std::size_t i = 0; i < index.size(); i += 3) {
            double at[3][3], x[3], y[3], scale = u.density / o.size;
            if (!o.detail.empty()) scale *= std::max({o.detail[u.vertices[index[i]]], o.detail[u.vertices[index[i + 1]]], o.detail[u.vertices[index[i + 2]]]});
            for (std::size_t k = 0; k < 3; ++k) {
                for (std::size_t c = 0; c < 3; ++c) at[k][c] = p[3 * index[i + k] + c];
                x[k] = t[2 * index[i + k]], y[k] = t[2 * index[i + k] + 1];
            }
            double aa = 0, ab = 0, bb = 0;
            for (std::size_t c = 0; c < 3; ++c) {
                const double a = at[1][c] - at[0][c], b = at[2][c] - at[0][c];
                aa += a * a, ab += a * b, bb += b * b;
            }
            const double twice = std::sqrt(std::max(aa * bb - ab * ab, 0.));
            if (twice < 1e-5 * std::max(aa, bb)) continue;// a line
            // Where two directions at right angles on the surface go, each of length 1.
            const double l = std::sqrt(aa), bx = ab / l, by = twice / l;
            const double px = (x[1] - x[0]) / l, py = (y[1] - y[0]) / l, qx = (x[2] - x[0] - bx * px) / by, qy = (y[2] - y[0] - bx * py) / by;
            r.turned += (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0]) < -1e-9;// more than rounding
            const double e = px * px + py * py, g = qx * qx + qy * qy, f = px * qx + py * qy, d = std::sqrt(0.25 * (e - g) * (e - g) + f * f);
            const double most = std::sqrt(0.5 * (e + g) + d) / scale, least = std::sqrt(std::max(0.5 * (e + g) - d, 1e-30)) / scale;
            whole += twice;
            // The scale is that of all pieces together, so a hair more than the limit is still within it.
            if (std::max(most, 1. / least) > 1.02 * o.stretch) r.strained += twice;
            r.worst = std::max({r.worst, most, 1. / least});

            for (auto& v : x) v *= o.size;
            for (auto& v : y) v *= o.size;
            for (int j = static_cast<int>(std::min({y[0], y[1], y[2]})); j <= static_cast<int>(std::max({y[0], y[1], y[2]})) && j < o.size; ++j)
                for (int k = static_cast<int>(std::min({x[0], x[1], x[2]})); k <= static_cast<int>(std::max({x[0], x[1], x[2]})) && k < o.size; ++k) {
                    bool in = true;
                    for (int s = 0; s < 3; ++s) {
                        const int m = (s + 1) % 3;
                        in = in && (x[m] - x[s]) * (j + 0.5 - y[s]) - (y[m] - y[s]) * (k + 0.5 - x[s]) > 1e-3 * std::hypot(x[m] - x[s], y[m] - y[s]);
                    }
                    if (!in) continue;
                    int& texel = piece[static_cast<std::size_t>(j) * n + static_cast<std::size_t>(k)];
                    r.shared += texel >= 0;
                    texel = u.pieces[i / 3];
                }
        }
        r.strained /= std::max(whole, 1e-300);
        const int far = static_cast<int>(o.margin);
        for (int j = 0; j < o.size; ++j)
            for (int k = 0; k < o.size; ++k) {
                const int mine = piece[static_cast<std::size_t>(j) * n + static_cast<std::size_t>(k)];
                if (mine < 0) continue;
                for (const auto& [dx, dy] : {std::pair{far, 0}, {0, far}}) {
                    for (int s = 1; s <= far; ++s) {
                        const int a = k + (dx > 0 ? s : 0), b = j + (dy > 0 ? s : 0);
                        if (a >= o.size || b >= o.size) break;
                        const int other = piece[static_cast<std::size_t>(b) * n + static_cast<std::size_t>(a)];
                        r.crowded += other >= 0 && other != mine;
                    }
                }
            }
        return r;
    }

    // Every corner of every triangle is the vertex it was.
    bool sameTriangles(const BufferGeometry& before, const Unwrapped& u) {
        const auto& index = u.geometry->getIndex()->array();
        const auto count = before.hasIndex() ? before.getIndex()->array().size() : static_cast<std::size_t>(before.getAttribute<float>("position")->count());
        if (index.size() != count || u.pieces.size() != count / 3) return false;
        for (std::size_t i = 0; i < count; ++i)
            if (u.vertices[index[i]] != (before.hasIndex() ? before.getIndex()->array()[i] : static_cast<unsigned int>(i))) return false;
        return static_cast<std::size_t>(u.geometry->getAttribute<float>("position")->count()) == u.vertices.size();
    }

    Geometry made(std::vector<float> positions, std::vector<unsigned int> index = {}) {
        auto g = BufferGeometry::create();
        g->setAttribute("position", FloatBufferAttribute::create(std::move(positions), 3));
        if (!index.empty()) g->setIndex(std::move(index));
        return g;
    }

}// namespace

TEST_CASE("unwrap: any shape lies flat in a few pieces") {

    struct Case {
        const char* name;
        Geometry geometry;
        int most;// pieces
    };
    const auto knob = [](const Vector3& p) {
        const float body = sdf::sphere(p, {0.f, 0.f, 0.f}, 0.6f), arm = sdf::capsule(p, {0.f, 0.f, 0.f}, {0.9f, 0.5f, 0.f}, 0.2f);
        return sdf::join(body, arm, 0.15f);
    };
    const std::vector<Case> cases{
            {"triangle", made({0, 0, 0, 1, 0, 0, 0, 1, 0}), 1},
            {"plane", PlaneGeometry::create(2, 1, 20, 20), 1},
            {"ring", RingGeometry::create(0.5f, 1.f, 64, 4), 1},
            {"box", BoxGeometry::create(1, 2, 3), 3},
            {"open cylinder", CylinderGeometry::create(1, 1, 3, 48, 10, true), 1},
            {"cylinder", CylinderGeometry::create(1, 1, 3, 48, 10), 4},
            {"cone", ConeGeometry::create(1, 2, 48, 10), 3},
            {"sphere", SphereGeometry::create(1, 48, 24), 3},// closed at its poles, though not in single precision
            {"icosahedron", IcosahedronGeometry::create(1, 5), 3},// without an index
            {"capsule", CapsuleGeometry::create(0.5f, 2, 12, 24), 4},
            {"torus", TorusGeometry::create(1, 0.3f, 16, 40), 3},
            {"knob", sdf::mesh(knob, Box3({-1.f, -1.f, -1.f}, {1.3f, 1.f, 1.f}), 0.04f).geometry(), 4}};
    for (const auto& c : cases) {
        INFO(c.name);
        UnwrapOptions o;
        o.size = 512;
        const auto u = unwrap(*c.geometry, o);
        CHECK(sameTriangles(*c.geometry, u));
        CHECK(u.count >= 1);
        CHECK(u.count <= c.most);
        CHECK(*std::max_element(u.pieces.begin(), u.pieces.end()) == u.count - 1);
        CHECK(*std::min_element(u.pieces.begin(), u.pieces.end()) == 0);
        CHECK(u.used > 0.3f);
        CHECK(u.used <= 1.f);
        const Layout l = study(u, o);
        CHECK(l.turned == 0);
        CHECK(l.outside == 0);
        CHECK(l.shared == 0);
        CHECK(l.crowded == 0);
        CHECK(l.strained < 0.08);
    }
}

TEST_CASE("unwrap: less stretch is asked for, and more pieces come of it") {

    const auto ball = SphereGeometry::create(1, 48, 24);
    UnwrapOptions loose, tight;
    loose.size = tight.size = 512;
    loose.stretch = 1.4f, tight.stretch = 1.05f;
    const auto a = unwrap(*ball, loose), b = unwrap(*ball, tight);
    CHECK(b.count > a.count);
    CHECK(study(b, tight).strained < 0.08);
    CHECK(study(b, tight).worst < study(a, loose).worst);
}

TEST_CASE("unwrap: what is flat already isn't stretched, and the scale is what it says") {

    UnwrapOptions o;
    o.size = 1024, o.margin = 8.f;
    const auto u = unwrap(*PlaneGeometry::create(4, 1, 7, 3), o);
    REQUIRE(u.count == 1);
    CHECK(study(u, o).worst < 1.001);
    CHECK_THAT(u.used, WithinRel(4.f * u.density * u.density / (1024.f * 1024.f), 1e-3f));
    CHECK(u.density > 240.f);// it is turned so as to fill the sheet from one side to the other, or better
}

TEST_CASE("unwrap: a piece that is longer than the sheet doesn't hold back the others") {

    // A ball, and a strap beside it: of many triangles, or of two that are as long as it is.
    const auto with = [](float length, int rows) {
        const auto ball = SphereGeometry::create(1, 48, 24);
        const auto strap = PlaneGeometry::create(length, 0.3f, rows, rows > 1 ? 3 : 1);
        auto positions = ball->getAttribute<float>("position")->array();
        auto index = ball->getIndex()->array();
        const auto first = static_cast<unsigned int>(positions.size() / 3);
        for (const float x : strap->getAttribute<float>("position")->array()) positions.push_back(x + 3.f);
        for (const auto i : strap->getIndex()->array()) index.push_back(first + i);
        return made(std::move(positions), std::move(index));
    };
    const UnwrapOptions o;
    const int alone = unwrap(*with(3.f, 30), o).count;
    for (const float length : {12.f, 24.f, 40.f}) {
        INFO("a strap of " << length);
        const auto g = with(length, static_cast<int>(10.f * length));
        const auto u = unwrap(*g, o);
        CHECK(u.used > 0.55f);
        CHECK(u.count > alone);
        CHECK(u.count <= alone + 16);
        CHECK(sameTriangles(*g, u));
        const auto r = study(u, o);
        CHECK(r.outside == 0);
        CHECK(r.turned == 0);
        CHECK(r.shared == 0);
        CHECK(r.crowded == 0);
        CHECK(r.strained < 0.05);
    }
    // Triangles stay whole, so there is nothing to be had from cutting it.
    CHECK(unwrap(*with(24.f, 1), o).count == alone);
    // Nor where there is nothing but a strap.
    CHECK(unwrap(*PlaneGeometry::create(24, 0.3f, 240, 3), o).count == 1);
}

TEST_CASE("unwrap: a seam runs between parts, and what isn't joined is never one piece") {

    const auto plane = PlaneGeometry::create(1, 1, 8, 8);
    UnwrapOptions o;
    o.size = 512;
    const std::size_t n = plane->getIndex()->array().size() / 3;
    for (std::size_t i = 0; i < n; ++i) o.parts.push_back(i < n / 2 ? 7 : -3);
    const auto u = unwrap(*plane, o);
    CHECK(u.count == 2);
    for (std::size_t i = 0; i < n; ++i) CHECK((u.pieces[i] == u.pieces[0]) == (i < n / 2));
    CHECK(u.vertices.size() == 81 + 9);// the middle row is there twice
    CHECK(study(u, o).crowded == 0);

    std::vector<float> positions;
    std::vector<unsigned int> index;
    const auto& one = plane->getAttribute<float>("position")->array();
    for (unsigned int k = 0; k < 40; ++k) {
        for (std::size_t i = 0; i < one.size(); i += 3) positions.insert(positions.end(), {one[i] + 2.f * static_cast<float>(k), one[i + 1], 0.f});
        for (const auto i : plane->getIndex()->array()) index.push_back(81 * k + i);
    }
    const auto many = unwrap(*made(positions, index), {1.3f, 512, 2.f, {}});
    CHECK(many.count == 40);
    CHECK(study(many, {1.3f, 512, 2.f, {}}).shared == 0);
}

TEST_CASE("unwrap: where there is to be more detail there are more texels, and the rest pays for them") {

    const auto ball = SphereGeometry::create(1, 64, 32);
    const auto& at = ball->getAttribute<float>("position")->array();
    UnwrapOptions even, o;
    even.size = o.size = 512;
    for (std::size_t i = 0; i < at.size(); i += 3) o.detail.push_back(at[i + 1] > 0.3f ? 3.f : 1.f);
    const auto plain = unwrap(*ball, even), u = unwrap(*ball, o);
    CHECK(sameTriangles(*ball, u));
    CHECK(u.used > 0.3f);
    CHECK(u.density < 0.8f * plain.density);
    CHECK(u.density > plain.density / 3.f);
    const auto l = study(u, o);
    CHECK(l.turned == 0);
    CHECK(l.outside == 0);
    CHECK(l.shared == 0);
    CHECK(l.crowded == 0);
    CHECK(l.strained < 0.08);

    // No piece is of both. A triangle that has a corner in the finer half is of that one.
    const auto& index = u.geometry->getIndex()->array();
    std::vector<std::set<float>> of(static_cast<std::size_t>(u.count));
    for (std::size_t i = 0; i < index.size(); i += 3)
        of[static_cast<std::size_t>(u.pieces[i / 3])].insert(std::max({o.detail[u.vertices[index[i]]], o.detail[u.vertices[index[i + 1]]], o.detail[u.vertices[index[i + 2]]]}));
    for (const auto& all : of) CHECK(all.size() == 1);

    // The same everywhere changes nothing but what is said of it, and little more of it here than there makes no seam.
    even.detail.assign(o.detail.size(), 2.f);
    const auto twice = unwrap(*ball, even);
    CHECK(twice.pieces == plain.pieces);
    CHECK_THAT(twice.density, WithinRel(plain.density / 2.f, 1e-3f));
    for (std::size_t i = 0; i < at.size(); i += 3) even.detail[i / 3] = 1.15f + 0.15f * at[i];
    CHECK(unwrap(*ball, even).pieces == plain.pieces);

    // A seam that was asked for is there as well.
    o.parts.assign(index.size() / 3, 0);
    for (std::size_t i = 0; i < o.parts.size(); ++i) o.parts[i] = at[3 * ball->getIndex()->array()[3 * i]] > 0.f;
    const auto cut = unwrap(*ball, o);
    std::vector<std::set<int>> sides(static_cast<std::size_t>(cut.count));
    for (std::size_t i = 0; i < o.parts.size(); ++i) sides[static_cast<std::size_t>(cut.pieces[i])].insert(o.parts[i]);
    for (const auto& all : sides) CHECK(all.size() == 1);
    CHECK(study(cut, o).strained < 0.08);
}

TEST_CASE("unwrap: triangles that are only a line, sides with four triangles and turned neighbours don't stop it") {

    // Two boxes that share an edge, a triangle with two corners in one place, and one whose corners are on a line.
    std::vector<float> positions;
    std::vector<unsigned int> index;
    const auto box = BoxGeometry::create(1, 1, 1);
    const auto& one = box->getAttribute<float>("position")->array();
    for (unsigned int k = 0; k < 2; ++k) {
        for (std::size_t i = 0; i < one.size(); i += 3) positions.insert(positions.end(), {one[i] + static_cast<float>(k), one[i + 1] + static_cast<float>(k), one[i + 2]});
        for (const auto i : box->getIndex()->array()) index.push_back(24 * k + i);
    }
    index.insert(index.end(), {0, 0, 1, 2, 2, 2});
    positions.insert(positions.end(), {5, 0, 0, 6, 0, 0, 7, 0, 0});
    index.insert(index.end(), {48, 49, 50});
    std::swap(index[4], index[5]);
    const auto g = made(positions, index);
    UnwrapOptions o;
    o.size = 512;
    const auto u = unwrap(*g, o);
    CHECK(sameTriangles(*g, u));
    const Layout l = study(u, o);
    CHECK(l.turned == 0);
    CHECK(l.outside == 0);
    CHECK(l.shared == 0);
    CHECK(l.strained < 0.08);
}

TEST_CASE("unwrap: a sheet has no seam where another one touches it") {

    // A plane, and a strip folded along a line in the middle of it, where four triangles meet at every side.
    const auto plane = PlaneGeometry::create(1, 1, 8, 8);
    auto positions = plane->getAttribute<float>("position")->array();
    auto index = plane->getIndex()->array();
    const std::size_t n = index.size() / 3;
    for (int row = 0; row < 5; ++row)
        for (const float x : {-0.125f, 0.f, 0.125f}) positions.insert(positions.end(), {x, 0.125f * static_cast<float>(row) - 0.25f, std::abs(x)});
    for (unsigned int row = 0; row < 4; ++row)
        for (unsigned int i = 81 + 3 * row; i < 83 + 3 * row; ++i) index.insert(index.end(), {i, i + 1, i + 4, i, i + 4, i + 3});
    UnwrapOptions o;
    o.size = 512;
    const auto u = unwrap(*made(positions, index), o);
    CHECK(u.count <= 3);
    const auto layout = study(u, o);
    CHECK(layout.turned + layout.outside + layout.shared == 0);
    std::set<unsigned int> used;
    for (std::size_t i = 0; i < n; ++i) {
        CHECK(u.pieces[i] == u.pieces[0]);
        for (std::size_t k = 0; k < 3; ++k) used.insert(u.geometry->getIndex()->array()[3 * i + k]);
    }
    CHECK(used.size() == 81);// none of them is there twice
}

TEST_CASE("unwrap: what lies on top of each other is a sheet each") {

    // A bent strip, as hair is made of, in any order of its triangles.
    const auto strip = PlaneGeometry::create(0.2f, 1, 2, 12);
    auto positions = strip->getAttribute<float>("position")->array();
    for (std::size_t i = 0; i < positions.size(); i += 3) positions[i + 2] = 0.3f * positions[i + 1] * positions[i + 1];
    const auto& front = strip->getIndex()->array();
    const std::size_t n = front.size() / 3;
    const auto stacked = [&](const std::vector<int>& turns) {// of each copy: 1 as it is, -1 seen from behind
        std::vector<unsigned int> index;
        for (std::size_t k = 0; k < turns.size() * n; ++k) {
            const std::size_t i = k * 31 % (turns.size() * n), t = 3 * (i % n);
            const bool back = turns[i / n] < 0;
            index.insert(index.end(), {front[t], front[t + (back ? 2 : 1)], front[t + (back ? 1 : 2)]});
        }
        return made(positions, index);
    };
    UnwrapOptions o;
    o.size = 512;
    for (const std::vector<int>& turns : {std::vector{1, -1}, {1, 1}, {1, -1, 1, -1}, {1, 1, 1}}) {
        INFO(turns.size() << " sheets");
        const auto g = stacked(turns);
        const auto u = unwrap(*g, o);
        CHECK(sameTriangles(*g, u));
        CHECK(u.count == static_cast<int>(turns.size()));
        const auto l = study(u, o);
        CHECK(l.turned + l.outside + l.shared + l.crowded == 0);
    }

    // The same behind it, but each square parted along its other diagonal.
    std::vector<unsigned int> index = front;
    for (std::size_t q = 0; q < front.size(); q += 6) {// a b d, b c d
        const auto a = front[q], b = front[q + 1], d = front[q + 2], c = front[q + 4];
        index.insert(index.end(), {a, c, b, a, d, c});
    }
    CHECK(unwrap(*made(positions, index), o).count <= 4);// not one for every square

    // A ball with an inside.
    const auto ball = SphereGeometry::create(1, 32, 16);
    index = ball->getIndex()->array();
    for (std::size_t i = 0, end = index.size(); i < end; i += 3) index.insert(index.end(), {index[i], index[i + 2], index[i + 1]});
    CHECK(unwrap(*made(ball->getAttribute<float>("position")->array(), index), o).count <= 6);
}

TEST_CASE("unwrap: where several sheets meet, each goes on the straightest way") {

    // Two planes that cross, and one that ends on another.
    const auto plane = PlaneGeometry::create(1, 1, 4, 4);
    const auto& one = plane->getAttribute<float>("position")->array();
    const auto& of = plane->getIndex()->array();
    auto positions = one;
    auto index = of;
    for (std::size_t i = 0; i < one.size(); i += 3) positions.insert(positions.end(), {0.3f * one[i], one[i + 1], one[i]});
    for (const auto i : of) index.push_back(25 + i);
    UnwrapOptions o;
    o.size = 512;
    CHECK(unwrap(*made(positions, index), o).count == 2);

    index.resize(of.size());
    for (std::size_t t = 0; t < of.size(); t += 3) {// what of the second one is on this side
        float x = 0;
        for (std::size_t k = 0; k < 3; ++k) x += one[3 * of[t + k]];
        if (x > 0) index.insert(index.end(), {25 + of[t], 25 + of[t + 1], 25 + of[t + 2]});
    }
    const auto u = unwrap(*made(positions, index), o);
    CHECK(u.count == 2);
    for (std::size_t t = 0; t < u.pieces.size(); ++t) CHECK((u.pieces[t] == u.pieces[0]) == (t < of.size() / 3));
}

TEST_CASE("unwrap: pieces thinner than a texel have a place of their own too") {

    std::vector<float> positions;
    for (int i = 0; i < 700; ++i) {
        const float x = static_cast<float>(i), tall = 1.f + 0.001f * static_cast<float>(i);
        positions.insert(positions.end(), {x, 0, 0, x + 0.002f, 0, 0, x, tall, 0});
    }
    UnwrapOptions o;
    o.size = 512, o.margin = 2.f;
    const auto u = unwrap(*made(positions), o);
    REQUIRE(u.count == 700);
    const auto& uv = u.geometry->getAttribute<float>("uv")->array();
    const auto& index = u.geometry->getIndex()->array();
    std::vector<std::array<Vector2, 2>> at(700);// from end to end
    for (std::size_t i = 0; i < index.size(); i += 3)
        for (const std::size_t k : {0, 2}) at[i / 3][k / 2] = Vector2(uv[2 * index[i + k]], uv[2 * index[i + k] + 1]) * 512.f;
    const auto far = [](const Vector2& p, const std::array<Vector2, 2>& line) {
        const Vector2 way = line[1] - line[0], to = p - line[0];
        return (to - way * std::clamp(to.dot(way) / way.dot(way), 0.f, 1.f)).length();
    };
    int close = 0;
    for (std::size_t i = 0; i < at.size(); ++i)
        for (std::size_t k = 0; k < at.size(); ++k)
            for (float s = 0.f; s <= 1.f && k != i; s += 1.f / 64.f) close += far(at[i][0] + (at[i][1] - at[i][0]) * s, at[k]) < 1.98f;
    CHECK(close == 0);
}

TEST_CASE("unwrap: a small body is cut as well beside a big one as on its own") {

    // A flat, bent little thing, as meshers leave them behind.
    const std::vector<float> at{-.05f, -.02f, 1.f, -.01f, .4f, -.25f, -.2f, -.38f, .53f, .26f, -.55f, -.1f, .25f, -.6f, -.08f, -.04f, .39f, -.31f, -.09f, .39f, -.44f, -.1f, .39f, -.35f};
    const std::vector<unsigned int> of{0, 1, 2, 3, 4, 5, 1, 6, 2, 3, 5, 7, 5, 4, 6, 0, 2, 7, 5, 6, 1, 2, 3, 7, 3, 2, 6, 5, 1, 7, 3, 6, 4, 1, 0, 7};
    const int alone = unwrap(*made(at, of)).count;
    CHECK(alone <= 2);

    const auto ball = SphereGeometry::create(1, 200, 100);// so fine that it is cut by a lighter version
    auto positions = ball->getAttribute<float>("position")->array();
    auto index = ball->getIndex()->array();
    const std::size_t n = index.size() / 3;
    for (int k = 0; k < 12; ++k) {
        const auto from = static_cast<unsigned int>(positions.size() / 3);
        for (std::size_t i = 0; i < at.size(); i += 3)
            positions.insert(positions.end(), {0.02f * at[i] + 1.2f * std::cos(0.5f * static_cast<float>(k)), 0.02f * at[i + 1] + 1.2f * std::sin(0.5f * static_cast<float>(k)), 0.02f * at[i + 2]});
        for (const auto i : of) index.push_back(from + i);
    }
    const auto u = unwrap(*made(positions, index));
    const std::set<int> small(u.pieces.begin() + static_cast<std::ptrdiff_t>(n), u.pieces.end());
    CHECK(static_cast<int>(small.size()) == 12 * alone);
}

TEST_CASE("unwrap: everything else a geometry has goes along") {

    const auto g = SphereGeometry::create(1, 24, 12);
    const auto n = static_cast<std::size_t>(g->getAttribute<float>("position")->count());
    std::vector<float> weight(4 * n), moved(3 * n);
    for (std::size_t i = 0; i < weight.size(); ++i) weight[i] = static_cast<float>(i);
    for (std::size_t i = 0; i < moved.size(); ++i) moved[i] = -static_cast<float>(i);
    g->setAttribute("skinWeight", FloatBufferAttribute::create(weight, 4));
    g->getOrCreateMorphAttribute("position")->push_back(FloatBufferAttribute::create(moved, 3));
    g->addGroup(0, 300, 0), g->addGroup(300, 60, 1);
    g->name = "ball";
    const auto before = g->getAttribute<float>("uv")->array();

    const auto u = unwrap(*g);
    REQUIRE(u.vertices.size() > n);
    const auto& w = u.geometry->getAttribute<float>("skinWeight")->array();
    const auto& normal = u.geometry->getAttribute<float>("normal")->array();
    const auto& was = g->getAttribute<float>("normal")->array();
    const auto* morph = u.geometry->getMorphAttribute("position");
    REQUIRE(w.size() == 4 * u.vertices.size());
    REQUIRE(morph);
    REQUIRE(morph->size() == 1);
    for (std::size_t i = 0; i < u.vertices.size(); ++i) {
        const std::size_t o = u.vertices[i];
        CHECK((w[4 * i] == weight[4 * o] && w[4 * i + 3] == weight[4 * o + 3]));
        CHECK((normal[3 * i] == was[3 * o] && normal[3 * i + 2] == was[3 * o + 2]));
    }
    CHECK(u.geometry->groups.size() == 2);
    CHECK(u.geometry->name == "ball");
    CHECK(g->getAttribute<float>("uv")->array() == before);// the old one is left alone
}

TEST_CASE("unwrap: the same mesh is always cut the same way") {

    const auto g = TorusKnotGeometry::create(1, 0.3f, 120, 16);
    const auto a = unwrap(*g), b = unwrap(*g);
    CHECK(a.pieces == b.pieces);
    CHECK(a.geometry->getAttribute<float>("uv")->array() == b.geometry->getAttribute<float>("uv")->array());
}

TEST_CASE("unwrap: says what is wrong with what it is given") {

    const auto plane = PlaneGeometry::create(1, 1);
    CHECK_THROWS_AS(unwrap(*BufferGeometry::create()), std::invalid_argument);
    CHECK_THROWS_AS(unwrap(*made({0, 0, 0, 1, 0, 0})), std::invalid_argument);
    CHECK_THROWS_AS(unwrap(*made({0, 0, 0, 1, 0, 0, 2, 0, 0})), std::invalid_argument);
    CHECK_THROWS_AS(unwrap(*made({1, 1, 1, 1, 1, 1, 1, 1, 1})), std::invalid_argument);
    CHECK_THROWS_AS(unwrap(*made({0, 0, 0, 1, 0, 0, 0, std::numeric_limits<float>::quiet_NaN(), 0})), std::invalid_argument);
    CHECK_THROWS_AS(unwrap(*made({0, 0, 0, 1, 0, 0, 0, 1, 0}, {0, 1, 3})), std::invalid_argument);
    CHECK_THROWS_AS(unwrap(*plane, {1.f}), std::invalid_argument);
    CHECK_THROWS_AS(unwrap(*plane, {1.3f, 8}), std::invalid_argument);
    CHECK_THROWS_AS(unwrap(*plane, {1.3f, 512, -1.f}), std::invalid_argument);
    CHECK_THROWS_AS(unwrap(*plane, {1.3f, 512, 100.f}), std::invalid_argument);
    CHECK_THROWS_AS(unwrap(*plane, {1.3f, 512, 4.f, {1, 2, 3}}), std::invalid_argument);
    CHECK_THROWS_AS(unwrap(*plane, {1.3f, 512, 4.f, {}, {1.f, 1.f, 1.f}}), std::invalid_argument);
    CHECK_THROWS_AS(unwrap(*plane, {1.3f, 512, 4.f, {}, {1.f, 1.f, 1.f, 0.f}}), std::invalid_argument);
    CHECK_THROWS_AS(unwrap(*plane, {1.3f, 512, 4.f, {}, {1.f, 1.f, 1.f, std::numeric_limits<float>::quiet_NaN()}}), std::invalid_argument);
}
