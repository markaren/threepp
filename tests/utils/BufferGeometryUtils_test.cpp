#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace threepp;

namespace {

    Vector3 row(const BufferGeometry& g, const char* name, unsigned int i) {

        const auto& from = g.getAttribute<float>(name)->array();
        return {from[3 * i], from[3 * i + 1], from[3 * i + 2]};
    }

    // Sides that only one triangle has.
    std::set<std::pair<unsigned int, unsigned int>> hem(const std::vector<unsigned int>& index) {

        std::set<std::pair<unsigned int, unsigned int>> open;
        for (size_t t = 0; t < index.size(); t += 3) {
            for (size_t k = 0; k < 3; ++k) {
                const auto a = index[t + k], b = index[t + (k + 1) % 3];
                if (!open.erase({b, a})) open.insert({a, b});
            }
        }
        return open;
    }

    size_t openSides(const std::vector<unsigned int>& index) { return hem(index).size(); }

    // How far the hem of a mesh is from where it was, with vertices of the same geometry.
    float hemMoved(const std::vector<Vector3>& at, const std::vector<unsigned int>& before, const std::vector<unsigned int>& after) {

        const auto now = hem(after);
        float most = 0.f;
        for (const auto& [i, unused] : hem(before)) {
            float nearest = std::numeric_limits<float>::infinity();
            for (const auto& [a, b] : now) {
                const Vector3 along = at[b] - at[a], to = at[i] - at[a];
                nearest = std::min(nearest, (to - along * std::clamp(to.dot(along) / along.lengthSq(), 0.f, 1.f)).length());
            }
            most = std::max(most, nearest);
        }
        return most;
    }

    std::vector<Vector3> places(const BufferGeometry& g) {

        std::vector<Vector3> at;
        for (unsigned int i = 0; i < static_cast<unsigned int>(g.getAttribute<float>("position")->count()); ++i) at.push_back(row(g, "position", i));
        return at;
    }

}// namespace

TEST_CASE("a flat sheet is thinned to a few triangles, its rim kept when asked") {

    const auto sheet = PlaneGeometry::create(2.f, 2.f, 40, 40);
    REQUIRE(sheet->getIndex()->count() == 3 * 3200);

    const auto thin = thinGeometry(*sheet, 0.001f);
    CHECK(thin->getIndex()->count() < 3 * 32);
    thin->computeBoundingBox();
    CHECK_THAT(thin->boundingBox->max().x - thin->boundingBox->min().x, Catch::Matchers::WithinAbs(2.f, 1e-6f));
    CHECK_THAT(thin->boundingBox->max().y - thin->boundingBox->min().y, Catch::Matchers::WithinAbs(2.f, 1e-6f));

    const auto rimmed = thinnedIndex(*sheet, 0.001f, true);
    CHECK(rimmed.size() < 3 * 800);
    CHECK(openSides(rimmed) == 160);
}

TEST_CASE("nothing is thinned where nothing may be off") {

    const auto sheet = PlaneGeometry::create(1.f, 1.f, 8, 8);
    CHECK(thinnedIndex(*sheet, 0.f) == sheet->getIndex()->array());
    CHECK(thinGeometry(*sheet, 0.f)->getIndex()->count() == sheet->getIndex()->count());
}

TEST_CASE("a thinned mesh keeps to the surface, with vertices of the old one") {

    // The larger goes through it in pieces.
    for (const int fine : {64, 256}) {
        INFO("rings " << fine);
        const auto ball = SphereGeometry::create(1.f, 2 * fine, fine);
        constexpr float off = 0.002f;
        const auto thin = thinGeometry(*ball, off);
        const auto& index = thin->getIndex()->array();
        CHECK(index.size() < ball->getIndex()->array().size() / (fine > 100 ? 8 : 2));
        CHECK(index == thinGeometry(*ball, off)->getIndex()->array());// the same every time

        std::set<std::pair<float, float>> known;
        for (unsigned int i = 0; i < static_cast<unsigned int>(ball->getAttribute<float>("position")->count()); ++i) known.emplace(row(*ball, "position", i).x, row(*ball, "position", i).y);
        float sunk = 0.f, turned = 1.f;
        for (size_t t = 0; t < index.size(); t += 3) {
            const auto a = row(*thin, "position", index[t]), b = row(*thin, "position", index[t + 1]), c = row(*thin, "position", index[t + 2]);
            CHECK(known.contains({a.x, a.y}));
            const Vector3 middle = (a + b + c) * (1.f / 3.f);
            sunk = std::max(sunk, 1.f - middle.length());
            Vector3 face = Vector3().crossVectors(b - a, c - a);
            if (face.length() > 1e-9f) turned = std::min(turned, face.normalize().dot(middle.clone().normalize()));
        }
        CHECK(sunk < 3.f * off);
        CHECK(turned > 0.f);
    }
}

TEST_CASE("no triangle of a thin blade is turned over, though it has no normals") {

    // Its two sides lie about as close together as the thinning may be off, so that near the edge one may lie where the other was.
    // Which of them a triangle belongs to is told by the way the blade faces at its corners, then, and not by where it is. One
    // that is narrower than half of what may be off is let be.
    constexpr float off = 0.01f;
    const auto ball = SphereGeometry::create(1.f, 192, 96);
    ball->deleteAttribute("normal");
    ball->deleteAttribute("uv");
    for (int i = 0; i < 24; ++i) {
        const float thick = 0.012f + 0.002f * static_cast<float>(i);
        INFO("half as thick as " << thick);
        const auto blade = ball->clone();
        blade->scale(0.3f, 1.f, thick);
        const auto thin = thinGeometry(*mergeVertices(*blade, 1e-6f), off);
        const auto& index = thin->getIndex()->array();
        CHECK(index.size() < 3 * 1000);

        size_t turned = 0;
        for (size_t t = 0; t < index.size(); t += 3) {
            const auto a = row(*thin, "position", index[t]), b = row(*thin, "position", index[t + 1]), c = row(*thin, "position", index[t + 2]);
            const auto out = [&](const Vector3& at) { return Vector3{at.x / 0.09f, at.y, at.z / (thick * thick)}.normalize(); };
            Vector3 face = Vector3().crossVectors(b - a, c - a);
            const float width = face.length() / std::max({(b - a).length(), (c - a).length(), (c - b).length()});
            turned += width > 0.5f * off && face.normalize().dot((out(a) + out(b) + out(c)).normalize()) < -0.01f;
        }
        CHECK(turned == 0);
    }
}

TEST_CASE("more slack leaves fewer triangles of a grainy surface, with normals or without") {

    const auto smooth = SphereGeometry::create(1.f, 96, 48);
    smooth->deleteAttribute("normal");
    smooth->deleteAttribute("uv");
    const auto ball = mergeVertices(*smooth, 1e-5f);
    auto& at = ball->getAttribute<float>("position")->array();
    std::mt19937 random(1);
    for (size_t i = 0; i < at.size(); i += 3) {
        const float out = 1.f + 0.03f * static_cast<float>(random()) / 4294967296.f;
        for (size_t k = i; k < i + 3; ++k) at[k] *= out;
    }

    for (const bool normals : {false, true}) {
        INFO("normals " << normals);
        if (normals) ball->computeVertexNormals();
        const size_t some = thinnedIndex(*ball, 0.02f).size(), few = thinnedIndex(*ball, 0.04f).size(), fewer = thinnedIndex(*ball, 0.07f).size();
        CHECK(some < 3 * 5000);
        CHECK(few < 3 * 1200);
        CHECK(fewer < 3 * 500);
        CHECK(fewer > 3 * 50);
    }
}

TEST_CASE("the hem of a cloth stays within what may be off") {

    // The larger goes through it in pieces.
    for (const int fine : {100, 160}) {
        const auto cloth = PlaneGeometry::create(1.f, 1.f, fine, fine);
        cloth->deleteAttribute("uv");
        auto& at = cloth->getAttribute<float>("position")->array();
        for (size_t i = 0; i < at.size(); i += 3) {
            const float x = at[i] + 0.5f, y = at[i + 1] + 0.5f;
            at[i + 1] += 0.01f * std::sin(60.f * x);
            at[i + 2] = 0.03f * std::sin(22.f * x) * (0.3f + y) + 0.01f * std::sin(9.f * y + 5.f * x);
        }
        cloth->computeVertexNormals();
        const auto& index = cloth->getIndex()->array();
        for (const bool normals : {true, false}) {
            if (!normals) cloth->deleteAttribute("normal");
            for (const float off : {0.001f, 0.004f, 0.02f}) {
                INFO("rows " << fine << ", normals " << normals << ", off " << off);
                const auto thin = thinnedIndex(*cloth, off);
                CHECK(hemMoved(places(*cloth), index, thin) <= 1.001f * off);
                CHECK(thin.size() < thinnedIndex(*cloth, off, true).size());
            }
        }
    }
}

TEST_CASE("where there is to be more detail a thinned mesh keeps closer to what it was") {

    // The larger goes through it in pieces.
    for (const int fine : {96, 256}) {
        INFO("rings " << fine);
        const auto ball = SphereGeometry::create(1.f, 2 * fine, fine);
        constexpr float off = 0.008f, more = 4.f;
        std::vector<float> detail;
        for (const auto& p : places(*ball)) detail.push_back(p.x > 0.f ? more : 1.f);
        const auto thin = thinGeometry(*ball, off, false, detail);
        const auto& index = thin->getIndex()->array();
        CHECK(openSides(index) <= openSides(ball->getIndex()->array()));

        std::map<bool, float> sunk;// by half
        std::map<bool, size_t> count;
        for (size_t t = 0; t < index.size(); t += 3) {
            const auto a = row(*thin, "position", index[t]), b = row(*thin, "position", index[t + 1]), c = row(*thin, "position", index[t + 2]);
            const bool near = std::max({a.x, b.x, c.x}) > 0.f;
            if (near && std::min({a.x, b.x, c.x}) < 0.f) continue;// between the two
            sunk[near] = std::max(sunk[near], 1.f - ((a + b + c) * (1.f / 3.f)).length()), ++count[near];
        }
        CHECK(sunk[true] < 3.f * off / more);
        CHECK(sunk[false] < 3.f * off);
        CHECK(sunk[false] > 2.f * sunk[true]);
        CHECK(count[true] > 2 * count[false]);
        CHECK(index.size() < thinnedIndex(*ball, off / more).size());

        // As much of it everywhere is nothing but less that it may be off.
        CHECK(thinnedIndex(*ball, off, false, std::vector<float>(detail.size(), 1.f)) == thinnedIndex(*ball, off));
        CHECK(thinnedIndex(*ball, off, false, std::vector<float>(detail.size(), more)) == thinnedIndex(*ball, off / more));
    }

    const auto sheet = PlaneGeometry::create(1.f, 1.f, 8, 8);
    CHECK_THROWS_AS(thinnedIndex(*sheet, 0.1f, false, std::vector<float>(3, 1.f)), std::invalid_argument);
    for (const float wrong : {0.f, -1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        std::vector<float> detail(81, 1.f);
        detail[40] = wrong;
        CHECK_THROWS_AS(thinGeometry(*sheet, 0.1f, false, detail), std::invalid_argument);
    }
}

TEST_CASE("where a texture has more texels it slides less, as if that were a mesh by itself") {

    // Flat sheets, one above the other, whose pictures lie on them in waves. The one with four times the detail has four times
    // the texels and waves a quarter as high, so in the texture they are alike.
    constexpr float off = 0.002f;
    struct Sheets {
        std::vector<float> at, uv, detail;
        std::vector<unsigned int> index;
        std::shared_ptr<BufferGeometry> geometry = BufferGeometry::create();
    };
    const auto made = [&](const std::vector<float>& details) {
        const auto sheet = PlaneGeometry::create(1.f, 1.f, 60, 60);
        Sheets s;
        for (const float more : details) {
            const auto first = static_cast<unsigned int>(s.detail.size());
            const float high = 0.02f / more, texels = 0.1f * more;
            for (const auto& p : places(*sheet)) {
                s.at.insert(s.at.end(), {p.x, p.y, 0.1f * more});
                s.uv.insert(s.uv.end(), {texels * (p.x + high * std::sin(9.f * p.y)), texels * (p.y + high * std::sin(9.f * p.x))});
                s.detail.push_back(more);
            }
            for (const auto i : sheet->getIndex()->array()) s.index.push_back(first + i);
        }
        s.geometry->setAttribute("position", FloatBufferAttribute::create(s.at, 3));
        s.geometry->setAttribute("uv", FloatBufferAttribute::create(s.uv, 2));
        s.geometry->setIndex(s.index);
        return s;
    };
    // How far the picture of each sheet has slid on it, on average over the places there were.
    const auto slid = [](const Sheets& s, const std::vector<unsigned int>& thin) {
        std::map<float, float> sum;
        std::map<float, float> count;
        for (size_t v = 0; v < s.detail.size(); ++v) {
            float here = std::numeric_limits<float>::infinity();
            for (size_t t = 0; t < thin.size(); t += 3) {
                if (s.detail[thin[t]] != s.detail[v]) continue;
                const auto *a = &s.at[3 * thin[t]], *b = &s.at[3 * thin[t + 1]], *c = &s.at[3 * thin[t + 2]], *p = &s.at[3 * v];
                const float all = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                if (std::abs(all) < 1e-9f) continue;
                const float j = ((p[0] - a[0]) * (c[1] - a[1]) - (p[1] - a[1]) * (c[0] - a[0])) / all, k = ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) / all;
                if (j < -1e-3f || k < -1e-3f || j + k > 1.001f) continue;
                const auto is = [&](size_t n) { return (1.f - j - k) * s.uv[2 * thin[t] + n] + j * s.uv[2 * thin[t + 1] + n] + k * s.uv[2 * thin[t + 2] + n]; };
                here = std::min(here, std::hypot(is(0) - s.uv[2 * v], is(1) - s.uv[2 * v + 1]) / (0.1f * s.detail[v]));
            }
            sum[s.detail[v]] += here, ++count[s.detail[v]];
        }
        for (auto& [detail, far] : sum) far /= count[detail];
        return sum;
    };
    const auto both = made({1.f, 4.f});
    const auto thin = thinnedIndex(*both.geometry, off, false, both.detail);
    CHECK(thin.size() < both.index.size() / 40);
    auto together = slid(both, thin);
    CHECK(together[1.f] > 2.f * together[4.f]);
    for (const float more : {1.f, 4.f}) {
        const auto one = made({more});
        CHECK(together[more] < 1.4f * slid(one, thinnedIndex(*one.geometry, off / more))[more]);
    }
}

TEST_CASE("a texture stays in its place on a thinned mesh, however large that is") {

    // A sheet that bends, with a picture that fans out over it, as the rays do in the tail of a fish. The larger goes through it
    // in pieces, and beside one lies a scrap far away, which makes the mesh large and the sheet a small part of it.
    struct Kind {
        int fine;
        float away, most;// so many times `off`
    };
    constexpr float off = 0.001f;
    for (const auto& [fine, away, most] : {Kind{60, 0.f, 3.2f}, Kind{60, 20.f, 3.2f}, Kind{160, 0.f, 4.5f}}) {
        INFO("sides " << fine << ", scrap at " << away);
        const auto sheet = PlaneGeometry::create(1.f, 1.f, fine, fine);
        std::vector<float> at, uv;
        for (const auto& p : places(*sheet)) {
            at.insert(at.end(), {p.x, p.y, 0.05f * std::sin(4.f * p.x)});
            uv.insert(uv.end(), {p.x + 0.5f, 0.5f + p.y / (1.f + 0.8f * (p.x + 0.5f))});
        }
        auto index = sheet->getIndex()->array();
        const size_t vertices = at.size() / 3;
        if (away > 0.f) {
            for (const auto& [x, y] : {std::pair{0.f, 0.f}, {0.1f, 0.f}, {0.f, 0.1f}}) index.push_back(static_cast<unsigned int>(at.size() / 3)), at.insert(at.end(), {away + x, y, 0.f}), uv.insert(uv.end(), {x, y});
        }
        const auto mesh = BufferGeometry::create();
        mesh->setAttribute("position", FloatBufferAttribute::create(at, 3));
        mesh->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        mesh->setIndex(index);
        const auto thin = thinnedIndex(*mesh, off);
        CHECK(thin.size() < index.size() / 10);

        float furthest = 0.f;
        for (size_t v = 0; v < vertices; ++v) {
            float here = std::numeric_limits<float>::infinity();
            for (size_t t = 0; t < thin.size(); t += 3) {
                const auto *a = &at[3 * thin[t]], *b = &at[3 * thin[t + 1]], *c = &at[3 * thin[t + 2]], *p = &at[3 * v];
                const float all = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                if (std::abs(all) < 1e-9f) continue;
                const float j = ((p[0] - a[0]) * (c[1] - a[1]) - (p[1] - a[1]) * (c[0] - a[0])) / all, k = ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) / all;
                if (j < -1e-3f || k < -1e-3f || j + k > 1.001f) continue;
                const auto is = [&](size_t n) { return (1.f - j - k) * uv[2 * thin[t] + n] + j * uv[2 * thin[t + 1] + n] + k * uv[2 * thin[t + 2] + n]; };
                // back on the sheet, where the picture is so many times as wide, and lies aslant
                const float wide = 1.f + 0.8f * (p[0] + 0.5f), u = is(0) - uv[2 * v];
                here = std::min(here, std::hypot(u, wide * (is(1) - uv[2 * v + 1]) + 0.8f * u * p[1] / wide));
            }
            furthest = std::max(furthest, here);
        }
        CHECK(furthest <= most * off);
    }
}

TEST_CASE("a hem that bends only in a morph target stays there too") {

    const auto cloth = PlaneGeometry::create(1.f, 1.f, 60, 60);
    cloth->deleteAttribute("uv");
    std::vector<float> moved;
    std::vector<Vector3> bent;
    for (const auto& p : places(*cloth)) {
        moved.insert(moved.end(), {0.f, 0.02f * std::sin(40.f * p.x), 0.f});
        bent.push_back(p + Vector3{0.f, moved[moved.size() - 2], 0.f});
    }
    cloth->getOrCreateMorphAttribute("position")->push_back(FloatBufferAttribute::create(moved, 3));
    cloth->morphTargetsRelative = true;
    const auto thin = thinnedIndex(*cloth, 0.005f);
    CHECK(thin.size() < 3 * 1000);
    CHECK(hemMoved(bent, cloth->getIndex()->array(), thin) <= 0.00501f);
}

TEST_CASE("only a hole or a scrap that is smaller than what may be off goes") {

    const auto cloth = PlaneGeometry::create(1.f, 1.f, 100, 100);
    const auto at = places(*cloth);
    const auto with = [&](const auto& has) {
        std::vector<unsigned int> index;
        const auto& all = cloth->getIndex()->array();
        for (size_t t = 0; t < all.size(); t += 3)
            if (has((at[all[t]] + at[all[t + 1]] + at[all[t + 2]]) * (1.f / 3.f))) index.insert(index.end(), all.begin() + static_cast<std::ptrdiff_t>(t), all.begin() + static_cast<std::ptrdiff_t>(t + 3));
        const auto g = cloth->clone();
        g->setIndex(index);
        return g;
    };
    constexpr float off = 0.03f;

    // Holes, each about twice as wide as may be off.
    const auto holes = with([](const Vector3& p) { return std::hypot(std::remainder(p.x, 0.2f), std::remainder(p.y, 0.2f)) > off; });
    const auto thin = thinnedIndex(*holes, off);
    CHECK(thin.size() < holes->getIndex()->array().size() / 10);
    CHECK(hemMoved(at, holes->getIndex()->array(), thin) <= 1.001f * off);

    // A lace that is narrower than that, but long.
    const auto lace = with([](const Vector3& p) { return std::abs(p.y) < 0.4f * off; });
    CHECK(hemMoved(at, lace->getIndex()->array(), thinnedIndex(*lace, off)) <= 1.001f * off);

    const auto speck = with([](const Vector3& p) { return p.length() < 0.4f * off; });
    CHECK(!speck->getIndex()->array().empty());
    CHECK(thinnedIndex(*speck, off).empty());
}

TEST_CASE("what is painted on a flat sheet stays") {

    const auto sheet = PlaneGeometry::create(2.f, 2.f, 40, 40);
    const auto count = static_cast<unsigned int>(sheet->getAttribute<float>("position")->count());
    std::vector<float> colour;
    for (unsigned int i = 0; i < count; ++i) {
        const auto p = row(*sheet, "position", i);
        const float c = std::hypot(p.x - 0.3f, p.y) < 0.4f ? 1.f : 0.f;
        colour.insert(colour.end(), {c, c, c});
    }
    const size_t bare = thinnedIndex(*sheet, 0.001f).size();
    sheet->setAttribute("color", FloatBufferAttribute::create(colour, 3));
    const auto thin = thinGeometry(*sheet, 0.001f);
    const auto& index = thin->getIndex()->array();
    CHECK(index.size() > 2 * bare);

    // The painted area, weighed by the colour, is what it was.
    const auto painted = [](const BufferGeometry& g) {
        const auto& of = g.getIndex()->array();
        float sum = 0.f;
        for (size_t t = 0; t < of.size(); t += 3) {
            const auto a = row(g, "position", of[t]);
            const float area = 0.5f * Vector3().crossVectors(row(g, "position", of[t + 1]) - a, row(g, "position", of[t + 2]) - a).length();
            sum += area * (row(g, "color", of[t]).x + row(g, "color", of[t + 1]).x + row(g, "color", of[t + 2]).x) / 3.f;
        }
        return sum;
    };
    CHECK_THAT(painted(*thin), Catch::Matchers::WithinRel(painted(*sheet), 0.05f));
}

TEST_CASE("a morph target's shape stays too") {

    // Flat at rest, and a ridge when it is moved.
    const auto sheet = PlaneGeometry::create(2.f, 2.f, 40, 40);
    const auto count = static_cast<unsigned int>(sheet->getAttribute<float>("position")->count());
    std::vector<float> moved;
    for (unsigned int i = 0; i < count; ++i) {
        const auto p = row(*sheet, "position", i);
        moved.insert(moved.end(), {0.f, 0.f, std::max(0.f, 0.4f - std::abs(p.x))});
    }
    const size_t bare = thinnedIndex(*sheet, 0.001f).size();
    sheet->getOrCreateMorphAttribute("position")->push_back(FloatBufferAttribute::create(moved, 3));
    const auto thin = thinGeometry(*sheet, 0.001f);
    CHECK(static_cast<size_t>(thin->getIndex()->count()) > bare);
    const auto& targets = thin->getMorphAttributes().at("position");
    REQUIRE(targets.size() == 1);
    CHECK(targets[0]->count() == thin->getAttribute<float>("position")->count());
}
