// Which bones a surface follows: held against the formula for a round limb, against bodies for which it is plain what has to
// come out, and the equations behind it against what they are to solve.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/geometry/Laplacian.hpp"
#include "threepp/extras/geometry/Sdf.hpp"
#include "threepp/extras/geometry/SkinWeights.hpp"
#include "threepp/geometries/geometries.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <random>
#include <stdexcept>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinAbs;

namespace {

    using Geometry = std::shared_ptr<BufferGeometry>;

    std::vector<Vector3> placesOf(const BufferGeometry& g) {
        const auto* p = g.getAttribute<float>("position");
        std::vector<Vector3> all(static_cast<std::size_t>(p->count()));
        for (std::size_t i = 0; i < all.size(); ++i) all[i].set(p->getX(i), p->getY(i), p->getZ(i));
        return all;
    }

    // Bones by where they start and by the one they hang on, -1 for none.
    std::shared_ptr<Skeleton> skeletonOf(const std::vector<std::pair<int, Vector3>>& joints) {
        std::vector<std::shared_ptr<Bone>> bones;
        for (const auto& [on, at] : joints) {
            bones.push_back(Bone::create());
            bones.back()->position.copy(on < 0 ? at : at - joints[static_cast<std::size_t>(on)].second);
            if (on >= 0) bones[static_cast<std::size_t>(on)]->add(bones.back());
        }
        for (std::size_t b = 0; b < bones.size(); ++b)
            if (joints[b].first < 0) bones[b]->updateMatrixWorld(true);
        return Skeleton::create(bones);
    }

    constexpr float kRadius = 0.2f;

    // A round limb from y = 0 to 4, with a joint at 2.
    Geometry limb(float radius = kRadius, float cell = 0.025f) {
        return sdf::mesh([=](const Vector3& p) { return sdf::capsule(p, {0.f, 0.f, 0.f}, {0.f, 4.f, 0.f}, radius); }, Box3({-1.f, -1.f, -1.f}, {1.f, 5.f, 1.f}), cell).geometry();
    }
    std::shared_ptr<Skeleton> twoBones() { return skeletonOf({{-1, {0.f, 0.f, 0.f}}, {0, {0.f, 2.f, 0.f}}}); }

    // How much of the second bone there is at a height of it.
    float second(float y, float radius = kRadius, float soft = 1.f) {
        const float d = y - 2.f, next = 0.5f * std::exp(-std::abs(d) / (0.7f * soft * radius));
        return d < 0.f ? next : 1.f - next;
    }

    void addsUp(const SkinWeights& w) {
        float least = 1.f, off = 0.f;
        for (std::size_t v = 0; v * static_cast<std::size_t>(w.bones) < w.values.size(); ++v) {
            float sum = 0.f;
            for (const float x : w.of(v)) sum += x, least = std::min(least, x);
            off = std::max(off, std::abs(sum - 1.f));
        }
        CHECK(least >= 0.f);
        CHECK(off < 1e-5f);
    }

    // The least and the most of a bone in the vertices that `where` picks.
    template<class Where>
    std::pair<float, float> range(const SkinWeights& w, const std::vector<Vector3>& at, int bone, const Where& where) {
        std::pair<float, float> r{1.f, 0.f};
        std::size_t n = 0;
        for (std::size_t v = 0; v < at.size(); ++v) {
            if (!where(at[v])) continue;
            const float x = w.of(v)[static_cast<std::size_t>(bone)];
            r = {std::min(r.first, x), std::max(r.second, x)};
            ++n;
        }
        REQUIRE(n > 0);
        return r;
    }
    template<class Where>
    float least(const SkinWeights& w, const std::vector<Vector3>& at, int bone, const Where& where) { return range(w, at, bone, where).first; }
    template<class Where>
    float most(const SkinWeights& w, const std::vector<Vector3>& at, int bone, const Where& where) { return range(w, at, bone, where).second; }
    const auto everywhere = [](const Vector3&) { return true; };

    float furthest(const SkinWeights& a, const SkinWeights& b) {
        REQUIRE(a.values.size() == b.values.size());
        float d = 0.f;
        for (std::size_t i = 0; i < a.values.size(); ++i) d = std::max(d, std::abs(a.values[i] - b.values[i]));
        return d;
    }

    // A tube open at both ends: a sheet, or with walls.
    Geometry sleeve(float radius, float from, float to, float thick, float x = 0.f) {
        if (thick <= 0.f) {
            const auto g = CylinderGeometry::create(radius, radius, to - from, 48, 60, true);
            g->translate(x, (from + to) / 2.f, 0.f);
            return g;
        }
        const float out = radius + 2.f * thick;
        const auto wall = [=](const Vector3& p) { return std::max(std::abs(std::hypot(p.x - x, p.z) - radius) - thick / 2.f, std::max(from - p.y, p.y - to)); };
        return sdf::mesh(wall, Box3({x - out, from - thick, -out}, {x + out, to + thick, out}), thick / 3.f).geometry();
    }

}// namespace

TEST_CASE("On a round limb one bone goes over into the next as the formula says") {
    for (const auto& [radius, soft] : std::vector<std::pair<float, float>>{{0.2f, 1.f}, {0.2f, 2.f}, {0.4f, 1.f}, {0.4f, 0.5f}}) {
        const auto g = limb(radius);
        SkinOptions options;
        options.soft = soft;
        const auto w = skinWeights(*g, *twoBones(), options);
        REQUIRE(w.bones == 2);
        addsUp(w);
        const auto at = placesOf(*g);
        float off = 0.f;
        for (std::size_t v = 0; v < at.size(); ++v)
            if (at[v].y > 0.8f && at[v].y < 3.2f) off = std::max(off, std::abs(w.of(v)[1] - second(at[v].y, radius, soft)));
        CHECK(off < 0.03f);
    }
}

TEST_CASE("Nothing reaches across a gap") {
    SECTION("from one finger to the next") {
        const auto hand = [](const Vector3& p) {
            const float fingers = std::min(sdf::capsule(p, {-0.17f, 0.f, 0.f}, {-0.17f, 1.5f, 0.f}, 0.15f), sdf::capsule(p, {0.17f, 0.f, 0.f}, {0.17f, 1.5f, 0.f}, 0.15f));
            return sdf::join(sdf::box(p, {0.f, 0.f, 0.f}, {0.4f, 0.3f, 0.15f}), fingers, 0.05f);
        };
        const auto g = sdf::mesh(hand, Box3({-1.f, -1.f, -1.f}, {1.f, 2.f, 1.f}), 0.018f).geometry();
        const auto w = skinWeights(*g, *skeletonOf({{-1, {0.f, -0.25f, 0.f}}, {0, {-0.17f, 0.4f, 0.f}}, {0, {0.17f, 0.4f, 0.f}}}));
        addsUp(w);
        const auto at = placesOf(*g);
        const auto left = [](const Vector3& p) { return p.y > 0.9f && p.x < 0.f; };
        const auto right = [](const Vector3& p) { return p.y > 0.9f && p.x > 0.f; };
        CHECK(least(w, at, 1, left) > 0.98f);
        CHECK(least(w, at, 2, right) > 0.98f);
        CHECK(most(w, at, 2, left) < 0.001f);
        CHECK(most(w, at, 1, right) < 0.001f);
        CHECK(least(w, at, 0, [](const Vector3& p) { return p.y < -0.1f; }) > 0.8f);
    }
    SECTION("nor from a hand to the hip beside it, though its bone is nearer there than the hip's own") {
        const auto body = [](const Vector3& p) {
            const float hip = sdf::capsule(p, {0.f, -1.f, 0.f}, {0.f, 1.f, 0.f}, 0.3f);
            const float arm = sdf::tube(p, {{{0.f, 1.1f, 0.f}, 0.08f}, {{0.42f, 1.1f, 0.f}, 0.08f}, {{0.42f, 0.f, 0.f}, 0.08f}, {{0.42f, -0.5f, 0.f}, 0.08f}});
            return std::min(hip, arm);
        };
        const auto g = sdf::mesh(body, Box3({-1.f, -2.f, -1.f}, {1.f, 2.f, 1.f}), 0.018f).geometry();
        SkinOptions options;
        options.ends = {{0, Vector3(0.f, -1.f, 0.f)}};
        const auto w = skinWeights(*g, *skeletonOf({{-1, {0.f, 1.f, 0.f}}, {0, {0.42f, 1.1f, 0.f}}, {1, {0.42f, 0.2f, 0.f}}}), options);
        const auto at = placesOf(*g);
        const auto beside = [](const Vector3& p) { return p.x > 0.2f && p.x < 0.32f && p.y < 0.2f && p.y > -0.4f; };
        CHECK(most(w, at, 2, beside) < 0.001f);
        CHECK(least(w, at, 0, beside) > 0.99f);
        CHECK(least(w, at, 2, [](const Vector3& p) { return p.x > 0.33f && p.y < -0.1f; }) > 0.99f);
    }
}

TEST_CASE("A thin limb holds little of the thick body it sits on") {
    // An arm that is .1 thick, out of the side of a trunk that is .5 thick and has the joint of the arm in it.
    const auto body = [](const Vector3& p) { return sdf::join(sdf::capsule(p, {0.f, -1.5f, 0.f}, {0.f, 1.5f, 0.f}, 0.5f), sdf::capsule(p, {0.f, 0.f, 0.f}, {1.6f, 0.f, 0.f}, 0.1f), 0.05f); };
    const auto g = sdf::mesh(body, Box3({-0.8f, -2.3f, -0.8f}, {2.f, 2.3f, 0.8f}), 0.03f).geometry();
    SkinOptions options;
    options.ends = {{0, Vector3(0.f, 1.5f, 0.f)}};
    const auto w = skinWeights(*g, *skeletonOf({{-1, {0.f, -1.5f, 0.f}}, {0, {0.4f, 0.f, 0.f}}}), options);
    addsUp(w);
    const auto at = placesOf(*g);
    CHECK(most(w, at, 1, [](const Vector3& p) { return std::hypot(p.y, p.z) > 0.45f; }) < 0.12f);
    CHECK(least(w, at, 1, [](const Vector3& p) { return p.x > 0.75f; }) > 0.98f);
}

TEST_CASE("A head goes with its bone as one thing") {
    // It is thicker than the neck, the joint is at the bottom of it, and the chin hangs below that in front.
    const auto body = [](const Vector3& p) {
        const float head = sdf::join(p.distanceTo({0.f, 1.6f, 0.1f}) - 0.4f, sdf::capsule(p, {0.f, 1.3f, 0.3f}, {0.f, 1.12f, 0.42f}, 0.1f), 0.1f);
        return sdf::join(sdf::capsule(p, {0.f, 0.f, 0.f}, {0.f, 1.2f, 0.f}, 0.12f), head, 0.05f);
    };
    const auto g = sdf::mesh(body, Box3({-0.6f, -0.3f, -0.6f}, {0.6f, 2.2f, 0.8f}), 0.025f).geometry();
    const auto w = skinWeights(*g, *skeletonOf({{-1, {0.f, 0.f, 0.f}}, {0, {0.f, 0.6f, 0.f}}, {1, {0.f, 1.2f, 0.f}}}));
    addsUp(w);
    const auto at = placesOf(*g);
    CHECK(least(w, at, 2, [](const Vector3& p) { return p.z > 0.4f && p.y < 1.2f; }) > 0.97f);
    CHECK(least(w, at, 2, [](const Vector3& p) { return p.y > 1.35f; }) > 0.97f);
    CHECK(most(w, at, 2, [](const Vector3& p) { return p.y < 0.9f; }) < 0.05f);
}

TEST_CASE("A body may be of many pieces") {
    // Two halves of a limb pushed into each other, a horn stuck in one and a ball that floats beside it.
    const auto part = [](const auto& distance, float shift = 0.f) { return sdf::mesh(distance, Box3({-1.f - shift, -1.f - shift, -1.f - shift}, {1.f, 5.f, 1.f}), 0.025f).geometry(); };
    const auto upper = [](const Vector3& p) { return sdf::capsule(p, {0.f, 2.f, 0.f}, {0.f, 4.f, 0.f}, 0.2f); };
    // The halves have either nothing to do with each other, or the vertices where they cross are the same.
    for (const float shift : {0.f, 0.009f}) {
        const auto g = mergeBufferGeometries(std::vector<Geometry>{
                part([](const Vector3& p) { return sdf::capsule(p, {0.f, 0.f, 0.f}, {0.f, 2.f, 0.f}, 0.2f); }),
                part(upper, shift),
                part([](const Vector3& p) { return sdf::capsule(p, {0.1f, 3.5f, 0.f}, {0.8f, 3.5f, 0.f}, 0.06f); }),
                part([](const Vector3& p) { return sdf::sphere(p, {0.f, 3.5f, 0.5f}, 0.1f); })});
        const auto w = skinWeights(*g, *twoBones());
        addsUp(w);
        const auto at = placesOf(*g);
        CHECK(least(w, at, 0, [](const Vector3& p) { return p.y < 1.f; }) > 0.99f);
        CHECK(least(w, at, 1, [](const Vector3& p) { return p.y > 3.f; }) > 0.99f);
        CHECK(least(w, at, 1, [](const Vector3& p) { return p.x > 0.3f || p.z > 0.3f; }) > 0.999f);
    }
}

TEST_CASE("What sees no bone goes by plain distance") {
    // A coat with walls and nothing in it: no way from it to a bone keeps inside the cloth.
    const auto g = sleeve(0.3f, 0.5f, 3.5f, 0.05f);
    const auto w = skinWeights(*g, *twoBones());
    addsUp(w);
    const auto at = placesOf(*g);
    CHECK(least(w, at, 0, [](const Vector3& p) { return p.y < 1.f; }) > 0.95f);
    CHECK(least(w, at, 1, [](const Vector3& p) { return p.y > 3.f; }) > 0.95f);
    const auto [low, high] = range(w, at, 0, [](const Vector3& p) { return std::abs(p.y - 2.f) < 0.02f; });
    CHECK(low > 0.4f);
    CHECK(high < 0.6f);
}

TEST_CASE("The same figure gets the same weights however it is given") {
    const auto g = limb();
    const auto w = skinWeights(*g, *twoBones());
    const auto at = placesOf(*g);
    const auto& index = g->getIndex()->array();

    SECTION("with vertices of its own for each triangle") {
        const auto a = skinWeights(*g->toNonIndexed(), *twoBones());
        float off = 0.f;
        for (std::size_t i = 0; i < index.size(); ++i)
            for (std::size_t b = 0; b < 2; ++b) off = std::max(off, std::abs(a.of(i)[b] - w.of(index[i])[b]));
        CHECK(off < 1e-5f);
    }
    SECTION("inside out") {
        auto turned = index;
        for (std::size_t i = 0; i < turned.size(); i += 3) std::swap(turned[i], turned[i + 1]);
        const auto other = g->clone();
        other->setIndex(turned);
        CHECK(furthest(skinWeights(*other, *twoBones()), w) < 1e-5f);
    }
    SECTION("in millimetres, and somewhere else") {
        const auto large = g->clone();
        large->scale(1000.f, 1000.f, 1000.f);
        large->translate(5000.f, -3000.f, 200.f);
        CHECK(furthest(skinWeights(*large, *skeletonOf({{-1, {5000.f, -3000.f, 200.f}}, {0, {5000.f, -1000.f, 200.f}}})), w) < 2e-3f);
    }
    SECTION("with holes in it") {
        std::vector<unsigned int> some;
        for (std::size_t i = 0; i < index.size(); i += 3)
            if (const Vector3& p = at[index[i]]; p.y > 0.1f && (p.z < 0.15f || std::abs(p.y - 3.f) > 0.1f)) some.insert(some.end(), {index[i], index[i + 1], index[i + 2]});
        REQUIRE(some.size() < index.size());
        const auto open = g->clone();
        open->setIndex(some);
        const auto a = skinWeights(*open, *twoBones());
        float off = 0.f;
        for (const unsigned int v : some) off = std::max(off, std::abs(a.of(v)[0] - w.of(v)[0]));
        CHECK(off < 0.01f);
    }
}

TEST_CASE("The caller can say which bones hold what") {
    const auto g = limb();
    const auto at = placesOf(*g);
    SkinOptions options;

    SECTION("a bone left out holds nothing, and the one before it runs on to the next") {
        const auto three = skeletonOf({{-1, {0.f, 0.f, 0.f}}, {0, {0.f, 1.f, 0.f}}, {1, {0.f, 2.f, 0.f}}});
        options.leaveOut = {1};
        const auto w = skinWeights(*g, *three, options), two = skinWeights(*g, *twoBones());
        CHECK(most(w, at, 1, everywhere) == 0.f);
        float off = 0.f;
        for (std::size_t v = 0; v < at.size(); ++v) off = std::max(off, std::abs(w.of(v)[2] - two.of(v)[1]));
        CHECK(off < 1e-6f);
    }
    SECTION("where a bone ends") {
        // Both start in the middle of a ball.
        const auto ball = SphereGeometry::create(1.f, 64, 48);
        options.ends = {{0, Vector3(-0.9f, 0.f, 0.f)}, {1, Vector3(0.9f, 0.f, 0.f)}};
        const auto w = skinWeights(*ball, *skeletonOf({{-1, {0.f, 0.f, 0.f}}, {-1, {0.f, 0.f, 0.f}}}), options);
        const auto on = placesOf(*ball);
        CHECK(least(w, on, 0, [](const Vector3& p) { return p.x < -0.95f; }) > 0.9f);
        CHECK(least(w, on, 1, [](const Vector3& p) { return p.x > 0.95f; }) > 0.9f);
        CHECK_THAT(most(w, on, 1, [](const Vector3& p) { return std::abs(p.x) < 1e-3f; }), WithinAbs(0.5f, 0.02f));
    }
    SECTION("which bones may hold which vertices, softly where two such regions meet") {
        options.allow.resize(2 * at.size());
        for (std::size_t v = 0; v < at.size(); ++v) options.allow[2 * v] = at[v].y < 1.f || at[v].y > 3.f, options.allow[2 * v + 1] = !options.allow[2 * v];
        const auto w = skinWeights(*g, *twoBones(), options);
        addsUp(w);
        CHECK(least(w, at, 0, [](const Vector3& p) { return p.y > 3.6f || p.y < 0.4f; }) > 0.95f);
        CHECK(least(w, at, 1, [](const Vector3& p) { return std::abs(p.y - 2.f) < 0.4f; }) > 0.95f);
        const auto& index = g->getIndex()->array();
        float jump = 0.f;
        for (std::size_t i = 0; i < index.size(); ++i) jump = std::max(jump, std::abs(w.of(index[i])[0] - w.of(index[i % 3 == 2 ? i - 2 : i + 1])[0]));
        CHECK(jump < 0.2f);
    }
    SECTION("a vertex that none may hold follows those round it") {
        options.allow.assign(2 * at.size(), 1);
        for (std::size_t v = 0; v < at.size(); ++v)
            if (std::abs(at[v].y - 2.f) < 1.f) options.allow[2 * v] = options.allow[2 * v + 1] = 0;
        const auto w = skinWeights(*g, *twoBones(), options);
        // Along a tube that is a straight line, which goes on a little into what is held.
        float off = 0.f;
        for (std::size_t v = 0; v < at.size(); ++v)
            if (std::abs(at[v].y - 2.f) < 0.9f) off = std::max(off, std::abs(w.of(v)[1] - (0.5f + (at[v].y - 2.f) / (2.f * (1.f + 0.7f * kRadius)))));
        CHECK(off < 0.02f);
        options.allow.assign(2 * at.size(), 0);
        CHECK_THROWS_AS(skinWeights(*g, *twoBones(), options), std::invalid_argument);
    }
}

TEST_CASE("A piece of the skin is held by its own bones only, and goes over into the next as they share it") {
    const auto g = limb();
    const auto at = placesOf(*g);
    // One bone after the other, and a third that runs right beside the first, in the same limb.
    const auto three = skeletonOf({{-1, {0.f, 0.f, 0.f}}, {0, {0.f, 2.f, 0.f}}, {0, {0.05f, 0.2f, 0.f}}});
    SkinOptions options;
    options.ends = {{2, Vector3(0.05f, 1.8f, 0.f)}};
    const auto over = [](float from, float to, float y) { return std::clamp((y - from) / (to - from), 0.f, 1.f); };
    CHECK(most(skinWeights(*g, *three, options), at, 2, everywhere) > 0.3f);

    SECTION("one piece: as if there were no other bones") {
        options.parts = {{{0, 1}, std::vector<float>(at.size(), 1.f)}};
        const auto w = skinWeights(*g, *three, options);
        addsUp(w);
        CHECK(most(w, at, 2, everywhere) == 0.f);
        float off = 0.f;
        for (std::size_t v = 0; v < at.size(); ++v)
            if (at[v].y > 0.8f && at[v].y < 3.2f) off = std::max(off, std::abs(w.of(v)[1] - second(at[v].y)));
        CHECK(off < 0.03f);
        // How softly is its own matter, on top of that of the whole.
        options.parts[0].soft = 0.5f, options.soft = 4.f;
        const auto soft = skinWeights(*g, *three, options);
        options.parts.clear(), options.leaveOut = {2}, options.soft = 2.f;
        CHECK(furthest(soft, skinWeights(*g, *three, options)) < 1e-4f);
    }
    SECTION("of one bone each: just as their shares, however sharp") {
        options.parts = {{{0}, {}}, {{2}, {}}};
        for (const auto& p : at) options.parts[1].share.push_back(over(1.f, 1.2f, p.y)), options.parts[0].share.push_back(1.f - options.parts[1].share.back());
        auto w = skinWeights(*g, *three, options);
        addsUp(w);
        const auto astray = [&] {
            float off = most(w, at, 1, everywhere);
            for (std::size_t v = 0; v < at.size(); ++v) off = std::max(off, std::abs(w.of(v)[2] - over(1.f, 1.2f, at[v].y)));
            return off;
        };
        CHECK(astray() < 1e-5f);
        // Shares needn't come to 1 by themselves, and a bone that is left out of the rest holds its own piece all the same.
        for (auto& part : options.parts)
            for (float& s : part.share) s *= 3.f;
        options.leaveOut = {2};
        w = skinWeights(*g, *three, options);
        CHECK(astray() < 1e-5f);
    }
    SECTION("where two meet, each is what it would be by itself") {
        options.parts = {{{0, 2}, {}}, {{1, 2}, {}}};
        for (const auto& p : at) options.parts[1].share.push_back(over(0.5f, 1.5f, p.y)), options.parts[0].share.push_back(1.f - options.parts[1].share.back());
        const auto w = skinWeights(*g, *three, options);
        addsUp(w);
        CHECK(most(w, at, 1, [](const Vector3& p) { return p.y < 0.5f; }) == 0.f);
        CHECK(most(w, at, 0, [](const Vector3& p) { return p.y > 1.5f; }) == 0.f);
        CHECK(least(w, at, 1, [](const Vector3& p) { return p.y > 3.f; }) > 0.98f);
    }
}

TEST_CASE("A root on the floor does not hold the crotch it stands under") {
    const auto body = [](const Vector3& p) {
        const Vector3 q(std::abs(p.x), p.y, p.z);
        return sdf::join(sdf::capsule(q, {0.f, 1.1f, 0.f}, {0.f, 1.5f, 0.f}, 0.25f), sdf::capsule(q, {0.18f, 1.05f, 0.f}, {0.18f, 0.1f, 0.f}, 0.1f), 0.05f);
    };
    const auto legs = sdf::mesh(body, Box3({-1.f, -1.f, -1.f}, {1.f, 2.f, 1.f}), 0.02f).geometry();
    const auto skeleton = skeletonOf({{-1, {0.f, 0.f, 0.f}}, {0, {0.f, 1.2f, 0.f}}, {1, {0.18f, 1.05f, 0.f}}, {1, {-0.18f, 1.05f, 0.f}}});
    const auto at = placesOf(*legs);
    auto w = skinWeights(*legs, *skeleton);
    addsUp(w);
    CHECK(most(w, at, 0, everywhere) == 0.f);
    CHECK(least(w, at, 2, [](const Vector3& p) { return p.x > 0.f && p.y < 0.5f; }) > 0.99f);
    SkinOptions options;
    options.ends = {{0, Vector3(0.f, 1.2f, 0.f)}};// unless one says that it does
    w = skinWeights(*legs, *skeleton, options);
    CHECK(most(w, at, 0, everywhere) > 0.3f);
}

TEST_CASE("The four strongest go into the geometry, and a skinned mesh follows them") {
    const auto g = limb();
    const auto at = placesOf(*g);

    SECTION("in order, adding up to 1") {
        SkinWeights w;
        w.bones = 6;
        for (std::size_t v = 0; v < at.size(); ++v) w.values.insert(w.values.end(), {0.05f, 0.5f, -1.f, 0.1f, 0.2f, 0.15f});
        setSkinWeights(*g, w);
        const auto *index = g->getAttribute<float>("skinIndex"), *weight = g->getAttribute<float>("skinWeight");
        REQUIRE(index);
        REQUIRE(weight);
        CHECK(index->itemSize() == 4);
        const float wanted[4][2]{{1.f, 0.45f}, {4.f, 0.15f}, {5.f, 0.1f}, {3.f, 0.05f}};// each less the 0.05 of the fifth
        float sum = 0.f;
        for (std::size_t k = 0; k < 4; ++k) {
            CHECK(index->array()[k] == wanted[k][0]);
            CHECK_THAT(weight->array()[k], WithinAbs(wanted[k][1] / 0.75f, 1e-6));
            sum += weight->array()[k];
        }
        CHECK_THAT(sum, WithinAbs(1.f, 1e-7));
        const auto back = getSkinWeights(*g, 6);
        CHECK(back.of(7)[0] == 0.f);
        CHECK(back.of(7)[4] == weight->array()[29]);
        CHECK_THROWS_AS(getSkinWeights(*g, 5), std::invalid_argument);

        std::fill_n(w.values.begin() + 60, 6, 0.f);
        CHECK_THROWS_AS(setSkinWeights(*g, w), std::invalid_argument);
        w.values.pop_back();
        CHECK_THROWS_AS(setSkinWeights(*g, w), std::invalid_argument);
    }
    SECTION("without a jump where one bone takes over from another") {
        SkinWeights w;
        w.bones = 6;
        const auto n = static_cast<float>(at.size());
        for (std::size_t v = 0; v < at.size(); ++v) {
            const float t = static_cast<float>(v) / n;// the last two change places halfway
            w.values.insert(w.values.end(), {0.4f, 0.25f, 0.15f, 0.2f * t, 0.2f * (1.f - t), 0.f});
        }
        setSkinWeights(*g, w);
        const auto four = getSkinWeights(*g, 6);
        addsUp(four);
        float jump = 0.f;
        for (std::size_t i = 6; i < four.values.size(); ++i) jump = std::max(jump, std::abs(four.values[i] - four.values[i - 6]));
        CHECK(jump < 1.f / n);
        std::fill(w.values.begin(), w.values.end(), 0.2f);// all the same: any four will do
        setSkinWeights(*g, w);
        CHECK(g->getAttribute<float>("skinWeight")->array()[3] == 0.25f);
    }
    SECTION("and it bends") {
        const auto skeleton = twoBones();
        setSkinWeights(*g, skinWeights(*g, *skeleton));
        const auto mesh = SkinnedMesh::create(g, MeshBasicMaterial::create());
        mesh->add(skeleton->bones[0]);
        mesh->bind(skeleton, Matrix4());
        skeleton->bones[1]->rotation.z = -std::numbers::pi_v<float> / 2.f;
        mesh->updateMatrixWorld(true);
        skeleton->update();
        float off = 0.f;
        for (std::size_t v = 0; v < at.size(); ++v) {
            if (std::abs(at[v].y - 2.f) < 1.2f) continue;
            Vector3 now;
            mesh->boneTransform(v, now);
            off = std::max(off, now.distanceTo(at[v].y < 2.f ? at[v] : Vector3(at[v].y - 2.f, 2.f - at[v].x, at[v].z)));
        }
        CHECK(off < 0.01f);
    }
}

TEST_CASE("Weights go over to other meshes") {
    const auto skin = limb();
    setSkinWeights(*skin, skinWeights(*skin, *twoBones()));

    SECTION("the same one, and a lighter one") {
        const auto same = skin->clone();
        same->deleteAttribute("skinIndex"), same->deleteAttribute("skinWeight");
        carryWeights(*skin, *same);
        CHECK(furthest(getSkinWeights(*same, 2), getSkinWeights(*skin, 2)) < 1e-4f);

        const auto light = CylinderGeometry::create(kRadius, kRadius, 3.6f, 12, 40, true);
        light->translate(0.f, 2.f, 0.f);
        carryWeights(*skin, *light);
        const auto w = getSkinWeights(*light, 2);
        addsUp(w);
        const auto at = placesOf(*light);
        float off = 0.f;
        for (std::size_t v = 0; v < at.size(); ++v) off = std::max(off, std::abs(w.of(v)[1] - second(at[v].y)));
        CHECK(off < 0.04f);
    }
    SECTION("a sleeve goes by the arm in it, though the body beside it is nearer") {
        const auto body = CylinderGeometry::create(0.3f, 0.3f, 2.f, 64, 40), arm = CylinderGeometry::create(0.1f, 0.1f, 2.f, 48, 40);
        arm->translate(0.45f, 0.f, 0.f);
        const auto both = mergeBufferGeometries(std::vector<Geometry>{body, arm});
        SkinWeights w;
        w.bones = 2;
        for (const auto& p : placesOf(*both)) w.values.insert(w.values.end(), {p.x < 0.32f ? 1.f : 0.f, p.x < 0.32f ? 0.f : 1.f});
        setSkinWeights(*both, w);
        for (const float thick : {0.f, 0.02f}) {
            const auto cloth = sleeve(0.13f, -0.8f, 0.8f, thick, 0.45f);// 0.02 from the body and 0.03 from the arm
            carryWeights(*both, *cloth);
            CHECK(least(getSkinWeights(*cloth, 2), placesOf(*cloth), 1, everywhere) > 0.999f);
        }
    }
    SECTION("what hangs loose goes by what is round it as well, and out of reach only by that") {
        // A skirt that starts close round the upper end of the limb and hangs wide of it, down to the lower one.
        const auto low = [](const Vector3& p) { return p.y < 0.6f; };
        const auto skirt = CylinderGeometry::create(kRadius + 0.01f, 1.2f, 3.f, 48, 60, true);
        skirt->translate(0.f, 2.f, 0.f);
        const auto at = placesOf(*skirt);
        carryWeights(*skin, *skirt);
        const auto loose = getSkinWeights(*skirt, 2);
        CHECK(least(loose, at, 0, low) > 0.8f);
        const auto& index = skirt->getIndex()->array();
        float jump = 0.f;
        for (std::size_t i = 0; i < index.size(); ++i) jump = std::max(jump, std::abs(loose.of(index[i])[0] - loose.of(index[i % 3 == 2 ? i - 2 : i + 1])[0]));
        CHECK(jump < 0.06f);// where the limb goes from 0 to 1 over a few of these triangles

        CarryOptions options;
        options.reach = 0.1f;
        carryWeights(*skin, *skirt, options);
        CHECK(least(getSkinWeights(*skirt, 2), at, 1, everywhere) > 0.99f);
        // One that is nowhere near the skin has only that to go by.
        skirt->translate(3.f, 0.f, 0.f);
        carryWeights(*skin, *skirt, options);
        CHECK(least(getSkinWeights(*skirt, 2), placesOf(*skirt), 0, low) > 0.6f);
        options.reach = -1.f;
        CHECK_THROWS_AS(carryWeights(*skin, *skirt, options), std::invalid_argument);
    }
    SECTION("a hair goes by its root") {
        const auto hair = CylinderGeometry::create(0.01f, 0.01f, 3.f, 6, 30, true);
        CarryOptions options;
        options.from.assign(placesOf(*hair).size(), {kRadius, 1.9f, 0.f});
        carryWeights(*skin, *hair, options);
        const auto [low, high] = range(getSkinWeights(*hair, 2), placesOf(*hair), 1, everywhere);
        CHECK(low == high);
        CHECK_THAT(low, WithinAbs(second(1.9f), 0.03f));
        options.from.pop_back();
        CHECK_THROWS_AS(carryWeights(*skin, *hair, options), std::invalid_argument);
    }
    SECTION("from a skin that has some") {
        CHECK_THROWS_AS(carryWeights(*limb(), *skin), std::invalid_argument);
    }
}

TEST_CASE("It says what is wrong with what it is given") {
    const auto g = limb();
    const auto skeleton = twoBones();
    CHECK_THROWS_AS(skinWeights(*BufferGeometry::create(), *skeleton), std::invalid_argument);
    CHECK_THROWS_AS(skinWeights(*g, *Skeleton::create({})), std::invalid_argument);
    const auto wrong = [&](const auto& change) {
        SkinOptions options;
        change(options);
        CHECK_THROWS_AS(skinWeights(*g, *skeleton, options), std::invalid_argument);
    };
    wrong([](SkinOptions& o) { o.soft = 0.f; });
    wrong([](SkinOptions& o) { o.leaveOut = {2}; });
    wrong([](SkinOptions& o) { o.leaveOut = {0, 1}; });
    wrong([](SkinOptions& o) { o.ends[-1] = Vector3(); });
    wrong([](SkinOptions& o) { o.allow.assign(7, 1); });
    const std::vector<float> all(placesOf(*g).size(), 1.f);
    auto gap = all, none = all;
    gap[7] = 0.f, none[7] = std::numeric_limits<float>::quiet_NaN();
    wrong([&](SkinOptions& o) { o.parts = {{{0}, {1.f, 1.f, 1.f}}}; });
    wrong([&](SkinOptions& o) { o.parts = {{{}, all}}; });
    wrong([&](SkinOptions& o) { o.parts = {{{2}, all}}; });
    wrong([&](SkinOptions& o) { o.parts = {{{0, 1}, all, 0.f}}; });
    wrong([&](SkinOptions& o) { o.parts = {{{0, 1}, gap}}; });
    wrong([&](SkinOptions& o) { o.parts = {{{0, 1}, none}}; });
    wrong([&](SkinOptions& o) { o.parts = {{{0, 1}, all}}, o.allow.assign(2 * all.size(), 1); });
    g->getAttribute<float>("position")->setX(3, std::numeric_limits<float>::quiet_NaN());
    CHECK_THROWS_AS(skinWeights(*g, *skeleton), std::invalid_argument);
}

TEST_CASE("The solver solves what it is given") {
    using namespace threepp::surfaces;
    const auto shape = limb(0.4f, 0.04f);
    std::vector<Point3> at;
    for (const auto& p : placesOf(*shape)) at.push_back({p.x, p.y, p.z});
    const auto& index = shape->getIndex()->array();
    std::vector<Tri> triangles(index.size() / 3);
    for (std::size_t i = 0; i < index.size(); ++i) triangles[i / 3][i % 3] = static_cast<int>(index[i]);
    REQUIRE(at.size() > 5000);

    std::mt19937 dice(3);
    std::uniform_real_distribution<double> any(0., 1.);
    std::vector<char> held(at.size(), 0);
    for (auto& h : held) h = any(dice) < 0.01;
    Laplacian l(at, triangles);
    for (auto& s : l.sum) s += 1e-3 * any(dice);
    Solver solver(l, at, held);
    for (int round = 0; round < 2; ++round) {
        std::vector<std::array<double, 3>> b(at.size());
        for (auto& row : b)
            for (auto& x : row) x = any(dice) - 0.5;
        auto x = b;
        solver.solve(x);
        double off = 0;
        for (std::size_t v = 0; v < at.size(); ++v)
            for (std::size_t k = 0; k < 3; ++k) {
                double sum = x[v][k];
                if (!held[v]) {
                    sum *= l.sum[v];
                    for (int e = l.start[v]; e < l.start[v + 1]; ++e)
                        if (const auto o = static_cast<std::size_t>(l.to[static_cast<std::size_t>(e)]); !held[o]) sum -= l.weight[static_cast<std::size_t>(e)] * x[o][k];
                }
                off = std::max(off, std::abs(sum - b[v][k]));
            }
        CHECK(off < 1e-9);
        // The same solver again, for other weights.
        std::vector<double> stiff(triangles.size());
        for (auto& s : stiff) s = 0.1 + any(dice);
        l = Laplacian(at, triangles, stiff);
        solver.factor(l);
    }
}
