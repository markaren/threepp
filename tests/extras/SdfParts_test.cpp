// Solids of parts that have names: held against the same solid written as one formula, and against bodies for which it is plain
// which part a place belongs to.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/geometry/SdfParts.hpp"
#include "threepp/extras/geometry/Unwrap.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

    const Box3 kRoom({-2.f, -2.f, -2.f}, {2.f, 2.f, 2.f});

    Box3 about(const Vector3& at, float size) { return {at - Vector3(size, size, size), at + Vector3(size, size, size)}; }

    Vector3 left(const Vector3& p) { return {std::abs(p.x), p.y, p.z}; }

    std::vector<Vector3> scattered(int count) {
        std::mt19937 random(5);
        std::uniform_real_distribution<float> any(-2.f, 2.f);
        std::vector<Vector3> all;
        for (int i = 0; i < count; ++i) {
            const float x = any(random), y = any(random), z = any(random);
            all.emplace_back(x, y, z);
        }
        return all;
    }

    // A head with two ears and a mouth, as one formula and in parts.
    const Vector3 kEar{0.8f, 0.8f, 0.f}, kMouth{0.f, -0.3f, 1.f};
    float skull(const Vector3& p) { return sdf::sphere(p, {}, 1.f); }
    float ear(const Vector3& p) { return sdf::sphere(p, kEar, 0.4f); }
    float mouth(const Vector3& p) { return sdf::sphere(p, kMouth, 0.3f); }
    float formula(const Vector3& p) { return sdf::cut(sdf::join(skull(p), ear(left(p)), 0.2f), mouth(p), 0.1f); }
    sdf::Parts head() {
        sdf::Parts parts;
        parts["ear"].mirrored = true;
        parts.join("skull", skull, about({}, 1.f));
        parts.join("ear", ear, about(kEar, 0.4f), 0.2f);
        parts.cut("mouth", mouth, about(kMouth, 0.3f), 0.1f);
        return parts;
    }

    std::vector<float> asked(const sdf::Parts& parts, const std::vector<Vector3>& at) {
        std::vector<float> d(at.size());
        parts(at.data(), d.data(), at.size());
        return d;
    }

    // The least and the most of `of` at the places that `where` picks.
    template<class Where>
    std::pair<float, float> range(const std::vector<float>& of, const std::vector<Vector3>& at, const Where& where) {
        REQUIRE(of.size() == at.size());
        std::pair<float, float> r{std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
        for (std::size_t i = 0; i < at.size(); ++i)
            if (where(at[i])) r = {std::min(r.first, of[i]), std::max(r.second, of[i])};
        REQUIRE(r.first <= r.second);// there are some
        return r;
    }

    // Every side of a triangle is that of one other, which runs along it the other way.
    bool closed(const std::vector<unsigned int>& index) {
        std::set<std::pair<unsigned int, unsigned int>> sides;
        for (std::size_t t = 0; t < index.size(); t += 3)
            for (std::size_t k = 0; k < 3; ++k)
                if (!sides.emplace(index[t + k], index[t + (k + 1) % 3]).second) return false;
        return std::all_of(sides.begin(), sides.end(), [&](const auto& s) { return sides.count({s.second, s.first}) > 0; });
    }

    // How long the sides of triangles are, on average, where all three corners are picked.
    template<class Where>
    float sideOf(const std::vector<Vector3>& at, const std::vector<unsigned int>& index, const Where& where) {
        float sum = 0.f, n = 0.f;
        for (std::size_t t = 0; t < index.size(); t += 3) {
            const Vector3 &a = at[index[t]], &b = at[index[t + 1]], &c = at[index[t + 2]];
            if (where(a) && where(b) && where(c)) sum += a.distanceTo(b) + b.distanceTo(c) + c.distanceTo(a), n += 3.f;
        }
        REQUIRE(n > 0.f);
        return sum / n;
    }

    std::shared_ptr<Skeleton> skeletonOf(const std::vector<std::pair<int, Vector3>>& joints) {
        std::vector<std::shared_ptr<Bone>> bones;
        for (const auto& [on, at] : joints) {
            bones.push_back(Bone::create());
            bones.back()->position.copy(on < 0 ? at : at - joints[static_cast<std::size_t>(on)].second);
            if (on >= 0) bones[static_cast<std::size_t>(on)]->add(bones.back());
        }
        bones.front()->updateMatrixWorld(true);
        return Skeleton::create(bones);
    }

    std::vector<float> ofBone(const SkinWeights& w, std::size_t bone) {
        std::vector<float> all;
        for (std::size_t v = 0; v * static_cast<std::size_t>(w.bones) < w.values.size(); ++v) all.push_back(w.of(v)[bone]);
        return all;
    }

    std::vector<Vector3> placesOf(const BufferGeometry& g) {
        const auto* p = g.getAttribute<float>("position");
        std::vector<Vector3> all(static_cast<std::size_t>(p->count()));
        for (std::size_t i = 0; i < all.size(); ++i) all[i].set(p->getX(i), p->getY(i), p->getZ(i));
        return all;
    }

}// namespace

TEST_CASE("Parts make the solid that their formula makes, for one point and for many") {

    const auto at = scattered(30000);
    const auto parts = head();
    const auto many = asked(parts, at);
    std::size_t apart = 0, inside = 0;
    for (std::size_t i = 0; i < at.size(); ++i) {
        const float d = formula(at[i]);
        apart += parts(at[i]) != d || many[i] != d;
        inside += d < 0.f;
    }
    CHECK(apart == 0);
    CHECK(inside > 1000);
    CHECK(parts.names() == std::vector<std::string>{"ear", "skull", "mouth"});

    const auto whole = sdf::mesh(formula, kRoom, 0.05f), named = sdf::mesh(parts, kRoom, 0.05f);
    CHECK(whole.index == named.index);
    CHECK(whole.positions == named.positions);

    // Nothing at all is far from everywhere.
    CHECK(sdf::Parts().empty());
    CHECK(sdf::Parts()({}) > 1e6f);
    CHECK(sdf::mesh(sdf::Parts(), kRoom, 0.2f).empty());
}

TEST_CASE("A shape is asked only about what is near its box, a mirrored one only about its own side") {

    std::atomic<std::size_t> all{0}, near{0}, astray{0};
    sdf::Parts parts;
    parts["ear"].mirrored = true;
    parts.join("skull", [&](const Vector3& p) { return ++all, skull(p); });
    parts.join("ear", [&](const Vector3& p) { return ++near, astray += p.x < 0.f, ear(p); }, about(kEar, 0.4f), 0.2f);
    const auto s = sdf::mesh(parts, kRoom, 0.05f);
    CHECK(closed(s.index));
    CHECK(near > 1000);
    CHECK(near < all / 2);
    CHECK(astray == 0);
}

TEST_CASE("Whatever a solid is made of, what is passed over makes no difference") {

    // Balls of all sizes in no order at all, put to each other and taken away, some of them on both sides.
    struct Ball {
        Vector3 at;
        float radius, blend;
        bool cut, mirrored;
        [[nodiscard]] float operator()(const Vector3& p) const { return sdf::sphere(p, at, radius); }
    };
    const auto at = scattered(20000);
    std::mt19937 random(11);
    std::uniform_real_distribution<float> any(-1.8f, 1.8f), some(0.f, 1.f);
    for (const int count : {1, 2, 7, 30, 90}) {
        INFO(count << " balls");
        std::vector<Ball> balls;
        for (int i = 0; i < count; ++i) {
            const float x = any(random), y = any(random), z = any(random), size = some(random) * some(random), blend = some(random);
            balls.push_back({{x, y, z}, 0.05f + 0.6f * size, blend < 0.3f ? 0.f : 0.5f * (blend - 0.3f), i > 0 && some(random) < 0.25f, some(random) < 0.5f});
        }
        std::vector<float> d(at.size(), 1e9f);
        for (std::size_t i = 0; i < at.size(); ++i)
            for (const Ball& b : balls) {
                const float own = b(b.mirrored ? left(at[i]) : at[i]);
                d[i] = b.cut ? sdf::cut(d[i], own, b.blend) : sdf::join(d[i], own, b.blend);
            }

        // Of functions for one point, of functions for many, and of both by turns.
        for (int kind = 0; kind < 3; ++kind) {
            INFO("kind " << kind);
            std::atomic<std::size_t> asks{0};
            sdf::Parts parts;
            parts["pair"].mirrored = true;
            for (std::size_t k = 0; k < balls.size(); ++k) {
                const Ball& b = balls[k];
                const auto put = [&](const auto& shape) {
                    const std::string name = b.mirrored ? "pair" : "single";
                    if (b.cut) parts.cut(name, shape, about(b.at, b.radius), b.blend);
                    else
                        parts.join(name, shape, about(b.at, b.radius), b.blend);
                };
                if (kind == 0 || (kind == 2 && k % 3 == 0)) put([&asks, b](const Vector3& p) { return ++asks, b(p); });
                else
                    put([&asks, b, thread = std::this_thread::get_id(), size = at.size()](const Vector3* p, float* own, std::size_t n) {
                        if (std::this_thread::get_id() != thread || n == 0 || n > size) std::terminate();
                        asks += n;
                        for (std::size_t i = 0; i < n; ++i) own[i] = b(p[i]);
                    });
            }
            CHECK(asked(parts, at) == d);
            CHECK(asks < 4 * at.size());// however many there are, a place has few about it
            std::size_t apart = 0;
            for (std::size_t i = 0; i < at.size(); i += 7) apart += parts(at[i]) != d[i];
            CHECK(apart == 0);
        }
    }
}

TEST_CASE("It tells how much of each part there is at a place, and that is all there is") {

    auto parts = head();
    const auto on = sdf::mesh(parts, kRoom, 0.05f).positions;
    const auto of = [&](const char* name) { return parts.share(name, on); };
    const auto addUp = [&] {
        std::vector<float> sum(on.size(), 0.f);
        for (const auto& name : parts.names()) {
            const auto share = parts.share(name, on);
            for (std::size_t i = 0; i < on.size(); ++i) sum[i] += share[i];
        }
        const auto [least, most] = range(sum, on, [](const Vector3&) { return true; });
        CHECK_THAT(least, WithinAbs(1.f, 1e-5f));
        CHECK_THAT(most, WithinAbs(1.f, 1e-5f));
    };
    addUp();
    CHECK(range(of("skull"), on, [](const Vector3& p) { return p.y < -0.8f; }).first == 1.f);
    CHECK(range(of("ear"), on, [](const Vector3& p) { return p.y > 1.f && p.x > 0.8f; }).first == 1.f);
    CHECK(range(of("ear"), on, [](const Vector3& p) { return p.y > 1.f && p.x < -0.8f; }).first == 1.f);
    CHECK(range(of("ear"), on, [](const Vector3& p) { return p.y < 0.f; }).second == 0.f);
    CHECK(range(of("mouth"), on, [](const Vector3& p) { return p.distanceTo(kMouth) < 0.31f && p.length() < 0.9f; }).first == 1.f);// its wall
    CHECK(range(of("mouth"), on, [](const Vector3& p) { return p.z < 0.f; }).second == 0.f);

    // One goes over into the other within `give`, half of it on each side of where they are equally far.
    for (const float give : {0.05f, 0.2f, 0.7f}) {
        INFO("over " << give);
        parts["ear"].give = give;
        const auto share = of("ear");
        const auto ahead = [](const Vector3& p) { return skull(p) - ear(left(p)); };// of the ear
        CHECK(range(share, on, [&](const Vector3& p) { return ahead(p) > 0.501f * give; }).first == 1.f);
        CHECK(range(share, on, [&](const Vector3& p) { return ahead(p) < -0.501f * give; }).second == 0.f);
        const auto [least, most] = range(share, on, [&](const Vector3& p) { return std::abs(ahead(p)) < 0.25f * give; });
        CHECK(least > 0.15f);
        CHECK(most < 0.85f);
        addUp();
    }
}

TEST_CASE("A mark names the skin and leaves the solid alone") {

    auto parts = head();
    const auto at = scattered(5000);
    const auto before = asked(parts, at);
    const auto on = sdf::mesh(parts, kRoom, 0.05f).positions;
    parts["cheek"].mirrored = true;
    const Vector3 middle{0.8f, -0.3f, 0.5f};
    parts.mark("cheek", [&](const Vector3& p) { return sdf::sphere(p, middle, 0.4f); }, sdf::Parts::everywhere(), 0.1f);
    CHECK(asked(parts, at) == before);
    for (std::size_t i = 0; i < at.size(); i += 50) CHECK(parts(at[i]) == before[i]);

    const auto cheek = parts.share("cheek", on), rest = parts.share("skull", on);
    const auto far = [&](const Vector3& p) { return left(p).distanceTo(middle); };
    CHECK(range(cheek, on, [&](const Vector3& p) { return far(p) < 0.34f; }).first == 1.f);
    CHECK(range(cheek, on, [&](const Vector3& p) { return far(p) > 0.46f; }).second == 0.f);
    CHECK(range(rest, on, [&](const Vector3& p) { return far(p) < 0.34f; }).second == 0.f);
}

TEST_CASE("Legs that are nearer to each other than their skin gives follow their own bones only") {

    // The gap between them is a tenth, and each gives over fifteen times that.
    sdf::Parts body;
    body["trunk"].bones = {0};
    body["leg"] = {.mirrored = true, .bones = {1, 2, 3, 4}, .give = 1.5f};
    const Vector3 hip{0.2f, 1.f, 0.f}, sole{0.2f, -1.f, 0.f};
    body.join("trunk", [](const Vector3& p) { return sdf::ellipsoid(p, {0.f, 1.3f, 0.f}, {0.6f, 0.5f, 0.5f}); }, {{-0.6f, 0.8f, -0.5f}, {0.6f, 1.8f, 0.5f}});
    body.join("leg", [&](const Vector3& p) { return sdf::capsule(p, hip, sole, 0.15f); }, {sole - Vector3(0.15f, 0.15f, 0.15f), hip + Vector3(0.15f, 0.15f, 0.15f)}, 0.1f);
    const auto skin = sdf::mesh(body, kRoom, 0.03f).geometry();
    const auto on = placesOf(*skin);
    const auto skeleton = skeletonOf({{-1, {0.f, 1.3f, 0.f}}, {0, {0.2f, 1.f, 0.f}}, {1, {0.2f, 0.f, 0.f}}, {0, {-0.2f, 1.f, 0.f}}, {3, {-0.2f, 0.f, 0.f}}});
    SkinOptions options;
    options.parts = body.held(*skin);
    const auto w = skinWeights(*skin, *skeleton, options);

    for (const bool right : {false, true}) {
        INFO("right " << right);
        const auto low = [&](const Vector3& p) { return p.y < 0.f && (p.x < 0.f) == right; };
        const std::size_t own = right ? 3 : 1, other = right ? 1 : 3;
        for (const std::size_t bone : {other, other + 1}) CHECK(range(ofBone(w, bone), on, low).second < 1e-3f);
        CHECK(range(ofBone(w, own + 1), on, [&](const Vector3& p) { return low(p) && p.y < -0.6f; }).first > 0.99f);
    }
    CHECK(range(ofBone(w, 0), on, [](const Vector3& p) { return p.y > 1.75f; }).first > 0.8f);
}

TEST_CASE("What isn't said of a part it has from what it sits on") {

    sdf::Parts body;
    body["leg"] = {.bones = {3, 4}, .soft = 0.5f, .detail = 2.f};
    body.join("trunk", [](const Vector3& p) { return sdf::sphere(p, {0.f, 1.f, 0.f}, 0.5f); });
    body.join("leg", [](const Vector3& p) { return sdf::capsule(p, {0.f, 0.7f, 0.f}, {0.f, -0.7f, 0.f}, 0.2f); }, sdf::Parts::everywhere(), 0.1f);
    body.join("hoof", [](const Vector3& p) { return sdf::sphere(p, {0.f, -0.8f, 0.f}, 0.3f); }, sdf::Parts::everywhere(), 0.05f);
    const auto on = sdf::mesh(body, kRoom, 0.05f).positions;
    const auto trunk = [](const Vector3& p) { return p.y > 1.f; };
    const auto hoof = [](const Vector3& p) { return p.y < -0.8f; };
    CHECK(range(body.share("hoof", on), on, hoof).first == 1.f);

    // The hoof goes with the leg's bones. The trunk sits on nothing, so there the skin is of no piece.
    auto held = body.held(on);
    REQUIRE(held.size() == 1);
    CHECK(held[0].bones == std::vector<int>{3, 4});
    CHECK(held[0].soft == 0.5f);
    CHECK(range(held[0].share, on, hoof).first == 1.f);
    CHECK(range(held[0].share, on, trunk).second == 0.f);
    body["trunk"].bones = {0};
    held = body.held(on);
    REQUIRE(held.size() == 2);
    for (std::size_t i = 0; i < on.size(); ++i) REQUIRE(std::abs(held[0].share[i] + held[1].share[i] - 1.f) < 1e-5f);

    // It is as fine as the leg, too, and the trunk is as fine as all else.
    const auto detail = body.detail(on);
    CHECK(range(detail, on, hoof).first == 2.f);
    CHECK(range(detail, on, trunk).second == 1.f);
    // Never anything in between: it is that of the part that there is most of.
    CHECK(std::all_of(detail.begin(), detail.end(), [](float d) { return d == 1.f || d == 2.f; }));
    // The trunk counts for what it covers, though nothing was said of it.
    const auto ofTrunk = body.share("trunk", on);
    int both = 0;
    for (std::size_t i = 0; i < on.size(); ++i) {
        if (std::abs(ofTrunk[i] - 0.5f) < 1e-3f) continue;
        REQUIRE(detail[i] == (ofTrunk[i] > 0.5f ? 1.f : 2.f));
        both += ofTrunk[i] > 0.5f && ofTrunk[i] < 1.f;
    }
    CHECK(both > 10);
    body["hoof"].detail = 0.5f;
    CHECK(range(body.detail(on), on, hoof).second == 0.5f);
    CHECK(sdf::Parts(head()).detail(on) == std::vector<float>(on.size(), 1.f));
}

TEST_CASE("The mesh is finer round a part that asks for it, on both sides, and one closed surface") {

    auto parts = head();
    const auto coarse = sdf::mesh(parts, kRoom, 0.1f);
    parts["ear"].cell = 0.03f;
    const auto s = sdf::mesh(parts, kRoom, 0.1f);
    CHECK(closed(s.index));
    float off = 0.f;
    for (const auto& p : s.positions) off = std::max(off, std::abs(formula(p)));
    CHECK(off < 1e-3f);
    const auto side = [](const sdf::Surface& of, const auto& where) { return sideOf(of.positions, of.index, where); };
    const auto onEar = [](const Vector3& p) { return p.y > 1.f && p.x > 0.8f; };
    const auto onOther = [](const Vector3& p) { return p.y > 1.f && p.x < -0.8f; };
    const auto below = [](const Vector3& p) { return p.y < -0.6f; };
    CHECK(side(s, onEar) < 0.04f);
    CHECK_THAT(side(s, onOther), WithinRel(side(s, onEar), 0.05f));
    CHECK_THAT(side(s, below), WithinRel(side(coarse, below), 0.01f));
    CHECK(side(s, below) > 0.08f);

    // What the caller wants to be finer besides is so as well.
    sdf::MeshOptions more;
    more.finer.push_back({about({0.f, -1.f, 0.f}, 0.6f), 0.05f});
    const auto both = sdf::mesh(parts, kRoom, 0.1f, more);
    CHECK(closed(both.index));
    CHECK(side(both, below) < 0.06f);
    CHECK(side(both, onEar) < 0.04f);
}

TEST_CASE("Functions for many points at once are called from the thread that asks") {

    const auto here = std::this_thread::get_id();
    std::size_t calls = 0, elsewhere = 0;
    sdf::Parts parts;
    parts["ear"].mirrored = true;
    parts.join("skull", skull, about({}, 1.f));
    parts.join("ear", [&](const Vector3* p, float* d, std::size_t n) {
        ++calls, elsewhere += std::this_thread::get_id() != here;
        for (std::size_t i = 0; i < n; ++i) d[i] = ear(p[i]);
    }, about(kEar, 0.4f), 0.2f);
    parts.cut("mouth", mouth, about(kMouth, 0.3f), 0.1f);
    const auto s = sdf::mesh(parts, kRoom, 0.05f), whole = sdf::mesh(head(), kRoom, 0.05f);
    CHECK(s.positions == whole.positions);
    CHECK(s.index == whole.index);
    CHECK(parts.share("ear", s.positions) == head().share("ear", s.positions));
    CHECK(calls > 0);
    CHECK(calls < 100);
    CHECK(elsewhere == 0);
    CHECK(parts({1.f, 1.f, 0.3f}) == formula({1.f, 1.f, 0.3f}));
}

TEST_CASE("Parts say what is wrong with what they are given") {

    auto parts = head();
    auto& kept = parts["ear"];
    for (int i = 0; i < 100; ++i) parts[std::to_string(i)].soft = 2.f;
    CHECK(&kept == &parts["ear"]);// there are more now, and it is where it was
    CHECK(kept.mirrored);
    CHECK(parts.at("ear").mirrored);

    CHECK_THROWS_AS(parts.at("tail"), std::invalid_argument);
    CHECK_THROWS_AS(parts.share("tail", {{}}), std::invalid_argument);
    CHECK_THROWS_AS(parts.join("tail", skull, Box3()), std::invalid_argument);
    CHECK_THROWS_AS(parts.join("tail", skull, kRoom, -1.f), std::invalid_argument);
    CHECK_THROWS_AS(parts.join("tail", skull, kRoom, std::numeric_limits<float>::quiet_NaN()), std::invalid_argument);
    CHECK_THROWS_AS(parts.join("tail", sdf::Distances()), std::invalid_argument);
    CHECK_THROWS_AS(parts.detail(BufferGeometry()), std::invalid_argument);
    CHECK_THROWS_AS(parts.held(BufferGeometry()), std::invalid_argument);
    CHECK(std::find(parts.names().begin(), parts.names().end(), "tail") == parts.names().end());// none of these made one

    // What is said of a part that no shape is of is said of nothing, and that can't be meant.
    CHECK_THROWS_AS(sdf::mesh(parts, kRoom, 0.1f), std::invalid_argument);
    CHECK_THROWS_AS(parts.detail(std::vector<Vector3>(1)), std::invalid_argument);
    CHECK_THROWS_AS(parts.held(std::vector<Vector3>(1)), std::invalid_argument);
    parts = head();
    CHECK(parts.held(std::vector<Vector3>(1)).empty());
    parts["ear"].cell = 1e-7f;
    CHECK_THROWS_AS(sdf::mesh(parts, kRoom, 0.1f), std::length_error);
}

TEST_CASE("Named parts go all the way to a light skin that is finer where it was asked to be") {

    // The hare of the header, with a skeleton of its own.
    enum { Hips, Back, Chest, EarLeft, EarRight };
    sdf::Parts hare;
    hare["body"].bones = {Hips, Back, Chest};
    hare["ear"] = {.mirrored = true, .bones = {EarLeft, EarRight}, .cell = 0.2f, .detail = 2.f};
    hare.join("body", [](const Vector3& p) { return sdf::ellipsoid(p, {0.f, 9.5f, -3.f}, {6.f, 6.5f, 11.f}); }, {{-6.f, 3.f, -14.f}, {6.f, 16.f, 8.f}});
    hare.join("ear", [](const Vector3& p) { return sdf::capsule(p, {1.5f, 14.f, 3.f}, {3.5f, 24.5f, 3.f}, 1.2f); }, {{0.3f, 12.8f, 1.8f}, {4.7f, 25.7f, 4.2f}}, 1.f);
    const auto skeleton = skeletonOf({{-1, {0.f, 9.f, -10.f}}, {Hips, {0.f, 10.f, -5.f}}, {Back, {0.f, 10.f, 1.f}}, {Chest, {1.5f, 14.f, 3.f}}, {Chest, {-1.5f, 14.f, 3.f}}});

    auto skin = sdf::mesh(hare, {{-8.f, -1.f, -16.f}, {8.f, 28.f, 14.f}}, 0.4f).geometry();
    SkinOptions held;
    held.parts = hare.held(*skin);
    held.ends = {{EarLeft, Vector3(3.5f, 24.5f, 3.f)}, {EarRight, Vector3(-3.5f, 24.5f, 3.f)}};
    setSkinWeights(*skin, skinWeights(*skin, *skeleton, held));
    const auto full = skin->getIndex()->count();
    skin = thinGeometry(*skin, 0.05f, false, hare.detail(*skin));
    CHECK(skin->getIndex()->count() < full / 3);
    UnwrapOptions flat;
    flat.size = 1024;
    flat.detail = hare.detail(*skin);
    const auto laid = unwrap(*skin, flat);
    skin = laid.geometry;

    const auto on = placesOf(*skin);
    const auto& index = skin->getIndex()->array();
    const auto& uv = skin->getAttribute<float>("uv")->array();
    const auto onEar = [](const Vector3& p) { return p.y > 17.5f; };
    const auto onBody = [](const Vector3& p) { return p.y < 12.f; };
    const auto texels = [&](const auto& where) {// to a length
        double real = 0., seen = 0.;
        for (std::size_t t = 0; t < index.size(); t += 3) {
            const auto a = index[t], b = index[t + 1], c = index[t + 2];
            if (!where(on[a]) || !where(on[b]) || !where(on[c])) continue;
            real += Vector3().crossVectors(on[b] - on[a], on[c] - on[a]).length();
            seen += std::abs((uv[2 * b] - uv[2 * a]) * (uv[2 * c + 1] - uv[2 * a + 1]) - (uv[2 * c] - uv[2 * a]) * (uv[2 * b + 1] - uv[2 * a + 1]));
        }
        return 1024. * std::sqrt(seen / real);
    };
    CHECK_THAT(texels(onEar), WithinRel(2. * laid.density, 0.05));
    CHECK_THAT(texels(onBody), WithinRel(1. * laid.density, 0.05));

    // An ear goes with its own bone, and the body with neither.
    const auto &bone = skin->getAttribute<float>("skinIndex")->array(), &weight = skin->getAttribute<float>("skinWeight")->array();
    std::vector<float> own;
    for (std::size_t v = 0; v < on.size(); ++v) {
        float sum = 0.f;
        for (std::size_t k = 4 * v; k < 4 * v + 4; ++k)
            if (static_cast<int>(bone[k]) == (on[v].x > 0.f ? EarLeft : EarRight)) sum += weight[k];
        own.push_back(sum);
    }
    CHECK(range(own, on, onEar).first > 0.99f);
    CHECK(range(own, on, [](const Vector3& p) { return p.y > 21.f; }).first > 0.999f);
    CHECK(range(own, on, onBody).second == 0.f);
}
