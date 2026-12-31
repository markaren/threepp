#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/fauna/Eagle.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/textures/Texture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using namespace threepp;
using namespace threepp::fauna;
using Catch::Matchers::WithinAbs;

namespace {

    constexpr std::array kActs{Eagle::Act::Perch, Eagle::Act::TakeOff, Eagle::Act::Land, Eagle::Act::Flap, Eagle::Act::Glide, Eagle::Act::Fly};

    const std::vector<float>& floats(const BufferGeometry& g, const char* name) { return g.getAttribute<float>(name)->array(); }
    Vector3 row(const std::vector<float>& from, size_t i) { return {from[i * 3], from[i * 3 + 1], from[i * 3 + 2]}; }

    // One takes seconds to make, so the tests share it, with small pictures.
    std::shared_ptr<const EagleBody> shared() {
        static const auto body = std::make_shared<const EagleBody>(makeEagle({.texture = 256}));
        return body;
    }

    // Where its vertices are now, part by part.
    std::vector<std::vector<Vector3>> outline(Eagle& eagle) {
        eagle.updateMatrixWorld(true);
        std::vector<std::vector<Vector3>> out;
        eagle.traverseType<SkinnedMesh>([&](SkinnedMesh& mesh) {
            const auto& p = floats(*mesh.geometry(), "position");
            const auto& move = mesh.geometry()->getMorphAttribute("position")->front()->typed<float>()->array();
            const float perched = mesh.morphTargetInfluences()[0];
            mesh.skeleton->update();
            auto& places = out.emplace_back();
            for (size_t i = 0; i < p.size() / 3; ++i) {
                Vector3 v = row(p, i) + row(move, i) * perched;
                mesh.boneTransform(i, v);
                places.push_back(v);
            }
        });
        return out;
    }

}// namespace

TEST_CASE("The same parameters give the same eagle, another seed another") {

    EagleParams p{.texture = 128};
    const auto a = makeEagle(p), b = makeEagle(p);
    p.seed = 3;
    const auto c = makeEagle(p);
    REQUIRE(a.parts.size() == b.parts.size());
    REQUIRE(a.parts.size() == c.parts.size());
    for (size_t i = 0; i < a.parts.size(); ++i) CHECK(floats(*a.parts[i].geometry, "position") == floats(*b.parts[i].geometry, "position"));
    const auto same = [&](size_t i) { return floats(*a.parts[i].geometry, "position") == floats(*c.parts[i].geometry, "position"); };
    size_t differ = 0;
    for (size_t i = 0; i < a.parts.size(); ++i) differ += !same(i);
    CHECK(differ >= 3);
}

TEST_CASE("Every part is whole: finite, held by bones, and has a shape for the perch") {

    size_t triangles = 0;
    for (const auto& part : shared()->parts) {
        const auto& g = *part.geometry;
        const auto &p = floats(g, "position"), &n = floats(g, "normal"), &w = floats(g, "skinWeight"), &b = floats(g, "skinIndex");
        const auto& move = part.geometry->getMorphAttribute("position")->front()->typed<float>()->array();
        size_t bad = 0, loose = 0;
        for (const auto* values : {&p, &n, &floats(g, "uv"), &move})
            for (const float f : *values) bad += !std::isfinite(f);
        for (size_t i = 0; i < n.size() / 3; ++i) bad += std::abs(row(n, i).length() - 1.f) > 1e-3f;
        for (size_t i = 0; i < w.size(); i += 4) loose += std::abs(w[i] + w[i + 1] + w[i + 2] + w[i + 3] - 1.f) > 1e-3f;
        for (const float f : b) loose += f < 0.f || f >= static_cast<float>(EagleRig::count);
        CHECK(bad == 0);
        CHECK(loose == 0);
        CHECK(move.size() == p.size());
        CHECK(g.morphTargetsRelative);
        CHECK(part.material->map);
        triangles += g.getIndex()->array().size() / 3;
    }
    CHECK(triangles > 60000);
    CHECK(triangles < 160000);
}

TEST_CASE("It is as large as an eagle, and stands on what it grips") {

    Eagle eagle(shared());
    const auto sizeOf = [&] {
        Vector3 low(1e9f, 1e9f, 1e9f), high(-1e9f, -1e9f, -1e9f);
        for (const auto& part : outline(eagle))
            for (const auto& p : part) low.min(p), high.max(p);
        return std::pair{low, high};
    };
    const auto [low, high] = sizeOf();
    CHECK(high.y > 0.44f);
    CHECK(high.y < 0.60f);
    CHECK(high.x - low.x < 0.40f);// the wings are folded
    CHECK(low.y > -0.30f);

    eagle.pose(Eagle::Act::Glide, 0.f);
    const auto [left, right] = sizeOf();
    CHECK(right.x - left.x > 1.9f);
    CHECK(right.x - left.x < 2.6f);
    CHECK_THAT(right.x + left.x, WithinAbs(0.f, 0.02f));
}

TEST_CASE("Its toes stay where they grip until it leaps, and from when it lands") {

    Eagle eagle(shared());
    const Vector3 left = eagle.joint(EagleRig::FootLeft), right = eagle.joint(EagleRig::FootRight);
    const auto off = [&] { return std::max((eagle.joint(EagleRig::FootLeft) - left).length(), (eagle.joint(EagleRig::FootRight) - right).length()); };
    for (float t = 0.f; t < 1.74f; t += 0.02f) {
        eagle.pose(Eagle::Act::TakeOff, t);
        CHECK(off() < 1e-4f);
    }
    eagle.pose(Eagle::Act::TakeOff, 2.2f);
    CHECK(off() > 0.1f);
    for (float t = 3.11f; t < 6.f; t += 0.02f) {
        eagle.pose(Eagle::Act::Land, t);
        CHECK(off() < 1e-4f);
    }
}

TEST_CASE("It moves without a jump, also from one act to the next") {

    Eagle eagle(shared());
    constexpr float dt = 1.f / 240.f;
    const auto places = [&] {
        std::array<Vector3, EagleRig::count> at;
        for (int j = 0; j < EagleRig::count; ++j) at[static_cast<size_t>(j)] = eagle.joint(static_cast<EagleRig::Joint>(j));
        return at;
    };
    const auto fastest = [&](float seconds) {
        float most = 0.f;
        auto before = places();
        for (float t = 0.f; t < seconds; t += dt) {
            eagle.update(dt);
            const auto now = places();
            for (size_t j = 0; j < now.size(); ++j) most = std::max(most, (now[j] - before[j]).length() / dt);
            before = now;
        }
        return most;
    };
    CHECK(fastest(1.f) < 1.f);
    eagle.act(Eagle::Act::TakeOff);
    CHECK(fastest(9.f) < 12.f);// and on, flying
    CHECK(eagle.doing() == Eagle::Act::Fly);
    eagle.act(Eagle::Act::Glide);
    CHECK(fastest(2.f) < 9.f);
    // A landing begins where it says; it is not flown to.
    eagle.pose(Eagle::Act::Land, 0.f);
    CHECK(fastest(7.f) < 12.f);
    CHECK(eagle.doing() == Eagle::Act::Perch);
}

TEST_CASE("What is over begins again where it was") {

    Eagle eagle(shared());
    for (const auto act : {Eagle::Act::Perch, Eagle::Act::Flap, Eagle::Act::Glide, Eagle::Act::Fly}) {
        std::array<Vector3, EagleRig::count> at;
        eagle.pose(act, 0.f);
        for (int j = 0; j < EagleRig::count; ++j) at[static_cast<size_t>(j)] = eagle.joint(static_cast<EagleRig::Joint>(j));
        eagle.pose(act, Eagle::length(act));
        for (int j = 0; j < EagleRig::count; ++j) CHECK((eagle.joint(static_cast<EagleRig::Joint>(j)) - at[static_cast<size_t>(j)]).length() < 2e-3f);
    }
}

TEST_CASE("By hand it goes from the glide to the wingbeat") {

    Eagle eagle(shared());
    const auto tip = [&] { return eagle.joint(EagleRig::FingersLeft); };
    eagle.pose(Eagle::Act::Glide, 0.4f);
    const Vector3 gliding = tip();
    eagle.fly(0.4f, 0.f, 0.f);
    CHECK((tip() - gliding).length() < 1e-5f);
    eagle.pose(Eagle::Act::Flap, 0.f);
    const Vector3 up = tip();
    eagle.fly(0.4f, 0.f, 1.f);
    CHECK((tip() - up).length() < 1e-5f);
    CHECK(up.y > gliding.y + 0.2f);
    for (const auto act : kActs) CHECK(Eagle::length(act) > 0.5f);
}
