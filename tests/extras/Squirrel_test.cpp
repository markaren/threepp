#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/fauna/Squirrel.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/SkinnedMesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <vector>

using namespace threepp;
using namespace threepp::fauna;
using Catch::Matchers::WithinAbs;

namespace {

    const std::vector<float>& floats(const BufferGeometry& g, const char* name) { return g.getAttribute<float>(name)->array(); }
    Vector3 row(const std::vector<float>& from, size_t i) { return {from[i * 3], from[i * 3 + 1], from[i * 3 + 2]}; }

    // A wall x = 0 it can climb, seen from x > 0, on the ground y = 0.
    float corner(const Vector3& p) { return std::min(p.x, p.y); }

}// namespace

TEST_CASE("The same parameters give the same squirrel, another seed another") {

    SquirrelParams p;
    const auto a = makeSquirrel(p), b = makeSquirrel(p);
    p.seed = 3;
    const auto c = makeSquirrel(p);
    for (size_t l = 0; l < a.levels.size(); ++l) {
        CHECK(floats(*a.levels[l].skin, "position") == floats(*b.levels[l].skin, "position"));
        CHECK(floats(*a.levels[l].fur, "position") == floats(*b.levels[l].fur, "position"));
        CHECK(floats(*a.levels[l].fur, "position") != floats(*c.levels[l].fur, "position"));
    }
}

TEST_CASE("Its levels change no nearer than 4 m") {

    Squirrel squirrel({}, corner);
    const auto& levels = squirrel.levels().getLevels();
    REQUIRE(levels.size() == 4);
    CHECK(levels[1].distance > 3.99f);
}

TEST_CASE("Every part is whole: finite, faced the way its normals point, held by bones") {

    const auto body = makeSquirrel({});
    size_t before = 0;
    for (const auto& level : body.levels) {
        size_t triangles = 0;
        for (const auto& g : {level.skin, level.fur, level.eyes}) {
            const auto &p = floats(*g, "position"), &n = floats(*g, "normal"), &c = floats(*g, "color"), &w = floats(*g, "skinWeight"), &b = floats(*g, "skinIndex");
            const auto& index = g->getIndex()->array();
            triangles += index.size() / 3;
            size_t bad = 0, loose = 0;
            float turned = 0.f, surface = 0.f;
            size_t over = 0;
            for (const float f : p) bad += !std::isfinite(f);
            for (const float f : c) bad += !std::isfinite(f) || f < 0.f || f > 1.f;
            for (size_t i = 0; i < n.size() / 3; ++i) bad += std::abs(row(n, i).length() - 1.f) > 1e-3f;
            for (size_t i = 0; i < w.size(); i += 4) loose += std::abs(w[i] + w[i + 1] + w[i + 2] + w[i + 3] - 1.f) > 1e-3f;
            for (const float f : b) loose += f < 0.f || f >= static_cast<float>(SquirrelRig::count);
            for (size_t i = 0; i < index.size(); i += 3) {
                const Vector3 a = row(p, index[i]);
                Vector3 face;
                face.crossVectors(row(p, index[i + 1]) - a, row(p, index[i + 2]) - a);
                surface += face.length();
                if (face.dot(row(n, index[i]) + row(n, index[i + 1]) + row(n, index[i + 2])) < -1e-12f) turned += face.length(), ++over;
            }
            CHECK(bad == 0);
            CHECK(loose == 0);
            // but for a few, or slivers
            CHECK((turned < 0.02f * surface || static_cast<double>(over) < 0.02 * static_cast<double>(index.size() / 3)));
        }
        if (before > 0) CHECK(triangles < before);
        before = triangles;
    }
    // GL holds 64 bones.
    CHECK(SquirrelRig::count <= 64);
}

TEST_CASE("It is as large as asked for") {

    for (const float length : {0.18f, 0.22f}) {
        SquirrelParams p;
        p.length = length;
        const auto body = makeSquirrel(p);
        const auto& skin = floats(*body.levels[0].skin, "position");
        float low = 1e9f, nose = -1e9f;
        for (size_t i = 0; i < skin.size(); i += 3) low = std::min(low, skin[i + 1]), nose = std::max(nose, skin[i + 2]);
        CHECK_THAT(low, WithinAbs(0.f, 0.003f));
        CHECK_THAT(nose - body.rig.rest[SquirrelRig::Tail].z, WithinAbs(length, 0.05f * length));
    }
}

TEST_CASE("A foot that carries it stays where it is, on the surface") {

    struct Course {
        std::function<float(const Vector3&)> solid;
        Vector3 start, heading;
        std::vector<Vector3> way;
        float brush = 0.004f;// how far a joint may go under the surface (m)
    };
    const std::vector<Course> courses{
            {[](const Vector3& p) { return p.y; }, {0.f, 0.f, 0.f}, {0.f, 0.f, 1.f}, {{0.f, 0.f, 1.2f}, {0.9f, 0.f, 0.9f}}},
            {corner, {0.6f, 0.f, 0.f}, {-1.f, 0.f, 0.f}, {{0.2f, 0.f, 0.f}, {0.f, 0.3f, 0.f}, {0.f, 1.f, 0.f}}},
            // over a log, and back over it without a stop on it: a heel brushes the ground as it takes off for that
            {[](const Vector3& p) { return std::min(p.y, std::hypot(p.y - 0.06f, p.z - 0.5f) - 0.12f); }, {0.f, 0.f, 0.f}, {0.f, 0.f, 1.f}, {{0.f, 0.18f, 0.5f}, {0.3f, 0.18f, 0.5f}, {0.3f, 0.f, 1.f}, {0.f, 0.f, 0.f}}, 0.010f}};
    for (const auto& c : courses) {
        Squirrel s({}, c.solid);
        s.place(c.start, c.heading);
        s.act(Squirrel::Act::Sit, 0.5f).go(c.way).act(Squirrel::Act::Rise, 0.5f);
        std::array<Vector3, 4> at;
        std::array<bool, 4> down{};
        float slid = 0.f, off = 0.f, sunk = 0.f;
        int deepest = 0, when = 0;
        for (int f = 0; f < 60 * 30 && s.busy(); ++f) {
            s.update(1.f / 60.f);
            for (int k = 0; k < 4; ++k) {
                const auto i = static_cast<size_t>(k);
                const bool now = s.planted(k);
                if (now && down[i]) slid = std::max(slid, (s.sole(k) - at[i]).length());
                if (now) off = std::max(off, std::abs(c.solid(s.sole(k))));
                down[i] = now, at[i] = s.sole(k);
            }
            for (int j = 0; j < SquirrelRig::count; ++j) {
                const float d = c.solid(s.joint(static_cast<SquirrelRig::Joint>(j)));
                if (d < sunk) sunk = d, deepest = j, when = f;
            }
        }
        CAPTURE(deepest, when);
        CHECK_FALSE(s.busy());
        CHECK(slid < 1e-5f);
        CHECK(off < 0.003f);
        CHECK(sunk > -c.brush);
        // the middle between its feet is where it was sent
        CHECK(((s.sole(2) + s.sole(3)) * 0.5f - c.way.back()).length() < 0.06f);
    }
}

TEST_CASE("It does each thing for as long as it was told, then the next") {

    Squirrel s;
    s.act(Squirrel::Act::Sit, 2.f).go({{0.f, 0.f, 0.8f}});
    const float low = s.joint(SquirrelRig::Chest).y;
    float left = 0.f, high = 0.f;
    while (left < 10.f && s.joint(SquirrelRig::Pelvis).z < 0.05f) {
        s.update(1.f / 60.f);
        left += 1.f / 60.f;
        high = std::max(high, s.joint(SquirrelRig::Chest).y);
    }
    CHECK(high > low + 0.02f);// it sat up
    CHECK(left > 2.f);
    CHECK(left < 2.8f);
}

TEST_CASE("Its bones keep their lengths and its limbs reach their feet") {

    Squirrel s;
    s.act(Squirrel::Act::Eat, 1.f).go({{0.f, 0.f, 1.f}}).act(Squirrel::Act::Forage, 1.f).act(Squirrel::Act::Rise, 1.f);
    const auto& rest = s.body().rig.rest;
    using R = SquirrelRig;
    const std::vector<std::pair<int, int>> bones{{R::Pelvis, R::Loin}, {R::Loin, R::Back}, {R::Back, R::Chest}, {R::Neck, R::Head}, {R::ArmLeft, R::ForearmLeft}, {R::ForearmLeft, R::HandLeft}, {R::ThighRight, R::ShankRight}, {R::ShankRight, R::FootRight}, {R::FootRight, R::ToesRight}, {R::Tail + 3, R::Tail + 4}};
    float stretched = 0.f, missed = 0.f;
    while (s.busy()) {
        s.update(1.f / 60.f);
        for (const auto& [a, b] : bones) {
            const float now = (s.joint(static_cast<R::Joint>(a)) - s.joint(static_cast<R::Joint>(b))).length(), was = (rest[static_cast<size_t>(a)] - rest[static_cast<size_t>(b)]).length();
            stretched = std::max(stretched, std::abs(now - was) / was);
        }
        for (int k = 2; k < 4; ++k) {
            if (s.planted(k)) missed = std::max(missed, (s.joint(k == 2 ? R::ToesLeft : R::ToesRight) - s.sole(k)).length());
        }
    }
    CHECK(stretched < 0.01f);
    CHECK(missed < 0.020f);
}

TEST_CASE("It digs with both hands by turns, and stands on them again") {

    Squirrel s;
    s.act(Squirrel::Act::Stand, 0.5f).act(Squirrel::Act::Dig, 3.f).act(Squirrel::Act::Stand, 1.f);
    std::array<float, 2> front{-1.f, -1.f}, back{1.f, 1.f};
    int strokes = 0, both = 0;
    float slid = 0.f, jump = 0.f, before = 0.f;
    const std::array<Vector3, 2> feet{s.sole(2), s.sole(3)};
    std::array<Vector3, 2> was{s.sole(0), s.sole(1)};
    while (s.busy()) {
        s.update(1.f / 120.f);
        for (int k = 0; k < 2; ++k) {
            const auto i = static_cast<size_t>(k);
            jump = std::max(jump, (s.sole(k) - was[i]).length());
            slid = std::max(slid, (s.sole(k + 2) - feet[i]).length());
            was[i] = s.sole(k);
            if (s.planted(k)) continue;
            front[i] = std::max(front[i], s.sole(k).z), back[i] = std::min(back[i], s.sole(k).z);
        }
        const float way = s.sole(0).z - s.sole(1).z;
        if (!s.planted(0) && !s.planted(1)) ++both;
        if (way * before < 0.f) ++strokes;
        if (way != 0.f) before = way;
    }
    CHECK(strokes > 10);
    CHECK(both > 60);
    CHECK(front[0] - back[0] > 0.04f);
    CHECK(front[1] - back[1] > 0.04f);
    CHECK(jump < 0.018f);// 2 m/s
    CHECK(slid < 1e-5f);
    CHECK(s.planted(0));
    CHECK(s.planted(1));
}

TEST_CASE("It moves alike at any rate of frames, and stays finite") {

    const auto run = [](float dt) {
        Squirrel s;
        s.act(Squirrel::Act::Sit, 1.f).go({{0.f, 0.f, 0.8f}}).act(Squirrel::Act::Stand, 1.f);
        for (float t = 0.f; t < 8.f; t += dt) s.update(dt);
        return s.joint(SquirrelRig::Chest);
    };
    const Vector3 a = run(1.f / 30.f), b = run(1.f / 144.f);
    CHECK(std::isfinite(a.x + a.y + a.z));
    CHECK((a - b).length() < 0.05f);
    Squirrel s;
    s.go({{0.3f, 0.f, 0.3f}});
    s.update(5.f);// a hitch
    const Vector3 c = s.joint(SquirrelRig::Head);
    CHECK(std::isfinite(c.x + c.y + c.z));
}
