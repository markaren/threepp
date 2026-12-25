#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/fauna/Dipper.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using namespace threepp;
using namespace threepp::fauna;
using Catch::Matchers::WithinAbs;

namespace {

    using R = DipperRig;

    const std::vector<float>& floats(const BufferGeometry& g, const char* name) { return g.getAttribute<float>(name)->array(); }
    Vector3 row(const std::vector<float>& from, size_t i) { return {from[i * 3], from[i * 3 + 1], from[i * 3 + 2]}; }

    // A bank down into water that stands at y = 0.
    float bank(float z) { return 0.05f - 0.35f * std::clamp(z / 0.7f, 0.f, 1.f); }
    float solid(const Vector3& p) { return 0.85f * (p.y - bank(p.z)); }

}// namespace

TEST_CASE("The same parameters give the same dipper, another seed another") {

    DipperParams p;
    const auto a = makeDipper(p), b = makeDipper(p);
    p.seed = 3;
    const auto c = makeDipper(p);
    CHECK(floats(*a.plumage, "position") == floats(*b.plumage, "position"));
    CHECK(floats(*a.plumage, "position") != floats(*c.plumage, "position"));
}

TEST_CASE("Every part of it is whole: finite, held by bones, and as long as asked for") {

    DipperParams p;
    p.length = 0.18f;
    const auto body = makeDipper(p);
    float front = -1e9f, back = 1e9f, low = 1e9f;
    for (const auto& g : {body.skin, body.plumage, body.bare, body.eyes}) {
        const auto &at = floats(*g, "position"), &n = floats(*g, "normal"), &w = floats(*g, "skinWeight"), &b = floats(*g, "skinIndex");
        size_t bad = 0, loose = 0;
        for (const float f : at) bad += !std::isfinite(f);
        for (size_t i = 0; i < n.size() / 3; ++i) bad += std::abs(row(n, i).length() - 1.f) > 1e-2f;
        for (size_t i = 0; i < w.size(); i += 4) loose += std::abs(w[i] + w[i + 1] + w[i + 2] + w[i + 3] - 1.f) > 1e-3f;
        for (const float f : b) loose += f < 0.f || f >= static_cast<float>(R::count);
        CHECK(bad == 0);
        CHECK(loose == 0);
        for (size_t i = 0; i < at.size(); i += 3) front = std::max(front, at[i + 2]), back = std::min(back, at[i + 2]), low = std::min(low, at[i + 1]);
    }
    CHECK_THAT(front - back, WithinAbs(0.163f, 0.01f));// 0.18 stretched out; its tail is up
    CHECK_THAT(low, WithinAbs(0.f, 0.003f));
}

TEST_CASE("It walks to where it is sent, and a foot that carries it stays where it is") {

    Dipper d({}, solid);
    d.water(0.f);
    d.place({0.f, 0.f, -0.2f}, {1.f, 0.f, 0.f});
    const std::vector<Vector3> way{{0.3f, 0.f, -0.2f}, {0.f, 0.f, 0.1f}, {0.f, 0.f, 0.45f}};// the last is under water
    d.walk(way);
    std::array<Vector3, 2> at;
    std::array<bool, 2> down{};
    float slid = 0.f, off = 0.f, missed = 0.f, stretched = 0.f, air = 0.f;
    int steps = 0, when = 0;
    Vector3 where;
    const auto& rest = d.body().rig.rest;
    const auto apart = [&](int a, int b) { return std::abs((d.joint(a) - d.joint(b)).length() - (rest[static_cast<size_t>(a)] - rest[static_cast<size_t>(b)]).length()); };
    int frames = 0;
    for (; frames < 60 * 30 && d.busy(); ++frames) {
        d.update(1.f / 60.f);
        for (int k = 0; k < 2; ++k) {
            const auto i = static_cast<size_t>(k);
            const bool now = d.planted(k);
            if (now && down[i]) slid = std::max(slid, (d.sole(k) - at[i]).length());
            if (now && !down[i]) ++steps;
            if (now) {
                off = std::max(off, std::abs(d.sole(k).y - bank(d.sole(k).z)));
                const float m = (d.joint(k == 0 ? R::FootLeft : R::FootRight) - d.sole(k)).length();
                if (m > missed) missed = m, when = frames, where = d.joint(R::Trunk) - d.sole(k);
            }
            down[i] = now, at[i] = d.sole(k);
        }
        if (!down[0] && !down[1]) air += 1.f / 60.f;
        stretched = std::max({stretched, apart(R::TibiaLeft, R::TarsusLeft), apart(R::TarsusLeft, R::FootLeft), apart(R::TibiaRight, R::TarsusRight), apart(R::TarsusRight, R::FootRight)});
    }
    CAPTURE(frames, when, where.x, where.y, where.z);
    CHECK_FALSE(d.busy());
    CHECK(steps > 12);
    CHECK(slid < 1e-5f);
    CHECK(off < 0.001f);
    CHECK(missed < 0.016f);
    CHECK(stretched < 1e-4f);
    CHECK(air < 0.1f);
    const Vector3 stands = (d.sole(0) + d.sole(1)) * 0.5f;
    CHECK(std::hypot(stands.x - way.back().x, stands.z - way.back().z) < 0.025f);
}

TEST_CASE("It bobs in bouts while it stands, and its feet stay") {

    Dipper d;
    const Vector3 left = d.sole(0), right = d.sole(1);
    const float high = d.joint(R::Trunk).y;
    int bobs = 0;
    bool was = false;
    float deepest = 0.f;
    for (int f = 0; f < 60 * 20; ++f) {
        d.update(1.f / 60.f);
        const float drop = high - d.joint(R::Trunk).y;
        deepest = std::max(deepest, drop);
        const bool is = drop > 0.007f;
        bobs += is && !was;
        was = is;
    }
    CHECK(bobs > 7);
    CHECK(bobs < 24);// up to about 60 a minute, and it rests between
    CHECK(deepest > 0.010f);
    CHECK(deepest < 0.022f);
    CHECK((d.sole(0) - left).length() < 1e-5f);
    CHECK((d.sole(1) - right).length() < 1e-5f);
}

TEST_CASE("Under water it works to stay down: it bends low, beats its wings and takes new hold") {

    Dipper dry, wet;
    wet.water(0.6f);
    int holds = 0, down = 0, frames = 0;
    std::array<bool, 2> was{true, true};
    float low = 1.f, high = -1.f, slid = 0.f, far = 0.f, apart = 0.f, air = 0.f;
    std::array<Vector3, 2> at{wet.sole(0), wet.sole(1)};
    for (int f = 0; f < 60 * 20; ++f) {
        dry.update(1.f / 60.f), wet.update(1.f / 60.f);
        if (f < 60) continue;
        ++frames;
        const Vector3 trunk = wet.joint(R::Trunk);
        low = std::min(low, trunk.y), high = std::max(high, trunk.y), far = std::max(far, std::hypot(trunk.x, trunk.z));
        apart = std::max(apart, (wet.joint(R::WingLeft + 2) - wet.joint(R::WingRight + 2)).length());
        down += wet.joint(R::Neck).y < dry.joint(R::Neck).y - 0.008f;
        for (int k = 0; k < 2; ++k) {
            const auto i = static_cast<size_t>(k);
            const bool now = wet.planted(k);
            if (now && was[i] && f > 60) slid = std::max(slid, (wet.sole(k) - at[i]).length());
            holds += now && !was[i];
            was[i] = now, at[i] = wet.sole(k);
        }
        if (!was[0] && !was[1]) air += 1.f / 60.f;
    }
    CAPTURE(holds, down, frames, low, high, far, apart);
    CHECK(holds > 12);
    CHECK(down > frames * 9 / 10);
    CHECK(high - low > 0.004f);
    CHECK(high - low < 0.030f);
    CHECK(far < 0.02f);// it stays where it is
    CHECK(slid < 1e-5f);
    CHECK(air < 0.01f);// one foot always holds
    CHECK(apart > 0.05f);
}

TEST_CASE("It dives in, swims by its places and lands on its feet, without a jump") {

    Dipper d({}, solid);
    d.water(0.f);
    d.place({0.f, 0.f, 0.05f}, {0.f, 0.f, 1.f});
    const std::vector<Vector3> way{{0.f, -0.12f, 0.45f}, {0.2f, -0.18f, 0.75f}, {-0.1f, -0.15f, 0.85f}, {-0.2f, 0.f, 0.5f}};
    d.swim(way, true);
    std::array<Vector3, R::count> was, before;
    for (int j = 0; j < R::count; ++j) was[static_cast<size_t>(j)] = d.joint(j);
    before = was;
    float fastest = 0.f, jolt = 0.f, sunk = 0.f, open = 0.f;
    int worst = 0, when = 0, jolted = 0, joltedAt = 0, deep = 0, deepAt = 0;
    std::array<float, 3> nearest{1.f, 1.f, 1.f};
    bool swam = false;
    constexpr float dt = 1.f / 120.f;
    int frames = 0;
    for (; frames < 120 * 20 && (d.busy() || frames < 60); ++frames) {
        d.update(dt);
        swam |= d.swimming();
        for (int j = 0; j < R::count; ++j) {
            const auto i = static_cast<size_t>(j);
            const Vector3 p = d.joint(j);
            const float v = (p - was[i]).length() / dt;
            if (v > fastest) fastest = v, worst = j, when = frames;
            if (const float a = (p - was[i] * 2.f + before[i]).length(); j <= R::Tail && a > jolt) jolt = a, jolted = j, joltedAt = frames;
            before[i] = was[i], was[i] = p;
            if (solid(p) < sunk) sunk = solid(p), deep = j, deepAt = frames;
        }
        const Vector3 c = d.joint(R::Trunk);
        for (size_t k = 0; k < 3; ++k) nearest[k] = std::min(nearest[k], (c - way[k]).length());
        open = std::max(open, (d.joint(R::WingLeft + 2) - d.joint(R::WingRight + 2)).length());
    }
    CAPTURE(worst, when, jolted, joltedAt, deep, deepAt, frames);
    CHECK(swam);
    CHECK_FALSE(d.swimming());
    CHECK_FALSE(d.busy());
    CHECK(fastest < 3.f);
    CHECK(jolt < 0.004f);
    CHECK(sunk > -0.004f);
    CHECK(open > 0.06f);// the wrists, wide apart
    for (const float n : nearest) CHECK(n < 0.03f);
    d.walk({{0.f, 0.f, 0.f}});// out of the water
    for (int f = 0; f < 60 * 12; ++f) d.update(1.f / 60.f);
    CHECK_FALSE(d.busy());
    CHECK(d.planted(0));
    CHECK(d.planted(1));
    CHECK((d.joint(R::WingLeft + 2) - d.joint(R::WingRight + 2)).length() < 0.03f);// folded again
}

TEST_CASE("It moves alike at any rate of frames, and stays finite") {

    const auto run = [](float dt) {
        Dipper d({}, solid);
        d.water(0.f);
        d.place({0.f, 0.f, 0.f}, {0.f, 0.f, 1.f});
        d.walk({{0.f, 0.f, 0.15f}}).swim({{0.f, -0.12f, 0.45f}, {0.2f, -0.15f, 0.7f}}, false);
        for (float t = 0.f; t < 6.f; t += dt) d.update(dt);
        return d.joint(R::Trunk);
    };
    const Vector3 a = run(1.f / 30.f), b = run(1.f / 144.f);
    CHECK(std::isfinite(a.x + a.y + a.z));
    CHECK((a - b).length() < 0.03f);
    Dipper d;
    d.walk({{0.3f, 0.f, 0.3f}});
    d.update(5.f);// a hitch
    const Vector3 c = d.joint(R::Head);
    CHECK(std::isfinite(c.x + c.y + c.z));
}
