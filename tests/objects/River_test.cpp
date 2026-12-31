// River on the CPU: the flow against its closed forms, and what it does with gates, falls, ways out and stones. The GPU
// solver is held to this one in tests/renderers/VulkanRiver_test.cpp.

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/River.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

using namespace threepp;
using Catch::Approx;

namespace {

    // A straight channel along z from 0 to `length`, `width` m between upright walls around x = 0
    River::Site channel(float width, float length, float cell, const std::function<float(float z)>& bed) {
        River::Site s;
        s.x0 = -0.5f * width - 4.f * cell, s.z0 = -4.f * cell;
        s.width = width + 8.f * cell, s.length = length + 8.f * cell;
        s.cellSize = cell;
        s.bed      = [=](float x, float z) { return std::abs(x) > 0.5f * width || z < 0.f || z > length ? 50.f : bed(z); };
        return s;
    }

    void run(River& r, float seconds) {
        r.settle(seconds);
        r.solve();
    }

    // Water through the line across the channel at z, m^3/s
    float discharge(const River& r, float width, float z, float cell) {
        float q = 0.f;
        for (float x = -0.5f * width + 0.5f * cell; x < 0.5f * width; x += cell) {
            const auto w = r.at(x, z);
            q += cell * w.depth * w.velocity.z;
        }
        return q;
    }

}// namespace

TEST_CASE("River: still water stays still over any bed") {
    River::Site s;
    s.x0 = s.z0 = -2.f;
    s.width = s.length = 4.f;
    s.cellSize = 0.05f;
    s.bed      = [](float x, float z) { return 0.6f * (x * x + z * z) + 0.15f * std::sin(9.f * x) * std::cos(7.f * z) - 0.4f * float(x > 0.3f); };
    s.level    = [](float, float) { return 0.35f; };
    auto        r  = River::create(s);
    r->solve();
    const float v0 = r->volume();
    run(*r, 10.f);
    CHECK(r->volume() == Approx(v0).epsilon(1e-4));
    float fastest = 0.f, off = 0.f;
    for (float z = -1.f; z < 1.f; z += 0.05f) {
        for (float x = -1.f; x < 1.f; x += 0.05f) {
            const auto w = r->at(x, z);
            if (w.depth == 0.f) continue;
            fastest = std::max(fastest, w.velocity.length());
            off     = std::max(off, std::abs(w.level - 0.35f));
        }
    }
    CHECK(fastest < 1e-3f);
    CHECK(off < 1e-3f);
    CHECK(r->at(0.f, 0.f).foam < 1e-3f);
}

TEST_CASE("River: a uniform stream runs as deep as Manning says") {
    constexpr float width = 1.f, length = 30.f, slope = 0.01f, q = 0.3f, n = 0.04f, cell = 0.1f;
    auto            s = channel(width, length, cell, [](float z) { return -slope * z; });
    s.roughness       = [](float, float) { return n; };
    s.freeboard       = 0.6f;
    s.inflows         = {{-0.5f, 0.f, 0.5f, 0.5f, q * width}};
    s.outflows        = {{-0.5f, 29.f, 0.5f, 30.f, -slope * 29.5f + 0.20f}};
    auto r            = River::create(s);
    run(*r, 90.f);
    const float normal = std::pow(q * n / std::sqrt(slope), 0.6f);
    CHECK(r->at(0.f, 12.f).depth == Approx(normal).epsilon(0.03));
    CHECK(r->at(0.f, 12.f).velocity.z == Approx(q / normal).epsilon(0.03));
    // what comes in passes every line on the way down
    CHECK(discharge(*r, width, 6.05f, cell) == Approx(q).epsilon(0.01));
    CHECK(discharge(*r, width, 20.05f, cell) == Approx(q).epsilon(0.01));
}

TEST_CASE("River: a dam that is gone empties as Ritter says") {
    constexpr float cell = 0.05f, h0 = 1.f;
    auto            s    = channel(0.4f, 24.f, cell, [](float) { return 0.f; });
    s.roughness          = [](float, float) { return 0.f; };
    s.level              = [](float, float z) { return z < 12.f ? h0 : -1.f; };
    s.freeboard          = 1.f;
    auto r               = River::create(s);
    run(*r, 1.5f);
    const float c0 = std::sqrt(9.81f * h0), t = 1.5f;
    CHECK(r->volume() == Approx(0.4f * 12.f * h0).epsilon(2e-3));
    for (const float z : {9.f, 11.f, 12.f, 13.f, 14.f}) {// its thin front runs on to 21
        const float xi = (z - 12.f) / t;
        CHECK(r->at(0.f, z).depth == Approx((2.f * c0 - xi) * (2.f * c0 - xi) / (9.f * 9.81f)).margin(0.03));
        CHECK(r->at(0.f, z).velocity.z == Approx(2.f / 3.f * (c0 + xi)).margin(0.15));
    }
}

TEST_CASE("River: a bore runs into standing water as fast as Stoker says") {
    constexpr float cell = 0.05f, hl = 1.f, hr = 0.2f, g = 9.81f;
    auto            s    = channel(0.4f, 24.f, cell, [](float) { return 0.f; });
    s.roughness          = [](float, float) { return 0.f; };
    s.level              = [](float, float z) { return z < 10.f ? hl : hr; };
    auto r               = River::create(s);
    run(*r, 2.f);
    // The bore's speed is the one whose water behind it moves on with what the falling side sends
    float lo = std::sqrt(g * hr), hi = 10.f, u = 0.f, h = 0.f;
    for (int i = 0; i < 40; ++i) {
        const float b = 0.5f * (lo + hi), e = std::sqrt(1.f + 8.f * b * b / (g * hr));
        h = 0.5f * hr * (e - 1.f);
        u = b * (1.f - hr / h);
        (u + 2.f * std::sqrt(g * h) > 2.f * std::sqrt(g * hl) ? hi : lo) = b;
    }
    const float front = 10.f + 2.f * hi;
    CHECK(r->at(0.f, front - 1.f).depth == Approx(h).epsilon(0.03));
    CHECK(r->at(0.f, front - 1.f).velocity.z == Approx(u).epsilon(0.04));
    CHECK(r->at(0.f, front - 0.3f).depth > 0.5f * (h + hr));
    CHECK(r->at(0.f, front + 0.3f).depth < 0.5f * (h + hr));
}

TEST_CASE("River: a jet that falls into a deep pool does not set all of it running") {
    constexpr float cell = 0.1f, flow = 0.9f;
    auto            s    = channel(5.f, 20.f, cell, [](float z) { return z < 4.f ? 1.5f - 0.03f * z : z < 7.f ? 0.2f - 0.15f * (z - 4.f) : z < 10.f ? -0.25f - 0.45f * (z - 7.f) : -1.6f; });
    s.level              = [](float, float z) { return z < 4.f ? -9.f : 0.f; };
    s.inflows            = {{-0.8f, 0.f, 0.8f, 0.5f, flow}};
    s.outflows           = {{-2.5f, 19.f, 2.5f, 20.f, 0.f}};
    auto r               = River::create(s);
    run(*r, 60.f);
    for (int i = 0; i < 60; ++i) r->step(1.f / 60.f), r->solve();
    float fastest = 0.f, off = 0.f;
    for (float z = 13.f; z < 18.5f; z += cell) {
        for (float x = -2.4f; x < 2.45f; x += cell) {
            const auto w = r->at(x, z);
            fastest      = std::max(fastest, w.velocity.length());
            off          = std::max(off, std::abs(w.level));
        }
    }
    // 1.6 m deep and 5 m wide, it needs 0.11 m/s to pass on what comes in
    CHECK(fastest < 0.9f);
    CHECK(off < 0.08f);
    CHECK(discharge(*r, 5.f, 18.f, cell) == Approx(flow).epsilon(0.15));
}

TEST_CASE("River: a gate holds the water, and lets through more the wider it stands") {
    auto s     = channel(1.f, 10.f, 0.1f, [](float) { return 0.f; });
    s.level    = [](float, float z) { return z < 5.f ? 0.8f : -1.f; };
    s.gates    = {{-0.5f, 5.f, 0.5f, 5.f, 0.f}};
    s.outflows = {{-0.5f, 9.f, 0.5f, 10.f, 0.05f}};
    auto r     = River::create(s);
    run(*r, 5.f);
    CHECK(r->volume() == Approx(4.f).epsilon(1e-3));
    CHECK(r->gateFlow(0) == 0.f);
    CHECK(r->at(0.f, 7.f).depth == 0.f);
    r->setGate(0, 0.05f);
    run(*r, 1.f);
    const float narrow = r->gateFlow(0);
    CHECK(narrow > 0.05f);
    CHECK(narrow < 0.05f * std::sqrt(2.f * 9.81f * 0.8f) * 1.05f);
    r->setGate(0, 0.1f);
    run(*r, 1.f);
    CHECK(r->gateFlow(0) > 1.6f * narrow);
    r->setGate(0, 0.f);
    run(*r, 1.f);
    CHECK(r->gateFlow(0) == 0.f);
    CHECK(r->at(0.f, 2.f).level < 0.75f);
    CHECK(r->at(0.f, 7.f).depth > 0.03f);
}

TEST_CASE("River: water leaves a ledge along a parabola") {
    constexpr float drop = 1.2f, lip = 5.f;
    auto s     = channel(1.f, 12.f, 0.1f, [](float z) { return z < lip ? 0.f : -drop; });
    s.level    = [](float, float z) { return z < lip ? -1.f : -drop + 0.3f; };
    s.inflows  = {{-0.5f, 0.f, 0.5f, 0.5f, 0.35f}};
    s.outflows = {{-0.5f, 11.f, 0.5f, 12.f, -drop + 0.3f}};
    auto r     = River::create(s);
    run(*r, 30.f);
    const auto& landings = r->landings();
    REQUIRE(!landings.empty());
    const auto  over = r->at(0.f, lip - 0.1f);
    const float fall = over.level - (r->at(0.f, 7.f).level);
    const float out  = over.velocity.z * std::sqrt(2.f * fall / 9.81f);
    float       flow = 0.f;
    for (const auto& l : landings) {
        CHECK(l.position.z - lip == Approx(out).margin(0.2));
        CHECK(l.velocity.y < -3.f);
        flow += 0.1f * l.flow;
    }
    CHECK(flow == Approx(0.35f).epsilon(0.15));
    // and the surface that is drawn stands out from the ledge, between the lip and the pool
    const auto& p = r->geometry()->getAttribute<float>("position");
    float       halfway = -1e9f;
    for (int v = 0; v < p->count(); ++v) {
        if (std::abs(p->getX(v)) < 0.1f && std::abs(p->getZ(v) - (lip + 0.6f * out)) < 0.06f) halfway = std::max(halfway, p->getY(v));
    }
    CHECK(halfway > -drop + 0.6f);
    CHECK(halfway < over.level);
}

TEST_CASE("River: water that flies past a step lands once") {
    // The first step is so narrow that the water clears it
    constexpr float lip = 5.f;
    auto s     = channel(1.f, 12.f, 0.1f, [](float z) { return z < lip ? 0.f : (z < lip + 0.2f ? -0.5f : -1.4f); });
    s.level    = [](float, float z) { return z < lip + 0.2f ? -1.f : -1.1f; };
    s.inflows  = {{-0.5f, 0.f, 0.5f, 0.5f, 0.35f}};
    s.outflows = {{-0.5f, 11.f, 0.5f, 12.f, -1.1f}};
    auto r     = River::create(s);
    run(*r, 30.f);
    float flow = 0.f;
    for (const auto& l : r->landings()) {
        CHECK(l.position.y < -1.f);
        flow += 0.1f * l.flow;
    }
    CHECK(flow == Approx(0.35f).epsilon(0.15));
}

TEST_CASE("River: it goes round what stands in it, and nowhere it cannot get to") {
    auto s      = channel(3.f, 10.f, 0.1f, [](float z) { return -0.01f * z; });
    s.inflows   = {{-1.5f, 0.f, 1.5f, 0.5f, 0.6f}};
    s.outflows  = {{-1.5f, 9.f, 1.5f, 10.f, 0.1f}};
    auto stone  = Mesh::create(BoxGeometry::create(0.8f, 1.f, 0.8f), MeshStandardMaterial::create());
    stone->position.set(0.f, 0.f, 5.f);
    s.obstacles = {stone.get()};
    s.freeboard = 0.3f;
    auto r      = River::create(s);
    run(*r, 30.f);
    CHECK(r->at(0.f, 5.f).depth == 0.f);
    CHECK(r->at(0.f, 5.f).level == Approx(0.5f));
    CHECK(r->at(1.f, 5.f).depth > 0.05f);
    CHECK(r->at(1.f, 5.f).velocity.z > 1.2f * r->at(1.f, 2.f).velocity.z);
    CHECK(r->at(0.f, 4.5f).level > r->at(0.f, 5.6f).level);// it piles up in front of it
    CHECK(r->cellCount() < 30u * 100u);
    CHECK(r->cellCount() > 25u * 90u);

    // The same stone among those of a stand, which draws it in its far form for now: the water meets the near one.
    const auto rock = MeshStandardMaterial::create();
    const auto many = vegetation::makeStand({{stone->geometry(), nullptr, rock, nullptr, 0.f}, {BoxGeometry::create(3.f, 9.f, 3.f), nullptr, rock, nullptr, 20.f}},
                                            {Matrix4().makeTranslation(0.f, 0.f, 5.f), Matrix4().makeTranslation(0.f, 0.f, 500.f)});
    s.obstacles = {many.get()};
    CHECK(River::create(s)->cellCount() == r->cellCount());
}

TEST_CASE("River: water all over its site stops where the surface can still look at the cells beside it") {
    River::Site s;
    s.width = s.length = 3.2f;
    s.cellSize = 0.1f;
    s.bed      = [](float, float) { return 0.f; };
    s.level    = [](float, float) { return 0.5f; };
    const auto r = River::create(s);
    CHECK(r->cellCount() == 28u * 27u);
    CHECK(r->at(1.65f, 2.85f).depth == Approx(0.5f));
    CHECK(r->at(1.65f, 2.95f).depth == 0.f);// the next row's velocities are the last there are
    run(*r, 0.5f);
}

TEST_CASE("River: reset, and sites that are none") {
    auto s    = channel(1.f, 4.f, 0.1f, [](float) { return 0.f; });
    s.level   = [](float, float) { return 0.2f; };
    s.inflows = {{-0.5f, 0.f, 0.5f, 0.5f, 0.1f}};
    auto r    = River::create(s);
    r->solve();
    const float v0 = r->volume();
    run(*r, 2.f);
    CHECK(r->volume() == Approx(v0 + 0.2f).epsilon(1e-3));
    r->reset();
    r->solve();
    CHECK(r->volume() == Approx(v0));
    r->setInflow(0, 0.f);
    run(*r, 2.f);
    CHECK(r->volume() == Approx(v0));

    CHECK_THROWS_AS(River::create(River::Site{}), std::invalid_argument);
    s.level   = nullptr;
    s.inflows = {};
    CHECK_THROWS_AS(River::create(s), std::invalid_argument);
}
