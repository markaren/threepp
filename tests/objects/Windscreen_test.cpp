
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Windscreen.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cmath>

using namespace threepp;

// The simulation is CPU-only: no renderer needed.

namespace {

    // A pane raked 35 degrees back from upright, on a car whose ahead is -z.
    std::shared_ptr<Windscreen> rakedScreen() {
        auto ws        = Windscreen::create();
        const float r  = math::degToRad(35.f);
        const float h  = ws->shape().height;
        ws->place({0, 1.f, -0.6f}, {0, 1.f + h * std::cos(r), -0.6f + h * std::sin(r)}, {1, 0, 0});
        ws->updateMatrixWorld(true);
        return ws;
    }

    // The drawn blade of the pane's only wiper: its length, metres.
    float bladeLength(const Windscreen& ws) {
        for (const auto& c : ws.children) {
            if (c->name != "wiper") continue;
            for (const auto& part : c->children) {
                if (part->name != "blade") continue;
                auto geometry = part->as<Mesh>()->geometry();
                geometry->computeBoundingBox();
                return geometry->boundingBox->max().x - geometry->boundingBox->min().x;
            }
        }
        return 0.f;
    }

    float wiperCount(const Windscreen& ws) {
        float n = 0;
        for (const auto& c : ws.children)
            if (c->name == "wiper") ++n;
        return n;
    }

}// namespace

TEST_CASE("Windscreen: place() sets the frame and the height") {

    auto ws = Windscreen::create();
    ws->place({0, 1, 0}, {0, 1.6f, -0.8f}, {1, 0, 0});
    CHECK(std::abs(ws->shape().height - 1.f) < 1e-5f);
    CHECK(std::abs(ws->position.y - 1.3f) < 1e-5f);
    CHECK(std::abs(ws->position.z + 0.4f) < 1e-5f);
    // +y of the pane runs up the glass, +z toward the seat (+z of the car here).
    ws->updateMatrixWorld(true);
    Vector3 up(0, 1, 0), in(0, 0, 1);
    up.transformDirection(*ws->matrixWorld);
    in.transformDirection(*ws->matrixWorld);
    CHECK(std::abs(up.y - 0.6f) < 1e-4f);
    CHECK(std::abs(up.z + 0.8f) < 1e-4f);
    CHECK(in.z > 0.5f);
}

TEST_CASE("Windscreen: dry weather leaves the glass dry") {

    auto ws        = rakedScreen();
    ws->rain.rate  = 0.f;
    for (int i = 0; i < 120; ++i) ws->step(1.f / 60.f, {0, 0, -20});
    CHECK(ws->drops().empty());
}

TEST_CASE("Windscreen: rain lands, inside the outline") {

    auto ws        = rakedScreen();
    ws->wipers[0].on = false;
    ws->rain.rate  = 4.f;
    for (int i = 0; i < 60; ++i) ws->step(1.f / 60.f, {0, 0, -15});
    REQUIRE(ws->drops().size() > 100);
    for (const auto& d : ws->drops()) {
        CHECK(ws->outline(d.x, d.y) <= 0.f);
        CHECK(d.radius > 0.f);
    }
}

TEST_CASE("Windscreen: the same seed and steps give the same drops") {

    auto run = [] {
        auto ws       = rakedScreen();
        ws->rain.rate = 3.f;
        ws->setSeed(42);
        for (int i = 0; i < 90; ++i) ws->step(1.f / 60.f, {0, 0, -20});
        return ws->drops();
    };
    const auto a = run(), b = run();
    REQUIRE(a.size() == b.size());
    REQUIRE(!a.empty());
    for (std::size_t i = 0; i < a.size(); ++i) {
        CHECK(a[i].x == b[i].x);
        CHECK(a[i].y == b[i].y);
        CHECK(a[i].radius == b[i].radius);
    }
}

TEST_CASE("Windscreen: a wiper stroke clears its arc") {

    auto ws = rakedScreen();
    auto& w = ws->wipers[0];
    w.on    = false;
    ws->rain.rate = 4.f;
    for (int i = 0; i < 120; ++i) ws->step(1.f / 60.f, {0, 0, -10});

    // Drops well inside the blade's reach, away from the stroke's two ends.
    auto inArc = [&](const Windscreen::Drop& d) {
        const float dx = d.x - w.pivot.x, dy = d.y - w.pivot.y;
        const float r  = std::sqrt(dx * dx + dy * dy);
        if (r < w.length - w.bladeLength + 0.02f || r > w.length - 0.02f) return false;
        float a = std::atan2(dy, dx);
        const float lo = std::min(w.parkAngle, w.parkAngle + w.sweep) + 0.15f;
        const float hi = std::max(w.parkAngle, w.parkAngle + w.sweep) - 0.15f;
        return a > lo && a < hi;
    };
    std::size_t before = 0;
    for (const auto& d : ws->drops()) before += inArc(d);
    REQUIRE(before > 20);

    ws->rain.rate = 0.f;
    std::vector<Windscreen::Wiper> wipers = ws->wipers;
    wipers[0].on = true;
    ws->wipers   = wipers;
    // Half a stroke out: the far end.
    const int steps = static_cast<int>(std::ceil(0.5f * w.period * 60.f)) + 1;
    for (int i = 0; i < steps; ++i) ws->step(1.f / 60.f, {0, 0, 0});
    std::size_t after = 0;
    for (const auto& d : ws->drops()) after += inArc(d);
    CHECK(after < before / 10 + 1);
}

TEST_CASE("Windscreen: a drop rests where it is pinned and runs once it is big") {

    auto ws = rakedScreen();
    ws->wipers[0].on = false;
    ws->rain.rate    = 6.f;
    for (int i = 0; i < 600; ++i) ws->step(1.f / 60.f, {0, 0, 0});
    // Standing still in rain, the small drops stay put and the merged big
    // ones run down the glass.
    std::size_t small = 0, smallMoving = 0;
    for (const auto& d : ws->drops()) {
        if (d.radius < 0.5e-3f) {
            ++small;
            smallMoving += d.speed > 0.f;
        }
    }
    REQUIRE(small > 50);
    CHECK(smallMoving == 0);
}

TEST_CASE("Windscreen: builds one mesh per drawn wiper") {

    auto ws = Windscreen::create();
    CHECK(wiperCount(*ws) == 1);
    Windscreen::Wiper second;
    second.drawn = false;
    ws->wipers.push_back(second);
    ws->setShape(ws->shape());
    CHECK(wiperCount(*ws) == 1);
    ws->wipers[1].drawn = true;
    ws->setShape(ws->shape());
    CHECK(wiperCount(*ws) == 2);
}

TEST_CASE("Windscreen: the drawn wipers follow the list, through step() and clear()") {

    const Vector3 ahead(0, 0, -10);

    SECTION("clear() after adding a wiper") {
        auto ws = Windscreen::create();
        ws->wipers.push_back(Windscreen::Wiper{});
        ws->clear();
        ws->step(1.f / 60.f, ahead);
        CHECK(wiperCount(*ws) == 2);
    }

    SECTION("clear() after taking them out") {
        auto ws = Windscreen::create();
        ws->wipers.clear();
        ws->clear();
        CHECK(wiperCount(*ws) == 0);
        ws->step(1.f / 60.f, ahead);
        CHECK(wiperCount(*ws) == 0);
    }

    SECTION("a new size, the same number") {
        auto ws = Windscreen::create();
        CHECK(std::abs(bladeLength(*ws) - ws->wipers[0].bladeLength) < 1e-5f);
        ws->wipers[0].bladeLength = 0.2f;
        ws->step(1.f / 60.f, ahead);
        CHECK(std::abs(bladeLength(*ws) - 0.2f) < 1e-5f);
        ws->wipers[0].bladeLength = 0.3f;
        ws->clear();
        CHECK(std::abs(bladeLength(*ws) - 0.3f) < 1e-5f);
        CHECK(wiperCount(*ws) == 1);
    }

    SECTION("drawn switched off") {
        auto ws = Windscreen::create();
        ws->wipers[0].drawn = false;
        ws->step(1.f / 60.f, ahead);
        CHECK(wiperCount(*ws) == 0);
    }

    SECTION("untouched, the meshes stay the ones they are") {
        auto  ws    = Windscreen::create();
        auto* wiper = ws->children.front();
        ws->step(1.f / 60.f, ahead);
        ws->clear();
        CHECK(ws->children.front() == wiper);
    }
}

TEST_CASE("Windscreen: a clone keeps the settings, the water and one set of wipers") {

    Windscreen::Shape shape;
    shape.width = 1.1f;
    auto ws     = Windscreen::create(shape);
    ws->rain.rate             = 7.f;
    ws->surface.contactAngle  = 100.f;
    ws->maxDrops              = 500;
    ws->dropBlur              = 2.f;
    ws->tint.setRGB(0.2f, 0.3f, 0.4f);
    ws->cabin.setRGB(0.5f, 0.6f, 0.7f);
    ws->wipers[0].period      = 3.f;
    ws->wipers[0].bladeLength = 0.3f;
    auto note  = Group::create();
    note->name = "sticker";
    ws->add(note);
    for (int i = 0; i < 40; ++i) ws->step(1.f / 60.f, {0, 0, -15});
    REQUIRE(!ws->drops().empty());

    const auto copy = ws->clone<Windscreen>();
    REQUIRE(copy != nullptr);
    CHECK(copy->shape().width == 1.1f);
    CHECK(copy->rain.rate == 7.f);
    CHECK(copy->surface.contactAngle == 100.f);
    CHECK(copy->maxDrops == 500);
    CHECK(copy->dropBlur == 2.f);
    CHECK(copy->tint == ws->tint);
    CHECK(copy->cabin == ws->cabin);
    REQUIRE(copy->wipers.size() == 1);
    CHECK(copy->wipers[0].period == 3.f);
    CHECK(wiperCount(*copy) == 1);
    CHECK(std::abs(bladeLength(*copy) - 0.3f) < 1e-5f);
    CHECK(copy->children.size() == 2);// the wiper and the sticker

    // The same water, and the same from here on; the two share no state.
    CHECK(copy->water() == ws->water());
    CHECK(copy->wiperAngle(0) == ws->wiperAngle(0));
    for (int i = 0; i < 20; ++i) {
        ws->step(1.f / 60.f, {0, 0, -15});
        copy->step(1.f / 60.f, {0, 0, -15});
    }
    CHECK(copy->water() == ws->water());
    CHECK(copy->wiperAngle(0) == ws->wiperAngle(0));
    copy->clear();
    CHECK(copy->drops().empty());
    CHECK(!ws->drops().empty());
}
