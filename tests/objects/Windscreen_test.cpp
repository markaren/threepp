
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Windscreen.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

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

TEST_CASE("Windscreen: a splash lies as a film, then breaks up into drops") {

    auto ws          = rakedScreen();
    ws->wipers[0].on = false;
    ws->rain.rate    = 0.f;
    ws->rain.drip    = 0.f;
    CHECK(ws->film().empty());

    ws->splash({0.f, -0.1f}, {0.3f, 0.15f}, {0.f, 1.f}, 0.4f, 0.1f);
    for (int i = 0; i < 9; ++i) ws->step(1.f / 60.f, {0, 0, -20});
    REQUIRE(ws->film().size() == static_cast<std::size_t>(ws->filmColumns()) * ws->filmRows());
    float deepest = 0.f;
    for (float x = -0.4f; x < 0.41f; x += 0.05f)
        for (float y = -0.3f; y < 0.31f; y += 0.05f) deepest = std::max(deepest, ws->filmDepth(x, y));
    CHECK(deepest > 0.2e-3f);
    CHECK(deepest <= Windscreen::kFilmDeepest);

    // It runs off and leaves drops; the film itself ends.
    for (int i = 0; i < 60 * 8; ++i) ws->step(1.f / 60.f, {0, 0, -20});
    CHECK(ws->film().empty());
    CHECK(ws->drops().size() > 50);
}

TEST_CASE("Windscreen: a splash lands the litres it was given, whatever the step") {

    // From a few drops to a bucket. The lumps are drawn by lot: whatever the draw.
    for (const float hz : {30.f, 60.f, 144.f}) {
        for (const float litres : {0.0003f, 0.005f, 0.1f, 0.5f}) {
            float least = 1e9f, most = 0.f;
            for (std::uint32_t seed = 1; seed <= 12; ++seed) {
                auto ws          = rakedScreen();
                ws->wipers[0].on = false;
                ws->rain.rate    = 0.f;
                ws->rain.drip    = 0.f;
                ws->setSeed(seed);
                ws->splash({0.f, 0.f}, {0.12f, 0.08f}, {0.f, 0.f}, litres, 0.15f);
                for (int i = 0; i < static_cast<int>(std::ceil(0.16f * hz)); ++i) ws->step(1.f / hz, {0, 0, 0});
                least = std::min(least, ws->water() / litres);
                most  = std::max(most, ws->water() / litres);
            }
            INFO(hz << " Hz, " << litres << " l: from " << least << " to " << most << " of it on the glass");
            CHECK(least > 0.9f);// a film sheds drops, and those it lies over are lost
            CHECK(most < 1.01f);
        }
    }
    // Far more than the glass carries: what it does, and the rest is gone with the splash.
    for (const float litres : {3000.f, 100000.f}) {
        auto ws       = rakedScreen();
        ws->rain.rate = 0.f;
        ws->rain.drip = 0.f;
        ws->splash({0.f, 0.f}, {0.3f, 0.2f}, {0.f, 0.f}, litres, 0.1f);
        for (int i = 0; i < 6; ++i) ws->step(1.f / 60.f, {0, 0, 0});
        CHECK(ws->water() > 0.5f);
        CHECK(ws->water() < 3.f);
        for (int i = 0; i < 60 * 12; ++i) ws->step(1.f / 60.f, {0, 0, -20});
        CHECK(ws->film().empty());
    }
}

namespace {

    // On a level glass in still air nothing carries the water off.
    std::shared_ptr<Windscreen> levelScreen() {
        auto ws        = Windscreen::create();
        ws->rotation.x = math::PI / 2;// the outer face up
        ws->updateMatrixWorld(true);
        ws->wipers[0].on = false;
        ws->rain.rate    = 0.f;
        ws->rain.drip    = 0.f;
        return ws;
    }

}// namespace

TEST_CASE("Windscreen: a film at rest leaves its water as drops") {

    for (const float litres : {0.0003f, 0.003f, 0.03f}) {
        for (std::uint32_t seed = 1; seed <= 6; ++seed) {
            auto ws = levelScreen();
            ws->setSeed(seed);
            ws->splash({0.f, 0.f}, {0.2f, 0.12f}, {0.f, 0.f}, litres, 0.1f);
            for (int i = 0; i < 60 * 4; ++i) ws->step(1.f / 60.f, {0, 0, 0});
            CHECK(ws->film().empty());
            INFO(litres << " l, seed " << seed << ": " << ws->water() << " l in " << ws->drops().size() << " drops");
            CHECK(ws->water() > 0.8f * litres);
            CHECK(ws->water() < 1.01f * litres);
        }
    }

    // A copy made while it still lies there breaks up into the same drops.
    auto ws = levelScreen();
    ws->splash({0.f, 0.f}, {0.2f, 0.12f}, {0.f, 0.f}, 0.01f, 0.1f);
    for (int i = 0; i < 12; ++i) ws->step(1.f / 60.f, {0, 0, 0});
    REQUIRE(!ws->film().empty());
    const auto copy = ws->clone<Windscreen>();
    for (int i = 0; i < 60 * 4; ++i) {
        ws->step(1.f / 60.f, {0, 0, 0});
        copy->step(1.f / 60.f, {0, 0, 0});
    }
    CHECK(ws->film().empty());
    const auto &a = ws->drops(), &b = copy->drops();
    REQUIRE(a.size() > 20);
    CHECK(std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const Windscreen::Drop& p, const Windscreen::Drop& q) {
        return p.x == q.x && p.y == q.y && p.radius == q.radius;
    }));
}

TEST_CASE("Windscreen: a long pour keeps its pace") {

    // Half a litre a second, for minutes or for days.
    for (const float litres : {50.f, 5000.f, 100000.f}) {
        auto ws = levelScreen();
        ws->splash({0.f, 0.f}, {0.2f, 0.12f}, {0.f, 0.f}, litres, 2.f * litres);
        for (int i = 0; i < 18; ++i) ws->step(1.f / 60.f, {0, 0, 0});
        INFO(litres << " l: " << ws->water() << " l in 0.3 s");
        CHECK(ws->water() > 0.13f);
        CHECK(ws->water() < 0.16f);
    }
}

TEST_CASE("Windscreen: water that is nowhere lands nowhere") {

    const float nan = std::nanf(""), inf = HUGE_VALF;
    auto ws         = rakedScreen();
    ws->rain.rate   = 0.f;
    ws->rain.drip   = 0.f;
    ws->splash({nan, 0.f}, {0.2f, 0.1f}, {0.f, 0.f}, 0.3f, 0.1f);
    ws->splash({0.f, 0.f}, {0.2f, nan}, {0.f, 0.f}, 0.3f, 0.1f);
    ws->splash({0.f, 0.f}, {0.2f, 0.1f}, {inf, 0.f}, 0.3f, 0.1f);
    ws->splash({0.f, 0.f}, {0.2f, 0.1f}, {0.f, 0.f}, nan, 0.1f);
    ws->splash({0.f, 0.f}, {0.2f, 0.1f}, {0.f, 0.f}, inf, 0.1f);
    ws->splash({0.f, 0.f}, {0.2f, 0.1f}, {0.f, 0.f}, 0.3f, nan);
    for (int i = 0; i < 10; ++i) ws->step(1.f / 60.f, {0, 0, 0});
    CHECK(ws->film().empty());

    // The film asked for its depth nowhere, and carried nowhere by the car.
    ws->splash({0.f, 0.f}, {0.2f, 0.1f}, {0.f, 0.f}, 0.3f, 0.05f);
    for (int i = 0; i < 6; ++i) ws->step(1.f / 60.f, {0, 0, 0});
    REQUIRE(!ws->film().empty());
    CHECK(ws->filmDepth(nan, 0.f) == 0.f);
    CHECK(ws->filmDepth(0.f, nan) == 0.f);
    CHECK(std::isfinite(ws->filmDepth(inf, -inf)));
    // A broken frame of the car's: its speed counts as none, its way up takes the water off the glass.
    auto lost = [&] {
        const auto& d = ws->drops();
        return std::count_if(d.begin(), d.end(), [](const Windscreen::Drop& q) { return !std::isfinite(q.x + q.y + q.radius); });
    };
    ws->rain.rate = 40.f;
    for (int i = 0; i < 60; ++i) ws->step(1.f / 60.f, {0, 0, -5});
    const auto drops = ws->drops().size();
    REQUIRE(drops > 100);
    for (int i = 0; i < 3; ++i) ws->step(1.f / 60.f, {0, 0, nan});
    CHECK(ws->drops().size() > drops / 2);
    CHECK(lost() == 0);
    const float level = ws->rotation.x;
    ws->rotation.x    = nan;
    for (int i = 0; i < 3; ++i) ws->step(1.f / 60.f, {0, 0, 0});
    CHECK(lost() == 0);
    ws->rotation.x = level;
    ws->splash({0.f, 0.f}, {0.2f, 0.1f}, {0.f, 0.f}, 0.3f, 0.05f);
    for (int i = 0; i < 6; ++i) ws->step(1.f / 60.f, {0, 0, 0});
    CHECK(!ws->film().empty());
    CHECK(lost() == 0);
}

TEST_CASE("Windscreen: a wiper ploughs the film out of its arc") {

    // The same water twice, once with the wiper at rest: how much of it lies
    // where the blade has just been, a quarter of a period after it set off.
    float reached = 0.f;
    auto behind   = [&](bool wiping) {
        auto ws          = rakedScreen();
        ws->rain.rate    = 0.f;
        ws->rain.drip    = 0.f;
        ws->wipers[0].on = false;
        ws->splash({0.f, 0.f}, {0.45f, 0.25f}, {0.f, 0.f}, 1.5f, 0.1f);
        for (int i = 0; i < 8; ++i) ws->step(1.f / 60.f, {0, 0, 0});
        auto wipers   = ws->wipers;
        wipers[0].on  = wiping;
        ws->wipers    = wipers;
        const auto& w = ws->wipers[0];
        for (int i = 0; i < static_cast<int>(0.25f * w.period * 60.f); ++i) ws->step(1.f / 60.f, {0, 0, 0});
        if (wiping) reached = ws->wiperAngle(0);
        float sum     = 0.f;
        const float r = w.length - 0.5f * w.bladeLength;
        for (float f = 0.5f; f < 0.91f; f += 0.1f) {
            const float t = w.parkAngle + (reached - w.parkAngle) * f;
            sum += ws->filmDepth(w.pivot.x + r * std::cos(t), w.pivot.y + r * std::sin(t));
        }
        return sum;
    };
    const float wiped = behind(true), still = behind(false);
    REQUIRE(still > 0.1e-3f);
    CHECK(wiped < 0.5f * still);
}

TEST_CASE("Windscreen: rain makes no film, the heaviest drips do for a moment") {

    auto ws       = rakedScreen();
    ws->rain.rate = 12.f;
    int  films    = 0;
    auto drive    = [&](int steps) {
        films = 0;
        for (int i = 0; i < steps; ++i) {
            ws->step(1.f / 60.f, {0, 0, -15});
            films += ws->film().empty() ? 0 : 1;
        }
    };
    drive(300);
    CHECK(films == 0);
    CHECK(ws->filmDepth(0.f, 0.f) == 0.f);
    ws->rain.drip     = 20.f;// from trees
    ws->rain.dripSize = 6.5f;
    drive(120);
    CHECK(films > 0);
    ws->rain.drip = 0.f;
    drive(120);
    CHECK(ws->film().empty());
}
