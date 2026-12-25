// The reach truck: that its parts go where its pose says, and that its pilot finds the way to a warehouse's
// places. No renderer, and no physics: a truck here does just what it is told.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/vehicle/ReachTruck.hpp"
#include "threepp/extras/vehicle/ReachTruckPilot.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/math/MathUtils.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinAbs;
using industrial::Warehouse;
using vehicle::ReachTruck;
using vehicle::ReachTruckPilot;

namespace {

    constexpr float kFrame = 1.f / 60.f;

    Box3 boxOf(ReachTruck& truck, const std::string& part) {

        auto* node = truck.getObjectByName(part);
        REQUIRE(node);
        truck.updateMatrixWorld(true);
        Box3 b;
        b.setFromObject(*node, true);
        return b;
    }

    Warehouse::Params few() {

        Warehouse::Params p;
        p.length = 18.f;
        p.width = 30.f;
        p.docks = 2;
        p.stagingFill = 0.f;
        return p;
    }

    // Pallets that are where they are put, and a truck that goes just as its wheels do.
    struct Hall {

        std::shared_ptr<Warehouse> warehouse;
        std::vector<Vector3> pallets;// of the locations and the staged ones, in the warehouse's frame
        int held = -1;
        ReachTruckPilot pilot;
        ReachTruckPilot::State truck;
        ReachTruck::Controls input;

        explicit Hall(const Warehouse::Params& params = few(), float turned = 0.f): warehouse(Warehouse::create(params)), pilot(*warehouse) {

            warehouse->position.set(3.f * turned, 0.f, -2.f * turned);
            warehouse->rotation.y = turned;
            warehouse->updateMatrixWorld(true);
            const auto& places = warehouse->racks().places();
            for (const auto& l : warehouse->locations()) {
                if (places[static_cast<std::size_t>(l.place)].occupied) pallets.push_back(l.position);
            }
            const auto& lane = warehouse->lanes().front();
            const auto &a = warehouse->nodes()[static_cast<std::size_t>(lane.from)], &b = warehouse->nodes()[static_cast<std::size_t>(lane.to)];
            truck.position = world({a.x, 0.f, a.y});
            truck.heading = std::atan2(b.x - a.x, b.y - a.y) + turned;
            pilot.eyes.pallet = [this](const Vector3& place) -> std::optional<Matrix4> {
                for (std::size_t i = 0; i < pallets.size(); ++i) {
                    const auto p = at(i);
                    if (p.distanceTo(place) > 0.3f) continue;
                    Matrix4 m;
                    m.makeRotationY(warehouse->rotation.y);// its length across the aisles
                    m.setPosition(p);
                    return m;
                }
                return std::nullopt;
            };
        }

        [[nodiscard]] Vector3 world(Vector3 p) const { return p.applyMatrix4(*warehouse->matrixWorld); }
        [[nodiscard]] Vector3 onForks() const {
            const Vector3 v(truck.pose.shift, truck.pose.lift + ReachTruck::forkLow - 0.10f, ReachTruck::forkFace + truck.pose.reach + 0.62f);
            return truck.position + Vector3(v).applyAxisAngle({0.f, 1.f, 0.f}, truck.heading);
        }
        [[nodiscard]] Vector3 at(std::size_t i) const { return static_cast<int>(i) == held ? onForks() : world(pallets[i]); }

        [[nodiscard]] bool stands(const Vector3& place) const {
            return std::any_of(pallets.begin(), pallets.end(), [&](const auto& p) { return p.distanceTo(place) < 0.03f; });
        }
        [[nodiscard]] const Warehouse::Location& any(bool taken, std::size_t from = 0) const {
            const auto& all = warehouse->locations();
            for (std::size_t i = 0; i < all.size(); ++i) {
                const auto& l = all[(from + i) % all.size()];
                if (warehouse->racks().places()[static_cast<std::size_t>(l.place)].occupied == taken) return l;
            }
            throw std::runtime_error("there is none");
        }

        void step() {

            using T = ReachTruck;
            input = pilot.step(truck, kFrame);
            const auto to = [](float& is, float want, float most) { is += std::clamp(want - is, -most * kFrame, most * kFrame); };
            to(truck.speed, input.speed, 1.5f);
            to(truck.pose.steer, input.steer, 1.8f);
            const float lift = truck.pose.lift;
            to(truck.pose.reach, input.reach, 0.24f);
            to(truck.pose.lift, input.lift, 0.5f);
            to(truck.pose.shift, input.shift, 0.06f);
            to(truck.pose.tilt, input.tilt, 0.05f);
            const float spin = -truck.speed * std::sin(truck.pose.steer) / T::wheelbase;
            const float ahead = truck.speed * std::cos(truck.pose.steer) + spin * T::driveAside;
            truck.heading += spin * kFrame;
            truck.position += Vector3(std::sin(truck.heading), 0.f, std::cos(truck.heading)) * (ahead * kFrame);

            // The forks take a pallet as they come up under it, and leave it where it stands on something again.
            if (held < 0 && truck.pose.lift > lift) {
                for (std::size_t i = 0; i < pallets.size(); ++i) {
                    const auto p = world(pallets[i]), f = onForks();
                    if (std::hypot(p.x - f.x, p.z - f.z) < 0.05f && f.y >= p.y && f.y - p.y < 0.03f) held = static_cast<int>(i);
                }
            } else if (held >= 0 && truck.pose.lift < lift) {
                Matrix4 back;
                back.copy(*warehouse->matrixWorld).invert();
                const auto p = onForks().applyMatrix4(back);
                for (const auto& l : warehouse->locations()) {
                    if (std::hypot(l.position.x - p.x, l.position.z - p.z) < 0.05f && p.y <= l.position.y && l.position.y - p.y < 0.03f) {
                        pallets[static_cast<std::size_t>(held)].set(p.x, l.position.y, p.z);
                        held = -1;
                        break;
                    }
                }
            }
        }
        float run(float most = 300.f) {
            float t = 0.f;
            for (; pilot.busy() && t < most; t += kFrame) step();
            return t;
        }
    };

}// namespace

TEST_CASE("The truck's forks go where its pose says, and its mast goes up with them") {

    const auto truck = ReachTruck::create();
    const auto low = boxOf(*truck, "forks");
    CHECK_THAT(low.max().z, WithinAbs(ReachTruck::forkFace + ReachTruck::forkLength, 0.02));
    CHECK(low.min().y > 0.01f);

    const float lift = GENERATE(0.5f, 2.f, 3.4f, 5.1f, 7.5f);
    ReachTruck::Pose pose;
    pose.lift = lift;
    pose.reach = 0.5f;
    pose.shift = -0.05f;
    truck->pose(pose);
    const auto high = boxOf(*truck, "forks");
    CHECK_THAT(high.min().y - low.min().y, WithinAbs(lift, 1e-3));
    CHECK_THAT(high.max().z - low.max().z, WithinAbs(0.5, 1e-3));
    CHECK_THAT(high.max().x - low.max().x, WithinAbs(-0.05, 1e-3));

    // Its highest part is as high as it says, and no stage has left the one it runs in.
    Box3 all;
    truck->updateMatrixWorld(true);
    all.setFromObject(*truck, true);
    CHECK_THAT(all.max().y, WithinAbs(truck->mastHeight(lift), 2e-3));
    CHECK(truck->mastHeight(lift) >= truck->mastHeight());
    const auto s = truck->stages(lift);
    CHECK_THAT(s.inner + s.carriage, WithinAbs(lift, 1e-3));
    CHECK(s.middle <= s.inner);
}

TEST_CASE("A pose beyond what the truck can do stops at its ends") {

    const auto truck = ReachTruck::create();
    ReachTruck::Pose pose;
    pose.lift = 100.f;
    pose.reach = -1.f;
    pose.shift = 1.f;
    pose.tilt = -1.f;
    truck->pose(pose);
    CHECK(truck->pose().lift == truck->params().lift);
    CHECK(truck->pose().reach == 0.f);
    CHECK(truck->pose().shift == ReachTruck::sideshift);
    CHECK(truck->pose().tilt == -ReachTruck::tiltForward);
}

TEST_CASE("The boxes that stand in for the truck hold what is drawn of it") {

    const auto truck = ReachTruck::create();
    truck->updateMatrixWorld(true);
    Box3 drawn, boxes;
    drawn.setFromObject(*truck, true);
    const auto c = truck->colliders();
    for (const auto* part : {&c.body, &c.mast, &c.middle, &c.inner, &c.carriage, &c.forks}) {
        CHECK_FALSE(part->empty());
        for (const auto& b : *part) {
            boxes.expandByPoint(b.center - b.size * 0.5f);
            boxes.expandByPoint(b.center + b.size * 0.5f);
        }
    }
    CHECK_THAT(boxes.min().x, WithinAbs(drawn.min().x, 0.04));
    CHECK_THAT(boxes.max().x, WithinAbs(drawn.max().x, 0.04));
    CHECK_THAT(boxes.min().z, WithinAbs(drawn.min().z, 0.04));
    CHECK_THAT(boxes.max().z, WithinAbs(drawn.max().z, 0.04));
    CHECK_THAT(boxes.max().y, WithinAbs(drawn.max().y, 0.15));// the lamp on its roof
}

TEST_CASE("The pilot takes a pallet from one place to another, wherever the warehouse stands") {

    Hall hall(few(), GENERATE(0.f, 0.8f));
    const auto from = hall.any(true, 40), to = hall.any(false, 100);
    REQUIRE(hall.pilot.fetch(from.code));
    REQUIRE(hall.pilot.store(to.code));
    CHECK(hall.pilot.busy());
    CHECK(hall.run() < 200.f);
    CHECK(hall.pilot.problem() == "");
    CHECK_FALSE(hall.stands(from.position));
    CHECK(hall.stands(to.position));
    CHECK(hall.held < 0);
    CHECK(std::abs(hall.truck.speed) < 0.05f);
}

TEST_CASE("The pilot drives on the lanes, with its forks ahead into an aisle and behind out of it") {

    Hall hall;
    const auto from = hall.any(true, 30);
    hall.pilot.fetch(from.code);
    const auto& lanes = hall.warehouse->lanes();
    const auto& nodes = hall.warehouse->nodes();
    float off = 0.f, most = 0.f;
    while (hall.pilot.busy()) {
        hall.step();
        const Vector2 p(hall.truck.position.x, hall.truck.position.z);
        float nearest = 100.f;
        for (const auto& l : lanes) {
            const auto &a = nodes[static_cast<std::size_t>(l.from)], &b = nodes[static_cast<std::size_t>(l.to)];
            const Vector2 way = b - a;
            const float t = std::clamp(((p.x - a.x) * way.x + (p.y - a.y) * way.y) / (way.x * way.x + way.y * way.y), 0.f, 1.f);
            nearest = std::min(nearest, p.distanceTo(a + way * t));
        }
        if (hall.pilot.doing() == "driving") off = std::max(off, nearest);
        most = std::max(most, std::abs(hall.truck.speed));
    }
    CHECK(hall.pilot.problem() == "");
    CHECK(off < 0.75f);
    CHECK(most > 1.5f);
    CHECK(most < ReachTruck::topSpeed + 0.8f);// the drive wheel goes further round a bend than the truck
}

TEST_CASE("The pilot says why it cannot do something, and goes on with the next order") {

    Hall hall;
    CHECK_FALSE(hall.pilot.fetch("99-99-9-9"));
    CHECK_FALSE(hall.pilot.storeStaged(100000));
    CHECK_FALSE(hall.pilot.busy());

    const auto empty = hall.any(false, 20);
    hall.pilot.fetch(empty.code);
    hall.pilot.store(hall.any(false, 60).code);
    hall.run();
    CHECK_FALSE(hall.pilot.busy());
    CHECK(hall.pilot.problem() == "there is no pallet at " + empty.code);

    const auto from = hall.any(true, 20);
    hall.pilot.fetch(from.code);
    hall.run();
    CHECK(hall.pilot.problem() == "");
    CHECK(hall.held >= 0);

    // On its way it stops at once when it is told to.
    hall.pilot.go(hall.warehouse->docks().front().stand);
    for (int i = 0; i < 300; ++i) hall.step();
    CHECK_FALSE(hall.pilot.way().empty());
    hall.pilot.stop();
    CHECK_FALSE(hall.pilot.busy());
    for (int i = 0; i < 180; ++i) hall.step();
    CHECK(hall.truck.speed == 0.f);
}

TEST_CASE("The pilot goes on from wherever it was stopped") {

    Hall hall;
    const auto& all = hall.warehouse->locations();
    std::size_t pallet = 0;
    // Stopped at another moment of the work each time, so that all of it comes to be cut off somewhere.
    for (int job = 0; job < 16; ++job) {
        pallet = (pallet + 37) % hall.pallets.size();
        const auto from = std::find_if(all.begin(), all.end(), [&](const auto& l) { return l.position.distanceTo(hall.pallets[pallet]) < 0.03f; });
        REQUIRE(from != all.end());
        std::size_t k = (static_cast<std::size_t>(job) * 53 + 11) % all.size();
        while (hall.stands(all[k].position)) k = (k + 1) % all.size();
        const auto& to = all[k];
        INFO("job " << job << ": " << from->code << " to " << to.code);

        hall.pilot.fetch(from->code);
        hall.pilot.store(to.code);
        float out = 0.f;// its mast, while it turns or drives: in a rack
        const auto on = [&](float most) {
            float t = 0.f;
            for (; t < most && hall.pilot.busy(); t += kFrame) {
                hall.step();
                REQUIRE((std::isfinite(hall.input.speed) && std::isfinite(hall.input.steer)));
                if (hall.pilot.doing() == "turning" || hall.pilot.doing() == "driving") out = std::max(out, hall.truck.pose.reach);
            }
            return t;
        };
        for (const float after : {4.f + 6.1f * static_cast<float>(job), 9.f}) {
            on(after);
            if (!hall.pilot.busy()) break;
            hall.pilot.stop();
            const auto was = hall.truck.pose;
            for (int i = 0; i < 90; ++i) hall.step();
            CHECK(hall.truck.speed == 0.f);
            CHECK_THAT(hall.truck.pose.lift, WithinAbs(was.lift, 0.01));
            CHECK_THAT(hall.truck.pose.reach, WithinAbs(was.reach, 0.01));
            if (hall.held < 0) {
                const auto now = std::find_if(all.begin(), all.end(), [&](const auto& l) { return l.position.distanceTo(hall.pallets[pallet]) < 0.03f; });
                REQUIRE(now != all.end());
                hall.pilot.fetch(now->code);
            }
            hall.pilot.store(to.code);
        }
        CHECK(on(300.f) < 299.f);
        CHECK(out < 0.02f);
        CHECK(hall.pilot.problem() == "");
        CHECK(hall.stands(to.position));
        CHECK(hall.held < 0);
    }
}

TEST_CASE("The pilot changes to the other side of an aisle without leaving the lanes") {

    Hall hall;
    const auto& all = hall.warehouse->locations();
    const auto& nodes = hall.warehouse->nodes();
    float low = 100.f, high = -100.f;
    for (const auto& l : hall.warehouse->lanes()) {
        if (l.way != Warehouse::Way::Aisle) continue;
        for (const int n : {l.from, l.to}) {
            low = std::min(low, nodes[static_cast<std::size_t>(n)].y);
            high = std::max(high, nodes[static_cast<std::size_t>(n)].y);
        }
    }
    for (const auto& a : all) {
        if (a.aisle != 2 || a.level != 1) continue;
        // the place across from it
        const auto b = std::find_if(all.begin(), all.end(), [&](const auto& l) {
            return l.aisle == a.aisle && l.level == a.level && std::abs(l.position.z - a.position.z) < 0.1f && std::abs(l.position.x - a.position.x) > 1.f;
        });
        REQUIRE(b != all.end());
        hall.pallets = {b->position};
        hall.held = -1;
        hall.truck = {};
        const Vector2 at = a.stand + Vector2(std::sin(a.heading), std::cos(a.heading)) * 0.4f;
        hall.truck.position = {at.x, 0.f, at.y};
        hall.truck.heading = a.heading;
        INFO(a.code << " to " << b->code);
        hall.pilot.fetch(b->code);
        while (hall.pilot.busy()) {
            hall.step();
            if (hall.truck.position.z < low - 0.05f || hall.truck.position.z > high + 0.05f) break;
        }
        CHECK(hall.truck.position.z > low - 0.05f);
        CHECK(hall.truck.position.z < high + 0.05f);
        CHECK(hall.pilot.problem() == "");
        CHECK(hall.held == 0);
        hall.pilot.stop();
    }
}

TEST_CASE("The pilot brakes before it does what it is told next") {

    Hall hall;
    const auto from = hall.any(true, 40), to = hall.any(false, 100);
    hall.pilot.fetch(from.code);
    hall.run();
    REQUIRE(hall.held >= 0);
    hall.pilot.store(to.code);
    int times = 0;
    for (int i = 0; hall.pilot.busy() && i < 20000; ++i) {
        hall.step();
        // the same again while it drives fast
        if (times < 2 && std::abs(hall.truck.speed) > 1.8f && i % 100 == 0) {
            hall.pilot.stop();
            hall.input = hall.pilot.step(hall.truck, 0.f);
            hall.pilot.store(to.code);
            ++times;
        }
        if (hall.pilot.doing() == "turning") REQUIRE(std::abs(hall.truck.speed * std::cos(hall.truck.pose.steer)) < 0.7f);
        if (hall.pilot.doing() == "turning" && times > 0) {
            const auto was = hall.truck.position;
            const float faced = hall.truck.heading;
            hall.step();
            const float by = std::abs(hall.truck.heading - faced);
            CHECK(hall.truck.position.distanceTo(was) < 0.004f + 0.3f * by);// about its axle, and not along with it
        }
    }
    CHECK(times == 2);
    CHECK(hall.pilot.problem() == "");
    CHECK(hall.stands(to.position));
}

TEST_CASE("The pilot goes on from where somebody else has driven the truck") {

    Hall hall;
    const float x = 0.f;// of the aisle in the middle

    SECTION("at the side of an aisle, and askew") {
        for (const float side : {0.3f, 0.5f, 0.6f, 0.7f, -0.7f}) {
            for (const float heading : {-0.03f, 0.03f, math::PI - 0.03f}) {
                INFO("side " << side << ", heading " << heading);
                hall.truck = {};
                hall.truck.position = {x + side, 0.f, 4.5f};
                hall.truck.heading = heading;
                hall.pilot.go({x, 8.f});
                float back = 4.5f, out = 0.f;
                while (hall.pilot.busy()) {
                    hall.step();
                    back = std::min(back, hall.truck.position.z);
                    // the corners of its tail, which swings out the other way
                    for (const auto& [left, ahead] : {std::pair{0.40f, -ReachTruck::rear}, std::pair{0.5f * ReachTruck::width, 0.235f - ReachTruck::rear}}) {
                        for (const float l : {left, -left}) out = std::max(out, std::abs(hall.truck.position.x + l * std::cos(hall.truck.heading) + ahead * std::sin(hall.truck.heading) - x));
                    }
                }
                CHECK(hall.pilot.problem() == "");
                CHECK(hall.truck.position.distanceTo({x, 0.f, 8.f}) < 0.05f);
                CHECK(back > 1.2f);
                CHECK(out < 1.42f);// the racks stand 1.4 m to its sides
            }
        }
    }
    SECTION("at the side of an aisle, where it cannot turn round") {
        for (const float side : {0.4f, -0.4f}) {
            for (const float heading : {0.01f, -0.01f}) {
                hall.truck = {};
                hall.truck.position = {x + side, 0.f, 4.f};
                hall.truck.heading = heading;
                hall.pilot.go({x + 5.67f, 11.15f});
                float turned = 0.f;
                while (hall.pilot.busy()) {
                    hall.step();
                    if (hall.truck.position.z < 9.f) turned = std::max(turned, std::abs(hall.truck.heading));
                }
                CHECK(hall.pilot.problem() == "");
                CHECK(turned < 0.6f);
            }
        }
    }
    SECTION("with its mast up and out") {
        const auto& to = *hall.warehouse->find(hall.any(false, 60).code);
        const Vector2 at = to.stand + Vector2(std::sin(to.heading), std::cos(to.heading)) * 0.4f;
        hall.truck.position = {at.x, 0.f, at.y};
        hall.truck.heading = to.heading;
        hall.pilot.stop();
        hall.step();
        hall.truck.pose.lift = 1.76f;
        hall.truck.pose.reach = 0.6f;
        hall.pilot.go({x, 8.f});
        while (hall.pilot.busy()) {
            hall.step();
            if (hall.truck.pose.reach > 0.02f) REQUIRE_THAT(hall.truck.pose.lift, WithinAbs(1.76, 0.02));
        }
        CHECK(hall.pilot.problem() == "");
    }
    SECTION("with its forks part of the way in a pallet, and raised in there") {
        const auto from = hall.any(true, 60);
        hall.pilot.fetch(from.code);
        while (hall.pilot.busy() && !(hall.pilot.doing() == "taking the pallet" && hall.truck.pose.reach > 0.15f)) hall.step();
        REQUIRE(hall.pilot.busy());
        hall.pilot.stop();
        hall.step();
        hall.truck.pose.lift += 0.05f;
        hall.pilot.go({x, 8.f});
        const float in = hall.truck.pose.reach;
        while (hall.pilot.busy()) {
            hall.step();
            // down again before they go out
            if (hall.truck.pose.reach < in - 0.01f && hall.pilot.doing() == "coming out") REQUIRE_THAT(hall.truck.pose.lift, WithinAbs(from.position.y + 0.016, 0.012));
        }
        CHECK(hall.pilot.problem() == "");
        CHECK(hall.held < 0);
    }
    SECTION("askew before a rack") {
        // Its tail is as good as in the rack behind it, so that it can turn from there but not go back.
        hall.truck.position = {x - 0.45f, 0.f, 4.7f};
        hall.truck.heading = -2.11f;
        hall.pilot.go({x, 8.f});
        float gone = 0.f;
        while (hall.pilot.busy()) {
            hall.step();
            if (hall.pilot.doing() != "driving") gone = std::max(gone, hall.truck.position.distanceTo({x - 0.45f, 0.f, 4.7f}));
            if (hall.pilot.doing() == "driving") break;
        }
        CHECK(gone < 0.03f);
        hall.run();
        CHECK(hall.pilot.problem() == "");
    }
    SECTION("where a pallet stands behind it") {
        hall.truck.position = {2.2f, 0.f, -6.5f};
        hall.truck.heading = math::PI;
        hall.pilot.eyes.free = [](const Matrix4& at, const Vector3&) { return at[14] < -4.5f; };
        hall.pilot.go({x, 8.f});
        hall.run();
        CHECK(hall.pilot.problem() == "there is no room to come out");
    }
}

TEST_CASE("The pilot finds its way from anywhere on the floor by the docks") {

    // From some of it, two corners lie so close by one another that there is nothing between them.
    Hall hall;
    for (const float x : {2.2f, 1.8f, 3.3f, -2.4f, -7.4f}) {
        for (const float heading : {0.75f, -0.75f, 2.4f}) {
            hall.truck = {};
            hall.truck.position = {x, 0.f, -4.4f};
            hall.truck.heading = heading;
            INFO("from " << x << ", heading " << heading);
            hall.pilot.go({0.f, 5.f});
            while (hall.pilot.busy()) {
                hall.step();
                REQUIRE((std::isfinite(hall.input.speed) && std::isfinite(hall.input.steer)));
            }
            CHECK(hall.pilot.problem() == "");
            CHECK(hall.truck.position.distanceTo({0.f, 0.f, 5.f}) < 0.05f);
        }
    }
}

TEST_CASE("The pilot stays in the hall, and does not take two pallets at once") {

    Hall hall;
    const auto from = hall.any(true, 20), other = hall.any(true, 70);
    hall.pilot.fetch(from.code);
    hall.run();
    REQUIRE(hall.held >= 0);
    hall.pilot.fetch(other.code);
    hall.run();
    CHECK(hall.pilot.problem() == "there is already a pallet on its forks");
    hall.pilot.stop();
    CHECK(hall.pilot.problem() == "");

    // The lane to a dock goes on into the lorry, and through the gate where there is none.
    hall.pilot.go(hall.warehouse->docks().front().stand + Vector2(0.f, -8.f));
    const auto& size = hall.warehouse->hall();
    float out = 0.f;
    while (hall.pilot.busy()) {
        hall.step();
        for (const float end : {-ReachTruck::rear, ReachTruck::front}) {
            const Vector3 p = hall.truck.position + Vector3(std::sin(hall.truck.heading), 0.f, std::cos(hall.truck.heading)) * end;
            out = std::max({out, std::abs(p.x) - 0.5f * size.innerLength(), std::abs(p.z) - 0.5f * size.innerWidth()});
        }
    }
    CHECK(hall.pilot.problem() == "");
    CHECK(out <= 0.f);
}

TEST_CASE("The pilot waits for what stands in its way, and gives up in the end") {

    Hall hall;
    bool free = true;
    hall.pilot.eyes.free = [&](const Matrix4&, const Vector3&) { return free; };
    hall.pilot.fetch(hall.any(true, 50).code);
    while (hall.pilot.busy() && hall.truck.speed < 1.f && hall.truck.speed > -1.f) hall.step();
    REQUIRE(hall.pilot.busy());
    free = false;
    for (int i = 0; i < 240; ++i) hall.step();
    CHECK(hall.pilot.doing() == "waiting");
    CHECK(hall.truck.speed == 0.f);
    free = true;
    for (int i = 0; i < 120; ++i) hall.step();
    CHECK(hall.pilot.doing() == "driving");
    free = false;
    hall.run(100.f);
    CHECK_FALSE(hall.pilot.busy());
    CHECK(hall.pilot.problem() == "something stands in its way");
}
