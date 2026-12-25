#include "threepp/extras/vehicle/ReachTruckPilot.hpp"

#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Quaternion.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <limits>
#include <vector>

using namespace threepp;
using namespace threepp::vehicle;
using industrial::Warehouse;

namespace {

    using T = ReachTruck;

    // --- where it stands before a place, measured from the middle of the pallet to the axle of the load wheels
    constexpr float kAside = 0.40f;  // off the lane's middle to the place, so that its tail can swing past the other side
    constexpr float kClose = 0.87f;  // with the forks to go in by the mast: the legs clear the racks by 3 cm or more
    constexpr float kNearest = 0.85f;
    // --- the forks, over the floor that the pallet stands on
    constexpr float kEnter = 0.016f; // half way up a pallet's openings
    constexpr float kTake = 0.075f;  // more, to lift it off
    constexpr float kCarry = 0.11f;  // on the way
    constexpr float kCarryTilt = 0.02f;
    // --- driving
    constexpr float kRound = 1.3f;   // radius of a corner
    constexpr float kShiftOver = 2.6f;// metres to get from a lane's middle to its side
    constexpr float kFast = 3.0f, kFastInAisle = 2.2f, kBrake = 0.8f, kSideways = 0.7f;
    constexpr float kStep = 0.05f;
    constexpr float kTailOut = 1.65f;// how much farther to the side its tail goes on its way back to a lane's middle
    constexpr float kNarrow = 3.2f;  // a lane where it can turn round only at the side, and its tail cannot swing out

    float wrapped(float a) { return std::remainder(a, math::TWO_PI); }
    Vector2 toward(float heading) { return {std::sin(heading), std::cos(heading)}; }
    float headingOf(const Vector2& way) { return std::atan2(way.x, way.y); }
    float dot(const Vector2& a, const Vector2& b) { return a.x * b.x + a.y * b.y; }
    Vector2 leftOf(const Vector2& way) { return {way.y, -way.x}; }// +x of one who faces along it
    Vector2 unit(const Vector2& v) { return v * (1.f / std::max(v.length(), 1e-9f)); }
    float smooth(float t) {
        t = std::clamp(t, 0.f, 1.f);
        return 0.5f - 0.5f * std::cos(math::PI * t);
    }

    // A way to drive without a stop, with the forks ahead (gear 1) or behind (-1).
    struct Way {
        std::vector<Vector2> points;
        std::vector<float> heading, bend, speed, at;// where it goes there, 1/m to the left, the most there, metres from the start
        int gear = 1;

        void measure(float most) {

            const std::size_t n = points.size();
            heading.resize(n);
            bend.assign(n, 0.f);
            speed.assign(n, most);
            at.assign(n, 0.f);
            for (std::size_t i = 0; i < n; ++i) {
                heading[i] = headingOf(points[std::min(i + 1, n - 1)] - points[i ? i - 1 : 0]);
                if (i) at[i] = at[i - 1] + points[i].distanceTo(points[i - 1]);
            }
            for (std::size_t i = 1; i + 1 < n; ++i) bend[i] = wrapped(heading[i + 1] - heading[i - 1]) / std::max(at[i + 1] - at[i - 1], 1e-4f);
            for (std::size_t i = 0; i < n; ++i) speed[i] = std::min(most, std::sqrt(kSideways / std::max(std::abs(bend[i]), 1e-3f)));
            speed[n - 1] = 0.f;
            for (std::size_t i = n - 1; i-- > 0;) speed[i] = std::min(speed[i], std::sqrt(speed[i + 1] * speed[i + 1] + 2.f * kBrake * (at[i + 1] - at[i])));
        }
    };

    // One of the straight parts of a route, on the middle of a lane.
    struct Leg {
        Vector2 from, to;
        float before = 0.f, after = 0.f;// off the middle at its ends, to the left
        bool narrow = false;            // too narrow for the tail to swing out in
        int gear = 1;

        [[nodiscard]] Vector2 way() const { return unit(to - from); }
        [[nodiscard]] float length() const { return from.distanceTo(to); }
    };

    struct Goal {
        Vector3 position;
        Vector2 stand;
        float heading = 0.f;
        std::string name;
    };

}// namespace

struct ReachTruckPilot::Impl {

    using Controls = ReachTruck::Controls;
    struct Task {
        std::string name;
        std::function<bool(const State&, float, Controls&)> run;// true when it is done
    };

    const Warehouse* warehouse;
    Eyes* eyes = nullptr;
    std::deque<Task> orders, tasks;
    Controls now;
    std::string doing, problem;
    std::vector<Vector2> shown;
    bool hold = false;// the mast is to stay as it is
    // of the warehouse in the world
    Matrix4 frame, back;
    float turned = 0.f;

    void locate() {
        frame.copy(*warehouse->matrixWorld);
        back.copy(frame).invert();
        turned = std::atan2(frame[8], frame[10]);
    }
    State local(State s) const {
        s.position.applyMatrix4(back);
        s.heading = wrapped(s.heading - turned);
        return s;
    }

    void giveUp(const std::string& why) {
        stop();
        problem = why;
    }
    void keep(const State& s) {
        now.reach = s.pose.reach;
        now.lift = s.pose.lift;
        now.shift = s.pose.shift;
        now.tilt = s.pose.tilt;
        hold = false;
    }
    void stop() {
        orders.clear();
        tasks.clear();
        shown.clear();
        problem.clear();
        now.speed = 0.f;
        hold = true;
    }

    // ------------------------------------------------------------------------------------ the controls

    // Forward at `forward` m/s over the axle while turning `spin` rad/s to the left, by the drive wheel.
    void steer(const State& s, float forward, float spin) {

        const float x = -spin * T::wheelbase, z = forward - spin * T::driveAside;
        float speed = std::hypot(x, z);
        if (speed < 1e-3f) {
            now.speed = 0.f;
            return;
        }
        float to = std::atan2(x, z);
        // The same is done with the wheel turned the other way round and running backwards.
        const float other = to > 0.f ? to - math::PI : to + math::PI;
        if (std::abs(to) > 2.05f || (std::abs(other) < 2.05f && std::abs(other - s.pose.steer) < std::abs(to - s.pose.steer))) {
            to = other;
            speed = -speed;
        }
        now.steer = to;
        now.speed = speed * std::clamp(1.3f - std::abs(to - s.pose.steer) / 0.25f, 0.f, 1.f);// not before it points there
    }

    // ------------------------------------------------------------------------------------ what it does

    Task turn(float heading, const char* name = "turning") {

        auto time = std::make_shared<float>(0.f);
        return {name, [this, heading, time](const State& s, float dt, Controls&) {
                    const float left = wrapped(heading - s.heading);
                    if (*time == 0.f && !roomToTurn(s, left)) {
                        giveUp("there is no room to turn");
                        return false;
                    }
                    if (std::abs(left) < 0.004f) {
                        now.speed = 0.f;
                        return std::abs(s.speed) < 0.02f;
                    }
                    if ((*time += dt) > 30.f) {
                        giveUp("something holds it back");
                        return false;
                    }
                    const float spin = std::copysign(std::clamp(std::sqrt(2.f * 0.45f * std::abs(left)) * 0.9f, 0.02f, 0.75f), left);
                    steer(s, 0.f, spin);
                    return false;
                }};
    }

    // Whether a box on the floor is free of what can move: from `rear` to `front` before a point, that looks there.
    bool room(const Vector2& p, float heading, float rear, float front, float wide = T::width, float floor = 0.f) const {

        if (!eyes->free) return true;
        Matrix4 at, up;
        at.makeRotationY(heading).setPosition(p.x, floor, p.y);
        up.makeTranslation(0.f, 0.80f, 0.5f * (front + rear));
        at.multiply(up).premultiply(frame);
        return eyes->free(at, {wide, 1.2f, front - rear});
    }
    // For its body, which is round at the back, with a pallet before it, all the way through a turn.
    bool roomToTurn(const State& s, float by) const {

        const Vector2 p(s.position.x, s.position.z);
        const int n = static_cast<int>(std::ceil(std::abs(by) / 0.12f));
        for (int i = 1; i <= n; ++i) {
            const float h = s.heading + by * static_cast<float>(i) / static_cast<float>(n);
            if (!room(p, h, -T::rear + 0.235f, T::front) || !room(p, h, -T::rear, -T::rear + 0.235f, T::width - 0.47f) || !room(p, h, T::front, 0.80f, 0.80f)) return false;
        }
        return true;
    }

    Task drive(Way way) {

        struct Going {
            Way way;
            std::size_t next = 0;
            float wait = 0.f, look = 0.f, held = 0.f;
            std::size_t was = 0;
            bool blocked = false;
        };
        auto g = std::make_shared<Going>();
        g->way = std::move(way);
        return {"driving", [this, g](const State& s, float dt, Controls&) {
                    const auto& w = g->way;
                    if (g->next == 0) shown = w.points;
                    const Vector2 here(s.position.x, s.position.z);
                    const std::size_t last = w.points.size() - 1;
                    while (g->next < last && dot(here - w.points[g->next + 1], toward(w.heading[g->next + 1])) > 0.f) ++g->next;
                    const std::size_t i = g->next;
                    const Vector2 along = toward(w.heading[i]);
                    const float left = w.at[last] - w.at[i] - dot(here - w.points[i], along);
                    if (left < 0.003f) {
                        now.speed = 0.f;
                        if (std::abs(s.speed) > 0.02f) return false;
                        shown.clear();
                        return true;
                    }

                    // Something in its way: it looks as far ahead as it needs to stop.
                    if ((g->look -= dt) < 0.f) {
                        g->look = 0.1f;
                        g->blocked = false;
                        const float far = s.speed * s.speed / (2.f * 1.2f) + 0.5f;
                        for (std::size_t k = i; k <= last && w.at[k] - w.at[i] < far && !g->blocked; k += 5) {
                            // what it leaves behind is not in its way
                            g->blocked = !(w.gear > 0 ? room(w.points[k], w.heading[k], -T::rear - 0.05f, 0.85f) : room(w.points[k], w.heading[k] + math::PI, -T::rear - 0.05f, T::front));
                        }
                    }
                    if (g->blocked) {
                        now.speed = 0.f;
                        doing = "waiting";
                        if ((g->wait += dt) > 60.f) giveUp("something stands in its way");
                        return false;
                    }
                    doing = "driving";
                    g->wait = 0.f;
                    g->held += dt;
                    if (i > g->was) {
                        g->was = i;
                        g->held = 0.f;
                    }
                    if (g->held > 10.f) {
                        giveUp("something holds it back");
                        return false;
                    }

                    const float aside = dot(here - w.points[i], leftOf(along));
                    const float moving = s.heading + (w.gear > 0 ? 0.f : math::PI);
                    const float off = wrapped(w.heading[i] - std::atan(2.2f * aside) - moving);
                    if (std::abs(aside) > 0.6f || std::abs(off) > 1.4f) {
                        giveUp("something pushed it off its way");
                        return false;
                    }
                    float speed = std::max(std::min(w.speed[i], std::sqrt(2.f * kBrake * left)), 0.05f);
                    speed *= std::clamp(1.4f - 2.f * std::abs(off), 0.15f, 1.f);
                    // the bend a little ahead, for the wheel takes its time to turn
                    std::size_t k = i;
                    while (k < last && w.at[k] - w.at[i] < 0.28f * std::abs(s.speed)) ++k;
                    steer(s, static_cast<float>(w.gear) * speed, speed * (w.bend[k] + 3.2f * off));
                    return false;
                }};
    }

    // Along a line through `through` with this heading, until the axle is `distance` before that point.
    Task approach(const Vector2& through, float heading, float distance, const char* name) {

        auto time = std::make_shared<float>(0.f);
        return {name, [this, through, heading, distance, time](const State& s, float dt, Controls&) {
                    const Vector2 along = toward(heading), here(s.position.x, s.position.z);
                    const float left = dot(through - here, along) - distance;
                    if (std::abs(left) < 0.004f) {
                        now.speed = 0.f;
                        return std::abs(s.speed) < 0.02f;
                    }
                    if ((*time += dt) > 30.f) {
                        giveUp("something holds it back");
                        return false;
                    }
                    const float gear = left > 0.f ? 1.f : -1.f, aside = dot(here - through, leftOf(along));
                    const float off = wrapped(heading - gear * std::atan(3.f * aside) - s.heading);
                    const float speed = std::clamp(std::sqrt(2.f * 0.4f * std::abs(left)), 0.04f, 0.7f);
                    steer(s, gear * speed, speed * 6.f * std::clamp(off, -0.3f, 0.3f));
                    return false;
                }};
    }

    struct Mast {
        std::optional<float> reach, lift, shift, tilt;
    };
    Task mast(const Mast& to, const char* name) {

        auto time = std::make_shared<float>(0.f);
        return {name, [this, to, time](const State& s, float dt, Controls&) {
                    now.speed = 0.f;
                    const auto go = [](float& control, float is, const std::optional<float>& want, float near) {
                        if (!want) return true;
                        control = *want;
                        return std::abs(is - *want) < near;
                    };
                    // all of them, so no short cut
                    bool there = go(now.reach, s.pose.reach, to.reach, 0.004f);
                    there = go(now.lift, s.pose.lift, to.lift, 0.010f) && there;
                    there = go(now.shift, s.pose.shift, to.shift, 0.003f) && there;
                    there = go(now.tilt, s.pose.tilt, to.tilt, 0.004f) && there;
                    if ((*time += dt) > 40.f) giveUp("its mast does not get to where it should");
                    return there;
                }};
    }

    void next(std::deque<Task> more) { tasks.insert(tasks.begin(), std::make_move_iterator(more.begin()), std::make_move_iterator(more.end())); }

    // ------------------------------------------------------------------------------------ pallets

    struct Seen {
        Vector3 position;
        float heading = 0.f;// of its length, the way that the truck looks
    };

    // How the pallet at a place stands, in the warehouse's frame.
    std::optional<Seen> pallet(const Vector3& place, float heading) const {

        if (!eyes->pallet) return Seen{place, heading};
        Vector3 there = place;
        const auto m = eyes->pallet(there.applyMatrix4(frame));
        if (!m) return std::nullopt;
        Matrix4 l;
        l.multiplyMatrices(back, *m);
        Seen s{{l[12], l[13], l[14]}, std::atan2(l[0], l[2])};// its x
        if (std::abs(wrapped(s.heading - heading)) > 0.5f * math::PI) s.heading = wrapped(s.heading + math::PI);
        return s;
    }

    // What is on the forks: how far before the axle its middle is, how far to the left, and how it is turned there.
    struct Carried {
        Vector3 position;
        float ahead = 0.f, left = 0.f, turned = 0.f;
    };
    std::optional<Carried> carried(const State& s, float further = 0.f) const {

        const Vector2 along = toward(s.heading), here(s.position.x, s.position.z);
        const float ahead = T::forkFace + s.pose.reach + 0.62f + further;
        const Vector2 p = here + along * ahead + leftOf(along) * s.pose.shift;
        const auto seen = pallet({p.x, s.position.y + s.pose.lift + T::forkLow - 0.10f, p.y}, s.heading);
        if (!seen) return std::nullopt;
        const Vector2 off = Vector2(seen->position.x, seen->position.z) - here;
        return Carried{seen->position, dot(off, along), dot(off, leftOf(along)), wrapped(seen->heading - s.heading)};
    }

    // What a pallet there would stand on: the beams of a place in the racks, or the floor.
    float floorUnder(const Vector3& pallet) const {

        float floor = 0.f;
        for (const auto& l : warehouse->locations()) {
            if (l.position.y > floor && l.position.y < pallet.y + 0.02f && std::hypot(l.position.x - pallet.x, l.position.z - pallet.z) < 0.9f) floor = l.position.y;
        }
        return floor;
    }
    bool lifted(const Carried& c) const { return c.position.y > floorUnder(c.position) + 0.02f; }

    // Whether a pallet stands where one should.
    bool atPlace(const Vector3& pallet) const {
        const auto near = [&](const auto& place) { return place.position.distanceTo(pallet) < 0.15f; };
        return std::any_of(warehouse->locations().begin(), warehouse->locations().end(), near) ||
               std::any_of(warehouse->staged().begin(), warehouse->staged().end(), near);
    }

    // The lane that it stands along, if all of it is within that.
    struct Beside {
        Vector2 way;    // of the lane, the way that it looks
        float left = 0.f;// off its middle
        bool far = false;// so far that its tail would leave the lane if it went forwards from there
    };
    std::optional<Beside> standsAlong(const State& s) const {

        const Vector2 here(s.position.x, s.position.z), along = toward(s.heading);
        const auto& nodes = warehouse->nodes();
        for (const auto& l : warehouse->lanes()) {
            const Vector2 &a = nodes[static_cast<std::size_t>(l.from)], &b = nodes[static_cast<std::size_t>(l.to)];
            Vector2 way = unit(b - a);
            const float t = dot(here - a, way);
            if (l.way == Warehouse::Way::Foot || t < -0.5f || t > a.distanceTo(b) + 0.5f || std::abs(dot(along, way)) < 0.8f) continue;
            if (dot(along, way) < 0.f) way = way * -1.f;
            const float left = dot(here - a, leftOf(way)), free = 0.5f * (l.width - T::width);
            if (std::abs(left) < free + 0.02f) return Beside{way, left, std::abs(left) * kTailOut > free};
        }
        return std::nullopt;
    }

    // Out of where it stands, the way that it came in: from a rack, from among the pallets by the docks, or from
    // wherever someone else left it. The pallet that it has lifted comes along, and so does one that its forks are
    // in and that is not at a place. One that is, or that lies on the ends of the forks, is let down there.
    std::deque<Task> comeOut(const State& s) {

        const Vector2 here(s.position.x, s.position.z), along = toward(s.heading);
        const auto in = eyes->pallet ? carried(s) : std::nullopt;
        const bool whole = in && in->ahead - (T::forkFace + s.pose.reach + 0.62f) < 0.12f;// the forks are in it all the way
        const bool on = in && ((lifted(*in) && whole) || !atPlace(in->position));
        // One that stays where it is, though the forks are in it: all the way or only in part.
        auto stays = in && !on ? in : std::nullopt;
        for (const float further : {0.5f, 0.85f}) {
            if (in || stays || !eyes->pallet) break;
            stays = carried(s, further);
            if (!stays) continue;
            const float up = s.pose.lift - floorUnder(stays->position);
            if (up < -0.03f || up > 0.15f) stays.reset();
        }

        // How far back: to a lane that it stands across, and off the pallet that it leaves there. In an aisle it
        // is to stand as it does before a place, where it can turn.
        float off = std::numeric_limits<float>::max(), behind = off, ahead = off;
        std::optional<float> aisle;// how far back in it
        const auto& nodes = warehouse->nodes();
        for (const auto& l : warehouse->lanes()) {
            if (l.way == Warehouse::Way::Foot || l.way == Warehouse::Way::DriveIn) continue;
            const Vector2 &a = nodes[static_cast<std::size_t>(l.from)], &b = nodes[static_cast<std::size_t>(l.to)];
            const Vector2 way = unit(b - a), left = leftOf(way);
            const float t = dot(here - a, way), side = dot(here - a, left), turned = dot(along, left), length = a.distanceTo(b);
            off = std::min(off, here.distanceTo(a + way * std::clamp(t, 0.f, length)));
            if (std::abs(turned) < 0.8f) continue;
            const float go = -side / turned;// along itself, to the middle of that lane
            if (const float at = t + go * dot(along, way); at < -0.5f || at > length + 0.5f) continue;
            if (go < 0.f) behind = std::min(behind, -go);
            else ahead = std::min(ahead, go);
            if (l.width < kNarrow && std::abs(go) < 1.f) {
                const float much = std::copysign(side, -go) - kAside;// too near to the rack that it faces
                aisle = std::abs(much) > 0.06f ? much / std::abs(turned) : 0.f;
            }
        }
        const auto beside = standsAlong(s);
        float back = 0.f;
        if (aisle) {
            back = *aisle;
        } else if (off > kAside + 0.06f && !beside) {
            if (behind < 12.f) back = std::max(behind - kAside, 0.f);
            else if (ahead < 12.f && !in && !stays) back = -std::max(ahead - kAside, 0.f);
        }
        if (stays && !aisle) back = std::max(back, 1.45f - stays->ahead);
        for (float d = std::min(0.3f, std::abs(back)); d > 0.f; d = d < std::abs(back) ? std::min(d + 0.3f, std::abs(back)) : 0.f) {
            if (back > 0.f ? room(here - along * d, s.heading, -T::rear - 0.05f, 0.f) : room(here + along * d, s.heading, 0.f, 0.85f)) continue;
            giveUp("there is no room to come out");
            return {};
        }

        std::deque<Task> work;
        if (s.pose.reach > 0.01f || back != 0.f || stays || (on && !lifted(*in))) {
            constexpr const char* name = "coming out";
            if (on) {
                const float up = std::max(s.pose.lift, floorUnder(in->position) + kEnter + kTake);
                work.push_back(mast({{}, up, {}, {}}, name));
                work.push_back(mast({{}, {}, std::clamp(s.pose.shift - in->left, -T::sideshift, T::sideshift), {}}, name));
            } else if (stays) {
                work.push_back(mast({{}, floorUnder(stays->position) + kEnter, {}, 0.f}, name));
            }
            work.push_back(mast({0.f, {}, {}, {}}, name));
            if (back != 0.f) work.push_back(approach(here, s.heading, back, name));
        }
        if (!work.empty() || s.pose.lift > kCarry + 0.05f) {
            if (on) work.push_back(mast({0.f, kCarry, {}, kCarryTilt}, "lowering the forks"));
            else work.push_back(mast({0.f, kCarry, 0.f, 0.f}, "lowering the forks"));
        }
        if (beside && beside->far && !aisle) {
            // Back to the middle of the lane with the tail ahead, as far as there is room.
            const Vector2 middle = here - leftOf(beside->way) * beside->left, way = beside->way * -1.f;
            for (const float far : {3.f, 2.2f, 1.5f}) {
                if (!hasRoomAtEnd(middle + way * far, way)) continue;
                Leg leg{middle, middle + way * far};
                leg.before = beside->left * -1.f;
                leg.gear = -1;
                work.push_back(drive(wayOf({leg}, 0, 1, 0.8f)));
                break;
            }
        }
        return work;
    }

    void take(const Goal& goal) {

        next({turn(goal.heading), {"looking", [this, goal](const State&, float, Controls&) {
                  const auto seen = pallet(goal.position, goal.heading);
                  if (!seen) {
                      giveUp("there is no pallet at " + goal.name);
                      return true;
                  }
                  if (std::abs(wrapped(seen->heading - goal.heading)) > 0.12f || std::abs(seen->position.y - goal.position.y) > 0.03f) {
                      giveUp("the pallet at " + goal.name + " stands askew");
                      return true;
                  }
                  const Vector2 middle(seen->position.x, seen->position.z);
                  const float floor = seen->position.y, facing = seen->heading;
                  if (!room(middle, facing, -clearOf(goal), T::front - kClose)) {
                      giveUp("there is no room to get to " + goal.name);
                      return true;
                  }
                  std::deque<Task> work;
                  work.push_back(mast({0.f, floor + kEnter, 0.f, 0.f}, "raising the forks"));
                  work.push_back(approach(middle, facing, kClose, "going up to the pallet"));
                  // The last centimetres by the side shift; then in to the heels, but for a finger's width.
                  work.push_back({"taking the pallet", [this, middle, facing, floor](const State& s, float, Controls&) {
                                      const Vector2 off = middle - Vector2(s.position.x, s.position.z), along = toward(s.heading);
                                      const float aside = std::clamp(dot(off, leftOf(along)), -T::sideshift, T::sideshift);
                                      const float in = std::clamp(dot(off, along) - 0.60f - 0.012f - T::forkFace, 0.f, T::reach);
                                      next({mast({{}, {}, aside, {}}, "taking the pallet"), mast({in, {}, {}, {}}, "taking the pallet"),
                                            mast({{}, floor + kEnter + kTake, {}, {}}, "taking the pallet")});
                                      return true;
                                  }});
                  // Straight between the legs, back in, and out of the rack.
                  work.push_back({"taking the pallet", [this](const State& s, float, Controls&) {
                                      const auto on = carried(s);
                                      if (!on || !lifted(*on)) {
                                          giveUp("the pallet did not come along");
                                          return true;
                                      }
                                      next({mast({{}, {}, std::clamp(s.pose.shift - on->left, -T::sideshift, T::sideshift), {}}, "taking the pallet"), mast({0.f, {}, {}, {}}, "taking the pallet")});
                                      return true;
                                  }});
                  work.push_back(approach(middle, facing, clearOf(goal), "backing out"));
                  work.push_back(mast({0.f, kCarry, {}, kCarryTilt}, "lowering the forks"));
                  next(std::move(work));
                  return true;
              }}});
    }

    // As far from the middle of a pallet as it turns before the place.
    static float clearOf(const Goal& goal) {
        const Vector2 off = Vector2(goal.position.x, goal.position.z) - goal.stand;
        return std::max(dot(off, toward(goal.heading)) - kAside, 1.45f);
    }

    void set(const Goal& goal) {

        next({turn(goal.heading), {"looking", [this, goal](const State& s, float, Controls&) {
                  const auto on = carried(s);
                  if (!on || (eyes->pallet && !lifted(*on))) {
                      giveUp("there is nothing on its forks");
                      return true;
                  }
                  const Vector2 to(goal.position.x, goal.position.z);
                  const float floor = goal.position.y;
                  if (!room(to, goal.heading, -0.58f, 0.58f, 0.80f, floor)) {
                      giveUp("something stands at " + goal.name);
                      return true;
                  }
                  if (!room(to, goal.heading, -clearOf(goal), T::front - kClose)) {
                      giveUp("there is no room to get to " + goal.name);
                      return true;
                  }
                  std::deque<Task> work;
                  work.push_back(mast({0.f, floor + kEnter + kTake, {}, 0.f}, "raising the forks"));
                  // The pallet, and not the truck, is to come to stand in the middle of the place.
                  const Vector2 line = to - leftOf(toward(goal.heading)) * on->left;
                  work.push_back({"going up to the place", [this, line, goal](const State& s, float, Controls&) {
                                      const auto is = carried(s);
                                      const float ahead = is ? is->ahead - s.pose.reach + T::reach - 0.02f : kClose;// the mast makes up for what is left
                                      next({approach(line, goal.heading, std::max(ahead, kNearest), "going up to the place")});
                                      return true;
                                  }});
                  work.push_back({"setting the pallet down", [this, to, floor](const State& s, float, Controls&) {
                                      const auto is = carried(s);
                                      if (!is || (eyes->pallet && !lifted(*is))) {
                                          giveUp("the pallet fell off its forks");
                                          return true;
                                      }
                                      const Vector2 off = to - Vector2(s.position.x, s.position.z), along = toward(s.heading);
                                      const float in = std::clamp(s.pose.reach + dot(off, along) - is->ahead, 0.f, T::reach);
                                      const float aside = std::clamp(s.pose.shift + dot(off, leftOf(along)) - is->left, -T::sideshift, T::sideshift);
                                      next({mast({{}, {}, aside, {}}, "setting the pallet down"), mast({in, {}, {}, {}}, "setting the pallet down"),
                                            mast({{}, floor + kEnter, {}, {}}, "setting the pallet down"), mast({0.f, {}, {}, {}}, "setting the pallet down")});
                                      return true;
                                  }});
                  work.push_back(approach(line, goal.heading, clearOf(goal), "backing out"));
                  work.push_back(mast({0.f, kCarry, 0.f, 0.f}, "lowering the forks"));
                  next(std::move(work));
                  return true;
              }}});
    }

    // ------------------------------------------------------------------------------------ the way there

    // A lane that this stretch is on, or null.
    const Warehouse::Lane* laneOf(const Vector2& a, const Vector2& b) const {

        const Vector2 m = (a + b) * 0.5f;
        const auto& nodes = warehouse->nodes();
        for (const auto& l : warehouse->lanes()) {
            const Vector2 &p = nodes[static_cast<std::size_t>(l.from)], &q = nodes[static_cast<std::size_t>(l.to)];
            const Vector2 along = unit(q - p);
            const float t = dot(m - p, along);
            if (l.way == Warehouse::Way::Foot || t < -0.01f || t > p.distanceTo(q) + 0.01f || std::abs(dot(m - p, leftOf(along))) > 0.05f) continue;
            if (a.distanceTo(b) > 0.1f && std::abs(dot(along, unit(b - a))) < 0.99f) continue;
            return &l;
        }
        return nullptr;
    }

    static bool square(const Leg& a, const Leg& b) { return std::abs(dot(a.way(), b.way())) < 0.05f; }

    // Whether it goes round the corner between the two in one go.
    static bool rounds(const Leg& a, const Leg& b) {
        return a.gear == b.gear && !(b.narrow && b.gear < 0) && !(a.narrow && a.gear > 0) && std::min(a.length(), b.length()) > 1.6f && square(a, b);
    }

    void plan(const State& s, const Vector2& to, std::optional<float> facing) {

        const Vector2 here(s.position.x, s.position.z);
        auto route = warehouse->route(here, to);
        if (route.empty()) {
            giveUp("there is no way to there");
            return;
        }
        // Where the ways off the lanes begin and end, and the corners between them.
        std::vector<Leg> legs;
        for (std::size_t i = 0; i + 1 < route.size(); ++i) {
            if (route[i].distanceTo(route[i + 1]) < 0.02f) continue;
            Leg l{route[i], route[i + 1]};
            if (!legs.empty() && dot(legs.back().way(), l.way()) > 0.999f) {
                legs.back().to = l.to;
                continue;
            }
            const auto* lane = laneOf(l.from, l.to);
            l.narrow = lane && lane->width < kNarrow;
            legs.push_back(l);
        }
        Vector2 begins = here - route.front();
        const Vector2 ends = to - route.back();
        if (begins.length() > 0.8f && !standsAlong(s)) {// it stands off the lanes, and first goes straight to the nearest
            Leg l{here, route.front()};
            if (!legs.empty() && dot(l.way(), legs.front().way()) > 0.999f) legs.front().from = here;
            else legs.insert(legs.begin(), l);
            begins = {0.f, 0.f};
        }
        std::deque<Task> work;

        if (legs.empty() || (legs.size() == 1 && legs.front().length() < 3.f)) {
            const Vector2 off = to - here;
            const float along = legs.empty() ? 0.f : std::abs(dot(off, legs.front().way()));
            const float across = legs.empty() ? off.length() : std::abs(dot(off, leftOf(legs.front().way())));
            if (across <= std::min(0.1f, 0.15f * along)) {
                // Close by, on the same side of the lane: straight there, unless it is there.
                if (along > 0.06f) {
                    const int gear = nearer(s.heading, headingOf(off));
                    work.push_back(turn(headingOf(off) + (gear > 0 ? 0.f : math::PI)));
                    Way straight;
                    straight.gear = gear;
                    fill(straight.points, here, to);
                    straight.measure(1.2f);
                    work.push_back(drive(std::move(straight)));
                }
            } else if (off.length() > 0.06f) {
                // On the other side: on along the lane until it is on that side, and back.
                Vector2 way = legs.empty() ? leftOf(unit(off)) : legs.front().way();
                if (legs.empty() && dot(way, toward(s.heading)) > 0.f) way = way * -1.f;
                const auto end = [&](const Vector2& w) { return route.front() + w * (std::max(dot(route.back() - route.front(), w), 0.f) + 3.f); };
                if (!hasRoomAtEnd(end(way), way)) way = way * -1.f;
                Leg out{route.front(), end(way)};
                out.before = dot(begins, leftOf(way));
                out.after = dot(ends, leftOf(way));
                out.gear = nearer(s.heading, headingOf(way));
                work.push_back(turn(headingOf(way) + (out.gear > 0 ? 0.f : math::PI)));
                work.push_back(drive(wayOf({out}, 0, 1, kFastInAisle)));
                Way straight;
                straight.gear = -out.gear;
                const Vector2 a = out.to + leftOf(way) * out.after;
                fill(straight.points, a, to);
                straight.measure(1.2f);
                work.push_back(drive(std::move(straight)));
            }
        } else {
            legs.front().before = dot(begins, leftOf(legs.front().way()));
            legs.back().after = dot(ends, leftOf(legs.back().way()));
            // A leg too short to get from the middle of the lane to its side, or back: all of it is at the side, and
            // the corner is there.
            if (const std::size_t n = legs.size(); n > 1) {
                const auto shift = [](Leg& l, float& aside, Vector2& corner) {
                    const Vector2 by = leftOf(l.way()) * aside;
                    l.from = l.from + by;
                    l.to = l.to + by;
                    corner = corner + by;
                    aside = 0.f;
                };
                if (auto& l = legs.front(); std::abs(l.before) > 0.02f && l.length() < kShiftOver + kRound && square(l, legs[1])) shift(l, l.before, legs[1].from);
                if (auto& l = legs.back(); std::abs(l.after) > 0.02f && l.length() < kShiftOver + kRound && square(legs[n - 2], l)) shift(l, l.after, legs[n - 2].to);
            }
            gears(legs, s.heading, begins.length() > 0.3f, facing);
            const auto faced = [](const Leg& l) { return headingOf(l.way()) + (l.gear > 0 ? 0.f : math::PI); };
            for (std::size_t a = 0; a < legs.size();) {
                std::size_t b = a + 1;
                while (b < legs.size() && rounds(legs[b - 1], legs[b])) ++b;
                work.push_back(turn(faced(legs[a])));
                work.push_back(drive(wayOf(legs, a, b, kFast)));
                a = b;
            }
        }
        next(std::move(work));
    }

    // Whether it can go on along a lane as far as there: only on the lanes is the floor kept clear, and its tail
    // is to stay in the hall.
    bool hasRoomAtEnd(const Vector2& p, const Vector2& way) const {
        const auto& hall = warehouse->hall();
        const auto& nodes = warehouse->nodes();
        const Vector2 tail = p + way * 2.2f;
        return std::abs(tail.x) < 0.5f * hall.innerLength() - 0.3f && std::abs(tail.y) < 0.5f * hall.innerWidth() - 0.3f &&
               std::any_of(warehouse->lanes().begin(), warehouse->lanes().end(), [&](const auto& l) {
                   const Vector2 &a = nodes[static_cast<std::size_t>(l.from)], &b = nodes[static_cast<std::size_t>(l.to)];
                   const Vector2 along = unit(b - a);
                   const float t = std::clamp(dot(p - a, along), 0.f, a.distanceTo(b));
                   return l.way != Warehouse::Way::Foot && p.distanceTo(a + along * t) < 0.05f;
               });
    }

    static int nearer(float heading, float way) { return std::abs(wrapped(way - heading)) <= 0.5f * math::PI + 0.01f ? 1 : -1; }

    // Which end goes first on each leg: so that it has to stop and turn as little as can be, and long ways with
    // the drive wheel ahead. In the middle of an aisle there is no room to turn, and at its side only for as much as
    // from the racks to along the aisle.
    static void gears(std::vector<Leg>& legs, float heading, bool atSide, std::optional<float> facing) {

        const std::size_t n = std::min<std::size_t>(legs.size(), 10);
        float best = std::numeric_limits<float>::max();
        std::size_t chosen = 0;
        const auto set = [&](std::size_t bits) {
            for (std::size_t i = 0; i < legs.size(); ++i) legs[i].gear = bits >> std::min(i, n - 1) & 1 ? 1 : -1;
        };
        for (std::size_t bits = 0; bits < std::size_t(1) << n; ++bits) {
            set(bits);
            float cost = 0.f, faces = heading;
            for (std::size_t i = 0; i < legs.size(); ++i) {
                const float to = headingOf(legs[i].way()) + (legs[i].gear > 0 ? 0.f : math::PI);
                if (i == 0 || !rounds(legs[i - 1], legs[i])) cost += (i ? 3.f : 0.f) + 1.5f * std::abs(wrapped(to - faces));
                if (i == 0 && legs[i].narrow && std::abs(wrapped(to - faces)) > (atSide ? 2.2f : 0.6f)) cost += 1000.f;
                if (legs[i].gear > 0) cost += 0.03f * legs[i].length();
                faces = to;
            }
            if (facing) cost += 1.5f * std::abs(wrapped(*facing - faces));
            if (cost < best) {
                best = cost;
                chosen = bits;
            }
        }
        set(chosen);
    }

    static void fill(std::vector<Vector2>& out, const Vector2& a, const Vector2& b) {
        const int n = std::max(static_cast<int>(std::ceil(a.distanceTo(b) / kStep)), 1);
        for (int i = out.empty() ? 0 : 1; i <= n; ++i) out.push_back(a + (b - a) * (static_cast<float>(i) / static_cast<float>(n)));
    }

    // The way along legs a to b - 1, round the corners between them.
    static Way wayOf(const std::vector<Leg>& all, std::size_t a, std::size_t b, float most) {

        const std::vector<Leg> legs(all.begin() + static_cast<std::ptrdiff_t>(a), all.begin() + static_cast<std::ptrdiff_t>(b));
        std::vector<Vector2> p;
        for (std::size_t i = 0; i < legs.size(); ++i) {
            const auto& l = legs[i];
            const Vector2 way = l.way(), left = leftOf(way);
            const float length = l.length();
            const auto radius = [&](std::size_t k) { return std::min({kRound, 0.5f * legs[k].length(), 0.5f * legs[k + 1].length()}); };
            const float from = i ? radius(i - 1) : 0.f, to = length - (i + 1 < legs.size() ? radius(i) : 0.f);
            const bool both = std::abs(l.before) > 1e-3f && std::abs(l.after) > 1e-3f;
            const float over = std::max(std::min(kShiftOver, both ? 0.5f * (to - from) : to - from), 1e-3f);// a leg between two corners may be nothing but them
            const int n = std::max(static_cast<int>(std::ceil((to - from) / kStep)), 1);
            for (int k = p.empty() ? 0 : 1; k <= n; ++k) {
                const float t = from + (to - from) * static_cast<float>(k) / static_cast<float>(n);
                float aside;
                if (both && to - from < 2.f * kShiftOver && l.before * l.after > 0.f) aside = math::lerp(l.before, l.after, smooth((t - from) / (to - from)));
                else if (both && to - from < 2.f * kShiftOver) aside = math::lerp(l.before, l.after, smooth((t - from - 0.5f * (to - from - std::min(to - from, 3.f))) / std::min(to - from, 3.f)));
                else aside = l.before * (1.f - smooth((t - from) / over)) + l.after * smooth((t - to + over) / over);
                p.push_back(l.from + way * t + left * aside);
            }
            if (i + 1 == legs.size()) break;
            // the bend, as an arc
            const float r = radius(i);
            const Vector2 out = legs[i + 1].way();
            const Vector2 middle = l.to - way * r + out * r;
            const int bends = std::max(static_cast<int>(std::ceil(0.5f * math::PI * r / kStep)), 4);
            for (int k = 1; k <= bends; ++k) {
                const float t = 0.5f * math::PI * static_cast<float>(k) / static_cast<float>(bends);
                p.push_back(middle - out * (r * std::cos(t)) + way * (r * std::sin(t)));
            }
        }
        // The drive wheel cannot go from straight to turned at once, so the bends begin and end gently.
        std::vector<Vector2> eased = p;
        constexpr int reach = 7;
        for (std::size_t i = 1; i + 1 < p.size(); ++i) {
            const int w = static_cast<int>(std::min<std::size_t>({reach, i, p.size() - 1 - i}));
            Vector2 sum(0.f, 0.f);
            for (int k = -w; k <= w; ++k) sum = sum + p[i + static_cast<std::size_t>(k)];
            eased[i] = sum * (1.f / static_cast<float>(2 * w + 1));
        }
        Way out;
        out.points = std::move(eased);
        out.gear = legs.front().gear;
        out.measure(most);
        float at = 0.f;
        // slower between the racks
        for (std::size_t i = 0; i < legs.size(); ++i) {
            const float end = at + legs[i].length();
            if (legs[i].narrow) {
                for (std::size_t k = 0; k < out.at.size(); ++k) {
                    if (out.at[k] >= at - 1.5f && out.at[k] <= end + 0.5f) out.speed[k] = std::min(out.speed[k], kFastInAisle);
                }
            }
            at = end;
        }
        for (std::size_t i = out.speed.size() - 1; i-- > 0;) out.speed[i] = std::min(out.speed[i], std::sqrt(out.speed[i + 1] * out.speed[i + 1] + 2.f * kBrake * (out.at[i + 1] - out.at[i])));
        return out;
    }

    // ------------------------------------------------------------------------------------ the orders

    void order(const Goal& goal, bool taking) {

        begin([this, goal, taking](const State& s) {
            const auto in = eyes->pallet ? carried(s) : std::nullopt;
            const bool on = in && lifted(*in);
            if (taking && on) return giveUp("there is already a pallet on its forks");
            if (!taking && eyes->pallet && !on) return giveUp("there is nothing on its forks");
            const Vector2 before = goal.stand + toward(goal.heading) * (dot(Vector2(goal.position.x, goal.position.z) - goal.stand, toward(goal.heading)) - clearOf(goal));
            if (taking) take(goal);
            else set(goal);
            plan(s, before, goal.heading);
        });
    }

    // Wherever the last order left it, or whoever drove it since, it comes out of there first.
    void begin(std::function<void(const State&)> work) {

        problem.clear();
        if (orders.empty() && tasks.empty()) hold = true;// someone else may have moved the mast since
        orders.push_back({"", [this, work = std::move(work)](const State& s, float, Controls&) {
                              if (std::abs(s.speed) > 0.02f) {
                                  now.speed = 0.f;
                                  return false;
                              }
                              next({{"", [work](const State& s, float, Controls&) {
                                         work(s);
                                         return true;
                                     }}});
                              next(comeOut(s));
                              return true;
                          }});
    }

    // To the lanes, as near to there as the whole of it stays inside the hall.
    void go(const Vector2& to) {

        begin([this, to](const State& s) {
            const auto route = warehouse->route({s.position.x, s.position.z}, to);
            if (route.empty()) return giveUp("there is no way to there");
            const auto& hall = warehouse->hall();
            const float x = 0.5f * hall.innerLength() - T::rear - 0.25f, z = 0.5f * hall.innerWidth() - T::rear - 0.25f;
            plan(s, {std::clamp(route.back().x, -x, x), std::clamp(route.back().y, -z, z)}, std::nullopt);
        });
    }

    std::optional<Goal> placeOf(const std::string& code) const {
        const auto* l = warehouse->find(code);
        if (!l) return std::nullopt;
        return Goal{l->position, l->stand, l->heading, l->code};
    }

    std::optional<Goal> stagedAt(std::size_t index) const {

        const auto& all = warehouse->staged();
        if (index >= all.size()) return std::nullopt;
        const auto& s = all[index];
        // The lane behind the docks passes at right angles to its length.
        const auto& nodes = warehouse->nodes();
        const Vector2 p(s.position.x, s.position.z);
        std::optional<Goal> out;
        float nearest = std::numeric_limits<float>::max();
        for (const auto& l : warehouse->lanes()) {
            if (l.way != Warehouse::Way::Cross) continue;
            const Vector2 &a = nodes[static_cast<std::size_t>(l.from)], &b = nodes[static_cast<std::size_t>(l.to)];
            const Vector2 along = unit(b - a);
            const float t = dot(p - a, along);
            if (t < 0.f || t > a.distanceTo(b)) continue;
            const Vector2 foot = a + along * t;
            if (const float d = foot.distanceTo(p); d < nearest) {
                nearest = d;
                out = Goal{s.position, foot, headingOf(p - foot), "place " + std::to_string(index) + " by the docks"};
            }
        }
        return out;
    }

    explicit Impl(const Warehouse& w): warehouse(&w) {}
};

ReachTruckPilot::ReachTruckPilot(const Warehouse& warehouse): pimpl_(std::make_unique<Impl>(warehouse)) { pimpl_->eyes = &eyes; }

ReachTruckPilot::~ReachTruckPilot() = default;

bool ReachTruckPilot::fetch(const std::string& code) {

    const auto goal = pimpl_->placeOf(code);
    if (goal) pimpl_->order(*goal, true);
    return goal.has_value();
}

bool ReachTruckPilot::store(const std::string& code) {

    const auto goal = pimpl_->placeOf(code);
    if (goal) pimpl_->order(*goal, false);
    return goal.has_value();
}

bool ReachTruckPilot::fetchStaged(std::size_t index) {

    const auto goal = pimpl_->stagedAt(index);
    if (goal) pimpl_->order(*goal, true);
    return goal.has_value();
}

bool ReachTruckPilot::storeStaged(std::size_t index) {

    const auto goal = pimpl_->stagedAt(index);
    if (goal) pimpl_->order(*goal, false);
    return goal.has_value();
}

void ReachTruckPilot::go(const Vector2& to) {

    pimpl_->go(to);
}

void ReachTruckPilot::stop() {

    pimpl_->stop();
}

bool ReachTruckPilot::busy() const { return !pimpl_->orders.empty() || !pimpl_->tasks.empty(); }

const std::string& ReachTruckPilot::doing() const { return pimpl_->doing; }

const std::string& ReachTruckPilot::problem() const { return pimpl_->problem; }

std::vector<Vector2> ReachTruckPilot::way() const { return pimpl_->shown; }

ReachTruck::Controls ReachTruckPilot::step(const State& state, float dt) {

    auto& p = *pimpl_;
    p.locate();
    const State s = p.local(state);
    if (p.hold && busy()) p.keep(s);
    // What takes no time is done at once.
    for (int i = 0; i < 8 && busy(); ++i) {
        auto& from = p.tasks.empty() ? p.orders : p.tasks;
        auto task = std::move(from.front());
        from.pop_front();
        if (!task.name.empty()) p.doing = task.name;
        if (task.run(s, dt, p.now)) continue;
        if (p.problem.empty()) p.tasks.push_front(std::move(task));
        break;
    }
    if (!busy()) {
        p.now.speed = 0.f;
        p.shown.clear();
        p.doing = p.problem.empty() ? "" : "stopped";
    }
    if (p.hold) p.keep(s);
    return p.now;
}
