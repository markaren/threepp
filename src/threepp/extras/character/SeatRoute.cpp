#include "SeatRoute.hpp"

using namespace threepp;
using namespace threepp::character;

namespace {

    using Foot = SeatRoute::Foot;
    using Hand = SeatRoute::Hand;

    template<class T>
    struct Key {
        float time;
        T value;
        bool still = false;
    };

    // Joined by cubics that rest at the keys that are still, and at both ends, and pass the others.
    template<class T, std::size_t N>
    T track(const std::array<Key<T>, N>& keys, float t) {

        if (t <= keys.front().time) return keys.front().value;
        if (t >= keys.back().time) return keys.back().value;
        std::size_t i = 0;
        while (t > keys[i + 1].time) ++i;
        const auto rate = [&](std::size_t k) {
            if (k == 0 || k + 1 == N || keys[k].still) return T{};
            const float a = keys[k].time - keys[k - 1].time, b = keys[k + 1].time - keys[k].time;
            return ((keys[k + 1].value - keys[k].value) * (a / b) + (keys[k].value - keys[k - 1].value) * (b / a)) * (1.f / (a + b));
        };
        const float h = keys[i + 1].time - keys[i].time, u = (t - keys[i].time) / h, u2 = u * u, u3 = u2 * u;
        return keys[i].value * (2.f * u3 - 3.f * u2 + 1.f) + rate(i) * (h * (u3 - 2.f * u2 + u)) +
               keys[i + 1].value * (3.f * u2 - 2.f * u3) + rate(i + 1) * (h * (u3 - u2));
    }

    struct Turn {
        float time;
        Quat value;
    };

    template<std::size_t N>
    Quat turning(const std::array<Turn, N>& keys, float t) {

        if (t <= keys.front().time) return keys.front().value;
        std::size_t i = 0;
        while (i + 2 < N && t > keys[i + 1].time) ++i;
        return slerp(keys[i].value, keys[i + 1].value, smooth(keys[i].time, keys[i + 1].time, t));
    }

    // From upright to where `up` points, the short way.
    Quat tilt(const Vector3& up) {

        const Vector3 axis(up.z, 0.f, -up.x);
        const float s = axis.length();
        return s < 1e-6f ? Quat{} : Quat::about(axis * (1.f / s), std::atan2(s, up.y));
    }

    // A lean as how far it goes sideways and forwards per metre up.
    Vector3 lean(float left, float ahead) { return {left, 0.f, ahead}; }

    Quat upright(const Vector3& lean, float yaw) { return tilt(lean + Vector3(0.f, 1.f, 0.f)) * Quat::aboutY(yaw); }

    // On both feet, or with the heel up where the leg would be too short.
    Foot standing(const SeatRoute::Stand& stand, const SeatRoute::Body& body, const Vector3& hip) {

        const Vector3 n = normalized(stand.normal), ahead = orthogonal({std::sin(stand.yaw), 0.f, std::cos(stand.yaw)}, n);
        const Quat flat = Quat::fromAxes(cross(n, ahead), n, ahead);
        const Vector3 ball(0.f, 0.f, body.ball);
        const auto raised = [&](float by) {
            Foot f;
            f.turn = flat * Quat::aboutX(by);
            f.ankle = stand.base + flat * (ball + Quat::aboutX(by) * (Vector3(0.f, body.ankle, 0.f) - ball));
            f.bend = by;
            return f;
        };
        const float most = 0.970f * body.leg;
        if (raised(0.f).ankle.distanceTo(hip) <= most) return raised(0.f);
        // Over the ball the ankle goes on a circle, nearest to the hip where it points at it: no higher than that.
        const Vector3 to = flat.inverse() * (hip - stand.base) - ball;
        float lo = 0.f, hi = std::clamp(std::atan2(to.y, -to.z) - std::atan2(body.ankle, body.ball), 0.f, 58.f * kDeg);
        for (int n_ = 0; n_ < 12; ++n_) {
            const float by = 0.5f * (lo + hi);
            if (raised(by).ankle.distanceTo(hip) > most) lo = by;
            else hi = by;
        }
        return raised(hi);
    }

    float ease(float t) {
        t = clamp01(t);
        return t * t * t * (t * (6.f * t - 15.f) + 10.f);
    }

    constexpr float kRibs = 0.006f, kRubber = 0.009f;// on the floor and on the pedals

    // --- when things happen, in seconds
    constexpr float kIn = 1.28f;                       // the right foot is on the floor
    constexpr float kPush = 1.52f, kSit = 2.32f;       // the left one leaves the ground; the hips are in the seat
    constexpr float kPedal = 1.58f, kOnPedal = 2.12f;  // the right foot goes to its pedal
    constexpr float kRest = 2.62f;                     // the left foot is on its rest

}// namespace

SeatRoute::Ground SeatRoute::start() const {

    Ground g;
    g.place.set(c_.sillSide + 0.36f * size_, 0.f, 0.20f);
    g.yaw = -70.f * kDeg;
    return g;
}

Vector3 SeatRoute::hips(float t, const Body& body, const Ground& ground) const {

    const float s = body.size;
    const Vector3 stand = ground.place + ground.up * body.hips;
    const Vector3 seat = c_.hips + Vector3(0.f, 0.10f, 0.12f) * (s - 1.f);
    const float low = ground.place.y;
    return track(std::array<Key<Vector3>, 7>{{{0.f, stand},
                                              {0.35f, stand + Vector3(0.020f, 0.008f, 0.025f) * s},
                                              {0.72f, stand + Vector3(0.012f, 0.018f, 0.000f) * s},
                                              {1.20f, {c_.sillSide + 0.21f * s, 0.920f * s + 0.35f * low, 0.100f}},
                                              {1.60f, {c_.sillSide - 0.08f * s, 0.850f * s, -0.015f}},
                                              {1.95f, {seat.x + 0.070f, seat.y + 0.042f, seat.z + 0.065f}},
                                              {kSit, seat}}},
                 t);
}

Quat SeatRoute::pelvis(float t, const Ground& ground) const {

    const Vector3 up = ground.up * (1.f / std::max(ground.up.y, 0.3f)) - Vector3(0.f, 1.f, 0.f);
    const Vector3 l = track(std::array<Key<Vector3>, 7>{{{0.f, up},
                                                         {0.35f, up + lean(0.030f, 0.020f)},
                                                         {0.72f, up * 0.8f + lean(0.040f, 0.060f)},
                                                         {1.20f, lean(-0.260f, 0.060f)},
                                                         {1.60f, lean(-0.170f, 0.000f)},
                                                         {1.95f, lean(-0.030f, -0.240f)},
                                                         {kSit, lean(0.f, -std::tan(c_.recline + 0.16f))}}},
                            t);
    const float yaw = track(std::array<Key<float>, 6>{{{0.f, ground.yaw}, {0.45f, ground.yaw + 2.f * kDeg}, {1.20f, -56.f * kDeg}, {1.60f, -31.f * kDeg}, {1.95f, -8.f * kDeg}, {kSit, 0.f}}}, t);
    return upright(l, yaw);
}

Vector3 SeatRoute::place(float along, const Ground& ground) const {

    Body usual;
    for (float* x : {&usual.leg, &usual.ankle, &usual.hips, &usual.ball, &usual.heel, &usual.hip}) *x *= size_;
    usual.size = size_;
    return hips(along, usual, ground) - facing(along, ground) * Vector3(0.f, usual.hips, 0.f);
}

Quat SeatRoute::facing(float along, const Ground& ground) const {

    const Quat stands = tilt(ground.up) * Quat::aboutY(ground.yaw);
    return slerp(stands, {}, aboard(along));
}

SeatRoute::Foot SeatRoute::onFace(const Vector3& face, float pitch, const Body& body) const {

    Foot f;
    f.turn = Quat::aboutX(-pitch);
    const Vector3 ahead = f.turn * Vector3(0.f, 0.f, 1.f);
    const float heel = face.y - ahead.y * (body.ball + body.heel);
    const Vector3 contact = face + ahead * (std::max(0.f, c_.floor + kRibs - heel) / std::max(ahead.y, 0.1f));
    f.ankle = contact + f.turn * Vector3(0.f, body.ankle, -body.ball);
    f.knee.set(0.f, 1.f, 0.25f);
    return f;
}

SeatRoute::Foot SeatRoute::rightFoot(float t, const Body& body, const Ground& ground, const Stand& stand, const Controls& controls) const {

    const float s = body.size;
    const auto stood = [&](float at) { return standing(stand, body, hips(at, body, ground) - pelvis(at, ground) * Vector3(body.hip, 0.f, 0.f)); };
    constexpr float leaves = 0.18f;
    if (t <= leaves) {
        Foot f = stood(t);
        f.knee.set(std::sin(stand.yaw), 0.35f * smooth(0.f, leaves, t), std::cos(stand.yaw));
        return f;
    }
    const auto turned = [](float yaw, float pitch) { return Quat::aboutY(yaw * kDeg) * Quat::aboutX(-pitch * kDeg); };
    const float sill = c_.sill + body.ankle, floor = c_.floor + kRibs + body.ankle;
    const Foot from = stood(leaves);
    const Vector3 inside(c_.sillSide - 0.235f, floor, 0.430f);

    // the pedals, and the way from one to the other
    const auto pressed = [&](const Vector3& face, float by) {// it turns about the axle it hangs on
        const Vector3 rubber = Quat::aboutX(-c_.pedalPitch) * Vector3(0.f, kRubber, 0.f);
        return onFace(face + c_.pedalAxle + Quat::aboutX(-vehicle::Buggy::pedalSwing * by) * (rubber - c_.pedalAxle), c_.pedalPitch + vehicle::Buggy::pedalSwing * by, body);
    };
    const Foot gas = pressed(c_.throttle, controls.throttle), stop = pressed(c_.brake, controls.brake);
    Foot pedal = gas;
    const float over = clamp01(controls.over);
    pedal.ankle = mix(gas.ankle, stop.ankle, over) + Vector3(0.f, 0.004f, -0.030f) * (4.f * over * (1.f - over));
    pedal.turn = slerp(gas.turn, stop.turn, over);
    // the knee goes up past the steering wheel's left, dips to the right to get in below it, and comes up behind it
    const float yaw = stand.yaw + wrapPi(ground.yaw - stand.yaw) * smooth(0.10f, 0.42f, t);
    const Vector3 ahead = normalized({std::sin(yaw), 0.35f, std::cos(yaw)});
    const Vector3 knee = mix(mix(ahead, normalized({0.35f, 1.f, 0.30f}), smooth(0.42f, 1.08f, t)), normalized({0.05f, 1.f, 0.25f}), smooth(1.45f, 2.10f, t)) -
                         Vector3(0.75f * smooth(1.48f, 1.76f, t) * smooth(2.45f, 2.12f, t), 0.f, 0.f);
    if (t >= kOnPedal) {
        pedal.knee = knee;
        return pedal;
    }

    Foot f;
    f.holds = t >= kIn && t <= kPedal;
    f.ankle = track(std::array<Key<Vector3>, 9>{{{leaves, from.ankle},
                                                 {0.44f, {c_.sillSide + 0.280f * s, 0.400f, 0.140f}},
                                                 {0.72f, {c_.sillSide + 0.155f * s, sill + 0.040f, 0.190f}},
                                                 {0.92f, {c_.sillSide - 0.040f, sill + 0.055f, 0.250f}},
                                                 {1.12f, {c_.sillSide - 0.200f, floor + 0.080f, 0.345f}},
                                                 {kIn, inside, true},
                                                 {kPedal, inside, true},
                                                 {kOnPedal - 0.16f, pedal.ankle + Vector3(0.060f, 0.012f, -0.060f)},
                                                 {kOnPedal, pedal.ankle}}},
                    t);
    f.turn = turning(std::array<Turn, 7>{{{leaves, from.turn}, {0.44f, turned(-66.f, -8.f)}, {0.72f, turned(-64.f, 12.f)}, {0.92f, turned(-60.f, -4.f)}, {kIn, turned(-52.f, 0.f)}, {kPedal, turned(-52.f, 0.f)}, {kOnPedal, pedal.turn}}}, t);
    f.bend = from.bend * (1.f - smooth(leaves, 0.4f, t));
    f.knee = knee;
    return f;
}

SeatRoute::Foot SeatRoute::leftFoot(float t, const Body& body, const Ground& ground, const Stand& stand) const {

    const float s = body.size;
    const auto stood = [&](float at) { return standing(stand, body, hips(at, body, ground) + pelvis(at, ground) * Vector3(body.hip, 0.f, 0.f)); };
    const Vector3 ahead = normalized({std::sin(stand.yaw), 0.15f, std::cos(stand.yaw)}), out = normalized({0.75f, 1.f, 0.1f});
    if (t <= kPush) {
        Foot f = stood(t);
        // Round the leg and by the front: straight across it would point along the leg on its way, and flip.
        const Vector3 leg = normalized(f.ankle - hips(t, body, ground) - pelvis(t, ground) * Vector3(body.hip, 0.f, 0.f));
        const Vector3 before = orthogonal(ahead, leg), after = orthogonal(out, leg);
        float round = std::atan2(cross(before, after).dot(leg), before.dot(after));
        if ((Quat::about(leg, 0.5f * round) * before).z < 0.f) round -= std::copysign(math::TWO_PI, round);
        f.knee = Quat::about(leg, round * smooth(kPush - 0.45f, kPush, t)) * before;
        return f;
    }
    Foot rest = onFace(c_.footrest, c_.pedalPitch, body);
    rest.knee = {0.12f, 1.f, 0.25f};
    if (t >= kRest) return rest;

    const auto turned = [](float yaw, float pitch) { return Quat::aboutY(yaw * kDeg) * Quat::aboutX(-pitch * kDeg); };
    const float sill = c_.sill + body.ankle;
    const Foot from = stood(kPush);
    Foot f;
    f.holds = false;
    f.ankle = track(std::array<Key<Vector3>, 5>{{{kPush, from.ankle},
                                                 {1.86f, {c_.sillSide + 0.190f * s, sill - 0.040f, 0.290f}},
                                                 {2.10f, {c_.sillSide - 0.020f, sill + 0.100f, 0.310f}},
                                                 {2.34f, {c_.sillSide - 0.225f, sill + 0.010f, 0.405f}},
                                                 {kRest, rest.ankle}}},
                    t);
    f.turn = turning(std::array<Turn, 5>{{{kPush, from.turn}, {1.86f, turned(-42.f, -30.f)}, {2.10f, turned(-24.f, -8.f)}, {2.34f, turned(-8.f, 18.f)}, {kRest, rest.turn}}}, t);
    f.bend = from.bend * (1.f - smooth(kPush, kPush + 0.25f, t));
    f.knee = mix(out, normalized(rest.knee), smooth(2.05f, kRest, t));
    return f;
}

SeatRoute::Hand SeatRoute::onPost() const {

    Hand h;
    const Vector3 along = normalized(c_.postAxis);
    h.bar = c_.post + along * 0.300f;// above the mirror
    h.fingers = orthogonal({-0.30f, 0.f, 1.f}, along);
    h.palm = cross(h.fingers, along);
    h.elbow = {0.45f, -1.f, -0.25f};
    h.radius = c_.postRadius;
    return h;
}

SeatRoute::Hand SeatRoute::onRim(bool left, float angle) const {

    // --- the left hand at nine o'clock and the right one at three, and they stay there
    Hand h;
    const float side = left ? 1.f : -1.f;
    const Vector3 n = normalized(c_.column), top = orthogonal({0.f, 1.f, 0.f}, n);
    const Quat turn = Quat::about(n, angle);
    h.bar = c_.steeringWheel + turn * Vector3(side * c_.steeringWheelRadius, 0.f, 0.f);
    // the fingers go over the rim from outside, a little inwards
    const Quat in = Quat::about(top, -side * 24.f * kDeg);
    h.fingers = turn * (in * (n * -1.f));
    h.palm = turn * (in * Vector3(-side, 0.f, 0.f));
    h.radius = c_.grip;
    // the elbow comes up on the side the wheel is turned to, and goes down on the other
    const float away = clamp01(-side * angle / 1.6f), towards = clamp01(side * angle / 1.6f);
    h.elbow = {side * (0.75f + 0.25f * away - 0.35f * towards), -1.f + 0.75f * away, -0.25f};
    return h;
}

SeatRoute::Pose SeatRoute::at(float along, const Body& body, const Ground& ground, const std::array<Stand, 2>& stands, const Controls& controls) const {

    const float t = std::clamp(along, 0.f, length());
    Pose out;
    out.hips = hips(t, body, ground);
    out.pelvis = pelvis(t, ground);

    const Vector3 up = ground.up * (1.f / std::max(ground.up.y, 0.3f)) - Vector3(0.f, 1.f, 0.f);
    const Vector3 l = track(std::array<Key<Vector3>, 7>{{{0.f, up},
                                                         {0.35f, up + lean(-0.040f, 0.030f)},
                                                         {0.72f, up * 0.8f + lean(-0.110f, 0.080f)},
                                                         {1.20f, lean(-0.500f, 0.120f)},
                                                         {1.60f, lean(-0.340f, 0.120f)},
                                                         {1.95f, lean(-0.090f, -0.040f)},
                                                         {kSit, lean(0.f, -std::tan(c_.recline))}}},
                            t);
    const float yaw = track(std::array<Key<float>, 6>{{{0.f, ground.yaw}, {0.45f, ground.yaw + 6.f * kDeg}, {1.20f, -46.f * kDeg}, {1.60f, -24.f * kDeg}, {1.95f, -6.f * kDeg}, {kSit, 0.f}}}, t);
    out.chest = upright(l, yaw);
    // it looks where the feet go, and up when it sits
    const float gaze = track(std::array<Key<float>, 5>{{{0.f, ground.yaw}, {0.50f, -62.f * kDeg}, {1.20f, -36.f * kDeg}, {1.80f, -6.f * kDeg}, {kRest, 0.f}}}, t);
    const float down = track(std::array<Key<float>, 6>{{{0.f, 0.f}, {0.45f, 30.f * kDeg}, {1.10f, 26.f * kDeg}, {1.60f, 20.f * kDeg}, {2.05f, 14.f * kDeg}, {kRest, 0.f}}}, t);
    out.head = tilt(l * 0.45f * (1.f - smooth(1.6f, kSit, t)) + up * 0.55f * (1.f - aboard(t)) + Vector3(0.f, 1.f, 0.f)) * Quat::aboutY(gaze) * Quat::aboutX(down);

    out.foot = {leftFoot(t, body, ground, stands[0]), rightFoot(t, body, ground, stands[1], controls)};

    // --- the hands: the left one holds on to the post until the body sits
    // it comes and goes along the fingers, a little off the palm
    const auto off = [&](const Hand& h, float by) { return (h.fingers * -0.100f - h.palm * 0.035f) * (body.size * by); };
    const auto reach = [&](Hand h, float p) {
        h.bar += off(h, 1.f - smooth(0.66f, 0.98f, p) + 1.1f * smooth(0.80f, 0.45f, p));
        h.come = ease(p / 0.86f);
        h.turned = ease((p - 0.06f) / 0.80f);
        h.close = smooth(0.88f, 1.f, p);
        h.holds = p >= 1.f;
        return h;
    };
    const auto between = [](float from, float to, float x) { return clamp01((x - from) / (to - from)); };
    const Hand wheel = onRim(true, controls.steeringWheel);
    if (const float p = between(1.92f, 2.42f, t); p <= 0.f) {
        out.hand[0] = reach(onPost(), between(0.08f, 0.66f, t));
    } else {
        const Hand post = onPost();
        Hand h = wheel;
        const float u = ease(p);
        h.bar = mix(post.bar + off(post, smooth(0.02f, 0.30f, p)), wheel.bar + off(wheel, 1.f - smooth(0.68f, 0.97f, p)), u);
        const Quat a = Quat::fromAxes(post.palm, post.fingers, cross(post.palm, post.fingers)), b = Quat::fromAxes(wheel.palm, wheel.fingers, cross(wheel.palm, wheel.fingers));
        const Quat q = slerp(a, b, u);
        h.palm = q * Vector3(1.f, 0.f, 0.f);
        h.fingers = q * Vector3(0.f, 1.f, 0.f);
        h.elbow = mix(post.elbow, wheel.elbow, u);
        h.radius = mix(post.radius, wheel.radius, u);
        h.close = 1.f - smooth(0.f, 0.10f, p) * (1.f - smooth(0.88f, 1.f, p));
        h.come = h.turned = 1.f;
        h.holds = p >= 1.f;
        out.hand[0] = h;
    }
    out.hand[1] = reach(onRim(false, controls.steeringWheel), between(0.90f, 1.54f, t));
    return out;
}
