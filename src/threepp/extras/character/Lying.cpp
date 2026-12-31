#include "Lying.hpp"

#include "Track.hpp"

using namespace threepp;
using namespace threepp::character;

namespace {

    // Half as thick and half as wide as what lies on the ground, for a person of 1.78 m.
    float over(float rolled, float front, float back, float side) {
        const float c = std::cos(rolled), s = std::sin(rolled), b = c > 0.f ? front : back;
        return std::sqrt(side * side * s * s + b * b * c * c);
    }

    constexpr float kKnee = 0.066f, kLeg = 0.8530f;

}// namespace

float Lying::height(float rolled) { return over(rolled, 0.130f, 0.122f, 0.170f); }

void Lying::begin(const HeldBody& body) {

    body_ = body;
    for (auto& b : busy_) b.reset(0.f);
    was_ = 0.f;
}

HeldPose Lying::update(float dt, float down, float rolled, const CrawlGait::Place& place, const HeldPose& low, const CrawlGait::World& world) {

    time_ += dt;
    const float s = body_.size, spin = dt > 0.f ? wrapPi(rolled - was_) / dt : 0.f;
    was_ = rolled;
    const Quat heading = Quat::aboutY(place.yaw), back = heading.inverse();
    const auto local = [&](const Vector3& p) { return back * (p - place.position) * (1.f / s); };
    const auto scene = [&](const Vector3& p) { return place.position + heading * (p * s); };
    const auto ground = [&](float x, float z) { return local(world.ground(scene({x, 0.f, z}))).y; };
    constexpr float kHips = CrawlGait::kHipsBack, kChest = kHips + 0.38f;

    HeldBody b = body_;// of the usual size
    for (float* x : {&b.hips, &b.thigh, &b.calf, &b.ankle, &b.ball, &b.halfWidth, &b.arm, &b.shoulder, &b.trunk}) *x /= s;
    b.size = 1.f;

    const float c = std::cos(rolled), n = std::sin(rolled), front = smooth(0.f, 0.35f, c);// n > 0: on its left side

    // --- the arms: beside the shoulders or along the sides while it rests, in front of the chest while it rolls; the
    // one it rolls over goes first
    float tuck[2];
    for (int i = 0; i < 2; ++i) {
        const bool under = (i == 0) == (n > 0.f);
        const float off = std::asin(std::min(std::abs(n), 1.f)) / kDeg;
        const float turned = std::abs(c) < 0.02f ? 1.f : under ? smooth(4.f, 32.f, off) : smooth(14.f, 62.f, off);
        busy_[i].step(std::abs(spin) > 0.25f ? 1.f : 0.f, 9.f, dt);
        tuck[i] = std::max(turned, clamp01(busy_[i].value));
    }
    const float tucked = 0.5f * (tuck[0] + tuck[1]), lifts = std::max(tuck[0], tuck[1]);// an arm that goes under the chest lifts it

    // --- the trunk, along the ground
    const float gHips = ground(0.f, kHips), gChest = ground(0.f, kChest);
    const float slant = std::clamp(std::atan2(ground(0.17f, 0.f) - ground(-0.17f, 0.f), 0.34f), -0.6f, 0.6f);
    const float breath = 0.0035f * std::sin(1.55f * time_);
    const float hipsUp = height(rolled), chestUp = over(rolled, mix(0.150f, 0.208f, lifts), 0.135f, mix(0.200f, 0.246f, lifts)) + breath;
    const float tilt = std::asin(std::clamp((gChest + chestUp - gHips - hipsUp) / 0.38f, -0.7f, 0.7f));
    const float round = (slant - rolled) / kDeg, behind = std::clamp(4.f * spin, -11.f, 11.f);// the hips a little after the shoulders

    const float u = down, first = 1.f - smooth(0.f, 0.4f, u);
    const auto way = [&](float from, float t, float middle, float to) { return Track<float>{{0.f, from}, {t, middle}, {1.f, to}}(u); };
    Vector3 pelvis(way(low.pelvis.x / kDeg, 0.52f, 73.f, 90.f), first * low.pelvis.y / kDeg, first * low.pelvis.z / kDeg + round + behind);
    pelvis.z += Track<float>{{0.f, 0.f}, {0.28f, -6.f}, {0.62f, 6.f}, {0.92f, 0.f}}(u);// one knee after the other
    const Vector3 chest(way(low.chest.x / kDeg, 0.50f, 66.f, 90.f + 5.f * tucked), first * low.chest.y / kDeg, first * low.chest.z / kDeg + round);
    const Vector3 head(way(low.head.x / kDeg, 0.45f, 42.f, 90.f - 44.f * front * (1.f - tucked) + 12.f * tucked + 6.f * (1.f - front) * (1.f - tucked)), first * low.head.y / kDeg,
                       first * low.head.z / kDeg + round);
    const Quat tips = Quat::aboutX(-tilt * smooth(0.35f, 1.f, u));
    const auto turn = [&](const Vector3& a) { return tips * Quat::aboutY(a.y * kDeg) * Quat::aboutZ(a.z * kDeg) * Quat::aboutX(a.x * kDeg); };
    const Quat P = turn(pelvis), C = turn(chest);

    const Vector3 from = local(low.hips);
    const Vector3 hips(first * from.x, Track<float>{{0.f, from.y}, {0.46f, gHips + 0.27f}, {0.76f, gHips + 0.158f}, {1.f, gHips + hipsUp}}(u), mix(from.z, kHips, smooth(0.f, 0.6f, u)));

    HeldPose out;
    out.tilt = tips;
    out.pelvis = pelvis * kDeg;
    out.chest = chest * kDeg;
    out.head = head * kDeg;
    out.hips = scene(hips);
    out.look = mix(1.f, front * (1.f - tucked), smooth(0.f, 1.f, u));

    // --- the legs, out straight; on the way there the knees slide back as the hips come down between them
    const Quat about = Quat::aboutZ((round + behind) * kDeg);
    const Vector3 belly = about * Vector3(0.f, -1.f, 0.f);
    for (int i = 0; i < 2; ++i) {
        const float side = i == 0 ? 1.f : -1.f;
        const auto& was = low.foot[i];
        auto& f = out.foot[i];
        const Vector3 hip = hips + P * Vector3(side * b.halfWidth, 0.f, 0.f);
        const Vector3 off = about * Vector3(side * mix(0.115f, 0.056f, smooth(0.f, 0.7f, std::abs(n))), 0.f, 0.f);
        const float floor = ground(off.x, kHips - 0.85f);
        const float up = floor + std::max(over(rolled, 0.140f, 0.094f, 0.115f) + off.y, 0.080f), drop = hip.y - up;
        const Vector3 lies(off.x, up, hip.z - std::sqrt(std::max(kLeg * kLeg - drop * drop, 0.f)));

        const auto slides = [&](float h) {// the ankle, with the hip that high over a knee on the ground
            const float over_ = std::min(std::abs(h - kKnee), b.thigh);
            return std::sqrt(b.thigh * b.thigh - over_ * over_) + 0.985f * b.calf;
        };
        const Vector3 at = local(was.ankle), hipWas = from + back * (heading * (Quat::aboutZ(low.pelvis.z) * Vector3(side * b.halfWidth, 0.f, 0.f)));
        const float extra = at.z - (hipWas.z - slides(hipWas.y - ground(at.x, hipWas.z)));
        const Vector3 kneels(mix(at.x, off.x, smooth(0.f, 0.9f, u)), mix(at.y, up, smooth(0.f, 0.9f, u)), hip.z - slides(hip.y - ground(hip.x, hip.z)) + extra * (1.f - smooth(0.f, 0.5f, u)));
        const Vector3 ankle = mix(kneels, lies, smooth(0.72f, 1.f, u));
        const Quat foot = Quat::aim(hip - ankle, belly) * Quat::aboutY(side * mix(16.f, 4.f, front) * (1.f - 0.7f * tucked) * kDeg) * Quat::aboutX(mix(26.f, 54.f, smooth(-0.8f, 0.8f, c)) * kDeg);
        f.ankle = scene(ankle);
        f.turn = slerp(was.turn, heading * foot, smooth(0.f, 0.9f, u));
        f.knee = normalized(mix(was.knee, belly + about * Vector3(0.12f * side, 0.f, 0.f), smooth(0.f, 0.8f, u)));
        f.bend = mix(was.bend, 24.f * kDeg * smooth(0.2f, 0.9f, c), u);
        f.base = scene({ankle.x, floor, ankle.z});
        f.pitch = -90.f * kDeg;
        f.yaw = place.yaw;
        f.holds = u < 0.1f && was.holds;
    }

    // --- the arms
    const Vector3 mid = hips + (shoulderAt(b, true, P, C) + shoulderAt(b, false, P, C)) * 0.5f;
    for (int i = 0; i < 2; ++i) {
        const float side = i == 0 ? 1.f : -1.f, t = tuck[i];
        const auto& was = low.hand[i];
        auto& h = out.hand[i];
        const auto round_ = [&](const Vector3& v) { return Vector3(v.x * side, v.y, v.z); };
        const Vector3 shoulder = hips + shoulderAt(b, i == 0, P, C);

        // on its front: the hands on the ground beside the shoulders
        Vector3 wrist, fingers, palm, elbow;
        const float z = kHips + 0.475f + 0.17f, x = 0.31f * side;
        const Vector3 flat = round_({1.f, -0.55f, 0.10f});
        const auto p = pressed(b, {x, ground(x, z), z}, normalized({-0.12f * side, 0.f, 1.f}), {0.f, -1.f, 0.f}, shoulder, C * flat, 0.038f, 60.f * kDeg);
        // on its back: along the sides
        const Vector3 beside = shoulder + C * round_({0.15f, -0.49f, -0.07f});
        const Vector3 rests(beside.x, std::max(beside.y, ground(beside.x, beside.z) + 0.045f), beside.z);
        const Quat onFront = Quat::aim(p.fingers, p.palm), onBack = Quat::aim(C * round_({0.f, -1.f, 0.f}), C * round_({-0.5f, 0.f, -0.87f}));
        // and in front of the chest; on the way there the elbow goes along the ribs, not under them
        const auto own = [&](const Vector3& v) { return round_(C.inverse() * v); };
        const Vector3 folds(-0.10f, -0.12f, 0.170f), along(-0.05f, -1.f, 0.f);
        Track<Vector3> way{{0.f, own((c > 0.f ? p.wrist : rests) - shoulder)}}, out_{{0.f, c > 0.f ? Vector3(1.f, -0.55f, 0.10f) : Vector3(1.f, 0.f, -0.30f)}};
        if (c > 0.f) {
            way.add(0.3f, {0.15f, -0.11f, 0.125f});
            way.add(0.6f, {0.02f, -0.16f, 0.155f});
            out_.add(0.3f, {0.5f, -1.f, -0.3f});
            out_.add(0.6f, {0.2f, -1.f, -0.2f});
        } else {
            way.add(0.45f, {0.13f, -0.30f, 0.20f});
            out_.add(0.45f, {0.6f, -0.8f, 0.f});
        }
        way.add(1.f, folds);
        out_.add(1.f, along);
        elbow = out_(t);
        wrist = shoulder + C * round_(way(t));
        const Quat folded = slerp(eased(b, way(t), elbow), Quat::aim({-0.35f, 0.92f, 0.05f}, {-0.90f, -0.25f, -0.35f}), 0.65f);
        const Quat hand = slerp(c > 0.f ? onFront : onBack, Quat::aim(C * round_(folded * Vector3(0.f, 1.f, 0.f)), C * round_(folded * Vector3(0.f, 0.f, 1.f))), t);
        fingers = hand * Vector3(0.f, 1.f, 0.f);
        palm = hand * Vector3(0.f, 0.f, 1.f);
        // off the ground by as much as the fingers and the edge of the hand hang below it
        const float hangs = std::max(-fingers.y, 0.f) * 0.150f + std::abs(cross(palm, fingers).y) * 0.040f;
        wrist.y = std::max(wrist.y, ground(wrist.x, wrist.z) + std::max(0.038f, 0.012f + hangs));
        // lifted off the ground it may be too near the shoulder for the elbow: then it goes further out along the ground
        const float least = 0.335f * b.arm, drop = wrist.y - shoulder.y;
        const Vector3 aside(wrist.x - shoulder.x, 0.f, wrist.z - shoulder.z);
        if (const float gone = aside.length(), wants = std::sqrt(std::max(least * least - drop * drop, 0.f)); gone > 1e-4f) {
            const Vector3 further = aside * (0.5f * (gone + wants + std::hypot(gone - wants, 0.02f)) / gone);
            wrist.x = shoulder.x + further.x;
            wrist.z = shoulder.z + further.z;
        }

        // from where they were on hands and knees, one after the other
        const float moves = smooth(0.04f + 0.20f * static_cast<float>(i), 0.34f + 0.20f * static_cast<float>(i), u);
        h.wrist = scene(mix(local(was.wrist), wrist, moves) + Vector3(0.f, 0.05f * std::sin(math::PI * moves), 0.f));
        const Quat q = slerp(Quat::aim(round_(was.fingers), round_(was.palm)), Quat::aim(fingers, palm), moves);
        h.fingers = round_(q * Vector3(0.f, 1.f, 0.f));
        h.palm = round_(q * Vector3(0.f, 0.f, 1.f));
        h.elbow = mix(was.elbow, elbow, moves);
        h.come = h.turned = 1.f;
        h.raise = 0.f;
        h.reach = mix(was.reach, 10.f * t, moves);
        h.curl = mix(was.curl, mix(0.14f, 0.75f, t), moves);
        h.holds = u < 1.f || (t <= 0.f && c > 0.f);
    }
    return out;
}
