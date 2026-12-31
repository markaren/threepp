#include "CrawlGait.hpp"

#include "Track.hpp"

using namespace threepp;
using namespace threepp::character;

namespace {

    // Lengths of a person of 1.78 m.
    constexpr float kKnee = 0.066f;     // the joint over the ground it kneels on
    constexpr float kWrist = 0.046f;    // the same of a hand that lies flat
    constexpr float kInstep = 0.140f;   // the ankle over the ground the toes trail on
    constexpr float kToes = 24.f;       // degrees they give
    constexpr float kPointed = 54.f;    // degrees, the toes from square to the shin

    float share(float a, float b, float t) { return smooth(a, b, t); }

}// namespace

Vector3 CrawlGait::neutral(int i, const Place& p) const {

    const float side = i % 2 == 0 ? 1.f : -1.f;
    const Vector3 at = i < 2 ? Vector3(0.185f * side, 0.f, 0.275f) : Vector3(0.105f * side, 0.f, kHipsBack + 0.03f);
    return p.position + Quat::aboutY(p.yaw) * (at * body_.size);
}

float CrawlGait::lift(int i) const {

    const auto& l = limb_[i];
    if (l.planted) return 0.f;
    const float s = std::sin(math::PI * std::pow(l.progress, 0.85f));
    return (i < 2 ? 0.055f : 0.024f) * s * body_.size;
}

void CrawlGait::begin(const Place& place, const std::array<HeldStand, 2>& stands, const HeldBody& body, const World& world) {

    body_ = body;
    place_ = place;
    stands_ = stands;
    down_ = 0.f;
    phase_ = 0.f;
    idle_ = true;
    for (int i = 0; i < 4; ++i) {
        auto& l = limb_[i];
        l = {};
        l.base = l.from = l.to = world.ground(neutral(i, place));
        l.yaw = l.fromYaw = l.toYaw = place.yaw;
    }
    for (auto& t : trails_) t.reset(place.position.y);
    const auto along = [&](int i) { return (Quat::aboutY(place.yaw).inverse() * (stands[i].base - place.position)).z; };
    back_ = along(0) < along(1) ? 0 : 1;
}

void CrawlGait::rest(const Place& place, const World& world) {

    place_ = place;
    idle_ = true;
    for (int i = 0; i < 4; ++i) {
        auto& l = limb_[i];
        l = {};
        l.base = l.from = l.to = world.ground(neutral(i, place));
        l.yaw = l.fromYaw = l.toYaw = place.yaw;
    }
}

void CrawlGait::step(float dt, float speed, bool goes, const World& world) {

    const float s = body_.size, v = speed / std::sqrt(s);
    const float rate = (0.72f + 0.72f * std::min(v, 1.6f)) / std::sqrt(s), beta = std::clamp(0.66f - 0.07f * v, 0.55f, 0.66f), period = 1.f / rate;
    const auto off = [&](int i) {
        const Vector3 d = neutral(i, place_) - limb_[i].base;
        return std::hypot(d.x, d.z) / s;
    };
    // a hand and the knee across from it go together, the knee a little later
    constexpr float kOffset[4] = {0.f, 0.5f, 0.5f - 0.05f, 1.f - 0.05f};
    const auto own = [&](int i) { return fract(phase_ + kOffset[i]); };

    bool astray = false;
    for (int i = 0; i < 4; ++i) astray = astray || !limb_[i].planted || off(i) > 0.05f;
    if (!goes && !astray) {
        idle_ = true;
        return;
    }
    if (idle_) {// the pair that is further behind goes first
        idle_ = false;
        const auto behind = [&](int hand, int knee) {
            const Place soon = world.ahead(0.4f);
            return limb_[hand].base.distanceTo(neutral(hand, soon)) + limb_[knee].base.distanceTo(neutral(knee, soon));
        };
        phase_ = fract((behind(HandL, KneeR) >= behind(HandR, KneeL) ? beta : beta + 0.5f) - 0.01f);
    }
    phase_ = fract(phase_ + dt * rate);

    for (int i = 0; i < 4; ++i) {
        auto& l = limb_[i];
        const float o = own(i);
        if (l.planted) {
            if (o < beta || (!goes && off(i) < 0.03f)) continue;
            l.planted = false;
            l.from = l.base;
            l.fromYaw = l.yaw;
            l.start = o;
            l.progress = 0.f;
            l.to = l.base;
            l.toYaw = l.yaw;
        }
        const bool down = o < l.start - 0.02f;
        l.progress = down ? 1.f : clamp01((o - l.start) / (1.f - l.start));
        const float left = down ? 0.f : (1.f - l.progress) * (1.f - l.start) * period;
        if (l.progress < 0.85f) {
            const Place lands = world.ahead(left), over = world.ahead(left + 0.5f * beta * period);
            const Vector3 here = neutral(i, lands);
            Vector3 further = neutral(i, over) - here;
            further.y = 0.f;
            if (const float far = further.length(), most = 0.22f * s; far > most) further = further * (most / far);
            const Vector3 to = world.ground(here + further);
            const float follow = l.progress <= 0.f ? 1.f : approach(20.f, dt);
            l.to = mix(l.to, to, follow);
            l.toYaw = l.toYaw + wrapPi(over.yaw - l.toYaw) * follow;
        }
        const float t = l.progress, e = t * t * (3.f - 2.f * t);
        l.base = mix(l.from, l.to, e);
        l.yaw = l.fromYaw + wrapPi(l.toYaw - l.fromYaw) * e;
        if (down) {
            l.to.y = world.ground(l.to).y;
            l.base = l.to;
            l.planted = true;
            if (world.touches) world.touches(i, l.base);
        }
    }
}

HeldPose CrawlGait::crawls(const World& world) {

    const float s = body_.size;
    const Quat heading = Quat::aboutY(place_.yaw), back = heading.inverse();
    HeldPose out;

    // --- the hips over the knees, each as high as its thigh is long
    const auto local = [&](const Vector3& p) { return back * (p - place_.position); };
    const float legs = local(limb_[KneeL].base).z - local(limb_[KneeR].base).z, arms = local(limb_[HandL].base).z - local(limb_[HandR].base).z;
    out.pelvis.y = std::clamp(-0.55f * legs / s, -0.17f, 0.17f);
    out.chest.y = std::clamp(-0.45f * arms / s, -0.17f, 0.17f);
    Vector3 hips = place_.position + heading * Vector3(0.f, 0.f, kHipsBack * s);
    const Vector3 aside = heading * (Quat::aboutY(out.pelvis.y) * Vector3(body_.halfWidth, 0.f, 0.f));
    const auto over = [](float length, const Vector3& a, const Vector3& b, float most) {
        const float d = std::min(std::hypot(a.x - b.x, a.z - b.z), most * length);
        return std::sqrt(length * length - d * d);
    };
    float high[2];
    Vector3 knee[2];
    for (int i = 0; i < 2; ++i) {
        knee[i] = limb_[KneeL + i].base + Vector3(0.f, kKnee * s + lift(KneeL + i), 0.f);
        high[i] = knee[i].y + over(body_.thigh, hips + aside * (i == 0 ? 1.f : -1.f), knee[i], 0.75f);
    }
    out.pelvis.z = std::asin(std::clamp((high[0] - high[1]) / (2.f * body_.halfWidth), -0.17f, 0.17f));
    hips.y = 0.5f * (high[0] + high[1]);

    // --- the shoulders over the hands, on arms that are nearly straight
    const Vector3 chest = place_.position + heading * Vector3(0.f, 0.f, (kHipsBack + 0.47f) * s);
    const Vector3 out_ = heading * (Quat::aboutY(out.chest.y) * Vector3(body_.shoulder, 0.f, 0.f));
    float tall[2];
    for (int i = 0; i < 2; ++i) {
        const auto& l = limb_[HandL + i];
        tall[i] = l.base.y + kWrist * s + over(0.965f * body_.arm, chest + out_ * (i == 0 ? 1.f : -1.f), l.base, 0.75f);
        // on its way through the air a hand hangs from the shoulder, it does not lift it
        const auto& other = limb_[HandR - i];
        if (!l.planted) tall[i] = mix(tall[i], other.base.y + kWrist * s + over(0.965f * body_.arm, chest - out_ * (i == 0 ? 1.f : -1.f), other.base, 0.75f), 0.7f * std::sin(math::PI * l.progress));
    }
    out.chest.z = 0.5f * std::asin(std::clamp((tall[0] - tall[1]) / (2.f * body_.shoulder), -0.17f, 0.17f));
    const float rise = std::asin(std::clamp((0.5f * (tall[0] + tall[1]) - hips.y) / body_.trunk, -0.6f, 0.6f));
    const float breath = std::sin(1.55f * time_);
    out.chest.x = 0.5f * math::PI - rise + 0.6f * breath * kDeg;
    out.pelvis.x = out.chest.x - 5.f * kDeg;
    out.head = {out.chest.x - 47.f * kDeg, 0.5f * out.chest.y, 0.4f * out.chest.z};
    out.hips = hips;

    // --- shins and feet trail behind the knees
    for (int i = 0; i < 2; ++i) {
        const auto& l = limb_[KneeL + i];
        auto& f = out.foot[i];
        const Quat pelvis = heading * Quat::aboutY(out.pelvis.y) * Quat::aboutZ(out.pelvis.z);
        const Vector3 hip = hips + pelvis * Vector3(i == 0 ? body_.halfWidth : -body_.halfWidth, 0.f, 0.f);
        const Vector3 at = hip + normalized(knee[i] - hip, {0.f, -1.f, 0.f}) * body_.thigh;
        const float side = i == 0 ? 1.f : -1.f;
        const Vector3 behind = Quat::aboutY(l.yaw - 3.f * side * kDeg) * Vector3(0.f, 0.f, -1.f);
        // over the edge of something the foot does not come up at once
        trails_[i].step(world.ground(at + behind * body_.calf).y, 16.f, dt_);
        const float floor = trails_[i].value;
        const float sink = std::clamp((at.y - floor - (kInstep * s + 0.6f * lift(KneeL + i))) / body_.calf, -0.7f, 0.7f);
        f.ankle = at + (behind * std::sqrt(1.f - sink * sink) - Vector3(0.f, sink, 0.f)) * body_.calf;
        f.turn = Quat::aim(at - f.ankle, {0.f, -1.f, 0.f}) * Quat::aboutX(kPointed * kDeg);
        f.bend = kToes * kDeg;
        f.knee = back * orthogonal(at - hip, normalized(f.ankle - hip));
        f.base = Vector3(f.ankle.x, floor, f.ankle.z);
        f.pitch = -90.f * kDeg;
        f.yaw = l.yaw;
        f.holds = l.planted;
    }

    // --- the hands: flat, their heels coming up first as the shoulder passes them
    const Quat pelvis = heading * Quat::aboutY(out.pelvis.y) * Quat::aboutZ(out.pelvis.z) * Quat::aboutX(out.pelvis.x);
    const Quat trunk = heading * Quat::aboutY(out.chest.y) * Quat::aboutZ(out.chest.z) * Quat::aboutX(out.chest.x);
    for (int i = 0; i < 2; ++i) {
        const auto& l = limb_[HandL + i];
        auto& h = out.hand[i];
        const float side = i == 0 ? 1.f : -1.f, air = l.planted ? 0.f : std::sin(math::PI * l.progress);
        // it turns on the spot rather than further inwards than a forearm goes
        const float turned = std::clamp(side * wrapPi(l.yaw - place_.yaw) + 6.f * kDeg, -8.f * kDeg, 40.f * kDeg);
        const Vector3 ahead = Quat::aboutY(turned) * Vector3(0.f, 0.f, 1.f);
        const auto toScene = [&](const Vector3& v) { return heading * Vector3(v.x * side, v.y, v.z); };
        h.elbow = {0.85f, -1.f, 0.05f};
        const Vector3 knuckles = l.base + Quat::aboutY(l.yaw) * Vector3(0.f, 0.f, 0.088f * s) + Vector3(0.f, lift(HandL + i), 0.f);
        const auto p = pressed(body_, knuckles, toScene(ahead), {0.f, -1.f, 0.f}, hips + shoulderAt(body_, i == 0, pelvis, trunk), trunk * Vector3(h.elbow.x * side, h.elbow.y, h.elbow.z), 0.040f,
                               mix(60.f, 34.f, air) * kDeg);
        h.wrist = p.wrist;
        const auto own = [&](const Vector3& v) {
            const Vector3 b = back * v;
            return Vector3(b.x * side, b.y, b.z);
        };
        h.fingers = own(p.fingers);
        h.palm = own(p.palm);
        h.come = h.turned = 1.f;
        h.raise = 0.f;
        h.reach = 2.f + 20.f * std::max(local(l.base).z / s - local(chest).z / s, 0.f);
        h.curl = 0.06f + 0.16f * air;
        h.holds = l.planted;
    }
    return out;
}

// On the way: one foot goes back and kneels, the other one follows, and then both hands go down.
HeldPose CrawlGait::between(float u, const HeldPose& low) const {

    const float s = body_.size;
    const Quat heading = Quat::aboutY(place_.yaw), back = heading.inverse();
    const auto local = [&](const Vector3& p) { return back * (p - place_.position) * (1.f / s); };
    const auto scene = [&](const Vector3& p) { return place_.position + heading * (p * s); };
    const Vector3 end = local(low.hips);
    constexpr float kKneels = 0.40f, kBoth = 0.70f, kHands = 0.96f;
    HeldPose out = low;

    // --- the trunk
    const float ground = 0.5f * (local(stands_[0].base).y + local(stands_[1].base).y);
    const Track<Vector3> hips{{0.f, {0.f, ground + body_.hips / s - 0.004f, 0.f}}, {0.24f, {0.f, ground + 0.72f, -0.12f}}, {kKneels, {0.f, end.y + 0.03f, -0.20f}}, {kBoth, {0.f, end.y + 0.01f, -0.20f}}, {1.f, end}};
    const float p = low.pelvis.x / kDeg, c = low.chest.x / kDeg, h = low.head.x / kDeg;
    const Track<float> pelvis{{0.f, 4.f}, {0.24f, 17.f}, {kKneels, 12.f}, {kBoth, 24.f}, {kHands, p - 4.f}, {1.f, p}};
    const Track<float> chest{{0.f, 4.f}, {0.24f, 28.f}, {kKneels, 24.f}, {kBoth, 44.f}, {kHands, c}, {1.f, c}};
    const Track<float> head{{0.f, 6.f}, {0.24f, 26.f}, {kBoth, 34.f}, {kHands, h + 4.f}, {1.f, h}};
    const float last = share(0.84f, 1.f, u);
    out.pelvis = Vector3(pelvis(u) * kDeg, low.pelvis.y * last, low.pelvis.z * last);
    out.chest = Vector3(chest(u) * kDeg, low.chest.y * last, low.chest.z * last);
    out.head = Vector3(head(u) * kDeg, low.head.y * last, low.head.z * last);
    Vector3 at = hips(u);

    // once it kneels, the hips are as high as that thigh
    const float side = back_ == 0 ? 1.f : -1.f;
    const Vector3 knee = local(limb_[KneeL + back_].base) + Vector3(0.f, kKnee, 0.f);
    {
        const float l = body_.thigh / s, dx = at.x + side * body_.halfWidth / s - knee.x, dz = at.z - knee.z;
        const float over = knee.y + std::sqrt(std::max(l * l - dx * dx - dz * dz, 0.1f * l * l));
        at.y = mix(at.y, over, share(0.28f, kKneels, u) * (1.f - last));
    }
    out.hips = scene(at);

    // --- the feet
    for (int i = 0; i < 2; ++i) {
        const bool first = i == back_;
        const float out_ = i == 0 ? 1.f : -1.f;
        const float leaves = first ? 0.05f : kKneels + 0.02f, lands = first ? kKneels : kBoth;
        const auto& stand = stands_[i];
        auto& f = out.foot[i];
        const Vector3 from = local(stand.base) + Vector3(0.f, body_.ankle / s, 0.f), to = local(low.foot[i].ankle);
        const float t = clamp01((u - leaves) / (lands - leaves));
        if (u >= lands) {// where it trails, and the knee where it kneels
            const Vector3 hip = at + Quat::aboutZ(out.pelvis.z) * Vector3(out_ * body_.halfWidth / s, 0.f, 0.f);
            const Vector3 on = local(limb_[KneeL + i].base) + Vector3(0.f, kKnee, 0.f);
            f.knee = orthogonal(on - hip, normalized(to - hip));
            continue;
        }
        const Quat flat = Quat::aboutY(stand.yaw);
        const float raised = first ? 0.05f : 0.10f;
        Track<Vector3> way{{0.f, from}, {0.55f, mix(from, to, first ? 0.62f : 0.50f) + Vector3(0.f, raised, 0.f)}, {1.f, to}};
        const Vector3 ankle = way(t);
        f.ankle = scene(ankle);
        f.turn = slerp(flat, low.foot[i].turn, first ? share(0.f, 1.f, t) : share(0.05f, 0.95f, t));
        f.bend = std::max(std::sin(math::PI * clamp01(1.4f * t)) * 40.f * (first ? 1.f : 0.6f), kToes * share(0.4f, 1.f, t)) * kDeg;
        const Vector3 kneels = low.foot[i].knee;
        f.knee = normalized(mix(Vector3(0.12f * out_, 0.f, 1.f), kneels, share(0.45f, 1.f, t)));
        f.holds = t <= 0.f;
        f.base = t <= 0.f ? stand.base : f.ankle - Vector3(0.f, body_.ankle, 0.f);
        f.yaw = stand.yaw;
        f.pitch = -90.f * kDeg * t;
    }

    // --- the hands
    for (int i = 0; i < 2; ++i) {
        auto& a = out.hand[i];
        const float late = i == back_ ? 0.f : 0.03f;
        const float come = share(0.52f + late, kHands - 0.03f + late, u);
        a.come = come;
        a.turned = share(0.60f + late, kHands - 0.03f + late, u);
        a.wrist = a.wrist + Vector3(0.f, 0.10f * s * (1.f - come), 0.f);
        a.holds = come >= 1.f;
        a.curl = mix(0.25f, a.curl, come);
    }
    return out;
}

HeldPose CrawlGait::update(float dt, float down, const Place& place, float speed, bool goes, const World& world) {

    time_ += dt;
    dt_ = dt;
    place_ = place;
    if (down >= 1.f) {
        step(dt, speed, goes, world);
    } else if (down_ >= 1.f) {// up again: the feet will be under it, the one that is further ahead comes first
        const auto along = [&](int i) { return (Quat::aboutY(place.yaw).inverse() * (limb_[KneeL + i].base - place.position)).z; };
        back_ = along(0) < along(1) ? 0 : 1;
        for (int i = 0; i < 2; ++i) {
            const float side = i == 0 ? 1.f : -1.f;
            stands_[i].base = world.ground(place.position + Quat::aboutY(place.yaw) * (Vector3(0.10f * side, 0.f, i == back_ ? -0.03f : 0.08f) * body_.size));
            stands_[i].yaw = place.yaw + side * 11.f * kDeg;
        }
        idle_ = true;
    }
    if (down < 1.f) {// what was on its way still comes down
        for (auto& l : limb_) {
            if (l.planted) continue;
            l.progress = std::min(1.f, l.progress + dt / 0.22f);
            const float e = l.progress * l.progress * (3.f - 2.f * l.progress);
            l.base = mix(l.from, l.to, e);
            l.yaw = l.fromYaw + wrapPi(l.toYaw - l.fromYaw) * e;
            l.planted = l.progress >= 1.f;
        }
    }
    down_ = down;
    const auto low = crawls(world);
    return down >= 1.f ? low : between(down, low);
}
