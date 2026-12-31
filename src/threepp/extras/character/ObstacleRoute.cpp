#include "ObstacleRoute.hpp"

#include <utility>

using namespace threepp;
using namespace threepp::character;

namespace {

    constexpr float kHips = 0.945f;    // of one who stands
    constexpr float kHops = 0.66f;     // from there on it jumps to get up
    constexpr float kFalls = 11.f;     // m/s2, a little quicker than the world's

    Vector3 mirror(const Vector3& v) { return {-v.x, v.y, v.z}; }
    Quat mirror(const Quat& q) { return {q.x, -q.y, -q.z, q.w}; }

    // How fast it goes over a fence it comes to at a speed.
    float acrossAt(float v) { return std::clamp(0.5f * (v + std::clamp(v, 2.1f, 3.3f)), 1.7f, 3.7f); }

    Quat turned(const Vector3& degrees) {
        return Quat::aboutY(degrees.y * kDeg) * Quat::aboutZ(degrees.z * kDeg) * Quat::aboutX(degrees.x * kDeg);
    }

}// namespace

// ---------------------------------------------------------------------- where the body goes

ObstacleRoute::ObstacleRoute(const Obstacle& obstacle, float size)
    : obstacle_(obstacle), size_(size), turn_(Quat::aboutY(obstacle.yaw)),
      front_(obstacle.front / size), middle_((obstacle.front + 0.5f * obstacle.thick) / size), back_((obstacle.front + obstacle.thick) / size),
      height_(obstacle.height / size), beyond_(obstacle.beyond / size) {

    switch (obstacle.kind) {
        case Kind::Vault: vault(); break;
        case Kind::Climb: climb(); break;
        case Kind::Roll: roll(); break;
    }
}

float ObstacleRoute::runUp(float speed, float size) {

    const float v = speed / size;
    return size * std::max(0.55f, 0.28f * (v + acrossAt(v)));
}

Vector3 ObstacleRoute::place(float t) const {

    const Vector3 h = hips_(t);
    // from the ground it leaves to the one it comes to, and with the hips where they are higher
    const float up = std::max(h.y - kHips, beyond_ * (obstacle_.kind == Kind::Vault ? smooth(over_, end_, t) : obstacle_.kind == Kind::Climb ? smooth(first_, end_, t) : t / end_));
    return obstacle_.start + turn_ * (Vector3(0.f, up, h.z) * size_);
}

void ObstacleRoute::vault() {

    const float v = obstacle_.speed / size_;
    const float across = acrossAt(v);
    over_ = std::max(2.f * middle_ / (v + across), 0.54f);

    // over a low one the hips stay down, for the hand to reach it
    const float most = std::max(height_ + mix(0.35f, 0.32f, clamp01(v / 2.5f)), 0.91f), leave = std::min(0.97f, most + 0.03f), low = beyond_ + 0.875f;
    highest_ = over_ + 0.02f;
    leaves_ = std::max(highest_ - std::clamp(std::sqrt(2.f * std::max(most - leave, 0.f) / kFalls), 0.30f, 0.36f), 0.20f);
    lands_ = highest_ + std::clamp(std::sqrt(2.f * std::max(most - low, 0.f) / kFalls), 0.24f, 0.55f);
    end_ = lands_ + 0.10f;

    const float on = std::clamp(across, 1.5f, 3.6f);
    const float dip = mix(0.10f, 0.045f, clamp01(v / 2.5f));
    const float up = 2.f * std::max(most - leave, 0.f) / (highest_ - leaves_), down = 2.f * std::max(most - low, 0.f) / (lands_ - highest_);
    // height and way go by keys of their own
    Track<float> z{{0.f, 0.f, v}, {leaves_, std::max(middle_ - mix(0.86f, 1.f, clamp01(v / 2.5f)) * across * (over_ - leaves_), mix(0.16f, 0.4f, clamp01(v / 2.5f)) * middle_)}, {over_, middle_, across}, {end_, middle_ + 0.5f * (across + on) * (end_ - over_), on}};
    Track<float> y{{0.f, kHips, 0.f}, {0.45f * leaves_, kHips - dip}, {leaves_, leave, up}, {highest_, most, 0.f}, {lands_, low, -down}, {end_, low - 0.05f, 0.f}};
    Track<float> x{{0.f, 0.f}, {over_, -0.05f}, {end_, 0.f}};// aside, away from the hand: the left one, see ObstacleMoves
    constexpr int kKeys = 48;
    constexpr float d = 1e-3f;
    for (int i = 0; i <= kKeys; ++i) {
        const float t = end_ * static_cast<float>(i) / kKeys, a = std::max(t - d, 0.f), b = std::min(t + d, end_);
        const auto rate = [&](const Track<float>& f) { return (f(b) - f(a)) / (b - a); };
        hips_.add(t, {x(t), y(t), z(t)}, Vector3(rate(x), rate(y), rate(z)));
    }
}

namespace {

    // How far what is lowest of a trunk and a head is under the hips.
    float under(const Quat& pelvis, const Quat& chest, const Quat& head) {

        const Vector3 loins = pelvis * Vector3(0.f, 0.110f, 0.f), waist = loins + slerp(pelvis, chest, 0.30f) * Vector3(0.f, 0.085f, 0.f),
                      ribs = waist + slerp(pelvis, chest, 0.65f) * Vector3(0.f, 0.100f, 0.f), neck = ribs + chest * Vector3(0.f, 0.252f, -0.008f);
        float low = 0.f;
        const auto see = [&](const Vector3& p, float r) { low = std::max(low, r - p.y); };
        see(pelvis * Vector3(0.f, 0.f, -0.020f), 0.115f);
        see(loins, 0.110f);
        see(waist, 0.110f);
        see(ribs + chest * Vector3(0.f, 0.080f, -0.010f), 0.125f);
        for (const float side : {1.f, -1.f}) see(ribs + chest * Vector3(0.165f * side, 0.165f, -0.010f), 0.070f);
        see(neck, 0.060f);
        see(neck + head * Vector3(0.f, 0.140f, 0.015f), 0.115f);
        return low;
    }

}// namespace

// The feet push off and the hands take it, then it goes over a shoulder and down the back, as round as it can make
// itself, and what turns it takes it up onto its feet again.
void ObstacleRoute::roll() {

    const float v = obstacle_.speed / size_, k = mix(1.f, 0.82f, clamp01(v / 4.f));
    hands_ = 0.40f * k;
    offs_ = 0.56f * k;
    shoulders_ = 0.64f * k;
    sits_ = 0.92f * k;
    foot_ = 1.00f * k;
    end_ = 1.50f * k;

    // --- how it turns: a whole turn, the back round and the chin on the chest; the right shoulder is the lower one
    pelvisTurns_ = {{0.f, {4.f, 0.f, 0.f}}, {0.24f * k, {40.f, 0.f, 0.f}}, {hands_, {78.f, -6.f, 5.f}}, {offs_, {122.f, -8.f, 8.f}}, {shoulders_, {150.f, -8.f, 10.f}}, {sits_, {270.f, 0.f, 6.f}}, {1.07f * k, {342.f, 0.f, 0.f}}, {1.24f * k, {388.f, 0.f, 0.f}}, {end_, {v > 1.f ? 368.f : 364.f, 0.f, 0.f}}};
    chestTurns_ = {{0.f, {6.f, 0.f, 0.f}}, {0.24f * k, {78.f, 0.f, 3.f}}, {hands_, {132.f, -10.f, 10.f}}, {offs_, {172.f, -12.f, 16.f}}, {shoulders_, {212.f, -14.f, 20.f}}, {sits_, {330.f, 0.f, 8.f}}, {1.07f * k, {390.f, 0.f, 0.f}}, {1.24f * k, {406.f, 0.f, 0.f}}, {end_, {v > 1.f ? 374.f : 366.f, 0.f, 0.f}}};
    headTurns_ = {{0.f, {8.f, 0.f, 0.f}}, {0.24f * k, {98.f, 0.f, 8.f}}, {hands_, {174.f, -8.f, 24.f}}, {offs_, {220.f, -6.f, 36.f}}, {shoulders_, {260.f, -6.f, 44.f}}, {sits_, {368.f, 0.f, 12.f}}, {1.07f * k, {396.f, 0.f, 0.f}}, {end_, {364.f, 0.f, 0.f}}};

    // --- where the hips are: over the feet, then as high as the back it lies on lets them be and as far as that rolls, then over the feet again
    const auto lies = [&](float t) { return under(turned(pelvisTurns_(t)), turned(chestTurns_(t)), turned(headTurns_(t))); };
    constexpr float d = 2e-3f;
    const auto rolls = [&](float t) { return (pelvisTurns_(t + d).x - pelvisTurns_(t - d).x) / (2.f * d) * kDeg * lies(t); };// m/s
    // its shoulders have to come over the hands
    const auto goes = [&](float t, float still) { return 0.95f * v * t + still * (1.f - 0.75f * clamp01(v / 4.f)); };
    const float far = goes(shoulders_, 0.90f);
    Track<float> z{{0.f, 0.f, v}, {0.24f * k, goes(0.24f * k, 0.04f)}, {hands_, goes(hands_, 0.28f)}, {offs_, goes(offs_, 0.64f)}, {shoulders_, far, rolls(shoulders_)}};
    Track<float> y{{0.f, kHips, 0.f}, {0.24f * k, 0.70f}, {hands_, 0.64f}, {offs_, 0.60f}, {shoulders_, lies(shoulders_), (lies(shoulders_ + d) - lies(shoulders_ - d)) / (2.f * d)}};
    float at = far;
    constexpr int kSteps = 24;
    const float step = (foot_ - shoulders_) / kSteps;
    for (int i = 1; i <= kSteps; ++i) {
        const float t = shoulders_ + step * static_cast<float>(i);
        at += rolls(t - 0.5f * step) * step;
        z.add(t, at, rolls(t));
        y.add(t, lies(t), (lies(t + d) - lies(t - d)) / (2.f * d));
    }
    const float stands = at + 0.38f;// the first foot
    const float on = v > 1.f ? std::clamp(v, 1.4f, 3.4f) : 0.f;
    y.add(1.12f * k, 0.38f);// no deeper than its legs fold
    y.add(1.30f * k, 0.74f);
    y.add(end_, v > 1.f ? 0.90f : kHips - 0.003f, 0.f);
    if (on > 0.f) {
        z.add(end_, at + 0.5f * (std::min(rolls(foot_), 2.6f) + on) * (end_ - foot_), on);
    } else {
        z.add(1.12f * k, stands - 0.25f);
        z.add(1.30f * k, stands - 0.05f);
        z.add(end_, stands + 0.03f, 0.f);
    }
    constexpr int kKeys = 72;
    for (int i = 0; i <= kKeys; ++i) {
        const float t = end_ * static_cast<float>(i) / kKeys, a = std::max(t - d, 0.f), b = std::min(t + d, end_);
        const auto rate = [&](const auto& f) { return (f(b) - f(a)) / (b - a); };
        const auto high = [&](float at_) {// upside down over its hands there is room for the head
            const float over = y(at_);
            if (at_ >= shoulders_) return over;
            const float least = lies(at_) + 0.02f, soft = 0.03f * (1.f - at_ / shoulders_);
            return at_ < 0.24f * k ? over : mix(over, 0.5f * (over + least + std::sqrt((over - least) * (over - least) + soft * soft)), smooth(0.24f * k, hands_, at_));
        };
        hips_.add(t, {0.f, high(t) + beyond_ * t / end_, z(t)}, Vector3(0.f, rate(high) + beyond_ / end_, rate(z)));
    }
    front_ = middle_ = back_ = z(end_);// how far it goes
}

void ObstacleRoute::climb() {

    const float h = height_, edge = front_;
    high_ = h > 1.5f;
    const float low = 1.f - smooth(0.45f, 0.75f, h);// it bends down to it

    hips_.add(0.f, {0.f, kHips, 0.f}, Vector3(0.f, 0.f, std::min(obstacle_.speed / size_, 1.f)));
    if (high_) {
        const float hang = std::max(h - 1.00f, 0.90f), hop = smooth(1.75f, 2.05f, h);
        const float jump = std::max(hang + 0.01f - 0.97f, 0.f), air = std::sqrt(2.f * jump / kFalls);// off the ground to get hold of it
        leaves_ = 0.32f + 0.12f * hop;
        grasps_ = leaves_ + std::max(air, 0.02f);
        hangs_ = grasps_ + 0.14f;
        hips_.add(0.55f * leaves_, {0.f, kHips - 0.04f - 0.15f * hop, 0.f});
        if (jump > 0.f) hips_.add(leaves_, {0.f, 0.97f, edge - 0.37f}, Vector3(0.f, kFalls * air, 0.f));
        hips_.add(grasps_, {0.f, jump > 0.f ? hang + 0.01f : std::max(hang + 0.01f, 0.92f), edge - 0.36f});
        hips_.add(hangs_, {0.f, hang, edge - 0.35f});
        chest_ = hangs_ + 0.34f + 0.42f * clamp01((h - 0.42f - hang) / 0.6f);
        hips_.add(chest_, {0.f, h - 0.41f, edge - 0.34f});
        props_ = chest_ + 0.40f;
    } else {
        grasps_ = 0.36f;
        leaves_ = grasps_ + 0.03f;
        hips_.add(0.75f * grasps_, {0.f, kHips - 0.05f - 0.07f * smooth(0.8f, 1.2f, h) - 0.12f * low, 0.05f - 0.04f * low});
        props_ = grasps_ + 0.20f + 0.26f * clamp01((h - 0.75f) / 0.7f);
    }
    const float prop = std::max(h + 0.05f, 0.93f - 0.05f * low), top = h > kHops ? h + 0.44f : std::min(h + 0.44f, 1.00f);
    hips_.add(props_, {0.f, prop, edge - 0.26f});
    first_ = props_ + 0.34f + 0.16f * clamp01((top - prop) / 0.4f);
    hips_.add(first_ - 0.12f, {0.f, mix(prop, top, 0.86f), edge - 0.27f});
    hips_.add(first_, {0.f, top, edge - 0.18f});
    second_ = first_ + 0.46f;
    hips_.add(second_ - 0.10f, {0.f, h + 0.68f, edge + 0.11f});
    end_ = second_ + 0.34f;
    hips_.add(end_, {0.f, h + kHips - 0.01f, edge + 0.30f}, Vector3(0.f, 0.f, 0.25f));
}

// ---------------------------------------------------------------------- what the limbs do

ObstacleMoves::ObstacleMoves(std::shared_ptr<const ObstacleRoute> route, const HeldBody& body, const std::array<HeldStand, 2>& stands)
    : route_(std::move(route)), body_(body) {

    const float s = route_->size_;
    for (float* x : {&body_.hips, &body_.thigh, &body_.calf, &body_.ankle, &body_.ball, &body_.halfWidth, &body_.arm, &body_.shoulder, &body_.trunk}) *x /= s;
    std::array<HeldStand, 2> own = stands;
    for (auto& f : own) {
        f.base = route_->turn_.inverse() * (f.base - route_->obstacle_.start) * (1.f / s);
        f.yaw = wrapPi(f.yaw - route_->obstacle_.yaw);
    }
    switch (route_->obstacle_.kind) {
        case ObstacleRoute::Kind::Vault: vault(own); break;
        case ObstacleRoute::Kind::Climb: climb(own); break;
        case ObstacleRoute::Kind::Roll: roll(own); break;
    }
}

Vector3 ObstacleMoves::ankle(const Contact& c, float pitch) const {

    const Vector3 pivot(0.f, 0.f, pitch > 0.f ? -0.055f : body_.ball);
    return c.base + Quat::aboutY(c.yaw) * (pivot + Quat::aboutX(-pitch * kDeg) * (Vector3(0.f, body_.ankle, 0.f) - pivot));
}

void ObstacleMoves::swing(int i, const std::vector<std::pair<float, Vector3>>& keys, float from, float to) {

    auto& leg = leg_[i];
    constexpr float d = 2e-3f;
    const auto contact = [&](float t) -> const Contact* {
        for (const auto& c : leg.contacts) {
            if (std::abs(c.from - t) < 1e-4f || std::abs(c.to - t) < 1e-4f) return &c;
        }
        return nullptr;
    };
    if (const auto* c = contact(from)) leg.air.add(from, ankle(*c, leg.pitch(from)), (ankle(*c, leg.pitch(from)) - ankle(*c, leg.pitch(from - d))) * (1.f / d));
    for (const auto& [t, p] : keys) {
        if (t < to - 0.02f || !contact(to)) leg.air.add(t, p);
    }
    if (const auto* c = contact(to)) leg.air.add(to, ankle(*c, leg.pitch(to)), Vector3(0.f, -0.4f, 0.f));
}

Vector3 ObstacleMoves::giveWay(const Vector3& ankle, const Quat& turn) const {

    const auto& r = *route_;
    float up = 0.f, back = 0.f;
    for (const float z : {-0.055f, body_.ball, 0.200f}) {// heel, ball and toes
        const Vector3 p = ankle + turn * Vector3(0.f, -body_.ankle, z);
        if (r.obstacle_.kind != ObstacleRoute::Kind::Climb) {
            const float ground = r.obstacle_.kind == ObstacleRoute::Kind::Roll ? r.beyond_ * clamp01(p.z / r.front_) : p.z < r.middle_ ? 0.f : r.beyond_;
            up = std::max(up, std::min(ground - p.y, 0.25f));
        } else if (p.z < r.front_) {
            up = std::max(up, -p.y);
        } else if (r.height_ - p.y < p.z - r.front_) {
            up = std::max(up, r.height_ - p.y);
        } else {
            back = std::max(back, p.z - r.front_);
        }
    }
    return {0.f, up, -back};
}

Vector3 ObstacleMoves::hipAt(int i, float t) const {
    return route_->hips_(t) + turned(pelvis_(t)) * Vector3(i == 0 ? body_.halfWidth : -body_.halfWidth, 0.f, 0.f);
}

Vector3 ObstacleMoves::shoulderAt(int i, float t) const {
    return route_->hips_(t) + character::shoulderAt(body_, i == 0, turned(pelvis_(t)), turned(chest_(t)));
}

namespace {

    // The turn a leg's direction from the pelvis takes from hanging straight down: forward, and then aside.
    Quat swung(const Vector3& leg) {
        return Quat::aboutX(std::atan2(-leg.z, -leg.y)) * Quat::aboutZ(std::asin(std::clamp(leg.x, -1.f, 1.f)));
    }

}// namespace

std::pair<float, Vector3> ObstacleMoves::bent(int i, const Bent& b) {

    const float side = i == 0 ? 1.f : -1.f;
    const Quat thigh = Quat::aboutX(-b.forward * kDeg) * Quat::aboutZ(side * b.out * kDeg) * Quat::aboutY(side * b.turned * kDeg);
    const Vector3 at = thigh * (Vector3(0.f, -body_.thigh, 0.f) + Quat::aboutX(b.knee * kDeg) * Vector3(0.f, -body_.calf, 0.f)), a = normalized(at);
    const Vector3 knee = swung(a).inverse() * orthogonal(thigh * Vector3(0.f, 0.f, 1.f), a);
    leg_[i].splay.add(b.t, side * std::atan2(knee.x, knee.z) / kDeg);
    return {b.t, hipAt(i, b.t) + turned(pelvis_(b.t)) * at};
}

HeldPose::Foot ObstacleMoves::foot(int i, float t, const Vector3& hips, const Quat& pelvis) const {

    const auto& leg = leg_[i];
    const float side = i == 0 ? 1.f : -1.f;
    HeldPose::Foot out;
    const Vector3 hip = hips + pelvis * Vector3(side * body_.halfWidth, 0.f, 0.f);
    const float l1 = body_.thigh, l2 = body_.calf;
    const auto kneeAt = [&](const Vector3& ankle, const Vector3& pole) {
        const float dist = std::clamp(ankle.distanceTo(hip), 0.1f * (l1 + l2), 0.999f * (l1 + l2));
        const Vector3 a = normalized(ankle - hip, {0.f, -1.f, 0.f});
        const float c = std::clamp((l1 * l1 + dist * dist - l2 * l2) / (2.f * l1 * dist), -1.f, 1.f);
        return hip + (a * c + orthogonal(pole, a) * std::sqrt(std::max(0.f, 1.f - c * c))) * l1;
    };
    const auto kneeFor = [&](const Vector3& ankle) {
        const Quat swing = pelvis * swung(pelvis.inverse() * normalized(ankle - hip, {0.f, -1.f, 0.f}));
        const auto pole = [&](float splay) { return swing * Quat::aboutY(side * splay * kDeg) * Vector3(0.f, 0.f, 1.f); };
        float lo = leg.splay(t), hi = 70.f;
        if (route_->obstacle_.kind != ObstacleRoute::Kind::Climb) return pole(lo);
        const auto past = [&](float splay) {// how far into the wall
            const Vector3 knee = kneeAt(ankle, pole(splay));
            return knee.z + 0.070f - route_->front_ - 2.f * std::max(knee.y - route_->height_, 0.f);
        };
        if (past(lo) <= 0.f) return pole(lo);
        for (int n = 0; n < 12; ++n) {
            const float splay = 0.5f * (lo + hi);
            (past(splay) > 0.f ? lo : hi) = splay;
        }
        return pole(hi);
    };

    const Contact* on = nullptr;
    const Contact* near = nullptr;
    float away = 1e9f;
    for (const auto& c : leg.contacts) {
        const float d = std::max({c.from - t, t - c.to, 0.f});
        if (d <= 0.f) on = &c;
        if (d < away) {
            away = d;
            near = &c;
        }
    }
    const float pitch = leg.pitch.empty() ? 0.f : leg.pitch(near ? std::clamp(t, near->from, near->to) : t);
    const Quat stands = near ? Quat::aboutY(near->yaw) * Quat::aboutX(-pitch * kDeg) : Quat{};
    if (on) {
        out.ankle = ankle(*on, pitch);
        out.knee = kneeFor(out.ankle);
        out.turn = stands;
        out.bend = std::clamp(-pitch, 0.f, 60.f) * kDeg;
        out.holds = true;
        out.base = on->base;
        out.pitch = pitch * kDeg;
        out.yaw = on->yaw;
        return out;
    }
    out.ankle = leg.air(t);

    // the foot goes with its shin
    const float w = near ? smooth(0.f, 0.13f, away) : 1.f;
    for (int n = 0; n < 2; ++n) {
        out.knee = kneeFor(out.ankle);
        const Vector3 a = normalized(out.ankle - hip, {0.f, -1.f, 0.f}), pole = orthogonal(out.knee, a), knee = kneeAt(out.ankle, out.knee);
        const Quat free = Quat::aim(normalized(knee - out.ankle), pole) * Quat::aboutX(leg.stretch(t) * kDeg);
        out.turn = slerp(stands, free, w);
        if (n == 0) out.ankle = out.ankle + giveWay(out.ankle, out.turn);
        if (route_->obstacle_.kind == ObstacleRoute::Kind::Roll && out.ankle.y < hip.y + 0.12f) {
            const float up = out.ankle.y - hip.y, least = std::sqrt(std::max(0.36f * 0.36f - up * up, 0.f));
            if (const float d = out.ankle.z - hip.z; d > 0.f && d < least) out.ankle.z = hip.z + least;
        }
    }
    const Vector3 ahead = out.turn * Vector3(0.f, 0.f, 1.f);
    out.pitch = std::asin(std::clamp(ahead.y, -1.f, 1.f));
    out.yaw = std::atan2(ahead.x, ahead.z);
    out.base = out.ankle - out.turn * Vector3(0.f, body_.ankle, 0.f);
    out.bend = near ? std::clamp(-pitch, 0.f, 60.f) * kDeg * (1.f - w) : 0.f;
    return out;
}

void ObstacleMoves::vault(std::array<HeldStand, 2> stands) {

    const auto& r = *route_;
    const auto& o = r.obstacle_;
    const float off = r.leaves_, over = r.over_, down = r.lands_, end = r.end_, h = r.height_;
    const float v = o.speed / r.size_;
    const bool slow = v < 0.7f;
    const float fast = smooth(1.2f, 3.0f, v);

    // --- which hand: the one on the side of the foot that it can leave the ground from
    const float place = r.hips_(off).z - 0.27f;
    const auto cost = [&](int i) {
        if (!o.hold[i]) return 1e3f;
        const auto& f = stands[i];
        return std::abs(f.base.z - place) * (f.planted ? 1.f : 0.6f) + (f.planted ? 0.f : 0.10f);
    };
    mirrored_ = cost(1) < cost(0) - 1e-3f;
    if (mirrored_) {
        std::swap(stands[0], stands[1]);
        for (auto& f : stands) {
            f.base = mirror(f.base);
            f.yaw = -f.yaw;
        }
    }
    const float hold = o.hold[mirrored_ ? 1 : 0].value_or(o.height) / r.size_;
    const float x = ObstacleRoute::kHold;

    // --- the trunk: it leans on the hand, and the legs go up to the other side
    const float tilt = mix(0.92f, 1.f, smooth(0.60f, 0.9f, h));
    pelvis_ = {{0.f, {4.f, 0.f, 0.f}}, {off, {14.f, 2.f, -14.f}}, {mix(off, over, 0.62f), {14.f, 8.f, -46.f * tilt}}, {over - 0.03f, {14.f, 12.f, -52.f * tilt}}, {over + 0.06f, {12.f, 12.f, -46.f * tilt}}, {down, {12.f, 0.f, -4.f}}, {end, {12.f, 0.f, 0.f}}};
    chest_ = {{0.f, {8.f, 0.f, 0.f}}, {off, {28.f, 0.f, -12.f}}, {mix(off, over, 0.66f), {34.f, 6.f, -34.f * tilt}}, {over + 0.07f, {32.f, 8.f, -32.f * tilt}}, {down, {24.f, 0.f, -3.f}}, {end, {20.f, 0.f, 0.f}}};
    head_ = {{0.f, {8.f, 0.f, 0.f}}, {off, {24.f, 4.f, -4.f}}, {over, {22.f, 2.f, -12.f}}, {down, {16.f, 0.f, 0.f}}, {end, {8.f, 0.f, 0.f}}};

    // --- the foot it leaves the ground with; it follows folded, its shin lying across under the body
    {
        auto& leg = leg_[0];
        Vector3 at = stands[0].base;
        float from = 0.f;
        const bool here = stands[0].planted && std::abs(at.z - place) < 0.20f;
        if (!here) {// one more step to there
            leg.air.add(0.f, at + Vector3(0.f, body_.ankle, 0.f), Vector3(0.f, stands[0].planted ? 0.6f : 0.f, v));
            from = 0.45f * off;
            at = {0.10f, 0.f, stands[0].planted ? place : std::clamp(at.z + 0.10f * v, place, std::max(place, r.hips_(off).z - 0.04f))};
        }
        leg.contacts.push_back({from, off, at, here ? stands[0].yaw : 6.f * kDeg});
        leg.pitch = {{from, here ? stands[0].pitch / kDeg : 3.f}, {mix(from, off, 0.45f), 0.f}, {off, -52.f, -200.f}};
        if (!here) leg.air.add(from, ankle(leg.contacts[0], 3.f), Vector3());
        leg.splay = {{0.f, 4.f}, {off, 4.f}};
        std::vector<std::pair<float, Vector3>> keys;
        for (const Bent& b : {Bent{mix(off, over, 0.38f), mix(6.f, 12.f, fast), -10.f, 6.f, 84.f},
                              Bent{mix(off, over, 0.72f), mix(28.f, 36.f, fast), -27.f, 22.f, 98.f},
                              Bent{over + 0.04f, 58.f, -27.f, 32.f, 98.f},
                              Bent{mix(over, down, 0.55f), 58.f, -8.f, 16.f, 88.f},
                              Bent{down, 34.f, 0.f, 4.f, 66.f},
                              Bent{end, 30.f, 0.f, 0.f, 52.f}}) keys.push_back(bent(0, b));
        swing(0, keys, off, end + 1.f);
        leg.stretch = {{0.f, 10.f}, {over, 26.f}, {down, 12.f}, {end, 4.f}};
    }

    // --- the one that goes first
    {
        auto& leg = leg_[1];
        const Vector3 at = stands[1].base;
        const float lifts = !stands[1].planted ? 0.f : (slow ? 0.40f : mix(0.34f, 0.12f, fast)) * off;
        const float lead = 0.15f + 0.02f * v;
        leg.contacts.push_back({down, end + 1.f, {-0.09f, r.beyond_, r.hips_(down).z + lead}, -5.f * kDeg});
        if (stands[1].planted) leg.contacts.insert(leg.contacts.begin(), {0.f, lifts, at, stands[1].yaw});
        if (stands[1].planted) leg.pitch = {{0.f, std::min(stands[1].pitch / kDeg, 0.f)}, {lifts, -48.f, -250.f}, {lifts + 0.02f, -4.f}, {down, -4.f}, {down + 0.09f, 0.f}};
        else leg.pitch = {{0.f, -4.f}, {down, -4.f}, {down + 0.09f, 0.f}};
        if (!stands[1].planted) leg.air.add(0.f, at + Vector3(0.f, body_.ankle, 0.f), Vector3(0.f, 0.2f, 1.3f * v));
        leg.splay = {{0.f, 4.f}, {lifts, 4.f}};
        std::vector<std::pair<float, Vector3>> keys;
        // from a run it goes ahead, from standing more to the side
        for (const Bent& b : {Bent{mix(lifts, over, 0.30f), mix(28.f, 40.f, fast), 6.f, 0.f, 88.f},
                              Bent{mix(lifts, over, 0.56f), mix(36.f, 70.f, fast), 26.f, -14.f, 100.f},
                              Bent{mix(lifts, over, 0.80f), mix(44.f, 80.f, fast), 38.f, -28.f, 66.f},
                              Bent{over + 0.02f, mix(54.f, 68.f, fast), 38.f, -30.f, 42.f},
                              Bent{mix(over, down, 0.55f), 46.f, 12.f, -8.f, 40.f}}) keys.push_back(bent(1, b));
        leg.splay.add(down, 4.f);
        swing(1, keys, lifts, down);
        leg.stretch = {{0.f, 14.f}, {over, 14.f}, {down, 8.f}};
    }

    // --- the hand on the fence, for as long as it reaches it
    {
        auto& arm = arm_[0];
        const bool thin = r.back_ - r.front_ < 0.14f;
        arm.ahead = normalized({0.35f, thin ? -0.10f : 0.f, 1.f});
        arm.down = orthogonal({0.f, -1.f, 0.f}, arm.ahead);
        arm.knuckles = Vector3(x, hold, r.middle_ + (thin ? 0.f : 0.02f));
        if (thin) arm.thick = 0.030f;
        const auto reaches = [&](float t) { return shoulderAt(0, t).distanceTo(arm.knuckles) < 0.60f; };
        arm.from = std::max(over - 0.32f, 0.42f * off);
        while (arm.from < over - 0.08f && !reaches(arm.from)) arm.from += 0.01f;
        arm.to = over;
        while (arm.to < over + 0.22f && reaches(arm.to + 0.01f)) arm.to += 0.01f;
        arm.press = {{0.f, 1.f}};
        arm.wrist = {{0.f, arm.knuckles}};
        arm.fingers = {{0.f, arm.ahead}};
        arm.palm = {{0.f, arm.down}};
        arm.elbow = {{0.f, {0.5f, -0.6f, -0.8f}}};
        arm.come = {{std::max(arm.from - 0.26f, 0.f), 0.f}, {arm.from, 1.f}, {arm.to, 1.f}, {std::min(arm.to + 0.26f, end), 0.f}};
        arm.turned = arm.come;
        arm.raise = {{0.f, 0.f}, {over, 8.f}, {end, 0.f}};
        arm.reach = {{0.f, 0.f}, {arm.from, 14.f}, {arm.to, -6.f}, {end, 0.f}};
        arm.curl = {{arm.from - 0.08f, 0.10f}, {arm.from + 0.02f, thin ? 0.52f : 0.06f}, {arm.to, thin ? 0.45f : 0.06f}, {end, 0.25f}};
    }
    // --- the other one, out for balance
    {
        auto& arm = arm_[1];
        for (int k = 0; k <= 8; ++k) {
            const float t = end * static_cast<float>(k) / 8.f;
            const Vector3 shoulder = shoulderAt(1, t);
            const float up = smooth(off - 0.10f, over, t) * (1.f - smooth(over + 0.06f, down + 0.05f, t));
            arm.wrist.add(t, shoulder + mix(Vector3(-0.16f, -0.34f, 0.20f), Vector3(-0.42f, 0.06f, 0.10f), up));
        }
        arm.fingers = {{0.f, normalized({0.2f, -0.5f, 1.f})}, {over, normalized({1.f, 0.1f, 0.35f})}, {end, normalized({0.2f, -0.5f, 1.f})}};
        arm.palm = {{0.f, {-1.f, 0.f, 0.f}}, {over, normalized({-0.2f, -1.f, 0.3f})}, {end, {-1.f, 0.f, 0.f}}};
        arm.elbow = {{0.f, {0.4f, -0.8f, -0.6f}}, {end, {0.4f, -0.8f, -0.6f}}};
        arm.come = {{0.f, 0.f}, {0.75f * off, 1.f}, {over + 0.08f, 1.f}, {end, 0.f}};
        arm.turned = arm.come;
        arm.raise = {{0.f, 0.f}, {over, 8.f}, {end, 0.f}};
        arm.reach = {{0.f, 0.f}, {end, 0.f}};
        arm.curl = {{0.f, 0.3f}, {end, 0.3f}};
        arm.from = arm.to = -1.f;
    }
}

void ObstacleMoves::roll(std::array<HeldStand, 2> stands) {

    const auto& r = *route_;
    const float v = r.obstacle_.speed / r.size_, end = r.end_, hands = r.hands_, offs = r.offs_, down = r.shoulders_, sits = r.sits_, foot = r.foot_;
    const bool runs = v > 1.f;
    const auto ground = [&](float z) { return r.beyond_ * clamp01(z / r.front_); };

    // over the shoulder on the side of the foot that is ahead
    mirrored_ = stands[0].base.z > stands[1].base.z;
    if (mirrored_) {
        std::swap(stands[0], stands[1]);
        for (auto& f : stands) {
            f.base = mirror(f.base);
            f.yaw = -f.yaw;
        }
    }
    pelvis_ = r.pelvisTurns_;
    chest_ = r.chestTurns_;
    head_ = r.headTurns_;

    // --- the feet: they push off for as long as they reach, the front one last; tucked in over the back, and the front one is the first to stand again
    const float first = r.hips_(foot).z + 0.38f;
    const auto reaches = [&](int i, const Vector3& ankle, float t) { return ankle.distanceTo(hipAt(i, t)) < 0.835f; };
    for (int i = 0; i < 2; ++i) {
        auto& leg = leg_[i];
        const auto& s = stands[i];
        const float side = i == 0 ? 1.f : -1.f;
        // one in the air comes down first, a little further on
        const float treads = s.planted ? 0.f : 0.11f, last = i == 1 ? offs - 0.02f : offs - 0.06f;
        Vector3 from = s.base;
        if (!s.planted) {
            from.z += 0.05f + 0.5f * v * treads;
            from.y = ground(from.z);
        }
        float lifts = treads + 0.08f;
        while (lifts < last && reaches(i, from + Vector3(0.f, 0.155f, 0.045f), lifts + 0.01f)) lifts += 0.01f;
        leg.contacts.push_back({treads, lifts, from, s.yaw});
        const bool leading = i == 1;
        float lands = leading ? foot : foot + 0.06f, leaves = end + 1.f;
        Vector3 at((leading ? 0.12f : 0.11f) * side, 0.f, leading ? first : first - 0.02f);
        if (runs) {
            if (leading) {// it carries the body until that has gone past it
                const Vector3 toe = at + Vector3(0.f, 0.155f, 0.045f);
                leaves = foot + 0.20f;
                while (leaves < end - 0.02f && reaches(1, toe, leaves + 0.01f)) leaves += 0.01f;
            } else {
                lands = end - 0.10f;
                at.z = r.hips_(lands).z + 0.15f + 0.02f * v;
            }
        }
        at.y = ground(at.z);
        leg.contacts.push_back({lands, leaves, at, side * 8.f * kDeg});
        const float pushes = lifts - treads, tilt = s.planted ? s.pitch / kDeg : -4.f;
        leg.pitch = {{treads, tilt}, {treads + 0.25f * pushes, std::min(tilt, s.planted ? -20.f : -30.f)}, {treads + 0.55f * pushes, std::min(tilt, -46.f)}, {lifts, -70.f, -120.f}, {lifts + 0.02f, 4.f}};
        if (!s.planted) leg.air.add(0.f, s.base + Vector3(0.f, body_.ankle, 0.f), Vector3(0.f, 0.f, v));
        leg.pitch.add(lands, leading ? 12.f : 4.f);
        leg.pitch.add(lands + 0.08f, runs && !leading ? 0.f : -26.f);// the heels stay up until it stands higher
        if (!runs || leading) leg.pitch.add(mix(foot, end, 0.62f), -8.f);
        if (runs && leading) leg.pitch.add(leaves, -48.f, -160.f);
        else if (leading) leg.pitch.add(end, 0.f);
        leg.splay = {{0.f, 4.f}, {lifts, 6.f}};
        std::vector<std::pair<float, Vector3>> keys;
        const float late = leading ? 0.f : 0.03f;
        std::vector<Bent> folds{{mix(lifts, down, 0.5f), 74.f, 5.f, 0.f, 36.f}, {down + 0.05f + late, 92.f, 8.f, 6.f, 96.f}, {mix(down, sits, 0.72f) + late, 114.f, 12.f, 10.f, 126.f}};
        if (runs && !leading) {// past the one that stands
            folds.push_back({foot + 0.05f, 96.f, 8.f, 4.f, 122.f});
            folds.push_back({mix(foot, lands, 0.6f), 74.f, 4.f, 0.f, 100.f});
        }
        // close together, as the pelvis turns fast
        Track<Vector3> hip;
        Track<float> knee;
        for (const auto& b : folds) {
            hip.add(b.t, {b.forward, b.out, b.turned});
            knee.add(b.t, b.knee);
        }
        const float begins = folds.front().t, span = folds.back().t - begins;
        const int steps = std::max(1, static_cast<int>(span / 0.025f));
        for (int n = 0; n <= steps; ++n) {
            const float t = begins + span * static_cast<float>(n) / static_cast<float>(steps);
            const Vector3 h = hip(t);
            keys.push_back(bent(i, {t, h.x, h.y, h.z, knee(t)}));
        }
        leg.splay.add(lands, leading ? 16.f : 12.f);
        if (!s.planted) swing(i, {}, 0.f, treads);
        swing(i, keys, lifts, lands);
        if (runs && leading) {
            const Bent b{end, 2.f, 0.f, 0.f, 48.f};
            leg.splay.add(leaves, 5.f);
            swing(i, {bent(i, b)}, leaves, end + 1.f);
        } else {
            leg.splay.add(end, 5.f);
        }
        leg.stretch = {{0.f, 20.f}, {down, 34.f}, {sits, 4.f}, {foot, -8.f}, {end, 8.f}};
    }

    // --- the hands take the weight, then they reach over the shins and ahead
    for (int i = 0; i < 2; ++i) {
        auto& arm = arm_[i];
        const float side = i == 0 ? 1.f : -1.f, on = hands - (i == 0 ? 0.02f : 0.f), lets = offs - 0.02f;
        // where the shoulder comes over it, or as far ahead as it reaches
        const Vector3 comes = shoulderAt(i, on), leaves = shoulderAt(i, lets);
        const float drop = comes.y - ground(comes.z) - 0.04f, reach = 0.93f * body_.arm;
        const float z = std::min(leaves.z - 0.06f, comes.z + std::sqrt(std::max(reach * reach - drop * drop, 0.01f)));
        arm.from = on;
        arm.to = lets;
        arm.ahead = normalized({-0.05f, 0.f, 1.f});
        arm.down = {0.f, -1.f, 0.f};
        arm.knuckles = {0.5f * (comes.x + leaves.x) + 0.08f * side, ground(z), z + 0.088f};
        arm.press = {{on - 0.10f, 0.f}, {on, 1.f}, {lets, 1.f}, {lets + 0.10f, 0.f}};
        const Vector3 flat = arm.knuckles - Vector3(arm.ahead.x * side, 0.f, arm.ahead.z) * 0.088f + Vector3(0.f, arm.thick, 0.f);
        arm.wrist.add(0.f, shoulderAt(i, 0.f) + Vector3(0.05f * side, -0.38f, 0.26f));
        arm.wrist.add(on, flat);
        arm.wrist.add(lets, flat);
        arm.fingers = {{0.f, normalized({0.f, -0.5f, 1.f})}, {on, arm.ahead}, {lets, arm.ahead}};
        arm.palm = {{0.f, normalized({-0.6f, -0.8f, 0.f})}, {on, arm.down}, {lets, arm.down}};
        arm.elbow = {{0.f, {0.5f, -0.8f, -0.4f}}, {0.6f * on, {0.6f, -0.8f, 0.2f}}, {on, {0.4f, -0.35f, 0.85f}}, {lets, {-0.25f, -0.35f, 0.90f}}, {mix(lets, foot, 0.45f), {0.5f, -1.f, 0.1f}}, {end, {0.4f, -0.8f, -0.6f}}};
        // then with the chest, which turns fast: from beside the head to over the shins
        const auto round = [&](const Vector3& v) { return Vector3(v.x * side, v.y, v.z); };
        const auto chest = [&](float t) { return turned(chest_(t)); };
        const Quat off = chest(lets).inverse();
        const Vector3 left = round(off * (flat - shoulderAt(i, lets)));
        const Track<Vector3> way{{lets, left}, {mix(lets, foot, 0.45f), {0.02f, 0.02f, 0.36f}}, {foot, {-0.02f, -0.24f, 0.30f}}, {mix(foot, end, 0.35f), {0.02f, -0.24f, 0.32f}}, {mix(foot, end, 0.65f), {0.02f, -0.38f, 0.24f}}, {end, {0.03f, -0.46f, 0.12f}}};
        const Quat was = Quat::aim(round(off * round(arm.fingers(lets))), round(off * round(arm.palm(lets))));
        constexpr int kSteps = 24;
        for (int n = 1; n <= kSteps; ++n) {
            const float t = mix(lets, end, static_cast<float>(n) / kSteps);
            const Quat q = slerp(was, eased(body_, way(t), arm.elbow(t)), smooth(lets + 0.03f, mix(lets, foot, 0.5f), t));
            Vector3 wrist = shoulderAt(i, t) + chest(t) * round(way(t));
            wrist.y = std::max(wrist.y, ground(wrist.z) + arm.thick + 0.07f * smooth(lets, lets + 0.08f, t));
            arm.wrist.add(t, wrist);
            arm.fingers.add(t, round(chest(t) * round(q * Vector3(0.f, 1.f, 0.f))));
            arm.palm.add(t, round(chest(t) * round(q * Vector3(0.f, 0.f, 1.f))));
        }
        arm.come = {{0.f, 0.f}, {on, 1.f}, {mix(foot, end, 0.5f), 1.f}, {end, 0.f}};
        arm.turned = arm.come;
        arm.raise = {{0.f, 0.f}, {hands, 6.f}, {down, 0.f}, {end, 0.f}};
        arm.reach = {{0.f, 0.f}, {on, 14.f}, {sits, 14.f}, {end, 0.f}};
        arm.curl = {{on - 0.06f, 0.10f}, {on, 0.05f}, {lets, 0.05f}, {lets + 0.15f, 0.35f}, {end, 0.25f}};
    }
}

void ObstacleMoves::climb(const std::array<HeldStand, 2>& stands) {

    const auto& r = *route_;
    const float h = r.height_, edge = r.front_, end = r.end_;
    const float grasp = r.grasps_, prop = r.props_, first = r.first_, second = r.second_;
    const bool high = r.high_, hops = h > kHops;
    const float hop = high ? smooth(1.75f, 2.05f, h) : 0.f, low = 1.f - smooth(0.45f, 0.75f, h);

    // --- the trunk
    pelvis_.add(0.f, {4.f, 0.f, 0.f});
    chest_.add(0.f, {4.f, 0.f, 0.f});
    head_.add(0.f, {high ? -20.f : 12.f, 0.f, 0.f});
    if (high) {
        pelvis_.add(0.6f * grasp, {10.f + 14.f * hop, 0.f, 0.f});
        chest_.add(0.6f * grasp, {6.f + 16.f * hop, 0.f, 0.f});
        pelvis_.add(r.hangs_, {0.f, 0.f, 0.f});
        chest_.add(r.hangs_, {2.f, 0.f, 0.f});
        head_.add(r.hangs_, {-26.f, 0.f, 0.f});
        pelvis_.add(r.chest_, {10.f, 3.f, 2.f});
        chest_.add(r.chest_, {26.f, 0.f, 0.f});
        head_.add(r.chest_, {2.f, 0.f, 0.f});
    } else {
        pelvis_.add(grasp, {22.f + 22.f * low, 0.f, 0.f});
        chest_.add(grasp, {mix(56.f, 24.f, smooth(0.6f, 1.2f, h)) + 34.f * low, 0.f, 0.f});
        head_.add(grasp, {24.f, 0.f, 0.f});
    }
    pelvis_.add(prop, {28.f, 0.f, 4.f});
    chest_.add(prop, {mix(70.f, 52.f, smooth(0.7f, 1.1f, h)) + 22.f * low, 0.f, 2.f});
    head_.add(prop, {26.f, 0.f, 0.f});
    // the hips go up over the hands, the right one first
    pelvis_.add(first - 0.10f, {29.f, -6.f, -9.f});
    pelvis_.add(first, {25.f, -8.f, -7.f});
    chest_.add(first - 0.04f, {hops ? 101.f : 94.f, 0.f, -3.f});
    head_.add(first, {48.f, 0.f, 0.f});
    pelvis_.add(second - 0.06f, {26.f, 0.f, -2.f});
    chest_.add(second - 0.06f, {38.f, 0.f, 0.f});
    pelvis_.add(end, {4.f, 0.f, 0.f});
    chest_.add(end, {6.f, 0.f, 0.f});
    head_.add(end, {2.f, 0.f, 0.f});

    // --- the feet: the right one goes up first
    const Vector3 up[2] = {{0.10f, h, edge + 0.33f}, {-0.15f, h, edge + 0.10f}};
    const float ground[2] = {high ? r.leaves_ : hops ? r.leaves_ + 0.02f : first - 0.02f, r.leaves_};
    for (int i = 0; i < 2; ++i) {
        auto& leg = leg_[i];
        const float side = i == 0 ? 1.f : -1.f, lands = i == 0 ? second : first, lifts = ground[i];
        leg.contacts.push_back({0.f, lifts, stands[i].base, stands[i].yaw});
        leg.contacts.push_back({lands, end + 1.f, up[i], side * (i == 1 ? 14.f : 7.f) * kDeg});
        leg.pitch = {{0.f, stands[i].pitch / kDeg}, {0.45f * lifts, high ? -24.f : -9.f}, {lifts, -50.f, -180.f}, {lifts + 0.02f, 4.f}, {lands, 4.f}, {lands + 0.08f, 0.f}};
        if (i == 1) {// its heel comes up while the knee is far ahead of it
            leg.pitch.add(first + 0.24f, -15.f);
            leg.pitch.add(second + 0.04f, -12.f);
            leg.pitch.add(end, 0.f);
        }
        std::vector<std::pair<float, Vector3>> keys;
        const float x = 0.10f * side;
        const auto front = [&](float t, float below, float away) {// that far under the hips and from the wall
            keys.push_back({t, Vector3(x, r.hips_(t).y - below, edge - away)});
        };
        if (high) {// the soles push against the wall while the arms pull
            const float hang = r.hangs_, chest = r.chest_;
            if (grasp > lifts + 0.08f) front(grasp - 0.02f, 0.86f, 0.33f);
            if (i == 1) {
                front(hang, 0.76f, 0.24f);
                front(mix(hang, chest, 0.55f), 0.62f, 0.21f);
                front(chest, 0.76f, 0.22f);
                front(prop - 0.05f, 0.72f, 0.25f);
            } else {
                front(hang + 0.05f, 0.80f, 0.30f);
                front(mix(hang, chest, 0.6f), 0.80f, 0.27f);
                front(chest + 0.10f, 0.64f, 0.21f);
                front(prop + 0.05f, 0.76f, 0.24f);
                front(first, 0.78f, 0.24f);
            }
        } else if (i == 1) {
            if (hops) front(prop - 0.04f, 0.70f, 0.28f);
        } else if (hops) {
            front(prop, 0.76f, 0.30f);
            front(first, 0.76f, 0.26f);
        }
        // over the edge: up in front of it first, the right one a little to the side, then forward
        const float wide = i == 1 ? 0.18f * side : 0.12f * side, over = lands - (i == 0 ? 0.17f : 0.12f);
        if (over > lifts + 0.05f) keys.push_back({over, Vector3(wide, h + 0.115f, edge - 0.17f)});
        keys.push_back({lands - 0.05f, Vector3(mix(wide, up[i].x, 0.5f), h + 0.17f, mix(edge - 0.17f, up[i].z, 0.70f))});
        swing(i, keys, lifts, lands);
        leg.stretch = {{0.f, 20.f}, {lifts + 0.1f, high ? -12.f : 20.f}, {prop, high ? -8.f : 14.f}, {over, -10.f}, {lands, 0.f}};
        leg.splay = {{0.f, 4.f}, {grasp, 8.f}, {std::max(prop, grasp + 0.05f), 16.f}, {lands - 0.05f, i == 1 ? 26.f : 14.f}, {end, 5.f}};
    }

    // --- the hands: over the edge from below, or flat on top
    for (int i = 0; i < 2; ++i) {
        auto& arm = arm_[i];
        const float side = i == 0 ? 1.f : -1.f, x = side * 0.25f;
        const Vector3 flat = normalized({-0.15f, 0.f, 1.f}), down(0.f, -1.f, 0.f);
        const float lets = first + (i == 0 ? 0.09f : 0.02f);
        arm.from = grasp;
        arm.to = lets;
        arm.knuckles = Vector3(x, h, edge + 0.155f);
        arm.ahead = flat;
        arm.down = down;
        const Vector3 lies = arm.knuckles - Vector3(flat.x * side, flat.y, flat.z) * 0.088f + Vector3(0.f, arm.thick, 0.f);
        if (high) {
            const Vector3 hook = normalized({-0.20f, 0.62f, 0.80f}), in = orthogonal({0.f, -0.80f, 0.62f}, hook);
            const Vector3 hangs(x, h - 0.052f, edge - 0.062f);
            const float rolls = mix(r.chest_, prop, 0.10f + 0.12f * static_cast<float>(i)), lain = mix(r.chest_, prop, 0.60f + 0.15f * static_cast<float>(i));
            // in front of the chest first, and up along the wall
            arm.wrist = {{0.30f * grasp, {x, 1.12f, edge - 0.15f}}, {0.62f * grasp, {x, mix(1.50f, 1.62f, hop), edge - 0.12f}}, {grasp, hangs}, {rolls, hangs}, {mix(rolls, lain, 0.5f), mix(hangs, lies, 0.5f) + Vector3(0.f, 0.035f, -0.015f)}, {lain, lies}, {end, lies}};
            arm.fingers = {{0.f, hook}, {rolls, hook}, {lain, flat}, {end, flat}};
            arm.palm = {{0.f, in}, {rolls, in}, {lain, down}, {end, down}};
            arm.press = {{lain - 0.02f, 0.f}, {lain + 0.10f, 1.f}};
            arm.elbow = {{0.f, {0.6f, -1.f, 0.f}}, {grasp, {0.5f, -1.f, 0.f}}, {r.hangs_ + 0.1f, {0.22f, -1.f, 0.f}}, {r.chest_, {0.35f, -0.8f, -0.6f}}, {prop, {0.5f, -0.2f, -1.f}}, {end, {0.6f, -0.6f, -0.8f}}};
            arm.curl = {{grasp - 0.10f, 0.05f}, {grasp + 0.03f, 0.40f}, {rolls, 0.40f}, {lain, 0.05f}, {lets, 0.05f}, {lets + 0.2f, 0.25f}};
            arm.raise = {{0.f, 0.f}, {grasp, 24.f}, {r.hangs_, 26.f}, {r.chest_, 8.f}, {prop, -3.f}, {first, -8.f}, {end, 0.f}};
        } else {
            arm.wrist = {{0.25f * grasp, {x, std::min(h + 0.02f, 1.05f), edge - 0.20f}}, {0.60f * grasp, {x, h + 0.12f, edge - 0.10f}}, {grasp, lies}, {end, lies}};
            arm.fingers = {{0.f, flat}, {end, flat}};
            arm.palm = {{0.f, down}, {end, down}};
            arm.press = {{0.75f * grasp, 0.f}, {grasp, 1.f}};
            arm.elbow = {{0.f, {0.6f, -0.6f, -0.8f}}, {end, {0.6f, -0.6f, -0.8f}}};
            arm.curl = {{grasp - 0.10f, 0.12f}, {grasp + 0.02f, 0.05f}, {lets, 0.05f}, {lets + 0.2f, 0.25f}};
            arm.raise = {{0.f, 0.f}, {grasp, 6.f}, {prop, -2.f}, {first, -8.f}, {end, 0.f}};
        }
        arm.reach = {{0.f, 0.f}, {grasp, 12.f}, {prop, 6.f}, {first, 20.f}, {end, 0.f}};
        arm.come = {{0.f, 0.f}, {0.62f * grasp, 1.f}, {lets, 1.f}, {lets + 0.36f, 0.f}};
        arm.turned = {{0.f, 0.f}, {0.95f * grasp, 1.f}, {lets, 1.f}, {lets + 0.36f, 0.f}};
    }
}

HeldPose ObstacleMoves::at(float t) const {

    const auto& r = *route_;
    t = std::clamp(t, 0.f, r.end_);
    Vector3 hips = r.hips_(t);

    HeldPose out;
    out.pelvis = pelvis_(t);
    out.chest = chest_(t);
    out.head = head_(t);
    const Quat pelvis = turned(out.pelvis);
    for (int i = 0; i < 2; ++i) {
        out.foot[i] = foot(i, t, hips, pelvis);
        const auto& a = arm_[i];
        auto& hand = out.hand[i];
        hand.wrist = a.wrist(t);
        hand.fingers = normalized(a.fingers(t));
        hand.palm = orthogonal(a.palm(t), hand.fingers, {0.f, -1.f, 0.f});
        hand.elbow = a.elbow(t);
        if (const float w = a.press.empty() ? 0.f : a.press(t); w > 0.f) {
            const float side = i == 0 ? 1.f : -1.f;
            const auto round = [&](const Vector3& v) { return Vector3(v.x * side, v.y, v.z); };
            const auto p = pressed(body_, a.knuckles, round(a.ahead), round(a.down), hips + character::shoulderAt(body_, i == 0, pelvis, turned(out.chest)),
                                   turned(out.chest) * round(hand.elbow), a.thick);
            hand.wrist = mix(hand.wrist, p.wrist, w);
            hand.fingers = normalized(mix(hand.fingers, round(p.fingers), w));
            hand.palm = orthogonal(mix(hand.palm, round(p.palm), w), hand.fingers, {0.f, -1.f, 0.f});
        }
        hand.come = clamp01(a.come(t));
        hand.turned = clamp01(a.turned(t));
        hand.raise = a.raise(t);
        hand.reach = a.reach(t);
        hand.curl = a.curl(t);
        hand.holds = t >= a.from && t <= a.to;
    }
    if (mirrored_) {
        hips = mirror(hips);
        for (auto* v : {&out.pelvis, &out.chest, &out.head}) *v = Vector3(v->x, -v->y, -v->z);
        std::swap(out.foot[0], out.foot[1]);
        std::swap(out.hand[0], out.hand[1]);
        for (int i = 0; i < 2; ++i) {
            auto& f = out.foot[i];
            f.ankle = mirror(f.ankle);
            f.base = mirror(f.base);
            f.knee = mirror(f.knee);
            f.turn = mirror(f.turn);
            f.yaw = -f.yaw;
            out.hand[i].wrist = mirror(out.hand[i].wrist);
        }
    }

    // --- into the scene
    const auto toScene = [&](const Vector3& p) { return r.obstacle_.start + r.turn_ * (p * r.size_); };
    out.hips = toScene(hips);
    for (auto* v : {&out.pelvis, &out.chest, &out.head}) *v = *v * kDeg;
    for (int i = 0; i < 2; ++i) {
        auto& f = out.foot[i];
        f.ankle = toScene(f.ankle);
        f.base = toScene(f.base);
        f.turn = r.turn_ * f.turn;
        f.yaw += r.obstacle_.yaw;
        out.hand[i].wrist = toScene(out.hand[i].wrist);
    }
    return out;
}
