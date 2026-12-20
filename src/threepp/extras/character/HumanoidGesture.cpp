#include "threepp/extras/character/HumanoidGesture.hpp"

#include "CharacterMath.hpp"

#include <utility>

using namespace threepp;
using namespace threepp::character;

namespace {

    using Gesture = HumanoidGesture;
    using Hand = Gesture::Hand;
    using Pose = Gesture::Pose;
    using Moment = Gesture::Moment;

    // The measures these gestures are written for: scripts/humanoid/rig.py.
    constexpr float kUpperArm = 0.282f, kForearm = 0.252f;
    const Vector3 kShoulder(0.181f, 1.420f, -0.016f);
    constexpr float kHipHeight = 0.945f;

    float turns(float t) { return std::sin(math::TWO_PI * t); }

    // 0 at the ends and 1 between them, `edge` seconds each way.
    float during(float t, float from, float to, float edge) {
        return smooth(from, from + edge, t) * (1.f - smooth(to - edge, to, t));
    }

    // A gesture's own share is multiplied by its weight; this makes it rise and fall on the way there.
    float onTheWay(const Moment& m) { return 4.f * (1.f - m.weight); }

    Gesture make(std::string name, float length, float in, float out, bool standing, std::function<Pose(const Moment&)> pose) {

        Gesture g;
        g.name = std::move(name);
        g.length = length;
        g.in = in;
        g.out = out;
        g.standing = standing;
        g.pose = std::move(pose);
        return g;
    }

    Hand place(Hand::To to, const Vector3& at, const Vector3& fingers, const Vector3& palm, const Vector3& elbow) {

        Hand h;
        h.to = to;
        h.at = at;
        h.fingers = fingers;
        h.palm = palm;
        h.elbow = elbow;
        return h;
    }

    // A hand lying on the front of its own thigh, `down` from the hip.
    Hand onThigh(float down) {

        auto h = place(Hand::To::Thigh, {0.005f, -down, 0.118f}, {-0.12f, -1.f, -0.05f}, {0.f, 0.f, -1.f}, {1.f, -0.5f, -0.5f});
        h.curl = {0.15f, 0.16f, 0.16f, 0.18f, 0.2f};
        return h;
    }

}// namespace

Vector3 Moment::seen(const Vector3& world) const {

    const Vector3 d = (world - position) * (1.f / std::max(size, 1e-6f));
    const float c = std::cos(yaw), s = std::sin(yaw);
    return {d.x * c - d.z * s, d.y, d.x * s + d.z * c};
}

Vector3 Moment::scene(const Vector3& p) const {

    const float c = std::cos(yaw), s = std::sin(yaw);
    return position + Vector3(p.x * c + p.z * s, p.y, -p.x * s + p.z * c) * size;
}

Hand Hand::arm(const Vector3& upper, const Vector3& fore) {

    Hand h;
    const Vector3 u = normalized(upper, {0.f, -1.f, 0.f}), f = normalized(fore, u);
    h.at = u * kUpperArm + f * kForearm;
    h.elbow = u;
    h.fingers = f;
    return h;
}

Hand& Hand::fist(bool index, bool thumb) {

    curl = {thumb ? 0.f : 0.85f, index ? 0.f : 0.95f, 0.95f, 0.95f, 0.95f};
    return *this;
}

// ---------------------------------------------------------------------- once, then over

Gesture Gesture::wave() {

    return make("wave", 2.7f, 0.45f, 0.5f, false, [](const Moment& m) {
        const float a = 25.f * during(m.time, 0.2f, 2.5f, 0.3f);
        const float fore = (9.f + a * turns(1.9f * (m.time - 0.30f))) * kDeg, hand = (5.f + 1.35f * a * turns(1.9f * (m.time - 0.36f))) * kDeg;
        Pose p;
        auto& h = p.right.emplace(Hand::arm({0.84f, -0.20f, 0.42f}, {std::sin(fore), std::cos(fore), 0.16f}));
        h.fingers.set(std::sin(hand), std::cos(hand), 0.02f);
        h.palm.set(0.f, 0.f, 1.f);
        h.raise = 8.f;
        h.curl = {0.05f, 0.04f, 0.05f, 0.07f, 0.1f};
        p.chest.set(0.f, 3.f, 3.f);
        p.head.set(-2.f, -2.f, -7.f);
        return p;
    });
}

Gesture Gesture::beckon() {

    return make("beckon", 2.5f, 0.45f, 0.45f, false, [](const Moment& m) {
        const float s = during(m.time, 0.4f, 2.2f, 0.1f) * (0.5f - 0.5f * std::cos(math::TWO_PI * 1.55f * (m.time - 0.4f)));
        const float fore = (22.f + 34.f * s) * kDeg, hand = (14.f + 78.f * s) * kDeg;
        Pose p;
        auto& h = p.right.emplace(Hand::arm({0.26f, -0.86f, 0.50f}, {-0.06f, std::sin(fore), std::cos(fore)}));
        h.fingers.set(-0.05f, std::sin(hand), std::cos(hand));
        h.palm.set(-0.05f, std::cos(hand), -std::sin(hand));
        const float c = 0.08f + 0.55f * s;
        h.curl = {0.15f, c, c + 0.02f, c + 0.04f, c + 0.06f};
        p.head.set(2.f - 5.f * s, 0.f, -4.f);
        p.chest.set(2.f, 0.f, 0.f);
        return p;
    });
}

Gesture Gesture::thumbsUp() {

    return make("thumbs up", 2.1f, 0.35f, 0.45f, false, [](const Moment& m) {
        // a small push forward as it arrives
        const float push = smooth(0.25f, 0.45f, m.time) - 0.4f * smooth(0.45f, 0.75f, m.time);
        Pose p;
        auto& h = p.right.emplace(Hand::arm({0.26f, -0.80f + 0.30f * push, 0.55f}, {-0.10f, 0.42f - 0.12f * push, 0.90f}));
        h.fingers.set(-0.18f, 0.06f, 1.f);
        h.palm.set(-1.f, 0.f, -0.18f);
        h.fist(false, true);
        p.head.set(4.f * during(m.time, 0.3f, 0.9f, 0.25f), 0.f, -5.f);
        p.chest.set(1.f, 3.f, 0.f);
        return p;
    });
}

Gesture Gesture::salute() {

    return make("salute", 2.2f, 0.32f, 0.35f, false, [](const Moment&) {
        Pose p;
        auto& h = p.right.emplace(place(Hand::To::Head, {0.205f, -0.020f, 0.098f}, {-0.70f, 0.70f, -0.12f}, {-0.50f, -0.42f, 0.55f}, {0.85f, -0.55f, 0.50f}));
        h.raise = 5.f;
        h.curl = {0.35f, 0.02f, 0.02f, 0.02f, 0.03f};
        // the other arm straight down
        auto& l = p.left.emplace(Hand::arm({0.12f, -1.f, 0.f}, {0.04f, -1.f, 0.04f}));
        l.palm.set(-1.f, 0.f, 0.f);
        p.chest.set(-3.f, 0.f, 0.f);
        p.head.set(-2.f, 0.f, 0.f);
        return p;
    });
}

Gesture Gesture::clap() {

    return make("clap", 2.6f, 0.35f, 0.45f, false, [](const Moment& m) {
        const float beat = fract(3.5f * (m.time - 0.22f));
        // together fast, apart slowly
        const float open = beat < 0.62f ? smooth(0.f, 0.62f, beat) : 1.f - smooth(0.62f, 1.f, beat) * 1.f;
        const float turned = 20.f * open * kDeg;
        Pose p;
        auto h = place(Hand::To::Chest, {0.027f + 0.100f * open, -0.165f - 0.012f * open, 0.275f}, {std::sin(turned), 0.60f, 0.80f}, {-1.f, 0.f, 0.f}, {0.9f, -1.f, -0.2f});
        h.palm.set(-std::cos(turned), 0.f, std::sin(turned));
        h.curl = {0.12f, 0.05f, 0.05f, 0.07f, 0.1f};
        p.left = p.right = h;
        p.right->at.y += 0.012f;
        p.chest.set(3.f, 0.f, 0.f);
        p.head.set(2.f + 2.f * turns(0.9f * m.time), 0.f, 3.f * turns(0.6f * m.time));
        return p;
    });
}

Gesture Gesture::cheer() {

    return make("cheer", 2.7f, 0.35f, 0.5f, false, [](const Moment& m) {
        const float bounce = 0.5f - 0.5f * std::cos(math::TWO_PI * 2.2f * (m.time - 0.2f));
        Pose p;
        auto h = Hand::arm({0.62f, 0.66f + 0.18f * bounce, 0.22f}, {0.05f - 0.20f * (1.f - bounce), 1.f, 0.05f + 0.20f * (1.f - bounce)});
        h.palm.set(-0.2f, 0.f, 1.f);
        h.fist();
        h.raise = 12.f + 6.f * bounce;
        p.left = p.right = h;
        p.chest.set(-6.f, 0.f, 0.f);
        p.head.set(-13.f, 0.f, 5.f * turns(0.55f * m.time));
        p.hips.y = -0.055f * (1.f - bounce);
        return p;
    });
}

Gesture Gesture::shrug() {

    return make("shrug", 1.8f, 0.35f, 0.5f, false, [](const Moment&) {
        Pose p;
        auto h = Hand::arm({0.34f, -0.95f, 0.14f}, {0.62f, 0.16f, 0.74f});
        h.fingers.set(0.85f, 0.05f, 0.50f);
        h.palm.set(0.05f, 1.f, 0.f);
        h.raise = 14.f;
        h.reach = 5.f;
        h.curl = {0.1f, 0.1f, 0.14f, 0.2f, 0.25f};
        p.left = p.right = h;
        p.head.set(3.f, 0.f, 10.f);
        p.chest.set(-2.f, 0.f, 0.f);
        return p;
    });
}

Gesture Gesture::nod() {

    return make("nod", 1.7f, 0.15f, 0.3f, false, [](const Moment& m) {
        Pose p;
        p.head.x = 19.f * during(m.time, 0.05f, 1.5f, 0.1f) * (0.5f - 0.5f * std::cos(math::TWO_PI * 1.55f * m.time)) * (1.f - 0.25f * m.time);
        p.chest.x = 0.12f * p.head.x;
        return p;
    });
}

Gesture Gesture::shakeHead() {

    return make("shake head", 1.9f, 0.15f, 0.35f, false, [](const Moment& m) {
        Pose p;
        p.head.set(4.f, 25.f * turns(1.5f * m.time) * (1.f - 0.2f * m.time), 0.f);
        p.chest.y = 0.10f * p.head.y;
        return p;
    });
}

Gesture Gesture::bow() {

    return make("bow", 3.2f, 0.45f, 0.5f, true, [](const Moment& m) {
        const float b = smooth(0.15f, 1.0f, m.time) * (1.f - smooth(1.75f, 2.7f, m.time));
        Pose p;
        auto& r = p.right.emplace(place(Hand::To::Chest, {0.095f, -0.260f, 0.150f}, {-1.f, 0.12f, 0.06f}, {0.f, 0.f, -1.f}, {1.f, -0.6f, -0.1f}));
        r.curl = {0.15f, 0.06f, 0.06f, 0.08f, 0.1f};
        auto& l = p.left.emplace(place(Hand::To::Thigh, {0.085f, -0.150f, 0.055f}, {0.f, -1.f, 0.12f}, {-1.f, 0.f, 0.f}, {0.6f, 0.f, -1.f}));
        l.curl = {0.15f, 0.1f, 0.1f, 0.12f, 0.15f};
        p.pelvis.x = 24.f * b;
        p.chest.x = 46.f * b;
        p.head.x = 30.f * b;
        p.hips = Vector3(0.f, -0.012f, -0.115f) * b;
        return p;
    });
}

Gesture Gesture::stretch() {

    return make("stretch", 4.0f, 0.45f, 0.45f, true, [](const Moment& m) {
        const float sway = turns(0.42f * (m.time - 0.9f)) * during(m.time, 0.9f, 3.1f, 0.4f);
        Pose p;
        // up in front of the body and down at its sides
        const float up = smooth(0.05f, 1.25f, m.time), down = smooth(2.75f, 3.85f, m.time);
        const auto path = [&](const Vector3& low, const Vector3& front, const Vector3& top, const Vector3& out) {
            const float u = down > 0.f ? 1.f - down : up;
            const Vector3& by = down > 0.f ? out : front;
            return normalized(mix(mix(low, by, u), mix(by, top, u), u));
        };
        auto h = Hand::arm(path({0.16f, -1.f, 0.10f}, {0.22f, -0.1f, 1.f}, {0.42f, 0.92f, -0.02f}, {1.f, 0.f, 0.15f}),
                           path({-0.02f, -1.f, 0.30f}, {-0.20f, 0.2f, 1.f}, {-0.48f, 0.88f, 0.02f}, {1.f, 0.1f, 0.25f}));
        h.fingers = path({-0.02f, -1.f, 0.25f}, {-0.45f, -0.1f, 1.f}, {-0.75f, 0.55f, 0.f}, {1.f, 0.15f, 0.25f});
        h.palm = path({-1.f, 0.f, 0.f}, {-0.3f, -0.6f, -0.5f}, {0.45f, 0.85f, 0.1f}, {0.f, -1.f, 0.3f});
        h.raise = 20.f * (down > 0.f ? 1.f - down : up);
        h.curl = {0.2f, 0.12f, 0.12f, 0.12f, 0.15f};
        p.left = p.right = h;
        const float tall = up * (1.f - down);
        p.pelvis.z = 2.f * sway;
        p.chest.set(-11.f * tall, 0.f, 11.f * sway);
        p.head.set(-16.f * tall, 0.f, 9.f * sway);
        p.hips.set(-0.020f * sway, 0.f, 0.03f * tall);
        return p;
    });
}

Gesture Gesture::point(const std::optional<Vector3>& target) {

    return make("point", 2.1f, 0.38f, 0.5f, false, [target](const Moment& m) {
        Vector3 way(-0.10f, 0.f, 1.f);// from the left shoulder, as a left hand does it
        bool left = false;
        if (target) {
            const Vector3 p = m.seen(*target);
            left = p.x > 0.25f * std::max(p.z, 0.f) + 0.1f;
            way = p - Vector3(left ? kShoulder.x : -kShoulder.x, kShoulder.y, kShoulder.z);
        }
        way = normalized(way, {0.f, 0.f, 1.f});
        const float yaw = std::atan2(way.x, way.z) * math::RAD2DEG, down = -std::asin(std::clamp(way.y, -1.f, 1.f)) * math::RAD2DEG;
        const Vector3 own(target && left ? way.x : -way.x, way.y, way.z);
        Hand h;
        if (target) {
            h.to = Hand::To::World;
            h.at = *target;
        } else {
            h.at = way * 0.53f;
        }
        h.fingers = target ? own : way;
        h.palm = cross(h.fingers, normalized(Vector3(-0.35f, 1.f, 0.f)));// thumb up and a little in
        h.palm = h.palm.x > 0.f ? h.palm * -1.f : h.palm;
        h.elbow.set(0.5f, -1.f, -0.1f);
        h.raise = 4.f;
        h.reach = 8.f;
        h.fist(true);
        Pose p;
        (left ? p.left : p.right) = h;
        if (target) {
            p.chest.y = std::clamp(0.40f * yaw, -45.f, 45.f);
            p.head.set(std::clamp(0.75f * down, -40.f, 40.f), std::clamp(0.85f * yaw, -75.f, 75.f), 0.f);
        } else {
            p.chest.y = 7.f;// the shoulder goes with the arm
        }
        return p;
    });
}

Gesture Gesture::pickUp() {

    return make("pick up", 2.6f, 0.20f, 0.35f, true, [](const Moment& m) {
        const float b = smooth(0.f, 1.15f, m.time) * (1.f - smooth(1.45f, 2.5f, m.time));// how far down it is
        Pose p;
        const Vector3 hang(-0.26f, 0.87f, 0.07f), held(-0.18f, 1.02f, 0.30f), ground(-0.17f, 0.172f, 0.30f);
        auto& r = p.right.emplace(place(Hand::To::World, m.scene(mix(m.time < 1.3f ? hang : held, ground, b) + Vector3(-0.28f * b * (1.f - b), 0.f, 0.f)), {0.f, -1.f, 0.22f}, {-0.3f, -0.1f, -1.f}, {0.8f, 0.2f, -1.f}));
        const float grip = smooth(1.10f, 1.35f, m.time);
        r.fingers = normalized(mix(Vector3(-0.05f, -1.f, 0.25f), Vector3(-0.25f, -0.2f, 1.f), grip * (1.f - b)));
        r.curl = {0.15f + 0.35f * grip, 0.12f + 0.43f * grip, 0.12f + 0.45f * grip, 0.14f + 0.46f * grip, 0.16f + 0.48f * grip};
        p.left = onThigh(0.30f);
        p.left->at.x = 0.015f;
        p.pelvis.x = 34.f * b;
        p.chest.x = 70.f * b;
        p.head.x = 38.f * b;
        p.hips.set(0.f, -0.47f * b, -0.17f * b);
        return p;
    });
}

// ---------------------------------------------------------------------- until stopped

Gesture Gesture::think() {

    return make("think", 0.f, 0.6f, 0.5f, false, [](const Moment& m) {
        Pose p;
        const float drift = turns(0.11f * m.time);
        auto& r = p.right.emplace(place(Hand::To::Head, {0.045f, -0.100f, 0.112f}, {-0.30f, 1.f, -0.12f}, {-0.25f, -0.1f, -1.f}, {0.35f, -1.f, 0.30f}));
        r.curl = {0.25f, 0.45f, 0.75f, 0.8f, 0.85f};
        // the other hand under the elbow
        auto& l = p.left.emplace(place(Hand::To::Chest, {-0.015f, -0.262f, 0.205f}, {-1.f, 0.f, 0.05f}, {0.f, 1.f, -0.15f}, {1.f, -0.75f, 0.f}));
        l.curl = {0.3f, 0.3f, 0.3f, 0.32f, 0.35f};
        p.chest.set(2.f, -3.f, 0.f);
        p.head.set(5.f + 2.f * turns(0.07f * m.time), 9.f * drift, -8.f);
        return p;
    });
}

Gesture Gesture::crossArms() {

    return make("cross arms", 0.f, 0.6f, 0.5f, false, [](const Moment&) {
        Pose p;
        auto& l = p.left.emplace(place(Hand::To::Chest, {-0.060f, -0.235f, 0.165f}, {-1.f, 0.10f, -0.22f}, {0.f, -0.2f, -1.f}, {1.f, -0.85f, 0.1f}));
        l.curl = {0.2f, 0.2f, 0.2f, 0.22f, 0.25f};
        auto& r = p.right.emplace(place(Hand::To::Chest, {-0.070f, -0.182f, 0.252f}, {-1.f, 0.20f, -0.42f}, {-0.35f, 0.f, -1.f}, {1.f, -0.85f, 0.2f}));
        r.curl = {0.25f, 0.28f, 0.28f, 0.3f, 0.32f};
        p.chest.set(-2.f, 0.f, 0.f);
        p.head.set(1.f, 0.f, 0.f);
        return p;
    });
}

Gesture Gesture::handsOnHips() {

    return make("hands on hips", 0.f, 0.5f, 0.45f, false, [](const Moment&) {
        Pose p;
        auto h = place(Hand::To::Hips, {0.232f, 0.098f, -0.022f}, {-0.44f, -0.42f, 0.79f}, {-0.84f, -0.2f, -0.50f}, {1.f, 0.05f, -0.45f});
        h.curl = {0.1f, 0.25f, 0.25f, 0.27f, 0.3f};
        p.left = p.right = h;
        p.chest.set(-3.f, 0.f, 0.f);
        return p;
    });
}

Gesture Gesture::talk() {

    return make("talk", 0.f, 0.5f, 0.5f, false, [](const Moment& m) {
        // Each hand comes up, beats a few times with what is said, and rests.
        const auto hand = [&](float ahead, float pace) {
            const float t = m.time + ahead;
            const float lively = smooth(-0.35f, 0.45f, turns(0.13f * pace * t) + 0.45f * turns(0.31f * t + 0.2f));
            const float up = turns(0.95f * pace * t) * 0.6f + turns(1.63f * t + 0.3f) * 0.4f, aside = turns(0.41f * pace * t + 0.1f);
            Hand h = Hand::arm({0.24f, -1.f, 0.10f + 0.16f * lively}, {0.04f + 0.24f * aside * lively, -0.30f + lively * (0.48f + 0.22f * up), 0.95f});
            const float open = 0.5f + 0.5f * aside * lively;
            h.fingers.set(-0.05f + 0.40f * aside * lively, h.fingers.y + 0.14f * lively * turns(0.95f * pace * (t - 0.07f)), 1.f);
            h.palm.set(-0.9f + 0.5f * open, 0.15f + 0.75f * open * lively, -0.1f);
            const float c = 0.30f - 0.16f * lively * (0.5f + 0.5f * up);
            h.curl = {0.15f, c, c + 0.04f, c + 0.08f, c + 0.12f};
            return h;
        };
        Pose p;
        p.left = hand(3.1f, 1.f);
        p.right = hand(0.f, 1.13f);
        p.chest.set(1.5f * turns(0.23f * m.time), 4.f * turns(0.17f * m.time), 0.f);
        p.head.set(2.5f * turns(0.47f * m.time) + 2.f * turns(1.1f * m.time), 7.f * turns(0.19f * m.time), 4.f * turns(0.14f * m.time + 0.3f));
        return p;
    });
}

Gesture Gesture::dance() {

    // Step, touch, step, touch, with the arms against it: eight beats to the bar, 116 a minute.
    return make("dance", 0.f, 0.5f, 0.5f, true, [](const Moment& m) {
        const float beat = m.time * 116.f / 60.f;
        const float b = std::fmod(beat, 8.f);
        constexpr float far = 0.19f, narrow = 0.085f;
        // The place of a foot in the scene's sideways direction, and how high it is, over the bar: the
        // right foot steps out, the left one comes, the left one goes back, the right one comes; then
        // the same to the left.
        const auto steps = [&](bool left) {
            const float side = left ? 1.f : -1.f;
            // beats at which this foot moves, and where to
            const std::pair<float, float> ways[2][4] = {
                    {{0.f, -narrow - far}, {3.f, -narrow}, {5.f, narrow}, {6.f, -narrow}},// right
                    {{1.f, -narrow}, {2.f, narrow}, {4.f, narrow + far}, {7.f, narrow}}}; // left
            const auto& w = ways[left ? 1 : 0];
            float x = w[3].second, lift = 0.f;
            for (const auto& [at, to] : w) {
                const float u = clamp01((b - at + 0.12f) / 0.62f);
                if (b < at - 0.12f) break;
                lift = std::sin(math::PI * u);
                x = mix(x, to, smooth(0.f, 1.f, u));
            }
            Gesture::Foot f;
            f.at.set(x * side, 0.045f * lift, 0.015f);
            f.pitch = -16.f * lift;
            return f;
        };
        const auto l = steps(true), r = steps(false);
        const float middle = 0.5f * (l.at.x - r.at.x);
        // down on the beat, up between
        const float down = 0.5f + 0.5f * std::cos(math::TWO_PI * (beat - 0.06f));
        const float half = turns(0.5f * beat + 0.12f), whole = turns(0.25f * beat);
        Pose p;
        p.leftFoot = l;
        p.rightFoot = r;
        p.hips.set(middle + 0.030f * half, -0.030f - 0.040f * down, -0.02f);
        p.pelvis.set(3.f + 5.f * down, 7.f * whole, 5.f * half);
        p.chest.set(6.f + 4.f * (1.f - down), -12.f * whole, -7.f * half);
        p.head.set(-4.f + 8.f * down, 5.f * whole, 6.f * half);
        const auto hand = [&](float s) {
            // the elbows go out and in, one hand high while the other is low
            const float high = 0.5f + 0.5f * s;
            Hand h = Hand::arm({0.62f - 0.18f * down, -0.80f + 0.20f * high, 0.24f + 0.10f * high}, {-0.38f, -0.10f + 0.85f * high, 0.80f});
            h.fingers.set(-0.30f, 0.05f + 0.75f * high, 0.75f);
            h.palm.set(-0.75f, -0.55f, 0.1f);
            h.raise = 3.f + 4.f * high;
            h.curl = {0.35f, 0.55f, 0.58f, 0.6f, 0.62f};
            return h;
        };
        p.left = hand(half);
        p.right = hand(-half);
        return p;
    });
}

Gesture Gesture::kneel() {

    return make("kneel", 0.f, 0.95f, 0.85f, true, [](const Moment& m) {
        Pose p;
        p.hips.set(0.f, 0.487f - kHipHeight, 0.02f);
        p.chest.x = 4.f + 20.f * onTheWay(m);
        p.pelvis.x = 4.f * onTheWay(m);
        Foot l, r;
        l.at.set(0.115f, 0.f, 0.36f);
        l.at.y = 0.030f * onTheWay(m);
        r.at.set(0.100f, 0.035f * onTheWay(m), -0.585f);
        r.out = 2.f;
        r.pitch = -78.f;
        p.leftFoot = l;
        p.rightFoot = r;
        p.left = onThigh(0.335f);
        return p;
    });
}

Gesture Gesture::sit(const std::optional<float>& seat) {

    return make("sit", 0.f, 1.05f, 0.95f, true, [seat](const Moment& m) {
        constexpr float back = 0.42f;// a thigh's length: the shins are upright
        float high = seat.value_or(0.46f);
        if (!seat && m.ground) {
            if (const auto there = m.ground({0.f, 0.f, -back}); there && *there > 0.25f && *there < 0.65f) high = *there;
        }
        Pose p;
        // the weight stays over the feet on the way down and up
        p.hips.set(0.f, high + 0.116f - kHipHeight, -back);
        p.pelvis.x = -7.f + 22.f * onTheWay(m);
        p.chest.x = -1.f + 38.f * onTheWay(m) + 0.8f * turns(0.24f * m.time);
        p.head.x = -10.f * onTheWay(m);
        p.left = onThigh(0.31f);
        p.right = onThigh(0.30f);
        return p;
    });
}

// ---------------------------------------------------------------------- by name

namespace {

    const std::vector<std::function<Gesture()>>& all() {

        static const std::vector<std::function<Gesture()>> makers{
                Gesture::wave, [] { return Gesture::point(); }, Gesture::beckon, Gesture::thumbsUp, Gesture::salute,
                Gesture::clap, Gesture::cheer, Gesture::shrug, Gesture::nod, Gesture::shakeHead, Gesture::bow,
                Gesture::stretch, Gesture::pickUp, Gesture::think, Gesture::crossArms, Gesture::handsOnHips,
                Gesture::talk, Gesture::dance, Gesture::kneel, [] { return Gesture::sit(); }};
        return makers;
    }

}// namespace

const std::vector<std::string>& Gesture::names() {

    static const std::vector<std::string> names = [] {
        std::vector<std::string> out;
        for (const auto& make : all()) out.push_back(make().name);
        return out;
    }();
    return names;
}

std::optional<Gesture> Gesture::named(const std::string& name) {

    for (std::size_t i = 0; i < names().size(); ++i) {
        if (names()[i] == name) return all()[i]();
    }
    return std::nullopt;
}
