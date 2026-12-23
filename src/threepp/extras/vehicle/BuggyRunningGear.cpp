// The buggy's wheels, brakes, suspension and controls.

#include "BuggyLayout.hpp"
#include "BuggyParts.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;
using namespace threepp::vehicle;
using namespace threepp::vehicle::build;

namespace {

    constexpr float kTau = math::TWO_PI;
    constexpr float kRim = 0.195f;// radius of the bead's seat

    // From the y axis, which shapes are turned about, to the axle.
    Matrix4 axle() {
        Matrix4 m;
        m.makeBasis({0.f, 1.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 0.f, -1.f});
        return m;
    }

    // ------------------------------------------------------------------ the tyre

    // Half of the carcass from the bead over the sidewall to the middle of the tread, (x, radius).
    const Outline kCarcass{{0.106f, 0.190f}, {0.116f, 0.206f}, {0.129f, 0.232f}, {0.139f, 0.264f}, {0.144f, 0.296f}, {0.144f, 0.322f},
                           {0.139f, 0.344f}, {0.130f, 0.361f}, {0.117f, 0.374f}, {0.099f, 0.383f}, {0.075f, 0.389f}, {0.050f, 0.3925f},
                           {0.025f, 0.394f}, {0.f, 0.3945f}};
    constexpr float kLug = Buggy::wheelRadius - 0.3945f;

    // The tread's surface: u along the section from the middle, to the outside.
    struct Tread {

        std::vector<float> along;

        Tread() {
            along.resize(kCarcass.size());
            float s = 0.f;
            for (std::size_t i = kCarcass.size(); i-- > 0;) {
                along[i] = s;
                if (i > 0) s += std::hypot(kCarcass[i].x - kCarcass[i - 1].x, kCarcass[i].y - kCarcass[i - 1].y);
            }
        }

        // `up` from the carcass at u, `a` round the wheel.
        [[nodiscard]] Vector3 at(float u, float a, float up) const {

            const float w = std::abs(u);
            std::size_t i = kCarcass.size() - 1;
            while (i > 1 && along[i - 1] < w) --i;
            const float t = std::clamp((w - along[i]) / (along[i - 1] - along[i]), 0.f, 1.f);
            const auto& p = kCarcass[i];
            const auto& q = kCarcass[i - 1];
            const float dx = q.x - p.x, dr = q.y - p.y, l = std::hypot(dx, dr);
            const float x = p.x + dx * t - dr / l * up, r = p.y + dr * t + dx / l * up;
            return {std::copysign(1.f, u) * x, r * std::cos(a), r * std::sin(a)};
        }
    };

    // A block of rubber from u0 to u1, swept back towards the outside, with sloping sides.
    Solid lug(const Tread& tread, float u0, float u1, float a, float wide, float high0, float high1, float sweep, int steps) {

        const float side = std::copysign(1.f, u1);
        std::vector<Path> sections;
        for (int j = -1; j <= steps + 1; ++j) {
            const bool end = j < 0 || j > steps;
            const float f = std::clamp(static_cast<float>(j) / static_cast<float>(steps), 0.f, 1.f);
            float u = u0 + (u1 - u0) * f;
            if (j < 0) u -= side * 0.004f;
            if (j > steps) u += side * 0.004f;
            const float high = (high0 + (high1 - high0) * f) * (end ? 0.35f : 1.f);
            const float middle = a - sweep * std::abs(u) / Buggy::wheelRadius;
            const float half = 0.5f * wide / Buggy::wheelRadius;
            sections.push_back({tread.at(u, middle - half * 1.12f, -0.004f), tread.at(u, middle - half * 0.94f, high),
                                tread.at(u, middle + half * 0.94f, high), tread.at(u, middle + half * 1.12f, -0.004f)});
        }
        return loft(sections);
    }

    void tyre(Part& out) {

        const Tread tread;
        Outline section;
        for (const auto& p : kCarcass) section.emplace_back(p.y, p.x);
        for (std::size_t i = kCarcass.size() - 1; i-- > 0;) section.emplace_back(kCarcass[i].y, -kCarcass[i].x);
        out.add(revolved(section, 88, true), Slot::Rubber, axle(), 0.f, 50.f);

        constexpr int pitches = 19;
        for (int k = 0; k < pitches; ++k) {
            for (const float side : {-1.f, 1.f}) {
                const float step = kTau / pitches, a = step * (static_cast<float>(k) + (side > 0.f ? 0.5f : 0.f));
                // a long and a short one in the middle, by turns
                out.add(lug(tread, side * 0.007f, side * (k % 2 ? 0.066f : 0.054f), a + 0.27f * step, 0.054f, kLug, kLug, 0.6f, 3), Slot::Rubber, 0.0022f, 25.f);
                // over the shoulder and down the sidewall
                out.add(lug(tread, side * (k % 2 ? 0.078f : 0.068f), side * (k % 2 ? 0.150f : 0.172f), a - 0.02f * step, 0.060f, kLug, 0.012f, 0.42f, 6),
                        Slot::Rubber, 0.0022f, 25.f);
                out.add(lug(tread, side * 0.150f, side * 0.183f, a + 0.47f * step, 0.030f, 0.006f, 0.005f, 0.1f, 2), Slot::Rubber, 0.0015f, 25.f);
            }
        }
        // a rib that keeps stones off the rim, and a fine one above it
        for (const float side : {-1.f, 1.f}) {
            const Outline rib{{0.200f, side * 0.110f}, {0.208f, side * 0.123f}, {0.219f, side * 0.129f}, {0.226f, side * 0.127f}, {0.226f, side * 0.118f}, {0.204f, side * 0.104f}};
            out.add(revolved(rib, 72, true), Slot::Rubber, axle(), 0.f, 50.f);
            const Outline line{{0.250f, side * 0.130f}, {0.250f, side * 0.1385f}, {0.2525f, side * 0.1395f}, {0.255f, side * 0.139f}, {0.255f, side * 0.130f}};
            out.add(revolved(line, 72, true), Slot::Rubber, axle(), 0.f, 50.f);
        }
    }

    // ------------------------------------------------------------------ the rim

    void rim(Part& out) {

        constexpr float half = 0.112f;
        const Outline barrel{{kRim + 0.014f, -half - 0.002f}, {kRim + 0.014f, -half + 0.006f}, {kRim, -half + 0.013f}, {kRim - 0.002f, -0.045f},
                             {kRim - 0.013f, -0.028f}, {kRim - 0.013f, 0.012f}, {kRim, 0.032f}, {kRim, half - 0.004f}, {kRim - 0.006f, half + 0.002f},
                             {kRim - 0.018f, half + 0.002f}, {kRim - 0.0205f, half - 0.008f}, {kRim - 0.0205f, -half}, {kRim - 0.012f, -half - 0.002f}};
        out.add(revolved(barrel, 64, true), Slot::Rim, axle(), 0.f, 32.f);

        // the ring that clamps the bead, scalloped between its bolts
        constexpr int bolts = 24;
        Path outer, inner;
        for (int i = 0; i < bolts * 4; ++i) {
            const float a = kTau * static_cast<float>(i) / (bolts * 4);
            const float r = kRim + 0.0175f + 0.0022f * std::cos(a * bolts);
            outer.emplace_back(0.f, r * std::cos(a), r * std::sin(a));
            inner.emplace_back(0.f, (kRim - 0.013f) * std::cos(a), (kRim - 0.013f) * std::sin(a));
        }
        const auto shifted = [](Path p, float x) {
            for (auto& v : p) v.x += x;
            return p;
        };
        out.add(loft({shifted(outer, half - 0.001f), shifted(outer, half + 0.011f), shifted(inner, half + 0.014f), shifted(inner, half - 0.001f)}, true), Slot::Ring, 0.0016f, 25.f);
        for (int i = 0; i < bolts; ++i) {
            const float a = kTau * static_cast<float>(i) / bolts, r = kRim + 0.0085f;
            out.bolt({half + 0.0115f, r * std::cos(a), r * std::sin(a)}, {1.f, 0.f, 0.f}, 0.0066f);
        }

        // --- six forked spokes that run from the hub out to the lip
        for (int i = 0; i < 6; ++i) {
            for (const float fork : {-1.f, 1.f}) {
                std::vector<Path> sections;
                for (int j = 0; j <= 5; ++j) {
                    const float f = static_cast<float>(j) / 5.f;
                    const float r = 0.066f + (kRim - 0.0135f - 0.066f) * f;
                    const float a = kTau * static_cast<float>(i) / 6.f + fork * (0.10f + 0.115f * f);
                    const Vector3 out_(0.f, std::cos(a), std::sin(a)), across(0.f, -std::sin(a), std::cos(a));
                    const float front = 0.044f + (half - 0.013f - 0.044f) * std::pow(f, 1.35f);
                    const float wide = 0.0125f + 0.006f * f, deep = 0.030f - 0.006f * f;
                    const Vector3 c = out_ * r + Vector3(front, 0.f, 0.f);
                    // a groove along the middle of its face
                    sections.push_back({c + across * wide * 0.72f, c + across * wide * 0.2f + Vector3(-0.0035f, 0.f, 0.f), c - across * wide * 0.2f + Vector3(-0.0035f, 0.f, 0.f),
                                        c - across * wide * 0.72f, c - across * wide + Vector3(-0.35f * deep, 0.f, 0.f), c - across * wide * 0.75f + Vector3(-deep, 0.f, 0.f),
                                        c + across * wide * 0.75f + Vector3(-deep, 0.f, 0.f), c + across * wide + Vector3(-0.35f * deep, 0.f, 0.f)});
                }
                out.add(loft(sections), Slot::Rim, 0.0014f, 28.f);
            }
        }
        // the hub, its nuts and its cap
        out.add(revolved({{0.030f, 0.004f}, {0.086f, 0.004f}, {0.088f, 0.030f}, {0.082f, 0.043f}, {0.046f, 0.047f}, {0.030f, 0.047f}}, 48, true), Slot::Rim, axle(), 0.0012f, 25.f);
        out.add(revolved({{0.036f, 0.044f}, {0.036f, 0.066f}, {0.032f, 0.072f}, {0.014f, 0.074f}, {0.f, 0.074f}}, 36), Slot::Ring, axle(), 0.0012f, 25.f);
        for (int i = 0; i < 5; ++i) {
            const float a = kTau * (static_cast<float>(i) + 0.5f) / 5.f;
            const Vector3 p(0.044f, 0.060f * std::cos(a), 0.060f * std::sin(a));
            out.add(revolved({{0.0118f, 0.f}, {0.0118f, 0.016f}, {0.0085f, 0.021f}, {0.f, 0.022f}}, 6), Slot::Chrome, along(p, {1.f, 0.f, 0.f}), 0.001f, 25.f);
        }
        // the valve
        out.add(tube({half - 0.025f, 0.f, kRim - 0.0185f}, {half + 0.010f, 0.f, kRim - 0.031f}, 0.0036f, 8), Slot::Rubber);
    }

    // ------------------------------------------------------------------ joints

    // A bushing about `axis`: its sleeve and the bolt through it.
    void bushing(Part& out, const Vector3& at_, const Vector3& axis, float radius, float half) {

        out.add(cylinder(radius, -half, half, 20), Slot::Frame, along(at_, axis), 0.002f);
        out.add(cylinder(0.62f * radius, -half - 0.003f, half + 0.003f, 16), Slot::Plastic, along(at_, axis));
        out.add(revolved({{0.42f * radius, -half - 0.009f}, {0.42f * radius, half + 0.009f}}, 6), Slot::Steel, along(at_, axis), 0.001f, 25.f);
    }

    // A spherical joint's housing under its boot.
    void ballJoint(Part& out, const Vector3& at_, const Vector3& up) {

        out.add(revolved({{0.f, -0.019f}, {0.012f, -0.019f}, {0.0205f, -0.014f}, {0.0205f, 0.008f}, {0.f, 0.008f}}, 20), Slot::Ring, along(at_, up), 0.0015f, 25.f);
        out.add(revolved({{0.0175f, 0.008f}, {0.0185f, 0.013f}, {0.014f, 0.017f}, {0.0145f, 0.021f}, {0.0095f, 0.027f}}, 18), Slot::Rubber, along(at_, up));
    }

    // Two ears for an eye whose bolt runs along `axis`, on the way `down` to what carries them.
    void clevis(Part& out, const Vector3& eye, const Vector3& axis, const Vector3& down, float gap, float length, float wide) {

        const Vector3 d = unit(down), s = unit(crossed(axis, d));
        for (const float side : {-1.f, 1.f}) {
            const Vector3 c = eye + axis * (side * (gap + 0.003f));
            Path ear;
            for (int i = 0; i <= 8; ++i) {
                const float a = math::PI * static_cast<float>(i) / 8.f;
                ear.push_back(c + s * (0.021f * std::cos(a)) - d * (0.021f * std::sin(a)));
            }
            ear.push_back(c - s * wide + d * length);
            ear.push_back(c + s * wide + d * length);
            out.add(plate(ear, 0.006f), Slot::Frame, 0.0012f);
        }
        out.add(cylinder(0.0075f, -gap - 0.013f, gap + 0.013f, 12), Slot::Steel, along(eye, axis));
        for (const float side : {-1.f, 1.f}) {
            out.add(revolved({{0.0115f, 0.f}, {0.0115f, 0.007f}, {0.009f, 0.0085f}}, 6), Slot::Steel, along(eye + axis * (side * (gap + 0.006f)), axis * side), 0.001f, 25.f);
        }
    }

    void caliper(Part& out, float angle) {

        const Vector3 r(0.f, std::cos(angle), std::sin(angle));
        Matrix4 m = along(r * 0.117f + Vector3(-0.046f, 0.f, 0.f), r, {1.f, 0.f, 0.f});// y outwards, z to +x
        const auto part = [&](const Vector3& c, const Vector3& s, Slot slot, float b) { out.add(box(c, s), slot, m, b); };
        part({0.f, 0.f, -0.027f}, {0.104f, 0.050f, 0.026f}, Slot::Accent, 0.007f);
        part({0.f, 0.f, 0.024f}, {0.098f, 0.046f, 0.022f}, Slot::Accent, 0.007f);
        part({0.f, 0.0305f, 0.f}, {0.080f, 0.014f, 0.070f}, Slot::Accent, 0.005f);
        part({0.f, -0.004f, -0.0135f}, {0.070f, 0.040f, 0.008f}, Slot::Cast, 0.f);
        part({0.f, -0.004f, 0.0135f}, {0.070f, 0.040f, 0.008f}, Slot::Cast, 0.f);
        for (const float x : {-0.026f, 0.026f}) {
            Vector3 p(x, 0.f, -0.040f), q(x, 0.f, -0.041f);
            p.applyMatrix4(m);
            out.bolt(p, {-1.f, 0.f, 0.f}, 0.012f);
        }
    }

}// namespace

namespace threepp::vehicle::parts {

    Part wheel() {

        Part out;
        tyre(out);
        rim(out);
        return out;
    }

    Part brakeDisc() {

        Part out;
        constexpr float x = -0.046f;
        for (const float side : {-1.f, 1.f}) {
            out.add(revolved({{0.072f, x + side * 0.004f}, {0.139f, x + side * 0.004f}, {0.139f, x + side * 0.0085f}, {0.072f, x + side * 0.0085f}}, 56, true), Slot::Steel, axle(), 0.0008f, 25.f);
        }
        for (int i = 0; i < 28; ++i) {// the vanes between
            const float a = kTau * static_cast<float>(i) / 28.f;
            const Vector3 r(0.f, std::cos(a), std::sin(a)), t(0.f, -std::sin(a), std::cos(a));
            out.add(tube(r * 0.076f + Vector3(x, 0.f, 0.f), r * 0.135f + t * 0.012f + Vector3(x, 0.f, 0.f), 0.0035f, 5), Slot::Cast);
        }
        for (int i = 0; i < 24; ++i) {// drilled
            const float a = kTau * static_cast<float>(i) / 24.f, r = i % 2 ? 0.094f : 0.121f;
            out.add(cylinder(0.0042f, -0.0088f, 0.0088f, 8), Slot::Cast, along({x, r * std::cos(a), r * std::sin(a)}, {1.f, 0.f, 0.f}));
        }
        out.add(revolved({{0.034f, -0.040f}, {0.076f, -0.040f}, {0.076f, -0.028f}, {0.058f, -0.018f}, {0.056f, 0.006f}, {0.034f, 0.006f}}, 36, true), Slot::Cast, axle(), 0.0015f, 25.f);
        out.add(revolved({{0.027f, -0.070f}, {0.027f, -0.044f}, {0.038f, -0.036f}, {0.038f, 0.002f}}, 28), Slot::Steel, axle(), 0.001f, 25.f);// on the spindle
        return out;
    }

    Part knuckle() {

        using layout::front;
        Part out;
        const Vector3 low = front.lowerJoint - front.hub, high = front.upperJoint - front.hub, tie = front.tieRod[1] - front.hub;
        const Path spine = bent({low + Vector3(0.f, 0.018f, 0.f), Vector3(-0.098f, -0.055f, 0.f), Vector3(-0.098f, 0.055f, 0.f), high - Vector3(0.f, 0.018f, 0.f)}, 0.06f, 4);
        out.add(swept(spine, roundedRect(0.036f, 0.056f, 0.008f), false, {1.f, 0.f, 0.f}), Slot::Cast, 0.f, 32.f);
        out.add(revolved({{0.040f, -0.120f}, {0.049f, -0.116f}, {0.052f, -0.090f}, {0.045f, -0.070f}, {0.040f, -0.058f}, {0.030f, -0.058f}}, 32), Slot::Cast, axle(), 0.002f, 25.f);
        const Path arm = bent({Vector3(-0.098f, 0.040f, 0.012f), Vector3(-0.118f, 0.055f, 0.080f), tie}, 0.05f, 4);
        out.add(swept(arm, roundedRect(0.022f, 0.036f, 0.007f), false, {0.f, 1.f, 0.f}, {}), Slot::Cast, 0.f, 32.f);
        ballJoint(out, tie - Vector3(0.f, 0.f, 0.f), {0.f, 1.f, 0.f});
        out.add(cylinder(0.012f, 0.f, 0.030f, 14), Slot::Steel, along(low - Vector3(0.f, 0.004f, 0.f), {0.f, 1.f, 0.f}));
        out.add(cylinder(0.012f, 0.f, 0.030f, 14), Slot::Steel, along(high + Vector3(0.f, 0.004f, 0.f), {0.f, -1.f, 0.f}));
        caliper(out, 2.45f);
        return out;
    }

    Part carrier() {

        using layout::rear;
        Part out;
        const Vector3 up = rear.upperRod[1] - rear.hub, low = rear.lowerRod[1] - rear.hub;
        const float x = -0.128f;
        const Path outline{{x, up.y + 0.026f, up.z + 0.020f}, {x, up.y + 0.026f, up.z - 0.046f}, {x, 0.040f, -0.082f}, {x, low.y + 0.02f, low.z - 0.026f},
                           {x, low.y - 0.024f, low.z - 0.014f}, {x, low.y - 0.024f, low.z + 0.034f}, {x, -0.030f, 0.076f}, {x, 0.050f, 0.076f}};
        out.add(plate(outline, 0.024f), Slot::Cast, 0.005f);
        out.add(revolved({{0.040f, -0.130f}, {0.050f, -0.122f}, {0.054f, -0.092f}, {0.045f, -0.070f}, {0.040f, -0.058f}, {0.030f, -0.058f}}, 32), Slot::Cast, axle(), 0.002f, 25.f);
        for (const auto& p : {up, low}) clevis(out, p, {0.f, 0.f, 1.f}, {1.f, 0.f, 0.f}, 0.012f, 0.02f, 0.022f);
        caliper(out, -2.35f);
        return out;
    }

    // ------------------------------------------------------------------ arms

    Part lowerArm() {

        using layout::front;
        Part out;
        const Vector3 joint = front.lowerJoint;
        const auto& hinge = front.lowerHinge;
        const Vector3 axis = unit(hinge[0] - hinge[1]);
        const Vector3 up = unit(crossed(hinge[0] - joint, hinge[1] - joint));
        const Vector3 over = up.y > 0.f ? up : up * -1.f;
        const auto leg = [&](int i, float x) { return between(hinge[i], joint, (x - hinge[i].x) / (joint.x - hinge[i].x)); };
        for (int i = 0; i < 2; ++i) {
            out.add(tube(hinge[i], joint, 0.0175f, 16), Slot::Frame);
            bushing(out, hinge[i], axis, 0.027f, 0.034f);
        }
        // boxed between the legs at the joint
        out.add(plate({leg(0, 0.690f), leg(0, 0.500f), leg(0, 0.500f) * 0.62f + leg(1, 0.500f) * 0.38f, leg(0, 0.560f) * 0.5f + leg(1, 0.560f) * 0.5f,
                       leg(0, 0.500f) * 0.38f + leg(1, 0.500f) * 0.62f, leg(1, 0.500f), leg(1, 0.690f)},
                      0.012f)
                        .moved(over * 0.006f),
                Slot::Frame, 0.002f);
        out.add(cylinder(0.0265f, -0.018f, 0.018f, 24), Slot::Frame, along(joint, over), 0.003f);
        ballJoint(out, joint, {0.f, 1.f, 0.f});
        // the coil-over stands on a tube from leg to leg
        const Vector3 a = leg(0, front.shockFoot.x), b = leg(1, front.shockFoot.x);
        out.add(tube(a, b, 0.0165f, 14), Slot::Frame);
        clevis(out, front.shockFoot, {0.f, 0.f, 1.f}, {0.f, -1.f, 0.f}, 0.0165f, front.shockFoot.y - between(a, b, 0.6f).y, 0.022f);
        return out;
    }

    Part upperArm() {

        using layout::front;
        Part out;
        const Vector3 joint = front.upperJoint;
        const auto& hinge = front.upperHinge;
        const Vector3 axis = unit(hinge[0] - hinge[1]);
        // bent down before the joint, clear of the rim when the wheel hangs
        constexpr float knee = 0.30f;
        const auto leg = [&](int i, float t) {
            const Vector3 k = between(joint, hinge[i], knee) - Vector3(0.f, 0.026f, 0.f);
            return t < knee ? between(joint, k, t / knee) : between(k, hinge[i], (t - knee) / (1.f - knee));
        };
        for (int i = 0; i < 2; ++i) {
            out.add(tube(bent({hinge[i], leg(i, knee), joint}, 0.10f, 5), 0.0155f, 16), Slot::Frame);
            bushing(out, hinge[i], axis, 0.024f, 0.030f);
        }
        out.add(cylinder(0.0245f, -0.015f, 0.015f, 24), Slot::Frame, along(joint, {0.f, 1.f, 0.f}), 0.003f);
        ballJoint(out, joint, {0.f, -1.f, 0.f});
        out.add(plate({leg(0, 0.05f), leg(0, 0.26f), between(leg(0, 0.21f), leg(1, 0.21f), 0.5f), leg(1, 0.26f), leg(1, 0.05f)}, 0.010f), Slot::Frame, 0.002f);
        out.add(tube(leg(0, 0.62f), leg(1, 0.62f), 0.012f, 12), Slot::Frame);
        return out;
    }

    Part trailingArm() {

        using layout::rear;
        Part out;
        // boxed plate, taller towards the wheel; it goes inwards past the tyre and out again to the hub
        struct Station {
            float z, x, y, high;
        };
        const Station stations[] = {{rear.pivot.z + 0.02f, 0.575f, 0.470f, 0.040f}, {-0.50f, 0.577f, 0.463f, 0.047f}, {-0.66f, 0.585f, 0.452f, 0.058f}, {-0.80f, 0.592f, 0.441f, 0.066f},
                                    {-0.95f, 0.598f, 0.432f, 0.073f}, {-1.08f, 0.612f, 0.426f, 0.080f}, {-1.18f, 0.632f, 0.422f, 0.082f}, {-1.30f, 0.640f, 0.420f, 0.066f}};
        std::vector<Path> sections;
        for (const auto& s : stations) {
            const float w = 0.027f, c = 0.010f;
            sections.push_back({{s.x - w, s.y - s.high + c, s.z}, {s.x - w + c, s.y - s.high, s.z}, {s.x + w - c, s.y - s.high, s.z}, {s.x + w, s.y - s.high + c, s.z},
                                {s.x + w, s.y + s.high - c, s.z}, {s.x + w - c, s.y + s.high, s.z}, {s.x - w + c, s.y + s.high, s.z}, {s.x - w, s.y + s.high - c, s.z}});
        }
        out.add(loft(sections), Slot::Frame, 0.0015f, 24.f);
        // weld-on plates with round holes' rims, outside
        for (const auto& s : {stations[2], stations[4]}) {
            const float r = 0.45f * s.high;
            out.add(revolved({{r, 0.f}, {r + 0.006f, 0.f}, {r + 0.006f, 0.004f}, {r, 0.004f}}, 24, true), Slot::Frame, along({s.x + 0.0265f, s.y, s.z}, {1.f, 0.f, 0.f}), 0.001f);
            out.add(cylinder(r, 0.f, 0.0008f, 24), Slot::Plastic, along({s.x + 0.0265f, s.y, s.z}, {1.f, 0.f, 0.f}));
        }
        bushing(out, rear.pivot, {1.f, 0.f, 0.f}, 0.042f, 0.040f);
        clevis(out, rear.shockFoot, {0.f, 0.f, 1.f}, {0.f, -1.f, 0.f}, 0.0165f, 0.03f, 0.024f);
        // where the drive shaft goes through it to the hub
        const Vector3 way = unit(rear.shaft[1] - rear.shaft[0]);
        const Vector3 in = between(rear.shaft[0], rear.shaft[1], (0.606f - rear.shaft[0].x) / (rear.shaft[1].x - rear.shaft[0].x));
        out.add(revolved({{0.050f, -0.026f}, {0.057f, -0.024f}, {0.064f, 0.012f}, {0.064f, 0.026f}, {0.046f, 0.026f}, {0.046f, -0.022f}}, 32, true), Slot::Frame, along(in, way), 0.0015f, 25.f);
        // the brake's line
        Path hose;
        for (int i = 1; i < 7; ++i) hose.emplace_back(stations[i].x - 0.0295f, stations[i].y + 0.55f * stations[i].high, stations[i].z);
        out.add(tube(hose, 0.004f, 7), Slot::Steel);
        return out;
    }

    // ------------------------------------------------------------------ links

    Part rod(float length, float radius) {

        Part out;
        for (const bool far : {false, true}) {
            const Matrix4 m = far ? along({0.f, length, 0.f}, {0.f, -1.f, 0.f}) : along({}, {0.f, 1.f, 0.f});
            const auto put = [&](const Solid& s, Slot slot, float b = 0.f) { out.add(s, slot, m, b, 28.f); };
            Matrix4 across = along({}, {0.f, 0.f, 1.f});
            across.premultiply(m);
            out.add(revolved({{0.0105f, -0.0085f}, {0.0175f, -0.0085f}, {0.0175f, 0.0085f}, {0.0105f, 0.0085f}}, 20, true), Slot::Steel, across, 0.001f, 25.f);
            out.add(revolved({{0.006f, -0.0105f}, {0.0098f, -0.0062f}, {0.0108f, 0.f}, {0.0098f, 0.0062f}, {0.006f, 0.0105f}}, 16, true), Slot::Chrome, across);
            put(cylinder(0.0085f, 0.015f, 0.052f, 12), Slot::Steel);
            put(revolved({{1.15f * radius, 0.036f}, {1.15f * radius, 0.046f}}, 6), Slot::Steel, 0.001f);
            put(revolved({{0.75f * radius, 0.044f}, {radius, 0.060f}, {radius, 0.066f}}, 18), Slot::Frame);
        }
        out.add(cylinder(radius, 0.062f, length - 0.062f, 18), Slot::Frame);
        return out;
    }

    Part bellows(float length) {

        Outline boot{{0.0235f, -0.008f}, {0.0235f, 0.002f}};
        constexpr int folds = 7;
        for (int i = 0; i < folds; ++i) {
            const float r = 0.0230f - 0.0011f * static_cast<float>(i), step = (length - 0.012f) / folds, y = 0.002f + step * static_cast<float>(i);
            boot.emplace_back(r - 0.0055f, y + 0.5f * step);
            boot.emplace_back(r, y + step);
        }
        boot.emplace_back(0.0120f, length - 0.006f);
        boot.emplace_back(0.0120f, length);
        Part out;
        out.add(revolved(boot, 22), Slot::Rubber, along({}, {1.f, 0.f, 0.f}), 0.f, 60.f);
        return out;
    }

    Part driveShaft(float length) {

        Part out;
        for (const bool far : {false, true}) {
            const Matrix4 m = far ? along({0.f, length, 0.f}, {0.f, -1.f, 0.f}) : along({}, {0.f, 1.f, 0.f});
            out.add(revolved({{0.030f, -0.010f}, {0.042f, -0.004f}, {0.044f, 0.040f}, {0.041f, 0.048f}}, 28), Slot::Cast, m, 0.002f, 25.f);
            Outline boot{{0.0435f, 0.046f}, {0.0435f, 0.054f}};
            for (int i = 0; i < 5; ++i) {
                const float r = 0.043f - 0.0045f * static_cast<float>(i), y = 0.057f + 0.013f * static_cast<float>(i);
                boot.emplace_back(r, y + 0.004f);
                boot.emplace_back(r - 0.008f, y + 0.0105f);
            }
            boot.emplace_back(0.0175f, 0.126f);
            boot.emplace_back(0.0175f, 0.134f);
            out.add(revolved(boot, 24), Slot::Rubber, m, 0.f, 60.f);
            out.add(revolved({{0.0438f, 0.0485f}, {0.0448f, 0.0485f}, {0.0448f, 0.0525f}, {0.0438f, 0.0525f}}, 24, true), Slot::Steel, m);
        }
        out.add(cylinder(0.0145f, 0.12f, length - 0.12f, 16), Slot::Steel);
        return out;
    }

    // ------------------------------------------------------------------ the coil-over

    Part shockBody(float length) {

        using namespace layout;
        Part out;
        const Matrix4 across = along({}, {0.f, 0.f, 1.f}, {0.f, 1.f, 0.f});
        out.add(cylinder(0.0190f, -0.0145f, 0.0145f, 22), Slot::Ring, across, 0.0018f);
        out.add(cylinder(0.0105f, -0.0155f, 0.0155f, 16), Slot::Chrome, across);
        // the head, with its reservoir beside it
        out.add(revolved({{0.013f, 0.014f}, {0.024f, 0.022f}, {bodyRadius + 0.004f, 0.030f}, {bodyRadius + 0.004f, 0.058f}, {bodyRadius, 0.062f}}, 30), Slot::Accent, 0.0015f, 25.f);
        out.add(cylinder(bodyRadius, 0.060f, length - 0.030f, 30), Slot::Chrome);
        for (int i = 0; i < 9; ++i) {// the thread the spring's seat turns on
            const float y = 0.066f + 0.0055f * static_cast<float>(i);
            out.add(revolved({{bodyRadius - 0.001f, y - 0.0018f}, {bodyRadius + 0.0014f, y}, {bodyRadius - 0.001f, y + 0.0018f}}, 26, true), Slot::Ring);
        }
        out.add(revolved({{bodyRadius + 0.0005f, springHead - 0.022f}, {springRadius + 0.004f, springHead - 0.022f}, {springRadius + 0.0085f, springHead - 0.012f},
                          {springRadius + 0.0085f, springHead - 0.003f}, {bodyRadius + 0.0005f, springHead}},
                         36, true),
                Slot::Accent, 0.0012f, 25.f);
        out.add(revolved({{bodyRadius + 0.003f, length - 0.040f}, {bodyRadius + 0.003f, length - 0.010f}, {bodyRadius - 0.006f, length - 0.002f}, {rodRadius + 0.003f, length}}, 30), Slot::Accent, 0.0015f, 25.f);
        const float beside = springRadius + springWire + 0.030f;
        out.add(swept({{0.02f, 0.044f, 0.f}, {beside, 0.044f, 0.f}}, roundedRect(0.024f, 0.030f, 0.007f)), Slot::Accent, 0.0015f);
        const Matrix4 bottle = at({beside, 0.f, 0.f});
        out.add(revolved({{0.020f, 0.026f}, {0.0255f, 0.030f}, {0.0255f, 0.205f}, {0.022f, 0.210f}}, 26), Slot::Ring, bottle, 0.0015f, 25.f);
        out.add(revolved({{0.0262f, 0.150f}, {0.0272f, 0.151f}, {0.0272f, 0.156f}, {0.0262f, 0.157f}}, 26, true), Slot::Steel, bottle);
        out.add(revolved({{0.0262f, 0.075f}, {0.0272f, 0.076f}, {0.0272f, 0.081f}, {0.0262f, 0.082f}}, 26, true), Slot::Steel, bottle);
        out.add(revolved({{0.0258f, 0.018f}, {0.0258f, 0.046f}, {0.0235f, 0.048f}}, 26), Slot::Accent, bottle, 0.0015f, 25.f);
        out.add(revolved({{0.009f, 0.006f}, {0.0125f, 0.008f}, {0.0125f, 0.019f}}, 14), Slot::Accent, bottle, 0.001f, 25.f);
        return out;
    }

    Part shockRod(float length) {

        using namespace layout;
        Part out;
        const Matrix4 across = along({}, {0.f, 0.f, 1.f}, {0.f, 1.f, 0.f});
        out.add(cylinder(0.0190f, -0.0145f, 0.0145f, 22), Slot::Ring, across, 0.0018f);
        out.add(cylinder(0.0105f, -0.0155f, 0.0155f, 16), Slot::Chrome, across);
        out.add(revolved({{0.0125f, 0.013f}, {0.0175f, 0.024f}, {0.0175f, 0.052f}, {layout::rodRadius, 0.056f}}, 18), Slot::Accent, 0.001f, 25.f);
        out.add(cylinder(layout::rodRadius, 0.050f, length, 18), Slot::Chrome);
        out.add(revolved({{layout::rodRadius + 0.001f, springFoot - 0.030f}, {0.024f, springFoot - 0.026f}, {springRadius + 0.0085f, springFoot - 0.010f},
                          {springRadius + 0.0085f, springFoot}, {layout::rodRadius + 0.001f, springFoot}},
                         32, true),
                Slot::Accent, 0.0012f, 25.f);
        out.add(revolved({{layout::rodRadius, springFoot}, {0.026f, springFoot + 0.002f}, {0.027f, springFoot + 0.016f}, {0.021f, springFoot + 0.022f}, {0.024f, springFoot + 0.034f}, {0.017f, springFoot + 0.046f}, {layout::rodRadius, springFoot + 0.048f}},
                         20),
                Slot::Rubber);// what it comes to rest on at full bump
        return out;
    }

    Part coil(float length) {

        Part out;
        out.add(spring(layout::springRadius, layout::springWire, length, 8.f), Slot::Spring, 0.f, 60.f);
        return out;
    }

    // ------------------------------------------------------------------ controls

    Part steeringWheel() {

        Part out;
        const auto c = Buggy::cockpit();
        const float R = c.steeringWheelRadius;
        out.add(torus(R, c.rim, 64, 14), Slot::Seat);
        // stitched grips where the hands are, and a mark at the top
        for (const float side : {-1.f, 1.f}) {
            Path grip;
            for (int i = 0; i <= 10; ++i) {
                const float a = (-0.36f + 0.72f * static_cast<float>(i) / 10.f);
                grip.emplace_back(side * R * std::cos(a), 0.f, R * std::sin(a));
            }
            out.add(tube(grip, c.grip, 14), Slot::Insert);
        }
        Path mark;
        for (int i = 0; i <= 4; ++i) {
            const float a = math::PI * 0.5f - 0.055f + 0.11f * static_cast<float>(i) / 4.f;
            mark.emplace_back(R * std::cos(a), 0.f, R * std::sin(a));
        }
        out.add(tube(mark, c.rim + 0.0014f, 14), Slot::Accent);
        // three spokes, dished, each with a slot
        for (const float a : {0.f, math::PI, 1.5f * math::PI}) {
            const Vector3 r(std::cos(a), 0.f, std::sin(a)), t(-std::sin(a), 0.f, std::cos(a)), y(0.f, 1.f, 0.f);
            for (const float side : {-1.f, 1.f}) {
                const auto p = [&](float along_, float wide, float up) { return r * along_ + t * (side * wide) + y * up; };
                out.add(loft({{p(0.030f, 0.022f, -0.030f), p(0.030f, 0.008f, -0.030f), p(0.030f, 0.008f, -0.036f), p(0.030f, 0.022f, -0.036f)},
                              {p(0.090f, 0.020f, -0.020f), p(0.090f, 0.0095f, -0.020f), p(0.090f, 0.0095f, -0.026f), p(0.090f, 0.020f, -0.026f)},
                              {p(R - 0.006f, 0.024f, -0.002f), p(R - 0.006f, 0.0110f, -0.002f), p(R - 0.006f, 0.0110f, -0.008f), p(R - 0.006f, 0.024f, -0.008f)}}),
                        Slot::Ring, 0.001f, 25.f);
            }
        }
        out.add(revolved({{0.022f, -0.085f}, {0.034f, -0.080f}, {0.036f, -0.045f}, {0.043f, -0.038f}, {0.043f, -0.026f}, {0.f, -0.026f}}, 32), Slot::Plastic, 0.0015f, 25.f);
        out.add(revolved({{0.026f, -0.027f}, {0.026f, -0.0235f}, {0.f, -0.0225f}}, 28), Slot::Ring, 0.001f, 25.f);
        for (int i = 0; i < 6; ++i) {
            const float a = kTau * (static_cast<float>(i) + 0.5f) / 6.f;
            out.bolt({0.035f * std::cos(a), -0.026f, 0.035f * std::sin(a)}, {0.f, 1.f, 0.f}, 0.0042f);
        }
        // a button to each thumb
        for (const float side : {-1.f, 1.f}) {
            out.add(box({side * 0.104f, -0.0195f, 0.f}, {0.030f, 0.010f, 0.034f}), Slot::Plastic, 0.003f);
            out.add(cylinder(0.0085f, -0.016f, -0.010f, 16), Slot::Hook, along({side * 0.104f, 0.f, 0.f}, {0.f, 1.f, 0.f}), 0.0015f);
        }
        return out;
    }

    Part pedal(float width) {

        Part out;
        // the face looks back, to -z
        out.add(box({}, {width, 0.105f, 0.008f}), Slot::Aluminium, 0.002f);
        for (int i = 0; i < 4; ++i) out.add(box({0.f, -0.036f + 0.024f * static_cast<float>(i), -0.0052f}, {0.78f * width, 0.010f, 0.006f}), Slot::Rubber, 0.0015f);
        // it hangs, so its lever goes up behind it
        Matrix4 upright = turned({1.f, 0.f, 0.f}, Buggy::cockpit().pedalPitch - 0.5f * math::PI);
        const Vector3 hinge = Vector3(Buggy::cockpit().pedalAxle).applyMatrix4(upright);
        out.add(swept(bent({{0.f, -0.020f, 0.009f}, {0.f, 0.045f, 0.012f}, hinge}, 0.05f), roundedRect(0.012f, 0.018f, 0.003f), false, {1.f, 0.f, 0.f}), Slot::Frame, 0.f, 30.f);
        out.add(cylinder(0.014f, -0.016f, 0.016f, 18), Slot::Steel, along(hinge, {1.f, 0.f, 0.f}), 0.002f);
        return out;
    }

    Part needle() {

        Part out;
        const float r = layout::dialRadius;
        out.add(loft({{{-0.0014f, 0.0055f, -0.010f}, {0.0014f, 0.0055f, -0.010f}, {0.0014f, 0.0070f, -0.010f}, {-0.0014f, 0.0070f, -0.010f}},
                      {{-0.0003f, 0.0055f, r - 0.006f}, {0.0003f, 0.0055f, r - 0.006f}, {0.0003f, 0.0062f, r - 0.006f}, {-0.0003f, 0.0062f, r - 0.006f}}}),
                Slot::Needle);
        return out;
    }

}// namespace threepp::vehicle::parts
