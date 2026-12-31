#include "Head.hpp"

#include "threepp/extras/geometry/Sdf.hpp"
#include "threepp/math/MathUtils.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;
using namespace threepp::fauna::fish;

namespace {

    constexpr float PI = math::PI;
    constexpr float kStep = 0.0005f;// from one kept section to the next
    constexpr float kFan = 0.070f;  // in front of this the lines of sight fan out

    inline float mix(float a, float b, float t) { return a + (b - a) * t; }
    inline float saturate(float x) { return std::clamp(x, 0.f, 1.f); }
    inline float ramp(float from, float to, float x) {

        const float t = saturate((x - from) / (to - from));
        return t * t * (3.f - 2.f * t);
    }
    inline float bell(float x) { return std::exp(-x * x); }
    inline float mound(float x, float y, const Swell& s) {

        const float dx = x - s.x, dy = y - s.y;
        return s.by * std::exp(-(dx * dx) / (s.wide * s.wide) - (dy * dy) / (s.high * s.high));
    }

    // How far (x, y) is from a line between two points whose width runs from ra to rb.
    inline float strip(float x, float y, float ax, float ay, float bx, float by, float ra, float rb) {

        const float ux = bx - ax, uy = by - ay, px = x - ax, py = y - ay;
        const float t = saturate((px * ux + py * uy) / (ux * ux + uy * uy));
        return std::hypot(px - ux * t, py - uy * t) - mix(ra, rb, t);
    }

}// namespace

// A point as the forms of the head see it.
struct Head::Place {
    float x, y, z;
    float bare;  // how far from the bare form
    float mouth; // over the line of the mouth, or under it
};

Head::Head(const std::function<std::array<float, 3>(float x)>& section, const Landmarks& landmarks, const Features& features)
    : a_(landmarks), f_(features) {

    const auto n = static_cast<std::size_t>(end / kStep) + 40;
    sections_.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto s = section(static_cast<float>(i) * kStep);
        sections_[i] = {s[0], s[1], s[2], 0.f, 0.f, 0.f};
    }
    for (std::size_t i = 0; i < n; ++i) {
        const auto &a = sections_[i > 0 ? i - 1 : 0], &b = sections_[std::min(i + 1, n - 1)];
        const float over = kStep * (i > 0 && i + 1 < n ? 2.f : 1.f);
        auto& s = sections_[i];
        s.upBy = (b.up - a.up) / over, s.downBy = (b.down - a.down) / over, s.halfBy = (b.half - a.half) / over;
    }

    // straight in from the side until the head is there
    eye_ = {a_.eyeX, a_.eyeY, 0.12f};
    for (int i = 0; i < 60; ++i) eye_.z -= 0.8f * large(place(eye_));
    constexpr float e = 0.004f;
    const auto at = [&](float x, float y, float z) { return large(place(eye_ + Vector3(x, y, z))); };
    gaze_ = Vector3(at(e, 0.f, 0.f) - at(-e, 0.f, 0.f), at(0.f, e, 0.f) - at(0.f, -e, 0.f), at(0.f, 0.f, e) - at(0.f, 0.f, -e)).normalize();
}

Head::Section Head::section(float x) const {

    const float at = std::clamp(x / kStep, 0.f, static_cast<float>(sections_.size() - 2));
    const auto i = static_cast<std::size_t>(at);
    const float t = at - static_cast<float>(i);
    const auto &a = sections_[i], &b = sections_[i + 1];
    return {mix(a.up, b.up, t), mix(a.down, b.down, t), mix(a.half, b.half, t), mix(a.upBy, b.upBy, t), mix(a.downBy, b.downBy, t), mix(a.halfBy, b.halfBy, t)};
}

// The body's sections one behind the other, rounded off in front.
float Head::bare(float x, float y, float z) const {

    const Section s = section(x);
    const float h = y > 0.f ? s.up : s.down, by = y > 0.f ? s.upBy : s.downBy;
    const float q = std::max(1.f - x / a_.round, 0.f), u = y / h, w = z / s.half;
    const float g = std::max(std::sqrt(u * u + w * w + q * q), 1e-5f);
    const Vector3 slope(-(u * u * by / h + w * w * s.halfBy / s.half + q / a_.round), u / h, w / s.half);
    return (g - 1.f) * g / std::max(slope.length(), 1e-3f);
}

Head::Place Head::place(const Vector3& p) const {

    Place at{p.x, p.y, std::abs(p.z), 0.f, (p.y - (a_.mouthY - a_.mouthFall * p.x)) / std::sqrt(1.f + a_.mouthFall * a_.mouthFall)};
    // the shorter jaw is the same form pushed back, an upper one with its whole edge, so that the lower lip slopes up to it
    const float back = std::abs(f_.overhang) * (f_.overhang > 0.f ? ramp(0.0016f, -0.0016f, at.mouth) : ramp(-0.0085f, -0.0002f, at.mouth)) * ramp(1.05f * a_.mouth, 0.25f * a_.mouth, at.x);
    at.bare = bare(at.x - back, at.y, at.z);
    return at;
}

float Head::gill(float y, float& slope) const {

    const float d = y - a_.gillY, k = d > 0.f ? f_.gillOver : f_.gillUnder;
    slope = 2.f * k * d;
    return a_.gillX - k * d * d;
}

float Head::gill(float y) const {

    float slope;
    return gill(y, slope);
}

// How far a point is from the edge of the upper jaw's bone.
float Head::strap(const Place& p, float widened) const {

    const Strap& s = f_.strap;
    const float s0 = strip(p.x, p.mouth, s.x0, s.y0, s.x1, s.y1, s.broad0, s.broad1);
    const float s1 = strip(p.x, p.mouth, s.x1, s.y1, a_.mouth + s.x2, s.y2, s.broad1, s.broad2);
    return widened > 0.f ? sdf::join(s0, s1, widened) : std::min(s0, s1);
}

// How far a point is from the edge of the plate over the mouth, which covers that bone. It ends behind the corner, rounded.
float Head::plate(const Place& p) const {

    return sdf::meet(0.0034f + 0.0016f * ramp(0.02f, 0.06f, p.x) - p.mouth, p.x - a_.mouth - 0.0050f, 0.0080f);
}

// Bone and muscle: what gives the head its shape from afar.
float Head::large(const Place& p) const {

    float out = 0.f;
    const float dx = p.x - a_.eyeX, dy = p.y - a_.eyeY;
    out += mound(p.x, p.y, f_.muscle);
    out += mound(p.x, p.y, f_.cover);
    out += f_.brow * bell((dy - 0.0225f + 2.5f * dx * dx) / 0.0080f) * bell(dx / 0.036f) * ramp(0.016f, 0.030f, p.z);
    out += -f_.flat * bell(p.z / 0.020f) * ramp(0.f, 0.03f, p.y) * ramp(0.030f, 0.060f, p.x) * ramp(0.150f, 0.105f, p.x);
    out += mound(p.x, p.y, f_.hollow) * ramp(0.f, 0.010f, p.z);
    out += mound(p.x, p.y, f_.knob);
    out += mound(p.x, p.y, f_.joint);
    const float jaw = ramp(1.35f * a_.mouth, 0.9f * a_.mouth, p.x) * ramp(0.f, 0.004f, -p.mouth);
    out += jaw * (f_.jaw * bell((p.mouth + 0.0195f) / 0.0085f) - f_.chin * bell(p.z / 0.0085f) * ramp(0.030f, 0.050f, p.x) * ramp(0.f, -0.02f, p.y));
    return p.bare - out;
}

float Head::distance(const Vector3& point, Detail detail) const {

    const Place p = place(point);
    float d = large(p);
    if (detail == Detail::Large || p.x > end || std::abs(d) > 0.02f) return d;
    const bool gaps = detail == Detail::All;
    const float b = d;// how deep under the skin, by which the finer forms go

    // ---- the gill cover
    float slope;
    const float edge = gill(p.y, slope), behind = (p.x - edge) / std::sqrt(1.f + slope * slope);
    const float low = ramp(a_.gillY + 0.016f, a_.gillY - 0.032f, p.y);
    if (behind > -0.13f && behind < 0.09f) {
        // it runs out into the shoulder at the top, and in under the throat
        const float open = ramp(0.080f, 0.050f, p.y - a_.gillY) * ramp(0.004f, 0.016f, p.z);
        // Its plate of bone gives way to a skin on thin rays, which is all that is left of it low down.
        const float plate = 0.0018f + f_.skin * low, onSkin = behind + plate;
        float cover = f_.stands * open * std::exp(-std::max(-behind, 0.f) / 0.040f) * ramp(-0.088f, -0.055f, behind);
        cover += ramp(0.0011f, -0.0011f, onSkin) * 0.0016f * low * open * std::exp(-std::max(-onSkin, 0.f) / 0.02f);
        cover += low * open * ramp(-0.001f, 0.001f, onSkin) * (f_.rays * std::cos(2.f * PI * (onSkin / 0.0060f + 0.12f * std::sin(34.f * p.y))) - 0.0004f);
        const float shoulder = -f_.shoulder * open * std::exp(-std::max(behind, 0.f) / 0.030f) * ramp(0.088f, 0.060f, behind);
        const float front = sdf::meet(b - cover, behind, 0.0030f), rear = b - shoulder;
        d = sdf::join(front, rear, 0.0008f * open);
        if (gaps) d = sdf::cut(d, std::max(std::abs(behind - 0.0004f) - 0.0009f, -b - 0.0115f * open), 0.0008f);
        // the bone in front of it, a step across the cheek
        const float bone = behind + f_.bone + 0.3f * std::max(p.y, 0.f) + f_.slant * p.y;
        d -= f_.step * (ramp(0.0055f, -0.0040f, bone) * ramp(-0.034f, -0.004f, bone) - 0.7f * bell((bone - 0.0060f) / 0.0055f)) * ramp(0.030f, -0.012f, p.y) * open;
    }

    // ---- the mouth
    if (p.x < 0.125f && p.mouth < 0.035f && p.mouth > -0.05f) {
        const float there = ramp(a_.mouth + 0.002f, a_.mouth - 0.026f, p.x);
        const float upper = f_.upperLip * mix(0.5f, 1.f, there), lower = f_.lowerLip * mix(0.45f, 1.f, there);
        const float lips = ramp(a_.mouth + 0.006f, a_.mouth - 0.004f, p.x);
        if (lips > 0.f) {
            const float over = std::hypot(p.mouth - upper, b + f_.sunk) - upper, under = std::hypot(p.mouth + lower, b + f_.sunk) - lower;
            d = sdf::join(d, over + 0.004f * (1.f - lips), 0.0024f);
            d = sdf::join(d, under + 0.004f * (1.f - lips), 0.0022f);
        }
        // the fold under the lower lip
        d += f_.fold * bell((p.mouth + 2.2f * lower) / 0.0024f) * lips;
        // the jaw's bone hangs down over the corner with its broad end
        const float strap = this->strap(p, 0.002f);
        d += 0.47f * f_.strap.out * bell((strap - 0.0020f) / 0.0030f);
        d = sdf::join(d, sdf::meet(strap, b - f_.strap.out, 0.0042f), 0.0014f);
        // loose skin behind its end
        d += 0.47f * f_.strap.out * bell((strap - 0.0072f) / 0.0018f) * ramp(a_.mouth - 0.004f, a_.mouth + 0.008f, p.x);
    }

    // ---- the plate between the mouth and the eye
    if (f_.plate > 0.f && p.x < a_.mouth + 0.02f && p.mouth > -0.02f && p.mouth < 0.06f) {
        const float in = plate(p), there = ramp(0.004f, 0.014f, p.x) * ramp(0.026f, 0.014f, p.mouth);
        const float edge = gaps ? 0.0005f : 0.0014f;// a mesh does not follow it
        d -= f_.plate * ramp(edge, -edge, in) * std::exp(-std::max(-in, 0.f) / 0.012f) * there;
        if (gaps) d += 0.0007f * bell((in - 0.0007f) / 0.0007f) * there;
    }

    // ---- the eye
    const Vector3 q = Vector3(p.x, p.y, p.z) - eye_;
    const float r = a_.eye;
    const float high = q.dot(gaze_), here = ramp(1.5f * r, 0.9f * r, std::abs(high));// not on the skin behind it
    if (here > 0.f && q.lengthSq() < 9.f * r * r) {
        const float bare = d, across = std::sqrt(std::max(q.lengthSq() - high * high, 0.f));
        const float up = (q.y - gaze_.y * high) / std::max(across, 1e-5f);// 1 over the eye, -1 under it
        d += 0.0007f * bell((across - 1.50f * r) / (0.20f * r)) * mix(0.3f, 1.f, 0.5f + 0.5f * up);
        // The skin swells about the ball and sinks away under it.
        const float rim = 0.01f + f_.rim * bell((across / r - 1.17f) / 0.13f) - 0.12f * ramp(1.20f, 0.80f, across / r);
        d = mix(d, high - r * rim, ramp(1.65f, 1.02f, across / r));
        if (gaps) {
            d = sdf::join(d, std::hypot(across - 1.085f * r, high + 0.030f * r) - 0.070f * r, 0.10f * r);
            d = sdf::cut(d, std::max(across - 0.97f * r, -high - 0.45f * r), 0.03f * r);
        }
        d = mix(bare, d, here);
    }

    // ---- the nostrils, two on a side in front of the eye
    if (p.z > 0.f) {
        for (const auto& [ahead, over, size] : f_.nostrils) {
            const float h = std::hypot(p.x - eye_.x + ahead * r, p.y - eye_.y - over * r);
            if (h > 0.012f) continue;
            d -= 0.0009f * bell((h - size - 0.00125f) / 0.0012f);
            if (gaps) d = sdf::cut(d, std::max(h - size, -b - 0.004f), 0.0012f);
        }
    }

    // ---- the ridges that run back over the skull
    const float skull = f_.skull * ramp(0.085f, 0.115f, p.x) * ramp(0.255f, 0.20f, p.x) * ramp(0.03f, 0.05f, p.y);
    if (skull > 0.f) d -= skull * (0.0006f * bell((p.z - 0.0130f) / 0.0045f) - 0.0007f * bell(p.z / 0.0040f));
    return d;
}

Vector3 Head::skin(float x, float angle, Detail detail) const {

    // Inside the ellipse that the section is, `angle` is that of a circle drawn out to it.
    const auto way = [&](float at) {
        const Section s = section(at);
        const float c = std::cos(angle), u = std::sin(angle);
        return Vector3(0.f, u * (u > 0.f ? s.up : s.down), c * s.half);
    };
    Vector3 from(x, 0.f, 0.f), to;
    if (x >= kFan) {
        to = way(x);
    } else {
        const float turn = 0.5f * PI * x / kFan;
        from.x = kFan;
        to = way(kFan) * std::sin(turn);
        to.x = -kFan * std::cos(turn);
        to.y += f_.tip * std::cos(turn);
    }
    const float far = to.length();
    to = to * (1.f / far);
    // from outside in to where the head begins
    float t = far + 0.022f;
    for (int i = 0; i < 64; ++i) {
        const float d = distance(from + to * t, detail);
        if (std::abs(d) < 2e-6f) break;
        t = std::max(t - (d > 0.f ? 0.7f : 0.5f) * d, 1e-4f);
    }
    return from + to * t;
}

Vector3 Head::normal(const Vector3& at, float step, Detail detail) const {

    // four corners of a cube about it
    Vector3 n;
    for (const auto& way : {Vector3(1.f, -1.f, -1.f), Vector3(-1.f, -1.f, 1.f), Vector3(-1.f, 1.f, -1.f), Vector3(1.f, 1.f, 1.f)}) n += way * distance(at + way * (0.57735f * step), detail);
    const float l = n.length();
    return l > 1e-12f ? n * (1.f / l) : Vector3(-1.f, 0.f, 0.f);
}

Head::Marks Head::marks(const Vector3& point) const {

    const Place p = place(point);
    Marks m;
    float slope;
    const float behind = (p.x - gill(p.y, slope)) / std::sqrt(1.f + slope * slope);
    const float low = ramp(a_.gillY + 0.016f, a_.gillY - 0.032f, p.y), open = ramp(0.080f, 0.050f, p.y - a_.gillY);
    m.membrane = ramp(0.0008f, -0.0004f, behind) * ramp(-0.0010f, 0.0010f, behind + 0.0018f + f_.skin * low) * open;
    m.edge = bell((behind - 0.0006f) / 0.0016f) * open;
    const float there = ramp(a_.mouth + 0.002f, a_.mouth - 0.026f, p.x);
    const float upper = f_.upperLip * mix(0.5f, 1.f, there), lower = f_.lowerLip * mix(0.45f, 1.f, there);
    m.lip = ramp(a_.mouth + 0.004f, a_.mouth - 0.006f, p.x) * (p.mouth > 0.f ? ramp(2.5f * upper, 1.4f * upper, p.mouth) : ramp(-2.5f * lower, -1.5f * lower, p.mouth));
    m.jawbone = ramp(0.0006f, -0.0012f, strap(p, 0.f));
    if (f_.plate > 0.f) m.plate = ramp(0.0006f, -0.0006f, plate(p)) * ramp(0.026f, 0.014f, p.mouth);
    const Vector3 q = Vector3(p.x, p.y, p.z) - eye_;
    const float high = q.dot(gaze_), across = std::sqrt(std::max(q.lengthSq() - high * high, 0.f));
    m.socket = ramp(1.50f * a_.eye, 1.05f * a_.eye, across);
    // the clear lids: a pane before the eye and one behind it, pointed at their ends
    m.lid = f_.lids * ramp(2.15f, 1.75f, std::hypot((q.x + 0.10f * a_.eye) / a_.eye, 1.45f * q.y / a_.eye));
    m.seam = p.x < a_.mouth + 0.002f ? ramp(0.0011f, 0.0003f, std::abs(p.mouth)) : 0.f;
    for (const auto& [ahead, over, size] : f_.nostrils) {
        m.nostril = std::max(m.nostril, ramp(size + 0.0008f, size - 0.0004f, std::hypot(p.x - eye_.x + ahead * a_.eye, p.y - eye_.y - over * a_.eye)));
    }
    return m;
}

float Head::volume() const {

    // Of thin wedges round the axis, and in front of kFan of cones with their points on it.
    float v = 0.f;
    constexpr int around = 48, along = 80, over = 24;
    const auto corner = [&](float x, int j) { return skin(x, -0.5f * PI + 2.f * PI * (static_cast<float>(j) + 0.5f) / around, Detail::Large); };
    for (int i = 0; i < along; ++i) {
        const float x = kFan + (end - kFan) * (static_cast<float>(i) + 0.5f) / along;
        for (int j = 0; j < around; ++j) {
            const Vector3 a = corner(x, j), b = corner(x, j + 1);
            v += 0.5f * std::abs(a.y * b.z - a.z * b.y) * (end - kFan) / along;
        }
    }
    const Vector3 middle(kFan, 0.f, 0.f);
    for (int i = 0; i < over; ++i) {
        const float x0 = kFan * static_cast<float>(i) / over, x1 = kFan * static_cast<float>(i + 1) / over;
        for (int j = 0; j < around; ++j) {
            const Vector3 a = corner(x0, j) - middle, b = corner(x0, j + 1) - middle, c = corner(x1, j) - middle, e = corner(x1, j + 1) - middle;
            Vector3 n;
            v += std::abs(n.crossVectors(a, b).dot(c)) / 6.f + std::abs(n.crossVectors(b, e).dot(c)) / 6.f;
        }
    }
    return v;
}
