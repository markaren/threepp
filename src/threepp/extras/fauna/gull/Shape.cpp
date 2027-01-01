#include "Shape.hpp"

using namespace threepp;
using namespace threepp::fauna;
using namespace threepp::fauna::gull;

namespace {

    using eagle::cross;
    using eagle::mix;
    using eagle::radians;
    using eagle::ramp;
    using eagle::saturate;
    using eagle::square;
    using eagle::unit;

    // A smooth curve through points that never runs past them.
    template<size_t N>
    struct Curve {
        std::array<Vector2, N> p;

        float operator()(float x) const {
            if (x <= p.front().x) return p.front().y;
            if (x >= p.back().x) return p.back().y;
            size_t i = 0;
            while (x > p[i + 1].x) ++i;
            const auto rise = [&](size_t k) { return (p[k + 1].y - p[k].y) / (p[k + 1].x - p[k].x); };
            const auto slope = [&](size_t k) {
                if (k == 0) return rise(0);
                if (k == N - 1) return rise(N - 2);
                const float a = rise(k - 1), b = rise(k);
                return a * b <= 0.f ? 0.f : 2.f * a * b / (a + b);
            };
            const float h = p[i + 1].x - p[i].x, t = (x - p[i].x) / h, u = 1.f - t;
            return p[i].y * u * u * (1.f + 2.f * t) + slope(i) * h * u * u * t + p[i + 1].y * t * t * (3.f - 2.f * t) - slope(i + 1) * h * t * t * u;
        }
    };
    template<size_t N>
    Curve(std::array<Vector2, N>) -> Curve<N>;

    // The wing's arm (m).
    const Curve kFront{std::array<Vector2, 11>{{{0.026f, 0.086f}, {0.080f, 0.100f}, {0.150f, 0.114f}, {0.220f, 0.127f}, {0.290f, 0.137f}, {0.340f, 0.139f}, {0.390f, 0.131f}, {0.435f, 0.115f}, {0.470f, 0.094f}, {0.500f, 0.074f}, {0.525f, 0.058f}}}};
    const Curve kBehind{std::array<Vector2, 7>{{{0.026f, 0.014f}, {0.080f, 0.026f}, {0.200f, 0.050f}, {0.325f, 0.070f}, {0.400f, 0.076f}, {0.470f, 0.072f}, {0.525f, 0.055f}}}};
    const Curve kThick{std::array<Vector2, 7>{{{0.026f, 0.0175f}, {0.080f, 0.0140f}, {0.200f, 0.0100f}, {0.325f, 0.0080f}, {0.400f, 0.0060f}, {0.460f, 0.0040f}, {0.525f, 0.0012f}}}};

    // Trunk, neck and head by z (m): the height of the middle, half the breadth, and how far it goes above and below.
    const Curve kMiddle{std::array<Vector2, 18>{{{-0.205f, 0.010f}, {-0.190f, 0.0105f}, {-0.160f, 0.009f}, {-0.120f, 0.005f}, {-0.070f, 0.001f}, {-0.020f, -0.001f}, {0.030f, -0.001f}, {0.080f, 0.001f}, {0.120f, 0.008f}, {0.155f, 0.018f}, {0.180f, 0.0245f}, {0.200f, 0.0285f}, {0.213f, 0.0302f}, {0.226f, 0.0305f}, {0.238f, 0.0290f}, {0.248f, 0.0265f}, {0.256f, 0.0256f}, {0.264f, 0.0254f}}}};
    const Curve kWidth{std::array<Vector2, 18>{{{-0.205f, 0.004f}, {-0.190f, 0.0195f}, {-0.160f, 0.0310f}, {-0.120f, 0.0425f}, {-0.070f, 0.0555f}, {-0.020f, 0.0655f}, {0.030f, 0.0700f}, {0.080f, 0.0690f}, {0.120f, 0.0610f}, {0.155f, 0.0460f}, {0.180f, 0.0345f}, {0.200f, 0.0270f}, {0.213f, 0.0238f}, {0.226f, 0.0218f}, {0.238f, 0.0178f}, {0.248f, 0.0134f}, {0.256f, 0.0084f}, {0.264f, 0.0046f}}}};
    const Curve kAbove{std::array<Vector2, 18>{{{-0.205f, 0.0015f}, {-0.190f, 0.0075f}, {-0.160f, 0.0160f}, {-0.120f, 0.0290f}, {-0.070f, 0.0430f}, {-0.020f, 0.0520f}, {0.030f, 0.0550f}, {0.080f, 0.0530f}, {0.120f, 0.0460f}, {0.155f, 0.0365f}, {0.180f, 0.0305f}, {0.200f, 0.0254f}, {0.213f, 0.0229f}, {0.226f, 0.0199f}, {0.238f, 0.0158f}, {0.248f, 0.0124f}, {0.256f, 0.0094f}, {0.264f, 0.0076f}}}};
    const Curve kBelow{std::array<Vector2, 18>{{{-0.205f, 0.0025f}, {-0.190f, 0.0105f}, {-0.160f, 0.0210f}, {-0.120f, 0.0350f}, {-0.070f, 0.0500f}, {-0.020f, 0.0610f}, {0.030f, 0.0675f}, {0.080f, 0.0665f}, {0.120f, 0.0570f}, {0.155f, 0.0440f}, {0.180f, 0.0345f}, {0.200f, 0.0278f}, {0.213f, 0.0250f}, {0.226f, 0.0228f}, {0.238f, 0.0188f}, {0.248f, 0.0144f}, {0.256f, 0.0104f}, {0.264f, 0.0074f}}}};

    // The bill in the side view, (z, y), after a photograph of an adult: the ridge, the cutting edge, which is the line of the mouth
    // as well, and the keel with its angle. And half its breadth.
    const Curve kRidge{std::array<Vector2, 10>{{{232.f, 34.0f}, {250.f, 33.4f}, {262.f, 32.6f}, {274.f, 30.9f}, {284.f, 27.9f}, {291.f, 24.2f}, {296.f, 20.0f}, {298.8f, 16.6f}, {299.8f, 14.4f}, {300.f, 13.6f}}}};
    const Curve kEdge{std::array<Vector2, 10>{{{224.f, 17.4f}, {232.f, 19.4f}, {244.f, 21.0f}, {256.f, 21.4f}, {268.f, 20.9f}, {280.f, 19.3f}, {288.f, 17.5f}, {294.f, 15.5f}, {298.f, 13.7f}, {300.f, 13.2f}}}};
    const Curve kKeel{std::array<Vector2, 8>{{{228.f, 15.6f}, {244.f, 15.3f}, {258.f, 14.6f}, {268.f, 13.4f}, {274.5f, 12.5f}, {280.f, 12.9f}, {287.f, 14.0f}, {295.f, 15.2f}}}};
    const Curve kHalf{std::array<Vector2, 7>{{{232.f, 8.0f}, {250.f, 6.3f}, {265.f, 5.1f}, {278.f, 4.0f}, {289.f, 2.9f}, {296.f, 1.8f}, {300.f, 0.5f}}}};
    constexpr float kTip = 300.f, kLowerTip = 294.5f;
    const Vector2 kNostril{263.f, 26.3f}, kSlant{0.992f, -0.126f};

    const Vector3 kLegAside{300.f, 0.f, 0.f}, kArmAside{0.f, 300.f, 0.f};

    Vector3 left(const Vector3& p) { return {std::abs(p.x), p.y, p.z}; }

    // Inside a half ellipse that stands on a line (at 0, `up` going from it) the distance is below zero.
    float vault(float x, float up, float wide, float high, float power) {
        const float a = x / wide, b = std::max(up, 0.f) / high, k = std::pow(std::pow(a, power) + std::pow(b, power), 1.f / power);
        const float r = std::hypot(x, std::max(up, 0.f)), round = k > 1e-4f ? r * (1.f - 1.f / k) : -std::min(wide, high);
        return std::max(round, -up);
    }

    // `p` outside of z = `end` is as far off as the section there says and beyond it.
    float ended(float d, float past) { return past > 0.f ? std::hypot(std::max(d, 0.f), past) : d; }

}// namespace

// ---------------------------------------------------------------- the lines the feathers go by

Vector3 fauna::gullTrunkNormal(float z, float angle) {

    const auto at = [&](float zz, float a) { return gullTrunk(zz, a); };
    return unit(cross(at(z + 0.002f, angle) - at(z - 0.002f, angle), at(z, angle + 0.03f) - at(z, angle - 0.03f)));
}

Vector3 fauna::gullTrunk(float z, float angle, float out) {

    const float c = std::cos(angle);
    const Vector3 p{kWidth(z) * std::sin(angle), kMiddle(z) + (c > 0.f ? kAbove(z) : kBelow(z)) * c, z};
    return out == 0.f ? p : p + gullTrunkNormal(z, angle) * out;
}

float gull::armFront(float x) { return kFront(x); }
float gull::armBehind(float x) { return kBehind(x); }

float gull::armSunk(float x) { return 0.009f * ramp(0.084f, 0.044f, x); }

float gull::armSide(float x, float c, float side) {
    c = saturate(c);
    const float shape = 2.598f * std::sqrt(c) * (1.f - c), h = kThick(x) * (1.f - 80.f * armSunk(x));// it thins out as it goes down
    return h * (side > 0.f ? 0.92f : -0.62f) * shape + 0.10f * h * std::sin(math::PI * c);
}

// ---------------------------------------------------------------- the solids

Shape::Piece Shape::pieceAt(const Vector3& p) {
    return p.y > 200.f ? Piece::Arm : p.x > 200.f ? Piece::Leg : Piece::Body;
}

Vector3 Shape::home(const Vector3& p) {
    switch (pieceAt(p)) {
        case Piece::Arm: return p - kArmAside;
        case Piece::Leg: return p - kLegAside;
        default: return p;
    }
}

float Shape::billEdge(float y) {
    return eagle::between(y, {13.f, 16.f, 19.f, 20.8f, 23.f, 26.f, 30.f, 34.f}, {259.f, 253.f, 246.f, 243.5f, 249.f, 253.5f, 252.f, 250.f});
}

float Shape::mouth(float z) { return kEdge(z); }

float Shape::nostril(const Vector3& p) const {
    const float a = p.z - kNostril.x, b = p.y - kNostril.y;
    return std::hypot((a * kSlant.x + b * kSlant.y) / 4.4f, (b * kSlant.x - a * kSlant.y) / 1.05f);
}

float Shape::trunk(const Vector3& p) const {
    // The eyes are well behind the bill: the forehead is drawn back.
    constexpr float kFrom = -205.f, kTo = 256.f;
    const float z = std::clamp(p.z, kFrom, kTo), at = (z + 8.f * ramp(180.f, 236.f, z)) / kMetre;
    const float wide = kWidth(at) * kMetre, y = p.y - kMiddle(at) * kMetre, r = std::hypot(p.x, y);
    const float high = (y > 0.f ? kAbove(at) : kBelow(at)) * kMetre;
    const float k = std::hypot(p.x / wide, y / high), d = k > 1e-3f ? r * (1.f - 1.f / k) : -std::min(wide, high);
    return ended(0.95f * d, std::abs(p.z - z));
}

float Shape::arm(const Vector3& p) const {
    constexpr float kFrom = 44.f, kTo = 512.f, kThin = 0.9f;
    const float ax = std::clamp(p.x, kFrom, kTo), x = ax / kMetre;
    const float front = kFront(x) * kMetre, deep = front - kBehind(x) * kMetre, c = saturate((front - p.z) / deep);
    const float over = armSide(x, c, 1.f) * kMetre, under = armSide(x, c, -1.f) * kMetre;
    const float y = p.y - line_ + armSunk(x) * kMetre - 0.5f * (over + under), half = std::max(0.5f * (over - under), kThin);
    // Round in front and thin behind: a drop.
    const float nose = std::min(std::max(0.5f * kThick(x) * (1.f - 80.f * armSunk(x)) * kMetre, kThin), 0.4f * deep), ahead = nose - (front - p.z), flat = std::abs(y) - half;
    float d = flat;
    if (ahead > 0.f) d = std::max(std::hypot(ahead, y * nose / std::max(nose, half)) - nose, 0.7f * flat);
    return 0.85f * ended(ended(d, front - deep - p.z), std::max(p.x - kTo, kFrom - p.x));
}

// The skin between the three toes: taut, thin, and hollow in front.
float Shape::web(const Vector3& p) const {
    const float x = p.x - sole_.x, z = p.z - sole_.z, reach = std::hypot(x, z), angle = std::atan2(x, z);
    float d = 1e9f;
    for (size_t k = 0; k < 2; ++k) {
        const auto way = [&](const Toe& t) { return std::atan2(t.tip.x - sole_.x, t.tip.z - sole_.z); };
        const auto far = [&](const Toe& t) { return std::hypot(t.tip.x - sole_.x, t.tip.z - sole_.z); };
        const Toe &a = toes_[k], &b = toes_[k + 1];
        const float from = way(a), to = way(b), v = (angle - from) / (to - from), t = saturate(v);
        const float edge = mix(far(a), far(b), t) * (0.98f - 0.62f * t * (1.f - t)), high = mix(a.from.y, a.tip.y, saturate(reach / edge)) + 0.5f * std::sin(math::PI * t);
        const float aside = (v < 0.f ? -v : v > 1.f ? v - 1.f : 0.f) * std::abs(to - from) * reach;
        d = std::min(d, ended(ended(std::abs(p.y - high) - 0.55f, reach - edge), aside));
    }
    return d;
}

Shape::Shape(const GullRig& rig) {

    line_ = rig.rest[GullRig::WingLeft].y * kMetre;
    hip_ = rig.rest[GullRig::TibiaLeft] * kMetre, ankle_ = rig.rest[GullRig::TarsusLeft] * kMetre, sole_ = rig.rest[GullRig::FootLeft] * kMetre;

    const auto boxOf = [](const std::vector<sdf::Knot>& line) {
        Box3 b;
        for (const auto& k : line) b.expandByPoint(k.at + k.radius * 1.5f), b.expandByPoint(k.at - k.radius * 1.5f);
        return b;
    };
    const auto aside = [](Box3 b, const Vector3& by) { return Box3(b.min() + by, b.max() + by); };

    // ---- trunk and head
    solid_["body"] = {.detail = 1.f};
    solid_.join("body", [this](const Vector3& p) { return trunk(p); }, {{-72.f, -72.f, -206.f}, {72.f, 58.f, 257.f}});
    solid_.join("body", [](const Vector3& p) { return sdf::ellipsoid(left(p), {16.f, -22.f, 72.f}, {42.f, 46.f, 62.f}); }, {{-60.f, -70.f, 8.f}, {60.f, 26.f, 136.f}}, 26.f);// the breast

    solid_["head"] = {.cell = 0.8f, .detail = 2.4f};
    solid_.mark("head", [](const Vector3& p) { return 190.f - p.z; }, {{-40.f, 0.f, 186.f}, {40.f, 70.f, 262.f}}, 6.f);
    solid_.join("head", [](const Vector3& p) { return sdf::ellipsoid(p, {0.f, 31.5f, 203.f}, {20.8f, 20.6f, 29.f}); }, {{-22.f, 10.f, 173.f}, {22.f, 53.f, 233.f}}, 7.f);      // the braincase
    solid_.join("head", [](const Vector3& p) { return sdf::ellipsoid(p, {0.f, 27.6f, 229.f}, {12.4f, 14.f, 25.f}); }, {{-13.f, 13.f, 203.f}, {13.f, 42.f, 255.f}}, 7.f);      // the forehead, down to the bill
    solid_.join("head", [](const Vector3& p) { return sdf::ellipsoid(left(p), {9.f, 19.5f, 212.f}, {11.6f, 9.6f, 21.f}); }, {{-21.f, 9.f, 190.f}, {21.f, 30.f, 234.f}}, 7.f);   // the cheeks
    const std::vector<sdf::Knot> brow{{{15.6f, 39.6f, 199.f}, 1.6f}, {{16.6f, 39.9f, 207.f}, 2.0f}, {{15.7f, 39.2f, 216.f}, 2.0f}, {{12.4f, 36.8f, 226.f}, 1.5f}};
    Box3 above = boxOf(brow);
    above.expandByPoint({-above.max().x, above.min().y, above.min().z});
    solid_.join("head", [brow](const Vector3& p) { return sdf::tube(left(p), brow, 1.f); }, above, 5.f);// a slight ledge over the eye
    solid_.cut("head", [](const Vector3& p) { return sdf::ellipsoid(left(p), {23.6f, 31.5f, 232.f}, {9.5f, 7.f, 16.f}); }, {{-34.f, 24.f, 215.f}, {34.f, 39.f, 249.f}}, 8.f);// the lores

    // ---- the bill
    solid_["bill"] = {.cell = 0.4f, .detail = 4.f};
    const auto half = [](const Vector3& p, const Curve<10>& line) { return 1.f / std::sqrt(1.f + square((line(p.z + 0.5f) - line(p.z - 0.5f)))); };
    solid_.join("bill", [half](const Vector3& p) {// the lower one
        const float z = std::clamp(p.z, 232.f, kLowerTip), edge = kEdge(z) - 0.25f;
        return ended(0.9f * vault(std::abs(p.x), edge - p.y, 0.90f * kHalf(z), std::max(edge - kKeel(z), 0.3f), 2.2f), std::abs(p.z - z));
    }, {{-9.f, 11.f, 231.f}, {9.f, 22.f, 296.f}}, 2.4f);
    solid_.join("bill", [this, half](const Vector3& p) {
        // Its edge comes down over the lower one's, and the nostril is let into it.
        const float z = std::clamp(p.z, 232.f, kTip), edge = kEdge(z) + 0.1f;
        float d = vault(std::abs(p.x), p.y - edge, kHalf(z), std::max(kRidge(z) - edge, 0.4f), 2.1f) * half({p.x, p.y, z}, kRidge);
        if (const float in = nostril(p); in < 1.6f && std::abs(p.x) > 1.f) d += 1.5f * ramp(1.1f, 0.5f, in) - 0.25f * std::exp(-square((in - 1.35f) / 0.3f));
        return ended(d, std::abs(p.z - z));
    }, {{-9.f, 12.f, 231.f}, {9.f, 36.f, 301.f}}, 1.2f);
    // The corner of the mouth, a lip of bare skin that runs back under the eye.
    std::vector<sdf::Knot> lip, slit;
    for (int k = 0; k <= 8; ++k) {
        const float t = static_cast<float>(k) / 8.f, z = mix(225.f, 250.f, t), y = kEdge(z);
        float x = 24.f;
        for (int i = 0; i < 40; ++i) x = std::max(x - 0.8f * std::max(solid_({x, y, z}), 0.f), 0.f);
        lip.push_back({{x - 0.5f, y, z}, mix(0.7f, 1.3f, std::sin(math::PI * std::min(1.4f * t, 1.f)))});
        slit.push_back({{x + 0.7f, y, z}, mix(0.15f, 0.55f, ramp(0.f, 0.3f, t))});
    }
    Box3 lips = boxOf(lip);
    lips.expandByPoint({-lips.max().x, lips.min().y, lips.min().z});
    solid_.join("bill", [lip](const Vector3& p) { return sdf::tube(left(p), lip, 0.6f); }, lips, 1.6f);
    solid_.cut("bill", [slit](const Vector3& p) { const Vector3 q = left(p); return sdf::tube({q.x, q.y, q.z}, slit); }, lips, 0.5f);

    // ---- the eyes, each in its ring of bare skin
    solid_["eye"] = {.cell = 0.4f, .detail = 4.5f};
    eye_.set(30.f, 32.8f, 212.5f);
    for (int i = 0; i < 60; ++i) eye_.x -= 0.8f * solid_(eye_);// on the skin
    gaze_ = sdf::normals([this](const Vector3* p, float* d, std::size_t n) { solid_(p, d, n); }, {eye_}, 4.f).front();
    eye_ -= gaze_ * 4.2f;
    const Vector3 &eye = eye_, &gaze = gaze_;
    const float out = kEyeRadius + 2.2f;
    const Box3 round({-eye.x - out, eye.y - out, eye.z - out}, {eye.x + out, eye.y + out, eye.z + out});
    solid_.cut("eye", [eye, gaze](const Vector3& p) { return sdf::sphere(left(p), eye + gaze * 2.6f, kEyeRadius - 0.2f); }, round, 1.6f);
    solid_.join("eye", [eye, gaze](const Vector3& p) {
        const Vector3 q = left(p) - eye;
        const float along = q.dot(gaze), ring = (q - gaze * along).length();
        return std::hypot(ring - 4.75f, along - 3.3f) - 0.85f;
    }, round, 1.0f);
    solid_.join("eye", [eye](const Vector3& p) { return sdf::sphere(left(p), eye, kEyeRadius); }, round, 0.15f);

    // ---- the leg
    const auto side = [](const Vector3& p) { return p - kLegAside; };
    solid_["thigh"] = {.detail = 1.f};
    const std::vector<sdf::Knot> thigh{{hip_ + Vector3(0.f, 6.f, 0.f), 16.5f}, {mix(hip_, ankle_, 0.18f), 16.4f}, {mix(hip_, ankle_, 0.36f), 13.6f}, {mix(hip_, ankle_, 0.52f), 9.4f}, {mix(hip_, ankle_, 0.64f), 6.0f}, {mix(hip_, ankle_, 0.71f), 3.7f}};
    solid_.join("thigh", [side, thigh](const Vector3& p) { const Vector3 q = side(p); return 0.9f * sdf::tube({1.12f * (q.x - thigh[0].at.x) + thigh[0].at.x, q.y, q.z}, thigh, 2.f); }, aside(boxOf(thigh), kLegAside));
    solid_["leg"] = {.cell = 0.8f, .detail = 2.2f};
    const std::vector<sdf::Knot> shank{{mix(hip_, ankle_, 0.52f), 3.4f}, {mix(hip_, ankle_, 0.84f), 3.2f}, {mix(hip_, ankle_, 0.95f), 4.1f}, {ankle_, 4.9f}, {mix(ankle_, sole_, 0.09f), 4.0f}, {mix(ankle_, sole_, 0.24f), 3.3f}, {mix(ankle_, sole_, 0.60f), 3.2f}, {mix(ankle_, sole_, 0.88f), 3.6f}, {mix(ankle_, sole_, 1.01f), 4.3f}};
    solid_.join("leg", [side, shank, x = sole_.x](const Vector3& p) { const Vector3 q = side(p); return 0.85f * sdf::tube({1.28f * (q.x - x) + x, q.y, q.z}, shank, 1.5f); }, aside(boxOf(shank), kLegAside), 1.f);

    const float ground = sole_.y - 8.f;
    const auto toe = [&](float degrees, float from, float reach, float high, float claw) {
        const Vector3 ahead{std::sin(radians(degrees)), 0.f, std::cos(radians(degrees))}, root{sole_.x, ground, sole_.z};
        return Toe{root + ahead * from + Vector3(0.f, high, 0.f), root + ahead * reach + Vector3(0.f, 2.1f, 0.f), root + ahead * (reach + claw) + Vector3(0.f, 0.4f, 0.f)};
    };
    toes_ = {toe(-22.f, 2.f, 38.f, 5.4f, 6.5f), toe(1.f, 2.f, 48.f, 5.4f, 7.5f), toe(23.f, 2.f, 45.f, 5.4f, 6.f), toe(188.f, 2.f, 11.5f, 10.f, 4.f)};
    toes_[3].tip.y = ground + 6.2f, toes_[3].claw.y = ground + 4.6f;
    for (size_t k = 0; k < toes_.size(); ++k) {
        const Toe& t = toes_[k];
        const float thick = k == 3 ? 0.62f : k == 1 ? 1.f : 0.92f;
        // Swollen a little at each joint.
        std::vector<sdf::Knot> line;
        const int joints = k == 3 ? 1 : 3;
        for (int j = 0; j <= 4 * joints; ++j) {
            const float a = static_cast<float>(j) / static_cast<float>(4 * joints), knuckle = square(std::cos(math::PI * a * static_cast<float>(joints)));
            line.push_back({mix(t.from, t.tip, a) + Vector3(0.f, 0.3f * knuckle, 0.f), thick * (mix(3.0f, 1.75f, a) + 0.42f * knuckle)});
        }
        const std::vector<sdf::Knot> claw{{t.tip + Vector3(0.f, 0.5f, 0.f), 1.25f * thick}, {mix(t.tip, t.claw, 0.55f) + Vector3(0.f, 0.9f, 0.f), 0.85f * thick}, {t.claw, 0.28f}};
        solid_.join("leg", [side, line](const Vector3& p) { return sdf::tube(side(p), line, 0.8f); }, aside(boxOf(line), kLegAside), 1.8f);
        solid_.join("leg", [side, claw](const Vector3& p) { return sdf::tube(side(p), claw, 0.4f); }, aside(boxOf(claw), kLegAside), 0.3f);
    }
    solid_["web"] = {.cell = 0.4f, .detail = 1.8f};
    Box3 webs;
    for (size_t k = 0; k < 3; ++k) webs.expandByPoint(toes_[k].from), webs.expandByPoint(toes_[k].tip);
    webs.expandByPoint(sole_ + Vector3(0.f, 0.f, 50.f));
    solid_.join("web", [this, side](const Vector3& p) { return web(side(p)); }, aside(Box3(webs.min() - 1.5f, webs.max() + 1.5f), kLegAside), 1.4f);

    // ---- the arm of the wing
    solid_["arm"] = {.detail = 1.f};
    solid_.join("arm", [this](const Vector3& p) { return arm(p - kArmAside); }, {{25.f, 320.f, 13.f}, {513.f, 362.f, 140.f}});

    box_ = Box3({-80.f, -182.f, -212.f}, {520.f, 366.f, 306.f});
}
