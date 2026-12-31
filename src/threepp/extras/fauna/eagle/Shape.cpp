#include "Shape.hpp"

#include "threepp/utils/ThreadPool.hpp"

#include <limits>

using namespace threepp;
using namespace threepp::fauna::eagle;

namespace {

    const std::vector<Vector2> kCulmen{{26.f, 22.f}, {36.3f, 23.1f}, {50.f, 24.3f}, {58.5f, 23.5f}, {66.5f, 21.f}, {74.6f, 14.7f}, {81.f, 6.4f}, {85.2f, -1.f}, {87.f, -8.7f}, {86.6f, -15.3f}, {84.6f, -22.3f}};
    const std::vector<Vector2> kTomium{{26.f, -10.6f}, {36.6f, -7.9f}, {44.9f, -6.4f}, {52.f, -5.3f}, {60.f, -5.1f}, {67.f, -5.7f}, {74.2f, -7.f}, {78.8f, -9.6f}, {81.4f, -13.f}, {83.2f, -17.6f}, {84.6f, -22.3f}};
    const std::vector<Vector2> kGonys{{20.f, -23.6f}, {28.4f, -21.6f}, {36.f, -19.6f}, {44.9f, -17.2f}, {56.4f, -15.f}, {66.f, -13.2f}, {73.5f, -11.3f}, {78.f, -8.4f}};
    const std::vector<Vector2> kMouth{{1.6f, -19.8f}, {8.6f, -17.2f}, {16.8f, -14.f}, {26.7f, -10.7f}, {36.6f, -7.9f}, {44.9f, -6.4f}, {52.f, -5.3f}, {60.f, -5.1f}, {67.f, -5.7f}, {74.2f, -7.f}, {78.f, -8.4f}};
    const std::vector<Vector2> kCere{{51.6f, 25.5f}, {51.8f, 18.5f}, {49.2f, 11.9f}, {45.6f, 5.3f}, {44.4f, 0.3f}, {46.4f, -4.1f}, {47.5f, -7.5f}};

    // z, half width, height above and depth below the axis, height of the axis: from the bill to the tail.
    struct Ring {
        float z, wide, up, down, middle;
    };
    constexpr std::array<Ring, 12> kTrunk{{{30.f, 17.f, 22.f, 20.f, 2.f}, {10.f, 23.5f, 27.5f, 25.5f, 1.f}, {-10.f, 27.5f, 30.f, 28.5f, 0.5f}, {-31.f, 30.5f, 32.f, 35.f, -0.5f}, {-68.f, 37.f, 36.f, 44.5f, -1.f}, {-125.f, 53.f, 47.5f, 61.f, -0.5f}, {-200.f, 84.f, 70.f, 94.f, 0.f}, {-292.f, 97.f, 79.f, 99.f, 0.f}, {-372.f, 90.f, 74.f, 83.f, 0.f}, {-442.f, 67.f, 53.f, 56.f, 0.f}, {-511.f, 42.f, 29.f, 31.f, 0.f}, {-560.f, 14.f, 9.5f, 9.5f, 0.f}}};
    constexpr float kTailEnd = -560.f, kBillEnd = 30.f;

    // The way it turns outward (degrees), its line (forward, up), how thick it is and how long its claw.
    struct ToePlan {
        float yaw;
        std::vector<Vector2> line;
        std::vector<float> radii;
        float claw;
    };
    const std::array<ToePlan, 4> kToes{{{3.f, {{2.f, 1.f}, {24.f, -9.5f}, {43.f, -15.5f}, {60.f, -17.f}}, {11.f, 8.7f, 7.7f, 6.6f}, 31.f},
                                        {-38.f, {{2.f, 1.f}, {20.f, -9.5f}, {34.f, -16.f}, {45.f, -17.f}}, {11.f, 9.f, 8.f, 7.2f}, 35.f},
                                        {42.f, {{2.f, 1.f}, {20.f, -10.f}, {37.f, -16.5f}, {50.f, -18.f}}, {10.2f, 7.8f, 6.8f, 5.9f}, 27.f},
                                        {184.f, {{1.f, 0.f}, {17.f, -12.f}, {31.f, -17.f}}, {11.4f, 9.2f, 8.f}, 38.f}}};

    Smooth<1> profile(std::vector<float> at, const std::vector<float>& values) {
        std::vector<std::array<float, 1>> rows;
        for (const float v : values) rows.push_back({v});
        return {std::move(at), std::move(rows)};
    }

    // A limb through a few places in so many short pieces that no joint shows.
    std::vector<sdf::Knot> tapered(const std::vector<Vector3>& through, const std::vector<float>& radii, int n = 60) {
        auto at = distances(through);
        const float all = at.back();
        for (auto& a : at) a /= all;
        const auto thick = profile(std::move(at), radii);
        const auto line = curve(through, n);
        std::vector<sdf::Knot> out;
        for (int i = 0; i < n; ++i) out.push_back({line[static_cast<std::size_t>(i)], thick(static_cast<float>(i) / static_cast<float>(n - 1))[0]});
        return out;
    }

    // Joined on, unless it is too far off to change anything.
    float joined(float d, const Tube& tube, const Vector3& p, float blend) {
        return tube.atLeast(p) >= d + blend ? d : sdf::join(d, tube(p), blend);
    }

    Vector3 squashed(const Vector3& p) { return {0.35f * p.x, p.y, p.z}; }

}// namespace

std::pair<float, float> threepp::fauna::eagle::toLine(const Vector2& p, const std::vector<Vector2>& line) {
    float best = std::numeric_limits<float>::max(), at = 0.f, before = 0.f;
    for (std::size_t i = 0; i + 1 < line.size(); ++i) {
        const float dx = line[i + 1].x - line[i].x, dy = line[i + 1].y - line[i].y, l2 = dx * dx + dy * dy, l = std::sqrt(l2);
        const float t = saturate(((p.x - line[i].x) * dx + (p.y - line[i].y) * dy) / l2);
        const float far = square(p.x - line[i].x - t * dx) + square(p.y - line[i].y - t * dy);
        if (far < best) best = far, at = before + t * l;
        before += l;
    }
    return {std::sqrt(best), at / before};
}

bool threepp::fauna::eagle::inside(const Vector2& p, const std::vector<Vector2>& outline) {
    bool hit = false;
    for (std::size_t i = 0, j = outline.size() - 1; i < outline.size(); j = i++) {
        const Vector2 &a = outline[j], &b = outline[i];
        if ((a.y > p.y) != (b.y > p.y) && p.x < a.x + (b.x - a.x) * (p.y - a.y) / (b.y - a.y)) hit = !hit;
    }
    return hit;
}

float wing::lead(float x) {
    return between(std::abs(x), {0.f, 0.06f, 0.13f, 0.22f, 0.30f, 0.40f, 0.50f, 0.57f, 0.65f, 0.72f}, {0.160f, 0.175f, 0.170f, 0.148f, 0.134f, 0.142f, 0.160f, 0.146f, 0.118f, 0.092f});
}
float wing::chord(float x) { return between(std::abs(x), {0.02f, 0.30f, 0.50f, 0.65f, 0.73f}, {0.200f, 0.140f, 0.110f, 0.070f, 0.030f}); }
float wing::camber(float x, float z) {
    const float ax = std::abs(x), base = between(ax, {0.f, 0.08f, 0.3f, 0.55f, 0.75f}, {0.038f, 0.042f, 0.040f, 0.031f, 0.025f});
    const float t = std::clamp((lead(ax) - z) / 0.38f, 0.f, 1.15f), taper = 1.f - 0.5f * ramp(0.5f, 0.75f, ax);
    return base + 0.030f * std::sin(PI * saturate(0.9f * t)) * taper - 0.016f * t * t;
}
namespace {
    float thickness(float x, float z) {// half that of the arm, above the mean surface
        const float th = between(std::abs(x), {0.02f, 0.12f, 0.30f, 0.50f, 0.73f}, {0.056f, 0.046f, 0.030f, 0.022f, 0.008f});
        const float s = saturate((wing::lead(x) - z) / wing::chord(x));
        return th * 1.3f * std::sqrt(s) * (1.f - s);
    }
}// namespace
float wing::top(float x, float z) { return camber(x, z) + thickness(x, z); }
float wing::under(float x, float z) { return camber(x, z) - 0.6f * thickness(x, z); }

Tube::Tube(std::vector<sdf::Knot> line): line_(std::move(line)) {
    for (const auto& k : line_) include(k.at, k.radius);
}

void Tube::include(const Vector3& at, float r) {
    lo_ = {std::min(lo_.x, at.x - r), std::min(lo_.y, at.y - r), std::min(lo_.z, at.z - r)};
    hi_ = {std::max(hi_.x, at.x + r), std::max(hi_.y, at.y + r), std::max(hi_.z, at.z + r)};
}

float Tube::atLeast(const Vector3& p) const {
    const float x = std::max({lo_.x - p.x, p.x - hi_.x, 0.f}), y = std::max({lo_.y - p.y, p.y - hi_.y, 0.f}), z = std::max({lo_.z - p.z, p.z - hi_.z, 0.f});
    const float d = std::sqrt(x * x + y * y + z * z);
    return d > 0.f ? d : -std::numeric_limits<float>::max();
}

Shape::Vault::Vault(const std::vector<Vector2>& top, const std::vector<Vector2>& bottom, const Smooth<1>& wide, float power): power_(power) {
    std::vector<Vector2> outline = top;
    outline.insert(outline.end(), bottom.rbegin(), bottom.rend());
    Vector2 lo = outline[0], hi = outline[0];
    for (const auto& p : outline) lo = {std::min(lo.x, p.x), std::min(lo.y, p.y)}, hi = {std::max(hi.x, p.x), std::max(hi.y, p.y)};
    constexpr float kCell = 0.2f;
    side_ = Table<4>({lo.x - 14.f, lo.y - 14.f}, {hi.x + 14.f, hi.y + 14.f}, kCell);
    const int rows = side_.rows(), columns = side_.columns();
    std::vector<unsigned char> free(static_cast<std::size_t>(rows) * static_cast<std::size_t>(columns), 0);
    ThreadPool::shared().parallelFor(0, rows, [&](int i) {
        for (int j = 0; j < columns; ++j) {
            const Vector2 p = side_.place(i, j);
            const auto [up, atUp] = toLine(p, top);
            const auto [down, atDown] = toLine(p, bottom);
            const bool in = inside(p, outline);
            const float edge = std::min(up, down);
            // Off the inside, what the nearest line says.
            side_(i, j) = {in ? -edge : edge, up < down ? 1.f : 0.f, up < down ? wide(atUp)[0] : wide(atDown)[0], std::max(up + down, 0.4f)};
            free[static_cast<std::size_t>(i) * static_cast<std::size_t>(columns) + static_cast<std::size_t>(j)] = in && edge > 0.6f * kCell;
        }
    });
    // Between the lines, the smoothest surface that joins what they say.
    constexpr float kOver = 1.93f;
    for (int round = 0; round < 700; ++round) {
        float moved = 0.f;
        for (int i = 1; i + 1 < rows; ++i) {
            for (int j = 1; j + 1 < columns; ++j) {
                if (!free[static_cast<std::size_t>(i) * static_cast<std::size_t>(columns) + static_cast<std::size_t>(j)]) continue;
                auto& here = side_(i, j);
                for (std::size_t c = 1; c < 3; ++c) {
                    const float step = kOver * (0.25f * (side_(i - 1, j)[c] + side_(i + 1, j)[c] + side_(i, j - 1)[c] + side_(i, j + 1)[c]) - here[c]);
                    here[c] += step;
                    moved = std::max(moved, std::abs(step));
                }
            }
        }
        if (moved < 1e-5f) break;
    }
}

float Shape::Vault::operator()(const Vector3& p) const {
    const auto s = side_.look(p.z, p.y);
    const float edge = s[0] + side_.beyond(p.z, p.y), rise = saturate(s[1]), w = std::max(s[2], 0.05f), deep = s[3], x = std::abs(p.x), k = power_;
    if (edge >= 0.f) {// nothing of it on the ridge, all of it at the bottom
        const float there = w * std::pow(saturate(1.f - std::pow(rise, k)), 1.f / k);
        return std::hypot(edge, std::max(x - there, 0.f));
    }
    const float a = std::pow(x / w, k - 1.f), b = std::pow(rise, k - 1.f);
    const float slope = std::hypot(k * a / w, k * b / deep);
    return std::max((a * x / w + b * rise - 1.f) / std::max(slope, 0.5f / w), edge);
}

Shape::Shape() {

    const auto culmen = curve(kCulmen, 70), tomium = curve(kTomium, 70), gonys = curve(kGonys, 50), mouth = curve(kMouth, 70), cere = curve(kCere, 40);
    upper_ = Vault(culmen, tomium, profile({0.f, 0.08f, 0.25f, 0.42f, 0.55f, 0.68f, 0.80f, 0.90f, 1.f}, {13.f, 12.f, 10.4f, 9.2f, 7.7f, 5.7f, 3.6f, 2.f, 0.25f}), 2.3f);
    {
        // The lower one stands on its head.
        std::vector<Vector2> top, bottom;
        for (const auto& p : gonys) top.emplace_back(p.x, -p.y);
        for (std::size_t i = 18; i < mouth.size(); ++i) bottom.emplace_back(mouth[i].x, -mouth[i].y + 0.35f);
        lower_ = Vault(top, bottom, profile({0.f, 0.2f, 0.45f, 0.7f, 0.88f, 1.f}, {12.6f, 11.2f, 8.9f, 6.6f, 4.2f, 0.6f}), 2.1f);
    }
    for (auto p = cere.rbegin(); p != cere.rend(); ++p) cereY_.push_back(p->y), cereZ_.push_back(p->x);
    const auto beside = [](const std::vector<Vector2>& line, const Vector2& lo, const Vector2& hi) {
        Table<> t(lo, hi, 0.2f);
        for (int i = 0; i < t.rows(); ++i)
            for (int j = 0; j < t.columns(); ++j) t(i, j) = {toLine(t.place(i, j), line).first};
        return t;
    };
    toCere_ = beside(cere, {28.f, -14.f}, {92.f, 30.f});
    toMouth_ = beside(mouth, {-4.f, -30.f}, {92.f, 12.f});

    {
        std::vector<float> z;
        std::vector<std::array<float, 4>> rows;
        for (auto r = kTrunk.rbegin(); r != kTrunk.rend(); ++r) z.push_back(r->z), rows.push_back({r->wide, r->up, r->down, r->middle});
        const Smooth<4> f(std::move(z), std::move(rows));
        for (int i = 0; i < 1200; ++i) {
            const float at = mix(kTailEnd, kBillEnd, static_cast<float>(i) / 1199.f);
            const auto r = f(at);
            stationZ_.push_back(at), stations_.push_back({r[0], r[1], r[2], r[3]});
        }
    }
    constexpr std::array<float, 5> kBrowRadii{1.6f, 3.2f, 3.6f, 3.3f, 2.2f};
    for (std::size_t i = 0; i < kBrow.size(); ++i) brow_.push_back({kBrow[i], kBrowRadii[i]});

    // The bare corners of the mouth lie on the cheek and run out of the edge of the bill.
    {
        constexpr std::size_t n = 44;
        std::vector<float> x;
        for (std::size_t i = 0; i < n; ++i) {
            float out = 34.f;
            for (int k = 0; k < 40; ++k) {
                const Vector3 p(out, mouth[i].y, mouth[i].x);
                out = std::max(out - 0.8f * std::max(std::min(feathered(p), upper_(p)), -2.f), 0.f);
            }
            x.push_back(out);
        }
        x = blurred(x, 2.5f);
        std::vector<sdf::Knot> over, under, between;
        for (std::size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(n - 1), full = ramp(0.f, 0.22f, t), out = ramp(0.75f, 1.f, t);
            const float r = 0.55f + 1.25f * full - 0.55f * out, in = 0.75f + 0.8f * (1.f - full) + 0.6f * out, apart = 0.45f + 1.15f * full;
            const Vector3 at(x[i], mouth[i].y, mouth[i].x);
            over.push_back({at + Vector3(-in, apart, 0.f), r});
            under.push_back({at + Vector3(-in, -apart, 0.f), 1.05f * r});
            between.push_back({squashed(at + Vector3(0.5f, 0.f, 0.f)), 0.12f + 0.62f * ramp(0.06f, 0.35f, t)});
        }
        lipOver_ = Tube(std::move(over)), lipUnder_ = Tube(std::move(under)), slit_ = Tube(std::move(between));
    }

    // Feet.
    shankLine_ = {{0.f, -4.f, 0.f}, {-1.5f, 24.f, -5.f}, {-4.f, 52.f, -13.f}, {-7.5f, 84.f, -23.f}, {-9.f, 104.f, -28.f}};
    shank_ = Tube(tapered(shankLine_, {12.f, 9.6f, 9.f, 10.f, 12.f}));
    for (std::size_t i = 0; i < 4; ++i) {
        const auto& plan = kToes[i];
        Toe& toe = toes_[i];
        const float a = radians(plan.yaw);
        toe.ahead = {std::sin(a), 0.f, std::cos(a)};
        for (const auto& p : plan.line) toe.joints.push_back(toe.ahead * p.x + Vector3(0.f, p.y, 0.f));
        toe.radii = plan.radii, toe.claw = plan.claw;
        const auto knots = tapered(toe.joints, toe.radii);
        toeTubes_[i] = Tube(knots), reach_[i] = Tube(knots);
        for (std::size_t k = 0; k < toe.joints.size(); ++k) reach_[i].include(toe.joints[k], 1.6f * toe.radii[k] + 2.f);
        // The claw curls down through more than a quarter of a turn.
        auto& line = talonLines_[i];
        line.push_back(toe.joints.back() + Vector3(0.f, 1.6f, 0.f) - toe.ahead * 2.f);
        const float step = toe.claw * 1.24f / 59.f;
        for (int k = 0; k < 60; ++k) {
            const float turn = radians(mix(10.f, -104.f, static_cast<float>(k) / 59.f));
            line.push_back(line.back() + (toe.ahead * std::cos(turn) + Vector3(0.f, std::sin(turn), 0.f)) * step);
        }
        std::vector<sdf::Knot> claw;
        for (std::size_t k = 0; k < line.size(); ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(line.size() - 1);
            claw.push_back({line[k], toe.radii.back() * 0.86f * std::pow(1.f - t, 0.7f) * (1.f - 0.15f * t) + 0.15f});
            reach_[i].include(line[k], claw.back().radius);
        }
        talons_[i] = Tube(std::move(claw));
    }
    thigh_ = Tube(tapered({{0.f, 6.f, 0.f}, {0.f, -22.f, 1.f}, {0.f, -48.f, 0.f}, {0.f, -76.f, -2.f}, {0.f, -98.f, -2.f}, {0.f, -114.f, 0.f}}, {30.f, 36.f, 32.f, 24.f, 17.5f, 13.5f}));
}

Shape::Station Shape::station(float z) const {
    const float at = std::clamp((z - kTailEnd) / (kBillEnd - kTailEnd), 0.f, 1.f) * static_cast<float>(stations_.size() - 1);
    const std::size_t i = std::min(static_cast<std::size_t>(at), stations_.size() - 2);
    const float t = at - static_cast<float>(i);
    const Station &a = stations_[i], &b = stations_[i + 1];
    return {mix(a.wide, b.wide, t), mix(a.up, b.up, t), mix(a.down, b.down, t), mix(a.middle, b.middle, t)};
}

namespace {

    float body(const Shape& shape, const Vector3& p) {
        const auto s = shape.station(p.z);
        const float y = p.y - s.middle, r = std::hypot(p.x, y), high = mix(s.down, s.up, ramp(-0.6f, 0.6f, y / std::max(r, 1e-3f)));
        const float k = std::hypot(p.x / s.wide, y / high);
        const float here = r > 1e-3f ? r * (1.f - 1.f / std::max(k, 1e-3f)) : -std::min(s.wide, high);
        const float ends = std::max(p.z - kBillEnd, kTailEnd - p.z);
        return ends > 0.f ? std::hypot(std::max(here, 0.f), ends) : std::max(0.92f * here, ends);
    }

}// namespace

float Shape::feathered(const Vector3& p) const {
    float d = body(*this, p);
    d = sdf::join(d, sdf::ellipsoid(p, {0.f, 6.5f, -10.f}, {25.5f, 23.5f, 38.f}), 6.f);// the braincase
    d = sdf::join(d, sdf::ellipsoid(p, {0.f, 6.f, 17.f}, {17.5f, 20.5f, 26.f}), 8.f);  // the forehead, flat on toward the bill
    d = sdf::join(d, sdf::ellipsoid(p, {9.f, -12.f, 0.f}, {15.5f, 13.5f, 27.f}), 8.f); // the muscles of the jaw
    // Hollow before the eye, between brow and mouth.
    d = sdf::cut(d, sdf::ellipsoid(p, {30.5f, 1.5f, 24.f}, {12.5f, 8.f, 17.f}), 7.f);
    // The ledge over the eye, running down toward the bill, is its scowl.
    return sdf::join(d, sdf::tube(p, brow_, 1.5f), 5.5f);
}

bool Shape::beyondCere(const Vector3& p) const { return p.z > between(p.y, cereY_, cereZ_); }

float Shape::upperBill(const Vector3& p) const { return upper_(p); }

float Shape::slit(const Vector3& p) const { return slit_(squashed(p)); }

Shape::Lids Shape::lids(const Vector3& p) const {
    // A thicker ball round the eye, open to the front; the upper lid comes farther over it than the lower.
    static const Vector3 e1 = unit(cross({0.f, 1.f, 0.f}, kGaze)), e2 = cross(kGaze, e1);
    const Vector3 q = p - kEye;
    const float u = q.dot(e1), v = q.dot(e2), w = q.dot(kGaze), r = q.length();
    const float oval = std::hypot(u / 7.75f, v / (v > 0.f ? 4.7f : 7.2f));
    const float ball = std::abs(r - (kEyeRadius + 0.75f)) - 0.75f;
    const float rim = std::hypot((oval - 1.13f) * 7.4f, r - (kEyeRadius + 0.55f)) - 1.05f, shell = std::max(ball, (1.13f - oval) * 7.f);
    return {w > 0.f ? std::min(shell, rim) : 30.f, oval, w};
}

float Shape::head(const Vector3& at) const {
    const Vector3 p(std::abs(at.x), at.y, at.z);
    float d = feathered(p);
    d = sdf::cut(d, sdf::sphere(p, kEye + kGaze * 5.2f, kEyeRadius + 1.f), 2.6f);// the eye sits in a hollow
    d = sdf::join(d, lower_({p.x, -p.y, p.z}), 3.f);
    {
        // The horn starts a little proud of the cere, and the nostril is let into it.
        float up = upper_(p);
        const float far = toCere(p);
        if (beyondCere(p)) up -= 0.55f * ramp(0.f, 2.2f, far) * ramp(88.f, 60.f, p.z);
        up += 0.45f * std::exp(-square(far / 0.55f));
        const float z = p.z - kNostril.x, y = p.y - kNostril.y, along = z * kSlant.x + y * kSlant.y, across = y * kSlant.x - z * kSlant.y;
        const float oval = std::hypot(along / 5.f, across / (across > 0.f ? 1.5f : 1.9f));
        up += 3.4f * ramp(1.12f, 0.55f, oval) - 0.55f * std::exp(-square((oval - 1.35f) / 0.35f));
        d = sdf::join(d, up, 2.2f);
    }
    if (std::min(lipOver_.atLeast(p), lipUnder_.atLeast(p)) < d + 1.4f) d = sdf::join(d, sdf::join(lipOver_(p), lipUnder_(p), 0.5f), 0.9f);
    if (slit_.atLeast(squashed(p)) < 0.35f - d) d = sdf::cut(d, slit(p), 0.35f);
    const float eye = (p - kEye).length() - kEyeRadius;
    if (eye - 3.f < d + 1.3f) d = sdf::join(d, lids(p).distance, 1.3f);
    return sdf::cut(d, eye + 0.15f);
}

float Shape::trunk(const Vector3& at) const {
    const Vector3 p(std::abs(at.x), at.y, at.z);
    float d = body(*this, p);
    d = sdf::join(d, sdf::ellipsoid(p, {30.f, -34.f, -232.f}, {50.f, 46.f, 96.f}), 40.f);// the breast, either side of the keel
    return sdf::join(d, sdf::ellipsoid(p, {46.f, 22.f, -215.f}, {40.f, 34.f, 62.f}), 30.f);// the shoulders
}

float Shape::talon(const Vector3& p, int toe) const {
    // Narrower than it is high.
    const auto i = static_cast<std::size_t>(toe);
    const Vector3 &ahead = toes_[i].ahead, side(ahead.z, 0.f, -ahead.x);
    return talons_[i](p + side * (0.24f * (p - talonLines_[i][0]).dot(side)));
}

float Shape::foot(const Vector3& p) const {
    float d = shank_(p);
    d = sdf::join(d, sdf::ellipsoid(p, {0.f, -4.f, 1.f}, {15.5f, 10.5f, 15.5f}), 6.f);// the palm
    for (std::size_t i = 0; i < 4; ++i) {
        if (reach_[i].atLeast(p) >= d + 3.2f) continue;
        const Toe& toe = toes_[i];
        const auto& line = toe.joints;
        const auto& radii = toe.radii;
        float t = toeTubes_[i](p);
        for (std::size_t k = 1; k < line.size(); ++k) {
            // Pads under the joints; the last is the swollen ball behind the claw.
            const bool last = k + 1 == line.size();
            const Vector3 pad = line[k] + Vector3(0.f, -radii[k] * (last ? 0.42f : 0.52f), 0.f) - toe.ahead * (last ? 0.5f : 0.f);
            t = sdf::join(t, sdf::sphere(p, pad, radii[k] * (last ? 0.98f : 0.72f)), 2.4f);
        }
        if (line.size() > 3) {
            for (const std::size_t k : {std::size_t(1), std::size_t(2)}) {
                const Vector3 nick = (line[k] + line[k + 1]) * 0.5f - Vector3(0.f, 1.25f * radii[k], 0.f);
                t = sdf::cut(t, sdf::sphere(p, nick, 0.42f * radii[k]), 1.8f);
            }
        }
        d = sdf::join(d, t, 3.2f);
        d = sdf::join(d, sdf::sphere(p, line.back() + toe.ahead * 1.6f + Vector3(0.f, 1.6f, 0.f), 0.93f * radii.back()), 1.f);// the cuff of skin round the claw
        d = sdf::join(d, talon(p, static_cast<int>(i)), 0.25f);
    }
    for (const std::size_t other : {std::size_t(1), std::size_t(2)})// webs between the roots of the front toes
        d = sdf::join(d, sdf::ellipsoid(p, (toes_[0].joints[1] + toes_[other].joints[1]) * 0.36f + Vector3(0.f, 2.f, 2.f), {8.f, 6.f, 7.f}), 5.f);
    return d;
}

float Shape::thigh(const Vector3& p) const { return thigh_({1.12f * p.x, p.y, p.z}); }

float Shape::arm(const Vector3& p) const {
    constexpr float kFrom = 0.02f, kTo = 0.735f;
    const float x = p.x / kMetre, y = p.y / kMetre, z = p.z / kMetre, ax = std::clamp(x, kFrom, kTo);
    const float front = wing::lead(ax), deep = wing::chord(ax), s = saturate((front - z) / deep), at = std::clamp(z, front - deep, front);
    const float over = wing::top(ax, at), below = wing::under(ax, at), middle = 0.5f * (over + below), half = 0.5f * (over - below);
    // Round in front and thin behind: a drop.
    const float nose = std::min(0.011f * between(ax, {0.02f, 0.3f, 0.6f, 0.735f}, {1.5f, 1.15f, 0.8f, 0.35f}), 0.4f * deep), ahead = nose - (front - z);
    const float flat = std::abs(y - middle) - std::max(half, 0.002f + 0.004f * (1.f - s));
    float d = flat;
    if (ahead > 0.f) d = std::max(std::hypot(ahead, (y - middle) * nose / std::max(nose, half + 0.002f)) - nose, 0.7f * flat);
    if (const float behind = front - deep - z; behind > 0.f) d = std::hypot(std::max(d, 0.f), behind);
    if (const float past = std::max(x - kTo, kFrom - x); past > 0.f) d = std::hypot(std::max(d, 0.f), past);
    return 0.8f * kMetre * d;
}
