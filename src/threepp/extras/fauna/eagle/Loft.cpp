#include "Loft.hpp"

#include "threepp/utils/ThreadPool.hpp"

using namespace threepp;
using namespace threepp::fauna::eagle;

namespace {

    // z, y, half width, how far it goes above and below, and to its left: from the face to the root of the tail.
    using Places = std::array<std::array<float, 6>, 12>;
    constexpr Places kPerched{{{0.2010f, 0.4530f, 0.0100f, 0.0165f, 0.0165f, 0.0158f},
                               {0.1800f, 0.4500f, 0.0212f, 0.0250f, 0.0275f, 0.0125f},
                               {0.1555f, 0.4515f, 0.0316f, 0.0325f, 0.0352f, 0.0088f},// the eyes
                               {0.1260f, 0.4455f, 0.0374f, 0.0357f, 0.0460f, 0.0042f},
                               {0.0975f, 0.4210f, 0.0425f, 0.0408f, 0.0540f, 0.0012f},// the nape
                               {0.0700f, 0.3710f, 0.0570f, 0.0500f, 0.0650f, 0.f},
                               {0.0480f, 0.2980f, 0.0865f, 0.0720f, 0.0970f, 0.f},// the breast
                               {-0.0020f, 0.2180f, 0.1000f, 0.0820f, 0.1020f, 0.f},
                               {-0.0540f, 0.1580f, 0.0930f, 0.0770f, 0.0860f, 0.f},
                               {-0.1120f, 0.1170f, 0.0690f, 0.0550f, 0.0580f, 0.f},
                               {-0.1750f, 0.0900f, 0.0440f, 0.0300f, 0.0320f, 0.f},
                               {-0.2200f, 0.0700f, 0.0150f, 0.0100f, 0.0100f, 0.f}}};
    constexpr Places kFlying{{{0.4095f, 0.0347f, 0.0100f, 0.0165f, 0.0165f, 0.f},
                              {0.3885f, 0.0313f, 0.0212f, 0.0250f, 0.0275f, 0.f},
                              {0.3640f, 0.0325f, 0.0316f, 0.0325f, 0.0352f, 0.f},
                              {0.3345f, 0.0290f, 0.0366f, 0.0350f, 0.0430f, 0.f},
                              {0.3030f, 0.0210f, 0.0385f, 0.0378f, 0.0465f, 0.f},
                              {0.2480f, 0.0090f, 0.0500f, 0.0480f, 0.0600f, 0.f},
                              {0.1650f, 0.0000f, 0.0900f, 0.0720f, 0.0920f, 0.f},
                              {0.0650f, -0.0040f, 0.1020f, 0.0800f, 0.0960f, 0.f},
                              {-0.0350f, -0.0010f, 0.0930f, 0.0740f, 0.0820f, 0.f},
                              {-0.1300f, 0.0070f, 0.0700f, 0.0540f, 0.0580f, 0.f},
                              {-0.2150f, 0.0140f, 0.0450f, 0.0310f, 0.0320f, 0.f},
                              {-0.2650f, 0.0160f, 0.0150f, 0.0100f, 0.0100f, 0.f}}};
    constexpr float kStep = 0.0006f, kPast = 0.07f;// of the tables, and how far they go on beyond both ends

    Vector3 vectorOf(const std::array<float, 3>& a) { return {a[0], a[1], a[2]}; }

    // The part of the flank (z, y) that the folded wing lies over.
    const std::vector<Vector2> kUnderWing{{0.075f, 0.250f}, {0.050f, 0.305f}, {-0.020f, 0.305f}, {-0.110f, 0.230f}, {-0.190f, 0.150f}, {-0.290f, 0.050f}, {-0.190f, 0.075f}, {-0.060f, 0.115f}, {0.030f, 0.165f}};

}// namespace

// The perched bird's places and radii are the sculpture's, and so is how far its skin is from the axis, by z and the angle.
struct Loft::Rest {
    std::vector<float> at;// before the eyes below zero (m)
    std::vector<Vector3> radii;
    float eyes = 0.f;
    Table<> skin;

    [[nodiscard]] Vector3 radiiAt(float s) const {
        const float a = std::clamp((std::clamp(s, at.front(), at.back()) + eyes + kPast) / kStep, 0.f, static_cast<float>(radii.size()) - 1.001f);
        const auto i = static_cast<std::size_t>(a);
        return mix(radii[i], radii[i + 1], a - static_cast<float>(i));
    }
};

Loft::Loft(std::shared_ptr<const Shape> shape, Pose pose): shape_(std::move(shape)) {
    auto rest = std::make_shared<Rest>();
    lay(Pose::Perched);
    rest->eyes = eyes();
    for (const float k : keys_) rest->at.push_back(k - rest->eyes);
    rest->radii = radii_;
    if (pose != Pose::Perched) lay(pose);

    constexpr int kAround = 240;
    rest->skin = Table<>(-566.f, 0.f, 1.5f, 2.f * PI / kAround, 408, kAround + 1);
    ThreadPool::shared().parallelFor(0, rest->skin.rows(), [&](int i) {
        const float z = rest->skin.place(i, 0).x, middle = shape_->station(z).middle;
        for (int j = 0; j <= kAround; ++j) {
            const float angle = 2.f * PI * static_cast<float>(j) / kAround, c = std::cos(angle), s = std::sin(angle);
            float r = 128.f;
            for (int k = 0; k < 34; ++k) {
                const Vector3 p(r * c, r * s + middle, z);
                // The bill is left out: no feather stands on it.
                r = std::max(r - 0.9f * (z > -90.f ? shape_->feathered({std::abs(p.x), p.y, p.z}) : shape_->trunk(p)), 0.5f);
            }
            rest->skin(i, j) = {r};
        }
    });
    rest_ = std::move(rest);
}

void Loft::lay(Pose pose) {
    const Places& c = pose == Pose::Perched ? kPerched : kFlying;
    std::vector<Vector3> places;
    for (const auto& r : c) places.emplace_back(r[5], r[1], r[0]);
    keys_ = distances(places);
    std::vector<std::array<float, 3>> at, radii;
    for (std::size_t i = 0; i < c.size(); ++i) at.push_back({places[i].x, places[i].y, places[i].z}), radii.push_back({c[i][2], c[i][3], c[i][4]});
    const Smooth<3> way(keys_, std::move(at)), round(keys_, std::move(radii));
    const Vector3 first = unit(vectorOf(way(0.004f)) - vectorOf(way(0.f))), last = unit(vectorOf(way(length())) - vectorOf(way(length() - 0.004f)));
    places_.clear(), ways_.clear(), radii_.clear();
    const int n = static_cast<int>((length() + 2.f * kPast) / kStep) + 1;
    for (int i = 0; i < n; ++i) {
        const float s = kStep * static_cast<float>(i) - kPast, in = std::clamp(s, 0.f, length());
        places_.push_back(vectorOf(way(in)) + first * std::min(s, 0.f) + last * std::max(s - length(), 0.f));
        radii_.push_back(vectorOf(round(in)));
    }
    // Rounded off: at a sharp bend the rings would lie over each other at the throat.
    places_ = blurred(places_, 0.011f / kStep);
    radii_ = blurred(radii_, 0.007f / kStep);
    for (int i = 0; i < n; ++i) ways_.push_back((places_[static_cast<std::size_t>(std::min(i + 1, n - 1))] - places_[static_cast<std::size_t>(std::max(i - 1, 0))]) * (1.f / kStep));
    ways_ = blurred(ways_, 0.019f / kStep);
    head_ = frame(eyes());
    headAt_ = centre(eyes()) + head_.up * 0.0006f;
}

Vector3 Loft::read(const std::vector<Vector3>& table, float s) const {
    const float a = std::clamp((s + kPast) / kStep, 0.f, static_cast<float>(table.size()) - 1.001f);
    const auto i = static_cast<std::size_t>(a);
    return mix(table[i], table[i + 1], a - static_cast<float>(i));
}

Loft::Frame Loft::frame(float s) const {
    const Vector3 ahead = unit(read(ways_, s)) * -1.f, side = unit(cross({0.f, 1.f, 0.f}, ahead));
    return {side, cross(ahead, side), ahead};
}

Vector3 Loft::place(const Vector3& mm) const {
    const Vector3 q = mm * (1.f / kMetre);
    const float w = ramp(0.026f, 0.066f, -q.z);
    const Vector3 head = fromHead(q);
    if (w <= 0.f) return head;
    const auto& at = rest_->at;
    const float s = between(-q.z, at, keys_) + std::min(-q.z - at.front(), 0.f) + std::max(-q.z - at.back(), 0.f);
    const Vector3 here = radii(std::clamp(s, 0.f, length())), was = rest_->radiiAt(-q.z);
    const float high = mix(here.z / was.z, here.y / was.y, ramp(-0.02f, 0.02f, q.y));
    const Frame f = frame(s);
    return mix(head, centre(s) + f.side * (q.x * here.x / was.x) + f.up * (q.y * high + 0.0006f), w);
}

Vector3 Loft::onShape(float s, float angle) const {
    const auto& at = rest_->at;
    const float z = -kMetre * (between(s, keys_, at) + std::min(s, 0.f) + std::max(s - length(), 0.f));
    const float r = rest_->skin.at(z, angle - 2.f * PI * std::floor(angle / (2.f * PI)));
    return {r * std::cos(angle), r * std::sin(angle) + shape_->station(z).middle, z};
}

Vector3 Loft::normal(float s, float angle) const {
    constexpr float ds = 0.0016f, da = 0.05f;
    return unit(cross(point(s + ds, angle) - point(s - ds, angle), point(s, angle + da) - point(s, angle - da)));
}

float Loft::girth(float s) const {
    float all = 0.f;
    Vector3 before = point(s, 0.f);
    for (int i = 1; i <= 48; ++i) {
        const Vector3 p = point(s, 2.f * PI * static_cast<float>(i) / 48.f);
        all += (p - before).length(), before = p;
    }
    return all;
}

Tint::Tint(const Loft& perched): length_(perched.length()) {
    const auto smooth = [&](const std::array<std::array<float, 3>, 12>& picked) {
        std::vector<std::array<float, 3>> rows;
        for (const auto& c : picked) {
            const Vector3 v = rgb(c[0], c[1], c[2]);
            rows.push_back({v.x, v.y, v.z});
        }
        return Smooth<3>(perched.keys(), std::move(rows));
    };
    below_ = smooth({{{206, 194, 170}, {206, 192, 166}, {204, 188, 160}, {198, 180, 150}, {176, 154, 122}, {148, 121, 92}, {116, 90, 66}, {88, 66, 48}, {66, 48, 35}, {56, 41, 31}, {54, 40, 30}, {54, 40, 30}}});
    above_ = smooth({{{168, 152, 126}, {170, 152, 124}, {170, 150, 122}, {172, 150, 120}, {166, 142, 112}, {138, 114, 88}, {108, 85, 64}, {92, 72, 55}, {82, 64, 50}, {80, 62, 48}, {82, 64, 49}, {84, 66, 50}}});
}

Vector3 Tint::operator()(float s, float angle) const {
    const float at = std::clamp(s, 0.f, length_);
    return mix(vectorOf(below_(at)), vectorOf(above_(at)), ramp(-0.35f, 0.75f, std::sin(angle)));
}

Vector3 Tint::mottled(float s, float angle, const Vector3& p) const {
    return saturate((*this)(s, angle) * (1.f + 0.30f * sdf::fbm(p * (1.f / 0.045f), 3, 5) + 0.18f * sdf::noise(p * (1.f / 0.011f), 9)));
}

CoatPlan::CoatPlan(const Loft& perched) {
    const auto& k = perched.keys();
    f_ = {{k[0], k[2], k[3], k[4], k[5], k[6], k[8], k[10], k[11]},
          {{3.f, 3.2f, 11.f, 3.2f, 0.02f}, {3.4f, 3.6f, 17.f, 4.4f, 0.04f}, {4.4f, 5.f, 29.f, 6.5f, 0.07f}, {7.f, 7.6f, 52.f, 10.5f, 0.11f}, {9.f, 9.5f, 60.f, 14.f, 0.11f}, {11.5f, 12.f, 58.f, 22.f, 0.085f}, {13.f, 13.5f, 70.f, 27.f, 0.095f}, {13.f, 13.f, 82.f, 25.f, 0.11f}, {12.f, 12.f, 70.f, 22.f, 0.10f}}};
}

Coat CoatPlan::operator()(float s) const {
    const auto r = f_(std::clamp(s, f_.first(), f_.last()));
    return {r[0], r[1], r[2], r[3], r[4]};
}

Bare::Bare(): table_(Vector2(-60.f, -50.f), Vector2(95.f, 45.f), 0.25f) {
    const std::vector<Vector2> outline{{33.f, 36.f}, {36.3f, 24.5f}, {37.4f, 16.f}, {39.6f, 8.f}, {41.2f, 2.6f}, {36.5f, -2.4f}, {27.f, -6.4f}, {17.f, -10.9f}, {7.f, -15.7f}, {0.6f, -18.6f}, {0.4f, -21.f}, {9.f, -20.1f}, {18.f, -17.6f}, {24.5f, -16.4f}, {28.f, -19.f}, {28.5f, -28.f}, {100.f, -28.f}, {100.f, 36.f}};
    auto closed = outline;
    closed.push_back(outline.front());
    ThreadPool::shared().parallelFor(0, table_.rows(), [&](int i) {
        for (int j = 0; j < table_.columns(); ++j) {
            const Vector2 p = table_.place(i, j);
            table_(i, j) = {toLine(p, closed).first * (inside(p, outline) ? -1.f : 1.f)};
        }
    });
}

std::vector<Standing> threepp::fauna::eagle::standing(const Loft& perched, const Loft& flying, const Tint& tint, const CoatPlan& plan, const Bare& bare, std::uint64_t seed) {
    struct One {
        float s, angle, length, width, lift, yaw, tone, roll, sink;
        Feather kind;
    };
    std::vector<One> all;
    const auto& k = perched.keys();
    Dice dice(seed);
    const auto fromEye = [](const Vector3& p) { return (Vector3(std::abs(p.x), p.y, p.z) - kEye).length(); };
    int row = 0;
    for (float s = 0.004f; s < perched.length() - 0.003f; ++row) {
        const Coat coat = plan(s);
        const int n = std::max(static_cast<int>(perched.girth(s) * kMetre / coat.across), 10);
        for (int i = 0; i < n; ++i) {
            One f{};
            f.angle = (static_cast<float>(i) + (row % 2 ? 0.5f : 0.f) + dice.in(-0.22f, 0.22f)) * 2.f * PI / static_cast<float>(n);
            f.s = s + dice.in(-0.3f, 0.3f) * coat.down / kMetre;
            const float up = std::sin(f.angle), pick = dice.one();
            if (s < k[3]) f.kind = Feather::Hackle;
            else if (s < k[6] - 0.02f) f.kind = pick < 0.82f ? Feather::Hackle : Feather::ContourDark;
            else if (s > k[9]) f.kind = pick < 0.5f ? Feather::Fluff : Feather::Contour;
            else f.kind = pick < 0.62f ? Feather::Contour : Feather::ContourDark;
            float shaggy = 1.f;
            if (s > k[4] - 0.025f && s < k[5] + 0.01f && up > 0.2f) shaggy = 1.7f;// the loose hackles of the nape
            if (s > k[5] && up > 0.35f && dice.chance(0.3f)) shaggy = 1.8f;
            // Throat and foreneck lie flat, easing in from the chin.
            shaggy *= 1.f - 0.68f * ramp(0.2f, -0.5f, up) * ramp(k[2], k[3], s) * ramp(k[7], k[5], s);
            f.tone = 1.f + dice.in(-0.2f, 0.2f);
            if (s > k[5] && s < k[9] && dice.chance(0.075f)) f.tone = dice.in(1.5f, 2.2f);// bleached ones, which mottle the adult
            f.length = coat.length / kMetre * dice.in(0.82f, 1.2f), f.width = coat.width / kMetre * dice.in(0.85f, 1.15f);
            f.lift = coat.lift * shaggy * dice.in(0.5f, 1.6f);
            f.yaw = dice.normal(0.10f), f.roll = dice.normal(0.11f), f.sink = dice.in(0.0006f, 0.0017f);

            // One in three or so: the coat under them is painted with all the rest.
            const Vector3 q = perched.onShape(f.s, f.angle);
            const float share = between(q.z, {-560.f, -500.f, -440.f, -200.f, -125.f, -68.f, -20.f, 20.f}, {0.7f, 0.6f, 0.36f, 0.34f, 0.42f, 0.42f, 0.34f, 0.26f});
            if (!dice.chance(share) || q.z >= 30.f || bare(q.z, q.y) <= 3.5f || fromEye(q) < 17.5f) continue;
            // Sleek on the head, and nothing reaches over the eye.
            if (q.z > -12.f) f.length = std::min(f.length, 0.009f);
            f.lift *= between(q.z, {-90.f, -45.f}, {1.f, 0.35f});
            f.sink *= between(q.z, {-120.f, -45.f}, {1.f, 0.15f});
            if (fromEye(perched.onShape(f.s + 0.5f * f.length, f.angle)) > 15.f && fromEye(perched.onShape(f.s + f.length, f.angle)) > 15.f) all.push_back(f);
        }
        s += coat.down / kMetre;
    }

    std::vector<Standing> out(all.size());
    std::vector<unsigned char> seen(all.size(), 0);
    ThreadPool::shared().parallelFor(0, static_cast<int>(all.size()), [&](int i) {
        const One& f = all[static_cast<std::size_t>(i)];
        const float there = between(f.s, perched.keys(), flying.keys());
        const Vector3 p = perched.point(f.s, f.angle), q = flying.point(there, f.angle);
        // Under a wing it shrinks away below the skin.
        const bool hiddenPerched = f.s > k[6] && std::abs(p.x) > 0.022f && inside({p.z, p.y}, kUnderWing);
        const bool hiddenFlying = std::abs(q.x) > 0.070f && q.y > -0.005f && q.z > -0.11f && q.z < 0.17f;
        if (hiddenPerched && hiddenFlying) return;
        const Vector3 colour = greyer(saturate(tint.mottled(f.s + 0.5f * f.length, f.angle, p) * (f.tone * (f.kind == Feather::Hackle ? 1.22f : 1.08f))));// (their pictures darken toward the root)
        const auto lay = [&](const Loft& loft, float from, bool hidden) {
            const float length = hidden ? 0.3f * f.length : f.length, lift = hidden ? 0.f : f.lift, sink = hidden ? -0.006f : f.sink;
            const Vector3 r = loft.radii(std::clamp(from, 0.f, loft.length()));
            const float around = 3.f / (r.x + r.y + r.z);
            std::vector<Vector3> spine, facing;
            std::vector<float> half;
            for (int row_ = 0; row_ < 4; ++row_) {
                const float u = static_cast<float>(row_) / 3.f, s = from + u * length * std::cos(f.yaw), a = f.angle + u * length * std::sin(f.yaw) * around;
                facing.push_back(loft.normal(s, a));
                spine.push_back(loft.point(s, a) + facing.back() * (sink + lift * length * std::pow(u, 1.5f)));
                half.push_back(0.5f * f.width * (0.65f + 0.35f * ramp(0.f, 0.35f, u)));
            }
            return card(spine, facing, half, f.kind, colour, {.camber = 0.22f, .columns = 3, .roll = f.roll});
        };
        out[static_cast<std::size_t>(i)] = {lay(flying, there, hiddenFlying), lay(perched, f.s, hiddenPerched)};
        seen[static_cast<std::size_t>(i)] = 1;
    });
    std::vector<Standing> kept;
    for (std::size_t i = 0; i < out.size(); ++i)
        if (seen[i]) kept.push_back(std::move(out[i]));
    return kept;
}

std::vector<Sheet> threepp::fauna::eagle::bristles(const Loft& perched, const Bare& bare, std::uint64_t seed) {
    Dice dice(seed);
    std::vector<Sheet> out;
    const auto& head = perched.headFrame();
    const Vector3 down = head.up * -1.f, back = head.ahead * -1.f;
    // The eaves over the eye: short feathers off the edge of the brow, which shade it.
    std::vector<float> browZ, browX, browY;
    for (const auto& b : kBrow) browZ.push_back(b.z), browX.push_back(b.x), browY.push_back(b.y);
    for (const float sx : {1.f, -1.f}) {
        const Vector3 side = head.side * sx;
        for (int i = 0; i < 30; ++i) {
            const float z = mix(-10.5f, 13.5f, static_cast<float>(i) / 29.f);
            const Vector3 root = perched.fromHead(Vector3(sx * (between(z, browZ, browX) + 2.2f), between(z, browZ, browY) + dice.in(-0.2f, 1.6f), z + 3.f) * (1.f / kMetre));
            const Vector3 way = unit(back + down * dice.in(0.12f, 0.34f) + side * dice.in(-0.05f, 0.12f)), up = unit(side * 0.75f - down);
            const float length = dice.in(0.0065f, 0.0095f), half = dice.in(0.0011f, 0.0016f), tone = dice.in(0.70f, 1.1f);
            std::vector<Vector3> spine;
            for (int k = 0; k < 4; ++k) spine.push_back(root + way * (length * static_cast<float>(k) / 3.f));
            out.push_back(card(spine, std::vector<Vector3>(4, up), std::vector<float>(4, half), Feather::Hackle, rgb(176, 158, 130) * tone, {.camber = 0.15f, .columns = 3}));
        }
    }
    for (int i = 0; i < 60000; ++i) {
        const float s = perched.eyes() - dice.in(-0.030f, 0.0425f), angle = dice.in(0.f, 2.f * PI), pick = dice.one();
        const Vector3 q = perched.onShape(s, angle);
        const float x = std::abs(q.x), edge = bare(q.z, q.y), eye = (Vector3(x, q.y, q.z) - kEye).length();
        const bool fringe = edge > 0.5f && edge < 3.2f && eye > 20.f && pick < 0.10f;
        const bool brow = q.y > 8.6f && q.y < 17.f && q.z > -14.f && q.z < 20.f && x > 13.f && pick > 0.88f;
        const bool beard = q.y < -17.f && q.z > -20.f && q.z < 27.f && edge > 1.5f && pick > 0.2f && pick < 0.235f;
        if (!fringe && !brow && !beard) continue;
        const Vector3 at = perched.point(s, angle), n = perched.normal(s, angle);
        float length, half, lift;
        Vector3 way, tone;
        if (fringe) length = dice.in(0.0035f, 0.0065f), half = dice.in(0.0004f, 0.0007f), lift = 0.16f, way = back + down * dice.in(-0.3f, 0.6f), tone = rgb(216, 206, 182);
        else if (brow) length = dice.in(0.006f, 0.010f), half = dice.in(0.0009f, 0.0014f), lift = 0.12f, way = back + down * dice.in(0.05f, 0.30f), tone = rgb(186, 168, 138);
        else length = dice.in(0.009f, 0.017f), half = dice.in(0.0009f, 0.0015f), lift = 0.22f, way = back * 0.8f + down * dice.in(0.3f, 0.8f), tone = rgb(206, 192, 164);
        way += Vector3(dice.normal(0.10f), dice.normal(0.10f), dice.normal(0.10f));
        way = unit(way - n * way.dot(n) + n * (dice.in(0.3f, 1.2f) * lift));
        std::vector<Vector3> spine;
        for (int k = 0; k < 4; ++k) {
            const float u = static_cast<float>(k) / 3.f;
            spine.push_back(at - n * 0.0003f + way * (length * u) + down * (0.10f * length * u * u));
        }
        out.push_back(card(spine, std::vector<Vector3>(4, n), std::vector<float>(4, half), Feather::Hackle, tone * dice.in(0.70f, 1.12f), {.camber = 0.12f, .columns = 3}));
    }
    return out;
}
