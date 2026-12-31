#include "Wings.hpp"

#include <limits>

using namespace threepp;
using namespace threepp::fauna::eagle;

namespace {

    using Places = std::vector<Vector2>;
    using Height = float (*)(float x, float z);

    // Straight from one place to the next, 0 at the first and 1 at the last.
    Vector2 along(const Places& line, float a) {
        const auto d = distances(line);
        const float at = a * d.back();
        for (std::size_t i = 1; i < line.size(); ++i)
            if (at <= d[i] || i + 1 == line.size()) return line[i - 1] + (line[i] - line[i - 1]) * saturate((at - d[i - 1]) / (d[i] - d[i - 1]));
        return line.back();
    }

    struct Blade {
        Feather kind = Feather::Covert;
        float width = 0.03f, off = 0.f;
        float sag = 0.f, rise = 0.f, droop = 0.f, roll = -0.07f, camber = 0.22f;
        int rows = 11;
        float face = 1.f;// -1 beneath the wing
        Tract tract = Tract::None;
    };

    // One feather from `base` to `tip`, (x, z), hugging the surface.
    Sheet blade(Dice& dice, float side, const Vector2& base, const Vector2& tip, const Vector3& colour, Height surface, const Blade& b) {
        const Vector2 d = tip - base;
        std::vector<Vector3> spine, facing;
        std::vector<float> half;
        const float wide = 0.5f * b.width * dice.in(0.92f, 1.08f);
        for (int i = 0; i < b.rows; ++i) {
            const float u = static_cast<float>(i) / static_cast<float>(b.rows - 1), bow = b.sag * std::sin(PI * u);
            const float x = base.x + d.x * u - d.y * bow, z = base.y + d.y * u + d.x * bow - b.droop * u * u;
            spine.emplace_back(x * side, surface(x, z) + b.off + b.rise * u * u, z);
            constexpr float e = 0.004f;
            const float gx = (surface(x + e, z) - surface(x - e, z)) / (2.f * e), gz = (surface(x, z + e) - surface(x, z - e)) / (2.f * e);
            facing.push_back(unit({-0.6f * gx * side, 1.f, -0.6f * gz}) * b.face);
            half.push_back(wide * (0.72f + 0.28f * ramp(0.f, 0.3f, u)));
        }
        Sheet s = card(spine, facing, half, b.kind, colour, {.camber = b.camber, .roll = b.roll * side * b.face + dice.normal(0.035f)});
        s.tract = b.tract;
        return s;
    }

    struct RowOptions {
        float spread = 0.18f, pale = 0.f, jitter = 0.25f;
    };
    void row(std::vector<Sheet>& to, Dice& dice, float side, const Places& base, const Places& tip, int n, const Vector3& colour, Height surface, Blade b, const RowOptions& o) {
        const float off = b.off;
        for (int i = 0; i < n; ++i) {
            const float a = saturate((static_cast<float>(i) + dice.in(-o.jitter, o.jitter)) / static_cast<float>(std::max(n - 1, 1)));
            const Vector2 from = along(base, a) + Vector2(dice.normal(0.0022f), dice.normal(0.0022f)), end = along(tip, a) + Vector2(dice.normal(0.004f), dice.normal(0.004f));
            const float tone = 1.f + dice.in(-o.spread, o.spread) + (dice.chance(o.pale) ? dice.in(0.35f, 0.9f) : 0.f);
            b.off = off + dice.in(-0.0006f, 0.0006f);
            to.push_back(blade(dice, side, from, end, colour * tone, surface, b));
        }
    }

    // From the innermost: the way it points from straight back to outward (degrees), length, width, upturn, and how much it gives.
    struct Primary {
        float turn, length, width, rise, flex;
    };
    constexpr std::array<Primary, 10> kPrimaries{{{9.f, 0.250f, 0.060f, 0.000f, 0.f}, {15.f, 0.268f, 0.060f, 0.000f, 0.f}, {23.f, 0.300f, 0.058f, 0.004f, 0.f}, {32.f, 0.355f, 0.056f, 0.012f, 0.2f}, {42.f, 0.425f, 0.053f, 0.026f, 0.5f}, {53.f, 0.475f, 0.050f, 0.042f, 0.8f}, {63.f, 0.495f, 0.048f, 0.058f, 1.f}, {73.f, 0.472f, 0.046f, 0.068f, 1.f}, {82.f, 0.412f, 0.043f, 0.070f, 1.f}, {91.f, 0.310f, 0.038f, 0.062f, 1.f}}};

    float even(int i, int n) { return static_cast<float>(i) / static_cast<float>(n - 1); }

}// namespace

float threepp::fauna::eagle::flexOf(int primary) { return kPrimaries[static_cast<std::size_t>(primary)].flex; }

SpreadWing threepp::fauna::eagle::spreadWing(float side, std::uint64_t seed) {
    using wing::camber;
    using wing::lead;
    using wing::top;
    Dice dice(seed);
    SpreadWing out;
    auto& to = out.feathers;
    const auto toward = [](float turn, float length) { return Vector2(std::sin(turn), -std::cos(turn)) * length; };

    // Secondaries and tertials: the broad rear of the wing.
    for (const auto& [off, in, n] : {std::tuple{0.f, 0.f, 15}, std::tuple{0.0022f, 0.007f, 14}})
        row(to, dice, side, {{0.500f - in, 0.088f}, {0.400f, 0.048f}, {0.292f - in, 0.024f}}, {{0.548f - in, -0.178f}, {0.432f, -0.230f}, {0.312f - in, -0.250f}}, n, rgb(53, 42, 35), camber,
            {.kind = Feather::Secondary, .width = 0.052f, .off = off, .tract = Tract::Secondaries}, {.spread = 0.14f});
    row(to, dice, side, {{0.288f, 0.026f}, {0.200f, 0.028f}, {0.112f, 0.068f}}, {{0.286f, -0.250f}, {0.172f, -0.236f}, {0.072f, -0.170f}}, 9, rgb(82, 63, 47), camber,
        {.kind = Feather::Secondary, .width = 0.060f, .off = 0.0052f, .tract = Tract::Tertials}, {.spread = 0.2f});
    // Coverts over the arm, finer toward its front.
    for (const auto& [off, in] : {std::pair{0.0030f, 0.f}, std::pair{0.0048f, 0.008f}})
        row(to, dice, side, {{0.508f - in, 0.112f}, {0.400f, 0.086f}, {0.290f, 0.062f}, {0.105f - in, 0.100f}}, {{0.528f - in, -0.025f}, {0.418f, -0.062f}, {0.300f, -0.082f}, {0.105f - in, -0.040f}}, 22, rgb(108, 83, 61), top,
            {.width = 0.032f, .off = off, .tract = Tract::Greater}, {.spread = 0.32f, .pale = 0.14f, .jitter = 0.5f});
    for (const auto& [off, in] : {std::pair{0.0075f, 0.f}, std::pair{0.0092f, 0.007f}})
        row(to, dice, side, {{0.505f - in, 0.138f}, {0.400f, 0.112f}, {0.290f, 0.100f}, {0.098f - in, 0.132f}}, {{0.515f - in, 0.040f}, {0.408f, 0.012f}, {0.294f, 0.002f}, {0.096f - in, 0.032f}}, 24, rgb(128, 101, 75), top,
            {.width = 0.028f, .off = off, .tract = Tract::Median}, {.spread = 0.40f, .pale = 0.18f, .jitter = 0.6f});
    for (int k = 0; k < 3; ++k) {
        Places base, tip;
        for (int i = 0; i < 12; ++i) {
            const float x = mix(0.085f, 0.515f, even(i, 12)), z = lead(x) - 0.010f - static_cast<float>(2 - k) * 0.021f;
            base.emplace_back(x, z), tip.emplace_back(x + 0.006f, z - 0.060f + static_cast<float>(k) * 0.006f);
        }
        row(to, dice, side, base, tip, 30, rgb(124, 98, 74), top, {.width = 0.021f, .off = std::array{0.0115f, 0.0132f, 0.0148f}[static_cast<std::size_t>(k)], .tract = Tract::Lesser}, {.spread = 0.42f, .pale = 0.16f, .jitter = 0.7f});
    }
    {
        Places base, tip;
        for (int i = 0; i < 20; ++i) {
            const float x = mix(0.055f, 0.715f, even(i, 20)), z = lead(x) - 0.004f;
            base.emplace_back(x, z), tip.emplace_back(x + 0.008f, z - 0.034f);
        }
        row(to, dice, side, base, tip, 78, rgb(104, 82, 62), top, {.kind = Feather::Contour, .width = 0.013f, .off = 0.0135f, .tract = Tract::Leading}, {.spread = 0.22f});
    }
    // The hand: its coverts, large and small, and the thumb's three feathers.
    for (int i = 0; i < 13; ++i) {
        const float a = even(i, 13), x = 0.500f + 0.195f * a, turn = radians(10.f + 78.f * a + dice.in(-3.f, 3.f));
        const Vector2 base(x, lead(x) - 0.040f);
        const Vector3 colour = rgb(58, 46, 38) * dice.in(0.8f, 1.2f);
        to.push_back(blade(dice, side, base, base + toward(turn, 0.150f - 0.045f * a), colour, top, {.kind = Feather::Secondary, .width = 0.030f, .off = 0.0045f - 0.0001f * static_cast<float>(i), .tract = Tract::Hand}));
    }
    for (int i = 0; i < 26; ++i) {
        const float a = even(i, 26), x = 0.505f + 0.200f * a, turn = radians(14.f + 74.f * a + dice.in(-6.f, 6.f));
        const Vector2 base(x, lead(x) - 0.012f - dice.in(0.f, 0.012f));
        const Vector3 colour = rgb(100, 78, 58) * dice.in(0.75f, 1.35f);
        to.push_back(blade(dice, side, base, base + toward(turn, 0.062f), colour, top, {.width = 0.022f, .off = 0.0095f, .tract = Tract::Hand}));
    }
    for (const auto& [length, turn, off] : {std::tuple{0.105f, 76.f, 0.0145f}, std::tuple{0.082f, 68.f, 0.0160f}, std::tuple{0.062f, 58.f, 0.0172f}}) {
        const Vector2 base(0.498f, lead(0.498f) - 0.006f);
        to.push_back(blade(dice, side, base, base + toward(radians(turn), length), rgb(58, 45, 36), top, {.kind = Feather::Secondary, .width = 0.022f, .off = off, .tract = Tract::Hand}));
    }
    // Underneath.
    struct Lower {
        float back, length;
        int n;
        float off, width;
        Vector3 colour;
    };
    for (const auto& l : {Lower{0.070f, 0.115f, 22, -0.0030f, 0.036f, rgb(92, 70, 52)}, Lower{0.045f, 0.082f, 26, -0.0052f, 0.030f, rgb(118, 90, 64)}, Lower{0.012f, 0.058f, 34, -0.0072f, 0.022f, rgb(136, 106, 76)}}) {
        Places base, tip;
        for (int i = 0; i < 14; ++i) {
            const float x = mix(0.080f, 0.665f, even(i, 14)), z = lead(x) - l.back;
            base.emplace_back(x, z), tip.emplace_back(x + 0.012f + 0.05f * ramp(0.45f, 0.66f, x), z - l.length);
        }
        row(to, dice, side, base, tip, l.n, l.colour, wing::under, {.width = l.width, .off = l.off, .face = -1.f, .tract = Tract::Under}, {.spread = 0.28f});
    }
    // Scapulars bridge back and wing and run into the mantle.
    struct Bridge {
        float off, from, to;
        int n;
        Vector3 colour;
    };
    for (const auto& s : {Bridge{0.0150f, 0.075f, 0.150f, 26, rgb(106, 83, 62)}, Bridge{0.0185f, 0.052f, 0.112f, 24, rgb(96, 75, 57)}, Bridge{0.0215f, 0.032f, 0.078f, 20, rgb(92, 72, 55)}})
        row(to, dice, side, {{s.from - 0.020f, 0.185f}, {s.from + 0.010f, 0.095f}, {s.from, -0.020f}}, {{s.to - 0.030f, 0.105f}, {s.to + 0.006f, 0.f}, {s.to - 0.045f, -0.125f}}, s.n, s.colour, top,
            {.width = 0.026f, .off = s.off, .tract = Tract::Scapulars}, {.spread = 0.28f, .pale = 0.10f, .jitter = 0.6f});

    for (int i = 0; i < 10; ++i) {
        const Primary& p = kPrimaries[static_cast<std::size_t>(i)];
        const float a = even(i, 10);
        const Vector2 base(0.502f + 0.188f * a, 0.100f - 0.012f * a);
        const Vector3 colour = rgb(41, 34, 32) * dice.in(0.85f, 1.2f);
        out.primaries.push_back(blade(dice, side, base, base + toward(radians(p.turn), p.length), colour, camber,
                                      {.kind = Feather::Primary, .width = 1.32f * p.width, .off = -0.0010f - 0.0007f * static_cast<float>(i), .sag = -0.02f, .rise = p.rise, .droop = 0.016f * p.flex, .roll = -0.10f, .camber = 0.26f, .rows = 18, .tract = Tract::Primaries}));
        out.primaries.back().number = i;
    }
    for (auto* sheets : {&out.feathers, &out.primaries})
        for (auto& s : *sheets) s.greyer(0.24f);
    return out;
}

// -------------------------------------------------------------------- folded

namespace {
    constexpr float kZ0 = -0.52f, kZ1 = 0.28f, kY0 = -0.14f, kY1 = 0.52f, kCell = 0.003f;
}

Flank::Flank(const Loft& perched): table_(kZ0, kY0, kCell, kCell, static_cast<int>((kZ1 - kZ0) / kCell) + 1, static_cast<int>((kY1 - kY0) / kCell) + 1) {
    const int nz = table_.rows(), ny = table_.columns();
    const auto index = [&](int z, int y) { return static_cast<std::size_t>(z) * static_cast<std::size_t>(ny) + static_cast<std::size_t>(y); };
    std::vector<float> out(index(nz, 0), 0.f);
    for (int i = 0; i < 520; ++i) {
        const float s = mix(perched.keys()[4] - 0.02f, perched.length(), even(i, 520));
        for (int j = 0; j < 420; ++j) {
            const Vector3 p = perched.point(s, PI * (even(j, 420) - 0.5f));
            float& h = out[index(std::clamp(static_cast<int>((p.z - kZ0) / kCell), 0, nz - 1), std::clamp(static_cast<int>((p.y - kY0) / kCell), 0, ny - 1))];
            h = std::max(h, p.x);
        }
    }
    auto wide = out;
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
            for (int a = std::max(z - 1, 0); a <= std::min(z + 1, nz - 1); ++a)
                for (int b = std::max(y - 1, 0); b <= std::min(y + 1, ny - 1); ++b) wide[index(z, y)] = std::max(wide[index(z, y)], out[index(a, b)]);
    // Outside the outline the nearest edge goes on, and then it is all rounded off.
    std::vector<int> nearest(wide.size(), -1);// along y in the same column of z
    for (int z = 0; z < nz; ++z) {
        for (int y = 0, last = -1; y < ny; ++y) {
            if (wide[index(z, y)] > 0.f) last = y;
            nearest[index(z, y)] = last;
        }
        for (int y = ny - 1, last = -1; y >= 0; --y) {
            if (wide[index(z, y)] > 0.f) last = y;
            int& n = nearest[index(z, y)];
            if (last >= 0 && (n < 0 || last - y < y - n)) n = last;
        }
    }
    std::vector<std::vector<float>> filled(static_cast<std::size_t>(nz), std::vector<float>(static_cast<std::size_t>(ny)));
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            int best = std::numeric_limits<int>::max();
            for (int a = 0; a < nz; ++a) {
                const int n = nearest[index(a, y)];
                if (n < 0) continue;
                const int d = (a - z) * (a - z) + (n - y) * (n - y);
                if (d < best) best = d, filled[static_cast<std::size_t>(z)][static_cast<std::size_t>(y)] = wide[index(a, n)];
            }
        }
    }
    for (auto& line : filled) line = blurred(line, 4.f);
    for (int y = 0; y < ny; ++y) {
        std::vector<float> line;
        for (const auto& l : filled) line.push_back(l[static_cast<std::size_t>(y)]);
        line = blurred(line, 4.f);
        for (int z = 0; z < nz; ++z) table_(z, y)[0] = std::max(line[static_cast<std::size_t>(z)] + 0.0025f, 0.006f);
    }
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            const int a = std::max(z - 1, 0), b = std::min(z + 1, nz - 1), c = std::max(y - 1, 0), d = std::min(y + 1, ny - 1);
            table_(z, y)[1] = (table_(b, y)[0] - table_(a, y)[0]) / (kCell * static_cast<float>(b - a));
            table_(z, y)[2] = (table_(z, d)[0] - table_(z, c)[0]) / (kCell * static_cast<float>(d - c));
        }
    }
}

Flank::Spot Flank::place(const Vector2& q, float off, float side, bool tuck) const {
    if (tuck) off *= 1.f - 0.72f * ramp(0.040f, 0.118f, q.x);
    const auto t = table_.look(q.x, q.y);
    return {{(t[0] + off) * side, q.y, q.x}, unit({side, -0.8f * t[2], -0.8f * t[1]})};
}

std::vector<Sheet> threepp::fauna::eagle::foldedWing(const Flank& flank, float side, std::uint64_t seed) {
    Dice dice(seed + 100);
    std::vector<Sheet> out;

    struct Fold {
        Feather kind = Feather::Covert;
        float width, off;
        Vector3 colour;
        float sag = 0.f, jitter = 0.28f, lift = 0.0015f, spread = 0.16f, pale = 0.f, roll = 0.09f;
        bool tuck = true;
        Tract tract = Tract::None;
        int number = 0;
    };
    // Feathers from the line `from` to the line `to`, (z, y).
    const auto lay = [&](const Places& from, const Places& to, int n, const Fold& f) {
        const Way2 base(from), tip(to);
        for (int i = 0; i < n; ++i) {
            const float a = saturate((static_cast<float>(i) + dice.in(-f.jitter, f.jitter)) / static_cast<float>(std::max(n - 1, 1)));
            const Vector2 b = base.at(a) + Vector2(dice.normal(0.0032f), dice.normal(0.0032f));
            Vector2 t = tip.at(a) + Vector2(dice.normal(0.0045f), dice.normal(0.0045f));
            const Vector2 d = t - b;
            t = t + d * dice.in(-0.05f, 0.05f);
            const Vector2 middle = (b + t) * 0.5f + Vector2(-d.y, d.x) * (f.sag + dice.in(-0.025f, 0.025f));
            const float off = f.off + dice.in(-0.0006f, 0.0006f), wide = 0.5f * f.width * dice.in(0.9f, 1.1f);
            const float tone = 1.f + dice.in(-f.spread, f.spread) + (dice.chance(f.pale) ? dice.in(0.4f, 1.f) : 0.f);
            std::vector<Vector3> spine, facing;
            std::vector<float> half;
            for (int k = 0; k < 10; ++k) {
                const float u = even(k, 10);
                const auto spot = flank.place(b * ((1.f - u) * (1.f - u)) + middle * (2.f * (1.f - u) * u) + t * (u * u), off + f.lift * u, side, f.tuck);
                spine.push_back(spot.at), facing.push_back(spot.facing), half.push_back(wide * (0.7f + 0.3f * ramp(0.f, 0.3f, u)));
            }
            out.push_back(card(spine, facing, half, f.kind, f.colour * tone, {.camber = 0.22f, .roll = f.roll * side + dice.normal(0.05f)}));
            out.back().tract = f.tract, out.back().number = f.number;
        }
    };

    {
        // A dark sheet under the feathers, so that no gap shows the body or the sky.
        const Way2 top(Places{{0.112f, 0.258f}, {0.066f, 0.322f}, {-0.02f, 0.312f}, {-0.11f, 0.228f}, {-0.19f, 0.135f}, {-0.27f, 0.048f}}), bottom(Places{{0.100f, 0.218f}, {0.042f, 0.150f}, {-0.060f, 0.098f}, {-0.130f, 0.072f}, {-0.200f, 0.058f}, {-0.270f, 0.038f}});
        std::vector<Vector3> at, facing;
        for (int i = 0; i < 40; ++i) {
            for (int j = 0; j < 18; ++j) {
                const float w = even(j, 18);
                const auto spot = flank.place(top.at(even(i, 40)) * (1.f - w) + bottom.at(even(i, 40)) * w, 0.004f, side);
                at.push_back(spot.at), facing.push_back(spot.facing);
            }
        }
        std::vector<Vector2> uv(at.size(), middleOf(Feather::Contour));
        out.push_back(sheetOf(40, 18, std::move(at), std::move(uv), facing, rgb(66, 49, 37)));
        out.back().tract = Tract::Sheet;
    }
    // Primaries: the long black blades that cross over the tail, their tips stepped apart.
    constexpr std::array<std::array<float, 5>, 10> kBlades{{{-0.010f, 0.158f, -0.250f, 0.052f, 0.0050f}, {-0.022f, 0.166f, -0.285f, 0.016f, 0.0056f}, {-0.036f, 0.174f, -0.300f, 0.038f, 0.0062f}, {-0.050f, 0.182f, -0.336f, -0.002f, 0.0068f}, {-0.062f, 0.188f, -0.352f, 0.022f, 0.0074f}, {-0.076f, 0.190f, -0.384f, -0.020f, 0.0080f}, {-0.090f, 0.190f, -0.396f, 0.006f, 0.0086f}, {-0.104f, 0.188f, -0.418f, -0.034f, 0.0092f}, {-0.060f, 0.205f, -0.330f, 0.050f, 0.0100f}, {-0.100f, 0.186f, -0.372f, 0.016f, 0.0106f}}};
    for (std::size_t k = 0; k < kBlades.size(); ++k) {
        const auto& b = kBlades[k];
        lay({{b[0], b[1]}, {b[0] - 0.001f, b[1]}}, {{b[2], b[3]}, {b[2] - 0.001f, b[3]}}, 1,
            {.kind = Feather::Primary, .width = 0.030f, .off = b[4], .colour = rgb(43, 35, 32), .sag = 0.035f, .jitter = 0.f, .lift = -0.0008f, .spread = 0.30f, .roll = 0.20f, .tract = Tract::Primaries, .number = static_cast<int>(k)});
    }
    // Secondaries, two layers one between the other, and the tertials.
    for (const auto& [off, in] : {std::pair{0.0105f, 0.f}, std::pair{0.0125f, 0.008f}})
        lay({{0.062f - in, 0.212f}, {-0.020f, 0.250f}, {-0.110f - in, 0.240f}}, {{-0.030f - in, 0.086f}, {-0.135f, 0.060f}, {-0.245f - in, 0.070f}}, 12, {.kind = Feather::Secondary, .width = 0.044f, .off = off, .colour = rgb(53, 42, 35), .sag = -0.04f, .tract = Tract::Secondaries});
    lay({{-0.060f, 0.280f}, {-0.095f, 0.258f}, {-0.130f, 0.222f}}, {{-0.225f, 0.112f}, {-0.275f, 0.082f}, {-0.320f, 0.048f}}, 6, {.kind = Feather::Secondary, .width = 0.052f, .off = 0.0178f, .colour = rgb(84, 65, 49), .sag = -0.03f, .spread = 0.2f, .tract = Tract::Tertials});
    // The front of the wing, below the bend.
    for (const auto& [off, in] : {std::pair{0.0140f, 0.f}, std::pair{0.0162f, 0.010f}})
        lay({{0.098f - in, 0.236f}, {0.058f, 0.222f}, {0.012f - in, 0.200f}}, {{0.048f - in, 0.140f}, {-0.010f, 0.115f}, {-0.070f - in, 0.104f}}, 11, {.width = 0.030f, .off = off, .colour = rgb(98, 75, 54), .spread = 0.25f, .tract = Tract::Greater});
    for (const auto& [off, in] : {std::pair{0.0175f, 0.f}, std::pair{0.0195f, 0.009f}})
        lay({{0.085f - in, 0.232f}, {0.f, 0.282f}, {-0.100f - in, 0.265f}}, {{0.018f - in, 0.122f}, {-0.080f, 0.110f}, {-0.190f - in, 0.142f}}, 15, {.width = 0.029f, .off = off, .colour = rgb(108, 83, 61), .sag = -0.05f, .lift = 0.0030f, .spread = 0.28f, .pale = 0.12f, .tract = Tract::Greater});
    for (const auto& [off, in] : {std::pair{0.0210f, 0.f}, std::pair{0.0228f, 0.007f}})
        lay({{0.106f - in, 0.258f}, {0.040f, 0.310f}, {-0.065f - in, 0.300f}}, {{0.050f - in, 0.165f}, {-0.040f, 0.178f}, {-0.145f - in, 0.192f}}, 17, {.width = 0.025f, .off = off, .colour = rgb(136, 107, 79), .sag = -0.05f, .lift = 0.0030f, .spread = 0.34f, .pale = 0.20f, .tract = Tract::Median});
    for (const auto& [off, in] : {std::pair{0.0238f, 0.f}, std::pair{0.0252f, 0.006f}}) {
        lay({{0.114f - in, 0.266f}, {0.062f, 0.325f}, {-0.042f - in, 0.325f}}, {{0.072f - in, 0.204f}, {0.f, 0.232f}, {-0.102f - in, 0.250f}}, 20, {.width = 0.020f, .off = off, .colour = rgb(132, 104, 78), .sag = -0.04f, .lift = 0.0028f, .spread = 0.38f, .pale = 0.18f, .tract = Tract::Lesser});
        lay({{0.119f - in, 0.268f}, {0.078f, 0.322f}, {-in, 0.342f}}, {{0.090f - in, 0.230f}, {0.036f, 0.275f}, {-0.052f - in, 0.288f}}, 21, {.width = 0.016f, .off = off + 0.0012f, .colour = rgb(126, 100, 76), .lift = 0.0025f, .spread = 0.38f, .pale = 0.15f, .tract = Tract::Lesser});
    }
    lay({{0.116f, 0.250f}, {0.118f, 0.283f}, {0.093f, 0.322f}, {0.052f, 0.344f}, {-0.002f, 0.346f}}, {{0.092f, 0.222f}, {0.088f, 0.252f}, {0.062f, 0.292f}, {0.020f, 0.316f}, {-0.034f, 0.318f}}, 30, {.kind = Feather::Contour, .width = 0.012f, .off = 0.0272f, .colour = rgb(104, 82, 62), .spread = 0.22f, .tract = Tract::Leading});
    // Scapulars lie over the shoulder.
    lay({{0.070f, 0.350f}, {0.f, 0.346f}, {-0.080f, 0.292f}}, {{-0.012f, 0.288f}, {-0.092f, 0.262f}, {-0.172f, 0.196f}}, 11, {.width = 0.036f, .off = 0.0262f, .colour = rgb(124, 100, 77), .lift = 0.0050f, .spread = 0.30f, .pale = 0.18f, .tract = Tract::Scapulars});
    lay({{0.040f, 0.356f}, {-0.030f, 0.332f}, {-0.110f, 0.258f}}, {{-0.060f, 0.280f}, {-0.132f, 0.240f}, {-0.205f, 0.168f}}, 10, {.width = 0.030f, .off = 0.0292f, .colour = rgb(116, 93, 72), .lift = 0.0060f, .spread = 0.30f, .pale = 0.16f, .tract = Tract::Scapulars});
    lay({{0.085f, 0.340f}, {0.030f, 0.362f}, {-0.050f, 0.322f}}, {{0.030f, 0.305f}, {-0.040f, 0.305f}, {-0.118f, 0.255f}}, 16, {.kind = Feather::Contour, .width = 0.020f, .off = 0.0300f, .colour = rgb(128, 103, 79), .spread = 0.2f, .pale = 0.12f, .tract = Tract::Scapulars});
    // Feathers of breast and flank lap over the lower edge.
    lay({{0.122f, 0.230f}, {0.085f, 0.165f}, {0.f, 0.108f}}, {{0.082f, 0.152f}, {0.030f, 0.098f}, {-0.072f, 0.062f}}, 20, {.kind = Feather::Contour, .width = 0.026f, .off = 0.0205f, .colour = rgb(88, 66, 47), .spread = 0.25f, .pale = 0.05f, .tract = Tract::Flank});
    lay({{0.100f, 0.172f}, {0.050f, 0.115f}, {-0.045f, 0.092f}}, {{0.040f, 0.104f}, {-0.020f, 0.068f}, {-0.125f, 0.050f}}, 18, {.kind = Feather::ContourDark, .width = 0.030f, .off = 0.0165f, .colour = rgb(68, 49, 35), .spread = 0.22f, .tract = Tract::Flank});
    lay({{0.126f, 0.272f}, {0.119f, 0.215f}, {0.076f, 0.130f}}, {{0.080f, 0.222f}, {0.064f, 0.152f}, {0.018f, 0.088f}}, 22, {.kind = Feather::ContourDark, .width = 0.020f, .off = 0.0035f, .colour = rgb(124, 97, 70), .spread = 0.25f, .tuck = false, .tract = Tract::Flank});
    for (auto& s : out) s.greyer(0.24f);
    return out;
}

// -------------------------------------------------------------------- tails

namespace {

    // A straight feather that drops a little toward its tip.
    Sheet straight(const Vector3& base, const Vector3& way, float length, const Vector3& facing, const Vector3& drop, float power, float half, Feather kind, const Vector3& colour, const CardShape& shape) {
        std::vector<Vector3> spine;
        for (int i = 0; i < 14; ++i) {
            const float u = even(i, 14);
            spine.push_back(base + way * (u * length) - drop * std::pow(u, power));
        }
        return card(spine, std::vector<Vector3>(14, facing), std::vector<float>(14, half), kind, colour, shape);
    }

}// namespace

TailFeathers threepp::fauna::eagle::fannedTail(std::uint64_t seed) {
    Dice dice(seed);
    TailFeathers out;
    for (int i = 0; i < 12; ++i) {
        const float t = (static_cast<float>(i) - 5.5f) / 5.5f, yaw = radians(34.f * t + dice.in(-1.2f, 1.2f)), pitch = radians(-3.f);
        const float length = 0.305f - 0.095f * std::pow(std::abs(t), 1.15f) + dice.in(-0.005f, 0.005f);
        const Vector3 way(std::sin(yaw) * std::cos(pitch), std::sin(pitch), -std::cos(yaw) * std::cos(pitch)), up(0.f, std::cos(pitch), std::sin(pitch));
        const Vector3 base = Vector3(0.030f * t, 0.022f - 0.004f * std::abs(t), -0.215f) - up * (0.0016f * std::abs(static_cast<float>(i) - 5.5f));
        out.fan.push_back(straight(base, way, length, up, up * 0.008f, 2.f, 0.030f, Feather::Tail, rgb(240, 235, 221) * dice.in(0.86f, 1.04f), {.camber = 0.14f, .roll = t < 0.f ? 0.09f : -0.09f}));
    }
    for (int i = 0; i < 46; ++i) {
        const float t = dice.in(-1.f, 1.f);
        const Vector3 base(0.050f * t, 0.045f - 0.018f * t * t + dice.in(-0.004f, 0.006f), -0.150f - dice.in(0.f, 0.07f));
        const float length = dice.in(0.070f, 0.115f);
        out.over.push_back(straight(base, unit({0.30f * t, -0.10f, -1.f}), length, unit({0.8f * t, 1.f, -0.1f}), {}, 1.f, 0.015f, Feather::Contour, rgb(92, 72, 54) * dice.in(0.75f, 1.35f), {.camber = 0.22f, .roll = dice.normal(0.08f)}));
    }
    for (int i = 0; i < 70; ++i) {
        const float t = dice.in(-1.f, 1.f);
        const Vector3 base(0.056f * t, -0.030f + 0.022f * t * t + dice.in(-0.006f, 0.008f), -0.110f - dice.in(0.f, 0.10f));
        const Vector3 way = unit({0.22f * t, 0.02f + dice.in(-0.1f, 0.12f), -1.f});
        const float length = dice.in(0.065f, 0.105f);
        const Feather kind = dice.chance(0.5f) ? Feather::ContourDark : Feather::Fluff;
        out.under.push_back(straight(base, way, length, unit({0.9f * t, -1.f, 0.f}), {}, 1.f, 0.015f, kind, rgb(58, 42, 31) * dice.in(0.75f, 1.3f), {.camber = 0.25f, .roll = dice.normal(0.12f)}));
    }
    return out;
}

TailFeathers threepp::fauna::eagle::closedTail(std::uint64_t seed) {
    Dice dice(seed);
    TailFeathers out;
    for (int i = 0; i < 12; ++i) {
        const float t = (static_cast<float>(i) - 5.5f) / 5.5f, side = t < 0.f ? -1.f : 1.f, yaw = radians(14.f * t + dice.in(-1.2f, 1.2f)), pitch = radians(-33.f + dice.in(-1.5f, 1.5f));
        const float length = 0.268f - 0.050f * std::pow(std::abs(t), 1.4f) + dice.in(-0.006f, 0.006f);// a wedge
        const Vector3 way(std::sin(yaw) * std::cos(pitch), std::sin(pitch), -std::cos(yaw) * std::cos(pitch)), up(0.f, std::cos(pitch), std::sin(pitch));
        const Vector3 base(0.024f * t, 0.092f - 0.024f * std::pow(std::abs(t), 1.6f), -0.158f);
        out.fan.push_back(straight(base, way, length, unit(up + Vector3(0.9f * t, 0.f, 0.f)), up * (0.010f + 0.018f * t * t), 1.4f, 0.0275f, Feather::Tail, rgb(240, 235, 221) * dice.in(0.84f, 1.05f), {.camber = 0.30f, .roll = -0.13f * side}));
    }
    for (int i = 0; i < 30; ++i) {
        const float t = dice.in(-1.f, 1.f);
        const Vector3 base(0.040f * t, 0.128f - 0.016f * std::abs(t) + dice.in(-0.008f, 0.008f), -0.125f - dice.in(0.f, 0.03f));
        const float length = dice.in(0.070f, 0.115f);
        out.over.push_back(straight(base, unit({0.16f * t, -0.50f, -0.87f}), length, unit({1.4f * t, 0.75f, -0.35f}), {}, 1.f, 0.015f, Feather::Contour, rgb(64, 49, 36) * dice.in(0.75f, 1.2f), {.camber = 0.2f, .roll = dice.normal(0.08f)}));
    }
    for (int i = 0; i < 80; ++i) {
        const float t = dice.in(-1.f, 1.f);
        const Vector3 base(0.052f * t, 0.078f - 0.010f * std::abs(t) + dice.in(-0.012f, 0.018f), -0.070f - dice.in(0.f, 0.075f));
        const Vector3 way = unit({0.12f * t, -0.34f - dice.in(0.f, 0.25f), -0.92f});
        const float length = dice.in(0.060f, 0.100f);
        const Feather kind = dice.chance(0.5f) ? Feather::ContourDark : Feather::Fluff;
        out.under.push_back(straight(base, way, length, unit({0.9f * t, -0.75f + std::abs(t), 0.35f}), {}, 1.f, 0.014f, kind, rgb(60, 43, 31) * dice.in(0.75f, 1.3f), {.camber = 0.25f, .roll = dice.normal(0.15f)}));
    }
    return out;
}
