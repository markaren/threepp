// EmitterGroups: many glowing surfaces in groups of groups, each of which is one lamp to a point far from it. The walk of
// fast_glow.glsl over them, done here in C++, against the plain sum over the lamps. CPU only.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "threepp/renderers/vulkan/EmitterGroups.hpp"
#include "threepp/renderers/vulkan/EmitterTexture.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <span>
#include <vector>

using namespace threepp::vulkan;

namespace {

    using Vec = std::array<float, 3>;

    float dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

    // A lamp as buildAndUploadEmissiveTris writes it: a flat one that shines the way n, or a shell that does so all round.
    EmitterLamp lampAt(const Vec& at, const Vec& n, float area, float le, float radius, bool shell) {
        const float net = shell ? 0.f : area;
        float faces[6]{}, m[6];
        for (int k = 0; k < 3; ++k) faces[k] = shell ? area / 3.f : area * n[k] * n[k];
        if (!shell) {
            faces[3] = area * n[0] * n[1];
            faces[4] = area * n[0] * n[2];
            faces[5] = area * n[1] * n[2];
        }
        emitterFacing(faces, area, m);
        EmitterLamp l;
        l.record = {at[0], at[1], at[2], radius, net * n[0], net * n[1], net * n[2], 0.f, 7.f, 2.f, area, le * area, le, le, le, le * area};
        l.facing = {at[0], at[1], at[2], radius, 0.5f * net * n[0], 0.5f * net * n[1], 0.5f * net * n[2], 0.f, m[0], m[1], m[2], le, m[3], m[4], m[5], 0.f};
        l.shown  = 0.25f * area;
        return l;
    }

    // The list of fast_glow.glsl and its walk (glowGather), every lamp one point: what a surface at `at` facing n gets.
    struct Groups {
        std::vector<float> data;
        std::size_t nodes = 0;

        explicit Groups(std::vector<EmitterLamp> lamps) { nodes = emitterGroups(lamps, data); }

        [[nodiscard]] const float* first(std::size_t i) const { return &data[16 * i]; }
        [[nodiscard]] const float* second(std::size_t i) const { return &data[16 * (nodes + i)]; }
        [[nodiscard]] bool isGroup(std::size_t i) const { return first(i)[9] == 0.f; }
        [[nodiscard]] std::size_t past(std::size_t i) const { return isGroup(i) ? static_cast<std::size_t>(first(i)[8]) : i + 1; }

        [[nodiscard]] float reach(std::size_t i, const Vec& n) const {
            const float* r = first(i);
            return isGroup(i) ? std::min(std::abs(n[0]) * r[4] + std::abs(n[1]) * r[5] + std::abs(n[2]) * r[6], r[3]) : r[3];
        }

        // As one lamp; `wide`: its radius by how far off it is.
        float asOne(std::size_t i, const Vec& at, const Vec& n, float& wide) const {
            const float* r = first(i);
            const float* q = second(i);
            const Vec    to{r[0] - at[0], r[1] - at[1], r[2] - at[2]};
            const float  d2 = std::max(dot(to, to), 1e-12f), inv = 1.f / std::sqrt(d2);
            const Vec    w{to[0] * inv, to[1] * inv, to[2] * inv};
            wide = r[3] * inv;
            if (dot(n, to) <= -reach(i, n)) return 0.f;
            const float cosN = dot(n, w), spread = std::clamp(reach(i, n) * inv, 1e-4f, 1.f);
            const float over = cosN >= spread ? cosN : cosN <= -spread ? 0.f : (cosN + spread) * (cosN + spread) / (4.f * spread);
            const Vec   m{q[8] * w[0] + q[12] * w[1] + q[13] * w[2], q[12] * w[0] + q[9] * w[1] + q[14] * w[2], q[13] * w[0] + q[14] * w[1] + q[10] * w[2]};
            const float shown = std::max(std::sqrt(dot(m, m)) - (q[4] * w[0] + q[5] * w[1] + q[6] * w[2]), 0.f);
            return r[12] * shown / std::max(d2, r[3] * r[3]) * over;
        }

        float walk(const Vec& at, const Vec& n, std::size_t& looks) const {
            constexpr float kEmGroupWide = 0.35f, kEmGroupFine = 0.005f;// (emissive_lights.glsl)
            float sum = 0.f, known = 0.f;
            for (std::size_t i = 0; i < nodes;) {
                ++looks;
                float       wide;
                const float e = asOne(i, at, n, wide);
                if (i == 0) known = e;
                const bool under = dot(n, {first(i)[0] - at[0], first(i)[1] - at[1], first(i)[2] - at[2]}) <= -reach(i, n);
                if (isGroup(i) && !under && (wide > kEmGroupWide || wide * wide * e > kEmGroupFine * std::max(known, sum))) {
                    ++i;
                    continue;
                }
                sum += e;
                i = past(i);
            }
            return sum;
        }

        float all(const Vec& at, const Vec& n) const {
            float sum = 0.f, wide;
            for (std::size_t i = 0; i < nodes; ++i) {
                if (!isGroup(i)) sum += asOne(i, at, n, wide);
            }
            return sum;
        }
    };

    // Tubes and roof lights of a hall 38 m long, and points on its floor, walls and roof.
    std::vector<EmitterLamp> hall() {
        std::vector<EmitterLamp> l;
        for (int x = 0; x < 9; ++x) {
            for (int z = 0; z < 6; ++z) l.push_back(lampAt({-16.f + 4.f * float(x), 6.6f, -17.f + 6.8f * float(z)}, {0, -1, 0}, 0.18f, 150.f, 0.76f, false));
        }
        for (int x = 0; x < 6; ++x) {
            for (const float z : {-9.f, 9.f}) l.push_back(lampAt({-15.f + 6.f * float(x), 7.6f, z}, {0, -1, 0}, 6.9f, 3.f, 3.1f, false));
        }
        return l;
    }

    struct Off {
        float mean = 0.f, worst = 0.f, looks = 0.f;
    };

    // By how much of the light the walk is off, at so many places; in the dark by how much of a twentieth of the usual light.
    template<class Place>
    Off offBy(const Groups& g, Place&& place, int points = 400) {
        std::vector<std::pair<float, float>> light;// the walk's, all of it
        std::size_t looks = 0;
        for (int p = 0; p < points; ++p) {
            const auto [at, n] = place();
            const float got = g.walk(at, n, looks);
            light.emplace_back(got, g.all(at, n));
        }
        auto usual = light;
        std::nth_element(usual.begin(), usual.begin() + points / 2, usual.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        const float least = 0.05f * usual[points / 2].second;
        Off off{0.f, 0.f, float(looks) / float(points)};
        for (const auto& [got, all] : light) {
            const float by = (got - all) / std::max(all, least);
            off.mean += by / float(points);
            off.worst = std::max(off.worst, std::abs(by));
        }
        return off;
    }

    // Triangles as the light table's list has them, of radiance `le`, from both sides or (sides 1) their front.
    struct List {
        std::vector<float> data;

        void add(const Vec& a, const Vec& b, const Vec& c, float le, float sides = 1.f) {
            const Vec   e{b[0] - a[0], b[1] - a[1], b[2] - a[2]}, f{c[0] - a[0], c[1] - a[1], c[2] - a[2]};
            const Vec   n{e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]};
            const float area = 0.5f * std::sqrt(dot(n, n)), before = data.empty() ? 0.f : data[data.size() - 9];
            data.insert(data.end(), {a[0], a[1], a[2], area, b[0], b[1], b[2], before + le * area, c[0], c[1], c[2], le * area, le, le, le, sides});
        }
        // A panel of 1 by w that looks down, its middle at `at`.
        void panel(const Vec& at, float w, float sides = 1.f) {
            const auto p = [&](float x, float z) { return Vec{at[0] + 0.5f * x, at[1], at[2] + 0.5f * w * z}; };
            add(p(-1, -1), p(1, -1), p(1, 1), 3.f, sides);
            add(p(-1, -1), p(1, 1), p(-1, 1), 3.f, sides);
        }
        // The side of a drum of so many faces.
        void drum(const Vec& at, float r, float h, int faces) {
            for (int i = 0; i < faces; ++i) {
                const auto p = [&](int k, float y) {
                    const float a = 6.2831853f * float(k) / float(faces);
                    return Vec{at[0] + r * std::cos(a), at[1] + y, at[2] + r * std::sin(a)};
                };
                add(p(i, 0), p(i, h), p(i + 1, h), 5.f);
                add(p(i, 0), p(i + 1, h), p(i + 1, 0), 5.f);
            }
        }
    };

}// namespace

TEST_CASE("every lamp is in the groups once, and a group is the sum of its own") {

    auto lamps = hall();
    float power = 0.f;
    for (const auto& l : lamps) power += l.record[11];

    const Groups g(lamps);
    REQUIRE(g.nodes < 2 * lamps.size());
    REQUIRE(g.data.size() == 32 * g.nodes);
    REQUIRE(g.past(0) == g.nodes);
    CHECK(g.first(0)[11] == Catch::Approx(power));

    std::vector<bool> met(lamps.size(), false);
    for (std::size_t i = 0; i < g.nodes; ++i) {
        const float* r = g.first(i);
        if (!g.isGroup(i)) {
            const auto it = std::find_if(lamps.begin(), lamps.end(), [&](const EmitterLamp& l) { return std::equal(l.record.begin(), l.record.end(), r); });
            REQUIRE(it != lamps.end());
            const auto l = static_cast<std::size_t>(it - lamps.begin());
            CHECK_FALSE(met[l]);
            met[l] = true;
            CHECK(std::equal(it->facing.begin(), it->facing.end(), g.second(i)));
            continue;
        }
        // Its two to four parts follow it, one behind the other, and it reaches over every lamp in it.
        int   count = 0;
        float powers = 0.f, areas = 0.f;
        for (std::size_t part = i + 1; part != g.past(i); part = g.past(part), ++count) {
            REQUIRE(part < g.past(i));
            powers += g.first(part)[11];
            areas += g.first(part)[10];
        }
        CHECK((count >= 2 && count <= 4));
        CHECK(r[11] == Catch::Approx(powers));
        CHECK(r[10] == Catch::Approx(areas));
        bool over = true;
        for (std::size_t l = i + 1; l < g.past(i); ++l) {
            if (g.isGroup(l)) continue;
            const float* h = g.first(l);
            const Vec    d{h[0] - r[0], h[1] - r[1], h[2] - r[2]};
            over &= std::sqrt(dot(d, d)) + h[3] <= r[3] * 1.0001f;
            for (int k = 0; k < 3; ++k) over &= std::abs(d[k]) + h[3] <= r[4 + k] * 1.0001f;
        }
        CHECK(over);
    }
    CHECK(std::all_of(met.begin(), met.end(), [](bool m) { return m; }));
}

TEST_CASE("the walk over the groups finds the light of all the lamps") {

    std::mt19937 rng(1);
    const auto   u = [&](float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); };

    SECTION("in a hall of 66") {
        const Groups g(hall());
        const auto   off = offBy(g, [&]() -> std::pair<Vec, Vec> {
            switch (rng() % 3) {
                case 0: return {{u(-17, 17), 0.f, u(-19, 19)}, {0, 1, 0}};
                case 1: return {{u(-17, 17), u(0, 7), 19.5f}, {0, 0, -1}};
                default: return {{u(-17, 17), u(0, 3), u(-19, 19)}, {1, 0, 0}};
            }
        });
        INFO("off by " << off.mean << " on average, " << off.worst << " at the worst, looks at " << off.looks);
        CHECK(std::abs(off.mean) < 0.02f);
        CHECK(off.worst < 0.1f);
        CHECK(off.looks < 66.f);
    }

    SECTION("in a town of 900, street lamps and globes") {
        std::vector<EmitterLamp> l;
        for (int i = 0; i < 900; ++i) l.push_back(lampAt({u(-600, 600), u(5, 9), u(-600, 600)}, {0, -1, 0}, 0.05f, 3000.f, 0.15f, i % 2 == 0));
        const Groups g(std::move(l));
        const auto   off = offBy(g, [&]() -> std::pair<Vec, Vec> { return {{u(-600, 600), 0.f, u(-600, 600)}, {0, 1, 0}}; });
        INFO("off by " << off.mean << " on average, " << off.worst << " at the worst, looks at " << off.looks);
        CHECK(std::abs(off.mean) < 0.03f);
        CHECK(off.worst < 0.12f);
        CHECK(off.looks < 200.f);
    }
}

TEST_CASE("lamps that lie apart in one mesh are lamps of their own") {

    List roof;
    for (int x = 0; x < 6; ++x) {
        for (const float z : {-6.f, 6.f}) roof.panel({-15.f + 6.f * float(x), 7.6f, z}, 3.f);
    }
    const auto runs = emitterRuns(roof.data);
    REQUIRE(runs.size() == 12);
    float power = 0.f;
    for (std::size_t i = 0; i < runs.size(); ++i) {
        REQUIRE(runs[i] == 2 * (i + 1));
        const auto lamp = emitterLamp(std::span<const float>(roof.data).subspan(32 * i, 32), 2 * i, power);
        CHECK(lamp.record[3] == Catch::Approx(0.5f * std::sqrt(10.f)));
        CHECK(lamp.record[5] == Catch::Approx(-3.f));
        CHECK(lamp.record[7] == Catch::Approx(power));
        CHECK(lamp.record[8] == float(2 * i));
        CHECK(lamp.record[9] == 2.f);
        CHECK(lamp.record[15] == Catch::Approx(9.f));
        // As it is for the card that it is: all of its area from below, nothing from above.
        const auto& f = lamp.facing;
        for (const float y : {-1.f, 1.f}) CHECK(std::abs(f[9] * y) - f[5] * y == Catch::Approx(y < 0.f ? 0.f : 3.f).margin(0.03));
        power += lamp.record[11];
    }
    CHECK(power == Catch::Approx(12 * 9.f));

    // One lamp in one place, however many its triangles, and two of them.
    List drum;
    drum.drum({1, 2, 3}, 0.1f, 0.15f, 36);
    CHECK(emitterRuns(drum.data).size() == 1);
    drum.drum({9, 2, 3}, 0.1f, 0.15f, 36);
    const auto two = emitterRuns(drum.data);
    REQUIRE(two.size() == 2);
    CHECK(two[0] == 72);
    CHECK(two[1] == 144);

    // A card and the two halves of it, side by side, are one lamp; a strip of 20 m is no lamp of 10 m.
    List strip;
    for (int i = 0; i < 3; ++i) strip.panel({float(i), 0, 0}, 1.f);
    CHECK(emitterRuns(strip.data).size() == 1);
    for (int i = 3; i < 20; ++i) strip.panel({float(i), 0, 0}, 1.f);
    std::uint32_t from = 0;
    for (const auto to : emitterRuns(strip.data)) {
        CHECK(emitterLamp(std::span<const float>(strip.data).subspan(16 * from, 16 * (to - from)), from, 0.f).record[3] < 3.f);
        from = to;
    }
    CHECK(from == 40);

    // A sheet that shines from both sides shows its area to both. One of a box or a tube, whose far sides are behind its near ones, does not.
    List sheet;
    sheet.panel({0, 0, 0}, 2.f, 0.f);
    const auto both = emitterLamp(sheet.data, 0, 0.f);
    for (int k = 4; k < 7; ++k) CHECK(both.facing[k] == 0.f);
    CHECK(both.facing[9] == Catch::Approx(2.f).margin(0.03));
    List side;
    side.panel({0, 0, 0}, 2.f, 3.f);
    const auto front = emitterLamp(side.data, 0, 0.f);
    CHECK(front.facing[9] - front.facing[5] == Catch::Approx(2.f).margin(0.03));// to a point under it (emShownArea, the way there is up)
    CHECK(front.facing[9] + front.facing[5] == Catch::Approx(0.f).margin(0.03));// and to one over it

    List many;
    for (int i = 0; i < 600; ++i) many.panel({3.f * float(i), 0, 0}, 1.f);
    CHECK(emitterRuns(many.data).size() == 1);
    CHECK(emitterRuns({}).empty());
}

TEST_CASE("one lamp is its own group, and too many are left ungrouped") {

    const Groups one({lampAt({1, 2, 3}, {0, 0, 1}, 1.f, 5.f, 0.6f, false)});
    REQUIRE(one.nodes == 1);
    CHECK_FALSE(one.isGroup(0));

    // All in one place: divided all the same.
    const Groups same(std::vector<EmitterLamp>(64, lampAt({1, 2, 3}, {0, 0, 1}, 1.f, 5.f, 0.6f, false)));
    CHECK(same.nodes == 64 + 16 + 4 + 1);

    std::vector<float> out;
    std::vector<EmitterLamp> none, many(kEmitterGroupsMost + 1, lampAt({}, {0, 1, 0}, 1.f, 1.f, 0.6f, false));
    CHECK(emitterGroups(none, out) == 0);
    CHECK(emitterGroups(many, out) == 0);
    CHECK(out.empty());
}
