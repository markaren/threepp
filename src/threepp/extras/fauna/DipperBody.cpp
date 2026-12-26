#include "threepp/extras/fauna/Dipper.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/pointcloud/MarchingCubes.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <unordered_map>

using namespace threepp;
using namespace threepp::fauna;

// Everything below is in millimetres of a bird 180 long: z toward the bill, y up, x to its left.

namespace {

    using Rig = DipperRig;

    constexpr float PI = math::PI;
    constexpr float kLength = 180.f;

    inline float mix(float a, float b, float t) { return a + (b - a) * t; }
    inline Vector3 mix(const Vector3& a, const Vector3& b, float t) { return a + (b - a) * t; }
    inline float saturate(float x) { return std::clamp(x, 0.f, 1.f); }
    inline float ramp(float from, float to, float x) {
        const float t = saturate((x - from) / (to - from));
        return t * t * (3.f - 2.f * t);
    }
    inline Vector3 cross(const Vector3& a, const Vector3& b) {
        Vector3 c;
        c.crossVectors(a, b);
        return c;
    }
    inline Vector3 unit(const Vector3& v, const Vector3& otherwise = {0.f, 1.f, 0.f}) {
        const float l = v.length();
        return l > 1e-9f ? v * (1.f / l) : otherwise;
    }
    // A colour as it is read off a picture, 0..255, as light.
    inline Vector3 rgb(float r, float g, float b) {
        const auto f = [](float c) { return std::pow(c / 255.f, 2.2f); };
        return {f(r), f(g), f(b)};
    }
    inline float noise(const Vector3& p, float scale, float offset) {
        static const math::ImprovedNoise perlin;
        return perlin.noise(p.x * scale + offset, p.y * scale + 1.7f * offset, p.z * scale + 2.3f * offset);
    }

    // ---------------------------------------------------------------- the shape under the feathers

    const Vector3 kBill{0.f, 101.f, 55.f};// where the bill leaves the head
    const Vector3 kEye{9.95f, 105.2f, 46.2f};
    constexpr float kEyeRadius = 3.4f;
    const Vector3 kNeck{0.f, 86.f, 22.f};// what the head turns about
    const Vector3 kTail{0.f, 62.f, -46.f};
    constexpr float kGround = 5.f;       // how high the ground is
    const Vector3 kKnee{10.f, 49.f, 2.f}, kHeel{13.f, 33.f, -13.f}, kAnkle{14.f, kGround + 3.6f, 1.f};// the left one's; the knee is inside
    const Vector3 kHip{0.f, 50.f, -2.f}; // what the trunk is raised about
    constexpr float kRaised = 0.20f;     // and how far (rad)
    // The folded wing on the left flank: from its bend at the breast to the tips of the primaries.
    const Vector3 kWingBend{24.f, 77.f, 21.f}, kWingTip{9.f, 61.f, -66.f};

    struct Part {
        float blend;
        Vector3 a, b;
        float ra, rb;
        Vector3 radii;

        [[nodiscard]] float distance(const Vector3& p) const {
            if (radii.x > 0.f) {
                const Vector3 q = p - a;
                const float k0 = Vector3(q.x / radii.x, q.y / radii.y, q.z / radii.z).length();
                const float k1 = Vector3(q.x / (radii.x * radii.x), q.y / (radii.y * radii.y), q.z / (radii.z * radii.z)).length();
                return k1 < 1e-6f ? -std::min({radii.x, radii.y, radii.z}) : k0 * (k0 - 1.f) / k1;
            }
            const Vector3 ab = b - a, ap = p - a;
            const float t = saturate(ap.dot(ab) / std::max(ab.dot(ab), 1e-6f));
            return (ap - ab * t).length() - mix(ra, rb, t);
        }
    };
    Part cone(float blend, const Vector3& a, float ra, const Vector3& b, float rb) { return {blend, a, b, ra, rb, {}}; }
    Part ball(float blend, const Vector3& at, const Vector3& radii) { return {blend, at, at, 0.f, 0.f, radii}; }

    inline float join(float a, float b, float k) {
        const float h = std::max(k - std::abs(a - b), 0.f) / std::max(k, 1e-6f);
        return std::min(a, b) - 0.25f * h * h * k;
    }

    // Mirrored: worked out for x >= 0.
    float body(Vector3 p) {
        static const std::vector<Part> parts{
                ball(0.f, {0.f, 64.f, 6.f}, {26.f, 28.f, 34.f}),   // the barrel
                ball(12.f, {0.f, 66.f, 21.f}, {23.5f, 26.f, 25.f}),// the breast
                cone(14.f, {0.f, 64.f, -14.f}, 24.f, {0.f, 62.f, -44.f}, 9.5f),
                cone(16.f, {0.f, 84.f, 21.f}, 20.5f, {0.f, 98.f, 34.f}, 15.5f),
                ball(8.f, {0.f, 103.f, 39.5f}, {14.f, 13.6f, 16.6f}),
                cone(6.f, {0.f, 101.5f, 48.f}, 8.f, {0.f, 101.f, 57.f}, 3.2f),// the face runs out to the bill
                cone(7.f, {10.f, 49.f, 2.f}, 12.f, {12.f, 37.f, -9.f}, 5.4f), // the thigh and the drumstick
                cone(3.f, {12.f, 37.f, -9.f}, 5.4f, {13.f, 31.f, -12.5f}, 2.4f),
                cone(7.f, kWingBend - Vector3(9.5f, 0.f, 2.f), 11.f, {13.5f, 68.f, -30.f}, 9.f),
                cone(4.f, {13.5f, 68.f, -30.f}, 9.f, kWingTip - Vector3(0.f, 0.f, -9.f), 1.7f)};
        p.x = std::abs(p.x);
        float d = parts[0].distance(p);
        for (size_t i = 1; i < parts.size(); ++i) d = join(d, parts[i].distance(p), parts[i].blend);
        // the eye's socket
        const float socket = (p - kEye).length() - (kEyeRadius + 0.05f);
        return -join(-d, socket, 1.2f);
    }
    Vector3 bodyNormal(const Vector3& p, float e = 0.6f) {
        return unit({body({p.x + e, p.y, p.z}) - body({p.x - e, p.y, p.z}), body({p.x, p.y + e, p.z}) - body({p.x, p.y - e, p.z}), body({p.x, p.y, p.z + e}) - body({p.x, p.y, p.z - e})});
    }
    // To `height` over the body.
    Vector3 onto(Vector3 p, float height) {
        for (int i = 0; i < 4; ++i) p += bodyNormal(p) * (height - body(p));
        return p;
    }

    // ---------------------------------------------------------------- its colours

    struct Coat {
        Vector3 base, edge;
        float length, width, lift;
    };

    // How deep in the white of the bib a place is (mm).
    float bib(const Vector3& p) {
        static constexpr std::array<std::pair<float, float>, 7> line{{{38.f, 40.f}, {46.f, 31.f}, {54.f, 25.f}, {64.f, 23.f}, {76.f, 26.f}, {88.f, 31.f}, {110.f, 38.f}}};// height, and how far forward it begins
        float z = line.front().second;
        for (size_t i = 0; i + 1 < line.size(); ++i) {
            if (p.y >= line[i].first) z = mix(line[i].second, line[i + 1].second, saturate((p.y - line[i].first) / (line[i + 1].first - line[i].first)));
        }
        const float cheek = 99.2f - 0.40f * (56.f - p.z);// from the gape down over the side of the neck
        return std::min(p.z - z, 1.3f * (cheek - p.y)) + 1.6f * noise(p, 0.16f, 5.f);
    }

    // 1 on the drumstick, 0 on the belly beside it.
    float onLeg(const Vector3& p, float from, float to) { return ramp(from, to, p.y) * ramp(13.f, 8.5f, std::hypot(std::abs(p.x) - 12.f, p.z + 7.f)); }

    Coat coat(const Vector3& p) {
        const float head = ramp(86.f, 97.f, p.y) * ramp(18.f, 30.f, p.z), face = head * ramp(38.f, 54.f, p.z);
        const float belly = ramp(62.f, 48.f, p.y), rump = ramp(-14.f, -40.f, p.z), leg = onLeg(p, 42.f, 34.f);
        const Vector3 brown = rgb(74, 57, 47), mantle = rgb(55, 51, 50), soot = rgb(37, 31, 30), slate = rgb(58, 57, 60);
        Vector3 c = mix(mantle, slate, rump);
        c = mix(c, brown, ramp(76.f, 94.f, p.y + 0.35f * p.z));// the crown, the nape and the sides of the neck
        c = mix(c, soot, belly);
        Coat h;
        h.length = mix(mix(13.5f, 6.4f, head), 3.4f, face);
        h.length = mix(h.length, 6.f, leg);
        const float eye = (Vector3(std::abs(p.x), p.y, p.z) - kEye).length() - kEyeRadius;
        h.length *= mix(0.32f, 1.f, ramp(0.2f, 6.f, eye));
        const float in = bib(p);
        h.length *= mix(0.40f, 1.f, ramp(1.5f, 10.f, std::abs(in)));// short where the two colours meet
        h.length = std::max(h.length, 1.7f);
        h.width = 0.34f * h.length;
        h.lift = std::max(0.105f * h.length, 0.38f);// never under the skin
        const float white = ramp(-2.4f, 2.4f, in);
        h.base = mix(c * 0.58f, rgb(224, 219, 210), white);
        h.edge = mix(mix(c * 1.42f, rgb(104, 98, 94), 0.20f * (1.f - head)), rgb(248, 245, 238), white);
        return h;
    }

    // ---------------------------------------------------------------- meshes

    struct Build {
        // What a vertex goes with: `share` with the second. No bone: what the body does at that place.
        struct Hold {
            int first = -1, second = -1;
            float share = 0.f;
        };
        std::vector<Vector3> position, normal, color;
        std::vector<Hold> hold;
        std::vector<unsigned int> index;
        int bone = -1;// of what is added next

        unsigned int vertex(const Vector3& p, const Vector3& n, const Vector3& c) {
            position.push_back(p), normal.push_back(n), color.push_back(c), hold.push_back({bone});
            return static_cast<unsigned int>(position.size() - 1);
        }
        void quad(unsigned int a, unsigned int b, unsigned int c, unsigned int d) { index.insert(index.end(), {a, b, c, a, c, d}); }
        void add(const Build& o) {
            const auto from = static_cast<unsigned int>(position.size());
            position.insert(position.end(), o.position.begin(), o.position.end());
            normal.insert(normal.end(), o.normal.begin(), o.normal.end());
            color.insert(color.end(), o.color.begin(), o.color.end());
            hold.insert(hold.end(), o.hold.begin(), o.hold.end());
            for (const auto i : o.index) index.push_back(i + from);
        }
        // Becomes the other side's.
        void flip() {
            const auto other = [](int b) {
                if (b == Rig::UpperLidLeft || b == Rig::LowerLidLeft) return b + Rig::UpperLidRight - Rig::UpperLidLeft;
                if (b >= Rig::TibiaLeft && b <= Rig::ToesLeft) return b + Rig::TibiaRight - Rig::TibiaLeft;
                if (b >= Rig::WingLeft && b < Rig::WingRight) return b + Rig::WingRight - Rig::WingLeft;
                return b;
            };
            for (auto& p : position) p.x = -p.x;
            for (auto& n : normal) n.x = -n.x;
            for (auto& h : hold) h.first = other(h.first), h.second = other(h.second);
            for (size_t i = 0; i < index.size(); i += 3) std::swap(index[i + 1], index[i + 2]);
        }
        void mirror() {
            Build o = *this;
            o.flip();
            add(o);
        }
    };

    // A tube along `line`: at each point an ellipse, `wide` across and `high` up.
    struct Ring {
        Vector3 at;
        float wide, high;
        Vector3 color;
    };
    void tube(Build& to, const std::vector<Ring>& line, const Vector3& up, int sides) {
        const auto first = static_cast<unsigned int>(to.position.size());
        for (size_t i = 0; i < line.size(); ++i) {
            const Vector3 along = unit(line[std::min(i + 1, line.size() - 1)].at - line[i > 0 ? i - 1 : 0].at), side = unit(cross(up, along)), top = cross(along, side);
            for (int k = 0; k < sides; ++k) {
                const float a = 2.f * PI * static_cast<float>(k) / static_cast<float>(sides), c = std::cos(a), s = std::sin(a);
                to.vertex(line[i].at + side * (c * line[i].wide) + top * (s * line[i].high), unit(side * (c / std::max(line[i].wide, 0.02f)) + top * (s / std::max(line[i].high, 0.02f))), line[i].color);
            }
        }
        const auto n = static_cast<unsigned int>(sides);
        for (unsigned int i = 0; i + 1 < line.size(); ++i)
            for (unsigned int k = 0; k < n; ++k) to.quad(first + i * n + k, first + i * n + (k + 1) % n, first + (i + 1) * n + (k + 1) % n, first + (i + 1) * n + k);
    }

    // ---------------------------------------------------------------- a feather

    struct Feather {
        Vector3 root, along, up;// its shaft's way, and its upper side
        float length, width;    // the width is half of it
        float low = 0.f, high = 0.f;// over the body at the root and at the tip
        int barbs = 9;              // to a side
        float fray = 0.12f;         // how uneven the barbs end
        float point = 0.4f;         // how much narrower a barb is at its end
        float round = 0.75f;        // where it is broadest: less, nearer the root
        Vector3 base, edge;
        bool laid = true;           // on the body; otherwise it stands by itself, bent by `camber`
        float camber = 0.f;
        bool shaft = false;
        bool bibbed = false;// each barb is white or not by where it ends
        float puff = 0.30f; // how rounded it is to the light
        int bone = -1;
    };

    void grow(Build& to, const Feather& f, math::Rng& dice) {
        const Vector3 side = unit(cross(f.up, f.along)), up = cross(f.along, side);
        const auto half = [&](float s) { return f.width * std::pow(std::max(std::sin(PI * std::pow(saturate(s / f.length), f.round)), 0.f), 0.5f); };
        const auto put = [&](float u, float s, float over) -> std::pair<Vector3, Vector3> {
            const float t = s / f.length, h = mix(f.low, f.high, std::pow(saturate(t), 1.4f)) + over, across = u / std::max(f.width, 1e-3f);
            Vector3 p = f.root + f.along * s + side * u, n = up;
            if (f.laid) {
                p = onto(p + up * h, h);
                n = bodyNormal(p, 1.2f);
            } else {
                p += up * (h - f.camber * across * across * f.width - 0.05f * t * t * f.length);
            }
            return {p, unit(n + side * (f.puff * across) + f.along * (f.puff * (t - 0.55f)))};
        };
        const float tone = dice.nextFloat(0.86f, 1.14f), pitch = 0.88f * f.length / static_cast<float>(f.barbs);
        for (const float way : {-1.f, 1.f}) {
            for (int i = 0; i < f.barbs; ++i) {
                const float t = (static_cast<float>(i) + 0.5f) / static_cast<float>(f.barbs);
                const float s0 = f.length * (0.04f + 0.88f * t), reach = 1.f - f.fray * dice.nextFloat(), s1 = std::min(0.995f * f.length, s0 + (f.shaft ? 0.10f : 0.24f) * f.length * (1.f - 0.5f * t)) * mix(1.f, reach, 0.3f);
                const float u1 = way * half(s1) * reach, over = 0.03f * static_cast<float>(i % 3), hw = 0.62f * pitch;
                const std::array<std::array<float, 3>, 3> line{{{0.f, s0, hw}, {0.6f * u1, mix(s0, s1, 0.48f), hw}, {u1, s1, hw * (1.f - f.point)}}};
                Vector3 base = f.base, edge = f.edge;
                if (f.bibbed) {
                    const Coat there = coat(f.root + f.along * s1 + side * u1 + Vector3(0.f, dice.nextFloat(-1.1f, 1.1f), dice.nextFloat(-1.1f, 1.1f)));
                    base = there.base, edge = there.edge;
                }
                const float own = tone * dice.nextFloat(0.93f, 1.07f), tilt = dice.nextFloat(-0.10f, 0.10f);
                const auto first = static_cast<unsigned int>(to.position.size());
                for (size_t k = 0; k < 3; ++k) {
                    const auto& [u, s, w] = line[k];
                    const float rim = std::max(ramp(0.55f, 1.f, static_cast<float>(k) / 2.f), ramp(0.72f, 0.98f, s / f.length));
                    const Vector3 c = mix(base, edge, rim) * own;
                    for (const float d : {-1.f, 1.f}) {
                        auto [p, n] = put(u, s + d * w, over);
                        to.vertex(p, unit(n + f.along * tilt), c);
                    }
                }
                for (unsigned int k = 0; k < 2; ++k) to.quad(first + 2 * k, first + 2 * k + 2, first + 2 * k + 3, first + 2 * k + 1);
            }
        }
        if (f.shaft) {
            std::vector<Ring> line;
            for (int i = 0; i <= 8; ++i) {
                const float t = static_cast<float>(i) / 8.f, r = mix(0.42f, 0.10f, t);
                line.push_back({put(0.f, 0.96f * t * f.length, 0.05f).first, r, r, f.base * 0.75f});
            }
            tube(to, line, up, 6);
        }
    }

    // Many at once, each with its own chance so that the order they are made in does not matter.
    Build growAll(const std::vector<Feather>& feathers, std::uint64_t seed) {
        std::vector<Build> each(feathers.size());
        ThreadPool::shared().parallelFor(0, static_cast<int>(feathers.size()), [&](int i) {
            math::Rng dice(seed * 1299709u + static_cast<std::uint64_t>(i) * 7919u + 3u);
            each[static_cast<size_t>(i)].bone = feathers[static_cast<size_t>(i)].bone;
            grow(each[static_cast<size_t>(i)], feathers[static_cast<size_t>(i)], dice);
        });
        Build all;
        for (const auto& b : each) all.add(b);
        return all;
    }

    // ---------------------------------------------------------------- the parts

    Build skinOf(float cell) {
        ScalarField f;
        const Vector3 from{-34.f, 22.f, -76.f}, to{34.f, 122.f, 64.f};
        f.cellSize = cell, f.origin = from;
        f.nx = static_cast<int>((to.x - from.x) / cell) + 1, f.ny = static_cast<int>((to.y - from.y) / cell) + 1, f.nz = static_cast<int>((to.z - from.z) / cell) + 1;
        f.data.resize(static_cast<size_t>(f.nx) * static_cast<size_t>(f.ny) * static_cast<size_t>(f.nz));
        ThreadPool::shared().parallelFor(0, f.nz, [&](int z) {
            size_t i = static_cast<size_t>(z) * static_cast<size_t>(f.nx) * static_cast<size_t>(f.ny);
            for (int y = 0; y < f.ny; ++y)
                for (int x = 0; x < f.nx; ++x) f.data[i++] = -body(from + Vector3(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)) * cell);
        });
        const IsoMesh mesh = marchingCubes(f, 0.f);
        Build s;
        std::unordered_map<std::uint64_t, unsigned int> known;
        for (size_t i = 0; i + 2 < mesh.positions.size(); i += 3) {
            std::array<unsigned int, 3> v{};
            for (size_t k = 0; k < 3; ++k) {
                const Vector3& p = mesh.positions[i + k];
                const auto key = [&](float x, float o) { return static_cast<std::uint64_t>(std::llround((x - o) / cell * 512.f)) & 0x1fffffu; };
                const auto [at, fresh] = known.try_emplace(key(p.x, from.x) | key(p.y, from.y) << 21 | key(p.z, from.z) << 42, static_cast<unsigned int>(s.position.size()));
                if (fresh) {
                    const float ring = (Vector3(std::abs(p.x), p.y, p.z) - kEye).length() - kEyeRadius;
                    s.vertex(p, mesh.normals[i + k], mix(rgb(30, 24, 22), mix(coat(p).base * 0.8f, coat(p).edge * 0.95f, ramp(0.f, 3.f, bib(p))), ramp(0.6f, 1.4f, ring)));
                }
                v[k] = at->second;
            }
            if (v[0] != v[1] && v[1] != v[2] && v[2] != v[0]) s.index.insert(s.index.end(), v.begin(), v.end());
        }
        return s;
    }

    // Along the wing (0 the bend, 1 the tip) and across it, up (mm); 1 where the wing lies.
    struct OnWing {
        float along, up, in;
    };
    OnWing onWing(const Vector3& p) {
        const Vector3 q{std::abs(p.x), p.y, p.z}, way = kWingTip - kWingBend;
        const float dy = q.y - kWingBend.y, dz = q.z - kWingBend.z, len = std::hypot(way.y, way.z);
        const float a = (dy * way.y + dz * way.z) / (len * len), u = (dy * -way.z + dz * way.y) / len;
        const float half = mix(13.5f, 4.f, saturate(a));
        return {a, u, ramp(1.12f, 0.95f, std::abs(u - 1.f) / half) * ramp(-0.04f, 0.06f, a) * ramp(1.03f, 0.95f, a) * ramp(8.f, 13.f, q.x + 14.f * a)};
    }

    // Those that cover the body; with `under`, only those that the folded wing hides.
    std::vector<Feather> contour(const Build& skin, math::Rng& dice, bool under) {
        // Taken in any order, each keeps the next at its distance.
        std::vector<float> until(skin.index.size() / 3);
        float area = 0.f;
        for (size_t t = 0; t < until.size(); ++t) {
            const Vector3 &a = skin.position[skin.index[3 * t]], &b = skin.position[skin.index[3 * t + 1]], &c = skin.position[skin.index[3 * t + 2]];
            until[t] = area += 0.5f * cross(b - a, c - a).length();
        }
        constexpr float kCell = 4.f;
        std::unordered_map<std::int64_t, std::vector<std::pair<Vector3, float>>> taken;
        const auto cellOf = [&](const Vector3& p, int dx, int dy, int dz) {
            const auto c = [&](float v, int d) { return static_cast<std::int64_t>(std::floor(v / kCell)) + d + 512; };
            return c(p.x, dx) << 40 | c(p.y, dy) << 20 | c(p.z, dz);
        };
        std::vector<Feather> all;
        for (int i = 0; i < (under ? 60000 : 300000); ++i) {
            const auto t = static_cast<size_t>(std::lower_bound(until.begin(), until.end(), dice.nextFloat() * area) - until.begin());
            if (t >= until.size()) continue;
            float u = dice.nextFloat(), v = dice.nextFloat();
            if (u + v > 1.f) u = 1.f - u, v = 1.f - v;
            const Vector3 &a = skin.position[skin.index[3 * t]], &b = skin.position[skin.index[3 * t + 1]], &c = skin.position[skin.index[3 * t + 2]];
            const Vector3 p = a + (b - a) * u + (c - a) * v;
            const float eye = (Vector3(std::abs(p.x), p.y, p.z) - kEye).length() - kEyeRadius;
            if (eye < 0.7f || (p - kBill).length() < 2.4f || p.y < 32.f) continue;
            const OnWing w = onWing(p);
            if ((w.in > 0.5f && w.along > 0.235f) != under) continue;// what is there has its own
            Coat h = coat(p);
            const float room = 0.23f * h.length;
            bool free = true;
            for (int dx = -1; dx <= 1 && free; ++dx)
                for (int dy = -1; dy <= 1 && free; ++dy)
                    for (int dz = -1; dz <= 1 && free; ++dz) {
                        const auto at = taken.find(cellOf(p, dx, dy, dz));
                        if (at == taken.end()) continue;
                        for (const auto& [q, r] : at->second) free = free && (q - p).length() > std::min(room, r);
                    }
            if (!free) continue;
            taken[cellOf(p, 0, 0, 0)].emplace_back(p, room);
            const Vector3 n = bodyNormal(p), away = p - kBill;
            Vector3 flow = mix(Vector3(0.f, -0.16f, -1.f), unit(away), ramp(66.f, 26.f, away.length()));
            flow = mix(flow, {0.f, -1.f, -0.25f}, onLeg(p, 46.f, 39.f));// down the drumstick
            flow += Vector3(noise(p, 0.10f, 11.f), noise(p, 0.10f, 23.f), noise(p, 0.10f, 37.f)) * 0.25f + Vector3(dice.nextFloat(-1.f, 1.f), dice.nextFloat(-1.f, 1.f), dice.nextFloat(-1.f, 1.f)) * 0.10f;
            Feather f;
            f.root = p, f.up = n, f.along = unit(flow - n * flow.dot(n), {0.f, 0.f, -1.f});
            f.length = h.length * dice.nextFloat(0.85f, 1.15f), f.width = h.width * dice.nextFloat(0.9f, 1.1f);
            // Over the wing's own feathers where they come down on its shoulder.
            const float shoulder = 2.0f * w.in * ramp(0.f, 0.16f, w.along);
            f.low = shoulder - 0.25f, f.high = shoulder + h.lift * dice.nextFloat(0.7f, 1.4f) * mix(1.f, 1.f + mix(0.9f, 0.45f, ramp(-2.f, 2.f, bib(p))) * noise(p, 0.13f, 51.f), 1.f - w.in);// they part in tufts
            f.barbs = h.length > 9.f ? 27 : h.length > 4.f ? 21 : 13, f.fray = 0.42f, f.point = 0.86f, f.round = 0.62f, f.puff = 0.62f;
            const Coat there = coat(p + f.along * (0.75f * f.length));// what shows of it is its end
            h.base = there.base, h.edge = there.edge;
            f.bibbed = std::abs(bib(p + f.along * (0.75f * f.length))) < 8.f && w.in < 0.5f;
            if (w.in > 0.5f) h.edge = mix(h.edge, rgb(84, 77, 72), 0.5f), h.base = mix(h.base, rgb(52, 46, 43), 0.6f);// the small coverts
            f.base = h.base, f.edge = h.edge;
            if (under) f.low = -0.30f, f.high = 0.22f;
            all.push_back(f);
        }
        return all;
    }

    // The left wing, from the lowest feathers to those that lie over them.
    std::vector<Feather> wing() {
        std::vector<Feather> all;
        const Vector3 way = kWingTip - kWingBend;
        const float len = std::hypot(way.y, way.z);
        const Vector3 up = unit({0.f, -way.z / len, way.y / len});
        const auto at = [&](float a, float u) { return onto(kWingBend + way * a + up * u + Vector3(4.f, 0.f, 0.f), 0.f); };
        const auto lay = [&](float a0, float u0, float a1, float u1, float width, float low, float high, int barbs, const Vector3& base, const Vector3& edge, float round, bool shaft) {
            Feather f;
            f.bone = Rig::WingLeft + Rig::arms + static_cast<int>(all.size());
            const Vector3 from = at(a0, u0), to = at(a1, u1);
            f.root = from, f.length = (to - from).length(), f.along = unit(to - from);
            const Vector3 n = bodyNormal(mix(from, to, 0.5f), 2.f);
            f.up = unit(n - f.along * n.dot(f.along));
            f.width = width, f.low = low, f.high = high, f.barbs = barbs, f.fray = 0.03f, f.point = 0.05f, f.round = round, f.shaft = shaft;
            f.base = base, f.edge = edge;
            all.push_back(f);
        };
        const Vector3 dark = rgb(44, 38, 36), rim = rgb(86, 76, 69), covert = rgb(50, 44, 41), covertRim = rgb(90, 81, 75);
        // Their roots lie hidden under the coverts, as far forward as they are long.
        for (int i = 0; i < Rig::primaries; ++i) {// their tips one behind the other
            const float k = static_cast<float>(i) - 2.f;
            lay(0.08f, -5.5f + 0.5f * k, 0.77f + 0.028f * k, -5.2f + 0.95f * k, 3.4f, 0.30f + 0.10f * k, 0.35f + 0.13f * k, 70, dark, rim, 2.3f, true);
        }
        for (int i = 0; i < Rig::secondaries; ++i) {
            const float k = static_cast<float>(i);
            lay(0.10f, -6.5f + 1.4f * k, 0.69f + 0.012f * k, -7.2f + 1.75f * k, 4.2f, 1.0f + 0.10f * k, 1.15f + 0.14f * k, 50, dark, rim, 1.8f, true);
        }
        for (int i = 0; i < Rig::tertials; ++i) {
            const float k = static_cast<float>(i);
            lay(0.18f, 3.6f + 2.4f * k, 0.66f - 0.085f * k, 5.0f + 1.7f * k, 5.0f, 1.8f + 0.2f * k, 2.1f + 0.25f * k, 34, dark, rim, 1.1f, true);
        }
        for (int i = 0; i < Rig::coverts; ++i) {
            const float k = static_cast<float>(i);
            lay(0.15f + 0.004f * k, -10.f + 2.1f * k, 0.39f - 0.006f * k, -9.4f + 2.05f * k, 2.9f, 2.0f + 0.05f * k, 2.4f + 0.06f * k, 18, covert, covertRim, 0.95f, false);
        }
        return all;
    }

    // The arm inside the folded wing: its bones' places there, out of sight in the flank, the way each goes and its upper side.
    struct Arm {
        Vector3 base, along, up;
        float length;
    };
    const std::array<Arm, Rig::arms>& arm() {
        static const std::array<Arm, Rig::arms> it{{{{9.f, 62.f, 10.f}, unit({0.f, -0.12f, -1.f}), {1.f, 0.f, 0.f}, 18.f},
                                                    {{10.f, 75.f, -8.f}, unit({0.f, -0.08f, 1.f}), {1.f, 0.f, 0.f}, 24.f},
                                                    {{10.f, 60.f, 12.f}, unit({0.f, -0.18f, -1.f}), {1.f, 0.f, 0.f}, 20.f}}};
        return it;
    }
    // The small coverts on it, above and below, over the roots of the quills.
    std::vector<Feather> sleeves(math::Rng& dice) {
        std::vector<Feather> all;
        for (int s = 0; s < Rig::arms; ++s) {
            const Arm& a = arm()[static_cast<size_t>(s)];
            const Vector3 back = cross(a.up, a.along);
            for (const float over : {1.f, -1.f}) {
                for (int row = 4; row >= 0; --row) {
                    const float b = -2.2f + 3.1f * static_cast<float>(row);
                    for (float x = -3.f + (row % 2 ? 1.f : 0.f); x < a.length + 3.f; x += 2.f) {
                        Feather f;
                        f.laid = false, f.bone = Rig::WingLeft + s;
                        f.up = a.up * over;
                        f.along = unit(back + a.along * dice.nextFloat(-0.10f, 0.14f) - f.up * (row == 0 ? -0.10f : 0.10f));
                        f.up = unit(f.up - f.along * f.up.dot(f.along));
                        f.root = a.base + a.along * x + back * b + a.up * (over * (row == 0 ? 0.9f : 2.0f - 0.18f * static_cast<float>(row)));
                        f.length = dice.nextFloat(7.5f, 9.5f), f.width = 2.3f, f.camber = 0.12f, f.barbs = 13, f.fray = 0.25f, f.point = 0.6f, f.round = 0.62f, f.puff = 0.5f;
                        f.base = over > 0.f ? rgb(46, 41, 39) : rgb(52, 47, 45), f.edge = over > 0.f ? rgb(82, 74, 69) : rgb(88, 82, 79);
                        all.push_back(f);
                    }
                }
            }
        }
        return all;
    }
    // What is in it.
    Build limbs() {
        Build b;
        for (int s = 0; s < Rig::arms; ++s) {
            const Arm& a = arm()[static_cast<size_t>(s)];
            const Vector3 c = rgb(56, 50, 47);
            b.bone = Rig::WingLeft + s;
            tube(b, {{a.base - a.along * 2.5f, 0.3f, 0.3f, c}, {a.base - a.along * 1.2f, 1.9f, 1.7f, c}, {a.base + a.along * (0.5f * a.length), 2.1f, 1.8f, c}, {a.base + a.along * (a.length + 1.2f), 1.8f, 1.6f, c}, {a.base + a.along * (a.length + 2.5f), 0.3f, 0.3f, c}}, a.up, 12);
        }
        return b;
    }

    std::vector<Feather> tail(float cock) {
        std::vector<Feather> all;
        // Twelve, the middle pair on top.
        for (int i = 11; i >= 0; --i) {
            const float side = i % 2 == 0 ? 1.f : -1.f, k = static_cast<float>(i / 2), yaw = side * (0.022f + 0.036f * k);
            Feather f;
            f.laid = false, f.shaft = true, f.bone = Rig::Tail;
            const Vector3 back{std::sin(yaw), std::sin(cock) - 0.004f * k, -std::cos(cock)};
            f.along = unit(back), f.up = unit(Vector3(side * 0.05f * k, 1.f, 0.f) - f.along * unit(Vector3(side * 0.05f * k, 1.f, 0.f)).dot(f.along));
            f.root = kTail + Vector3(side * (0.6f + 0.7f * k), 1.6f - 0.16f * k, 6.f);
            f.length = 56.f - 1.3f * k, f.width = 5.f, f.camber = 0.10f, f.barbs = 44, f.fray = 0.03f, f.point = 0.05f, f.round = 1.9f;
            f.base = rgb(37, 33, 32), f.edge = rgb(50, 46, 44);
            all.push_back(f);
        }
        // The coverts that close it to the rump, above and below.
        for (int i = 0; i < 30; ++i) {
            const float k = static_cast<float>(i % 10) / 9.f * 2.f - 1.f, row = static_cast<float>(i / 10);
            const bool under = i >= 20;
            Feather f;
            f.laid = false, f.bone = Rig::Tail;
            f.along = unit({0.16f * k, std::sin(cock) + (under ? 0.10f : -0.10f), -std::cos(cock)});
            const Vector3 n{0.45f * k, under ? -1.f : 1.f, 0.f};
            f.up = unit(n - f.along * n.dot(f.along));
            f.root = kTail + Vector3(6.2f * k, (under ? -4.4f : 5.2f) - (under ? -1.f : 1.f) * 1.9f * k * k, 5.f - 5.f * (under ? 0.5f : row));
            f.length = under ? 24.f : 19.f, f.width = 4.2f, f.camber = 0.15f, f.barbs = 14, f.fray = 0.15f, f.point = 0.4f, f.round = 0.7f;
            f.base = under ? rgb(38, 32, 31) : rgb(54, 52, 54), f.edge = under ? rgb(58, 52, 50) : rgb(72, 69, 70);
            all.push_back(f);
        }
        return all;
    }

    // The bill: slender, straight, a little hooked, the upper half closing over the lower.
    Build billOf() {
        Build b;
        std::vector<Ring> upper, lower;
        for (int i = 0; i <= 28; ++i) {
            const float t = static_cast<float>(i) / 28.f, z = kBill.z - 4.f + 22.f * t, thin = std::pow(1.f - t, 0.62f), hook = 1.5f * std::pow(t, 9.f);
            const Vector3 c = mix(rgb(40, 35, 33), rgb(22, 20, 20), ramp(0.1f, 0.6f, t));
            upper.push_back({{0.f, 102.5f - 0.9f * t - hook - 0.35f * std::sin(PI * t), z}, 0.25f + 2.75f * thin, 0.35f + 2.15f * thin, c});
            if (i <= 26) lower.push_back({{0.f, 100.35f + 0.9f * t, z}, 0.2f + 2.45f * thin, 0.25f + 1.45f * thin, c * 0.9f});
        }
        tube(b, upper, {0.f, 1.f, 0.f}, 24);
        tube(b, lower, {0.f, 1.f, 0.f}, 24);
        // the nostril's slit under its flap
        for (const float side : {1.f, -1.f}) tube(b, {{{side * 2.15f, 103.0f, 59.2f}, 0.05f, 0.05f, rgb(6, 5, 5)}, {{side * 2.05f, 103.0f, 60.6f}, 0.30f, 0.36f, rgb(6, 5, 5)}, {{side * 1.85f, 102.9f, 62.6f}, 0.05f, 0.05f, rgb(6, 5, 5)}}, {0.f, 1.f, 0.f}, 8);
        return b;
    }

    // The left leg from the feathers down: a tarsus in broad scales, three toes forward and one back.
    Build legOf() {
        Build b;
        const Vector3 front = rgb(88, 73, 65), joint = rgb(102, 87, 78), claw = rgb(44, 36, 32);
        const auto scaled = [&](const Vector3& from, const Vector3& to, float r0, float r1, float scale, std::vector<Ring>& line) {
            const float length = (to - from).length();
            const int n = std::max(2, static_cast<int>(length / 0.28f));
            for (int i = 0; i <= n; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(n), in = std::fmod(t * length / scale, 1.f), seam = ramp(0.80f, 0.97f, in);
                const float r = mix(r0, r1, t) * (1.f + 0.05f * in - 0.10f * seam);
                line.push_back({mix(from, to, t), r, r * 1.08f, front * mix(1.12f, 0.5f, seam)});
            }
        };
        const Vector3 &heel = kHeel, &ankle = kAnkle;
        b.bone = Rig::TarsusLeft;
        std::vector<Ring> shank{{heel + Vector3(-0.4f, 3.f, 1.f), 1.9f, 1.9f, joint}, {heel, 2.1f, 2.3f, joint}};
        scaled(heel + Vector3(0.f, -1.8f, 0.6f), ankle, 1.45f, 1.5f, 3.1f, shank);
        shank.push_back({ankle + Vector3(0.f, -1.6f, 0.3f), 1.9f, 1.9f, joint});
        shank.push_back({ankle + Vector3(0.f, -3.2f, 0.5f), 1.0f, 1.0f, joint});
        tube(b, shank, {0.f, 0.f, 1.f}, 16);
        b.bone = Rig::FootLeft;
        const size_t foot = b.position.size();
        // angle out, length, joints
        for (const auto& [turn, length, joints] : {std::tuple{-0.38f, 17.f, 2}, std::tuple{0.08f, 22.f, 3}, std::tuple{0.52f, 18.f, 3}, std::tuple{3.05f, 13.f, 1}}) {
            const Vector3 way{std::sin(turn), 0.f, std::cos(turn)}, root = ankle + Vector3(0.f, -1.7f, 0.2f) + way * 0.8f;
            std::vector<Ring> toe;
            Vector3 from = root;
            for (int k = 0; k < joints; ++k) {
                const float t1 = static_cast<float>(k + 1) / static_cast<float>(joints), r0 = mix(1.35f, 0.85f, t1 - 1.f / static_cast<float>(joints)), r1 = mix(1.35f, 0.85f, t1);
                Vector3 to = root + way * (length * t1);
                to.y = kGround + 1.05f;
                const Vector3 rise = mix(from, to, 0.5f) + Vector3(0.f, 0.9f, 0.f);// each joint is a low arch
                scaled(from, rise, r0 * 1.12f, r0 * 0.95f, 1.7f, toe);
                scaled(rise, to, r0 * 0.95f, r1 * 1.12f, 1.7f, toe);
                from = to;
            }
            tube(b, toe, {0.f, 1.f, 0.f}, 12);
            std::vector<Ring> nail;
            for (int k = 0; k <= 8; ++k) {
                const float t = static_cast<float>(k) / 8.f, a = 1.5f * t, r = mix(0.72f, 0.05f, std::pow(t, 1.4f));
                nail.push_back({from + way * (0.2f + 4.6f * std::sin(a)) + Vector3(0.f, 0.55f + 0.9f * std::sin(2.2f * t) - 2.2f * (1.f - std::cos(a)), 0.f), 0.7f * r, r, claw});
            }
            tube(b, nail, {0.f, 1.f, 0.f}, 10);
        }
        for (size_t i = foot; i < b.position.size(); ++i) b.hold[i] = {Rig::FootLeft, Rig::ToesLeft, ramp(6.f, 11.f, b.position[i].z - ankle.z)};
        return b;
    }

    Build eyeOf() {
        Build e;
        const Vector3 out = unit({0.90f, 0.08f, 0.42f}), side = unit(cross({0.f, 1.f, 0.f}, out)), up = cross(out, side);
        constexpr int rings = 36, sides = 48;
        for (int i = 0; i <= rings; ++i) {
            const float a = PI * static_cast<float>(i) / rings, off = std::sin(a);
            for (int k = 0; k < sides; ++k) {
                const float b = 2.f * PI * static_cast<float>(k) / sides;
                const Vector3 n = out * std::cos(a) + (side * std::cos(b) + up * std::sin(b)) * off;
                const float streak = 1.f + 0.25f * noise({3.f * std::cos(b), 3.f * std::sin(b), 0.f}, 1.7f, 9.f);
                Vector3 c = mix(rgb(4, 4, 5), rgb(74, 45, 27) * streak, ramp(0.62f, 0.68f, a));// the pupil, the iris, and its dark rim
                c = mix(c, rgb(12, 9, 8), ramp(0.86f, 0.98f, a));
                e.vertex(kEye + n * kEyeRadius, n, c);
            }
        }
        for (unsigned int i = 0; i < rings; ++i)
            for (unsigned int k = 0; k < sides; ++k) e.quad(i * sides + k, (i + 1) * sides + k, (i + 1) * sides + (k + 1) % sides, i * sides + (k + 1) % sides);
        return e;
    }
    // The edge of its lids, close about the ball and paler than the face.
    Build lidOf() {
        Build b;
        const Vector3 out = unit({0.93f, 0.06f, 0.36f}), side = unit(cross({0.f, 1.f, 0.f}, out)), up = cross(out, side);
        std::vector<Ring> line;
        for (int k = 0; k <= 40; ++k) {
            const float a = 2.f * PI * static_cast<float>(k) / 40.f;
            line.push_back({kEye + out * 1.7f + side * (3.10f * std::cos(a)) + up * (2.85f * std::sin(a)), 0.32f, 0.32f, mix(rgb(104, 92, 84), rgb(186, 180, 172), ramp(-0.2f, 0.8f, -std::sin(a)))});
        }
        tube(b, line, out, 8);
        return b;
    }

    const Vector3 kLidOut = unit({0.93f, 0.06f, 0.36f});
    // The two lids, open: slid back under the feathers over and under the ball. They turn about the line through its corners
    // and meet a little below its middle. Their small feathers are the face's brown, a little lighter by the slit than toward the brow and
    // the cheek; the edge that meets the other's is dark and bare.
    Build lidsOf() {
        Build b;
        const Vector3 out = kLidOut, side = unit(cross({0.f, 1.f, 0.f}, out)), up = cross(out, side);
        constexpr int rows = 26, columns = 40;
        constexpr float meet = -0.26f;
        for (const bool upper : {true, false}) {
            b.bone = upper ? Rig::UpperLidLeft : Rig::LowerLidLeft;
            const float reach = upper ? 1.62f : 0.95f, open = upper ? Rig::upperShuts : -Rig::lowerShuts, over = upper ? 0.17f : 0.11f;
            const auto first = static_cast<unsigned int>(b.position.size());
            for (int i = 0; i <= rows; ++i) {
                const float t = static_cast<float>(i) / rows, from = reach * t, shut = upper ? meet - 0.02f + from : meet + 0.02f - from, a = shut + open;
                for (int k = 0; k <= columns; ++k) {
                    const float c = PI * static_cast<float>(k) / columns;
                    const Vector3 n = side * std::cos(c) + (out * std::cos(a) + up * std::sin(a)) * std::sin(c);
                    const float edge = ramp(0.13f, 0.06f, from);
                    // Feathers in rows, each paler at its tip.
                    const float row = from / 0.15f, in = row - std::floor(row), across = c / 0.17f + 0.5f * std::floor(row), tip = std::abs(across - std::floor(across) - 0.5f);
                    const float scale = mix(0.80f, 1.10f, ramp(0.75f, 0.10f, in)) * mix(1.f, 0.86f, ramp(0.36f, 0.5f, tip)) * (1.f + 0.10f * noise(n, 5.f, 3.f));
                    const float face = std::max(ramp(0.16f, upper ? 0.72f : 0.50f, from), ramp(0.35f, 0.85f, std::abs(c - 0.5f * PI)));
                    Vector3 color = mix(rgb(74, 57, 48), rgb(62, 46, 38), face) * scale;
                    color = mix(color, rgb(38, 31, 28), edge);
                    b.vertex(kEye + n * (kEyeRadius + over + 0.10f * edge), n, color);
                }
            }
            constexpr unsigned int wide = columns + 1;
            for (unsigned int i = 0; i < rows; ++i) {
                for (unsigned int k = 0; k < columns; ++k) {
                    const unsigned int q = first + i * wide + k;
                    if (upper) b.quad(q, q + 1, q + wide + 1, q + wide);
                    else b.quad(q, q + wide, q + wide + 1, q + 1);
                }
            }
        }
        return b;
    }

    // How much of the head's turn a place has.
    float ofHead(const Vector3& q) {
        static const Vector3 along = unit(Vector3(0.f, 97.f, 34.f) - kNeck);
        return ramp(-9.f, 13.f, (q - kNeck).dot(along)) * ramp(8.f, 22.f, q.z + 0.4f * (q.y - 80.f));
    }
    // A place, and a way there, on the bird as it stands: the head turned as `p` says, the chest up on legs that stay.
    void stand(Vector3& q, Vector3& n, const DipperParams& p) {
        const float turn = ofHead(q);// the neck bends evenly from its root to the skull
        if (turn > 0.f) {
            Quaternion yaw, pitch;
            yaw.setFromAxisAngle({0.f, 1.f, 0.f}, turn * p.headYaw);
            pitch.setFromAxisAngle({1.f, 0.f, 0.f}, -turn * (p.headPitch - 0.85f * kRaised));
            yaw.multiply(pitch);
            q -= kNeck;
            q.applyQuaternion(yaw), n.applyQuaternion(yaw);
            q += kNeck;
        }
        Quaternion raise;
        raise.setFromAxisAngle({1.f, 0.f, 0.f}, -kRaised * ramp(33.f, 50.f, q.y + 0.4f * std::max(0.f, -20.f - q.z)));
        q -= kHip;
        q.applyQuaternion(raise), n.applyQuaternion(raise);
        q += kHip;
        q.y -= kGround;
    }
    // What moves a place on the body.
    Build::Hold held(const Vector3& q) {
        const float turn = 4.f * ofHead(q);
        if (turn > 0.f) {
            const int i = std::min(3, static_cast<int>(turn));
            return {i == 0 ? static_cast<int>(Rig::Trunk) : Rig::Neck + i - 1, Rig::Neck + i, turn - static_cast<float>(i)};
        }
        return {Rig::Trunk, q.x > 0.f ? Rig::TibiaLeft : Rig::TibiaRight, ramp(50.f, 37.f, q.y) * ramp(16.f, 9.f, std::hypot(std::abs(q.x) - 12.f, q.z + 6.f))};
    }

    std::shared_ptr<BufferGeometry> finish(Build b, const DipperParams& p) {
        const float scale = p.length / kLength;
        std::vector<float> position, normal, color, index, weight;
        position.reserve(3 * b.position.size()), normal.reserve(3 * b.position.size()), color.reserve(3 * b.position.size());
        index.reserve(4 * b.position.size()), weight.reserve(4 * b.position.size());
        for (size_t i = 0; i < b.position.size(); ++i) {
            const Build::Hold h = b.hold[i].first < 0 ? held(b.position[i]) : b.hold[i];
            Vector3 q = b.position[i], n = b.normal[i];
            stand(q, n, p);
            position.insert(position.end(), {q.x * scale, q.y * scale, q.z * scale});
            normal.insert(normal.end(), {n.x, n.y, n.z});
            color.insert(color.end(), {b.color[i].x, b.color[i].y, b.color[i].z});
            index.insert(index.end(), {static_cast<float>(h.first), static_cast<float>(std::max(h.second, 0)), 0.f, 0.f});
            weight.insert(weight.end(), {1.f - h.share, h.share, 0.f, 0.f});
        }
        auto g = BufferGeometry::create();
        g->setIndex(b.index);
        g->setAttribute("position", FloatBufferAttribute::create(position, 3));
        g->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
        g->setAttribute("color", FloatBufferAttribute::create(color, 3));
        g->setAttribute("skinIndex", FloatBufferAttribute::create(index, 4));
        g->setAttribute("skinWeight", FloatBufferAttribute::create(weight, 4));
        return g;
    }

    Rig rigOf(const std::vector<Feather>& quills, const DipperParams& p) {
        Rig rig;
        const float scale = p.length / kLength;
        const auto set = [&](int bone, const Vector3& at) {
            Vector3 q = at, n;
            stand(q, n, p);
            rig.rest[static_cast<size_t>(bone)] = q * scale;
        };
        set(Rig::Trunk, kHip);
        for (int i = 0; i < 4; ++i) set(Rig::Neck + i, kNeck);
        set(Rig::Tail, kTail + Vector3(0.f, 0.f, 6.f));
        for (const float side : {1.f, -1.f}) {
            const auto on = [&](const Vector3& v) { return Vector3(side * v.x, v.y, v.z); };
            const int leg = side > 0.f ? Rig::TibiaLeft : Rig::TibiaRight;
            for (const int lid : {Rig::UpperLidLeft, Rig::LowerLidLeft}) set(side > 0.f ? lid : lid + 2, on(kEye));
            set(leg, on(kKnee)), set(leg + 1, on(kHeel)), set(leg + 2, on(kAnkle)), set(leg + 3, on({kAnkle.x, kGround + 1.f, kAnkle.z + 8.f}));
        }
        const auto lie = [&](const Vector3& base, const Vector3& along, const Vector3& up) {
            Rig::Lie l;
            Vector3 q = base, again = base;
            l.along = along, l.up = up;
            stand(q, l.along, p), stand(again, l.up, p);
            l.base = q * scale;
            return l;
        };
        for (size_t i = 0; i < rig.wing.size(); ++i) {
            if (i < Rig::arms) rig.wing[i] = lie(arm()[i].base, arm()[i].along, arm()[i].up);
            else rig.wing[i] = lie(quills[i - Rig::arms].root, quills[i - Rig::arms].along, quills[i - Rig::arms].up);
            const Vector3& b = rig.wing[i].base;
            rig.rest[static_cast<size_t>(Rig::WingLeft) + i] = b, rig.rest[static_cast<size_t>(Rig::WingRight) + i] = {-b.x, b.y, b.z};
        }
        Vector3 q = kEye;
        rig.lid = unit(cross({0.f, 1.f, 0.f}, kLidOut));
        stand(q, rig.lid, p);
        return rig;
    }

}// namespace

DipperBody fauna::makeDipper(const DipperParams& params) {

    math::Rng dice(params.seed * 7919u + 29u);
    DipperBody it;

    const Build skin = skinOf(0.9f);
    Build plumage = growAll(contour(skin, dice, false), params.seed + 1u);
    math::Rng own(params.seed * 104729u + 71u);
    plumage.add(growAll(contour(skin, own, true), params.seed + 5u));
    const auto quills = wing();
    const auto small = sleeves(own);
    for (const bool left : {true, false}) {
        Build w = growAll(quills, params.seed + (left ? 2u : 3u));
        w.add(growAll(small, params.seed + (left ? 6u : 7u)));
        w.add(limbs());
        if (!left) w.flip();
        plumage.add(w);
    }
    plumage.add(growAll(tail(params.tail), params.seed + 4u));
    Build blinks = lidsOf();
    blinks.mirror();
    plumage.add(blinks);

    Build bare = legOf();
    Build lids = lidOf();
    std::fill(lids.hold.begin(), lids.hold.end(), Build::Hold{Rig::Head});
    bare.add(lids);
    bare.mirror();
    Build bill = billOf();
    std::fill(bill.hold.begin(), bill.hold.end(), Build::Hold{Rig::Head});
    bare.add(bill);
    Build eyes = eyeOf();
    std::fill(eyes.hold.begin(), eyes.hold.end(), Build::Hold{Rig::Head});
    eyes.mirror();

    it.skin = finish(skin, params);
    it.plumage = finish(std::move(plumage), params);
    it.bare = finish(std::move(bare), params);
    it.eyes = finish(std::move(eyes), params);
    it.rig = rigOf(quills, params);
    it.length = params.length;

    it.feather = MeshPhysicalMaterial::create();
    it.feather->vertexColors = true;
    it.feather->roughness = DipperBody::dry;
    it.feather->side = Side::Double;
    it.feather->translucency = 0.25f;// light gets through one that stands off
    it.horn = MeshPhysicalMaterial::create();
    it.horn->vertexColors = true;
    it.horn->roughness = 0.42f;
    it.eye = MeshPhysicalMaterial::create();
    it.eye->vertexColors = true;
    it.eye->roughness = 0.04f;
    return it;
}

std::vector<std::shared_ptr<Mesh>> DipperBody::meshes() const {

    std::vector<std::shared_ptr<Mesh>> all{Mesh::create(skin, feather), Mesh::create(plumage, feather), Mesh::create(bare, horn), Mesh::create(eyes, eye)};
    for (const auto& m : all) m->castShadow = m->receiveShadow = true;
    return all;
}
