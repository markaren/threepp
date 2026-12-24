#include "threepp/extras/fauna/Squirrel.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/pointcloud/MarchingCubes.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

using namespace threepp;
using namespace threepp::fauna;

// Everything below is in millimetres of a squirrel 200 long, head and body: z toward the nose, y up, x to its left. It is worked out for the left half and mirrored.

namespace {

    using Rig = SquirrelRig;
    using Weights = std::array<float, Rig::count>;

    constexpr float PI = math::PI;
    constexpr float kLength = 200.f;

    inline float mix(float a, float b, float t) { return a + (b - a) * t; }
    inline float saturate(float x) { return std::clamp(x, 0.f, 1.f); }
    inline float ramp(float from, float to, float x) {
        const float t = saturate((x - from) / (to - from));
        return t * t * (3.f - 2.f * t);
    }
    inline Vector3 mix(const Vector3& a, const Vector3& b, float t) { return a + (b - a) * t; }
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

    // ---------------------------------------------------------------- where the joints are

    const Vector3 kEye{9.9f, 85.5f, 92.f};
    constexpr float kEyeRadius = 4.5f;
    const Vector3 kEarRoot{9.8f, 93.5f, 72.f}, kEarUp = unit({0.34f, 0.92f, -0.18f});
    const Vector3 kTailRoot{0.f, 63.f, -82.f};
    constexpr float kTailLength = 174.f;// of its bones

    std::array<Vector3, Rig::count> joints() {
        std::array<Vector3, Rig::count> j;
        j[Rig::Pelvis] = {0.f, 64.f, -58.f};
        j[Rig::Loin] = {0.f, 69.f, -36.f};
        j[Rig::Back] = {0.f, 71.f, -8.f};
        j[Rig::Chest] = {0.f, 69.f, 20.f};
        j[Rig::Neck] = {0.f, 70.f, 46.f};
        j[Rig::Head] = {0.f, 80.f, 67.f};
        j[Rig::Jaw] = {0.f, 74.5f, 86.f};
        j[Rig::EarLeft] = kEarRoot;
        j[Rig::LidLeft] = kEye;
        j[Rig::ArmLeft] = {14.f, 53.f, 40.f};
        j[Rig::ForearmLeft] = {21.f, 31.f, 12.f};
        j[Rig::HandLeft] = {17.f, 7.f, 36.f};
        j[Rig::FingersLeft] = {17.f, 3.8f, 46.f};
        j[Rig::ThighLeft] = {13.f, 60.f, -60.f};
        j[Rig::ShankLeft] = {24.f, 39.f, -22.f};
        j[Rig::FootLeft] = {20.f, 11.f, -62.f};
        j[Rig::ToesLeft] = {21.f, 4.2f, -28.f};
        const auto mirror = [&](int from, int to) { j[static_cast<size_t>(to)] = Vector3(-j[static_cast<size_t>(from)].x, j[static_cast<size_t>(from)].y, j[static_cast<size_t>(from)].z); };
        mirror(Rig::EarLeft, Rig::EarRight), mirror(Rig::LidLeft, Rig::LidRight);
        for (int k = 0; k < 4; ++k) mirror(Rig::ArmLeft + k, Rig::ArmRight + k), mirror(Rig::ThighLeft + k, Rig::ThighRight + k);
        for (int k = 0; k < Rig::tail; ++k) j[static_cast<size_t>(Rig::Tail + k)] = kTailRoot + Vector3(0.f, 0.f, -kTailLength * static_cast<float>(k) / Rig::tail);
        // about the middle between the balls of its hind feet
        for (auto& p : j) p.z += 28.f;
        return j;
    }
    constexpr float kForward = 28.f;// what the joints were moved by, the shapes below are not

    // The bone of the other side.
    int across(int bone) {
        if (bone == Rig::EarLeft) return Rig::EarRight;
        if (bone == Rig::LidLeft) return Rig::LidRight;
        if (bone >= Rig::ArmLeft && bone < Rig::ArmRight) return bone + 4;
        if (bone >= Rig::ThighLeft && bone < Rig::ThighRight) return bone + 4;
        return bone;
    }

    // ---------------------------------------------------------------- the shape under the fur

    constexpr int kSpine = -1;// a part of the trunk, which bends with the bones it lies along

    // A round cone, or an ellipsoid when it has radii.
    struct Part {
        int bone;
        float blend;// how softly it runs into what is there already
        float reach;// how far its bone's hold runs into its neighbours
        Vector3 a, b;
        float ra = 0.f, rb = 0.f;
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
    Part cone(int bone, float blend, float reach, const Vector3& a, float ra, const Vector3& b, float rb) { return {bone, blend, reach, a, b, ra, rb, {}}; }
    Part ball(int bone, float blend, float reach, const Vector3& at, const Vector3& radii) { return {bone, blend, reach, at, at, 0.f, 0.f, radii}; }

    inline float join(float a, float b, float k) {
        const float h = std::max(k - std::abs(a - b), 0.f) / std::max(k, 1e-6f);
        return std::min(a, b) - 0.25f * h * h * k;
    }
    inline float cut(float a, float b, float k) { return -join(-a, b, k); }

    struct Paw {
        std::vector<Part> parts;
        std::vector<std::pair<Vector3, Vector3>> claws;// root and tip
    };

    Paw hand() {
        Paw p;
        p.parts = {cone(Rig::ForearmLeft, 0.f, 5.f, {18.4f, 14.f, 28.f}, 3.7f, {17.f, 7.f, 36.f}, 3.1f),
                   ball(Rig::HandLeft, 3.f, 4.f, {17.f, 4.5f, 41.f}, {4.4f, 2.6f, 5.8f}),
                   // the pads of the palm, and what is left of its thumb
                   ball(Rig::HandLeft, 1.2f, 3.f, {18.6f, 2.6f, 38.6f}, {1.9f, 1.6f, 2.1f}),
                   ball(Rig::HandLeft, 1.2f, 3.f, {15.2f, 2.6f, 38.8f}, {1.9f, 1.6f, 2.1f})};
        const float x[4] = {13.6f, 15.8f, 18.2f, 20.4f}, out[4] = {-2.4f, -0.7f, 0.8f, 2.8f}, length[4] = {9.f, 11.4f, 11.6f, 9.4f};
        for (int f = 0; f < 4; ++f) {
            const Vector3 root{x[f], 4.0f, 45.f - 0.25f * std::abs(out[f])}, mid{x[f] + 0.45f * out[f], 4.6f, root.z + 0.5f * length[f]}, tip{x[f] + out[f], 1.7f, root.z + length[f]};
            p.parts.push_back(cone(Rig::HandLeft, 1.2f, 2.f, root, 1.5f, mix(root, mid, 0.4f), 1.35f));
            p.parts.push_back(cone(Rig::FingersLeft, 1.0f, 2.f, mix(root, mid, 0.4f), 1.35f, mid, 1.3f));
            p.parts.push_back(cone(Rig::FingersLeft, 0.6f, 2.f, mid, 1.3f, tip, 1.15f));
            p.claws.emplace_back(tip + Vector3(0.f, 0.5f, 0.6f), tip + Vector3(0.35f * out[f], -1.5f, 4.6f));
        }
        return p;
    }

    Paw foot() {
        Paw p;
        p.parts = {cone(Rig::ShankLeft, 0.f, 6.f, {21.f, 19.f, -50.f}, 4.4f, {20.f, 11.f, -62.f}, 3.4f),
                   ball(Rig::FootLeft, 3.f, 5.f, {20.f, 7.4f, -65.f}, {3.5f, 4.6f, 4.4f}),
                   cone(Rig::FootLeft, 3.f, 5.f, {20.f, 8.2f, -61.f}, 3.7f, {20.8f, 5.f, -36.f}, 3.7f),
                   ball(Rig::FootLeft, 2.5f, 4.f, {21.f, 4.6f, -33.f}, {6.4f, 3.0f, 6.f})};
        const float x[5] = {15.6f, 18.1f, 20.7f, 23.2f, 25.6f}, z[5] = {-33.f, -29.6f, -28.8f, -29.2f, -32.f}, out[5] = {-3.2f, -1.4f, 0.1f, 1.7f, 4.f}, length[5] = {11.5f, 15.f, 16.f, 15.4f, 12.f};
        for (int f = 0; f < 5; ++f) {
            const Vector3 root{x[f], 4.3f, z[f]}, mid{x[f] + 0.5f * out[f], 5.4f, z[f] + 0.5f * length[f]}, tip{x[f] + out[f], 1.9f, z[f] + length[f]};
            p.parts.push_back(cone(Rig::ToesLeft, 1.4f, 3.f, root, 2.0f, mid, 1.65f));
            p.parts.push_back(cone(Rig::ToesLeft, 0.7f, 3.f, mid, 1.65f, tip, 1.35f));
            p.claws.emplace_back(tip + Vector3(0.f, 0.6f, 0.7f), tip + Vector3(0.3f * out[f], -1.6f, 5.4f));
        }
        return p;
    }

    std::vector<Part> trunk() {
        return {ball(kSpine, 0.f, 16.f, {0.f, 60.f, -56.f}, {24.f, 25.f, 28.f}),
                ball(kSpine, 14.f, 16.f, {0.f, 58.f, -26.f}, {25.f, 25.f, 36.f}),
                ball(kSpine, 14.f, 16.f, {0.f, 58.f, 14.f}, {21.5f, 24.f, 36.f}),
                ball(kSpine, 10.f, 14.f, {0.f, 62.f, 38.f}, {17.5f, 20.5f, 21.f}),
                cone(kSpine, 10.f, 14.f, {0.f, 67.f, 44.f}, 18.f, {0.f, 80.f, 72.f}, 13.6f),
                // the stump of the tail
                cone(Rig::Tail, 8.f, 9.f, {0.f, 63.f, -76.f}, 7.5f, {0.f, 63.f, -99.f}, 4.8f),
                // haunch, knee, calf
                cone(Rig::ThighLeft, 9.f, 13.f, {14.f, 56.f, -57.f}, 18.5f, {23.f, 41.f, -26.f}, 10.5f),
                cone(Rig::ShankLeft, 5.f, 10.f, {24.f, 38.f, -24.f}, 8.4f, {21.8f, 23.f, -45.f}, 5.8f),
                cone(Rig::ShankLeft, 3.f, 8.f, {21.8f, 23.f, -45.f}, 5.4f, {20.f, 11.f, -62.f}, 3.2f),
                // shoulder, elbow, wrist
                cone(Rig::ArmLeft, 9.f, 11.f, {14.f, 54.f, 37.f}, 12.f, {20.f, 33.f, 14.f}, 6.6f),
                cone(Rig::ForearmLeft, 4.f, 8.f, {21.f, 31.f, 13.f}, 5.4f, {17.f, 7.f, 36.f}, 2.9f)};
    }

    std::vector<Part> skull() {
        return {cone(kSpine, 0.f, 12.f, {0.f, 73.5f, 58.f}, 15.8f, {0.f, 80.f, 72.f}, 13.6f),
                ball(Rig::Head, 7.f, 10.f, {0.f, 84.5f, 79.f}, {14.6f, 13.6f, 18.f}),
                cone(Rig::Head, 7.f, 8.f, {0.f, 81.f, 88.f}, 11.6f, {0.f, 78.6f, 104.2f}, 5.9f),
                ball(Rig::Head, 6.f, 8.f, {8.2f, 77.f, 86.f}, {7.4f, 8.6f, 11.5f}),
                // the brow over the eye and the cheekbone under it
                ball(Rig::Head, 3.f, 6.f, {8.8f, 87.4f, 91.f}, {4.2f, 5.2f, 7.4f}),
                // the lip that carries the whiskers, split in the middle, and the nose
                ball(Rig::Head, 2.5f, 5.f, {2.9f, 75.2f, 103.6f}, {4.0f, 4.4f, 5.4f}),
                ball(Rig::Head, 1.6f, 4.f, {0.f, 79.2f, 109.2f}, {2.4f, 2.1f, 2.1f}),
                ball(Rig::Head, 0.8f, 4.f, {1.6f, 78.8f, 109.4f}, {1.2f, 1.3f, 1.5f}),
                cone(Rig::Jaw, 4.f, 6.f, {0.f, 72.4f, 84.f}, 8.6f, {0.f, 70.6f, 98.f}, 3.6f)};
    }

    float everything(const std::vector<Part>& parts, const Vector3& p) {
        float d = parts[0].distance(p);
        for (size_t i = 1; i < parts.size(); ++i) d = join(d, parts[i].distance(p), parts[i].blend);
        return d;
    }

    // The line between its lips, in height, at z; how far the mouth is cut in is the ramp beyond it.
    inline float lips(float z) { return mix(75.2f, 72.6f, saturate((z - 94.f) / 10.f)); }

    float head(const std::vector<Part>& parts, const Vector3& p) {
        float d = everything(parts, p);
        // the ear: a leaf of skin, hollow toward the front and the side, drawn out to a point
        {
            const Vector3 open = unit(Vector3(0.66f, 0.f, 0.75f) - kEarUp * Vector3(0.66f, 0.f, 0.75f).dot(kEarUp)), wide = cross(kEarUp, open), q = p - kEarRoot;
            const float v = q.dot(kEarUp), u = q.dot(wide), t = saturate((v + 4.f) / 26.f);
            const float half = 7.2f * std::pow(std::max(std::sin(PI * mix(0.24f, 1.f, t)), 0.f), 0.75f) + 0.3f;
            const float w = q.dot(open) - 0.10f * u * u + 1.6f - 0.004f * (v - 7.f) * (v - 7.f);
            const float edge = std::abs(u) - half, thick = std::abs(w) - mix(1.4f, 0.55f, t), end = std::max(v - 22.f, -6.f - v);
            const float ear = std::max({0.8f * edge, 0.8f * thick, end});
            d = join(d, ear, 2.6f);
        }
        // the eye's socket
        d = cut(d, (p - kEye).length() - (kEyeRadius + 0.15f), 0.8f);
        // the nostrils
        d = cut(d, (p - Vector3(1.5f, 78.9f, 111.f)).length() - 0.7f, 0.5f);
        // the mouth
        if (p.z > 94.f) d = cut(d, std::max(std::abs(p.y - lips(p.z)) - 0.55f * ramp(95.f, 99.f, p.z), 95.f - p.z), 0.4f);
        return d;
    }

    // ---------------------------------------------------------------- who holds what

    // Along the trunk each bone holds up to the middle of the next.
    void spine(Weights& w, float z, float share) {
        static constexpr std::array<int, 6> bones{Rig::Pelvis, Rig::Loin, Rig::Back, Rig::Chest, Rig::Neck, Rig::Head};
        static constexpr std::array<float, 6> middle{-62.f, -22.f, 6.f, 33.f, 57.f, 79.f};
        if (z <= middle.front()) w[static_cast<size_t>(bones.front())] += share;
        else if (z >= middle.back()) w[static_cast<size_t>(bones.back())] += share;
        else {
            for (size_t i = 0; i + 1 < middle.size(); ++i) {
                if (z > middle[i + 1]) continue;
                const float t = ramp(middle[i], middle[i + 1], z);
                w[static_cast<size_t>(bones[i])] += share * (1.f - t), w[static_cast<size_t>(bones[i + 1])] += share * t;
                break;
            }
        }
    }

    Weights weigh(const std::vector<Part>& parts, const Vector3& p) {
        Weights w{};
        float nearest = 1e9f;
        std::vector<float> d(parts.size());
        for (size_t i = 0; i < parts.size(); ++i) nearest = std::min(nearest, d[i] = parts[i].distance(p));
        for (size_t i = 0; i < parts.size(); ++i) {
            const float s = saturate(1.f - (d[i] - nearest) / parts[i].reach);
            if (s <= 0.f) continue;
            if (parts[i].bone == kSpine) spine(w, p.z, s * s);
            else w[static_cast<size_t>(parts[i].bone)] += s * s;
        }
        return w;
    }

    void normalize(Weights& w) {
        float sum = 0.f;
        for (const float f : w) sum += f;
        for (float& f : w) f /= std::max(sum, 1e-9f);
    }

    // ---------------------------------------------------------------- the skin

    struct Skin {
        std::vector<Vector3> position, normal, color;
        std::vector<Weights> weight;
        std::vector<unsigned int> index;

        void add(const Skin& other) {
            const auto from = static_cast<unsigned int>(position.size());
            position.insert(position.end(), other.position.begin(), other.position.end());
            normal.insert(normal.end(), other.normal.begin(), other.normal.end());
            color.insert(color.end(), other.color.begin(), other.color.end());
            weight.insert(weight.end(), other.weight.begin(), other.weight.end());
            for (const auto i : other.index) index.push_back(i + from);
        }
        void mirror() {
            Skin other = *this;
            for (auto& p : other.position) p.x = -p.x;
            for (auto& n : other.normal) n.x = -n.x;
            for (auto& w : other.weight) {
                Weights m{};
                for (int b = 0; b < Rig::count; ++b) m[static_cast<size_t>(across(b))] += w[static_cast<size_t>(b)];
                w = m;
            }
            for (size_t i = 0; i < other.index.size(); i += 3) std::swap(other.index[i + 1], other.index[i + 2]);
            add(other);
        }
    };

    template<class Distance, class Hold, class Keep>
    Skin wrap(const Vector3& from, const Vector3& to, float cell, const Distance& distance, const Hold& hold, const Keep& keep) {
        ScalarField f;
        f.cellSize = cell;
        f.origin = from;
        f.nx = static_cast<int>(std::ceil((to.x - from.x) / cell)) + 1;
        f.ny = static_cast<int>(std::ceil((to.y - from.y) / cell)) + 1;
        f.nz = static_cast<int>(std::ceil((to.z - from.z) / cell)) + 1;
        f.data.resize(static_cast<size_t>(f.nx) * static_cast<size_t>(f.ny) * static_cast<size_t>(f.nz));
        ThreadPool::shared().parallelFor(0, f.nz, [&](int z) {
            size_t i = static_cast<size_t>(z) * static_cast<size_t>(f.nx) * static_cast<size_t>(f.ny);
            for (int y = 0; y < f.ny; ++y)
                for (int x = 0; x < f.nx; ++x) f.data[i++] = -distance(from + Vector3(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)) * cell);
        });
        const IsoMesh mesh = marchingCubes(f, 0.f);

        Skin s;
        std::unordered_map<std::uint64_t, unsigned int> known;
        const auto vertex = [&](size_t i) {
            const Vector3& p = mesh.positions[i];
            const auto key = [&](float v, float o) { return static_cast<std::uint64_t>(std::llround((v - o) / cell * 512.f)) & 0x1fffffu; };
            const std::uint64_t k = key(p.x, from.x) | key(p.y, from.y) << 21 | key(p.z, from.z) << 42;
            const auto [at, fresh] = known.try_emplace(k, static_cast<unsigned int>(s.position.size()));
            if (fresh) {
                s.position.push_back(p);
                Vector3 n = mesh.normals[i];
                if (p.x < 1e-4f) n = unit({0.f, n.y, n.z});// the two halves meet here
                s.normal.push_back(n);
            }
            return at->second;
        };
        for (size_t i = 0; i < mesh.positions.size(); i += 3) {
            if (!keep((mesh.positions[i] + mesh.positions[i + 1] + mesh.positions[i + 2]) * (1.f / 3.f))) continue;
            const auto a = vertex(i), b = vertex(i + 1), c = vertex(i + 2);
            if (a != b && b != c && c != a) s.index.insert(s.index.end(), {a, b, c});
        }
        s.weight.resize(s.position.size());
        ThreadPool::shared().parallelFor(0, static_cast<int>(s.position.size()), [&](int i) {
            s.weight[static_cast<size_t>(i)] = hold(s.position[static_cast<size_t>(i)]);
            normalize(s.weight[static_cast<size_t>(i)]);
        });
        s.color.assign(s.position.size(), {});
        return s;
    }

    // ---------------------------------------------------------------- the coat

    struct Coat {
        float length = 0.f, width = 0.4f;// of a hair
        float cover = 3.f;               // how many times over they hide the skin
        float lift = 0.45f;              // off the skin at the root (rad)
        Vector3 root, middle, tip;       // colours
        Vector3 flow;                    // the way it lies
    };

    struct Palette {
        Vector3 back, flank, limb, belly, face, ring, ear, tail, tailTip, dark, skin;
        float winter;

        explicit Palette(float w, math::Rng& dice): winter(w) {
            const float own = dice.nextFloat(-1.f, 1.f);// some are darker than others
            const auto tone = [&](const Vector3& c) { return c * (1.f + 0.12f * own); };
            // Paler and duller than the coat looks: light goes from hair to hair and takes up more of their colour each time.
            back = tone(mix(rgb(127, 79, 50), rgb(109, 97, 87), ramp(0.f, 1.f, w)));
            flank = tone(mix(rgb(152, 94, 56), rgb(129, 112, 97), ramp(0.1f, 1.1f, w)));
            limb = tone(mix(rgb(162, 99, 58), rgb(152, 95, 61), w));
            belly = rgb(226, 219, 207);
            face = tone(mix(rgb(142, 94, 60), rgb(128, 104, 84), ramp(0.f, 1.f, w)));
            ring = rgb(196, 168, 134);
            ear = tone(rgb(102, 63, 42));
            tail = tone(mix(rgb(115, 66, 42), rgb(90, 61, 47), w));
            tailTip = tone(mix(rgb(170, 106, 64), rgb(148, 106, 74), w));
            dark = rgb(38, 26, 20);
            skin = rgb(150, 112, 98);
        }
    };

    // The coat at a place on the left half (x >= 0) with the skin's normal and the bones that hold it.
    Coat coat(const Vector3& p, const Vector3& n, const Weights& w, const Palette& c) {
        const auto of = [&](int bone) { return w[static_cast<size_t>(bone)]; };
        const float ear = of(Rig::EarLeft), head = of(Rig::Head) + of(Rig::Jaw), arm = of(Rig::ArmLeft), forearm = of(Rig::ForearmLeft), hand = of(Rig::HandLeft), fingers = of(Rig::FingersLeft);
        const float thigh = of(Rig::ThighLeft), shank = of(Rig::ShankLeft), foot = of(Rig::FootLeft), toes = of(Rig::ToesLeft), tail = of(Rig::Tail);
        const float body = of(Rig::Pelvis) + of(Rig::Loin) + of(Rig::Back) + of(Rig::Chest) + of(Rig::Neck);
        const float longer = mix(0.92f, 1.22f, c.winter);

        // The way it lies: tailward on the trunk, down the limbs, away from the nose on the head.
        static const auto j = [] { auto at = joints(); for (auto& q : at) q.z -= kForward; return at; }();
        const auto along = [&](int a, int b) { return unit(j[static_cast<size_t>(b)] - j[static_cast<size_t>(a)]); };
        const Vector3 away = unit(p - Vector3(0.f, 78.f, 114.f));
        Vector3 flow = Vector3(0.f, -0.18f, -1.f) * (body + tail) + unit(away + Vector3(0.f, 0.f, -0.8f)) * head + kEarUp * (3.f * ear);
        flow += unit(along(Rig::ArmLeft, Rig::ForearmLeft) + Vector3(0.f, 0.f, -0.35f)) * arm + unit(along(Rig::ForearmLeft, Rig::HandLeft) + Vector3(0.f, 0.f, -0.25f)) * forearm + Vector3(0.f, 0.f, 1.f) * (hand + fingers);
        flow += unit(along(Rig::ThighLeft, Rig::ShankLeft) + Vector3(0.f, -0.5f, -1.05f)) * thigh + along(Rig::ShankLeft, Rig::FootLeft) * shank + Vector3(0.f, 0.f, 1.f) * (foot + toes);

        // How deep in the white of the underside it is: throat, breast, belly, the insides of the limbs.
        const float under = ramp(0.42f, 0.88f, -n.y) * (body + 0.6f * thigh + 0.5f * arm);
        const float breast = ramp(24.f, 40.f, p.z) * ramp(72.f, 58.f, p.y + 0.9f * std::abs(p.x)) * ramp(-0.35f, 0.35f, n.z - n.y) * body;
        const float throat = head * ramp(76.f, 70.f, p.y) * ramp(104.f, 97.f, p.z);
        const float inner = ramp(0.25f, 0.8f, -n.x) * (thigh + 0.7f * arm + 0.35f * shank);
        const float edge = 0.10f * noise(p, 0.16f, 3.f);
        const float white = ramp(0.34f, 0.60f, std::max({under, breast, throat, inner}) + edge);
        const float warm = ramp(0.05f, 0.34f, std::max({under, breast, inner}) + edge) * (1.f - white);// the red line along the flank

        Coat h;
        const float muzzle = head * ramp(90.f, 103.f, p.z), cheek = head * ramp(90.f, 77.f, p.z);
        h.length = longer * (11.5f * body + 10.f * tail + 11.5f * thigh + 7.5f * arm + 4.6f * shank + 4.2f * forearm) + 1.9f * hand + 1.3f * fingers + 2.3f * foot + 1.7f * toes + 2.4f * ear;
        h.length += head * mix(mix(4.2f, 6.8f, cheek), 1.7f, ramp(0.f, 1.f, muzzle));
        h.length *= 1.f - 0.15f * white;
        const float round = (p - kEye).length() - kEyeRadius;// short round the eye
        h.length *= mix(0.30f, 1.f, ramp(0.4f, 6.f, round));
        h.width = mix(0.20f, 0.35f, ramp(1.5f, 9.f, h.length));
        h.lift = mix(0.42f, 0.30f, head);
        h.cover = 2.9f;
        // Bare: the nose, the lips, the rim of the eye, the pads, the hollow of the ear.
        float bare = head * std::max({ramp(107.2f, 108.4f, p.z) * ramp(76.f, 77.6f, p.y), p.z > 98.f ? ramp(0.9f, 0.5f, std::abs(p.y - lips(p.z))) : 0.f, ramp(0.45f, 0.15f, round)});
        bare = std::max(bare, (hand + fingers + foot + toes) * ramp(0.35f, 0.7f, -n.y));
        const Vector3 open = unit(Vector3(0.66f, 0.f, 0.75f));
        const float hollow = ear * ramp(0.2f, 0.7f, n.dot(open));
        h.cover *= (1.f - bare) * (1.f - 0.5f * hollow);

        Vector3 colour = c.back * body + c.tail * tail + mix(c.back, c.limb, 0.45f) * thigh + mix(c.flank, c.limb, 0.55f) * arm + c.limb * (shank + forearm + hand + fingers + foot + toes) + c.ear * ear;
        colour += mix(c.face, mix(c.face, c.flank, 0.5f), ramp(80.f, 74.f, p.y)) * head;
        colour = mix(colour, c.flank, 0.75f * body * ramp(0.72f, 0.1f, n.y));
        colour = mix(colour, mix(c.limb, c.flank, 0.3f), 0.8f * warm);
        colour = mix(colour, c.belly, white);
        // a pale ring round the eye, wider behind and below it
        colour = mix(colour, c.ring, 0.75f * head * ramp(2.3f, 0.9f, round + 0.06f * (p.y - kEye.y) + 0.10f * (p.z - kEye.z)));
        // a pale upper lip and chin
        colour = mix(colour, c.belly, 0.6f * head * ramp(77.f, 73.5f, p.y) * ramp(94.f, 100.f, p.z));
        colour = mix(colour, mix(c.skin, c.ring, 0.5f) * mix(0.45f, 1.f, ramp(0.f, 16.f, (p - kEarRoot).dot(kEarUp))), 0.75f * hollow);
        const float banded = (1.f - white) * (body + thigh + 0.7f * head + 0.5f * arm);
        h.root = mix(colour * 0.60f, rgb(92, 84, 82) * 0.8f, 0.5f * white);
        h.middle = colour * mix(1.f, 0.88f, banded);
        h.tip = colour * mix(1.05f, 1.20f, banded);
        h.flow = flow;
        return h;
    }

    struct Hairs {
        std::vector<float> position, normal, uv, color, index, weight;
        std::vector<unsigned int> triangles;

        // A blade through `line`, broadest at the second point and running out at the last, facing the way of `out`.
        void blade(const std::array<Vector3, 4>& line, int points, float width, float roll, const Vector3& shade, const Vector3& out, const std::array<Vector3, 4>& colors, const std::array<std::pair<int, float>, 4>& bones) {
            const auto first = static_cast<unsigned int>(position.size() / 3);
            const Vector3 way = unit(line[static_cast<size_t>(points - 1)] - line[0]);
            Vector3 side = unit(cross(out, way), {1.f, 0.f, 0.f});
            side = side * std::cos(roll) + cross(way, side) * std::sin(roll);
            if (cross(way, side).dot(shade) < 0.f) side = side * -1.f;
            // not on edge to its own light
            for (int k = 0; k + 1 < points; ++k) {
                const auto i = static_cast<size_t>(k);
                if (cross(unit(line[i + 1] - line[i]), side).dot(shade) < 0.12f) {
                    side = unit(cross(shade, way), side);
                    break;
                }
            }
            const auto put = [&](const Vector3& p, int k, float u) {
                position.insert(position.end(), {p.x, p.y, p.z});
                normal.insert(normal.end(), {shade.x, shade.y, shade.z});
                uv.insert(uv.end(), {u, 1.f - static_cast<float>(k) / static_cast<float>(points - 1)});
                const Vector3& c = colors[static_cast<size_t>(k)];
                color.insert(color.end(), {saturate(c.x), saturate(c.y), saturate(c.z)});
                for (const auto& [b, share] : bones) index.push_back(static_cast<float>(b)), weight.push_back(share);
            };
            for (int k = 0; k + 1 < points; ++k) {
                const float half = 0.5f * width * (k == 0 ? 0.75f : (k == 1 ? 1.f : 0.72f));
                put(line[static_cast<size_t>(k)] - side * half, k, 0.f);
                put(line[static_cast<size_t>(k)] + side * half, k, 1.f);
            }
            put(line[static_cast<size_t>(points - 1)], points - 1, 0.5f);
            // wound so that `shade` is in front: way x side
            for (int k = 0; k + 2 < points; ++k) {
                const unsigned int a = first + 2u * static_cast<unsigned int>(k);
                triangles.insert(triangles.end(), {a, a + 2, a + 1, a + 1, a + 2, a + 3});
            }
            const unsigned int a = first + 2u * static_cast<unsigned int>(points - 2);
            triangles.insert(triangles.end(), {a, a + 2, a + 1});
        }
    };

    std::array<std::pair<int, float>, 4> strongest(const Weights& w) {
        std::array<std::pair<int, float>, 4> best{};
        for (int b = 0; b < Rig::count; ++b) {
            std::pair<int, float> one{b, w[static_cast<size_t>(b)]};
            for (auto& at : best) {
                if (one.second > at.second) std::swap(one, at);
            }
        }
        float sum = 0.f;
        for (const auto& [b, share] : best) sum += share;
        for (auto& [b, share] : best) share /= std::max(sum, 1e-9f);
        return best;
    }

    // Two neighbours along the tail at `s`, 0 at its root and 1 at its tip.
    Weights alongTail(float s) {
        Weights w{};
        const float at = s * Rig::tail - 0.5f;
        if (at < 0.f) {
            w[Rig::Pelvis] = -at, w[Rig::Tail] = 1.f + at;
            return w;
        }
        const int k = std::min(static_cast<int>(at), Rig::tail - 1), next = std::min(k + 1, Rig::tail - 1);
        const float t = at - static_cast<float>(k);
        w[static_cast<size_t>(Rig::Tail + k)] += 1.f - t;
        w[static_cast<size_t>(Rig::Tail + next)] += t;
        return w;
    }

    struct Fineness {
        float trunk, head, paw;   // cells of the skin (mm)
        float share, broader;     // of the finest level's hairs, and how much broader each is
        int points;               // along a hair
    };
    constexpr std::array<Fineness, 4> kLevels{{{1.7f, 0.62f, 0.45f, 1.f, 1.f, 3}, {2.6f, 1.1f, 0.8f, 0.42f, 1.75f, 3}, {4.f, 1.8f, 1.4f, 0.16f, 3.0f, 2}, {6.f, 3.f, 2.2f, 0.045f, 6.0f, 2}}};

    // A tapering tube of four or six sides along a line, for a claw or a tooth.
    void tube(Skin& s, const std::vector<Vector3>& line, const std::vector<float>& radius, const Vector3& color, int bone, int sides = 6) {
        const auto first = static_cast<unsigned int>(s.position.size());
        for (size_t k = 0; k < line.size(); ++k) {
            const Vector3 way = unit(line[std::min(k + 1, line.size() - 1)] - line[k > 0 ? k - 1 : 0]);
            const Vector3 a = unit(cross(way, {1.f, 0.f, 0.f}), {0.f, 1.f, 0.f}), b = cross(way, a);
            for (int i = 0; i < sides; ++i) {
                const float t = 2.f * PI * static_cast<float>(i) / static_cast<float>(sides);
                const Vector3 n = a * std::cos(t) + b * std::sin(t);
                s.position.push_back(line[k] + n * radius[k]), s.normal.push_back(n), s.color.push_back(color);
                Weights w{};
                w[static_cast<size_t>(bone)] = 1.f;
                s.weight.push_back(w);
            }
        }
        const auto n = static_cast<unsigned int>(sides);
        for (unsigned int k = 0; k + 1 < line.size(); ++k) {
            for (unsigned int i = 0; i < n; ++i) {
                const unsigned int a = first + k * n + i, b = first + k * n + (i + 1) % n;
                s.index.insert(s.index.end(), {a, b, a + n, b, b + n, a + n});
            }
        }
    }

    // Part of a ball, from the pole along `up` down to `down` radians from it.
    void cap(Skin& s, const Vector3& at, float radius, const Vector3& up, float down, const Vector3& color, int bone, int rings, int sides) {
        const auto first = static_cast<unsigned int>(s.position.size());
        const Vector3 a = unit(cross(up, {0.f, 0.f, 1.f}), {1.f, 0.f, 0.f}), b = cross(up, a);
        for (int r = 0; r <= rings; ++r) {
            const float t = down * static_cast<float>(r) / static_cast<float>(rings);
            for (int i = 0; i < sides; ++i) {
                const float u = 2.f * PI * static_cast<float>(i) / static_cast<float>(sides);
                const Vector3 n = up * std::cos(t) + (a * std::cos(u) + b * std::sin(u)) * std::sin(t);
                s.position.push_back(at + n * radius), s.normal.push_back(n), s.color.push_back(color);
                Weights w{};
                w[static_cast<size_t>(bone)] = 1.f;
                s.weight.push_back(w);
            }
        }
        const auto n = static_cast<unsigned int>(sides);
        for (unsigned int r = 0; r < static_cast<unsigned int>(rings); ++r) {
            for (unsigned int i = 0; i < n; ++i) {
                const unsigned int p = first + r * n + i, q = first + r * n + (i + 1) % n;
                if (r > 0) s.index.insert(s.index.end(), {p, p + n, q});
                s.index.insert(s.index.end(), {q, p + n, q + n});
            }
        }
    }

    std::shared_ptr<BufferGeometry> finish(std::vector<float> position, std::vector<float> normal, std::vector<float> uv, std::vector<float> color, std::vector<float> index, std::vector<float> weight, const std::vector<unsigned int>& triangles, float scale) {
        for (size_t i = 0; i < position.size(); i += 3) position[i] *= scale, position[i + 1] *= scale, position[i + 2] = (position[i + 2] + kForward) * scale;
        auto g = BufferGeometry::create();
        g->setIndex(triangles);
        g->setAttribute("position", FloatBufferAttribute::create(position, 3));
        g->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
        if (!uv.empty()) g->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        g->setAttribute("color", FloatBufferAttribute::create(color, 3));
        g->setAttribute("skinIndex", FloatBufferAttribute::create(index, 4));
        g->setAttribute("skinWeight", FloatBufferAttribute::create(weight, 4));
        return g;
    }
    std::shared_ptr<BufferGeometry> finish(const Skin& s, float scale) {
        std::vector<float> position, normal, color, index, weight;
        for (size_t i = 0; i < s.position.size(); ++i) {
            position.insert(position.end(), {s.position[i].x, s.position[i].y, s.position[i].z});
            normal.insert(normal.end(), {s.normal[i].x, s.normal[i].y, s.normal[i].z});
            color.insert(color.end(), {s.color[i].x, s.color[i].y, s.color[i].z});
            for (const auto& [b, share] : strongest(s.weight[i])) index.push_back(static_cast<float>(b)), weight.push_back(share);
        }
        return finish(std::move(position), std::move(normal), {}, std::move(color), std::move(index), std::move(weight), s.index, scale);
    }

    // The skin in as few triangles as it takes to stay within `off` (m) of it, at rest and with every joint bent.
    std::shared_ptr<BufferGeometry> thinned(const BufferGeometry& skin, const std::array<Vector3, SquirrelRig::count>& rest, float off) {
        const auto &position = skin.getAttribute<float>("position")->array(), &index = skin.getAttribute<float>("skinIndex")->array(), &weight = skin.getAttribute<float>("skinWeight")->array();
        const auto posed = skin.clone();
        for (const Vector3& axis : {Vector3{1.f, 0.f, 0.f}, Vector3{0.f, 1.f, 0.f}}) {
            std::vector<float> bent;
            for (size_t i = 0; i < position.size() / 3; ++i) {
                const Vector3 at{position[3 * i], position[3 * i + 1], position[3 * i + 2]};
                Vector3 to;
                for (size_t k = 0; k < 4; ++k) {
                    const auto bone = static_cast<size_t>(index[4 * i + k]);
                    // Every other joint one way and the rest the other.
                    to += (rest[bone] + (at - rest[bone]).applyAxisAngle(axis, bone % 2 == 0 ? 0.3f : -0.3f)) * weight[4 * i + k];
                }
                bent.insert(bent.end(), {to.x, to.y, to.z});
            }
            posed->getOrCreateMorphAttribute("position")->emplace_back(FloatBufferAttribute::create(bent, 3));
        }
        const auto thin = skin.clone();
        thin->setIndex(thinnedIndex(*posed, off));
        return thinGeometry(*thin, 0.f);// without the vertices that are left over
    }

    // The skin of one level with all that sits in it but the eyes.
    Skin skinOf(const Fineness& f, const Palette& colours, Skin* furred) {
        const auto body = trunk(), face = skull();
        const Paw front = hand(), back = foot();
        const auto anything = [](const Vector3&) { return true; };
        Skin all = wrap({0.f, 4.f, -108.f}, {44.f, 98.f, 84.f}, f.trunk, [&](const Vector3& p) { return everything(body, p); }, [&](const Vector3& p) { return weigh(body, p); }, anything);
        all.add(wrap({0.f, 56.f, 56.f}, {25.f, 124.f, 121.f}, f.head, [&](const Vector3& p) { return head(face, p); },
                     [&](const Vector3& p) {
                         Weights w = weigh(face, p);
                         const float v = (p - kEarRoot).dot(kEarUp), ear = ramp(-1.f, 6.f, v) * ramp(5.f, 7.f, p.x) * ramp(90.f, 84.f, p.z);
                         for (float& x : w) x *= 1.f - ear;
                         float sum = 0.f;
                         for (const float x : w) sum += x;
                         w[Rig::EarLeft] += ear > 0.f ? ear * std::max(sum, 1e-3f) / std::max(1.f - ear, 1e-3f) : 0.f;
                         // The lips part cleanly.
                         if (p.z > 95.f && p.y < 80.f) {
                             const float lower = mix(w[Rig::Jaw] / std::max(w[Rig::Jaw] + w[Rig::Head], 1e-6f), p.y < lips(p.z) ? 1.f : 0.f, ramp(95.f, 99.f, p.z)), both = w[Rig::Jaw] + w[Rig::Head];
                             w[Rig::Jaw] = lower * both, w[Rig::Head] = (1.f - lower) * both;
                         }
                         return w;
                     },
                     [](const Vector3& p) { return p.z > 64.f; }));
        all.add(wrap({8.f, -1.f, 24.f}, {27.f, 20.f, 62.f}, f.paw, [&](const Vector3& p) { return everything(front.parts, p); }, [&](const Vector3& p) { return weigh(front.parts, p); }, [](const Vector3& p) { return p.y < 13.f; }));
        all.add(wrap({9.f, -1.f, -74.f}, {34.f, 26.f, -8.f}, f.paw * 1.1f, [&](const Vector3& p) { return everything(back.parts, p); }, [&](const Vector3& p) { return weigh(back.parts, p); }, [](const Vector3& p) { return p.y < 17.f; }));
        // What shows between the hairs is their own colour in the shade; where there are none, skin.
        for (size_t i = 0; i < all.position.size(); ++i) {
            const Vector3& p = all.position[i];
            const Coat h = coat(p, all.normal[i], all.weight[i], colours);
            const float bare = ramp(1.6f, 0.3f, h.cover), mouth = p.z > 97.f && p.z < 108.f ? ramp(0.8f, 0.4f, std::abs(p.y - lips(p.z))) : 0.f;
            Vector3 c = mix(h.root * 0.8f, colours.skin, bare);
            if (p.z > 107.3f && p.y > 76.f) c = rgb(74, 48, 43);// the nose
            c = mix(c, rgb(26, 18, 16), ramp(0.6f, 0.15f, (p - kEye).length() - kEyeRadius));// the rim of the eye
            all.color[i] = mix(c, rgb(70, 34, 30), mouth);
        }
        if (furred) *furred = all;
        for (const Paw* paw : {&front, &back}) {
            const int bone = paw == &front ? Rig::FingersLeft : Rig::ToesLeft;
            for (const auto& [root, tip] : paw->claws) {
                const Vector3 mid = mix(root, tip, 0.5f) + Vector3(0.f, 0.75f, 0.f);
                tube(all, {root, mid, mix(mid, tip, 0.7f), tip}, {0.8f, 0.6f, 0.3f, 0.04f}, rgb(58, 46, 40), bone, 5);
            }
        }
        // the front teeth, long and orange
        tube(all, {{0.85f, 76.f, 101.5f}, {0.85f, 73.6f, 103.4f}, {0.8f, 71.2f, 103.f}}, {0.85f, 0.85f, 0.5f}, rgb(214, 142, 62), Rig::Head, 5);
        tube(all, {{0.75f, 69.5f, 97.f}, {0.75f, 71.4f, 100.f}, {0.7f, 73.2f, 101.4f}}, {0.8f, 0.75f, 0.45f}, rgb(220, 160, 90), Rig::Jaw, 5);
        // The lid, drawn back over the ball until it blinks.
        cap(all, kEye, kEyeRadius + 0.25f, unit({-0.42f, 0.80f, -0.42f}), 1.05f, mix(colours.face, colours.ring, 0.4f), Rig::LidLeft, 6, 18);
        all.mirror();
        return all;
    }

    Hairs furOf(const Fineness& f, Skin skin, const Palette& colours, math::Rng dice) {
        skin.mirror();
        Hairs hairs;
        const auto strand = [&](const Vector3& root, const Vector3& n, const Weights& w, const Coat& h, bool left) {
            // Neighbours lean together: the coat parts into locks.
            Vector3 flow = h.flow;
            if (!left) flow.x = -flow.x;
            const Vector3 lock{noise(root, 0.17f, 11.f), noise(root, 0.17f, 23.f), noise(root, 0.17f, 37.f)}, stray{dice.nextFloat(-1.f, 1.f), dice.nextFloat(-1.f, 1.f), dice.nextFloat(-1.f, 1.f)};
            flow = unit(flow, {0.f, 0.f, -1.f}) + lock * 0.30f + stray * 0.17f;
            flow = unit(flow - n * flow.dot(n), cross(n, {1.f, 0.f, 0.f}));
            const float length = h.length * dice.nextFloat(0.72f, 1.18f), lift = h.lift * dice.nextFloat(0.6f, 1.45f), width = h.width * f.broader * dice.nextFloat(0.8f, 1.2f);
            const auto at = [&](float up) { return flow * std::cos(up) + n * std::sin(up); };
            std::array<Vector3, 4> line, color;
            line[0] = root - n * 0.3f;
            line[1] = root + at(1.35f * lift) * (0.5f * length);
            line[2] = line[1] + at(0.55f * lift) * (0.5f * length);
            if (f.points == 2) line[1] = line[2];
            const float tone = dice.nextFloat(0.78f, 1.20f);
            const float pale = dice.nextFloat() < 0.3f ? 1.25f : 0.92f;// some end in a light tip, the rest darker
            color[0] = h.root * tone, color[1] = h.middle * tone, color[2] = h.tip * (tone * pale);
            if (f.points == 2) color[0] = mix(h.root, h.middle, 0.6f) * tone, color[1] = h.middle * tone;
            const Vector3 shade = unit(n + stray * 0.22f + lock * 0.35f + flow * 0.12f);
            hairs.blade(line, f.points, width, dice.nextFloat(-0.7f, 0.7f), shade, n, color, strongest(w));
        };
        // All over the skin, as many to a place as it takes to cover it.
        float owed = 0.f;
        for (size_t t = 0; t < skin.index.size(); t += 3) {
            const std::array<size_t, 3> v{skin.index[t], skin.index[t + 1], skin.index[t + 2]};
            const Vector3 &a = skin.position[v[0]], &b = skin.position[v[1]], &c = skin.position[v[2]];
            const float area = 0.5f * cross(b - a, c - a).length();
            const bool left = a.x + b.x + c.x >= 0.f;
            const auto local = [&](float u, float s) {
                const float r = 1.f - u - s;
                Vector3 p = a * r + b * u + c * s, n = unit(skin.normal[v[0]] * r + skin.normal[v[1]] * u + skin.normal[v[2]] * s);
                Weights w{};
                for (size_t k = 0; k < w.size(); ++k) w[k] = skin.weight[v[0]][k] * r + skin.weight[v[1]][k] * u + skin.weight[v[2]][k] * s;
                return std::tuple{p, n, w};
            };
            const auto wear = [&](Vector3 p, Vector3 n, const Weights& w) {
                if (left) return coat(p, n, w, colours);
                p.x = -p.x, n.x = -n.x;
                Weights m{};
                for (int k = 0; k < Rig::count; ++k) m[static_cast<size_t>(k)] = w[static_cast<size_t>(across(k))];
                return coat(p, n, m, colours);
            };
            const auto [p0, n0, w0] = local(1.f / 3.f, 1.f / 3.f);
            const Coat mean = wear(p0, n0, w0);
            if (mean.cover < 0.05f || mean.length < 0.3f) continue;
            owed += f.share * area * mean.cover / (0.6f * mean.length * mean.width);
            for (; owed >= 1.f; owed -= 1.f) {
                float u = dice.nextFloat(), s = dice.nextFloat();
                if (u + s > 1.f) u = 1.f - u, s = 1.f - s;
                const auto [p, n, w] = local(u, s);
                strand(p, n, w, wear(p, n, w), left);
            }
        }

        // The tail: long hairs all round it, longest to the sides, each bent back toward the tip.
        const float longer = mix(0.86f, 1.1f, colours.winter);
        // The coarse ones are single triangles, half the area of a hair and more root than tip: broader and paler for it.
        const bool single = f.points == 2;
        const float broader = f.broader * (single ? (f.share < 0.1f ? 2.6f : 1.9f) : 1.f), rooted = single ? 0.85f : 0.55f;
        const int count = static_cast<int>(36000.f * f.share), under = static_cast<int>(9000.f * f.share);
        for (int i = 0; i < count + under; ++i) {
            const bool down = i >= count;// the short ones that hide its middle
            const float s = down ? dice.nextFloat(0.02f, 1.f) : std::pow(dice.nextFloat(), 0.86f), round = dice.nextFloat(0.f, 2.f * PI);
            const float turn = round + 0.30f * std::sin(2.f * round);// more of them to the sides
            const Vector3 out{std::cos(turn), std::sin(turn), 0.f}, back{0.f, 0.f, -1.f};
            const Vector3 axis = kTailRoot + back * (s * kTailLength);
            const float core = mix(5.2f, 1.6f, s);
            const Vector3 root = axis + out * core;
            const float beside = std::abs(out.x), end = ramp(0.86f, 1.f, s);
            float length = down ? 9.f : longer * mix(12.f, 45.f, ramp(0.f, 0.36f, s)) * mix(0.66f, 1.f, beside) * mix(1.f, 0.82f, end);
            length *= dice.nextFloat(0.62f, 1.12f);
            const float lock = noise({6.f * out.x, 6.f * out.y, s * kTailLength}, 0.22f, 51.f), open = (down ? 0.75f : mix(1.05f, 0.34f, end)) + 0.42f * lock + dice.nextFloat(-0.12f, 0.12f);
            const float yaw = 0.35f * noise({9.f * out.x, 9.f * out.y, s * kTailLength}, 0.20f, 77.f) + dice.nextFloat(-0.10f, 0.10f);
            const Vector3 around = cross(back, out);
            const auto at = [&](float a) { return unit(back * std::cos(a) + (out + around * yaw) * std::sin(a)); };
            std::array<Vector3, 4> line, color;
            const int points = down ? std::min(3, f.points) : f.points + (f.points == 3 ? 1 : 0);
            line[0] = root - out * 0.5f;
            const float piece = length / static_cast<float>(points - 1);
            for (int k = 1; k < points; ++k) line[static_cast<size_t>(k)] = line[static_cast<size_t>(k - 1)] + at(open * mix(1.12f, 0.62f, static_cast<float>(k - 1) / 2.f)) * piece;
            const float tone = dice.nextFloat(0.75f, 1.22f), red = dice.nextFloat();
            const Vector3 mid = mix(colours.tail, colours.tailTip, 0.45f * red), top = mix(colours.tailTip, colours.tail, 0.35f * red);
            for (int k = 0; k < points; ++k) {
                const float t = static_cast<float>(k) / static_cast<float>(points - 1);
                color[static_cast<size_t>(k)] = (t < 0.5f ? mix(colours.tail * rooted, mid, 2.f * t) : mix(mid, top, 2.f * t - 1.f)) * tone;
            }
            const Vector3 shade = unit(out + back * 0.25f + Vector3(dice.nextFloat(-1.f, 1.f), dice.nextFloat(-1.f, 1.f), dice.nextFloat(-1.f, 1.f)) * 0.25f + around * (0.6f * yaw));
            hairs.blade(line, points, (down ? 0.42f : 0.38f) * broader * dice.nextFloat(0.8f, 1.2f), dice.nextFloat(-0.9f, 0.9f), shade, out, color, strongest(alongTail(s)));
        }

        for (const float side : {1.f, -1.f}) {
            const auto over = [&](Vector3 p) { p.x *= side; return p; };
            const int earBone = side > 0.f ? Rig::EarLeft : Rig::EarRight;
            Weights ear{}, headOnly{};
            ear[static_cast<size_t>(earBone)] = 1.f, headOnly[Rig::Head] = 1.f;
            // The tufts of the ears.
            const float tall = mix(7.f, 30.f, ramp(0.f, 0.9f, colours.winter));
            const Vector3 wide = cross(kEarUp, unit(Vector3(0.66f, 0.f, 0.75f)));
            const int tufts = static_cast<int>(mix(260.f, 620.f, colours.winter) * std::max(f.share, 0.08f));
            for (int i = 0; i < tufts; ++i) {
                const float v = dice.nextFloat(13.f, 25.5f), u = dice.nextFloat(-1.f, 1.f) * mix(5.f, 0.8f, (v - 13.f) / 12.5f);
                const Vector3 root = kEarRoot + kEarUp * v + wide * u + unit(Vector3(-0.66f, 0.f, -0.75f)) * 0.6f;
                const Vector3 way = unit(kEarUp + wide * (0.05f * u + dice.nextFloat(-0.10f, 0.10f)) + Vector3(0.f, 0.f, -0.12f) + Vector3(dice.nextFloat(-0.07f, 0.07f), 0.f, dice.nextFloat(-0.07f, 0.07f)));
                const float length = tall * dice.nextFloat(0.55f, 1.f) * mix(0.55f, 1.f, (v - 13.f) / 12.5f), tone = dice.nextFloat(0.7f, 1.2f);
                std::array<Vector3, 4> line, color;
                line[0] = over(root), line[1] = over(root + way * (0.5f * length)), line[2] = over(root + way * (0.5f * length) + unit(way + Vector3(0.f, 0.f, -0.16f)) * (0.5f * length));
                if (f.points == 2) line[1] = line[2];
                const Vector3 dark = mix(colours.ear, colours.dark, 0.55f);
                color[0] = colours.ear * (0.6f * tone), color[1] = mix(colours.ear, dark, 0.6f) * tone, color[2] = dark * tone;
                const Vector3 out = over(unit(Vector3(-0.3f, 0.1f, -1.f) * (dice.nextFloat() < 0.5f ? 1.f : -1.f)));
                hairs.blade(line, f.points, 0.36f * std::min(f.broader, 3.f), dice.nextFloat(-0.8f, 0.8f), out, out, color, strongest(ear));
            }
            // Whiskers, from the lip, and a few over the eye.
            if (f.share < 0.1f) continue;
            for (int i = 0; i < 23; ++i) {
                const bool brow = i >= 20;
                const float row = static_cast<float>(i % 4) / 3.f, column = static_cast<float>(i / 4) / 4.f;
                const Vector3 root = brow ? kEye + Vector3(0.4f, 5.6f, -1.f + 1.3f * static_cast<float>(i - 20)) : Vector3(6.0f + 1.2f * column, 73.6f + 4.2f * row, 105.f - 5.5f * column);
                const float length = brow ? 20.f : mix(30.f, 58.f, column) * dice.nextFloat(0.8f, 1.1f);
                Vector3 way = brow ? unit({0.5f, 0.9f, 0.1f}) : unit({1.f, -0.34f + 0.55f * row, mix(0.50f, 0.05f, column)});
                std::array<Vector3, 4> line, color;
                line[0] = over(root);
                Vector3 at = root;
                for (int k = 1; k < 4; ++k) {
                    at += way * (length / 3.f);
                    line[static_cast<size_t>(k)] = over(at);
                    way = unit(way + Vector3(0.f, -0.08f, -0.13f));
                }
                color.fill(colours.dark * 0.5f);
                const Vector3 out = over(unit({0.2f, 1.f, 0.1f}));
                hairs.blade(line, 4, 0.17f * std::min(f.broader, 1.8f), 0.f, out, out, color, strongest(headOnly));
            }
        }
        return hairs;
    }

}// namespace

SquirrelBody fauna::makeSquirrel(const SquirrelParams& params) {

    SquirrelBody body;
    body.length = params.length;
    const float scale = params.length / kLength;
    math::Rng dice(params.seed * 7919u + 17u);
    const Palette colours(saturate(params.winter), dice);
    for (size_t j = 0; j < body.rig.rest.size(); ++j) body.rig.rest[j] = joints()[j] * scale;

    for (size_t l = 0; l < kLevels.size(); ++l) {
        const Fineness& f = kLevels[l];
        Skin furred;
        body.levels[l].skin = thinned(*finish(skinOf(f, colours, &furred), scale), body.rig.rest, 0.10f * f.paw * scale);
        Hairs h = furOf(f, std::move(furred), colours, math::Rng(params.seed * 104729u + 31u));
        body.levels[l].fur = finish(std::move(h.position), std::move(h.normal), std::move(h.uv), std::move(h.color), std::move(h.index), std::move(h.weight), h.triangles, scale);
        Skin eyes;
        const int sides = l == 0 ? 32 : (l == 1 ? 20 : 10);
        cap(eyes, kEye, kEyeRadius, unit({0.86f, 0.10f, 0.30f}), PI, rgb(30, 17, 12), Rig::Head, sides / 2, sides);
        eyes.mirror();
        body.levels[l].eyes = finish(eyes, scale);
    }

    body.skin = MeshPhysicalMaterial::create();
    body.skin->vertexColors = true;
    body.skin->roughness = 0.62f;
    body.fur = MeshPhysicalMaterial::create();
    body.fur->vertexColors = true;
    body.fur->roughness = 0.78f;
    body.fur->side = Side::Double;
    // One hair stops far less light than the card of a whole lock that the hair shading has in mind, so the sun gets some way
    // into the coat and lights its rim. The light from behind stays low: under most of these hairs there is a body.
    body.fur->hair = 0.45f;
    body.fur->translucency = 0.10f;
    body.fur->translucencyColor = Color(1.f, 0.86f, 0.66f);
    body.eyes = MeshPhysicalMaterial::create();
    body.eyes->vertexColors = true;
    body.eyes->roughness = 0.06f;
    return body;
}
