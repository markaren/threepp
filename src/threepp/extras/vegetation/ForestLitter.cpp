#include "threepp/extras/vegetation/ForestLitter.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/core/NoiseUtils.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/extras/vegetation/TreeTextures.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>

using namespace threepp;
using namespace threepp::vegetation;

namespace {

    using Rgb = std::array<float, 3>;

    constexpr float kPi = 3.14159265f;
    constexpr float kGolden = 2.39996323f;
    constexpr int kOutlines = 8;// of a kind of leaf
    constexpr int kAcross = 4;  // cells of the maps a side: two rows of upper faces, two of undersides

    float mix(float a, float b, float t) { return a + (b - a) * t; }
    Rgb mix(const Rgb& a, const Rgb& b, float t) { return {mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)}; }
    Rgb shade(const Rgb& c, float k) { return {c[0] * k, c[1] * k, c[2] * k}; }
    float ramp(float a, float b, float x) {
        const float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }
    float noiseAt(float x, float y, unsigned int seed) { return noise::valueNoise(x + 512.f, y + 512.f, 4096, seed); }
    float layers(float x, float y, unsigned int seed, int octaves, float gain = 0.55f) {
        float sum = 0.f, amp = 1.f, norm = 0.f;
        for (int o = 0; o < octaves; ++o, x *= 2.03f, y *= 2.03f, amp *= gain) {
            sum += amp * noiseAt(x, y, seed + 37u * static_cast<unsigned int>(o));
            norm += amp;
        }
        return sum / norm;
    }

    // ---- the flat leaf ---------------------------------------------------------------------------------------------------

    // One outline of a kind of leaf in its cell: u across, v from the stalk (0) to the tip (1), the blade between `kFoot` and
    // `kTip`. Outline, veins and relief come from here, so the mesh and the maps agree.
    constexpr float kFoot = 0.055f, kTip = 0.955f;

    class LeafPlan {

    public:
        LeafPlan(Litter kind, int which)
            : LeafPlan(kind, which, math::Rng(static_cast<std::uint64_t>(which) + 1u).fork(static_cast<std::uint64_t>(kind) + 0x1eafu)) {}

        [[nodiscard]] float axis(float v) const { return kind_ == Litter::OakLeaf ? oak_.axis(v) : 0.5f + bend_ * std::sin(kPi * v); }

        // Distance outside the outline, negative inside it, in cells; and to the nearest side vein.
        [[nodiscard]] float outside(float u, float v, float& vein) const {
            float out;
            if (kind_ == Litter::OakLeaf) {
                out = oak_.outside(u, v, vein);
            } else {
                const float d = std::abs(u - axis(v)), side = u < axis(v) ? 0.f : 1.f;
                const float t = (v - kFoot) / (kTip - kFoot);
                const float p = side_ * d;// a side vein climbs this much on its way out
                const float n = (t - p) * veins_ + 0.5f * side;
                vein = std::abs(n - std::round(n)) / veins_ * 0.8f;
                if (t - p < 0.02f || t - p > 0.90f) vein = 0.2f;
                out = d - half(t, side);
                out = std::max({out, kFoot - v, v - kTip});
            }
            for (const Bite& b : bites_) {
                if (b.radius > 0.f) out = std::max(out, b.radius * (0.8f + 0.5f * noiseAt(9.f * u, 9.f * v, seed_ + 5u)) - std::hypot(u - b.u, v - b.v));
            }
            return out;
        }
        [[nodiscard]] float outside(float u, float v) const {
            float vein;
            return outside(u, v, vein);
        }

        [[nodiscard]] unsigned int seed() const { return seed_; }
        [[nodiscard]] float worn() const { return worn_; }

    private:
        struct Bite {
            float u = 0.f, v = 0.f, radius = 0.f;
        };
        Litter kind_;
        unsigned int seed_;
        math::Rng rng_;
        vegetation::detail::LobedLeaf oak_;
        float bend_, wide_, belly_, full_, veins_, side_, teeth_, bite_, worn_;
        std::array<Bite, 3> bites_{};

        LeafPlan(Litter kind, int which, math::Rng rng)
            : kind_(kind), seed_(911u * static_cast<unsigned int>(which) + 77u * static_cast<unsigned int>(kind)), rng_(rng), oak_(rng_) {
            bend_ = 0.05f * rng_.nextFloat(-1.f, 1.f);
            worn_ = rng_.nextFloat();
            const float own = rng_.nextFloat(0.92f, 1.08f);
            switch (kind) {
                case Litter::BirchLeaf: wide_ = 0.375f * own, belly_ = 0.34f, full_ = 1.02f, veins_ = 7.f, side_ = 0.80f, teeth_ = 17.f, bite_ = 0.030f; break;
                case Litter::HazelLeaf: wide_ = 0.425f * own, belly_ = 0.52f, full_ = 0.58f, veins_ = 7.f, side_ = 0.62f, teeth_ = 19.f, bite_ = 0.026f; break;
                default: wide_ = 0.445f * own, belly_ = 0.44f, full_ = 0.52f, veins_ = 5.f, side_ = 0.75f, teeth_ = 9.f, bite_ = 0.034f; break;
            }
            const int bitten = static_cast<int>(3.4f * worn_ * worn_);
            for (int i = 0; i < bitten; ++i) {
                const float v = rng_.nextFloat(0.25f, 0.85f), sign = rng_.nextFloat() < 0.5f ? -1.f : 1.f, reach = rng_.nextFloat(0.55f, 1.05f), radius = rng_.nextFloat(0.02f, 0.06f);
                bites_[static_cast<size_t>(i)] = {axis(v) + sign * std::max(reach * 0.30f, 0.10f + radius), v, radius};
            }
        }

        // Half the width at t along the blade, teeth and all.
        [[nodiscard]] float half(float t, float side) const {
            if (t <= 0.f || t >= 1.f) return -0.01f;
            const float power = std::log(0.5f) / std::log(belly_), s = std::max(std::sin(kPi * std::pow(t, power)), 0.f);
            float w = wide_ * std::pow(s, full_);
            // A long point on a birch's, a short one on a hazel's.
            if (kind_ == Litter::BirchLeaf) w *= 1.f - 0.30f * ramp(0.45f, 0.85f, t) * (1.f - t) * 2.f;
            if (kind_ == Litter::HazelLeaf) w *= 1.f - 0.55f * ramp(0.84f, 0.95f, t);
            // Teeth lean toward the tip: a slow rise and a quick fall.
            const float f = t * teeth_ + 0.37f * side, saw = f - std::floor(f), tooth = saw < 0.72f ? saw / 0.72f : (1.f - saw) / 0.28f;
            const bool blunt = kind_ == Litter::AspenLeaf;
            const float big = kind_ == Litter::AspenLeaf ? 1.f : 0.6f + 0.6f * std::abs(std::sin(kPi * t * veins_));
            return w - bite_ * big * ramp(0.02f, 0.14f, t) * ramp(1.f, 0.9f, t) * (1.f - (blunt ? std::sin(0.5f * kPi * tooth) : tooth));
        }
    };

    // The cell of an outline's face, as the maps have it.
    Vector2 inMaps(int which, bool under, float u, float v) {
        const int column = which % kAcross, row = which / kAcross + (under ? 2 : 0);
        return {(static_cast<float>(column) + u) / kAcross, (static_cast<float>(row) + v) / kAcross};
    }

    // ---- the maps of a kind ------------------------------------------------------------------------------------------------

    struct LeafMaps {
        std::shared_ptr<DataTexture> color, normal;
    };

    float encoded(float linear) {
        linear = std::clamp(linear, 0.f, 1.f);
        return linear <= 0.0031308f ? 12.92f * linear : 1.055f * std::pow(linear, 1.f / 2.4f) - 0.055f;
    }

    // A point of a leaf: its pale colour, and how it stands out, in cells. px: what a texel is of the cell.
    struct LeafTexel {
        Rgb color;
        float height;
    };
    LeafTexel paintLeaf(const LeafPlan& plan, bool under, float u, float v, float px) {
        const unsigned int seed = plan.seed();
        float side;
        // Not to a hair where the outline is: the mesh cuts its corners.
        const float out = std::min(plan.outside(u, v, side), 0.f), d = std::abs(u - plan.axis(v));
        // A line `w` wide, no finer than the map can hold.
        const auto line = [&](float away, float w) {
            const float e = std::max(w, 1.1f * px);
            return std::exp(-away * away / (e * e)) * std::min(1.f, 1.6f * w / e);
        };
        const float rib = line(d, 0.0085f - 0.0055f * v), vein = line(side, 0.0036f) * ramp(0.f, 0.02f, -out);
        // The net between the veins: borders of small cells, in two sizes.
        const auto net = [&](float cells, unsigned int s) {
            const float n = noiseAt(cells * u + 0.3f * layers(5.f * u, 5.f * v, s, 2), cells * v, s);
            return 1.f - ramp(0.f, 0.16f, std::abs(n - 0.5f));
        };
        const float fine = 0.6f * net(24.f, seed + 11u) + 0.4f * net(58.f, seed + 12u);

        // Colour: pale, so that the instance's comes through. Lighter along the veins, dark and dry at the margin,
        // clouded, and speckled where it has begun to rot.
        const float cloud = layers(3.f * u, 3.f * v, seed + 21u, 5), grain = layers(40.f * u, 40.f * v, seed + 22u, 3, 0.7f);
        const float margin = ramp(-0.075f, 0.f, out + 0.05f * (cloud - 0.5f));
        const float rot = ramp(0.62f - 0.13f * plan.worn(), 0.80f, layers(7.f * u, 7.f * v, seed + 23u, 4, 0.62f));
        const float spots = ramp(0.735f, 0.79f, noiseAt(31.f * u, 31.f * v, seed + 24u)) * ramp(0.35f, 0.6f, cloud);
        float light = 0.70f + 0.42f * (cloud - 0.5f) + 0.26f * (grain - 0.5f) + 0.05f * (fine - 0.5f);
        light *= 1.f - 0.34f * margin * (0.4f + 0.6f * cloud);
        Rgb c{light, light, light};
        // What dries first goes brown: blue goes before green.
        const float dry = std::clamp(0.75f * margin * cloud * 1.6f + 0.8f * rot, 0.f, 1.f);
        c = {c[0] * (1.f - 0.30f * dry), c[1] * (1.f - 0.46f * dry), c[2] * (1.f - 0.42f * dry)};
        // The green goes last beside the veins.
        const float late = std::exp(-side / 0.03f) * ramp(0.5f, 0.7f, layers(2.f * u, 2.f * v, seed + 25u, 2));
        c = {c[0] * (1.f - 0.16f * late), c[1] * (1.f + 0.05f * late), c[2]};
        c = shade(c, 1.f - 0.62f * spots);
        const Rgb pale{0.98f, 0.93f, 0.80f};
        c = mix(c, pale, std::clamp((under ? 0.62f : 0.55f) * rib + (under ? 0.36f : 0.26f) * vein, 0.f, 1.f));
        if (under) {// dull and pale, the veins standing out
            const float grey = (c[0] + c[1] + c[2]) / 3.f;
            c = mix(c, {1.03f * grey, 1.00f * grey, 1.02f * grey}, 0.35f);
            c = shade(c, 1.10f);
        }
        // Relief in cells: on top the veins are sunk and the blade is quilted between them; below it is the other way.
        const float quilt = 1.f - std::exp(-std::min(side, d) / 0.022f), wrinkle = layers(13.f * u, 13.f * v, seed + 31u, 4, 0.6f) - 0.5f;
        const float raised = 0.0050f * quilt - 0.0045f * rib - 0.0026f * vein - 0.0011f * fine;
        return {c, (under ? -1.f : 1.f) * raised + 0.012f * wrinkle - 0.0015f * spots};
    }

    LeafMaps paintLeaves(Litter kind, unsigned int size) {
        size = std::max(size, 64u) / kAcross * kAcross;
        const int S = static_cast<int>(size), C = S / kAcross;
        const float px = 1.f / static_cast<float>(C);
        std::vector<LeafPlan> plans;
        for (int i = 0; i < kOutlines; ++i) plans.emplace_back(kind, i);

        LeafMaps maps{DataTexture::create(4, size, size), DataTexture::create(4, size, size)};
        auto& rgba = maps.color->image().data<unsigned char>();
        std::vector<float> height(static_cast<size_t>(S) * S);
        ThreadPool::shared().parallelFor(0, S, [&](int y) {
            for (int x = 0; x < S; ++x) {
                const int column = x / C, row = y / C, which = column + kAcross * (row % 2);
                const bool under = row >= 2;
                const LeafPlan& plan = plans[static_cast<size_t>(which)];
                const float u = (static_cast<float>(x % C) + 0.5f) * px, v = (static_cast<float>(y % C) + 0.5f) * px;
                const LeafTexel t = paintLeaf(plan, under, u, v, px);
                const size_t i = static_cast<size_t>(y) * S + x;
                for (size_t k = 0; k < 3; ++k) rgba[4 * i + k] = noise::toByte(encoded(t.color[k]));
                rgba[4 * i + 3] = 255;
                height[i] = t.height;
            }
        });

        auto& n = maps.normal->image().data<unsigned char>();
        ThreadPool::shared().parallelFor(0, S, [&](int y) {
            for (int x = 0; x < S; ++x) {
                const int cx = x / C * C, cy = y / C * C;// a cell ends where its neighbour's leaf begins
                const auto h = [&](int i, int j) { return height[static_cast<size_t>(std::clamp(j, cy, cy + C - 1)) * S + std::clamp(i, cx, cx + C - 1)]; };
                const float dx = 0.5f * (h(x + 1, y) - h(x - 1, y)) / px, dy = 0.5f * (h(x, y + 1) - h(x, y - 1)) / px, inv = 1.f / std::sqrt(dx * dx + dy * dy + 1.f);
                const size_t i = 4 * (static_cast<size_t>(y) * S + x);
                n[i] = noise::toByte(0.5f - 0.5f * dx * inv);
                n[i + 1] = noise::toByte(0.5f - 0.5f * dy * inv);
                n[i + 2] = noise::toByte(0.5f + 0.5f * inv);
                n[i + 3] = 255;
            }
        });
        texgen::finishTexture(maps.color, true, false, 8);
        texgen::finishTexture(maps.normal, false, false, 8);
        return maps;
    }

    // ---- meshes ------------------------------------------------------------------------------------------------------------

    class Shape {

    public:
        std::vector<Vector3> position, normal;
        std::vector<Rgb> color;
        std::vector<Vector2> uv;
        std::vector<unsigned int> index;

        unsigned int vertex(const Vector3& p, const Vector3& n, const Rgb& c, const Vector2& t = {0.f, 0.f}) {
            position.push_back(p);
            normal.push_back(n);
            color.push_back(c);
            uv.push_back(t);
            return static_cast<unsigned int>(position.size() - 1);
        }

        void triangle(unsigned int a, unsigned int b, unsigned int c) { index.insert(index.end(), {a, b, c}); }

        // Flat, with a normal of its own and wound to face `out`.
        void facet(const Vector3& a, const Vector3& b, const Vector3& c, const Vector3& out, const Rgb& ca, const Rgb& cb, const Rgb& cc) {
            Vector3 n = Vector3().crossVectors(b - a, c - a);
            if (n.lengthSq() < 1e-20f) return;
            n.normalize();
            const bool turn = n.dot(out) < 0.f;
            if (turn) n.negate();
            const auto i = vertex(a, n, ca), j = vertex(b, n, cb), k = vertex(c, n, cc);
            if (turn) triangle(i, k, j);
            else triangle(i, j, k);
        }

        // Down to y = 0 at its lowest, its middle over the origin.
        void rest() {
            if (position.empty()) return;
            Vector3 low = position[0], high = position[0];
            for (const Vector3& p : position) {
                low.min(p);
                high.max(p);
            }
            const Vector3 off{0.5f * (low.x + high.x), low.y, 0.5f * (low.z + high.z)};
            for (Vector3& p : position) p -= off;
        }

        [[nodiscard]] std::shared_ptr<BufferGeometry> finish() const {
            std::vector<float> p, n, c, t;
            for (size_t i = 0; i < position.size(); ++i) {
                p.insert(p.end(), {position[i].x, position[i].y, position[i].z});
                n.insert(n.end(), {normal[i].x, normal[i].y, normal[i].z});
                c.insert(c.end(), {color[i][0], color[i][1], color[i][2]});
                t.insert(t.end(), {uv[i].x, uv[i].y});
            }
            auto geometry = BufferGeometry::create();
            geometry->setIndex(index);
            geometry->setAttribute("position", FloatBufferAttribute::create(p, 3));
            geometry->setAttribute("normal", FloatBufferAttribute::create(n, 3));
            geometry->setAttribute("color", FloatBufferAttribute::create(c, 3));
            geometry->setAttribute("uv", FloatBufferAttribute::create(t, 2));
            return geometry;
        }
    };

    // How far a leaf of each level may be off the leaf it stands for (m).
    constexpr std::array<float, 4> kLeafOff{0.0002f, 0.0012f, 0.0025f, 0.0050f};

    template<class T>
    T by(int level, T close, T near, T middle, T far) { return level == 0 ? close : level == 1 ? near : level == 2 ? middle : far; }

    // How a leaf has bent in drying: rolled along its midrib and across it, twisted, and crumpled between the veins.
    struct Curl {
        float length;
        std::array<Vector3, 49> middle;// of the midrib, in the plane of x and y
        std::array<float, 49> turn;
        float cup, cupGrows, fold, twist, crumple;
        unsigned int seed;

        Curl(math::Rng& r, float length, float broad, unsigned int seed) : length(length), seed(seed) {
            // Most are cupped upward, some lie on their faces like a hat; a few are nearly flat, a few rolled up.
            const float dry = std::pow(r.nextFloat(), 1.4f), over = r.nextFloat() < 0.30f ? -1.f : 1.f;
            // Smooth and round, one on its face would pass for a pebble: it lies flatter, and more crumpled.
            cup = over * mix(0.25f, over < 0.f ? 1.15f : 2.5f, dry) * r.nextFloat(0.7f, 1.2f) * mix(1.f, 0.55f, broad);
            cupGrows = r.nextFloat(-0.7f, 0.7f);
            fold = over * r.nextFloat(0.f, 0.22f);
            twist = r.nextFloat(-0.7f, 0.7f) * mix(0.3f, 1.f, dry);
            crumple = r.nextFloat(0.030f, 0.075f) * mix(0.6f, 1.f, dry) * (over < 0.f ? 1.35f : 1.f);
            const float bend = over * r.nextFloat(-0.35f, 1.15f), hook = over * r.nextFloat(-0.4f, 1.3f) * dry;
            Vector3 at{0.f, 0.f, 0.f};
            const auto n = static_cast<float>(middle.size() - 1);
            for (size_t i = 0; i < middle.size(); ++i) {
                const float t = static_cast<float>(i) / n, s = t - 0.45f;
                turn[i] = bend * s + hook * std::max(t - 0.6f, 0.f) * 1.6f;
                middle[i] = at;
                at += Vector3{std::cos(turn[i]), std::sin(turn[i]), 0.f} * (length / n);
            }
        }

        // Where the point `across` (m, off the midrib) at v along the leaf has come to.
        [[nodiscard]] Vector3 at(float u, float v, float across) const {
            const float f = std::clamp(v, 0.f, 1.f) * static_cast<float>(middle.size() - 1);
            const auto i = std::min(static_cast<size_t>(f), middle.size() - 2);
            const float k = f - static_cast<float>(i), angle = mix(turn[i], turn[i + 1], k);
            const Vector3 foot = middle[i] + (middle[i + 1] - middle[i]) * k, up{-std::sin(angle), std::cos(angle), 0.f};
            const float bow = cup * (1.f + cupGrows * (v - 0.5f)) * (0.75f + 0.5f * noiseAt(2.2f * v + (across > 0.f ? 7.f : 0.f), 0.5f, seed + 3u)) / (0.75f * length);
            float side = across, lift = 0.f;
            if (std::abs(bow * across) > 1e-3f) {
                side = std::sin(bow * across) / bow;
                lift = (1.f - std::cos(bow * across)) / bow;
            }
            lift += fold * std::abs(across);
            const float out = std::min(std::abs(across) / (0.3f * length), 1.f);
            lift += crumple * length * (0.25f + 0.75f * out) * (2.f * layers(3.4f * u, 3.4f * v, seed + 1u, 2) - 1.f);
            lift += 0.18f * crumple * length * (2.f * noiseAt(11.f * u, 11.f * v, seed + 2u) - 1.f);
            const float roll = twist * (v - 0.4f), c = std::cos(roll), s = std::sin(roll);
            return foot + Vector3{0.f, 0.f, side * c - lift * s} + up * (side * s + lift * c);
        }
    };

    using Triangles = std::vector<std::array<unsigned int, 3>>;

    std::shared_ptr<BufferGeometry> leaf(Litter kind, int seed, int level) {
        const int which = ((seed % kOutlines) + kOutlines) % kOutlines;
        const LeafPlan plan(kind, which);
        math::Rng r = math::Rng(static_cast<std::uint32_t>(seed)).fork(0xfa11u + static_cast<std::uint64_t>(kind));
        const float length = litterSize(kind).x;
        const Curl curl(r, length, std::clamp((litterSize(kind).y / length - 0.65f) / 0.25f, 0.f, 1.f), 53u * static_cast<unsigned int>(seed) + 5u);
        const float stalk = length * (kind == Litter::OakLeaf ? 0.10f : kind == Litter::BirchLeaf ? 0.36f : kind == Litter::AspenLeaf ? 0.85f : 0.20f) * r.nextFloat(0.6f, 1.15f);
        const float stalkBend = r.nextFloat(-0.9f, 0.9f), stalkTurn = r.nextFloat(-0.8f, 0.8f);

        // The outline cut out of a grid: whole cells inside it, and those it runs through up to where it crosses them.
        constexpr int nu = 36, nv = 50;
        std::vector<Vector2> flat;
        Triangles cut;
        {
            const auto grid = [&](int i, int j) { return Vector2{static_cast<float>(i) / static_cast<float>(nu), static_cast<float>(j) / static_cast<float>(nv)}; };
            std::vector<float> field(static_cast<size_t>(nu + 1) * (nv + 1));
            const auto at = [&](int i, int j) -> float& { return field[static_cast<size_t>(j) * (nu + 1) + i]; };
            for (int j = 0; j <= nv; ++j) {
                for (int i = 0; i <= nu; ++i) at(i, j) = plan.outside(grid(i, j).x, grid(i, j).y);
            }
            std::unordered_map<std::uint64_t, unsigned int> known;
            const auto point = [&](std::uint64_t key, const Vector2& p) {
                const auto [it, fresh] = known.try_emplace(key, static_cast<unsigned int>(flat.size()));
                if (fresh) flat.push_back(p);
                return it->second;
            };
            const auto id = [&](int i, int j) { return static_cast<std::uint64_t>(j) * (nu + 1) + i; };
            for (int j = 0; j < nv; ++j) {
                for (int i = 0; i < nu; ++i) {
                    // Two triangles a cell, their diagonals to the midrib on both sides.
                    const std::array<std::array<int, 2>, 4> q{{{i, j}, {i + 1, j}, {i + 1, j + 1}, {i, j + 1}}};
                    const bool left = 2 * i < nu;
                    for (const auto& t : left ? std::array<std::array<int, 3>, 2>{{{0, 1, 3}, {1, 2, 3}}} : std::array<std::array<int, 3>, 2>{{{0, 1, 2}, {0, 2, 3}}}) {
                        std::array<unsigned int, 4> ring{};
                        size_t n = 0;
                        for (int e = 0; e < 3; ++e) {
                            const auto &a = q[static_cast<size_t>(t[static_cast<size_t>(e)])], &b = q[static_cast<size_t>(t[static_cast<size_t>((e + 1) % 3)])];
                            const float fa = at(a[0], a[1]), fb = at(b[0], b[1]);
                            if (fa <= 0.f) ring[n++] = point(id(a[0], a[1]), grid(a[0], a[1]));
                            if ((fa <= 0.f) != (fb <= 0.f)) {
                                const auto lo = std::min(id(a[0], a[1]), id(b[0], b[1])), hi = std::max(id(a[0], a[1]), id(b[0], b[1]));
                                Vector2 pa = grid(a[0], a[1]), pb = grid(b[0], b[1]);
                                // On the outline itself.
                                float in = fa <= 0.f ? 0.f : 1.f, off = 1.f - in;
                                for (int k = 0; k < 7; ++k) {
                                    const float m = 0.5f * (in + off);
                                    (plan.outside(mix(pa.x, pb.x, m), mix(pa.y, pb.y, m)) <= 0.f ? in : off) = m;
                                }
                                ring[n++] = point((lo + 1) << 32 | hi, {mix(pa.x, pb.x, in), mix(pa.y, pb.y, in)});
                            }
                        }
                        for (size_t k = 2; k < n; ++k) cut.push_back({ring[0], ring[k - 1], ring[k]});
                    }
                }
            }
        }

        std::vector<Vector3> bent, facing(flat.size());
        for (const Vector2& p : flat) bent.push_back(curl.at(p.x, p.y, (p.x - plan.axis(p.y)) * length));
        for (const auto& t : cut) {// x along the leaf and z across it: counter-clockwise in (u, v) looks down
            const Vector3 n = Vector3().crossVectors(bent[t[2]] - bent[t[0]], bent[t[1]] - bent[t[0]]);
            for (const unsigned int k : t) facing[k] += n;
        }
        for (Vector3& n : facing) {
            if (n.lengthSq() < 1e-20f) n.set(0.f, 1.f, 0.f);
            n.normalize();
        }
        {
            auto sheet = BufferGeometry::create();
            std::vector<unsigned int> index;
            for (const auto& t : cut) index.insert(index.end(), t.begin(), t.end());
            sheet->setIndex(index);
            sheet->setFromPoints(bent);
            std::vector<float> normal;
            for (const Vector3& n : facing) normal.insert(normal.end(), {n.x, n.y, n.z});
            sheet->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
            index = thinnedIndex(*sheet, kLeafOff[static_cast<size_t>(level)]);
            cut.resize(index.size() / 3);
            for (size_t i = 0; i < index.size(); ++i) cut[i / 3][i % 3] = index[i];
        }
        Shape shape;
        const Rgb white{1.f, 1.f, 1.f};
        for (const bool under : {false, true}) {
            std::vector<unsigned int> row(flat.size(), ~0u);
            for (const auto& t : cut) {
                for (const unsigned int i : t) {
                    if (row[i] == ~0u) row[i] = shape.vertex(bent[i], under ? facing[i] * -1.f : facing[i], white, inMaps(which, under, flat[i].x, flat[i].y));
                }
                if (under) shape.triangle(row[t[0]], row[t[1]], row[t[2]]);
                else shape.triangle(row[t[0]], row[t[2]], row[t[1]]);
            }
        }

        // The stalk goes on from the midrib.
        if (level < 3) {
            const int sides = level == 0 ? 4 : 3, segments = by(level, 5, 2, 1, 1);
            Vector3 p = curl.at(plan.axis(kFoot), kFoot + 0.05f, 0.f), d = (curl.at(plan.axis(kFoot), kFoot, 0.f) - p).normalize();
            const Vector3 side{0.f, 0.f, 1.f};
            const Vector2 t = inMaps(which, false, plan.axis(0.3f), 0.3f);
            const float step = (stalk + 0.05f * length) / static_cast<float>(segments);
            unsigned int before = 0;
            for (int k = 0; k <= segments; ++k) {
                const float s = static_cast<float>(k) / static_cast<float>(segments), radius = length * mix(0.0085f, k == segments ? 0.0095f : 0.0062f, s);
                const Vector3 v = Vector3().crossVectors(d, side).normalize(), w = Vector3().crossVectors(d, v);
                const auto ring = static_cast<unsigned int>(shape.position.size());
                for (int i = 0; i < sides; ++i) {
                    const float a = 2.f * kPi * static_cast<float>(i) / static_cast<float>(sides);
                    const Vector3 out = v * std::cos(a) + w * std::sin(a);
                    shape.vertex(p + out * radius, out, {0.80f, 0.66f, 0.55f}, t);
                }
                for (unsigned int i = 0; k > 0 && i < static_cast<unsigned int>(sides); ++i) {
                    const unsigned int j = (i + 1) % static_cast<unsigned int>(sides);
                    shape.triangle(before + i, before + j, ring + j);
                    shape.triangle(before + i, ring + j, ring + i);
                }
                before = ring;
                p += d * step;
                d += Vector3{0.f, stalkBend * step / stalk * 0.8f, stalkTurn * step / stalk * 0.8f};
                d.normalize();
            }
        }
        shape.rest();
        return shape.finish();
    }

    // A round, uneven stick along a bent line; its ends are broken. The line is the same whatever `sides`, and whether every joint
    // is drawn or every `skip`th.
    void stick(Shape& shape, math::Rng& r, const Vector3& from, Vector3 d, float length, float r0, float r1, int sides, int segments, int skip, const Rgb& bark, const Rgb& wood, std::vector<Vector3>* joints = nullptr) {
        Vector3 p = from;
        const Vector3 up{0.f, 1.f, 0.f};
        unsigned int before = 0;
        const auto n = static_cast<unsigned int>(sides);
        const float step = length / static_cast<float>(segments);
        for (int k = 0; k <= segments; ++k) {
            const float s = static_cast<float>(k) / static_cast<float>(segments), knot = 1.f + 0.22f * std::pow(r.nextFloat(), 4.f), radius = mix(r0, r1, s) * knot;
            const Vector3 u = Vector3().crossVectors(d, std::abs(d.y) < 0.9f ? up : Vector3{1.f, 0.f, 0.f}).normalize(), v = Vector3().crossVectors(d, u);
            const float tone = r.nextFloat(0.72f, 1.2f), lichen = r.nextFloat();
            const Vector3 swerve{r.nextFloat(-0.13f, 0.13f), r.nextFloat(-0.06f, 0.06f) - 0.25f * d.y, r.nextFloat(-0.13f, 0.13f)};
            if (joints) joints->push_back(p);
            if (k % skip != 0 && k != segments) {
                p += (d = (d + swerve).normalize()) * step;
                continue;
            }
            math::Rng own = r.fork(static_cast<std::uint64_t>(k));
            const auto ring = static_cast<unsigned int>(shape.position.size());
            for (int i = 0; i < sides; ++i) {
                const float a = 2.f * kPi * static_cast<float>(i) / static_cast<float>(sides), lump = own.nextFloat(0.90f, 1.10f);
                const Vector3 out = u * std::cos(a) + v * std::sin(a);
                // Pale lichen here and there on what was its sunny side.
                const Rgb c = shade(mix(bark, Rgb{0.24f, 0.26f, 0.20f}, lichen > 0.72f && out.y > 0.1f ? 0.55f * own.nextFloat() : 0.f), tone * lump);
                shape.vertex(p + out * (radius * lump), out, c);
            }
            for (unsigned int i = 0; k > 0 && i < n; ++i) {
                const unsigned int j = (i + 1) % n;
                shape.triangle(before + i, before + j, ring + j);
                shape.triangle(before + i, ring + j, ring + i);
            }
            if (k == 0 || k == segments) {// the break: a ragged cone of pale wood
                const Vector3 way = k == 0 ? d * -1.f : d;
                const auto tip = shape.vertex(p + way * (radius * own.nextFloat(0.2f, 1.5f)), way, wood);
                const auto rim = static_cast<unsigned int>(shape.position.size());
                for (int i = 0; i < sides; ++i) shape.vertex(shape.position[ring + static_cast<unsigned int>(i)], (shape.normal[ring + static_cast<unsigned int>(i)] * 0.4f + way).normalize(), shade(wood, 0.7f));
                for (unsigned int i = 0; i < n; ++i) {
                    const unsigned int j = (i + 1) % n;
                    if (k == 0) shape.triangle(tip, rim + j, rim + i);
                    else shape.triangle(tip, rim + i, rim + j);
                }
            }
            before = ring;
            p += (d = (d + swerve).normalize()) * step;
        }
    }

    std::shared_ptr<BufferGeometry> twig(math::Rng r, int level) {
        Shape shape;
        const Rgb bark = mix(Rgb{0.105f, 0.070f, 0.045f}, Rgb{0.210f, 0.175f, 0.140f}, r.nextFloat()), wood{0.32f, 0.22f, 0.12f};
        const float length = litterSize(Litter::Twig).x * r.nextFloat(0.75f, 1.1f), thick = r.nextFloat(0.0022f, 0.0046f);
        const int segments = 12;
        std::vector<Vector3> joints;
        math::Rng line = r.fork(1);
        stick(shape, line, {0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, length, thick, 0.55f * thick, by(level, 9, 5, 4, 3), segments, by(level, 1, 1, 2, 4), bark, wood, &joints);
        const int shoots = r.nextInt(1, 4);
        for (int k = 0; k < shoots; ++k) {
            math::Rng own = r.fork(10 + static_cast<std::uint64_t>(k));
            const auto at = static_cast<size_t>(own.nextInt(2, segments - 1));
            const float a = own.nextFloat(-1.2f, 1.2f), sign = k % 2 ? 1.f : -1.f, l = own.nextFloat(0.10f, 0.42f) * length;
            if (l < by(level, 0.f, 0.f, 0.2f, 0.3f) * length) continue;
            stick(shape, own, joints[at], Vector3{0.75f, 0.35f * std::sin(a), sign}.normalize(), l, 0.6f * thick, 0.3f * thick, by(level, 7, 4, 3, 3), 6, by(level, 1, 2, 3, 6), bark, wood);
        }
        shape.rest();
        return shape.finish();
    }

    // A spruce's cone, on its side: thin rhombic scales in spirals, closed at the foot and more open to the tip.
    std::shared_ptr<BufferGeometry> cone(math::Rng r, int level) {
        Shape shape;
        const float length = litterSize(Litter::Cone).x * r.nextFloat(0.85f, 1.1f), open = r.nextFloat(0.25f, 0.75f), bend = r.nextFloat(-0.35f, 0.35f);
        const Rgb foot{0.075f, 0.036f, 0.017f}, edge{0.270f, 0.150f, 0.072f};
        const auto middle = [&](float t) { return Vector3{(t - 0.5f) * length, 0.f, bend * length * 0.35f * (t - 0.5f) * (t - 0.5f)}; };
        const auto girth = [&](float t) { return 0.155f * length * std::pow(std::max(std::sin(kPi * std::pow(mix(0.06f, 0.965f, t), 0.85f)), 0.f), 0.55f); };
        // The core, dark between the scales; from afar the cone itself.
        const int sides = by(level, 12, 10, 8, 5), rings = by(level, 10, 8, 6, 3);
        const float core = by(level, 0.62f, 0.66f, 0.9f, 1.05f);
        const Rgb body = level < 2 ? shade(foot, 0.6f) : mix(foot, edge, 0.45f);
        for (int k = 0; k <= rings; ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(rings);
            const auto ring = static_cast<unsigned int>(shape.position.size());
            for (int i = 0; i < sides; ++i) {
                const float a = 2.f * kPi * static_cast<float>(i) / static_cast<float>(sides);
                const Vector3 out{0.f, std::cos(a), std::sin(a)};
                shape.vertex(middle(t) + out * (core * (k == 0 || k == rings ? 0.02f * length : girth(t))), (out + Vector3{t - 0.5f, 0.f, 0.f}).normalize(), shade(body, level < 2 ? 1.f : (i + k) % 2 ? 1.25f : 0.7f));
            }
            for (unsigned int i = 0, n = static_cast<unsigned int>(sides); k > 0 && i < n; ++i) {
                const unsigned int j = (i + 1) % n, before = ring - n;
                shape.triangle(before + i, before + j, ring + j);
                shape.triangle(before + i, ring + j, ring + i);
            }
        }
        const int scales = by(level, 150, 90, 0, 0);
        for (int i = 0; i < scales; ++i) {
            const float t = (static_cast<float>(i) + 0.5f) / static_cast<float>(scales), a = static_cast<float>(i) * kGolden, g = girth(t);
            const Vector3 out{0.f, std::cos(a), std::sin(a)}, along{1.f, 0.f, 0.f}, across = Vector3().crossVectors(along, out);
            const float gape = (0.22f + open * ramp(0.05f, 0.7f, t)) * r.nextFloat(0.8f, 1.2f), size = length * 0.185f * std::pow(g / (0.155f * length), 0.6f) * by(level, 1.f, 1.25f, 1.f, 1.f), tone = r.nextFloat(0.75f, 1.25f);
            const Vector3 way = (along * std::cos(gape) + out * std::sin(gape)).normalize(), up = Vector3().crossVectors(across, way) * -1.f;
            const Vector3 at = middle(t) + out * (0.62f * g) - along * (0.25f * size), belly = at + way * (0.62f * size) + up * (0.05f * size), tip = at + way * size - up * (0.02f * size);
            const Vector3 half = across * (0.36f * size), notch = across * (0.07f * size);
            const Rgb low = shade(foot, tone), mid = shade(mix(foot, edge, 0.55f), tone), high = shade(edge, tone);
            // A shallow shell: its back out, its hollow face in.
            const float side = up.dot(out) > 0.f ? 1.f : -1.f;
            for (const float s : {side, -side}) {
                const Vector3 f = up * s, sunk = up * (-0.0006f * (s == side ? 0.f : 1.f));
                const Rgb in = s == side ? mid : shade(mid, 0.55f);
                shape.facet(at + sunk, belly - half * 1.f - up * (0.07f * size) * side + sunk, belly + sunk, f, low, in, in);
                shape.facet(at + sunk, belly + sunk, belly + half - up * (0.07f * size) * side + sunk, f, low, in, in);
                shape.facet(belly - half - up * (0.07f * size) * side + sunk, tip - notch + sunk, belly + sunk, f, in, high, in);
                shape.facet(belly + half - up * (0.07f * size) * side + sunk, tip + notch + sunk, belly + sunk, f, in, high, in);
                shape.facet(belly + sunk, tip - notch + sunk, tip + notch + sunk, f, in, high, high);
            }
        }
        shape.rest();
        return shape.finish();
    }

    // A flat uneven chip: two faces and the broken edge between them.
    // `faces`: 3 all of it, 2 what shows of one that lies on something, 1 its top alone.
    void chip(Shape& shape, math::Rng& r, const Vector3& at, float size, float long_, float thick, float yaw, const Vector3& lean, int corners, const Rgb& top, const Rgb& under, int faces = 3) {
        const Vector3 up = (Vector3{0.f, 1.f, 0.f} + lean).normalize(), side = Vector3{std::cos(yaw), 0.f, std::sin(yaw)}, u = (side - up * side.dot(up)).normalize(), v = Vector3().crossVectors(up, u);
        std::vector<Vector3> rim;
        std::vector<Rgb> tone;
        for (int i = 0; i < corners; ++i) {
            const float a = 2.f * kPi * (static_cast<float>(i) + r.nextFloat(-0.25f, 0.25f)) / static_cast<float>(corners), k = r.nextFloat(0.7f, 1.25f);
            rim.push_back(at + u * (0.5f * size * long_ * k * std::cos(a)) + v * (0.5f * size * k * std::sin(a)) + up * (thick * r.nextFloat(-0.5f, 0.8f)));
            tone.push_back(shade(top, r.nextFloat(0.7f, 1.3f)));
        }
        const Vector3 high = at + up * (thick * r.nextFloat(0.5f, 1.3f)), low = at - up * (0.6f * thick), down = up * (-0.55f * thick);
        for (int i = 0; i < corners; ++i) {
            const auto a = static_cast<size_t>(i), b = static_cast<size_t>((i + 1) % corners);
            const Vector3 out = ((rim[a] + rim[b]) * 0.5f - at).normalize();
            shape.facet(high, rim[a], rim[b], up, top, tone[a], tone[b]);
            if (faces > 2) shape.facet(low, rim[a] + down, rim[b] + down, up * -1.f, under, under, under);
            if (faces < 2) continue;
            shape.facet(rim[a], rim[b], rim[a] + down, out, tone[a], tone[b], under);
            shape.facet(rim[b], rim[b] + down, rim[a] + down, out, tone[b], under, under);
        }
    }

    std::shared_ptr<BufferGeometry> barkFlake(math::Rng r, int level) {
        Shape shape;
        const float size = litterSize(Litter::BarkFlake).y * r.nextFloat(0.7f, 1.3f);
        const Rgb top = mix(Rgb{0.095f, 0.070f, 0.052f}, Rgb{0.165f, 0.140f, 0.115f}, r.nextFloat()), under{0.135f, 0.068f, 0.034f};
        const int plies = by(level, 4, 3, 2, 1);
        for (int k = 0; k < plies; ++k) {// it splits into thin plates
            math::Rng own = r.fork(static_cast<std::uint64_t>(k) + 1u);
            const float s = size * (1.f - 0.19f * static_cast<float>(k));
            chip(shape, own, Vector3{own.nextFloat(-0.12f, 0.12f) * size, 0.0021f * static_cast<float>(k), own.nextFloat(-0.12f, 0.12f) * size}, s, 1.55f, 0.0020f, 0.25f * own.nextFloat(-1.f, 1.f), {0.f, 0.f, 0.f},
                 by(level, 13, 8, 5, 4), shade(top, own.nextFloat(0.75f, 1.2f)), under);
        }
        shape.rest();
        return shape.finish();
    }

    // Slivers with a ridge along the back, dropped flat.
    std::shared_ptr<BufferGeometry> needles(math::Rng r, int level) {
        Shape shape;
        const int count = 74;
        const float reach = 0.5f * litterSize(Litter::Needles).x, share = by(level, 1.f, 0.6f, 0.3f, 0.12f), wide = by(level, 1.f, 1.5f, 2.6f, 5.f);
        for (int i = 0; i < count; ++i) {
            const float out = reach * std::sqrt((static_cast<float>(i) + 0.5f) / static_cast<float>(count)), a = static_cast<float>(i) * kGolden + r.nextFloat(-0.7f, 0.7f), yaw = r.nextFloat(0.f, 2.f * kPi);
            const float length = r.nextFloat(0.012f, 0.021f), lift = std::pow(r.nextFloat(), 3.f) * 0.006f, rise = r.nextFloat(-0.12f, 0.12f), age = r.nextFloat(), bow = r.nextFloat(-0.0016f, 0.0016f);
            const double f = (i + 0.5) * 0.83163;
            if (f - std::floor(f) >= share) continue;
            const Rgb c = shade(mix(Rgb{0.115f, 0.052f, 0.020f}, Rgb{0.250f, 0.145f, 0.062f}, age), by(level, 1.f, 1.f, 0.95f, 0.9f));
            const Vector3 d{std::cos(yaw) * std::cos(rise), std::sin(rise), std::sin(yaw) * std::cos(rise)}, side = Vector3{-std::sin(yaw), 0.f, std::cos(yaw)} * (0.00055f * wide), up{0.f, 0.00048f, 0.f};
            const Vector3 p{out * std::cos(a), 0.0004f + lift, out * std::sin(a)}, tail = p - d * (0.5f * length), tip = p + d * (0.5f * length), mid = p + side * (bow / 0.0006f);
            shape.facet(tail, mid + side, mid + up, {side.x, 0.0006f, side.z}, c, c, c);
            shape.facet(tail, mid - side, mid + up, {-side.x, 0.0006f, -side.z}, c, c, c);
            shape.facet(tip, mid + side, mid + up, {side.x, 0.0006f, side.z}, c, c, c);
            shape.facet(tip, mid - side, mid + up, {-side.x, 0.0006f, -side.z}, c, c, c);
        }
        return shape.finish();
    }

    std::shared_ptr<BufferGeometry> crumbs(math::Rng r, int level) {
        Shape shape;
        const int count = 46;
        const float reach = 0.5f * litterSize(Litter::Crumbs).x, share = by(level, 1.f, 0.7f, 0.35f, 0.15f), g = 1.f / std::sqrt(share);
        for (int i = 0; i < count; ++i) {
            math::Rng own = r.fork(static_cast<std::uint64_t>(i) + 1u);
            const float out = reach * std::sqrt((static_cast<float>(i) + 0.5f) / static_cast<float>(count)), a = static_cast<float>(i) * kGolden, kind = own.nextFloat(), size = mix(0.0025f, 0.0115f, std::pow(own.nextFloat(), 2.2f));
            const double f = (i + 0.5) * 0.83163;
            if (f - std::floor(f) >= share) continue;
            // Mould, bits of leaf, bits of bark and a little pale wood.
            const Rgb c = kind < 0.45f ? mix(Rgb{0.018f, 0.011f, 0.007f}, Rgb{0.045f, 0.029f, 0.018f}, own.nextFloat()) : kind < 0.80f ? mix(Rgb{0.085f, 0.044f, 0.020f}, Rgb{0.210f, 0.115f, 0.050f}, own.nextFloat()) : kind < 0.94f ? Rgb{0.080f, 0.062f, 0.050f} : Rgb{0.27f, 0.19f, 0.11f};
            // Most are a few millimetres across: those have fewer corners, and the thin ones of them no edge.
            const bool flat = kind >= 0.45f, small = size < 0.0055f;
            chip(shape, own, {out * std::cos(a), 0.3f * size * (flat ? 0.3f : 1.f), out * std::sin(a)}, g * size, flat ? own.nextFloat(1.f, 2.2f) : 1.1f, size * (flat ? 0.10f : 0.55f), own.nextFloat(0.f, 2.f * kPi),
                 Vector3{own.nextFloat(-0.4f, 0.4f), 0.f, own.nextFloat(-0.4f, 0.4f)}, small ? by(level, 4, 3, 3, 3) : by(level, 6, 5, 4, 3), c, shade(c, 0.7f), flat && (small || level > 0) ? 1 : 2);
        }
        return shape.finish();
    }

}// namespace

bool vegetation::isLeaf(Litter kind) {

    return kind == Litter::OakLeaf || kind == Litter::BirchLeaf || kind == Litter::HazelLeaf || kind == Litter::AspenLeaf;
}

Vector2 vegetation::litterSize(Litter kind) {

    switch (kind) {
        case Litter::OakLeaf: return {0.105f, 0.070f};
        case Litter::BirchLeaf: return {0.052f, 0.038f};
        case Litter::HazelLeaf: return {0.090f, 0.075f};
        case Litter::AspenLeaf: return {0.055f, 0.049f};
        case Litter::Cone: return {0.110f, 0.034f};
        case Litter::Twig: return {0.220f, 0.050f};
        case Litter::BarkFlake: return {0.055f, 0.036f};
        case Litter::Needles: return {0.140f, 0.140f};
        case Litter::Crumbs: return {0.060f, 0.060f};
    }
    return {0.05f, 0.05f};
}

std::shared_ptr<BufferGeometry> vegetation::makeLitter(Litter kind, int seed, int level) {

    level = std::clamp(level, 0, kLitterLevels - 1);
    if (isLeaf(kind)) return leaf(kind, seed, level);
    const math::Rng r = math::Rng(static_cast<std::uint32_t>(seed)).fork(0x11773u + static_cast<std::uint64_t>(kind));
    switch (kind) {
        case Litter::Cone: return cone(r, level);
        case Litter::Twig: return twig(r, level);
        case Litter::BarkFlake: return barkFlake(r, level);
        case Litter::Needles: return needles(r, level);
        default: return crumbs(r, level);
    }
}

std::array<float, 3> vegetation::litterDistances(Litter kind) {

    // From where a level is less than a pixel off the one before it (its 95th percentile), and none nearer than 4 m: a change
    // that is under a pixel in shape still shows in the light on it.
    switch (kind) {
        case Litter::Cone: return {7.f, 27.f, 60.f};
        case Litter::Twig: return {4.f, 5.f, 25.f};
        case Litter::BarkFlake: return {5.f, 6.f, 9.f};
        case Litter::Needles: return {12.f, 19.f, 37.f};
        case Litter::Crumbs: return {5.5f, 8.5f, 14.f};
        case Litter::BirchLeaf: return {4.f, 5.f, 11.f};
        case Litter::AspenLeaf: return {4.f, 5.f, 30.f};
        default: return {4.f, 5.f, 9.f};
    }
}

std::shared_ptr<MeshPhysicalMaterial> vegetation::makeLitterMaterial(Litter kind, unsigned int textureSize) {

    auto material = MeshPhysicalMaterial::create();
    material->vertexColors = true;
    material->metalness = 0.f;
    material->side = Side::Front;
    if (isLeaf(kind)) {
        const LeafMaps maps = paintLeaves(kind, textureSize);
        material->map = maps.color;
        material->normalMap = maps.normal;
        material->roughness = 0.68f;
        material->specularIntensity = 0.12f;
        // A dead leaf still lets the sun through, warmer than it reflects it.
        material->translucency = 0.60f;
        material->translucencyColor = Color(1.f, 0.64f, 0.27f);
    } else {
        material->roughness = 0.85f;
        material->specularIntensity = 0.35f;
    }
    return material;
}

LitterGround vegetation::makeLitterGround(const std::vector<LitterShare>& of, unsigned int seed, float size, unsigned int textureSize, float depth) {

    const int S = static_cast<int>(std::max(textureSize, 64u));
    const float texel = size / static_cast<float>(S);
    const auto texels = static_cast<size_t>(S) * S;
    math::Rng r = math::Rng(seed).fork(0x6f0u);

    // The leaves once each, both faces, as large as they are drawn.
    struct Stamp {
        int across = 0;
        std::vector<LeafTexel> of;
        std::vector<bool> in;
    };
    std::array<std::vector<Stamp>, 4> stamps;
    float whole = 0.f;
    for (const LitterShare& s : of) {
        if (isLeaf(s.kind) || s.kind == Litter::Needles) whole += std::max(s.share, 0.f);
        if (!isLeaf(s.kind)) continue;
        auto& own = stamps[static_cast<size_t>(s.kind)];
        if (!own.empty()) continue;
        own.resize(2 * kOutlines);
        const int across = std::clamp(static_cast<int>(1.2f * litterSize(s.kind).x / texel), 8, 256);
        ThreadPool::shared().parallelFor(0, 2 * kOutlines, [&](int w) {
            const LeafPlan plan(s.kind, w / 2);
            Stamp& stamp = own[static_cast<size_t>(w)];
            stamp.across = across;
            for (int j = 0; j < across; ++j) {
                for (int i = 0; i < across; ++i) {
                    const float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(across), v = (static_cast<float>(j) + 0.5f) / static_cast<float>(across);
                    stamp.of.push_back(paintLeaf(plan, w % 2 == 1, u, v, 1.f / static_cast<float>(across)));
                    stamp.in.push_back(plan.outside(u, v) <= 0.f);
                }
            }
        });
    }

    // Black mould under it all.
    std::vector<Rgb> color(texels);
    std::vector<float> height(texels);
    for (int y = 0; y < S; ++y) {
        for (int x = 0; x < S; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(S), v = static_cast<float>(y) / static_cast<float>(S);
            const int cells = std::max(4, static_cast<int>(size * 60.f));
            const float n = noise::fbm(u * static_cast<float>(cells), v * static_cast<float>(cells), cells, seed + 3u, 3);
            const size_t i = static_cast<size_t>(y) * S + x;
            color[i] = mix(Rgb{0.018f, 0.011f, 0.007f}, Rgb{0.070f, 0.044f, 0.026f}, n * n);
            height[i] = 0.004f * n;
        }
    }

    // What falls, the kinds mixed, the oldest first.
    struct Fall {
        Litter kind;
        float age;
    };
    std::vector<Fall> falls;
    for (const LitterShare& s : of) {
        if (whole <= 0.f || s.share <= 0.f || !(isLeaf(s.kind) || s.kind == Litter::Needles)) continue;
        const Vector2 l = litterSize(s.kind);
        const float covers = s.kind == Litter::Needles ? 0.00035f : 0.62f * l.x * l.y;
        const auto many = static_cast<size_t>(std::min(depth * s.share / whole * size * size / covers, 4e6f));
        for (size_t i = 0; i < many; ++i) falls.push_back({s.kind, mix(s.youngest, s.oldest, r.nextFloat())});
    }
    r.shuffle(falls.begin(), falls.end());
    std::stable_sort(falls.begin(), falls.end(), [](const Fall& a, const Fall& b) { return std::floor(4.f * a.age) > std::floor(4.f * b.age); });

    const auto wrap = [&](int i) { return static_cast<size_t>(((i % S) + S) % S); };
    for (const Fall& f : falls) {
        const float x = r.nextFloat(0.f, static_cast<float>(S)), y = r.nextFloat(0.f, static_cast<float>(S)), yaw = r.nextFloat(0.f, 2.f * kPi), scale = r.nextFloat(0.75f, 1.2f), chance = r.nextFloat();
        const float c = std::cos(yaw), s = std::sin(yaw);
        if (f.kind == Litter::Needles) {
            const float half = 0.5f * 0.017f * scale / texel;
            const Rgb tone = mix(Rgb{0.115f, 0.052f, 0.020f}, Rgb{0.250f, 0.145f, 0.062f}, chance);
            for (float t = -half; t <= half; t += 0.7f) {
                const size_t i = wrap(static_cast<int>(std::floor(y + t * s))) * static_cast<size_t>(S) + wrap(static_cast<int>(std::floor(x + t * c)));
                color[i] = tone;
                height[i] += 0.0006f;
            }
            continue;
        }
        const auto& own = stamps[static_cast<size_t>(f.kind)];
        const Stamp& stamp = own[static_cast<size_t>(r.nextInt(0, static_cast<int>(own.size()) - 1))];
        const Color hue = litterColor(f.kind, f.age, chance);
        const float length = litterSize(f.kind).x * scale / texel, tiltX = r.nextFloat(-0.25f, 0.25f), tiltY = r.nextFloat(-0.25f, 0.25f), cup = r.nextFloat(-0.5f, 1.1f) * 0.16f;
        const float base = height[wrap(static_cast<int>(y)) * static_cast<size_t>(S) + wrap(static_cast<int>(x))];
        const int reach = static_cast<int>(std::ceil(0.72f * length));
        for (int j = -reach; j <= reach; ++j) {
            for (int i = -reach; i <= reach; ++i) {
                const float a = (static_cast<float>(i) * c + static_cast<float>(j) * s) / length, b = (static_cast<float>(j) * c - static_cast<float>(i) * s) / length;
                if (std::abs(a) >= 0.5f || std::abs(b) >= 0.5f) continue;
                const size_t from = static_cast<size_t>((b + 0.5f) * static_cast<float>(stamp.across)) * static_cast<size_t>(stamp.across) + static_cast<size_t>((a + 0.5f) * static_cast<float>(stamp.across));
                if (!stamp.in[from]) continue;
                const LeafTexel& t = stamp.of[from];
                const size_t k = wrap(static_cast<int>(y) + j) * static_cast<size_t>(S) + wrap(static_cast<int>(x) + i);
                color[k] = {t.color[0] * hue.r, t.color[1] * hue.g, t.color[2] * hue.b};
                const float metres = length * texel;
                height[k] = std::max(base, height[k] - 0.004f) + 0.0015f + metres * (tiltX * a + tiltY * b + cup * 4.f * a * a + 0.6f * t.height);
            }
        }
    }

    // What lies lower than its surroundings is in their shade.
    const auto blurred = [&](const std::vector<float>& in, int radius) {
        std::vector<float> a(texels), b(texels);
        const auto pass = [&](const std::vector<float>& from, std::vector<float>& to) {// along x, and turned over
            ThreadPool::shared().parallelFor(0, S, [&](int y) {
                const float* row = from.data() + static_cast<size_t>(y) * S;
                float sum = 0.f;
                for (int d = -radius; d <= radius; ++d) sum += row[wrap(d)];
                for (int x = 0; x < S; ++x) {
                    to[static_cast<size_t>(x) * S + y] = sum / static_cast<float>(2 * radius + 1);
                    sum += row[wrap(x + radius + 1)] - row[wrap(x - radius)];
                }
            });
        };
        pass(in, a);
        pass(a, b);
        return b;
    };
    const auto close = blurred(height, std::max(1, static_cast<int>(0.004f / texel))), wide = blurred(height, std::max(2, static_cast<int>(0.020f / texel)));
    LitterGround ground{DataTexture::create(4, static_cast<unsigned int>(S), static_cast<unsigned int>(S)), DataTexture::create(4, static_cast<unsigned int>(S), static_cast<unsigned int>(S)), size};
    auto& rgba = ground.color->image().data<unsigned char>();
    for (size_t i = 0; i < texels; ++i) {
        const float light = std::clamp(1.f + 60.f * (height[i] - close[i]) + 26.f * (height[i] - wide[i]), 0.30f, 1.25f);
        for (size_t k = 0; k < 3; ++k) rgba[4 * i + k] = noise::toByte(encoded(color[i][k] * light));
        rgba[4 * i + 3] = 255;
    }
    // The step from one leaf down to the next is steeper than a normal map can say.
    texgen::writeNormalFromHeight(ground.normal, static_cast<unsigned int>(S), 0.35f / texel, [&](float u, float v) {
        const auto x = static_cast<size_t>(u * static_cast<float>(S) + 0.5f) % static_cast<size_t>(S), y = static_cast<size_t>(v * static_cast<float>(S) + 0.5f) % static_cast<size_t>(S);
        return height[y * S + x];
    }, true);
    texgen::finishTexture(ground.color, true, true, 16);
    texgen::finishTexture(ground.normal, false, true, 16);
    return ground;
}

Color vegetation::litterColor(Litter kind, float age, float chance) {

    age = std::clamp(age, 0.f, 1.f);
    // From the day it falls to a year later. The maps take about a quarter off.
    using Ages = std::array<Rgb, 4>;
    static constexpr Ages oak{{{0.66f, 0.40f, 0.085f}, {0.56f, 0.235f, 0.060f}, {0.33f, 0.150f, 0.060f}, {0.215f, 0.140f, 0.092f}}};
    static constexpr Ages birch{{{0.90f, 0.58f, 0.055f}, {0.70f, 0.37f, 0.060f}, {0.34f, 0.165f, 0.060f}, {0.200f, 0.130f, 0.085f}}};
    static constexpr Ages hazel{{{0.74f, 0.56f, 0.115f}, {0.56f, 0.33f, 0.090f}, {0.31f, 0.170f, 0.075f}, {0.205f, 0.145f, 0.100f}}};
    static constexpr Ages aspen{{{0.92f, 0.52f, 0.050f}, {0.72f, 0.27f, 0.050f}, {0.27f, 0.125f, 0.052f}, {0.165f, 0.115f, 0.080f}}};
    if (!isLeaf(kind)) {
        const float k = mix(1.15f, 0.75f, age) * mix(0.8f, 1.2f, chance);
        return Color(k, k, k);
    }
    const Ages& of = kind == Litter::OakLeaf ? oak : kind == Litter::BirchLeaf ? birch : kind == Litter::HazelLeaf ? hazel : aspen;
    const float f = 3.f * age;
    const auto i = std::min(static_cast<size_t>(f), size_t{2});
    Rgb c = mix(of[i], of[i + 1], f - static_cast<float>(i));
    // Lighter and darker, redder and yellower ones.
    const float light = mix(0.74f, 1.26f, chance), other = chance * 7.31f, hue = 2.f * (other - std::floor(other)) - 1.f;
    c = {c[0] * light * (1.f + 0.06f * hue), c[1] * light * (1.f - 0.15f * hue), c[2] * light};
    return Color(std::min(c[0], 1.f), std::min(c[1], 1.f), std::min(c[2], 1.f));
}

// ---- the bed ---------------------------------------------------------------------------------------------------------------

LitterBed::LitterBed(const Vector2& min, const Vector2& max, const std::function<float(float, float)>& ground, float cell)
    : min_(min), cell_(cell),
      nx_(std::max(2, static_cast<int>(std::ceil((max.x - min.x) / cell)) + 1)),
      nz_(std::max(2, static_cast<int>(std::ceil((max.y - min.y) / cell)) + 1)),
      top_(static_cast<size_t>(nx_) * nz_), ground_(ground) {

    for (int j = 0; j < nz_; ++j) {
        for (int i = 0; i < nx_; ++i) top_[static_cast<size_t>(j) * nx_ + i] = ground(min_.x + static_cast<float>(i) * cell_, min_.y + static_cast<float>(j) * cell_);
    }
    bare_ = top_;
}

void LitterBed::settle(const BufferGeometry& geometry, const Matrix4& at, float below) {

    const auto& p = geometry.getAttribute<float>("position")->array();
    const auto* index = geometry.getIndex();
    const size_t corners = index ? index->count() : p.size() / 3;
    const auto vertex = [&](size_t i) { return index ? static_cast<size_t>(index->array()[i]) : i; };
    const auto corner = [&](size_t i) {
        const size_t v = vertex(i);
        Vector3 q(p[3 * v], p[3 * v + 1], p[3 * v + 2]);
        q.applyMatrix4(at);
        return Vector3{(q.x - min_.x) / cell_, q.y, (q.z - min_.y) / cell_};
    };
    // From above, as a height map is drawn: the highest point over every cell.
    for (size_t t = 0; t + 2 < corners; t += 3) {
        if (std::max({p[3 * vertex(t) + 1], p[3 * vertex(t + 1) + 1], p[3 * vertex(t + 2) + 1]}) > below) continue;
        const Vector3 a = corner(t), b = corner(t + 1), c = corner(t + 2);
        const float area = (b.x - a.x) * (c.z - a.z) - (c.x - a.x) * (b.z - a.z);
        if (std::abs(area) < 1e-9f) continue;
        const int i0 = std::max(0, static_cast<int>(std::ceil(std::min({a.x, b.x, c.x})))), i1 = std::min(nx_ - 1, static_cast<int>(std::floor(std::max({a.x, b.x, c.x}))));
        const int j0 = std::max(0, static_cast<int>(std::ceil(std::min({a.z, b.z, c.z})))), j1 = std::min(nz_ - 1, static_cast<int>(std::floor(std::max({a.z, b.z, c.z}))));
        for (int j = j0; j <= j1; ++j) {
            for (int i = i0; i <= i1; ++i) {
                const float x = static_cast<float>(i), z = static_cast<float>(j);
                const float v = ((x - a.x) * (c.z - a.z) - (c.x - a.x) * (z - a.z)) / area, w = ((b.x - a.x) * (z - a.z) - (x - a.x) * (b.z - a.z)) / area;
                if (v < -1e-4f || w < -1e-4f || v + w > 1.0001f) continue;
                const size_t k = static_cast<size_t>(j) * nx_ + i;
                top_[k] = std::max(top_[k], a.y + v * (b.y - a.y) + w * (c.y - a.y));
                bare_[k] = std::max(bare_[k], top_[k]);
            }
        }
    }
}

std::optional<Matrix4> LitterBed::drop(const Piece& piece) {

    const float c = std::cos(piece.yaw), s = std::sin(piece.yaw), hx = 0.5f * piece.size.x * piece.scale, hz = 0.5f * piece.size.y * piece.scale;
    const float x = (piece.x - min_.x) / cell_, z = (piece.z - min_.y) / cell_;
    if (x < 1.f || z < 1.f || x > static_cast<float>(nx_ - 2) || z > static_cast<float>(nz_ - 2)) return std::nullopt;

    // What is under it, an ellipse of cells.
    struct Cell {
        size_t k;
        float x, z, out;// from its middle (m); 0 there, 1 at the rim
    };
    std::vector<Cell> under;
    const float reach = std::max(hx, hz);
    const int n = static_cast<int>(std::ceil(reach / cell_)), ci = static_cast<int>(std::lround(x)), cj = static_cast<int>(std::lround(z));
    for (int j = std::max(0, cj - n); j <= std::min(nz_ - 1, cj + n); ++j) {
        for (int i = std::max(0, ci - n); i <= std::min(nx_ - 1, ci + n); ++i) {
            const float dx = (static_cast<float>(i) - x) * cell_, dz = (static_cast<float>(j) - z) * cell_;
            // Its length lies along (c, -s), as a turn of `yaw` about y puts it.
            const float a = (dx * c - dz * s) / hx, b = (dx * s + dz * c) / hz, d = a * a + b * b;
            if (d <= 1.f) under.push_back({static_cast<size_t>(j) * nx_ + i, dx, dz, d});
        }
    }
    if (under.empty()) under.push_back({static_cast<size_t>(cj) * nx_ + ci, 0.f, 0.f, 0.f});

    // The plane it comes to rest on: the slope that fits best, as high as nearly all of what is under it.
    double sx = 0., sz = 0., sy = 0., xx = 0., zz = 0., xz = 0., xy = 0., zy = 0.;
    for (const Cell& u : under) {
        sx += u.x, sz += u.z, sy += top_[u.k];
    }
    const double m = static_cast<double>(under.size()), mx = sx / m, mz = sz / m, my = sy / m;
    for (const Cell& u : under) {
        const double a = u.x - mx, b = u.z - mz, h = top_[u.k] - my;
        xx += a * a, zz += b * b, xz += a * b, xy += a * h, zy += b * h;
    }
    const double det = xx * zz - xz * xz;
    float gx = 0.f, gz = 0.f;
    if (det > 1e-14) {
        gx = static_cast<float>((xy * zz - zy * xz) / det);
        gz = static_cast<float>((zy * xx - xy * xz) / det);
    }
    if (std::atan(std::hypot(gx, gz)) > piece.steepest) return std::nullopt;
    std::vector<float> over;
    over.reserve(under.size());
    for (const Cell& u : under) over.push_back(top_[u.k] - gx * u.x - gz * u.z);
    const auto high = over.begin() + static_cast<std::ptrdiff_t>(0.72f * static_cast<float>(over.size() - 1));
    std::nth_element(over.begin(), high, over.end());
    const float y = *high;

    for (const Cell& u : under) top_[u.k] = std::max(top_[u.k], y + gx * u.x + gz * u.z + piece.loft * piece.scale * (1.f - 0.5f * u.out));

    const Vector3 up = Vector3{-gx, 1.f, -gz}.normalize();
    Quaternion lie, turn, prop;
    lie.setFromUnitVectors({0.f, 1.f, 0.f}, up);
    turn.setFromAxisAngle({0.f, 1.f, 0.f}, piece.yaw);
    prop.setFromAxisAngle({1.f, 0.f, 0.f}, piece.prop);
    Matrix4 at;
    at.compose({piece.x, y + 0.8f * hz * std::abs(std::sin(piece.prop)), piece.z}, lie.multiply(turn).multiply(prop), {piece.scale, piece.scale, piece.scale});
    return at;
}

float LitterBed::sample(const std::vector<float>& of, float x, float z) const {

    const float fx = std::clamp((x - min_.x) / cell_, 0.f, static_cast<float>(nx_ - 1) - 0.001f), fz = std::clamp((z - min_.y) / cell_, 0.f, static_cast<float>(nz_ - 1) - 0.001f);
    const auto i = static_cast<size_t>(fx), j = static_cast<size_t>(fz), k = j * nx_ + i;
    const float a = fx - static_cast<float>(i), b = fz - static_cast<float>(j);
    return mix(mix(of[k], of[k + 1], a), mix(of[k + nx_], of[k + nx_ + 1], a), b);
}

// The cells a piece lies over, each with the height of its plane there and how far out that is, 0 its middle, 1 its rim.
template<class F>
void LitterBed::under(const Matrix4& at, const Vector2& size, F&& each) {

    const auto& e = at.elements;
    const Vector3 along{e[0], e[1], e[2]}, across{e[8], e[9], e[10]};
    // Its shadow on the ground is an ellipse; a piece on its edge has next to none.
    const float ax = 0.5f * size.x * along.x, az = 0.5f * size.x * along.z, bx = 0.5f * size.y * across.x, bz = 0.5f * size.y * across.z;
    const float det = ax * bz - bx * az;
    if (std::abs(det) < 0.1f * 0.25f * size.x * size.y * along.length() * across.length()) return;
    const float x = (e[12] - min_.x) / cell_, z = (e[14] - min_.y) / cell_, wide = std::hypot(ax, bx) / cell_, deep = std::hypot(az, bz) / cell_;
    for (int j = std::max(0, static_cast<int>(std::ceil(z - deep))); j <= std::min(nz_ - 1, static_cast<int>(std::floor(z + deep))); ++j) {
        for (int i = std::max(0, static_cast<int>(std::ceil(x - wide))); i <= std::min(nx_ - 1, static_cast<int>(std::floor(x + wide))); ++i) {
            const float dx = (static_cast<float>(i) - x) * cell_, dz = (static_cast<float>(j) - z) * cell_;
            const float u = (dx * bz - bx * dz) / det, v = (ax * dz - dx * az) / det, out = u * u + v * v;
            if (out <= 1.f) each(static_cast<size_t>(j) * nx_ + i, e[13] + 0.5f * (u * size.x * along.y + v * size.y * across.y), out);
        }
    }
}

void LitterBed::lay(const Matrix4& at, const Vector2& size, float loft) {

    loft *= Vector3{at.elements[0], at.elements[1], at.elements[2]}.length();
    // Not by more than what a piece is, however it leans.
    under(at, size, [&](size_t k, float y, float out) { top_[k] = std::clamp(y + loft * (1.f - 0.5f * out), top_[k], top_[k] + 2.f * loft); });
}

void LitterBed::take(const Matrix4& at, const Vector2& size, float loft) {

    loft *= Vector3{at.elements[0], at.elements[1], at.elements[2]}.length();
    // Only where nothing lies over it.
    under(at, size, [&](size_t k, float y, float out) {
        const float own = loft * (1.f - 0.5f * out);
        if (top_[k] < y + own + 0.6f * loft) top_[k] = std::max(top_[k] - own, bare_[k]);
    });
}

float LitterBed::height(float x, float z) const {

    const Vector2 most = high();
    return x < min_.x || z < min_.y || x > most.x || z > most.y ? ground_(x, z) : sample(top_, x, z);
}

float LitterBed::depth(float x, float z) const { return std::max(sample(top_, x, z) - sample(bare_, x, z), 0.f); }

Vector3 LitterBed::normal(float x, float z) const {

    const float e = 1.5f * cell_;
    return Vector3{height(x - e, z) - height(x + e, z), 2.f * e, height(x, z - e) - height(x, z + e)}.normalize();
}
