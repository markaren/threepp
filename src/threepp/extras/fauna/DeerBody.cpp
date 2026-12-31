#include "threepp/extras/fauna/Deer.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/geometry/Bake.hpp"
#include "threepp/extras/geometry/Sdf.hpp"
#include "threepp/extras/geometry/SkinWeights.hpp"
#include "threepp/extras/geometry/Unwrap.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <vector>

using namespace threepp;
using namespace threepp::fauna;

// Everything below is in centimetres of a stag that is 122 high at the withers: z toward the nose, y up, x to its left. The
// left half is worked out, and the other one is its mirror image.

namespace {

    using Rig = DeerRig;

    constexpr float PI = math::PI;
    constexpr float kHeight = 122.f;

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
    // The same place on its left side.
    inline Vector3 left(const Vector3& p) { return {std::abs(p.x), p.y, p.z}; }

    // ---------------------------------------------------------------- what tells one kind from another

    struct Build {
        float neck = 1.f; // how thick
        float mane = 1.f; // 0 none
        float head = 1.f; // how large
        float muzzle = 1.f;// how long
        float broad = 1.f;// its face
        float eyes = 1.f; // how large
        float depth = 1.f;// of the chest and belly
        float slim = 1.f; // how wide the trunk is
        float length = 1.f;
        float limbs = 1.f;// how thick
        float antlers = 0.f;
        int tines = 6;// on each side
        bool young = false;
    };

    Build buildOf(const DeerParams& params, math::Rng& dice) {
        Build b;
        if (params.kind == DeerKind::Hind) {
            b = {.neck = 0.80f, .mane = 0.f, .head = 1.005f, .broad = 0.94f, .depth = 0.97f, .slim = 0.95f, .length = 1.01f, .limbs = 0.95f};
        } else if (params.kind == DeerKind::Calf) {
            b = {.neck = 0.74f, .mane = 0.f, .head = 1.10f, .muzzle = 0.78f, .eyes = 1.18f, .depth = 0.84f, .slim = 0.84f, .length = 0.90f, .limbs = 1.04f, .young = true};
        } else {
            b.neck = 1.10f;
            b.antlers = dice.nextFloat(0.94f, 1.05f);
            b.tines = std::clamp((params.points + 1) / 2, 3, 7);
        }
        b.neck *= dice.nextFloat(0.97f, 1.03f), b.depth *= dice.nextFloat(0.98f, 1.03f), b.slim *= dice.nextFloat(0.98f, 1.03f), b.muzzle *= dice.nextFloat(0.98f, 1.02f);
        return b;
    }

    // ---------------------------------------------------------------- a solid drawn along a line

    // An outline square to the line: so far out over it, under it and to its sides. Over is the back of the trunk and the
    // front of a leg. `ridge` and `keel` draw it in toward the top and the bottom.
    struct Ring {
        Vector3 at;
        float over, under, side;
        float ridge = 0.f, keel = 0.f;
    };

    class Sweep {

    public:
        explicit Sweep(const std::vector<Ring>& rings) {
            constexpr int kPieces = 5;
            const auto curve = [](const auto& a, const auto& b, const auto& c, const auto& d, float t) {
                return b + ((c - a) + ((a * 2.f - b * 5.f + c * 4.f - d) + ((b - c) * 3.f + d - a) * t) * t) * (0.5f * t);
            };
            const size_t n = rings.size();
            for (size_t i = 0; i + 1 < n; ++i) {
                const Ring &a = rings[i > 0 ? i - 1 : 0], &b = rings[i], &c = rings[i + 1], &d = rings[std::min(i + 2, n - 1)];
                for (int k = 0; k < kPieces + (i + 2 == n ? 1 : 0); ++k) {
                    const float t = static_cast<float>(k) / kPieces;
                    Sample s;
                    s.ring.at = curve(a.at, b.at, c.at, d.at, t);
                    const auto f = [&](float Ring::*m) { return curve(a.*m, b.*m, c.*m, d.*m, t); };
                    s.ring.over = f(&Ring::over), s.ring.under = f(&Ring::under), s.ring.side = f(&Ring::side), s.ring.ridge = f(&Ring::ridge), s.ring.keel = f(&Ring::keel);
                    samples_.push_back(s);
                }
            }
            for (size_t i = 0; i < samples_.size(); ++i) samples_[i].way = unit(samples_[std::min(i + 1, samples_.size() - 1)].ring.at - samples_[i > 0 ? i - 1 : 0].ring.at);
            for (size_t i = 0; i + 1 < samples_.size(); ++i) {
                const Vector3 a = samples_[i].ring.at, d = samples_[i + 1].ring.at - a;
                pieces_.x[i] = a.x, pieces_.y[i] = a.y, pieces_.z[i] = a.z, pieces_.dx[i] = d.x, pieces_.dy[i] = d.y, pieces_.dz[i] = d.z, pieces_.over[i] = 1.f / std::max(d.lengthSq(), 1e-9f);
            }
            Box3 all;
            for (const auto& s : samples_) all.expandByPoint(s.ring.at);
            all.getCenter(middle_);
            for (const auto& s : samples_) reach_ = std::max(reach_, (s.ring.at - middle_).length() + std::max({s.ring.over, s.ring.under, s.ring.side}));
        }

        struct At {
            float distance;
            Vector3 way;
        };
        [[nodiscard]] float distance(const Vector3& p) const { return look(p).distance; }
        [[nodiscard]] At look(const Vector3& p) const {
            const auto [i, t] = nearest(p);
            const Sample &a = samples_[i], &b = samples_[i + 1];
            const Vector3 way = unit(mix(a.way, b.way, t)), across = unit(Vector3(1.f, 0.f, 0.f) - way * way.x), over = cross(way, across), q = p - mix(a.ring.at, b.ring.at, t);
            const auto f = [&](float Ring::*m) { return mix(a.ring.*m, b.ring.*m, t); };
            const float x = q.dot(across), y = q.dot(over), z = q.dot(way);
            const float high = y > 0.f ? f(&Ring::over) : f(&Ring::under);
            const float up = std::min(std::abs(y) / high, 1.f), side = f(&Ring::side) * (1.f - (y > 0.f ? f(&Ring::ridge) : f(&Ring::keel)) * up * up);
            return {sdf::ellipsoid({x, y, z}, {0.f, 0.f, 0.f}, {side, high, 0.6f * std::min(side, high)}), way};
        }
        // No nearer than this.
        [[nodiscard]] float atLeast(const Vector3& p) const { return (p - middle_).length() - reach_; }

    private:
        struct Sample {
            Ring ring;
            Vector3 way;
        };
        std::vector<Sample> samples_;
        Vector3 middle_;
        float reach_ = 0.f;

        // The pieces of the line, laid out so that many are measured at once.
        static constexpr size_t kMost = 64;
        struct Pieces {
            std::array<float, kMost> x, y, z, dx, dy, dz, over;// where each begins, how far it goes and one over the square of that
        };
        Pieces pieces_{};

        [[nodiscard]] std::pair<size_t, float> nearest(const Vector3& p) const {
            const size_t n = samples_.size() - 1;
            std::array<float, kMost> d, at;
            const Pieces& s = pieces_;
            for (size_t i = 0; i < n; ++i) {
                const float x = p.x - s.x[i], y = p.y - s.y[i], z = p.z - s.z[i];
                float t = (x * s.dx[i] + y * s.dy[i] + z * s.dz[i]) * s.over[i];
                t = t < 0.f ? 0.f : t;
                t = t > 1.f ? 1.f : t;
                const float a = x - s.dx[i] * t, b = y - s.dy[i] * t, c = z - s.dz[i] * t;
                at[i] = t, d[i] = a * a + b * b + c * c;
            }
            size_t which = 0;
            for (size_t i = 1; i < n; ++i)
                if (d[i] < d[which]) which = i;
            return {which, at[which]};
        }
    };

    // ---------------------------------------------------------------- the sculpt

    enum Region { Trunk,
                  Neck,
                  Face,
                  Fore,
                  Hind,
                  Dock,// the tail
                  regions };

    // In the frame of the head, whose origin is where it sits on the neck: z out to the nose, y up from the forehead.
    const Vector3 kEye{6.7f, 3.1f, 11.5f};
    constexpr float kEyeRadius = 1.95f;
    const Vector3 kGaze = unit({0.88f, 0.12f, 0.46f}), kFore = unit(cross(kGaze, {0.f, 1.f, 0.f})), kHigh = cross(kFore, kGaze);// the way it looks, and of its lids the way to the nose and up
    constexpr float kLidUp = 2.05f, kLidWide = 1.15f;// from the way it looks to the middle of the open lid, and from there to its edge (rad)
    const Vector3 kEarRoot{5.4f, 4.6f, -0.8f}, kEarUp = unit({0.80f, 0.54f, -0.26f});
    constexpr float kEarLength = 20.f;
    const Vector3 kBurr{4.5f, 11.6f, 1.8f};// where the antler sits on its stalk
    // The slit before the eye: how far out and how high it begins and ends.
    const Vector2 kGland{14.2f, 2.3f}, kGlandEnd{17.6f, 1.0f};
    const Vector3 kNose{0.f, 0.9f, 36.2f};// the middle of its bare tip
    constexpr float kMouth = 28.5f;       // where the corners of its mouth are

    constexpr float kTailOut = 0.9f;      // how far up its tail is, from where it hangs (rad)

    // The line between its lips, in height, at z.
    inline float lips(float z) { return mix(-4.4f, -2.9f, saturate((z - kMouth) / 8.5f)); }

    // How far a place is outside the opening between the lids, `a` from its middle toward the nose and `b` up, for a ball of the
    // usual size: round behind, and drawn out to a corner in front.
    inline float slitOf(float a, float b) {
        const float up = b + 0.12f * a, high = up > 0.f ? 1.14f : 0.96f;
        if (a < 0.f) return 0.78f * high * (std::hypot(a / 1.52f, up / high) - 1.f);
        return 0.78f * (std::abs(up) - high * (1.f - a * a / (1.75f * 1.75f)));
    }

    // How far a place is outside the left nostril, round in front and drawn out behind.
    inline float nostrilOf(const Vector3& p) {
        return std::min(sdf::cone(p, {1.75f, 0.75f, 38.0f}, {2.85f, 1.2f, 37.1f}, 0.75f, 0.68f), sdf::cone(p, {2.95f, 1.25f, 37.3f}, {3.65f, 0.1f, 36.0f}, 0.42f, 0.14f));
    }

    class Sculpt {

        struct Part {
            Sweep shape;
            float blend;
            Region region;
            float lies;// which way the hairs lie along it, 1 or -1
        };

    public:
        Build build;
        std::array<Vector3, Rig::count> joints;
        std::array<Vector3, 2> toes;// of the left hoof in front and behind: the middle of its sole

        explicit Sculpt(const Build& b): build(b) {

            const float n = b.neck, d = b.depth, w = b.slim, l = b.limbs, f = 48.f * (b.length - 1.f);// the neck goes with the chest
            const auto at = [&](float x, float y, float z) { return Vector3(x, y, z * b.length); };

            // The trunk, from the buttocks to the breast.
            parts_.push_back({Sweep({{at(0, 99, -59), 9.f, 12.f, 7.5f * w, .1f, .2f},
                                     {at(0, 100, -50), 17.f, 19.f, 13.f * w, .30f, .2f},
                                     {at(0, 100, -38), 19.2f, 21.f * d, 15.5f * w, .36f, .1f},
                                     {at(0, 99, -22), 18.8f, 21.5f * d, 15.5f * w, .34f, .05f},
                                     {at(0, 97, -6), 19.8f, 26.f * d, 17.8f * w, .36f, .05f},
                                     {at(0, 95, 10), 22.0f, 29.f * d, 18.f * w, .42f, .14f},
                                     {at(0, 95, 24), 23.2f, 30.5f * d, 16.2f * w, .56f, .25f},
                                     {at(0, 95.5f, 36), 23.0f, 30.f * d, 13.8f * w, .60f, .30f},
                                     {at(0, 95, 48), 18.f, 26.f * d, 11.5f * w, .45f, .30f},
                                     {at(0, 92, 57), 11.f, 16.f * d, 8.5f * w, .2f, .2f}}),
                              0.f, Trunk, -1.f});
            // The neck.
            parts_.push_back({Sweep({{{0.f, 95.f, 43.f + f}, 20.5f * mix(n, 1.f, .7f), 22.f * mix(n, 1.f, .6f), 11.5f * mix(n, 1.f, .5f), .55f, .2f},
                                     {{0.f, 106.f, 57.f + f}, 16.5f * mix(n, 1.f, .4f), 18.f * mix(n, 1.f, .2f), 9.8f * mix(n, 1.f, .3f), .45f, .2f},
                                     {{0.f, 118.f, 69.f + f}, 12.6f * n, 14.f * n, 8.2f * n, .35f, .15f},
                                     {{0.f, 129.f, 79.5f + f}, 10.4f * mix(n, 1.f, .3f), 11.4f * mix(n, 1.f, .1f), 7.6f * mix(n, 1.f, .2f), .3f, .15f},
                                     {{0.f, 138.f, 88.f + f}, 8.6f * b.head, 10.f * b.head, 6.7f * b.head * b.broad, .25f, .2f}}),
                              9.f, Neck, -1.f});
            // The shoulder blade with what covers it, and the muscle behind it down to the elbow.
            parts_.push_back({Sweep({{at(6.4f * w, 109, 34.f), 3.8f, 6.5f, 2.2f},
                                     {at(9.6f * w, 103, 39.5f), 6.8f, 9.f, 3.7f},
                                     {at(11.6f * w, 92, 46.f), 7.f, 9.5f, 4.5f},
                                     {at(11.8f * w, 83, 48.5f), 6.0f, 9.f, 4.9f}}),
                              9.f, Fore, 1.f});
            parts_.push_back({Sweep({{at(11.4f * w, 98, 32), 5.f, 6.5f, 3.4f},
                                     {at(12.6f * w, 86, 33), 7.f, 8.2f, 4.5f},
                                     {at(12.2f * w, 74, 33.0f), 6.0f, 6.0f, 4.4f}}),
                              7.f, Fore, 1.f});
            // From the elbow over the wrist to the fetlock.
            parts_.push_back({Sweep({{at(12.2f * w, 80, 41.f), 7.4f * l, 7.6f * l, 4.9f * l},
                                     {at(11.9f * w, 71, 37.f), 6.4f * l, 6.2f * l, 4.5f * l},
                                     {at(11.1f * w, 61, 36.f), 4.8f * l, 4.6f * l, 3.7f * l},
                                     {at(10.0f * w, 50, 36.7f), 3.1f * l, 3.0f * l, 2.6f * l},
                                     {at(9.6f * w, 43, 37.4f), 2.9f * l, 2.9f * l, 2.75f * l},
                                     {at(9.5f * w, 39, 37.4f), 2.75f * l, 3.0f * l, 2.65f * l},
                                     {at(9.4f * w, 34, 37.f), 1.95f * l, 2.3f * l, 1.9f * l},
                                     {at(9.3f * w, 24, 36.8f), 1.7f * l, 2.2f * l, 1.75f * l},
                                     {at(9.2f * w, 17, 36.6f), 1.9f * l, 2.4f * l, 2.0f * l},
                                     {at(9.2f * w, 13, 36.7f), 2.35f * l, 2.8f * l, 2.45f * l}}),
                              7.f, Fore, 1.f});
            // The haunch, down to the stifle; the gaskin, the hock and down to the fetlock.
            parts_.push_back({Sweep({{at(7.0f * w, 109, -39), 10.f, 14.f, 6.f},
                                     {at(9.4f * w, 100, -40.5f), 14.f, 18.f, 6.8f},
                                     {at(10.8f * w, 90, -39), 15.f, 17.f, 6.5f},
                                     {at(11.8f * w, 81, -35.5f), 13.f, 14.0f, 5.7f},
                                     {at(12.1f * w, 73, -33), 9.8f, 10.0f, 4.9f}}),
                              9.f, Hind, 1.f});
            parts_.push_back({Sweep({{at(12.1f * w, 75, -32.f), 9.5f * l, 9.5f * l, 5.0f * l},
                                     {at(11.8f * w, 66, -37.5f), 7.2f * l, 7.2f * l, 4.4f * l},
                                     {at(11.0f * w, 58.5f, -45.f), 4.6f * l, 4.6f * l, 3.2f * l},
                                     {at(10.4f * w, 51, -51.8f), 3.3f * l, 3.7f * l, 2.45f * l},
                                     {at(10.1f * w, 44, -52.8f), 2.7f * l, 3.1f * l, 2.25f * l},
                                     {at(9.8f * w, 36, -52.6f), 2.0f * l, 2.6f * l, 1.85f * l},
                                     {at(9.5f * w, 25, -52.5f), 1.85f * l, 2.35f * l, 1.75f * l},
                                     {at(9.3f * w, 17, -52.5f), 2.0f * l, 2.5f * l, 2.0f * l},
                                     {at(9.2f * w, 13.3f, -52.4f), 2.35f * l, 2.8f * l, 2.45f * l}}),
                              7.f, Hind, 1.f});
            // The tendon behind the shin up to the point of the hock, with a hollow between.
            parts_.push_back({Sweep({{at(11.4f * w, 68, -45.8f), 1.8f * l, 1.8f * l, 1.4f * l},
                                     {at(10.8f * w, 61, -50.6f), 2.2f * l, 1.3f * l, 1.0f * l},
                                     {at(10.4f * w, 55.5f, -55.6f), 2.2f * l, 1.6f * l, 1.35f * l},
                                     {at(10.2f * w, 49, -56.f), 1.5f * l, 1.3f * l, 1.3f * l}}),
                              2.8f, Hind, 1.f});
            // The tail, held out so that it has a skin of its own all round. Hanging, it would grow together with the rump.
            const Vector3 dock = at(0, 110, -56);
            const auto out = [&](float y, float z) { return dock + (at(0, y, z) - dock).applyAxisAngle({1.f, 0.f, 0.f}, kTailOut); };
            parts_.push_back({Sweep({{out(111, -55.f), 3.f, 3.f, 3.2f}, {out(107, -61.5f), 2.3f, 2.3f, 2.8f}, {out(101, -65.f), 1.5f, 1.7f, 2.2f}, {out(95.5f, -66.5f), .8f, .9f, 1.2f}}), 3.f, Dock, 1.f});

            origin_ = {0.f, 138.f, 88.f + f};
            face_.emplace(std::vector<Ring>{{{0.f, 0.f, -2.f}, 7.4f, 6.5f, 5.6f, .20f, .25f},
                                            {{0.f, 0.f, 2.f}, 8.4f, 8.4f, 6.4f, .15f, .40f},
                                            {{0.f, 0.f, 6.f}, 8.9f, 9.9f, 7.0f, .15f, .48f},
                                            {{0.f, 0.f, 11.5f}, 7.7f, 10.2f, 7.1f, .22f, .52f},
                                            {{0.f, 0.f, 16.f}, 6.2f, 10.0f, 6.9f, .42f, .54f},
                                            {{0.f, 0.f, 21.f}, 5.0f, 9.2f, 6.2f, .52f, .52f},
                                            {{0.f, 0.f, 25.f}, 4.2f, 7.9f, 5.3f, .54f, .46f},
                                            {{0.f, 0.f, 29.f}, 3.5f, 6.9f, 4.6f, .48f, .38f},
                                            {{0.f, 0.f, 33.f}, 3.0f, 6.2f, 4.3f, .34f, .30f},
                                            {{0.f, 0.f, 36.f}, 2.4f, 5.2f, 3.9f, .20f, .25f}});
            gland_ = {beside(kGland.y, kGland.x), kGland.y, kGland.x}, glandEnd_ = {beside(kGlandEnd.y, kGlandEnd.x), kGlandEnd.y, kGlandEnd.x};

            auto& j = joints;
            j[Rig::Pelvis] = at(0, 105, -42), j[Rig::Loin] = at(0, 108, -22), j[Rig::Back] = at(0, 108, 0), j[Rig::Chest] = at(0, 105, 24);
            j[Rig::NeckLow] = {0.f, 99.f, 47.f + f}, j[Rig::NeckMid] = {0.f, 114.f, 64.f + f}, j[Rig::NeckTop] = {0.f, 127.5f, 78.f + f}, j[Rig::Head] = origin_ + Vector3(0.f, 1.f, 0.f);
            j[Rig::Jaw] = fromHead({0.f, 0.f, 3.5f}), j[Rig::EarLeft] = fromHead(kEarRoot), j[Rig::LidLeft] = fromHead(kEye);
            j[Rig::BladeLeft] = at(6.5f * w, 114, 33), j[Rig::ArmLeft] = at(12.f * w, 84.5f, 49), j[Rig::ForearmLeft] = at(12.f * w, 72, 33.5f);
            j[Rig::ShinLeft] = at(9.6f * w, 41, 37.3f), j[Rig::PasternLeft] = at(9.2f * w, 13, 36.5f), j[Rig::HoofLeft] = at(9.2f * w, 5.6f, 0) + Vector3(0.f, 0.f, 36.5f * b.length + 4.4f);
            j[Rig::ThighLeft] = at(9.5f * w, 98, -42), j[Rig::GaskinLeft] = at(12.2f * w, 74, -25), j[Rig::HockLeft] = at(10.3f * w, 50, -52.6f);
            j[Rig::HindPasternLeft] = at(9.2f * w, 13.3f, -52.4f), j[Rig::HindHoofLeft] = at(9.2f * w, 5.6f, 0) + Vector3(0.f, 0.f, -52.4f * b.length + 4.6f);
            j[Rig::Tail] = dock, j[Rig::TailTip] = out(103, -64);
            j[Rig::FlankLeft] = j[Rig::GaskinLeft];
            for (const auto& [from, to] : {std::pair{Rig::EarLeft, Rig::EarRight}, {Rig::LidLeft, Rig::LidRight}, {Rig::FlankLeft, Rig::FlankRight}}) j[to] = {-j[from].x, j[from].y, j[from].z};
            for (int k = 0; k < 6; ++k) j[static_cast<size_t>(Rig::BladeRight + k)] = mirrored(j[static_cast<size_t>(Rig::BladeLeft + k)]);
            for (int k = 0; k < 5; ++k) j[static_cast<size_t>(Rig::ThighRight + k)] = mirrored(j[static_cast<size_t>(Rig::ThighLeft + k)]);
            toes = {Vector3(9.2f * w, 0.f, 36.5f * b.length + 7.0f), Vector3(9.2f * w, 0.f, -52.4f * b.length + 7.2f)};

            grow();
        }

        static Vector3 mirrored(const Vector3& p) { return {-p.x, p.y, p.z}; }

        // Between the frame of the head and the body's.
        [[nodiscard]] Vector3 inHead(const Vector3& p) const {
            const Vector3 q = (p - origin_) * (1.f / build.head);
            Vector3 h{q.x / build.broad, q.dot(kUp), q.dot(kOut)};
            if (h.z > 14.f) h.z = 14.f + (h.z - 14.f) / build.muzzle;
            return h;
        }
        [[nodiscard]] Vector3 fromHead(Vector3 h) const {
            if (h.z > 14.f) h.z = 14.f + (h.z - 14.f) * build.muzzle;
            h.x *= build.broad;
            return origin_ + turnedFromHead(h) * build.head;
        }
        [[nodiscard]] static Vector3 turnedFromHead(const Vector3& h) { return Vector3(h.x, 0.f, 0.f) + kUp * h.y + kOut * h.z; }

        // All of it but its antlers.
        [[nodiscard]] float operator()(const Vector3& at) const { return trunkAndLimbs(at, true); }
        [[nodiscard]] float trunkAndLimbs(const Vector3& at, bool tail) const {
            const Vector3 p = left(at);
            float d = parts_[0].shape.distance(p);
            for (size_t i = 1; i < parts_.size(); ++i) {
                const Part& part = parts_[i];
                if (part.region == Dock && !tail) continue;
                if (part.shape.atLeast(p) < d + part.blend) d = sdf::join(d, part.shape.distance(p), part.blend);
            }
            d = sdf::join(d, trunkDetails(p), 6.f);
            if ((p - origin_).length() < 52.f * build.head) d = sdf::join(d, head(inHead(p)) * (build.head * std::min(build.broad, 1.f)), 4.f);
            if (p.y < 22.f) {
                for (int k = 0; k < 2; ++k) {
                    if (const Vector3 q = p - toes[static_cast<size_t>(k)]; q.length() < 26.f) d = foot(d, q);
                }
            }
            return d;
        }

        // How much of a place on the skin is tail, 0 to 1: as far as it stands out of where the rump would be without one.
        [[nodiscard]] float tailAt(const Vector3& at) const {
            for (const Part& part : parts_)
                if (part.region == Dock && part.shape.atLeast(left(at)) < 1.f) return ramp(0.4f, 2.6f, trunkAndLimbs(at, false));
            return 0.f;
        }

        // `fine` with its furrows and pearls, which are for the pictures.
        [[nodiscard]] float antler(const Vector3& at, bool fine = true) const {
            const Vector3 p = left(at);
            float d = 1e9f;
            for (const auto& line : antler_) {
                if ((p - line.middle).length() - line.reach < std::min(d + 1.5f, 12.f)) d = sdf::join(d, sdf::tube(p, line.knots), 1.1f);
            }
            if (d > 2.f) return d;
            // the burr, a ring of knobs
            const Vector3 h = inHead(p) - kBurr;
            const Vector3 up = unit({0.18f, 0.72f, -0.62f});
            const float off = h.dot(up), out = (h - up * off).length();
            const float knobs = 0.35f * sdf::noise(h * 1.6f, 7);
            d = sdf::join(d, std::hypot(std::max(out - 2.0f, 0.f), 1.25f * off) - 1.05f - knobs, 0.7f);
            if (!fine) return d;
            const float rough = roughAntler(p);
            if (rough > 0.f) d += rough * (0.10f * sdf::ridged(Vector3(p.x, 0.22f * p.y, p.z) * 1.5f, 2, 3) - 0.13f * std::max(sdf::noise(p * 1.7f, 5), 0.f));
            return d;
        }
        // 1 low on the beam and 0 where it is worn smooth.
        [[nodiscard]] float roughAntler(const Vector3& at) const {
            const Vector3 p = left(at);
            float near = 1e9f;
            for (const auto& line : antler_) near = std::min(near, (p - line.knots.back().at).length());
            return ramp(2.5f, 10.f, near);
        }
        [[nodiscard]] bool hasAntlers() const { return !antler_.empty(); }
        // All of it.
        [[nodiscard]] float whole(const Vector3& p, bool fine = true) const { return hasAntlers() && p.y > crown_ ? std::min((*this)(p), antler(p, fine)) : (*this)(p); }
        [[nodiscard]] bool onAntler(const Vector3& p) const { return hasAntlers() && p.y > crown_ && antler(p) < (*this)(p); }

        // Which parts a place on the skin belongs to, adding up to 1, and the way the hairs lie there.
        // How deep a point of the head is in it, were its mouth shut.
        [[nodiscard]] float deep(const Vector3& h) const { return -bones(h); }

        struct Where {
            std::array<float, regions> of{};
            Vector3 flow;
        };
        [[nodiscard]] Where where(const Vector3& at) const {
            const Vector3 p = left(at), h = inHead(p);
            Where w;
            constexpr float kSoft = 1.6f;
            const float face = (p - origin_).length() < 52.f * build.head ? bones(h) * build.head : 1e3f;
            std::array<Sweep::At, 16> looks;
            float least = face;
            for (size_t i = 0; i < parts_.size(); ++i) {
                const float far = parts_[i].shape.atLeast(p);
                looks[i] = far > least + 7.f * kSoft ? Sweep::At{far, {}} : parts_[i].shape.look(p);
                least = std::min(least, looks[i].distance);
            }
            const auto share = [&](float x) { return std::exp(-(x - least) / kSoft); };
            for (size_t i = 0; i < parts_.size(); ++i) {
                const float s = share(looks[i].distance);
                if (s < 1e-3f) continue;
                w.of[parts_[i].region] += s;
                w.flow += looks[i].way * (s * parts_[i].lies);
            }
            const float s = share(face);
            w.of[Face] += s;
            const Vector3 away = unit(h - Vector3(0.f, 0.5f, 43.f)) + Vector3(0.f, 0.f, -0.7f);
            w.flow += Sculpt::turnedFromHead(away) * s;
            float sum = 0.f;
            for (const float x : w.of) sum += x;
            for (float& x : w.of) x /= sum;
            // Down the sides of the trunk and the neck as well as along them.
            w.flow = unit(w.flow, {0.f, 0.f, -1.f}) + Vector3(0.f, -0.45f, 0.f) * (w.of[Trunk] + 0.5f * w.of[Neck]);
            return w;
        }

        // How deep a place, in the frame of the head, is in the ear, 0..1, and how far up it.
        [[nodiscard]] static std::pair<float, float> inEar(const Vector3& h) {
            const Vector3 q = left(h) - kEarRoot;
            const float v = q.dot(kEarUp), off = (q - kEarUp * v).length();
            return {ramp(1.f, 4.f, v) * ramp(8.f, 6.5f, off), saturate(v / kEarLength)};
        }
        static Vector3 earOpen() {
            const Vector3 f{0.42f, -0.05f, 0.90f};
            return unit(f - kEarUp * f.dot(kEarUp));
        }

    private:
        static inline const Vector3 kOut = unit({0.f, -0.34f, 0.94f}), kUp = unit({0.f, 0.94f, 0.34f});

        struct Line {
            std::vector<sdf::Knot> knots;
            Vector3 middle;
            float reach = 0.f;
        };
        std::vector<Part> parts_;
        std::optional<Sweep> face_;
        std::vector<Line> antler_;
        Vector3 origin_, gland_, glandEnd_;
        float crown_ = 0.f;// no antler is lower

        // How far out the side of the face is there.
        [[nodiscard]] float beside(float y, float z) const {
            float x = 9.f;
            for (int i = 0; i < 24; ++i) x -= 0.9f * bones({x, y, z});
            return x;
        }

        // Bones that show under the skin.
        [[nodiscard]] float trunkDetails(const Vector3& p) const {
            const float l = build.length, w = build.slim;
            float d = sdf::ellipsoid(p, {9.6f * w, 108.5f, -25.f * l}, {4.2f, 3.6f, 6.5f});             // the point of the hip
            d = std::min(d, sdf::ellipsoid(p, {5.0f * w, 104.f, -57.5f * l}, {3.0f, 4.0f, 3.2f}));       // and of the buttock
            return std::min(d, sdf::ellipsoid(p, {10.6f * w, 85.f, 50.5f * l}, {3.6f, 4.8f, 3.6f}));     // and of the shoulder
        }

        // The skull and what is on it, but for its openings.
        [[nodiscard]] float bones(const Vector3& p) const {
            float d = face_->distance(p);
            d = sdf::join(d, sdf::ellipsoid(p, {5.9f, 3.3f, 11.2f}, {2.6f, 3.0f, 3.5f}), 2.2f);                    // round the eye
            d = sdf::join(d, sdf::ellipsoid(p, {6.0f, 5.2f, 11.0f}, {2.2f, 1.0f, 3.2f}), 1.7f);                    // the brow, out over it
            d = sdf::join(d, sdf::cone(p, {7.1f, 0.0f, 13.2f}, {7.1f, 0.6f, 3.f}, 1.2f, 1.0f), 3.2f);              // the arch below and behind it
            d = sdf::join(d, sdf::ellipsoid(p, {4.6f, -3.7f, 7.8f}, {2.6f, 5.8f, 5.6f}), 3.4f);                    // the muscle of the jaw
            d = sdf::join(d, sdf::cone(p, {6.3f, -0.8f, 14.5f}, {5.0f, -2.8f, 22.f}, 1.0f, 0.5f), 3.0f);          // the crest along the cheek
            d = sdf::join(d, sdf::cone(p, {1.2f, 4.7f, 17.f}, {1.1f, 1.8f, 34.f}, 1.35f, 1.1f), 1.8f);             // the bridge of the nose
            if (build.antlers > 0.f) d = sdf::join(d, sdf::cone(p, {3.4f, 6.2f, 6.2f}, kBurr, 2.7f, 1.95f), 2.6f); // the stalks
            else d = sdf::join(d, sdf::ellipsoid(p, {2.4f, 6.6f, 4.6f}, {2.8f, 2.1f, 3.6f}), 2.f);
            d = sdf::join(d, sdf::ellipsoid(p, {2.4f, -0.9f, 34.0f}, {2.35f, 2.3f, 3.6f}), 1.4f);                  // the upper lip
            d = sdf::join(d, sdf::ellipsoid(p, {0.f, -1.6f, 35.5f}, {3.4f, 1.7f, 2.0f}), 1.0f);
            d = sdf::join(d, sdf::meet(sdf::ellipsoid(p, kNose, {3.45f, 2.45f, 2.9f}), 0.98f * (p.z - 38.5f - 0.17f * (p.y - 1.5f)), 0.9f), 0.8f);// the nose, blunt
            d = sdf::join(d, sdf::ellipsoid(p, {0.f, -4.4f, 32.6f}, {2.6f, 1.7f, 2.9f}), 1.2f);                    // the chin
            return d;
        }

        [[nodiscard]] float head(const Vector3& p) const {
            float d = bones(p);
            // the lower lip ends behind the upper one
            if (p.z > 30.f) d = sdf::cut(d, std::max(p.y - lips(p.z), 0.8f * (36.9f + 0.75f * (p.y + 3.1f) - p.z)), 0.6f);
            // the ear: a leaf of skin rolled up at its foot, hollow toward the front and the side
            {
                const Vector3 open = earOpen(), wide = cross(kEarUp, open), q = p - kEarRoot;
                const float v = q.dot(kEarUp), u = q.dot(wide), t = saturate((v + 2.5f) / (kEarLength + 2.5f));
                const float half = 4.6f * std::pow(std::max(std::sin(PI * mix(0.17f, 1.f, std::pow(t, 0.92f))), 0.f), 0.72f) + 0.15f;
                const float w = q.dot(open) - mix(0.24f, 0.075f, t) * u * u + 1.9f * (1.f - t);
                const float edge = std::abs(u) - half, thick = std::abs(w) - mix(0.50f, 0.24f, t), end = std::max(v - kEarLength, -3.5f - v);
                d = sdf::join(d, std::max({0.75f * edge, 0.75f * thick, end}), 1.9f);
            }
            // the eye: lids round the ball, with an opening between
            {
                const Vector3 q = (p - kEye) * (1.f / build.eyes);
                const float round = q.length();
                if (round < 6.f) {
                    const float opening = q.dot(kGaze) > 0.f ? slitOf(q.dot(kFore), q.dot(kHigh)) : 1.f;
                    d = sdf::join(d, build.eyes * (round - kEyeRadius - 0.34f), 1.3f);
                    d = sdf::cut(d, build.eyes * std::max(opening, round - kEyeRadius - 1.2f), 0.15f);
                    d = std::max(d, build.eyes * (kEyeRadius + 0.03f - round));
                }
            }
            // the gland before the eye, a slit
            d = sdf::cut(d, sdf::cone(p, gland_, glandEnd_, 0.30f, 0.10f), 0.5f);
            // the nostrils and the furrow between them
            if (p.z > 33.f) {
                d = sdf::cut(d, nostrilOf(p), 0.3f);
                d = sdf::cut(d, sdf::cone(p, {0.f, 0.2f, 38.4f}, {0.f, -2.8f, 37.6f}, 0.10f, 0.16f), 0.3f);
            }
            // the mouth, right through, so that it can open
            if (p.z > kMouth - 3.f) d = sdf::cut(d, std::max(std::abs(p.y - lips(p.z)) - 0.16f, kMouth - p.z), 0.25f);
            return d;
        }

        // What is below the fetlock, `p` from the middle of the sole, and the shank `d` runs into it.
        [[nodiscard]] float foot(float d, const Vector3& p) const {
            const float l = build.limbs;
            const float x = std::abs(p.x) / l;// the two toes are alike
            const Vector3 q{x, p.y, p.z};
            d = sdf::join(d, sdf::cone(q, {0.9f, 13.f, -6.7f}, {1.45f, 6.6f, -2.3f}, 2.0f, 1.75f), 1.3f);
            // the hoof: round in front and outside, flat within and below, drawn out to its tip
            const float skew = q.z + 0.55f * (q.y - 1.f);
            float claw = sdf::ellipsoid({q.x, q.y, skew}, {1.35f, 0.4f, -0.1f}, {1.7f - 0.028f * (q.z + 4.f), 6.6f, 4.9f});
            claw = std::max(claw, 0.8f * (q.y + 0.52f * q.z - 5.4f));// the coronet slopes back
            claw = std::max({claw, -q.y, 0.17f + 0.02f * std::max(q.z, 0.f) - q.x});
            d = sdf::join(d, claw, 0.35f);
            // the two small ones behind
            d = sdf::join(d, sdf::cone(q, {1.6f, 11.6f, -9.0f}, {1.85f, 8.2f, -9.9f}, 0.95f, 0.55f), 0.6f);
            return d;
        }

        // The antlers: a beam that sweeps back, out and in again, with its tines.
        void grow() {
            if (build.antlers <= 0.f) return;
            const float s = build.antlers;
            const Vector3 drawn{4.6f, 12.4f, 4.4f};// where the burr is in the lines below
            crown_ = fromHead({0.f, 8.f, 9.f}).y;
            const auto line = [&](const std::vector<Vector3>& through, float from, float to, float power) {
                // through all of these places, smoothly
                Line l;
                const size_t n = through.size();
                constexpr int kPieces = 5;
                for (size_t i = 0; i + 1 < n; ++i) {
                    const Vector3 &a = through[i > 0 ? i - 1 : 0], &b = through[i], &c = through[i + 1], &d = through[std::min(i + 2, n - 1)];
                    for (int k = 0; k < kPieces + (i + 2 == n ? 1 : 0); ++k) {
                        const float t = static_cast<float>(k) / kPieces, all = (static_cast<float>(i) + t) / static_cast<float>(n - 1);
                        const Vector3 q = b + ((c - a) + ((a * 2.f - b * 5.f + c * 4.f - d) + ((b - c) * 3.f + d - a) * t) * t) * (0.5f * t);
                        l.knots.push_back({fromHead(kBurr + (q - drawn) * s), build.head * mix(from, to, std::pow(all, power))});
                    }
                }
                Box3 box;
                for (const auto& k : l.knots) box.expandByPoint(k.at);
                box.getCenter(l.middle);
                for (const auto& k : l.knots) l.reach = std::max(l.reach, (k.at - l.middle).length() + k.radius);
                antler_.push_back(std::move(l));
            };
            line({{4.4f, 11.6f, 5.0f}, {5.6f, 14.8f, 2.2f}, {10.f, 20.5f, -4.f}, {17.f, 28.5f, -13.f}, {24.5f, 38.5f, -21.f}, {29.5f, 50.f, -25.5f}, {31.f, 60.f, -26.f}}, 2.25f, 1.65f, 0.7f);
            line({{4.9f, 13.4f, 3.8f}, {7.4f, 15.6f, 9.5f}, {10.6f, 19.6f, 15.5f}, {12.6f, 26.f, 19.f}}, 1.5f, 0.22f, 1.3f);                                                    // over the brow
            if (build.tines >= 5) line({{6.8f, 16.3f, 0.6f}, {11.f, 19.6f, 6.6f}, {15.f, 25.2f, 10.8f}, {16.4f, 31.f, 12.f}}, 1.3f, 0.2f, 1.3f);                                 // the one above it
            if (build.tines >= 4) line({{19.5f, 31.6f, -16.f}, {25.f, 35.f, -9.f}, {30.f, 40.6f, -4.f}, {32.f, 47.f, -2.4f}}, 1.45f, 0.22f, 1.3f);                               // half way up
            line({{31.f, 60.f, -26.f}, {33.6f, 65.f, -21.5f}, {36.f, 71.5f, -18.5f}, {36.f, 78.f, -17.5f}}, 1.6f, 0.2f, 1.2f);                                                    // and those of the crown
            if (build.tines >= 6) line({{31.f, 60.f, -26.f}, {33.6f, 67.f, -29.f}, {35.5f, 75.f, -31.f}, {34.6f, 82.f, -31.5f}}, 1.5f, 0.2f, 1.2f);
            line({{31.f, 60.f, -26.f}, {30.2f, 67.f, -27.f}, {27.6f, 74.f, -27.5f}, {24.4f, 80.f, -27.f}}, 1.5f, 0.2f, 1.2f);
            if (build.tines >= 7) line({{31.4f, 63.5f, -27.f}, {30.4f, 69.f, -32.5f}, {28.f, 75.5f, -36.5f}}, 1.2f, 0.2f, 1.2f);
        }
    };

    // ---------------------------------------------------------------- the bones that hold it

    // The bone that each hangs on.
    constexpr std::array<int, Rig::count> kParents{
            -1, Rig::Pelvis, Rig::Loin, Rig::Back, Rig::Chest, Rig::NeckLow, Rig::NeckMid, Rig::NeckTop, Rig::Head, Rig::Head, Rig::Head, Rig::Head, Rig::Head,
            Rig::Chest, Rig::BladeLeft, Rig::ArmLeft, Rig::ForearmLeft, Rig::ShinLeft, Rig::PasternLeft,
            Rig::Chest, Rig::BladeRight, Rig::ArmRight, Rig::ForearmRight, Rig::ShinRight, Rig::PasternRight,
            Rig::Pelvis, Rig::ThighLeft, Rig::GaskinLeft, Rig::HockLeft, Rig::HindPasternLeft,
            Rig::Pelvis, Rig::ThighRight, Rig::GaskinRight, Rig::HockRight, Rig::HindPasternRight,
            Rig::Pelvis, Rig::Tail,
            Rig::Loin, Rig::Loin};

    std::shared_ptr<BufferGeometry> geometryOf(const std::vector<Vector3>& at, const std::vector<unsigned int>& index) {
        std::vector<float> p;
        p.reserve(3 * at.size());
        for (const auto& v : at) p.insert(p.end(), {v.x, v.y, v.z});
        auto g = BufferGeometry::create();
        g->setIndex(index);
        g->setAttribute("position", FloatBufferAttribute::create(p, 3));
        return g;
    }
    std::vector<Vector3> vectorsOf(const BufferGeometry& g, const char* name) {
        const auto& a = g.getAttribute<float>(name)->array();
        std::vector<Vector3> all(a.size() / 3);
        for (size_t i = 0; i < all.size(); ++i) all[i].set(a[3 * i], a[3 * i + 1], a[3 * i + 2]);
        return all;
    }

    // The whole of it in one plain skin, with the weights that all else gets its own from.
    std::shared_ptr<BufferGeometry> held(const Sculpt& sculpt) {
        const auto plain = sdf::mesh(sculpt, {{-34.f, -1.f, -80.f}, {34.f, 170.f, 138.f}}, 1.1f, {.crumbs = 0.05f}).geometry();

        std::vector<std::shared_ptr<Bone>> bones;
        for (size_t b = 0; b < sculpt.joints.size(); ++b) {
            bones.push_back(Bone::create());
            const int on = kParents[b];
            bones[b]->position.copy(on < 0 ? sculpt.joints[b] : sculpt.joints[b] - sculpt.joints[static_cast<size_t>(on)]);
            if (on >= 0) bones[static_cast<size_t>(on)]->add(bones[b]);
        }
        bones[0]->updateMatrixWorld(true);
        SkinOptions options;
        options.leaveOut = {Rig::Jaw, Rig::LidLeft, Rig::LidRight, Rig::Tail, Rig::TailTip, Rig::FlankLeft, Rig::FlankRight};
        const Vector3 ear = sculpt.fromHead(kEarRoot + kEarUp * kEarLength);
        options.ends = {{Rig::Head, sculpt.fromHead({0.f, 0.f, 35.f})}, {Rig::EarLeft, ear}, {Rig::EarRight, Sculpt::mirrored(ear)}};
        for (int k = 0; k < 2; ++k) {
            const Vector3 side{k == 0 ? 1.f : -1.f, 1.f, 1.f};
            options.ends[Rig::HoofLeft + 6 * k] = sculpt.toes[0] * side + Vector3(0.f, 1.f, 3.f);
            options.ends[Rig::HindHoofLeft + 5 * k] = sculpt.toes[1] * side + Vector3(0.f, 1.f, 3.f);
        }
        auto weights = skinWeights(*plain, *Skeleton::create(bones), options);
        const auto at = vectorsOf(*plain, "position");
        // Belly and flanks hang from the trunk: an elbow that comes up does not take them along.
        for (size_t i = 0; i < at.size(); ++i) {
            const auto w = weights.of(i);
            const float z = at[i].z / sculpt.build.length, stays = ramp(-23.f, -9.f, z) * ramp(28.f, 18.f, z) * ramp(50.f, 56.f, at[i].y);
            for (size_t b = Rig::BladeLeft; b <= Rig::HoofRight; ++b) w[Rig::Back] += w[b] * stays, w[b] *= 1.f - stays;
        }
        // From the thigh to the ribs the skin gives way little by little. The knee comes far forward and goes far back, and in a
        // short stretch the skin before it would fold. Halfway it is held by the flank.
        for (size_t i = 0; i < at.size(); ++i) {
            const auto w = weights.of(i);
            const float y = at[i].y, z = at[i].z / sculpt.build.length;
            const auto along = [&](float a, float b, float c, float d) {// at heights of 70, 80, 92 and 104
                return y < 80.f ? mix(a, b, saturate((y - 70.f) / 10.f)) : (y < 92.f ? mix(b, c, (y - 80.f) / 12.f) : mix(c, d, saturate((y - 92.f) / 12.f)));
            };
            const float from = along(-26.f, -32.f, -42.f, -46.f), to = along(-3.f, -2.f, -2.f, -4.f), t = saturate((z - from) / (to - from));
            const float low = ramp(58.f, 66.f, y), here = ramp(-46.f, -30.f, z) * low;
            for (const int side : {0, 1}) {
                const std::span<float> leg = w.subspan(static_cast<size_t>(Rig::ThighLeft + 5 * side), 5);
                const float was = std::accumulate(leg.begin(), leg.end(), 0.f), x = side == 0 ? at[i].x : -at[i].x;
                float held = 0.f, flank = 0.f;
                if (x > 0.f) {
                    const float most = ramp(114.f, 92.f, y) * ramp(1.f, 9.f, x / sculpt.build.slim), all = mix(was, most * (1.f - t), here);
                    flank = most * (1.f - std::abs(2.f * t - 1.f)) * ramp(104.f, 86.f, y) * here;
                    held = std::max(all - 0.5f * flank, 0.f), flank = std::min(flank, 1.f - held);
                } else {
                    held = was * (1.f - ramp(-26.f, -14.f, z) * low);
                }
                if (was > 1e-4f) {
                    for (float& of : leg) of *= held / was;
                } else {
                    leg[0] = 0.6f * held, leg[1] = 0.4f * held;
                }
                w[static_cast<size_t>(Rig::FlankLeft + side)] = flank;
                w[Rig::Back] += was - held - flank;
            }
        }
        // The trunk goes from one bone of the spine to the next by where it is along it, so slowly that it does not fold.
        for (size_t i = 0; i < at.size(); ++i) {
            constexpr std::array<std::pair<int, float>, 4> spine{{{Rig::Pelvis, -46.f}, {Rig::Loin, -20.f}, {Rig::Back, 8.f}, {Rig::Chest, 42.f}}};// each and its middle
            const auto w = weights.of(i);
            const float z = at[i].z / sculpt.build.length;
            float all = 0.f;
            for (const auto& [bone, middle] : spine) all += w[static_cast<size_t>(bone)];
            all = std::max(all, 0.f);
            for (size_t k = 0; k < spine.size(); ++k) {
                const float from = k > 0 ? ramp(spine[k - 1].second, spine[k].second, z) : 1.f, to = k + 1 < spine.size() ? ramp(spine[k].second, spine[k + 1].second, z) : 0.f;
                w[static_cast<size_t>(spine[k].first)] = all * (from - to);
            }
        }
        // The breast between its legs stays with the ribs when a leg goes back.
        for (size_t i = 0; i < at.size(); ++i) {
            const auto w = weights.of(i);
            const Vector3 p = left(at[i]);
            const float ribs = ramp(7.5f, 5.f, p.x / sculpt.build.slim) * ramp(56.f, 62.f, p.y);
            for (const int side : {0, 6}) {
                for (const auto& [bone, share] : {std::pair{Rig::ArmLeft, 0.6f}, {Rig::ForearmLeft, 1.f}, {Rig::ShinLeft, 1.f}}) {
                    float& of = w[static_cast<size_t>(bone + side)];
                    w[Rig::Chest] += of * ribs * share, of *= 1.f - ribs * share;
                }
            }
        }
        // The tail has its own skin and no other: the buttocks beside it would go up with it.
        const Vector3 dock = sculpt.joints[Rig::Tail], way = sculpt.joints[Rig::TailTip] - dock;
        const float bone = way.length();
        for (size_t i = 0; i < at.size(); ++i) {
            const float tail = sculpt.tailAt(at[i]);
            if (tail <= 0.f) continue;
            const auto w = weights.of(i);
            for (float& of : w) of *= 1.f - tail;
            const float tip = ramp(bone - 4.f, bone + 4.f, (at[i] - dock).dot(way) / bone);
            w[Rig::Tail] = tail * (1.f - tip), w[Rig::TailTip] = tail * tip;
        }
        setSkinWeights(*plain, weights);
        return plain;
    }

    // The lower jaw takes its share of the head: all of it below the lips, none above, and less and less toward its joint. At
    // the corners of the mouth the two meet, and the cheeks stretch from the one to the other.
    void jaw(BufferGeometry& skin, const Sculpt& sculpt) {
        const auto at = vectorsOf(skin, "position");
        auto &b = skin.getAttribute<float>("skinIndex")->array(), &w = skin.getAttribute<float>("skinWeight")->array();
        for (size_t i = 0; i < at.size(); ++i) {
            const Vector3 h = sculpt.inHead(at[i]);
            if (h.z < 5.f || h.y > 2.f) continue;
            for (size_t k = 4 * i; k < 4 * i + 4; ++k) {
                if (static_cast<int>(b[k]) != Rig::Head || w[k] <= 0.f) continue;
                constexpr float kMeet = 0.30f;
                const float off = h.y - lips(h.z), corner = ramp(kMouth + 5.5f, kMouth, h.z) * ramp(off > 0.f ? 6.5f : 4.5f, 0.f, std::abs(off));
                const float share = ramp(5.f, 27.f, h.z) * (off > 0.f ? kMeet * corner : 1.f - (1.f - kMeet) * corner);
                size_t to = 4 * i;// the slot that has least to say
                for (size_t j = to; j < 4 * i + 4; ++j)
                    if (j != k && (to == k || w[j] < w[to])) to = j;
                const float all = w[k] + w[to];
                b[to] = static_cast<float>(Rig::Jaw), w[to] = all * share, w[k] = all * (1.f - share);
                break;
            }
        }
    }

    // In as few triangles as it takes to stay within `off` of it, at rest and with every joint bent.
    std::shared_ptr<BufferGeometry> thinned(const BufferGeometry& skin, const std::array<Vector3, Rig::count>& rest, float off) {
        const auto &position = skin.getAttribute<float>("position")->array(), &index = skin.getAttribute<float>("skinIndex")->array(), &weight = skin.getAttribute<float>("skinWeight")->array();
        const auto posed = skin.clone();
        posed->deleteAttribute("normal");
        for (const Vector3& axis : {Vector3{1.f, 0.f, 0.f}, Vector3{0.f, 1.f, 0.f}}) {
            std::vector<float> bent;
            bent.reserve(position.size());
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
        thin->deleteAttribute("normal");
        return thinGeometry(*thin, 0.f);// without the vertices that are left over
    }

    // The way the surface faces, from the solid itself.
    void face(BufferGeometry& g, const Sculpt& sculpt) {
        std::vector<float> n;
        for (const auto& v : sdf::normals(sdf::inBatches([&](const Vector3& p) { return sculpt.whole(p, false); }), vectorsOf(g, "position"), 0.25f)) n.insert(n.end(), {v.x, v.y, v.z});
        g.setAttribute("normal", FloatBufferAttribute::create(n, 3));
    }

    // ---------------------------------------------------------------- the coat

    struct Coat {
        float length = 0.f, width = 0.2f;// of a hair
        float cover = 2.6f;              // how many times over they hide the skin
        float lift = 0.3f;               // off the skin at the root (rad)
        Vector3 root, middle, tip;       // colours
        Vector3 bare;                    // of the skin where there are none
        float rough = 0.8f;              // that skin
        Vector3 flow;                    // the way it lies
    };

    struct Palette {
        Vector3 back, flank, limb, belly, neck, mane, face, brow, rump, rumpEdge, tail, stripe, pale, ear, dark, nose, horn, antler, tine, inner, chin, bridge;
        float winter;
        bool stag, young;

        Palette(const DeerParams& params, math::Rng& dice): winter(saturate(params.winter)), stag(params.kind == DeerKind::Stag), young(params.kind == DeerKind::Calf) {
            const float own = dice.nextFloat(-1.f, 1.f), w = winter;// some are darker than others
            const auto tone = [&](const Vector3& c) { return c * (1.f + 0.13f * own); };
            back = tone(mix(rgb(136, 84, 50), rgb(104, 87, 70), w)), flank = tone(mix(rgb(158, 104, 64), rgb(124, 105, 85), w));
            limb = tone(mix(rgb(144, 101, 67), rgb(110, 92, 74), w)), belly = stag ? tone(mix(rgb(126, 92, 68), rgb(84, 72, 62), w)) : mix(rgb(186, 156, 124), rgb(150, 134, 116), w);
            neck = tone(mix(rgb(138, 91, 59), rgb(104, 87, 70), w)), mane = tone(mix(rgb(100, 69, 46), rgb(76, 61, 48), w));
            face = tone(mix(rgb(144, 114, 88), rgb(130, 114, 98), w)), brow = tone(mix(rgb(128, 78, 46), rgb(108, 80, 58), w));
            rump = rgb(206, 178, 138), rumpEdge = tone(rgb(92, 64, 46)), tail = tone(mix(rgb(176, 122, 76), rgb(166, 128, 90), w)), stripe = tone(rgb(78, 52, 36));
            pale = rgb(196, 176, 148), ear = tone(mix(rgb(124, 92, 68), rgb(108, 94, 80), w)), dark = rgb(40, 30, 24), nose = rgb(50, 45, 44);
            horn = rgb(38, 32, 29), antler = rgb(96, 72, 50), tine = rgb(182, 164, 134), inner = rgb(196, 164, 140), chin = rgb(206, 190, 164), bridge = tone(mix(rgb(96, 76, 62), rgb(92, 80, 70), w));
        }
    };

    // The coat at a place on the skin, which faces `n`.
    Coat coat(const Sculpt& sculpt, const Vector3& at, const Vector3& facing, const Palette& c) {
        const Vector3 p = left(at), n{at.x < 0.f ? -facing.x : facing.x, facing.y, facing.z}, h = sculpt.inHead(p);
        const auto w = sculpt.where(p);
        const Build& b = sculpt.build;
        const float trunk = w.of[Trunk], neck = w.of[Neck], fore = w.of[Fore], hind = w.of[Hind], dock = w.of[Dock], face = w.of[Face];
        const auto [ear, tall] = Sculpt::inEar(h);
        const float longer = mix(0.62f, 1.35f, c.winter), blotch = sdf::fbm(at * 0.05f, 2, 21), fine = sdf::noise(at * 0.45f, 22);
        const float low = ramp(70.f, 52.f, p.y);// below the elbow and the stifle

        Coat h0;
        h0.flow = w.flow;
        h0.lift = mix(0.09f, 0.22f, c.winter);// sleek in summer
        h0.length = longer * (3.0f * trunk + 3.4f * neck + 2.8f * (fore + hind)) + 5.2f * dock;
        h0.length = mix(h0.length, 1.15f * mix(0.85f, 1.2f, c.winter), low * (fore + hind));

        // The trunk: darkest along the spine, paler down the flank, and its underside.
        const float spine = ramp(3.4f, 0.8f, p.x + 0.8f * fine) * ramp(0.4f, 0.9f, n.y) * (trunk + neck * 0.8f);
        const float under = ramp(0.35f, 0.85f, -n.y + 0.12f * blotch) * (trunk + 0.4f * neck + 0.5f * (fore + hind) * (1.f - low));
        const float inner = ramp(0.35f, 0.85f, -n.x) * (fore + hind);
        Vector3 colour = mix(c.flank, c.back, ramp(-0.15f, 0.65f, n.y + 0.15f * blotch)) * (trunk + fore + hind + dock) + c.neck * neck + c.face * face;
        colour = mix(colour, c.limb, low * (fore + hind));
        colour = mix(colour, c.stripe, 0.62f * spine);
        colour = mix(colour, c.belly, 0.85f * under);
        colour = mix(colour, c.pale, 0.35f * inner * (1.f - 0.6f * low));
        // down the front of its legs
        colour = mix(colour, c.stripe, 0.30f * low * (fore + hind) * ramp(0.2f, 0.9f, n.z));

        // The mane, longest under the neck.
        const float mane = b.mane * mix(0.75f, 1.f, c.winter) * neck * mix(0.45f, 1.f, ramp(0.5f, -0.5f, n.y - n.z)) * ramp(142.f, 128.f, p.y) * mix(1.f, ramp(44.f, 66.f, p.z - 48.f * (b.length - 1.f)), saturate(2.f * n.y));
        h0.length += 6.8f * mane;
        colour = mix(colour, mix(c.mane, c.neck, 0.3f + 0.3f * fine), 0.85f * saturate(1.4f * mane));

        // The pale patch round the tail, and its dark edge.
        {
            const Vector3 r = p - Vector3(0.f, 103.f, -60.f * b.length);
            const float out = std::hypot(r.x / 10.5f, (r.y > 0.f ? r.y / 14.f : r.y / 17.f)) + 0.05f * fine, behind = ramp(-44.f * b.length, -49.f * b.length, p.z + 0.35f * std::max(p.y - 108.f, 0.f));
            const float patch = ramp(1.06f, 0.92f, out) * behind, edge = ramp(1.45f, 1.05f, out) * (1.f - patch) * behind;
            colour = mix(colour, c.rumpEdge, 0.45f * edge);
            colour = mix(colour, mix(c.rump, c.pale, 0.35f * ramp(0.f, -14.f, r.y)), patch * (1.f - dock));
            h0.length += 0.8f * patch;
        }
        colour = mix(colour, mix(c.tail, c.stripe, 0.5f * ramp(1.6f, 0.4f, p.x)), 0.9f * dock);

        // Its first coat has spots, in rows along the back and strewn over the flanks.
        if (c.young && c.winter < 0.6f) {
            const sdf::Cell row = sdf::cells({0.12f * at.x + 40.f, 0.155f * at.y, 0.145f * at.z}, 5, 0.62f);
            const float spot = ramp(0.27f, 0.17f, row.nearest) * (trunk + 0.8f * (hind + fore) * (1.f - low)) * ramp(-0.5f, 0.f, n.y) * (1.f - spine);
            colour = mix(colour, rgb(232, 214, 184), 0.88f * spot * ramp(0.6f, 0.35f, c.winter));
        }

        // The head: red brown between the ears, dark down the bridge of the nose, paler round the eye, the lips and the chin.
        h0.bare = colour * 0.55f;
        if (face > 0.02f) {
            const float round = ((h - kEye).length() / b.eyes - kEyeRadius);
            float length = mix(1.7f, 0.55f, ramp(4.f, 24.f, h.z)) * mix(0.9f, 1.15f, c.winter);
            length += 1.1f * b.mane * ramp(5.5f, 8.f, h.y) * ramp(13.f, 6.f, h.z);// curls between the antlers
            length *= mix(0.25f, 1.f, ramp(0.4f, 2.4f, round));
            h0.length = mix(h0.length, length, face);
            Vector3 f = mix(c.face, c.brow, ramp(3.6f, 8.2f, h.y + 0.8f * blotch + 0.5f * fine) * ramp(18.f, 6.f, h.z));
            f = mix(f, c.bridge, 0.75f * ramp(4.2f, 1.6f, h.x + 0.3f * fine) * ramp(0.6f, 2.4f, h.y) * ramp(9.f, 15.f, h.z));
            f = mix(f, c.pale, 0.55f * ramp(-3.5f, -8.f, h.y));                                                                       // the throat
            f = mix(f, c.pale, 0.40f * ramp(1.9f, 0.5f, round) * mix(1.f, 0.4f, ramp(0.f, 1.5f, h.y - kEye.y)));                       // round the eye, more so below
            const float tip = std::hypot(h.x / 4.9f, (h.y - 1.0f) / 2.35f, (h.z - 38.0f) / 2.8f);// 1 where its bare tip ends
            f = mix(f, c.chin, 0.65f * ramp(1.6f, 1.2f, tip + 0.05f * fine) * ramp(2.4f, 0.6f, h.y));                                 // beside the nose
            f = mix(f, c.chin, 0.50f * ramp(kMouth, 34.f, h.z) * ramp(-0.6f, -2.4f, h.y));                                             // the upper lip
            f = mix(f, c.chin, 0.85f * ramp(24.f, 31.f, h.z) * ramp(0.2f, -0.6f, h.y - lips(h.z)));                                     // the chin
            f = mix(f, c.dark, 0.7f * ramp(1.3f, 0.5f, std::hypot(h.y - lips(h.z) + 0.9f, 0.6f * (h.z - 31.5f))));                     // and the spot beside it
            colour = mix(colour, f, face);

            const float nose = std::max(ramp(1.05f, 0.95f, tip), ramp(1.1f, 0.7f, h.x) * ramp(36.0f, 36.6f, h.z) * ramp(-3.0f, -2.6f, h.y) * ramp(1.f, 0.f, h.y));
            const float nostril = ramp(0.22f, 0.04f, nostrilOf(h));
            const float lip = h.z > kMouth ? ramp(0.42f, 0.16f, std::abs(h.y - lips(h.z))) : 0.f;
            const Vector3 eye = (h - kEye) * (1.f / b.eyes);
            const float rim = eye.dot(kGaze) > 0.f ? ramp(0.62f, 0.34f, slitOf(eye.dot(kFore), eye.dot(kHigh)) + 0.05f * fine) : 0.f, along = (h.z - kGland.x) / (kGlandEnd.x - kGland.x), slit = ramp(1.f, 0.25f, std::hypot((h.y - mix(kGland.y, kGlandEnd.y, along)) / mix(0.42f, 0.24f, saturate(along)), 2.f * std::max({-along, along - 1.f, 0.f})));
            const float bare = face * std::max({nose, lip, rim, 0.75f * slit});
            h0.cover *= 1.f - bare;
            h0.bare = mix(colour * 0.55f, c.nose * mix(mix(0.6f, 1.f, nose), 0.08f, nostril), bare);
            if (lip > 0.f) h0.bare = mix(h0.bare, rgb(118, 62, 56), 0.8f * lip * ramp(0.35f, 0.9f, sculpt.deep(h)));// within
            h0.rough = mix(0.8f, 0.36f, face * nose * (1.f - nostril));
        }
        // The ear: short outside, dark within, but for the long pale hairs that grow across it from its front edge and its foot.
        if (ear > 0.f) {
            const Vector3 open = Sculpt::earOpen(), q = h - kEarRoot;
            const float hollow = ramp(0.05f, 0.5f, n.dot(Sculpt::turnedFromHead(open))), across = q.dot(cross(kEarUp, open));
            const float edge = std::abs(across) / (4.6f * std::pow(std::max(std::sin(PI * mix(0.17f, 1.f, tall)), 0.05f), 0.72f)), dark = std::max(ramp(0.72f, 0.95f, edge), ramp(0.78f, 0.98f, tall));
            h0.length = mix(h0.length, mix(1.0f, 2.2f * ramp(0.95f, 0.45f, tall) + 0.5f, hollow), ear);
            h0.cover = mix(h0.cover, mix(2.6f, 1.5f, hollow), ear);
            const Vector3 outside = mix(c.ear, c.stripe, 0.55f * ramp(0.72f, 1.f, tall)), tufts = mix(c.pale, c.ear, ramp(0.35f, 0.85f, tall + 0.25f * fine) * 0.7f);
            colour = mix(colour, mix(outside, mix(tufts, c.dark, 0.75f * dark), hollow), ear);
            h0.bare = mix(h0.bare, mix(c.ear * 0.6f, mix(c.inner * 0.45f, c.dark, 0.5f * dark), hollow), ear);
            h0.flow = mix(h0.flow, Sculpt::turnedFromHead(kEarUp) * 2.f, ear);
        }
        // The hooves and the small claws are horn.
        for (const Vector3& toe : sculpt.toes) {
            const Vector3 q = p - toe;
            if (q.y > 14.f || q.length() > 18.f) continue;
            const float horn = std::max(ramp(5.7f, 5.1f, q.y + 0.52f * q.z), ramp(9.8f, 9.2f, q.y) * ramp(-8.4f, -8.9f, q.z));
            h0.cover *= 1.f - horn;
            h0.bare = mix(h0.bare, mix(c.horn, rgb(74, 62, 52), 0.35f * saturate(0.5f + fine)), horn);
            h0.rough = mix(h0.rough, 0.5f, horn);
            h0.length = mix(h0.length, 1.5f, ramp(9.f, 5.5f, q.y + 0.4f * q.z));
        }

        colour = colour * (1.f + 0.05f * blotch);
        h0.width = mix(mix(0.10f, 0.20f, ramp(0.8f, 3.5f, h0.length)), 0.15f, ramp(4.f, 7.f, h0.length));
        // Pale at the root and darker out, but for a light end.
        h0.lift = mix(h0.lift, 0.18f, saturate(mane));
        h0.root = mix(colour * 0.86f, c.pale * 0.55f, 0.15f * (trunk + neck));
        h0.middle = colour * 0.96f;
        h0.tip = colour * 1.12f;
        return h0;
    }

    // ---------------------------------------------------------------- hairs

    struct Hairs {
        std::vector<float> position, normal, uv, color, root;
        std::vector<unsigned int> triangles;

        // A blade through `line`, broadest at the second point and running out at the last, facing the way of `out`.
        void blade(const std::array<Vector3, 3>& line, int points, float width, float roll, const Vector3& shade, const Vector3& out, const std::array<Vector3, 3>& colors, const Vector3& from) {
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
                root.insert(root.end(), {from.x, from.y, from.z});
            };
            for (int k = 0; k + 1 < points; ++k) {
                const float half = 0.5f * width * (k == 0 ? 0.75f : 1.f);
                put(line[static_cast<size_t>(k)] - side * half, k, 0.f);
                put(line[static_cast<size_t>(k)] + side * half, k, 1.f);
            }
            put(line[static_cast<size_t>(points - 1)], points - 1, 0.5f);
            for (int k = 0; k + 2 < points; ++k) {
                const unsigned int a = first + 2u * static_cast<unsigned int>(k);
                triangles.insert(triangles.end(), {a, a + 2, a + 1, a + 1, a + 2, a + 3});
            }
            const unsigned int a = first + 2u * static_cast<unsigned int>(points - 2);
            triangles.insert(triangles.end(), {a, a + 2, a + 1});
        }

        [[nodiscard]] std::shared_ptr<BufferGeometry> geometry() const {
            auto g = BufferGeometry::create();
            g->setIndex(triangles);
            g->setAttribute("position", FloatBufferAttribute::create(position, 3));
            g->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
            g->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
            g->setAttribute("color", FloatBufferAttribute::create(color, 3));
            return g;
        }
    };

    struct Fineness {
        float off;            // how far the skin may be from the sculpt (cm)
        float share, longer;  // of the hairs, and of the long ones of mane and tail, which show the gaps between them
        float broader;        // how much broader each is
        int points;           // along a hair
    };
    constexpr Fineness kPicture{0.f, 1.f, 1.f, 1.f, 3};// what is baked
    constexpr std::array<Fineness, 4> kLevels{{{0.07f, 0.34f, 0.95f, 1.2f, 3}, {0.13f, 0.12f, 0.34f, 2.2f, 2}, {0.35f, 0.f, 0.10f, 3.5f, 2}, {0.9f, 0.f, 0.f, 1.f, 2}}};

    // As many hairs to a place on the skin as it takes to cover it.
    Hairs furOf(const Sculpt& sculpt, const BufferGeometry& skin, const Fineness& f, const Palette& colours, std::uint64_t seed) {
        const auto position = vectorsOf(skin, "position"), normal = vectorsOf(skin, "normal");
        const auto& index = skin.getIndex()->array();
        // Worked out in blocks side by side, each with dice of its own.
        constexpr size_t kBlock = 256;
        const size_t blocks = (index.size() / 3 + kBlock - 1) / kBlock;
        std::vector<Hairs> parts(blocks);
        ThreadPool::shared().parallelFor(0, static_cast<int>(blocks), [&](int block) {
            Hairs& hairs = parts[static_cast<size_t>(block)];
            math::Rng dice(seed * 104729u + static_cast<std::uint64_t>(block) * 7907u + 31u);
            float owed = dice.nextFloat();
            for (size_t t = 3 * kBlock * static_cast<size_t>(block); t < std::min(index.size(), 3 * kBlock * (static_cast<size_t>(block) + 1)); t += 3) {
                const size_t ia = index[t], ib = index[t + 1], ic = index[t + 2];
                const Vector3 &a = position[ia], &b = position[ib], &c = position[ic];
                const float area = 0.5f * cross(b - a, c - a).length();
                const auto spot = [&](float u, float s) {
                    const float r = 1.f - u - s;
                    return std::pair{a * r + b * u + c * s, unit(normal[ia] * r + normal[ib] * u + normal[ic] * s)};
                };
                const auto [p0, n0] = spot(1.f / 3.f, 1.f / 3.f);
                if (sculpt.onAntler(p0)) continue;
                const Coat mean = coat(sculpt, p0, n0, colours);
                const float each = 0.6f * std::max(mean.length, 0.3f) * mean.width;
                owed += mix(f.share, f.longer, ramp(4.f, 8.f, mean.length)) * area * 2.6f / each;
                for (; owed >= 1.f; owed -= 1.f) {
                    float u = dice.nextFloat(), s = dice.nextFloat();
                    if (u + s > 1.f) u = 1.f - u, s = 1.f - s;
                    const auto [root, n] = spot(u, s);
                    const Coat h = coat(sculpt, root, n, colours);
                    if (h.length < 0.15f || dice.nextFloat() > h.cover / 2.6f) continue;
                    // Neighbours lean together: the coat parts into locks, the longer the more so.
                    Vector3 flow = h.flow;
                    if (root.x < 0.f) flow.x = -flow.x;
                    const float locks = ramp(1.5f, 8.f, h.length);
                    const Vector3 q = root * mix(0.55f, 0.28f, locks), lock{sdf::noise(q, 11), sdf::noise(q, 23), sdf::noise(q, 37)}, stray{dice.nextFloat(-1.f, 1.f), dice.nextFloat(-1.f, 1.f), dice.nextFloat(-1.f, 1.f)};
                    flow = unit(flow, {0.f, 0.f, -1.f}) + lock * mix(0.16f, 0.42f, locks) + stray * 0.13f;
                    flow = unit(flow - n * flow.dot(n), cross(n, {1.f, 0.f, 0.f}));
                    const float length = h.length * dice.nextFloat(0.72f, 1.15f), lift = h.lift * dice.nextFloat(0.6f, 1.4f), width = h.width * f.broader * dice.nextFloat(0.8f, 1.2f);
                    const auto way = [&](float up) { return flow * std::cos(up) + n * std::sin(up); };
                    std::array<Vector3, 3> line, color;
                    line[0] = root - n * 0.03f;
                    line[1] = root + way(1.35f * lift) * (0.5f * length);
                    line[2] = line[1] + (way(0.45f * lift) + Vector3(0.f, -0.35f * locks, 0.f)) * (0.5f * length);
                    if (f.points == 2) line[1] = line[2];
                    const float vary = mix(0.08f, 0.14f, locks), tone = dice.nextFloat(1.f - vary, 1.f + vary), pale = dice.nextFloat() < 0.3f ? 1.14f : 0.96f;
                    color[0] = h.root * tone, color[1] = h.middle * tone, color[2] = h.tip * (tone * pale);
                    if (f.points == 2) color[0] = mix(h.root, h.middle, 0.7f) * tone, color[1] = mix(h.middle, h.tip, 0.5f) * tone;
                    const Vector3 shade = unit(n + stray * 0.14f + lock * mix(0.12f, 0.28f, locks) + flow * 0.08f);
                    hairs.blade(line, f.points, width, dice.nextFloat(-0.6f, 0.6f), shade, n, color, root);
                }
            }
        });
        Hairs all;
        for (const auto& h : parts) {
            const auto from = static_cast<unsigned int>(all.position.size() / 3);
            const auto append = [](std::vector<float>& to, const std::vector<float>& more) { to.insert(to.end(), more.begin(), more.end()); };
            append(all.position, h.position), append(all.normal, h.normal), append(all.uv, h.uv), append(all.color, h.color), append(all.root, h.root);
            for (const auto i : h.triangles) all.triangles.push_back(i + from);
        }
        return all;
    }

    // ---------------------------------------------------------------- the pictures

    void paint(MeshPhysicalMaterial& material, const Sculpt& sculpt, const BufferGeometry& skin, const Palette& colours, int size, std::uint64_t seed) {
        const Bake bake(skin, size);
        const size_t count = bake.texels().size();
        // What the solid is like under each texel, and the coat over it.
        // The skin lies so near to the solid that only the way that faces has to be asked for, and that on the head and the
        // hooves alone: the rest is smooth.
        const auto places = bake.positions();
        auto faces = bake.normals();
        std::vector<Vector3> fine;
        std::vector<size_t> of;
        for (size_t i = 0; i < count; ++i) {
            if (places[i].y < 16.f || places[i].y > 150.f || sculpt.inHead(left(places[i])).z > -8.f) of.push_back(i), fine.push_back(places[i]);
        }
        fine = sdf::normals(sdf::inBatches([&](const Vector3& p) { return sculpt.whole(p); }), fine, 0.6f * bake.texelSize());
        for (size_t i = 0; i < of.size(); ++i) faces[of[i]] = fine[i];
        const auto fur = furOf(sculpt, skin, kPicture, colours, seed + 1).geometry();
        const auto hairs = bake.onto(*fur, 2.5f);
        const auto shades = hairs.interpolate(*fur->getAttribute<float>("color"));
        const auto open = bake.interpolate(sdf::occlusion(sdf::inBatches(std::cref(sculpt)), vectorsOf(skin, "position"), vectorsOf(skin, "normal"), 5.f), 1);

        std::vector<Vector3> normals(count);
        std::vector<float> colour(3 * count), rough(3 * count);
        ThreadPool::shared().parallelFor(0, static_cast<int>(count), [&](int i) {
            const auto k = static_cast<size_t>(i);
            const Vector3 &p = places[k], &n = faces[k];
            Vector3 c;
            float r;
            normals[k] = n;
            if (sculpt.onAntler(p)) {
                // Dark in the furrows, pale where it is worn.
                const float worn = 1.f - sculpt.roughAntler(p), furrow = sdf::ridged(Vector3(p.x, 0.22f * p.y, p.z) * 1.5f, 2, 3), pearl = std::max(sdf::noise(p * 1.7f, 5), 0.f);
                c = mix(colours.antler * (0.75f - 0.35f * furrow + 0.9f * pearl), colours.tine, 0.9f * worn);
                r = mix(0.72f, 0.42f, worn);
            } else {
                const Coat skinned = coat(sculpt, p, n, colours);
                c = skinned.bare, r = skinned.rough;
                if (hairs.found[k] && skinned.cover > 0.3f) {
                    c = {shades[3 * k], shades[3 * k + 1], shades[3 * k + 2]};
                    r = 0.8f;
                    normals[k] = unit(mix(n, hairs.normals[k], 0.85f));
                }
                c = c * mix(0.5f, 1.f, open[k]);
            }
            for (size_t a = 0; a < 3; ++a) colour[3 * k + a] = saturate(c[static_cast<unsigned int>(a)]);
            rough[3 * k] = 1.f, rough[3 * k + 1] = r, rough[3 * k + 2] = 0.f;
        });
        material.map = bake.texture(colour, 3, true);
        material.normalMap = bake.normalMap(normals);
        material.roughnessMap = bake.texture(rough, 3, false);
    }

    // ---------------------------------------------------------------- eyes

    // Part of a ball, from the pole along `up` down to `down` radians from it.
    void cap(std::vector<Vector3>& position, std::vector<Vector3>& normal, std::vector<unsigned int>& index, const Vector3& at, float radius, const Vector3& up, float down, int rings, int sides) {
        const auto first = static_cast<unsigned int>(position.size());
        const Vector3 a = unit(cross(up, {0.f, 0.f, 1.f}), {1.f, 0.f, 0.f}), b = cross(up, a);
        for (int r = 0; r <= rings; ++r) {
            const float t = down * static_cast<float>(r) / static_cast<float>(rings);
            for (int i = 0; i < sides; ++i) {
                const float u = 2.f * PI * static_cast<float>(i) / static_cast<float>(sides);
                const Vector3 n = up * std::cos(t) + (a * std::cos(u) + b * std::sin(u)) * std::sin(t);
                position.push_back(at + n * radius), normal.push_back(n);
            }
        }
        const auto n = static_cast<unsigned int>(sides);
        for (unsigned int r = 0; r < static_cast<unsigned int>(rings); ++r) {
            for (unsigned int i = 0; i < n; ++i) {
                const unsigned int p = first + r * n + i, q = first + r * n + (i + 1) % n;
                if (r > 0) index.insert(index.end(), {p, p + n, q});
                index.insert(index.end(), {q, p + n, q + n});
            }
        }
    }

    // Both eyes, or the lids that shut over them.
    std::shared_ptr<BufferGeometry> eyesOf(const Sculpt& sculpt, const Palette& colours, int sides, bool lids) {
        std::vector<Vector3> at, normal;
        std::vector<unsigned int> index;
        const float size = sculpt.build.eyes * sculpt.build.head, radius = kEyeRadius * size;
        const Vector3 gaze = Sculpt::turnedFromHead(kGaze), level = Sculpt::turnedFromHead(kFore), high = Sculpt::turnedFromHead(kHigh), eye = sculpt.fromHead(kEye);
        // A lid is under the skin above the ball while the eye is open.
        if (lids) cap(at, normal, index, eye, radius + 0.10f * size, gaze * std::cos(kLidUp) + high * std::sin(kLidUp), kLidWide, sides / 2, sides);
        else cap(at, normal, index, eye, radius, gaze, 0.62f * PI, sides / 2, sides);

        const size_t half = at.size(), triangles = index.size();
        std::vector<float> n, uv(4 * half, 0.5f), color, bones, weights;
        for (size_t i = 0; i < half; ++i) at.push_back(Sculpt::mirrored(at[i])), normal.push_back(Sculpt::mirrored(normal[i]));
        for (size_t i = 0; i < triangles; i += 3) index.insert(index.end(), {index[i] + static_cast<unsigned int>(half), index[i + 2] + static_cast<unsigned int>(half), index[i + 1] + static_cast<unsigned int>(half)});
        for (size_t i = 0; i < at.size(); ++i) {
            // The pupil is a broad bar in a brown nearly as dark.
            const float a = normal[i % half].dot(level), b = normal[i % half].dot(high);
            const Vector3 iris = mix(mix(rgb(58, 34, 19), rgb(16, 11, 9), ramp(0.50f, 0.72f, std::hypot(a, b))), rgb(6, 6, 7), ramp(1.12f, 0.88f, std::hypot(a / 0.50f, b / 0.32f)));
            const Vector3 c = lids ? mix(colours.face, colours.dark, 0.35f) : iris;
            n.insert(n.end(), {normal[i].x, normal[i].y, normal[i].z}), color.insert(color.end(), {c.x, c.y, c.z});
            bones.insert(bones.end(), {static_cast<float>(!lids ? Rig::Head : (i < half ? Rig::LidLeft : Rig::LidRight)), 0.f, 0.f, 0.f}), weights.insert(weights.end(), {1.f, 0.f, 0.f, 0.f});
        }
        const auto g = geometryOf(at, index);
        g->setAttribute("normal", FloatBufferAttribute::create(n, 3));
        g->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        g->setAttribute("color", FloatBufferAttribute::create(color, 3));
        g->setAttribute("skinIndex", FloatBufferAttribute::create(bones, 4));
        g->setAttribute("skinWeight", FloatBufferAttribute::create(weights, 4));
        return g;
    }

    // The lashes of the upper lids.
    std::shared_ptr<BufferGeometry> lashesOf(const Sculpt& sculpt, const Palette& colours, math::Rng dice) {
        constexpr int kMany = 30;
        const Vector3 gaze = Sculpt::turnedFromHead(kGaze), level = Sculpt::turnedFromHead(kFore), high = Sculpt::turnedFromHead(kHigh), eye = sculpt.fromHead(kEye);
        const float size = sculpt.build.eyes * sculpt.build.head;
        Hairs hairs;
        for (int i = 0; i < kMany; ++i) {
            const float t = (static_cast<float>(i) + dice.nextFloat(-0.3f, 0.3f)) / (kMany - 1), a = mix(-1.35f, 1.45f, saturate(t));
            // on the edge of the lid
            float b = 1.2f;
            for (int k = 0; k < 8; ++k) b -= slitOf(a, b);
            const float round = kEyeRadius + 0.38f, c = std::sqrt(std::max(round * round - a * a - b * b, 0.f));
            const Vector3 root = eye + (level * a + high * (b + 0.05f) + gaze * c) * size;
            const float length = dice.nextFloat(0.75f, 1.15f) * mix(1.f, 0.55f, saturate(std::abs(a - 0.1f) / 1.5f)) * 1.35f * size;
            const Vector3 way = unit(gaze + level * (0.42f * a) + high * -0.10f), then = unit(gaze * 0.6f + level * (0.5f * a) + high * 0.65f);
            const std::array<Vector3, 3> line{root, root + way * (0.5f * length), root + way * (0.5f * length) + then * (0.5f * length)};
            const Vector3 shade = unit(high + gaze * 0.6f);
            for (const float side : {1.f, -1.f}) {
                const auto m = [&](const Vector3& v) { return side > 0.f ? v : Sculpt::mirrored(v); };
                hairs.blade({m(line[0]), m(line[1]), m(line[2])}, 3, 0.10f * size, 0.f, m(shade), m(high), {colours.dark * 0.6f, colours.dark * 0.6f, colours.dark * 0.7f}, m(root));
            }
        }
        const auto g = hairs.geometry();
        std::vector<float> bones, weights;
        for (size_t i = 0; i < hairs.position.size() / 3; ++i) bones.insert(bones.end(), {static_cast<float>(Rig::Head), 0.f, 0.f, 0.f}), weights.insert(weights.end(), {1.f, 0.f, 0.f, 0.f});
        g->setAttribute("skinIndex", FloatBufferAttribute::create(bones, 4));
        g->setAttribute("skinWeight", FloatBufferAttribute::create(weights, 4));
        return g;
    }

    void scaled(BufferGeometry& g, float by) {
        for (float& x : g.getAttribute<float>("position")->array()) x *= by;
        g.computeBoundingBox(), g.computeBoundingSphere();
    }

}// namespace


DeerBody fauna::makeDeer(const DeerParams& params) {

    math::Rng dice(params.seed * 7919u + 17u);
    const Sculpt sculpt(buildOf(params, dice));
    const Palette colours(params, dice);

    DeerBody body;
    body.params = params;
    body.height = params.height > 0.f ? params.height : (params.kind == DeerKind::Stag ? 1.22f : (params.kind == DeerKind::Hind ? 1.08f : 0.72f));
    const float scale = body.height / kHeight;
    for (size_t j = 0; j < body.rig.rest.size(); ++j) body.rig.rest[j] = sculpt.joints[j] * scale;
    body.rig.muzzle = sculpt.fromHead({0.f, -3.2f, 37.f}) * scale;
    body.rig.gaze = Sculpt::turnedFromHead(kGaze), body.rig.lids = Sculpt::turnedFromHead(kFore), body.rig.ear = Sculpt::turnedFromHead(kEarUp), body.rig.tail = kTailOut;
    for (size_t f = 0; f < 4; ++f) body.rig.soles[f] = (f % 2 == 0 ? sculpt.toes[f / 2] : Sculpt::mirrored(sculpt.toes[f / 2])) * scale;

    // The skin: the head and the feet finer than the rest, each cut off by the same plane as what it sits on.
    const float chin = 78.f + 48.f * (sculpt.build.length - 1.f);
    std::array<sdf::Surface, 4> cut;
    std::shared_ptr<BufferGeometry> weights;
    ThreadPool::shared().parallelFor(0, 5, [&](int i) {
        if (i == 0) cut[0] = sdf::mesh(sculpt, {{-34.f, 16.f, -80.f}, {34.f, 172.f, chin}}, 0.8f);
        if (i == 1) cut[1] = sdf::mesh(sculpt, {{-30.f, 98.f, chin}, {30.f, 172.f, chin + 60.f}}, 0.24f);
        if (i == 2) cut[2] = sdf::mesh(sculpt, {{-20.f, -1.f, -75.f}, {20.f, 16.f, 60.f}}, 0.32f);
        if (i == 3 && sculpt.hasAntlers()) cut[3] = sdf::mesh([&](const Vector3& p) { return sculpt.antler(p, false); }, {{-48.f, 135.f, 30.f}, {48.f, 250.f, 130.f}}, 0.36f, {.crumbs = 0.02f});
        if (i == 4) weights = held(sculpt);
    }, 1);
    std::vector<Vector3> at;
    std::vector<unsigned int> index;
    for (const auto& s : cut) {
        const auto from = static_cast<unsigned int>(at.size());
        at.insert(at.end(), s.positions.begin(), s.positions.end());
        for (const auto i : s.index) index.push_back(i + from);
    }
    const size_t skinCount = at.size() - cut[3].positions.size();
    auto skin = geometryOf(at, index);
    carryWeights(*weights, *skin);
    jaw(*skin, sculpt);
    // The antlers are of the head alone.
    {
        auto &b = skin->getAttribute<float>("skinIndex")->array(), &w = skin->getAttribute<float>("skinWeight")->array();
        for (size_t i = skinCount; i < at.size(); ++i)
            for (size_t k = 0; k < 4; ++k) b[4 * i + k] = k == 0 ? static_cast<float>(Rig::Head) : 0.f, w[4 * i + k] = k == 0 ? 1.f : 0.f;
    }

    skin = thinned(*skin, sculpt.joints, kLevels[0].off);
    UnwrapOptions flat;
    flat.size = params.texture;
    skin = unwrap(*skin, flat).geometry;
    face(*skin, sculpt);

    body.skin = MeshPhysicalMaterial::create();
    body.skin->roughness = 1.f;
    body.skin->metalness = 0.f;
    // The pictures and the levels side by side.
    ThreadPool::shared().parallelFor(0, 5, [&](int i) {
        if (i == 4) {
            paint(*body.skin, sculpt, *skin, colours, params.texture, params.seed);
            return;
        }
        const auto l = static_cast<size_t>(i);
        const Fineness& f = kLevels[l];
        auto& level = body.levels[l];
        level.skin = skin;
        if (l > 0) {
            level.skin = thinned(*skin, sculpt.joints, f.off);
            face(*level.skin, sculpt);
        }
        if (f.longer > 0.f) {
            const Hairs h = furOf(sculpt, *skin, f, colours, params.seed);
            level.fur = h.geometry();
            CarryOptions roots;
            roots.from = [&] {
                std::vector<Vector3> from(h.root.size() / 3);
                for (size_t k = 0; k < from.size(); ++k) from[k].set(h.root[3 * k], h.root[3 * k + 1], h.root[3 * k + 2]);
                return from;
            }();
            carryWeights(*skin, *level.fur, roots);
            level.fur = mergeBufferGeometries({level.fur, eyesOf(sculpt, colours, 16, true), lashesOf(sculpt, colours, math::Rng(params.seed + 5u))});
        }
        level.eyes = eyesOf(sculpt, colours, l == 0 ? 36 : (l == 1 ? 20 : 10), false);
    }, 1);
    for (auto& level : body.levels)
        for (const auto& g : {level.skin, level.fur, level.eyes})
            if (g) scaled(*g, scale);

    body.fur = MeshPhysicalMaterial::create();
    body.fur->vertexColors = true;
    body.fur->roughness = 0.78f;
    body.fur->side = Side::Double;
    // As on the squirrel: one hair stops far less light than a card of them, and under most of these there is a body.
    body.fur->hair = 0.45f;
    body.fur->translucency = 0.08f;
    body.fur->translucencyColor = Color(1.f, 0.86f, 0.66f);
    body.eyes = MeshPhysicalMaterial::create();
    body.eyes->vertexColors = true;
    body.eyes->roughness = 0.07f;
    return body;
}
