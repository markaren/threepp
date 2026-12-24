#include "threepp/extras/fauna/Fish.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <string>

using namespace threepp;
using namespace threepp::fauna;

// Everything below is in lengths of the fish. x runs from the snout (0) to the tips of the tail (1), y up, and s to the
// side; the origin of y is the line from the snout to the tail's root.

namespace {

    constexpr float PI = math::PI;
    constexpr float kFlesh = 1050.f;// kg/m3

    inline float mix(float a, float b, float t) { return a + (b - a) * t; }
    inline float saturate(float x) { return std::clamp(x, 0.f, 1.f); }
    inline float ramp(float from, float to, float x) {

        const float t = saturate((x - from) / (to - from));
        return t * t * (3.f - 2.f * t);
    }
    inline float bell(float x) { return std::exp(-x * x); }
    inline Vector3 mix(const Vector3& a, const Vector3& b, float t) {

        return {mix(a.x, b.x, t), mix(a.y, b.y, t), mix(a.z, b.z, t)};
    }
    inline Vector3 cross(const Vector3& a, const Vector3& b) {

        Vector3 c;
        c.crossVectors(a, b);
        return c;
    }
    inline Vector3 unit(const Vector3& v, const Vector3& otherwise) {

        const float l = v.length();
        return l > 1e-12f ? v * (1.f / l) : otherwise;
    }
    // A colour as it is read off a picture, 0..255.
    inline Vector3 rgb(float r, float g, float b) { return {r / 255.f, g / 255.f, b / 255.f}; }

    inline float noise(const Vector3& p, float scale, float offset) {

        static const math::ImprovedNoise perlin;
        return perlin.noise(p.x * scale + offset, p.y * scale + 1.7f * offset, p.z * scale + 2.3f * offset);
    }
    inline float noises(const Vector3& p, float scale, float offset) {

        return 0.62f * noise(p, scale, offset) + 0.31f * noise(p, 2.1f * scale, offset + 9.f) + 0.16f * noise(p, 4.3f * scale, offset + 17.f);
    }

    // ---------------------------------------------------------------- anatomy

    struct Station {
        float x, up, down, half;// how far it reaches over and under the line, and to the side
    };

    // A fin on the back or the belly: rays that stand along a base and lean back.
    struct Fin {
        float from, to;    // its base
        float ray;         // its longest ray
        float lean;        // of the rays from upright, degrees, when raised
        float front, peak; // the first ray's length over the longest one's, and where along the base that one stands
        float end;         // the last ray's
        float hollow;      // of the free edge behind the peak: under 1 hollow, over 1 rounded
        int cell;
    };

    // One of a pair: rays from a short base on the flank, held out from it.
    struct PairedFin {
        float x, angle;    // where its base is, and how far round from level, degrees
        float base, ray;   // the base's height and the longest ray
        float out, down;   // how it is held: degrees from the body, and below straight back
        float fan;         // degrees between the first and the last ray
        float point;       // 0 rounded, 1 pointed at its upper edge
        int cell;
    };

    struct Tail {
        float from;       // where its rays begin, under the skin
        float middle, tip;// rays
        float fan;        // degrees, of the outermost ones
        float fork;       // how the length goes from one to the other
    };

    struct Anatomy {
        std::vector<Station> stations;
        float round;// of the snout
        std::vector<Fin> back, belly;
        PairedFin pectoral, pelvic;
        Tail tail;
        int finlets;
        float eyeX, eyeY, eye;                 // the last its radius
        float gillX, gillY;                    // the hindmost point of the gill cover
        float mouth, mouthY, mouthFall;        // how far back it reaches, where it starts and how it slopes
        float gape;                            // degrees the lower jaw swings down
        float lineFrom, lineTo, arch, archEnd; // the lateral line's height at the gill and the tail, and its arch
        float barbel;
        float lips;  // how thick: 1 a cod's
        float usual;// length, m
    };

    // Places in the texture for the parts that are not the body.
    enum Cell { CTail, CBack1, CBack2, CBack3, CEye, CBelly1, CBelly2, CPectoral, CPelvic, CFinlet, CellCount };
    constexpr float kBody = 0.625f;// of the texture's height is the body's
    constexpr float kCellW = 0.2f, kCellH = 0.5f * (1.f - kBody);

    Vector2 inCell(int cell, float u, float w) {

        constexpr float edge = 0.03f;
        const float x = static_cast<float>(cell % 5) + mix(edge, 1.f - edge, u);
        const float y = static_cast<float>(cell / 5) + mix(edge, 1.f - edge, w);
        return {x * kCellW, kBody + y * kCellH};
    }

    const Anatomy& anatomyOf(FishSpecies species) {

        static const Anatomy saithe{
                {{0.f, .012f, .015f, .012f}, {.03f, .025f, .031f, .022f}, {.08f, .044f, .054f, .036f}, {.15f, .063f, .078f, .047f}, {.25f, .081f, .102f, .055f}, {.35f, .088f, .112f, .057f}, {.45f, .085f, .107f, .053f}, {.55f, .073f, .089f, .044f}, {.65f, .054f, .062f, .031f}, {.74f, .034f, .036f, .018f}, {.80f, .023f, .023f, .010f}, {.83f, .021f, .021f, .007f}, {.862f, .025f, .025f, .0026f}},
                .022f,
                {{.310f, .405f, .100f, 46.f, .86f, .12f, .20f, .85f, CBack1}, {.425f, .646f, .092f, 46.f, .60f, .15f, .16f, .60f, CBack2}, {.660f, .808f, .064f, 52.f, .55f, .24f, .30f, .85f, CBack3}},
                {{.415f, .646f, .092f, 46.f, .55f, .22f, .16f, .65f, CBelly1}, {.662f, .812f, .058f, 52.f, .55f, .24f, .30f, .85f, CBelly2}},
                {.256f, -13.f, .024f, .118f, 17.f, 9.f, 32.f, .85f, CPectoral},
                {.222f, -66.f, .013f, .072f, 24.f, 26.f, 14.f, .9f, CPelvic},
                {.812f, .143f, .200f, 26.f, 1.25f},
                0,
                .106f, .016f, .0165f,
                .238f, -.012f,
                .066f, .002f, .22f, 38.f,
                .043f, .000f, .000f, .5f,
                0.f, .5f, .70f};
        static const Anatomy cod{
                {{0.f, .019f, .010f, .017f}, {.03f, .034f, .029f, .031f}, {.08f, .054f, .057f, .046f}, {.15f, .077f, .086f, .058f}, {.25f, .097f, .117f, .066f}, {.34f, .101f, .124f, .066f}, {.45f, .093f, .109f, .057f}, {.55f, .077f, .086f, .045f}, {.65f, .057f, .061f, .031f}, {.74f, .038f, .038f, .019f}, {.80f, .028f, .027f, .012f}, {.835f, .025f, .024f, .008f}, {.868f, .029f, .028f, .0028f}},
                .028f,
                {{.300f, .430f, .098f, 36.f, .62f, .30f, .30f, 1.7f, CBack1}, {.440f, .632f, .088f, 40.f, .60f, .22f, .24f, 1.15f, CBack2}, {.645f, .812f, .078f, 42.f, .52f, .36f, .42f, 1.6f, CBack3}},
                {{.452f, .640f, .084f, 40.f, .52f, .36f, .28f, 1.4f, CBelly1}, {.652f, .808f, .074f, 42.f, .52f, .38f, .42f, 1.6f, CBelly2}},
                {.266f, -13.f, .030f, .124f, 19.f, 10.f, 46.f, .15f, CPectoral},
                {.212f, -62.f, .017f, .088f, 26.f, 34.f, 16.f, .85f, CPelvic},
                {.817f, .168f, .190f, 23.f, 2.2f},
                0,
                .100f, .025f, .0200f,
                .250f, -.014f,
                .074f, -.009f, .20f, 42.f,
                .038f, .000f, .026f, .56f,
                .038f, 1.f, .80f};
        static const Anatomy mackerel{
                {{0.f, .008f, .009f, .008f}, {.03f, .020f, .023f, .018f}, {.08f, .038f, .045f, .032f}, {.15f, .056f, .068f, .044f}, {.25f, .070f, .087f, .053f}, {.35f, .076f, .095f, .056f}, {.45f, .075f, .093f, .055f}, {.55f, .067f, .081f, .048f}, {.65f, .051f, .061f, .037f}, {.75f, .031f, .035f, .022f}, {.83f, .014f, .015f, .011f}, {.875f, .011f, .011f, .008f}, {.896f, .015f, .015f, .0026f}},
                .018f,
                {{.325f, .425f, .078f, 40.f, .92f, .10f, .12f, .90f, CBack1}, {.600f, .665f, .048f, 50.f, .80f, .15f, .30f, .70f, CBack2}},
                {{.615f, .680f, .046f, 50.f, .80f, .15f, .30f, .70f, CBelly1}},
                {.230f, 10.f, .018f, .092f, 15.f, 2.f, 30.f, .85f, CPectoral},
                {.292f, -68.f, .012f, .060f, 16.f, 18.f, 14.f, .8f, CPelvic},
                {.860f, .055f, .167f, 36.f, 1.25f},
                5,
                .096f, .008f, .0165f,
                .215f, -.010f,
                .078f, .001f, .16f, 36.f,
                .036f, .002f, .000f, .5f,
                0.f, .3f, .35f};
        switch (species) {
            case FishSpecies::Cod: return cod;
            case FishSpecies::Mackerel: return mackerel;
            default: return saithe;
        }
    }

    // ------------------------------------------------------------------ body

    // The skin of the body and what stands out from it, by x and the angle round it: -90 degrees is the middle of the
    // belly, 0 the side it leans to first (s > 0), 90 the back.
    class Body {

    public:
        const Anatomy& a;
        float root;// where the body ends, over the tail's rays

        Body(const Anatomy& anatomy, float condition): a(anatomy), root(anatomy.stations.back().x) {

            // The weight goes with the section; the head does not get any fatter.
            fat_ = std::sqrt(std::clamp(condition, 0.5f, 1.8f));
            const auto n = a.stations.size();
            for (int k = 0; k < 3; ++k) {
                std::vector<float> d(n - 1);
                for (std::size_t i = 0; i + 1 < n; ++i) d[i] = (value(i + 1, k) - value(i, k)) / (a.stations[i + 1].x - a.stations[i].x);
                slope_[k].assign(n, 0.f);
                slope_[k].front() = d.front();
                slope_[k].back() = d.back();
                // the harmonic mean: no bumps between the stations
                for (std::size_t i = 1; i + 1 < n; ++i) slope_[k][i] = d[i - 1] * d[i] > 0.f ? 2.f * d[i - 1] * d[i] / (d[i - 1] + d[i]) : 0.f;
            }
        }

        [[nodiscard]] Station section(float x) const {

            x = std::clamp(x, 0.f, root);
            std::size_t i = 0;
            while (i + 2 < a.stations.size() && a.stations[i + 1].x < x) ++i;
            const float h = a.stations[i + 1].x - a.stations[i].x, t = (x - a.stations[i].x) / h;
            const float t2 = t * t, t3 = t2 * t;
            const auto at = [&](int k) {
                return (2.f * t3 - 3.f * t2 + 1.f) * value(i, k) + (t3 - 2.f * t2 + t) * h * slope_[k][i] +
                       (3.f * t2 - 2.f * t3) * value(i + 1, k) + (t3 - t2) * h * slope_[k][i + 1];
            };
            const float q = 1.f - std::min(x / a.round, 1.f);
            const float blunt = std::sqrt(std::max(1.f - q * q, 0.f));
            const float fat = mix(1.f, fat_, ramp(0.12f, 0.32f, x));
            return {x, at(0) * blunt * mix(1.f, fat, 0.5f), at(1) * blunt * fat, at(2) * blunt * fat};
        }

        static Vector3 point(const Station& s, float angle) {

            const float c = std::cos(angle), y = std::sin(angle);
            return {s.x, y * (y > 0.f ? s.up : s.down), c * s.half};
        }

        // The hind edge of the gill cover at height y.
        [[nodiscard]] float gill(float y) const {

            const float d = y - a.gillY;
            return a.gillX - (d > 0.f ? 9.f : 7.f) * d * d;
        }
        // How far behind the edge of the bone that carries the gill cover a point is.
        [[nodiscard]] float beforeCover(const Vector3& p) const { return p.x - (gill(p.y) - 0.052f - 0.5f * std::max(p.y, 0.f)); }
        // How far a point is from the fold that hangs down behind the corner of the mouth.
        [[nodiscard]] float corner(const Vector3& p) const {

            const float t = std::clamp((corner() + 0.012f - p.y) / 0.030f, 0.f, 1.f);// from its top to where it runs out
            const float x = a.mouth + 0.0085f - 0.012f * t * t, y = corner() + 0.012f - 0.030f * t;
            return std::hypot(p.x - x, p.y - y) + 0.004f * t * t;
        }
        // How far a point of the head is from the line of the mouth, over it or under it, and how much of it is there.
        [[nodiscard]] float mouth(const Vector3& p, float& there) const {

            there = ramp(a.mouth, 0.62f * a.mouth, p.x);
            return p.y - (a.mouthY - a.mouthFall * p.x);
        }
        // How much of the lower jaw's turn about the corner of the mouth a point makes when it swings down: all of it on the
        // jaw, less over the skin of the throat, which is drawn after it, and a little the other way on the snout. `jaw` is 1
        // for the lower one, -1 for the upper, which points on the line between them need to be told.
        [[nodiscard]] float swing(const Vector3& p, int jaw) const {

            const float dx = p.x - a.mouth, dy = p.y - corner(), r = std::hypot(dx, dy);
            if (r > 0.155f || r < 1e-7f) return 0.f;
            // from the line of the shut mouth, down or up
            const float from = std::abs(std::atan2(-a.mouthFall * dx - dy, a.mouthFall * dy - dx));
            const float turn = jaw > 0 ? ramp(2.5f, 0.8f, from) : FishRig::lift * ramp(2.0f, 0.5f, from);
            return turn * ramp(0.155f, 0.10f, r) * ramp(0.f, 0.22f * a.mouth, r);
        }
        // Where the point goes when the jaw swings down by `angle`.
        [[nodiscard]] Vector3 opened(const Vector3& p, int jaw, float angle) const {

            const float by = angle == 0.f ? 0.f : angle * swing(p, jaw);
            if (by == 0.f) return p;
            const float dx = p.x - a.mouth, dy = p.y - corner(), c = std::cos(by), s = std::sin(by);
            return {p.x + (c - 1.f) * dx - s * dy, p.y + s * dx + (c - 1.f) * dy, p.z};
        }
        // The height of the corner of the mouth.
        [[nodiscard]] float corner() const { return a.mouthY - a.mouthFall * a.mouth; }
        [[nodiscard]] float fromEye(const Vector3& p) const { return std::hypot(p.x - a.eyeX, p.y - a.eyeY); }

        // Where the ring that would stand at x goes on this side of the body: those near the gill cover follow its edge.
        [[nodiscard]] float ring(float x, float angle) const {

            const float near = x < a.gillX ? ramp(0.35f * a.gillX, a.gillX, x) : ramp(a.gillX + 0.16f, a.gillX, x);
            if (near == 0.f) return x;
            float to = x;
            for (int i = 0; i < 3; ++i) to = x + near * std::max(gill(point(section(to), angle).y) - a.gillX, -0.075f);
            return to;
        }

        [[nodiscard]] float relief(const Vector3& p, const Station& s) const {

            if (p.x > a.gillX + 0.12f) return 0.f;
            // the gill cover stands out over the shoulder behind it
            const float behind = p.x - gill(p.y);
            const float cover = 0.0040f * std::exp(-std::max(-behind, 0.f) / 0.030f), shoulder = -0.0030f * std::exp(-std::max(behind, 0.f) / 0.030f);
            const float flank = ramp(-1.f, -0.72f, p.y / std::max(s.down, 1e-4f));
            float out = mix(cover, shoulder, ramp(-0.0035f, 0.0035f, behind)) * ramp(0.075f, 0.035f, p.y - a.gillY) * flank;
            // the bone before it, a step across the cheek
            out += 0.0020f * (ramp(0.006f, -0.006f, beforeCover(p)) * ramp(-0.050f, -0.010f, beforeCover(p)) - 0.4f) * ramp(0.045f, 0.015f, p.y) * flank * ramp(0.004f, -0.020f, behind) * ramp(-0.075f, -0.045f, beforeCover(p));
            // the lips meet in a groove, each with a thick roll beside it
            float there;
            const float lip = mouth(p, there);
            out += there * (-0.0036f * bell(lip / 0.0030f) + 0.0026f * a.lips * bell((std::abs(lip) - 0.0078f) / 0.0056f) - 0.0013f * bell((std::abs(lip) - 0.0185f) / 0.0050f));
            out += -0.0020f * bell(corner(p) / 0.0042f);
            // the socket, the brow over it, the hollow before it and the full cheek behind
            const float dx = p.x - a.eyeX, dy = p.y - a.eyeY, r = std::hypot(dx, dy) / a.eye;
            out += -0.0014f * ramp(1.04f, 0.70f, r) + 0.0012f * bell((r - 1.22f) / 0.20f);
            out += 0.0026f * bell((dy - 1.45f * a.eye + 5.f * dx * dx) / (0.45f * a.eye)) * bell(dx / (2.1f * a.eye));
            out += -0.0036f * bell(std::hypot((dx + 2.3f * a.eye) / 1.3f, dy + 0.35f * a.eye) / (0.85f * a.eye));
            out += 0.0034f * bell(std::hypot(dx - 2.6f * a.eye, 1.2f * (dy + 1.1f * a.eye)) / (1.9f * a.eye));
            return out;
        }

        // A point of the skin and the way out of it. `rough` leaves the head's relief off, for coarse meshes.
        [[nodiscard]] Vector3 skin(float x, float angle, Vector3* normal, bool rough) const {

            const auto at = [&](float px, float pa) {
                const Station s = section(px);
                const Vector3 p = point(s, pa);
                if (rough) return p;
                const float out = relief(p, s);
                if (out == 0.f) return p;
                const Vector3 n = unit({0.f, std::sin(pa) * s.half, std::cos(pa) * 0.5f * (s.up + s.down)}, {-1.f, 0.f, 0.f});
                return p + n * out * std::min(1.f, 40.f * s.half);
            };
            const Vector3 p = at(x, angle);
            if (normal) {
                constexpr float e = 0.0012f;
                const float x0 = std::max(x - e, 0.f), x1 = std::min(x + e, root), da = 0.03f;
                const Vector3 along = at(x1, angle) - at(x0, angle), round = at(x, angle + da) - at(x, angle - da);
                *normal = unit(cross(along, round), {-1.f, 0.f, 0.f});
                if (x < 1e-6f) *normal = {-1.f, 0.f, 0.f};
            }
            return p;
        }

        // The height of the lateral line.
        [[nodiscard]] float line(float x) const {

            if (x < a.gillX) return mix(0.004f, a.lineFrom + a.arch, std::sqrt(saturate(x / (0.72f * a.gillX))));
            const float t = saturate((x - a.gillX) / (root - a.gillX));
            return mix(a.lineFrom, a.lineTo, t) + a.arch * ramp(a.archEnd, a.archEnd - 0.20f, x);
        }

        [[nodiscard]] float girth(const Station& s) const {

            const float h = 0.5f * (s.up + s.down), w = s.half;// Ramanujan's
            return PI * (3.f * (h + w) - std::sqrt((3.f * h + w) * (h + 3.f * w)));
        }
        [[nodiscard]] float volume() const {

            float v = 0.f;
            constexpr int n = 400;
            for (int i = 0; i < n; ++i) {
                const Station s = section(root * (static_cast<float>(i) + 0.5f) / n);
                v += 0.5f * PI * s.half * (s.up + s.down) * root / n;
            }
            return v;
        }

    private:
        float fat_ = 1.f;
        std::array<std::vector<float>, 3> slope_;

        [[nodiscard]] float value(std::size_t i, int k) const {

            const auto& s = a.stations[i];
            return k == 0 ? s.up : k == 1 ? s.down : s.half;
        }
    };

    // ------------------------------------------------------------------ mesh

    // The spine's joints. In front of the first the head is stiff, behind the last the tail fin's rays.
    constexpr std::array<float, FishRig::spine> kJoints{.20f, .32f, .43f, .53f, .62f, .70f, .77f, .84f, .91f};

    struct Pose {// what the seed says of one fish
        float spread;
        std::array<float, 16> sway{};
    };

    class Mesher {

    public:
        Mesher(const Body& body, float length, const Pose& how, int rings, int around, bool rough)
            : body_(body), length_(length), pose_(how), rough_(rough) {

            skin(rings, around);
            cutMouth(std::max(rings / 20, 2));
            fins(std::max(rings / 12, 2), std::max(rings / 6, 4));
            eyes(std::max(around / 10, 1), std::max(around / 2, 6));
            if (body.a.barbel > 0.f && !rough) barbel();
            thin(0.06f / static_cast<float>(std::max(rings, 44)));
        }

        // The mesh with its mouth open so far, 0 to 1. `morph` adds the way from there to 1 as a morph target.
        // `rig` hangs it on the bones of a FishRig.
        std::shared_ptr<BufferGeometry> geometry(float mouth, bool morph, bool rig) const {

            std::vector<float> position, normal;
            pose(mouth, position, normal);
            auto g = BufferGeometry::create();
            g->setIndex(index_);
            g->setAttribute("position", FloatBufferAttribute::create(position, 3));
            g->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
            g->setAttribute("uv", FloatBufferAttribute::create(uv_, 2));
            if (morph) {
                std::vector<float> to, turned;
                pose(1.f, to, turned);
                for (std::size_t i = 0; i < to.size(); ++i) to[i] -= position[i], turned[i] -= normal[i];
                g->morphTargetsRelative = true;
                g->getOrCreateMorphAttribute("position")->emplace_back(FloatBufferAttribute::create(to, 3));
                g->getOrCreateMorphAttribute("normal")->emplace_back(FloatBufferAttribute::create(turned, 3));
            }
            if (rig) hang(*g);
            g->computeBoundingBox();
            g->computeBoundingSphere();
            return g;
        }

    private:
        const Body& body_;
        float length_;
        const Pose& pose_;
        bool rough_;
        std::vector<Vector3> place_, out_;// every vertex and its normal, with the mouth shut
        std::vector<signed char> jaw_;    // 1 the lower, -1 the upper, 0 for its height to tell
        std::vector<float> uv_;
        std::vector<unsigned int> index_;

        unsigned int vertex(const Vector3& p, const Vector3& n, float u, float v, int jaw = 0) {

            place_.push_back(p);
            out_.push_back(n);
            jaw_.push_back(static_cast<signed char>(jaw));
            uv_.insert(uv_.end(), {u, v});
            return static_cast<unsigned int>(place_.size() - 1);
        }

        [[nodiscard]] float overMouth(const Vector3& p) const { return p.y - (body_.a.mouthY - body_.a.mouthFall * p.x); }

        // The vertices as they go into the mesh, along its axes: the snout along +z.
        void pose(float mouth, std::vector<float>& position, std::vector<float>& normal) const {

            const float angle = saturate(mouth) * body_.a.gape * math::DEG2RAD;
            position.reserve(3 * place_.size());
            normal.reserve(3 * place_.size());
            for (std::size_t i = 0; i < place_.size(); ++i) {
                const Vector3 p = place_[i];
                Vector3 to = p, n = out_[i];
                if (angle > 0.f && p.x < body_.a.mouth + 0.16f) {
                    const int jaw = jawOf(i);
                    to = body_.opened(p, jaw, angle);
                    // the normal turns with two ways along the surface
                    const Vector3 e1 = unit(cross(n, std::abs(n.z) < 0.8f ? Vector3(0.f, 0.f, 1.f) : Vector3(1.f, 0.f, 0.f)), {1.f, 0.f, 0.f}), e2 = cross(n, e1);
                    constexpr float e = 0.0006f;
                    const Vector3 d1 = body_.opened(p + e1 * e, jaw, angle) - body_.opened(p - e1 * e, jaw, angle);
                    const Vector3 d2 = body_.opened(p + e2 * e, jaw, angle) - body_.opened(p - e2 * e, jaw, angle);
                    n = unit(cross(d1, d2), n);
                }
                position.insert(position.end(), {to.z * length_, to.y * length_, (0.5f - to.x) * length_});
                normal.insert(normal.end(), {n.z, n.y, -n.x});
            }
        }

        // 1 for the lower jaw's, -1 for the upper's.
        [[nodiscard]] int jawOf(std::size_t i) const { return jaw_[i] != 0 ? jaw_[i] : overMouth(place_[i]) < 0.f ? 1 : -1; }

        // Leaves out the vertices it can be without and still be within `off` of its lengths of itself: shut, gaping, and
        // bent as it is in swimming. Which they are does not hang on how far its mouth is open.
        void thin(float off) {

            const auto g = geometry(0.f, true, true);
            const auto &position = g->getAttribute<float>("position")->array(), &index = g->getAttribute<float>("skinIndex")->array(), &weight = g->getAttribute<float>("skinWeight")->array();
            for (const bool level : {true, false}) {
                std::vector<float> bent(position.size());
                for (std::size_t i = 0; i < place_.size(); ++i) {
                    for (std::size_t k = 0; k < 4; ++k) {
                        const float w = weight[4 * i + k];
                        const auto bone = static_cast<std::size_t>(index[4 * i + k]);
                        // Every other joint turned one way and the rest the other, about y and then about x.
                        const float angle = bone < kJoints.size() ? (bone % 2 == 0 ? 0.12f : -0.12f) : 0.f, c = std::cos(angle), s = std::sin(angle);
                        const float foot = bone < kJoints.size() ? (0.5f - kJoints[bone]) * length_ : 0.f;
                        const float x = position[3 * i], y = position[3 * i + 1], z = position[3 * i + 2] - foot;
                        bent[3 * i] += w * ((level ? x * c + z * s : x) - position[3 * i]);
                        bent[3 * i + 1] += w * ((level ? y : y * c - z * s) - position[3 * i + 1]);
                        bent[3 * i + 2] += w * ((level ? z * c - x * s : z * c + y * s) + foot - position[3 * i + 2]);
                    }
                }
                g->getOrCreateMorphAttribute("position")->emplace_back(FloatBufferAttribute::create(bent, 3));
            }

            index_ = thinnedIndex(*g, off * length_);
            std::vector<unsigned int> to(place_.size(), ~0u);
            for (const auto i : index_) to[i] = 0;
            unsigned int kept = 0;
            for (std::size_t i = 0; i < to.size(); ++i) {
                if (to[i] == ~0u) continue;
                place_[kept] = place_[i], out_[kept] = out_[i], jaw_[kept] = jaw_[i];
                uv_[2 * kept] = uv_[2 * i], uv_[2 * kept + 1] = uv_[2 * i + 1];
                to[i] = kept++;
            }
            place_.resize(kept), out_.resize(kept), jaw_.resize(kept), uv_.resize(2 * kept);
            for (auto& i : index_) i = to[i];
        }

        void hang(BufferGeometry& g) const {

            std::vector<float> index, weight;
            index.reserve(4 * place_.size());
            weight.reserve(4 * place_.size());
            for (std::size_t i = 0; i < place_.size(); ++i) {
                const Vector3& p = place_[i];
                std::size_t k = 0;
                while (k + 2 < kJoints.size() && kJoints[k + 1] < p.x) ++k;
                const float t = ramp(kJoints[k], kJoints[k + 1], p.x), mouth = body_.swing(p, jawOf(i));
                const float by = mouth > 0.f ? mouth : mouth / FishRig::lift;
                index.insert(index.end(), {static_cast<float>(k), static_cast<float>(k + 1), static_cast<float>(mouth > 0.f ? FishRig::jaw : FishRig::snout), 0.f});
                weight.insert(weight.end(), {(1.f - t) * (1.f - by), t * (1.f - by), by, 0.f});
            }
            g.setAttribute("skinIndex", FloatBufferAttribute::create(index, 4));
            g.setAttribute("skinWeight", FloatBufferAttribute::create(weight, 4));
        }

        // A triangle, turned to face the way its corners' normals do; none if it has no area.
        void triangle(unsigned int a, unsigned int b, unsigned int c) {

            const Vector3 face = cross(place_[b] - place_[a], place_[c] - place_[a]);
            if (face.length() < 1e-12f) return;
            if (face.dot(out_[a] + out_[b] + out_[c]) < 0.f) std::swap(b, c);
            index_.insert(index_.end(), {a, b, c});
        }
        void grid(unsigned int first, int rows, int columns) {

            const auto w = static_cast<unsigned int>(columns + 1);
            for (int i = 0; i < rows; ++i) {
                for (int j = 0; j < columns; ++j) {
                    const unsigned int a = first + static_cast<unsigned int>(i) * w + static_cast<unsigned int>(j);
                    triangle(a, a + w, a + 1);
                    triangle(a + 1, a + w, a + w + 1);
                }
            }
        }

        void skin(int rings, int around) {

            const auto first = static_cast<unsigned int>(place_.size());
            for (int i = 0; i <= rings; ++i) {
                // closer together over the head
                const float x0 = body_.root * std::pow(static_cast<float>(i) / static_cast<float>(rings), 1.6f);
                for (int j = 0; j <= around; ++j) {
                    const float v = static_cast<float>(j) / static_cast<float>(around);
                    Vector3 n;
                    // the last is the first: the seam has to close to the bit
                    const float angle = -0.5f * PI + 2.f * PI * (j == around ? 0.f : v), x = rough_ ? x0 : body_.ring(x0, angle);
                    const Vector3 p = body_.skin(x, angle, &n, rough_);
                    vertex(p, n, x / body_.root, v * kBody);
                }
            }
            grid(first, rings, around);
            const auto last = first + static_cast<unsigned int>(rings * (around + 1));
            const auto middle = vertex({body_.root, 0.f, 0.f}, {1.f, 0.f, 0.f}, 1.f, 0.25f * kBody);
            for (int j = 0; j < around; ++j) {
                // the cap's own corners, facing aft
                const auto j0 = last + static_cast<unsigned int>(j);
                const Vector3 a = place_[j0], b = place_[j0 + 1];
                const auto ia = vertex(a, {1.f, 0.f, 0.f}, 1.f, 0.25f * kBody), ib = vertex(b, {1.f, 0.f, 0.f}, 1.f, 0.25f * kBody);
                triangle(middle, ia, ib);
            }
        }

        // Parts the skin along the mouth and lines what is behind it: from each lip back to one point in the throat, so that
        // the body stays closed whether the mouth is open or not.
        void cutMouth(int deep) {

            const Anatomy& a = body_.a;
            std::vector<unsigned int> skin;
            skin.swap(index_);
            std::map<std::pair<unsigned int, unsigned int>, unsigned int> edges;// the upper lip's vertex, the lower's is next
            const auto along = [&](unsigned int i, unsigned int j) {
                const float fi = overMouth(place_[i]), fj = overMouth(place_[j]);
                return fi / (fi - fj);
            };
            const auto part = [&](unsigned int i, unsigned int j) {
                if (i > j) std::swap(i, j);
                const auto [it, isNew] = edges.try_emplace({i, j}, 0u);
                if (isNew) {
                    const float f = along(i, j), u = mix(uv_[2 * i], uv_[2 * j], f), v = mix(uv_[2 * i + 1], uv_[2 * j + 1], f);
                    const Vector3 p = mix(place_[i], place_[j], f), n = unit(mix(out_[i], out_[j], f), out_[i]);
                    it->second = vertex(p, n, u, v, -1);
                    vertex(p, n, u, v, 1);
                }
                return it->second;
            };

            std::vector<std::pair<unsigned int, unsigned int>> lips;
            for (std::size_t t = 0; t < skin.size(); t += 3) {
                std::array<unsigned int, 3> c{skin[t], skin[t + 1], skin[t + 2]};
                const auto over = [&](unsigned int i) { return overMouth(place_[i]) >= 0.f; };
                const int count = over(c[0]) + over(c[1]) + over(c[2]);
                if (count != 0 && count != 3 && std::min({place_[c[0]].x, place_[c[1]].x, place_[c[2]].x}) < a.mouth) {
                    // the one that is alone on its side first
                    while (over(c[0]) != (count == 1)) std::rotate(c.begin(), c.begin() + 1, c.end());
                    const auto at = [&](unsigned int j) { return mix(place_[c[0]].x, place_[j].x, along(c[0], j)); };
                    if (std::min(at(c[1]), at(c[2])) < a.mouth) {
                        const auto p = part(c[0], c[1]), q = part(c[0], c[2]);
                        const unsigned int own = count == 1 ? 0u : 1u, other = 1u - own;
                        index_.insert(index_.end(), {c[0], p + own, q + own, p + other, c[1], c[2], p + other, c[2], q + other});
                        lips.emplace_back(p, q);
                        continue;
                    }
                }
                index_.insert(index_.end(), {c[0], c[1], c[2]});
            }

            const float throat = 1.35f * a.mouth;
            const Vector3 end(throat, a.mouthY - a.mouthFall * throat, 0.f);
            std::map<unsigned int, unsigned int> columns;
            const auto column = [&](unsigned int lip) {
                const auto [it, isNew] = columns.try_emplace(lip, 0u);
                if (isNew) {
                    const int jaw = jaw_[lip];
                    const Vector3 from = place_[lip];
                    const float wide = std::sqrt(saturate(1.f - from.x / a.mouth));// none at the corner
                    for (int k = 0; k <= deep; ++k) {
                        const float d = static_cast<float>(k) / static_cast<float>(deep);
                        Vector3 p = mix(from, end, d);
                        const Station s = body_.section(p.x);
                        p.z = from.z * std::sqrt(1.f - d) * (1.f - 0.10f * ramp(0.f, 0.15f, d));
                        const float middle = 1.f - std::min(p.z * p.z / std::max(s.half * s.half, 1e-8f), 1.f);
                        const float vault = 0.55f * (jaw < 0 ? s.up : s.down) * std::pow(std::sin(PI * std::min(d, 0.999f)), 0.8f) * wide * std::sqrt(middle);
                        p.y -= static_cast<float>(jaw) * vault;
                        const Vector3 n = unit({-0.35f, static_cast<float>(jaw), -0.9f * p.z / std::max(s.half, 1e-3f)}, {0.f, static_cast<float>(jaw), 0.f});
                        const auto uv = inCell(CFinlet, 0.78f + 0.18f * std::clamp(from.z / 0.04f, -1.f, 1.f), d);
                        const auto i = vertex(p, n, uv.x, uv.y, jaw);
                        if (k == 0) it->second = i;
                    }
                }
                return it->second;
            };
            for (const auto& [p, q] : lips) {
                for (const unsigned int jaw : {0u, 1u}) {
                    const auto c0 = column(p + jaw), c1 = column(q + jaw);
                    for (int k = 0; k < deep; ++k) {
                        const auto i = static_cast<unsigned int>(k);
                        triangle(c0 + i, c1 + i, c0 + i + 1);
                        triangle(c1 + i, c1 + i + 1, c0 + i + 1);
                    }
                }
            }
        }

        // A fin of a surface f(across the rays, out along them), given thickness: thin, and thinner towards its edge.
        void fin(const std::function<Vector3(float, float)>& f, int cell, int out, int across, float thick) {

            const auto over = [&](float u, float w) {
                constexpr float e = 0.01f;
                const Vector3 du = f(std::min(u + e, 1.f), w) - f(std::max(u - e, 0.f), w), dw = f(u, std::min(w + e, 1.f)) - f(u, std::max(w - e, 0.f));
                return cross(du, dw);
            };
            const Vector3 facing = unit(over(0.5f, 0.5f), {0.f, 0.f, 1.f});
            for (const float side : {1.f, -1.f}) {
                const auto first = static_cast<unsigned int>(place_.size());
                for (int i = 0; i <= out; ++i) {
                    for (int j = 0; j <= across; ++j) {
                        const float w = static_cast<float>(i) / static_cast<float>(out), u = static_cast<float>(j) / static_cast<float>(across);
                        // where the edge runs along the rays there is no telling from the two of them
                        const Vector3 own = unit(over(u, w), facing);
                        const Vector3 n = unit(own * ramp(0.2f, 0.7f, own.dot(facing)) + facing * 0.05f, facing) * side;
                        const float rim = i == out || j == 0 || j == across ? 0.f : 1.f;// the two sides meet there
                        const auto uv = inCell(cell, cell == CFinlet ? 0.46f * u : u, w);
                        vertex(f(u, w) + n * (0.5f * thick * mix(1.f, 0.35f, w) * rim), n, uv.x, uv.y);
                    }
                }
                grid(first, out, across);
            }
        }

        [[nodiscard]] static float rayLength(const Fin& d, float u) {

            const float rise = mix(d.front, 1.f, std::sin(0.5f * PI * saturate(u / d.peak)));
            const float fall = saturate((u - d.peak) / (1.f - d.peak));
            return d.ray * rise * mix(1.f, d.end, d.hollow > 1.f ? std::pow(fall, d.hollow) : 1.f - std::pow(1.f - fall, 1.f / d.hollow));
        }

        // The rays' tips stand a little proud of the skin between them.
        [[nodiscard]] float ragged(float u, float rays) const { return rough_ ? 1.f : 1.f - 0.030f * (0.5f - 0.5f * std::cos(2.f * PI * rays * u)); }

        void fins(int out, int across) {

            int number = 0;
            const auto standing = [&](const Fin& d, float side, int o, int c) {
                const float sway = pose_.sway[static_cast<std::size_t>(number++ % 16)];
                fin([&, side, sway](float u, float w) {
                    const float x = mix(d.from, d.to, u);
                    const Station s = body_.section(x);
                    const float lean = mix(80.f, mix(d.lean, d.lean + 14.f, u), pose_.spread) * math::DEG2RAD;
                    const float l = rayLength(d, u) * ragged(u, 22.f), bent = lean + 0.22f * w;
                    // rooted under the skin
                    const float y = (side > 0.f ? s.up : s.down) - 0.005f;
                    return Vector3(x + w * l * std::sin(bent), side * (y + w * (l + 0.005f) * std::cos(bent)), sway * w * w * l);
                },
                    d.cell, o, c, 0.0050f);
            };
            for (const auto& d : body_.a.back) standing(d, 1.f, out, across);
            for (const auto& d : body_.a.belly) standing(d, -1.f, out, across);
            for (int i = 0; i < body_.a.finlets; ++i) {
                const float x = mix(0.690f, 0.835f, static_cast<float>(i) / static_cast<float>(body_.a.finlets - 1));
                const Fin d{x, x + 0.014f, 0.022f, 62.f, 1.f, .1f, .35f, 1.f, CFinlet};
                standing(d, 1.f, 1, 2);
                standing(d, -1.f, 1, 2);
            }

            const Tail& t = body_.a.tail;
            const Station end = body_.section(t.from);
            fin([&](float u, float w) {
                const float q = 2.f * u - 1.f, open = mix(0.72f, 1.06f, pose_.spread);
                const float l = mix(t.middle, t.tip, std::pow(std::abs(q), t.fork)) * ragged(u, 26.f);
                // the outer rays leave the body along it and turn out
                const float angle = q * t.fan * open * math::DEG2RAD * mix(0.55f, 1.f, ramp(0.f, 0.5f, w));
                return Vector3(t.from + w * l * std::cos(angle), q * 0.90f * (q > 0.f ? end.up : end.down) + w * l * std::sin(angle), pose_.sway[15] * 0.6f * w * w * l);
            },
                CTail, out + out / 2, across + across / 2, 0.0090f);

            for (const float side : {1.f, -1.f}) {
                paired(body_.a.pectoral, side, out, across);
                paired(body_.a.pelvic, side, out, across / 2);
            }
        }

        void paired(const PairedFin& d, float side, int out, int across) {

            const float hold = mix(0.35f, 1.3f, pose_.spread) + (side > 0.f ? pose_.sway[13] : pose_.sway[14]);
            fin([&, side, hold](float u, float w) {
                // u from the upper edge to the lower
                const float angle = d.angle * math::DEG2RAD;
                const Station s = body_.section(d.x);
                const Vector3 mid = Body::point(s, angle);
                const Vector3 n = unit({0.f, std::sin(angle) * s.half, std::cos(angle) * 0.5f * (s.up + s.down)}, {0.f, 0.f, 1.f});
                const Vector3 along(0.f, n.z, -n.y);// up the skin
                const float drop = (d.down + (u - 0.5f) * d.fan * mix(0.5f, 1.2f, pose_.spread)) * math::DEG2RAD, off = d.out * hold * math::DEG2RAD;
                const float pointed = mix(0.80f, 1.f, ramp(0.f, 0.16f, u)) * mix(1.f, 0.44f, ramp(0.10f, 1.10f, u));
                const float shape = mix(std::pow(std::sin(PI * mix(0.22f, 0.80f, u)), 0.75f), pointed, d.point);
                const float l = d.ray * shape * ragged(u, 14.f);
                const Vector3 back(std::cos(drop), 0.f, 0.f);
                const Vector3 way = (back - along * std::sin(drop)) * std::cos(off) + n * std::sin(off);
                const Vector3 at = mid - n * (0.0015f + 0.0095f * ramp(0.10f, 0.f, w)) + Vector3(d.base * (0.25f * (u - 0.5f) - 0.42f * std::sin(PI * u)), 0.f, 0.f) + along * (d.base * (0.5f - u));
                // it curves back towards the body
                const Vector3 p = at + way * (w * (l + 0.004f)) - n * (0.10f * w * w * l);
                return Vector3(p.x, p.y, side * p.z);
            },
                d.cell, out, across, 0.0045f);
        }

        void eyes(int rings, int around) {

            const float y = body_.a.eyeY;
            const Station s = body_.section(body_.a.eyeX);
            const float angle = std::asin(saturate(y / s.up)), r = body_.a.eye;
            Vector3 n;
            const Vector3 p = body_.skin(body_.a.eyeX, angle, &n, true);
            const Vector3 e1 = unit(Vector3(1.f, 0.f, 0.f) - n * n.x, {1.f, 0.f, 0.f});
            const Vector3 e2 = cross(n, e1) * (cross(n, e1).y < 0.f ? -1.f : 1.f);
            for (const float side : {1.f, -1.f}) {
                const auto first = static_cast<unsigned int>(place_.size());
                for (int i = 0; i <= rings; ++i) {
                    for (int j = 0; j <= around; ++j) {
                        const float q = static_cast<float>(i) / static_cast<float>(rings), a = 2.f * PI * static_cast<float>(j == around ? 0 : j) / static_cast<float>(around);
                        const Vector3 d = e1 * std::cos(a) + e2 * std::sin(a);
                        // a dome that goes in under the skin at its edge
                        const Vector3 c = p + d * (r * 1.04f * q) + n * (r * (0.15f - 0.30f * q * q)), m = unit(n + d * (0.95f * q), n);
                        const auto uv = inCell(CEye, 0.5f + 0.48f * q * std::cos(a), 0.5f + 0.48f * q * std::sin(a));
                        vertex({c.x, c.y, side * c.z}, {m.x, m.y, side * m.z}, uv.x, uv.y);
                    }
                }
                grid(first, rings, around);
            }
        }

        void barbel() {

            const float l = body_.a.barbel, x = 0.034f;
            const Station s = body_.section(x);
            constexpr int rings = 10, around = 8;
            const auto spine = [&](float t) { return Vector3(x + l * (0.10f * t + 0.45f * t * t), -s.down + 0.002f - l * (0.95f * t - 0.18f * t * t), pose_.sway[12] * l * t * t); };
            const auto first = static_cast<unsigned int>(place_.size());
            for (int i = 0; i <= rings; ++i) {
                const float t = static_cast<float>(i) / rings;
                const Vector3 way = unit(spine(t + 0.02f) - spine(t - 0.02f), {0.f, -1.f, 0.f}), e2 = unit(cross(way, {0.f, 0.f, 1.f}), {1.f, 0.f, 0.f}), e1 = cross(e2, way);
                for (int j = 0; j <= around; ++j) {
                    const float a = 2.f * PI * static_cast<float>(j == around ? 0 : j) / around;
                    const Vector3 d = e1 * std::cos(a) + e2 * std::sin(a);
                    vertex(spine(t) + d * (0.0021f * (1.f - 0.85f * t)), d, 0.10f, 0.22f * kBody);
                }
            }
            grid(first, rings, around);
        }
    };

    // ----------------------------------------------------------------- paint

    struct Texel {
        Vector3 colour;
        float rough = 0.4f, metal = 0.f;
        float height = 0.f;// of the fine relief, in lengths of the fish
    };

    inline std::uint32_t scramble(std::uint32_t h) {

        h = (h ^ (h >> 15)) * 0x2c1b3c6du;
        h = (h ^ (h >> 12)) * 0x297a2d39u;
        return h ^ (h >> 15);
    }

    // The scales lie as tiles do, each over those behind it. The one on top at a point, `along` the body and across it in
    // scales; there are `rows` of them round the body, an even number.
    struct Scale {
        float edge;      // how far ahead of its free edge, in scales
        float side;      // of its middle, -1 to 1
        float a, b, c, d;// drawn for it, 0 to 1
    };
    Scale scaleAt(float along, float row, int rows) {

        Scale s{};
        float first = 1e9f;
        const int below = static_cast<int>(std::floor(row));
        for (int j = below; j <= below + 1; ++j) {
            const float dy = row - static_cast<float>(j), odd = j & 1 ? 0.5f : 0.f;
            const float reach = 0.95f * std::sqrt(std::max(1.f - dy * dy, 0.f));
            const auto n = static_cast<std::uint32_t>(((j % rows) + rows) % rows);
            for (int i = static_cast<int>(std::floor(along - odd - reach)) - 1;; ++i) {
                const std::uint32_t h = scramble(static_cast<std::uint32_t>(i + 64) * 0x8da6b343u ^ n * 0xd8163841u);
                const float x = static_cast<float>(i) + odd + 0.26f * (static_cast<float>(h & 255u) / 255.f - 0.5f);
                if (x + reach < along) continue;
                if (x < first) {
                    const std::uint32_t k = scramble(h * 0x9e3779b9u + 1u);
                    const auto draw = [&](int shift) { return static_cast<float>((k >> shift) & 255u) / 255.f; };
                    first = x;
                    s = {x + reach - along, dy, draw(0), draw(8), draw(16), draw(24)};
                }
                break;
            }
        }
        return s;
    }

    // How this very fish differs from others of its kind.
    struct Tint {
        float offset;// into the noise
        float dark, warm;
    };

    // The nearest of one jittered point a cell, over the skin: its distance and what is drawn for it.
    float spots(const Vector3& p, float scale, std::uint32_t seed, float& draw) {

        const Vector3 q = p * scale;
        const int x = static_cast<int>(std::floor(q.x)), y = static_cast<int>(std::floor(q.y)), z = static_cast<int>(std::floor(q.z));
        float least = 1e9f;
        for (int k = z - 1; k <= z + 1; ++k) {
            for (int j = y - 1; j <= y + 1; ++j) {
                for (int i = x - 1; i <= x + 1; ++i) {
                    std::uint32_t h = static_cast<std::uint32_t>(i) * 0x8da6b343u ^ static_cast<std::uint32_t>(j) * 0xd8163841u ^ static_cast<std::uint32_t>(k) * 0xcb1ab31fu ^ seed * 0x9e3779b9u;
                    h = scramble(h);
                    const float ax = static_cast<float>(i) + static_cast<float>(h & 1023u) / 1023.f - q.x;
                    const float ay = static_cast<float>(j) + static_cast<float>((h >> 10) & 1023u) / 1023.f - q.y;
                    const float az = static_cast<float>(k) + static_cast<float>((h >> 20) & 1023u) / 1023.f - q.z;
                    const float d = ax * ax + ay * ay + az * az;
                    if (d < least) {
                        least = d;
                        draw = static_cast<float>((h * 0x9e3779b9u) >> 24) / 255.f;
                    }
                }
            }
        }
        return std::sqrt(least);
    }

    // `up` is how far round the body: 0 the middle of the belly, 1 the back; v the same on the texture.
    Texel paintBody(FishSpecies species, const Body& body, const Station& s, const Vector3& p, float up, float v, const Tint& tint) {

        Texel t;
        const Anatomy& a = body.a;
        const float n = noises(p, 9.f, tint.offset), fine = noises(p, 70.f, tint.offset + 31.f), grain = noise(p, 260.f, tint.offset);
        // height over the middle as a part of the body's, -1 the belly .. 1 the back
        const float level = p.y > 0.f ? p.y / std::max(s.up, 1e-4f) : p.y / std::max(s.down, 1e-4f);
        const float fromLine = p.y - body.line(p.x) + 0.0011f * noise(p, 34.f, tint.offset + 23.f);
        const float behindGill = p.x - body.gill(p.y);
        const float trunk = ramp(-0.004f, 0.004f, behindGill);
        const float dash = 0.5f + 0.5f * std::cos(2.f * PI * (84.f * p.x + 0.4f * n));
        const float line = bell(fromLine / mix(0.0013f, 0.0021f, dash)) * mix(0.62f, 1.f, dash) * (1.f + 0.25f * fine) * trunk * ramp(body.root - 0.012f, body.root - 0.045f, p.x);

        switch (species) {
            case FishSpecies::Saithe: {
                const Vector3 back = mix(rgb(24, 31, 33), rgb(42, 45, 36), 0.5f + tint.warm), flank = mix(rgb(118, 127, 124), rgb(132, 132, 106), 0.5f + tint.warm);
                const Vector3 low = rgb(190, 194, 184), belly = rgb(222, 224, 216);
                // dark down to the line, then silver
                const float dark = ramp(-0.030f, 0.030f, fromLine + 0.010f * n);
                t.colour = mix(mix(belly, low, ramp(-0.85f, -0.45f, level + 0.08f * n)), flank, ramp(-0.62f, 0.05f, level + 0.10f * n));
                t.colour = mix(t.colour, back, mix(0.88f, 0.97f, tint.dark) * dark);
                t.colour = t.colour * (1.f + 0.10f * fine + 0.05f * grain);
                t.metal = 0.34f * (1.f - dark) * ramp(-0.95f, -0.5f, level) + 0.06f;
                t.rough = mix(0.36f, 0.44f, dark) + 0.05f * fine;
                t.colour = mix(t.colour, rgb(214, 218, 208), 0.82f * line);
                t.height += 0.00016f * line;
                break;
            }
            case FishSpecies::Cod: {
                // from olive to a red brown, as the bottom it lives over
                const Vector3 back = mix(rgb(74, 74, 58), rgb(90, 74, 58), 0.5f + tint.warm), flank = mix(rgb(144, 145, 128), rgb(150, 138, 120), 0.5f + tint.warm);
                const Vector3 spot = mix(rgb(52, 50, 36), rgb(70, 50, 36), 0.5f + tint.warm), belly = rgb(230, 231, 226);
                const float high = ramp(-0.35f, 0.85f, level + 0.16f * n), white = ramp(-0.28f, -0.72f, level + 0.16f * n);
                t.colour = mix(flank, back, high);
                // blotches that run together over the back and thin out down the flank
                const Vector3 q = p + Vector3(0.007f * noise(p, 60.f, tint.offset + 5.f), 0.007f * noise(p, 60.f, tint.offset + 3.f), 0.007f * noise(p, 60.f, tint.offset + 7.f));
                float draw = 0.f;
                const float d = spots(q, 92.f, static_cast<std::uint32_t>(tint.offset * 97.f), draw);
                const float size = mix(0.36f, 0.66f, draw) * mix(0.60f, 1.10f, high) * (1.f + 0.35f * noise(p, 22.f, tint.offset + 13.f));
                const float mark = ramp(size + 0.24f, size - 0.20f, d + 0.30f * fine) * (1.f - white) * mix(1.f, 0.45f, ramp(0.16f, 0.05f, p.x));
                t.colour = mix(t.colour, spot, mix(0.42f, 0.58f, high) * mark);
                t.colour = mix(t.colour, belly, white);
                t.colour = t.colour * (mix(1.06f, 0.86f, tint.dark) + 0.12f * fine + 0.05f * grain);
                t.metal = 0.05f;
                t.rough = 0.42f + 0.06f * fine + 0.05f * white;
                t.colour = mix(t.colour, rgb(214, 212, 198), 0.66f * line);
                t.height += 0.00016f * line;
                break;
            }
            case FishSpecies::Mackerel: {
                const float back = ramp(0.10f, 0.34f, level + 0.05f * n), belly = ramp(-0.30f, -0.80f, level + 0.06f * n);
                t.colour = mix(rgb(202, 208, 208), mix(rgb(24, 62, 74), rgb(48, 84, 66), 0.5f + 0.9f * n + tint.warm), back);
                // the flank's sheen: rose, then brass lower down
                const Vector3 sheen = mix(rgb(204, 196, 150), rgb(214, 184, 182), ramp(-0.35f, 0.05f, level + 0.3f * n));
                t.colour = mix(t.colour, sheen, 0.45f * (1.f - back) * (1.f - belly));
                t.colour = mix(t.colour, rgb(236, 236, 230), belly);
                // bars over the back, wavering, that break up where they end
                const float phase = p.x * 39.f + 0.36f * std::sin(level * 7.f + 9.f * p.x + tint.offset) + 1.05f * noises(p, 13.f, tint.offset + 41.f);
                const float reach = 0.13f + 0.11f * std::sin(phase * 2.4f) + 0.10f * fine;
                const float bar = ramp(-0.10f, 0.38f, std::sin(2.f * PI * phase)) * ramp(reach - 0.05f, reach + 0.09f, level) * ramp(0.185f, 0.235f, p.x);
                t.colour = mix(t.colour, rgb(10, 22, 28), 0.93f * bar);
                // the top of the head is plain and dark
                t.colour = mix(t.colour, rgb(26, 48, 54), 0.9f * ramp(0.235f, 0.18f, p.x) * ramp(0.12f, 0.42f, level));
                t.colour = t.colour * (1.f + 0.10f * fine);
                t.metal = 0.56f * (1.f - 0.7f * belly) * (1.f - bar) * (1.f - 0.75f * back);
                t.rough = 0.30f + 0.06f * fine + 0.10f * belly + 0.06f * back;
                t.colour = t.colour * (1.f - 0.16f * line * (1.f - back));
                t.height += 0.00025f * line;
                break;
            }
        }

        const float end = ramp(body.root - 0.045f, body.root - 0.004f, p.x + 0.006f * n);
        const Vector3 tail = species == FishSpecies::Cod ? mix(rgb(72, 70, 56), rgb(86, 68, 54), 0.5f + tint.warm) : species == FishSpecies::Saithe ? rgb(56, 62, 60) : rgb(38, 50, 52);
        t.colour = mix(t.colour, tail, 0.92f * end);
        t.metal *= 1.f - end;

        const float behind = trunk * ramp(body.root, body.root - 0.03f, p.x), head = 1.f - trunk;
        const float girth = body.girth(s), fromBack = 0.5f * (1.f - up) * girth, fromBelly = 0.5f * up * girth;

        // The scales, small and set deep in a cod, hardly there in a mackerel. Each lies a little askew and has its own shine.
        struct Kind {
            float along;
            int rows;
            float lift, outline, shade;
        };
        static constexpr Kind kinds[] = {{196.f, 118, 0.00026f, 0.18f, 0.17f}, {214.f, 128, 0.00020f, 0.12f, 0.11f}, {250.f, 150, 0.00006f, 0.04f, 0.03f}};
        const Kind& k = kinds[static_cast<int>(species)];
        const Scale scale = scaleAt(k.along * p.x + 0.45f * noise(p, 26.f, tint.offset + 3.f), static_cast<float>(k.rows) * v + 0.45f * noise(p, 26.f, tint.offset + 11.f), k.rows);
        const float worn = mix(0.55f, 1.f, ramp(-0.35f, 0.25f, noise(p, 15.f, tint.offset + 19.f)));// not as plain everywhere
        t.height += k.lift * worn * behind * (ramp(0.f, 0.10f, scale.edge) * (1.f - 0.7f * scale.edge) + 1.1f * (scale.a - 0.5f) * scale.side + 1.1f * (scale.b - 0.5f) * scale.edge);
        t.colour = t.colour * (1.f + behind * worn * (k.shade * (scale.c - 0.5f) - k.outline * bell(scale.edge / 0.13f) + 0.10f * k.outline));
        t.metal *= 1.f + 4.f * k.shade * (scale.d - 0.5f) * behind;

        // Under the skin: the muscle, in blocks folded like a W that lie one behind the other, the furrow between the upper
        // and the lower half, and the unevenness of what is soft.
        const float fold = std::abs(std::abs(level - 0.05f) - 0.42f);
        t.height += 0.00007f * std::sin(2.f * PI * (47.f * p.x - 2.1f * fold + 0.9f * n)) * behind * ramp(-0.80f, -0.45f, level) * ramp(0.98f, 0.80f, level) * std::max(0.6f + 1.4f * n, 0.f);// only here and there
        t.height += -0.0009f * bell(fromLine / 0.0095f) * behind;
        t.height += 0.00085f * noises(p, 24.f, tint.offset + 27.f) + 0.00016f * fine;
        t.height += 0.00030f * noises(p, 62.f, tint.offset + 37.f) * head;

        // the roots of the fins: the skin gathers into pleats over the first of the rays and darkens
        const auto root = [&](const Fin& fin, float away) {
            const float in = ramp(fin.from - 0.012f, fin.from + 0.006f, p.x) * ramp(fin.to + 0.012f, fin.to - 0.004f, p.x), near = ramp(0.020f, 0.002f, away) * in;
            t.height += near * (0.0009f + 0.00014f * std::cos(2.f * PI * (22.f * (p.x - fin.from) / (fin.to - fin.from) - 38.f * away)));
            t.colour = t.colour * (1.f - 0.34f * ramp(0.009f, 0.f, away) * in);
        };
        for (const auto& fin : a.back) root(fin, fromBack);
        for (const auto& fin : a.belly) root(fin, fromBelly);
        for (const auto* fin : {&a.pectoral, &a.pelvic}) {
            const Vector3 at = Body::point(body.section(fin->x), fin->angle * math::DEG2RAD);
            const float dx = p.x - at.x, dy = p.y - at.y, r = std::hypot(dx * 1.1f, dy) / fin->base;
            t.height += fin->base * (0.055f * bell(r / 0.8f) - 0.018f * bell((r - 1.1f) / 0.3f) + 0.012f * bell(r) * std::sin(620.f * dy + 90.f * dx + 2.f * n));
            t.colour = t.colour * (1.f - 0.20f * bell((r - 0.85f) / 0.45f) * (1.f + 0.8f * n));
            t.colour = mix(t.colour, species == FishSpecies::Cod ? rgb(164, 136, 122) : rgb(150, 132, 124), 0.22f * bell(r / 0.9f));
        }

        // the head: fine dark dots over all of it and beyond, and patches of gold or silver on the cheek
        const float reach = ramp(0.10f, -0.01f, behindGill);
        if (reach > 0.f) {
            float draw = 0.f;
            const float d = spots(p, 330.f, static_cast<std::uint32_t>(tint.offset * 53.f), draw);
            const float dots = species == FishSpecies::Cod ? 0.30f : species == FishSpecies::Saithe ? 0.20f : 0.06f;
            t.colour = t.colour * (1.f - dots * reach * ramp(0.62f, 0.20f, d) * draw * (1.f + 0.6f * n) * ramp(-1.05f, -0.30f, level));
            const float cx = p.x - (a.eyeX + 3.1f * a.eye), cy = p.y - (a.eyeY - 0.6f * a.eye);
            const float leaf = ramp(0.02f, 0.38f, noises(p, 44.f, tint.offset + 71.f)) * bell(std::hypot(cx, 1.3f * cy) / (3.2f * a.eye)) * head;
            t.colour = mix(t.colour, species == FishSpecies::Cod ? rgb(186, 182, 152) : species == FishSpecies::Saithe ? rgb(186, 190, 172) : rgb(214, 206, 172), 0.55f * leaf);
            t.metal = std::max(t.metal, 0.45f * leaf);
            // pores in a row under the eye and along the jaw
            const float row = std::min(std::abs(p.y - (a.eyeY - 1.9f * a.eye + 0.30f * (p.x - a.eyeX))), std::abs(p.y - (body.corner() - 0.024f)));
            const float pore = bell(row / 0.0016f) * ramp(0.80f, 0.97f, std::cos(2.f * PI * (58.f * p.x + 0.9f * n))) * ramp(a.mouth * 0.4f, a.mouth * 0.7f, p.x) * ramp(a.gillX - 0.06f, a.gillX - 0.08f, p.x);
            t.height += -0.0004f * pore;
            t.colour = t.colour * (1.f - 0.22f * pore);
            // lines that fan out over the gill cover
            const float fx = p.x - (a.eyeX + 3.0f * a.eye), fy = p.y - (a.eyeY + 0.3f * a.eye);
            t.height += 0.00013f * std::sin(34.f * std::atan2(fy, fx) + 3.f * n) * ramp(0.02f, 0.05f, std::hypot(fx, fy)) * ramp(-0.004f, 0.006f, body.beforeCover(p)) * head;
        }

        // the mouth, the plates of the cheek, the nostrils
        float there;
        const float lip = body.mouth(p, there);
        const float cleft = bell(lip / 0.0019f) * there;
        const float low = ramp(0.004f, -0.045f, p.y - a.gillY), high = ramp(0.070f, 0.030f, p.y - a.gillY);
        // the gill cover ends in a thin pale skin with shade in under it, and has folds beside it low down
        const float slit = bell((behindGill - 0.0010f) / mix(0.0012f, 0.0022f, low)) * high * (0.75f + 0.5f * n);
        const float under = (behindGill > 0.f ? std::exp(-behindGill / 0.0075f) : 0.f) * high;
        const float rim = bell((behindGill + 0.0040f) / 0.0028f) * high;
        const float folds = (bell((behindGill + 0.0125f + 0.002f * n) / 0.0020f) + 0.7f * bell((behindGill + 0.0225f + 0.003f * n) / 0.0022f)) * low;
        const float cheek = bell(body.beforeCover(p) / 0.0034f) * ramp(0.040f, 0.010f, p.y) * ramp(-0.095f, -0.060f, p.y);
        const float crease = bell(body.corner(p) / 0.0026f);
        const auto hole = [&](float x, float y, float size) { return bell(std::hypot(p.x - (a.eyeX - x * a.eye), p.y - (a.eyeY + y * a.eye)) / size); };
        const float nostril = std::max(hole(1.72f, 0.46f, 0.0021f), hole(1.45f, 0.62f, 0.0026f));
        const float fromEye = body.fromEye(p) / a.eye;
        const float socket = bell((fromEye - 1.02f) / 0.10f), lid = bell((fromEye - 1.22f) / 0.10f);
        const float lips = there * bell((std::abs(lip) - 0.0070f) / 0.0056f);
        t.colour = mix(t.colour, species == FishSpecies::Cod ? rgb(202, 184, 174) : rgb(112, 112, 108), mix(0.62f, 0.40f, static_cast<float>(lip > 0.f)) * lips);
        t.colour = mix(t.colour, t.colour * 0.5f + rgb(226, 220, 202) * 0.5f, 0.45f * rim);
        t.colour = t.colour * ((1.f - 0.66f * cleft) * (1.f - 0.58f * saturate(slit)) * (1.f - 0.42f * under) * (1.f - 0.14f * cheek) * (1.f - 0.26f * saturate(folds)) *
                               (1.f - 0.42f * crease) * (1.f - 0.72f * nostril) * (1.f - 0.40f * socket) * (1.f - 0.12f * lid));
        t.metal *= (1.f - cleft) * (1.f - 0.7f * lips) * (1.f - under) * (1.f - 0.5f * rim);
        t.height += -0.0016f * cleft - 0.0011f * slit + 0.0005f * rim - 0.0009f * folds - 0.0005f * cheek - 0.0010f * crease - 0.0013f * nostril + 0.0007f * hole(1.60f, 0.54f, 0.0070f) - 0.0003f * lid;
        t.height += 0.00020f * a.lips * lips * std::sin(2.f * PI * (190.f * p.x + 1.5f * fine));// the lips are wrinkled

        // Wet, but not evenly: slime lies thick here and thin there, and what is folded in holds none of the light.
        t.rough += -0.05f + 0.15f * noises(p, 15.f, tint.offset + 81.f) + 0.07f * noise(p, 52.f, tint.offset + 83.f) + 0.7f * k.shade * (scale.b - 0.5f) * behind;
        t.rough = std::clamp(mix(t.rough, 0.7f, std::max({cleft, socket, 0.7f * under, nostril})), 0.20f, 0.75f);
        return t;
    }

    // u across the rays, w out along them.
    Texel paintFin(FishSpecies species, const Body& body, int cell, float u, float w, const Tint& tint) {

        Texel t;
        if (cell == CEye) {
            const float x = (u - 0.5f) / 0.48f, y = (w - 0.5f) / 0.48f, r = std::hypot(x, y);
            // metal leaf, mottled, with a bright ring at the pupil, and dark above where the light comes from
            const float mottle = noises({2.2f * x, 2.2f * y, 0.f}, 1.7f, tint.offset + 90.f), fibre = noise({9.f * std::atan2(y, x), 1.5f * r, 0.f}, 1.f, tint.offset + 95.f);
            const float leaf = saturate(0.5f + 0.75f * mottle + 0.16f * fibre);
            Vector3 iris = species == FishSpecies::Cod ? mix(rgb(100, 88, 62), rgb(194, 182, 146), leaf) : species == FishSpecies::Saithe ? mix(rgb(96, 100, 94), rgb(188, 190, 176), leaf)
                                                                                                                                          : mix(rgb(128, 122, 88), rgb(214, 208, 170), leaf);
            iris = mix(iris, rgb(40, 38, 32), 0.75f * ramp(0.05f, 0.75f, y + 0.18f * mottle) + 0.45f * ramp(0.80f, 0.94f, r));
            const float pupil = (species == FishSpecies::Cod ? 0.57f : 0.60f) + 0.025f * std::cos(2.f * std::atan2(y, x)) + 0.012f * mottle;
            t.colour = mix(rgb(6, 7, 9), iris, ramp(pupil - 0.015f, pupil + 0.02f, r));
            t.colour = mix(t.colour, rgb(230, 222, 192), 0.55f * bell((r - pupil - 0.035f) / 0.018f));
            t.colour = mix(t.colour, rgb(26, 28, 28), ramp(0.92f, 1.f, r));
            t.rough = 0.06f;
            t.metal = 0.45f * ramp(pupil, pupil + 0.05f, r) * ramp(1.f, 0.9f, r);
            return t;
        }
        if (cell == CFinlet) {
            if (u > 0.5f) {// the inside of the mouth: the lip, pale flesh, and dark towards the throat
                const float mottle = noises({6.f * u, 3.f * w, 0.f}, 3.f, tint.offset + 70.f);
                const Vector3 lip = species == FishSpecies::Cod ? rgb(196, 182, 168) : rgb(120, 122, 116);
                const Vector3 flesh = species == FishSpecies::Cod ? rgb(204, 168, 152) : species == FishSpecies::Saithe ? rgb(136, 120, 114) : rgb(150, 132, 126);
                t.colour = mix(lip, flesh, ramp(0.02f, 0.16f, w)) * (1.f + 0.14f * mottle);
                t.colour = mix(t.colour, rgb(66, 26, 24), ramp(0.14f, 0.50f, w + 0.06f * mottle));
                t.colour = mix(t.colour, rgb(8, 4, 4), ramp(0.40f, 0.82f, w));
                t.rough = mix(0.34f, 0.75f, ramp(0.08f, 0.40f, w + 0.1f * mottle));
                return t;
            }
            u = saturate(u / 0.46f);
        }
        const Vector3 at(u, 0.7f * w, 0.37f * static_cast<float>(cell));
        const float n = noises(at, 5.f, tint.offset + 50.f), fine = noises(at, 34.f, tint.offset + 60.f);
        const float rays = cell == CTail ? 26.f : cell == CPectoral ? 14.f : cell == CPelvic ? 6.f : cell == CFinlet ? 4.f : 22.f;
        // each ray splits in two on its way out
        u += 0.10f / rays * n;
        const float one = 0.5f + 0.5f * std::cos(2.f * PI * rays * u), two = 0.5f + 0.5f * std::cos(4.f * PI * rays * u);
        const float ray = std::pow(mix(one, two, ramp(0.45f, 0.75f, w)), 2.f);
        Vector3 skin, bone, rim;
        switch (species) {
            case FishSpecies::Saithe:
                skin = mix(rgb(62, 68, 64), rgb(72, 72, 58), 0.5f + tint.warm);
                bone = rgb(96, 100, 92);
                rim = rgb(40, 44, 44);
                if (cell == CPelvic || cell == CBelly1 || cell == CBelly2) skin = mix(skin, rgb(150, 152, 142), 0.62f), bone = rgb(176, 176, 164), rim = rgb(96, 98, 92);
                break;
            case FishSpecies::Cod:
                skin = mix(rgb(70, 68, 54), rgb(82, 66, 54), 0.5f + tint.warm);
                bone = rgb(116, 109, 92);
                rim = rgb(146, 142, 128);
                if (cell == CPelvic || cell == CPectoral) skin = mix(skin, rgb(130, 121, 100), 0.45f), rim = rgb(154, 148, 130);
                break;
            default:
                skin = rgb(66, 74, 74);
                bone = rgb(108, 116, 110);
                rim = rgb(46, 54, 54);
                if (cell == CPelvic || cell == CBelly1) skin = mix(skin, rgb(190, 190, 180), 0.7f), bone = rgb(206, 204, 194), rim = rgb(150, 150, 142);
                break;
        }
        t.colour = mix(skin, bone, 0.62f * ray);
        t.colour = mix(t.colour, rim, 0.65f * ramp(0.72f, 0.97f, w + 0.12f * n));
        if (cell == CBack1 || cell == CBack2 || cell == CBack3 || cell == CTail) {
            // the back's colour runs out onto them
            const Vector3 near = species == FishSpecies::Cod ? mix(rgb(72, 70, 56), rgb(86, 68, 54), 0.5f + tint.warm) : species == FishSpecies::Saithe ? rgb(56, 62, 60) : rgb(38, 50, 52);
            t.colour = mix(t.colour, near, 0.75f * ramp(0.42f, 0.05f, w + 0.10f * n));
        }
        if (cell == CPectoral || cell == CPelvic) {
            const Vector3 flesh = species == FishSpecies::Cod ? rgb(142, 137, 120) : species == FishSpecies::Saithe ? rgb(124, 128, 118) : rgb(132, 142, 140);
            t.colour = mix(t.colour, flesh, 0.85f * ramp(0.36f, 0.08f, w + 0.10f * n)) * mix(0.72f, 1.f, ramp(0.05f, 0.15f, w));
        }
        t.colour = t.colour * (1.f + 0.24f * n + 0.16f * fine);
        t.rough = std::clamp(0.46f + 0.16f * n + 0.06f * fine, 0.3f, 0.7f);
        t.metal = 0.f;
        // the rays stand proud of the skin between them, less where they are fine
        t.height = 0.00042f * ray * mix(1.f, 0.35f, w) * ramp(0.02f, 0.14f, w) + 0.00012f * fine;
        (void) body;
        return t;
    }

    struct Maps {
        std::shared_ptr<DataTexture> colour, normal, surface;
    };

    Maps bake(const FishParams& params, const Body& body, const Tint& tint) {

        const int size = std::clamp(params.textureSize, 32, 4096);
        const auto S = static_cast<std::size_t>(size);
        std::vector<unsigned char> colour(4 * S * S), normal(4 * S * S), surface(4 * S * S);
        std::vector<float> height(S * S);
        const auto at = [&](int i) { return (static_cast<float>(i) + 0.5f) / static_cast<float>(size); };

        std::vector<Station> columns(S);
        std::vector<float> girths(S);
        for (int x = 0; x < size; ++x) {
            columns[static_cast<std::size_t>(x)] = body.section(at(x) * body.root);
            girths[static_cast<std::size_t>(x)] = std::max(body.girth(columns[static_cast<std::size_t>(x)]), 0.01f);
        }
        const auto cellOf = [&](float u, float v, float& cu, float& cw) {
            const float cx = u / kCellW, cy = (v - kBody) / kCellH;
            const int i = std::clamp(static_cast<int>(cx), 0, 4), j = std::clamp(static_cast<int>(cy), 0, 1);
            cu = saturate((cx - static_cast<float>(i) - 0.03f) / 0.94f);
            cw = saturate((cy - static_cast<float>(j) - 0.03f) / 0.94f);
            return j * 5 + i;
        };

        auto& pool = ThreadPool::shared();
        pool.parallelFor(0, size, [&](int y) {
            for (int x = 0; x < size; ++x) {
                const float u = at(x), v = at(y);
                Texel t;
                if (v < kBody) {
                    const float round = v / kBody;
                    const Station& s = columns[static_cast<std::size_t>(x)];
                    t = paintBody(params.species, body, s, Body::point(s, -0.5f * PI + 2.f * PI * round), 1.f - std::abs(2.f * round - 1.f), round, tint);
                } else {
                    float cu, cw;
                    const int cell = cellOf(u, v, cu, cw);
                    t = paintFin(params.species, body, cell, cu, cw, tint);
                }
                const std::size_t i = static_cast<std::size_t>(y) * S + static_cast<std::size_t>(x);
                height[i] = t.height;
                const auto byte = [](float f) { return static_cast<unsigned char>(std::lround(255.f * saturate(f))); };
                colour[4 * i] = byte(t.colour.x);
                colour[4 * i + 1] = byte(t.colour.y);
                colour[4 * i + 2] = byte(t.colour.z);
                colour[4 * i + 3] = 255;
                surface[4 * i] = 255;
                surface[4 * i + 1] = byte(t.rough);
                surface[4 * i + 2] = byte(t.metal);
                surface[4 * i + 3] = 255;
            }
        });
        const int bodyRows = static_cast<int>(kBody * static_cast<float>(size));
        pool.parallelFor(0, size, [&](int y) {
            for (int x = 0; x < size; ++x) {
                const bool skin = y < bodyRows;
                const int first = skin ? 0 : bodyRows, last = skin ? bodyRows - 1 : size - 1;
                // the body closes on itself over the seam; a fin's cell does not
                const int y0 = y > first ? y - 1 : skin ? last : y, y1 = y < last ? y + 1 : skin ? first : y;
                const int x0 = std::max(x - 1, 0), x1 = std::min(x + 1, size - 1);
                const auto h = [&](int px, int py) { return height[static_cast<std::size_t>(py) * S + static_cast<std::size_t>(px)]; };
                // How long a texel is on the fish, along and round it. The shader scales both slopes by the finer of the two.
                const float along = skin ? body.root / static_cast<float>(size) : 0.9f / static_cast<float>(size);
                const float round = skin ? girths[static_cast<std::size_t>(x)] / static_cast<float>(bodyRows) : 0.5f / static_cast<float>(size);
                const float least = std::min(along, round);
                const float nx = -(h(x1, y) - h(x0, y)) / (2.f * least), ny = -(h(x, y1) - h(x, y0)) / (2.f * least);
                const float l = 1.f / std::sqrt(nx * nx + ny * ny + 1.f);
                const std::size_t i = 4 * (static_cast<std::size_t>(y) * S + static_cast<std::size_t>(x));
                const auto byte = [](float f) { return static_cast<unsigned char>(std::lround(255.f * saturate(0.5f + 0.5f * f))); };
                normal[i] = byte(nx * l);
                normal[i + 1] = byte(ny * l);
                normal[i + 2] = byte(l);
                normal[i + 3] = 255;
            }
        });

        const auto texture = [&](std::vector<unsigned char>& from, bool srgb) {
            auto t = DataTexture::create(ImageData{std::move(from)}, static_cast<unsigned int>(size), static_cast<unsigned int>(size));
            texgen::finishTexture(t, srgb, false, 8);
            return t;
        };
        return {texture(colour, true), texture(normal, false), texture(surface, false)};
    }

}// namespace

float threepp::fauna::usualLength(FishSpecies species) { return anatomyOf(species).usual; }

Fish threepp::fauna::makeFish(const FishParams& params) {

    const Anatomy& anatomy = anatomyOf(params.species);
    const Body body(anatomy, params.condition);

    math::Rng rng(params.seed * 3u + static_cast<std::uint64_t>(params.species) + 11u);
    Tint tint{};
    tint.offset = rng.nextFloat(0.f, 40.f);
    tint.dark = rng.nextFloat(0.f, 1.f);
    tint.warm = rng.nextFloat(-0.5f, 0.5f);
    Pose pose;
    pose.spread = saturate(params.spread);
    for (auto& s : pose.sway) s = rng.nextFloat(-0.22f, 0.22f);

    Fish fish;
    fish.length = params.length > 0.f ? params.length : anatomy.usual;
    fish.mass = kFlesh * body.volume() * fish.length * fish.length * fish.length;
    fish.levels.resize(4);
    ThreadPool::shared().parallelFor(0, 4, [&](int i) {
        const int rings = 176 >> i, around = 72 >> i;
        fish.levels[static_cast<std::size_t>(i)] = Mesher(body, fish.length, pose, rings, around, i > 1).geometry(params.rig ? 0.f : params.mouth, params.mouthMorph, params.rig);
    });
    fish.min = fish.levels.front()->boundingBox->min();
    fish.max = fish.levels.front()->boundingBox->max();
    const auto place = [&](float x, float y) { return Vector3(0.f, y * fish.length, (0.5f - x) * fish.length); };
    for (std::size_t i = 0; i < kJoints.size(); ++i) fish.rig.rest[i] = place(kJoints[i], 0.f);
    fish.rig.rest[FishRig::jaw] = fish.rig.rest[FishRig::snout] = place(anatomy.mouth, body.corner());
    fish.rig.gape = anatomy.gape * math::DEG2RAD;

    const auto maps = bake(params, body, tint);
    fish.material = MeshPhysicalMaterial::create();
    fish.material->name = "fish";
    fish.material->morphTargets = fish.material->morphNormals = params.mouthMorph;
    fish.material->map = maps.colour;
    fish.material->normalMap = maps.normal;
    fish.material->roughnessMap = fish.material->metalnessMap = maps.surface;
    fish.material->roughness = fish.material->metalness = 1.f;
    return fish;
}

std::shared_ptr<LOD> threepp::fauna::createFish(const FishParams& params) { return createFish(makeFish(params)); }

std::shared_ptr<LOD> threepp::fauna::createFish(const Fish& fish) {

    auto lod = LOD::create();
    lod->name = "Fish";
    // At 1080 lines and 50 degrees of view a metre at distance d is 1160 / d pixels. A level takes over where its
    // rings, two of them to a hundredth of its length at first, are 3 pixels apart.
    float distance = 0.f, apart = fish.length / 176.f;
    for (const auto& level : fish.levels) {
        auto mesh = Mesh::create(level, fish.material);
        mesh->castShadow = mesh->receiveShadow = true;
        mesh->name = "Level " + std::to_string(lod->getLevels().size() + 1);
        lod->addLevel(mesh, distance, 0.1f);
        apart *= 2.f;
        distance = 1160.f * apart / 3.f;
    }
    return lod;
}
