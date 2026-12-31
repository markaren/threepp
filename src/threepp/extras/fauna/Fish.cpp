#include "threepp/extras/fauna/Fish.hpp"

#include "fish/Head.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/geometry/Bake.hpp"
#include "threepp/extras/geometry/Sdf.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/textures/DataTexture.hpp"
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
        float teeth, tongue;// how large, 1 a cod's
        float usual;        // length, m
        float off;          // how far the near meshes may be from the skin, in 1/176: less for one that shines
        fish::Features head;
    };

    // Places in the texture for the parts that are not the body.
    enum Cell { CTail, CBack1, CBack2, CBack3, CEye, CBelly1, CBelly2, CPectoral, CPelvic, CMouth };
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
                {{0.f, .0150f, .0165f, .0140f}, {.03f, .0262f, .0315f, .0232f}, {.08f, .044f, .054f, .036f}, {.15f, .063f, .078f, .047f}, {.25f, .081f, .102f, .055f}, {.35f, .088f, .112f, .057f}, {.45f, .085f, .107f, .053f}, {.55f, .073f, .089f, .044f}, {.65f, .054f, .062f, .031f}, {.74f, .034f, .036f, .018f}, {.80f, .023f, .023f, .010f}, {.83f, .021f, .021f, .007f}, {.862f, .025f, .025f, .0026f}},
                .016f,
                {{.310f, .405f, .100f, 46.f, .86f, .12f, .20f, .85f, CBack1}, {.425f, .646f, .092f, 46.f, .60f, .15f, .16f, .60f, CBack2}, {.660f, .808f, .064f, 52.f, .55f, .24f, .30f, .85f, CBack3}},
                {{.415f, .646f, .092f, 46.f, .55f, .22f, .16f, .65f, CBelly1}, {.662f, .812f, .058f, 52.f, .55f, .24f, .30f, .85f, CBelly2}},
                {.256f, -13.f, .024f, .118f, 17.f, 9.f, 32.f, .85f, CPectoral},
                {.222f, -66.f, .013f, .072f, 24.f, 26.f, 14.f, .9f, CPelvic},
                {.812f, .143f, .200f, 26.f, 1.25f},
                0,
                .106f, .0155f, .0180f,
                .246f, -.016f,
                .070f, .001f, .22f, 38.f,
                .043f, .000f, .000f, .5f,
                0.f, .55f, .74f, .70f, .092f,
                {.tip = .0035f,
                 .overhang = -.0050f,
                 .muscle = {.0022f, .150f, -.012f, .036f, .032f},
                 .cover = {.0026f, .196f, .008f, .036f, .036f},
                 .hollow = {-.0014f, .062f, .006f, .022f, .0085f},
                 .knob = {.0008f, .012f, .006f, .012f, .008f},
                 .joint = {-.0014f, .092f, -.030f, .020f, .010f},
                 .brow = .0010f,
                 .flat = .0008f,
                 .jaw = .0012f,
                 .chin = .0020f,
                 .gillOver = 8.f,
                 .gillUnder = 8.f,
                 .stands = .0036f,
                 .shoulder = .0040f,
                 .skin = .0110f,
                 .rays = .00020f,
                 .bone = .050f,
                 .slant = .15f,
                 .step = .0006f,
                 .upperLip = .0024f,
                 .lowerLip = .0036f,
                 .sunk = .0014f,
                 .fold = .0008f,
                 .strap = {.012f, .0056f, .044f, .0056f, .0030f, -.0012f, .0012f, .0024f, .0048f, .0011f},
                 .plate = 0.f,
                 .rim = .030f,
                 .lids = .35f,
                 .nostrils = {{{2.85f, .72f, .0012f}, {2.50f, .84f, .0015f}}},
                 .skull = .4f}};
        static const Anatomy cod{
                {{0.f, .0205f, .026f, .0235f}, {.022f, .0285f, .0385f, .0335f}, {.05f, .0405f, .0485f, .0430f}, {.095f, .0585f, .0640f, .0525f}, {.15f, .0770f, .0830f, .0605f}, {.25f, .097f, .115f, .066f}, {.34f, .101f, .124f, .066f}, {.45f, .093f, .109f, .057f}, {.55f, .077f, .086f, .045f}, {.65f, .057f, .061f, .031f}, {.74f, .038f, .038f, .019f}, {.80f, .028f, .027f, .012f}, {.835f, .025f, .024f, .008f}, {.868f, .029f, .028f, .0028f}},
                .018f,
                {{.300f, .430f, .098f, 36.f, .62f, .30f, .30f, 1.7f, CBack1}, {.440f, .632f, .088f, 40.f, .60f, .22f, .24f, 1.15f, CBack2}, {.645f, .812f, .078f, 42.f, .52f, .36f, .42f, 1.6f, CBack3}},
                {{.452f, .640f, .084f, 40.f, .52f, .36f, .28f, 1.4f, CBelly1}, {.652f, .808f, .074f, 42.f, .52f, .38f, .42f, 1.6f, CBelly2}},
                {.266f, -13.f, .030f, .124f, 19.f, 10.f, 46.f, .15f, CPectoral},
                {.212f, -62.f, .017f, .088f, 26.f, 34.f, 16.f, .85f, CPelvic},
                {.817f, .168f, .190f, 23.f, 2.2f},
                0,
                .093f, .0245f, .0172f,
                .250f, -.014f,
                .086f, -.0095f, .27f, 42.f,
                .038f, .000f, .026f, .56f,
                .038f, 1.f, 1.f, .80f, .115f,
                {.tip = .009f,
                 .overhang = .011f,
                 .muscle = {.0042f, .150f, -.006f, .034f, .030f},
                 .cover = {.0030f, .205f, .018f, .034f, .034f},
                 .hollow = {-.0036f, .052f, .010f, .020f, .0085f},
                 .knob = {.0026f, .014f, .004f, .012f, .010f},
                 .joint = {-.0030f, .118f, -.040f, .020f, .012f},
                 .brow = .0030f,
                 .flat = .0016f,
                 .jaw = .0026f,
                 .chin = .0032f,
                 .gillOver = 9.f,
                 .gillUnder = 7.f,
                 .stands = .0044f,
                 .shoulder = .0046f,
                 .skin = .0215f,
                 .rays = .00042f,
                 .bone = .054f,
                 .slant = 0.f,
                 .step = .0011f,
                 .upperLip = .0052f,
                 .lowerLip = .0058f,
                 .sunk = .0026f,
                 .fold = .0016f,
                 .strap = {.020f, .0130f, .066f, .0095f, .0070f, -.0010f, .0018f, .0036f, .0064f, .0019f},
                 .plate = 0.f,
                 .rim = .050f,
                 .lids = 0.f,
                 .nostrils = {{{2.02f, .42f, .0014f}, {1.70f, .66f, .0019f}}},
                 .skull = 1.f}};
        static const Anatomy mackerel{
                {{0.f, .0110f, .0108f, .0098f}, {.03f, .0212f, .0236f, .0190f}, {.08f, .038f, .045f, .032f}, {.15f, .056f, .068f, .044f}, {.25f, .070f, .087f, .053f}, {.35f, .076f, .095f, .056f}, {.45f, .075f, .093f, .055f}, {.55f, .067f, .081f, .048f}, {.65f, .051f, .061f, .037f}, {.75f, .031f, .035f, .022f}, {.83f, .014f, .015f, .011f}, {.875f, .011f, .011f, .008f}, {.896f, .015f, .015f, .0026f}},
                .013f,
                {{.325f, .425f, .078f, 40.f, .92f, .10f, .12f, .90f, CBack1}, {.600f, .665f, .048f, 50.f, .80f, .15f, .30f, .70f, CBack2}},
                {{.615f, .680f, .046f, 50.f, .80f, .15f, .30f, .70f, CBelly1}},
                {.230f, 10.f, .018f, .092f, 15.f, 2.f, 30.f, .85f, CPectoral},
                {.292f, -68.f, .012f, .060f, 16.f, 18.f, 14.f, .8f, CPelvic},
                {.860f, .055f, .167f, 36.f, 1.25f},
                5,
                .092f, .0095f, .0176f,
                .222f, -.026f,
                .082f, .001f, .17f, 36.f,
                .036f, .002f, .000f, .5f,
                0.f, .42f, .66f, .35f, .098f,
                {.tip = .0020f,
                 .overhang = -.0022f,
                 .muscle = {.0014f, .145f, -.012f, .034f, .030f},
                 .cover = {.0016f, .180f, .000f, .036f, .036f},
                 .hollow = {-.0010f, .050f, .014f, .018f, .0060f},
                 .knob = {.0000f, .012f, .004f, .012f, .010f},
                 .joint = {-.0008f, .104f, -.034f, .016f, .008f},
                 .brow = .0012f,
                 .flat = .0004f,
                 .jaw = .0010f,
                 .chin = .0018f,
                 .gillOver = 5.f,
                 .gillUnder = 13.f,
                 .stands = .0028f,
                 .shoulder = .0032f,
                 .skin = .0040f,
                 .rays = .00005f,
                 .bone = .046f,
                 .slant = .40f,
                 .step = .0009f,
                 .upperLip = .0010f,
                 .lowerLip = .0013f,
                 .sunk = .0006f,
                 .fold = .0002f,
                 .strap = {.010f, .0016f, .045f, .0022f, .0030f, -.0008f, .0010f, .0018f, .0034f, .0004f},
                 .plate = .0012f,
                 .rim = .020f,
                 .lids = 1.f,
                 .nostrils = {{{3.55f, .22f, .0010f}, {2.35f, .62f, .0010f}}},
                 .skull = .3f}};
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

        Body(const Anatomy& anatomy, float condition)
            : a(anatomy), root(anatomy.stations.back().x),
              // The weight goes with the section; the head does not get any fatter.
              fat_(std::sqrt(std::clamp(condition, 0.5f, 1.8f))), slope_(slopes(anatomy)),
              head([&](float x) {
                  const Station s = section(x, false);
                  return std::array<float, 3>{s.up, s.down, s.half};
              },
                   {a.round, a.eyeX, a.eyeY, a.eye, a.gillX, a.gillY, a.mouth, a.mouthY, a.mouthFall}, a.head) {}

        // The texture's v at `round` of the way from the belly round to it, and back. Round the body it has a
        // margin, so that nothing of the fins' part shows along the line where it closes.
        [[nodiscard]] float over(float round) const { return kBody * (kMargin + (1.f - 2.f * kMargin) * round); }
        [[nodiscard]] float round(float v) const { return saturate((v / kBody - kMargin) / (1.f - 2.f * kMargin)); }

        // The texture's u at x, and x at u. The head has more of the texture than its length would give it.
        [[nodiscard]] float across(float x) const { return spread(x) / spread(root); }
        [[nodiscard]] float pace(float x) const { return spread(root) / (1.f + kMore * std::exp(-x / kOver)); }// of x, as u grows
        [[nodiscard]] float at(float u) const {

            float x = u * root;
            for (int i = 0; i < 5; ++i) x -= (spread(x) - u * spread(root)) / (1.f + kMore * std::exp(-x / kOver));
            return x;
        }

        // `rounded` towards the tip of the snout, as it is; or as if it were cut off there.
        [[nodiscard]] Station section(float x, bool rounded = true) const {

            x = std::clamp(x, 0.f, root);
            std::size_t i = 0;
            while (i + 2 < a.stations.size() && a.stations[i + 1].x < x) ++i;
            const float h = a.stations[i + 1].x - a.stations[i].x, t = (x - a.stations[i].x) / h;
            const float t2 = t * t, t3 = t2 * t;
            const auto at = [&](int k) {
                const auto& slope = slope_[static_cast<std::size_t>(k)];
                return (2.f * t3 - 3.f * t2 + 1.f) * value(a.stations[i], k) + (t3 - 2.f * t2 + t) * h * slope[i] +
                       (3.f * t2 - 2.f * t3) * value(a.stations[i + 1], k) + (t3 - t2) * h * slope[i + 1];
            };
            const float q = 1.f - std::min(x / a.round, 1.f);
            const float blunt = rounded ? std::sqrt(std::max(1.f - q * q, 0.f)) : 1.f;
            const float fat = mix(1.f, fat_, ramp(0.12f, 0.32f, x));
            return {x, at(0) * blunt * mix(1.f, fat, 0.5f), at(1) * blunt * fat, at(2) * blunt * fat};
        }

        static Vector3 point(const Station& s, float angle) {

            const float c = std::cos(angle), y = std::sin(angle);
            return {s.x, y * (y > 0.f ? s.up : s.down), c * s.half};
        }

        // The hind edge of the gill cover at height y.
        [[nodiscard]] float gill(float y) const { return head.gill(y); }
        // How far behind the edge of the bone that carries the gill cover a point is.
        [[nodiscard]] float beforeCover(const Vector3& p) const { return p.x - (gill(p.y) - 0.052f - 0.5f * std::max(p.y, 0.f)); }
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

        // Where the ring that would stand at x goes on this side of the body: those near the gill cover follow its edge.
        [[nodiscard]] float ring(float x, float angle) const {

            const float near = x < a.gillX ? ramp(0.35f * a.gillX, a.gillX, x) : ramp(a.gillX + 0.16f, a.gillX, x);
            if (near == 0.f) return x;
            float to = x;
            for (int i = 0; i < 3; ++i) to = x + near * std::max(gill(point(section(to), angle).y) - a.gillX, -0.075f);
            return to;
        }

        // A point of the skin and the way out of it. `rough` leaves the head's finer forms off, for coarse meshes.
        [[nodiscard]] Vector3 skin(float x, float angle, Vector3* normal, bool rough) const {

            using Detail = fish::Head::Detail;
            if (x < fish::Head::end) {
                const Vector3 p = head.skin(x, angle, rough ? Detail::Large : Detail::Form);
                if (normal) *normal = head.normal(p, rough ? 0.004f : 0.0018f, rough ? Detail::Large : Detail::Form);
                return p;
            }
            if (normal) {
                constexpr float e = 0.0012f, da = 0.03f;
                const Vector3 along = point(section(x + e), angle) - point(section(x - e), angle), round = point(section(x), angle + da) - point(section(x), angle - da);
                *normal = unit(cross(along, round), {-1.f, 0.f, 0.f});
            }
            return point(section(x), angle);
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

            constexpr float from = fish::Head::end;
            float v = head.volume();
            constexpr int n = 400;
            for (int i = 0; i < n; ++i) {
                const Station s = section(from + (root - from) * (static_cast<float>(i) + 0.5f) / n);
                v += 0.5f * PI * s.half * (s.up + s.down) * (root - from) / n;
            }
            return v;
        }

    private:
        static constexpr float kMore = 0.5f, kOver = 0.25f, kMargin = 0.008f;
        static float spread(float x) { return x + kMore * kOver * (1.f - std::exp(-x / kOver)); }

        [[nodiscard]] static float value(const Station& s, int k) { return k == 0 ? s.up : k == 1 ? s.down : s.half; }

        // How each of the three changes along x at the stations.
        static std::array<std::vector<float>, 3> slopes(const Anatomy& a) {

            std::array<std::vector<float>, 3> slope;
            const auto n = a.stations.size();
            for (int k = 0; k < 3; ++k) {
                std::vector<float> d(n - 1);
                for (std::size_t i = 0; i + 1 < n; ++i) d[i] = (value(a.stations[i + 1], k) - value(a.stations[i], k)) / (a.stations[i + 1].x - a.stations[i].x);
                auto& own = slope[static_cast<std::size_t>(k)];
                own.assign(n, 0.f);
                own.front() = d.front();
                own.back() = d.back();
                // the harmonic mean: no bumps between the stations
                for (std::size_t i = 1; i + 1 < n; ++i) own[i] = d[i - 1] * d[i] > 0.f ? 2.f * d[i - 1] * d[i] / (d[i - 1] + d[i]) : 0.f;
            }
            return slope;
        }

        float fat_;
        std::array<std::vector<float>, 3> slope_;

    public:
        fish::Head head;// made of the rest, so the last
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
            if (rough) eyes(std::max(around / 10, 1), std::max(around / 2, 6));
            // the maps hold the head's finer forms, whatever the near meshes leave out of them
            thin((rough ? 0.06f : body.a.off) / static_cast<float>(std::max(rings, 44)));
            if (rough) return;
            // what is too small to be thinned as roughly as the rest
            eyes(5, around > 72 ? 26 : 16);
            if (body.a.barbel > 0.f) barbel();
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
        std::size_t tip_ = 0;// so much of the index, its beginning, is the tip of the snout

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

            // With the mouth shut the edges of both lips, the palate and the floor all lie on one line, and nothing says which two
            // belong together. Open by a hair, each lip's has only its own lining's on it, and the two are thinned alike.
            const auto g = geometry(0.002f, true, true);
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

            const std::vector<unsigned int> tip(index_.begin(), index_.begin() + static_cast<std::ptrdiff_t>(tip_));
            g->setIndex(std::vector<unsigned int>(index_.begin() + static_cast<std::ptrdiff_t>(tip_), index_.end()));
            index_ = thinnedIndex(*g, off * length_, true);
            index_.insert(index_.begin(), tip.begin(), tip.end());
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
            std::vector<float> stations;
            // closer together over the head
            for (int i = 0; i <= rings; ++i) stations.push_back(body_.root * std::pow(static_cast<float>(i) / static_cast<float>(rings), 1.6f));
            // The lines of the texture run together in the tip of the snout. Rings lie close round it, all of which stay: long
            // triangles from one to the next but one would draw the texture out of shape.
            const std::vector<float> near = rough_ ? std::vector{0.0025f, 0.0080f} : std::vector{0.0022f, 0.0060f, 0.0115f};
            std::erase_if(stations, [&](float x) { return x > 0.f && x < 1.25f * near.back(); });
            stations.insert(stations.begin() + 1, near.begin(), near.end());
            tip_ = 3 * static_cast<std::size_t>(around) * (2 * near.size() - 1);
            if (!rough_) {// down the edge of the gill cover
                const std::array<float, 4> edge{body_.a.gillX - 0.0030f, body_.a.gillX - 0.0007f, body_.a.gillX + 0.0010f, body_.a.gillX + 0.0034f};
                std::erase_if(stations, [&](float x) { return x > edge.front() - 0.0016f && x < edge.back() + 0.0016f; });
                stations.insert(stations.end(), edge.begin(), edge.end());
                std::ranges::sort(stations);
            }
            rings = static_cast<int>(stations.size()) - 1;
            for (int i = 0; i <= rings; ++i) {
                const float x0 = stations[static_cast<std::size_t>(i)];
                for (int j = 0; j <= around; ++j) {
                    const float v = static_cast<float>(j) / static_cast<float>(around);
                    Vector3 n;
                    // the last is the first: the seam has to close to the bit
                    const float angle = -0.5f * PI + 2.f * PI * (j == around ? 0.f : v), x = rough_ ? x0 : body_.ring(x0, angle);
                    const Vector3 p = body_.skin(x, angle, &n, rough_);
                    vertex(p, n, body_.across(x), body_.over(v));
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

        // Parts the skin along the mouth and lines what is behind it, so that the body stays closed whether the mouth is open
        // or not.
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
                    vertex(p, n, u, v, p.x < a.mouth ? 1 : -1);// in the corner both lips stay together
                }
                return it->second;
            };

            std::vector<std::pair<unsigned int, unsigned int>> lips;// the upper one's skin has them in this order, the lower's in the other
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
                        index_.insert(index_.end(), {c[0], p + own, q + own});
                        // What is left has four corners. It is cut the way that leaves no needle, which can turn over as the mouth opens.
                        const std::array left{p + other, c[1], c[2], q + other};
                        const auto narrow = [&](std::size_t i) {// the smaller of the two, cut from there to the one across
                            const auto size = [&](std::size_t j) { return cross(place_[left[(j + 1) % 4]] - place_[left[j]], place_[left[(j + 2) % 4]] - place_[left[j]]).length(); };
                            return std::min(size(i), size((i + 2) % 4));
                        };
                        if (narrow(0) >= narrow(1)) index_.insert(index_.end(), {left[0], left[1], left[2], left[0], left[2], left[3]});
                        else
                            index_.insert(index_.end(), {left[0], left[1], left[3], left[1], left[2], left[3]});
                        lips.emplace_back(count == 1 ? p : q, count == 1 ? q : p);
                        continue;
                    }
                }
                index_.insert(index_.end(), {c[0], c[1], c[2]});
            }
            // The skin behind the corner gets the point where the lips end too.
            skin.swap(index_);
            index_.clear();
            for (std::size_t t = 0; t < skin.size(); t += 3) {
                std::vector<std::array<unsigned int, 3>> left{{skin[t], skin[t + 1], skin[t + 2]}};
                while (!left.empty()) {
                    const auto c = left.back();
                    left.pop_back();
                    std::size_t e = 0;
                    auto cut = edges.end();
                    for (; e < 3 && cut == edges.end(); ++e) cut = edges.find(std::minmax(c[e], c[(e + 1) % 3]));
                    if (cut == edges.end()) {
                        index_.insert(index_.end(), c.begin(), c.end());
                        continue;
                    }
                    const auto i = c[e - 1], j = c[e % 3], k = c[(e + 1) % 3], middle = cut->second;
                    left.push_back({i, middle, k});
                    left.push_back({middle, j, k});
                }
            }

            inside(lips, deep);
        }

        // A palate and a floor that run from each lip back to one point in the gullet, with teeth and a tongue.
        void inside(const std::vector<std::pair<unsigned int, unsigned int>>& lips, int deep) {

            const Anatomy& a = body_.a;
            deep = rough_ ? deep : std::max(deep, 9);
            const auto line = [&](float x) { return a.mouthY - a.mouthFall * x; };
            const float gullet = 1.62f * a.mouth;
            const Vector3 end(gullet, line(gullet) - 0.004f, 0.f);
            // how far the palate or the floor has gone from the line of the mouth, d of the way back
            const auto hollow = [&](const Vector3& from, float d, float x, float z, int jaw) {
                const float wide = std::sqrt(saturate(1.f - from.x / a.mouth));// none at the corner
                const Station s = body_.section(x);
                const float middle = 1.f - std::min(z * z / std::max(s.half * s.half, 1e-8f), 1.f);
                const float arched = ramp(0.03f, 0.42f, d) * std::sqrt(1.f - ramp(0.55f, 1.f, d));
                return (jaw < 0 ? 0.40f * s.up : 0.42f * s.down) * arched * wide * std::sqrt(middle);
            };
            std::map<unsigned int, unsigned int> columns;
            const auto column = [&](unsigned int lip, bool floor) {
                const auto [it, isNew] = columns.try_emplace(lip, 0u);
                if (isNew) {
                    const int jaw = jaw_[lip];
                    const Vector3 from = place_[lip];
                    const float level = from.x < a.mouth ? 1.f : 0.f;// in the corner, where the two meet, it faces neither up nor down
                    for (int k = 0; k <= deep; ++k) {
                        const float d = std::pow(static_cast<float>(k) / static_cast<float>(deep), 1.3f);
                        Vector3 p = mix(from, end, d);
                        p.z = from.z * std::sqrt(1.f - d) * (1.f - 0.14f * ramp(0.f, 0.12f, d));
                        p.y -= static_cast<float>(jaw) * hollow(from, d, p.x, p.z, jaw);
                        const Vector3 n = unit({-0.30f, level * static_cast<float>(jaw), -0.9f * p.z / std::max(body_.section(p.x).half, 1e-3f)}, {0.f, static_cast<float>(jaw), 0.f});
                        const auto uv = inCell(CMouth, (floor ? 0.75f : 0.25f) + 0.18f * std::clamp(from.z / 0.05f, -1.f, 1.f), d);
                        const auto i = vertex(p, n, uv.x, uv.y, jaw);
                        if (k == 0) it->second = i;
                    }
                }
                return it->second;
            };
            for (const auto& [p, q] : lips) {
                for (const unsigned int jaw : {0u, 1u}) {
                    const auto c0 = column(p + jaw, jaw == 1), c1 = column(q + jaw, jaw == 1);
                    for (int k = 0; k < deep; ++k) {
                        const auto i = static_cast<unsigned int>(k);
                        const auto add = [&](unsigned int a, unsigned int b, unsigned int c) {
                            if (jaw_[p + jaw] == jaw_[q + jaw]) return triangle(a, b, c);
                            // Beside the corner one has no area until the mouth opens. It is turned by the skin it hangs on.
                            if (jaw == 0) std::swap(a, b);
                            index_.insert(index_.end(), {a, b, c});
                        };
                        add(c0 + i, c1 + i, c0 + i + 1);
                        if (k + 1 < deep) add(c1 + i, c1 + i + 1, c0 + i + 1);// they all end in one point
                    }
                }
            }
            if (rough_) return;

            // The teeth, small and close, in a band behind either lip.
            std::vector<Vector3> edge;
            for (const auto& [p, q] : lips) edge.push_back(place_[p]), edge.push_back(place_[q]);
            std::ranges::sort(edge, {}, [](const Vector3& p) { return std::atan2(p.z, 0.05f - p.x); });
            const Vector3 middle(0.75f * a.mouth, line(0.75f * a.mouth), 0.f);
            math::Rng rng(5);
            for (const int jaw : {-1, 1}) {
                const float down = static_cast<float>(-jaw);// its way out of the gum: a lower tooth stands, an upper one hangs
                float gone = 0.f, next = 0.f;
                for (std::size_t i = 1; i < edge.size(); ++i) {
                    const float step = (edge[i] - edge[i - 1]).length();
                    for (; next < gone + step; next += 0.0027f) {
                        const Vector3 at = mix(edge[i - 1], edge[i], (next - gone) / step), in = unit(middle - at, {1.f, 0.f, 0.f});
                        if (at.x > 0.80f * a.mouth) continue;
                        const float set = rng.nextFloat(0.0040f, 0.0066f) * a.tongue, l = rng.nextFloat(0.0020f, 0.0034f) * a.teeth * mix(1.f, 0.55f, at.x / a.mouth);
                        const Vector3 foot = at + in * set + Vector3(0.f, down * 0.0008f, 0.f), tip = foot + Vector3(0.f, -down * l, 0.f) + in * (0.35f * l);
                        tooth(foot, tip, 0.0007f * a.teeth, jaw);
                    }
                    gone += step;
                }
            }

            // The tongue lies free on the floor, blunt in front.
            constexpr int long_ = 8, round = 10;
            const auto first = static_cast<unsigned int>(place_.size());
            const Vector3 at(0.66f * a.mouth, line(0.66f * a.mouth) - 0.0155f * a.tongue, 0.f), half(0.026f * a.tongue, 0.0060f * a.tongue, 0.0135f * a.tongue);
            for (int i = 0; i <= long_; ++i) {
                for (int j = 0; j <= round; ++j) {
                    const float t = PI * static_cast<float>(i) / long_, r = 2.f * PI * static_cast<float>(j % round) / round;
                    const float thin = std::pow(saturate(std::sin(t)), 0.75f);
                    const Vector3 d(-std::cos(t), thin * std::sin(r), thin * std::cos(r));
                    const Vector3 n = unit({d.x / half.x, d.y / half.y, d.z / half.z}, {0.f, 1.f, 0.f});
                    const auto uv = inCell(CMouth, 0.75f + 0.10f * d.z, 0.20f + 0.08f * d.x);
                    vertex(at + Vector3(d.x * half.x, d.y * half.y - a.mouthFall * d.x * half.x, d.z * half.z), n, uv.x, uv.y, 1);
                }
            }
            grid(first, long_, round);
        }

        void tooth(const Vector3& foot, const Vector3& tip, float thick, int jaw) {

            const Vector3 way = unit(tip - foot, {0.f, 1.f, 0.f}), e1 = unit(cross(way, {1.f, 0.f, 0.f}), {0.f, 0.f, 1.f}), e2 = cross(way, e1);
            std::array<unsigned int, 4> ring{};
            for (std::size_t j = 0; j < 3; ++j) {
                const float r = 2.f * PI * static_cast<float>(j) / 3.f;
                const Vector3 d = e1 * std::cos(r) + e2 * std::sin(r);
                const auto uv = inCell(CMouth, 0.486f + 0.014f * static_cast<float>(j), j == 1 ? 0.3f : 0.2f);
                ring[j] = vertex(foot + d * thick, d, uv.x, uv.y, jaw);
            }
            const auto uv = inCell(CMouth, 0.5f, 0.6f);
            const auto top = vertex(tip, way, uv.x, uv.y, jaw);
            for (std::size_t j = 0; j < 3; ++j) triangle(ring[j], ring[(j + 1) % 3], top);
        }

        // A fin of a surface f(across the rays, out along them), given thickness: thin, and thinner towards its edge. It has
        // so much of its cell's width.
        void fin(const std::function<Vector3(float, float)>& f, int cell, int out, int across, float thick, float part = 1.f) {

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
                        const auto uv = inCell(cell, part * u, w);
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
            const auto standing = [&](const Fin& d, float side, int o, int c, float part = 1.f) {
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
                    d.cell, o, c, 0.0050f, part);
            };
            for (const auto& d : body_.a.back) standing(d, 1.f, out, across);
            for (const auto& d : body_.a.belly) standing(d, -1.f, out, across);
            for (int i = 0; i < body_.a.finlets; ++i) {
                const float x = mix(0.690f, 0.835f, static_cast<float>(i) / static_cast<float>(body_.a.finlets - 1));
                const Fin d{x, x + 0.014f, 0.022f, 62.f, 1.f, .1f, .35f, 1.f, CBack3};// what has finlets has no third fin
                standing(d, 1.f, 1, 2, 0.18f);
                standing(d, -1.f, 1, 2, 0.18f);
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

            // A ball that looks out through the hole in the skin, only its front.
            const Vector3 p = body_.head.eye(), n = body_.head.gaze();
            const float wide = 1.30f * body_.a.eye, ball = 1.80f * body_.a.eye;
            const Vector3 e1 = unit(Vector3(1.f, 0.f, 0.f) - n * n.x, {1.f, 0.f, 0.f}), e2 = cross(n, e1) * (cross(n, e1).y < 0.f ? -1.f : 1.f);
            for (const float side : {1.f, -1.f}) {
                const auto first = static_cast<unsigned int>(place_.size());
                for (int i = 0; i <= rings; ++i) {
                    for (int j = 0; j <= around; ++j) {
                        const float q = static_cast<float>(i) / static_cast<float>(rings), r = 2.f * PI * static_cast<float>(j == around ? 0 : j) / static_cast<float>(around);
                        const Vector3 d = e1 * std::cos(r) + e2 * std::sin(r);
                        const float up = std::sqrt(ball * ball - wide * wide * q * q) - ball;
                        const Vector3 c = p + d * (wide * q) + n * (0.23f * body_.a.eye + up), m = unit(d * (wide * q) + n * (ball + up), n);
                        const auto uv = inCell(CEye, 0.5f + 0.48f * q * std::cos(r), 0.5f + 0.48f * q * std::sin(r));
                        vertex({c.x, c.y, side * c.z}, {m.x, m.y, side * m.z}, uv.x, uv.y);
                    }
                }
                grid(first, rings, around);
            }
        }

        void barbel() {

            const float l = body_.a.barbel;
            // under the chin, just behind the lower lip
            float u = 0.06f;
            while (u > 0.001f && body_.head.skin(u, -0.5f * PI, fish::Head::Detail::Form).x > 0.034f) u -= 0.001f;
            const Vector3 root = body_.head.skin(u, -0.5f * PI, fish::Head::Detail::Form);
            constexpr float deep = 0.0055f, flare = 1.1f;// it grows out of the chin, not from a point on it
            constexpr int rings = 7, around = 6;
            const auto spine = [&](float t) { return Vector3(root.x + l * (0.10f * t + 0.45f * t * t), root.y + deep - l * (0.95f * t - 0.18f * t * t), pose_.sway[12] * l * t * t); };
            const auto first = static_cast<unsigned int>(place_.size());
            for (int i = 0; i <= rings; ++i) {
                const float t = static_cast<float>(i) / rings;
                const Vector3 way = unit(spine(t + 0.02f) - spine(t - 0.02f), {0.f, -1.f, 0.f}), e2 = unit(cross(way, {0.f, 0.f, 1.f}), {1.f, 0.f, 0.f}), e1 = cross(e2, way);
                for (int j = 0; j <= around; ++j) {
                    const float a = 2.f * PI * static_cast<float>(j == around ? 0 : j) / around;
                    const Vector3 d = e1 * std::cos(a) + e2 * std::sin(a);
                    const float side = static_cast<float>(j) / static_cast<float>(around);
                    const Vector2 uv(body_.across(0.13f + 0.03f * t), body_.over(0.150f + 0.025f * side));
                    vertex(spine(t) + d * (0.0021f * (1.f - 0.85f * t) * (1.f + flare * std::exp(-t / 0.12f))), d, uv.x, uv.y);
                }
            }
            grid(first, rings, around);
        }
    };

    // ----------------------------------------------------------------- paint

    struct Texel {
        Vector3 colour;
        float rough = 0.4f, metal = 0.f;
        float open = 1.f;// to the light from all round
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

    // The colours of the head's parts, and how far each goes over what is there.
    struct Face {
        Vector3 upperLip, lowerLip;
        float upperBy, lowerBy, wrinkled;
        Vector3 jawbone;
        float jawboneBy;
        Vector3 plate;    // between the mouth and the eye
        Vector3 skin;     // the gill cover's edge
        Vector3 tip;      // of the snout and the jaw
        float tipBy, blood;
        Vector3 under, over;// round the eye
        Vector3 irisDark, irisLight, irisRim, ring, edge;
        float pupil, shine;
        Vector3 gum, flesh, palate;
    };
    const Face& faceOf(FishSpecies species) {

        static const Face saithe{
                rgb(52, 54, 54), rgb(112, 104, 98), 0.72f, 0.70f, 0.25f,
                rgb(96, 98, 94), 0.40f,
                {}, rgb(188, 191, 184), rgb(44, 46, 48), 0.55f, 0.07f,
                rgb(92, 98, 98), rgb(32, 38, 42),
                rgb(52, 64, 74), rgb(118, 130, 134), rgb(34, 44, 54), rgb(196, 186, 146), rgb(38, 46, 54), 0.54f, 0.45f,
                rgb(142, 132, 128), rgb(150, 130, 124), rgb(172, 156, 150)};
        static const Face cod{
                rgb(196, 176, 160), rgb(216, 202, 192), 0.58f, 0.80f, 1.f,
                rgb(178, 168, 138), 0.30f,
                {}, rgb(218, 219, 212), {}, 0.f, 0.20f,
                rgb(112, 104, 80), rgb(58, 54, 42),
                rgb(92, 82, 58), rgb(164, 150, 112), rgb(74, 70, 54), rgb(206, 190, 142), rgb(84, 80, 64), 0.53f, 0.40f,
                rgb(214, 190, 178), rgb(218, 176, 164), rgb(226, 202, 192)};
        static const Face mackerel{
                rgb(38, 42, 48), rgb(158, 164, 166), 0.85f, 0.55f, 0.f,
                rgb(52, 54, 60), 0.75f,
                rgb(196, 206, 206), rgb(214, 218, 216), rgb(24, 32, 38), 0.85f, 0.03f,
                rgb(74, 72, 74), rgb(30, 38, 42),
                rgb(128, 140, 136), rgb(206, 212, 200), rgb(70, 96, 96), rgb(226, 226, 210), rgb(44, 60, 62), 0.50f, 0.60f,
                rgb(104, 104, 108), rgb(158, 142, 140), rgb(176, 166, 164)};
        return species == FishSpecies::Cod ? cod : species == FishSpecies::Mackerel ? mackerel : saithe;
    }

    // `up` is how far round the body: 0 the middle of the belly, 1 the back; v the same on the texture.
    Texel paintBody(FishSpecies species, const Body& body, const Station& s, const Vector3& p, float up, float v, const Tint& tint) {

        Texel t;
        const Anatomy& a = body.a;
        const float n = noises(p, 9.f, tint.offset), fine = noises(p, 70.f, tint.offset + 31.f), grain = noise(p, 260.f, tint.offset);
        // height over the middle as a part of the body's, -1 the belly .. 1 the back
        const float least = p.x < fish::Head::end ? 0.022f : 1e-4f;// the snout is blunt, and does not go from back to belly in a hair's breadth
        const float level = p.y > 0.f ? p.y / std::max(s.up, least) : p.y / std::max(s.down, least);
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
                // and further down over the snout
                const float dark = ramp(-0.030f, 0.030f, fromLine + 0.010f * n + (1.f - trunk) * mix(0.012f, 0.040f, ramp(0.095f, 0.010f, p.x)) * ramp(-0.012f, 0.012f, p.y));
                t.colour = mix(mix(belly, low, ramp(-0.85f, -0.45f, level + 0.08f * n)), flank, ramp(-0.62f, 0.05f, level + 0.10f * n));
                t.colour = mix(t.colour, back, mix(0.88f, 0.97f, tint.dark) * dark);
                const float smudge = ramp(0.06f, 0.42f, noises(p, 30.f, tint.offset + 43.f)) * (1.f - trunk) * ramp(-0.050f, -0.015f, p.y) * ramp(0.05f, 0.10f, p.x);
                t.colour = mix(t.colour, back * 1.5f, 0.42f * smudge);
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
                // the back's dark ends over the eye, unevenly
                const float up = (1.f - trunk) * (0.30f - 0.26f * ramp(0.085f, 0.02f, p.x) - 0.10f * ramp(0.13f, 0.20f, p.x));
                const float back = ramp(0.10f, 0.34f, level + 0.05f * n - up - 0.10f * fine * (1.f - trunk)), belly = ramp(-0.30f, -0.80f, level + 0.06f * n);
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
                t.colour = mix(t.colour, rgb(26, 48, 54), 0.9f * ramp(0.235f, 0.18f, p.x) * back);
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
            // pores in a row under the eye and along the jaw, on its sides
            const float row = std::min(std::abs(p.y - (a.eyeY - 1.9f * a.eye + 0.30f * (p.x - a.eyeX))), std::abs(p.y - (body.corner() - 0.024f)));
            const float pore = (species == FishSpecies::Mackerel ? 0.4f : 1.f) * ramp(0.35f, 0.60f, std::abs(p.z) / std::max(s.half, 1e-3f)) * bell(row / 0.0016f) * ramp(0.80f, 0.97f, std::cos(2.f * PI * (58.f * p.x + 0.9f * n))) * ramp(a.mouth * 0.4f, a.mouth * 0.7f, p.x) * ramp(a.gillX - 0.06f, a.gillX - 0.08f, p.x);
            t.height += -0.0004f * pore;
            t.colour = t.colour * (1.f - 0.22f * pore);
            // lines that fan out over the gill cover
            const float fx = p.x - (a.eyeX + 3.0f * a.eye), fy = p.y - (a.eyeY + 0.3f * a.eye);
            t.height += (species == FishSpecies::Mackerel ? 0.00005f : 0.00013f) * std::sin(34.f * std::atan2(fy, fx) + 3.f * n) * ramp(0.02f, 0.05f, std::hypot(fx, fy)) * ramp(-0.004f, 0.006f, body.beforeCover(p)) * head;
        }

        // The forms of the head are there already; what is left are their colours.
        if (p.x < fish::Head::end) {
            const Face& f = faceOf(species);
            const auto m = body.head.marks(p);
            t.colour = mix(t.colour, rgb(168, 124, 108), f.blood * ramp(0.085f, 0.020f, p.x) * ramp(0.022f, 0.002f, p.y) * (0.8f + 0.8f * n) * (1.f - m.lip));// shows through the snout
            const float eyeHeight = ramp(-0.4f * a.eye, 0.8f * a.eye, p.y - a.eyeY);
            t.colour = mix(t.colour, f.plate * (1.f + 0.06f * fine), 0.75f * m.plate);
            t.metal = mix(t.metal, 0.62f, m.plate);
            t.rough = mix(t.rough, 0.32f, 0.8f * m.plate);
            t.colour = mix(t.colour, f.jawbone, f.jawboneBy * m.jawbone * (1.f - m.plate) * (1.f + n));
            const float lower = ramp(0.0008f, -0.0008f, p.y - (a.mouthY - a.mouthFall * p.x)), lip = m.lip * (1.f - m.plate);
            t.colour = mix(t.colour, mix(f.upperLip, f.lowerLip, lower) * (1.f + 0.12f * fine + 0.10f * n), mix(f.upperBy, f.lowerBy, lower) * lip);
            t.colour = mix(t.colour, f.tip, f.tipBy * ramp(0.020f, 0.007f, p.x) * ramp(-0.0095f, -0.0030f, p.y - a.mouthY));
            t.colour = mix(t.colour, f.skin, 0.80f * m.membrane);
            t.colour = mix(t.colour, mix(f.under, f.over, eyeHeight), 0.72f * std::max(m.socket, m.lid));
            t.rough = mix(t.rough, 0.18f, 0.85f * m.lid * (1.f - m.socket)) + 0.14f * m.socket;
            t.colour = t.colour * (1.f - 0.80f * m.nostril) * (1.f - 0.55f * m.seam);
            t.metal = std::max(t.metal * (1.f - lip) * (1.f - m.socket) * (1.f - m.lid), 0.16f * m.membrane);
            t.height += f.wrinkled * 0.00012f * m.lip * (noise(p, 210.f, tint.offset + 101.f) + 0.6f * std::sin(2.f * PI * (150.f * p.x + 1.5f * fine)));
            t.height += 0.00010f * noises(p, 150.f, tint.offset + 105.f) * head * (1.f - m.lip) * (1.f - m.lid) * (1.f - 0.6f * m.plate);
            t.rough += -0.07f * lip;
        }
        // Wet, but not evenly: slime lies thick here and thin there.
        t.rough += -0.05f + 0.15f * noises(p, 15.f, tint.offset + 81.f) + 0.07f * noise(p, 52.f, tint.offset + 83.f) + 0.7f * k.shade * (scale.b - 0.5f) * behind;
        t.rough = std::clamp(t.rough, 0.12f, 0.75f);
        return t;
    }

    // u across the rays, w out along them.
    Texel paintFin(FishSpecies species, const Body& body, int cell, float u, float w, const Tint& tint) {

        Texel t;
        if (cell == CEye) {
            const float x = (u - 0.5f) / 0.48f, y = (w - 0.5f) / 0.48f;
            const float r = 1.16f * std::hypot(x, y);// it goes on under the skin
            const Face& f = faceOf(species);
            const float turn = std::atan2(y, x), mottle = noises({2.2f * x, 2.2f * y, 0.f}, 1.7f, tint.offset + 90.f);
            const float fibre = noises({3.5f * std::cos(turn), 3.5f * std::sin(turn), 0.9f * r}, 2.2f, tint.offset + 95.f), leaf = saturate(0.5f + 0.55f * mottle + 0.35f * fibre);
            // the pupil is a little drawn out forward, where the lens leaves a gap
            const float pupil = f.pupil + 0.030f * std::cos(turn - PI) + 0.010f * mottle;
            // darker outward and over the pupil, and clouded where the skin begins
            Vector3 iris = mix(f.irisDark, f.irisLight, leaf);
            iris = mix(iris, f.irisRim, 0.72f * ramp(0.62f, 0.88f, r) + 0.35f * ramp(0.10f, 0.8f, y) * ramp(0.5f, 0.7f, r));
            t.colour = mix(rgb(5, 7, 10), iris, ramp(pupil - 0.012f, pupil + 0.020f, r));
            t.colour = mix(t.colour, f.ring, 0.80f * bell((r - pupil - 0.042f) / 0.024f));
            t.colour = mix(t.colour, f.edge, ramp(0.80f, 0.93f, r));
            t.colour = t.colour * (1.f - 0.55f * ramp(0.84f, 0.95f, r));
            t.rough = 0.07f;
            t.metal = f.shine * ramp(pupil, pupil + 0.05f, r) * ramp(0.95f, 0.70f, r);
            return t;
        }
        if (cell == CMouth) {
            const Face& f = faceOf(species);
            const float mottle = noises({6.f * u, 4.f * w, 0.f}, 3.f, tint.offset + 70.f), vein = noises({14.f * u, 5.f * w, 2.f}, 4.f, tint.offset + 75.f);
            if (std::abs(u - 0.5f) < 0.026f) {// the teeth
                t.colour = rgb(236, 230, 214);
                t.rough = 0.28f;
                return t;
            }
            const float side = 5.5f * std::abs(u - (u < 0.5f ? 0.25f : 0.75f));// 0 in the middle, 1 at the corner of the mouth
            t.colour = mix(f.gum, f.flesh, ramp(0.03f, 0.10f, w));
            t.colour = mix(t.colour, f.palate, 0.5f * ramp(0.12f, 0.30f, w)) * (1.f + 0.10f * mottle + 0.06f * vein);
            // folds along the palate and the floor
            const float fold = std::cos(2.f * PI * (17.f * u + 0.5f * mottle)) * ramp(0.10f, 0.22f, w) * ramp(0.60f, 0.45f, w);
            t.colour = t.colour * (1.f + 0.07f * fold);
            t.height = 0.0004f * fold + 0.0002f * vein;
            // the arches of the gills, pale over dark red, one behind the other on either side
            const float back = w + 0.10f * side * side, arch = std::pow(0.5f + 0.5f * std::cos(2.f * PI * back / 0.105f), 1.6f);
            const float gills = ramp(0.40f, 0.50f, back + 0.02f * mottle) * ramp(0.10f, 0.32f, side);
            t.colour = mix(t.colour, mix(rgb(104, 22, 24), rgb(214, 160, 150), arch), gills);
            t.height += 0.0012f * gills * arch;
            t.colour = mix(t.colour, rgb(120, 52, 48), 0.8f * ramp(0.42f, 0.62f, w) * (1.f - gills));
            // little light gets in here
            t.colour = t.colour * mix(1.f, 0.10f, ramp(0.30f, 1.00f, w));
            t.open = mix(1.f, 0.30f, ramp(0.02f, 0.60f, w));
            t.rough = mix(0.30f, 0.65f, std::max(ramp(0.3f, 0.8f, w), ramp(0.14f, 0.06f, w))) + 0.06f * mottle;// the gums do not glare
            return t;
        }
        const Vector3 at(u, 0.7f * w, 0.37f * static_cast<float>(cell));
        const float n = noises(at, 5.f, tint.offset + 50.f), fine = noises(at, 34.f, tint.offset + 60.f);
        const float rays = cell == CTail ? 26.f : cell == CPectoral ? 14.f : cell == CPelvic ? 6.f : 22.f;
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

    // Which cell a place on the texture is in, and where in it.
    int cellAt(float u, float v, float& cu, float& cw) {

        const float cx = u / kCellW, cy = (v - kBody) / kCellH;
        const int i = std::clamp(static_cast<int>(cx), 0, 4), j = std::clamp(static_cast<int>(cy), 0, 1);
        cu = saturate((cx - static_cast<float>(i) - 0.03f) / 0.94f);
        cw = saturate((cy - static_cast<float>(j) - 0.03f) / 0.94f);
        return j * 5 + i;
    }

    // What the finest mesh, with the mouth shut, leaves out of the sculpture is in the maps.
    Maps bake(const FishParams& params, const Body& body, const Tint& tint, const BufferGeometry& mesh, float length) {

        const Bake atlas(mesh, std::clamp(params.textureSize, 32, 4096));
        const auto& texels = atlas.texels();
        const auto n = texels.size(), S = static_cast<std::size_t>(atlas.size());
        const auto at = [&](std::size_t i) { return (static_cast<float>(i) + 0.5f) / static_cast<float>(S); };
        const auto each = [&](std::size_t count, const auto& fn) {
            constexpr std::size_t block = 1024;
            ThreadPool::shared().parallelFor(0, static_cast<int>((count + block - 1) / block), [&](int b) {
                for (std::size_t i = static_cast<std::size_t>(b) * block; i < std::min((static_cast<std::size_t>(b) + 1) * block, count); ++i) fn(i);
            });
        };
        using Head = fish::Head;
        const Head& head = body.head;

        // where each texel of the skin is, in lengths of the fish, and which way it faces
        auto places = atlas.positions(), facing = atlas.normals();
        std::vector<Vector3> skin(n), out(n);
        const float step = 0.6f * atlas.texelSize() / length;
        each(n, [&](std::size_t i) {
            const float v = at(texels[i] / S);
            if (v >= kBody) return;
            const float x = body.at(at(texels[i] % S)), angle = -0.5f * PI + 2.f * PI * body.round(v);
            if (x < Head::end) skin[i] = head.skin(x, angle);
            else skin[i] = body.skin(x, angle, &out[i], false);
            places[i] = Vector3(skin[i].z, skin[i].y, 0.5f - skin[i].x) * length;
            facing[i] = {out[i].z, out[i].y, -out[i].x};
        });

        // how open it lies
        std::vector<unsigned int> on;
        for (std::size_t i = 0; i < n; ++i) {
            if (at(texels[i] / S) < kBody && skin[i].x < Head::end) on.push_back(static_cast<unsigned int>(i));
        }
        std::vector<Vector3> points(on.size()), normals(on.size());
        each(on.size(), [&](std::size_t i) { points[i] = skin[on[i]], normals[i] = head.normal(points[i], step); });
        const auto solid = sdf::inBatches([&](const Vector3& p) { return head.distance(p); });
        const auto wide = sdf::occlusion(solid, points, normals, 0.014f), narrow = sdf::occlusion(solid, points, normals, 0.0035f);
        std::vector<float> open(n, 1.f), hidden(n, 0.f);
        each(on.size(), [&](std::size_t i) {
            const auto k = on[i];
            hidden[k] = 1.f - saturate(1.3f * narrow[i]);
            open[k] = mix(0.25f, 1.f, saturate(wide[i] * 1.15f)) * mix(0.10f, 1.f, saturate(narrow[i] * 1.2f));
            // what lies between the lips comes to light when they part
            const float lips = head.marks(points[i]).lip;
            open[k] = mix(open[k], std::max(open[k], 0.55f), lips);
            // the walls of a groove do not shine as its rim does
            const float flat = 0.85f * hidden[k];
            Vector3& n = out[k] = normals[i];
            if (flat > 0.f) n = unit(mix(n, head.normal(points[i], 0.0030f, Head::Detail::Form), flat), n);
            facing[k] = {n.z, n.y, -n.x};
        });

        std::vector<unsigned char> colour(3 * n), surface(3 * n);
        std::vector<float> sculpted(n), drawn(S * S);
        each(n, [&](std::size_t i) {
            const float u = at(texels[i] % S), v = at(texels[i] / S);
            Texel t;
            if (v < kBody) {
                const float round = body.round(v);
                t = paintBody(params.species, body, body.section(skin[i].x), skin[i], 1.f - std::abs(2.f * round - 1.f), round, tint);
                t.colour = t.colour * mix(0.45f, 1.f, open[i]);
                t.open = open[i];
                t.rough = mix(t.rough, 0.75f, hidden[i]);
                t.metal *= 1.f - hidden[i];
            } else {
                float cu, cw;
                const int cell = cellAt(u, v, cu, cw);
                t = paintFin(params.species, body, cell, cu, cw, tint);
            }
            const float behind = v < kBody ? ramp(Head::end - 0.03f, Head::end, skin[i].x) : 1.f;
            sculpted[i] = t.height * (1.f - behind) * length;
            drawn[texels[i]] = t.height * behind;
            const auto byte = [](float f) { return static_cast<unsigned char>(std::lround(255.f * saturate(f))); };
            colour[3 * i] = byte(t.colour.x), colour[3 * i + 1] = byte(t.colour.y), colour[3 * i + 2] = byte(t.colour.z);
            surface[3 * i] = byte(t.open), surface[3 * i + 1] = byte(t.rough), surface[3 * i + 2] = byte(t.metal);
        });

        // The scales and the rays, on top of the shape. GLRenderer scales the slopes along both sides of the texture by the
        // finer of the two, and where that is stretched, as at the tail, they would all but disappear along the fish. So
        // they are steeper there by as much.
        const auto shape = atlas.normalMap(atlas.relief(sculpted, places, facing));
        const auto& is = shape->image().data<unsigned char>();
        std::vector<char> there(S * S, 0);
        for (const auto texel : texels) there[texel] = 1;
        std::vector<float> finest(S);
        for (std::size_t x = 0; x < S; ++x) {
            const float along = body.at(at(x));
            finest[x] = std::min(body.pace(along), std::max(body.girth(body.section(along)), 0.01f) / kBody);
        }
        std::vector<float> normal(3 * n);
        each(n, [&](std::size_t i) {
            const std::size_t k = texels[i], x = k % S, y = k / S;
            const bool onSkin = at(y) < kBody;
            const auto slope = [&](std::size_t before, std::size_t after) {
                const auto same = [&](std::size_t o) { return there[o] && (at(o / S) < kBody) == onSkin ? o : k; };
                before = same(before), after = same(after);
                const float texelsApart = static_cast<float>((before != k) + (after != k));
                return texelsApart > 0.f ? (drawn[before] - drawn[after]) / texelsApart * static_cast<float>(S) : 0.f;
            };
            const float least = onSkin ? finest[x] : 0.5f;
            const auto of = [&](std::size_t c) { return static_cast<float>(is[4 * k + c]) / 127.5f - 1.f; };
            const float up = std::max(of(2), 0.05f);
            const Vector3 to = unit({of(0) / up + slope(x > 0 ? k - 1 : k, x + 1 < S ? k + 1 : k) / least,
                                     of(1) / up + slope(y > 0 ? k - S : k, y + 1 < S ? k + S : k) / least, 1.f}, {0.f, 0.f, 1.f});
            for (std::size_t c = 0; c < 3; ++c) normal[3 * i + c] = 0.5f + 0.5f * to[static_cast<unsigned int>(c)];
        });
        return {atlas.texture(colour, 3, true), atlas.texture(normal, 3, false), atlas.texture(surface, 3, false)};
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
    std::shared_ptr<BufferGeometry> shut;
    ThreadPool::shared().parallelFor(0, 4, [&](int i) {
        const int rings = 176 >> i, around = (i == 0 ? 104 : 72 >> i);
        const Mesher mesher(body, fish.length, pose, rings, around, i > 1);
        fish.levels[static_cast<std::size_t>(i)] = mesher.geometry(params.rig ? 0.f : params.mouth, params.mouthMorph, params.rig);
        if (i == 0) shut = mesher.geometry(0.f, false, false);
    });
    fish.min = fish.levels.front()->boundingBox->min();
    fish.max = fish.levels.front()->boundingBox->max();
    const auto place = [&](float x, float y) { return Vector3(0.f, y * fish.length, (0.5f - x) * fish.length); };
    for (std::size_t i = 0; i < kJoints.size(); ++i) fish.rig.rest[i] = place(kJoints[i], 0.f);
    fish.rig.rest[FishRig::jaw] = fish.rig.rest[FishRig::snout] = place(anatomy.mouth, body.corner());
    fish.rig.gape = anatomy.gape * math::DEG2RAD;

    const auto maps = bake(params, body, tint, *shut, fish.length);
    for (const auto& map : {maps.colour, maps.normal, maps.surface}) map->anisotropy = 8;// seen along the flank more often than not
    fish.material = MeshPhysicalMaterial::create();
    fish.material->name = "fish";
    fish.material->morphTargets = fish.material->morphNormals = params.mouthMorph;
    fish.material->map = maps.colour;
    fish.material->normalMap = maps.normal;
    fish.material->roughnessMap = fish.material->metalnessMap = maps.surface;
    fish.material->aoMap = maps.surface;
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
