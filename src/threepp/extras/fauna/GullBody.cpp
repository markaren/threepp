// The gull's shape: everything its two levels are made of. See Gull.hpp.

#include "threepp/extras/fauna/Gull.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/math/Sphere.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>

namespace threepp::fauna {

    std::shared_ptr<const GullBody> makeGullBody();

}

using namespace threepp;
using namespace threepp::fauna;

// Lengths are in metres of a gull kGullLength long: z toward the bill, y up, x to its left. What it has two of is made for the left and mirrored.

namespace {

    using Rig = GullRig;

    float mix(float a, float b, float t) { return a + (b - a) * t; }
    Vector3 mix(const Vector3& a, const Vector3& b, float t) { return a + (b - a) * t; }
    float ramp(float from, float to, float x) { return math::smoothstep(from, to, x); }
    Vector3 cross(const Vector3& a, const Vector3& b) { return Vector3().crossVectors(a, b); }
    Vector3 unit(const Vector3& v, const Vector3& otherwise = {0.f, 1.f, 0.f}) { return fauna::detail::safeNormalized(v, otherwise); }
    float degrees(float a) { return math::degToRad(a); }
    float noise(const Vector3& p, float scale) {
        static const math::ImprovedNoise perlin;
        return perlin.noise(p.x * scale, p.y * scale + 11.3f, p.z * scale + 5.9f);
    }
    // Always the same for the same number, in 0..1.
    float chance(int n) {
        const float s = std::sin(static_cast<float>(n) * 12.9898f + 4.1f) * 43758.547f;
        return s - std::floor(s);
    }

    // A smooth curve through points that never runs past them.
    template<size_t N>
    struct Curve {
        std::array<Vector2, N> p;

        float operator()(float x) const {
            if (x <= p.front().x) return p.front().y;
            if (x >= p.back().x) return p.back().y;
            size_t i = 0;
            while (x > p[i + 1].x) ++i;
            const auto rise = [&](size_t k) { return (p[k + 1].y - p[k].y) / (p[k + 1].x - p[k].x); };
            const auto slope = [&](size_t k) {
                if (k == 0) return rise(0);
                if (k == N - 1) return rise(N - 2);
                const float a = rise(k - 1), b = rise(k);
                return a * b <= 0.f ? 0.f : 2.f * a * b / (a + b);
            };
            const float h = p[i + 1].x - p[i].x, t = (x - p[i].x) / h, u = 1.f - t;
            return p[i].y * u * u * (1.f + 2.f * t) + slope(i) * h * u * u * t + p[i + 1].y * t * t * (3.f - 2.f * t) - slope(i + 1) * h * t * t * u;
        }
    };
    template<size_t N>
    Curve(std::array<Vector2, N>) -> Curve<N>;

    const Color kWhite(0.86f, 0.865f, 0.87f), kGrey(0.31f, 0.345f, 0.39f), kBlack(0.014f, 0.014f, 0.016f);
    const Color kBill(0.80f, 0.49f, 0.06f), kRed(0.58f, 0.035f, 0.015f), kHorn(0.72f, 0.60f, 0.36f), kLeg(0.67f, 0.37f, 0.31f), kClaw(0.06f, 0.045f, 0.04f);

    Color blend(const Color& a, const Color& b, float t) { return Color().lerpColors(a, b, std::clamp(t, 0.f, 1.f)); }
    Color times(Color c, float k) { return c.multiplyScalar(k); }

    // ------------------------------------------------------------------ the mesh

    // Up to four bones and how much each counts.
    using Hold = std::array<std::pair<int, float>, 4>;
    Hold on(int bone) { return {{{bone, 1.f}, {0, 0.f}, {0, 0.f}, {0, 0.f}}}; }
    Hold between(int a, int b, float t) { return {{{a, 1.f - t}, {b, t}, {0, 0.f}, {0, 0.f}}}; }

    int otherSide(int bone) {
        if (bone >= Rig::ArmRight) return bone - Rig::sleeve;
        if (bone >= Rig::ArmLeft) return bone + Rig::sleeve;
        if (bone >= Rig::WingRight) return bone - Rig::feathers;
        if (bone >= Rig::WingLeft) return bone + Rig::feathers;
        if (bone >= Rig::TibiaRight) return bone - 3;
        if (bone >= Rig::TibiaLeft) return bone + 3;
        if (bone >= Rig::Tail) return 2 * Rig::Tail + Rig::fan - 1 - bone;
        return bone;
    }

    struct Skin {
        std::vector<Vector3> position, normal;
        std::vector<Color> color;
        std::vector<Hold> hold;
        std::vector<unsigned int> index;

        void face(unsigned int a, unsigned int b, unsigned int c) {
            if (position[a].distanceToSquared(position[b]) < 1e-14f || position[b].distanceToSquared(position[c]) < 1e-14f || position[c].distanceToSquared(position[a]) < 1e-14f) return;
            index.insert(index.end(), {a, b, c});
        }

        // Adds the mirror image of everything.
        void mirror() {
            const auto vertices = position.size(), indices = index.size();
            const auto shift = static_cast<unsigned int>(vertices);
            for (size_t v = 0; v < vertices; ++v) {
                position.push_back({-position[v].x, position[v].y, position[v].z});
                normal.push_back({-normal[v].x, normal[v].y, normal[v].z});
                color.push_back(color[v]);
                auto h = hold[v];
                for (auto& [bone, weight] : h) {
                    if (weight > 0.f) bone = otherSide(bone);
                }
                hold.push_back(h);
            }
            for (size_t i = 0; i < indices; i += 3) index.insert(index.end(), {index[i] + shift, index[i + 2] + shift, index[i + 1] + shift});
        }
    };

    struct Vertex {
        Vector3 at;
        Color color;
        Hold hold;
    };

    // A surface of rows and columns: its front is where row x column points, or the other side of it. `closed`: the last column is the first.
    void sheet(Skin& skin, int rows, int columns, bool closed, bool turned, const std::function<Vertex(int, int)>& vertex) {

        const auto first = static_cast<unsigned int>(skin.position.size());
        const int across = closed ? columns : columns + 1;
        std::vector<Vertex> v;
        for (int i = 0; i <= rows; ++i) {
            for (int j = 0; j < across; ++j) v.push_back(vertex(i, j));
        }
        const auto id = [&](int i, int j) { return static_cast<size_t>(i * across + (closed ? (j + columns) % columns : std::clamp(j, 0, columns))); };
        const auto at = [&](int i, int j) { return v[id(std::clamp(i, 0, rows), j)].at; };
        const auto normal = [&](int i, int j) {
            const Vector3 n = cross(at(i + 1, j) - at(i - 1, j), at(i, j + 1) - at(i, j - 1));
            return turned ? n * -1.f : n;
        };
        for (int i = 0; i <= rows; ++i) {
            for (int j = 0; j < across; ++j) {
                Vector3 n = normal(i, j);
                if (n.length() < 1e-12f) {
                    // Where a row closes to a point it faces as the next row does, all of it together.
                    const int next = i == 0 ? 1 : i - 1;
                    n = {};
                    for (int k = 0; k < across; ++k) n += unit(normal(next, k), {});
                }
                const auto& p = v[id(i, j)];
                skin.position.push_back(p.at);
                skin.normal.push_back(unit(n));
                skin.color.push_back(p.color);
                skin.hold.push_back(p.hold);
            }
        }
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < columns; ++j) {
                const auto a = first + static_cast<unsigned int>(id(i, j)), b = first + static_cast<unsigned int>(id(i + 1, j)), c = first + static_cast<unsigned int>(id(i + 1, j + 1)), d = first + static_cast<unsigned int>(id(i, j + 1));
                if (turned) skin.face(a, c, b), skin.face(a, d, c);
                else
                    skin.face(a, b, c), skin.face(a, c, d);
            }
        }
    }

    // How many rows and columns things have.
    struct Fineness {
        int trunk, about;        // rings to a stretch of the trunk, and points round it
        int vane, vaneAcross;    // of a flight feather
        int covert, covertAcross;// of the small ones
        int hull, hullRound;
        int small;               // round the bill, legs and toes
        bool allCoverts;
        float feathers, round, bare;// m, how far thinning may move each: the outline shows most, and the eyes are small
    };
    constexpr std::array<Fineness, 2> kLevels{{{4, 44, 13, 4, 7, 2, 44, 22, 16, true, 0.00008f, 0.00003f, 0.000012f},
                                               {2, 20, 6, 2, 4, 2, 16, 10, 7, false, 0.0006f, 0.0003f, 0.00018f}}};

    // ------------------------------------------------------------------ feathers

    struct Feather {
        Vector3 base, tip;
        Vector3 up{0.f, 1.f, 0.f};
        float width = 0.03f;
        float outer = 0.46f;    // the outer vane's share of it
        float quill = 0.18f;    // the part of the length over which it widens
        float point = 0.22f;    // and the part in which it rounds off
        float taper = 0.f;      // how much narrower it is before that
        float roll = 0.09f;     // rad, the outer edge up
        float droop = 0.05f;    // how far the tip hangs, of the length
        float bend = 0.f;       // how far the middle is out to the outer side, of the length
        float camber = 0.0012f; // m, the edges below the shaft
        float thick = 0.0003f;  // m, half
        std::function<Hold(float along)> hold;
        std::vector<float> marks;// where along it the colour changes at once
        std::function<Color(float along, float across, bool above)> paint;
    };

    void feather(Skin& skin, const Feather& f, int rows, int across, bool above, bool below) {

        // Where the colour changes at once there are two rows in one place.
        std::vector<std::pair<float, float>> along;// where, and which side of a change it has the colour of
        for (int i = 0; i <= rows; ++i) along.emplace_back(1.f - std::pow(1.f - static_cast<float>(i) / static_cast<float>(rows), 1.7f), 0.f);
        for (const float m : f.marks) {
            std::erase_if(along, [&](const auto& row) { return row.first > 0.f && row.first < 1.f && row.second == 0.f && std::abs(row.first - m) < 0.020f; });
            along.emplace_back(m, -1e-4f), along.emplace_back(m, 1e-4f);
        }
        std::ranges::sort(along);

        const float length = f.base.distanceTo(f.tip);
        const Vector3 d = unit(f.tip - f.base), out = unit(cross(d, f.up)), up = cross(out, d);
        const auto at = [&](float t, float v, float side) {
            float w = f.width * mix(0.14f, 1.f, ramp(0.f, f.quill, t)) * (1.f - f.taper * ramp(0.35f, 1.f, t));
            const float r = (t - (1.f - f.point)) / f.point;
            if (r > 0.f) w *= r > 0.9999f ? 0.f : std::sqrt(1.f - r * r);
            const float x = v * w * (v > 0.f ? f.outer : 1.f - f.outer);
            const float lift = f.roll * x - f.camber * v * v * w / f.width - f.droop * length * t * t + side * f.thick * (1.f - v * v) * w / f.width;
            return f.base + d * (length * t) + out * (x + 4.f * f.bend * length * t * (1.f - t)) + up * lift;
        };
        for (const bool top : {true, false}) {
            if (top ? !above : !below) continue;
            sheet(skin, static_cast<int>(along.size()) - 1, across, false, top, [&](int i, int j) {
                const auto [t, border] = along[static_cast<size_t>(i)];
                const float v = -1.f + 2.f * static_cast<float>(j) / static_cast<float>(across);
                const float bow = border == 0.f ? 0.f : 0.010f * (0.5f - v * v);
                return Vertex{at(t + bow, v, top ? 1.f : -1.f), f.paint(t + border, v, top), f.hold(t)};
            });
        }
    }

    // A vane is a little darker along its shaft and lighter along its rim, which is what tells one from the next.
    Color vane(const Color& c, float t, float v) {
        return times(c, mix(0.93f, 1.f, ramp(0.f, 0.45f, std::abs(v))) * (1.f + 0.09f * ramp(0.7f, 1.f, std::abs(v))) * mix(0.90f, 1.f, ramp(0.f, 0.5f, t)));
    }

    // What a primary has on it, counted from the wrist, 0..9: grey, then black to near the tip, which is white. The outermost
    // two have a white mirror in the black.
    struct Primary {
        float black, tip, mirrorFrom, mirrorTo;
    };
    constexpr std::array<Primary, 10> kPrimaries{{{2.f, 0.93f, 2.f, 2.f},
                                                  {2.f, 0.93f, 2.f, 2.f},
                                                  {2.f, 0.93f, 2.f, 2.f},
                                                  {2.f, 0.93f, 2.f, 2.f},
                                                  {0.915f, 0.955f, 2.f, 2.f},
                                                  {0.860f, 0.955f, 2.f, 2.f},
                                                  {0.790f, 0.960f, 2.f, 2.f},
                                                  {0.710f, 0.965f, 2.f, 2.f},
                                                  {0.620f, 0.970f, 0.855f, 0.910f},
                                                  {0.520f, 0.975f, 0.800f, 0.905f}}};

    // Held partly as one and partly as the other, by the four bones that count most.
    Hold between(const Hold& a, const Hold& b, float t) {
        std::vector<std::pair<int, float>> all;
        for (const auto& [hold, share] : {std::pair{&a, 1.f - t}, std::pair{&b, t}}) {
            for (const auto& [bone, weight] : *hold) {
                if (weight * share <= 0.f) continue;
                const auto same = std::ranges::find(all, bone, &std::pair<int, float>::first);
                if (same == all.end()) all.emplace_back(bone, weight * share);
                else
                    same->second += weight * share;
            }
        }
        std::ranges::sort(all, std::greater{}, &std::pair<int, float>::second);
        Hold out{};
        float sum = 0.f;
        for (size_t i = 0; i < std::min(all.size(), out.size()); ++i) out[i] = all[i], sum += all[i].second;
        for (auto& [bone, weight] : out) weight /= sum;
        return out;
    }

    // How far the tip of a flight feather hangs, of its length.
    float flightDroop(int i) {
        return i < Rig::arm ? 0.060f : mix(0.045f, 0.020f, static_cast<float>(i - Rig::arm) / 9.f);
    }

    // The feathers of the arm never part: they are one sheet that gathers when the wing folds.
    void secondaries(Skin& skin, const Rig& rig, const Fineness& fine) {

        const int across = fine.vaneAcross, rows = fine.vane, white = rows - 3, last = Rig::arm * (across + 1) - 1;
        for (const bool top : {true, false}) {
            // There are two rows in one place where the white of the tips begins.
            sheet(skin, rows + 1, last, false, top, [&](int i, int j) {
                const int k = j / (across + 1);
                const float v = -1.f + 2.f * static_cast<float>(j % (across + 1)) / static_cast<float>(across), place = static_cast<float>(k) + 0.5f * v;
                const float inner = 1.f - ramp(0.f, 0.35f, static_cast<float>(k) / (Rig::arm - 1));// the tertials have more white
                const float border = mix(0.86f, 0.80f, inner), end = 1.f - 0.085f * v * v * v * v;
                const bool tip = i > white;
                const float t = tip ? mix(border - 0.010f * v * v, end, static_cast<float>(i - white - 1) / static_cast<float>(rows - white)) : (border - 0.010f * v * v) * static_cast<float>(i) / static_cast<float>(white);

                const int a = std::clamp(static_cast<int>(std::floor(place)), 0, Rig::arm - 2);
                const float f = place - static_cast<float>(a);
                const auto lies = [&](int q) {
                    const auto& quill = rig.quills[static_cast<size_t>(q)];
                    return mix(quill.base, quill.tip, t) - Vector3(0.f, flightDroop(q) * quill.base.distanceTo(quill.tip) * t * t, 0.f);
                };
                Vector3 p = mix(lies(a), lies(a + 1), f);
                p.y += 0.0010f * (0.5f - v * v) * ramp(0.f, 0.3f, t);// round each shaft
                if (i <= rows && j > 0 && j < last) p.y += top ? 0.0003f : -0.0003f;

                const Color c = tip ? kWhite : top ? times(kGrey, 0.97f + 0.06f * chance(k)) : blend(kWhite, kGrey, 0.20f);
                return Vertex{p, tip ? c : vane(c, t, v), between(on(Rig::WingLeft + a), on(Rig::WingLeft + a + 1), std::clamp(f, 0.f, 1.f))};
            });
        }
    }

    void primaries(Skin& skin, const Rig& rig, const Fineness& fine) {

        for (int i = Rig::arm; i < Rig::feathers; ++i) {

            const auto& q = rig.quills[static_cast<size_t>(i)];
            Feather f;
            f.base = q.base, f.tip = q.tip;
            f.droop = flightDroop(i);
            f.hold = [=](float) { return on(Rig::WingLeft + i); };
            const float shade = 0.97f + 0.06f * chance(i);
            const auto k = static_cast<size_t>(i - Rig::arm);
            const float v0 = static_cast<float>(k) / 9.f;
            const Primary p = kPrimaries[k];
            f.width = mix(0.041f, 0.036f, v0);
            f.outer = mix(0.42f, 0.24f, v0);
            f.point = mix(0.15f, 0.20f, v0);
            f.taper = mix(0.05f, 0.26f, v0);
            f.bend = mix(0.010f, 0.024f, v0);
            f.camber = 0.0016f;
            f.marks = {p.tip};
            for (const float m : {p.black, p.mirrorFrom, p.mirrorTo}) {
                if (m < 1.f) f.marks.push_back(m);
            }
            f.paint = [=](float t, float v, bool top) {
                if (t > p.tip || (t > p.mirrorFrom && t < p.mirrorTo)) return kWhite;
                if (t > p.black) return top ? kBlack : times(kBlack, 1.6f);
                return top ? vane(times(kGrey, shade), t, v) : vane(blend(kWhite, kGrey, 0.30f), t, v);
            };
            feather(skin, f, fine.vane, fine.vaneAcross, true, true);
        }
    }

    // ------------------------------------------------------------------ the arm and what covers it

    const Curve kFront{std::array<Vector2, 11>{{{0.026f, 0.086f}, {0.080f, 0.100f}, {0.150f, 0.114f}, {0.220f, 0.127f}, {0.290f, 0.137f}, {0.340f, 0.139f}, {0.390f, 0.131f}, {0.435f, 0.115f}, {0.470f, 0.094f}, {0.500f, 0.074f}, {0.525f, 0.058f}}}};
    const Curve kBehind{std::array<Vector2, 7>{{{0.026f, 0.014f}, {0.080f, 0.026f}, {0.200f, 0.050f}, {0.325f, 0.070f}, {0.400f, 0.076f}, {0.470f, 0.072f}, {0.525f, 0.055f}}}};
    const Curve kThick{std::array<Vector2, 7>{{{0.026f, 0.0175f}, {0.080f, 0.0140f}, {0.200f, 0.0100f}, {0.325f, 0.0080f}, {0.400f, 0.0060f}, {0.460f, 0.0040f}, {0.525f, 0.0012f}}}};

    // The arm's upper or under side above the wing's line, `c` of the way from its front edge to its hind one.
    float armSide(float x, float c, float side) {
        c = std::clamp(c, 0.f, 1.f);
        const float shape = 2.598f * std::sqrt(c) * (1.f - c), h = kThick(x);
        return h * (side > 0.f ? 0.92f : -0.62f) * shape + 0.10f * h * std::sin(math::PI * c);
    }

    // The arm's own bones hold what is `ahead` of the quills' bases, at `x` along it, and the feather's what is behind.
    Hold armHold(const Rig& rig, float x, int feather, float ahead) {
        const auto base = [&](int k) { return rig.rest[static_cast<size_t>(Rig::ArmLeft + k)].x; };
        int k = 0;
        while (k + 2 < Rig::sleeve && x > base(k + 1)) ++k;
        const float t = std::clamp((x - base(k)) / (base(k + 1) - base(k)), 0.f, 1.f), sleeve = ramp(-0.012f, 0.016f, ahead);
        const float body = 1.f - ramp(0.026f, 0.060f, x);
        return {{{Rig::ArmLeft + k, (1.f - t) * sleeve * (1.f - body)}, {Rig::ArmLeft + k + 1, t * sleeve * (1.f - body)}, {Rig::WingLeft + feather, (1.f - sleeve) * (1.f - body)}, {Rig::Body, body}}};
    }

    // The feather whose quill begins nearest to `x`.
    int featherAt(const Rig& rig, float x) {
        int best = 0;
        for (int i = 1; i < Rig::feathers; ++i) {
            if (std::abs(rig.quills[static_cast<size_t>(i)].base.x - x) < std::abs(rig.quills[static_cast<size_t>(best)].base.x - x)) best = i;
        }
        return best;
    }

    void arm(Skin& skin, const Rig& rig, const Fineness& fine) {

        const float line = rig.rest[Rig::WingLeft].y;
        sheet(skin, fine.hull, fine.hullRound, true, true, [&](int i, int j) {
            const float s = static_cast<float>(i) / static_cast<float>(fine.hull), x = mix(0.026f, 0.525f, s);
            // From the hind edge over the top to the front one, and back below.
            const float a = math::TWO_PI * static_cast<float>(j) / static_cast<float>(fine.hullRound), c = 0.5f + 0.5f * std::cos(a);
            const float side = a < math::PI ? 1.f : -1.f, z = mix(kFront(x), kBehind(x), c);
            const float grey = side > 0.f ? ramp(0.004f, 0.025f, c) : 0.f;
            return Vertex{{x, line + armSide(x, c, side), z}, blend(kWhite, times(kGrey, 0.99f), grey), armHold(rig, x, featherAt(rig, x), z - rig.quills[static_cast<size_t>(featherAt(rig, x))].base.z)};
        });

        // Rows of coverts, from the hind one forward: each lies over the one behind it. A row is one sheet that its
        // feathers show in, so that it gathers when the wing folds, and no edge stands off to throw a shadow.
        struct Row {
            float ahead, length;
        };
        constexpr std::array<Row, 2> above{{{0.006f, 0.078f}, {0.022f, 0.052f}}}, under{{{0.006f, 0.076f}, {0.026f, 0.054f}}};
        struct Covert {
            Vector3 from, to;
            float hangs, begins, length;// how far its tip hangs, and how far ahead of the quill's base it begins

            [[nodiscard]] Vector3 at(float t) const { return mix(from, to, t) - Vector3(0.f, hangs * t * t, 0.f); }
        };
        for (const bool top : {true, false}) {
            const float side = top ? 1.f : -1.f;
            // How high what the next row lies on is, at a distance behind the quill's base.
            std::array<std::function<float(float)>, Rig::feathers> below;
            for (int i = 0; i < Rig::feathers; ++i) {
                const auto& q = rig.quills[static_cast<size_t>(i)];
                below[static_cast<size_t>(i)] = [&q, hangs = flightDroop(i) * q.base.distanceTo(q.tip), length = q.base.distanceTo(q.tip)](float s) {
                    return mix(q.base.y, q.tip.y, s / length) - hangs * (s / length) * (s / length);
                };
            }
            for (size_t r = 0; r < (fine.allCoverts ? above.size() : 1); ++r) {

                const Row row = top ? above[r] : under[r];
                std::array<Covert, Rig::feathers> coverts;
                for (int i = 0; i < Rig::feathers; ++i) {

                    const auto& q = rig.quills[static_cast<size_t>(i)];
                    const bool hand = i >= Rig::arm;
                    const float v0 = hand ? static_cast<float>(i - Rig::arm) / 9.f : 0.f;
                    const Vector3 d = unit(q.tip - q.base);
                    auto& c = coverts[static_cast<size_t>(i)];
                    // Those over the primaries are longer.
                    c.from = q.base - d * (row.ahead * (hand ? mix(0.9f, 0.55f, v0) : 1.f));
                    c.length = row.length * (hand && r == 0 ? mix(1.f, 1.30f, v0) : hand ? mix(1.f, 0.8f, v0) : 1.f);
                    c.from.z = std::min(c.from.z, kFront(c.from.x) - 0.004f);
                    c.from.y = line + armSide(c.from.x, (kFront(c.from.x) - c.from.z) / (kFront(c.from.x) - kBehind(c.from.x)), side) - side * 0.0008f;
                    c.begins = q.base.distanceTo(Vector3(c.from.x, q.base.y, c.from.z));
                    c.hangs = side * 0.045f * c.length;
                    // It ends just inside what is under it.
                    c.to = c.from + d * c.length;
                    auto& lies = below[static_cast<size_t>(i)];
                    const float hull = side * (line + armSide(c.to.x, (kFront(c.to.x) - c.to.z) / (kFront(c.to.x) - kBehind(c.to.x)), side));
                    c.to.y = side * std::max(side * lies(c.length - c.begins), hull) - side * 0.0010f + c.hangs;
                    lies = [c](float s) { return c.at((s + c.begins) / c.length).y; };
                }

                const int across = 2 * fine.covertAcross;
                sheet(skin, fine.covert, Rig::feathers * (across + 1) - 1, false, top, [&](int i, int j) {
                    const int k = j / (across + 1);
                    const float v = -1.f + 2.f * static_cast<float>(j % (across + 1)) / static_cast<float>(across);
                    const float place = static_cast<float>(k) + 0.5f * v;
                    const int a = std::clamp(static_cast<int>(std::floor(place)), 0, Rig::feathers - 2);
                    const float f = place - static_cast<float>(a), down = static_cast<float>(i) / static_cast<float>(fine.covert), t = down * (1.f - 0.13f * v * v * v * v);
                    const auto &one = coverts[static_cast<size_t>(a)], &other = coverts[static_cast<size_t>(a + 1)];
                    Vector3 p = mix(one.at(t), other.at(t), f);
                    p.y = mix(one.at(down).y, other.at(down).y, f);// the corners between the tips end as deep as they do
                    p.y += side * 0.0005f * (0.5f - v * v) * ramp(0.f, 0.3f, t);// round each shaft
                    const float shade = 0.955f + 0.09f * chance(100 * static_cast<int>(r + 1) + k + (top ? 0 : 50));
                    const Color c = top ? times(kGrey, shade) : times(blend(kWhite, kGrey, r == 0 ? 0.10f : 0.02f), shade);
                    const auto held = [&](int q, const Covert& c0) { return armHold(rig, rig.quills[static_cast<size_t>(q)].base.x, q, c0.begins - c0.length * t); };
                    return Vertex{p, vane(c, t, v), between(held(a, one), held(a + 1, other), std::clamp(f, 0.f, 1.f))};
                });
            }
        }
    }

    void tail(Skin& skin, const Rig& rig, const Fineness& fine) {

        for (int k = Rig::fan / 2; k < Rig::fan; ++k) {
            const float s = -1.f + 2.f * static_cast<float>(k) / (Rig::fan - 1), angle = 0.14f * s;
            Feather f;
            // The middle ones lie uppermost.
            f.base = rig.rest[static_cast<size_t>(Rig::Tail + k)] + Vector3(0.f, -0.0045f * s, 0.f);
            const float length = 0.165f - 0.004f * s * s;
            f.tip = f.base + Vector3(std::sin(angle), 0.f, -std::cos(angle)) * length;
            f.width = 0.034f;
            f.outer = mix(0.48f, 0.34f, s);
            f.point = 0.17f;
            f.roll = -0.05f;
            f.droop = 0.02f;
            f.hold = [=](float) { return on(Rig::Tail + k); };
            f.paint = [](float t, float v, bool top) { return vane(top ? kWhite : times(kWhite, 0.96f), t, v); };
            feather(skin, f, fine.vane, fine.vaneAcross, true, true);
        }
    }

    // ------------------------------------------------------------------ the trunk

    const Curve kMiddle{std::array<Vector2, 18>{{{-0.205f, 0.010f}, {-0.190f, 0.0105f}, {-0.160f, 0.009f}, {-0.120f, 0.005f}, {-0.070f, 0.001f}, {-0.020f, -0.001f}, {0.030f, -0.001f}, {0.080f, 0.001f}, {0.120f, 0.008f}, {0.155f, 0.018f}, {0.180f, 0.0245f}, {0.200f, 0.0285f}, {0.213f, 0.0302f}, {0.226f, 0.0305f}, {0.238f, 0.0290f}, {0.248f, 0.0265f}, {0.256f, 0.0256f}, {0.264f, 0.0254f}}}};
    const Curve kWidth{std::array<Vector2, 18>{{{-0.205f, 0.004f}, {-0.190f, 0.0195f}, {-0.160f, 0.0310f}, {-0.120f, 0.0425f}, {-0.070f, 0.0555f}, {-0.020f, 0.0655f}, {0.030f, 0.0700f}, {0.080f, 0.0690f}, {0.120f, 0.0610f}, {0.155f, 0.0460f}, {0.180f, 0.0345f}, {0.200f, 0.0270f}, {0.213f, 0.0238f}, {0.226f, 0.0218f}, {0.238f, 0.0178f}, {0.248f, 0.0134f}, {0.256f, 0.0084f}, {0.264f, 0.0046f}}}};
    const Curve kAbove{std::array<Vector2, 18>{{{-0.205f, 0.0015f}, {-0.190f, 0.0075f}, {-0.160f, 0.0160f}, {-0.120f, 0.0290f}, {-0.070f, 0.0430f}, {-0.020f, 0.0520f}, {0.030f, 0.0550f}, {0.080f, 0.0530f}, {0.120f, 0.0460f}, {0.155f, 0.0365f}, {0.180f, 0.0305f}, {0.200f, 0.0254f}, {0.213f, 0.0229f}, {0.226f, 0.0199f}, {0.238f, 0.0158f}, {0.248f, 0.0124f}, {0.256f, 0.0094f}, {0.264f, 0.0076f}}}};
    const Curve kBelow{std::array<Vector2, 18>{{{-0.205f, 0.0025f}, {-0.190f, 0.0105f}, {-0.160f, 0.0210f}, {-0.120f, 0.0350f}, {-0.070f, 0.0500f}, {-0.020f, 0.0610f}, {0.030f, 0.0675f}, {0.080f, 0.0665f}, {0.120f, 0.0570f}, {0.155f, 0.0440f}, {0.180f, 0.0345f}, {0.200f, 0.0278f}, {0.213f, 0.0250f}, {0.226f, 0.0228f}, {0.238f, 0.0188f}, {0.248f, 0.0144f}, {0.256f, 0.0104f}, {0.264f, 0.0074f}}}};

    Hold alongTrunk(float z) {
        const float neck = ramp(0.070f, 0.168f, z), head = ramp(0.150f, 0.212f, z);
        return {{{Rig::Body, 1.f - neck}, {Rig::Neck, neck * (1.f - head)}, {Rig::Head, neck * head}, {0, 0.f}}};
    }

    // Grey over the back and between the wings, white before and behind.
    float mantle(float z, float angle, const Vector3& p) {
        const float edge = 0.10f * noise(p, 75.f) + 0.06f * noise(p, 190.f);
        const float side = degrees(76.f) * ramp(0.128f, 0.095f, z) * mix(0.55f, 1.f, ramp(-0.095f, -0.03f, z));
        return (1.f - ramp(-0.05f, 0.05f, angle - side + edge)) * ramp(-0.080f, -0.072f, z + 0.02f * edge) * (1.f - ramp(0.100f, 0.118f, z + 0.03f * edge));
    }

    void trunk(Skin& skin, const Fineness& fine) {

        std::vector<float> rings;
        for (size_t s = 0; s + 1 < kMiddle.p.size(); ++s) {
            for (int k = 0; k < fine.trunk; ++k) rings.push_back(mix(kMiddle.p[s].x, kMiddle.p[s + 1].x, static_cast<float>(k) / static_cast<float>(fine.trunk)));
        }
        rings.push_back(kMiddle.p.back().x);
        const int last = static_cast<int>(rings.size()) + 1;
        sheet(skin, last, fine.about, true, false, [&](int i, int j) {
            const float angle = math::TWO_PI * static_cast<float>(j) / static_cast<float>(fine.about);
            const float z = rings[static_cast<size_t>(std::clamp(i - 1, 0, last - 2))];
            Vector3 p = gullTrunk(z, angle);
            if (i == 0) p.set(0.f, kMiddle(z), z - 0.003f);
            if (i == last) p.set(0.f, kMiddle(z), z + 0.002f);
            const float grey = mantle(z, std::min(angle, math::TWO_PI - angle), p);
            const float soft = 1.f + 0.035f * noise(p, 130.f) + 0.03f * noise(p, 420.f);
            return Vertex{p, times(blend(kWhite, kGrey, grey), soft), alongTrunk(z)};
        });
    }

    // The feathers of the shoulder: over the back, and over the upper edge of the folded wing.
    void scapulars(Skin& skin, const Fineness& fine) {

        for (int r = 4; r >= 0; --r) {
            for (int c = 0; c < 5; ++c) {
                const auto row = static_cast<float>(r);
                const float across = (static_cast<float>(c) + (r % 2 == 0 ? 0.f : 0.5f)) / 4.5f, angle = degrees(mix(9.f, 62.f, across));
                const float z = 0.098f - 0.028f * row, length = 0.060f + 0.004f * row;
                Feather f;
                f.base = gullTrunk(z, angle, 0.0006f);
                f.tip = gullTrunk(z - length, angle * 0.97f, r < 4 ? 0.0050f : 0.0036f);
                f.up = gullTrunkNormal(z - 0.5f * length, angle);
                f.width = 0.035f, f.quill = 0.3f, f.point = 0.45f;
                f.roll = 0.03f, f.droop = 0.0043f / length, f.camber = 0.0032f;// its tip and edges end in those under it
                f.hold = [=](float t) { return alongTrunk(z - length * t); };
                const float shade = 0.955f + 0.09f * chance(900 + 10 * r + c);
                f.paint = [=](float t, float v, bool) { return vane(times(kGrey, shade), t, v); };
                feather(skin, f, fine.covert, fine.covertAcross, true, false);
            }
        }
    }

    // A tube along points with their half widths, sideways and up; `hold` and `paint` go by how far along it is, 0..1.
    struct Ring {
        Vector3 at;
        float wide, high;
    };
    void tube(Skin& skin, const std::vector<Ring>& rings, int round, const Vector3& side, const std::function<Hold(float)>& hold, const std::function<Color(float, float)>& paint) {
        const int rows = static_cast<int>(rings.size()) - 1;
        sheet(skin, rows, round, true, true, [&](int i, int j) {
            const auto& r = rings[static_cast<size_t>(i)];
            const Vector3 along = unit(rings[static_cast<size_t>(std::min(i + 1, rows))].at - rings[static_cast<size_t>(std::max(i - 1, 0))].at);
            const Vector3 x = unit(side - along * side.dot(along), {1.f, 0.f, 0.f}), y = cross(along, x);
            const float a = math::TWO_PI * static_cast<float>(j) / static_cast<float>(round), t = static_cast<float>(i) / static_cast<float>(rows);
            return Vertex{r.at + x * (r.wide * std::cos(a)) + y * (r.high * std::sin(a)), paint(t, a), hold(t)};
        });
    }

    void bill(Skin& skin, const Fineness& fine) {

        constexpr float from = 0.2440f, to = 0.3000f;
        const Curve ridge{std::array<Vector2, 6>{{{0.f, 0.0325f}, {0.25f, 0.0338f}, {0.6f, 0.0339f}, {0.80f, 0.0318f}, {0.93f, 0.0277f}, {1.f, 0.0222f}}}};
        const Curve gape{std::array<Vector2, 5>{{{0.f, 0.0248f}, {0.4f, 0.0256f}, {0.75f, 0.0250f}, {0.93f, 0.0232f}, {1.f, 0.0210f}}}};
        const Curve keel{std::array<Vector2, 5>{{{0.f, 0.0180f}, {0.35f, 0.0172f}, {0.66f, 0.0160f}, {0.85f, 0.0190f}, {1.f, 0.0236f}}}};
        const Curve half{std::array<Vector2, 5>{{{0.f, 0.0062f}, {0.35f, 0.0054f}, {0.7f, 0.0040f}, {0.9f, 0.0026f}, {1.f, 0.0004f}}}};
        const int rows = fine.small + 8, round = fine.small;
        for (const bool upper : {true, false}) {
            const float end = upper ? to : to - 0.0035f;
            sheet(skin, rows, round, true, false, [&](int i, int j) {
                const float t = static_cast<float>(i) / static_cast<float>(rows), a = math::TWO_PI * static_cast<float>(j) / static_cast<float>(round);
                const float top = upper ? ridge(t) : gape(t) + 0.0002f, bottom = upper ? gape(t) - 0.0002f : keel(t);
                const float middle = upper ? mix(bottom, top, 0.32f) : mix(bottom, top, 0.68f), c = std::cos(a);
                const float squared = std::copysign(std::pow(std::abs(std::sin(a)), 0.75f), std::sin(a));
                const float w = half(t) * (upper ? 1.f : 0.88f);
                const Vector3 p{w * squared, middle + (c > 0.f ? top - middle : middle - bottom) * c, mix(from, end, t)};
                Color color = blend(kBill, kHorn, 0.75f * ramp(0.72f, 0.95f, t));
                color = times(color, 1.f + 0.05f * noise(p, 260.f));
                if (!upper) color = blend(color, kRed, ramp(0.46f, 0.54f, t) * (1.f - ramp(0.80f, 0.88f, t)) * ramp(0.55f, -0.10f, c));
                // The nostril, and the line of the mouth.
                if (upper) color = blend(color, times(kClaw, 1.f), 0.9f * ramp(0.30f, 0.34f, t) * (1.f - ramp(0.46f, 0.50f, t)) * ramp(0.34f, 0.12f, std::abs(c - 0.30f)));
                const float mouth = upper ? ramp(-0.55f, -0.95f, c) : ramp(0.55f, 0.95f, c);
                color = times(color, 1.f - 0.72f * mouth);
                return Vertex{p, color, on(Rig::Head)};
            });
        }
    }

    void eye(Skin& skin, const Fineness& fine) {

        const float z = 0.2250f, up = 0.0345f;
        // Where the skull has that height.
        float angle = degrees(80.f);
        for (int k = 0; k < 24; ++k) angle += (gullTrunk(z, angle).y - up) * 12.f;
        const Vector3 surface = gullTrunk(z, angle), axis = unit(gullTrunkNormal(z, angle) + Vector3(0.f, 0.02f, 0.10f));
        const float r = 0.0051f;
        const Vector3 middle = surface - axis * 0.0030f, ahead = unit(cross({0.f, 1.f, 0.f}, axis)), over = cross(axis, ahead);
        const int round = fine.small + 6;
        const Color iris(0.78f, 0.66f, 0.27f), ring(0.78f, 0.30f, 0.05f), pupil(0.004f, 0.004f, 0.005f);
        constexpr std::array<float, 10> angles{0.f, 14.f, 25.f, 25.f, 38.f, 46.f, 51.f, 51.f, 62.f, 80.f};
        const auto turned = [&](float out, float a, float radius) { return middle + (axis * std::cos(out) + (ahead * std::cos(a) + over * std::sin(a)) * std::sin(out)) * radius; };
        sheet(skin, static_cast<int>(angles.size()) - 1, round, true, false, [&](int i, int j) {
            const float out = angles[static_cast<size_t>(i)], a = math::TWO_PI * static_cast<float>(j) / static_cast<float>(round);
            const Color c = i < 3 ? pupil : i < 7 ? times(iris, 1.f - 0.25f * ramp(44.f, 50.f, out)) : pupil;
            return Vertex{turned(degrees(out), a, r), c, on(Rig::Head)};
        });
        // The bare ring round it.
        constexpr int bead = 6;
        sheet(skin, round, bead, true, false, [&](int i, int j) {
            const float a = math::TWO_PI * static_cast<float>(i) / static_cast<float>(round), b = math::TWO_PI * static_cast<float>(j) / bead;
            const Vector3 way = ahead * std::cos(a) + over * std::sin(a);
            const Vector3 p = middle + axis * (r * std::cos(degrees(57.f))) + way * (r * std::sin(degrees(57.f)) + 0.0005f) + (way * std::cos(b) + axis * std::sin(b)) * 0.0008f;
            return Vertex{p, ring, on(Rig::Head)};
        });
    }

    void leg(Skin& bare, Skin& plumage, const Rig& rig, const Fineness& fine) {

        const Vector3 hip = rig.rest[Rig::TibiaLeft], ankle = rig.rest[Rig::TarsusLeft], foot = rig.rest[Rig::FootLeft];
        const Vector3 side{1.f, 0.f, 0.f};
        // The feathered thigh.
        tube(plumage, {{hip + Vector3(0.f, 0.006f, 0.f), 0.0150f, 0.0190f}, {mix(hip, ankle, 0.18f), 0.0148f, 0.0185f}, {mix(hip, ankle, 0.36f), 0.0120f, 0.0150f}, {mix(hip, ankle, 0.52f), 0.0085f, 0.0105f}, {mix(hip, ankle, 0.64f), 0.0055f, 0.0066f}, {mix(hip, ankle, 0.70f), 0.0024f, 0.0030f}},
             fine.small, side, [](float) { return on(Rig::TibiaLeft); }, [](float, float) { return kWhite; });

        const auto skinColor = [](float, float a) { return times(kLeg, 0.95f + 0.07f * std::sin(a)); };
        tube(bare, {{mix(hip, ankle, 0.50f), 0.0031f, 0.0036f}, {mix(hip, ankle, 0.82f), 0.0030f, 0.0036f}, {mix(hip, ankle, 0.94f), 0.0042f, 0.0050f}, {ankle, 0.0046f, 0.0056f}, {mix(ankle, foot, 0.10f), 0.0036f, 0.0048f}, {mix(ankle, foot, 0.5f), 0.0028f, 0.0040f}, {mix(ankle, foot, 0.88f), 0.0031f, 0.0043f}, {mix(ankle, foot, 1.02f), 0.0042f, 0.0046f}, {mix(ankle, foot, 1.10f), 0.0008f, 0.0008f}},
             fine.small, side, [](float t) { return t < 0.32f ? on(Rig::TibiaLeft) : t < 0.44f ? between(Rig::TibiaLeft, Rig::TarsusLeft, 0.5f) : on(Rig::TarsusLeft); }, skinColor);

        // Three toes with webs between them, and the small one behind.
        const float ground = foot.y - 0.008f;
        constexpr std::array<float, 3> toward{-20.f, 2.f, 24.f}, length{0.041f, 0.050f, 0.046f};
        const auto along = [&](float angle, float reach, float high) { return Vector3{foot.x + std::sin(degrees(angle)) * reach, ground + high, foot.z + std::cos(degrees(angle)) * reach}; };
        const Hold h = on(Rig::FootLeft);
        for (size_t k = 0; k < 3; ++k) {
            const float a = toward[k], l = length[k];
            tube(bare, {{along(a, -0.001f, 0.0065f), 0.0030f, 0.0034f}, {along(a, 0.30f * l, 0.0040f), 0.0026f, 0.0028f}, {along(a, 0.62f * l, 0.0030f), 0.0023f, 0.0024f}, {along(a, 0.90f * l, 0.0025f), 0.0020f, 0.0021f}, {along(a, 0.97f * l, 0.0027f), 0.0013f, 0.0014f}, {along(a, 1.07f * l, 0.0020f), 0.0009f, 0.0010f}, {along(a, 1.15f * l, 0.0006f), 0.0002f, 0.0002f}},
                 fine.small / 2 + 2, side, [&](float) { return h; }, [&](float t, float angle) { return t > 0.80f ? kClaw : skinColor(t, angle); });
        }
        for (size_t k = 0; k < 2; ++k) {
            for (const bool top : {true, false}) {
                const int across = fine.small / 2 + 1;
                sheet(bare, 4, across, false, top, [&](int i, int j) {
                    const float t = static_cast<float>(i) / 4.f, v = static_cast<float>(j) / static_cast<float>(across);
                    const float reach = mix(length[k], length[k + 1], v) * (0.90f - 0.30f * v * (1.f - v)) * t;
                    return Vertex{along(mix(toward[k + 1], toward[k], v), reach, mix(0.0052f, 0.0022f, t) + (top ? 0.0004f : -0.0004f)), times(kLeg, 1.06f), h};
                });
            }
        }
        tube(bare, {{along(0.f, -0.002f, 0.0100f), 0.0020f, 0.0020f}, {along(-8.f, -0.009f, 0.0080f), 0.0015f, 0.0015f}, {along(-8.f, -0.0125f, 0.0066f), 0.0009f, 0.0009f}, {along(-8.f, -0.0150f, 0.0052f), 0.0002f, 0.0002f}},
             fine.small / 2 + 2, side, [&](float) { return h; }, [&](float t, float a) { return t > 0.6f ? kClaw : skinColor(t, a); });
    }

    // ------------------------------------------------------------------ into geometry

    std::shared_ptr<BufferGeometry> geometryOf(const Skin& s) {

        std::vector<float> position, normal, color, bone, weight;
        for (size_t v = 0; v < s.position.size(); ++v) {
            const auto &p = s.position[v], &n = s.normal[v];
            const auto& c = s.color[v];
            position.insert(position.end(), {p.x, p.y, p.z});
            normal.insert(normal.end(), {n.x, n.y, n.z});
            color.insert(color.end(), {c.r, c.g, c.b});
            float all = 0.f;
            for (const auto& [b, w] : s.hold[v]) all += w;
            for (const auto& [b, w] : s.hold[v]) bone.push_back(static_cast<float>(w > 0.f ? b : 0)), weight.push_back(w / all);
        }
        auto g = BufferGeometry::create();
        g->setAttribute("position", FloatBufferAttribute::create(std::move(position), 3));
        g->setAttribute("normal", FloatBufferAttribute::create(std::move(normal), 3));
        g->setAttribute("color", FloatBufferAttribute::create(std::move(color), 3));
        g->setAttribute("skinIndex", FloatBufferAttribute::create(std::move(bone), 4));
        g->setAttribute("skinWeight", FloatBufferAttribute::create(std::move(weight), 4));
        g->setIndex(s.index);
        return g;
    }

    // In as few triangles as stay within `off` of it: at rest, standing with the wings folded, and in the upstroke.
    std::shared_ptr<BufferGeometry> thinned(const Skin& s, const Rig& rig, float off) {

        const auto whole = geometryOf(s);
        const auto posed = whole->clone();
        BirdPose standing, rising;
        standing.flapWeight = 0.f, standing.perchFold = 1.f, standing.legExtend = 1.f, standing.tailSpread = 0.f;
        rising.cyclePos = 0.72f;
        for (const auto& pose : {standing, rising}) {
            const auto bones = poseGull(rig, pose, gullKinematics());
            std::vector<float> position, normal;
            for (size_t v = 0; v < s.position.size(); ++v) {
                Vector3 p, n;
                float all = 0.f;
                for (const auto& [b, w] : s.hold[v]) all += w;
                for (const auto& [b, w] : s.hold[v]) {
                    if (w <= 0.f) continue;
                    const auto bone = static_cast<size_t>(b);
                    p += (s.position[v] - rig.rest[bone]).applyMatrix4(bones[bone]) * (w / all);
                    n += Vector3(s.normal[v]).transformDirection(bones[bone]) * (w / all);
                }
                n = unit(n);
                position.insert(position.end(), {p.x, p.y, p.z});
                normal.insert(normal.end(), {n.x, n.y, n.z});
            }
            posed->getOrCreateMorphAttribute("position")->emplace_back(FloatBufferAttribute::create(std::move(position), 3));
            posed->getOrCreateMorphAttribute("normal")->emplace_back(FloatBufferAttribute::create(std::move(normal), 3));
        }
        whole->setIndex(thinnedIndex(*posed, off));
        return thinGeometry(*whole, 0.f);// without the vertices that are left over
    }

}// namespace

Vector3 fauna::gullTrunkNormal(float z, float angle) {

    const auto at = [&](float zz, float a) { return gullTrunk(zz, a); };
    return unit(cross(at(z + 0.002f, angle) - at(z - 0.002f, angle), at(z, angle + 0.03f) - at(z, angle - 0.03f)));
}

Vector3 fauna::gullTrunk(float z, float angle, float out) {

    const float c = std::cos(angle);
    const Vector3 p{kWidth(z) * std::sin(angle), kMiddle(z) + (c > 0.f ? kAbove(z) : kBelow(z)) * c, z};
    return out == 0.f ? p : p + gullTrunkNormal(z, angle) * out;
}

std::shared_ptr<const GullBody> fauna::makeGullBody() {

    auto body = std::make_shared<GullBody>();
    body->rig = makeGullRig();
    const Rig& rig = body->rig;
    for (size_t l = 0; l < kLevels.size(); ++l) {

        const Fineness& fine = kLevels[l];
        Skin feathers, round, bare;
        secondaries(feathers, rig, fine);
        primaries(feathers, rig, fine);
        arm(feathers, rig, fine);
        tail(feathers, rig, fine);
        scapulars(feathers, fine);
        eye(bare, fine);
        leg(bare, round, rig, fine);
        for (auto* skin : {&feathers, &round, &bare}) skin->mirror();
        trunk(round, fine);
        bill(bare, fine);

        auto& level = body->levels[l];
        level.made = (feathers.index.size() + round.index.size() + bare.index.size()) / 3;
        std::vector parts{thinned(feathers, rig, fine.feathers), thinned(round, rig, fine.round), thinned(bare, rig, fine.bare)};
        if (l == 0) {
            // Up close the bill, the eyes and the legs shine.
            level.bare = parts.back();
            parts.pop_back();
        }
        level.plumage = mergeBufferGeometries(parts);
        for (const auto& geometry : {level.plumage, level.bare}) {
            if (geometry) geometry->boundingSphere = Sphere({}, 0.80f);// whatever the wings do
        }
    }

    body->plumage = MeshStandardMaterial::create();
    body->plumage->vertexColors = true;
    body->plumage->roughness = 0.78f;
    body->bare = MeshStandardMaterial::create();
    body->bare->vertexColors = true;
    body->bare->roughness = 0.32f;
    return body;
}
