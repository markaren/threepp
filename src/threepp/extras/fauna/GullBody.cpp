// What the gull's two levels are made of: its large feathers, which are laid here, and the skin that is sculpted and baked in gull/.
// See Gull.hpp.

#include "threepp/extras/fauna/Gull.hpp"

#include "gull/Holds.hpp"
#include "gull/Shape.hpp"
#include "gull/Skin.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Sphere.hpp"
#include "threepp/textures/DataTexture.hpp"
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
using namespace threepp::fauna::gull;

// Lengths are in metres of a gull kGullLength long: z toward the bill, y up, x to its left. What it has two of is made for the left and mirrored.

namespace {

    using Rig = GullRig;

    float mix(float a, float b, float t) { return a + (b - a) * t; }
    Vector3 mix(const Vector3& a, const Vector3& b, float t) { return a + (b - a) * t; }
    float ramp(float from, float to, float x) { return math::smoothstep(from, to, x); }
    Vector3 cross(const Vector3& a, const Vector3& b) { return Vector3().crossVectors(a, b); }
    Vector3 unit(const Vector3& v, const Vector3& otherwise = {0.f, 1.f, 0.f}) { return fauna::detail::safeNormalized(v, otherwise); }
    float degrees(float a) { return math::degToRad(a); }
    // Always the same for the same number, in 0..1.
    float chance(int n) {
        const float s = std::sin(static_cast<float>(n) * 12.9898f + 4.1f) * 43758.547f;
        return s - std::floor(s);
    }

    const Color kWhite(0.86f, 0.865f, 0.87f), kGrey(0.31f, 0.345f, 0.39f), kBlack(0.014f, 0.014f, 0.016f);
    Color blend(const Color& a, const Color& b, float t) { return Color().lerpColors(a, b, std::clamp(t, 0.f, 1.f)); }
    Color times(Color c, float k) { return c.multiplyScalar(k); }

    // ------------------------------------------------------------------ the mesh

    struct Cards {
        std::vector<Vector3> position, normal;
        std::vector<Vector2> uv;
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
                uv.push_back(uv[v]);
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
        Vector2 uv;// on the picture of a vane
    };

    // A surface of rows and columns: its front is where row x column points, or the other side of it. `closed`: the last column is the first.
    void sheet(Cards& skin, int rows, int columns, bool closed, bool turned, const std::function<Vertex(int, int)>& vertex) {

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
                skin.uv.push_back(p.uv);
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
        int vane, vaneAcross;    // of a flight feather
        int covert, covertAcross;// of the small ones
        bool allCoverts;
        float off;// m, how far thinning may move them
    };
    constexpr std::array<Fineness, 2> kLevels{{{16, 4, 7, 2, true, 0.00012f}, {6, 2, 4, 2, false, 0.0007f}}};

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

    void feather(Cards& skin, const Feather& f, int rows, int across, bool above, bool below) {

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
                return Vertex{at(t + bow, v, top ? 1.f : -1.f), f.paint(t + border, v, top), f.hold(t), onVane(t + bow, v)};
            });
        }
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

    // How far the tip of a flight feather hangs, of its length.
    float flightDroop(int i) {
        return i < Rig::arm ? 0.060f : mix(0.045f, 0.020f, static_cast<float>(i - Rig::arm) / 9.f);
    }

    // The feathers of the arm never part: they are one sheet that gathers when the wing folds.
    void secondaries(Cards& skin, const Rig& rig, const Fineness& fine) {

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
                return Vertex{p, c, between(on(Rig::WingLeft + a), on(Rig::WingLeft + a + 1), std::clamp(f, 0.f, 1.f)), onVane(t, v)};
            });
        }
    }

    void primaries(Cards& skin, const Rig& rig, const Fineness& fine) {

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
            f.paint = [=](float t, float, bool top) {
                if (t > p.tip || (t > p.mirrorFrom && t < p.mirrorTo)) return kWhite;
                if (t > p.black) return top ? kBlack : times(kBlack, 1.6f);
                return top ? times(kGrey, shade) : blend(kWhite, kGrey, 0.30f);
            };
            feather(skin, f, fine.vane, fine.vaneAcross, true, true);
        }
    }

    // ------------------------------------------------------------------ what covers the arm

    // Rows of coverts over the arm, from the hind one forward: each lies over the one behind it. A row is one sheet that its
    // feathers show in, so that it gathers when the wing folds, and no edge stands off to throw a shadow.
    void coverts(Cards& skin, const Rig& rig, const Fineness& fine) {

        const float line = rig.rest[Rig::WingLeft].y;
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
                    c.from.z = std::min(c.from.z, armFront(c.from.x) - 0.004f);
                    c.from.y = line + armSide(c.from.x, (armFront(c.from.x) - c.from.z) / (armFront(c.from.x) - armBehind(c.from.x)), side) - side * 0.0008f;
                    c.begins = q.base.distanceTo(Vector3(c.from.x, q.base.y, c.from.z));
                    c.hangs = side * 0.045f * c.length;
                    // It ends just inside what is under it.
                    c.to = c.from + d * c.length;
                    auto& lies = below[static_cast<size_t>(i)];
                    const float hull = side * (line + armSide(c.to.x, (armFront(c.to.x) - c.to.z) / (armFront(c.to.x) - armBehind(c.to.x)), side));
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
                    return Vertex{p, c, between(held(a, one), held(a + 1, other), std::clamp(f, 0.f, 1.f)), onVane(t, v)};
                });
            }
        }
    }

    void tail(Cards& skin, const Rig& rig, const Fineness& fine) {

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
            f.paint = [](float, float, bool top) { return top ? kWhite : times(kWhite, 0.96f); };
            feather(skin, f, fine.vane, fine.vaneAcross, true, true);
        }
    }

    // The feathers of the shoulder: over the back, and over the upper edge of the folded wing.
    void scapulars(Cards& skin, const Fineness& fine) {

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
                f.paint = [=](float, float, bool) { return times(kGrey, shade); };
                feather(skin, f, fine.covert, fine.covertAcross, true, false);
            }
        }
    }

    // ------------------------------------------------------------------ into geometry

    std::shared_ptr<BufferGeometry> geometryOf(const Cards& s) {

        std::vector<float> position, normal, uv, color, bone, weight;
        for (size_t v = 0; v < s.position.size(); ++v) {
            const auto &p = s.position[v], &n = s.normal[v];
            const Color c = times(s.color[v], kVaneWhite);
            position.insert(position.end(), {p.x, p.y, p.z});
            normal.insert(normal.end(), {n.x, n.y, n.z});
            uv.insert(uv.end(), {s.uv[v].x, s.uv[v].y});
            color.insert(color.end(), {c.r, c.g, c.b});
            float all = 0.f;
            for (const auto& [b, w] : s.hold[v]) all += w;
            for (const auto& [b, w] : s.hold[v]) bone.push_back(static_cast<float>(w > 0.f ? b : 0)), weight.push_back(w / all);
        }
        auto g = BufferGeometry::create();
        g->setAttribute("position", FloatBufferAttribute::create(std::move(position), 3));
        g->setAttribute("normal", FloatBufferAttribute::create(std::move(normal), 3));
        g->setAttribute("uv", FloatBufferAttribute::create(std::move(uv), 2));
        g->setAttribute("color", FloatBufferAttribute::create(std::move(color), 3));
        g->setAttribute("skinIndex", FloatBufferAttribute::create(std::move(bone), 4));
        g->setAttribute("skinWeight", FloatBufferAttribute::create(std::move(weight), 4));
        g->setIndex(s.index);
        return g;
    }

}// namespace

std::shared_ptr<const GullBody> fauna::makeGullBody() {

    auto body = std::make_shared<GullBody>();
    body->rig = makeGullRig();
    const Rig& rig = body->rig;
    const auto skin = makeSkin(rig);
    for (size_t l = 0; l < kLevels.size(); ++l) {

        const Fineness& fine = kLevels[l];
        Cards cards;
        secondaries(cards, rig, fine);
        primaries(cards, rig, fine);
        coverts(cards, rig, fine);
        for (auto& p : cards.position) p.y -= armSunk(p.x);
        tail(cards, rig, fine);
        scapulars(cards, fine);
        cards.mirror();
        const auto all = geometryOf(cards);
        all->setIndex(thinnedInPoses(*all, rig, fine.off));
        const auto feathers = thinGeometry(*all, 0.f);// without the vertices that are left over

        // The skin has its colours from the picture alone.
        const auto& bare = skin.levels[l];
        bare->setAttribute("color", FloatBufferAttribute::create(std::vector<float>(bare->getAttribute<float>("position")->array().size(), 1.f), 3));

        auto& level = body->levels[l];
        level.made = skin.made + cards.index.size() / 3;
        level.geometry = mergeBufferGeometries(std::vector{feathers, bare});
        level.geometry->boundingSphere = Sphere({}, 0.80f);// whatever the wings do
    }

    body->material = MeshStandardMaterial::create();
    body->material->vertexColors = true;
    body->material->map = skin.colour, body->material->normalMap = skin.normals;
    body->material->aoMap = body->material->roughnessMap = skin.surface;
    body->material->roughness = 1.f;
    return body;
}
