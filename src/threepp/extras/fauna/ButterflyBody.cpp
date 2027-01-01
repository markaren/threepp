// The pieces of each butterfly: four wings cut to the traced outlines, and a furred body with antennae, legs and tongue.
// Lengths below are in millimetres, of a butterfly with a forewing of 30, and scaled to the species.

#include "threepp/extras/fauna/Butterfly.hpp"

#include "butterfly/Art.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/ShapeUtils.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <utility>

using namespace threepp;
using namespace threepp::fauna;
using namespace threepp::fauna::butterfly;

namespace {

    constexpr float kMm = 0.001f;
    constexpr float kPi = 3.14159265358979f;
    constexpr int kAtlas = 1024;

    constexpr float kHingeX = 0.8f, kHingeY = 1.0f;// where the wings turn, mm from the middle of the thorax
    constexpr float kLayer = 0.12f;                // the forewing this far over the middle, the hind wing this far under
    constexpr float kCamber = 0.04f;               // how far the tips hang, of the wing's length
    constexpr float kStand = 5.4f;                 // the thorax over the feet
    const Vector3 kMouth{0.f, -0.9f, 3.8f};

    // A closed run of points smoothed (a centripetal spline through them), about `count` of them.
    std::vector<Vector2> smoothed(const std::vector<Vector2>& in, int count) {
        const auto n = static_cast<int>(in.size());
        float round = 0.f;
        for (int i = 0; i < n; ++i) round += in[i].distanceTo(in[(i + 1) % n]);
        const float step = round / static_cast<float>(count);

        std::vector<Vector2> out;
        for (int i = 0; i < n; ++i) {
            const Vector2 p0 = in[(i + n - 1) % n], p1 = in[i], p2 = in[(i + 1) % n], p3 = in[(i + 2) % n];
            const float t1 = std::sqrt(std::max(p0.distanceTo(p1), 1e-4f));
            const float t2 = t1 + std::sqrt(std::max(p1.distanceTo(p2), 1e-4f));
            const float t3 = t2 + std::sqrt(std::max(p2.distanceTo(p3), 1e-4f));
            const int pieces = std::max(1, static_cast<int>(std::round(p1.distanceTo(p2) / step)));
            const auto mix = [](const Vector2& a, const Vector2& b, float ta, float tb, float t) {
                const float w = (t - ta) / (tb - ta);
                return Vector2(a.x + (b.x - a.x) * w, a.y + (b.y - a.y) * w);
            };
            for (int k = 0; k < pieces; ++k) {
                const float t = t1 + (t2 - t1) * static_cast<float>(k) / static_cast<float>(pieces);
                const Vector2 a1 = mix(p0, p1, 0.f, t1, t), a2 = mix(p1, p2, t1, t2, t), a3 = mix(p2, p3, t2, t3, t);
                const Vector2 b1 = mix(a1, a2, 0.f, t2, t), b2 = mix(a2, a3, t1, t3, t);
                out.push_back(mix(b1, b2, t1, t2, t));
            }
        }
        return out;
    }

    // Triangles with no edge longer than `longest`: edges over it are halved, the same from both their sides.
    void refine(std::vector<Vector2>& points, std::vector<std::array<unsigned int, 3>>& triangles, float longest) {
        for (int pass = 0; pass < 6; ++pass) {
            std::map<std::pair<unsigned int, unsigned int>, unsigned int> halves;
            const auto half = [&](unsigned int a, unsigned int b) -> int {
                if (points[a].distanceTo(points[b]) <= longest) return -1;
                const auto key = std::minmax(a, b);
                const auto found = halves.find(key);
                if (found != halves.end()) return static_cast<int>(found->second);
                const auto at = static_cast<unsigned int>(points.size());
                points.emplace_back(0.5f * (points[a].x + points[b].x), 0.5f * (points[a].y + points[b].y));
                halves.emplace(key, at);
                return static_cast<int>(at);
            };

            std::vector<std::array<unsigned int, 3>> next;
            bool split = false;
            for (auto t : triangles) {
                std::array<int, 3> m{half(t[0], t[1]), half(t[1], t[2]), half(t[2], t[0])};
                const int cuts = (m[0] >= 0) + (m[1] >= 0) + (m[2] >= 0);
                if (cuts == 0) {
                    next.push_back(t);
                    continue;
                }
                split = true;
                // Turned so that the first edge is cut, and with two cuts the second too.
                while (cuts < 3 && !(m[0] >= 0 && (cuts == 1 || m[1] >= 0))) {
                    t = {t[1], t[2], t[0]};
                    m = {m[1], m[2], m[0]};
                }
                const auto a = t[0], b = t[1], c = t[2];
                const auto ab = static_cast<unsigned int>(m[0]), bc = static_cast<unsigned int>(m[1]), ca = static_cast<unsigned int>(m[2]);
                if (cuts == 1) {
                    next.push_back({a, ab, c});
                    next.push_back({ab, b, c});
                } else if (cuts == 2) {
                    next.push_back({ab, b, bc});
                    next.push_back({a, ab, bc});
                    next.push_back({a, bc, c});
                } else {
                    next.push_back({a, ab, ca});
                    next.push_back({ab, b, bc});
                    next.push_back({ca, bc, c});
                    next.push_back({ab, bc, ca});
                }
            }
            triangles = std::move(next);
            if (!split) break;
        }
    }

    // One wing with its two faces. `side` is +1 for the left one, -1 for the right; the points come out about the hinge.
    std::shared_ptr<BufferGeometry> wingOf(const Art& art, bool hind, float side, float length) {

        const Wing& wing = hind ? art.hind : art.fore;
        std::vector<Vector2> outline;// u out from the middle, v forward, mm
        for (const P& p : wing.outline) outline.emplace_back((p.x - art.middle.x) / art.perMm, (art.middle.y - p.y) / art.perMm);
        auto contour = smoothed(outline, 96);

        std::vector<std::vector<Vector2>> holes;
        const auto faces = shapeutils::triangulateShape(contour, holes);
        std::vector<std::array<unsigned int, 3>> triangles;
        for (const auto& f : faces) triangles.push_back({f[0], f[1], f[2]});
        refine(contour, triangles, length / 7.f);

        const auto count = static_cast<unsigned int>(contour.size());
        std::vector<float> position, normal, uv;
        std::vector<unsigned int> index;
        const float droop = kCamber / length;
        for (int under = 0; under < 2; ++under) {
            for (const Vector2& c : contour) {
                const float x = side * (c.x - kHingeX), z = c.y;
                const float y = -droop * (x * x + z * z) - (under ? 0.06f : 0.f);
                position.insert(position.end(), {x * kMm, y * kMm, z * kMm});
                Vector3 n(2.f * droop * x, 1.f, 2.f * droop * z);
                n.normalize();
                if (under) n.negate();
                normal.insert(normal.end(), {n.x, n.y, n.z});
                const P photo{art.middle.x + c.x * art.perMm, art.middle.y - c.y * art.perMm};
                const P at = atlas(art, hind, under != 0, photo);
                uv.insert(uv.end(), {at.x, at.y});
            }
        }
        for (auto t : triangles) {
            const auto x = [&](int k) { return position[3 * t[k]]; };
            const auto z = [&](int k) { return position[3 * t[k] + 2]; };
            if ((z(1) - z(0)) * (x(2) - x(0)) - (x(1) - x(0)) * (z(2) - z(0)) < 0.f) std::swap(t[1], t[2]);// face up
            index.insert(index.end(), {t[0], t[1], t[2]});
            index.insert(index.end(), {t[0] + count, t[2] + count, t[1] + count});
        }

        auto g = BufferGeometry::create();
        g->setIndex(index);
        g->setAttribute("position", FloatBufferAttribute::create(position, 3));
        g->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
        g->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        g->computeBoundingSphere();
        return g;
    }

    Color colourOf(std::uint32_t hex) { return Color().setHex(hex, ColorSpace::sRGB); }

    struct Mesher {
        float scale;// from mm of the 30 mm butterfly to metres
        std::vector<float> position, normal, colour;
        std::vector<unsigned int> index;

        unsigned int put(const Vector3& p, const Vector3& n, const Color& c) {
            const auto at = static_cast<unsigned int>(position.size() / 3);
            position.insert(position.end(), {p.x * scale, p.y * scale, p.z * scale});
            normal.insert(normal.end(), {n.x, n.y, n.z});
            colour.insert(colour.end(), {c.r, c.g, c.b});
            return at;
        }

        // Rings of points joined up; each ring has `sides` of them.
        void weave(unsigned int first, int rings, int sides) {
            for (int r = 0; r + 1 < rings; ++r) {
                for (int s = 0; s < sides; ++s) {
                    const unsigned int a = first + r * sides + s, b = first + r * sides + (s + 1) % sides;
                    index.insert(index.end(), {a, b, a + sides, b, b + sides, a + sides});
                }
            }
        }

        template<class Paint>
        void ellipsoid(const Vector3& middle, const Vector3& half, int sides, int rings, Paint&& paint) {
            const auto first = static_cast<unsigned int>(position.size() / 3);
            for (int r = 0; r <= rings; ++r) {
                const float lat = kPi * (static_cast<float>(r) / static_cast<float>(rings) - 0.5f);
                for (int s = 0; s < sides; ++s) {
                    const float lon = 2.f * kPi * static_cast<float>(s) / static_cast<float>(sides);
                    const Vector3 d(std::cos(lat) * std::cos(lon), std::cos(lat) * std::sin(lon), std::sin(lat));
                    Vector3 n(d.x / half.x, d.y / half.y, d.z / half.z);
                    n.normalize();
                    put(Vector3(middle.x + d.x * half.x, middle.y + d.y * half.y, middle.z + d.z * half.z), n, paint(d));
                }
            }
            weave(first, rings + 1, sides);
        }

        // Round the path, as thick as `radius` says at each of its points, closed at both ends.
        template<class Paint>
        void tube(const std::vector<Vector3>& path, const std::vector<float>& radius, int sides, Paint&& paint) {
            const auto first = static_cast<unsigned int>(position.size() / 3);
            const auto n = static_cast<int>(path.size());
            Vector3 across;
            for (int i = 0; i < n; ++i) {
                Vector3 along = (path[std::min(i + 1, n - 1)] - path[std::max(i - 1, 0)]);
                along.normalize();
                if (i == 0) across = std::abs(along.y) < 0.9f ? Vector3(0, 1, 0) : Vector3(1, 0, 0);
                across -= along * across.dot(along);
                across.normalize();
                Vector3 other = along;
                other.cross(across);
                for (int s = 0; s < sides; ++s) {
                    const float a = 2.f * kPi * static_cast<float>(s) / static_cast<float>(sides);
                    const Vector3 out = across * std::cos(a) + other * std::sin(a);
                    put(path[i] + out * radius[i], out, paint(i, out));
                }
            }
            weave(first, n, sides);
            for (const int end : {0, n - 1}) {
                Vector3 along = path[end] - path[end == 0 ? 1 : n - 2];
                along.normalize();
                const auto point = put(path[end] + along * (0.6f * radius[end]), along, paint(end, along));
                for (int s = 0; s < sides; ++s) {
                    const unsigned int a = first + end * sides + s, b = first + end * sides + (s + 1) % sides;
                    if (end == 0) {
                        index.insert(index.end(), {point, b, a});
                    } else {
                        index.insert(index.end(), {point, a, b});
                    }
                }
            }
        }

        void hair(const Vector3& root, const Vector3& out, float length, float width, const Color& c) {
            Vector3 way = out;
            way.normalize();
            Vector3 across = way;
            across.cross(std::abs(way.y) < 0.9f ? Vector3(0, 1, 0) : Vector3(1, 0, 0));
            across.normalize();
            const auto a = put(root + across * (0.5f * width), way, c);
            const auto b = put(root - across * (0.5f * width), way, c);
            const auto t = put(root + way * length, way, c);
            index.insert(index.end(), {a, b, t});
        }

        std::shared_ptr<BufferGeometry> make() const {
            auto g = BufferGeometry::create();
            g->setIndex(index);
            g->setAttribute("position", FloatBufferAttribute::create(position, 3));
            g->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
            g->setAttribute("color", FloatBufferAttribute::create(colour, 3));
            g->computeBoundingSphere();
            return g;
        }
    };

    std::vector<Vector3> curve(const Vector3& a, const Vector3& bend, const Vector3& b, int steps) {
        std::vector<Vector3> out;
        for (int i = 0; i <= steps; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(steps), u = 1.f - t;
            out.push_back(a * (u * u) + bend * (2.f * u * t) + b * (t * t));
        }
        return out;
    }

    // Head, thorax, abdomen, antennae, the rolled tongue and the fur.
    std::shared_ptr<BufferGeometry> trunkOf(const Coat& coat, float scale, std::uint64_t seed) {

        Mesher m{scale};
        math::Rng rng(seed);
        const Color body = colourOf(coat.body), fur = colourOf(coat.fur), side = colourOf(coat.side);
        const Color eye = colourOf(0x160e0a), dark = colourOf(0x18120c);
        const auto shade = [&](Color c) { return c.multiplyScalar(rng.nextFloat(0.75f, 1.2f)); };

        m.ellipsoid({0.f, 0.f, 0.3f}, {1.8f, 1.9f, 3.2f}, 14, 10, [&](const Vector3& d) { return shade(d.y < -0.4f ? Color(body).lerp(fur, 0.5f) : body); });
        m.ellipsoid({0.f, 0.3f, 3.3f}, {1.35f, 1.35f, 1.25f}, 12, 8, [&](const Vector3&) { return shade(body); });
        for (const float s : {1.f, -1.f}) {
            m.ellipsoid({1.02f * s, 0.3f, 3.5f}, {0.72f, 0.82f, 0.78f}, 10, 8, [&](const Vector3&) { return eye; });
        }

        // The abdomen, in rings that a striped one shows along its sides.
        std::vector<Vector3> back;
        std::vector<float> thick;
        const std::vector<Vector3> spine{{0.f, -0.25f, -2.0f}, {0.f, -0.5f, -4.5f}, {0.f, -0.75f, -7.0f}, {0.f, -1.05f, -9.5f}, {0.f, -1.35f, -11.6f}, {0.f, -1.55f, -12.8f}};
        const std::vector<float> girth{1.25f, 1.6f, 1.55f, 1.25f, 0.8f, 0.3f};
        for (size_t i = 0; i + 1 < spine.size(); ++i) {
            for (int k = 0; k < 3; ++k) {
                const float t = static_cast<float>(k) / 3.f;
                back.push_back(spine[i] * (1.f - t) + spine[i + 1] * t);
                thick.push_back((girth[i] * (1.f - t) + girth[i + 1] * t) * (k == 0 ? 0.93f : 1.f));
            }
        }
        back.push_back(spine.back());
        thick.push_back(girth.back());
        m.tube(back, thick, 14, [&](int i, const Vector3& out) {
            Color c = i % 3 == 0 ? Color(body).lerp(fur, 0.35f) : body;
            if (out.y < -0.5f) c.lerp(fur, 0.55f);
            if (coat.striped && std::abs(out.x) > 0.6f && out.y < 0.55f && out.y > -0.75f) c = side;
            return shade(c);
        });

        for (const float s : {1.f, -1.f}) {
            m.tube(curve({0.4f * s, -0.35f, 4.1f}, {0.55f * s, -0.45f, 5.4f}, {0.65f * s, 0.35f, 6.1f}, 5), {0.42f, 0.38f, 0.32f, 0.26f, 0.2f, 0.13f}, 6,
                   [&](int, const Vector3& out) { return shade(out.y > 0.f ? body : fur); });

            // Antennae, each ending in a club.
            const auto feeler = curve({0.55f * s, 1.25f, 3.9f}, {2.4f * s, 5.2f, 7.2f}, {7.0f * s, 6.4f, 14.2f}, 24);
            std::vector<float> width(feeler.size(), 0.13f);
            const float club[]{0.17f, 0.24f, 0.34f, 0.40f, 0.40f, 0.33f, 0.2f};
            for (size_t k = 0; k < std::size(club); ++k) width[width.size() - std::size(club) + k] = club[k];
            m.tube(feeler, width, 6, [&](int i, const Vector3&) {
                if (i >= 23) return colourOf(coat.fur);
                return i % 3 == 0 && i < 18 ? Color(dark).lerp(fur, 0.5f) : dark;
            });
        }

        // The tongue, rolled like a watch spring under the head.
        {
            std::vector<Vector3> roll;
            std::vector<float> width;
            for (int i = 0; i <= 44; ++i) {
                const float t = static_cast<float>(i) / 44.f, a = 4.2f * kPi * t, r = 0.95f - 0.68f * t;
                roll.emplace_back(0.f, -1.55f + r * std::cos(a), 4.05f + r * std::sin(a));
                width.push_back(0.13f - 0.05f * t);
            }
            m.tube(roll, width, 5, [&](int, const Vector3&) { return dark; });
        }

        // Fur: long on the thorax and the head, short at the root of the abdomen.
        const auto tuft = [&](const Vector3& middle, const Vector3& half, int n, float length, float low) {
            for (int i = 0; i < n; ++i) {
                const float z = rng.nextFloat(-1.f, 1.f), a = rng.nextFloat(0.f, 2.f * kPi), r = std::sqrt(std::max(0.f, 1.f - z * z));
                const Vector3 d(r * std::cos(a), r * std::sin(a), z);
                if (d.y < low) continue;
                const Vector3 at(middle.x + d.x * half.x, middle.y + d.y * half.y, middle.z + d.z * half.z);
                Vector3 out(d.x / half.x, d.y / half.y, d.z / half.z);
                out.normalize();
                out.z -= 0.8f;// lying back
                Color c = Color(fur).lerp(body, rng.nextFloat(0.f, 0.6f));
                m.hair(at, out, length * rng.nextFloat(0.5f, 1.2f), 0.16f, shade(c));
            }
        };
        tuft({0.f, 0.f, 0.3f}, {1.7f, 1.8f, 3.0f}, 420, 1.7f, -1.f);
        tuft({0.f, 0.35f, 3.2f}, {1.25f, 1.25f, 1.15f}, 90, 1.0f, 0.1f);
        tuft({0.f, -0.35f, -3.6f}, {1.45f, 1.45f, 2.2f}, 150, 1.0f, -1.f);
        return m.make();
    }

    std::shared_ptr<BufferGeometry> legsOf(const Coat& coat, float scale, bool down) {

        Mesher m{scale};
        const Color skin = colourOf(coat.body).lerp(colourOf(coat.fur), 0.3f), tip = colourOf(coat.body);
        const auto paint = [&](int i, const Vector3&) { return i < 2 ? skin : tip; };
        for (const float s : {1.f, -1.f}) {
            for (int leg = 0; leg < 3; ++leg) {
                const float z = leg == 0 ? 1.7f : leg == 1 ? 0.5f : -0.7f;
                const float reach = leg == 0 ? 2.6f : leg == 1 ? 0.3f : -2.6f;
                const Vector3 hip(0.75f * s, -1.3f, z);
                std::vector<Vector3> path;
                if (leg == 0 && coat.fourLegged) {
                    // The brush-footed hold the front pair up against the breast.
                    path = {hip, {1.5f * s, -2.4f, z + 1.2f}, {1.0f * s, -2.7f, z + 0.3f}, {0.8f * s, -2.2f, z + 1.0f}};
                } else if (down) {
                    path = {hip, {2.7f * s, -1.5f, z + 0.45f * reach}, {3.7f * s, -4.4f, z + 0.85f * reach}, {4.6f * s, -kStand, z + 1.15f * reach}};
                } else {
                    path = {hip, {1.7f * s, -2.3f, z - 0.7f}, {1.3f * s, -2.4f, z - 2.4f}, {1.1f * s, -2.6f, z - 4.0f}};
                }
                m.tube(path, {0.27f, 0.2f, 0.13f, 0.09f}, 5, paint);
            }
        }
        return m.make();
    }

    // The tongue let out, from the mouth down to what is under the head.
    std::shared_ptr<BufferGeometry> tongueOf(float scale) {

        Mesher m{scale};
        const Color dark = colourOf(0x1c150e);
        const Vector3 end = Vector3(0.f, -kStand - 0.2f, 7.0f) - kMouth;
        const auto path = curve({0.f, 0.f, 0.f}, {0.f, -0.2f, 3.4f}, end, 16);
        std::vector<float> width;
        for (size_t i = 0; i < path.size(); ++i) width.push_back(0.14f - 0.06f * static_cast<float>(i) / static_cast<float>(path.size() - 1));
        m.tube(path, width, 5, [&](int, const Vector3&) { return dark; });
        return m.make();
    }

    std::shared_ptr<const ButterflyBody> make(ButterflySpecies species) {

        const Art art = butterfly::art(species);
        auto body = std::make_shared<ButterflyBody>();

        float length = 0.f;// the forewing's, from the hinge
        for (const P& p : art.fore.outline) {
            length = std::max(length, std::hypot((p.x - art.middle.x) / art.perMm - kHingeX, (art.middle.y - p.y) / art.perMm));
        }
        const float size = length / 30.f;

        auto texture = DataTexture::create(ImageData{paint(art, kAtlas)}, kAtlas, kAtlas);
        texgen::finishTexture(texture, true, false, 8);
        auto wings = MeshStandardMaterial::create();
        wings->map = texture;
        wings->roughness = 0.78f;
        wings->metalness = 0.f;

        auto skin = MeshStandardMaterial::create();
        skin->vertexColors = true;
        skin->roughness = 0.7f;
        skin->side = Side::Double;

        const float scale = size * kMm;
        body->geometry[ButterflyBody::ForeLeft] = wingOf(art, false, 1.f, length);
        body->geometry[ButterflyBody::ForeRight] = wingOf(art, false, -1.f, length);
        body->geometry[ButterflyBody::HindLeft] = wingOf(art, true, 1.f, length);
        body->geometry[ButterflyBody::HindRight] = wingOf(art, true, -1.f, length);
        body->geometry[ButterflyBody::Trunk] = trunkOf(art.coat, scale, 17 + static_cast<std::uint64_t>(species));
        body->geometry[ButterflyBody::LegsDown] = legsOf(art.coat, scale, true);
        body->geometry[ButterflyBody::LegsUp] = legsOf(art.coat, scale, false);
        body->geometry[ButterflyBody::Proboscis] = tongueOf(scale);
        for (int i = 0; i < ButterflyBody::count; ++i) {
            body->material[i] = i <= ButterflyBody::HindRight ? std::static_pointer_cast<Material>(wings) : std::static_pointer_cast<Material>(skin);
        }

        for (int i = 0; i <= ButterflyBody::HindRight; ++i) {
            const float s = i % 2 == 0 ? 1.f : -1.f;
            body->pivot[i] = Vector3(s * kHingeX, kHingeY * size, 0.f) * kMm;
        }
        body->pivot[ButterflyBody::Proboscis] = kMouth * scale;
        body->stand = kStand * scale;
        return body;
    }

}// namespace

std::array<Matrix4, ButterflyBody::count> ButterflyBody::place(const ButterflyPose& pose) const {

    std::array<Matrix4, count> out;// identities
    Matrix4 turn;
    const float layer = kLayer * kMm * stand / (kStand * kMm);
    for (int i = ForeLeft; i <= HindRight; ++i) {
        const bool hind = i >= HindLeft;
        const float s = i % 2 == 0 ? 1.f : -1.f;
        auto& m = out[i];
        m.makeTranslation(pivot[i].x, pivot[i].y, pivot[i].z);
        m.multiply(turn.makeRotationZ(s * (hind ? pose.hindRaise : pose.raise)));
        m.multiply(turn.makeRotationY(-s * (hind ? pose.hindSweep : pose.sweep)));
        m.multiply(turn.makeRotationX(pose.twist * (hind ? 0.7f : 1.f)));
        m.multiply(turn.makeTranslation(0.f, hind ? -layer : layer, 0.f));
    }
    // Never scaled to nothing: a matrix of no size has no inverse, which some renderers want.
    if (pose.legs >= 0.5f) {
        out[LegsUp].makeScale(1e-4f, 1e-4f, 1e-4f);
    } else {
        out[LegsDown].makeScale(1e-4f, 1e-4f, 1e-4f);
    }
    const float tongue = std::max(std::min(pose.proboscis, 1.f), 1e-4f);
    out[Proboscis].makeTranslation(pivot[Proboscis].x, pivot[Proboscis].y, pivot[Proboscis].z);
    out[Proboscis].multiply(turn.makeScale(tongue, tongue, tongue));
    return out;
}

std::shared_ptr<const ButterflyBody> fauna::butterflyBody(ButterflySpecies species) {

    static std::mutex mutex;
    static std::array<std::weak_ptr<const ButterflyBody>, 7> kept;
    const std::scoped_lock lock(mutex);
    auto& slot = kept[static_cast<size_t>(species)];
    auto body = slot.lock();
    if (!body) slot = body = make(species);
    return body;
}
