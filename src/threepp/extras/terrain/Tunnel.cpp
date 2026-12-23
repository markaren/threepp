#include "threepp/extras/terrain/Tunnel.hpp"

#include "CorridorSurface.hpp"
#include "TunnelShape.hpp"
#include "TunnelSurfaces.hpp"

#include "threepp/extras/terrain/GroundGrain.hpp"
#include "threepp/lights/PointLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    constexpr float kFoot = 0.45f;     // the walls go on so far below the road
    constexpr float kBarrel = 4.6f;    // the lining is cast so far in from the edge of the roof
    constexpr float kEdge = 0.045f;    // cut off the corners of its rim
    constexpr float kPiece = 48.f;     // to a mesh, along the tunnel
    constexpr int kArc = 96;           // corners round what is cast
    constexpr float kRadiance = 1500.f;// of the lamps' glass

    const Color kCast{0.205f, 0.200f, 0.186f};

    // Triangles with a colour at each corner. They face the way their corners do.
    struct Skin: Surface {
        std::vector<float> colour;

        unsigned int put(const Vector3& p, const Vector3& n, float u, float v, const Color& c = Color(1.f, 1.f, 1.f)) {
            colour.insert(colour.end(), {c.r, c.g, c.b});
            return add(p, n, u, v);
        }

        void tri(unsigned int a, unsigned int b, unsigned int c) {
            const auto at = [&](const std::vector<float>& of, unsigned int i) { return Vector3(of[3 * i], of[3 * i + 1], of[3 * i + 2]); };
            Vector3 q = at(position, b) - at(position, a);
            q.cross(at(position, c) - at(position, a));
            if (q.lengthSq() < 1e-14f) return;
            if (q.dot(at(normal, a) + at(normal, b) + at(normal, c)) < 0.f) std::swap(b, c);
            face(a, b, c);
        }

        void four(unsigned int a, unsigned int b, unsigned int c, unsigned int d) {
            tri(a, b, c);
            tri(a, c, d);
        }

        void rod(const Vector3& a, const Vector3& b, float radius, int sides) {
            bar(*this, a, b, radius, radius, sides);
            colour.resize(position.size(), 1.f);
        }

        [[nodiscard]] std::shared_ptr<Mesh> made(const std::shared_ptr<Material>& material, const std::string& name) const {
            auto out = mesh(material, name);
            out->geometry()->setAttribute("color", FloatBufferAttribute::create(colour, 3));
            out->castShadow = true;
            return out;
        }
    };

    struct Axes {
        Vector3 o, a, b;
    };

    // A bar with a section of its own, given anticlockwise as seen with a to the right and b up, through all of `at`.
    void sweep(Skin& to, const std::vector<Axes>& at, const std::vector<Vector2>& section, const Color& colour, bool capped = true) {
        const std::size_t m = section.size();
        float across = 0;
        for (std::size_t e = 0; e < m; ++e) {
            const Vector2 &p = section[e], &q = section[(e + 1) % m];
            const float l = std::hypot(q.x - p.x, q.y - p.y), na = (q.y - p.y) / l, nb = (p.x - q.x) / l;
            std::array<unsigned int, 2> before{};
            float along = 0;
            for (std::size_t i = 0; i < at.size(); ++i) {
                if (i > 0) along += (at[i].o - at[i - 1].o).length();
                Vector3 n = at[i].a * na + at[i].b * nb;
                n.normalize();
                const std::array<unsigned int, 2> now{to.put(at[i].o + at[i].a * p.x + at[i].b * p.y, n, along, across, colour),
                                                      to.put(at[i].o + at[i].a * q.x + at[i].b * q.y, n, along, across + l, colour)};
                if (i > 0) to.four(before[0], before[1], now[1], now[0]);
                before = now;
            }
            across += l;
        }
        if (!capped) return;
        for (const bool end : {false, true}) {
            const Axes& f = end ? at.back() : at.front();
            Vector3 n = end ? at.back().o - at[at.size() - 2].o : at[0].o - at[1].o;
            n.normalize();
            std::vector<unsigned int> round;
            for (const auto& p : section) round.push_back(to.put(f.o + f.a * p.x + f.b * p.y, n, p.x, p.y, colour));
            for (std::size_t i = 1; i + 1 < m; ++i) to.tri(round[0], round[i], round[i + 1]);
        }
    }

    std::vector<Vector2> rectangle(float x0, float x1, float y0, float y1) { return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}; }

    std::shared_ptr<MeshStandardMaterial> plain(const Color& colour, float roughness, float metalness = 0.f) {
        auto m = MeshStandardMaterial::create();
        m->color = colour;
        m->roughness = roughness;
        m->metalness = metalness;
        m->vertexColors = true;
        return m;
    }

    // The middle of the road, measured along it. Before its first point and after its last it goes on straight.
    class Way {

    public:
        struct At {
            Vector3 p, along;// level
            Vector3 x, y;    // across the road's surface to the right, and up from it
        };

        Way(const std::vector<Vector3>& points, const std::vector<float>& bank): points_(points), bank_(bank) {
            s_.push_back(0.f);
            for (std::size_t i = 1; i < points.size(); ++i) s_.push_back(s_.back() + std::hypot(points[i].x - points[i - 1].x, points[i].z - points[i - 1].z));
            for (std::size_t i = 0; i < points.size(); ++i) {
                const Vector3 &a = points[i == 0 ? 0 : i - 1], &b = points[std::min(i + 1, points.size() - 1)];
                Vector3 t(b.x - a.x, 0, b.z - a.z);
                t.normalize();
                ways_.push_back(t);
            }
            bank_.resize(points.size(), 0.f);
        }

        [[nodiscard]] float length() const { return s_.back(); }

        [[nodiscard]] At at(float s) const {
            const auto next = std::upper_bound(s_.begin(), s_.end(), s) - s_.begin();
            const auto i = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(next, 1, static_cast<std::ptrdiff_t>(s_.size()) - 1));
            const float t = (s - s_[i - 1]) / std::max(s_[i] - s_[i - 1], 1e-6f), k = std::clamp(t, 0.f, 1.f);
            At out;
            out.p = points_[i - 1] + (points_[i] - points_[i - 1]) * t;
            out.along = ways_[i - 1] + (ways_[i] - ways_[i - 1]) * k;
            out.along.normalize();
            const float bank = bank_[i - 1] + (bank_[i] - bank_[i - 1]) * k, l = 1.f / std::sqrt(1.f + bank * bank);
            const Vector3 right(-out.along.z, 0, out.along.x);
            out.x = Vector3(right.x * l, bank * l, right.z * l);
            out.y = Vector3(-right.x * bank * l, l, -right.z * bank * l);
            return out;
        }

        [[nodiscard]] Vector3 place(float s, float x, float y) const {
            const At a = at(s);
            return a.p + a.x * x + a.y * y;
        }

    private:
        std::vector<Vector3> points_, ways_;
        std::vector<float> bank_, s_;
    };

    // A closed bowl round the y axis: its rims from the lowest up, half as wide along x and along z, and how high.
    void bowl(Skin& to, const std::vector<Vector3>& rims) {
        const auto corner = [&](std::size_t i, int k) { return Vector3(k == 0 || k == 3 ? -rims[i].x : rims[i].x, rims[i].z, k < 2 ? -rims[i].y : rims[i].y); };
        const auto put = [&](const Vector3& a, const Vector3& b, const Vector3& c, const Vector3& d, const Vector3& n) {
            const Color white(1.f, 1.f, 1.f);
            to.four(to.put(a, n, 0, 0, white), to.put(b, n, 1, 0, white), to.put(c, n, 1, 1, white), to.put(d, n, 0, 1, white));
        };
        for (std::size_t i = 0; i + 1 < rims.size(); ++i) {
            for (int k = 0; k < 4; ++k) {
                const Vector3 a = corner(i, k), b = corner(i, (k + 1) % 4), c = corner(i + 1, (k + 1) % 4), d = corner(i + 1, k);
                Vector3 n = b - a;
                n.cross(d - a);
                n.normalize();
                if (n.dot(Vector3(a.x + b.x, 0, a.z + b.z)) < 0.f) n.multiplyScalar(-1.f);
                put(a, b, c, d, n);
            }
        }
        put(corner(0, 0), corner(0, 1), corner(0, 2), corner(0, 3), Vector3(0, -1, 0));
        const std::size_t top = rims.size() - 1;
        put(corner(top, 0), corner(top, 1), corner(top, 2), corner(top, 3), Vector3(0, 1, 0));
    }

    // The rock and the walls' foot: how the angle round the profile goes with the metres round it.
    struct Profile {
        float centre, radius, half;// half the way round, as an angle

        explicit Profile(const TunnelShape& s): centre(s.centre), radius(s.radius), half(std::acos(std::clamp(-(s.centre + kFoot) / s.radius, -1.f, 1.f))) {}

        [[nodiscard]] float girth() const { return 2.f * half * radius; }
        [[nodiscard]] float angle(float w) const { return w / radius - half; }
        [[nodiscard]] Vector2 at(float angle, float back) const { return {(radius + back) * std::sin(angle), centre + (radius + back) * std::cos(angle)}; }
        // Under the roof, over a place so far from the middle.
        [[nodiscard]] float roof(float x) const { return centre + std::sqrt(std::max(radius * radius - x * x, 0.f)); }
    };

    class Builder {

    public:
        Builder(const Tunnel::Road& road, const TunnelOptions& options)
            : way(road.middle, road.bank), length(way.length()), options(options), shape(road.width, options), profile(shape), rng(options.seed),
              deep(shape.run + std::min(kBarrel, 0.4f * std::max(length - 2.f * shape.run, 0.f))) {

            if (!(length > 2.f * shape.run + 2.f)) throw std::invalid_argument("Tunnel: the road through it is too short for its two ends");

            concrete = plain(Color(1.f, 1.f, 1.f), 0.86f);
            addGrain(*concrete, Grain::Concrete);
            steel = plain(Color(0.42f, 0.42f, 0.41f), 0.58f, 0.6f);// galvanised
        }

        void build(Group& to, std::vector<Vector3>& lamps, std::shared_ptr<MeshStandardMaterial>& glow) {
            rims(to);
            barrels(to);
            rock(to);
            bolts(to);
            verges(to);
            overhead(to, lamps, glow);
        }

    private:
        Way way;
        float length;
        const TunnelOptions& options;
        TunnelShape shape;
        Profile profile;
        math::Rng rng;
        float deep;// so far in from its legs an end is cast
        std::shared_ptr<MeshStandardMaterial> concrete, steel;

        // The road's axes, so far in from the legs of one of the ends.
        struct Ring: Way::At {
            [[nodiscard]] Vector3 on(const Vector2& q) const { return p + x * q.x + y * q.y; }
        };
        [[nodiscard]] Ring ringAt(bool isFar, float in) const { return {way.at(isFar ? length - in : in)}; }

        // The edge of an end at an angle round the profile, inside and outside. Outside, the legs are upright.
        struct Rim {
            Vector2 inner, outer;
            float in;
        };
        [[nodiscard]] Rim rimAt(float angle) const {
            const float r = shape.outer(), s = std::sin(angle), c = std::cos(angle);
            const Vector2 inner = profile.at(angle, 0.f), outer = c > 0.f ? Vector2(r * s, shape.centre + r * c) : Vector2(std::copysign(r, s), inner.y);
            return {inner, outer, TunnelShape::edgeAt(outer.y)};
        }

        // Where the two ends come out of the ground: the shell's edge, and the outside of it.
        void rims(Group& to) {
            const auto made = makeRim(TunnelShape::kShell, profile.girth(), shape, options);
            auto cast = MeshStandardMaterial::create();
            cast->map = made.colour;
            cast->normalMap = made.relief;
            cast->roughnessMap = made.gloss;
            cast->roughness = 0.88f;
            addGrain(*cast, Grain::Concrete);

            constexpr float kDown = 0.9f;// into the ground
            constexpr int kRows = 8;     // along the outside
            Skin face, rest;
            for (const bool isFar : {false, true}) {
                std::array<unsigned int, 2> lastFace{};
                std::array<unsigned int, 4> lastRest{};
                std::array<unsigned int, kRows + 1> lastOutside{};
                for (int i = -1; i <= kArc + 1; ++i) {// at both ends once more, further down
                    const float round = static_cast<float>(std::clamp(i, 0, kArc)) / kArc, a = profile.angle(profile.girth() * round), down = i < 0 || i > kArc ? kDown : 0.f;
                    const Rim rim = rimAt(a);
                    const auto at = [&](const Vector2& q, float in) { return ringAt(isFar, in).on({q.x, q.y - down}); };
                    Vector2 across(rim.outer.x - rim.inner.x, rim.outer.y - rim.inner.y);
                    const float wide = std::hypot(across.x, across.y);
                    across.multiplyScalar(1.f / wide);
                    const auto between = [&](const Rim& r, float share) { return Vector2(r.inner.x + (r.outer.x - r.inner.x) * share, r.inner.y + (r.outer.y - r.inner.y) * share); };

                    const Ring ring = ringAt(isFar, rim.in);
                    const Vector3 out = isFar ? ring.along : ring.along * -1.f, side = ring.x * across.x + ring.y * across.y;
                    constexpr float e = 0.01f;
                    const Rim before = rimAt(a - e), after = rimAt(a + e);
                    Vector3 n = ringAt(isFar, after.in).on(between(after, 0.5f)) - ringAt(isFar, before.in).on(between(before, 0.5f));
                    n.cross(side).normalize();
                    if (n.dot(out) < 0.f) n.multiplyScalar(-1.f);

                    const Vector3 p1 = at(between(rim, kEdge / wide), rim.in), p2 = at(between(rim, 1.f - kEdge / wide), rim.in);
                    const std::array<unsigned int, 2> nowFace{face.put(p1, n, kEdge / wide, round), face.put(p2, n, 1.f - kEdge / wide, round)};
                    const Color c = Color(kCast).multiplyScalar(1.45f), dull = Color(kCast).multiplyScalar(1.05f);
                    const float run = a * shape.outer();
                    Vector3 slant = n - side, other = n + side;
                    slant.normalize();
                    other.normalize();
                    const std::array<unsigned int, 4> nowRest{rest.put(at(rim.inner, rim.in + kEdge), slant, 0.f, run, c), rest.put(p1, slant, kEdge, run, c),
                                                              rest.put(p2, other, 0.f, run, c), rest.put(at(rim.outer, rim.in + kEdge), other, kEdge, run, c)};
                    std::array<unsigned int, kRows + 1> nowOutside{};
                    for (int k = 0; k <= kRows; ++k) {// as far in as the ground may end in the shell
                        const float share = static_cast<float>(k) / kRows, in = rim.in + kEdge + (shape.run + TunnelShape::kStepMost + 0.3f - rim.in - kEdge) * share * share;
                        nowOutside[k] = rest.put(at(rim.outer, in), side, in - rim.in, run, Color(c).lerp(dull, share));
                    }
                    if (i >= 0) {
                        face.four(lastFace[0], lastFace[1], nowFace[1], nowFace[0]);
                        for (int k = 0; k < 4; k += 2) rest.four(lastRest[k], lastRest[k + 1], nowRest[k + 1], nowRest[k]);
                        for (int k = 0; k < kRows; ++k) rest.four(lastOutside[k], lastOutside[k + 1], nowOutside[k + 1], nowOutside[k]);
                    }
                    lastOutside = nowOutside;
                    lastFace = nowFace;
                    lastRest = nowRest;
                }
            }
            to.add(face.made(cast, "rims"));
            to.add(rest.made(concrete, "rim edges"));
        }

        // The first metres at each end: an arch of cast concrete, and its end with the rock behind it.
        void barrels(Group& to) {
            const auto made = makeBarrel(deep, profile.girth(), shape, options);
            auto lining = MeshStandardMaterial::create();
            lining->map = made.colour;
            lining->normalMap = made.relief;
            lining->roughnessMap = made.gloss;
            lining->roughness = 0.86f;
            addGrain(*lining, Grain::Concrete);

            const int rows = std::max(2, static_cast<int>(std::ceil(deep / 0.8f)));
            Skin skin, ends;
            for (const bool isFar : {false, true}) {
                std::vector<unsigned int> before, now;
                for (int i = 0; i <= rows; ++i) {
                    now.clear();
                    for (int k = 0; k <= kArc; ++k) {
                        const float round = static_cast<float>(k) / kArc, a = profile.angle(profile.girth() * round), edge = rimAt(a).in + kEdge;
                        const float in = edge + (deep - edge) * static_cast<float>(i) / static_cast<float>(rows);
                        const Ring at = ringAt(isFar, in);
                        now.push_back(skin.put(at.on(profile.at(a, 0.f)), at.x * -std::sin(a) + at.y * -std::cos(a), in / deep, round));
                    }
                    for (int k = 0; i > 0 && k < kArc; ++k) skin.four(before[k], before[k + 1], now[k + 1], now[k]);
                    before = now;
                }
                const Ring at = ringAt(isFar, deep);
                const Vector3 n = isFar ? at.along * -1.f : at.along;
                std::array<unsigned int, 2> last{};
                for (int k = 0; k <= kArc; ++k) {
                    const float a = profile.angle(profile.girth() * static_cast<float>(k) / kArc);
                    const Color c = Color(kCast).multiplyScalar(0.6f);
                    const std::array<unsigned int, 2> here{ends.put(at.on(profile.at(a, 0.f)), n, 0.f, a * profile.radius, c), ends.put(at.on(profile.at(a, 0.95f)), n, 0.95f, a * profile.radius, c)};
                    if (k > 0) ends.four(last[0], last[1], here[1], here[0]);
                    last = here;
                }
            }
            auto mesh = skin.mesh(lining, "barrels");
            mesh->castShadow = true;
            to.add(mesh);
            to.add(ends.made(concrete, "barrel ends"));
        }

        RockSheet sheet;
        float rockFrom = 0, rockTo = 0;

        // How far the rock is behind the free profile; nothing in the barrels.
        [[nodiscard]] float backAt(float s, float angle) const {
            if (s < rockFrom + 0.3f || s > rockTo - 0.3f) return 0.f;
            return sheet.at(sheet.back, s - rockFrom, (angle + profile.half) * profile.radius);
        }

        struct Spot {
            Vector3 p, n;
        };
        // On the rock, so far into the tunnel and round it.
        [[nodiscard]] Spot rockAt(const Way::At& at, float s, float w) const {
            constexpr float e = 0.125f;
            const float x = s - rockFrom, a = profile.angle(w);
            const float ds = (sheet.at(sheet.back, x + e, w) - sheet.at(sheet.back, x - e, w)) / (2.f * e);
            const float dw = (sheet.at(sheet.back, x, w + e) - sheet.at(sheet.back, x, w - e)) / (2.f * e);
            const Vector3 outward = at.x * std::sin(a) + at.y * std::cos(a), round = at.x * std::cos(a) - at.y * std::sin(a);
            const Vector2 p = profile.at(a, sheet.at(sheet.back, x, w));
            Spot out{at.p + at.x * p.x + at.y * p.y, at.along * ds + round * dw - outward};
            out.n.normalize();
            return out;
        }

        void rock(Group& to) {
            rockFrom = deep - 0.3f;
            rockTo = length - deep + 0.3f;
            const float all = rockTo - rockFrom, girth = profile.girth();
            const float stretch = all / std::max(1.f, std::round(all / 100.f));// what is made of it repeats after that
            sheet = makeRock(stretch, girth, shape, options);

            auto m = MeshStandardMaterial::create();
            m->map = sheet.colour;
            m->normalMap = sheet.relief;
            m->roughnessMap = sheet.gloss;
            m->roughness = 0.88f;
            addGrain(*m, Grain::Rock, Grain::SprayedConcrete, sheet.shares);
            for (int k = 0; k < 2; ++k) {// the same two under a film of water
                m->terrainBandAlbedo[k + 2] = m->terrainBandAlbedo[k];
                m->terrainBandNormalRough[k + 2] = m->terrainBandNormalRough[k];
                m->terrainBandRepeat[k + 2] = m->terrainBandRepeat[k];
                m->terrainBandRoughness[k + 2] = 0.24f;
            }

            constexpr float kCell = 0.25f;
            const int rows = std::max(2, static_cast<int>(std::lround(all / kCell))), columns = std::max(8, static_cast<int>(std::lround(girth / kCell)));
            const int pieces = std::max(1, static_cast<int>(std::lround(all / kPiece)));
            for (int piece = 0; piece < pieces; ++piece) {
                const int from = rows * piece / pieces, till = rows * (piece + 1) / pieces;
                Surface skin;
                for (int i = from; i <= till; ++i) {
                    const float s = all * static_cast<float>(i) / static_cast<float>(rows);
                    const auto at = way.at(rockFrom + s);
                    for (int k = 0; k <= columns; ++k) {
                        const float w = girth * static_cast<float>(k) / static_cast<float>(columns);
                        const Spot spot = rockAt(at, rockFrom + s, w);
                        skin.add(spot.p, spot.n, s / stretch, w / girth);
                    }
                }
                const auto across = static_cast<unsigned int>(columns + 1);
                for (int i = 0; i < till - from; ++i) {
                    for (int k = 0; k < columns; ++k) {
                        const unsigned int a = static_cast<unsigned int>(i) * across + static_cast<unsigned int>(k), b = a + 1, c = b + across, d = a + across;
                        skin.face(a, c, b);// seen from the road
                        skin.face(a, d, c);
                    }
                }
                auto mesh = skin.mesh(m, "rock");
                mesh->castShadow = true;
                to.add(mesh);
            }
        }

        // What holds loose rock: a bar deep into it, a plate and a nut. In a pattern where concrete is sprayed, here and
        // there where it is not.
        void bolts(Group& to) {
            std::vector<Matrix4> all;
            int row = 0;
            for (float s = rockFrom + 1.f; s < rockTo - 0.8f; s += 2.1f, ++row) {
                const auto at = way.at(s);
                for (float w = row % 2 == 0 ? 0.4f : 1.4f; w < profile.girth(); w += 2.f) {
                    const float x = s + 0.14f * rng.nextGaussian(), y = std::clamp(w + 0.14f * rng.nextGaussian(), 0.f, profile.girth()), turn = rng.nextFloat(-0.7f, 0.7f), chance = rng.nextFloat();
                    if (profile.at(profile.angle(y), 0.f).y < 1.9f) continue;
                    if (chance > (sheet.at(sheet.sprayed, x - rockFrom, y) > 0.6f ? 0.92f : 0.22f)) continue;
                    const Spot spot = rockAt(way.at(x), x, y);
                    Vector3 a = at.along - spot.n * at.along.dot(spot.n);
                    a.normalize();
                    Vector3 b = spot.n;
                    b.cross(a);
                    Matrix4 m;
                    m.makeBasis(a * std::cos(turn) + b * std::sin(turn), b * std::cos(turn) - a * std::sin(turn), spot.n);
                    m.setPosition(spot.p);
                    all.push_back(m);
                }
            }
            if (all.empty()) return;
            Skin one;// with z out of the rock
            sweep(one, {{{0, 0, -0.03f}, {1, 0, 0}, {0, 1, 0}}, {{0, 0, 0.012f}, {1, 0, 0}, {0, 1, 0}}}, rectangle(-0.08f, 0.08f, -0.08f, 0.08f), Color(0.52f, 0.50f, 0.46f));
            one.rod({0, 0, 0.01f}, {0, 0, 0.036f}, 0.021f, 6);
            one.rod({0, 0, 0.03f}, {0, 0, 0.075f}, 0.011f, 8);
            const auto mesh = InstancedMesh::create(one.made(steel, "")->geometry(), steel, all.size());
            for (std::size_t i = 0; i < all.size(); ++i) mesh->setMatrixAt(i, all[i]);
            mesh->name = "rock bolts";
            mesh->castShadow = true;
            mesh->receiveShadow = true;
            to.add(mesh);
        }

        // Kerb stones, and gravel from them to the rock.
        void verges(Group& to) {
            auto gravel = plain(Color(1.f, 1.f, 1.f), 0.94f);
            addGrain(*gravel, Grain::Stones);
            constexpr float kKerb = 0.17f, kHigh = 0.13f;
            const float face = shape.edge - 0.09f, inner = face + kKerb - 0.01f;// on the worn edge of the asphalt, which it hides
            Skin stones, bed;
            for (const float side : {-1.f, 1.f}) {
                for (float s = 0.02f; s < length - 0.3f; s += 1.f) {
                    const float end = std::min(s + 0.99f, length - 0.02f);
                    const float in = face + 0.004f * rng.nextGaussian(), up = 0.003f * rng.nextGaussian(), k = 1.f + 0.09f * rng.nextGaussian();
                    std::vector<Axes> at;
                    for (const float q : {s, end}) {
                        const auto a = way.at(q);
                        at.push_back({a.p + a.x * (side * in) + a.y * up, a.x * side, a.y});
                    }
                    sweep(stones, at, {{0.f, -0.3f}, {kKerb, -0.3f}, {kKerb, kHigh}, {0.03f, kHigh}, {0.f, kHigh - 0.03f}}, Color(0.160f * k, 0.155f * k, 0.143f * k));
                }
                for (const bool isFar : {false, true}) {// and one across, where the bed begins
                    const auto a = way.at(isFar ? length : 0.f);
                    const Vector3 in = isFar ? a.along * -1.f : a.along, from = a.p + a.x * (side * inner);
                    sweep(stones, {{from, in, a.y}, {from + a.x * (side * (shape.foot - shape.edge)), in, a.y}}, {{0.01f, -0.4f}, {0.17f, -0.4f}, {0.17f, kHigh}, {0.03f, kHigh}, {0.01f, kHigh - 0.02f}}, Color(0.156f, 0.151f, 0.139f));
                }
                constexpr int kAcross = 7;
                const int rows = static_cast<int>(std::ceil(length / 0.5f));
                std::vector<float> lumps(static_cast<std::size_t>(rows + 1) * (kAcross + 1));
                for (auto& l : lumps) l = 0.022f * rng.nextGaussian();
                const auto height = [&](int i, int k) {
                    i = std::clamp(i, 0, rows);
                    k = std::clamp(k, 0, kAcross);
                    const float t = static_cast<float>(k) / kAcross;
                    return kHigh - 0.05f + 0.10f * t * t + (k == 0 ? 0.f : lumps[static_cast<std::size_t>(i) * (kAcross + 1) + k]);
                };
                std::vector<unsigned int> before, now;
                for (int i = 0; i <= rows; ++i) {
                    const float s = 0.02f + (length - 0.04f) * static_cast<float>(i) / static_cast<float>(rows);
                    const float outer = profile.radius + (std::min(s, length - s) < deep ? 0.3f : 0.85f);// into the shell, or the rock
                    const auto at = way.at(s);
                    now.clear();
                    for (int k = 0; k <= kAcross; ++k) {
                        const float x = inner + (outer - inner) * static_cast<float>(k) / kAcross;
                        const float dx = (height(i, k + 1) - height(i, k - 1)) / (2.f * (outer - inner) / kAcross), ds = height(i + 1, k) - height(i - 1, k);
                        Vector3 n = at.y - at.x * (side * dx) - at.along * ds;
                        n.normalize();
                        const float tone = (0.86f + 5.f * lumps[static_cast<std::size_t>(i) * (kAcross + 1) + k]) * (k == 0 ? 0.7f : 1.f);
                        now.push_back(bed.put(at.p + at.x * (side * x) + at.y * height(i, k), n, x, s, Color(0.128f * tone, 0.116f * tone, 0.099f * tone)));
                    }
                    for (int k = 0; i > 0 && k < kAcross; ++k) bed.four(before[k], before[k + 1], now[k + 1], now[k]);
                    before = now;
                }
            }
            to.add(stones.made(concrete, "kerbs"));
            to.add(bed.made(gravel, "verges"));

            // On the kerbs a reflector now and then.
            Skin one;
            sweep(one, {{{0, 0, -0.012f}, {1, 0, 0}, {0, 1, 0}}, {{0, 0, 0.012f}, {1, 0, 0}, {0, 1, 0}}}, {{-0.055f, -0.01f}, {0.055f, -0.01f}, {0.055f, 0.055f}, {0.045f, 0.065f}, {-0.045f, 0.065f}, {-0.055f, 0.055f}}, Color(1.f, 1.f, 1.f));
            const auto amber = plain(Color(0.95f, 0.27f, 0.02f), 0.22f);
            const int n = std::max(1, static_cast<int>(length / 9.f));
            const auto row = InstancedMesh::create(one.made(amber, "")->geometry(), amber, static_cast<std::size_t>(2 * n));
            for (int i = 0; i < 2 * n; ++i) {
                const auto at = way.at(length * (static_cast<float>(i / 2) + 0.5f) / static_cast<float>(n));
                Matrix4 m;
                Vector3 z = at.x;
                z.cross(at.y);
                m.makeBasis(at.x, at.y, z);
                m.setPosition(at.p + at.x * ((i % 2 == 0 ? 1.f : -1.f) * (face + 0.5f * kKerb)) + at.y * kHigh);
                row->setMatrixAt(static_cast<std::size_t>(i), m);
            }
            row->name = "reflectors";
            to.add(row);
        }

        // Under the crown a ladder that carries the cables, and bolted to its underside a row of lamps: flat boxes of glass
        // with a lid of steel.
        void overhead(Group& to, std::vector<Vector3>& lamps, std::shared_ptr<MeshStandardMaterial>& glow) {
            Skin metal, rubber;
            const Color white(1.f, 1.f, 1.f);
            const float roofed = length - 2.f * shape.run;
            constexpr float kHalf = 0.20f, kRail = 0.03f, kLamp = 0.18f;// half the ladder's width and its rails' height, and a lamp's height
            const float lampY = shape.high + 0.06f, ladderY = lampY + kLamp + kRail;

            glow = MeshStandardMaterial::create();
            glow->color = Color(0.02f, 0.02f, 0.02f);
            glow->roughness = 0.5f;
            glow->emissive = options.lampColor;
            glow->emissiveIntensity = kRadiance * std::max(options.lampIntensity, 0.f);
            if (options.lampSpacing > 0.f) {
                Skin box, glass;// of one, along z
                const auto along = [](float from, float till) { return std::vector<Axes>{{{0, 0, from}, {1, 0, 0}, {0, 1, 0}}, {{0, 0, till}, {1, 0, 0}, {0, 1, 0}}}; };
                sweep(box, along(-0.33f, 0.33f), {{-0.155f, 0.112f}, {0.155f, 0.112f}, {0.155f, 0.132f}, {0.135f, 0.155f}, {-0.135f, 0.155f}, {-0.155f, 0.132f}}, white);
                for (const float z : {-0.22f, 0.22f}) sweep(box, along(z - 0.02f, z + 0.02f), rectangle(-0.225f, 0.225f, 0.155f, kLamp), white);
                bowl(glass, {{0.122f, 0.292f, 0.f}, {0.140f, 0.310f, 0.018f}, {0.142f, 0.314f, 0.112f}});

                const int n = std::max(1, static_cast<int>(std::lround(roofed / std::max(options.lampSpacing, 2.f))));
                const auto boxes = InstancedMesh::create(box.made(steel, "")->geometry(), steel, n), panes = InstancedMesh::create(glass.mesh(glow, "")->geometry(), glow, n);
                for (int i = 0; i < n; ++i) {
                    const auto at = way.at(shape.run + roofed * (static_cast<float>(i) + 0.5f) / static_cast<float>(n));
                    Vector3 z = at.x;
                    z.cross(at.y);
                    lamps.push_back(at.p + at.y * lampY);
                    Matrix4 m;
                    m.makeBasis(at.x, at.y, z);
                    m.setPosition(lamps.back());
                    boxes->setMatrixAt(i, m);
                    panes->setMatrixAt(i, m);
                }
                boxes->name = "lamps";
                panes->name = "lamp glass";
                boxes->castShadow = true;
                to.add(boxes);
                to.add(panes);
            }

            const float start = shape.run + std::min(2.f, 0.2f * roofed), end = length - start;
            const int n = std::max(2, static_cast<int>(std::ceil((end - start) / 2.f)));
            std::vector<Axes> along;
            for (int i = 0; i <= n; ++i) {
                const auto at = way.at(start + (end - start) * static_cast<float>(i) / static_cast<float>(n));
                along.push_back({at.p + at.y * ladderY, at.x, at.y});
            }
            for (const float x : {-kHalf, kHalf}) sweep(metal, along, rectangle(x - 0.006f, x + 0.006f, -kRail, kRail), white);
            for (float s = start + 0.15f; s < end; s += 0.30f) {
                const auto at = way.at(s);
                std::vector<Axes> rung;
                const Vector3 o = at.p + at.y * (ladderY - 0.012f);
                for (const float x : {-kHalf, kHalf}) rung.push_back({o + at.x * x, at.along, at.y});
                sweep(metal, rung, rectangle(-0.012f, 0.012f, -0.008f, 0.008f), white, false);
            }
            for (float s = start + 0.4f; s < end; s += 1.93f) {// what it hangs by
                for (const float x : {-kHalf, kHalf}) {
                    const float roof = profile.roof(x) + backAt(s, std::asin(x / profile.radius)) + 0.05f;
                    metal.rod(way.place(s, x, ladderY), way.place(s, x, roof), 0.008f, 6);
                }
            }
            // The cables come down out of the roof, and go back up into it.
            for (const bool last : {false, true}) {
                constexpr float kBend = 0.30f;
                const auto at = way.at(last ? end : start);
                const Vector3 off = last ? at.along : at.along * -1.f;
                std::vector<Axes> bend;
                for (int k = 1; k <= 7; ++k) {
                    const float a = 0.5f * math::PI * static_cast<float>(std::min(k, 6)) / 6.f, more = k == 7 ? shape.crown + 0.4f - ladderY - kBend : 0.f;
                    bend.push_back({at.p + at.y * (ladderY + kBend * (1.f - std::cos(a)) + more) + off * (kBend * std::sin(a)), at.x, at.y * std::cos(a) - off * std::sin(a)});
                }
                if (last) along.insert(along.end(), bend.begin(), bend.end());
                else
                    along.insert(along.begin(), bend.rbegin(), bend.rend());
            }
            const std::array<float, 5> cables{0.021f, 0.016f, 0.024f, 0.012f, 0.018f};
            float x = -0.14f;
            for (const float r : cables) {
                std::vector<Vector2> round;
                for (int k = 0; k < 8; ++k) round.emplace_back(x + r * std::cos(math::TWO_PI * static_cast<float>(k) / 8.f), r + r * std::sin(math::TWO_PI * static_cast<float>(k) / 8.f));
                sweep(rubber, along, round, white, false);
                x += 2.f * r + 0.022f;
            }
            to.add(metal.made(steel, "cable ladder"));
            to.add(rubber.made(plain(Color(0.022f, 0.022f, 0.024f), 0.62f), "cables"));
        }
    };

}// namespace

Tunnel::Tunnel(const Road& road, const TunnelOptions& options): options_(options) {

    if (road.middle.size() < 2) throw std::invalid_argument("Tunnel: the road through it needs two points or more");
    if (!road.bank.empty() && road.bank.size() != road.middle.size()) throw std::invalid_argument("Tunnel: a bank is needed for each of the road's points, or none");
    float sum = road.width;
    for (const float v : {options.headroom, options.verge, options.concrete, options.wet, options.lampSpacing, options.lampIntensity}) sum += v;
    for (const auto& p : road.middle) sum += p.x + p.y + p.z;
    for (const float v : road.bank) sum += v;
    if (!std::isfinite(sum) || road.width <= 0.f) throw std::invalid_argument("Tunnel: its places and measures must be finite, and the road wider than nothing");

    this->name = "tunnel";
    for (std::size_t i = 1; i < road.middle.size(); ++i) length_ += std::hypot(road.middle[i].x - road.middle[i - 1].x, road.middle[i].z - road.middle[i - 1].z);
    Builder(road, options_).build(*this, lamps_, glow_);
}

void Tunnel::setLampIntensity(float intensity) {

    options_.lampIntensity = std::max(intensity, 0.f);
    glow_->emissiveIntensity = kRadiance * options_.lampIntensity;
}

std::shared_ptr<Group> Tunnel::createLights() const {

    auto out = Group::create();
    out->name = "tunnel lights";
    const float reach = std::max(1.3f * options_.lampSpacing, 12.f);
    for (const auto& p : lamps_) {
        auto light = PointLight::create(options_.lampColor, 95.f * options_.lampIntensity, reach, 1.85f);
        light->position.copy(p);
        light->position.y -= 0.25f;
        out->add(light);
    }
    return out;
}
