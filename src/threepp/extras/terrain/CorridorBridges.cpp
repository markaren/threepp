// What a road, a walkway and a trail get over a stream by. A road's bridge is a slab of concrete between two abutments,
// with a beam along each edge that the parapet stands in, and wings that hold the bank beside it. A walkway's is of
// timber, between abutments of the same kind. A trail has split logs on sleepers, or planks on two of them where it is far.
// Under a road over a small stream there is a pipe, with a wall round each of its mouths.

#include "CorridorSurface.hpp"
#include "CorridorsImpl.hpp"
#include "GroundPicture.hpp"
#include "RockRelief.hpp"

#include "threepp/extras/ShapeUtils.hpp"
#include "threepp/extras/terrain/GroundGrain.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/objects/Group.hpp"

using namespace threepp;
using namespace threepp::terrain;

namespace {

    constexpr float kOver = 0.9f;// the deck reaches so far in over the abutment, which is as thick
    constexpr float kKerb = 0.14f;
    constexpr float kTile = 3.f; // of the concrete's texture, metres

    const Vector3 kUp(0, 1, 0);

    // Cast between boards some decades ago: grey in clouds, dark where water runs down.
    std::shared_ptr<MeshStandardMaterial> concrete() {
        constexpr int n = 512;
        GroundPicture picture(n, n, kTile, kTile, true);
        const RepeatingNoise clouds(61, kTile, kTile, 0.9f, 0.6f, 4), runs(62, kTile, kTile, 0.10f, 1.5f, 3), pores(63, kTile, kTile, 0.02f, 0.02f);
        ThreadPool::shared().parallelFor(0, n, [&](int j) {
            const float y = (static_cast<float>(j) + 0.5f) * picture.texelY;
            for (int i = 0; i < n; ++i) {
                const float x = (static_cast<float>(i) + 0.5f) * picture.texelX, board = std::abs(y / 0.5f - std::round(y / 0.5f)) * 0.5f;
                const float light = (1.f + 0.06f * clouds(x, y) - 0.05f * std::max(runs(x, y), 0.f) + 0.02f * pores(x, y)) * (1.f - 0.07f * (1.f - smooth(0.f, 0.012f, board)));
                const auto k = static_cast<std::size_t>(j) * n + i;
                picture.colour[k] = {0.565f * light, 0.555f * light, 0.530f * light};
                picture.height[k] = 0.0006f * clouds(x, y) + 0.0015f * (1.f - smooth(0.f, 0.008f, board));
                picture.there[k] = 1.f;
            }
        });
        const auto maps = picture.maps();
        auto m = MeshStandardMaterial::create();
        m->map = maps.colour;
        m->normalMap = maps.relief;
        m->roughness = 0.92f;
        m->vertexColors = true;
        addGrain(*m, Grain::Concrete);
        return m;
    }

    // A Surface whose vertices have a colour of their own.
    struct Cast: Surface {
        std::vector<float> colours;
        std::function<float(const Vector3&)> light = [](const Vector3&) { return 1.f; };

        // Flat, its corners anticlockwise from the side it is seen from. Its texture stands upright on what does, in metres.
        void face(const std::vector<Vector3>& corners, float shade = 1.f, float tile = kTile) {
            Vector3 n;
            for (std::size_t i = 1; i + 1 < corners.size(); ++i) n += (corners[i] - corners[0]).cross(corners[i + 1] - corners[0]);
            if (n.length() < 1e-7f) return;
            n.normalize();
            const auto first = put(corners, n, shade, tile);
            for (unsigned int i = 1; i + 1 < corners.size(); ++i) Surface::face(first, first + i, first + i + 1);
        }

        unsigned int put(const std::vector<Vector3>& corners, const Vector3& n, float shade, float tile = kTile) {
            const bool isLevel = std::abs(n.y) > 0.8f;
            Vector3 along = isLevel ? Vector3(1, 0, 0) : Vector3(n.z, 0, -n.x).normalize();
            const auto first = static_cast<unsigned int>(position.size() / 3);
            for (const auto& p : corners) {
                add(p, n, along.dot(p) / tile, (isLevel ? p.z : p.y) / tile);
                const float l = shade * light(p);
                colours.insert(colours.end(), {l, l, l * mix(0.94f, 1.f, l)});
            }
            return first;
        }

        [[nodiscard]] std::shared_ptr<Mesh> made(const std::shared_ptr<Material>& material, const std::string& name) const {
            auto out = mesh(material, name);
            out->geometry()->setAttribute("color", FloatBufferAttribute::create(colours, 3));
            out->castShadow = true;
            return out;
        }
    };

    // A piece of timber from a to b, so wide along `side` and so thick upwards from there. The grain runs along it.
    void timber(Surface& to, const Vector3& a, const Vector3& b, const Vector3& side, float wide, float thick, math::Rng& rng) {
        Vector3 way = (b - a).normalize(), up = Vector3(side).cross(way).normalize();
        if (up.y < 0.f || (std::abs(up.y) < 1e-3f && up.x + up.z < 0.f)) up.multiplyScalar(-1.f);
        const Vector3 w = Vector3(side) * (0.5f * wide), h = up * thick;
        const std::array<Vector3, 4> round{a - w, a + w, a + w + h, a - w + h};
        const Vector3 along = b - a, middle = a + h * 0.5f + along * 0.5f;
        const float length = along.length(), u0 = rng.nextFloat(), v0 = rng.nextFloat();
        const auto put = [&](const Vector3& p, const Vector3& q, const Vector3& r, const Vector3& s, float u, float v) {// q beside p, s on from p
            Vector3 n = (q - p).cross(s - p).normalize();
            const bool isIn = n.dot((p + r) * 0.5f - middle) < 0.f;
            if (isIn) n.multiplyScalar(-1.f);
            const auto k = to.add(p, n, u0, v0);
            to.add(q, n, u0 + u, v0);
            to.add(r, n, u0 + u, v0 + v);
            to.add(s, n, u0, v0 + v);
            if (isIn) {
                to.face(k, k + 2, k + 1);
                to.face(k, k + 3, k + 2);
            } else {
                to.face(k, k + 1, k + 2);
                to.face(k, k + 2, k + 3);
            }
        };
        for (int i = 0; i < 4; ++i) {
            const Vector3 &p = round[i], &q = round[(i + 1) % 4];
            put(p, q, q + along, p + along, 2.5f * (i % 2 == 0 ? wide : thick), length);
        }
        put(round[0], round[1], round[2], round[3], 2.5f * wide, 0.1f);
        put(round[0] + along, round[1] + along, round[2] + along, round[3] + along, 2.5f * wide, 0.1f);
    }

    // A wall's top and foot, so far along it from a place, from the left to the right.
    struct Rib {
        float u, top, foot;
    };

    // The least line over these tops that bends one way only: a wall is cast between straight boards.
    std::vector<Rib> straightened(const std::vector<Rib>& given) {
        std::vector<Rib> out;
        for (const auto& r : given) {
            while (out.size() > 1) {
                const Rib &a = out[out.size() - 2], &b = out.back();
                if ((b.top - a.top) * (r.u - a.u) > (r.top - a.top) * (b.u - a.u) + 1e-4f) break;
                out.pop_back();
            }
            out.push_back(r);
        }
        for (std::size_t i = 0; i < out.size(); ++i) {
            for (const auto& r : given) {
                if ((i == 0 || r.u >= out[i - 1].u) && (i + 1 == out.size() || r.u <= out[i + 1].u)) out[i].foot = std::min(out[i].foot, r.foot);
            }
        }
        return out;
    }

    // A wall along `along` from `front` before a place to `back` behind it, seen from `out`; with a round hole or none.
    void wall(Cast& to, const Vector3& place, const Vector3& along, const Vector3& out, float front, float back, const std::vector<Rib>& ribs, float radius = 0.f, float centre = 0.f) {
        const auto at = [&](float u, float y, float off) { return Vector3(place.x + along.x * u + out.x * off, y, place.z + along.z * u + out.z * off); };
        const auto quad = [&](const Vector3& a, const Vector3& b, const Vector3& c, const Vector3& d, const Vector3& facing, float shade = 1.f) {
            if ((b - a).cross(c - a).dot(facing) > 0.f) to.face({a, b, c, d}, shade);
            else to.face({d, c, b, a}, shade);
        };
        const Vector3 behind = out * -1.f;
        if (radius > 0.f) {
            constexpr int kSides = 32;
            std::vector<Vector2> contour, hole;
            for (const auto& r : ribs) contour.emplace_back(r.u, r.foot);
            for (auto r = ribs.rbegin(); r != ribs.rend(); ++r) contour.emplace_back(r->u, r->top);
            for (int k = 0; k < kSides; ++k) {
                const float a = math::TWO_PI * static_cast<float>(k) / kSides;
                hole.emplace_back(radius * std::cos(a), centre - radius * std::sin(a));
            }
            std::vector<std::vector<Vector2>> holes{hole};
            const auto faces = shapeutils::triangulateShape(contour, holes);
            auto all = contour;
            all.insert(all.end(), holes[0].begin(), holes[0].end());
            std::vector<Vector3> corners;
            for (const auto& p : all) corners.push_back(at(p.x, p.y, front));
            const auto first = to.put(corners, out, 1.f);
            for (const auto& f : faces) {
                const Vector3 n = (corners[f[1]] - corners[f[0]]).cross(corners[f[2]] - corners[f[0]]);
                if (n.dot(out) > 0.f) to.Surface::face(first + f[0], first + f[1], first + f[2]);
                else to.Surface::face(first + f[0], first + f[2], first + f[1]);
            }
        }
        for (std::size_t i = 0; i + 1 < ribs.size(); ++i) {
            const Rib &p = ribs[i], &q = ribs[i + 1];
            if (radius <= 0.f) quad(at(p.u, p.foot, front), at(q.u, q.foot, front), at(q.u, q.top, front), at(p.u, p.top, front), out);
            quad(at(p.u, p.foot, -back), at(q.u, q.foot, -back), at(q.u, q.top, -back), at(p.u, p.top, -back), behind);
            quad(at(p.u, p.top, front), at(q.u, q.top, front), at(q.u, q.top, -back), at(p.u, p.top, -back), kUp);
        }
        for (const bool isLast : {false, true}) {
            const Rib& r = isLast ? ribs.back() : ribs.front();
            quad(at(r.u, r.foot, front), at(r.u, r.foot, -back), at(r.u, r.top, -back), at(r.u, r.top, front), isLast ? along : along * -1.f);
        }
    }

    // What is built, by what it is built of.
    struct Parts {
        Cast cast;
        Surface wood, steel;
    };

}// namespace

std::shared_ptr<Group> Corridors::Impl::buildBridges() const {

    const bool hasLogs = std::any_of(trails.begin(), trails.end(), [](const Trail& t) { return !t.logs.empty(); });
    if (culverts.empty() && !isBridged && !hasLogs) return nullptr;
    auto out = Group::create();
    out->name = "stream crossings";
    std::shared_ptr<Material> stone, steel, wood;
    const auto finish = [&](const Parts& parts, const std::string& name) {
        auto here = Group::create();
        here->name = name;
        if (!parts.cast.index.empty()) here->add(parts.cast.made(stone ? stone : stone = concrete(), "concrete"));
        for (const auto& [surface, material, called] : {std::tuple{&parts.steel, &steel, "steel"}, {&parts.wood, &wood, "timber"}}) {
            if (surface->index.empty()) continue;
            if (!*material) *material = material == &steel ? std::static_pointer_cast<Material>(galvanisedSteel()) : std::static_pointer_cast<Material>(weatheredWood());
            auto mesh = surface->mesh(*material, called);
            mesh->castShadow = true;
            here->add(mesh);
        }
        out->add(here);
    };
    // Wet and dark at its foot.
    const auto wetFrom = [&](Cast& cast) {
        cast.light = [&](const Vector3& p) {
            const Channel c = channelAt(p.x, p.z);
            return c.stream < 0 ? 1.f : mix(0.55f, 1.f, smooth(-0.05f, 0.4f, p.y - c.top));
        };
    };

    // ── bridges ─────────────────────────────────────────────────────────────

    for (int r = 0; r < static_cast<int>(roads.size()); ++r) {
        const Road& road = roads[r];
        for (const auto& over : road.overs) {
            if (!over.isBridge) continue;
            Parts parts;
            wetFrom(parts.cast);
            math::Rng rng(static_cast<std::uint64_t>(std::lround(over.s0 * 10.f)) + 31u * static_cast<std::uint64_t>(r));
            const float half = road.half(), inner = half + road.options.shoulder, edge = road.deckHalf(), from = over.s0 - kOver, length = over.length + 2.f * kOver;
            const auto place = [&](float s, float l, float up) {// `up` from the asphalt's edge on that side
                const Frame f = road.frame(road.wrap(s));
                return Vector3(f.x - f.tz * l, road.own(f, l) + up, f.z + f.tx * l);
            };
            const auto along = [&](float s) {
                const Frame f = road.frame(road.wrap(s));
                return Vector3(f.tx, f.grade, f.tz).normalize();
            };
            const auto aside = [&](float s) {
                const Frame f = road.frame(road.wrap(s));
                return Vector3(-f.tz, 0, f.tx);
            };
            const int pieces = std::max(2, static_cast<int>(std::ceil(length)));
            const auto at = [&](int i, int n) { return from + length * static_cast<float>(i) / static_cast<float>(n); };

            if (!road.isWalkway) {
                // Its section to the right from the asphalt's edge: where, how high, and how light.
                struct Corner {
                    float l, up, shade;
                };
                const float under = std::max(over.deep, 0.36f);
                const std::array<Corner, 8> section{{{half - 0.02f, -0.012f, 0.60f}, {inner, -0.02f, 0.60f}, {inner + 0.03f, kKerb, 0.95f}, {edge, kKerb + 0.02f, 1.f},
                                                     {edge, -0.35f, 0.9f}, {edge - 0.14f, -0.35f, 0.7f}, {std::max(0.7f * edge, edge - 1.2f), -under, 0.7f}, {0.f, -under, 0.7f}}};
                for (int i = 0; i < pieces; ++i) {
                    const float a = at(i, pieces), b = at(i + 1, pieces);
                    for (const float side : {-1.f, 1.f}) {
                        for (std::size_t k = 0; k + 1 < section.size(); ++k) {
                            const Corner &p = section[k], &q = section[k + 1];
                            const auto corner = [&](float s, const Corner& c) {
                                Vector3 v = place(s, side * c.l, c.up);
                                if (c.l < half - 0.1f) v.y = place(s, side * half, c.up).y * (c.l / half) + mix(place(s, half, c.up).y, place(s, -half, c.up).y, 0.5f) * (1.f - c.l / half);
                                return v;
                            };
                            const std::vector<Vector3> quad = side > 0.f ? std::vector{corner(a, p), corner(a, q), corner(b, q), corner(b, p)}
                                                                         : std::vector{corner(a, p), corner(b, p), corner(b, q), corner(a, q)};
                            auto turned = quad;
                            std::reverse(turned.begin(), turned.end());
                            const bool isTop = k < 3;
                            const Vector3 n = (quad[1] - quad[0]).cross(quad[2] - quad[0]);
                            const bool isRight = isTop ? n.y > 0.f || (k == 1 && n.dot(aside(a) * -side) > 0.f) : k == 3 ? n.dot(aside(a) * side) > 0.f : n.y < 0.f;
                            parts.cast.face(isRight ? quad : turned, p.shade < 0.65f || k == 0 ? (k == 0 ? 0.6f : 0.9f) : p.shade);
                        }
                    }
                }
                // The parapet, 1.2 m high, its posts right behind the guardrail's beam where there is one.
                for (const float side : {-1.f, 1.f}) {
                    const float l = side * (inner + kRailOut + 0.035f), s0 = from + 0.25f, run = length - 0.5f;
                    const int posts = std::max(2, static_cast<int>(std::lround(run / 2.f)));
                    const auto spot = [&](float t, float up) { return place(s0 + run * t, l, up); };
                    for (int k = 0; k <= posts; ++k) {
                        const float t = static_cast<float>(k) / static_cast<float>(posts);
                        bar(parts.steel, spot(t, kKerb), spot(t, 1.19f), 0.032f, 0.032f, 10);
                        bar(parts.steel, spot(t, kKerb + 0.005f), spot(t, kKerb + 0.035f), 0.085f, 0.085f, 12);// its foot
                    }
                    const int bits = 2 * posts;
                    for (const auto& [up, radius] : {std::pair{1.2f, 0.038f}, {0.9f, 0.022f}, {kRailUp, 0.022f}, {0.3f, 0.022f}}) {
                        if (up == kRailUp && road.options.guardrails) continue;
                        for (int k = 0; k < bits; ++k) bar(parts.steel, spot(static_cast<float>(k) / static_cast<float>(bits), up), spot(static_cast<float>(k + 1) / static_cast<float>(bits), up), radius, radius, 10);
                    }
                }
            } else {
                // Two beams or three, planks across them, and boards to hold on to.
                constexpr float kPlank = 0.145f, kThick = 0.048f, kLow = 0.15f;
                const float deep = std::max(over.deep - kThick - 0.02f, 0.14f);
                for (const float share : edge > 1.3f ? std::vector{-0.72f, 0.f, 0.72f} : std::vector{-0.68f, 0.68f}) {
                    for (int i = 0; i < pieces; ++i) {
                        const float a = at(i, pieces), b = at(i + 1, pieces);
                        timber(parts.wood, place(a, share * edge, -kThick - deep), place(b, share * edge, -kThick - deep), aside(a), kLow, deep, rng);
                    }
                }
                const int planks = std::max(4, static_cast<int>(length / (kPlank + 0.008f)));
                for (int k = 0; k < planks; ++k) {
                    const float s = from + length * (static_cast<float>(k) + 0.5f) / static_cast<float>(planks), more = rng.nextFloat(0.f, 0.025f);
                    const Vector3 a = place(s, -edge - more, 0), b = place(s, edge + more, 0);
                    // Level across, a hair below what is walked on at the edges.
                    const float y = place(s, 0.f, 0).y - kThick + rng.nextFloat(-0.002f, 0.001f);
                    timber(parts.wood, {a.x, y, a.z}, {b.x, y, b.z}, Vector3(along(s).x, 0, along(s).z).normalize(), kPlank, kThick, rng);
                }
                for (const float side : {-1.f, 1.f}) {
                    const float l = side * (edge - 0.05f), s0 = over.s0 - 0.3f, run = over.length + 0.6f;
                    const int posts = std::max(2, static_cast<int>(std::lround(run / 1.7f)));
                    const auto spot = [&](int k, float off, float up) {
                        const float s = s0 + run * static_cast<float>(k) / static_cast<float>(posts);
                        Vector3 v = place(s, l + side * off, 0);
                        v.y = place(s, 0.f, 0).y + up;
                        return v;
                    };
                    for (int k = 0; k <= posts; ++k) {
                        const float s = s0 + run * static_cast<float>(k) / static_cast<float>(posts);
                        timber(parts.wood, spot(k, 0.f, -kThick - 0.5f * deep), spot(k, 0.f, 1.16f), aside(s), 0.095f, 0.095f, rng);
                    }
                    for (int k = 0; k < posts; ++k) {
                        const float s = s0 + run * static_cast<float>(k) / static_cast<float>(posts);
                        Vector3 more = along(s) * 0.045f;
                        timber(parts.wood, spot(k, 0.f, 1.16f) - more, spot(k + 1, 0.f, 1.16f) + more, aside(s), 0.14f, 0.045f, rng);
                        for (const float up : {0.12f, 0.42f, 0.72f}) timber(parts.wood, spot(k, -0.065f, up) - more, spot(k + 1, -0.065f, up) + more, aside(s), 0.028f, 0.12f, rng);
                    }
                }
            }

            // The abutments, and the wings that keep the bank beside them.
            for (const int end : {0, 1}) {
                const float way = end == 0 ? 1.f : -1.f, face = end == 0 ? over.s0 : over.s0 + over.length;
                const Frame f = road.frame(road.wrap(face));
                const Vector3 forward(f.tx * way, 0, f.tz * way), side(-f.tz, 0, f.tx), foot(f.x, 0, f.z);
                const auto groundAt = [&](float l, float on) { return heightAt(foot.x + side.x * l + forward.x * on, foot.z + side.z * l + forward.z * on); };
                const float hidden = road.isWalkway ? -over.deep - 0.02f : -0.33f;
                std::vector<Rib> ribs;
                for (int k = 0; k <= 8; ++k) {
                    const float l = edge * (0.25f * static_cast<float>(k) - 1.f);
                    ribs.push_back({l, road.own(f, l) + hidden, std::min(groundAt(l, 0.05f), groundAt(l, 0.5f)) - 0.4f});
                }
                wall(parts.cast, foot, side, forward, 0.f, kOver, ribs);
                for (const float to : {-1.f, 1.f}) {
                    std::vector<Rib> wing;
                    for (float u = edge - 0.02f; u < edge + 5.f; u += 0.2f) {
                        const float behind = groundAt(to * u, -kOver - 0.25f), before = std::min(groundAt(to * u, 0.05f), groundAt(to * u, 0.4f));
                        wing.push_back({to * u, std::max(behind, before) + 0.10f, before - 0.4f});
                        // As far as the ground makes a step there, and is no bank as it is beside it.
                        if (groundAt(to * u, -kBesideAbutment - 0.12f) - groundAt(to * u, -kBesideAbutment + 0.12f) < 0.3f && u > edge + 0.3f) break;
                    }
                    if (to < 0.f) std::reverse(wing.begin(), wing.end());
                    wall(parts.cast, foot, side, forward, -0.06f, kOver - 0.04f, straightened(wing));
                }
            }
            finish(parts, "bridge");
        }
    }

    // ── culverts ────────────────────────────────────────────────────────────

    for (std::size_t number = 0; number < culverts.size(); ++number) {
        const Culvert& c = culverts[number];
        Parts parts;
        const float up = (1.f - 2.f * kPipeStones) * c.radius;// its middle above the stones
        constexpr float kFront = 0.04f, kBack = 0.26f, kOut = 0.10f;
        for (const int e : {0, 1}) {
            wetFrom(parts.cast);
            const auto& end = c.ends[e];
            const auto heightBy = [&](float u, bool isBefore) {
                return heightAt(end.middle.x + end.along.x * u, end.middle.z + end.along.z * u, {-1, Zone::Open, static_cast<int>(2 * number) + e, isBefore});
            };
            std::vector<Rib> ribs;
            const float crown = end.middle.y + up + c.radius + kPipeWall + 0.12f;
            const int n = std::max(8, static_cast<int>((end.left + end.right) / 0.2f));
            for (int k = 0; k <= n; ++k) {
                const float u = mix(-end.left, end.right, static_cast<float>(k) / static_cast<float>(n)), before = heightBy(u, true);
                const float over = std::abs(u) < c.radius + 0.25f ? crown : -1e9f;
                ribs.push_back({u, std::max({heightBy(u, false) + 0.08f, before + 0.06f, over}), std::min(before, end.middle.y) - 0.35f});
            }
            wall(parts.cast, end.middle, end.along, end.out, kFront, kBack, straightened(ribs), c.radius, end.middle.y + up);
        }

        // The pipe, from a little before the one wall to a little before the other.
        parts.cast.light = [](const Vector3&) { return 1.f; };
        constexpr int kSides = 32;
        const auto &a = c.ends[0], &b = c.ends[1];
        const Vector3 before = a.middle + a.out * kOut, behind = b.middle + b.out * kOut;
        const float length = std::hypot(behind.x - before.x, behind.z - before.z);
        const auto ring = [&](float t, float angle, float radius) {
            Vector3 across = (a.along * (1.f - t) - b.along * t).normalize();
            return before + (behind - before) * t + across * (radius * std::cos(angle)) + kUp * (up + radius * std::sin(angle));
        };
        std::vector<float> at{0.f};
        for (const float s : {0.3f, 0.7f, 1.2f, 2.f, 3.f}) {
            if (s < 0.5f * length) at.push_back(s / length);
        }
        for (std::size_t k = at.size(); k-- > 0;) at.push_back(1.f - at[k]);
        for (std::size_t k = 0; k + 1 < at.size(); ++k) {
            for (int i = 0; i < kSides; ++i) {
                const float g = math::TWO_PI * static_cast<float>(i) / kSides, h = math::TWO_PI * static_cast<float>(i + 1) / kSides;
                const auto shade = [&](float t) { return lightInPipe(std::min(t, 1.f - t) * length, c.radius); };
                std::vector<Vector3> quad{ring(at[k], g, c.radius), ring(at[k], h, c.radius), ring(at[k + 1], h, c.radius), ring(at[k + 1], g, c.radius)};
                const Vector3 middle = ring(0.5f * (at[k] + at[k + 1]), g, 0.f);
                if ((quad[1] - quad[0]).cross(quad[2] - quad[0]).dot(middle - quad[0]) < 0.f) std::reverse(quad.begin(), quad.end());
                const auto first = parts.cast.colours.size();
                parts.cast.face(quad);
                for (std::size_t v = 0; v < 4 && first + 3 * v + 2 < parts.cast.colours.size(); ++v) {
                    const float t = (quad[v] - before).dot(behind - before) / (length * length), l = shade(std::clamp(t, 0.f, 1.f));
                    for (int d = 0; d < 3; ++d) parts.cast.colours[first + 3 * v + d] = l;
                }
            }
        }
        for (const float t : {0.f, 1.f}) {// its rim, and the outside of what is before the wall
            const Vector3 outward = t == 0.f ? a.out : b.out;
            for (int i = 0; i < kSides; ++i) {
                const float g = math::TWO_PI * static_cast<float>(i) / kSides, h = math::TWO_PI * static_cast<float>(i + 1) / kSides, r = c.radius + kPipeWall;
                std::vector<Vector3> rim{ring(t, g, c.radius), ring(t, g, r), ring(t, h, r), ring(t, h, c.radius)};
                if ((rim[1] - rim[0]).cross(rim[2] - rim[0]).dot(outward) < 0.f) std::reverse(rim.begin(), rim.end());
                parts.cast.face(rim, 0.92f);
                std::vector<Vector3> side{ring(t, g, r), ring(t, h, r), ring(t, h, r) - outward * (kOut - kFront), ring(t, g, r) - outward * (kOut - kFront)};
                if ((side[1] - side[0]).cross(side[2] - side[0]).dot(side[0] - ring(t, g, 0.f)) < 0.f) std::reverse(side.begin(), side.end());
                parts.cast.face(side, 0.85f);
            }
        }
        finish(parts, "culvert");
    }

    // ── over a stream on foot ───────────────────────────────────────────────

    for (std::size_t number = 0; number < trails.size(); ++number) {
        const Trail& trail = trails[number];
        for (const auto& logs : trail.logs) {
            Parts parts;
            math::Rng rng(static_cast<std::uint64_t>(std::lround(std::abs(logs.from.x) * 31.f + std::abs(logs.from.z) * 17.f)) + number);
            const Vector3 run = logs.to - logs.from, way = Vector3(run).normalize(), side = Vector3(-way.z, 0, way.x).normalize();
            const float length = run.length();
            const bool isBridge = length > kLongestLogs;
            const float wide = isBridge ? std::max(trail.options.width, 0.8f) : std::clamp(trail.options.width, 0.5f, 1.2f);
            // A split log, its flat side up.
            const auto half = [&](const Vector3& a, const Vector3& b, float radius) {
                constexpr int kSides = 8;
                Vector3 along = Vector3(b - a).normalize(), across = Vector3(-along.z, 0, along.x).normalize(), up = Vector3(across).cross(along).normalize();
                if (up.y < 0.f) up.multiplyScalar(-1.f);
                const float v = (b - a).length(), u0 = rng.nextFloat(), thin = rng.nextFloat(0.82f, 0.95f);
                const auto first = parts.wood.add(a - across * radius, up, u0, 0.f);
                parts.wood.add(a + across * radius, up, u0 + 4.f * radius, 0.f);
                parts.wood.add(b + across * (radius * thin), up, u0 + 4.f * radius, v);
                parts.wood.add(b - across * (radius * thin), up, u0, v);
                parts.wood.quad(first, first + 1, first + 2, first + 3);
                std::array<std::array<unsigned int, kSides + 1>, 2> ends{};
                std::array<std::array<Vector3, kSides + 1>, 2> rims;
                for (const int e : {0, 1}) {
                    const float r = e == 0 ? radius : radius * thin;
                    for (int k = 0; k <= kSides; ++k) {
                        const float g = math::PI * static_cast<float>(k) / kSides;
                        const Vector3 n = across * std::cos(g) - up * std::sin(g);
                        rims[e][k] = (e == 0 ? a : b) + n * r;
                        ends[e][k] = parts.wood.add(rims[e][k], n, u0 + 0.5f + 0.7f * static_cast<float>(k) / kSides, e == 0 ? 0.f : v);
                    }
                }
                const auto seenFrom = [&](unsigned int i, unsigned int j, unsigned int k, const Vector3& p, const Vector3& q, const Vector3& r, const Vector3& facing) {
                    if ((q - p).cross(r - p).dot(facing) > 0.f) parts.wood.face(i, j, k);
                    else parts.wood.face(i, k, j);
                };
                for (int k = 0; k < kSides; ++k) {
                    const Vector3 facing = across * std::cos(math::PI * (static_cast<float>(k) + 0.5f) / kSides) - up * std::sin(math::PI * (static_cast<float>(k) + 0.5f) / kSides);
                    seenFrom(ends[0][k], ends[0][k + 1], ends[1][k], rims[0][k], rims[0][k + 1], rims[1][k], facing);
                    seenFrom(ends[0][k + 1], ends[1][k + 1], ends[1][k], rims[0][k + 1], rims[1][k + 1], rims[1][k], facing);
                }
                for (const int e : {0, 1}) {
                    const Vector3 facing = e == 0 ? along * -1.f : along;
                    std::array<unsigned int, kSides + 1> cut{};
                    for (int k = 0; k <= kSides; ++k) cut[k] = parts.wood.add(rims[e][k], facing, u0 + 0.1f * static_cast<float>(k), 0.02f * static_cast<float>(k % 3));
                    for (int k = 1; k < kSides; ++k) seenFrom(cut[0], cut[k], cut[k + 1], rims[e][0], rims[e][k], rims[e][k + 1], facing);
                }
            };
            const auto sleeper = [&](const Vector3& at, float top, float radius) {
                const Vector3 middle(at.x, top - radius, at.z), more = side * (0.5f * wide + 0.18f);
                bar(parts.wood, middle - more, middle + more, radius, radius * 0.92f, 12, 2.f);
            };
            if (!isBridge) {
                const int count = std::clamp(static_cast<int>(std::lround(wide / 0.25f)), 2, 4);
                const float radius = 0.5f * wide / static_cast<float>(count);
                for (int k = 0; k < count; ++k) {
                    const Vector3 off = side * (wide * ((static_cast<float>(k) + 0.5f) / static_cast<float>(count) - 0.5f));
                    const float low = rng.nextFloat(0.f, 0.012f);
                    half(logs.from + off - way * rng.nextFloat(0.f, 0.14f) - kUp * low, logs.to + off + way * rng.nextFloat(0.f, 0.14f) - kUp * low, radius * 0.97f);
                }
                for (const auto& [end, sign] : {std::pair{logs.from, 1.f}, {logs.to, -1.f}}) sleeper(end + way * (0.22f * sign), end.y + way.y * 0.22f * sign - 0.8f * radius, 0.10f);
            } else {
                constexpr float kThick = 0.045f, kPlank = 0.145f;
                const float radius = std::clamp(length / 45.f, 0.11f, 0.2f);
                for (const float share : {-0.3f, 0.3f}) {
                    const Vector3 down = side * (share * wide) - kUp * (kThick + radius);
                    bar(parts.wood, logs.from + down - way * 0.1f, logs.to + down + way * 0.1f, radius, radius * 0.9f, 16, 4.f);
                }
                for (const auto& [end, sign] : {std::pair{logs.from, 1.f}, {logs.to, -1.f}}) sleeper(end + way * (0.25f * sign), end.y - kThick - 1.7f * radius, 0.13f);
                const int planks = static_cast<int>(length / (kPlank + 0.01f));
                for (int k = 0; k < planks; ++k) {
                    const Vector3 at = logs.from + run * ((static_cast<float>(k) + 0.5f) / static_cast<float>(planks)) - kUp * (kThick + rng.nextFloat(0.f, 0.003f));
                    const float more = 0.5f * wide + rng.nextFloat(0.f, 0.03f);
                    timber(parts.wood, at - side * more, at + side * more, way, kPlank, kThick, rng);
                }
                const int posts = std::max(2, static_cast<int>(std::lround(length / 1.9f)));// something to hold on to, on one side
                const auto post = [&](int k, float up) { return logs.from + run * ((static_cast<float>(k) + 0.1f) / (static_cast<float>(posts) + 0.2f)) + side * (0.5f * wide + 0.03f) + kUp * up; };
                for (int k = 0; k <= posts; ++k) bar(parts.wood, post(k, -0.28f), post(k, 1.02f), 0.04f, 0.036f, 10, 1.f);
                for (int k = 0; k < posts; ++k) {
                    bar(parts.wood, post(k, 0.98f) - way * 0.08f, post(k + 1, 0.98f) + way * 0.08f, 0.036f, 0.034f, 10, 1.f);
                    bar(parts.wood, post(k, 0.52f), post(k + 1, 0.52f), 0.026f, 0.026f, 8, 1.f);
                }
            }
            finish(parts, isBridge ? "footbridge" : "logs");
        }
    }
    return out;
}
