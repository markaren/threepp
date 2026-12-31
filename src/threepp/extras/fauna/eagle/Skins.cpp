#include "Skins.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/geometry/Bake.hpp"
#include "threepp/extras/geometry/Unwrap.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <array>
#include <functional>
#include <optional>

using namespace threepp;
using namespace threepp::fauna::eagle;

namespace {

    constexpr float kNeck = -74.f;// where head and trunk meet, under the hackles

    struct Paint {
        Vector3 colour;
        float height, rough;// (mm)

        void over(const Vector3& c, float share) { colour = mix(colour, c, saturate(share)); }
        // The one, going over into the other.
        void turn(float share, float toHeight, float toRough) { height = mix(height, toHeight, share), rough = mix(rough, toRough, share); }
    };

    struct BakeOptions {
        Box3 box;
        float cell, off, reach, shade;
        int size;
    };

    template<class Solid, class Painter, class Hidden>
    Skin baked(const Solid& solid, const BakeOptions& o, const Painter& paint, const Hidden& hidden) {
        const auto whole = sdf::mesh(solid, o.box, o.cell, {.crumbs = 0.02f});
        const auto detailed = whole.geometry();
        // Where it was cut off inside the bird nothing is seen.
        std::vector<unsigned int> index;
        for (std::size_t i = 0; i + 2 < whole.index.size(); i += 3) {
            const unsigned int *t = &whole.index[i];
            if (!hidden((whole.positions[t[0]] + whole.positions[t[1]] + whole.positions[t[2]]) * (1.f / 3.f))) index.insert(index.end(), t, t + 3);
        }
        constexpr unsigned int kNone = ~0u;
        std::vector<unsigned int> number(whole.positions.size(), kNone);
        std::vector<float> places;
        for (auto& i : index) {
            if (number[i] == kNone) {
                number[i] = static_cast<unsigned int>(places.size() / 3);
                const Vector3& p = whole.positions[i];
                places.insert(places.end(), {p.x, p.y, p.z});
            }
            i = number[i];
        }
        auto open = BufferGeometry::create();
        open->setAttribute("position", FloatBufferAttribute::create(places, 3));
        open->setIndex(index);
        const auto light = thinGeometry(*open, o.off);
        light->computeVertexNormals();
        const auto flat = unwrap(*light, {.size = o.size});

        const Bake bake(*flat.geometry, o.size);
        const auto spots = bake.onto(*detailed, o.reach);
        const auto lies = spots.interpolate(sdf::occlusion(sdf::inBatches(std::cref(solid)), whole.positions, whole.normals, o.shade), 1);
        const std::size_t count = spots.positions.size();
        std::vector<float> colour(3 * count), heights(count), shade(3 * count, 0.f);
        ThreadPool::shared().parallelFor(0, static_cast<int>(count), [&](int i) {
            const auto k = static_cast<std::size_t>(i);
            const Paint p = paint(spots.positions[k], spots.normals[k]);
            colour[3 * k] = saturate(p.colour.x), colour[3 * k + 1] = saturate(p.colour.y), colour[3 * k + 2] = saturate(p.colour.z);
            heights[k] = p.height;
            shade[3 * k] = saturate(lies[k]), shade[3 * k + 1] = std::clamp(p.rough, 0.05f, 1.f);
        }, 1024);

        Skin out;
        out.colour = bake.texture(colour, 3, true);
        out.shade = bake.texture(shade, 3, false);
        out.normals = bake.normalMap(bake.relief(heights, spots.positions, spots.normals));
        const auto& at = flat.geometry->getAttribute<float>("position")->array();
        const auto& uv = flat.geometry->getAttribute<float>("uv")->array();
        for (std::size_t i = 0; i < at.size(); i += 3) out.at.emplace_back(at[i], at[i + 1], at[i + 2]);
        for (std::size_t i = 0; i < uv.size(); i += 2) out.uv.emplace_back(uv[i], uv[i + 1]);
        const auto& triangles = flat.geometry->getIndex()->array();
        out.index.assign(triangles.begin(), triangles.end());
        out.vertices = flat.vertices;
        return out;
    }

    // ---------------------------------------------------------------- the coat of head and trunk

    // The feathers of the face part round the eye and sweep down behind the mouth.
    float partingOfTheFace(float down, float angle) {
        const float z = -down, side = std::cos(angle) < 0.f ? -1.f : 1.f, y = 27.f * std::sin(angle);
        const float away = std::exp(-(square((z + 2.f) / 15.f) + square(y / 13.f))) * (y < 0.f ? -1.f : 1.f) * ramp(6.f, -12.f, z) * 0.55f;
        return side * (away - 0.30f * ramp(8.f, -14.f, y) * ramp(40.f, 5.f, z) * ramp(-80.f, -30.f, z));
    }

    // Every small feather from the bill to the tail, on two charts that overlap on the neck.
    class CoatOfBody {
    public:
        CoatOfBody(const Shape& shape, const Pictures& pictures, const Loft& perched, const Tint& tint, const CoatPlan& plan, float finer, std::uint64_t seed): shape_(shape) {
            const float eyes = perched.eyes();
            const auto radius = [&](float down) {
                const auto s = shape.station(-down);
                return 0.25f * (2.f * s.wide + s.up + s.down);
            };
            Chart::Rows rows;
            rows.spacing = [&](float down) { const Coat c = plan(eyes + down / kMetre); return Vector2(0.82f * c.down, 0.86f * c.across); };
            rows.size = [&](float down) { const Coat c = plan(eyes + down / kMetre); return Vector2(c.length, c.width); };
            rows.colour = [&](float down, float angle) { return greyer(tint(eyes + down / kMetre, angle)) * 1.12f; };
            const std::vector<Feather> hackles{Feather::Hackle, Feather::Hackle, Feather::Hackle, Feather::ContourDark}, contours{Feather::Contour, Feather::Contour, Feather::ContourDark};
            ThreadPool::shared().parallelFor(0, 2, [&](int which) {
                Dice dice(seed + static_cast<std::uint64_t>(which));
                Chart::Rows r = rows;
                if (which == 0) {
                    head_.emplace(pictures, -46.f, 96.f, 0.10f * finer, greyer(tint(eyes, 0.f)) * 0.45f, radius);
                    r.kinds = hackles, r.start = -45.f, r.stop = 92.f, r.rise = 0.028f, r.spread = 0.17f, r.turn = partingOfTheFace;
                    head_->fill(dice, r);
                } else {
                    body_.emplace(pictures, 40.f, 575.f, 0.21f * finer, greyer(rgb(52, 38, 28)), radius);
                    r.kinds = contours, r.start = 185.f, r.stop = 572.f, r.rise = 0.022f, r.pale = 0.06f;
                    body_->fill(dice, r);
                    r.kinds = hackles, r.start = -10.f, r.stop = 185.f, r.rise = 0.025f, r.spread = 0.17f, r.pale = 0.f;
                    body_->fill(dice, r);
                }
            });
        }

        [[nodiscard]] Chart::Look operator()(const Vector3& p) const {
            const float angle = std::atan2(p.y - shape_.station(p.z).middle, p.x), near = ramp(82.f, 66.f, -p.z);
            if (near >= 1.f) return head_->at(-p.z, angle);
            const auto body = body_->at(-p.z, angle);
            if (near <= 0.f) return body;
            const auto head = head_->at(-p.z, angle);
            return {mix(body.colour, head.colour, near), mix(body.height, head.height, near)};
        }

    private:
        const Shape& shape_;
        std::optional<Chart> head_, body_;
    };

    // ---------------------------------------------------------------- the face

    Paint paintOfHead(const Shape& shape, const CoatOfBody& coat, const Bare& bareSkin, const Vector3& p) {
        const float x = std::abs(p.x), y = p.y, z = p.z;
        const Vector3 m(x, y, z);
        const auto n = [&](float size, int seed) { return sdf::noise(p * (1.f / size), seed); };
        const auto feathers = coat(p);
        Paint out{feathers.colour, feathers.height, 0.72f + 0.06f * n(1.5f, 1)};

        // The lores: thin pale bristles over yellowish skin, denser toward the brow. They are short strokes that run back from the
        // bill, a little up over the eye and down under it.
        const float bare = bareSkin(z, y) + 0.8f * n(1.3f, 3) + 0.35f * n(0.4f, 4), eyeFar = (m - kEye).length();
        float lore = std::exp(-square(square((z - 24.f) / 15.f) + square((y - 1.5f - 0.10f * (z - 20.f)) / 9.f))) * ramp(12.f, 5.f, bare - 6.f);
        lore = std::max(lore, 0.8f * ramp(5.5f, 1.f, bare));
        if (lore > 0.f) {
            constexpr float kLean = 0.32f;
            const auto strands = sdf::cells({(y - kLean * z) / 0.42f, (z + kLean * y) / 2.6f, x / 6.f}, 5, 0.9f);
            const float streak = saturate(1.f - 1.5f * strands.nearest), cover = saturate(1.7f * streak) * ramp(-0.2f, 3.f, bare);
            out.over(mix(rgb(196, 172, 104) * (0.80f + 0.16f * n(0.7f, 6)), rgb(218, 208, 184) * (0.72f + 0.42f * strands.number), cover), lore);
            out.height = mix(out.height, 0.22f * streak, lore);
        }

        // The bare yellow parts.
        const float on = ramp(0.35f, -0.35f, bare);
        if (on > 0.f) {
            out.over(rgb(216, 170, 66) * (1.f + 0.10f * n(3.f, 7) + 0.05f * n(0.5f, 8)), on);
            const bool horny = shape.beyondCere(m);
            const float toCere = shape.toCere(m), cere = horny ? 0.f : on * ramp(0.4f, 1.6f, toCere);
            const auto grains = sdf::cells(p * (1.f / 0.75f), 9);
            out.turn(on, 0.05f * saturate(1.f - 1.4f * square(grains.nearest)) * cere, 0.42f + 0.05f * n(0.8f, 10));
            out.colour *= 1.f - 0.10f * cere * (grains.number - 0.3f);
            // The horn: warm yellow, paler and greyer to the tip, worn in fine lines that follow its curve.
            if (const float front = horny ? on * ramp(0.f, 0.9f, toCere) : 0.f; front > 0.f) {
                const bool upper = shape.upperBill(m) < 0.8f;
                const float round = std::hypot(z - 54.f, y + 9.f), t = std::clamp(std::atan2(y + 9.f, z - 54.f), -1.2f, 2.2f);// 1.6 at the cere, below 0 at the tip
                const float layers = sdf::noise({round / 0.9f, 2.2f * t, 0.05f * x}, 11), worn = sdf::ridged({round / 4.f, 2.6f * t, x / 9.f}, 4, 12), chalk = 0.20f * saturate(3.f * (worn - 0.55f));
                if (upper) {
                    Vector3 horn = mix(rgb(228, 204, 144), rgb(222, 178, 82), ramp(0.1f, 1.5f, t));
                    horn = mix(horn, rgb(206, 190, 156), ramp(-0.05f, -0.55f, t)) * (1.f + 0.045f * layers + 0.05f * n(5.f, 13));
                    out.over(mix(horn, rgb(244, 232, 200), chalk), front);
                } else {
                    out.over(rgb(212, 164, 76) * (1.f + 0.05f * layers), front * ramp(0.5f, 14.f, toCere));
                }
                out.height += front * (0.020f * layers + 0.03f * saturate(worn - 0.4f));
                out.rough = mix(out.rough, 0.30f + 0.07f * n(4.f, 14) + 0.25f * chalk, front);
                out.over(rgb(196, 140, 52), 0.5f * front * std::exp(-square(shape.toMouth(m) / 0.9f)));// stained along the cutting edge
            }
        }
        // Inside the nostril and the mouth.
        {
            const float a = z - kNostril.x, b = y - kNostril.y;
            if (x > 3.f) out.over(rgb(38, 24, 12), ramp(1.02f, 0.72f, std::hypot((a * kSlant.x + b * kSlant.y) / 5.f, (b * kSlant.x - a * kSlant.y) / 1.7f)));
            if (z > -8.f && y < 4.f) out.over(rgb(52, 30, 18), ramp(0.45f, 0.05f, shape.slit(m)) * ramp(-0.2f, 0.6f, std::abs(z - 2.f)));
        }
        // The ring round the eye, dusky on the upper lid, and the dark skin behind it.
        float ring = 0.f;
        if (eyeFar < kEyeRadius + 3.4f) {
            const auto lids = shape.lids(m);
            if (lids.front > 0.f) {
                ring = ramp(1.62f, 1.42f, lids.oval);
                out.over(mix(rgb(200, 156, 62), rgb(104, 78, 42), ramp(-2.f, 3.f, y - kEye.y)) * (1.f + 0.12f * n(0.9f, 15)), ring);
                if (eyeFar < kEyeRadius + 2.f) out.over(rgb(40, 28, 16), ramp(1.05f, 0.98f, lids.oval));
                out.turn(ring, 0.03f * n(0.7f, 16), 0.40f);
            }
        }
        // Brow and hollow before the eye are darker.
        out.colour *= 1.f - 0.38f * std::exp(-(square((z - 10.f) / 14.f) + square((y - 5.5f) / 3.2f))) * ramp(10.f, 16.f, x) * (1.f - ring);
        return out;
    }

    // ---------------------------------------------------------------- the feet

    // Where on the foot a point is: the limb it belongs to, 4 being the shank, how far along that and the angle round it, 0 on top.
    class Limbs {
    public:
        explicit Limbs(const Shape& shape) {
            for (int i = 0; i < 5; ++i) {
                const auto line = curve(i < 4 ? shape.toes()[static_cast<std::size_t>(i)].joints : shape.shank(), 70);
                const auto far = distances(line);
                const Vector3 top = i < 4 ? Vector3(0.f, 1.f, 0.f) : Vector3(0.f, 0.f, 1.f);
                for (std::size_t k = 0; k < line.size(); ++k) {
                    const Vector3 t = unit(line[std::min(k + 1, line.size() - 1)] - line[k > 0 ? k - 1 : 0]), side = unit(cross(top, t));
                    places_.push_back({line[k], t, side, cross(t, side), far[k], i});
                }
                length_[static_cast<std::size_t>(i)] = far.back();
            }
        }
        struct Spot {
            int limb;
            float along, round, length;
        };
        [[nodiscard]] Spot operator()(const Vector3& p) const {
            const Place* best = nullptr;
            float near = 1e9f;
            for (const auto& q : places_) {
                const float x = p.x - q.at.x, y = p.y - q.at.y, z = p.z - q.at.z, d = x * x + y * y + z * z;
                if (d < near) near = d, best = &q;
            }
            const Vector3 v = p - best->at;
            return {best->limb, best->far + v.dot(best->way), std::atan2(v.dot(best->side), v.dot(best->up)), length_[static_cast<std::size_t>(best->limb)]};
        }

    private:
        struct Place {
            Vector3 at, way, side, up;
            float far;
            int limb;
        };
        std::vector<Place> places_;
        std::array<float, 5> length_{};
    };

    Paint paintOfFoot(const Shape& shape, const Limbs& limbs, const Vector3& p) {
        const auto n = [&](float size, int seed) { return sdf::noise(p * (1.f / size), seed); };
        const auto [limb, at, round, length] = limbs(p);
        // Round grains all over, finer beneath; flat plates across the top of the outer toe and down the front of the shank.
        const auto grain = sdf::cells(p * (1.f / 2.1f), 3), fine = sdf::cells(p * (1.f / 1.15f), 4);
        const float beneath = ramp(1.7f, 2.3f, std::abs(round)), gap = saturate((grain.next - grain.nearest) / 0.28f);
        const float small = saturate(1.f - 1.6f * square(fine.nearest));
        Paint out{{}, mix(0.42f * std::sqrt(gap) * (1.f - 0.35f * square(grain.nearest)), 0.24f * small, beneath), 0.f};
        float line = mix(gap, 0.55f + 0.45f * small, beneath);
        const bool toe = limb < 4;
        const float width = toe ? 1.02f : 0.85f, start = toe ? 0.40f * length : 26.f;
        const float plate = ramp(width + 0.12f, width - 0.12f, std::abs(round) + 0.10f * n(3.f, 5)) * ramp(start, start + 5.f, at);
        const float phase = at / (toe ? 4.3f : 6.4f) + 0.10f * round * round + 0.10f * n(6.f, 6), f = phase - std::floor(phase);
        const float shield = ramp(0.f, 0.13f, f) * ramp(1.f, 0.94f, f);
        out.height = mix(out.height, 0.62f * shield * (0.55f + 0.45f * f), plate);
        line = mix(line, shield, plate);
        out.colour = mix(rgb(150, 104, 34) * 0.8f, rgb(212, 162, 54) * (1.f + 0.10f * n(9.f, 7) + 0.10f * (grain.number - 0.5f)), line);
        out.over(rgb(214, 176, 92), 0.35f * beneath);
        out.over(rgb(240, 208, 120), 0.35f * saturate(n(2.5f, 8) + 0.1f) * plate * shield);
        out.rough = 0.52f - 0.10f * plate * shield + 0.10f * beneath;
        // Claws: slate, near black, polished on the back of the curve and pale where the skin ends.
        for (int i = 0; i < 4; ++i) {
            const auto& t = shape.toes()[static_cast<std::size_t>(i)];
            const Vector3& tip = t.joints.back();
            if ((p - tip).length() > 1.6f * t.claw) continue;
            const float past = (p - tip).dot(t.ahead) + 0.35f * (p.y - tip.y), d = shape.talon(p, i);
            if ((p - tip).length() < 11.f) out.over(rgb(206, 184, 136), 0.35f * std::exp(-square((past - 2.f) / 1.3f)));
            const float horn = ramp(0.45f, 0.10f, d) * ramp(1.6f, 2.8f, past + 0.5f * n(1.5f, 20));
            if (horn <= 0.f) continue;
            const float grown = sdf::noise({1.2f * std::atan2(p.y, past), 3.f * d, p.dot(cross(t.ahead, {0.f, 1.f, 0.f})) / 0.5f}, 21);
            out.over(mix(rgb(44, 44, 47) * (1.f + 0.22f * grown + 0.20f * n(4.f, 22)), rgb(112, 104, 92), 0.35f * ramp(8.f, 1.f, past)), horn);
            out.turn(horn, 0.02f * grown, 0.30f + 0.08f * n(3.f, 23));
        }
        return out;
    }

}// namespace

std::vector<Vector3> Skin::facing(const std::vector<Vector3>& places) const {
    std::vector<Vector3> sum(static_cast<std::size_t>(*std::max_element(vertices.begin(), vertices.end())) + 1), out;
    for (std::size_t i = 0; i + 2 < index.size(); i += 3) {
        const Vector3& a = places[index[i]];
        const Vector3 n = cross(places[index[i + 1]] - a, places[index[i + 2]] - a);
        for (std::size_t k = 0; k < 3; ++k) sum[vertices[index[i + k]]] += n;
    }
    out.reserve(places.size());
    for (const unsigned int v : vertices) out.push_back(unit(sum[v]));
    return out;
}

Skins threepp::fauna::eagle::makeSkins(const Shape& shape, const Pictures& pictures, const Loft& perched, const Tint& tint, const CoatPlan& plan, const Bare& bare, int size, std::uint64_t seed) {
    // Smaller pictures need no finer solids.
    const float finer = std::sqrt(3072.f / static_cast<float>(std::max(size, 1024)));
    const auto part = [&](int of3072) { return std::max(size * of3072 / 3072, 128); };
    const auto none = [](const Vector3&) { return false; };
    Skins out;
    const CoatOfBody coat(shape, pictures, perched, tint, plan, finer, seed);
    const std::array<std::function<void()>, 5> skins{
            [&] {
                out.head = baked([&](const Vector3& p) { return shape.head(p); }, {Box3({-60.f, -62.f, kNeck - 2.f}, {60.f, 48.f, 92.f}), 0.30f * finer, 0.08f, 1.f, 6.f, part(3072)},
                                 [&](const Vector3& p, const Vector3&) { return paintOfHead(shape, coat, bare, p); }, [](const Vector3& c) { return c.z < kNeck - 1.9f; });
            },
            [&] {
                out.trunk = baked([&](const Vector3& p) { return shape.trunk(p); }, {Box3({-125.f, -125.f, -562.f}, {125.f, 105.f, kNeck + 2.f}), 1.2f * finer, 0.30f, 2.f, 30.f, part(3072)},
                                  [&](const Vector3& p, const Vector3&) {
                                      const auto c = coat(p);
                                      return Paint{c.colour, c.height, 0.74f + 0.05f * sdf::noise(p * (1.f / 9.f), 2)};
                                  },
                                  [](const Vector3& c) { return c.z > kNeck + 1.9f; });
            },
            [&] {
                Chart chart(pictures, -42.f, 136.f, 0.22f * finer, greyer(rgb(48, 35, 25)), [](float t) { return between(t, {-40.f, 0.f, 25.f, 50.f, 80.f, 100.f, 135.f}, {18.f, 30.f, 33.f, 29.f, 22.f, 16.f, 13.f}); });
                Chart::Rows rows{{Feather::Contour, Feather::ContourDark, Feather::ContourDark, Feather::Fluff}, -40.f, 130.f};
                rows.spacing = [](float) { return Vector2(8.f, 9.f); }, rows.size = [](float) { return Vector2(44.f, 14.f); };
                rows.colour = [](float, float angle) { return greyer(rgb(76, 56, 40)) * (1.f + 0.15f * std::cos(angle)); };
                rows.rise = 0.025f, rows.spread = 0.26f;
                Dice dice(seed + 5);
                chart.fill(dice, rows);
                out.thigh = baked([&](const Vector3& p) { return shape.thigh(p); }, {Box3({-45.f, -135.f, -48.f}, {45.f, 45.f, 48.f}), finer, 0.30f, 2.f, 20.f, part(1024)},
                                  [&](const Vector3& p, const Vector3&) {
                                      const auto c = chart.at(-p.y, std::atan2(p.z, p.x));
                                      return Paint{c.colour, c.height, 0.76f};
                                  },
                                  none);
            },
            [&] {
                std::array<std::optional<Chart>, 2> sides;// over and under
                ThreadPool::shared().parallelFor(0, 2, [&](int k) {
                    auto& chart = sides[static_cast<std::size_t>(k)];
                    chart.emplace(pictures, -195.f, 100.f, 0.f, 770.f, 0.30f * finer, greyer(rgb(66, 50, 37)));
                    const Vector3 front = greyer(k == 0 ? rgb(94, 73, 55) : rgb(94, 72, 52)), behind = greyer(k == 0 ? rgb(124, 98, 74) : rgb(136, 106, 76));
                    Chart::Rows rows{{Feather::Covert, Feather::Covert, Feather::Contour}, -194.f, 98.f};
                    rows.spacing = [](float) { return Vector2(9.f, 11.f); }, rows.size = [](float) { return Vector2(30.f, 15.f); };
                    rows.colour = [&](float down, float x) { return down + kMetre * wing::lead(x / kMetre) < 45.f ? front : behind; };
                    rows.rise = 0.03f, rows.spread = 0.30f, rows.pale = 0.10f;
                    rows.turn = [](float, float x) { return 0.10f + 0.9f * ramp(480.f, 700.f, x); };
                    Dice dice(seed + 6 + static_cast<std::uint64_t>(k));
                    chart->fill(dice, rows);
                });
                out.arm = baked([&](const Vector3& p) { return shape.arm(p); }, {Box3({18.f, -40.f, -60.f}, {740.f, 125.f, 190.f}), finer, 0.45f, 2.f, 20.f, part(2048)},
                                [&](const Vector3& p, const Vector3& facing) {
                                    const auto over = sides[0]->at(-p.z, p.x), under = sides[1]->at(-p.z, p.x);
                                    const float w = ramp(-0.25f, 0.25f, facing.y);
                                    return Paint{mix(under.colour, over.colour, w), mix(under.height, over.height, w), 0.74f};
                                },
                                none);
            },
            [&] {
                const Limbs limbs(shape);
                out.foot = baked([&](const Vector3& p) { return shape.foot(p); }, {Box3({-66.f, -58.f, -76.f}, {66.f, 106.f, 98.f}), 0.30f * finer, 0.10f, 1.f, 9.f, part(2048)},
                                 [&](const Vector3& p, const Vector3&) { return paintOfFoot(shape, limbs, p); }, none);
            }};
    ThreadPool::shared().parallelFor(0, static_cast<int>(skins.size()), [&](int i) { skins[static_cast<std::size_t>(i)](); }, 1);
    return out;
}
