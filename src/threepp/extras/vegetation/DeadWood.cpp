#include "threepp/extras/vegetation/DeadWood.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/vegetation/BarkRelief.hpp"
#include "threepp/extras/core/NoiseUtils.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

using namespace threepp;
using namespace threepp::vegetation;

namespace {

    using Rgb = std::array<float, 3>;
    constexpr float kPi = 3.14159265f;

    float mix(float a, float b, float t) { return a + (b - a) * t; }
    Rgb mix(const Rgb& a, const Rgb& b, float t) { return {mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)}; }
    float ramp(float a, float b, float x) {
        const float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }

    // Noise over the log's side: `x` along it (m), `a` round it, closing on itself after a whole turn. Cells a metre along, and
    // `round` cells to the turn.
    float over(float x, float a, float along, int round, unsigned int seed, int octaves) {
        float sum = 0.f, amp = 1.f, norm = 0.f;
        for (int o = 0; o < octaves; ++o, along *= 2.f, round *= 2, amp *= 0.55f) {
            const float u = a / (2.f * kPi) * static_cast<float>(round), v = x * along + 300.f;
            const int ui = static_cast<int>(std::floor(u)), vi = static_cast<int>(std::floor(v));
            const float fu = noise::smooth(u - static_cast<float>(ui)), fv = noise::smooth(v - static_cast<float>(vi));
            const auto at = [&](int i, int j) { return noise::hash2(((ui + i) % round + round) % round, vi + j, seed + 71u * static_cast<unsigned int>(o)); };
            sum += amp * noise::lerp(noise::lerp(at(0, 0), at(1, 0), fu), noise::lerp(at(0, 1), at(1, 1), fu), fv);
            norm += amp;
        }
        return sum / norm;
    }

    struct Mesh {
        std::vector<float> position, normal, color, uv;
        std::vector<unsigned int> index;

        unsigned int vertex(const Vector3& p, const Vector3& n, const Rgb& c, float u = 0.f, float v = 0.f) {
            position.insert(position.end(), {p.x, p.y, p.z});
            normal.insert(normal.end(), {n.x, n.y, n.z});
            color.insert(color.end(), {c[0], c[1], c[2]});
            uv.insert(uv.end(), {u, v});
            return static_cast<unsigned int>(position.size() / 3 - 1);
        }
        void triangle(unsigned int a, unsigned int b, unsigned int c) { index.insert(index.end(), {a, b, c}); }

        [[nodiscard]] std::shared_ptr<BufferGeometry> finish(float drop) {
            for (size_t i = 1; i < position.size(); i += 3) position[i] -= drop;
            auto g = BufferGeometry::create();
            g->setIndex(index);
            g->setAttribute("position", FloatBufferAttribute::create(position, 3));
            g->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
            g->setAttribute("color", FloatBufferAttribute::create(color, 3));
            g->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
            return g;
        }
    };

    class Grown {

    public:
        explicit Grown(const LogParams& p) : p_(p), bark_(p.seed, p.bark, 0.007f), tiles_(std::max(1.f, std::round(2.f * kPi * p.radius / kBarkTileWidth))) {
            math::Rng r = math::Rng(p.seed).fork(0xdeadu);
            way_ = r.nextFloat(0.f, 2.f * kPi);
            wave_ = r.nextFloat(0.7f, 1.3f);
            for (int i = 0; i < p.stubs; ++i) {
                Stub s;
                s.x = (((static_cast<float>(i) + r.nextFloat(0.2f, 0.8f)) / static_cast<float>(std::max(p.stubs, 1))) - 0.5f) * 0.88f * p.length;
                s.angle = r.nextFloat(-0.35f, kPi + 0.35f);// not under it, where they broke in the fall
                s.radius = r.nextFloat(0.13f, 0.34f) * p.radius;
                s.length = r.nextFloat(0.25f, 1.5f) * p.radius;
                s.lean = r.nextFloat(0.25f, 0.8f);
                stubs_.push_back(s);
            }
        }

        struct Stub {
            float x, angle, radius, length, lean;
        };

        [[nodiscard]] const std::vector<Stub>& stubs() const { return stubs_; }

        [[nodiscard]] Vector3 middle(float x) const {
            const float t = x / p_.length + 0.5f, off = p_.bend * p_.length * std::sin(kPi * wave_ * t);
            return {x, 0.35f * off * std::sin(way_), off * std::cos(way_)};
        }

        // How far the end at `side` (-1, 1) has splintered beyond its mean length, at this angle.
        [[nodiscard]] float jag(float side, float a) const {
            const float n = over(side * 3.f, a, 1.f, 7, p_.seed + 201u, 3);
            return p_.radius * (1.1f * ramp(0.45f, 0.9f, n) + 0.5f * (n - 0.5f) + 0.35f * std::sin(a + 2.f * side + way_));
        }

        [[nodiscard]] float girth(float x) const { return p_.radius * (1.f - p_.taper * std::clamp(x / p_.length + 0.5f, 0.f, 1.f)); }

        // 1 where the bark has come off.
        [[nodiscard]] float bared(float x, float a) const {
            if (p_.bare <= 0.f) return 0.f;
            const float at = 0.72f - 0.42f * p_.bare;
            return ramp(at, at + 0.035f, over(x, a, 1.3f, 3, p_.seed + 11u, 5));
        }

        [[nodiscard]] float radius(float x, float a) const {
            const float g = girth(x), off = bared(x, a);
            float r = g * (1.f + 0.13f * (over(x, a, 1.1f, 3, p_.seed + 21u, 2) - 0.5f) * 2.f);
            // The bark is a finger thick, in the ridges and furrows it is painted with.
            r += (1.f - off) * (0.045f * g + relief_ * std::min(1.f, g / 0.22f) * bark_.at(tiles_ * a / (2.f * kPi), x / kBarkTileHeight)) + off * 0.012f * g * (over(x, a, 2.f, std::max(9, static_cast<int>(g * 260.f)), p_.seed + 24u, 2) - 0.5f);
            // It swells round a branch.
            for (const Stub& s : stubs_) {
                float da = std::remainder(a - s.angle, 2.f * kPi) * g;
                const float dx = x - s.x, d = std::sqrt(da * da + dx * dx) / s.radius;
                if (d < 3.f) r += 0.55f * s.radius * std::exp(-0.9f * d * d);
            }
            return r;
        }

        [[nodiscard]] Vector3 at(float x, float a) const {
            const float r = radius(x, a);
            return middle(x) + Vector3{0.f, std::sin(a) * r, std::cos(a) * r};
        }

        // relief: how much of the bark's a mesh of such cells can hold.
        [[nodiscard]] std::shared_ptr<BufferGeometry> side(int rings, int sides, float relief, float drop) {
            Mesh m;
            relief_ = relief;
            for (int k = 0; k <= rings; ++k) {
                const float t = static_cast<float>(k) / static_cast<float>(rings);
                for (int i = 0; i <= sides; ++i) {
                    const float a = 2.f * kPi * static_cast<float>(i % sides) / static_cast<float>(sides);
                    const auto along = [&](float s) {
                        const float lo = -0.5f * p_.length - jag(-1.f, a), hi = 0.5f * p_.length + jag(1.f, a);
                        return mix(lo, hi, s);
                    };
                    const float x = along(t), e = 0.5f * p_.length / static_cast<float>(rings), ea = kPi / static_cast<float>(sides);
                    const Vector3 q = at(x, a);
                    Vector3 n = Vector3().crossVectors(at(x + e, a) - at(x - e, a), at(x, a + ea) - at(x, a - ea));
                    n.normalize();
                    if (n.dot(q - middle(x)) < 0.f) n.negate();
                    // Moss and algae where it faces up and stays damp; wood is paler than bark and grey from the weather.
                    const float damp = over(x, a, 2.2f, 4, p_.seed + 31u, 5), up = n.y;
                    const float green = p_.moss <= 0.f ? 0.f : ramp(1.02f - 1.1f * p_.moss, 1.42f - 1.1f * p_.moss, 0.62f * up + 0.62f * damp + 0.12f);
                    const float off = bared(x, a), grain = over(x, a, 3.f, 40, p_.seed + 33u, 3);
                    Rgb c{1.f, 1.f, 1.f};
                    c = mix(c, Rgb{1.95f, 1.70f, 1.42f}, off * (0.55f + 0.5f * grain));
                    c = mix(c, Rgb{0.62f, 0.86f, 0.22f}, 0.85f * green);
                    // The side it lies on is wet and black.
                    const float under = ramp(0.1f, -0.9f, up);
                    c = mix(c, Rgb{0.42f, 0.38f, 0.34f}, under);
                    m.vertex(q, n, c, tiles_ * static_cast<float>(i) / static_cast<float>(sides), x / kBarkTileHeight);
                }
            }
            const auto w = static_cast<unsigned int>(sides + 1);
            for (unsigned int k = 0; k < static_cast<unsigned int>(rings); ++k) {
                for (unsigned int i = 0; i < static_cast<unsigned int>(sides); ++i) {
                    const unsigned int a = k * w + i, b = a + w;
                    m.triangle(a, b + 1, a + 1);
                    m.triangle(a, b, b + 1);
                }
            }
            for (size_t j = 0; j < stubs_.size(); ++j) stub(m, j, std::clamp(sides / 9, 6, 32), rings);
            return m.finish(drop);
        }

        // How far a stub reaches from the middle of the log, and a point of its rim, t of the way out at the angle b round it.
        struct Reach {
            Vector3 foot, d, u, v;
            float out;
        };
        [[nodiscard]] Reach reach(const Stub& s) const {
            Reach r;
            r.foot = middle(s.x) + Vector3{0.f, std::sin(s.angle), std::cos(s.angle)} * (0.75f * girth(s.x));
            r.d = Vector3{s.lean, std::sin(s.angle), std::cos(s.angle)}.normalize();
            r.u = Vector3().crossVectors(r.d, {1.f, 0.f, 0.f}).normalize();
            r.v = Vector3().crossVectors(r.d, r.u);
            r.out = 0.45f * girth(s.x) + s.length;
            return r;
        }
        [[nodiscard]] Vector3 onStub(const Stub& s, const Reach& r, float t, float b) const {
            // Bent a little, thick at the foot, its bark as fine as it is thin.
            const float along = t * r.out, tile = 2.f * kPi * s.radius, bend = 0.10f * r.out * std::sin(kPi * t);
            const float wide = s.radius * mix(1.30f, 0.80f, std::sqrt(std::max(t, 0.f))) * (0.90f + 0.20f * over(20.f * s.x + 6.f * t, b, 1.f, 3, p_.seed + 61u, 2)) + 1.1f * relief_ * tile / kBarkTileWidth * bark_.at(b / (2.f * kPi) + s.x, along / (2.f * tile));
            return r.foot + r.d * along + r.v * bend + r.u * (std::cos(b) * wide) + r.v * (std::sin(b) * wide);
        }
        void stub(Mesh& m, size_t j, int n, int rings) const {
            const Stub& s = stubs_[j];
            const Reach r = reach(s);
            const float tile = 2.f * kPi * s.radius, e = 0.004f;
            const int steps = std::clamp(static_cast<int>(std::lround(static_cast<float>(rings) * r.out / p_.length)), 2, 60);
            unsigned int before = 0;
            for (int k = 0; k <= steps; ++k) {
                const float t = static_cast<float>(k) / static_cast<float>(steps);
                unsigned int first = 0;
                for (int i = 0; i <= n; ++i) {
                    const float b = 2.f * kPi * static_cast<float>(i % n) / static_cast<float>(n), db = 0.5f * e / s.radius, dt = 0.5f * e / r.out;
                    const Vector3 q = onStub(s, r, t, b);
                    Vector3 normal = Vector3().crossVectors(onStub(s, r, t + dt, b) - onStub(s, r, t - dt, b), onStub(s, r, t, b + db) - onStub(s, r, t, b - db));
                    normal.normalize();
                    if (normal.dot(q - (r.foot + r.d * (t * r.out))) < 0.f) normal.negate();
                    // Bare and grey toward the end, where the bark went first.
                    const float grey = ramp(0.45f, 0.95f, t + 0.35f * (over(9.f * t, b, 1.f, 4, p_.seed + 62u, 2) - 0.5f));
                    const auto id = m.vertex(q, normal, mix(Rgb{0.90f, 0.90f, 0.88f}, Rgb{1.75f, 1.62f, 1.45f}, grey), static_cast<float>(i) / static_cast<float>(n) + s.x, t * r.out / (2.f * tile));
                    if (i == 0) first = id;
                }
                for (unsigned int i = 0; k > 0 && i < static_cast<unsigned int>(n); ++i) {
                    m.triangle(before + i, before + i + 1, first + i + 1);
                    m.triangle(before + i, first + i + 1, first + i);
                }
                before = first;
            }
        }

        [[nodiscard]] std::shared_ptr<BufferGeometry> splinters(float drop) const {
            Mesh m;
            const Rgb pale{0.36f, 0.235f, 0.125f}, dark{0.075f, 0.045f, 0.025f};
            // A broken face: rings of fibres, each torn off at its own length.
            const auto face = [&](const auto& rim, const Vector3& way, float torn, int sides, int rings, unsigned int seed) {
                Vector3 centre;
                for (int i = 0; i < sides; ++i) centre += rim(i) * (1.f / static_cast<float>(sides));
                std::vector<Vector3> points;
                std::vector<Rgb> tones;
                for (int k = 0; k <= rings; ++k) {
                    const float s = 1.f - static_cast<float>(k) / static_cast<float>(rings);
                    for (int i = 0; i < sides; ++i) {
                        const float n = noise::hash2(i, k, seed), wide = noise::hash2(i / 3, k / 2, seed + 1u);
                        Vector3 q = centre + (rim(i) - centre) * s;
                        if (k > 0) q += way * (torn * (1.3f * n * n + 0.7f * wide - 0.75f));
                        points.push_back(q);
                        tones.push_back(mix(dark, pale, std::clamp(0.25f + 0.55f * n * n + 0.35f * wide - 0.25f * (1.f - s), 0.f, 1.f)));
                    }
                }
                const auto facet = [&](size_t a, size_t b, size_t c) {
                    Vector3 n = Vector3().crossVectors(points[b] - points[a], points[c] - points[a]);
                    if (n.lengthSq() < 1e-16f) return;
                    n.normalize();
                    const bool turn = n.dot(way) < 0.f;
                    if (turn) n.negate();
                    const auto i = m.vertex(points[a], n, tones[a]), j = m.vertex(points[b], n, tones[b]), k = m.vertex(points[c], n, tones[c]);
                    if (turn) m.triangle(i, k, j);
                    else m.triangle(i, j, k);
                };
                for (int k = 0; k < rings; ++k) {
                    for (int i = 0; i < sides; ++i) {
                        const auto a = static_cast<size_t>(k * sides + i), b = static_cast<size_t>(k * sides + (i + 1) % sides), c = a + static_cast<size_t>(sides), d = b + static_cast<size_t>(sides);
                        facet(a, b, d);
                        facet(a, d, c);
                    }
                }
            };
            for (const float side : {-1.f, 1.f}) {
                constexpr int n = 72;
                const auto rim = [&](int i) {
                    const float a = 2.f * kPi * static_cast<float>(i) / static_cast<float>(n);
                    return at(side * (0.5f * p_.length + jag(side, a)), a);
                };
                face(rim, {side, 0.f, 0.f}, 0.45f * p_.radius, n, 9, p_.seed + (side > 0.f ? 51u : 52u));
            }
            for (size_t j = 0; j < stubs_.size(); ++j) {
                const Stub& s = stubs_[j];
                const Reach r = reach(s);
                constexpr int n = 24;
                face([&](int i) { return onStub(s, r, 1.f, 2.f * kPi * static_cast<float>(i) / static_cast<float>(n)); }, r.d, 1.1f * s.radius, n, 5, p_.seed + 70u + static_cast<unsigned int>(j));
            }
            return m.finish(drop);
        }

        // Its underside, but for a few bumps: it has sunk in that far.
        [[nodiscard]] float lowest() const {
            std::vector<float> low;
            for (int k = 0; k <= 60; ++k) low.push_back(at((static_cast<float>(k) / 60.f - 0.5f) * p_.length, 1.5f * kPi).y);
            std::nth_element(low.begin(), low.begin() + 20, low.end());
            return low[20];
        }

    private:
        LogParams p_;
        BarkRelief bark_;
        float tiles_;// of the maps, half a metre by one, round the log: a whole number
        float relief_ = 1.f;
        float way_, wave_;
        std::vector<Stub> stubs_;
    };

}// namespace

FallenLog vegetation::makeFallenLog(const LogParams& params) {

    LogParams p = params;
    p.length = std::max(p.length, 0.1f);
    p.radius = std::max(p.radius, 0.01f);
    p.taper = std::clamp(p.taper, 0.f, 0.9f);
    p.stubs = std::clamp(p.stubs, 0, 60);

    Grown log(p);
    FallenLog made;
    const float drop = log.lowest();
    // Close up a facet is five millimetres round the log and a centimetre along it.
    const int sides = std::clamp(static_cast<int>(2.f * kPi * p.radius / 0.005f), 24, 320), rings = std::clamp(static_cast<int>(p.length / 0.010f), 16, 900);
    for (int level = 0; level < 4; ++level) made.levels.push_back(log.side(std::max(rings >> level, 6), std::max(sides >> level, 8), level < 2 ? 1.f : level == 2 ? 0.5f : 0.f, drop));
    made.splinters = log.splinters(drop);

    const auto [color, normal] = makeBarkTextures(p.textureSize, p.seed, p.barkColor, p.bark);
    made.material = MeshStandardMaterial::create();
    made.material->map = color;
    made.material->normalMap = normal;
    made.material->vertexColors = true;
    made.material->roughness = 0.92f;
    made.splinterMaterial = MeshStandardMaterial::create();
    made.splinterMaterial->vertexColors = true;
    made.splinterMaterial->roughness = 0.9f;
    return made;
}
