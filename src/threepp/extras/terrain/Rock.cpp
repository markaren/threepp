#include "threepp/extras/terrain/Rock.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    inline float mix(float a, float b, float t) { return a + (b - a) * t; }
    inline float saturate(float x) { return std::clamp(x, 0.f, 1.f); }
    inline float ramp(float from, float to, float x) {

        const float t = saturate((x - from) / (to - from));
        return t * t * (3.f - 2.f * t);
    }
    inline Vector3 mix(const Vector3& a, const Vector3& b, float t) {

        return {mix(a.x, b.x, t), mix(a.y, b.y, t), mix(a.z, b.z, t)};
    }
    inline Vector3 cross(const Vector3& a, const Vector3& b) {

        Vector3 c;
        c.crossVectors(a, b);
        return c;
    }

    // ------------------------------------------------------------------ noise

    inline std::uint32_t hash(int x, int y, int z, std::uint32_t seed) {

        std::uint32_t h = static_cast<std::uint32_t>(x) * 0x8da6b343u ^ static_cast<std::uint32_t>(y) * 0xd8163841u ^
                          static_cast<std::uint32_t>(z) * 0xcb1ab31fu ^ seed * 0x9e3779b9u;
        h = (h ^ (h >> 15)) * 0x2c1b3c6du;
        h = (h ^ (h >> 12)) * 0x297a2d39u;
        return h ^ (h >> 15);
    }
    inline float unit(std::uint32_t h) { return static_cast<float>(h >> 8) * (1.f / 16777216.f); }

    inline int floorOf(float x) {

        const int i = static_cast<int>(x);
        return i - (x < static_cast<float>(i) ? 1 : 0);
    }

    // Gradient noise, about -1..1, one lattice cell a unit.
    inline float noise3(const Vector3& p, std::uint32_t seed) {

        const int x = floorOf(p.x), y = floorOf(p.y), z = floorOf(p.z);
        const float dx = p.x - static_cast<float>(x), dy = p.y - static_cast<float>(y), dz = p.z - static_cast<float>(z);
        static constexpr float way[16][3] = {{1, 1, 0}, {-1, 1, 0}, {1, -1, 0}, {-1, -1, 0}, {1, 0, 1}, {-1, 0, 1}, {1, 0, -1}, {-1, 0, -1},
                                             {0, 1, 1}, {0, -1, 1}, {0, 1, -1}, {0, -1, -1}, {1, 1, 0}, {-1, 1, 0}, {0, -1, 1}, {0, -1, -1}};
        const auto corner = [&](int i, int j, int k) {
            const auto& g = way[hash(x + i, y + j, z + k, seed) & 15u];
            return g[0] * (dx - static_cast<float>(i)) + g[1] * (dy - static_cast<float>(j)) + g[2] * (dz - static_cast<float>(k));
        };
        const float u = dx * dx * dx * (dx * (dx * 6.f - 15.f) + 10.f);
        const float v = dy * dy * dy * (dy * (dy * 6.f - 15.f) + 10.f);
        const float w = dz * dz * dz * (dz * (dz * 6.f - 15.f) + 10.f);
        return mix(mix(mix(corner(0, 0, 0), corner(1, 0, 0), u), mix(corner(0, 1, 0), corner(1, 1, 0), u), v),
                   mix(mix(corner(0, 0, 1), corner(1, 0, 1), u), mix(corner(0, 1, 1), corner(1, 1, 1), u), v), w);
    }

    inline Vector3 scaled(const Vector3& p, float by) { return {p.x * by, p.y * by, p.z * by}; }

    // The nearest of one jittered point a cell: its distance, that of the next nearest, and its hash.
    struct Cell {
        float near = 1e9f, next = 1e9f;
        std::uint32_t id = 0;
    };
    inline Cell cell3(const Vector3& p, std::uint32_t seed) {

        const int x = floorOf(p.x), y = floorOf(p.y), z = floorOf(p.z);
        Cell out;
        for (int k = z - 1; k <= z + 1; ++k) {
            for (int j = y - 1; j <= y + 1; ++j) {
                for (int i = x - 1; i <= x + 1; ++i) {
                    const auto h = hash(i, j, k, seed);
                    const float ax = static_cast<float>(i) + static_cast<float>(h & 1023u) / 1023.f - p.x;
                    const float ay = static_cast<float>(j) + static_cast<float>((h >> 10) & 1023u) / 1023.f - p.y;
                    const float az = static_cast<float>(k) + static_cast<float>((h >> 20) & 1023u) / 1023.f - p.z;
                    const float d = ax * ax + ay * ay + az * az;
                    if (d < out.near) {
                        out.next = out.near;
                        out.near = d;
                        out.id = h;
                    } else if (d < out.next) {
                        out.next = d;
                    }
                }
            }
        }
        out.near = std::sqrt(out.near);
        out.next = std::sqrt(out.next);
        return out;
    }

    // A broken face, 0 to about 1: hollows with nearly flat floors, each tilted its own way, that meet
    // in sharp ridges. The least of one bowl a cell, so it has no steps.
    inline float broken3(const Vector3& p, std::uint32_t seed) {

        const int x = floorOf(p.x), y = floorOf(p.y), z = floorOf(p.z);
        float least = 1e9f;
        for (int k = z - 1; k <= z + 1; ++k) {
            for (int j = y - 1; j <= y + 1; ++j) {
                for (int i = x - 1; i <= x + 1; ++i) {
                    const auto h = hash(i, j, k, seed);
                    const float ax = p.x - static_cast<float>(i) - static_cast<float>(h & 255u) / 255.f;
                    const float ay = p.y - static_cast<float>(j) - static_cast<float>((h >> 8) & 255u) / 255.f;
                    const float az = p.z - static_cast<float>(k) - static_cast<float>((h >> 16) & 255u) / 255.f;
                    const float d = ax * ax + ay * ay + az * az;
                    if (d > 2.2f) continue;
                    const auto t = h * 0x9e3779b9u;
                    const float tilt = ax * (static_cast<float>(t >> 24) / 127.5f - 1.f) + ay * (static_cast<float>((t >> 16) & 255u) / 127.5f - 1.f) +
                                       az * (static_cast<float>((t >> 8) & 255u) / 127.5f - 1.f);
                    least = std::min(least, 0.42f * d + 0.42f * tilt + 0.35f * static_cast<float>(h >> 24) / 255.f);
                }
            }
        }
        return least + 0.25f;
    }

    // -------------------------------------------- the sphere on the square

    // Jacobi's sn, cn and dn for m = 1/2, by the arithmetic-geometric mean.
    struct Jacobi {
        float s, c, d;
    };
    constexpr double kQuarter = 1.8540746773013719;// K(1/2)
    Jacobi jacobi(double u) {

        double a[6], c[6];
        a[0] = 1.0;
        c[0] = std::sqrt(0.5);
        double b = std::sqrt(0.5);
        for (int i = 1; i < 6; ++i) {
            a[i] = 0.5 * (a[i - 1] + b);
            c[i] = 0.5 * (a[i - 1] - b);
            b = std::sqrt(a[i - 1] * b);
        }
        double phi = 32.0 * a[5] * u;
        for (int i = 5; i > 0; --i) phi = 0.5 * (phi + std::asin(c[i] / a[i] * std::sin(phi)));
        const double s = std::sin(phi);
        return {static_cast<float>(s), static_cast<float>(std::cos(phi)), static_cast<float>(std::sqrt(1.0 - 0.5 * s * s))};
    }

    // Peirce's quincuncial projection, from the square to the sphere: a and b run -1..1, up is in the
    // middle, down in the four corners and the horizon on the square through the edges' middles. It is
    // conformal, and past the square's edges it goes on into what lies on the other side of the seam.
    inline Vector3 onSphere(const Jacobi& x, const Jacobi& y) {

        const float re = x.c * y.c, im = -x.s * x.d * y.s * y.d;
        const float under = y.c * y.c + 0.5f * x.s * x.s * y.s * y.s;
        const float n = re * re + im * im, d = under * under;
        const float inv = 1.f / (n + d);
        return {2.f * re * under * inv, (d - n) * inv, -2.f * im * under * inv};
    }
    Jacobi jacobiA(float a) { return jacobi(kQuarter * (1.0 + static_cast<double>(a))); }
    Jacobi jacobiB(float b) { return jacobi(kQuarter * static_cast<double>(b)); }

    // The share of the texture, on every side, that repeats what is over the seam.
    constexpr float kGutter = 1.f / 64.f;
    float toUv(float a) { return kGutter + (a * 0.5f + 0.5f) * (1.f - 2.f * kGutter); }
    float fromUv(float u) { return ((u - kGutter) / (1.f - 2.f * kGutter)) * 2.f - 1.f; }

    // --------------------------------------------------------------- the rock

    struct Fracture {
        Vector3 normal;
        float distance;
    };
    struct Scar {// a shell-shaped flake gone: the rock ends where the ball begins
        Vector3 centre;
        float radius;
    };
    struct Ledge {// a piece gone from between two joints: what lies outside both planes
        Fracture a, b;
    };
    struct Crack {
        Vector3 normal;
        float at, width, depth;
    };

    struct Sample {
        Vector3 position;
        Vector3 face;    // the surface's normal without its relief
        float moss = 0.f;// 0..1
        float edge = 0.f;// 0 on a face, towards 1 on an edge
        float crack = 0.f;
        float relief = 0.f;// metres out from the bare faces, without the moss
    };

    class Body {

        static constexpr std::size_t kPlanes = 96;

    public:
        explicit Body(const RockParams& params): params_(params), seed_(static_cast<std::uint32_t>(math::Rng::mixBits(params.seed) >> 32)) {

            math::Rng rng(math::Rng::mixBits(params.seed * 8u + static_cast<std::uint64_t>(params.shape)));
            build(rng);

            // To size, and down into the ground as far as such a rock sits in it.
            float scale = 1.f;
            for (int pass = 0; pass < 2; ++pass) {
                const auto box = bounds();
                scale = params_.size / std::max(box.max().x - box.min().x, box.max().z - box.min().z);
                resize(scale);
            }
            const auto box = bounds();
            offset_.set(-0.5f * (box.min().x + box.max().x), -mix(box.min().y, box.max().y, sunk_), -0.5f * (box.min().z + box.max().z));
        }

        // The surface in the direction the map gives for a unit vector. Relief finer than `finest`
        // metres, which the caller's samples are too far apart for, is left out. The steps where sheets and
        // beds broke off are sloped over a couple of `wall` metres.
        [[nodiscard]] Sample at(const Vector3& unitDirection, float finest, float wall) const {

            Vector3 dir(unitDirection.x * aim_.x, unitDirection.y * aim_.y, unitDirection.z * aim_.z);
            dir.normalize();

            // Where the ray leaves the planes, in a norm that rounds the edges between them.
            float most = 0.f;
            std::array<float, kPlanes> term;
            const auto n = fractures_.size();
            for (std::size_t i = 0; i < n; ++i) {
                term[i] = fractures_[i].normal.dot(dir) / fractures_[i].distance;
                most = std::max(most, term[i]);
            }
            const Vector3 round(dir.x / (1.16f * half_.x), dir.y / (1.16f * half_.y), dir.z / (1.16f * half_.z));
            const float ball = round.length();
            most = std::max(most, ball);
            const float floor = most * std::exp(-7.f / sharp_);// what adds less than a thousandth
            float sum = 0.f, wideSum = 0.f, wideFirst = 0.f;
            // Relief stands out along `push`, which turns over the edges slowly: along the faces' own
            // normals it would tear them open or fold them over.
            Vector3 face, push;
            const auto add = [&](float t, const Vector3& gradient) {
                if (t <= 0.4f * most) return;
                const float q = t / most, q2 = q * q, q4 = q2 * q2;
                const float wide = q4 * q4 * q4;
                push.addScaledVector(gradient, wide / t);
                wideSum += wide;
                wideFirst = std::max(wideFirst, wide);
                if (t < floor) return;
                const float w = std::exp(sharp_ * std::log(t / most));
                sum += w;
                face.addScaledVector(gradient, w / t);
            };
            for (std::size_t i = 0; i < n; ++i) {
                add(term[i], scaled(fractures_[i].normal, 1.f / fractures_[i].distance));
            }
            add(ball, Vector3(round.x / (1.16f * half_.x * ball), round.y / (1.16f * half_.y * ball), round.z / (1.16f * half_.z * ball)));
            float r = 1.f / (most * std::pow(sum, 1.f / sharp_));
            face.normalize();
            push.normalize();
            Sample out;
            out.edge = saturate(2.f * (1.f - wideFirst / wideSum));

            // What was cut out of that body afterwards, its rim a little worn.
            const auto cut = [&](float hit, const Vector3& way) {
                if (hit <= 0.f || hit > r + 0.04f * params_.size) return;
                const Vector3 there(dir.x * hit, dir.y * hit, dir.z * hit);
                hit += params_.size * (0.022f * noise3(scaled(there, 6.f / params_.size), seed_ + 51u) +
                                       0.009f * noise3(scaled(there, 19.f / params_.size), seed_ + 52u));
                const float soft = 0.006f * params_.size;
                if (hit <= 0.f || hit > r + soft) return;
                const float t = saturate(0.5f + 0.5f * (r - hit) / soft);
                r = mix(r, hit, t) - soft * t * (1.f - t);
                face.lerp(way, t).normalize();
                push.lerp(way, 0.7f * t).normalize();
                out.edge *= 1.f - t;
            };
            for (const auto& ledge : ledges_) {
                const float a = ledge.a.normal.dot(dir) / ledge.a.distance, b = ledge.b.normal.dot(dir) / ledge.b.distance;
                if (std::min(a, b) > 0.f) cut(1.f / std::min(a, b), a < b ? ledge.a.normal : ledge.b.normal);
            }
            for (const auto& scar : scars_) {
                const float along = scar.centre.dot(dir);
                const float under = along * along - scar.centre.lengthSq() + scar.radius * scar.radius;
                if (under <= 0.f || along <= 0.f) continue;
                const float hit = along - std::sqrt(under);
                Vector3 inward(scar.centre.x - dir.x * hit, scar.centre.y - dir.y * hit, scar.centre.z - dir.z * hit);
                cut(hit, inward.normalize());
            }

            const Vector3 bare(dir.x * r, dir.y * r, dir.z * r);
            out.relief = relief(bare, face, out, finest, wall);
            out.position = bare;
            out.position.addScaledVector(push, out.relief);
            out.face = turned(face);

            out.moss = mossAt(bare, out, finest);
            if (out.moss > 0.f) {
                float tufts = 0.6f;
                if (finest < 0.012f) tufts += 0.35f * noise3(scaled(bare, 1.f / 0.031f), seed_ + 61u);
                if (finest < 0.004f) tufts += 0.09f * noise3(scaled(bare, 1.f / 0.009f), seed_ + 62u);
                const float thick = std::min(0.03f, 0.03f * params_.size);
                out.position.addScaledVector(push, thick * std::sqrt(out.moss) * tufts);
            }
            out.position = turned(out.position).add(offset_);
            return out;
        }

        // Without the offset to the ground, for the patterns in the stone.
        [[nodiscard]] Vector3 inStone(const Vector3& p) const {

            Vector3 out;
            const Vector3 q(p.x - offset_.x, p.y - offset_.y, p.z - offset_.z);
            return out.addScaledVector(row_[0], q.x).addScaledVector(row_[1], q.y).addScaledVector(row_[2], q.z);
        }
        [[nodiscard]] const Vector3& bedding() const { return bedding_; }
        [[nodiscard]] std::uint32_t seed() const { return seed_; }

    private:
        // The body of planes alone, along rays all round: where they leave it.
        struct Skin {
            Vector3 direction;// on the unit sphere, before aim_
            Vector3 point;
        };

        RockParams params_;
        std::uint32_t seed_;
        std::vector<Fracture> fractures_;
        std::vector<Scar> scars_;
        std::vector<Ledge> ledges_;
        std::vector<Crack> cracks_;
        // How it lies: the rows of a rotation.
        Vector3 row_[3]{{1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}};
        Vector3 half_{0.5f, 0.35f, 0.4f};
        // The map's directions are spread by this, half way to the rock's proportions: not at all would
        // draw the texture out over the top of a flat rock, all the way would squeeze it on the sides.
        Vector3 aim_{1.f, 1.f, 1.f};
        Vector3 bedding_{0.f, 1.f, 0.f};
        Vector3 offset_;
        float sharp_ = 12.f;
        float sunk_ = 0.2f;

        std::vector<Skin> skin_;

        // Of the rock's size:
        float swell_ = 0.f, lump_ = 0.f, flakes_ = 0.f, chips_ = 0.f, steps_ = 0.f, layer_ = 0.1f;

        [[nodiscard]] Vector3 turned(const Vector3& v) const { return {row_[0].dot(v), row_[1].dot(v), row_[2].dot(v)}; }

        void lie(float most, math::Rng& rng) {

            const float way = rng.nextFloat(0.f, 2.f * math::PI);
            Quaternion q;
            q.setFromAxisAngle({std::cos(way), 0.f, std::sin(way)}, most * rng.nextFloat(0.35f, 1.f));
            for (auto& r : row_) r.applyQuaternion(q);
        }
        [[nodiscard]] std::vector<Skin> skin() const {

            constexpr int steps = 24;
            std::vector<Skin> out;
            for (int j = 0; j <= steps; ++j) {
                const auto b = jacobiB(2.f * static_cast<float>(j) / steps - 1.f);
                for (int i = 0; i <= steps; ++i) {
                    const auto d = onSphere(jacobiA(2.f * static_cast<float>(i) / steps - 1.f), b);
                    Vector3 dir(d.x * aim_.x, d.y * aim_.y, d.z * aim_.z);
                    dir.normalize();
                    float most = Vector3(dir.x / (1.16f * half_.x), dir.y / (1.16f * half_.y), dir.z / (1.16f * half_.z)).length();
                    for (const auto& f : fractures_) most = std::max(most, f.normal.dot(dir) / f.distance);
                    out.push_back({d, dir.divideScalar(most)});
                }
            }
            return out;
        }

        // The planes are tried as they are given. A ledge is kept when it takes out a proper piece, a
        // twentieth to a third of the way round, and when no ray from the middle grazes its walls, where
        // the grid's points and the texels would lie far apart.
        bool ledge(Vector3 a, float atA, Vector3 b, float atB) {

            a.normalize();
            b.normalize();
            if (ledges_.empty()) skin_ = skin();
            int gone = 0, flat = 0;
            float deep = 0.f;
            for (const auto& s : skin_) {
                const float ta = a.dot(s.point) / atA, tb = b.dot(s.point) / atB;
                const float t = std::min(ta, tb);
                if (t <= 1.f) continue;
                ++gone;
                deep += 1.f - 1.f / t;
                const auto& n = ta < tb ? a : b;
                const Vector3 stretched(n.x * aim_.x, n.y * aim_.y, n.z * aim_.z);
                if (stretched.dot(s.direction) < 0.45f * stretched.length()) ++flat;
            }
            const auto all = static_cast<float>(skin_.size()), n = static_cast<float>(gone);
            if (n < 0.05f * all || n > 0.33f * all || deep < 0.13f * n || flat > 1) return false;
            ledges_.push_back({{a, atA}, {b, atB}});
            return true;
        }
        void plane(const Vector3& normal, float distance) {

            Vector3 n = normal;
            n.normalize();
            if (fractures_.size() < kPlanes) fractures_.push_back({n, distance});
        }
        // How far the ellipsoid of the half sizes reaches in a direction.
        [[nodiscard]] float reach(const Vector3& n) const {

            return Vector3(n.x * half_.x, n.y * half_.y, n.z * half_.z).length();
        }
        static Vector3 anyWay(math::Rng& rng) {

            const float y = rng.nextFloat(-1.f, 1.f), a = rng.nextFloat(0.f, 2.f * math::PI);
            const float s = std::sqrt(1.f - y * y);
            return {s * std::cos(a), y, s * std::sin(a)};
        }
        static Vector3 tipped(Vector3 n, float by, math::Rng& rng) {

            const auto way = anyWay(rng);
            return n.addScaledVector(way, by).normalize();
        }
        // Planes all round, the i-th of n near its place on a spiral.
        void allRound(int n, float loose, float from, float to, math::Rng& rng) {

            const float start = rng.nextFloat(0.f, 2.f * math::PI);
            for (int i = 0; i < n; ++i) {
                const float y = 1.f - 2.f * (static_cast<float>(i) + 0.5f) / static_cast<float>(n);
                const float s = std::sqrt(1.f - y * y), a = start + 2.399963f * static_cast<float>(i);
                const auto normal = tipped({s * std::cos(a), y, s * std::sin(a)}, loose, rng);
                plane(normal, reach(normal) * rng.nextFloat(from, to));
            }
        }
        // A flake struck off a corner, about as wide as `width` and `bite` deep: off one of those that
        // stand out furthest above the ground.
        void scar(float width, float bite, math::Rng& rng) {

            const auto now = skin();
            Vector3 tip;
            float best = 0.f;
            for (const auto& s : now) {
                if (s.direction.y < -0.1f) continue;
                const float out = Vector3(s.point.x / half_.x, s.point.y / half_.y, s.point.z / half_.z).length() * rng.nextFloat(0.88f, 1.f);
                if (out > best) {
                    best = out;
                    tip = s.point;
                }
            }
            const float radius = (width * width * 0.25f + bite * bite) / (2.f * bite);
            Vector3 way = tip;
            const float reach = way.length();
            way.divideScalar(reach);
            scars_.push_back({scaled(tipped(way, 0.25f, rng), reach - bite + radius), radius});
        }
        // `n` cuts more, each a little way into what stands out furthest in its direction: this is what
        // takes the edges and corners off a rock, and leaves new, smaller ones.
        void shave(int n, float from, float to, math::Rng& rng) {

            std::vector<Skin> now;
            for (int i = 0; i < n; ++i) {
                if (i % 6 == 0) now = skin();
                const auto way = anyWay(rng);
                float reach = 0.f;
                for (const auto& p : now) reach = std::max(reach, p.point.dot(way));
                plane(way, reach * rng.nextFloat(from, to));
            }
        }

        void build(math::Rng& rng) {

            const float wear = saturate(params_.wear);
            const auto pick = [&](float a, float b) { return rng.nextFloat(a, b); };
            switch (params_.shape) {
                case RockShape::Boulder: {
                    const float y = pick(0.25f, 0.38f), z = pick(0.33f, 0.47f);
                    proportions(y, z);
                    allRound(9, 0.55f, 0.7f, 1.02f, rng);
                    for (int i = 0; i < 3; ++i) {
                        const auto way = anyWay(rng);
                        plane(way, reach(way) * pick(0.62f, 0.78f));
                    }
                    shave(44, 0.9f, 0.99f, rng);
                    sharp_ = mix(110.f, 13.f, wear);
                    scar(pick(0.35f, 0.55f), pick(0.05f, 0.09f), rng);
                    const int gone = rng.nextFloat() < 0.65f ? 1 : 0;
                    for (int tries = 0; tries < 12 && static_cast<int>(ledges_.size()) < gone; ++tries) {
                        const float a = pick(0.f, 2.f * math::PI);
                        const Vector3 side(std::cos(a), pick(-0.2f, 0.2f), std::sin(a)), top(pick(-0.3f, 0.3f), 1.f, pick(-0.3f, 0.3f));
                        ledge(side, reach(side) * pick(0.48f, 0.75f), top, y * pick(0.5f, 0.78f));
                    }
                    lie(0.35f, rng);
                    swell_ = 0.02f;
                    lump_ = 0.006f;
                    flakes_ = mix(0.06f, 0.012f, wear);
                    chips_ = mix(0.035f, 0.015f, wear);
                    sunk_ = pick(0.16f, 0.27f);
                    break;
                }
                case RockShape::Block: {
                    const float y = pick(0.24f, 0.4f), z = pick(0.3f, 0.44f);
                    proportions(y, z);
                    const float skew = pick(-0.22f, 0.22f), lean = pick(-0.16f, 0.16f);
                    const Vector3 joints[] = {{1.f, lean, skew}, {-lean, 1.f, pick(-0.12f, 0.12f)}, {-skew, pick(-0.15f, 0.15f), 1.f}};
                    const float sizes[] = {0.5f, y, z};
                    for (int i = 0; i < 3; ++i) {
                        for (const float side : {-1.f, 1.f}) {
                            const float d = sizes[i] * pick(0.82f, 0.98f);
                            plane(tipped(scaled(joints[i], side), 0.1f, rng), d);
                        }
                    }
                    const int cuts = rng.nextInt(4, 6);
                    for (int i = 0; i < cuts; ++i) {
                        // Corners and edges gone, on a joint's slant more often than not.
                        Vector3 way(rng.nextFloat() < 0.5f ? -1.f : 1.f, rng.nextFloat() < 0.25f ? -1.f : 1.f, rng.nextFloat() < 0.5f ? -1.f : 1.f);
                        way.multiply({pick(0.2f, 1.f), pick(0.15f, 1.f), pick(0.2f, 1.f)});
                        way.normalize();
                        const float box = std::abs(way.x) * 0.5f + std::abs(way.y) * y + std::abs(way.z) * z;
                        plane(way, box * pick(0.62f, 0.8f));
                    }
                    shave(44, 0.9f, 0.993f, rng);
                    sharp_ = mix(220.f, 20.f, wear);
                    scar(pick(0.35f, 0.55f), pick(0.05f, 0.09f), rng);
                    // Pieces gone along the joints: mostly from the top, now and then from a corner.
                    const int gone = rng.nextInt(2, 3);
                    for (int tries = 0; tries < 24 && static_cast<int>(ledges_.size()) < gone; ++tries) {
                        const int a = ledges_.empty() || rng.nextFloat() < 0.4f ? 1 : 0, b = a == 1 && rng.nextFloat() < 0.5f ? 0 : 2;
                        const float sideA = a == 1 || rng.nextFloat() < 0.5f ? 1.f : -1.f, sideB = rng.nextFloat() < 0.5f ? 1.f : -1.f;
                        ledge(tipped(scaled(joints[a], sideA), 0.12f, rng), sizes[a] * pick(0.48f, 0.78f),
                              tipped(scaled(joints[b], sideB), 0.12f, rng), sizes[b] * pick(0.46f, 0.78f));
                    }
                    lie(0.3f, rng);
                    swell_ = 0.008f;
                    lump_ = 0.004f;
                    flakes_ = mix(0.075f, 0.016f, wear);
                    chips_ = mix(0.04f, 0.022f, wear);
                    steps_ = 0.018f;
                    layer_ = pick(0.12f, 0.2f);
                    sunk_ = pick(0.08f, 0.2f);
                    break;
                }
                case RockShape::Slab: {
                    const float y = pick(0.1f, 0.16f), z = pick(0.3f, 0.43f);
                    proportions(y, z);
                    plane(tipped({0.f, 1.f, 0.f}, 0.05f, rng), y * 0.9f);
                    plane(tipped({0.f, -1.f, 0.f}, 0.05f, rng), y * 0.9f);
                    const int sides = rng.nextInt(5, 7);
                    const float start = pick(0.f, 2.f * math::PI);
                    for (int i = 0; i < sides; ++i) {
                        const float a = start + 2.f * math::PI * (static_cast<float>(i) + pick(-0.28f, 0.28f)) / static_cast<float>(sides);
                        const Vector3 way(std::cos(a), pick(-0.25f, 0.3f), std::sin(a));
                        plane(way, reach(Vector3(way.x, 0.f, way.z)) * pick(0.78f, 0.95f));
                    }
                    shave(18, 0.93f, 0.99f, rng);
                    sharp_ = mix(200.f, 50.f, wear);
                    swell_ = 0.008f;
                    lump_ = 0.004f;
                    for (int tries = 0; tries < 20 && ledges_.size() < 2; ++tries) {
                        const float a = pick(0.f, 2.f * math::PI);
                        const Vector3 side(std::cos(a), pick(-0.1f, 0.2f), std::sin(a));
                        ledge(side, reach(Vector3(side.x, 0.f, side.z)) * pick(0.46f, 0.75f), tipped({0.f, 1.f, 0.f}, 0.05f, rng), y * pick(0.5f, 0.78f));
                    }
                    lie(0.13f, rng);
                    flakes_ = mix(0.03f, 0.012f, wear);
                    chips_ = mix(0.03f, 0.016f, wear);
                    steps_ = 0.035f;
                    layer_ = pick(0.045f, 0.07f);
                    sunk_ = pick(0.2f, 0.35f);
                    break;
                }
                case RockShape::Cobble: {
                    const float y = pick(0.24f, 0.36f), z = pick(0.34f, 0.45f);
                    proportions(y, z);
                    allRound(20, 0.25f, 0.88f, 1.03f, rng);
                    sharp_ = mix(40.f, 11.f, wear);
                    swell_ = 0.018f;
                    lump_ = 0.002f;
                    flakes_ = mix(0.012f, 0.002f, wear);
                    chips_ = mix(0.012f, 0.f, wear);
                    lie(0.2f, rng);
                    sunk_ = pick(0.2f, 0.32f);
                    break;
                }
                case RockShape::Outcrop: {
                    const float y = pick(0.24f, 0.32f), z = pick(0.3f, 0.42f);
                    proportions(y, z);
                    allRound(14, 0.25f, 0.9f, 1.04f, rng);
                    // The ice came over the long side and plucked the lee.
                    plane({1.f, pick(0.15f, 0.4f), pick(-0.3f, 0.3f)}, 0.5f * pick(0.6f, 0.75f));
                    plane({pick(0.5f, 0.8f), 0.3f, 1.f}, z * pick(0.85f, 1.f));
                    plane({-0.45f, 1.f, pick(-0.2f, 0.2f)}, y * pick(0.92f, 1.02f));
                    shave(30, 0.93f, 0.99f, rng);
                    sharp_ = mix(130.f, 32.f, wear);
                    swell_ = 0.022f;
                    lump_ = 0.006f;
                    for (int tries = 0; tries < 20 && ledges_.size() < 2; ++tries) {
                        const Vector3 lee(1.f, pick(-0.1f, 0.2f), pick(-0.5f, 0.5f)), top(pick(-0.25f, 0.1f), 1.f, pick(-0.2f, 0.2f));
                        ledge(lee, 0.5f * pick(0.42f, 0.6f), top, y * pick(0.5f, 0.85f));
                    }
                    lie(0.08f, rng);
                    flakes_ = mix(0.028f, 0.011f, wear);
                    chips_ = mix(0.03f, 0.012f, wear);
                    steps_ = 0.018f;
                    layer_ = pick(0.09f, 0.15f);
                    sunk_ = pick(0.42f, 0.52f);
                    break;
                }
            }
            // A slab lies on its bedding and bedrock dips; what has rolled has its beds any way.
            if (params_.shape == RockShape::Slab) bedding_ = tipped({0.f, 1.f, 0.f}, 0.04f, rng);
            else if (params_.shape == RockShape::Outcrop) bedding_ = tipped({0.f, 1.f, 0.f}, 0.7f, rng);
            else bedding_ = anyWay(rng);

            const int cracks = params_.shape == RockShape::Cobble ? 0 : params_.shape == RockShape::Outcrop ? rng.nextInt(3, 5)
                                                                                                             : rng.nextInt(1, 3);
            for (int i = 0; i < cracks; ++i) {
                auto way = anyWay(rng);
                if (params_.shape == RockShape::Outcrop) way.y *= 0.25f;
                way.normalize();
                cracks_.push_back({way, reach(way) * rng.nextFloat(-0.55f, 0.55f), rng.nextFloat(0.0025f, 0.006f), rng.nextFloat(0.008f, 0.018f)});
            }
        }

        void proportions(float y, float z) {

            half_.set(0.5f, y, z);
            aim_.set(std::sqrt(0.5f), std::sqrt(y), std::sqrt(z));
        }

        // From the unit rock (its longest side about 1) to metres, or on from there.
        void resize(float by) {

            half_.multiplyScalar(by);
            for (auto& f : fractures_) f.distance *= by;
            for (auto& l : ledges_) {
                l.a.distance *= by;
                l.b.distance *= by;
            }
            for (auto& s : scars_) {
                s.centre.multiplyScalar(by);
                s.radius *= by;
            }
            for (auto& c : cracks_) {
                c.at *= by;
                c.width *= by;
                c.depth *= by;
            }
            for (float* f : {&swell_, &lump_, &flakes_, &chips_, &steps_, &layer_}) *f *= by;
        }

        [[nodiscard]] Box3 bounds() const {

            constexpr int n = 32;
            Box3 box;
            for (int j = 0; j <= n; ++j) {
                const auto b = jacobiB(2.f * static_cast<float>(j) / n - 1.f);
                for (int i = 0; i <= n; ++i) {
                    const auto a = jacobiA(2.f * static_cast<float>(i) / n - 1.f);
                    box.expandByPoint(at(onSphere(a, b), params_.size / 24.f, params_.size / 24.f).position);
                }
            }
            return box;
        }

        [[nodiscard]] float relief(const Vector3& p, const Vector3& face, Sample& out, float finest, float wall) const {

            const float size = 2.f * half_.x;
            // An octave of a given wavelength, faded out where the samples cannot carry it.
            const auto wave = [&](float length, std::uint32_t salt) {
                const float share = ramp(1.5f, 3.5f, length / finest);
                return share > 0.f ? share * noise3(scaled(p, 1.f / length), seed_ + salt) : 0.f;
            };
            float h = swell_ * (wave(0.55f * size, 1u) + 0.5f * wave(0.27f * size, 2u));
            h += lump_ * (wave(0.13f * size, 3u) + 0.55f * wave(0.066f * size, 4u) + 0.3f * wave(0.033f * size, 5u));

            // Old breaks are not everywhere.
            const float broken = ramp(-0.25f, 0.35f, noise3(scaled(p, 1.f / (0.42f * size)), seed_ + 6u));
            Vector3 bent = p;
            bent.x += 0.02f * size * noise3(scaled(p, 1.f / (0.1f * size)), seed_ + 7u);
            bent.y += 0.02f * size * noise3(scaled(p, 1.f / (0.1f * size)), seed_ + 8u);
            if (flakes_ > 0.f) {
                // Sheets have come off the faces: flat floors, one below the other, with ragged steps
                // between them that wear smooth.
                const float worn = mix(0.05f, 0.6f, saturate(params_.wear));
                const auto sheets = [&](float width, float levels, std::uint32_t salt) {
                    if (width < 4.f * wall) return 0.f;
                    const auto part = [&](float share, std::uint32_t more) {
                        const float length = width * share;
                        return length < 1.5f * wall ? 0.f : noise3(scaled(bent, 1.f / length), seed_ + salt + more);
                    };
                    const float v = levels * (part(1.f, 0u) + 0.3f * part(0.31f, 200u) + 0.12f * part(0.097f, 400u) + 0.05f * part(0.031f, 600u));
                    const float floor = std::floor(v);
                    const float edge = std::max(worn, 2.5f * levels * wall / width);
                    return (floor + ramp(0.5f - 0.5f * edge, 0.5f + 0.5f * edge, v - floor)) / levels;
                };
                h += flakes_ * (0.3f + 0.7f * broken) * (1.1f * sheets(0.5f * size, 3.2f, 9u) + 0.34f * sheets(0.19f * size, 3.f, 10u) + 0.16f * sheets(0.07f * size, 2.5f, 21u));
                if (0.09f * size > 2.f * wall) h += 0.08f * flakes_ * broken * (broken3(scaled(bent, 1.f / (0.09f * size)), seed_ + 31u) - 0.3f);
            }
            if (chips_ > 0.f && out.edge > 0.02f) {
                const float along = 0.5f + 0.5f * noise3(scaled(p, 1.f / (0.11f * size)), seed_ + 11u) +
                                    0.35f * wave(0.045f * size, 12u);
                h -= chips_ * out.edge * std::max(0.f, along);
            }
            if (steps_ > 0.f) {
                // Each bed ends where it broke: flat risers a little in or out of each other, on the
                // sides that cut the bedding.
                const float across = 1.f - std::abs(face.dot(bedding_));
                const float side = ramp(0.1f, 0.6f, across);
                if (side > 0.f) {
                    const float up = p.dot(bedding_);
                    const float level = (up + 0.45f * layer_ * noise3({up / (1.7f * layer_), 0.5f, 0.5f}, seed_ + 23u) + 0.25f * layer_ * noise3(scaled(p, 1.f / (0.3f * size)), seed_ + 13u)) / layer_;
                    const float bed = std::floor(level), into = level - bed;
                    const auto inset = [&](float b) {
                        const float own = unit(hash(static_cast<int>(b), 17, 0, seed_));
                        // A bed does not end along one line all the way round.
                        return own + 0.6f * noise3({p.x / (0.24f * size), b * 7.3f, p.z / (0.24f * size)}, seed_ + 14u);
                    };
                    const float edge = std::max(0.16f, 1.2f * wall / layer_);
                    const float here = inset(bed);
                    const float next = into > 0.5f ? inset(bed + 1.f) : inset(bed - 1.f);
                    const float t = into > 0.5f ? 0.5f * ramp(1.f - edge, 1.f + edge, into) * 2.f : 0.5f * ramp(edge, -edge, into) * 2.f;
                    h -= steps_ * side * mix(here, next, std::min(t, 0.5f));
                    // The joint between two beds, weathered back.
                    const float joint = std::min(into, 1.f - into) * layer_;
                    const float lies = into > 0.5f ? bed + 1.f : bed;
                    const float open = ramp(0.12f, 0.55f, noise3({p.x / (0.3f * size), lies * 5.1f, p.z / (0.3f * size)}, seed_ + 22u));
                    const float wide = std::max(0.035f * layer_, wall);
                    h -= 0.07f * layer_ * side * open * std::max(0.f, 1.f - joint / wide) * saturate(0.1f * layer_ / wall);
                }
            }
            for (const auto& c : cracks_) {
                const float away = p.dot(c.normal) - c.at;
                if (std::abs(away) > 4.f * c.width + 0.07f * size) continue;
                const float wander = 0.05f * size * noise3(scaled(p, 1.f / (0.3f * size)), seed_ + 15u) +
                                     0.012f * size * noise3(scaled(p, 1.f / (0.07f * size)), seed_ + 16u);
                const float d = std::abs(away + wander);
                if (d > 4.f * c.width) continue;
                // Open here, closed there.
                const float open = ramp(-0.2f, 0.3f, noise3(scaled(p, 1.f / (0.35f * size)), seed_ + 17u + static_cast<std::uint32_t>(c.at * 1e4f)));
                const float v = std::max(0.f, 1.f - d / (c.width * (0.35f + 0.65f * open)));
                // In the maps only, unless the samples are close enough to go down one wall and up the other.
                const float seen = ramp(3.f, 6.f, c.width * 2.f / finest);
                if (seen <= 0.f) continue;
                h -= c.depth * open * seen * std::sqrt(v);
                out.crack = std::max(out.crack, open * v);
                // Its lips are broken away.
                h -= 0.25f * c.depth * open * std::max(0.f, 1.f - d / (4.f * c.width));
            }

            // The grain has the same size on every rock.
            const float coarse = saturate(params_.coarseness);
            const float grain = 0.5f + 1.6f * coarse;
            h += grain * (0.0022f * wave(0.045f, 18u) + 0.0011f * wave(0.019f, 19u) + 0.0006f * wave(0.008f, 20u));
            if (coarse > 0.f) {
                // Not deeper than a small rock can carry.
                const float deep = coarse * std::min(1.f, size / 0.8f);
                const auto crest = [&](float length, std::uint32_t salt) {
                    const float share = ramp(1.5f, 3.5f, length / finest);
                    if (share <= 0.f) return 0.f;
                    const float v = 1.f - 1.7f * std::abs(noise3(scaled(bent, 1.f / length), seed_ + salt));
                    return share * (v * std::abs(v) - 0.25f);
                };
                h += deep * (0.016f * crest(0.17f, 24u) + 0.009f * crest(0.07f, 25u));
                // The harder beds stand out of the softer ones.
                const float fold = p.dot(bedding_) + 0.03f * noise3(scaled(p, 1.f / 0.3f), seed_ + 26u);
                if (finest < 0.03f) h += deep * 0.007f * noise3({fold / 0.035f, 1.7f, 0.4f}, seed_ + 27u);
                // Pits, where the stone gave way grain by grain.
                const auto pits = [&](float cell, std::uint32_t salt) {
                    if (cell < 5.f * finest) return 0.f;
                    const auto c = cell3(scaled(p, 1.f / cell), seed_ + salt);
                    const float wide = 0.18f + 0.3f * static_cast<float>(c.id >> 24) / 255.f;
                    const float in = std::max(0.f, 1.f - (c.near * c.near) / (wide * wide));
                    return (c.id & 0x800000u) != 0u ? std::sqrt(in) * wide * cell : 0.f;
                };
                const float eaten = ramp(-0.3f, 0.3f, noise3(scaled(p, 1.f / 0.35f), seed_ + 28u));
                h -= coarse * deep * eaten * (0.8f * pits(0.085f, 29u) + 0.8f * pits(0.036f, 30u));
            }
            return h;
        }

        [[nodiscard]] float mossAt(const Vector3& p, const Sample& s, float finest) const {

            if (params_.moss <= 0.f) return 0.f;
            const float size = params_.size;
            float patch = noise3(scaled(p, 1.f / std::min(0.55f, 0.5f * size)), seed_ + 41u) +
                          0.5f * noise3(scaled(p, 1.f / std::min(0.17f, 0.2f * size)), seed_ + 42u);
            if (finest < 0.02f) patch += 0.4f * noise3(scaled(p, 1.f / 0.052f), seed_ + 43u);
            if (finest < 0.006f) patch += 0.28f * noise3(scaled(p, 1.f / 0.017f), seed_ + 44u);
            // It holds in the hollows and in cracks, and leaves the edges bare.
            const float hold = -9.f * s.relief / size + 0.5f * s.crack - 0.22f * s.edge;
            const float cover = 0.75f * s.face.y + 0.55f * patch + hold;
            const float need = mix(1.15f, -0.15f, saturate(params_.moss));
            // It thins out to its rim.
            return ramp(need, need + 0.3f, cover);
        }
    };

    // --------------------------------------------------------------- the mesh

    // Quads along a side of the finest level, about 2 * size / n across: a centimetre at most up to two
    // metres, and 3 cm at six. Larger ones show as corners in the outline of a rock close by.
    constexpr int kLeastGrid = 96, kCoarsestGrid = 12;
    int gridOf(float size) { return size < 0.5f ? kLeastGrid : size < 1.f ? 2 * kLeastGrid : 4 * kLeastGrid; }

    // The rock on an n x n grid of the square.
    struct Grid {
        int n, stride;
        std::vector<Sample> samples;
        Grid(const Body& body, int n, float size)
            : n(n), stride(n + 1), samples(static_cast<std::size_t>(stride) * stride) {

            // The texture has few texels on a steep wall and would smear down it: the steps stay as
            // sloped as on the least grid, and the normal map draws them sharp.
            const float finest = 2.f * size / static_cast<float>(n), wall = 2.f * size / static_cast<float>(kLeastGrid);
            std::vector<Jacobi> as(stride), bs(stride);
            for (int i = 0; i < stride; ++i) {
                const float t = 2.f * static_cast<float>(i) / static_cast<float>(n) - 1.f;
                as[i] = jacobiA(t);
                bs[i] = jacobiB(t);
            }
            ThreadPool::shared().parallelFor(0, stride, [&](int j) {
                for (int i = 0; i < stride; ++i) samples[static_cast<std::size_t>(j) * stride + i] = body.at(onSphere(as[i], bs[j]), finest, wall);
            });
        }
        [[nodiscard]] const Sample& at(int i, int j) const { return samples[static_cast<std::size_t>(j) * stride + i]; }
        [[nodiscard]] const Vector3& p(int i, int j) const { return at(i, j).position; }
    };

    struct Mesher {
        const Grid& grid;
        std::vector<Vector3> normals;// (n + 1)^2, smooth over a 40th of a turn

        Mesher(const Grid& g, const Body& body, float size): grid(g), normals(static_cast<std::size_t>(g.n + 1) * (g.n + 1)) {

            // Differences between directions a 40th of a turn apart, not between grid points: the map folds
            // in the middles of the square's edges, where neighbours on the grid lie on one line. They
            // change slowly, so the coarsest finest grid has enough of them.
            constexpr float apart = 0.08f;
            constexpr int few = kLeastGrid;
            const float finest = 2.f * size / static_cast<float>(few);
            std::vector<Vector3> known(static_cast<std::size_t>(few + 1) * (few + 1));
            ThreadPool::shared().parallelFor(0, few + 1, [&](int j) {
                const auto b = jacobiB(2.f * static_cast<float>(j) / static_cast<float>(few) - 1.f);
                for (int i = 0; i <= few; ++i) {
                    const auto d = onSphere(jacobiA(2.f * static_cast<float>(i) / static_cast<float>(few) - 1.f), b);
                    auto side = cross(std::abs(d.y) < 0.9f ? Vector3(0.f, 1.f, 0.f) : Vector3(1.f, 0.f, 0.f), d);
                    side.normalize();
                    const auto up = cross(d, side);
                    const auto off = [&](const Vector3& way, float by) {
                        Vector3 to(d.x + by * way.x, d.y + by * way.y, d.z + by * way.z);
                        return body.at(to.normalize(), finest, finest).position;
                    };
                    Vector3 du, dv;
                    du.subVectors(off(side, apart), off(side, -apart));
                    dv.subVectors(off(up, apart), off(up, -apart));
                    known[static_cast<std::size_t>(j) * (few + 1) + i] = cross(du, dv).normalize();
                }
            });
            const int each = g.n / few;
            for (int j = 0; j <= g.n; ++j) {
                for (int i = 0; i <= g.n; ++i) {
                    const int ci = std::min(i / each, few - 1), cj = std::min(j / each, few - 1);
                    const float fx = static_cast<float>(i - ci * each) / static_cast<float>(each), fy = static_cast<float>(j - cj * each) / static_cast<float>(each);
                    const auto* row = &known[static_cast<std::size_t>(cj) * (few + 1) + ci];
                    normals[index(i, j)] = mix(mix(row[0], row[1], fx), mix(row[few + 1], row[few + 2], fx), fy).normalize();
                }
            }
        }
        [[nodiscard]] std::size_t index(int i, int j) const { return static_cast<std::size_t>(j) * (grid.n + 1) + i; }

        // Whether the quad from (i, j) to (i + s, j + s) splits along its falling diagonal: the split
        // that lies nearer the surface.
        [[nodiscard]] bool falling(int i, int j, int s) const {

            const auto between = [](const Vector3& a, const Vector3& b, const Vector3& c) {
                const Vector3 m(0.5f * (a.x + b.x) - c.x, 0.5f * (a.y + b.y) - c.y, 0.5f * (a.z + b.z) - c.z);
                return m.lengthSq();
            };
            if (s > 1) {
                const auto& mid = grid.p(i + s / 2, j + s / 2);
                return between(grid.p(i + s, j), grid.p(i, j + s), mid) < between(grid.p(i, j), grid.p(i + s, j + s), mid);
            }
            // Between grid points: the split that keeps the ridge out.
            const auto n = grid.at(i, j).face;
            const Vector3 d(grid.p(i + s, j).x + grid.p(i, j + s).x - grid.p(i, j).x - grid.p(i + s, j + s).x,
                            grid.p(i + s, j).y + grid.p(i, j + s).y - grid.p(i, j).y - grid.p(i + s, j + s).y,
                            grid.p(i + s, j).z + grid.p(i, j + s).z - grid.p(i, j).z - grid.p(i + s, j + s).z);
            return d.dot(n) > 0.f;
        }

        [[nodiscard]] std::shared_ptr<BufferGeometry> geometry(int step) const {

            const int n = grid.n / step;
            std::vector<float> position, normal, uv;
            std::vector<unsigned int> index;
            position.reserve(static_cast<std::size_t>(n + 1) * (n + 1) * 3);
            for (int j = 0; j <= n; ++j) {
                for (int i = 0; i <= n; ++i) {
                    const auto& p = grid.p(i * step, j * step);
                    const auto& m = normals[this->index(i * step, j * step)];
                    position.insert(position.end(), {p.x, p.y, p.z});
                    normal.insert(normal.end(), {m.x, m.y, m.z});
                    uv.insert(uv.end(), {toUv(2.f * static_cast<float>(i) / static_cast<float>(n) - 1.f), toUv(2.f * static_cast<float>(j) / static_cast<float>(n) - 1.f)});
                }
            }
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    const auto a = static_cast<unsigned int>(j * (n + 1) + i), b = a + 1, c = a + static_cast<unsigned int>(n) + 1, d = c + 1;
                    if (falling(i * step, j * step, step)) index.insert(index.end(), {a, b, c, b, d, c});
                    else index.insert(index.end(), {a, b, d, a, d, c});
                }
            }
            auto g = BufferGeometry::create();
            g->setIndex(index);
            g->setAttribute("position", FloatBufferAttribute::create(position, 3));
            g->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
            g->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
            return g;
        }
    };

    // ----------------------------------------------------------- the textures

    // The colour of the stone itself, linear.
    Vector3 stoneColour(Stone stone, const Vector3& p, const Vector3& bedding, std::uint32_t seed, float texel) {

        const auto wave = [&](float length, std::uint32_t salt) { return noise3(scaled(p, 1.f / length), seed + salt); };
        const float broad = wave(0.7f, 71u), blotch = wave(0.16f, 72u) + 0.5f * wave(0.07f, 73u);
        const float speck = texel < 0.006f ? wave(0.009f, 74u) : 0.f;
        const float fold = p.dot(bedding) + 0.02f * wave(0.4f, 75u) + 0.005f * wave(0.12f, 76u);
        switch (stone) {
            case Stone::Gneiss: {
                // Thin bands, folded as they were laid down, clear here and drowned there.
                const float bent = fold + 0.06f * wave(0.8f, 82u) + 0.008f * wave(0.23f, 83u);
                const float band = noise3({bent / 0.045f, 3.1f, 0.6f * broad}, seed + 77u) + 0.7f * noise3({bent / 0.014f, 9.7f, 0.9f * broad}, seed + 78u);
                const float clear = ramp(-0.45f, 0.55f, wave(0.33f, 84u) + 0.4f * wave(0.1f, 86u));
                const float grain = texel < 0.008f ? wave(0.006f, 85u) : 0.f;
                const float light = saturate(0.5f + mix(0.05f, 0.3f, clear) * band * 1.5f + 0.09f * blotch + 0.42f * grain + 0.16f * speck);
                return scaled(mix(Vector3(0.062f, 0.058f, 0.053f), Vector3(0.232f, 0.208f, 0.172f), light), 1.f + 0.12f * broad);
            }
            case Stone::Granite: {
                const float grain = texel < 0.008f ? 1.f : 0.3f;
                const auto crystal = cell3(scaled(p, 1.f / 0.0095f), seed + 79u);
                const float kind = unit(hash(static_cast<int>(crystal.id >> 7), 5, 3, seed));
                const Vector3 mean(0.205f, 0.178f, 0.153f);
                const Vector3 mineral = kind < 0.17f ? Vector3(0.028f, 0.027f, 0.028f)
                                        : kind < 0.5f ? Vector3(0.19f, 0.185f, 0.175f)
                                        : kind < 0.8f ? Vector3(0.30f, 0.225f, 0.185f)
                                                      : Vector3(0.36f, 0.34f, 0.31f);
                return scaled(mix(mean, mineral, 0.75f * grain), 1.f + 0.14f * blotch + 0.12f * broad);
            }
            case Stone::Basalt: {
                const float light = saturate(0.4f + 0.3f * blotch + 0.2f * broad + 0.2f * speck);
                return mix(Vector3(0.030f, 0.031f, 0.033f), Vector3(0.092f, 0.088f, 0.082f), light);
            }
            case Stone::Sandstone: {
                const float band = noise3({fold / 0.028f, 4.3f, 0.f}, seed + 80u) + 0.5f * noise3({fold / 0.008f, 2.9f, 0.f}, seed + 81u);
                const float light = saturate(0.5f + 0.35f * band + 0.12f * blotch + 0.18f * speck);
                return scaled(mix(Vector3(0.150f, 0.088f, 0.046f), Vector3(0.345f, 0.235f, 0.135f), light), 1.f + 0.15f * broad);
            }
        }
        return {0.15f, 0.15f, 0.15f};
    }

    // Crusts that grow outwards from a point: how much of one is here, and its colour.
    struct Crust {
        float cover = 0.f;
        Vector3 colour;
    };
    Crust crustAt(const Vector3& p, float cell, float share, std::uint32_t seed) {

        const Vector3 q = scaled(p, 1.f / cell);
        const float ragged = 0.2f * noise3(scaled(q, 2.7f), seed + 1u) + 0.16f * noise3(scaled(q, 6.9f), seed + 2u);
        const auto c = cell3(q, seed);
        const auto draw = [&](int k) { return unit(hash(static_cast<int>(c.id >> 3), k, 1, seed)); };
        if (draw(1) > share) return {};
        const float radius = 0.18f + 0.42f * std::max(draw(2) * draw(4), share - 0.7f);
        // Not into its neighbour's cell, where another would cut it off along a line.
        const float room = std::min(radius, 0.5f * (c.near + c.next) - 0.02f);
        const float d = c.near + ragged;
        Crust out;
        out.cover = ramp(room, room - 0.07f, d);
        if (out.cover <= 0.f) return out;
        const float kind = draw(3), age = d / std::max(radius, 0.01f);
        if (kind < 0.6f) out.colour = Vector3(0.29f, 0.30f, 0.255f);      // grey crusts
        else if (kind < 0.8f) out.colour = Vector3(0.225f, 0.235f, 0.105f);// map lichen
        else if (kind < 0.975f) out.colour = Vector3(0.022f, 0.022f, 0.020f);// black crusts
        else out.colour = Vector3(0.30f, 0.135f, 0.030f);
        // Pale at the growing rim, cracked and darker inside.
        out.colour = scaled(out.colour, mix(0.68f, 1.12f, ramp(0.3f, 0.95f, age)) * (1.f + 0.25f * noise3(scaled(q, 13.f), seed + 3u)));
        return out;
    }

    struct Maps {
        std::shared_ptr<Texture> colour, normal, roughness;
    };

    Maps bake(const RockParams& params, const Body& body, const Mesher& mesh) {

        const int dim = std::clamp(params.textureSize, 64, 4096);
        const Grid& grid = mesh.grid;
        const float texel = 2.f * params.size / static_cast<float>(dim);// about, on the surface

        // Every texel, and one more round the edge for the differences.
        const int stride = dim + 2;
        std::vector<Jacobi> as(stride), bs(stride);
        for (int i = 0; i < stride; ++i) {
            const float t = fromUv((static_cast<float>(i) - 0.5f) / static_cast<float>(dim));
            as[i] = jacobiA(t);
            bs[i] = jacobiB(t);
        }
        std::vector<Sample> fine(static_cast<std::size_t>(stride) * stride);
        auto& pool = ThreadPool::shared();
        pool.parallelFor(0, stride, [&](int j) {
            for (int i = 0; i < stride; ++i) fine[static_cast<std::size_t>(j) * stride + i] = body.at(onSphere(as[i], bs[j]), texel, texel);
        });
        const auto at = [&](int i, int j) -> const Sample& { return fine[static_cast<std::size_t>(j + 1) * stride + i + 1]; };

        // How far each point stands out from its surroundings, at two ranges.
        const auto blurred = [&](int radius) {
            std::vector<float> in(static_cast<std::size_t>(dim) * dim), out(in.size());
            for (int j = 0; j < dim; ++j) {
                for (int i = 0; i < dim; ++i) in[static_cast<std::size_t>(j) * dim + i] = at(i, j).relief;
            }
            for (int pass = 0; pass < 4; ++pass) {// along and across, twice each
                const bool along = pass % 2 == 0;
                pool.parallelFor(0, dim, [&](int line) {
                    const auto cell = [&](int k) { return along ? static_cast<std::size_t>(line) * dim + k : static_cast<std::size_t>(k) * dim + line; };
                    double sum = 0.0;
                    const auto clamped = [&](int k) { return in[cell(std::clamp(k, 0, dim - 1))]; };
                    for (int k = -radius; k <= radius; ++k) sum += clamped(k);
                    for (int k = 0; k < dim; ++k) {
                        out[cell(k)] = static_cast<float>(sum / (2 * radius + 1));
                        sum += clamped(k + radius + 1) - clamped(k - radius);
                    }
                });
                std::swap(in, out);
            }
            return in;
        };
        const auto near = blurred(std::max(1, dim / 170)), far = blurred(std::max(2, dim / 40));

        std::vector<unsigned char> colour(static_cast<std::size_t>(dim) * dim * 4, 255), normal(colour), rough(colour);
        const auto seed = body.seed();
        const auto srgb = [](float c) {
            c = saturate(c);
            return noise::toByte(c <= 0.0031308f ? 12.92f * c : 1.055f * std::pow(c, 1.f / 2.4f) - 0.055f);
        };

        pool.parallelFor(0, dim, [&](int j) {
            for (int i = 0; i < dim; ++i) {
                const auto& s = at(i, j);
                const auto k = static_cast<std::size_t>(j) * dim + i;

                // The surface's own normal.
                Vector3 du, dv;
                du.subVectors(at(i + 1, j).position, at(i - 1, j).position);
                dv.subVectors(at(i, j + 1).position, at(i, j - 1).position);
                auto n = cross(du, dv);
                if (!(n.length() > 0.1f * du.length() * dv.length()) || n.dot(s.face) <= 0.f) n = s.face;
                n.normalize();

                // In the frame a renderer builds from the finest mesh: the triangle's u direction, square
                // to the interpolated normal.
                const float gx = std::clamp((fromUv((static_cast<float>(i) + 0.5f) / static_cast<float>(dim)) * 0.5f + 0.5f) * static_cast<float>(grid.n), 0.f, static_cast<float>(grid.n));
                const float gy = std::clamp((fromUv((static_cast<float>(j) + 0.5f) / static_cast<float>(dim)) * 0.5f + 0.5f) * static_cast<float>(grid.n), 0.f, static_cast<float>(grid.n));
                const int ci = std::min(static_cast<int>(gx), grid.n - 1), cj = std::min(static_cast<int>(gy), grid.n - 1);
                const float fx = gx - static_cast<float>(ci), fy = gy - static_cast<float>(cj);
                Vector3 across, base;
                const auto& n00 = mesh.normals[mesh.index(ci, cj)];
                const auto& n10 = mesh.normals[mesh.index(ci + 1, cj)];
                const auto& n01 = mesh.normals[mesh.index(ci, cj + 1)];
                const auto& n11 = mesh.normals[mesh.index(ci + 1, cj + 1)];
                const auto weigh = [&](const Vector3& a, float wa, const Vector3& b, float wb, const Vector3& c, float wc) {
                    base.set(a.x * wa + b.x * wb + c.x * wc, a.y * wa + b.y * wb + c.y * wc, a.z * wa + b.z * wb + c.z * wc);
                };
                if (mesh.falling(ci, cj, 1)) {
                    if (fx + fy < 1.f) {
                        weigh(n00, 1.f - fx - fy, n10, fx, n01, fy);
                        across.subVectors(grid.p(ci + 1, cj), grid.p(ci, cj));
                    } else {
                        weigh(n11, fx + fy - 1.f, n10, 1.f - fy, n01, 1.f - fx);
                        across.subVectors(grid.p(ci + 1, cj + 1), grid.p(ci, cj + 1));
                    }
                } else if (fx > fy) {
                    weigh(n00, 1.f - fx, n10, fx - fy, n11, fy);
                    across.subVectors(grid.p(ci + 1, cj), grid.p(ci, cj));
                } else {
                    weigh(n00, 1.f - fy, n01, fy - fx, n11, fx);
                    across.subVectors(grid.p(ci + 1, cj + 1), grid.p(ci, cj + 1));
                }
                base.normalize();
                across.addScaledVector(base, -across.dot(base)).normalize();
                const auto up = cross(base, across);
                Vector3 t(n.dot(across), n.dot(up), std::max(0.12f, n.dot(base)));
                t.normalize();
                normal[4 * k + 0] = noise::toByte(t.x * 0.5f + 0.5f);
                normal[4 * k + 1] = noise::toByte(t.y * 0.5f + 0.5f);
                normal[4 * k + 2] = noise::toByte(t.z * 0.5f + 0.5f);

                // Grain by grain, whatever the stone.
                const float mote = unit(hash(i, j, 5, seed)) - 0.5f;

                // The stone, weathered: pale where it stands out, dark where dirt and water stay.
                const auto p = body.inStone(s.position);
                const float out = std::clamp((s.relief - near[k]) / (1.2f * texel), -1.f, 1.f);
                const float ridge = std::clamp((s.relief - far[k]) / (0.006f * params.size), -1.f, 1.f);
                auto c = stoneColour(params.stone, p, body.bedding(), seed, texel);
                const float old = saturate(params.weathering);
                // An old skin hides the stone's pattern; it is thinner where the stone stands out.
                const float skin = old * saturate(0.55f + 0.5f * noise3(scaled(p, 1.f / 0.21f), seed + 90u) + 0.25f * noise3(scaled(p, 1.f / 0.05f), seed + 89u) - 0.25f * ridge);
                c = mix(scaled(c, 1.35f - 0.5f * old), Vector3(0.104f, 0.090f, 0.068f), 0.72f * skin);
                const float rust = old * ramp(0.25f, 0.7f, noise3(scaled(p, 1.f / 0.33f), seed + 91u) + 0.4f * noise3(scaled(p, 1.f / 0.06f), seed + 92u));
                c = mix(c, Vector3(c.x * 1.3f, c.y * 0.9f, c.z * 0.55f), 0.85f * rust);
                // Runs of water and dust down the steep sides.
                const float steep = 1.f - std::abs(n.y);
                const float sway = 0.05f * noise3(scaled(p, 1.f / 0.16f), seed + 93u);
                const float away = 0.8f * p.x - 0.6f * p.z + sway, along = 0.6f * p.x + 0.8f * p.z - sway;
                const float runs = noise3({away / 0.085f, p.y / 0.9f, along / 0.085f}, seed + 94u) + 0.45f * noise3({along / 0.03f, p.y / 0.35f, away / 0.03f}, seed + 87u);
                const float wet = ramp(-0.35f, 0.35f, noise3(scaled(p, 1.f / 0.5f), seed + 86u));
                c = scaled(c, 1.f - 0.45f * old * steep * wet * ramp(0.05f, 0.75f, runs));
                c = scaled(c, (1.f + 0.3f * mote) * (1.f + 0.16f * out) * (1.f + (ridge > 0.f ? 0.12f : 0.42f) * ridge) * (1.f + 0.14f * s.edge));
                float roughness = mix(0.72f, 0.9f, old) - 0.05f * ridge;

                // Lichen: on the open sides, not where it is wet and not under the soil's splash.
                if (params.lichen > 0.f) {
                    const float open = ramp(-0.35f, 0.25f, n.y) * ramp(0.02f, 0.16f, s.position.y) * (1.f - 0.8f * saturate(-ridge));
                    // In colonies, until they have run together.
                    const float field = noise3(scaled(p, 1.f / 0.42f), seed + 95u) + 0.5f * noise3(scaled(p, 1.f / 0.13f), seed + 88u);
                    const float need = mix(0.5f, -1.3f, params.lichen);
                    const float share = mix(0.75f, 1.f, params.lichen) * open * ramp(need - 0.15f, need + 0.4f, field);
                    for (const auto& [cell, salt] : {std::pair{0.034f, 121u}, std::pair{0.075f, 111u}, std::pair{0.17f, 101u}}) {
                        if (cell < 4.f * texel) continue;
                        const auto crust = crustAt(p, cell, share, seed + salt);
                        c = mix(c, crust.colour, 0.82f * crust.cover);
                        roughness = mix(roughness, 0.95f, crust.cover);
                    }
                    // A thin film of it everywhere else.
                    c = mix(c, Vector3(0.17f, 0.18f, 0.15f), 0.28f * share * (0.6f + 0.4f * noise3(scaled(p, 1.f / 0.03f), seed + 96u)));
                }

                // Splashed and damp at the foot.
                const float foot = ramp(0.12f, -0.02f, s.position.y + 0.05f * noise3(scaled(p, 1.f / 0.1f), seed + 97u));
                c = mix(c, scaled(Vector3(0.075f, 0.058f, 0.038f), 1.f), 0.62f * foot);
                c = scaled(c, 1.f - 0.5f * s.crack);

                if (s.moss > 0.f) {
                    const float tuft = noise3(scaled(p, 1.f / 0.031f), seed + 61u), thread = texel < 0.004f ? noise3(scaled(p, 1.f / 0.009f), seed + 62u) : 0.f;
                    const float hue = noise3(scaled(p, 1.f / 0.3f), seed + 99u) + 0.5f * noise3(scaled(p, 1.f / 0.08f), seed + 98u);
                    // Dark and olive to yellow-green, its tips pale, its old parts and its rim brown.
                    auto green = mix(Vector3(0.036f, 0.047f, 0.014f), Vector3(0.112f, 0.112f, 0.030f), saturate(0.45f + 0.7f * hue + 0.25f * tuft));
                    green = scaled(green, (1.f + 0.45f * thread) * (0.85f + 0.4f * tuft));
                    const float brown = std::max(ramp(0.45f, 0.95f, hue + 0.3f * thread) * 0.4f, ramp(0.5f, 0.1f, s.moss) * 0.8f);
                    green = mix(green, Vector3(0.080f, 0.060f, 0.030f), brown);
                    const float cover = ramp(0.02f, 0.3f, s.moss + 0.12f * thread);
                    c = mix(c, green, cover);
                    roughness = mix(roughness, 1.f, cover);
                }

                colour[4 * k + 0] = srgb(c.x);
                colour[4 * k + 1] = srgb(c.y);
                colour[4 * k + 2] = srgb(c.z);
                rough[4 * k + 0] = 255;
                rough[4 * k + 1] = noise::toByte(roughness);
                rough[4 * k + 2] = 0;
            }
        });

        const auto finish = [&](std::vector<unsigned char>& px, bool colourData) {
            auto t = DataTexture::create(ImageData{std::move(px)}, static_cast<unsigned int>(dim), static_cast<unsigned int>(dim));
            texgen::finishTexture(t, colourData, false, 4);
            if (!colourData) t->colorSpace = ColorSpace::Linear;
            return t;
        };
        return {finish(colour, true), finish(normal, false), finish(rough, false)};
    }

}// namespace

RockParams& RockParams::dress(RockLook look) {

    const auto set = [&](float worn, float aged, float coarse, float mossy, float crusted) {
        wear = worn;
        weathering = aged;
        coarseness = coarse;
        moss = mossy;
        lichen = crusted;
    };
    switch (look) {
        case RockLook::Broken: set(0.f, 0.f, 0.1f, 0.f, 0.f); break;
        case RockLook::Weathered: set(0.95f, 1.f, 0.2f, 0.f, 0.12f); break;
        case RockLook::Textured: set(0.6f, 0.55f, 1.f, 0.f, 0.1f); break;
        case RockLook::Lichened: set(0.45f, 0.5f, 0.3f, 0.05f, 1.f); break;
        case RockLook::Mossy: set(0.6f, 0.7f, 0.35f, 0.8f, 0.3f); break;
    }
    return *this;
}

float threepp::terrain::densityOf(Stone stone) {

    switch (stone) {
        case Stone::Granite: return 2650.f;
        case Stone::Basalt: return 2900.f;
        case Stone::Sandstone: return 2300.f;
        default: return 2700.f;
    }
}

Rock threepp::terrain::makeRock(const RockParams& given) {

    RockParams params = given;
    params.size = std::max(params.size, 0.02f);

    const Body body(params);
    const int n = gridOf(params.size);
    const Grid grid(body, n, params.size);
    const Mesher mesher(grid, body, params.size);

    Rock rock;
    // The finest is within a third of a quad of the whole grid: what is smaller is in the normal map. A grid half as fine would
    // not come out lighter than that, so the next has a quarter of its quads a side. From there on each has half of the one
    // before, and is as close to the rock as its quads are small. All are in the fewest triangles that take them there. The
    // edges of the square, which are folded onto themselves, stay as they are.
    std::vector<int> steps{1};
    for (int step = 4; n / step >= kCoarsestGrid; step *= 2) steps.push_back(step);
    rock.levels.resize(steps.size());
    ThreadPool::shared().parallelFor(0, static_cast<int>(steps.size()), [&](int l) {
        const int step = steps[static_cast<std::size_t>(l)];
        const float off = step == 1 ? 1.f / 3.f : 0.06f * static_cast<float>(step);// in quads of the whole grid
        rock.levels[static_cast<std::size_t>(l)] = thinGeometry(*mesher.geometry(step), off * 2.f * params.size / static_cast<float>(n), true);
    });
    rock.levels.front()->computeBoundingBox();
    rock.min = rock.levels.front()->boundingBox->min();
    rock.max = rock.levels.front()->boundingBox->max();

    const auto maps = bake(params, body, mesher);
    rock.material = MeshStandardMaterial::create();
    rock.material->name = "rock";
    rock.material->map = maps.colour;
    rock.material->normalMap = maps.normal;
    rock.material->roughnessMap = maps.roughness;
    rock.material->roughness = 1.f;
    rock.material->metalness = 0.f;
    rock.density = densityOf(params.stone);
    return rock;
}

std::shared_ptr<LOD> threepp::terrain::createRock(const RockParams& params) {

    return createRock(makeRock(params));
}

std::shared_ptr<LOD> threepp::terrain::createRock(const Rock& rock) {

    auto lod = LOD::create();
    lod->name = "Rock";
    // At 1080 lines and 50 degrees of view a metre at distance d is 1160 / d pixels; a level's
    // quads are about 2 * size / n across. It takes over where they are 3 pixels.
    const float size = std::max(rock.max.x - rock.min.x, rock.max.z - rock.min.z);
    float distance = 0.f;
    for (const auto& level : rock.levels) {
        auto mesh = Mesh::create(level, rock.material);
        mesh->castShadow = mesh->receiveShadow = true;
        mesh->name = "Level " + std::to_string(lod->getLevels().size() + 1);
        lod->addLevel(mesh, distance, 0.1f);
        // The next one has half as many quads a side, and the last of all kCoarsestGrid.
        const auto after = static_cast<int>(rock.levels.size() - lod->getLevels().size()) - 1;
        distance = 1160.f * 2.f * size / std::ldexp(static_cast<float>(kCoarsestGrid), after) / 3.f;
    }
    return lod;
}
