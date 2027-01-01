
#include "threepp/extras/vegetation/WildPlants.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <vector>

using namespace threepp;
using namespace threepp::vegetation;

namespace {

    using Rgb = std::array<float, 3>;

    constexpr float kPi = 3.14159265f;
    constexpr float kGolden = 2.39996323f;// the angle from one leaf to the next round a stem

    Rgb mix(const Rgb& a, const Rgb& b, float t) {
        return {a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t};
    }
    Rgb shade(const Rgb& c, float k) { return {c[0] * k, c[1] * k, c[2] * k}; }
    float mix(float a, float b, float t) { return a + (b - a) * t; }
    float smooth(float a, float b, float x) {
        const float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }

    const Vector3 kUp{0.f, 1.f, 0.f};

    Vector3 unit(Vector3 v) { return v.normalize(); }
    Vector3 cross(const Vector3& a, const Vector3& b) { return Vector3().crossVectors(a, b); }
    Vector3 mix(const Vector3& a, const Vector3& b, float t) { return a + (b - a) * t; }
    Vector3 heading(float yaw) { return {std::cos(yaw), 0.f, std::sin(yaw)}; }
    Vector3 turned(const Vector3& v, const Vector3& axis, float angle) {
        const float c = std::cos(angle), s = std::sin(angle);
        return v * c + cross(axis, v) * s + axis * (axis.dot(v) * (1.f - c));
    }
    // Something square to d.
    Vector3 beside(const Vector3& d) { return unit(cross(d, std::abs(d.y) < 0.9f ? kUp : Vector3{1.f, 0.f, 0.f})); }
    // Square to d, `angle` round it.
    Vector3 around(const Vector3& d, float angle) {
        const Vector3 u = beside(d);
        return turned(u, d, angle);
    }

    // A line grown through space: a stem, a frond's rib.
    struct Path {
        std::vector<Vector3> points;

        [[nodiscard]] Vector3 at(float t) const {
            const float f = std::clamp(t, 0.f, 1.f) * static_cast<float>(points.size() - 1);
            const auto i = std::min(static_cast<size_t>(f), points.size() - 2);
            return mix(points[i], points[i + 1], f - static_cast<float>(i));
        }
        [[nodiscard]] Vector3 along(float t) const {
            const float f = std::clamp(t, 0.f, 1.f) * static_cast<float>(points.size() - 1);
            const auto i = std::min(static_cast<size_t>(f), points.size() - 2);
            return unit(points[i + 1] - points[i]);
        }
    };

    // From `foot`, first along `from`, turning evenly to run along `to` at its end.
    Path bend(const Vector3& foot, const Vector3& from, const Vector3& to, float length, int segments = 8) {
        Path path;
        path.points.push_back(foot);
        Vector3 p = foot;
        for (int k = 0; k < segments; ++k) {
            const float t = (static_cast<float>(k) + 0.5f) / static_cast<float>(segments);
            p += unit(mix(from, to, t)) * (length / static_cast<float>(segments));
            path.points.push_back(p);
        }
        return path;
    }

    // A leaf's or a petal's form.
    struct Blade {
        float length, width;
        float belly = 0.4f;// where along it is widest
        float point = 1.f; // under 1 rounder, over 1 more pointed
        float fold = 0.25f;// the halves' rise from flat, radians
        float curl = 0.4f; // the turn from base to tip, away from its face, radians
        Rgb low{}, high{}; // at the base and the tip
        Rgb rib{-1.f, 0.f, 0.f};// along the middle; the blade's own when negative
        bool toothed = false;   // every other segment out, the next in
        float cut = 0.86f;      // what is left of the width between two teeth: low for a lobed leaf
        bool oblong = false;    // the teeth blunt leaflets leaning forward, three segments to each
        float notch = 0.f;      // how far the tip is cut in, a share of the length: a heart
    };

    // Leaves that lie or hang more than they stand: the light on one sheet, turned for its other side, is right on both. An
    // upright blade, or an arching frond of bracken, needs two faces, each leaning out of the plant, or its back is dark.
    constexpr bool broadLeaved(WildPlant plant) {
        switch (plant) {
            case WildPlant::Fireweed:
            case WildPlant::Nettle:
            case WildPlant::CowParsley:
            case WildPlant::Daisy:
            case WildPlant::Clover:
            case WildPlant::Cranesbill:
            case WildPlant::Bilberry:
            case WildPlant::WoodFern:
            case WildPlant::WoodSorrel:
            case WildPlant::FeatherMoss: return true;
            default: return false;
        }
    }

    class Grower {

    public:
        Grower(WildPlant plant, int seed, int level)
            : level(level), rng_(math::Rng(static_cast<std::uint32_t>(seed)).fork(static_cast<std::uint64_t>(plant))), single_(broadLeaved(plant)) {}

        const int level;

        void grow(WildPlant plant);
        std::shared_ptr<BufferGeometry> finish();

        // Where the open flowers of what has grown are.
        std::vector<vegetation::WildPlantFlower> flowers;

    private:
        void bloom(const Vector3& at, const Vector3& up) { flowers.push_back({at, up}); }

        math::Rng rng_;
        std::uint64_t streams_ = 0;

        std::vector<Vector3> position_, normal_;
        std::vector<Rgb> color_;
        std::vector<unsigned int> index_;

        // How the plant is lit as a mass: a leaf's normal leans `lean_` of the way to the direction out of the plant.
        Vector3 heart_{0.f, 0.f, 0.f};
        float lean_ = 0.35f, upward_ = 0.5f;
        bool single_;// a sheet is one surface, for a material that shows it from both sides
        float occlusion_ = 0.8f;

        struct Deposit {
            Vector3 at;
            float area;
        };
        std::vector<Deposit> deposits_;

        // ---- levels ----------------------------------------------------------------------------------------------

        // This level's of four values.
        template<class T>
        [[nodiscard]] T by(T close, T near, T middle, T far) const {
            return level == 0 ? close : level == 1 ? near : level == 2 ? middle : far;
        }

        // The draws of one part of a plant. Every level draws the same, whatever it leaves out, so all grow one plant: skip a
        // piece after its draws and not before them, or what is drawn next lands elsewhere in that level.
        math::Rng stream() { return rng_.fork(streams_++); }

        // Whether a level that keeps `share` of a row of pieces keeps the i-th: evenly along the row. Not in step with
        // kGolden, or it would keep one side of a stem and bare the other.
        static bool kept(int i, float share) {
            const double f = (i + 0.5) * 0.83163;
            return share >= 1.f || f - std::floor(f) < static_cast<double>(share);
        }
        // How much larger the kept ones are, for the same cover.
        static float grown(float share) { return 1.f / std::sqrt(share); }

        // Leaf area at a place, for the shade in the plant: told of every piece, drawn or not.
        void deposit(const Vector3& at, float area) { deposits_.push_back({at, area}); }

        // ---- pieces ----------------------------------------------------------------------------------------------

        [[nodiscard]] Vector3 outward(const Vector3& p) const {
            Vector3 d = p - heart_;
            d = d.lengthSq() > 1e-10f ? unit(d) : kUp;
            d = d * (1.f - upward_) + kUp * upward_;
            return d.lengthSq() > 1e-6f ? unit(d) : kUp;
        }

        unsigned int vertex(const Vector3& p, const Vector3& n, const Rgb& c) {
            position_.push_back(p);
            normal_.push_back(n);
            color_.push_back(c);
            return static_cast<unsigned int>(position_.size() - 1);
        }

        void triangle(unsigned int a, unsigned int b, unsigned int c) { index_.insert(index_.end(), {a, b, c}); }

        // A thin piece with both its faces. `triangles` are wound for the front, which looks along the normals.
        void sheet(const std::vector<Vector3>& p, const std::vector<Vector3>& n, const std::vector<Rgb>& c,
                   const std::vector<std::array<unsigned int, 3>>& triangles) {
            const float lean = std::min(lean_, 0.45f);// under a half: the two never cancel
            for (const float side : {1.f, -1.f}) {
                if (single_ && side < 0.f) break;
                const auto base = static_cast<unsigned int>(position_.size());
                for (size_t i = 0; i < p.size(); ++i) vertex(p[i], unit(n[i] * (side * (1.f - lean)) + outward(p[i]) * lean), c[i]);
                for (const auto& t : triangles) {
                    if (side > 0.f) triangle(base + t[0], base + t[1], base + t[2]);
                    else triangle(base + t[0], base + t[2], base + t[1]);
                }
            }
        }

        // A leaf from `at` along `d`, its upper face to `facing`. segments 1: a flat diamond.
        void leaf(const Vector3& at, const Vector3& d0, const Vector3& facing, const Blade& b, int segments) {
            const Vector3 across = unit(cross(d0, facing));
            const float power = std::log(0.5f) / std::log(b.belly);
            const auto outline = [&](float t) { return std::pow(std::max(std::sin(kPi * std::pow(t, power)), 0.f), b.point); };
            // In few segments it is cut wider, to the area it has in many.
            float full = 1.f;
            if (segments < 6) {
                float whole = 0.f, cut = 0.f;
                for (int k = 1; k < 12; ++k) whole += outline(static_cast<float>(k) / 12.f) / 12.f;
                for (int k = 1; k < segments; ++k) cut += outline(static_cast<float>(k) / static_cast<float>(segments)) / static_cast<float>(segments);
                full = whole / (segments < 2 ? 0.5f : cut);
            }
            const auto width = [&](float t) { return 0.5f * b.width * full * outline(t); };
            const bool ribbed = b.rib[0] >= 0.f;
            std::vector<Vector3> p, n;
            std::vector<Rgb> c;
            std::vector<std::array<unsigned int, 3>> tri;

            if (segments <= 1) {
                const Vector3 d = d0, n0 = cross(across, d);
                const Vector3 tip = at + unit(turned(d, across, -0.5f * b.curl)) * b.length;
                const Vector3 mid = mix(at, tip, b.belly) + n0 * (0.12f * b.curl * b.length);
                const Rgb edge = mix(b.low, b.high, b.belly), half = ribbed ? mix(edge, b.rib, 0.3f) : edge;
                p = {at, mid + across * (0.5f * b.width * full), tip, mid - across * (0.5f * b.width * full)};
                n = {n0, n0, n0, n0};
                c = {b.low, half, b.high, half};
                tri = {{0u, 1u, 2u}, {0u, 2u, 3u}};
                sheet(p, n, c, tri);
                return;
            }

            Vector3 centre = at;
            const float step = b.length / static_cast<float>(segments);
            for (int k = 0; k <= segments; ++k) {
                const float t = static_cast<float>(k) / static_cast<float>(segments);
                const Vector3 d = turned(d0, across, -b.curl * t), n0 = cross(across, d);
                const Rgb edge = mix(b.low, b.high, t);
                p.push_back(centre);
                n.push_back(n0);
                c.push_back(ribbed ? mix(b.rib, edge, 0.35f * t) : edge);
                if (k > 0 && k < segments) {
                    float w = width(t), forward = 0.f;
                    if (b.toothed) {
                        if (b.oblong) {
                            constexpr std::array<float, 3> slant{0.f, 0.30f, 0.60f};
                            w *= k % 3 == 0 ? b.cut : (k % 3 == 1 ? 0.94f : 1.08f);
                            forward = slant[k % 3] * step;
                        } else {
                            const bool out = k % 2 == 1;
                            w *= out ? 1.12f : b.cut;
                            forward = out ? 0.35f * step : -0.25f * (1.f - b.cut) * step;
                        }
                    }
                    for (const float side : {1.f, -1.f}) {
                        p.push_back(centre + across * (side * w * std::cos(b.fold)) + n0 * (w * std::sin(b.fold)) + d * forward);
                        n.push_back(unit(n0 * std::cos(b.fold) - across * (side * std::sin(b.fold))));
                        c.push_back(edge);
                    }
                }
                centre += turned(d0, across, -b.curl * (t + 0.5f / static_cast<float>(segments))) * step;
            }
            if (b.notch > 0.f) p.back() -= turned(d0, across, -b.curl) * (b.notch * b.length);
            // Rows of (middle, right, left), but one point at either end.
            const auto row = [&](int k) { return static_cast<unsigned int>(k == 0 ? 0 : 3 * k - 2); };
            tri.push_back({0u, row(1) + 1u, row(1)});
            tri.push_back({0u, row(1), row(1) + 2u});
            for (int k = 1; k + 1 < segments; ++k) {
                const auto a = row(k), z = row(k + 1);
                tri.push_back({a, z + 1u, z});
                tri.push_back({a, a + 1u, z + 1u});
                tri.push_back({a, z, z + 2u});
                tri.push_back({a, z + 2u, a + 2u});
            }
            const auto a = row(segments - 1), tip = row(segments);
            tri.push_back({a, a + 1u, tip});
            tri.push_back({a, tip, a + 2u});
            sheet(p, n, c, tri);
        }

        // A round stem along a path. It ends in a point.
        void stem(const Path& path, float r0, float r1, const Rgb& low, const Rgb& high, int sides, int segments) {
            const auto base = static_cast<unsigned int>(position_.size());
            for (int k = 0; k <= segments; ++k) {
                const float t = static_cast<float>(k) / static_cast<float>(segments);
                const Vector3 at = path.at(t), d = path.along(t), u = beside(d), v = cross(d, u);
                const Rgb c = mix(low, high, t);
                if (k == segments) {
                    vertex(at, d, c);
                    break;
                }
                for (int i = 0; i < sides; ++i) {
                    const float a = 2.f * kPi * static_cast<float>(i) / static_cast<float>(sides);
                    const Vector3 out = u * std::cos(a) + v * std::sin(a);
                    vertex(at + out * mix(r0, r1, t), unit(out + outward(at) * 0.3f), c);
                }
            }
            const auto s = static_cast<unsigned int>(sides);
            for (int k = 0; k < segments; ++k) {
                const auto a = base + s * static_cast<unsigned int>(k), b = a + s;
                for (unsigned int i = 0; i < s; ++i) {
                    const auto j = (i + 1u) % s;
                    if (k + 1 == segments) {
                        triangle(a + i, a + j, b);
                    } else {
                        triangle(a + i, a + j, b + j);
                        triangle(a + i, b + j, b + i);
                    }
                }
            }
        }

        // A closed spindle from a to b, widest at `belly`: a bud, a shoot's scale leaves, a flower spike from afar.
        void spindle(const Vector3& a, const Vector3& b, float radius, const Rgb& low, const Rgb& high, int sides, float belly = 0.4f) {
            const Vector3 d = unit(b - a), u = beside(d), v = cross(d, u), middle = mix(a, b, belly);
            const auto base = static_cast<unsigned int>(position_.size());
            const auto s = static_cast<unsigned int>(sides);
            const auto lit = [&](const Vector3& n, const Vector3& p) { return unit(n * 0.7f + outward(p) * 0.3f); };
            vertex(a, lit(d * -1.f + u * 0.01f, a), low);
            vertex(b, lit(d + u * 0.01f, b), high);
            for (unsigned int i = 0; i < s; ++i) {
                const float w = 2.f * kPi * static_cast<float>(i) / static_cast<float>(sides);
                const Vector3 out = u * std::cos(w) + v * std::sin(w);
                vertex(middle + out * radius, lit(out, middle), mix(low, high, belly));
            }
            for (unsigned int i = 0; i < s; ++i) {
                const auto j = (i + 1u) % s;
                triangle(base, base + 2u + j, base + 2u + i);
                triangle(base + 1u, base + 2u + i, base + 2u + j);
            }
        }

        // A low dome looking along `up`: a daisy's disc.
        void dome(const Vector3& at, const Vector3& up, float radius, float height, const Rgb& middle, const Rgb& rim, int sides, int rings) {
            const Vector3 u = beside(up), v = cross(up, u);
            const auto top = vertex(at + up * height, up, middle);
            const auto s = static_cast<unsigned int>(sides);
            for (int k = 1; k <= rings; ++k) {
                const float a = 0.5f * kPi * static_cast<float>(k) / static_cast<float>(rings);
                for (int i = 0; i < sides; ++i) {
                    const float w = 2.f * kPi * (static_cast<float>(i) + 0.5f * static_cast<float>(k % 2)) / static_cast<float>(sides);
                    const Vector3 out = u * std::cos(w) + v * std::sin(w);
                    vertex(at + out * (radius * std::sin(a)) + up * (height * std::cos(a)), unit(out * std::sin(a) + up * (std::cos(a) + 0.2f)),
                           mix(middle, rim, static_cast<float>(k) / static_cast<float>(rings)));
                }
            }
            for (unsigned int i = 0; i < s; ++i) triangle(top, top + 1u + i, top + 1u + (i + 1u) % s);
            for (unsigned int k = 1; k < static_cast<unsigned int>(rings); ++k) {
                const auto a = top + 1u + (k - 1u) * s, b = a + s;
                for (unsigned int i = 0; i < s; ++i) {
                    const auto j = (i + 1u) % s;
                    triangle(a + i, b + i, b + j);
                    triangle(a + i, b + j, a + j);
                }
            }
        }

        // A sliver: a needle, a fibre, a bristle.
        void needle(const Vector3& at, const Vector3& tip, const Vector3& facing, float width, const Rgb& low, const Rgb& high) {
            const Vector3 d = unit(tip - at), across = unit(cross(d, facing)) * (0.5f * width), n = cross(across, d);
            sheet({at - across, at + across, tip}, {unit(n), unit(n), unit(n)}, {low, low, high}, {{0u, 1u, 2u}});
        }

        // A flat round of n corners looking along `up`: a flower from afar.
        void round(const Vector3& at, const Vector3& up, float radius, int n, const Rgb& middle, const Rgb& rim) {
            const Vector3 u = beside(up), v = cross(up, u);
            std::vector<Vector3> p{at}, normals(static_cast<size_t>(n) + 1, up);
            std::vector<Rgb> c{middle};
            std::vector<std::array<unsigned int, 3>> tri;
            for (int i = 0; i < n; ++i) {
                const float w = 2.f * kPi * static_cast<float>(i) / static_cast<float>(n);
                p.push_back(at + (u * std::cos(w) + v * std::sin(w)) * radius);
                c.push_back(rim);
                tri.push_back({0u, static_cast<unsigned int>(i) + 1u, static_cast<unsigned int>((i + 1) % n) + 1u});
            }
            sheet(p, normals, c, tri);
        }

        // A blade comes to rest on the ground: its curl, no more than takes its tip there from a foot at y.
        static float resting(float y, float lean, float curl, float length) {
            const auto tip = [&] {
                float at = y;
                for (int k = 0; k < 6; ++k) at += std::cos(lean + curl * (static_cast<float>(k) + 0.5f) / 6.f) * length / 6.f;
                return at;
            };
            for (int k = 0; k < 12 && tip() < -0.01f; ++k) curl *= 0.88f;
            return curl;
        }

        // Blades from one foot, those at the rim leaning the most.
        struct Tuft {
            int blades;
            float radius, shortest, longest, width;
            float lean, curl;// at the rim; the upright ones in the middle have a third of it
            Rgb low, high, dry;
            float dryShare;
            float foot = 0.f;// above the ground
        };
        void tuft(const Tuft& f) {
            const float share = by(1.f, 0.6f, 0.28f, 0.17f), wider = by(1.f, 1.6f, 3.1f, 1.9f);
            for (int i = 0; i < f.blades; ++i) {
                math::Rng r = stream();
                const float out = std::sqrt((static_cast<float>(i) + 0.5f) / static_cast<float>(f.blades)), yaw = static_cast<float>(i) * kGolden + r.nextFloat(-0.6f, 0.6f);
                const float lean = f.lean * mix(0.3f, 1.f, out) * r.nextFloat(0.6f, 1.3f);
                float curl = f.curl * mix(0.35f, 1.f, out) * r.nextFloat(0.5f, 1.4f);
                const float length = r.nextFloat(f.shortest, f.longest), tone = r.nextFloat(0.78f, 1.22f), age = r.nextFloat(), twist = r.nextFloat(-0.5f, 0.5f);
                const Vector3 side = heading(yaw), dir = unit(side * std::sin(lean) + kUp * std::cos(lean));
                const Vector3 at = side * (f.radius * out) + kUp * (f.foot * (1.f - out * out) - 0.004f);
                curl = resting(at.y, lean, curl, length);
                for (const float t : {0.25f, 0.5f, 0.75f}) deposit(at + unit(dir - kUp * (0.4f * curl * t)) * (t * length), 0.22f * length * f.width);
                if (!kept(i, share)) continue;
                const bool dead = age < f.dryShare;
                const Rgb low = shade(dead ? mix(f.low, f.dry, 0.6f) : f.low, tone), high = shade(dead ? f.dry : mix(f.high, f.dry, 0.35f * r.nextFloat()), tone * by(1.f, 1.f, 1.f, 1.3f));
                const Vector3 facing = turned(unit(kUp * std::sin(lean) - side * std::cos(lean)), dir, twist);
                leaf(at, dir, facing, {length, f.width * wider, 0.30f, 0.62f, 0.32f, curl, low, high}, by(7, 4, 2, 1));
            }
        }

        // A leaf cut twice: a rib with pinnae in pairs, each one blade cut into lobes.
        struct Frond {
            float width;// across the widest pair
            int pairs, lobes;// lobes to a side of a pinna
            float from;// where along the rib the pinnae begin
            float pinna;// how broad the widest is
            float cut;
            Rgb low{}, high{}, rib{};
            float forward = 0.35f, droop = 0.25f;
            float ribRadius = 0.0016f;
            bool oblong = false;// the lobes, close up
            float belly = 0.f;  // where along it the blade is widest; 0: at its foot, a triangle
        };
        void frond(math::Rng& r, const Path& path, const Vector3& across, const Frond& f, float tone) {
            const float share = by(1.f, 1.f, 1.f, 0.36f), g = grown(share);
            const Rgb rib = shade(f.rib, tone);
            if (level < 3) stem(path, f.ribRadius * by(1.f, 1.1f, 1.5f, 1.f), 0.0005f, rib, rib, by(5, 3, 3, 3), by(8, 4, 2, 1));
            for (int j = 0; j < f.pairs; ++j) {
                const float s = (static_cast<float>(j) + 0.5f) / static_cast<float>(f.pairs), t = mix(f.from, 1.f, std::pow(s, 0.88f));
                const Vector3 d = path.along(t), n = cross(across, d);
                for (int side = 0; side < 2; ++side) {
                    const float sign = side ? 1.f : -1.f, jitter = r.nextFloat(-0.10f, 0.10f), lift = r.nextFloat(-0.12f, 0.12f), lit = tone * r.nextFloat(0.88f, 1.14f);
                    const float form = f.belly > 0.f ? std::pow(std::max(std::sin(kPi * std::pow(mix(0.05f, 1.f, s), std::log(0.5f) / std::log(f.belly))), 0.f), 0.80f)
                                                    : std::pow(1.f - s, 0.78f) * mix(0.86f, 1.f, smooth(0.f, 0.14f, s));
                    const float length = 0.5f * f.width * form * r.nextFloat(0.92f, 1.08f) + 0.02f * f.width;
                    const float reach = std::min(2.f * length / f.width, 1.f), broad = f.pinna * std::pow(reach, 0.6f);
                    const Vector3 at = path.at(t + 0.012f * sign), way = unit(across * sign + d * (f.forward + jitter) + n * (lift - 0.4f * f.droop));
                    deposit(at + way * (0.3f * length), 0.35f * length * broad);
                    deposit(at + way * (0.7f * length), 0.20f * length * broad);
                    if (!kept(2 * j + side, share)) continue;
                    const int lobes = level > 1 ? 0 : std::max(by(3, 2, 0, 0), static_cast<int>(std::lround(static_cast<float>(f.lobes) * by(1.f, 0.4f, 0.f, 0.f) * std::pow(reach, 0.7f))));
                    // From afar pointed lobes, then none: a blade of the same area.
                    const bool oblong = f.oblong && level == 0;
                    const float pointed = 0.5f * (1.12f + f.cut), full = f.oblong ? 0.72f + 0.28f * f.cut : pointed;
                    const float wide = broad * (oblong ? 1.f : (lobes ? full / pointed : full));
                    leaf(at, way, n, {length * std::min(g, 1.25f), wide * g, 0.30f, 0.90f, 0.14f, 1.5f * f.droop, shade(f.low, lit), shade(f.high, lit), shade(mix(f.low, f.rib, 0.5f), lit), lobes > 0, f.cut, oblong}, (oblong ? 3 : 2) * lobes + 1);
                }
            }
        }

        // A leaf cut like a hand, its lobes round the end of its stalk.
        void palm(const Vector3& at, const Vector3& dir, const Vector3& facing, float size, int lobes, float spread, const Blade& lobe) {
            if (level >= 2) {
                const float area = std::min(0.45f * static_cast<float>(lobes) * lobe.width, 0.38f * spread);
                round(at + dir * (0.12f * size), facing, size * std::sqrt(by(0.f, 0.f, 0.47f, 0.56f) * area), by(0, 0, 5, 4), mix(lobe.low, lobe.high, 0.5f), shade(lobe.high, 1.1f));
                return;
            }
            for (int i = 0; i < lobes; ++i) {
                const float a = spread * (static_cast<float>(i) / static_cast<float>(lobes - 1) - 0.5f), near = 1.f - 0.32f * std::pow(std::abs(2.f * a / spread), 1.5f);
                Blade b = lobe;
                b.length = size * near;
                b.width = lobe.width * size * near;
                leaf(at, turned(dir, facing, a), facing, b, by(b.toothed ? 7 : 4, 2, 1, 1));
            }
        }

        // A bilberry on the end of its stalk, looking along `way`: a ball, at its far end the round crown the flower left.
        void berry(const Vector3& at, const Vector3& way, float radius, const Rgb& skin, const Rgb& bloom, float spin) {
            struct Ring {
                float out, along, tilt;// the radius and the height of the ring; the normal's angle from -way
                float crown;           // 0 the skin, 1 the crown's floor
            };
            static const std::vector<Ring> close{{0.57f, -0.80f, 0.62f, 0.f}, {0.95f, -0.32f, 1.25f, 0.f}, {0.98f, 0.24f, 1.80f, 0.f}, {0.76f, 0.68f, 2.35f, 0.f}, {0.52f, 0.86f, 2.75f, 0.15f}, {0.43f, 0.77f, 3.14f, 0.9f}};
            static const std::vector<Ring> near{{0.88f, -0.42f, 1.10f, 0.f}, {0.88f, 0.42f, 2.04f, 0.f}};
            const auto& rings = level == 0 ? close : near;
            const auto sides = static_cast<unsigned int>(level == 0 ? 8 : 5);
            const Vector3 u = beside(way), v = cross(way, u);
            const Rgb floor = mix(skin, bloom, 0.45f);
            const auto foot = vertex(at - way * (0.96f * radius), way * -1.f, skin);
            for (size_t k = 0; k < rings.size(); ++k) {
                const Ring& ring = rings[k];
                for (unsigned int i = 0; i < sides; ++i) {
                    const float w = 2.f * kPi * static_cast<float>(i) / static_cast<float>(sides);
                    const Vector3 out = u * std::cos(w) + v * std::sin(w);
                    // The bloom is rubbed off in patches.
                    const float worn = level == 0 ? 0.5f + 0.5f * std::sin(2.f * w + spin) * std::cos(1.7f * static_cast<float>(k) + 2.3f * spin) : 0.6f;
                    vertex(at + out * (ring.out * radius) + way * (ring.along * radius), unit(out * std::sin(ring.tilt) - way * std::cos(ring.tilt)),
                           mix(mix(skin, bloom, worn), floor, ring.crown));
                }
            }
            const auto end = vertex(at + way * ((level == 0 ? 0.72f : 0.96f) * radius), way, floor);
            for (unsigned int i = 0; i < sides; ++i) {
                const auto j = (i + 1u) % sides, last = foot + 1u + static_cast<unsigned int>(rings.size() - 1) * sides;
                triangle(foot, foot + 1u + j, foot + 1u + i);
                triangle(end, last + i, last + j);
                for (unsigned int k = 0; k + 1 < rings.size(); ++k) {
                    const auto a = foot + 1u + k * sides, b = a + sides;
                    triangle(a + i, a + j, b + j);
                    triangle(a + i, b + j, b + i);
                }
            }
        }

        // ---- plants ----------------------------------------------------------------------------------------------

        void heather();
        void fireweed();
        void moss();
        void bracken();
        void nettle();
        void cowParsley();
        void meadowGrass();
        void grass();
        void hairGrass();
        void cottonGrass();
        void sedgeTussock();
        void buttercup();
        void daisy();
        void clover();
        void cranesbill();
        void bilberry();
        void woodFern();
        void woodSorrel();
        void featherMoss();
    };

    // Ling: a dome of wiry sprigs from one root, each braided in scale leaves, most ending in a spire of small bells.
    void Grower::heather() {
        heart_ = {0.f, 0.02f, 0.f};
        lean_ = by(0.30f, 0.38f, 0.45f, 0.45f);
        const Rgb bark{0.050f, 0.034f, 0.022f}, dark{0.030f, 0.046f, 0.014f}, green{0.085f, 0.125f, 0.034f}, rust{0.150f, 0.080f, 0.030f};
        const Rgb deep{0.300f, 0.048f, 0.200f}, pale{0.440f, 0.125f, 0.325f};
        constexpr int sprigs = 130;
        const float sprigShare = by(1.f, 0.75f, 0.40f, 0.12f), sprigGrown = grown(sprigShare);

        for (int i = 0; i < sprigs; ++i) {
            math::Rng r = stream();
            const float out = std::sqrt((static_cast<float>(i) + 0.5f) / static_cast<float>(sprigs));
            const float yaw = static_cast<float>(i) * kGolden + r.nextFloat(-0.35f, 0.35f);
            const float lean = 0.10f + 1.12f * out + r.nextFloat(-0.13f, 0.13f);
            const float length = mix(0.33f, 0.25f, out) * r.nextFloat(0.82f, 1.14f);
            const bool bloom = r.nextFloat() < 0.8f;
            const float tone = r.nextFloat(0.8f, 1.25f), blush = r.nextFloat(), old = r.nextFloat();
            const Vector3 side = heading(yaw);
            const Vector3 from = side * std::sin(1.15f * lean) + kUp * std::cos(1.15f * lean);
            const Vector3 to = side * std::sin(0.6f * lean) + kUp * std::cos(0.6f * lean);
            const Path path = bend(side * (0.05f * out), from, to, length);
            const bool drawn = kept(i, sprigShare);
            const Rgb leafLow = shade(dark, tone), leafHigh = mix(shade(green, tone), rust, old < 0.12f ? 0.7f : 0.f);
            const Rgb bellLow = shade(mix(deep, pale, 0.25f * blush), tone), bellHigh = shade(mix(deep, pale, 0.45f + 0.55f * blush), tone);
            for (const float t : {0.35f, 0.5f, 0.65f, 0.8f, 0.95f}) deposit(path.at(t), 0.0011f);
            if (!drawn) continue;

            if (level >= 2) {
                // The sprig from afar: its leafy length and its spire, one spindle each.
                const float wide = by(0.f, 0.f, 0.0084f, 0.0112f) * sprigGrown;
                const float split = bloom ? 0.60f : 0.80f;
                spindle(path.at(0.22f), path.at(split + 0.08f), wide, leafLow, leafHigh, 3, 0.6f);
                const Rgb spire = bloom ? shade(mix(mix(bellLow, bellHigh, 0.5f), leafLow, 0.12f), 1.12f) : leafHigh;
                spindle(path.at(split), path.at(1.f), 0.9f * wide, spire, spire, 3);
                continue;
            }

            stem(path, 0.0016f * sprigGrown, 0.0006f, bark, mix(bark, green, 0.5f), 3, by(5, 2, 1, 1));

            // Side shoots, braided in their scale leaves.
            constexpr int shoots = 22;
            const float shootShare = by(1.f, 0.5f, 1.f, 1.f), shootGrown = grown(shootShare) * sprigGrown;
            for (int k = 0; k < shoots; ++k) {
                const float t = mix(0.20f, bloom ? 0.66f : 0.97f, (static_cast<float>(k) + r.nextFloat()) / static_cast<float>(shoots));
                const float angle = static_cast<float>(k) * kGolden + r.nextFloat(-0.4f, 0.4f), size = r.nextFloat(0.011f, 0.024f);
                const float lit = r.nextFloat(0.75f, 1.3f);
                if (!kept(k, shootShare)) continue;
                const Vector3 d = path.along(t), at = path.at(t);
                const Vector3 way = unit(d * 0.95f + around(d, angle) * 0.75f + kUp * 0.25f);
                spindle(at, at + way * (size * std::sqrt(shootGrown)), 0.0019f * shootGrown, shade(leafLow, lit), shade(leafHigh, lit), by(4, 3, 3, 3), 0.45f);
            }
            if (!bloom) continue;

            // The bells, nodding round the spire, the youngest still in bud at its tip.
            constexpr int bells = 30;
            const float bellShare = by(1.f, 0.5f, 1.f, 1.f), bellGrown = grown(bellShare) * sprigGrown;
            for (int k = 0; k < bells; ++k) {
                const float f = (static_cast<float>(k) + 0.5f) / static_cast<float>(bells), t = mix(0.58f, 0.985f, f);
                const float angle = static_cast<float>(k) * kGolden + r.nextFloat(-0.3f, 0.3f), nod = r.nextFloat(-0.25f, 0.35f);
                const float size = 0.0064f * mix(1.12f, 0.62f, f * f) * r.nextFloat(0.85f, 1.15f), lit = r.nextFloat(0.8f, 1.2f);
                if (!kept(k, bellShare)) continue;
                const Vector3 d = path.along(t), round = around(d, angle);
                const Vector3 at = path.at(t) + round * 0.0022f, way = unit(round + d * 0.35f - kUp * nod);
                const Rgb low = shade(bellLow, lit), high = shade(mix(bellHigh, bellLow, 0.7f * f * f), lit);
                if (level == 1) {
                    spindle(at, at + way * (size * bellGrown), 0.38f * size * bellGrown, shade(low, 1.22f), shade(high, 1.22f), 3, 0.55f);
                    continue;
                }
                if (f > 0.86f) {
                    spindle(at, at + way * size, 0.32f * size, low, high, 3, 0.55f);
                    continue;
                }
                const Vector3 u = beside(way), v = cross(way, u);
                for (int lobe = 0; lobe < 3; ++lobe) {
                    const float w = 2.f * kPi * static_cast<float>(lobe) / 3.f + angle;
                    const Vector3 rim = u * std::cos(w) + v * std::sin(w);
                    leaf(at, unit(way + rim * 0.42f), unit(way * 0.42f - rim), {size, 0.78f * size, 0.62f, 1.f, 0.f, -0.5f, low, high}, 1);
                }
            }
        }
    }

    // Fireweed: a few tall stems in narrow leaves all the way up, and over them the spike, in pod below, in flower and in bud on top.
    void Grower::fireweed() {
        heart_ = {0.f, 0.3f, 0.f};
        lean_ = by(0.20f, 0.30f, 0.42f, 0.45f);
        upward_ = 0.75f;
        const Rgb foot{0.115f, 0.060f, 0.035f}, stalk{0.120f, 0.075f, 0.045f}, red{0.230f, 0.040f, 0.070f};
        const Rgb leafLow{0.045f, 0.085f, 0.022f}, leafHigh{0.070f, 0.125f, 0.034f}, rib{0.190f, 0.230f, 0.110f}, turnedLeaf{0.260f, 0.150f, 0.040f};
        const Rgb petalLow{0.420f, 0.055f, 0.270f}, petalHigh{0.560f, 0.110f, 0.400f}, bud{0.300f, 0.030f, 0.110f}, sepal{0.260f, 0.020f, 0.110f};

        math::Rng whole = stream();
        const int stems = whole.nextInt(3, 5);
        for (int s = 0; s < stems; ++s) {
            math::Rng r = stream();
            const float yaw = kGolden * static_cast<float>(s) + r.nextFloat(-0.5f, 0.5f), out = 0.13f * std::sqrt((static_cast<float>(s) + 0.3f) / static_cast<float>(stems));
            const float height = r.nextFloat(0.95f, 1.4f), lean = r.nextFloat(0.02f, 0.16f), way = r.nextFloat(0.f, 2.f * kPi);
            const float tone = r.nextFloat(0.85f, 1.15f);
            const Path path = bend(heading(yaw) * out, unit(heading(way) * (1.4f * lean) + kUp), unit(heading(way) * (0.3f * lean) + kUp), height, 10);
            const float spike = 0.70f;// where the leaves end
            if (level < 3) stem(path, by(0.0038f, 0.0040f, 0.0055f, 0.f), 0.0011f, foot, mix(stalk, red, 0.6f), by(5, 3, 3, 3), by(9, 4, 2, 1));

            const int leaves = static_cast<int>(58.f * height / 1.2f);
            const float leafShare = by(1.f, 0.62f, 0.26f, 0.10f), leafGrown = grown(leafShare);
            for (int k = 0; k < leaves; ++k) {
                const float f = (static_cast<float>(k) + 0.5f) / static_cast<float>(leaves), t = mix(0.06f, spike, f);
                const float angle = static_cast<float>(k) * kGolden + r.nextFloat(-0.25f, 0.25f);
                const float size = 0.135f * smooth(-0.15f, 0.35f, f) * mix(1.f, 0.55f, f * f) * r.nextFloat(0.82f, 1.15f);
                const float raise = mix(0.10f, 0.85f, f) + r.nextFloat(-0.2f, 0.2f), droop = r.nextFloat(0.35f, 0.95f), lit = tone * r.nextFloat(0.85f, 1.18f) * by(1.f, 0.95f, 1.24f, 1.12f);
                const bool old = r.nextFloat() < 0.35f * smooth(0.25f, 0.f, f);
                const Vector3 d = path.along(t), round = around(d, angle), at = path.at(t), dir = unit(round + d * raise);
                deposit(at + dir * (0.5f * size), 0.12f * size * size);
                if (!kept(k + 23 * s, leafShare)) continue;
                const float longer = std::pow(leafGrown, 0.55f), wider = leafGrown * leafGrown / longer;
                const Rgb low = shade(old ? turnedLeaf : leafLow, lit), high = shade(old ? turnedLeaf : leafHigh, lit);
                leaf(at, dir, unit(d - dir * d.dot(dir)), {size * longer, 0.155f * size * wider, 0.36f, 1.15f, 0.30f, droop, low, high, shade(rib, lit)}, by(6, 3, 1, 1));
            }

            // The spike opens from below: pods, then flowers, then buds.
            constexpr int places = 74;
            const float podsTo = r.nextFloat(0.10f, 0.32f), openTo = podsTo + r.nextFloat(0.34f, 0.42f);
            const float share = by(1.f, 0.55f, 0.20f, 0.075f), wide = grown(share);
            for (int k = 0; k < places; ++k) {
                const float f = (static_cast<float>(k) + 0.5f) / static_cast<float>(places), t = mix(spike, 0.997f, std::pow(f, 0.85f));
                const float angle = static_cast<float>(k) * kGolden + r.nextFloat(-0.2f, 0.2f), lit = r.nextFloat(0.85f, 1.15f), spread = r.nextFloat(-0.15f, 0.15f);
                const float held = r.nextFloat(-0.45f, 0.45f), reach = r.nextFloat(0.8f, 1.35f);
                const Vector3 d = path.along(t), round = around(d, angle), at = path.at(t);
                deposit(at + round * 0.015f, 0.00035f);
                if (!kept(k + 31 * s, share)) continue;
                if (f < podsTo) {
                    const Vector3 way = unit(round * 0.7f + d * (0.85f + spread));
                    const float size = 0.058f * mix(1.f, 0.8f, f / podsTo);
                    spindle(at, at + way * size, 0.0014f * (level < 2 ? wide : 1.6f * wide), shade(red, lit), shade(mix(red, leafHigh, 0.4f), lit), 3);
                } else if (f < openTo) {
                    const float ripe = (f - podsTo) / (openTo - podsTo);
                    const Vector3 way = unit(round + d * (0.10f + 1.6f * spread) + around(d, angle + 1.57f) * (0.6f * held)), face = at + way * (0.022f * reach * mix(1.25f, 0.70f, ripe));
                    const float size = 0.0142f * mix(1.10f, 0.78f, ripe) * (level < 2 ? 1.f : wide * 0.72f) * (level == 1 ? std::sqrt(wide) : 1.f);
                    bloom(face + way * 0.006f, unit(way * 0.6f + kUp));
                    const Rgb low = shade(petalLow, lit), high = shade(petalHigh, lit);
                    if (level == 0) stem(bend(at, unit(way + d * 0.3f), way, 0.022f * reach * mix(1.25f, 0.70f, ripe), 2), 0.0009f, 0.0009f, red, red, 3, 1);
                    const Vector3 u = beside(way), v = cross(way, u);
                    if (level >= 2) {
                        spindle(at, at + way * (1.9f * size), 1.05f * size, low, high, 4, 0.75f);
                        continue;
                    }
                    for (int p = 0; p < 4; ++p) {
                        const float w = 0.5f * kPi * (static_cast<float>(p) + 0.5f) + 0.12f * (p % 2 ? 1.f : -1.f) + held;
                        const Vector3 rim = u * std::cos(w) + v * std::sin(w);
                        leaf(face, unit(rim + way * 0.32f), unit(way - rim * 0.32f), {size, 0.86f * size, 0.64f, 0.66f, 0.12f, 0.35f + 0.5f * held, low, high}, by(4, 1, 1, 1));
                        if (level > 0) continue;
                        const Vector3 gap = u * std::cos(w + 0.25f * kPi) + v * std::sin(w + 0.25f * kPi);
                        leaf(face, unit(gap + way * 0.15f), way, {0.95f * size, 0.17f * size, 0.45f, 1.f, 0.f, 0.2f, sepal, sepal}, 1);
                        spindle(face, face + unit(way + rim * 0.35f) * (0.62f * size), 0.0006f, {0.62f, 0.42f, 0.55f}, {0.30f, 0.16f, 0.12f}, 3, 0.9f);
                    }
                    if (level == 0) spindle(face, face + unit(way - d * 0.4f) * (0.85f * size), 0.0008f, {0.70f, 0.62f, 0.66f}, {0.80f, 0.74f, 0.76f}, 3, 0.9f);
                } else {
                    const float young = (f - openTo) / (1.f - openTo);
                    const Vector3 way = unit(round * mix(1.f, 0.5f, young) + d * mix(-0.35f, 1.1f, young));
                    const float size = 0.0175f * mix(1.f, 0.35f, young) * (level < 2 ? 1.f : 0.8f * wide);
                    spindle(at, at + way * size, 0.20f * size * (level == 1 ? wide : 1.f), shade(red, lit), shade(bud, lit), by(4, 3, 3, 3), 0.62f);
                }
            }
        }
    }

    // Oxeye daisy: white rays round a yellow disc on tall stalks, over a rosette of toothed spoon leaves.
    void Grower::daisy() {
        heart_ = {0.f, 0.02f, 0.f};
        lean_ = by(0.20f, 0.30f, 0.40f, 0.45f);
        upward_ = 0.7f;
        const Rgb leafLow{0.036f, 0.070f, 0.018f}, leafHigh{0.075f, 0.130f, 0.032f}, stalkLow{0.060f, 0.090f, 0.028f}, stalkHigh{0.085f, 0.130f, 0.045f};
        const Rgb white{0.80f, 0.80f, 0.76f}, creased{0.62f, 0.64f, 0.56f}, yellow{0.72f, 0.42f, 0.015f}, amber{0.52f, 0.24f, 0.008f};

        constexpr int leaves = 26;
        const float leafShare = by(1.f, 0.8f, 0.4f, 0.2f), leafGrown = grown(leafShare);
        math::Rng ground = stream();
        for (int k = 0; k < leaves; ++k) {
            const float yaw = static_cast<float>(k) * kGolden + ground.nextFloat(-0.3f, 0.3f), f = static_cast<float>(k) / static_cast<float>(leaves);
            const float size = ground.nextFloat(0.055f, 0.095f) * mix(1.1f, 0.8f, f), raise = mix(0.25f, 1.3f, f) + ground.nextFloat(-0.15f, 0.15f), lit = ground.nextFloat(0.8f, 1.2f);
            const Vector3 dir = unit(heading(yaw) + kUp * raise), at = heading(yaw) * 0.012f;
            deposit(at + dir * (0.6f * size), 0.16f * size * size);
            if (!kept(k, leafShare)) continue;
            leaf(at, dir, unit(kUp - dir * dir.y), {size * std::sqrt(leafGrown), 0.20f * size * leafGrown, 0.74f, 1.15f, 0.28f, 1.0f, shade(leafLow, lit), shade(leafHigh, lit), Rgb{-1.f, 0.f, 0.f}, true}, by(13, 3, 1, 1));
        }

        math::Rng whole = stream();
        const int heads = whole.nextInt(4, 7);
        for (int s = 0; s < heads; ++s) {
            math::Rng r = stream();
            const float yaw = kGolden * static_cast<float>(s) + r.nextFloat(-0.5f, 0.5f), lean = r.nextFloat(0.08f, 0.38f), height = r.nextFloat(0.26f, 0.47f);
            const float tilt = r.nextFloat(0.05f, 0.55f), way = yaw + r.nextFloat(-1.f, 1.f), radius = r.nextFloat(0.0195f, 0.0245f), age = r.nextFloat();
            const Path path = bend(heading(yaw) * 0.015f, unit(heading(yaw) * (1.6f * lean) + kUp), unit(heading(yaw) * (0.2f * lean) + kUp), height, 8);
            stem(path, by(0.0014f, 0.0016f, 0.0024f, 0.0035f), by(0.0011f, 0.0013f, 0.0020f, 0.0030f), stalkLow, stalkHigh, by(5, 3, 3, 3), by(7, 3, 1, 1));
            const Vector3 up = unit(kUp + heading(way) * tilt), u = beside(up), v = cross(up, u), at = path.at(1.f);
            bloom(at + up * 0.0042f, up);

            // A few narrow leaves up the stalk.
            for (int k = 0; k < 6; ++k) {
                const float t = 0.12f + 0.11f * static_cast<float>(k), angle = static_cast<float>(k) * kGolden, size = 0.045f * (1.f - 0.10f * static_cast<float>(k)) * r.nextFloat(0.8f, 1.2f);
                deposit(path.at(t), 0.0002f);
                if (level > 1) continue;
                const Vector3 d = path.along(t), dir = unit(around(d, angle) + d * 0.9f);
                leaf(path.at(t), dir, unit(d - dir * d.dot(dir)), {size, 0.16f * size, 0.6f, 1.f, 0.25f, 0.7f, leafLow, leafHigh, Rgb{-1.f, 0.f, 0.f}, true}, by(7, 1, 1, 1));
            }

            if (level >= 2) {
                // The head from afar: its white round and its yellow middle.
                round(at, up, 1.06f * radius, by(0, 0, 7, 4), mix(white, yellow, 0.25f), white);
                if (level == 2) spindle(at - up * 0.001f, at + up * 0.006f, 0.42f * radius, amber, yellow, 4, 0.3f);
                continue;
            }
            const int rays = by(21, 13, 0, 0);
            for (int i = 0; i < rays; ++i) {
                const float w = 2.f * kPi * (static_cast<float>(i) + r.nextFloat(-0.18f, 0.18f)) / static_cast<float>(rays);
                const float fall = mix(-0.16f, 0.30f, age) + r.nextFloat(-0.08f, 0.10f), size = radius * r.nextFloat(0.90f, 1.05f);
                const Vector3 rim = u * std::cos(w) + v * std::sin(w), dir = unit(rim - up * fall);
                leaf(at + rim * (0.30f * radius), dir, unit(up + rim * fall), {0.80f * size, by(0.235f, 0.36f, 0.f, 0.f) * size, 0.62f, 0.55f, -0.10f, 0.30f, creased, white}, by(4, 2, 1, 1));
            }
            dome(at - up * 0.0008f, up, 0.40f * radius, 0.0042f, mix(yellow, amber, 0.35f), yellow, by(14, 7, 4, 4), by(4, 2, 1, 1));
            if (level == 0) {
                // The disc's florets, and the green cup under it.
                for (int i = 0; i < 90; ++i) {
                    const float f = std::sqrt((static_cast<float>(i) + 0.5f) / 90.f), w = static_cast<float>(i) * kGolden;
                    const Vector3 out = u * std::cos(w) + v * std::sin(w);
                    const Vector3 foot = at + out * (0.385f * radius * f) + up * (0.0036f * std::sqrt(std::max(1.f - f * f, 0.f)) - 0.0006f);
                    spindle(foot, foot + unit(up + out * (0.7f * f)) * 0.0017f, 0.00055f, amber, mix(yellow, Rgb{0.85f, 0.60f, 0.05f}, f), 3, 0.7f);
                }
            }
            spindle(at + up * 0.001f, at - up * 0.0085f, 0.36f * radius, stalkHigh, stalkLow, by(9, 4, 4, 4), 0.25f);
        }
    }

    // A moss cushion: a few soft pillows grown together, their whole surface a pile of small pointed tips, dark between them
    // and light at the ends, and here and there the thin red stalks that carry its spores.
    void Grower::moss() {
        heart_ = {0.f, -0.12f, 0.f};
        lean_ = 0.45f;
        upward_ = 0.35f;
        occlusion_ = 0.4f;
        const Rgb deep{0.016f, 0.026f, 0.005f}, green{0.078f, 0.122f, 0.017f}, gold{0.165f, 0.195f, 0.030f}, brown{0.085f, 0.060f, 0.022f}, red{0.150f, 0.045f, 0.020f}, capsule{0.170f, 0.105f, 0.030f};

        struct Pillow {
            float x, z, radius, height, tint;
        };
        math::Rng whole = stream();
        std::array<Pillow, 11> pillows{};
        for (int i = 0; i < static_cast<int>(pillows.size()); ++i) {
            const float out = i == 0 ? 0.f : 0.118f * std::sqrt((static_cast<float>(i) + 0.6f) / static_cast<float>(pillows.size()));
            const float yaw = static_cast<float>(i) * kGolden + whole.nextFloat(-0.35f, 0.35f), radius = whole.nextFloat(0.046f, 0.068f) * (i == 0 ? 1.3f : 1.f);
            const float height = radius * whole.nextFloat(0.55f, 0.85f) * mix(1.f, 0.72f, out / 0.118f), tint = whole.nextFloat();
            pillows[i] = {out * std::cos(yaw), out * std::sin(yaw), radius, height, tint};
        }
        constexpr float reach = 0.185f;
        // The highest of the pillows, rounded a little where two meet; and its tint. Below the ground outside them all.
        const auto surface = [&](float x, float z) {
            float sum = 0.f, tint = 0.f;
            for (const Pillow& p : pillows) {
                const float d = ((x - p.x) * (x - p.x) + (z - p.z) * (z - p.z)) / (p.radius * p.radius);
                const float h = d < 1.f ? p.height * std::sqrt(1.f - d) : std::max(-0.02f * (d - 1.f), -0.015f);
                const float w = std::exp(h / 0.0035f);
                sum += w;
                tint += w * p.tint;
            }
            return std::array<float, 2>{0.0035f * std::log(sum), tint / sum};
        };
        const auto height = [&](float x, float z) { return surface(x, z)[0]; };
        const auto slope = [&](float x, float z) {
            constexpr float e = 0.003f;
            return unit({height(x - e, z) - height(x + e, z), 2.f * e, height(x, z - e) - height(x, z + e)});
        };
        // How open a place is: low in the creases between the pillows.
        const auto open = [&](float x, float z) {
            constexpr float e = 0.012f;
            const float round = 0.25f * (height(x - e, z) + height(x + e, z) + height(x, z - e) + height(x, z + e)) - height(x, z);
            return mix(0.32f, 1.f, smooth(0.0045f, -0.0015f, round));
        };
        const auto colour = [&](float tint, float hue) { return mix(mix(green, gold, std::clamp(0.75f * tint + 0.35f * hue - 0.05f, 0.f, 1.f)), brown, hue * tint > 0.80f ? 0.7f : 0.f); };

        // The body: under the pile close up, and with the pile's own colour in its place from afar.
        const bool piled = level < 2;
        const int sides = by(34, 20, 14, 9), rings = by(13, 7, 6, 4);
        const auto skin = [&](float x, float z, bool rim, float rough) {
            const auto [h, tint] = surface(x, z);
            const Vector3 up = slope(x, z);
            const Rgb c = piled ? deep : shade(colour(tint, 0.45f), by(0.f, 0.f, 0.52f, 0.65f) * open(x, z) * (1.f + by(0.f, 0.f, 0.2f, 0.45f) * rough));
            const Vector3 lit = piled ? up : unit(up + Vector3{0.15f * rough, 0.f, -0.15f * rough});
            return vertex({x, rim || h < 0.f ? std::min(h, 0.f) - 0.008f : h + by(0.f, 0.f, 0.0025f, 0.0055f) + (piled ? 0.f : 0.0015f * rough), z}, lit, shade(c, rim ? 0.6f : 1.f));
        };
        math::Rng coarse = stream();
        const auto middle = skin(0.f, 0.f, false, 0.f);
        for (int k = 1; k <= rings; ++k) {
            const float r = reach * static_cast<float>(k) / static_cast<float>(rings);
            for (int i = 0; i < sides; ++i) {
                const float a = 2.f * kPi * (static_cast<float>(i) + 0.5f * static_cast<float>(k % 2)) / static_cast<float>(sides);
                skin(r * std::cos(a), r * std::sin(a), k == rings, coarse.nextFloat(-1.f, 1.f));
            }
        }
        const auto n = static_cast<unsigned int>(sides);
        for (unsigned int i = 0; i < n; ++i) triangle(middle, middle + 1u + (i + 1u) % n, middle + 1u + i);
        for (unsigned int k = 1; k < static_cast<unsigned int>(rings); ++k) {
            const auto a = middle + 1u + (k - 1u) * n, b = a + n, odd = k % 2u;// a ring is turned half a side from the next
            for (unsigned int i = 0; i < n; ++i) {
                const auto j = (i + 1u) % n;
                if (odd) {
                    triangle(a + i, b + j, b + i);
                    triangle(a + i, a + j, b + j);
                } else {
                    triangle(a + i, a + j, b + i);
                    triangle(a + j, b + j, b + i);
                }
            }
        }
        for (int i = 0; i < 60; ++i) {
            const float out = reach * std::sqrt((static_cast<float>(i) + 0.5f) / 60.f), a = static_cast<float>(i) * kGolden, x = out * std::cos(a), z = out * std::sin(a);
            deposit({x, std::max(height(x, z), 0.f), z}, 0.0006f);
        }

        // The pile: tips a few millimetres apart all over the pillows, steep sides and all, each leaning its own way.
        const float spacing = by(0.0041f, 0.0060f, 0.0165f, 1.f), g = spacing / 0.0041f, across = 0.0029f * g;
        for (const Pillow& p : pillows) {
            math::Rng r = stream();
            const int tips = level < 3 ? static_cast<int>(kPi * p.radius * (p.radius + p.height) / (spacing * spacing)) : 0;
            for (int i = 0; i < tips; ++i) {
                const float c = 1.f - (static_cast<float>(i) + 0.5f) / static_cast<float>(tips), out = p.radius * std::sqrt(1.f - c * c), yaw = static_cast<float>(i) * kGolden;
                const float jx = r.nextFloat(-0.4f, 0.4f) * spacing, jz = r.nextFloat(-0.4f, 0.4f) * spacing, way = r.nextFloat(0.f, 2.f * kPi), tilt = r.nextFloat(0.f, 0.55f), size = r.nextFloat(0.0060f, 0.0100f), hue = r.nextFloat(), tone = r.nextFloat(0.75f, 1.25f);
                const float x = p.x + out * std::cos(yaw) + jx, z = p.z + out * std::sin(yaw) + jz;
                const auto [h, tint] = surface(x, z);
                if (h > p.height * c + 0.004f) continue;// inside another pillow
                const Vector3 up = slope(x, z), foot{x, std::min(h, p.height * c + 0.001f) - 0.0015f, z}, d = unit(up + heading(way) * tilt + kUp * 0.15f), u = beside(d), v = cross(d, u);
                const float light = open(x, z) * tone;
                const Rgb end = shade(colour(tint, hue), light), low = mix(deep, end, by(0.22f, 0.42f, 0.55f, 0.f));
                const auto top = vertex(foot + d * (size * std::pow(g, 0.45f)), unit(d + up), end);
                for (int q = 0; q < 3; ++q) {
                    const float w = way + 2.f * kPi * static_cast<float>(q) / 3.f;
                    const Vector3 rim = u * std::cos(w) + v * std::sin(w);
                    vertex(foot + rim * across, unit(rim * 0.55f + up), low);
                }
                for (unsigned int q = 0; q < 3u; ++q) triangle(top, top + 1u + q, top + 1u + (q + 1u) % 3u);
                if (level > 0) continue;
                // Two leaves stand out from it.
                for (int q = 0; q < 2; ++q) {
                    const float w = way + 1.f + kPi * static_cast<float>(q);
                    const Vector3 rim = u * std::cos(w) + v * std::sin(w), at = foot + d * (0.45f * size), side = cross(d, rim) * 0.0009f, lit = unit(up + rim * 0.4f);
                    const auto base = vertex(at - side, lit, mix(low, end, 0.6f));
                    vertex(at + side, lit, mix(low, end, 0.6f));
                    vertex(at + unit(rim + d * 0.75f) * (0.55f * size), lit, shade(end, 1.15f));
                    const Vector3 face = cross(position_[base + 1u] - position_[base], position_[base + 2u] - position_[base]);
                    if (face.dot(d) > 0.f) triangle(base, base + 1u, base + 2u);
                    else triangle(base, base + 2u, base + 1u);
                }
            }
        }

        // The spore stalks, on two of the pillows.
        math::Rng spores = stream();
        for (int i = 0; i < 22; ++i) {
            const Pillow& p = pillows[i % 3 == 0 ? 4 : 1];
            const float a = spores.nextFloat(0.f, 2.f * kPi), out = p.radius * 0.8f * std::sqrt(spores.nextFloat()), size = spores.nextFloat(0.016f, 0.029f), lean = spores.nextFloat(0.f, 0.35f), way = spores.nextFloat(0.f, 2.f * kPi);
            if (level > 1 || (level == 1 && i % 2)) continue;
            const float x = p.x + out * std::cos(a), z = p.z + out * std::sin(a);
            const Path path = bend({x, height(x, z), z}, unit(slope(x, z) + kUp), unit(kUp + heading(way) * lean), size, 4);
            stem(path, by(0.00032f, 0.0005f, 0.f, 0.f), by(0.00028f, 0.0004f, 0.f, 0.f), red, mix(red, capsule, 0.5f), 3, by(3, 1, 1, 1));
            const Vector3 nod = unit(path.along(1.f) + heading(way) * 0.9f);
            spindle(path.at(1.f), path.at(1.f) + nod * 0.0042f, by(0.0009f, 0.0011f, 0.f, 0.f), capsule, red, by(5, 3, 3, 3), 0.5f);
        }
    }

    // Bracken: single fronds on bare stalks, the blade a triangle that arches out and over; now and then one has turned.
    void Grower::bracken() {
        heart_ = {0.f, 0.25f, 0.f};
        lean_ = by(0.22f, 0.32f, 0.42f, 0.45f);
        upward_ = 0.7f;
        const Rgb low{0.050f, 0.095f, 0.020f}, high{0.095f, 0.165f, 0.034f}, turnedLow{0.180f, 0.105f, 0.030f}, turnedHigh{0.290f, 0.170f, 0.050f};
        const Rgb stalk{0.110f, 0.120f, 0.040f}, foot{0.050f, 0.030f, 0.016f};
        math::Rng whole = stream();
        const int fronds = whole.nextInt(4, 6);
        for (int i = 0; i < fronds; ++i) {
            math::Rng r = stream();
            const float yaw = 2.f * kPi * static_cast<float>(i) / static_cast<float>(fronds) + r.nextFloat(-0.5f, 0.5f), bare = r.nextFloat(0.28f, 0.52f), length = r.nextFloat(0.52f, 0.80f);
            const float tone = r.nextFloat(0.85f, 1.15f), old = r.nextFloat(), lean = r.nextFloat(0.08f, 0.35f), over = r.nextFloat(1.25f, 1.75f), roll = r.nextFloat(-0.25f, 0.25f);
            const bool turnedFrond = old < 0.07f;
            const Vector3 side = heading(yaw), start = unit(side * lean + kUp), knee = unit(side * (lean + 0.25f) + kUp);
            const Path stipe = bend(side * r.nextFloat(0.01f, 0.10f), start, knee, bare, 5);
            const Path blade = bend(stipe.at(1.f), unit(side * (lean + 0.45f) + kUp), unit(side * std::sin(over) + kUp * std::cos(over)), length, 12);
            const Rgb rib = turnedFrond ? turnedLow : stalk;
            stem(stipe, by(0.0036f, 0.0038f, 0.0050f, 0.0075f), by(0.0026f, 0.0028f, 0.0040f, 0.0060f), foot, rib, by(6, 3, 3, 3), by(5, 2, 1, 1));
            const Vector3 across = turned(unit(cross(side, kUp)) * -1.f, side, roll);
            const Frond f{0.92f * length, 12, 14, 0.02f, 0.064f, 0.22f, turnedFrond ? turnedLow : low, turnedFrond ? turnedHigh : high, rib, 0.35f, 0.34f, 0.0026f, true};
            frond(r, blade, across * -1.f, f, tone);
        }
    }

    // Stinging nettle: square stems, the leaves in crossed pairs, heart-shaped and sharply toothed, tassels in the upper joints.
    void Grower::nettle() {
        heart_ = {0.f, 0.25f, 0.f};
        lean_ = by(0.18f, 0.28f, 0.40f, 0.45f);
        upward_ = 0.75f;
        const Rgb stalk{0.075f, 0.095f, 0.032f}, red{0.110f, 0.050f, 0.035f}, low{0.022f, 0.052f, 0.012f}, high{0.045f, 0.092f, 0.020f}, rib{0.090f, 0.140f, 0.045f}, tassel{0.170f, 0.200f, 0.095f};
        math::Rng whole = stream();
        const int stems = whole.nextInt(5, 7);
        for (int s = 0; s < stems; ++s) {
            math::Rng r = stream();
            const float yaw = kGolden * static_cast<float>(s) + r.nextFloat(-0.5f, 0.5f), out = 0.17f * std::sqrt((static_cast<float>(s) + 0.3f) / static_cast<float>(stems));
            const float height = r.nextFloat(0.66f, 1.04f), lean = r.nextFloat(0.02f, 0.20f), tone = r.nextFloat(0.85f, 1.15f), first = r.nextFloat(0.f, kPi);
            const Path path = bend(heading(yaw) * out, unit(heading(yaw) * (1.6f * lean) + kUp), unit(heading(yaw) * (0.2f * lean) + kUp), height, 8);
            stem(path, by(0.0032f, 0.0034f, 0.0045f, 0.0065f), by(0.0014f, 0.0016f, 0.0025f, 0.004f), mix(stalk, red, 0.6f), stalk, by(4, 3, 3, 3), by(7, 3, 1, 1));
            constexpr int joints = 13;
            const float share = by(1.f, 1.f, 0.62f, 0.24f), g = grown(share);
            for (int k = 0; k < joints; ++k) {
                const float f = (static_cast<float>(k) + 0.5f) / static_cast<float>(joints), t = mix(0.10f, 0.99f, std::pow(f, 0.86f));
                const Vector3 d = path.along(t), at = path.at(t);
                for (int side = 0; side < 2; ++side) {
                    const float angle = first + kPi * static_cast<float>(side) + 0.5f * kPi * static_cast<float>(k) + r.nextFloat(-0.2f, 0.2f);
                    const float size = 0.100f * smooth(-0.30f, 0.30f, f) * mix(1.f, 0.24f, smooth(0.55f, 1.f, f)) * r.nextFloat(0.85f, 1.12f);
                    const float raise = mix(0.15f, 1.1f, f * f) + r.nextFloat(-0.15f, 0.15f), droop = r.nextFloat(0.55f, 1.05f), lit = tone * r.nextFloat(0.86f, 1.16f) * by(1.f, 0.96f, 1.38f, 1.34f), limp = r.nextFloat(-0.2f, 0.2f);
                    const Vector3 round = around(d, angle), way = unit(round + d * raise), foot = at + way * (0.24f * size);
                    deposit(foot + way * (0.4f * size), 0.34f * size * size);
                    if (level < 2) {
                        if (level == 0) stem(bend(at, way, way, 0.25f * size, 1), 0.0010f, 0.0009f, stalk, stalk, 3, 1);
                    }
                    if (kept(2 * k + side, share)) {
                        const Vector3 face = turned(unit(d - way * d.dot(way)), way, limp);
                        leaf(foot, way, face, {size * std::sqrt(g), 0.60f * size * g, 0.27f, 0.78f, 0.24f, droop, shade(low, lit), shade(high, lit), shade(rib, lit), level == 0}, by(13, 4, 1, 1));
                    }
                    if (f > 0.42f && f < 0.93f) {
                        // Two thin tassels hang from each leaf's joint.
                        for (int q = 0; q < 2; ++q) {
                            const float w = r.nextFloat(-0.7f, 0.7f), hang = r.nextFloat(0.022f, 0.042f);
                            if (level > 1) continue;
                            const Vector3 to = unit(turned(round, d, w) * 0.8f - kUp * 0.55f);
                            const int beads = by(9, 1, 0, 0);
                            if (level == 1) spindle(at, at + to * hang, 0.0022f, tassel, tassel, 3);
                            for (int b = 0; level == 0 && b < beads; ++b) {
                                const Vector3 bead = at + to * (hang * (static_cast<float>(b) + 0.6f) / static_cast<float>(beads)) + around(to, static_cast<float>(b) * kGolden) * 0.0010f;
                                spindle(bead, bead + unit(to + around(to, static_cast<float>(b) * kGolden)) * 0.0042f, 0.0013f, shade(tassel, 0.8f), tassel, 3, 0.6f);
                            }
                        }
                    }
                }
            }
        }
    }

    // Cow parsley: branched stalks under flat white umbels of umbels, over leaves cut as fine as a fern's.
    void Grower::cowParsley() {
        heart_ = {0.f, 0.15f, 0.f};
        lean_ = by(0.22f, 0.32f, 0.42f, 0.45f);
        upward_ = 0.7f;
        const Rgb stalk{0.080f, 0.120f, 0.040f}, red{0.120f, 0.070f, 0.050f}, low{0.040f, 0.085f, 0.020f}, high{0.080f, 0.145f, 0.036f}, white{0.76f, 0.77f, 0.70f}, cream{0.58f, 0.62f, 0.42f};

        const auto lace = [&](math::Rng& r, const Vector3& at, const Vector3& way, float length) {
            const Vector3 flat = unit(Vector3{way.x, 0.f, way.z} + Vector3{1e-4f, 0.f, 0.f});
            const float tone = r.nextFloat(0.85f, 1.15f);
            const Frond f{0.78f * length, 8, 6, 0.36f, 0.200f * length, 0.24f, low, high, stalk, 0.50f, 0.22f, 0.0014f};
            frond(r, bend(at, way, unit(flat - kUp * 0.10f), length, 9), unit(cross(flat, kUp)), f, tone);
        };
        math::Rng ground = stream();
        for (int i = 0; i < 6; ++i) {
            const float yaw = kGolden * static_cast<float>(i) + ground.nextFloat(-0.4f, 0.4f), length = ground.nextFloat(0.26f, 0.38f), raise = ground.nextFloat(0.7f, 1.7f);
            lace(ground, heading(yaw) * 0.015f, unit(heading(yaw) + kUp * raise), length);
        }

        // One flat head: its rays, and on each a small umbel of its own.
        const auto umbel = [&](math::Rng& r, const Vector3& at, const Vector3& up, float size) {
            constexpr int rays = 11, flowers = 9;
            const float rayShare = by(1.f, 1.f, 0.6f, 1.f);
            const Vector3 u = beside(up), v = cross(up, u);
            bloom(at + up * (0.82f * size), up);
            if (level == 3) round(at + up * (0.72f * size), up, 0.72f * size, 4, shade(white, 0.92f), shade(white, 0.86f));
            for (int i = 0; i < rays; ++i) {
                const float out = std::sqrt((static_cast<float>(i) + 0.4f) / static_cast<float>(rays)), w = static_cast<float>(i) * kGolden + r.nextFloat(-0.2f, 0.2f), bump = r.nextFloat(-0.05f, 0.05f), spin = r.nextFloat(0.f, 2.f * kPi);
                const Vector3 rim = u * std::cos(w) + v * std::sin(w), head = at + rim * (0.80f * size * out) + up * (size * (0.80f - 0.16f * out * out + bump)), face = unit(up + rim * (0.42f * out));
                if (level == 0) stem(bend(at, unit(head - at), unit(head - at), (head - at).length(), 1), 0.0006f, 0.0005f, stalk, stalk, 3, 1);
                if (level == 2 && kept(i, rayShare)) round(head, face, 0.205f * size * grown(rayShare), 4, white, shade(white, 0.88f));
                const Vector3 a = beside(face), b = cross(face, a);
                const float share = by(1.f, 0.45f, 1.f, 1.f), g = grown(share);
                for (int k = 0; k < flowers; ++k) {
                    const float o = std::sqrt((static_cast<float>(k) + 0.3f) / static_cast<float>(flowers)), q = static_cast<float>(k) * kGolden + spin, large = r.nextFloat(0.85f, 1.15f) * mix(0.85f, 1.15f, o);
                    if (level > 1 || !kept(k, share)) continue;
                    const Vector3 e = a * std::cos(q) + b * std::sin(q), c = head + e * (0.165f * size * o) - face * (0.03f * size * o * o), n = unit(face + e * (0.35f * o));
                    const float petal = 0.050f * size * large * g;
                    if (level == 1) {
                        round(c, n, 1.05f * petal, 4, mix(white, cream, 0.35f), white);
                        continue;
                    }
                    if (level == 0 && o > 0.5f) needle(head - face * (0.13f * size), c, e, 0.0006f, stalk, stalk);
                    const Vector3 x = beside(n), y = cross(n, x);
                    for (int p = 0; p < 5; ++p) {
                        const float z = 0.4f * kPi * static_cast<float>(p) + q;
                        leaf(c, unit(x * std::cos(z) + y * std::sin(z) + n * 0.12f), n, {1.12f * petal, 0.92f * petal, 0.64f, 1.f, 0.f, 0.2f, mix(cream, white, 0.4f), white}, 1);
                    }
                }
            }
        };

        math::Rng whole = stream();
        const int stems = whole.nextInt(3, 4);
        for (int s = 0; s < stems; ++s) {
            math::Rng r = stream();
            const float yaw = kGolden * static_cast<float>(s) + r.nextFloat(-0.5f, 0.5f), height = r.nextFloat(0.72f, 1.02f), lean = r.nextFloat(0.03f, 0.22f);
            const Path path = bend(heading(yaw) * (0.05f * std::sqrt(static_cast<float>(s) / static_cast<float>(stems))), unit(heading(yaw) * (1.5f * lean) + kUp), unit(heading(yaw) * (0.3f * lean) + kUp), height, 10);
            stem(path, by(0.0042f, 0.0042f, 0.0052f, 0.0070f), by(0.0018f, 0.0020f, 0.0030f, 0.0045f), mix(stalk, red, 0.5f), stalk, by(6, 3, 3, 3), by(8, 4, 2, 1));
            umbel(r, path.at(1.f), unit(path.along(1.f) + kUp), r.nextFloat(0.046f, 0.058f));
            for (int k = 0; k < 4; ++k) {
                const float t = 0.44f + 0.13f * static_cast<float>(k), angle = static_cast<float>(k) * kGolden + r.nextFloat(-0.4f, 0.4f), length = height * mix(0.36f, 0.17f, static_cast<float>(k) / 3.f) * r.nextFloat(0.85f, 1.1f);
                const Vector3 d = path.along(t), away = around(d, angle);
                const Path branch = bend(path.at(t), unit(away * 0.8f + d), unit(away * 0.12f + kUp), length, 5);
                stem(branch, by(0.0022f, 0.0022f, 0.0030f, 0.0045f), by(0.0012f, 0.0014f, 0.0024f, 0.0035f), stalk, stalk, by(5, 3, 3, 3), by(4, 2, 1, 1));
                umbel(r, branch.at(1.f), unit(branch.along(1.f) + kUp), r.nextFloat(0.034f, 0.047f));
                if (k < 2) lace(r, path.at(t), unit(away + d * 0.35f), 0.15f - 0.03f * static_cast<float>(k));
            }
        }
    }

    // Plain grass: a patch of turf without ears, shoot by shoot, in each the young blades upright and the older ones arching over
    // round them, and between the shoots last year's, lying pale on the ground.
    void Grower::grass() {
        heart_ = {0.f, -0.45f, 0.f};
        lean_ = by(0.34f, 0.40f, 0.45f, 0.45f);
        upward_ = 0.75f;
        occlusion_ = 0.85f;
        const Rgb low{0.034f, 0.060f, 0.013f}, high{0.100f, 0.165f, 0.030f}, light{0.170f, 0.215f, 0.052f}, dry{0.270f, 0.215f, 0.090f};
        constexpr int shoots = 42, blades = 9, fallen = 80;
        constexpr float reach = 0.25f;
        const float share = by(1.f, 0.62f, 0.24f, 0.09f), wider = by(1.f, 1.5f, 3.6f, 7.9f), longer = by(1.f, 1.02f, 1.08f, 1.15f);
        for (int s = 0; s < shoots; ++s) {
            math::Rng r = stream();
            const float out = reach * std::sqrt((static_cast<float>(s) + r.nextFloat()) / static_cast<float>(shoots)), place = static_cast<float>(s) * kGolden + r.nextFloat(-0.5f, 0.5f);
            const float vigour = r.nextFloat(0.70f, 1.25f), turnTo = r.nextFloat(0.f, 2.f * kPi), tone = r.nextFloat(0.82f, 1.18f), pale = r.nextFloat();
            const Vector3 foot = heading(place) * out - kUp * 0.004f, tilt = heading(r.nextFloat(0.f, 2.f * kPi)) * r.nextFloat(0.f, 0.25f);
            for (int b = 0; b < blades; ++b) {
                const float age = (static_cast<float>(b) + 0.5f) / static_cast<float>(blades), yaw = turnTo + static_cast<float>(b) * kGolden + r.nextFloat(-0.4f, 0.4f);
                const float length = vigour * mix(0.215f, 0.125f, age) * r.nextFloat(0.72f, 1.25f), width = r.nextFloat(0.0034f, 0.0052f) * mix(0.85f, 1.1f, age);
                const float bow = mix(0.45f, 1.65f, age) * r.nextFloat(0.5f, 1.4f), twist = r.nextFloat(-0.6f, 0.6f), lit = tone * r.nextFloat(0.84f, 1.16f), old = r.nextFloat(), gold = r.nextFloat();
                const Vector3 side = heading(yaw), dir = unit(side * mix(0.10f, 0.80f, age) * r.nextFloat(0.6f, 1.3f) + tilt + kUp), at = foot + side * (0.006f + 0.010f * age);
                const float lean = std::acos(std::clamp(dir.y, -1.f, 1.f)), curl = resting(at.y, lean, bow, length);
                for (const float t : {0.3f, 0.7f}) deposit(at + unit(dir - kUp * (0.4f * curl * t)) * (t * length), 0.32f * length * width);
                if (!kept(s * blades + b, share)) continue;
                const bool dead = old < 0.16f * age;
                const Rgb green = mix(mix(high, light, 0.45f * pale + 0.35f * gold), dry, 0.06f);
                // In few blades each one's straw is spread over all of them.
                const Rgb tip = level > 1 ? shade(mix(green, dry, 0.10f), by(1.f, 1.f, 0.95f, 1.10f)) : (dead ? dry : mix(green, dry, old > 0.90f ? 0.45f : 0.f));
                const Vector3 facing = turned(unit(kUp - dir * dir.y + side * 1e-3f), dir, twist);
                leaf(at, dir, facing, {length * longer, width * wider, 0.30f, 0.60f, 0.35f, curl, shade(dead && level < 2 ? mix(low, dry, 0.5f) : low, lit), shade(tip, lit)}, by(6, 3, 2, 1));
            }
        }
        math::Rng r = stream();
        for (int i = 0; i < fallen; ++i) {
            const float out = reach * std::sqrt((static_cast<float>(i) + 0.5f) / static_cast<float>(fallen)), place = static_cast<float>(i) * kGolden + 1.f, yaw = r.nextFloat(0.f, 2.f * kPi);
            const float length = r.nextFloat(0.06f, 0.13f), up = r.nextFloat(0.003f, 0.022f), rise = r.nextFloat(-0.05f, 0.20f), lit = r.nextFloat(0.45f, 0.95f), green = r.nextFloat(0.f, 0.6f);
            const Vector3 dir = unit(heading(yaw) + kUp * rise), at = heading(place) * out + kUp * up - dir * (0.5f * length);
            if (level == 3 || !kept(i, share)) continue;
            const Rgb straw = shade(mix(dry, low, green), lit);
            leaf(at, dir, unit(kUp - dir * dir.y), {length, 0.0044f * wider, 0.4f, 0.7f, 0.2f, 0.25f, shade(straw, 0.8f), straw}, by(3, 2, 1, 1));
        }
    }

    // Meadow grass in ear: a full tuft, and over it stalks of timothy and of loose meadow-grass panicles.
    void Grower::meadowGrass() {
        heart_ = {0.f, 0.f, 0.f};
        lean_ = by(0.30f, 0.36f, 0.44f, 0.45f);
        upward_ = 0.7f;
        const Rgb low{0.036f, 0.062f, 0.014f}, high{0.115f, 0.170f, 0.036f}, dry{0.300f, 0.240f, 0.100f}, stalk{0.110f, 0.135f, 0.045f}, ear{0.210f, 0.200f, 0.105f}, purple{0.180f, 0.120f, 0.095f};
        tuft({64, 0.055f, 0.26f, 0.58f, 0.0058f, 0.42f, 1.15f, low, high, dry, 0.12f});
        math::Rng whole = stream();
        const int stalks = whole.nextInt(4, 7);
        for (int s = 0; s < stalks; ++s) {
            math::Rng r = stream();
            const float yaw = kGolden * static_cast<float>(s) + r.nextFloat(-0.6f, 0.6f), height = r.nextFloat(0.62f, 0.88f), lean = r.nextFloat(0.05f, 0.30f), kind = r.nextFloat(), tone = r.nextFloat(0.85f, 1.15f);
            const Path path = bend(heading(yaw) * r.nextFloat(0.f, 0.04f), unit(heading(yaw) * (0.7f * lean) + kUp), unit(heading(yaw) * (1.6f * lean) + kUp), height, 10);
            stem(path, by(0.0012f, 0.0014f, 0.0021f, 0.0019f), by(0.0007f, 0.0009f, 0.0015f, 0.0015f), stalk, mix(stalk, dry, 0.5f), by(4, 3, 3, 3), by(8, 4, 2, 1));
            const Rgb c = shade(mix(ear, purple, 0.6f * r.nextFloat()), tone);
            if (level == 3) {
                spindle(path.at(0.80f), path.at(1.f), 0.0062f, mix(c, stalk, 0.35f), mix(c, stalk, 0.2f), 3);
                continue;
            }
            if (kind < 0.5f) {
                spindle(path.at(0.875f), path.at(1.f), by(0.0036f, 0.0043f, 0.0056f, 0.f), shade(c, 0.8f), c, by(8, 5, 3, 3), 0.45f);
                for (int k = 0; level == 0 && k < 190; ++k) {
                    const float f = (static_cast<float>(k) + 0.5f) / 190.f, t = mix(0.88f, 0.998f, f), w = static_cast<float>(k) * kGolden;
                    const Vector3 d = path.along(t), rim = around(d, w), at = path.at(t) + rim * (0.0033f * std::sin(kPi * mix(0.1f, 0.95f, f)));
                    needle(at, at + unit(rim + d * 0.7f) * 0.0034f, d, 0.0012f, c, shade(c, 1.35f));
                }
                continue;
            }
            const float share = by(1.f, 0.5f, 0.18f, 1.f), g = grown(share);
            int spikelet = 0;
            for (int k = 0; k < 15; ++k) {
                const float f = (static_cast<float>(k) + 0.5f) / 15.f, t = mix(0.76f, 0.99f, f), w = static_cast<float>(k) * kGolden, reach = 0.072f * std::pow(1.f - f, 0.7f) * r.nextFloat(0.8f, 1.15f) + 0.006f;
                const Vector3 d = path.along(t), away = around(d, w);
                const Path branch = bend(path.at(t), unit(away * 0.8f + d), unit(away + d * 0.45f), reach, 3);
                if (level == 0) stem(branch, 0.0004f, 0.0003f, stalk, c, 3, 2);
                const int m = 2 + static_cast<int>(reach / 0.011f);
                for (int q = 0; q < m; ++q, ++spikelet) {
                    const float u = (static_cast<float>(q) + 1.f) / static_cast<float>(m), a = static_cast<float>(q) * kGolden, size = r.nextFloat(0.0060f, 0.0090f);
                    if (!kept(spikelet, share)) continue;
                    const Vector3 bd = branch.along(u), at = branch.at(u);
                    spindle(at, at + unit(bd + around(bd, a) * 0.5f + d * 0.3f) * (size * g), 0.0015f * g, shade(c, 0.85f), shade(c, 1.15f), 3, 0.4f);
                }
            }
        }
    }

    // Wavy hair grass: a tuft as fine as hair, and over it open panicles of small shining spikelets.
    void Grower::hairGrass() {
        lean_ = by(0.30f, 0.36f, 0.44f, 0.45f);
        upward_ = 0.7f;
        const Rgb low{0.045f, 0.060f, 0.016f}, high{0.150f, 0.180f, 0.050f}, dry{0.310f, 0.245f, 0.105f}, stalk{0.200f, 0.130f, 0.070f}, shine{0.340f, 0.245f, 0.190f}, purple{0.185f, 0.095f, 0.095f};
        tuft({120, 0.045f, 0.12f, 0.27f, 0.0019f, 0.55f, 1.0f, low, high, dry, 0.16f});
        math::Rng whole = stream();
        const int stalks = whole.nextInt(6, 9);
        for (int s = 0; s < stalks; ++s) {
            math::Rng r = stream();
            const float yaw = kGolden * static_cast<float>(s) + r.nextFloat(-0.6f, 0.6f), height = r.nextFloat(0.36f, 0.52f), lean = r.nextFloat(0.08f, 0.42f), tone = r.nextFloat(0.85f, 1.2f);
            const Path path = bend(heading(yaw) * r.nextFloat(0.f, 0.03f), unit(heading(yaw) * (0.8f * lean) + kUp), unit(heading(yaw) * (1.7f * lean) + kUp), height, 8);
            stem(path, by(0.0007f, 0.0009f, 0.0014f, 0.0012f), by(0.0004f, 0.0006f, 0.0010f, 0.0010f), mix(stalk, high, 0.4f), stalk, 3, by(7, 4, 2, 1));
            const float share = by(1.f, 0.55f, 0.20f, 0.04f), g = grown(share);
            int spikelet = 0;
            for (int k = 0; k < 13; ++k) {
                const float f = (static_cast<float>(k) + 0.5f) / 13.f, t = mix(0.66f, 0.99f, f), w = static_cast<float>(k) * 2.2f + r.nextFloat(-0.5f, 0.5f), reach = 0.066f * std::pow(1.f - f, 0.6f) * r.nextFloat(0.7f, 1.2f) + 0.008f;
                const Vector3 d = path.along(t), away = around(d, w);
                const Path branch = bend(path.at(t), unit(away * 0.8f + d), unit(away + d * 0.4f + around(d, w + 1.6f) * r.nextFloat(-0.7f, 0.7f)), reach, 4);
                if (level == 0) stem(branch, 0.00032f, 0.00022f, stalk, stalk, 3, 3);
                const int m = 1 + static_cast<int>(reach / 0.018f);
                for (int q = 0; q < m; ++q, ++spikelet) {
                    const float u = 1.f - 0.62f * static_cast<float>(q) / static_cast<float>(m), a = static_cast<float>(spikelet) * kGolden, size = r.nextFloat(0.0055f, 0.0075f), blush = r.nextFloat();
                    if (!kept(spikelet, share)) continue;
                    const Vector3 bd = branch.along(u), at = branch.at(u), way = unit(bd + around(bd, a) * (q ? 0.8f : 0.1f));
                    const Rgb c = shade(mix(shine, purple, blush), tone);
                    spindle(at, at + way * (size * g), 0.00125f * g, shade(c, 0.85f), shade(mix(c, shine, 0.5f), 1.15f), by(4, 3, 3, 3), 0.42f);
                    if (level == 0) needle(at + way * (0.5f * size), at + unit(way + around(bd, a) * 0.2f) * (1.7f * size), bd, 0.0004f, c, stalk);
                }
            }
        }
    }

    // Common cotton grass: narrow leaves reddening at the tip, and stems with a few nodding tufts of white hair.
    void Grower::cottonGrass() {
        lean_ = by(0.30f, 0.36f, 0.44f, 0.45f);
        upward_ = 0.65f;
        const Rgb low{0.042f, 0.062f, 0.016f}, high{0.130f, 0.140f, 0.038f}, red{0.240f, 0.085f, 0.038f}, stalk{0.090f, 0.115f, 0.036f}, scale{0.075f, 0.045f, 0.022f}, white{0.84f, 0.84f, 0.80f}, inner{0.66f, 0.64f, 0.56f};
        tuft({36, 0.034f, 0.14f, 0.30f, 0.0034f, 0.42f, 0.75f, low, high, red, 0.22f});
        math::Rng whole = stream();
        const int stalks = whole.nextInt(4, 6);
        for (int s = 0; s < stalks; ++s) {
            math::Rng r = stream();
            const float yaw = kGolden * static_cast<float>(s) + r.nextFloat(-0.6f, 0.6f), height = r.nextFloat(0.29f, 0.45f), lean = r.nextFloat(0.04f, 0.30f), wind = r.nextFloat(-0.5f, 0.5f);
            const Path path = bend(heading(yaw) * r.nextFloat(0.f, 0.03f), unit(heading(yaw) * lean + kUp), unit(heading(yaw) * (1.2f * lean) + kUp), height, 8);
            stem(path, by(0.0011f, 0.0013f, 0.0020f, 0.0030f), by(0.0008f, 0.0010f, 0.0016f, 0.0025f), stalk, stalk, by(4, 3, 3, 3), by(6, 3, 1, 1));
            const Vector3 top = path.at(1.f);
            if (level == 3) {
                spindle(top + kUp * 0.012f, top - kUp * 0.030f + heading(wind) * 0.006f, 0.0180f, white, white, 4, 0.55f);
                continue;
            }
            const int tufts = r.nextInt(3, 4);
            for (int q = 0; q < tufts; ++q) {
                const float a = 2.f * kPi * static_cast<float>(q) / static_cast<float>(tufts) + r.nextFloat(-0.5f, 0.5f), hang = r.nextFloat(0.010f, 0.026f), size = r.nextFloat(0.024f, 0.033f);
                const Vector3 side = heading(a), down = unit(side * 0.55f - kUp + heading(wind) * 0.45f);
                const Path stalklet = bend(top, unit(side + kUp * 0.7f), unit(side * 0.8f - kUp * 0.8f), hang, 3);
                const Vector3 at = stalklet.at(1.f);
                if (level < 2) stem(stalklet, 0.0005f, 0.0004f, stalk, stalk, 3, by(3, 1, 1, 1));
                if (level == 2) {
                    spindle(at - down * 0.004f, at + down * (0.92f * size), 0.0098f, inner, white, 4, 0.55f);
                } else {
                    spindle(at, at + down * 0.009f, 0.0026f, scale, scale, by(6, 3, 3, 3), 0.35f);
                    spindle(at + down * 0.002f, at + down * (0.72f * size), by(0.0058f, 0.0072f, 0.f, 0.f), inner, white, by(7, 4, 3, 3), 0.55f);
                }
                constexpr int most = 210;
                const int hairs = by(most, 26, 0, 0);
                for (int k = 0; k < most; ++k) {
                    const float reach = r.nextFloat(0.72f, 1.12f), stray = r.nextFloat(-0.25f, 0.25f);
                    if (k >= hairs) continue;
                    const float f = (static_cast<float>(k) + 0.5f) / static_cast<float>(hairs), out = std::sqrt(f), w = static_cast<float>(k) * kGolden, long_ = size * reach * mix(1.05f, 0.72f, f);
                    const Vector3 rim = around(down, w), way = unit(down + rim * (0.78f * out + stray * 0.4f));
                    needle(at + down * 0.003f, at + unit(way + rim * stray * 0.3f) * long_, unit(rim + kUp * 0.4f), by(0.0011f, 0.0042f, 0.f, 0.f), inner, white);
                }
            }
        }
    }

    // A sedge's tussock: years of straw with this year's green arching out of it, and a few dark spikes.
    void Grower::sedgeTussock() {
        heart_ = {0.f, 0.05f, 0.f};
        lean_ = by(0.32f, 0.38f, 0.45f, 0.45f);
        upward_ = 0.6f;
        const Rgb low{0.034f, 0.054f, 0.014f}, high{0.110f, 0.160f, 0.036f}, straw{0.330f, 0.255f, 0.120f}, brown{0.150f, 0.100f, 0.045f}, dark{0.045f, 0.030f, 0.020f};
        dome({0.f, -0.01f, 0.f}, kUp, 0.115f, 0.080f, shade(brown, 0.45f), shade(brown, 0.25f), by(14, 9, 6, 5), by(4, 3, 2, 1));
        tuft({170, 0.145f, 0.16f, 0.40f, 0.0044f, 1.05f, 1.45f, brown, straw, straw, 0.8f, 0.085f});
        tuft({150, 0.115f, 0.34f, 0.60f, 0.0046f, 0.72f, 1.55f, low, high, straw, 0.10f, 0.10f});
        math::Rng r = stream();
        for (int s = 0; s < 9; ++s) {
            const float yaw = kGolden * static_cast<float>(s) + r.nextFloat(-0.5f, 0.5f), height = r.nextFloat(0.32f, 0.46f), lean = r.nextFloat(0.15f, 0.65f);
            const Path path = bend(heading(yaw) * 0.05f + kUp * 0.08f, unit(heading(yaw) * lean + kUp), unit(heading(yaw) * (1.5f * lean) + kUp), height, 6);
            if (level > 2) continue;
            stem(path, by(0.0010f, 0.0012f, 0.0018f, 0.f), 0.0007f, low, high, 3, by(6, 3, 1, 1));
            for (const float t : {0.82f, 0.90f, 0.975f}) spindle(path.at(t - 0.03f), path.at(t + 0.03f), by(0.0022f, 0.0026f, 0.0034f, 0.f), dark, brown, by(6, 3, 3, 3), 0.5f);
        }
    }

    // Meadow buttercup: glossy yellow cups at the ends of thin branched stalks, over leaves cut like a hand.
    void Grower::buttercup() {
        heart_ = {0.f, 0.02f, 0.f};
        lean_ = by(0.20f, 0.30f, 0.40f, 0.45f);
        upward_ = 0.7f;
        const Rgb low{0.034f, 0.070f, 0.018f}, high{0.075f, 0.135f, 0.034f}, stalk{0.080f, 0.125f, 0.040f}, yellow{0.74f, 0.42f, 0.004f}, deep{0.56f, 0.27f, 0.002f}, green{0.170f, 0.210f, 0.040f}, pollen{0.72f, 0.44f, 0.020f};
        const Blade lobe{1.f, 0.42f, 0.62f, 1.25f, 0.20f, 0.45f, low, high, Rgb{-1.f, 0.f, 0.f}, true};
        math::Rng ground = stream();
        const float leafShare = by(1.f, 1.f, 0.65f, 0.35f);
        for (int i = 0; i < 11; ++i) {
            const float yaw = kGolden * static_cast<float>(i) + ground.nextFloat(-0.3f, 0.3f), length = ground.nextFloat(0.055f, 0.140f), raise = ground.nextFloat(0.55f, 1.9f), size = ground.nextFloat(0.034f, 0.052f), lit = ground.nextFloat(0.8f, 1.2f);
            const Path path = bend(heading(yaw) * 0.008f, unit(heading(yaw) + kUp * raise), unit(heading(yaw) + kUp * (0.4f * raise)), length, 4);
            deposit(path.at(1.f), 1.1f * size * size);
            if (!kept(i, leafShare)) continue;
            if (level < 2) stem(path, 0.0009f, 0.0007f, stalk, stalk, 3, by(3, 1, 1, 1));
            const Vector3 dir = unit(heading(yaw) - kUp * 0.1f);
            Blade b = lobe;
            b.low = shade(low, lit);
            b.high = shade(high, lit);
            palm(path.at(1.f), dir, unit(kUp + heading(yaw) * 0.1f), size * by(1.f, 1.f, 1.15f, 1.5f), 5, 3.7f, b);
        }

        const auto cup = [&](math::Rng& r, const Vector3& at, const Vector3& up) {
            const float radius = r.nextFloat(0.0112f, 0.0140f), open = r.nextFloat(0.28f, 0.70f), spin = r.nextFloat(0.f, 2.f * kPi);
            bloom(at + up * 0.006f, up);
            if (level >= 2) {
                round(at + up * 0.004f, up, radius * by(0.f, 0.f, 1.0f, 1.25f), by(0, 0, 5, 4), deep, yellow);
                return;
            }
            const Vector3 u = beside(up), v = cross(up, u);
            for (int p = 0; p < 5; ++p) {
                const float w = 0.4f * kPi * static_cast<float>(p) + spin;
                const Vector3 rim = u * std::cos(w) + v * std::sin(w);
                leaf(at, unit(rim + up * open), unit(up - rim * open), {1.18f * radius, 1.10f * radius, 0.64f, 0.55f, 0.06f, -0.55f, deep, yellow}, by(9, 3, 1, 1));
            }
            if (level > 0) {
                spindle(at, at + up * 0.0060f, 0.0032f, green, pollen, 4, 0.6f);
                return;
            }
            dome(at + up * 0.0005f, up, 0.0026f, 0.0034f, green, green, 7, 2);
            for (int k = 0; k < 38; ++k) {
                const float a = static_cast<float>(k) * kGolden, lean = 0.35f + 0.65f * static_cast<float>(k) / 38.f;
                const Vector3 rim = u * std::cos(a) + v * std::sin(a), way = unit(up + rim * lean), foot = at + rim * 0.0020f;
                spindle(foot, foot + way * 0.0050f, 0.00042f, yellow, pollen, 3, 0.85f);
            }
        };
        math::Rng whole = stream();
        const int stalks = whole.nextInt(3, 5);
        for (int s = 0; s < stalks; ++s) {
            math::Rng r = stream();
            const float yaw = kGolden * static_cast<float>(s) + r.nextFloat(-0.5f, 0.5f), height = r.nextFloat(0.28f, 0.45f), lean = r.nextFloat(0.06f, 0.36f);
            const Path path = bend(heading(yaw) * 0.01f, unit(heading(yaw) * (1.4f * lean) + kUp), unit(heading(yaw) * (0.4f * lean) + kUp), height, 8);
            stem(path, by(0.0013f, 0.0015f, 0.0022f, 0.0032f), by(0.0007f, 0.0009f, 0.0016f, 0.0025f), stalk, stalk, by(5, 3, 3, 3), by(7, 3, 1, 1));
            const float tx = r.nextFloat(-0.4f, 0.4f), tz = r.nextFloat(-0.4f, 0.4f);
            cup(r, path.at(1.f), unit({tx, 1.f, tz}));
            const int branches = r.nextInt(1, 3);
            for (int k = 0; k < branches; ++k) {
                const float t = 0.48f + 0.15f * static_cast<float>(k), angle = static_cast<float>(k) * kGolden + yaw, length = height * (1.05f - t) * r.nextFloat(0.7f, 1.05f), x = r.nextFloat(-0.4f, 0.4f), z = r.nextFloat(-0.4f, 0.4f), young = r.nextFloat();
                const Vector3 d = path.along(t), away = around(d, angle);
                const Path branch = bend(path.at(t), unit(away * 0.7f + d), unit(away * 0.12f + kUp), length, 4);
                stem(branch, by(0.0009f, 0.0011f, 0.0017f, 0.0025f), by(0.0006f, 0.0008f, 0.0014f, 0.0022f), stalk, stalk, by(4, 3, 3, 3), by(4, 2, 1, 1));
                if (level < 2) {
                    Blade b = lobe;
                    b.width = 0.20f;
                    b.toothed = false;
                    palm(path.at(t), unit(away + d * 0.6f), unit(d - away * 0.6f), 0.030f, 3, 1.3f, b);
                }
                if (young < 0.25f) spindle(branch.at(0.99f), branch.at(1.f) + kUp * 0.0075f, 0.0036f, green, yellow, by(7, 4, 3, 3), 0.5f);
                else cup(r, branch.at(1.f), unit({x, 1.f, z}));
            }
        }
    }

    // Red clover: round heads of many narrow florets over leaves in threes, each leaflet with its pale mark.
    void Grower::clover() {
        heart_ = {0.f, 0.f, 0.f};
        lean_ = by(0.20f, 0.30f, 0.40f, 0.45f);
        upward_ = 0.75f;
        const Rgb low{0.036f, 0.078f, 0.022f}, high{0.066f, 0.128f, 0.034f}, mark{0.105f, 0.165f, 0.062f}, stalk{0.085f, 0.120f, 0.042f}, pale{0.520f, 0.240f, 0.350f}, red{0.440f, 0.060f, 0.185f};

        const auto trefoil = [&](const Vector3& at, const Vector3& dir, const Vector3& facing, float size, float lit) {
            for (int q = 0; q < 3; ++q) {
                const Vector3 way = turned(dir, facing, 2.1f * static_cast<float>(q - 1));
                Blade b{size, 0.60f * size, 0.54f, 0.72f, 0.26f, 0.35f, shade(low, lit), shade(high, lit), shade(mark, lit)};
                leaf(at, unit(way + facing * 0.12f), unit(facing - way * 0.12f), b, by(6, 2, 1, 1));
            }
        };
        const float share = by(1.f, 0.9f, 0.45f, 0.20f), g = grown(share);
        for (int i = 0; i < 26; ++i) {
            math::Rng r = stream();
            const float out = std::sqrt((static_cast<float>(i) + 0.5f) / 26.f), yaw = kGolden * static_cast<float>(i) + r.nextFloat(-0.3f, 0.3f), length = r.nextFloat(0.065f, 0.150f), size = r.nextFloat(0.016f, 0.027f), lit = r.nextFloat(0.8f, 1.2f), tx = r.nextFloat(-0.4f, 0.4f), tz = r.nextFloat(-0.4f, 0.4f);
            const Path path = bend(heading(yaw) * (0.02f * out), unit(heading(yaw) * (1.3f * out) + kUp), unit(heading(yaw) * (0.5f * out) + kUp), length, 4);
            deposit(path.at(1.f), 1.0f * size * size);
            if (!kept(i, share)) continue;
            if (level < 2) stem(path, 0.0008f, 0.0006f, stalk, stalk, 3, by(3, 1, 1, 1));
            const Vector3 facing = unit({tx, 1.f, tz});
            trefoil(path.at(1.f), unit(heading(yaw) - facing * heading(yaw).dot(facing)), facing, size * g * by(1.f, 1.f, 1.08f, 1.18f), lit * by(1.f, 1.f, 1.15f, 1.15f));
        }
        math::Rng whole = stream();
        const int heads = whole.nextInt(4, 6);
        for (int s = 0; s < heads; ++s) {
            math::Rng r = stream();
            const float yaw = kGolden * static_cast<float>(s) + r.nextFloat(-0.5f, 0.5f), height = r.nextFloat(0.125f, 0.215f), lean = r.nextFloat(0.10f, 0.50f), radius = r.nextFloat(0.0118f, 0.0150f), tone = r.nextFloat(0.88f, 1.12f);
            const Path path = bend(heading(yaw) * 0.01f, unit(heading(yaw) * (1.3f * lean) + kUp), unit(heading(yaw) * (0.35f * lean) + kUp), height, 6);
            stem(path, by(0.0014f, 0.0015f, 0.0020f, 0.0028f), by(0.0011f, 0.0012f, 0.0017f, 0.0025f), stalk, stalk, by(5, 3, 3, 3), by(6, 2, 1, 1));
            const Vector3 up = unit(path.along(1.f) + kUp * 0.4f), at = path.at(1.f), heart = at + up * (0.55f * radius), side = beside(up);
            bloom(at + up * (1.7f * radius), up);
            if (level < 2) {
                trefoil(at - up * 0.003f, side, unit(up + side * 0.2f), 0.022f, 1.f);
                trefoil(at - up * 0.004f, side * -1.f, unit(up - side * 0.2f), 0.020f, 1.f);
            }
            if (level > 0) {
                const Rgb c = shade(mix(pale, red, 0.62f), 0.92f * tone);
                spindle(at - up * (0.15f * radius), at + up * (1.75f * radius), 0.98f * radius, shade(c, 0.85f), c, by(3, 7, 5, 4), 0.5f);
            }
            const int florets = by(105, 34, 0, 0);
            for (int k = 0; k < florets; ++k) {
                // Over a ball, but for its underside.
                const float f = (static_cast<float>(k) + 0.5f) / static_cast<float>(florets), y = 1.f - 1.55f * f, ring = std::sqrt(std::max(1.f - y * y, 0.f)), w = static_cast<float>(k) * kGolden;
                const float size = radius * r.nextFloat(0.90f, 1.12f), lit = tone * r.nextFloat(0.82f, 1.18f), curl = r.nextFloat(0.1f, 0.5f);
                const Vector3 out = up * y + (side * std::cos(w) + cross(up, side) * std::sin(w)) * ring, way = unit(out + up * curl);
                const Vector3 foot = heart + out * (0.22f * radius);
                if (level == 1) {
                    needle(heart + out * (0.7f * radius), heart + way * (1.12f * size), unit(up + out * 0.3f), 0.40f * radius, shade(pale, lit), shade(red, lit));
                    continue;
                }
                leaf(foot, way, unit(up - way * up.dot(way) + side * 0.01f), {0.92f * size, 0.27f * size, 0.72f, 0.75f, 0.55f, 0.45f, shade(pale, lit), shade(red, lit)}, 3);
                needle(foot, foot + unit(way + out * 0.25f) * (0.78f * size), out, 0.12f * size, shade(pale, 0.8f * lit), shade(pale, 1.15f * lit));
            }
        }
    }

    // Wood cranesbill: open violet flowers in pairs over broad leaves cut into toothed lobes.
    void Grower::cranesbill() {
        heart_ = {0.f, 0.05f, 0.f};
        lean_ = by(0.20f, 0.30f, 0.40f, 0.45f);
        upward_ = 0.7f;
        const Rgb low{0.034f, 0.074f, 0.020f}, high{0.070f, 0.132f, 0.034f}, stalk{0.095f, 0.105f, 0.042f}, red{0.150f, 0.055f, 0.045f}, white{0.62f, 0.56f, 0.70f}, violet{0.215f, 0.062f, 0.400f}, vein{0.130f, 0.028f, 0.270f}, bud{0.120f, 0.120f, 0.060f};
        const Blade lobe{1.f, 0.62f, 0.60f, 0.92f, 0.20f, 0.35f, low, high, Rgb{0.085f, 0.140f, 0.045f}, true};
        math::Rng ground = stream();
        const float leafShare = by(1.f, 1.f, 0.7f, 0.4f);
        for (int i = 0; i < 12; ++i) {
            const float yaw = kGolden * static_cast<float>(i) + ground.nextFloat(-0.3f, 0.3f), length = ground.nextFloat(0.10f, 0.24f), raise = ground.nextFloat(0.7f, 2.4f), size = ground.nextFloat(0.045f, 0.068f), lit = ground.nextFloat(0.8f, 1.2f), tilt = ground.nextFloat(0.f, 0.45f);
            const Path path = bend(heading(yaw) * 0.010f, unit(heading(yaw) + kUp * raise), unit(heading(yaw) + kUp * (0.4f * raise)), length, 5);
            deposit(path.at(1.f), 1.6f * size * size);
            if (!kept(i, leafShare)) continue;
            if (level < 3) stem(path, by(0.0013f, 0.0014f, 0.0020f, 0.f), 0.0010f, red, stalk, by(4, 3, 3, 3), by(4, 2, 1, 1));
            const Vector3 facing = unit(kUp + heading(yaw) * tilt), dir = unit(heading(yaw) - facing * heading(yaw).dot(facing));
            Blade b = lobe;
            b.low = shade(low, lit);
            b.high = shade(high, lit);
            palm(path.at(1.f), dir, facing, size * by(1.f, 1.f, 1.10f, 1.45f), 7, 5.0f, b);
        }

        const auto flower = [&](math::Rng& r, const Vector3& at, const Vector3& up) {
            const float radius = r.nextFloat(0.0135f, 0.0165f), open = r.nextFloat(0.10f, 0.50f), spin = r.nextFloat(0.f, 2.f * kPi), lit = r.nextFloat(0.88f, 1.14f);
            const Rgb rim = shade(violet, lit);
            bloom(at + up * 0.0045f, up);
            if (level >= 2) {
                round(at + up * 0.002f, up, radius * by(0.f, 0.f, 0.98f, 1.2f), by(0, 0, 5, 4), mix(white, violet, 0.85f), rim);
                return;
            }
            const Vector3 u = beside(up), v = cross(up, u);
            for (int p = 0; p < 5; ++p) {
                const float w = 0.4f * kPi * static_cast<float>(p) + spin;
                const Vector3 out = u * std::cos(w) + v * std::sin(w);
                leaf(at, unit(out + up * open), unit(up - out * open), {1.10f * radius, 0.98f * radius, 0.66f, 0.58f, 0.06f, 0.30f, mix(white, rim, 0.62f), rim, shade(mix(white, vein, 0.75f), lit)}, by(9, 3, 1, 1));
                if (level > 0) continue;
                const Vector3 gap = u * std::cos(w + 0.2f * kPi) + v * std::sin(w + 0.2f * kPi);
                leaf(at - up * 0.0008f, unit(gap + up * (open - 0.15f)), up, {0.62f * radius, 0.22f * radius, 0.45f, 1.f, 0.f, 0.2f, bud, stalk}, 1);
                for (const float a : {-0.16f, 0.22f}) {
                    const Vector3 way = unit(up + (u * std::cos(w + a) + v * std::sin(w + a)) * 0.55f);
                    spindle(at, at + way * (0.52f * radius), 0.00045f, white, {0.10f, 0.05f, 0.16f}, 3, 0.88f);
                }
            }
            if (level == 0) spindle(at, at + up * (0.62f * radius), 0.0011f, stalk, vein, 5, 0.25f);
        };
        math::Rng whole = stream();
        const int stalks = whole.nextInt(3, 5);
        for (int s = 0; s < stalks; ++s) {
            math::Rng r = stream();
            const float yaw = kGolden * static_cast<float>(s) + r.nextFloat(-0.5f, 0.5f), height = r.nextFloat(0.28f, 0.40f), lean = r.nextFloat(0.08f, 0.40f);
            const Path path = bend(heading(yaw) * 0.012f, unit(heading(yaw) * (1.4f * lean) + kUp), unit(heading(yaw) * (0.4f * lean) + kUp), height, 7);
            stem(path, by(0.0016f, 0.0018f, 0.0024f, 0.0034f), by(0.0010f, 0.0012f, 0.0018f, 0.0028f), red, stalk, by(5, 3, 3, 3), by(6, 3, 1, 1));
            const Vector3 top = path.at(1.f), d = path.along(1.f);
            if (level < 2) {
                for (const float a : {0.f, kPi}) {
                    const Vector3 way = unit(around(d, a + yaw) + d * 0.3f);
                    Blade b = lobe;
                    b.width = 0.36f;
                    palm(top, way, unit(d - way * d.dot(way)), 0.042f, 5, 3.4f, b);
                }
            }
            const int flowers = r.nextInt(3, 5);
            for (int k = 0; k < flowers; ++k) {
                const float angle = static_cast<float>(k) * kGolden + r.nextFloat(-0.4f, 0.4f), length = r.nextFloat(0.028f, 0.075f), young = r.nextFloat(), x = r.nextFloat(-0.55f, 0.55f), z = r.nextFloat(-0.55f, 0.55f);
                const Vector3 away = around(d, angle);
                const Path branch = bend(top, unit(away * 0.65f + d), unit(away * 0.25f + kUp), length, 4);
                if (level < 3) stem(branch, by(0.0008f, 0.0010f, 0.0016f, 0.f), by(0.0006f, 0.0008f, 0.0014f, 0.f), stalk, stalk, by(4, 3, 3, 3), by(3, 1, 1, 1));
                const Vector3 at = branch.at(1.f);
                if (young < 0.22f) {
                    // Still in bud, hanging its head.
                    const Vector3 way = unit(away - kUp * 0.5f);
                    spindle(at, at + way * 0.0095f, 0.0031f, bud, mix(bud, violet, 0.7f), by(6, 4, 3, 3), 0.45f);
                } else {
                    flower(r, at, unit({x, 1.f, z}));
                }
            }
        }
    }

    // Bilberry: thin green shoots, crooked from joint to joint and branched into flat sprays of small oval leaves, the berries
    // one by one on short stalks under them.
    void Grower::bilberry() {
        heart_ = {0.f, 0.04f, 0.f};
        lean_ = by(0.20f, 0.30f, 0.40f, 0.45f);
        upward_ = 0.7f;
        const Rgb wood{0.070f, 0.045f, 0.028f}, twig{0.085f, 0.130f, 0.034f}, low{0.036f, 0.096f, 0.013f}, high{0.076f, 0.168f, 0.022f}, rib{0.165f, 0.250f, 0.075f};
        const Rgb red{0.230f, 0.045f, 0.022f}, yellow{0.230f, 0.200f, 0.035f};
        const Rgb skin{0.010f, 0.012f, 0.030f}, bloom{0.070f, 0.098f, 0.205f}, unripe{0.170f, 0.030f, 0.045f};

        const float share = by(1.f, 0.80f, 0.40f, 0.13f), g = grown(share);
        int count = 0;
        // Every joint turns the shoot a little, to the side its leaf is not on.
        const auto crooked = [](Path path, const Vector3& across, float by) {
            for (size_t k = 1; k + 1 < path.points.size(); ++k) path.points[k] += across * (k % 2 ? by : -by);
            return path;
        };
        // Leaves left and right along a twig from `from` on, and one at its tip.
        const auto dress = [&](math::Rng& r, const Path& path, const Vector3& across, int leaves, float from, float size0, float tone) {
            for (int j = 0; j <= leaves; ++j) {
                const bool last = j == leaves;
                const float f = static_cast<float>(j) / static_cast<float>(leaves), t = mix(from, 0.97f, f), sign = j % 2 ? 1.f : -1.f;
                const float size = size0 * mix(0.72f, 1.f, smooth(0.f, 0.35f, f)) * mix(1.f, 0.72f, smooth(0.6f, 1.f, f)) * r.nextFloat(0.84f, 1.16f);
                const float forward = r.nextFloat(0.35f, 0.75f), lift = r.nextFloat(-0.12f, 0.34f), roll = r.nextFloat(-0.40f, 0.40f), droop = r.nextFloat(0.15f, 0.60f), lit = tone * r.nextFloat(0.80f, 1.22f), age = r.nextFloat();
                const Vector3 d = path.along(t), at = path.at(last ? 1.f : t);
                const Vector3 way = last ? unit(d + kUp * 0.1f) : unit(across * sign + d * forward + kUp * lift);
                deposit(at + way * (0.5f * size), 0.42f * size * size);
                if (!kept(count++, share)) continue;
                const Vector3 up = unit(kUp + d * 0.35f + beside(way) * 0.02f), face = turned(unit(up - way * up.dot(way)), way, roll);
                // A few have turned. Far off, where one leaf stands for many, none.
                const Rgb turnedTo = age < 0.010f ? red : yellow;
                const float turning = age < 0.030f ? by(0.75f, 0.75f, 0.60f, 0.f) : 0.f;
                // Afar the leaves take on the colour of the pale twigs and ribs that are left out.
                const float bright = lit * by(1.f, 0.95f, 1.02f, 0.99f), pale = by(1.f, 1.f, 1.16f, 1.13f);
                const auto tint = [&](const Rgb& c) {
                    const Rgb now = mix(c, turnedTo, turning);
                    return Rgb{now[0] * bright * pale, now[1] * bright, now[2] * bright * pale};
                };
                leaf(at + way * (0.05f * size), way, face, {size * g, 0.63f * size * g, 0.45f, 0.74f, 0.20f, droop, tint(low), tint(high), tint(rib)}, by(5, 2, 1, 1));
            }
        };

        constexpr int shoots = 18, branches = 6;
        for (int s = 0; s < shoots; ++s) {
            math::Rng r = stream();
            const float out = std::sqrt((static_cast<float>(s) + 0.4f) / static_cast<float>(shoots)), yaw = kGolden * static_cast<float>(s) + r.nextFloat(-0.4f, 0.4f);
            const float lean = 0.05f + 0.45f * out + r.nextFloat(-0.10f, 0.12f), length = r.nextFloat(0.20f, 0.36f) * mix(1.f, 0.90f, out), tone = r.nextFloat(0.86f, 1.16f);
            const Vector3 side = heading(yaw), square = heading(yaw + 0.5f * kPi);
            const Path path = crooked(bend(side * (0.14f * out) - kUp * 0.004f, unit(side * (1.4f * lean) + kUp), unit(side * (0.6f * lean) + kUp), length, 9), square, 0.0022f);
            stem(path, by(0.0017f, 0.0018f, 0.0026f, 0.0040f), by(0.0008f, 0.0009f, 0.0016f, 0.0028f), wood, twig, by(4, 3, 3, 3), by(9, 4, 1, 1));
            dress(r, path, around(path.along(0.8f), r.nextFloat(0.f, kPi)), 8, 0.46f, 0.026f, tone);

            for (int k = 0; k < branches; ++k) {
                const float f = (static_cast<float>(k) + 0.5f) / static_cast<float>(branches), t = mix(0.17f, 0.90f, f), angle = kGolden * static_cast<float>(k) + r.nextFloat(-0.5f, 0.5f), reach = mix(0.135f, 0.060f, f) * r.nextFloat(0.80f, 1.18f);
                const Vector3 d = path.along(t), away = around(d, angle), flat = unit(cross(away, kUp) + away * 0.01f);
                const Path branch = crooked(bend(path.at(t), unit(away * 0.95f + d * 0.8f), unit(away * 0.65f + kUp * 0.75f), reach, 8), flat, 0.0012f);
                if (level < 2) stem(branch, by(0.0011f, 0.0011f, 0.f, 0.f), by(0.0007f, 0.0007f, 0.f, 0.f), twig, twig, 3, by(8, 2, 1, 1));
                dress(r, branch, flat, 8, 0.14f, 0.028f, tone);

                for (int q = 0; q < 2; ++q) {
                    const float chance = r.nextFloat(), where = r.nextFloat(0.18f, 0.62f), hang = r.nextFloat(0.005f, 0.010f), radius = r.nextFloat(0.0034f, 0.0047f), spin = r.nextFloat(0.f, 2.f * kPi), waxy = r.nextFloat(0.35f, 1.f), ripe = r.nextFloat(), swing = r.nextFloat(-0.7f, 0.7f);
                    if (chance > (q ? 0.14f : 0.40f) || level == 3) continue;
                    const Vector3 from = branch.at(where), way = unit(away * 0.75f + flat * swing - kUp * 0.6f), at = from + way * (hang + radius);
                    const Rgb dark = ripe < 0.08f ? shade(unripe, 0.6f) : skin, pale = ripe < 0.08f ? unripe : mix(skin, bloom, waxy);
                    if (level == 2) {
                        spindle(at - way * (1.2f * radius), at + way * (1.2f * radius), 1.2f * radius, pale, dark, 4, 0.5f);
                        continue;
                    }
                    if (level == 0) stem(bend(from, way, way, hang + 0.2f * radius, 1), 0.0005f, 0.0005f, twig, twig, 3, 1);
                    berry(at, way, radius, dark, pale, spin);
                }
            }
        }
    }

    // The lady fern: its fronds in a ring round one crown, up and out and over like a shuttlecock's feathers, each blade widest
    // at the middle and cut twice, down to toothed leaflets a centimetre long.
    void Grower::woodFern() {
        heart_ = {0.f, 0.20f, 0.f};
        lean_ = by(0.20f, 0.30f, 0.42f, 0.45f);
        upward_ = 0.7f;
        occlusion_ = 0.7f;
        const Rgb low{0.052f, 0.108f, 0.017f}, high{0.088f, 0.170f, 0.026f}, turnedLow{0.230f, 0.180f, 0.030f}, turnedHigh{0.340f, 0.250f, 0.045f};
        const Rgb stalk{0.130f, 0.140f, 0.045f}, foot{0.060f, 0.034f, 0.018f};
        math::Rng whole = stream();
        const int fronds = whole.nextInt(8, 11);
        for (int i = 0; i < fronds; ++i) {
            math::Rng r = stream();
            // The young ones in the middle stand up; the outer ones have sunk.
            const bool inner = i % 3 == 2;
            const float yaw = 2.f * kPi * static_cast<float>(i) / static_cast<float>(fronds) + r.nextFloat(-0.22f, 0.22f), length = r.nextFloat(0.55f, 0.78f) * (inner ? 0.85f : 1.f), bare = r.nextFloat(0.07f, 0.13f);
            const float tone = r.nextFloat(0.86f, 1.14f) * (inner ? 1.12f : 1.f), old = r.nextFloat(), lean = (inner ? 0.22f : 0.52f) * r.nextFloat(0.8f, 1.25f), over = (inner ? 1.15f : 1.75f) * r.nextFloat(0.85f, 1.12f), roll = r.nextFloat(-0.22f, 0.22f), swing = r.nextFloat(-0.25f, 0.25f);
            const Vector3 side = heading(yaw), start = unit(side * lean + kUp), away = heading(yaw + swing);
            const Path stipe = bend(side * 0.025f, start, unit(side * (lean + 0.08f) + kUp), bare, 4);
            const Path blade = bend(stipe.at(1.f), unit(side * (lean + 0.10f) + kUp), unit(away * std::sin(over) + kUp * std::cos(over)), length, 14);
            const bool gone = old < 0.10f && !inner;
            const Rgb rib = gone ? turnedLow : stalk;
            stem(stipe, by(0.0034f, 0.0036f, 0.0046f, 0.0070f), by(0.0026f, 0.0028f, 0.0038f, 0.0060f), foot, rib, by(6, 3, 3, 3), by(4, 2, 1, 1));
            const Vector3 across = turned(unit(cross(side, kUp)) * -1.f, side, roll);
            Frond f{0.34f * length, 25, 10, 0.f, 0.030f, 0.30f, gone ? turnedLow : low, gone ? turnedHigh : high, rib, 0.22f, 0.30f, 0.0024f, false};
            f.belly = 0.42f;
            frond(r, blade, across * -1.f, f, tone);
        }
    }

    // Wood sorrel: three hearts to a stalk, folded along the middle and hanging a little, so close that they shut out the ground.
    void Grower::woodSorrel() {
        heart_ = {0.f, -0.10f, 0.f};
        lean_ = by(0.16f, 0.24f, 0.40f, 0.45f);
        upward_ = 0.85f;
        const Rgb low{0.080f, 0.165f, 0.026f}, high{0.112f, 0.225f, 0.036f}, mark{0.150f, 0.260f, 0.060f}, stalk{0.190f, 0.120f, 0.060f};
        constexpr int leaves = 58;
        const float share = by(1.f, 0.85f, 0.45f, 0.20f), g = grown(share);
        for (int i = 0; i < leaves; ++i) {
            math::Rng r = stream();
            const float out = 0.135f * std::sqrt((static_cast<float>(i) + 0.5f) / static_cast<float>(leaves)), yaw = kGolden * static_cast<float>(i) + r.nextFloat(-0.4f, 0.4f), height = r.nextFloat(0.040f, 0.088f) * mix(1.f, 0.72f, out / 0.135f), size = r.nextFloat(0.012f, 0.021f);
            const float lit = r.nextFloat(0.80f, 1.20f), turn = r.nextFloat(0.f, 2.f * kPi), hang = r.nextFloat(0.05f, 0.55f), tx = r.nextFloat(-0.28f, 0.28f), tz = r.nextFloat(-0.28f, 0.28f), lean = r.nextFloat(-0.4f, 0.4f);
            const Path path = bend(heading(yaw) * out, unit(heading(turn) * lean + kUp), unit(heading(turn) * (0.4f * lean) + kUp), height, 4);
            deposit(path.at(1.f), 2.f * size * size);
            if (!kept(i, share)) continue;
            if (level < 2) stem(path, 0.0007f, 0.0005f, stalk, mix(stalk, high, 0.5f), 3, by(4, 2, 1, 1));
            const Vector3 facing = unit({tx, 1.f, tz}), first = unit(heading(turn) - facing * heading(turn).dot(facing));
            for (int q = 0; q < 3; ++q) {
                const Vector3 way = turned(first, facing, 2.f * kPi * static_cast<float>(q) / 3.f), d = unit(way - facing * hang);
                Blade b{size, 1.16f * size, 0.66f, 0.62f, 0.30f, 0.30f, shade(low, lit), shade(high, lit), shade(mark, lit)};
                b.notch = by(0.26f, 0.22f, 0.f, 0.f);
                b.length *= g * by(1.f, 1.f, 0.9f, 0.9f);
                b.width *= g;
                leaf(path.at(1.f), d, unit(facing + way * hang), b, by(8, 4, 1, 1));
            }
        }
    }

    // Feather moss, the stair-step and the red-stemmed kind: shoots a few centimetres long that arch over each other every way,
    // each a flat feather of fine branchlets, bright at the growing tip and dead brown underneath. They reach out past the rim,
    // so that pieces laid side by side are one carpet. There are hundreds of pieces to a square metre and thousands of branchlets to
    // a piece, so a branchlet is two triangles, seen from both sides, and a stem a narrow band.
    void Grower::featherMoss() {
        heart_ = {0.f, -0.10f, 0.f};
        lean_ = by(0.30f, 0.36f, 0.45f, 0.45f);
        upward_ = 0.6f;
        occlusion_ = 0.75f;
        const Rgb dead{0.050f, 0.033f, 0.014f}, deep{0.034f, 0.050f, 0.009f}, green{0.092f, 0.138f, 0.018f}, tip{0.215f, 0.255f, 0.034f}, red{0.150f, 0.048f, 0.022f};
        constexpr int shoots = 74;
        constexpr float radius = 0.088f;
        const float share = by(1.f, 0.85f, 0.60f, 0.24f), g = grown(share);

        // The dead lower shoots, a low dark mat under the living: only what little shows between them. Its rim goes down into
        // what it grows on, which may be a log no thicker than a thigh. Farther off, where fewer shoots hide it, it runs out in
        // fingers: past an edge a round one shows as a slab.
        const int sides = by(18, 12, 14, 10);
        const float slab = by(0.40f, 0.42f, 0.50f, 0.70f), inner = by(0.62f, 0.62f, 0.50f, 0.52f);
        math::Rng under = stream();
        const auto lump = [&](float a) { return 1.f + 0.22f * std::sin(3.f * a + 1.7f) + 0.10f * std::sin(7.f * a); };
        const float high = 0.034f * slab;
        const Rgb mat = by(dead, mix(dead, deep, 0.4f), mix(deep, green, 0.20f), mix(deep, green, 0.75f));
        const auto middle = vertex({0.f, high, 0.f}, kUp, mat);
        for (const float k : {inner, 1.f}) {
            for (int i = 0; i < sides; ++i) {
                const float a = 2.f * kPi * static_cast<float>(i) / static_cast<float>(sides), r = by(0.84f, 0.88f, 1.02f, 1.04f) * radius * k * lump(a) * (level > 1 && k == 1.f && i % 2 != 0 ? 0.62f : 1.f);
                const Vector3 out = heading(a);
                vertex({out.x * r, k < 1.f ? high * under.nextFloat(0.6f, 0.95f) : -0.030f, out.z * r}, unit(kUp + out * (k < 1.f ? 0.25f : 1.f)), shade(mat, k < 1.f ? under.nextFloat(0.7f, 1.2f) : 0.6f));
            }
        }
        const auto n = static_cast<unsigned int>(sides);
        for (unsigned int i = 0; i < n; ++i) {
            const unsigned int j = (i + 1u) % n, a = middle + 1u, b = a + n;
            triangle(middle, a + j, a + i);
            triangle(a + i, a + j, b + j);
            triangle(a + i, b + j, b + i);
        }

        for (int i = 0; i < shoots; ++i) {
            math::Rng r = stream();
            const float out = radius * std::sqrt((static_cast<float>(i) + 0.5f) / static_cast<float>(shoots)), yaw = kGolden * static_cast<float>(i) + r.nextFloat(-0.5f, 0.5f);
            // Anywhere they please, but outward at the rim.
            const float way = yaw + r.nextFloat(-kPi, kPi) * mix(1.f, 0.45f, out / radius), length = r.nextFloat(0.034f, 0.062f), rise = r.nextFloat(0.35f, 1.05f), over = r.nextFloat(1.25f, 1.95f);
            const float tone = r.nextFloat(0.76f, 1.24f), age = r.nextFloat(), roll = r.nextFloat(-0.45f, 0.45f), young = r.nextFloat(), base = r.nextFloat(0.004f, 0.014f) * mix(1.f, 0.4f, out / radius);
            const Vector3 side = heading(way), foot = heading(yaw) * out - side * (0.30f * length) + kUp * base;
            const Path path = bend(foot, unit(side * std::sin(rise) + kUp * std::cos(rise)), unit(side * std::sin(over) + kUp * std::cos(over)), length, 8);
            for (const float t : {0.35f, 0.7f, 1.f}) deposit(path.at(t), 0.28f * length * 0.016f);
            if (!kept(i, share)) continue;
            const bool brown = age < 0.07f;
            const Rgb low = shade(brown ? dead : deep, tone), mid = shade(brown ? mix(dead, tip, 0.25f) : green, tone), end = shade(brown ? mix(dead, tip, 0.4f) : mix(green, tip, 0.45f + 0.55f * young), tone);
            const Vector3 across = turned(unit(cross(kUp, side)), side, roll);
            const auto colour = [&](float t) { return t < 0.45f ? mix(low, mid, t / 0.45f) : mix(mid, end, (t - 0.45f) / 0.55f); };
            const float half = r.nextFloat(0.0070f, 0.0105f);// the longest branchlet
            const auto form = [&](float t) { return std::pow(std::max(std::sin(kPi * std::pow(mix(0.10f, 0.985f, t), 0.62f)), 0.f), 0.75f); };
            if (level == 3) {
                // The whole feather in one leaf.
                const Vector3 d = unit(path.at(1.f) - path.at(0.f)), face = unit(cross(across, d));
                Blade b{1.25f * length, 1.75f * half * g, 0.42f, 0.8f, -0.12f, 0.7f, colour(0.25f), colour(0.92f)};
                leaf(path.at(0.f), unit(d + (face.y < 0.f ? face * -1.f : face) * 0.42f), face.y < 0.f ? face * -1.f : face, b, 1);
                continue;
            }
            if (level == 0) {
                constexpr int joints = 4;
                std::vector<Vector3> p, n;
                std::vector<Rgb> c;
                std::vector<std::array<unsigned int, 3>> t;
                for (int k = 0; k <= joints; ++k) {
                    const float s = static_cast<float>(k) / static_cast<float>(joints);
                    const Vector3 at = path.at(s), side = across * mix(0.00055f, 0.00030f, s), up = unit(cross(across, path.along(s)));
                    p.insert(p.end(), {at - side, at + side});
                    n.insert(n.end(), {up, up});
                    c.insert(c.end(), 2, mix(shade(red, tone), mix(red, end, 0.6f), s));
                    if (const auto i = static_cast<unsigned int>(2 * k); k > 0) t.insert(t.end(), {{i - 2u, i - 1u, i + 1u}, {i - 2u, i + 1u, i}});
                }
                sheet(p, n, c, t);
            }
            const int pairs = by(15, 7, 4, 1);
            for (int k = 0; k < pairs; ++k) {
                const float t = (static_cast<float>(k) + 0.6f) / static_cast<float>(pairs), l = half * form(t);
                const Vector3 d = path.along(t), up = unit(cross(across, d));
                for (const float s : {-1.f, 1.f}) {
                    math::Rng own = r.fork(static_cast<std::uint64_t>(k * by(1, 2, 4, 1)) * 2u + (s > 0.f ? 1u : 0u));
                    const float jitter = own.nextFloat(-0.16f, 0.16f), droop = own.nextFloat(-0.05f, 0.40f), lit = own.nextFloat(0.82f, 1.18f), size = own.nextFloat(0.82f, 1.12f);
                    const Vector3 branch = unit(across * s + d * (0.55f + jitter) - up * droop);
                    Blade b{l * size * by(1.f, 1.08f, 1.2f, 1.f), by(0.0021f, 0.0048f, 0.0088f * g, 0.f), 0.38f, 0.9f, 0.f, 0.35f, shade(colour(t * 0.92f), 0.86f * lit), shade(colour(std::min(t + 0.12f, 1.f)), lit)};
                    leaf(path.at(t), branch, up.y < 0.f ? up * -1.f : up, b, 1);
                }
            }
            // The growing tip.
            if (level < 2) leaf(path.at(0.97f), path.along(1.f), unit(cross(across, path.along(1.f))), {0.0055f, 0.0024f, 0.4f, 0.9f, 0.f, 0.3f, colour(0.9f), shade(tip, tone)}, 1);
        }
    }

    void Grower::grow(WildPlant plant) {
        switch (plant) {
            case WildPlant::Heather: heather(); break;
            case WildPlant::Fireweed: fireweed(); break;
            case WildPlant::Moss: moss(); break;
            case WildPlant::Bracken: bracken(); break;
            case WildPlant::Nettle: nettle(); break;
            case WildPlant::CowParsley: cowParsley(); break;
            case WildPlant::MeadowGrass: meadowGrass(); break;
            case WildPlant::HairGrass: hairGrass(); break;
            case WildPlant::CottonGrass: cottonGrass(); break;
            case WildPlant::SedgeTussock: sedgeTussock(); break;
            case WildPlant::Buttercup: buttercup(); break;
            case WildPlant::Daisy: daisy(); break;
            case WildPlant::Clover: clover(); break;
            case WildPlant::Cranesbill: cranesbill(); break;
            case WildPlant::Grass: grass(); break;
            case WildPlant::Bilberry: bilberry(); break;
            case WildPlant::WoodFern: woodFern(); break;
            case WildPlant::WoodSorrel: woodSorrel(); break;
            case WildPlant::FeatherMoss: featherMoss(); break;
        }
    }

    // The shade inside the plant: how much of the sky its own leaves hide from each vertex, from their area in a grid of cells.
    std::shared_ptr<BufferGeometry> Grower::finish() {
        std::vector<float> position, normal, color;
        position.reserve(3 * position_.size());
        normal.reserve(3 * position_.size());
        color.reserve(3 * position_.size());

        Vector3 low{1e9f, 1e9f, 1e9f}, high{-1e9f, -1e9f, -1e9f};
        for (const auto& d : deposits_) {
            low.min(d.at);
            high.max(d.at);
        }
        const Vector3 size = high - low;
        const float cell = std::max({size.x, size.y, size.z, 0.02f}) / 14.f;
        const auto count = [&](float s) { return static_cast<int>(s / cell) + 1; };
        const int nx = count(size.x), ny = count(size.y), nz = count(size.z);
        std::vector<float> area(static_cast<size_t>(nx) * ny * nz, 0.f);
        const auto slot = [&](const Vector3& p) -> int {
            const int x = static_cast<int>(std::floor((p.x - low.x) / cell)), y = static_cast<int>(std::floor((p.y - low.y) / cell)), z = static_cast<int>(std::floor((p.z - low.z) / cell));
            return x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz ? -1 : (y * nz + z) * nx + x;
        };
        for (const auto& d : deposits_) area[slot(d.at)] += d.area / (cell * cell * cell);

        const std::array<Vector3, 5> sky{kUp, unit({1.f, 0.9f, 0.3f}), unit({-0.3f, 0.9f, 1.f}), unit({-1.f, 0.9f, -0.3f}), unit({0.3f, 0.9f, -1.f})};
        for (size_t i = 0; i < position_.size(); ++i) {
            float open = 0.f;
            for (const Vector3& d : sky) {
                float depth = 0.f;
                for (int k = 1; k < 20; ++k) {
                    const int at = slot(position_[i] + d * (cell * static_cast<float>(k)));
                    if (at >= 0) depth += area[at] * cell;
                }
                open += std::exp(-0.5f * depth);
            }
            const float k = 1.f - occlusion_ * (1.f - open / static_cast<float>(sky.size()));
            position.insert(position.end(), {position_[i].x, position_[i].y, position_[i].z});
            normal.insert(normal.end(), {normal_[i].x, normal_[i].y, normal_[i].z});
            color.insert(color.end(), {color_[i][0] * k, color_[i][1] * k, color_[i][2] * k});
        }

        auto geometry = BufferGeometry::create();
        geometry->setIndex(index_);
        geometry->setAttribute("position", FloatBufferAttribute::create(position, 3));
        geometry->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
        geometry->setAttribute("color", FloatBufferAttribute::create(color, 3));
        // The two nearest levels are finer than single sheets bend. Two faces in one place hold each other, and are lean as they are.
        return single_ && level < 2 ? thinGeometry(*geometry, by(0.0001f, 0.0005f, 0.f, 0.f)) : geometry;
    }

    // Plants gathered into one mesh.
    class Gathered {

    public:
        // `at` turns, sizes evenly and moves; `tone` multiplies the colours.
        void add(const BufferGeometry& plant, const Matrix4& at, float tone = 1.f) {
            const auto &p = plant.getAttribute<float>("position")->array(), &n = plant.getAttribute<float>("normal")->array(),
                       &rgb = plant.getAttribute<float>("color")->array();
            const auto base = static_cast<unsigned int>(position_.size() / 3);
            for (size_t v = 0; v + 2 < p.size(); v += 3) {
                const Vector3 foot = Vector3(p[v], p[v + 1], p[v + 2]).applyMatrix4(at);
                const Vector3 way = Vector3(n[v], n[v + 1], n[v + 2]).transformDirection(at);
                position_.insert(position_.end(), {foot.x, foot.y, foot.z});
                normal_.insert(normal_.end(), {way.x, way.y, way.z});
                color_.insert(color_.end(), {tone * rgb[v], tone * rgb[v + 1], tone * rgb[v + 2]});
            }
            for (const unsigned int k : plant.getIndex()->array()) index_.push_back(base + k);
        }

        [[nodiscard]] std::shared_ptr<BufferGeometry> finish() const {
            auto geometry = BufferGeometry::create();
            geometry->setIndex(index_);
            geometry->setAttribute("position", FloatBufferAttribute::create(position_, 3));
            geometry->setAttribute("normal", FloatBufferAttribute::create(normal_, 3));
            geometry->setAttribute("color", FloatBufferAttribute::create(color_, 3));
            return geometry;
        }

    private:
        std::vector<float> position_, normal_, color_;
        std::vector<unsigned int> index_;
    };

}// namespace

std::shared_ptr<BufferGeometry> vegetation::makeWildPlant(WildPlant plant, int seed, int level) {

    Grower grower(plant, seed, std::clamp(level, 0, kWildPlantLevels - 1));
    grower.grow(plant);
    return grower.finish();
}

std::vector<vegetation::WildPlantFlower> vegetation::wildPlantFlowers(WildPlant plant, int seed) {

    // The close level has every flower, and all levels grow the same plant.
    Grower grower(plant, seed, 0);
    grower.grow(plant);
    return grower.flowers;
}

std::shared_ptr<BufferGeometry> vegetation::makeWildPlantStand(WildPlant plant, int seed, int plants, float radius, int level) {

    // A few plants of their own, each used again turned and at another size.
    std::array<std::shared_ptr<BufferGeometry>, 3> grown;
    for (int k = 0; k < static_cast<int>(grown.size()); ++k) grown[k] = makeWildPlant(plant, 3 * seed + k, level);

    math::Rng r = math::Rng(static_cast<std::uint32_t>(seed)).fork(0x57a4du + static_cast<std::uint64_t>(plant));
    const float first = r.nextFloat(0.f, 2.f * kPi);
    Gathered stand;
    for (int i = 0; i < std::max(plants, 1); ++i) {
        const float out = plants > 1 ? radius * std::sqrt((static_cast<float>(i) + 0.5f) / static_cast<float>(plants)) : 0.f, way = first + static_cast<float>(i) * kGolden + r.nextFloat(-0.5f, 0.5f);
        const float x = out * std::cos(way), z = out * std::sin(way), size = plants > 1 ? r.nextFloat(0.85f, 1.15f) : 1.f, yaw = r.nextFloat(0.f, 2.f * kPi), c = std::cos(yaw), s = std::sin(yaw), tone = plants > 1 ? r.nextFloat(0.88f, 1.12f) : 1.f;
        Matrix4 at;
        at.set(size * c, 0.f, size * s, x,
               0.f, size, 0.f, 0.f,
               -size * s, 0.f, size * c, z,
               0.f, 0.f, 0.f, 1.f);
        stand.add(*grown[i % grown.size()], at, tone);
    }
    return stand.finish();
}

std::shared_ptr<BufferGeometry> vegetation::mergeWildPlants(WildPlant plant, const std::vector<WildPlantPlace>& places, int level) {

    std::map<int, std::shared_ptr<BufferGeometry>> grown;// by seed
    Gathered stand;
    for (const auto& [seed, at] : places) {
        auto& one = grown[seed];
        if (!one) one = makeWildPlant(plant, seed, level);
        stand.add(*one, at);
    }
    return stand.finish();
}

std::array<float, 3> vegetation::wildPlantDistances(WildPlant plant) {

    switch (plant) {
        case WildPlant::WoodFern: return {5.f, 12.f, 38.f};
        case WildPlant::Fireweed:
        case WildPlant::Bracken:
        case WildPlant::Nettle:
        case WildPlant::CowParsley:
        case WildPlant::SedgeTussock: return {4.f, 12.f, 38.f};
        case WildPlant::FeatherMoss: return {4.f, 11.f, 21.f};
        case WildPlant::WoodSorrel: return {12.f, 46.f, 80.f};
        case WildPlant::Bilberry: return {4.f, 9.f, 28.f};
        case WildPlant::Moss:
        case WildPlant::Clover: return {2.5f, 7.f, 22.f};
        default: return {3.f, 9.f, 28.f};
    }
}

std::shared_ptr<MeshPhysicalMaterial> vegetation::makeWildPlantMaterial(WildPlant plant) {

    auto material = MeshPhysicalMaterial::create();
    material->vertexColors = true;
    material->roughness = 0.72f;
    material->metalness = 0.f;
    material->specularIntensity = 0.4f;
    material->translucency = 0.35f;
    material->translucencyColor = Color(0.95f, 1.f, 0.62f);
    material->side = broadLeaved(plant) ? Side::Double : Side::Front;
    // Moss has no wax: under a low sun it stays green where a leaf shines white.
    if (plant == WildPlant::Moss || plant == WildPlant::FeatherMoss) {
        material->roughness = 0.95f;
        material->specularIntensity = 0.08f;
        material->translucency = 0.45f;
        material->translucencyColor = Color(0.95f, 1.f, 0.40f);
    }
    return material;
}
