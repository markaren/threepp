// Mesh building shared by the industrial props: bevelled boxes, bent sheet metal and rolled sections
// collected into one indexed geometry with normals, uvs and vertex colours.

#ifndef THREEPP_INDUSTRIAL_SOLIDBUILDER_HPP
#define THREEPP_INDUSTRIAL_SOLIDBUILDER_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/ShapeUtils.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector3.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>

namespace threepp::industrial::build {

    // A sheet's outer face seen along the axis it is extruded on: points in (x, z), each with the
    // face's normal there. Consecutive points are joined; bends are arcs, so one normal per point
    // is enough.
    struct SheetPath {
        std::vector<Vector2> points;
        std::vector<Vector2> normals;
        // The point each straight part of the input polyline starts at.
        std::vector<std::size_t> straight;
    };

    // Rounds the corners of an open polyline with arcs of `radius`; with none they are sharp, two points
    // in one place. The normal is to the left of the direction of travel in the (x, z) plane as seen
    // with x right and z up.
    inline SheetPath roundedPath(const std::vector<Vector2>& corners, float radius, int steps = 3) {

        SheetPath out;
        const auto dir = [&](std::size_t i) {
            Vector2 d(corners[i + 1].x - corners[i].x, corners[i + 1].y - corners[i].y);
            const float len = std::max(d.length(), 1e-9f);
            return Vector2(d.x / len, d.y / len);
        };
        const auto left = [](const Vector2& d) { return Vector2(-d.y, d.x); };
        const auto put = [&](const Vector2& p, const Vector2& n) {
            out.points.push_back(p);
            out.normals.push_back(n);
        };

        const std::size_t last = corners.size() - 1;
        out.straight.push_back(0);
        put(corners[0], left(dir(0)));
        for (std::size_t i = 1; i < last; ++i) {
            const auto a = dir(i - 1), b = dir(i);
            if (radius <= 0.f) {
                put(corners[i], left(a));
                put(corners[i], left(b));
                out.straight.push_back(out.points.size() - 1);
                continue;
            }
            const float cross = a.x * b.y - a.y * b.x;
            const float turn = std::atan2(cross, a.x * b.x + a.y * b.y);
            const float side = turn > 0 ? 1.f : -1.f;
            const float cut = radius * std::tan(std::abs(turn) * 0.5f);
            const Vector2 start(corners[i].x - a.x * cut, corners[i].y - a.y * cut);
            const auto na = left(a);
            const Vector2 centre(start.x + na.x * radius * side, start.y + na.y * radius * side);
            for (int k = 0; k <= steps; ++k) {
                const float t = turn * static_cast<float>(k) / static_cast<float>(steps);
                const float c = std::cos(t), s = std::sin(t);
                const Vector2 n(na.x * c - na.y * s, na.x * s + na.y * c);
                put(Vector2(centre.x - n.x * radius * side, centre.y - n.y * radius * side), n);
            }
            out.straight.push_back(out.points.size() - 1);
        }
        put(corners[last], left(dir(last - 1)));
        return out;
    }

    // Slots punched in a straight part of a sheet: a column of them, `width` across and `height`
    // tall, one every `pitch`, the first one's lower edge at `first`.
    struct Slots {
        std::size_t straight = 0;// index into SheetPath::straight
        float width = 0.012f;
        float height = 0.03f;
        float pitch = 0.05f;
        float first = 0.03f;
        // The sheet's inner face is left whole: a slot is open to one who looks at the outer one, and to no other.
        bool oneWay = false;
    };

    // The outline of a bar's section in (x, z), closed, with a normal per point; a sharp corner is
    // two points in one place.
    struct Section {
        std::vector<Vector2> points;
        std::vector<Vector2> normals;
    };

    // A corner of a section, rounded by its own radius. 0 is sharp.
    struct Corner {
        float x = 0.f, z = 0.f, radius = 0.f;
    };

    // The corners are given clockwise as seen with x right and z up.
    inline Section section(const std::vector<Corner>& corners, int steps = 3) {

        Section out;
        const std::size_t n = corners.size();
        const auto dir = [&](std::size_t i) {
            const auto& a = corners[i % n];
            const auto& b = corners[(i + 1) % n];
            const float len = std::max(std::hypot(b.x - a.x, b.z - a.z), 1e-9f);
            return Vector2((b.x - a.x) / len, (b.z - a.z) / len);
        };
        for (std::size_t i = 0; i < n; ++i) {
            const auto& c = corners[i];
            const auto a = dir(i + n - 1), b = dir(i);
            const float turn = std::atan2(a.x * b.y - a.y * b.x, a.x * b.x + a.y * b.y);
            const float side = turn > 0 ? 1.f : -1.f;
            const float cut = c.radius * std::tan(std::abs(turn) * 0.5f);
            const Vector2 na(-a.y, a.x);
            const Vector2 centre(c.x - a.x * cut + na.x * c.radius * side, c.z - a.y * cut + na.y * c.radius * side);
            const int pieces = c.radius > 0.f ? steps : 1;
            for (int k = 0; k <= pieces; ++k) {
                const float t = turn * static_cast<float>(k) / static_cast<float>(pieces);
                const float co = std::cos(t), si = std::sin(t);
                const Vector2 normal(na.x * co - na.y * si, na.x * si + na.y * co);
                out.points.emplace_back(centre.x - normal.x * c.radius * side, centre.y - normal.y * c.radius * side);
                out.normals.push_back(normal);
            }
        }
        return out;
    }

    inline Section rectSection(float width, float depth, float radius, int steps = 3) {

        const float w = width * 0.5f, d = depth * 0.5f;
        return section({{-w, d, radius}, {w, d, radius}, {w, -d, radius}, {-w, -d, radius}}, steps);
    }

    // A rolled H or I: the flanges `width` along x, `depth` over them along z.
    inline Section beamSection(float depth, float width, float web, float flange, float fillet) {

        const float w = width * 0.5f, d = depth * 0.5f, t = web * 0.5f, f = d - flange, e = 0.0015f;
        return section({{-w, d, e}, {w, d, e}, {w, f, e}, {t, f, fillet}, {t, -f, fillet}, {w, -f, e},
                        {w, -d, e}, {-w, -d, e}, {-w, -f, e}, {-t, -f, fillet}, {-t, f, fillet}, {-w, f, e}});
    }

    inline Section roundSection(float radius, int sides) {

        Section out;
        for (int i = 0; i < sides; ++i) {
            const float a = -math::TWO_PI * static_cast<float>(i) / static_cast<float>(sides);
            out.normals.emplace_back(std::cos(a), std::sin(a));
            out.points.emplace_back(std::cos(a) * radius, std::sin(a) * radius);
        }
        return out;
    }

    // Frames along a polyline that lies in the plane across `side`, its corners rounded by `bend`:
    // y points along it and x along `side`.
    inline std::vector<Matrix4> framesAlong(const std::vector<Vector3>& points, const Vector3& side, float bend = 0.f, int steps = 6) {

        std::vector<Matrix4> out;
        const auto dir = [&](std::size_t i) {
            Vector3 d = points[i + 1];
            return d.sub(points[i]).normalize();
        };
        const auto put = [&](const Vector3& at, const Vector3& along) {
            Vector3 x = side, z;
            x.addScaledVector(along, -side.dot(along)).normalize();
            z.crossVectors(x, along);
            Matrix4 m;
            m.makeBasis(x, along, z);
            m.setPosition(at);
            out.push_back(m);
        };
        put(points.front(), dir(0));
        for (std::size_t i = 1; i + 1 < points.size(); ++i) {
            const Vector3 a = dir(i - 1), b = dir(i);
            const float turn = std::acos(std::clamp(a.dot(b), -1.f, 1.f));
            if (turn < 1e-4f) continue;
            const float cut = bend * std::tan(turn * 0.5f);
            Vector3 in = b;// from the arc's start to its centre
            in.addScaledVector(a, -a.dot(b)).normalize();
            Vector3 centre = points[i];
            centre.addScaledVector(a, -cut).addScaledVector(in, bend);
            for (int k = 0; k <= steps; ++k) {
                const float t = turn * static_cast<float>(k) / static_cast<float>(steps);
                Vector3 at = centre, along;
                at.addScaledVector(in, -std::cos(t) * bend).addScaledVector(a, std::sin(t) * bend);
                along.addScaledVector(a, std::cos(t)).addScaledVector(in, std::sin(t));
                put(at, along);
            }
        }
        put(points.back(), dir(points.size() - 2));
        return out;
    }

    class SolidBuilder {

    public:
        // Where the next solids go: a rotation or a reflection, and a translation.
        Matrix4 frame;
        // Their colour, and their uvs' scale (texture repeats per metre) and offset.
        Color colour{1.f, 1.f, 1.f};
        Vector2 uvScale{1.f, 1.f};
        Vector2 uvOffset;
        // For what is only seen from afar: boxes without bevels, and sheets without edges and slots. A part
        // that would have slots is darker by them.
        bool afar = false;

        // The sides of a box, as bits.
        enum Side : unsigned {
            Left = 1,  // -x
            Right = 2, // +x
            Below = 4, // -y
            Above = 8, // +y
            Back = 16, // -z
            Front = 32 // +z
        };

        // A box about `centre` with rounded-looking edges: the bevel's faces blend the normals of
        // the two sides. uvs are metres times uvScale, u along `grain` (0 x, 1 y, 2 z). The two ends
        // across the grain take a small piece of the texture, so its streaks do not show there.
        // The sides in `without`, which stand against something, are left open and have no bevel.
        void box(const Vector3& centre, const Vector3& size, float bevel = 0.f, int grain = 0, unsigned without = 0) {

            const std::array<float, 3> c{centre.x, centre.y, centre.z};
            const std::array<float, 3> h{size.x * 0.5f, size.y * 0.5f, size.z * 0.5f};
            const float r = afar ? 0.f : std::min({bevel, h[0] * 0.9f, h[1] * 0.9f, h[2] * 0.9f});
            const auto has = [&](int axis, bool far) { return !(without & 1u << (2 * axis + (far ? 1 : 0))); };

            // v[corner][axis]: the corner's vertex on the side facing along the axis.
            std::array<std::array<unsigned int, 3>, 8> v{};
            for (int corner = 0; corner < 8; ++corner) {
                for (int axis = 0; axis < 3; ++axis) {
                    if (!has(axis, (corner >> axis) & 1)) continue;
                    std::array<float, 3> p{}, n{};
                    for (int k = 0; k < 3; ++k) {
                        const bool far = (corner >> k) & 1;
                        const float sign = far ? 1.f : -1.f;
                        p[k] = c[k] + sign * (k == axis || !has(k, far) ? h[k] : h[k] - r);
                        n[k] = k == axis ? sign : 0.f;
                    }
                    const int along = axis == grain ? (grain + 1) % 3 : grain;
                    const int across = 3 - axis - along;
                    const float part = axis == grain ? 0.05f : 1.f;
                    v[corner][axis] = vertex({p[0], p[1], p[2]}, {n[0], n[1], n[2]}, p[along] * part, p[across] * part);
                }
            }
            for (int axis = 0; axis < 3; ++axis) {
                const int a = 1 << ((axis + 1) % 3), b = 1 << ((axis + 2) % 3), s = 1 << axis;
                for (const int side : {0, s}) {
                    if (has(axis, side != 0)) quad(v[side][axis], v[side | a][axis], v[side | a | b][axis], v[side | b][axis]);
                }
                if (r <= 0.f) continue;
                // The four edges that run along this axis.
                const int p = (axis + 1) % 3, q = (axis + 2) % 3;
                for (const int e : {0, a, b, a | b}) {
                    if (has(p, e & a) && has(q, e & b)) quad(v[e][p], v[e | s][p], v[e | s][q], v[e][q]);
                }
            }
            if (r > 0.f) {
                for (int corner = 0; corner < 8; ++corner) {
                    if (has(0, corner & 1) && has(1, corner & 2) && has(2, corner & 4)) triangle(v[corner][0], v[corner][1], v[corner][2]);
                }
            }
        }

        // A sheet `thickness` thick whose outer face follows `path`, extruded along y from y0 to y1,
        // both edges closed, and the ends but for those in `without`, Below or Above, where it goes on.
        void sheet(const SheetPath& path, float thickness, float y0, float y1, const std::vector<Slots>& slots = {}, unsigned without = 0) {

            const std::size_t n = path.points.size();
            const auto at = [&](std::size_t i, bool inner) {
                const float d = inner ? thickness : 0.f;
                return Vector2(path.points[i].x - path.normals[i].x * d, path.points[i].y - path.normals[i].y * d);
            };
            const Color whole = colour;
            float along = 0.f;
            for (std::size_t i = 0; i + 1 < n; ++i) {
                const float length = path.points[i].distanceTo(path.points[i + 1]);
                if (length <= 0.f) continue;
                const Slots* cut = nullptr;
                for (const auto& s : slots) {
                    if (path.straight.at(s.straight) == i) cut = &s;
                }
                const float light = afar && cut ? 1.f - kSlotShade * cut->width * cut->height / (cut->pitch * length) : 1.f;
                if (afar) cut = nullptr;
                for (const bool inner : {false, true}) {
                    if (light < 1.f) colour = inner ? whole : Color(whole.r * light, whole.g * light, whole.b * light);
                    const float sign = inner ? -1.f : 1.f;
                    const Vector2 a = at(i, inner), b = at(i + 1, inner);
                    const Vector3 na(path.normals[i].x * sign, 0, path.normals[i].y * sign);
                    const Vector3 nb(path.normals[i + 1].x * sign, 0, path.normals[i + 1].y * sign);
                    if (cut && !(inner && cut->oneWay)) {
                        slotted(a, b, na, y0, y1, *cut);
                        continue;
                    }
                    quad(vertex({a.x, y0, a.y}, na, y0, along), vertex({b.x, y0, b.y}, nb, y0, along + length),
                         vertex({b.x, y1, b.y}, nb, y1, along + length), vertex({a.x, y1, a.y}, na, y1, along));
                }
                if (cut) slotWalls(at(i, false), at(i + 1, false), at(i, true), at(i + 1, true), y0, y1, *cut);
                for (const float y : {y0, y1}) {
                    if (afar || without & (y == y0 ? Below : Above)) continue;
                    const Vector3 up(0, y == y0 ? -1.f : 1.f, 0);
                    const Vector2 a = at(i, false), b = at(i + 1, false), c = at(i + 1, true), d = at(i, true);
                    quad(vertex({a.x, y, a.y}, up, a.x, a.y), vertex({b.x, y, b.y}, up, b.x, b.y),
                         vertex({c.x, y, c.y}, up, c.x, c.y), vertex({d.x, y, d.y}, up, d.x, d.y));
                }
                along += length;
            }
            if (afar) return;
            for (const std::size_t i : {std::size_t{0}, n - 1}) {
                const Vector2 a = at(i, false), b = at(i, true);
                const float sign = i == 0 ? 1.f : -1.f;
                // The normal is the direction of travel, backwards at the start.
                const Vector3 edge(-path.normals[i].y * sign, 0, path.normals[i].x * sign);
                quad(vertex({a.x, y0, a.y}, edge, y0, 0), vertex({b.x, y0, b.y}, edge, y0, thickness),
                     vertex({b.x, y1, b.y}, edge, y1, thickness), vertex({a.x, y1, a.y}, edge, y1, 0));
            }
        }

        // An upright cylinder with flat sides (6 for a nut or a bolt head), closed on top only.
        void prism(const Vector3& foot, float radius, float height, int sides, bool smooth = false) {

            const auto ring = [&](int i) {
                const float a = math::TWO_PI * static_cast<float>(i) / static_cast<float>(sides);
                return Vector2(std::cos(a), std::sin(a));
            };
            const Vector3 up(0, 1, 0);
            const auto top = vertex({foot.x, foot.y + height, foot.z}, up, 0, 0);
            for (int i = 0; i < sides; ++i) {
                const auto a = ring(i), b = ring(i + 1);
                const Vector2 m((a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f);
                const float len = m.length();
                const Vector3 flat(m.x / len, 0, m.y / len);
                const Vector3 na = smooth ? Vector3(a.x, 0, a.y) : flat, nb = smooth ? Vector3(b.x, 0, b.y) : flat;
                const Vector3 pa(foot.x + a.x * radius, foot.y, foot.z + a.y * radius);
                const Vector3 pb(foot.x + b.x * radius, foot.y, foot.z + b.y * radius);
                const Vector3 ta(pa.x, foot.y + height, pa.z), tb(pb.x, foot.y + height, pb.z);
                quad(vertex(pa, na, 0, 0), vertex(pb, nb, radius, 0), vertex(tb, nb, radius, height), vertex(ta, na, 0, height));
                triangle(top, vertex(ta, up, a.x * radius, a.y * radius), vertex(tb, up, b.x * radius, b.y * radius));
            }
        }

        // A round bar along `path`, closed at both ends, with a radius for each point or one for all.
        // Its corners are as sharp as the path's. `tone`, one for each point, shades the colour.
        void tube(const std::vector<Vector3>& path, const std::vector<float>& radius, int sides, const std::vector<float>& tone = {}) {

            const std::size_t n = path.size();
            if (n < 2) return;
            const auto way = [&](std::size_t i, std::size_t k) {
                Vector3 d = path[k];
                return d.sub(path[i]).normalize();
            };
            const Color base = colour;
            const auto shade = [&](std::size_t i) {
                if (!tone.empty()) colour = Color(base.r * tone[i], base.g * tone[i], base.b * tone[i]);
            };
            const auto wide = [&](std::size_t i) { return radius[std::min(i, radius.size() - 1)]; };
            // A direction across the path that turns with it and does not twist about it.
            Vector3 along = way(0, 1);
            Vector3 u = std::abs(along.y) < 0.9f ? Vector3(0, 1, 0) : Vector3(0, 0, 1);
            std::vector<unsigned int> last;
            float length = 0.f;
            for (std::size_t i = 0; i < n; ++i) {
                if (i > 0) length += path[i].distanceTo(path[i - 1]);
                along = i == 0 ? way(0, 1) : i == n - 1 ? way(n - 2, n - 1) : way(i - 1, i).add(way(i, i + 1)).normalize();
                u.sub(Vector3(along).multiplyScalar(u.dot(along))).normalize();
                Vector3 v;
                v.crossVectors(along, u);
                shade(i);
                std::vector<unsigned int> ring;
                const auto spoke = [&](int k) {
                    const float a = math::TWO_PI * static_cast<float>(k) / static_cast<float>(sides);
                    return Vector3(u).multiplyScalar(std::cos(a)).add(Vector3(v).multiplyScalar(std::sin(a)));
                };
                const auto rim = [&](const Vector3& out) { return Vector3(path[i]).add(Vector3(out).multiplyScalar(wide(i))); };
                for (int k = 0; k <= sides; ++k) {
                    const Vector3 out = spoke(k);
                    ring.push_back(vertex(rim(out), out, length, math::TWO_PI * wide(i) * static_cast<float>(k) / static_cast<float>(sides)));
                }
                if (i > 0) {
                    for (int k = 0; k < sides; ++k) quad(last[k], last[k + 1], ring[k + 1], ring[k]);
                }
                if (i == 0 || i == n - 1) {
                    const Vector3 face = i == 0 ? Vector3(along).negate() : along;
                    const auto middle = vertex(path[i], face, 0, 0);
                    std::vector<unsigned int> flat;
                    for (int k = 0; k <= sides; ++k) {
                        const Vector3 out = spoke(k);
                        flat.push_back(vertex(rim(out), face, out.dot(u) * wide(i), out.dot(v) * wide(i)));
                    }
                    for (int k = 0; k < sides; ++k) triangle(middle, flat[k], flat[k + 1]);
                }
                last = std::move(ring);
            }
            colour = base;
        }

        // A section carried along frames as framesAlong() gives, closed at both ends. uvs are metres,
        // u along the bar and v round it.
        void sweep(const Section& outline, const std::vector<Matrix4>& path) {

            const std::size_t n = outline.points.size();
            std::vector<unsigned int> before, ring(n + 1);
            float along = 0.f;
            Vector3 last;
            for (std::size_t k = 0; k < path.size(); ++k) {
                Vector3 at;
                at.setFromMatrixPosition(path[k]);
                if (k > 0) along += at.distanceTo(last);
                last = at;
                float round = 0.f;
                for (std::size_t i = 0; i <= n; ++i) {
                    const auto& p = outline.points[i % n];
                    if (i > 0) round += p.distanceTo(outline.points[i - 1]);
                    Vector3 v(p.x, 0, p.y), normal(outline.normals[i % n].x, 0, outline.normals[i % n].y);
                    v.applyMatrix4(path[k]);
                    normal.transformDirection(path[k]);
                    ring[i] = vertex(v, normal, along, round);
                }
                if (k > 0) {
                    for (std::size_t i = 0; i < n; ++i) {
                        if (outline.points[i].distanceTo(outline.points[(i + 1) % n]) < 1e-7f) continue;
                        quad(before[i], before[i + 1], ring[i + 1], ring[i]);
                    }
                }
                before = ring;
            }
            std::vector<Vector2> contour;
            for (const auto& p : outline.points) {
                if (contour.empty() || p.distanceTo(contour.back()) > 1e-6f) contour.push_back(p);
            }
            while (contour.size() > 3 && contour.front().distanceTo(contour.back()) < 1e-6f) contour.pop_back();
            std::vector<std::vector<Vector2>> holes;
            const auto faces = shapeutils::triangulateShape(contour, holes);
            for (const bool end : {false, true}) {
                const auto& m = end ? path.back() : path.front();
                Vector3 normal(0, end ? 1.f : -1.f, 0);
                normal.transformDirection(m);
                std::vector<unsigned int> cap;
                for (const auto& p : contour) {
                    Vector3 v(p.x, 0, p.y);
                    cap.push_back(vertex(v.applyMatrix4(m), normal, p.x, p.y));
                }
                for (const auto& f : faces) triangle(cap[f[0]], cap[f[1]], cap[f[2]]);
            }
        }

        // A straight bar from a to b, its section's x along `side`.
        void bar(const Section& outline, const Vector3& a, const Vector3& b, const Vector3& side) {

            sweep(outline, framesAlong({a, b}, side));
        }

        // A flat rectangle with its own colour, spanned by two edges from `corner`; it faces `normal`.
        void patch(const Vector3& corner, const Vector3& u, const Vector3& v, const Vector3& normal) {

            const auto p = [&](float s, float t) {
                return Vector3(corner.x + u.x * s + v.x * t, corner.y + u.y * s + v.y * t, corner.z + u.z * s + v.z * t);
            };
            const float w = u.length(), h = v.length();
            quad(vertex(p(0, 0), normal, 0, 0), vertex(p(1, 0), normal, w, 0),
                 vertex(p(1, 1), normal, w, h), vertex(p(0, 1), normal, 0, h));
        }

        unsigned int vertex(Vector3 p, Vector3 n, float u, float v) {

            p.applyMatrix4(frame);
            n.transformDirection(frame);
            position_.insert(position_.end(), {p.x, p.y, p.z});
            normal_.insert(normal_.end(), {n.x, n.y, n.z});
            uv_.insert(uv_.end(), {u * uvScale.x + uvOffset.x, v * uvScale.y + uvOffset.y});
            colour_.insert(colour_.end(), {colour.r, colour.g, colour.b});
            return static_cast<unsigned int>(position_.size() / 3 - 1);
        }

        // Turned so it faces the way its vertices' normals do.
        void triangle(unsigned int a, unsigned int b, unsigned int c) {

            const auto read = [](const std::vector<float>& from, unsigned int i) {
                return Vector3(from[i * 3], from[i * 3 + 1], from[i * 3 + 2]);
            };
            const auto pa = read(position_, a);
            auto ab = read(position_, b), ac = read(position_, c);
            ab.sub(pa);
            ac.sub(pa);
            Vector3 face;
            face.crossVectors(ab, ac);
            auto n = read(normal_, a);
            n.add(read(normal_, b)).add(read(normal_, c));
            if (face.dot(n) < 0) std::swap(b, c);
            index_.insert(index_.end(), {a, b, c});
        }

        void quad(unsigned int a, unsigned int b, unsigned int c, unsigned int d) {

            triangle(a, b, c);
            triangle(a, c, d);
        }

        [[nodiscard]] bool empty() const { return index_.empty(); }

        [[nodiscard]] std::shared_ptr<BufferGeometry> build() const {

            auto g = std::make_shared<BufferGeometry>();
            g->setAttribute("position", FloatBufferAttribute::create(position_, 3));
            g->setAttribute("normal", FloatBufferAttribute::create(normal_, 3));
            g->setAttribute("uv", FloatBufferAttribute::create(uv_, 2));
            g->setAttribute("color", FloatBufferAttribute::create(colour_, 3));
            g->setIndex(index_);
            g->computeBoundingBox();
            g->computeBoundingSphere();
            return g;
        }

    private:
        // How much darker it is in a slot than on the face round it.
        static constexpr float kSlotShade = 0.8f;

        std::vector<float> position_, normal_, uv_, colour_;
        std::vector<unsigned int> index_;

        static int slotCount(float y0, float y1, const Slots& s) {

            const float room = (y1 - y0) - s.first - s.height;
            return room < 0 ? 0 : static_cast<int>(room / s.pitch) + 1;
        }

        // One face of a slotted strip from a to b. The strip's own edges stay undivided, so they
        // match the neighbouring faces.
        void slotted(const Vector2& a, const Vector2& b, const Vector3& n, float y0, float y1, const Slots& s) {

            const float length = a.distanceTo(b);
            const float t0 = 0.5f - 0.5f * s.width / length, t1 = 0.5f + 0.5f * s.width / length;
            const auto put = [&](float t, float y) {
                return vertex({a.x + (b.x - a.x) * t, y, a.y + (b.y - a.y) * t}, n, y, t * length);
            };
            std::vector<float> rows{y0};
            const int count = slotCount(y0, y1, s);
            for (int k = 0; k < count; ++k) {
                const float y = y0 + s.first + s.pitch * static_cast<float>(k);
                rows.push_back(y);
                rows.push_back(y + s.height);
            }
            rows.push_back(y1);

            std::vector<unsigned int> left, right;
            for (const float y : rows) {
                left.push_back(put(t0, y));
                right.push_back(put(t1, y));
            }
            // Between the slots.
            for (std::size_t k = 0; k + 1 < rows.size(); k += 2) quad(left[k], right[k], right[k + 1], left[k + 1]);
            // Beside them: a fan from each end of the undivided edge, meeting half way up.
            for (const bool second : {false, true}) {
                const auto& inner = second ? right : left;
                const auto low = put(second ? 1.f : 0.f, y0), high = put(second ? 1.f : 0.f, y1);
                const std::size_t half = inner.size() / 2;
                for (std::size_t k = 0; k + 1 < inner.size(); ++k) triangle(k < half ? low : high, inner[k], inner[k + 1]);
                triangle(low, inner[half], high);
            }
        }

        void slotWalls(const Vector2& a, const Vector2& b, const Vector2& innerA, const Vector2& innerB,
                       float y0, float y1, const Slots& s) {

            const float length = a.distanceTo(b);
            const Vector3 across((b.x - a.x) / length, 0, (b.y - a.y) / length);
            const auto on = [&](const Vector2& p, const Vector2& q, float t, float y) {
                return Vector3(p.x + (q.x - p.x) * t, y, p.y + (q.y - p.y) * t);
            };
            const float t0 = 0.5f - 0.5f * s.width / length, t1 = 0.5f + 0.5f * s.width / length;
            const int count = slotCount(y0, y1, s);
            for (int k = 0; k < count; ++k) {
                const float low = y0 + s.first + s.pitch * static_cast<float>(k), high = low + s.height;
                const auto wall = [&](float ta, float ya, float tb, float yb, const Vector3& n) {
                    quad(vertex(on(a, b, ta, ya), n, 0, 0), vertex(on(a, b, tb, yb), n, 0, 0),
                         vertex(on(innerA, innerB, tb, yb), n, 0, 0), vertex(on(innerA, innerB, ta, ya), n, 0, 0));
                };
                wall(t0, low, t0, high, across);
                wall(t1, low, t1, high, {-across.x, 0, -across.z});
                wall(t0, low, t1, low, {0, 1, 0});
                wall(t0, high, t1, high, {0, -1, 0});
            }
        }
    };

}// namespace threepp::industrial::build

#endif//THREEPP_INDUSTRIAL_SOLIDBUILDER_HPP
