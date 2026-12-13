// How far apart two convex solids are, and where they are nearest.
//
// A solid is the convex hull of some points, grown by a radius: one point is a
// sphere, two a capsule, eight a box, and the vertices of any mesh its hull. One
// routine (Gilbert, Johnson and Keerthi's) then does for every pair of them.
// Header-only, no dependencies.

#ifndef THREEPP_KINEMATICS_CONVEXDISTANCE_HPP
#define THREEPP_KINEMATICS_CONVEXDISTANCE_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/kinematics/InverseKinematics.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector3.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace threepp {

    struct ConvexShape {

        std::vector<Vector3> points;
        float radius = 0.f;

        static ConvexShape sphere(float radius) {
            return {{Vector3()}, radius};
        }

        static ConvexShape capsule(const Vector3& from, const Vector3& to, float radius) {
            return {{from, to}, radius};
        }

        // Centred on the origin, with the given length along each axis.
        static ConvexShape box(const Vector3& size) {
            ConvexShape s;
            for (int i = 0; i < 8; ++i) {
                s.points.emplace_back((i & 1 ? .5f : -.5f) * size.x, (i & 2 ? .5f : -.5f) * size.y,
                                      (i & 4 ? .5f : -.5f) * size.z);
            }
            return s;
        }

        // The hull of any number of points. No more than about a hundred are kept;
        // what that shaves off is put back as a radius, so the shape always holds
        // all of them.
        static ConvexShape hull(const std::vector<Vector3>& points);

        // The hull of a geometry's vertices, moved by `transform` (which may scale).
        static ConvexShape hull(const BufferGeometry& geometry, const Matrix4& transform = {}) {
            std::vector<Vector3> points;
            if (const auto position = geometry.getAttribute<float>("position")) {
                for (int i = 0; i < static_cast<int>(position->count()); ++i) {
                    points.emplace_back(position->getX(i), position->getY(i), position->getZ(i));
                    points.back().applyMatrix4(transform);
                }
            }
            return hull(points);
        }
    };

    namespace detail {

        inline IkVector ikMinus(const IkVector& a, const IkVector& b) {
            return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
        }

        // Where two solids are nearest each other.
        struct ConvexGap {
            double distance = 0.0;// between the surfaces; below zero when they overlap
            IkVector normal{};    // from the second solid toward the first, of unit length
            IkVector onFirst{};
            IkVector onSecond{};
        };

        // The part of a simplex nearest the origin: `n` corners and their weights.
        // `difference` is a corner of the Minkowski difference, made of the point
        // `a` of the first solid and `b` of the second.
        struct GjkSimplex {
            struct Corner {
                IkVector difference, a, b;
            };
            std::array<Corner, 4> corner;
            std::array<double, 4> weight{};
            int n = 0;

            [[nodiscard]] IkVector nearest() const {
                IkVector v{};
                for (int k = 0; k < n; ++k) {
                    for (int i = 0; i < 3; ++i) v[i] += weight[k] * corner[k].difference[i];
                }
                return v;
            }

            void keep(std::initializer_list<std::pair<int, double>> parts) {
                const auto all = corner;
                n = 0;
                for (const auto& [k, w] : parts) {
                    corner[n] = all[k];
                    weight[n++] = w;
                }
            }

            void reduceLine() {
                const auto& a = corner[0].difference;
                const auto ab = ikMinus(corner[1].difference, a);
                const double length2 = ikDot(ab, ab);
                const double t = length2 > 0.0 ? -ikDot(a, ab) / length2 : 0.0;
                if (t <= 0.0) return keep({{0, 1.0}});
                if (t >= 1.0) return keep({{1, 1.0}});
                keep({{0, 1.0 - t}, {1, t}});
            }

            // The regions round a triangle, after Ericson's Real-Time Collision
            // Detection, 5.1.5, for the origin.
            void reduceTriangle() {
                const auto &a = corner[0].difference, &b = corner[1].difference, &c = corner[2].difference;
                const auto ab = ikMinus(b, a), ac = ikMinus(c, a);
                const double d1 = -ikDot(ab, a), d2 = -ikDot(ac, a);
                if (d1 <= 0.0 && d2 <= 0.0) return keep({{0, 1.0}});
                const double d3 = -ikDot(ab, b), d4 = -ikDot(ac, b);
                if (d3 >= 0.0 && d4 <= d3) return keep({{1, 1.0}});
                const double vc = d1 * d4 - d3 * d2;
                if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
                    const double t = d1 / (d1 - d3);
                    return keep({{0, 1.0 - t}, {1, t}});
                }
                const double d5 = -ikDot(ab, c), d6 = -ikDot(ac, c);
                if (d6 >= 0.0 && d5 <= d6) return keep({{2, 1.0}});
                const double vb = d5 * d2 - d1 * d6;
                if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
                    const double t = d2 / (d2 - d6);
                    return keep({{0, 1.0 - t}, {2, t}});
                }
                const double va = d3 * d6 - d5 * d4;
                if (va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0) {
                    const double t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                    return keep({{1, 1.0 - t}, {2, t}});
                }
                const double sum = va + vb + vc;
                keep({{0, va / sum}, {1, vb / sum}, {2, vc / sum}});
            }

            // False when the origin is inside.
            bool reduceTetrahedron() {
                static constexpr int faces[4][4] = {{0, 1, 2, 3}, {0, 1, 3, 2}, {0, 2, 3, 1}, {1, 2, 3, 0}};
                GjkSimplex best;
                double least = std::numeric_limits<double>::infinity();
                for (const auto& f : faces) {
                    const auto& a = corner[f[0]].difference;
                    const auto n3 = ikCross(ikMinus(corner[f[1]].difference, a), ikMinus(corner[f[2]].difference, a));
                    const double origin = -ikDot(n3, a);
                    const double opposite = ikDot(n3, ikMinus(corner[f[3]].difference, a));
                    if (origin * opposite > 0.0) continue;// this face has it on the inner side
                    GjkSimplex s;
                    s.n = 3;
                    for (int k = 0; k < 3; ++k) s.corner[k] = corner[f[k]];
                    s.reduceTriangle();
                    const auto v = s.nearest();
                    if (const double d = ikDot(v, v); d < least) {
                        least = d;
                        best = s;
                    }
                }
                if (best.n == 0) return false;
                *this = best;
                return true;
            }
        };

        // The point of a shape furthest along `direction`, both in the frame the
        // shape stands in.
        inline IkVector convexSupport(const ConvexShape& shape, const IkFrame& frame, const IkVector& direction) {
            const float x = static_cast<float>(ikDot(frame.axes[0], direction));
            const float y = static_cast<float>(ikDot(frame.axes[1], direction));
            const float z = static_cast<float>(ikDot(frame.axes[2], direction));
            const Vector3* found = shape.points.data();
            float most = -std::numeric_limits<float>::infinity();
            for (const auto& p : shape.points) {
                const float d = p.x * x + p.y * y + p.z * z;
                if (d > most) {
                    most = d;
                    found = &p;
                }
            }
            auto r = frame.direction({found->x, found->y, found->z});
            for (int i = 0; i < 3; ++i) r[i] += frame.origin[i];
            return r;
        }

        // `guess` is the normal found last time for the same pair, which is where
        // the search starts, and is updated. The frames may turn and move the
        // shapes but not scale them.
        inline ConvexGap convexDistance(const ConvexShape& first, const IkFrame& f1,
                                        const ConvexShape& second, const IkFrame& f2, IkVector& guess) {

            ConvexGap gap;
            if (first.points.empty() || second.points.empty()) {
                gap.distance = std::numeric_limits<double>::infinity();
                return gap;
            }

            if (ikDot(guess, guess) == 0.0) guess = ikMinus(f1.origin, f2.origin);
            if (ikDot(guess, guess) == 0.0) guess = {0, 0, 1};

            GjkSimplex s;
            auto v = guess;
            bool apart = true;
            for (int round = 0; round < 60; ++round) {

                GjkSimplex::Corner c;
                c.a = convexSupport(first, f1, {-v[0], -v[1], -v[2]});
                c.b = convexSupport(second, f2, v);
                c.difference = ikMinus(c.a, c.b);

                // No further that way than where the simplex already reaches.
                if (s.n > 0) {
                    const double vv = ikDot(v, v);
                    if (vv - ikDot(v, c.difference) <= 1e-7 * vv) break;
                    const auto same = [&](const auto& k) { return k.difference == c.difference; };
                    if (std::any_of(s.corner.begin(), s.corner.begin() + s.n, same)) break;
                }

                s.corner[s.n++] = c;
                if (s.n == 1) s.weight[0] = 1.0;
                if (s.n == 2) s.reduceLine();
                if (s.n == 3) s.reduceTriangle();
                if (s.n == 4 && !s.reduceTetrahedron()) {
                    apart = false;
                    break;
                }
                v = s.nearest();
                if (ikDot(v, v) < 1e-16) {
                    apart = false;
                    break;
                }
            }

            // Two hulls that overlap have no nearest points. The way they last came
            // apart is the best guess at the way out.
            const double core = apart ? std::sqrt(ikDot(v, v)) : 0.0;
            if (apart) guess = v;
            gap.normal = ikUnit(guess);
            for (int k = 0; k < s.n; ++k) {
                for (int i = 0; i < 3; ++i) {
                    gap.onFirst[i] += s.weight[k] * s.corner[k].a[i];
                    gap.onSecond[i] += s.weight[k] * s.corner[k].b[i];
                }
            }
            for (int i = 0; i < 3; ++i) {
                gap.onFirst[i] -= first.radius * gap.normal[i];
                gap.onSecond[i] += second.radius * gap.normal[i];
            }
            gap.distance = core - first.radius - second.radius;
            return gap;
        }

    }// namespace detail

    inline ConvexShape ConvexShape::hull(const std::vector<Vector3>& points) {

        // The points furthest out along directions spread evenly over a sphere.
        const auto extremes = [](const std::vector<Vector3>& from, int directions) {
            std::vector<char> kept(from.size(), 0);
            for (int i = 0; i < directions; ++i) {
                const float z = 1.f - (2.f * static_cast<float>(i) + 1.f) / static_cast<float>(directions);
                const float r = std::sqrt(1.f - z * z);
                const float a = 2.39996323f * static_cast<float>(i);
                const float x = r * std::cos(a), y = r * std::sin(a);
                size_t found = 0;
                float most = -std::numeric_limits<float>::infinity();
                for (size_t k = 0; k < from.size(); ++k) {
                    const float d = from[k].x * x + from[k].y * y + from[k].z * z;
                    if (d > most) {
                        most = d;
                        found = k;
                    }
                }
                kept[found] = 1;
            }
            std::vector<Vector3> out;
            for (size_t k = 0; k < from.size(); ++k) {
                if (kept[k]) out.push_back(from[k]);
            }
            return out;
        };

        ConvexShape shape;
        if (points.empty()) return shape;
        const auto fine = extremes(points, 1000);
        shape.points = extremes(fine, 100);

        double outside = 0.0;
        for (const auto& p : fine) {
            detail::IkVector guess{};
            outside = std::max(outside, detail::convexDistance({{p}, 0.f}, {}, shape, {}, guess).distance);
        }
        shape.radius = static_cast<float>(outside);
        return shape;
    }

}// namespace threepp

#endif//THREEPP_KINEMATICS_CONVEXDISTANCE_HPP
