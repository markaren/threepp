// Lays one piece of a surface flat (see extras/geometry/Unwrap.hpp).
//
// First guess: the map that keeps angles and leaves the rim as long as it is (Sawhney and Crane 2017, "Boundary First
// Flattening"). Then the stretch is spread as evenly as it can be, by lowering the symmetric Dirichlet energy, which
// grows without bound before a triangle is turned over, so none ever is (Smith and Schaefer 2015).
//
// Two kinds of steps take turns. One moves everything at once: a quasi-Newton step that starts from the surface's own
// Laplacian (Liu, Bouaziz and Kavan 2017), in which every now and then each triangle is given the stiffness it has by
// then (Rabinovich et al. 2017, "Scalable Locally Injective Mappings"). The other moves one vertex after the other to
// where its own triangles are stretched the least, which evens out at once what the first is slow at.
//
// Where the guess has turned some over, the same energy with a softer bound turns them back (Garanzha et al. 2021,
// "Foldover-free maps in 50 lines of code").

#ifndef THREEPP_UNWRAP_FLATTEN_HPP
#define THREEPP_UNWRAP_FLATTEN_HPP

#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <numbers>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace threepp::unwrapping {

    struct Point2 {
        double x = 0, y = 0;
        Point2 operator+(const Point2& o) const { return {x + o.x, y + o.y}; }
        Point2 operator-(const Point2& o) const { return {x - o.x, y - o.y}; }
        Point2 operator*(double s) const { return {x * s, y * s}; }
    };
    inline double dot(const Point2& a, const Point2& b) { return a.x * b.x + a.y * b.y; }
    inline double cross(const Point2& a, const Point2& b) { return a.x * b.y - a.y * b.x; }

    struct Point3 {
        double x = 0, y = 0, z = 0;
        Point3 operator+(const Point3& o) const { return {x + o.x, y + o.y, z + o.z}; }
        Point3 operator-(const Point3& o) const { return {x - o.x, y - o.y, z - o.z}; }
        Point3 operator*(double s) const { return {x * s, y * s, z * s}; }
        [[nodiscard]] double operator[](int axis) const { return axis == 0 ? x : axis == 1 ? y : z; }
    };
    inline double dot(const Point3& a, const Point3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
    inline Point3 cross(const Point3& a, const Point3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
    inline double length(const Point3& a) { return std::sqrt(dot(a, a)); }

    using Tri = std::array<int, 3>;

    // A sheet with one rim, in vertices of its own.
    struct Sheet {
        std::vector<Point3> at;
        std::vector<Point3> eased;// the same without its wrinkles, for the first guess
        std::vector<Tri> triangles;
        std::size_t real = 0;// from here on they only close holes
        std::size_t own = 0; // from here on vertices are only the middles of holes
        std::vector<int> rim;// in order, the sheet on its left
    };

    // The graph Laplacian of a sheet's triangles, each side weighed by the angles across from it.
    struct Laplacian {
        std::vector<int> start, to;
        std::vector<double> weight, sum;

        // `stiff`: how much more each triangle counts than it would by itself.
        Laplacian(const std::vector<Point3>& at, const std::vector<Tri>& triangles, const std::vector<double>& stiff = {}) {
            const std::size_t n = at.size();
            std::vector<std::vector<std::pair<int, double>>> row(n);
            for (std::size_t i = 0; i < triangles.size(); ++i) {
                const auto& t = triangles[i];
                const double times = stiff.empty() ? 1. : stiff[i];
                for (std::size_t k = 0; k < 3; ++k) {
                    const int a = t[k], b = t[(k + 1) % 3], c = t[(k + 2) % 3];
                    const Point3 u = at[static_cast<std::size_t>(a)] - at[static_cast<std::size_t>(c)], v = at[static_cast<std::size_t>(b)] - at[static_cast<std::size_t>(c)];
                    // Kept above nothing: it stays solvable whatever the triangles are like.
                    const double w = times * 0.5 * std::clamp(dot(u, v) / std::max(length(cross(u, v)), 1e-30), 0.02, 20.);
                    row[static_cast<std::size_t>(a)].emplace_back(b, w);
                    row[static_cast<std::size_t>(b)].emplace_back(a, w);
                }
            }
            start.reserve(n + 1);
            start.push_back(0);
            sum.assign(n, 0.);
            for (std::size_t i = 0; i < n; ++i) {
                auto& r = row[i];
                std::sort(r.begin(), r.end());
                for (std::size_t j = 0; j < r.size(); ++j) {
                    if (j > 0 && r[j].first == r[j - 1].first) weight.back() += r[j].second;
                    else {
                        to.push_back(r[j].first);
                        weight.push_back(r[j].second);
                    }
                    sum[i] += r[j].second;
                }
                start.push_back(static_cast<int>(to.size()));
            }
        }
    };

    // Solves with the Laplacian where some vertices are held in place.
    class Solver {

    public:
        // `held`: 1 for each vertex that is. At least one must be.
        Solver(const Laplacian& l, const std::vector<Point3>& at, const std::vector<char>& held) {
            number_.assign(at.size(), -1);
            order_.reserve(at.size());
            std::vector<int> all;
            for (std::size_t i = 0; i < at.size(); ++i)
                if (!held[i]) all.push_back(static_cast<int>(i));
            side_.assign(at.size(), -1);
            dissect(l, at, all.data(), all.data() + all.size());
            side_ = {};
            for (std::size_t i = 0; i < order_.size(); ++i) number_[static_cast<std::size_t>(order_[i])] = static_cast<int>(i);
            plan(l);
            factor(l);
        }

        // In: what each vertex is to get; out: where that puts it. Those held stay as they are.
        void solve(std::vector<Point2>& b) const {
            const std::size_t n = order_.size();
            std::vector<Point2> x(n);
            for (std::size_t i = 0; i < n; ++i) x[i] = b[static_cast<std::size_t>(order_[i])];
            for (std::size_t j = 0; j < n; ++j) {
                x[j] = x[j] * (1. / value_[column_[j]]);
                for (std::size_t p = column_[j] + 1; p < column_[j + 1]; ++p) x[static_cast<std::size_t>(row_[p])] = x[static_cast<std::size_t>(row_[p])] - x[j] * value_[p];
            }
            for (std::size_t j = n; j-- > 0;) {
                for (std::size_t p = column_[j] + 1; p < column_[j + 1]; ++p) x[j] = x[j] - x[static_cast<std::size_t>(row_[p])] * value_[p];
                x[j] = x[j] * (1. / value_[column_[j]]);
            }
            for (std::size_t i = 0; i < n; ++i) b[static_cast<std::size_t>(order_[i])] = x[i];
        }

    private:
        std::vector<int> order_, number_, side_, row_;
        std::vector<std::size_t> column_;
        std::vector<double> value_;

        // Halves the vertices again and again, those between the halves last, so that little fills in.
        void dissect(const Laplacian& l, const std::vector<Point3>& at, int* from, int* end) {
            const auto n = end - from;
            if (n <= 24) {
                order_.insert(order_.end(), from, end);
                return;
            }
            Point3 low = at[static_cast<std::size_t>(*from)], high = low;
            for (const int* v = from; v != end; ++v) {
                const Point3& p = at[static_cast<std::size_t>(*v)];
                low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
                high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
            }
            const Point3 size = high - low;
            const int axis = size.x >= size.y && size.x >= size.z ? 0 : size.y >= size.z ? 1 : 2;
            int* middle = from + n / 2;
            std::nth_element(from, middle, end, [&](int a, int b) {
                const double p = at[static_cast<std::size_t>(a)][axis], q = at[static_cast<std::size_t>(b)][axis];
                return p != q ? p < q : a < b;
            });
            const int mark = *middle;
            for (const int* v = middle; v != end; ++v) side_[static_cast<std::size_t>(*v)] = mark;
            for (const int* v = from; v != middle; ++v) side_[static_cast<std::size_t>(*v)] = -1;
            int* between = std::stable_partition(from, middle, [&](int v) {
                for (int e = l.start[static_cast<std::size_t>(v)]; e < l.start[static_cast<std::size_t>(v) + 1]; ++e)
                    if (side_[static_cast<std::size_t>(l.to[static_cast<std::size_t>(e)])] == mark) return false;
                return true;
            });
            const std::vector<int> last(between, middle);
            dissect(l, at, middle, end);
            dissect(l, at, from, between);
            order_.insert(order_.end(), last.begin(), last.end());
        }

        std::vector<int> parent_;

        template<class Fn>
        void lower(const Laplacian& l, std::size_t k, const Fn& fn) const {
            const auto v = static_cast<std::size_t>(order_[k]);
            for (int e = l.start[v]; e < l.start[v + 1]; ++e)
                if (const int i = number_[static_cast<std::size_t>(l.to[static_cast<std::size_t>(e)])]; i >= 0 && i < static_cast<int>(k)) fn(i, l.weight[static_cast<std::size_t>(e)]);
        }

        // What row k is made of, in the order to take it in: the end of `stack` from what this returns.
        std::size_t reach(const Laplacian& l, std::size_t k, std::vector<int>& seen, std::vector<int>& stack) const {
            std::size_t top = order_.size();
            seen[k] = static_cast<int>(k);
            lower(l, k, [&](int i, double) {
                std::size_t len = 0;
                for (; seen[static_cast<std::size_t>(i)] != static_cast<int>(k); i = parent_[static_cast<std::size_t>(i)]) {
                    stack[len++] = i;
                    seen[static_cast<std::size_t>(i)] = static_cast<int>(k);
                }
                while (len > 0) stack[--top] = stack[--len];
            });
            return top;
        }

        // Finds out where there will be something (Davis 2006, "Direct Methods for Sparse Linear Systems").
        void plan(const Laplacian& l) {
            const std::size_t n = order_.size();
            parent_.assign(n, -1);
            std::vector<int> root(n, -1);
            for (std::size_t k = 0; k < n; ++k)
                lower(l, k, [&](int i, double) {
                    while (i != -1 && i < static_cast<int>(k)) {
                        const int next = root[static_cast<std::size_t>(i)];
                        root[static_cast<std::size_t>(i)] = static_cast<int>(k);
                        if (next == -1) parent_[static_cast<std::size_t>(i)] = static_cast<int>(k);
                        i = next;
                    }
                });
            std::vector<int> seen(n, -1), stack(n);
            std::vector<std::size_t> count(n, 1);
            for (std::size_t k = 0; k < n; ++k)
                for (std::size_t p = reach(l, k, seen, stack); p < n; ++p) ++count[static_cast<std::size_t>(stack[p])];
            column_.assign(n + 1, 0);
            for (std::size_t k = 0; k < n; ++k) column_[k + 1] = column_[k] + count[k];
            row_.resize(column_[n]);
            value_.resize(column_[n]);
        }

    public:
        // The same again for other weights. Cholesky, a row at a time.
        void factor(const Laplacian& l) {
            const std::size_t n = order_.size();
            std::vector<std::size_t> next(column_.begin(), column_.end() - 1);
            std::vector<int> seen(n, -1), stack(n);
            std::vector<double> x(n, 0.);
            for (std::size_t k = 0; k < n; ++k) {
                const std::size_t top = reach(l, k, seen, stack);
                double d = l.sum[static_cast<std::size_t>(order_[k])];
                const double whole = d;
                lower(l, k, [&](int i, double w) { x[static_cast<std::size_t>(i)] = -w; });
                for (std::size_t p = top; p < n; ++p) {
                    const auto i = static_cast<std::size_t>(stack[p]);
                    const double v = x[i] / value_[column_[i]];
                    x[i] = 0.;
                    for (std::size_t q = column_[i] + 1; q < next[i]; ++q) x[static_cast<std::size_t>(row_[q])] -= value_[q] * v;
                    d -= v * v;
                    row_[next[i]] = static_cast<int>(k);
                    value_[next[i]++] = v;
                }
                row_[next[k]] = static_cast<int>(k);
                value_[next[k]++] = std::sqrt(std::max(d, 1e-12 * whole));
            }
        }
    };

    // A vertex that has to stay on the outer side of a line, by at least `gap`.
    struct Apart {
        int vertex, a, b;// the line runs from a to b
        double along;    // where on it, 0..1
        Point2 out;
        double gap;
        double weight = 10.;
    };

    // How each triangle has been stretched, against the surface itself.
    class Stretch {

    public:
        // `local`: vertices are to be moved one at a time as well.
        explicit Stretch(const Sheet& s, bool local = false): sheet_(s) {
            rest_.reserve(s.triangles.size());
            double whole = 0;
            for (std::size_t i = 0; i < s.triangles.size(); ++i) {
                const auto& t = s.triangles[i];
                const Point3 a = s.at[static_cast<std::size_t>(t[1])] - s.at[static_cast<std::size_t>(t[0])], b = s.at[static_cast<std::size_t>(t[2])] - s.at[static_cast<std::size_t>(t[0])];
                Rest r;
                const double along = length(a);
                const double twice = length(cross(a, b));
                r.area = 0.5 * twice;
                if (along > 0. && twice > 1e-6 * std::max(dot(a, a), dot(b, b))) {
                    r.a = 1. / along;
                    r.c = along / twice;
                    r.b = -dot(a, b) / along * r.a * r.c;
                } else {
                    r.area = 0.;// nothing to stretch
                }
                if (i >= s.real) r.area *= 1e-3;
                whole += r.area;
                rest_.push_back(r);
            }
            whole_ = std::max(whole, 1e-300);
            if (local) gather();
        }

        [[nodiscard]] bool local() const { return !start_.empty(); }

        // The triangles about a vertex, those without area left out.
        [[nodiscard]] std::span<const int> about(int v) const {
            const auto i = static_cast<std::size_t>(v);
            return {about_.data() + start_[i], about_.data() + start_[i + 1]};
        }

        [[nodiscard]] double area(std::size_t i) const { return rest_[i].area; }

        // The most and the least any direction in it has been stretched.
        [[nodiscard]] std::pair<double, double> of(std::size_t i, const std::vector<Point2>& uv) const {
            const auto [p, q] = map(i, uv);
            const double e = dot(p, p), g = dot(q, q), f = dot(p, q), r = std::sqrt(std::max(0.25 * (e - g) * (e - g) + f * f, 0.));
            return {std::sqrt(0.5 * (e + g) + r), std::sqrt(std::max(0.5 * (e + g) - r, 0.))};
        }

        // What is left of the area of the triangle that lost the most of it, below zero if it is turned over.
        [[nodiscard]] double least(const std::vector<Point2>& uv) const {
            double l = 1.;
            for (std::size_t i = 0; i < rest_.size(); ++i) {
                if (rest_[i].area == 0.) continue;
                const auto [p, q] = map(i, uv);
                const double det = cross(p, q);
                l = det < l ? det : l;
                if (det != det) return -1e300;
            }
            return l;
        }

        // What of a triangle's area counts as left: with `soft` never quite nothing. `slope`: how that goes with the area.
        static double kept(double det, double soft, double& slope) {
            if (soft <= 0.) return det;
            const double r = std::sqrt(soft * soft + det * det);
            slope = 0.5 * (1. + det / r);
            return det > 0. ? 0.5 * (det + r) : 0.5 * soft * soft / (r - det);
        }

        // Of one triangle: its energy, 0 where it isn't stretched at all, and how that rises with its second and third corner.
        // `soft` lets it be turned over, at a price.
        double energy(std::size_t i, const std::vector<Point2>& uv, double soft, Point2& g1, Point2& g2) const {
            const Rest& r = rest_[i];
            const auto [p, q] = map(i, uv);
            double slope = 1.;
            const double det = kept(cross(p, q), soft, slope);
            if (!(det > 0.)) return 1e300;
            const double size = dot(p, p) + dot(q, q), back = 1. / (det * det), w = r.area / (4. * whole_);
            // With the bound gone, all of it could shrink to a point: that must cost something still.
            const double keep = soft > 0. ? 0.1 : 0.;
            const double u = 2. * w * (1. + back), v = (2. * w * size * back / det - 8. * keep * w * (det - back / det)) * slope;
            const Point2 gp{u * p.x - v * q.y, u * p.y + v * q.x}, gq{u * q.x + v * p.y, u * q.y - v * p.x};
            g1 = gp * r.a + gq * r.b, g2 = gq * r.c;
            return w * (size * (1. + back) + 4. * keep * (det * det + back - 2.));
        }

        // Of all of them: 1 where nothing is stretched.
        double energy(const std::vector<Point2>& uv, std::vector<Point2>& rise, double soft) const {
            constexpr int kBlock = 2048;// the sum is taken block by block, so that it is the same on any number of threads
            const auto blocks = static_cast<int>((rest_.size() + kBlock - 1) / kBlock);
            std::vector<double> sums(static_cast<std::size_t>(blocks), 0.);
            rises_.resize(rest_.size());
            ThreadPool::shared().parallelFor(0, blocks, [&](int b) {
                const std::size_t end = std::min(rest_.size(), static_cast<std::size_t>(b + 1) * kBlock);
                double& sum = sums[static_cast<std::size_t>(b)];
                for (std::size_t i = static_cast<std::size_t>(b) * kBlock; i < end; ++i) {
                    rises_[i] = {};
                    if (rest_[i].area == 0.) continue;
                    const double e = energy(i, uv, soft, rises_[i][0], rises_[i][1]);
                    if (e >= 1e300) {
                        sum = e;
                        return;
                    }
                    sum += e;
                } }, 4);
            double sum = 0;
            for (const double b : sums) {
                if (b >= 1e300) return b;
                sum += b;
            }
            std::fill(rise.begin(), rise.end(), Point2{});
            for (std::size_t i = 0; i < rest_.size(); ++i) {
                const auto& t = sheet_.triangles[i];
                const auto& [g1, g2] = rises_[i];
                auto &a = rise[static_cast<std::size_t>(t[0])], &b = rise[static_cast<std::size_t>(t[1])], &c = rise[static_cast<std::size_t>(t[2])];
                a = a - g1 - g2, b = b + g1, c = c + g2;
            }
            return sum;
        }

        // Moves one vertex to where the triangles about it are stretched the least, by a step of Newton's.
        void nudge(std::vector<Point2>& uv, int vertex, double soft) const {
            const auto look = [&](Point2& rise) {
                double sum = 0;
                rise = {};
                for (const int i : about(vertex)) {
                    Point2 g1, g2;
                    sum += energy(static_cast<std::size_t>(i), uv, soft, g1, g2);
                    const auto& t = sheet_.triangles[static_cast<std::size_t>(i)];
                    rise = t[0] == vertex ? rise - g1 - g2 : t[1] == vertex ? rise + g1 : rise + g2;
                }
                return sum;
            };
            const auto v = static_cast<std::size_t>(vertex);
            const Point2 at = uv[v];
            Point2 g, gx, gy;
            const double e = look(g);
            double size = 0;
            for (const int i : about(vertex)) size = std::max(size, area(static_cast<std::size_t>(i)));
            const double h = 1e-4 * std::sqrt(size);
            uv[v] = {at.x + h, at.y}, look(gx);
            uv[v] = {at.x, at.y + h}, look(gy);
            uv[v] = at;
            double xx = (gx.x - g.x) / h, yy = (gy.y - g.y) / h, xy = 0.5 * ((gx.y - g.y) + (gy.x - g.x)) / h;
            const double middle = 0.5 * (xx + yy), away = std::sqrt(0.25 * (xx - yy) * (xx - yy) + xy * xy);
            if (const double low = middle - away, high = middle + away; low < 1e-3 * std::abs(high)) {// so that it always leads down
                const double add = 1e-3 * std::abs(high) - low;
                xx += add, yy += add;
            }
            const double det = xx * yy - xy * xy;
            const Point2 way{-(yy * g.x - xy * g.y) / det, -(xx * g.y - xy * g.x) / det};
            if (!(dot(way, g) < 0.)) return;
            double step = 1.;
            for (int tries = 0; tries < 16; ++tries, step *= 0.5) {
                Point2 ignored;
                uv[v] = at + way * step;
                if (look(ignored) < e) return;
            }
            uv[v] = at;
        }

        // Every vertex but those that are held, `times` over: those of one colour, no two of which have a triangle in common,
        // at the same time. It evens out what is uneven close by at once, and what is far across it hardly at all.
        void sweep(std::vector<Point2>& uv, double soft, int times, const std::vector<char>& held = {}) const {
            for (int time = 0; time < times; ++time)
                for (const auto& some : colours_)
                    ThreadPool::shared().parallelFor(
                            0, static_cast<int>(some.size()), [&](int k) {
                                if (const int v = some[static_cast<std::size_t>(k)]; held.empty() || !held[static_cast<std::size_t>(v)]) nudge(uv, v, soft); }, 256);
        }

        [[nodiscard]] double left(std::size_t i, const std::vector<Point2>& uv) const {
            const auto [p, q] = map(i, uv);
            return cross(p, q);
        }

        // What it costs that vertices are where they mustn't be.
        double pushed(const std::vector<Point2>& uv, const std::vector<Apart>& apart, std::vector<Point2>& rise) const {
            double sum = 0;
            for (const auto& p : apart) {
                auto &v = rise[static_cast<std::size_t>(p.vertex)], &a = rise[static_cast<std::size_t>(p.a)], &b = rise[static_cast<std::size_t>(p.b)];
                const Point2 on = uv[static_cast<std::size_t>(p.a)] * (1. - p.along) + uv[static_cast<std::size_t>(p.b)] * p.along;
                const double short_by = p.gap - dot(p.out, uv[static_cast<std::size_t>(p.vertex)] - on);
                if (short_by <= 0.) continue;
                const double w = p.weight / whole_;
                sum += w * short_by * short_by;
                const Point2 g = p.out * (2. * w * short_by);
                v = v - g, a = a + g * (1. - p.along), b = b + g * p.along;
            }
            return sum;
        }

        // How far it can go this way before a triangle has no area left.
        [[nodiscard]] double room(const std::vector<Point2>& uv, const std::vector<Point2>& way) const {
            double least = 1e300;
            for (std::size_t i = 0; i < rest_.size(); ++i) {
                if (rest_[i].area == 0.) continue;
                const auto& t = sheet_.triangles[i];
                const auto side = [&](const std::vector<Point2>& v, std::size_t k) { return v[static_cast<std::size_t>(t[k])] - v[static_cast<std::size_t>(t[0])]; };
                const Point2 p = side(uv, 1), q = side(uv, 2), dp = side(way, 1), dq = side(way, 2);
                const double a = cross(dp, dq), b = cross(dp, q) + cross(p, dq), c = cross(p, q);
                const double inside = b * b - 4. * a * c;
                if (inside < 0.) continue;
                // The nearest root ahead of c / (-b/2 +- ...): the form that doesn't cancel.
                const double under = -b + std::sqrt(inside);
                if (under > 0.) least = std::min(least, 2. * c / under);
            }
            return least;
        }

        [[nodiscard]] double whole() const { return whole_; }

        // How hard each triangle is to stretch further, 1 where it isn't stretched yet.
        [[nodiscard]] std::vector<double> stiffness(const std::vector<Point2>& uv, double soft) const {
            std::vector<double> k(rest_.size(), 1.);
            for (std::size_t i = 0; i < rest_.size(); ++i) {
                if (rest_[i].area == 0.) continue;
                double slope = 1.;
                const double least = std::max(kept(left(i, uv), soft, slope) / std::max(of(i, uv).first, 1e-3), 1e-2);
                if (least < 0.999) k[i] = (1. / (least * least * least) - least) / (4. * (1. - least));
                if (i >= sheet_.real) k[i] *= 1e-3;
            }
            return k;
        }

    private:
        struct Rest {
            double area = 0, a = 0, b = 0, c = 0;
        };
        const Sheet& sheet_;
        std::vector<Rest> rest_;
        double whole_ = 0;
        std::vector<int> start_, about_;
        std::vector<std::vector<int>> colours_;
        mutable std::vector<std::array<Point2, 2>> rises_;

        void gather() {
            const std::size_t n = sheet_.at.size();
            start_.assign(n + 1, 0);
            for (std::size_t i = 0; i < rest_.size(); ++i)
                if (rest_[i].area > 0.)
                    for (const int v : sheet_.triangles[i]) ++start_[static_cast<std::size_t>(v) + 1];
            std::partial_sum(start_.begin(), start_.end(), start_.begin());
            about_.resize(static_cast<std::size_t>(start_[n]));
            auto next = start_;
            for (std::size_t i = 0; i < rest_.size(); ++i)
                if (rest_[i].area > 0.)
                    for (const int v : sheet_.triangles[i]) about_[static_cast<std::size_t>(next[static_cast<std::size_t>(v)]++)] = static_cast<int>(i);
            std::vector<int> colour(n, -1), taken;
            for (std::size_t v = 0; v < n; ++v) {
                const auto round = about(static_cast<int>(v));
                if (round.empty()) continue;
                for (const int i : round)
                    for (const int o : sheet_.triangles[static_cast<std::size_t>(i)])
                        if (const int c = colour[static_cast<std::size_t>(o)]; c >= 0) taken[static_cast<std::size_t>(c)] = static_cast<int>(v);
                std::size_t c = 0;
                while (c < taken.size() && taken[c] == static_cast<int>(v)) ++c;
                if (c == taken.size()) taken.push_back(-1), colours_.emplace_back();
                colour[v] = static_cast<int>(c);
                colours_[c].push_back(static_cast<int>(v));
            }
        }

        // The images of two directions at right angles, each of length 1 on the surface.
        [[nodiscard]] std::pair<Point2, Point2> map(std::size_t i, const std::vector<Point2>& uv) const {
            const auto& t = sheet_.triangles[i];
            const Point2 a = uv[static_cast<std::size_t>(t[1])] - uv[static_cast<std::size_t>(t[0])], b = uv[static_cast<std::size_t>(t[2])] - uv[static_cast<std::size_t>(t[0])];
            const Rest& r = rest_[i];
            return {a * r.a, a * r.b + b * r.c};
        }
    };

    struct Flat {
        std::vector<Point2> uv;// empty if it couldn't be done
        double energy = 1e300; // 1 where nothing is stretched
        bool crossed = false;  // some of it lies over some other
        std::vector<std::pair<int, int>> over;// where: two vertices of the rim each time
        int peak = -1;         // the vertex that resists the most
    };

    namespace detail {

        // Every vertex that isn't held at the average of what is about it.
        inline void between(std::vector<Point2>& uv, const std::vector<char>& held, const Laplacian& l, const Solver& solver) {
            for (std::size_t v = 0; v < uv.size(); ++v) {
                if (held[v]) continue;
                uv[v] = {};
                for (int e = l.start[v]; e < l.start[v + 1]; ++e)
                    if (const auto o = static_cast<std::size_t>(l.to[static_cast<std::size_t>(e)]); held[o]) uv[v] = uv[v] + uv[o] * l.weight[static_cast<std::size_t>(e)];
            }
            solver.solve(uv);
        }

        inline std::vector<Point2> rimFirst(const Sheet& s, const Laplacian& l, const Solver& inside, int& peak) {
            const std::size_t n = s.at.size(), m = s.rim.size();
            std::vector<double> left(n, 2. * std::numbers::pi);// of a full turn about each vertex
            std::vector<char> held(n, 0);
            for (const int v : s.rim) held[static_cast<std::size_t>(v)] = 1, left[static_cast<std::size_t>(v)] = std::numbers::pi;
            for (const auto& t : s.triangles) {
                for (std::size_t k = 0; k < 3; ++k) {
                    const Point3& o = s.eased[static_cast<std::size_t>(t[k])];
                    const Point3 a = s.eased[static_cast<std::size_t>(t[(k + 1) % 3])] - o, b = s.eased[static_cast<std::size_t>(t[(k + 2) % 3])] - o;
                    left[static_cast<std::size_t>(t[k])] -= std::atan2(length(cross(a, b)), dot(a, b));
                }
            }
            // How much the scale must change at each vertex for the inside to be flat, none at the rim.
            std::vector<Point2> scale(n);
            for (std::size_t v = 0; v < n; ++v) scale[v].x = held[v] ? 0. : -left[v];
            inside.solve(scale);
            double most = 0;
            for (std::size_t v = 0; v < s.own; ++v)
                if (!held[v] && std::abs(scale[v].x) > most) most = std::abs(scale[v].x), peak = static_cast<int>(v);
            // The rim turns by what it did, and by what that sends across it.
            std::vector<Point2> along(m);
            std::vector<double> size(m);
            double angle = 0;
            for (std::size_t i = 0; i < m; ++i) {
                const auto v = static_cast<std::size_t>(s.rim[i]);
                double turn = left[v];
                for (int e = l.start[v]; e < l.start[v + 1]; ++e) turn -= l.weight[static_cast<std::size_t>(e)] * scale[static_cast<std::size_t>(l.to[static_cast<std::size_t>(e)])].x;
                angle += turn;
                along[i] = {std::cos(angle), std::sin(angle)};
                size[i] = length(s.eased[static_cast<std::size_t>(s.rim[(i + 1) % m])] - s.eased[v]);
            }
            // Its sides a little longer or shorter, so that it ends where it began.
            double xx = 0, xy = 0, yy = 0;
            Point2 gap;
            for (std::size_t i = 0; i < m; ++i) {
                xx += size[i] * along[i].x * along[i].x, xy += size[i] * along[i].x * along[i].y, yy += size[i] * along[i].y * along[i].y;
                gap = gap + along[i] * size[i];
            }
            const double det = xx * yy - xy * xy;
            const Point2 fix = std::abs(det) > 1e-30 ? Point2{(yy * gap.x - xy * gap.y) / det, (xx * gap.y - xy * gap.x) / det} : Point2{};
            std::vector<Point2> uv(n);
            Point2 at;
            for (std::size_t i = 0; i < m; ++i) {
                uv[static_cast<std::size_t>(s.rim[i])] = at;
                at = at + along[i] * (size[i] * (1. - dot(along[i], fix)));
            }
            between(uv, held, l, inside);
            return uv;
        }

        inline double inner(const std::vector<Point2>& a, const std::vector<Point2>& b) {
            double s = 0;
            for (std::size_t i = 0; i < a.size(); ++i) s += dot(a[i], b[i]);
            return s;
        }

        inline double settle(std::vector<Point2>& uv, const Sheet& s, const Stretch& stretch, Solver& free, int rounds, double soft = 0., const std::vector<Apart>& apart = {}) {
            const std::size_t n = uv.size();
            struct Step {
                std::vector<Point2> moved, turned;
                double over;
            };
            std::deque<Step> past;
            std::vector<Point2> rise(n), next(n), nextRise(n), way(n);
            double e = stretch.energy(uv, rise, soft) + stretch.pushed(uv, apart, rise);
            const double weight = stretch.whole();// takes the energy's own off again
            int still = 0;
            double start = e;
            for (int round = 0; round < rounds; ++round) {
                if (round % 8 == 0) {
                    if (stretch.local() && apart.empty()) {
                        stretch.sweep(uv, soft, round == 0 ? 20 : 6);
                        e = stretch.energy(uv, rise, soft);
                    }
                    if (round > 0 && start - e < 0.02 * (e - 1.) + 1e-5) break;
                    start = e;
                    free.factor(Laplacian(s.at, s.triangles, stretch.stiffness(uv, soft)));
                    past.clear();
                }
                way = rise;
                std::vector<double> a(past.size());
                for (std::size_t i = past.size(); i-- > 0;) {
                    a[i] = past[i].over * inner(past[i].moved, way);
                    for (std::size_t v = 0; v < n; ++v) way[v] = way[v] - past[i].turned[v] * a[i];
                }
                way.back() = {};// the one that is held
                free.solve(way);
                for (auto& w : way) w = w * weight;
                for (std::size_t i = 0; i < past.size(); ++i) {
                    const double b = past[i].over * inner(past[i].turned, way);
                    for (std::size_t v = 0; v < n; ++v) way[v] = way[v] + past[i].moved[v] * (a[i] - b);
                }
                for (auto& w : way) w = w * -1.;
                const double slope = inner(rise, way);
                if (!(slope < 0.)) {
                    if (past.empty()) break;
                    past.clear();
                    continue;
                }
                double step = soft > 0. ? 1. : std::min(1., 0.8 * stretch.room(uv, way)), to = 0;
                int tries = 0;
                for (; tries < 24; ++tries, step *= 0.5) {
                    for (std::size_t v = 0; v < n; ++v) next[v] = uv[v] + way[v] * step;
                    to = stretch.energy(next, nextRise, soft);
                    if (to < 1e300) to += stretch.pushed(next, apart, nextRise);
                    if (to <= e + 1e-4 * step * slope) break;
                }
                if (tries == 24) {
                    if (past.empty()) break;
                    past.clear();
                    continue;
                }
                Step made;
                made.moved.resize(n), made.turned.resize(n);
                for (std::size_t v = 0; v < n; ++v) made.moved[v] = next[v] - uv[v], made.turned[v] = nextRise[v] - rise[v];
                const double curve = inner(made.moved, made.turned);
                if (curve > 1e-300) {
                    made.over = 1. / curve;
                    past.push_back(std::move(made));
                    if (past.size() > 6) past.pop_front();
                }
                std::swap(uv, next), std::swap(rise, nextRise);
                still = e - to < 1e-5 * (to - 1. + 1e-3) ? still + 1 : 0;
                e = to;
                if (still == 2) break;
            }
            return e;
        }

        // Turns single triangles back that are turned over or next to nothing, by moving the vertices round about them. Those
        // that have shrunk to a point have no way out of it by themselves: they are first laid out anew, each vertex in the
        // middle of its neighbours.
        inline void mend(std::vector<Point2>& uv, const Sheet& s, const Stretch& stretch) {
            constexpr double kEnough = 0.02;
            for (int time = 0; time < 6; ++time) {
                std::vector<char> in(uv.size(), 0);
                std::vector<int> some;
                for (std::size_t i = 0; i < s.triangles.size(); ++i)
                    if (stretch.area(i) > 0. && !(stretch.left(i, uv) >= kEnough))
                        for (const int v : s.triangles[i])
                            if (!in[static_cast<std::size_t>(v)]) in[static_cast<std::size_t>(v)] = 1, some.push_back(v);
                if (some.empty() || some.size() > uv.size() / 4 + 30) return;
                for (std::size_t from = 0, ring = 0; ring < 2 + static_cast<std::size_t>(time); ++ring)
                    for (const std::size_t end = some.size(); from < end; ++from)
                        for (const int i : stretch.about(some[from]))
                            for (const int v : s.triangles[static_cast<std::size_t>(i)])
                                if (!in[static_cast<std::size_t>(v)]) in[static_cast<std::size_t>(v)] = 1, some.push_back(v);
                std::vector<int> inside, about;
                for (const int v : some) {
                    bool whole = std::find(s.rim.begin(), s.rim.end(), v) == s.rim.end();
                    for (const int i : stretch.about(v))
                        for (const int o : s.triangles[static_cast<std::size_t>(i)]) whole = whole && in[static_cast<std::size_t>(o)];
                    if (whole) inside.push_back(v);
                }
                for (const int v : inside) about.insert(about.end(), stretch.about(v).begin(), stretch.about(v).end());
                std::sort(about.begin(), about.end());
                about.erase(std::unique(about.begin(), about.end()), about.end());
                const auto bad = [&] { return std::count_if(about.begin(), about.end(), [&](int i) { return !(stretch.left(static_cast<std::size_t>(i), uv) >= 1e-3); }); };
                const auto before = bad();
                std::vector<Point2> was;
                for (const int v : inside) was.push_back(uv[static_cast<std::size_t>(v)]);
                for (std::size_t again = 0; before > 0 && again < 60 + inside.size() / 2; ++again)
                    for (const int v : inside) {
                        Point2 sum;
                        for (const int i : stretch.about(v))
                            for (const int o : s.triangles[static_cast<std::size_t>(i)])
                                if (o != v) sum = sum + uv[static_cast<std::size_t>(o)];
                        uv[static_cast<std::size_t>(v)] = sum * (0.5 / static_cast<double>(stretch.about(v).size()));
                    }
                if (before > 0 && bad() >= before)
                    for (std::size_t i = 0; i < inside.size(); ++i) uv[static_cast<std::size_t>(inside[i])] = was[i];
                for (int sweep = 0; sweep < 24; ++sweep)
                    for (const int v : some) stretch.nudge(uv, v, 0.4 * std::pow(0.75, sweep));
            }
        }

    }// namespace detail

    // Where sides of the rims cross: how to get each vertex that is over the line back.
    inline std::vector<Apart> crossings(const std::vector<Point2>& uv, const std::vector<std::vector<int>>& rims) {
        struct Side {
            int a, b;
        };
        std::vector<Side> all;
        Point2 low{1e300, 1e300}, high{-1e300, -1e300};
        double sum = 0;
        for (const auto& rim : rims) {
            for (std::size_t i = 0; i < rim.size(); ++i) {
                all.push_back({rim[i], rim[(i + 1) % rim.size()]});
                const Point2 a = uv[static_cast<std::size_t>(all.back().a)], b = uv[static_cast<std::size_t>(all.back().b)];
                low = {std::min(low.x, a.x), std::min(low.y, a.y)}, high = {std::max(high.x, a.x), std::max(high.y, a.y)};
                sum += std::sqrt(dot(b - a, b - a));
            }
        }
        std::vector<Apart> out;
        if (all.empty()) return out;
        const double mean = sum / static_cast<double>(all.size()), cell = std::max({2. * mean, (high.x - low.x) / 1000., (high.y - low.y) / 1000., 1e-300});
        const auto at = [&](double v, double from) { return static_cast<int>((v - from) / cell); };
        std::vector<std::pair<std::int64_t, int>> in;
        for (std::size_t k = 0; k < all.size(); ++k) {
            const Point2 a = uv[static_cast<std::size_t>(all[k].a)], b = uv[static_cast<std::size_t>(all[k].b)];
            for (int y = at(std::min(a.y, b.y), low.y); y <= at(std::max(a.y, b.y), low.y); ++y)
                for (int x = at(std::min(a.x, b.x), low.x); x <= at(std::max(a.x, b.x), low.x); ++x) in.emplace_back(static_cast<std::int64_t>(y) << 32 | x, static_cast<int>(k));
        }
        std::sort(in.begin(), in.end());
        std::vector<std::pair<int, int>> found;
        for (std::size_t from = 0; from < in.size();) {
            std::size_t end = from;
            while (end < in.size() && in[end].first == in[from].first) ++end;
            for (std::size_t p = from; p < end; ++p) {
                const Side s = all[static_cast<std::size_t>(in[p].second)];
                const Point2 a = uv[static_cast<std::size_t>(s.a)], b = uv[static_cast<std::size_t>(s.b)];
                for (std::size_t q = p + 1; q < end; ++q) {
                    const Side t = all[static_cast<std::size_t>(in[q].second)];
                    if (s.b == t.a || t.b == s.a) continue;
                    const Point2 c = uv[static_cast<std::size_t>(t.a)], d = uv[static_cast<std::size_t>(t.b)];
                    // Only if they do so by more than rounding: a rim may well touch itself in a point.
                    const auto through = [&](const Point2& from, const Point2& to, const Point2& one, const Point2& other) {
                        const double x = cross(to - from, one - from), y = cross(to - from, other - from);
                        return (x > 0.) != (y > 0.) && std::min(std::abs(x), std::abs(y)) > 1e-6 * mean * std::sqrt(dot(to - from, to - from));
                    };
                    if (through(a, b, c, d) && through(c, d, a, b)) found.emplace_back(in[p].second, in[q].second);
                }
            }
            from = end;
        }
        std::sort(found.begin(), found.end());
        found.erase(std::unique(found.begin(), found.end()), found.end());
        for (const auto& [i, j] : found) {
            const Side s = all[static_cast<std::size_t>(i)], t = all[static_cast<std::size_t>(j)];
            double least = 1e300;
            Apart best{};
            const auto over = [&](int v, const Side& line) {// the sheet is on the left of its rim
                const Point2 a = uv[static_cast<std::size_t>(line.a)], way = uv[static_cast<std::size_t>(line.b)] - a, to = uv[static_cast<std::size_t>(v)] - a;
                const double size = std::sqrt(dot(way, way));
                if (size <= 0.) return;
                const double deep = cross(way, to) / size;
                if (deep < 0. || deep >= least) return;
                least = deep;
                best = {v, line.a, line.b, std::clamp(dot(way, to) / (size * size), 0., 1.), {way.y / size, -way.x / size}, 0.1 * mean};
            };
            over(s.a, t), over(s.b, t), over(t.a, s), over(t.b, s);
            if (least < 1e300) out.push_back(best);
        }
        return out;
    }

    // `rounds`: how long it may take to spread the stretch. 0: only finds out where the peak is. `thorough`: turned
    // triangles are mended one by one, and rims that have come to lie over each other a little pushed apart. `guess`: where
    // the vertices are likely to end up.
    inline Flat flatten(const Sheet& s, const Stretch& stretch, int rounds, const std::vector<std::vector<int>>& rims, bool thorough, std::vector<Point2> guess = {}) {
        Flat f;
        const Laplacian l(s.eased, s.triangles);
        std::vector<char> held(s.at.size(), 0);
        if (!guess.empty()) f.uv = std::move(guess);
        else {
            for (const int v : s.rim) held[static_cast<std::size_t>(v)] = 1;
            f.uv = detail::rimFirst(s, l, Solver(l, s.at, held), f.peak);
            if (rounds == 0) return f;
        }
        // At the scale that suits the whole of it.
        double out = 0, back = 0;
        for (std::size_t i = 0; i < s.triangles.size(); ++i) {
            if (stretch.area(i) == 0.) continue;
            const auto [most, least] = stretch.of(i, f.uv);
            if (least < 0.1 * most) continue;// folded, or close to it
            out += stretch.area(i) * (most * most + least * least), back += stretch.area(i) * (1. / (most * most) + 1. / (least * least));
        }
        if (out > 0.)
            for (auto& p : f.uv) p = p * std::pow(back / out, 0.25);
        std::fill(held.begin(), held.end(), char{0});
        held.back() = 1;
        Solver free(l, s.at, held);
        double least = stretch.least(f.uv);
        if (least < -1e200) {
            f.uv.clear();
            return f;
        }
        // The hard bound would let a single triangle that is next to nothing hold up all the rest, so most of it is done
        // with a softer one.
        for (int round = 0; round < (thorough ? 4 : 2); ++round) {
            if (least < 0. && thorough) detail::mend(f.uv, s, stretch);
            if (least < 0. && !(stretch.least(f.uv) > 0.)) detail::settle(f.uv, s, stretch, free, rounds / 4 + 1, 0.3);
            detail::settle(f.uv, s, stretch, free, rounds, 0.05);
            if (thorough) detail::mend(f.uv, s, stretch);
            least = stretch.least(f.uv);
            if (least > 0.) break;
        }
        if (!(least > 0.)) f.uv.clear();
        else if (stretch.local()) {
            std::vector<Point2> rise(f.uv.size());
            stretch.sweep(f.uv, 0., 20);
            f.energy = stretch.energy(f.uv, rise, 0.);
        } else
            f.energy = detail::settle(f.uv, s, stretch, free, 10);
        if (f.energy < 2.) {
            std::vector<Apart> apart;
            for (int round = 0;; ++round) {
                const auto more = crossings(f.uv, rims);
                f.crossed = !more.empty();
                if (more.empty()) break;
                f.over.clear();
                for (const auto& a : more) f.over.emplace_back(a.vertex, a.a);
                if (!thorough || round == 3 || more.size() > 40) break;// what three rounds don't do more of them don't either
                apart.insert(apart.end(), more.begin(), more.end());
                std::vector<char> fixed(f.uv.size(), 0);
                for (auto& a : apart) {
                    a.weight = 10. * std::pow(2., round);
                    fixed[static_cast<std::size_t>(a.vertex)] = fixed[static_cast<std::size_t>(a.a)] = fixed[static_cast<std::size_t>(a.b)] = 1;
                }
                f.energy = detail::settle(f.uv, s, stretch, free, 4, 0., apart);
                stretch.sweep(f.uv, 0., 4, fixed);
            }
        }
        return f;
    }

}// namespace threepp::unwrapping

#endif//THREEPP_UNWRAP_FLATTEN_HPP
