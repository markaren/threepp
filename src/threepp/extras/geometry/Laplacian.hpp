// What the tools that work on a surface as a whole have in common: its points without doubles, how strongly each one hangs
// together with those beside it, and the solution of the equations that makes. For unwrapping and for skin weights.

#ifndef THREEPP_GEOMETRY_LAPLACIAN_HPP
#define THREEPP_GEOMETRY_LAPLACIAN_HPP

#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace threepp::surfaces {

    struct Point3 {
        double x = 0, y = 0, z = 0;
        Point3 operator+(const Point3& o) const { return {x + o.x, y + o.y, z + o.z}; }
        Point3 operator-(const Point3& o) const { return {x - o.x, y - o.y, z - o.z}; }
        Point3 operator*(double s) const { return {x * s, y * s, z * s}; }
        [[nodiscard]] double operator[](int axis) const { return axis == 0 ? x : axis == 1 ? y
                                                                                           : z; }
    };
    inline double dot(const Point3& a, const Point3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
    inline Point3 cross(const Point3& a, const Point3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
    inline double length(const Point3& a) { return std::sqrt(dot(a, a)); }

    using Tri = std::array<int, 3>;

    // The least corner and the greatest of what holds them all.
    inline std::pair<Point3, Point3> bounds(const std::vector<Point3>& at) {
        Point3 low = at[0], high = at[0];
        for (const auto& p : at) {
            low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
            high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
        }
        return {low, high};
    }

    // Vertices at the same place are one, and those that only rounding keeps apart, as at the pole of a sphere: for each
    // vertex the first that is there.
    inline std::vector<int> welded(const std::vector<Point3>& at) {
        const auto [low, high] = bounds(at);
        const double near = 1e-6 * length(high - low), cell = 8. * near;
        std::vector<int> of(at.size());
        if (!(near > 0.)) return of;// all of it is one point
        std::unordered_map<std::int64_t, std::vector<int>> in;
        in.reserve(at.size());
        for (std::size_t i = 0; i < at.size(); ++i) {
            of[i] = static_cast<int>(i);
            const Point3 p = at[i] - low;
            const auto number = [&](double v) { return static_cast<std::int64_t>(std::floor(v / cell)); };
            const auto key = [&](std::int64_t x, std::int64_t y, std::int64_t z) { return (x + 1) << 42 | (y + 1) << 21 | (z + 1); };
            for (auto x = number(p.x - near); x <= number(p.x + near); ++x)
                for (auto y = number(p.y - near); y <= number(p.y + near); ++y)
                    for (auto z = number(p.z - near); z <= number(p.z + near); ++z)
                        if (const auto it = in.find(key(x, y, z)); it != in.end())
                            for (const int o : it->second)
                                if (const Point3 d = at[static_cast<std::size_t>(o)] - at[i]; o < of[i] && dot(d, d) <= near * near) of[i] = o;
            if (of[i] == static_cast<int>(i)) in[key(number(p.x), number(p.y), number(p.z))].push_back(static_cast<int>(i));
        }
        return of;
    }

    // The graph Laplacian of triangles, each side weighed by the angles across from it.
    struct Laplacian {
        std::vector<int> start, to;
        std::vector<double> weight, sum;

        // `stiff`: how much more each triangle counts than it would by itself.
        Laplacian(const std::vector<Point3>& at, const std::vector<Tri>& triangles, const std::vector<double>& stiff = {}) {
            const std::size_t n = at.size();
            using Side = std::pair<int, double>;
            std::vector<std::size_t> from(n + 1, 0);
            for (const auto& t : triangles)
                for (const int v : t) from[static_cast<std::size_t>(v) + 1] += 2;
            for (std::size_t i = 0; i < n; ++i) from[i + 1] += from[i];
            std::vector<Side> all(from[n]);
            auto next = from;
            for (std::size_t i = 0; i < triangles.size(); ++i) {
                const auto& t = triangles[i];
                const double times = stiff.empty() ? 1. : stiff[i];
                for (std::size_t k = 0; k < 3; ++k) {
                    const int a = t[k], b = t[(k + 1) % 3], c = t[(k + 2) % 3];
                    const Point3 u = at[static_cast<std::size_t>(a)] - at[static_cast<std::size_t>(c)], v = at[static_cast<std::size_t>(b)] - at[static_cast<std::size_t>(c)];
                    // Kept above nothing: it stays solvable whatever the triangles are like.
                    const double w = times * 0.5 * std::clamp(dot(u, v) / std::max(length(cross(u, v)), 1e-30), 0.02, 20.);
                    all[next[static_cast<std::size_t>(a)]++] = {b, w};
                    all[next[static_cast<std::size_t>(b)]++] = {a, w};
                }
            }
            start.reserve(n + 1);
            start.push_back(0);
            sum.assign(n, 0.);
            to.reserve(all.size() / 2);
            weight.reserve(all.size() / 2);
            for (std::size_t i = 0; i < n; ++i) {
                std::sort(all.begin() + static_cast<std::ptrdiff_t>(from[i]), all.begin() + static_cast<std::ptrdiff_t>(from[i + 1]));
                for (std::size_t j = from[i]; j < from[i + 1]; ++j) {
                    if (j > from[i] && all[j].first == all[j - 1].first) weight.back() += all[j].second;
                    else {
                        to.push_back(all[j].first);
                        weight.push_back(all[j].second);
                    }
                    sum[i] += all[j].second;
                }
                start.push_back(static_cast<int>(to.size()));
            }
        }
    };

    // What the solver does with the numbers of a vertex.
    template<std::size_t N>
    void lessen(std::array<double, N>& numbers, const std::array<double, N>& by, double times) {
        for (std::size_t k = 0; k < N; ++k) numbers[k] -= by[k] * times;
    }
    template<std::size_t N>
    void scale(std::array<double, N>& numbers, double times) {
        for (std::size_t k = 0; k < N; ++k) numbers[k] *= times;
    }

    // Solves with the Laplacian, exactly. The vertices are halved again and again, and those between two halves come after
    // both: then whatever fills in does so in solid blocks, one for each such border, that can be worked through at full
    // speed and beside each other (George 1973, "Nested Dissection of a Regular Finite Element Mesh"; Liu 1992, "The
    // Multifrontal Method for Sparse Matrix Solution").
    class Solver {

    public:
        // `held`: 1 for each vertex that stays where it is. Whatever hangs together needs one, or a `sum` that is more than its
        // weights.
        Solver(const Laplacian& l, const std::vector<Point3>& at, const std::vector<char>& held) {
            number_.assign(at.size(), -1);
            side_.assign(at.size(), -1);
            // Each piece by itself: a cut through thousands of hairs would put what has nothing to do with each other in one block.
            std::vector<char> seen = held;
            std::vector<int> piece;
            for (std::size_t first = 0; first < at.size(); ++first) {
                if (seen[first]) continue;
                seen[first] = 1;
                piece.assign(1, static_cast<int>(first));
                for (std::size_t i = 0; i < piece.size(); ++i) {
                    const auto v = static_cast<std::size_t>(piece[i]);
                    for (int e = l.start[v]; e < l.start[v + 1]; ++e)
                        if (const int o = l.to[static_cast<std::size_t>(e)]; !seen[static_cast<std::size_t>(o)]) {
                            seen[static_cast<std::size_t>(o)] = 1;
                            piece.push_back(o);
                        }
                }
                dissect(l, at, piece.data(), piece.data() + piece.size());
            }
            side_ = {};
            for (std::size_t i = 0; i < order_.size(); ++i) number_[static_cast<std::size_t>(order_[i])] = static_cast<int>(i);
            plan(l);
            factor(l);
        }

        // The same again for other weights.
        void factor(const Laplacian& l) {
            for (const auto& level : levels_)
                ThreadPool::shared().parallelFor(0, static_cast<int>(level.size()), [&](int i) { eliminate(blocks_[static_cast<std::size_t>(level[static_cast<std::size_t>(i)])], l); });
        }

        // In: what each vertex is to get; out: where that puts it. Those held stay as they are. A `Row` is all the numbers of a
        // vertex, anything there is a `lessen` and a `scale` for.
        template<class Row>
        void solve(std::vector<Row>& b) const {
            std::vector<Row> x(order_.size()), far;
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = b[static_cast<std::size_t>(order_[i])];
            for (const Block& block : blocks_) {
                const std::size_t own = block.own, high = own + block.beyond.size();
                Row* const mine = x.data() + block.first;
                far.assign(block.beyond.size(), Row{});
                for (std::size_t j = 0; j < own; ++j) {
                    const double* const c = block.factor.data() + j * high;
                    scale(mine[j], c[j]);
                    for (std::size_t i = j + 1; i < own; ++i) lessen(mine[i], mine[j], c[i]);
                    for (std::size_t i = own; i < high; ++i) lessen(far[i - own], mine[j], c[i]);
                }
                for (std::size_t i = 0; i < far.size(); ++i) lessen(x[static_cast<std::size_t>(block.beyond[i])], far[i], -1.);
            }
            for (auto block = blocks_.rbegin(); block != blocks_.rend(); ++block) {
                const std::size_t own = block->own, high = own + block->beyond.size();
                Row* const mine = x.data() + block->first;
                far.resize(block->beyond.size());
                for (std::size_t i = 0; i < far.size(); ++i) far[i] = x[static_cast<std::size_t>(block->beyond[i])];
                for (std::size_t j = own; j-- > 0;) {
                    const double* const c = block->factor.data() + j * high;
                    for (std::size_t i = own; i < high; ++i) lessen(mine[j], far[i - own], c[i]);
                    for (std::size_t i = j + 1; i < own; ++i) lessen(mine[j], mine[i], c[i]);
                    scale(mine[j], c[j]);
                }
            }
            for (std::size_t i = 0; i < x.size(); ++i) b[static_cast<std::size_t>(order_[i])] = x[i];
        }

    private:
        // The vertices of one border, or the last few that are not halved again.
        struct Block {
            std::size_t first = 0, own = 0;  // which they are, in the order
            std::vector<int> beyond;         // those of borders further out that they have to do with
            std::vector<double> factor, rest;// column by column: own and beyond by own, and what is left for those beyond
            std::array<int, 2> halves{-1, -1};
            std::vector<int> up;// where in the block it is a half of each of those beyond is
        };

        std::vector<int> order_, number_, side_;
        std::vector<Block> blocks_;           // halves before their border
        std::vector<std::vector<int>> levels_;// blocks that have nothing to do with each other

        int dissect(const Laplacian& l, const std::vector<Point3>& at, int* from, int* end) {
            const auto n = end - from;
            if (n == 0) return -1;
            Block block;
            std::vector<int> own;
            if (n <= 48) {
                own.assign(from, end);
            } else {
                Point3 low = at[static_cast<std::size_t>(*from)], high = low;
                for (const int* v = from; v != end; ++v) {
                    const Point3& p = at[static_cast<std::size_t>(*v)];
                    low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
                    high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
                }
                const Point3 size = high - low;
                const int axis = size.x >= size.y && size.x >= size.z ? 0 : size.y >= size.z ? 1
                                                                                             : 2;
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
                own.assign(between, middle);
                const int one = dissect(l, at, middle, end), other = dissect(l, at, from, between);
                block.halves = {one, other};
            }
            block.first = order_.size();
            block.own = own.size();
            order_.insert(order_.end(), own.begin(), own.end());
            blocks_.push_back(std::move(block));
            return static_cast<int>(blocks_.size()) - 1;
        }

        // The row of a block that a vertex further out has.
        static std::size_t rowOf(const Block& b, int i) {
            if (i < static_cast<int>(b.first + b.own)) return static_cast<std::size_t>(i) - b.first;
            return b.own + static_cast<std::size_t>(std::lower_bound(b.beyond.begin(), b.beyond.end(), i) - b.beyond.begin());
        }

        // Finds out where there will be something.
        void plan(const Laplacian& l) {
            std::vector<int> seen(order_.size(), -1), level(blocks_.size(), 0);
            for (std::size_t n = 0; n < blocks_.size(); ++n) {
                Block& b = blocks_[n];
                const auto add = [&](int i) {
                    if (i < static_cast<int>(b.first + b.own) || seen[static_cast<std::size_t>(i)] == static_cast<int>(n)) return;
                    seen[static_cast<std::size_t>(i)] = static_cast<int>(n);
                    b.beyond.push_back(i);
                };
                for (std::size_t i = b.first; i < b.first + b.own; ++i) {
                    const auto v = static_cast<std::size_t>(order_[i]);
                    for (int e = l.start[v]; e < l.start[v + 1]; ++e) add(number_[static_cast<std::size_t>(l.to[static_cast<std::size_t>(e)])]);
                }
                for (const int h : b.halves)
                    if (h >= 0) {
                        for (const int i : blocks_[static_cast<std::size_t>(h)].beyond) add(i);
                        level[n] = std::max(level[n], level[static_cast<std::size_t>(h)] + 1);
                    }
                std::sort(b.beyond.begin(), b.beyond.end());
                for (const int h : b.halves)
                    if (h >= 0) {
                        Block& half = blocks_[static_cast<std::size_t>(h)];
                        for (const int i : half.beyond) half.up.push_back(static_cast<int>(rowOf(b, i)));
                    }
                if (levels_.size() <= static_cast<std::size_t>(level[n])) levels_.resize(static_cast<std::size_t>(level[n]) + 1);
                levels_[static_cast<std::size_t>(level[n])].push_back(static_cast<int>(n));
            }
        }

        // Takes `count` columns off the lower end of another, `rows` long, each as often as its topmost number says.
        static void takeOff(double* to, const double* columns, std::size_t high, std::size_t count, std::size_t rows) {
            std::size_t k = 0;
            for (; k + 4 <= count; k += 4) {
                const double *a = columns + k * high, *b = a + high, *c = b + high, *d = c + high;
                const double p = a[0], q = b[0], r = c[0], s = d[0];
                for (std::size_t i = 0; i < rows; ++i) to[i] -= p * a[i] + q * b[i] + r * c[i] + s * d[i];
            }
            for (; k < count; ++k) {
                const double* const a = columns + k * high;
                const double p = a[0];
                for (std::size_t i = 0; i < rows; ++i) to[i] -= p * a[i];
            }
        }

        // Cholesky, for one block. What it means for those beyond is left in `rest` for the block it is a half of.
        void eliminate(Block& b, const Laplacian& l) {
            const std::size_t own = b.own, far = b.beyond.size(), high = own + far;
            b.factor.assign(high * own, 0.);
            b.rest.assign(far * far, 0.);
            // A column from its diagonal down.
            const auto column = [&](std::size_t j) { return j < own ? &b.factor[j * high + j] : &b.rest[(j - own) * far + j - own]; };
            for (std::size_t j = 0; j < own; ++j) {
                const auto v = static_cast<std::size_t>(order_[b.first + j]);
                double* const c = column(j);
                c[0] = l.sum[v];
                for (int e = l.start[v]; e < l.start[v + 1]; ++e)
                    if (const int i = number_[static_cast<std::size_t>(l.to[static_cast<std::size_t>(e)])]; i > static_cast<int>(b.first + j)) c[rowOf(b, i) - j] = -l.weight[static_cast<std::size_t>(e)];
            }
            for (const int h : b.halves) {
                if (h < 0) continue;
                Block& half = blocks_[static_cast<std::size_t>(h)];
                const std::size_t size = half.beyond.size();
                for (std::size_t j = 0; j < size; ++j) {
                    double* const c = column(static_cast<std::size_t>(half.up[j]));
                    const double* const from = half.rest.data() + j * size;
                    for (std::size_t i = j; i < size; ++i) c[half.up[i] - half.up[j]] += from[i];
                }
                half.rest = {};
            }
            constexpr std::size_t kWide = 32, kTogether = 16;
            for (std::size_t from = 0; from < own; from += kWide) {
                const std::size_t end = std::min(from + kWide, own);
                const double* const some = b.factor.data() + from * high;
                for (std::size_t j = from; j < end; ++j) {
                    double* const c = column(j);
                    const double whole = c[0];
                    takeOff(c, some + j, high, j - from, high - j);
                    c[0] = 1. / std::sqrt(std::max(c[0], 1e-12 * whole));// the other way up: it is only ever divided by
                    for (std::size_t i = 1; i < high - j; ++i) c[i] *= c[0];
                }
                const auto later = [&](int n) {
                    const std::size_t first = end + static_cast<std::size_t>(n) * kTogether;
                    for (std::size_t j = first; j < std::min(first + kTogether, high); ++j) takeOff(column(j), some + j, high, end - from, high - j);
                };
                const int parts = static_cast<int>((high - end + kTogether - 1) / kTogether);
                if (parts > 16) ThreadPool::shared().parallelFor(0, parts, later);
                else
                    for (int n = 0; n < parts; ++n) later(n);
            }
        }
    };

}// namespace threepp::surfaces

#endif//THREEPP_GEOMETRY_LAPLACIAN_HPP
