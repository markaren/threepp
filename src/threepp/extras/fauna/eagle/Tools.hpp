// Small mathematics that the parts of the eagle share: smooth lines through a few numbers, tables and dice.

#ifndef THREEPP_FAUNA_EAGLE_TOOLS_HPP
#define THREEPP_FAUNA_EAGLE_TOOLS_HPP

#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector3.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

namespace threepp::fauna::eagle {

    constexpr float PI = math::PI;

    inline float mix(float a, float b, float t) { return a + (b - a) * t; }
    inline float saturate(float x) { return std::clamp(x, 0.f, 1.f); }
    // 0 at `from` and before it, 1 at `to` and beyond; `from` may be the larger.
    inline float ramp(float from, float to, float x) {
        const float t = saturate((x - from) / (to - from));
        return t * t * (3.f - 2.f * t);
    }
    inline float square(float x) { return x * x; }
    inline float radians(float degrees) { return degrees * (PI / 180.f); }
    inline Vector3 mix(const Vector3& a, const Vector3& b, float t) { return a + (b - a) * t; }
    inline Vector3 cross(const Vector3& a, const Vector3& b) {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    }
    inline Vector3 unit(const Vector3& v, const Vector3& otherwise = {0.f, 1.f, 0.f}) {
        const float l = v.length();
        return l > 1e-12f ? v * (1.f / l) : otherwise;
    }
    // A colour as it is read off a picture, 0..255, as light.
    inline Vector3 rgb(float r, float g, float b) {
        const auto f = [](float c) { return c <= 10.31475f ? c / 255.f / 12.92f : std::pow((c / 255.f + 0.055f) / 1.055f, 2.4f); };
        return {f(r), f(g), f(b)};
    }
    inline Vector3 saturate(const Vector3& c) { return {saturate(c.x), saturate(c.y), saturate(c.z)}; }
    // Pulled toward grey: a bird of a wet coast is not orange.
    inline Vector3 greyer(const Vector3& c, float amount = 0.24f) {
        const float light = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
        return mix(c, Vector3(light, light, light), amount);
    }
    // On its left side for 1, mirrored to its right one for -1.
    inline Vector3 onSide(const Vector3& p, float side) { return {p.x * side, p.y, p.z}; }

    // Straight from one number to the next, held before the first and after the last. `xs` ascend.
    inline float between(float x, const float* xs, const float* ys, std::size_t n) {
        if (x <= xs[0]) return ys[0];
        if (x >= xs[n - 1]) return ys[n - 1];
        const std::size_t i = static_cast<std::size_t>(std::upper_bound(xs, xs + n, x) - xs);
        return mix(ys[i - 1], ys[i], (x - xs[i - 1]) / (xs[i] - xs[i - 1]));
    }
    template<std::size_t N>
    float between(float x, const float (&xs)[N], const float (&ys)[N]) { return between(x, xs, ys, N); }
    inline float between(float x, const std::vector<float>& xs, const std::vector<float>& ys) { return between(x, xs.data(), ys.data(), xs.size()); }

    // The smoothest line through rows of numbers that never swings beyond them (Fritsch and Carlson's).
    template<std::size_t N>
    class Smooth {
    public:
        using Row = std::array<float, N>;

        Smooth() = default;
        Smooth(std::vector<float> at, std::vector<Row> rows): x_(std::move(at)), y_(std::move(rows)), m_(x_.size()) {
            const std::size_t n = x_.size();
            for (std::size_t c = 0; c < N; ++c) {
                const auto h = [&](std::size_t i) { return x_[i + 1] - x_[i]; };
                const auto d = [&](std::size_t i) { return (y_[i + 1][c] - y_[i][c]) / h(i); };
                if (n == 2) {
                    m_[0][c] = m_[1][c] = d(0);
                    continue;
                }
                for (std::size_t i = 1; i + 1 < n; ++i) {
                    const float a = d(i - 1), b = d(i), wa = 2.f * h(i) + h(i - 1), wb = h(i) + 2.f * h(i - 1);
                    m_[i][c] = a * b <= 0.f ? 0.f : (wa + wb) / (wa / a + wb / b);
                }
                const auto end = [](float h0, float h1, float d0, float d1) {
                    const float m = ((2.f * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
                    if (m * d0 <= 0.f) return 0.f;
                    return d0 * d1 < 0.f && std::abs(m) > 3.f * std::abs(d0) ? 3.f * d0 : m;
                };
                m_[0][c] = end(h(0), h(1), d(0), d(1));
                m_[n - 1][c] = end(h(n - 2), h(n - 3), d(n - 2), d(n - 3));
            }
        }

        [[nodiscard]] Row operator()(float x) const {
            const std::size_t i = piece(x);
            const float h = x_[i + 1] - x_[i], t = (x - x_[i]) / h, t2 = t * t, t3 = t2 * t;
            Row out;
            for (std::size_t c = 0; c < N; ++c)
                out[c] = (2.f * t3 - 3.f * t2 + 1.f) * y_[i][c] + (t3 - 2.f * t2 + t) * h * m_[i][c] + (3.f * t2 - 2.f * t3) * y_[i + 1][c] + (t3 - t2) * h * m_[i + 1][c];
            return out;
        }
        [[nodiscard]] float first() const { return x_.front(); }
        [[nodiscard]] float last() const { return x_.back(); }
        [[nodiscard]] Row slopeAtFirst() const { return m_.front(); }
        [[nodiscard]] Row slopeAtLast() const { return m_.back(); }

    private:
        std::vector<float> x_;
        std::vector<Row> y_, m_;

        [[nodiscard]] std::size_t piece(float x) const {
            const auto i = std::upper_bound(x_.begin(), x_.end(), x) - x_.begin();
            return static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(i - 1, 0, static_cast<std::ptrdiff_t>(x_.size()) - 2));
        }
    };

    inline float lengthOf(const Vector2& v) { return std::hypot(v.x, v.y); }
    inline float lengthOf(const Vector3& v) { return v.length(); }

    // How far along a line of places each of them is.
    template<class V>
    std::vector<float> distances(const std::vector<V>& line) {
        std::vector<float> d(line.size(), 0.f);
        for (std::size_t i = 1; i < line.size(); ++i) d[i] = d[i - 1] + lengthOf(line[i] - line[i - 1]);
        return d;
    }

    // A line through a few places, from its beginning (0) to its end (1).
    class Way2 {
    public:
        Way2(const std::vector<Vector2>& places) {// NOLINT(google-explicit-constructor)
            auto d = distances(places);
            const float all = d.back();
            std::vector<std::array<float, 2>> rows;
            for (std::size_t i = 0; i < places.size(); ++i) rows.push_back({places[i].x, places[i].y}), d[i] /= all;
            f_ = {std::move(d), std::move(rows)};
        }
        [[nodiscard]] Vector2 at(float a) const {
            const auto r = f_(saturate(a));
            return {r[0], r[1]};
        }

    private:
        Smooth<2> f_;
    };
    class Way3 {
    public:
        Way3(const std::vector<Vector3>& places) {// NOLINT(google-explicit-constructor)
            auto d = distances(places);
            const float all = d.back();
            std::vector<std::array<float, 3>> rows;
            for (std::size_t i = 0; i < places.size(); ++i) rows.push_back({places[i].x, places[i].y, places[i].z}), d[i] /= all;
            f_ = {std::move(d), std::move(rows)};
        }
        [[nodiscard]] Vector3 at(float a) const {
            const auto r = f_(saturate(a));
            return {r[0], r[1], r[2]};
        }

    private:
        Smooth<3> f_;
    };

    // `n` places evenly along the smooth line through a few: a cubic spline by the distance between them.
    template<class V>
    std::vector<V> curve(const std::vector<V>& through, int n) {
        const auto x = distances(through);
        const std::size_t m = through.size();
        std::vector<V> bend(m, through[0] * 0.f);// the second derivatives
        const auto h = [&](std::size_t i) { return x[i + 1] - x[i]; };
        const auto d = [&](std::size_t i) { return (through[i + 1] - through[i]) * (1.f / h(i)); };
        if (m == 3) {
            for (auto& b : bend) b = (d(1) - d(0)) * (2.f / (h(0) + h(1)));
        } else if (m > 3) {
            // The first two pieces are one, and so are the last two.
            std::vector<std::vector<double>> a(m, std::vector<double>(m, 0.));
            std::vector<V> right(m, through[0] * 0.f);
            a[0][0] = h(1), a[0][1] = -(static_cast<double>(h(0)) + h(1)), a[0][2] = h(0);
            a[m - 1][m - 3] = h(m - 2), a[m - 1][m - 2] = -(static_cast<double>(h(m - 3)) + h(m - 2)), a[m - 1][m - 1] = h(m - 3);
            for (std::size_t i = 1; i + 1 < m; ++i) {
                a[i][i - 1] = h(i - 1), a[i][i] = 2. * (static_cast<double>(h(i - 1)) + h(i)), a[i][i + 1] = h(i);
                right[i] = (d(i) - d(i - 1)) * 6.f;
            }
            for (std::size_t c = 0; c < m; ++c) {
                std::size_t best = c;
                for (std::size_t r = c + 1; r < m; ++r)
                    if (std::abs(a[r][c]) > std::abs(a[best][c])) best = r;
                std::swap(a[c], a[best]), std::swap(right[c], right[best]);
                for (std::size_t r = c + 1; r < m; ++r) {
                    const double f = a[r][c] / a[c][c];
                    if (f == 0.) continue;
                    for (std::size_t k = c; k < m; ++k) a[r][k] -= f * a[c][k];
                    right[r] = right[r] - right[c] * static_cast<float>(f);
                }
            }
            for (std::size_t r = m; r-- > 0;) {
                V sum = right[r];
                for (std::size_t k = r + 1; k < m; ++k) sum = sum - bend[k] * static_cast<float>(a[r][k]);
                bend[r] = sum * static_cast<float>(1. / a[r][r]);
            }
        }
        std::vector<V> fine;
        constexpr int kFine = 800;
        std::size_t i = 0;
        for (int k = 0; k < kFine; ++k) {
            const float at = x.back() * static_cast<float>(k) / (kFine - 1);
            while (i + 2 < m && at > x[i + 1]) ++i;
            const float a = (x[i + 1] - at) / h(i), b = 1.f - a, s = h(i) * h(i) / 6.f;
            fine.push_back(through[i] * a + through[i + 1] * b + bend[i] * ((a * a * a - a) * s) + bend[i + 1] * ((b * b * b - b) * s));
        }
        const auto far = distances(fine);
        std::vector<V> out;
        for (int k = 0; k < n; ++k) {
            const float at = far.back() * static_cast<float>(k) / static_cast<float>(n - 1);
            const auto j = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(std::upper_bound(far.begin(), far.end(), at) - far.begin(), 1, kFine - 1));
            const float t = saturate((at - far[j - 1]) / std::max(far[j] - far[j - 1], 1e-12f));
            out.push_back(fine[j - 1] + (fine[j] - fine[j - 1]) * t);
        }
        return out;
    }

    // Evened out over `sigma` places, as if it went on for ever as it ends.
    template<class V>
    std::vector<V> blurred(const std::vector<V>& v, float sigma) {
        const int reach = static_cast<int>(4.f * sigma + 0.5f), n = static_cast<int>(v.size());
        std::vector<float> share(static_cast<std::size_t>(reach) + 1);
        float all = 0.f;
        for (int k = 0; k <= reach; ++k) share[static_cast<std::size_t>(k)] = std::exp(-0.5f * square(static_cast<float>(k) / sigma)), all += share[static_cast<std::size_t>(k)] * (k ? 2.f : 1.f);
        std::vector<V> out;
        out.reserve(v.size());
        for (int i = 0; i < n; ++i) {
            V sum = v[static_cast<std::size_t>(i)] * share[0];
            for (int k = 1; k <= reach; ++k) sum = sum + (v[static_cast<std::size_t>(std::max(i - k, 0))] + v[static_cast<std::size_t>(std::min(i + k, n - 1))]) * share[static_cast<std::size_t>(k)];
            out.push_back(sum * (1.f / all));
        }
        return out;
    }

    // `C` numbers at each place of an even grid, read in between and held at its edges.
    template<std::size_t C = 1>
    class Table {
    public:
        Table() = default;
        Table(float u, float v, float du, float dv, int nu, int nv)
            : u_(u), v_(v), du_(du), dv_(dv), nu_(nu), nv_(nv), values_(static_cast<std::size_t>(nu) * static_cast<std::size_t>(nv)) {}
        // Over all from `lo` to `hi`.
        Table(const Vector2& lo, const Vector2& hi, float cell)
            : Table(lo.x, lo.y, cell, cell, static_cast<int>(std::ceil((hi.x - lo.x) / cell)) + 1, static_cast<int>(std::ceil((hi.y - lo.y) / cell)) + 1) {}

        [[nodiscard]] int rows() const { return nu_; }
        [[nodiscard]] int columns() const { return nv_; }
        [[nodiscard]] Vector2 place(int i, int j) const { return {u_ + du_ * static_cast<float>(i), v_ + dv_ * static_cast<float>(j)}; }
        std::array<float, C>& operator()(int i, int j) { return values_[static_cast<std::size_t>(i) * static_cast<std::size_t>(nv_) + static_cast<std::size_t>(j)]; }
        const std::array<float, C>& operator()(int i, int j) const { return values_[static_cast<std::size_t>(i) * static_cast<std::size_t>(nv_) + static_cast<std::size_t>(j)]; }

        [[nodiscard]] std::array<float, C> look(float u, float v) const {
            const float a = std::clamp((u - u_) / du_, 0.f, static_cast<float>(nu_ - 1)), b = std::clamp((v - v_) / dv_, 0.f, static_cast<float>(nv_ - 1));
            const int i = std::min(static_cast<int>(a), nu_ - 2), j = std::min(static_cast<int>(b), nv_ - 2);
            const float s = a - static_cast<float>(i), t = b - static_cast<float>(j);
            const auto &p = (*this)(i, j), &q = (*this)(i, j + 1), &r = (*this)(i + 1, j), &w = (*this)(i + 1, j + 1);
            std::array<float, C> out;
            for (std::size_t c = 0; c < C; ++c) out[c] = mix(mix(p[c], q[c], t), mix(r[c], w[c], t), s);
            return out;
        }
        [[nodiscard]] float at(float u, float v) const { return look(u, v)[0]; }
        // How far beyond its edges a place is.
        [[nodiscard]] float beyond(float u, float v) const {
            const Vector2 hi = place(nu_ - 1, nv_ - 1);
            return std::hypot(std::max({u_ - u, u - hi.x, 0.f}), std::max({v_ - v, v - hi.y, 0.f}));
        }

    private:
        float u_ = 0.f, v_ = 0.f, du_ = 1.f, dv_ = 1.f;
        int nu_ = 0, nv_ = 0;
        std::vector<std::array<float, C>> values_;
    };

    class Dice {
    public:
        explicit Dice(std::uint64_t seed): rng_(seed * 7919u + 17u) {}
        float in(float from, float to) { return rng_.nextFloat(from, to); }
        float one() { return rng_.nextFloat(); }
        float normal(float spread) { return spread * std::sqrt(-2.f * std::log(1.f - rng_.nextFloat())) * std::cos(2.f * PI * rng_.nextFloat()); }
        bool chance(float share) { return rng_.nextFloat() < share; }
        int below(int n) { return std::min(static_cast<int>(rng_.nextFloat() * static_cast<float>(n)), n - 1); }
        std::vector<int> shuffled(int n) {
            std::vector<int> out(static_cast<std::size_t>(n));
            std::iota(out.begin(), out.end(), 0);
            for (int i = n - 1; i > 0; --i) std::swap(out[static_cast<std::size_t>(i)], out[static_cast<std::size_t>(below(i + 1))]);
            return out;
        }

    private:
        math::Rng rng_;
    };

}// namespace threepp::fauna::eagle

#endif//THREEPP_FAUNA_EAGLE_TOOLS_HPP
