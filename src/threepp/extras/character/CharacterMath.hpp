// The small rotation and curve helpers the character code shares. Internal: threepp::Quaternion
// carries a change callback per component, which is for scene nodes and not for arithmetic.

#ifndef THREEPP_CHARACTERMATH_HPP
#define THREEPP_CHARACTERMATH_HPP

#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Vector3.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace threepp::character {

    constexpr float kDeg = math::DEG2RAD;

    inline float clamp01(float v) { return std::clamp(v, 0.f, 1.f); }

    inline float mix(float a, float b, float t) { return a + (b - a) * t; }

    inline float smooth(float e0, float e1, float x) {
        const float t = clamp01((x - e0) / (e1 - e0));
        return t * t * (3.f - 2.f * t);
    }

    inline float wrapPi(float a) { return std::remainder(a, math::TWO_PI); }

    inline float fract(float v) { return v - std::floor(v); }

    // Frame-rate independent approach: the share of the way covered in dt at `rate` per second.
    inline float approach(float rate, float dt) { return 1.f - std::exp(-rate * dt); }

    inline Vector3 mix(const Vector3& a, const Vector3& b, float t) { return a + (b - a) * t; }

    inline Vector3 cross(const Vector3& a, const Vector3& b) {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    }

    inline Vector3 normalized(const Vector3& v, const Vector3& fallback = {0.f, 1.f, 0.f}) {
        const float l = v.length();
        return l > 1e-8f ? v * (1.f / l) : fallback;
    }

    // The part of v at right angles to the unit vector n, unit length.
    inline Vector3 orthogonal(const Vector3& v, const Vector3& n, const Vector3& fallback = {0.f, 0.f, 1.f}) {
        return normalized(v - n * v.dot(n), fallback);
    }

    struct Quat {

        float x = 0.f, y = 0.f, z = 0.f, w = 1.f;

        Quat operator*(const Quat& b) const {
            return {w * b.x + x * b.w + y * b.z - z * b.y,
                    w * b.y - x * b.z + y * b.w + z * b.x,
                    w * b.z + x * b.y - y * b.x + z * b.w,
                    w * b.w - x * b.x - y * b.y - z * b.z};
        }

        Vector3 operator*(const Vector3& v) const {
            const Vector3 u(x, y, z);
            const Vector3 t = cross(u, v) * 2.f;
            return v + t * w + cross(u, t);
        }

        [[nodiscard]] Quat inverse() const { return {-x, -y, -z, w}; }

        [[nodiscard]] float dot(const Quat& b) const { return x * b.x + y * b.y + z * b.z + w * b.w; }

        [[nodiscard]] Quat normalized() const {
            const float l = std::sqrt(dot(*this));
            if (l < 1e-8f) return {};
            return {x / l, y / l, z / l, w / l};
        }

        // Rotation of `angle` about the unit vector `axis`.
        static Quat about(const Vector3& axis, float angle) {
            const float s = std::sin(0.5f * angle);
            return {axis.x * s, axis.y * s, axis.z * s, std::cos(0.5f * angle)};
        }
        static Quat aboutX(float a) { return {std::sin(0.5f * a), 0.f, 0.f, std::cos(0.5f * a)}; }
        static Quat aboutY(float a) { return {0.f, std::sin(0.5f * a), 0.f, std::cos(0.5f * a)}; }
        static Quat aboutZ(float a) { return {0.f, 0.f, std::sin(0.5f * a), std::cos(0.5f * a)}; }

        // The rotation whose matrix has these columns (an orthonormal right-handed set).
        static Quat fromAxes(const Vector3& x, const Vector3& y, const Vector3& z) {
            const float t = x.x + y.y + z.z;
            Quat q;
            if (t > 0.f) {
                const float s = std::sqrt(t + 1.f) * 2.f;
                q = {(y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s, 0.25f * s};
            } else if (x.x > y.y && x.x > z.z) {
                const float s = std::sqrt(1.f + x.x - y.y - z.z) * 2.f;
                q = {0.25f * s, (y.x + x.y) / s, (z.x + x.z) / s, (y.z - z.y) / s};
            } else if (y.y > z.z) {
                const float s = std::sqrt(1.f + y.y - x.x - z.z) * 2.f;
                q = {(y.x + x.y) / s, 0.25f * s, (z.y + y.z) / s, (z.x - x.z) / s};
            } else {
                const float s = std::sqrt(1.f + z.z - x.x - y.y) * 2.f;
                q = {(z.x + x.z) / s, (z.y + y.z) / s, 0.25f * s, (x.y - y.x) / s};
            }
            return q.normalized();
        }

        // A frame with its y axis along `direction` and its z axis towards `pole`.
        static Quat aim(const Vector3& direction, const Vector3& pole) {
            const Vector3 y = character::normalized(direction);
            const Vector3 z = orthogonal(pole, y);
            return fromAxes(cross(y, z), y, z);
        }

        static Quat from(const Quaternion& q) { return {q.x, q.y, q.z, q.w}; }
    };

    inline Quat slerp(const Quat& a, Quat b, float t) {
        float d = a.dot(b);
        if (d < 0.f) {
            b = {-b.x, -b.y, -b.z, -b.w};
            d = -d;
        }
        float wa = 1.f - t, wb = t;
        if (d < 0.9995f) {
            const float th = std::acos(std::min(d, 1.f)), s = std::sin(th);
            wa = std::sin((1.f - t) * th) / s;
            wb = std::sin(t * th) / s;
        }
        return Quat{a.x * wa + b.x * wb, a.y * wa + b.y * wb, a.z * wa + b.z * wb, a.w * wa + b.w * wb}.normalized();
    }

    // Values at given positions, joined by a monotone cubic: no overshoot between keys.
    template<std::size_t N>
    struct Curve {

        std::array<float, N> t;
        std::array<float, N> v;

        float operator()(float x) const {
            if (x <= t.front()) return v.front();
            if (x >= t.back()) return v.back();
            std::size_t i = 0;
            while (x > t[i + 1]) ++i;
            const float h = t[i + 1] - t[i], u = (x - t[i]) / h;
            const float m0 = slope(i) * h, m1 = slope(i + 1) * h;
            const float u2 = u * u, u3 = u2 * u;
            return (2 * u3 - 3 * u2 + 1) * v[i] + (u3 - 2 * u2 + u) * m0 + (3 * u2 - 2 * u3) * v[i + 1] + (u3 - u2) * m1;
        }

    private:
        [[nodiscard]] float slope(std::size_t i) const {
            if (i == 0) return (v[1] - v[0]) / (t[1] - t[0]);
            if (i == N - 1) return (v[N - 1] - v[N - 2]) / (t[N - 1] - t[N - 2]);
            const float a = (v[i] - v[i - 1]) / (t[i] - t[i - 1]), b = (v[i + 1] - v[i]) / (t[i + 1] - t[i]);
            if (a * b <= 0.f) return 0.f;
            return 2.f * a * b / (a + b);
        }
    };

    // A critically damped follower: no overshoot, continuous velocity.
    template<class T>
    struct Follower {

        T value{};
        T velocity{};

        void reset(const T& v) {
            value = v;
            velocity = T{};
        }

        void step(const T& target, float omega, float dt) {
            const float e = std::exp(-omega * dt);
            const T d = value - target;
            const T n = (velocity + d * omega) * dt;
            velocity = (velocity - n * omega) * e;
            value = target + (d + n) * e;
        }
    };

}// namespace threepp::character

#endif//THREEPP_CHARACTERMATH_HPP
