// Turns in space, as the eagle's bones need them.

#ifndef THREEPP_FAUNA_EAGLE_TURN_HPP
#define THREEPP_FAUNA_EAGLE_TURN_HPP

#include "Tools.hpp"

#include "threepp/math/Quaternion.hpp"

namespace threepp::fauna::eagle {

    struct Turn {
        float x = 0.f, y = 0.f, z = 0.f, w = 1.f;

        Turn() = default;
        Turn(float x, float y, float z, float w): x(x), y(y), z(z), w(w) {}
        explicit Turn(const Quaternion& q): x(q.x), y(q.y), z(q.z), w(q.w) {}
        [[nodiscard]] Quaternion quaternion() const { return Quaternion(x, y, z, w); }
    };

    inline Turn operator*(const Turn& a, const Turn& b) {
        return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
    }
    inline Vector3 operator*(const Turn& q, const Vector3& v) {
        const Vector3 u(q.x, q.y, q.z), t = cross(u, v) * 2.f;
        return v + t * q.w + cross(u, t);
    }
    inline Turn back(const Turn& q) { return {-q.x, -q.y, -q.z, q.w}; }
    inline Turn normalized(const Turn& q) {
        const float l = 1.f / std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
        return {q.x * l, q.y * l, q.z * l, q.w * l};
    }
    // `axis` is of unit length.
    inline Turn about(const Vector3& axis, float degrees) {
        const float half = 0.5f * radians(degrees), s = std::sin(half);
        return {axis.x * s, axis.y * s, axis.z * s, std::cos(half)};
    }
    inline Turn aboutX(float degrees) { return about({1.f, 0.f, 0.f}, degrees); }
    inline Turn aboutY(float degrees) { return about({0.f, 1.f, 0.f}, degrees); }
    inline Turn aboutZ(float degrees) { return about({0.f, 0.f, 1.f}, degrees); }

    // From the one toward the other, the short way.
    inline Turn mix(const Turn& a, const Turn& b, float t) {
        if (t <= 0.f) return a;
        if (t >= 1.f) return b;
        float d = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        const float sign = d < 0.f ? -1.f : 1.f;
        d = std::min(d * sign, 1.f);
        float p = 1.f - t, q = t;
        if (d < 0.9995f) {
            const float angle = std::acos(d), s = 1.f / std::sin(angle);
            p = std::sin(p * angle) * s, q = std::sin(q * angle) * s;
        }
        q *= sign;
        return normalized({p * a.x + q * b.x, p * a.y + q * b.y, p * a.z + q * b.z, p * a.w + q * b.w});
    }

    // The turn that brings x, y and z to these, which are square to one another and right-handed.
    inline Turn toAxes(const Vector3& x, const Vector3& y, const Vector3& z) {
        const float trace = x.x + y.y + z.z;
        if (trace > 0.f) {
            const float s = 2.f * std::sqrt(trace + 1.f);
            return {(y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s, 0.25f * s};
        }
        if (x.x > y.y && x.x > z.z) {
            const float s = 2.f * std::sqrt(1.f + x.x - y.y - z.z);
            return {0.25f * s, (y.x + x.y) / s, (z.x + x.z) / s, (y.z - z.y) / s};
        }
        if (y.y > z.z) {
            const float s = 2.f * std::sqrt(1.f + y.y - x.x - z.z);
            return {(y.x + x.y) / s, 0.25f * s, (z.y + y.z) / s, (z.x - x.z) / s};
        }
        const float s = 2.f * std::sqrt(1.f + z.z - x.x - y.y);
        return {(z.x + x.z) / s, (z.y + y.z) / s, 0.25f * s, (x.y - y.x) / s};
    }

    // The turn that brings the places `a` as near as can be to `b`, each about its pivot (Horn's).
    inline Turn bestTurn(const std::vector<Vector3>& a, const Vector3& aboutA, const std::vector<Vector3>& b, const Vector3& aboutB) {
        double s[3][3]{};
        for (std::size_t i = 0; i < a.size(); ++i) {
            const Vector3 p = a[i] - aboutA, q = b[i] - aboutB;
            const double pv[3]{p.x, p.y, p.z}, qv[3]{q.x, q.y, q.z};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) s[r][c] += pv[r] * qv[c];
        }
        double m[4][4]{{s[0][0] + s[1][1] + s[2][2], s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0]},
                       {0., s[0][0] - s[1][1] - s[2][2], s[0][1] + s[1][0], s[2][0] + s[0][2]},
                       {0., 0., -s[0][0] + s[1][1] - s[2][2], s[1][2] + s[2][1]},
                       {0., 0., 0., -s[0][0] - s[1][1] + s[2][2]}};
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < r; ++c) m[r][c] = m[c][r];
        double v[4][4]{{1., 0., 0., 0.}, {0., 1., 0., 0.}, {0., 0., 1., 0.}, {0., 0., 0., 1.}};
        for (int sweep = 0; sweep < 30; ++sweep) {// Jacobi's: the longest axis of it is the turn
            for (int p = 0; p < 4; ++p) {
                for (int q = p + 1; q < 4; ++q) {
                    if (std::abs(m[p][q]) < 1e-18) continue;
                    const double theta = 0.5 * (m[q][q] - m[p][p]) / m[p][q], t = (theta < 0. ? -1. : 1.) / (std::abs(theta) + std::sqrt(theta * theta + 1.)), c = 1. / std::sqrt(t * t + 1.), k = t * c;
                    for (int i = 0; i < 4; ++i) {
                        const double x = m[i][p], y = m[i][q];
                        m[i][p] = c * x - k * y, m[i][q] = k * x + c * y;
                    }
                    for (int i = 0; i < 4; ++i) {
                        const double x = m[p][i], y = m[q][i];
                        m[p][i] = c * x - k * y, m[q][i] = k * x + c * y;
                    }
                    for (auto& row : v) {
                        const double x = row[p], y = row[q];
                        row[p] = c * x - k * y, row[q] = k * x + c * y;
                    }
                }
            }
        }
        int best = 0;
        for (int i = 1; i < 4; ++i)
            if (m[i][i] > m[best][best]) best = i;
        return normalized({static_cast<float>(v[1][best]), static_cast<float>(v[2][best]), static_cast<float>(v[3][best]), static_cast<float>(v[0][best])});
    }

}// namespace threepp::fauna::eagle

#endif//THREEPP_FAUNA_EAGLE_TURN_HPP
