// The sky from the air itself: sunlight scattered once by molecules and haze along every line of sight, with the light
// scattered more often added as an even glow (Hillaire 2020), filtered by ozone. It gives the sky as an equirectangular
// picture and the sun's own colour at the ground in one unit, so sun and sky stand to each other as they do outdoors,
// and a low sun turns the light gold without anybody choosing the gold. Baked on the CPU; nothing is loaded.

#ifndef THREEPP_EXAMPLE_PELICANBIKE_AIR_HPP
#define THREEPP_EXAMPLE_PELICANBIKE_AIR_HPP

#include "TextureLab.hpp"

#include "threepp/math/Vector3.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <array>
#include <cmath>
#include <vector>

namespace pb {

    class Air {
    public:
        struct D3 {
            double r = 0, g = 0, b = 0;
            D3 operator+(const D3& o) const { return {r + o.r, g + o.g, b + o.b}; }
            D3 operator*(const D3& o) const { return {r * o.r, g * o.g, b * o.b}; }
            D3 operator*(double k) const { return {r * k, g * k, b * k}; }
        };

        explicit Air(double haze): haze_(haze), T_(nH * nMu), M_(mH * mMu) {
            // what is left of a light that has come in to (height, cosine to the zenith)
            mill::forRows(nH, [&](int i) {
                const double h = heightOf(i);
                for (int j = 0; j < nMu; ++j) {
                    const double mu = -0.25 + 1.25 * j / (nMu - 1), r = RE + h;
                    if (mu < 0 && r * r * (mu * mu - 1) + RE * RE > 0) continue;// under the horizon
                    const double d = leave(r, mu);
                    D3 tau;
                    for (int k = 0; k < 48; ++k) {
                        const double s = d * (k + 0.5) / 48;
                        tau = tau + medium(std::sqrt(r * r + s * s + 2 * r * mu * s) - RE).lost * (d / 48);
                    }
                    T_[i * nMu + j] = fade(tau);
                }
            });
            // light that has been scattered more than once
            mill::forRows(mH, [&](int i) {
                for (int j = 0; j < mMu; ++j) {
                    const double mu = -0.2 + 1.2 * j / (mMu - 1);
                    const std::array<double, 3> sun{std::sqrt(std::max(1 - mu * mu, 0.0)), mu, 0};
                    D3 L, f;
                    constexpr int n = 96;
                    for (int k = 0; k < n; ++k) {
                        const double y = 1 - 2 * (k + 0.5) / n, a = (k + 0.5) * 3.14159265358979 * (1 + std::sqrt(5.0)), q = std::sqrt(1 - y * y);
                        const auto [l, s] = along({q * std::cos(a), y, q * std::sin(a)}, sun, manyHeights[i], 20, false);
                        L = L + l * (1.0 / n);
                        f = f + s * (1.0 / n);
                    }
                    M_[i * mMu + j] = {L.r / std::max(1 - f.r, .05), L.g / std::max(1 - f.g, .05), L.b / std::max(1 - f.b, .05)};
                }
            });
        }

        // the sunlight that gets to height h with the sun at a cosine mu to the zenith, of 1 above the air
        [[nodiscard]] D3 sunlight(double h, double mu) const {
            const double x = std::clamp((mu + 0.25) / 1.25, 0.0, 1.0) * (nMu - 1);
            const double y = std::sqrt(std::clamp(h / (RA - RE - 1), 0.0, 1.0)) * (nH - 1);
            return look(T_, nMu, nH, x, y);
        }

        // what reaches the eye along dir, and the share of light the air on the way scatters
        [[nodiscard]] std::pair<D3, D3> along(const std::array<double, 3>& dir, const std::array<double, 3>& sun, double h0, int n, bool many) const {
            const double mu = dir[1], r0 = RE + h0, under2 = r0 * r0 * (mu * mu - 1) + RE * RE;
            const bool under = mu < 0 && under2 > 0;
            const double far = under ? -r0 * mu - std::sqrt(under2) : leave(r0, mu);
            const double c = dir[0] * sun[0] + dir[1] * sun[1] + dir[2] * sun[2];
            constexpr double pi = 3.14159265358979, g = 0.78;
            const double pr = 3 / (16 * pi) * (1 + c * c);
            const double pm = 3 / (8 * pi) * (1 - g * g) * (1 + c * c) / ((2 + g * g) * std::pow(1 + g * g - 2 * g * c, 1.5));
            D3 tau, L, scattered;
            for (int k = 0; k < n; ++k) {
                const double a = double(k) / n, b = double(k + 1) / n, m = (k + 0.5) / n;
                const double s = far * m * m, ds = far * (b * b - a * a);
                const double px = dir[0] * s, py = r0 + dir[1] * s, pz = dir[2] * s, r = std::sqrt(px * px + py * py + pz * pz), h = std::max(r - RE, 0.0);
                const auto air = medium(h);
                const double up = (px * sun[0] + py * sun[1] + pz * sun[2]) / r;
                D3 src = sunlight(h, up) * (air.ray * pr + D3{air.mie, air.mie, air.mie} * pm);
                const D3 all = air.ray + D3{air.mie, air.mie, air.mie};
                if (many) src = src + again(h, up) * all;
                const D3 left = fade(tau + air.lost * (0.5 * ds));
                L = L + src * left * ds;
                scattered = scattered + all * left * ds;
                tau = tau + air.lost * ds;
            }
            if (under) L = L + fade(tau) * D3{.06, .10, .13} * (std::max(sun[1], 0.0) / pi) * sunlight(0, sun[1]);
            return {L, scattered};
        }

    private:
        static constexpr double RE = 6360e3, RA = 6460e3;
        static constexpr int nH = 64, nMu = 256, mH = 7, mMu = 14;
        static constexpr std::array<double, mH> manyHeights{2, 1500, 4000, 8000, 15000, 30000, 60000};

        struct Medium {
            D3 ray, lost;
            double mie;
        };
        double haze_;
        std::vector<D3> T_, M_;

        static double heightOf(int i) { return std::pow(double(i) / (nH - 1), 2) * (RA - RE - 1); }
        static double leave(double r, double mu) { return -r * mu + std::sqrt(std::max(r * r * (mu * mu - 1) + RA * RA, 0.0)); }
        static D3 fade(const D3& t) { return {std::exp(-t.r), std::exp(-t.g), std::exp(-t.b)}; }

        [[nodiscard]] Medium medium(double h) const {
            h = std::max(h, 0.0);
            const double r = std::exp(-h / 8000), m = haze_ * std::exp(-h / 1100), o = std::max(1 - std::abs(h - 25000) / 15000, 0.0);
            const D3 ray = D3{5.802e-6, 13.558e-6, 33.1e-6} * r;
            const double mie = 3.996e-6 * m, lost = 4.44e-6 * m;
            return {ray, ray + D3{lost, lost, lost} + D3{0.650e-6, 1.881e-6, 0.085e-6} * o, mie};
        }

        static D3 look(const std::vector<D3>& t, int w, int h, double x, double y) {
            const int i = std::min(int(x), w - 2), j = std::min(int(y), h - 2);
            const double a = x - i, b = y - j;
            return (t[j * w + i] * (1 - a) + t[j * w + i + 1] * a) * (1 - b) + (t[(j + 1) * w + i] * (1 - a) + t[(j + 1) * w + i + 1] * a) * b;
        }

        [[nodiscard]] D3 again(double h, double mu) const {
            int j = 0;
            while (j + 2 < mH && h > manyHeights[j + 1]) ++j;
            const double y = j + std::clamp((h - manyHeights[j]) / (manyHeights[j + 1] - manyHeights[j]), 0.0, 1.0);
            return look(M_, mMu, mH, std::clamp((mu + 0.2) / 1.2, 0.0, 1.0) * (mMu - 1), y);
        }
    };

    struct Daylight {
        std::shared_ptr<threepp::DataTexture> sky;
        mill::V3 sun;                                    // its colour, the brightest channel 1
        float intensity = 0.f;                           // and what a surface facing it takes, as a DirectionalLight's intensity
        std::array<mill::V3, 2> horizon;                 // the sky just over the horizon: away from the sun, and toward it
    };

    // `toward`: to the sun. `cirrus`: thin high cloud painted into the picture, 0 none. The disc is left out: the
    // DirectionalLight is the sun, and the environment must not light the scene with it twice.
    inline Daylight daylight(threepp::Vector3 toward, float haze, float intensity, float cirrus = 0.f, int w = 2048) {
        using mill::V3;
        toward.normalize();
        const std::array<double, 3> sun{toward.x, toward.y, toward.z};
        const Air air(haze);
        const auto down = air.sunlight(0, sun[1]);
        const double k = intensity / std::max({down.r, down.g, down.b});
        const auto v3 = [](const Air::D3& c) { return V3(float(c.r), float(c.g), float(c.b)); };

        Daylight d;
        d.intensity = intensity;
        d.sun = v3(down * (k / intensity));
        const int h = w / 2;
        // the air changes slowly: worked out on a coarser net, finer toward the horizon, and read between
        const int cw = 256, ch = 256;
        std::vector<V3> net(std::size_t(cw) * ch);
        const auto elevation = [](double v) { return (v < 0 ? -1 : 1) * std::pow(std::abs(v), 2.0) * 1.5707963; };
        mill::forRows(ch, [&](int j) {
            const double e = elevation(-1 + 2.0 * j / (ch - 1));
            for (int i = 0; i < cw; ++i) {
                const double a = (double(i) / cw - 0.5) * 6.283185307;
                net[std::size_t(j) * cw + i] = v3(air.along({std::cos(e) * std::cos(a), std::sin(e), std::cos(e) * std::sin(a)}, sun, 2, 48, true).first * k);
            }
        });
        const auto read = [&](double az, double e) {
            const double x = (az / 6.283185307 + 0.5) * cw, y = ((e < 0 ? -1 : 1) * std::sqrt(std::abs(e) / 1.5707963) + 1) * 0.5 * (ch - 1);
            const int i = int(std::floor(x)), j = std::clamp(int(y), 0, ch - 2);
            const float a = float(x - i), b = float(y - j);
            const auto at = [&](int ii, int jj) { return net[std::size_t(jj) * cw + ((ii % cw) + cw) % cw]; };
            return mill::mix(mill::mix(at(i, j), at(i + 1, j), a), mill::mix(at(i, j + 1), at(i + 1, j + 1), a), b);
        };
        const double sunAz = std::atan2(sun[2], sun[0]);
        d.horizon = {read(sunAz + 2.4 > 3.14159 ? sunAz + 2.4 - 6.283185307 : sunAz + 2.4, 0.02), read(sunAz, 0.02)};

        std::vector<float> px(std::size_t(w) * h * 4);
        mill::forRows(h, [&](int y) {
            const double e = ((y + 0.5) / h - 0.5) * 3.14159265;
            for (int x = 0; x < w; ++x) {
                const double a = ((x + 0.5) / w - 0.5) * 6.283185307;
                V3 c = read(a, e);
                if (cirrus > 0.f && e > 0.01) {
                    const float dy = float(std::sin(e)), t = 7.f / (dy + 0.06f), X = float(std::cos(e) * std::cos(a)) * t, Z = float(std::cos(e) * std::sin(a)) * t;
                    const float wisp = mill::fbm2(X * 0.05f + 0.3f * mill::fbm2(X * 0.06f, Z * 0.06f, 3, 5), Z * 0.16f, 6, 4, 0, 0, 0.58f);
                    const float cs = float(std::cos(e) * std::cos(a) * sun[0] + std::sin(e) * sun[1] + std::cos(e) * std::sin(a) * sun[2]);
                    const float cover = cirrus * mill::smooth(0.02f, 0.55f, wisp + 0.12f) * mill::smooth(0.01f, 0.16f, float(e));
                    c = mill::mix(c, d.sun * (0.055f * intensity * (0.8f + 1.6f * std::pow(std::max(cs, 0.f), 6.f))) + c * 0.55f, cover);
                }
                float* p = &px[(std::size_t(y) * w + x) * 4];
                p[0] = c.r, p[1] = c.g, p[2] = c.b, p[3] = 1.f;
            }
        });
        using namespace threepp;
        d.sky = DataTexture::create(ImageData(std::move(px)), w, h);
        d.sky->format = Format::RGBA;
        d.sky->type = Type::Float;
        d.sky->mapping = Mapping::EquirectangularReflection;
        d.sky->wrapS = TextureWrapping::Repeat;
        d.sky->wrapT = TextureWrapping::ClampToEdge;
        d.sky->magFilter = d.sky->minFilter = Filter::Linear;
        d.sky->generateMipmaps = false;
        d.sky->needsUpdate();
        return d;
    }

}// namespace pb

#endif
