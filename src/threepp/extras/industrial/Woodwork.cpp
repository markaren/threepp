#include "Woodwork.hpp"

#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <vector>

using namespace threepp;
using namespace threepp::industrial;

namespace {

    // Periodic value noise with its own cell count along each axis.
    struct Noise {
        int nu, nv;
        std::vector<float> cell;
        Noise(math::Rng& rng, int nu, int nv): nu(nu), nv(nv), cell(static_cast<std::size_t>(nu) * nv) {
            for (auto& c : cell) c = rng.nextFloat();
        }
        [[nodiscard]] float at(float u, float v) const {
            const float fu = noise::wrap01(u) * static_cast<float>(nu), fv = noise::wrap01(v) * static_cast<float>(nv);
            const int iu = static_cast<int>(fu), iv = static_cast<int>(fv);
            const float tu = noise::smooth(fu - static_cast<float>(iu)), tv = noise::smooth(fv - static_cast<float>(iv));
            const auto c = [&](int i, int j) { return cell[static_cast<std::size_t>(j % nv) * nu + i % nu]; };
            return noise::lerp(noise::lerp(c(iu, iv), c(iu + 1, iv), tu), noise::lerp(c(iu, iv + 1), c(iu + 1, iv + 1), tu), tv);
        }
    };

    struct Knot {
        float u, v, radius;// the radius in metres
        float dark = 1.f;
    };

    // What a texture shows of a board: its size in metres and in texels, how many growth rings it has across
    // and how far they wander, and the cells of its noises.
    struct Cut {
        float length, width;
        int along, across;
        float rings, wander;
        int cells[12];// of what follows the grain, in pairs: wander, stain, fibre, fine, saw, strength
        std::vector<Knot> knots;
    };

    const Cut& rough() {

        static const Cut cut{industrial::build::kWoodLength, industrial::build::kWoodWidth, 1024, 256, 10.f, 2.6f, {5, 5, 7, 4, 60, 100, 260, 256, 170, 6, 6, 9},
                             {{0.17f, 0.31f, 0.0085f}, {0.52f, 0.78f, 0.011f}, {0.83f, 0.42f, 0.006f}}};
        return cut;
    }

    const Cut& planed() {

        static const Cut cut{industrial::build::kBoardLength, industrial::build::kBoardWidth, 1024, 512, 21.f, 1.9f, {3, 14, 5, 9, 90, 220, 380, 512, 60, 6, 7, 15},
                             {{0.07f, 0.22f, 0.0055f, 0.5f}, {0.20f, 0.71f, 0.0105f, 0.95f}, {0.33f, 0.43f, 0.0035f, 0.45f}, {0.50f, 0.90f, 0.0075f, 0.6f},
                              {0.67f, 0.12f, 0.0125f, 0.85f}, {0.79f, 0.58f, 0.0045f, 0.7f}, {0.94f, 0.33f, 0.008f, 0.4f}}};
        return cut;
    }

    class Grain {

    public:
        explicit Grain(const Cut& cut): cut_(cut) {}

        struct Sample {
            float late;     // 0 in a ring's pale early wood, 1 at its dark edge
            float knot, rim;// 1 in a knot, and in the dark line round it
            float stain, fibre, fine, saw, strength;
        };

        [[nodiscard]] Sample at(float u, float v) const {

            float across = v, dark = 0.f, rim = 0.f;
            for (const auto& k : cut_.knots) {
                // The way to the nearest repeat of the knot, which is longer along the grain.
                const float du = noise::wrap01(u - k.u + 0.5f) - 0.5f, dv = noise::wrap01(v - k.v + 0.5f) - 0.5f;
                const float dx = du * cut_.length / 1.35f, dy = dv * cut_.width;
                const float d = std::sqrt(dx * dx + dy * dy) / k.radius;
                if (d > 16.f) continue;// what follows is lost in rounding from here on
                across -= dv * 0.8f * std::exp(-d * d / 7.f);
                const float rings = 0.8f + 0.2f * std::cos(d * 11.f);
                dark = std::max(dark, k.dark * std::clamp((1.15f - d) * 4.f, 0.f, 1.f) * rings);
                rim = std::max(rim, k.dark * std::exp(-40.f * (d - 0.98f) * (d - 0.98f)));
            }
            // Pale early wood that darkens slowly to a sharp late edge, unevenly far apart: closer, wider or
            // looped where the rings wander.
            const float ring = noise::wrap01(across * cut_.rings + cut_.wander * wander_.at(u, v));
            const float late = ring < 0.88f ? std::pow(ring / 0.88f, 3.f) : (1.f - ring) / 0.12f;
            return {late, dark, rim, stain_.at(u, v), fibre_.at(u, v), fine_.at(u, v), saw_.at(u, v), strength_.at(u, v)};
        }

    private:
        const Cut& cut_;
        math::Rng rng_{11};
        Noise wander_{rng_, cut_.cells[0], cut_.cells[1]}, stain_{rng_, cut_.cells[2], cut_.cells[3]}, fibre_{rng_, cut_.cells[4], cut_.cells[5]},
                fine_{rng_, cut_.cells[6], cut_.cells[7]}, saw_{rng_, cut_.cells[8], cut_.cells[9]}, strength_{rng_, cut_.cells[10], cut_.cells[11]};
    };

    // `texel` gives the colour at (x, y) of a picture of the board.
    template<class Texel>
    std::shared_ptr<DataTexture> bake(const Cut& cut, bool srgb, Texel&& texel) {

        std::vector<unsigned char> px(static_cast<std::size_t>(cut.along) * cut.across * 4, 255);
        ThreadPool::shared().parallelFor(0, cut.across, [&](int y) {
            for (int x = 0; x < cut.along; ++x) {
                const std::array<float, 3> c = texel(x, y);
                for (std::size_t k = 0; k < 3; ++k) px[(static_cast<std::size_t>(y) * cut.along + x) * 4 + k] = noise::toByte(c[k]);
            }
        });
        auto t = DataTexture::create(ImageData{std::move(px)}, cut.along, cut.across);
        texgen::finishTexture(t, srgb, true, 8);
        return t;
    }

    template<class Colour>
    std::shared_ptr<DataTexture> picture(const Cut& cut, Colour&& colour) {

        const Grain grain(cut);
        return bake(cut, true, [&](int x, int y) {
            return colour(grain.at((static_cast<float>(x) + 0.5f) / static_cast<float>(cut.along), (static_cast<float>(y) + 0.5f) / static_cast<float>(cut.across)));
        });
    }

    // One for everything in the program that asks for it, for as long as a material holds it.
    template<class Make>
    std::shared_ptr<DataTexture> onlyOne(Make&& make) {

        static std::mutex mutex;
        static std::weak_ptr<DataTexture> made;
        const std::lock_guard lock(mutex);
        auto texture = made.lock();
        if (!texture) made = texture = make();
        return texture;
    }

}// namespace

std::shared_ptr<DataTexture> industrial::build::woodTexture() {

    return onlyOne([] {
        return picture(rough(), [](const Grain::Sample& s) -> std::array<float, 3> {
            const float value = 1.f - (0.05f + 0.12f * s.strength) * s.late - 0.13f * s.stain -
                                0.1f * s.fibre - 0.08f * s.fine - 0.03f * s.saw - 0.4f * s.knot;
            const float warm = 0.5f * s.late + 1.3f * s.knot;
            return {value, value * (0.99f - 0.05f * warm), value * (0.97f - 0.12f * warm)};
        });
    });
}

std::shared_ptr<DataTexture> industrial::build::boardTexture() {

    return onlyOne([] {
        return picture(planed(), [](const Grain::Sample& s) -> std::array<float, 3> {
            const float value = 1.f - (0.05f + 0.13f * s.strength) * s.late - 0.12f * s.stain -
                                0.1f * s.fibre - 0.06f * s.fine - 0.2f * s.knot - 0.22f * s.rim;
            const float warm = 0.5f * s.late + 1.2f * s.knot + 0.4f * s.rim;
            return {value, value * (0.99f - 0.05f * warm), value * (0.97f - 0.12f * warm)};
        });
    });
}

std::shared_ptr<DataTexture> industrial::build::paintedBoardTexture() {

    return onlyOne([] {
        return picture(planed(), [](const Grain::Sample& s) -> std::array<float, 3> {
            const float value = 1.f - 0.03f * s.late - 0.035f * s.stain - 0.03f * s.fibre - 0.02f * s.fine - 0.05f * s.knot - 0.02f * s.rim;
            // resin comes through at the knots
            return {value, value * (1.f - 0.02f * s.knot), value * (1.f - 0.07f * s.knot)};
        });
    });
}

std::shared_ptr<DataTexture> industrial::build::boardNormals() {

    return onlyOne([] {
        // How far the surface stands out, in millimetres: the hard late wood and the knots the most.
        const auto& cut = planed();
        const Grain grain(cut);
        const int nx = cut.along, ny = cut.across;
        std::vector<float> height(static_cast<std::size_t>(nx) * ny);
        ThreadPool::shared().parallelFor(0, ny, [&](int y) {
            for (int x = 0; x < nx; ++x) {
                const auto s = grain.at((static_cast<float>(x) + 0.5f) / static_cast<float>(nx), (static_cast<float>(y) + 0.5f) / static_cast<float>(ny));
                height[static_cast<std::size_t>(y) * nx + x] = 0.16f * s.late + 0.14f * s.knot - 0.11f * s.fibre - 0.05f * s.fine;
            }
        });
        const auto at = [&](int x, int y) { return height[static_cast<std::size_t>((y + ny) % ny) * nx + (x + nx) % nx]; };
        const float stepX = 2000.f * cut.length / static_cast<float>(nx), stepY = 2000.f * cut.width / static_cast<float>(ny);// mm
        return bake(cut, false, [&](int x, int y) -> std::array<float, 3> {
            const float dx = (at(x - 1, y) - at(x + 1, y)) / stepX, dy = (at(x, y - 1) - at(x, y + 1)) / stepY;
            const float one = 0.5f / std::sqrt(dx * dx + dy * dy + 1.f);
            return {0.5f + dx * one, 0.5f + dy * one, 0.5f + one};
        });
    });
}
