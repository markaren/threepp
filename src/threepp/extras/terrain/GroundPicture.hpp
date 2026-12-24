// Ground as a picture, from what is underneath to the topmost thing that lies on it: earth, needles, pebbles. It repeats
// along itself, and across if it is to.

#ifndef THREEPP_GROUNDPICTURE_HPP
#define THREEPP_GROUNDPICTURE_HPP

#include "threepp/extras/core/NoiseUtils.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>

namespace threepp::terrain {

    inline std::shared_ptr<DataTexture> groundTexture(std::vector<unsigned char> px, int w, int h, bool isColour) {
        auto t = DataTexture::create(ImageData{std::move(px)}, w, h);
        if (isColour) t->colorSpace = ColorSpace::sRGB;
        t->magFilter = Filter::Linear;
        t->minFilter = Filter::LinearMipmapLinear;
        t->generateMipmaps = true;
        t->anisotropy = 16;
        t->wrapS = t->wrapT = TextureWrapping::Repeat;
        return t;
    }

    struct GroundPicture {

        using Colour = std::array<float, 3>;
        const int across, along;
        const float texelX, texelY;// metres
        const bool isRepeated;     // across too

        std::vector<float> height;// metres
        std::vector<Colour> colour;
        std::vector<float> there;// 1 where there is any

        GroundPicture(int across, int along, float wide, float high, bool isRepeated)
            : across(across), along(along), texelX(wide / static_cast<float>(across)), texelY(high / static_cast<float>(along)), isRepeated(isRepeated),
              height(static_cast<std::size_t>(across) * along), colour(height.size()), there(height.size()) {}

        // Lays something over the texels about a place: `at(dx, dy)`, in metres from it, says how much of it is there and
        // how high it is.
        struct Bit {
            float cover, up;
            Colour colour;
        };
        template<class Fn>
        void lay(float x, float y, float reach, Fn&& at) {
            int i0 = static_cast<int>(std::floor((x - reach) / texelX)), i1 = static_cast<int>((x + reach) / texelX) + 1;
            if (!isRepeated) i0 = std::max(i0, 0), i1 = std::min(i1, across - 1);
            const int j0 = static_cast<int>(std::floor((y - reach) / texelY)), j1 = static_cast<int>(std::ceil((y + reach) / texelY));
            for (int j = j0; j <= j1; ++j) {
                const std::size_t row = static_cast<std::size_t>(((j % along) + along) % along) * across;
                for (int i = i0; i <= i1; ++i) {
                    const Bit bit = at((static_cast<float>(i) + 0.5f) * texelX - x, (static_cast<float>(j) + 0.5f) * texelY - y);
                    if (bit.cover <= 0.f) continue;
                    const std::size_t k = row + ((i % across) + across) % across;
                    for (int c = 0; c < 3; ++c) colour[k][c] += (bit.colour[c] - colour[k][c]) * bit.cover;
                    height[k] += bit.up * bit.cover;
                    there[k] = std::max(there[k], bit.cover);
                }
            }
        }

        struct Maps {
            std::shared_ptr<Texture> colour, relief;
        };
        [[nodiscard]] Maps maps() const {
            std::vector<unsigned char> px(height.size() * 4), relief(px.size(), 255);
            ThreadPool::shared().parallelFor(0, along, [&](int j) {
                const auto h = [&](int i, int row) {
                    return height[static_cast<std::size_t>((row + along) % along) * across + (isRepeated ? (i + across) % across : std::clamp(i, 0, across - 1))];
                };
                for (int i = 0; i < across; ++i) {
                    const std::size_t k = static_cast<std::size_t>(j) * across + i;
                    for (int c = 0; c < 3; ++c) px[4 * k + c] = noise::toByte(colour[k][c]);
                    px[4 * k + 3] = noise::toByte(there[k]);
                    const Vector3 n = Vector3((h(i - 1, j) - h(i + 1, j)) / (2 * texelX), (h(i, j - 1) - h(i, j + 1)) / (2 * texelY), 1.f).normalize();
                    for (int c = 0; c < 3; ++c) relief[4 * k + c] = noise::toByte(0.5f + 0.5f * n[c]);
                }
            });
            return {groundTexture(std::move(px), across, along, true), groundTexture(std::move(relief), across, along, false)};
        }
    };

}// namespace threepp::terrain

#endif//THREEPP_GROUNDPICTURE_HPP
