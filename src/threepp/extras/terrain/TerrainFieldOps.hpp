// Grid helpers shared by TerrainGenerator's erosion and surface bake. Private.

#ifndef THREEPP_TERRAIN_FIELDOPS_HPP
#define THREEPP_TERRAIN_FIELDOPS_HPP

#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace threepp::terrain::detail {

    // A square n×n lattice blurred by about a Gaussian of `sigma` cells: three box
    // passes, edges clamped.
    inline std::vector<float> blurred(const std::vector<float>& src, int n, float sigma) {
        const int r = std::max(1, static_cast<int>(std::lround((std::sqrt(4.f * sigma * sigma + 1.f) - 1.f) * 0.5f)));
        const float inv = 1.f / static_cast<float>(2 * r + 1);
        std::vector<float> a = src, b(src.size());

        const auto pass = [&](const std::vector<float>& in, std::vector<float>& out, int step, int lineStep) {
            ThreadPool::shared().parallelFor(0, n, [&](int line) {
                const float* s = in.data() + static_cast<size_t>(line) * lineStep;
                float* d = out.data() + static_cast<size_t>(line) * lineStep;
                const auto at = [&](int i) { return s[static_cast<size_t>(std::clamp(i, 0, n - 1)) * step]; };
                float sum = 0.f;
                for (int i = -r; i <= r; ++i) sum += at(i);
                for (int i = 0; i < n; ++i) {
                    d[static_cast<size_t>(i) * step] = sum * inv;
                    sum += at(i + r + 1) - at(i - r);
                }
            });
        };
        for (int k = 0; k < 3; ++k) {
            pass(a, b, 1, n);// along x
            pass(b, a, n, 1);// along z
        }
        return a;
    }

    // Bilinear sample of an n×n lattice at lattice coordinates, clamped.
    inline float bilinear(const std::vector<float>& f, int n, float x, float z) {
        x = std::clamp(x, 0.f, static_cast<float>(n - 1));
        z = std::clamp(z, 0.f, static_cast<float>(n - 1));
        const int ix = std::min(static_cast<int>(x), n - 2), iz = std::min(static_cast<int>(z), n - 2);
        const float tx = x - static_cast<float>(ix), tz = z - static_cast<float>(iz);
        const float* p = f.data() + static_cast<size_t>(iz) * n + ix;
        return (p[0] * (1.f - tx) + p[1] * tx) * (1.f - tz) + (p[n] * (1.f - tx) + p[n + 1] * tx) * tz;
    }

}// namespace threepp::terrain::detail

#endif// THREEPP_TERRAIN_FIELDOPS_HPP
