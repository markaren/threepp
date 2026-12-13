#include "threepp/renderers/common/CloudNoise.hpp"

#include "threepp/extras/DataUtils.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace threepp {

    namespace {

        constexpr int N = CloudNoise::kSize;

        // A lattice point's value in [0, 1).
        float hash(std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t seed) {
            std::uint32_t h = x * 374761393u + y * 668265263u + z * 2654435761u + seed * 3266489917u;
            h = (h ^ (h >> 15)) * 2246822519u;
            h = (h ^ (h >> 13)) * 3266489917u;
            h ^= h >> 16;
            return static_cast<float>(h >> 8) * (1.f / 16777216.f);
        }

        // Value noise over `cells` lattice points an edge, wrapped, at the texels' centres.
        class ValueNoise {
        public:
            ValueNoise(int cells, std::uint32_t seed): cells_(cells), lattice_(static_cast<size_t>(cells) * cells * cells) {
                size_t i = 0;
                for (int z = 0; z < cells; ++z)
                    for (int y = 0; y < cells; ++y)
                        for (int x = 0; x < cells; ++x, ++i)
                            lattice_[i] = hash(x, y, z, seed);
                for (int t = 0; t < N; ++t) {
                    const float p = (static_cast<float>(t) + 0.5f) * static_cast<float>(cells) / static_cast<float>(N);
                    const int   c = static_cast<int>(p);
                    const float f = p - static_cast<float>(c);
                    lo_[t] = c % cells;
                    hi_[t] = (c + 1) % cells;
                    w_[t]  = f * f * (3.f - 2.f * f);
                }
            }

            [[nodiscard]] float at(int x, int y, int z) const {
                const auto row = [&](int yy, int zz) {
                    const float* r = lattice_.data() + static_cast<size_t>(zz * cells_ + yy) * cells_;
                    return r[lo_[x]] + (r[hi_[x]] - r[lo_[x]]) * w_[x];
                };
                const float a = row(lo_[y], lo_[z]), b = row(hi_[y], lo_[z]);
                const float c = row(lo_[y], hi_[z]), d = row(hi_[y], hi_[z]);
                const float ab = a + (b - a) * w_[y], cd = c + (d - c) * w_[y];
                return ab + (cd - ab) * w_[z];
            }

        private:
            int cells_;
            std::vector<float> lattice_;
            std::array<int, N> lo_{}, hi_{};
            std::array<float, N> w_{};
        };

        // Inverted Worley noise over `cells` cells an edge, one feature point in each, wrapped.
        class WorleyNoise {
        public:
            WorleyNoise(int cells, std::uint32_t seed): cells_(cells), points_(static_cast<size_t>(cells) * cells * cells) {
                size_t i = 0;
                for (int z = 0; z < cells; ++z)
                    for (int y = 0; y < cells; ++y)
                        for (int x = 0; x < cells; ++x, ++i)
                            points_[i] = {hash(x, y, z, seed), hash(x, y, z, seed + 1), hash(x, y, z, seed + 2)};
            }

            [[nodiscard]] float at(int x, int y, int z) const {
                const float scale = static_cast<float>(cells_) / static_cast<float>(N);
                const float px = (static_cast<float>(x) + 0.5f) * scale, py = (static_cast<float>(y) + 0.5f) * scale,
                            pz = (static_cast<float>(z) + 0.5f) * scale;
                const int ix = static_cast<int>(px), iy = static_cast<int>(py), iz = static_cast<int>(pz);
                const float fx = px - static_cast<float>(ix), fy = py - static_cast<float>(iy), fz = pz - static_cast<float>(iz);
                float best = 1.f;
                for (int dz = -1; dz <= 1; ++dz) {
                    const int cz = (iz + dz + cells_) % cells_;
                    for (int dy = -1; dy <= 1; ++dy) {
                        const int cy = (iy + dy + cells_) % cells_;
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int  cx = (ix + dx + cells_) % cells_;
                            const auto& o = points_[static_cast<size_t>((cz * cells_ + cy) * cells_ + cx)];
                            const float rx = static_cast<float>(dx) + o[0] - fx, ry = static_cast<float>(dy) + o[1] - fy,
                                        rz = static_cast<float>(dz) + o[2] - fz;
                            best = std::min(best, rx * rx + ry * ry + rz * rz);
                        }
                    }
                }
                return 1.f - std::sqrt(best);
            }

        private:
            int cells_;
            std::vector<std::array<float, 3>> points_;
        };

        // Each level from the one above, the mean of every 2x2x2 texels, in floats.
        std::vector<std::vector<float>> mipChain(std::vector<float> level0, int channels) {
            std::vector<std::vector<float>> levels{std::move(level0)};
            for (int l = 1, n = N / 2; l < CloudNoise::kMipLevels; ++l, n /= 2) {
                const auto& up = levels.back();
                const int   m  = n * 2;
                std::vector<float> down(static_cast<size_t>(n) * n * n * channels);
                ThreadPool::shared().parallelFor(0, n, [&](int z) {
                    size_t o = static_cast<size_t>(z) * n * n * channels;
                    for (int y = 0; y < n; ++y)
                        for (int x = 0; x < n; ++x)
                            for (int c = 0; c < channels; ++c, ++o) {
                                float s = 0.f;
                                for (int k = 0; k < 8; ++k) {
                                    const int xx = 2 * x + (k & 1), yy = 2 * y + ((k >> 1) & 1), zz = 2 * z + (k >> 2);
                                    s += up[static_cast<size_t>((zz * m + yy) * m + xx) * channels + c];
                                }
                                down[o] = s * 0.125f;
                            }
                }, 1);
                levels.push_back(std::move(down));
            }
            return levels;
        }

    }// namespace

    CloudNoise CloudNoise::bake() {
        std::vector<float> shape(static_cast<size_t>(N) * N * N * 2), detail(static_cast<size_t>(N) * N * N);
        const ValueNoise  a(kShapeCells, 1), b(kShapeCells * 2, 2), g(kShapeCells, 3);
        const WorleyNoise w0(kDetailCells, 10), w1(kDetailCells * 2, 20), w2(kDetailCells * 4, 30);
        ThreadPool::shared().parallelFor(0, N, [&](int z) {
            size_t i = static_cast<size_t>(z) * N * N;
            for (int y = 0; y < N; ++y)
                for (int x = 0; x < N; ++x, ++i) {
                    shape[i * 2]     = (a.at(x, y, z) * 0.5f + b.at(x, y, z) * 0.25f) / 0.75f;
                    shape[i * 2 + 1] = g.at(x, y, z);
                    detail[i] = w0.at(x, y, z) * 0.625f + w1.at(x, y, z) * 0.25f + w2.at(x, y, z) * 0.125f;
                }
        }, 1);

        CloudNoise out;
        for (const auto& level : mipChain(std::move(shape), 2)) {
            std::vector<std::uint8_t> bytes(level.size() * sizeof(std::uint16_t));
            constexpr int kRun = 1024;
            ThreadPool::shared().parallelFor(0, static_cast<int>((level.size() + kRun - 1) / kRun), [&](int r) {
                for (size_t i = static_cast<size_t>(r) * kRun; i < std::min(level.size(), static_cast<size_t>(r + 1) * kRun); ++i) {
                    const std::uint16_t half = DataUtils::toHalfFloat(level[i]);
                    std::memcpy(bytes.data() + i * sizeof(half), &half, sizeof(half));
                }
            });
            out.shape.push_back(std::move(bytes));
        }
        for (const auto& level : mipChain(std::move(detail), 1)) {
            std::vector<std::uint8_t> bytes(level.size());
            for (size_t i = 0; i < level.size(); ++i)
                bytes[i] = static_cast<std::uint8_t>(std::lround(std::clamp(level[i], 0.f, 1.f) * 255.f));
            out.detail.push_back(std::move(bytes));
        }
        return out;
    }

}// namespace threepp
