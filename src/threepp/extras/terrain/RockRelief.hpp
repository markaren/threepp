// Fields over a rectangle that repeats, for broken rock, concrete and what runs down them: noise, and the faces that
// rock breaks into. Metres. Any thread may read them.

#ifndef THREEPP_ROCKRELIEF_HPP
#define THREEPP_ROCKRELIEF_HPP

#include "threepp/math/Rng.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace threepp::terrain {

    // The whole number below, and where a number is in what repeats after n.
    inline int below(float u) {
        const int i = static_cast<int>(u);
        return u < static_cast<float>(i) ? i - 1 : i;
    }
    inline int wrapped(int i, int n) {
        if (i >= 0 && i < n) return i;
        i %= n;
        return i < 0 ? i + n : i;
    }

    // Smooth, with a deviation of about one, and so far from crest to crest along x and along y. Each further octave is
    // half as large and half as strong.
    class RepeatingNoise {

    public:
        RepeatingNoise(std::uint64_t seed, float width, float height, float alongX, float alongY, int octaves = 1) {
            math::Rng rng(seed);
            float share = 1.f, sum = 0.f;
            for (int i = 0; i < octaves; ++i) {
                Layer l;
                l.nx = std::max(1, static_cast<int>(std::lround(width / alongX)));
                l.ny = std::max(1, static_cast<int>(std::lround(height / alongY)));
                l.sx = static_cast<float>(l.nx) / width;
                l.sy = static_cast<float>(l.ny) / height;
                l.share = share;
                l.values.resize(static_cast<std::size_t>(l.nx) * l.ny);
                for (auto& v : l.values) v = rng.nextGaussian();
                sum += share * share;
                share *= 0.5f;
                alongX *= 0.5f;
                alongY *= 0.5f;
                layers_.push_back(std::move(l));
            }
            for (auto& l : layers_) l.share *= 1.35f / std::sqrt(sum);// what is lost between the values
        }

        [[nodiscard]] float operator()(float x, float y) const {
            float out = 0;
            for (const auto& l : layers_) {
                const float u = x * l.sx, v = y * l.sy;
                const int i = below(u), j = below(v);
                const auto a = weights(u - static_cast<float>(i)), b = weights(v - static_cast<float>(j));
                std::array<int, 4> at{};
                for (int k = 0; k < 4; ++k) at[k] = wrapped(i - 1 + k, l.nx);
                float sum = 0;
                for (int k = 0; k < 4; ++k) {
                    const float* row = &l.values[static_cast<std::size_t>(wrapped(j - 1 + k, l.ny)) * l.nx];
                    sum += b[k] * (a[0] * row[at[0]] + a[1] * row[at[1]] + a[2] * row[at[2]] + a[3] * row[at[3]]);
                }
                out += l.share * sum;
            }
            return out;
        }

        // At n places along one y, the first at x0 and each so much further than the last: a tenth of the work.
        [[nodiscard]] std::vector<float> row(float y, float x0, float step, int n) const {
            std::vector<float> out(static_cast<std::size_t>(n), 0.f), line;
            for (const auto& l : layers_) {
                const float v = y * l.sy;
                const int j = below(v);
                const auto b = weights(v - static_cast<float>(j));
                line.assign(static_cast<std::size_t>(l.nx) + 3, 0.f);// the last value before the first, and two after the last
                for (int k = 0; k < 4; ++k) {
                    const float* row = &l.values[static_cast<std::size_t>(wrapped(j - 1 + k, l.ny)) * l.nx];
                    for (int i = 0; i < l.nx; ++i) line[i + 1] += l.share * b[k] * row[i];
                }
                line[0] = line[l.nx];
                for (const int i : {1, 2}) line[l.nx + i] = line[i];
                const float u0 = x0 * l.sx, du = step * l.sx;
                for (int k = 0; k < n;) {
                    const int i = below(u0 + static_cast<float>(k) * du);
                    const float* p = &line[wrapped(i, l.nx)];
                    const float c1 = 0.5f * (p[2] - p[0]), c2 = p[0] - 2.5f * p[1] + 2.f * p[2] - 0.5f * p[3], c3 = 0.5f * (p[3] - p[0]) + 1.5f * (p[1] - p[2]);
                    const float from = u0 - static_cast<float>(i);
                    const int end = std::clamp(static_cast<int>(std::ceil((1.f - from) / du)), k + 1, n);
                    for (; k < end; ++k) {
                        const float t = from + static_cast<float>(k) * du;
                        out[k] += p[1] + t * (c1 + t * (c2 + t * c3));
                    }
                }
            }
            return out;
        }

    private:
        struct Layer {
            int nx, ny;
            float sx, sy, share;
            std::vector<float> values;
        };
        std::vector<Layer> layers_;

        static std::array<float, 4> weights(float t) {
            const float t2 = t * t, t3 = t2 * t;
            return {0.5f * (-t + 2.f * t2 - t3), 0.5f * (2.f - 5.f * t2 + 3.f * t3), 0.5f * (t + 4.f * t2 - 3.f * t3), 0.5f * (t3 - t2)};
        }
    };

    // Faces about `size` across, as rock breaks: they lie the few ways it splits, and where two meet the higher one is seen,
    // so the edges are hollow. Taken with a minus they are sharp.
    class Facets {

    public:
        struct Look {
            float size;
            float tilt;// their slopes, about
            float step;// how far they stand up and down, as a deviation
            float stretch = 1.6f, turn = 0.4f;
        };
        struct At {
            float height;
            float edge;// to the next face, as a difference in height
            float tone;// one of its own for each, with a deviation of one
        };

        Facets(std::uint64_t seed, float width, float height, const Look& look): fall_(1.6f * look.tilt / look.size) {
            math::Rng rng(seed);
            const float root = std::sqrt(look.stretch);
            nx_ = std::max(5, static_cast<int>(std::lround(width / (look.size * root))));
            ny_ = std::max(5, static_cast<int>(std::lround(height / (look.size / root))));
            dx_ = width / static_cast<float>(nx_);
            dy_ = height / static_cast<float>(ny_);
            const float c = std::cos(look.turn), s = std::sin(look.turn);
            a_ = c / root, b_ = s / root, c_ = -s * root, d_ = c * root;
            constexpr int kWays = 5;
            std::array<float, kWays> wayX{}, wayY{};
            for (int i = 1; i < kWays; ++i) {// the first lies flat
                const float at = look.turn + (static_cast<float>(i) + rng.nextFloat(-0.3f, 0.3f)) * 6.2831853f / (kWays - 1), steep = look.tilt * rng.nextFloat(1.0f, 1.9f);
                wayX[i] = steep * std::cos(at);
                wayY[i] = steep * std::sin(at);
            }
            planes_.resize(static_cast<std::size_t>(nx_) * ny_);
            for (auto& p : planes_) {
                const int way = rng.nextInt(0, kWays - 1);
                p.x = 0.5f + rng.nextFloat(-0.48f, 0.48f);
                p.y = 0.5f + rng.nextFloat(-0.48f, 0.48f);
                p.gx = wayX[way] + 0.25f * look.tilt * rng.nextGaussian();
                p.gy = wayY[way] + 0.25f * look.tilt * rng.nextGaussian();
                p.h = look.step * rng.nextGaussian();
                p.tone = rng.nextGaussian();
            }
        }

        // Reads them for a sixth of the work: it keeps what the places of a cell have in common, so the next one had better
        // be near.
        class Reader {

        public:
            explicit Reader(const Facets& of): of_(&of) {}

            [[nodiscard]] At operator()(float x, float y) {
                const int i = below(x / of_->dx_), j = below(y / of_->dy_);
                if (isNew_ || i != i_ || j != j_) enter(i, j);
                x -= static_cast<float>(i) * of_->dx_;
                y -= static_cast<float>(j) * of_->dy_;
                float nearest = 1e30f, top = -1e30f, second = -1e30f, own = 0.f;
                for (int k = 0; k < near_; ++k) nearest = std::min(nearest, offs_[k].at(x, y));
                for (int k = 0; k < high_; ++k) {
                    const float h = heights_[k].at(x, y);
                    if (h > top) {
                        second = top;
                        top = h;
                        own = heights_[k].tone;
                    } else if (h > second) {
                        second = h;
                    }
                }
                return {top + of_->fall_ * nearest, top - second, own};
            }

        private:
            // From the cell's corner. How far off a face's middle is, squared, and how high the face counts are both flat
            // over the cell, once what all faces have in common is left out.
            struct Flat {
                float base, alongX, alongY, tone;
                [[nodiscard]] float at(float x, float y) const { return base + alongX * x + alongY * y; }
            };
            const Facets* of_;
            int i_ = 0, j_ = 0, near_ = 0, high_ = 0;
            bool isNew_ = true;
            std::array<Flat, 25> offs_{}, heights_{};

            void enter(int i, int j) {
                isNew_ = false;
                i_ = i, j_ = j;
                const float dx = of_->dx_, dy = of_->dy_;
                // Only those that come first somewhere in the cell, or second.
                std::array<float, 25> leastOff, mostHigh;
                float off = 1e30f, high = -1e30f, higher = -1e30f;
                int n = 0;
                for (int down = -2; down <= 2; ++down) {
                    const Plane* row = &of_->planes_[static_cast<std::size_t>(wrapped(j + down, of_->ny_)) * of_->nx_];
                    for (int over = -2; over <= 2; ++over, ++n) {
                        const Plane& p = row[wrapped(i + over, of_->nx_)];
                        const float x = (static_cast<float>(over) + p.x) * dx, y = (static_cast<float>(down) + p.y) * dy;
                        const float u = of_->a_ * x + of_->b_ * y, v = of_->c_ * x + of_->d_ * y;
                        const Flat o{u * u + v * v, -2.f * (of_->a_ * u + of_->c_ * v), -2.f * (of_->b_ * u + of_->d_ * v), 0.f};
                        const Flat h{p.h - p.gx * x - p.gy * y - of_->fall_ * o.base, p.gx - of_->fall_ * o.alongX, p.gy - of_->fall_ * o.alongY, p.tone};
                        offs_[n] = o;
                        heights_[n] = h;
                        const auto range = [&](const Flat& f) {
                            const float a = f.alongX * dx, b = f.alongY * dy;
                            return std::pair{f.base + std::min(a, 0.f) + std::min(b, 0.f), f.base + std::max(a, 0.f) + std::max(b, 0.f)};
                        };
                        const auto [offLeast, offMost] = range(o);
                        const auto [highLeast, highMost] = range(h);
                        leastOff[n] = offLeast;
                        mostHigh[n] = highMost;
                        off = std::min(off, offMost);
                        high = std::max(high, std::min(higher, highLeast));
                        higher = std::max(higher, highLeast);
                    }
                }
                near_ = high_ = 0;
                for (int k = 0; k < n; ++k) {
                    if (leastOff[k] <= off) offs_[near_++] = offs_[k];
                    if (mostHigh[k] >= high) heights_[high_++] = heights_[k];
                }
            }
        };

    private:
        struct Plane {
            float x, y, gx, gy, h, tone;
        };
        int nx_, ny_;
        float fall_, dx_, dy_, a_, b_, c_, d_;
        std::vector<Plane> planes_;
    };

}// namespace threepp::terrain

#endif//THREEPP_ROCKRELIEF_HPP
