// Ways over the land, for what nobody drew exactly: trails and streams. The easiest one is looked for from square to
// square, and the line through these is then made smooth.

#ifndef THREEPP_CORRIDORWAY_HPP
#define THREEPP_CORRIDORWAY_HPP

#include "CorridorsImpl.hpp"

#include "threepp/extras/core/NoiseUtils.hpp"

#include <limits>
#include <queue>

namespace threepp::terrain {

    // From 0 to 1, a crest about every `size` metres.
    inline float wave(float x, float z, float size, unsigned int seed) {
        x /= size;
        z /= size;
        const int ix = static_cast<int>(std::floor(x)), iz = static_cast<int>(std::floor(z));
        const float u = noise::fade(x - static_cast<float>(ix)), v = noise::fade(z - static_cast<float>(iz));
        return mix(mix(noise::hash2(ix, iz, seed), noise::hash2(ix + 1, iz, seed), u),
                   mix(noise::hash2(ix, iz + 1, seed), noise::hash2(ix + 1, iz + 1, seed), u), v);
    }

    inline double lengthOf(const MapLine& line) {
        double out = 0;
        for (std::size_t i = 1; i < line.size(); ++i) out += (line[i] - line[i - 1]).length();
        return out;
    }

    // The same line in points evenly apart, straight from one of the old ones to the next.
    inline MapLine spaced(const MapLine& line, double step) {
        const double total = lengthOf(line);
        const int n = std::max(4, static_cast<int>(std::lround(total / step)));
        MapLine out;
        out.reserve(n + 1);
        std::size_t i = 1;
        double before = 0, span = (line[1] - line[0]).length();
        for (int k = 0; k <= n; ++k) {
            const double want = total * k / n;
            while (i + 1 < line.size() && before + span < want) {
                before += span;
                ++i;
                span = (line[i] - line[i - 1]).length();
            }
            out.push_back(line[i - 1] + (line[i] - line[i - 1]) * (span > 1e-9 ? std::min((want - before) / span, 1.0) : 0.0));
        }
        return out;
    }

    inline bool isBy(const MapLine& places, const MapPoint& p) {
        return std::ranges::any_of(places, [&](const MapPoint& q) { return (q - p).length() < 0.8; });
    }

    // Its ends stay where they are, and it goes on through these places.
    inline void ease(MapLine& line, const MapLine& through, int rounds) {
        for (int round = 0; round < rounds; ++round) {
            const MapLine p = line;
            for (std::size_t i = 1; i + 1 < p.size(); ++i) {
                if (!isBy(through, p[i])) line[i] = p[i] * 0.5 + (p[i - 1] + p[i + 1]) * 0.25;
            }
        }
    }

    // Bends sharper than this radius made wider, each where it is.
    inline void widen(MapLine& line, const MapLine& through, double radius, double step) {
        for (int round = 0; round < 60; ++round) {
            const MapLine p = line;
            bool any = false;
            for (std::size_t i = 2; i + 2 < p.size(); ++i) {
                const MapPoint a = p[i] - p[i - 2], b = p[i + 2] - p[i];
                const double turn = std::abs(std::atan2(a.x * b.z - a.z * b.x, a.x * b.x + a.z * b.z));
                if (turn * radius <= 0.5 * (a.length() + b.length()) || isBy(through, p[i])) continue;
                any = true;
                for (std::size_t k = i - 1; k <= i + 1; ++k) line[k] = p[k] * 0.5 + (p[k - 1] + p[k + 1]) * 0.25;
            }
            if (!any) return;
            if (round % 10 == 9) line = spaced(line, step);
        }
    }

    // The land between two places in squares.
    class WayGrid {

    public:
        // So far around them too.
        WayGrid(const MapPoint& from, const MapPoint& to, double around, double finest) {
            const double wide = std::abs(to.x - from.x) + 2 * around, high = std::abs(to.z - from.z) + 2 * around;
            cell_ = std::max(finest, std::sqrt(wide * high / 60000.0));
            x0_ = std::min(from.x, to.x) - around;
            z0_ = std::min(from.z, to.z) - around;
            nx_ = static_cast<int>(wide / cell_) + 2;
            nz_ = static_cast<int>(high / cell_) + 2;
        }

        // The easiest way. `effort(a, b, run)`: what it takes to go a metre from the one square to the other, at least 1, and
        // `squareTurn` that of a right angle, in metres. `heading`: which way one comes from the leg before, or -1; and then
        // from this one.
        template<class Effort>
        [[nodiscard]] MapLine easiest(const MapPoint& from, const MapPoint& to, int& heading, float squareTurn, const Effort& effort) const {

            static constexpr std::array<std::pair<int, int>, 16> kMoves{{{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1},
                                                                         {2, 1}, {2, -1}, {-2, 1}, {-2, -1}, {1, 2}, {1, -2}, {-1, 2}, {-1, -2}}};
            const auto nearest = [&](const MapPoint& p) {
                return std::pair{std::clamp(static_cast<int>(std::lround((p.x - x0_) / cell_)), 0, nx_ - 1), std::clamp(static_cast<int>(std::lround((p.z - z0_) / cell_)), 0, nz_ - 1)};
            };
            const auto [si, sj] = nearest(from);
            const auto [gi, gj] = nearest(to);
            // By place and by the way one came there, for to turn costs something too: else it would go to and fro up a slope
            // in steps of a metre.
            constexpr int kWays = static_cast<int>(kMoves.size());
            std::array<std::array<float, kWays>, kWays> turning{};
            for (int k = 0; k < kWays; ++k) {
                for (int l = 0; l < kWays; ++l) {
                    const auto [a, b] = kMoves[k];
                    const auto [c, d] = kMoves[l];
                    const auto back = static_cast<float>(1.0 - (a * c + b * d) / (std::hypot(a, b) * std::hypot(c, d)));
                    turning[k][l] = squareTurn * back * back;
                }
            }
            const int start = static_cast<int>(at(si, sj)), goal = static_cast<int>(at(gi, gj));
            std::vector<float> cost(static_cast<std::size_t>(nx_) * nz_ * kWays, std::numeric_limits<float>::max());
            std::vector<int> before(cost.size(), -1);
            std::vector<char> done(cost.size(), 0);
            std::priority_queue<std::pair<float, int>, std::vector<std::pair<float, int>>, std::greater<>> next;
            const auto left = [&, gi = gi, gj = gj](int i, int j) { return static_cast<float>(cell_ * std::hypot(i - gi, j - gj)); };
            for (int k = 0; k < kWays; ++k) {
                if (heading >= 0 && k != heading) continue;
                cost[start * kWays + k] = 0;
                next.emplace(left(si, sj), start * kWays + k);
            }
            int last = -1;
            while (!next.empty()) {
                const int state = next.top().second, here = state / kWays, came = state % kWays;
                next.pop();
                if (done[state]) continue;
                done[state] = 1;
                if (here == goal) {
                    last = state;
                    break;
                }
                const int i = here % nx_, j = here / nx_;
                for (int k = 0; k < kWays; ++k) {
                    const auto [di, dj] = kMoves[k];
                    const int a = i + di, b = j + dj;
                    if (a < 0 || b < 0 || a >= nx_ || b >= nz_) continue;
                    const std::size_t there = at(a, b), into = there * kWays + k;
                    if (done[into]) continue;
                    if (here == start && heading >= 0 && turning[came][k] > squareTurn) continue;// nor straight back from a point
                    const auto run = static_cast<float>(cell_ * std::hypot(di, dj));
                    const float c = cost[state] + turning[came][k] + run * effort(here, there, run);
                    if (c >= cost[into]) continue;
                    cost[into] = c;
                    before[into] = state;
                    next.emplace(c + left(a, b), static_cast<int>(into));
                }
            }
            heading = last < 0 ? -1 : last % kWays;
            MapLine out{to};
            for (int k = last < 0 ? -1 : before[last]; k >= 0 && k / kWays != start; k = before[k]) out.push_back(place(k / kWays % nx_, k / kWays / nx_));
            out.push_back(from);
            std::reverse(out.begin(), out.end());
            return out;
        }

    protected:
        double x0_, z0_, cell_;
        int nx_, nz_;

        [[nodiscard]] std::size_t count() const { return static_cast<std::size_t>(nx_) * nz_; }
        [[nodiscard]] std::size_t at(int i, int j) const { return static_cast<std::size_t>(j) * nx_ + i; }
        [[nodiscard]] MapPoint place(int i, int j) const { return {x0_ + i * cell_, z0_ + j * cell_}; }
    };

}// namespace threepp::terrain

#endif//THREEPP_CORRIDORWAY_HPP
