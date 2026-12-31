// Cuts flat pieces that are too long for the sheet across, as a strap (see extras/geometry/Unwrap.hpp).
//
// All pieces go onto the sheet by one scale, so one that is longer than the sheet would hold back all the others. It is cut
// between its triangles, and its parts stay as flat as they are.

#ifndef THREEPP_UNWRAP_SHORTEN_HPP
#define THREEPP_UNWRAP_SHORTEN_HPP

#include "Cut.hpp"
#include "Pack.hpp"

#include <map>
#include <unordered_set>

namespace threepp::unwrapping {

    // How a piece lies when it is upright: how long and wide it is then, and the side of the smallest sheet that takes it,
    // turned in any of the ways that packed() tries.
    struct Extent {
        double angle = 0, low = 0;
        Point2 size;
        double side = 0;

        explicit Extent(const std::vector<Point2>& points): angle(detail::upright({points})), side(1e300) {
            for (int turn = 0; turn < 4; ++turn) {
                const Placing turned{angle + turn * 0.25 * std::numbers::pi, {}};
                Point2 from{1e300, 1e300}, to{-1e300, -1e300};
                for (const auto& p : points) {
                    const Point2 q = turned(p, 1.);
                    from = {std::min(from.x, q.x), std::min(from.y, q.y)}, to = {std::max(to.x, q.x), std::max(to.y, q.y)};
                }
                if (turn == 0) low = from.x, size = to - from;
                side = std::min(side, std::max(to.x - from.x, to.y - from.y));
            }
        }
    };

    class Shortener {

    public:
        Shortener(const Surface& s, const std::vector<int>& triangles, const std::vector<std::array<Point2, 3>>& uv)
            : triangles_(triangles), uv_(uv), beside_(3 * triangles.size(), -1), part_(triangles.size(), -1) {
            std::unordered_map<int, int> number;
            number.reserve(2 * triangles.size());
            for (std::size_t i = 0; i < triangles.size(); ++i) number.emplace(triangles[i], static_cast<int>(i));
            for (std::size_t e = 0; e < beside_.size(); ++e) {
                const int o = s.across[3 * static_cast<std::size_t>(triangles[e / 3]) + e % 3];
                const auto it = o < 0 ? number.end() : number.find(o / 3);
                if (it == number.end()) continue;
                const auto other = 3 * static_cast<std::size_t>(it->second) + static_cast<std::size_t>(o) % 3;
                if (same(at(e), at(after(other))) && same(at(after(e)), at(other))) beside_[e] = static_cast<int>(other);// else it is slit there
            }
        }

        // Its parts, each of which fits a sheet with sides of `longest` as far as its triangles allow; none if that makes it
        // hardly shorter, as when they are as long as it is.
        std::vector<std::pair<std::vector<int>, Laid>> parts(double longest) {
            std::vector<std::vector<int>> open(1), done;
            open[0].resize(triangles_.size());
            std::iota(open[0].begin(), open[0].end(), 0);
            const double whole = extent(open[0]).side;
            double most = 0;
            while (!open.empty()) {
                auto body = std::move(open.back());
                open.pop_back();
                const Extent now = extent(body);
                auto cut = now.side > longest ? halves(body, now, longest) : std::vector<std::vector<int>>{};
                if (cut.empty()) most = std::max(most, now.side), done.push_back(std::move(body));
                else
                    open.insert(open.end(), std::make_move_iterator(cut.begin()), std::make_move_iterator(cut.end()));
            }
            std::vector<std::pair<std::vector<int>, Laid>> out;
            if (most > 0.75 * whole) return out;
            for (std::size_t p = 0; p < done.size(); ++p) {
                std::sort(done[p].begin(), done[p].end());
                for (const int i : done[p]) part_[static_cast<std::size_t>(i)] = static_cast<int>(p);
            }
            for (const auto& body : done) out.push_back(taken(body));
            return out;
        }

    private:
        const std::vector<int>& triangles_;
        const std::vector<std::array<Point2, 3>>& uv_;
        std::vector<int> beside_;// of each side the one it is joined to, or -1
        std::vector<int> part_;  // which of the bodies in question each triangle belongs to, or -1

        static bool same(const Point2& a, const Point2& b) { return a.x == b.x && a.y == b.y; }
        [[nodiscard]] const Point2& at(std::size_t corner) const { return uv_[corner / 3][corner % 3]; }
        [[nodiscard]] double length(std::size_t side) const { return std::hypot(at(after(side)).x - at(side).x, at(after(side)).y - at(side).y); }

        [[nodiscard]] Extent extent(const std::vector<int>& body) const {
            std::vector<Point2> points;
            points.reserve(3 * body.size());
            for (const int i : body) points.insert(points.end(), uv_[static_cast<std::size_t>(i)].begin(), uv_[static_cast<std::size_t>(i)].end());
            return Extent(points);
        }

        template<class Do>
        void neighbours(int triangle, const Do& visit) const {// with the side they share
            for (std::size_t e = 3 * static_cast<std::size_t>(triangle), end = e + 3; e < end; ++e)
                if (beside_[e] >= 0) visit(e, beside_[e] / 3);
        }

        // In two, straight across the long way, or in more where that leaves several; none if they aren't smaller.
        std::vector<std::vector<int>> halves(const std::vector<int>& body, const Extent& now, double longest) {
            const Placing turned{now.angle, {}};
            const auto along = [&](int i) {// from 0 to 1
                const auto& t = uv_[static_cast<std::size_t>(i)];
                return (turned((t[0] + t[1] + t[2]) * (1. / 3.), 1.).x - now.low) / now.size.x;
            };
            const auto part = [&](int i) -> int& { return part_[static_cast<std::size_t>(i)]; };

            // About where it leaves so many whole lengths on either side, but where the cut is shortest.
            constexpr int kTries = 64;
            const double wanted = std::max(2., std::ceil(now.size.x / longest)), about = std::floor(wanted / 2) / wanted, room = 0.3 / wanted;
            std::array<double, kTries + 1> cost{};// of a cut behind the k-th place
            const auto place = [&](int i) { return std::clamp(static_cast<int>(std::ceil((along(i) - about + room) / (2 * room) * kTries)), 0, kTries); };
            for (const int i : body) part(i) = 0;
            for (const int i : body)
                neighbours(i, [&](std::size_t side, int o) {
                    if (part(o) < 0 || place(i) >= place(o)) return;
                    cost[static_cast<std::size_t>(place(i))] += length(side), cost[static_cast<std::size_t>(place(o))] -= length(side);
                });
            std::partial_sum(cost.begin(), cost.end(), cost.begin());
            int best = kTries / 2;
            for (int k = 0; k < kTries; ++k)
                if (cost[static_cast<std::size_t>(k)] < 0.999 * cost[static_cast<std::size_t>(best)]) best = k;

            // What hangs together on either side of it.
            constexpr int kNone = std::numeric_limits<int>::max();
            for (const int i : body) part(i) = kNone;
            std::vector<std::vector<int>> found;
            std::vector<double> area;
            for (const int first : body) {
                if (part(first) != kNone) continue;
                const auto number = static_cast<int>(found.size());
                auto& of = found.emplace_back(1, first);
                part(first) = number;
                area.push_back(0);
                for (std::size_t k = 0; k < of.size(); ++k) {
                    const auto& t = uv_[static_cast<std::size_t>(of[k])];
                    area.back() += 0.5 * std::abs(cross(t[1] - t[0], t[2] - t[0]));
                    neighbours(of[k], [&](std::size_t, int o) {
                        if (part(o) == kNone && (place(o) <= best) == (place(first) <= best)) part(o) = number, of.push_back(o);
                    });
                }
            }
            // Scraps, the smallest first, go to what they share most with.
            const double all = std::accumulate(area.begin(), area.end(), 0.);
            std::vector<std::size_t> order(found.size());
            std::iota(order.begin(), order.end(), std::size_t{0});
            std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return area[a] < area[b]; });
            for (const std::size_t scrap : order) {
                if (area[scrap] > 0.02 * all) break;
                std::map<int, double> shared;
                for (const int i : found[scrap])
                    neighbours(i, [&](std::size_t side, int o) {
                        if (part(o) >= 0 && part(o) != static_cast<int>(scrap)) shared[part(o)] += length(side);
                    });
                if (shared.empty()) continue;
                const int to = std::max_element(shared.begin(), shared.end(), [](const auto& a, const auto& b) { return a.second < b.second; })->first;
                for (const int i : found[scrap]) part(i) = to, found[static_cast<std::size_t>(to)].push_back(i);
                area[static_cast<std::size_t>(to)] += area[scrap];
                found[scrap].clear();
            }
            std::erase_if(found, [](const auto& of) { return of.empty(); });
            for (const int i : body) part(i) = -1;

            const bool smaller = found.size() > 1 && std::all_of(found.begin(), found.end(), [&](const auto& of) {
                const Point2 size = extent(of).size;
                return size.x * size.y < 0.8 * now.size.x * now.size.y;
            });
            return smaller ? found : std::vector<std::vector<int>>{};
        }

        // One of them on its own, with the rims it has now.
        [[nodiscard]] std::pair<std::vector<int>, Laid> taken(const std::vector<int>& body) const {
            const auto open = [&](std::size_t e) { return beside_[e] < 0 || part_[static_cast<std::size_t>(beside_[e]) / 3] != part_[e / 3]; };
            std::pair<std::vector<int>, Laid> out;
            auto& [triangles, laid] = out;
            laid.whole = true;
            std::unordered_set<std::size_t> seen;
            for (const int i : body) {
                triangles.push_back(triangles_[static_cast<std::size_t>(i)]);
                laid.uv.push_back(uv_[static_cast<std::size_t>(i)]);
                for (std::size_t first = 3 * static_cast<std::size_t>(i), end = first + 3; first < end; ++first) {
                    if (!open(first) || seen.contains(first)) continue;
                    auto& rim = laid.rims.emplace_back();
                    for (std::size_t e = first; seen.insert(e).second;) {
                        rim.push_back(at(e));
                        for (e = after(e); !open(e);) e = after(static_cast<std::size_t>(beside_[e]));
                    }
                }
            }
            return out;
        }
    };

}// namespace threepp::unwrapping

#endif//THREEPP_UNWRAP_SHORTEN_HPP
