// Fits flat pieces onto one square sheet by their real outlines (see extras/geometry/Unwrap.hpp).
//
// The sheet is a grid of bits. The largest piece goes first, each as low as it fits, turned the way that suits it best;
// small ones end up in the hollows of large ones. Which scale is the largest that still fits is tried out.

#ifndef THREEPP_UNWRAP_PACK_HPP
#define THREEPP_UNWRAP_PACK_HPP

#include "Flatten.hpp"

#include "threepp/utils/ThreadPool.hpp"

#include <bit>
#include <cstdint>
#include <optional>
#include <tuple>

namespace threepp::unwrapping {

    struct Placing {
        double angle = 0;
        Point2 to;// after the turn and the scale
        [[nodiscard]] Point2 operator()(const Point2& p, double scale) const {
            const double c = std::cos(angle) * scale, s = std::sin(angle) * scale;
            return {c * p.x - s * p.y + to.x, s * p.x + c * p.y + to.y};
        }
    };

    struct Packing {
        double scale = 0;// of the sheet's side, for each unit of length
        std::vector<Placing> of;
    };

    namespace detail {

        using Word = std::uint64_t;

        // The cells a piece touches.
        struct Mask {
            int w = 0, h = 0, words = 0;
            std::vector<Word> bits;

            Mask(int w, int h): w(w), h(h), words((w + 63) / 64), bits(static_cast<std::size_t>(words) * static_cast<std::size_t>(h), 0) {}
            [[nodiscard]] const Word* row(int y) const { return bits.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(words); }
            Word* row(int y) { return bits.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(words); }

            void fill(int y, int from, int to) {// both ends included
                if (y < 0 || y >= h) return;
                from = std::max(from, 0), to = std::min(to, w - 1);
                for (int x = from; x <= to;) {
                    const int bit = x % 64, n = std::min(64 - bit, to - x + 1);
                    row(y)[x / 64] |= (n == 64 ? ~Word{0} : ((Word{1} << n) - 1)) << bit;
                    x += n;
                }
            }
        };

        inline Mask drawn(const std::vector<std::vector<Point2>>& rims, int w, int h) {
            Mask m(w, h);
            std::vector<std::vector<double>> crossing(static_cast<std::size_t>(h));
            for (const auto& rim : rims) {
                for (std::size_t i = 0; i < rim.size(); ++i) {
                    Point2 a = rim[i], b = rim[(i + 1) % rim.size()];
                    if (a.y > b.y) std::swap(a, b);
                    const double lean = b.y > a.y ? (b.x - a.x) / (b.y - a.y) : 0.;
                    for (int y = static_cast<int>(std::floor(a.y)); y <= static_cast<int>(std::floor(b.y)); ++y) {
                        const double from = std::max(a.y, static_cast<double>(y)), to = std::min(b.y, y + 1.);
                        double p = a.x + lean * (from - a.y), q = a.x + lean * (to - a.y);
                        if (b.y <= a.y) p = a.x, q = b.x;
                        m.fill(y, static_cast<int>(std::floor(std::min(p, q))), static_cast<int>(std::floor(std::max(p, q))));
                        if (const double middle = y + 0.5; y >= 0 && y < h && a.y <= middle && b.y > middle) crossing[static_cast<std::size_t>(y)].push_back(a.x + lean * (middle - a.y));
                    }
                }
            }
            for (int y = 0; y < h; ++y) {
                auto& c = crossing[static_cast<std::size_t>(y)];
                std::sort(c.begin(), c.end());
                for (std::size_t i = 0; i + 1 < c.size(); i += 2) m.fill(y, static_cast<int>(std::ceil(c[i] - 0.5)), static_cast<int>(std::floor(c[i + 1] - 0.5)));
            }
            return m;
        }

        // With all the cells that another piece must stay out of for `by` of them to be free between the two.
        inline Mask grown(const Mask& m, int by) {
            Mask g(m.w + 2 * by, m.h + 2 * by);
            for (int dy = -by; dy <= by; ++dy) {
                const int up = std::max(std::abs(dy) - 1, 0), reach = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(by * by - up * up))));
                for (int y = 0; y < m.h; ++y) {
                    const Word* r = m.row(y);
                    for (int x = 0; x < m.w;) {
                        const Word rest = r[x / 64] >> (x % 64);
                        if (rest == 0) {
                            x = (x / 64 + 1) * 64;
                            continue;
                        }
                        x += std::countr_zero(rest);
                        int end = x;
                        while (end < m.w && (r[end / 64] >> (end % 64) & 1)) ++end;
                        g.fill(y + by + dy, x + by - reach, end - 1 + by + reach);
                        x = end;
                    }
                }
            }
            return g;
        }

        // The runs of cells in each row of a mask, those first that are likeliest to hit something: long ones, and of those
        // that are about as long, not one after the other but from all over it.
        struct Runs {
            struct Run {
                int y, from, count;
                int level;// 2^level is the most that isn't longer
            };
            int w = 0, h = 0;
            std::vector<Run> all;

            explicit Runs(const Mask& m): w(m.w), h(m.h) {
                std::vector<Run> found;
                for (int y = 0; y < m.h; ++y) {
                    const Word* r = m.row(y);
                    for (int x = 0; x < m.w;) {
                        const Word rest = r[x / 64] >> (x % 64);
                        if (rest == 0) {
                            x = (x / 64 + 1) * 64;
                            continue;
                        }
                        x += std::countr_zero(rest);
                        int end = x;
                        while (end < m.w && (r[end / 64] >> (end % 64) & 1)) ++end;
                        found.push_back({y, x, end - x, std::bit_width(static_cast<unsigned int>(end - x)) - 1});
                        x = end;
                    }
                }
                all.reserve(found.size());
                for (std::size_t step = std::bit_ceil(found.size()); step > 0; step /= 2)
                    for (std::size_t i = step - 1; i < found.size(); i += step)
                        if (step == std::bit_ceil(found.size()) || (i + 1) / step % 2 == 1) all.push_back(found[i]);
                std::stable_sort(all.begin(), all.end(), [](const Run& a, const Run& b) { return a.level > b.level; });
            }
        };

        class Grid {

        public:
            explicit Grid(int side): side_(side), words_(side / 64 + 1), stride_(2 * words_ + 1), levels_(std::bit_width(static_cast<unsigned int>(side))),
                                     taken_(static_cast<std::size_t>(levels_) * static_cast<std::size_t>(side) * static_cast<std::size_t>(stride_), ~Word{0}), widest_(static_cast<std::size_t>(side), side) {
                for (int y = 0; y < side; ++y) {
                    Word* t = row(0, y);
                    std::fill(t, t + side / 64, Word{0});
                    t[side / 64] = ~Word{0} << (side % 64);
                    spread(y);
                }
            }

            // The lowest place for it, and the leftmost there; `below`: only if its top ends up under this.
            [[nodiscard]] bool find(const Runs& r, int below, int& x, int& y) const {
                if (r.w > side_ || r.h > side_) return false;
                for (y = 0; y + r.h <= side_ && y + r.h < below; ++y) {
                    if (std::any_of(r.all.begin(), r.all.begin() + std::min<std::ptrdiff_t>(4, std::ssize(r.all)), [&](const auto& run) { return widest_[static_cast<std::size_t>(y + run.y)] < run.count; })) continue;
                    for (int i = 0; i < words_; ++i) {// 64 places at a time
                        Word bad = 0;
                        for (const auto& run : r.all) {
                            const Word* t = row(run.level, y + run.y) + i;
                            bad |= from(t, run.from) | from(t, run.from + run.count - (1 << run.level));
                            if (bad == ~Word{0}) break;
                        }
                        if (bad == ~Word{0}) continue;
                        x = 64 * i + std::countr_one(bad);
                        return true;
                    }
                }
                return false;
            }

            // With its first cell at (x, y), which may lie outside.
            void put(const Runs& r, int x, int y) {
                for (const auto& run : r.all) {
                    if (y + run.y < 0 || y + run.y >= side_) continue;
                    Word* t = row(0, y + run.y);
                    const int end = std::min(x + run.from + run.count, side_);
                    for (int i = std::max(x + run.from, 0); i < end;) {
                        const int bit = i % 64, n = std::min(64 - bit, end - i);
                        t[i / 64] |= (n == 64 ? ~Word{0} : ((Word{1} << n) - 1)) << bit;
                        i += n;
                    }
                }
                for (int j = std::max(y, 0); j < std::min(y + r.h, side_); ++j) {
                    const Word* t = row(0, j);
                    int most = 0, free = 0;
                    for (int i = 0; i < side_;) {
                        const Word rest = t[i / 64] >> (i % 64);
                        const int left = std::min(64 - i % 64, side_ - i);
                        if ((rest & 1) == 0) {
                            const int n = rest == 0 ? left : std::min(left, std::countr_zero(rest));
                            free += n, i += n;
                            most = std::max(most, free);
                        } else {
                            free = 0;
                            i += std::min(left, std::countr_one(rest));
                        }
                    }
                    widest_[static_cast<std::size_t>(j)] = most;
                    spread(j);
                }
            }

        private:
            int side_, words_, stride_, levels_;
            // Of each cell whether it or any of the 2^level - 1 after it is taken, for each level. Beyond the sheet all are.
            std::vector<Word> taken_;
            std::vector<int> widest_;// of the free runs in each row

            [[nodiscard]] const Word* row(int level, int y) const { return taken_.data() + (static_cast<std::size_t>(level) * static_cast<std::size_t>(side_) + static_cast<std::size_t>(y)) * static_cast<std::size_t>(stride_); }
            Word* row(int level, int y) { return const_cast<Word*>(std::as_const(*this).row(level, y)); }

            // The 64 cells that begin `by` after these.
            [[nodiscard]] static Word from(const Word* t, int by) { return t[by / 64] >> (by % 64) | t[by / 64 + 1] << 1 << (63 - by % 64); }

            void spread(int y) {
                for (int level = 1; level < levels_; ++level) {
                    const Word* t = row(level - 1, y);
                    Word* to = row(level, y);
                    for (int i = 0; i < words_; ++i) to[i] = t[i] | from(t + i, 1 << (level - 1));
                }
            }
        };

        // The turn that lets it into the smallest box.
        inline double upright(const std::vector<std::vector<Point2>>& rims) {
            std::vector<Point2> p;
            for (const auto& r : rims) p.insert(p.end(), r.begin(), r.end());
            std::sort(p.begin(), p.end(), [](const Point2& a, const Point2& b) { return std::tie(a.x, a.y) < std::tie(b.x, b.y); });
            std::vector<Point2> hull;
            for (int side = 0; side < 2; ++side) {
                const std::size_t from = hull.size();
                for (const auto& q : p) {
                    while (hull.size() >= from + 2 && cross(hull.back() - hull[hull.size() - 2], q - hull.back()) <= 0.) hull.pop_back();
                    hull.push_back(q);
                }
                if (!hull.empty()) hull.pop_back();
                std::reverse(p.begin(), p.end());
            }
            double best = 1e300, angle = 0;
            for (std::size_t i = 0; i < hull.size(); ++i) {
                const Point2 e = hull[(i + 1) % hull.size()] - hull[i];
                const double size = std::sqrt(dot(e, e));
                if (size <= 0.) continue;
                const Point2 u = e * (1. / size);
                double l = 1e300, r = -1e300, t = -1e300;
                for (const auto& q : hull) l = std::min(l, dot(q, u)), r = std::max(r, dot(q, u)), t = std::max(t, cross(u, q - hull[i]));
                if (const double box = (r - l) * t; box < best) best = box, angle = -std::atan2(u.y, u.x) + (t > r - l ? 0.5 * std::numbers::pi : 0.);
            }
            return angle;
        }

    }// namespace detail

    // `margin`: what stays free round each piece, as a share of the sheet's side; `cells`: how finely it is laid out.
    inline Packing packed(const std::vector<std::vector<std::vector<Point2>>>& pieces, double margin, int cells) {
        Packing best;
        const std::size_t n = pieces.size();
        if (n == 0) return best;
        struct Turned {
            double angle;
            Point2 low, size;
            std::vector<std::vector<Point2>> rims;
        };
        std::vector<std::vector<Turned>> ways(n);
        std::vector<double> area(n, 0.), round(n, 0.);
        ThreadPool::shared().parallelFor(0, static_cast<int>(n), [&](int k) {
            const auto& rims = pieces[static_cast<std::size_t>(k)];
            for (const auto& r : rims)
                for (std::size_t i = 0; i < r.size(); ++i) {
                    const Point2 &p = r[i], &q = r[(i + 1) % r.size()];
                    area[static_cast<std::size_t>(k)] += 0.5 * cross(p - r[0], q - r[0]);
                    round[static_cast<std::size_t>(k)] += std::hypot(q.x - p.x, q.y - p.y);
                }
            const double first = detail::upright(rims);
            for (int turn = 0; turn < 8; ++turn) {
                Turned t{first + turn * 0.25 * std::numbers::pi, {1e300, 1e300}, {-1e300, -1e300}, rims};
                const Placing turned{t.angle, {}};
                for (auto& r : t.rims)
                    for (auto& p : r) {
                        p = turned(p, 1.);
                        t.low = {std::min(t.low.x, p.x), std::min(t.low.y, p.y)}, t.size = {std::max(t.size.x, p.x), std::max(t.size.y, p.y)};
                    }
                t.size = t.size - t.low;
                ways[static_cast<std::size_t>(k)].push_back(std::move(t));
            }
        }, 1);
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        const auto bulk = [&](std::size_t k) { return std::max(ways[k][0].size.x, ways[k][0].size.y); };
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return bulk(a) > bulk(b); });

        const int gap = std::max(1, static_cast<int>(std::ceil(margin * cells)));
        const auto attempt = [&](double scale) {// cells to a unit
            Packing p;
            detail::Grid grid(cells - gap);// half the gap is left along the sheet's own rim
            p.of.resize(n);
            for (std::size_t rank = 0; rank < n; ++rank) {
                const std::size_t k = order[rank];
                int below = cells + 1, x = 0, y = 0;
                const Turned* way = nullptr;
                std::optional<detail::Mask> mask;
                for (std::size_t turn = 0; turn < ways[k].size(); turn += rank < 300 ? 1 : 4) {// it matters little how the small ones lie
                    const Turned& t = ways[k][turn == 4 ? 2 : turn];
                    const int w = static_cast<int>(std::floor(t.size.x * scale)) + 1, h = static_cast<int>(std::floor(t.size.y * scale)) + 1;
                    if (w > cells - gap || h > cells - gap) continue;
                    auto rims = t.rims;
                    for (auto& r : rims)
                        for (auto& q : r) q = (q - t.low) * scale;
                    detail::Mask m = detail::drawn(rims, w, h);
                    // What is there already has been grown by the gap, so that this needn't be.
                    if (int i = 0, j = 0; grid.find(detail::Runs(m), below, i, j)) x = i, y = j, below = j + h, way = &t, mask = std::move(m);
                }
                if (!way) return Packing{};
                grid.put(detail::Runs(detail::grown(*mask, gap)), x - gap, y - gap);
                p.of[k] = {way->angle, {(x + 0.5 * gap - way->low.x * scale) / cells, (y + 0.5 * gap - way->low.y * scale) / cells}};
            }
            p.scale = scale / cells;
            return p;
        };
        // Several scales at a time, about the one at which the cells they touch and half the gap round each would just fill
        // the sheet. They can't do better than fill it, and there can be too many of them at any scale.
        const double all = std::max(std::accumulate(area.begin(), area.end(), 0.), 1e-300), rims = std::accumulate(round.begin(), round.end(), 0.) * (2. / std::numbers::pi + 0.5 * gap);
        const double room = static_cast<double>(cells) * cells - static_cast<double>(n) * (1. + 2. * gap + 0.25 * std::numbers::pi * gap * gap);
        if (room <= 0.) return best;
        const double top = std::sqrt(room / all);
        double high = std::min(top, 1.15 * 2. * room / (rims + std::sqrt(rims * rims + 4. * all * room))), low = 0;
        for (int tries = 0; tries < 12 && (low == 0 || high / low > 1.004); ++tries) {
            constexpr int kTries = 12;
            std::array<Packing, kTries> tried;
            const double from = low == 0 ? high * 0.6 : low;
            const auto scaleOf = [&](int i) { return from * std::pow(high / from, (i + (low == 0 ? 0. : 1.)) / (kTries + 1.)); };
            ThreadPool::shared().parallelFor(0, kTries, [&](int i) { tried[static_cast<std::size_t>(i)] = attempt(scaleOf(i)); }, 1);
            int fits = -1;
            for (int i = 0; i < kTries; ++i)
                if (tried[static_cast<std::size_t>(i)].scale > 0.) fits = i;
            if (fits < 0) {
                if (low == 0) high = from;
                else high = scaleOf(0);
                continue;
            }
            const double beyond = fits + 1 < kTries ? scaleOf(fits + 1) : low == 0 ? std::min(top, 1.3 * high) : high;
            best = std::move(tried[static_cast<std::size_t>(fits)]);
            low = best.scale * cells, high = beyond;
        }
        return best;
    }

}// namespace threepp::unwrapping

#endif//THREEPP_UNWRAP_PACK_HPP
