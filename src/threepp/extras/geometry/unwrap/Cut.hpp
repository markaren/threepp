// Parts a surface into few pieces that lie flat (see extras/geometry/Unwrap.hpp).
//
// It starts from many small patches and joins them two by two, those first that have the most of their rim in common.
// A join only stands if the two together really can be laid flat, which is tried out. A tube is slit along its length
// and the end of a limb up to its tip, where that costs less seam than two halves would. A handle is cut through first.
// Should a piece still come to lie over itself, it is parted at its narrowest neck.

#ifndef THREEPP_UNWRAP_CUT_HPP
#define THREEPP_UNWRAP_CUT_HPP

#include "Flatten.hpp"

#include "threepp/utils/ThreadPool.hpp"

#include "meshoptimizer.h"

#include <cstdint>
#include <map>
#include <queue>
#include <set>
#include <tuple>
#include <unordered_map>

namespace threepp::unwrapping {

    // Side 3 i + k of a surface runs from corner k of triangle i to the next one.
    inline std::size_t after(std::size_t side) { return side % 3 == 2 ? side - 2 : side + 1; }

    struct Surface {
        std::vector<Point3> at, eased;// eased: without its wrinkles
        std::vector<Tri> triangles;
        std::vector<int> across;  // of each side (3 to a triangle) the side it lies against, -1 at a rim
        std::vector<double> price;// of a seam along each side: its length, more on a ridge and less in a fold
        std::vector<double> area;

        [[nodiscard]] std::size_t sides() const { return 3 * triangles.size(); }
        [[nodiscard]] int corner(std::size_t side) const { return triangles[side / 3][side % 3]; }
        [[nodiscard]] int next(std::size_t side) const { return triangles[side / 3][(side + 1) % 3]; }

        // Finds what lies against what in a mesh as it comes, and gives each sheet of it vertices of its own. Two triangles
        // with the same corners are never neighbours: they are the front and the back of something, or it is there twice.
        void sheets() {
            across.assign(sides(), -1);
            struct Side {
                int a, b;
                bool back;// it runs from b to a
                int beyond, side;
                int copy = 0;// how many others there are before it in the same place
            };
            std::vector<Side> all(sides());
            for (std::size_t s = 0; s < all.size(); ++s) all[s] = {std::min(corner(s), next(s)), std::max(corner(s), next(s)), corner(s) > next(s), corner(after(after(s))), static_cast<int>(s)};
            std::sort(all.begin(), all.end(), [](const Side& p, const Side& q) { return std::tie(p.a, p.b, p.back, p.beyond, p.side) < std::tie(q.a, q.b, q.back, q.beyond, q.side); });
            // 1 where the surface goes on flat, -1 where it comes straight back.
            const auto straight = [&](std::size_t s, std::size_t t) {
                const auto normal = [&](std::size_t i) { return cross(at[index(i, 1)] - at[index(i, 0)], at[index(i, 2)] - at[index(i, 0)]); };
                const Point3 n = normal(s / 3), m = normal(t / 3);
                return dot(n, m) / std::max(length(n) * length(m), 1e-300);
            };
            constexpr double kBack = -0.999;
            const auto beyond = [&](std::size_t s) { return corner(after(after(s))); };
            std::vector<std::size_t> open;// sides that may close
            std::vector<std::tuple<double, std::size_t, std::size_t>> choice, some;
            std::array<std::vector<std::size_t>, 2> way;
            for (std::size_t i = 0, j = 0; i < all.size(); i = j) {
                for (j = i + 1; j < all.size() && all[j].a == all[i].a && all[j].b == all[i].b; ++j)
                    if (all[j].back == all[j - 1].back && all[j].beyond == all[j - 1].beyond) all[j].copy = all[j - 1].copy + 1;
                for (int copy = 0; j - i > 1; ++copy) {
                    for (auto& w : way) w.clear();
                    for (std::size_t k = i; k < j; ++k)
                        if (all[k].copy == copy) way[all[k].back].push_back(static_cast<std::size_t>(all[k].side));
                    if (way[0].empty() || way[1].empty()) break;
                    const bool two = way[0].size() + way[1].size() == 2;
                    for (const std::size_t s : way[0]) {
                        some.clear();
                        for (const std::size_t t : way[1]) {
                            if (beyond(s) == beyond(t)) continue;// what it is the back of
                            if (two) across[s] = static_cast<int>(t), across[t] = static_cast<int>(s);
                            else if (const double d = straight(s, t); d > kBack) some.emplace_back(-d, s, t);
                        }
                        const auto few = std::min<std::size_t>(some.size(), 8);
                        std::partial_sort(some.begin(), some.begin() + static_cast<std::ptrdiff_t>(few), some.end());
                        choice.insert(choice.end(), some.begin(), some.begin() + static_cast<std::ptrdiff_t>(few));
                    }
                    if (two) continue;
                    for (const auto& w : way) open.insert(open.end(), w.begin(), w.end());
                    std::sort(open.end() - static_cast<std::ptrdiff_t>(way[0].size() + way[1].size()), open.end());
                }
            }
            const auto tie = [&](std::size_t s, std::size_t t) {
                across[s] = static_cast<int>(t), across[t] = static_cast<int>(s);
                for (const std::size_t from : {s, t}) {// back round where it starts, to the one that this may close
                    std::size_t e = after(after(from));
                    while (across[e] >= 0 && static_cast<std::size_t>(across[e]) != from) e = after(after(static_cast<std::size_t>(across[e])));
                    if (across[e] < 0) open.push_back(e);
                }
            };
            // Where several sheets touch, those sides belong to one that hang together round an end of the line already; joining
            // any others would tie the sheets together. A longer line closes from its ends like a zip. But where all of that is
            // flat it is the front and the back of something.
            std::size_t done = 0;
            const auto zip = [&] {
                for (; done < open.size(); ++done) {
                    const std::size_t s = open[done];
                    if (across[s] >= 0) continue;
                    std::size_t t = after(s);
                    bool flat = true;
                    while (across[t] >= 0) {
                        t = after(static_cast<std::size_t>(across[t]));
                        flat = flat && std::abs(straight(s, t)) > -kBack;
                    }
                    if (next(t) == corner(s) && s / 3 != t / 3 && beyond(s) != beyond(t) && !(flat && straight(s, t) < kBack)) tie(s, t);
                }
            };
            zip();
            // Lines that no end tells anything about: the straightest way on first.
            std::sort(choice.begin(), choice.end());
            for (const auto& [_, s, t] : choice)
                if (across[s] < 0 && across[t] < 0) tie(s, t), zip();
            layer();
        }

        // The same once each sheet has its own; `kept`: one number per triangle, no two of which are ever one piece.
        void join(const std::vector<int>& kept) {
            across.assign(sides(), -1);
            struct Side {
                int a, b, side;
            };
            std::vector<Side> all(sides());
            for (std::size_t s = 0; s < all.size(); ++s) all[s] = {std::min(corner(s), next(s)), std::max(corner(s), next(s)), static_cast<int>(s)};
            std::sort(all.begin(), all.end(), [](const Side& p, const Side& q) { return std::tie(p.a, p.b, p.side) < std::tie(q.a, q.b, q.side); });
            std::vector<std::size_t> crowded;// where more than two triangles meet
            for (std::size_t i = 0; i < all.size();) {
                std::size_t j = i;
                while (j < all.size() && all[j].a == all[i].a && all[j].b == all[i].b) ++j;
                if (j - i == 2 && all[i].a != all[i].b) {
                    const auto s = static_cast<std::size_t>(all[i].side), t = static_cast<std::size_t>(all[i + 1].side);
                    if (corner(s) == next(t) && s / 3 != t / 3 && (kept.empty() || kept[s / 3] == kept[t / 3])) across[s] = static_cast<int>(t), across[t] = static_cast<int>(s);
                }
                for (std::size_t k = i; k < j && j - i > 2; ++k) crowded.push_back(static_cast<std::size_t>(all[k].side));
                i = j;
            }
            // Something thin has fallen in on itself there: what still hangs together round an end of the line stays together.
            for (bool more = !crowded.empty(); more;) {
                more = false;
                for (const std::size_t s : crowded) {
                    if (across[s] >= 0) continue;
                    std::size_t t = after(s);
                    while (across[t] >= 0) t = after(static_cast<std::size_t>(across[t]));
                    if (next(t) != corner(s) || s / 3 == t / 3 || (!kept.empty() && kept[s / 3] != kept[t / 3])) continue;
                    across[s] = static_cast<int>(t), across[t] = static_cast<int>(s);
                    more = true;
                }
            }
        }

        void measure() {
            area.resize(triangles.size());
            price.resize(sides());
            std::vector<Point3> normal(triangles.size());
            for (std::size_t i = 0; i < triangles.size(); ++i) {
                area[i] = 0.5 * length(cross(at[index(i, 1)] - at[index(i, 0)], at[index(i, 2)] - at[index(i, 0)]));
                const Point3 n = cross(eased[index(i, 1)] - eased[index(i, 0)], eased[index(i, 2)] - eased[index(i, 0)]);
                normal[i] = n * (1. / std::max(length(n), 1e-300));
            }
            for (std::size_t s = 0; s < sides(); ++s) {
                const Point3 way = at[static_cast<std::size_t>(next(s))] - at[static_cast<std::size_t>(corner(s))];
                price[s] = length(way);
                if (across[s] < 0) continue;
                const Point3 &n = normal[s / 3], &m = normal[static_cast<std::size_t>(across[s]) / 3];
                const double bend = std::atan2(dot(cross(n, m), eased[static_cast<std::size_t>(next(s))] - eased[static_cast<std::size_t>(corner(s))]) / std::max(price[s], 1e-300), dot(n, m));
                price[s] *= std::clamp(1. + bend, 0.5, 1.5);// bend > 0: a ridge
            }
            for (std::size_t s = 0; s < sides(); ++s)// the same from both its triangles
                if (across[s] > static_cast<int>(s)) price[s] = price[static_cast<std::size_t>(across[s])] = 0.5 * (price[s] + price[static_cast<std::size_t>(across[s])]);
        }

        [[nodiscard]] Point3 middle(std::size_t i) const { return (eased[index(i, 0)] + eased[index(i, 1)] + eased[index(i, 2)]) * (1. / 3.); }
        [[nodiscard]] std::size_t index(std::size_t i, std::size_t k) const { return static_cast<std::size_t>(triangles[i][k]); }

    private:
        // Gives each sheet a vertex of its own wherever several touch.
        void layer() {
            std::vector<char> had(at.size(), 0), seen(sides(), 0);
            for (std::size_t c = 0; c < seen.size(); ++c) {
                if (seen[c]) continue;
                const auto v = static_cast<std::size_t>(corner(c));
                const int own = had[v] ? static_cast<int>(at.size()) : static_cast<int>(v);
                if (had[v]) at.push_back(Point3(at[v])), eased.push_back(Point3(eased[v]));
                had[v] = 1;
                const auto take = [&](std::size_t o) { seen[o] = 1, triangles[o / 3][o % 3] = own; };
                take(c);
                bool round = false;// all the way
                for (int o = across[after(after(c))]; o >= 0 && !round; o = across[after(after(static_cast<std::size_t>(o)))]) {
                    round = static_cast<std::size_t>(o) == c;
                    take(static_cast<std::size_t>(o));
                }
                for (int o = across[c]; o >= 0 && !round; o = across[after(static_cast<std::size_t>(o))]) take(after(static_cast<std::size_t>(o)));
            }
        }
    };

    // What hangs together, or as much of it as has one label: the triangles of each such body, in order.
    inline std::vector<std::vector<int>> bodies(const Surface& s, const std::vector<int>& label = {}) {
        std::vector<std::vector<int>> all;
        std::vector<char> seen(s.triangles.size(), 0);
        for (std::size_t i = 0; i < seen.size(); ++i) {
            if (seen[i]) continue;
            auto& body = all.emplace_back(1, static_cast<int>(i));
            seen[i] = 1;
            for (std::size_t k = 0; k < body.size(); ++k)
                for (std::size_t e = 0; e < 3; ++e) {
                    const int o = s.across[3 * static_cast<std::size_t>(body[k]) + e];
                    if (o < 0 || seen[static_cast<std::size_t>(o) / 3] || (!label.empty() && label[static_cast<std::size_t>(o) / 3] != label[i])) continue;
                    seen[static_cast<std::size_t>(o) / 3] = 1;
                    body.push_back(o / 3);
                }
            std::sort(body.begin(), body.end());
        }
        return all;
    }

    // Of one piece, laid flat.
    struct Laid {
        bool whole = false;                   // it could be done, and nothing lies over anything else
        std::vector<std::array<Point2, 3>> uv;// of each of its triangles
        std::vector<std::vector<Point2>> rims;
        double slits = 0;// what the cuts inside it cost
        int darts = 0;   // how many of them run to a point
        double strained = 0;// the share of it that is stretched beyond the limit
        std::vector<int> apart;// where some of it lies over some other: a number for each triangle, such that parting it by them helps
    };

    // One piece on its own: its triangles, slit where it has to be.
    class Piece {

    public:
        Piece(const Surface& s, const std::vector<int>& triangles): surface_(s), triangles_(triangles), cut_(3 * triangles.size(), 0) {
            std::unordered_map<int, int> number;
            number.reserve(2 * triangles.size());
            for (std::size_t i = 0; i < triangles.size(); ++i) number.emplace(triangles[i], static_cast<int>(i));
            across_.assign(3 * triangles.size(), -1);
            for (std::size_t s1 = 0; s1 < across_.size(); ++s1) {
                const int o = s.across[outside(s1)];
                if (o < 0) continue;
                if (const auto it = number.find(o / 3); it != number.end()) across_[s1] = 3 * it->second + o % 3;
            }
        }

        // `limit`: beyond this a stretch is a strain. `darts`: that many if it isn't negative, and up to `most` more if it can't
        // be done with those; or else as many up to `most` as it takes to strain no more than `share` of it.
        Laid lay(double limit, double share, int darts, int most, int rounds) {
            Laid best;
            for (int made = 0;; ++made) {
                if (!open()) return best;
                const Sheet sheet = build();
                const Stretch stretch(sheet, darts >= 0);
                std::vector<std::vector<int>> rims;
                for (const auto& loop : loops_) {
                    auto& rim = rims.emplace_back();
                    for (const int side : loop) rim.push_back(corner_[static_cast<std::size_t>(side)]);
                }
                Flat flat;
                std::vector<Point2> guess;
                int peak = -1;
                bool light = false;// a light version of it first, which shows the way
                if (sheet.triangles.size() >= 2 * kLight) light = lighter(sheet, rims, made < darts ? 0 : 2 * rounds, guess, peak);
                if (!light || !guess.empty()) flat = flatten(sheet, stretch, made < darts ? 0 : rounds, rims, darts >= 0, std::move(guess));
                if (light) flat.peak = peak;
                if (made < darts && flat.peak >= 0 && dart(flat.peak)) continue;
                Laid now = read(sheet, stretch, flat, limit);
                now.darts = made;
                const bool vain = made > 0 && !best.uv.empty() && now.strained > 0.7 * best.strained;// one more won't help either
                const bool enough = darts >= 0 ? !now.uv.empty() || made >= darts + most : (now.whole && now.strained <= share) || made >= most || vain;
                if (enough && darts >= 0 && !now.whole && !flat.over.empty()) now.apart = parted(flat.over);
                if (enough || flat.peak < 0 || !dart(flat.peak)) return now;
                best = std::move(now);
            }
        }

        // About how many triangles the light version of a piece has.
        static constexpr std::size_t kLight = 4000;

        // Whether it has a rim and no handles: only then can it be opened.
        [[nodiscard]] bool simple() {
            number();
            return !loops_.empty() && loops_[0].size() > 2 && handles_ == 0;
        }

    private:
        const Surface& surface_;
        const std::vector<int>& triangles_;
        std::vector<char> cut_;
        std::vector<int> across_;
        std::vector<int> corner_; // the vertex, of its own, at each corner
        std::vector<int> vertex_; // which of the surface's each is
        std::vector<std::vector<int>> loops_;// the sides along each of its rims, the longest first
        int handles_ = 0;

        [[nodiscard]] std::size_t outside(std::size_t side) const { return 3 * static_cast<std::size_t>(triangles_[side / 3]) + side % 3; }
        [[nodiscard]] int against(std::size_t side) const { return cut_[side] ? -1 : across_[side]; }
        [[nodiscard]] const Point3& easedAt(int v) const { return surface_.eased[static_cast<std::size_t>(vertex_[static_cast<std::size_t>(v)])]; }

        // Corners are one vertex where the sides between them hold together.
        void number() {
            const std::size_t n = across_.size();
            std::vector<int> parent(n);
            std::iota(parent.begin(), parent.end(), 0);
            const auto root = [&](std::size_t c) {
                auto r = static_cast<int>(c);
                while (parent[static_cast<std::size_t>(r)] != r) r = parent[static_cast<std::size_t>(r)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(r)])];
                return r;
            };
            const auto link = [&](std::size_t a, std::size_t b) {
                const int p = root(a), q = root(b);
                parent[static_cast<std::size_t>(std::max(p, q))] = std::min(p, q);
            };
            int open = 0;
            for (std::size_t s = 0; s < n; ++s) {
                const int o = against(s);
                if (o < 0) ++open;
                if (o < static_cast<int>(s)) continue;
                link(s, after(static_cast<std::size_t>(o)));
                link(after(s), static_cast<std::size_t>(o));
            }
            corner_.assign(n, -1);
            vertex_.clear();
            for (std::size_t c = 0; c < n; ++c) {
                const auto r = static_cast<std::size_t>(root(c));
                if (corner_[r] < 0) {
                    corner_[r] = static_cast<int>(vertex_.size());
                    vertex_.push_back(surface_.corner(outside(r)));
                }
                corner_[c] = corner_[r];
            }
            std::vector<int> leaving(vertex_.size(), -1);
            for (std::size_t s = 0; s < n; ++s)
                if (against(s) < 0) leaving[static_cast<std::size_t>(corner_[s])] = static_cast<int>(s);
            loops_.clear();
            std::vector<char> seen(n, 0);
            std::vector<std::pair<double, std::size_t>> size;
            for (std::size_t s = 0; s < n; ++s) {
                if (against(s) >= 0 || seen[s]) continue;
                auto& loop = loops_.emplace_back();
                double sum = 0;
                for (std::size_t e = s; !seen[e]; e = static_cast<std::size_t>(leaving[static_cast<std::size_t>(corner_[after(e)])])) {
                    seen[e] = 1;
                    loop.push_back(static_cast<int>(e));
                    sum += length(easedAt(corner_[after(e)]) - easedAt(corner_[e]));
                }
                size.emplace_back(-sum, size.size());
            }
            std::sort(size.begin(), size.end());
            std::vector<std::vector<int>> sorted;
            for (const auto& [_, i] : size) sorted.push_back(std::move(loops_[i]));
            loops_ = std::move(sorted);
            const int euler = static_cast<int>(vertex_.size()) - (static_cast<int>(n) + open) / 2 + static_cast<int>(n / 3);
            handles_ = (2 - static_cast<int>(loops_.size()) - euler) / 2;
        }

        // Cuts a handle through, the cheapest way there is: of all the cuts that could be made without anything coming loose
        // (Erickson and Whittlesey 2005, "Greedy optimal homotopy and homology generators"), the first that takes one away.
        bool through() {
            const std::size_t n = vertex_.size(), sides = across_.size();
            std::vector<double> far(n, 1e300);
            std::vector<int> by(n, -1);
            std::vector<std::vector<int>> leaving(n);
            for (std::size_t s = 0; s < sides; ++s) leaving[static_cast<std::size_t>(corner_[s])].push_back(static_cast<int>(s));
            using Entry = std::pair<double, int>;
            std::priority_queue<Entry, std::vector<Entry>, std::greater<>> open;
            const auto from = [&](int v) { far[static_cast<std::size_t>(v)] = 0., open.emplace(0., v); };
            for (const auto& loop : loops_)
                for (const int s : loop) from(corner_[static_cast<std::size_t>(s)]);
            if (loops_.empty()) from(0);
            while (!open.empty()) {
                const auto [d, v] = open.top();
                open.pop();
                if (d > far[static_cast<std::size_t>(v)]) continue;
                for (const int s : leaving[static_cast<std::size_t>(v)]) {
                    if (against(static_cast<std::size_t>(s)) < 0) continue;
                    const auto to = static_cast<std::size_t>(corner_[after(static_cast<std::size_t>(s))]);
                    if (const double there = d + surface_.price[outside(static_cast<std::size_t>(s))]; there < far[to]) far[to] = there, by[to] = s, open.emplace(there, static_cast<int>(to));
                }
            }
            // What is left when the triangles are held together across the dearest of the other sides.
            std::vector<char> path(sides, 0);
            for (const int s : by)
                if (s >= 0) path[static_cast<std::size_t>(s)] = path[static_cast<std::size_t>(across_[static_cast<std::size_t>(s)])] = 1;
            std::vector<std::pair<double, int>> way;
            for (std::size_t s = 0; s < sides; ++s)
                if (const int o = against(s); o > static_cast<int>(s) && !path[s])
                    way.emplace_back(far[static_cast<std::size_t>(corner_[s])] + far[static_cast<std::size_t>(corner_[after(s)])] + surface_.price[outside(s)], static_cast<int>(s));
            std::sort(way.begin(), way.end());
            std::vector<int> parent(sides / 3);
            std::iota(parent.begin(), parent.end(), 0);
            const auto root = [&](int t) {
                while (parent[static_cast<std::size_t>(t)] != t) t = parent[static_cast<std::size_t>(t)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(t)])];
                return t;
            };
            std::vector<int> left;
            for (std::size_t i = way.size(); i-- > 0;) {
                const int s = way[i].second, a = root(s / 3), b = root(across_[static_cast<std::size_t>(s)] / 3);
                if (a == b) left.push_back(s);
                else
                    parent[static_cast<std::size_t>(a)] = b;
            }
            const int had = handles_;
            const auto was = cut_;
            for (std::size_t i = left.size(); i-- > 0;) {// the cheapest first
                const auto s = static_cast<std::size_t>(left[i]);
                const auto turn = [&](int side) { cut_[static_cast<std::size_t>(side)] ^= 1, cut_[static_cast<std::size_t>(across_[static_cast<std::size_t>(side)])] ^= 1; };
                turn(static_cast<int>(s));
                for (int v : {corner_[s], corner_[after(s)]})// where both go the same way it isn't cut
                    for (; by[static_cast<std::size_t>(v)] >= 0; v = corner_[static_cast<std::size_t>(by[static_cast<std::size_t>(v)])]) turn(by[static_cast<std::size_t>(v)]);
                number();
                if (handles_ < had) return true;
                cut_ = was;
                number();
            }
            return false;
        }

        // Slits it until what further rims it has are holes in something flat, not the other end of a tube.
        bool open() {
            for (;;) {
                number();
                while (handles_ > 0)
                    if (!through()) return false;
                if (!simple()) {
                    return false;
                }
                std::size_t tube = 0;
                for (std::size_t l = 1; l < loops_.size() && tube == 0; ++l) {
                    // Round a hole in a plane the rim turns a full turn backwards, round the end of a tube not at all.
                    double turn = 0;
                    std::set<int> on;
                    for (const int s : loops_[l]) on.insert(corner_[static_cast<std::size_t>(s)]);
                    turn = std::numbers::pi * static_cast<double>(on.size());
                    for (std::size_t c = 0; c < corner_.size(); ++c) {
                        if (!on.contains(corner_[c])) continue;
                        const Point3& o = easedAt(corner_[c]);
                        const Point3 a = easedAt(corner_[after(c)]) - o, b = easedAt(corner_[after(after(c))]) - o;
                        turn -= std::atan2(length(cross(a, b)), dot(a, b));
                    }
                    if (turn > -std::numbers::pi) tube = l;
                }
                if (tube == 0) return true;
                std::vector<char> goal(vertex_.size(), 0);
                for (const int s : loops_[tube]) goal[static_cast<std::size_t>(corner_[static_cast<std::size_t>(s)])] = 1;
                if (!slit(goal)) return false;
            }
        }

        bool dart(int peak) {
            std::vector<char> goal(vertex_.size(), 0);
            goal[static_cast<std::size_t>(peak)] = 1;
            return slit(goal);
        }

        // Cuts the cheapest way there is from the outer rim to any of these.
        bool slit(const std::vector<char>& goal) {
            const std::size_t n = vertex_.size();
            std::vector<double> far(n, 1e300);
            std::vector<int> by(n, -1);// the side that led there
            std::vector<std::vector<int>> leaving(n);
            for (std::size_t s = 0; s < across_.size(); ++s) leaving[static_cast<std::size_t>(corner_[s])].push_back(static_cast<int>(s));
            using Entry = std::pair<double, int>;
            std::priority_queue<Entry, std::vector<Entry>, std::greater<>> open;
            for (const int s : loops_[0]) {
                const int v = corner_[static_cast<std::size_t>(s)];
                if (goal[static_cast<std::size_t>(v)]) return false;
                far[static_cast<std::size_t>(v)] = 0;
                open.emplace(0., v);
            }
            int end = -1;
            while (!open.empty()) {
                const auto [d, v] = open.top();
                open.pop();
                if (d > far[static_cast<std::size_t>(v)]) continue;
                if (goal[static_cast<std::size_t>(v)]) {
                    end = v;
                    break;
                }
                for (const int s : leaving[static_cast<std::size_t>(v)]) {
                    if (against(static_cast<std::size_t>(s)) < 0) continue;// along a rim there is nothing to cut
                    const int to = corner_[after(static_cast<std::size_t>(s))];
                    const double there = d + surface_.price[outside(static_cast<std::size_t>(s))];
                    if (there < far[static_cast<std::size_t>(to)]) {
                        far[static_cast<std::size_t>(to)] = there;
                        by[static_cast<std::size_t>(to)] = s;
                        open.emplace(there, to);
                    }
                }
            }
            if (end < 0) return false;
            for (int v = end; by[static_cast<std::size_t>(v)] >= 0; v = corner_[static_cast<std::size_t>(by[static_cast<std::size_t>(v)])]) {
                const auto s = static_cast<std::size_t>(by[static_cast<std::size_t>(v)]);
                cut_[static_cast<std::size_t>(across_[s])] = 1;
                cut_[s] = 1;
            }
            return true;
        }

        // Two stretches of the outer rim lie over each other: cuts through the narrowest neck between them.
        std::vector<int> parted(const std::vector<std::pair<int, int>>& over) {
            const auto& loop = loops_[0];
            const std::size_t m = loop.size(), n = vertex_.size();
            std::vector<int> place(n, -1);
            std::vector<double> along(m + 1, 0.);
            for (std::size_t i = 0; i < m; ++i) {
                const auto side = static_cast<std::size_t>(loop[i]);
                place[static_cast<std::size_t>(corner_[side])] = static_cast<int>(i);
                along[i + 1] = along[i] + length(easedAt(corner_[after(side)]) - easedAt(corner_[side]));
            }
            const double round = along[m];
            const auto shorter = [&](std::size_t i, std::size_t j) {
                const double d = std::abs(along[i] - along[j]);
                return std::min(d, round - d);
            };
            std::size_t a = 0, b = 0;
            for (const auto& [v, w] : over) {
                const int i = place[static_cast<std::size_t>(v)], j = place[static_cast<std::size_t>(w)];
                if (i < 0 || j < 0 || shorter(static_cast<std::size_t>(i), static_cast<std::size_t>(j)) <= shorter(a, b)) continue;
                a = static_cast<std::size_t>(std::min(i, j)), b = static_cast<std::size_t>(std::max(i, j));
            }
            if (b - a < 2 || m - (b - a) < 2) return {};
            std::vector<std::vector<int>> leaving(n);
            for (std::size_t s = 0; s < across_.size(); ++s)
                if (against(s) >= 0) leaving[static_cast<std::size_t>(corner_[s])].push_back(static_cast<int>(s));

            struct Way {
                double cost = 1e300;
                std::vector<int> sides;
            };
            const int tries = static_cast<int>(std::min<std::size_t>(24, b - a - 1));
            std::vector<Way> ways(static_cast<std::size_t>(tries));
            ThreadPool::shared().parallelFor(0, tries, [&](int k) {
                Way& way = ways[static_cast<std::size_t>(k)];
                const std::size_t p = a + 1 + (b - a - 1) * static_cast<std::size_t>(2 * k + 1) / static_cast<std::size_t>(2 * tries);
                std::vector<double> far(n, 1e300);
                std::vector<int> by(n, -1);
                using Entry = std::pair<double, int>;
                std::priority_queue<Entry, std::vector<Entry>, std::greater<>> open;
                const int from = corner_[static_cast<std::size_t>(loop[p])];
                far[static_cast<std::size_t>(from)] = 0.;
                open.emplace(0., from);
                int end = -1;
                while (!open.empty()) {
                    const auto [d, v] = open.top();
                    open.pop();
                    if (d > far[static_cast<std::size_t>(v)]) continue;
                    if (2. * d >= way.cost * round) break;// neither side can have more than half of the rim
                    if (const int q = place[static_cast<std::size_t>(v)]; q >= 0 && (q < static_cast<int>(a) || q > static_cast<int>(b))) {
                        const double less = shorter(p, static_cast<std::size_t>(q));// what comes off mustn't be next to nothing
                        if (less > 0.05 * round && d < way.cost * less) way.cost = d / less, end = v;
                    }
                    if (v != from && place[static_cast<std::size_t>(v)] >= 0) continue;// not on along the rim
                    for (const int s : leaving[static_cast<std::size_t>(v)]) {
                        const int to = corner_[after(static_cast<std::size_t>(s))];
                        if (const double there = d + surface_.price[outside(static_cast<std::size_t>(s))]; there < far[static_cast<std::size_t>(to)]) {
                            far[static_cast<std::size_t>(to)] = there;
                            by[static_cast<std::size_t>(to)] = s;
                            open.emplace(there, to);
                        }
                    }
                }
                for (int v = end; v >= 0 && v != from; v = corner_[static_cast<std::size_t>(way.sides.back())]) way.sides.push_back(by[static_cast<std::size_t>(v)]); }, 1);
            const auto best = std::min_element(ways.begin(), ways.end(), [](const Way& p, const Way& q) { return p.cost < q.cost; });
            if (best->sides.empty()) return {};
            for (const int s : best->sides) cut_[static_cast<std::size_t>(s)] = cut_[static_cast<std::size_t>(across_[static_cast<std::size_t>(s)])] = 1;

            std::vector<int> part(triangles_.size(), -1), next;
            int count = 0;
            for (std::size_t i = 0; i < part.size(); ++i) {
                if (part[i] >= 0) continue;
                part[i] = count++;
                for (next.assign(1, static_cast<int>(i)); !next.empty();) {
                    const auto t = static_cast<std::size_t>(next.back());
                    next.pop_back();
                    for (std::size_t s = 3 * t; s < 3 * t + 3; ++s)
                        if (const int o = against(s); o >= 0 && part[static_cast<std::size_t>(o) / 3] < 0) part[static_cast<std::size_t>(o) / 3] = part[t], next.push_back(o / 3);
                }
            }
            return count > 1 ? part : std::vector<int>{};
        }

        // Flattens the sheet in far fewer triangles, and puts every vertex where the nearest of those takes it; without
        // `rounds` only finds the peak. False if it can't tell: then it has to be done the long way.
        static bool lighter(const Sheet& sheet, const std::vector<std::vector<int>>& rims, int rounds, std::vector<Point2>& guess, int& peak) {
            const std::size_t n = sheet.at.size();
            // The two sides of a slit lie on each other, and would be taken for one: each is drawn in a little.
            std::vector<Point3> inwards(n);
            std::vector<double> many(n, 0.);
            std::vector<unsigned int> index;
            for (std::size_t i = 0; i < sheet.real; ++i) {
                const Point3 middle = (sheet.eased[static_cast<std::size_t>(sheet.triangles[i][0])] + sheet.eased[static_cast<std::size_t>(sheet.triangles[i][1])] + sheet.eased[static_cast<std::size_t>(sheet.triangles[i][2])]) * (1. / 3.);
                for (const int v : sheet.triangles[i]) {
                    index.push_back(static_cast<unsigned int>(v));
                    inwards[static_cast<std::size_t>(v)] = inwards[static_cast<std::size_t>(v)] + middle, ++many[static_cast<std::size_t>(v)];
                }
            }
            std::vector<char> rim(n, 0);
            for (const auto& r : rims)
                for (const int v : r) rim[static_cast<std::size_t>(v)] = 1;
            std::vector<float> at;
            for (std::size_t v = 0; v < n; ++v) {
                const Point3 p = rim[v] ? sheet.eased[v] * 0.98 + inwards[v] * (0.02 / many[v]) : sheet.eased[v];
                at.insert(at.end(), {static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)});
            }
            std::size_t wanted = kLight + 2 * sheet.rim.size();
            for (; 2 * wanted < sheet.real; wanted *= 2) {
                if (lighter(sheet, rounds, guess, peak, at, index, wanted)) return true;
            }
            return false;
        }

        static bool lighter(const Sheet& sheet, int rounds, std::vector<Point2>& guess, int& peak, const std::vector<float>& at, const std::vector<unsigned int>& index, std::size_t wanted) {
            const std::size_t n = sheet.at.size();
            std::vector<unsigned int> less(index.size());
            less.resize(meshopt_simplify(less.data(), index.data(), index.size(), at.data(), n, 3 * sizeof(float), 3 * wanted, 1.f, meshopt_SimplifyLockBorder, nullptr));
            Surface light;
            light.at = light.eased = sheet.eased;
            std::vector<int> all;
            for (std::size_t i = 0; i < less.size(); i += 3) {
                all.push_back(static_cast<int>(light.triangles.size()));
                light.triangles.push_back({static_cast<int>(less[i]), static_cast<int>(less[i + 1]), static_cast<int>(less[i + 2])});
            }
            light.join({});
            light.measure();
            {// where it has been pinched shut a little of it comes loose, and is left out
                std::vector<char> seen(all.size(), 0);
                std::vector<int> most;
                for (std::size_t i = 0; i < seen.size() && 2 * most.size() < seen.size(); ++i) {
                    if (seen[i]) continue;
                    std::vector<int> part{static_cast<int>(i)};
                    seen[i] = 1;
                    for (std::size_t k = 0; k < part.size(); ++k)
                        for (std::size_t e = 0; e < 3; ++e)
                            if (const int o = light.across[3 * static_cast<std::size_t>(part[k]) + e]; o >= 0 && !seen[static_cast<std::size_t>(o) / 3]) seen[static_cast<std::size_t>(o) / 3] = 1, part.push_back(o / 3);
                    if (part.size() > most.size()) most = std::move(part);
                }
                if (10 * most.size() < 9 * all.size()) return false;
                std::sort(most.begin(), most.end());
                std::vector<Tri> kept;
                for (const int i : most) kept.push_back(light.triangles[static_cast<std::size_t>(i)]);
                if (kept.size() < all.size()) {
                    light.triangles = std::move(kept);
                    light.join({});
                    light.measure();
                    all.resize(light.triangles.size());
                }
            }
            Piece piece(light, all);
            if (!piece.simple()) return false;// it was pinched shut somewhere
            const Sheet small = piece.build();
            const Flat flat = flatten(small, Stretch(small, true), rounds, {}, true);
            if (flat.peak >= 0) peak = piece.vertex_[static_cast<std::size_t>(flat.peak)];
            if (rounds == 0 || flat.uv.empty() || flat.energy > 2.) return true;

            // Which of the few vertices each one is nearest to, along the surface, and the triangles round about that.
            std::vector<std::vector<int>> beside(n), round(n);
            for (std::size_t i = 0; i < sheet.real; ++i)
                for (std::size_t k = 0; k < 3; ++k) {
                    const int a = sheet.triangles[i][k], b = sheet.triangles[i][(k + 1) % 3];
                    beside[static_cast<std::size_t>(a)].push_back(b), beside[static_cast<std::size_t>(b)].push_back(a);
                }
            for (std::size_t i = 0; i < light.triangles.size(); ++i)
                for (const int v : light.triangles[i]) round[static_cast<std::size_t>(v)].push_back(static_cast<int>(i));
            std::vector<int> nearest(n, -1);
            std::vector<double> far(n, 1e300);
            using Entry = std::pair<double, int>;
            std::priority_queue<Entry, std::vector<Entry>, std::greater<>> open;
            for (std::size_t v = 0; v < n; ++v)
                if (!round[v].empty()) nearest[v] = static_cast<int>(v), far[v] = 0., open.emplace(0., static_cast<int>(v));
            while (!open.empty()) {
                const auto [d, i] = open.top();
                open.pop();
                const auto v = static_cast<std::size_t>(i);
                if (d > far[v]) continue;
                for (const int j : beside[v]) {
                    const auto o = static_cast<std::size_t>(j);
                    if (const double there = d + length(sheet.eased[o] - sheet.eased[v]); there < far[o]) far[o] = there, nearest[o] = nearest[v], open.emplace(there, j);
                }
            }
            guess.assign(n, {});
            for (std::size_t v = 0; v < n; ++v) {
                if (nearest[v] < 0) continue;
                const Point3& p = sheet.eased[v];
                double least = 1e300;
                const auto attempt = [&](int i) {
                    const auto& t = light.triangles[static_cast<std::size_t>(i)];
                    const Point3 a = light.at[static_cast<std::size_t>(t[0])], ab = light.at[static_cast<std::size_t>(t[1])] - a, ac = light.at[static_cast<std::size_t>(t[2])] - a, ap = p - a;
                    const double aa = dot(ab, ab), bb = dot(ab, ac), cc = dot(ac, ac), d1 = dot(ap, ab), d2 = dot(ap, ac), det = aa * cc - bb * bb;
                    if (!(det > 1e-12 * aa * cc)) return;
                    const double u = (cc * d1 - bb * d2) / det, w = (aa * d2 - bb * d1) / det;
                    double cu = std::max(u, 0.), cw = std::max(w, 0.);
                    if (const double sum = cu + cw; sum > 1.) cu /= sum, cw /= sum;
                    const Point3 off = ap - ab * cu - ac * cw;
                    if (const double d = dot(off, off); d < least) {
                        least = d;
                        const auto uvAt = [&](std::size_t k) { return flat.uv[static_cast<std::size_t>(piece.corner_[3 * static_cast<std::size_t>(i) + k])]; };
                        guess[v] = uvAt(0) * (1. - u - w) + uvAt(1) * u + uvAt(2) * w;
                    }
                };
                for (const int i : round[static_cast<std::size_t>(nearest[v])])
                    for (const int o : light.triangles[static_cast<std::size_t>(i)])
                        for (const int j : round[static_cast<std::size_t>(o)]) attempt(j);
            }
            for (std::size_t i = sheet.real; i < sheet.triangles.size();) {// the middles of holes
                const auto hub = static_cast<std::size_t>(sheet.triangles[i][2]);
                double count = 0;
                Point2 sum;
                for (; i < sheet.triangles.size() && static_cast<std::size_t>(sheet.triangles[i][2]) == hub; ++i) sum = sum + guess[static_cast<std::size_t>(sheet.triangles[i][0])], ++count;
                guess[hub] = sum * (1. / count);
            }
            return true;
        }

        [[nodiscard]] Sheet build() const {
            Sheet s;
            for (const int v : vertex_) s.at.push_back(surface_.at[static_cast<std::size_t>(v)]), s.eased.push_back(surface_.eased[static_cast<std::size_t>(v)]);
            for (std::size_t c = 0; c < corner_.size(); c += 3) s.triangles.push_back({corner_[c], corner_[c + 1], corner_[c + 2]});
            s.real = s.triangles.size(), s.own = s.at.size();
            for (const int side : loops_[0]) s.rim.push_back(corner_[static_cast<std::size_t>(side)]);
            for (std::size_t l = 1; l < loops_.size(); ++l) {
                Point3 at, eased;
                for (const int side : loops_[l]) {
                    const auto v = static_cast<std::size_t>(corner_[static_cast<std::size_t>(side)]);
                    at = at + s.at[v], eased = eased + s.eased[v];
                }
                const int hub = static_cast<int>(s.at.size());
                s.at.push_back(at * (1. / static_cast<double>(loops_[l].size()))), s.eased.push_back(eased * (1. / static_cast<double>(loops_[l].size())));
                for (const int side : loops_[l]) s.triangles.push_back({corner_[after(static_cast<std::size_t>(side))], corner_[static_cast<std::size_t>(side)], hub});
            }
            return s;
        }

        Laid read(const Sheet& sheet, const Stretch& stretch, const Flat& flat, double limit) const {
            Laid out;
            for (std::size_t s = 0; s < cut_.size(); ++s)
                if (cut_[s]) out.slits += 0.5 * surface_.price[outside(s)];
            if (flat.uv.empty()) return out;
            double whole = 0;
            for (std::size_t i = 0; i < sheet.real; ++i) {
                const auto& t = sheet.triangles[i];
                out.uv.push_back({flat.uv[static_cast<std::size_t>(t[0])], flat.uv[static_cast<std::size_t>(t[1])], flat.uv[static_cast<std::size_t>(t[2])]});
                if (stretch.area(i) == 0.) continue;
                const auto [most, least] = stretch.of(i, flat.uv);
                whole += stretch.area(i);
                if (most > limit || least * limit < 1.) out.strained += stretch.area(i);
            }
            if (whole > 0.) out.strained /= whole;
            for (const auto& loop : loops_) {
                auto& rim = out.rims.emplace_back();
                for (const int side : loop) rim.push_back(flat.uv[static_cast<std::size_t>(corner_[static_cast<std::size_t>(side)])]);
            }
            out.whole = flat.energy < 2. && !flat.crossed;
            return out;
        }
    };

    struct Limits {
        double stretch = 1.3;
        double share = 0.05;// of a piece that may be stretched more than that
    };

    // Small patches, about as many as asked for: each what is nearest to its middle, where a bend counts as a detour. `counts`: as
    // how large each triangle counts.
    inline std::vector<int> patches(const Surface& s, int wanted, const std::vector<double>& counts) {
        const std::size_t n = s.triangles.size();
        std::vector<int> of(n, -1);
        std::vector<Point3> middle(n), normal(n);
        double whole = 0;
        for (std::size_t i = 0; i < n; ++i) {
            middle[i] = s.middle(i);
            const Point3 m = cross(s.eased[s.index(i, 1)] - s.eased[s.index(i, 0)], s.eased[s.index(i, 2)] - s.eased[s.index(i, 0)]);
            normal[i] = m * (1. / std::max(length(m), 1e-300));
            whole += counts[i];
        }
        // Each body has seeds by its share of it all.
        const auto all = bodies(s);
        using Entry = std::tuple<double, int, int>;// how far, which triangle, whose
        std::vector<std::vector<int>> found(all.size());
        std::vector<int> patchOf(n, -1);
        ThreadPool::shared().parallelFor(0, static_cast<int>(all.size()), [&](int b) {
            const auto& body = all[static_cast<std::size_t>(b)];
            double size = 0;
            for (const int i : body) size += counts[static_cast<std::size_t>(i)];
            const auto seeds = static_cast<std::size_t>(std::clamp(static_cast<int>(std::lround(wanted * size / std::max(whole, 1e-300))), std::min<int>(static_cast<int>(body.size()), 12), static_cast<int>(body.size())));
            auto& seed = found[static_cast<std::size_t>(b)];
            for (std::size_t k = 0; k < seeds; ++k) seed.push_back(body[k * body.size() / seeds]);
            if (seeds == body.size()) {
                for (std::size_t k = 0; k < seeds; ++k) patchOf[static_cast<std::size_t>(body[k])] = static_cast<int>(k);
                return;
            }
            std::unordered_map<int, double> far;
            far.reserve(2 * body.size());
            for (int round = 0; round < 8; ++round) {
                std::priority_queue<Entry, std::vector<Entry>, std::greater<>> open;
                for (const int i : body) far[i] = 1e300, patchOf[static_cast<std::size_t>(i)] = -1;
                for (std::size_t k = 0; k < seeds; ++k) far[seed[k]] = 0., open.emplace(0., seed[k], static_cast<int>(k));
                while (!open.empty()) {
                    const auto [d, i, p] = open.top();
                    open.pop();
                    if (patchOf[static_cast<std::size_t>(i)] >= 0) continue;
                    patchOf[static_cast<std::size_t>(i)] = p;
                    for (std::size_t e = 0; e < 3; ++e) {
                        const int o = s.across[3 * static_cast<std::size_t>(i) + e];
                        if (o < 0 || patchOf[static_cast<std::size_t>(o) / 3] >= 0) continue;
                        const auto j = static_cast<std::size_t>(o) / 3;
                        const double there = d + length(middle[j] - middle[static_cast<std::size_t>(i)]) * (1. + 4. * (1. - dot(normal[j], normal[static_cast<std::size_t>(seed[static_cast<std::size_t>(p)])])));
                        if (auto& f = far[static_cast<int>(j)]; there < f) f = there, open.emplace(there, static_cast<int>(j), p);
                    }
                }
                if (round == 7) break;
                std::vector<Point3> sum(seeds);
                std::vector<double> weight(seeds, 0.), near(seeds, 1e300);
                for (const int i : body) {
                    const auto p = static_cast<std::size_t>(patchOf[static_cast<std::size_t>(i)]);
                    sum[p] = sum[p] + middle[static_cast<std::size_t>(i)] * (s.area[static_cast<std::size_t>(i)] + 1e-300), weight[p] += s.area[static_cast<std::size_t>(i)] + 1e-300;
                }
                for (const int i : body) {
                    const auto p = static_cast<std::size_t>(patchOf[static_cast<std::size_t>(i)]);
                    if (const double d = length(middle[static_cast<std::size_t>(i)] - sum[p] * (1. / weight[p])); d < near[p]) near[p] = d, seed[p] = i;
                }
            }
        }, 1);
        int from = 0;
        for (std::size_t b = 0; b < all.size(); ++b) {
            for (const int i : all[b]) of[static_cast<std::size_t>(i)] = from + patchOf[static_cast<std::size_t>(i)];
            from += static_cast<int>(found[b].size());
        }
        return of;
    }

    struct Cutting {
        std::vector<int> piece;// of each triangle
        std::vector<int> darts;// of each piece
    };

    // Joins patches as long as what comes of it lies flat within the limits.
    inline Cutting joined(const Surface& s, const std::vector<int>& patch, const Limits& limits) {
        struct Group {
            std::vector<int> triangles;
            std::map<int, double> beside;// how much rim it shares, and with whom
            std::set<int> not_with;
            double rim = 0, slits = 0;
            int darts = 0;
            bool gone = false;
        };
        const int count = patch.empty() ? 0 : 1 + *std::max_element(patch.begin(), patch.end());
        std::vector<Group> group(static_cast<std::size_t>(count));
        for (std::size_t i = 0; i < patch.size(); ++i) group[static_cast<std::size_t>(patch[i])].triangles.push_back(static_cast<int>(i));
        for (std::size_t e = 0; e < s.sides(); ++e) {
            const int a = patch[e / 3], o = s.across[e], b = o < 0 ? -1 : patch[static_cast<std::size_t>(o) / 3];
            if (a == b) continue;
            group[static_cast<std::size_t>(a)].rim += s.price[e];
            if (b >= 0) group[static_cast<std::size_t>(a)].beside[b] += s.price[e];
        }
        // Those of one body never meet those of another.
        std::vector<std::vector<int>> all;
        for (const auto& body : bodies(s)) {
            auto& mine = all.emplace_back();
            for (const int i : body) mine.push_back(patch[static_cast<std::size_t>(i)]);
            std::sort(mine.begin(), mine.end());
            mine.erase(std::unique(mine.begin(), mine.end()), mine.end());
        }
        struct Pair {
            double worth;
            int a, b;
        };
        constexpr int kRounds = 15;
        std::vector<char> busy(group.size(), 0);
        ThreadPool::shared().parallelFor(0, static_cast<int>(all.size()), [&](int body) {
            for (;;) {
                std::vector<Pair> pairs;
                for (const int a : all[static_cast<std::size_t>(body)]) {
                    const Group& g = group[static_cast<std::size_t>(a)];
                    if (g.gone) continue;
                    busy[static_cast<std::size_t>(a)] = 0;
                    for (const auto& [b, shared] : g.beside)
                        if (b > a && !g.not_with.contains(b)) pairs.push_back({shared / std::min(g.rim, group[static_cast<std::size_t>(b)].rim), a, b});
                }
                if (pairs.empty()) break;
                std::sort(pairs.begin(), pairs.end(), [](const Pair& p, const Pair& q) { return p.worth != q.worth ? p.worth > q.worth : std::tie(p.a, p.b) < std::tie(q.a, q.b); });
                // The best of them that have nothing to do with each other are tried at the same time.
                std::vector<Pair> now;
                for (const Pair& p : pairs) {
                    if (p.worth < 0.6 * pairs.front().worth || now.size() == 64) break;
                    if (busy[static_cast<std::size_t>(p.a)] || busy[static_cast<std::size_t>(p.b)]) continue;
                    busy[static_cast<std::size_t>(p.a)] = busy[static_cast<std::size_t>(p.b)] = 1;
                    now.push_back(p);
                }
                std::vector<Laid> laid(now.size());
                std::vector<std::vector<int>> both(now.size());
                ThreadPool::shared().parallelFor(0, static_cast<int>(now.size()), [&](int k) {
                    const auto i = static_cast<std::size_t>(k);
                    const Group &a = group[static_cast<std::size_t>(now[i].a)], &b = group[static_cast<std::size_t>(now[i].b)];
                    both[i] = a.triangles;
                    both[i].insert(both[i].end(), b.triangles.begin(), b.triangles.end());
                    laid[i] = Piece(s, both[i]).lay(limits.stretch, limits.share, -1, 2, kRounds);
                }, 1);
                for (std::size_t i = 0; i < now.size(); ++i) {
                    Group &a = group[static_cast<std::size_t>(now[i].a)], &b = group[static_cast<std::size_t>(now[i].b)];
                    const double shared = a.beside[now[i].b];
                    if (!laid[i].whole || laid[i].strained > limits.share || laid[i].slits - a.slits - b.slits > 0.8 * shared) {
                        a.not_with.insert(now[i].b), b.not_with.insert(now[i].a);
                        continue;
                    }
                    a.triangles = std::move(both[i]);
                    a.rim += b.rim - 2. * shared;
                    a.slits = laid[i].slits, a.darts = laid[i].darts;
                    a.beside.erase(now[i].b);
                    b.beside.erase(now[i].a);
                    for (const auto& [c, rim] : b.beside) {
                        a.beside[c] += rim;
                        auto& other = group[static_cast<std::size_t>(c)];
                        other.beside.erase(now[i].b);
                        other.beside[now[i].a] += rim;
                    }
                    // What would not go with a part of it will hardly go with all of it.
                    for (const int c : b.not_with) a.not_with.insert(c), group[static_cast<std::size_t>(c)].not_with.insert(now[i].a);
                    b = {};
                    b.gone = true;
                }
            }
        }, 1);
        Cutting c;
        c.piece.assign(patch.size(), -1);
        for (const auto& g : group) {
            if (g.gone || g.triangles.empty()) continue;
            for (const int i : g.triangles) c.piece[static_cast<std::size_t>(i)] = static_cast<int>(c.darts.size());
            c.darts.push_back(g.darts);
        }
        return c;
    }

}// namespace threepp::unwrapping

#endif//THREEPP_UNWRAP_CUT_HPP
