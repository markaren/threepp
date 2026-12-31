#include "threepp/extras/geometry/Unwrap.hpp"

#include "threepp/core/BufferGeometry.hpp"

#include "unwrap/Cut.hpp"
#include "unwrap/Pack.hpp"
#include "unwrap/Shorten.hpp"

#include "meshoptimizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>

using namespace threepp;
using namespace threepp::unwrapping;

namespace {

    // Where to cut is found out on a mesh of about this many triangles, whatever the surface has, of which each body has
    // no fewer than so many, or all of its own.
    constexpr std::size_t kCoarse = 20000;
    constexpr std::size_t kLeast = 200;
    constexpr int kPatches = 800;
    constexpr int kRounds = 80;
    constexpr int kFewRounds = 15;// to find out how many slits a part takes

    // Something that hangs together, and how many triangles its light version has.
    struct Body {
        std::vector<int> triangles;
        std::size_t light;
        double area;
    };

    // `size`: as how large each triangle counts.
    std::vector<Body> lightened(const Surface& s, const std::vector<double>& size) {
        std::vector<Body> all;
        const double whole = std::accumulate(size.begin(), size.end(), 0.);
        for (auto& triangles : bodies(s)) {
            Body b{std::move(triangles), 0, 0.};
            double sum = 0;
            for (const int i : b.triangles) b.area += s.area[static_cast<std::size_t>(i)], sum += size[static_cast<std::size_t>(i)];
            b.light = std::max(static_cast<std::size_t>(std::lround(static_cast<double>(kCoarse) * sum / whole)), kLeast);
            if (s.triangles.size() <= kCoarse * 3 / 2 || b.triangles.size() <= b.light * 3 / 2) b.light = b.triangles.size();
            all.push_back(std::move(b));
        }
        return all;
    }

    // Takes out what the light version is too coarse for.
    std::vector<Point3> eased(const Surface& s, const std::vector<Body>& all) {
        std::vector<std::vector<int>> beside(s.at.size());
        std::vector<int> rounds(s.at.size(), 0);
        for (const Body& b : all) {
            double sum = 0;
            for (const int i : b.triangles)
                for (std::size_t e = 3 * static_cast<std::size_t>(i), end = e + 3; e < end; ++e) {
                    beside[static_cast<std::size_t>(s.corner(e))].push_back(s.next(e));
                    beside[static_cast<std::size_t>(s.next(e))].push_back(s.corner(e));
                    sum += length(s.at[static_cast<std::size_t>(s.next(e))] - s.at[static_cast<std::size_t>(s.corner(e))]);
                }
            if (b.light == b.triangles.size()) continue;
            const double side = sum / static_cast<double>(3 * b.triangles.size()), size = 0.7 * std::sqrt(2. * b.area / static_cast<double>(b.light));
            const int often = std::min(static_cast<int>(std::lround(size * size / std::max(side * side, 1e-300))), 100);
            for (const int i : b.triangles)
                for (const int v : s.triangles[static_cast<std::size_t>(i)]) rounds[static_cast<std::size_t>(v)] = std::max(rounds[static_cast<std::size_t>(v)], often);
        }
        const int most = *std::max_element(rounds.begin(), rounds.end());
        std::vector<Point3> now = s.at, next = now;
        for (int round = 0; round < most; ++round) {
            ThreadPool::shared().parallelFor(0, static_cast<int>(now.size()), [&](int i) {
                const auto v = static_cast<std::size_t>(i);
                if (round >= rounds[v]) {
                    next[v] = now[v];
                    return;
                }
                Point3 mean;
                for (const int o : beside[v]) mean = mean + now[static_cast<std::size_t>(o)];
                next[v] = now[v] * 0.5 + mean * (0.5 / static_cast<double>(beside[v].size()));
            });
            std::swap(now, next);
        }
        return now;
    }

    // The same surface in fewer triangles, which keep to vertices it has.
    Surface coarse(const Surface& s, const std::vector<Body>& all, const std::vector<int>& parts, std::vector<int>& coarseParts, std::vector<Tri>& own, std::vector<int>& number) {
        // A vertex between two parts is one for each of them, and stays where the other is.
        std::map<std::pair<int, int>, int> split;
        std::vector<int> from;
        std::vector<unsigned int> index;
        std::vector<int> part;
        number.assign(s.at.size(), -1);
        own.resize(s.triangles.size());
        for (std::size_t i = 0; i < s.triangles.size(); ++i) {
            const int p = parts.empty() ? 0 : parts[i];
            for (std::size_t k = 0; k < 3; ++k) {
                const int v = s.triangles[i][k];
                int n;
                if (int& first = number[static_cast<std::size_t>(v)]; first < 0 || part[static_cast<std::size_t>(first)] == p) {
                    if (first < 0) first = static_cast<int>(from.size()), from.push_back(v), part.push_back(p);
                    n = first;
                } else {
                    const auto [it, fresh] = split.try_emplace({v, p}, static_cast<int>(from.size()));
                    if (fresh) from.push_back(v), part.push_back(p);
                    n = it->second;
                }
                own[i][k] = n;
                index.push_back(static_cast<unsigned int>(n));
            }
        }
        number = from;
        std::vector<std::vector<unsigned int>> light(all.size());
        ThreadPool::shared().parallelFor(0, static_cast<int>(all.size()), [&](int i) {
            const Body& b = all[static_cast<std::size_t>(i)];
            auto& less = light[static_cast<std::size_t>(i)];
            for (const int t : b.triangles)
                for (std::size_t k = 0; k < 3; ++k) less.push_back(index[3 * static_cast<std::size_t>(t) + k]);
            if (b.light == b.triangles.size()) return;
            auto mine = less;// its vertices
            std::sort(mine.begin(), mine.end());
            mine.erase(std::unique(mine.begin(), mine.end()), mine.end());
            for (auto& v : less) v = static_cast<unsigned int>(std::lower_bound(mine.begin(), mine.end(), v) - mine.begin());
            std::vector<float> at;
            for (const auto v : mine) {
                const Point3& p = s.eased[static_cast<std::size_t>(from[v])];
                at.insert(at.end(), {static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)});
            }
            less.resize(meshopt_simplify(less.data(), less.data(), less.size(), at.data(), mine.size(), 3 * sizeof(float), 3 * b.light, 1.f, 0, nullptr));
            for (auto& v : less) v = mine[v];
        }, 1);
        index.clear();
        for (const auto& less : light) index.insert(index.end(), less.begin(), less.end());
        Surface c;
        c.at.reserve(from.size());
        for (const int v : from) c.at.push_back(s.eased[static_cast<std::size_t>(v)]);
        c.eased = c.at;
        coarseParts.clear();
        for (std::size_t i = 0; i < index.size(); i += 3) {
            c.triangles.push_back({static_cast<int>(index[i]), static_cast<int>(index[i + 1]), static_cast<int>(index[i + 2])});
            coarseParts.push_back(part[index[i]]);
        }
        // Corners at the same place are the same place again; the parts keep them apart.
        Surface joined = c;
        for (auto& t : joined.triangles)
            for (int& v : t) v = from[static_cast<std::size_t>(v)];
        joined.join(coarseParts);
        c.across = joined.across;
        c.measure();
        return c;
    }

    // From the few triangles to the many: each belongs to the piece that is nearest along the surface.
    std::vector<int> spread(const Surface& s, const std::vector<Tri>& own, const std::vector<int>& number, const Surface& c, const std::vector<int>& piece) {
        const std::size_t n = number.size();
        // Where nothing was left out, that is all there is to it.
        std::map<Tri, int> same;
        const auto turned = [](Tri t) {
            std::rotate(t.begin(), std::min_element(t.begin(), t.end()), t.end());
            return t;
        };
        for (std::size_t i = 0; i < c.triangles.size(); ++i) same.emplace(turned(c.triangles[i]), piece[i]);
        std::vector<int> kept(own.size(), -1);
        std::vector<char> thinned(n, 0);
        for (std::size_t i = 0; i < own.size(); ++i) {
            if (const auto it = same.find(turned(own[i])); it != same.end()) kept[i] = it->second;
            else
                for (const int v : own[i]) thinned[static_cast<std::size_t>(v)] = 1;
        }
        std::vector<int> of(n, -1);// -1: none of its own, -2: between several
        std::vector<int> seeds(1 + static_cast<std::size_t>(*std::max_element(piece.begin(), piece.end())), 0);
        for (std::size_t i = 0; i < c.triangles.size(); ++i)
            for (const int v : c.triangles[i]) {
                int& o = of[static_cast<std::size_t>(v)];
                o = o == -1 || o == piece[i] ? piece[i] : -2;
            }
        for (int& o : of)
            if (o >= 0) ++seeds[static_cast<std::size_t>(o)];
        for (std::size_t i = 0; i < c.triangles.size(); ++i)// a piece that is all rim
            if (seeds[static_cast<std::size_t>(piece[i])] == 0)
                for (const int v : c.triangles[i])
                    if (of[static_cast<std::size_t>(v)] == -2) of[static_cast<std::size_t>(v)] = piece[i];
        std::vector<std::vector<int>> beside(n);
        for (const auto& t : own)
            for (std::size_t k = 0; k < 3; ++k) beside[static_cast<std::size_t>(t[k])].push_back(t[(k + 1) % 3]), beside[static_cast<std::size_t>(t[(k + 1) % 3])].push_back(t[k]);
        std::vector<double> far(n, 1e300);
        using Entry = std::pair<double, int>;
        std::priority_queue<Entry, std::vector<Entry>, std::greater<>> open;
        for (std::size_t v = 0; v < n; ++v) {
            if (of[v] >= 0) far[v] = 0., open.emplace(0., static_cast<int>(v));
            else of[v] = -1;
        }
        const auto at = [&](int v) { return s.eased[static_cast<std::size_t>(number[static_cast<std::size_t>(v)])]; };
        while (!open.empty()) {
            const auto [d, v] = open.top();
            open.pop();
            if (d > far[static_cast<std::size_t>(v)]) continue;
            for (const int o : beside[static_cast<std::size_t>(v)]) {
                const double there = d + length(at(o) - at(v));
                if (there < far[static_cast<std::size_t>(o)]) far[static_cast<std::size_t>(o)] = there, of[static_cast<std::size_t>(o)] = of[static_cast<std::size_t>(v)], open.emplace(there, o);
            }
        }
        // The lines between them drawn smooth: each vertex near one goes with most of what is about it.
        using Share = std::vector<std::pair<int, float>>;
        std::vector<Share> share(n);
        std::vector<int> near;
        std::vector<char> in(n, 0);
        for (std::size_t v = 0; v < n; ++v)
            if (std::any_of(beside[v].begin(), beside[v].end(), [&](int o) { return of[static_cast<std::size_t>(o)] != of[v]; })) near.push_back(static_cast<int>(v)), in[v] = 1;
        for (std::size_t from = 0, ring = 0; ring < 6; ++ring) {
            const std::size_t end = near.size();
            for (; from < end; ++from)
                for (const int o : beside[static_cast<std::size_t>(near[from])])
                    if (!in[static_cast<std::size_t>(o)]) near.push_back(o), in[static_cast<std::size_t>(o)] = 1;
        }
        for (const int v : near) share[static_cast<std::size_t>(v)] = {{of[static_cast<std::size_t>(v)], 1.f}};
        std::vector<Share> next(near.size());
        for (int round = 0; round < 12; ++round) {
            ThreadPool::shared().parallelFor(0, static_cast<int>(near.size()), [&](int i) {
                const auto v = static_cast<std::size_t>(near[static_cast<std::size_t>(i)]);
                Share& sum = next[static_cast<std::size_t>(i)];
                sum = share[v];
                const float each = 1.f / static_cast<float>(beside[v].size());
                const auto add = [&](int p, float w) {
                    for (auto& [q, all] : sum)
                        if (q == p) {
                            all += w;
                            return;
                        }
                    sum.emplace_back(p, w);
                };
                for (const int o : beside[v]) {
                    if (!in[static_cast<std::size_t>(o)]) add(of[static_cast<std::size_t>(o)], each);
                    else
                        for (const auto& [p, w] : share[static_cast<std::size_t>(o)]) add(p, w * each);
                }
                for (auto& [_, w] : sum) w *= 0.5f;
            });
            for (std::size_t i = 0; i < near.size(); ++i) std::swap(share[static_cast<std::size_t>(near[i])], next[i]);
        }
        for (const int v : near) {
            const auto& all = share[static_cast<std::size_t>(v)];
            of[static_cast<std::size_t>(v)] = std::max_element(all.begin(), all.end(), [](const auto& p, const auto& q) { return p.second != q.second ? p.second < q.second : p.first > q.first; })->first;
        }
        std::vector<int> out(own.size());
        for (std::size_t i = 0; i < own.size(); ++i) {
            const auto a = static_cast<std::size_t>(own[i][0]), b = static_cast<std::size_t>(own[i][1]), d = static_cast<std::size_t>(own[i][2]);
            if (kept[i] >= 0 && !thinned[a] && !thinned[b] && !thinned[d]) out[i] = kept[i];
            else out[i] = of[b] == of[d] ? of[b] : of[a];
        }
        return out;
    }

    // Whatever of a piece doesn't hang together with the most of it goes to the piece it has the longest rim with.
    void tidy(const Surface& s, std::vector<int>& piece, int count) {
        for (int round = 0; round < 8; ++round) {
            std::vector<int> body(piece.size()), whose;
            std::vector<double> area;
            for (const auto& triangles : bodies(s, piece)) {
                whose.push_back(piece[static_cast<std::size_t>(triangles[0])]);
                double size = 0;
                for (const int t : triangles) body[static_cast<std::size_t>(t)] = static_cast<int>(area.size()), size += s.area[static_cast<std::size_t>(t)] + 1e-300;
                area.push_back(size);
            }
            std::vector<int> main(static_cast<std::size_t>(count), -1);
            for (std::size_t b = 0; b < area.size(); ++b)
                if (int& m = main[static_cast<std::size_t>(whose[b])]; m < 0 || area[b] > area[static_cast<std::size_t>(m)]) m = static_cast<int>(b);
            std::vector<std::map<int, double>> beside(area.size());
            for (std::size_t e = 0; e < s.sides(); ++e) {
                const auto b = static_cast<std::size_t>(body[e / 3]);
                if (main[static_cast<std::size_t>(whose[b])] == static_cast<int>(b) || s.across[e] < 0) continue;
                if (const int o = piece[static_cast<std::size_t>(s.across[e]) / 3]; o != whose[b]) beside[b][o] += s.price[e];
            }
            bool changed = false;
            for (std::size_t i = 0; i < piece.size(); ++i) {
                const auto b = static_cast<std::size_t>(body[i]);
                if (main[static_cast<std::size_t>(whose[b])] == static_cast<int>(b)) continue;
                if (beside[b].empty()) continue;
                piece[i] = std::max_element(beside[b].begin(), beside[b].end(), [](const auto& p, const auto& q) { return p.second < q.second; })->first;
                changed = true;
            }
            if (!changed) break;
        }
        // No triangle sticks out of its piece like a tooth, unless it is a good part of it.
        std::vector<double> area(static_cast<std::size_t>(count), 0.);
        for (std::size_t i = 0; i < piece.size(); ++i) area[static_cast<std::size_t>(piece[i])] += s.area[i];
        for (int round = 0, changed = 1; round < 12 && changed; ++round) {
            changed = 0;
            for (std::size_t i = 0; i < piece.size(); ++i) {
                std::array<int, 3> beside{-1, -1, -1};
                for (std::size_t e = 0; e < 3; ++e)
                    if (const int o = s.across[3 * i + e]; o >= 0) beside[e] = piece[static_cast<std::size_t>(o) / 3];
                for (std::size_t e = 0; e < 3; ++e)
                    if (const int o = beside[e]; o >= 0 && o != piece[i] && o == beside[(e + 1) % 3] && beside[(e + 2) % 3] == piece[i] && s.area[i] < 0.002 * std::min(area[static_cast<std::size_t>(o)], area[static_cast<std::size_t>(piece[i])])) {
                        piece[i] = o, changed = 1;
                        break;
                    }
            }
        }
    }

    // In two, along the middle between its two ends.
    std::pair<std::vector<int>, std::vector<int>> halves(const Surface& s, const std::vector<int>& triangles) {
        std::unordered_map<int, std::pair<double, int>> far;
        const auto run = [&](std::vector<std::pair<int, int>> from) {
            for (const int i : triangles) far[i] = {1e300, 0};
            using Entry = std::tuple<double, int, int>;
            std::priority_queue<Entry, std::vector<Entry>, std::greater<>> open;
            for (const auto& [i, side] : from) far[i] = {0., side}, open.emplace(0., i, side);
            int last = triangles[0];
            while (!open.empty()) {
                const auto [d, i, side] = open.top();
                open.pop();
                if (far[i] != std::pair{d, side}) continue;
                last = i;
                for (std::size_t e = 0; e < 3; ++e) {
                    const int o = s.across[3 * static_cast<std::size_t>(i) + e];
                    if (o < 0) continue;
                    const auto it = far.find(o / 3);
                    if (it == far.end()) continue;
                    const double there = d + length(s.middle(static_cast<std::size_t>(o) / 3) - s.middle(static_cast<std::size_t>(i))) + 1e-300;
                    if (there < it->second.first) it->second = {there, side}, open.emplace(there, o / 3, side);
                }
            }
            return last;
        };
        int a = run({{triangles[0], 0}}), b = run({{a, 0}});
        if (a == b) b = triangles[0] == a ? triangles[1] : triangles[0];
        run({{a, 0}, {b, 1}});
        std::pair<std::vector<int>, std::vector<int>> out;
        for (const int i : triangles) (far[i].second == 0 && far[i].first < 1e300 ? out.first : out.second).push_back(i);
        return out;
    }

    std::shared_ptr<BufferAttribute> taken(const BufferAttribute& from, const std::vector<unsigned int>& vertices) {
        const auto pick = [&]<class T>(const TypedBufferAttribute<T>& a) -> std::shared_ptr<BufferAttribute> {
            const auto size = static_cast<std::size_t>(a.itemSize());
            std::vector<T> to(vertices.size() * size);
            for (std::size_t i = 0; i < vertices.size(); ++i)
                for (std::size_t k = 0; k < size; ++k) to[i * size + k] = a.array()[vertices[i] * size + k];
            return TypedBufferAttribute<T>::create(std::move(to), a.itemSize(), a.normalized());
        };
        std::shared_ptr<BufferAttribute> out;
        const auto as = [&]<class T>(T) {
            if (const auto* a = dynamic_cast<const TypedBufferAttribute<T>*>(&from); a && !out) out = pick(*a);
        };
        as(float{}), as(0u), as(std::uint8_t{}), as(std::int8_t{}), as(std::uint16_t{}), as(std::int16_t{});
        return out;
    }

}// namespace

Unwrapped threepp::unwrap(const BufferGeometry& geometry, const UnwrapOptions& options) {

    const auto* position = geometry.getAttribute<float>("position");
    if (!position) throw std::invalid_argument("unwrap: the geometry has no positions");
    if (!(options.stretch > 1.f)) throw std::invalid_argument("unwrap: stretch must be more than 1");
    if (options.size < 16 || !(options.margin >= 0.f) || options.margin * 8.f > static_cast<float>(options.size)) throw std::invalid_argument("unwrap: no room on a sheet of this size with this margin");

    std::vector<unsigned int> index;
    if (geometry.hasIndex()) index = geometry.getIndex()->array();
    else {
        index.resize(static_cast<std::size_t>(position->count()));
        std::iota(index.begin(), index.end(), 0u);
    }
    index.resize(index.size() / 3 * 3);
    const std::size_t all = index.size() / 3;
    if (all == 0) throw std::invalid_argument("unwrap: the geometry has no triangles");
    if (*std::max_element(index.begin(), index.end()) >= static_cast<unsigned int>(position->count())) throw std::invalid_argument("unwrap: the index has vertices that the geometry doesn't");
    if (!options.parts.empty() && options.parts.size() != all) throw std::invalid_argument("unwrap: " + std::to_string(options.parts.size()) + " parts for " + std::to_string(all) + " triangles");
    if (!options.detail.empty() && options.detail.size() != static_cast<std::size_t>(position->count())) throw std::invalid_argument("unwrap: " + std::to_string(options.detail.size()) + " numbers of detail for " + std::to_string(position->count()) + " vertices");
    if (!std::all_of(options.detail.begin(), options.detail.end(), [](float d) { return d > 0.f && std::isfinite(d); })) throw std::invalid_argument("unwrap: detail has to be more than 0 everywhere");
    const auto detail = [&](std::size_t t) { return std::max({options.detail[index[3 * t]], options.detail[index[3 * t + 1]], options.detail[index[3 * t + 2]]}); };// of a triangle

    Surface s;
    s.at.reserve(static_cast<std::size_t>(position->count()));
    for (int i = 0; i < position->count(); ++i) s.at.push_back({position->getX(i), position->getY(i), position->getZ(i)});
    if (!std::all_of(s.at.begin(), s.at.end(), [](const Point3& p) { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); })) throw std::invalid_argument("unwrap: the geometry has positions that aren't numbers");
    const auto same = welded(s.at);
    s.triangles.reserve(all);
    std::vector<std::size_t> which;// of the geometry's triangles each of these is
    std::vector<int> parts;
    for (std::size_t i = 0; i < all; ++i) {
        const Tri t{same[index[3 * i]], same[index[3 * i + 1]], same[index[3 * i + 2]]};
        if (t[0] == t[1] || t[1] == t[2] || t[2] == t[0]) continue;// only a line or a point, as at the tip of a cone
        s.triangles.push_back(t), which.push_back(i);
        if (!options.parts.empty()) parts.push_back(options.parts[i]);
    }
    std::vector<double> times;// as large as it is each part is on the sheet, next to the one with the least detail
    if (!options.detail.empty()) {// what differs in detail can't be of one piece
        const float least = *std::min_element(options.detail.begin(), options.detail.end());
        std::map<std::pair<int, int>, int> number;
        for (std::size_t i = 0; i < which.size(); ++i) {
            const int halfs = static_cast<int>(std::floor(2.f * std::log2(detail(which[i]) / least) + 1e-3f));// how often it grows by a half, or nearly
            const auto [it, fresh] = number.try_emplace({parts.size() > i ? parts[i] : 0, halfs}, static_cast<int>(number.size()));
            if (fresh) times.push_back(std::ldexp(1., halfs));
            if (options.parts.empty()) parts.push_back(it->second);
            else
                parts[i] = it->second;
        }
        if (number.size() == 1) parts.clear(), times.clear();
    }
    // All that is shared out goes by this.
    const auto sizes = [&](const Surface& of, const std::vector<int>& part) {
        std::vector<double> size = of.area;
        for (std::size_t i = 0; i < size.size() && !times.empty(); ++i) size[i] *= times[static_cast<std::size_t>(part[i])];
        return size;
    };
    s.eased = s.at;
    s.sheets();
    if (!parts.empty()) s.join(parts);
    s.measure();
    const double area = std::accumulate(s.area.begin(), s.area.end(), 0.);
    if (!(area > 0.)) throw std::invalid_argument("unwrap: the geometry has no area");
    {// Neither do specks count that are less than a texel, and in the way of what they are stuck to.
        std::vector<char> speck(s.triangles.size(), 0);
        for (const auto& body : bodies(s)) {
            double size = 0;
            for (const int t : body) size += s.area[static_cast<std::size_t>(t)];
            if (size < 1e-8 * area)
                for (const int t : body) speck[static_cast<std::size_t>(t)] = 1;
        }
        if (std::find(speck.begin(), speck.end(), 1) != speck.end()) {
            std::size_t kept = 0;
            for (std::size_t i = 0; i < speck.size(); ++i) {
                if (speck[i]) continue;
                s.triangles[kept] = s.triangles[i], which[kept] = which[i];
                if (!parts.empty()) parts[kept] = parts[i];
                ++kept;
            }
            s.triangles.resize(kept), which.resize(kept);
            if (!parts.empty()) parts.resize(kept);
            s.join(parts);
            s.measure();
        }
    }
    const std::size_t count = s.triangles.size();
    const auto size = sizes(s, parts);
    const double whole = std::accumulate(size.begin(), size.end(), 0.);
    const auto light = lightened(s, size);
    s.eased = eased(s, light);
    s.measure();

    std::vector<int> coarseParts, number;
    std::vector<Tri> own;
    const Surface c = coarse(s, light, parts, coarseParts, own, number);
    const auto patch = patches(c, std::min(kPatches, static_cast<int>(c.triangles.size())), sizes(c, coarseParts));
    const Limits limits{options.stretch, 0.05};
    const Cutting cutting = joined(c, patch, limits);
    std::vector<int> piece = spread(s, own, number, c, cutting.piece);
    for (int& p : piece) p = std::max(p, 0);
    tidy(s, piece, static_cast<int>(cutting.darts.size()));

    struct Part {
        std::vector<int> triangles;
        int darts = -1;// below zero: not known yet
        Laid laid;
    };
    std::vector<Part> open, done;
    std::vector<std::size_t> most(cutting.darts.size(), 0);// 1 + the largest part of each piece
    for (auto& triangles : bodies(s, piece)) {             // what doesn't hang together is a piece each
        auto& m = most[static_cast<std::size_t>(piece[static_cast<std::size_t>(triangles[0])])];
        open.push_back({std::move(triangles), -1, {}});
        if (m == 0 || open.back().triangles.size() > open[m - 1].triangles.size()) m = open.size();
    }
    for (std::size_t p = 0; p < most.size(); ++p)
        if (most[p] > 0) open[most[p] - 1].darts = cutting.darts[p];
    while (!open.empty()) {
        std::erase_if(open, [](const Part& p) { return p.triangles.empty(); });
        std::stable_sort(open.begin(), open.end(), [](const Part& a, const Part& b) { return a.triangles.size() > b.triangles.size(); });
        ThreadPool::shared().parallelFor(0, static_cast<int>(open.size()), [&](int i) {
            Part& p = open[static_cast<std::size_t>(i)];
            if (p.darts < 0) p.darts = Piece(s, p.triangles).lay(limits.stretch, limits.share, -1, 2, kFewRounds).darts;
            p.laid = Piece(s, p.triangles).lay(limits.stretch, limits.share, p.darts, 2, kRounds);
        }, 1);
        std::vector<Part> next;
        for (auto& p : open) {
            double sum = 0;
            for (const int i : p.triangles) sum += size[static_cast<std::size_t>(i)];
            // A crumpled spot that is next to nothing of the whole isn't worth a piece of its own.
            if ((p.laid.whole && p.laid.strained * sum <= std::max(3. * limits.share * sum, 5e-4 * whole)) || p.triangles.size() == 1) {
                done.push_back(std::move(p));
                continue;
            }
            if (p.laid.apart.empty()) {
                auto [a, b] = halves(s, p.triangles);
                next.push_back({std::move(a), -1, {}}), next.push_back({std::move(b), -1, {}});
                continue;
            }
            std::vector<Part> parts(1 + static_cast<std::size_t>(*std::max_element(p.laid.apart.begin(), p.laid.apart.end())));
            for (std::size_t i = 0; i < p.triangles.size(); ++i) parts[static_cast<std::size_t>(p.laid.apart[i])].triangles.push_back(p.triangles[i]);
            for (auto& q : parts) next.push_back(std::move(q));
        }
        open = std::move(next);
    }

    if (!options.detail.empty()) {// more texels to a length: as if it were larger
        for (auto& p : done) {
            double all = 1e-300, sum = 0;
            for (const int i : p.triangles) {
                const double here = s.area[static_cast<std::size_t>(i)] + 1e-300 / static_cast<double>(p.triangles.size());
                all += here, sum += here * detail(which[static_cast<std::size_t>(i)]);
            }
            for (auto& t : p.laid.uv)
                for (auto& q : t) q = q * (sum / all);
            for (auto& rim : p.laid.rims)
                for (auto& q : rim) q = q * (sum / all);
        }
    }

    // Those that are so long that the sheet can't be three fifths full for them are cut across, if they hold back enough of the
    // others. One that is about all there is stays whole.
    std::vector<double> flat(done.size(), 0.);
    for (std::size_t i = 0; i < done.size(); ++i)
        for (const auto& t : done[i].laid.uv) flat[i] += 0.5 * std::abs(cross(t[1] - t[0], t[2] - t[0]));
    const double laid = std::accumulate(flat.begin(), flat.end(), 0.), side = std::sqrt(laid / 0.6);
    std::vector<std::size_t> longer;
    double held = laid;
    for (std::size_t i = 0; i < done.size(); ++i) {
        std::vector<Point2> points;
        for (const auto& rim : done[i].laid.rims) points.insert(points.end(), rim.begin(), rim.end());
        if (!points.empty() && Extent(points).side > side) longer.push_back(i), held -= flat[i];
    }
    if (held < 0.2 * laid) longer.clear();
    for (const std::size_t i : longer) {
        auto shorter = Shortener(s, done[i].triangles, done[i].laid.uv).parts(0.5 * side);
        for (std::size_t k = 0; k < shorter.size(); ++k) {
            Part part{std::move(shorter[k].first), 0, std::move(shorter[k].second)};
            if (k == 0) done[i] = std::move(part);
            else
                done.push_back(std::move(part));
        }
    }

    std::vector<std::vector<std::vector<Point2>>> rims;
    for (auto& p : done) {
        if (p.laid.uv.empty()) p.laid.uv.assign(1, {}), p.laid.rims.assign(1, {{}, {}, {}});// a triangle without any area
        rims.push_back(std::move(p.laid.rims));
    }
    const Packing packing = packed(rims, options.margin / static_cast<double>(options.size), std::min(options.size, 1024));
    if (packing.scale <= 0.) throw std::invalid_argument("unwrap: " + std::to_string(done.size()) + " pieces don't fit on a sheet of this size with this margin");

    Unwrapped out;
    out.count = static_cast<int>(done.size());
    out.density = static_cast<float>(packing.scale * options.size);
    out.pieces.assign(all, -1);
    std::vector<Point2> uv(3 * all);
    double used = 0;
    for (std::size_t p = 0; p < done.size(); ++p)
        for (std::size_t i = 0; i < done[p].triangles.size(); ++i) {
            const std::size_t t = which[static_cast<std::size_t>(done[p].triangles[i])];
            out.pieces[t] = static_cast<int>(p);
            for (std::size_t k = 0; k < 3; ++k) uv[3 * t + k] = packing.of[p](done[p].laid.uv[i][k], packing.scale);
            used += 0.5 * std::abs(cross(uv[3 * t + 1] - uv[3 * t], uv[3 * t + 2] - uv[3 * t]));
        }
    out.used = static_cast<float>(used);
    if (count < all) {// what was left out goes along with a triangle that has it for a side, or an end of it at least
        std::vector<std::vector<std::size_t>> about(s.at.size());
        for (const std::size_t t : which)
            for (std::size_t c = 3 * t; c < 3 * t + 3; ++c) about[static_cast<std::size_t>(same[index[c]])].push_back(c);
        for (std::size_t t = 0; t < all; ++t) {
            if (out.pieces[t] >= 0) continue;
            int most = 0;
            for (std::size_t c = 3 * t; c < 3 * t + 3; ++c)
                for (const std::size_t near : about[static_cast<std::size_t>(same[index[c]])]) {
                    std::array<std::size_t, 3> as{near, near, near};
                    int found = 0;
                    for (std::size_t k = 0; k < 3; ++k)
                        for (std::size_t o = near / 3 * 3; o < near / 3 * 3 + 3; ++o)
                            if (same[index[o]] == same[index[3 * t + k]]) as[k] = o, ++found;
                    if (found <= most) continue;
                    most = found;
                    out.pieces[t] = out.pieces[near / 3];
                    for (std::size_t k = 0; k < 3; ++k) uv[3 * t + k] = uv[as[k]];
                }
            out.pieces[t] = std::max(out.pieces[t], 0);
        }
    }

    // One vertex for every place on the sheet that each of the old ones has.
    std::vector<int> corners(3 * all);
    std::iota(corners.begin(), corners.end(), 0);
    const auto key = [&](int i) { const auto c1 = static_cast<std::size_t>(i); return std::make_tuple(index[c1], static_cast<float>(uv[c1].x), static_cast<float>(uv[c1].y)); };
    std::sort(corners.begin(), corners.end(), [&](int a, int b) { return key(a) != key(b) ? key(a) < key(b) : a < b; });
    std::vector<unsigned int> newIndex(3 * all);
    std::vector<float> newUv;
    for (std::size_t i = 0; i < corners.size(); ++i) {
        const auto k = static_cast<std::size_t>(corners[i]);
        if (i == 0 || key(corners[i]) != key(corners[i - 1])) {
            out.vertices.push_back(index[k]);
            newUv.push_back(static_cast<float>(uv[k].x)), newUv.push_back(static_cast<float>(uv[k].y));
        }
        newIndex[k] = static_cast<unsigned int>(out.vertices.size() - 1);
    }
    out.geometry = BufferGeometry::create();
    for (const auto& [name, attribute] : geometry.getAttributes())
        if (name != "uv")
            if (auto a = taken(*attribute, out.vertices)) out.geometry->setAttribute(name, std::move(a));
    for (const auto& [name, targets] : geometry.getMorphAttributes())
        for (const auto& target : targets)
            if (auto a = taken(*target, out.vertices)) out.geometry->getOrCreateMorphAttribute(name)->push_back(std::move(a));
    out.geometry->morphTargetsRelative = geometry.morphTargetsRelative;
    out.geometry->groups = geometry.groups;
    out.geometry->drawRange = geometry.drawRange;
    out.geometry->name = geometry.name;
    out.geometry->setAttribute("uv", FloatBufferAttribute::create(std::move(newUv), 2));
    out.geometry->setIndex(std::move(newIndex));
    return out;
}
