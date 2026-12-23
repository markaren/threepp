// The trails: which way they go over the land, and how they are worn into it.
//
// Between two of its points a trail goes the way that is easiest to walk. Uphill costs more than on the level, a climb
// steeper than it may be a lot more, and so does going straight up a slope: a path that does holds no water off and is
// washed out, so builders keep to half the slope's own steepness or less. It keeps clear of the trees, and otherwise some
// ground is a little easier than other ground, for no reason that can be seen: that is what makes it wind.

#include "CorridorsImpl.hpp"

#include "threepp/extras/core/NoiseUtils.hpp"
#include "threepp/extras/curves/CatmullRomCurve3.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <limits>
#include <queue>
#include <stdexcept>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    constexpr float kDeep = 0.055f;      // worn so far down in the middle
    constexpr float kLean = 1.f / 12.f;  // across it at most
    constexpr float kTrunk = 0.2f;       // a tree's

    std::int64_t squareKey(int ix, int iz) {
        return (static_cast<std::int64_t>(ix) << 32) ^ static_cast<std::uint32_t>(iz);
    }
    int trailSquareOf(float v) { return static_cast<int>(std::floor(v / kTrailSquare)); }

    // From 0 to 1, a crest about every `size` metres.
    float wave(float x, float z, float size, unsigned int seed) {
        x /= size;
        z /= size;
        const int ix = static_cast<int>(std::floor(x)), iz = static_cast<int>(std::floor(z));
        const float u = noise::fade(x - static_cast<float>(ix)), v = noise::fade(z - static_cast<float>(iz));
        return mix(mix(noise::hash2(ix, iz, seed), noise::hash2(ix + 1, iz, seed), u),
                   mix(noise::hash2(ix, iz + 1, seed), noise::hash2(ix + 1, iz + 1, seed), u), v);
    }

    double lengthOf(const MapLine& line) {
        double out = 0;
        for (std::size_t i = 1; i < line.size(); ++i) out += (line[i] - line[i - 1]).length();
        return out;
    }

    // The same line in points evenly apart, straight from one of the old ones to the next.
    MapLine spaced(const MapLine& line, double step) {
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

    bool isBy(const MapLine& places, const MapPoint& p) {
        return std::ranges::any_of(places, [&](const MapPoint& q) { return (q - p).length() < 0.8; });
    }

    // Its ends stay where they are, and it goes on through these places.
    void ease(MapLine& line, const MapLine& through, int rounds) {
        for (int round = 0; round < rounds; ++round) {
            const MapLine p = line;
            for (std::size_t i = 1; i + 1 < p.size(); ++i) {
                if (!isBy(through, p[i])) line[i] = p[i] * 0.5 + (p[i - 1] + p[i + 1]) * 0.25;
            }
        }
    }

    // Bends sharper than this radius made wider, each where it is.
    void widen(MapLine& line, const MapLine& through, double radius) {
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
            if (round % 10 == 9) line = spaced(line, kTrailStep);
        }
    }

    // The trees by where they stand, for the nearest one within 4 m.
    class Trunks {

    public:
        explicit Trunks(const std::vector<Vector3>& places) {
            for (const auto& p : places) squares_[squareKey(trailSquareOf(p.x), trailSquareOf(p.z))].push_back({p.x, p.z});
        }

        [[nodiscard]] double nearest(const MapPoint& p, MapPoint& at) const {
            double best = kTrailSquare;
            if (squares_.empty()) return best;
            const int ix = trailSquareOf(static_cast<float>(p.x)), iz = trailSquareOf(static_cast<float>(p.z));
            for (int j = -1; j <= 1; ++j) {
                for (int i = -1; i <= 1; ++i) {
                    const auto found = squares_.find(squareKey(ix + i, iz + j));
                    if (found == squares_.end()) continue;
                    for (const auto& q : found->second) {
                        if (const double d = (q - p).length(); d < best) {
                            best = d;
                            at = q;
                        }
                    }
                }
            }
            return best;
        }

    private:
        std::unordered_map<std::int64_t, MapLine> squares_;
    };

    // The land between two places in squares, and the easiest way over it.
    class Ground {

    public:
        // `others`: where trails are already, and `own` is this one.
        Ground(const auto& land, const TrailOptions& options, const Trunks& trunks, const MapLine& others, const MapLine& own, const MapPoint& from, const MapPoint& to): options_(options) {

            const double run = (to - from).length(), around = std::clamp(0.35 * run, 12.0, 90.0);
            const double wide = std::abs(to.x - from.x) + 2 * around, high = std::abs(to.z - from.z) + 2 * around;
            cell_ = std::max(1.25, std::sqrt(wide * high / 60000.0));
            x0_ = std::min(from.x, to.x) - around;
            z0_ = std::min(from.z, to.z) - around;
            nx_ = static_cast<int>(wide / cell_) + 2;
            nz_ = static_cast<int>(high / cell_) + 2;
            height_.resize(static_cast<std::size_t>(nx_) * nz_);
            toll_.resize(height_.size());
            steep_.resize(height_.size());
            ThreadPool::shared().parallelFor(0, nz_, [&](int j) {
                for (int i = 0; i < nx_; ++i) {
                    const MapPoint p = place(i, j);
                    const auto x = static_cast<float>(p.x), z = static_cast<float>(p.z);
                    const float h = land.withoutTrails(x, z);
                    height_[at(i, j)] = h;
                    float toll = 1.f + options.wander * (1.5f * wave(x, z, 13.f, 61u) + 1.0f * wave(x, z, 5.f, 62u));
                    // Across a road, not along it or its banks.
                    toll += 1.5f * (1.f - smooth(0.f, 4.f, land.roadDistance(x, z)));
                    if (h < options.lowest || !land.land.covers(x, z)) toll += 80.f;
                    MapPoint tree;
                    const auto free = static_cast<float>(trunks.nearest(p, tree)), need = needOf(options);
                    if (free < need) toll += 4.f + 14.f * (1.f - free / need);
                    toll += 0.5f * (1.f - smooth(need, need + 0.9f, free));
                    toll_[at(i, j)] = toll;
                }
            });
            // Nobody treads a new one beside another, but across it and off it.
            constexpr double kBeside = 3.0;
            std::vector<char> isBeside(toll_.size(), 0);
            const auto keepOff = [&](const MapPoint& p) {
                const auto low = [&](double v, double v0) { return std::max(static_cast<int>(std::ceil((v - kBeside - v0) / cell_)), 0); };
                const int i1 = std::min(static_cast<int>((p.x + kBeside - x0_) / cell_), nx_ - 1), j1 = std::min(static_cast<int>((p.z + kBeside - z0_) / cell_), nz_ - 1);
                for (int j = low(p.z, z0_); j <= j1; ++j) {
                    for (int i = low(p.x, x0_); i <= i1; ++i) isBeside[at(i, j)] |= (place(i, j) - p).length() < kBeside;
                }
            };
            for (const auto& p : others) {
                if (std::min((p - from).length(), (p - to).length()) > 2 * kBeside) keepOff(p);
            }
            for (const auto& p : own) keepOff(p);
            for (std::size_t k = 0; k < toll_.size(); ++k) toll_[k] += isBeside[k] ? 1.5f : 0.f;

            const auto reach = static_cast<float>(2.0 * cell_);
            for (int j = 0; j < nz_; ++j) {
                for (int i = 0; i < nx_; ++i) {
                    const auto h = [&](int a, int b) { return height_[at(std::clamp(a, 0, nx_ - 1), std::clamp(b, 0, nz_ - 1))]; };
                    steep_[at(i, j)] = std::hypot(h(i + 1, j) - h(i - 1, j), h(i, j + 1) - h(i, j - 1)) / reach;
                }
            }
        }

        // How far a trail's middle is to be from the middle of a trunk.
        [[nodiscard]] static float needOf(const TrailOptions& o) { return 0.6f * o.width + o.clearing + kTrunk; }

        // `heading`: which way one comes from the leg before, or -1; and then from this one.
        [[nodiscard]] MapLine way(const MapPoint& from, const MapPoint& to, int& heading) const {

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
            constexpr float kSquareTurn = 6.f;// metres' worth
            std::array<std::array<float, kWays>, kWays> turning{};
            for (int k = 0; k < kWays; ++k) {
                for (int l = 0; l < kWays; ++l) {
                    const auto [a, b] = kMoves[k];
                    const auto [c, d] = kMoves[l];
                    const auto back = static_cast<float>(1.0 - (a * c + b * d) / (std::hypot(a, b) * std::hypot(c, d)));
                    turning[k][l] = kSquareTurn * back * back;
                }
            }
            const int start = static_cast<int>(at(si, sj)), goal = static_cast<int>(at(gi, gj));
            std::vector<float> cost(height_.size() * kWays, std::numeric_limits<float>::max());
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
                    if (here == start && heading >= 0 && turning[came][k] > kSquareTurn) continue;// nor straight back from a point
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

    private:
        TrailOptions options_;
        double x0_, z0_, cell_;
        int nx_, nz_;
        std::vector<float> height_, toll_, steep_;

        [[nodiscard]] std::size_t at(int i, int j) const { return static_cast<std::size_t>(j) * nx_ + i; }
        [[nodiscard]] MapPoint place(int i, int j) const { return {x0_ + i * cell_, z0_ + j * cell_}; }

        // To walk a metre from the one to the other; at least 1.
        [[nodiscard]] float effort(std::size_t a, std::size_t b, float run) const {
            const float grade = std::abs(height_[b] - height_[a]) / run, share = grade / std::max(options_.maxGrade, 0.02f);
            float out = 0.5f * (toll_[a] + toll_[b]) + 1.2f * share * share;
            if (share > 1.f) out += 40.f * (share - 1.f) * (share - 1.f);
            const float slope = 0.5f * (steep_[a] + steep_[b]);
            if (slope > 0.08f) out += 3.f * std::max(grade / slope - 0.5f, 0.f);
            return out + 4.f * smooth(0.6f, 1.2f, slope);
        }
    };

    MapLine wayOf(const auto& land, const Trail& trail, const MapLine& others) {

        const auto& o = trail.options;
        MapLine line;
        if (o.wander <= 0.f) {
            CatmullRomCurve3 curve(trail.points);
            const int samples = 24 * static_cast<int>(trail.points.size());
            for (int i = 0; i <= samples; ++i) {
                Vector3 p;
                curve.getPoint(static_cast<float>(i) / static_cast<float>(samples), p);
                line.push_back({p.x, p.z});
            }
            line = spaced(line, kTrailStep);
            ease(line, {}, 3);
            return spaced(line, kTrailStep);
        }
        std::vector<Vector3> standing;// those that no road has taken
        std::ranges::copy_if(o.trees, std::back_inserter(standing), [&](const Vector3& p) { return !land.blocks(p.x, p.z, 10.f); });
        const Trunks trunks(standing);
        int heading = -1;
        for (std::size_t i = 1; i < trail.points.size(); ++i) {
            const MapPoint a{trail.points[i - 1].x, trail.points[i - 1].z}, b{trail.points[i].x, trail.points[i].z};
            const MapLine leg = Ground(land, o, trunks, others, line, a, b).way(a, b, heading);
            line.insert(line.end(), leg.begin() + (line.empty() ? 0 : 1), leg.end());
        }
        // The corners between the squares gone, and then off the trunks again.
        line = spaced(line, kTrailStep);
        MapLine through;
        for (std::size_t i = 1; i + 1 < trail.points.size(); ++i) through.push_back({trail.points[i].x, trail.points[i].z});
        ease(line, through, 14);
        // Nobody walks straight, also where nothing is in the way; but on a hillside nobody sways up and down either.
        {
            const MapLine p = line;
            for (std::size_t i = 1; i + 1 < p.size(); ++i) {
                const MapPoint way = p[i + 1] - p[i - 1];
                const auto x = static_cast<float>(p[i].x), z = static_cast<float>(p[i].z);
                const float fall = 0.5f * std::hypot(land.withoutTrails(x + 1.f, z) - land.withoutTrails(x - 1.f, z), land.withoutTrails(x, z + 1.f) - land.withoutTrails(x, z - 1.f));
                const double aside = o.wander * (1.f - smooth(0.05f, 0.25f, fall)) * (1.3f * (wave(x, z, 7.f, 63u) - 0.5f) + 0.5f * (wave(x, z, 3.f, 64u) - 0.5f));
                if (!isBy(through, p[i])) line[i] = p[i] + MapPoint{-way.z, way.x} * (aside / std::max(way.length(), 1e-6));
            }
        }
        const double need = Ground::needOf(o);
        for (int round = 0; round < 6; ++round) {
            line = spaced(line, kTrailStep);
            for (std::size_t i = 1; i + 1 < line.size(); ++i) {
                MapPoint tree;
                const double d = trunks.nearest(line[i], tree);
                if (d >= need) continue;
                const MapPoint out = d > 1e-3 ? (line[i] - tree) * (1.0 / d) : MapPoint{1, 0};
                line[i] = line[i] + out * (1.05 * need - d);
            }
            ease(line, through, round < 5 ? 3 : 1);
        }
        widen(line, through, std::max(1.4, 0.5 * o.width + 0.8));
        return spaced(line, kTrailStep);
    }

}// namespace

void Corridors::Impl::layTrails(bool areRoadsNew) {

    trailSquares.clear();
    if (areRoadsNew) trodden = 0;
    MapLine others;
    for (std::size_t number = 0; number < trails.size(); ++number) {
        auto& line = trails[number].line;
        if (number >= trodden) line.follow(wayOf(*this, trails[number], others));
        for (const auto& st : line.stations) others.push_back({st.x, st.z});
    }
    trodden = trails.size();

    for (std::size_t number = 0; number < trails.size(); ++number) {
        Trail& trail = trails[number];
        auto& stations = trail.line.stations;
        const int n = static_cast<int>(stations.size());
        const float step = trail.line.step, length = trail.line.length;

        // It is lost where it ends on nothing.
        std::array<bool, 2> isLost{};
        for (const int end : {0, 1}) {
            const Station &p = end == 0 ? stations.front() : stations.back(), &q = end == 0 ? stations.back() : stations.front();
            isLost[end] = roadDistance(p.x, p.z) > 0.5f && std::hypot(p.x - q.x, p.z - q.z) > 0.5f;
            for (std::size_t other = 0; other < trails.size() && isLost[end]; ++other) {
                Foot f;
                const float reach = 0.5f * trails[other].options.width + 0.3f;
                if (other != number && footOn(trails[other].line, p.x, p.z, f, reach) && distance(f) < reach) isLost[end] = false;
            }
        }

        trail.half.resize(n);
        trail.share.resize(n);
        std::vector<float> level(n), lean(n);
        const auto seed = static_cast<float>(37 * number);
        ThreadPool::shared().parallelFor(0, n, [&](int i) {
            const Station& st = stations[i];
            const float s = static_cast<float>(i) * step;
            float share = 1.f;
            if (isLost[0]) share *= smooth(0.f, 3.f, s);
            if (isLost[1]) share *= smooth(0.f, 3.f, length - s);
            trail.share[i] = share;
            trail.half[i] = 0.5f * trail.options.width * (0.72f + 0.36f * wave(s, seed, 4.3f, 71u) + 0.2f * wave(s, seed, 1.3f, 72u)) * share;

            const auto ground = [&](float l) { return withoutTrails(st.x - st.tz * l, st.z + st.tx * l); };
            const float out = 0.5f * trail.options.width + 0.25f, left = ground(-out), right = ground(out);
            level[i] = 0.5f * ground(0.f) + 0.25f * (left + right);
            lean[i] = 0.5f * (right - left) / out;
        });
        // A foot does not follow every bump.
        for (auto* values : {&level, &lean}) {
            for (int round = 0; round < 6; ++round) {
                const auto was = *values;
                for (int i = 1; i + 1 < n; ++i) (*values)[i] = 0.5f * was[i] + 0.25f * (was[i - 1] + was[i + 1]);
            }
        }
        for (int i = 0; i < n; ++i) {
            const int a = std::max(i - 1, 0), b = std::min(i + 1, n - 1);
            Station& st = stations[i];
            st.h = level[i];
            st.grade = (level[b] - level[a]) / (static_cast<float>(b - a) * step);
            st.bank = std::clamp(lean[i], -kLean, kLean);
            st.reach = std::min(0.5f + 2.2f * std::abs(lean[i] - st.bank), kTrailMost);

            const float r = trail.half[i] + kTrailMost + step;
            for (int iz = trailSquareOf(st.z - r); iz <= trailSquareOf(st.z + r); ++iz) {
                for (int ix = trailSquareOf(st.x - r); ix <= trailSquareOf(st.x + r); ++ix) {
                    trailSquares[squareKey(ix, iz)].push_back({static_cast<int>(number), i});
                }
            }
        }
    }
}

Corridors::Impl::Worn Corridors::Impl::wornAt(float x, float z) const {

    Worn out;
    const auto found = trailSquares.find(squareKey(trailSquareOf(x), trailSquareOf(z)));
    if (found == trailSquares.end()) return out;

    // Each station has its say, the nearest by far the most: where two legs come close it goes evenly from one to the other.
    float sum = 0, level = 0, share = 0, reach = 0;
    for (const auto& ref : found->second) {
        const Trail& trail = trails[ref.trail];
        const Station& st = trail.line.stations[ref.station];
        const float dx = x - st.x, dz = z - st.z;
        const float a = dx * st.tx + dz * st.tz, l = dz * st.tx - dx * st.tz;
        const float ac = std::clamp(a, -0.5f * trail.line.step, 0.5f * trail.line.step), half = trail.half[ref.station];
        const float d2 = (a - ac) * (a - ac) + l * l, away = std::sqrt(d2) - half;
        if (away >= kTrailMost) continue;
        if (away < out.out) {
            out.out = away;
            out.clearing = trail.options.clearing;
        }
        const float near = (1.f - std::max(away, 0.f) / kTrailMost) / (d2 + 0.02f), weight = near * near, own = trail.share[ref.station];
        const float side = half + kTrailAround, down = kDeep * own * (1.f - smooth(-0.8f * half, 0.12f, away));
        sum += weight;
        share += weight * own;
        reach += weight * st.reach;
        level += weight * (st.h + st.grade * ac + st.bank * std::clamp(l, -side, side) - down);
    }
    if (sum <= 0.f) return out;
    out.share = share / sum;
    out.level = level / sum;
    out.reach = reach / sum;
    // A road's gravel lies over it, and a tunnel's concrete keeps the ground as it is.
    if (refs(x, z)) out.share *= smooth(0.f, 0.7f, roadDistance(x, z));
    if (dug) out.share *= smooth(2.f, 5.f, rimAway(x, z));
    return out;
}

namespace {

    // From what is worn bare out to the ground as it was.
    float wornDown(const auto& worn, float ground) { return mix(ground, worn.level, worn.share * (1.f - smooth(0.04f, worn.reach, worn.out))); }

}// namespace

float Corridors::Impl::trailSurface(float x, float z) const {

    const float ground = withoutTrails(x, z);
    const Worn worn = wornAt(x, z);
    return worn.out < kTrailMost ? wornDown(worn, ground) : ground;
}

float Corridors::Impl::heightAt(float x, float z, const PortalSide& side) const {

    const float ground = withoutTrails(x, z, side);
    if (trails.empty() || (side.road >= 0 && side.zone == Zone::Tunnel)) return ground;
    const Worn worn = wornAt(x, z);
    if (worn.out >= kTrailMost) return ground;
    return wornDown(worn, ground) - kTrailSink * worn.share * (1.f - smooth(-0.15f, 0.3f, worn.out));
}

int Corridors::addTrail(const std::vector<Vector3>& points, const TrailOptions& options) {

    Trail trail;
    trail.options = options;
    for (const auto& p : points) {
        if (!std::isfinite(p.x) || !std::isfinite(p.z)) throw std::invalid_argument("Corridors: a trail's points must be finite");
        if (trail.points.empty() || std::hypot(p.x - trail.points.back().x, p.z - trail.points.back().z) > 0.5f) trail.points.emplace_back(p.x, 0.f, p.z);
    }
    if (trail.points.size() < 2) throw std::invalid_argument("Corridors: a trail needs two points or more");
    for (const float v : {options.width, options.wander, options.maxGrade, options.clearing}) {
        if (!std::isfinite(v)) throw std::invalid_argument("Corridors: a trail's width, wander, grade and clearing must be finite");
    }
    trail.options.width = std::clamp(options.width, 0.3f, 2.5f);
    trail.options.clearing = std::max(options.clearing, 0.f);
    trail.line.options.width = trail.options.width;
    pimpl_->trails.push_back(std::move(trail));
    pimpl_->stale = true;
    return static_cast<int>(pimpl_->trails.size()) - 1;
}

std::vector<Vector3> Corridors::trail(int number) const {

    const auto& line = laid().trails.at(number).line;
    std::vector<Vector3> out;
    for (const auto& st : line.stations) out.emplace_back(st.x, laid().trailSurface(st.x, st.z), st.z);
    return out;
}
