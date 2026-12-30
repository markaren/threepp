// The streams: which way they run over the land, the beds they dig into it, and how roads and trails get over them.
//
// A stream keeps to the hollows and goes down a slope rather than along it. Its bed falls all the way: where the land rises
// it digs through. On gentle ground it winds, about eleven widths from one bend to the next of the same kind, and has a pool
// for every five or six widths of its length; where it is steep it goes straight and tumbles down between stones, with
// falls here and there, of all heights (Montgomery and Buffington, 1997).
//
// The roads are laid over the land as if there were no water, but for how high they have to be where they cross it. Then the
// stream digs its bed into what they made of the ground, in under a bridge and up to the wall round a culvert's mouth.

#include "CorridorWay.hpp"

#include "threepp/extras/curves/CatmullRomCurve3.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/River.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <limits>
#include <numeric>
#include <stdexcept>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    constexpr float kLeastFall = 0.004f;// metres down for each metre on
    constexpr float kSteepest = 0.9f;   // a fall over a cliff has cut itself back to this
    constexpr float kFarthest = 14.f;   // no bank goes on for longer
    constexpr float kFree = 0.5f;       // under a bridge, over the water when the stream is full
    constexpr float kLongest = 30.f;    // along a road, in or under it

    const char* const kAlong = "Corridors: a road runs along in a stream instead of over it";

    int streamSquareOf(float v) { return static_cast<int>(std::floor(v / kTrailSquare)); }

    // The bank's rim from the water, where the land is as low as it may be.
    float rimOf(const StreamOptions& o) { return o.bank / std::tan(o.bankAngle * math::DEG2RAD); }

    float at(const std::vector<float>& values, float step, float s) {
        const float f = std::clamp(s / step, 0.f, static_cast<float>(values.size() - 1));
        const auto i = std::min(static_cast<std::size_t>(f), values.size() - 2);
        return mix(values[i], values[i + 1], f - static_cast<float>(i));
    }

    // The nearest place on a line to a point, whose nearest station is known. footNear() is for the bends of roads: past the
    // middle of one as tight as a brook's it finds places further along.
    Foot footBy(const Road& line, int station, float x, float z) {
        Foot out;
        float best = std::numeric_limits<float>::max();
        const int last = static_cast<int>(line.stations.size()) - 1;
        for (const int i : {station - 1, station}) {
            if (i < 0 || i >= last) continue;
            const Station &a = line.stations[i], &b = line.stations[i + 1];
            const float ux = b.x - a.x, uz = b.z - a.z, length = std::max(std::hypot(ux, uz), 1e-4f), dx = x - a.x, dz = z - a.z;
            const float along = (dx * ux + dz * uz) / length, on = std::clamp(along, 0.f, length), l = (dz * ux - dx * uz) / length;
            const float d = std::hypot(l, along - on);
            if (d >= best) continue;
            best = d;
            out.past = i == 0 && along < 0.f ? -along : i == last - 1 && along > length ? along - length : 0.f;
            out.l = out.past > 0.f ? l : std::copysign(d, l);
            out.s = (static_cast<float>(i) + on / length) * line.step;
        }
        return out;
    }

    float deckOf(float length, bool isWalkway) { return isWalkway ? std::clamp(length / 24.f, 0.28f, 0.7f) : std::clamp(length / 20.f, 0.4f, 1.6f); }

    float radiusOf(const StreamOptions& o) { return 0.5f * std::clamp(0.6f + 0.6f * o.width, 0.8f, 1.6f); }
    // From the stones in a pipe up to the road's surface, at least.
    float overPipe(const StreamOptions& o, bool isWalkway) { return (1.f - kPipeStones) * 2.f * radiusOf(o) + kPipeWall + (isWalkway ? 0.35f : 0.5f); }

    // The land in squares, for water.
    class Slopes: public WayGrid {

    public:
        Slopes(const OldLand& land, const StreamOptions& options, const MapPoint& from, const MapPoint& to)
            : WayGrid(from, to, std::clamp(0.35 * (to - from).length(), 12.0, 90.0), 1.25), height_(count()), toll_(count()), steep_(count()) {

            ThreadPool::shared().parallelFor(0, nz_, [&](int j) {
                for (int i = 0; i < nx_; ++i) height_[at(i, j)] = land.at(static_cast<float>(place(i, j).x), static_cast<float>(place(i, j).z));
            });
            const int r = std::max(1, static_cast<int>(std::lround(8.0 / cell_)));
            ThreadPool::shared().parallelFor(0, nz_, [&](int j) {
                for (int i = 0; i < nx_; ++i) {
                    const auto h = [&](int a, int b) { return height_[at(std::clamp(a, 0, nx_ - 1), std::clamp(b, 0, nz_ - 1))]; };
                    float around = 0;
                    for (const auto& [a, b] : {std::pair{r, 0}, {-r, 0}, {0, r}, {0, -r}, {2 * r, 0}, {-2 * r, 0}, {0, 2 * r}, {0, -2 * r}}) around += 0.125f * h(i + a, j + b);
                    const auto x = static_cast<float>(place(i, j).x), z = static_cast<float>(place(i, j).z);
                    float toll = 1.f + 1.6f * std::clamp(0.5f + (h(i, j) - around) / 0.8f, 0.f, 2.f) + 0.5f * options.wander * wave(x, z, 9.f, 91u);
                    if (!land.covers(x, z)) toll += 80.f;
                    toll_[at(i, j)] = toll;
                    steep_[at(i, j)] = std::hypot(h(i + 1, j) - h(i - 1, j), h(i, j + 1) - h(i, j - 1)) / static_cast<float>(2.0 * cell_);
                }
            });
        }

        [[nodiscard]] MapLine way(const MapPoint& from, const MapPoint& to, int& heading) const {
            return easiest(from, to, heading, 5.f, [&](std::size_t a, std::size_t b, float run) {
                const float down = (height_[a] - height_[b]) / run, slope = 0.5f * (steep_[a] + steep_[b]);
                float out = 0.5f * (toll_[a] + toll_[b]) + 25.f * std::max(-down, 0.f);
                if (slope > 0.03f) out += 2.5f * smooth(0.03f, 0.12f, slope) * std::clamp(1.f - down / slope, 0.f, 2.f);
                return out;
            });
        }

    private:
        std::vector<float> height_, toll_, steep_;
    };

    MapLine wayOf(const OldLand& land, const StreamOptions& o, const std::vector<Vector3>& points, float seed) {

        MapLine line;
        if (o.wander <= 0.f) {
            CatmullRomCurve3 curve(points);
            const int samples = 24 * static_cast<int>(points.size());
            for (int i = 0; i <= samples; ++i) {
                Vector3 p;
                curve.getPoint(static_cast<float>(i) / static_cast<float>(samples), p);
                line.push_back({p.x, p.z});
            }
            line = spaced(line, kTrailStep);
            ease(line, {}, 6);
            return spaced(line, kStreamStep);
        }
        int heading = -1;
        for (std::size_t i = 1; i < points.size(); ++i) {
            const MapPoint a{points[i - 1].x, points[i - 1].z}, b{points[i].x, points[i].z};
            const MapLine leg = Slopes(land, o, a, b).way(a, b, heading);
            line.insert(line.end(), leg.begin() + (line.empty() ? 0 : 1), leg.end());
        }
        line = spaced(line, kTrailStep);
        MapLine through;
        for (std::size_t i = 1; i + 1 < points.size(); ++i) through.push_back({points[i].x, points[i].z});
        ease(line, through, 24);

        // It winds where nothing holds it: not on a slope, nor between the sides of a valley.
        const MapLine p = line;
        for (std::size_t i = 1; i + 1 < p.size(); ++i) {
            const MapPoint way = p[i + 1] - p[i - 1];
            const auto x = static_cast<float>(p[i].x), z = static_cast<float>(p[i].z), tx = static_cast<float>(way.x / way.length()), tz = static_cast<float>(way.z / way.length());
            const float fall = std::abs(land.at(x + 4.f * tx, z + 4.f * tz) - land.at(x - 4.f * tx, z - 4.f * tz)) / 8.f;
            const float side = std::max(std::abs(land.at(x - 4.f * tz, z + 4.f * tx) - land.at(x, z)), std::abs(land.at(x + 4.f * tz, z - 4.f * tx) - land.at(x, z))) / 4.f;
            const float free = (1.f - 0.8f * smooth(0.02f, 0.08f, fall)) * (1.f - 0.8f * smooth(0.06f, 0.25f, side));
            const float s = static_cast<float>(i) * static_cast<float>(kTrailStep), ends = smooth(0.f, 6.f, std::min(s, static_cast<float>(p.size() - 1 - i) * static_cast<float>(kTrailStep)));
            const double aside = o.wander * free * ends * o.width * (3.6f * (wave(s, seed, 5.5f * o.width, 92u) - 0.5f) + 0.8f * (wave(s, seed, 1.9f * o.width, 93u) - 0.5f));
            if (!isBy(through, p[i])) line[i] = p[i] + MapPoint{-tz, tx} * aside;
        }
        ease(line, through, 6);
        widen(line, through, std::max(2.0, 2.0 * o.width), kTrailStep);
        return spaced(line, kStreamStep);
    }

}// namespace

// ── the bed ─────────────────────────────────────────────────────────────────

float Stream::over(float s, float l) const {

    const float wide = at(half, line.step, s), u = std::clamp(l / wide, -1.f, 1.f);
    return s + wide * u * (at(slant, line.step, s) + u * at(arc, line.step, s));
}

float Stream::under(float s, float l) const {

    float out = s;
    for (int k = 0; k < 10; ++k) out += 0.8f * (s - over(out, l));
    return std::clamp(out, 0.f, line.length);
}

float Stream::topAt(float s, float l) const { return at(top, line.step, over(s, l)); }

void Corridors::Impl::layStreams() {

    culverts.clear();
    wallLines.clear();
    if (streams.empty()) return;
    for (std::size_t k = 0; k < streams.size(); ++k) {
        Stream& st = streams[k];
        const auto& o = st.options;
        if (st.line.stations.empty()) {
            auto points = st.points;
            if (o.into < 0 && land.at(points.front().x, points.front().z) < land.at(points.back().x, points.back().z)) std::reverse(points.begin(), points.end());
            st.mouth = o.mouth;
            if (o.into >= 0) {
                const Stream& other = streams[o.into];// which is laid by now
                const auto& all = other.line.stations;
                const auto far = [&](const Station& a) { return std::hypot(a.x - points.back().x, a.z - points.back().z); };
                const auto nearest = std::min_element(all.begin(), all.end(), [&](const Station& a, const Station& b) { return far(a) < far(b); });
                points.back().set(nearest->x, 0.f, nearest->z);
                st.mouth = other.top[nearest - all.begin()];
            }
            st.line.follow(wayOf(land, o, points, 57.f * static_cast<float>(k)));

            auto& stations = st.line.stations;
            const int n = static_cast<int>(stations.size());
            st.meets = n - 1;
            if (o.into >= 0) {
                const Stream& other = streams[o.into];
                const auto isInIt = [&](const Station& p) {
                    for (std::size_t j = 0; j < other.half.size(); ++j) {
                        const auto& q = other.line.stations[j];
                        if (std::hypot(p.x - q.x, p.z - q.z) < other.half[j] + 0.3f) return true;
                    }
                    return false;
                };
                while (st.meets > n / 2 && isInIt(stations[st.meets])) --st.meets;
            }
            const auto blur = [&](std::vector<float>& v, int r) {
                std::vector<double> sum(n + 1, 0.0);
                for (int i = 0; i < n; ++i) sum[i + 1] = sum[i] + v[i];
                for (int i = 0; i < n; ++i) {
                    const int near = std::min({r, i, n - 1 - i});// the ends stay as they are
                    v[i] = static_cast<float>((sum[i + near + 1] - sum[i - near]) / (2 * near + 1));
                }
            };
            std::vector<float> bend(n);
            for (int i = 0; i < n; ++i) bend[i] = stations[i].curvature;
            for (int round = 0; round < 2; ++round) blur(bend, static_cast<int>(0.5f * o.width / kStreamStep) + 1);
            for (int i = 0; i < n; ++i) stations[i].curvature = bend[i];

            st.half.resize(n);
            st.natural.resize(n);
            for (int i = 0; i < n; ++i) {
                const float s = static_cast<float>(i) * st.line.step;
                st.half[i] = 0.5f * o.width * (0.80f + 0.30f * wave(s, 3.f * static_cast<float>(k), 2.6f * o.width, 94u) + 0.14f * wave(s, 5.f * static_cast<float>(k), 0.8f * o.width, 95u));
                // So deep that the lower side has a bank too. In a lake its bed is the lake's.
                const auto& p = stations[i];
                float low = kNowhere;
                for (const float l : {-st.half[i] - 0.5f, 0.f, st.half[i] + 0.5f}) low = std::min(low, land.at(p.x - p.tz * l, p.z + p.tx * l));
                const float dug = low - o.bank - o.depth, still = st.mouth - o.depth;
                st.natural[i] = low < still ? low : std::max(dug, still);
            }
            for (int round = 0; round < 2; ++round) blur(st.natural, 6);
            if (o.into >= 0) {// level with it from its side on, and up from there ever steeper: it has cut itself down to it
                for (int i = 0; i < n; ++i) {
                    const float up = static_cast<float>(std::max(st.meets - i, 0)) * st.line.step;
                    st.natural[i] = std::min(st.natural[i], st.mouth - o.depth + (0.05f + 0.02f * up) * up);
                }
            }
            for (int i = n - 2; i >= 0; --i) st.natural[i] = std::min(st.natural[i], st.natural[i + 1] + kSteepest * st.line.step);
            for (int i = 1; i < n; ++i) st.natural[i] = std::min(st.natural[i], st.natural[i - 1] - kLeastFall * st.line.step);

            // By Manning's formula, over a bed that is rougher the steeper it is (after Jarrett, 1984).
            const float area = 2.f / 3.f * o.width * o.depth, wet = o.width + 8.f * o.depth * o.depth / (3.f * o.width), radius = area / wet;
            const float fall = std::clamp((st.natural.front() - st.natural.back()) / st.line.length, kLeastFall, 0.3f);
            st.rough = std::max(0.045f, 0.2f * std::pow(fall, 0.38f) * std::pow(radius, -0.16f));
            st.flow = o.flow > 0.f ? o.flow : area / st.rough * std::pow(radius, 2.f / 3.f) * std::sqrt(fall);
        }
        digBed(st, {});
    }
    indexStreams();
}

void Corridors::Impl::digBed(Stream& st, const std::vector<Lowered>& lowered) const {

    const auto& o = st.options;
    const float step = st.line.step;
    const int n = static_cast<int>(st.natural.size());
    auto base = st.natural;
    std::vector<float> even(n, 0.f);// 1 where it is to have no pools
    for (const auto& low : lowered) {
        for (int i = 0; i < n; ++i) {
            const float s = static_cast<float>(i) * step, past = std::max({low.from - s, s - low.to, 0.f});
            even[i] = std::max(even[i], 1.f - smooth(0.8f, 2.5f, past));
            if (past < 0.6f) base[i] = std::min(base[i], mix(low.level0, low.level1, std::clamp((s - low.from) / std::max(low.to - low.from, 0.01f), 0.f, 1.f)));
        }
    }
    if (o.into >= 0) {// nor bars, where it runs out into another
        for (int i = 0; i < n; ++i) even[i] = std::max(even[i], 1.f - smooth(0.8f, 2.5f, static_cast<float>(st.meets - i) * step));
    }
    for (int i = n - 2; i >= 0; --i) base[i] = std::min(base[i], base[i + 1] + kSteepest * step);
    for (int i = 1; i < n; ++i) base[i] = std::min(base[i], base[i - 1] - kLeastFall * step);

    // How steep it is about a station, over some widths of it.
    const auto gradeAt = [&](int i) {
        const int r = std::max(static_cast<int>(1.5f * o.width / step), 6), a = std::max(i - r, 0), b = std::min(i + r, n - 1);
        return (base[a] - base[b]) / (static_cast<float>(b - a) * step);
    };

    // Gentle, it has pools and riffles (Montgomery and Buffington, 1997). Steeper it falls from pool to pool, from 3 % on;
    // and from about 10 % it tumbles down between stones, with a fall or a pool now and then. No two of them are alike.
    st.bed = base;
    st.lips.clear();
    math::Rng rng(static_cast<std::uint64_t>(std::llround(std::abs(st.points[0].x) * 73.f + std::abs(st.points[0].z) * 41.f)));
    const float layer = rng.nextFloat(0.f, 900.f);
    for (int a = 0, falls = 0; a < n - 1;) {
        const float grade = gradeAt(std::min(a + static_cast<int>(1.5f * o.width / step), n - 1)), steep = smooth(0.02f, 0.045f, grade), wild = smooth(0.05f, 0.15f, grade);
        const bool isFall = rng.nextFloat() < mix(0.8f, 0.42f, wild) && falls < 3;
        falls = isFall ? falls + 1 : 0;
        const float own = isFall ? mix(2.7f, 1.5f, wild) * std::exp(0.5f * rng.nextGaussian()) : mix(2.2f, 1.6f, wild) * rng.nextFloat(0.5f, 2.f);
        const float highest = std::min(0.5f + 0.3f * o.width, 1.6f);
        const float fallen = std::min(std::clamp(own, 0.6f, 5.f) * o.width, isFall ? highest / std::max(grade, 0.01f) : 1e9f);
        const float length = std::max(mix(o.width * 5.5f * rng.nextFloat(0.72f, 1.3f), fallen, steep), 0.8f);
        const int b = std::min(a + std::max(static_cast<int>(length / step), 3), n - 1);
        const float drop = base[a] - base[b], run = static_cast<float>(b - a) * step;
        const float share = rng.nextFloat(0.5f, 0.9f), lip = std::min((0.12f + drop * rng.nextFloat(0.2f, 1.1f)) / run, 0.45f), deep = o.depth * rng.nextFloat(0.15f, 0.8f), out = rng.nextFloat(0.55f, 0.95f);
        if (isFall && steep > 0.5f && drop > 0.12f) st.lips.push_back(static_cast<float>(a) * step);
        for (int i = a; i < b; ++i) {
            const float t = static_cast<float>(i - a) / static_cast<float>(b - a), swell = std::sin(math::PI * t), at = static_cast<float>(i) * step;
            const float gentle = base[i] - 0.45f * o.depth * swell * swell + 0.12f * o.depth;
            float rough;
            if (isFall) {
                rough = base[a] - drop * (share * smooth(0.f, lip, t) + (1.f - share) * t) - deep * smooth(0.f, 1.5f * lip, t) * (1.f - smooth(0.4f * out, out, t));
            } else {// between stones, a hand higher here and lower there
                rough = base[i] + smooth(0.f, 0.2f, swell) * o.depth * (0.7f * (wave(at, layer, 1.1f, 101u) - 0.5f) + 0.5f * (wave(at, layer, 0.55f, 102u) - 0.5f));
            }
            st.bed[i] = mix(mix(gentle, std::min(rough, base[i] + 0.35f * o.depth), steep), base[i], even[i]);// or it would run over its banks
        }
        a = b;
    }
    // Seldom straight across it.
    st.slant.resize(n);
    st.arc.resize(n);
    for (int i = 0; i < n; ++i) {
        const float at = static_cast<float>(i) * step, much = mix(0.6f, 1.f, smooth(0.02f, 0.05f, gradeAt(i))) * (1.f - even[i]);
        st.slant[i] = much * 2.2f * (wave(at, layer, 3.f * o.width, 103u) - 0.5f);
        st.arc[i] = much * 1.4f * (wave(at, layer, 3.4f * o.width, 104u) - 0.5f);
    }

    // It runs over each bar and stands in the pool behind it.
    st.top.resize(n);
    float level = std::max(st.bed[n - 1] + 0.75f * o.depth, st.mouth);
    for (int i = n - 1; i >= 0; --i) st.top[i] = level = std::max(st.bed[i] + 0.75f * o.depth, level);
}

void Corridors::Impl::indexStreams() {

    streamSquares.clear();
    for (std::size_t k = 0; k < streams.size(); ++k) {
        Stream& st = streams[k];
        const int n = static_cast<int>(st.half.size());
        std::vector<float> reach(n);
        ThreadPool::shared().parallelFor(0, n, [&](int i) {
            const auto& p = st.line.stations[i];
            const float s = static_cast<float>(i) * st.line.step;
            float out = 1.f;
            for (const float side : {-1.f, 1.f}) {
                for (; out < kFarthest; out += 0.5f) {
                    const float l = side * (st.half[i] + out), x = p.x - p.tz * l, z = p.z + p.tx * l;
                    if (channelOf(static_cast<int>(k), s, l, x, z, false).height > land.at(x, z) + 0.5f) break;
                }
            }
            reach[i] = st.half[i] + out + 0.5f;
        });
        // Where one of them reaches, those nearer to there have to be known too.
        auto wide = reach;
        for (int i = 0; i < n; ++i) {
            const int beside = static_cast<int>(reach[i] / st.line.step);
            for (int j = std::max(i - beside, 0); j <= std::min(i + beside, n - 1); ++j) wide[j] = std::max(wide[j], reach[i]);
        }
        for (int i = 0; i < n; ++i) {
            const auto& p = st.line.stations[i];
            const float r = wide[i];
            for (int iz = streamSquareOf(p.z - r); iz <= streamSquareOf(p.z + r); ++iz) {
                for (int ix = streamSquareOf(p.x - r); ix <= streamSquareOf(p.x + r); ++ix) {
                    const float dx = std::max({static_cast<float>(ix) * kTrailSquare - p.x, p.x - static_cast<float>(ix + 1) * kTrailSquare, 0.f});
                    const float dz = std::max({static_cast<float>(iz) * kTrailSquare - p.z, p.z - static_cast<float>(iz + 1) * kTrailSquare, 0.f});
                    if (dx * dx + dz * dz <= r * r) streamSquares[squareKey(ix, iz)].push_back({static_cast<int>(k), i});
                }
            }
        }
    }
}

bool Corridors::Impl::streamFoot(float x, float z, int& stream, Foot& out) const {

    const auto found = streamSquares.find(squareKey(streamSquareOf(x), streamSquareOf(z)));
    if (found == streamSquares.end()) return false;
    float best = std::numeric_limits<float>::max();
    int station = 0;
    for (const auto& ref : found->second) {
        const auto& p = streams[ref.stream].line.stations[ref.station];
        if (const float d = (x - p.x) * (x - p.x) + (z - p.z) * (z - p.z); d < best) {
            best = d;
            stream = ref.stream;
            station = ref.station;
        }
    }
    out = footBy(streams[stream].line, station, x, z);
    return true;
}

Corridors::Impl::Channel Corridors::Impl::channelOf(int stream, float s, float l, float x, float z, bool isUneven) const {

    const Stream& st = streams[stream];
    const auto& o = st.options;
    const float step = st.line.step, half = at(st.half, step, s), by = st.over(s, l), bed = at(st.bed, step, by), top = at(st.top, step, by);
    const auto i = std::min(static_cast<std::size_t>(s / step), st.half.size() - 1);
    // Deepest towards the outside of a bend, where the bank is steep, and shallow inside it.
    const float bend = std::clamp(2.5f * half * st.line.stations[i].curvature, -0.45f, 0.45f);// above 0: to the right
    Channel out;
    out.stream = stream;
    out.s = s;
    out.top = top;
    out.out = std::abs(l) - half;
    if (out.out <= 0.f) {
        const float u = l / half, deepest = -bend, v = u < deepest ? (deepest - u) / (deepest + 1.f) : (u - deepest) / (1.f - deepest);
        out.height = mix(bed, top, v * v);
        if (isUneven) out.height += 0.3f * o.depth * ((wave(x, z, 0.7f, 96u) - 0.5f) + 0.6f * (wave(x, z, 0.3f, 97u) - 0.5f)) * (1.f - v * v);
    } else {
        const float outside = l > 0.f ? -bend : bend, uneven = 0.75f + 0.5f * wave(x, z, 2.1f, 98u);
        const float far = std::max(out.out - 1.5f, 0.f);// steeper there, to come out on a hillside too
        out.height = top + std::tan(o.bankAngle * math::DEG2RAD) * (1.f + 0.9f * outside) * uneven * out.out + 0.12f * far * far;
    }
    return out;
}

Corridors::Impl::Channel Corridors::Impl::channelAt(float x, float z, const PortalSide& side, bool isUneven) const {

    Channel out;
    const auto found = streamSquares.find(squareKey(streamSquareOf(x), streamSquareOf(z)));
    if (found == streamSquares.end()) return out;

    const auto consider = [&](const Channel& c) {
        if (c.height < out.height) out = c;
    };
    const auto leg = [&](int k, int station) {
        const Foot f = footBy(streams[k].line, station, x, z);
        for (std::size_t c = 0; c < culverts.size(); ++c) {
            if (culverts[c].stream != k) continue;
            const auto& ends = culverts[c].ends;
            const auto isBefore = [&](int e) {
                if (side.wall == static_cast<int>(2 * c) + e) return side.isBefore;
                return (x - ends[e].middle.x) * ends[e].out.x + (z - ends[e].middle.z) * ends[e].out.z > 0.f;
            };
            if (f.s > ends[0].at && f.s < ends[1].at) {// under the road, or beside the end of the pipe
                for (const int e : {0, 1}) {
                    if (!isBefore(e)) continue;
                    consider(channelOf(k, ends[e].at, std::copysign(std::hypot(x - ends[e].middle.x, z - ends[e].middle.z), f.l), x, z, isUneven));
                }
                return;
            }
            const int e = f.s <= ends[0].at ? 0 : 1;
            if (std::abs(f.s - ends[e].at) > 8.f) continue;
            const float u = (x - ends[e].middle.x) * ends[e].along.x + (z - ends[e].middle.z) * ends[e].along.z;
            if (u < -ends[e].left - 0.3f || u > ends[e].right + 0.3f) continue;
            if (!isBefore(e)) return;
        }
        consider(channelOf(k, f.s, f.past > 0.f ? std::copysign(std::hypot(f.l, f.past), f.l) : f.l, x, z, isUneven));
    };

    // Each stretch that comes near by the nearest of its stations.
    float best = std::numeric_limits<float>::max();
    StreamRef nearest{-1, 0}, last{-1, 0};
    for (const auto& ref : found->second) {
        if (nearest.stream >= 0 && (ref.stream != last.stream || ref.station > last.station + 1)) {
            leg(nearest.stream, nearest.station);
            best = std::numeric_limits<float>::max();
        }
        last = ref;
        const auto& p = streams[ref.stream].line.stations[ref.station];
        if (const float d = (x - p.x) * (x - p.x) + (z - p.z) * (z - p.z); d < best) {
            best = d;
            nearest = ref;
        }
    }
    if (nearest.stream >= 0) leg(nearest.stream, nearest.station);
    return out;
}

// ── a road over it ──────────────────────────────────────────────────────────

const Over* Road::bridgeAt(float s, float before) const {

    for (const auto& o : overs) {
        if (!o.isBridge) continue;
        const float past = on(o.s0 - before, s);
        if (past >= 0.f && past <= o.length + 2.f * before) return &o;
    }
    return nullptr;
}

namespace {

    // Two of a road's bridges that are nearly one are one.
    void join(Road& road) {
        auto& overs = road.overs;
        for (std::size_t i = 0; i + 1 < overs.size();) {
            Over &a = overs[i], &b = overs[i + 1];
            const float gap = road.on(a.s0 + a.length, b.s0);
            if (!a.isBridge || !b.isBridge || (gap > 4.f && !(road.closed && gap > 0.5f * road.length))) {
                ++i;
                continue;
            }
            a.length = std::max(a.length, road.on(a.s0, b.s0) + b.length);
            a.lowest = std::max(a.lowest, b.lowest);
            a.flood = std::max(a.flood, b.flood);
            a.deep = deckOf(a.length, road.isWalkway);
            overs.erase(overs.begin() + static_cast<std::ptrdiff_t>(i) + 1);
        }
    }

}// namespace

void Corridors::Impl::findOvers(int r) {

    Road& road = roads[r];
    road.overs.clear();
    if (streams.empty()) return;
    const int n = static_cast<int>(road.stations.size());
    const float half = road.deckHalf();

    int before = -1;
    Foot last;
    for (int i = 0; i < n + (road.closed ? 1 : 0); ++i) {
        const auto& p = road.stations[i % n];
        int k = -1;
        Foot f;
        if (!streamFoot(p.x, p.z, k, f) || f.past > 0.f) k = -1;
        const int was = std::exchange(before, k);
        const Foot from = std::exchange(last, f);
        const float apart = std::abs(f.l) + std::abs(from.l);
        if (k < 0 || k != was || (f.l > 0.f) == (from.l > 0.f) || apart > 1.6f * road.step || std::abs(f.s - from.s) > 6.f) continue;
        const float t = std::abs(from.l) / std::max(apart, 1e-4f), s = road.wrap((static_cast<float>(i) - 1.f + t) * road.step);
        if (road.boreAsked(s) || (!road.hidden.empty() && road.hidden[i % n])) continue;

        const Stream& st = streams[k];
        const auto& o = st.options;
        Over over;
        over.stream = k;
        over.s = s;
        over.at = mix(from.s, f.s, t);
        over.isBridge = o.width > kWidestPiped;
        const float bed = at(st.natural, st.line.step, over.at);
        if (!over.isBridge) {
            over.lowest = bed + overPipe(o, road.isWalkway);
            road.overs.push_back(over);
            continue;
        }

        // As far to each side as it takes until the whole width of the road is clear of the banks, and what holds it up beside
        // that: a stream that bends along the road behind the bridge would leave no room for a slope there.
        constexpr float kRoomBeside = 1.5f;
        const float middle = bed + o.depth + o.bank;
        over.flood = middle;
        const float wide = half + kRoomBeside;
        const int across = std::max(2, static_cast<int>(std::ceil(2.f * wide)));
        const auto isClear = [&](float place) {
            const Frame at0 = road.frame(place);
            bool isOff = true;
            for (int c = 0; c <= across; ++c) {
                const float l = wide * (2.f * static_cast<float>(c) / static_cast<float>(across) - 1.f);
                int other;
                Foot g;
                if (!streamFoot(at0.x - at0.tz * l, at0.z + at0.tx * l, other, g)) continue;
                const auto& by = streams[other];
                const float out = std::hypot(g.l, g.past) - at(by.half, by.line.step, g.s);
                if (out < 0.f && std::abs(l) <= half) over.flood = std::max(over.flood, std::min(at(by.natural, by.line.step, g.s) + by.options.depth + by.options.bank, middle + 0.6f));
                isOff &= out > rimOf(by.options) + 0.6f;
            }
            return isOff;
        };
        std::array<float, 2> to{};
        for (const int side : {0, 1}) {
            float out = 0;
            for (int clear = 0; clear < 3; out += 0.5f) {
                if (out > kLongest) throw std::invalid_argument(kAlong);
                clear = isClear(s + (side == 0 ? -out : out)) ? clear + 1 : 0;
            }
            to[side] = out - 1.5f;
        }
        if (!road.closed) {
            to[0] = std::min(to[0], s);
            to[1] = std::min(to[1], road.length - s);
        }
        over.s0 = road.wrap(s - to[0]);
        over.length = to[0] + to[1];
        over.deep = deckOf(over.length, road.isWalkway);
        over.lowest = over.flood + kFree + over.deep;
        road.overs.push_back(over);
    }
    join(road);
}

void Corridors::Impl::setBridges(int r) {

    Road& road = roads[r];
    if (road.overs.empty()) return;
    for (auto& o : road.overs) {
        if (!o.isBridge) continue;
        // High above the stream its abutments stand back, at the top of a slope.
        std::array<float, 2> back{};
        for (const int end : {0, 1}) {
            const float s = o.s0 + static_cast<float>(end) * o.length;
            back[end] = std::clamp(1.4f * (road.frame(s).h - o.deep - kFree - o.flood), 0.f, 8.f);
            // Nor may the slope beside the road come out in the water, where the stream turns along it.
            const Stream& st = streams[o.stream];
            const auto hasRoom = [&](float place) {
                const Frame p = road.frame(place);
                const float edge = road.deckHalf() + margin;// so far out the ground is level
                for (const float l : {-edge, edge}) {
                    int k;
                    Foot f;
                    if (!streamFoot(p.x - p.tz * l, p.z + p.tx * l, k, f) || k != o.stream) continue;
                    const float water = at(st.natural, st.line.step, f.s) + st.options.depth;
                    if (std::hypot(f.l, f.past) - at(st.half, st.line.step, f.s) < 1.1f * (p.h - water)) return false;
                }
                return true;
            };
            while (back[end] < 8.f && !hasRoom(s + (end == 0 ? -back[end] : back[end]))) back[end] += 0.25f;
            if (!road.closed) back[end] = std::min(back[end], std::max(end == 0 ? s - 2.f : road.length - 2.f - s, 0.f));
        }
        o.s0 = road.wrap(o.s0 - back[0]);
        o.length += back[0] + back[1];
        o.deep = deckOf(o.length, road.isWalkway);
    }
    join(road);
    for (std::size_t i = 0; i < road.stations.size(); ++i) {
        const float s = static_cast<float>(i) * road.step;
        road.stations[i].bridge = road.bridgeAt(s, kBesideAbutment) ? 2 : road.bridgeAt(s, kBesideAbutment + 1.5f * road.step) ? 1 : 0;
        isBridged |= road.stations[i].bridge != 0;
    }
}

int Corridors::Impl::byBridges(float x, float z, const std::vector<Ref>& around, std::array<ByBridge, 4>& out) const {

    int n = 0;
    for (const auto& ref : around) {
        const Road& road = roads[ref.road];
        const auto& st = road.stations[ref.station];
        if (ref.corner >= 0 || st.bridge == 0) continue;
        int k = 0;
        while (k < n && out[k].road != ref.road) ++k;
        if (k == static_cast<int>(out.size())) continue;
        if (k == n) {
            out[k] = {};
            out[k].road = ref.road;
            ++n;
        }
        if (const float d = (x - st.x) * (x - st.x) + (z - st.z) * (z - st.z); d < out[k].nearest) {
            out[k].nearest = d;
            out[k].station = ref.station;
        }
    }
    for (int k = 0; k < n; ++k) {
        ByBridge& b = out[k];
        const Road& road = roads[b.road];
        const Foot f = footNear(road, b.station, x, z);
        const float beside = std::abs(f.l) - road.deckHalf();
        const Over* o = f.past > 0.f || beside > 4.f ? nullptr : road.bridgeAt(f.s, kBesideAbutment);
        if (!o) continue;
        b.over = o;
        b.most = road.own(road.frame(f.s), f.l) - o->deep - kUnderBridge + 2.f * std::max(beside, 0.f);
    }
    return n;
}

void Corridors::Impl::checkOvers() const {

    for (const auto& road : roads) {
        const auto isOnBridge = [&](float s) { return road.bridgeAt(road.wrap(s), 1.f) != nullptr; };
        const bool isMet = std::any_of(road.mouths.begin(), road.mouths.end(), [&](const Mouth& m) { return isOnBridge(m.s); }) ||
                           std::any_of(road.openings.begin(), road.openings.end(), [&](const Opening& o) { return isOnBridge(o.s0) || isOnBridge(0.5f * (o.s0 + o.s1)) || isOnBridge(o.s1); });
        if (isMet) throw std::invalid_argument("Corridors: a road meets another one on a bridge, or right before it");
    }
}

void Corridors::Impl::takeUnder() {

    if (streams.empty()) return;
    std::vector<std::vector<Lowered>> lowered(streams.size());
    for (int r = 0; r < static_cast<int>(roads.size()); ++r) {
        const Road& road = roads[r];
        for (const auto& o : road.overs) {
            const Stream& st = streams[o.stream];
            const auto& so = st.options;
            const Frame f = road.frame(o.s);
            if (o.isBridge) {
                const float most = f.h - o.deep - kFree - so.bank - so.depth, w = road.half() + 2.f;
                if (at(st.natural, st.line.step, o.at - w) > most) lowered[o.stream].push_back({o.at - w, o.at + w, most, most});
                continue;
            }
            Culvert c;
            c.stream = o.stream;
            c.road = r;
            c.s = o.s;
            c.radius = radiusOf(so);
            const auto& at0 = road.stations[std::min(static_cast<std::size_t>(std::lround(o.s / road.step)), road.stations.size() - 1)];
            const float stones = std::min(at(st.natural, st.line.step, o.at), f.h - overPipe(so, road.isWalkway));
            const float head = stones + (1.f - kPipeStones) * 2.f * c.radius + kPipeWall + 0.1f;
            for (const int e : {0, 1}) {
                // The wall stands where the road's bank has come down to the top of the pipe.
                const auto lateral = [&](float s) {
                    const Frame p = st.line.frame(s);
                    Foot g;
                    footOn(road, p.x, p.z, g);
                    return g.l;
                };
                const float way = e == 0 ? -1.f : 1.f, side = lateral(std::clamp(o.at + 1.5f * way, 0.f, st.line.length)) > 0.f ? 1.f : -1.f;
                float wall = at0.bed + 0.6f;
                while (wall < at0.bed + 12.f && (side > 0.f ? at0.right : at0.left) - at0.fill * climb(wall - at0.bed, margin) > head) wall += 0.1f;
                float s = o.at;
                while (s > 0.f && s < st.line.length && side * lateral(s) < wall) {
                    s += 0.1f * way;
                    if (std::abs(s - o.at) > kLongest) throw std::invalid_argument(kAlong);
                }
                auto& end = c.ends[e];
                end.at = std::clamp(s, 0.f, st.line.length);
                const Frame p = st.line.frame(end.at);
                Foot g;
                footOn(road, p.x, p.z, g);
                const Frame across = road.frame(g.s);
                end.middle.set(p.x, 0, p.z);
                end.out.set(-across.tz * side, 0, across.tx * side);
                end.along.set(-end.out.z, 0, end.out.x);
            }
            c.ends[0].middle.y = c.ends[1].middle.y = f.h - overPipe(so, road.isWalkway);// no higher
            culverts.push_back(c);
        }
    }
    std::sort(culverts.begin(), culverts.end(), [](const Culvert& a, const Culvert& b) { return a.stream != b.stream ? a.stream < b.stream : a.ends[0].at < b.ends[0].at; });
    for (std::size_t i = 0; i + 1 < culverts.size();) {// one pipe under a road and the walkway beside it
        Culvert &a = culverts[i], &b = culverts[i + 1];
        if (a.stream != b.stream || b.ends[0].at > a.ends[1].at + 2.f) {
            ++i;
            continue;
        }
        const float most = std::min(a.ends[0].middle.y, b.ends[0].middle.y);
        if (b.ends[1].at > a.ends[1].at) a.ends[1] = b.ends[1];
        a.ends[0].middle.y = a.ends[1].middle.y = most;
        culverts.erase(culverts.begin() + static_cast<std::ptrdiff_t>(i) + 1);
    }
    for (auto& c : culverts) {
        const Stream& st = streams[c.stream];
        auto &in = c.ends[0], &out = c.ends[1];
        const float length = out.at - in.at;
        in.middle.y = std::min(in.middle.y, at(st.natural, st.line.step, in.at));
        out.middle.y = std::min(at(st.natural, st.line.step, out.at), in.middle.y - 0.01f * length);
        lowered[c.stream].push_back({in.at, out.at, in.middle.y, out.middle.y});
    }
    bool isLower = false;
    for (std::size_t k = 0; k < streams.size(); ++k) {
        if (lowered[k].empty()) continue;
        digBed(streams[k], lowered[k]);
        isLower = true;
    }
    if (isLower) indexStreams();

    // The walls, as wide and high as the step in the ground that they hide.
    for (std::size_t c = 0; c < culverts.size(); ++c) {
        for (const int e : {0, 1}) {
            auto& end = culverts[c].ends[e];
            const Stream& st = streams[culverts[c].stream];
            end.middle.y = at(st.bed, st.line.step, end.at);
            end.low = end.middle.y - 0.5f;
            end.high = end.middle.y + (1.f - kPipeStones) * 2.f * culverts[c].radius + kPipeWall + 0.1f;
            std::array<float, 2> wide{};
            for (const int way : {0, 1}) {
                float u = 0;
                for (; u < 5.5f; u += 0.1f) {
                    const float x = end.middle.x + end.along.x * (way == 0 ? -u : u), z = end.middle.z + end.along.z * (way == 0 ? -u : u);
                    const auto ground = [&](bool isBefore) { return withoutTrails(x, z, {-1, Zone::Open, static_cast<int>(2 * c) + e, isBefore}); };
                    const float behind = ground(false), before = ground(true);
                    end.high = std::max(end.high, behind + 0.08f);
                    end.low = std::min(end.low, before - 0.3f);
                    if (u > culverts[c].radius + 0.25f && behind - before < 0.06f) break;
                }
                wide[way] = u + 0.25f;
            }
            end.left = wide[0];
            end.right = wide[1];
        }
    }
    for (const auto& c : culverts) {
        for (const auto& end : c.ends) {
            wallLines.push_back({MapPoint{end.middle.x - end.along.x * end.left, end.middle.z - end.along.z * end.left},
                                 MapPoint{end.middle.x + end.along.x * end.right, end.middle.z + end.along.z * end.right}});
        }
    }
    for (const auto& road : roads) {
        for (const auto& o : road.overs) {
            if (!o.isBridge) continue;
            for (const float s : {o.s0 - kBesideAbutment, o.s0 + o.length + kBesideAbutment}) {
                const Frame f = road.frame(road.wrap(s));
                const float wide = road.deckHalf() + 1.f;
                wallLines.push_back({MapPoint{f.x + f.tz * wide, f.z - f.tx * wide}, MapPoint{f.x - f.tz * wide, f.z + f.tx * wide}});
            }
        }
    }
    checkOvers();
}

PortalSide Corridors::Impl::wallSide(float x, float z) const {

    for (std::size_t c = 0; c < culverts.size(); ++c) {
        for (const int e : {0, 1}) {
            const auto& end = culverts[c].ends[e];
            const float dx = x - end.middle.x, dz = z - end.middle.z, off = dx * end.out.x + dz * end.out.z, u = dx * end.along.x + dz * end.along.z;
            if (std::abs(off) < 1.5f && u > -end.left - 0.2f && u < end.right + 0.2f) return {-1, Zone::Open, static_cast<int>(2 * c) + e, off > 0.f};
        }
    }
    return {};
}

float Corridors::Impl::wallAway(float x, float z) const {

    float best = kNowhere;
    for (const auto& [a, b] : wallLines) {
        const auto ax = static_cast<float>(a.x), az = static_cast<float>(a.z), ux = static_cast<float>(b.x) - ax, uz = static_cast<float>(b.z) - az;
        const float t = std::clamp(((x - ax) * ux + (z - az) * uz) / std::max(ux * ux + uz * uz, 1e-6f), 0.f, 1.f);
        best = std::min(best, std::hypot(x - ax - ux * t, z - az - uz * t));
    }
    return best;
}

const Over* Corridors::Impl::bridgeOver(float x, float z, float& level) const {

    const auto* around = isBridged ? refs(x, z) : nullptr;
    if (!around) return nullptr;
    std::array<ByBridge, 4> by;
    const int n = byBridges(x, z, *around, by);
    for (int k = 0; k < n; ++k) {
        const Road& road = roads[by[k].road];
        const Foot f = footNear(road, by[k].station, x, z);
        if (!by[k].over || std::abs(f.l) > road.deckHalf()) continue;
        level = road.own(road.frame(f.s), f.l);
        return by[k].over;
    }
    return nullptr;
}

float Corridors::Impl::footing(float x, float z) const {

    float level;
    return bridgeOver(x, z, level) ? level : heightAt(x, z);
}

// ── the water ───────────────────────────────────────────────────────────────

float Corridors::Impl::waterBed(int stream, float x, float z) const {

    constexpr float kWall = 1e4f;
    for (const auto& c : culverts) {
        if (c.stream != stream) continue;
        const auto isBehind = [&](const Culvert::End& e) { return (x - e.middle.x) * e.out.x + (z - e.middle.z) * e.out.z <= 0.f; };
        if (!isBehind(c.ends[0]) || !isBehind(c.ends[1])) continue;
        const Vector3 &a = c.ends[0].middle, &b = c.ends[1].middle;
        const float ux = b.x - a.x, uz = b.z - a.z, length = std::max(std::hypot(ux, uz), 0.1f);
        const float off = ((x - a.x) * uz - (z - a.z) * ux) / length, t = std::clamp(((x - a.x) * ux + (z - a.z) * uz) / (length * length), 0.f, 1.f);
        if (std::abs(off) > c.radius + 6.f) continue;
        if (std::abs(off) > 0.97f * c.radius) return kWall;
        const float stones = mix(a.y, b.y, t);
        return std::max(stones, stones + (1.f - 2.f * kPipeStones) * c.radius - std::sqrt(c.radius * c.radius - off * off));
    }
    const Channel c = channelAt(x, z);
    if (c.stream != stream || c.out > rimOf(streams[stream].options) + 1.f) return kWall;
    return withoutTrails(x, z, {}, Streambed::Bare);
}

std::shared_ptr<River> Corridors::river(int number, const std::vector<Object3D*>& obstacles, const std::shared_ptr<Material>& material) const {

    const Impl& all = laid();
    const Stream& st = all.streams.at(number);
    const auto& stations = st.line.stations;
    const auto& o = st.options;

    River::Site site;
    const float around = 0.6f * o.width + rimOf(o) + 2.5f;
    Vector2 low(kNowhere, kNowhere), high(-kNowhere, -kNowhere);
    for (const auto& p : stations) {
        low.set(std::min(low.x, p.x - around), std::min(low.y, p.z - around));
        high.set(std::max(high.x, p.x + around), std::max(high.y, p.z + around));
    }
    site.x0 = low.x, site.z0 = low.y;
    site.width = high.x - low.x, site.length = high.y - low.y;
    constexpr float kMostCells = 3e6f;
    site.cellSize = std::max(std::clamp(o.width / 14.f, 0.08f, 0.3f), std::sqrt(site.width * site.length / kMostCells));

    site.bed = [&](float x, float z) { return all.waterBed(number, x, z); };
    site.ground = [&](float x, float z) { return all.heightAt(x, z); };
    site.level = [&](float x, float z) {
        int k = -1;
        Foot f;
        if (!all.streamFoot(x, z, k, f) || k != number) return -1e9f;
        return std::hypot(f.l, f.past) < at(st.half, st.line.step, f.s) + 0.2f ? st.topAt(f.s, f.l) : -1e9f;
    };
    const auto &first = stations[std::min(stations.size() - 1, static_cast<std::size_t>(0.5f * o.width / st.line.step))], &last = stations[st.meets];
    const float in = std::max(0.4f * o.width, 2.f * site.cellSize), out = 0.6f * o.width + 0.4f;
    site.inflows = {{first.x - in, first.z - in, first.x + in, first.z + in, st.flow}};
    site.outflows = {{last.x - out, last.z - out, last.x + out, last.z + out, st.top[st.meets]}};
    site.freeboard = 0.8f * o.bank;
    site.roughness = [&](float, float) { return st.rough; };

    const auto stones = all.stonesInWater(number);
    if (stones) site.obstacles.push_back(stones.get());
    site.obstacles.insert(site.obstacles.end(), obstacles.begin(), obstacles.end());

    auto water = River::create(site, material);
    water->name = "stream " + std::to_string(number);
    water->settle(20.f);
    return water;
}

int Corridors::addStream(const std::vector<Vector3>& points, const StreamOptions& options) {

    Stream st;
    st.options = options;
    for (const auto& p : points) {
        if (!std::isfinite(p.x) || !std::isfinite(p.z)) throw std::invalid_argument("Corridors: a stream's points must be finite");
        if (st.points.empty() || std::hypot(p.x - st.points.back().x, p.z - st.points.back().z) > 0.5f) st.points.emplace_back(p.x, 0.f, p.z);
    }
    if (st.points.size() < 2) throw std::invalid_argument("Corridors: a stream needs two points or more");
    for (const float v : {options.width, options.depth, options.bank, options.bankAngle, options.wander, options.flow, options.stones, options.clearing}) {
        if (!std::isfinite(v)) throw std::invalid_argument("Corridors: a stream's measures must be finite");
    }
    st.options.width = std::clamp(options.width, 0.4f, 12.f);
    st.options.depth = std::clamp(options.depth, 0.05f, 0.5f * st.options.width);
    st.options.bank = std::clamp(options.bank, 0.15f, 5.f);
    st.options.bankAngle = std::clamp(options.bankAngle, 10.f, 60.f);
    st.options.clearing = std::max(options.clearing, 0.f);
    if (options.into < -1 || options.into >= static_cast<int>(pimpl_->streams.size())) throw std::invalid_argument("Corridors: a stream can only run out into an earlier one");
    pimpl_->streams.push_back(std::move(st));
    layAgain();// the roads have to get over it
    return static_cast<int>(pimpl_->streams.size()) - 1;
}

std::vector<Vector3> Corridors::stream(int number) const {

    const Stream& st = laid().streams.at(number);
    std::vector<Vector3> out;
    for (std::size_t i = 0; i < st.top.size(); ++i) out.emplace_back(st.line.stations[i].x, st.top[i], st.line.stations[i].z);
    for (const auto& c : laid().culverts) {// a pipe is straight
        if (c.stream != number) continue;
        const auto &a = c.ends[0], &b = c.ends[1];
        for (std::size_t i = 0; i < out.size(); ++i) {
            const float s = static_cast<float>(i) * st.line.step, t = (s - a.at) / std::max(b.at - a.at, 0.1f);
            if (t > 0.f && t < 1.f) out[i].set(mix(a.middle.x, b.middle.x, t), out[i].y, mix(a.middle.z, b.middle.z, t));
        }
    }
    return out;
}

std::vector<StreamCrossing> Corridors::streamCrossings() const {

    const Impl& all = laid();
    std::vector<StreamCrossing> out;
    for (int r = 0; r < static_cast<int>(all.roads.size()); ++r) {
        const Road& road = all.roads[r];
        for (const auto& o : road.overs) {
            const Stream& st = all.streams[o.stream];
            float s = o.s;
            for (const auto& c : all.culverts) {// a pipe is straight, and the stream was not
                if (o.isBridge || c.stream != o.stream || o.at < c.ends[0].at || o.at > c.ends[1].at) continue;
                float least = kNowhere;
                for (int k = 0; k <= 40; ++k) {
                    const Vector3 p = c.ends[0].middle + (c.ends[1].middle - c.ends[0].middle) * (static_cast<float>(k) / 40.f);
                    Foot g;
                    if (!all.foot(r, p.x, p.z, g) || std::abs(g.l) >= least) continue;
                    least = std::abs(g.l);
                    s = g.s;
                }
            }
            const Frame f = road.frame(s);
            StreamCrossing one;
            one.passage = o.isBridge ? Passage::Bridge : Passage::Culvert;
            one.stream = o.stream;
            one.way = all.ownerOf(r, f.x, f.z);
            one.position.set(f.x, all.surface(r, {s, 0, 0}, f.x, f.z), f.z);
            const float water = at(st.top, st.line.step, o.at), radius = radiusOf(st.options);
            one.span = o.isBridge ? o.length : 2.f * radius;
            one.clearance = o.isBridge ? f.h - o.deep - water : at(st.bed, st.line.step, o.at) + (1.f - kPipeStones) * 2.f * radius - water;
            out.push_back(one);
        }
    }
    for (int t = 0; t < static_cast<int>(all.trails.size()); ++t) {
        for (const auto& logs : all.trails[t].logs) {
            StreamCrossing one;
            one.stream = logs.stream;
            one.way = t;
            one.isTrail = true;
            one.position = (logs.from + logs.to) * 0.5f;
            one.span = logs.from.distanceTo(logs.to);
            one.passage = one.span > kLongestLogs ? Passage::Bridge : Passage::Logs;
            const Impl::Channel c = all.channelAt(one.position.x, one.position.z);
            one.clearance = one.position.y - 0.12f - c.top;
            out.push_back(one);
        }
    }
    return out;
}
