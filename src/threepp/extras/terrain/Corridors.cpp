#include "CorridorsImpl.hpp"

#include "threepp/extras/core/NoiseUtils.hpp"
#include "threepp/extras/curves/CatmullRomCurve3.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <array>
#include <stdexcept>
#include <unordered_set>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    constexpr float kFar = 1e6f;

    constexpr float kSlopeEnd = 12.f;// further out a station has no more say


    // The lesser and the greater of two heights, rounded where they pass each other within `k`.
    float softMin(float a, float b, float k) {
        if (k <= 0.f) return std::min(a, b);
        const float h = std::max(k - std::abs(a - b), 0.f) / k;
        return std::min(a, b) - h * h * k * 0.25f;
    }
    float softMax(float a, float b, float k) { return -softMin(-a, -b, k); }

    // ── the line on the map ─────────────────────────────────────────────────

    using P2 = MapPoint;
    using Line = MapLine;

    // A smooth line through the points, at i + t of them.
    P2 along(const Line& p, bool closed, int i, double t) {
        const int n = static_cast<int>(p.size());
        const auto at = [&](int k) {
            if (closed) return p[((k % n) + n) % n];
            if (k < 0) return p[0] * 2.0 - p[1];
            if (k >= n) return p[n - 1] * 2.0 - p[n - 2];
            return p[k];
        };
        const P2 a = at(i - 1), b = at(i), c = at(i + 1), d = at(i + 2);
        const double t2 = t * t, t3 = t2 * t;
        return (b * 2.0 + (c - a) * t + (a * 2.0 - b * 5.0 + c * 4.0 - d) * t2 + (b * 3.0 - a - c * 3.0 + d) * t3) * 0.5;
    }

    // The same line in points about `step` apart, evenly. A closed one does not repeat its first point.
    Line resample(const Line& p, bool closed, double step) {
        constexpr int kSub = 8;
        const int spans = static_cast<int>(p.size()) - (closed ? 0 : 1);
        std::vector<double> run{0.0};
        P2 last = p[0];
        for (int i = 0; i < spans; ++i) {
            for (int k = 1; k <= kSub; ++k) {
                const P2 q = along(p, closed, i, static_cast<double>(k) / kSub);
                run.push_back(run.back() + (q - last).length());
                last = q;
            }
        }
        const double total = run.back();
        const int n = std::max(closed ? 8 : 4, static_cast<int>(std::lround(total / step)));
        Line out;
        out.reserve(n + 1);
        std::size_t j = 1;
        for (int k = 0; k < n + (closed ? 0 : 1); ++k) {
            const double want = total * k / n;
            while (j + 1 < run.size() && run[j] < want) ++j;
            const double span = run[j] - run[j - 1];
            const double f = (static_cast<double>(j - 1) + (span > 1e-12 ? (want - run[j - 1]) / span : 0.0)) / kSub;
            const int i = std::min(static_cast<int>(f), spans - 1);
            out.push_back(along(p, closed, i, f - i));
        }
        return out;
    }

    // Bends sharper than `radius` pulled in until they are not. A point moves only while the line turns too
    // sharply at it, towards the inside of the bend, so what is gentle enough stays where it was drawn. False
    // when there was nothing to do.
    bool easeBends(Line& p, bool closed, double radius) {
        const int n = static_cast<int>(p.size());
        double step = 0;
        for (int i = 1; i < n; ++i) step += (p[i] - p[i - 1]).length();
        step /= n - 1;
        const double most = step * step / radius;
        const int first = closed ? 0 : 1, last = closed ? n : n - 1;
        const int rounds = static_cast<int>(std::min(60.0 * std::pow(3.2 * radius / step, 2.0), 1e6));
        Line move(n);
        for (int round = 0; round < rounds; ++round) {
            double worst = 0;
            for (int i = first; i < last; ++i) {
                const P2 d = p[(i + n - 1) % n] + p[(i + 1) % n] - p[i] * 2.0;
                const double len = d.length();
                worst = std::max(worst, len);
                move[i] = len > most ? d * (0.25 * (1.0 - most / len)) : P2{};
            }
            if (worst < most * 1.005) return round > 0;
            for (int i = first; i < last; ++i) p[i] = p[i] + move[i];
        }
        return true;
    }

    // ── the level along it ──────────────────────────────────────────────────

    // A symmetric matrix with a few diagonals, factored as L D Lt.
    class Banded {

    public:
        Banded(int n, int half): n_(n), half_(half), m_(static_cast<std::size_t>(n) * (half + 1)) {}

        void clear() { std::fill(m_.begin(), m_.end(), 0.0); }

        double& at(int i, int j) {
            if (i < j) std::swap(i, j);
            return m_[static_cast<std::size_t>(i) * (half_ + 1) + (i - j)];
        }

        void factor() {
            for (int i = 0; i < n_; ++i) {
                for (int j = std::max(0, i - half_); j < i; ++j) {
                    double v = at(i, j);
                    for (int k = std::max(0, i - half_); k < j; ++k) {
                        if (j - k <= half_) v -= at(i, k) * at(j, k) * at(k, k);
                    }
                    at(i, j) = v / at(j, j);
                }
                double d = at(i, i);
                for (int k = std::max(0, i - half_); k < i; ++k) d -= at(i, k) * at(i, k) * at(k, k);
                at(i, i) = d;
            }
        }

        void solve(std::vector<double>& b) {
            for (int i = 0; i < n_; ++i) {
                for (int k = std::max(0, i - half_); k < i; ++k) b[i] -= at(i, k) * b[k];
            }
            for (int i = 0; i < n_; ++i) b[i] /= at(i, i);
            for (int i = n_ - 1; i >= 0; --i) {
                for (int k = i + 1; k <= std::min(n_ - 1, i + half_); ++k) b[i] -= at(k, i) * b[k];
            }
        }

    private:
        int n_, half_;
        std::vector<double> m_;
    };

    // Heights `step` apart that follow `want` as closely as the bounds on grade and curvature let them, each point
    // with its weight. Least squares under linear bounds, by the alternating direction method of multipliers. The
    // heights are the control points of a cubic B-spline, which keeps to whatever bounds they keep to. The grade is
    // that from a point to the next, the radius that of the crest or dip at a point.
    std::vector<double> followGround(const std::vector<double>& want, const std::vector<double>& weight, double step,
                                     bool closed, const std::vector<double>& maxGrade, const std::vector<double>& crestRadius,
                                     const std::vector<double>& lowest, const std::vector<double>& highest) {
        const int n = static_cast<int>(want.size());

        struct Row {
            int i, count;// over i, i + 1 ..
            double c[3];
            double lo, hi;
        };
        std::vector<Row> rows;
        for (int i = 0; i < (closed ? n : n - 1); ++i) {
            const double g = 1.0 / (step * maxGrade[i] * 0.98);
            rows.push_back({i, 2, {-g, g, 0}, -1, 1});
        }
        for (int i = 0; i < (closed ? n : n - 2); ++i) {
            const double k = crestRadius[(i + 1) % n] / (step * step * 0.98);
            rows.push_back({i, 3, {k, -2 * k, k}, -1, 1});
        }
        for (int i = 0; i < n; ++i) {
            if (std::isfinite(lowest[i]) || std::isfinite(highest[i])) rows.push_back({i, 1, {1, 0, 0}, std::max(lowest[i], -1e9), std::min(highest[i], 1e9)});
        }

        // Round a circuit the first point neighbours the last. Counted from both ends at once, neighbours stay near.
        const auto place = [&](int i) {
            i %= n;
            if (!closed) return i;
            return i < (n + 1) / 2 ? 2 * i : 2 * (n - 1 - i) + 1;
        };

        std::vector<double> y(rows.size(), 0.0), z(rows.size(), 0.0), x(n), b(n);
        const auto apply = [&](const Row& r, const std::vector<double>& v) {
            double sum = 0;
            for (int j = 0; j < r.count; ++j) sum += r.c[j] * v[place(r.i + j)];
            return sum;
        };
        for (int i = 0; i < n; ++i) x[place(i)] = want[i];
        for (std::size_t r = 0; r < rows.size(); ++r) z[r] = std::clamp(apply(rows[r], x), rows[r].lo, rows[r].hi);

        // Beside the ground, a little of a wish for an even grade and an even curve.
        const double even = std::pow(8.0 / step, 2.0), fair = std::pow(10.0 / step, 4.0);
        Banded m(n, closed ? 4 : 2);
        double rho = 1.0;
        const auto assemble = [&] {
            m.clear();
            for (int i = 0; i < n; ++i) m.at(place(i), place(i)) += weight[i];
            const auto add = [&](int i, int count, const double* c, double w) {
                for (int a = 0; a < count; ++a) {
                    for (int d = 0; d <= a; ++d) m.at(place(i + a), place(i + d)) += w * c[a] * c[d];
                }
            };
            const double d1[2] = {-1, 1}, d2[3] = {1, -2, 1};
            for (int i = 0; i < (closed ? n : n - 1); ++i) add(i, 2, d1, even);
            for (int i = 0; i < (closed ? n : n - 2); ++i) add(i, 3, d2, fair);
            for (const auto& r : rows) add(r.i, r.count, r.c, rho);
            m.factor();
        };
        assemble();

        for (int round = 1; round <= 8000; ++round) {
            for (int i = 0; i < n; ++i) b[place(i)] = weight[i] * want[i];
            for (std::size_t r = 0; r < rows.size(); ++r) {
                for (int j = 0; j < rows[r].count; ++j) b[place(rows[r].i + j)] += rows[r].c[j] * (rho * z[r] - y[r]);
            }
            m.solve(b);
            x.swap(b);

            double off = 0, moved = 0;
            for (std::size_t r = 0; r < rows.size(); ++r) {
                const double ax = apply(rows[r], x);
                const double relaxed = 1.6 * ax - 0.6 * z[r];
                const double next = std::clamp(relaxed + y[r] / rho, rows[r].lo, rows[r].hi);
                moved = std::max(moved, rho * std::abs(next - z[r]));
                y[r] += rho * (relaxed - next);
                z[r] = next;
                off = std::max(off, std::abs(ax - next));
            }
            if (off < 5e-4 && moved < 5e-3) break;
            if (round % 60 == 0) {
                const double ratio = (off / 5e-4) / std::max(moved / 5e-3, 1e-9);
                if (ratio > 6.0 || ratio < 1.0 / 6.0) {
                    rho = std::clamp(rho * std::clamp(std::sqrt(ratio), 0.1, 10.0), 1e-5, 1e5);
                    assemble();
                }
            }
        }

        std::vector<double> out(n);
        for (int i = 0; i < n; ++i) out[i] = x[place(i)];
        return out;
    }

}// namespace

// ── along a road ────────────────────────────────────────────────────────────

float Road::wrap(float s) const {

    if (!closed) return s;
    s = std::fmod(s, length);
    return s < 0.f ? s + length : s;
}

const Bore* Road::boreAt(float s, float before) const {

    for (const auto& b : bores) {
        const float from = b.portals[0].s, to = b.portals[1].s, past = on(from, s);
        if (past >= 0.f && past <= on(from, to)) return &b;
        if (before > 0.f && std::min(apart(s, from), apart(s, to)) <= before) return &b;
    }
    return nullptr;
}

bool Road::isBy(const Bore& b, float s, float before) const {

    const float end = b.shape.run + before, past = on(b.portals[0].s - end, s);
    return past > 0.f && past < on(b.portals[0].s, b.portals[1].s) + 2.f * end;
}

const Bore* Road::tunnelAt(float s, float before) const {

    for (const auto& b : bores) {
        if (isBy(b, s, before)) return &b;
    }
    return nullptr;
}

const Bore* Road::boreAsked(float s) const {

    for (const auto& b : bores) {
        if (on(b.from, s) >= 0.f && on(b.from, s) <= on(b.from, b.to)) return &b;
    }
    return nullptr;
}

Frame Road::frame(float s) const {

    const int n = static_cast<int>(stations.size());
    if (!closed && (s <= 0.f || s >= length)) {
        const auto& e = s <= 0.f ? stations.front() : stations.back();
        const float a = s <= 0.f ? s : s - length;
        return {e.x + e.tx * a, e.z + e.tz * a, e.tx, e.tz, e.h + e.grade * a, e.grade, e.bank};
    }
    const float f = wrap(s) / step;
    const int i = std::min(static_cast<int>(f), closed ? n - 1 : n - 2);
    const auto &p = stations[i], &q = stations[(i + 1) % n];
    const float t = f - static_cast<float>(i), t2 = t * t, t3 = t2 * t;
    const float a = 2 * t3 - 3 * t2 + 1, b = (t3 - 2 * t2 + t) * step, c = -2 * t3 + 3 * t2, d = (t3 - t2) * step;
    const float a1 = (6 * t2 - 6 * t) / step, b1 = 3 * t2 - 4 * t + 1, d1 = 3 * t2 - 2 * t;
    Frame out{};
    out.x = a * p.x + b * p.tx + c * q.x + d * q.tx;
    out.z = a * p.z + b * p.tz + c * q.z + d * q.tz;
    out.tx = a1 * (p.x - q.x) + b1 * p.tx + d1 * q.tx;
    out.tz = a1 * (p.z - q.z) + b1 * p.tz + d1 * q.tz;
    const float len = std::hypot(out.tx, out.tz);
    out.tx /= len;
    out.tz /= len;
    out.h = a * p.h + b * p.grade + c * q.h + d * q.grade;
    out.grade = mix(p.grade, q.grade, t);
    out.bank = mix(p.bank, q.bank, t);
    return out;
}

float Road::own(const Frame& f, float l) const {

    l = std::clamp(l, -half(), half());
    // Where the road is banked the whole of it leans one way.
    const float fall = std::max(kCrossfall - std::abs(f.bank), 0.f);
    return f.h + f.bank * l - fall * (std::sqrt(l * l + 0.09f) - 0.3f);
}

Foot Corridors::Impl::footNear(const Road& road, int station, float x, float z) {

    const auto& st = road.stations[station];
    float s = static_cast<float>(station) * road.step;
    Foot out;
    Frame f{st.x, st.z, st.tx, st.tz, 0, 0, 0};
    for (int k = 0; k < 2; ++k) {
        const float dx = x - f.x, dz = z - f.z;
        const float a = dx * f.tx + dz * f.tz;
        out.l = dz * f.tx - dx * f.tz;
        s += a / std::max(1.f - st.curvature * out.l, 0.3f);
        if (!road.closed) s = std::clamp(s, -road.step, road.length + road.step);
        f = road.frame(s);
    }
    const float dx = x - f.x, dz = z - f.z;
    out.l = dz * f.tx - dx * f.tz;
    s += dx * f.tx + dz * f.tz;
    if (!road.closed) {
        out.past = std::max({-s, s - road.length, 0.f});
        s = std::clamp(s, 0.f, road.length);
    }
    out.s = road.wrap(s);
    return out;
}

const std::vector<Corridors::Impl::Ref>* Corridors::Impl::refs(float x, float z) const {

    const auto it = squares.find(squareKey(squareOf(x), squareOf(z)));
    return it == squares.end() ? nullptr : &it->second;
}

bool Corridors::Impl::foot(int road, float x, float z, Foot& out) const {

    const auto* around = refs(x, z);
    if (!around) return false;
    float best = std::numeric_limits<float>::max();
    int station = -1;
    for (const auto& ref : *around) {
        if (ref.road != road || ref.corner >= 0) continue;
        const auto& st = roads[road].stations[ref.station];
        const float d = (x - st.x) * (x - st.x) + (z - st.z) * (z - st.z);
        if (d < best) {
            best = d;
            station = ref.station;
        }
    }
    if (station < 0) return false;
    out = footNear(roads[road], station, x, z);
    return true;
}

float Corridors::Impl::surface(int road, const Foot& f, float x, float z) const {

    const Road& r = roads[road];
    const float own = r.own(r.frame(f.s), f.l);
    const int i = std::clamp(static_cast<int>(std::lround(f.s / r.step)), 0, static_cast<int>(r.stations.size()) - 1);
    const int m = r.stations[i].mouth;
    if (m < 0) return own;

    const Mouth& mouth = r.mouths[m];
    const Road& main = roads[mouth.onto];
    Foot other;
    if (!foot(mouth.onto, x, z, other)) return own;
    const float off = distance(other) - main.half();
    if (off <= 0.f) return surface(mouth.onto, other, x, z);

    // Outside the other road, what the two differ by along that road's edge fades out.
    const float reach = r.options.cornerRadius + 6.f;
    float away = std::abs(f.s - mouth.s);
    if (r.closed) away = std::min(away, r.length - away);
    const float w = std::max(smooth(0.f, reach, off), smooth(1.5f * reach, 2.5f * reach, away));
    if (w >= 1.f) return own;
    other.l = std::copysign(main.half(), other.l);
    other.past = 0.f;
    const Frame e = main.frame(other.s);
    const float ex = e.x - e.tz * other.l, ez = e.z + e.tx * other.l;
    const Foot back = footNear(r, i, ex, ez);
    return own + (1.f - w) * (surface(mouth.onto, other, ex, ez) - r.own(r.frame(back.s), back.l));
}

// ── adding a road ───────────────────────────────────────────────────────────

void Corridors::Impl::lay(Road& road, const std::vector<Vector3>& points, const std::vector<Even>& even, const std::array<bool, 2>& isBound) {

    CatmullRomCurve3 curve(points, road.closed);
    const int samples = 24 * static_cast<int>(points.size());
    Line line;
    for (int i = 0; i < samples + (road.closed ? 0 : 1); ++i) {
        Vector3 p;
        curve.getPoint(static_cast<float>(i) / static_cast<float>(samples), p);
        const P2 q{p.x, p.z};
        if (line.empty() || (q - line.back()).length() > 1e-3) line.push_back(q);
    }
    if (road.closed && (line.front() - line.back()).length() < 1e-3) line.pop_back();

    double length = 0;
    for (std::size_t i = 1; i < line.size(); ++i) length += (line[i] - line[i - 1]).length();
    if (line.size() < 4 || length < 8.0) throw std::invalid_argument("Corridors: a road needs 8 m or more");

    // How far from each point a bend of radius 1 passes it: the sharper the corner, the farther.
    std::vector<double> cuts(points.size(), 0.0);
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (!road.closed && (i == 0 || i + 1 == points.size())) continue;
        const auto &a = points[(i + points.size() - 1) % points.size()], &b = points[(i + 1) % points.size()];
        const P2 in{points[i].x - a.x, points[i].z - a.z}, out{b.x - points[i].x, b.z - points[i].z};
        const double straight = (in.x * out.x + in.z * out.z) / (in.length() * out.length());// the cosine of its turn
        cuts[i] = 1.0 / std::sqrt(std::max(0.5 + 0.5 * straight, 1e-6)) - 1.0;
    }

    // The bends coarsely first: what takes a hundred rounds there takes thousands at a metre.
    const double least = road.half() + road.options.shoulder + 1.f;
    // Where there is no room for a bend, a hairpin's legs or a whole circuit are pulled in to nothing.
    const auto lost = [&](const Line& p, double radius) {
        for (std::size_t i = 0; i < points.size(); ++i) {
            double nearest = std::numeric_limits<double>::max();
            for (const auto& at : p) nearest = std::min(nearest, (at - P2{points[i].x, points[i].z}).length());
            if (nearest > (radius > least ? std::min(cuts[i] + 1.0, 3.0) : cuts[i] + 2.0) * radius) return true;
        }
        if (!road.closed) return false;
        double left = (p.front() - p.back()).length();
        for (std::size_t i = 1; i < p.size(); ++i) left += (p[i] - p[i - 1]).length();
        return left < 0.5 * length;
    };
    const auto ease = [&](Line p, double radius) {
        for (double step = std::max(1.0, std::min(radius / 6.0, length / 12.0));; step = std::max(1.0, step / 2.5)) {
            // Pulled in, the line is shorter there and its points closer: space them anew and look again.
            for (int round = 0; round < 30; ++round) {
                p = resample(p, road.closed, step);
                if (!easeBends(p, road.closed, radius)) break;
                if (lost(p, radius)) return Line{};
            }
            if (step <= 1.0) return p;
        }
    };
    // The bends get the radius asked for, or the widest that there is room for.
    double radius = std::max<double>(road.options.minRadius, least);
    if (road.closed) {
        if (length < math::TWO_PI * least) throw std::invalid_argument("Corridors: the circuit is too small for a road so wide");
        radius = std::min(radius, std::max(0.9 * length / math::TWO_PI, least));
    }
    for (;; radius = std::max(0.8 * radius, least)) {
        if (Line eased = ease(line, radius); !eased.empty()) {
            line = std::move(eased);
            break;
        }
        if (radius <= least) throw std::invalid_argument("Corridors: the points turn too sharply for a road so wide");
    }
    const int n = static_cast<int>(line.size());
    for (int pass = 0; pass < 8; ++pass) {// a bend comes on over a few metres
        const Line p = line;
        for (int i = road.closed ? 0 : 1; i < (road.closed ? n : n - 1); ++i) {
            line[i] = p[i] * 0.5 + (p[(i + n - 1) % n] + p[(i + 1) % n]) * 0.25;
        }
    }
    if (!even.empty()) {
        line = resample(evened(line, road.closed, even, radius, least, isBound), road.closed, 1.0);
    }
    road.follow(line);
}

void Road::follow(const MapLine& line) {

    const int n = static_cast<int>(line.size());
    double total = 0;
    for (int i = 0; i < (closed ? n : n - 1); ++i) total += (line[(i + 1) % n] - line[i]).length();
    length = static_cast<float>(total);
    step = static_cast<float>(total / (closed ? n : n - 1));
    stations.resize(n);
    for (int i = 0; i < n; ++i) {
        const P2 a = i > 0 || closed ? line[(i + n - 1) % n] : line[0] * 2.0 - line[1];
        const P2 b = i < n - 1 || closed ? line[(i + 1) % n] : line[n - 1] * 2.0 - line[n - 2];
        const P2 t = b - a, bend = a + b - line[i] * 2.0;
        const double len = t.length();
        auto& st = stations[i];
        st.x = static_cast<float>(line[i].x);
        st.z = static_cast<float>(line[i].z);
        st.tx = static_cast<float>(t.x / len);
        st.tz = static_cast<float>(t.z / len);
        st.curvature = static_cast<float>((bend.z * t.x - bend.x * t.z) / len / (0.25 * len * len));
    }
}

float Corridors::Impl::reachEdge(const Road& road, const Mouth& mouth, float l, float distance) const {

    const auto out = static_cast<float>(mouth.out), side = static_cast<float>(mouth.side);
    const auto beyond = [&](float u) {
        const Frame f = road.frame(mouth.s + out * u);
        const float x = f.x - f.tz * l, z = f.z + f.tx * l;
        Foot other;
        return foot(mouth.onto, x, z, other) ? side * other.l - distance : -distance;
    };
    // From well inside the other road outwards.
    float lo = -(roads[mouth.onto].half() + std::abs(l) + 2.f), hi = lo;
    const float most = 4.f * (std::abs(l) + distance) + 10.f;
    while (hi < most && beyond(hi) < 0.f) {
        lo = hi;
        hi += 0.5f;
    }
    for (int k = 0; k < 12; ++k) {
        const float m = 0.5f * (lo + hi);
        (beyond(m) < 0.f ? lo : hi) = m;
    }
    return mouth.s + out * hi;
}

void Corridors::Impl::meet(int b) {

    Road& road = roads[b];
    const int n = static_cast<int>(road.stations.size());

    // How far outside the other roads' asphalt each station is.
    std::vector<std::vector<float>> offs(b, std::vector<float>(n, kFar));
    std::vector<Mouth> all;
    std::vector<float> between;// how far on from a station to the next each of them is
    for (int a = 0; a < b; ++a) {
        const Road& other = roads[a];
        auto& off = offs[a];
        std::vector<Foot> feet(n);
        for (int i = 0; i < n; ++i) {
            const auto& st = road.stations[i];
            if (foot(a, st.x, st.z, feet[i])) off[i] = distance(feet[i]) - other.half();
            const float fromEnd[2] = {static_cast<float>(i) * road.step, static_cast<float>(n - 1 - i) * road.step};
            for (const int end : {0, 1}) {
                if (road.joined[end] == a && fromEnd[end] < 2.f * other.half() + 2.f) off[i] = kFar;
            }
            // Where that one is itself under another there is nothing of it to meet.
            if (off[i] < kFar && other.hidden[std::min(static_cast<std::size_t>(std::lround(feet[i].s / other.step)), other.hidden.size() - 1)]) off[i] = kFar;
            // Nor where one of the two is in a tunnel under the other.
            if (off[i] < kFar && (other.boreAt(feet[i].s) || road.boreAsked(fromEnd[0]))) off[i] = kFar;
        }

        for (int i = 0; i < (road.closed ? n : n - 1); ++i) {
            const int j = (i + 1) % n;
            if ((off[i] < 0.f) == (off[j] < 0.f) || off[i] == kFar || off[j] == kFar) continue;

            Mouth m;
            m.onto = a;
            m.out = off[i] < 0.f ? 1 : -1;// one of the two can be right on the edge
            const float t = off[i] / (off[i] - off[j]);
            m.s = road.wrap((static_cast<float>(i) + t) * road.step);
            const Foot& outside = off[i] < 0.f ? feet[j] : feet[i];
            m.side = outside.l > 0.f ? 1 : -1;
            m.mid = outside.s;
            m.kind = road.options.junction;
            if (m.kind == Junction::Auto) m.kind = road.hasEdges() ? Junction::GiveWay : Junction::Driveway;
            m.lined = m.kind != Junction::Driveway && (road.hasEdges() || other.hasEdges());
            all.push_back(m);
            between.push_back(t);
        }
    }

    // It comes out from under all of them at once or not at all.
    road.hidden.assign(n, 0);
    for (int i = 0; i < n; ++i) road.hidden[i] = std::any_of(offs.begin(), offs.end(), [&](const auto& off) { return off[i] < 0.f; });
    for (std::size_t k = 0; k < all.size(); ++k) {
        const Mouth& m = all[k];
        const int i = std::min(static_cast<int>(m.s / road.step - between[k] + 0.5f), n - 1), j = (i + 1) % n;
        const bool under = [&] {
            for (int a = 0; a < b; ++a) {
                if (a == m.onto) continue;
                const float p = offs[a][i], q = offs[a][j];
                if ((p == kFar ? q : q == kFar ? p : mix(p, q, between[k])) < 0.f) return true;
            }
            return false;
        }();
        const bool twice = std::any_of(road.mouths.begin(), road.mouths.end(), [&](const Mouth& o) { return o.out == m.out && std::abs(o.s - m.s) < 0.1f; });
        if (!under && !twice) road.mouths.push_back(m);
    }

    for (auto& m : road.mouths) {
        const int a = m.onto;
        const Road& other = roads[a];
        // On a circuit the stations either side of its start differ by its length.
        const auto beside = [&](float s) {
            if (!other.closed) return s;
            return s - other.length * std::round((s - m.mid) / other.length);
        };
        // The next junction along the arm has corners too: each keeps to its half.
        float room = kFar;
        for (const auto& next : road.mouths) {
            float ahead = static_cast<float>(m.out) * (next.s - m.s);
            if (road.closed && ahead <= 0.f) ahead += road.length;
            if (ahead > 0.f && next.out != m.out) room = std::min(room, 0.5f * ahead);
        }

        // So does the next side road along the earlier one, whether or not it has been laid.
        std::vector<int> about;
        for (int c = 0; c < static_cast<int>(planned.size()); ++c) {
            const Frame f = other.frame(m.mid);
            const float reach = 42.f + other.half() + planned[c].half();
            Foot g;
            if (c != a && footOn(planned[c], f.x, f.z, g, reach) && distance(g) < reach) about.push_back(c);
        }
        std::array<float, 2> span{kFar, kFar};// how far on: before the arm and after it
        for (const int k : {0, 1}) {
            float own = 0;// where the arm itself ends
            for (float u = 0.f; u < 40.f; u += 0.5f) {
                const float s = m.mid + (k == 0 ? -u : u);
                if (!other.closed && (s < 0.f || s > other.length)) break;
                const Frame f = other.frame(s);
                const float l = static_cast<float>(m.side) * (other.half() + 1.f), x = f.x - f.tz * l, z = f.z + f.tx * l;
                bool mine = false, another = false;
                for (const int c : about) {
                    Foot g;
                    if (!footOn(planned[c], x, z, g, planned[c].half()) || distance(g) > planned[c].half() || g.past > 0.f) continue;
                    float along = std::abs(g.s - m.s);
                    if (planned[c].closed) along = std::min(along, planned[c].length - along);
                    (c == b && along < 40.f ? mine : another) = true;
                }
                if (mine) own = u;
                else if (another) {
                    span[k] = 0.5f * (own + u);
                    break;
                }
            }
        }

        const auto out = static_cast<float>(m.out), side = static_cast<float>(m.side);
        for (const int k : {0, 1}) {
            Corner& c = m.corner[k];
            const float lateral = k == 0 ? -1.f : 1.f;

            for (const float share : {1.f, 0.75f, 0.5f, 0.35f}) {
                const float r = road.options.cornerRadius * share;
                if (r < 0.5f) break;
                Foot at;
                Frame f{};
                const auto beyond = [&](float u) {
                    f = road.frame(m.s + out * u);
                    const float l = lateral * (road.half() + r);
                    c.x = f.x - f.tz * l;
                    c.z = f.z + f.tx * l;
                    return foot(a, c.x, c.z, at) ? side * at.l - other.half() - r : -r;
                };
                float lo = -(r + road.half() + other.half()), hi = lo;
                const float most = std::max(4.f * r + 10.f, 30.f);// it is far off where they part at a sharp angle
                while (hi < most && beyond(hi) < 0.f) {
                    lo = hi;
                    hi += 0.5f;
                }
                if (hi >= most) continue;
                for (int round = 0; round < 14; ++round) {
                    const float mid = 0.5f * (lo + hi);
                    (beyond(mid) < 0.f ? lo : hi) = mid;
                }
                beyond(hi);
                const float s0 = m.s + out * hi;
                if (at.past > 0.f || hi > room || (!road.closed && (s0 < 0.f || s0 > road.length))) continue;
                const float along = beside(at.s) - m.mid;
                if (std::abs(along) > span[along < 0.f ? 0 : 1]) continue;

                c.found = true;
                c.r = r;
                c.s0 = s0;
                c.s1 = beside(at.s);
                const float l = lateral * road.half();
                c.a0 = std::atan2(f.z + f.tx * l - c.z, f.x - f.tz * l - c.x);
                const Frame g = other.frame(at.s);
                const float q = side * other.half();
                c.a1 = std::atan2(g.z + g.tx * q - c.z, g.x - g.tz * q - c.x);
                while (c.a1 - c.a0 > math::PI) c.a1 -= 2 * math::PI;
                while (c.a1 - c.a0 < -math::PI) c.a1 += 2 * math::PI;
                break;
            }

            if (!c.found) {// the edges just meet
                const float l = lateral * road.half();
                c.s0 = reachEdge(road, m, l, other.half());
                const Frame f = road.frame(c.s0);
                Foot at;
                static_cast<void>(foot(a, f.x - f.tz * l, f.z + f.tx * l, at));
                c.s1 = beside(at.s);
            }
        }

        Opening o;
        o.s0 = std::min(m.corner[0].s1, m.corner[1].s1);
        o.s1 = std::max(m.corner[0].s1, m.corner[1].s1);
        o.side = m.side;
        o.kind = m.kind;
        o.lined = m.lined;
        o.paved = !road.options.gravel;
        o.road = b;
        o.mouth = static_cast<int>(&m - road.mouths.data());
        roads[a].openings.push_back(o);
    }

    const float reach = 2.5f * (road.options.cornerRadius + 6.f);
    for (int i = 0; i < n; ++i) {
        float best = reach;
        for (int m = 0; m < static_cast<int>(road.mouths.size()); ++m) {
            float d = std::abs(static_cast<float>(i) * road.step - road.mouths[m].s);
            if (road.closed) d = std::min(d, road.length - d);
            // However far in: on the other road it is that one's surface.
            const float off = offs[road.mouths[m].onto][i];
            if (off < 0.f) d = std::min(d, 0.5f * reach);
            if (d < best) {
                best = d;
                road.stations[i].mouth = m;
            }
        }
    }
}

void Corridors::Impl::level(int b) {

    Road& road = roads[b];
    const int n = static_cast<int>(road.stations.size());

    // Leaning into its bends, and coming to it gradually.
    std::vector<float> lean(n);
    for (int i = 0; i < n; ++i) lean[i] = road.stations[i].curvature;
    const auto blur = [&](std::vector<float>& v, int r) {
        const std::vector<float> from = v;
        for (int i = 0; i < n; ++i) {
            float sum = 0;
            for (int k = -r; k <= r; ++k) {
                sum += from[road.closed ? ((i + k) % n + n) % n : std::clamp(i + k, 0, n - 1)];
            }
            v[i] = sum / static_cast<float>(2 * r + 1);
        }
    };
    const int window = std::min(10, n / 4);
    blur(lean, window);
    for (auto& v : lean) v = std::clamp(-6.6f * v, -0.055f, 0.055f);
    for (const auto& bore : road.bores) {// all of it one way in a tunnel: with the bend there, or to the right
        constexpr float kAround = 12.f;
        const float from = bore.level[0] - kAround, most = road.on(bore.level[0], bore.level[1]) + 2.f * kAround;
        const auto isIn = [&](int i) {
            const float past = road.on(from, static_cast<float>(i) * road.step);
            return past >= 0.f && past <= most;
        };
        float turn = 0;
        for (int i = 0; i < n; ++i) turn += isIn(i) ? road.stations[i].curvature * road.step : 0.f;
        const float way = turn < -1e-3f ? 1.f : -1.f;
        for (int i = 0; i < n; ++i) lean[i] = isIn(i) ? way * std::max(way * lean[i], kTunnelFall) : lean[i];
    }
    blur(lean, window);
    for (int i = 0; i < n; ++i) road.stations[i].bank = lean[i];
    for (const int end : {0, 1}) {
        if (road.joined[end] < 0) continue;
        const Road& other = roads[road.joined[end]];
        const auto& e = road.stations[end == 0 ? 0 : n - 1];
        const auto& p = other.stations.front();
        const auto& q = other.stations.back();
        const bool front = std::hypot(p.x - e.x, p.z - e.z) < std::hypot(q.x - e.x, q.z - e.z);
        const auto& o = front ? p : q;
        const float bank = e.tx * o.tx + e.tz * o.tz > 0 ? o.bank : -o.bank;
        for (int i = 0; i < n; ++i) {
            const float s = static_cast<float>(end == 0 ? i : n - 1 - i) * road.step;
            auto& st = road.stations[i];
            st.bank = mix(bank, st.bank, smooth(0.f, 25.f, s));
        }
    }

    // What it would like to be: the ground, a little raised; on an earlier road, that road's level.
    const int spans = std::max(std::min(12, n - 1), static_cast<int>(std::lround(road.length / 4.f)));
    const int count = road.closed ? spans : spans + 1;
    const double step = road.length / static_cast<double>(spans);
    std::vector<double> want(count), weight(count, 1.0);
    for (int i = 0; i < count; ++i) {
        const auto s = static_cast<float>(i * step);
        double sum = 0;
        for (int k = -1; k <= 1; ++k) {
            const Frame f = road.frame(s + static_cast<float>(k * step) / 3.f);
            for (int j = -2; j <= 2; ++j) {
                const float l = road.half() * static_cast<float>(j) * 0.5f;
                sum += land.at(f.x - f.tz * l, f.z + f.tx * l);
            }
        }
        want[i] = sum / 15.0 + 0.2;
        // Through a hill evenly from one side to the other, whatever is above it.
        if (road.boreAsked(s) || road.bridgeAt(s)) weight[i] = 0.0;

        const int m = road.stations[std::min(n - 1, static_cast<int>(std::lround(s / road.step)))].mouth;
        if (m < 0) continue;
        const Frame f = road.frame(s);
        const int a = road.mouths[m].onto;
        Foot at;
        if (!foot(a, f.x, f.z, at)) continue;
        const float off = distance(at) - roads[a].half();
        if (off < 0.5f) {
            want[i] = surface(a, at, f.x, f.z);
            weight[i] = 1e4;
        } else if (off < 9.f) {// and it comes to it nearly level
            const Frame e = roads[a].frame(at.s);
            at.l = std::copysign(roads[a].half(), at.l);
            want[i] = surface(a, at, e.x - e.tz * at.l, e.z + e.tx * at.l);
            weight[i] = off < 5.f ? 500.0 : 10.0;
        }
    }
    for (const int end : {0, 1}) {
        if (road.joined[end] < 0) continue;
        const Road& other = roads[road.joined[end]];
        for (const int k : {0, 1}) {// its level and its grade
            const Frame f = road.frame(end == 0 ? static_cast<float>(k * step) : road.length - static_cast<float>(k * step));
            const auto &p = other.stations.front(), &q = other.stations.back();
            const bool front = std::hypot(p.x - f.x, p.z - f.z) < std::hypot(q.x - f.x, q.z - f.z);
            const auto& o = front ? p : q;
            const int i = end == 0 ? k : count - 1 - k;
            want[i] = o.h + (front ? -o.grade : o.grade) * k * step;
            weight[i] = 1e4;
        }
    }

    // From one place where another road sets its level to the next it may have to be steeper than it was asked to
    // be: evenly so, and not with a step at one of them.
    constexpr double kFixed = 1e4;
    std::vector<double> grade(count, road.options.maxGrade), crest(count, road.options.crestRadius);
    for (int i = 0; i < count; ++i) {
        for (const auto& bore : road.bores) {
            const auto around = static_cast<float>(3 * step), from = bore.level[0] - around;
            const float past = road.on(from, static_cast<float>(i * step));
            if (past >= 0.f && past <= road.on(bore.level[0], bore.level[1]) + 2.f * around) grade[i] = std::min<double>(grade[i], kTunnelGrade);
        }
    }
    for (int i = 0; i < count; ++i) {
        if (weight[i] < kFixed) continue;
        int j = i + 1;
        const int last = road.closed ? i + count : count;
        while (j < last && weight[j % count] < kFixed) ++j;
        if (j >= last || j == i + 1) continue;
        const double run = (j - i) * step, up = std::abs(want[j % count] - want[i]) * 1.1, r0 = road.options.crestRadius;
        double g0 = road.options.maxGrade;// on the whole: less with a tunnel on the way
        if (!road.bores.empty()) {
            g0 = 0;
            for (int k = i; k < j; ++k) g0 += grade[k % count] / (j - i);
        }
        const double room = std::max(run - 10.0, 0.0);// between the stretches where it comes to them level
        if (up <= (g0 * r0 < 0.5 * room ? g0 * (room - g0 * r0) : room * room / (4 * r0))) continue;
        const double g = std::max(g0, up / (0.7 * run)), r = std::min(r0, 0.3 * run / g);
        for (int k = i; k <= j; ++k) {
            const int at = k % count;
            if (k < j) grade[at] = std::max(grade[at], g);
            crest[at] = std::min(crest[at], r);
            if (k == i || k == j) weight[at] = 1e6;
            else weight[at] = std::min(weight[at], 1.0);
        }
    }

    std::vector<double> lowest(count, -std::numeric_limits<double>::infinity()), highest(count, std::numeric_limits<double>::infinity());
    for (int i = 0; i < count; ++i) {
        const Frame f = road.frame(static_cast<float>(i * step));
        const std::array<double, 2> fall{f.h - road.own(f, -road.half()), f.h - road.own(f, road.half())};
        // Beside an earlier road no higher above it, or lower, than the ground between them can take up. By their junction
        // surface() brings the two together.
        const int mouth = road.stations[std::min(n - 1, static_cast<int>(std::lround(i * step / road.step)))].mouth;
        const int met = mouth < 0 ? -1 : road.mouths[mouth].onto;
        for (const int k : {0, 1}) {
            if (weight[i] >= kFixed) break;
            const float l = (k == 0 ? -1.f : 1.f) * (road.half() + road.options.shoulder);
            const float x = f.x - f.tz * l, z = f.z + f.tx * l;
            for (int a = 0; a < b; ++a) {
                Foot by;
                if (a == met || !foot(a, x, z, by)) continue;
                // Over another road's tunnel it leaves the roof on; under another road its own needs one.
                const Bore* own = road.boreAsked(static_cast<float>(i * step));
                if (const Bore* under = roads[a].boreAt(by.s, 2.f)) {
                    const float room = under->shape.top + (own ? kRockBetween : 0.f);
                    if (distance(by) < under->shape.half + 1.f) lowest[i] = std::max(lowest[i], static_cast<double>(roads[a].frame(by.s).h + room) + 0.5);
                    continue;
                }
                if (own) {
                    if (distance(by) < roads[a].outer() + own->shape.half) highest[i] = std::min(highest[i], static_cast<double>(roads[a].frame(by.s).h - own->shape.top) - 0.5);
                    continue;
                }
                const float clear = std::max(distance(by) - roads[a].half() - roads[a].options.shoulder, 0.f);
                if (clear > 12.f || by.past > 0.f) continue;
                by.l = std::clamp(by.l, -roads[a].half(), roads[a].half());
                const Frame e = roads[a].frame(by.s);
                const double level = surface(a, by, e.x - e.tz * by.l, e.z + e.tx * by.l) + fall[k], most = 0.1 + 0.6 * clear;
                if (level - most > highest[i] || level + most < lowest[i]) continue;// another one is nearer
                lowest[i] = std::max(lowest[i], level - most);
                highest[i] = std::min(highest[i], level + most);
            }
        }
        // Over a stream as high as that asks for, but no higher than it can get to from the nearest junction: what is then
        // missing the stream is dug deeper.
        for (const auto& o : road.overs) {
            const auto s = static_cast<float>(i * step), around = static_cast<float>(step) + 0.5f;
            const float from = o.isBridge ? o.s0 : o.s - 0.5f, past = road.on(from - around, s);
            if (weight[i] >= 500.0 || past < 0.f || past > (o.isBridge ? o.length : 1.f) + 2.f * around) continue;
            double most = o.lowest + 0.05;
            for (int j = 0; j < count; ++j) {
                if (weight[j] < 500.0) continue;
                const float run = road.apart(static_cast<float>(j * step), s);
                most = std::min(most, want[j] + 0.6 * road.options.maxGrade * std::max(run - 8.f, 0.f));
            }
            lowest[i] = std::max(lowest[i], most);
        }
        // Its edges are lower than its middle, and so are those of a side road that begins at its edge.
        lowest[i] = std::max(lowest[i], road.options.lowest + 2 * std::max({fall[0], fall[1], 0.0}));
        highest[i] = std::max(highest[i], lowest[i]);
    }

    const auto h = followGround(want, weight, step, road.closed, grade, crest, lowest, highest);
    const auto at = [&](int i) {
        if (road.closed) return h[((i % count) + count) % count];
        if (i < 0) return 2 * h[0] - h[1];
        if (i >= count) return 2 * h[count - 1] - h[count - 2];
        return h[i];
    };
    for (int i = 0; i < n; ++i) {
        const double u = i * static_cast<double>(road.step) / step;
        const int k = std::min(static_cast<int>(u), spans - 1);
        const double t = u - k, t2 = t * t, t3 = t2 * t;
        const double p = at(k - 1), q = at(k), r = at(k + 1), v = at(k + 2);
        auto& st = road.stations[i];
        st.h = static_cast<float>((p * (1 - 3 * t + 3 * t2 - t3) + q * (4 - 6 * t2 + 3 * t3) +
                                   r * (1 + 3 * t + 3 * t2 - 3 * t3) + v * t3) / 6.0);
        st.grade = static_cast<float>((p * (-1 + 2 * t - t2) + q * (-4 * t + 3 * t2) + r * (1 + 2 * t - 3 * t2) + v * t2) /
                                      (2.0 * step));
    }
}

void Corridors::Impl::slopes(int b) {

    Road& road = roads[b];
    const int n = static_cast<int>(road.stations.size());
    const float cutMost = std::tan(road.options.cutAngle * math::DEG2RAD);
    const float fillMost = std::tan(road.options.fillAngle * math::DEG2RAD);
    const auto landAt = [&](const Station& st, float l) { return land.at(st.x - st.tz * l, st.z + st.tx * l); };
    ThreadPool::shared().parallelFor(0, n, [&](int i) {
        auto& st = road.stations[i];
        const auto levelAt = [&](float l) {
            const float edge = std::clamp(l, -road.half(), road.half());// the gravel beside it is level with that
            const float x = st.x - st.tz * edge, z = st.z + st.tx * edge;
            return surface(b, {static_cast<float>(i) * road.step, edge, 0}, x, z) - bedDepth(std::abs(l) - road.half(), road.options.shoulder);
        };
        st.left = levelAt(-st.bed);
        st.middle = levelAt(0);
        st.right = levelAt(st.bed);
    });

    std::vector<float> cut(n), fill(n), reach(n, 0.f);
    ThreadPool::shared().parallelFor(0, n, [&](int i) {
        const auto& st = road.stations[i];
        cut[i] = cutMost;
        fill[i] = fillMost;
        const float s = static_cast<float>(i) * road.step;
        if (st.bore >= 0) {// the hill stays as it is, but where it is too low over the tunnel
            const TunnelShape& shape = road.bores[st.bore].shape;
            for (const float side : {-1.f, 1.f}) {
                int e = 0;
                for (; e < kSlopeMost; ++e) {
                    const auto out = static_cast<float>(e);
                    if (landAt(st, side * (shape.half + out)) > st.h + shape.crown + TunnelShape::kCover - climb(out, margin)) break;
                }
                reach[i] = std::max(reach[i], static_cast<float>(e));
            }
            return;
        }
        if (road.tunnelAt(s) || st.bridge == 2) return;

        // The land seen from the edge of the bed: metres up, or down, for each metre out.
        std::array<std::array<float, kSlopeMost>, 2> rise{};
        for (const int side : {0, 1}) {
            for (int e = 0; e < kSlopeMost; ++e) {
                const float out = static_cast<float>(e + 1);
                rise[side][e] = (landAt(st, (side == 0 ? -1.f : 1.f) * (st.bed + out)) - (side == 0 ? st.left : st.right)) / climb(out, margin);
            }
        }
        const auto choose = [&](float wanted, float sign) {
            float near = -kFar, far = -kFar;// the least slope that meets the land in time, on both sides
            for (const auto& r : rise) {
                float least = kFar;
                for (int e = 0; e < kSlopeMost; ++e) {
                    least = std::min(least, sign * r[e]);
                    if (e == kSlopeSoon - 1) near = std::max(near, least);
                }
                far = std::max(far, least);
            }
            const float steep = std::max(wanted, 1.f);
            const float slope = near <= steep ? std::max(wanted, near) : std::max(steep, far);
            for (const auto& r : rise) {
                int e = 0;
                while (e < kSlopeMost - 1 && sign * r[e] > slope) ++e;
                reach[i] = std::max(reach[i], static_cast<float>(e + 1));
            }
            return slope;
        };
        cut[i] = choose(cutMost, 1.f);
        fill[i] = choose(fillMost, -1.f);
        for (const int k : st.portal) {// towards a tunnel they become those by its end
            if (k < 0) continue;
            const Portal& p = road.portal(k);
            const float share = smooth(25.f, kPortalLead, -road.bores[k / 2].shape.run - road.into(p, s));
            cut[i] = std::max(cut[i], mix(cut[i], p.cut, share));
            fill[i] = std::max(fill[i], mix(fill[i], p.fill, share));
        }
    });

    // The steepest slope hereabouts, so that one station does not undo its neighbour's.
    const auto spread = [&](std::vector<float>& v) {
        const auto at = [&](const std::vector<float>& from, int i) {
            return from[road.closed ? ((i % n) + n) % n : std::clamp(i, 0, n - 1)];
        };
        constexpr int r = 6;
        std::vector<float> most(n);
        for (int i = 0; i < n; ++i) {
            for (int k = -r; k <= r; ++k) most[i] = std::max(most[i], at(v, i + k));
        }
        for (int i = 0; i < n; ++i) {
            float sum = 0;
            for (int k = -r / 2; k <= r / 2; ++k) sum += at(most, i + k);
            v[i] = sum / static_cast<float>(r / 2 * 2 + 1);
        }
    };
    spread(cut);
    spread(fill);
    spread(reach);
    for (int i = 0; i < n; ++i) {
        road.stations[i].cut = cut[i];
        road.stations[i].fill = fill[i];
        road.stations[i].reach = reach[i] + 4.f;
    }
    // By those at a tunnel's end one finds all of the ground that belongs to it.
    for (int i = 0; i < n; ++i) {
        for (const int k : road.stations[i].portal) {
            if (k < 0) continue;
            const TunnelShape& shape = road.bores[k / 2].shape;
            if (std::abs(road.into(road.portal(k), static_cast<float>(i) * road.step)) < shape.run + kPortalLead) road.stations[i].reach = std::max(road.stations[i].reach, road.portal(k).reach + shape.outer());
        }
    }
}

void Corridors::Impl::index(int b) {

    const Road& road = roads[b];
    const auto add = [&](float x, float z, float r, const Ref& ref) {
        for (int iz = squareOf(z - r); iz <= squareOf(z + r); ++iz) {
            for (int ix = squareOf(x - r); ix <= squareOf(x + r); ++ix) {
                const float dx = std::max({static_cast<float>(ix) * kSquare - x, x - static_cast<float>(ix + 1) * kSquare, 0.f});
                const float dz = std::max({static_cast<float>(iz) * kSquare - z, z - static_cast<float>(iz + 1) * kSquare, 0.f});
                if (dx * dx + dz * dz <= r * r) squares[squareKey(ix, iz)].push_back(ref);
            }
        }
    };
    for (int i = 0; i < static_cast<int>(road.stations.size()); ++i) {
        const auto& st = road.stations[i];
        float wide = st.bed;
        if (st.bore >= 0) wide = std::max(wide, road.bores[st.bore].shape.half);
        add(st.x, st.z, wide + std::max(st.reach + kSlopeEnd, 16.f), {b, i});
    }
    for (int m = 0; m < static_cast<int>(road.mouths.size()); ++m) {
        for (const int k : {0, 1}) {
            const Corner& c = road.mouths[m].corner[k];
            if (!c.found) continue;
            const int i = std::min(static_cast<int>(std::lround(road.wrap(c.s0) / road.step)), static_cast<int>(road.stations.size()) - 1);
            add(c.x, c.z, (c.r + 0.5f) / std::max(std::cos(0.5f * (c.a1 - c.a0)), 0.05f), {b, i, 2 * m + k});
        }
    }
}

// ── the ground ──────────────────────────────────────────────────────────────

float Corridors::Impl::cornerAway(const Road& road, const Corner& c, float wider, float x, float z, float& nx, float& nz) {

    const float dx = x - c.x, dz = z - c.z, away = std::hypot(dx, dz);
    // The angle as so far on from the start of the corner, whichever way it turns.
    const float turn = c.a1 - c.a0;
    float a = (std::atan2(dz, dx) - c.a0) * (turn < 0.f ? -1.f : 1.f);
    a -= 2 * math::PI * std::floor(a / (2 * math::PI));
    if (a > std::abs(turn)) return kFar;
    // Out to the two edges where they would have gone straight on.
    if (away * std::cos(std::min(a, std::abs(turn) - a)) > c.r + 0.5f) return kFar;
    const float inner = std::max(c.r - road.options.shoulder - kSkirt - wider, 0.f);
    const float out = std::max(away, inner), k = away > 1e-3f ? out / away : 0.f;
    nx = c.x + dx * k;
    nz = c.z + dz * k;
    return out - away;
}

float Corridors::Impl::away(const Ref& ref, float x, float z, float most) const {

    const Road& road = roads[ref.road];
    if (ref.corner >= 0) {
        float nx, nz;
        return cornerAway(road, road.mouths[ref.corner / 2].corner[ref.corner % 2], 0.f, x, z, nx, nz);
    }
    const auto& st = road.stations[ref.station];
    const float dx = x - st.x, dz = z - st.z;
    const float a = dx * st.tx + dz * st.tz, l = dz * st.tx - dx * st.tz;
    const float beyond = std::max(std::abs(a) - 0.5f * road.step, 0.f), beside = std::max(std::abs(l) - road.outer(), 0.f);
    if (const float least = std::max(beyond, beside); least >= most) return least;
    const float level = beyond > 0.f ? std::hypot(beyond, beside) : beside;
    if (road.bores.empty()) return level;
    if (st.bore >= 0) return kFar;// one stands on the hill over it
    float up = 0;
    for (const int k : st.portal) {
        if (k < 0) continue;
        const Portal& p = road.portal(k);
        const TunnelShape& shape = road.bores[k / 2].shape;
        const float own = road.into(p, static_cast<float>(ref.station) * road.step), in = own + p.way * a;
        if (in <= -shape.run) continue;
        const float bank = std::max(shape.top + TunnelShape::kLean * in, 0.f);
        if (shape.holds(l, bank)) continue;
        if (own > -shape.run) return kFar;// or on the bank
        up = std::max(up, bank);
    }
    return up + level;
}

// ── by a tunnel's openings ──────────────────────────────────────────────────

Zone Corridors::Impl::zoneAt(const Road& road, int station, const Foot& f, float x, float z) const {

    for (const int k : road.stations[station].portal) {
        if (k < 0) continue;
        const TunnelShape& shape = road.bores[k / 2].shape;
        const float in = road.into(road.portal(k), f.s);
        if (in < -shape.run + 0.1f || in > TunnelShape::kStepMost || std::abs(f.l) > shape.outer() - TunnelShape::kBuried) continue;
        // Behind the concrete's edge the hill goes on until it comes out of the shell.
        if (in + shape.run < TunnelShape::edgeAt(shape.over(f.l)) || shape.holds(f.l, hillOver(road, f, x, z))) return Zone::Tunnel;
    }
    return Zone::Open;
}

float Corridors::Impl::hillOver(const Road& road, const Foot& f, float x, float z) const {

    const Frame at = road.frame(f.s);
    return heightAt(x, z, kAllOpen) - at.h - at.bank * f.l;
}

Corridors::Impl::Slopes Corridors::Impl::fromRim(const Portal& portal, float x, float z) {

    Slopes out{kFar, -kFar, kFar};
    for (std::size_t i = 1; i < portal.rim.size(); ++i) {
        const Vector3 &a = portal.rim[i - 1], &b = portal.rim[i];
        const float ux = b.x - a.x, uz = b.z - a.z, l = std::hypot(ux, uz);
        if (l < 1e-3f) continue;
        const float grade = (b.y - a.y) / l, along = ((x - a.x) * ux + (z - a.z) * uz) / l, side = std::abs((x - a.x) * uz - (z - a.z) * ux) / l;
        out.away = std::min(out.away, std::hypot(along - std::clamp(along, 0.f, l), side));
        // Seen from the rim the ground rises by the one slope whichever way one goes, so not from the nearest place.
        const auto over = [&](float slope, float sign) {
            const float g = sign * grade, back = side * g / std::sqrt(std::max(slope * slope - g * g, 1e-4f)), t = std::clamp(along - back, 0.f, l);
            return sign * a.y + g * t + slope * std::hypot(along - t, side);
        };
        out.top = std::min(out.top, over(portal.cut, 1.f));
        out.bottom = std::max(out.bottom, -over(portal.fill, -1.f));
    }
    const float more = 4.f * std::max(out.away - portal.reach - 4.f, 0.f);// past the land it has nothing to hold on to
    out.top += more;
    out.bottom -= more;
    return out;
}

int Corridors::Impl::byTunnels(float x, float z, const std::vector<Ref>& around, const PortalSide& side, std::array<ByTunnel, 4>& out) const {

    int n = 0;
    for (const auto& ref : around) {
        const Road& road = roads[ref.road];
        if (road.bores.empty() || ref.corner >= 0) continue;
        const auto& st = road.stations[ref.station];
        if (st.portal[0] < 0 && st.portal[1] < 0) continue;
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
        auto& b = out[k];
        b.foot = footNear(roads[b.road], b.station, x, z);
        b.zone = side.road == b.road || side.road == kAllOpen.road ? side.zone : zoneAt(roads[b.road], b.station, b.foot, x, z);
    }
    return n;
}

PortalSide Corridors::Impl::sideOf(float x, float z) const {

    if (const PortalSide wall = wallSide(x, z); wall.wall >= 0) return wall;
    const auto* around = dug ? refs(x, z) : nullptr;
    if (!around) return {};
    std::array<ByTunnel, 4> by;
    const int n = byTunnels(x, z, *around, {}, by);
    if (n == 0) return {};
    const auto& nearest = *std::min_element(by.begin(), by.begin() + n, [](const ByTunnel& a, const ByTunnel& b) { return a.nearest < b.nearest; });
    return {nearest.road, nearest.zone};
}

float Corridors::Impl::stepAway(float x, float z) const {

    float out = kFar;
    const auto* around = dug ? refs(x, z) : nullptr;
    if (!around) return out;
    std::array<ByTunnel, 4> by;
    const int n = byTunnels(x, z, *around, {}, by);
    for (int k = 0; k < n; ++k) {
        const Road& road = roads[by[k].road];
        const Foot& f = by[k].foot;
        for (const int p : road.stations[by[k].station].portal) {
            if (p < 0) continue;
            const TunnelShape& shape = road.bores[p / 2].shape;
            const float past = road.into(road.portal(p), f.s) + shape.run, beside = std::abs(f.l) - shape.outer();// the legs
            if (past < -0.5f || past > shape.run + TunnelShape::kStepMost) continue;
            if (beside > 2.f || past < 0.f) {
                out = std::min(out, std::hypot(std::max(beside, 0.f), std::max(-past, 0.f)));
                continue;
            }
            const float up = hillOver(road, f, x, z) - shape.centre;
            out = std::min(out, std::max((up > 0.f ? std::hypot(f.l, up) : std::abs(f.l)) - shape.outer() + TunnelShape::kBuried, 0.f));
        }
    }
    return out;
}

float Corridors::Impl::rimAway(float x, float z) const {

    float out = kFar;
    for (const Road& road : roads) {
        for (const auto& bore : road.bores) {
            for (const auto& portal : bore.portals) {
                const Vector3& crown = portal.rim[portal.rim.size() / 2];
                if (std::hypot(crown.x - x, crown.z - z) < kPortalNear) out = std::min(out, fromRim(portal, x, z).away);
            }
        }
    }
    return out;
}

// ── the ground anywhere ─────────────────────────────────────────────────────

float Corridors::Impl::withoutTrails(float x, float z, const PortalSide& side, Streambed bed) const {

    const auto* around = refs(x, z);
    float h = around ? graded(x, z, *around, side) : land.at(x, z);
    if (streams.empty() || bed == Streambed::None || (side.road >= 0 && side.zone == Zone::Tunnel)) return h;
    const Channel c = channelAt(x, z, side, bed == Streambed::Bare);
    if (c.stream < 0) return h;

    // On a road's bed, and a metre beside it, the stream has no say: the bank is as steep there as it has to be.
    float share = 1.f;
    if (around) {
        for (const auto& ref : *around) {
            const Road& road = roads[ref.road];
            const auto& st = road.stations[ref.station];
            if (ref.corner >= 0 || st.bridge == 2) continue;
            const float dx = x - st.x, dz = z - st.z, a = std::abs(dx * st.tx + dz * st.tz) - road.step, l = std::abs(dz * st.tx - dx * st.tz) - st.bed;
            if (a > 1.f || l > 1.f) continue;
            float level;
            if (st.bridge == 1 && bridgeOver(x, z, level)) continue;
            share = std::min(share, smooth(0.f, 1.f, std::hypot(std::max(a, 0.f), std::max(l, 0.f))));
        }
    }
    float dug = softMin(h, c.height, 0.3f);
    if (bed == Streambed::Drawn) {
        dug -= kStreamSink * (1.f - smooth(0.5f * kStreamStrip, kStreamStrip, c.out));
        if (c.out < 0.f) dug -= 0.35f * std::max(c.top - c.height, 0.f);// as uneven as the bed is
    }
    return mix(h, dug, share);
}

float Corridors::Impl::graded(float x, float z, const std::vector<Ref>& all, const PortalSide& side) const {

    const float ground = land.at(x, z);
    const auto* around = &all;

    // Every station lets the ground rise from its bed by one slope and makes it fall no faster than by another.
    float top = kFar, bottom = -kFar;
    float topAway = 0, bottomAway = 0;

    struct OnRoad {
        int road = -1, station = 0;
        float away = kFar, nearest = kFar;
        float off = kFar;// from its asphalt, and by which corner of it, if one is nearer than the road
        int corner = -1;
    };
    std::array<OnRoad, 6> on{};
    float beyond = kFar, shoulder = 0;// outside the nearest asphalt, and how wide its shoulder is

    // Behind the legs of a tunnel's end the ground goes by the concrete's edge, and before them by the road.
    struct Own {
        float behind = 0;
        float top = kFar, bottom = -kFar, topAway = 0, bottomAway = 0;
        float roof = -kFar, roofAway = 0;// what has to lie over the crown
    };
    std::array<ByTunnel, 4> by;
    std::array<Own, 4> own;
    const int near = dug ? byTunnels(x, z, *around, side, by) : 0;
    for (int k = 0; k < near; ++k) {
        if (by[k].zone == Zone::Tunnel) continue;
        const Road& road = roads[by[k].road];
        for (const int p : road.stations[by[k].station].portal) {
            if (p < 0) continue;
            const TunnelShape& shape = road.bores[p / 2].shape;
            const float past = road.into(road.portal(p), by[k].foot.s) + shape.run;// the legs
            if (past < 0.2f && std::abs(by[k].foot.l) < shape.outer()) continue;// between them there is the road
            own[k].behind = std::max(own[k].behind, smooth(-kPortalLead, 0.f, past));
        }
    }

    // Under a bridge it is no higher than so much below that, and no road lies on it.
    std::array<ByBridge, 4> bridges;
    const int over = isBridged ? byBridges(x, z, *around, bridges) : 0;
    const auto isUnderBridge = [&](int road) { return std::any_of(bridges.begin(), bridges.begin() + over, [&](const ByBridge& b) { return b.road == road && b.over; }); };

    for (const auto& ref : *around) {
        const Road& road = roads[ref.road];
        const auto& st = road.stations[ref.station];
        const float dx = x - st.x, dz = z - st.z;
        float away, base, off;
        if (st.bridge == 2 && ref.corner < 0) continue;

        Own* of = nullptr;
        if (!road.bores.empty()) {
            int k = 0;
            while (k < near && by[k].road != ref.road) ++k;
            const bool isUnder = k < near && by[k].zone == Zone::Tunnel;
            if (k < near && !isUnder) of = &own[k];
            const float s = static_cast<float>(ref.station) * road.step;
            if (st.bore >= 0 && !(isUnder && road.apart(s, by[k].foot.s) < 4.f)) {
                // Over the tunnel the hill stays as it is, but no lower than so much over the crown.
                const TunnelShape& shape = road.bores[st.bore].shape;
                const float a = dx * st.tx + dz * st.tz, l = dz * st.tx - dx * st.tz, ac = std::clamp(a, -road.step, road.step);
                away = std::hypot(a - ac, std::max(std::abs(l) - shape.half, 0.f));
                if (away > st.reach + kSlopeEnd || isUnder) continue;
                float roof = shape.crown + TunnelShape::kCover;
                for (const int p : st.portal) {
                    if (p >= 0) roof = std::min(roof, shape.top + 0.5f * road.into(road.portal(p), s + ac));
                }
                if (const float down = st.h + st.grade * ac + roof - climb(away, margin); down > (of ? of->roof : bottom)) {
                    (of ? of->roof : bottom) = down;
                    (of ? of->roofAway : bottomAway) = away;
                }
                continue;
            }
            if (!isUnder && (road.tunnelAt(s) || (of && of->behind >= 1.f))) continue;
        }
        if (ref.corner < 0) {
            const float w = st.bed;
            const float a = dx * st.tx + dz * st.tz, l = dz * st.tx - dx * st.tz;
            const float ac = std::clamp(a, -road.step, road.step), lc = std::clamp(l, -w, w);
            away = std::hypot(a - ac, l - lc);
            if (away > st.reach + kSlopeEnd) continue;
            // Past an open end the ground comes up to the road as it does beside it.
            const bool end = !road.closed && (a < 0.f ? ref.station == 0 : ref.station + 1 == static_cast<int>(road.stations.size()));
            const float past = std::abs(a) - (end ? 0.f : road.step), side = std::abs(l) - road.half();
            off = past <= 0.f ? side : std::hypot(past, std::max(side, 0.f));
            if (off < beyond) {
                beyond = off;
                shoulder = road.options.shoulder;
            }
            base = st.grade * ac + mix(st.middle, lc < 0.f ? st.left : st.right, std::abs(lc) / w);
        } else {
            float nx, nz;
            const Corner& c = road.mouths[ref.corner / 2].corner[ref.corner % 2];
            away = cornerAway(road, c, margin, x, z, nx, nz);
            if (away == kFar) continue;
            const float inside = std::hypot(nx - c.x, nz - c.z);
            if (inside < c.r && inside > 1e-3f) {
                nx = c.x + (nx - c.x) * c.r / inside;
                nz = c.z + (nz - c.z) * c.r / inside;
            }
            base = surface(ref.road, footNear(road, ref.station, nx, nz), nx, nz) - bedDepth(c.r - inside, road.options.shoulder);
            off = c.r - std::hypot(x - c.x, z - c.z);
            if (off < beyond) {
                beyond = off;
                shoulder = road.options.shoulder;
            }
        }

        const float out = climb(away, margin);
        const float more = 4.f * std::max(away - st.reach, 0.f);// past the land it has nothing to hold on to
        const float clear = std::max(off - road.options.shoulder, 0.f);
        if (const float up = base + st.cut * out + more; up < (of ? of->top : top)) {
            (of ? of->top : top) = up;
            (of ? of->topAway : topAway) = clear;
        }
        if (const float down = base - st.fill * out - more; down > (of ? of->bottom : bottom)) {
            (of ? of->bottom : bottom) = down;
            (of ? of->bottomAway : bottomAway) = clear;
        }

        if (away < 1.f && !(over > 0 && isUnderBridge(ref.road))) {
            for (auto& o : on) {
                if (o.road != ref.road && o.road != -1) continue;
                o.road = ref.road;
                o.away = std::min(o.away, away);
                if (const float d = dx * dx + dz * dz; d < o.nearest) {
                    o.nearest = d;
                    o.station = ref.station;
                }
                if (off < o.off) {
                    o.off = off;
                    o.corner = ref.corner;
                }
                break;
            }
        }
    }

    for (int k = 0; k < near; ++k) {
        Own& of = own[k];
        const Road& road = roads[by[k].road];
        if (of.behind > 0.f) {
            Slopes rim{kFar, -kFar, kFar};
            for (const int p : road.stations[by[k].station].portal) {
                if (p < 0 || road.into(road.portal(p), by[k].foot.s) + road.bores[p / 2].shape.run < -kPortalLead) continue;
                const Slopes from = fromRim(road.portal(p), x, z);
                rim = {std::min(rim.top, from.top), std::max(rim.bottom, from.bottom), std::min(rim.away, from.away)};
            }
            constexpr float kFree = 30.f;// from the land, where neither has a say
            of.top = mix(std::min(of.top, ground + kFree), std::min(rim.top, ground + kFree), of.behind);
            of.bottom = mix(std::max(of.bottom, ground - kFree), std::max(rim.bottom, ground - kFree), of.behind);
            of.topAway = mix(of.topAway, rim.away, of.behind);
            of.bottomAway = mix(of.bottomAway, rim.away, of.behind);
        }
        if (const float roof = std::min(of.roof, of.top); roof > of.bottom) {// no higher than the bank by the concrete
            of.bottom = roof;
            of.bottomAway = of.roofAway;
        }
        if (of.top < top) {
            top = of.top;
            topAway = of.topAway;
        }
        if (of.bottom > bottom) {
            bottom = of.bottom;
            bottomAway = of.bottomAway;
        }
    }

    float h;
    if (top < bottom) {
        // Between two roads too near each other for these slopes: evenly from one to the other.
        const float sum = topAway + bottomAway;
        h = sum > 1e-4f ? (bottom * topAway + top * bottomAway) / sum : 0.5f * (top + bottom);
    } else {
        // The rims rounded, over more than one of the terrain's squares.
        const float round = std::min(std::max(0.6f, 1.2f * margin), top - bottom);
        h = softMax(softMin(ground, top, round), bottom, round);
    }
    for (int k = 0; k < over; ++k) h = std::min(h, bridges[k].most);
    // On the bed itself, exactly under the surface, and under the gravel, which is level with the asphalt's edge. Between
    // two roads evenly from the shoulder of one to that of the other; on the asphalt of both the later one's surface is
    // that of both.
    const auto shareOf = [&](const OnRoad& a, const OnRoad& b) {
        const float shoulderA = roads[a.road].options.shoulder, shoulderB = roads[b.road].options.shoulder;
        const float clearA = std::max(a.off - shoulderA, 0.f), clearB = std::max(b.off - shoulderB, 0.f);
        if (clearA + clearB > 0.f) return clearB / (clearA + clearB);
        if (a.off <= 0.f || b.off <= 0.f) return a.off <= 0.f && (b.off > 0.f || a.road > b.road) ? 1.f : 0.f;
        const float inA = (shoulderA - a.off) / a.off, inB = (shoulderB - b.off) / b.off;// how far in on the gravel
        return inA + inB > 0.f ? inA / (inA + inB) : 0.5f;
    };
    float sum = 0, level = 0, most = 0;
    for (const auto& o : on) {
        if (o.road < 0) break;
        const Road& road = roads[o.road];
        float share = 1.f - smooth(0.f, 1.f, o.away);
        most = std::max(most, share);
        for (const auto& other : on) {
            if (other.road < 0) break;
            if (other.road != o.road) share *= shareOf(o, other);
        }
        if (share <= 0.f) continue;
        float ex = x, ez = z;
        if (o.corner >= 0 && o.off > 0.f) {
            const Corner& c = road.mouths[o.corner / 2].corner[o.corner % 2];
            const float out = c.r / std::max(c.r - o.off, 1e-3f);
            ex = c.x + (x - c.x) * out;
            ez = c.z + (z - c.z) * out;
        }
        Foot f = footNear(road, o.station, ex, ez);
        if (const float over = f.l - std::clamp(f.l, -road.half(), road.half()); o.corner < 0 && over != 0.f) {
            const Frame e = road.frame(f.s);
            ex += e.tz * over;
            ez -= e.tx * over;
            f.l -= over;
        }
        if (f.past > 0.f) f.s = f.s <= 0.f ? -f.past : road.length + f.past;// past its end it goes on as it was
        level += share * (surface(o.road, f, ex, ez) - bedDepth(beyond, shoulder));
        sum += share;
    }
    return sum > 0.f ? mix(h, level / sum, most) : h;
}

float Corridors::Impl::roadDistance(float x, float z) const {

    float best = kFar;
    if (const auto* around = refs(x, z)) {
        for (const auto& ref : *around) best = std::min(best, away(ref, x, z, best));
    }
    return best;
}

bool Road::meetsItself(bool endsMeet) const {

    const int n = static_cast<int>(stations.size());
    const int apart = static_cast<int>(3.f * options.width / step) + 1;// along it, before being near counts
    for (int i = 0; i < n; ++i) {
        const int last = closed ? std::min(n, i + n - apart) : n;
        for (int j = i + apart; j < last;) {
            const float d = std::hypot(stations[i].x - stations[j].x, stations[i].z - stations[j].z) - options.width;
            if (d < 0.f && !(endsMeet && i + n - 1 - j < 2 * apart)) return true;
            j += 1 + static_cast<int>(std::max(d, 0.f) / step);
        }
    }
    return false;
}

bool Road::rings(float x, float z) const {

    if (!isRing()) return false;
    bool in = false;
    for (std::size_t i = 0, j = stations.size() - 1; i < stations.size(); j = i++) {
        const auto &a = stations[i], &b = stations[j];
        if ((a.z > z) != (b.z > z) && x < (b.x - a.x) * (z - a.z) / (b.z - a.z) + a.x) in = !in;
    }
    return in;
}

bool Corridors::Impl::blocks(float x, float z, float height) const {

    const bool tall = height > 1.5f;
    if (tall && std::any_of(roads.begin(), roads.end(), [&](const Road& r) { return r.rings(x, z); })) return true;
    if (const auto* around = refs(x, z)) {
        for (const auto& ref : *around) {
            const float free = tall ? roads[ref.road].options.clearing : 0.1f;
            if (away(ref, x, z, free) < free) return true;
        }
        if (tall && std::abs(heightAt(x, z) - land.at(x, z)) > 0.5f) return true;
        if (dug && (stepAway(x, z) < 0.35f || sideOf(x, z).zone == Zone::Tunnel)) return true;
    }
    if (const Channel c = streams.empty() ? Channel{} : channelAt(x, z); c.stream >= 0 && c.out < (tall ? std::max(streams[c.stream].options.clearing, 0.1f) : 0.1f)) return true;
    if (const Worn worn = trails.empty() ? Worn{} : wornAt(x, z); worn.out < kTrailMost && worn.out < (tall ? worn.clearing : 0.f)) return true;
    for (const auto& line : lines) {
        if (height <= line.options.undergrowth) continue;
        for (std::size_t i = 1; i < line.points.size(); ++i) {
            const auto &p = line.points[i - 1], &q = line.points[i];
            const float ux = q.x - p.x, uz = q.z - p.z;
            const float t = std::clamp(((x - p.x) * ux + (z - p.z) * uz) / std::max(ux * ux + uz * uz, 1e-6f), 0.f, 1.f);
            if (std::hypot(x - p.x - ux * t, z - p.z - uz * t) < line.options.clearing) return true;
        }
    }
    return false;
}

// ── poles ───────────────────────────────────────────────────────────────────

std::vector<Vector3> Corridors::Impl::poles(const PoleLine& line) const {

    const auto& o = line.options;
    const auto& points = line.points;
    std::vector<Vector3> out;

    // Clear of the roads and not inside a roundabout: along the line to the nearest place that is.
    const auto stand = [&](const Vector3& p, const Vector3& way, float most) {
        const auto ring = std::find_if(roads.begin(), roads.end(), [&](const Road& r) { return r.rings(p.x, p.z); });
        if (ring != roads.end()) most = std::max(most, 0.5f * ring->length);// out of it, whichever way the line goes
        Vector3 at = p;
        for (float d = 0.f; d <= most; d += 0.5f) {
            for (const float s : {d, -d}) {
                const Vector3 q = p + way * s;
                if (roadDistance(q.x, q.z) >= 1.f && trailDistance(q.x, q.z) >= 0.5f && (streams.empty() || channelAt(q.x, q.z).out >= 0.7f) && std::none_of(roads.begin(), roads.end(), [&](const Road& r) { return r.rings(q.x, q.z); })) {
                    at.copy(q);
                    at.y = heightAt(at.x, at.z);
                    return at;
                }
            }
        }
        at.y = heightAt(at.x, at.z);
        return at;
    };
    // Those that moved to the same side of a road are one.
    const auto add = [&](const Vector3& p) {
        if (out.empty() || std::hypot(p.x - out.back().x, p.z - out.back().z) > 4.f) out.push_back(p);
    };

    for (std::size_t leg = 1; leg < points.size(); ++leg) {
        Vector3 way = points[leg] - points[leg - 1];
        way.y = 0;
        const float run = way.length();
        way.multiplyScalar(1.f / run);
        if (leg == 1) add(stand(points[0], way, 0.4f * run));
        const int spans = std::max(1, static_cast<int>(std::ceil(run / std::max(o.spacing, 5.f) - 1e-3f)));
        for (int k = 1; k <= spans; ++k) {
            const Vector3 p = points[leg - 1] + way * (run * static_cast<float>(k) / static_cast<float>(spans));
            add(stand(p, way, 0.4f * run / static_cast<float>(spans)));
        }
    }

    // A pole more where the wires come too near the ground.
    for (std::size_t i = 1; i < out.size();) {
        const Vector3 a = out[i - 1], b = out[i];
        const float run = std::hypot(b.x - a.x, b.z - a.z);
        float worst = o.headroom, where = 0;
        if (run > 14.f) {
            const int steps = static_cast<int>(run / 2.f);
            for (int k = 1; k < steps; ++k) {
                const float t = static_cast<float>(k) / static_cast<float>(steps);
                const float wire = mix(a.y, b.y, t) + o.height - 0.4f - 4.f * o.sag * run * t * (1 - t);
                const float room = wire - heightAt(mix(a.x, b.x, t), mix(a.z, b.z, t));
                if (room < worst) {
                    worst = room;
                    where = t;
                }
            }
        }
        if (worst >= o.headroom || out.size() > 4000) {
            ++i;
            continue;
        }
        where = std::clamp(where, 7.f / run, 1.f - 7.f / run);
        const Vector3 way((b.x - a.x) / run, 0, (b.z - a.z) / run);
        const Vector3 p(mix(a.x, b.x, where), 0, mix(a.z, b.z, where));
        const Vector3 q = stand(p, way, 0.8f * run * std::min(where, 1.f - where));
        // Over a roundabout there is no place for one: the wires hang as low as they do.
        if (std::min(std::hypot(q.x - a.x, q.z - a.z), std::hypot(q.x - b.x, q.z - b.z)) < 4.f) ++i;
        else out.insert(out.begin() + static_cast<std::ptrdiff_t>(i), q);
    }
    return out;
}

// ── Corridors ───────────────────────────────────────────────────────────────

Corridors::Corridors(std::function<float(float, float)> height, float cell): pimpl_(std::make_unique<Impl>()) {

    if (!height) throw std::invalid_argument("Corridors: no height function");
    pimpl_->land.height = std::move(height);
    pimpl_->margin = 1.42f * std::max(cell, 0.f);
}

Corridors::Corridors(const Mesh& terrain): pimpl_(std::make_unique<Impl>()) {

    pimpl_->land = OldLand(terrain);
    pimpl_->margin = 1.42f * std::min(pimpl_->land.cell(), kFinest);// shape() sees to it
}

Corridors::~Corridors() = default;
Corridors::Corridors(Corridors&&) noexcept = default;
Corridors& Corridors::operator=(Corridors&&) noexcept = default;

int Corridors::addRoad(const std::vector<Vector3>& points, const RoadOptions& options) { return add(points, options, false, false); }

int Corridors::addWalkway(const std::vector<Vector3>& points, const WalkwayOptions& options) {

    RoadOptions o;
    o.width = std::max(options.width, 1.2f);
    o.shoulder = 0.25f;
    o.gravel = options.gravel;
    o.oneWay = false;
    o.wear = 0.f;// that of wheels
    o.junction = Junction::Driveway;
    o.cornerRadius = 2.f;
    o.guardrails = o.signs = false;
    o.maxGrade = options.maxGrade;
    o.minRadius = options.minRadius;
    o.crestRadius = 40.f;
    o.cutAngle = o.fillAngle = options.sideAngle;
    o.clearing = options.clearing;
    o.lowest = options.lowest;
    return add(points, o, true, options.crossings);
}

int Corridors::add(const std::vector<Vector3>& given, const RoadOptions& options, bool isWalkway, bool hasCrossings) {

    std::vector<Vector3> points;
    for (const auto& p : given) {
        if (points.empty() || std::hypot(p.x - points.back().x, p.z - points.back().z) > 0.05f) {
            points.emplace_back(p.x, 0.f, p.z);
        }
    }
    if (points.size() < 2) throw std::invalid_argument("Corridors: a road needs two points or more");
    for (const float v : {options.width, options.shoulder, options.wear, options.cornerRadius, options.maxGrade, options.minRadius,
                          options.crestRadius, options.cutAngle, options.fillAngle, options.clearing}) {
        if (!std::isfinite(v)) throw std::invalid_argument("Corridors: a road's width, shoulder, radii, grade and angles must be finite");
    }
    if (options.speedLimit < 20 || options.speedLimit > 130) throw std::invalid_argument("Corridors: the speed limit is not between 20 and 130 km/h");

    Road road;
    road.options = options;
    road.isWalkway = isWalkway;
    road.options.width = std::max(options.width, isWalkway ? 1.2f : 2.f);
    road.options.shoulder = std::max(options.shoulder, 0.f);
    road.options.maxGrade = std::max(options.maxGrade, 0.001f);
    road.options.crestRadius = std::max(options.crestRadius, 1.f);
    if (points.size() > 3 && std::hypot(points.front().x - points.back().x, points.front().z - points.back().z) < 0.05f) {
        points.pop_back();
        road.closed = true;
    }
    Impl::lay(road, points);
    if (road.meetsItself()) {
        throw std::invalid_argument("Corridors: a road runs into itself. End it there and add the rest as another road");
    }

    for (const auto& g : pimpl_->given) {
        const Road& other = g.line;
        if (std::abs(other.length - road.length) < 2.f && std::all_of(road.stations.begin(), road.stations.end(), [&](const Station& s) {
                Foot f;
                return Impl::footOn(other, s.x, s.z, f) && Impl::distance(f) < 1.f;
            })) {
            throw std::invalid_argument("Corridors: this road is there already");
        }
    }

    pimpl_->given.push_back({std::move(points), std::move(road), {}, hasCrossings, {}});
    pimpl_->stale = true;
    return static_cast<int>(pimpl_->given.size()) - 1;
}

void Corridors::addTunnel(int number, const Vector3& from, const Vector3& to, const TunnelOptions& options) {

    auto& tunnels = pimpl_->given.at(number).tunnels;
    for (const float v : {from.x, from.z, to.x, to.z, options.headroom, options.verge, options.concrete, options.wet, options.lampSpacing, options.lampIntensity}) {
        if (!std::isfinite(v)) throw std::invalid_argument("Corridors: a tunnel's places and measures must be finite");
    }
    for (const auto& place : {from, to}) {
        Foot f;
        if (!Impl::footOn(pimpl_->given[number].line, place.x, place.z, f) || f.past > 5.f) throw std::invalid_argument("Corridors: a tunnel's place is beyond the end of its road");
    }
    tunnels.push_back({from, to, options});
    pimpl_->stale = true;
}

std::vector<RoadTunnel> Corridors::tunnels() const {

    std::vector<RoadTunnel> out;
    const auto& roads = laid().roads;
    for (int r = 0; r < static_cast<int>(roads.size()); ++r) {
        for (const auto& bore : roads[r].bores) {
            RoadTunnel one;
            one.length = roads[r].on(bore.portals[0].s, bore.portals[1].s) + 2.f * bore.shape.run;
            for (const int end : {0, 1}) {
                const Portal& p = bore.portals[end];
                const Frame f = roads[r].frame(p.s - p.way * bore.shape.run);
                one.openings[end] = {f.x, f.h, f.z};
                one.inward[end] = {p.way * f.tx, 0.f, p.way * f.tz};
            }
            one.road = laid().ownerOf(r, one.openings[0].x, one.openings[0].z);
            out.push_back(one);
        }
    }
    return out;
}

void Corridors::addCrossing(int number, const Vector3& place) {

    auto& crossings = pimpl_->given.at(number).crossings;
    if (!std::isfinite(place.x) || !std::isfinite(place.z)) throw std::invalid_argument("Corridors: a crossing's place must be finite");
    crossings.push_back(place);
    pimpl_->stale = true;
}

const Corridors::Impl& Corridors::laid() const {

    if (pimpl_->stale) {
        const std::lock_guard lock(pimpl_->laying);
        if (pimpl_->stale) {
            try {
                pimpl_->layOut();
            } catch (...) {
                layAgain();
                throw;
            }
            pimpl_->stale = false;
        }
    }
    return *pimpl_;
}

void Corridors::layAgain() const {

    pimpl_->roads.clear();
    pimpl_->planned.clear();
    pimpl_->squares.clear();
    pimpl_->trodden = 0;
    pimpl_->kept.reset();
    pimpl_->stale = true;
}

int Corridors::addPoleLine(const std::vector<Vector3>& given, const PoleLineOptions& options) {

    PoleLine line;
    line.options = options;
    for (const auto& p : given) {
        if (line.points.empty() || std::hypot(p.x - line.points.back().x, p.z - line.points.back().z) > 1.f) {
            line.points.emplace_back(p.x, 0.f, p.z);
        }
    }
    if (line.points.size() < 2) throw std::invalid_argument("Corridors: a pole line needs two points or more");
    pimpl_->lines.push_back(std::move(line));
    return static_cast<int>(pimpl_->lines.size()) - 1;
}

std::vector<Vector3> Corridors::beside(int number, float offset, float spacing) const {

    const auto& parts = laid().parts.at(number);
    const auto& roads = laid().roads;
    float length = 0;
    for (const auto& p : parts) length += std::abs(p.s1 - p.s0);
    const int spans = std::max(1, static_cast<int>(std::lround(length / std::max(spacing, 1.f))));
    std::vector<Vector3> out;
    for (int i = 0; i < spans + (roads[parts[0].road].closed ? 0 : 1); ++i) {
        float s = length * static_cast<float>(i) / static_cast<float>(spans);
        std::size_t k = 0;
        for (; k + 1 < parts.size() && s > std::abs(parts[k].s1 - parts[k].s0); ++k) s -= std::abs(parts[k].s1 - parts[k].s0);
        const float way = parts[k].s1 < parts[k].s0 ? -1.f : 1.f;
        const Frame f = roads[parts[k].road].frame(parts[k].s0 + way * s);
        const float x = f.x - f.tz * way * offset, z = f.z + f.tx * way * offset;
        // Inside a tight bend it can come out on the next stretch of the road.
        if (std::any_of(parts.begin(), parts.end(), [&](const Impl::Part& p) {
                Foot at;
                return laid().foot(p.road, x, z, at) && Impl::distance(at) < 0.9f * std::abs(offset);
            })) continue;
        out.emplace_back(x, laid().heightAt(x, z), z);
    }
    return out;
}

std::vector<Vector3> Corridors::centreline(int number) const {

    std::vector<Vector3> out;
    for (const auto& part : laid().parts.at(number)) {
        const Road& road = laid().roads[part.road];
        const int n = std::max(1, static_cast<int>(std::lround(std::abs(part.s1 - part.s0) / road.step)));
        for (int i = out.empty() ? 0 : 1; i < n + (road.closed ? 0 : 1); ++i) {
            const float s = mix(part.s0, part.s1, static_cast<float>(i) / static_cast<float>(n));
            const Frame f = road.frame(s);
            out.emplace_back(f.x, laid().surface(part.road, {s, 0, 0}, f.x, f.z), f.z);
        }
    }
    return out;
}

std::vector<Vector3> Corridors::poles(int line) const { return laid().poles(laid().lines.at(line)); }

float Corridors::heightAt(float x, float z) const { return laid().heightAt(x, z); }

bool Corridors::blocks(float x, float z, float height) const { return laid().blocks(x, z, height); }

void Corridors::paint(std::vector<unsigned char>& albedo, int size, float worldSize) const {

    if (size < 1 || albedo.size() != static_cast<std::size_t>(size) * size * 4) {
        throw std::invalid_argument("Corridors: the albedo map is not size x size texels of four bytes");
    }
    const auto wave = [](float x, float z, unsigned int seed) {
        const int ix = static_cast<int>(std::floor(x)), iz = static_cast<int>(std::floor(z));
        const float u = smooth(0.f, 1.f, x - static_cast<float>(ix)), v = smooth(0.f, 1.f, z - static_cast<float>(iz));
        return mix(mix(noise::hash2(ix, iz, seed), noise::hash2(ix + 1, iz, seed), u),
                   mix(noise::hash2(ix, iz + 1, seed), noise::hash2(ix + 1, iz + 1, seed), u), v);
    };
    // How far off the nearest gravel is. No wheel throws it out from a walkway.
    const auto toGravel = [&](float x, float z) {
        float best = 10.f;
        if (const auto* around = laid().refs(x, z)) {
            for (const auto& ref : *around) best = std::min(best, laid().away(ref, x, z, best) + (laid().roads[ref.road].isWalkway ? 0.7f : 0.f));
        }
        return best;
    };
    // Square by square along the roads. The ground is measured every metre and read off between.
    std::vector<std::pair<int, int>> squares;
    for (const auto& [key, refs] : laid().squares) squares.emplace_back(static_cast<int>(key >> 32), static_cast<int>(static_cast<std::uint32_t>(key)));
    const float texel = worldSize / static_cast<float>(size);
    ThreadPool::shared().parallelFor(0, static_cast<int>(squares.size()), [&](int n) {
        constexpr int kSide = static_cast<int>(kSquare) + 1;
        const float x0 = static_cast<float>(squares[n].first) * kSquare, z0 = static_cast<float>(squares[n].second) * kSquare;
        // The texels whose middles are in it. Rows run against z, as PlaneGeometry's v does.
        const auto first = [&](float v) { return std::clamp(static_cast<int>(std::ceil((v + 0.5f * worldSize) / texel - 0.5f)), 0, size); };
        const int c0 = first(x0), c1 = first(x0 + kSquare), r0 = first(z0), r1 = first(z0 + kSquare);
        if (c0 >= c1 || r0 >= r1) return;

        struct Spot {
            float away, h, moved, rise;
            float bare;// how much earth and rock may show: by a tunnel's opening what grew on the hill was laid back
        };
        std::array<Spot, kSide * kSide> spots;
        bool any = false;
        for (int j = 0; j < kSide; ++j) {
            for (int i = 0; i < kSide; ++i) {
                const float x = x0 + static_cast<float>(i), z = z0 + static_cast<float>(j);
                auto& s = spots[j * kSide + i];
                s.away = toGravel(x, z);
                s.h = laid().channelAt(x, z).stream < 0 ? laid().heightAt(x, z) : laid().withoutTrails(x, z, laid().sideOf(x, z), Streambed::None);// no one dug the stream
                s.moved = std::abs(s.h - laid().land.at(x, z));
                s.bare = smooth(12.f, 26.f, laid().rimAway(x, z));
                any |= s.away < 3.f || s.moved > 0.25f;
            }
        }
        if (!any) return;
        for (int j = 0; j < kSide; ++j) {
            for (int i = 0; i < kSide; ++i) {
                auto& s = spots[j * kSide + i];
                if (s.bare < 1.f) {// there may be a step beside it, which is no slope
                    const float x = x0 + static_cast<float>(i), z = z0 + static_cast<float>(j);
                    const Vector3 n = laid().facingAt(x, z, laid().sideOf(x, z));
                    s.rise = std::hypot(n.x, n.z) / n.y;
                    continue;
                }
                const int ia = std::max(i - 1, 0), ib = std::min(i + 1, kSide - 1), ja = std::max(j - 1, 0), jb = std::min(j + 1, kSide - 1);
                s.rise = std::hypot((spots[j * kSide + ib].h - spots[j * kSide + ia].h) / static_cast<float>(ib - ia),
                                    (spots[jb * kSide + i].h - spots[ja * kSide + i].h) / static_cast<float>(jb - ja));
            }
        }

        for (int r = r0; r < r1; ++r) {
            const float z = (static_cast<float>(r) + 0.5f) * texel - 0.5f * worldSize;
            for (int column = c0; column < c1; ++column) {
                const float x = (static_cast<float>(column) + 0.5f) * texel - 0.5f * worldSize;
                const float fx = std::clamp(x - x0, 0.f, kSquare), fz = std::clamp(z - z0, 0.f, kSquare);
                const int i = std::min(static_cast<int>(fx), kSide - 2), j = std::min(static_cast<int>(fz), kSide - 2);
                const Spot* s = &spots[j * kSide + i];
                const auto read = [&](float Spot::* of) {
                    const float u = fx - static_cast<float>(i), v = fz - static_cast<float>(j);
                    return mix(mix(s[0].*of, s[1].*of, u), mix(s[kSide].*of, s[kSide + 1].*of, u), v);
                };
                const float away = read(&Spot::away), moved = read(&Spot::moved), rise = read(&Spot::rise), bare = read(&Spot::bare);
                if (away > 2.f && moved < 0.25f) continue;
                const float broad = wave(x / 7.f, z / 7.f, 3u), mid = wave(x / 1.7f, z / 1.7f, 5u), fine = wave(x / 0.35f, z / 0.35f, 7u);

                std::array<float, 3> c{};
                unsigned char* px = &albedo[(static_cast<std::size_t>(size - 1 - r) * size + column) * 4];
                for (int k = 0; k < 3; ++k) c[k] = static_cast<float>(px[k]) / 255.f;
                const auto lay = [&](const std::array<float, 3>& with, float share) {
                    for (int k = 0; k < 3; ++k) c[k] = mix(c[k], with[k] * (0.86f + 0.28f * fine), std::clamp(share, 0.f, 1.f));
                };
                // Earth that was moved shows through what has grown on it since, more where it is steep; bare rock on
                // the steepest cuts; and gravel that has strayed from the road.
                lay({0.40f, 0.34f, 0.25f}, (0.25f + 0.75f * bare) * smooth(0.25f, 1.2f, moved) * (0.25f + 0.55f * smooth(0.25f, 0.8f, rise)) * smooth(0.38f, 0.58f, 0.35f * (broad + mid) + 0.3f * fine) * 1.5f);
                lay({0.42f, 0.40f, 0.38f}, bare * smooth(0.85f, 1.15f, rise + 0.3f * (mid - 0.5f)) * smooth(0.5f, 1.5f, moved));
                lay(kGravel, 1.f - smooth(0.3f, 1.1f, away + 0.35f * (mid - 0.5f) + 0.25f * (fine - 0.5f)));
                for (int k = 0; k < 3; ++k) px[k] = noise::toByte(c[k]);
            }
        }
    });

    // The trails, whose squares are smaller: earth with needles and leaves on it, thinning out into what grows beside it.
    squares.clear();
    for (const auto& [key, refs] : laid().trailSquares) squares.emplace_back(static_cast<int>(key >> 32), static_cast<int>(static_cast<std::uint32_t>(key)));
    ThreadPool::shared().parallelFor(0, static_cast<int>(squares.size()), [&](int n) {
        const float x0 = static_cast<float>(squares[n].first) * kTrailSquare, z0 = static_cast<float>(squares[n].second) * kTrailSquare;
        const auto first = [&](float v) { return std::clamp(static_cast<int>(std::ceil((v + 0.5f * worldSize) / texel - 0.5f)), 0, size); };
        for (int r = first(z0); r < first(z0 + kTrailSquare); ++r) {
            const float z = (static_cast<float>(r) + 0.5f) * texel - 0.5f * worldSize;
            for (int column = first(x0); column < first(x0 + kTrailSquare); ++column) {
                const float x = (static_cast<float>(column) + 0.5f) * texel - 0.5f * worldSize;
                const auto worn = laid().wornAt(x, z);
                if (worn.out > 1.f) continue;
                const float mid = wave(x / 0.9f, z / 0.9f, 15u), fine = wave(x / 0.25f, z / 0.25f, 17u);
                const float share = worn.share * (1.f - smooth(0.f, 0.5f, worn.out + 0.35f * (mid - 0.5f) + 0.25f * (fine - 0.5f)));
                unsigned char* px = &albedo[(static_cast<std::size_t>(size - 1 - r) * size + column) * 4];
                for (int k = 0; k < 3; ++k) {
                    const float c = static_cast<float>(px[k]) / 255.f;
                    px[k] = noise::toByte(mix(c, kSoil[k] * (0.88f + 0.24f * fine), share));
                }
            }
        }
    });

    // The streams: gravel in the bed and what a flood has thrown up beside it, dark where it is wet.
    squares.clear();
    for (const auto& [key, refs] : laid().streamSquares) squares.emplace_back(static_cast<int>(key >> 32), static_cast<int>(static_cast<std::uint32_t>(key)));
    ThreadPool::shared().parallelFor(0, static_cast<int>(squares.size()), [&](int n) {
        const float x0 = static_cast<float>(squares[n].first) * kTrailSquare, z0 = static_cast<float>(squares[n].second) * kTrailSquare;
        const auto first = [&](float v) { return std::clamp(static_cast<int>(std::ceil((v + 0.5f * worldSize) / texel - 0.5f)), 0, size); };
        for (int r = first(z0); r < first(z0 + kTrailSquare); ++r) {
            const float z = (static_cast<float>(r) + 0.5f) * texel - 0.5f * worldSize;
            for (int column = first(x0); column < first(x0 + kTrailSquare); ++column) {
                const float x = (static_cast<float>(column) + 0.5f) * texel - 0.5f * worldSize;
                const auto c = laid().channelAt(x, z);
                if (c.stream < 0 || c.out > 3.f) continue;
                const float mid = wave(x / 0.9f, z / 0.9f, 25u), fine = wave(x / 0.25f, z / 0.25f, 27u), broad = wave(x / 5.f, z / 5.f, 29u);
                float level;
                const bool isUnder = c.out > 0.f && laid().bridgeOver(x, z, level);// stones up to the abutments, as nothing grows there
                const float out = c.out + 0.7f * (mid - 0.5f) + 0.3f * (fine - 0.5f), up = c.height - c.top + 0.12f * (mid - 0.5f) + 0.1f * (fine - 0.5f);
                // Pebbles lie no higher than a flood takes them, and stay on no steep bank: that is earth, with roots in it.
                const float low = 1.f - smooth(0.14f, 0.30f, up), gravel = isUnder ? 1.f - smooth(2.f, 3.f, c.out) : low * (1.f - smooth(0.35f, 0.75f + 0.8f * broad, out)), damp = isUnder ? 0.f : 1.f - smooth(0.4f, 2.6f, out);
                const float bare = isUnder ? 0.f : (1.f - low) * smooth(0.55f, 0.85f, c.height > c.top ? (c.height - c.top) / std::max(c.out, 0.05f) : 0.f) * (1.f - smooth(0.7f, 1.3f, out));
                const float wet = mix(0.62f, 1.f, smooth(-0.05f, 0.25f, c.out));
                unsigned char* px = &albedo[(static_cast<std::size_t>(size - 1 - r) * size + column) * 4];
                constexpr std::array<float, 3> kPebbles{0.375f, 0.345f, 0.290f}, kDamp{0.72f, 0.82f, 0.70f};
                for (int k = 0; k < 3; ++k) {
                    float now = static_cast<float>(px[k]) / 255.f * mix(1.f, kDamp[k], damp);
                    now = mix(now, kSoil[k] * (0.8f + 0.3f * fine), 0.75f * bare);
                    px[k] = noise::toByte(mix(now, kPebbles[k] * wet * (0.82f + 0.36f * fine), gravel));
                }
            }
        }
    });
}

std::size_t Corridors::clear(std::vector<Matrix4>& places, float height) const {

    const std::size_t before = places.size();
    std::erase_if(places, [&](Matrix4& m) {
        auto& e = m.elements;
        if (laid().blocks(e[12], e[14], height * std::hypot(e[4], e[5], e[6]))) return true;
        e[13] += laid().heightAt(e[12], e[14]) - laid().land.at(e[12], e[14]);
        return false;
    });
    return before - places.size();
}

std::size_t Corridors::clear(Object3D& plants) const {

    plants.updateWorldMatrix(true, true);

    struct Place {
        float x = 0, z = 0, height = 0;
        bool gone = false;
    };
    // By where it stands, to 5 cm: the parts of one plant and its levels of detail stand at one place.
    std::unordered_map<std::int64_t, Place> places;
    const auto keyOf = [](const Matrix4& m) {
        const auto x = static_cast<int>(std::lround(m.elements[12] * 20.f)), z = static_cast<int>(std::lround(m.elements[14] * 20.f));
        return squareKey(x, z);
    };

    const auto note = [&](const Matrix4& m, float tall) {
        const auto& e = m.elements;
        auto& place = places[keyOf(m)];
        place.x = e[12];
        place.z = e[14];
        place.height = std::max(place.height, tall * std::hypot(e[4], e[5], e[6]));
    };
    const auto heightOf = [](BufferGeometry& geometry) {
        if (!geometry.boundingBox) geometry.computeBoundingBox();
        return geometry.boundingBox->max().y;
    };

    // A stand's meshes hold what the camera sees of it: it is its places that go.
    std::vector<vegetation::Stand*> stands;
    std::unordered_set<const Object3D*> theirs;
    plants.traverseType<vegetation::Stand>([&](vegetation::Stand& stand) {
        stands.push_back(&stand);
        stand.traverseType<InstancedMesh>([&](InstancedMesh& mesh) { theirs.insert(&mesh); });
        float tall = 0.f;
        for (const auto& form : stand.forms()) {
            for (const auto& part : {form.trunk, form.foliage}) {
                if (part) tall = std::max(tall, heightOf(*part));
            }
        }
        for (const auto& place : stand.places()) note(Matrix4().multiplyMatrices(*stand.matrixWorld, place), tall);
    });

    std::vector<InstancedMesh*> meshes;
    plants.traverseType<InstancedMesh>([&](InstancedMesh& mesh) {
        const auto geometry = mesh.geometry();
        if (!geometry || mesh.count() == 0 || theirs.contains(&mesh)) return;
        meshes.push_back(&mesh);
        const float tall = heightOf(*geometry);
        Matrix4 m;
        for (std::size_t i = 0; i < mesh.count(); ++i) {
            mesh.getMatrixAt(i, m);
            note(m.premultiply(*mesh.matrixWorld), tall);
        }
    });

    std::size_t gone = 0;
    for (auto& [key, place] : places) {
        place.gone = laid().blocks(place.x, place.z, place.height);
        gone += place.gone;
    }

    const auto stays = [&](Matrix4& m) {
        const auto& place = places[keyOf(m)];
        if (!place.gone) m.elements[13] += laid().heightAt(place.x, place.z) - laid().land.at(place.x, place.z);
        return !place.gone;
    };
    for (auto* stand : stands) {
        const Matrix4 back = Matrix4(*stand->matrixWorld).invert();
        std::vector<Matrix4> kept;
        std::vector<Color> colours;
        for (std::size_t i = 0; i < stand->places().size(); ++i) {
            Matrix4 m = stand->places()[i];
            if (!stays(m.premultiply(*stand->matrixWorld))) continue;
            kept.push_back(m.premultiply(back));
            if (!stand->colors().empty()) colours.push_back(stand->colors()[i]);
        }
        stand->plant(std::move(kept), std::move(colours));
    }
    for (auto* mesh : meshes) {
        Matrix4 back = *mesh->matrixWorld;
        back.invert();
        std::size_t kept = 0;
        Matrix4 m;
        Color colour;
        for (std::size_t i = 0; i < mesh->count(); ++i) {
            mesh->getMatrixAt(i, m);
            m.premultiply(*mesh->matrixWorld);
            if (!stays(m)) continue;
            m.premultiply(back);
            mesh->setMatrixAt(kept, m);
            if (mesh->instanceColor() && kept != i) {
                mesh->getColorAt(i, colour);
                mesh->setColorAt(kept, colour);
            }
            if (mesh->instanceFade() && kept != i) mesh->setFadeAt(kept, mesh->getFadeAt(i), mesh->getFadeComplementAt(i));
            ++kept;
        }
        mesh->instanceMatrix()->needsUpdate();
        if (mesh->instanceColor()) mesh->instanceColor()->needsUpdate();
        if (kept == 0 && mesh->parent) {
            mesh->removeFromParent();
            continue;
        }
        mesh->setCount(kept);
        mesh->computeBoundingBox();
        mesh->computeBoundingSphere();
    }
    return gone;
}

std::shared_ptr<Group> Corridors::build() const { return laid().build(); }
