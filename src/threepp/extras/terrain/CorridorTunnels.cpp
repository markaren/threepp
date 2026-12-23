// What a tunnel asks of its road: an even line through the hill, openings where there is enough of the hill over it, and
// no other road in its way.
//
// A road is drawn through points and may wind between them. In a tunnel one sees no further round a bend than the wall
// lets one, and coming in from daylight hardly that. So the road runs straight there or in one even bend, from some way
// before the one opening to as far behind the other, and the bend is so wide that one can stop within what one sees of it.

#include "CorridorsImpl.hpp"

#include "threepp/math/MathUtils.hpp"

#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    constexpr float kFar = 1e6f;
    constexpr float kTunnelLeast = 15.f;

    // ── the line through it ─────────────────────────────────────────────────

    double dot(const MapPoint& a, const MapPoint& b) { return a.x * b.x + a.z * b.z; }
    double cross(const MapPoint& a, const MapPoint& b) { return a.x * b.z - a.z * b.x; }// above 0: b is to the right of a

    MapPoint turned(const MapPoint& way, double right) {
        const double c = std::cos(right), s = std::sin(right);
        return {way.x * c - way.z * s, way.z * c + way.x * s};
    }

    // A line that bends the same all along: where it begins, which way it goes there, and by how much it turns for each
    // metre, above 0 to the right. Also a place on any other line.
    struct Bend {
        MapPoint at, way;
        double turn = 0;

        [[nodiscard]] Bend on(double s) const {
            const double half = 0.5 * s * turn, chord = std::abs(half) < 1e-9 ? s : s * std::sin(half) / half;
            return {at + turned(way, half) * chord, turned(way, 2.0 * half), turn};
        }
        [[nodiscard]] Bend back() const { return {at, way * -1.0, -turn}; }
        // How far along it is nearest to a place: about so far, give or take `most`.
        [[nodiscard]] double nearest(const MapPoint& p, double about, double most) const {
            double s = about;
            for (int i = 0; i < 8; ++i) {
                const Bend b = on(s);
                s = std::clamp(s + dot(p - b.at, b.way), about - most, about + most);
            }
            return s;
        }
    };

    // From one place to another in a sweep that sets out and arrives as they do, turning as much as they do there.
    class Sweep {

    public:
        Sweep(const Bend& from, const Bend& to): length_((to.at - from.at).length()) {
            const MapPoint d = to.at - from.at, n0 = turned(from.way, 0.5 * math::PI), n1 = turned(to.way, 0.5 * math::PI);
            for (int round = 0; round < 3; ++round) {
                const MapPoint v0 = from.way * length_, v1 = to.way * length_;
                const MapPoint a0 = n0 * (from.turn * length_ * length_), a1 = n1 * (to.turn * length_ * length_);
                c_ = {from.at, v0, a0 * 0.5, d * 10.0 - v0 * 6.0 - v1 * 4.0 - a0 * 1.5 + a1 * 0.5,
                      d * -15.0 + v0 * 8.0 + v1 * 7.0 + a0 * 1.5 - a1, d * 6.0 - v0 * 3.0 - v1 * 3.0 - a0 * 0.5 + a1 * 0.5};
                length_ = 0;
                for (int k = 0; k < kParts; ++k) length_ += (at((k + 1.0) / kParts) - at(static_cast<double>(k) / kParts)).length();
            }
        }

        [[nodiscard]] double length() const { return length_; }

        [[nodiscard]] MapPoint at(double t) const {
            MapPoint p = c_[5];
            for (int k = 4; k >= 0; --k) p = p * t + c_[k];
            return p;
        }

        // The most it turns anywhere, for each metre.
        [[nodiscard]] double sharpest() const {
            double most = 0;
            for (int i = 0; i <= kParts; ++i) {
                const double t = static_cast<double>(i) / kParts;
                MapPoint v = c_[5] * 5.0, a = c_[5] * 20.0;
                for (int k = 4; k >= 1; --k) v = v * t + c_[k] * k;
                for (int k = 4; k >= 2; --k) a = a * t + c_[k] * (k * (k - 1));
                most = std::max(most, std::abs(cross(v, a)) / std::max(std::pow(dot(v, v), 1.5), 1e-12));
            }
            return most;
        }

    private:
        static constexpr int kParts = 32;
        std::array<MapPoint, 6> c_{};
        double length_;
    };

    // How far one gets, in metres, before one stands: two seconds, and then the brakes on a wet road. About what the
    // Norwegian road authority's handbook N100 has for its roads.
    double stopping(double speed) { return speed / 1.8 + speed * speed / (254.0 * (0.23 + 12.4 / speed)); }

}// namespace

// By the same authority's handbooks N500 and V120. For two thirds of the way it takes to stop, inside and outside, the bend
// at an opening stays the same. And from the middle of the lane on the inside of it one sees past the wall as far as it
// takes to stop.
Even threepp::terrain::evenFor(const RoadOptions& road, const TunnelOptions& tunnel, const std::array<Vector3, 2>& places) {

    constexpr double kMore = 3.0;// for openings that come to lie a little further out
    const double far = stopping(road.speedLimit);
    const float lane = road.width < 5.5f ? 0.f : 0.25f * road.width;
    const double room = std::max(TunnelShape(road.width, tunnel).side(1.1f) - lane, 1.f);// at the height of the eyes
    return {{{{places[0].x, places[0].z}, {places[1].x, places[1].z}}}, far * 2.0 / 3.0 + kMore, far * far / (8.0 * room)};
}

MapLine threepp::terrain::evened(const MapLine& line, bool closed, const std::vector<Even>& asked, double own, double sharpest, const std::array<bool, 2>& isBound) {

    constexpr double kEnd = 15.0;// a road's own, not before a tunnel
    const int n = static_cast<int>(line.size());
    double length = 0;
    for (int i = 1; i < n; ++i) length += (line[i] - line[i - 1]).length();
    const double step = length / (n - 1);
    const auto pointsIn = [&](double metres) { return static_cast<int>(std::ceil(metres / step)); };
    const auto at = [&](int i) -> const MapPoint& { return line[closed ? ((i % n) + n) % n : std::clamp(i, 0, n - 1)]; };

    // From one point of the line to another, with the first opening and the last one in between; round a circuit they go on
    // past the last point.
    struct Part {
        int from, first, last, to;
        double lead, radius;
        std::array<MapPoint, 2> openings;
    };
    std::vector<Part> parts;
    for (const auto& e : asked) {
        std::array<int, 2> place{};
        std::array<MapPoint, 2> openings = e.places;
        std::array<double, 2> out = e.out;
        for (const int end : {0, 1}) {
            double nearest = std::numeric_limits<double>::max();
            for (int i = 0; i < n; ++i) {
                if (const double d = (line[i] - e.places[end]).length(); d < nearest) nearest = d, place[end] = i;
            }
        }
        if (place[0] > place[1]) {
            if (closed) place[1] += n;
            else std::swap(place[0], place[1]), std::swap(openings[0], openings[1]), std::swap(out[0], out[1]);
        }
        if (place[1] - place[0] < pointsIn(5.0)) throw std::invalid_argument("Corridors: a tunnel needs a stretch of road between its two places");
        parts.push_back({place[0] - pointsIn(e.lead + out[0]), place[0], place[1], place[1] + pointsIn(e.lead + out[1]), e.lead, e.radius, openings});
    }
    std::sort(parts.begin(), parts.end(), [](const Part& a, const Part& b) { return a.from < b.from; });

    // Two of them with little between share one bend. But not the only two on a circuit if there is little between them on
    // both sides.
    const auto gap = [&](std::size_t k) { return (k + 1 < parts.size() ? parts[k + 1].from : parts[0].from + n) - parts[k].to; };
    const auto isLittle = [&](std::size_t k) { return gap(k) < pointsIn(2.0 * parts[k].lead); };
    for (std::size_t k = 0; parts.size() > 1 && k < parts.size() - (closed ? 0 : 1);) {
        if (!isLittle(k) || (closed && parts.size() == 2 && isLittle(1 - k))) {
            ++k;
            continue;
        }
        const bool isRound = k + 1 == parts.size();
        const Part next = parts[isRound ? 0 : k + 1];
        if (const int its = next.last + (isRound ? n : 0); its > parts[k].last) parts[k].last = its, parts[k].openings[1] = next.openings[1];
        parts[k].to = std::max(parts[k].to, next.to + (isRound ? n : 0));
        parts[k].lead = std::max(parts[k].lead, next.lead);
        parts[k].radius = std::max(parts[k].radius, next.radius);
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(isRound ? 0 : k + 1));
        if (isRound) --k;
    }
    if (closed) {
        for (std::size_t k = 0; k < parts.size(); ++k) {
            if (gap(k) < 10) throw std::invalid_argument("Corridors: a circuit is too short to run evenly through its tunnel");
        }
    } else {
        // Near its end, evenly up to that. One that goes on as another road does turns into that before it.
        const int most = pointsIn(kEnd), end = n - 1;
        auto &a = parts.front(), &b = parts.back();
        if (isBound[0]) a.from = std::clamp(a.from, std::min(most, a.first), a.first);
        else if (a.from < most) a.from = a.first = 0;
        if (isBound[1]) b.to = std::clamp(b.to, b.last, std::max(end - most, b.last));
        else if (b.to > end - most) b.to = b.last = end;
        if (b.last - a.first < 8) throw std::invalid_argument("Corridors: a road is too short to run evenly through its tunnel");
    }

    // The line as it was drawn, seen from one of its points.
    const auto drawn = [&](int i) {
        constexpr int kBy = 3;
        const MapPoint a = at(i - kBy), b = at(i), c = at(i + kBy);
        const MapPoint way = (c - a) * (1.0 / (c - a).length()), out = c - b, in = b - a;
        const bool isEnd = !closed && (i < kBy || i > n - 1 - kBy);
        return Bend{b, way, isEnd ? 0.0 : 2.0 * cross(in, out) / (in.length() * out.length() * (c - a).length())};
    };
    // How little a way pleases: it turns sharply, or it is long and strays from what was drawn all the time.
    const auto cost = [&](const Sweep& way, const Part& part) {
        const double sharp = way.sharpest();
        return sharp * std::max(part.radius, 120.0) + way.length() / std::max(1.5 * part.lead, 60.0) + 50.0 * std::max(sharp * own - 1.0, 0.0);
    };
    // From where an even part ends back on to the line, which `ahead` gives so many points on. Up to the road's own end if
    // need be, to which it may come another way than it was drawn.
    struct Return {
        std::optional<Sweep> way;
        int points = 0;
        double cost = 0;
    };
    const auto returned = [&](const Bend& from, const Part& part, int room, bool isEnd, bool isKept, int apart, const auto& ahead) {
        Return out;
        if (room <= 0) return out;
        const auto consider = [&](int points, const Bend& to, double turn) {
            const Sweep way(from, to);
            const double its = cost(way, part) + 2.0 * turn;
            if (!out.way || its < out.cost) out = {way, points, its};
        };
        for (int points = 4; points < std::min(room, pointsIn(8.0 * std::max(part.lead, 40.0))); points += apart) consider(points, ahead(points), 0.0);
        const Bend last = ahead(room);
        for (const double turn : {0.0, 0.15, 0.3, 0.45, 0.6}) {
            if (turn > 0.0 && (!isEnd || isKept)) break;
            for (const double sign : {1.0, -1.0}) consider(room, {last.at, turned(last.way, sign * turn), last.turn}, turn);
        }
        return out;
    };

    // Evenly from one opening to the other, and on at both ends.
    struct Through {
        Bend bend;
        double from = 0, to = 0;// along it
    };
    const auto before = [&](std::size_t k, const Through& t, int apart) {
        const bool isFirst = !closed && k == 0;
        const int room = isFirst ? parts[0].from : gap((k + parts.size() - 1) % parts.size()) / 2;
        return returned(t.bend.on(t.from).back(), parts[k], room, isFirst, isBound[0], apart, [&](int i) { return drawn(parts[k].from - i).back(); });
    };
    const auto behind = [&](std::size_t k, const Through& t, int apart) {
        const bool isLast = !closed && k + 1 == parts.size();
        const int room = isLast ? n - 1 - parts[k].to : gap(k) / 2;
        return returned(t.bend.on(t.to), parts[k], room, isLast, isBound[1], apart, [&](int i) { return drawn(parts[k].to + i); });
    };
    // So that the way there and on is the easiest, with the openings not far from where they were drawn. To choose are half
    // of the angle that it turns from one to the other, and how far to the right of them both are.
    std::vector<Through> through(parts.size());
    for (std::size_t k = 0; k < parts.size(); ++k) {
        const Part& part = parts[k];
        const MapPoint a = at(part.first), b = at(part.last);
        const MapPoint right = turned((b - a) * (1.0 / std::max((b - a).length(), 1e-3)), 0.5 * math::PI);
        const std::array<bool, 3> isFree{true, closed || part.first > 0, closed || part.last < n - 1};
        using Choice = std::array<double, 3>;
        const auto lengthOf = [&](const Choice& c) {
            const double chord = (b + right * c[2] - a - right * c[1]).length();
            return std::abs(c[0]) < 1e-9 ? chord : chord * c[0] / std::sin(c[0]);
        };
        const auto made = [&](const Choice& c) {
            const MapPoint p = a + right * c[1], d = b + right * c[2] - p;
            const double length = lengthOf(c);
            Through t{{p, turned(d * (1.0 / std::max(d.length(), 1e-3)), -c[0]), 2.0 * c[0] / length}, 0.0, length};
            // The openings are on it, and not always beside where they were on the line as it was drawn.
            if (isFree[1]) t.from = t.bend.nearest(part.openings[0], 0.0, part.lead) - (part.first - part.from) * step;
            if (isFree[2]) t.to = t.bend.nearest(part.openings[1], length, part.lead) + (part.to - part.last) * step;
            if (!closed) {
                t.from = std::max(t.from, std::min(kEnd - part.first * step, 0.0));
                t.to = std::min(t.to, length + std::max((n - 1 - part.last) * step - kEnd, 0.0));
            }
            return t;
        };
        Choice best{};
        double least = std::numeric_limits<double>::max();
        const auto consider = [&](const Choice& c) {
            const double turn = 2.0 * std::abs(c[0]) * part.radius / std::max(lengthOf(c), 1e-3);// a share of the most it may
            if (std::abs(c[0]) > 3.0 || turn > 1.0) return false;
            const Through t = made(c);
            const double its = before(k, t, 8).cost + behind(k, t, 8).cost + 0.3 * turn + 0.01 * (c[1] * c[1] + c[2] * c[2]);
            if (its >= least - 1e-6) return false;
            best = c;
            least = its;
            return true;
        };
        double drawnTurn = 0;// in all
        for (int i = part.first; i < part.last; ++i) {
            const MapPoint in = at(i) - at(i - 1), out = at(i + 1) - at(i);
            drawnTurn += std::atan2(cross(in, out), dot(in, out));
        }
        for (const double share : {0.0, 0.25, 0.5, 0.75, 1.0}) consider({0.5 * share * drawnTurn, 0.0, 0.0});
        for (double share = 1.0; share > 0.1; share *= 0.5) {
            const Choice by{0.125 * share * (part.last - part.first) * step / part.radius, 4.0 * share, 4.0 * share};
            bool isBetter = true;
            for (int round = 0; isBetter && round < 12; ++round) {
                isBetter = false;
                for (int i = 0; i < 3; ++i) {
                    for (const double sign : {1.0, -1.0}) {
                        Choice c = best;
                        c[i] += sign * by[i];
                        if (isFree[i] && consider(c)) isBetter = true;
                    }
                }
            }
        }
        if (lengthOf(best) < 0.4 * (part.last - part.first) * step) {// it cuts off most of what was drawn
            throw std::invalid_argument("Corridors: a road turns too much to run through its tunnel in one even bend. At its speed limit that has a radius of " +
                                        std::to_string(std::lround(part.radius)) + " m or more");
        }
        through[k] = made(best);
    }

    MapLine out;
    const auto add = [&](const MapPoint& p) {
        if (out.empty() || (p - out.back()).length() > 0.3 * step) out.push_back(p);
    };
    const auto follow = [&](const Sweep& way, bool isBack) {
        if (way.sharpest() * sharpest > 1.0) throw std::invalid_argument("Corridors: a road turns too sharply right before its tunnel or behind it");
        const int count = std::max(1, static_cast<int>(std::lround(way.length() / step)));
        for (int i = 0; i <= count; ++i) add(way.at(static_cast<double>(isBack ? count - i : i) / count));
    };
    const auto last = parts.size() - 1;
    const auto leave = [&](const Return& back, int from) {
        if (!back.way) return from;
        follow(*back.way, false);
        return from + back.points + 1;
    };
    const auto keep = [&](int from, int to) {
        for (int i = from; i < to; ++i) add(at(i));
    };
    if (!closed) {
        const Return way = before(0, through[0], 2);
        keep(0, parts[0].from - way.points);
        if (way.way) follow(*way.way, true);
    }
    for (std::size_t k = 0; k <= last; ++k) {
        const auto& [bend, from, to] = through[k];
        const int count = std::max(1, static_cast<int>(std::lround((to - from) / step)));
        for (int i = 0; i <= count; ++i) add(bend.on(from + (to - from) * i / count).at);

        const Return leaving = behind(k, through[k], 2);
        if (k == last && !closed) {
            keep(leave(leaving, parts[k].to), n);
            break;
        }
        // On to the next one: back to the line and along it, or straight there, past what was drawn between them.
        const std::size_t next = (k + 1) % parts.size();
        const Return coming = before(next, through[next], 2);
        const Sweep straight(bend.on(to), through[next].bend.on(through[next].from));
        double stray = 0;
        for (int i = 0; i <= 8; ++i) stray = std::max(stray, (straight.at(i / 8.0) - at(parts[k].to + gap(k) * i / 8)).length());
        if (cost(straight, parts[k]) + 0.1 * stray < leaving.cost + coming.cost) {
            follow(straight, false);
            continue;
        }
        keep(leave(leaving, parts[k].to), parts[k].to + gap(k) - coming.points);
        if (coming.way) follow(*coming.way, true);
    }

    if (!closed) {// its ends are where they were
        out.front() = line.front();
        out.back() = line.back();
        return out;
    }
    if ((out.back() - out.front()).length() < 0.3 * step) out.pop_back();
    const auto first = std::min_element(out.begin(), out.end(), [&](const MapPoint& a, const MapPoint& b) { return (a - line[0]).length() < (b - line[0]).length(); });
    std::rotate(out.begin(), first, out.end());
    return out;
}

// Where the tunnels opened, for the next time their roads are laid.
bool Corridors::Impl::findOpenings(bool isLate) {

    constexpr float kNear = 2.f;// nothing for the line to follow
    bool isMoved = false;
    for (auto& g : given) {
        for (auto& t : g.tunnels) {
            const Road& road = roads[t.road];
            const Bore& bore = road.bores[t.bore];
            for (const int end : {0, 1}) {
                const Portal& p = bore.portals[end];
                Foot last;
                footOn(road, t.openings[end].x, t.openings[end].z, last);
                const float in = road.into(p, last.s) + bore.shape.run;// further in than it is now
                if (isLate) {// the bend stays, else it might go from one to another that is as good for ever
                    if (in <= t.out[end] + kNear) continue;
                    t.out[end] = in;
                } else {
                    if (std::abs(in) <= kNear) continue;
                    const Frame f = road.frame(road.wrap(p.s - p.way * bore.shape.run));
                    t.openings[end].set(f.x, 0.f, f.z);
                }
                isMoved = true;
            }
        }
    }
    return isMoved;
}

// Where its tunnels open. Going in from where one was asked for, or back out if that is under the hill already: the first
// place where there is enough of the hill over the crown. That is some metres, if the bank before it does not get too high.
// Before a tunnel's legs the bed gets as narrow as they stand.
float Corridors::Impl::bedBefore(const Road& road, const TunnelShape& shape, float past) const {

    const float wide = road.outer() + margin;
    return mix(wide, std::clamp(shape.outer(), road.outer() + 0.3f, wide), smooth(-kPortalLead, 0.f, past));
}

void Corridors::Impl::dig(int b) {

    Road& road = roads[b];
    const int n = static_cast<int>(road.stations.size());
    const auto next = [&](int i, int way) { return road.closed ? ((i + way) % n + n) % n : i + way; };
    const auto stationAt = [&](float s) { return std::clamp(static_cast<int>(std::lround(s / road.step)), 0, n - 1) % n; };
    for (auto& bore : road.bores) {
        const TunnelShape& shape = bore.shape;
        const int most = static_cast<int>(road.on(bore.from, bore.to) / road.step);
        bool isUnder = false;// the hill, also further out than one looks for an opening

        const auto find = [&](int end, float cover) {
            const auto isCovered = [&](int i) {
                const auto& st = road.stations[i];
                float sum = 0;
                for (int k = -2; k <= 2; ++k) {
                    const float l = 0.5f * shape.radius * static_cast<float>(k);
                    sum += land.at(st.x - st.tz * l, st.z + st.tx * l);
                }
                return sum / 5.f > st.h + shape.crown + cover;
            };
            const int in = end == 0 ? 1 : -1;
            int i = stationAt(end == 0 ? bore.from : bore.to);
            if (isCovered(i)) {
                constexpr float kBack = 60.f;
                const int room = static_cast<int>((shape.run + 3.f) / road.step);// for the tunnel's end
                for (int k = 0; k < static_cast<int>(kBack / road.step) && (road.closed || (i > room && i < n - 1 - room)); ++k) {
                    i = next(i, -in);
                    if (!isCovered(i)) return i;
                }
                isUnder = true;
                return -1;
            }
            for (int k = 0; k < most; ++k) {
                if (isCovered(next(i, in))) return i;
                i = next(i, in);
            }
            return -1;
        };
        const auto portalAt = [&](int end, int i) {
            Portal p;
            p.s = static_cast<float>(i) * road.step;
            p.way = end == 0 ? 1.f : -1.f;
            // By the legs it is level with the gravel, and gets to where it is meant to be on the edge until the crown.
            const auto place = [&](float past, float l, float up) {
                const Frame f = road.frame(road.wrap(p.s + p.way * (past - shape.run)));
                const float level = f.h + f.bank * l, bed = road.own(f, l) - kShoulderFall * road.options.shoulder;
                const float less = (level + TunnelShape::kLeg - TunnelShape::kProud - bed) * (1.f - past / shape.run);
                p.rim.emplace_back(f.x - f.tz * l, past > 0.f ? std::max(level + up - TunnelShape::kProud - less, bed) : bed, f.z + f.tx * l);
            };
            const auto lead = [&](float side, float past) { place(past, side * bedBefore(road, shape, past), 0.f); };
            const auto add = [&](float l, float up) { place(TunnelShape::edgeAt(up), l, up); };
            const int upright = shape.centre > TunnelShape::kLeg ? 4 : 0;// parts of what stands straight up over the legs
            constexpr int kRound = 24;
            const float r = shape.outer();
            constexpr float kBeside = 2.f;
            for (float past = -kPortalLead; past < -0.1f; past += kBeside) lead(-1.f, past);
            for (int k = 0; k < upright; ++k) add(-r, mix(TunnelShape::kLeg, shape.centre, static_cast<float>(k) / static_cast<float>(upright)));
            for (int k = 0; k <= kRound; ++k) {
                const float a = math::PI * (static_cast<float>(k) / kRound - 0.5f);
                add(r * std::sin(a), shape.centre + r * std::cos(a));
            }
            for (int k = upright - 1; k >= 0; --k) add(r, mix(TunnelShape::kLeg, shape.centre, static_cast<float>(k) / static_cast<float>(upright)));
            for (float past = -kBeside; past > -kPortalLead - 0.1f; past -= kBeside) lead(1.f, past);

            // The land seen from there, every way: metres up for each metre out.
            const int n = static_cast<int>(p.rim.size());
            std::vector<std::array<float, kSlopeMost>> rise(n);
            for (int k = 0; k < n; ++k) {
                const Vector3 &a = p.rim[std::max(k - 1, 0)], &b = p.rim[std::min(k + 1, n - 1)];
                const float l = std::max(std::hypot(b.x - a.x, b.z - a.z), 1e-3f), nx = (b.z - a.z) / l, nz = (a.x - b.x) / l;
                for (int e = 0; e < kSlopeMost; ++e) {
                    const auto out = p.way * static_cast<float>(e + 1);
                    rise[k][e] = (land.at(p.rim[k].x + nx * out, p.rim[k].z + nz * out) - p.rim[k].y) / static_cast<float>(e + 1);
                }
            }
            float least = TunnelShape::kLean;// how steep the concrete's edge is, on a road that climbs
            for (int k = 0; k < n; ++k) {
                for (int j = 0; j < k; ++j) {
                    const Vector3 &a = p.rim[j], &b = p.rim[k];
                    least = std::max(least, std::abs(b.y - a.y) / std::max(std::hypot(b.x - a.x, b.z - a.z), 0.5f));
                }
            }
            for (const float sign : {1.f, -1.f}) {
                float near = -kFar, far = -kFar;// as beside the road, but no less than that
                for (const auto& of : rise) {
                    float meets = kFar;
                    for (int e = 0; e < kSlopeMost; ++e) {
                        meets = std::min(meets, sign * of[e]);
                        if (e == kSlopeSoon - 1) near = std::max(near, meets);
                    }
                    far = std::max(far, meets);
                }
                const float slope = std::max(least + 0.06f, near <= 1.f ? near : std::max(1.f, far));
                for (const auto& of : rise) {
                    int e = 0;
                    while (e < kSlopeMost - 1 && sign * of[e] > slope) ++e;
                    p.reach = std::max(p.reach, static_cast<float>(e + 1));
                }
                (sign > 0.f ? p.cut : p.fill) = slope;
            }
            return p;
        };

        float length = 0;
        for (const bool isLeast : {false, true}) {// for a low hill as soon as there is one over the crown
            for (const int end : {0, 1}) {
                constexpr std::array<float, 3> kCovers{0.8f, 0.4f, 0.1f};
                constexpr float kHigh = 12.f;
                std::optional<Portal> best;
                for (const float cover : kCovers) {
                    if (isLeast && cover != kCovers.back()) continue;
                    const int i = find(end, cover);
                    if (i < 0) continue;
                    const Portal p = portalAt(end, i);
                    if (!best || p.reach < best->reach) best = p;
                    if (best->reach <= kHigh) break;
                }
                if (!best) {
                    throw std::invalid_argument(isUnder ? "Corridors: a tunnel is to open where its road is under the hill for a long way yet"
                                                        : "Corridors: the hill is nowhere high enough over the road for its tunnel");
                }
                bore.portals[end] = *best;
            }
            length = road.on(bore.portals[0].s, bore.portals[1].s);
            if (length >= kTunnelLeast && length <= road.on(bore.from, bore.to) + 130.f) break;
        }
        if (length < kTunnelLeast || length > road.on(bore.from, bore.to) + 130.f) {
            throw std::invalid_argument("Corridors: the hill is too narrow for a tunnel, which is 15 m long or more");
        }
    }

    for (int i = 0; i < n; ++i) {
        auto& st = road.stations[i];
        const float s = static_cast<float>(i) * road.step;
        st.bed = road.outer() + margin;
        for (const auto& bore : road.bores) {
            if (!road.isBy(bore, s, kPortalLead)) continue;
            for (const auto& p : bore.portals) st.bed = std::min(st.bed, bedBefore(road, bore.shape, road.into(p, s) + bore.shape.run));
        }
        st.bore = -1;
        st.portal = {-1, -1};
        std::array<float, 2> near{kPortalNear, kPortalNear};
        for (int k = 0; k < static_cast<int>(road.bores.size()); ++k) {
            if (road.boreAt(s) == &road.bores[k]) st.bore = k;
            for (const int end : {0, 1}) {
                const float back = road.on(road.bores[k].portals[end].s, s), ahead = road.on(s, road.bores[k].portals[end].s);
                if (back > 1e-3f && back < near[0]) near[0] = back, st.portal[0] = 2 * k + end;
                if (ahead >= 0.f && ahead < near[1]) near[1] = ahead, st.portal[1] = 2 * k + end;
            }
        }
    }
}

// A road that comes to another one in its tunnel, or that crosses one with too little of the hill between them.
void Corridors::Impl::checkTunnels() const {

    for (int r = 0; r < static_cast<int>(roads.size()); ++r) {
        const Road& road = roads[r];
        constexpr float kFree = 12.f;// before its ends
        for (const auto& m : road.mouths) {
            if (road.tunnelAt(m.s, kFree)) throw std::invalid_argument("Corridors: a road meets another one in its tunnel, or right before it");
        }
        for (const auto& o : road.openings) {
            if (road.tunnelAt(road.wrap(o.s0), kFree) || road.tunnelAt(road.wrap(o.s1), kFree)) throw std::invalid_argument("Corridors: a road meets another one in its tunnel, or right before it");
        }
        // One that ends right over a tunnel and on no other road was to join the one in it.
        for (const int end : {0, 1}) {
            if (road.closed || road.joined[end] >= 0 || (end == 0 ? road.hidden.front() : road.hidden.back())) continue;
            const auto& st = end == 0 ? road.stations.front() : road.stations.back();
            for (int a = 0; a < static_cast<int>(roads.size()); ++a) {
                Foot f;
                if (a != r && foot(a, st.x, st.z, f) && distance(f) < roads[a].half() && roads[a].boreAt(f.s)) {
                    throw std::invalid_argument("Corridors: a road meets another one in its tunnel, or right before it");
                }
            }
        }
        for (int i = 0; i < static_cast<int>(road.stations.size()); ++i) {
            const auto& st = road.stations[i];
            const Bore* own = st.bore >= 0 ? &road.bores[st.bore] : nullptr;
            const bool wasAsked = road.boreAsked(static_cast<float>(i) * road.step) != nullptr;
            for (int a = 0; a < r; ++a) {
                if (roads[a].bores.empty() && !own && !wasAsked) continue;
                Foot f;
                if (!foot(a, st.x, st.z, f) || f.past > 0.f) continue;
                const Bore* under = roads[a].boreAt(f.s);
                const float up = st.h - roads[a].frame(f.s).h, off = distance(f), between = under && own ? kRockBetween : 0.f;
                const bool isOver = under && off < under->shape.half + road.half() && up < under->shape.top + between;
                const bool isUnder = own && off < own->shape.half + roads[a].half() && -up < own->shape.top + between;
                const bool isLost = !under && !own && wasAsked && off < roads[a].half() && road.joined[0] != a && road.joined[1] != a;
                if (isLost || (under ? own ? isOver && isUnder : isOver : isUnder)) {
                    throw std::invalid_argument("Corridors: a road crosses another one's tunnel with too little of the hill between them");
                }
            }
        }
    }
}
