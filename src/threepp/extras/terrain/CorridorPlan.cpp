// Which road runs through where several meet, and in what order they are laid: a road gives way to those laid before it.
//
// That is the order they were given in, but a road that ends on another comes after it. Where roads end together at one
// spot, the two that go straightest on are one road there: its middle, some metres to either side, is laid first, as a
// road of its own, the two carry on from its ends, and the others come in from the side. Where roads each end on the
// next, all the way round, the last stretch of one of them is laid after the others. Walkways come after all of these.

#include "CorridorsImpl.hpp"

#include "threepp/math/MathUtils.hpp"

#include <limits>
#include <numeric>
#include <stdexcept>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    constexpr float kStraight = 0.8f, kTurnMost = 2.6f;// 45 and 150 degrees
    constexpr float kReach = 4.f;                      // an end so near an edge was meant to touch it
    constexpr float kRoom = 15.f;                      // for the corners of another junction

}// namespace

struct Corridors::Impl::Plan {

    struct End {
        int road, end;// 0 its start, 1 its end
    };

    // Where several roads end.
    struct Knot {
        std::vector<End> arms;// the first two go on as each other
        int middle = -1;      // of `middles`
    };

    explicit Plan(std::vector<Given> roads): given(std::move(roads)), count(static_cast<int>(given.size())), ends(given.size()) {
        for (const auto& g : given) lines.push_back(g.line);
        for (const auto& road : lines) boxes.emplace_back(road);
        for (int r = 0; r < count; ++r) openCircuit(r);
        findEnds();
        for (int r = 0; r < count; ++r) {
            if (given[r].tunnels.empty()) continue;
            lines[r] = laid(r, given[r].points);
            if (lines[r].meetsItself()) throw std::invalid_argument("Corridors: a road that runs evenly through its tunnel would run into itself");
            boxes[r] = Box(lines[r]);
        }
        for (int r = 0; r < count; ++r) bring(r);
        for (auto& knot : knots) {
            tie(knot);
            const End one = knot.arms[0], two = knot.arms[1];
            if (knot.middle >= 0 || knot.arms.size() > 2 || turnBetween(one, two) > kStraight) continue;
            ends[two.road][two.end].follows = one.road;// too short for a middle
            bring(two.road);
        }
        // One that comes in just before such a middle bends off: on to that.
        for (int r = 0; r < count; ++r) {
            bool other = false;
            for (const int end : {0, 1}) {
                Fate& fate = ends[r][end];
                Foot f;
                if (fate.onto < 0 || !footOn(lines[fate.onto], at({r, end}).x, at({r, end}).z, f)) continue;
                const auto& [start, stop] = ends[fate.onto];
                if (start.joint >= 0 && f.s < start.cut) fate.middle = start.joint;
                if (stop.joint >= 0 && f.s > lines[fate.onto].length - stop.cut) fate.middle = stop.joint;
                other |= fate.middle >= 0;
            }
            if (other) bring(r);
        }
    }

    // The roads as they are to be laid, without their heights, and what is laid of each that was given.
    std::vector<Road> order(std::vector<std::vector<Part>>& parts) const;

private:
    struct Box {
        float x0, z0, x1, z1;
        explicit Box(const Road& road): x0(1e30f), z0(1e30f), x1(-1e30f), z1(-1e30f) {
            for (const auto& s : road.stations) {
                x0 = std::min(x0, s.x), x1 = std::max(x1, s.x);
                z0 = std::min(z0, s.z), z1 = std::max(z1, s.z);
            }
        }
        [[nodiscard]] bool near(float x, float z, float r) const { return x > x0 - r && x < x1 + r && z > z0 - r && z < z1 + r; }
    };

    // The roads by when it is their turn: as they were given, the walkways last.
    [[nodiscard]] int turnOf(int r) const { return lines[r].isWalkway ? count + r : r; }
    [[nodiscard]] bool yields(int a, int b) const { return lines[a].isWalkway && !lines[b].isWalkway; }

    // What becomes of one end of a road.
    struct Fate {
        int onto = -1;  // the road it comes to from the side
        int knot = -1;  // or where it ends with others
        int follows = -1;// or the one it simply goes on from
        float cut = 0;  // so much comes off
        int joint = -1; // of `middles`: the one it then goes on from
        int middle = -1;// or the one it comes to from the side, in place of the road it is of
    };

    std::vector<Given> given;
    int count;
    std::vector<Road> lines;
    std::vector<Box> boxes;
    std::vector<std::array<Fate, 2>> ends;
    std::vector<Knot> knots;
    std::vector<Road> middles;

    [[nodiscard]] const Station& at(End e) const { return e.end == 0 ? lines[e.road].stations.front() : lines[e.road].stations.back(); }

    // So many metres in from an end, looking out.
    [[nodiscard]] Frame in(End e, float metres) const {
        const Road& road = lines[e.road];
        Frame f = road.frame(e.end == 0 ? metres : road.length - metres);
        if (e.end == 0) f.tx = -f.tx, f.tz = -f.tz;
        return f;
    }

    // Where a point is on a road's line, if it is nearer than `reach`.
    [[nodiscard]] bool foot(int r, float x, float z, float reach, Foot& out) const {
        return boxes[r].near(x, z, reach) && footOn(lines[r], x, z, out) && distance(out) < reach;
    }

    // Two ends of what is one road, though drawn over each other or with a gap between.
    [[nodiscard]] bool isLap(End a, End b) const;

    // This road's line through these points, and evenly through its tunnels.
    [[nodiscard]] Road laid(int r, const std::vector<Vector3>& points) const;
    void openCircuit(int r);
    void findEnds();
    void bring(int r);
    void tie(Knot& knot);
    [[nodiscard]] float turnBetween(End a, End b) const;
    [[nodiscard]] float cutWhere(End e, const Road& other, float reach) const;
};

bool Corridors::Impl::footOn(const Road& road, float x, float z, Foot& out, float reach) {

    float best = std::numeric_limits<float>::max();
    int station = -1;
    const int n = static_cast<int>(road.stations.size());
    for (int i = 0; i < n;) {
        const float d = std::hypot(road.stations[i].x - x, road.stations[i].z - z);
        if (d < best) {
            best = d;
            station = i;
        }
        i += 1 + static_cast<int>(0.9f * std::max(d - best, d - reach - road.step) / road.step);// the next that can be nearer
    }
    if (station < 0) return false;
    out = footNear(road, station, x, z);
    return true;
}

// By how much one turns, driving in on `a` and out on `b`: 0 is straight on.
float Corridors::Impl::Plan::turnBetween(End a, End b) const {

    // Not from the last metre: it may turn there.
    const Frame p = in(a, std::min(8.f, 0.4f * lines[a.road].length)), q = in(b, std::min(8.f, 0.4f * lines[b.road].length));
    return std::acos(std::clamp(-(p.tx * q.tx + p.tz * q.tz), -1.f, 1.f));
}

bool Corridors::Impl::Plan::isLap(End a, End b) const {

    if (lines[a.road].closed || lines[b.road].closed) return false;
    const float half = std::min(lines[a.road].half(), lines[b.road].half());
    const auto isBy = [&](End one, End other) {// so far on, or back, from the end of the one, and beside it
        const Frame f = in(one, 0.f);
        const float dx = at(other).x - f.x, dz = at(other).z - f.z, on = dx * f.tx + dz * f.tz;
        return on > -kRoom && on < half + kReach && std::abs(dz * f.tx - dx * f.tz) < half;
    };
    return isBy(a, b) && isBy(b, a) && turnBetween(a, b) < kStraight;
}

Road Corridors::Impl::Plan::laid(int r, const std::vector<Vector3>& points) const {

    Road road;
    road.options = lines[r].options;
    road.isWalkway = lines[r].isWalkway;
    road.closed = lines[r].closed;
    std::vector<Even> even;
    for (const auto& t : given[r].tunnels) {
        even.push_back(evenFor(road.options, t.options, t.openings));
        even.back().out = {t.out[0], t.out[1]};
    }
    lay(road, points, even, {ends[r][0].follows >= 0, ends[r][1].follows >= 0});
    return road;
}

// A circuit that turns sharply where it begins, on another road or where others end, is a road from there and back.
void Corridors::Impl::Plan::openCircuit(int r) {

    if (!lines[r].closed || lines[r].isRing()) return;
    auto& points = given[r].points;
    const Vector3 p = points.front();
    Vector3 in = p - points.back(), out = points[1] - p;
    if (in.normalize().dot(out.normalize()) > std::cos(kStraight)) return;

    int others = 0;
    for (int a = 0; a < count; ++a) {
        Foot f;
        if (a == r || !foot(a, p.x, p.z, lines[a].half(), f)) continue;
        others += lines[a].closed || (f.s > lines[a].half() && f.s < lines[a].length - lines[a].half()) ? 2 : 1;
    }
    if (others < 2) return;

    points.push_back(p);
    Road road;
    road.options = lines[r].options;
    road.isWalkway = lines[r].isWalkway;
    lay(road, points);
    lines[r] = std::move(road);
    boxes[r] = Box(lines[r]);
}

void Corridors::Impl::Plan::findEnds() {

    // Whether it ends at a point that the road was asked to go through, though it cuts the corner there.
    const auto isCorner = [&](int a, float x, float z) {
        const auto& points = given[a].points;
        const std::size_t ends = lines[a].closed ? 0 : 1;
        for (const int end : {0, 1}) {
            if (ends && std::hypot(at({a, end}).x - x, at({a, end}).z - z) < lines[a].half()) return false;
        }
        for (std::size_t i = ends; i + ends < points.size(); ++i) {
            if (std::hypot(points[i].x - x, points[i].z - z) < lines[a].half()) return true;
        }
        return false;
    };

    std::vector<End> open;
    for (int r = 0; r < count; ++r) {
        if (lines[r].closed) continue;
        for (const int end : {0, 1}) {
            const auto& p = at({r, end});
            int onto = -1;
            for (int a = 0; a < count && onto < 0; ++a) {
                if (a != r && !yields(a, r) && lines[a].rings(p.x, p.z)) onto = a;
            }
            for (int a = 0; a < count && onto < 0; ++a) {
                const float half = lines[a].half();
                Foot f;
                if (a == r || yields(a, r)) continue;
                const bool on = foot(a, p.x, p.z, half, f) && (lines[a].closed || (f.s > half && f.s < lines[a].length - half));
                if ((on || isCorner(a, p.x, p.z)) && !isLap({r, end}, {a, 0}) && !isLap({r, end}, {a, 1})) onto = a;
            }
            ends[r][end].onto = onto;
            if (onto < 0) open.push_back({r, end});
        }
    }

    std::vector<int> group(open.size());
    std::iota(group.begin(), group.end(), 0);
    for (std::size_t i = 0; i < open.size(); ++i) {
        for (std::size_t j = i + 1; j < open.size(); ++j) {
            const auto &a = open[i], &b = open[j];
            if (a.road == b.road || group[i] == group[j]) continue;
            if (std::hypot(at(a).x - at(b).x, at(a).z - at(b).z) >= std::max(lines[a.road].half(), lines[b.road].half())) continue;
            const int from = std::max(group[i], group[j]), to = std::min(group[i], group[j]);
            for (auto& g : group) {
                if (g == from) g = to;
            }
        }
    }

    std::vector<int> size(open.size());
    for (const int g : group) ++size[g];
    for (std::size_t i = 0; i < open.size(); ++i) {
        for (std::size_t j = i + 1; j < open.size() && size[group[i]] == 1; ++j) {
            if (size[group[j]] != 1 || !isLap(open[i], open[j])) continue;
            ends[open[j].road][open[j].end].follows = open[i].road;
            size[group[i]] = size[group[j]] = 0;
        }
    }

    for (int g = 0; g < static_cast<int>(open.size()); ++g) {
        if (size[g] == 0) continue;
        Knot knot;
        for (std::size_t i = 0; i < open.size(); ++i) {
            if (group[i] == g) knot.arms.push_back(open[i]);
        }
        auto& arms = knot.arms;
        const auto &p = at(arms[0]);
        if (arms.size() == 1) {
            for (int a = 0; a < count; ++a) {
                Foot f;
                if (a == arms[0].road || yields(a, arms[0].road) || !foot(a, p.x, p.z, lines[a].half() + kReach, f) || f.past > 0.f) continue;
                if (ends[a][0].onto == arms[0].road || ends[a][1].onto == arms[0].road) continue;// that one ends on this
                ends[arms[0].road][arms[0].end].onto = a;
                break;
            }
            continue;
        }

        // Roads before walkways, the pieces of a one-way circuit, asphalt before gravel, then the straightest, then the first.
        std::array<int, 6> least{};
        std::pair<std::size_t, std::size_t> main;
        float turn = math::PI;
        for (std::size_t i = 0; i < arms.size(); ++i) {
            for (std::size_t j = i + 1; j < arms.size(); ++j) {
                if (arms[i].road == arms[j].road) continue;
                const float t = turnBetween(arms[i], arms[j]);
                if (t > kTurnMost) continue;
                const auto &a = lines[arms[i].road].options, &b = lines[arms[j].road].options;
                const bool isRound = a.oneWay && b.oneWay && arms[i].end != arms[j].end;
                const std::array<int, 6> rank{lines[arms[i].road].isWalkway + lines[arms[j].road].isWalkway, isRound ? 0 : 1, a.gravel + b.gravel, static_cast<int>(t / 0.2f), arms[i].road, arms[j].road};
                if (turn < math::PI && rank >= least) continue;
                least = rank;
                main = {i, j};
                turn = t;
            }
        }
        if (turn >= math::PI) continue;
        if (arms.size() == 2 && yields(arms[0].road, arms[1].road)) std::swap(arms[0], arms[1]);

        const bool alone = arms.size() == 2 && [&] {
            for (int a = 0; a < count; ++a) {
                Foot f;
                if (a != arms[0].road && a != arms[1].road && foot(a, p.x, p.z, lines[a].half() + kRoom, f)) return false;
            }
            return true;
        }();
        if (alone && turn < kStraight) {
            ends[arms[1].road][arms[1].end].follows = arms[0].road;
            continue;
        }
        std::swap(arms[0], arms[main.first]);
        std::swap(arms[1], arms[main.second]);// the second of a pair is never the first arm
        const auto isLess = [&](const End& e) { return std::pair(lines[e.road].isWalkway, lines[e.road].options.gravel); };
        if (isLess(arms[1]) < isLess(arms[0])) std::swap(arms[0], arms[1]);
        for (const auto& e : arms) ends[e.road][e.end].knot = static_cast<int>(knots.size());
        knots.push_back(std::move(knot));
    }
}

// Its ends onto the roads they come to.
void Corridors::Impl::Plan::bring(int r) {

    auto points = given[r].points;
    bool moved = false;
    for (const int end : {0, 1}) {
        const Fate& fate = ends[r][end];
        if (fate.onto < 0 && fate.follows < 0) continue;
        if (end == 1) std::reverse(points.begin(), points.end());
        const Vector3 p = points[0], next = points[1];

        if (fate.follows >= 0) {// starts out the way the other one ended
            const Road& other = lines[fate.follows];
            const auto &a = other.stations.front(), &b = other.stations.back();
            const bool front = std::hypot(a.x - p.x, a.z - p.z) < std::hypot(b.x - p.x, b.z - p.z);
            const auto& e = front ? a : b;
            const Vector3 out(front ? -e.tx : e.tx, 0, front ? -e.tz : e.tz);
            points[0].set(e.x, 0, e.z);
            while (points.size() > 2 && (points[1] - points[0]).dot(out) < 1.f) points.erase(points.begin() + 1);// it lies behind
            const float run = (points[1] - points[0]).dot(out) < 1.f ? 0.f : points[1].distanceTo(points[0]);
            if (run > 12.f) points.insert(points.begin() + 1, points[0] + out * std::min(run * 0.3f, 12.f));
            moved = true;
        } else if (Foot f; !lines[fate.onto].rings(p.x, p.z) && footOn(fate.middle < 0 ? lines[fate.onto] : middles[fate.middle], p.x, p.z, f)) {// on to its middle
            const Road& other = fate.middle < 0 ? lines[fate.onto] : middles[fate.middle];
            const Frame mid = other.frame(f.s);
            const Vector3 middle(mid.x, 0, mid.z);
            Foot g;
            const bool across = footOn(other, next.x, next.z, g) && g.l * f.l < 0.f;
            if (across || std::abs(f.l) < 0.5f) {
                points[0] = middle;
            } else {
                points.insert(points.begin(), middle);
            }
            moved = true;
        }
        if (end == 1) std::reverse(points.begin(), points.end());
    }

    if (moved) {
        try {
            Road road = laid(r, points);
            if (!road.meetsItself(given[r].line.closed)) {
                lines[r] = std::move(road);
                boxes[r] = Box(lines[r]);
            }
        } catch (const std::invalid_argument&) {
            // There is no room for that: it ends where it was given.
        }
    }
    for (const int end : {0, 1}) {// one that begins within a roundabout begins on it
        const int a = ends[r][end].onto;
        const auto& p = at({r, end});
        if (a >= 0 && lines[a].rings(p.x, p.z)) ends[r][end].cut = cutWhere({r, end}, lines[a], lines[a].length);
    }
}

// How far in from its end a road first crosses the middle of another; 0 when it does not within `reach`.
float Corridors::Impl::Plan::cutWhere(End e, const Road& other, float reach) const {

    const Road& road = lines[e.road];
    const float most = std::min(reach, road.length - 4.f);
    float before = 0;
    for (float s = 0.f; s <= most; s += 0.5f) {
        const Frame p = in(e, s);
        Foot f;
        if (!footOn(other, p.x, p.z, f) || f.past > 0.f || std::abs(f.l) > 1.5f) {
            before = 0;
            continue;
        }
        if (f.l == 0.f || before * f.l < 0.f) return s - 0.5f * std::abs(f.l) / std::max(std::abs(f.l) + std::abs(before), 1e-3f);
        before = f.l;
    }
    return 0.f;
}

void Corridors::Impl::Plan::tie(Knot& knot) {

    const auto& arms = knot.arms;
    const End one = arms[0], two = arms[1];
    const float turn = turnBetween(one, two), bend = std::tan(0.5f * turn);
    const bool junction = arms.size() > 2;

    Road middle;
    middle.options = lines[one.road].options;
    middle.isWalkway = lines[one.road].isWalkway;
    float radius = std::max(middle.options.minRadius, lines[two.road].options.minRadius);
    // Where others come in, not so wide a bend that it leaves the spot they come to.
    if (junction && bend > 0.05f) radius = std::min(radius, 0.5f * middle.half() / (1.f / std::cos(0.5f * turn) - 1.f));

    // So far to either side that the corners of the others end before it does.
    std::array<float, 2> reach{};
    for (const int k : {0, 1}) {
        const End e = arms[k];
        const Road& road = lines[e.road];
        const Frame f = in(e, std::min(8.f, 0.4f * road.length));
        float want = std::max(12.f, radius * bend + 6.f);
        for (std::size_t i = 2; i < arms.size(); ++i) {
            const Road& side = lines[arms[i].road];
            const Frame g = in(arms[i], std::min(8.f, 0.4f * side.length));
            const float angle = std::clamp(std::acos(std::clamp(f.tx * g.tx + f.tz * g.tz, -1.f, 1.f)), 0.35f, 2.8f);
            const float corner = side.options.cornerRadius / std::tan(0.5f * angle);
            want = std::max(want, (side.half() + middle.half() * std::cos(angle)) / std::sin(angle) + corner + 3.f);
        }
        // And not to where yet another one comes in.
        const bool both = ends[e.road][1 - e.end].knot >= 0;
        const float most = both ? 0.5f * (road.length - 4.f) : road.length - 4.f;
        const auto isClear = [&](float s) {
            const Frame p = in(e, s);
            for (int a = 0; a < count; ++a) {
                Foot at;
                if (std::none_of(arms.begin(), arms.end(), [&](const End& arm) { return arm.road == a; }) &&
                    foot(a, p.x, p.z, lines[a].half() + 14.f, at)) return false;
            }
            return true;
        };
        reach[k] = want;
        for (float s = want; s <= std::min(want + 60.f, most); s += 3.f) {
            if (!isClear(s)) continue;
            reach[k] = s;
            break;
        }
        reach[k] = std::min(reach[k], most);
    }
    if (reach[0] < 2.f || reach[1] < 2.f) return;
    if (!junction && bend > 0.05f) radius = std::min(radius, std::max((std::min(reach[0], reach[1]) - 3.f) / bend, 1.f));
    middle.options.minRadius = radius;

    std::vector<Vector3> points;
    const auto add = [&](End e, float s) {
        const Frame f = in(e, s);
        points.emplace_back(f.x, 0.f, f.z);
    };
    const auto steps = [](float r) { return std::max(1, static_cast<int>(std::lround(r / 3.f))); };
    for (int n = steps(reach[0]), i = n; i > 0; --i) add(one, reach[0] * static_cast<float>(i) / static_cast<float>(n));
    for (int n = steps(reach[1]), i = 1; i <= n; ++i) add(two, reach[1] * static_cast<float>(i) / static_cast<float>(n));
    try {
        lay(middle, points);
    } catch (const std::invalid_argument&) {
        return;
    }

    // Its ends are as the arms are there.
    for (const int k : {0, 1}) {
        const Road& road = lines[arms[k].road];
        const Frame f = in(arms[k], reach[k]);
        const float s = arms[k].end == 0 ? reach[k] : road.length - reach[k];
        auto& st = k == 0 ? middle.stations.front() : middle.stations.back();
        st.x = f.x, st.z = f.z;
        st.tx = k == 0 ? f.tx : -f.tx, st.tz = k == 0 ? f.tz : -f.tz;
        const float curve = road.stations[std::min(static_cast<std::size_t>(std::lround(s / road.step)), road.stations.size() - 1)].curvature;
        st.curvature = (arms[k].end == 1) == (k == 0) ? curve : -curve;
        ends[arms[k].road][arms[k].end].cut = reach[k];
        ends[arms[k].road][arms[k].end].joint = static_cast<int>(middles.size());
    }
    middle.number = {one.road, two.road};
    Foot f;
    const auto& spot = at(one);
    middle.spot = footOn(middle, spot.x, spot.z, f) ? f.s : 0.5f * middle.length;
    for (std::size_t i = 2; i < arms.size(); ++i) ends[arms[i].road][arms[i].end].cut = cutWhere(arms[i], middle, 15.f);

    knot.middle = static_cast<int>(middles.size());
    middles.push_back(std::move(middle));
}

std::vector<Road> Corridors::Impl::Plan::order(std::vector<std::vector<Part>>& parts) const {

    // The middles of the knots, the roads, and then the ends that come later than the rest of their road.
    struct Tail {
        int road, end;
    };
    constexpr float kTail = 25.f;// past the corners of the junction there
    std::vector<Tail> tails;
    std::vector<std::array<float, 2>> cut(count);
    for (int r = 0; r < count; ++r) cut[r] = {ends[r][0].cut, ends[r][1].cut};

    const int m = static_cast<int>(middles.size()), n = m + count;
    std::vector<std::pair<int, int>> rank(n);
    std::vector<std::vector<int>> after(n);
    for (int r = 0; r < count; ++r) {
        rank[m + r] = {turnOf(r), 1};
        for (const auto& e : ends[r]) {
            if (e.onto >= 0) {
                after[m + r].push_back(m + e.onto);
                for (const auto& other : ends[e.onto]) {
                    if (other.joint >= 0) after[m + r].push_back(other.joint);
                }
            }
            if (e.follows >= 0) after[m + r].push_back(m + e.follows);
        }
    }
    for (const auto& knot : knots) {
        if (knot.middle < 0) continue;
        rank[knot.middle] = {2 * count, 0};
        for (const auto& arm : knot.arms) rank[knot.middle] = std::min(rank[knot.middle], {turnOf(arm.road), 0});
    }
    // What is left of a short road between two of them has no room to come from the level of one to that of the other: the
    // second one goes on from it.
    constexpr float kLink = 60.f;
    std::vector<int> second(count, -1);
    for (int r = 0; r < count; ++r) {
        const auto& [start, end] = ends[r];
        if (lines[r].length - start.cut - end.cut > kLink) continue;
        if (start.joint >= 0 && end.joint >= 0) {
            second[r] = std::pair(rank[start.joint], start.joint) < std::pair(rank[end.joint], end.joint) ? end.joint : start.joint;
        } else if (start.follows >= 0 || end.follows >= 0) {
            second[r] = std::max(start.joint, end.joint);
        }
        if (second[r] < 0) continue;
        after[second[r]].push_back(m + r);
    }
    for (const auto& knot : knots) {
        if (knot.middle < 0) continue;
        for (const auto& arm : knot.arms) {
            if (second[arm.road] != knot.middle || ends[arm.road][arm.end].joint != knot.middle) after[m + arm.road].push_back(knot.middle);
        }
    }

    std::vector<int> place(n, -1), sequence;
    for (int k = 0; k < static_cast<int>(place.size()); ++k) {
        int best = -1;
        bool free = false;// of those that must come before it. Where each waits for the next in a ring, the first goes
        for (int i = 0; i < static_cast<int>(place.size()); ++i) {
            if (place[i] >= 0) continue;
            const bool ready = std::all_of(after[i].begin(), after[i].end(), [&](int j) { return place[j] >= 0; });
            if (best >= 0 && (ready != free ? free : rank[best] < rank[i])) continue;
            best = i;
            free = ready;
        }
        place[best] = k;
        sequence.push_back(best);
        if (free || best < m || best >= n) continue;
        const int r = best - m;
        for (const int e : {0, 1}) {
            const int onto = ends[r][e].onto;
            if (onto < 0 || place[m + onto] >= 0 || lines[r].length - cut[r][0] - cut[r][1] < kTail + 10.f) continue;
            cut[r][e] += kTail;
            tails.push_back({r, e});
            place.push_back(-1);
            rank.emplace_back(turnOf(r), 2);
            after.push_back({best, m + onto});
            for (const auto& other : ends[onto]) {
                if (other.joint >= 0) after.back().push_back(other.joint);
            }
        }
    }

    std::vector<Road> out;
    for (const int i : sequence) {
        if (i < m) {
            out.push_back(middles[i]);
            continue;
        }
        const bool isTail = i >= n;
        const int r = isTail ? tails[i - n].road : i - m;
        Road road = lines[r];
        float s0 = cut[r][0], s1 = road.length - cut[r][1];
        if (isTail) {
            const int e = tails[i - n].end;
            s0 = e == 0 ? cut[r][0] - kTail : s1;
            s1 = s0 + kTail;
            road.joined[1 - e] = place[m + r];
        }
        if (s0 > 0.f || s1 < road.length) road.keep(s0, s1);
        road.number = {r, r};
        out.push_back(std::move(road));
    }
    for (int r = 0; r < count; ++r) {
        for (const int e : {0, 1}) {
            const Fate& fate = ends[r][e];
            const int own = place[m + r];
            if (fate.joint >= 0) {
                const int other = place[fate.joint];
                if (other < own) out[own].joined[e] = other;
                else out[other].joined[middles[fate.joint].number[0] == r ? 0 : 1] = own;
            }
            if (fate.follows < 0) continue;
            // The later one carries on from the earlier.
            const int other = place[m + fate.follows];
            const auto &p = e == 0 ? out[own].stations.front() : out[own].stations.back(), &q = out[other].stations.front(), &s = out[other].stations.back();
            const int its = std::hypot(p.x - q.x, p.z - q.z) < std::hypot(p.x - s.x, p.z - s.z) ? 0 : 1;
            if (other < own) out[own].joined[e] = other;
            else out[other].joined[its] = own;
        }
    }

    parts.assign(count, {});
    for (int r = 0; r < count; ++r) {
        const auto half = [&](int joint, bool in) {
            const Road& middle = middles[joint];
            Part part{place[joint], middle.number[0] == r ? 0.f : middle.length, middle.spot};
            if (!in) std::swap(part.s0, part.s1);
            parts[r].push_back(part);
        };
        const auto tail = [&](int e) {
            for (int t = 0; t < static_cast<int>(tails.size()); ++t) {
                if (tails[t].road == r && tails[t].end == e) parts[r].push_back({place[n + t], 0.f, out[place[n + t]].length});
            }
        };
        if (ends[r][0].joint >= 0) half(ends[r][0].joint, false);
        tail(0);
        parts[r].push_back({place[m + r], 0.f, out[place[m + r]].length});
        tail(1);
        if (ends[r][1].joint >= 0) half(ends[r][1].joint, true);
    }
    return out;
}

// ── laying them out ─────────────────────────────────────────────────────────

void Corridors::Impl::layOut() {

    kept.reset();
    for (auto& g : given) {
        for (auto& t : g.tunnels) t.openings = {t.from, t.to}, t.out = {};
    }
    layStreams();
    // Where a tunnel opens depends on its road's line and level there, and these on where it opens.
    constexpr int kRounds = 8;
    bool isNew = false;
    for (int round = 0; round < kRounds; ++round) {
        isNew |= layRoads();
        if (!findOpenings(round >= 2)) break;
    }

    dug = std::any_of(roads.begin(), roads.end(), [](const Road& r) { return !r.bores.empty(); });
    if (dug) checkTunnels();
    takeUnder();

    for (auto& road : roads) road.crossings.clear();
    for (std::size_t r = 0; r < given.size(); ++r) {
        for (const auto& p : given[r].crossings) cross(static_cast<int>(r), p);
    }
    crossOnFoot();

    layTrails(isNew);
}

// A crossing where a walkway comes in on one side of a road and goes on from the other. Where they drive faster than 50 km/h
// there is to be none, says the Norwegian handbook on places to cross, 270 (draft of 2013): one goes under or over.
void Corridors::Impl::crossOnFoot() {

    constexpr int kFastest = 50;
    for (auto& road : roads) {
        if (road.isWalkway || road.options.gravel || road.options.speedLimit > kFastest) continue;
        const auto isMeant = [&](const Opening& o) { return roads[o.road].isWalkway && given[roads[o.road].number[0]].hasCrossings; };
        for (const auto& o : road.openings) {
            if (o.side < 0 || !isMeant(o)) continue;
            for (const auto& other : road.openings) {
                if (other.side > 0 || !isMeant(other) || roads[other.road].number != roads[o.road].number) continue;
                const float a = roads[o.road].mouths[o.mouth].mid, b = roads[other.road].mouths[other.mouth].mid;
                if (road.apart(a, b) > road.options.width) continue;// it goes over at a sharp angle, or that is another place
                const float s = road.wrap(a + 0.5f * (road.closed ? b - a - road.length * std::round((b - a) / road.length) : b - a));
                if (std::none_of(road.crossings.begin(), road.crossings.end(), [&](float c) { return road.apart(c, s) < 4.f; })) road.crossings.push_back(s);
            }
        }
    }
}

bool Corridors::Impl::layRoads() {

    auto next = Plan(given).order(parts);
    for (std::size_t r = 0; r < given.size(); ++r) {
        for (auto& t : given[r].tunnels) {
            auto [road, from] = placeOn(next, parts[r], t.from);
            auto [other, to] = placeOn(next, parts[r], t.to);
            if (road < 0 || road != other) throw std::invalid_argument("Corridors: a road meets another one in its tunnel, or right before it");
            Road& on = next[road];
            if (!on.closed) {
                if (from > to) {
                    std::swap(from, to);
                    std::swap(t.from, t.to);
                    std::swap(t.openings[0], t.openings[1]);
                    std::swap(t.out[0], t.out[1]);
                }
                constexpr float kOpen = 10.f;// at the road's ends, where the ground is to tell how high they are
                from = std::max(from, kOpen);
                to = std::min(to, on.length - kOpen);
            }
            if (on.on(from, to) < 5.f) throw std::invalid_argument("Corridors: a tunnel needs a stretch of road between its two places");
            Bore bore{t.options, TunnelShape(on.options.width, t.options), from, to};
            for (const int end : {0, 1}) {
                Foot f;
                const float opened = footOn(on, t.openings[end].x, t.openings[end].z, f) ? f.s : 0.f;
                bore.level[end] = on.wrap(end == 0 ? opened - t.out[0] : opened + t.out[1]);
            }
            t.road = road;
            t.bore = static_cast<int>(on.bores.size());
            on.bores.push_back(std::move(bore));
        }
    }

    // The first ones often stay as they are.
    const auto isSame = [](const Road& a, const Road& b) {
        return a.number == b.number && a.isWalkway == b.isWalkway && a.joined[0] == b.joined[0] && a.joined[1] == b.joined[1] && a.length == b.length &&
               std::equal(a.bores.begin(), a.bores.end(), b.bores.begin(), b.bores.end(), [](const Bore& p, const Bore& q) { return p.isSame(q); }) &&
               std::equal(a.stations.begin(), a.stations.end(), b.stations.begin(), b.stations.end(), [](const Station& p, const Station& q) { return p.x == q.x && p.z == q.z; });
    };
    std::size_t keep = 0;
    while (keep < std::min(next.size(), roads.size()) && isSame(next[keep], planned[keep])) ++keep;
    // A junction shares its room with those beside it: with a new one there, or without an old one, it is another.
    const auto isTouched = [&](const Road& road) {
        return std::any_of(road.mouths.begin(), road.mouths.end(), [&](const Mouth& m) {
            const Frame f = road.frame(m.s);
            const auto isBy = [&](const Road& other) {
                Foot at;
                return footOn(other, f.x, f.z, at) && distance(at) < 45.f + other.half();
            };
            return std::any_of(next.begin() + static_cast<std::ptrdiff_t>(keep), next.end(), isBy) ||
                   std::any_of(planned.begin() + static_cast<std::ptrdiff_t>(keep), planned.end(), isBy);
        });
    };
    keep = std::find_if(roads.begin(), roads.begin() + static_cast<std::ptrdiff_t>(keep), isTouched) - roads.begin();
    const bool isNew = keep < std::max(roads.size(), next.size());
    if (keep < roads.size()) {
        const auto isGone = [&](const auto& it) { return it.road >= static_cast<int>(keep); };
        roads.resize(keep);
        for (auto& road : roads) std::erase_if(road.openings, isGone);
        for (auto& [key, refs] : squares) std::erase_if(refs, isGone);
        std::erase_if(squares, [](const auto& s) { return s.second.empty(); });
    }
    planned = std::move(next);
    for (int r = static_cast<int>(keep); r < static_cast<int>(planned.size()); ++r) {
        roads.push_back(planned[r]);
        meet(r);
        findOvers(r);
        level(r);
        setBridges(r);
        dig(r);
        slopes(r);
        index(r);
    }
    return isNew;
}

void Corridors::Impl::cross(int number, const Vector3& place) {

    if (const auto [road, s] = placeOn(roads, parts.at(number), place); road >= 0) roads[road].crossings.push_back(s);
}

std::pair<int, float> Corridors::Impl::placeOn(const std::vector<Road>& laid, const std::vector<Part>& parts, const Vector3& place) {

    float nearest = std::numeric_limits<float>::max(), s = 0;
    int road = -1;
    for (const auto& part : parts) {
        Foot f;
        if (!footOn(laid[part.road], place.x, place.z, f)) continue;
        const float most = std::max(part.s0, part.s1), least = std::min(part.s0, part.s1);
        const float d = distance(f) + std::max({least - f.s, f.s - most, 0.f});
        if (d >= nearest) continue;
        nearest = d;
        road = part.road;
        s = std::clamp(f.s, least, most);
    }
    return {road, s};
}

int Corridors::Impl::ownerOf(int road, float x, float z) const {

    const Road& r = roads[road];
    Foot f;
    return r.number[0] == r.number[1] || !footOn(r, x, z, f) || f.s < r.spot ? r.number[0] : r.number[1];
}

void Road::keep(float s0, float s1) {

    const int n = std::max(4, static_cast<int>(std::lround(s1 - s0)) + 1);
    std::vector<Station> out(n);
    for (int i = 0; i < n; ++i) {
        const float s = mix(s0, s1, static_cast<float>(i) / static_cast<float>(n - 1));
        const Frame f = frame(std::clamp(s, 0.f, length));
        out[i].x = f.x, out[i].z = f.z;
        out[i].tx = f.tx, out[i].tz = f.tz;
        out[i].curvature = stations[std::min(static_cast<std::size_t>(std::lround(s / step)), stations.size() - 1)].curvature;
    }
    stations = std::move(out);
    length = s1 - s0;
    step = length / static_cast<float>(n - 1);
}
