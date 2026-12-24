// What stands beside the roads, and where: guardrails along the drops, signs at the junctions, the crossings and the
// bends. CorridorFurniture.cpp has what they look like.
//
// The numbers are those of the Norwegian handbooks: N101 for the rails (from its hearing draft of 2020), 050 for the
// signs (part 2 of 2009, part 3 from its hearing draft of 2008). How high and how far out a sign stands is not in
// these and is ours: kSignOut and kSignUp.

#include "CorridorsImpl.hpp"

#include "threepp/math/MathUtils.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <map>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    constexpr float kFar = 1e6f;

    // ── guardrails, by the speed limit ──────────────────────────────────────

    // A drop counts when it begins so near the asphalt, and so much nearer on the outside of a bend sharper than this.
    float safetyZone(int speed) { return speed <= 50 ? 2.5f : speed <= 60 ? 3.f : speed <= 80 ? 5.f : 6.f; }
    float zoneBend(int speed) { return speed <= 50 ? 60.f : speed <= 60 ? 175.f : 300.f; }
    constexpr float kZoneInBend = 2.f;

    // Whether a slope so steep, metres down for each metre out, and so high calls for a rail.
    bool isDrop(float steep, float high, int speed) {
        const int k = speed <= 60 ? 0 : speed <= 80 ? 1 : 2;
        if (steep > 1.f / 2.f) return high > 1.f;
        if (steep > 1.f / 3.f) return high > std::array{2.f, 1.5f, 1.f}[k];
        return steep > 1.f / 4.f && high > std::array{4.f, 3.f, 2.f}[k];
    }

    // How far a rail goes on before the drop, as the nearest traffic comes to it, and after.
    float railBefore(int speed) { return speed <= 30 ? 10.f : speed <= 40 ? 20.f : speed <= 50 ? 30.f : speed <= 60 ? 40.f : speed <= 70 ? 50.f : speed <= 80 ? 60.f : 75.f; }
    float railAfter(int speed) { return speed <= 40 ? 10.f : speed <= 50 ? 15.f : speed <= 60 ? 20.f : speed <= 70 ? 25.f : speed <= 80 ? 30.f : 35.f; }
    // At each end it goes down into the ground, over so many metres, and away from the road.
    constexpr float kRailEnd = 12.f;
    float railEnd(int speed) { return speed <= 40 ? 4.f : kRailEnd; }
    constexpr float kRailFlare = 0.5f;
    constexpr float kRailJoin = 100.f;// two with less between them are one
    constexpr float kRailRound = 8.f; // so far past a corner, into the next road
    constexpr float kRailInside = 2.5f;// a tunnel, where the last of it turns to the wall
    float railLead(int speed) { return speed <= 50 ? 16.f : 28.f; }// before one

    // ── signs ───────────────────────────────────────────────────────────────

    constexpr float kSignFree = 10.f;// none so near a tunnel
    constexpr float kSignOut = 1.f;// from the shoulder's edge to the post: behind a guardrail
    constexpr float kSignUp = 2.f; // from the ground to the lowest edge
    constexpr float kArrowUp = 1.f;// and of the arrows in a bend
    constexpr float kSignApart = 6.f;// so far before or behind another it does not hide it
    constexpr int kGeneralLimit = 80;// nothing tells this one but the end of another

    bool isArrow(Sign sign) { return sign == Sign::ArrowRight || sign == Sign::ArrowLeft; }

    // km/h, after so many metres to pick up speed in.
    float speedAfter(float run, int limit) { return std::min(3.6f * std::sqrt(3.f * std::max(run, 0.f)), static_cast<float>(limit)); }

    // The radius of a bend that is comfortable at a speed: 2.1 m/s2 to the side.
    float comfortable(int speed) {
        const float v = static_cast<float>(speed) / 3.6f;
        return v * v / 2.1f;
    }

}// namespace

std::vector<std::array<std::pair<int, int>, 2>> Corridors::Impl::onward() const {

    std::vector<std::array<std::pair<int, int>, 2>> out(roads.size(), {std::pair{-1, -1}, std::pair{-1, -1}});
    const int n = static_cast<int>(roads.size());
    for (int r = 0; r < n; ++r) {
        for (const int end : {0, 1}) {
            const auto& mine = end == 0 ? roads[r].stations.front() : roads[r].stations.back();
            for (int b = 0; b < n && !roads[r].closed && out[r][end].first < 0; ++b) {
                for (const int other : {0, 1}) {
                    if (roads[r].joined[end] != b && roads[b].joined[other] != r) continue;
                    const auto& its = other == 0 ? roads[b].stations.front() : roads[b].stations.back();
                    if (std::hypot(its.x - mine.x, its.z - mine.z) < 1.f) out[r][end] = {b, other};
                }
            }
        }
    }
    return out;
}

// ── the outer edge of the roads ─────────────────────────────────────────────

std::vector<Corridors::Impl::Edge> Corridors::Impl::edges() const {

    // The two corners of each junction have a number, and so do the two sides where one road goes on as another.
    std::vector<int> firstCorner(roads.size() + 1, 0);
    for (std::size_t r = 0; r < roads.size(); ++r) firstCorner[r + 1] = firstCorner[r] + 2 * static_cast<int>(roads[r].mouths.size());
    const auto cornerOf = [&](int road, int mouth, int k) { return roads[road].mouths[mouth].corner[k].found ? firstCorner[road] + 2 * mouth + k : -1; };
    const auto joinOf = [&](int road, int end, bool right) { return firstCorner.back() + 4 * road + 2 * end + (right ? 1 : 0); };

    const auto through = onward();

    // One side of a road between two junctions, in the order it is walked: along the road on its right, back on its left.
    struct Piece {
        int road, side;
        float from, to;
        int before = -1, after = -1;// the corners it comes from and goes on to
        bool ring = false;
    };
    std::vector<Piece> pieces;

    for (int r = 0; r < static_cast<int>(roads.size()); ++r) {
        const Road& road = roads[r];
        for (const int side : {1, -1}) {
            // The inside of a roundabout is nobody's roadside.
            if (road.isRing()) {
                const Frame f = road.frame(0.f);
                const float l = static_cast<float>(side) * (road.half() + 0.5f);
                if (road.rings(f.x - f.tz * l, f.z + f.tx * l)) continue;
            }

            // Where its edge stops, and where it begins again.
            struct Event {
                float s;
                bool begins;
                int corner;
            };
            std::vector<Event> events;
            for (int m = 0; m < static_cast<int>(road.mouths.size()); ++m) {
                const int k = side > 0 ? 1 : 0;
                events.push_back({road.wrap(road.mouths[m].corner[k].s0), road.mouths[m].out > 0, cornerOf(r, m, k)});
            }
            for (const auto& o : road.openings) {
                if (o.side != side) continue;
                const auto& corner = roads[o.road].mouths[o.mouth].corner;
                const int first = corner[0].s1 <= corner[1].s1 ? 0 : 1;
                events.push_back({road.wrap(o.s0), false, cornerOf(o.road, o.mouth, first)});
                events.push_back({road.wrap(o.s1), true, cornerOf(o.road, o.mouth, 1 - first)});
            }
            // The corners of two junctions may meet in one place: it begins again there, if only to end.
            const auto when = [](const Event& e) { return e.begins ? e.s - 0.05f : e.s; };
            std::sort(events.begin(), events.end(), [&](const Event& a, const Event& b) { return when(a) < when(b); });

            // Junctions near each other can overlap: how many it is in at the start, so that it is never in less than none.
            int in = 0, least = 0;
            for (const auto& e : events) least = std::min(least, in += e.begins ? -1 : 1);
            in = -least;

            std::vector<Piece> here;
            Piece now{r, side, 0.f, 0.f};
            for (const auto& e : events) {
                if (e.begins) {
                    if (--in == 0) {
                        now.from = e.s;
                        now.before = e.corner;
                    }
                } else if (in++ == 0) {
                    now.to = e.s;
                    now.after = e.corner;
                    here.push_back(now);
                }
            }
            if (in == 0) {
                now.to = road.length;
                now.after = -1;
                now.ring = road.closed && events.empty();
                if (road.closed && !here.empty()) {// round past the start
                    here.front().from = now.from - road.length;
                    here.front().before = now.before;
                } else {
                    here.push_back(now);
                }
            }
            for (auto& p : here) {
                if (!road.closed) {
                    for (const int end : {0, 1}) {
                        if (end == 0 ? p.from > 0.f || p.before >= 0 : p.to < road.length || p.after >= 0) continue;
                        int& link = end == 0 ? p.before : p.after;
                        if (road.joined[end] >= 0) {
                            link = joinOf(r, end, side > 0);
                            continue;
                        }
                        // Its right is this one's when both run the same way.
                        const auto [b, other] = through[r][end];
                        if (b >= 0) link = joinOf(b, other, (end != other) == (side > 0));
                    }
                }
                if (side < 0) {
                    std::swap(p.from, p.to);
                    std::swap(p.before, p.after);
                }
                if (std::abs(p.to - p.from) > 0.5f || (p.before >= 0 && p.after >= 0)) pieces.push_back(p);
            }
        }
    }

    std::vector<int> next(pieces.size(), -1);
    std::vector<char> follows(pieces.size(), 0);
    {
        std::map<int, int> after;// the piece that begins at a corner
        for (int i = 0; i < static_cast<int>(pieces.size()); ++i) {
            if (pieces[i].before >= 0) after[pieces[i].before] = i;
        }
        for (int i = 0; i < static_cast<int>(pieces.size()); ++i) {
            if (const auto it = after.find(pieces[i].after); pieces[i].after >= 0 && it != after.end()) {
                next[i] = it->second;
                follows[it->second] = 1;
            }
        }
    }

    const auto walk = [&](const Piece& p, std::vector<Edge::Point>& to) {
        const Road& road = roads[p.road];
        const int n = std::max(1, static_cast<int>(std::lround(std::abs(p.to - p.from))));
        for (int i = 0; i <= n - (p.ring ? 1 : 0); ++i) {
            Edge::Point q;
            q.s = road.wrap(mix(p.from, p.to, static_cast<float>(i) / static_cast<float>(n)));
            if (!road.closed) q.s = std::clamp(mix(p.from, p.to, static_cast<float>(i) / static_cast<float>(n)), 0.f, road.length);
            const Frame f = road.frame(q.s);
            const auto side = static_cast<float>(p.side);
            q.nx = -f.tz * side;
            q.nz = f.tx * side;
            q.x = f.x + q.nx * road.half();
            q.z = f.z + q.nz * road.half();
            q.road = p.road;
            q.side = p.side;
            q.shoulder = road.options.shoulder;
            to.push_back(q);
        }
    };
    const auto turn = [&](const Piece& from, const Piece& onto, std::vector<Edge::Point>& to) {
        if (from.after >= firstCorner.back()) return;
        const int r = static_cast<int>(std::upper_bound(firstCorner.begin(), firstCorner.end(), from.after) - firstCorner.begin()) - 1;
        const Mouth& mouth = roads[r].mouths[(from.after - firstCorner[r]) / 2];
        const Corner& c = mouth.corner[(from.after - firstCorner[r]) % 2];
        const bool out = from.road != r;// from the earlier road into the later one
        const int n = std::max(2, static_cast<int>(std::lround(std::abs(c.a1 - c.a0) * c.r)));
        for (int i = 1; i < n; ++i) {
            const float g = static_cast<float>(i) / static_cast<float>(n), k = out ? 1.f - g : g, a = mix(c.a0, c.a1, k);
            Edge::Point q;
            q.nx = -std::cos(a);
            q.nz = -std::sin(a);
            q.x = c.x - q.nx * c.r;
            q.z = c.z - q.nz * c.r;
            q.road = (g < 0.5f ? from : onto).road;
            q.other = (g < 0.5f ? onto : from).road;
            q.side = (g < 0.5f ? from : onto).side;
            q.s = q.road == r ? c.s0 : c.s1;
            q.shoulder = mix(roads[from.road].options.shoulder, roads[onto.road].options.shoulder, g);
            q.corner = true;
            q.room = c.r;
            to.push_back(q);
        }
    };

    std::vector<Edge> out;
    std::vector<char> done(pieces.size(), 0);
    for (const bool loops : {false, true}) {// those with a beginning first
        for (int i = 0; i < static_cast<int>(pieces.size()); ++i) {
            if (done[i] || (!loops && follows[i])) continue;
            Edge e;
            e.closed = pieces[i].ring;
            for (int at = i;;) {
                done[at] = 1;
                walk(pieces[at], e.points);
                const int then = next[at];
                if (then < 0) break;
                turn(pieces[at], pieces[then], e.points);
                if (done[then]) {
                    e.closed = then == i;
                    break;
                }
                at = then;
            }
            // Just before a corner and after it the other road is still near by.
            const int n = static_cast<int>(e.points.size());
            for (int k = 0; k < n; ++k) {
                if (!e.points[k].corner) continue;
                for (const int way : {-1, 1}) {
                    for (int j = k + way, steps = 0; steps < 12 && (e.closed || (j >= 0 && j < n)); j += way, ++steps) {
                        auto& p = e.points[((j % n) + n) % n];
                        if (p.corner || p.other >= 0) break;
                        p.other = p.road == e.points[k].road ? e.points[k].other : e.points[k].road;
                    }
                }
            }
            out.push_back(std::move(e));
        }
    }
    return out;
}

// ── guardrails ──────────────────────────────────────────────────────────────

const std::vector<Corridors::Impl::Rail>& Corridors::Impl::rails() const {

    const std::lock_guard lock(laying);
    if (!kept) kept = findRails();
    return *kept;
}

std::vector<Corridors::Impl::Rail> Corridors::Impl::findRails() const {

    // Where a road bends so sharply that its outside needs more room, and 50 m either way.
    std::vector<std::array<std::vector<char>, 2>> outside(roads.size());
    for (std::size_t r = 0; r < roads.size(); ++r) {
        const Road& road = roads[r];
        const int n = static_cast<int>(road.stations.size()), reach = static_cast<int>(50.f / road.step);
        const float least = 1.f / zoneBend(road.options.speedLimit);
        for (const int k : {0, 1}) {
            auto& here = outside[r][k];
            here.assign(n, 0);
            for (int i = 0; i < n; ++i) {
                if ((k == 1 ? -1.f : 1.f) * road.stations[i].curvature < least) continue;// bends to the right: outside is the left
                for (int j = i - reach; j <= i + reach; ++j) {
                    if (road.closed) here[((j % n) + n) % n] = 1;
                    else if (j >= 0 && j < n) here[j] = 1;
                }
            }
        }
    }

    // Whether station `i` of road `b` is just past the place where p's road goes on as that one.
    const auto through = onward();
    const auto carriesOn = [&](const Edge::Point& p, int b, int i) {
        const Road &here = roads[p.road], &other = roads[b];
        const float s = static_cast<float>(i) * other.step;
        for (const int e : {0, 1}) {
            if (through[p.road][e].first == b && (e == 0 ? p.s : here.length - p.s) < here.options.width &&
                (through[p.road][e].second == 0 ? s : other.length - s) < other.options.width) return true;
        }
        return false;
    };

    std::vector<Rail> out;
    for (const Edge& edge : edges()) {
        const auto& points = edge.points;
        const int n = static_cast<int>(points.size());
        if (n < 8) continue;
        const auto offset = [&](const Edge::Point& p) { return std::min(std::max(p.shoulder, 0.3f) + kRailOut, std::max(p.room - 0.2f, 0.1f)); };

        std::vector<char> shut(n, 0), need(n, 0), led(n, 0);
        ThreadPool::shared().parallelFor(0, n, [&](int i) {
            const auto& p = points[i];
            const Road& road = roads[p.road];
            const auto& o = road.options;

            // Not where somebody crosses, nor on another road.
            shut[i] = !o.guardrails;
            // Nor far into a tunnel. Before one they lead past the concrete, and end inside.
            for (std::size_t k = 0; k < 2 * road.bores.size(); ++k) {
                const auto& bore = road.bores[k / 2];
                const float in = road.into(bore.portals[k % 2], p.s) + bore.shape.run;
                if (p.corner || in < -railLead(o.speedLimit) || in > road.on(bore.portals[0].s, bore.portals[1].s) + bore.shape.run) continue;
                if (in > kRailInside) shut[i] = 1;
                else if (!o.gravel) led[i] = in > 0.f ? 2 : 1;
            }
            for (const float s : road.crossings) {
                float d = std::abs(p.s - s);
                if (road.closed) d = std::min(d, road.length - d);
                if (d < 2.6f) shut[i] = 1;
            }
            const float off = offset(p), x = p.x + p.nx * off, z = p.z + p.nz * off;
            if (trailDistance(x, z) < 0.4f) shut[i] = 1;
            if (const auto* around = refs(x, z)) {
                for (const auto& ref : *around) {
                    // A side road is laid on to the middle of this one, and at a sharp angle comes near its other side.
                    if (ref.corner >= 0 || ref.road == p.other || roads[ref.road].hidden[ref.station]) continue;
                    if (ref.road != p.road && carriesOn(p, ref.road, ref.station)) continue;
                    if (ref.road == p.road) {// but another leg of a hairpin is another road
                        float d = std::abs(static_cast<float>(ref.station) * road.step - p.s);
                        if (road.closed) d = std::min(d, road.length - d);
                        if (d < 3.f * o.width || p.corner) continue;
                    }
                    if (away(ref, x, z, 0.4f) < 0.4f) shut[i] = 1;
                }
            }
            if (shut[i]) return;
            if (road.bridgeAt(road.wrap(p.s), 1.f)) {
                need[i] = 1;
                return;
            }

            // The ground beside it: how high and how steep the parts are that fall faster than 1:4.
            const int station = std::clamp(static_cast<int>(std::lround(p.s / road.step)), 0, static_cast<int>(road.stations.size()) - 1);
            // The verge that the terrain's cells ask for is not in the rule.
            const float zone = safetyZone(o.speedLimit) + (outside[p.road][p.side > 0 ? 1 : 0][station] ? kZoneInBend : 0.f) + margin;
            float before = heightAt(x, z), high = 0, wide = 0, level = 0;
            for (float d = off + 1.f; d < zone + 40.f; d += 1.f) {
                if (wide == 0.f && d - 1.f > zone) break;
                const float here = heightAt(p.x + p.nx * d, p.z + p.nz * d), fall = before - here;
                before = here;
                if (fall > 0.25f) {
                    high += fall;
                    wide += 1.f;
                    level = 0;
                } else if (wide > 0.f && (level += 1.f) > 3.f) {
                    break;
                }
            }
            if (wide == 0.f) return;
            // Few drive on gravel, and slowly: only where it is a long way down.
            need[i] = isDrop(high / wide, high, o.speedLimit) && (!o.gravel || high > 3.f);
        });

        const auto wrap = [&](int i) { return edge.closed ? ((i % n) + n) % n : i; };
        const auto inside = [&](int i) { return edge.closed || (i >= 0 && i < n); };
        const auto gap = [&](int i, int j) { return std::hypot(points[wrap(i)].x - points[wrap(j)].x, points[wrap(i)].z - points[wrap(j)].z); };

        // On past both ends of each drop.
        auto want = need;
        for (int i = 0; i < n; ++i) {
            if (!need[i]) continue;
            for (const int way : {-1, 1}) {
                if (inside(i + way) && need[wrap(i + way)]) continue;
                const auto& o = roads[points[i].road].options;
                // The edge is walked as the nearest traffic drives, but for the left side of a one-way road. On a narrow
                // road those who come the other way are as near.
                const bool before = (way < 0) != (o.oneWay && points[i].side < 0);
                float left = before || (o.width < 6.f && !o.oneWay) ? railBefore(o.speedLimit) : railAfter(o.speedLimit);
                bool round = points[i].corner;
                for (int j = i + way, steps = 0; left > 0.f && inside(j) && !shut[wrap(j)] && steps < n; j += way, ++steps) {
                    left -= gap(j, j - way);
                    if (points[wrap(j)].corner) round = true;
                    else if (round) {
                        left = std::min(left, kRailRound);
                        round = false;
                    }
                    want[wrap(j)] = 1;
                }
            }
        }
        for (int i = 0; i < n; ++i) want[i] = want[i] || (led[i] != 0 && !shut[i]);
        // Over the short gaps, and round a corner where the ends of two would be in each other's way.
        for (int i = 0; i < n; ++i) {
            if (!want[i] || !inside(i + 1) || want[wrap(i + 1)]) continue;
            float run = 0;
            bool round = points[i].corner;
            int j = i + 1;
            for (; inside(j) && j < i + n && !want[wrap(j)]; ++j) {
                const auto& p = points[wrap(j)];
                run += gap(j, j - 1);
                round = round || p.corner;
                if (shut[wrap(j)] || run > (round ? 2.f * kRailEnd : kRailJoin)) break;
            }
            if (inside(j) && want[wrap(j)]) {
                for (int k = i + 1; k < j; ++k) want[wrap(k)] = 1;
            }
        }

        // Each stretch of them is a rail.
        const bool whole = edge.closed && std::all_of(want.begin(), want.end(), [](char w) { return w != 0; });
        int start = 0;
        if (edge.closed && !whole) {
            while (start < n && want[start]) ++start;
        }
        for (int k = 0; k < n; ++k) {
            const int i = start + k;
            if (!want[wrap(i)] || (!whole && inside(i - 1) && want[wrap(i - 1)] && k > 0)) continue;
            int j = i;
            float length = 0;
            while (j - start < n - 1 && inside(j + 1) && want[wrap(j + 1)]) {
                ++j;
                length += gap(j, j - 1);
            }
            k = j - start;
            if (length < 6.f) continue;

            // The ends beyond that, as far as there is room; what there is no room for comes off the rail.
            const float end = railEnd(roads[points[wrap(i)].road].options.speedLimit);
            const auto further = [&](int at, int way, float& went) {
                while (!whole && went < end && inside(at + way) && !shut[wrap(at + way)] && !want[wrap(at + way)]) {
                    at += way;
                    went += gap(at, at - way);
                }
                return at;
            };
            float ahead = 0, behind = 0;
            const int first = further(i, -1, ahead), last = further(j, 1, behind);
            length += ahead + behind;
            const float down = std::min(end, 0.35f * length);
            const bool leads[2] = {led[wrap(first)] == 2, led[wrap(last)] == 2};

            std::vector<Vector3> line;
            float run = 0;
            for (int q = first; q <= last + (whole ? 1 : 0); ++q) {
                const auto& p = points[wrap(q)];
                if (q > first) run += gap(q, q - 1);
                const float ramp = whole ? 0.f : std::max({leads[0] ? 0.f : 1.f - run / down, leads[1] ? 0.f : 1.f - (length - run) / down, 0.f});
                float off = std::min(offset(p) + kRailFlare * smooth(0.f, 1.f, ramp), std::max(p.room - 0.2f, 0.1f));
                if (const float turned = std::max(leads[0] ? 1.f - run / kRailInside : 0.f, leads[1] ? 1.f - (length - run) / kRailInside : 0.f); turned > 0.f) {
                    const auto* bore = roads[p.road].tunnelAt(p.s, 1.f);
                    if (bore) off = mix(off, std::max(off, bore->shape.side(kRailUp) - bore->shape.edge - 0.12f), smooth(0.f, 1.f, turned));
                }
                line.emplace_back(p.x + p.nx * off, ramp, p.z + p.nz * off);
            }

            // Evenly, four to each length of beam.
            std::vector<float> at{0.f};
            for (std::size_t q = 1; q < line.size(); ++q) at.push_back(at.back() + std::hypot(line[q].x - line[q - 1].x, line[q].z - line[q - 1].z));
            const int beams = std::max(2, static_cast<int>(std::lround(at.back() / kRailBeam))), count = 4 * beams;
            Rail rail;
            rail.closed = whole;
            std::vector<float> ground(count + 1), ramp(count + 1);
            std::size_t q = 1;
            for (int c = 0; c <= count; ++c) {
                const float s = at.back() * static_cast<float>(c) / static_cast<float>(count);
                while (q + 1 < line.size() && at[q] < s) ++q;
                const float t = std::clamp((s - at[q - 1]) / std::max(at[q] - at[q - 1], 1e-4f), 0.f, 1.f);
                Vector3 p = line[q - 1] + (line[q] - line[q - 1]) * t;
                ramp[c] = p.y;
                ground[c] = footing(p.x, p.z);
                rail.line.push_back(p);
            }
            for (int c = 0; c <= count; ++c) {// as even as the road, whatever the ground does
                float sum = 0, share = 0;
                for (int d = -4; d <= 4; ++d) {
                    const int e = whole ? (c + d + count) % count : c + d;
                    if (e < 0 || e > count) continue;
                    const float w = 5.f - static_cast<float>(std::abs(d));
                    sum += w * ground[e];
                    share += w;
                }
                rail.line[c].y = sum / share + kRailUp - (kRailUp + 0.25f) * ramp[c];
            }
            if (whole) rail.line.back() = rail.line.front();
            out.push_back(std::move(rail));
        }
    }
    return out;
}

// ── signs ───────────────────────────────────────────────────────────────────

std::vector<Corridors::Impl::SignPost> Corridors::Impl::signPosts() const {

    using Plates = std::vector<SignPost::Plate>;
    std::vector<SignPost> out;
    struct Taken {
        float x, z;
        Vector3 facing;// 0 for a pole
        bool low;
    };
    std::vector<Taken> taken;
    for (const auto& line : lines) {
        for (const auto& p : poles(line)) taken.push_back({p.x, p.z, {}, true});
    }

    // On the right of those who drive `way` along the road, +1 or -1, or on their left. Null where there is no room.
    const auto put = [&](int r, float s, int way, bool left, const Plates& plates, bool bothWays) -> SignPost* {
        const Road& road = roads[r];
        const auto& o = road.options;
        if (!o.signs || (o.oneWay && way < 0) || (!road.closed && (s < 1.f || s > road.length - 1.f)) || road.tunnelAt(road.wrap(s), kSignFree) || road.bridgeAt(road.wrap(s), 1.5f)) return nullptr;
        const Frame f = road.frame(s);
        const auto dir = static_cast<float>(way);
        const float l = (left ? -dir : dir) * (road.half() + o.shoulder + kSignOut), x = f.x - f.tz * l, z = f.z + f.tx * l;
        if (roadDistance(x, z) < 0.3f || streamDistance(x, z) < 0.5f || std::any_of(roads.begin(), roads.end(), [&](const Road& q) { return q.rings(x, z); })) return nullptr;
        const Vector3 facing(-f.tx * dir, 0, -f.tz * dir);
        const bool low = isArrow(plates.back().sign);
        for (const auto& t : taken) {
            const float dx = t.x - x, dz = t.z - z;
            if (std::hypot(dx, dz) < 1.5f) return nullptr;
            // Nor so close before or behind another for the same drivers that one hides the other.
            const float same = t.facing.dot(facing);
            if (!low && !t.low && (bothWays ? std::abs(same) : same) > 0.7f && std::abs(dx * facing.x + dz * facing.z) < kSignApart &&
                std::abs(dx * facing.z - dz * facing.x) < 1.5f) return nullptr;
        }
        SignPost post;
        post.road = r;
        post.foot.set(x, heightAt(x, z), z);
        post.facing = facing;
        post.bothWays = bothWays;
        post.plates = plates;
        taken.push_back({x, z, facing, low});
        if (bothWays) taken.push_back({x, z, facing * -1.f, low});
        out.push_back(std::move(post));
        return &out.back();
    };
    // Where something is in the way, further on in the direction `then`, but for no more than `most`.
    const auto stand = [&](int r, float s, int way, bool left, int then, const Plates& plates, float most = 12.f, bool bothWays = false) -> SignPost* {
        for (float d = 0.f; d <= most; d += 0.5f) {
            if (auto* post = put(r, s + static_cast<float>(then) * d, way, left, plates, bothWays)) return post;
        }
        return nullptr;
    };

    const auto through = onward();
    std::vector<Taken> changes;// the signs where one road goes on as another with another limit

    for (int r = 0; r < static_cast<int>(roads.size()); ++r) {
        const Road& road = roads[r];
        const auto& o = road.options;
        if (!o.signs) continue;

        // Who comes out of this road gives way.
        for (const auto& m : road.mouths) {
            if (m.kind != Junction::GiveWay && m.kind != Junction::Stop) continue;
            const Road& other = roads[m.onto];
            const int way = -m.out;
            Plates plates{{m.kind == Junction::Stop ? Sign::Stop : Sign::GiveWay}};
            const bool ring = other.isRing();
            if (ring) plates.push_back({Sign::Roundabout});
            // Where the road goes on across the other, a sign on the left as well.
            const bool across = !ring && std::any_of(other.openings.begin(), other.openings.end(), [&](const Opening& q) {
                float d = std::abs(0.5f * (q.s0 + q.s1) - m.mid);
                if (other.closed) d = std::abs(d - other.length * std::round(d / other.length));
                return q.side != m.side && q.kind != Junction::Driveway && d < 15.f;
            });
            for (const bool left : {false, true}) {
                if (left && !across) continue;
                const Corner& c = m.corner[(way > 0) != left ? 1 : 0];
                stand(r, c.s0 + static_cast<float>(m.out) * (c.found ? 0.5f : 2.f), way, left, m.out, plates);
            }
        }
        if (o.gravel) continue;

        // Both sides of a crossing, for both directions: just before it, or else beside it. Where the sign of a junction
        // right behind it would be hidden, a little further before it, but not in another junction.
        for (const float s : road.crossings) {
            for (const int way : {1, -1}) {
                const auto dir = static_cast<float>(way);
                const auto cross = [&](float from, int then, float most) { return stand(r, from, way, false, then, {{Sign::Crossing}}, most, true) != nullptr; };
                if (cross(s - 2.f * dir, -way, 3.f) || cross(s, way, 3.f)) continue;
                const auto before = [&](float at) {
                    const float d = dir * (s - at);
                    return d > -1.f && d < 20.f;
                };
                if (std::any_of(road.mouths.begin(), road.mouths.end(), [&](const Mouth& m) { return before(m.s); }) ||
                    std::any_of(road.openings.begin(), road.openings.end(), [&](const Opening& q) { return before(q.s0) || before(q.s1); })) continue;
                cross(s - 5.5f * dir, -way, 6.f);
            }
        }

        // Where the road before this one had another limit.
        for (const int end : {0, 1}) {
            const int before = through[r][end].first;
            if (before < 0 || roads[before].options.speedLimit == o.speedLimit) continue;
            const int way = end == 0 ? 1 : -1;
            if (const auto* post = stand(r, end == 0 ? 5.f : road.length - 5.f, way, false, way, {{Sign::SpeedLimit, o.speedLimit}}, 20.f)) {
                changes.push_back({post->foot.x, post->foot.z, post->facing, false});
            }
        }
    }

    // The rest is for those who drive on, from one road into the next where that goes on as it: a route.
    struct Leg {
        int road, way;// +1: along its stations
        float from;   // where on the route it begins
    };
    struct Route {
        std::vector<Leg> legs;
        float length = 0;
        bool closed = false;
    };
    struct Place {
        int road = -1;
        float s = 0;
        int way = 1;
    };
    const auto placeOn = [&](const Route& route, float d) -> Place {
        if (route.closed) d -= route.length * std::floor(d / route.length);
        else if (d < -0.01f || d > route.length + 0.01f) return {};
        std::size_t k = 0;
        while (k + 1 < route.legs.size() && route.legs[k + 1].from <= d) ++k;
        const Leg& leg = route.legs[k];
        const float length = roads[leg.road].length, s = std::clamp(d - leg.from, 0.f, length);
        return {leg.road, leg.way > 0 ? s : length - s, leg.way};
    };
    const auto isWrongWay = [&](const Place& p, int way) { return roads[p.road].options.oneWay && way * p.way < 0; };

    std::vector<Route> routes;
    {
        const auto isPlain = [&](int r) { return roads[r].options.signs && !roads[r].options.gravel && !roads[r].isRing(); };
        const auto next = [&](int r, int end) -> std::pair<int, int> {
            const auto n = through[r][end];
            if (n.first < 0 || !isPlain(n.first) || through[n.first][n.second] != std::pair{r, end}) return {-1, -1};
            return n;
        };
        std::vector<char> done(roads.size(), 0);
        for (int r = 0; r < static_cast<int>(roads.size()); ++r) {
            if (done[r] || !isPlain(r)) continue;
            int at = r, in = 0;// the end it is entered by
            while (true) {// back to where it begins
                const auto [b, end] = next(at, in);
                if (b < 0 || b == r) break;
                at = b;
                in = 1 - end;
            }
            Route route;
            const int first = at;
            while (true) {
                done[at] = 1;
                route.legs.push_back({at, in == 0 ? 1 : -1, route.length});
                route.length += roads[at].length;
                const auto [b, end] = next(at, 1 - in);
                route.closed = roads[at].closed || b == first;
                if (b < 0 || route.closed) break;
                at = b;
                in = end;
            }
            routes.push_back(std::move(route));
        }
    }

    for (const Route& route : routes) {
        const auto standOn = [&](float d, int way, bool left, int then, const Plates& plates, float most = 12.f) -> SignPost* {
            for (float e = 0.f; e <= most; e += 0.5f) {
                const Place p = placeOn(route, d + static_cast<float>(then) * e);
                if (p.road < 0) return nullptr;
                if (auto* post = put(p.road, p.s, way * p.way, left, plates, false)) return post;
            }
            return nullptr;
        };
        const auto onto = [&](const Leg& leg, float s) { return leg.from + (leg.way > 0 ? s : roads[leg.road].length - s); };
        // How far it is from one place to another for those who drive `way`; below 0 where it lies behind them.
        const auto drive = [&](float from, float to, int way) {
            const float d = static_cast<float>(way) * (to - from);
            return route.closed ? d - route.length * std::floor(d / route.length) : d;
        };

        // Where those who drive `way` come in: from a junction, or where a one-way road the other way ends.
        struct Start {
            float d;
            int way;
            float slow;// so far on they are still slow; 0 for the last
        };
        std::vector<Start> starts;
        for (const Leg& leg : route.legs) {
            for (const auto& m : roads[leg.road].mouths) starts.push_back({onto(leg, m.s), m.out * leg.way, 10.f});
            if (roads[leg.road].options.oneWay) starts.push_back({leg.way > 0 ? leg.from : leg.from + roads[leg.road].length, -leg.way, 0.f});
        }

        // ── the bends ───────────────────────────────────────────────────────
        struct Station {
            float d, step, curve, gentle;// the last is the radius that suits the speed
        };
        std::vector<Station> along;
        for (const Leg& leg : route.legs) {
            const Road& road = roads[leg.road];
            const int n = static_cast<int>(road.stations.size());
            for (int i = 0; i < n; ++i) {
                const int k = leg.way > 0 ? i : n - 1 - i;
                along.push_back({onto(leg, static_cast<float>(k) * road.step), road.step, road.stations[k].curvature * static_cast<float>(leg.way), comfortable(road.options.speedLimit)});
            }
        }
        struct Bend {
            float a, b, radius, angle, gentle;// from a to b, b above a; the angle above 0 to the right
        };
        std::vector<Bend> bends;
        {
            const int n = static_cast<int>(along.size());
            const auto station = [&](int i) {
                Station q = along[i % n];
                q.d += route.length * static_cast<float>(i / n);
                return q;
            };
            const auto isSharp = [](const Station& q) { return std::abs(q.curve) * q.gentle > 1.f; };
            int first = 0;
            if (route.closed) {// not from the middle of one
                while (first < n && isSharp(along[first])) ++first;
            }
            const int last = route.closed ? first + n : n;
            for (int i = first; i < last; ++i) {
                const Station begin = station(i);
                if (!isSharp(begin)) continue;
                const float sign = begin.curve > 0.f ? 1.f : -1.f;
                Station end = begin, tightest = begin;
                int over = i;
                float angle = 0;
                for (int j = i; j < last; ++j) {
                    const Station q = station(j);
                    if (q.d - end.d >= 15.f || sign * q.curve * q.gentle <= -0.5f) break;
                    angle += q.curve * q.step;
                    if (isSharp(q)) {
                        end = q;
                        over = j;
                    }
                    if (sign * q.curve > sign * tightest.curve) tightest = q;
                }
                if (std::abs(angle) > 0.35f) bends.push_back({begin.d, end.d, 1.f / std::abs(tightest.curve), angle, tightest.gentle});
                i = over;
            }
        }
        std::vector<std::array<float, 2>> speeds(bends.size(), {-1.f, -1.f});// of those who come to each, along the route and against it. Below 0: nobody
        for (const int way : {1, -1}) {
            const auto dir = static_cast<float>(way);
            const int count = static_cast<int>(bends.size());
            bool told = false;// by a sign for this one and the one before
            for (int k = 0; k < count; ++k) {
                const auto turn = [&](int i) -> const Bend& { return bends[way > 0 ? i : count - 1 - i]; };
                const Bend& bend = turn(k);
                const float into = way > 0 ? bend.a : bend.b, from = way > 0 ? bend.b : bend.a;
                const bool right = (bend.angle > 0.f) == (way > 0), warned = told;
                told = false;
                if (isWrongWay(placeOn(route, into), way)) continue;

                // How far one has driven since the last junction or the start.
                float driven = route.closed ? kFar : way > 0 ? into : route.length - into;
                for (const auto& s : starts) {
                    if (const float d = drive(s.d, into, way); d >= 0.f && s.way == way) driven = std::min(driven, d - s.slow);
                }
                // One is not told of it in the bend before.
                float run = driven;
                if (k > 0 || route.closed) {
                    const Bend& last = turn((k + count - 1) % count);
                    float d = dir * (into - (way > 0 ? last.b : last.a));
                    if (route.closed && d <= 0.f) d += route.length;
                    run = std::min(run, d);
                }
                if (!warned && run > 35.f) {
                    Sign sign = right ? Sign::BendRight : Sign::BendLeft;
                    if (k + 1 < count) {
                        const Bend& after = turn(k + 1);
                        if ((after.angle > 0.f) != (bend.angle > 0.f) && dir * ((way > 0 ? after.a : after.b) - from) < 100.f) {
                            sign = right ? Sign::BendsRight : Sign::BendsLeft;
                            told = true;
                        }
                    }
                    const Place there = placeOn(route, into - dir * std::min(75.f, run - 5.f));
                    const float ahead = roads[there.road].options.speedLimit <= 60 ? 75.f : 150.f;
                    standOn(into - dir * std::min(ahead, run - 5.f), way, false, way, {{sign}}, 20.f);
                }
                if (driven >= 15.f) {
                    const Place there = placeOn(route, route.closed ? into - dir * 40.f : std::clamp(into - dir * 40.f, 0.f, route.length));
                    speeds[way > 0 ? k : count - 1 - k][way > 0 ? 0 : 1] = speedAfter(run, roads[there.road].options.speedLimit);
                }
            }
        }

        // Arrows round the outside of the sharpest, through two thirds of it as one drives. They are for one direction only:
        // for those who come faster, or else for those who would leave the road on their own side.
        for (std::size_t k = 0; k < bends.size(); ++k) {
            const Bend& bend = bends[k];
            const auto [on, back] = speeds[k];
            if (bend.radius > 0.5f * bend.gentle || std::abs(bend.angle) < 0.6f || std::max(on, back) < 0.f) continue;
            const bool isEven = std::min(on, back) >= 0.f && std::abs(on - back) < 5.f;
            const int way = (isEven ? bend.angle < 0.f : on > back) ? 1 : -1;
            const auto dir = static_cast<float>(way);
            const bool right = (bend.angle > 0.f) == (way > 0);
            const float apart = bend.radius < 50.f ? 8.f : 7.5f + 0.05f * bend.radius, length = (bend.b - bend.a) * 2.f / 3.f;
            const int arrows = std::clamp(static_cast<int>(std::lround(length / apart)) + 1, 3, 7);
            const float gap = std::max(length / static_cast<float>(arrows - 1), 5.f);
            for (int q = 0; q < arrows; ++q) {
                const float d = (way > 0 ? bend.a : bend.b) + dir * (4.f + gap * static_cast<float>(q));
                auto* post = standOn(d, way, right, way, {{right ? Sign::ArrowRight : Sign::ArrowLeft}}, 2.f);
                if (!post) continue;
                // Square to the sight of those who are on their way to it.
                const Place eye = placeOn(route, route.closed ? d - dir * 40.f : std::clamp(d - dir * 40.f, 0.f, route.length));
                const Road& road = roads[eye.road];
                const Frame f = road.frame(eye.s);
                const float l = dir * static_cast<float>(eye.way) * 0.25f * road.options.width;
                const Vector3 sight(f.x - f.tz * l - post->foot.x, 0, f.z + f.tx * l - post->foot.z);
                if (sight.length() > 10.f) post->facing = sight * (1.f / sight.length());
            }
        }

        // ── after each junction: how fast, and that this road goes first ────
        struct Meeting {
            float a, b;
            bool first;  // this road does
            bool changes;// one that comes in has another limit
        };
        std::vector<Meeting> meetings;
        for (const Leg& leg : route.legs) {
            const Road& road = roads[leg.road];
            for (const auto& q : road.openings) {
                if (q.kind == Junction::Driveway) continue;
                Meeting one{onto(leg, q.s0), onto(leg, q.s1), q.kind != Junction::Equal, roads[q.road].options.speedLimit != road.options.speedLimit};
                if (one.a > one.b) std::swap(one.a, one.b);
                const auto round = [&](const Meeting& m) {// a circuit has no start to those who drive it
                    return route.closed ? route.length * std::round(0.5f * (m.a + m.b - one.a - one.b) / route.length) : 0.f;
                };
                const auto same = std::find_if(meetings.begin(), meetings.end(), [&](const Meeting& m) {
                    return one.a + round(m) < m.b + 15.f && one.b + round(m) > m.a - 15.f;
                });
                if (same == meetings.end()) {
                    meetings.push_back(one);
                    continue;
                }
                const float d = round(*same);
                *same = {std::min(same->a, one.a + d), std::max(same->b, one.b + d), same->first && one.first, same->changes || one.changes};
            }
        }
        // The metres from a place on to the next junction or the end of the route.
        const auto clear = [&](float d, int way) {
            float left = route.closed ? kFar : way > 0 ? route.length - d : d;
            const auto to = [&](float at) {
                if (const float e = drive(d, at, way); e > 0.f) left = std::min(left, e);
            };
            for (const auto& m : meetings) to(way > 0 ? m.a : m.b);
            for (const auto& s : starts) {
                if (s.slow > 0.f) to(s.d);
            }
            return left;
        };
        const auto goesOn = [&](float from, int way, float after, bool first, bool changed) {
            const auto dir = static_cast<float>(way);
            // In a short street sooner, when it has another limit.
            const float room = clear(from, way);
            if (room < after + 40.f) {
                if (!changed || room < 30.f) return;
                after = std::min(after, 0.5f * room);
            }
            const float d = from + dir * after;
            const Place here = placeOn(route, d), ahead = placeOn(route, d + dir * 50.f);
            if (here.road < 0 || isWrongWay(here, way)) return;
            const Road& road = roads[here.road];
            const int limit = road.options.speedLimit;
            // Not when the next road's sign says it, or right before one that says another.
            const Frame f = road.frame(here.s);
            const float face = -dir * static_cast<float>(here.way);
            const bool said = std::any_of(changes.begin(), changes.end(), [&](const Taken& t) {
                return std::hypot(t.x - f.x, t.z - f.z) < 25.f && t.facing.x * f.tx * face + t.facing.z * f.tz * face > 0.5f;
            });
            Plates plates;
            if ((limit != kGeneralLimit || changed) && !said && (ahead.road < 0 || roads[ahead.road].options.speedLimit == limit)) {
                plates.push_back({Sign::SpeedLimit, limit});
            }
            if (first) plates.push_back({Sign::Priority});
            if (!plates.empty()) standOn(d, way, false, way, plates);
        };
        for (const auto& m : meetings) {
            goesOn(m.b, 1, 30.f, m.first, m.changes);
            goesOn(m.a, -1, 30.f, m.first, m.changes);
        }
        for (const Leg& leg : route.legs) {
            const int limit = roads[leg.road].options.speedLimit;
            for (const auto& m : roads[leg.road].mouths) {
                if (m.kind == Junction::Driveway) continue;
                const Road& other = roads[m.onto];// at a roundabout, it is the other arms one comes from
                const bool changed = !other.isRing() ? other.options.speedLimit != limit : std::any_of(other.openings.begin(), other.openings.end(), [&](const Opening& q) {
                    return q.kind != Junction::Driveway && roads[q.road].options.speedLimit != limit;
                });
                goesOn(onto(leg, m.s), m.out * leg.way, 50.f, false, changed);
            }
        }
    }

    // How large each is, and one above the other from the lowest up.
    for (auto& post : out) {
        const auto& o = roads[post.road].options;
        const bool fast = o.speedLimit >= 60;
        float y = isArrow(post.plates.back().sign) ? kArrowUp : kSignUp;
        for (auto p = post.plates.rbegin(); p != post.plates.rend(); ++p) {
            float high = 1.f;// as a share of the width
            switch (p->sign) {
                case Sign::BendRight:
                case Sign::BendLeft:
                case Sign::BendsRight:
                case Sign::BendsLeft:
                    p->width = fast ? 0.9f : 0.7f;
                    high = 0.866f;
                    break;
                case Sign::GiveWay:
                    p->width = o.width >= 5.f ? 0.9f : 0.7f;
                    high = 0.866f;
                    break;
                case Sign::Stop: p->width = 0.9f; break;
                case Sign::Priority: p->width = (fast ? 0.5f : 0.4f) * std::sqrt(2.f); break;// it stands on its corner
                case Sign::Roundabout: p->width = 0.6f; break;
                case Sign::ArrowRight:
                case Sign::ArrowLeft:
                    p->width = fast ? 1.f : 0.65f;
                    high = 0.945f;
                    break;
                default: p->width = fast ? 0.8f : 0.6f;
            }
            p->high = high * p->width;
            p->facing = post.facing;
            p->middle = post.foot + post.facing * kSignFace + Vector3(0, y + 0.5f * p->high, 0);
            y += p->high + 0.04f;
        }
        post.top = post.foot.y + y - 0.1f;
        if (post.bothWays) {
            const auto front = post.plates;
            for (auto p : front) {
                p.facing.multiplyScalar(-1.f);
                p.middle += p.facing * (2.f * kSignFace);
                p.turned = true;// seen from over there, one walks the other way
                post.plates.push_back(p);
            }
        }
    }
    return out;
}

// ── what Corridors tells of them ────────────────────────────────────────────

std::vector<std::vector<Vector3>> Corridors::guardrails() const {

    std::vector<std::vector<Vector3>> out;
    for (const auto& rail : laid().rails()) out.push_back(rail.line);
    return out;
}

std::vector<RoadSign> Corridors::signs() const {

    std::vector<RoadSign> out;
    for (const auto& post : laid().signPosts()) {
        const int road = laid().ownerOf(post.road, post.foot.x, post.foot.z);
        for (const auto& p : post.plates) out.push_back({p.sign, p.speed, road, p.width, p.high, p.middle, p.facing});
    }
    return out;
}
