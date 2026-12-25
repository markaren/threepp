#include "WarehousePlan.hpp"

#include "threepp/math/MathUtils.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <utility>

using namespace threepp;
using namespace threepp::industrial;
using namespace threepp::industrial::build;

namespace {

    using Way = Warehouse::Way;
    using Truck = Warehouse::Truck;
    using Opening = FactoryHall::Opening;
    using Kind = Opening::Kind;
    using Wall = FactoryHall::Side;

    constexpr float kBay = 2.7f, kBayPitch = 2.8f, kFrame = 0.1f;// clear, from frame to frame, over a frame
    constexpr float kDepth = 1.1f;
    constexpr float kLongest = 42.f;// of a row before a lane parts it
    constexpr float kFoot = 1.2f;   // of a way on foot
    constexpr float kRowEnd = 0.4f; // from a row's end to the lane, for its barrier
    constexpr float kBackRoom = 0.9f, kFrontRoom = 0.55f;// kept off the walls, for the columns
    constexpr float kRail = 0.3f;                        // for the barrier between the front lane and the way on foot
    constexpr float kLine = 0.1f;
    constexpr float kFreeSpan = 24.f;// of the trusses, at most
    constexpr float kDockWay = 3.2f; // kept free behind a dock
    constexpr float kGateWide = 3.f, kGateHigh = 3.6f, kDriveWide = 3.6f, kDriveHigh = 4.2f;

    float aisleFor(Truck truck) {

        switch (truck) {
            case Truck::Counterbalance: return 3.8f;
            case Truck::Turret: return 1.8f;
            default: return 2.9f;
        }
    }

    // Two trucks and 0.9 m, or what one needs to turn into an aisle.
    float laneFor(Truck truck) {

        switch (truck) {
            case Truck::Counterbalance: return 4.f;
            case Truck::Turret: return 5.f;
            default: return 3.6f;
        }
    }

    // Free height over the goods, by how high the topmost beam is.
    float clearanceAt(float height) { return height <= 3.f ? 0.075f : height <= 6.f ? 0.1f : height <= 9.f ? 0.125f : 0.15f; }

    Warehouse::Params bounded(Warehouse::Params p) {

        p.clearHeight = std::clamp(p.clearHeight, 4.8f, 16.f);
        p.dockHeight = std::clamp(p.dockHeight, 1.f, 1.35f);
        p.dockOpen = std::clamp(p.dockOpen, 0.f, 1.f);
        p.yard = std::clamp(p.yard, 0.f, 200.f);
        p.levels = std::clamp(p.levels, 0, 20);
        p.levelHeight = std::clamp(p.levelHeight, 0.8f, 3.f);
        p.staging = std::clamp(p.staging, 4.f, 30.f);
        p.fill = std::clamp(p.fill, 0.f, 1.f);
        p.stagingFill = std::clamp(p.stagingFill, 0.f, 1.f);
        p.length = std::clamp(p.length, 1.f, 400.f);
        p.width = std::clamp(p.width, 1.f, 250.f);
        return p;
    }

    // Rows of columns, z, each in the middle of a bay of the racks, as few as leave no truss much more than kFreeSpan
    // to reach over. None can stand on the floor for goods: over a deep one the trusses reach as far as they must.
    std::vector<float> innerColumns(const WarehousePlan& plan) {

        constexpr float most = kFreeSpan + 2.f;
        const float half = plan.halfZ();
        std::vector<float> places;
        for (const auto& b : plan.blocks) {
            for (int i = 0; i < b.bays; ++i) places.push_back(b.from + 0.5f * kFrame + (static_cast<float>(i) + 0.5f) * kBayPitch);
        }
        std::vector<float> first;
        float from = -half;
        if (places.front() - from > most) {
            from = places.front();
            first.push_back(from);
        }
        for (int spans = std::max(1, static_cast<int>(std::ceil((half - from) / kFreeSpan)));; ++spans) {
            auto rows = first;
            float last = from, widest = 0.f;
            for (int i = 1; i < spans; ++i) {
                const float wanted = from + (half - from) * static_cast<float>(i) / static_cast<float>(spans);
                const float at = *std::min_element(places.begin(), places.end(), [&](float a, float b) { return std::abs(a - wanted) < std::abs(b - wanted); });
                if (at < last + 0.1f) continue;
                widest = std::max(widest, at - last);
                last = at;
                rows.push_back(at);
            }
            if (std::max(widest, half - last) <= most || spans > static_cast<int>(places.size())) return rows;
        }
    }

    struct Graph {
        std::vector<Vector2>& nodes;
        std::vector<Warehouse::Lane>& lanes;

        int node(float x, float z) {
            for (std::size_t i = 0; i < nodes.size(); ++i) {
                if (std::hypot(nodes[i].x - x, nodes[i].y - z) < 1e-3f) return static_cast<int>(i);
            }
            nodes.emplace_back(x, z);
            return static_cast<int>(nodes.size()) - 1;
        }

        void lane(const Vector2& from, const Vector2& to, float width, Way way) {
            const int a = node(from.x, from.y);
            const int b = node(to.x, to.y);
            if (a != b) lanes.push_back({a, b, width, way});
        }

        // Along x, through every one of the places.
        void along(std::vector<float> xs, float z, float width, Way way) {
            std::sort(xs.begin(), xs.end());
            for (std::size_t i = 0; i + 1 < xs.size(); ++i) lane({xs[i], z}, {xs[i + 1], z}, width, way);
        }
    };

}// namespace

float WarehousePlan::halfX() const {

    // From the end frames to the gables' inner faces, as the hall has it.
    return 0.5f * static_cast<float>(aisles) * module + FactoryHall::gableDepth;
}

std::vector<float> build::distances(const std::vector<Vector2>& nodes, const std::vector<Warehouse::Lane>& lanes, const std::vector<Vector2>& exits) {

    std::vector<std::vector<std::pair<int, float>>> next(nodes.size());
    for (const auto& l : lanes) {
        const float length = nodes[static_cast<std::size_t>(l.from)].distanceTo(nodes[static_cast<std::size_t>(l.to)]);
        next[static_cast<std::size_t>(l.from)].emplace_back(l.to, length);
        next[static_cast<std::size_t>(l.to)].emplace_back(l.from, length);
    }
    std::vector<float> out(nodes.size(), std::numeric_limits<float>::infinity());
    using Entry = std::pair<float, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<>> open;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        for (const auto& e : exits) {
            if (nodes[i].distanceTo(e) < 1e-2f) {
                out[i] = 0.f;
                open.emplace(0.f, static_cast<int>(i));
            }
        }
    }
    while (!open.empty()) {
        const auto [d, at] = open.top();
        open.pop();
        if (d > out[static_cast<std::size_t>(at)]) continue;
        for (const auto& [to, length] : next[static_cast<std::size_t>(at)]) {
            if (d + length >= out[static_cast<std::size_t>(to)]) continue;
            out[static_cast<std::size_t>(to)] = d + length;
            open.emplace(d + length, to);
        }
    }
    return out;
}

float build::farthest(const std::vector<Vector2>& nodes, const std::vector<Warehouse::Lane>& lanes, const std::vector<Vector2>& exits) {

    const auto far = distances(nodes, lanes, exits);
    float most = 0.f;
    for (const auto& l : lanes) {
        const auto a = static_cast<std::size_t>(l.from), b = static_cast<std::size_t>(l.to);
        most = std::max(most, 0.5f * (far[a] + far[b] + nodes[a].distanceTo(nodes[b])));
    }
    return most;
}

WarehousePlan build::planWarehouse(const Warehouse::Params& params) {

    WarehousePlan plan;
    plan.params = bounded(params);
    const auto& p = plan.params;
    const float lane = laneFor(p.truck);

    // ------------------------------------------------ along the hall
    plan.aisle = aisleFor(p.truck);
    plan.module = 2.f * (kDepth + kOverhang) + kFlue + plan.aisle;
    const int perFrame = plan.module < 5.f ? 2 : 1;// aisles between two of the hall's frames
    const int frames = std::max(1, static_cast<int>(std::lround(p.length / (plan.module * static_cast<float>(perFrame)))));
    plan.aisles = frames * perFrame;

    // ------------------------------------------------ across it
    const float before = kBackRoom + p.staging + kFoot + lane + kRowEnd, after = kRowEnd + lane + kRail + kFoot + kFrontRoom;
    const float parting = lane + 2.f * kRowEnd;
    const auto bays = [&](int blocks) {
        const float room = p.width - before - after - static_cast<float>(blocks - 1) * parting - static_cast<float>(blocks) * kFrame;
        return static_cast<int>(std::floor(room / kBayPitch + 1e-3f));
    };
    int blocks = 1;
    while (static_cast<float>(bays(blocks)) * kBayPitch > static_cast<float>(blocks) * kLongest) ++blocks;
    const int total = std::max(2 * blocks, bays(blocks));
    const float racked = static_cast<float>(total) * kBayPitch + static_cast<float>(blocks) * kFrame + static_cast<float>(blocks - 1) * parting;
    const float span = std::max(p.width, before + racked + after);
    const float halfZ = 0.5f * span;
    {
        float z = halfZ - after - racked;
        int first = 0;
        for (int i = 0; i < blocks; ++i) {
            const int here = total / blocks + (i < total % blocks ? 1 : 0);
            const float length = static_cast<float>(here) * kBayPitch + kFrame;
            plan.blocks.push_back({z, z + length, here, first});
            z += length + parting;
            first += here;
        }
    }
    // The lanes' middles, and the ways on foot.
    const float laneBack = plan.blocks.front().from - kRowEnd - 0.5f * lane, laneFront = plan.blocks.back().to + kRowEnd + 0.5f * lane;
    const float footBack = laneBack - 0.5f * lane - 0.5f * kFoot, footFront = laneFront + 0.5f * lane + kRail + 0.5f * kFoot;
    std::vector<float> between;
    for (std::size_t i = 0; i + 1 < plan.blocks.size(); ++i) between.push_back(0.5f * (plan.blocks[i].to + plan.blocks[i + 1].from));

    // ------------------------------------------------ the racks
    auto& rack = plan.racks;
    rack.bayWidth = kBay;
    rack.depth = kDepth;
    rack.levelHeight = p.levelHeight;
    rack.levels = std::max(1, p.levels);
    const float room = p.clearHeight - 0.5f;// for the forks to lift the topmost goods in
    if (p.levels <= 0) {
        while (static_cast<float>(rack.levels + 2) * p.levelHeight - 0.2f <= room) ++rack.levels;
    }
    while (rack.levels > 1 && static_cast<float>(rack.levels + 1) * p.levelHeight - 0.2f > room) --rack.levels;
    rack.clearance = clearanceAt(static_cast<float>(rack.levels) * p.levelHeight);
    rack.fill = p.fill;
    rack.labels = false;// there are better ones, with the places' codes
    rack.seed = p.seed;
    rack.uprightColor = p.uprightColor;
    rack.beamColor = p.beamColor;
    rack.guardColor = p.guardColor;
    for (int row = 0; row <= plan.aisles; ++row) {
        for (const float side : {-1.f, 1.f}) {// of the aisle; the row's half that is on its +x side comes first
            const int aisle = side < 0.f ? row : row - 1;
            if (aisle < 0 || aisle >= plan.aisles) continue;
            for (const auto& b : plan.blocks) {
                rack.runs.push_back({plan.rowX(row) - side * 0.5f * (kFlue + kDepth), 0.5f * (b.from + b.to), -side * 0.5f * math::PI, b.bays});
                plan.rows.push_back({aisle, side, b.firstBay});
            }
        }
    }

    // ------------------------------------------------ the hall
    auto& hall = plan.hall;
    hall.bays = frames;
    hall.bayLength = plan.module * static_cast<float>(perFrame);
    hall.span = span;
    hall.clearHeight = p.clearHeight;
    hall.roofPitch = 0.035f;
    hall.innerColumns = innerColumns(plan);
    hall.raised = p.dockHeight;
    hall.lampRows = std::max(1, static_cast<int>(std::lround(span / 4.5f)));
    hall.lampsPerBay = perFrame;// over the middles of the aisles
    hall.lampIntensity = p.lampIntensity;
    hall.daylight = p.daylight;
    hall.aisleWidth = 0.f;
    hall.steelColor = p.steelColor;
    hall.wallColor = p.wallColor;
    hall.outsideColor = p.outsideColor;
    hall.seed = p.seed;

    // The docks, each at the end of an aisle.
    const int docks = std::clamp(p.docks, 0, plan.aisles);
    std::vector<int> dockAt;
    for (int k = 0; k < docks; ++k) dockAt.push_back(static_cast<int>((static_cast<float>(k) + 0.5f) * static_cast<float>(plan.aisles) / static_cast<float>(docks)));
    hall.standard = false;
    const float gateHigh = std::min(kGateHigh, p.clearHeight - 0.75f);
    for (const int i : dockAt) hall.openings.push_back({Kind::Gate, Wall::Back, plan.aisleX(i), kGateWide, gateHigh, 0.f, p.dockOpen});
    if (p.driveIn) hall.openings.push_back({Kind::Gate, Wall::Right, laneBack, kDriveWide, std::min(kDriveHigh, p.clearHeight - 0.75f), 0.f, p.dockOpen});
    const auto door = [&](Wall side, float at) { hall.openings.push_back({Kind::Door, side, at, 1.f, 2.1f, 0.f, 0.f}); };
    for (const Wall side : {Wall::Left, Wall::Right}) {
        door(side, footBack);
        door(side, footFront);
        for (const float z : between) door(side, z);
    }
    // Doors in the front wall until every place is near enough to one.
    const auto openings = hall.openings;
    const float halfX = plan.halfX();
    const float laneEnd = plan.rowX(plan.aisles) - 0.5f;// half a way on foot from the frames before the gables
    for (int doors = std::max(1, static_cast<int>(std::lround(2.f * halfX / 45.f)));; ++doors) {
        doors = std::min(doors, plan.aisles);
        hall.openings = openings;
        for (int k = 0; k < doors; ++k) {
            door(Wall::Front, plan.aisleX(static_cast<int>((static_cast<float>(k) + 0.5f) * static_cast<float>(plan.aisles) / static_cast<float>(doors))));
        }
        const float sill = p.clearHeight - 1.5f;
        for (int i = 0; i < frames; ++i) {
            const float x = (static_cast<float>(i) + 0.5f) * hall.bayLength - 0.5f * static_cast<float>(frames) * hall.bayLength;
            for (const Wall side : {Wall::Front, Wall::Back}) hall.openings.push_back({Kind::Window, side, x, hall.bayLength - 1.1f, 1.15f, sill, 0.f});
        }
        plan.openings = FactoryHall::openings(hall);

        // ------------------------------------------------ the map
        plan.nodes.clear();
        plan.lanes.clear();
        plan.exits.clear();
        Graph map{plan.nodes, plan.lanes};
        const float end = laneEnd;
        std::vector<float> middles;
        for (int i = 0; i < plan.aisles; ++i) middles.push_back(plan.aisleX(i));
        auto ends = middles;
        ends.insert(ends.end(), {-end, end});
        std::vector<float> across{laneBack};
        across.insert(across.end(), between.begin(), between.end());
        across.push_back(laneFront);
        for (const float z : across) map.along(ends, z, lane, Way::Cross);
        for (const float x : middles) {
            for (std::size_t k = 0; k + 1 < across.size(); ++k) map.lane({x, across[k]}, {x, across[k + 1]}, plan.aisle - 0.1f, Way::Aisle);
        }

        auto backFeet = middles, frontFeet = middles;
        for (const auto& o : plan.openings) {
            if (o.kind != Kind::Door) continue;
            if (o.side == Wall::Front) {
                const Vector2 out(o.at, halfZ - 0.1f);
                plan.exits.push_back(out);
                map.lane({o.at, footFront}, out, 1.f, Way::Foot);
                frontFeet.push_back(o.at);
                continue;
            }
            const float x = o.side == Wall::Right ? halfX - 0.1f : 0.1f - halfX, in = o.side == Wall::Right ? end : -end;
            plan.exits.emplace_back(x, o.at);
            // The way it is the end of, and straight out from there: the steel may have moved the door along the wall.
            float z = footBack;
            for (const float each : {footFront}) z = std::abs(each - o.at) < std::abs(z - o.at) ? each : z;
            for (const float each : between) z = std::abs(each - o.at) < std::abs(z - o.at) ? each : z;
            if (z == footBack) backFeet.push_back(in);
            if (z == footFront) frontFeet.push_back(in);
            map.lane({in, z}, {in, o.at}, 1.f, Way::Foot);
            map.lane({in, o.at}, {x, o.at}, 1.f, Way::Foot);
        }
        map.along(backFeet, footBack, kFoot, Way::Foot);
        map.along(frontFeet, footFront, kFoot, Way::Foot);
        for (int i = 0; i < plan.aisles; ++i) {
            const float x = middles[static_cast<std::size_t>(i)];
            map.lane({x, laneFront}, {x, footFront}, 1.1f, Way::Foot);
            const bool isDock = std::find(dockAt.begin(), dockAt.end(), i) != dockAt.end();
            map.lane({x, laneBack}, {x, footBack}, isDock ? kGateWide : kFoot, isDock ? Way::Dock : Way::Foot);
            if (isDock) map.lane({x, footBack}, {x, 0.3f - halfZ}, kLevellerWidth, Way::Dock);
        }
        if (farthest(plan.nodes, plan.lanes, plan.exits) <= kExitMost || doors == plan.aisles) break;
    }
    for (const auto& o : plan.openings) {
        if (o.kind == Kind::Gate && o.side == Wall::Right) {
            plan.driveIn = o;
            Graph map{plan.nodes, plan.lanes};
            map.lane({laneEnd, laneBack}, {halfX + 1.f, o.at}, o.width - 0.2f, Way::DriveIn);
        }
    }

    // ------------------------------------------------ docks, and the floor by them
    constexpr float wall = FactoryHall::wallThickness;
    const float pitTo = -halfZ - wall + kLevellerLength;
    int number = 0;
    for (const auto& o : plan.openings) {
        if (o.kind != Kind::Gate || o.side != Wall::Back) continue;
        plan.docks.push_back({++number, o.at, {o.at, pitTo + 1.f}, o.width, o.height});
        const float half = 0.5f * kLevellerWidth + kPitGap;
        hall.pits.push_back({o.at - half, o.at + half, -halfZ - wall, pitTo + kPitGap});
    }
    std::sort(plan.docks.begin(), plan.docks.end(), [](const auto& a, const auto& b) { return a.x < b.x; });
    for (std::size_t i = 0; i < plan.docks.size(); ++i) plan.docks[i].number = static_cast<int>(i) + 1;

    auto& paint = hall.markings;
    const float halfLength = plan.rowX(plan.aisles) + 0.2f;
    const auto line = [&](float x0, float x1, float z0, float z1) { paint.push_back({x0, x1, z0, z1}); };
    const auto lengthwise = [&](float z) { line(-halfLength, halfLength, z - 0.5f * kLine, z + 0.5f * kLine); };
    lengthwise(footBack - 0.5f * kFoot);
    lengthwise(footBack + 0.5f * kFoot);
    lengthwise(laneFront + 0.5f * lane);
    lengthwise(footFront - 0.5f * kFoot);
    // Stripes where people cross the ways to the docks, and from the aisles to the doors.
    const auto isDoorway = [&](float x) {
        return std::any_of(plan.openings.begin(), plan.openings.end(), [&](const Opening& o) { return o.kind == Kind::Door && o.side == Wall::Front && std::abs(o.at - x) < 0.5f * plan.module; });
    };
    constexpr float bar = 0.3f;
    for (const auto& d : plan.docks) {
        for (int k = -2; k <= 2; ++k) {
            const float x = d.x + 0.6f * static_cast<float>(k);
            line(x - 0.5f * bar, x + 0.5f * bar, footBack - 0.5f * kFoot + 0.2f, footBack + 0.5f * kFoot - 0.2f);
        }
    }
    for (int i = 0; i < plan.aisles; ++i) {
        if (!isDoorway(plan.aisleX(i))) continue;
        const int bars = static_cast<int>((lane - 0.3f) / (2.f * bar));
        for (int k = 0; k < bars; ++k) {
            const float z = laneFront + (static_cast<float>(k) - 0.5f * static_cast<float>(bars - 1)) * 2.f * bar;
            line(plan.aisleX(i) - 0.6f, plan.aisleX(i) + 0.6f, z - 0.5f * bar, z + 0.5f * bar);
        }
    }

    // Places for goods between the ways to the docks, short side to the lane.
    constexpr float wide = kPalletWidth + 0.14f, deep = kPalletLength + 0.12f;
    const int columns = static_cast<int>((plan.module - kDockWay) / wide);
    const float stageFrom = -halfZ + kBackRoom, stageTo = footBack - 0.5f * kFoot - 0.25f;
    const int rows = static_cast<int>((stageTo - stageFrom - kLine) / deep);
    for (int row = 1; row < plan.aisles && columns > 0 && rows > 0; ++row) {
        const float x0 = plan.rowX(row) - 0.5f * wide * static_cast<float>(columns), z0 = stageTo - deep * static_cast<float>(rows);
        const float x1 = x0 + wide * static_cast<float>(columns);
        for (int c = 0; c <= columns; ++c) {
            const float x = x0 + wide * static_cast<float>(c);
            line(x - 0.03f, x + 0.03f, z0, stageTo);
        }
        line(x0 - 0.03f, x1 + 0.03f, z0 - 0.06f, z0);
        int dock = 0;
        float near = std::numeric_limits<float>::infinity();
        for (const auto& d : plan.docks) {
            if (std::abs(d.x - plan.rowX(row)) < near - 1e-3f) {
                near = std::abs(d.x - plan.rowX(row));
                dock = d.number;
            }
        }
        for (int c = 0; c < columns; ++c) {
            for (int r = 0; r < rows; ++r) {
                Warehouse::Staged s;
                s.dock = dock;
                s.position.set(x0 + wide * (static_cast<float>(c) + 0.5f), 0.f, stageTo - deep * (static_cast<float>(r) + 0.5f));
                s.yaw = 0.5f * math::PI;
                plan.staged.push_back(s);
            }
        }
    }

    // ------------------------------------------------ barriers
    for (int row = 0; row <= plan.aisles; ++row) {
        const float reach = 0.5f * kFlue + kDepth;
        const float x0 = row > 0 ? -reach : 0.12f, x1 = row < plan.aisles ? reach : -0.12f;
        for (const auto& b : plan.blocks) {
            for (const float z : {b.from - 0.24f, b.to + 0.24f}) {
                auto rail = GuardRail::Params::barrier();
                rail.color = p.guardColor;
                // Its front is to the right of the path: away from the racks.
                const bool back = z < b.from;
                const Vector2 a(plan.rowX(row) + x0, z), c(plan.rowX(row) + x1, z);
                rail.path = back ? std::vector<Vector2>{c, a} : std::vector<Vector2>{a, c};
                plan.barriers.push_back(rail);
            }
        }
    }
    auto rail = GuardRail::Params::barrier(2);
    rail.color = p.guardColor;
    const float railZ = laneFront + 0.5f * lane + 0.5f * kRail, railTo = plan.rowX(plan.aisles) - 0.1f;
    rail.path = {{railTo, railZ}, {-railTo, railZ}};// its front to the lane
    for (int i = 0; i < plan.aisles; ++i) rail.openings.push_back({0, railTo - plan.aisleX(i), 1.2f});
    plan.barriers.push_back(rail);

    // ------------------------------------------------ stairs
    for (const auto& o : plan.openings) {
        if (o.kind != Kind::Door) continue;
        // Away from the corner of the hall, the ramp and the downpipes, which are at every other frame.
        float way = o.at > 0.f ? -1.f : 1.f;
        if (o.side == Wall::Front) {
            float near = std::numeric_limits<float>::infinity();
            for (int i = 0; i <= frames; i += 2) {
                const float x = (static_cast<float>(i) - 0.5f * static_cast<float>(frames)) * hall.bayLength;
                if (std::abs(x - o.at) < near) {
                    near = std::abs(x - o.at);
                    way = x > o.at ? -1.f : 1.f;
                }
            }
        } else if (plan.driveIn && o.side == Wall::Right && std::abs(o.at - plan.driveIn->at) < 6.f) {
            way = o.at < plan.driveIn->at ? -1.f : 1.f;
        }
        plan.stairs.push_back({o, way});
    }
    return plan;
}
