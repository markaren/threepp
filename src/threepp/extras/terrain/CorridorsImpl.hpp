// What Corridors keeps: the land as it was, the roads along their stations, and the pole lines.
// CorridorPlan.cpp finds which road runs through where several meet, Corridors.cpp lays them out and grades the ground,
// CorridorTunnels.cpp takes them through the hills, and CorridorMeshes.cpp builds what is seen of them.
// CorridorSides.cpp says where the guardrails and signs stand, and CorridorFurniture.cpp builds those.
// CorridorTrails.cpp finds the trails' way and wears them into the ground, and CorridorTrailMeshes.cpp builds them.
// CorridorStreams.cpp does the same for the streams and says how the others get over them, CorridorStreamMeshes.cpp builds
// their beds, and CorridorBridges.cpp the bridges and culverts.

#ifndef THREEPP_CORRIDORSIMPL_HPP
#define THREEPP_CORRIDORSIMPL_HPP

#include "TunnelShape.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/terrain/Corridors.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>

namespace threepp::terrain {

    // A road's cross-section, in metres.
    inline constexpr float kSkirt = 0.35f;    // beyond the shoulder, where the gravel is laid onto the ground
    inline constexpr float kEdgeStrip = 0.45f;// the outermost strip of asphalt, with the edge line in it
    inline constexpr float kLineInset = 0.25f;// asphalt outside the edge line
    inline constexpr float kLineWidth = 0.1f;
    inline constexpr float kCrossfall = 0.025f;// from the middle down to each side, for the rain
    inline constexpr float kShoulderFall = 0.05f;
    inline constexpr float kBedDepth = 0.1f;// the ground under the asphalt lies so far below it

    // How far the ground is below the asphalt's edge, `beyond` metres outside it: up under the shoulder until it
    // is level with its foot, so that the two meet without a step.
    inline float bedDepth(float beyond, float shoulder) {
        const float foot = kShoulderFall * shoulder, over = std::max(shoulder, 0.6f);
        return foot + (kBedDepth - foot) * std::clamp((shoulder - beyond) / over, 0.f, 1.f);
    }

    // The gravel beside a road, sRGB: its shoulder, and what of it has strayed onto the ground.
    inline constexpr std::array<float, 3> kGravel{0.50f, 0.47f, 0.43f};
    inline constexpr std::array<float, 3> kStoneDust{0.55f, 0.51f, 0.45f};

    // The earth of a trail, on the whole.
    inline constexpr std::array<float, 3> kSoil{0.345f, 0.280f, 0.205f};

    inline constexpr float kFinest = 1.25f;// the terrain's vertices are no further apart than this along a road
    // Into how many parts a cell so wide is divided there.
    inline int partsOf(float cell) { return std::clamp(static_cast<int>(std::ceil(std::abs(cell) / kFinest - 1e-3f)), 1, 64); }

    inline constexpr float kFineAround = 7.f, kFineCell = 0.3f;// and by a tunnel's openings, so far from the concrete

    // Guardrails and signs, in metres.
    inline constexpr float kRailUp = 0.6f;   // the middle of the beam above the ground
    inline constexpr float kRailOut = 0.18f; // the back of it beyond the shoulder: the beam is 0.08 deep
    inline constexpr float kRailBeam = 4.f;  // long, with a post at each joint
    inline constexpr float kSignTube = 0.03f;// the post's radius
    inline constexpr float kSignFace = kSignTube + 0.035f;// from the middle of the post to the face

    inline std::int64_t squareKey(int ix, int iz) {
        return (static_cast<std::int64_t>(ix) << 32) ^ static_cast<std::uint32_t>(iz);
    }

    inline constexpr float kSquare = 16.f;
    inline int squareOf(float v) { return static_cast<int>(std::floor(v / kSquare)); }

    inline float smooth(float a, float b, float x) {
        const float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }

    inline float mix(float a, float b, float t) { return a + (b - a) * t; }

    // How far a slope has got `away` metres from a bed: it comes on over the first ones, rounding the edge.
    inline float climb(float away, float margin) {
        const float w = std::min(margin, 3.f);
        return std::sqrt(away * away + w * w) - w;
    }

    // The sides of a cutting or a bank keep their angle where that brings them to the land within kSlopeSoon metres.
    // Where it does not they are steeper, to 45 degrees; and then they go on, to kSlopeMost metres.
    inline constexpr int kSlopeSoon = 15, kSlopeMost = 45;

    // A line on the map, in points.
    struct MapPoint {
        double x = 0, z = 0;
        MapPoint operator+(const MapPoint& o) const { return {x + o.x, z + o.z}; }
        MapPoint operator-(const MapPoint& o) const { return {x - o.x, z - o.z}; }
        MapPoint operator*(double k) const { return {x * k, z * k}; }
        [[nodiscard]] double length() const { return std::hypot(x, z); }
    };
    using MapLine = std::vector<MapPoint>;

    // Where a road is to run evenly: from `lead` metres before the first of two places near it to as far behind the second,
    // straight or in one bend of this radius or more. And so many metres more, `out`, at each of them.
    struct Even {
        std::array<MapPoint, 2> places;
        double lead = 0, radius = 0;
        std::array<double, 2> out{};
    };
    // What this tunnel asks of its road, if it opens at about these places.
    [[nodiscard]] Even evenFor(const RoadOptions& road, const TunnelOptions& tunnel, const std::array<Vector3, 2>& places);
    // A line in points about a metre apart, made even there and otherwise as it was, but for some way before and after, in
    // which it gets from the one to the other. No bend of that is sharper than `own` if there is room, nor ever than `least`.
    // Where an end is bound it also leaves the way it did.
    [[nodiscard]] MapLine evened(const MapLine& line, bool closed, const std::vector<Even>& parts, double own, double least, const std::array<bool, 2>& isBound);

    // The ground as it was before any road.
    class OldLand {

    public:
        std::function<float(float, float)> height;

        OldLand() = default;
        explicit OldLand(const Mesh& terrain);

        [[nodiscard]] float at(float x, float z) const { return height ? height(x, z) : lattice(x, z); }

        [[nodiscard]] float cell() const { return std::max(std::abs(da), std::abs(db)); }

        // Whether a mesh, if it is one, has ground there.
        [[nodiscard]] bool covers(float x, float z) const {
            const float a = ((aIsX ? x : z) - a0) / da, b = ((aIsX ? z : x) - b0) / db;
            return na == 0 || (a >= 0.f && b >= 0.f && a <= static_cast<float>(na - 1) && b <= static_cast<float>(nb - 1));
        }

        // The mesh's vertices run along the first axis, a, then along b. `aIsX`: which of them is x.
        bool aIsX = true, otherDiagonal = false;
        float a0 = 0, b0 = 0, da = 1, db = 1;
        int na = 0, nb = 0;

    private:
        std::vector<float> y_;

        [[nodiscard]] float lattice(float x, float z) const;
    };

    // A road is laid out in stations a metre or so apart.
    struct Station {
        float x = 0, z = 0;
        float tx = 1, tz = 0;// ahead; the right-hand side is (-tz, tx)
        float curvature = 0; // above 0 it bends to the right
        float h = 0;         // the surface in the middle
        float grade = 0;
        float bank = 0;// metres up for each metre to the right

        float bed = 0;// the ground is level so far to each side
        float left = 0, middle = 0, right = 0;// and that is its level: at the edges and between
        float cut = 1, fill = 1;// the slopes beside it, and how far out both have met the land
        float reach = 0;

        int mouth = -1;// the one near by, where an earlier road sets its level

        int bridge = 0;// 2: between the steps in the ground behind a bridge's abutments, 1: right before that

        int bore = -1;// the tunnel it is in, between the edges of its roof
        std::array<int, 2> portal{-1, -1};// the next opening back and the next one on, if near: 2 * bore + its end
    };

    struct Frame {
        float x, z, tx, tz, h, grade, bank;
    };

    // Where a point is on a road: so far along, so far to the right; `past` an end by so much, else 0.
    struct Foot {
        float s = 0, l = 0, past = 0;
    };

    // The asphalt's edge from a side road round into the road it meets: a circle that touches both.
    struct Corner {
        bool found = false;
        float x = 0, z = 0, r = 0;
        float a0 = 0, a1 = 0;// angles about its middle, from where it leaves the side road to where it reaches the other
        float s0 = 0, s1 = 0;// the stations of these, on the side road and on the other
    };

    // Where one arm of a road comes to an earlier road's edge.
    struct Mouth {
        int onto = -1;
        int out = 1;   // +1: the arm leaves with rising stations
        int side = 1;  // of the earlier road: +1 its right
        float s = 0;   // where the arm's middle passes the edge
        float mid = 0; // and the earlier road's own middle
        Junction kind = Junction::GiveWay;
        bool lined = false;// the edge line turns the corner
        Corner corner[2];  // to the left and right of the arm
    };

    // Seen from the earlier road: a stretch of its side that a later road comes in by.
    struct Opening {
        float s0 = 0, s1 = 0;// s1 above s0; on a circuit it can lie past the end
        int side = 1;
        Junction kind = Junction::GiveWay;
        bool lined = false;
        bool paved = true;// the later road is asphalt too
        int road = -1, mouth = -1;// which one, and by which of its mouths
    };

    // Where a road goes into a hill. The ground comes down to the concrete there, and rises or falls from it as evenly as
    // from the road before it, until it meets the hill.
    struct Portal {
        float s = 0;  // of the roof's edge, in the road's middle
        float way = 1;// +1: one drives in with rising stations
        std::vector<Vector3> rim;// the ground beside the road, along the concrete over the crown, and back on the other side
        float cut = 1, fill = 1; // the slopes from there up and down, and how far out both have met the land
        float reach = 0;
    };
    inline constexpr float kPortalNear = 45.f;// stations further off along the road have no say about the ground at it
    inline constexpr float kTunnelGrade = 0.05f;// no steeper, by handbook N500
    inline constexpr float kTunnelFall = 0.03f;// across it, by the same handbook
    inline constexpr float kRockBetween = 2.f;  // a tunnel and one that crosses over it
    inline constexpr float kPortalLead = 12.f;// before the legs, over which the bed gets as narrow as the tunnel

    // A tunnel of a road.
    struct Bore {
        TunnelOptions options;
        TunnelShape shape;
        float from = 0, to = 0;// about where it was asked for, `to` further along the road
        std::array<float, 2> level{};// from where to where the road is no steeper than it may be in a tunnel
        std::array<Portal, 2> portals{};

        [[nodiscard]] bool isSame(const Bore& o) const { return from == o.from && to == o.to && level == o.level && options == o.options; }
    };

    // The ground by a tunnel's openings has a step in it, hidden in the concrete.
    enum class Zone {
        Open, // the hill, and the road before it
        Tunnel// the road under it
    };
    // Which of them is meant by a road's openings, wherever a point is. Without a road: the one that it is in. The same for
    // the step at the wall round a culvert's mouth: 2 * culvert + its end.
    struct PortalSide {
        int road = -1;
        Zone zone = Zone::Open;
        int wall = -1;
        bool isBefore = true;// where the stream is, else where the road is
    };
    inline constexpr PortalSide kAllOpen{-2, Zone::Open};// by every road's

    // Where a road goes over a stream.
    struct Over {
        int stream = 0;
        float s = 0, at = 0;// of the road, and of the stream, where their middles meet
        float lowest = 0;   // the road's surface is no lower there
        bool isBridge = false;

        // Of a bridge: the abutments' faces, from s0 so far on, how deep it is from the road's surface to its underside, and
        // the level of the water when the stream is full to the top of its banks.
        float s0 = 0, length = 0;
        float deep = 0;
        float flood = 0;
    };
    inline constexpr float kWidestPiped = 1.6f;// of a stream; over a wider one there is a bridge
    inline constexpr float kPipeWall = 0.09f;
    inline constexpr float kBesideAbutment = 0.5f; // the step in the ground lies so far behind an abutment's face
    inline constexpr float kUnderBridge = 0.45f;// from the ground at an abutment up to the bridge
    inline constexpr float kEdgeBeam = 0.5f;// of a road's bridge, beyond the shoulder

    struct Road {
        RoadOptions options;
        bool isWalkway = false;// gives way to every road that is none
        bool closed = false;
        float step = 1, length = 0;
        std::vector<Station> stations;
        std::vector<Mouth> mouths;
        std::vector<Opening> openings;
        std::vector<float> crossings;
        std::vector<Bore> bores;
        std::vector<Over> overs;
        std::vector<char> hidden;// which stations lie under an earlier road
        int joined[2] = {-1, -1};// the earlier road whose end the start and the end carry on from
        // Which of the roads that were given this is of: up to `spot` the first, beyond it the second.
        std::array<int, 2> number{-1, -1};
        float spot = 0;

        [[nodiscard]] float half() const { return options.width * 0.5f; }
        // Whether (x, z) lies within a roundabout: a one-way circuit, short enough that those who drive in
        // must see over the middle of it. A race track is longer.
        [[nodiscard]] bool isRing() const { return closed && options.oneWay && length <= 320.f; }
        [[nodiscard]] bool rings(float x, float z) const;
        [[nodiscard]] bool meetsItself(bool endsMeet = false) const;// whose ends may be at one spot
        [[nodiscard]] float outer() const { return half() + options.shoulder + kSkirt; }
        // Of its bridges, from the middle to the outside.
        [[nodiscard]] float deckHalf() const { return half() + options.shoulder + (isWalkway ? 0.f : kEdgeBeam); }
        [[nodiscard]] bool hasCentre() const { return !options.gravel && !options.oneWay && options.width >= 6.f; }
        [[nodiscard]] bool hasEdges() const { return !options.gravel && options.width >= 5.f; }
        [[nodiscard]] float wrap(float s) const;
        // How far on `b` is from `a`: on a circuit never back.
        [[nodiscard]] float on(float a, float b) const { return closed ? wrap(b - a) : b - a; }
        // The shorter way between two places.
        [[nodiscard]] float apart(float a, float b) const {
            const float d = std::abs(a - b);
            return closed ? std::min(d, length - d) : d;
        }
        [[nodiscard]] const Portal& portal(int number) const { return bores[number / 2].portals[number % 2]; }
        // How far s is behind the edge of a portal's roof, along the road.
        [[nodiscard]] float into(const Portal& p, float s) const {
            float d = s - p.s;
            if (closed) d -= length * std::round(d / length);
            return p.way * d;
        }
        // Whether s lies in a tunnel, from the legs of the one end to those of the other, or no more than so far before.
        [[nodiscard]] bool isBy(const Bore& bore, float s, float before) const;
        // The tunnel that s lies in, or no more than so far before. boreAt() goes by the edges of its roof, tunnelAt() by
        // the legs of its ends.
        [[nodiscard]] const Bore* boreAt(float s, float before = 0.f) const;
        [[nodiscard]] const Bore* tunnelAt(float s, float before = 0.f) const;
        [[nodiscard]] const Bore* boreAsked(float s) const;// where it was asked for
        // The bridge that s is on, or no more than so far before or behind.
        [[nodiscard]] const Over* bridgeAt(float s, float before = 0.f) const;
        [[nodiscard]] Frame frame(float s) const;
        // Only from s0 to s1 of it. For a road without heights.
        void keep(float s0, float s1);
        // Its stations along a line in points evenly apart, without their heights.
        void follow(const MapLine& line);
        // The surface as the road itself would have it, at (s, l); beyond the asphalt level with its edge.
        [[nodiscard]] float own(const Frame& f, float l) const;
    };

    // What is worn into the ground by those who walk there, in metres.
    inline constexpr float kTrailCell = 0.2f; // the terrain's vertices are about so far apart along it
    inline constexpr float kTrailStep = 0.5f; // and its stations
    inline constexpr float kTrailFringe = 0.5f;// what is drawn of it on either side of what is worn bare
    inline constexpr float kTrailAround = 0.9f;// further out the ground is as it was, but on a steep slope
    inline constexpr float kTrailMost = 2.2f;  // and there
    inline constexpr float kTrailSink = 0.03f; // the ground under it lies so far below its surface
    inline constexpr float kTrailSquare = 4.f;

    struct Trail {
        TrailOptions options;
        std::vector<Vector3> points;
        Road line;// where it goes, its height that of the ground it was worn into
        std::vector<float> half;// how wide it is worn at each station, to one side
        std::vector<float> share;// 1, and at an end in the wood down to 0

        // Over a stream, from one place on the bank to the other: where one treads there.
        struct Logs {
            int stream = 0;
            float s0 = 0, s1 = 0;
            Vector3 from, to;
        };
        std::vector<Logs> logs;
    };
    inline constexpr float kLongestLogs = 5.f;// a trail gets a bridge for more, with something to hold on to

    // Running water, in metres.
    inline constexpr float kStreamStep = 0.25f;// its stations
    inline constexpr float kStreamAround = 1.6f;// the terrain's vertices are nearer to each other no further out than this
    inline constexpr float kStreamStrip = 0.95f;// what is drawn of its bed goes on so far outside the water
    inline constexpr float kStreamSink = 0.05f;// the ground lies so far below that
    inline constexpr float kNowhere = 1e6f;

    struct Stream {
        StreamOptions options;
        std::vector<Vector3> points;
        Road line;               // the way it runs
        std::vector<float> half; // of the water's width at each station
        std::vector<float> natural;// the level of its bed before anything was built over it
        std::vector<float> bed, top;// the deepest of the bed, and the water's surface as it usually runs
        std::vector<float> slant, arc;// how far its falls and bars lie further up at the right bank, and at both, as shares of `half`
        std::vector<float> lips;      // the stations where it falls
        float flow = 0;          // m^3/s
        float rough = 0.045f;    // Manning's n
        float mouth = -kNowhere; // the water that it runs out into
        int meets = 0;           // the station where it comes to the side of that, if it is a stream, else its last

        // The station whose bed and water are found so far to the right of s, and where to look for those of s.
        [[nodiscard]] float over(float s, float l) const;
        [[nodiscard]] float under(float s, float l) const;
        [[nodiscard]] float topAt(float s, float l) const;
    };
    // What the ground is wanted for: under what is drawn of a stream's bed, as the bed itself, or as if there were no stream.
    enum class Streambed { Drawn, Bare, None };

    // Under a road or several, from one wall to another.
    struct Culvert {
        int stream = 0, road = 0;
        float s = 0;
        float radius = 0;// inside
        struct End {
            float at = 0;   // the stream's station
            Vector3 middle; // on the stones in it
            Vector3 along;  // the wall's way, level, to the right for one who looks out of the pipe
            Vector3 out;    // square to that, to where the stream is
            float low = 0, high = 0;  // from where to where it is to be seen
            float left = 6, right = 6;// how far to each side; measured when all is dug
        };
        std::array<End, 2> ends;// the stream runs in by the first
    };
    inline constexpr float kPipeStones = 0.18f;// so much of a pipe's inner diameter is filled with the bed's stones
    // How light it is so far into a pipe: by how much of what is outside is seen from there.
    inline float lightInPipe(float depth, float radius) { return 0.06f + 0.8f / (1.f + depth * depth / (radius * radius)); }

    struct PoleLine {
        PoleLineOptions options;
        std::vector<Vector3> points;
    };

    struct Corridors::Impl {

        OldLand land;
        float margin = 1;// the bed is wider than the road by this, so that no triangle of a slope cuts into the road

        // A road as it was asked for, its line through these points alone, and where it is crossed.
        struct Given {
            std::vector<Vector3> points;
            Road line;
            std::vector<Vector3> crossings;
            bool hasCrossings = false;// a walkway's own
            struct Dig {
                Vector3 from, to;
                TunnelOptions options;
                // While the roads are laid out: where it opened, how many metres further out it has since, and which of a
                // laid road's tunnels it is.
                std::array<Vector3, 2> openings{};
                std::array<float, 2> out{};
                int road = -1, bore = -1;
            };
            std::vector<Dig> tunnels;
        };
        // A stretch of a laid road, driven from s0 to s1.
        struct Part {
            int road;
            float s0, s1;
        };
        std::vector<Given> given;
        std::vector<std::vector<Part>> parts;// what is laid of each of these, from its start to its end
        std::vector<Road> roads;             // as they are laid: each gives way to those before it
        std::vector<Road> planned;           // the same, only their lines
        std::vector<PoleLine> lines;

        // The geometries shape() has given finer cells, and what each was made from.
        struct Refined {
            std::weak_ptr<BufferGeometry> made;
            std::shared_ptr<BufferGeometry> from;
        };
        mutable std::vector<Refined> refined;

        [[nodiscard]] std::shared_ptr<FloatBufferAttribute> detailOf(const std::vector<float>& positions, const Matrix4& world) const;

        // The terrain with finer cells along the roads.
        [[nodiscard]] std::shared_ptr<BufferGeometry> refine(const BufferGeometry& from, const OldLand& grid, const Matrix4& world) const;

        // Makes the triangles by the tunnels' openings smaller and cuts those between two zones in two, each part on its own
        // side of the step.
        void open(BufferGeometry& terrain, const Matrix4& world) const;

        // The stations, and the junctions' corners, whose bed or slopes reach a 16 m square.
        struct Ref {
            int road, station;
            int corner = -1;// 2 * mouth + 0 or 1; `station` is then the one it turns off from
        };
        std::unordered_map<std::int64_t, std::vector<Ref>> squares;

        [[nodiscard]] const std::vector<Ref>* refs(float x, float z) const;

        // Plans the roads that were given and lays those of them that are new or have changed. That waits until
        // something is asked of them, from whichever thread.
        struct Plan;
        std::atomic<bool> stale = false;
        mutable std::mutex laying;
        void layOut();
        bool layRoads();// false if they are as they were
        // Whether a tunnel opens elsewhere than where its road was made even for. The next time it is made even for that;
        // if `isLate` only where it opens further out.
        bool findOpenings(bool isLate);
        void cross(int number, const Vector3& place);
        void crossOnFoot();
        // Where a place is on what was laid of a given road; -1 if nothing of it was.
        [[nodiscard]] static std::pair<int, float> placeOn(const std::vector<Road>& laid, const std::vector<Part>& parts, const Vector3& place);
        bool dug = false;// whether there is any tunnel
        // Which of the given roads this place on a laid one belongs to.
        [[nodiscard]] int ownerOf(int road, float x, float z) const;

        // The steps of laying a road: its stations on the map, its junctions, its height, its tunnels' openings, the
        // ground's slopes beside it, and the squares it reaches.
        static void lay(Road& road, const std::vector<Vector3>& points, const std::vector<Even>& even = {}, const std::array<bool, 2>& isBound = {});
        void meet(int road);
        void level(int road);
        [[nodiscard]] float bedBefore(const Road& road, const TunnelShape& shape, float past) const;
        void dig(int road);
        void checkTunnels() const;
        void slopes(int road);
        void index(int road);

        // A point by a road that has an opening near.
        struct ByTunnel {
            int road = -1, station = 0;// the nearest one
            Foot foot;
            Zone zone = Zone::Open;
            float nearest = 1e30f;// how far that station is, squared
        };
        // Those among a square's references, at most four. Returns how many.
        int byTunnels(float x, float z, const std::vector<Ref>& around, const PortalSide& side, std::array<ByTunnel, 4>& out) const;
        [[nodiscard]] Zone zoneAt(const Road& road, int station, const Foot& f, float x, float z) const;
        // The hill over the road at a point by one of its openings, also where the road is open to the sky.
        [[nodiscard]] float hillOver(const Road& road, const Foot& f, float x, float z) const;
        // What the ground may be at most and at least for a portal, and how far that is from the concrete.
        struct Slopes {
            float top, bottom, away;
        };
        [[nodiscard]] static Slopes fromRim(const Portal& portal, float x, float z);

        [[nodiscard]] std::vector<Vector3> poles(const PoleLine& line) const;

        // False when the point is out of the road's neighbourhood.
        [[nodiscard]] bool foot(int road, float x, float z, Foot& out) const;
        [[nodiscard]] static Foot footNear(const Road& road, int station, float x, float z);
        // The same on a road's line alone, from any distance. A foot farther off than `reach` need not be the nearest.
        static bool footOn(const Road& road, float x, float z, Foot& out, float reach = 1e30f);

        // How far a point is from a road's middle.
        [[nodiscard]] static float distance(const Foot& f) { return std::hypot(f.l, f.past); }

        // The height of a road's surface at a point whose foot on it is known.
        [[nodiscard]] float surface(int road, const Foot& f, float x, float z) const;

        [[nodiscard]] float heightAt(float x, float z, const PortalSide& side = {}) const;
        [[nodiscard]] float withoutTrails(float x, float z, const PortalSide& side = {}, Streambed bed = Streambed::Drawn) const;
        // Without the streams.
        [[nodiscard]] float graded(float x, float z, const std::vector<Ref>& around, const PortalSide& side) const;

        // A point by a road that has a bridge there.
        struct ByBridge {
            int road = -1, station = 0;
            float nearest = 1e30f;
            const Over* over = nullptr;
            float most = kNowhere;// the ground is no higher
        };
        int byBridges(float x, float z, const std::vector<Ref>& around, std::array<ByBridge, 4>& out) const;

        std::vector<Stream> streams;
        struct StreamRef {
            int stream, station;
        };
        std::unordered_map<std::int64_t, std::vector<StreamRef>> streamSquares;// those that reach a square of 4 m
        std::vector<Culvert> culverts;
        std::vector<std::array<MapPoint, 2>> wallLines;// where the ground makes a step, at these and at the bridges' abutments
        bool isBridged = false;
        void layStreams();
        void indexStreams();
        // No higher than this from the one station to the other.
        struct Lowered {
            float from, to, level0, level1;
        };
        void digBed(Stream& stream, const std::vector<Lowered>& lowered) const;
        void findOvers(int road);  // where it goes over streams, for a road without heights
        void setBridges(int road); // and with them
        void takeUnder();          // the streams under the roads that there are
        void checkOvers() const;

        // The nearest stream at a point, before anything was built.
        [[nodiscard]] bool streamFoot(float x, float z, int& stream, Foot& out) const;
        // What a stream makes of the ground at a point: how far outside the water that is, below 0 in it, how high its bed or
        // bank is there, and the water.
        struct Channel {
            int stream = -1;
            float s = 0;
            float out = kNowhere, height = kNowhere, top = 0;
        };
        [[nodiscard]] Channel channelAt(float x, float z, const PortalSide& side = {}, bool isUneven = false) const;
        [[nodiscard]] Channel channelOf(int stream, float s, float l, float x, float z, bool isUneven) const;
        // The culvert's wall near a point, and on which side of it that is; none far from them.
        [[nodiscard]] PortalSide wallSide(float x, float z) const;
        // How far outside the nearest stream's water; below 0 in it, a large number far away.
        [[nodiscard]] float streamDistance(float x, float z) const { return streams.empty() ? kNowhere : channelAt(x, z).out; }
        // How far it is to the nearest wall round a culvert's mouth, or abutment of a bridge.
        [[nodiscard]] float wallAway(float x, float z) const;
        // The bridge at a point and the level of its road there; null beside it.
        [[nodiscard]] const Over* bridgeOver(float x, float z, float& level) const;
        // What a guardrail or a post stands on.
        [[nodiscard]] float footing(float x, float z) const;
        // The bed that the water of a stream runs over, in a culvert too; far up where it cannot get.
        [[nodiscard]] float waterBed(int stream, float x, float z) const;
        // A stone in a stream or beside it, and which kind it is of.
        struct StreamStone {
            Vector3 at, up;
            float size = 0, turn = 0;
            float out = 0;// of the water
            int kind = 0;
        };
        [[nodiscard]] std::vector<StreamStone> stonesOf(int stream) const;
        // Those that the water has to go round.
        [[nodiscard]] std::shared_ptr<Group> stonesInWater(int stream) const;
        [[nodiscard]] std::shared_ptr<Group> layStones() const;
        struct StoneKinds;
        [[nodiscard]] const StoneKinds& stoneKinds() const;
        mutable std::shared_ptr<const StoneKinds> keptStones;

        std::vector<Trail> trails;
        std::size_t trodden = 0;// so many of them have been laid
        struct TrailRef {
            int trail, station;
        };
        std::unordered_map<std::int64_t, std::vector<TrailRef>> trailSquares;// those that reach a square of 4 m
        void layTrails(bool areRoadsNew);
        // A trail's line straight over each stream, from the top of one bank to that of the other, where it finds logs.
        [[nodiscard]] MapLine overStreams(Trail& trail, MapLine line) const;

        // The trails at a point: how far it is outside what is worn bare, below 0 on it and a large number far away; how
        // much of the ground is theirs, 0 to 1; and at which height that would be.
        struct Worn {
            float out = 1e6f, share = 0, level = 0;
            float reach = 0;   // so far out it has met the ground beside it
            float clearing = 0;// what the nearest one wants free of trees
        };
        [[nodiscard]] Worn wornAt(float x, float z) const;
        // Only the first of these.
        [[nodiscard]] float trailDistance(float x, float z) const { return trails.empty() ? 1e6f : wornAt(x, z).out; }
        // The surface one walks on, a little above heightAt().
        [[nodiscard]] float trailSurface(float x, float z) const;

        // Which way the ground faces there, by the heights so far to either side.
        [[nodiscard]] Vector3 facingAt(float x, float z, const PortalSide& side, float around = 0.6f) const;
        // The same of ground that faced this way before anything was done to it: less where less was.
        [[nodiscard]] Vector3 facingFrom(const Vector3& before, float x, float z, const PortalSide& side, float moved) const;

        // The zone that it is in, for what is measured across a little ground.
        [[nodiscard]] PortalSide sideOf(float x, float z) const;
        // How far it is to the concrete of the nearest opening; a large number far from them.
        [[nodiscard]] float rimAway(float x, float z) const;
        // How far off the nearest step between two zones is, or 0 in the concrete; a large number far from the openings.
        [[nodiscard]] float stepAway(float x, float z) const;

        // The same as the shaped terrain's triangles have it, between heightAt() at their vertices.
        [[nodiscard]] float drawnAt(float x, float z) const;

        // How far a point is from a corner's asphalt and shoulder, made wider by so much, and the point of it that is
        // nearest. Beside a corner, where the roads themselves are nearer, a large number.
        [[nodiscard]] static float cornerAway(const Road& road, const Corner& c, float wider, float x, float z, float& nx, float& nz);

        // How far a point is from the foot of the shoulder of what the reference stands for.
        // Where it is `most` or further it need not be exact.
        [[nodiscard]] float away(const Ref& ref, float x, float z, float most) const;

        // How far off the nearest road is, from the foot of its shoulder; 0 on it, a large number far away.
        [[nodiscard]] float roadDistance(float x, float z) const;

        // Along a road from its mouth: the station where its line `l` to the right is `distance` from the
        // middle of the road it meets.
        [[nodiscard]] float reachEdge(const Road& road, const Mouth& mouth, float l, float distance) const;

        [[nodiscard]] bool blocks(float x, float z, float height) const;

        // For both ends of each road, the one that goes on from there and by which end of its own; -1 for none.
        [[nodiscard]] std::vector<std::array<std::pair<int, int>, 2>> onward() const;

        // The outer edge of the asphalt, walked with the road on the left: along the side of one road, round the corner
        // into the next, and on. What is placed along it goes round the corners as they do.
        struct Edge {
            struct Point {
                float x = 0, z = 0, nx = 0, nz = 0;// and the way from the road
                float s = 0;
                float shoulder = 0;
                float room = kSquare;// how far out one can go before the corner has closed
                int road = -1, side = 1;
                int other = -1;// by a junction, the road it leads to or from
                bool corner = false;
            };
            std::vector<Point> points;// about a metre apart
            bool closed = false;
        };
        [[nodiscard]] std::vector<Edge> edges() const;

        // The middle of the back of the beam, four points to each length of it, the ends in the ground.
        struct Rail {
            std::vector<Vector3> line;// the road is on its left
            bool closed = false;
        };
        // Found when first asked for, and kept for as long as the roads are the same.
        [[nodiscard]] const std::vector<Rail>& rails() const;
        [[nodiscard]] std::vector<Rail> findRails() const;
        mutable std::optional<std::vector<Rail>> kept;

        struct SignPost {
            struct Plate {
                Sign sign = Sign::GiveWay;
                int speed = 0;
                float width = 0, high = 0;
                Vector3 middle, facing;// of its face
                bool turned = false;   // the one who walks on it goes to the right
            };
            int road = 0;
            Vector3 foot, facing;
            float top = 0;
            std::vector<Plate> plates;// from the highest down
            bool bothWays = false;
        };
        [[nodiscard]] std::vector<SignPost> signPosts() const;

        // CorridorMeshes.cpp and CorridorFurniture.cpp
        struct Builder;
        [[nodiscard]] std::shared_ptr<Group> build() const;
        [[nodiscard]] std::shared_ptr<Group> buildRails() const;
        [[nodiscard]] std::shared_ptr<Group> buildTunnels() const;
        [[nodiscard]] std::shared_ptr<Group> buildSigns() const;
        [[nodiscard]] std::shared_ptr<Group> buildTrails() const;
        [[nodiscard]] std::shared_ptr<Group> buildStreams() const;
        [[nodiscard]] std::shared_ptr<Group> buildBridges() const;
    };

}// namespace threepp::terrain

#endif//THREEPP_CORRIDORSIMPL_HPP
