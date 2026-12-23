// What Corridors keeps: the land as it was, the roads along their stations, and the pole lines.
// Corridors.cpp lays them out and grades the ground, CorridorMeshes.cpp builds what is seen of them.

#ifndef THREEPP_CORRIDORSIMPL_HPP
#define THREEPP_CORRIDORSIMPL_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/terrain/Corridors.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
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

    inline constexpr float kFinest = 1.25f;// the terrain's vertices are no further apart than this along a road
    // Into how many parts a cell so wide is divided there.
    inline int partsOf(float cell) { return std::clamp(static_cast<int>(std::ceil(std::abs(cell) / kFinest - 1e-3f)), 1, 64); }

    inline constexpr float kSquare = 16.f;
    inline int squareOf(float v) { return static_cast<int>(std::floor(v / kSquare)); }

    inline float smooth(float a, float b, float x) {
        const float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }

    inline float mix(float a, float b, float t) { return a + (b - a) * t; }

    // The ground as it was before any road.
    class Land {

    public:
        std::function<float(float, float)> height;

        Land() = default;
        explicit Land(const Mesh& terrain);

        [[nodiscard]] float at(float x, float z) const { return height ? height(x, z) : lattice(x, z); }

        [[nodiscard]] float cell() const { return std::max(std::abs(da), std::abs(db)); }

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

        float left = 0, middle = 0, right = 0;// the ground's level under it: at the edges of its bed and between
        float cut = 1, fill = 1;// the slopes beside it, and how far out both have met the land
        float reach = 0;

        int mouth = -1;// the one near by, where an earlier road sets its level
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
    };

    struct Road {
        RoadOptions options;
        bool closed = false;
        float step = 1, length = 0;
        std::vector<Station> stations;
        std::vector<Mouth> mouths;
        std::vector<Opening> openings;
        std::vector<float> crossings;
        int joined[2] = {-1, -1};// the earlier road whose end the start and the end carry on from

        [[nodiscard]] float half() const { return options.width * 0.5f; }
        // Whether (x, z) lies within a roundabout: a one-way circuit, short enough that those who drive in
        // must see over the middle of it. A race track is longer.
        [[nodiscard]] bool rings(float x, float z) const;
        [[nodiscard]] bool meetsItself() const;
        [[nodiscard]] float outer() const { return half() + options.shoulder + kSkirt; }
        [[nodiscard]] bool hasCentre() const { return !options.gravel && !options.oneWay && options.width >= 6.f; }
        [[nodiscard]] bool hasEdges() const { return !options.gravel && options.width >= 5.f; }
        [[nodiscard]] float wrap(float s) const;
        [[nodiscard]] Frame frame(float s) const;
        // The surface as the road itself would have it, at (s, l); beyond the asphalt level with its edge.
        [[nodiscard]] float own(const Frame& f, float l) const;
    };

    struct PoleLine {
        PoleLineOptions options;
        std::vector<Vector3> points;
    };

    struct Corridors::Impl {

        Land land;
        float margin = 1;// the bed is wider than the road by this, so that no triangle of a slope cuts into the road
        std::vector<Road> roads;
        std::vector<PoleLine> lines;

        // The geometries shape() has given finer cells, and what each was made from.
        struct Refined {
            std::weak_ptr<BufferGeometry> made;
            std::shared_ptr<BufferGeometry> from;
        };
        mutable std::vector<Refined> refined;

        // The terrain with finer cells along the roads.
        [[nodiscard]] std::shared_ptr<BufferGeometry> refine(const BufferGeometry& from, const Land& grid, const Matrix4& world) const;

        // The stations, and the junctions' corners, whose bed or slopes reach a 16 m square.
        struct Ref {
            int road, station;
            int corner = -1;// 2 * mouth + 0 or 1; `station` is then the one it turns off from
        };
        std::unordered_map<std::int64_t, std::vector<Ref>> squares;

        [[nodiscard]] const std::vector<Ref>* refs(float x, float z) const;

        // The steps of adding a road: its ends onto the roads they come to, its stations on the map, its
        // junctions, its height, the ground's slopes beside it, and the squares it reaches.
        std::vector<Vector3> approach(Road& road, std::vector<Vector3> points) const;
        static void lay(Road& road, const std::vector<Vector3>& points);
        void meet(int road);
        void level(int road);
        void slopes(int road);
        void index(int road);

        [[nodiscard]] std::vector<Vector3> poles(const PoleLine& line) const;

        // False when the point is out of the road's neighbourhood.
        [[nodiscard]] bool foot(int road, float x, float z, Foot& out) const;
        [[nodiscard]] static Foot footNear(const Road& road, int station, float x, float z);

        // How far a point is from a road's middle.
        [[nodiscard]] static float distance(const Foot& f) { return std::hypot(f.l, f.past); }

        // The height of a road's surface at a point whose foot on it is known.
        [[nodiscard]] float surface(int road, const Foot& f, float x, float z) const;

        [[nodiscard]] float heightAt(float x, float z) const;

        // The same as the shaped terrain's triangles have it, between heightAt() at their vertices.
        [[nodiscard]] float drawnAt(float x, float z) const;

        // How far a point is from a corner's asphalt and shoulder, made wider by so much, and the point of it that is
        // nearest. Beside a corner, where the roads themselves are nearer, a large number.
        [[nodiscard]] static float cornerAway(const Road& road, const Corner& c, float wider, float x, float z, float& nx, float& nz);

        // How far a point is from the foot of the shoulder of what the reference stands for.
        [[nodiscard]] float away(const Ref& ref, float x, float z) const;

        // How far off the nearest road is, from the foot of its shoulder; 0 on it, a large number far away.
        [[nodiscard]] float roadDistance(float x, float z) const;

        // Along a road from its mouth: the station where its line `l` to the right is `distance` from the
        // middle of the road it meets.
        [[nodiscard]] float reachEdge(const Road& road, const Mouth& mouth, float l, float distance) const;

        [[nodiscard]] bool blocks(float x, float z, float height) const;

        // CorridorMeshes.cpp
        struct Builder;
        [[nodiscard]] std::shared_ptr<Group> build() const;
    };

}// namespace threepp::terrain

#endif//THREEPP_CORRIDORSIMPL_HPP
