// Roads, walkways, forest trails, streams and pole lines across a terrain, and what they do to the land they cross.
//
// All are given as a few points on the map; the heights come from the land. A road finds its own
// level: it follows the ground as closely as a steepest grade and a sharpest crest let it, so it
// digs through the rises and stands on a bank over the hollows. The ground is then graded to it.
// The sides of a cutting or a bank slope by an angle of the caller's, and end where they meet the
// land as it was. Where that would take them too far they are steeper, up to 45 degrees, and where
// the hillside is steeper than that, a little steeper than the hillside, so they still meet it: there
// is no margin to squeeze a height difference into, and no wall comes of one. Between two roads, or
// two legs of a hairpin, the ground falls evenly from one to the other, and a road close beside an
// earlier one stays so near its level that this can be done.
//
// A road that ends on another takes its level there, widens into it round two corners, and gives way to
// it, whichever of them was added first. Where two cross, the later one does. Where several end at one spot,
// the two that go straightest on are the main road, asphalt before gravel, and the others come in from the
// side; two alone go on as one road. The lines follow: the main road's centre line runs through, its edge
// line turns the corner into the side road, and the side road's centre line ends at the row of teeth where
// its traffic gives way. Traffic keeps to the right, and the marks are those of the Norwegian handbook
// N302. Trees go from the strip along a road or a pole line and from ground that was moved.
//
// Guardrails and signs come by themselves. A rail stands where the ground beside a road falls so steeply
// and so far that the Norwegian rules want one, begins well before the drop, and follows a corner into the
// side road. Who gives way is told so by a sign, a roundabout and a pedestrian crossing have theirs, a bend
// too sharp for the speed limit is warned of and has arrows round it, for the direction that comes to it
// faster, and after a junction there are signs for the limit and for the road that goes first. A limit of 80,
// the general one in Norway, is told only where a road with another limit meets it.
//
//   terrain::Corridors land(*terrainMesh);
//   const int road = land.addRoad({{-150, 0, 20}, {-20, 0, -30}, {150, 0, 40}});
//   land.addPoleLine({{-150, 0, -60}, {140, 0, -90}});
//   land.addPoleLine(land.beside(road, 7.f, 40.f));   // along the road
//   land.shape(*terrainMesh);                         // grades the ground
//   land.clear(*forest);                              // fells what stands in the way
//   scene.add(land.build());                          // the roads, the poles and the wires
//
// A tunnel takes a road through a hill: land.addTunnel(road, {-40, 0, -20}, {60, 0, 10}). Its openings are where the
// hill first covers the road, and the ground between them stays as it was. The hill comes down evenly to the edge of
// each opening, an oval of concrete, and shape() cuts the terrain open there. The road goes through as the Norwegian
// handbooks N500 and V120 want it, for in a tunnel one sees no further round a bend than the wall lets one: straight or
// in one even bend, so wide that one can stop within what one sees, from well before the one opening to well behind the
// other; no steeper than 5 percent, and leaning one way all through. Points that would have it wind there only say about
// where it goes.
//
// A walkway is a narrow road for those on foot. It gives way to every road, whichever was added first, and where it goes
// across a slow one with asphalt there is a zebra crossing. Along a road: land.addWalkway(land.beside(road, 8.f, 12.f)).
//
// A trail was made by those who walked it. Nobody dug for it: it goes from point to point as the ground lets it, along a
// slope rather than up it, round the trees, and is worn a little into the soil, a step's width of it nearly level on a
// hillside. Where a tree stands close its roots lie across.
//
//   land.addWalkway({{-20, 0, -30}, {10, 0, 40}, {60, 0, 60}});
//   land.addTrail({{60, 0, 60}, {140, 0, 120}}, {.trees = places});
//
// A stream runs from the higher of its ends to the lower, finds the hollows on its way, winds where the ground is gentle
// and tumbles down between stones, with a fall now and then, where it is steep. It digs its own bed. The water in it is a River (objects/River.hpp):
//
//   const int brook = land.addStream({{-120, 0, 80}, {130, 0, -40}}, {.width = 2.5f});
//   auto water = land.river(brook);
//   scene.add(water);                                 // and water->step(dt) every frame
//
// What crosses it gets over by itself, whichever was added first. A road goes over a stream up to 1.6 m wide on its own
// bank, with the water in a pipe under it, and over a wider one on a bridge: from a span of 2.5 m it is one, says the
// Norwegian handbook N401. It keeps so high that there is half a metre free under the bridge when the stream is full to
// the top of its banks, as N400 asks for over a flood. A walkway gets a bridge of timber and a trail some split logs,
// of the kind that the guide for trails has for spans up to 5 m.
//
// Plant after shape() and there is nothing to clear: ask blocks() about each place and heightAt()
// for the ground there. Everything is in metres, Y up.

#ifndef THREEPP_EXTRAS_TERRAIN_CORRIDORS_HPP
#define THREEPP_EXTRAS_TERRAIN_CORRIDORS_HPP

#include "threepp/extras/terrain/OnLand.hpp"
#include "threepp/extras/terrain/Tunnel.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector3.hpp"

#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <vector>

namespace threepp {

    class Group;
    class Material;
    class Mesh;
    class Object3D;
    class River;

}// namespace threepp

namespace threepp::terrain {

    // How a road's traffic enters the earlier roads it meets, which is what the marks there tell.
    enum class Junction {
        Auto,    // GiveWay for a road wide enough to have lines, Driveway for a gravel or a narrow one
        GiveWay, // a row of teeth
        Stop,    // a broad line
        Equal,   // no priority, give way to the right: every centre line breaks
        Driveway // the earlier road's lines run on past it
    };

    // The signs along the roads, as Norway has them.
    enum class Sign {
        BendRight,  // 100: a sharp bend
        BendLeft,
        BendsRight, // 102: several, the first of them to the right
        BendsLeft,
        GiveWay,    // 202
        Stop,       // 204
        Priority,   // 206: those on side roads give way
        SpeedLimit, // 362
        Roundabout, // 406
        Crossing,   // 516: pedestrians
        ArrowRight, // 904: round a bend to the right
        ArrowLeft
    };

    // One that stands beside a road.
    struct RoadSign {
        Sign sign = Sign::GiveWay;
        int speed = 0;  // km/h, of a speed limit
        int road = 0;   // whose traffic it is for
        float width = 0;// metres
        float height = 0;
        Vector3 position;// of the middle of its face
        Vector3 facing;  // the way the face looks, level
    };

    struct RoadOptions {
        float width = 6.5f;  // of the asphalt. From 6 m it has a yellow centre line, from 5 m broken edge lines
        float shoulder = 0.8f;// gravel along each side
        bool gravel = false; // a gravel road, without lines
        bool oneWay = false; // one lane's direction only, so no centre line: a roundabout is a circuit of this
        float wear = 0.5f;   // 0 new, 1 worn out
        Junction junction = Junction::Auto;
        float cornerRadius = 7.f;// of the asphalt's edge round the corners of its junctions

        int speedLimit = 60;   // km/h, 20 to 130. Where a rail or a bend's sign is called for depends on it, and how
                               // widely the road bends in a tunnel
        bool guardrails = true;// along the drops; beside a gravel road only those of more than 3 m
        bool signs = true;     // a gravel road has only those of its junctions

        float maxGrade = 0.09f;   // metres up for each metre along
        float minRadius = 18.f;   // of its bends: a sharper corner in the points is rounded to this, or to what it has room for
        float crestRadius = 250.f;// of its crests and dips, seen from the side

        float cutAngle = 34.f; // degrees: the sides of a cutting
        float fillAngle = 30.f;// degrees: the sides of a bank
        float clearing = 3.f;  // no trees so far out from the shoulder, nor anywhere inside a roundabout

        // The asphalt stays above this height: over a lake or the sea it crosses on a bank.
        float lowest = -std::numeric_limits<float>::infinity();
    };

    // The measures are those of the Norwegian guide for walkways and trails, V-0939 (2008).
    struct WalkwayOptions {
        float width = 3.f;    // 2.5 to 4 m
        bool gravel = false;  // stone dust, else asphalt
        bool crossings = true;// a zebra crossing where it goes over a road with asphalt and a limit of 50 km/h or less

        float maxGrade = 1.f / 12.f;// 1:20 for a wheelchair
        float minRadius = 8.f;
        float sideAngle = 33.7f;// degrees, 1:1.5: the sides of a cutting or a bank
        float clearing = 1.f;   // no trees so far out to each side

        float lowest = -std::numeric_limits<float>::infinity();// as a road's
    };

    struct TrailOptions {
        float width = 0.8f;   // of what is worn bare, about: 0.5 to 1.5 m
        float wander = 1.f;   // how much it winds on its way between the points; 0: evenly through them, whatever is there
        float maxGrade = 0.2f;// it goes round about, or to and fro up a slope, rather than steeper
        float clearing = 0.6f;// no trees so far out to each side

        // Where trees stand: it goes round them, so that none of these has to go. Only x and z count.
        std::vector<Vector3> trees;

        // It keeps to ground above this height: off a lake or the sea.
        float lowest = -std::numeric_limits<float>::infinity();
    };

    struct StreamOptions {
        float width = 2.f;     // of the water: 0.4 to 12 m
        float depth = 0.35f;   // in the middle, as it usually runs
        float bank = 0.45f;    // its banks are at least so high above the water
        float bankAngle = 35.f;// degrees: about, for they are steeper outside a bend and gentler inside it
        float wander = 1.f;    // how much it winds; 0: evenly through the points, whatever is there
        float flow = 0.f;      // m^3/s; 0: what fills such a bed
        float stones = 1.f;    // how many lie in it and beside it; 0: none
        float clearing = 0.8f; // no trees so close to the water

        // The level of the lake or the sea that it runs out into.
        float mouth = -std::numeric_limits<float>::infinity();

        // The number of an earlier stream that it runs out into, -1 for none: it ends in the middle of that one, nearest to
        // its own last point, and comes down to its water.
        int into = -1;
    };

    // How something gets over a stream.
    enum class Passage {
        Culvert,// a pipe under a road or a walkway
        Bridge,
        Logs// split ones, side by side, for a trail
    };

    struct StreamCrossing {
        Passage passage = Passage::Bridge;
        int stream = 0;
        int way = 0;         // the road or the walkway, or the trail
        bool isTrail = false;
        Vector3 position;    // on its surface, over the middle of the stream
        float span = 0;      // of a bridge from abutment to abutment, of logs their length, of a culvert the pipe's inner diameter
        float clearance = 0; // from the water, as it usually runs, up to what is over it
    };

    // A tunnel as it was dug.
    struct RoadTunnel {
        int road = 0;
        float length = 0;
        std::array<Vector3, 2> openings;// on the road's surface, in its middle
        std::array<Vector3, 2> inward;  // from each into the hill, level
    };

    // Something that was laid over the land.
    struct LaidWay {
        enum class Kind { Road,
                          Walkway,
                          Trail,
                          Stream };
        Kind kind = Kind::Road;
        int number = 0;// among the roads and walkways, the trails, or the streams
        float width = 0;// of what one drives or walks on, or of the water
        std::vector<Vector3> middle;// as centreline(), trail() or stream() gives it
    };

    struct PoleLineOptions {
        float height = 8.f;   // of the poles, above ground
        float spacing = 45.f; // at most, between poles
        int wires = 4;        // on a crossarm; 1 = a single cable on the pole itself
        float sag = 0.018f;   // of a wire at mid-span, as a share of the span
        float headroom = 4.5f;// between wire and ground: where a hill comes nearer there is a pole more
        float clearing = 4.f; // no trees so far out to each side
        float undergrowth = 2.f;// plants lower than this stay under the wires
    };

    class Corridors {

    public:
        // Over the land as `height` gives it. `cell` is how far apart the vertices are of a terrain that you
        // bring to heightAt() yourself: the bed of a road is made that much wider, so no triangle of a slope
        // beside it cuts through it. shape() makes its own fine enough. `height` is called from several threads.
        explicit Corridors(std::function<float(float x, float z)> height, float cell = 1.f);

        // Over the land as this mesh has it now: a grid of vertices along x and z, as TerrainGenerator
        // makes it. Throws std::invalid_argument for any other mesh.
        explicit Corridors(const Mesh& terrain);

        ~Corridors();
        Corridors(Corridors&&) noexcept;
        Corridors& operator=(Corridors&&) noexcept;

        // Through the points, whose y is not used. Ending on the point it starts from, the road is a
        // circuit. Returns the road's number. Roads are laid out together, when something is first asked of
        // them, so add them all before that. Throws std::invalid_argument for points that turn too sharply for
        // its width, for a road that crosses itself: that is two roads, and for one that is there already.
        int addRoad(const std::vector<Vector3>& points, const RoadOptions& options = {});

        // The same for a walkway. It is one of the roads, with a number among theirs: beside() finds places for its
        // lamps, centreline() its middle.
        int addWalkway(const std::vector<Vector3>& points, const WalkwayOptions& options = {});

        // Through the points or near them: it finds its own way from each to the next. Given on a road, a walkway or another
        // trail it begins or ends there; else it is lost in the wood. Returns the trail's number, counted apart from the
        // roads'. Throws std::invalid_argument for fewer than two points.
        int addTrail(const std::vector<Vector3>& points, const TrailOptions& options = {});

        // The middle of a trail, a point for about every half metre, y the height of its surface.
        [[nodiscard]] std::vector<Vector3> trail(int number) const;

        // From the higher end of the points to the lower, through the points or near them. Returns the stream's number, counted
        // apart from the others'. Where the land rises on its way it digs through. Throws std::invalid_argument for fewer than
        // two points and for one that runs out into a later one, and when all is laid out for a road that runs along in the
        // stream instead of over it, and for one that meets another on a bridge.
        int addStream(const std::vector<Vector3>& points, const StreamOptions& options = {});

        // The middle of a stream the way it runs, a point for about every quarter of a metre, y the water's surface as it
        // usually is.
        [[nodiscard]] std::vector<Vector3> stream(int number) const;

        // Where roads, walkways and trails go over the streams.
        [[nodiscard]] std::vector<StreamCrossing> streamCrossings() const;

        // The water of a stream, running already: add it to the scene and step() it. It goes through the pipes, and round the
        // stones that build() makes and whatever else is given. Call it when all roads are there. Its cells are small enough
        // for its width up to some 250 m of stream, and larger for a longer one.
        [[nodiscard]] std::shared_ptr<River> river(int stream, const std::vector<Object3D*>& obstacles = {}, const std::shared_ptr<Material>& material = nullptr) const;

        // A zebra crossing over a road, where it passes nearest to `place`.
        void addCrossing(int road, const Vector3& place);

        // Takes a road through the hill between two places near it, the first of them the one the road comes to first on
        // a circuit. Best give the foot of the hill on this side and on that: up to there the road follows the ground, and
        // it opens where the hill first covers it. The road's speed limit says how wide the bend is at least, and how far
        // it goes on outside: for a road as wide as usual 184 m and 44 m at 60 km/h, 99 m and 32 m at 50, 513 m and 73 m
        // at 80. Junctions are for the caller to keep away: handbook N100 wants 132 m, 97 m and 220 m to one with a road
        // that goes first. Another road can pass over the hill, and meets this one no more. Throws std::invalid_argument
        // when the roads are laid out, if the hill is not high enough over it, if it turns too much for one such bend, or
        // if a road meets this one in the tunnel.
        void addTunnel(int road, const Vector3& from, const Vector3& to, const TunnelOptions& options = {});

        // Straight from point to point with a pole at each and as many between as the spacing takes. A pole
        // that would stand in a road moves off it. Returns the line's number.
        int addPoleLine(const std::vector<Vector3>& points, const PoleLineOptions& options = {});

        // Places along a road, `offset` metres to the right of its middle (below 0: to the left) and `spacing`
        // apart: for a pole line, lamps, marker posts.
        [[nodiscard]] std::vector<Vector3> beside(int road, float offset, float spacing) const;

        // The middle of a road, a point for about every metre, y the height of its surface.
        [[nodiscard]] std::vector<Vector3> centreline(int road) const;

        // The feet of a line's poles.
        [[nodiscard]] std::vector<Vector3> poles(int line) const;

        // The middle of each guardrail's beam from end to end, a point for about every metre, and the signs, for
        // the roads as they are now.
        [[nodiscard]] std::vector<std::vector<Vector3>> guardrails() const;
        [[nodiscard]] std::vector<RoadSign> signs() const;

        [[nodiscard]] std::vector<RoadTunnel> tunnels() const;

        // All roads, walkways, trails and streams.
        [[nodiscard]] std::vector<LaidWay> ways() const;

        // The ground with the roads, trails and streams in it. Under these it is a little below the surface, over a tunnel it is
        // the hill's, and under a bridge it is the stream's. Any thread may ask, while nothing is being added.
        [[nodiscard]] float heightAt(float x, float z) const;

        // Whether a plant `height` metres tall cannot stand here: on a road or a trail, in a stream, or, for more than bushes, in a
        // cleared strip, inside a roundabout, or on ground that was dug away or filled.
        [[nodiscard]] bool blocks(float x, float z, float height) const;

        // Moves the vertices of a terrain up or down to heightAt() and makes its normals and bounds anew. A grid
        // with cells wider than 1.25 m is given a new geometry with finer cells along the roads, its old
        // vertices first in it, and still finer ones along the trails and streams; the gravel beside a road is laid on just these
        // triangles, without a step. The land as it was is kept here, so a terrain can be shaped again after more
        // roads. Only this opens it for a tunnel: vertices that you bring to heightAt() yourself stand like a curtain
        // before the opening, and show through a trail if they are more than 0.45 m apart.
        void shape(Mesh& terrain) const;

        // Paints what the work leaves on the ground into an albedo map, `size` x `size` sRGB RGBA8 laid out as
        // TerrainGenerator::bakeSurfaceMaps' for a terrain `worldSize` wide about the origin: gravel along the
        // roads and streams, soil and rock on fresh slopes, trodden earth along the trails.
        void paint(std::vector<unsigned char>& albedo, int size, float worldSize) const;

        // Takes the places that blocks() says no to out of the list and puts the others on the new ground.
        // `height` is that of the plant's model, before the scale in its matrix. Returns how many went. For
        // places on the land as it was: call it once.
        std::size_t clear(std::vector<Matrix4>& places, float height) const;

        // The same for every InstancedMesh and every stand in and under `plants`, as buildCanopyForest or makeStand make them.
        // Meshes with an instance at one place (trunk and crown, or levels of detail) lose it together.
        std::size_t clear(Object3D& plants) const;

        // The roads with their rails and signs, the trails, the tunnels (each a Tunnel), the streams' beds and stones, the
        // bridges and culverts, the poles and the wires.
        [[nodiscard]] std::shared_ptr<Group> build() const;

        // What build() made, part by part: what each is, and what of it a body can run into. For Land::place().
        [[nodiscard]] std::vector<OnLand> things(const std::shared_ptr<Group>& built) const;

    protected:
        // For a `height` that can fail: once it has, the roads are laid out anew at the next call.
        void layAgain() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;

        // With the roads laid out.
        [[nodiscard]] const Impl& laid() const;

        int add(const std::vector<Vector3>& points, const RoadOptions& options, bool isWalkway, bool hasCrossings);
    };

}// namespace threepp::terrain

#endif//THREEPP_EXTRAS_TERRAIN_CORRIDORS_HPP
