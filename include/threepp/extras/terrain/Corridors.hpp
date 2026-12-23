// Roads and pole lines across a terrain, and what they do to the land they cross.
//
// Both are given as a few points on the map; the heights come from the land. A road finds its own
// level: it follows the ground as closely as a steepest grade and a sharpest crest let it, so it
// digs through the rises and stands on a bank over the hollows. The ground is then graded to it.
// The sides of a cutting or a bank slope by an angle of the caller's, and end where they meet the
// land as it was. Where that would take them too far they are steeper, up to 45 degrees, and where
// the hillside is steeper than that, a little steeper than the hillside, so they still meet it: there
// is no margin to squeeze a height difference into, and no wall comes of one. Between two roads, or
// two legs of a hairpin, the ground falls evenly from one to the other.
//
// A later road that meets or crosses an earlier one takes its level there, widens into it round two
// corners, and gives way to it. The lines follow: the earlier road's centre line runs through, its
// edge line turns the corner into the side road, and the side road's centre line ends at the row of
// teeth where its traffic gives way. Traffic keeps to the right, and the marks are those of the
// Norwegian handbook N302. Trees go from the strip along a road or a pole line and from ground that
// was moved.
//
//   terrain::Corridors land(*terrainMesh);
//   const int road = land.addRoad({{-150, 0, 20}, {-20, 0, -30}, {150, 0, 40}});
//   land.addPoleLine({{-150, 0, -60}, {140, 0, -90}});
//   land.addPoleLine(land.beside(road, 7.f, 40.f));   // along the road
//   land.shape(*terrainMesh);                         // grades the ground
//   land.clear(*forest);                              // fells what stands in the way
//   scene.add(land.build());                          // the roads, the poles and the wires
//
// Plant after shape() and there is nothing to clear: ask blocks() about each place and heightAt()
// for the ground there. Everything is in metres, Y up.

#ifndef THREEPP_EXTRAS_TERRAIN_CORRIDORS_HPP
#define THREEPP_EXTRAS_TERRAIN_CORRIDORS_HPP

#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector3.hpp"

#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <vector>

namespace threepp {

    class Group;
    class Mesh;
    class Object3D;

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

    struct RoadOptions {
        float width = 6.5f;  // of the asphalt. From 6 m it has a yellow centre line, from 5 m broken edge lines
        float shoulder = 0.8f;// gravel along each side
        bool gravel = false; // a gravel road, without lines
        bool oneWay = false; // one lane's direction only, so no centre line: a roundabout is a circuit of this
        float wear = 0.5f;   // 0 new, 1 worn out
        Junction junction = Junction::Auto;
        float cornerRadius = 7.f;// of the asphalt's edge round the corners of its junctions

        float maxGrade = 0.09f;   // metres up for each metre along
        float minRadius = 18.f;   // of its bends: a sharper corner in the points is rounded to this, or to what it has room for
        float crestRadius = 250.f;// of its crests and dips, seen from the side

        float cutAngle = 34.f; // degrees: the sides of a cutting
        float fillAngle = 30.f;// degrees: the sides of a bank
        float clearing = 3.f;  // no trees so far out from the shoulder, nor anywhere inside a roundabout

        // The road stays above this height: over a lake or the sea it crosses on a bank.
        float lowest = -std::numeric_limits<float>::infinity();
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
        // circuit. Returns the road's number. Earlier roads keep their level where this one meets them. Throws
        // std::invalid_argument for points that turn too sharply for its width, and for a road that crosses
        // itself: that is two roads.
        int addRoad(const std::vector<Vector3>& points, const RoadOptions& options = {});

        // A zebra crossing over a road, where it passes nearest to `place`.
        void addCrossing(int road, const Vector3& place);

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

        // The ground with the roads in it. Under a road it is a little below the surface. Any thread may ask,
        // while nothing is being added.
        [[nodiscard]] float heightAt(float x, float z) const;

        // Whether a plant `height` metres tall cannot stand here: on a road, or, for more than bushes, in a
        // cleared strip, inside a roundabout, or on ground that was dug away or filled.
        [[nodiscard]] bool blocks(float x, float z, float height) const;

        // Moves the vertices of a terrain up or down to heightAt() and makes its normals and bounds anew. A grid
        // with cells wider than 1.25 m is given a new geometry with finer cells along the roads, its old
        // vertices first in it; the gravel beside a road is laid on just these triangles, without a step. The
        // land as it was is kept here, so a terrain can be shaped again after more roads.
        void shape(Mesh& terrain) const;

        // Paints what the work leaves on the ground into an albedo map, `size` x `size` sRGB RGBA8 laid out as
        // TerrainGenerator::bakeSurfaceMaps' for a terrain `worldSize` wide about the origin: gravel along the
        // roads, soil and rock on fresh slopes.
        void paint(std::vector<unsigned char>& albedo, int size, float worldSize) const;

        // Takes the places that blocks() says no to out of the list and puts the others on the new ground.
        // `height` is that of the plant's model, before the scale in its matrix. Returns how many went. For
        // places on the land as it was: call it once.
        std::size_t clear(std::vector<Matrix4>& places, float height) const;

        // The same for every InstancedMesh in and under `plants`, as buildCanopyForest or makeStand make them.
        // Meshes with an instance at one place (trunk and crown, or levels of detail) lose it together.
        std::size_t clear(Object3D& plants) const;

        // The roads, the poles and the wires.
        [[nodiscard]] std::shared_ptr<Group> build() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::terrain

#endif//THREEPP_EXTRAS_TERRAIN_CORRIDORS_HPP
