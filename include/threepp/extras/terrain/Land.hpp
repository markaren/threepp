// A piece of land as whatever is put on it needs to know it: how high the ground is, where its water gathers and how
// wet that leaves it, how steep it is and how much sun it gets, and how far it is to a road or to water.
//
// The heights are those of the terrain as it is drawn, with its erosion. Streams begin where enough land drains to one
// place, and a road finds its own way through from one edge to the other, so nobody has to type in where they go:
//
//   terrain::Land land(generator, params);
//   auto ways = std::make_shared<terrain::Corridors>(*terrainMesh);
//   terrain::addStreams(*ways, land.streams());
//   land.lay(ways);                        // now it knows the water, and the road keeps off it
//   ways->addRoad(land.road());
//   land.lay(ways);                        // and the road
//   const auto wood = vegetation::planForest(land);   // vegetation/ForestPlan.hpp
//
// What stands on it goes through place(), with what it is and what of it a body can run into. Labelled pictures
// (Renderer::readLabels) and physics (LandPhysics.hpp) both come from that:
//
//   for (auto& part : ways->things(ways->build())) land.place(part);
//   land.label(*renderer);
//   terrain::addLand(world, land);

#ifndef THREEPP_EXTRAS_TERRAIN_LAND_HPP
#define THREEPP_EXTRAS_TERRAIN_LAND_HPP

#include "threepp/extras/terrain/Corridors.hpp"
#include "threepp/extras/terrain/OnLand.hpp"
#include "threepp/math/Vector3.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {
    class Renderer;
}

namespace threepp::terrain {

    class TerrainGenerator;
    struct TerrainParams;

    struct LandOptions {
        float latitude = 62.f;     // degrees: how high the sun comes
        Vector3 north{0, 0, -1};   // level
    };

    // What a place is like.
    struct Site {
        float height = 0;
        Vector3 normal{0, 1, 0};
        float slope = 0;    // metres up for each metre on
        float rise = 0;     // metres above (+) or below (-) the ground about it, within some 14 m
        float crest = 0;    // the same within some 60 m: above 0 on ridges and tops
        float low = 0;      // 1 in the lowest ground, 0 at the very top
        float catchment = 0;// m^2 of the land whose water comes by here
        float wet = 0;      // 0 on a dry rise to 1 where water stands
        float sun = 1;      // of what flat open ground gets through a day of the growing season
        float road = 0;     // metres to the edge of the nearest road, walkway or trail; below 0 on it, infinity without any
        float water = 0;    // the same to the nearest stream
    };

    struct StreamSearch {
        float catchment = 40000.f;// m^2: so much land drains to a place before a stream runs there
        float shortest = 80.f;    // metres
        int most = 8;             // the largest ones
        float rain = 1.f;         // 1 as in western Norway: how much water a piece of land gives
    };

    // A stream from where it begins to where it runs out.
    struct StreamCourse {
        std::vector<Vector3> points;
        float catchment = 0;// m^2, at its mouth
        StreamOptions options;// as wide and deep as so much water makes it
        int into = -1;      // the one of these it joins, always an earlier one; -1: it leaves the land
    };

    struct RoadSearch {
        float maxGrade = 0.08f;
        float minRadius = 35.f;
        float edge = 0.f;// metres from the edges of the land to the road's ends
    };

    class Land {

    public:
        // The land that the generator's field gives, as makeGeometry() has it.
        Land(const TerrainGenerator& generator, const TerrainParams& params, const LandOptions& options = {});

        // The same from heights in metres: n x n of them, row by row along x and the rows along z, `size` metres across
        // about the origin. Throws std::invalid_argument when they are not a square of 3 x 3 or more.
        Land(std::vector<float> heights, float size, const LandOptions& options = {});

        // Takes over the ground with these roads, trails and streams in it, and how far it is to them. Call it again
        // when more were added. They have to be laid over this same land.
        void lay(std::shared_ptr<const Corridors> ways);

        [[nodiscard]] float size() const { return size_; }
        [[nodiscard]] float cell() const { return cell_; }// from one height to the next
        [[nodiscard]] bool covers(float x, float z) const;

        // Any thread may ask these. Outside the land they hold what its edge has.
        [[nodiscard]] float heightAt(float x, float z) const;
        [[nodiscard]] Site at(float x, float z) const;
        [[nodiscard]] float roadDistance(float x, float z) const;
        [[nodiscard]] float waterDistance(float x, float z) const;
        // Whether something so tall cannot grow here: outside, or as Corridors::blocks() has it.
        [[nodiscard]] bool blocks(float x, float z, float height) const;

        // Where the water gathers into streams, the largest first.
        [[nodiscard]] std::vector<StreamCourse> streams(const StreamSearch& search = {}) const;

        // The easiest way for a road through the land, from one edge to the one across: over low and gentle ground, across
        // slopes rather than up them, and over water rather than along it. For Corridors::addRoad.
        [[nodiscard]] std::vector<Vector3> road(const RoadSearch& search = {}) const;

        // What stands on the land. The ground itself is Ground, and needs nothing to run into.
        void place(OnLand thing);
        void place(std::shared_ptr<Object3D> object, LandClass what, LandBodies bodies = {});
        [[nodiscard]] const std::vector<OnLand>& placed() const { return placed_; }

        // Tells the renderer the class of every mesh that was placed.
        void label(Renderer& renderer) const;

    private:
        // Of the nearest place on a line to each point of the lattice.
        struct Nearest {
            struct Point {
                float x, z, half;
            };
            std::vector<Point> points;
            std::vector<std::int32_t> index;
        };

        int n_ = 0;
        float size_ = 0, cell_ = 1, lowest_ = 0, highest_ = 0;
        std::vector<float> height_, rise_, crest_, area_, wet_, sun_;
        std::vector<std::int32_t> receiver_;// where the water goes from each
        std::shared_ptr<const Corridors> ways_;
        Nearest roads_, waters_;
        std::vector<OnLand> placed_;

        void survey(const LandOptions& options);
        [[nodiscard]] float distance(const Nearest& to, float x, float z) const;
        [[nodiscard]] Nearest nearestOf(std::vector<Nearest::Point> points) const;
        [[nodiscard]] float read(const std::vector<float>& values, float x, float z) const;
    };

    // Adds them all. One that joins another ends where that one really runs, for a stream finds its own way between its
    // points. Returns their numbers, -1 for one that nothing was left of.
    std::vector<int> addStreams(Corridors& ways, const std::vector<StreamCourse>& courses);

}// namespace threepp::terrain

#endif//THREEPP_EXTRAS_TERRAIN_LAND_HPP
