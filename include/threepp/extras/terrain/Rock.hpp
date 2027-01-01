// Rocks, generated from a seed: boulders, broken blocks, slabs, cobbles and outcrops.
//
// A rock is one surface function: fracture planes that meet in worn edges, with shell-shaped scars,
// bedding steps, cracks, grain and a cover of moss on top. The meshes of every level of detail and the
// textures are sampled from that function, so the colour, the lichen and the moss follow the relief,
// and the levels share one set of textures.
//
// The textures lie on the surface by a conformal map of the sphere to the square (Peirce's quincuncial
// projection): its texels are square on the rock wherever they are, and its only seams run down the
// underside.
//
// All sizes are in metres. A rock's origin is on the ground in the middle of its footprint: what is
// below y = 0 is the part that sits in the soil.

#ifndef THREEPP_EXTRAS_TERRAIN_ROCK_HPP
#define THREEPP_EXTRAS_TERRAIN_ROCK_HPP

#include "threepp/math/Vector3.hpp"
#include "threepp/objects/LOD.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {

    class BufferGeometry;
    class MeshStandardMaterial;

}// namespace threepp

namespace threepp::terrain {

    enum class RockShape {
        Boulder,// carried and rounded by ice, with a few flat sides
        Block,  // broken along three sets of joints, as under a cliff
        Slab,   // split along its bedding: wide, flat and stepped at the sides
        Cobble, // worn smooth by water
        Outcrop // bedrock coming out of the ground: a long smooth back and a broken lee side
    };

    enum class Stone {
        Gneiss,  // grey, in light and dark bands
        Granite, // speckled, light grey to pink
        Basalt,  // dark and even
        Sandstone// warm, thinly bedded
    };

    // kg/m3
    [[nodiscard]] float densityOf(Stone stone);

    // What has happened to a rock since it broke loose.
    enum class RockLook {
        Broken,   // newly: sharp edges, clean stone
        Weathered,// a worn, grey-brown skin with rust and runs of water
        Textured, // eaten coarse: pits, crests, and beds that stand proud
        Lichened, // crusted over
        Mossy     // under a cover of moss
    };

    struct RockParams {
        RockShape shape = RockShape::Boulder;
        Stone stone = Stone::Gneiss;
        std::uint64_t seed = 0;
        float size = 1.5f;       // its longest side on the ground (m)
        float wear = 0.5f;       // 0 sharp, 1 worn round
        float weathering = 0.6f; // of its colour: 0 the clean stone, 1 an old skin
        float coarseness = 0.35f;// 0 smooth, 1 pitted and ridged all over
        float moss = 0.3f;       // 0 none, 1 all but the steepest sides
        float lichen = 0.4f;     // 0 none, 1 crusted over
        int textureSize = 1024;  // texels a side

        // Sets wear, weathering, coarseness, moss and lichen for a look; the rest stands.
        RockParams& dress(RockLook look);

        bool operator==(const RockParams&) const = default;
    };

    struct Rock {
        // From the finest, which is cut from a grid with 96 quads a side for a rock under half a metre, 192
        // under one and 384 above: enough for an outline without corners a step away. The next has a quarter
        // as many, and each after that half as many as the one before, down to 12. Where a grid is finer than
        // the stone is uneven it is thinned, so the smoother a rock the fewer triangles it has: the finest is
        // within 4 mm of the rock up to two metres, and the normal map has what is smaller. All take `material`.
        std::vector<std::shared_ptr<BufferGeometry>> levels;
        // Colour, normal and roughness maps of this very rock.
        std::shared_ptr<MeshStandardMaterial> material;
        Vector3 min, max;      // the bounds of the finest level
        float density = 2700.f;// of its stone (kg/m3)
    };

    // The rock of the parameters: the same one every time, on every platform's float arithmetic.
    // For a field of rocks, make a few and instance their levels, each turned its own way.
    Rock makeRock(const RockParams& params);

    // The rock's levels under a LOD node, casting and receiving shadows. Each level takes over where its
    // quads are 3 pixels across in a 1080-line view.
    std::shared_ptr<LOD> createRock(const Rock& rock);
    std::shared_ptr<LOD> createRock(const RockParams& params);

}// namespace threepp::terrain

#endif//THREEPP_EXTRAS_TERRAIN_ROCK_HPP
