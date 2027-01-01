// The wild plants of a Norwegian summer, each one small mesh grown from a seed: the heath's (heather, hair grass),
// the wood's floor and edge (bilberry, moss, bracken, wood fern, wood sorrel, fireweed, nettle), the meadow's (tall grass, buttercup, daisy, clover,
// cranesbill, cow parsley, and plain grass) and the bog's (cotton grass, sedge tussock). Sizes are in metres, the foot at the origin;
// colours are linear, in the vertices, with the shade inside the plant, and an instance's own colour multiplies them.
//
// Every plant comes in four levels of one and the same plant, from every bell and pinnule to a few dozen triangles. A
// level keeps an even share of the pieces of the one before it, grown to the same cover. Make a few seeds of each,
// instance them with makeWildPlantMaterial(), and change level at the distances of wildPlantDistances().
//
// There are no textures and no cut-outs: a leaf is geometry. An upright blade, of grass or of heather, has two faces of its own,
// each lit for its side; a broad leaf is one sheet, which its material shows from both sides. So each plant needs its own
// material: with another's, leaves can be missing from below.

#ifndef THREEPP_EXTRAS_VEGETATION_WILDPLANTS_HPP
#define THREEPP_EXTRAS_VEGETATION_WILDPLANTS_HPP

#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector3.hpp"

#include <array>
#include <memory>
#include <vector>

namespace threepp {

    class BufferGeometry;
    class MeshPhysicalMaterial;

}// namespace threepp

namespace threepp::vegetation {

    enum class WildPlant {
        Heather,     // ling in bloom: a dome of sprigs, 0.3 m
        Fireweed,    // tall leafy stems under magenta spikes, to 1.4 m
        Moss,        // a cushion of small shoots, a few centimetres
        Bracken,     // arching fronds, to 1 m
        Nettle,      // upright stems with pairs of toothed leaves, to 1 m
        CowParsley,  // white umbels over ferny leaves, to 1.1 m
        MeadowGrass, // tall grass in ear, to 0.9 m
        HairGrass,   // fine tufts under open panicles, 0.5 m
        CottonGrass, // white fluff on thin stems, 0.45 m
        SedgeTussock,// a dense mound of arching blades, green over straw, 0.45 m
        Buttercup,   // 0.45 m
        Daisy,       // the oxeye daisy, 0.45 m
        Clover,      // red clover, 0.2 m
        Cranesbill,  // the wood cranesbill, 0.45 m
        Grass,       // plain grass: a patch of turf half a metre wide, 0.2 m
        Bilberry,    // a low bush of oval leaves, blue berries under them, 0.35 m
        WoodFern,    // the lady fern: a shuttlecock of finely cut fronds round one crown, 0.7 m
        WoodSorrel,  // a carpet a hand deep of heart-shaped leaves in threes, 0.08 m
        FeatherMoss  // a piece of the ragged carpet under spruces: arching feathered shoots that run into the next piece's, 0.04 m
    };

    inline constexpr std::array<WildPlant, 19> wildPlants{
            WildPlant::Heather, WildPlant::Fireweed, WildPlant::Moss, WildPlant::Bracken, WildPlant::Nettle,
            WildPlant::CowParsley, WildPlant::MeadowGrass, WildPlant::HairGrass, WildPlant::CottonGrass, WildPlant::SedgeTussock,
            WildPlant::Buttercup, WildPlant::Daisy, WildPlant::Clover, WildPlant::Cranesbill, WildPlant::Grass,
            WildPlant::Bilberry, WildPlant::WoodFern, WildPlant::WoodSorrel,
            WildPlant::FeatherMoss};

    inline constexpr int kWildPlantLevels = 4;

    // level: 0 close up .. 3 far off.
    [[nodiscard]] std::shared_ptr<BufferGeometry> makeWildPlant(WildPlant plant, int seed, int level = 0);

    // An open flower of a plant: where something could sit on it, in the plant's own frame, and up from there.
    struct WildPlantFlower {
        Vector3 position;
        Vector3 normal;
    };

    // The open flowers of the plant makeWildPlant() gives for this seed, at any level: the meadow's (buttercup, daisy, clover,
    // cranesbill, cow parsley) and fireweed; none for the others.
    [[nodiscard]] std::vector<WildPlantFlower> wildPlantFlowers(WildPlant plant, int seed);

    // One plant of a stand: the seed it is grown from and where it stands, turned and sized evenly.
    struct WildPlantPlace {
        int seed = 0;
        Matrix4 at;
    };

    // The plants at these places as one mesh. For far off in a wide field, which it covers with far fewer instances than one to
    // a plant. Give it the places and the seeds of the single plants it takes over from, and every plant stays where it is and
    // what it is as the camera draws away. Let it cast shadows like the levels before it, or the field turns lighter where it
    // begins.
    [[nodiscard]] std::shared_ptr<BufferGeometry> mergeWildPlants(WildPlant plant, const std::vector<WildPlantPlace>& places, int level = kWildPlantLevels - 1);

    // `plants` of them within `radius` metres of the origin, turned and sized each its own way, as one mesh. Its plants are none
    // of the single ones: use it where a field is stands from the camera on, or begins too far off for one plant to be told from
    // the next, and mergeWildPlants() where stands take over from single plants. Turf (Grass) closes only when it is planted
    // evenly, the patches and the stands each one to a cell of a grid, moved about in it.
    [[nodiscard]] std::shared_ptr<BufferGeometry> makeWildPlantStand(WildPlant plant, int seed, int plants, float radius, int level = kWildPlantLevels - 1);

    // Where levels 1, 2 and 3 take over, in metres, in a picture 1080 pixels and 50 degrees high.
    [[nodiscard]] std::array<float, 3> wildPlantDistances(WildPlant plant);

    // What this plant, or a stand of it, is drawn with.
    [[nodiscard]] std::shared_ptr<MeshPhysicalMaterial> makeWildPlantMaterial(WildPlant plant);

}// namespace threepp::vegetation

#endif//THREEPP_EXTRAS_VEGETATION_WILDPLANTS_HPP
