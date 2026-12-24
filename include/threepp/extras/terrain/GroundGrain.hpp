// What the ground is made of, or a wall, seen from close by. A picture laid over a landscape or a road has some
// centimetres to each texel at best and is a blur at eye height. Here it is given blades, stones or aggregate a
// millimetre or two to the texel, fixed to the world and repeated without its seams showing. They vary about neutral, so
// the picture under them keeps its colours, and are gone where they would be smaller than a pixel.
//
// Vulkan reads them as the material's detail or terrain bands. GLRenderer gets the same through onBeforeCompile, after
// any hook the material has already. A material given a grain again has the new one instead.

#ifndef THREEPP_EXTRAS_TERRAIN_GROUNDGRAIN_HPP
#define THREEPP_EXTRAS_TERRAIN_GROUNDGRAIN_HPP

#include <memory>

namespace threepp {

    class MeshStandardMaterial;
    class Texture;

}// namespace threepp

namespace threepp::terrain {

    enum class Grain {
        Turf,   // blades of grass, straw and needles lying every way
        Stones, // gravel, one to four centimetres
        Asphalt,// worn aggregate of about a centimetre

        StoneDust,// crushed stone of a few millimetres and less, packed: walkways are made of it

        Rock,           // broken faces of a hand's breadth and less
        SprayedConcrete,// rough and lumpy, as it is shot on rock
        Concrete        // cast, with small holes where air was
    };

    void addGrain(MeshStandardMaterial& material, Grain grain);

    // Two of them. `shares` lies over the mesh as its map does and says how much there is of each: `first` in red,
    // `second` in green, linear. To change them later, put new data in that texture.
    void addGrain(MeshStandardMaterial& material, Grain first, Grain second, const std::shared_ptr<Texture>& shares);

}// namespace threepp::terrain

#endif//THREEPP_EXTRAS_TERRAIN_GROUNDGRAIN_HPP
