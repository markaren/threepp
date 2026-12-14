// What sea foam looks like from above: the detail tile both renderers draw an
// ocean's foam with. A photograph, not a generated pattern: "Ocean foam drone
// view" by Tommy Lisbin (Huntington Beach, 2017), dedicated to the public
// domain under CC0 1.0 (published on Unsplash before 5 June 2017; Wikimedia
// Commons, File:Ocean_foam_drone_view_(Unsplash).jpg). From it: the foam over
// open water, luminance with the large-scale light and water colour taken out
// and the local contrast normalised (foam density, not brightness), cross-faded
// over its own edges so it wraps, and equalised by rank, so the fraction of the
// tile above any level is that level: foam drawn where tile > 1 - F covers F.
// data/OceanFoamTile.md has the source and the steps.

#ifndef THREEPP_OCEANFOAMTILE_HPP
#define THREEPP_OCEANFOAMTILE_HPP

#include <cstddef>

namespace threepp::oceanfoam {

    constexpr unsigned int kTileSize = 512;

    // kTileSize x kTileSize bytes, one a texel, row by row.
    const unsigned char* tile();

}// namespace threepp::oceanfoam

#endif//THREEPP_OCEANFOAMTILE_HPP
