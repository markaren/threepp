
#include "threepp/renderers/common/OceanFoamTile.hpp"

#include <cstdint>

namespace {

    // Packed into little-endian 64-bit words.
    constexpr std::uint64_t kWords[] = {
#include "threepp/renderers/common/data/OceanFoamTile.inc"
    };
    static_assert(sizeof(kWords) == std::size_t{threepp::oceanfoam::kTileSize} * threepp::oceanfoam::kTileSize,
                  "OceanFoamTile.inc holds kTileSize^2 bytes");

}// namespace

const unsigned char* threepp::oceanfoam::tile() {

    return reinterpret_cast<const unsigned char*>(kWords);
}
