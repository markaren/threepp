// From sculpture to light skin: the gull's solid parts are painted, thinned, laid flat and baked. The picture of a vane that its
// large feathers carry is a strip beside them, so that all of a gull is one mesh with one material.

#ifndef THREEPP_FAUNA_GULL_SKIN_HPP
#define THREEPP_FAUNA_GULL_SKIN_HPP

#include "threepp/extras/fauna/Gull.hpp"
#include "threepp/math/Vector2.hpp"

#include <array>
#include <cstddef>
#include <memory>

namespace threepp {
    class DataTexture;
}

namespace threepp::fauna::gull {

    // What the strip's colours are to be multiplied by to be white.
    constexpr float kVaneWhite = 1.f / 0.85f;
    // Where on the pictures a vane is: `along` it from the quill, 0..1, and `across` from edge to edge, -1..1, the shaft at 0.
    Vector2 onVane(float along, float across);

    struct Skin {
        // Both sides of the bird, in metres, from the finest: position, normal, uv, skinIndex and skinWeight.
        std::array<std::shared_ptr<BufferGeometry>, 2> levels;
        std::size_t made = 0;                                 // triangles of the sculpture
        std::shared_ptr<DataTexture> colour, normals, surface;// surface: how open it lies in red, how rough it is in green
    };
    Skin makeSkin(const GullRig& rig);

}// namespace threepp::fauna::gull

#endif//THREEPP_FAUNA_GULL_SKIN_HPP
