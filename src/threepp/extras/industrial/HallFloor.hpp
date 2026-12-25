// The factory hall's concrete: a slab with saw cuts and painted markings, and the textures for it.

#ifndef THREEPP_INDUSTRIAL_HALLFLOOR_HPP
#define THREEPP_INDUSTRIAL_HALLFLOOR_HPP

#include "threepp/math/Color.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {

    class BufferGeometry;
    class MeshStandardMaterial;

}// namespace threepp

namespace threepp::industrial::build {

    struct FloorRect {
        float x0 = 0.f, x1 = 0.f, z0 = 0.f, z1 = 0.f;
    };

    struct FloorLayout {
        FloorRect area;
        std::vector<FloorRect> outside;// pieces that reach out under the gates, side by side with the area
        std::vector<float> cutsX, cutsZ;// saw cuts inside the area
        std::vector<FloorRect> paint;
        std::vector<FloorRect> holes;
        std::uint64_t seed = 1;
    };

    struct FloorMeshes {
        std::shared_ptr<BufferGeometry> concrete, paint;// paint is null without any
    };

    // One plane at y = 0, divided between the two so that neither lies on the other. Every slab between
    // saw cuts takes the whole texture, mirrored at random; vertex colours carry the larger patches.
    FloorMeshes makeHallFloor(const FloorLayout& layout);

    struct ConcreteMaterials {
        std::shared_ptr<MeshStandardMaterial> slab; // with a saw cut round the texture's edge
        std::shared_ptr<MeshStandardMaterial> paint;// the slab where its paint is worn off
        std::shared_ptr<MeshStandardMaterial> cast; // for uvs in metres, no saw cut
    };

    ConcreteMaterials makeConcrete(const Color& paint, std::uint64_t seed);

}// namespace threepp::industrial::build

#endif//THREEPP_INDUSTRIAL_HALLFLOOR_HPP
