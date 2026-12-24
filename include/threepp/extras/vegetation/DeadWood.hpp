// A tree that has fallen and lies on the floor of the wood: a length of trunk with its bark, bare where that has come off,
// stubs where its branches were, splintered at both ends, and green with moss and algae on the side that faces up.
//
// All sizes are in metres. The log lies along x, its middle over the origin and its underside at about y = 0. The bark's maps are
// drawn by makeBarkTextures() (TreeTextures.hpp); no files are needed. To grow moss cushions on it, or to let leaves fall on it,
// give it to LitterBed::settle() (ForestLitter.hpp).

#ifndef THREEPP_EXTRAS_VEGETATION_DEADWOOD_HPP
#define THREEPP_EXTRAS_VEGETATION_DEADWOOD_HPP

#include "threepp/extras/vegetation/TreeTextures.hpp"

#include <array>
#include <memory>
#include <vector>

namespace threepp {

    class BufferGeometry;
    class MeshStandardMaterial;

}// namespace threepp

namespace threepp::vegetation {

    struct LogParams {
        unsigned int seed = 1;
        float length = 3.f;
        float radius = 0.14f;// at its thick end
        float taper = 0.35f; // how much thinner the other end is, as a share
        float bend = 0.05f;  // how far its middle lies off the straight line, as a share of the length
        int stubs = 5;       // of broken branches
        float moss = 0.55f;  // 0 none, 1 all of its upper side
        float bare = 0.15f;  // share of it that has lost its bark
        BarkStyle bark = BarkStyle::Furrowed;
        std::array<float, 3> barkColor{0.30f, 0.26f, 0.21f};
        unsigned int textureSize = 1024;// texels a side, for half a metre round it by a metre along it

        bool operator==(const LogParams&) const = default;
    };

    struct FallenLog {
        // The bark and the wood in one mesh, from the finest, each with about a quarter of the triangles of the one before.
        std::vector<std::shared_ptr<BufferGeometry>> levels;
        std::shared_ptr<MeshStandardMaterial> material;
        // The broken ends and stubs, splinters of bare wood: one mesh for all levels.
        std::shared_ptr<BufferGeometry> splinters;
        std::shared_ptr<MeshStandardMaterial> splinterMaterial;
    };

    // The log of the parameters: the same one every time.
    [[nodiscard]] FallenLog makeFallenLog(const LogParams& params);

}// namespace threepp::vegetation

#endif//THREEPP_EXTRAS_VEGETATION_DEADWOOD_HPP
