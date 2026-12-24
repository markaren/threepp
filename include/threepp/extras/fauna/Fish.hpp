// Fish, generated from a species, a length and a seed: saithe, cod and mackerel.
//
// A fish is one mesh, the body with its fins and eyes, and one set of textures. Its snout points along +z and its back
// up y, as the birds' do, and its origin is in the middle of its length on the line from the snout to the tail's root.
// All sizes are in metres. The same parameters give the same fish.
//
// The mouth opens: the lower jaw swings down about its corner, and there is a throat to look into.
//
// The body is a closed surface, its mouth open or not, so it can be filled: SoftMesh::create(fish.levels[1], fish.material).

#ifndef THREEPP_EXTRAS_FAUNA_FISH_HPP
#define THREEPP_EXTRAS_FAUNA_FISH_HPP

#include "threepp/math/Vector3.hpp"
#include "threepp/objects/LOD.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {

    class BufferGeometry;
    class MeshPhysicalMaterial;

}// namespace threepp

namespace threepp::fauna {

    enum class FishSpecies {
        Saithe, // dark back, silver flanks, a straight pale lateral line, a forked tail
        Cod,    // heavy head with a barbel, mottled, the lateral line arched, a tail cut nearly square
        Mackerel// a spindle with wavy bars over the back, finlets, a deeply forked tail
    };

    struct FishParams {
        FishSpecies species = FishSpecies::Saithe;
        std::uint64_t seed = 0;
        float length = 0.f;    // from the snout to the tips of the tail (m); 0: one usual for the species
        float condition = 1.f; // how well fed it is: its weight over the usual one for its length
        float spread = 0.7f;   // of the fins: 0 laid back along the body, 1 raised
        int textureSize = 1024;// texels a side

        float mouth = 0.f;      // 0 shut, 1 gaping
        // Gives the levels a morph target that opens the mouth the rest of the way, to move it afterwards: a mesh's
        // morphTargetInfluences()[0] goes from 0, as `mouth` says, to 1, gaping.
        bool mouthMorph = false;
        // Gives the levels skin indices and weights for the bones of a FishRig, to bend the body and to open the mouth with
        // as a SkinnedMesh. The mouth is shut in the mesh then, whatever `mouth` says.
        bool rig = false;

        bool operator==(const FishParams&) const = default;
    };

    // The bones a fish made with `rig` hangs on. They have no turn at rest: each is a place in the mesh to turn about.
    struct FishRig {
        // Along the spine, from the one that carries the head to the one in the tail fin; then the lower jaw and the upper,
        // which go with the head's.
        static constexpr int spine = 9, jaw = spine, snout = spine + 1, count = spine + 2;

        std::array<Vector3, count> rest;
        float gape = 0.f;                     // how far the lower jaw turns about x to open the mouth all the way (rad)
        static constexpr float lift = -0.20f; // of the lower jaw's turn is the upper's
    };

    struct Fish {
        // From the finest, each cut half as finely as the one before, and thinned where the fish is smooth. All take `material`.
        std::vector<std::shared_ptr<BufferGeometry>> levels;
        // Colour, normal, roughness and metalness maps of this very fish, its skin wet but not evenly so.
        std::shared_ptr<MeshPhysicalMaterial> material;
        Vector3 min, max;  // the bounds of the finest level
        float length = 0.f;// (m)
        float mass = 0.f;  // (kg) of the body's volume
        FishRig rig;
    };

    // The length usual for a grown fish of the species (m).
    [[nodiscard]] float usualLength(FishSpecies species);

    // The fish of the parameters. For many that swim, see School.
    Fish makeFish(const FishParams& params);

    // The fish's levels under a LOD node, casting and receiving shadows.
    std::shared_ptr<LOD> createFish(const Fish& fish);
    std::shared_ptr<LOD> createFish(const FishParams& params);

}// namespace threepp::fauna

#endif//THREEPP_EXTRAS_FAUNA_FISH_HPP
