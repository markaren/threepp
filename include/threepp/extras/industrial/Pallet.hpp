// EUR pallets and what stands on them, generated from a seed.
//
// The pallet is the EPAL/EUR 1 (EN 13698-1): 1200 x 800 x 144 mm, eleven boards on nine blocks. All
// sizes are in metres. A pallet's origin is in the middle of its footprint, on the floor, with its
// 1200 mm side along x.

#ifndef THREEPP_PALLET_HPP
#define THREEPP_PALLET_HPP

#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {

    class BufferGeometry;
    class Material;

}// namespace threepp

namespace threepp::industrial {

    inline constexpr float kPalletLength = 1.2f;
    inline constexpr float kPalletWidth = 0.8f;
    inline constexpr float kPalletHeight = 0.144f;

    enum class LoadKind {
        None,       // the pallet alone
        Cartons,    // cardboard boxes in layers
        Crates,     // stacked 600 x 400 mm plastic containers, the top ones open
        Sacks,      // filled sacks in layers
        EmptyPallets// more pallets
    };

    // A box that stands in for a part in collisions, in the frame of the object it belongs to.
    struct ColliderBox {
        Vector3 center;
        Vector3 size;
        Quaternion rotation{};
        float density = 0.f;// kg/m3 of the box, for a body that moves
    };

    // A pallet's boards and blocks, each a little out of place and a little off in colour, by the seed.
    // `afar` leaves out what is smaller than a pixel from about 12 m on. A third of the triangles are left.
    std::shared_ptr<BufferGeometry> makePalletGeometry(std::uint64_t seed = 0, bool afar = false);

    // The goods alone, standing on y = 0 in the pallet's frame and no taller than maxHeight. Null for
    // LoadKind::None, and when nothing of the kind is low enough. `colliders`, when given, gets the
    // boxes that stand in for the goods: whole layers as one, a layer with cartons missing one by one.
    // A crate's box is solid, also when the crate is open. `afar` is as for a pallet: the same goods.
    std::shared_ptr<BufferGeometry> makeLoadGeometry(LoadKind kind, float maxHeight, std::uint64_t seed = 0,
                                                     std::vector<ColliderBox>* colliders = nullptr, bool afar = false);

    // One carton, crate, sack or pallet of a load as a thing of its own, with all of its sides. Its origin is in the middle
    // of its underside.
    struct LoadPiece {
        std::shared_ptr<BufferGeometry> geometry;
        Vector3 position;// where it stands in the load, in the frame of makeLoadGeometry()
        float yaw = 0.f; // about y
        std::vector<ColliderBox> colliders;// in the piece's own frame
    };

    // The goods of makeLoadGeometry() with the same arguments, piece by piece from below, also those that others hide.
    // Empty for a load that is strapped together. PalletRackPhysics.hpp's unpack() makes bodies of them.
    std::vector<LoadPiece> makeLoadPieces(LoadKind kind, float maxHeight, std::uint64_t seed = 0);

    // Materials for the two; both read the colour from the geometry's vertices.
    std::shared_ptr<Material> makePalletMaterial();
    std::shared_ptr<Material> makeLoadMaterial(LoadKind kind);

    // A pallet with its load, as one Group of two meshes ("pallet" and "load") that cast and receive
    // shadows. maxHeight is that of the load, without the pallet.
    std::shared_ptr<Group> createPallet(LoadKind kind = LoadKind::Cartons, float maxHeight = 1.2f, std::uint64_t seed = 0);

    // The boxes that stand in for createPallet() of the same arguments, in the group's frame. The
    // pallet's are its deck, nine blocks and three bottom boards, so forks go in from all four sides;
    // it weighs 25 kg.
    std::vector<ColliderBox> palletColliders(LoadKind kind = LoadKind::None, float maxHeight = 1.2f, std::uint64_t seed = 0);

}// namespace threepp::industrial

#endif//THREEPP_PALLET_HPP
