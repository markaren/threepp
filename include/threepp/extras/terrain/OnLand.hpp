// Something that stands on the land: what it is, for labelled pictures, and what of it a body can run into.

#ifndef THREEPP_EXTRAS_TERRAIN_ONLAND_HPP
#define THREEPP_EXTRAS_TERRAIN_ONLAND_HPP

#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/math/Vector3.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {
    class Object3D;
}

namespace threepp::terrain {

    // The classes in a labelled picture. The numbers stay as they are: data sets are made with them.
    enum class LandClass : std::uint32_t {
        None = 0,// the sky, and what was never placed
        Ground = 1,
        Road = 2,
        Trail = 3,
        Water = 4,
        Streambed = 5,
        Tree = 6,
        Bush = 7,
        Plant = 8,// grass, herbs and heather
        Rock = 9,
        Bridge = 10,
        Tunnel = 11,
        Guardrail = 12,
        Sign = 13,
        Pole = 14,
        Building = 15,
        Fence = 16
    };

    // Something upright: a trunk, a pole.
    struct ColliderPost {
        Vector3 foot;
        float radius = 0.1f;
        float height = 1.f;
    };

    // All in the world.
    struct LandBodies {
        std::vector<ColliderPost> posts;
        std::vector<industrial::ColliderBox> boxes;
        bool surface = false;// and its meshes, triangle by triangle: a road, a bridge
    };

    struct OnLand {
        std::shared_ptr<Object3D> object;
        LandClass what = LandClass::None;
        LandBodies bodies;
    };

}// namespace threepp::terrain

#endif//THREEPP_EXTRAS_TERRAIN_ONLAND_HPP
