// From sculpture to light skin: each solid part is painted, thinned, laid flat and baked.

#ifndef THREEPP_FAUNA_EAGLE_SKINS_HPP
#define THREEPP_FAUNA_EAGLE_SKINS_HPP

#include "Feathers.hpp"
#include "Loft.hpp"
#include "Shape.hpp"

#include <memory>
#include <vector>

namespace threepp {
    class DataTexture;
}

namespace threepp::fauna::eagle {

    struct Skin {
        std::vector<Vector3> at;// where it was sculpted (mm)
        std::vector<Vector2> uv;
        std::vector<unsigned int> index;
        std::vector<unsigned int> vertices;// the same number on both sides of a seam
        std::shared_ptr<DataTexture> colour, normals, shade;// shade: how open it lies in red, how rough it is in green

        // Smooth normals once its vertices are at these places instead.
        [[nodiscard]] std::vector<Vector3> facing(const std::vector<Vector3>& places) const;
    };

    struct Skins {
        Skin head, trunk, thigh, arm, foot;// the limbs of the left side
    };
    // `size` texels to a side for the head and the trunk, and less for the limbs.
    Skins makeSkins(const Shape& shape, const Pictures& pictures, const Loft& perched, const Tint& tint, const CoatPlan& plan, const Bare& bare, int size, std::uint64_t seed);

}// namespace threepp::fauna::eagle

#endif//THREEPP_FAUNA_EAGLE_SKINS_HPP
