// What stands on a pallet: cartons, plastic crates and sacks, built of the faces that can be seen of them and printed
// from one picture (Packaging.hpp).

#ifndef THREEPP_INDUSTRIAL_GOODS_HPP
#define THREEPP_INDUSTRIAL_GOODS_HPP

#include "SolidBuilder.hpp"

#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/math/Rng.hpp"

#include <cstdint>
#include <vector>

namespace threepp::industrial::build {

    using Colliders = std::vector<ColliderBox>;

    inline Color shade(const Color& c, float by) { return Color(c.r * by, c.g * by, c.b * by); }
    inline Color mixed(const Color& a, const Color& b, float t) { return Color(a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t); }

    // base * a shift and a turn about y through (x, y, z).
    Matrix4 placed(const Matrix4& base, float x, float y, float z, float yaw);

    // A box of `size` with the middle of its underside at (x, y, z).
    void stand(Colliders& out, float x, float y, float z, const Vector3& size, float density);

    // How many layers of `step` fit, a random share of them left out.
    int layersFor(math::Rng& rng, float maxHeight, float step, float least);

    // Goods on y = 0 in the builder's frame, over a pallet's outline and no taller than maxHeight; nothing when that is too
    // low for them. `seed` deals out the cartons' formats and prints in turn, so seeds that follow each other look different.
    // `pieces`, when given, gets what makeLoadPieces() returns.
    void addCartons(SolidBuilder& b, math::Rng& rng, float maxHeight, std::uint64_t seed, Colliders& solids, std::vector<LoadPiece>* pieces = nullptr);
    void addCrates(SolidBuilder& b, math::Rng& rng, float maxHeight, Colliders& solids, std::vector<LoadPiece>* pieces = nullptr);
    void addSacks(SolidBuilder& b, math::Rng& rng, float maxHeight, Colliders& solids, std::vector<LoadPiece>* pieces = nullptr);

}// namespace threepp::industrial::build

#endif//THREEPP_INDUSTRIAL_GOODS_HPP
