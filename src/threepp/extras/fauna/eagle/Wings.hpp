// The large feathers in both poses: the spread wing with its slotted tips and the fanned tail, and the folded wing and the closed
// tail. The folded one is designed flat in the side view, (z, y), traced over a photograph and lifted onto the body. In metres.

#ifndef THREEPP_FAUNA_EAGLE_WINGS_HPP
#define THREEPP_FAUNA_EAGLE_WINGS_HPP

#include "Feathers.hpp"
#include "Loft.hpp"

#include <vector>

namespace threepp::fauna::eagle {

    struct SpreadWing {
        std::vector<Sheet> feathers;
        std::vector<Sheet> primaries;// ten, from the innermost
    };
    // `side` 1 for the left one, -1 for the right one.
    SpreadWing spreadWing(float side, std::uint64_t seed);
    // How much the tip of a primary gives in the air.
    float flexOf(int primary);

    // Where the outside of the perched trunk is, over the side view.
    class Flank {
    public:
        explicit Flank(const Loft& perched);
        struct Spot {
            Vector3 at, facing;
        };
        // `tuck`: at the front the wing lies close in, under the feathers of the breast.
        [[nodiscard]] Spot place(const Vector2& q, float off, float side, bool tuck = true) const;

    private:
        Table<3> table_;// how far out, and how that changes with z and y
    };
    std::vector<Sheet> foldedWing(const Flank& flank, float side, std::uint64_t seed);

    struct TailFeathers {
        std::vector<Sheet> fan, over, under;// twelve, and what covers their roots
    };
    TailFeathers fannedTail(std::uint64_t seed);
    TailFeathers closedTail(std::uint64_t seed);

}// namespace threepp::fauna::eagle

#endif//THREEPP_FAUNA_EAGLE_WINGS_HPP
