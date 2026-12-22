// Ladders: fixed ones of steel with brackets, handrails and a safety cage, and leaning ones of aluminium
// or timber.
//
// A ladder's origin is on the floor at its foot, under the middle of the lowest rung. It goes up y with
// its front, the side it is climbed from, towards +z; the wall is behind it. All sizes are in metres.
// The same parameters give the same ladder.
//
// The android climbs one that its controller knows of: see CharacterController::addLadder().

#ifndef THREEPP_LADDER_HPP
#define THREEPP_LADDER_HPP

#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace threepp::industrial {

    class Ladder: public Group {

    public:
        enum class Kind {
            Steel,    // flat bar stiles and round rungs, welded
            Aluminium,// box section stiles and ribbed rungs, on rubber feet
            Timber    // turned rungs let through the stiles
        };

        struct Params {
            Kind kind = Kind::Steel;
            float height = 3.6f;  // of the landing it leads up to; without rails, of its upper end
            float width = 0.45f;  // clear, between the stiles
            float pitch = 0.3f;   // from rung to rung, or as near to it as divides the height evenly
            float lean = 0.f;     // degrees from upright, the top away from the climber
            float standoff = 0.2f;// from the rungs back to the wall, spanned by brackets; 0: free of a wall

            // Handrails go on for 1.1 m above the landing, far enough apart to walk between, and the top
            // rung is level with it. Without them the ladder leads nowhere: it leans on something.
            bool rails = true;
            bool cage = false;// hoops round the climber's back, from 2.3 m up; steel ladders only

            Color color{0xb4babd};
            bool painted = false;// or the metal's own surface, zinc or aluminium
            std::uint64_t seed = 1;

            // One to lean on a wall or a roof's edge, with its upper end at `height`.
            static Params leaning(float height, Kind kind = Kind::Aluminium);

            bool operator==(const Params&) const = default;
        };

        static std::shared_ptr<Ladder> create();
        static std::shared_ptr<Ladder> create(const Params& params);

        [[nodiscard]] const Params& params() const { return params_; }

        // The rungs' middles from the lowest up, in the ladder's frame. A foot stands rungRadius() above.
        [[nodiscard]] const std::vector<Vector3>& rungs() const { return rungs_; }
        [[nodiscard]] float rungRadius() const;
        // From rung to rung along the stiles.
        [[nodiscard]] float spacing() const { return spacing_; }

        // A handrail's middle to the ladder's, along x, and its radius.
        static constexpr float railOffset = 0.34f, railRadius = 0.02f;
        // Of the handrails above the landing.
        static constexpr float railHeight = 1.1f;

        // Boxes that stand in for all of it, in the ladder's frame. PhysxWorld takes them through
        // addColliderBoxes() of PalletRackPhysics.hpp.
        [[nodiscard]] std::vector<ColliderBox> colliders() const;

    protected:
        explicit Ladder(const Params& params);

    private:
        Params params_;
        std::vector<Vector3> rungs_;
        float spacing_ = 0.3f;
    };

}// namespace threepp::industrial

#endif//THREEPP_LADDER_HPP
