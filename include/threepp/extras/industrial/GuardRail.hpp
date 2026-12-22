// Guard rails: tubular handrails for platforms and stairheads, and steel barriers that stop a truck.
//
// A rail stands along a line on the floor given by its corners. Its front, where people walk, lies to
// the right of the way along that line: a line towards +x has its front towards +z. The floor is y = 0.
// All sizes are in metres. The same parameters give the same rail.

#ifndef THREEPP_GUARDRAIL_HPP
#define THREEPP_GUARDRAIL_HPP

#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/objects/Group.hpp"

#include <memory>
#include <vector>

namespace threepp::industrial {

    class GuardRail: public Group {

    public:
        enum class Kind {
            Handrail,// round tube, with a rail at half height and a toe board
            Barrier  // ribbed beams between square posts
        };

        // A way through one side of the rail.
        struct Opening {
            int side = 0;        // from corner `side` of the path to the next one
            float at = 1.f;      // its middle, from that corner
            float width = 0.9f;  // clear, between the posts
            bool gate = false;   // closed by a swing gate that opens towards the front; handrails only
            float open = 0.f;    // of the gate: 0 shut, 1 all the way
            bool flipped = false;// hinged on the side of the later corner

            bool operator==(const Opening&) const = default;
        };

        struct Params {
            Kind kind = Kind::Handrail;
            std::vector<Vector2> path{{-2.f, 0.f}, {2.f, 0.f}};// the corners, as (x, z)
            bool closed = false;                               // the last corner joined to the first
            float height = 1.1f;                               // of the handrail's middle, or a barrier's posts
            float spacing = 1.5f;                              // from post to post at most
            bool toeBoard = true;                              // of a handrail
            std::vector<Opening> openings;

            Color color{0xb4babd};
            bool painted = false;// or zinc

            // A yellow barrier with one beam, 0.45 m high, or two, 1.1 m high.
            static Params barrier(int beams = 1);

            bool operator==(const Params&) const = default;
        };

        // The width of an opening that leads to a Ladder with handrails, with its middle at the ladder's.
        static constexpr float ladderOpening = 0.8f;

        static std::shared_ptr<GuardRail> create();
        static std::shared_ptr<GuardRail> create(const Params& params);

        // The openings that are built for these parameters: each moved to where it fits between the
        // corners, without those there is no room for.
        [[nodiscard]] static std::vector<Opening> openings(const Params& params);

        // With openings() for its openings.
        [[nodiscard]] const Params& params() const { return params_; }

        // Where the posts stand.
        [[nodiscard]] const std::vector<Vector2>& posts() const { return posts_; }

        // The posts, the rails or beams between them, the toe board, and the gates as far open as they
        // are. Bends are square corners; feet and base plates are left out. PhysxWorld takes them through
        // addColliderBoxes() of PalletRackPhysics.hpp.
        [[nodiscard]] std::vector<ColliderBox> colliders() const { return colliders(params_); }
        // The same without building the rail.
        [[nodiscard]] static std::vector<ColliderBox> colliders(const Params& params);

    protected:
        explicit GuardRail(const Params& params);

    private:
        Params params_;
        std::vector<Vector2> posts_;
    };

}// namespace threepp::industrial

#endif//THREEPP_GUARDRAIL_HPP
