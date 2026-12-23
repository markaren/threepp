// Fences for gardens, farms and along boundaries, each style with gates made the same way: pickets, close
// boards, rails round a paddock, the Norwegian skigard of split poles, wrought iron and chain link.
//
// A fence stands along a line on the ground given by its corners. Its front, which faces the road, lies
// to the right of the way along that line: a line towards +x has its front towards +z. The ground is
// y = 0; what is below it is the part that stands in the soil. All sizes are in metres. The same
// parameters give the same fence.
//
// industrial::SafetyFence is the one for round machines.

#ifndef THREEPP_EXTRAS_TERRAIN_FENCE_HPP
#define THREEPP_EXTRAS_TERRAIN_FENCE_HPP

#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace threepp::terrain {

    class Fence: public Group {

    public:
        enum class Style {
            Picket,   // upright pales on two rails, between square posts
            Board,    // close boards under a coping, too high to look over
            Ranch,    // wide boards along the posts, as round a paddock
            Roundpole,// the skigard: split poles laid aslant between pairs of stakes, tied with withies
            Iron,     // square bars through flat rails, with rings between the upper two
            ChainLink // netting on steel tubes
        };

        // How pales and bars end. The other styles have neither.
        enum class Top {
            Pointed,// pales in a point, bars in a spear head
            Round,  // pales in a half circle, bars in a ball
            Flat
        };

        // A gate in one side of the fence, between two posts of its own and made like the fence beside
        // it. It opens towards the back.
        struct Gate {
            int side = 0;     // from corner `side` of the path to the next one
            float at = 1.f;   // its middle, from that corner
            float width = 1.f;// clear, between the posts
            bool twoLeaves = false;
            float open = 0.f;    // 0 shut, 1 as far as it goes: 100 degrees, or less if another side or a gate beside it is in the way
            bool flipped = false;// a single leaf hung on the side of the later corner

            bool operator==(const Gate&) const = default;
        };

        struct Params {
            Style style = Style::Picket;
            std::vector<Vector2> path{{-4.f, 0.f}, {4.f, 0.f}};// the corners, as (x, z)
            bool closed = false;                               // the last corner joined to the first
            float height = 1.f;                                // to the top of the pales, boards, rails or net; a coping lies on that
            float postSpacing = 1.8f;                          // at most; a side is divided evenly
            Top top = Top::Pointed;
            std::vector<Gate> gates;

            bool painted = true;    // otherwise the wood's grain or the zinc shows
            Color color{0xf3f1ea};  // of the paint, or of the bare wood or zinc
            float weathering = 0.2f;// 0 new, 1 old: wood goes grey, paint on it dirty towards the ground, and steel dull
            std::uint64_t seed = 0; // of what differs from board to board

            // The usual height, spacing, finish and colour of a style.
            static Params of(Style style);
            // The same in a closed line round a plot of this size about the origin, its front outside:
            // side 0 is the one at +z, from -x, and the others follow counterclockwise as seen from above.
            static Params plot(Style style, float length, float width);

            bool operator==(const Params&) const = default;
        };

        static std::shared_ptr<Fence> create();
        static std::shared_ptr<Fence> create(const Params& params);

        // The gates that are built for these parameters: each moved to where it fits, a little way from a
        // corner if there is room, without those there is no room for.
        [[nodiscard]] static std::vector<Gate> gates(const Params& params);

        // With gates() for its gates.
        [[nodiscard]] const Params& params() const { return params_; }

        // Where the posts stand; along a skigard, roughly where its pairs of stakes do too.
        [[nodiscard]] const std::vector<Vector2>& posts() const { return posts_; }

        // Swings gate `i` of params().gates without building the fence again: 0 shut, 1 all the way. Its
        // latch is drawn first, and of two leaves the one with the latch goes ahead of the other.
        void swing(std::size_t i, float open);

        // The posts, what is between them, and the gates as far open as they are. Pales, boards, poles, bars
        // and netting are solid together, but the boards of Style::Ranch one by one; a skigard's stakes are a
        // box for each pair. Caps, fittings and braces are left out. PhysxWorld takes them through
        // addColliderBoxes() of PalletRackPhysics.hpp.
        [[nodiscard]] std::vector<industrial::ColliderBox> colliders() const;
        // The same for these parameters. It builds the fence only if a gate is open, to find where its leaf stands.
        [[nodiscard]] static std::vector<industrial::ColliderBox> colliders(const Params& params);

    protected:
        explicit Fence(const Params& params);

    private:
        // A leaf hangs in a node of its own, whose y axis is the hinges'. The latch is a node in that one.
        struct Leaf {
            std::size_t gate;
            std::shared_ptr<Group> node;
            float shut, open;// its rotation about y

            std::shared_ptr<Group> latch;// none on the second of two leaves
            Vector3 at, slide;           // its place, and the way from there when it is drawn
            float turn;                  // about z, when it is drawn
        };

        Params params_;
        std::vector<Vector2> posts_;
        std::vector<Leaf> leaves_;
    };

}// namespace threepp::terrain

#endif//THREEPP_EXTRAS_TERRAIN_FENCE_HPP
