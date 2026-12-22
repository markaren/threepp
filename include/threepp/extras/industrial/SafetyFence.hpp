// Safety fencing round machines: posts bolted to the floor, framed panels of welded mesh between them,
// doors, and gaps for conveyors.
//
// A fence stands along a line on the floor given by its corners. Its front, where people walk, lies to
// the right of the way along that line: a line towards +x has its front towards +z. The floor is y = 0.
// All sizes are in metres. The same parameters give the same fence.

#ifndef THREEPP_SAFETYFENCE_HPP
#define THREEPP_SAFETYFENCE_HPP

#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/objects/Group.hpp"

#include <memory>
#include <vector>

namespace threepp::industrial {

    class SafetyFence: public Group {

    public:
        enum class Infill {
            Mesh, // welded wire, 30 x 50 mm
            Clear,// polycarbonate
            Sheet // steel
        };

        // A way through one side of the fence, between two posts of its own.
        struct Opening {
            enum class Kind {
                Door,      // one leaf, hinged
                DoubleDoor,// two of them
                SlidingDoor,
                Gap// nothing, or a panel over it
            };

            Kind kind = Kind::Door;
            int side = 0;       // from corner `side` of the path to the next one
            float at = 1.f;     // its middle, from that corner
            float width = 1.f;  // clear, between the posts
            float height = 0.f; // of a gap with a panel over it; 0: as high as the fence
            float open = 0.f;   // of a door: 0 shut, 1 all the way. Hinged ones open towards the front
            bool flipped = false;// hinged on the side of the later corner, or sliding that way

            bool operator==(const Opening&) const = default;
        };

        struct Params {
            std::vector<Vector2> path{{-3.f, 0.f}, {3.f, 0.f}};// the corners, as (x, z)
            bool closed = false;                               // the last corner joined to the first
            float height = 2.2f;
            float panelWidth = 1.5f;// from post to post at most; a side is divided evenly
            Infill infill = Infill::Mesh;
            std::vector<Opening> openings;

            Color postColor{0xf0b400};
            Color panelColor{0x34373a};// the frames and the mesh
            Color sheetColor{0xc3c7c6};// of Infill::Sheet

            // A closed fence round a cell of this size about the origin, its front outside: side 0 is
            // the one at +z, from -x, and the others follow counterclockwise as seen from above.
            static Params cell(float length, float width);

            bool operator==(const Params&) const = default;
        };

        static std::shared_ptr<SafetyFence> create();
        static std::shared_ptr<SafetyFence> create(const Params& params);

        // The openings that are built for these parameters: each moved to where it fits between the
        // corners, without those there is no room for.
        [[nodiscard]] static std::vector<Opening> openings(const Params& params);

        // With openings() for its openings.
        [[nodiscard]] const Params& params() const { return params_; }

        // Where the posts stand.
        [[nodiscard]] const std::vector<Vector2>& posts() const { return posts_; }

        // The posts, the panels, the doors as far open as they are, and the rails that sliding ones hang
        // from. A panel and a leaf are solid whatever they are filled with; feet, locks and buttons are
        // left out. PhysxWorld takes them through addColliderBoxes() of PalletRackPhysics.hpp.
        [[nodiscard]] std::vector<ColliderBox> colliders() const { return colliders(params_); }
        // The same without building the fence.
        [[nodiscard]] static std::vector<ColliderBox> colliders(const Params& params);

    protected:
        explicit SafetyFence(const Params& params);

    private:
        Params params_;
        std::vector<Vector2> posts_;
    };

}// namespace threepp::industrial

#endif//THREEPP_SAFETYFENCE_HPP
