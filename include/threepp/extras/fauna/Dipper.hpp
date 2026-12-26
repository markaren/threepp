// A white-throated dipper (Cinclus cinclus), generated from a seed, and one that moves.
//
//   auto dipper = std::make_shared<fauna::Dipper>(fauna::DipperParams{}, solid);
//   dipper->water(0.f);
//   dipper->place({0.f, 0.1f, 0.f}, {0.f, 0.f, 1.f});
//   dipper->act(fauna::Dipper::Act::Stand, 4.f).walk({{0.f, 0.f, 0.3f}}).swim({{0.f, -0.2f, 0.6f}, {0.3f, -0.4f, 0.9f}}, true);
//   scene.add(dipper);
//   ...
//   dipper->update(dt);// each frame
//
// It bobs, blinks, walks on what `solid` says there is, with its feet planted there, on under the water too,
// and swims with its wings. makeDipper() gives the bird alone, standing with its wings folded.
//
// Its body is one smooth shape, and every feather on it is geometry: a shaft with barbs to both sides, laid on that shape. It
// is the bird of the north, C. c. cinclus: sooty on the belly, without the chestnut band under the bib that others have.
//
// Sizes are in metres. The bird faces +z, y is up, and the origin is on the ground between its feet.

#ifndef THREEPP_EXTRAS_FAUNA_DIPPER_HPP
#define THREEPP_EXTRAS_FAUNA_DIPPER_HPP

#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace threepp {

    class BufferGeometry;
    class Mesh;
    class MeshPhysicalMaterial;

}// namespace threepp

namespace threepp::fauna {

    struct DipperParams {
        std::uint64_t seed = 0;
        float length = 0.18f;  // bill tip to tail tip (m)
        float headYaw = 0.f;   // to its left (rad)
        float headPitch = 0.f; // up (rad)
        float tail = 0.50f;    // how far it is cocked over the line of the back (rad)

        bool operator==(const DipperParams&) const = default;
    };

    // The bones. They have no turn at rest, which is how makeDipper() stands. Every feather of the wing has one of its own,
    // so the wing opens as a wing does, from the very feathers that lie folded.
    struct DipperRig {
        static constexpr int arms = 3;// the upper arm, the forearm and the hand, with the small coverts on them
        static constexpr int primaries = 10, secondaries = 7, tertials = 3, coverts = 10;
        static constexpr int quills = primaries + secondaries + tertials + coverts;
        enum Joint {
            Trunk,
            Neck,// three, all about the root of the neck, each with more of the head's turn
            Head = Neck + 3,
            UpperLidLeft,
            LowerLidLeft,
            UpperLidRight,
            LowerLidRight,
            Tail,
            TibiaLeft,
            TarsusLeft,
            FootLeft,
            ToesLeft,
            TibiaRight,
            TarsusRight,
            FootRight,
            ToesRight,
            WingLeft,// the arm's bones, then the quills: primaries from the outermost in, secondaries, tertials, greater coverts
            WingRight = WingLeft + arms + quills,
            count = WingRight + arms + quills
        };
        struct Lie {
            Vector3 base, along, up;
        };

        std::array<Vector3, count> rest;
        std::array<Lie, arms + quills> wing;// how the left one's bones lie when it is folded
        Vector3 lid;                        // from corner to corner of the left eye: what its lids turn about, downward
        static constexpr float upperShuts = 1.40f, lowerShuts = 0.86f;// how far each does (rad)
    };

    struct DipperBody {
        std::shared_ptr<BufferGeometry> skin, plumage, bare, eyes;// bare: the bill, the legs and the feet
        std::shared_ptr<MeshPhysicalMaterial> feather, horn, eye;
        DipperRig rig;
        float length = 0.f;// (m)
        static constexpr float dry = 0.72f;// the feathers' roughness, out of the water

        // One mesh to a part, casting and receiving shadows.
        [[nodiscard]] std::vector<std::shared_ptr<Mesh>> meshes() const;
    };

    DipperBody makeDipper(const DipperParams& params);

    class Dipper: public Group {

    public:
        // How far a point is from the nearest thing it can stand on, below zero inside (m), in this object's frame.
        using Solid = std::function<float(const Vector3&)>;

        enum class Act {
            Stand,// looking about, and bobbing in bouts
            Peer  // bent forward with its head under the water, or down to the ground
        };

        // Without `solid` it stands on the plane y = 0.
        explicit Dipper(const DipperParams& params = {}, Solid solid = {});
        ~Dipper() override;

        // How high the water stands; none without it.
        void water(const std::optional<float>& level);
        // Puts it there at once, on the ground under or over `at`, and forgets what it was to do.
        void place(const Vector3& at, const Vector3& heading);

        // What to do next, after all that was asked for before. When there is no more it stands.
        Dipper& act(Act what, float seconds);
        // On foot by these places, on the ground there, at `pace` (m/s).
        Dipper& walk(const std::vector<Vector3>& way, float pace = 0.17f);
        // Off its feet and through these places with its wings, at `pace` (m/s). With `lands` the last is on the ground.
        Dipper& swim(const std::vector<Vector3>& way, bool lands, float pace = 0.42f);
        void clear();
        [[nodiscard]] bool busy() const;

        // One bob now.
        void bob();

        void update(float dt);

        // In this object's frame.
        [[nodiscard]] Vector3 joint(int bone) const;
        [[nodiscard]] Vector3 sole(int foot) const;// 0 the left
        [[nodiscard]] bool planted(int foot) const;
        [[nodiscard]] bool swimming() const;

        [[nodiscard]] const DipperBody& body() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::fauna

#endif//THREEPP_EXTRAS_FAUNA_DIPPER_HPP
