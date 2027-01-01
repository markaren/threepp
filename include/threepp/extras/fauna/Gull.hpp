// A herring gull, generated, that is posed the way a Flock poses its birds.
//
//   auto gull = std::make_shared<fauna::Gull>();
//   scene.add(gull);
//   ...
//   fauna::BirdPose pose;           // where it is, how far through its wingbeat, wings folded or not, ...
//   gull->pose(pose);
//
// Flock makes them by itself: Flock::create(Flock::Params::herringGull()).
//
// Every flight feather is a piece of its own on a bone of its own, so that the wing closes the way a wing does: the
// feathers slide in under each other. The coverts over them and the skin of the arm go with the same bones.
//
// Its head, trunk, legs and the arms of its wings are sculpted as one solid of named parts (SdfParts.hpp), whose look is baked
// into the textures of a light skin (Unwrap.hpp, Bake.hpp). All of a gull is one mesh with one material.
//
// It has two levels of detail. Both go through meshoptimizer when they are made (thinnedIndex), which leaves out the
// triangles that neither its shape nor its colours need, with the wings spread or folded. Beyond them a Flock draws its
// birds in one mesh, in the shape gullTemplate() gives.

#ifndef THREEPP_EXTRAS_FAUNA_GULL_HPP
#define THREEPP_EXTRAS_FAUNA_GULL_HPP

#include "threepp/core/Object3D.hpp"
#include "threepp/extras/fauna/BirdGeometry.hpp"
#include "threepp/math/Matrix4.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

namespace threepp {

    class BufferGeometry;
    class Camera;
    class MeshStandardMaterial;

}// namespace threepp

namespace threepp::fauna {

    // Bill tip to tail tip of the bird as it is modelled (m). A pose's scale and Gull's `length` make it larger or smaller.
    inline constexpr float kGullLength = 0.60f;

    // The bones. They have no turn at rest, which is with the wings spread flat.
    struct GullRig {
        static constexpr int feathers = 24;// of a wing that have a bone: 14 on the arm from the body out, then the 10 of the hand
        static constexpr int arm = 14;
        static constexpr int fan = 12;// of the tail
        static constexpr int sleeve = 8;// bones of a wing's arm: its skin and small coverts bend over them
        enum Bone {
            Body,
            Neck,
            Head,
            Tail,                       // and the rest of the fan, from the right to the left
            TibiaLeft = Tail + fan,     // Left is the +x side, a BirdPose's side 0
            TarsusLeft,
            FootLeft,
            TibiaRight,
            TarsusRight,
            FootRight,
            WingLeft,                   // its feathers, from the body out
            WingRight = WingLeft + feathers,
            ArmLeft = WingRight + feathers,
            ArmRight = ArmLeft + sleeve,
            count = ArmRight + sleeve
        };

        std::array<Vector3, count> rest;

        // The quills of the left wing, from the body out: in the spread wing, and in the one folded on the flank. The arm
        // before each folds closer to the body than the feather does.
        struct Quill {
            Vector3 base, tip;
            Vector3 foldedBase, foldedDirection, foldedNormal;// the normal is the feather's upper side
            Vector3 foldedArmBase, foldedArm, foldedArmNormal;
        };
        static constexpr std::array<int, sleeve> sleeves{0, 4, 8, 12, 14, 17, 20, 23};// the quills that the arm's bones are at
        std::array<Quill, feathers> quills;
    };

    GullRig makeGullRig();

    // The gull's trunk, neck and head without its feathers: the point at `angle` (rad) from the top, over its left side,
    // at `z`, and `out` from there; and the way out.
    Vector3 gullTrunk(float z, float angle, float out = 0.f);
    Vector3 gullTrunkNormal(float z, float angle);

    // Where the bones are for a pose, in its parent's axes and from its position.
    std::array<Matrix4, GullRig::count> poseGull(const GullRig& rig, const BirdPose& pose, const BirdKinematics& kinematics);

    // How a gull beats, glides and folds its wings.
    BirdKinematics gullKinematics(float length = kGullLength);

    // What all gulls share: the levels' geometry, with skin indices and weights for the rig's bones, and the material.
    struct GullBody {
        struct Level {
            std::shared_ptr<BufferGeometry> geometry;
            std::size_t made = 0;// triangles, before meshoptimizer
        };
        std::array<Level, 2> levels;// from the finest
        std::shared_ptr<MeshStandardMaterial> material;
        GullRig rig;
    };

    // Made once and kept for as long as somebody has it.
    std::shared_ptr<const GullBody> gullBody();

    // The flock's bird in a gull's shape and proportions, for poseBird(), and its colours, for each vertex.
    BirdTemplate gullTemplate(float length = kGullLength);
    std::array<Color, kVertsPerBird> gullColors(const BirdTemplate& tmpl);

    // The BirdShape that has gullTemplate()'s measures.
    BirdShape gullShape(float length = kGullLength);

    // How far off something at `at` looks (m): as far as it would have to be from a lens of 60 degrees to be as large in
    // the picture.
    float apparentDistance(const Camera& camera, const Vector3& at);

    class Gull: public Object3D {

    public:
        explicit Gull(float length = kGullLength);
        ~Gull() override;

        // Puts it there, in its parent's space.
        void pose(const BirdPose& pose, const BirdKinematics& kinematics = gullKinematics());

        // The level that shows, 0 the finest. The renderers' cameras pick it by how large the gull is in the picture, so
        // that a long lens gets the fine one from farther off.
        [[nodiscard]] int level() const;

        void castShadows(bool cast);

        // Where a bone is now, in its parent's space.
        [[nodiscard]] Vector3 joint(int bone) const;

        [[nodiscard]] const GullBody& body() const;

        static std::shared_ptr<Gull> create(float length = kGullLength);

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::fauna

#endif//THREEPP_EXTRAS_FAUNA_GULL_HPP
