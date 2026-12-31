// A white-tailed eagle, generated from a seed, and one that moves: it perches, takes off, flies and lands.
//
//   auto eagle = std::make_shared<fauna::Eagle>();
//   eagle->position.copy(rock);// under its feet; it looks along +z
//   eagle->act(fauna::Eagle::Act::TakeOff);
//   scene.add(eagle);
//   ...
//   eagle->update(dt);// each frame
//
// Its head, trunk, legs and the arms of its wings are sculpted as solids (Sdf.hpp) and dressed in feathers, and both are baked into
// the textures of light skins (Unwrap.hpp, Bake.hpp). The large feathers, and those that stand off its outline, are cards. It is one
// bird in two shapes, one at rest with its wings folded and one in flight, and its bones carry each feather from the one to the
// other. Making one takes some seconds; several share a body, each with bones of its own:
//
//   const auto body = std::make_shared<const fauna::EagleBody>(fauna::makeEagle({}));
//   for (int i = 0; i < 3; ++i) pair.push_back(std::make_shared<fauna::Eagle>(body));

#ifndef THREEPP_EXTRAS_FAUNA_EAGLE_HPP
#define THREEPP_EXTRAS_FAUNA_EAGLE_HPP

#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {

    class Bone;
    class BufferGeometry;
    class MeshPhysicalMaterial;

}// namespace threepp

namespace threepp::fauna {

    struct EagleParams {
        std::uint64_t seed = 0;
        int texture = 3072;// texels to a side of the pictures of its head and of its trunk; the other ones are smaller

        bool operator==(const EagleParams&) const = default;
    };

    // The bones. They have no turn where it is stretched out in level flight, wings open, its bill along +z, its back up y and the
    // middle of its body near the origin (m).
    struct EagleRig {
        enum Joint {
            Root,
            Head,
            Tail,
            ShoulderLeft,
            ElbowLeft,
            WristLeft,
            FingersLeft,// the outer primaries, which give in the air
            ShoulderRight,
            ElbowRight,
            WristRight,
            FingersRight,
            ThighLeft,
            FootLeft,
            ThighRight,
            FootRight,
            count
        };
        // The bone each hangs from; -1 for the first.
        static constexpr std::array<int, count> parents{-1, 0, 0, 0, 3, 4, 5, 0, 7, 8, 9, 0, 0, 0, 0};

        std::array<Vector3, count> rest;
        // As it perches, y = 0 being what its toes grip: where each joint is and how it is turned.
        std::array<Vector3, count> perchedAt;
        std::array<Quaternion, count> perchedTurn;
    };

    // The parts of one. All have skin indices and weights for the rig's bones, and a morph target that is the shape of the perched
    // bird. The regions go over into it one by one.
    struct EagleBody {
        enum class Region {
            Wing,
            Hand,// the primaries
            Body,
            Tail,
            Legs,
            count
        };
        struct Part {
            Region region;
            std::shared_ptr<BufferGeometry> geometry;
            std::shared_ptr<MeshPhysicalMaterial> material;
        };
        std::vector<Part> parts;
        EagleRig rig;
        EagleParams params;
    };

    EagleBody makeEagle(const EagleParams& params);

    class Eagle: public Group {

    public:
        enum class Act {
            Perch,  // looking about, its toes round what is at the origin
            TakeOff,// from there: it crouches, unfolds, leaps and climbs away, 6 m ahead and 1 m up
            Land,   // to there: in from 6 m behind and a little above, it swoops up, brakes, grips and folds its wings
            Flap,   // one wingbeat after the other, on the spot
            Glide,
            Fly// a few wingbeats and a glide, in turn
        };

        explicit Eagle(const EagleParams& params = {});
        explicit Eagle(std::shared_ptr<const EagleBody> body);
        ~Eagle() override;

        // Begins with that, going over from what it does. It perches when it has landed, and flies on when it has taken off, from
        // where that has brought it; the scene moves it through the air.
        void act(Act what);
        [[nodiscard]] Act doing() const;
        void update(float dt);

        // Just as it is so many seconds into it, for a scene that keeps the time itself.
        void pose(Act what, float seconds);
        // How long it takes until it is over or begins again (s).
        [[nodiscard]] static float length(Act what);

        // In the air by hand: a glide `seconds` old, and over it a wingbeat, with the wings up at `stroke` 0 and 1, as far as
        // `beating` says, 0 to 1. The bones may be turned further after that.
        void fly(float seconds, float stroke, float beating);

        [[nodiscard]] const std::shared_ptr<Bone>& bone(EagleRig::Joint which) const;
        // Where a joint is now, in this object's frame.
        [[nodiscard]] Vector3 joint(EagleRig::Joint which) const;
        [[nodiscard]] const EagleBody& body() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::fauna

#endif//THREEPP_EXTRAS_FAUNA_EAGLE_HPP
