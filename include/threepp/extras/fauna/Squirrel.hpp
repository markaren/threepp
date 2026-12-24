// A red squirrel, generated from a seed, and one that moves.
//
//   auto squirrel = std::make_shared<fauna::Squirrel>(fauna::SquirrelParams{}, solid);
//   squirrel->place({0.f, 0.f, 0.f}, {0.f, 0.f, 1.f});
//   squirrel->act(fauna::Squirrel::Act::Eat, 6.f).go({{1.f, 0.f, 0.5f}, {1.4f, 1.f, 0.5f}}).act(fauna::Squirrel::Act::Cling, 2.f);
//   scene.add(squirrel);
//   ...
//   squirrel->update(dt);// each frame
//
// Every hair of its coat is geometry: a thin blade with a root, a middle and a tip in colours of their own, on the skin
// it grows from. All of it hangs on one set of bones. There are four levels of detail, with fewer and broader hairs far off.
//
// It walks on whatever `solid` says there is, the ground, a log or the side of a trunk, and it plants its feet there: a
// foot that carries it stays where it was put until it is lifted.

#ifndef THREEPP_EXTRAS_FAUNA_SQUIRREL_HPP
#define THREEPP_EXTRAS_FAUNA_SQUIRREL_HPP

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
    class LOD;
    class MeshPhysicalMaterial;

}// namespace threepp

namespace threepp::fauna {

    struct SquirrelParams {
        std::uint64_t seed = 0;
        float length = 0.22f; // of head and body, without the tail (m)
        float winter = 0.45f; // its coat: 0 the summer's, short and red all over; 1 the winter's, long, grey on the back, with long tufts on the ears

        bool operator==(const SquirrelParams&) const = default;
    };

    // The bones. They have no turn at rest, where it stands on all fours with its nose along +z, its back up y and the
    // middle between its hind feet at the origin; each is a place in the mesh to turn about.
    struct SquirrelRig {
        enum Joint {
            Pelvis,
            Loin,
            Back,
            Chest,
            Neck,
            Head,
            Jaw,
            EarLeft,
            EarRight,
            LidLeft,
            LidRight,
            ArmLeft,
            ForearmLeft,
            HandLeft,
            FingersLeft,
            ArmRight,
            ForearmRight,
            HandRight,
            FingersRight,
            ThighLeft,
            ShankLeft,
            FootLeft,
            ToesLeft,
            ThighRight,
            ShankRight,
            FootRight,
            ToesRight,
            Tail,// and nine more, out to the tip
            count = Tail + 10
        };
        static constexpr int tail = 10;

        std::array<Vector3, count> rest;
    };

    // The parts of one. All have skin indices and weights for the rig's bones.
    struct SquirrelBody {
        struct Level {
            std::shared_ptr<BufferGeometry> skin, fur, eyes;
        };
        std::array<Level, 4> levels;// from the finest
        std::shared_ptr<MeshPhysicalMaterial> skin, fur, eyes;
        SquirrelRig rig;
        float length = 0.f;// (m)
    };

    SquirrelBody makeSquirrel(const SquirrelParams& params);

    class Squirrel: public Group {

    public:
        // How far a point is from the nearest thing it can walk on, below zero inside (m), in this object's frame.
        using Solid = std::function<float(const Vector3&)>;

        enum class Act {
            Stand, // on all fours, head up, looking about
            Sit,   // on its haunches with the tail over its back
            Eat,   // sitting, a hazelnut between its paws
            Rise,  // up on its hind legs to see farther
            Forage,// nose down among the leaves
            Dig,   // the same, and its hands rake the leaves back under it by turns
            Cling  // flat against a trunk, head out from it
        };

        // Without `solid` it walks on the plane y = 0.
        explicit Squirrel(const SquirrelParams& params = {}, Solid solid = {});
        ~Squirrel() override;

        // Puts it there at once, on the surface nearest to `at`, and forgets what it was to do.
        void place(const Vector3& at, const Vector3& heading);

        // What to do next, after all that was asked for before. When there is no more it goes on with the last thing.
        Squirrel& act(Act what, float seconds);
        // Along these places, each on the surface nearest to it, in hops of about `stride` (m) with short stops between.
        Squirrel& go(const std::vector<Vector3>& way, float stride = 0.26f);
        // Drops all that is left to do.
        void clear();
        [[nodiscard]] bool busy() const;

        // Something for it to keep an eye on; without it, it looks about by itself.
        void watch(const std::optional<Vector3>& what);

        void update(float dt);

        // Where a joint is now, and where the sole of a foot is and whether it carries: 0 and 1 the hands, 2 and 3 the
        // feet, the left one first. In this object's frame.
        [[nodiscard]] Vector3 joint(SquirrelRig::Joint which) const;
        [[nodiscard]] Vector3 sole(int foot) const;
        [[nodiscard]] bool planted(int foot) const;

        [[nodiscard]] const SquirrelBody& body() const;
        // Holds its levels, and is kept where it is.
        [[nodiscard]] LOD& levels();

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::fauna

#endif//THREEPP_EXTRAS_FAUNA_SQUIRREL_HPP
