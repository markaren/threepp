// Generated fish of flesh: they fall, flop, tire and go limp.
//
//     auto fish = SoftFish::create({.count = 12});
//     fish->body()->colliders.emplace_back();        // a floor at y = 0
//     scene.add(fish);
//     fish->place(0, Matrix4().makeTranslation(0.f, 1.f, 0.f));
//     // every frame
//     fish->update(clock.getDelta());
//
// They are one SoftMesh, so they push on one another and on its colliders, and whatever a SoftMesh can do can be done to
// them through body(). Each has a skull and a spine in its flesh, so it is the body and the tail that bend. A live one flops
// with the muscle down its flanks: a few hard beats, a rest, and again, each time a little weaker, until it hangs over
// whatever it lies on.
//
// Everything is in the node's own frame. The same parameters and the same steps in time give the same motion.

#ifndef THREEPP_EXTRAS_FAUNA_SOFTFISH_HPP
#define THREEPP_EXTRAS_FAUNA_SOFTFISH_HPP

#include "threepp/core/Object3D.hpp"
#include "threepp/extras/fauna/Fish.hpp"
#include "threepp/objects/SoftMesh.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace threepp::fauna {

    struct SoftFishParams {
        // The fish they are made of, taken in turn until there are `count`. Each costs a set of textures. Empty: three of
        // every species, no two alike.
        std::vector<FishParams> kinds;
        int count = 9;
        float lengthSpread = 0.08f;// the standard deviation of their lengths, over that of their kind
        std::uint64_t seed = 0;

        float vigour = 1.f;    // of the beats of a fresh one: 0 never moves
        float stamina = 12.f;  // it flops for so long once it is put somewhere, about (s)

        int textureSize = 1024;// texels a side, for each kind
        int level = 1;         // of detail, of Fish::levels
        SoftMesh::Params flesh = usualFlesh();// if it has a firmness, that is in place of the bones

        static SoftMesh::Params usualFlesh();
    };

    class SoftFish: public Object3D {

    public:
        explicit SoftFish(const SoftFishParams& params);

        static std::shared_ptr<SoftFish> create(const SoftFishParams& params = {});

        [[nodiscard]] const std::string& type() const override;

        // Puts a fish unstrained at `pose`, moving at `velocity` (m/s): the snout along +z, the back up, the origin in the
        // middle of its length. Until it is put somewhere it is not there at all.
        void place(int fish, const Matrix4& pose, const Vector3& velocity = {});

        // Lets `dt` seconds go by. Once a frame, before the scene is drawn.
        void update(float dt);

        struct Individual {
            FishSpecies species = FishSpecies::Saithe;
            int kind = 0;       // of SoftFishParams::kinds
            float length = 0.f; // (m)
            float mass = 0.f;   // (kg)
            Vector3 center;     // of its mass, from the middle of its length: where it balances (m)
            float life = 1.f;   // 1 fresh, 0 limp
            bool placed = false;
        };
        [[nodiscard]] int count() const;
        [[nodiscard]] const Individual& fish(int i) const;

        // How much life is left in it. It goes on ebbing from there.
        void setLife(int fish, float life);

        // The flesh: its colliders, its frames, its stiffness. The fish are its parts, by their numbers.
        [[nodiscard]] const std::shared_ptr<SoftMesh>& body() const;

        [[nodiscard]] const SoftFishParams& params() const;

        ~SoftFish() override;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::fauna

#endif//THREEPP_EXTRAS_FAUNA_SOFTFISH_HPP
