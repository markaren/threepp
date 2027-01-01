// Butterflies that fly about a meadow by themselves: they flutter and glide, drop in on flowers to feed, sit there with
// their wings open or shut, and spiral up round each other when two of them meet.
//
//   auto butterflies = fauna::Butterflies::create({.count = 40, .center = {0.f, 0.f, 0.f}, .radius = 6.f});
//   butterflies->setGround([](float x, float z) { return heightAt(x, z); });
//   butterflies->setFlowers(flowers);// where they may sit
//   scene.add(butterflies);
//   // every frame
//   butterflies->update(clock.getDelta());
//
// They are drawn as a few instanced meshes, on GL and on Vulkan alike. Everything is in the node's own frame: its ground,
// its flowers and its butterflies. The same parameters and the same steps in time give the same flight.

#ifndef THREEPP_EXTRAS_FAUNA_BUTTERFLIES_HPP
#define THREEPP_EXTRAS_FAUNA_BUTTERFLIES_HPP

#include "threepp/extras/fauna/Butterfly.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Vector3.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace threepp::fauna {

    // A place to sit.
    struct ButterflyFlower {
        Vector3 position;        // where its feet go
        Vector3 normal{0, 1, 0}; // up from there
        bool nectar = true;      // it feeds there; else it only rests
    };

    struct ButterfliesParams {
        int count = 30;
        std::vector<ButterflySpecies> species;// those that fly here, in turn; empty: all seven
        Vector3 center{0.f, 0.f, 0.f};        // of the ground they keep to
        float radius = 6.f;                   // and how far out from it (m)
        float height = 1.4f;                  // the highest they wander over the ground (m)
        std::uint32_t seed = 1;
    };

    enum class ButterflyState {
        Flying,
        Landing,// making for a flower
        Settled,// sitting on it
        Dancing // spiralling up round another
    };

    class Butterflies: public Object3D {

    public:
        explicit Butterflies(const ButterfliesParams& params = {});
        ~Butterflies() override;

        static std::shared_ptr<Butterflies> create(const ButterfliesParams& params = {});

        [[nodiscard]] const std::string& type() const override;

        // The height of the ground. None: it is flat, at params.center.y.
        void setGround(std::function<float(float x, float z)> height);

        // Where they may sit. Those sitting on the old ones take off.
        void setFlowers(std::vector<ButterflyFlower> flowers);

        // Lets them fly for `dt` seconds. Once a frame.
        void update(float dt);

        // Puts up those within `radius` of a point and sends them away from it.
        void startle(const Vector3& from, float radius = 1.f);

        struct Flier {
            Vector3 position;        // its thorax, with the bounce of its beats
            Vector3 velocity;        // of its way, without the bounce
            Quaternion rotation;     // it faces +z
            ButterflySpecies species = ButterflySpecies::Peacock;
            ButterflyState state = ButterflyState::Flying;
            ButterflyPose pose;
            float size = 1.f;        // against the species' usual
            int flower = -1;         // the one it sits on or makes for
        };
        [[nodiscard]] int count() const;
        [[nodiscard]] const Flier& flier(int i) const;

        // Puts one at rest on a flower now, for a picture.
        void settle(int i, int flower);

        [[nodiscard]] const ButterfliesParams& params() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::fauna

#endif//THREEPP_EXTRAS_FAUNA_BUTTERFLIES_HPP
