// What the wheels of a buggy throw up on dry ground: a cloud that hangs behind it, and grit where a wheel spins
// or slides.
//
//     auto dust = vehicle::BuggyDust::create();
//     scene->add(dust);
//
//     // every frame, once the car has moved
//     dust->update(dt, drive.dynamics());

#ifndef THREEPP_BUGGYDUST_HPP
#define THREEPP_BUGGYDUST_HPP

#include "threepp/extras/vehicle/BuggyDynamics.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"

#include <functional>
#include <memory>

namespace threepp::vehicle {

    // To be a child of the scene, or of something at the origin: what has left a wheel stays behind.
    class BuggyDust: public Group {

    public:
        struct Params {
            Color color{0xcdc0ab};         // of the ground, dry
            float amount = 1.f;            // 0 none, 1 dry soil and gravel
            Vector3 wind{0.6f, 0.f, 0.3f}; // m/s
            // How dusty it is at a place, 0 to 1. Without this it is the same everywhere.
            std::function<float(const Vector3& place)> ground;
        };
        // They may change at any time.
        Params params;

        static std::shared_ptr<BuggyDust> create();
        static std::shared_ptr<BuggyDust> create(const Params& params);

        void update(float dt, const BuggyDynamics& car);
        // All of it gone at once, for a car that was put somewhere else.
        void clear();

        ~BuggyDust() override;

    protected:
        explicit BuggyDust(const Params& params);

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::vehicle

#endif//THREEPP_BUGGYDUST_HPP
