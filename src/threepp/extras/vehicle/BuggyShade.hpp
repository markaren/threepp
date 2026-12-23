// The ground under the car, for GLRenderer: it lights a place under a car as it does one in the open, and the car
// seems to float over it. What the ground is made of is told here how much of the sky the car hides from it.

#ifndef THREEPP_BUGGYSHADE_HPP
#define THREEPP_BUGGYSHADE_HPP

#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector4.hpp"

#include <array>
#include <memory>

namespace threepp {

    class Material;

}// namespace threepp

namespace threepp::vehicle {

    class BuggyShade {

    public:
        BuggyShade();
        BuggyShade(const BuggyShade&) = delete;
        BuggyShade& operator=(const BuggyShade&) = delete;
        ~BuggyShade();

        void add(const std::shared_ptr<Material>& ground);
        // The car is here now, and its tyres' feet are there in its frame, with how far each is steered.
        void move(const Matrix4& car, const std::array<Vector4, 4>& feet);
        void leave();// it is nowhere

        struct Place {
            Matrix4 inCar, tyres;// the world in the car's frame, and a column for each foot
        };

    private:
        // Each ground's hook has a share of it, and so has the hook of a copy of its material.
        std::shared_ptr<Place> place_ = std::make_shared<Place>();
    };

}// namespace threepp::vehicle

#endif//THREEPP_BUGGYSHADE_HPP
