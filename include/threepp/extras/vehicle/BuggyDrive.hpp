// Drives a Buggy over the meshes of a scene, without a physics engine.
//
//     auto car = vehicle::Buggy::create();
//     scene->add(car);
//
//     vehicle::BuggyDrive drive(*car);
//     drive.addCollider(*terrain);
//     drive.place({4.f, 0.f, 0.f});
//
//     // every frame
//     drive.input = {throttle, steer};
//     drive.update(dt);
//
// The meshes stay where they are and give way to nothing. For a world of things that move, see
// BuggyPhysics.hpp, which drives the same.

#ifndef THREEPP_BUGGYDRIVE_HPP
#define THREEPP_BUGGYDRIVE_HPP

#include "threepp/extras/vehicle/DrivenBuggy.hpp"

#include <memory>

namespace threepp::vehicle {

    class BuggyDrive final: public DrivenBuggy {

    public:
        // The car, which update() moves, is to be a child of the scene, or of something at the origin.
        explicit BuggyDrive(Buggy& car, const BuggyDynamics::Settings& settings = {});
        ~BuggyDrive() override;

        // Something to drive on and to run into: every mesh under `object`, where it is now, but not the car
        // itself. The triangles are copied: add it again after moving it. `grip` is what tyres find on it: 1
        // on rock and dry soil, 0.6 on loose gravel, 0.15 on ice. Without `recursive` only the object itself.
        void addCollider(Object3D& object, float grip = 1.f, bool recursive = true);
        void removeCollider(const Object3D& object);

        void place(const Vector3& position, float heading = 0.f) override;

        void update(float dt);

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::vehicle

#endif//THREEPP_BUGGYDRIVE_HPP
