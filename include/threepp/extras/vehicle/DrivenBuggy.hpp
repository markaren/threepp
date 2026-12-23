// A Buggy that drives, whatever it drives on: what BuggyDrive (the meshes of a scene) and BuggyPhysics (a
// PhysxWorld) have in common, and all that whoever is at its wheel needs to know, a person or a
// CharacterController.

#ifndef THREEPP_DRIVENBUGGY_HPP
#define THREEPP_DRIVENBUGGY_HPP

#include "threepp/extras/vehicle/BuggyDynamics.hpp"

#include <cmath>

namespace threepp::vehicle {

    class DrivenBuggy {

    public:
        // What the driver does. It stays so until it is changed.
        BuggyInput input;

        virtual ~DrivenBuggy() = default;
        DrivenBuggy(const DrivenBuggy&) = delete;
        DrivenBuggy& operator=(const DrivenBuggy&) = delete;

        [[nodiscard]] Buggy& car() const { return *car_; }

        // Its speed, what its wheels do, and the settings, which may change at any time.
        [[nodiscard]] BuggyDynamics& dynamics() { return model_; }
        [[nodiscard]] const BuggyDynamics& dynamics() const { return model_; }

        // Lets the car stand on what is under `position`, with its nose towards +z turned by `heading` radians.
        virtual void place(const Vector3& position, float heading = 0.f) = 0;

        // Back on its wheels, where it is.
        void recover() { place(model_.body.position, heading()); }

        // The way its nose points, around y from +z.
        [[nodiscard]] float heading() const {
            Vector3 ahead(0.f, 0.f, 1.f);
            ahead.applyQuaternion(model_.body.rotation);
            return std::atan2(ahead.x, ahead.z);
        }

        // Whether it lies on its side or its roof and will not get up by itself.
        [[nodiscard]] bool overturned() const {
            Vector3 up(0.f, 1.f, 0.f);
            up.applyQuaternion(model_.body.rotation);
            return up.y < 0.35f && model_.body.velocity.length() < 1.f;
        }

    protected:
        BuggyDynamics model_;
        Buggy* car_;

        DrivenBuggy(Buggy& car, const BuggyDynamics::Settings& settings): model_(settings), car_(&car) {
            Vector3 ahead(0.f, 0.f, 1.f);
            ahead.applyQuaternion(car.quaternion);
            model_.place(car.position, std::atan2(ahead.x, ahead.z));
        }
    };

}// namespace threepp::vehicle

#endif//THREEPP_DRIVENBUGGY_HPP
