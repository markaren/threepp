// Steering to a place and a heading, to stop there: what comes before a climb and before getting into a car.

#ifndef THREEPP_WALKTO_HPP
#define THREEPP_WALKTO_HPP

#include "CharacterMath.hpp"

#include "threepp/extras/character/CharacterController.hpp"

namespace threepp::character {

    // One step of it, instead of CharacterController::steer().
    inline void walkTo(CharacterController::Body& b, const Vector3& position, const Vector3& place, float yaw,
                       const CharacterController::Settings& settings, float dt) {

        const Vector3 to(place.x - position.x, 0.f, place.z - position.z);
        const float far = to.length();
        const Vector3 target = to * (std::min(settings.walkSpeed, 7.f * far) / std::max(far, 1e-5f));
        Vector3 change(target.x - b.velocity.x, 0.f, target.z - b.velocity.z);
        change = change * approach(16.f, dt);
        const float most = settings.braking * dt;
        if (change.length() > most) change = change * (most / change.length());
        b.velocity.x += change.x;
        b.velocity.z += change.z;
        const float left = wrapPi(yaw - b.yaw), fastest = 0.6f * settings.turnSpeed;
        b.turning += (std::clamp(left * 9.f, -fastest, fastest) - b.turning) * approach(22.f, dt);
        b.yaw = wrapPi(b.yaw + (std::abs(b.turning * dt) > std::abs(left) ? left : b.turning * dt));
    }

}// namespace threepp::character

#endif//THREEPP_WALKTO_HPP
