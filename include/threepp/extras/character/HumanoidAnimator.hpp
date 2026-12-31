// Walks, runs and stands a humanoid model from nothing but where it is going.
//
//     auto animator = HumanoidAnimator::create(*model);
//     animator->setGround(probe);                      // optional: flat ground without it
//     ...
//     model->position.copy(position); model->rotation.y = yaw;
//     animator->update(dt, {position, yaw, velocity, grounded});
//
// There are no walk or run clips. A foot on the ground stays where it was put down, in world space,
// until its next step; the next foothold is planned from the velocity and looked up on the real
// ground, so steps land on stair treads and slopes; and the pelvis, spine and arms are solved around
// the two feet. Every speed and direction, starting, stopping and turning on the spot come from that.
//
// Any skeleton HumanoidRig recognises will do. Lengths follow the model's own legs.

#ifndef THREEPP_HUMANOIDANIMATOR_HPP
#define THREEPP_HUMANOIDANIMATOR_HPP

#include "threepp/extras/character/HumanoidGesture.hpp"
#include "threepp/extras/character/HumanoidRig.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Vector3.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace threepp {

    namespace character {
        class LadderRoute;
        class ObstacleRoute;
        class SeatRoute;
    }

    class HumanoidAnimator {

    public:
        // What the body does this frame, in world space. Place the model there before update().
        struct Motion {
            Vector3 position;// on the ground, between the feet
            float yaw = 0.f; // 0 faces +Z, positive turns left
            Vector3 velocity;
            bool grounded = true;
            float crouch = 0.f;// 0 upright, 1 a deep crouch

            // Where the body will be, soonest first, if what drives it stays as it is. A step lasts
            // a third of a second, so in a turn, a stop or a change of direction a foot is put down
            // right only when the path ahead is known. Without it the velocity is taken to last.
            struct Ahead {
                float time = 0.f;// seconds from now
                Vector3 position;
                float yaw = 0.f;
                Vector3 wall{};// where something is in the way: level, straight out from it
            };
            std::vector<Ahead> ahead;

            // On a ladder, from CharacterController::motion(): the way up it, and how far along it the
            // body is. The hands and feet are where that says.
            std::shared_ptr<const character::LadderRoute> ladder;
            float climbed = 0.f;

            // At the wheel of a car, or on the way there from the ground beside it, from
            // CharacterController::motion(). The hands and feet are on what the car has for them.
            struct Ride {
                std::shared_ptr<const character::SeatRoute> way;
                float along = 0.f;// 0 it stands beside the car, and at the end of the way it drives
                Vector3 beside;   // where it stood or will stand, in the car's frame
                float besideYaw = 0.f;

                // the car, in the scene
                Vector3 position;
                Quaternion rotation;
                float steeringWheel = 0.f, steer = 0.f;// radians to the left: that, and the front wheels
                float throttle = 0.f, brake = 0.f;     // 0 to 1
                bool reverse = false;
                Vector3 acceleration;// what the driver feels, m/s2 in the car's axes and without gravity
            };
            std::optional<Ride> ride;

            // 0 on its feet, 1 on hands and knees; between them it is on the way down or up. The position is
            // then under the middle of the trunk.
            float crawl = 0.f;
            // From hands and knees to flat on the ground, 0 to 1; `crawl` stays 1 then. And how far it has rolled
            // over to its left, radians: 0 on its front, pi on its back.
            float lie = 0.f;
            float rolled = 0.f;

            // Over a fence, up a wall or over a shoulder, from CharacterController::motion(): the way, and for how long it has
            // been on it.
            std::shared_ptr<const character::ObstacleRoute> over;
            float passed = 0.f;
        };

        struct Ground {
            Vector3 point;
            Vector3 normal{0.f, 1.f, 0.f};
        };

        // The surface straight below `from`, at most `distance` down. Return nothing over a drop.
        using GroundProbe = std::function<std::optional<Ground>(const Vector3& from, float distance)>;

        struct Foot {
            Vector3 position;// on the sole, under the ankle
            bool planted = true;
            float pitch = 0.f;// toes up, radians
        };

        // Null when the model is not a humanoid; `problem` then says why.
        static std::unique_ptr<HumanoidAnimator> create(Object3D& model, std::string* problem = nullptr);

        ~HumanoidAnimator();

        void setGround(GroundProbe probe);
        // What the probe finds, or nothing without one.
        [[nodiscard]] std::optional<Ground> ground(const Vector3& from, float distance) const;

        // The head, and a little of the chest, turn to a point in world space.
        void lookAt(const std::optional<Vector3>& target);

        // Blends a gesture over whatever the body does, in place of the one before it.
        void play(HumanoidGesture gesture);
        // Ends it.
        void stop();
        // Its name; empty once it ends or is let go.
        [[nodiscard]] const std::string& playing() const;

        // Called when a foot comes down; `strength` is 0 to 1.
        void onFootstep(std::function<void(bool left, const Vector3& position, float strength)> callback);

        void update(float dt, const Motion& motion);

        // Stand still here, both feet down, forgetting every motion before.
        void reset(const Motion& motion);

        [[nodiscard]] const HumanoidRig& rig() const;
        [[nodiscard]] Foot foot(bool left) const;

        // 0 to 1 over one left and one right step; 0 is the left foot coming down.
        [[nodiscard]] float phase() const;

    private:
        HumanoidAnimator();
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp

#endif//THREEPP_HUMANOIDANIMATOR_HPP
