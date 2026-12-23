// The way from the ground beside a Buggy into its driver's seat, and what the hands and feet do there: the
// right foot goes in over the sill, the head under the cage, and the left foot follows once the body sits.
// The pose is a function of how far along the way the body is, so getting out is the same thing backwards.
//
// All of it is in the car's frame. CharacterController goes along it, HumanoidAnimator fits the body to it.

#ifndef THREEPP_SEATROUTE_HPP
#define THREEPP_SEATROUTE_HPP

#include "CharacterMath.hpp"

#include "threepp/extras/vehicle/Buggy.hpp"

#include <array>

namespace threepp::character {

    class SeatRoute {

    public:
        // The driver, in metres.
        struct Body {
            float size = 1.f;// lengths, for one here of a person of 1.78 m
            float leg = 0.855f, ankle = 0.092f, hips = 0.945f;
            float ball = 0.132f, heel = 0.059f;// from under the ankle to the ball of the foot, and back to its end
            float hip = 0.094f;                // from the middle to a hip joint
        };

        // Where a foot stood before it left the ground, or will stand.
        struct Stand {
            Vector3 base;// on the sole, under the ankle
            Vector3 normal{0.f, 1.f, 0.f};
            float yaw = 0.f;
        };

        // The place beside the car it gets in from, or out to.
        struct Ground {
            Vector3 place;// between the feet
            float yaw = 0.f;
            Vector3 up{0.f, 1.f, 0.f};// the scene's
        };

        struct Controls {
            float steeringWheel = 0.f;       // radians, to the left
            float throttle = 0.f, brake = 0.f;// 0 to 1
            float over = 0.f;                // 0 the right foot is at the throttle, 1 at the brake
        };

        struct Foot {
            Vector3 ankle;
            Quat turn;
            float bend = 0.f;// of the toes, up from the foot
            bool holds = true;
            Vector3 knee;// which way it points
        };

        struct Hand {
            Vector3 bar;// the middle of what it holds, in the middle of the hand
            Vector3 fingers, palm, elbow;
            float radius = 0.f;
            float close = 0.f;            // 0 open, 1 closed round it
            float come = 0.f, turned = 0.f;// 0 wherever the arm has it, 1 there: the arm, and the hand after it
            bool holds = false;
        };

        struct Pose {
            Vector3 hips;// between the hip joints
            Quat pelvis, chest, head;
            std::array<Foot, 2> foot;// left, right
            std::array<Hand, 2> hand;
        };

        // For a body `size` times the usual one.
        explicit SeatRoute(const vehicle::Buggy::Cockpit& cockpit, float size = 1.f): c_(cockpit), size_(size) {}

        // Seconds from the ground to the seat.
        [[nodiscard]] static constexpr float length() { return 2.75f; }

        // Where it starts on level ground.
        [[nodiscard]] Ground start() const;

        // How far the body belongs to the car: 0 it stands on the ground, 1 it moves with the seat.
        [[nodiscard]] static float aboard(float along) { return smooth(0.35f, 1.9f, along); }

        // Where a body of the usual shape has its place on the ground, or would have it: under the hips by
        // the length of its legs; and the way it faces and stands.
        [[nodiscard]] Vector3 place(float along, const Ground& ground) const;
        [[nodiscard]] Quat facing(float along, const Ground& ground) const;

        [[nodiscard]] Pose at(float along, const Body& body, const Ground& ground, const std::array<Stand, 2>& stands,
                              const Controls& controls) const;

    private:
        vehicle::Buggy::Cockpit c_;
        float size_;

        [[nodiscard]] Vector3 hips(float along, const Body& body, const Ground& ground) const;
        [[nodiscard]] Quat pelvis(float along, const Ground& ground) const;
        [[nodiscard]] Foot leftFoot(float along, const Body& body, const Ground& ground, const Stand& stand) const;
        [[nodiscard]] Foot rightFoot(float along, const Body& body, const Ground& ground, const Stand& stand, const Controls& controls) const;
        // With the ball of the foot on a face tilted by `pitch`, and the heel on the floor if it gets there.
        [[nodiscard]] Foot onFace(const Vector3& face, float pitch, const Body& body) const;
        // On the steering wheel's rim, turned with it.
        [[nodiscard]] Hand onRim(bool left, float angle) const;
        [[nodiscard]] Hand onPost() const;
    };

}// namespace threepp::character

#endif//THREEPP_SEATROUTE_HPP
