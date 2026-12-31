// Where a planned movement has the body: over an obstacle, on hands and knees. HumanoidAnimator fits the
// skeleton to it.

#ifndef THREEPP_HELDPOSE_HPP
#define THREEPP_HELDPOSE_HPP

#include "CharacterMath.hpp"

#include <array>

namespace threepp::character {

    struct HeldPose {

        struct Foot {
            Vector3 ankle;   // in the scene
            Quat turn;       // in the scene
            float bend = 0.f;// of the toes, up; radians
            Vector3 knee;    // the way it points, from the heading
            Vector3 base;    // in the scene, on the sole
            float pitch = 0.f, yaw = 0.f;
            bool holds = false;
        };

        struct Hand {
            Vector3 wrist;                 // in the scene
            Vector3 fingers, palm;         // from the heading, the left one's way round
            Vector3 elbow;                 // from the chest, the same
            float come = 0.f, turned = 0.f;// 0 as it hangs, 1 as it is here: the arm, and the hand after it
            float raise = 0.f, reach = 0.f;// see HumanoidGesture::Hand
            float curl = 0.2f;
            bool holds = false;
        };

        // Angles from the heading, about X (forward), Y (left) and Z (leaning right); radians.
        Vector3 hips;// between the hip joints, in the scene
        Vector3 pelvis, chest, head;
        Quat tilt;       // of all three together, after that
        float look = 1.f;// how much of its looking about the head is free for
        std::array<Foot, 2> foot;// left, right
        std::array<Hand, 2> hand;
    };

    // Of the one who takes it, in metres.
    struct HeldBody {
        float size = 1.f;// lengths, for one here of a person of 1.78 m
        float hips = 0.945f, thigh = 0.430f, calf = 0.424f, ankle = 0.092f, ball = 0.132f;
        float halfWidth = 0.094f;// from the middle to a hip joint
        float arm = 0.534f;      // shoulder to wrist
        float shoulder = 0.181f; // from the middle to a shoulder
        float trunk = 0.475f;    // hips to shoulders
    };

    // Where a shoulder is, from the hips, for a trunk turned like that.
    inline Vector3 shoulderAt(const HeldBody& b, bool left, const Quat& pelvis, const Quat& chest) {
        const float s = b.trunk / 0.475f;
        return (pelvis * Vector3(0.f, 0.110f, 0.f) + slerp(pelvis, chest, 0.30f) * Vector3(0.f, 0.085f, 0.f) + slerp(pelvis, chest, 0.65f) * Vector3(0.f, 0.100f, -0.006f)) * s +
               chest * Vector3(left ? b.shoulder : -b.shoulder, 0.180f * s, -0.006f * s);
    }

    // A hand that presses on something with its knuckles at a place: it lies flat for as long as the wrist allows,
    // and then its heel comes up. `ahead` is the way of the fingers and `down` that of the palm when it lies flat;
    // everything in one frame, and the way round it is. Gives back where the wrist is.
    struct Pressed {
        Vector3 wrist, fingers, palm;
        float heel = 0.f;// radians
    };
    inline Pressed pressed(const HeldBody& b, const Vector3& knuckles, const Vector3& ahead, const Vector3& down, const Vector3& shoulder, const Vector3& elbow,
                           float thick = 0.036f, float most = 62.f * kDeg) {
        const float s = b.trunk / 0.475f, l1 = 0.528f * b.arm, l2 = 0.472f * b.arm;
        Pressed out;
        for (int n = 0; n < 8; ++n) {
            const float c = std::cos(out.heel), d = std::sin(out.heel);
            out.fingers = ahead * c + down * d;
            out.palm = down * c - ahead * d;
            out.wrist = knuckles - out.fingers * (0.088f * s) - out.palm * (thick * s);
            const Vector3 to = out.wrist - shoulder;
            const float l = std::clamp(to.length(), 0.3f * b.arm, 0.999f * b.arm);
            const Vector3 a = normalized(to, down), fold = orthogonal(elbow, a);
            const float k = std::clamp((l1 * l1 + l * l - l2 * l2) / (2.f * l1 * l), -1.f, 1.f);
            const Vector3 fore = normalized(out.wrist - (shoulder + (a * k + fold * std::sqrt(1.f - k * k)) * l1));
            const float back = std::atan2(fore.dot(down), fore.dot(ahead));// with the hand flat
            out.heel = mix(out.heel, std::clamp(back - most, 0.f, 80.f * kDeg), 0.7f);
        }
        return out;
    }

    // A hand that does nothing: on from the forearm, its palm to the inside of the elbow. For a wrist at a place from
    // the shoulder and the way the elbow goes, the left one's way round.
    inline Quat eased(const HeldBody& b, const Vector3& wrist, const Vector3& elbow) {
        const float l1 = 0.528f * b.arm, l2 = 0.472f * b.arm, l = std::clamp(wrist.length(), 0.3f * b.arm, 0.999f * b.arm);
        const Vector3 a = normalized(wrist, {0.f, -1.f, 0.f}), fold = orthogonal(elbow, a);
        const float k = std::clamp((l1 * l1 + l * l - l2 * l2) / (2.f * l1 * l), -1.f, 1.f);
        const Vector3 upper = a * k + fold * std::sqrt(1.f - k * k), fore = normalized(a * l - upper * l1);
        return Quat::aim(fore, cross(a, fold) * -1.f);
    }

    // Where a foot stands.
    struct HeldStand {
        Vector3 base;// on the sole, under the ankle
        float yaw = 0.f;
        bool planted = true;
        float pitch = 0.f;// toes up; on its ball if negative; radians
    };

}// namespace threepp::character

#endif//THREEPP_HELDPOSE_HPP
