// Something a HumanoidAnimator does besides walking: a wave, a clap, sitting down, a dance.
//
//     animator->play(HumanoidGesture::wave());
//     animator->play(*HumanoidGesture::named("sit"));
//     ...
//     animator->stop();
//
// A gesture is a function of time that says where the hands are and how the trunk, the head, the hips and
// the feet differ from what the body is doing anyway. The limbs are solved to fit, so a gesture works on
// any skeleton, and the ones that leave the hips alone go on while the body walks and runs.
//
// Write your own by filling in `pose`.

#ifndef THREEPP_HUMANOIDGESTURE_HPP
#define THREEPP_HUMANOIDGESTURE_HPP

#include "threepp/math/Vector3.hpp"

#include <array>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace threepp {

    struct HumanoidGesture {

        // Lengths below are those of a person of 1.78 m and follow the model's size; angles are degrees.
        // Places and directions of a hand and a foot are given as for the left one, +X away from the
        // body, +Y up, +Z forward, and mirrored for the right.

        struct Hand {

            // What the hand keeps its place to.
            enum class To {
                Shoulder,
                Chest,// the point between the shoulders
                Head, // the top of the neck
                Hips, // the point between the hip joints
                Thigh,// the hip joint; -Y runs down the leg, +Z is the front of it
                World // `at` is a point in the scene; out of reach, the arm is held out to it
            };

            To to = To::Shoulder;
            Vector3 at;                       // the wrist
            Vector3 fingers{0.f, -1.f, 0.f};  // the way they point
            Vector3 palm{-1.f, 0.f, 0.f};     // the way it faces
            Vector3 elbow{0.3f, -1.f, -0.4f}; // the way the elbow points
            float raise = 0.f, reach = 0.f;   // the shoulder: up, forward
            // Thumb to little finger: 0 straight, 1 closed.
            std::array<float, 5> curl{0.2f, 0.2f, 0.22f, 0.25f, 0.3f};

            // An arm given by the directions of its two halves.
            static Hand arm(const Vector3& upper, const Vector3& fore);

            // A fist; the index finger or the thumb may stay out.
            Hand& fist(bool index = false, bool thumb = false);
        };

        struct Foot {
            Vector3 at;      // the sole under the ankle, from the body's place on the ground
            float out = 8.f; // turned outwards
            float pitch = 0.f;// toes up
        };

        struct Pose {
            std::optional<Hand> left, right;
            // Added to what the trunk and the head do: forward, turned left, leaning left.
            Vector3 chest, head, pelvis;
            Vector3 hips;// moved left, up, forward
            std::optional<Foot> leftFoot, rightFoot;
        };

        // What a pose may depend on.
        struct Moment {
            float time = 0.f;  // seconds since it began
            float weight = 1.f;// 0 to 1 while it blends in and out
            // The body in the scene.
            Vector3 position;
            float yaw = 0.f;
            float size = 1.f;// lengths in the scene for one here

            // How high over the feet the scene is below a point the body sees, if it has any ground there.
            std::function<std::optional<float>(const Vector3& seen)> ground;

            // A point of the scene as the body sees it: left, up, forward, in lengths used here.
            [[nodiscard]] Vector3 seen(const Vector3& world) const;
            // And back.
            [[nodiscard]] Vector3 scene(const Vector3& seen) const;
        };

        std::string name;
        std::function<Pose(const Moment&)> pose;
        float in = 0.35f, out = 0.4f;// seconds to blend
        float length = 0.f;          // seconds from beginning to end; 0: until stop()
        // It needs the hips or the feet: it ends when the body moves off.
        bool standing = false;

        // --- once, then over
        static HumanoidGesture wave();
        static HumanoidGesture beckon();
        static HumanoidGesture thumbsUp();
        static HumanoidGesture salute();
        static HumanoidGesture clap();
        static HumanoidGesture cheer();
        static HumanoidGesture shrug();
        static HumanoidGesture nod();
        static HumanoidGesture shakeHead();
        static HumanoidGesture bow();
        static HumanoidGesture stretch();
        // Straight ahead, or at a point in the scene.
        static HumanoidGesture point(const std::optional<Vector3>& target = std::nullopt);
        // From the ground in front of the feet. The hand is down half way through.
        static HumanoidGesture pickUp();

        // --- until stopped
        static HumanoidGesture think();
        static HumanoidGesture crossArms();
        static HumanoidGesture handsOnHips();
        static HumanoidGesture talk();
        static HumanoidGesture dance();
        static HumanoidGesture kneel();
        // On a seat of this height behind the feet. Without one, on what the animator's ground has there
        // between 0.25 and 0.65 m, or else as on a chair.
        static HumanoidGesture sit(const std::optional<float>& seat = std::nullopt);

        // All of the above by name ("wave", "thumbs up", "sit", ...), each as it is without arguments.
        static const std::vector<std::string>& names();
        static std::optional<HumanoidGesture> named(const std::string& name);
    };

}// namespace threepp

#endif//THREEPP_HUMANOIDGESTURE_HPP
