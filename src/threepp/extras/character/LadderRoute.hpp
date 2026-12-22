// The way up a ladder for a body with two hands and two feet: from standing on the floor in front of it,
// rung by rung, to standing on the landing. Which limb holds what is planned once; the pose is a
// function of how far along the way the body is. So a hand or a foot that holds on cannot slip, coming
// down is the same thing backwards, and at every whole number all of them hold on: it can stop there.
//
// CharacterController drives along it, HumanoidAnimator fits the body to it.

#ifndef THREEPP_LADDERROUTE_HPP
#define THREEPP_LADDERROUTE_HPP

#include "CharacterMath.hpp"

#include "threepp/extras/character/CharacterController.hpp"

#include <vector>

namespace threepp::character {

    class LadderRoute {

    public:
        using Climbable = CharacterController::Climbable;

        // The one who climbs, in metres.
        struct Body {
            float size = 1.f;// lengths, for one here of a person of 1.78 m
            float leg = 0.855f, ankle = 0.092f, hips = 0.945f;
            float contact = 0.105f;// from under the ankle forward to where the sole is on a rung
        };

        // Where a foot stood before it left the ground, or will stand.
        struct Stand {
            Vector3 base;// on the sole, under the ankle
            float yaw = 0.f;
        };

        struct Foot {
            Vector3 contact;// on the sole
            float yaw = 0.f, pitch = 0.f;// radians; toes up, about the contact
            bool holds = true;
            bool flat = false;// on the ground or over it, not on a rung
        };

        struct Hand {
            Vector3 bar;// the middle of what it holds, in the middle of the hand
            float radius = 0.f;
            float upright = 0.f;// 0 a rung, 1 a handrail's post
            float close = 0.f;  // 0 open, 1 closed round it
            float come = 0.f, turned = 0.f;// 0 hanging, 1 at the bar: the arm, and the hand after it
            bool holds = false;
        };

        // In the scene; angles from the ladder's own heading, about X (forward), Y (left) and Z (leaning right).
        struct Pose {
            Vector3 hips;// between the hip joints
            Vector3 pelvis, chest;
            std::array<Foot, 2> foot;// left, right
            std::array<Hand, 2> hand;
        };

        // For a body `size` times the usual one.
        LadderRoute(const Climbable& ladder, float size);

        // No way up: too short, or nothing to hold on to.
        [[nodiscard]] bool empty() const { return states_.size() < 3; }

        [[nodiscard]] float length() const { return static_cast<float>(states_.size() - 1); }
        // Whether it ends standing on a landing. Otherwise it ends on the ladder.
        [[nodiscard]] bool leadsUp() const { return ladder_.landing.has_value(); }
        // How long this part of it takes, for one rung.
        [[nodiscard]] float effort(float along) const;

        [[nodiscard]] const Climbable& ladder() const { return ladder_; }
        // Of its last rung's top, which is the landing's.
        [[nodiscard]] float height() const { return level(ladder_.rungs); }

        // Where a body of the usual shape has its place on the ground, or would have it: under the hips by
        // the length of its legs.
        [[nodiscard]] Vector3 place(float along) const;

        // Back from a place on the way to as far from the rungs as one hangs, clear of the landing.
        [[nodiscard]] Vector3 clear(const Vector3& place) const;

        // `low` and `high` are where the feet stand at the ends, if that is known.
        [[nodiscard]] Pose at(float along, const Body& body, const std::array<Stand, 2>* low = nullptr,
                              const std::array<Stand, 2>* high = nullptr) const;

        // How far the rungs are in front of the foot of the ladder at a height over it.
        [[nodiscard]] float plane(float y) const { return y * std::tan(ladder_.lean); }

        // To its left, up and forward from the foot of the ladder, and back.
        [[nodiscard]] Vector3 toScene(const Vector3& p) const { return ladder_.foot + turn_ * p; }
        [[nodiscard]] Vector3 fromScene(const Vector3& p) const { return turn_.inverse() * (p - ladder_.foot); }

    private:
        // What a foot stands on: a rung, counted from 1, the floor (0) or the landing (one past the last).
        // What a hand holds: a rung, a post at `height`, or nothing (0).
        struct Hold {
            int rung = 0;
            float height = 0.f;
            bool operator==(const Hold&) const = default;
        };
        // A limb changes its hold within a part of the way to the next state.
        struct Window {
            float from = 0.f, to = 1.f;
        };
        struct State {
            std::array<Hold, 2> foot, hand;
            float ground = 0.f; // the hips' height is over this
            float upright = 0.f;// 0 as low as on a ladder, 1 standing
            float forward = 0.f;// of the hips, from the foot of the ladder
            float on = 1.f;     // 0 standing, 1 on the ladder
            float flow = 0.4f;  // how fast it passes through here, 1 is as fast as on average
            // on the way to the next one
            std::array<Window, 2> feet, hands;
            float effort = 1.f;
        };

        Climbable ladder_;
        Quat turn_;
        float size_;
        std::vector<State> states_;

        [[nodiscard]] int landing() const { return ladder_.rungs + 1; }
        [[nodiscard]] Vector3 rung(int k) const;// its middle
        [[nodiscard]] float level(int k) const; // the top of it, the floor or the landing
        [[nodiscard]] Vector3 hips(float along, const Body& body) const;
        [[nodiscard]] Stand stand(bool left, bool high) const;
        [[nodiscard]] Foot foot(int i, float along, const Body& body, const Vector3& hips, const std::array<Stand, 2>* low,
                                const std::array<Stand, 2>* high) const;
        [[nodiscard]] Hand hand(int i, float along) const;
        void split(float along, int& state, float& t) const;
    };

}// namespace threepp::character

#endif//THREEPP_LADDERROUTE_HPP
