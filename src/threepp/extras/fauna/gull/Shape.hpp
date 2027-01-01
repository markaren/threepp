// The gull's solid parts as distance functions, and the lines that its feathers go by as well.
//
// The sculpture is in millimetres, where the bird has it in flight (Gull.hpp), but for the left leg and the arm of the left wing,
// which lie beside it: no skin then runs from a limb to the trunk, and one picture holds all three.

#ifndef THREEPP_FAUNA_GULL_SHAPE_HPP
#define THREEPP_FAUNA_GULL_SHAPE_HPP

#include "../eagle/Tools.hpp"

#include "threepp/extras/fauna/Gull.hpp"
#include "threepp/extras/geometry/SdfParts.hpp"

#include <array>

namespace threepp::fauna::gull {

    constexpr float kMetre = 1000.f;

    // The arm of the spread left wing at `x` along the span (m): where its front edge is and where its hind one.
    float armFront(float x);
    float armBehind(float x);
    // Its upper or under side above the wing's line, `c` of the way from the front edge to the hind one.
    float armSide(float x, float c, float side);
    // How far down the wing is towards the body, where it goes into the back: its end would stand up beside the neck.
    float armSunk(float x);

    constexpr float kEyeRadius = 5.6f;

    class Shape {
    public:
        explicit Shape(const GullRig& rig);
        Shape(const Shape&) = delete;// its solid asks it
        Shape& operator=(const Shape&) = delete;

        enum class Piece {
            Body,
            Leg,
            Arm
        };
        [[nodiscard]] static Piece pieceAt(const Vector3& p);
        // Where a place on the sculpture is on the bird.
        [[nodiscard]] static Vector3 home(const Vector3& p);

        [[nodiscard]] const sdf::Parts& solid() const { return solid_; }
        [[nodiscard]] const Box3& box() const { return box_; }

        // What the painter asks about the head, x not below zero.
        [[nodiscard]] const Vector3& eye() const { return eye_; } // the middle of the left one
        [[nodiscard]] const Vector3& gaze() const { return gaze_; }// and where it looks, out of the skin round it
        [[nodiscard]] static float billEdge(float y);           // how far forward the feathers of the face come
        [[nodiscard]] static float mouth(float z);              // the height of the line between the mandibles
        [[nodiscard]] float nostril(const Vector3& p) const;    // 1 on its rim, 0 in its middle

        // The left leg, in its place on the bird.
        struct Toe {
            Vector3 from, tip, claw;
        };
        [[nodiscard]] const std::array<Toe, 4>& toes() const { return toes_; }// the inner, middle, outer and hind one
        [[nodiscard]] const Vector3& ankle() const { return ankle_; }
        [[nodiscard]] const Vector3& sole() const { return sole_; }

    private:
        sdf::Parts solid_;
        Box3 box_;
        Vector3 eye_, gaze_, hip_, ankle_, sole_;
        std::array<Toe, 4> toes_;
        float line_;// the height of the wing

        [[nodiscard]] float trunk(const Vector3& p) const;
        [[nodiscard]] float arm(const Vector3& p) const;
        [[nodiscard]] float web(const Vector3& p) const;
    };

}// namespace threepp::fauna::gull

#endif//THREEPP_FAUNA_GULL_SHAPE_HPP
