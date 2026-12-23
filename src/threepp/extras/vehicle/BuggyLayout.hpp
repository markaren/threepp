// Where the buggy's joints are, and where they go when a wheel moves. Points are in the car's frame as it
// stands on level ground, for the left side; the right one has -x.

#ifndef THREEPP_BUGGYLAYOUT_HPP
#define THREEPP_BUGGYLAYOUT_HPP

#include "BodyKit.hpp"

#include "threepp/extras/vehicle/Buggy.hpp"
#include "threepp/math/Quaternion.hpp"

#include <array>

namespace threepp::vehicle::layout {

    // --- in front: two wishbones, the coil-over on the lower one
    struct Front {
        Vector3 hub{0.80f, 0.42f, 1.25f};
        Vector3 lowerJoint{0.712f, 0.288f, 1.25f}, upperJoint{0.692f, 0.566f, 1.235f};
        std::array<Vector3, 2> lowerHinge{Vector3(0.240f, 0.374f, 1.45f), Vector3(0.240f, 0.374f, 1.04f)};
        std::array<Vector3, 2> upperHinge{Vector3(0.305f, 0.635f, 1.42f), Vector3(0.305f, 0.635f, 1.215f)};// before the coil-over
        Vector3 shockTop{0.335f, 0.985f, 1.075f}, shockFoot{0.455f, 0.378f, 1.125f};
        std::array<Vector3, 2> tieRod{Vector3(0.262f, 0.492f, 1.425f), Vector3(0.668f, 0.482f, 1.405f)};
        std::array<Vector3, 2> shaft{Vector3(0.125f, 0.515f, 1.25f), Vector3(0.700f, 0.42f, 1.25f)};
    };

    // --- at the rear: a trailing arm with the coil-over on it, and two rods that keep the wheel upright
    struct Rear {
        Vector3 hub{0.80f, 0.42f, -1.25f};
        Vector3 pivot{0.575f, 0.47f, -0.37f};
        std::array<Vector3, 2> upperRod{Vector3(0.190f, 0.660f, -1.225f), Vector3(0.668f, 0.557f, -1.225f)};
        std::array<Vector3, 2> lowerRod{Vector3(0.175f, 0.352f, -1.305f), Vector3(0.684f, 0.288f, -1.305f)};
        Vector3 shockTop{0.445f, 1.055f, -0.830f}, shockFoot{0.585f, 0.548f, -0.800f};
        std::array<Vector3, 2> shaft{Vector3(0.165f, 0.530f, -1.205f), Vector3(0.700f, 0.42f, -1.25f)};
    };

    inline const Front front;
    inline const Rear rear;

    // Where the housing of the steering's rack ends.
    inline const Vector3 rackEnd{0.116f, front.tieRod[0].y, front.tieRod[0].z};

    // The spare wheel, on the outside of the cage's rear slope: its middle, and its axle to the outside.
    inline const Vector3 spareHub{0.f, 1.488f, -1.259f}, spareAxis{0.f, 0.8094f, -0.5873f};

    // The coil-over, from its eyes.
    constexpr float bodyRadius = 0.036f, rodRadius = 0.0125f, springRadius = 0.053f, springWire = 0.0074f;
    constexpr float springFoot = 0.092f, springHead = 0.085f;// the seats

    // Steering wheel to front wheels.
    constexpr float steeringRatio = 3.35f;

    // The dials and the screen in the dash: the middle of each, y to the driver, z up, x to the left. A needle
    // stands at dialFrom, turned about y from straight up, and goes round by dialSweep.
    constexpr float dialApart = 0.054f, dialRadius = 0.044f;
    constexpr float dialFrom = 2.2f, dialSweep = -4.4f;
    [[nodiscard]] inline Matrix4 instruments() { return build::along({Buggy::cockpit().steeringWheel.x, 1.046f, 0.466f}, {0.f, 0.36f, -1.f}, {0.f, 1.f, 0.f}); }
    [[nodiscard]] inline Matrix4 mapScreen() { return build::along({0.f, 0.982f, 0.492f}, {0.f, 0.30f, -1.f}, {0.f, 1.f, 0.f}); }

    // Where the left side's joints are with its wheel `lift` up. No part changes its length.
    struct FrontAt {
        float lower = 0.f, upper = 0.f;// the arms' angles about z
        Vector3 lowerJoint, upperJoint, shockFoot;
        Quaternion upright;// the knuckle, with its steering
        Vector3 hub;
        std::array<Vector3, 2> tieRod;
    };
    struct RearAt {
        Quaternion arm;// about the pivot; the hub's carrier is one piece with it
        Vector3 hub, shockFoot;
        std::array<Vector3, 2> upperRod, lowerRod;
    };
    [[nodiscard]] FrontAt frontAt(float lift, float steer);
    [[nodiscard]] RearAt rearAt(float lift);

}// namespace threepp::vehicle::layout

#endif//THREEPP_BUGGYLAYOUT_HPP
