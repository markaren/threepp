// The shapes of the reach truck's parts, all in the truck's frame with the mast back and the forks down.

#ifndef THREEPP_REACHTRUCKPARTS_HPP
#define THREEPP_REACHTRUCKPARTS_HPP

#include "BodyKit.hpp"

#include "threepp/extras/vehicle/ReachTruck.hpp"

#include <algorithm>
#include <vector>

namespace threepp::vehicle::truck {

    using T = ReachTruck;
    using build::unit;

    // --- where things are

    inline constexpr float kHalf = 0.5f * T::width;
    inline constexpr float kFloor = 0.50f;                            // under the driver's feet
    inline constexpr float kWall = 1.12f;                             // the upper edge of the body behind the driver
    inline constexpr float kBodyFront = -0.90f, kCabFront = -1.20f;   // the battery stands between the two
    inline constexpr float kRoof = 2.17f;
    inline constexpr float kCasterAside = 0.40f;                      // the little wheel beside the drive wheel
    inline constexpr float kCasterRadius = 0.075f;

    // The mast: three pairs of channels one inside the other.
    inline constexpr float kMastFoot = 0.09f;
    inline constexpr float kMastBack = -0.80f, kMastFront = -0.62f;
    inline constexpr float kOuterX = 0.405f, kMiddleX = 0.343f, kInnerX = 0.281f;// middles of their webs
    inline constexpr float kCarriageHeight = 0.46f;
    inline constexpr float kTiltY = T::tiltAxleY, kTiltZ = T::tiltAxleZ;

    // The lift that a mast of three stages gives: the carriage goes up inside the innermost one first, then
    // the inner two go up together.
    struct Mast {
        float lift = 0.f;
        float length = 0.f;// of a stage
        float free = 0.f;  // lift before the mast grows

        explicit Mast(float lift): lift(std::clamp(lift, 4.f, 12.5f)) {
            length = (this->lift + kHead + 2.f * kOverlap) / 3.f;
            free = length - kHead;
        }

        static constexpr float kHead = 0.72f;// what of the innermost stage the carriage cannot use
        static constexpr float kOverlap = 0.56f;

        [[nodiscard]] float top() const { return kMastFoot + length; }
        [[nodiscard]] ReachTruck::Stages at(float up) const {
            const float c = std::min(up, free), rest = std::max(up - free, 0.f);
            return {c, 0.5f * rest, rest};
        }
    };

    // --- the pieces

    struct Look {
        bool driverless = true;
    };

    build::Part body(const Look& look);// chassis, legs, cab and roof
    build::Part loadWheel();           // about its hub, the outside to +x
    build::Part driveWheel();          // about its hub
    build::Part driveUnit();           // what turns with it, about the point on the floor under it
    build::Part caster();              // about the point on the floor under it
    build::Part steeringWheel();       // the hub at the origin, y up along its axle

    build::Part outerStage(const Mast& mast);// with the reach carriage and the lift cylinders
    build::Part middleStage(const Mast& mast);
    build::Part innerStage(const Mast& mast);
    build::Part freeLiftRod(const Mast& mast);// with the wheels its chains run over
    build::Part carriage();
    build::Part shifter();
    build::Part forks();

    // A chain down along -y from the origin.
    build::Part chain(float length);

    // Where the chains run, x and z of their middles, and the heights that they hang between.
    struct Run {
        Vector3 top;
        float length = 0.f;
    };
    inline constexpr int kRuns = 8;
    std::vector<Run> chains(const Mast& mast, float lift);

    // Where the signs are.
    struct Sign {
        Vector3 middle, across, up;
        float height = 0.f;
    };
    std::vector<Sign> numberSigns();
    std::vector<Sign> capacitySigns();

    inline const Vector3 kSteeringHub{0.13f, 1.205f, -1.475f};
    inline const Vector3 kSteeringAxle{0.27f, 0.93f, 0.25f};
    // The middle of the driver's screen, and the way it faces.
    inline const Vector3 kScreen{0.318f, 1.318f, -1.042f};
    inline const Vector3 kScreenFace = unit(Vector3(-0.62f, 0.16f, -0.62f));

}// namespace threepp::vehicle::truck

#endif//THREEPP_REACHTRUCKPARTS_HPP
