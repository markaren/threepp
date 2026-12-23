// A 4x4 for rough ground: two seats in a roll cage, long-travel suspension, an engine behind the seats.
// Every part of it is computed; it needs no files.
//
//     auto buggy = vehicle::Buggy::create();
//     scene->add(buggy);
//
// It stands with the ground under its middle at its origin, faces +z and has its driver's seat on the left,
// +x. Its wheels hang on wishbones in front and trailing arms at the rear, and pose() moves all of that:
// arms, coil-overs, drive shafts, tie rods and the steering wheel follow from where the wheels are.
//
// BuggyDrive.hpp drives it without a physics engine and BuggyPhysics.hpp in a PhysxWorld. The android gets
// in and drives once its controller knows of the car: see CharacterController::addVehicle().

#ifndef THREEPP_BUGGY_HPP
#define THREEPP_BUGGY_HPP

#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"

#include <array>
#include <memory>
#include <vector>

namespace threepp {

    class Material;

}// namespace threepp

namespace threepp::vehicle {

    class Buggy: public Group {

    public:
        struct Params {
            Color paint{0xc44a08};
            Color frame{0x1b1c1e};  // the tubes of the cage and the suspension
            Color accent{0xd6a552}; // springs' caps, reservoirs and the rings of the wheels: anodised
            Color springs{0xe0a020};
            bool roof = true;       // with a bar of lamps on its front edge
            bool spareWheel = true; // on the back, over the engine
            bool flag = true;       // on a whip

            bool operator==(const Params&) const = default;
        };

        // Metres. The tyres are soft: on level ground the car's weight presses the tread in, by lugs' height and a
        // little more, and the wheels' centres are hubHeight up.
        static constexpr float wheelbase = 2.5f, track = 1.6f;
        static constexpr float wheelRadius = 0.42f, wheelWidth = 0.3f, hubHeight = 0.39f;
        // How far a wheel comes up from there, and drops.
        static constexpr float bump = 0.25f, droop = 0.15f;
        static constexpr float maxSteer = 0.56f;// radians, of the front wheels
        static constexpr float mass = 1100.f;   // kg, with its driver
        static constexpr float clearance = 0.36f;
        static constexpr float pedalSwing = 0.17f;// radians a pedal turns when it is pushed down

        enum Corner : int { FrontLeft,
                            FrontRight,
                            RearLeft,
                            RearRight };

        struct Pose {
            struct Wheel {
                float lift = 0.f; // up from where it is on level ground
                float steer = 0.f;// radians, to the left
                float spin = 0.f; // radians, rolling forwards
            };
            std::array<Wheel, 4> wheels;
            float throttle = 0.f, brake = 0.f;// 0 to 1: the pedals, and the brake lamps
            bool reverse = false;             // the lamps for it
            float speed = 0.f, revs = 0.f;    // for the dials: m/s, and 0 to 1 of what the engine turns at most
        };

        static std::shared_ptr<Buggy> create();
        static std::shared_ptr<Buggy> create(const Params& params);

        [[nodiscard]] const Params& params() const { return params_; }

        void pose(const Pose& pose);
        [[nodiscard]] const Pose& pose() const { return pose_; }

        // Where a wheel's centre is, in the car's frame.
        [[nodiscard]] Vector3 hub(Corner corner) const;
        // How far the steering wheel is turned, radians to the left.
        [[nodiscard]] float steeringWheelAngle() const;

        // The lamps in the nose and on the roof, with their beams.
        void setHeadlights(bool on);
        [[nodiscard]] bool headlights() const { return headlights_; }

        // GLRenderer lights the ground under a car as it does the ground beside it, and the car seems to float. Give
        // it what the ground is made of, after any terrain::addGrain(), and it is darker there by as much of the sky
        // as the car hides. VulkanRenderer traces that and takes no notice.
        void shade(const std::shared_ptr<Material>& ground);
        void updateMatrixWorld(bool force = false) override;

        // Points of the driver's place, in the car's frame.
        struct Cockpit {
            Vector3 hips{0.36f, 0.755f, -0.16f};// half way between the joints
            float recline = 0.24f;              // radians, of the back
            Vector3 steeringWheel{0.36f, 1.1135f, 0.207f};
            Vector3 column{0.f, 0.4226f, -0.9063f};// from the steering wheel to the driver
            float steeringWheelRadius = 0.172f, rim = 0.0145f, grip = 0.0157f;// the grips are at nine and three
            // The faces of the pedals under the ball of a foot, let go; and the rest of the left foot.
            Vector3 throttle{0.265f, 0.545f, 0.60f}, brake{0.375f, 0.555f, 0.60f}, footrest{0.50f, 0.525f, 0.60f};
            float pedalPitch = 0.92f;                  // radians, toes up
            Vector3 pedalAxle{0.f, 0.185f, 0.122f};    // what a pedal hangs on, from the middle of its face
            float floor = 0.415f;
            // The opening on the left: its sill, and the post in front of it to hold on to.
            float sill = 0.555f, sillSide = 0.76f, sillFront = 0.52f, sillRear = -0.27f;
            Vector3 post{0.637f, 1.22f, 0.606f};
            Vector3 postAxis{-0.1027f, 0.7984f, -0.5932f};
            float postRadius = 0.022f;
            float header = 1.74f;// the lowest of the cage over the opening
        };
        [[nodiscard]] static Cockpit cockpit() { return {}; }

        // Boxes that stand in for the body, without the wheels, in the car's frame.
        [[nodiscard]] static std::vector<industrial::ColliderBox> colliders();

        ~Buggy() override;

    protected:
        explicit Buggy(const Params& params);

    private:
        struct Impl;
        Params params_;
        Pose pose_;
        bool headlights_ = false;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::vehicle

#endif//THREEPP_BUGGY_HPP
