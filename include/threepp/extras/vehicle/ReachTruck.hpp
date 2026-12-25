// A reach truck: the one that works between the racks of a warehouse, for 1.6 t. Its driver sits sideways,
// and its mast rolls forward between the two legs that carry the load. Every part of it is computed; it
// needs no files.
//
//     auto truck = vehicle::ReachTruck::create();
//     scene->add(truck);
//     truck->pose({.reach = 0.5f, .lift = 2.f});
//
// Its origin is on the floor in the middle between the wheels of the legs. The forks point to +z, and its way
// in is on the left, +x. The drive wheel is behind, a little to the right.
//
// ReachTruckPhysics.hpp drives it in a PhysxWorld, where it lifts what its forks are under, and
// ReachTruckPilot.hpp fetches a Warehouse's pallets with it.
//
// Where the measures come from: 1.6 t, 2.44 m over the forks, 11 km/h and a lift of up to 10.7 m are those
// Jungheinrich gives for the ETV 216i, and an aisle of 2.9 m is what Toyota gives for the RRE160. The legs
// stand as wide apart as lets a pallet of 800 mm between them, and the mast reaches as far as takes the
// forks' heels to the front of a pallet that the legs do not go under. The rest is chosen to fit.

#ifndef THREEPP_REACHTRUCK_HPP
#define THREEPP_REACHTRUCK_HPP

#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace threepp::vehicle {

    class ReachTruck: public Group {

    public:
        struct Params {
            Color paint{0xe8a400};
            Color frame{0x35393e};    // the legs, the lower body and the roof over the driver
            float lift = 7.5f;        // metres the forks go up, 4 to 12.5; the mast is as tall as that takes
            std::string number = "07";// on its sides and its back, none if empty
            bool driverless = true;   // the scanners, the lamps and the emergency stops of one that drives itself

            bool operator==(const Params&) const = default;
        };

        // Metres.
        static constexpr float width = 1.27f;
        static constexpr float wheelbase = 1.44f;  // from the load wheels back to the drive wheel
        static constexpr float driveAside = -0.21f;// the drive wheel's place along x
        static constexpr float rear = 1.717f;      // from the origin back to the end of it
        static constexpr float front = 0.19f;      // and forward to the ends of its legs
        static constexpr float loadWheelRadius = 0.1425f, driveWheelRadius = 0.1715f;
        static constexpr float reach = 0.66f;// how far the mast goes forward
        static constexpr float forkFace = -0.43f;// z of the forks' heels, with the mast back
        static constexpr float forkLength = 1.15f, forkWidth = 0.12f, forkThickness = 0.04f;
        static constexpr float forkApart = 0.38f;// from middle to middle
        static constexpr float forkLow = 0.065f;// of their upper side over the floor, let down
        static constexpr float sideshift = 0.08f;// to each side
        static constexpr float tiltBack = 0.07f, tiltForward = 0.03f;// radians
        static constexpr float tiltAxleY = 0.16f, tiltAxleZ = -0.505f;// what the forks tilt about, let down
        static constexpr float legInside = 0.47f, legHeight = 0.32f;
        static constexpr float mass = 3300.f, capacity = 1600.f;// kg, with its battery
        static constexpr float topSpeed = 3.06f;                // m/s

        struct Pose {
            float steer = 0.f;// radians the drive wheel is turned about y, from +z
            float roll = 0.f; // of the drive wheel, radians forwards
            std::array<float, 2> loadRoll{};// of the load wheels, left and right
            float reach = 0.f;// 0 to ReachTruck::reach
            float lift = 0.f; // 0 to Params::lift
            float shift = 0.f;// of the forks to the left
            float tilt = 0.f; // of the forks, their tips up
            float brake = 0.f;// 0 to 1, for the lamps
            float load = 0.f; // kg on the forks, for the driver's screen
        };

        // What its driver asks of it.
        struct Controls {
            float speed = 0.f;// m/s of the drive wheel over the floor, less than 0 with the forks behind
            float steer = 0.f;// radians the drive wheel is to be turned about y, from +z: to 2.1 each way
            // Where the mast and the forks are to go, as in Pose.
            float reach = 0.f, lift = 0.f, shift = 0.f, tilt = 0.f;
        };

        static std::shared_ptr<ReachTruck> create();
        static std::shared_ptr<ReachTruck> create(const Params& params);

        [[nodiscard]] const Params& params() const { return params_; }

        void pose(const Pose& pose);
        [[nodiscard]] const Pose& pose() const { return pose_; }

        // Of its mast with the forks let down, and with them `lift` up.
        [[nodiscard]] float mastHeight(float lift = 0.f) const;

        // The lamps on the roof, with their beams.
        void setHeadlights(bool on);
        [[nodiscard]] bool headlights() const { return headlights_; }

        // Boxes that stand in for its parts, in the truck's frame as it stands in Pose(): the body with its
        // legs and roof; the mast, and its two stages that go up; what the forks hang on; the forks.
        struct Colliders {
            std::vector<industrial::ColliderBox> body, mast, middle, inner, carriage, forks;
        };
        [[nodiscard]] Colliders colliders() const;

        // How far up the mast's middle and inner stage are.
        struct Stages {
            float carriage = 0.f, middle = 0.f, inner = 0.f;// the first within the inner stage
        };
        [[nodiscard]] Stages stages(float lift) const;

        ~ReachTruck() override;

    protected:
        explicit ReachTruck(const Params& params);

    private:
        struct Impl;
        Params params_;
        Pose pose_;
        bool headlights_ = false;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::vehicle

#endif//THREEPP_REACHTRUCK_HPP
