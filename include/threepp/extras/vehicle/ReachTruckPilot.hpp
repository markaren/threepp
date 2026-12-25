// Drives a ReachTruck through a Warehouse, and moves its pallets by the codes of their places.
//
//     vehicle::ReachTruckPilot pilot(*warehouse);
//     pilot.eyes = drive.eyes();// a ReachTruckPhysics
//     pilot.fetch("03-12-2-1");
//     pilot.store("05-04-0-2");
//
//     // every frame
//     drive.input = pilot.step(drive.state(), dt);
//     world.step(dt);
//     drive.update();
//
// It goes along the warehouse's lanes, into an aisle with the forks ahead and out of it with them behind,
// so that its tail swings where there is room. Before a place it turns on the spot, looks how the pallet
// there really stands, and takes it as it is. It knows nothing of what holds the pallet, and only gives the
// controls that a driver has. It can be stopped anywhere, and someone else may drive the truck in between: it comes
// out of where the truck stands before it does what it is told next.

#ifndef THREEPP_REACHTRUCKPILOT_HPP
#define THREEPP_REACHTRUCKPILOT_HPP

#include "threepp/extras/industrial/Warehouse.hpp"
#include "threepp/extras/vehicle/ReachTruck.hpp"
#include "threepp/math/Matrix4.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace threepp::vehicle {

    class ReachTruckPilot {

    public:
        // Where the truck is and what it does, in the world.
        struct State {
            Vector3 position;
            float heading = 0.f;// about y, 0 with the forks to +z
            float speed = 0.f;  // of the drive wheel
            ReachTruck::Pose pose;
        };

        // What it sees of the world. Without them it takes the pallets to stand where the warehouse put them,
        // and its way to be free.
        struct Eyes {
            // The frame of the pallet that stands at about this place: under its middle, with x along its length.
            std::function<std::optional<Matrix4>(const Vector3& place)> pallet;
            // Whether nothing that can move is in a box of this size about the frame's origin, but for the
            // truck and what is on its forks.
            std::function<bool(const Matrix4& frame, const Vector3& size)> free;
        };
        Eyes eyes;

        // The warehouse is to stand upright, wherever it is, and to outlive this.
        explicit ReachTruckPilot(const industrial::Warehouse& warehouse);
        ~ReachTruckPilot();
        ReachTruckPilot(const ReachTruckPilot&) = delete;
        ReachTruckPilot& operator=(const ReachTruckPilot&) = delete;

        // Each is done after those before it. False if there is no such place.
        bool fetch(const std::string& code);// takes the pallet there on its forks
        bool store(const std::string& code);// sets the one on its forks down there
        bool fetchStaged(std::size_t index);// the same with the places on the floor by the docks,
        bool storeStaged(std::size_t index);// which are Warehouse::staged()
        void go(const Vector2& to);         // to the place on the lanes nearest to there, as (x, z) in the warehouse's frame: inside the hall

        // Forgets what was still to do. The next step() stops the truck and its mast where they are.
        void stop();

        [[nodiscard]] bool busy() const;
        // What it is at, in a few words: "driving", "turning", "taking the pallet" ...
        [[nodiscard]] const std::string& doing() const;
        // Why it gave up what it was told to do: empty while all is well, and again with the next order.
        [[nodiscard]] const std::string& problem() const;
        // The way it is driving, as (x, z) in the warehouse's frame.
        [[nodiscard]] std::vector<Vector2> way() const;

        // What the driver does now. To be called for every step of the world.
        [[nodiscard]] ReachTruck::Controls step(const State& state, float dt);

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::vehicle

#endif//THREEPP_REACHTRUCKPILOT_HPP
