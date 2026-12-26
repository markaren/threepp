// A pallet warehouse laid out from its size, the trucks that work in it and its number of docks: a
// FactoryHall with rows of columns inside, racking back to back on both sides of every aisle, the
// aisles across them, places for goods by the docks, docks with levellers over a yard, ways for
// people on foot, doors and stairs.
//
//   industrial::Warehouse::Params p;
//   p.length = 70;
//   p.width = 45;
//   p.docks = 6;
//   auto warehouse = industrial::Warehouse::create(p);
//   scene.add(warehouse);
//
//   for (const auto& place : warehouse->locations()) ...            // "03-12-2-1": aisle, bay, level, place
//   auto way = warehouse->route({0, -20}, warehouse->locations()[7].stand);
//
// The aisles run along z, from the docks in the back wall (-z) to the front (+z); x is along the
// docks. The origin is on the floor in the middle of the hall, whose top is y = 0, and the ground
// round it lies at groundLevel(), a dock's height lower. Of that ground only the yard before the
// docks is built: what the stairs and the ramp end on is for the scene to add. All sizes are in
// metres. The same parameters give the same warehouse.
//
// Where the measures come from:
//   - the goods' room in the racks: 75 mm to each side, and above them 75 to 150 mm by their height,
//     for racks of class 400 of EN 15620 (as Mecalux' warehouse manual gives them)
//   - aisles: 2.9 m for a reach truck and 1.8 m for a turret truck (Linde wants 2.8 and 1.8), 3.8 m
//     for a counterbalanced one; lanes for traffic both ways are the two trucks and 0.9 m wide, ways
//     on foot 1 m or more
//   - docks 1.0 to 1.35 m over the yard, levellers 2.5 m long and 2.2 m wide or more, gates 3.0 x 3.6 m,
//     3.6 m for the seal round a vehicle 2.6 m wide and 1.5 m between two of them, ramps of 1:12, a
//     yard twice as long as the vehicle (Safe and Efficient Goods Reception, HSA)
//   - a door for people beside the gates, ways out of a loading ramp, marked lanes, rails 1 m high or
//     more with a toe board (the Norwegian workplace regulations, 2-9, 2-18, 2-20 and 2-22)
//   - 50 m at most to the nearest way out (the guidance to TEK, 11-13, risk classes 1 and 2; read in
//     its edition of 2013)

#ifndef THREEPP_WAREHOUSE_HPP
#define THREEPP_WAREHOUSE_HPP

#include "threepp/extras/industrial/FactoryHall.hpp"
#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/extras/industrial/PalletRack.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace threepp::industrial {

    class Warehouse: public Group {

    public:
        // What works in the aisles, which says how wide they are.
        enum class Truck {
            Counterbalance,// 3.8 m
            Reach,         // 2.9 m
            Turret         // 1.8 m: turns its forks and not itself
        };

        struct Params {
            // Inside the walls, about: the length becomes a whole number of aisles, and what the width
            // has over a whole number of bays goes to the goods by the docks.
            float length = 57.f;
            float width = 40.f;
            float clearHeight = 8.f;// floor to the underside of the trusses

            Truck truck = Truck::Reach;
            int docks = 5;
            float dockHeight = 1.2f;// of the floor over the yard
            float dockOpen = 0.f;   // of the docks' gates: 0 shut, 1 all the way up
            float yard = 33.f;      // depth of the paving before the docks, 0 for none
            bool driveIn = true;    // a gate with a ramp up to it, at the end of the lane behind the docks

            int levels = 0;           // pairs of beams above each other, 0 for as many as there is height for
            float levelHeight = 1.7f; // from beam to beam
            float staging = 7.f;      // depth of the floor for goods by the docks, at least
            float fill = 0.86f;       // share of the racks' places that hold a pallet
            float stagingFill = 0.45f;// the same of the places on the floor by the docks

            float lampIntensity = 170.f;// radiance of the lamps' diffusers
            float daylight = 3.f;       // of the rooflights

            Color uprightColor{0x1d4a86};
            Color beamColor{0xe05a10};
            Color guardColor{0xf0b400};
            Color steelColor{0x5f7480};
            Color wallColor{0xd9dcda};
            Color outsideColor{0x6b7b86};
            std::uint64_t seed = 1;

            bool operator==(const Params&) const = default;
        };

        // A place for a pallet in the racks.
        struct Location {
            std::string code;   // "03-12-2-1", as on its label: aisle, bay, level and place
            int aisle = 0;      // from 1, from -x
            int bay = 0;        // from 1, from the docks: odd ones on the aisle's -x side, even ones on the other
            int level = 0;      // 0 is the floor
            int column = 0;     // from 1, from the docks
            std::size_t place = 0;// its index in racks().places()
            Vector3 position;   // under the middle of the pallet
            Vector2 stand;      // the place on the floor, as (x, z), in the middle of the aisle before it
            float heading = 0.f;// about y, of one who stands there with +z ahead and faces it
        };

        // What a lane is for.
        enum class Way {
            Aisle,  // between two rows of racks
            Cross,  // across the aisles, with traffic both ways
            Dock,   // from the lane behind the docks onto a leveller
            DriveIn,// out through the gate to the top of the ramp: free when Params::dockOpen is 1
            Foot    // for people
        };

        // A straight lane between two of nodes(). Nothing stands in it over its whole width, but for a
        // gate that is not open in the one for driving in.
        struct Lane {
            int from = 0, to = 0;
            float width = 0.f;
            Way way = Way::Aisle;
        };

        struct Dock {
            int number = 0;  // from 1, from -x
            float x = 0.f;   // its middle
            Vector2 stand;   // on the floor behind its leveller
            float width = 0.f, height = 0.f;// of its gate
        };

        // Goods on the floor by the docks.
        struct Staged {
            int dock = 0;// the number of the one it stands beside
            bool occupied = false;
            LoadKind load = LoadKind::None;
            Vector3 position;// under the middle of the pallet
            float yaw = 0.f;
            float loadRoom = 0.f;// as PalletRack::Place's
            std::uint64_t loadSeed = 0;
            std::vector<ColliderBox> colliders;// in the frame of position and yaw
        };

        static std::shared_ptr<Warehouse> create();
        static std::shared_ptr<Warehouse> create(const Params& params);

        [[nodiscard]] const Params& params() const { return params_; }

        [[nodiscard]] FactoryHall& hall() const { return *hall_; }
        // All of them, whose places() and stock() are for a program that moves the pallets.
        [[nodiscard]] PalletRack& racks() const { return *racks_; }

        [[nodiscard]] const std::vector<Location>& locations() const { return locations_; }
        // Null for a code that there is none of.
        [[nodiscard]] const Location* find(const std::string& code) const;

        [[nodiscard]] const std::vector<Dock>& docks() const { return docks_; }
        [[nodiscard]] const std::vector<Staged>& staged() const { return staged_; }
        // What draws them, and which of its children draws which of staged(): as PalletRack's stock().
        [[nodiscard]] Group& stagedGoods() const { return *stagedGoods_; }
        [[nodiscard]] const std::vector<PalletRack::Stock>& stagedStock() const { return stagedStock_; }

        // The map of the lanes, as (x, z).
        [[nodiscard]] const std::vector<Vector2>& nodes() const { return nodes_; }
        [[nodiscard]] const std::vector<Lane>& lanes() const { return lanes_; }
        // The shortest way along the lanes, from the place on them nearest to `from` to the one nearest to
        // `to`, corner by corner. On foot the way may go along every lane, else not along those for people.
        [[nodiscard]] std::vector<Vector2> route(const Vector2& from, const Vector2& to, bool onFoot = false) const;

        // Middles of the doors out, on the floor inside them.
        [[nodiscard]] const std::vector<Vector2>& exits() const { return exits_; }
        // From the place on the lanes that is farthest from a way out.
        [[nodiscard]] float farthestFromExit() const;

        [[nodiscard]] int aisles() const { return aisles_; }
        [[nodiscard]] float aisleWidth() const;// from goods to goods
        [[nodiscard]] float groundLevel() const { return -params_.dockHeight; }

        // Boxes that stand in for all that does not move, in the warehouse's frame: the hall, the racks'
        // steel, barriers, levellers, stairs, the ramp and the yard. The pallets have their own in
        // racks().places() and staged(). WarehousePhysics.hpp makes PhysX bodies of them all.
        [[nodiscard]] std::vector<ColliderBox> colliders() const;

        // Without building anything again.
        void setLampIntensity(float radiance);
        void setDaylight(float radiance);

        // As FactoryHall's.
        [[nodiscard]] std::shared_ptr<Group> createLights(bool direct = true) const { return hall_->createLights(direct); }

    protected:
        explicit Warehouse(const Params& params);

    private:
        Params params_;
        std::shared_ptr<FactoryHall> hall_;
        std::shared_ptr<PalletRack> racks_;
        std::vector<Location> locations_;
        std::vector<Dock> docks_;
        std::vector<Staged> staged_;
        std::shared_ptr<Group> stagedGoods_;
        std::vector<PalletRack::Stock> stagedStock_;
        std::vector<Vector2> nodes_, exits_;
        std::vector<Lane> lanes_;
        std::vector<ColliderBox> fixtures_;
        int aisles_ = 0;
    };

}// namespace threepp::industrial

#endif//THREEPP_WAREHOUSE_HPP
