// Where everything in a Warehouse goes, worked out before anything is built.
//
// Across the hall, from the docks in the back wall (-z) to the front:
//
//   floor for goods, between the ways to the docks | way on foot | lane | racks | lane | way on foot
//
// and racks of more than kLongest are parted by further lanes. Along it (x) one aisle and the two rows of racks
// beside it repeat. The hall's frames stand where two rows meet back to back, so the columns inside are in the gap
// between them.

#ifndef THREEPP_INDUSTRIAL_WAREHOUSEPLAN_HPP
#define THREEPP_INDUSTRIAL_WAREHOUSEPLAN_HPP

#include "threepp/extras/industrial/GuardRail.hpp"
#include "threepp/extras/industrial/Warehouse.hpp"

#include <optional>
#include <vector>

namespace threepp::industrial::build {

    inline constexpr float kLevellerWidth = 2.2f, kLevellerLength = 2.5f;// from the wall's outer face
    inline constexpr float kPitGap = 0.012f;                             // round the leveller's deck
    inline constexpr float kRampSlope = 1.f / 12.f, kRampTop = 2.f, kRampPast = 0.2f;// level part, and width past the gate
    inline constexpr float kLandingWide = 1.5f, kLandingDeep = 1.3f, kTread = 0.28f, kRiser = 0.18f;
    inline constexpr float kFlue = 0.47f;    // between the uprights of two rows back to back
    inline constexpr float kOverhang = 0.05f;// of the pallets past the uprights
    inline constexpr float kExitMost = 50.f;

    struct WarehousePlan {
        Warehouse::Params params;// within what can be built
        FactoryHall::Params hall;
        std::vector<FactoryHall::Opening> openings;// as the hall places them
        PalletRack::Params racks;

        int aisles = 1;
        float module = 0.f, aisle = 0.f;// from aisle to aisle, and from goods to goods

        // What stands in each of racks.runs.
        struct Row {
            int aisle = 0;    // from 0
            float side = 0.f; // -1: on the aisle's -x side
            int firstBay = 0; // counted from the docks, of those on this side
        };
        std::vector<Row> rows;

        struct Block {
            float from = 0.f, to = 0.f;// z, over the uprights
            int bays = 0, firstBay = 0;
        };
        std::vector<Block> blocks;

        std::vector<Warehouse::Dock> docks;
        std::vector<Warehouse::Staged> staged;// places only
        std::vector<Vector2> nodes, exits;
        std::vector<Warehouse::Lane> lanes;

        std::vector<GuardRail::Params> barriers;
        // The doors' stairs: the opening and the way they go down along the wall.
        struct Stairs {
            FactoryHall::Opening door;
            float way = 1.f;// along +x or +z, or against it
        };
        std::vector<Stairs> stairs;
        std::optional<FactoryHall::Opening> driveIn;

        [[nodiscard]] float rowX(int row) const { return (static_cast<float>(row) - 0.5f * static_cast<float>(aisles)) * module; }
        [[nodiscard]] float aisleX(int i) const { return rowX(i) + 0.5f * module; }
        [[nodiscard]] float halfX() const;// to the walls' inner faces
        [[nodiscard]] float halfZ() const { return 0.5f * hall.span; }
    };

    WarehousePlan planWarehouse(const Warehouse::Params& params);

    // To the nearest of `exits` from each of the nodes, along the lanes.
    std::vector<float> distances(const std::vector<Vector2>& nodes, const std::vector<Warehouse::Lane>& lanes, const std::vector<Vector2>& exits);
    // The same from the place on a lane that is farthest off.
    float farthest(const std::vector<Vector2>& nodes, const std::vector<Warehouse::Lane>& lanes, const std::vector<Vector2>& exits);

}// namespace threepp::industrial::build

#endif//THREEPP_INDUSTRIAL_WAREHOUSEPLAN_HPP
