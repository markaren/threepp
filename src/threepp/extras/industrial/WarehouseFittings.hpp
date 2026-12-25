// What a Warehouse has besides its hall and its racks.

#ifndef THREEPP_INDUSTRIAL_WAREHOUSEFITTINGS_HPP
#define THREEPP_INDUSTRIAL_WAREHOUSEFITTINGS_HPP

#include "WarehousePlan.hpp"

#include <vector>

namespace threepp {

    class BufferGeometry;
    class Texture;

}// namespace threepp

namespace threepp::industrial::build {

    // Each adds its meshes to `to`, and to `solid` the boxes that stand in for them.

    // Levellers in their pits, buffers, shelters, guides for the wheels, lights and numbers.
    void addDocks(Object3D& to, const WarehousePlan& plan, std::vector<ColliderBox>& solid);
    // Paving before the docks, with lines to reverse along.
    void addYard(Object3D& to, const WarehousePlan& plan, std::vector<ColliderBox>& solid);
    // Up to the doors for people.
    void addStairs(Object3D& to, const WarehousePlan& plan, std::vector<ColliderBox>& solid);
    void addRamp(Object3D& to, const WarehousePlan& plan, std::vector<ColliderBox>& solid);
    void addBarriers(Object3D& to, const WarehousePlan& plan, std::vector<ColliderBox>& solid);
    // Of the trucks' wheels along the lanes, and of lorries' in the yard.
    void addTyreMarks(Object3D& to, const WarehousePlan& plan);
    // The aisles' numbers on the racks' ends.
    void addAisleSigns(Object3D& to, const WarehousePlan& plan);

    // A label on the beam under or over every place, with its code to read and as bars.
    void addLabels(Object3D& to, const WarehousePlan& plan, const std::vector<Warehouse::Location>& locations);

}// namespace threepp::industrial::build

#endif//THREEPP_INDUSTRIAL_WAREHOUSEFITTINGS_HPP
