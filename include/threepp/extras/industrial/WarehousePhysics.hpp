// PhysX bodies for a Warehouse.
//
//   auto warehouse = industrial::Warehouse::create();
//   scene.add(warehouse);
//   const auto bodies = industrial::addWarehouse(world, *warehouse, true);
//
// All that is fixed is one static actor. Each pallet is an actor with its goods on it, as in
// PalletRackPhysics.hpp. The world owns them. The ground past the yard, at groundLevel(), is not
// among them.

#ifndef THREEPP_WAREHOUSEPHYSICS_HPP
#define THREEPP_WAREHOUSEPHYSICS_HPP

#include "threepp/extras/industrial/PalletRackPhysics.hpp"
#include "threepp/extras/industrial/Warehouse.hpp"

#include <vector>

namespace threepp::industrial {

    struct WarehouseBodies {
        ::physx::PxRigidActor* building = nullptr;// the hall, the racks' steel, and what is round them
        // One for each of the racks' places() and of staged(), null where there is no pallet.
        std::vector<::physx::PxRigidActor*> pallets, staged;
    };

    inline WarehouseBodies addWarehouse(PhysxWorld& world, Warehouse& warehouse, bool loose = false, ::physx::PxMaterial* material = nullptr) {

        WarehouseBodies out;
        out.building = addColliderBoxes(world, warehouse.colliders(), warehouse, false, material);
        auto& racks = warehouse.racks();
        out.pallets = addPallets(world, racks.places(), racks.stock(), racks, loose, material);
        out.staged = addPallets(world, warehouse.staged(), warehouse.stagedStock(), warehouse.stagedGoods(), loose, material);
        return out;
    }

    // The goods at some of the places() of the racks, and at some of staged(), piece by piece: see PalletRackPhysics.hpp.
    // For what addWarehouse() returned.
    inline std::vector<LooseGoods> unpack(PhysxWorld& world, Warehouse& warehouse, const WarehouseBodies& bodies, const std::vector<std::size_t>& which,
                                          ::physx::PxMaterial* material = nullptr) {

        auto& racks = warehouse.racks();
        return unpack(world, racks.places(), racks.stock(), racks, bodies.pallets, which, material);
    }

    inline std::vector<LooseGoods> unpackStaged(PhysxWorld& world, Warehouse& warehouse, const WarehouseBodies& bodies, const std::vector<std::size_t>& which,
                                                ::physx::PxMaterial* material = nullptr) {

        return unpack(world, warehouse.staged(), warehouse.stagedStock(), warehouse.stagedGoods(), bodies.staged, which, material);
    }

}// namespace threepp::industrial

#endif//THREEPP_WAREHOUSEPHYSICS_HPP
