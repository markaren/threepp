// A PhysX body for a factory hall, made of the boxes that FactoryHall::colliders() gives.
//
//   auto hall = industrial::FactoryHall::create();
//   scene.add(hall);
//   industrial::addFactoryHall(world, *hall);
//
// The hall is one static actor, floor and roof included. The world owns it, like those of its own add
// functions.

#ifndef THREEPP_FACTORYHALLPHYSICS_HPP
#define THREEPP_FACTORYHALLPHYSICS_HPP

#include "threepp/extras/industrial/FactoryHall.hpp"
#include "threepp/extras/industrial/PalletRackPhysics.hpp"

namespace threepp::industrial {

    // A body for the hall that `params` describe, where `drawn` stands. Builds no hall: `drawn` is the
    // hall, or an object with copies of its children, as a scene that was saved and loaded has.
    inline ::physx::PxRigidActor* addFactoryHall(PhysxWorld& world, const FactoryHall::Params& params, Object3D& drawn,
                                                 ::physx::PxMaterial* material = nullptr) {

        return addColliderBoxes(world, FactoryHall::colliders(params), drawn, false, material);
    }

    inline ::physx::PxRigidActor* addFactoryHall(PhysxWorld& world, FactoryHall& hall, ::physx::PxMaterial* material = nullptr) {

        return addFactoryHall(world, hall.params(), hall, material);
    }

}// namespace threepp::industrial

#endif//THREEPP_FACTORYHALLPHYSICS_HPP
