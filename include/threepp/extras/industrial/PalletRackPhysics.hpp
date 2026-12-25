// PhysX bodies for pallet racking and pallets, made of the boxes that Pallet.hpp and PalletRack.hpp give.
//
//   auto rack = industrial::PalletRack::create();
//   scene.add(rack);
//   const auto bodies = industrial::addPalletRack(world, *rack, true);
//
// The steel is one static actor. Each pallet is an actor with its goods on it, as if wrapped together:
// static, or with `loose` a body that forks can lift and a collision can push off. The world owns the
// actors, like those of its own add functions.

#ifndef THREEPP_PALLETRACKPHYSICS_HPP
#define THREEPP_PALLETRACKPHYSICS_HPP

#include "threepp/extras/industrial/PalletRack.hpp"
#include "threepp/extras/physx/PhysxWorld.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"

#include <algorithm>
#include <cmath>
#include <typeinfo>
#include <vector>

namespace threepp::industrial {

    // One actor of `boxes`, which are in `frame` and take on its scale. A dynamic one has the mass and
    // inertia of the boxes' densities. Null without boxes.
    inline ::physx::PxRigidActor* addColliderBoxes(PhysxWorld& world, const std::vector<ColliderBox>& boxes, const Matrix4& frame,
                                                   bool dynamic, ::physx::PxMaterial* material = nullptr) {

        using namespace ::physx;
        if (boxes.empty()) return nullptr;
        if (!material) material = &world.defaultMaterial();

        Vector3 position, scale;
        Quaternion rotation;
        frame.decompose(position, rotation, scale);
        const auto pose = toPxTransform(position, rotation);
        PxRigidActor* actor = dynamic ? static_cast<PxRigidActor*>(world.physics().createRigidDynamic(pose))
                                      : static_cast<PxRigidActor*>(world.physics().createRigidStatic(pose));

        std::vector<PxReal> densities;
        for (const auto& box : boxes) {
            // How much the scale stretches the box along each of its own axes.
            const auto along = [&](const Vector3& axis) {
                Vector3 v = axis;
                v.applyQuaternion(box.rotation).multiply(scale);
                return v.length();
            };
            const PxVec3 half(std::max(box.size.x * 0.5f * along({1, 0, 0}), 1e-4f),
                              std::max(box.size.y * 0.5f * along({0, 1, 0}), 1e-4f),
                              std::max(box.size.z * 0.5f * along({0, 0, 1}), 1e-4f));
            Vector3 centre = box.center;
            centre.multiply(scale);
            PxShape* shape = world.physics().createShape(PxBoxGeometry(half), *material, true);
            shape->setLocalPose(toPxTransform(centre, box.rotation));
            actor->attachShape(*shape);
            shape->release();
            densities.push_back(std::max(box.density, 1.f));
        }
        if (dynamic) {
            PxRigidBodyExt::updateMassAndInertia(*static_cast<PxRigidDynamic*>(actor), densities.data(), static_cast<PxU32>(densities.size()));
        }
        world.addToScene(*actor);
        return actor;
    }

    // The same where `object` stands, whose frame the boxes are in: createPallet() and palletColliders()
    // of the same arguments go together. A dynamic actor moves the object.
    inline ::physx::PxRigidActor* addColliderBoxes(PhysxWorld& world, const std::vector<ColliderBox>& boxes, Object3D& object,
                                                   bool dynamic, ::physx::PxMaterial* material = nullptr) {

        object.updateWorldMatrix(true, false);
        auto* actor = addColliderBoxes(world, boxes, *object.matrixWorld, dynamic, material);
        if (actor && dynamic) world.bind(object, *actor);
        return actor;
    }

    struct PalletRackBodies {
        ::physx::PxRigidActor* steel = nullptr;
        // One for each of the rack's places(), null where there is no pallet.
        std::vector<::physx::PxRigidActor*> pallets;
    };

    // The instanced meshes under `drawn` to move what `stock` tells of in. In a rack that is one, which its simpler
    // version follows; in a copy of it, whose LODs are plain ones, it is both.
    inline std::vector<InstancedMesh*> meshesOf(const PalletRack::Stock& stock, const Object3D& drawn) {

        std::vector<InstancedMesh*> out;
        if (stock.child >= drawn.children.size()) return out;
        auto* child = drawn.children[stock.child];
        if (auto* mesh = child->as<InstancedMesh>()) out.push_back(mesh);
        for (auto* level : child->children) {
            if (auto* mesh = level->as<InstancedMesh>()) out.push_back(mesh);
        }
        if (out.size() > 1 && typeid(*child) != typeid(LOD)) out.resize(1);
        return out;
    }

    // Whether `drawn` has the instanced meshes that `stock` tells of, so that bodies can move them.
    inline bool drawsStock(const std::vector<PalletRack::Stock>& stock, const Object3D& drawn) {

        return std::all_of(stock.begin(), stock.end(), [&](const auto& each) {
            const auto meshes = meshesOf(each, drawn);
            return !meshes.empty() && std::all_of(meshes.begin(), meshes.end(), [&](const auto* mesh) { return mesh->count() == each.places.size(); });
        });
    }

    inline bool drawsSameStock(const PalletRack& rack, const Object3D& drawn) { return drawsStock(rack.stock(), drawn); }

    // An actor for the pallet at each of `places`, in the frame of `drawn`, and null where there is none.
    // Loose ones move the instances that `stock` tells of, under `drawn`, and are asleep until something
    // touches them.
    template<class Places>
    std::vector<::physx::PxRigidActor*> addPallets(PhysxWorld& world, const Places& places, const std::vector<PalletRack::Stock>& stock,
                                                   Object3D& drawn, bool loose, ::physx::PxMaterial* material = nullptr) {

        drawn.updateWorldMatrix(true, true);
        loose = loose && drawsStock(stock, drawn);

        std::vector<::physx::PxRigidActor*> out;
        for (const auto& place : places) {
            Matrix4 frame, turn;
            frame.makeTranslation(place.position.x, place.position.y, place.position.z);
            frame.multiply(turn.makeRotationY(place.yaw)).premultiply(*drawn.matrixWorld);
            auto* actor = addColliderBoxes(world, place.colliders, frame, loose, material);
            if (actor && loose) static_cast<::physx::PxRigidDynamic*>(actor)->putToSleep();
            out.push_back(actor);
        }
        if (!loose) return out;
        for (const auto& each : stock) {
            std::vector<::physx::PxRigidActor*> actors;
            for (const auto place : each.places) actors.push_back(out[place]);
            for (auto* mesh : meshesOf(each, drawn)) world.bind(*mesh, actors);
        }
        return out;
    }

    // Bodies for `rack` where `drawn` stands. `drawn` is the rack, or an object with copies of its
    // children in the same order, as a scene that was saved and loaded has.
    inline PalletRackBodies addPalletRack(PhysxWorld& world, const PalletRack& rack, Object3D& drawn, bool loose,
                                          ::physx::PxMaterial* material = nullptr) {

        PalletRackBodies out;
        out.steel = addColliderBoxes(world, rack.colliders(), drawn, false, material);
        out.pallets = addPallets(world, rack.places(), rack.stock(), drawn, loose, material);
        return out;
    }

    inline PalletRackBodies addPalletRack(PhysxWorld& world, PalletRack& rack, bool loose = false, ::physx::PxMaterial* material = nullptr) {

        return addPalletRack(world, rack, rack, loose, material);
    }

}// namespace threepp::industrial

#endif//THREEPP_PALLETRACKPHYSICS_HPP
