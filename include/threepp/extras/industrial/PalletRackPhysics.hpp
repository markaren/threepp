// PhysX bodies for pallet racking and pallets, made of the boxes that Pallet.hpp and PalletRack.hpp give.
//
//   auto rack = industrial::PalletRack::create();
//   scene.add(rack);
//   const auto bodies = industrial::addPalletRack(world, *rack, true);
//
// The steel is one static actor. Each pallet is an actor with its goods on it, as if wrapped together:
// static, or with `loose` a body that forks can lift and a collision can push off. The world owns the
// actors, like those of its own add functions.
//
//   industrial::unpack(world, *rack, bodies, {4, 5});
//
// makes a body of every carton, crate and sack on the pallets at places()[4] and [5]. A full pallet is up to
// about 150 of them, so unpack those that something will happen to.

#ifndef THREEPP_PALLETRACKPHYSICS_HPP
#define THREEPP_PALLETRACKPHYSICS_HPP

#include "threepp/extras/industrial/PalletRack.hpp"
#include "threepp/extras/physx/PhysxWorld.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <typeinfo>
#include <utility>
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

    // The pieces of one load.
    using LooseGoods = std::vector<::physx::PxRigidDynamic*>;

    // Takes the goods off the pallets at the places `which` and puts the same ones there piece by piece, each a body of
    // its own, asleep if the pallet is. For what addPallets() made of the same arguments, in `pallets`: these actors go
    // on as the bare pallets. The pieces are drawn by a new child of `drawn`. Returns those of each of `which`: none where
    // there are no goods, where they are strapped together, and where they were unpacked before.
    template<class Places>
    std::vector<LooseGoods> unpack(PhysxWorld& world, const Places& places, const std::vector<PalletRack::Stock>& stock, Object3D& drawn,
                                   const std::vector<::physx::PxRigidActor*>& pallets, const std::vector<std::size_t>& which,
                                   ::physx::PxMaterial* material = nullptr) {

        using namespace ::physx;
        if (pallets.size() != places.size()) throw std::invalid_argument("unpack: the bodies are not those of these places");
        for (const auto place : which) {
            if (place >= places.size()) throw std::out_of_range("unpack: there is no place " + std::to_string(place));
        }
        std::vector<LooseGoods> out(which.size());
        if (!drawsStock(stock, drawn)) return out;
        drawn.updateWorldMatrix(true, false);
        const auto toDrawn = Matrix4(*drawn.matrixWorld).invert();
        const auto wood = palletColliders();

        // What draws the goods of a place, and as which instance. A simpler version follows only once it is drawn, and a ray
        // finds it before that.
        std::map<std::size_t, std::pair<std::vector<InstancedMesh*>, std::size_t>> goods;
        for (const auto& each : stock) {
            if (!each.goods) continue;
            auto meshes = meshesOf(each, drawn);
            for (auto* level : drawn.children[each.child]->children) {
                auto* mesh = level->as<InstancedMesh>();
                if (mesh && mesh->count() == each.places.size() && std::find(meshes.begin(), meshes.end(), mesh) == meshes.end()) meshes.push_back(mesh);
            }
            for (std::size_t i = 0; i < each.places.size(); ++i) goods[each.places[i]] = {meshes, i};
        }

        // Loads that are the same share their pieces' geometries.
        struct Kind {
            std::vector<LoadPiece> pieces;
            std::vector<std::size_t> of;// indices into `which`
        };
        std::map<std::tuple<LoadKind, float, std::uint64_t>, Kind> kinds;
        for (std::size_t w = 0; w < which.size(); ++w) {
            const auto& place = places[which[w]];
            auto* pallet = pallets[which[w]];
            // Its boxes are the pallet's own and then the goods'.
            if (!pallet || !goods.contains(which[w]) || pallet->getNbShapes() < place.colliders.size()) continue;
            const auto [at, isNew] = kinds.try_emplace({place.load, place.loadRoom, place.loadSeed});
            auto& kind = at->second;
            if (isNew) kind.pieces = makeLoadPieces(place.load, place.loadRoom, place.loadSeed);
            if (kind.pieces.empty()) continue;
            kind.of.push_back(w);

            std::vector<PxShape*> shapes(place.colliders.size());
            pallet->getShapes(shapes.data(), static_cast<PxU32>(shapes.size()));
            for (std::size_t i = wood.size(); i < shapes.size(); ++i) pallet->detachShape(*shapes[i], false);
            if (auto* body = pallet->is<PxRigidDynamic>()) {
                std::vector<PxReal> densities(body->getNbShapes(), 1.f);
                for (std::size_t i = 0; i < wood.size(); ++i) densities[i] = wood[i].density;
                PxRigidBodyExt::updateMassAndInertia(*body, densities.data(), static_cast<PxU32>(densities.size()));
            }
        }

        auto group = Group::create();
        group->name = "loose goods";
        for (const auto& [what, kind] : kinds) {
            if (kind.of.empty()) continue;
            const auto& shown = *goods[which[kind.of.front()]].first.front();
            for (const auto& piece : kind.pieces) {
                auto mesh = InstancedMesh::create(piece.geometry, shown.material(), kind.of.size());
                mesh->name = "loose goods";
                mesh->castShadow = shown.castShadow;
                mesh->receiveShadow = shown.receiveShadow;
                Matrix4 in, turn;
                in.makeTranslation(piece.position.x, kPalletHeight + piece.position.y, piece.position.z);
                in.multiply(turn.makeRotationY(piece.yaw));
                std::vector<PxRigidActor*> actors;
                for (std::size_t i = 0; i < kind.of.size(); ++i) {
                    const auto w = kind.of[i];
                    PxRigidActor* pallet = pallets[which[w]];
                    const auto stands = pallet->getGlobalPose();
                    // The scale along the pallet's own axes, as addPallets() has it.
                    Vector3 position, scale;
                    Quaternion rotation;
                    Matrix4(*drawn.matrixWorld).multiply(turn.makeRotationY(places[which[w]].yaw)).decompose(position, rotation, scale);
                    Matrix4 frame;
                    frame.compose(fromPxVec3(stands.p), fromPxQuat(stands.q), scale).multiply(in);
                    auto* body = static_cast<PxRigidDynamic*>(addColliderBoxes(world, piece.colliders, frame, true, material));
                    // With PhysX's 4 and 1 a stack of them creeps apart and falls by itself.
                    body->setSolverIterationCounts(16, 2);
                    if (const auto* moving = pallet->is<PxRigidDynamic>(); moving && !moving->isSleeping()) {
                        body->setLinearVelocity(PxRigidBodyExt::getVelocityAtPos(*moving, body->getGlobalPose().transform(body->getCMassLocalPose().p)));
                        body->setAngularVelocity(moving->getAngularVelocity());
                    } else {
                        body->putToSleep();
                    }
                    mesh->setMatrixAt(i, frame.premultiply(toDrawn));
                    const auto& [meshes, instance] = goods[which[w]];
                    if (meshes.front()->instanceColor()) {
                        Color tone;
                        meshes.front()->getColorAt(instance, tone);
                        mesh->setColorAt(i, tone);
                    }
                    actors.push_back(body);
                    out[w].push_back(body);
                }
                mesh->computeBoundingSphere();
                world.bind(*mesh, std::move(actors));
                group->add(mesh);
            }
            // The load itself is drawn no more. A body keeps its instance's scale.
            for (const auto w : kind.of) {
                const auto& [meshes, instance] = goods[which[w]];
                for (auto* mesh : meshes) {
                    Matrix4 m;
                    mesh->getMatrixAt(instance, m);
                    mesh->setMatrixAt(instance, m.scale({0.f, 0.f, 0.f}));
                    mesh->instanceMatrix()->needsUpdate();
                }
            }
        }
        if (!group->children.empty()) drawn.add(group);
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

    // The goods at some of the rack's places(), for what addPalletRack() returned.
    inline std::vector<LooseGoods> unpack(PhysxWorld& world, PalletRack& rack, const PalletRackBodies& bodies, const std::vector<std::size_t>& which,
                                          ::physx::PxMaterial* material = nullptr) {

        return unpack(world, rack.places(), rack.stock(), rack, bodies.pallets, which, material);
    }

}// namespace threepp::industrial

#endif//THREEPP_PALLETRACKPHYSICS_HPP
