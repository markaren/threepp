// The land in a PhysX world: its ground, and everything that was placed on it.
//
//   PhysxWorld world;                       // gravity along -y
//   const auto bodies = terrain::addLand(world, land);
//
// All of it stands still. The world owns the actors, like those of its own add functions. A tunnel is not open in it: the
// ground is one height for each place, so a road that goes into a hill needs shape()'s mesh as triangles instead.

#ifndef THREEPP_EXTRAS_TERRAIN_LANDPHYSICS_HPP
#define THREEPP_EXTRAS_TERRAIN_LANDPHYSICS_HPP

#include "threepp/extras/physx/PhysxWorld.hpp"
#include "threepp/extras/terrain/Land.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <utility>
#include <vector>

namespace threepp::terrain {

    struct LandActors {
        ::physx::PxRigidStatic* ground = nullptr;
        std::vector<::physx::PxRigidStatic*> things;// a wood has one for every square of 32 m
    };

    // A height for every `cell` metres, the roads' beds and the streams' in it: 1 m is fine enough for a car.
    inline ::physx::PxRigidStatic* addGround(PhysxWorld& world, const Land& land, float cell = 1.f, ::physx::PxMaterial* material = nullptr) {

        const int n = std::max(2, static_cast<int>(std::lround(land.size() / std::max(cell, 0.1f))) + 1);
        const float step = land.size() / static_cast<float>(n - 1), half = 0.5f * land.size();
        std::vector<float> heights(static_cast<std::size_t>(n) * n);
        ThreadPool::shared().parallelFor(0, n, [&](int j) {
            for (int i = 0; i < n; ++i) heights[static_cast<std::size_t>(j) * n + i] = land.heightAt(static_cast<float>(i) * step - half, static_cast<float>(j) * step - half);
        });
        return world.addStaticHeightField(heights, n, n, step, {-half, 0.f, -half}, 0.5f, material, PhysxWorld::HeightFieldUp::Y);
    }

    // Capsules, from half a metre under their feet: no wheel finds an edge at the ground.
    inline std::vector<::physx::PxRigidStatic*> addPosts(PhysxWorld& world, const std::vector<ColliderPost>& posts, ::physx::PxMaterial* material = nullptr) {

        using namespace ::physx;
        if (!material) material = &world.defaultMaterial();
        std::map<std::pair<int, int>, std::vector<const ColliderPost*>> squares;
        for (const auto& post : posts) squares[{static_cast<int>(std::floor(post.foot.x / 32.f)), static_cast<int>(std::floor(post.foot.z / 32.f))}].push_back(&post);

        std::vector<PxRigidStatic*> out;
        for (const auto& [square, members] : squares) {
            const Vector3 origin = members.front()->foot;
            PxRigidStatic* actor = world.physics().createRigidStatic(PxTransform(toPxVec3(origin)));
            for (const auto* post : members) {
                const float radius = std::max(post->radius, 0.01f), length = std::max(post->height + 0.5f, 2.02f * radius);
                PxShape* shape = world.physics().createShape(PxCapsuleGeometry(radius, 0.5f * length - radius), *material, true);
                const Vector3 middle = post->foot - origin + Vector3(0, 0.5f * length - 0.5f, 0);
                shape->setLocalPose(PxTransform(toPxVec3(middle), PxQuat(0.5f * math::PI, PxVec3(0, 0, 1))));// PhysX lays them along x
                actor->attachShape(*shape);
                shape->release();
            }
            world.addToScene(*actor);
            out.push_back(actor);
        }
        return out;
    }

    inline std::vector<::physx::PxRigidStatic*> addThing(PhysxWorld& world, const OnLand& thing, ::physx::PxMaterial* material = nullptr) {

        using namespace ::physx;
        auto out = addPosts(world, thing.bodies.posts, material);
        for (const auto& box : thing.bodies.boxes) {
            const PxVec3 half(std::max(0.5f * box.size.x, 1e-3f), std::max(0.5f * box.size.y, 1e-3f), std::max(0.5f * box.size.z, 1e-3f));
            out.push_back(world.addStatic(PxBoxGeometry(half), toPxTransform(box.center, box.rotation), material));
        }
        if (thing.bodies.surface && thing.object) {
            const auto made = world.addStaticTrimeshTree(*thing.object, [](const Mesh& mesh) { return mesh.visible && !dynamic_cast<const InstancedMesh*>(&mesh); }, material);
            out.insert(out.end(), made.begin(), made.end());
        }
        return out;
    }

    inline LandActors addLand(PhysxWorld& world, const Land& land, float cell = 1.f, ::physx::PxMaterial* material = nullptr) {

        LandActors out;
        out.ground = addGround(world, land, cell, material);
        for (const auto& thing : land.placed()) {
            const auto made = addThing(world, thing, material);
            out.things.insert(out.things.end(), made.begin(), made.end());
        }
        return out;
    }

}// namespace threepp::terrain

#endif//THREEPP_EXTRAS_TERRAIN_LANDPHYSICS_HPP
