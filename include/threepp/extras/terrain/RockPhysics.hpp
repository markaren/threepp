// PhysX bodies for generated rocks.
//
//   const auto rock = terrain::makeRock(params);
//   auto drawn = terrain::createRock(rock);
//   scene.add(drawn);
//   terrain::addRock(world, rock, *drawn);
//
// A rock that stays where it is collides with the triangles of one of its levels. One that can move is
// the convex hull of the same level, with the mass of the mesh: a hull is a little larger than its rock.
// The world owns the actors, like those of its own add functions.

#ifndef THREEPP_EXTRAS_TERRAIN_ROCKPHYSICS_HPP
#define THREEPP_EXTRAS_TERRAIN_ROCKPHYSICS_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/physx/PhysxWorld.hpp"
#include "threepp/extras/terrain/Rock.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace threepp::terrain {

    namespace rock_physics {

        // The finest level of at most 18432 triangles: the finest there is, or the next one of a large and
        // uneven rock.
        inline const BufferGeometry& colliderLevel(const Rock& rock) {

            if (rock.levels.empty()) throw std::invalid_argument("addRock: the rock has no levels");
            for (const auto& level : rock.levels) {
                if (level->getIndex()->count() <= 3 * 18432) return *level;
            }
            return *rock.levels.back();
        }

        // Of a closed mesh at scale one.
        inline float volume(const BufferGeometry& geometry) {

            const auto& p = geometry.getAttribute<float>("position")->array();
            const auto& index = geometry.getIndex()->array();
            const auto row = [&](std::size_t i) { return Vector3(p[index[i] * 3], p[index[i] * 3 + 1], p[index[i] * 3 + 2]); };
            double sum = 0.;
            for (std::size_t i = 0; i + 2 < index.size(); i += 3) {
                sum += row(i).dot(Vector3().crossVectors(row(i + 1), row(i + 2)));
            }
            return static_cast<float>(std::abs(sum) / 6.);
        }

        // A size of zero is how an instance is hidden.
        inline bool flat(const Vector3& scale) {

            return std::min({std::abs(scale.x), std::abs(scale.y), std::abs(scale.z)}) < 1e-5f;
        }

        // The caller releases it.
        inline ::physx::PxTriangleMesh* cookTriangles(PhysxWorld& world, const BufferGeometry& geometry) {

            using namespace ::physx;
            const auto* positions = geometry.getAttribute<float>("position");
            const auto& source = geometry.getIndex()->array();
            const std::vector<PxU32> index(source.begin(), source.end());
            PxTriangleMeshDesc desc;
            desc.points.count = static_cast<PxU32>(positions->count());
            desc.points.stride = 3 * sizeof(float);
            desc.points.data = positions->array().data();
            desc.triangles.count = static_cast<PxU32>(index.size() / 3);
            desc.triangles.stride = 3 * sizeof(PxU32);
            desc.triangles.data = index.data();
            auto* mesh = PxCreateTriangleMesh(PxCookingParams(world.physics().getTolerancesScale()), desc);
            if (!mesh) throw std::runtime_error("addRock: PhysX could not cook the rock's triangles");
            return mesh;
        }

        inline ::physx::PxRigidActor* fixed(PhysxWorld& world, ::physx::PxTriangleMesh& mesh, const ::physx::PxTransform& pose,
                                            const Vector3& scale, ::physx::PxMaterial& material) {

            using namespace ::physx;
            auto* actor = world.physics().createRigidStatic(pose);
            auto* shape = world.physics().createShape(PxTriangleMeshGeometry(&mesh, PxMeshScale(toPxVec3(scale))), material, true);
            actor->attachShape(*shape);
            shape->release();
            world.addToScene(*actor);
            return actor;
        }

        // `local` is where the rock is in the body. The scale goes into the hull's points: PhysX takes no
        // mirrored hulls.
        inline ::physx::PxRigidActor* loose(PhysxWorld& world, const BufferGeometry& geometry, float density, const ::physx::PxTransform& pose,
                                            const ::physx::PxTransform& local, const Vector3& scale, ::physx::PxMaterial& material) {

            using namespace ::physx;
            auto points = geometry.getAttribute<float>("position")->array();
            for (std::size_t i = 0; i + 2 < points.size(); i += 3) {
                points[i] *= scale.x;
                points[i + 1] *= scale.y;
                points[i + 2] *= scale.z;
            }
            auto* hull = world.cookConvexHull(points.data(), points.size() / 3);
            if (!hull) throw std::runtime_error("addRock: PhysX could not cook the rock's hull");
            auto* actor = world.physics().createRigidDynamic(pose);
            auto* shape = world.physics().createShape(PxConvexMeshGeometry(hull), material, true);
            shape->setLocalPose(local);
            actor->attachShape(*shape);
            shape->release();
            hull->release();
            const float mass = density * volume(geometry) * std::abs(scale.x * scale.y * scale.z);
            PxRigidBodyExt::setMassAndUpdateInertia(*actor, std::max(mass, 1e-4f));
            world.addToScene(*actor);
            return actor;
        }

    }// namespace rock_physics

    // A body for `rock` where `drawn` shows it. A dynamic one moves `moved`, which is `drawn` or has it
    // somewhere under it.
    //
    // A generated rock reaches below its origin, into the soil. Lift one that is to lie on the ground by
    // -rock.min.y.
    inline ::physx::PxRigidActor* addRock(PhysxWorld& world, const Rock& rock, Object3D& drawn, Object3D& moved, bool dynamic,
                                          ::physx::PxMaterial* material = nullptr) {

        const auto& level = rock_physics::colliderLevel(rock);
        if (!material) material = &world.defaultMaterial();
        const auto at = worldPlacement(drawn);
        if (rock_physics::flat(at.scale)) throw std::invalid_argument("addRock: the rock has no size");
        if (!dynamic) {
            auto* mesh = rock_physics::cookTriangles(world, level);
            auto* actor = rock_physics::fixed(world, *mesh, at.pose, at.scale, *material);
            mesh->release();
            return actor;
        }
        const auto pose = worldPlacement(moved).pose;
        auto* actor = rock_physics::loose(world, level, rock.density, pose, pose.transformInv(at.pose), at.scale, *material);
        world.bind(moved, *actor);
        return actor;
    }

    inline ::physx::PxRigidActor* addRock(PhysxWorld& world, const Rock& rock, Object3D& object, bool dynamic = false,
                                          ::physx::PxMaterial* material = nullptr) {

        return addRock(world, rock, object, object, dynamic, material);
    }

    // One body for each instance of a mesh that draws any level of `rock`. Static ones share one cooked
    // mesh. The entry of an instance scaled to nothing is null, and dynamic bodies cannot be made of such.
    inline std::vector<::physx::PxRigidActor*> addRocks(PhysxWorld& world, const Rock& rock, InstancedMesh& mesh, bool dynamic = false,
                                                        ::physx::PxMaterial* material = nullptr) {

        const auto& level = rock_physics::colliderLevel(rock);
        if (!material) material = &world.defaultMaterial();
        mesh.updateWorldMatrix(true, false);

        std::vector<::physx::PxTransform> poses;
        std::vector<Vector3> scales;
        for (std::size_t i = 0; i < mesh.count(); ++i) {
            Matrix4 m;
            Vector3 position, scale;
            Quaternion rotation;
            mesh.getMatrixAt(i, m);
            m.premultiply(*mesh.matrixWorld).decompose(position, rotation, scale);
            if (dynamic && rock_physics::flat(scale)) throw std::invalid_argument("addRocks: an instance that is to move has no size");
            poses.push_back(toPxTransform(position, rotation));
            scales.push_back(scale);
        }

        std::vector<::physx::PxRigidActor*> actors;
        auto* cooked = dynamic ? nullptr : rock_physics::cookTriangles(world, level);
        for (std::size_t i = 0; i < poses.size(); ++i) {
            if (dynamic) {
                actors.push_back(rock_physics::loose(world, level, rock.density, poses[i], ::physx::PxTransform(::physx::PxIdentity), scales[i], *material));
            } else {
                actors.push_back(rock_physics::flat(scales[i]) ? nullptr : rock_physics::fixed(world, *cooked, poses[i], scales[i], *material));
            }
        }
        if (cooked) cooked->release();
        if (dynamic) world.bind(mesh, actors);
        return actors;
    }

}// namespace threepp::terrain

#endif//THREEPP_EXTRAS_TERRAIN_ROCKPHYSICS_HPP
