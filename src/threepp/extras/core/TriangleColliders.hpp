// Meshes of a scene as something to stand on and run into: a hierarchy over the triangles of each object that
// was added, in world coordinates as they were then.

#ifndef THREEPP_TRIANGLECOLLIDERS_HPP
#define THREEPP_TRIANGLECOLLIDERS_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/utils/BVH.hpp"

#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace threepp {

    class TriangleColliders {

    public:
        // Without `recursive` only its own triangles, not those of its children. Skinned meshes are left out, and
        // `except` with all that is under it.
        void add(Object3D& object, bool recursive, const Object3D* except = nullptr) {

            object.updateWorldMatrix(true, recursive);
            std::vector<float> points;
            const auto take = [&](Mesh& mesh) {
                const auto geometry = mesh.geometry();
                if (!geometry || mesh.as<SkinnedMesh>()) return;
                if (auto* instanced = mesh.as<InstancedMesh>()) {
                    for (std::size_t i = 0; i < instanced->count(); ++i) {
                        Matrix4 m;
                        instanced->getMatrixAt(i, m);
                        m.premultiply(*mesh.matrixWorld);
                        append(*geometry, m, points);
                    }
                } else {
                    append(*geometry, *mesh.matrixWorld, points);
                }
            };
            const std::function<void(Object3D&)> visit = [&](Object3D& o) {
                if (&o == except) return;
                if (auto* mesh = o.as<Mesh>()) take(*mesh);
                if (!recursive) return;
                for (auto* child : o.children) visit(*child);
            };
            visit(object);
            if (points.empty()) return;
            auto one = std::make_unique<One>();
            one->source = object.id;
            one->triangles.build(points);
            one->bounds = one->triangles.boundingBox();
            all_.push_back(std::move(one));
        }

        void remove(const Object3D& object) {
            std::erase_if(all_, [&](const auto& c) { return c->source == object.id; });
        }

        [[nodiscard]] std::optional<BVH::RayHit> raycast(const Ray& ray, float distance) const {

            std::optional<BVH::RayHit> best;
            for (const auto& c : all_) {
                const auto hit = c->triangles.raycast(ray, best ? best->distance : distance);
                if (hit && (!best || hit->distance < best->distance)) best = hit;
            }
            return best;
        }

        // The place on any of them nearest to `point`, within `radius`.
        [[nodiscard]] std::optional<BVH::PointHit> closest(const Vector3& point, float radius) const {

            std::optional<BVH::PointHit> best;
            for (const auto& c : all_) {
                const float within = best ? best->distance : radius;
                if (c->bounds.distanceToPoint(point) > within) continue;
                const auto hit = c->triangles.closestPoint(point, within);
                if (hit && (!best || hit->distance < best->distance)) best = hit;
            }
            return best;
        }

    private:
        struct One {
            unsigned int source = 0;// its id: the object may be gone by now, and another one where it was
            BVH triangles;
            Box3 bounds;
        };
        std::vector<std::unique_ptr<One>> all_;

        static void append(const BufferGeometry& geometry, const Matrix4& world, std::vector<float>& out) {

            const auto* position = geometry.getAttribute<float>("position");
            if (!position) return;
            const auto* index = geometry.getIndex();
            const auto total = static_cast<int>(index ? index->count() : position->count());
            const int first = std::max(0, geometry.drawRange.start);
            const int last = geometry.drawRange.count < 0 || geometry.drawRange.count > total - first ? total : first + geometry.drawRange.count;
            for (int i = first; i + 2 < last; i += 3) {
                for (int k = 0; k < 3; ++k) {
                    const auto v = index ? index->getX(i + k) : static_cast<unsigned int>(i + k);
                    Vector3 p(position->getX(v), position->getY(v), position->getZ(v));
                    p.applyMatrix4(world);
                    out.insert(out.end(), {p.x, p.y, p.z});
                }
            }
        }
    };

}// namespace threepp

#endif//THREEPP_TRIANGLECOLLIDERS_HPP
