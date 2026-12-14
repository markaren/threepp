// How far it is to the nearest surface, from anywhere, and which way.
//
//   SurfaceSet surfaces;
//   surfaces.addObject(*shelf);
//   surfaces.addPoints(scan, 0.005f);
//   const DistanceField field(surfaces, 0.01f);// one value per centimetre
//
//   field.distance(p);// metres; below zero inside a solid
//   field.gradient(p);// the way out, of about unit length
//
// Any mesh will do: it need not be convex, closed or in one piece. Each connected
// part of it that is closed counts as a solid, filled, whichever way its faces are
// wound. A part that is open is a sheet, and the distance to it is positive on both
// sides, as it is to points. (A closed shell meant as a room to stand in is a solid
// too, unless it is added with `solid` false.)
//
// SurfaceSet answers exactly, at a few microseconds a question. DistanceField asks
// it once for every node of a grid and then interpolates, at some tens of nanoseconds.
// What that costs is sharpness: typically it is off by a hundredth of a cell, but by up
// to half of one right at an edge, at a sheet, or midway between two surfaces.

#ifndef THREEPP_DISTANCEFIELD_HPP
#define THREEPP_DISTANCEFIELD_HPP

#include "threepp/extras/pointcloud/MarchingCubes.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector3.hpp"

#include <limits>
#include <memory>
#include <vector>

namespace threepp {

    class BufferGeometry;
    class Object3D;

    // Meshes and points, gathered up to measure distances to. What is added is
    // copied; changing it afterwards changes nothing here.
    class SurfaceSet {

    public:
        SurfaceSet();
        ~SurfaceSet();
        SurfaceSet(SurfaceSet&&) noexcept;
        SurfaceSet& operator=(SurfaceSet&&) noexcept;

        // The triangles of a geometry, moved by `transform`.
        SurfaceSet& addGeometry(const BufferGeometry& geometry, const Matrix4& transform = {}, bool solid = true);

        // Every visible mesh at or below `root`, instances included, where it is in
        // the world. A skinned mesh is taken as modelled, not as posed.
        SurfaceSet& addObject(Object3D& root, bool solid = true);

        // Points, each a ball of the given radius: a lidar scan, a depth image, the
        // centres of occupied voxels.
        SurfaceSet& addPoints(const std::vector<Vector3>& points, float radius = 0.f);

        [[nodiscard]] bool empty() const;

        // What holds all of it.
        [[nodiscard]] const Box3& bounds() const;

        // The exact distance from `point` to the nearest surface, below zero inside a
        // solid; `maxDistance` when there is none that near, which a small one makes
        // much quicker to find out. Safe to call from several threads at once.
        [[nodiscard]] float distance(const Vector3& point,
                                     float maxDistance = std::numeric_limits<float>::infinity()) const;

    private:
        struct Part;
        std::vector<std::unique_ptr<Part>> parts_;
        Box3 bounds_;
    };

    class DistanceField {

    public:
        // An empty one, infinitely far from everything.
        DistanceField() = default;

        // Over the surfaces and `margin` round them. The work is spread over the
        // shared thread pool. Throws std::invalid_argument when there is nothing to
        // measure to or no cell size, and std::length_error for a grid of more than
        // 2^28 nodes (a gigabyte), which is a cell size in the wrong unit.
        DistanceField(const SurfaceSet& surfaces, float cellSize, float margin = 0.25f);

        // Over `bounds` only: the part of a large scene that matters. Surfaces
        // outside still count for the distances inside.
        DistanceField(const SurfaceSet& surfaces, float cellSize, const Box3& bounds);

        // From distances worked out elsewhere, such as a TSDF fused from depth images.
        explicit DistanceField(ScalarField values);

        // The distance to the nearest surface, interpolated. Outside the grid it is
        // the least it can be when there is nothing out there.
        [[nodiscard]] float distance(const Vector3& point) const;

        // The direction in which the distance grows fastest, as steep as it does:
        // about 1 long, and shorter where two surfaces are equally near. A point that
        // is not finite (a scan's missing return) is infinitely far and has none.
        [[nodiscard]] Vector3 gradient(const Vector3& point) const;

        [[nodiscard]] bool empty() const { return values_.empty(); }
        [[nodiscard]] Box3 bounds() const;

        // The grid itself. marchingCubes() at level d makes the surface d away from
        // everything, facing in; of the negated values at -d, facing out.
        [[nodiscard]] const ScalarField& values() const { return values_; }

    private:
        void sample(const SurfaceSet& surfaces, float cellSize, const Box3& bounds);

        ScalarField values_;
    };

}// namespace threepp

#endif//THREEPP_DISTANCEFIELD_HPP
