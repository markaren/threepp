
#include "threepp/splats/PointSurface.hpp"

#include "threepp/math/Matrix4.hpp"
#include "threepp/objects/SplatCloud.hpp"
#include "threepp/splats/GridSurface.hpp"
#include "threepp/splats/SplatData.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace threepp;

namespace {

    // 20 bits per axis, offset so negatives pack: +-524288 voxels, which is
    // 2.6 km at the 5 mm floor.
    constexpr int kBits = 20;
    constexpr int64_t kOffset = int64_t{1} << (kBits - 1);
    constexpr uint64_t kMask = (uint64_t{1} << kBits) - 1;

    inline uint64_t packAxis(int64_t v) {
        return static_cast<uint64_t>(std::clamp<int64_t>(v + kOffset, 0, static_cast<int64_t>(kMask)));
    }

    inline uint64_t cellKey(int64_t x, int64_t y, int64_t z) {
        return (packAxis(x) << (2 * kBits)) | (packAxis(y) << kBits) | packAxis(z);
    }

    inline void unpackKey(uint64_t key, int64_t& x, int64_t& y, int64_t& z) {
        x = static_cast<int64_t>((key >> (2 * kBits)) & kMask) - kOffset;
        y = static_cast<int64_t>((key >> kBits) & kMask) - kOffset;
        z = static_cast<int64_t>(key & kMask) - kOffset;
    }

}// namespace


namespace threepp::splats {

    SurfaceMesh buildPointSurface(const SplatCloud& cloud, const PointSurfaceOptions& options) {

        return buildPointSurface(cloud.data(), *cloud.matrixWorld, options);
    }

    SurfaceMesh buildPointSurface(const SplatData& data, const Matrix4& toWorld,
                                  const PointSurfaceOptions& options) {

        using clock = std::chrono::steady_clock;
        SurfaceMesh out;

        // ── the points, in world space ──────────────────────────────────────
        const auto t0 = clock::now();
        std::vector<Vector3> pts;
        pts.reserve(data.count());
        const bool floorOpacity = options.opacityFloor > 0.f;
        for (size_t i = 0; i < data.count(); ++i) {

            if (floorOpacity && !(data.opacities[i] >= options.opacityFloor)) continue;
            Vector3 p = data.means[i];
            p.applyMatrix4(toWorld);
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
            pts.push_back(p);
        }
        if (pts.empty()) return out;

        float voxel = options.voxelSize;
        if (!(voxel > 0.f)) {
            // The 90th percentile of the nearest-neighbour distances, not the
            // median. The cut sits one such distance from the points (half a
            // voxel at the default radius and isolevel), so the surface covers
            // whatever lies within that distance of a point. For randomly
            // placed samples the share of a sheet within r of a point follows
            // the same curve as the neighbour distances, 1 - exp(-density pi r^2):
            // the median covers half the sheet, the 90th percentile about nine
            // tenths, and what it leaves uncovered is small holes inside one
            // piece rather than gaps between many. On PointSurface_test's
            // 20 000 random points over 4 m^2, the median covers 121 of 361
            // vertical columns, in 158 pieces; the 90th percentile 353, in
            // one. A regular grid has a single spacing, so its voxel is the
            // same either way.
            const float spacing = neighbourSpacingQuantile(pts, 0.9f);
            voxel = spacing > 0.f ? std::clamp(2.f * spacing, 0.005f, 0.5f) : 0.05f;
        }
        const float radiusVoxels = std::max(0.25f, options.radiusVoxels);
        const float radius = radiusVoxels * voxel;
        const float iso = std::clamp(options.isolevel, 0.f, 0.999f);
        const float inv = 1.f / voxel;
        out.stats.voxelSize = voxel;
        out.stats.truncation = radius;

        // ── voxel hash: sorted (cell key, point index) ──────────────────────
        std::vector<std::pair<uint64_t, uint32_t>> cells;
        cells.reserve(pts.size());
        const auto cellOf = [&](const Vector3& p, int64_t& x, int64_t& y, int64_t& z) {
            x = static_cast<int64_t>(std::floor(p.x * inv));
            y = static_cast<int64_t>(std::floor(p.y * inv));
            z = static_cast<int64_t>(std::floor(p.z * inv));
        };
        for (size_t i = 0; i < pts.size(); ++i) {
            int64_t x, y, z;
            cellOf(pts[i], x, y, z);
            cells.emplace_back(cellKey(x, y, z), static_cast<uint32_t>(i));
        }
        std::sort(cells.begin(), cells.end());

        std::vector<uint64_t> occupied;
        for (size_t i = 0; i < cells.size(); ++i)
            if (i == 0 || cells[i].first != cells[i - 1].first) occupied.push_back(cells[i].first);
        out.stats.observedVoxels = occupied.size();
        if (occupied.size() > options.maxVoxels) {
            out.stats.refusedBlocks = occupied.size();
            return out;
        }

        // ── the field, on the nodes the cells below will ask for ────────────
        // A node at integer corner (x, y, z) sees the points in the voxels
        // x - m .. x + m - 1 per axis, m = ceil(radiusVoxels): anything within
        // `radius` of it lies there.
        const int64_t m = static_cast<int64_t>(std::ceil(radiusVoxels));
        std::unordered_map<uint64_t, float> nodeValue;
        nodeValue.reserve(occupied.size() * 8);

        const auto nearestD2 = [&](const Vector3& q, int64_t nx, int64_t ny, int64_t nz) {
            float best = std::numeric_limits<float>::infinity();
            for (int64_t dz = -m; dz < m; ++dz)
                for (int64_t dy = -m; dy < m; ++dy)
                    for (int64_t dx = -m; dx < m; ++dx) {
                        const uint64_t key = cellKey(nx + dx, ny + dy, nz + dz);
                        // By the key alone, which is quicker than comparing whole pairs:
                        // every point of the voxel is wanted.
                        auto it = std::lower_bound(cells.begin(), cells.end(), key,
                                                   [](const auto& cell, uint64_t k) { return cell.first < k; });
                        for (; it != cells.end() && it->first == key; ++it) {
                            const float d2 = q.distanceToSquared(pts[it->second]);
                            if (d2 < best) best = d2;
                        }
                    }
            return best;
        };

        const auto sample = [&](int nx, int ny, int nz, float& value) {
            const uint64_t key = cellKey(nx, ny, nz);
            const auto it = nodeValue.find(key);
            if (it != nodeValue.end()) {
                value = it->second;
                return true;
            }
            const Vector3 q{static_cast<float>(nx) * voxel, static_cast<float>(ny) * voxel,
                            static_cast<float>(nz) * voxel};
            const float d2 = nearestD2(q, nx, ny, nz);
            value = std::isfinite(d2) ? std::max(0.f, 1.f - std::sqrt(d2) / radius) : 0.f;
            nodeValue.emplace(key, value);
            return true;
        };

        // Cells to polygonise: the occupied ones dilated by m, since the field
        // reaches that far. Sorted and unique, so the walk is deterministic.
        std::vector<uint64_t> cellList;
        cellList.reserve(occupied.size() * static_cast<size_t>((2 * m + 1) * (2 * m + 1) * (2 * m + 1)));
        for (const uint64_t key : occupied) {
            int64_t x, y, z;
            unpackKey(key, x, y, z);
            for (int64_t dz = -m; dz <= m; ++dz)
                for (int64_t dy = -m; dy <= m; ++dy)
                    for (int64_t dx = -m; dx <= m; ++dx) cellList.push_back(cellKey(x + dx, y + dy, z + dz));
        }
        std::sort(cellList.begin(), cellList.end());
        cellList.erase(std::unique(cellList.begin(), cellList.end()), cellList.end());
        out.stats.blocks = cellList.size();
        out.stats.fuseMs = std::chrono::duration<double, std::milli>(clock::now() - t0).count();

        // ── the triangles ───────────────────────────────────────────────────
        const auto t1 = clock::now();
        detail::meshGrid(
                out, {.voxelSize = voxel, .nodeOffset = 0.f, .isolevel = iso, .minComponentVoxels = options.minComponentVoxels},
                [&](const auto& visit) {
                    for (const uint64_t key : cellList) {
                        int64_t x, y, z;
                        unpackKey(key, x, y, z);
                        visit(static_cast<int>(x), static_cast<int>(y), static_cast<int>(z));
                    }
                },
                sample);
        out.stats.meshMs = std::chrono::duration<double, std::milli>(clock::now() - t1).count();
        return out;
    }

}// namespace threepp::splats
