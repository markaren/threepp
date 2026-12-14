// A voxel-hash spatial index for 3D point clouds.
//
// threepp has no KD-tree, so this fills the gap for the common point-cloud
// operations: voxel downsampling, nearest-neighbour proximity queries, and
// incremental occupancy/point mapping (e.g. for LIDAR mapping / SLAM). It is
// header-only and dependency-free (threepp math + the standard library).

#ifndef THREEPP_VOXELGRID_HPP
#define THREEPP_VOXELGRID_HPP

#include "threepp/math/Rng.hpp"
#include "threepp/math/Vector3.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace threepp {

    namespace detail {

        struct VoxelHashKey {
            int x, y, z;
            bool operator==(const VoxelHashKey& o) const { return x == o.x && y == o.y && z == o.z; }
        };

        struct VoxelHashKeyHash {
            std::size_t operator()(const VoxelHashKey& k) const {
                return static_cast<std::size_t>(math::spatialHash(k.x, k.y, k.z));
            }
        };

        inline VoxelHashKey voxelHashKey(const Vector3& p, float inv) {
            return {static_cast<int>(std::floor(p.x * inv)),
                    static_cast<int>(std::floor(p.y * inv)),
                    static_cast<int>(std::floor(p.z * inv))};
        }

        inline bool isFinite(const Vector3& p) {
            return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
        }

    }// namespace detail

    /**
     * A voxel-hash spatial index for 3D points.
     *
     * Offers O(1) amortised insertion with an optional per-voxel capacity and a
     * minimum-spacing dedup filter, plus nearest-neighbour queries over the
     * voxels around a query point. It doubles as an incremental point map and as
     * a general proximity structure for point clouds.
     */
    class VoxelGrid {

    public:
        /**
         * @param voxelSize          edge length of a voxel; also the natural
         *                           nearest-neighbour search radius.
         * @param maxPointsPerVoxel  cap on points stored per voxel (0 = no cap).
         * @param minSpacing         reject a point if an existing point in the
         *                           same voxel is closer than this (0 = keep all).
         */
        explicit VoxelGrid(float voxelSize, std::size_t maxPointsPerVoxel = 20, float minSpacing = 0.f)
            : inv_(1.f / voxelSize), voxelSize_(voxelSize),
              minSpacing2_(minSpacing * minSpacing), cap_(maxPointsPerVoxel) {}

        void clear() {
            cells_.clear();
            size_ = 0;
        }

        [[nodiscard]] bool empty() const { return size_ == 0; }
        [[nodiscard]] std::size_t size() const { return size_; }
        [[nodiscard]] float voxelSize() const { return voxelSize_; }

        /// Insert a point. Returns true if it was stored (finite, passed cap + spacing).
        bool insert(const Vector3& p) {
            if (!detail::isFinite(p)) return false;// a scan's missing return
            auto& cell = cells_[detail::voxelHashKey(p, inv_)];
            if (cap_ != 0 && cell.size() >= cap_) return false;
            for (const auto& q : cell) {
                const float dx = q.x - p.x, dy = q.y - p.y, dz = q.z - p.z;
                if (dx * dx + dy * dy + dz * dz < minSpacing2_) return false;
            }
            cell.push_back(p);
            ++size_;
            return true;
        }

        /**
         * Nearest stored point to `query` within `maxDist`. Exact for any
         * `maxDist`, infinity included: the search visits every voxel the query
         * ball overlaps, or every occupied one when those are fewer. Returns
         * false if no point is within range, or the query is not finite.
         *
         * Each visited voxel costs a hash lookup plus a scan of its points, and
         * this is the inner loop of ICP (millions of calls per registration), so
         * the visit set is kept as tight as possible: only the voxels spanned by
         * the ball's bounding box, and of those only the ones whose nearest corner
         * is closer than the best candidate found so far. For the common
         * `maxDist <= voxelSize` case that is a handful of cells rather than the
         * full 3x3x3 neighbourhood the earlier version always walked.
         */
        bool nearest(const Vector3& query, float maxDist, Vector3& out) const {
            if (cells_.empty() || !(maxDist > 0.f) || !detail::isFinite(query)) return false;

            float best = maxDist * maxDist;
            bool found = false;
            const auto search = [&](const std::vector<Vector3>& points) {
                for (const auto& q : points) {
                    const float ex = q.x - query.x, ey = q.y - query.y, ez = q.z - query.z;
                    const float d2 = ex * ex + ey * ey + ez * ez;
                    if (d2 < best) {
                        best = d2;
                        out = q;
                        found = true;
                    }
                }
            };

            const double across = 2.0 * maxDist * inv_ + 1.0;
            if (across * across * across > static_cast<double>(cells_.size())) {
                for (const auto& [key, points] : cells_) {
                    const float sx = axisGap(query.x, key.x), sy = axisGap(query.y, key.y), sz = axisGap(query.z, key.z);
                    if (sx * sx + sy * sy + sz * sz < best) search(points);
                }
                return found;
            }

            const detail::VoxelHashKey lo = detail::voxelHashKey(
                    Vector3(query.x - maxDist, query.y - maxDist, query.z - maxDist), inv_);
            const detail::VoxelHashKey hi = detail::voxelHashKey(
                    Vector3(query.x + maxDist, query.y + maxDist, query.z + maxDist), inv_);

            for (int x = lo.x; x <= hi.x; ++x) {
                // Distance from the query to this voxel's x-slab (0 when inside).
                const float sx = axisGap(query.x, x);
                if (sx * sx >= best) continue;
                for (int y = lo.y; y <= hi.y; ++y) {
                    const float sy = axisGap(query.y, y);
                    if (sx * sx + sy * sy >= best) continue;
                    for (int z = lo.z; z <= hi.z; ++z) {
                        const float sz = axisGap(query.z, z);
                        if (sx * sx + sy * sy + sz * sz >= best) continue;
                        const auto it = cells_.find({x, y, z});
                        if (it != cells_.end()) search(it->second);
                    }
                }
            }
            return found;
        }

        /// Append every stored point to `out`.
        void collect(std::vector<Vector3>& out) const {
            out.reserve(out.size() + size_);
            for (const auto& kv : cells_)
                for (const auto& p : kv.second) out.push_back(p);
        }

        /// Number of occupied voxels (cells holding at least one point).
        [[nodiscard]] std::size_t voxelCount() const { return cells_.size(); }

        /// Append the centre of every occupied voxel to `out` — an occupancy-grid
        /// view of the cloud (one point per cell, regardless of how many points
        /// it holds).
        void collectVoxelCenters(std::vector<Vector3>& out) const {
            out.reserve(out.size() + cells_.size());
            for (const auto& kv : cells_) {
                out.emplace_back((static_cast<float>(kv.first.x) + 0.5f) * voxelSize_,
                                 (static_cast<float>(kv.first.y) + 0.5f) * voxelSize_,
                                 (static_cast<float>(kv.first.z) + 0.5f) * voxelSize_);
            }
        }

    private:
        /// Gap between coordinate `c` and voxel index `i` along one axis (0 if `c`
        /// falls inside the slab). Squared and summed, these give the squared
        /// distance from a point to a voxel's box — the pruning bound in nearest().
        [[nodiscard]] float axisGap(float c, int i) const {
            const float lo = static_cast<float>(i) * voxelSize_;
            return std::max({lo - c, c - (lo + voxelSize_), 0.f});
        }

        float inv_;
        float voxelSize_;
        float minSpacing2_;
        std::size_t cap_;
        std::size_t size_{0};
        std::unordered_map<detail::VoxelHashKey, std::vector<Vector3>, detail::VoxelHashKeyHash> cells_;
    };

    /**
     * Voxel-downsample a point cloud: return one representative point (the first
     * encountered) per occupied voxel of size `voxelSize`. Points that are not
     * finite are left out.
     */
    [[nodiscard]] inline std::vector<Vector3> voxelDownsample(const std::vector<Vector3>& points, float voxelSize) {
        std::unordered_map<detail::VoxelHashKey, Vector3, detail::VoxelHashKeyHash> grid;
        grid.reserve(points.size());
        const float inv = 1.f / voxelSize;
        for (const auto& p : points) {
            if (!detail::isFinite(p)) continue;
            grid.emplace(detail::voxelHashKey(p, inv), p);
        }
        std::vector<Vector3> out;
        out.reserve(grid.size());
        for (auto& kv : grid) out.push_back(kv.second);
        return out;
    }

}// namespace threepp

#endif//THREEPP_VOXELGRID_HPP
