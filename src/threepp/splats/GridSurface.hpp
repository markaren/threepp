// The last step of both ways from a scan to a surface: the triangles of a field
// that is known at the nodes of a grid. bakeSurface (SplatSurface.cpp) and
// buildPointSurface (PointSurface.cpp) differ in where the field comes from, and
// share this. Internal to the library.
//
// extras/pointcloud/MarchingCubes.hpp has the same method for a whole box of
// nodes. Here only the cells the caller names are looked at, the triangles share
// their vertices, and small loose pieces are dropped.

#ifndef THREEPP_GRIDSURFACE_HPP
#define THREEPP_GRIDSURFACE_HPP

#include "threepp/extras/pointcloud/MarchingCubes.hpp"// the standard MC tables
#include "threepp/splats/SplatSurface.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace threepp::splats::detail {

    struct GridSurfaceOptions {

        float voxelSize{1.f};
        // Where node (0, 0, 0) is, in voxels along each axis: 0 when the nodes are
        // the voxels' corners, 0.5 when they are their centres.
        float nodeOffset{0.f};
        // Values above it are inside.
        float isolevel{0.f};
        // Islands of fewer surface cells than this are dropped.
        int minComponentVoxels{0};
    };

    // A cell by its low corner; with an axis, the edge that runs from there along
    // it. 20 bits a coordinate, biased, leave room for the two bits of the axis.
    // Past +-2^19 they wrap, so a scan far from the origin keeps its edges apart
    // as long as it is less than 2^20 voxels across.
    inline uint64_t gridKey(int x, int y, int z, int axis = 0) {
        const auto p = [](int v) { return static_cast<uint64_t>(static_cast<uint32_t>(v + (1 << 19)) & 0xFFFFFu); };
        return (((p(x) << 40) | (p(y) << 20) | p(z)) << 2) | static_cast<uint64_t>(axis);
    }

    // Drops the small islands and the vertices only they used, and counts them.
    // `triCell` is the cell each triangle came out of.
    inline void dropIslands(SurfaceMesh& out, const std::vector<uint64_t>& triCell, int minComponentVoxels) {

        const auto nv = static_cast<uint32_t>(out.positions.size() / 3);
        std::vector<uint32_t> parent(nv);
        for (uint32_t i = 0; i < nv; ++i) parent[i] = i;
        const auto root = [&parent](uint32_t a) {
            while (parent[a] != a) {
                parent[a] = parent[parent[a]];
                a = parent[a];
            }
            return a;
        };
        const auto unite = [&](uint32_t a, uint32_t b) {
            a = root(a);
            b = root(b);
            if (a != b) parent[std::max(a, b)] = std::min(a, b);
        };
        for (size_t t = 0; t < out.indices.size(); t += 3) {
            unite(out.indices[t], out.indices[t + 1]);
            unite(out.indices[t], out.indices[t + 2]);
        }

        // Size a component in CELLS, not triangles: minComponentVoxels is a
        // metric size once multiplied by the voxel, which triangle count is not.
        std::vector<std::pair<uint32_t, uint64_t>> cells;
        cells.reserve(triCell.size());
        for (size_t t = 0; t < triCell.size(); ++t) cells.emplace_back(root(out.indices[t * 3]), triCell[t]);
        std::sort(cells.begin(), cells.end());
        cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
        std::unordered_map<uint32_t, uint32_t> cellCount;
        for (const auto& [r, c] : cells) ++cellCount[r];
        out.stats.components = static_cast<uint32_t>(cellCount.size());

        std::vector<uint32_t> kept;
        kept.reserve(out.indices.size());
        std::unordered_set<uint32_t> culled;
        for (size_t t = 0; t < triCell.size(); ++t) {
            const uint32_t r = root(out.indices[t * 3]);
            if (static_cast<int>(cellCount[r]) < minComponentVoxels) {
                ++out.stats.culledTriangles;
                culled.insert(r);
                continue;
            }
            kept.push_back(out.indices[t * 3]);
            kept.push_back(out.indices[t * 3 + 1]);
            kept.push_back(out.indices[t * 3 + 2]);
        }
        out.stats.culledComponents = static_cast<uint32_t>(culled.size());

        // Compact: renumber in first-use order, so the arrays stay a function of
        // the field and not of which vertices happened to be culled.
        std::vector<uint32_t> remap(nv, ~0u);
        std::vector<float> pos;
        pos.reserve(out.positions.size());
        for (auto& idx : kept) {
            if (remap[idx] == ~0u) {
                remap[idx] = static_cast<uint32_t>(pos.size() / 3);
                pos.push_back(out.positions[idx * 3]);
                pos.push_back(out.positions[idx * 3 + 1]);
                pos.push_back(out.positions[idx * 3 + 2]);
            }
            idx = remap[idx];
        }
        out.positions = std::move(pos);
        out.indices = std::move(kept);
    }

    // Puts the surface into `out`, which has none yet, with the component counts
    // and the bounds in its stats. The triangles face away from the inside.
    //
    //   eachCell(visit)          calls visit(x, y, z) for every cell to look at, by
    //                            its low corner. The order of the vertices and the
    //                            triangles follows from the order of these calls, so
    //                            it has to be the same every time.
    //   sample(x, y, z, value)   gives a node's value, or returns false where there
    //                            is none.
    template<class EachCell, class Sample>
    void meshGrid(SurfaceMesh& out, const GridSurfaceOptions& options, const EachCell& eachCell, const Sample& sample) {

        const auto& edgeTable = threepp::detail::mcEdgeTable();
        const auto& triTable = threepp::detail::mcTriTable();
        static constexpr int cx[8] = {0, 1, 1, 0, 0, 1, 1, 0};
        static constexpr int cy[8] = {0, 0, 1, 1, 0, 0, 1, 1};
        static constexpr int cz[8] = {0, 0, 0, 0, 1, 1, 1, 1};
        static constexpr int edge[12][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};

        const float voxel = options.voxelSize, iso = options.isolevel;
        const auto place = [&](int v) { return (static_cast<float>(v) + options.nodeOffset) * voxel; };

        std::unordered_map<uint64_t, uint32_t> vertexOf;
        std::vector<uint64_t> triCell;
        const auto edgeVertex = [&](int vx, int vy, int vz, int e, const float val[8]) -> uint32_t {
            const int a = edge[e][0], b = edge[e][1];
            int ax = vx + cx[a], ay = vy + cy[a], az = vz + cz[a];
            int bx = vx + cx[b], by = vy + cy[b], bz = vz + cz[b];
            float va = val[a], vb = val[b];
            // Orient low-to-high along the edge axis so that both cells sharing
            // this edge compute the same vertex, bit for bit, and weld.
            if (bx < ax || by < ay || bz < az) {
                std::swap(ax, bx);
                std::swap(ay, by);
                std::swap(az, bz);
                std::swap(va, vb);
            }
            const int axis = (bx != ax) ? 0 : (by != ay) ? 1 : 2;
            const uint64_t key = gridKey(ax, ay, az, axis);
            const auto it = vertexOf.find(key);
            if (it != vertexOf.end()) return it->second;

            const float denom = vb - va;
            float t = (std::abs(denom) > 1e-12f) ? (iso - va) / denom : 0.5f;
            t = std::clamp(t, 0.f, 1.f);
            const Vector3 pa{place(ax), place(ay), place(az)};
            const Vector3 pb{place(bx), place(by), place(bz)};
            const auto id = static_cast<uint32_t>(out.positions.size() / 3);
            out.positions.push_back(pa.x + t * (pb.x - pa.x));
            out.positions.push_back(pa.y + t * (pb.y - pa.y));
            out.positions.push_back(pa.z + t * (pb.z - pa.z));
            vertexOf.emplace(key, id);
            return id;
        };

        const auto emit = [&](int vx, int vy, int vz, int cube, const float val[8]) {
            const auto& tri = triTable[cube];
            for (int t = 0; tri[t] != -1; t += 3) {
                // Reversed against the table's own order, as marchingCubes()
                // does: Bourke's tables set the cube bit for corners BELOW the
                // isolevel, and a collider's triangles have to face the free side.
                out.indices.push_back(edgeVertex(vx, vy, vz, tri[t], val));
                out.indices.push_back(edgeVertex(vx, vy, vz, tri[t + 2], val));
                out.indices.push_back(edgeVertex(vx, vy, vz, tri[t + 1], val));
                triCell.push_back(gridKey(vx, vy, vz));
            }
        };

        // Runs for every cell, while the surface goes through few of them: emit() is
        // apart to keep this small enough to inline.
        eachCell([&](int vx, int vy, int vz) {
            float val[8];
            int cube = 0;
            for (int c = 0; c < 8; ++c) {
                // A cell missing a corner sits at the edge of what was
                // observed; guessing its other side would invent surface.
                if (!sample(vx + cx[c], vy + cy[c], vz + cz[c], val[c])) return;
                if (val[c] > iso) cube |= (1 << c);
            }
            if (edgeTable[cube] != 0) emit(vx, vy, vz, cube, val);
        });
        if (out.indices.empty()) return;

        dropIslands(out, triCell, options.minComponentVoxels);

        if (out.positions.empty()) return;
        auto& lo = out.stats.aabbMin;
        auto& hi = out.stats.aabbMax;
        lo.set(out.positions[0], out.positions[1], out.positions[2]);
        hi = lo;
        for (size_t i = 0; i < out.positions.size(); i += 3) {
            const Vector3 p{out.positions[i], out.positions[i + 1], out.positions[i + 2]};
            lo.min(p);
            hi.max(p);
        }
    }

}// namespace threepp::splats::detail

#endif//THREEPP_GRIDSURFACE_HPP
