// DisplacedNormals: the shading normals of a mesh whose vertices a displacementMap has moved.
//
// A displacementMap moves positions along the normal. The normals the mesh came with then describe a surface it no
// longer has, and a relief lit by them shades flat: it casts shadows and hides what is behind it, but has no lit side
// and no dark side. This recomputes them from the displaced triangles: at each vertex, the area-weighted normals of
// the triangles around it, summed over the vertices that were ALREADY smooth with one another (the same original
// position and the same original normal), so the copies a uv seam or an unindexed mesh makes agree, a hard edge or a
// crease stays hard, and the result is oriented to the normal the mesh came with (whatever its winding).
//
// Header-only, no device, no renderer state: one implementation for the renderer (prepareBlas) and the golden test's
// CPU reference. Unit-tested in tests/renderers/DisplacedNormals_test.

#ifndef THREEPP_VULKAN_DISPLACEDNORMALS_HPP
#define THREEPP_VULKAN_DISPLACEDNORMALS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace threepp::vulkan {

    // origPos / dispPos / origNrm: 3 floats a vertex, n vertices. indices: 3 per triangle (indexCount of them), or
    // null for an unindexed mesh (triangle k = vertices 3k .. 3k + 2). `out` is resized to 3 n; a vertex whose
    // triangles are all degenerate keeps its original normal.
    inline void displacedNormals(const float* origPos, const float* dispPos, const float* origNrm, std::size_t n,
                                 const std::uint32_t* indices, std::size_t indexCount, std::vector<float>& out) {
        out.assign(origNrm, origNrm + 3 * n);
        if (n == 0) return;

        // Smoothing groups: vertices with the same original position (to a millionth of the mesh's extent) and the
        // same original normal (to a thousandth).
        float lo[3] = {origPos[0], origPos[1], origPos[2]};
        float hi[3] = {origPos[0], origPos[1], origPos[2]};
        for (std::size_t v = 1; v < n; ++v) {
            for (int a = 0; a < 3; ++a) {
                lo[a] = std::min(lo[a], origPos[3 * v + a]);
                hi[a] = std::max(hi[a], origPos[3 * v + a]);
            }
        }
        const double diag = std::sqrt(double(hi[0] - lo[0]) * (hi[0] - lo[0]) + double(hi[1] - lo[1]) * (hi[1] - lo[1]) +
                                      double(hi[2] - lo[2]) * (hi[2] - lo[2]));
        const double qp = std::max(diag * 1e-6, 1e-12);

        struct Key {
            std::array<std::int64_t, 6> k;
            std::uint32_t v;
        };
        std::vector<Key> keys(n);
        for (std::size_t v = 0; v < n; ++v) {
            for (int a = 0; a < 3; ++a) {
                keys[v].k[a] = std::llround(origPos[3 * v + a] / qp);
                keys[v].k[3 + a] = std::llround(origNrm[3 * v + a] * 1000.0);
            }
            keys[v].v = static_cast<std::uint32_t>(v);
        }
        std::sort(keys.begin(), keys.end(), [](const Key& a, const Key& b) { return a.k < b.k; });
        std::vector<std::uint32_t> group(n);
        std::uint32_t g = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (i > 0 && keys[i].k != keys[i - 1].k) ++g;
            group[keys[i].v] = g;
        }
        const std::size_t groups = static_cast<std::size_t>(g) + 1;

        std::vector<double> acc(3 * groups, 0.0), ref(3 * groups, 0.0);
        for (std::size_t v = 0; v < n; ++v)
            for (int a = 0; a < 3; ++a) ref[3 * group[v] + a] += origNrm[3 * v + a];

        const std::size_t triangles = (indices ? indexCount : n) / 3;
        for (std::size_t t = 0; t < triangles; ++t) {
            const std::uint32_t i0 = indices ? indices[3 * t] : static_cast<std::uint32_t>(3 * t);
            const std::uint32_t i1 = indices ? indices[3 * t + 1] : static_cast<std::uint32_t>(3 * t + 1);
            const std::uint32_t i2 = indices ? indices[3 * t + 2] : static_cast<std::uint32_t>(3 * t + 2);
            if (i0 >= n || i1 >= n || i2 >= n) continue;
            const float* p0 = dispPos + 3 * std::size_t(i0);
            const float* p1 = dispPos + 3 * std::size_t(i1);
            const float* p2 = dispPos + 3 * std::size_t(i2);
            const double ax = double(p1[0]) - p0[0], ay = double(p1[1]) - p0[1], az = double(p1[2]) - p0[2];
            const double bx = double(p2[0]) - p0[0], by = double(p2[1]) - p0[1], bz = double(p2[2]) - p0[2];
            const double e[3] = {ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx};// twice the area, along the face
            for (const std::uint32_t i : {i0, i1, i2})
                for (int a = 0; a < 3; ++a) acc[3 * group[i] + a] += e[a];
        }

        for (std::size_t v = 0; v < n; ++v) {
            const double* s = &acc[3 * group[v]];
            const double* r = &ref[3 * group[v]];
            const double len = std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
            if (!(len > 1e-30) || !std::isfinite(len)) continue;
            const double sign = (s[0] * r[0] + s[1] * r[1] + s[2] * r[2]) < 0.0 ? -1.0 : 1.0;
            for (int a = 0; a < 3; ++a) out[3 * v + a] = static_cast<float>(sign * s[a] / len);
        }
    }

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_DISPLACEDNORMALS_HPP
