// What the sources of TreeGenerator share.

#ifndef THREEPP_EXTRAS_VEGETATION_TREEINTERNAL_HPP
#define THREEPP_EXTRAS_VEGETATION_TREEINTERNAL_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/math/Vector3.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace threepp::vegetation::detail {

    // A mesh being filled.
    struct TreeMesh {
        std::vector<float> positions, normals, uvs, colors;
        std::vector<unsigned int> indices;

        [[nodiscard]] std::shared_ptr<BufferGeometry> toGeometry() const {
            auto geo = std::make_shared<BufferGeometry>();
            if (positions.empty()) return geo;
            geo->setIndex(indices);
            geo->setAttribute("position", FloatBufferAttribute::create(positions, 3));
            geo->setAttribute("normal", FloatBufferAttribute::create(normals, 3));
            if (!uvs.empty()) geo->setAttribute("uv", FloatBufferAttribute::create(uvs, 2));// needles have no map
            geo->setAttribute("color", FloatBufferAttribute::create(colors, 3));
            geo->computeBoundingBox();
            geo->computeBoundingSphere();
            return geo;
        }
    };

    // ── Build a local orthonormal frame from a direction vector ──────
    inline void buildFrame(const Vector3& dir, Vector3& perp1, Vector3& perp2) {
        // Choose a non-parallel reference vector.
        Vector3 ref{0.f, 1.f, 0.f};
        if (std::abs(dir.dot(ref)) > 0.99f) ref.set(1.f, 0.f, 0.f);
        perp1.crossVectors(dir, ref).normalize();
        perp2.crossVectors(dir, perp1).normalize();
    }

    // ── 3D value noise (trilinear, hash lattice) for canopy clumping ──
    inline float hashf(int x, int y, int z) {
        uint32_t n = static_cast<uint32_t>(x) * 374761393u +
                     static_cast<uint32_t>(y) * 668265263u +
                     static_cast<uint32_t>(z) * 1274126177u;
        n = (n ^ (n >> 13)) * 1274126177u;
        n = n ^ (n >> 16);
        return static_cast<float>(n & 0xffffffu) / static_cast<float>(0xffffff);
    }
    inline float noise3(float x, float y, float z) {
        const int xi = static_cast<int>(std::floor(x));
        const int yi = static_cast<int>(std::floor(y));
        const int zi = static_cast<int>(std::floor(z));
        auto sm = [](float t) { return t * t * (3.f - 2.f * t); };
        const float fx = sm(x - static_cast<float>(xi));
        const float fy = sm(y - static_cast<float>(yi));
        const float fz = sm(z - static_cast<float>(zi));
        auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
        const float c000 = hashf(xi, yi, zi), c100 = hashf(xi + 1, yi, zi);
        const float c010 = hashf(xi, yi + 1, zi), c110 = hashf(xi + 1, yi + 1, zi);
        const float c001 = hashf(xi, yi, zi + 1), c101 = hashf(xi + 1, yi, zi + 1);
        const float c011 = hashf(xi, yi + 1, zi + 1), c111 = hashf(xi + 1, yi + 1, zi + 1);
        return lerp(lerp(lerp(c000, c100, fx), lerp(c010, c110, fx), fy),
                    lerp(lerp(c001, c101, fx), lerp(c011, c111, fx), fy), fz);
    }

}// namespace threepp::vegetation::detail

#endif// THREEPP_EXTRAS_VEGETATION_TREEINTERNAL_HPP
