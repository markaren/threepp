// The ocean's patch quadtree (DisplacedMesh::Lod): which patches a frame lays,
// and the per-vertex morph water_displace.comp mirrors (its lodNorm / lodRest).
//
// A level of cell spacing s is drawn out to a distance of kCameraK * s from the
// eye (3D: the eye's height counts), so a cell spans about the same angle
// everywhere; a posed hull is a second focus whose levels reach kFocusK * s
// past its radius, down to its own finest spacing. The normalised distance of
// a point at a level is the least, over the foci, of its distance over that
// level's reach; a node splits while its box comes under 1 for its children.
// A vertex past kMorphStart of its level's reach slides its odd coordinates
// onto the coarser lattice, all the way at 1: a coarser neighbour exists only
// where the finer patch's border lies past 1, and (for these reaches) a patch
// never morphs at its border with a finer one, so levels meet without cracks.
// The lattice is fixed in the mesh's frame: the root's corner lies on its own
// lattice, so every patch has the same place whichever frame lays it.

#ifndef THREEPP_VULKAN_WATER_OCEANLOD_HPP
#define THREEPP_VULKAN_WATER_OCEANLOD_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace threepp::water::lod {

    inline constexpr uint32_t kCells = 16, kSide = kCells + 1u, kPatchVertices = kSide * kSide;
    inline constexpr float kCameraK = 128.f;// a level of spacing s reaches kCameraK * s from the eye
    inline constexpr float kFocusK = 64.f;  // ... and kFocusK * s past a hull's radius
    inline constexpr float kMorphStart = 0.9f;
    inline constexpr float kHorizonSpacing = 16384.f;// the open sea's root cell: a 2^18 m root patch
    inline constexpr uint32_t kMaxFoci = 8;
    inline constexpr uint32_t kRtStride = 2;// the ray-tracing structure keeps every kRtStride-th line inside a patch
    // ... (every line of its border: rtPatch), save in the first kRtFineSlots
    // slots, which keep every line and hold the finest patches (round the
    // camera: some 270 of them from a low eye). There the traced water is the
    // drawn water: a hull or a post standing in it meets both at one waterline
    // (at kRtStride the traced surface lay a few centimetres over the drawn one
    // between its lines, and the strip of hull under it took no sky, sun or
    // bounce: a dark line along the waterline).
    inline constexpr uint32_t kRtFineSlots = 384;

    // The triangles of a patch traced at every `step`-th line: two a cell, and
    // one more for each border vertex between the lines (rtPatch).
    inline constexpr uint32_t rtPatchTriangles(uint32_t step) {
        const uint32_t cells = kCells / step;
        return cells * cells * 2u + 4u * (kCells - cells);
    }

    // The ray-tracing structure's triangles over the first `slots` slots.
    inline uint32_t rtTriangles(uint32_t slots) {
        const uint32_t fine = std::min(slots, kRtFineSlots);
        return fine * rtPatchTriangles(1u) + (slots - fine) * rtPatchTriangles(kRtStride);
    }

    // Appends the traced triangles of the patch whose first vertex is `base`:
    // cells `step` lines wide, wound as the drawn ones, (a, b, d), (b, c, d).
    // The BORDER keeps every line whatever the step, because the levels meet
    // without cracks only along all of them: a finer neighbour has a vertex
    // halfway along each of a coarser patch's cells, and a traced border that
    // skipped it left a sliver a ray went through (black dashes on the sea in
    // the path tracer, where the seabed showed). A cell on the border is a fan
    // over its rim, from a corner that touches no border.
    inline void rtPatch(uint32_t base, uint32_t step, std::vector<uint32_t>& out) {
        std::vector<uint32_t> rim;
        for (uint32_t j = 0; j < kCells; j += step) {
            for (uint32_t i = 0; i < kCells; i += step) {
                const uint32_t col[4] = {i, i, i + step, i + step};// a, b, c, d
                const uint32_t row[4] = {j, j + step, j + step, j};
                const bool border[4] = {i == 0u, j + step == kCells, i + step == kCells, j == 0u};// ab, bc, cd, da
                rim.clear();
                size_t apex = 0;
                for (uint32_t e = 0; e < 4u; ++e) {
                    if (!border[e] && !border[(e + 3u) & 3u]) apex = rim.size();
                    const uint32_t f = (e + 1u) & 3u;
                    const uint32_t points = border[e] ? step : 1u;
                    for (uint32_t k = 0; k < points; ++k) {
                        const uint32_t c = (col[e] * (step - k) + col[f] * k) / step;
                        const uint32_t r = (row[e] * (step - k) + row[f] * k) / step;
                        rim.push_back(base + r * kSide + c);
                    }
                }
                if (rim.size() == 4u) {
                    out.insert(out.end(), {rim[0], rim[1], rim[3], rim[1], rim[2], rim[3]});
                    continue;
                }
                for (size_t k = 1; k + 1u < rim.size(); ++k) {
                    out.insert(out.end(), {rim[apex], rim[(apex + k) % rim.size()], rim[(apex + k + 1u) % rim.size()]});
                }
            }
        }
    }

    struct Focus {
        float x = 0.f, z = 0.f;
        float radius = 0.f;    // m, held at the focus's finest spacing
        float minSpacing = 0.f;// the finest spacing it asks for
    };

    struct View {
        float eyeX = 0.f, eyeZ = 0.f, height = 0.f;// the eye in the mesh's frame, height over the rest plane
        float halfX = 0.f, halfZ = 0.f;              // the water's half extents; 0 = none
        float centerX = 0.f, centerZ = 0.f;          // ... round this point
        float finest = 0.25f;                        // m
        const Focus* foci = nullptr;
        uint32_t focusCount = 0;
    };

    struct Patch {
        float x = 0.f, z = 0.f;// the patch's corner (least x, least z)
        float spacing = 0.f;
    };

    // The root: its corner and cell spacing. A bounded water's root is the
    // least that holds it with its corner on its own lattice (the lattice
    // stays fixed while the water's centre does).
    inline void root(const View& v, float& x0, float& z0, float& spacing) {
        if (v.halfX > 0.f && v.halfZ > 0.f) {
            const float half = std::max(v.halfX, v.halfZ);
            spacing = std::max(v.finest, std::exp2(std::ceil(std::log2(2.f * half / float(kCells)))));
            for (int tries = 0;; ++tries) {
                const float width = float(kCells) * spacing;
                x0 = std::round(v.centerX / spacing) * spacing - 0.5f * width;
                z0 = std::round(v.centerZ / spacing) * spacing - 0.5f * width;
                if (tries == 8 || (x0 <= v.centerX - v.halfX && x0 + width >= v.centerX + v.halfX &&
                                   z0 <= v.centerZ - v.halfZ && z0 + width >= v.centerZ + v.halfZ)) break;
                spacing *= 2.f;
            }
        } else {
            spacing = kHorizonSpacing;
            const float width = float(kCells) * spacing;
            x0 = std::floor(v.eyeX / kHorizonSpacing) * kHorizonSpacing - 0.5f * width;
            z0 = std::floor(v.eyeZ / kHorizonSpacing) * kHorizonSpacing - 0.5f * width;
        }
    }

    // The normalised distance of the box [x, x + w] x [z, z + w] at a level of
    // spacing s (w = 0: a point).
    inline float norm(const View& v, float x, float z, float w, float s) {
        const float cx = std::clamp(v.eyeX, x, x + w) - v.eyeX;
        const float cz = std::clamp(v.eyeZ, z, z + w) - v.eyeZ;
        float n = std::sqrt(cx * cx + cz * cz + v.height * v.height) / (kCameraK * s);
        for (uint32_t f = 0; f < v.focusCount; ++f) {
            const Focus& fo = v.foci[f];
            if (s < fo.minSpacing * 0.999f) continue;
            const float fx = std::clamp(fo.x, x, x + w) - fo.x;
            const float fz = std::clamp(fo.z, z, z + w) - fo.z;
            n = std::min(n, std::max(std::sqrt(fx * fx + fz * fz) - fo.radius, 0.f) / (kFocusK * s));
        }
        return n;
    }

    // The patches to lay: the leaves of the quadtree within the water. When
    // they outnumber `slots`, the finest level goes until they fit.
    inline std::vector<Patch> select(View v, uint32_t slots) {
        std::vector<Patch> out;
        float x0, z0, s0;
        root(v, x0, z0, s0);
        const bool bounded = v.halfX > 0.f && v.halfZ > 0.f;
        auto visit = [&](auto&& self, float x, float z, float s) -> void {
            const float w = float(kCells) * s;
            if (bounded && (x > v.centerX + v.halfX || x + w < v.centerX - v.halfX ||
                            z > v.centerZ + v.halfZ || z + w < v.centerZ - v.halfZ)) return;
            const float c = 0.5f * s;
            if (c >= v.finest * 0.999f && norm(v, x, z, w, c) < 1.f) {
                const float h = 0.5f * w;
                self(self, x, z, c);
                self(self, x + h, z, c);
                self(self, x, z + h, c);
                self(self, x + h, z + h, c);
            } else {
                out.push_back({x, z, s});
            }
        };
        for (int tries = 0; tries < 12; ++tries) {
            out.clear();
            visit(visit, x0, z0, s0);
            if (out.size() <= slots) break;
            v.finest *= 2.f;
        }
        if (out.size() > slots) out.resize(slots);// (never with the slot counts Ocean::create makes)
        return out;
    }

}// namespace threepp::water::lod

#endif//THREEPP_VULKAN_WATER_OCEANLOD_HPP
