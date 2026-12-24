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
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#if !defined(THREEPP_NO_SIMD) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#define THREEPP_OCEANLOD_SSE2
#include <emmintrin.h>
#endif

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
        uint64_t at = 0;// its place in the tree: the children taken from the root down, two bits each from the top
    };

    struct Root {
        float x = 0.f, z = 0.f, spacing = 0.f;
        bool operator==(const Root&) const = default;
    };

    // The root: its corner and cell spacing. A bounded water's root is the
    // least that holds it with its corner on its own lattice (the lattice
    // stays fixed while the water's centre does).
    inline Root root(const View& v) {
        float x0, z0, spacing;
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
        return {x0, z0, spacing};
    }

    // Which of `foci` (a bit each; the eye's is 1 << kMaxFoci) reach the box
    // [x, x + w] x [z, z + w] at a level of spacing s: those less than one reach
    // from it, kCameraK s for the eye and kFocusK s past its radius for a focus.
    inline uint32_t reaching(const View& v, uint32_t foci, float x, float z, float w, float s) {
        constexpr uint32_t kEye = 1u << kMaxFoci;
        uint32_t out = 0u;
        if (foci & kEye) {
            const float cx = std::clamp(v.eyeX, x, x + w) - v.eyeX;
            const float cz = std::clamp(v.eyeZ, z, z + w) - v.eyeZ;
            if (std::sqrt(cx * cx + cz * cz + v.height * v.height) / (kCameraK * s) < 1.f) out = kEye;
        }
        for (uint32_t bits = foci & (kEye - 1u); bits != 0u; bits &= bits - 1u) {
            const Focus& fo = v.foci[std::countr_zero(bits)];
            if (s < fo.minSpacing * 0.999f) continue;
            const float fx = std::clamp(fo.x, x, x + w) - fo.x;
            const float fz = std::clamp(fo.z, z, z + w) - fo.z;
            if (std::max(std::sqrt(fx * fx + fz * fz) - fo.radius, 0.f) / (kFocusK * s) < 1.f) out |= bits & (0u - bits);
        }
        return out;
    }

    // The selection without its finest level: the patches of it give way to
    // their parents, four (or fewer, at the water's edge) to one. What the
    // tree would be if it had stopped a level sooner, since a node's own split
    // depends on nothing below it. False: the root is all there is.
    inline bool dropFinest(const Root& top, std::vector<Patch>& out) {
        float finest = top.spacing;
        for (const Patch& p : out) finest = std::min(finest, p.spacing);
        if (!(finest < top.spacing)) return false;
        uint32_t shift = 64u;
        for (float s = top.spacing; s > finest; s *= 0.5f) shift -= 2u;
        const float w = float(kCells) * finest;
        size_t n = 0;
        for (Patch p : out) {
            if (p.spacing == finest) {
                const uint64_t child = (p.at >> shift) & 3u;
                p = {(child & 1u) ? p.x - w : p.x, (child & 2u) ? p.z - w : p.z, 2.f * finest, p.at & ~(uint64_t(3) << shift)};
                if (n > 0u && out[n - 1u].at == p.at && out[n - 1u].spacing == p.spacing) continue;
            }
            out[n++] = p;
        }
        out.resize(n);
        return true;
    }

    // The patches to lay, into `out`: the leaves of the quadtree within the
    // water, in rising order of Patch::at. When they outnumber `slots`, the
    // finest level goes until they fit. A focus that does not reach a node's
    // children reaches nothing below them (they are no nearer, and each level
    // reaches half as far), so it is asked about no more there: of a sea's
    // several hulls, a node far down answers to one or two.
    inline Root select(View v, uint32_t slots, std::vector<Patch>& out) {
        const Root top = root(v);
        const bool bounded = v.halfX > 0.f && v.halfZ > 0.f;
        auto visit = [&](auto&& self, float x, float z, float s, uint32_t foci, uint64_t at, uint32_t shift) -> void {
            const float w = float(kCells) * s;
            if (bounded && (x > v.centerX + v.halfX || x + w < v.centerX - v.halfX ||
                            z > v.centerZ + v.halfZ || z + w < v.centerZ - v.halfZ)) return;
            const float c = 0.5f * s;
            foci = c >= v.finest * 0.999f ? reaching(v, foci, x, z, w, c) : 0u;
            if (foci != 0u) {
                const float h = 0.5f * w;
                self(self, x, z, c, foci, at, shift - 2u);
                self(self, x + h, z, c, foci, at | (uint64_t(1) << shift), shift - 2u);
                self(self, x, z + h, c, foci, at | (uint64_t(2) << shift), shift - 2u);
                self(self, x + h, z + h, c, foci, at | (uint64_t(3) << shift), shift - 2u);
            } else {
                out.push_back({x, z, s, at});
            }
        };
        out.clear();
        visit(visit, top.x, top.z, top.spacing, (1u << kMaxFoci) | ((1u << v.focusCount) - 1u), 0u, 62u);
        while (out.size() > slots && dropFinest(top, out)) {}
        return top;
    }

    // Patch::at of `p` under another root (the open sea's moves with the eye,
    // 16 km at a time). False: p is no node of that tree.
    inline bool placeUnder(const Root& top, Patch& p) {
        float x = top.x, z = top.z, s = top.spacing;
        const float w0 = float(kCells) * s;
        if (!(p.x >= x && p.x < x + w0 && p.z >= z && p.z < z + w0)) return false;
        uint64_t at = 0u;
        for (uint32_t shift = 62u; s > p.spacing && shift < 64u; shift -= 2u) {
            const float h = 0.5f * float(kCells) * s;
            uint64_t child = 0u;
            if (p.x >= x + h) child |= 1u, x += h;
            if (p.z >= z + h) child |= 2u, z += h;
            at |= child << shift;
            s *= 0.5f;
        }
        p.at = at;
        return s == p.spacing && x == p.x && z == p.z;
    }

    // Points in the plane and the nearest of them to another: the first of
    // several as near.
    struct PlanePoints {
        std::vector<float> x, z;
        void clear() { x.clear(), z.clear(); }
        void add(float px, float pz) { x.push_back(px), z.push_back(pz); }
        // The last one takes i's place.
        void remove(size_t i) {
            x[i] = x.back(), z[i] = z.back();
            x.pop_back(), z.pop_back();
        }
        [[nodiscard]] size_t size() const { return x.size(); }
        [[nodiscard]] size_t nearest(float cx, float cz) const {
            const size_t n = x.size();
            size_t best = 0, q = 0;
            float bestD = std::numeric_limits<float>::infinity();
#ifdef THREEPP_OCEANLOD_SSE2
            const __m128 px = _mm_set1_ps(cx), pz = _mm_set1_ps(cz);
            __m128 least = _mm_set1_ps(bestD);
            for (; q + 4u <= n; q += 4u) {
                const __m128 dx = _mm_sub_ps(_mm_loadu_ps(x.data() + q), px);
                const __m128 dz = _mm_sub_ps(_mm_loadu_ps(z.data() + q), pz);
                const __m128 d = _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dz, dz));
                if (_mm_movemask_ps(_mm_cmplt_ps(d, least)) == 0) continue;
                alignas(16) float four[4];
                _mm_store_ps(four, d);
                for (size_t k = 0; k < 4u; ++k)
                    if (four[k] < bestD) bestD = four[k], best = q + k;
                least = _mm_set1_ps(bestD);
            }
#endif
            for (; q < n; ++q) {
                const float dx = x[q] - cx, dz = z[q] - cz;
                const float d = dx * dx + dz * dz;
                if (d < bestD) bestD = d, best = q;
            }
            return best;
        }
    };

}// namespace threepp::water::lod

#endif//THREEPP_VULKAN_WATER_OCEANLOD_HPP
