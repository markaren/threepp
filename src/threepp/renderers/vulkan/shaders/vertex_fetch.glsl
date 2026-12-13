// Vertex attributes pulled by device address for the bindless G-buffer
// vertex stages (gbuffer_indirect.vert, particlefield_gbuf.vert,
// shadow_depth.vert), honouring DrawInfo.packedAttrs (kPacked*,
// vulkan_shared.h): oct-snorm16 normals, unorm16 uvs, unorm8 colours, uint16
// indices. Until 2026-10-10 the stages carried their own copies.
//
// Needs from the includer: the FloatBuf / UintBuf buffer references and
// the 64-bit integer types.

#ifndef VERTEX_FETCH_GLSL
#define VERTEX_FETCH_GLSL

#include "vulkan_shared.h"// kPacked*, the DrawInfo.packedAttrs bits

vec3 fetchVec3(uint64_t addr, uint i) {
    FloatBuf b = FloatBuf(addr);
    return vec3(b.v[i * 3u + 0u], b.v[i * 3u + 1u], b.v[i * 3u + 2u]);
}

vec2 fetchVec2(uint64_t addr, uint i) {
    FloatBuf b = FloatBuf(addr);
    return vec2(b.v[i * 2u + 0u], b.v[i * 2u + 1u]);
}

// Octahedral decode — MUST mirror probe_common.glsl's octDecode, gfetchOctDecode
// (geometry_fetch.glsl) and the CPU encoder in VulkanCoreGeometry.cpp, including
// the signNotZero convention.
vec3 octDecodeN(vec2 e) {
    vec3 v = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        const vec2 s = vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * s;
    }
    return normalize(v);
}

// Packed-aware fetches (DrawInfo.packedAttrs, which is BlasRecord::packedMask).
vec3 fetchNormal(uint64_t addr, uint packedAttrs, uint i) {
    if ((packedAttrs & kPackedNormal) != 0u) {
        return octDecodeN(unpackSnorm2x16(UintBuf(addr).v[i]));
    }
    return fetchVec3(addr, i);
}

vec2 fetchUv(uint64_t addr, uint packedAttrs, uint i) {
    if ((packedAttrs & kPackedUv) != 0u) {
        return unpackUnorm2x16(UintBuf(addr).v[i]);
    }
    return fetchVec2(addr, i);
}

vec3 fetchColor(uint64_t addr, uint packedAttrs, uint i) {
    if ((packedAttrs & kPackedColor) != 0u) {
        return unpackUnorm4x8(UintBuf(addr).v[i]).rgb;
    }
    return fetchVec3(addr, i);
}

// Whether a model matrix mirrors (a negative scale, on the mesh, a parent or
// the instance).
bool mirrors(mat4 m) {
    return dot(m[0].xyz, cross(m[1].xyz, m[2].xyz)) < 0.0;
}

// Which vertex of the draw to take for gl_VertexIndex `vi`. A mirrored matrix
// turns the winding of every triangle round, and the cull, the shadow maps and
// gl_FrontFacing all go by it: the second and third corner trade places, and
// the triangle faces the way it does unmirrored. `phase` is DrawInfo.indexed's.
uint windingVertex(uint vi, uint phase, bool mirrored) {
    if (!mirrored) return vi;
    const uint corner = (vi + 3u - phase) % 3u;
    return corner == 0u ? vi : (corner == 1u ? vi + 1u : vi - 1u);
}

// The vertex id behind gl_VertexIndex: through the index buffer (kPackedIndex16:
// two indices to a word), or the number itself where there is none.
uint fetchVertexId(uint64_t indexAddr, uint indexed, uint packedAttrs, uint vi, bool mirrored) {
    const uint k = windingVertex(vi, indexed >> kDrawPhaseShift, mirrored);
    if ((indexed & kDrawIndexed) == 0u) return k;
    if ((packedAttrs & kPackedIndex16) != 0u) {
        return (UintBuf(indexAddr).v[k >> 1u] >> ((k & 1u) << 4u)) & 0xFFFFu;
    }
    return UintBuf(indexAddr).v[k];
}

#endif// VERTEX_FETCH_GLSL
