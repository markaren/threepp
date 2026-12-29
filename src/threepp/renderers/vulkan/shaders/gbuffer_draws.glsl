// The records of the G-buffer's draws and how their vertices are pulled, by device address: gbuffer_indirect.vert for
// each vertex, and gbuffer_triangle.glsl for the three corners of the triangle a pixel shows.
//
// Needs from the includer: GL_EXT_scalar_block_layout, GL_EXT_buffer_reference(2) and
// GL_EXT_shader_explicit_arithmetic_types_int64.

#ifndef GBUFFER_DRAWS_GLSL
#define GBUFFER_DRAWS_GLSL

layout(set = 0, binding = 1, scalar) readonly buffer MotionMatBuf {
    mat4 motionMat[];
};

// Bindless attribute buffers. `scalar` layout is required so vec3 reads
// pack tightly (no GLSL std140/std430 padding-to-vec4 surprises).
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer FloatBuf { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer UintBuf  { uint  v[]; };

struct DrawInfo {
    mat4     model;
    uint64_t posAddr;
    uint64_t nrmAddr;
    uint64_t uvAddr;
    uint64_t prevPosAddr;
    uint64_t indexAddr;        // 0 → non-indexed (gl_VertexIndex IS the vertex ID)
    uint64_t colorAddr;        // 0 → no per-vertex color (material.vertexColors off / geometry has no "color")
    uint64_t uv2Addr;          // 0 → no "uv2" (TEXCOORD_1); always float. vUv2 then repeats vUv
    uint     instanceCustomIndex;
    uint     flags;            // bits 0..7 render flags | bits 8..15 semantic class id
    uint     indexed;          // kDrawIndexed | the draw's phase (kDrawPhaseShift)
    float    polygonOffset;    // clip-z depth bias (reverse-Z: + = toward near = on top of coplanar geom)
    uint     stableId;         // stable per-object instance id (host-assigned; -> outIds.y)
    uint     packedAttrs;      // BlasRecord::packedMask — bit 0: nrmAddr is oct-snorm16x2
                               // (1 uint/vertex), bit 1: uvAddr is unorm16x2, bit 2:
                               // colorAddr is unorm8x4. 0 → all tightly-packed float.
};
layout(set = 0, binding = 4, scalar) readonly buffer DrawInfoBuf {
    DrawInfo draws[];
};

#include "vertex_fetch.glsl"// fetchNormal / fetchUv / fetchColor by device address, kPacked*
#include "sway_rows.glsl"   // the swaying instances' shear, by entry

#endif// GBUFFER_DRAWS_GLSL
