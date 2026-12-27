#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_scalar_block_layout    : require
#extension GL_EXT_buffer_reference       : require
#extension GL_EXT_buffer_reference2      : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// The G-buffer pass's vertex shader. No fixed-function vertex input
// bindings: it pulls from per-mesh buffer device addresses, so the whole
// G-buffer pass can ship as 1–3 vkCmdDrawIndirect calls
// (one per cull mode) instead of N vkCmdDrawIndexed calls. That cuts the
// GPU command-processor overhead from ~15 µs/draw × N down to a near-fixed
// cost regardless of mesh count — see the perf notes around
// recordRasterGbufPass.
//
// Per-draw data (model matrix + buffer addresses + flags) is read from
// the binding-4 DrawInfo SSBO. The global DrawInfo index for each draw
// is encoded into VkDrawIndirectCommand.firstInstance, surfaced here as
// gl_InstanceIndex (since each draw runs exactly one instance, gl_-
// InstanceIndex == firstInstance throughout the draw). gl_VertexIndex
// runs 0..vertexCount-1; for indexed meshes we fetch the real vertex ID
// from the bindless index buffer manually so the pipeline can declare
// zero vertex input bindings.

// CLUSTER_MODE (a define: a second compile of this file, the cluster pipelines' vertex stage; every other pipeline
// has the module without it, which says nothing of push constants): the draw's indices are a compacted triangle list
// written by cluster_expand.comp (ClusterPass) instead of one record's index range. An index names a cluster, whose entry
// in the visible list has the DrawInfo record and where the vertex ids are, and one of its corners (cluster_lists.glsl);
// from there on the shader is the one it always was, so the two paths cannot differ by contraction of the same math.
#ifdef CLUSTER_MODE
#include "cluster_lists.glsl"
layout(push_constant, scalar) uniform ClusterPc {
    uint64_t visibleAddr;
} clusterPc;
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer VisibleBuf { uvec4 c[]; };
#endif

#include "raster_camera_ubo.glsl"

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

layout(location = 0) out vec3 vWorldNormal;
layout(location = 1) out vec4 vCurrClipUnjit;
layout(location = 2) out vec4 vPrevClip;
layout(location = 3) flat out uint vInstanceIdx;
layout(location = 4) flat out uint vFlags;
layout(location = 5) out vec2 vUv;
layout(location = 6) out vec3 vWorldPos;
layout(location = 7) out vec3 vColor;// per-vertex color (vec3(1) when no "color" / vertexColors off)
layout(location = 8) flat out uint vStableId;// stable per-object id -> outIds.y
// Per-particle identity -> outIds.w. Zero here: only particlefield_gbuf.vert
// draws particles. Declared because gbuffer.frag is shared between the two.
layout(location = 9) flat out uint vParticleId;
// Second UV set ("uv2", glTF TEXCOORD_1), for the aoMap as three.js samples
// it: uv2 where the geometry has one, uv otherwise.
layout(location = 10) out vec2 vUv2;

#include "vertex_fetch.glsl"// fetchNormal / fetchUv / fetchColor by device address, kPacked*
#include "sway_rows.glsl"   // the swaying instances' shear, by entry

void main() {
#ifdef CLUSTER_MODE
    const uvec4 cluster = VisibleBuf(clusterPc.visibleAddr).c[indexPlace(uint(gl_VertexIndex), uint(gl_InstanceIndex))];
    UintBuf clusterIds = UintBuf(entryIds(cluster));
    const uint corner = indexCorner(uint(gl_VertexIndex));
    const DrawInfo d = draws[cluster.x];
#else
    const DrawInfo d = draws[gl_InstanceIndex];
#endif

    // Indexed meshes: gl_VertexIndex is the index-buffer cursor (0..indexCount-1);
    // resolve to the real vertex ID by reading from the bindless index buffer.
    // Non-indexed: gl_VertexIndex IS the vertex ID directly.
    const bool mirrored = mirrors(d.model);
#ifdef CLUSTER_MODE
    const uint vid = clusterIds.v[corner];// a mirrored triangle's corners have traded places already (cluster_expand.comp)
#else
    const uint vid = fetchVertexId(d.indexAddr, d.indexed, d.packedAttrs, uint(gl_VertexIndex), mirrored);
#endif

    const vec3 inPos    = fetchVec3(d.posAddr, vid);// positions are always float
    // Without normals: zeros, for which gbuffer.frag takes the triangle's own.
    const vec3 inNormal = (d.nrmAddr != 0ul) ? fetchNormal(d.nrmAddr, d.packedAttrs, vid) : vec3(0.0);
    const vec2 inUv     = (d.uvAddr  != 0ul) ? fetchUv(d.uvAddr, d.packedAttrs, vid) : vec2(0.0);
    // prevPos: for static meshes the host sets prevPosAddr == posAddr so this
    // collapses to motionMat-only motion; skinned / displaced meshes have
    // their own prev-pose buffer captured at the end of the previous frame.
    const vec3 inPrevPos = fetchVec3(d.prevPosAddr != 0ul ? d.prevPosAddr : d.posAddr, vid);

    vec4 worldPos     = d.model * vec4(inPos,     1.0);
    vec4 prevWorldPos = motionMat[d.instanceCustomIndex] * d.model * vec4(inPrevPos, 1.0);

    // Cofactor = det·(inverse-transpose): correct normals under non-uniform
    // scale, normalize-safe, no per-vertex inverse. Its sign is the
    // determinant's: a mirrored one points inwards.
    const mat3 nm = mat3(d.model);
    vWorldNormal = mat3(cross(nm[1], nm[2]), cross(nm[2], nm[0]), cross(nm[0], nm[1])) * inNormal;
    if (mirrored) vWorldNormal = -vWorldNormal;

    // A swaying instance leans about its foot, now and as it did last frame;
    // the last frame's foot is the base's motion applied to this one.
    SwayRow sway;
    if (swayOf(d.instanceCustomIndex, sway)) {
        worldPos.xyz = swayPoint(worldPos.xyz, sway.foot.y, sway.shear.xy);
        const float prevFootY = (motionMat[d.instanceCustomIndex] * vec4(sway.foot.xyz, 1.0)).y;
        prevWorldPos.xyz = swayPoint(prevWorldPos.xyz, prevFootY, sway.shear.zw);
        vWorldNormal = swayNormal(vWorldNormal, sway.shear.xy);
    }

    vCurrClipUnjit = cam.currVPunjittered * worldPos;
    vPrevClip      = cam.prevVP           * prevWorldPos;
    vInstanceIdx   = d.instanceCustomIndex;
    vFlags         = d.flags;// render flags in bits 0..7 | class id in bits 8..15
    vStableId      = d.stableId;
    vParticleId    = 0u;
    vUv            = inUv;
    vUv2           = (d.uv2Addr != 0ul) ? fetchVec2(d.uv2Addr, vid) : inUv;
    if ((d.packedAttrs & kDrawRestUv) != 0u) {
        vUv  = unpackHalf2x16(UintBuf(d.uvAddr).v[2u * vid]);
        vUv2 = unpackHalf2x16(UintBuf(d.uvAddr).v[2u * vid + 1u]);
    }
    vWorldPos      = worldPos.xyz;
    // Per-vertex color (material.vertexColors). gbuffer.frag multiplies albedo
    // by this; white when the mesh has no "color" attribute so the multiply is
    // a no-op. Linear working space — matches the material albedo.
    vColor         = (d.colorAddr != 0ul) ? fetchColor(d.colorAddr, d.packedAttrs, vid) : vec3(1.0);
    // The triangle view (VulkanRenderer::setTriangleView): one colour per drawn triangle. The three corners of a
    // triangle must come to the same one: a cluster's triangle goes by its record and all three vertex ids (its place in the
    // lists changes from frame to frame; its vertices are its own while the view is on), any other draw numbers its
    // triangles by gl_VertexIndex / 3.
    if ((uint(cam.prevJitter.z + 0.5) & 2u) != 0u) {
#ifdef CLUSTER_MODE
        const uint firstId = corner - corner % 3u;
        uint h = cluster.x * 0x8da6b343u ^ clusterIds.v[firstId] * 0xd8163841u ^ clusterIds.v[firstId + 1u] * 0xcb1ab31fu ^
                 clusterIds.v[firstId + 2u] * 0x165667b1u;
#else
        uint h = uint(gl_InstanceIndex) * 0x8da6b343u ^ (uint(gl_VertexIndex) / 3u) * 0xd8163841u;
#endif
        h ^= h >> 16; h *= 0x7feb352du;
        h ^= h >> 15; h *= 0x846ca68bu;
        h ^= h >> 16;
        // a hue wheel at a fixed lightness, linear: bright enough to read in shadow, never white
        const float hue = float(h & 0xffffu) / 65536.0;
        const vec3 rgb = clamp(abs(fract(vec3(hue) + vec3(0.0, 2.0, 1.0) / 3.0) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
        vColor = mix(vec3(0.06), rgb * (0.5 + 0.3 * float((h >> 16) & 0xffu) / 255.0), 0.9);
    }

    gl_Position    = cam.currVPjittered * worldPos;
    // The water's mirror view (no ray query) clips what lies under the
    // water plane; every other view's plane is zero and keeps all.
    gl_ClipDistance[0] = dot(cam.clipPlane, worldPos);
    // Per-mesh polygon offset (decals): bias clip-z so the fragment's NDC depth
    // shifts toward NEAR (reverse-Z) → wins the depth test against coplanar
    // geometry and renders on top, no z-fighting. 0 for normal meshes.
    gl_Position.z += d.polygonOffset * gl_Position.w;
    gl_Position.y  = -gl_Position.y;
}
