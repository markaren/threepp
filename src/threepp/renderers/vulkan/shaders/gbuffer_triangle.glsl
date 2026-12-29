// The surface a pixel shows, from the triangle the visibility pass left there (gbuffer.frag under VIS_RESOLVE): what the
// rasterizer hands the ordinary program as interpolated inputs and quad derivatives, worked out from the triangle's three
// corners instead.
//
// findTriangle() fills the names of the inputs, and beside them how the position, the uvs and the normal change from this
// pixel to the next one to the right and the next one down. The change is the triangle's own at the pixel, not the
// difference to a neighbour, so it needs none.

#ifndef GBUFFER_TRIANGLE_GLSL
#define GBUFFER_TRIANGLE_GLSL

#include "gbuffer_draws.glsl"
#include "cluster_lists.glsl"

layout(set = 1, binding = 0) uniform usampler2D visTriangles;// gbuffer_vis.frag's
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer VisibleBuf { uvec4 c[]; };
layout(push_constant, scalar) uniform ResolvePc {
    uint64_t visibleAddr;// the visible clusters' list
    vec2     ndcPerPixel;// 2 / the size of the picture drawn
} resolvePc;

vec3 vWorldNormal;
vec4 vCurrClipUnjit;
vec4 vPrevClip;
uint vInstanceIdx;
uint vFlags;
vec2 vUv;
vec3 vWorldPos;
vec3 vColor;
uint vStableId;
uint vParticleId;
vec2 vUv2;

bool triangleFront;
vec3 posDx, posDy, normalDx, normalDy;
vec2 uvDx, uvDy, uv2Dx, uv2Dy;

vec3 blend3(vec3 w, vec3 a, vec3 b, vec3 c) { return w.x * a + w.y * b + w.z * c; }
vec2 blend2(vec3 w, vec2 a, vec2 b, vec2 c) { return w.x * a + w.y * b + w.z * c; }

// False: nothing was drawn here.
bool findTriangle() {
    const uvec2 seen = texelFetch(visTriangles, ivec2(gl_FragCoord.xy), 0).xy;
    if (seen.x == 0u) return false;

    const bool  ofCluster = (seen.x & kVisCluster) != 0u;
    const uint  place     = (seen.x & ~kVisCluster) - 1u;
    uvec4       cluster   = uvec4(0u);
    if (ofCluster) cluster = VisibleBuf(resolvePc.visibleAddr).c[place];
    const DrawInfo d        = draws[ofCluster ? cluster.x : place];
    const bool     mirrored = mirrors(d.model);

    uvec3 vid;
    if (ofCluster) {
        UintBuf ids = UintBuf(entryIds(cluster));
        for (uint k = 0u; k < 3u; ++k) vid[k] = ids.v[seen.y >> 9u * k & 511u];// (a mirrored one's are turned already)
    } else {
        for (uint k = 0u; k < 3u; ++k) vid[k] = fetchVertexId(d.indexAddr, d.indexed, d.packedAttrs, seen.y + k, mirrored);
    }

    // ── Where on the triangle ───────────────────────────────────────────────
    // The corners as gbuffer_indirect.vert places them.
    const vec3 p0 = fetchVec3(d.posAddr, vid.x), p1 = fetchVec3(d.posAddr, vid.y), p2 = fetchVec3(d.posAddr, vid.z);
    vec3       w0 = (d.model * vec4(p0, 1.0)).xyz, w1 = (d.model * vec4(p1, 1.0)).xyz, w2 = (d.model * vec4(p2, 1.0)).xyz;
    SwayRow    sway;
    const bool sways = swayOf(d.instanceCustomIndex, sway);
    if (sways) {
        w0 = swayPoint(w0, sway.foot.y, sway.shear.xy);
        w1 = swayPoint(w1, sway.foot.y, sway.shear.xy);
        w2 = swayPoint(w2, sway.foot.y, sway.shear.xy);
    }
    const vec3 c0 = (cam.currVPjittered * vec4(w0, 1.0)).xyw;
    const vec3 c1 = (cam.currVPjittered * vec4(w1, 1.0)).xyw;
    const vec3 c2 = (cam.currVPjittered * vec4(w2, 1.0)).xyw;
    // The pixel in the clip space's x and y, which runs up (the vertex shader turns it over last). A point of the triangle
    // is under it where the corners, less the pixel times their w, weigh out to nothing: so the weights go as the areas
    // of the triangles between two of them and the pixel, whatever side of the eye a corner is on.
    const vec2 q  = vec2(gl_FragCoord.x * resolvePc.ndcPerPixel.x - 1.0, 1.0 - gl_FragCoord.y * resolvePc.ndcPerPixel.y);
    const vec2 v0 = c0.xy - q * c0.z, v1 = c1.xy - q * c1.z, v2 = c2.xy - q * c2.z;
    const vec3 area = vec3(v1.x * v2.y - v1.y * v2.x, v2.x * v0.y - v2.y * v0.x, v0.x * v1.y - v0.y * v1.x);
    const float whole = area.x + area.y + area.z;
    const float inv   = abs(whole) > 1e-30 ? 1.0 / whole : 0.0;
    triangleFront     = whole >= 0.0;
    const vec3 unclamped = area * inv;
    // The areas change evenly over the picture; so the weights' change follows from theirs and the sum's.
    const vec3 areaDx = vec3(c2.z * v1.y - c1.z * v2.y, c0.z * v2.y - c2.z * v0.y, c1.z * v0.y - c0.z * v1.y) * resolvePc.ndcPerPixel.x;
    const vec3 areaDy = vec3(c2.z * v1.x - c1.z * v2.x, c0.z * v2.x - c2.z * v0.x, c1.z * v0.x - c0.z * v1.x) * resolvePc.ndcPerPixel.y;
    const vec3 wDx = (areaDx - unclamped * (areaDx.x + areaDx.y + areaDx.z)) * inv;
    const vec3 wDy = (areaDy - unclamped * (areaDy.x + areaDy.y + areaDy.z)) * inv;
    // The rasterizer rounds the corners to its own grid: a pixel just outside the triangle takes its edge.
    vec3 w = max(unclamped, vec3(0.0));
    w = inv != 0.0 ? w / (w.x + w.y + w.z) : vec3(1.0, 0.0, 0.0);

    // ── What it is made of ──────────────────────────────────────────────────
    // The point and where it was last frame by the same steps, on the numbers of the same buffers where the shape is
    // still, so that what stands still has no motion at all.
    const uint64_t prevAddr = d.prevPosAddr != 0ul ? d.prevPosAddr : d.posAddr;
    const vec3 l0 = fetchVec3(prevAddr, vid.x), l1 = fetchVec3(prevAddr, vid.y), l2 = fetchVec3(prevAddr, vid.z);
    precise const vec3 here = w.x * p0 + w.y * p1 + w.z * p2;
    precise const vec3 was  = w.x * l0 + w.y * l1 + w.z * l2;
    precise vec4 worldPos     = d.model * vec4(here, 1.0);
    precise vec4 prevWorldPos = motionMat[d.instanceCustomIndex] * d.model * vec4(was, 1.0);
    if (sways) {
        worldPos.xyz = swayPoint(worldPos.xyz, sway.foot.y, sway.shear.xy);
        const float prevFootY = (motionMat[d.instanceCustomIndex] * vec4(sway.foot.xyz, 1.0)).y;
        prevWorldPos.xyz = swayPoint(prevWorldPos.xyz, prevFootY, sway.shear.zw);
    }
    precise const vec4 currClip = cam.currVPunjittered * worldPos;
    precise const vec4 prevClip = cam.prevVP * prevWorldPos;
    vCurrClipUnjit = currClip;
    vPrevClip      = prevClip;
    vWorldPos      = worldPos.xyz;
    posDx = wDx.y * (w1 - w0) + wDx.z * (w2 - w0);// (the three changes add up to nothing)
    posDy = wDy.y * (w1 - w0) + wDy.z * (w2 - w0);

    vWorldNormal = normalDx = normalDy = vec3(0.0);
    if (d.nrmAddr != 0ul) {
        const mat3  m  = mat3(d.model);
        const mat3  nm = mat3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])) * (mirrored ? -1.0 : 1.0);
        const vec3  n0 = fetchNormal(d.nrmAddr, d.packedAttrs, vid.x);
        const vec3  n1 = fetchNormal(d.nrmAddr, d.packedAttrs, vid.y);
        const vec3  n2 = fetchNormal(d.nrmAddr, d.packedAttrs, vid.z);
        vWorldNormal = nm * blend3(w, n0, n1, n2);
        normalDx     = nm * blend3(wDx, n0, n1, n2);
        normalDy     = nm * blend3(wDy, n0, n1, n2);
        if (sways) {
            vWorldNormal = swayNormal(vWorldNormal, sway.shear.xy);
            normalDx     = swayNormal(normalDx, sway.shear.xy);
            normalDy     = swayNormal(normalDy, sway.shear.xy);
        }
    }

    vUv = uvDx = uvDy = vec2(0.0);
    vec2 a = vec2(0.0), b = vec2(0.0), c = vec2(0.0);
    const bool rest = (d.packedAttrs & kDrawRestUv) != 0u;
    if (rest) {
        a = unpackHalf2x16(UintBuf(d.uvAddr).v[2u * vid.x]);
        b = unpackHalf2x16(UintBuf(d.uvAddr).v[2u * vid.y]);
        c = unpackHalf2x16(UintBuf(d.uvAddr).v[2u * vid.z]);
    } else if (d.uvAddr != 0ul) {
        a = fetchUv(d.uvAddr, d.packedAttrs, vid.x);
        b = fetchUv(d.uvAddr, d.packedAttrs, vid.y);
        c = fetchUv(d.uvAddr, d.packedAttrs, vid.z);
    }
    vUv  = blend2(w, a, b, c);
    uvDx = blend2(wDx, a, b, c);
    uvDy = blend2(wDy, a, b, c);
    vUv2 = vUv; uv2Dx = uvDx; uv2Dy = uvDy;
    if (rest || d.uv2Addr != 0ul) {
        if (rest) {
            a = unpackHalf2x16(UintBuf(d.uvAddr).v[2u * vid.x + 1u]);
            b = unpackHalf2x16(UintBuf(d.uvAddr).v[2u * vid.y + 1u]);
            c = unpackHalf2x16(UintBuf(d.uvAddr).v[2u * vid.z + 1u]);
        } else {
            a = fetchVec2(d.uv2Addr, vid.x);
            b = fetchVec2(d.uv2Addr, vid.y);
            c = fetchVec2(d.uv2Addr, vid.z);
        }
        vUv2  = blend2(w, a, b, c);
        uv2Dx = blend2(wDx, a, b, c);
        uv2Dy = blend2(wDy, a, b, c);
    }

    vColor = vec3(1.0);
    if (d.colorAddr != 0ul)
        vColor = blend3(w, fetchColor(d.colorAddr, d.packedAttrs, vid.x), fetchColor(d.colorAddr, d.packedAttrs, vid.y),
                        fetchColor(d.colorAddr, d.packedAttrs, vid.z));

    vInstanceIdx = d.instanceCustomIndex;
    vFlags       = d.flags;
    vStableId    = d.stableId;
    vParticleId  = 0u;
    return true;
}

#endif// GBUFFER_TRIANGLE_GLSL
