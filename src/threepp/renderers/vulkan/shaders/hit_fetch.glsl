// What a ray finds at a triangle hit: the interpolated UV, the interpolated
// world normal + UV, and a bindless material texture sampled there (at the
// finest mip, or over a footprint from hitUvFootprint). Shared by the
// deferred shade's reflection/GI/shadow paths and the probe update; until
// 2026-10-10 each had its copy.
//
// Needs from the includer: geometry_fetch.glsl, its `geoms[]` buffer, the
// bindless `albedoMaps[]` array, kMaxMaterialTextures (vulkan_shared.h) and
// GL_EXT_nonuniform_qualifier.

#ifndef HIT_FETCH_GLSL
#define HIT_FETCH_GLSL

// Interpolated UV at a hit (lean — UV only, for the alpha-tested shadow test).
// Mirrors fetchHit's index + barycentric interpolation.
vec2 fetchUvAt(int instIdx, int primId, vec2 bary) {
    const GeometryDesc g = geoms[instIdx];
    if (g.uvAddress == 0ul) return vec2(0.0);
    const uvec3 idx = gfetchTri(g, primId);
    // Packed-aware (unorm16x2 on packed static geometry — see packedAttrs).
    const vec2 u0 = gfetchUv(g, idx.x);
    const vec2 u1 = gfetchUv(g, idx.y);
    const vec2 u2 = gfetchUv(g, idx.z);
    return (1.0 - bary.x - bary.y) * u0 + bary.x * u1 + bary.y * u2;
}

// Interpolated world-space normal + UV at a reflection hit. Mirrors
// closest_hit's GeometryDesc + barycentric interpolation + world transform.
void fetchHit(int instIdx, int primId, vec2 bary, mat4x3 worldToObj,
              out vec3 Nworld, out vec2 uvOut) {
    const GeometryDesc g = geoms[instIdx];
    const uvec3 idx = gfetchTri(g, primId);
    const float w = 1.0 - bary.x - bary.y;

    // gfetch* honour GeometryDesc.flags' packed bits (oct-snorm16 normals / unorm16
    // uvs on packed static geometry, tightly-packed float otherwise).
    const vec3 n0 = gfetchNormal(g, idx.x);
    const vec3 n1 = gfetchNormal(g, idx.y);
    const vec3 n2 = gfetchNormal(g, idx.z);
    const vec3 nObj = normalize(w * n0 + bary.x * n1 + bary.y * n2);
    Nworld = normalize(transpose(mat3(worldToObj)) * nObj);
    // A vertex normal with no length, or a NaN in it, normalizes to NaN (one bad vertex of a skinned or dynamic
    // mesh reaches every triangle that shares it), and so does everything shaded with it: the triangle's own
    // normal stands in. A normal that normalizes properly is not touched.
    if (!(dot(Nworld, Nworld) > 0.5)) {
        PosBuf      pb = PosBuf(g.vertexAddress);
        const vec3  p0 = vec3(pb.p[idx.x * 3u], pb.p[idx.x * 3u + 1u], pb.p[idx.x * 3u + 2u]);
        const vec3  p1 = vec3(pb.p[idx.y * 3u], pb.p[idx.y * 3u + 1u], pb.p[idx.y * 3u + 2u]);
        const vec3  p2 = vec3(pb.p[idx.z * 3u], pb.p[idx.z * 3u + 1u], pb.p[idx.z * 3u + 2u]);
        Nworld = normalize(transpose(mat3(worldToObj)) * cross(p1 - p0, p2 - p0));
    }

    uvOut = vec2(0.0);
    if (g.uvAddress != 0ul) {
        const vec2 u0 = gfetchUv(g, idx.x);
        const vec2 u1 = gfetchUv(g, idx.y);
        const vec2 u2 = gfetchUv(g, idx.z);
        uvOut = w * u0 + bary.x * u1 + bary.y * u2;
    }
}

// The per-vertex colour at a hit (material.vertexColors), linear; (1,1,1) where the mesh or its material has none.
// It multiplies the albedo, as gbuffer.frag's vColor does.
vec3 fetchVertexColor(int instIdx, int primId, vec2 bary) {
    const GeometryDesc g = geoms[instIdx];
    if ((g.flags & kGeomFlagVertexColor) == 0u || g.colorAddress == 0ul) return vec3(1.0);
    const uvec3 idx = gfetchTri(g, primId);
    return (1.0 - bary.x - bary.y) * gfetchColor(g, idx.x) + bary.x * gfetchColor(g, idx.y) + bary.y * gfetchColor(g, idx.z);
}

// The world-space normal of the hit triangle itself (its winding's side): where a point lies against the surface.
// The interpolated normal can lean past the facet, and an offset by it can land on the wrong side.
// e1, e2: two of its edges, in the mesh's space.
vec3 fetchFacetNormal(int instIdx, int primId, mat4x3 worldToObj, out vec3 e1, out vec3 e2) {
    const GeometryDesc g   = geoms[instIdx];
    const uvec3        idx = gfetchTri(g, primId);
    PosBuf             P   = PosBuf(g.vertexAddress);
    const vec3 p0 = vec3(P.p[idx.x * 3u], P.p[idx.x * 3u + 1u], P.p[idx.x * 3u + 2u]);
    const vec3 p1 = vec3(P.p[idx.y * 3u], P.p[idx.y * 3u + 1u], P.p[idx.y * 3u + 2u]);
    const vec3 p2 = vec3(P.p[idx.z * 3u], P.p[idx.z * 3u + 1u], P.p[idx.z * 3u + 2u]);
    e1 = p1 - p0;
    e2 = p2 - p0;
    return normalize(transpose(mat3(worldToObj)) * cross(e1, e2));
}
vec3 fetchFacetNormal(int instIdx, int primId, mat4x3 worldToObj) {
    vec3 e1, e2;
    return fetchFacetNormal(instIdx, primId, worldToObj, e1, e2);
}

// A material texture's colour at a hit, filtered over the ray's footprint
// (hitUvFootprint). The alpha tests below stay on the finest mip: a cutout's
// outline is not this function's to change.
vec3 hitTex(int texIndex, mat3 uvXform, vec2 uv, vec3 fallback, vec2 duvA, vec2 duvB) {
    if (texIndex < 0) return fallback;
    const int  i = clamp(texIndex, 0, int(kMaxMaterialTextures) - 1);
    const mat2 J = mat2(uvXform);
    return fallback * textureGrad(albedoMaps[nonuniformEXT(i)], (uvXform * vec3(uv, 1.0)).xy, J * duvA, J * duvB).rgb;
}

// Sample a bindless material texture at a reflection-hit UV (compute has no
// derivatives → explicit mip 0). texIndex < 0 → return `fallback` unchanged.
vec3 hitTex(int texIndex, mat3 uvXform, vec2 uv, vec3 fallback) {
    if (texIndex < 0) return fallback;
    const int i = clamp(texIndex, 0, int(kMaxMaterialTextures) - 1);
    return fallback * textureLod(albedoMaps[nonuniformEXT(i)], (uvXform * vec3(uv, 1.0)).xy, 0.0).rgb;
}

// How much of a material's surface is there at a hit, 0..1: the alpha of its map times the green of its alphaMap, 1
// for one it does not have. What an alpha test holds against alphaCutoff and a blend weighs the texel by. At the
// finest mip: the queries run force-opaque or ask here, no any-hit has derivatives.
float alphaAt(int mapIndex, mat3 mapXform, int alphaIndex, mat3 alphaXform, vec2 uv) {
    float a = 1.0;
    if (mapIndex >= 0) {
        const int i = clamp(mapIndex, 0, int(kMaxMaterialTextures) - 1);
        a = textureLod(albedoMaps[nonuniformEXT(i)], (mapXform * vec3(uv, 1.0)).xy, 0.0).a;
    }
    if (alphaIndex >= 0) {
        const int i = clamp(alphaIndex, 0, int(kMaxMaterialTextures) - 1);
        a *= textureLod(albedoMaps[nonuniformEXT(i)], (alphaXform * vec3(uv, 1.0)).xy, 0.0).g;
    }
    return a;
}
#define materialAlphaAt(m, uv) alphaAt((m).albedoTexIndex, (m).uvTransform, (m).alphaTexIndex, (m).uvTransformAlpha, uv)

#endif// HIT_FETCH_GLSL
