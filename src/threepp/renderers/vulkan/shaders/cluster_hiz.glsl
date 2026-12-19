// Virtualized geometry: is a cluster hidden by what a depth pyramid holds? (cluster_cull.comp against the pyramid the
// last frame left, cluster_recheck.comp against this frame's; HiZPyramid, hiz_build.comp.)
//
// The pyramid is reverse-Z (larger = closer) and each texel holds the FARTHEST depth under it, so a sphere whose closest
// point lies behind every texel its outline touches is hidden. Everything here errs toward "not hidden": a cluster drawn
// for nothing costs its triangles, one left out wrongly is a hole.

#ifndef THREEPP_CLUSTER_HIZ_GLSL
#define THREEPP_CLUSTER_HIZ_GLSL

// ClusterPass::HizView, 112 B: the camera a pyramid was drawn with, the sub-pixel jitter included.
struct HizView {
    mat4 view; // world to view space (the eye looks along -z)
    vec4 proj; // xy: the projection's scale, zw: its offset in NDC
    vec4 depth;// x, y: clip z = x * view z + y; z: 1 for an orthographic camera; w: 1 = there is a pyramid
    vec4 size; // xy: level 0 in texels, z: levels
};

// The sphere: its centre in the world, its radius, and the depth a polygon offset brings its mesh nearer by.
bool clusterHidden(sampler2D pyramid, HizView h, vec3 centre, float radius, float nearer) {
    if (h.depth.w == 0.0) return false;
    const vec3  v = (h.view * vec4(centre, 1.0)).xyz;
    const float r = radius * 1.001;
    vec2  a, b;   // the outline's bounds in NDC
    float closest;// the sphere's closest point, as a depth
    if (h.depth.z != 0.0) {
        a       = (v.xy - r) * h.proj.xy + h.proj.zw;
        b       = (v.xy + r) * h.proj.xy + h.proj.zw;
        closest = (v.z + r) * h.depth.x + h.depth.y;
    } else {
        // Seen along an axis the sphere is a circle, and the two lines from the eye that touch it have the slopes below.
        const float d   = -v.z;
        const float den = d * d - r * r;
        if (d <= r || den <= 1e-12 * d * d) return false;// the eye is in it, or beside it
        const vec2 root = r * sqrt(max(v.xy * v.xy + den, vec2(0.0)));
        a       = (v.xy * d - root) / den * h.proj.xy + h.proj.zw;
        b       = (v.xy * d + root) / den * h.proj.xy + h.proj.zw;
        closest = (h.depth.y - (d - r) * h.depth.x) / (d - r);
    }
    closest += max(nearer, 0.0);
    if (!(closest < 1.0)) return false;// through the near plane

    const vec2 lo = min(a, b), hi = max(a, b);
    if (lo.x > 1.0 || hi.x < -1.0 || lo.y > 1.0 || hi.y < -1.0) return false;// the pyramid says nothing about it
    // NDC is y up, texels y down (occl_cull.comp); a hundredth of a texel for the arithmetic
    const vec2 size = h.size.xy;
    const vec2 pLo  = clamp(vec2(lo.x * 0.5 + 0.5, 0.5 - hi.y * 0.5) * size - 0.01, vec2(0.0), size);
    const vec2 pHi  = clamp(vec2(hi.x * 0.5 + 0.5, 0.5 - lo.y * 0.5) * size + 0.01, vec2(0.0), size);

    // The level where the outline is at most a texel across, so it touches at most two each way.
    const float span  = max(pHi.x - pLo.x, pHi.y - pLo.y);
    const int   level = clamp(int(ceil(log2(max(span, 1.0)))), 0, int(h.size.z) - 1);
    const ivec2 last  = max(ivec2(size) >> level, ivec2(1)) - 1;
    const ivec2 t0    = min(ivec2(pLo) >> level, last), t1 = min(ivec2(pHi) >> level, last);
    const float farthest = min(min(texelFetch(pyramid, t0, level).x, texelFetch(pyramid, t1, level).x),
                               min(texelFetch(pyramid, ivec2(t0.x, t1.y), level).x, texelFetch(pyramid, ivec2(t1.x, t0.y), level).x));
    return closest < farthest;
}

#endif// THREEPP_CLUSTER_HIZ_GLSL
