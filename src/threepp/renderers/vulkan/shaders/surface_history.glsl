// Where this pixel's surface was last frame, and which texels of last frame's
// images hold ITS history. The one test behind every temporal channel of the
// deferred shade: the GI, the direct-shadow ratio, the reflections, and the ray
// counts that follow from how much history a pixel has. Each used to ask the
// question itself, with its own thresholds, and the answers disagreed.
//
// The reprojected position falls between texels, so the history is read from the
// 2x2 texels round it, weighted by distance, and only from those that hold the
// same surface. A read that snaps to the nearest texel instead lands on a
// neighbour a fraction of a pixel off, and under a slow camera the running mean
// takes in another such step every frame.
//
// A texel holds the same surface when
//   - its depth is the one this surface had last frame (motion .ba), within 10 %
//     of the view distance. Depth is the main test;
//   - its normal agrees. Two cones, as the channels need them: kHistWide (90
//     degrees) for the GI, whose signal is smooth and whose surfaces can be
//     foliage or detail-normal terrain, where the jitter turns the normal past 45
//     degrees every frame; kHistNarrow (45 degrees) for shadows and reflections.
//     A double-sided surface is compared either way round: the raster turns its
//     normal to the viewer, so on cutout foliage the sign flips from frame to
//     frame;
//   - it is the same object (ids .y, stable across the draw list), wherever the
//     two could have moved against each other: that texel's object was moving, or
//     the camera has travelled. The depth test is relative, so it passes a car
//     over the road behind it or a foot over a floor; the id does not. At rest a
//     neighbouring object is let through, so the seams between terrain tiles keep
//     their history.
// Last frame's sky holds no surface.
//
// Where the 2x2 holds none of it, the nearest match in the 3x3 stands in for the
// wide cone (kHistFar): the jitter puts an edge pixel on either side of the edge
// from frame to frame, and its surface is then one texel over.
//
// Needs, before the include: cam, pc, flagOn, gbufMotionTex, gbufNormalPrevTex,
// gbufDepthPrevTex, gbufIdsPrevTex, instance_flags.glsl, motion_prev_depth.glsl
// and pane_uv.glsl.

#ifndef THREEPP_SURFACE_HISTORY_GLSL
#define THREEPP_SURFACE_HISTORY_GLSL

const uint kHistWide   = 0u;// shifts into SurfHistory::taps
const uint kHistNarrow = 4u;
const uint kHistFar    = 256u;

// Packed: it stays live across the whole shade, rays and all.
struct SurfHistory {
    uint  texel; // the 2x2's low corner, one added to each axis: x | y << 16
    uint  frac;  // the position inside it, packUnorm2x16
    uint  taps;  // bits 0-3 the texels kHistWide takes, 4-7 kHistNarrow, 8 kHistFar
    float motion;// length of the surface's screen motion since last frame (NDC)
};

SurfHistory noSurfHistory() { return SurfHistory(0u, 0u, 0u, 0.0); }

float histViewZ(vec2 ndc, float depth) {
    const vec4 h = cam.projInverse * vec4(ndc, depth, 1.0);
    return h.z / h.w;
}

// Does last frame's texel tp hold the surface? 0 no, 1 within the wide cone,
// 3 within the narrow one too.
uint histSameSurface(ivec2 tp, vec3 N, uvec4 ids, vec2 prevNdc, float surfZ) {
    const uvec4 pid = texelFetch(gbufIdsPrevTex, tp, 0);
    if (pid.x == 0u) return 0u;
    if (pid.y != ids.y && (ifMoving(pid.z) || pc.camDelta > 0.001)) return 0u;
    const float texZ = histViewZ(prevNdc, texelFetch(gbufDepthPrevTex, tp, 0).x);
    if (!(abs(surfZ - texZ) <= 0.1 * max(abs(surfZ), 1e-3))) return 0u;
    const vec3 pn = texelFetch(gbufNormalPrevTex, tp, 0).xyz * 2.0 - 1.0;
    if (dot(pn, pn) < 1e-6) return 0u;
    float nd = dot(N, normalize(pn));
    if (ifDoubleSided(ids.z)) nd = abs(nd);
    return nd > 0.7 ? 3u : (nd > 0.0 ? 1u : 0u);
}

// ids: the pixel's own ids texel.
SurfHistory surfaceHistory(vec2 uv, vec3 N, uvec4 ids) {
    const vec4  mot     = texture(gbufMotionTex, paneToPhys(gbufMotionTex, uv));
    SurfHistory h       = SurfHistory(0u, 0u, 0u, length(mot.rg));
    // The histories were cleared since the previous frame (flags bit 13): the
    // previous G-buffer belongs to a frame they never saw.
    if (flagOn(8192u)) return h;
    const vec2  prevNdc = vec2(uv.x * 2.0 - 1.0, -(uv.y * 2.0 - 1.0)) + mot.rg;
    const vec2  prevUv  = vec2(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
    if (!(all(greaterThanEqual(prevUv, vec2(0.0))) && all(lessThanEqual(prevUv, vec2(1.0))))) return h;

    const ivec2 mx    = ivec2(int(pc.width), int(pc.height)) - 1;
    const float surfZ = histViewZ(prevNdc, motionPrevDepth(mot));
    vec2        pos   = prevUv * vec2(mx + 1) - 0.5;
    // On a texel to within what a filtering unit resolves is on it: a still
    // pixel reads its own history alone, unchanged by rounding.
    const vec2  onto  = round(pos);
    pos = mix(pos, onto, lessThan(abs(pos - onto), vec2(1.0 / 256.0)));
    const ivec2 base  = ivec2(floor(pos));
    const vec2  f     = pos - vec2(base);

    uint taps = 0u;
    for (int i = 0; i < 4; ++i) {
        const ivec2 o = ivec2(i & 1, i >> 1);
        if ((o.x == 1 && f.x <= 0.0) || (o.y == 1 && f.y <= 0.0)) continue;// no weight
        const uint s = histSameSurface(clamp(base + o, ivec2(0), mx), N, ids, prevNdc, surfZ);
        taps |= ((s & 1u) << (kHistWide + uint(i))) | ((s >> 1u) << (kHistNarrow + uint(i)));
    }
    if (taps != 0u) {
        h.texel = uint(base.x + 1) | (uint(base.y + 1) << 16u);
        h.frac  = packUnorm2x16(f);
        h.taps  = taps;
        return h;
    }
    const ivec2 mid  = ivec2(floor(prevUv * vec2(mx + 1)));
    float       best = 1e9;
    for (int i = 0; i < 9; ++i) {
        const ivec2 tp = clamp(mid + ivec2(i % 3, i / 3) - 1, ivec2(0), mx);
        const vec2  d  = vec2(tp) - pos;
        const float d2 = dot(d, d);
        if (d2 >= best || histSameSurface(tp, N, ids, prevNdc, surfZ) == 0u) continue;
        best    = d2;
        h.texel = uint(tp.x + 1) | (uint(tp.y + 1) << 16u);
        h.taps  = (1u << kHistWide) | kHistFar;
    }
    return h;
}

// The four texels, in the order of their weights below.
ivec2 histTexel(SurfHistory h, int i) {
    return clamp(ivec2(int(h.texel & 0xFFFFu), int(h.texel >> 16u)) - 1 + ivec2(i & 1, i >> 1),
                 ivec2(0), ivec2(int(pc.width), int(pc.height)) - 1);
}

// Their weights for a cone: bilinear, 0 for a texel of another surface. They do
// not sum to 1; a reader drops the texels that hold no history of its channel
// and divides by what is left.
vec4 histWeights(SurfHistory h, uint cone) {
    const vec2  f = unpackUnorm2x16(h.frac);
    const uvec4 t = (uvec4(h.taps) >> (uvec4(0u, 1u, 2u, 3u) + cone)) & 1u;
    return vec4((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y) * vec4(t);
}

// The heaviest of them, for a decision that does not need the blend; -1 where
// the cone takes none.
int histNearest(SurfHistory h, uint cone) {
    const vec4 w = histWeights(h, cone);
    int   n = -1;
    float m = 0.0;
    for (int i = 0; i < 4; ++i) {
        if (w[i] > m) { m = w[i]; n = i; }
    }
    return n;
}

#endif// THREEPP_SURFACE_HISTORY_GLSL
