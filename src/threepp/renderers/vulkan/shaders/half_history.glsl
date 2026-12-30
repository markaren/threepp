// Last frame's result of a pass that runs at HALF resolution, one thread for the top-left pixel of each 2x2 (its
// anchor), found again for the surface that pixel shows now: the ambient occlusion (rtao.comp) and the fast mode's
// lights without a shadow map (fast_light.comp). With HALF_STEP 1 of one that runs at every pixel: the fast mode's sun
// (fast_sun_even.comp).
//
// The includer defines, ahead of this:
//   bool halfFetch(ivec2 tp, out HALF_R R, out vec4 A)
// last frame's two values at a half-res texel, A.x the length of its history; false where it holds none. It has the
// G-buffer of both frames bound under rtao.comp's names, surface_plane.glsl, pane_uv.glsl and the push block.
// HALF_R is a vec4 unless it says otherwise. With HALF_EVENS it has a halfEven of its own (below), with HALF_NO_EVEN there is none. With HALF_ALSO, a vec4
// or a matrix, a texel has that more, which halfFetch leaves in gHalfAlso, and halfHistory the surface's there in the end. HALF_LIKE(tp), 0 to 1, is how
// much a texel on this surface says of this pixel besides, and where the four say less than HALF_LEAST the best of the 3x3 does.

#ifndef THREEPP_HALF_HISTORY_GLSL
#define THREEPP_HALF_HISTORY_GLSL

#ifndef HALF_R
#define HALF_R vec4
#endif
#ifndef HALF_STEP
#define HALF_STEP 2
#endif
#ifdef HALF_ALSO
#define HALF_ALSO_DO(x) x
#else
#define HALF_ALSO_DO(x)
#endif

// A few rays a frame, averaged over the history, still leave grain at the half-res spacing. Under a moving camera the reads
// fall between texels and even it out a little more every frame. A still pixel reads itself alone, so it takes in some of its
// four neighbours, where they lie on its own surface: the same from every side, so nothing drifts. (nR, nA: the sums over the
// n neighbours that do. Not the history's length, A.x.)
const float kHalfEven = 0.12;
void halfEven(inout HALF_R R, inout vec4 A, HALF_R nR, vec4 nA, float n);
#ifndef HALF_EVENS
void halfEven(inout HALF_R R, inout vec4 A, HALF_R nR, vec4 nA, float n) {
    R     = R * (1.0 - kHalfEven * n) + nR * kHalfEven;
    A.yzw = A.yzw * (1.0 - kHalfEven * n) + nA.yzw * kHalfEven;
}
#endif

// How much of its neighbours' share a pixel takes in, by what is left of the noise in it: a share of all or nothing has
// none, and the edge between the two stays where it is. (s: the share of a light seen, n: how many frames it is the mean of.)
float shareEven(float s, float n) {
    const float p = (s * n + 0.5) / (n + 1.0);
    return 4.0 * p * (1.0 - p);
}

// Does last frame's half-res texel tp hold this pixel's surface? Asked of the
// full-res texel it was traced from (its anchor, see main). P: where the surface
// was then, N its normal, Nv that in view space; facing: the least the two
// normals' cosine may be.
bool halfOnSurface(ivec2 tp, vec3 N, vec3 Nv, vec3 P, uvec4 ids, float facing) {
    const ivec2 size = ivec2(int(pc.width), int(pc.height));
    const ivec2 tf   = min(tp * HALF_STEP, size - 1);
    const uvec4 pid  = texelFetch(gbufIdsPrevTex, tf, 0);
    if (pid.x == 0u || pid.y != ids.y) return false;// sky, another object
    const float nd = dot(N, texelFetch(gbufNormalPrevTex, tf, 0).xyz * 2.0 - 1.0);
    if (!((ifDoubleSided(ids.z) ? abs(nd) : nd) > facing)) return false;
    const vec2 tuv = (vec2(tf) + 0.5) / vec2(size);
    const vec3 T   = viewPointAt(vec2(tuv.x * 2.0 - 1.0, 1.0 - tuv.y * 2.0), texelFetch(gbufDepthPrevTex, tf, 0).x);
    return onSurfacePlane(T, P, Nv);
}

// The same for a texel that does not, where nothing moved: may its history stand
// in? On a blade of grass or a wire thinner than the anchors' spacing the jitter
// finds the thing in one frame and what is behind it in the next, and no texel
// near holds it. Starting anew each time publishes the raw few-ray sample, which
// flickers; the mean of the two is steady.
bool halfStandsIn(ivec2 tp, vec3 N, vec3 P, uvec4 ids) {
    const ivec2 tf  = min(tp * HALF_STEP, ivec2(int(pc.width), int(pc.height)) - 1);
    const uvec4 pid = texelFetch(gbufIdsPrevTex, tf, 0);
    if (pid.x == 0u || pc.camDelta > 0.001 || ifMoving(pid.z) || ifMoving(ids.z)) return false;
    const float nd = dot(N, texelFetch(gbufNormalPrevTex, tf, 0).xyz * 2.0 - 1.0);
    if (!((ifDoubleSided(ids.z) ? abs(nd) : nd) > 0.0)) return false;
    return abs(P.z - viewPointAt(vec2(0.0), texelFetch(gbufDepthPrevTex, tf, 0).x).z) <= 0.1 * max(abs(P.z), 1e-3);
}

// This pixel's surface in last frame's result. False where no texel holds it.
//
// The position is counted in anchors, which sit on the top-left texel of each
// 2x2: a still pixel lands on its own texel exactly. (A sampler counts from the
// texels' centres, a quarter of a half-res texel off. The running mean took in
// that step every frame, and the occlusion of a still picture lay some pixels
// down and to the right of what cast it.)
//
// Only a normal turned right round (> 90 degrees) is refused. A 45-degree gate,
// which this was, started the history anew every time the jitter moved the anchor
// over a crease. On a piped cushion's seam that is nearly every frame: the traced
// point alternates between the crevice (ao ~ 0) and the cushion beside it
// (ao ~ 1), and the seam turns into a row of dark beads that flicker at the
// half-res spacing. With the history kept, the running mean averages the two.
// (HALF_FACING: a gate all the same, for the fast mode's light, which does alternate and has others to even it out: the front of
// a log and its side in the dark of the stack, a little less than a right angle apart, were one history.)
#ifndef HALF_FACING
#define HALF_FACING 0.0
#endif
#ifndef HALF_LIKE
#define HALF_LIKE(tp) 1.0
#define HALF_LEAST 0.0
#endif
bool halfHistory(ivec2 pf, vec2 ndc, vec3 N, uvec4 ids, out HALF_R R, out vec4 A) {
    R = HALF_R(0.0);
    A = vec4(0.0);
    if ((pc.flags & 8192u) != 0u) return false;// a cut: last frame's is of another moment
    const vec4 mot     = texelFetch(gbufMotionTex, pf, 0);
    const vec2 prevNdc = ndc + mot.rg;
    const vec2 prevUv  = vec2(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
    if (!(all(greaterThanEqual(prevUv, vec2(0.0))) && all(lessThanEqual(prevUv, vec2(1.0))))) return false;

    const vec3  P    = viewPointAt(prevNdc, motionPrevDepth(mot));
    const vec3  Nv   = N * mat3(cam.viewInverse);
    const ivec2 hm   = (HALF_STEP == 1 ? ivec2(int(pc.width), int(pc.height)) : paneHalfSize()) - 1;
    vec2        pos  = (prevUv * vec2(float(pc.width), float(pc.height)) - 0.5) * (1.0 / float(HALF_STEP));
    const vec2  onto = round(pos);
    pos = mix(pos, onto, lessThan(abs(pos - onto), vec2(1.0 / 256.0)));
    const ivec2 base = ivec2(floor(pos));
    const ivec2 mid  = ivec2(round(pos));
    const vec2  f    = pos - vec2(base);
    HALF_R r;
    vec4   a;
    HALF_ALSO_DO(HALF_ALSO also = HALF_ALSO(0.0);)

    float wSum = 0.0;
    for (int i = 0; i < 4; ++i) {
        const ivec2 o  = ivec2(i & 1, i >> 1);
        const ivec2 tp = clamp(base + o, ivec2(0), hm);
        const float w  = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y) * HALF_LIKE(tp);
        if (w <= 0.0 || !halfFetch(tp, r, a) || !halfOnSurface(tp, N, Nv, P, ids, HALF_FACING)) continue;
        R += w * r;
        A += w * a;
        HALF_ALSO_DO(also += w * gHalfAlso;)
        wSum += w;
    }
    if (wSum > HALF_LEAST) {
        R /= wSum;
        A /= wSum;
        HALF_ALSO_DO(also /= wSum;)
#ifndef HALF_NO_EVEN
        if (max(f.x * (1.0 - f.x), f.y * (1.0 - f.y)) < kHalfEven) {
            HALF_R nR = HALF_R(0.0);
            vec4   nA = vec4(0.0);
            float  n  = 0.0;
            HALF_ALSO_DO(HALF_ALSO nAlso = HALF_ALSO(0.0);)
            for (int i = 0; i < 4; ++i) {
                const ivec2 tp = mid + ivec2(i == 0 ? -1 : int(i == 1), i == 2 ? -1 : int(i == 3));
                if (any(lessThan(tp, ivec2(0))) || any(greaterThan(tp, hm))) continue;
                if (!halfFetch(tp, r, a) || !halfOnSurface(tp, N, Nv, P, ids, 0.9)) continue;
                nR += r;
                nA += a;
                n  += 1.0;
                HALF_ALSO_DO(nAlso += gHalfAlso;)
            }
            halfEven(R, A, nR, nA, n);
            HALF_ALSO_DO(also = also * (1.0 - kHalfEven * n) + nAlso * kHalfEven;)
        }
#endif
        HALF_ALSO_DO(gHalfAlso = also;)
        return true;
    }
    // None of them: the nearest of the 3x3 that does. The jitter puts an edge
    // pixel on either side of the edge from frame to frame, and its surface is
    // then one texel over.
    float best = 1e9;
    for (int i = 0; i < 9; ++i) {
        const ivec2 tp = clamp(mid + ivec2(i % 3, i / 3) - 1, ivec2(0), hm);
        const vec2  d  = vec2(tp) - pos;
        const float far = dot(d, d) + (1.0 / max(HALF_LIKE(tp), 1e-3) - 1.0);
        if (far >= best || !halfFetch(tp, r, a) || !halfOnSurface(tp, N, Nv, P, ids, HALF_FACING)) continue;
        best = far;
        R    = r;
        A    = a;
        HALF_ALSO_DO(also = gHalfAlso;)
    }
    if (best < 1e9) {
        HALF_ALSO_DO(gHalfAlso = also;)
        return true;
    }
    const ivec2 own = clamp(mid, ivec2(0), hm);
    return halfFetch(own, R, A) && halfStandsIn(own, N, P, ids);
}

#endif// THREEPP_HALF_HISTORY_GLSL
