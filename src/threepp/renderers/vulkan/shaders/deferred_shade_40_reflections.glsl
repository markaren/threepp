// Split from deferred_shade.comp: the ray's UV footprint at a hit (the
// fetch itself is hit_fetch.glsl), GGX half-vector sampling
// (random + deterministic Hammersley/Fibonacci variants), and the
// multi-bounce specular reflection + 1-bounce diffuse GI ray functions
// (traceRadiance, giRadiance).

// The UV footprint of a ray at a hit, as the two gradients textureGrad takes:
// what the fragment shader's derivatives are to the primary view. `width` is
// how wide one pixel's cone has grown by the hit (the pixel's angle times the
// length of the path from the eye). On the triangle that is an ellipse: `width`
// across the plane of incidence and width / |n.d| along it, which is why a
// level alone (a ray cone's LOD) will not do. A road seen along itself has the
// second axis many times the first, and one level for both either keeps the
// speckle or blurs the road the direct view shows sharp; the material
// samplers are anisotropic and want the two axes.
//
// Zero gradients (the finest mip, what every hit had before) for a mesh with
// no UVs and for a triangle with no area.
void hitUvFootprint(int instIdx, int primId, mat4x3 objToWorld, vec3 dir, float width,
                    out vec2 duvA, out vec2 duvB) {
    duvA = vec2(0.0);
    duvB = vec2(0.0);
    const GeometryDesc g = geoms[instIdx];
    if (g.uvAddress == 0ul) return;
    const uvec3 idx = gfetchTri(g, primId);
    PosBuf      pb  = PosBuf(g.vertexAddress);
    const vec3 p0 = vec3(pb.p[idx.x * 3u + 0u], pb.p[idx.x * 3u + 1u], pb.p[idx.x * 3u + 2u]);
    const vec3 p1 = vec3(pb.p[idx.y * 3u + 0u], pb.p[idx.y * 3u + 1u], pb.p[idx.y * 3u + 2u]);
    const vec3 p2 = vec3(pb.p[idx.z * 3u + 0u], pb.p[idx.z * 3u + 1u], pb.p[idx.z * 3u + 2u]);
    const vec3 e1 = mat3(objToWorld) * (p1 - p0);
    const vec3 e2 = mat3(objToWorld) * (p2 - p0);
    const float g11 = dot(e1, e1), g12 = dot(e1, e2), g22 = dot(e2, e2);
    const float det = g11 * g22 - g12 * g12;
    if (det <= 1e-24) return;
    const vec3 n = normalize(cross(e1, e2));
    // Across the plane of incidence, then along it. Head on there is no such
    // plane and any pair of in-plane axes is the circle.
    vec3 across = cross(n, dir);
    const float al = length(across);
    across = (al > 1e-4) ? across / al : e1 * inversesqrt(g11);
    const vec3 along = cross(n, across);
    // 1/16: the samplers' anisotropy. Past it the long axis is cut short, as
    // the rasterizer's is.
    const vec3 axA = across * width;
    const vec3 axB = along * (width / max(abs(dot(n, dir)), 0.0625));
    const vec2 u0 = gfetchUv(g, idx.x);
    const vec2 d1 = gfetchUv(g, idx.y) - u0;
    const vec2 d2 = gfetchUv(g, idx.z) - u0;
    // A world vector in the triangle's plane is a e1 + b e2; its UV step is
    // a d1 + b d2 (the edges' Gram system gives a and b).
    const vec2 rA = vec2(dot(axA, e1), dot(axA, e2));
    const vec2 rB = vec2(dot(axB, e1), dot(axB, e2));
    duvA = ((rA.x * g22 - rA.y * g12) * d1 + (rA.y * g11 - rA.x * g12) * d2) / det;
    duvB = ((rB.x * g22 - rB.y * g12) * d1 + (rB.y * g11 - rB.x * g12) * d2) / det;
}


// GGX NDF importance-sampled microfacet half-vector around N (alpha=roughness²).
// Tight cone at r→0, wide at high r. Plain NDF (not VNDF) sampling — cheap and
// fine across the moderate roughness range we use. The caller frame-jitters the
// seed so TAA averages successive samples into a clean lobe on static surfaces.
vec3 ggxHalfVector(vec3 N, float roughness, inout uint seed) {
    const float a    = roughness * roughness;
    const float u1   = rnd(seed);
    const float u2   = rnd(seed);
    const float phi  = TWO_PI * u1;
    const float cosT = sqrt((1.0 - u2) / (1.0 + (a * a - 1.0) * u2));
    const float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
    const vec3  Ht   = vec3(sinT * cos(phi), sinT * sin(phi), cosT);// tangent space
    const vec3  up   = abs(N.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    const vec3  T    = normalize(cross(up, N));
    const vec3  B    = cross(N, T);
    return normalize(T * Ht.x + B * Ht.y + N * Ht.z);
}
// Perturbed reflection direction (mirror reflect about a GGX-sampled half-vec) —
// blurs glossy reflections instead of staying mirror-sharp.
vec3 sampleGGXReflection(vec3 V, vec3 N, float roughness, inout uint seed) {
    return reflect(-V, ggxHalfVector(N, roughness, seed));
}

// DETERMINISTIC, well-distributed (Hammersley) GGX half-vector — NO per-pixel RNG.
// The random version left a FROZEN per-pixel speckle once the seed went
// frame-stable → "static noise on glass/reflective". Hammersley is coherent across
// pixels (smooth, no speckle) and converges with sample count, like the AO gather.
vec3 ggxHalfVectorFib(vec3 N, float roughness, int s, int count) {
    if (count <= 1) return N;// single sample = exact mirror (deterministic bounce)
    const float a    = roughness * roughness;
    // Elevation: stratified GGX-importance uniform → correct lobe distribution.
    const float u1   = (float(s) + 0.5) / float(count);
    // Azimuth: GOLDEN-ANGLE SPIRAL (s*GA) instead of a count-spaced ring. The old
    // ring (phi = 2π·(s+0.5)/count) put the samples at `count` discrete azimuths,
    // so a flat glossy surface reflected the scene as `count` coherent COPIES at
    // those angles. The spiral spreads them evenly with no banding. Coherent
    // across pixels (no per-pixel jitter) → NO grain; the reflection lobe is
    // clamped narrow at the call site so the residual copies cluster tightly near
    // the mirror direction and read as a clean soft reflection, not ghost images.
    const float phi  = float(s) * 2.39996323;
    const float cosT = sqrt((1.0 - u1) / (1.0 + (a * a - 1.0) * u1));
    const float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
    const vec3  Ht   = vec3(sinT * cos(phi), sinT * sin(phi), cosT);
    const vec3  up   = abs(N.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    const vec3  T    = normalize(cross(up, N));
    const vec3  B    = cross(N, T);
    return normalize(T * Ht.x + B * Ht.y + N * Ht.z);
}
vec3 sampleGGXReflectionFib(vec3 V, vec3 N, float roughness, int s, int count) {
    return reflect(-V, ggxHalfVectorFib(N, roughness, s, count));
}

// The environment a glossy lobe sees, from 8 stratified lobe directions
// instead of one: the glossy primary reflection's escape term, which was
// sampleEnvLod(Rd, lod) along its single GGX-sampled ray Rd. Same lobe (this
// V and N, NDF-sampled half-vectors, below-horizon samples folded to the
// mirror direction), same lod, so the SAME expectation — the converged look
// does not move — at a fraction of the variance: 8 texture reads, no rays.
//
// The single read was grain that never settled. The lod is the roughness-
// prefiltered PMREM mip, so the reflection denoiser treats an env miss as
// final and does not blur it, and under a moving camera the rough band's
// history is capped at 6-24 frames. Against a studio HDRI (bright softbox
// strips on a dark dome) a lobe ray at roughness 0.26 lands on or off a strip
// at random, every pixel, every frame (per-sample std 1.6-2.9x the mean at a
// grazing view): a dark glossy table read as a mottled, sparkling plane
// throughout a camera move. The caller rotates the set along a low-discrepancy
// path through the frames, so a held view keeps converging on the lobe.
//
// Why 8: the cost is linear, ~0.04 ms per read on a 1080p frame that is all
// rough floor. On that table under the film's camera move, 4 reads still left
// a faint mottle, 16 were clean at +0.68 ms, and 8 come close to 16 for +0.3.
//
// Not sampleEnvLod(R, lod), the split-sum value the IBL band uses: the PMREM
// is filtered with V = N, and a grazing view's real lobe is stretched far
// wider than that — on the table it read 2-3x darker than the lobe. Not a
// FIXED set of directions either: against thin bright strips its error is
// tens of percent, coherent across pixels, and slides with the view. `rot`
// rotates the set per pixel and per frame (Cranley-Patterson; blue noise from
// the caller), so that error is noise the temporal accumulation averages out.
vec3 envLobeGGX(vec3 V, vec3 N, float roughness, float lod, vec2 rot) {
    const int   K = 8;
    const float a = roughness * roughness;
    const vec3  R = reflect(-V, N);
    const vec3  up = abs(N.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    const vec3  T  = normalize(cross(up, N));
    const vec3  B  = cross(N, T);
    vec3 sum = vec3(0.0);
    for (int s = 0; s < K; ++s) {
        // ggxHalfVectorFib's set (stratified elevation, golden-angle azimuth), rotated.
        const float u1   = fract((float(s) + 0.5) / float(K) + rot.x);
        const float phi  = float(s) * 2.39996323 + TWO_PI * rot.y;
        const float cosT = sqrt((1.0 - u1) / (1.0 + (a * a - 1.0) * u1));
        const float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
        const vec3  H    = normalize(T * (sinT * cos(phi)) + B * (sinT * sin(phi)) + N * cosT);
        vec3 d = reflect(-V, H);
        if (dot(d, N) <= 0.0) d = R;
        sum += sampleEnvLod(d, lod);
    }
    return sum * (1.0 / float(K));
}

// THE FAST MODE's sky in a lobe, were nothing in its way: the environment in eight directions that never change, so without any
// grain, and each read so wide that a bright window passes from one to the next. The lobe's spread is half the directions' and
// half the reads' (its alpha squared is the sum of theirs), so together they are as wide as it is, and drawn out as it is where
// the surface is seen edge on. The directions are drawn as fast_light.comp's rays are (lobeWay), in two rings, alike on either
// side of the plane in which the surface mirrors the eye.
vec3 fastSkyLobe(vec3 V, vec3 N, float roughness, float maxLod) {
    const float a = max(roughness * roughness * 0.7071, 1e-4), nv = clamp(dot(N, V), 1e-3, 1.0), tv = sqrt(max(1.0 - nv * nv, 0.0));
    const vec3  T = tv > 1e-3 ? (V - nv * N) / tv : normalize(abs(N.y) < 0.9 ? vec3(N.z, 0.0, -N.x) : vec3(0.0, -N.z, N.y));
    const vec3  B = cross(N, T), R = reflect(-V, N), v = normalize(vec3(a * tv, 0.0, nv));
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 8; ++i) {
        const float phi = 0.25 * PI * float(i), z = ((i & 1) == 0 ? 0.75 : 0.25) * (1.0 + v.z) - v.z, r = sqrt(max(1.0 - z * z, 0.0));
        const vec3  h = vec3(r * cos(phi), r * sin(phi), z) + v;
        const vec3  L = reflect(-V, normalize(T * (a * h.x) + B * (a * h.y) + N * max(h.z, 1e-4)));
        sum += sampleEnvLod(dot(L, N) > 0.0 ? L : R, 0.84 * roughness * maxLod);
    }
    return sum * 0.125;
}

// MULTI-BOUNCE specular reflection (or refraction-continuation). Follows the ray
// through up to REFL_MAX_BOUNCES reflective hits: at each hit it adds the
// surface's diffuse + direct (shadowed) shading weighted by the running specular
// throughput, then — if the surface is smooth/metallic enough — CONTINUES the
// reflection one bounce deeper. Rough surfaces, the final bounce, or negligible
// throughput cap off with prefiltered-env specular. A miss terminates into the
// environment at `missLod` (then the running roughness mip on deeper bounces).
//
// This is what gives reflections DEPTH — a reflected mirror/metal now shows the
// real scene (and its further reflections), not just the environment as the old
// single-bounce version did. Non-recursive: GLSL has no recursion, so it's an
// explicit loop. Most rays hit a rough surface and stop after one bounce, so the
// extra cost is paid only on actual mirror-on-mirror chains. Same signature as
// before, so every caller (primary glossy reflection, water + glass reflect,
// glass behind-view) gets the depth. Compute has no derivatives → mip 0 on tex.
// cheapHits: shade hits with the stochastic 1-picked-light NEE (cheap, noisy —
// ONLY for callers whose result flows through a blur + temporal channel that
// absorbs it: the opaque reflection buffer, ocean water). Callers whose result
// reaches the screen UNBLURRED — clear glass (its denoise path is deliberately
// sharp), additive/alpha-blend behind-traces straight into `lit` — must pass
// false: the stochastic pick showed as per-pixel noise in the glass sphere.
// probeHitFill: hit diffuse fill source in probe-GI mode. REFLECTION callers
// pass true — the probe field is the occlusion-correct interior irradiance
// (the mirror-in-a-corridor fix). TRANSMISSION continuations pass false.
// What they see through glass or a blend surface is lit where it stands, by
// the primary shade's own rule (gSeenThroughHits, which those callers set);
// the water's floor, the one caller that does not set it, keeps the env
// fill's shape (the probes measure the air, not the water column).
// First-bounce hit distance of the last traceRadiance call, for the reflection
// denoiser's gloss-blur footprint (carried in reflAux .w): -1 = no committed
// hit (pure env miss — the radiance is ALREADY lobe-filtered via missLod, so
// the spatial gloss blur must not double-blur it), > 0 = distance to the first
// shaded geometry hit (the mirror ray returns it sharp; the spatial blur IS
// the gloss there, sized by this distance's projected footprint).
float gTraceHitT = -1.0;
// True when the first shaded reflected hit is a MOVING mesh (kGeomFlagMoved,
// stamped from meshMovedBits each frame). The reflection/GI temporal accumulator
// resets on it: a moving reflected object can't be temporally integrated (the
// surface reproject tracks the surface, not the moving content → ghost trail).
bool gTraceHitMoved = false;

// Set by shadeWater around its own reflection trace: PASS THROUGH other water
// surfaces instead of shading them. A wave-perturbed reflection ray leaves the
// surface nearly grazing and re-enters a neighbouring crest — geometrically
// legitimate on a curved surface, not merely a precision artefact — and
// shading that hit as opaque water paints a DARK DOT. Scattered across the
// distance band where the slope distribution straddles the horizon, those dots
// are the long-standing "patch of breakup" on calm fjord/norway water.
// Skipping is also the physically better answer: what a grazing ray would see
// past the crest is the near-horizon sky it is already about to sample.
// Water reflected in OTHER surfaces is unaffected — only water's own
// reflection sets this.
bool gTraceSkipWater = false;

// Escape before any reflective bounce, handed back instead of shaded. When the
// caller sets gTraceDeferMiss, a ray that leaves the scene with b == 0 adds
// NOTHING for the environment and leaves its throughput in gTraceMissTput
// (zero = it hit something, or never escaped), so the caller can put in its
// own: a lower-variance estimate of that environment term (envLobeGGX, which
// says why), or, for a view through a surface, the background. Pass-throughs
// (glass, cutouts) keep b == 0 and the ray's direction, so a ray that escapes
// through a glass bowl is handed back too, tinted.
bool gTraceDeferMiss = false;
vec3 gTraceMissTput  = vec3(0.0);

// Set by every caller whose trace looks THROUGH a surface: shadeGlass's
// legs behind thin and solid glass, the additive and alpha-blend
// behind-views. What is seen through is lit as the same point seen beside
// the glass: the hits of that trace take their diffuse fill by the primary
// shade's own rule (Phase B in main(): the probes where they measured the
// point, a traced gather where they did not).
//
// Until 2026-11 only a THIN pane did. Solid glass and the blend views lit
// what they showed with the env fill scaled by the sky level AT THE GLASS on
// the viewer's side (gEnvFillVis). That says something about a point behind
// the glass while the two share a space (a dial under its crystal). Glass
// between two spaces breaks it, either way:
//   - Looking OUT of a car (the camera in the cabin, Trollstigen): the probes
//     at the windscreen read the cabin, the ratio is near zero, and every
//     hillside in shadow beyond the glass rendered black, beside the same
//     hillside lit where it shows past the glass's edge.
//   - The same view in the twin came out too LIGHT: the cabin's probe
//     neighbourhood is unmeasured there, the ratio falls back to 1, and the
//     railings' shadows on the road were filled with unoccluded sky.
//   - A room brighter than its sky clamps the ratio to 1: what stood behind a
//     pane in it was lit by the sky the room shuts out.
//   - A dark room seen through a window from the sunny yard came out as
//     bright as the sky (the glass lab, 2026-11-08).
// Measured in linear light through a clear pane at Trollstigen, what has no
// sun on it through the pane over the same pixels seen directly: 0.47 before
// and 1.01 now by the bridge (the dark case), 1.62 and 1.04 under the trees
// at the car park (the light one). The pane itself passes 0.82 there, so the
// fill at the hit reads high: 1.19 of the direct view's irradiance where the
// gather supplies it (paneHitGather's four fixed rays; a converged gather
// 0.97), 1.26 where the probes do (the direct view takes its near-field AO
// off the probes; a traced hit has none to take).
//
// The water's bottom keeps the env fill (see traceRadiance's header).
bool gSeenThroughHits = false;

// The media the next traceRadiance starts inside (dielectric_media.glsl), when gTraceMediaSeeded: the solid glass a
// behind trace carries on from inside (shadeGlassBegin, from a liquid's face met inside the glass's wall). Every other
// trace starts in the air.
bool  gTraceMediaSeeded = false;
Media gTraceMediaSeed;
// The next traceRadiance's first leg starts from t 0, not 1 mm on: its caller put the origin a hair off a surface it has
// the exact place of (a behind trace out of solid glass, turned back at its face, or handed on at one met inside it).
bool  gTraceSeedFine = false;

// Set by the callers whose trace runs along this pixel's own view ray (a thin
// pane's straight-through leg, the additive and alpha-blend behind-views):
// its first-leg hits are lit by the lamps of their own cluster cell
// (gHitClusterCell in deferred_shade_30_gi_gather.glsl says why).
bool gTraceAlongView = false;

// The traced share of that fill: kPaneFillRays cosine-distributed giRadiance
// rays from the hit (sky where they escape, the sunlit bounce and the probe
// field where they land). `open` = the share that escaped.
//
// The directions are FIXED in the hit's tangent frame: the same for every
// pixel and every frame, so the estimate carries no noise at all. What it
// carries instead is a step of 1/kPaneFillRays of the fill wherever one ray
// starts to clear an occluder. A pane has no history to average a random
// direction over: clear glass is taken as its temporal pass leaves it (no
// spatial filter), and reflHistCap resets a near-mirror surface whenever the
// camera moves, which a windscreen's camera always does. Measured on the fill
// alone from the moving car (Trollstigen, render scale 0.6; grain after the
// upscaler as a share of the mean fill, over the grain eight fixed rays
// show, which is the scene's own structure): two rays turned by blue noise
// each frame 11 %, four fixed rays 3 %, six fixed rays none. More fixed rays
// do not buy a truer level either: against the direct view's irradiance four
// read 1.19, six 0.90, eight 1.13 on the same ground (a fixed set leans one
// way or the other with what stands about the hit).
//
// Cost, the windscreen on 27 % of a 1280x720 frame (RTX 4070): the glass's
// 3.4 ms of shade become 3.8 to 3.9. Switched in one process: +0.34 ms for 4
// rays, +0.66 for 6, +0.96 for 8, and +0.47 for two blue-noise rays, so the
// fixed directions are the cheap ones as well. With the windscreen over 78 %
// of the frame +1.0 ms. That is open road, where the probes carry most hits.
// Under birches the same 27 % of the frame costs +3.3 ms (16.9 ms of shade
// become 20.0), and over 78 % of it +2.6: the four rays are all of that but
// 0.3 ms. Whether more hits gather there or each ray is dearer through
// foliage was not separated.
const int kPaneFillRays = 4;
vec3 paneFillDir(vec3 hitN, int s, uint rrSeed) {
    // A tangent frame that turns smoothly with the normal (Frisvad 2012, its
    // pole put at -y). With the directions fixed in it, a frame that flips
    // where the ground tilts past some angle (the up/right pick of the other
    // gathers) draws that line in the fill.
    vec3 fT = vec3(1.0, 0.0, 0.0);
    vec3 fB = vec3(0.0, 0.0, 1.0);
    if (hitN.y > -0.9999) {
        const float a = 1.0 / (1.0 + hitN.y);
        const float b = -hitN.x * hitN.z * a;
        fT = vec3(1.0 - hitN.x * hitN.x * a, -hitN.x, b);
        fB = vec3(b, -hitN.z, 1.0 - hitN.z * hitN.z * a);
    }
    // A Fibonacci spiral on the cosine-weighted disc, as gatherEnv's
    // deterministic path lays its rays out. Under DLSS Ray Reconstruction
    // (kRR) one ray, drawn from rrSeed.
    const float u1  = kRR ? float(rrSeed & 0xFFFFu) / 65536.0 : (float(s) + 0.5) / float(kPaneFillRays);
    const float phi = kRR ? TWO_PI * float(rrSeed >> 16u) / 65536.0 : float(s) * 2.39996323;
    const float r   = sqrt(u1);
    return normalize(fT * (r * cos(phi)) + fB * (r * sin(phi))
                     + hitN * sqrt(max(0.0, 1.0 - u1)));
}

// Weight of the traced fill at a FIRST-bounce reflection hit whose probe
// neighbourhood is starved (see the probeHitFill branch in traceRadiance).
// Stamped by the opaque reflection caller from the reflecting surface's
// roughness; 0 for every other caller. Rough lobes blur the reflected starved
// region into the rest of the reflection. Ungated, the traced fill cost
// +1.0 .. 1.5 ms of shade in Sponza (1600x900, RTX 4060 laptop), where stone
// reflection rays land in contact corners across the whole frame; gated to
// roughness < 0.35 it measured +0.18 .. 0.34 ms.
float gReflStarvedFill = 0.0;

// Measured probe/env irradiance ratio at P — the envSpecVis construction from
// the opaque primary shade: 1 under open sky, → 0 deep inside an enclosure.
// Conf-gated the same way: a starved probe neighbourhood (all 8 probes inside
// geometry) means "unmeasured", not "dark" — return 1.0 so the env fill
// survives untouched (the watch-dial/goggles cavity case).
float probeEnvFillVis(vec3 P, vec3 N, float maxLod) {
    if (!probesEnabled()) return 1.0;
    const vec3  LUMW   = vec3(0.2126, 0.7152, 0.0722);
    float conf;
    const float actE   = dot(probeIrradianceConf(P, N, conf), LUMW) * (1.0 / PI);
    const float unoccE = dot(sampleEnvDiffuse(N), LUMW);
    const float vis    = clamp(actE / max(unoccE, 1e-5), 0.0, 1.0);
    return mix(1.0, vis, smoothstep(0.0, 0.1, conf));
}

// The body colour of a WATER surface a traced ray meets from the air: shadeWater's
// deepBody in short, the attenuation tint over two crossings of the material's
// proxy thickness, lit by the sky's luminance and the scene ambient, darker
// looking down the column (V.y). The same numbers as the primary's, so the strait
// seen through a windscreen reads as the strait beside the glass.
vec3 waterHitBody(MaterialDesc wm, vec3 V, float maxLod) {
    return seaBody(wm, V, seaSkyLight(sampleEnvBare(vec3(0.0, 1.0, 0.0), maxLod)));
}

// envInt = the PRIMARY surface's MaterialDesc.envMapIntensity, passed down
// rather than read off a global so the two nested callers (a glass retrace
// inside a water shade) can never disagree about whose material is in force.
// It scales ONLY the terms where this ray ESCAPES to the environment; a
// geometry hit is lit by the scene, not by the primary surface's IBL knob, and
// stays untouched at every bounce.
vec3 traceRadiance(vec3 origin, vec3 dir, bool doShadows, float maxLod, float missLod, inout uint seed, bool cheapHits, bool probeHitFill, float envInt) {
    const int REFL_MAX_BOUNCES = 3;
    // A PASS-THROUGH is not a bounce: the water-crest skip, a sub-cutoff cutout
    // texel and a blend layer all leave the ray travelling in the SAME direction
    // through a surface that did not stop it. Charging those against the bounce
    // budget made three leaf-card texels exhaust the trace, and then whatever
    // the terminal is, is wrong — black (the original behaviour) hid inside a
    // dark tree reflection, while the environment (which briefly replaced it)
    // painted bright white speckle over every canopy reflected in the fjord
    // water: a canopy IS a stack of alpha-cutout cards, so most rays into one
    // thread several. Give the pass-throughs their own, larger budget so the ray
    // reaches a real surface (or the open sky) on its own, and let
    // REFL_MAX_BOUNCES count only genuine reflective bounces, unchanged.
    const int REFL_MAX_STEPS = 16;
    // The last alpha-cutout surface the ray passed THROUGH, shaded at its own
    // texel: the terminal for a ray that exhausts the step budget inside a
    // canopy (see the exhaustion branch after the loop).
    vec3  lastCutout = vec3(-1.0);
    // ...and how far from the caller's origin that card is: the hit distance
    // the trace reports when it ends there (gTraceHitT, after the loop).
    float lastCutoutT = -1.0;
    vec3  radiance   = vec3(0.0);
    vec3  tput       = vec3(1.0);
    vec3  o          = origin;
    vec3  d          = dir;
    // The volumes the ray is in (media, dielectric_media.glsl): each SOLID
    // transmissive surface (thickness > 0) it entered through a front face and
    // has not left through a back face, the innermost last. Every leg run inside
    // one is absorbed, Beer-Lambert over the innermost's attenuation, as the path
    // tracer's inside leg. The ray starts in the air (the callers launch it
    // outside any volume: a solid's own shade starts its ray past the back
    // face), or in the media its caller seeded (gTraceMediaSeeded).
    Media media;
    media.n = 0;
    if (gTraceMediaSeeded) media = gTraceMediaSeed;
    vec3  insideAtt  = media.n > 0 ? media.att[max(media.n - 1, 0)] : vec3(1.0);// transmittance over insideDist
    float insideDist = media.n > 0 ? max(media.dist[max(media.n - 1, 0)], 0.0) : 0.0;// 0: in the air, or absorbing nothing
    // A solid bent the ray (refraction, or a total internal reflection): its
    // escape is no longer along the caller's lobe, so the caller cannot shade
    // it (gTraceDeferMiss); it is shaded here.
    bool  bent       = false;
    // The share of an emitter's glow a bounce ray keeps when it meets the
    // emitter: what the surface it bounced off did not already draw through its
    // emitter-specular NEE (see the hit's glossy NEE below).
    float bounceEmScale = 1.0;
    // Where the ray last LEFT a surface: the caller's origin, then each
    // reflective bounce. `o` also advances through pass-throughs, so a ray
    // from a submerged plate that threads the water surface on its way out
    // has `o` in the air by the time it misses; this stays under the water,
    // which is where murkAmbient has to measure the depth from.
    vec3  legOrigin  = origin;
    // How far the eye is from legOrigin along the path: with the distance run
    // on the leg, the length a pixel's cone has to widen over (hitUvFootprint).
    float legEyeDist = length(origin - gPrimaryOrigin);
    float curMissLod = missLod;
    gTraceHitT = -1.0;
    gTraceHitMoved = false;
    gTraceMissTput = vec3(0.0);
    if (kFeelers) {
        // On through its own water's crests, as below; the wave reflections shade them.
        vec3 at = origin;
        for (int s = 0; !gWaterLeft; ++s) {
            float     t;
            const int met = rayMeets(gl_RayFlagsNoneEXT, kRayMaskAll, at, 1e-3, dir, 1e30, t);
            if (met < 0) break;
            gWaterLeft = s == 3 || !gTraceSkipWater || kOceanWaveReflect != 0u || geoms[met].foamAddress == 0ul;
            at += dir * (t + max(1e-3, t * 1e-4));
        }
    }
    // Reset the moving-occluder shadow flag so it observes ONLY this trace's
    // shadow rays (safe: the shadow channel captured its value right after
    // analyticDirectSplit, before any reflection/glass tracing).
    gShadowMovingOccluder = false;

    int b    = 0;// REFLECTIVE bounces only — incremented at the continuation below
    int step = 0;// every ray segment (bounces + pass-throughs); the loop guard
    // Hits of this trace that gathered their own fill (gSeenThroughHits): what the
    // pane shows, and one blend layer in front of it. Layers past that take
    // the probe fill.
    const int kPaneGatherHits = 2;
    int paneGathers = 0;
    // A pure cutout's transparent texel is passed INSIDE the traversal, the way
    // shadowVis passes it: every triangle candidate is confirmed except such a
    // texel, so the committed hit is the closest surface that is not one, and
    // a ray into a card tree's crown costs one traversal instead of one per
    // card it threads. Bounded by the same budget the restarts had: past
    // REFL_MAX_STEPS transparent texels the next one is confirmed, and the
    // cutout branch below shades it as the card the ray is buried in. The
    // shadow ray's cutout cap (effFlags bits 16-19) is deliberately NOT
    // applied: it would stop these rays in the first cards they meet and
    // darken what a canopy reflects. A FORCE_OPAQUE instance never reaches the
    // candidate loop: its transparent texels still commit and take the
    // branch's pass-through.
    const int cutoutCapN = REFL_MAX_STEPS;
    int cutoutPassed = 0;// transparent texels passed in the traversals so far
    // Wave reflections (kOceanWaveReflect): the water this trace's ray is
    // inside, after passing through its surface from the air (-1 = in air),
    // and what that surface showed where the ray went in (see the skip).
    int   diveId  = -1;
    float diveT   = 0.0;
    vec3  diveRad = vec3(0.0);
    // ... and the last face it went in by, kept past the exit that followed
    // (see the submerged test below).
    int   wetId   = -1;
    float wetT    = 0.0;
    vec3  wetRad  = vec3(0.0);
    // The leg after a solid's surface starts from t 0, a hair off the hit (dielectricStep), as the path tracer's, and
    // so does the first of a trace whose caller put its origin there (gTraceSeedFine). Every other leg starts 1 mm on.
    bool fineLeg = gTraceSeedFine;
    // The ray passed through a moving or deforming surface (a liquid's mesh, made anew every frame): what it shows
    // past it moves with it (see the end).
    bool throughMoved = false;
    for (; step < REFL_MAX_STEPS; ++step) {
        bool cutoutCapped = false;// this traversal's budget confirmed a transparent texel
        rayQueryEXT rq;
        rayQueryInitializeEXT(rq, topAS, gl_RayFlagsNoneEXT, kRayMaskAll, o, fineLeg ? 0.0 : 1e-3, d, 1e30);
        fineLeg = false;
        while (rayQueryProceedEXT(rq)) {
            if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionTriangleEXT) continue;
            const int ci = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
            const MaterialDesc cm = entryMat(ci);
            if (cm.alphaCutoff > 0.0 && MATERIAL_HAS_ALPHA(cm)) {
                const vec2 cuv = fetchUvAt(ci, rayQueryGetIntersectionPrimitiveIndexEXT(rq, false),
                                           rayQueryGetIntersectionBarycentricsEXT(rq, false));
                if (materialAlphaAt(cm, cuv) < cm.alphaCutoff) {
                    if (++cutoutPassed < cutoutCapN) continue;
                    cutoutCapped = true;
                }
            }
            rayQueryConfirmIntersectionEXT(rq);
        }
        if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
            if (diveId >= 0) {// dived into a wave and met nothing: the face it went in by
                radiance += tput * diveRad;
                if (gTraceHitT < 0.0) gTraceHitT = diveT;
                break;
            }
            if (b == 0 && !bent && gTraceDeferMiss) gTraceMissTput = tput;// the caller shades it
            // A bounce off a SUBMERGED surface that escapes sees the sky through
            // the column over it (murkAmbient; b == 0 is the caller's own leg and
            // the caller's business — the water's reflection starts in a trough).
            else if (b > 0) radiance += tput * murkAmbient(sampleEnvLod(d, curMissLod), legOrigin, d) * envInt;
            else radiance += tput * sampleEnvLod(d, curMissLod) * envInt;// escaped → environment
            break;
        }
        const int    hitId  = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
        MaterialDesc hm     = entryMat(hitId);
        const int    primId = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        const vec2   bary   = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        const float  tHit   = rayQueryGetIntersectionTEXT(rq, true);
        hm.albedo *= fetchVertexColor(hitId, primId, bary);// on every use of it below: the shade, a pane's tint, a passed cutout
        const mat4x3 w2o    = rayQueryGetIntersectionWorldToObjectEXT(rq, true);
        vec3 hitN; vec2 hitUv;
        fetchHit(hitId, primId, bary, w2o, hitN, hitUv);

        // The leg to this hit ran inside a volume: absorbed over its length.
        if (insideDist > 0.0) tput *= pow(insideAtt, vec3(tHit / insideDist));

        // Water self-hit pass-through (see gTraceSkipWater). Advance past the
        // crest and keep tracing; the offset scales with the hit distance so a
        // far grazing hit doesn't re-hit the same triangle from float error.
        if (gTraceSkipWater && geoms[hitId].foamAddress != 0ul) {
            // Wave reflections (DisplacedMesh::Params::waveReflections, spec
            // constant 9). The pass-through is right for a crest the ray
            // clips: it goes in one side and out the other, and what it
            // then sees is the sky it would have seen. It is wrong for a
            // ray that goes into the face of the next wave and never comes
            // out: that ray used to carry on to the seabed and bring back
            // its unlit colour, a black slit along the crest wherever a
            // face cannot see the sky past its neighbour. So where the ray
            // goes in from the air (against the normal), keep what that
            // face shows, as the rule below shades water met from the air
            // but with no ray spent on it: its Fresnel share of the sky it
            // mirrors and the rest the deep body colour. If the ray comes
            // out again that is dropped and nothing has changed; if it
            // meets something while inside, or nothing at all, that is
            // what it sees.
            //
            // In or out is the triangle's own side, not the smooth normal's.
            // The normal is interpolated from the vertices, and on a crest
            // the limiter pinches it can lean past the ray even though the
            // ray meets the facet from the air: that entry was read as an
            // exit, the ray carried on through the wave to the seabed, and
            // the crest showed a black slit (on
            // the slits the reflection ray ends on the seabed after a
            // crossing whose facet and smooth normal disagree). The face is
            // still shaded with the smooth normal, bent to the horizon of
            // the ray where it leans past it (N' = N - V (N.V - e), V = -d),
            // so the face's Fresnel and mirror stay continuous across it.
            if (kOceanWaveReflect != 0u && !gWetSubmerged) {
                const GeometryDesc wg = geoms[hitId];
                const uvec3 wi = gfetchTri(wg, primId);
                PosBuf wp = PosBuf(wg.vertexAddress);
                const vec3 p0 = vec3(wp.p[wi.x * 3u], wp.p[wi.x * 3u + 1u], wp.p[wi.x * 3u + 2u]);
                const vec3 p1 = vec3(wp.p[wi.y * 3u], wp.p[wi.y * 3u + 1u], wp.p[wi.y * 3u + 2u]);
                const vec3 p2 = vec3(wp.p[wi.z * 3u], wp.p[wi.z * 3u + 1u], wp.p[wi.z * 3u + 2u]);
                vec3 fN = transpose(mat3(w2o)) * cross(p1 - p0, p2 - p0);
                if (dot(fN, hitN) < 0.0) fN = -fN;// the side the smooth normal calls up
                if (dot(d, fN) < 0.0) {
                    vec3 sN = hitN;
                    const float sNdV = dot(sN, -d);
                    if (sNdV < 0.02) sN = normalize(sN + d * (sNdV - 0.02));
                    const float wNdV = max(dot(sN, -d), 1e-4);
                    const float wIor = max(hm.ior, 1.0);
                    const float wF0n = (1.0 - wIor) / (1.0 + wIor);
                    const float wF   = wF0n * wF0n + (1.0 - wF0n * wF0n) * pow(1.0 - wNdV, 5.0);
                    vec3 wR = reflect(d, sN);
                    const float wUp = dot(wR, sN);
                    if (wUp < 0.02) wR = normalize(wR + sN * (0.02 - wUp));// never below its own plane
                    diveId  = hitId;
                    diveT   = length(o + d * tHit - origin);
                    diveRad = wF * sampleEnvLod(wR, max(curMissLod, max(0.12, hm.roughness) * maxLod)) * envInt +
                              (1.0 - wF) * waterHitBody(hm, -d, maxLod);
                    wetId  = diveId;
                    wetT   = diveT;
                    wetRad = diveRad;
                } else {
                    diveId = -1;
                }
            }
            // (the water's own bed ray goes on from just past the sheet: at
            // the waterline the ground lies under it by less than the step)
            o = o + d * (gWetSubmerged ? tHit - 1e-3 + 2e-5 : tHit + max(1e-3, tHit * 1e-4));
            continue;
        }
        if (diveId >= 0) {// met something under the surface of the wave it dived into
            radiance += tput * diveRad;
            if (gTraceHitT < 0.0) gTraceHitT = diveT;
            break;
        }
        // Wave reflections: a ray that went into a wave and was let out
        // again can still end on something under the water: an exit and the
        // next entry closer than the step past each crossing (a pinched
        // crest's two faces), so the entry was never seen. What it meets is
        // then the seabed through metres of water, lit as if in air: the lee
        // of a crest showed the sand. If the water lies over the hit (the
        // first thing straight up is the sea), the ray was in the water and
        // what it sees is the face it last went in by.
        if (kOceanWaveReflect != 0u && wetId >= 0) {
            rayQueryEXT uq;
            rayQueryInitializeEXT(uq, topAS, gl_RayFlagsOpaqueEXT, kRayMaskOpaque, o + d * tHit, 1e-3,
                                  vec3(0.0, 1.0, 0.0), 1e4);
            while (rayQueryProceedEXT(uq)) {}
            if (rayQueryGetIntersectionTypeEXT(uq, true) != gl_RayQueryCommittedIntersectionNoneEXT &&
                rayQueryGetIntersectionInstanceCustomIndexEXT(uq, true) == wetId) {
                radiance += tput * wetRad;
                if (gTraceHitT < 0.0) gTraceHitT = wetT;
                break;
            }
        }

        // The hit's textures are read over the pixel's footprint there. Every
        // hit took the finest mip (no derivatives in a compute shader), which a
        // reflection's blur and history hide and clear glass does not: granite
        // guard stones stood as salt and pepper behind a windscreen, beside the
        // same stones smooth where the glass ends.
        const float hitEyeDist = legEyeDist + length(o + d * tHit - legOrigin);
        vec2 hitDuvA = vec2(0.0), hitDuvB = vec2(0.0);
        if (hm.albedoTexIndex >= 0 || hm.roughnessTexIndex >= 0 || hm.metalnessTexIndex >= 0 || hm.emissiveTexIndex >= 0) {
            // One pixel across: an angle from the eye, or a width under a
            // parallel projection (projInverse[1][1] is half the view's
            // height either way, as a tangent or in metres).
            const float pix = 2.0 * abs(cam.projInverse[1][1]) / float(max(pc.height, 1u));
            hitUvFootprint(hitId, primId, rayQueryGetIntersectionObjectToWorldEXT(rq, true), d,
                           (cam.camAux.x > 0.5) ? pix : pix * hitEyeDist, hitDuvA, hitDuvB);
        }

        // A WATER surface met from the air: an ocean instance (foamAddress) with
        // the transmissive material Ocean.cpp gives it, the ray against its
        // normal. The pass-through rule below is glass's, and the ocean
        // material is built like glass (transmission 1, white; its colour is
        // the attenuation), so every traced ray went THROUGH the surface and
        // shaded the seabed: the strait seen through a windscreen was its
        // bottom, and the water mirrored in a facade the same. Shade it as the
        // primary's shadeWater does in short: the Fresnel share mirrors on (the
        // bounce continues below), the rest is the deep body colour. The hit's
        // normal is the mesh's, smooth: no chop in what glass shows. From BELOW
        // the ray keeps passing through, the sky over the column as before.
        if (geoms[hitId].foamAddress != 0ul && hm.transmission > 0.0 && dot(d, hitN) < 0.0) {
            const vec3  wP    = o + d * tHit;
            const vec3  wV    = -d;
            const float wNdV  = max(dot(hitN, wV), 1e-4);
            const float wIor  = max(hm.ior, 1.0);
            const float wF0n  = (1.0 - wIor) / (1.0 + wIor);
            const float wF    = wF0n * wF0n + (1.0 - wF0n * wF0n) * pow(1.0 - wNdV, 5.0);
            if (gTraceHitT < 0.0) {
                gTraceHitT     = length(wP - origin);
                gTraceHitMoved = (geoms[hitId].flags & kGeomFlagMoved) != 0u;
            }
            radiance += tput * (1.0 - wF) * waterHitBody(hm, wV, maxLod);
            vec3 wR = reflect(-wV, hitN);
            const float wUp = dot(wR, hitN);
            if (wUp < 0.02) wR = normalize(wR + hitN * (0.02 - wUp));// never below its own plane
            const float wLod = max(0.12, hm.roughness) * maxLod;// the primary water's env blur floor
            if (b >= REFL_MAX_BOUNCES - 1 || wF < 0.02) {
                radiance += tput * wF * sampleEnvLod(wR, wLod) * envInt;
                break;
            }
            ++b;// the water's mirror is a reflective bounce
            // The water draws no emitter NEE: an emitter its mirror meets
            // keeps its whole glow, not the share a glossy hit before it left.
            bounceEmScale = 1.0;
            tput      *= wF;
            d          = wR;
            o          = wP + hitN * SHADOW_EPS;
            legOrigin  = o;
            legEyeDist = hitEyeDist;
            curMissLod = wLod;
            continue;
        }

        // Cutout (MASK) transparent texel committed: the budget confirmed it
        // (the ray is buried in a canopy), or a FORCE_OPAQUE instance skipped
        // the candidate test — sub-cutoff texels pass through (mirrors
        // gbuffer.frag / shadowOccludes). Without this a masked plane behind
        // glass shaded fully opaque, painting its transparent regions as a
        // solid wall.
        if (hm.alphaCutoff > 0.0 &&
            materialAlphaAt(hm, hitUv) < hm.alphaCutoff) {
            // Remember what this cutout is made of (its RGB is dilated across
            // the transparent region, so a sub-cutoff texel still carries the
            // leaf colour): if the ray never escapes the canopy, THIS is what
            // it is looking at, not the sky.
            lastCutout = hitTex(hm.albedoTexIndex, hm.uvTransform, hitUv, hm.albedo);
            lastCutoutT = length(o + d * tHit - origin);
            if (cutoutCapped) {
                // Past the budget: shade this card, as the exhausted step budget
                // does (the branch after the loop), and do not pass it again.
                step = REFL_MAX_STEPS;
                break;
            }
            o = o + d * (tHit + 1e-3);
            continue;
        }

        // Surfaces that do not STOP the ray: composite them src-over along it
        // and carry the remainder through in the same direction.
        //   • blend quads (alphaCutoff < 0, no transmission — alpha quads, text
        //     decals): α = texel alpha,
        //   • flat alpha blend (host: transmission = 1−opacity, ior = 0):
        //     α = opacity · texel alpha (the texel only when alphaCutoff < 0),
        //   • glass (transmission t, a real ior): the covered part shades opaque
        //     by (1−t); of the rest, the Fresnel share F of the environment in
        //     the mirror direction is added and t·tint goes STRAIGHT through (no
        //     refraction for a secondary ray: the thin-shell approximation),
        //   • additive (transmission > 1): glows by its strength, passes fully.
        // Skipping blend hits made every blend surface invisible through
        // glass/reflections (the TransmissionOrderTest "missing alpha blend"
        // failure); shading them opaque painted whole quads as dark plates.
        // Transmissive hits WERE shaded opaque here: a glass shell's back face,
        // a nested shell or a blend prop inside a transmissive volume read as a
        // solid wall, so a skeleton-in-jelly prop rendered as an opaque green
        // block with its embedded smoke quads as bright shards.
        const bool passThrough = (hm.alphaCutoff < 0.0 || hm.transmission > 0.0);
        float hitAlpha = 1.0;      // weight of this hit's own shade
        vec3  hitPass  = vec3(0.0);// throughput carried on past it
        bool  passBent = false;    // a solid bent the ray: it goes on along passDir from passFrom
        bool  passFine = false;    // a solid's surface passed straight: it goes on from passFrom, just past it
        vec3  passDir  = d;
        vec3  passFrom = vec3(0.0);
        if (passThrough) {
            if ((geoms[hitId].flags & kGeomFlagMoved) != 0u) throughMoved = true;
            const float cov = (hm.alphaCutoff < 0.0) ? materialAlphaAt(hm, hitUv) : 1.0;
            if (hm.transmission > 1.0) {
                hitAlpha = cov * clamp(hm.transmission - 1.0, 0.0, 1.0);
                hitPass  = vec3(1.0);
            } else {
                // Running water's foam (MeshStandardMaterial::flow, the uv's .x) is opaque, as in the primary's glassShare:
                // clear, a pool did not mirror the falls beside it.
                const float t    = clamp(hm.transmission, 0.0, 1.0) *
                                   (hm.flow > 0.0 ? 1.0 - clamp(hm.flowFoam * hitUv.x, 0.0, 1.0) : 1.0);
                const vec3  tint = isFlatAlphaBlend(hm.ior) ? vec3(1.0)
                                                            : hitTex(hm.albedoTexIndex, hm.uvTransform, hitUv, hm.albedo, hitDuvA, hitDuvB);
                hitAlpha = cov * (1.0 - t);
                // A SOLID's surface (thickness > 0) bounds a volume: entered
                // through its front face, left through its back face, as the
                // path tracer decides it. Met from inside, its mirror shows the
                // solid's own inside, not the sky: no sky is added there.
                const bool solidHit  = !isFlatAlphaBlend(hm.ior) && t > 0.0 && hm.thinWalled == 0 &&
                                       geoms[hitId].foamAddress == 0ul;
                const bool solidFrom = solidHit && rayQueryGetIntersectionFrontFaceEXT(rq, true);
                // The crossing's two sides (media): a solid's surface between two
                // dielectrics bends by the ratio of their iors and mirrors by it
                // (a glass's water meets the glass at 1.333 to 1.5, not as air to
                // 1.5 on one side and water to air on the other); one inside a
                // medium entered after its own is no interface at all (falseFace):
                // the ray goes on straight, nothing mirrored or tinted, and that
                // medium is forgotten. A liquid modelled into its glass's wall
                // was bent at every face of the overlap, and the water seen
                // through its glass read as crumpled frost.
                const float sIor = max(hm.ior, 1.0);
                MediaCross  cr   = MediaCross(1.0, sIor, false, false, -1);
                float       fIor = sIor;
                float       eta  = solidFrom ? 1.0 / sIor : sIor;
                if (solidHit) {
                    cr = mediaCross(media, hitId, sIor, solidFrom);
                    mediaIors(cr, sIor, fIor, eta);
                    if (cr.falseFace) hitAlpha = 0.0;// no surface: nothing of it shades
                }
                if (!isFlatAlphaBlend(hm.ior) && t > 0.0 && !(solidHit && !solidFrom) && !cr.falseFace) {
                    // GLASS met by a traced ray reflects too. It used to pass
                    // straight on with its tint alone, so glass seen in a
                    // mirror, in the sea, in paint, or behind other glass was a
                    // tinted hole: a facade's windows mirrored in the strait
                    // showed the rooms behind them, where the path tracer (and
                    // a photo) shows the sky in them, more so the more grazing
                    // the view. The Fresnel share of the environment in the
                    // mirror direction is added here, at the facing side's
                    // sky visibility (the probes; 1 without them). The mirror
                    // is the environment only, not a second trace: one probe
                    // read and one env sample per glass hit, no ray.
                    //
                    // The share is ADDED, not taken out of what the glass lets
                    // through. Taking F out (t·(1−F)·tint) is right only where
                    // the environment is the whole mirror image; the room the
                    // glass would mirror is not traced, so where no sky reaches
                    // that share was simply lost, and at a slant F goes to 1: a
                    // wavy glass sheet in a closed box with no environment
                    // (gltf-research-scenes' cornell-caustic), seen through
                    // itself, turned into black creases where the path tracer
                    // shows it faint and clear. Added, a slanted pane in front
                    // of something bright under a bright sky can come out
                    // brighter than the path tracer, by F times what lies
                    // behind it; it is never darker than before.
                    const vec3  gN   = dot(hitN, d) < 0.0 ? hitN : -hitN;
                    const float gF0n = (fIor - 1.0) / (fIor + 1.0);
                    const vec3  gF   = glassFresnel(gF0n * gF0n, clamp(-dot(gN, d), 0.0, 1.0),
                                                    hm.iridescence, hm.iridescenceIOR, hm.iridescenceThicknessNm);
                    const vec3  gR   = reflect(d, gN);
                    const vec3  gP   = o + d * tHit;
                    const float gLod = max(glassRough(hm.roughness, sIor), 0.10) * maxLod;
                    radiance += tput * (cov * t) * gF * murkAmbient(sampleEnvLod(gR, gLod), gP, gR)
                              * probeEnvFillVis(gP + gN * SHADOW_EPS, gN, maxLod) * envInt;
                }
                hitPass  = cr.falseFace ? vec3(1.0) : vec3(1.0 - cov) + cov * t * tint;
                // The ray crosses a solid's surface the way the primary's
                // solid-glass shade crosses the first one: bent by Snell's law
                // at the surface's own normal, or turned back inside where the
                // angle allows no way out (total internal reflection, the dark
                // rim of a glass's edge). It went straight through, as through
                // a thin sheet, so what a solid was seen through or in a mirror
                // never bent: a teapot's tea behind its glass drew as a soft,
                // unbent body where the path tracer shows it magnified, crisp
                // and rimmed. A thin sheet still passes straight (its two
                // faces cancel). Where the vertex normal disagrees with the
                // face the ray met (a shading normal past the silhouette), the
                // ray goes straight on rather than bend through the wrong side.
                //
                // Crossing it enters or leaves the volume, so the legs inside
                // are absorbed (insideDist, the innermost medium's): a liquid in
                // a glass vessel was a hole, its surfaces crossed with their tint
                // alone (white), and a teapot full of tea drew empty. Turned back
                // inside, the ray stays in the volume. The ocean's body is
                // waterHitBody's.
                if (solidHit) {
                    const vec3 nOut = solidFrom ? hitN : -hitN;// the normal on the side the ray came from
                    const vec3 sP   = o + d * tHit;
                    const vec3 mAtt = clamp(hm.attenuationColor, vec3(0.0), vec3(1.0));
                    // The next leg starts a hair off the hit along the
                    // triangle's own normal (fN, on the side the ray came
                    // from), from t 0 (fineLeg): what comes next may lie well
                    // within the millimetre every other leg skips. A liquid's
                    // face lies 0.4 mm inside its glass, a table a fraction of
                    // a millimetre under a glass's foot, the far face of a thin
                    // sheet of water no further on than it is thick.
                    vec3 fE1, fE2;
                    vec3 fN = fetchFacetNormal(hitId, primId, w2o, fE1, fE2);
                    if (dot(fN, d) > 0.0) fN = -fN;
                    const float off = dielectricStep(sP, tHit,
                                                     dielectricReach(rayQueryGetIntersectionObjectToWorldEXT(rq, true), fE1, fE2));
                    if (!cr.falseFace && dot(nOut, d) < 0.0) {
                        passBent = true;
                        const vec3 rd = refract(d, nOut, eta);
                        if (dot(rd, rd) < 1e-6) {
                            passDir  = reflect(d, nOut);
                            passFrom = sP + fN * off;
                            // Turned back inside, the ray never crossed the
                            // surface: the tint is the crossing's (the path
                            // tracer's is the refraction's), and the volume's
                            // own colour is insideAtt's. The (1 - t) share
                            // stays the covered part's.
                            hitPass = vec3(1.0 - cov) + cov * t;
                        } else {
                            passDir  = normalize(rd);
                            passFrom = sP - fN * off;
                            mediaApply(media, cr, hitId, sIor, mAtt, hm.attenuationDistance);
                        }
                    } else {
                        passFine = true;
                        passFrom = sP - fN * off;
                        mediaApply(media, cr, hitId, sIor, mAtt, hm.attenuationDistance);
                    }
                    insideAtt  = media.n > 0 ? media.att[max(media.n - 1, 0)] : vec3(1.0);
                    insideDist = media.n > 0 ? max(media.dist[max(media.n - 1, 0)], 0.0) : 0.0;
                }
            }
            if (hitAlpha <= 0.01) {// nothing to composite — carry on
                tput *= hitPass;
                if (max(max(tput.r, tput.g), tput.b) < 0.02) break;
                if (passBent) {
                    legEyeDist = hitEyeDist;
                    d = passDir; o = passFrom; legOrigin = o; bent = true;
                    fineLeg = true;
                } else if (passFine) {
                    o = passFrom; fineLeg = true;
                } else {
                    o = o + d * (tHit + 1e-3);
                }
                continue;
            }
        }

        vec3 hAlbedo = hitTex(hm.albedoTexIndex, hm.uvTransform, hitUv, hm.albedo, hitDuvA, hitDuvB);
        // what is shaded of running water is its foam, where it is clear
        if (hm.flow > 0.0) hAlbedo = mix(hAlbedo, vec3(hm.flowFoamAlbedo), passThrough ? 1.0 : clamp(hitUv.x, 0.0, 1.0));
        if (hm.roughness < 0.0) {// unlit hit
            radiance += tput * hitAlpha * hAlbedo;
            if (!passThrough) break;
            tput *= hitPass;
            if (max(max(tput.r, tput.g), tput.b) < 0.02) break;
            o = o + d * (tHit + 1e-3);
            continue;
        }

        vec3 hitV = -d;// view dir at the hit = back along the ray
        if (dot(hitN, hitV) < 0.0) hitN = -hitN;
        float hRough = hm.roughness;
        float hMetal = hm.metalness;
        const mat2 rmJ = mat2(hm.uvTransformRoughMetal);
        if (hm.roughnessTexIndex >= 0)
            hRough *= textureGrad(albedoMaps[nonuniformEXT(clamp(hm.roughnessTexIndex, 0, int(kMaxMaterialTextures) - 1))],
                                  (hm.uvTransformRoughMetal * vec3(hitUv, 1.0)).xy, rmJ * hitDuvA, rmJ * hitDuvB).g;
        if (hm.metalnessTexIndex >= 0)
            hMetal *= textureGrad(albedoMaps[nonuniformEXT(clamp(hm.metalnessTexIndex, 0, int(kMaxMaterialTextures) - 1))],
                                  (hm.uvTransformRoughMetal * vec3(hitUv, 1.0)).xy, rmJ * hitDuvA, rmJ * hitDuvB).b;
        hRough = clamp(hRough, 0.04, 1.0);
        hMetal = clamp(hMetal, 0.0, 1.0);
        const vec3 hEmissive = hitTex(hm.emissiveTexIndex, hm.uvTransformEmissive, hitUv,
                                      hm.emissive * hm.emissiveIntensity, hitDuvA, hitDuvB);
        const vec3 hitP = o + d * tHit;
        // The bed through the water and the shore in a reflection are as wet
        // as the camera sees them (gbuffer.frag, ocean_shore_wet.glsl).
        if (fog.shoreAddr != uvec2(0u) && hm.transmission <= 0.0) {
            const vec3 wetP = gWetSubmerged ? vec3(hitP.x, min(hitP.y, fog.shoreRestY), hitP.z) : hitP;
            const vec2 wet  = oceanShoreWet(packUint2x32(fog.shoreAddr), wetP, fog.shoreRestY);
            // (the colour alone: a bed under water has no film to shine)
            hAlbedo *= mix(1.0, kWetAlbedo, wet.x * (1.0 - hMetal));
        }
        // First shaded (non-cutout, non-transparent) hit = the visible reflected
        // content; its distance sizes the denoiser's gloss-blur footprint, and its
        // MOVED flag tells the temporal accumulator to reset (moving reflection).
        if (gTraceHitT < 0.0) {
            gTraceHitT = length(hitP - origin);
            gTraceHitMoved = (geoms[hitId].flags & kGeomFlagMoved) != 0u;
        }
        // Reflected-hit diffuse fill. PROBE-GI mode: the probe field IS the
        // occlusion-correct local irradiance (÷π for the diffInd convention) —
        // the crude env+ambient fill leaked full sky onto reflected interior
        // walls (a mirror in a corridor showed sky-lit walls). Blend by the
        // neighbourhood's VALIDITY confidence, not a hard switch: on surfaces
        // whose surrounding probes sit inside geometry (a watch dial recessed
        // behind its crystal, thin shells, models smaller than a grid cell)
        // the interpolation is black because nothing MEASURED it, not because
        // the point is dark — a hard switch rendered every glass-covered dial
        // near-black. Low confidence falls back to the legacy env fill.
        // Probes off keeps the original approximation.
        const vec3 hitEnvFill = sampleEnvDiffuse(hitN);
        const vec3 hitAmbient = lights.ambient + hemiAmbient(hitN);
        vec3  hitDiffInd = hitEnvFill + hitAmbient;
        // The ambient lights are in no probe: with the probes' light they are
        // added times the sky openness the probes measured there.
        float ambVis = 1.0;
        // Scale of the rough hit's split-sum env cap-off further down: the sky
        // level the seen-through rule gives the hit, 1 for every other one.
        float hitEnvVis  = 1.0;
        // THE TRACED FILL at a hit, two kinds of it: the starved share of a
        // reflection hit and what is seen through glass (below). Its rays go
        // through ONE giRadiance site: each inline ray-query site costs the
        // driver's compile on its own, and this function is inlined four times.
        int   fillRays = 0;// rays this hit traces (0: none)
        bool  paneFill = false;// the pane's fixed spiral, else the starved fill's random pair
        vec3  starvedT = vec3(0.0), starvedB = vec3(0.0);
        uint  paneSeed = 0u;
        float probeTrust = 0.0, starvedW = 0.0, conf = 0.0, gatherW = 0.0, skyVis = 1.0;
        vec3  probeFill = vec3(0.0);
        bool  paneShade = false;// seen through, and within kPaneGatherHits
        if (probesEnabled()) {
            if (probeHitFill) {
                float probeConf;
                probeFill = probeIrradianceOpen(hitP, hitN, hitN, probeConf, ambVis) * (1.0 / PI);
                // SATURATED confidence: interior walls have partially-valid probe
                // neighbourhoods (some of the 8 sit inside the wall), and a linear
                // blend re-admitted (1−conf) of the full-sky fill — re-brightening
                // the enclosed corridors the probe fill exists to fix. Any
                // reasonably-measured neighbourhood (conf ≥ 0.25) is trusted
                // outright; only a truly starved one (all 8 probes inside
                // geometry) falls back to the env fill instead of black.
                probeTrust = smoothstep(0.0, 0.25, probeConf);
                // The starved share is filled by two cosine-sampled giRadiance
                // rays from the hit, the reflected counterpart of the primary
                // Phase B gather fallback. The env fill is sky only; in an
                // enclosed room with a black background it is black, and the
                // floor under a sphere, mirrored in that sphere's lower half,
                // showed the probe-cell-shaped starved region as a black patch
                // (vulkan_showcase). Reflection hits are temporally accumulated
                // like the emitter NEE they already sample stochastically.
                // First bounce of a smooth reflector only (gReflStarvedFill).
                starvedW = (b == 0) ? gReflStarvedFill : 0.0;
                if (starvedW > 0.0 && probeTrust < 0.99) {
                    const vec3 up = abs(hitN.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
                    starvedT = normalize(cross(up, hitN));
                    starvedB = cross(hitN, starvedT);
                    fillRays = kRR ? 1 : 2;// RR integrates one
                }
            } else if (gSeenThroughHits) {
                // Seen through glass or a blend surface: lit as seen beside it.
                const vec3 LUMW = vec3(0.2126, 0.7152, 0.0722);
                probeFill = probeIrradianceOpen(hitP + hitN * SHADOW_EPS, hitN, hitN, conf, ambVis) * (1.0 / PI);
                if (b == 0 && paneGathers < kPaneGatherHits) {
                    // The primary shade's rule (Phase B in main()), its numbers:
                    // the probes' estimate stands from conf 0.5, the hit's own
                    // gather takes over under it, fully below 0.25.
                    ++paneGathers;
                    paneShade = true;
                    gatherW = 1.0 - smoothstep(0.25, 0.5, conf);
                    // How much of the environment the hit has, for the env
                    // cap-off: the probe/env ratio where the probes measured
                    // (the envSpecVis construction, 1 where they did not), the
                    // gather's escaped share where it ran. Not for the scene
                    // ambient (ambVis): under a black environment the ratio is
                    // 0, and all that stood behind glass was black.
                    skyVis = mix(1.0, clamp(dot(probeFill, LUMW) / max(dot(hitEnvFill, LUMW), 1e-5), 0.0, 1.0),
                                 smoothstep(0.0, 0.1, conf));
                    if (gatherW > 0.0) {
                        // The traced share of that fill: kPaneFillRays rays from the
                        // hit (sky where they escape, the sunlit bounce and the probe
                        // field where they land). Under DLSS Ray Reconstruction the
                        // fixed set's reason is gone: RR is the history the pane
                        // lacked, one ray drawn fresh per pixel and per frame.
                        paneFill = true;
                        fillRays = kRR ? 1 : kPaneFillRays;
                        const uvec2 at = SHADE_THREAD;
                        paneSeed = pcgHash(at.x + pcgHash(at.y + pcgHash(pc.frame * 2654435761u + 11u)));
                    }
                }
            }
            // else: the water's floor (shadeWater's refracted ray), the env
            // fill's shape; the probes measure the air, not the column.
        }
        vec3  fillSum  = vec3(0.0);
        float fillMiss = 0.0;
        const vec3 fillOrg = hitP + hitN * SHADOW_EPS;
        for (int s = 0; s < fillRays; ++s) {
            vec3 fd;
            if (paneFill) {
                fd = paneFillDir(hitN, s, paneSeed);
            } else {
                const float u1  = rnd(seed);
                const float phi = TWO_PI * rnd(seed);
                const float r   = sqrt(u1);
                fd = normalize(starvedT * (r * cos(phi)) + starvedB * (r * sin(phi))
                               + hitN * sqrt(max(0.0, 1.0 - u1)));
            }
            bool fMissed;
            // envInt 1.0: the replaced env fill is unscaled as well (and through
            // glass it is transmitted light, not the pane's IBL).
            fillSum += giRadiance(fillOrg, hitN, -d * tHit, fd, doShadows, maxLod, seed, fMissed, 1.0);// uncapped, as the gather
            if (fMissed) fillMiss += 1.0;
        }
        if (probesEnabled()) {
            if (probeHitFill) {
                if (fillRays > 0)
                    hitDiffInd = mix(hitDiffInd, fillSum * (1.0 / float(fillRays)) + hitAmbient * ambientShare(fillMiss / float(fillRays)), starvedW);
                hitDiffInd = mix(hitDiffInd, probeFill + hitAmbient * ambientShare(ambVis), probeTrust);
            } else if (gSeenThroughHits) {
                if (paneShade) {
                    vec3 fill = probeFill;
                    if (paneFill) {
                        const vec3  gathered = fillSum * (1.0 / float(fillRays));
                        const float open     = fillMiss / float(fillRays);
                        fill   = mix(probeFill, gathered, gatherW);
                        skyVis = mix(skyVis, open, gatherW);
                        ambVis = mix(ambVis, open, gatherW);
                    }
                    hitDiffInd = mix(fill, probeFill, conf) + hitAmbient * ambientShare(ambVis);
                    hitEnvVis  = skyVis;
                } else {
                    // What the hit mirrors, and a blend layer past the ones
                    // that gathered: the reflection callers' fill above, with
                    // no rays (their starved share is the env fill).
                    hitDiffInd = mix(hitDiffInd, probeFill + hitAmbient * ambientShare(ambVis), smoothstep(0.0, 0.25, conf));
                    hitEnvVis  = 1.0;
                }
            }
        }
        // A hit UNDER the water gets the sky through the column over it. This
        // is the hull seen from the air: shadeWater's refracted ray lands here,
        // and with the fill above at full strength at any depth the hull came
        // back up as itself. After the probe blend: the probes measure the sky
        // as the air has it and know nothing of the water.
        hitDiffInd = murkAmbient(hitDiffInd, hitP, hitN);
        // gReflEmitterScale hands an emitter's reflected glow to emissiveSpecNEE;
        // a glow-only emissive (kGeomFlagGlowOnly) is in no emitter list, so it
        // keeps all of it here. A light the strata are too sparse for keeps its
        // share (gReflEmitterRayShare), read for the light this instance is.
        //
        // Only the caller's own lobe, though: before the trace's first
        // reflective bounce (b == 0). An emitter met after a bounce is what the
        // surface the ray bounced off mirrors, and no NEE drew it: the hit
        // shade's emitter NEE is diffuse-only (emissiveNEE), so a rough METAL
        // there gets its whole highlight from this ray. Scaled out at every
        // depth, it went nowhere: gltf-research-scenes' glass-of-water lights a
        // metal floor and a metal backdrop with one emissive panel behind the
        // camera, and the floor, a blurred mirror of the backdrop's highlight in
        // the path tracer, drew black.
        float hEmScale = (b == 0) ? gReflEmitterScale : bounceEmScale;
        if ((geoms[hitId].flags & kGeomFlagGlowOnly) != 0u) {
            hEmScale = 1.0;
        } else if (any(notEqual(gReflEmitterRayShare, uvec2(0u))) && any(greaterThan(hEmissive, vec3(0.0)))) {
            const uint hitLight = emLightOfInstance(hitId);
            if (hitLight != kEmNoLight) hEmScale = mix(hEmScale, 1.0, emRayShareOf(gReflEmitterRayShare, hitLight));
        }
        // Along the view ray and before any bounce the hit is in this pixel's
        // column of cluster cells, at its own depth (a perspective view's: the
        // grid's slices are view-space depth from the eye).
        if (gTraceAlongView && b == 0 && cam.camAux.x < 0.5)
            gHitClusterCell = clusterCellBase(ivec2(SHADE_THREAD),
                                              max(dot(hitP - gPrimaryOrigin, cam.camAux.yzw), 0.0));
        // What a thin pane or a blend sheet shows takes the sun's soft shadow
        // in one pattern for every pixel (sunShadowVis says why, and why solid
        // glass does not yet).
        gSunFixedPattern = gTraceAlongView && !cheapHits;
        gShadingHit      = true;
        gLitPicture      = hm.alphaCutoff < 0.0;
        radiance += tput * hitAlpha * shadeDiffuseDirect(hitP, hitN, hitV, hAlbedo, hRough, hMetal,
                                              hEmissive * hEmScale,
                                              doShadows, hitDiffInd,
                                              hm.sheenColor, hm.sheenRoughness,
                                              dielectricF0(hm.ior, hm.specularIntensity, hm.specularColor),
                                              hm.iridescence, hm.iridescenceIOR, hm.iridescenceThicknessNm, seed,
                                              /*addEmissive=*/true,// reflected hit: no per-pixel RIS pick → coherent emissiveNEE
                                              /*cheapHit=*/cheapHits);// caller decides (see header comment)
        if (hm.translucency > 0.0 && hm.hair <= 0.0 && hm.skin <= 0.0)
            radiance += tput * hitAlpha * leafGlow(hitP, hitN, hitV, hAlbedo, hm.translucency, hm.translucencyColor, true, doShadows, false, 1.0);
        gHitClusterCell  = kNoClusterCell;
        gSunFixedPattern = false;
        gShadingHit      = false;
        gLitPicture      = false;

        // Pass-through hit composited — carry the remainder on along the same
        // ray (or, through a solid, the bent one). No specular continuation
        // for the layer itself (its weighted diffuse is the visually dominant
        // term).
        if (passThrough) {
            tput *= hitPass;
            if (max(max(tput.r, tput.g), tput.b) < 0.02) break;
            if (passBent) {
                legEyeDist = hitEyeDist;
                d = passDir; o = passFrom; legOrigin = o; bent = true;
                fineLeg = true;
            } else if (passFine) {
                o = passFrom; fineLeg = true;
            } else {
                o = o + d * (tHit + 1e-3);
            }
            continue;
        }

        const float hitNdotV = max(dot(hitN, hitV), 1e-4);
        const vec3  hitF0 = mix(dielectricF0(hm.ior, hm.specularIntensity, hm.specularColor), hAlbedo, hMetal);
        const vec2  hitAB = envBRDFApprox(hitNdotV, hRough);
        const vec3  specW = envSpecularWeight(hitF0, hitAB);// specular throughput for the next bounce
        const vec3  hitR  = reflect(-hitV, hitN);
        // The emitters a GLOSSY hit mirrors, sampled over its lobe as the
        // primary samples them (emissiveSpecNEE, the same specNEET ramp). The
        // hit's own emitter NEE is diffuse-only (emissiveNEE), and the bounce
        // below goes along the exact mirror direction, so a rough metal lit by
        // an area light showed its highlight only where the mirror ray landed
        // on the light: gltf-research-scenes' glass-of-water, whose backdrop is
        // a rough metal mirroring one emissive panel behind the camera, drew
        // that backdrop black wherever its glass and water were in front of
        // it. Sharp traces only (glass and refraction, cheapHits false): the
        // blurred reflection channel keeps its cheaper bounce. The bounce's
        // emitter hit keeps what this NEE did not draw (bounceEmScale).
        float hSpecNEET = 0.0;
        if (!cheapHits && pc.emissiveCount > 0u && max(max(specW.r, specW.g), specW.b) >= 0.02) {
            hSpecNEET = smoothstep(0.10, 0.25, hRough);
            if (hSpecNEET > 0.0) {
                uvec2 unusedShare;
                radiance += tput * hSpecNEET
                          * emissiveSpecNEE(hitP, hitN, hitV, hitNdotV, hitF0, hRough, doShadows, 0.0, unusedShare);
            }
        }
        // Stop bouncing on rough surfaces, the last bounce, or when the specular
        // throughput is negligible — cap off with prefiltered-env specular.
        if (b >= REFL_MAX_BOUNCES - 1 || hRough > 0.35 ||
            max(max(specW.r, specW.g), specW.b) < 0.02) {
            // Transmission retrace: the split-sum env cap-off takes the same
            // surface sky-visibility scale as the diffuse fill (a rough metal
            // behind glass has no diffuse — this term is its whole shade).
            radiance += tput * specW * murkAmbient(sampleEnvLod(hitR, hRough * maxLod), hitP, hitR)
                      * hitEnvVis;
            break;
        }
        // Continue the reflection one bounce deeper, along the mirror direction
        // (one Fibonacci sample is the mirror: ggxHalfVectorFib).
        bounceEmScale = 1.0 - hSpecNEET;
        ++b;// a glossy hit's reflective bounce (the water's mirror is the other)
        tput      *= specW;
        d          = (hRough < 0.08) ? hitR : sampleGGXReflectionFib(hitV, hitN, hRough, 0, 1);
        if (dot(d, hitN) <= 0.0) d = hitR;
        o          = hitP + hitN * SHADOW_EPS;
        legOrigin  = o;
        legEyeDist = hitEyeDist;
        curMissLod = hRough * maxLod;
    }
    // STEP budget exhausted — the ray threaded REFL_MAX_STEPS surfaces without
    // one of them ever stopping it. d and curMissLod still describe the live
    // ray, so terminate on the environment exactly as the miss branch would
    // (returning black here is what put dark dots in grazing ocean
    // reflections). At 12 steps this fires rarely enough not to be a visible
    // answer in its own right; at 3 it fired constantly, and a frequent wrong
    // answer is a visible artifact whichever colour it is.
    // Every shading exit break's first, so this can never double-count.
    if (step >= REFL_MAX_STEPS) {
        if (lastCutout.x >= 0.0) {
            // Exhausted INSIDE a stack of cutouts (a canopy). The ray did not
            // reach the sky; it is buried in foliage, which is dark and lit by
            // the sky it can still partly see, not the sky itself. Terminating
            // on the environment here painted every dense reflected canopy in
            // the fjord water with white blotches (the "white tree
            // reflections", 2026-09-05): a canopy is exactly the place a ray
            // threads the most cutout texels, so the budget ran out there
            // routinely, not rarely. Shade the last leaf we passed as an
            // opaque diffuse surface facing the ray, under sky+ambient only.
            const vec3 nFace = -d;
            const vec3 fill = sampleEnvDiffuse(nFace) + lights.ambient + hemiAmbient(nFace);
            radiance += tput * lastCutout * fill * (1.0 / PI) * envInt;
            // It is a HIT, and the callers must hear so. gTraceHitT stayed -1
            // here (no shaded hit committed), which reads as "escaped to the
            // sky": the callers that put the air on the reflected leg then gave
            // this leaf the sky's fog, saturated at a grazing ray, and the
            // white canopy blotches came back as a white seam along every
            // fogged shoreline's reflected treeline.
            if (gTraceHitT < 0.0) gTraceHitT = lastCutoutT;
        } else if (b == 0 && !bent && gTraceDeferMiss) {
            gTraceMissTput = tput;// the caller shades it, as in the miss branch
        } else {
            radiance += tput * sampleEnvLod(d, curMissLod) * envInt;
        }
    }
    // A moving-caster SHADOW inside the reflected content is moving content just
    // like the mover itself: the shadow rays at the reflected hits committed on
    // a currently-MOVING mesh, so the reflected radiance carries a shadow that
    // slides frame-to-frame while the reflecting surface's reproject tracks the
    // surface — without this the swept reflected shadow ACCUMULATES as ghost
    // echoes on glossy floors (hitMoved alone can't see it: the hit is the
    // static surface CARRYING the shadow, not the mover). Fold it into the same
    // hard-reset; when the caster stops the flag drops and accumulation resumes.
    if (gShadowMovingOccluder) gTraceHitMoved = true;
    // So is what the ray saw THROUGH a moving or deforming surface: the hit is
    // static (the table behind a glass of water) but the water the ray crossed
    // to it is made anew every frame. Seen through glass under a still camera
    // the history otherwise kept up to 512 frames of it: the jug's stream stood
    // in the water as a dark column, and the pour's churned surface as frost,
    // for seconds after the water had settled.
    if (throughMoved) gTraceHitMoved = true;
    return radiance;
}

// The direct light leaving a GI hit toward the surface the ray came from (V):
// giHitDirect's diffuse (the same loops, the same pick, the same emitter NEE),
// and where `glossy` the specular lobe of the sun and the lamps, on the same
// shadow ray (evalLight with no albedo; F0 = mix(0.04, albedo, metalness), so a
// metal reflects instead of reading black). The roughness the caller passes is
// floored at kGiSpecRoughFloor: a 1-spp gather ray that lands on a mirror just
// inside a lamp's glint brings back the lamp, a spike no denoiser averages away,
// so the bounce is roughened, as path tracers do on their later bounces; the
// lobe keeps its energy, its peak spreads. The emitters' light is not taken over the
// lobe's shape (emissiveSpecNEE at every GI hit cost 0.15-0.65 ms of the shade at 540
// rows): `soft`, what the hit returns of light from all round, is diff and the lobe's
// albedo over pi, so a room of emitters loses none of it at a bounce. giHitDirect
// stays as it is for the probe rays. A leaf's thru and allN: gi_bounce.glsl; open:
// whether the probes may be asked on the side allN (leaf_side.glsl).
#include "leaf_side.glsl"
#ifdef SHADE_FAST
const float kGiSpecRoughFloor = 0.5;// no denoiser behind it, the mean of some frames only: an eighth of the peak
#else
const float kGiSpecRoughFloor = 0.3;
#endif
vec3 giHitLit(vec3 hitP, vec3 hitN, vec3 shadowOrig, vec3 diff, vec3 thru, vec3 allN, vec3 soft, bool glossy, vec3 V, vec3 F0,
              float rough, bool doShadows, inout uint seed, out bool open) {
    vec3 lit = vec3(0.0);
    open     = true;
    const bool leaf = any(greaterThan(thru, vec3(0.0)));
    const float NdotV = max(dot(hitN, V), 1e-4);
    const uint nLights = lights.dirCount + lights.pointCount + lights.spotCount;
    // With lamps past the UBO's lists the hit's lights are a selection out of
    // the cluster buffer's, all of them (hit_lamps.glsl says why and how).
    const bool allLamps = lampsPastUbo();
    const bool selLamps = allLamps;
    const bool pickOne  = !allLamps && nLights > 8u;
    float wL = 1.0;
    const uint pick = pickOne ? pickAnalyticLight(hitP, seed, wL) : 0xFFFFFFFFu;
    HitLights sel = noHitLights();
    if (selLamps) sel = pickHitLights(hitP, hitN, leaf, kGiHitLampExact, seed);
    // One loop over the four kinds, in the order they were four loops (the sun
    // and the other directional lights, the selection's lamps, the UBO's point
    // and spot lists), and the look behind a leaf last, so one shadow ray and one lobe: each inline ray-query
    // site costs the driver's compile on its own, and giHitLit is inlined into
    // every copy of giRadiance.
    const uint nDir   = lights.dirCount;
    const uint nLamp  = selLamps ? 4u : 0u;
    const uint nPoint = allLamps ? 0u : lights.pointCount;
    const uint nSpot  = allLamps ? 0u : lights.spotCount;
    const uint nAll   = nDir + nLamp + nPoint + nSpot;
    const uint nRays  = nAll + (leaf && dot(allN, hitN) < 0.0 ? 1u : 0u);
    for (uint j = 0u; j < nRays; ++j) {
        const bool sun   = j < nDir;
        const bool side  = j == nAll;
        vec3       L     = vec3(0.0);
        float      tMax  = 1e30;
        float      ndl   = 0.0;
        float      atten = 1.0;
        float      w     = wL;
        vec3       color = vec3(0.0);
        vec3       leg   = vec3(1.0);
        if (sun) {
            const uint i = j;
            if (pickOne && i != pick) continue;
            if (selLamps) {
                w = hitLightComp(sel, i);
                if (w <= 0.0) continue;
            }
            L   = normalize(lights.dirLights[i].direction);
            leg = giSunLeg(hitP, L);
            ndl = dot(hitN, L);
            if (ndl <= 0.0 && !leaf) continue;
            color = lights.dirLights[i].color;
        } else if (side) {
            L = allN; tMax = leafSideReach(hitP);
        } else if (j < nDir + nLamp) {
            // The selection's lamps: the spot case below on the cluster record (a
            // point light's cone term is exactly 1).
            const uint ci    = j - nDir;
            uint       li    = ci;
            float      wLamp = 1.0;
            if (selLamps) {
                if (sel.comp[ci] <= 0.0 || sel.idx[ci] < lights.dirCount) continue;
                li    = min(sel.idx[ci] - lights.dirCount, pc.clusterLightCount - 1u);
                wLamp = sel.comp[ci];
            }
            vec3        toL  = clusterLights[li].position - hitP;
            const float dist = length(toL);
            if (dist < 1e-4 || lampPastReach(li, dist)) continue;
            toL /= dist;
            ndl = dot(hitN, toL);
            if (ndl <= 0.0 && !leaf) continue;
            const float spotAtten = smoothstep(clusterLights[li].cosAngleOuter, clusterLights[li].cosAngleInner,
                                               dot(-toL, clusterLights[li].direction));
            if (spotAtten <= 0.0) continue;
            atten = spotAtten / max(distFalloff(dist, clusterLights[li].decay), 0.01);
            atten *= lightRangeWindow(dist, clusterLights[li].range);
            if (atten <= 1e-6) continue;
            L = toL; tMax = dist - 1e-2; color = clusterLights[li].color; w = wLamp;
        } else if (j < nDir + nLamp + nPoint) {
            const uint i = j - nDir - nLamp;
            if (pickOne && (lights.dirCount + i) != pick) continue;
            vec3        toL  = lights.pointLights[i].position - hitP;
            const float dist = length(toL);
            if (dist < 1e-4) continue;
            toL /= dist;
            ndl = dot(hitN, toL);
            if (ndl <= 0.0 && !leaf) continue;
            atten = 1.0 / max(distFalloff(dist, lights.pointLights[i].decay), 0.01);
            atten *= lightRangeWindow(dist, lights.pointLights[i].range);
            if (atten <= 1e-6) continue;
            L = toL; tMax = dist - 1e-2; color = lights.pointLights[i].color;
        } else {
            const uint i = j - nDir - nLamp - nPoint;
            if (pickOne && (lights.dirCount + lights.pointCount + i) != pick) continue;
            vec3        toL  = lights.spotLights[i].position - hitP;
            const float dist = length(toL);
            if (dist < 1e-4) continue;
            toL /= dist;
            ndl = dot(hitN, toL);
            if (ndl <= 0.0 && !leaf) continue;
            const float spotAtten = smoothstep(lights.spotLights[i].cosAngleOuter, lights.spotLights[i].cosAngleInner,
                                               dot(-toL, lights.spotLights[i].direction));
            if (spotAtten <= 0.0) continue;
            atten = spotAtten / max(distFalloff(dist, lights.spotLights[i].decay), 0.01);
            atten *= lightRangeWindow(dist, lights.spotLights[i].range);
            if (atten <= 1e-6) continue;
            L = toL; tMax = dist - 1e-2; color = lights.spotLights[i].color;
        }
        const float vis = doShadows || side ? shadowVis(leaf ? hitP + L * SHADOW_EPS : shadowOrig, L, tMax) : 1.0;
        if (side) {
            open = vis > 0.0;
            break;
        }
        const vec3  rad = sun ? color * (vis * w * leg) : color * (atten * vis * w);
        lit += hitLobe(diff, thru, ndl) * rad;
        if (glossy && ndl > 0.0) lit += evalLight(hitN, V, L, NdotV, F0, vec3(0.0), rough, 0.0, vec3(0.0), 0.0) * rad;
    }
    lit += soft * emissiveIrradiance(hitP, allN, 2, doShadows, seed);
    return lit;
}

// CHEAP 1-bounce diffuse GI — replaces the recursive traceRadiance on the GI
// path. One ray; on a hit, shade with ONLY direct sun/point/spot (one shadow ray
// each) + the hit's own emissive + a small-sample emitter NEE. NO specular lobe
// and NO further bounces. That removes both the COST (the 3-bounce recursion +
// 16-sample emissiveNEE per bounce, which dominate in emitter-heavy scenes) and
// the FIREFLIES (the specular continuation catching the sun via a glossy hit).
// Diffuse GI is what the cosine gather integrates anyway. The hit gets NO env
// fill: the 2nd-bounce sky comes from the gather's OWN rays that MISS — so
// enclosed scenes don't leak sky while open scenes still get it.
// orgN: the geometric normal of the surface the ray leaves, on the side it
// leaves from (the probe term of a short hit is looked up there). orgClear: the
// vector from that surface to where it is seen from, which nothing crosses.
#ifdef GI_RAY_GOES_ON
// For a caller that sends the ray on from a metal it has met (fast_metal.comp): asked for with `ask`, and then told of here. What
// giRadiance brings lacks the light round the metal, which the next ray is to find: it counts by `weight`.
struct GiOn {
    bool  ask, met;
    vec3  P, N, weight;
    float rough;
};
GiOn gGiOn = GiOn(false, false, vec3(0.0), vec3(0.0), vec3(0.0), 1.0);
#endif
bool airStopsBounce(vec3 from, vec3 dir, float tHit, bool doShadows, inout uint seed, out vec3 light);// deferred_shade_60_fog_volumetrics.glsl
vec3 airOnSkyBounce(vec3 sky, vec3 from, vec3 dir, bool doShadows, inout uint seed);
vec3 airGlowOnSky(float beside, vec3 from, vec3 dir, bool doShadows, inout uint seed);
bool airOnBounce(vec3 from);
vec3 applySkyFog(vec3 sky, vec3 dir, float fromY, float open);
vec3 giRadiance(vec3 origin, vec3 orgN, vec3 orgClear, vec3 dir, bool doShadows, float maxLod, inout uint seed, out bool missed, float envInt) {
    missed = false;
#ifdef SHADE_FAST
    gGiSky = vec4(0.0);
#endif
    gGiRayHitMoved = false;// set below on a 1-bounce hit on a MOVING mesh (GI dwell cut)
    rayQueryEXT rq;
    // The sea sends the ray on (sea_bounce.glsl): o and dir are the leg in hand,
    // tput what its end counts for, rad what the water in front of it sends back.
    vec3      o = origin, tput = vec3(1.0), rad = vec3(0.0);
    float     tMax = 1e30, seaF = 0.0;
    int       sea = kSeaNone;
    bool      milk = false;// the ray ended in the water itself: shaded at seaP as a diffuse body
    bool      deep = false;// ... or found no bed: rad is all there is, and sky what the sheet mirrors
    vec3      sky = vec3(0.0);
    vec3      seaP = vec3(0.0), seaN = vec3(0.0), milkDiff = vec3(0.0);
    SeaColumn col;
    bool      first = true;// no sea met yet
    uint      haired = 0u;
    for (int leg = 0;; ++leg) {
        // kRayMaskOpaque: the cheap GI bounce passes through blend decals/glass and
        // shades the opaque surface behind them (shading a decal quad as an opaque
        // dark wall painted indirect darkening onto its receiver). A cutout's
        // transparent texel is passed too when the indirect cutout test is on
        // (traceIndirect); force-opaque otherwise, as it was.
        traceIndirect(rq, gl_RayFlagsNoneEXT, kRayMaskOpaque, o, 1e-3, dir, tMax);
        if (leg == 0) haired = gHairCrossed; else gHairCrossed = haired;// the caller's: the cards round the origin
        const bool hit = rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT;
        if (!hit && sea != kSeaDown) {
            missed = sea == kSeaNone;// sky visible along this ray — feeds the openness estimate
#ifdef SHADE_FAST
            const vec3 sky = gGiLobe.w >= 0.0 ? sampleEnvLod(dir, gGiLobe.w) : sampleEnvDiffuse(dir);
            if (missed) gGiSky = vec4(airOnBounce(o) ? applySkyFog(sky * envInt, dir, o.y, 1.0) : sky * envInt, 1.0);
            // (What the haze itself sends back is not the sky's, and a reflection's ray asks for it every time.)
            if (missed && gGiLobe.w >= 0.0 && airOnBounce(o)) return gGiSky.xyz + airGlowOnSky(0.0, o, dir, doShadows, seed);
#else
            const vec3 sky = sampleEnvDiffuse(dir);// escaped → sky (the env 1st-bounce term)
#endif
            return missed ? tput * airOnSkyBounce(sky * envInt, o, dir, doShadows, seed) : tput * sky;
        }
        const int   id    = hit ? rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true) : 0;
        const bool  water = hit && seaSheet(id);
        const float t     = hit ? rayQueryGetIntersectionTEXT(rq, true) : tMax;
#ifdef SHADE_FAST
        if (leg == 0) gGiRayT = t;
#endif
        vec3 air;
        if (leg == 0 && airStopsBounce(o, dir, t, doShadows, seed, air)) return air;
        if (sea == kSeaDown) {
            // Under the sheet: the bed, or none in reach (a crest the ray comes out of is none).
            const bool  bed   = hit && !water;
            const float way   = bed ? t : 1e6;// (milky water glows from deeper than a bed is looked for)
            const float share = seaScatterShare(col);
            if (share > 0.0 && rnd(seed) < share) {
                milk     = true;
                milkDiff = seaScatterDiff(col, share, seaF, way);
                break;
            }
            if (!bed) {
                deep = true;
                rad  = tput * col.body;
                break;
            }
            vec3 veil;
            const vec3 through = seaBedSeen(col, dir, way, veil);
            rad  = tput * veil;
            tput *= through;
            break;
        }
        if (!water) break;
        if (leg == 0) gGiRayHitMoved = (geoms[id].flags & kGeomFlagMoved) != 0u;
        const int    seaPrim = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        const mat4x3 seaW2o  = rayQueryGetIntersectionWorldToObjectEXT(rq, true);
        vec2 seaUv;
        fetchHit(id, seaPrim, rayQueryGetIntersectionBarycentricsEXT(rq, true), seaW2o, seaN, seaUv);
        if (!seaFromAir(id, seaPrim, seaW2o, dir, seaN)) {// from under it: on into the air
            if (leg >= kSeaLegs) {// wave after wave: the sky past them
                missed = sea == kSeaNone;
                const vec3 past = tput * sampleEnvDiffuse(dir) * (missed ? envInt : 1.0);
#ifdef SHADE_FAST
                if (missed) gGiSky = vec4(past, 1.0);
#endif
                return past;
            }
            o += dir * (t + seaStep(t));
            first = false;
#ifdef SHADE_FAST
            if (sea == kSeaNone) gGiRayT = 1e30;// it is no lid (rtao.comp), and the rest of the way is not looked at
#endif
            continue;
        }
        const MaterialDesc wm = entryMat(id);
        seaP = o + dir * t;
        seaF = seaMirrorShare(wm.ior, dir, seaN);
        first = false;
        const float off  = max(SHADOW_EPS, t * 1e-4);
        const bool  last = sea == kSeaMirror || leg >= kSeaLegs;// the mirror ray met the next wave: no more rays
        if (!last && rnd(seed) < seaF) {
            sea = kSeaMirror;
            o   = seaP + seaN * off;
            dir = seaMirrorDir(dir, seaN);
            continue;
        }
        const vec3 down = seaDownDir(dir, seaN, wm.ior);
        col = giSeaColumn(wm, -dir, down, giSeaLight(maxLod));
        sea = kSeaDown;
        if (last || col.reach <= 0.0) {
            deep = true;
            rad  = tput * col.body * (last ? 1.0 - seaF : 1.0);
            if (last) sky = tput * seaF * sampleEnvDiffuse(seaMirrorDir(dir, seaN));
            break;
        }
        o    = seaP - seaN * off;
        dir  = down;
        tMax = col.reach;
    }
    // What stands over the water takes its share of the light in it. Asked here,
    // once: in the loop the one probe read cost a harbour about a millisecond.
    float cover = 1.0;
    if (sea == kSeaDown) {
        cover = giSeaCover(seaP, vec2(rnd(seed), rnd(seed)));
        rad  *= cover;
    }
    if (deep) return rad + sky;
    // The surface the ray ended on, or the milky water (seaP) in its stead.
    int   hitId = 0;
    vec3  hitP = seaP, hitN = seaN, diff = milkDiff, hF0 = vec3(0.04), glow = vec3(0.0), thru = vec3(0.0);
    float hRough = 1.0, tHit = 0.0;
    bool  glossy = false;
    if (!milk) {
        hitId  = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
        const MaterialDesc hm     = entryMat(hitId);
        const int    primId = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        const vec2   bary   = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        tHit                = rayQueryGetIntersectionTEXT(rq, true);
        const mat4x3 w2o    = rayQueryGetIntersectionWorldToObjectEXT(rq, true);
        vec2 hitUv;
        fetchHit(hitId, primId, bary, w2o, hitN, hitUv);

        const vec3 hAlbedo = hitTex(hm.albedoTexIndex, hm.uvTransform, hitUv, hm.albedo) * fetchVertexColor(hitId, primId, bary);
        if (first) gGiRayHitMoved = (geoms[hitId].flags & kGeomFlagMoved) != 0u;// moving 1-bounce hit (before the unlit early-out — those count too)
        if (hm.roughness < 0.0) return rad + tput * hAlbedo;// unlit hit (e.g. a pure-emissive proxy)

        if (dot(hitN, -dir) < 0.0) hitN = -hitN;
        hitP = o + dir * tHit;
        // Metalness = factor × TEXTURE (blue channel), like traceRadiance's hits.
        // glTF defaults metallicFactor to 1.0 and masks dielectrics in the map
        // (Khronos Sponza: 24/25 materials) — the raw factor alone made
        // (1 − metalness) zero the diffuse albedo, silently killing the whole
        // 1-bounce gather on such assets (the "corridor renders near-black" bug).
        float hMetal = clamp(hm.metalness, 0.0, 1.0);
        if (hm.metalnessTexIndex >= 0)
            hMetal *= textureLod(albedoMaps[nonuniformEXT(clamp(hm.metalnessTexIndex, 0, int(kMaxMaterialTextures) - 1))],
                                 (hm.uvTransformRoughMetal * vec3(hitUv, 1.0)).xy, 0.0).b;
        diff = hAlbedo * (1.0 - hMetal) * (1.0 / PI);
        if (hm.translucency > 0.0 && hm.hair <= 0.0 && hm.skin <= 0.0)
            thru = leafThrough(hm.translucency, hm.translucencyColor, hAlbedo, hAlbedo * (1.0 - hMetal)) * (1.0 / PI);

        // Emitter EMISSION is SUPPRESSED in the GI bounce. The DIRECT term (emitter → the
        // shaded surface) is owned by ReSTIR DI / emissiveNEE at the primary, so re-adding
        // the emitter's glow when a GI ray lands on it DOUBLE-COUNTS the direct light — a
        // path tracer's MIS prevents exactly this; the cheap GI has no MIS. The hit's
        // DIFFUSE bounce (loops below) + its own emitter-NEE (emissiveIrradiance) stay —
        // that's legitimate INDIRECT. Same principle as gSuppressReflEmitter for reflections.
        // Was `lit = hEmissive`, which over-brightened every emitter-lit surface (worst where
        // GI rays point at the emitter — e.g. a floor under it = the floor>wall over-count).
        // Analytic lights + emitter NEE at the hit: giHitLit, giHitDirect's diffuse
        // (which the probe rays share) and the glossy lobe below.
        // GLOSSY BOUNCE: the hit's specular lobe toward the surface the ray left,
        // metals included, on the shadow rays the diffuse traces. Lambert alone
        // dropped every glint the sun and the lamps make off varnish, tile and metal,
        // and the bounce saw a metal as black: the research scenes' classroom, its
        // sun on varnished desks, read 29.5 % median error against the path tracer,
        // 21.6 % with the lobe, for under 0.05 ms. Water is left to the reflection
        // path: its glint would be a lone spike in a diffuse gather.
        glossy = geoms[hitId].foamAddress == 0ul;
        if (glossy) {
            hRough = clamp(hm.roughness, 0.0, 1.0);
            if (hm.roughnessTexIndex >= 0)
                hRough *= textureLod(albedoMaps[nonuniformEXT(clamp(hm.roughnessTexIndex, 0, int(kMaxMaterialTextures) - 1))],
                                     (hm.uvTransformRoughMetal * vec3(hitUv, 1.0)).xy, 0.0).g;
        }
        hF0 = mix(vec3(0.04), hAlbedo, hMetal);
#ifdef GI_RAY_GOES_ON
        gGiOn.met = gGiOn.ask && first && glossy && hMetal > 0.5;
#endif
        // A glow-only emissive (setEmissiveCastsLight, kGeomFlagGlowOnly) is in no
        // emitter list, so neither ReSTIR DI nor any NEE above carries its light:
        // a GI ray that lands on it is the one path its glow has to what is near
        // it. Keep its emission here, where every other emitter's is suppressed.
        if ((geoms[hitId].flags & kGeomFlagGlowOnly) != 0u)
            glow = hitTex(hm.emissiveTexIndex, hm.uvTransformEmissive, hitUv, hm.emissive * hm.emissiveIntensity);
    }
    vec3 soft = diff;
    if (glossy) soft += envSpecularWeight(hF0, envBRDFApprox(max(dot(hitN, -dir), 1e-4), hRough)) * (1.0 / PI);
    const vec3 allN = leafSide(hitN, thru, soft, seed);
    bool open;
    vec3 lit = giHitLit(hitP, hitN, hitP + hitN * SHADOW_EPS, diff, thru, allN, soft, glossy, -dir, hF0,
                        max(hRough, kGiSpecRoughFloor), doShadows, seed, open);
    if (milk) return tput * (lit + diff * col.light * cover);
#ifdef GI_RAY_GOES_ON
    if (gGiOn.met) {
        gGiOn = GiOn(true, true, hitP, hitN, PI * (soft - diff), hRough);
        soft  = diff;
    }
#endif
    // PROBE GRID (multi-bounce, on by default): the hit's INDIRECT irradiance from
    // the world-space SH-L1 cache — the bounce 2..∞ light plus the sky the
    // hit actually sees (probe rays that escape through real openings). The
    // direct terms above stay authoritative; the probe stores neither the
    // analytic direct at the hit nor emitter emission, so nothing double-
    // counts (see probe_common.glsl). vec3(0) when probeGrid.enabled == 0.
    // A hit facing the origin across a gap the grid cannot resolve takes the
    // lower of its own lookup and the origin's (probeIrradianceAtHit).
#ifdef SHADE_FAST
    // Nor does the grid know how little of its light gets in where blade stands by blade and log lies on log. A hit nearer than its
    // cells is in the same gap as where the ray left, and the share of the rays from there that get out says how much of that
    // light gets in: the root of it, for what a ray lands on is nearer to the gap's mouth than where it left, and then what the
    // gap's walls send to and fro. (In a slot half as deep as wide to four times as deep, whatever its colour, the grid's light
    // makes what arrives 42 % wrong, and this 10 %.)
    if (first) {
        const float v = mix(1.0, sqrt(gGiRoom), probeNearHit(hitP, tHit));
        soft *= v / (1.0 - min(PI * soft, 0.9) * (1.0 - v));
    }
#endif
    if (open) lit += soft * probeIrradianceAtHit(hitP, allN, origin, orgN, orgClear, first ? tHit : 1e30);
    return rad + tput * (lit + glow);
}
