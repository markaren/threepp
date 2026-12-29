// Split from deferred_shade.comp: thin-shell water shading (RasterFirst),
// in-glass interior transit marching, and refractive glass shading.

// Crest foam triage (-DCREST_FOAM_SCOUT=N, kOceanCrestFoam frames only):
//   1 = a 4 m checker on the rest coordinates q under the raw foam field F,
//   2 = the foam cover as grey. 0 = normal shading.
#ifndef CREST_FOAM_SCOUT
#define CREST_FOAM_SCOUT 0
#endif

// Forward declarations — the underwater medium lives in deferred_shade_60, which
// is included AFTER this file (the split is ordered by what the shade's main()
// needs first, not by call graph). shadeWater's from-below branch needs both:
// the gate, and applyMurk to composite the murk onto its traced reflection leg.
bool camUnderwater();
bool murkLive();
vec3 applyMurkSky(vec3 dir);
bool camPortWetDryEye();
vec3 applyMurk(vec3 col, vec3 ro, vec3 hit);
// The air medium on shadeWater's reflected leg (also deferred_shade_60).
vec3 applyHeteroSurfaceFog(vec3 col, vec2 fuv, float viewDist, vec3 ro, vec3 hit);
vec3 airLegFog(vec3 col, vec3 from, vec3 dir, float hitT, float fromY);
// The Henyey-Greenstein phase the fog/particle/cloud volumetrics all use — the
// water column gets the SAME phase function, not a second one (hg_phase.glsl,
// included by deferred_shade_60).
float hgPhase(float mu, float g);

// ── Water-body IN-SCATTER calibration ───────────────────────────────────────
// kSky ties the in-scatter's skylight source to the SAME scale the analytic
// deep body already uses (`skyLum * 0.35` below), so the two terms are one
// calibration, not two. A fully scattering column (single-scattering albedo
// -> 1, leg >> 1/sigma_t) then in-scatters exactly the skylight the old body
// showed at tint == 1 — it reproduces that brightness rather than adding a
// second, independently scaled copy of it.
const float kWaterInScatterSky = 0.35;
// Forward-scattering water: suspended matter throws light along the ray far
// more than back at it. 0.75 is the fog/cloud family's mid-forward value.
const float kWaterInScatterG = 0.75;
// The HG lobe peaks at 28x isotropic for g = 0.75 (mu -> 1), i.e. looking down
// the sun's own refracted direction. Single scattering has no multiple-bounce
// budget to spend that on, so the spike is capped — the same reasoning as the
// glint loop's fireflyClamp, at the one place it can bite.
const float kWaterInScatterPhaseMax = 8.0;

// The density of a sea's facet normals at cosine ndh to the mean normal:
// Gaussian slopes (Cox and Munk 1954) of variance alpha^2 both axes together,
// as waterBeckmannG1 has them. Normalised as GGX is (its projection on the
// mean plane integrates to one).
float waterBeckmannD(float ndh, float alpha) {
    const float c2 = max(ndh * ndh, 1e-6);
    const float a2 = max(alpha * alpha, 1e-10);
    return exp(-(1.0 - c2) / (c2 * a2)) / (PI * a2 * c2 * c2);
}

// The masking of the water's glints, k = (roughness + 1)^2 / 8.
float waterSmithG1(float NdotX, float k) { return NdotX / (NdotX * (1.0 - k) + k); }

// The water surface's analytic response to ONE light direction: a GGX glint on
// the wave facet plus the clearcoat layer's tighter lobe. shadeWater's
// directional, spot and point loops all evaluate this one lobe, so the three
// light types cannot drift apart on the same water. gaussAlpha > 0: the facet
// lobe is the sea's Gaussian slopes of that alpha (waterBeckmannD) instead,
// the lobe the sun's glints are counted from (waterSunGlints).
float waterGlint(vec3 N, vec3 V, vec3 L, float NdotV, float ndl, float r0,
                 float specRough, float kG, float clearcoat, float ccRough, float gaussAlpha) {
    const vec3  H   = normalize(V + L);
    const float ndh = max(dot(N, H), 0.0);
    const float vdh = max(dot(V, H), 0.0);
    const float Gs  = waterSmithG1(NdotV, kG) * waterSmithG1(ndl, kG);
    const float Fb  = r0 + (1.0 - r0) * pow(1.0 - vdh, 5.0);
    const float D   = gaussAlpha > 0.0 ? waterBeckmannD(ndh, gaussAlpha) : distGGX(ndh, specRough);
    float spec = D * Gs * Fb / max(4.0 * NdotV * ndl, 1e-4);
    if (clearcoat > 0.0) {
        const float Fc = 0.04 + 0.96 * pow(1.0 - vdh, 5.0);
        spec += clearcoat * distGGX(ndh, ccRough) * Gs * Fc / max(4.0 * NdotV * ndl, 1e-4);
    }
    return spec;
}

// ── DISCRETE SUN GLINTS ─────────────────────────────────────────────────────
// A directional light's lobe on the water is the MEAN of what the water under
// a pixel reflects of it. The light actually comes off it at specular points,
// the places where the rippled surface's slope sweeps through the light's
// mirror slope: on curved centimetre waves there are many, each an image of
// the sun shrunk by the curvature. Their number in the pixel's footprint is
// Poisson with mean (Longuet-Higgins 1960: the slope density at the mirror
// slope times the curvature's mean |det|)
//     lambda = footprint area * kGlintPoints * D(h) (n.h) / (4 v.h),
// D the sea's own slopes, Gaussian (Cox and Munk 1954; waterBeckmannD), of
// the lobe's variance: GGX's tail, ten times as heavy, put bright points all
// over the near water far off the glitter path, where a sea has next to none.
// The pixel shows the lobe times the k points' light over lambda (each
// point's light heavy-tailed, glintPointsLight): the same mean everywhere,
// but where lambda is small (the near water, the edge of the glitter path) it
// is dark with bright points, as a sea glitters, and where it is large (far
// off, the middle of the path) it is the sheen it was.
// Each point is an image of the light's disc (pc.sunTanHalfAngle): of the
// water's area a share  cover = D(h) (n.h) / (4 v.h) * pi tan^2(radius)
// mirrors some of the disc. A small sun's images are specks; a veiled sun's
// (a cloud deck's 5 degrees) are blots that overlap, and where they cover the
// water the glitter is a sheen (the pixel's spread as a Boolean model of
// blots has it, waterSunGlints).
// kGlintPoints is set by eye (2026-11-25, a sheltered bay and an open sea from a
// deck, a USV and a drone, 3 to 14 m/s): Longuet-Higgins' count for
// capillaries is some 10^3 to 10^4 per m^2 per unit of D, which no pixel
// resolves; 240 keeps a few points in a near pixel, where a camera does see
// them one by one, and the glitter path a band. The counts are drawn per
// cell of a grid laid on the water (world-fixed, so a glint stays put from
// frame to frame; its edge a power of two of kGlintCell picked from the
// footprint, the two nearest sizes blended so nothing pops as the camera
// nears), up to four cells along the footprint's strip, each standing for its
// share of the strip. A cell draws a new count every kGlintLife seconds at a
// phase of its own; two draws half a period apart cross-fade (sin^2 + cos^2 =
// 1), so a glint swells and fades instead of blinking, and the mean holds.
// An ocean's water draws them (kOceanChop: they ride with its chop normals);
// other water, and the point and spot lights, keep the smooth lobe.
const float kGlintPoints = 240.0; // 1/m^2: specular points per unit of the lobe's slope density (curvature)
const float kGlintCell   = 0.01; // m: the finest cell of the grid the counts are drawn on
const float kGlintLife   = 0.25; // s: how long a specular point holds before the ripples move it on

// A Poisson count of mean lambda from one hash: the inverse of its CDF, a
// normal approximation past lambda 9 (where that loop would run long, and the
// two counts' spreads are within a few per cent).
float glintPoisson(float lambda, uint h) {
    const float u = (float(h >> 8u) + 0.5) * (1.0 / 16777216.0);
    if (lambda > 9.0) {
        const float u2 = (float(pcgHash(h) >> 8u) + 0.5) * (1.0 / 16777216.0);
        const float z  = sqrt(-2.0 * log(u)) * cos(TWO_PI * u2);
        return max(floor(lambda + sqrt(lambda) * z + 0.5), 0.0);
    }
    float p = exp(-lambda), cdf = p, k = 0.0;
    for (int i = 0; i < 28 && u > cdf; ++i) {
        k += 1.0;
        p *= lambda / k;
        cdf += p;
    }
    return k;
}

// The light of k specular points, each an image of the sun shrunk by its
// ripple's curvature, so heavy-tailed (Pareto, shape kGlintTail, mean 1): a
// few flat ones outshine the many curved, and a far pixel that averages
// dozens still sparkles where one of them is flat. The brightest of the k is
// drawn; the rest are their mean below it, so the sum keeps its mean k.
const float kGlintTail = 1.5;
float glintPointsLight(float k, uint h) {
    if (k <= 0.0) return 0.0;
    const float xm    = (kGlintTail - 1.0) / kGlintTail;// the scale that makes the mean 1
    const float v     = (float(h >> 8u) + 0.5) * (1.0 / 16777216.0);
    const float top   = xm * pow(max(1.0 - pow(v, 1.0 / k), 1e-7), -1.0 / kGlintTail);
    const float r     = xm / top;
    const float below = (1.0 - pow(r, kGlintTail - 1.0)) / max(1.0 - pow(r, kGlintTail), 1e-7);
    return top + (k - 1.0) * below;
}

// The light of one grid cell's points that mirror the light now (mean
// lambda): two draws half a period apart, cross-faded.
float glintCellCount(ivec2 cell, uint level, float lambda, float t) {
    const uint  hc = pcgHash(uint(cell.x) * 73856093u ^ pcgHash(uint(cell.y) * 19349663u ^ level * 83492791u));
    const float x  = t / kGlintLife + float(hc >> 8u) * (1.0 / 16777216.0);
    const float sA = floor(x);
    const float sB = floor(x + 0.5);
    const float wA = sin(PI * (x - sA));
    const float wB = sin(PI * (x + 0.5 - sB));
    const uint  hA = pcgHash(hc ^ uint(int(sA)) * 2654435761u);
    const uint  hB = pcgHash(hc ^ 0x9E3779B9u ^ uint(int(sB)) * 2246822519u);
    return glintPointsLight(glintPoisson(lambda, hA), pcgHash(hA ^ 0x68E31DA4u)) * wA * wA
         + glintPointsLight(glintPoisson(lambda, hB), pcgHash(hB ^ 0x68E31DA4u)) * wB * wB;
}

// What the light's lobe at P is drawn with: the light of the specular points
// there now over its mean. 1 where so many fall in the pixel (lambda over 64)
// or the light's images cover the water, that it is its mean, and where
// hardly any can (under 1e-7). alpha: the lobe's (waterBeckmannD).
float waterSunGlints(vec3 P, vec3 N, vec3 V, vec3 L, float alpha) {
    const vec3  camPos    = cam.viewInverse[3].xyz;
    const float pixAcross = (cam.camAux.x > 0.5 ? 1.0 : length(P - camPos))
                          * 2.0 * cam.projInverse[1][1] / max(float(pc.height), 1.0);
    const float pixAlong  = pixAcross / max(abs(dot(fog.waterUp, V)), 0.02);
    const vec3  H         = normalize(V + L);
    const float ndh       = max(dot(N, H), 0.0);
    // the share of the water that mirrors the light, per steradian of it
    const float mirror    = waterBeckmannD(ndh, alpha) * ndh / (4.0 * max(dot(V, H), 1e-3));
    const float lambdaPix = pixAcross * pixAlong * kGlintPoints * mirror;
    // The share the images of the light's disc cover, and the pixel's spread
    // under blots of that cover: as a count's of mean (lambdaPix + cover) /
    // (1 - cover). The count's own while the images are specks; the cover's,
    // (1 - cover) / cover, once one blot outsizes the pixel; none as they
    // cover it all.
    const float cover     = mirror * PI * pc.sunTanHalfAngle * pc.sunTanHalfAngle;
    if (!(lambdaPix > 1e-7) || cover > 0.98) return 1.0;
    const float lambda    = (lambdaPix + cover) / (1.0 - cover);
    if (lambda > 64.0) return 1.0;
    // the points per square metre the cells below draw from
    const float density   = lambda / (pixAcross * pixAlong);
    const vec3  wX    = fog.waterX;
    const vec3  wZ    = cross(fog.waterX, fog.waterUp);
    const vec2  q     = vec2(dot(P, wX), dot(P, wZ));
    const vec2  v2    = vec2(dot(V, wX), dot(V, wZ));
    const float vl    = length(v2);
    const vec2  along = vl > 1e-4 ? v2 / vl : vec2(1.0, 0.0);
    const float lv    = max(log2(max(pixAcross, kGlintCell) / kGlintCell), 0.0);
    const float l0    = floor(lv);
    float g = 0.0;
    for (int j = 0; j < 2; ++j) {
        const float level = l0 + float(j);
        const float c     = kGlintCell * exp2(level);
        const float taps  = clamp(floor(pixAlong / c + 0.5), 1.0, 4.0);
        const float lambdaTap = c * max(pixAlong, c) / taps * density;
        float k = 0.0;
        for (int s = 0; s < int(taps); ++s) {
            const vec2 qs = q + along * (pixAlong * ((float(s) + 0.5) / taps - 0.5));
            k += glintCellCount(ivec2(floor(qs / c)), uint(level), lambdaTap, pc.timeSec);
        }
        g += (j == 0 ? 1.0 - (lv - l0) : lv - l0) * k / max(taps * lambdaTap, 1e-20);
    }
    // No pixel outshines the light's disc mirrored over all of it: the lobe's
    // mean over the cover (a flat facet's image of a veiled sun is a blot of
    // the sun's own radiance, not a spark).
    return cover > 0.0 ? min(g, 1.0 / cover) : g;
}

// Thin-shell water (RenderMode::RasterFirst). Replicates closest_hit's
// DETERMINISTIC thin-shell BSDF — noise-free because it's an analytic Fresnel
// split, not a stochastic reflect/refract pick:
//   colour = mix( (1-F)·transmit , F·reflect )
// • reflect  = ray-traced sky + scene (carries the env's sun → glittering
//              glints across the FFT-perturbed wave facets),
// • transmit = the refracted underwater view (sand floor / deep env) tinted by
//              Beer-Lambert absorption (thin-shell `thickness` proxy),
// • foam     = a diffuse whitewater layer where the Tessendorf Jacobian folded
//              the surface (ocean only; gated on the per-vertex foam attribute).
// N must already carry the FFT fine-cascade perturbation (applied in main()).
// slopeVarSq: the sub-pixel FFT-chop slope variance that main() FADED OUT of N
// (the LEAN/Toksvig "banked" term). At the altitudes this ocean is viewed from
// (100 m – 2 km) the fine cascade's metre-scale wave slope sits below the pixel
// footprint; keeping it in N and glinting a razor GGX lobe against it aliases the
// sun highlight into a per-pixel speckle field. Folding that removed variance
// into the specular roughness broadens every glint into a coherent glitter sheen
// instead — the missing half of the water spec-AA (the fade alone left the glint
// razor-sharp). σ_slope² adds to α² (≈roughness²) for a GGX lobe.
// The sun's shadow visibility at the water surface point, traced by the first
// of the in-scatter and glint loops to need it and reused by the second: both
// trace from P + N * SHADOW_EPS along the same L, so the ray is the same ray.
// -1 = not traced yet. Only the first directional light is cached (the one-sun
// policy); any further light traces as before.
float gWaterSunVis0 = -1.0;
// What else dims that sun at the surface point: the cloud shadow (.x) and the
// density volumes' transmittance toward it (.y). Both are functions of P and L
// alone, so the second loop's values are the first's and are sampled once.
// They stay two factors, multiplied at each site in the order they always
// were. Only the first directional light is cached, as its visibility is.
vec2 gWaterSunDim0    = vec2(1.0);
bool gWaterSunDim0Set = false;

vec2 waterSunDim(uint i, vec3 P, vec3 L) {
    if (i == 0u && gWaterSunDim0Set) return gWaterSunDim0;
    const vec2 d = vec2(cloudShadowSample(P), pdSurfaceLightTransmittance(P, L));
    if (i == 0u) {
        gWaterSunDim0    = d;
        gWaterSunDim0Set = true;
    }
    return d;
}


#if defined(THREEPP_NO_RAY_QUERY) && !defined(WATER_FEELERS)
// ── The water's mirror on a device without ray query ────────────────────────
// traceRadiance has no scene to hit there (every ray misses, ray_query_stub),
// so the water mirrored the environment alone: no hull, no quay, no shore
// trees. The water's one mirror ray is marched against a G-buffer's depth
// instead, and two G-buffers serve:
//
// • The mirror view's (VulkanCoreFrame.cpp, addWaterMirrorPasses): the camera
//   reflected about the water's rest plane, everything under the plane
//   clipped away and the water left out. It holds what a level surface
//   reflects, whether or not the camera sees it: a mast above the frame, the
//   far side of a hull, the underside of a quay. Used whenever it is live.
// • The primary's own (the fallback, and a device whose scene has no mirror):
//   what stands on screen above the waterline mirrors; what is off screen or
//   hidden stays the environment.
//
// A hit is lit from that G-buffer as a cheap traced hit is (shadeDiffuseDirect
// with the sun through the shadow map, the sky and ambient fills, the murk
// over a submerged hit), so the paths agree where both can see. The march is
// perspective-correct (1/w is linear along the screen segment), jittered per
// pixel (TAA averages), passes through water pixels as the traced ray passes
// through crests, and fades at the screen's edge into the environment.
// Returns false on a miss: the caller keeps its environment path, byte for
// byte what it was. A multisampled frame (the overlay's MSAA) has no
// single-sample G-buffer to march: no mirror.

// Binding 94: the mirror view's camera (GpuWaterMirrorUbo); info.x = 1 while
// its G-buffer (95-98) is live this frame, .yz its extent. All zero = none.
layout(set = 0, binding = 94) uniform WaterMirrorUbo {
    mat4 viewInverse;
    mat4 projInverse;
    mat4 view;
    mat4 proj;
    vec4 info;
} waterMirror;
layout(set = 0, binding = 95) uniform sampler2D  mirrorNormalTex;
layout(set = 0, binding = 96) uniform sampler2D  mirrorDepthTex;
layout(set = 0, binding = 97) uniform usampler2D mirrorIdsTex;
layout(set = 0, binding = 98) uniform sampler2D  mirrorAlbedoTex;

// The march against one G-buffer, named by its camera (view, proj and their
// inverses, reverse-Z, the raster's clip y up) and its four images.
bool marchWaterReflect(vec3 origin, vec3 dir, float missLod, float envInt, bool doShadows, inout uint seed,
                       mat4 view, mat4 proj, mat4 projInv, mat4 viewInv, bool ortho, vec2 res, float kReach,
                       sampler2D depthT, usampler2D idsT, sampler2D normalT, sampler2D albedoT,
                       out vec3 radiance, out float hitT, out bool hitMoved) {
    radiance = vec3(0.0);
    hitT     = -1.0;
    hitMoved = false;
    const vec3 o = (view * vec4(origin, 1.0)).xyz;// view space, -z forward
    const vec3 d = (view * vec4(dir, 0.0)).xyz;
    // The reach: kReach metres, cut short of the near plane for a ray that
    // comes toward the camera.
    float tMax = kReach;
    if (d.z > 1e-6) tMax = min(tMax, (-0.05 - o.z) / d.z);
    if (tMax <= 1e-3) return false;
    const vec4 c0 = proj * vec4(o, 1.0);
    const vec4 c1 = proj * vec4(o + d * tMax, 1.0);
    if (c0.w <= 1e-6 || c1.w <= 1e-6) return false;
    // Screen uv as the G-buffer is addressed: ndc.y up, uv.y down (main's ndc).
    const vec2 n0 = c0.xy / c0.w, n1 = c1.xy / c1.w;
    const vec2 s0 = vec2(n0.x * 0.5 + 0.5, 0.5 - n0.y * 0.5);
    const vec2 s1 = vec2(n1.x * 0.5 + 0.5, 0.5 - n1.y * 0.5);
    const vec2 ds = s1 - s0;
    // The segment clipped to the screen; a start off it (the mirror's frustum
    // does not hold every water pixel's reflection) clips its front too.
    float kBeg = 0.0, kEnd = 1.0;
    for (int a = 0; a < 2; ++a) {
        if (abs(ds[a]) > 1e-6) {
            const float k0 = (0.0 - s0[a]) / ds[a], k1 = (1.0 - s0[a]) / ds[a];
            kBeg = max(kBeg, min(k0, k1));
            kEnd = min(kEnd, max(k0, k1));
        } else if (s0[a] < 0.0 || s0[a] > 1.0) {
            return false;
        }
    }
    if (kEnd <= kBeg) return false;
    const float lenPx = length(ds * (kEnd - kBeg) * res);
    const int   steps = int(clamp(ceil(lenPx / 4.0), 4.0, 48.0));// ~4 px a step
    const float jit   = rnd(seed);// per pixel AND per frame: TAA averages the march's phase
    // Perspective-correct depth along the screen segment: 1/w is linear in k;
    // an orthographic view interpolates z itself.
    const float iw0 = 1.0 / c0.w, iw1 = 1.0 / c1.w;
    const float z0 = o.z, z1 = o.z + d.z * tMax;
    float kPrev = kBeg, kHit = -1.0;
    float zRayPrev = ortho ? mix(z0, z1, kBeg) : -1.0 / mix(iw0, iw1, kBeg);
    for (int i = 0; i < steps; ++i) {
        const float k     = kBeg + (kEnd - kBeg) * (float(i) + jit) / float(steps);
        const vec2  s     = s0 + ds * k;
        const ivec2 px    = ivec2(clamp(s * res, vec2(0.0), res - 1.0));
        const float depth = texelFetch(depthT, px, 0).x;
        if (depth > 0.0) {// reverse-Z: 0 = sky
            const uint id = texelFetch(idsT, px, 0).x;
            if (id != 0u && geoms[id - 1u].foamAddress == 0ul) {// not water: a crest is passed through
                const float zRay  = ortho ? mix(z0, z1, k) : -1.0 / mix(iw0, iw1, k);
                const vec2  ndcS  = vec2(s.x * 2.0 - 1.0, -(s.y * 2.0 - 1.0));
                const vec4  vh    = projInv * vec4(ndcS, depth, 1.0);
                const float zS    = vh.z / vh.w;// the surface's view z (negative)
                // Thick enough that a crossing between two samples registers
                // (the ray's own depth advance), never thinner than the surface.
                const float thick = max(max(0.3, 0.03 * -zS), 1.5 * abs(zRay - zRayPrev));
                if (zRay < zS && zRay > zS - thick) {
                    kHit = k;
                    break;
                }
                zRayPrev = zRay;
            }
        }
        kPrev = k;
    }
    // The segment's far end, always: a ray that runs nearly along the view
    // (the mirror view's, off level water, covers a pixel or two) gets the
    // fewest steps, spaced by 1/w so all of them lie near the camera, and a
    // surface beyond the last one (the fjord's walls) went unmet.
    if (kHit < 0.0) {
        const vec2  s     = s0 + ds * kEnd;
        const ivec2 px    = ivec2(clamp(s * res, vec2(0.0), res - 1.0));
        const float depth = texelFetch(depthT, px, 0).x;
        const uint  id    = depth > 0.0 ? texelFetch(idsT, px, 0).x : 0u;
        if (id != 0u && geoms[id - 1u].foamAddress == 0ul) {
            const float zRay  = ortho ? mix(z0, z1, kEnd) : -1.0 / mix(iw0, iw1, kEnd);
            const vec2  ndcS  = vec2(s.x * 2.0 - 1.0, -(s.y * 2.0 - 1.0));
            const vec4  vh    = projInv * vec4(ndcS, depth, 1.0);
            const float zS    = vh.z / vh.w;
            const float thick = max(max(0.3, 0.03 * -zS), 1.5 * abs(zRay - zRayPrev));
            if (zRay < zS && zRay > zS - thick) kHit = kEnd;
        }
    }
    if (kHit < 0.0) return false;
    // Refine between the last free sample and the hit (four bisections).
    float kLo = kPrev, kHi = kHit;
    for (int b = 0; b < 4; ++b) {
        const float km    = 0.5 * (kLo + kHi);
        const vec2  s     = s0 + ds * km;
        const ivec2 px    = ivec2(clamp(s * res, vec2(0.0), res - 1.0));
        const float depth = texelFetch(depthT, px, 0).x;
        bool behind = false;
        if (depth > 0.0) {
            const float zRay = ortho ? mix(z0, z1, km) : -1.0 / mix(iw0, iw1, km);
            const vec2  ndcS = vec2(s.x * 2.0 - 1.0, -(s.y * 2.0 - 1.0));
            const vec4  vh   = projInv * vec4(ndcS, depth, 1.0);
            behind           = zRay < vh.z / vh.w;
        }
        if (behind) kHi = km;
        else kLo = km;
    }
    const vec2  sH  = s0 + ds * kHi;
    const ivec2 pxH = ivec2(clamp(sH * res, vec2(0.0), res - 1.0));
    const uint  idH = texelFetch(idsT, pxH, 0).x;
    if (idH == 0u) return false;
    const float depthH = texelFetch(depthT, pxH, 0).x;
    const vec2  ndcH   = vec2(sH.x * 2.0 - 1.0, -(sH.y * 2.0 - 1.0));
    const vec4  vhH    = projInv * vec4(ndcH, depthH, 1.0);
    const vec3  P      = (viewInv * vec4(vhH.xyz / vhH.w, 1.0)).xyz;
    // The hit must lie on the ray. The march compares depths along this
    // G-buffer's own line of sight only, and the mirror view's camera stands
    // under the water's rest plane: a ray off level water passes through it
    // and the test is exact, but one from a crest a metre above the plane
    // projects to a segment that runs "behind" whatever that camera sees
    // there, while the real ray goes well over it (a box swamped by 2 m seas
    // was mirrored onto the face of the crest in front of it, and specks of
    // it onto the far crests). Off the ray by more than the depth test's own
    // thickness, it is not this ray's hit: the environment, as on a miss.
    {
        const vec3  oh    = P - origin;
        const float along = dot(oh, dir);
        if (along <= 0.0 || length(oh - dir * along) > max(0.3, 0.03 * along)) return false;
    }
    const vec4  nTap   = texelFetch(normalT, pxH, 0);
    const vec4  aTap   = texelFetch(albedoT, pxH, 0);
    const MaterialDesc hm = entryMat(idH - 1u);
    const vec3  V      = -dir;
    vec3        N      = normalize(nTap.xyz * 2.0 - 1.0);
    if (dot(N, V) < 0.0) N = -N;
    hitT     = length(P - origin);
    hitMoved = (geoms[idH - 1u].flags & kGeomFlagMoved) != 0u;
    vec3 shade;
    if (nTap.w < 0.0) {
        shade = aTap.rgb;// unlit
    } else {
        const vec3 diffInd = murkAmbient(sampleEnvDiffuse(N) + lights.ambient + hemiAmbient(N), P, N);
        gShadingHit = true;// a hit, not this pixel's own surface: its lamps are those of its place (hit_lamps.glsl)
        shade = shadeDiffuseDirect(P, N, V, aTap.rgb, clamp(nTap.w, 0.04, 1.0), clamp(aTap.a, 0.0, 1.0),
                                   hm.emissive * hm.emissiveIntensity, doShadows, diffInd,
                                   hm.sheenColor, hm.sheenRoughness,
                                   dielectricF0(hm.ior, hm.specularIntensity, hm.specularColor),
                                   hm.iridescence, hm.iridescenceIOR, hm.iridescenceThicknessNm, seed,
                                   /*addEmissive=*/true,
                                   /*cheapHit=*/false);// the sun through the shadow map, not a stub ray
        gShadingHit = false;
    }
    // The screen's edge: into the environment over the last 8 % of it.
    const vec2  eb   = min(sH, 1.0 - sH);
    const float edge = smoothstep(0.0, 0.08, min(eb.x, eb.y));
    radiance         = mix(sampleEnvLod(dir, missLod) * envInt, shade, edge);
    return true;
}

bool ssrWaterReflect(vec3 origin, vec3 dir, float maxLod, float missLod, float envInt, bool doShadows,
                     inout uint seed, out vec3 radiance, out float hitT, out bool hitMoved) {
    radiance = vec3(0.0);
    hitT     = -1.0;
    hitMoved = false;
    if (((effFlags() >> 5u) & 0x3u) != 0u) return false;
    // The mirror view, when this frame has one: what a level surface reflects.
    if (waterMirror.info.x > 0.5) {
        return marchWaterReflect(origin, dir, missLod, envInt, doShadows, seed,
                                 waterMirror.view, waterMirror.proj, waterMirror.projInverse,
                                 waterMirror.viewInverse, /*ortho=*/false, waterMirror.info.yz,
                                 /*kReach=*/20000.0,
                                 mirrorDepthTex, mirrorIdsTex, mirrorNormalTex, mirrorAlbedoTex,
                                 radiance, hitT, hitMoved);
    }
    // Otherwise the primary's own G-buffer: what stands on screen.
    return marchWaterReflect(origin, dir, missLod, envInt, doShadows, seed,
                             inverse(cam.viewInverse), inverse(cam.projInverse), cam.projInverse,
                             cam.viewInverse, cam.camAux.x > 0.5, vec2(float(pc.width), float(pc.height)),
                             /*kReach=*/4000.0,
                             gbufDepthTex, gbufIdsTex, gbufNormalTex, gbufAlbedoTex,
                             radiance, hitT, hitMoved);
}
#endif// THREEPP_NO_RAY_QUERY

// DLSS Ray Reconstruction's guides for a water or glass pixel (kRR only):
// the Fresnel the reflection is weighted by, the roughness of the lobe it
// was traced with, and the reflection ray's own hit distance (< 0: it
// escaped), latched where the reflection is traced, before the refraction or
// bottom rays that follow overwrite gTraceHitT.
vec3  gRRSpecF     = vec3(0.0);
float gRRSpecRough = 1.0;
float gRRReflHitT  = -1.0;

// The mean Schlick Fresnel of a surface's facets seen at cosine c, its slope
// variance var (both axes) Gaussian, each facet weighted by its projected
// area toward the eye (max(c', 0)): the slope along the line of sight tilts a
// facet's cosine to (c + s sin) / sqrt(1 + s^2), the slope across it barely
// does. Five-point Gauss-Hermite quadrature over the along slope; at var = 0
// it is Schlick's own value.
float waterFacetFresnelMean(float c, float var, float r0) {
    const float sd = sqrt(max(var, 0.0));// sqrt(2) * the per-axis deviation sqrt(var / 2)
    const float sn = sqrt(max(1.0 - c * c, 0.0));
    const float x[5] = float[5](-2.02018287, -0.95857246, 0.0, 0.95857246, 2.02018287);
    const float w[5] = float[5](0.01995324, 0.39361932, 0.94530872, 0.39361932, 0.01995324);
    float num = 0.0, den = 0.0;
    for (int i = 0; i < 5; ++i) {
        const float s  = sd * x[i];
        const float cp = clamp((c + s * sn) * inversesqrt(1.0 + s * s), 0.0, 1.0);
        const float f  = r0 + (1.0 - r0) * pow(1.0 - cp, 5.0);
        num += w[i] * f * cp;
        den += w[i] * cp;
    }
    return den > 1e-6 ? num / den : r0 + (1.0 - r0) * pow(1.0 - c, 5.0);
}

// Smith's masking of a Beckmann surface (Gaussian slopes, alpha^2 both axes
// together) for a direction at cosine c to its mean normal: the share of the
// facets facing that direction that no other wave hides from it. Walter et
// al. 2007's rational fit (eq. 27), within half a percent of the exact
// erf form. 0 at or below the surface's plane, 1 for a smooth one.
float waterBeckmannG1(float c, float alpha) {
    if (c <= 0.0) return 0.0;
    const float t = alpha * sqrt(max(1.0 - c * c, 0.0));// alpha tan(theta), times c
    if (t * 1.6 <= c) return 1.0;
    const float a = c / t;
    return (3.535 * a + 2.181 * a * a) / (1.0 + 2.276 * a + 2.577 * a * a);
}

// The slope spread of an ocean's rasterised normals at a pixel: the mean
// squared difference of its four G-buffer neighbours' normals from its own
// (Nraster, as stored), both axes. Where the mesh's normals are resolved it is
// next to nothing; where its waves are under a pixel (along the line of sight,
// past a few hundred metres from a low eye) the neighbours are other waves and
// it is their slope variance; on a calm sea it is small at any distance. The
// shade's footprint floor stands for exactly that spread.
float oceanRasterSlopeVar(ivec2 px, vec3 nRaster) {
    const ivec2 hi = ivec2(int(pc.width), int(pc.height)) - 1;
    const ivec2 off[4] = ivec2[4](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
    float v = 0.0;
    for (int i = 0; i < 4; ++i) {
        const vec4 nn = texelFetch(gbufNormalTex, clamp(px + off[i], ivec2(0), hi), 0);
        if (nn.w <= 0.0) continue;// sky / unlit: no surface
        const vec3 d = normalize(nn.xyz * 2.0 - 1.0) - nRaster;
        v += 0.25 * dot(d, d);
    }
    return v;
}

// ── The foam's photograph ─────────────────────────────────────────────────────
// Metres across one tile of each placement: the photo's holes are then a few
// decimetres to a metre, the third placement's masses a few metres, and the
// fourth's the bubbles of a raft, for the water near the camera (THE NEAR FOAM).
const float kFoamTileA = 6.0;
const float kFoamTileB = 8.3;
const float kFoamTileC = 24.0;
const float kFoamTileD = 1.1;

// The photo at p (m) over the footprint ga, gx: .x its fine pattern, one of two
// placements of their own size and angle by `sel` (their mean would not do:
// two foams averaged are neither), .y the same photo much larger.
vec2 foamPhoto(vec2 p, vec2 ga, vec2 gx, float sel) {
    const mat2  rB = mat2(0.6216100, 0.7833269, -0.7833269, 0.6216100);// 0.9 rad
    const mat2  rC = mat2(0.8253356, 0.5646425, -0.5646425, 0.8253356);// 0.6 rad
    const float nA = textureGrad(oceanCrestFoamPattern, p / kFoamTileA, ga / kFoamTileA, gx / kFoamTileA).r;
    const float nB = textureGrad(oceanCrestFoamPattern, (rB * p + vec2(3.1, -1.7)) / kFoamTileB,
                                 rB * ga / kFoamTileB, rB * gx / kFoamTileB).r;
    const float nC = textureGrad(oceanCrestFoamPattern, rC * p / kFoamTileC + vec2(0.31, 0.77),
                                 rC * ga / kFoamTileC, rC * gx / kFoamTileC).r;
    return vec2(mix(nA, nB, sel), nC);
}

// The contrast a footprint leaves in the photo laid at `tile` m: its structure
// runs from about an eighth to a fiftieth of the tile, and each scale keeps
// about 1 / sqrt(1 + (footprint / size)^2) along each axis.
float foamPhotoKept(float tile, float pixWorld, float pixAlong) {
    const vec3 sizes = vec3(1.0 / 8.0, 1.0 / 20.0, 1.0 / 50.0) * tile;
    const vec3 kx = inversesqrt(1.0 + (pixWorld / sizes) * (pixWorld / sizes));
    const vec3 ka = inversesqrt(1.0 + (pixAlong / sizes) * (pixAlong / sizes));
    return dot(vec3(0.4, 0.35, 0.25), kx * ka);
}

// The fast mode's mean of what the drawn facets mirror (THE REFLECTION LOBE below): over the frames before, at the place where
// this water was then. What such a lobe shows spans many pixels, so it may be read between them. most: how many frames.
// reflAux holds it, which is the reflection denoiser's in the other modes: rgb the light, w how many frames it is the mean of.
// Every pixel of water writes it, a plain mirror too, so that none finds there what was left by an older frame.
const float kMirrorFrames = 24.0;
vec3 waterMirrorMean(vec3 now, ivec2 px, float most) {
    vec4 was = vec4(0.0);
    if (most > 1.0 && !flagOn(8192u)) {// (a cut: last frame's is of another moment)
        const ivec2 size = ivec2(int(pc.width), int(pc.height));
        const vec2  pos  = vec2(px) + vec2(0.5, -0.5) * texelFetch(gbufMotionTex, px, 0).rg * vec2(size);
        const ivec2 base = ivec2(floor(pos));
        const vec2  f    = pos - vec2(base);
        const uint  id   = texelFetch(gbufIdsTex, px, 0).y;
        float all = 0.0;
        for (int i = 0; i < 4; ++i) {
            const ivec2 o = ivec2(i & 1, i >> 1), q = base + o;
            const float w = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
            if (w <= 0.0 || any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size)) || texelFetch(gbufIdsPrevTex, q, 0).y != id) continue;
            const vec4 h = texelFetch(reflAuxPrevTex, q, 0);
            if (!(h.w >= 1.0)) continue;
            was += w * h;
            all += w;
        }
        if (all > 0.0) was /= all;
    }
    const float n = min(floor(was.w + 0.5) + 1.0, max(most, 1.0));
    now = mix(was.rgb, clamp(now, vec3(0.0), vec3(6.4e4)), 1.0 / n);
    imageStore(reflAuxImage, px, vec4(now, n));
    return now;
}

vec3 shadeWater(vec3 P, vec3 N, vec3 V, MaterialDesc pm, int instIdx,
                bool doShadows, float maxLod, uint frame, inout uint seed,
                float slopeVarSq, vec3 Nmacro, ivec2 px, float clusterDist) {
    if (kFeelers && camUnderwater()) {// from below it shows the water's own depths, or the world above
        gWaterLeft = true;
        return vec3(0.0);
    }
    gWaterSunVis0 = -1.0;// per surface point: a second call must not reuse the first's ray
    gWaterSunDim0Set = false;
    // The surface the rays see may be the mesh's ray-tracing proxy
    // (DisplacedMesh::rtProxyCells, kGeomFlagRtProxy): a coarser grid
    // than the one the raster drew P from, above or below it by the proxy's
    // interpolation error. Every ray below starts a SHADOW_EPS off P, so
    // against the proxy it met the water at once: a crest's refraction ray
    // found a "bottom" at zero depth, and the bay lit up along every ridge.
    // Put P on the proxy: a short probe through the surface along the
    // water's own up (the water is single-valued along it; a Z-up world turns
    // it, and a probe along world y there crossed the waves sideways and
    // moved P along the water onto a wave's face: sharp dark blotches),
    // kept only when what it finds is this water; under a hull or a quay P
    // stays where the raster put it.
    if ((geoms[instIdx].flags & kGeomFlagRtProxy) != 0u) {
        const float h = 0.5;
        float t;
        if (rayMeets(gl_RayFlagsNoneEXT, kRayMaskOpaque, P + fog.waterUp * h, 0.0, -fog.waterUp, 2.0 * h, t) == instIdx) {
            P += fog.waterUp * (h - t);
        }
    }
    // The water's own plane (fog.waterX, fog.waterUp: world x and z for a
    // Y-up water), as the prologue lays the fine cascade: the foam and its
    // footprint lie on it.
    const vec3 wAxisX = fog.waterX;
    const vec3 wAxisZ = cross(fog.waterX, fog.waterUp);
    const vec2 wP     = vec2(dot(P, wAxisX), dot(P, wAxisZ));
    const vec2 wV     = vec2(dot(V, wAxisX), dot(V, wAxisZ));
    // A crest that leans over shows its under side to an eye in the air, and main() has turned that side's normal to the
    // eye: down. It is still the sea with the air outside it, so it is lit as the face of the crest it hangs from; left
    // pointing down it mirrored the ground under the horizon, and lay on the whitecap as a brown log.
    if (!camUnderwater() && dot(V, fog.waterUp) > 0.0) {
        N      -= 2.0 * min(dot(N, fog.waterUp), 0.0) * fog.waterUp;
        Nmacro -= 2.0 * min(dot(Nmacro, fog.waterUp), 0.0) * fog.waterUp;
    }
    const float NdotV = max(dot(N, V), 1e-4);
    const float ior   = max(pm.ior, 1.0);
    // ── FROM BELOW ───────────────────────────────────────────────────────────
    // The surface rasterizes into the G-buffer from underneath already (the
    // ocean material is Side::Double thin-shell), and main() flips N toward the
    // camera before calling in, so N/Nmacro point DOWN here and every N-relative
    // term below is already in the right frame. What is NOT is the optics: the
    // ray leaves the DENSE medium, which the above-water Fresnel and the
    // sand-floor transmit have no expression for. Gated on the murk medium being
    // live, so a scene without one can never enter these branches.
    const bool below = camUnderwater();
    // Explicit square: the max() above makes (1-ior)/(1+ior) ≤ 0, and GLSL's
    // pow() is spec-undefined for a negative base (works only where the driver
    // folds pow(x,2) → x·x).
    const float f0n   = (1.0 - ior) / (1.0 + ior);
    const float r0    = f0n * f0n;
    // r0 is symmetric in the two indices, so only the ANGLE term changes going
    // the other way: Schlick's cosine is the one on the LESS dense side, and
    // past the critical angle (sin²θ_air ≥ 1) no transmitted ray exists at all —
    // F is exactly 1 and the surface is a perfect mirror. That discontinuity IS
    // Snell's window: a ~97° cone of sky overhead, a mirrored water column
    // everywhere outside it. eta here is n_water/n_air = ior, refract()'s
    // convention for a ray crossing water → air.
    float cosAir = 1.0;// air-side cosine; 0 = total internal reflection
    float F;
    if (below) {
        const float sinAir2 = ior * ior * (1.0 - NdotV * NdotV);
        cosAir = (sinAir2 < 1.0) ? sqrt(1.0 - sinAir2) : 0.0;
        F = (sinAir2 >= 1.0) ? 1.0 : r0 + (1.0 - r0) * pow(1.0 - cosAir, 5.0);
    } else {
        // How much is reflected is the mean Fresnel of the facets the pixel
        // cannot show, not the Fresnel of their mean: N has had those waves
        // filtered out of it, and a flat surface seen at a glancing angle is
        // nearly a mirror, where the facets of a rough sea that face the eye
        // (more of them visible, at a steeper cosine) reflect far less (Cox
        // and Munk 1954; Bruneton, Neyret and Holzschuch 2010). The variance
        // is the one the glitter's lobe already takes, alpha^2 with
        // alpha = effRough^2. Near water, where the drawn normal resolves the
        // waves, it is next to nothing and F is the mirror's. Only the slope
        // along the line of sight tilts the cosine, so it is that axis's
        // variance (gWaterLobeAlong of it), as both axes' measure.
        const float aF = pm.roughness * pm.roughness + slopeVarSq;
        const float r4 = pm.roughness * pm.roughness * pm.roughness * pm.roughness;
        F = waterFacetFresnelMean(NdotV, r4 + 2.0 * gWaterLobeAlong * max(aF * aF - r4, 0.0), r0);
    }

    // Effective specular roughness = base water roughness ⊕ the sub-pixel chop
    // variance banked out of N (LEAN spec-AA). Distant water fattens its lobe →
    // the sun glint reads as a soft coherent sheen; near water (slopeVarSq→0)
    // keeps its crisp near-mirror sparkle. The reflection ray is scattered over
    // the same lobe (THE REFLECTION LOBE, below).
    const float effRough = sqrt(pm.roughness * pm.roughness + slopeVarSq);

    // Reflected sky + scene. Env MISSES read a MILDLY blurred mip — point
    // features in the env (stars, a small bright moon) otherwise reflect off
    // the chop-perturbed normals as per-pixel white speckle; smooth day skies
    // are visually unchanged.
    //
    // HORIZON CLAMP (Nmacro): the wave-perturbed N can reflect the view ray
    // BELOW the water's own plane. Such a ray immediately re-hits the surface
    // (a neighbouring crest), and traceRadiance shades that hit as an opaque
    // water surface → a dark dot. Scattered over the distance band where the
    // slope distribution straddles the horizon, that is exactly the
    // long-standing "square patch of breakup" on calm fjord/norway water
    // (proven with a reflection-hit classification AOV: the speckles are
    // self-hits < 60 m). The transmission path documents the identical failure
    // mode — a downward ray self-intersecting the chop — and side-steps it by
    // staying analytic; the reflection ray had no such guard.
    //
    // Lifting R just above the macro plane is the physically-right repair: a
    // real surface cannot reflect below itself, and a grazing ray that would
    // have skimmed a crest reflects near-horizon light anyway. Clamped against
    // the MACRO normal (pre-tilt, pre-jitter), so a rotated ocean (Z-up pond)
    // needs no world-up assumption.
    //
    // The clamp needs NO from-below branch, and that is worth stating because
    // the physical rule inverts: a submerged surface cannot reflect ABOVE
    // itself. Nmacro is the CAMERA-FACING macro normal (main() flips it), so it
    // points down for a submerged view and `dot(R, Nmacro) >= 0.02` reads as
    // "keep R just below the plane" there and "just above" from the air — one
    // expression, both half-spaces, exactly as the world-up-free framing intends.
    //
    // ONE exception, and it is the whole waterline shot: when the split runs
    // through the PORT, a pixel in the wet half is looking into the water while
    // the eye is still in the air, so the ray reaches this surface from ABOVE
    // and "the camera's side" is the wrong side to keep the reflection on.
    // Clamping to the camera there mirrors the sky into the underwater half of
    // the frame — a bright grazing sheet exactly where the murk should start.
    // Flip the clamp to the WATER side and the same expression puts the traced
    // leg down the column, where applyMurk below turns it into the murk the
    // open-water pixels beside it already show.
    const vec3 Nsurf = camPortWetDryEye() ? -Nmacro : Nmacro;
    vec3 R = reflect(-V, N);
    const float rDotUp = dot(R, Nsurf);
    if (rDotUp < 0.02) R = normalize(R + Nsurf * (0.02 - rDotUp));
    // Level water (along the water's own up, fog.waterUp): above the water's
    // own plane too, not only the tilted vertex normal's. A far patch's normal
    // leans by more than the view's elevation, and a ray kept just over its
    // plane still went down through the water to the sea bed: black specks
    // along the crests and on the far water of a fjord.
    const float sUp   = dot(Nsurf, fog.waterUp);
    const vec3  lvlUp = sUp > 0.0 ? fog.waterUp : -fog.waterUp;
    if (abs(sUp) > 0.5) {
        const float rUp = dot(R, lvlUp);
        if (rUp < 0.02) R = normalize(R + lvlUp * (0.02 - rUp));
    }
    // ── THE REFLECTION LOBE ──────────────────────────────────────────────────
    // The waves a pixel cannot show do not reflect the scene along one line.
    // Their slope spread is what main() banked out of N (slopeVarSq), and the
    // glint and the environment's blur (reflLod) already widen by it; a ray
    // that met a mountain or a house stayed one mirror ray, so a far sea under
    // a breeze mirrored the fells razor sharp at any wind, where a real one
    // (a drone's view of a Lofoten fjord in a breeze) is a soft sheen of them.
    // So the ray leaves along a facet drawn from the same lobe, one per pixel
    // and frame, and DLSS Ray Reconstruction integrates the lobe. Still one
    // reflection ray a water pixel.
    // The facet's slope is drawn from a Gaussian, the shape a sea's slopes
    // have (Cox and Munk 1954), of the variance the Fresnel above and the
    // glint take: alpha^2 for both axes together, alpha = effRough^2, alpha^2/2
    // an axis (a Beckmann lobe; the prologue's fineKernelSq banks it so). A
    // GGX lobe of that alpha has a tail ten times as heavy (about a fifth of
    // its facets past two alpha, a Gaussian's one in fifty), and its visible
    // normals, drawn as often as a facet faces the eye, send a grazing view's
    // draws to the steep facets that reflect the high, bright sky: a far
    // breeze sea under the fells turned a light sky-grey where a real one is a
    // deep blue that darkens under the land.
    // Each draw is weighted by what its facet reflects (Walter et al. 2007,
    // "Microfacet Models for Refraction through Rough Surfaces", eq. 41):
    // its own Fresnel over the facets' mean one F (the shade multiplies by F
    // below), Smith's masking toward the eye and toward the reflected ray
    // (Beckmann G1, about N), and the facet's area seen from the eye over its
    // area on the water, (V.m) / ((V.N)(m.N)). A facet tilted toward the eye
    // throws its ray up to the bright sky at a steep cosine and a low Fresnel;
    // one tilted away throws it along the water to the horizon and the land
    // at a grazing cosine and a high Fresnel, and a ray that would leave under
    // the next wave is masked by it (G1 = 0): weighted, the sky's share falls
    // and the land's rises, as in the photograph. Over many draws the weight
    // averages to one but for that masking, so the guide's specular albedo
    // stays F: a guide multiplied by each draw's weight would be noise that
    // RR puts back after it denoises. Clamped at 4 (a facet seen edge-on at a
    // high Fresnel), so one rare draw cannot make a firefly.
    // A facet turned away from the eye is not drawn: its slope is turned
    // round, the same slope the other way, which the Gaussian draws as often.
    // A facet whose turned-round slope would also face away is reached from
    // both draws, and its weight is halved for it. No draw is lost to a black
    // sample.
    // Under DLSS Ray Reconstruction only, as the glass's frosted facet
    // (shadeGlassReflect): water writes no reflection image, so without RR the
    // TAA alone is all that averages the draws, and it leaves them on screen
    // as grain (a far sea at 10 m/s from the drone: a dither field over the
    // water ten frames after a cut, where RR settles it to a smooth sheen).
    // There the water keeps its one mirror ray. The fast mode averages the
    // draws itself (waterMirrorMean). A mean lags behind waves that the pixels
    // show, so near water, whose lobe is narrow, keeps the one ray there too,
    // and the sky's mip takes the spread that is not drawn.
    // The draw is a turn off the mirror, and the same turn is put on the
    // mirror the lifts above left (the rotation that takes the one to the
    // other), so a lobe of zero width is that ray exactly, lifts and all.
    // A ray that still points under the water after the turn (the turn, or a
    // N that leans from the water's plane, can put it there) is folded back
    // above the water's own plane, the macro surface's and then the level
    // water's (a fold about the second cannot undo the first, their normals
    // agree in sign), at the elevation it had below it; lifted instead, every
    // such draw would land on the horizon, a band of it laid over the blur.
    // The mirror itself keeps its lifts: folded, the mirror of a facet tilted
    // past the view's elevation put the high sky on the wave backs of near
    // rough water (white flecks). The lifts run again after the fold, the last
    // guard. Where N leans past V (the back of a resolved wave) no facet is
    // drawn: the mirror, as before.
    // The lobe is not round: the pixel's footprint on the water is a strip
    // along the line of sight, and the slope it banks lies along it and
    // across it in the shares main() found (gWaterLobeAlong, THE FOOTPRINT'S
    // TWO AXES). So the slope is drawn in the frame of the line of sight on
    // the water (T along it, B across), each axis with its own alpha
    // (alpha_x^2 = 2 sigma_x^2), and Smith's masking takes the alpha a
    // direction's azimuth projects, alpha(phi)^2 = cos^2 phi alpha_T^2 +
    // sin^2 phi alpha_B^2 (Heitz 2014, "Understanding the Masking-Shadowing
    // Function in Microfacet-Based BRDFs", JCGT 3(2), section 5.3). The
    // reflection itself stretches along the line of sight without it (a slope
    // s along it turns the ray's elevation by 2s, one across turns its
    // azimuth by 2s tan(elevation), little at a grazing view); the split
    // keeps the lobe from taking across the line of sight the variance only
    // the long axis of the strip averaged.
    bool  lobeDrawn = false;
    float lobeW     = 1.0;// the drawn facet's weight on the reflection; 1 for the mirror
    float lobeAll   = 1.0;// ... and what it would be were no ray stopped by the next wave
    // The lobe draws the banked spread in the share main() found (THE LOBE'S
    // SHARE): where the pixel shows the drawn waves, each drawn facet's own
    // mirror; the whole spread where it averages them away. The glint and F
    // above keep all of it.
    // The lobe's two alphas (both effRough^2 when round and whole).
    const float aB  = effRough * effRough;
    const float r4L = pm.roughness * pm.roughness * pm.roughness * pm.roughness;
    const float vBL = max(aB * aB - r4L, 0.0) * gWaterLobeShare;
    float aT  = sqrt(r4L + 2.0 * gWaterLobeAlong * vBL);
    float aX  = sqrt(r4L + 2.0 * (1.0 - gWaterLobeAlong) * vBL);
    // The spread the lobe leaves to the sky's mip (below), alpha^2 both axes.
    float vRest = max(aB * aB - r4L, 0.0) * (1.0 - gWaterLobeShare);
    float mirrorFrames = 1.0;// what the fast mode averages the draws over
    if (kFast) {
        const float drawn = below ? 0.0 : smoothstep(0.02, 0.06, sqrt(r4L + vBL));
        aT    *= sqrt(drawn);
        aX    *= sqrt(drawn);
        vRest += (1.0 - drawn) * vBL;
        mirrorFrames = mix(1.0, kMirrorFrames, drawn);
    }
    if (kRR || mirrorFrames > 1.0) {
        const float vN = dot(V, N);
        if (vN > 1e-4) {
            // The tile is 8-bit, 0..1 with both ends, and the slope's radius
            // takes the log of u.x: at 0 an infinite slope. The 256 levels are
            // taken at their centres, so the radius stops at 3.5 deviations.
            const vec2  bn  = vec2(giBlueNoiseRR(uvec2(px), frame, 2u), giBlueNoiseRR(uvec2(px), frame, 3u));
            const vec2  u   = (floor(bn * 255.0 + 0.5) + 0.5) / 256.0;
            // T: the line of sight on the plane of N (V's own tangent part);
            // straight down any tangent will do.
            const vec3  vTan = V - N * vN;
            const float vTl  = length(vTan);
            const vec3  tUp  = abs(N.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
            const vec3  T    = vTl > 1e-5 ? vTan / vTl : normalize(cross(tUp, N));
            const vec3  B    = cross(N, T);
            const vec2  vt   = vec2(dot(V, T), dot(V, B));
            // Box-Muller: an axis's deviation is alpha / sqrt(2), so its
            // radius sqrt(-2 ln u) a deviation is alpha sqrt(-ln u).
            vec2 s = sqrt(-log(u.x)) * vec2(aT * cos(TWO_PI * u.y), aX * sin(TWO_PI * u.y));
            // (V.m) / (m.N) for the facet m ~ N - s.x T - s.y B.
            float vmN = vN - dot(s, vt);
            if (vmN <= 0.0) {
                s   = -s;
                vmN = 2.0 * vN - vmN;
            }
            const vec3  m  = normalize(N - s.x * T - s.y * B);
            const float vm = vmN * inversesqrt(1.0 + dot(s, s));
            vec3 Rs = reflect(-V, m);
            // From below F is the window's, not a mean over facets: weight 1.
            if (!below) {
                const float Fm = r0 + (1.0 - r0) * pow(1.0 - clamp(vm, 0.0, 1.0), 5.0);
                // V's azimuth is T's; the ray's own projects its alpha.
                const vec2  rt = vec2(dot(Rs, T), dot(Rs, B));
                const float rl = dot(rt, rt);
                const float aR = rl > 1e-10 ? sqrt((rt.x * rt.x * aT * aT + rt.y * rt.y * aX * aX) / rl) : aT;
                const float wA = Fm / max(F, 1e-4) * waterBeckmannG1(vN, aT) * (vmN / vN) * (vmN >= 2.0 * vN ? 0.5 : 1.0);
                lobeAll = min(wA, 4.0);
                lobeW   = min(wA * waterBeckmannG1(dot(Rs, N), aR), 4.0);
            }
            const vec3  Rm = reflect(-V, N);
            const vec3  w  = cross(Rm, R);
            const float c  = dot(Rm, R);
            Rs = (c > -0.999) ? Rs * c + cross(w, Rs) + w * (dot(w, Rs) / (1.0 + c)) : R;
            const float rS = dot(Rs, Nsurf);
            if (rS < 0.0) Rs -= 2.0 * rS * Nsurf;
            if (abs(sUp) > 0.5) {
                const float rU = dot(Rs, lvlUp);
                if (rU < 0.0) Rs -= 2.0 * rU * lvlUp;
            }
            const float rS2 = dot(Rs, Nsurf);
            if (rS2 < 0.02) Rs = normalize(Rs + Nsurf * (0.02 - rS2));
            if (abs(sUp) > 0.5) {
                const float rU2 = dot(Rs, lvlUp);
                if (rU2 < 0.02) Rs = normalize(Rs + lvlUp * (0.02 - rU2));
            }
            R = Rs;
            lobeDrawn = true;
        }
    }
    // Env-miss reflection blur widens with the banked chop variance: distant
    // sub-pixel wave facets reflect a point-feature sky (sun disc / bright cloud
    // edge) as per-pixel speckle unless the reflection is filtered by the same
    // footprint the glint is. Floor at 0.12 (the near-water sheen).
    const float reflLod = max(0.12, effRough) * maxLod;
    // A drawn ray carries the lobe in its direction: one that misses reads the
    // sky at the near-water floor's mip, not the lobe's blur a second time (the
    // glass's missLod under RR), but for the spread the lobe leaves undrawn
    // (THE LOBE'S SHARE), which the mip blurs as before: reflLod where the
    // lobe draws nothing. The transmitted window below keeps reflLod.
    const float reflMissLod = lobeDrawn ? max(0.12, sqrt(sqrt(r4L + vRest))) * maxLod : reflLod;
    // Offset along the MACRO normal, not the tilted N: on a coarse water mesh
    // the shading normal can lean far enough from the triangle plane that a
    // fixed offset along it fails to clear the neighbouring facet.
    // (Wave reflections, DisplacedMesh::Params::waveReflections, change what
    // the pass-through does when the ray never comes out of the wave it
    // entered: see traceRadiance's skip.)
    gTraceSkipWater = true;
    const vec3 reflOrig = P + Nmacro * SHADOW_EPS;// this water's own reflection: pass through crests
#if defined(THREEPP_NO_RAY_QUERY) && !defined(WATER_FEELERS)
    // No scene to trace here: the screen-space march (ssrWaterReflect above),
    // and where it misses the environment, exactly as traceRadiance leaves it.
    vec3  reflectColor;
    float ssrT;
    bool  ssrMoved;
    if (ssrWaterReflect(reflOrig, R, maxLod, reflMissLod, pm.envMapIntensity, doShadows, seed, reflectColor, ssrT,
                        ssrMoved)) {
        gTraceHitT     = ssrT;
        gTraceHitMoved = ssrMoved;
        gTraceMissTput = vec3(0.0);
    } else {
        reflectColor = traceRadiance(reflOrig, R, doShadows, maxLod, reflMissLod, seed, /*cheapHits=*/true,
                                     /*probeHitFill=*/true, /*envInt=*/pm.envMapIntensity);
    }
#else
    vec3 reflectColor = traceRadiance(reflOrig, R, doShadows, maxLod,
                                      reflMissLod, seed, /*cheapHits=*/true,// water: blur+temporal absorb
                                      /*probeHitFill=*/true,
                                      /*envInt=*/pm.envMapIntensity);
#endif
    gTraceSkipWater = false;
    if (gWaterLeft) return vec3(0.0);
    if (kRR) {
        gRRSpecF     = vec3(F);
        // RR takes one roughness, a round lobe's: the one of the same solid
        // angle as the drawn lobe (alpha = sqrt(alpha_T alpha_B), the
        // Gaussian's area in slope space). The long axis would have it blur
        // across the line of sight the streaks the narrow one keeps; the
        // short one would leave the draws along it as grain. The spread the
        // lobe leaves to the sky's mip goes in beside it (alpha^2 adds), so a
        // round, whole lobe and a lobe that draws nothing are both effRough.
        gRRSpecRough = sqrt(sqrt(aT * aX + vRest));
        gRRReflHitT  = gTraceHitT;
    }
    // Reflected GEOMETRY strength, on specularIntensity (KHR_materials_specular).
    //
    // DELIBERATE DEVIATION, do not "correct" it: the glTF extension scales the whole
    // specular BRDF, environment included. Here it scales ONLY a reflection that landed
    // on geometry and leaves an escape to sky at full Fresnel. That asymmetry is the
    // point. Water's horizon sky-mirror band and its Snell's-window view from below are
    // what make water read as water; dimming those is never what is wanted, whereas a
    // shoreline mirrored at full radiance routinely is too strong.
    //
    // Why a new knob is needed at all: water's reflection is ONE ray whose energy is
    // Fresnel from ior alone. effRough blurs it (the miss mip reflLod, and the lobe the
    // ray is drawn from), so material.roughness softens a reflected forest but leaves it
    // at full strength; water writes reflectImage = 0 so it never gets
    // the roughness-driven reflection denoiser opaque surfaces get; envMapIntensity
    // scales only the escape-to-environment terms, so lowering it dims the sky and makes
    // the ratio worse; and r0 = 0.02 against a grazing F of 0.25-0.67 leaves ior nearly
    // inert. Wave slope is not a lever either: the slope integral is dominated by the
    // finest cascade's cutoff, so a fully developed sea moves rms slope by -5% while
    // multiplying wave height by 2.85.
    //
    // gTraceHitT < 0 is the environment escape (deferred_shade_40_reflections.glsl:148).
    // Defaults to 1.0, so every existing scene runs the pre-change arithmetic textually.
    if (gTraceHitT > 0.0) reflectColor *= clamp(pm.specularIntensity, 0.0, 1.0);

    // ── THE AIR ON THE REFLECTED LEG ─────────────────────────────────────────
    // The caller fogs the camera->water leg and nothing else, so a calm fjord
    // under haze mirrored the far mountains clear and saturated while the same
    // mountains seen directly stood blue in the air: the reflection read
    // clearer than the view. The opaque mirror ray got its own leg's air in
    // deferred_shade.comp ("THE AIR ON THE REFLECTED LEG"); this is the water's
    // twin, with the same two closed forms: the height fog's extinction and
    // ambient in-scatter over the hit distance (applyHeteroSurfaceFog), and the
    // sky pixel's fog on an escape (applySkyFog).
    //
    // BEFORE the fire and the splats below, and that order is the point: this
    // fogs what the TRACE returned, a surface at gTraceHitT or the sky at
    // infinity. The media below are composited over it at their own, near
    // distance. Placed after them, an escape gave a campfire and a splat cloud
    // a few metres up the leg the sky's fog, saturated at a grazing ray, and
    // both vanished from the mirror (rg_ab outdoor).
    //
    // Two terms of the opaque block are left out on purpose. The sun's
    // in-scatter march (volumetricDirScatter) is up to 12 shadow rays a pixel, and an
    // ocean is most of a frame. The ParticleField media have their own leg
    // below (pdEmissiveLeg); applyParticleFog here would count them twice.
    //
    // AFTER the specularIntensity scale: that knob dims reflected geometry and
    // leaves an escape at full Fresnel, and the haze a far shore fades into is
    // the horizon sky's colour, so the leg's in-scatter belongs with the escape.
    //
    // Above water only (`below` takes the murk, further down), and only with
    // the air medium on: a scene without fog runs the arithmetic it ran before.
    // With heteroActive raised by a density volume alone hfDensity is 0, and
    // both forms return their input.
    if (!below && clouds.heteroActive > 0.5) {
        reflectColor = airLegFog(reflectColor, reflOrig, R, gTraceHitT, gPrimaryOrigin.y);
    }

    // ── FIRE IN THE MIRROR ───────────────────────────────────────────────────
    // The traced leg above sees geometry and the environment. It does NOT see
    // the participating media — a ParticleField flame is density with a
    // blackbody emission ramp, not a mesh — so a campfire beside a pond
    // reflected only its flicker PointLight's glint and never the flame body.
    // Match the primary leg: multiply the traced radiance by the medium's
    // transmittance and add the emission it produced, marched over the same
    // volumes with the same expression (pdEmissiveLeg, 16 steps a box, emission +
    // extinction only — see its header for what is deliberately left out).
    //
    // tMax is the reflected content's own distance so the march stops at the
    // reflected surface: gTraceHitT < 0 means the ray escaped to the sky, and
    // then the volume boxes are the only thing bounding it. The whole block is
    // behind the same two uniform gates the emission term uses — flags bit 11
    // ("a density volume is live") and pd.counts.y ("something is emissive") —
    // so a scene with no fields, and a dust-only scene as well, runs the
    // pre-change arithmetic textually.
#ifdef PD_LINEAR
    if (flagOn(2048u) && pd.counts.y != 0u) {
        vec3 legEmis;
        const float legT = pdEmissiveLeg(reflOrig, R, gTraceHitT > 0.0 ? gTraceHitT : 1e30,
                                         legEmis);
        reflectColor = reflectColor * legT + legEmis;
    }
#endif

    // ── SPLATS IN THE MIRROR ─────────────────────────────────────────────────
    // Same argument, same ray, different medium: a SplatCloud is composited by
    // SplatPass's tile rasterizer AFTER this shade, so the traced leg above
    // cannot see it even in principle — and a cloud behind the camera, the case
    // that motivates the whole design, is out of reach of any screen-space
    // scheme. svLeg marches the volume SplatPass baked for exactly this
    // (plans/splat-volume-reflections.md); flags bit 12 is the single uniform
    // gate, set only for the PRIMARY view, so a splat-free scene — and every
    // secondary/sensor view — runs the pre-change arithmetic textually.
    if (flagOn(4096u)) {
        vec3 svEmis;
        const float svT = svLeg(reflOrig, R, gTraceHitT > 0.0 ? gTraceHitT : 1e30, svEmis);
        reflectColor = reflectColor * svT + svEmis;
    }

    // ── THE MIRROR IS UNDER WATER ────────────────────────────────────────────
    // Third medium on the same leg, and the one that decides whether the from-
    // below surface reads at all: R points DOWN into the water column, so the
    // traced leg runs through the very murk the caller composites onto the
    // primary. Skip it and total internal reflection becomes an impossibly clean
    // mirror — a crisp hull at 40 m inside water whose direct view fades out by
    // 15. applyMurk is the same expression and the same medium the primary leg
    // gets, so the two cannot disagree. A ray that escaped (gTraceHitT < 0) is
    // heading down and never leaves the water, so it takes the saturating 10 km
    // leg, i.e. the infinite-murk limit applyMurkSky returns.
    if (below) {
        const float legT = (gTraceHitT > 0.0) ? min(gTraceHitT, 1.0e4) : 1.0e4;
        reflectColor = applyMurk(reflectColor, reflOrig, reflOrig + R * legT);
    }
    // ── THE NEXT WAVE ────────────────────────────────────────────────────────
    // A ray that leaves the water low meets the next wave. The trace passes
    // through the water (its crests would be met as an opaque sheet), so the
    // share the waves stop is Smith's, for the waves the lobe holds (in lobeW)
    // and, here, for the ones the normal draws; and what it brings back is the
    // sea's own light seen low, its mirror of the same sky over its body, added
    // once that body is known (below). It was black where the lobe stopped it
    // and the open sky where the normal's waves should have: the same water
    // darkened as it drew off.
    const vec3 reflectOpen = reflectColor;
    if (!below && gWaterDrawnVar > 0.0) lobeW *= waterBeckmannG1(dot(R, Nsurf), sqrt(gWaterDrawnVar));
    // The drawn facet's weight (THE REFLECTION LOBE) is on all the drawn ray
    // brought back: the surface or sky it met and the air, fire and splats on
    // its leg alike.
    reflectColor *= lobeW;
    // Where the eye moves sideways, what is mirrored slides along the water that shows it: the fast mode's mean (below) goes back
    // as far as that stays inside the lobe.
    if (mirrorFrames > 1.0) {
        mirrorFrames = min(mirrorFrames, sqrt(aT * aX) * length(P - gPrimaryOrigin) / max(pc.camDelta, 1e-6));
        if (gTraceHitT > 0.0 && gTraceHitMoved) mirrorFrames = min(mirrorFrames, 8.0);
    }

    // Transmission. From BELOW it is Snell's window; from above, the analytic
    // deep-water body (+ an optional shallow bottom).
    vec3 transmitColor;
    if (below) {
        // ── SNELL'S WINDOW ───────────────────────────────────────────────────
        // Inside the critical cone the refracted ray exits upward into air, so
        // the transmitted radiance is simply the sky along it — the WHOLE upper
        // hemisphere squeezed into ~97°, which is what makes the window both
        // bright and compressed. Sampled at the reflection's own LOD so the sun
        // disc survives (it is the brightest thing an underwater shot has) while
        // a point-feature sky still does not speckle across the chop.
        //
        // NO SCENE TRACE, deliberately: rigging, topsides and gulls ABOVE the
        // surface are absent from the window. The sky outweighs them by orders
        // of magnitude and a trace here would add a second full radiance ray to
        // every water pixel. Accepted for v1 — named so a mast that fails to
        // appear overhead reads as a known approximation, not a bug.
        const vec3 wDir = refract(-V, N, ior);
        transmitColor = (dot(wDir, wDir) > 1e-6)
                      ? sampleEnvLod(normalize(wDir), reflLod)
                      : reflectColor;// outside the window there is no transmitted ray (F == 1)
    } else {
        // Two media for the column under this surface (the murk the scene
        // declared, or the material's own), one refracted probe for a bottom in
        // either, and ONE traceRadiance call that shades the bottom for both:
        // each call site is a whole inlined copy of traceRadiance, and the
        // copies are what the driver's compile time is made of. Each medium
        // keeps its own probe before the call and its own use of the result
        // after it.
        const bool murkColumn = murkLive() && fog.murkDensity >= kMurkIsWater;
        bool  bottomHit = false;// the probe met something that is not a wave crest
        gShoreThick     = 1.0e3;
        float washDeep  = 1.0e3;// m: how deep the wash is here, where it is a thin sheet
        float led       = 0.0;  // m: of the way to the bottom that is not through water
        vec3  uwOrigin  = vec3(0.0);
        vec3  dRef      = vec3(0.0);
        float dBot      = 0.0;
        float maxVis    = 0.0;
        // The material path's terms, used again after the bottom trace.
        float skyLum    = 0.0;
        vec3  deepBody  = vec3(0.0);
        vec3  sigmaT    = vec3(0.0);
        vec3  sigmaS    = vec3(0.0);
        float bodyLeg   = -1.0;
        if (murkColumn) {
            // ── ONE MEDIUM, FROM ABOVE TOO ──────────────────────────────────────
            // The scene declared a murk (setUnderwaterMurk + setFogWaterSurfaceY),
            // so the column under this surface IS that murk — the same medium the
            // primary leg gets from below, the from-below mirror above, and every
            // particle sprite on both sides. Until this branch existed the view
            // from above used the MATERIAL's Beer-Lambert (attenuationColor over
            // attenuationDistance, sun path doubled) plus the analytic deep body,
            // so a hull at 3 m kept ~(0.007, 0.18, 0.27) of its light while a
            // sprite beside it, on the murk, kept 0.66 achromatic: the prop
            // ghosted into teal and the cavitation ropes blazed through the waves.
            // Two water models for one column; this makes it one. Refract the view
            // ray for real, probe for what is under the surface, and hand the hit
            // to applyMurk over the actual in-water leg — attenuation and veil
            // from the same expression the primary leg uses, so the two cannot
            // disagree. A miss is the infinite column, which is applyMurkSky's
            // saturated limit — exactly what the env miss shows from below.
            // Gated on murkLive(), so every scene without a murk keeps the
            // material path below byte-for-byte.
            dRef = refract(-V, N, 1.0 / ior);
            // From the air side a transmitted ray always exists; the guard only
            // covers a degenerate normal.
            if (dot(dRef, dRef) < 1e-6) dRef = -N;
            dRef = normalize(dRef);
            transmitColor = applyMurkSky(dRef);
            // Beyond ~6 optical depths the hit term is < ~2% — invisible. The same
            // budget the material path uses, on the medium that is actually there.
            maxVis   = min(6.0 / fog.murkDensity, 1.0e4);
            uwOrigin = P - N * SHADOW_EPS;
            float t;
            const int hitId = rayMeets(gl_RayFlagsNoneEXT, kRayMaskAll, uwOrigin, 1e-3, dRef, maxVis, t);
            if (hitId >= 0 && geoms[hitId].foamAddress == 0ul) {// not a wave-crest self-hit
                bottomHit = true;
                dBot      = t;
            }
        } else {
        // Two terms:
        //
        // 1) ANALYTIC deep-water body — deliberately NOT a refraction ray for the
        // body itself. A stochastic downward continuation self-intersects this same
        // choppy surface (adjacent wave crests), which traceRadiance then shades as
        // opaque water → a chaotic black/white speckle that fills the screen when
        // viewed from ABOVE (F≈0.02 there, so the transmission term dominates).
        // Instead: the Beer-Lambert absorption tint lit by ambient skylight → a
        // smooth deep blue-green. (The path tracer can refract correctly because it
        // CONTINUES the path with medium tracking across the bounce.)
        vec3 tint = vec3(1.0);
        if (pm.attenuationDistance > 0.0)
            // 2× the crossing depth → an approximate down+up Beer-Lambert (2 crossings
            // over a dark seabed). The deeper absorption darkens it AND shifts it bluer
            // (red absorbs first), turning the old washed grey into rich deep-ocean blue.
            tint = pow(max(pm.attenuationColor, vec3(1e-6)), vec3(2.0 * pm.thickness / pm.attenuationDistance));
        // Lit by the sky's BRIGHTNESS (scalar luminance), NOT the coloured env — the
        // coloured sky washed the absorption hue to a dull grey. Scalar skylight keeps
        // the deep blue SATURATED. A view-depth term deepens it looking straight down
        // (longer water column) → a foreground-deep / horizon-bright gradient.
        // Dimmed (×0.45) because the deep body sits over a near-black seabed.
        //
        // BOTH terms keyed on SMOOTH per-view quantities, NOT the chop-perturbed N:
        // skyLum at the fixed zenith, depthFade on the view ELEVATION (V.y). Keying
        // them on N made every fine-cascade crest a 2.5×-brighter saturated-teal
        // BLOTCH (the deferred ocean's "cyan patches" — diagnosed by isolating this
        // term: the blotch pattern was entirely transmit). The analytic water BODY is
        // a smooth volumetric quantity; the chop belongs to Fresnel/reflection only.
        skyLum    = dot(sampleEnvBare(vec3(0.0, 1.0, 0.0), maxLod), vec3(0.2126, 0.7152, 0.0722));
        const float depthFade = mix(1.0, 0.4, clamp(V.y, 0.0, 1.0));// darker looking down into the column
        deepBody  = tint * (skyLum * 0.35 + lights.ambient) * depthFade;
        transmitColor = deepBody;

        // ── VOLUME EXTINCTION (absorption + scattering) ──────────────────────────
        // Everything from here to the in-scatter block is gated on
        // pm.scatterDistance > 0.0, so a material that never sets it takes the
        // byte-identical old arithmetic. sigma_a is read back out of the SAME
        // Beer-Lambert the tint above uses — attenuationColor is the per-
        // attenuationDistance transmittance, so sigma_a = -ln(att)/attDist [1/m]
        // — which keeps one medium description, not two.
        if (pm.scatterDistance > 0.0) {
            const vec3 sigmaA = (pm.attenuationDistance > 0.0)
                              ? -log(max(pm.attenuationColor, vec3(1e-4))) / pm.attenuationDistance
                              : vec3(0.0);
            sigmaS = pm.scatterColor / pm.scatterDistance;
            // Floored: sigmaT divides below, and a channel with neither absorption
            // nor scattering is a vacuum whose in-scatter is zero anyway.
            sigmaT = max(sigmaA + sigmaS, vec3(1e-4));
        }
        // bodyLeg (declared above; -1 means "not probed yet") is the length of
        // the in-water leg for the single-scattering integral; the shallow-
        // bottom probe below sets it to the real bottom distance when it finds one.

        // 2) SHALLOW BOTTOM — the pond/shore path. Refract the view ray for real
        // and probe for geometry within the Beer-Lambert visibility range; a hit
        // (sand, rocks, a hull below the waterline) is shaded deterministically and
        // ADDED with the absorption over the actual in-water path. Design notes:
        //  • The deterministic single refracted ray doesn't have the deep path's
        //    speckle problem: it only degenerates when it re-hits the WATER surface
        //    (steep chop relative to depth) — detected via the instance's water
        //    marker (foamAddress) and dropped, falling back to the body alone.
        //  • deepBody stays UNREDUCED: its ×0.35/×0.45 constants were calibrated
        //    over a finite dark seabed, so the finite-column energy loss is already
        //    baked in — cross-fading by transmittance would double-count it and
        //    darken every existing deep scene. Adding the attenuated bottom instead
        //    keeps deep water bit-identical (dark bottom × tint ≈ 0) and lets a
        //    bright shallow floor show through. Mild over-energy where both terms
        //    are bright; acceptable for the pond regime.
        //  • doShadows=false on the bottom shade: water is opaque-masked for
        //    occlusion queries (see vulkan_shared.h — the PT's caustic energy
        //    balance relies on it), so a shadow ray from the bottom would report
        //    the surface above as a full occluder and render the floor sun-black.
        //    Unshadowed direct + the vertical-depth absorption term is the
        //    workable raster approximation of sunlight penetrating water.
        if (pm.attenuationDistance > 0.0) {
            // Beyond ~6 attenuation lengths the bottom term is < ~2% — invisible.
            maxVis = 6.0 * pm.attenuationDistance;
            const vec3 dRefRaw = refract(-V, N, 1.0 / ior);
            if (dot(dRefRaw, dRefRaw) > 1e-6) {
                dRef     = normalize(dRefRaw);
                uwOrigin = P - N * SHADOW_EPS;
                float t;
                const int hitId = rayMeets(gl_RayFlagsNoneEXT, kRayMaskAll, uwOrigin, 1e-3, dRef, maxVis, t);
                if (hitId >= 0 && geoms[hitId].foamAddress == 0ul) {// not a wave-crest self-hit
                    bottomHit = true;
                    dBot      = t;
                }
            }
        }
        }
        // THE WATERLINE. Where the water is millimetres thick the ray above
        // starts under the ground and meets nothing, which drew a thin line of
        // deep water along every edge. There (and only on a miss over the
        // shallows) look back up the ray from a little way down it: what stands
        // between is the ground the water lies on.
        if (maxVis > 0.0 && fog.shoreAddr != uvec2(0u)) {
            // (in a thin sheet on a rock the ray may start inside the rock and come out at the sea floor far below: the
            // wash knows how deep the water is there)
            const OceanShoreWash ws = oceanShoreWashAt(packUint2x32(fog.shoreAddr), P.xz);
            if (ws.share > 0.5 && ws.depth < 0.4) {
                if (bottomHit && dBot * max(-dRef.y, 0.0) > ws.depth + 0.4) bottomHit = false;
                washDeep = ws.depth;
            }
        }
        if (!bottomHit && maxVis > 0.0 && fog.shoreAddr != uvec2(0u)) {
            float wgt;
            const float d = oceanShoreDepthAt(packUint2x32(fog.shoreAddr), P.xz, wgt);
            float at;// (a face is as deep as the water before it: there the ground is told by what it keeps wet)
            const bool ground = oceanShoreWetTops(packUint2x32(fog.shoreAddr), 0u, P.xz, at).x > 0.2 * kNoGround && at > 0.0;
            if ((wgt > 0.0 && d < 0.4) || ground) {
                if (kFeelers) gWaterLeft = true;
                const float back = 0.2;
                rayQueryEXT rq;
                // (past the water itself: the surface the rays see is coarser than the
                // one drawn, and where it lay under the ground it was met first and
                // ended the search: black slits along the edge)
                rayQueryInitializeEXT(rq, topAS, gl_RayFlagsNoOpaqueEXT, kRayMaskAll,
                                      P + dRef * back, 0.0, -dRef, back + 0.02);
                while (rayQueryProceedEXT(rq)) {
                    if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT &&
                        geoms[rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false)].foamAddress == 0ul)
                        rayQueryConfirmIntersectionEXT(rq);
                }
                if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
                    const float t = rayQueryGetIntersectionTEXT(rq, true);
                    // (from well clear of the ground: started a few centimetres off it, the trace slipped by it too, and a
                    // sheet's rim was a bright line, the light of a deep sea)
                    led       = 0.22;
                    uwOrigin  = P + dRef * (back - t - 0.03 - led);
                    dBot      = 0.03;
                    bottomHit = true;
                }
            }
        }
        if (kFeelers && (gWaterLeft || bottomHit)) {
            gWaterLeft = true;
            return vec3(0.0);
        }
        gShoreThick = min(gShoreThick, washDeep);
        vec3 bottom = vec3(0.0);// what the refracted ray shows under the surface
        if (bottomHit) {
            // doShadows=false in both media: water is opaque-masked for occlusion
            // queries (see vulkan_shared.h), so a shadow ray from the bottom would
            // read the surface overhead as a full occluder and render the floor
            // sun-black. cheapHits=false: the floor IS the subject, keep it sharp;
            // probeHitFill=false: probes cannot resolve the underwater cavity.
            // (and passes any water: at the waterline the sheet lies within
            // millimetres of the ground the ray is after)
            gWetSubmerged   = true;
            gTraceSkipWater = true;
            gTraceDeferMiss = true;
            if (washDeep < 0.6 && doShadows && lights.dirCount > 0u) {
                const vec3 L = normalize(lights.dirLights[0].direction);
                gSunThrough  = dot(N, L) > 0.0 ? primarySunVis(0u, P, N, P + N * SHADOW_EPS, L, false) : 1.0;
                if (dot(N, L) > 0.0) gWaterSunVis0 = gSunThrough;
            }
            bottom = traceRadiance(uwOrigin, dRef, /*doShadows=*/false,
                                   maxLod, 0.12 * maxLod, seed,
                                   /*cheapHits=*/false,
                                   /*probeHitFill=*/false,
                                   /*envInt=*/1.0);// transmitted, not IBL
            gSunThrough     = 1.0;
            gWetSubmerged   = false;
            gTraceSkipWater = false;
            gTraceDeferMiss = false;
            // The probe is opaque to everything, so it stops at the first
            // triangle; this trace passes a cutout's clear texel, a blend and
            // glass. The water in front of what it shows is as long as ITS way: a
            // net hung under the surface had the bed behind its meshes drawn
            // through the half metre of water over the net. What passes them all
            // and meets nothing sees the column go on, not the sky under the
            // horizon: transmitColor holds that column's light here, whichever
            // the medium.
            dBot    = max(dBot, gTraceHitT - led);
            bottom += gTraceMissTput * transmitColor;
            if (gTraceHitT < 0.0 && any(greaterThan(gTraceMissTput, vec3(0.0)))) bottomHit = false;
        }
        if (bottomHit) {
            gShoreThick = min(dBot * max(-dRef.y, 0.0), washDeep);
            if (murkColumn) {
                // murkSunCaustic on the hit's direct light is what the from-below
                // primary gets too.
                transmitColor = applyMurk(bottom, uwOrigin, uwOrigin + dRef * dBot);
            } else {
                // View path + approximate sun path (vertical depth) through
                // the column, Beer-Lambert per channel.
                const float sunPath = dBot * (1.0 + clamp(-dRef.y, 0.0, 1.0));
                // With scattering live the column removes light by the FULL
                // extinction, not absorption alone: light scattered out of
                // the bottom ray is gone from it (it reappears in the
                // in-scatter term below, which is where that energy goes).
                // The else branch is the old expression, textually.
                const vec3  Tbot    = (pm.scatterDistance > 0.0)
                                    ? exp(-sigmaT * sunPath)
                                    : pow(max(pm.attenuationColor, vec3(1e-6)),
                                          vec3(sunPath / pm.attenuationDistance));
                // The body veil builds up over the water column: SCALAR
                // exponential saturation with a half-attenuation-length
                // constant. Deep water (d ≥ ~2 lengths) keeps ≥96% of the
                // calibrated deepBody — visually the old look — while a
                // metre-deep pond sheds most of the veil so its floor
                // reads instead of drowning in deep-ocean teal. Scalar on
                // purpose: a per-channel weight would hue-shift the body.
                const float bodyW = 1.0 - exp(-dBot / (0.5 * pm.attenuationDistance));
                // The probe stops at maxVis, so a floor that slopes away
                // crosses from "hit" to "no hit" along a depth isoline. Tbot
                // is small there (attenuationColor^6..12) but the floor it
                // multiplies is unshadowed sunlit albedo, so the residual
                // step printed as a hard band parallel to the shore in a
                // top-down view (netpen --terrain, 2026-09-05). Fade the
                // floor term out over the last 30% of the probe range so
                // the two branches meet continuously.
                const float edgeFade = 1.0 - smoothstep(0.7 * maxVis, maxVis, dBot);
                transmitColor = deepBody * bodyW + bottom * Tbot * edgeFade;
                bodyLeg = dBot;// the in-scatter integral stops at the floor
            }
        }
        if (!murkColumn) {

        // ── SINGLE SCATTERING IN THE WATER COLUMN ────────────────────────────────
        // The block above is pure Beer-Lambert: it can only ever REMOVE light from
        // the column, so the transmitted side is at best a darkened skylight. That
        // is why glacial and silty fjord water — bright turquoise precisely BECAUSE
        // rock flour scatters skylight sideways into the eye — could only be faked
        // by stretching attenuationDistance to non-physical values. This puts the
        // light back IN.
        //
        // ONE expression for the in-water leg: the deep body and the shallow-bottom
        // case differ only in the leg length handed to it (bodyLeg), never in the
        // integral.
        if (pm.scatterDistance > 0.0) {
            // Refracted view leg — the same refract() the bottom probe uses. From
            // the air side a transmitted ray always exists; the guard is for a
            // degenerate normal only.
            vec3 dRef = refract(-V, N, 1.0 / ior);
            if (dot(dRef, dRef) < 1e-6) dRef = -N;
            dRef = normalize(dRef);
            // No bottom within reach → integrate to the visibility limit, the same
            // 6-optical-depth budget the bottom probe budgets: past it the
            // exponential below is within 0.3% of its saturated value.
            const float legLen = (bodyLeg > 0.0)
                               ? bodyLeg
                               : 6.0 / max(max(sigmaT.r, sigmaT.g), sigmaT.b);

            // Light ENTERING the column at this surface point. Both terms are
            // Fresnel-transmitted (1-F) — what reflects off the surface is already
            // accounted for in reflectColor.
            //   • sky: the hemisphere is already integrated, so it is isotropic and
            //     takes no phase factor. Scaled by kWaterInScatterSky against the
            //     SAME skyLum the deep body uses (see the constant's note).
            //   • sun: a delta light, so it gets the HG phase between the refracted
            //     view leg and the refracted sun leg. Shadowed exactly as the
            //     surface is — a cliff shadow on the water must darken the glow
            //     under it, or the column lights up inside the shadow.
            vec3 Ein = vec3(skyLum * kWaterInScatterSky) + lights.ambient;
            const vec3 sunOrigIn = P + N * SHADOW_EPS;
            for (uint i = 0u; i < lights.dirCount; ++i) {
                const vec3  L   = normalize(lights.dirLights[i].direction);
                const float ndl = dot(N, L);
                if (ndl <= 0.0) continue;// sun below the surface plane: no transmitted beam
                float vis = 1.0;
                if (doShadows) {
                    vis = (i == 0u && gWaterSunVis0 >= 0.0) ? gWaterSunVis0
                                                            : primarySunVis(i, P, N, sunOrigIn, L, false);
                    if (i == 0u) gWaterSunVis0 = vis;
                }
                if (vis <= 0.0) continue;
                vec3 sunRefr = refract(-L, N, 1.0 / ior);
                if (dot(sunRefr, sunRefr) < 1e-6) continue;
                sunRefr = normalize(sunRefr);
                const float phase = min(hgPhase(dot(dRef, sunRefr), kWaterInScatterG) * 4.0 * PI,
                                        kWaterInScatterPhaseMax);// 1 == isotropic
                const vec2 dim = waterSunDim(i, P, L);
                Ein += lights.dirLights[i].color * (ndl * vis * dim.x * dim.y * phase);
            }
            Ein *= (1.0 - F);

            // Source sigma_s·E_in attenuated by exp(-sigma_t·t), integrated over
            // t in [0, legLen]:  (sigma_s/sigma_t)·E_in·(1 - exp(-sigma_t·legLen)).
            // SATURATING by construction — looking straight down lengthens the leg
            // but the term can never exceed the single-scattering albedo times the
            // incident light, so there is no blow-up down the column.
            const vec3 inScatter = (sigmaS / sigmaT) * Ein * (1.0 - exp(-sigmaT * legLen));

            // NO DOUBLE COUNT. The analytic deepBody is itself a stand-in for the
            // light that comes back out of a deep column — over a truly dark seabed
            // pure absorption returns nothing, and `skyLum * 0.35` is the hand-fit
            // that made deep water look lit at all. Now that the in-scatter is
            // computed for real, the stand-in is faded out by exactly the fraction
            // of extinction that IS scattering (the single-scattering albedo, as a
            // scalar so the body's hue does not shift). A non-scattering medium
            // keeps the old body whole; a strongly scattering one hands the job
            // over to the physical term instead of stacking two copies of it.
            const float ssAlbedo = clamp(dot(sigmaS / sigmaT, vec3(0.2126, 0.7152, 0.0722)),
                                         0.0, 1.0);
            transmitColor = transmitColor * (1.0 - ssAlbedo) + inScatter;
        }
        }
    }

    // ── WAKE FIELD: bubbles under the surface ────────────────────────────────
    // A propeller's race is full of air for seconds after the film on top has
    // gone. Seen from above that is not white: the bubbles turn back light
    // that has been through a few decimetres of this water, so it is the
    // water's own hue, pale and milky, and it takes the sun and the shadows a
    // lit surface takes. Shaded as a diffuse body under the surface (the macro
    // normal: it is a volume, the chop is not in it) and laid in place of the
    // deep body by its optical thickness. The hue is the material's own
    // attenuation colour, so it follows whatever sea the scene has made: the
    // light has been down through the water and back, which is that colour
    // taken twice and a half (a grey-green sea gives a teal wash). LOOK
    // constants, chosen by eye on the storm scene's hull wash (2026-11-12):
    // the bubbles turn back half the light, nine tenths of it in the water's
    // hue, and hide the deep water 2.5 times as fast as the air thickens.
    if (!below && gWake.g > 2e-3) {
        vec3 hue = max(pm.attenuationColor, vec3(1e-4));
        hue = mix(vec3(1.0), pow(hue / max(max(hue.r, hue.g), hue.b), vec3(2.5)), 0.9);
        const vec3 aerDiff = sampleEnvDiffuse(Nmacro) + lights.ambient + hemiAmbient(Nmacro);
        const vec3 aerLit  = shadeDiffuseDirect(P, Nmacro, V, 0.5 * gWakeAlbedo * hue, 1.0, 0.0,
                                                vec3(0.0), doShadows, aerDiff,
                                                vec3(0.0), 0.0,
                                                vec3(0.0),
                                                0.0, 1.3, 0.0, seed,
                                                /*addEmissive=*/true,
                                                /*cheapHit=*/false);
        // The air is not an even cloud: it comes up in the plumes the
        // turbulence gathers it into, with clear water between, and drawn
        // even it is a milky haze lying on the sea. Its thickness takes the
        // same pattern the foam above it is cut from (the photo, on the
        // water's rest coordinates, so it rides and never slides): thick
        // under the foam, a third as thick in the gaps.
        float plumes = 1.0;
        if (kOceanCrestFoam != 0u && gWakeLace > 0.0) {
            const vec2  qA = wP - gCrestDisp + gFoamShift;
            const float dA = length(P - gPrimaryOrigin);
            const float pxA = (cam.camAux.x > 0.5 ? 1.0 : dA) * 2.0 * cam.projInverse[1][1] / max(float(pc.height), 1.0);
            // 13 m across one tile: the plumes are larger than the lace on them
            const float lodA = log2(max(1.0, pxA / max(dot(Nmacro, V), 0.05) * 512.0 / 13.0));
            plumes = mix(0.33, 1.0, smoothstep(0.15, 0.85, textureLod(oceanCrestFoamPattern, qA / 13.0 + 0.37, lodA + 1.5).r));
        }
        // (a sheet of water a few centimetres deep over rock holds few of them: it is clear)
        plumes *= 1.0 - exp(-gShoreThick / 0.35);
        // (the cover's mean over the pixel, as a thickness, thinned by the plumes)
        transmitColor = mix(transmitColor, aerLit, 1.0 - pow(max(1.0 - gWakeDrawn.y, 1e-4), plumes));
    }

    if (!below) reflectColor += max(lobeAll - lobeW, 0.0) * mix(transmitColor, reflectOpen, F);// THE NEXT WAVE
    if (kFast) reflectColor = waterMirrorMean(reflectColor, px, mirrorFrames);// (all that the draw decided)
    // (the last of a sheet has no surface of its own left to shine: the wet ground under it goes on from there)
    vec3 col = mix(transmitColor, reflectColor, F * smoothstep(0.0, 0.06, gShoreThick));

    // ── Sun/light specular GLINTS ─────────────────────────────────────────────
    // Sharp analytic GGX highlights of the scene lights across the FFT-perturbed
    // facets — the glittering sparkle that sells "ocean". shadeWater never did this
    // (only reflect+transmit), so the deferred water was flat/dull; the env
    // reflection alone misses it (the scene's directional sun isn't baked into the
    // HDRI). The clearcoat layer (pm.clearcoat) adds a 2nd tighter lobe. This is the
    // bulk of the dull→epic difference, added here via analytic light NEE.
    {
        const float specRough = max(effRough, 0.03);
        const float kG        = (specRough + 1.0) * (specRough + 1.0) / 8.0;
        const float ccRough   = clamp(pm.clearcoatRoughness, 0.03, 0.3);
        const vec3  sunOrig   = P + N * SHADOW_EPS;
        for (uint i = 0u; i < lights.dirCount; ++i) {
            const vec3  L   = normalize(lights.dirLights[i].direction);
            const float ndl = dot(N, L);
            if (ndl <= 0.0) continue;
            float vis = 1.0;
            if (doShadows) {
                vis = (i == 0u && gWaterSunVis0 >= 0.0) ? gWaterSunVis0
                                                        : primarySunVis(i, P, N, sunOrig, L, false);
                if (i == 0u) gWaterSunVis0 = vis;
            }
            if (vis <= 0.0) continue;
            float spec;
            if (kOceanChop != 0u) {
                // The light's lobe takes back the short waves' spread the pixel
                // does not draw (gWaterCapUndrawn), widens by the light's disc
                // as the water mirrors it (a disc of tan-radius r spreads the
                // mirror slope by r^2/16 along the plane of incidence and
                // r^2/(16 (v.h)^2) across it), has the sea's Gaussian slopes,
                // and is drawn as the facets that mirror the light, counted:
                // the reflection keeps its crisp mirror of the drawn waves, the
                // sun glitters over them.
                const float aE  = specRough * specRough;
                const float vh  = max(dot(V, normalize(V + L)), 0.1);
                const float tr2 = pc.sunTanHalfAngle * pc.sunTanHalfAngle;
                const float aG  = sqrt(aE * aE + gWaterCapUndrawn + tr2 * (1.0 + 1.0 / (vh * vh)) / 16.0);
                const float rG  = sqrt(aG);
                const float kGg = (rG + 1.0) * (rG + 1.0) / 8.0;
                spec = waterGlint(N, V, L, NdotV, ndl, r0, rG, kGg, pm.clearcoat, ccRough, aG)
                     * waterSunGlints(P, N, V, L, aG);
            } else {
                spec = waterGlint(N, V, L, NdotV, ndl, r0, specRough, kG, pm.clearcoat, ccRough, 0.0);
            }
            const vec2 dim = waterSunDim(i, P, L);
            vec3 c = spec * ndl * lights.dirLights[i].color * (vis * dim.x * dim.y);
            // Directional lights are deltas → GGX spikes; clamp so a glint blooms
            // bright but never fireflies. (×4 over the global clamp → bright suns.)
            const float cl = max(max(c.r, c.g), c.b);
            const float gMax = pc.fireflyClamp * 4.0;
            if (cl > gMax) c *= gMax / cl;
            col += c;
        }
        // POINT and SPOT lights — the same GGX glints with range and
        // inverse-square attenuation (and, for a spot, its cone), so a sweeping
        // beam (lighthouse) lights the waves it crosses instead of existing only
        // as the in-scattered air volume, and a lantern over the sea lights the
        // waves under it as it lights the hull beside it.
        // The lights are THIS PIXEL'S CLUSTER CELL, as the opaque path's are
        // (analyticDirectSplit), not the UBO's eight strongest of each type: in
        // a scene with more than eight (a town's street lamps, a road's head
        // lamps) a boat's flood light is rarely among those, and it lit her deck
        // and left the water under it black. A cell is culled by each light's
        // range, so what is looped here is what can reach the pixel.
        const uint cellBase = clusterCellBase(px, clusterDist);
        const uint cCnt = (pc.clusterLightCount == 0u)
                              ? 0u
                              : min(clusterGrid[cellBase], kClusterMaxPerCell);
        for (uint ci = 0u; ci < cCnt; ++ci) {
            const uint li = min(clusterGrid[cellBase + 1u + ci], pc.clusterLightCount - 1u);
            const bool isSpot = clusterLights[li].type > 0.5;
            vec3 toL = clusterLights[li].position - P;
            const float dist = length(toL);
            if (dist < 1e-4) continue;
            toL /= dist;
            const float ndl = dot(N, toL);
            if (ndl <= 0.0) continue;
            // Falloff as the opaque path's two loops (shadeDiffuseDirect), so the
            // two surfaces agree on how far a light reaches: a spot's cone over
            // dist^decay, a point's distFalloff.
            float atten;
            if (isSpot) {
                const float spotCos   = dot(-toL, clusterLights[li].direction);
                const float spotAtten = smoothstep(clusterLights[li].cosAngleOuter,
                                                   clusterLights[li].cosAngleInner, spotCos);
                if (spotAtten <= 0.0) continue;
                atten = spotAtten / max(pow(dist, clusterLights[li].decay), 0.01);
            } else {
                atten = 1.0 / max(distFalloff(dist, clusterLights[li].decay), 0.01);
            }
            const float range = clusterLights[li].range;
            if (range > 0.0) {
                const float tt = dist / range;
                const float t4 = tt * tt * tt * tt;
                const float wnd = max(1.0 - t4, 0.0);
                atten *= wnd * wnd;
            }
            if (atten <= 1e-6) continue;
            const float smV = (kSM && doShadows)
                    ? smLampVis(clusterLights[li].shadowSlot, clusterLights[li].type > 0.5, P, N,
                                clusterLights[li].position, vec2(SHADE_THREAD)) : -1.0;
            const float vis = smV >= 0.0 ? smV : doShadows ? shadowVis(sunOrig, toL, dist - 1e-2) : 1.0;
            if (vis <= 0.0) continue;
            float spec = waterGlint(N, V, toL, NdotV, ndl, r0, specRough, kG, pm.clearcoat, ccRough, 0.0);
            // Beam POOL — a broad faint sheen where the beam strikes the
            // surface. Real water returns part of a grazing beam diffusely
            // (micro-facets beyond the GGX tail, spray, top-layer scatter);
            // at roughness 0.04 the pure specular lobe is so tight the lit
            // pool would otherwise be invisible unless perfectly aligned.
            spec += 0.035 / PI;
            vec3 c = spec * ndl * clusterLights[li].color * atten * vis;
            const float cl = max(max(c.r, c.g), c.b);
            const float gMax = pc.fireflyClamp * 4.0;
            if (cl > gMax) c *= gMax / cl;
            col += c;
        }
    }

    // ── THE SURF'S FOAM (ocean_shore_depth.glsl, oceanSurfFoam) ─────────────
    // Broken off the beaches' surf wave itself, and the thin white rim where the
    // water runs out over the ground.
    float surfF = 0.0, surfFresh = 0.0;
    vec3  heap = vec3(0.0);// the roller's (oceanShoreHeap), where there is one
    float rolls = 0.0;     // m: how thick it lies
    if (!below && geoms[instIdx].foamAddress > 1ul) {
        const uvec2 sa = WakeTable(geoms[instIdx].foamAddress).shoreDepth;
        if (sa != uvec2(0u)) {
            const vec2  qs = wP - gCrestDisp;
            float       wgt;
            const float dFar = oceanShoreFarDepth(packUint2x32(sa), qs, wgt);
            if (wgt > 0.0) {
                const vec3 clim = (kOceanClimate & 2u) != 0u ? oceanClimate(oceanClimateMap, qs).xyz : vec3(1.0);
                const OceanSurfFoam sfm = oceanSurfFoam(packUint2x32(sa), qs, gShoreAmp * clim, dFar);
                // (in the wash the white is its water's own, carried in the shore's windows: shore_wash.comp)
                const OceanShoreWash ws = oceanShoreWashAt(packUint2x32(sa), wP);
                const float sfs = 1.0 - ws.share;
                // (at its very edge the surface lies in the ground, and no ray from it finds how deep the water is)
                if (ws.share > 0.5) gShoreThick = min(gShoreThick, ws.depth);
                rolls = ws.share * ws.roller * smoothstep(0.02, 0.07, ws.depth);
                if (rolls > 0.012) heap = oceanShoreHeap(oceanShoreHeapAt(wP, ws), ws.u, oceanShoreWashClock(packUint2x32(sa)), 4);
                surfF     = sfs * sfm.cover;
                surfFresh = sfs * sfm.fresh;
                // The lip of the run-up: white where the water's edge climbs
                // (it stands as high as it has of late), torn, and left behind
                // as it drains: an edge that only drains has next to none.
                if (sfs * sfm.env > 0.0 && gShoreThick < 0.15) {
                    float       nearW;
                    const float film   = oceanShoreWetTops(packUint2x32(sa), 0u, wP, nearW).x;
                    const float climbs = nearW > 0.0 ? 1.0 - smoothstep(0.02, 0.09, film - (P.y - fog.shoreRestY)) : 0.0;
                    const float edge = (0.035 + 0.06 * oceanSurfNoise(qs / 0.7 + 2.9)) * sfm.lip;
                    const float rim  = sfs * sfm.env * (1.0 - smoothstep(0.4 * edge, edge, gShoreThick)) *
                                       mix(0.12, 1.0, climbs) * smoothstep(0.15, 0.75, oceanSurfNoise(qs / 0.23) + 0.35 * climbs);
                    surfF     = max(surfF, rim);
                    surfFresh = max(surfFresh, rim);
                }
            }
        }
    }
    // (a trace too faint to see would still run the whole foam path)
    if (surfF < 0.03) surfF = 0.0;

    // ── FOAM ON THE WATER (DisplacedMesh::Params::crestFoam) ─────────────────
    // Compiled in only for a frame that has it on (spec constant 8). Two
    // layers, lit as one: the sea's own whitecaps, and the wash, what the
    // vessels and the surf have left. Both open against a photograph of sea
    // foam (binding 92; rank-equalised, so foam of level F shows where
    // photo > 1 - F) laid on the water's REST coordinates q, those of the
    // parcel that lies at the pixel (gFoamShift), so the foam rides and
    // stretches with the water and never slides over it.
    //
    // THE SAME FROM EVERY DISTANCE. What a pixel shows is the mean of what is
    // under it, and the foam's opacity is a curved function of its level and
    // of the photo, so it is the opacity that is averaged, never its inputs:
    // the levels are averaged as drawn (foam_crest.comp's .g, gWakeDrawn), and
    // over the photo the opacity is integrated across the span of values the
    // pixel holds, which is what the fetch averaged away.
    //
    // Lit as foam is: a Lambertian reflector under water's own interface (F0 =
    // 0.02). From below it is a dull raft: foam seen from underneath.
    if (kOceanCrestFoam != 0u && pc.oceanFoamTileSize > 0.0 && geoms[instIdx].foamAddress != 0ul) {
        const vec2  q        = wP - gCrestDisp + gFoamShift;
        const float distF    = length(P - gPrimaryOrigin);
        const float pixWorld = (cam.camAux.x > 0.5 ? 1.0 : distF) * 2.0 * cam.projInverse[1][1]
                             / max(float(pc.height), 1.0);// world m / pixel across the view
        const float pixAlong = pixWorld / max(dot(Nmacro, V), 0.05);
        const float vl       = length(wV);
        const vec2  along    = vl > 1e-4 ? wV / vl : vec2(1.0, 0.0);
        const vec2  gA       = along * pixAlong;
        const vec2  gX       = vec2(-along.y, along.x) * pixWorld;
        const float invTile  = 1.0 / pc.oceanFoamTileSize;
        // The whitecaps' level here: the one whose cover is the mean cover of
        // the foam under the pixel.
        float crestF;
        {
            const vec4 cf = textureGrad(oceanCrestFoam, (q + gShoreBend1) * invTile, gA * invTile, gX * invTile);
            crestF = foamLevel(cf.g);
            if ((kOceanClimate & 2u) != 0u) {
                // The wave climate: the texture keeps the foam this water would
                // have with cascades 0 and 1 at 1, 2/3 and 1/3 of the sea
                // (foam_crest.comp, OCEAN_CLIMATE_LEVELS); take it at the map's
                // level here, cascade 1's (the waves the fold foam counts are
                // mostly its), linearly between levels and to none at 0.
                const float L  = clamp(oceanClimate(oceanClimateMap, q).y, 0.0, 1.0) * 3.0;
                const float fL = L >= 2.0 ? mix(cf.b, cf.r, L - 2.0) : L >= 1.0 ? mix(cf.a, cf.b, L - 1.0) : cf.a * L;
                crestF *= clamp(fL / max(cf.r, 1e-4), 0.0, 1.0);
            }
            // Over shallow water the deep sea's whitecaps go with its waves
            // (ocean_shore_depth.glsl): by the square of the middle cascade's
            // gain, whose waves the fold foam mostly counts. Where the water is
            // shallow enough to break, the surf's own white is the shore
            // windows' (shore_source.comp). And in sheltered water (a harbour,
            // a lee) there are none: a sea cut to half its height does not
            // break.
            crestF *= gShoreGain.y * gShoreGain.y * smoothstep(0.5, 0.9, min(gShoreAmp.y, gShoreAmp.z));
        }
#if CREST_FOAM_SCOUT == 1
        // A 4 m checker on q under the raw level: the checker must ride the waves
        // (squeezed on crests, stretched in troughs) and never slide.
        return vec3(0.12 + 0.30 * mod(floor(q.x * 0.25) + floor(q.y * 0.25), 2.0)) +
               vec3(1.0, 0.35, 0.05) * min(crestF, 2.0);
#endif
        // A slow selector on q keeps one or the other of the photo's two
        // placements (foamPhoto), so neither one's period shows.
        const float sel = smoothstep(-0.3, 0.3, sin(dot(q, vec2(0.17, 0.09)) + 1.7 * sin(dot(q, vec2(-0.07, 0.12)))));

        // ── THE NEAR FOAM ────────────────────────────────────────────────────
        // A texel of the photo is one to two centimetres of water as laid
        // above, so within some ten metres of the camera it was a smear. Foam
        // looks alike over a wide range of sizes, so the same photo is laid
        // once more at 1.1 m a tile (2 mm a texel) and mixed into the pattern
        // with a share that goes with what the pixel can hold of it: in a
        // 900-line picture 45 degrees high, full within ten metres and gone by
        // forty, or sixty looking straight down. Mixed as the other placements
        // are, it moves foam about and adds none, so the cover is what it was
        // and the water farther off is untouched. Its slope lights the
        // raft's own relief (below), which is all a closed sheet shows.
        // LOOK constants (2026-12-12).
        const float nearKept = foamPhotoKept(kFoamTileD, pixWorld, pixAlong);
        const float nearW    = 0.38 * smoothstep(0.55, 0.9, nearKept);
        float nearN = 0.5;
        vec2  nearG = vec2(0.0);// its rise over 12 mm, along q's axes
        if (nearW > 0.0 && (crestF > 1.0 / 512.0 || surfF > 0.0 || gWakeDrawn.x > 1.0 / 512.0)) {
            const mat2  rD = mat2(0.2674988, 0.9635582, -0.9635582, 0.2674988);// 1.3 rad
            const vec2  pD = rD * q / kFoamTileD + vec2(0.19, 0.53);
            const vec2  aD = rD * gA / kFoamTileD, xD = rD * gX / kFoamTileD;
            const float e  = 0.012;
            nearN   = textureGrad(oceanCrestFoamPattern, pD, aD, xD).r;
            nearG.x = textureGrad(oceanCrestFoamPattern, pD + rD * vec2(e, 0.0) / kFoamTileD, aD, xD).r - nearN;
            nearG.y = textureGrad(oceanCrestFoamPattern, pD + rD * vec2(0.0, e) / kFoamTileD, aD, xD).r - nearN;
        }

        // ── The whitecaps ────────────────────────────────────────────────────
        // A breaking crest lays a thick layer, white and nearly closed. The
        // crest runs on, the layer stays on the water behind it and thins: its
        // holes open, then it is a lace, then threads (ocean_foam_cover.glsl).
        // It thins unevenly, in masses a few metres across (the photo laid a
        // second time at 24 m a tile, a little over half the pattern), and it
        // is drawn out along the wind, 1.8 to 1, as the breaker that ran over
        // it left it. LOOK constants (2026-12-11).
        float capCover = 0.0;
        float capSpan  = 1.0;
        float capPhoto = 0.5;
        const float kWind = 1.8;
        const vec2  wDir  = vec2(cos(pc.oceanWindTheta), sin(pc.oceanWindTheta));
        const mat2  toW   = mat2(wDir.x / kWind, -wDir.y, wDir.y / kWind, wDir.x);// q -> (along the wind / kWind, across it)
        if (crestF > 1.0 / 512.0) {
            const float w = 0.55;
            const vec2  n = foamPhoto(toW * q, toW * gA, toW * gX, sel);
            const float u = foamUniformMix(foamUniformMix(n.x, n.y, w), nearN, nearW);
            capPhoto = n.y;
            // the span of photo values under the pixel, never less than a thin edge
            const float tile = mix(kFoamTileA, kFoamTileB, sel) * sqrt(kWind);
            const float kAB  = (1.0 - w) * foamPhotoKept(tile, pixWorld, pixAlong);
            const float kC   = w * foamPhotoKept(kFoamTileC * sqrt(kWind), pixWorld, pixAlong);
            float kept = sqrt((kAB * kAB + kC * kC) / (w * w + (1.0 - w) * (1.0 - w)));
            kept    = length(vec2((1.0 - nearW) * kept, nearW * nearKept)) / length(vec2(1.0 - nearW, nearW));
            capSpan = clamp(1.0 - kept, 0.06, 1.0);
            const float mid = clamp(u, 0.5 * capSpan, 1.0 - 0.5 * capSpan) - 1.0 + crestF;
            capCover = (foamLayerInt(mid + 0.5 * capSpan) - foamLayerInt(mid - 0.5 * capSpan)) / capSpan;
        }

        // ── The wash ─────────────────────────────────────────────────────────
        // The wake field's film and the surf. The film stops just short of a
        // closed sheet: a race is churned water, never a lid, and the last
        // tenth of the photo's range stays open so it shows as foam with water
        // in it rather than as a white shape (oceanWakeDrawn).
        float washCover = 0.0, washAlbedo = 0.0;
        const float filmF = geoms[instIdx].foamAddress > 1ul ? gWakeDrawn.x : 0.0;
        const float washF = 1.0 - (1.0 - filmF) * (1.0 - clamp(surfF, 0.0, 1.0));
        const float surfShare = surfF > 0.0 ? surfF / max(surfF + filmF, 1e-4) : 0.0;
        if (washF > 1.0 / 512.0) {
            const float filmShare = max(filmF > 0.0 ? 1.0 : 0.0, 0.8 * surfShare);
            // A wash is not a stencil. It has foam of every thickness: dense
            // white where the air comes up, and round that a veil thin enough
            // to see the water through. So its edge is wide (the photo's
            // values near the threshold are the veil: 0.22 of the photo's
            // range either way), and the photo is laid a second time much
            // larger (a little over half the pattern), which gathers the foam
            // into masses metres across with open water between. LOOK
            // constants, the middle of four settings compared by eye
            // (2026-11-12).
            const vec2  n    = foamPhoto(q, gA, gX, sel);
            const float w    = 0.55 * filmShare;
            const float norm = inversesqrt(w * w + (1.0 - w) * (1.0 - w));// (two equalised patterns mixed are less spread than one: put it back)
            const float nFar = 0.5 + (mix(n.x, n.y, w) - 0.5) * norm;
            const float nUse = 0.5 + mix(nFar - 0.5, nearN - 0.5, nearW) / length(vec2(1.0 - nearW, nearW));
            const float kAB  = (1.0 - w) * foamPhotoKept(mix(kFoamTileA, kFoamTileB, sel), pixWorld, pixAlong);
            const float kC   = w * foamPhotoKept(kFoamTileC, pixWorld, pixAlong);
            const float span = 1.0 - sqrt(kAB * kAB + kC * kC) * norm;
            const float halfW = max(min(0.04, washF), 0.22 * filmShare);
            // Four places across the span of photo values under the pixel,
            // each drawn as it would be close up, and their mean.
            for (int i = 0; i < 4; ++i) {
                const float ni     = nUse + span * (0.25 * float(i) - 0.375);
                const float inside = clamp((ni - (1.0 - washF)) / (2.0 * halfW) + 0.5, 0.0, 1.0);
                // thick foam is white and nearly closed, the veil round it
                // greyer (0.45 of the white) and half open
                const float thick = smoothstep(0.35, 1.0, inside);
                float albedo = mix(0.85, 0.85 * gWakeAlbedo * mix(0.45, 1.0, thick), filmShare);
                float layer  = mix(0.95 * clamp(surfFresh, 0.0, 1.0), mix(0.55, 0.95, thick), filmShare);
                // The surf's own white: the broken front nearly closed and
                // bright, the lace it leaves paler and more open.
                const float white = max(clamp(surfFresh, 0.0, 1.0), 0.5 * smoothstep(0.3, 1.0, inside));
                layer  = mix(layer, mix(0.62, 0.98, white), surfShare);
                albedo = mix(albedo, mix(0.75, 0.98, white), surfShare);
                washCover  += 0.25 * inside * layer;
                washAlbedo += 0.25 * inside * layer * albedo;
            }
            washAlbedo /= max(washCover, 1e-4);
        }

        // ── The two as one ───────────────────────────────────────────────────
        // Their covers add as covers do, so a whitecap running into a wash
        // joins it.
        const float both  = 1.0 - (1.0 - capCover) * (1.0 - washCover);
        // (it thins out with the last of the water, over the ground that shows there)
        const float lap   = smoothstep(0.0, 0.015 + 0.06 * oceanSurfNoise(q / 0.12 + 4.1), gShoreThick);
        // THE ROLLER covers what it lies on, with a ragged rim: where its domes stand high enough to hide the water.
        const float heaped = rolls > 0.012 ? smoothstep(0.02, 0.07, rolls * (0.20 + heap.x)) : 0.0;
        const float cover  = max(both * lap, heaped) * (below ? 0.12 : 1.0);
#if CREST_FOAM_SCOUT == 2
        return vec3(cover);
#endif
        // ── What the breaker drove under ─────────────────────────────────────
        // A breaking crest carries air down with it, and the bubbles are longer coming up than the foam is going: round
        // and behind a whitecap the water itself is pale and milky, and a whitecap never stands white on black. It is a
        // cloud in the water, without an edge, so it is read as one: the foam's level through a B-spline over texels of
        // a metre and a half, never the texels themselves (a curve steep at no foam at all drew their squares). Where a
        // pixel holds whole patches the mean is taken from the mean of their cover instead. How much of the deep water
        // it hides goes with the breakers' size, so with the wind (oceanPlume). LOOK: three tenths of the light comes
        // back, in the water's own hue.
        float plume = 0.0;
        if (!below && pc.oceanPlume > 0.0) {
            const float texels = float(textureSize(oceanCrestFoam, 0).x) * invTile;// a metre
            const float lod    = log2(max(1.5, sqrt(pixAlong * pixWorld)) * texels);
            const vec2  cloud  = sampleBicubicRGLod(oceanCrestFoam, (q + gShoreBend1) * invTile, max(lod, 0.0));
            const float patchy = smoothstep(1.5, 9.0, pixAlong);// how far the pixel holds whole patches
            const float one    = (1.0 - exp(-2.4 * cloud.x)) * mix(0.72, 1.08, smoothstep(0.1, 0.9, capPhoto));
            plume = pc.oceanPlume * mix(one, min(2.9 * cloud.y, 1.0), patchy);
            plume *= gShoreGain.y * gShoreGain.y * smoothstep(0.5, 0.9, min(gShoreAmp.y, gShoreAmp.z));// (as crestF)
            if ((kOceanClimate & 2u) != 0u) {// and fewer, smaller breakers where the wave climate has less sea
                const float L = clamp(oceanClimate(oceanClimateMap, q).y, 0.0, 1.0);
                plume *= L * L;
            }
        }
        if (cover > 1.0 / 512.0 || plume > 1.0 / 128.0) {
            const float capShare = cover > 1.0 / 512.0 ? capCover / max(capCover + washCover, 1e-4) : 1.0;
            // (light goes down into a heap's folds and comes back blue from the water in it)
            const float fold     = smoothstep(0.22, 0.78, heap.x);
            const vec3  albedo   = mix(vec3(mix(washAlbedo, 0.85, capShare)), mix(vec3(0.22, 0.38, 0.46), vec3(0.93), fold), heaped);
            // Thick foam is a heap of bubbles, not a coat of paint: its light
            // falls on the lumps the photo shows (its thick parts stand
            // highest), over the same footprint, so they fade out where a
            // pixel no longer holds them.
            vec3 Nf = N;
            const float kCap  = capCover > 0.05 ? 0.45 * capShare * capCover * (1.0 - capSpan) : 0.0;
            const float kSurf = surfShare * (1.0 - capShare) * (0.6 + 0.8 * clamp(surfFresh, 0.0, 1.0));
            if (kCap > 0.02 || kSurf > 0.0) {
                const float e  = 0.2;// m
                const bool  cp = kCap > kSurf;
                const mat2  m  = cp ? toW : mat2(1.0);
                const vec2  ga = m * gA / kFoamTileA, gx = m * gX / kFoamTileA;
                const float h0 = textureGrad(oceanCrestFoamPattern, m * q / kFoamTileA, ga, gx).r;
                const float hx = textureGrad(oceanCrestFoamPattern, m * (q + vec2(e, 0.0)) / kFoamTileA, ga, gx).r - h0;
                const float hz = textureGrad(oceanCrestFoamPattern, m * (q + vec2(0.0, e)) / kFoamTileA, ga, gx).r - h0;
                Nf = normalize(N - max(kCap, kSurf) * (hx * wAxisX + hz * wAxisZ));
            }
            if (nearW > 0.0) Nf = normalize(Nf - 1.2 * nearW * both * (nearG.x * wAxisX + nearG.y * wAxisZ));
            if (heaped > 0.0) {
                const vec2 g = clamp(max(rolls, 0.10) * heap.yz, vec2(-1.8), vec2(1.8));
                Nf = normalize(mix(Nf, normalize(N - g.x * wAxisX - g.y * wAxisZ), heaped));
            }
            // Light goes round in a heap of bubbles before it comes out, so the
            // side of a lump away from the sun is not dark (lit by the blue sky
            // alone, it read as blue paint): no lump turns from the sun by more
            // than to six tenths of what the water under it gets, and under a low
            // sun, which would pick out every one, they stand less high.
            if (lights.dirCount > 0u) {
                const vec3  Ls = normalize(lights.dirLights[0].direction);
                const float d0 = max(dot(N, Ls), 0.0);
                Nf = normalize(mix(N, Nf, mix(0.3, 1.0, smoothstep(0.05, 0.55, d0))));
                const float d1 = dot(Nf, Ls);
                const float least = mix(0.6, 0.25, heaped) * d0;// (a heap's domes do shade each other)
                if (d1 < least) Nf = normalize(mix(Nf, N, (least - d1) / max(d0 - d1, 1e-4)));
                // ... and a face of the wave just turned from a low sun is lit
                // through from the foam beside it, not cut off at a line.
                const float d = dot(Nf, Ls);
                Nf = normalize(Nf + Ls * (0.5 * (sqrt(d * d + 0.08) - d)));
            }
            const vec3 cfAmb = sampleEnvDiffuse(Nf) + lights.ambient + hemiAmbient(Nf);
            // (no shadow ray for a thin veil: its shadow would not show)
            const vec3 cfLit = shadeDiffuseDirect(P, Nf, V, albedo, 1.0, 0.0,
                                                  vec3(0.0), doShadows && cover > 0.05, cfAmb,
                                                  vec3(0.0), 0.0,
                                                  vec3(0.02),
                                                  0.0, 1.3, 0.0, seed,
                                                  /*addEmissive=*/true,
                                                  /*cheapHit=*/false);
            if (plume > 0.0) {
                // (under the surface: what the mirror on top takes is not theirs)
                vec3 hue = max(pm.attenuationColor, vec3(1e-4));
                hue = mix(vec3(1.0), pow(hue / max(max(hue.r, hue.g), hue.b), vec3(1.3)), 0.8);
                col += (1.0 - F) * plume * (cfLit * (0.30 / max(albedo.g, 0.1)) * hue - transmitColor);
            }
            col = mix(col, cfLit, cover);
        }
    }

    // ── WAKE FIELD: the film on top ──────────────────────────────────────────
    // The wake field's foam is a density that the water's own flow has carried
    // and torn (wake_field.comp), so its shape is already what motion made of
    // it and nothing is cut into it here: coverage is a soft step on the
    // density, thin film grey and wet, thick film white. Lit as the whitecaps
    // above are. From below it is the dull raft the whitecaps are too.
    if (kOceanCrestFoam == 0u && (gWake.r > 4e-3 || surfF > 0.0)) {// crest foam draws the film itself (above)
        const float cover = max(smoothstep(0.10, 0.45, gWake.r), 0.8 * surfF) * (below ? 0.12 : 1.0);
        const vec3  filmCol  = gWakeAlbedo * mix(vec3(0.66, 0.72, 0.75), vec3(0.97, 0.99, 1.00), smoothstep(0.15, 0.85, gWake.r));
        const vec3  filmDiff = sampleEnvDiffuse(N) + lights.ambient + hemiAmbient(N);
        const vec3  filmLit  = shadeDiffuseDirect(P, N, V, filmCol, 0.8, 0.0,
                                                  vec3(0.0), doShadows, filmDiff,
                                                  vec3(0.0), 0.0,
                                                  vec3(0.04),
                                                  0.0, 1.3, 0.0, seed,
                                                  /*addEmissive=*/true,
                                                  /*cheapHit=*/false);
        col = mix(col, filmLit, cover);
    }
    return col;
}

// In-glass transit for the refraction path. Marches from the entry point along
// the refracted ray to find the EXIT INTERFACE (the next transmissive surface —
// normally the glass's own back face), while handling content embedded inside
// the volume on the way (TransmissionOrderTest middle column):
//   • blend surfaces composite src-over into (over, overT),
//   • cutout surfaces alpha-test (holes pass, solid texels BLOCK),
//   • opaque surfaces BLOCK — the caller stops the refraction there and lets
//     the behind-ray shade the blocker instead of mistaking it for an exit
//     face (which bent the ray with the blocker's normal and never shaded it).
// miss=true if the ray escapes the scene.
// `origin` is the entry point ON the glass surface, not pushed inside it. Real
// glassware walls are 1-2 mm, and the old start (pushed SHADOW_EPS = 1 mm in,
// then a 1 mm tMin) stepped over any wall thinner than ~2 mm along the ray: the
// "exit" became the candle or the far wall and Beer-Lambert ran over the whole
// interior. glTF GlassHurricaneCandleHolder (1.2 mm walls, attenuationDistance
// 1 mm) went deep blue above the bulge, near-black under the rim.
// gGlassExitHeadOn: the exit interface found was met on its FRONT face, so it is
// not this glass's way out but the surface of something nested inside it (a
// liquid in a vessel); the caller hands the ray on before it.
bool gGlassExitHeadOn = false;
// The exit interface's own (triangle) normal, turned along the ray: outward. And how far off it the next leg starts
// (dielectricStep).
vec3  gGlassExitFacet = vec3(0.0, 1.0, 0.0);
float gGlassExitStep  = 0.0;
void traceGlassInterior(vec3 origin, vec3 dir, float maxLod, bool doShadows, inout uint seed,
                        out vec3 hitP, out vec3 hitN, out float dist, out bool miss, out bool blocked,
                        inout vec3 over, inout float overT) {
    vec3  o         = origin;
    float travelled = 0.0;
    // A few float ULPs at the SHADOW_EPS world scale: enough not to re-hit the
    // triangle `o` sits on, far below any wall thickness.
    const float tMin = SHADOW_EPS * 0.05;
    miss = false; blocked = false;
    hitP = origin; hitN = vec3(0.0, 1.0, 0.0); dist = 0.0;
    for (int s = 0; s < 4; ++s) {
        rayQueryEXT rq;
        rayQueryInitializeEXT(rq, topAS, gl_RayFlagsOpaqueEXT, kRayMaskAll, o, tMin, dir, 1e30);
        while (rayQueryProceedEXT(rq)) {}
        if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
            miss = true; hitP = o; dist = travelled;
            return;
        }
        const int          hitId  = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
        const MaterialDesc hm     = entryMat(hitId);
        const int    primId = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        const vec2   bary   = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        const float  tHit   = rayQueryGetIntersectionTEXT(rq, true);
        const mat4x3 w2o    = rayQueryGetIntersectionWorldToObjectEXT(rq, true);
        vec2 uv;
        fetchHit(hitId, primId, bary, w2o, hitN, uv);
        hitP = o + dir * tHit;
        dist = travelled + tHit;

        if (hm.transmission > 0.0) {
            // The entry point is reconstructed from depth and can sit a hair in
            // FRONT of its triangle, so the first segment may meet the entry face
            // itself. Inside the glass the exit face is met from behind (its
            // outward normal along the ray); a face met head-on right at the start
            // is the entry face. Step onto it and go on.
            if (s == 0 && tHit < SHADOW_EPS && dot(hitN, dir) < 0.0) {
                o = hitP;
                travelled += tHit;
                continue;
            }
            gGlassExitHeadOn = rayQueryGetIntersectionFrontFaceEXT(rq, true);
            vec3 e1, e2;
            gGlassExitFacet  = fetchFacetNormal(hitId, primId, w2o, e1, e2);
            if (dot(gGlassExitFacet, dir) < 0.0) gGlassExitFacet = -gGlassExitFacet;
            gGlassExitStep   = dielectricStep(hitP, tHit,
                                              dielectricReach(rayQueryGetIntersectionObjectToWorldEXT(rq, true), e1, e2));
            return;// exit interface (glass back face / nested glass)
        }

        if (hm.alphaCutoff > 0.0) {// cutout: holes pass, solid texels block
            if (materialAlphaAt(hm, uv) < hm.alphaCutoff) {
                o = o + dir * (tHit + 1e-3);
                travelled += tHit + 1e-3;
                continue;
            }
            blocked = true;
            return;
        }
        if (hm.alphaCutoff < 0.0) {// blend content inside the glass: composite
            const float a = materialAlphaAt(hm, uv);
            if (a > 0.01) {
                vec3 n = hitN;
                if (dot(n, -dir) < 0.0) n = -n;
                const vec3 alb     = hitTex(hm.albedoTexIndex, hm.uvTransform, uv, hm.albedo) * fetchVertexColor(hitId, primId, bary);
                const vec3 diffInd = sampleEnvDiffuse(n) + lights.ambient + hemiAmbient(n);
                gShadingHit = true;// a hit, not this pixel's own surface: its lamps are those of its place (hit_lamps.glsl)
                gLitPicture = true;
                over  += overT * a * shadeDiffuseDirect(hitP, n, -dir, alb,
                                                        clamp(hm.roughness, 0.04, 1.0), clamp(hm.metalness, 0.0, 1.0),
                                                        hm.emissive * hm.emissiveIntensity,
                                                        doShadows, diffInd,
                                                        hm.sheenColor, hm.sheenRoughness,
                                                        dielectricF0(hm.ior, hm.specularIntensity, hm.specularColor),
                                                        hm.iridescence, hm.iridescenceIOR, hm.iridescenceThicknessNm, seed,
                                                        /*addEmissive=*/true, /*cheapHit=*/true);
                gShadingHit = false;
                gLitPicture = false;
                overT *= (1.0 - a);
                if (overT < 0.02) {// effectively solid — nothing left to transmit
                    blocked = true;
                    return;
                }
            }
            o = o + dir * (tHit + 1e-3);
            travelled += tHit + 1e-3;
            continue;
        }
        blocked = true;// embedded opaque content
        return;
    }
    blocked = true;// layer budget exhausted — treat the last hit as the blocker
}

// Refractive glass (CLOSED transmissive mesh — sphere / bottle / goblet, NOT the
// thin-shell water handled above). Deterministic 2-interface refraction so it's
// noise-free for smooth glass:
//   Fresnel-mix( transmit , reflect )
// • reflect  = ray-traced sky + scene (mirror; the surface is near-smooth),
// • transmit = enter the front face → trace through to the back face → refract
//   out → continue to the SCENE BEHIND, all distortion-correct, then tint by the
//   glass colour + Beer-Lambert over the in-glass path length (ior>1.01 → tint =
//   albedo) but in 2 bounces
//   rather than full path continuation, so deep multi-bounce caustics inside
//   concave glass are approximated (fine for spheres; goblet stems lose a little).
// Tunable middleground "finish" for glass: a gentle frost FLOOR so glass is
// never razor-sharp ("too perfect"), and the sample count that CONVERGES it so
// it's a clean soft — not the milky 1-sample grain. Raise kGlassFrost for
// softer/dreamier glass, drop to 0 for a perfect lens; raise GSAMP if the soft
// shows residual grain on moving glass (costs proportionally).
const int   kGlassSamples = 1;// ONE sharp Fresnel reflect+refract sample → NO discrete-microfacet ghost
                              // copies. The frost (roughness blur) is applied afterwards by the reflection
                              // filter (deferred_refl_filter.comp), exactly like opaque reflections.


// matRough is the pixel's G-buffer roughness (factor x roughness map), not
// pm.roughness: glTF leaves roughnessFactor at 1 when a map carries it, and the
// factor alone frosted every such glass to the kGlassMaxRough cap, which the
// reflection filter then blurred (GlassHurricaneCandleHolder: a clear pane with
// frosted stripes read as one soft, milky shell).
// shadeGlass in three parts around its two traces, both of which main() makes
// at call sites it shares with other surfaces (each call site of traceRadiance
// is a whole inlined copy of it, and the copies are what the driver's compile
// time is made of): its reflection at the opaque surfaces' reflection call, and
// what is behind it at the additive and flat-alpha blends' call.
// shadeGlassReflect draws the facet and asks for the reflection ray (a
// TraceReq); shadeGlassBegin takes the reflected radiance and does everything
// up to the point where the glass knows whether it wants the trace behind it,
// and from where, in which direction and along the view or not (a second
// TraceReq); shadeGlassEnd takes what that trace returned and finishes.
// GlassCtx carries what each part needs of the one before. kGlassSamples is 1,
// and the split takes that one sample (the loop it ran in is gone).
struct GlassCtx {
    vec3  Ns;           // the facet the sample was drawn on
    vec3  R;            // the reflection ray, from reflOrig
    vec3  reflOrig;
    float missLod;
    float ior;
    vec3  reflectColor;
    vec3  F;
    vec3  transmitColor;// set here only on a total internal reflection at the front face
    float inDist;       // solid glass: the distance inside it
    vec3  overC;        // solid glass: blend content composited inside the volume
    float overT;
    float gr;
    float r0;
    bool  behindInside; // solid glass: the behind trace starts inside it (a surface met inside it, or turned back)
    bool  behindFine;   // solid glass: the behind trace starts from t 0 (behindOrig is a hair off a surface)
};
// A trace of what is behind a transmissive surface (deferred_shade.comp makes it):
// from orig along dir, the env miss at missLod, with gTraceAlongView set around it
// when `along` (the ray is the view ray, not bent). gSeenThroughHits is set for
// every such trace.
struct TraceReq {
    bool  want;
    vec3  orig;
    vec3  dir;
    float missLod;
    bool  along;
};
// Running water (MeshStandardMaterial::flow) seen from under it: a river is a sheet on top of its water, so its level
// parts, seen from below, have the water on the eye's side and the air beyond. N faces the eye. The back of a fall, which
// is steep, has the air on both sides and stays glass.
bool runningWaterFromBelow(MaterialDesc pm, vec3 N) {
    return pm.flow > 0.0 && pm.thinWalled == 0 && dot(N, fog.waterUp) < -0.35;
}
void shadeGlassReflect(vec3 P, vec3 N, vec3 V, MaterialDesc pm, float matRough, float maxLod,
                       inout uint seed, out GlassCtx gc, out TraceReq reflReq) {
    const float ior     = max(pm.ior, 1.0);
    // Explicit square — same negative-base pow() rationale as shadeWater above.
    const float f0n     = (1.0 - ior) / (1.0 + ior);
    const float r0      = f0n * f0n;
    // Microfacet roughness: the material's, floored to kGlassFrost and capped at
    // kGlassMaxRough (see the const). The slight softening is the
    // "less perfect" the user wanted AND it lets the multi-bounce surface
    // REFLECTIONS read through the refraction (a perfectly clear lens hides
    // them — "no recursive reflections"). The reflection itself is the
    // multi-bounce traceRadiance, so it's genuinely recursive (reflected
    // metal/glossy reflects on too).
    const float gr      = glassRough(matRough, ior);
    // Env MISSES (sky) read a slightly blurred mip so the HDR sun's single hot
    // texel doesn't speckle on curved glass (the env is plain equirect mips,
    // not a smooth PMREM). The old 0.30 floor smeared the whole sky into the
    // glass — with the lobe now capped near-mirror, a gentle floor keeps the
    // sky crisp and the sun reads as a real glint. Scene hits stay sharp.
    // Under RR the microfacet below is drawn per pixel and per frame, so the
    // blur is in the directions and the miss reads the floor's mip.
    const float missLod = max(kRR ? 0.0 : gr, 0.10) * maxLod;


    const int s = 0;// the one sample (kGlassSamples is 1)
    // Under DLSS Ray Reconstruction one random facet per pixel and frame (the
    // seed moves with the frame there): RR integrates the frosted lobe. Else
    // the one deterministic sample and the reflection filter's blur.
    // The facet is drawn at the material's own roughness (the ior ramp, no
    // kGlassFrost floor: that floor is for the filter and the glass marker),
    // and only for glass rougher than 0.05, the path tracer's threshold for a
    // thin sheet's scatter. Below it the mirror normal, as without RR: the
    // twin's Volvo windows (0.03) went soft at a distance and smeared under
    // RR, which reprojects what the glass shows as a reflection would be.
    const float lobeRough = matRough * clamp(ior * 2.0 - 2.0, 0.0, 1.0);
    vec3 Ns = (kRR && lobeRough > 0.05) ? ggxHalfVector(N, lobeRough, seed)
                                        : ggxHalfVectorFib(N, gr, s, kGlassSamples);
    if (dot(Ns, V) <= 0.0) Ns = N;// reject back-facing microfacets
    const float NdotV = max(dot(Ns, V), 1e-4);
    vec3        F     = glassFresnel(r0, NdotV, pm.iridescence, pm.iridescenceIOR, pm.iridescenceThicknessNm);

    // Reflection (sky + scene) — multi-bounce / recursive.
    vec3 R = reflect(-V, Ns);
    if (runningWaterFromBelow(pm, N)) {
        // Out of the water, as shadeWater's from-below branch: Schlick's cosine is the air's, and past the critical
        // angle all of it is reflected (Snell's window is what is left). What is reflected stays in the water.
        const float sinAir2 = ior * ior * (1.0 - NdotV * NdotV);
        F = vec3(sinAir2 < 1.0 ? r0 + (1.0 - r0) * pow(1.0 - sqrt(1.0 - sinAir2), 5.0) : 1.0);
        const float rUp = dot(R, fog.waterUp);
        if (rUp > -0.02) R = normalize(R - (rUp + 0.02) * fog.waterUp);
    } else if (pm.flow > 0.0 && pm.thinWalled == 0 && dot(N, fog.waterUp) > 0.35) {
        // Level water mirrors nothing from under itself (shadeWater's horizon clamp): the far side of a ripple seen low
        // sent its ray down through the stream, and what it met there lay on the crests as pale bands.
        const float rUp = dot(R, fog.waterUp);
        if (rUp < 0.02) R = normalize(R + (0.02 - rUp) * fog.waterUp);
    }
    const vec3 reflOrig = P + N * SHADOW_EPS;
    gc.Ns       = Ns;
    gc.R        = R;
    gc.reflOrig = reflOrig;
    gc.missLod  = missLod;
    gc.ior      = ior;
    gc.F        = F;
    gc.gr       = gr;
    gc.r0       = r0;
    gc.behindInside = false;
    gc.behindFine   = false;
    // Traced by main() with cheapHits false (glass shows hits SHARP:
    // deterministic shading), probeHitFill true and this surface's
    // envMapIntensity, from the seed.
    reflReq = TraceReq(true, reflOrig, R, missLod, false);
}

// reflected: what the reflection ray shadeGlassReflect asked for returned.
void shadeGlassBegin(vec3 P, vec3 N, vec3 V, MaterialDesc pm, vec3 albedo, bool doShadows, float maxLod,
                     inout uint seed, vec3 reflected, inout GlassCtx gc, out TraceReq req) {
    const vec3  Ns       = gc.Ns;
    const vec3  R        = gc.R;
    const vec3  reflOrig = gc.reflOrig;
    const float missLod  = gc.missLod;
    const float ior      = gc.ior;
    const vec3  F        = gc.F;
    const float gr       = gc.gr;
    // NOT const: the splat-volume leg below composites into it. Same value,
    // same expression — the write is behind a uniform flag that is 0 on
    // every splat-free scene.
    vec3 reflectColor = reflected;
    if (kRR) {
        gRRSpecF     = F;
        gRRSpecRough = gr;
        gRRReflHitT  = gTraceHitT;
    }
    // Splats in the mirror, the glass leg — the shadeWater block's twin, on
    // this path's own origin/direction and bounded by its own traced hit
    // distance. See that block for the argument; flags bit 12 is the same
    // single uniform gate, primary view only.
    if (flagOn(4096u)) {
        vec3 svEmis;
        const float svT = svLeg(reflOrig, R, gTraceHitT > 0.0 ? gTraceHitT : 1e30, svEmis);
        reflectColor = reflectColor * svT + svEmis;
    }

    const bool below = runningWaterFromBelow(pm, N);
    // The mirror of a river seen from below is under water: its leg takes the murk the camera's takes, and one that meets
    // nothing runs on through the water.
    if (below) reflectColor = applyMurk(reflectColor, reflOrig, reflOrig + R * (gTraceHitT > 0.0 ? min(gTraceHitT, 1.0e4) : 1.0e4));

    vec3 transmitColor = vec3(0.0);
    // The ray to what is behind the glass, set by whichever of the two
    // branches below wants one (a thin sheet always; solid glass unless it
    // reflects totally at the front face) and traced once after them: each
    // call site of traceRadiance is a whole inlined copy of it, and the
    // copies are what the driver's compile time is made of.
    bool  behindWanted = false;
    vec3  behindOrig   = vec3(0.0);
    vec3  behindDir    = vec3(0.0);
    bool  behindAlong  = false;// thin sheet: the view ray, not bent
    float inDist       = 0.0;  // solid glass: the distance inside it
    vec3  overC        = vec3(0.0);
    float overT        = 1.0;
    if (pm.thinWalled != 0) {
        // THIN-SHELL glass (glTF default, e.g. a watch crystal): a thin parallel
        // shell refracts on ENTRY then back on EXIT → NET ~zero bend (a tiny
        // parallel offset). So pass the view ray ~STRAIGHT through and read the
        // surface directly behind — undistorted, full detail. A single refract()
        // (the old code) bends by the full first-interface angle → it shifts/
        // warps the face beneath and lets rays escape to the sky = a blue
        // "washed, detail-destroyed" look over e.g. a watch dial.
        // A ROUGH sheet scatters what it lets through (thinSheetTransmit): with
        // the facet sampled under RR the view through frosted glass is frosted.
        // Traced below, by the call this branch shares with the solid one:
        // straight through when smooth, what the pane shows lit as seen
        // beside it (gSeenThroughHits) and by the lamps of its own cluster
        // cell (gTraceAlongView).
        behindWanted = true;
        behindOrig   = P - N * SHADOW_EPS;
        behindDir    = thinSheetTransmit(V, N, Ns);
        behindAlong  = true;
    } else if (below) {
        // Out of the water into the air, bent once. Outside Snell's window nothing gets out (F is 1).
        const vec3 dOut = refract(-V, Ns, ior);
        if (F.r < 1.0 && dot(dOut, dOut) > 1e-6) {
            behindWanted = true;
            behindOrig   = P - N * SHADOW_EPS;
            behindDir    = normalize(dOut);
        } else {
            transmitColor = reflectColor;
        }
    } else {
        // SOLID glass (closed mesh): full 2-interface refraction → the
        // inverted, magnified background a real glass ball shows. Beer-Lambert
        // over the ACTUAL in-glass distance → deeper tint through the centre.
        vec3 dIn = refract(-V, Ns, 1.0 / ior);
        if (dot(dIn, dIn) < 1e-6) {
            transmitColor = reflectColor;// TIR at the front face
        } else {
            dIn = normalize(dIn);
            vec3 exitP, exitN; bool exitMiss, blockedInside;
            gGlassExitHeadOn = false;
            traceGlassInterior(P, dIn, maxLod, doShadows, seed,
                               exitP, exitN, inDist, exitMiss, blockedInside, overC, overT);
            vec3 dOut;
            if (exitMiss) {
                dOut = dIn; inDist = 0.0;// open/odd geometry — straight through
                behindOrig = exitP + dOut * SHADOW_EPS;
            } else if (blockedInside || gGlassExitHeadOn) {
                // Opaque content inside the volume: stop the refraction at
                // it. Back the origin off so the behind-ray re-hits the
                // blocker and traceRadiance shades it (with its own
                // cutout/blend handling) — no exit bend through a surface
                // the ray never actually leaves.
                //
                // The same for a surface met HEAD-ON inside the glass: it
                // is not this glass's way out but the surface of something
                // inside it, a liquid in a vessel. It was bent as glass to
                // air with this glass's ior, where the ray crosses into the
                // liquid: at a slant that is a total internal reflection,
                // and a glass teapot's tea showed the reflected glass instead
                // of the tea. traceRadiance crosses it by its own rules, from
                // inside this glass (behindInside: the caller puts the glass
                // on the trace's media), so the liquid's face is met as glass
                // to liquid.
                // The trace starts a twentieth of SHADOW_EPS before the
                // surface, from t 0 (traceGlassInterior's own tMin: no surface
                // it returns is nearer to where its leg began). Backed off
                // 4 mm for a first leg from 1 mm, it began outside a 3.6 mm
                // glass wall seen head-on and entered the glass again.
                dOut       = dIn;
                behindOrig = exitP - dIn * (0.05 * SHADOW_EPS);
                gc.behindInside = true;
                gc.behindFine   = true;
            } else {
                // Out of the glass or turned back at its face, the trace
                // starts a hair off that face, from t 0, as traceRadiance's
                // own leg past a solid's surface does. Started SHADOW_EPS on,
                // with 1 mm more for its first leg, the ray out of a puddle
                // whose underside lies under 2 mm over its table began inside
                // the table and showed the table's underside from within, dark
                // wherever the probes knew that place was closed.
                gc.behindFine = true;
                const vec3 off = gGlassExitFacet * gGlassExitStep;
                vec3 nb = exitN;
                if (dot(nb, dIn) < 0.0) nb = -nb;           // orient outward
                vec3 o = refract(dIn, -nb, ior);            // glass→air
                // Bent about a smooth normal that leans off its triangle, a
                // ray near the critical angle can point back into the face it
                // left: the triangle's own normal decides, as the path
                // tracer's (dielectricScatter).
                if (dot(o, o) >= 1e-6 && dot(o, gGlassExitFacet) <= 0.0) {
                    nb = gGlassExitFacet;
                    o  = refract(dIn, -nb, ior);
                }
                if (dot(o, o) < 1e-6) {
                    // TIR → internal reflect: the ray stays inside this glass,
                    // so the trace starts in it (behindInside). Handed on as
                    // if in the air, a ray turned back inside a glass's base met
                    // the water's bottom face over it as air to water, and the
                    // base drew in rings.
                    dOut            = reflect(dIn, nb);
                    if (dot(dOut, gGlassExitFacet) >= 0.0) dOut = reflect(dIn, gGlassExitFacet);
                    behindOrig      = exitP - off;
                    gc.behindInside = true;
                } else {
                    dOut       = normalize(o);
                    behindOrig = exitP + off;
                }
            }
            // Lit where it stands, as behind a thin pane (gSeenThroughHits);
            // not along the view (the ray is bent), so no cluster-cell lamps.
            behindWanted = true;
            behindDir    = dOut;
        }
    }
    gc.reflectColor  = reflectColor;
    gc.transmitColor = transmitColor;
    gc.inDist        = inDist;
    gc.overC         = overC;
    gc.overT         = overT;
    req.want    = behindWanted;
    req.orig    = behindOrig;
    req.dir     = behindDir;
    req.missLod = missLod;
    req.along   = behindAlong;
}

// traced: main() made the trace shadeGlassBegin asked for (req.want), and
// `behind` is what it returned.
vec3 shadeGlassEnd(vec3 P, vec3 N, vec3 V, MaterialDesc pm, vec3 albedo, bool doShadows,
                   GlassCtx gc, bool traced, vec3 behind) {
    const float gr            = gc.gr;
    const float r0            = gc.r0;
    const vec3  F             = gc.F;
    const vec3  reflectColor  = gc.reflectColor;
    const float inDist        = gc.inDist;
    const vec3  overC         = gc.overC;
    const float overT         = gc.overT;
    vec3        transmitColor = gc.transmitColor;
    vec3 sum = vec3(0.0);
    if (traced) {
        vec3 tint = albedo;
        if (pm.thinWalled != 0) {
            if (pm.attenuationDistance > 0.0 && pm.thickness > 0.0)
                tint *= pow(max(pm.attenuationColor, vec3(1e-6)), vec3(pm.thickness / pm.attenuationDistance));
            transmitColor = behind * tint;
        } else {
            if (pm.attenuationDistance > 0.0)
                tint *= pow(max(pm.attenuationColor, vec3(1e-6)), vec3(inDist / pm.attenuationDistance));
            // Blend content composited inside the volume layers over the
            // (remaining) behind term; the glass tint applies to both —
            // an embedded symbol is seen through the front surface, so it
            // should physically pick up the glass colour.
            transmitColor = (overC + overT * behind) * tint;
        }
    }
    // Firefly-clamp the glass env contribution — the HDR sun reflected/
    // refracted through curved glass otherwise scatters into bright STATIC
    // speckle. 6.0 (was 2.5): with the lobe capped near-mirror the scatter
    // is coherent, and the old cap flattened every highlight — glass needs
    // its bright glints or it reads dull.
    vec3 contrib = mix(transmitColor, reflectColor, F);
    const float cl = max(max(contrib.r, contrib.g), contrib.b);
    if (cl > 6.0) contrib *= 6.0 / cl;
    sum += contrib;

    // Direct-light glint. The recombine scales the opaque base by
    // (1 − transmission), which erases its analytic specular entirely for
    // transmission=1 glass — so glass under a sun or a lamp had NO surface
    // glint at all, a big part of the "dull" look. Spec-only Cook-Torrance at
    // the glass lobe + Fresnel from the ior (no diffuse — the transmit path
    // carries that energy). Deterministic, so it's added sharp on top of the
    // (possibly denoise-blurred) reflect/refract channel, like a real
    // highlight rides on frosted glass.
    vec3 glint = vec3(0.0);
    {
        const float NdotV = max(dot(N, V), 1e-4);
        const float a2    = ggxAlpha2(gr);
        for (uint i = 0u; i < lights.dirCount; ++i) {
            vec3        L     = normalize(lights.dirLights[i].direction);
            const vec3  leg   = murkSunLeg(P, L);// submerged glass: refracted, attenuated
            const float NdotL = max(dot(N, L), 0.0);
            if (NdotL <= 0.0) continue;
            const vec3 vis = doShadows ? primarySunVis(i, P, N, P + N * SHADOW_EPS, L, false) * leg : 1.0 * leg;
            if (max(max(vis.r, vis.g), vis.b) <= 0.0) continue;
            const vec3  H = normalize(V + L);
            const float D = distGGX(max(dot(N, H), 0.0), gr);
            const float G = smithG1(NdotV, a2) * smithG1(NdotL, a2);
            const vec3  F = glassFresnel(r0, max(dot(V, H), 0.0), pm.iridescence, pm.iridescenceIOR, pm.iridescenceThicknessNm);
            // spec·NdotL = D·G·F / (4·NdotV·NdotL) · NdotL
            glint += lights.dirLights[i].color * (D * G * F / max(4.0 * NdotV, 1e-4)) * vis;
        }
        // The point and spot lamps' glints, the same lobe. Glass had the sun's
        // alone: a street lamp or a car's head lamps in a shop window or a
        // windscreen at night left no highlight at all, where the path tracer
        // (dielectricGlints) and a photo show a bright one. The lamps are this
        // pixel's cluster cell's (its own depth, as the water's glints read
        // them); a parallel projection has no cells along a ray and goes
        // without. A lamp's shadow ray is cast only for a glint worth one.
        if (pc.clusterLightCount > 0u && cam.camAux.x < 0.5) {
            const uint cellBase = clusterCellBase(ivec2(SHADE_THREAD),
                                                  max(dot(P - gPrimaryOrigin, cam.camAux.yzw), 0.0));
            const uint cCnt     = min(clusterGrid[cellBase], kClusterMaxPerCell);
            for (uint ci = 0u; ci < cCnt; ++ci) {
                const uint li = min(clusterGrid[cellBase + 1u + ci], pc.clusterLightCount - 1u);
                vec3 toL = clusterLights[li].position - P;
                const float dist = length(toL);
                if (dist < 1e-4) continue;
                toL /= dist;
                const float NdotL = dot(N, toL);
                if (NdotL <= 0.0) continue;
                float atten;
                if (clusterLights[li].type > 0.5) {
                    const float spotAtten = smoothstep(clusterLights[li].cosAngleOuter, clusterLights[li].cosAngleInner,
                                                       dot(-toL, clusterLights[li].direction));
                    if (spotAtten <= 0.0) continue;
                    atten = spotAtten / max(pow(dist, clusterLights[li].decay), 0.01);
                } else {
                    atten = 1.0 / max(distFalloff(dist, clusterLights[li].decay), 0.01);
                }
                const float range = clusterLights[li].range;
                if (range > 0.0) {
                    const float tt  = dist / range;
                    const float wnd = max(1.0 - tt * tt * tt * tt, 0.0);
                    atten *= wnd * wnd;
                }
                const vec3  H = normalize(V + toL);
                const float D = distGGX(max(dot(N, H), 0.0), gr);
                const float G = smithG1(NdotV, a2) * smithG1(NdotL, a2);
                const vec3  F = glassFresnel(r0, max(dot(V, H), 0.0), pm.iridescence, pm.iridescenceIOR, pm.iridescenceThicknessNm);
                vec3 c = clusterLights[li].color * (atten * D * G / max(4.0 * NdotV, 1e-4)) * F;
                if (max(max(c.r, c.g), c.b) < 1e-4) continue;
                if (doShadows) {
                    const float smV = kSM ? smLampVis(clusterLights[li].shadowSlot, clusterLights[li].type > 0.5, P, N,
                                                      clusterLights[li].position, vec2(SHADE_THREAD))
                                          : -1.0;
                    c *= smV >= 0.0 ? smV : shadowVis(P + N * SHADOW_EPS, toL, dist - 1e-2);
                }
                const float cl   = max(max(c.r, c.g), c.b);
                const float gMax = pc.fireflyClamp * 4.0;
                if (gMax > 0.0 && cl > gMax) c *= gMax / cl;
                glint += c;
            }
        }
    }
    return sum / float(kGlassSamples) + glint;
}
