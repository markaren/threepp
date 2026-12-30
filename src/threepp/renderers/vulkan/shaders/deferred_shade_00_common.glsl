// Everything the deferred shade's kernels share, ahead of their main(): the
// descriptor set (set 0, the same layout for every kernel), the push and
// specialization constants, the per-pixel globals and the stage includes
// _10 to _60. deferred_shade.comp and fog_march.comp each include it
// once, right after their extensions, so the functions a stage calls are
// the same text in both and evaluate the same way.

// This pass owns the per-pixel dust march (applyParticleFog), so it carries
// the r16f volume array (binding 69) the froxel pipelines do not. Must precede
// every include that can reach particle_density.glsl.
#define PD_LINEAR 1

#include "vulkan_shared.h"  // MaterialDesc
#include "instance_flags.glsl"// per-instance flag accessors + reactivity channels

const float PI         = 3.14159265358979;
const float TWO_PI     = 6.28318530717959;
// Surface offset along N (avoids self-shadow / self-reflection acne). NOT a
// const: main() rescales it per-pixel from the shading point's world-coordinate
// magnitude (see rtSelfEps rationale). A float32 ULP grows with |coord|, so the
// fixed 1mm offset is swallowed by rounding at ~1e3-1e4 units and the sun's
// tmin=0.0 shadow ray (shadowVis) self-intersects the surface → the plane
// flickers under the directional light in large outdoor scenes. The per-pixel
// rescale floors at 1e-3, so geometry within ~100 units of origin is unchanged.
float SHADOW_EPS = 1e-3;
// ...for the surface at P, `eyeDist` from the eye (what each term is for: deferred_shade_06_prologue_surface.glsl).
float surfaceEps(vec3 P, float eyeDist) {
    return max(1e-3, max(max(max(abs(P.x), abs(P.y)), abs(P.z)), eyeDist) * 1e-5);
}

// Foliage translucency (MaterialWithTranslucency) tuning. The direct term is a
// wrapped back-light plus a view-dependent forward-scatter lobe; the ambient
// term samples env irradiance at -N where no probe and no ray does (leafGlow). Everything is gated behind
// translucency>0 → zero cost/change when off.
const float kTransScatterPower  = 4.0; // forward-scatter lobe tightness
const float kTransScatterWeight = 0.5; // forward-scatter strength vs back-wrap
const float kTransAmbient       = 0.4; // back-face env fill strength

// Shadow-ratio history floor when the σ-step cut fires on a moving-caster edge.
// Low enough to track the sweeping shadow (~half the old smudge), high enough
// that no single 1-2 ray (binary) sample dominates → no salt-and-pepper dust.
const float kShadowStepFloor    = 5.0;

#include "camera_ubo.glsl"
#include "camera_ray.glsl"// camRayOrigin / camRayDir — perspective AND ortho

// This pixel's primary ray, set once at the top of main() and read by the
// included _NN stages below (they shade the point this ray landed on and have
// no ndc of their own to rebuild it from). Under a perspective camera
// gPrimaryOrigin is the eye — the value those sites read out of viewInverse[3]
// before parallel projections existed.
vec3 gPrimaryOrigin = vec3(0.0);
vec3 gPrimaryDir    = vec3(0.0, 0.0, -1.0);
// Height of this pixel's NEAR-PLANE point (camNearPoint) — the camera's port,
// not its eye. Only the underwater MEDIUM test reads it: a lens parked at the
// sea surface is submerged for the pixels whose port point is under it and dry
// for the rest, which is what splits the frame along the waterline instead of
// flipping the whole thing at once. Every other camera-relative term keeps
// using gPrimaryOrigin. Set beside it, so the same is true per pixel.
float gNearPointY = 0.0;
// This pixel's integer coordinate, in the same global-invocation space every
// other per-pixel term uses. A GLOBAL rather than a parameter because
// applyParticleFog needs it for its spatial dither and is reached through
// skyBackground(), which the MSAA sky-minority blend calls with no px of its
// own; threading it down would grow four signatures to hand one value to one
// hash. Set beside gPrimaryOrigin, so every reader below sees this pixel's.
ivec2 gPixelCoord = ivec2(0);
// The place in the thread grid that the stages below seed and look up by. A kernel whose threads take their pixels from a
// list (deferred_shade.comp) names its pixel instead, the same number over the whole view.
#ifndef SHADE_THREAD
#define SHADE_THREAD gl_GlobalInvocationID.xy
#endif
// The ParticleField dust transmittance of the LAST leg applyParticleFog
// marched (1 = no dust on it). The lit path reads it straight after its
// camera-leg call and stores 1 - T in demodColorImage.a (the cloud layer's,
// gCloudLegT, with it): the denoised direct,
// indirect and reflection terms are added AFTER this pass (deferred_gi_filter,
// deferred_refl_filter) and must be extinguished by the same dust, or a dense
// plume over geometry shows the surface's denoised light straight through it.
// A global for the reason gPixelCoord is one: the march is reached through
// skyBackground() and the reflection legs too, so it is read at the one call
// site that wants it, not threaded out of every caller.
float gPdLegT = 1.0;
// Where on that leg the dust sits: the distance along the ray to the march's
// sigma-weighted centroid (1e30 = no dust on it). The sun march of the air
// (fogDirPrimary) splits its leg there: the haze behind a plume is seen
// through the plume.
float gPdLegAt = 1e30;

#include "lights_ubo.glsl"

// The kRayBudget* features this pipeline compiles in (vulkan_shared.h). The
// default, every one, keeps their runtime tests: the shade's other pipelines
// (fog_march.comp) take it unspecialized.
layout(constant_id = 4) const uint kRayBudget = kRayBudgetAll;
// 1 = this dispatch feeds DLSS Ray Reconstruction (setDlssRayReconstruction):
// every channel stores this frame's raw sample (no temporal accumulation, no
// checkerboard, one GI and one shadow ray, no sun top-up) and the shade writes
// RR's guide images (deferred_shade.comp, bindings 87-90). RR denoises one
// independent sample per pixel; a history it did not make would be smeared
// twice. 0, the default, is the kernel without any of it.
layout(constant_id = 5) const uint kRayRecon = 0u;
const bool kRR = kRayRecon != 0u;

// Ray-query counters (VulkanRenderer::setCountRays, frame_timings rays_*):
// lights.rayCountAddr names this frame's kRayCountSlots uints (0 = off). Every
// rayQueryInitializeEXT below bumps the category the shade is in;
// shadowOccludes bumps kRayCountAlphaTests.
uint gRayCat = kRayCatOther;
uint rayCatSet(uint c) {
    const uint was = gRayCat;
    gRayCat = c;
    return was;
}
layout(buffer_reference, scalar) buffer RayCountBuf { uint n[]; };
// Each invocation counts into gRayCounts; main() adds them into the buffer once,
// at the end (rayCountFlush). Every ray site used to do a subgroup aggregation
// itself, a loop of subgroup ops inlined into hundreds of places: the driver's
// compile paid for each one, counting or not. Plain atomics here, so counting
// asks nothing of a device's subgroup support.
uint gRayCounts[kRayCountSlots] = uint[kRayCountSlots](0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
bool rayCounting() { return (kRayBudget & kRayBudgetCount) != 0u && lights.rayCountAddr != uvec2(0u); }
void rayCountSlot(uint cat) {
    if (rayCounting()) ++gRayCounts[cat];
}
void rayCount() { rayCountSlot(gRayCat); }
void rayCountFlush() {
    if (!rayCounting()) return;
    RayCountBuf buf = RayCountBuf(packUint2x32(lights.rayCountAddr));
    for (uint cat = 0u; cat < kRayCountSlots; ++cat) {
        if (gRayCounts[cat] != 0u) atomicAdd(buf.n[cat], gRayCounts[cat]);
    }
}

layout(set = 0, binding = 2) uniform sampler2D  envTex;        // prefiltered PMREM mip chain
layout(set = 0, binding = 3) uniform sampler2D  gbufNormalTex; // .xyz = n*0.5+0.5, .w = roughness (<0 = unlit)
layout(set = 0, binding = 4) uniform sampler2D  gbufDepthTex;  // .x = Vulkan NDC z [0,1]
layout(set = 0, binding = 5) uniform usampler2D gbufIdsTex;    // .x = instanceId+1 (0 == sky)
layout(set = 0, binding = 6) uniform sampler2D  gbufAlbedoTex; // .rgb = albedo, .a = metalness
// Not writeonly: dispatch B (shadeMode==1, per-sample edge shading) does a
// read-modify-write accumulate (imageLoad + imageStore) into pixels dispatch
// A already wrote. Dispatch A's own stores are still plain writes.
layout(set = 0, binding = 7, rgba16f) uniform image2D outImage;
// WATER_FEELERS (src/CMakeLists.txt): the first of the fast mode's two water kernels. It casts the water's rays bare
// (rayMeets) and has none of the code that shades what a ray meets, which is most of a kernel: an open sea draws in half
// the time. A pixel whose rays all miss it has whole; every other one it leaves (gWaterLeft, shadeLeave) to the second
// kernel, the water's own with its rays (kShadeKernelWaterHits).
#ifdef WATER_FEELERS
const bool kFeelers = true;
#else
const bool kFeelers = false;
#endif
bool gWaterLeft = false;
#if !defined(THREEPP_NO_RAY_QUERY) || defined(WATER_FEELERS)
layout(set = 0, binding = 8) uniform accelerationStructureEXT topAS;
// Each query counts itself (rayCount; a no-op unless count_rays is on). The
// name inside the expansion is not expanded again.
#define rayQueryInitializeEXT(q, as, flags, mask, origin, tMin, dir, tMax) \
    rayCount();                                                            \
    rayQueryInitializeEXT(q, as, flags, mask, origin, tMin, dir, tMax)
// What a ray meets, everything on it solid: the instance's custom index and how far, or -1 and tMax.
int rayMeets(uint flags, uint mask, vec3 origin, float tMin, vec3 dir, float tMax, out float t) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, topAS, flags | gl_RayFlagsOpaqueEXT, mask, origin, tMin, dir, tMax);
    while (rayQueryProceedEXT(rq)) {}
    t = tMax;
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) return -1;
    t = rayQueryGetIntersectionTEXT(rq, true);
    return rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
}
#else
int rayMeets(uint flags, uint mask, vec3 origin, float tMin, vec3 dir, float tMax, out float t) {
    t = tMax;
    return -1;
}
#endif
#ifdef THREEPP_NO_RAY_QUERY
#undef rayQueryInitializeEXT
#include "ray_query_stub.glsl"
#endif
layout(set = 0, binding = 9, scalar) readonly buffer MatBuf  { MaterialDesc mats[]; };

#include "geometry_fetch.glsl"// GeometryDesc, the vertex/index buffer references, gfetch*
layout(set = 0, binding = 10, scalar) readonly buffer GeomDescBuf { GeometryDesc geoms[]; };
// mats[] is the material TABLE, one record per material, not one per entry: an
// entry, a G-buffer id less one or a traced hit's instance custom index,
// reaches its record through its GeometryDesc, and entryMat folds in the
// entry's instance colour. `precise`: the one rounded multiply the host made
// when the colour lived in a per-entry desc, never fused into what follows.
uint matIdxOf(uint entry) { return geoms[entry].flags >> kGeomFlagMaterialShift; }
uint matIdxOf(int entry) { return geoms[entry].flags >> kGeomFlagMaterialShift; }
// An unlit surface that shows what is behind it: below opacity 1, or additive. It takes the blends' ray for that with
// the lit ones (deferred_shade.comp); every other unlit pixel is done with its own colour. Not a displaced mesh, whose
// transmission is water's.
bool unlitBlend(uint entry) { return mats[matIdxOf(entry)].transmission > 0.0 && geoms[entry].foamAddress == 0ul; }
MaterialDesc entryMat(uint entry) {
    MaterialDesc m = mats[matIdxOf(entry)];
    precise vec3 tinted = m.albedo * geoms[entry].instanceColor;
    m.albedo = tinted;
    return m;
}
MaterialDesc entryMat(int entry) { return entryMat(uint(entry)); }

// Bindless material textures (reflection hits sample these). Indexed by the
// material's per-map texIndex.
layout(set = 0, binding = 11) uniform sampler2D albedoMaps[kMaxMaterialTextures];
#include "hit_fetch.glsl"// fetchUvAt / fetchHit / hitTex at a traced hit
// Emissive triangles (area-light NEE), packed as EmTri:
// v0.xyz/area, v1.xyz/cumPower(CDF), v2.xyz/power, emission.rgb (per-frame
// emissiveTriBuffers).
struct EmTri {
    vec4 v0;       // xyz = pos, w = area
    vec4 v1;       // xyz = pos, w = cumPower (running power CDF)
    vec4 v2;       // xyz = pos, w = power (lum × area)
    vec4 emission; // xyz = emissive × intensity, w = its sides (emShownCos)
};
layout(set = 0, binding = 12, scalar) readonly buffer EmissiveTriBuf { EmTri emissiveTris[]; };
// A float view of the same buffer. Behind the header and the light records the
// host packs each triangle's v1.w again (the header's v0.z is the first
// float's index), and the CDF binary searches read that: 4 bytes from one
// triangle to the next, not 64.
layout(set = 0, binding = 12, scalar) readonly buffer EmissiveCdfBuf { float emissiveCdf[]; };
#define EM_CDF_FIRST uint(emissiveTris[pc.emissiveCount].v0.z + 0.5)
#define EM_CDF(first, i) emissiveCdf[(first) + (i)]
// The light points (emissive_lights.glsl), behind the dispatches in the pixel sort's
// buffer (shade_class.glsl's ShadeSortBuf).
layout(buffer_reference, scalar) readonly buffer LightPointBuf { uvec4 args[kShadeListCount]; uvec4 points[]; };
#define EM_POINT(i) LightPointBuf(packUint2x32(pc.sortAddr)).points[i]

// Ocean FFT fine-cascade height (sub-mesh chop). Falls back to a 1×1 dummy
// (and the tile-size push constant to 0) when no DisplacedMesh is in the
// scene, so the thin-shell water branch's `tileSize > 0` gate skips it.
layout(set = 0, binding = 13) uniform sampler2D oceanFineHeight;
// The middle cascade's slope moments, as oceanFineHeight's chain with the chop
// normals on, over cascade 1's turned domain: the waves the patch mesh drops
// with distance are taken from it (ocean_seen.glsl).
layout(set = 0, binding = 110) uniform sampler2D oceanMidMoments;
#include "ocean_cascade.glsl"// oceanC1Domain, oceanC1World
#include "ocean_seen.glsl"
// The ocean's wake field (DisplacedMesh::WakeField, WakeFieldPipeline): what
// propellers, jets and paddles left on the water, as one 2D array of
// world-anchored patches (R foam, G aeration, B turbulence m/s, A lane). A 1x1
// dummy when no ocean has one. It is read only through the patch table that an
// ocean's GeometryDesc::foamAddress names (1 = an ocean without a wake field).
layout(set = 0, binding = 78) uniform sampler2DArray oceanWakeField;
#define OCEAN_WAKE_SAMPLER oceanWakeField
// The patches' RIPPLES, the waves their producers make: one layer a patch, a
// period of the patch's own small sea (slope x, slope z, their squares' sum),
// mipped, REPEAT. The same 1x1 dummy when no ocean has any.
layout(set = 0, binding = 79) uniform sampler2DArray oceanWakeRipple;
#define OCEAN_WAKE_RIPPLE_SAMPLER oceanWakeRipple
#include "ocean_wake.glsl"
#include "ocean_foam_cover.glsl"
#include "ocean_bicubic.glsl"// the bubble water under the whitecaps (deferred_shade_50)
// The shore's depth (ocean_shore_depth.glsl), reached through the wake table's
// shoreDepth: the cascades' gains over shallow water at a water pixel's rest
// point, taken once in main() (the fine cascade's slope) and used again by
// shadeWater (the crest foam). 1 off the shallows.
#include "ocean_shore_depth.glsl"
#include "ocean_shore_wet.glsl"
// Set round the water's bed ray: what it hits lies under the water, soaked
// however high the ground there stands above the rest level.
bool gWetSubmerged = false;
vec3 gShoreGain = vec3(1.0);
// ... the cascades' factors from the bend's table alone (the rays' spread and
// the shelter: ocean_shore_depth.glsl), which say how much of the sea gets here.
vec3 gShoreAmp = vec3(1.0);
// ... and how deep the water under this pixel is (m, straight down), by the
// bed ray: the surf's foam rims the water where it runs out over the ground.
float gShoreThick = 1.0e3;
// ... and its bend (ocean_shore_depth.glsl): cascade 1's departure W - x at
// the pixel's rest point, where its crests came from; the crest foam, laid
// over the unbent cascades' rest coordinates (foam_crest.comp), is read there
// so the whitecaps ride the turned crests. 0 off the bed's reach.
vec2 gShoreBend1 = vec2(0.0);
// This pixel's read of it, taken once in main() where the ocean's fine normal
// is built and used again by shadeWater (bubbles, film). Zero off a wake.
vec4 gWake = vec4(0.0);
// ... and what is drawn from it: the foam level and the bubbles' cover, each the
// mean over the pixel (oceanWakeDrawn).
vec2 gWakeDrawn = vec2(0.0);
// The field's own scale on what its film and bubbles turn back (WakeField::albedo).
float gWakeAlbedo = 1.0;
// The foam level its aerated water carries (WakeField::lace).
float gWakeLace = 0.0;
// The share of the slope variance main() banked out of a water pixel's normal
// that lies along the line of sight (the rest lies across it), for
// shadeWater's reflection lobe and facet Fresnel: 0.5 is the same both ways.
float gWaterLobeAlong = 0.5;
// The share of that banked variance shadeWater's reflection lobe draws (THE
// LOBE'S SHARE, deferred_shade_06): 0 where the pixel shows the drawn waves
// (the reflection is their mirror), 1 where it averages them away. The glint
// and the facet Fresnel take all of it.
float gWaterLobeShare = 1.0;
// The banked short waves' slope variance under a water pixel that neither its
// normal nor its lobe draws (THE FOOTPRINT'S TWO AXES, deferred_shade_06): the
// share of the texel's own spread a pixel close to the camera "resolves" (it
// shows a definite facet of the centimetre waves, not their spread), which the
// fine cascade does not hold either. shadeWater's discrete sun glints
// (waterSunGlints) widen the light's lobe by it before counting its specular
// points. 0 without the banked short waves (DisplacedMesh::Params::
// shortWaveSpectrum).
float gWaterCapUndrawn = 0.0;
// The spread of the slopes a water pixel's normal draws on the mesh (both axes,
// oceanSlopeSeen): the waves a mirror ray that leaves it low still has to pass
// (THE NEXT WAVE, shadeWater).
float gWaterDrawnVar = 0.0;
// Crest foam (DisplacedMesh::Params::crestFoam; read only where kOceanCrestFoam
// is set, stand-ins bound otherwise). oceanCrestFoam is the foam on the water's
// REST coordinates (foam_crest.comp: .r the level, .g the cover it has), over one
// oceanFoamTileSize, REPEAT, mipped by box averages, so a footprint fetch of .g is
// the share of the water the foam under a pixel hides.
// oceanCrestFoamPattern is the photograph of sea foam it opens against (R8,
// rank equalised: the fraction of it above a level is that level; mipped,
// REPEAT).
// gCrestDisp is this pixel's horizontal displacement, interpolated from what
// water_displace.comp wrote into the ocean's UVs: worldPos.xz - gCrestDisp is
// the rest point q both textures are addressed by.
layout(set = 0, binding = 91) uniform sampler2D oceanCrestFoam;
layout(set = 0, binding = 92) uniform sampler2D oceanCrestFoamPattern;
vec2 gCrestDisp = vec2(0.0);
// Where the water itself is. The drawn crests are sharper than the waves' first order, by a displacement of up to
// three times the water's own (DisplacedMesh::Params::crestSharpness): a point of the MESH is swept to a crest and
// off it again at several times the speed of the water, and what lay on the mesh was squeezed into a line there and
// torn out of it like rubber. So what floats is laid on the parcel instead, the p of x = p + D(p) that is drawn here:
// p = q + gFoamShift, and goes back and forth as the water does. 0 where the two are one.
vec2 gFoamShift = vec2(0.0);
// The wave climate (DisplacedMesh::WaveClimate; read only where kOceanClimate
// is set, the foam dummy bound otherwise): the site's map of the cascades'
// gains with its header row (ocean_climate.glsl), read at a pixel's rest point.
layout(set = 0, binding = 93) uniform sampler2D oceanClimateMap;
#include "ocean_climate.glsl"
// 64×64 R8 void-and-cluster blue-noise tile. Used to dither the stochastic GI hemisphere directions
// so the 1-spp residual is high-frequency (à-trous-removable) instead of the
// low-frequency clumps white noise leaves behind — the AO speckle.
layout(set = 0, binding = 35) uniform sampler2D blueNoiseTex;
layout(set = 0, binding = 15) uniform sampler2D gbufUvTex;     // .rg = primary surface UV (emissive-map sample)
// Demodulated diffuse-indirect irradiance (gatherEnv AO/GI, PRE-albedo). Written
// here, spatially filtered + recombined by deferred_gi_filter.comp. vec4(0) where
// the indirect is kept inline (sky/unlit/water/glass) so the filter adds
// nothing there.
// Write-target for THIS frame's accumulated demod GI (the denoise reads it; NEXT
// frame reads it as the reproject history via binding 17).
layout(set = 0, binding = 16, rgba16f) uniform image2D indirectImage;
// GI reproject: prev accumulated GI (the OTHER frame-in-flight's indirect
// = 1-frame history), the motion vector, and the prev world NORMALS for the
// geometric disocclusion (NOT IDs — those are draw-order, see binding setup).
layout(set = 0, binding = 17) uniform sampler2D giPrevTex;      // 1-frame GI history (reprojected)
layout(set = 0, binding = 18) uniform sampler2D gbufMotionTex;  // .rg = NDC motion, .ba = prev NDC depth
#include "motion_prev_depth.glsl"// motionPrevDepth
// setFogMarchHalfRes: fog_march.comp's half-res sun march for this frame,
// (in-scatter rgb, marched leg's length); read by fogDirPrimary while flags bit 30 is set.
layout(set = 0, binding = 86) uniform sampler2D fogHalfTex;
// gi_gather.comp's rays for this frame, one 2x2 block a texel
// (written there, giHalfGather reads them).
#ifndef GI_HALF_ACCESS
#define GI_HALF_ACCESS readonly
#endif
#ifndef GI_GATHER_PASS
layout(set = 0, binding = 106, rgba16f) uniform GI_HALF_ACCESS image2D giHalfImage;// (in the fast mode what fast_light.comp says)
layout(set = 0, binding = 107, rgba8_snorm) uniform readonly image2D giHalfDirImage;
#endif
layout(set = 0, binding = 19) uniform sampler2D gbufNormalPrevTex;// prev world normals (geometric disocclusion)
// (In the fast mode, which has no denoiser, the images below hold what its own passes keep: momentsImage the share of the
// sun each pixel sees (fast_sun.glsl), directUImage this frame's rays to it, reflectImage the half-res light (fastQuarter),
// reflAux the mean of what water mirrors (waterMirrorMean) and of what metals reflect (fast_metal.glsl), 0 anywhere else.)
layout(set = 0, binding = 20, rg32f) uniform image2D momentsImage; // .r = SVGF E[L²] accumulator (r32 — the square overflows fp16 at lum≈256); .g = GI content-change trend (antilag)
layout(set = 0, binding = 21) uniform sampler2D momentsPrevTex;   // PREV E[L²] (reprojected SVGF history)
layout(set = 0, binding = 24) uniform sampler2D gbufDepthPrevTex; // PREV depth (depth-discontinuity disocclusion)
layout(set = 0, binding = 55) uniform usampler2D gbufIdsPrevTex;  // PREV ids (.x = instanceId+1) — moving-mesh trailing-edge GI disocclusion
layout(set = 0, binding = 25, rgba16f) uniform image2D reflectImage;// sharp mirror-ray reflection radiance (.rgb pre-weighted, .a=roughness); denoise blurs by roughness
layout(set = 0, binding = 26) uniform sampler2D reflectPrevTex;   // PREV reflect (other fif) — temporal AA history
// (Bindings 27-30 held the ReSTIR DI reservoir ping-pong; the emitters take plain
// RIS now, with nothing carried between frames: restirEmissiveDI.)
// Reflection denoiser AUX (ReBLUR-style), ping-pong (mirrors reflect 25/26). 31 = CUR
// write, 32 = PREV read. .x = history length (accumulated frames, →fast convergence +
// noise proxy), .y = E[L²] of the reflection luma (→ temporal variance), .z = reflection
// hit distance (→ distance-correct blur width). The reflection denoise (channel 1) reads
// CUR to drive a variance/history/hit-distance blur: wide where noisy/unconverged/moving,
// narrow where converged (preserves the lobe detail).
layout(set = 0, binding = 31, rgba16f) uniform image2D reflAuxImage;// (read by the fast mode's metals alone)
layout(set = 0, binding = 32) uniform sampler2D reflAuxPrevTex;
// Scene fog (homogeneous medium) — the SAME per-frame GpuFogUbo LidarScanner
// binds, so scene.fog drives both consumers from one source of truth.
// waterSurfaceY caps the medium (underwater fog stops at the surface).
layout(set = 0, binding = 33, scalar) uniform FogUbo {
    vec3  sigmaT;        // per-channel extinction (1/world unit)
    float enabled;       // 1.0 = fog active
    vec3  color;         // inscatter tint = single-scattering albedo
    float anisotropy;    // HG g (drives the volumetric beam phase when fog is on)
    float waterSurfaceY; // world-Y of the water surface — the MURK clip; 1e30 = unbounded
    vec3  worldUp;       // world up axis (= camera.up) for sky aerial perspective
    // Air-medium profile — declared for offset alignment with GpuFogUbo; the
    // shade pass reads the SAME values from the CloudUbo (clouds.hf*), which the
    // froxel passes also bind. Present here so the murk fields below sit at their
    // real buffer offsets.
    float hfDensity;
    float hfBaseY;
    float hfFalloff;
    // Underwater murk (setUnderwaterMurk) — a separate homogeneous medium clipped
    // to BELOW waterSurfaceY (applyMurk). 0 density = off.
    float murkDensity;   // the clearest channel of murkSigma: every gate and optical-depth budget reads this
    vec3  murkColor;
    vec3  murkSigma;     // σ_t per channel; all three equal murkDensity for the scalar murk
    float murkAmbientK;  // setUnderwaterAmbientFalloff; 0 = the ambient terms ignore depth
    // The noise-displaced fog top (HeightFogSettings::topNoise); see
    // heightFogDisplacedBaseY in height_fog.glsl.
    float hfTopNoise;    // peak displacement of the base height (m); 0 = off
    float hfTopInvScale; // 1 / feature size (1/m)
    vec3  hfTopOffset;   // wind drift and evolution, in noise-space units
    vec3  waterUp;       // the water's up in the world (the ocean mesh's +Y)
    vec3  waterX;        // ... and its x (the ocean mesh's +X)
    float hfAir;         // (declared for the offsets; read from clouds.hfAir)
    uvec2 shoreAddr;     // the ocean's shore depth (lo, hi), 0 = none: the ground
    float shoreRestY;    // the sea wets (ocean_shore_wet.glsl), and its rest level
    float waterMidTile;  // the ocean's middle cascade's tile (m), 0 = oceanMidMoments is the dummy
    uvec2 waterLodAddr;  // its patch mesh's table (ocean_seen.glsl), 0 = none yet
} fog;

// ── World-space irradiance probe grid (multi-bounce GI, on by default) ──────
// SH-L1 probes updated by probe_update.comp (ProbeGI pass). gatherEnv's GI
// rays tap this at their HIT points, adding the hit's INDIRECT irradiance —
// the bounce 2..∞ + through-the-opening sky term the 1-bounce giRadiance
// deliberately omits (enclosed interiors otherwise stay near-black). The
// grid UBO's `enabled` gates all sampling; buffers are dummies when off.
// See probe_common.glsl for the storage layout + energy accounting.
layout(set = 0, binding = 36, scalar) readonly buffer ProbeShBuf { vec4 probeSh[]; };
#define PROBE_GRID_UBO_BINDING 37
#include "probe_grid_ubo.glsl"// probeGrid: the scene-fit grid or the camera-centred cascades
// Octahedral depth store (Chebyshev visibility — see probe_common.glsl).
layout(set = 0, binding = 54, scalar) readonly buffer ProbeDepthBuf { uint probeDepth[]; };
// The same store as a texture (probe_common.glsl, "Probe depth atlas").
#define PROBE_DEPTH_ATLAS
layout(set = 0, binding = 100) uniform sampler2D probeDepthAtlas;

// ── Specialization constants (DeferredShade picks the pipeline per dispatch) ──
// kSpecMask names the pc.flags bits that are compile-time in this pipeline and
// kSpecFlags carries their values; effFlags() reads every other bit from
// pc.flags, so each permutation computes exactly what the runtime kernel does.
// The G-buffer MSAA sample count (bits 5-6) is always in the mask: it is
// renderer configuration, not per-frame state, so DeferredShade builds one
// pipeline per sample count in use. That is for registers. This kernel sits on
// a register-allocation cliff, landing at 128 or 168 depending on what is live
// at its peak, and the runtime sample-count code alone puts the 1x kernel on
// the far side; after an edit to what the kernel holds live, check the default
// permutation's register count with THREEPP_VULKAN_PIPELINE_STATS=1. The rest
// are diagnostics (DeferredShade's THREEPP_VK_SHADE_* knobs): more mask bits
// make more scene toggles compile-time, so the driver can drop the code they
// turn off, and kProbeGi does the same for the probe GI gate (0 runtime, the
// UBO; 1 forced off; 2 forced on).
layout(constant_id = 0) const uint kSpecFlags = 0u;
layout(constant_id = 1) const uint kSpecMask  = 0u;
layout(constant_id = 2) const uint kProbeGi   = 0u;
// 1 = this view's shadow maps are live (ShadowMode::ShadowMaps): the sun and
// every slotted lamp take their PRIMARY visibility from the maps
// (shadow_maps.glsl), and a point no map covers traces as before (a miss
// in the no-ray-query variant). Compile-time so a ray-traced frame runs the
// kernel it always ran.
layout(constant_id = 3) const uint kShadowMaps = 0u;
// 1 = an ocean's chop normals are on this frame (DisplacedMesh::Params::
// chopNormals) and binding 13 holds its slope-moment chain: their per-pixel
// branch, and the water's discrete sun glints that ride with them
// (shadeWater's waterSunGlints), are compiled in. 0, every scene without
// them, drops both, so that kernel is the one that ran before they existed.
layout(constant_id = 7) const uint kOceanChop = 0u;
// 1 = an ocean's crest foam is on this frame (DisplacedMesh::Params::
// crestFoam): bindings 91 and 92 are live, the ocean's UVs carry its drawn
// displacement, and the foam block that reads them is compiled in. 0 drops it.
layout(constant_id = 8) const uint kOceanCrestFoam = 0u;
// 1 = an ocean's wave reflections are on this frame (DisplacedMesh::Params::
// waveReflections): the water's own mirror ray shades water it meets instead
// of passing through it. 0 keeps the pass-through.
layout(constant_id = 9) const uint kOceanWaveReflect = 0u;
// The wave climate this frame (DisplacedMesh::WaveClimate): bit 0 the fine
// cascade's per-pixel slope is scaled by the map's .z (with the chop
// normals), bit 1 the crest foam is read at the map's level (its texture
// keeps the foam of the sea at 1, 2/3 and 1/3 in .r, .b, .a). 0 = no map.
layout(constant_id = 12) const uint kOceanClimate = 0u;
// 1 = no rect area light and no emissive triangle in the frame (the host's
// counts): the loops and tests that would find none are compiled out, which
// is about a sixth of the shade's compile (DeferredShade::shadePipeline).
layout(constant_id = 10) const uint kSceneBare = 0u;
// 1 = gi_gather.comp has gathered the diffuse GI at half resolution this frame
// (without Ray Reconstruction only): the shade gives each pixel its neighbours' rays
// (giHalfGather) and gathers nothing itself, so the gather is not compiled in.
layout(constant_id = 13) const uint kGiHalf = 0u;
// 1 = the emitter list has light points this frame (emissive_lights.glsl; under Ray
// Reconstruction only): the code that reads them is compiled in. 0 drops it: a scene of
// lamps without points paid 0.1 ms of 9 for it. 2 = and the list has more lamps than the
// light table holds: the code for fewer is dropped (emLightCount).
layout(constant_id = 14) const uint kLightPoints = 0u;
// 1 = a frame of the fast mode (VulkanRenderer::setFastMode): with kShadowMaps, and without the denoiser and ReSTIR DI,
// so that nothing here may be one random sample. A reflection is traced where the surface is a mirror (mirrorShare,
// shade_class.glsl); the rest of it is the sky and the light round the surface. The modules built for the fast mode
// (SHADE_FAST, with THREEPP_NO_RAY_QUERY: src/CMakeLists.txt) shade nothing a ray meets; the others draw its mirrors, its
// special surfaces and what water shows of the scene (WATER_FEELERS).
#ifdef SHADE_FAST
const uint kFastMode = 1u;
#else
layout(constant_id = 15) const uint kFastMode = 0u;
#endif
const bool kFast = kFastMode != 0u;
const bool kSM = kShadowMaps != 0u;
// The pixel class this module is for (kShadeClass*, vulkan_shared.h), a define of its build (src/CMakeLists.txt): 0, the
// default, shades any pixel. What the class has no use for is gone before the driver sees the module.
#ifndef SHADE_CLASS
#define SHADE_CLASS kShadeClassAll
#endif
const uint kShadeClass = SHADE_CLASS;
const bool kShadesSky   = kShadeClass == kShadeClassAll || kShadeClass == kShadeClassSky;
const bool kShadesWater = kShadeClass == kShadeClassAll || kShadeClass == kShadeClassWater;
const bool kShadesPlain = kShadeClass == kShadeClassMatte || kShadeClass == kShadeClassGlossy;// opaque, no special material
bool probesEnabled() { return kProbeGi == 0u ? probeGrid.enabled > 0.5 : kProbeGi == 2u; }
// probe_common.glsl's own gate, made the same test here (its default is the UBO).
#define PROBE_GRID_OFF (!probesEnabled())

// (Binding 56 retired — it carried a removed hybrid-SSR input; 55 lives on
// above as gbufIdsPrevTex. Binding 57, the raster camera UBO, lives on for
// cloud_march.comp's temporal reprojection — declared there, unused by this
// shader.)

// ── MSAA per-sample edge shading (dispatch B, shadeMode==1 only) ───────────
// Raw MS raster attachments — bound only when setGbufferMsaa(2|4) is active;
// 1x1 dummy MS views otherwise (same "always bound, harmlessly unused"
// pattern as the ocean/foam dummy textures elsewhere in this shader).
// texelFetch(tex, px, sampleIdx) reads ONE live sample directly, bypassing
// the dominant-sample resolve gbuf_resolve.comp already did for dispatch A.
layout(set = 0, binding = 38) uniform sampler2DMS  gbufNormalMS;
layout(set = 0, binding = 39) uniform sampler2DMS  gbufDepthMS;
layout(set = 0, binding = 40) uniform usampler2DMS gbufIdsMS;
layout(set = 0, binding = 41) uniform sampler2DMS  gbufAlbedoMS;
layout(set = 0, binding = 42) uniform sampler2DMS  gbufUvMS;

// ── Denoised direct-shadow channel (ratio estimator, Heitz et al. 2018) ─────
// The analytic dir/point/spot direct lighting is SPLIT: the UNSHADOWED sum U is
// computed exactly (noise-free, → directUImage) while the shadowing is a 1-2 ray
// stochastic estimate of the luminance-weighted visibility ratio
//   R = Σ lum(c_i)·V_i / Σ lum(c_i)   ∈ [0,1]
// accumulated temporally here (shadowVisImage, reprojected like the GI) and
// à-trous-filtered by deferred_gi_filter, whose recombine adds U × R̃. R is
// bounded and firefly-free — ideal denoiser food — so the penumbra converges
// smooth instead of the static-dither grain the old always-inline path had,
// and point/spot lights gain radius-driven soft shadows at the same flat cost.
// .x = accumulated R, .y = E[R²] (temporal variance), .z = histLen, .w = trend
// (content-change antilag — a sweeping shadow edge must cut history, because
// the receiver's motion vectors can't see the OCCLUDER moving).
layout(set = 0, binding = 43, rgba16f) uniform image2D shadowVisImage;
layout(set = 0, binding = 44) uniform sampler2D shadowVisPrevTex;// prev fif (reproject history)
#ifndef DIRECT_U_ACCESS
#define DIRECT_U_ACCESS writeonly
#endif
layout(set = 0, binding = 45, rgba16f) DIRECT_U_ACCESS uniform image2D directUImage;
// The GI recombine's per-pixel demodulation colour: what deferred_gi_filter
// multiplies the filtered diffuse irradiance by (base diffuse under the sheen
// share, plus the sheen lobe, all times diffBaseShare). vec3(0) off the demod path.
#ifndef DEMOD_COLOR_ACCESS
#define DEMOD_COLOR_ACCESS writeonly
#endif
layout(set = 0, binding = 77, rgba16f) DEMOD_COLOR_ACCESS uniform image2D demodColorImage;

// The view's shadow maps (bindings 80-83), read only where kSM is set.
#include "shadow_maps.glsl"

// ── Clustered lights (bindings 48/49, built by cluster_build.comp) ─────────
// ALL scene point/spot lights (power-sorted, no 8-per-type cap) + per-cell
// index lists over a 16×8×24 screen-tile × exponential-view-Z grid. The
// analytic direct split below loops its own cell's lights instead of the UBO
// arrays. The UBO's 8-per-type slots (the STRONGEST 8, same sort) remain the
// source for the volumetric beams and the denoiser-off shade, and for traced
// hits (reflections, GI rays) while no lit lamp is left out of them; past
// that a hit reads its lamps from the buffer through the lamp grid, the same
// lamps listed by world cell after the screen cells (hit_lamps.glsl).
#include "cluster_lights.glsl"// ClusterLight, the grid shape, the Z ladder
layout(set = 0, binding = 48, scalar) readonly buffer ClusterGridBuf { uint clusterGrid[]; };
layout(set = 0, binding = 49, scalar) readonly buffer ClusterLightsBuf { ClusterLight clusterLights[]; };

// ── Froxel volumetric lighting (binding 53, built by froxel_inject/integrate) ─
// Front-to-back-integrated volumetric in-scatter LUT: sun shafts, spot beams
// and point-light glow for the camera→(uv, viewDist) leg, in ONE trilinear
// sample — replaces the per-pixel volumetricSpot/DirScatter marches. flags
// bit 8 says the froxel passes ran this frame (medium present); the LUT holds
// stale data otherwise. Surface extinction stays applySceneFog's analytic
// Beer-Lambert — this LUT carries in-scatter, and in .a the air's sky openness.
layout(set = 0, binding = 53) uniform sampler3D froxelLutTex;

#define FROXEL_GRID_LADDER_ONLY
#include "froxel_grid.glsl"// kFroxelZMin/Max: the LUT's slice ladder
// (froxelInscatter() lives just below the push-constant block — it gates on pc.flags.)

// ── Volumetric clouds (binding 58) ─────────────────────────────────────────
// Far-field raymarched cloud-layer parameters (VulkanRenderer::setClouds). A
// tiny always-bound UBO — clouds.enabled == 0 short-circuits cloudMarch(), so
// the layer costs nothing and is image-identical to today when disabled. See
// cloudMarch()/cloudDensity() in deferred_shade_60_fog_volumetrics.glsl.
#include "cloud_ubo.glsl"

// Half-res cloud march result (cloud_march.comp, binding 59). LINEAR sampler —
// the full-res shade composites it with ONE bilinear upsample tap. rgb =
// in-scatter, a = transmittance. Gated by clouds.enabled (off = col*1 + 0).
layout(set = 0, binding = 61) uniform sampler2D cloudColorTex;// composited by compositeClouds() below the push block
// This frame's cloud aux (binding 66): r=mean cloud depth, g=histLen,
// b=scene distance the march clipped against, a=epoch. The depth-aware
// upsample in cloudGather() needs r to reject taps whose cloud lies behind
// the compositing pixel's own surface.
layout(set = 0, binding = 66) uniform sampler2D cloudAuxTex;
// Half-res RTAO (rtao.comp, bindings 72-76). rgb = bent normal (n*0.5+0.5),
// a = ambient occlusion in [0,1] (1 = fully open). The full-res shade
// depth-aware bilateral-upsamples it (rtaoGather() below) and feeds ao/bentN
// into the ambient + specular-occlusion + bent-normal probe/env diffuse
// indirect. texelFetch (the depth reject reconstructs each tap's own surface).
layout(set = 0, binding = 74) uniform sampler2D rtaoTex;
// RTAO aux (the SAME storage descriptor the rtao pass writes — this pass only
// reads it via imageLoad). .b = NEAR-FIELD ao (distance-weighted: contact hits
// darken fully, occluders near AO_RADIUS barely) — the AO applied to the probe
// indirect, whose own Chebyshev depth already carries far-field visibility.
// .a = far-field sky visibility (enclosure).
#ifndef RTAO_AUX_ACCESS
#define RTAO_AUX_ACCESS readonly
#endif
layout(set = 0, binding = 75, rgba16f) RTAO_AUX_ACCESS uniform image2D rtaoAuxImage;
// Cloud shadow map (cloud_shadow.comp, binding 65) — top-down cloud
// transmittance over an 8 km camera-centred square. Sampled by cloudShadowSample()
// (cloud_shadow_sample.glsl) to attenuate the sun on the ground.
layout(set = 0, binding = 65) uniform sampler2D cloudShadowTex;
// The cloud layer as a panorama (cloud_sky.comp), for rays that leave the scene.
layout(set = 0, binding = 105) uniform sampler2D cloudSkyTex;

// ParticleField density volumes (bindings 67/68 + the r16f mirrors at 69,
// declared because PD_LINEAR is defined above). applyParticleFog marches the
// r16f volumes per pixel — world-anchored, hardware trilinear — which is what
// keeps dust view-independent and sharper than the froxel grid.
#include "particle_density.glsl"

// Splat reflection volumes (bindings 70/71) — the SECOND density table, baked
// once per SplatCloud by SplatPass and marched by svLeg on the traced
// reflection legs only. Never on the primary leg: SplatPass composites the real
// thing there (see the header for the double-count this avoids).
#include "splat_volume.glsl"

#include "probe_common.glsl"// probeIrradiance()
// Whether the probes stand further apart than the things between them (ProbeGI::kCoarseSpacing): what they know of a
// direction is then the open air's, and the fast mode does not ask them what a glossy surface mirrors.
bool probeCoarse() { return probeGrid.cSpacing[0].w > 0.5; }

// Shared ShadePush block (vulkan_shared.h) — field docs + the flags bit
// table live there. shadeMode == 1 is dispatch B (MSAA only): per-sample
// shading at COMPLEX (edge) pixels — see main()'s top (tap selection) and
// bottom (imageStore gating) for the shadeMode == 1 branches.
layout(push_constant) uniform Pc { ShadePush pc; };
// Every pc.flags read in the shade goes through these (see kSpecMask above).
uint effFlags() { return (pc.flags & ~kSpecMask) | (kSpecFlags & kSpecMask); }
bool flagOn(uint bits) { return (effFlags() & bits) != 0u; }
// Dispatch B (shadeMode == 1): never in a class's kernel, whose pixels have one sample.
bool edgePass() { return kShadeClass == kShadeClassAll && pc.shadeMode == 1u; }
// pc.lodTolPx, in world units at a surface `eyeDist` from the eye.
float lodTolWorld(float eyeDist) {
    return pc.lodTolPx * ((cam.camAux.x > 0.5 ? 1.0 : eyeDist) * 2.0 * cam.projInverse[1][1] / max(float(pc.height), 1.0));
}
// What the pixel's own ray against the traced surfaces (cluster_snap.glsl) can have met besides one of the pixel's own, at its
// distance: none, and one the pixel draws instead of its own, whose triangle takes the ray to know.
const float kShadeMetNone  = -1.0;
const float kShadeMetOther = 0.0;
// The share of the ambient lights that reaches a point the probes light. All of
// it with RT AO off, as main() then gives the surfaces seen directly.
float ambientShare(float open) { return flagOn(2u) ? open : 1.0; }

// The geometric normal for the probe lookups (depth_normal.glsl): the MSAA
// sample the centre came from, or the resolved G-buffer.
float dnDepth(ivec2 q, int s) { return s >= 0 ? texelFetch(gbufDepthMS, q, s).x : texelFetch(gbufDepthTex, q, 0).x; }
uint  dnId(ivec2 q, int s) { return s >= 0 ? texelFetch(gbufIdsMS, q, s).x : texelFetch(gbufIdsTex, q, 0).x; }
#include "depth_normal.glsl"

// DEPTH-AWARE 2×2 upsample of the half-res cloud layer at this full-res pixel.
// A plain bilinear tap bleeds across depth discontinuities: a full-res pixel
// on a thin foreground object (a ship's mast) blends half-res texels whose
// centres missed it and marched cloud kilometres BEHIND it — painting cloud
// onto the object and haloing its silhouette. Each tap therefore only counts
// when its cloud is actually IN FRONT of this pixel's surface (aux.r mean
// cloud depth < sceneDist); taps carrying no cloud are the identity and are
// always safe. All four rejected → identity (cloud fully behind the surface).
// Sky pixels pass sceneDist=1e30 → nothing rejected → plain bilinear.
// `meanDist` returns the coverage-weighted mean cloud DISTANCE (aux.r, ray units)
// over the accepted cloud-bearing taps — sceneDist when no tap carries cloud —
// so compositeClouds can fog the cloud in-scatter over the camera→cloud leg.
vec4 cloudGather(ivec2 px, float sceneDist, out float meanDist) {
    // Cloud march runs one thread per half-PANE pixel ((pc.width+1)/2 x ...),
    // so the valid content spans the pane's half extent at the image origin —
    // NOT the physical image extent (fullscreen the two coincide). Mapping by
    // textureSize here would stretch the lookup across the whole image under a
    // scissored pane render (see paneToPhys below).
    const ivec2 hsz = ivec2(int(pc.width + 1u) / 2, int(pc.height + 1u) / 2);
    const vec2  uv  = (vec2(px) + 0.5) / vec2(float(pc.width), float(pc.height));
    const vec2  pos = uv * vec2(hsz) - 0.5;
    const ivec2 b0  = ivec2(floor(pos));
    const vec2  f   = pos - vec2(b0);
    const vec4  wb  = vec4((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y),
                           (1.0 - f.x) * f.y,         f.x * f.y);
    vec4  acc  = vec4(0.0);
    float wSum = 0.0;
    float dAcc = 0.0;// coverage-weighted mean cloud distance over cloud-bearing taps
    float dW   = 0.0;
    for (int i = 0; i < 4; ++i) {
        const ivec2 tp = clamp(b0 + ivec2(i & 1, i >> 1), ivec2(0), hsz - 1);
        const vec4  c  = texelFetch(cloudColorTex, tp, 0);
        const bool hasCloud = (c.a < 0.999) || any(greaterThan(c.rgb, vec3(1e-5)));
        float cd = 0.0;
        if (hasCloud) {
            cd = texelFetch(cloudAuxTex, tp, 0).r;// aux.r = mean cloud depth (ray distance)
            if (cd >= sceneDist) continue;        // cloud behind THIS pixel's surface → reject
        }
        acc  += wb[i] * c;
        wSum += wb[i];
        if (hasCloud) { dAcc += wb[i] * cd; dW += wb[i]; }
    }
    meanDist = (dW > 1e-4) ? dAcc / dW : sceneDist;
    return (wSum > 1e-4) ? acc / wSum : vec4(0.0, 0.0, 0.0, 1.0);
}
// The transmittance of the cloud layer the LAST compositeClouds put in front of
// its pixel (1 = no cloud there). The lit path stores it with the dust's in
// demodColorImage.a (see gPdLegT): the denoised direct, indirect and reflection
// terms are added after this pass, behind the same cloud.
float gCloudLegT = 1.0;
// Forward decls — DEFINED later via the deferred_shade_*.glsl includes below.
// compositeClouds is declared here (before those includes) but only CALLED from
// main(), which is after them, so the definitions link in the same translation
// unit. cam/clouds/fog/lights UBOs are already declared above.
float heightFogOpticalDepth(vec3 a, vec3 b);// deferred_shade_60_fog_volumetrics.glsl
float airSkyOpenCam(vec2 fuv, vec3 ro, vec3 hit, float od);
vec3  sampleEnvLod(vec3 dir, float lod);
vec3  hazeSkyLight(vec3 rd);
vec3  sampleEnvAirLod(vec3 dir, float lod);
vec3  sampleEnvDiffuse(vec3 n);    // deferred_shade_10_lighting_utils.glsl
vec3  sampleBackground(vec3 dir);           // deferred_shade_10_lighting_utils.glsl
// Composite the upsampled half-res cloud layer (binding 61) over `col` at this
// pixel. sceneDist = this pixel's own camera→surface distance (1e30 for sky).
// A no-op when clouds are off, so the whole system is free/image-identical
// when unused. rgb = in-scatter, a = transmittance.
vec3 compositeClouds(vec3 col, ivec2 px, float sceneDist) {
    gCloudLegT = 1.0;
    if (clouds.enabled < 0.5) return col;
    float meanDist;
    const vec4 cl = cloudGather(px, sceneDist, meanDist);
    gCloudLegT = cl.a;
    // Composite the cloud exactly as before (byte-identical) when EITHER:
    //   • no air-fog medium is present (nothing to fog), OR
    //   • no cloud tap contributed here, so cloudGather returned meanDist ==
    //     sceneDist (the sentinel). On a clear-SKY pixel sceneDist is 1e30, and
    //     building camP+dir·1e30 would feed a 1e30 leg into heightFogOpticalDepth:
    //     distance()² = 1e60 overflows fp32 → Inf, and Inf·0 → NaN when the closed
    //     form's f underflows for a grazing sky ray ⇒ exp(-NaN)=NaN ⇒ the whole SKY
    //     goes BLACK (angle-dependent, clouds-gated — the observed regression). With
    //     no cloud gathered there is also no cloud radiance to fog, so this early
    //     out is the exact result, not an approximation.
    if (clouds.hfDensity <= 0.0 || meanDist >= sceneDist) return col * cl.a + cl.rgb;
    // ── Fog the cloud IN-SCATTER over the camera→cloud leg ───────────────────
    // The background `col` already carries its OWN full-path fog (applySkyFog for
    // sky pixels, applyHeteroSurfaceFog for terrain/water) and composites through
    // the cloud transmittance cl.a untouched. Only the cloud's own radiance is
    // attenuated here — by the closed-form height-fog transmittance camera→cloud
    // (the froxel LUT is NOT valid at the SKY pixels where clouds most often
    // composite, so the analytic optical depth — the SAME one applyHeteroSurfaceFog
    // integrates over the whole leg — stands in). The mist in front of the cloud
    // also ADDS its haze, but only over the cloud-COVERED fraction (1-cl.a); the
    // transparent fraction's haze already lives in `col`. This mirrors
    // applyHeteroSurfaceFog's col*T + medAlbedo*fogLight*(1-T), so cloud, distant
    // terrain and the fogged sky converge to ONE haze. fogT==1 when the medium is
    // off (short-circuited above) → byte-identical col*cl.a + cl.rgb.
    const vec2  uvp   = (vec2(px) + 0.5) / vec2(float(pc.width), float(pc.height));
    const vec2  ndcp  = vec2(uvp.x * 2.0 - 1.0, -(uvp.y * 2.0 - 1.0)) + cam.jitter.xy;
    const vec3  dirWS = camRayDir(ndcp);
    const vec3  camP  = camRayOrigin(ndcp);
    // Clamp the camera→cloud leg defensively: cloud_march caps mean cloud depth at
    // 42 km, but a finite bound here means no future far-layer depth can overflow
    // the closed form regardless (heightFogOpticalDepth also self-clamps len + od).
    const vec3  cloudP = camP + dirWS * min(meanDist, 6.0e4);
    const float fogOd = heightFogOpticalDepth(camP, cloudP);
    const float fogT  = exp(-fogOd);
    const vec3  fogLight  = (lights.ambient + hazeSkyLight(dirWS)) * airSkyOpenCam(uvp, camP, cloudP, fogOd);
    const vec3  medAlbedo = (fog.enabled > 0.5) ? fog.color : vec3(1.0);
    return col * cl.a
         + cl.rgb * fogT
         + medAlbedo * fogLight * ((1.0 - fogT) * (1.0 - cl.a));
}

// Set by shadowVis (in _10) when a committed shadow hit is a currently-MOVING
// mesh (sticky GeometryDesc._pad): the receiver is under a SWEEPING shadow, so
// the denoised shadow channel keeps its history short (statistics-free antilag —
// see the sCap composition in the shadow temporal). Reset before, and captured
// right after, the analyticDirectSplit visibility rays; later inline shadowVis
// calls (reflection hits, translucency) don't pollute the captured value.
bool gShadowMovingOccluder = false;
// True when analyticDirectSplit replaced this pixel's visEst with the 16-ray
// static-dithered sunShadowVis estimate (dwell/release top-up). The temporal
// may then drop to cap 1 (pure per-frame — the denoise-off estimator, per-
// frame stable by construction): with only 1-2 binary rays a cap-1 mean is
// salt-and-pepper, so without the top-up the dwell floor stays at 2.
bool gShadowSunTopUp = false;
// analyticDirectSplit: every light of the ratio came from a shadow map (kSM),
// so visEst is exact, not an estimate.
bool gShadowMapOnly = false;
// Set per-ray by giRadiance when the 1-bounce hit lands on a currently-MOVING
// mesh (sticky GeometryDesc._pad); gatherEnv folds the RAY-COUNT fraction into
// gGiMovFrac. Ray-count, not luminance-weighted — a dark occlusion hit (the
// car blocking a road pixel's sky = the soft AO blob around the car)
// contributes no luminance but fully stale history. The GI temporal cuts its
// cap while the fraction is significant (dwell), which also fixes the
// departure side by construction: the deposit never gets deep, so the ground
// the car just left recovers in ~3 frames instead of dragging the contact
// darkening as a trailing smear (the artifact the RT-AO/GI toggle isolates;
// the luminance-trend antilag alone is too weak here — the 1-spp gather's
// noise drowns the trend signal that works for the low-variance channels).
bool  gGiRayHitMoved = false;
float gGiMovFrac     = 0.0;
#ifdef SHADE_FAST
float gGiRayT        = 1e30;// how far giRadiance's ray went before it met anything
bool  gGiRayFar      = false;// whether gatherEnv sent it from a leaf's far side
vec4  gGiLobe        = vec4(0.0, 0.0, 0.0, -1.0);// w >= 0: the way gatherEnv sends it instead, and the level it reads the sky at
vec3  gGiDir         = vec3(0.0);// the way it went
float gGiRoom        = 1.0;// how many of the rays from here get out of what is near (probeNearHit)
vec4  gGiSky         = vec4(0.0);// xyz the sky's light that giRadiance's ray has brought, among the rest, w 1 where it got out to it
#endif

#include "pane_uv.glsl"// paneToPhys / paneHalfSize: split-screen pane lookups
#include "fast_sun.glsl"// the fast mode's sun: sunShare
#include "surface_history.glsl"// SurfHistory: this pixel's surface in last frame's images

// How much the light at a place of fine shade a says of that at one of b (fast_open.glsl): the front of a log and the gap beside it
// are one texel apart, and one is in the dark.
float openLike(float a, float b) { return exp(-16.0 * (a - b) * (a - b)); }

#include "emissive_lights.glsl"// emitter light table + coverage sample plan (the NEE loops below)
// THE FAST MODE's light that no shadow map answers, at this pixel: what rtaoGather (below) finds in the images of
// fast_light.comp, which says what the numbers are.
struct FastLight {
    vec3  glow;
    vec2  hue;
    vec3  glowSeen;// of each colour
    vec3  restSeen;// and so the other lights'
    float sunSeen;// (fast_sun_even.comp's)
    vec3  bounce;
    vec4  lobe;// w: how much of it there is
    float lobeSky;// how much is seen of the sky that the surface reflects
    float fine;// how much of bounce and lobe the pixel's very surroundings let by (fast_open.glsl), not yet in them
};
FastLight gFastLight = FastLight(vec3(0.0), vec2(0.0), vec3(1.0), vec3(1.0), 1.0, vec3(0.0), vec4(0.0), 1.0, 1.0);
// Four pictures at half resolution lie in reflectImage in the fast mode, each in a quarter of it: where texel tp of the k-th is.
// Of an odd size the quarters to the right, or below, are a texel narrower, and the last one is the one beside it.
ivec2 fastQuarter(ivec2 tp, int k) {
    const ivec2 of = ivec2(k & 1, k >> 1), full = ivec2(int(pc.width), int(pc.height)) / 2;
    return of * paneHalfSize() + mix(tp, min(tp, max(full - 1, ivec2(0))), equal(of, ivec2(1)));
}
// Whether that is a place of its own, to be written.
bool fastQuarterHas(ivec2 tp, int k) {
    return !((k & 1) != 0 && tp.x >= int(pc.width) / 2 || k > 1 && tp.y >= int(pc.height) / 2);
}
// The bounce light is that of one pixel of four, and holds for a surface that faces as it does. The bumps of a surface, and a
// blade of grass beside another, face every which way. So the light keeps where it comes from: `way`, the mean of its rays'
// directions along the surface, each times the light it brought (the first order of the light round there; the rays are drawn
// by the cosine, hence the 8/3). A normal n near by takes so many times as much of it.
float fastFacing(vec3 light, vec3 way, vec3 n) {
    return clamp(1.0 + (8.0 / 3.0) * dot(way, n) / max(dot(light, vec3(0.2126, 0.7152, 0.0722)), 1e-6), 0.25, 2.5);
}
// Whether the sun's shadows are a ray's at every pixel (fast_sun.comp): directional light 0 has no shadow map.
bool fastSunRays() { return kFast && flagOn(16384u); }
// How much is seen of directional light i.
vec3 fastSunSeen(uint i) { return i == 0u && fastSunRays() ? vec3(gFastLight.sunSeen) : gFastLight.restSeen; }
// Whether there are lights that fast_light.comp asks for besides the glowing surfaces.
bool othersAsked() { return lights.dirCount > (fastSunRays() ? 1u : 0u) || pc.clusterLightCount > 0u || lights.rectCount > 0u; }
// Set while what is shaded is the pixel's own surface, whose shadows gFastLight holds; a ray's hit asks for its own.
bool gFastLit = false;
bool fastLit() { return kFast && gFastLit; }
// How much of a surface's reflection FastLight.lobe is, the light of what stands where it reflects: of a rough one none, whose lobe
// looks all round. THE SKY IN A REFLECTION is not in it. It is looked up at every pixel, where the pixel's own normal looks
// (fastSkyLobe), and lobeSky says how much of it is seen: to a ray a sky of bright windows in dark walls is one or the other.
// (A metal's reflection, which is all it shows, comes from passes of its own: fast_metal.glsl.)
float fastGloss(float roughness) { return 1.0 - smoothstep(0.55, 0.7, roughness); }
const vec3 kGlowBright = vec3(0.25, 0.5, 0.25);// YCoCg's Y
// The colour, at a brightness of 1, of light that is `way` as a vector and has `hue` for Co and Cg, both times the vector's length.
vec3 glowColour(vec3 way, vec2 hue) {
    // (Light that only a texel far off the surface has counts for so little that its square is none, and so is its length.)
    const vec2 h = hue / max(length(way), 1e-12);
    return max(vec3(1.0 + h.x - h.y, 1.0 + h.y, 1.0 - h.x - h.y), vec3(0.0));
}
// What a surface of normal N takes of the glowing surfaces' light, over pi.
vec3 fastGlow(vec3 N) {
    const float y = max(dot(N, gFastLight.glow), 0.0);
    if (y <= 0.0) return vec3(0.0);
    return y * gFastLight.glowSeen * glowColour(gFastLight.glow, gFastLight.hue);
}

// DEPTH-AWARE 2×2 bilateral upsample of the half-res RTAO at this full-res
// pixel (mirrors cloudGather). A plain bilinear tap bleeds occlusion across
// depth discontinuities — a dark halo hugging every silhouette. Each tap is
// reconstructed to its OWN surface view-Z from the full-res depth and rejected
// when it disagrees with this pixel's surface; all four rejected (thin
// geometry between the half-res taps) → fully open (ao=1), the safe identity.
// In the fast mode it brings fast_light.comp's light from the same four (gFastLight), the bounce light as
// fast_light_even.comp has it, a surface that faces another way
// counting little: the light on the floor is not the light on the box's side above it. There is no safe light to fall back
// on, so of four rejected the nearest in depth is taken.
const float kPlaneNear = 0.002;// of the distance: this far off a surface's plane light counts half
const float kFewKnown  = 4.0;  // and what so many frames' rays have found counts half as well
void rtaoGather(ivec2 px, float centerViewZ, vec3 N,
                out float ao, out float aoNear, out float skyVis, out vec3 bentN) {
    // The pane's half extent, not textureSize (see paneHalfSize).
    const ivec2 hsz = paneHalfSize();
    const vec2  size = vec2(float(pc.width), float(pc.height));
    const vec2  uv  = (vec2(px) + 0.5) / size;
    const vec2  pos = uv * vec2(hsz) - 0.5;
    const ivec2 b0  = ivec2(floor(pos));
    const vec2  f   = pos - vec2(b0);
    const vec4  wb  = vec4((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y),
                           (1.0 - f.x) * f.y,         f.x * f.y);
    float aoAcc = 0.0, nearAcc = 0.0, skyAcc = 0.0; vec3 bnAcc = vec3(0.0); float wSum = 0.0;
    vec4  litR = vec4(0.0), litA = vec4(0.0);
    float litC = 0.0;
    vec3  litO = vec3(0.0);
    const bool others = kFast && othersAsked();
    vec3  litB = vec3(0.0);
    vec4  litL = vec4(0.0);
    float litS = 0.0, litW = 0.0;
    // The light round this pixel comes without the shade of its very surroundings, which is the pixel's own (fast_open.glsl).
    const float fine = kFast ? imageLoad(shadowVisImage, fastQuarter(px >> 1, 2))[(px.x & 1) + 2 * (px.y & 1)] : 1.0;
    // Where this pixel's surface lies, in view space, and which way it faces: the fast mode's light is that of the texels in its
    // plane first of all. A blade of grass has other light than the ground a hand behind it.
    const vec4 ownH  = kFast ? cam.projInverse * vec4(vec2(uv.x, -uv.y) * 2.0 + vec2(-1.0, 1.0) + cam.jitter.xy, texelFetch(gbufDepthTex, px, 0).x, 1.0) : vec4(1.0);
    const vec3 ownP  = ownH.xyz / ownH.w, ownN = kFast ? N * mat3(cam.viewInverse) : N;
    for (int i = 0; i < 4; ++i) {
        const ivec2 tp   = clamp(b0 + ivec2(i & 1, i >> 1), ivec2(0), hsz - 1);
        // Each half-res tap is ANCHORED to full-res texel tp*2 (rtao.comp's
        // convention) — reconstruct the tap's surface from THAT texel's own
        // depth + NDC so the reject compares the surface the AO was actually
        // traced from (a half-pixel mismatch reads grazing floors as
        // depth-inconsistent and rejects everything).
        const ivec2 tf   = min(tp * 2, ivec2(int(pc.width) - 1, int(pc.height) - 1));
        const vec2  tuv  = (vec2(tf) + 0.5) / size;
        const vec2  tndc = vec2(tuv.x * 2.0 - 1.0, -(tuv.y * 2.0 - 1.0)) + cam.jitter.xy;
        const float td   = texelFetch(gbufDepthTex, tf, 0).x;
        const vec4  tvh  = cam.projInverse * vec4(tndc, td, 1.0);
        const float tvz  = tvh.z / tvh.w;
        if (kFast) {
            const float off    = abs(tvz - centerViewZ) / (0.1 * max(abs(centerViewZ), 1e-3));
            const float facing = dot(N, texelFetch(gbufNormalTex, tf, 0).xyz * 2.0 - 1.0);
            const float beside = dot(tvh.xyz / tvh.w - ownP, ownN) / (kPlaneNear * max(abs(centerViewZ), 1e-3));
            const vec4 a = imageLoad(shadowVisImage, fastQuarter(tp, 1));
            if (a.y >= 0.0) {// (a surface)
                const vec4  way = imageLoad(indirectImage, fastQuarter(tp, 2));
                const float known = flagOn(2u) ? way.w / (way.w + kFewKnown) : 1.0;// (no AO, no rays that were counted)
                const float w = (openLike(imageLoad(shadowVisImage, fastQuarter(tp, 2)).x, fine) + 1e-3) * known * (wb[i] + 1e-3) * (off <= 1.0 ? 1.0 : 1e-4 / (off * off)) * (facing > 0.5 ? 1.0 : 1e-2) / (1.0 + beside * beside);
                litR += w * imageLoad(indirectImage, fastQuarter(tp, 3));
                litA += w * a;
                litW += w;
                const vec3 lit = imageLoad(shadowVisImage, fastQuarter(tp, 3)).xyz;
                const float turn = fastFacing(lit, way.xyz, N);// (which holds for one that faces much as it does)
                litB += w * lit * (facing > 0.5 ? turn : min(turn, 1.0));
                const vec4 r = texelFetch(rtaoTex, tp, 0), aux = imageLoad(rtaoAuxImage, tp);
                litC += w * aux.r;
#ifndef GI_GATHER_PASS// (it writes that image. Every kernel reads it here: the fast mode's smooth and special surfaces have no SHADE_FAST one)
                if (others) litO += w * imageLoad(giHalfImage, tp).rgb;
#endif
                litL += w * aux.g * vec4(r.xyz, 1.0);
                litS += w * r.a;
                aoAcc   += w * aux.a;
                nearAcc += w * aux.b;
                skyAcc  += w * aux.a;
            }
            continue;
        }
        if (abs(tvz - centerViewZ) > 0.1 * max(abs(centerViewZ), 1e-3)) continue;
        const vec4 r   = texelFetch(rtaoTex, tp, 0);
        const vec4 aux = imageLoad(rtaoAuxImage, tp);// (histLen, E[ao^2], aoNear, skyVis)
        aoAcc   += wb[i] * r.a;
        nearAcc += wb[i] * clamp(aux.b, 0.0, 1.0);
        skyAcc  += wb[i] * clamp(aux.a, 0.0, 1.0);
        bnAcc   += wb[i] * (r.xyz * 2.0 - 1.0);
        wSum    += wb[i];
    }
    if (kFast) {
        wSum  = litW;
        bnAcc = N;
    }
    if (kFast && litW > 0.0)
        gFastLight = FastLight(litR.xyz / litW, vec2(litA.x, litC) / litW, clamp(fine * litA.yzw / litW, 0.0, 1.0), others ? clamp(litO / litW, 0.0, 1.0) : vec3(1.0), 1.0,
                               litB / litW, vec4(litL.xyz / max(litL.w, 1e-8), litL.w / litW), clamp(fine * litS / litW, 0.0, 1.0),
                               fine);
    if (fastSunRays()) gFastLight.sunSeen = sunShare(imageLoad(momentsImage, px).x);
    if (wSum > (kFast ? 0.0 : 1e-4) && flagOn(2u)) {
        ao     = aoAcc / wSum;
        aoNear = nearAcc / wSum;
        skyVis = skyAcc / wSum;
        if (kFast) {
            ao     = min(fine * ao, 1.0);
            aoNear = min(fine * aoNear, 1.0);
            skyVis = min(fine * skyVis, 1.0);
        }
        bentN  = (dot(bnAcc, bnAcc) > 1e-8) ? normalize(bnAcc) : N;
    } else {
        ao = 1.0; aoNear = 1.0; skyVis = 1.0; bentN = N;
    }
}

// Jiménez et al. (GTAO 2016) multi-bounce approximation: a per-channel curve
// that lifts the AO term in bright-albedo regions (light bounces more in a
// white room) so corners don't over-darken. Returns a colour ∈ [ao..1] used in
// place of the scalar ao on the diffuse indirect.
vec3 gtaoMultiBounce(float visibility, vec3 albedo) {
    const vec3 a =  2.0404 * albedo - 0.3324;
    const vec3 b = -4.7951 * albedo + 0.6417;
    const vec3 c =  2.7552 * albedo + 0.6903;
    return max(vec3(visibility), ((visibility * a + b) * visibility + c) * visibility);
}

// Frostbite specular occlusion (Lagarde & de Rousiers 2014): derive a specular
// AO from the diffuse AO + view/roughness so glossy IBL is occluded in
// cavities without a separate bent-cone trace. Rough surfaces keep more, mirror
// surfaces almost none (they sample a tight cone).
float specularOcclusion(float NdotV, float ao, float roughness) {
    return clamp(pow(max(NdotV + ao, 0.0), exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

// FORWARD DECLARATION, and the include order is the whole reason for it. The
// sun's net of light on submerged SURFACES belongs with the shafts in _60 (the
// same refraction, the same murk), but the two direct-light loops it has to
// multiply live in _20 (analyticDirectSplit, the denoised-shadow path)
// and _30 (shadeDiffuseDirect, the inline path). A prototype here is cheaper
// than splitting the murk constants across three files to satisfy an ordering.
// Returns EXACTLY 1.0 with no murk, no ocean, or a point above the surface.
float murkSunCaustic(vec3 P, vec3 L);
// Its sibling: bends L to the in-water direction for a submerged P and returns
// the in-water leg transmittance (1.0, L untouched, everywhere else).
// Per channel: a murk with setUnderwaterMurk's per-channel extinction takes the
// red out of the sun first.
vec3 murkSunLeg(vec3 P, inout vec3 L);
// gi_bounce.glsl's directional-light leg at a GI hit: the murk leg above.
vec3 giSunLeg(vec3 P, inout vec3 L) { return murkSunLeg(P, L); }
// The same for the light that has no direction: `amb` is an environment,
// AmbientLight or HemisphereLight term arriving at a submerged P about the
// direction `dir` (a normal for a diffuse term, the mirror direction for a
// specular one). Returns it as the water column over P leaves it, plus the
// water's own light for what the column took. `amb` itself, untouched, with
// setUnderwaterAmbientFalloff at 0 (the default), no murk, or P at or above
// the surface.
vec3 murkAmbient(vec3 amb, vec3 P, vec3 dir);
// Whether there is a murk at all, and what a ray down into it saturates to.
bool murkLive();
vec3 applyMurkSky(vec3 dir);
// The murk is only the WATER BODY once it is dense enough to BE water. Below
// this the scene is using setUnderwaterMurk as a haze/absorption stand-in, and
// the one-medium branch (the `else if` in shadeWater's transmission, below)
// would then paint the whole column with a near-transparent medium's in-scatter:
// applyMurkSky is the t→∞ limit, so a σ_t of 0.0004 /m still returns
// murkColor·fogLight at full strength and the water goes milk-grey from above.
// 0.01 /m is an extinction length of 100 m — 600 m of visibility at the 6
// optical depths the branch budgets. No sea is that clear: the clearest open
// ocean (Jerlov I) runs ~0.03-0.04 /m and coastal water an order more, while
// 0.01 and below is the range a demo picks when it wants a faint tint over a
// kilometre, i.e. haze. A scene under the threshold keeps the material's own
// Beer-Lambert body from above, which is what it was tuned against; from BELOW
// nothing changes, because that branch and every other murk path are still on
// murkLive() alone.
const float kMurkIsWater = 0.01;

#include "pcg_rng.glsl"
#include "dielectric_media.glsl"// Media: the dielectrics a glass trace is inside (deferred_shade_40, _50)
#include "deferred_shade_10_lighting_utils.glsl"
#include "deferred_shade_20_restir_di.glsl"
#include "deferred_shade_30_gi_gather.glsl"
#include "deferred_shade_40_reflections.glsl"
#include "deferred_shade_50_water_glass.glsl"
#include "deferred_shade_60_fog_volumetrics.glsl"
