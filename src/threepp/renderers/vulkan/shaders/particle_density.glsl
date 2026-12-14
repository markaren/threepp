// Shared WORLD-SPACE particle density volume — the sampling half of
// plans/particle-field.md §3.3 (phase 2).
//
// A ParticleField with DensityRepr enabled is scattered ONCE per frame into an
// r32ui 3D image covering a world box (particle_density_scatter.comp). Every
// consumer of the medium then SAMPLES that image: the froxel inject/integrate
// passes through mediumExtinction() in cloud_density.glsl, and the surface path
// through the froxel LUT's transmittance channel. The volume is world-anchored
// precisely so K views share ONE scatter — per-view froxel grids are view-
// anchored and scattering N particles into K of them would cost K·N.
//
// ── WHY r32ui AND NOT r16f/r32f ──────────────────────────────────────────────
// imageAtomicAdd on a FLOAT format needs VK_EXT_shader_atomic_float, and — the
// reason that would be rejected even where it exists — float addition is not
// associative, so the value a voxel ends up with depends on the order the GPU
// happened to schedule the atomics in. That is a per-run coin flip, and the
// sensor goldens this whole subsystem exists to serve cannot hold across one.
// INTEGER adds are associative, so an r32ui fixed-point accumulator is
// bit-reproducible run to run by construction. (It also sidesteps the storage-
// image subnormal-flush trap: nothing here ever goes through uintBitsToFloat —
// the decode is float(u) * scale, which is exact for every u < 2^24 and
// correctly rounded above it.)
//
// ── THE FIXED-POINT SCALE: Q20.12 (12 fractional bits, scale 4096) ───────────
// A voxel holds sigma_t in 1/m as a uint with 12 fractional bits:
//
//   quantum      1/4096       = 2.44e-4 /m   (the thinnest dust a single tap
//                                             can express; below it the tap
//                                             rounds to zero — plan R4's
//                                             "thin dust quantises to zero")
//   saturation   2^32 / 4096  = 1.05e6 /m    (the u32 wraps above this — R4's
//                                             "dense dust saturates")
//
// That covers everything physical by a wide margin: thin haze is sigma_t ~1e-3
// /m (3 km visibility), a heavy dust cloud ~1-10 /m, and optically solid smoke
// ~100 /m — the top of the range needs 10^6 particles of sigma 1.0 landing in
// ONE voxel, which is a volume whose resolution is grossly mismatched to its
// contents rather than a scene. 16 fractional bits were rejected for exactly
// that reason (they cap at 65536 /m, which 10^6 particles DO reach); 8 were
// rejected because their 1/256 quantum kills a 0.05-weight trilinear tap of a
// 0.05 sigma particle outright.
//
// Splatting is 8-tap trilinear and sampling is 8-tap trilinear, which is what
// turns 10^5 discrete points into a continuous medium instead of confetti.
//
// ── SAMPLING: DIRECT UINT FETCH, NOT A CONVERT PASS ──────────────────────────
// §3.3 leaves the choice open between "u32 -> r16f convert pass then texture()"
// and "direct uint fetch + unfix in the shader". Direct fetch wins on
// simplicity: no second image, no second pipeline, no second barrier, and no
// question about r16f storage/format support. The cost is that an integer
// format cannot be hardware-filtered, so the trilinear below is 8 texelFetches
// by hand — ~1.2M sampling points per frame across the two froxel passes, i.e.
// ~9.4M fetches, which is microseconds of texture bandwidth on this class of
// GPU and far below the fixed froxel cost it rides inside.

#ifndef THREEPP_PARTICLE_DENSITY_GLSL
#define THREEPP_PARTICLE_DENSITY_GLSL

// Volumes bound simultaneously. One per ParticleField with DensityRepr on;
// fields past this many are ignored (the host reports which). Unused slots are
// bound to a 1x1x1 dummy so every descriptor is always valid.
#define kMaxDensityFields 8// particleDensity() and particleMedium() write out one line per volume

// KEEP IN SYNC with particle_density_scatter.comp and with
// ParticleFieldPass.hpp's kDensityFixedScale.
const float kParticleDensityScale    = 4096.0;
const float kParticleDensityInvScale = 1.0 / 4096.0;

layout(set = 0, binding = 67) uniform usampler3D particleDensityTex[kMaxDensityFields];

// The r16f mirror of each volume (particle_density_convert.comp), declared
// only where the per-pixel dust march runs (deferred_shade defines PD_LINEAR
// before its includes). The froxel pipelines do not carry binding 69, so the
// declaration must not exist there. Binding 99 is the same table's TEMPERATURE,
// kelvin, for a solved volume (ParticleField::GridSmoke, boxInvSize.w >= 1;
// smoke_write.comp writes it): its glow takes the voxel's own temperature
// where a particle field's takes the height ramp. Every other slot holds an
// r16f dummy that is never sampled.
#ifdef PD_LINEAR
layout(set = 0, binding = 69) uniform sampler3D particleDensityLinTex[kMaxDensityFields];
layout(set = 0, binding = 99) uniform sampler3D particleDensityTempTex[kMaxDensityFields];
#endif

// std140 (NOT scalar): this header is pulled into shaders that do not all
// enable GL_EXT_scalar_block_layout, and the layout below is std140-clean by
// construction — everything is a vec4/uvec4.
//
// ── Why albedoAniso is per field (F-A of plans/particle-atmosphere.md) ───────
// A single shared vec4 cannot serve a fire field and a smoke field in one
// scene — a bright warm medium and a dark grey one need different albedos.
// Per-field costs 48 B of UBO and one indexed load at a site that already
// loops per volume. `emission` is per-field for the same reason.
layout(set = 0, binding = 68) uniform ParticleDensityUbo {
    vec4  boxMin[kMaxDensityFields];     // xyz = world min corner, w = resolution
    // xyz = 1 / (2 * halfExtent). w = 0 for a particle field, 1 for a SOLVED volume (GridSmoke), 2 for a solved
    // volume on a solid floor (GridSmoke::solidFloor), whose bottom face is not feathered.
    vec4  boxInvSize[kMaxDensityFields];
    vec4  albedoAniso[kMaxDensityFields];// rgb = single-scatter albedo, a = HG g
    // x = emissive intensity (0 = pure dust, the exact no-op), y = blackbody T
    // at the box bottom (K), z = T at the box top (K), w = ramp exponent.
    vec4  emission[kMaxDensityFields];
    // x = active volume count, y = 1 when ANY bound volume is emissive (the
    // uniform branch that keeps dust-only scenes on the pre-emission path),
    // zw reserved.
    uvec4 counts;
} pd;

// The flame's colour (blackbodyRGB(T) for an authored ramp, flameRGB(T) for a
// solver's simulated heat) and the band over which a solved volume's soot stops
// glowing (kPdGlowDarkK, kPdGlowFullK) live in their own header:
// smoke_glow.comp sums the same emission into a burning grid smoke's light, and
// the two must not drift apart.
#include "blackbody.glsl"
// The fade at the box's faces, shared with smoke_glow.comp for the same reason.
#include "density_feather.glsl"

// One volume's contribution at a world point, trilinear. Returns 0 outside the
// box (NOT clamp-to-edge: a clamped read smears the boundary voxels across the
// whole world, which reads as infinite dust).
//
// The sampler is a function parameter so the array index is always a compile-
// time constant at the call sites below — no dynamic sampler indexing, hence
// no dependence on shaderSampledImageArrayDynamicIndexing.
float pdSampleVolume(usampler3D vol, vec4 boxMin, vec4 boxInvSize, vec3 p) {
    const vec3 t = (p - boxMin.xyz) * boxInvSize.xyz;
    if (any(lessThan(t, vec3(0.0))) || any(greaterThan(t, vec3(1.0)))) return 0.0;
    const float res = boxMin.w;
    if (res < 1.0) return 0.0;
    // Voxel CENTRES sit at (i + 0.5) / res, so the continuous grid coordinate
    // of p is t*res - 0.5 — the same convention particle_density_scatter.comp
    // splats with, which is what makes splat and sample each other's inverse.
    const vec3  g  = t * res - 0.5;
    const vec3  g0 = floor(g);
    const vec3  f  = g - g0;
    const ivec3 b  = ivec3(g0);
    const int   hi = int(res) - 1;
    float acc = 0.0;
    for (int k = 0; k < 8; ++k) {
        const ivec3 o = ivec3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        const ivec3 c = clamp(b + o, ivec3(0), ivec3(hi));
        const vec3  w = mix(vec3(1.0) - f, f, vec3(o));
        acc += (w.x * w.y * w.z) * float(texelFetch(vol, c, 0).x);
    }
    return acc * kParticleDensityInvScale;
}

// Total particle extinction sigma_t (1/m) at a world point — the sum over
// every bound volume, all kMaxDensityFields of them. Exactly 0.0 when no field
// has a density representation this frame, which is what keeps dust-free
// scenes image-identical.
float particleDensity(vec3 p) {
    const uint n = pd.counts.x;
    if (n == 0u) return 0.0;
    float s = 0.0;
    if (n > 0u) s += pdSampleVolume(particleDensityTex[0], pd.boxMin[0], pd.boxInvSize[0], p);
    if (n > 1u) s += pdSampleVolume(particleDensityTex[1], pd.boxMin[1], pd.boxInvSize[1], p);
    if (n > 2u) s += pdSampleVolume(particleDensityTex[2], pd.boxMin[2], pd.boxInvSize[2], p);
    if (n > 3u) s += pdSampleVolume(particleDensityTex[3], pd.boxMin[3], pd.boxInvSize[3], p);
    if (n > 4u) s += pdSampleVolume(particleDensityTex[4], pd.boxMin[4], pd.boxInvSize[4], p);
    if (n > 5u) s += pdSampleVolume(particleDensityTex[5], pd.boxMin[5], pd.boxInvSize[5], p);
    if (n > 6u) s += pdSampleVolume(particleDensityTex[6], pd.boxMin[6], pd.boxInvSize[6], p);
    if (n > 7u) s += pdSampleVolume(particleDensityTex[7], pd.boxMin[7], pd.boxInvSize[7], p);
    return s;
}

// particleDensity(), plus the medium parameters of the mixture at p — the
// SIGMA-WEIGHTED blend of the per-field albedo and HG g. This is the form the
// froxel injector needs now that those params are per field: where a fire
// volume and a smoke volume overlap, the medium a clustered light scatters off
// is neither one of them but their mixture, weighted by how much extinction
// each contributes AT THAT POINT — which is the physically right combination
// and the only one that degrades to "the single field's own values" when the
// volumes are disjoint (the usual case).
//
// It exists as a SEPARATE function rather than as extra out-parameters on
// particleDensity() because froxel_integrate.comp and the sensor paths want
// only the scalar and must not pay for the blend, and because sampling the
// volumes a second time just to fetch the params would double the froxel pass's
// texture fetches.
//
// n == 1 short-circuits to the field's values VERBATIM: the blend would
// otherwise compute a/s * s, whose float round-trip is not the identity, and a
// single dust field is every pre-emission scene in the tree.
float particleMedium(vec3 p, out vec3 albedo, out float g) {
    albedo = vec3(1.0);
    g      = 0.0;
    const uint n = pd.counts.x;
    if (n == 0u) return 0.0;
    if (n == 1u) {
        albedo = pd.albedoAniso[0].rgb;
        g      = pd.albedoAniso[0].a;
        return pdSampleVolume(particleDensityTex[0], pd.boxMin[0], pd.boxInvSize[0], p);
    }
    float s = 0.0;
    vec3  a = vec3(0.0);
    float gw = 0.0;
    // Unrolled for the same reason pdSampleVolume takes the sampler by value:
    // the descriptor index must be a compile-time constant.
    float si;
    si = pdSampleVolume(particleDensityTex[0], pd.boxMin[0], pd.boxInvSize[0], p);
    s += si; a += pd.albedoAniso[0].rgb * si; gw += pd.albedoAniso[0].a * si;
    si = pdSampleVolume(particleDensityTex[1], pd.boxMin[1], pd.boxInvSize[1], p);
    s += si; a += pd.albedoAniso[1].rgb * si; gw += pd.albedoAniso[1].a * si;
    if (n > 2u) {
        si = pdSampleVolume(particleDensityTex[2], pd.boxMin[2], pd.boxInvSize[2], p);
        s += si; a += pd.albedoAniso[2].rgb * si; gw += pd.albedoAniso[2].a * si;
    }
    if (n > 3u) {
        si = pdSampleVolume(particleDensityTex[3], pd.boxMin[3], pd.boxInvSize[3], p);
        s += si; a += pd.albedoAniso[3].rgb * si; gw += pd.albedoAniso[3].a * si;
    }
    if (n > 4u) {
        si = pdSampleVolume(particleDensityTex[4], pd.boxMin[4], pd.boxInvSize[4], p);
        s += si; a += pd.albedoAniso[4].rgb * si; gw += pd.albedoAniso[4].a * si;
    }
    if (n > 5u) {
        si = pdSampleVolume(particleDensityTex[5], pd.boxMin[5], pd.boxInvSize[5], p);
        s += si; a += pd.albedoAniso[5].rgb * si; gw += pd.albedoAniso[5].a * si;
    }
    if (n > 6u) {
        si = pdSampleVolume(particleDensityTex[6], pd.boxMin[6], pd.boxInvSize[6], p);
        s += si; a += pd.albedoAniso[6].rgb * si; gw += pd.albedoAniso[6].a * si;
    }
    if (n > 7u) {
        si = pdSampleVolume(particleDensityTex[7], pd.boxMin[7], pd.boxInvSize[7], p);
        s += si; a += pd.albedoAniso[7].rgb * si; gw += pd.albedoAniso[7].a * si;
    }
    if (s <= 0.0) return 0.0;// no volume covers p — the outs keep their defaults
    albedo = a / s;
    g      = gw / s;
    return s;
}

#ifdef PD_LINEAR
// The emitted radiance one volume contributes at a sample point — the single
// expression the fire model has, factored out so every consumer shares the
// same model: intensity * sigma * blackbodyRGB(T). `tt` is the sample's
// normalised position inside that volume's box (already in [0,1]^3 — every
// caller reaches this only after the in-box test, which is what keeps the
// ramp's pow base non-negative; a negative base is undefined in GLSL and has
// produced NaN in this tree before). `sigma` is that volume's own extinction
// there, because emission ∝ σ is the physics (soot radiates in proportion to
// how much soot there is) and is what makes a flame's silhouette be the
// particle distribution instead of a billboard card.
//
// T is where the two kinds of volume differ. A particle field's is the
// authored RAMP over the normalised height tt.y (DensityRepr::tempBottomK,
// tempTopK, tempFalloff). A SOLVED volume (ParticleField::GridSmoke,
// boxInvSize.w >= 1) has a temperature of its own, the solver's, in kelvin at
// binding 99, and takes that, faded below the Draper point (blackbody.glsl): its soot
// glows where the burn made it hot, wherever the flow carried it, and goes
// dark as it cools. Its glow is flameRGB's visible radiance, not blackbodyRGB's
// T^4, so the hottest gas carries what is seen, as in a real fire. Uniform per
// volume, so the branch costs no divergence.
//
// Callers gate on pd.emission[i].x > 0.0 themselves: the multiply would be a
// no-op but the blackbody and the pow would not.
vec3 pdEmissionAt(uint i, vec3 tt, float sigma) {
    if (pd.boxInvSize[i].w > 0.5) {
        const float T = texture(particleDensityTempTex[i], tt).r;
        return (pd.emission[i].x * sigma * smoothstep(kPdGlowDarkK, kPdGlowFullK, T)) * flameRGB(T);
    }
    const float T = mix(pd.emission[i].y, pd.emission[i].z, pow(tt.y, pd.emission[i].w));
    return (pd.emission[i].x * sigma) * blackbodyRGB(T);
}

// σ_t at p from the r16f MIRRORS (one hardware-trilinear fetch per volume where
// the integer path costs eight texelFetches), plus the σ-weighted albedo of the
// mixture — the same quantity particleMedium() returns, over the cheap
// representation, for consumers that march a whole leg rather than sampling a
// point.
//
// Only for shaders that carry binding 69, which is why it sits behind the same
// PD_LINEAR guard the declaration does: the froxel pipelines do not have it.
//
// n == 1 short-circuits for particleMedium()'s reason — the a·s/s round trip is
// not the float identity, and one field is the overwhelmingly common case.
float pdMediumLinear(vec3 p, out vec3 albedo) {
    albedo = vec3(1.0);
    const uint n = min(pd.counts.x, uint(kMaxDensityFields));
    if (n == 0u) return 0.0;
    float s = 0.0;
    vec3  a = vec3(0.0);
    for (uint i = 0u; i < n; ++i) {
        const vec3 tt = (p - pd.boxMin[i].xyz) * pd.boxInvSize[i].xyz;
        // Skip, don't clamp — CLAMP_TO_EDGE smears the boundary voxels over the
        // whole world, which reads as infinite dust.
        if (any(lessThan(tt, vec3(0.0))) || any(greaterThan(tt, vec3(1.0)))) continue;
        const float si = texture(particleDensityLinTex[i], tt).r;
        s += si;
        a += pd.albedoAniso[i].rgb * si;
    }
    if (s <= 0.0) return 0.0;
    albedo = (n == 1u) ? pd.albedoAniso[0].rgb : (a / s);
    return s;
}

// ── A BOX ON A RAY, AND THE STEP IT ASKS ─────────────────────────────────────
// A march runs from the first box a ray enters to the last it leaves, but each
// box asks its own step: its chord in ceil(chord / want) stations held to
// [minStations, cap], want being 3/4 of its voxel, at most 1 m and at least the
// floor (`caps`, `floors`: a particle field's, a solved volume's). The march
// takes the finest step of the boxes it is in, ends a station at a box's face,
// and goes straight across a gap. One step set by the whole run's length gave a
// metres-wide smoke in front of a kilometre box a station or two, and it broke
// into bright static. Boxes are clipped at tClip; one the ray misses is never
// reached.
const int kPdStationBudget = 640;// past this in all, every step is lengthened alike

struct PdBox {
    float enter, leave, step;// m
    int   stations;
};

PdBox pdBoxOnRay(uint i, vec3 ro, vec3 inv, float tClip, int minStations, ivec2 caps, vec2 floors) {
    const vec3  bsize = 1.0 / pd.boxInvSize[i].xyz;
    const vec3  ta = (pd.boxMin[i].xyz - ro) * inv;
    const vec3  tb = (pd.boxMin[i].xyz + bsize - ro) * inv;
    const vec3  lo = min(ta, tb), hi = max(ta, tb);
    const float e = max(max(lo.x, lo.y), max(lo.z, 0.0));
    const float x = min(min(hi.x, hi.y), min(hi.z, tClip));
    if (!(x > e)) return PdBox(1e30, -1.0, 1e30, 0);
    const vec3  vox    = bsize / vec3(textureSize(particleDensityLinTex[i], 0));
    const bool  solved = pd.boxInvSize[i].w > 0.5;
    const float want   = max(min(0.75 * min(min(vox.x, vox.y), vox.z), 1.0), solved ? floors.y : floors.x);
    const int   count  = clamp(int(ceil((x - e) / want)), minStations, solved ? caps.y : caps.x);
    return PdBox(e, x, (x - e) / float(count), count);
}

// ── THE MEDIUM'S TRANSMITTANCE TOWARD A LIGHT ────────────────────────────────
// Beer-Lambert through the r16f mirrors from p along L (unit, TOWARD the
// light). This is the term the scene shadow map cannot supply: density volumes
// are a participating medium, not geometry, so they are never rasterised into
// that map and shadowVis() reports "fully sunlit" through any thickness of
// soot — which lit a deep smoke column uniformly through its whole depth and
// read as white ash whatever the albedo.
//
// p may sit in the medium (the plume's self-shadow) or outside it: a patch of
// sea or ground whose sun passes through a plume on its way down. Without the
// latter a fog bank or a smoke column shaded itself and left the surface under
// it in full sun, which is the cue that says "painted on" from the air: a
// plume over water is read by the dark stripe beside it.
//
// p can be kilometres from the box, and taps spread from p would nearly all
// land in clear air. Each volume is marched over its OWN [entry, exit] stretch
// of the ray, so the taps are all in a box and a second plume elsewhere takes
// none of the first one's. 16 midpoint taps, fixed and unjittered: the
// integrand is a trilinear volume evaluated at a smoothly-varying point, so
// there is no shell to dither away, and the determinism contract wants no new
// noise sources.
float pdSurfaceLightTransmittance(vec3 p, vec3 L) {
    const uint n = min(pd.counts.x, uint(kMaxDensityFields));
    if (n == 0u) return 1.0;
    const vec3 inv = 1.0 / L;// ±inf on axis-parallel components is fine below
    const int  kTaps = 16;
    float tau = 0.0;
    for (uint i = 0u; i < n; ++i) {
        const vec3  bmin  = pd.boxMin[i].xyz;
        const vec3  bsize = 1.0 / pd.boxInvSize[i].xyz;
        const vec3  ta = (bmin - p) * inv;
        const vec3  tb = (bmin + bsize - p) * inv;
        const vec3  lo = min(ta, tb), hi = max(ta, tb);
        const float e = max(max(lo.x, lo.y), max(lo.z, 0.0));
        const float x = min(min(hi.x, hi.y), hi.z);
        if (x <= e) continue;
        // A SOLVED volume (boxInvSize.w >= 1, ParticleField::GridSmoke) has detail at its voxel size, and a sun low
        // over a wide box crosses metres of it: 16 taps would be half a metre apart and read a thin filament as a
        // wall of shadow (or miss it altogether), so its taps follow the voxel, two to a voxel, to a cap.
        int taps = kTaps;
        if (pd.boxInvSize[i].w > 0.5) {
            const float vox = min(min(bsize.x, bsize.y), bsize.z) / max(pd.boxMin[i].w, 1.0);
            taps = clamp(int(ceil((x - e) / (2.0 * vox))), kTaps, 64);
        }
        const float dl = (x - e) / float(taps);
        for (int s = 0; s < taps; ++s) {
            const vec3 q  = p + L * (e + (float(s) + 0.5) * dl);
            const vec3 tt = clamp((q - bmin) * pd.boxInvSize[i].xyz, vec3(0.0), vec3(1.0));
            // The primary march's edge feather, so the shadow is of the plume
            // the camera sees and not of the box's outermost voxels.
            tau += texture(particleDensityLinTex[i], tt).r * pdEdgeFeather(tt, pd.boxInvSize[i].w > 1.5) * dl;
        }
        if (tau > 8.0) break;// e^-8: fully occluded, the rest cannot matter
    }
    return exp(-tau);
}

// ── THE CHEAP LEG: emission + extinction only, for SECONDARY rays ────────────
// plans/particle-atmosphere.md, "water-fire reflection march".
//
// A traced reflection ray sees GEOMETRY. A flame is not geometry — it is a
// participating medium, a ParticleField density volume with F0's blackbody
// emission ramp — so a campfire beside a pond reflected in that pond showed
// only the flicker PointLight's glint on the wave facets and none of the flame
// itself. The primary leg gets the full treatment from applyParticleFog; a
// reflected leg gets this: the same medium, the same emission expression
// (pdEmissionAt, shared), the same skip-don't-clamp box test, the same
// Beer-Lambert compositing order — and nothing else.
//
// Intentionally omitted: the sun's in-scatter (one centroid shadow ray + HG
// phase + cloud shadow + medium self-shadow), the ambient/env in-scatter, and
// the per-step point-light glow. Those are applyParticleFog's full march, and
// the house rule is one medium model — a second, differently-wrong copy of
// the full march is the duplicate-BSDF pattern that rule forbids. So a smoke
// plume reflected in water dims what is behind it (transmittance) but is not
// itself lit by the sun in the mirror: it reads as a dark column rather than
// a bright one — the same trade particle_light.comp's overlay fog makes. The
// flame, being emission-dominated, loses nothing: emission is the term this
// returns.
//
// A fixed step count A BOX, midpoint phase, no temporal jitter — the phase-2
// determinism contract. 16 rather than the primary march's 24+: a reflected
// image is Fresnel-weighted (F ≈ 0.02 face-on), perturbed by the wave normals
// that already dither the sampling across neighbouring pixels, and never the
// subject of the frame. If a banding shell ever shows, F0's sanctioned answer
// is the per-PIXEL hash offset (spatial dither, no frame term), not jitter.
//
// Each box takes the steps over its OWN chord, as the primary march's do
// (pdBoxOnRay): the march takes the finest step of the boxes it is in, ends a
// step at a box's face and goes straight across a gap. 16 steps over the whole
// run from the first box to the last put them 13 m apart when a thin smoke
// stood 200 m behind a campfire, and the fire's image in the pond was gone.
// The boxes are looked up again at every step instead of kept in arrays: this
// is inlined into the deferred shade, which is near the SPIR-V id limit.
const int kPdLegSteps    = 16;
const int kPdLegStations = kMaxDensityFields * (kPdLegSteps + 4);// every box's steps, its faces and the gaps

// Returns the leg's transmittance; `emis` receives the emitted radiance
// accumulated along it, already self-occluded by the medium in front of it.
// EXACTLY 1.0 / vec3(0.0) — the caller's no-op — whenever no bound volume is
// emissive, which is what keeps every pre-existing dust scene on the path it
// had before this function existed.
float pdEmissiveLeg(vec3 ro, vec3 rd, float tMax, out vec3 emis) {
    emis = vec3(0.0);
    const uint n = min(pd.counts.x, uint(kMaxDensityFields));
    if (n == 0u || pd.counts.y == 0u) return 1.0;

    const vec3 inv = 1.0 / rd;// ±inf on axis-parallel components is fine below
    float t = 0.0, tau = 0.0;
    for (int s = 0; s < kPdLegStations; ++s) {
        // From t to the next face, at the finest step of the boxes t is in.
        const float now = t + 1e-5 * t + 1e-4;// (two faces this close are one)
        float face = 1e30, want = 1e30;
        for (uint i = 0u; i < n; ++i) {
            const vec3  bmin  = pd.boxMin[i].xyz;
            const vec3  bsize = 1.0 / pd.boxInvSize[i].xyz;
            const vec3  ta = (bmin - ro) * inv;
            const vec3  tb = (bmin + bsize - ro) * inv;
            const vec3  lo = min(ta, tb), hi = max(ta, tb);
            const float e = max(max(lo.x, lo.y), max(lo.z, 0.0));
            const float x = min(min(hi.x, hi.y), min(hi.z, tMax));
            if (!(x > e) || x <= now) continue;// missed, or behind t
            face = min(face, e > now ? e : x);
            want = min(want, e > now ? 1e30 : (x - e) / float(kPdLegSteps));
        }
        if (face >= 1e30) break;// no box left
        if (want >= 1e30) {     // between boxes
            t = face;
            continue;
        }
        const float dt = min(want, face - t);
        const vec3  x  = ro + rd * (t + 0.5 * dt);
        t += dt;
        float sig = 0.0;
        vec3  em  = vec3(0.0);
        for (uint i = 0u; i < n; ++i) {
            const vec3 tt = (x - pd.boxMin[i].xyz) * pd.boxInvSize[i].xyz;
            if (any(lessThan(tt, vec3(0.0))) || any(greaterThan(tt, vec3(1.0)))) continue;
            const float si = texture(particleDensityLinTex[i], tt).r;
            sig += si;
            if (pd.emission[i].x > 0.0) em += pdEmissionAt(i, tt, si);
        }
        if (sig <= 0.0) continue;
        // Same order as the primary march: this step's emission is attenuated
        // by the medium IN FRONT of it, not including its own slab.
        const float tr = exp(-tau);
        const float od = sig * dt;
        tau  += od;
        emis += em * (tr * (od > 1e-4 ? (1.0 - exp(-od)) / sig : dt));// as applyParticleFog's dsE
        if (tau > 8.0) break;// e^-8: nothing behind this survives
    }
    return exp(-tau);
}
#endif

#endif// THREEPP_PARTICLE_DENSITY_GLSL
