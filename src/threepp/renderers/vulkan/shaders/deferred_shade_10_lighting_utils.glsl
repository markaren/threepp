// Split from deferred_shade.comp: froxel in-scatter sample, reflection
// reproject/SVGF temporal, BRDF helpers, sheen,
// thin-film iridescence, shadow-ray helpers, per-light Cook-Torrance eval,
// RNG + value-noise/fBm, foam bicubic reconstruction, and emissive NEE
// (diffuse + specular).

// froxelInscatter: integrated volumetric in-scatter for the camera→(uv, viewDist) leg — ONE
// trilinear LUT sample replaces the per-pixel volumetric marches (see the
// binding-53 note). flags bit 8 = the froxel passes ran this frame.
float froxelLutW(float viewDist) {
    const float t = log(max(viewDist, kFroxelZMin) / kFroxelZMin)
                  / log(kFroxelZMax / kFroxelZMin);
    // Texel k holds the cumulative integral to slice k's FAR edge
    // (froxel_integrate stores AFTER folding slice k), so the unshifted
    // normalized read landed half a slice DEEP — a deterministic
    // 2048^(0.5/64) ≈ 6.1% over-integration of every volumetric leg. Shift
    // back half a texel. 64.0 = kFroxelZ — KEEP IN SYNC with froxel_grid.glsl.
    return max(clamp(t, 0.0, 1.0) * 64.0 - 0.5, 0.0) / 64.0;
}
vec3 froxelInscatter(vec2 fuv, float viewDist) {
    if (!flagOn(256u)) return vec3(0.0);
    return texture(froxelLutTex, vec3(fuv, froxelLutW(viewDist))).rgb;
}
// How much of the sky lights the air on that leg, its first kFroxelZMax metres: 1 in
// the open, 0 in a closed room (froxel_integrate's .a). 1 where the passes did not run.
// Read a slice nearer than the leg's end: the last slices' centres, and those of the
// columns beside, lie past a wall seen at a slant, in the open air behind it, and drew
// the grid on the walls of a dark shed as pale ribs.
float froxelAirOpen(vec2 fuv, float viewDist) {
    if (!flagOn(256u)) return 1.0;
    return texture(froxelLutTex, vec3(fuv, max(froxelLutW(viewDist) - 1.0 / 64.0, 0.0))).a;
}
#include "cloud_shadow_sample.glsl"// cloudShadowSample: the cloud shadow map at a world point

// ReBLUR-style TEMPORAL accumulation for the reflection (+ glass). Adaptive blend
// α = 1/historyLength → fast convergence early, then a long stable mean. Tracks the
// luminance 2nd moment E[L²] so the channel-1 denoise can form temporal variance
// (var = E[L²] − E[L]²) and size its blur by it. Writes the AUX buffer (binding 31:
// .x=history, .y=E[L²]). The accumulated RADIANCE is the return value (→ reflectImage).
//   RESET (history→1) when: off-screen reproject, surface mismatch (disocclusion), OR
//   camera MOTION — the reflection is VIEW-DEPENDENT, so a surface-motion reproject can't
//   follow the reflected content (it would ghost); on reset the spatial denoise blurs the
//   fresh 1-sample wide (history=1 ⇒ wide), and on a held-still view history climbs and
//   the blur narrows back to the converged (sharp) lobe. This is why it's pretty AND
//   stable where the fixed-α version was only one or the other.
//
// ── Last frame's channels, read through SurfHistory ─────────────────────────
// Each takes the mean of the texels that hold this surface (surface_history.glsl)
// AND a history of the channel: a sky, unlit, water or glass texel stored none,
// and its zeros are not a vote. False where nothing is left: start fresh.

// gi: the accumulated irradiance, .a its history length. mom: E[L^2] and the
// content trend.
bool histReadGi(SurfHistory h, out vec4 gi, out vec2 mom) {
    gi  = vec4(0.0);
    mom = vec2(0.0);
    const vec4 w   = histWeights(h, kHistWide);
    float      sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        if (w[i] <= 1e-5) continue;
        const ivec2 tp = histTexel(h, i);
        const vec4  t  = texelFetch(giPrevTex, tp, 0);
        if (!(t.a > 0.5) || !all(lessThan(abs(t.rgb), vec3(1e6)))) continue;// none, or garbage (NaN compares false)
        gi  += w[i] * t;
        mom += w[i] * texelFetch(momentsPrevTex, tp, 0).rg;
        sum += w[i];
    }
    if (sum <= 1e-5) return false;
    gi  /= sum;
    mom /= sum;
    return true;
}

// refl: the accumulated reflection. aux: history length, E[L^2], trend, and the
// reflected content's distance, which is a mean over the texels that know it
// (-1 where none does).
bool histReadRefl(SurfHistory h, out vec4 refl, out vec4 aux) {
    refl = vec4(0.0);
    aux  = vec4(0.0);
    const vec4 w    = histWeights(h, kHistNarrow);
    float      sum  = 0.0;
    float      sumT = 0.0;
    for (int i = 0; i < 4; ++i) {
        if (w[i] <= 1e-5) continue;
        const ivec2 tp = histTexel(h, i);
        const vec4  r  = texelFetch(reflectPrevTex, tp, 0);
        const vec4  a  = texelFetch(reflAuxPrevTex, tp, 0);
        if (!(a.x > 0.5) || !all(lessThan(abs(r.rgb), vec3(1e6)))) continue;
        refl    += w[i] * r;
        aux.xyz += w[i] * a.xyz;
        sum     += w[i];
        if (a.w >= 0.0) {
            aux.w += w[i] * a.w;
            sumT  += w[i];
        }
    }
    if (sum <= 1e-5) return false;
    refl    /= sum;
    aux.xyz /= sum;
    aux.w    = sumT > 0.0 ? aux.w / sumT : -1.0;
    return true;
}

// The direct-shadow ratio: .x the ratio, .y its square's mean, .z the history
// length, .w the trend.
//
// Geometry alone cannot tell two shadow states of one floor apart (a penumbra has
// no depth or normal edge), so each texel is also weighed by how far its ratio
// lies from the nearest one's, in that one's own deviation: the range stop of
// deferred_gi_filter.comp, but tighter. A leak here feeds back every frame, where
// the filter starts over from its source. The reference is last frame's ratio and
// not this frame's 1-2 ray estimate, which is too noisy to hold a gate.
bool histReadShadow(SurfHistory h, out vec4 prev) {
    prev = vec4(0.0);
    const int nearest = histNearest(h, kHistNarrow);
    if (nearest < 0) return false;
    const vec4  nearV = texelFetch(shadowVisPrevTex, histTexel(h, nearest), 0);
    const float phi   = 0.25 * sqrt(max(nearV.y - nearV.x * nearV.x, 0.0)) + 1e-4;
    const vec4  w     = histWeights(h, kHistNarrow);
    float       sum   = 0.0;
    for (int i = 0; i < 4; ++i) {
        if (w[i] <= 0.0) continue;
        const vec4 v = i == nearest ? nearV : texelFetch(shadowVisPrevTex, histTexel(h, i), 0);
        if (v.x < 0.0) continue;// the no-ratio marker (unlit last frame): not a vote
        // A no-ratio nearest texel gives no reference: geometry alone decides.
        const float wi = w[i] * (nearV.x < 0.0 ? 1.0 : exp(-abs(nearV.x - v.x) / phi));
        if (wi <= 1e-5) continue;
        prev += wi * v;
        sum  += wi;
    }
    if (sum <= 1e-4) return false;
    prev /= sum;
    return true;
}

// How long a history the reflection may keep under this frame's motion; below
// 1.5, none. Two callers, the accumulation below and the checkerboard skip
// decided BEFORE the reflection's trace, so "may I hold history?" cannot drift
// from "how do I blend it?".
// ROUGHNESS-AWARE motion policy: the old blanket reset (any camera motion →
// history=1) starved exactly the surfaces that need history most: a ROUGH lobe
// integrates a wide solid angle, so its reflection is nearly VIEW-INDEPENDENT
// and survives a surface reproject — like diffuse GI, which reprojects under
// motion with a short cap. Only near-MIRROR content actually shifts with the
// camera (a surface reproject can't follow it → ghost), so only that resets.
// In between, the cap blends: motion-scaled (24→6, the GI channel's pattern)
// for rough, down to 1 (reset) as roughness → mirror. Thresholds use a
// view-dependence factor (1 - smoothstep(0.05, 0.30, roughness)).
float reflHistCap(float motion, float rough, float viewDist) {
    // A moving environment (ShadePush::historyCap) caps every answer below.
    const float envCap = pc.historyCap > 0.0 ? pc.historyCap : 1e4;
    // Motion = screen-space surface motion OR camera WORLD motion. The latter
    // catches the CHASE-CAM case: a surface tracked by the camera (car sunroof,
    // followed boat) is screen-stationary — motion ≈ 0 — while every meter of
    // camera travel slides its view-dependent reflection content. Translation
    // is converted to an equivalent NDC shift via the parallax of content at
    // ~the surface's own distance (the best single-fetch proxy for reflected-
    // content distance); rotation maps through the FOV scale (~1.7 NDC/rad at
    // 60°). Pure camera rotation also moves the surface on screen, so max()
    // (not sum) keeps it from double-counting.
    const float camNdc = pc.camRot * 1.7 + 1.7 * pc.camDelta / max(viewDist, 0.25);
    const float mvLen  = max(motion, camNdc);
    // Static-view cap: 512 (was 32). The reflection ray is GGX-sampled with a
    // per-frame seed, so a held-still view keeps integrating fresh stochastic
    // samples; a 32-frame mean leaves sigma/sqrt(32) residual boil that reads
    // as "steel never settles" on high-contrast (sun/env) reflections.
    if (!(mvLen > 0.004)) return min(512.0, envCap);// within the jitter
    const float viewDepT  = 1.0 - smoothstep(0.05, 0.30, rough);// 1 = mirror-like
    const float motionCap = mix(24.0, 6.0, smoothstep(0.004, 0.03, mvLen));
    return min(mix(motionCap, 1.0, viewDepT), envCap);// near-mirror: a hard reset (view-dependent)
}
// hitT: first-bounce reflected-content distance for THIS frame's sample —
// > 0 = geometry hit at that distance, 0 = env miss (radiance already
// lobe-filtered via missLod), < 0 = unknown (glass) → the denoiser falls
// back to the conservative full-width gloss blur. EMA'd into aux .w so the
// denoiser's footprint doesn't flicker with per-frame lobe samples.
vec4 reflSVGFTemporal(vec4 cur, ivec2 px, SurfHistory hist, float viewDist, bool hold, float hitT, bool hitMoved) {
    const float curLum = dot(cur.rgb, vec3(0.2126, 0.7152, 0.0722));
    const float rough  = abs(cur.a);// .a < 0 = glass marker (frost gr) — same policy
    const float hitEnc = hitT < 0.0 ? -1.0 : min(hitT, 1e4);// rgba16f-safe
    const float histCap = reflHistCap(hist.motion, rough, viewDist);
    bool valid = histCap >= 1.5;
    // MOVING REFLECTED CONTENT — the reflected hit is a moving mesh (its content
    // slides frame-to-frame while the reflecting surface reproject tracks the
    // surface, not the content). Near-MIRROR: HARD-reset history so the moving
    // reflection is re-estimated fresh each frame (the roughness-scaled spatial
    // blur is the gloss); no accumulation = no ghost comb. ROUGH: the lobe
    // integrates a wide solid angle, so a frame's worth of content motion barely
    // changes it — the same argument the camera-motion policy above makes — and
    // a 1-sample restart every frame of a 1-spp GGX lobe is permanent grain
    // (a deforming chrome shell on a roughness-0.4 steel bed: speckled bed for
    // as long as the shell moved). Short cap instead (6, the fast-motion cap)
    // and let the content-change antilag below catch genuine jumps.
    // The STOCHASTIC band (roughness >= the shade's kReflStochastic 0.25, one
    // GGX-sampled ray) ramps from that 6 back to the ordinary cap by 0.45: a
    // flat 6 on a 1-spp lobe re-capped every frame a ray lands on a mover never
    // converges (Jewel Room copper 0.38 and chrome 0.26 boiled while the four
    // balls orbited). The deterministic band below 0.25 is untouched.
    // The cut applies to the STORED history (capStore, aux .x), i.e. to the
    // frames AFTER this one; this frame's sample blends at the ordinary weight
    // (capBlend). Cutting this frame's blend history made the weight depend on
    // what the sample hit: on a rough surface the hits on a moving emitter are
    // the bright samples, so the mean was pulled toward them (Jewel Room
    // chrome, roughness 0.26: animated minus frozen 7.6 -> 6.1 levels). A cap
    // below 1.5 is still a full reset (mirror-like).
    const float capBlend = histCap;
    float       capStore = histCap;
    if (hitMoved) {
        const float viewDepT = 1.0 - smoothstep(0.05, 0.30, rough);// 1 = mirror-like
        const float roughT   = smoothstep(0.25, 0.45, rough);// stochastic band: the lobe averages the mover
        capStore = mix(mix(min(histCap, 6.0), 1.0, viewDepT), histCap, roughT);
        if (capStore < 1.5) valid = false;
    }
    vec4 prevR = vec4(0.0), pa = vec4(0.0);
    if (valid) valid = histReadRefl(hist, prevR, pa);
    if (hold && valid) {
        // Checkerboard SKIP frame: no new sample — carry the history through
        // UNCHANGED (no histLen increment, no blend, trend carried), the GI
        // channel's giSkip pattern. Freezing histLen keeps the blend alpha tied
        // to the number of REAL samples, so the running mean stays unbiased at
        // half rate.
        imageStore(reflAuxImage, px, vec4(clamp(pa.x, 1.0, capStore), pa.y, pa.z, pa.w));
        return vec4(prevR.rgb, cur.a);
    }
    float histLen, moment, trend, hitW;
    vec3  accum;
    if (valid) {
        // CONTENT-CHANGE ANTILAG — fixes "glass/mirror reflections never update
        // under a static camera". The static-512 cap freezes the running mean:
        // CONTENT motion (an object sliding behind glass, or moving in a mirror
        // — no camera motion, no surface motion vectors, no disocclusion) was
        // blended at alpha=1/512 → an ~8-second smear that reads as frozen.
        // Distinguish content change from sampling noise by the SIGN TREND of
        // the deviation (the TAA streak lesson, adapted): jitter/GGX-lobe BOIL
        // ALTERNATES around the converged mean (EMA → 0), real content change
        // pushes the SAME direction every frame (EMA → ±1). On a sustained
        // trend, cut history multiplicatively → the channel re-blends at
        // content rate; once the content settles, the trend decays and history
        // regrows to the full static cap (settling unharmed).
        // STOCHASTIC band: normalised by the accumulated SAMPLE deviation too
        // (aux .y = E[L^2]), as the GI channel's detector is. A rough lobe's 1-spp
        // GGX sample lands on a bright strip or a dark wall at random, so without
        // it |sdev| saturated on noise, the trend sat above 0.45 and the cap was
        // pinned at 3 in a static scene (Jewel Room copper, roughness 0.38, never
        // converged). Only a stochastic lobe sample carries that per-frame noise:
        // mirror-like surfaces and glass (marker roughness <= 0.14) trace
        // deterministic directions and keep the plain detector (the refl
        // filter's stochBand ramp, 0.20..0.30).
        const float prevLum = dot(prevR.rgb, vec3(0.2126, 0.7152, 0.0722));
        const float prevSig = sqrt(max(pa.y - prevLum * prevLum, 0.0));
        const float sdev = clamp((curLum - prevLum) / (0.05 + 0.25 * max(curLum, prevLum) + 2.0 * prevSig * smoothstep(0.20, 0.30, rough)), -1.0, 1.0);
        trend = mix(pa.z, sdev, 0.34);// ~3-frame EMA, carried in aux .z
        // Smooth trend→cap mapping (a hard threshold + multiplicative cut made a
        // relaxation oscillator out of pixels hovering at the boundary: slash →
        // pop → regrow → slash). Alternating boil EMAs to ~±0.2, DC-biased edge
        // boil reaches ~0.6 (mild cap, settling barely touched); real content
        // change pegs |trend| ≈ 1 → cap ~3 → re-blends at content rate.
        const float trendCap = mix(capBlend, 3.0, smoothstep(0.45, 0.9, abs(trend)));
        // REFLECTED-CONTENT DRIFT CAP (near-mirror). The history is reprojected by
        // the SURFACE's motion, but a mirror's content sits at the virtual image,
        // viewDist + hit behind the eye, and a translation slides it by less: the
        // difference, 1.7 * camDelta * (1 / viewDist - 1 / (viewDist + hit)) NDC a
        // frame, lands in the history every frame the reproject is accepted. The
        // camera-motion reset in reflHistCap keys on the SURFACE's parallax
        // (camNdc > 0.004), so a camera creeping past a far mirror sat under it
        // and kept the 512-frame static cap: a pond tracked at 1 m/s from ten
        // metres (0.003 NDC a frame) smeared the stand's reflection into streaks
        // along the track (the pine forest's tjern, 2026-10-26; the anti-ghost
        // clamp below used to crush the bright half of them). Cap the history so
        // the accumulated drift stays within a pixel: at that pond the cap is 1
        // (one sharp deterministic ray a frame, as a fast camera gets), at 0.1 m/s
        // nine frames, and a still camera (camDelta 0) keeps the full cap. Pure
        // rotation moves surface and content alike and adds nothing. An env miss
        // (hit 0) and an unknown hit (glass, < 0) are content at infinity: the
        // full surface parallax. The glossy band tolerates more (its lobe blurs
        // the content over rough * 16 px anyway) and the stochastic band keeps
        // its accumulation: 16 px of drift at roughness 0.30 and above.
        const float hitPrev  = pa.w > 0.0 ? pa.w : 1e9;
        const float vd       = max(viewDist, 0.25);
        const float drift    = 1.7 * pc.camDelta * abs(1.0 / vd - 1.0 / (vd + hitPrev));
        const float tolPx    = mix(1.0, 16.0, smoothstep(0.05, 0.30, rough));
        const float driftCap = tolPx * (2.0 / float(pc.height)) / max(drift, 1e-7);
        histLen = max(min(pa.x + 1.0, min(trendCap, driftCap)), 1.0);
        const float a = 1.0 / histLen;
        accum   = mix(prevR.rgb, cur.rgb, a);
        // ANTI-GHOST temporal clamp (near-mirror only). A car sweeping the reflection
        // of a WORLD-STATIC road leaves stale bright history the reproject can't clear:
        // the departed pixel has ~zero screen motion, so it keeps the 512-frame static
        // cap, and the current ray no longer hits the moving car (hitMoved can't reset
        // it). Its moderate brightness (~2× road) stays under the trend antilag's
        // magnitude threshold, so it lingers seconds as a comb trail (the "render the
        // car from above" ghost). Clamp the accumulated luminance toward THIS frame's
        // reflection: on a near-mirror surface the deterministic ray is STABLE
        // frame-to-frame, so a trailing pixel that now reflects sky pulls its stale
        // bright history down to the current (dark) sample in ~1 frame, while a pixel
        // genuinely reflecting the car keeps its (bright) current sample as the ceiling
        // and a settled surface has accum≈cur so the clamp never binds. Restricted to
        // low roughness because a wide GGX lobe's 1-spp sample is too noisy to clamp
        // against (a dark-miss frame would wrongly dim a converged reflection) — and
        // rough asphalt reflects nothing, so the trail is a glossy-surface artifact
        // to begin with.
        // ...and only on a SUSTAINED drop. A thin emitter far away (a neon
        // tube mirrored in a chrome sphere at twenty metres, one pixel wide)
        // is hit by the jittered mirror ray one frame and missed the next, and
        // the clamp crushed the bright history to 1.4x the dark miss on every
        // miss frame: the reflection flickered at distance and sat 15 % too
        // dark (vulkan_lights, 2026-10-25). The sign trend above tells the two
        // apart: an alternation settles at |trend| ~ 0.2, content that has
        // left pushes it to -1 within two or three frames. Ramp the clamp in
        // over that, so the departed car's trail still comes down in a few
        // frames and a jittered lamp keeps its history.
        if (rough < 0.22) {
            const float accLum    = dot(accum, vec3(0.2126, 0.7152, 0.0722));
            const float lumCeil   = curLum * 1.4 + 0.02;
            const float sustained = smoothstep(0.3, 0.6, -trend);
            if (accLum > lumCeil) accum *= mix(1.0, lumCeil / accLum, sustained);
        }
        moment  = mix(pa.y, curLum * curLum, a);
        // Hit-distance EMA (floor 0.25: content distance changes matter within a
        // few frames — a slow 1/512 blend would size the gloss blur from stale
        // geometry). Unknown current sample (< 0) carries the history through.
        hitW    = hitEnc < 0.0 ? pa.w
                                : (pa.w < 0.0 ? hitEnc : mix(pa.w, hitEnc, max(a, 0.25)));
    } else {
        histLen = 1.0; accum = cur.rgb; moment = curLum * curLum; trend = 0.0;
        hitW    = hitEnc;
    }
    imageStore(reflAuxImage, px, vec4(min(histLen, capStore), moment, trend, hitW));
    return vec4(accum, cur.a);
}

// ── BRDF helpers (verbatim from shade_common.glsl) ──────────────────────────
float distGGX(float NdotH, float roughness) {
    float a  = roughness * roughness;
    float a2 = a * a;
    float d  = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}
// Smith's masking of one direction under GGX (a2 = alpha^2 = roughness^4), as the path
// tracer and the GL renderer have it. The k = (roughness + 1)^2 / 8 form this replaces
// returned 0.8 of a dielectric lobe's light at a view cosine of 0.7, 0.5 at 0.35 and
// 0.3-0.6 at 0.15 (roughness 0.3-0.7).
float smithG1(float NdotX, float a2) {
    return 2.0 * NdotX / max(NdotX + sqrt(a2 + (1.0 - a2) * NdotX * NdotX), 1e-8);
}
float ggxAlpha2(float roughness) { return roughness * roughness * roughness * roughness; }
vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}
vec2 envBRDFApprox(float NdotV, float r) {
    const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    const vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    const vec4 v  = r * c0 + c1;
    const float a004 = min(v.x * v.x, exp2(-9.28 * NdotV)) * v.x + v.y;
    return vec2(-1.04, 1.04) * a004 + v.zw;
}
// The ENVIRONMENT specular weight of a surface: the split-sum single-scatter term
// plus the energy of the later bounces. `ab` is envBRDFApprox for the same NdotV
// and roughness.
//
// F0 * ab.x + ab.y alone is SINGLE scatter: light that leaves the microsurface
// after one bounce, with everything that bounces again dropped. The loss grows
// with roughness, and a metal has no diffuse lobe to make it up. Measured in a
// white furnace (scratch/vk_furnace), a white metal returned 0.965 of the
// environment at roughness 0, 0.718 at 0.5 and 0.444 at 1.0, where it must return
// all of it at every roughness. Above roughness 0.7 this term is a surface's
// whole environment answer (the traced band has faded out), which is exactly
// where the loss peaks: the "rough metals read soot-black" the IBL fallback in
// main() was written around.
//
// Kulla & Conty 2017, in the form three.js uses (computeMultiscattering), and the
// same arithmetic as the GL copy in <bsdfs>: Ems is the energy single scatter
// misses, Favg the hemispherical average of the Schlick Fresnel (1/21 is its
// closed form), and the geometric series sums the bounces. One difference from
// GL, on purpose: GL drives the extra term with the cosine IRRADIANCE, this
// drives it with the same reflected radiance as the first bounce. The irradiance
// here lives in the denoised, albedo-demodulated GI channel, and a shading weight
// should not reach into the denoiser. In a uniform environment the two are
// identical; under a real one this follows the reflection direction slightly
// more than GL does (the choice Filament ships).
//
// F90 = 1, as everywhere else in this file. Environment terms only: the direct
// lobe in evalLight stays single scatter, as GL's does.
vec3 envSpecularWeight(vec3 F0, vec2 ab) {
    const vec3  FssEss = F0 * ab.x + ab.y;
    const float Ems    = 1.0 - (ab.x + ab.y);
    const vec3  Favg   = F0 + (1.0 - F0) * 0.047619;// 1/21
    const vec3  Fms    = FssEss * Favg / (1.0 - Ems * Favg);
    return FssEss + Fms * Ems;
}
#include "cloud_sky_map.glsl"
vec4 cloudSkyTap(vec2 uv, int level) {
    const vec2 p = vec2(cloudSkyLevelOrigin(level)) + 1.0 + uv * vec2(cloudSkyLevelSize(level));
    return textureLod(cloudSkyTex, p / vec2(kCloudSkyAtlas), 0.0);
}
// The cloud layer (setClouds) in front of the sky along a ray that leaves the scene,
// as a surface of this roughness mirrors it. The camera's own rays composite the
// half-res march instead (compositeClouds).
vec3 cloudsOverSky(vec3 sky, vec3 dir, float rough) {
    // The lobe's half angle, and the share of it over the horizon.
    const float lobe = atan(rough * rough);
    const float over = smoothstep(-1.0, 1.0, dir.y / max(sin(lobe), 1e-3));
    if (clouds.enabled < 0.5 || over <= 0.0) return sky;
    const vec2  uv    = vec2(0.5 + atan(dir.z, dir.x) / TWO_PI, sqrt(asin(clamp(dir.y, 0.0, 1.0)) / (0.5 * PI)));
    // The level whose texels are as wide as the lobe.
    const float level = clamp(log2(max(lobe * float(kCloudSkySize.x) / PI, 1.0)), 0.0, float(kCloudSkyLevels - 1));
    const int   l0    = int(level);
    const vec4  c     = mix(cloudSkyTap(uv, l0), cloudSkyTap(uv, min(l0 + 1, kCloudSkyLevels - 1)), level - float(l0));
    return mix(sky, sky * c.a + c.rgb, over);
}
// The environment, clouds left out: what lights a diffuse surface.
vec3 sampleEnvBare(vec3 dir, float lod) {
    // scene.environmentRotation (world -> env) and environmentIntensity.
    if ((lights.envKnobFlags & 1u) != 0u) dir = mat3(lights.envRotC0, lights.envRotC1, lights.envRotC2) * dir;
    const float u = 0.5 + atan(dir.z, dir.x) / TWO_PI;
    const float v = 0.5 + asin(clamp(dir.y, -1.0, 1.0)) / PI;
    return textureLod(envTex, vec2(u, v), lod).rgb * lights.envIntensity;
}
// The environment as a surface mirrors it, with the clouds in it; lod is the
// roughness times the last mip. A one-texel environment has no mips to tell the
// roughness by: its clouds are read blurred.
vec3 sampleEnvLod(vec3 dir, float lod) {
    const float top = float(max(pc.envMipCount, 1u) - 1u);
    return cloudsOverSky(sampleEnvBare(dir, lod), dir, top > 0.0 ? lod / top : 0.3);
}

// The sky's light on the air along a view ray. Haze scatters forward, so what it
// sends to the eye is mostly the sky beyond it: the sky low over the horizon in
// the ray's own azimuth, read as the wide lobe that still points (0.7 of the
// chain, as the diffuse reads below). A far hull, the far sea and the foot of the
// sky then fade to the sky they stand against, bright toward the sun and dark
// away from it, where the sphere mean gave one colour all round and drew a band
// at the horizon wherever the sky was not that colour. A ray straight up or down
// has no azimuth and keeps the mean.
// The environment as the AIR sees it: sampleEnvLod at airEnvIntensity, which keeps lighting
// the fog with a background colour's stand-in environment that lights no surface.
vec3 sampleEnvAirLod(vec3 dir, float lod) {
    if ((lights.envKnobFlags & 1u) != 0u) dir = mat3(lights.envRotC0, lights.envRotC1, lights.envRotC2) * dir;
    const float u = 0.5 + atan(dir.z, dir.x) / TWO_PI;
    const float v = 0.5 + asin(clamp(dir.y, -1.0, 1.0)) / PI;
    return textureLod(envTex, vec2(u, v), lod).rgb * lights.airEnvIntensity;
}
vec3 hazeSkyLight(vec3 rd) {
    const float top  = float(max(pc.envMipCount, 1u) - 1u);
    const vec3  mean = sampleEnvAirLod(vec3(0.0, 1.0, 0.0), top);
    const float hl   = length(rd.xz);
    if (hl < 1e-4) return mean;
    const vec3  low  = normalize(vec3(rd.x / hl, 0.2, rd.z / hl));
    return mix(mean, sampleEnvAirLod(low, 0.7 * top), smoothstep(0.0, 0.5, hl / max(length(rd), 1e-6)));
}

// The environment as a DIFFUSE surface sees it. The last prefiltered mip,
// which every diffuse read used, is GGX at roughness 1: as good as the
// whole-sphere mean, the same colour for a face under the sky and a face
// over the ground (a two-tone sky, blue above the horizon and red below, lit
// every surface the same purple, 2026-10-18), so a sky whose lower half
// holds the sea and the shores lit the whole scene with their average. At
// 0.7 of the chain the lobe is still wide but it points: what a face is lit
// by depends on where it faces, as the GL renderer's irradiance strip does.
// The GI gather integrates the hemisphere with cosine-weighted rays, so for
// it this only sets how smooth each ray's sky is; the single reads along a
// normal (the fills) stand in for that integral with one wide-lobe tap.
// Specular reads keep their roughness lod and the fog its sphere mean (light
// scatters into it from everywhere).
float envDiffuseLod() {
    return 0.7 * float(max(pc.envMipCount, 1u) - 1u);
}
vec3 sampleEnvDiffuse(vec3 n) {
    return sampleEnvBare(n, envDiffuseLod());
}

// The visible background along a view ray: scene.backgroundRotation and
// backgroundIntensity, and backgroundBlurriness read from the prefiltered
// chain at roughness = blurriness (the LOD the specular IBL uses for that
// roughness). GLRenderer's cube_frag does the same. Not scaled by
// environmentIntensity, which is a lighting knob. Defaults: LOD 0, x1.
// `minLod`: the least LOD read, for a view blurred on its way (a rough pane).
vec3 sampleBackground(vec3 dir, float minLod) {
    // a colour background is that colour, whatever environment lights the scene
    if (lights.bgSolid.a > 0.5) return lights.bgSolid.rgb;
    if ((lights.envKnobFlags & 2u) != 0u) dir = mat3(lights.bgRotC0, lights.bgRotC1, lights.bgRotC2) * dir;
    const float u   = 0.5 + atan(dir.z, dir.x) / TWO_PI;
    const float v   = 0.5 + asin(clamp(dir.y, -1.0, 1.0)) / PI;
    const float lod = max(lights.bgBlurriness * float(max(pc.envMipCount, 1u) - 1u), minLod);
    return textureLod(envTex, vec2(u, v), lod).rgb * lights.bgIntensity;
}
vec3 sampleBackground(vec3 dir) {
    return sampleBackground(dir, 0.0);
}

// HemisphereLight surface term — the zero-mean directional remainder of
// mix(ground, sky, 0.5*dot(N,up)+0.5). The CPU traversal (updateLightsUbo)
// folds each hemi's angular mean into lights.ambient, so every isotropic
// ambient consumer already carries the hemi's energy; add THIS wherever
// lights.ambient feeds a surface diffuse term with a known normal, gated
// exactly like the ambient it rides with. ambient + hemiAmbient(N) ≥ 0
// per hemi (it reconstructs the mix), and all-zero rows (no hemi in the
// scene) make it an exact no-op.
vec3 hemiAmbient(vec3 N) {
    return vec3(dot(lights.hemiDeltaR, N),
                dot(lights.hemiDeltaG, N),
                dot(lights.hemiDeltaB, N));
}

// ── Sheen (KHR_materials_sheen). The deferred base BRDF omitted
// this, so satin/velvet/fabric read flat.
float D_Charlie(float NdotH, float roughness) {
    const float invAlpha = 1.0 / max(roughness * roughness, 1e-4);
    const float sin2h    = max(1.0 - NdotH * NdotH, 1e-7);
    return (2.0 + invAlpha) * pow(sin2h, invAlpha * 0.5) / (2.0 * PI);
}
float V_Neubelt(float NdotV, float NdotL) {
    return clamp(1.0 / (4.0 * (NdotL + NdotV - NdotL * NdotV)), 0.0, 1.0);
}
// Directional albedo of the lobe above, for the environment term. The three.js
// r185 fit, which returns the albedo itself; kept identical to the GL copy in
// src/shaders/ShaderChunk/bsdfs.glsl. The r136 fit this replaces divided by PI
// inside because three.js multiplied it by an irradiance of PI * L, while the
// gather multiplies it by diffuseIndirect, which is already L: PI came off
// twice and an env-lit fabric got about a fifth of its sheen (0.027 where the
// integrated albedo is 0.141 at roughness 1; this fit gives 0.164).
float IBLSheenBRDF(float dotNV, float roughness) {
    const float r2   = roughness * roughness;
    const float rInv = 1.0 / (roughness + 0.1);
    const float a = -1.9362 + 1.0678 * roughness + 0.4573 * r2 - 0.8469 * rInv;
    const float b = -0.6014 + 0.5538 * roughness - 0.4670 * r2 - 0.1255 * rInv;
    return clamp(exp(a * dotNV + b), 0.0, 1.0);
}
// The share of the incoming light the BASE lobes still receive under a sheen
// layer: the sheen sits on top, so what it reflects never gets to the base.
// Adding the lobe without taking that out returned more light than arrived (GL
// furnace: a white base with a white sheen read 1.24 over the disc, 1.34 at the
// rim, at sheen roughness 1). The r185 form, kept identical to the GL copy in
// <lights_physical_pars_fragment>: one scalar from the brightest sheen channel,
// so a coloured sheen errs on the losing side, never the gaining one.
float sheenBaseShare(vec3 sheenColor, float sheenAlbedo) {
    return 1.0 - max(max(sheenColor.r, sheenColor.g), sheenColor.b) * sheenAlbedo;
}

// A FLAT ALPHA BLEND, as opposed to real glass. Both arrive as transmission > 0;
// the host marks the blend (opacity < 1 → transmission = 1 − opacity) with
// ior = 0, which no material can have: a real ior is clamped to ≥ 1 on upload.
// The marker used to be ior ≈ 1 (< 1.05), and that IS a real ior: glTF sample
// SunglassesKhronos gives the front of its lenses KHR_materials_ior 1.0 with
// transmission 1 and a near-black base colour, and they were drawn as an alpha
// blend at opacity 0 — not there at all, black only from behind.
bool isFlatAlphaBlend(float ior) { return ior < 0.5; }

// ── Glass helpers: shadeGlass (the primary) and traceRadiance (a glass hit) ──
// The frost floor and cap of the primary glass lobe.
const float kGlassFrost = 0.04;// near-sharp glass: a wide frost lobe scatters the HDR sun into static speckle
const float kGlassMaxRough = 0.14;// Clamps the primary refraction lobe to
                              // alpha 0.02 (≈ roughness 0.14) because a wide refraction lobe is
                              // per-pixel variance no denoiser can fix. Deferred used the raw material
                              // roughness here, so asset glass with a mid-grey roughness map (e.g. the
                              // OpenChessSet pawn domes) blurred into a milky ball — structureless,
                              // duller than intended. The trade: frosted glass
                              // renders polished at primary, but it stays GLASS.

// Normal-incidence reflectance of a DIELECTRIC, from its index of refraction:
// ((n-1)/(n+1))^2, times KHR_materials_specular. three.js r185's
//   min( pow2( ( ior - 1 ) / ( ior + 1 ) ) * specularColor, 1 ) * specularIntensity.
// This was the constant 0.04 at every site that needs it, which is the value at
// n = 1.5 and nowhere else: water (1.33) reflects 0.020, sapphire (1.76) 0.076,
// diamond (2.42) 0.172, and n = 1 nothing at all. glTF sample IORTestGrid is a
// column of black spheres that differ in nothing but this, and they all looked
// the same. The default ior is 1.5, so a material that never set one is unmoved.
// ior < 1 is not an ior: it is the flat-blend marker above (or a material type
// that has none), and those keep the default.
vec3 dielectricF0(float ior, float specularIntensity, vec3 specularColor) {
    const float n = ior < 1.0 ? 1.5 : ior;
    const float r = (n - 1.0) / (n + 1.0);
    return min(vec3(r * r) * specularColor, vec3(1.0)) * specularIntensity;
}

// ── Thin-film iridescence (KHR_materials_iridescence, Belcour & Barla 2017).
// The deferred base BRDF omitted
// this, so soap-film / oil-slick / nacre F0 read as plain dielectric. Modulates
// dielectric F0 with wavelength-dependent thin-film interference; the lobe shape
// (GGX) is unchanged, only the Fresnel base shifts per channel.
vec3 iridFresnel0ToIor(vec3 F0) {
    vec3 sqrtF0 = sqrt(F0);
    return (vec3(1.0) + sqrtF0) / (vec3(1.0) - sqrtF0);
}
vec3 iridIorToFresnel0_v(vec3 transmittedIor, float incidentIor) {
    return pow((transmittedIor - vec3(incidentIor)) / (transmittedIor + vec3(incidentIor)), vec3(2.0));
}
float iridIorToFresnel0_s(float transmittedIor, float incidentIor) {
    return pow((transmittedIor - incidentIor) / (transmittedIor + incidentIor), 2.0);
}
vec3 iridSensitivity(float OPD, vec3 shift) {
    float phase = 2.0 * PI * OPD * 1.0e-9;
    vec3 val = vec3(5.4856e-13, 4.4201e-13, 5.2481e-13);
    vec3 pos = vec3(1.6810e+06, 1.7953e+06, 2.2084e+06);
    vec3 vr  = vec3(4.3278e+09, 9.3046e+09, 6.6121e+09);
    vec3 xyz = val * sqrt(2.0 * PI * vr) * cos(pos * phase + shift) * exp(-(phase*phase) * vr);
    xyz.x   += 9.7470e-14 * sqrt(2.0 * PI * 4.5282e+09) * cos(2.2399e+06 * phase + shift.x) * exp(-4.5282e+09 * (phase*phase));
    xyz     /= 1.0685e-7;
    // XYZ → linear sRGB (D65)
    mat3 XYZ_TO_REC709 = mat3(
         3.2404542, -0.9692660,  0.0556434,
        -1.5371385,  1.8760108, -0.2040259,
        -0.4985314,  0.0415560,  1.0572252);
    return XYZ_TO_REC709 * xyz;
}
vec3 evalIridescence(float outsideIOR, float eta2, float cosTheta1,
                     float thinFilmThickness, vec3 baseF0) {
    // Force iridescenceIOR -> outsideIOR when thinFilmThickness == 0 → reduces to base F0.
    float iridescenceIor = mix(outsideIOR, eta2, smoothstep(0.0, 0.03, thinFilmThickness));
    // Snell to the angle inside the film.
    float sinTheta2Sq = (outsideIOR / iridescenceIor) * (outsideIOR / iridescenceIor) *
                       (1.0 - cosTheta1 * cosTheta1);
    float cosTheta2Sq = 1.0 - sinTheta2Sq;
    if (cosTheta2Sq < 0.0) return vec3(1.0);// total internal reflection at the film top
    float cosTheta2 = sqrt(cosTheta2Sq);
    // First interface (above the film).
    float R0   = iridIorToFresnel0_s(iridescenceIor, outsideIOR);
    float R12  = R0 + (1.0 - R0) * pow(1.0 - cosTheta1, 5.0);
    float T121 = 1.0 - R12;
    float phi12 = 0.0;
    if (iridescenceIor < outsideIOR) phi12 = PI;
    float phi21 = PI - phi12;
    // Second interface (substrate). Recover the substrate's IOR from baseF0.
    vec3 baseIOR = iridFresnel0ToIor(clamp(baseF0, vec3(0.0), vec3(0.9999)));
    vec3 R1      = iridIorToFresnel0_v(baseIOR, iridescenceIor);
    vec3 R23     = R1 + (vec3(1.0) - R1) * pow(1.0 - cosTheta2, 5.0);
    vec3 phi23   = vec3(0.0);
    if (baseIOR.x < iridescenceIor) phi23.x = PI;
    if (baseIOR.y < iridescenceIor) phi23.y = PI;
    if (baseIOR.z < iridescenceIor) phi23.z = PI;
    // Optical path difference and phase.
    float OPD     = 2.0 * iridescenceIor * thinFilmThickness * cosTheta2;
    vec3  phi     = vec3(phi21) + phi23;
    // Compound reflectance — exact formulas from Belcour 2017 §3.
    vec3  R123    = clamp(R12 * R23, vec3(1e-5), vec3(0.9999));
    vec3  r123    = sqrt(R123);
    vec3  Rs      = (T121 * T121) * R23 / (vec3(1.0) - R123);
    // First-order Fourier (m=0) — base reflectance.
    vec3 C0 = R12 + Rs;
    vec3 I  = C0;
    // Higher-order Fourier terms: spectral cosine integrals (m=1,2).
    vec3 Cm = Rs - T121;
    for (int m = 1; m <= 2; ++m) {
        Cm     *= r123;
        vec3 Sm = 2.0 * iridSensitivity(float(m) * OPD, float(m) * phi);
        I      += Cm * Sm;
    }
    return max(I, vec3(0.0));
}

// Effective glass shading/blur roughness — used by shadeGlass AND the demod
// recombine below; both must agree or the denoise blur mismatches the lobe.
// Roughness frosts what comes THROUGH by scattering it at the interface, and an
// interface with no index contrast cannot scatter: at ior 1 every microfacet
// refracts straight on. three.js's applyIorToRoughness, same ramp (full by ior
// 1.5). glTF sample TransmissionRoughnessTest's "1.0 - Air" row is sharp from its
// smooth end to its rough one for this reason. The floor stays: the lobe maths and
// the filter's negative-alpha glass marker both need a roughness above zero.
float glassRough(float matRoughness, float ior) {
    // Under DLSS Ray Reconstruction the lobe is sampled per pixel and per frame
    // (shadeGlass) and RR integrates it, which is what the cap stood in for:
    // frosted glass frosts at the roughness it was given.
    return clamp(matRoughness * clamp(ior * 2.0 - 2.0, 0.0, 1.0), kGlassFrost, kRR ? 1.0 : kGlassMaxRough);
}

// What a THIN rough sheet lets through: its reflection lobe about the facet
// normal Ns, mirrored through the sheet (Burley 2015's thin-surface
// transmission). A smooth sheet (Ns = N) passes the view ray straight on.
vec3 thinSheetTransmit(vec3 V, vec3 N, vec3 Ns) {
    const vec3 R = reflect(-V, Ns);
    const vec3 T = R - 2.0 * dot(R, N) * N;
    return dot(T, N) < 0.0 ? normalize(T) : -V;
}

// Reflectance of the glass surface at cosine c: Schlick from the ior, and under a
// thin film (KHR_materials_iridescence) the film's interference reflectance in
// its place, by the iridescence factor. The opaque shade has applied the film to
// its F0 all along; glass weights the opaque shade by (1 − transmission) and takes
// its whole reflection from here, where the Fresnel was a scalar from the ior
// alone — so a film on glass did nothing. It matters most where it is the ONLY
// reflector: SunglassesKhronos coats an ior 1.0 lens (r0 = 0, no reflection of its
// own) with an ior 2 film, and that film is the entire mirror finish.
// evalIridescence returns the reflectance AT the angle, so it is used as is.
vec3 glassFresnel(float r0, float c, float iridescence, float iridescenceIOR, float iridescenceThicknessNm) {
    vec3 F = vec3(r0 + (1.0 - r0) * pow(1.0 - c, 5.0));
    if (iridescence > 0.0)
        F = mix(F, min(evalIridescence(1.0, iridescenceIOR, c, iridescenceThicknessNm, vec3(r0)), vec3(1.0)), iridescence);
    return F;
}

// Does a shadow-ray candidate hit actually OCCLUDE? (path_trace.comp's
// shadowOccludes keeps the same policy):
//   transmission > 0 (glass / alpha-blend transparency / additive) → never blocks
//   cutoff < 0 (blend)  → never blocks (e.g. textured decals — light passes through)
//   cutoff > 0 (cutout) → occludes iff alpha ≥ cutoff (foliage, grids)
//   opaque              → occludes
// A glow has no say: a surface that emits blocks light like any other, the
// sun's too. A lamp inside its own glowing housing says so on the housing
// (Object3D::setRayCastShadow(false), which takes it out of these rays' mask).
// cutoutMiss: the candidate was a cutout's transparent texel (the one kind of
// pass-through shadowVis counts against the cutout ray cap).
bool shadowOccludes(int instIdx, int primId, vec2 bary, out bool cutoutMiss, out float hair) {
    cutoutMiss = false;
    const MaterialDesc m = entryMat(instIdx);
    hair = m.hair;
    // Transmissive surfaces — glass, alpha-blend transparency (host encodes
    // opacity<1 as transmission=1-opacity, ior=1) and additive blends
    // (transmission>1) — do NOT cast a solid shadow: these candidate hits are
    // ignored, so direct light passes through. Without
    // this the deferred path paints opaque shadows behind transparent materials.
    if (m.transmission > 0.0) return false;
    // Alpha-blend (host sets alphaCutoff < 0: transparent=true + texture, opacity=1).
    // These do NOT block light either, so blend
    // decals (bullet-scorch splats etc.) stop painting a hard shadow halo that the
    // GL backend never produces — decals default to castShadow=false there.
    if (m.alphaCutoff < 0.0) return false;
    if (!MATERIAL_HAS_ALPHA(m) || m.alphaCutoff == 0.0) return true;// opaque
    // Alpha-cutout (alphaCutoff > 0): occlude only where the texel is solid.
    rayCountSlot(kRayCountAlphaTests);
    const float a = materialAlphaAt(m, fetchUvAt(instIdx, primId, bary));
    cutoutMiss = a < m.alphaCutoff;
    return !cutoutMiss;
}
bool shadowOccludes(int instIdx, int primId, vec2 bary, out bool cutoutMiss) {
    float hair;
    return shadowOccludes(instIdx, primId, bary, cutoutMiss, hair);
}
bool shadowOccludes(int instIdx, int primId, vec2 bary) {
    bool cutoutMiss;
    return shadowOccludes(instIdx, primId, bary, cutoutMiss);
}

// INDIRECT RAYS AND CUTOUTS (setIndirectOpaqueCutouts; pc.flags bit 31 set =
// the rays alpha-test). The GI bounce, the AO rays and the probe sweep ran
// force-opaque, so under a card tree's crown every one of them ended on the
// first card it met, transparent texel or not: a closed roof over the ground
// (no sky, no bounce from the lit crown above), the card's texel colour as
// the bounce, the AO black. The shadow ray, the reflection ray and the path
// tracer all alpha-test their candidates. With the bit set a candidate that
// is a pure cutout's transparent texel is passed inside the traversal, the
// way shadowVis passes it, and the committed hit is the closest surface that
// is not one. kIndirectCutoutPassMax such texels in, the next is taken as the
// hit: the ray is buried in foliage. Blend and transmissive instances are
// still culled by the mask. Default off: the picture as it was.
bool indirectCutoutTest() { return flagOn(2147483648u); }
// A candidate that is a pure cutout's transparent texel.
bool cutoutTexelMiss(int instIdx, int primId, vec2 bary) {
    const MaterialDesc m = entryMat(instIdx);
    if (m.alphaCutoff <= 0.0 || !MATERIAL_HAS_ALPHA(m)) return false;
    rayCountSlot(kRayCountAlphaTests);
    return materialAlphaAt(m, fetchUvAt(instIdx, primId, bary)) < m.alphaCutoff;
}
// An indirect ray's traversal, to its committed hit: force-opaque as before,
// or with the cutout test above when the bit is set. extraFlags adds
// gl_RayFlagsTerminateOnFirstHitEXT for a visibility ray.
// HAIR GATHER (main() sets gHairGather around a hair pixel's gatherEnv): a hair
// card's bounce rays start among the cards round it, and each ended on the next card
// a few millimetres off, dark with the same crowding, so the hair went dark in
// patches a lock wide. Its rays pass the solid texels of hair cards nearer the
// origin than kHairGatherPass and count them (gHairCrossed); gatherEnv takes what
// comes back from behind n of them as hairGatherScale(n) of it (the light that
// reaches through, plus a share standing in for what the strands scatter on), and
// cutouts' transparent texels are passed as the cutout test does.
bool  gHairGather  = false;
uint  gHairCrossed = 0u;
const float kHairGatherPass = 0.06;// m
const float kHairGatherTau  = 0.25;// what one card lets through
const float kHairGatherPsi  = 0.40;// of the rest, what the strands' scattering brings back
float hairGatherScale(uint n) {
    const float t = pow(kHairGatherTau, float(n));
    return t + kHairGatherPsi * (1.0 - t);
}
void traceIndirect(rayQueryEXT rq, uint extraFlags, uint mask, vec3 origin, float tMin, vec3 dir, float tMax) {
    gHairCrossed = 0u;
    if (gHairGather) {
        rayQueryInitializeEXT(rq, topAS, extraFlags, mask, origin, tMin, dir, tMax);
        uint passed = 0u;
        while (rayQueryProceedEXT(rq)) {
            if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionTriangleEXT) continue;
            const int  inst = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
            const bool miss = cutoutTexelMiss(inst, rayQueryGetIntersectionPrimitiveIndexEXT(rq, false),
                                              rayQueryGetIntersectionBarycentricsEXT(rq, false));
            if (miss && ++passed < kIndirectCutoutPassMax) continue;
            if (!miss && rayQueryGetIntersectionTEXT(rq, false) < kHairGatherPass && entryMat(inst).hair > 0.0) {
                ++gHairCrossed;
                continue;
            }
            rayQueryConfirmIntersectionEXT(rq);
        }
        return;
    }
    if (!indirectCutoutTest()) {
        rayQueryInitializeEXT(rq, topAS, extraFlags | gl_RayFlagsOpaqueEXT, mask, origin, tMin, dir, tMax);
        while (rayQueryProceedEXT(rq)) {}
        return;
    }
    rayQueryInitializeEXT(rq, topAS, extraFlags, mask, origin, tMin, dir, tMax);
    uint passed = 0u;
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionTriangleEXT) continue;
        if (cutoutTexelMiss(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false),
                            rayQueryGetIntersectionPrimitiveIndexEXT(rq, false),
                            rayQueryGetIntersectionBarycentricsEXT(rq, false)) &&
            ++passed < kIndirectCutoutPassMax)
            continue;
        rayQueryConfirmIntersectionEXT(rq);
    }
}

#include "stand_in.glsl"// gLitPicture, litShadowMask, standInVis
// Inline hard-shadow test (TerminateOnFirstHit). 1.0 lit / 0.0 occluded.
// NOT forced-opaque: geometry is non-opaque in the BLAS, so alpha-tested casters
// (foliage, grids, cutout decals) yield CANDIDATES we alpha-test here — otherwise
// they'd cast a solid silhouette. Opaque candidates confirm on the first hit (one
// buffer read), so the cost on solid geometry stays negligible.
// kRayMaskShadow culls blend/transmissive instances in HW — shadowOccludes
// would ignore those candidates anyway (transmission>0 / alphaCutoff<0 never
// block), so this is a pure traversal saving; water stays opaque-mask and is
// still ignored by the material test. A flat picture's ray leaves the stand-ins
// to standInVis (stand_in.glsl).
// CUTOUT RAY CAP (setCutoutRayCap; pc.flags bits 16-19, 0 = off): a ray through
// a card tree's crown meets card after card, each a round trip here (material
// read, UV fetch, texture sample), and in a scene of such trees that is most of
// what the sun's shadows cost. With a cap N the ray is taken as blocked once it
// has passed N transparent texels: a ray that deep in foliage is nearly always
// blocked further on anyway. Rays that cross fewer cards (a crown's lit top, a
// lone branch's shadow) are exact as before. The candidates come in traversal
// order, not by distance, which a count does not mind.
// Without ray query (ray_query_stub.glsl) every ray below misses: both return
// 1. That variant's shadows come from the shadow maps (shadow_maps.glsl).
const float kHairShadowT     = 0.5; // what one hair card lets through
const float kHairShadowFloor = 0.03;// under this a ray through hair is blocked
#ifdef SHADE_FAST
float gShadowFrom = 0.0;// how far along its way the ray begins (fast_sun.comp),
float gShadowMet  = 0.0;// and how far it came, where it was stopped
#define SHADOW_FROM gShadowFrom
#else
#define SHADOW_FROM 0.0
#endif
float shadowVis(vec3 origin, vec3 dir, float tMax) {
    if (kFeelers) {// (what it meets may let light through: the second kernel tells)
        float t;
        gWaterLeft = gWaterLeft || rayMeets(gl_RayFlagsTerminateOnFirstHitEXT, litShadowMask(), origin, 0.0, dir, tMax, t) >= 0;
        return 1.0;
    }
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, topAS, gl_RayFlagsTerminateOnFirstHitEXT,
                          litShadowMask(), origin, SHADOW_FROM, dir, tMax);
    // Bits 20-27: the distance from the eye, in steps of 4 m, from which the cap
    // holds. Nearer than that a shadow is exact: it is at a few metres that a
    // capped shadow shows the cards' outlines.
    uint cutoutCap = (effFlags() >> 16) & 15u;
    if (cutoutCap != 0u) {
        const float from = 4.0 * float((effFlags() >> 20) & 255u);
        const vec3  eyeToOrigin = origin - gPrimaryOrigin;
        if (dot(eyeToOrigin, eyeToOrigin) < from * from) cutoutCap = 0u;
    }
    uint  cutoutMisses = 0u;
    // HAIR (MaterialDesc.hair > 0): a card's solid texel is a clump of strands that
    // lets part of the light through, so it dims the ray (kHairShadowT a card) and
    // the ray goes on; under kHairShadowFloor it is taken as blocked. Hair shadowed
    // by itself and by the hair in front of it as by sheets, black under the top
    // layer, and the face under a fringe in a solid shadow.
    float hairT = 1.0;
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            bool  cutoutMiss;
            float hair;
            if (shadowOccludes(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false),
                               rayQueryGetIntersectionPrimitiveIndexEXT(rq, false),
                               rayQueryGetIntersectionBarycentricsEXT(rq, false), cutoutMiss, hair)) {
                if (hair > 0.0) {
                    hairT *= 1.0 - hair * (1.0 - kHairShadowT);
                    if (hairT > kHairShadowFloor) continue;
                }
                rayQueryConfirmIntersectionEXT(rq);
            } else if (cutoutMiss && cutoutCap != 0u && ++cutoutMisses >= cutoutCap)
                rayQueryConfirmIntersectionEXT(rq);
        }
    }
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT)
        return hairT;
    // MOVING OCCLUDER flag for the denoised shadow channel: this shadow lands on
    // the receiver from a mesh that is currently moving (kGeomFlagMoved),
    // so the shadow SWEEPS the receiver and its history must stay short — the
    // trend/σ-step antilags key off history statistics that the sweep itself
    // degrades (the à-trous feedback rewrites the mean but not E[R²], inflating σ
    // over the swept band), while this is a direct, statistics-free signal.
    if ((geoms[rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true)].flags & kGeomFlagMoved) != 0u)
        gShadowMovingOccluder = true;
#ifdef SHADE_FAST
    gShadowMet = rayQueryGetIntersectionTEXT(rq, true);
#endif
    return 0.0;
}
// What the GLASS on a shadow ray lets through, as one number: per glass surface
// crossed, the luminance of its tint and its faces' Fresnel loss at normal
// incidence ((1 - F0) a face; a thin-walled sheet is two faces, a solid's
// surface one, its tint taken once, where the ray enters). Glass used to let
// the light through whole and white: a smoked window lit the seat behind it
// like no glass at all. Not the colour (the shadow channel is a scalar), not
// the absorption over a solid's depth, not a caustic. Its own traversal of the
// glass and blend instances only (kRayMaskAlpha; flat blends and additive
// cards pass), every candidate visited (NoOpaque), none committed. The ocean
// is in the opaque mask and stays out.
// No BLAS asks for NO_DUPLICATE_ANY_HIT, so a driver may report one triangle
// as a candidate more than once (one that splits triangles across nodes), and
// a product counts each report: the last four glass faces counted, by
// (instance, geometry, primitive), are skipped when they come again.
float glassTransmittance(vec3 origin, vec3 dir, float tMax) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, topAS, gl_RayFlagsNoOpaqueEXT, kRayMaskAlpha, origin, 0.0, dir, tMax);
    float T = 1.0;
    const uvec3 kNone = uvec3(0xFFFFFFFFu);
    uvec3 seen0 = kNone, seen1 = kNone, seen2 = kNone, seen3 = kNone;
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionTriangleEXT) continue;
        const MaterialDesc m = entryMat(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false));
        if (m.transmission <= 0.0 || m.transmission > 1.0 || m.ior < 0.5) continue;// not glass: a flat blend (ior 0) or additive
        {
            const uvec3 face = uvec3(rayQueryGetIntersectionInstanceIdEXT(rq, false),
                                     rayQueryGetIntersectionGeometryIndexEXT(rq, false),
                                     rayQueryGetIntersectionPrimitiveIndexEXT(rq, false));
            if (all(equal(face, seen0)) || all(equal(face, seen1)) || all(equal(face, seen2)) ||
                all(equal(face, seen3)))
                continue;
            seen3 = seen2; seen2 = seen1; seen1 = seen0; seen0 = face;
        }
        const float f0n  = (max(m.ior, 1.0) - 1.0) / (max(m.ior, 1.0) + 1.0);
        const float face = 1.0 - f0n * f0n;
        const bool  entry = rayQueryGetIntersectionFrontFaceEXT(rq, false);
        const float tintL = clamp(dot(m.albedo, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
        // The opaque share of a partly transmissive surface blocks.
        const float t = clamp(m.transmission, 0.0, 1.0);
        T *= t * (m.thinWalled != 0 ? tintL * face * face : (entry ? tintL : 1.0) * face);
        if (T < 0.01) { T = 0.0; rayQueryTerminateEXT(rq); }
    }
    return T;
}

// A lamp's shadow ray in the inline loops (shadeDiffuseDirect's point, spot
// and cell lamps): shadowVis, times what the glass on the way lets through.
// Those loops shade the primary with the denoiser off, dispatch B,
// transmissive pixels, sharp traced hits, the water's screen-space refraction
// hit, and the ocean's aerated wake, foam and film (those three with the
// denoiser on too: each lit lamp there pays this ray); the denoised primary
// gets the same product from shadowRayVisTo. They took the opaque test alone,
// so a seat behind a smoked pane took about a tenth of the lamp with the
// denoiser on and all of it with the denoiser off. Still undimmed by glass:
// the cheapHit callers (the reflection channel's hits, as in sunShadowVis,
// and blend content seen inside glass), a lamp or the sun answered by a
// shadow map (kSM), the rect lights' soft shadows, the emitter NEE, the lamps
// at GI hits (giHitDirect), the water's and the glass's own lamp glints, and
// the lamps' light in the fog (no shadow ray) and in the froxel media (an
// opaque-only ray).
float lampShadowVis(vec3 origin, vec3 dir, float tMax, bool cheapHit) {
    float v = shadowVis(origin, dir, tMax);
    if (gLitPicture && v > 0.0) v *= standInVis(origin, dir, tMax);
    return (v > 0.0 && !cheapHit) ? v * glassTransmittance(origin, dir, tMax) : v;
}

// FOG-ONLY shadow ray (setFogShadowOpaqueCutouts, pc.flags bit 29): the same
// ray with every candidate taken as a blocker, so an alpha-tested crown is an
// opaque blob to the volumetric march. The march is low-frequency and
// jittered over its steps, so the cards' holes buy it nothing a gap between
// crowns does not already give, while each hole costs the full material read,
// UV fetch and texture sample above, for every step of every pixel that
// looks through foliage. One traversal, no shader round trips: the hardware
// commits the first hit. Blend and transmissive instances are still culled by
// the mask, as above. Not for surface shadows: a leaf's shadow on the ground
// keeps its shape through shadowVis.
float shadowVisOpaque(vec3 origin, vec3 dir, float tMax) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, topAS, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT,
                          kRayMaskShadow, origin, 0.0, dir, tMax);
    while (rayQueryProceedEXT(rq)) {}
    return (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) ? 1.0 : 0.0;
}

// The sun's visibility at a PRIMARY point (the shaded pixel, the water, the
// fog march), the one place the shadow maps answer it (kSM, dir light 0
// only): the map where one covers P, else the ray (a miss without ray
// query). N: the surface normal for the map's receiver offset, vec3(0) in a
// medium. `opaque` takes the fog's opaque-cutout ray for the fallback. A
// medium in the fast mode has the map alone, in every kernel: most trace nothing.
float primarySunVis(uint i, vec3 P, vec3 N, vec3 orig, vec3 L, bool opaque) {
    if (kSM && i == 0u) {
        const float v = smSunVis(P, N, vec2(SHADE_THREAD));
        if (v >= 0.0) return v;
    }
    if (kFast && dot(N, N) == 0.0) return 1.0;
    return opaque ? shadowVisOpaque(orig, L, 1e30) : shadowVis(orig, L, 1e30);
}

// distFalloff (point/spot d^decay): gi_bounce.glsl, included by _30.

// CLEARCOAT (KHR_materials_clearcoat) of the PRIMARY surface, for evalLight: main()
// sets these around the primary's direct lighting (analyticDirectSplit and
// shadeDiffuseDirect) and clears them before any ray hit is shaded, so traced
// hits keep their old single-lobe shade. gCoatW = clearcoat (factor × map), 0 = no
// coat; gCoatBase = 1 − clearcoat·Fc(N·V), what reaches the base through the coat
// (three.js's outgoingLight · (1 − clearcoat·Fcc)): the base DIFFUSE is dimmed
// through its albedo at the source (prologue 07), the base SPECULAR here.
float gCoatW     = 0.0;
float gCoatRough = 0.03;
float gCoatBase  = 1.0;

// HAIR (MaterialDesc.hair > 0) of the PRIMARY surface, set by main() beside the coat
// and cleared with it: gHair the hair shading's share, gHairT the strand (root to
// tip, unit, from the G-buffer: hair_strand.glsl). Ray hits shade as before.
#include "hair_strand.glsl"
float gHair  = 0.0;
vec3  gHairT = vec3(0.0);
// The lobes round the strand (Kajiya and Kay's, with Scheuermann's shifts along the
// normal): R, the light the fibre's surface reflects, white, tilted toward the root;
// TRT, the light that goes in and comes back out, in the hair's colour, toward the
// tip. Each is normalised as a Phong lobe of its exponent. Both are BROAD and weak, a
// sheen over the hair rather than a highlight: on cards a lobe lights each card on its
// own, and a narrow one (exponent 36-60) lit the short sparse cards of a nape, seen
// against the light, card by card, white chips like fairy lights.
const float kHairShiftR   = -0.08;
const float kHairShiftTRT =  0.12;
const float kHairExpR     = 10.0;
const float kHairExpTRT   = 6.0;
const float kHairSpecR    = 0.012;
const float kHairSpecTRT  = 0.10;
// One light on a hair card: Lambert on the card's normal (the scalp's, as the rest of
// the hair's light has it) and the two lobes, all times N.L so the side of the head
// away from the light stays dark (its light comes through the translucency term).
vec3 hairLight(vec3 N, vec3 V, vec3 L, vec3 T, vec3 albedo) {
    const float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return vec3(0.0);
    const vec3  H   = normalize(V + L);
    const vec3  T1  = normalize(T + kHairShiftR * N);
    const vec3  T2  = normalize(T + kHairShiftTRT * N);
    const float th1 = dot(T1, H), th2 = dot(T2, H);
    const float s1  = sqrt(max(1.0 - th1 * th1, 0.0));
    const float s2  = sqrt(max(1.0 - th2 * th2, 0.0));
    const float r   = kHairSpecR * (kHairExpR + 2.0) / TWO_PI * pow(s1, kHairExpR);
    const vec3  trt = albedo * (kHairSpecTRT * (kHairExpTRT + 2.0) / TWO_PI * pow(s2, kHairExpTRT));
    return (albedo / PI + vec3(r) + trt) * NdotL;
}

// Cook-Torrance specular + Lambert diffuse for one analytic light direction L,
// plus the primary surface's clearcoat lobe while gCoatW > 0.
vec3 evalLightBase(vec3 N, vec3 V, vec3 L, float NdotV, vec3 F0, vec3 albedo,
                   float roughness, float metalness,
                   vec3 sheenColor, float sheenRoughness) {
    const float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return vec3(0.0);
    const vec3  H     = normalize(V + L);
    const float NdotH = max(dot(N, H), 0.0);
    const float VdotH = max(dot(V, H), 0.0);
    const vec3  F     = fresnelSchlick(VdotH, F0);
    const float D     = distGGX(NdotH, roughness);
    const float a2    = ggxAlpha2(roughness);
    const float G     = smithG1(NdotV, a2) * smithG1(NdotL, a2);
    const vec3  spec  = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
    // The diffuse lobe is albedo (1 - metalness) / pi with no Fresnel weight, as the
    // path tracer, the GL renderer (three.js's BRDF_Lambert), the rect lights and every
    // GI term here have it. Weighting it by (1 - F) made this light alone darker than
    // all of those: 4 % on a dielectric seen from above (a floor under a lamp: 0.464
    // where the path tracer and the closed form give 0.489), more toward a back-lit
    // grazing view, and the bounce light seeded by it inherited the loss.
    const float kd    = 1.0 - metalness;
    const vec3  diff  = kd * albedo / PI;
    // KHR_materials_sheen Charlie lobe (matches shade_common's per-light sheen).
    vec3  sheen     = vec3(0.0);
    float baseShare = 1.0;
    if (dot(sheenColor, sheenColor) > 0.0) {
        sheen = sheenColor * D_Charlie(NdotH, sheenRoughness) * V_Neubelt(NdotV, NdotL);
        // The larger of the two albedos, as r185 does: the lobe is evaluated for
        // this view AND this light direction.
        baseShare = sheenBaseShare(sheenColor, max(IBLSheenBRDF(NdotV, sheenRoughness),
                                                   IBLSheenBRDF(NdotL, sheenRoughness)));
    }
    if (gCoatW > 0.0) {
        // The coat: a dielectric GGX lobe (F0 0.04, F90 1) at its own roughness on
        // the same normal, over a base that gets what the coat lets through.
        const float ac = ggxAlpha2(gCoatRough);
        const float Fc = 0.04 + 0.96 * pow(1.0 - VdotH, 5.0);
        const float Dc = distGGX(NdotH, gCoatRough);
        const float Gc = smithG1(NdotV, ac) * smithG1(NdotL, ac);
        const float coat = gCoatW * Dc * Gc * Fc / max(4.0 * NdotV * NdotL, 1e-4);
        return ((diff + spec * gCoatBase) * baseShare + sheen + vec3(coat)) * NdotL;
    }
    return ((diff + spec) * baseShare + sheen) * NdotL;
}

// SKIN (MaterialDesc.skin > 0) of the PRIMARY surface, set by main() beside the hair
// and cleared with it: gSkin the skin shading's share, gSkinNb the G-buffer normal
// blurred over a millimetre or so (skinBlurNormal), gSkinK the curvature times the
// profile's scale in radians per mm of the profile, gSkinCut how far below the
// blurred normal's horizon a light still reaches the skin (a cosine). Ray hits
// shade as before.
#include "skin_profile.glsl"
float gSkin    = 0.0;
vec3  gSkinNb  = vec3(0.0, 0.0, 1.0);
float gSkinK   = 0.0;
float gSkinCut = 0.0;
float gSkinM   = 1e-3;// metres per mm of the profile (its scale)
// Whether a light the shading normal faces away from (N.L <= 0) still reaches the
// skin: the skin takes light from beside the point, round its edge between light
// and shadow. Always false off skin, so a caller's N.L test is the same as before.
bool skinReaches(vec3 L) {
    return gSkin > 0.0 && dot(gSkinNb, L) > -gSkinCut;
}
// Where a skin pixel's shadow ray toward a light past its edge between light and
// shadow (the blurred normal faces away from it, or only just toward it) starts:
// the skin takes that light from the surface beside it, toward the light, where
// the surface does face it, so that surface's view of the light is what counts.
// The point moved along the surface toward the light by the arc that turns the
// normal to face it (the curvature's radius times the angle, at most three of the
// widest Gaussian's widths), lifted by a fifth of that over a hollow; the ray goes
// along the light's own direction, so a nose between the light and the skin still
// shadows it. From the point itself the ray would start into the surface and find
// the point's own back. orig off skin, and for a light the surface faces.
vec3 skinWrapOrigin(vec3 orig, vec3 L) {
    if (gSkin <= 0.0) return orig;
    const float d = dot(gSkinNb, L);
    if (d >= 0.05) return orig;
    const vec3  t  = L - gSkinNb * d;
    const float tl = length(t);
    if (tl < 1e-4) return orig;
    const float kappa = gSkinK / gSkinM;// the curvature, 1/m
    const float reach = 3.0 * kSkinStd[5] * gSkinM;
    const float s     = kappa > 0.0 ? min((0.05 - d) / kappa, reach) : reach;
    return orig + t * (s / tl) + gSkinNb * (0.2 * s);
}

// A LEAF (MaterialDesc.translucency > 0, hair and skin aside: they have rules of their own): whether the PRIMARY
// surface is one, set by main() beside the hair and cleared with it.
bool gLeaf = false;
// Where a shadow ray of the primary surface toward L starts: orig (P lifted along the shading normal), moved over
// the skin's edge between light and shadow on skin. A leaf's ray starts on the side of the leaf its light comes
// from, whichever side the shading normal is on. Grass and leaf cards have their normals bent, up or out of the
// crown, to be lit as the lawn or the crown they are part of, and the light is then often on the other side of the
// blade than that normal: lifted along the normal, the ray ran into its own blade. A blade narrower than the lift
// (it grows with the distance from the world's origin, SHADOW_EPS) let it past its edge and a wide one did not, so
// the same bank of grass took 0.025 of a low sun at the origin and 0.046 1.5 km from it, and blades five times as
// wide, a farther level's, two thirds of that.
vec3 shadowRayOrigin(vec3 P, vec3 orig, vec3 L) {
    return gLeaf ? P + L * SHADOW_EPS : skinWrapOrigin(orig, L);
}
// The origin of a skin pixel's shadow ray in the denoised shadow channel: moved
// along the surface by a draw from the profile of one channel's light (a Gaussian
// picked by that channel's weight, then a point of it, at most three of its widths
// out), and lifted off the surface by a fifth of that so a hollow does not swallow
// it (a hollow of a radius over five times the step stays under; lifted higher,
// the origins looked past the near occluders: the nose's shadow on the lip and the
// ear's on the head went). The ratio those rays average to is the light of that
// channel that reaches the skin round the point: a cast shadow's edge widens by
// how far that light spreads, the red's 1.2 mm, the green's 0.26. xi: three
// numbers in [0, 1); ch: 0 the red light's reach, 1 the green's. orig off skin.
vec3 skinShadowOrigin(vec3 orig, vec3 xi, int ch) {
    if (gSkin <= 0.0) return orig;
    int   lobe = 5;
    float acc  = 0.0;
    for (int i = 0; i < 5; ++i) {
        acc += ch == 0 ? kSkinW[i].r : kSkinW[i].g;
        if (xi.x < acc) { lobe = i; break; }
    }
    const float r = kSkinStd[lobe] * gSkinM * min(sqrt(-2.0 * log(max(1.0 - xi.y, 1e-6))), 3.0);
    const float a = TWO_PI * xi.z;
    vec3 t, b;
    hairFrame(gSkinNb, t, b);
    return orig + (t * cos(a) + b * sin(a)) * r + gSkinNb * (0.2 * r);
}

// One analytic light on the shaded surface: evalLightBase, or on a hair card
// (gHair > 0, the primary only) the hair's lobes (hairLight), blended by its share,
// or on skin (gSkin > 0, the primary only) the skin's diffuse (skinDiffuse) in place
// of Lambert's, under the same specular.
vec3 evalLight(vec3 N, vec3 V, vec3 L, float NdotV, vec3 F0, vec3 albedo,
               float roughness, float metalness,
               vec3 sheenColor, float sheenRoughness) {
    if (gSkin > 0.0) {
        // The specular (and sheen, coat) as ever: evalLightBase with no diffuse.
        const vec3 spec = evalLightBase(N, V, L, NdotV, F0, vec3(0.0), roughness, metalness,
                                        sheenColor, sheenRoughness);
        const vec3 kd   = albedo * ((1.0 - metalness) / PI);
        const vec3 skin = kd * skinDiffuse(N, gSkinNb, L, gSkinK);
        if (gSkin >= 1.0) return spec + skin;
        return spec + mix(kd * max(dot(N, L), 0.0), skin, gSkin);
    }
    if (gHair <= 0.0)
        return evalLightBase(N, V, L, NdotV, F0, albedo, roughness, metalness, sheenColor, sheenRoughness);
    const vec3 h = hairLight(N, V, L, gHairT, albedo);
    if (gHair >= 1.0) return h;
    return mix(evalLightBase(N, V, L, NdotV, F0, albedo, roughness, metalness, sheenColor, sheenRoughness),
               h, gHair);
}

// ── RT ambient occlusion / env GI (the RNG is pcg_rng.glsl) ─────────────────────────────────────

// (sunShadowVis lives after blueNoiseDef — it dithers off the blue-noise tile.)

// A hash of a 2D point to [0, 1) (the fog's star field).
float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

// The turn of emPickSample's pattern: the same for every pixel, except under DLSS Ray
// Reconstruction, where it is drawn fresh per pixel and frame. RR averages it, and 4
// fixed shadow rays are 4 hard steps in a penumbra.
vec3 emPickShift(uint salt) {
    if (!kRR) return kEmCoherent;
    const uvec2 at = SHADE_THREAD;
    uint h = pcgHash(at.x + pcgHash(at.y + pcgHash(pc.frame * 26699u + 5u + salt)));
    return vec3(rnd(h), rnd(h), rnd(h));
}

// Whether an instance stops a ray toward an emitter sample. Everything that does not
// glow does. A lamp whose material draws one side passes it: its sampled points face the
// shaded point (emShownCos), and nothing of it lies between. A double-sided lamp stops
// it, its own light included: from outside, the points on its far sides are behind its
// near ones. A glow that is no light (setEmissiveCastsLight(false)) passes it.
//
// `side`: the side the ray meets, 0 front, 1 back, where a one-sided lamp is to stop it by
// the side it draws; -1 where such a lamp passes it. In a lamp like a knot something does
// lie between: its far loops, seen through the near ones, made its highlight a quarter too
// bright. Only a highlight's drawn points ask for it. The diffuse light's few points seldom
// meet the loop nearest a floor and the firefly clamp cuts those that do: without the far
// loops' light the floor had a dark spot under the knot.
bool emitterRayStops(int entry, int side) {
    const MaterialDesc hm = entryMat(entry);
    const vec3 hem = hm.emissive * hm.emissiveIntensity;
    if (max(max(hem.r, hem.g), hem.b) < 0.05) return true;
    return (hm.sideMode == 2 || hm.sideMode == side) && (geoms[entry].flags & kGeomFlagGlowOnly) == 0u;
}
bool emitterRayStops(int entry) { return emitterRayStops(entry, -1); }

// Emissive-mesh NEE: directly sample the emissive-triangle area lights (power
// CDF), shadow-test, add the contribution. Clean (samples the emitter, not a
// random hemisphere), so an emissive sphere actually illuminates the room.
//
// DETERMINISTIC + COHERENT across pixels (like gatherEnv) — NO per-pixel
// rnd(seed). The old random version gave per-pixel speckle that ONLY temporal
// accumulation could hide, so on the deterministic deferred path (jitter off,
// FXAA) any scene with emissives was "crazy noisy". Coherent area-light shading
// is correct (diffuse contribution is a smooth function of position — no "copies"
// like a mirror reflection would have). Sample count now controls emitter
// COVERAGE (bias), not noise: stratified power-CDF picks span the emitters ∝
// power; a low-discrepancy (R2) barycentric covers each picked triangle's area.
// Settles instantly, no denoiser. (`seed` kept for ABI; unused.)
// The pick itself — and the per-light COVERAGE mode that resolves several small
// emitters (the sailboat's nav lights) — now lives in emissive_lights.glsl.
vec3 emissiveNEE(int EM_SAMPLES, vec3 P, vec3 N, vec3 V, float NdotV, vec3 F0, vec3 albedo,
                 float roughness, float metalness, inout uint seed, bool doShadows) {
    if (kSceneBare != 0u || pc.emissiveCount == 0u || pc.emissiveTotalPower <= 0.0) return vec3(0.0);
    // EM_SAMPLES: 16 at primaries, small at reflection-bounce hits. The PICK (global
    // strata, or per-light COVERAGE with point proxies for small lights) lives in
    // emissive_lights.glsl; this loop owns the BRDF and the emitter-skipping shadow ray.
    const vec3   shadowOrig = P + N * SHADOW_EPS;
    EmPick pick = emPickBuild(P, N, V, 0.0, 0.0, EM_SAMPLES, 1.0);
    const vec3 shift = emPickShift(0u);
    vec3 sum = vec3(0.0);
    for (int s = 0; s < pick.count; ++s) {
        EmSample es;
        if (!emPickSample(pick, s, P, shift, es)) continue;
        const vec3 L = es.L;
        if (dot(N, L) <= 0.01) continue;
        // DIFFUSE-ONLY emitter NEE. Light sampling (sampling the emitter) is the
        // correct, low-variance estimator for the broad DIFFUSE term — but the WRONG
        // one for the peaked SPECULAR lobe: at low roughness a single sample lands
        // near the GGX peak and the firefly clamp leaves a bright "probe speckle"
        // highlight (a proper BRDF-sampling + MIS estimator would never show this).
        // Emitter specular is owned by the reflection ray at near-mirror roughness and by
        // emissiveSpecNEE on rough lobes (the specNEET split in main()).
        // BRDF FIRST, shadow ray second (the same ordering emissiveSpecNEE uses): none
        // of this depends on the ray, so a sample that cannot move the pixel skips its
        // TLAS traversal entirely — the win is many-distant-weak-emitter scenes.
        // No Fresnel weight on the diffuse lobe: evalLight's note.
        const float kd = 1.0 - metalness;
        vec3 c = (kd * albedo * (1.0 / PI)) * max(dot(N, L), 0.0) * es.Le * es.gw;
        const float lum = max(max(c.r, c.g), c.b);
        // Skip-the-ray cutoff, measured RELATIVE to what this pixel has already
        // gathered — never an absolute radiance floor. A fixed epsilon is invisible in
        // daylight but a night scene at 100x auto-exposure lifts it into the display
        // range, where it draws a faint distance-threshold contour across large flat
        // surfaces. Against the running sum the total discarded energy is at most
        // pick.count · 1e-4 of the pixel — below a thousandth at ANY exposure — and
        // while sum is still zero (nothing gathered yet, e.g. every earlier sample
        // occluded) the test never fires, so the first contributing sample always
        // traces. lum · es.w bounds what this sample would add: the clamp below can
        // only shrink it, and es.w is all the weight it has.
        if (lum * es.w <= 1e-4 * max(max(sum.r, sum.g), sum.b)) continue;
        // Firefly clamp: cap a single sample's luminance so a stray spike (grazing
        // emitter / near hit) can't dominate — the dominant noise on animated
        // geometry where TAA can't accumulate it away.
        if (lum > pc.fireflyClamp) c *= pc.fireflyClamp / lum;
        if (doShadows) {
            // Shadow ray to the SAME emitter point used for lighting. Non-opaque + SKIP
            // emitters: a light never shadows itself, so the emitter's own far side can't
            // paint a self-occlusion "fence" across lit surfaces; real occluders right up
            // to the light still cast soft shadows (no tMax margin). A point proxy stops
            // at the light's bounding radius (es.backoff).
            const vec3  toLs  = es.lp - shadowOrig;
            const float dists = length(toLs);
            const float tMax  = dists - es.backoff - 1e-2;
            if (tMax > 1e-3) {
                rayQueryEXT rq;
                // The mask: blend/transmissive surfaces (decals, glass) must
                // not block emissive light — this loop only filters emitters.
                rayQueryInitializeEXT(rq, topAS, gl_RayFlagsTerminateOnFirstHitEXT,
                                      litShadowMask(), shadowOrig, 1e-3, toLs / max(dists, 1e-6), tMax);
                while (rayQueryProceedEXT(rq)) {
                    if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
                        if (emitterRayStops(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false)))
                            rayQueryConfirmIntersectionEXT(rq);
                    }
                }
                if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT)
                    continue;
                if (gLitPicture && standInVis(shadowOrig, toLs / max(dists, 1e-6), tMax) <= 0.0) continue;
            }
        }
        sum += c * es.w;
    }
    return sum;
}

// How much further in d² the range gate lets the lights reach for a lobe: against the
// diffuse 1/π this term peaks at D·G·F/(4·NdotV) ≤ (1/(π·α²))·G1(NdotV)/(4·NdotV), so
// G1(NdotV)/(4·NdotV·α²) times (F taken as 1: grazing Fresnel).
float emSpecReach(float a2, float NdotV) {
    return max(1.0, smithG1(NdotV, a2) / max(4.0 * NdotV * a2, 1e-6));
}
// The emitter-specular NEE's sample plan size: was 16, 8 halves the
// per-glossy-pixel shadow rays; still deterministic (zero temporal noise),
// slightly coarser emitter coverage on wide-lobe metals.
const int kEmSpecSamples = 8;

// Coherent emitter SPECULAR NEE — the GGX-lobe analogue of emissiveNEE (same
// deterministic stratified power-CDF picks + R2 barycentrics → settles
// instantly, zero per-frame noise, same accepted emitter-coverage bias). For a
// ROUGH reflective surface the stochastic reflection ray hits a small bright
// emitter with probability p ≪ 1 → a firefly-clamped binomial spike train that
// neither the temporal EMA nor the roughness blur can settle (= the constant
// boiling around reflected lamps). For a BROAD lobe, light-sampling is the
// low-variance estimator (the MIS logic): evaluate D·G·F toward the coherent
// emitter set and scale the emitter's self-emission OUT of the stochastic ray
// (gReflEmitterScale) so nothing is double-counted. Near-mirror stays with the
// BRDF ray — a tight lobe either hits the emitter every frame (no variance) or
// never, and NEE of a peaked lobe is the probe-speckle regime that made
// emissiveNEE diffuse-only in the first place.
// `rayShare`: the share of each light's specular left to the reflection ray
// (emSpecRayShares: a light whose strata are too sparse for this lobe); the
// caller hands it to the trace (gReflEmitterRayShare). `rayShareScale` in
// [0, 1] scales every share; 0 keeps every light here (the caller's stochastic
// band, where the ray is a 1-spp lobe sample and a light it misses arrives as
// grain; a moving mesh, whose reflection history is of other normals; a
// curved surface, where one ray's image breaks into patches).
vec3 emissiveSpecNEE(vec3 P, vec3 N, vec3 V, float NdotV, vec3 F0,
                     float roughness, bool doShadows, float rayShareScale, out uvec2 rayShare) {
    rayShare = uvec2(0u);
    if (kSceneBare != 0u || pc.emissiveCount == 0u || pc.emissiveTotalPower <= 0.0) return vec3(0.0);
    const vec3   shadowOrig = P + N * SHADOW_EPS;
    // emissiveNEE's pick, by the lobe (emissive_lights.glsl)
    const float a2 = max(ggxAlpha2(roughness), 1e-6);
    EmPick pick = emPickBuild(P, N, V, a2, dot(F0, vec3(0.2126, 0.7152, 0.0722)),
                              kEmSpecSamples, emSpecReach(a2, NdotV));
    const vec3 shift = emPickShift(1u);
    if (rayShareScale > 0.0) rayShare = emSpecRayShares(gEmPickPlan, P, roughness, rayShareScale, pick.points > 0);
    vec3 sum = vec3(0.0);
    for (int s = 0; s < pick.count; ++s) {
        EmSample es;
        if (!emPickSample(pick, s, P, shift, es)) continue;
        // What the reflection ray does not draw of this sample's light. A light
        // the ray draws whole costs no BRDF and no shadow ray here.
        const float keep = es.light != kEmNoLight ? 1.0 - emRayShareOf(rayShare, es.light) : 1.0;
        if (keep <= 0.0) continue;
        const vec3  L     = es.L;
        const float NdotL = dot(N, L);
        if (NdotL <= 0.01) continue;
        // GGX spec toward the emitter sample — BRDF eval BEFORE the shadow ray:
        // most samples sit outside the lobe (D≈0), so their ray is skipped and
        // the per-pixel cost concentrates on the few in-lobe samples.
        const vec3  H     = normalize(V + L);
        const float NdotH = max(dot(N, H), 0.0);
        const vec3  F     = fresnelSchlick(max(dot(V, H), 0.0), F0);
        const float D     = distGGX(NdotH, roughness);
        const float G     = smithG1(NdotV, a2) * smithG1(NdotL, a2);
        vec3 c = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4) * NdotL * es.Le * es.gw;
        const float lum = max(max(c.r, c.g), c.b);
        if (lum <= 1e-4) continue;// outside the lobe → skip the shadow ray
        if (lum > pc.fireflyClamp) c *= pc.fireflyClamp / lum;
        if (doShadows) {
            // emissiveNEE's query (decals/glass don't block), stopped as well by the side a
            // lamp glows with if the points are drawn for each pixel (emitterRayStops).
            const vec3  toLs  = es.lp - shadowOrig;
            const float dists = length(toLs);
            const float tMax  = dists - es.backoff - 1e-2;
            if (tMax > 1e-3) {
                rayQueryEXT rq;
                rayQueryInitializeEXT(rq, topAS, gl_RayFlagsTerminateOnFirstHitEXT,
                                      litShadowMask(), shadowOrig, 1e-3, toLs / max(dists, 1e-6), tMax);
                while (rayQueryProceedEXT(rq)) {
                    if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
                        const int side = kRR ? (rayQueryGetIntersectionFrontFaceEXT(rq, false) ? 0 : 1) : -1;
                        if (emitterRayStops(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false), side))
                            rayQueryConfirmIntersectionEXT(rq);
                    }
                }
                if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT)
                    continue;
                if (gLitPicture && standInVis(shadowOrig, toLs / max(dists, 1e-6), tMax) <= 0.0) continue;
            }
        }
        sum += c * (es.w * keep);
    }
    return sum;
}

// The primary pixel's rayShareScale for emissiveSpecNEE: how much of each
// light's specular the deterministic mirror ray takes over. Only in the
// deterministic band (roughness < kReflStochastic), only on a mesh that is not
// moving (its own ids texel), and only on a flat surface: flat below a normal
// step of 0.003 rad per pixel (a curvature radius over ~450 px), none from
// 0.006. The band edge stays the trace's own cut: a ramp from 0.20 gave a
// roughness-0.22 floor a third of its light back as strata blobs, and the flat
// gate is what keeps the cut off curved tubes, where single pixels the
// specular AA pushed over 0.25 fell back to the strata inside the ray's image,
// as holes.
float emSpecRayShareScale(float roughness, float specAaKernelSq, float kReflStochastic, int msSampleIdx, ivec2 px) {
    const uint  selfFlagsZ = (msSampleIdx >= 0) ? texelFetch(gbufIdsMS, px, msSampleIdx).z
                                                : texelFetch(gbufIdsTex, px, 0).z;
    const float flatT = 1.0 - smoothstep(1e-5, 4e-5, specAaKernelSq);
    return (roughness < kReflStochastic && !ifMoving(selfFlagsZ)) ? flatT : 0.0;
}
