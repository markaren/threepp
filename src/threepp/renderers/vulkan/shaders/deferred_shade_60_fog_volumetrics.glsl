// Split from deferred_shade.comp: volumetric spot-light beam scattering,
// directional-light volumetric scattering (god rays), the Henyey-Greenstein
// phase (hg_phase.glsl), scene fog (Beer-Lambert), sky aerial perspective,
// procedural star field, and the fogged sky/background colour helper.

// ── Volumetric SPOT-light beams (single scattering, ray-marched) ─────────────
// In-scattered radiance along [ro, ro+rd·tMax] from every spot light — the
// lighthouse-beam / searchlight look. The march window is the ray∩sphere
// (light, range) segment: any in-cone point lies within `range` of the light,
// and a ray-sphere clip is unconditionally robust where exact cone-interval
// logic (two nappes, axis slab) is fiddly; the per-step cone smoothstep then
// carves the actual beam shape. ONE jittered march per pixel per frame (PCG,
// frame-keyed) → TAA averages the stratification to smooth. No shadow rays
// through the medium — open-air beams are rarely occluded and this keeps the
// pass pure ALU. The base surface is NOT extinction-attenuated (σ is haze-thin;
// attenuating would wash the whole scene for a localized effect) — the term is
// purely additive in-scatter. Skipped entirely when pc.volDensity == 0.
#include "hg_phase.glsl"

// ── Scene fog (deferred) ─────────────────────────────────────────────────────
// Beer-Lambert extinction toward the fog colour over the PRIMARY distance —
// an approximation of true volumetric scattering (a full path-traced solution
// would also fog reflected/refracted sub-paths; here only the camera→surface leg is
// fogged). Sky pixels stay unfogged (three.js background semantics). The
// fogged path is clipped to y < waterSurfaceY, so the underwater medium ends
// exactly at the wave surface.
float fogPathLength(vec3 a, vec3 b) {
    const float full = distance(a, b);
    if (fog.waterSurfaceY > 1e29) return full;
    const float ya = a.y - fog.waterSurfaceY;
    const float yb = b.y - fog.waterSurfaceY;
    if (ya >= 0.0 && yb >= 0.0) return 0.0;       // segment entirely above the medium
    if (ya < 0.0 && yb < 0.0) return full;        // entirely inside
    const float t = ya / (ya - yb);               // surface crossing
    return (ya < 0.0) ? full * t : full * (1.0 - t);
}
// ── Heterogeneous height-fog surface extinction (setHeightFog) ───────────────
// Closed-form exponential-height-fog optical depth along [a,b] (ignores the
// noise modulation — a smooth mean is exactly what the FAR remainder wants).
// Clipped at the waterline, so the air medium does not fill the water column
// on top of the murk. deferred_filter_common.glsl's recombine extinction calls
// the same function: if the two differed, the GI/reflection recombine would
// carry an extinction the shade never applied and glow through the murk.
#include "height_fog.glsl"
// The base height of a leg ending at p: clouds.hfBaseY, displaced by the fog-top
// noise when HeightFogSettings::topNoise is set.
float heightFogBaseYAt(vec3 p) {
    return heightFogDisplacedBaseY(p, clouds.hfBaseY, fog.hfTopNoise, fog.hfTopInvScale, fog.hfTopOffset);
}
float heightFogOpticalDepth(vec3 a, vec3 b) {
    return heightFogLegOpticalDepth(a, b, clouds.hfDensity, clouds.hfFalloff,
                                    heightFogBaseYAt(b), clouds.hfAir, fog.waterSurfaceY);
}
// The share of the sky that lights the air along a leg: 1 in the open, 0 in a closed
// room, between them in a doorway or under trees. The sky and the ambient lights have
// no shadow rays, so without it a room without a window filled with sky-lit haze.
// Measured by the probes (probeAirOpen), which a renderer without ray tracing does not
// have: 1 there. The path tracer traces it (airSkyVisibility).
//
// The camera's leg ro -> hit, of optical depth od: the froxel LUT's mean over its first
// kFroxelZMax metres, and open sky beyond them.
float airSkyOpenCam(vec2 fuv, vec3 ro, vec3 hit, float od) {
    const float z = dot(hit - cam.viewInverse[3].xyz, cam.camAux.yzw);
    const float a = froxelAirOpen(fuv, z);
    if (z <= kFroxelZMax || a >= 1.0) return a;
    const float odNear = heightFogOpticalDepth(ro, mix(ro, hit, kFroxelZMax / z));
    return mix(1.0, a, clamp((1.0 - exp(-odNear)) / max(1.0 - exp(-od), 1e-6), 0.0, 1.0));
}
// Any other leg a -> b: one lookup, at the point with half of what the leg scatters
// to a on either side of it. Density times transmittance is taken as the exponential
// e^(-lam t / len) through its values at the two ends, as volumetricDirScatter takes it.
float airSkyOpen(vec3 a, vec3 b, float od) {
    if (PROBE_GRID_OFF || od < 1e-3) return 1.0;
    const vec3  up  = (dot(fog.worldUp, fog.worldUp) > 1e-6) ? normalize(fog.worldUp) : vec3(0.0, 1.0, 0.0);
    const float dH  = max(b.y - heightFogBaseYAt(b), 0.0) - max(a.y - heightFogBaseYAt(a), 0.0);
    const float lam = clamp(od + dH / max(clouds.hfFalloff, 1e-3), -60.0, 60.0);// fp32 holds e^60
    const float t   = abs(lam) < 1e-3 ? 0.5 : -log(0.5 + 0.5 * exp(-lam)) / lam;
    return probeAirOpen(mix(a, b, t), up);
}
// Where a leg from `from` out to the sky ends for these: six optical depths out, as
// the path tracer looks (airSkyLegLength).
vec3 airSkyLegEnd(vec3 from, vec3 dir) {
    const float s = clouds.hfAir + clouds.hfDensity * exp(-max(from.y - clouds.hfBaseY, 0.0) / max(clouds.hfFalloff, 1e-3));
    return from + dir * min(6.0 / max(s, 1e-6), 1e5);
}
// Surface fog in heterogeneous mode: CLOSED-FORM height-fog extinction over the
// WHOLE camera→surface leg + the ambient/skylight in-scatter fade toward the haze.
//
// Extinction uses the analytic optical-depth integral (heightFogOpticalDepth), NOT
// the froxel LUT's .a transmittance. The froxel medium σ is height-fog ONLY (the
// same exponential profile this closed form integrates — mediumExtinction in
// cloud_density.glsl excludes clouds), so for a SMOOTH medium the two are
// identical; the closed form is used because it is exact at every distance and
// avoids the LUT's per-slice quantisation, which a THICK, near-uniform medium
// (scene.fog → the huge-falloff default profile) surfaced as a bright horizon
// band in an enclosed room. For the uniform default this is EXACTLY applySceneFog's
// Beer-Lambert, so scene.fog fades identically whether the froxels are on or not.
// The froxel LUT still carries the POINT-light glow in-scatter (the directional
// sun is a scale-independent per-pixel march — see volumetricDirScatter) — added
// SEPARATELY by the caller via froxelInscatter — so the near-field glow is
// unaffected. (Extinction drops the height fog's noise modulation, a smooth mean,
// which is exactly what an extinction wants; the sun march keeps that same mean.)
//
// Ambient in-scatter = medium ALBEDO × an ambient-light estimate (env mean + scene
// ambient), the SAME closed form A·fogLight·(1−T) applySceneFog uses, keyed on the
// whole-path transmittance T → exact over the WHOLE path with NO 512 m seam and
// disjoint from the froxel's direct-light term (no double count). fogLight + albedo
// mirror applySceneFog AND the froxel injector's medium convention, so distant
// terrain and the fogged sky (applySkyFog) converge to ONE haze. This is the
// camera's own leg: fuv is the pixel's place in the froxel LUT. Any other leg takes
// airLegFog below.
vec3 heteroFog(vec3 col, vec3 dir, float od, float open) {
    const float T  = exp(-od);
    const vec3 fogLight  = (lights.ambient + hazeSkyLight(dir)) * open;
    const vec3 medAlbedo = (fog.enabled > 0.5) ? fog.color : vec3(1.0);
    return col * T + medAlbedo * fogLight * (vec3(1.0) - T);
}
vec3 applyHeteroSurfaceFog(vec3 col, vec2 fuv, float viewDist, vec3 ro, vec3 hit) {
    const float od = heightFogOpticalDepth(ro, hit);
    return heteroFog(col, hit - ro, od, airSkyOpenCam(fuv, ro, hit, od));
}
// ── ParticleField dust over an arbitrary camera leg (plan §3.3, phase 2) ─────
//
// A PER-PIXEL march of the WORLD-ANCHORED r16f density volumes — not the
// froxel LUT. The first ship of this feature read the dust's transmittance
// out of the LUT's .a channel and both of that grid's resolutions showed:
// 128×72 across the screen pixelated a compact plume into ~15-px cells, and
// the view-anchored depth slices (~12.6% of distance) re-quantised the cloud
// every time the camera moved — VIEW-DEPENDENT dust, on the renderer whose
// entire sensor argument is that every consumer sees one world state. The
// volume itself is world-anchored and the march is along the world-space ray,
// so this form is view-independent by construction and resolves to the
// volume's own voxels, not the froxel grid's.
//
// Extinction is the marched optical depth (Beer-Lambert). In-scatter is the
// house closed form (ambient + env mean, unphased — applyHeteroSurfaceFog's
// convention) PLUS the directional sun with the medium's HG phase — the term
// volumetricDirScatter cannot supply, because its march is the height-fog
// σ profile and it early-outs entirely when scene fog is off. The sun's
// geometry and cloud shadow is read along the march every few dusty steps
// (not every step: a ray per step is a cost the plume scale does not need), so
// a canopy's dappling becomes shafts through the plume rather than a pattern
// printed on it — and the sun is SELF-shadowed by the medium itself
// (pdSurfaceLightTransmittance at each of a few stretches' centroids): the scene shadow
// map holds geometry only, density volumes never render into it, so without
// the medium's own light-leg transmittance a deep soot column was fully
// sunlit through its entire depth and read as white ash at any albedo.
//
// ── Point lights are marched here, not read out of the froxel LUT ────────────
// Routing them through froxelInscatter (clustered point-light in-scatter
// multiplied by the dust's own σ) breaks when the light sits inside a thin
// plume — which is the entire
// campfire geometry. The froxel grid is 128×72×64 and VIEW-anchored (10 px per
// cell laterally at 720p, depth slices ~12.6% of distance); its σ is sampled at
// ONE per-frame-jittered point per cell and converged by a temporal EMA whose
// history cap collapses to 2 frames as soon as the camera moves. Inside a plume
// the sub-cell σ variance is enormous, so during camera motion that estimator
// does not converge: the product σ·glow boils in cell-sized blocks GLUED TO THE
// SCREEN while the world slides underneath. Measured on the campfire (frozen
// effect, 22°/s orbit): the frame-to-frame difference over the smoke column
// carried 1.24× more variance when blocked on the froxel lattice than when
// blocked half a cell out of phase — structure locked to the grid — and
// dropping this term took that to 1.05× (i.e. gone).
//
// It is the SAME mechanism the header above evicted from the extinction path,
// arriving a second time through the in-scatter path. So the point-light glow
// is computed per step of THIS march instead, from the 8-cap LightsUbo set,
// with the same per-step terms the injector used (1 m-clamped inverse square,
// quartic range window, HG phase, light-leg extinction) — world-anchored by
// construction, at the volume's own resolution.
//
// The two media now partition cleanly, each sourcing its in-scatter in the
// representation that can actually resolve it: HEIGHT FOG (smooth, analytic,
// low-frequency) keeps the froxel grid; PARTICLE DUST (high-frequency, world-
// anchored) is marched. froxel_inject.comp drops σ_particles from its in-scatter
// SOURCE term to match, so nothing is counted twice — it keeps dust in the
// light-leg extinction, where a plume dimming a lamp behind it is correct and
// genuinely low-frequency.
//
// SPOT lights are skipped, as they are in the injector: a tight cone is the
// high-frequency case that already owns a dedicated per-pixel march
// (volumetricSpotScatter). That march integrates the height-fog/beam medium and
// not the dust, so a spot shining into a plume gets no dust glow — a v1 gap,
// recorded rather than papered over.
//
// ∫σ·e^(-τ) dt over the dust segment is accumulated as `wsum`; with dust the
// only extinction on that segment it equals 1 - T exactly, so the in-scatter
// needs no separate normalisation.
//
// Applied to EVERY leg the shade terminates: surfaces, water, and the sky
// background. Gated on flags bit 11 = "a ParticleField density volume is live
// this frame", so a scene without dust pays four compares and an early return.
//
// ── EMISSION (fire) — plans/particle-atmosphere.md F-A ───────────────────────
// A field with DensityRepr::emissiveIntensity > 0 adds an emitted-radiance term
// to the same march, per step and per emissive volume:
//
//     T   = mix(bottomK, topK, pow(heightFraction, falloff))
//     E  += intensity * blackbodyRGB(T) * sigma_i * e^(-tau) * dt
//
// (A SOLVED volume, ParticleField::GridSmoke, takes T from its own temperature
// volume instead of the ramp: pdEmissionAt in particle_density.glsl.)
//
// Emission scales with THAT VOLUME's own sigma because that is the physics —
// soot radiates in proportion to how much soot there is — and it is also what
// makes the flame's silhouette be the particle distribution rather than a
// billboard card: there is no flame texture anywhere in this renderer. The
// e^(-tau) factor is self-occlusion, so a deep flame's far side is dimmed by
// its own near side exactly as the in-scatter is. `heightFraction` is tt.y, the
// in-box normalised coordinate the loop already computes for the fetch.
//
// The whole emissive path sits behind `pd.counts.y != 0` — a uniform branch on
// "any bound volume is emissive" — so a dust-only scene executes the identical
// arithmetic it did before this term existed (the F0 checkpoint).
//
// ── THE MARCH GRID: DEPTH-INDEPENDENT, ~1 m STEPS, SPATIALLY DITHERED ────────
// Three rules, each answering a defect a capture showed:
//
//   1. The step grid is a function of the DENSITY BOXES alone — tMax does
//      not shape it. The first ship clipped the marched interval to scene
//      depth, which handed rays on either side of a depth edge DIFFERENT step
//      grids over the SAME plume: a sky ray (tMax 1e30) marched the full box
//      span while the ground ray beside it marched a truncated one, and the
//      two quantisations of one σ field disagree by a visible constant — a
//      hard seam tracing the horizon through every plume that straddled it.
//      The surface clip is per STEP instead (the slab straddling tMax
//      contributes its front fraction, later slabs nothing): that is the
//      physical clip, and it is continuous in tMax where reparameterising the
//      whole march was not.
//   2. The step count is the fixed 24 (32 emissive) of the first ship, RAISED
//      — never lowered — toward a ~1 m world-space step for long traversals,
//      capped at 64. A fixed count over a box-sized interval is a step length
//      that scales with the box: a yard-scale plume marched in ~4 m slabs and
//      showed them as shells, while a campfire keeps its sub-metre steps
//      through the base count, unchanged.
//   3. A per-PIXEL hash offset on the step phase — for EVERY march now, not
//      only emissive ones, since rule 2's cap still leaves metre-scale slabs
//      on a big plume. This is spatial dithering: a function of the pixel
//      coordinate ALONE, with no frame term anywhere, so a static scene still
//      renders the same bytes every frame and every run — unlike the pcg
//      jitter volumetricSpotScatter/volumetricDirScatter use, which are keyed
//      on pc.frame and are therefore off limits here (the phase-2 determinism
//      contract). TAA converges the dither exactly as it converges those
//      marches' jitter; without TAA it reads as fine stationary noise instead
//      of hard shells, which is the better failure.
vec3 applyParticleFog(vec3 col, vec3 ro, vec3 rd, float tMax) {
    gPdLegT = 1.0;// every early return below is a leg with no dust on it
    gPdLegAt = 1e30;
    if (!flagOn(2048u)) return col;
#ifdef PD_LINEAR
    const uint n = min(pd.counts.x, uint(kMaxDensityFields));
    if (n == 0u) return col;

    // Uniform branches, both of them: every pixel in the dispatch takes the
    // same side, so neither costs divergence.
    const bool emissive = pd.counts.y != 0u;
    const bool multi    = n > 1u;

    // Rule 2: a box's step is sized by ITS OWN voxel (pdBoxOnRay), not by a
    // fixed world scale and not by whatever else the ray crosses. A station
    // every dt metres through a field whose voxel is SMALLER than dt
    // point-samples a signal it cannot represent: the plume breaks into
    // salt-and-pepper static. Below Nyquist on the voxel grid, with the old 1 m
    // rule as a floor so a coarse volume never gets cheaper than it was. A
    // SOLVED volume (GridSmoke) keeps its detail at the voxel, so it may step
    // well below the dust floor and use more stations. The BOXES alone bound the
    // march — not tMax — so the stations are the same for every ray of a
    // pixel-neighbourhood whatever each one hit (rule 1).
    float enter[kMaxDensityFields], leave[kMaxDensityFields], asks[kMaxDensityFields];
    float t0 = 1e30, t1 = 0.0, dt0 = 1e30;// dt0: the step at t0
    int   stations = 0;
    const vec3 inv = 1.0 / rd;// ±inf on axis-parallel components is fine below
    for (uint i = 0u; i < n; ++i) {
        const PdBox b = pdBoxOnRay(i, ro, inv, 1e30, emissive ? 32 : 24, ivec2(192, 320), vec2(0.05, 0.012));
        enter[i] = b.enter;
        leave[i] = b.leave;
        asks[i]  = b.step;
        if (b.stations == 0) continue;
        stations += b.stations;
        dt0 = b.enter < t0 ? b.step : (b.enter == t0 ? min(dt0, b.step) : dt0);
        t0  = min(t0, b.enter);
        t1  = max(t1, b.leave);
    }
    if (t1 <= t0 || tMax <= t0) return col;// no overlap / all of it behind the hit
    const float longer = max(float(stations) / float(kPdStationBudget), 1.0);
    // Step phase: the per-pixel hash dither of rule 3, for every march.
    // pcgHash of the pixel coordinate only — NO pc.frame term, deliberately.
    uint seed = pcgHash(uint(gPixelCoord.x) * 7919u + pcgHash(uint(gPixelCoord.y) * 104729u));
    const float phase = rnd(seed);
    float tau = 0.0, wsum = 0.0;
    vec3  cen = vec3(0.0);
    vec3  emis = vec3(0.0);// sum of intensity * blackbody * sigma_i * e^-tau * dt
    vec3  albW = vec3(0.0);// sigma-weighted albedo, already carrying the w weight
    float gW   = 0.0;      // sigma-weighted HG g, same weighting
    vec3  pnt  = vec3(0.0);// point-light in-scatter, ALREADY albedo-multiplied
    // The sun is evaluated at kSunDepths places along the ray, not at the one
    // centroid of all of it: the march is cut into that many equal stretches
    // and each keeps its own weight and centroid. One centroid for a ray that
    // crosses a sunlit plume and then a shaded one lands in whichever weighs
    // more, and the choice flips from pixel to pixel: seen from the side, four
    // plumes one behind another were ribbons of full sun on full shade. A
    // stretch with no dust in it costs nothing.
    // THE SUN'S GEOMETRY SHADOW (and the cloud layer's) is read along the
    // march itself: every kSunVisStride-th step that has dust, held over the
    // steps between, each step weighting it by its own in-scatter weight, so a
    // stretch carries the mean of that shadow over its dust (segV / segW). Read
    // once at a centroid, a sharp shadow was printed on the plume as on a
    // surface: under a pine canopy the needles' dappling covered the smoke as a
    // crumpled foil. Read through the dust's depth it is that shadow's integral
    // along the ray, the shafts a sunlit smoke shows. Fixed steps, the same for
    // every pixel but rule 3's phase: no noise is added, and no frame term.
    // About kSunVisReads reads on a ray dusty all the way, fewer on a thin
    // wisp, none where there is no dust. The first directional light only (the
    // sun); any other keeps one read at each stretch's centroid.
    const int kSunDepths = 8;
    const int kSunVisReads = 24;
    const int kSunVisStride = max(int(float(stations) / longer) / kSunVisReads, 1);
    const float sunRun = float(kSunDepths) / (t1 - t0);// the stretches are equal lengths of the whole march
    float segW[kSunDepths];
    vec3  segC[kSunDepths];
    float segV[kSunDepths];
    for (int g = 0; g < kSunDepths; ++g) { segW[g] = 0.0; segC[g] = vec3(0.0); segV[g] = 0.0; }
    const bool sunVisMarched = lights.dirCount > 0u;
    const vec3 L0 = sunVisMarched ? normalize(lights.dirLights[0].direction) : vec3(0.0, 1.0, 0.0);
    float vis0 = 1.0;               // the sun's visibility at the last read
    int   vis0Age = kSunVisStride;  // dusty steps since it
    // One volume is its box's `stations` equal steps. With several the march goes
    // stretch by stretch: from one box face to the next, at the finest step of
    // the boxes it is in there, and ends at t1.
    float next = t0, face = t0, here = dt0;// the coming station's start; the stretch's end and step
    const float hair = 1e-5 * (t1 - t0);   // two faces this close are one
    const int last = multi ? kPdStationBudget + 64 : stations;
    for (int s = 0; s < last; ++s) {
        if (multi && next >= face - hair) {
            if (next >= t1 - hair) break;
            face = t1;
            here = 1e30;
            for (uint i = 0u; i < n; ++i) {
                const bool ahead  = enter[i] > next + hair;
                const bool inside = !ahead && leave[i] > next + hair;
                face = min(face, ahead ? enter[i] : (inside ? leave[i] : t1));
                here = min(here, inside ? asks[i] : 1e30);
            }
            if (here >= 1e30) {// between boxes: straight to the next
                next = face;
                face = next;
                continue;
            }
            here *= longer;
        }
        const float slab0 = multi ? next : t0 + float(s) * dt0;
        const float dt    = multi ? min(here, face - slab0) : dt0;
        next = slab0 + dt;
        // Rule 1's surface clip: the slab straddling tMax contributes its
        // front fraction, everything behind the hit contributes nothing. The
        // grid stations themselves never move with tMax.
        const float ds = min(dt, tMax - slab0);
        if (ds <= 0.0) break;
        const float t = slab0 + phase * ds;
        const vec3  x = ro + rd * t;
        float sig = 0.0;
        vec3  albStep = vec3(0.0);
        float gStep   = 0.0;
        vec3  emStep  = vec3(0.0);
        for (uint i = 0u; i < n; ++i) {
            const vec3 tt = (x - pd.boxMin[i].xyz) * pd.boxInvSize[i].xyz;
            // Skip, don't clamp: CLAMP_TO_EDGE would smear each face's voxels
            // over everything outside the box.
            if (any(lessThan(tt, vec3(0.0))) || any(greaterThan(tt, vec3(1.0)))) continue;
            // Feathered to zero at the box's faces, a grid smoke's solid floor
            // excepted (density_feather.glsl).
            const float si = texture(particleDensityLinTex[i], tt).r
                           * pdEdgeFeather(tt, pd.boxInvSize[i].w > 1.5);
            sig += si;
            if (multi) {
                albStep += pd.albedoAniso[i].rgb * si;
                gStep   += pd.albedoAniso[i].a * si;
            }
            // Blackbody ramp over the height fraction inside THIS volume's
            // box, or a solved volume's own temperature. The expression itself
            // lives in particle_density.glsl so that the reflected-leg march
            // (pdEmissiveLeg) cannot drift away from it — ONE emission model,
            // called twice.
            if (emissive && pd.emission[i].x > 0.0) emStep += pdEmissionAt(i, tt, si);
        }
        if (sig <= 0.0) continue;
        const float tr = exp(-tau);
        // The step's own length as its extinction leaves it, (1 - e^(-sig*ds)) / sig: what it scatters and emits then
        // does not depend on how the ray was cut into steps. `ds` for a step too thin to measure the difference.
        const float od  = sig * ds;
        const float dsE = od > 1e-4 ? (1.0 - exp(-od)) / sig : ds;
        const float w   = sig * tr * dsE;
        tau  += od;
        wsum += w;
        cen  += w * x;
        const int g = min(multi ? int((slab0 - t0) * sunRun) : s * kSunDepths / stations, kSunDepths - 1);
        segW[g] += w;
        segC[g] += w * x;
        if (sunVisMarched) {
            if (vis0Age >= kSunVisStride) {
                vis0    = primarySunVis(0u, x, vec3(0.0), x, L0, false) * cloudShadowSample(x);
                vis0Age = 0;
            }
            ++vis0Age;
            segV[g] += w * vis0;
        }
        if (multi) {
            albW += albStep * (tr * dsE);
            gW   += gStep * (tr * dsE);
        }
        if (emissive) emis += emStep * (tr * dsE);
        // ── Point-light glow, per step ──────────────────────────────────────
        // Unlike the sun, a point light's geometry changes ALONG the ray
        // (direction turns, inverse square falls off), so it cannot be factored
        // out to the one centroid evaluation the sun gets — it has to be inside
        // the loop. Uniform branch: pointCount is the same for every pixel.
        if (lights.pointCount > 0u) {
            // The LOCAL mixture params here, not the ray-averaged medAlbedo /
            // medG the sun and ambient use. The phase has to be evaluated per
            // step regardless (toL turns), so the albedo rides along on the
            // same divide, and a warm flame overlapping a grey smoke column
            // then tints its own share of the glow instead of the ray's mean.
            const vec3  aL = multi ? albStep / sig : pd.albedoAniso[0].rgb;
            const float gL = multi ? gStep / sig : pd.albedoAniso[0].a;
            vec3 pl = vec3(0.0);
            for (uint i = 0u; i < lights.pointCount; ++i) {
                vec3        toL = lights.pointLights[i].position - x;
                const float d   = length(toL);
                if (d < 1e-3) continue;
                toL /= d;
                // The froxel injector's per-step terms verbatim, so moving the
                // light here changes WHERE the glow is resolved and not what it
                // is: 1 m-clamped inverse square (no firefly at the source),
                // the same quartic range window the surface path applies, HG
                // phase, and the light-leg transmittance. That last one uses
                // the LOCAL dust sigma over the whole leg — the injector's own
                // homogeneous-at-x approximation, and a good one here because
                // a light inside a plume has a short leg.
                float atten = 1.0 / max(d * d, 1.0);
                const float range = (lights.pointLights[i].range > 0.0)
                                          ? lights.pointLights[i].range : 200.0;
                const float rt  = d / range;
                const float r4  = rt * rt * rt * rt;
                const float wnd = max(1.0 - r4, 0.0);
                atten *= wnd * wnd;
                pl += lights.pointLights[i].color
                    * (atten * hgPhase(dot(toL, rd), gL) * exp(-sig * d));
            }
            // w is sigma * e^-tau * dt — the same weight the ambient/sun term
            // integrates, so the point glow is scattered by this step's dust
            // and self-occluded by the dust in front of it, consistently.
            pnt += pl * aL * w;
        }
        if (tau > 8.0) break;// e^-8: nothing behind this survives
    }
    if (wsum <= 0.0) return col;
    cen /= wsum;

    // The medium's own single-scatter albedo and phase (DensityRepr::albedo /
    // anisotropy), not the FogUbo's — a dust field can be present with no scene
    // fog at all. With ONE volume bound they are that field's values verbatim,
    // which is the pre-F0 expression bit for bit; with several they are the
    // sigma-weighted mixture along this ray, so a warm fire and a grey smoke
    // column each tint their own share of the in-scatter.
    vec3  medAlbedo = pd.albedoAniso[0].rgb;
    float medG      = pd.albedoAniso[0].a;
    if (multi) {
        medAlbedo = albW / wsum;
        medG      = gW / wsum;
    }

    vec3 sun = vec3(0.0);
    for (uint i = 0u; i < lights.dirCount; ++i) {
        const vec3 L = normalize(lights.dirLights[i].direction);
        // Three occluders on the sun's leg, disjoint by construction:
        // shadowVis is GEOMETRY (the RT scene — the medium is not in it),
        // cloudShadowSample is the cloud layer overhead, and
        // pdSurfaceLightTransmittance is the medium ITSELF — Beer-Lambert through
        // the density mirrors from the centroid toward the sun, the term
        // that makes a soot column's shaded side actually dark.
        // MULTIPLE SCATTERING, as a second, slower-dying octave of the same
        // leg. Beer-Lambert alone is single scattering: light that is scattered
        // out of the sun's leg is lost. In a medium that scatters nearly all it
        // meets (fog, cloud, steam) it is not lost, it arrives by another road,
        // and the shaded side of a fog bank is grey-white, where single
        // scattering left it lit by the sky alone: blue, with white only on the
        // sunward rims. The octave is the leg at a quarter of its optical depth
        // (T^0.25), without the phase function's forward peak (many scatterings
        // forget the direction), weighted by the albedo's fourth power: 0.65
        // for white fog, 0.03 for 0.45 grey dust, nothing for soot.
        const float a1 = dot(medAlbedo, vec3(1.0 / 3.0));
        const float ms = 0.7 * a1 * a1 * a1 * a1 * (1.0 / (4.0 * 3.14159265));
        const float ph = hgPhase(dot(L, rd), medG);
        float lit = 0.0;// the weighted mean over the stretches of what reaches each from the sun
        for (int g = 0; g < kSunDepths; ++g) {
            if (segW[g] <= 0.0) continue;
            // The medium's own shadow is smooth and stays at the stretch's
            // centroid; the sun's geometry and cloud shadow is the stretch's
            // marched mean (above), another light's one read at the centroid.
            const vec3  c    = segC[g] / segW[g];
            const float Tsun = pdSurfaceLightTransmittance(c, L);
            const float vis  = i == 0u ? segV[g] / segW[g]
                                       : primarySunVis(i, c, vec3(0.0), c, L, false) * cloudShadowSample(c);
            lit += segW[g] * vis * max(ph * Tsun, ms * pow(Tsun, 0.25));
        }
        sun += lights.dirLights[i].color * (lit / wsum);
    }
    const vec3 amb = lights.ambient
                   + sampleEnvAirLod(vec3(0.0, 1.0, 0.0), float(max(pc.envMipCount, 1u) - 1u));
    // ── EVERYTHING THIS MEDIUM ADDS IS STILL BEHIND THE AIR ─────────────────
    // The invariant: radiance a medium adds to the frame must be attenuated by
    // every medium between it and the camera. The caller has already fogged
    // `col` (applyHeteroSurfaceFog / applySceneFog, then applyMurk) and the
    // extinction of that background by this dust is the `col * exp(-tau)` term
    // — but the dust's OWN radiance, the three terms after it, was added raw.
    // A plume 70 m away therefore composited as if it were at the lens: a small
    // crisp wisp sitting in front of the murk, visibly less attenuated than the
    // trees at its own depth. That is the third appearance of the
    // media-don't-compose class (F4 defect 2 was the same symptom on the legacy
    // sprite path against the snow haze), and this is its deferred-path twin.
    //
    // NO DOUBLE COUNT — the F1 rule holds, extinction and in-scatter keep
    // separate owners. This multiplies the dust's added radiance by the air's
    // TRANSMITTANCE only; it does not re-add one photon of air in-scatter,
    // which the caller already composited. The expression mirrors the surface
    // path's own choice of medium (hetero height fog when the froxels are
    // active, the vestigial homogeneous fog otherwise) so a plume and the tree
    // behind it fade through the same profile, and with no air medium bound
    // every factor is exactly 1 and the return is textually the pre-fix one.
    //
    // At the centroid, not per step. `cen` is the sigma-weighted centroid the
    // march already computed and already uses for the sun's shadow ray and the
    // cloud-shadow sample, so this reuses that approximation rather than
    // inventing a second one: the air's optical depth varies by well under a
    // percent across a ten-metre plume seventy metres out, while a per-step
    // form would put two exps and a distance() inside the march loop.
    //
    // The other half: attenuating only the added term turns a plume in thick
    // fog into a dark hole. `col` arrives carrying the air's in-scatter over
    // the whole leg, and `col · e^-tau` extinguishes all of it — including the
    // share scattered between the camera and the plume, which is in front of
    // the plume and which the plume therefore cannot occlude. In thin fog that
    // share is nothing; at --mist 0.010 it is most of the pixel. Fixing one
    // without the other swaps a plume that would not fade for a black smudge.
    //
    // The split is exact and costs one lerp. With I the air's in-scatter
    // radiance and T its transmittance to the plume, the caller handed us
    //     col = colSurf·T_hit + I·(1 − T_hit),
    // and the composition we want is
    //     colSurf·T_hit·e^-tau + I·(T_cen − T_hit)·e^-tau + I·(1 − T_cen) + add·T_cen,
    // which reduces, substituting col, to
    //     col·e^-tau + I·(1 − T_cen)·(1 − e^-tau) + add·T_cen.
    // So: put back the near-side haze the dust wrongly ate, in proportion to how
    // much it ate. I and T are built from the SAME expressions the surface path
    // used (hetero height fog when the froxels are active, else the vestigial
    // homogeneous fog, then murk), so plume and background fade through one
    // profile; `amb` above is already applyHeteroSurfaceFog's `fogLight` term
    // for term, so it is reused rather than sampled a second time.
    vec3 trAir = vec3(1.0);
    vec3 airIn = vec3(0.0);// I·(1 − T), summed per medium
    const vec3 ambAir = lights.ambient + hazeSkyLight(rd);// the air's light, as the surface path's fogLight
    if (clouds.heteroActive > 0.5) {
        const float od = heightFogOpticalDepth(ro, cen);
        const vec3  T  = vec3(exp(-od));
        // On the camera's leg; a reflected one takes the open sky's (each probe lookup
        // site costs the driver's compile, and this function has five callers).
        const float open = all(equal(ro, gPrimaryOrigin))
                         ? airSkyOpenCam((vec2(gPixelCoord) + 0.5) / vec2(float(pc.width), float(pc.height)), ro, cen, od)
                         : 1.0;
        airIn += ((fog.enabled > 0.5) ? fog.color : vec3(1.0)) * ambAir * open * (vec3(1.0) - T);
        trAir *= T;
    } else if (fog.enabled > 0.5) {
        const vec3 T = exp(-fog.sigmaT * fogPathLength(ro, cen));
        airIn += fog.color * ambAir * (vec3(1.0) - T);
        trAir *= T;
    }
    if (fog.murkDensity > 0.0) {
        const vec3 T = exp(-fog.murkSigma * fogPathLength(ro, cen));
        airIn += fog.murkColor * amb * (vec3(1.0) - T);
        trAir *= T;
    }
    // With NO air medium bound both are identity (trAir 1, airIn 0) and the
    // return below is the pre-fix expression textually, not merely equivalently.
    //
    // Approximation left standing, and named: with air fog AND murk both live
    // the two in-scatter shares are summed rather than nested, so the air's
    // share misses the murk's transmittance factor. Murk is clipped to the
    // below-waterline leg, so this is exact for every camera above water — the
    // fjord's case, and the reported one.
    const float trDust = exp(-tau);
    gPdLegT = trDust;
    gPdLegAt = dot(cen - ro, rd);

    // Emission is ADDED, not scattered: it is radiance the medium produced, so
    // it neither multiplies by the albedo (that is the fraction of INCIDENT
    // light re-emitted) nor attenuates the background any further than tau
    // already did. `pnt` is already albedo-weighted and already carries its own
    // per-step w, so it is added rather than folded into the wsum product.
    return col * trDust
         + airIn * (1.0 - trDust)
         + (medAlbedo * (amb + sun) * wsum + emis + pnt) * trAir;
#else
    return col;
#endif
}

vec3 applySceneFog(vec3 col, vec3 ro, vec3 hit);
vec3 applyMurk(vec3 col, vec3 ro, vec3 hit);
// A surface's camera leg: the air medium (heterogeneous or the vestigial homogeneous
// path) and then the underwater murk on its submerged part. Each is affine in col.
vec3 surfaceLegFog(vec3 col, vec2 fuv, float dist, vec3 ro, vec3 hit) {
    return applyMurk((clouds.heteroActive > 0.5) ? applyHeteroSurfaceFog(col, fuv, dist, ro, hit)
                                                 : applySceneFog(col, ro, hit), ro, hit);
}

vec3 applySceneFog(vec3 col, vec3 ro, vec3 hit) {
    if (fog.enabled < 0.5) return col;
    const float d = fogPathLength(ro, hit);
    if (d <= 0.0) return col;
    const vec3 tr = exp(-fog.sigmaT * d);
    // In-scatter = fog ALBEDO × an ambient-light estimate (env mean + scene
    // ambient). The fog colour is a single-scattering albedo in this engine
    // (a full volumetric NEE solution would light the medium directly)
    // — mixing toward it directly,
    // three.js-style, makes fog GLOW in dark scenes (a black Cornell room
    // washed out to white). Spot-light in-scatter is added separately by the
    // fog-driven volumetricSpotScatter march (the god rays).
    const vec3 fogLight = lights.ambient + hazeSkyLight(hit - ro);
    return col * tr + fog.color * fogLight * (vec3(1.0) - tr);
}
// ── Underwater murk (setUnderwaterMurk) ──────────────────────────────────────
// A SEPARATE homogeneous medium clipped to the BELOW-waterSurfaceY portion of the
// camera→surface leg — the water body's own absorption/tint, DECOUPLED from the
// air fog (scene.fog) in Phase 2 so a scene can hold clear air above the waterline
// and murk below (the fjord). Beer-Lambert extinction toward the murk colour with
// the same ambient in-scatter applySceneFog uses. Applied AFTER the air-fog
// surface dispatch: air fog and murk own DISJOINT leg portions in the common
// camera-above-water case (fogPathLength returns 0 above the surface), so there is
// no double count; a fully-submerged leg would get both, an accepted approximation.
// murkDensity == 0 → exact no-op (byte-identical when murk is off).
//
// The extinction is PER CHANNEL (fog.murkSigma). With one scalar a surface seen
// through the water was dimmed and kept its hue at any distance: a yellow hull
// 3 m down, seen from the air, read as a pale yellow hull lying at the surface.
// The in-scatter term is untouched, so the colour the leg saturates to is still
// murkColor * fogLight * grade whatever the three extinctions are; only how fast
// each channel gets there differs. The scalar setUnderwaterMurk uploads the same
// value three times, and this is then the expression it was.
vec3 applyMurk(vec3 col, vec3 ro, vec3 hit) {
    if (fog.murkDensity <= 0.0) return col;
    const float d = fogPathLength(ro, hit);// clipped to y < waterSurfaceY
    if (d <= 0.0) return col;
    const vec3  tr = exp(-fog.murkSigma * d);
    const vec3  fogLight = lights.ambient
                         + sampleEnvAirLod(vec3(0.0, 1.0, 0.0), float(max(pc.envMipCount, 1u) - 1u));
    // The in-scatter must be graded by view ELEVATION exactly as applyMurkSky
    // grades the saturated limit (1.55 looking up, 1.0 at the horizon, 0.30
    // looking down): a lit column is fed from above, so a downward leg sees
    // less scattered light than a horizontal one. Before this the finite leg
    // used the ungraded value while the miss beyond the probe range used the
    // graded one, so a seabed that slopes away crossed a 3.3x step in the
    // water colour exactly along the depth isoline where the bottom probe ran
    // out (netpen --terrain, top-down, 2026-09-05), and every seabed edge
    // against open water carried the same step. With the grade shared, hit
    // and miss meet at murkColor * fogLight * grade as tr -> 0. Byte-identical
    // for scenes without a murk (the early return above).
    const vec3  up = (dot(fog.worldUp, fog.worldUp) > 1e-6) ? normalize(fog.worldUp) : vec3(0.0, 1.0, 0.0);
    const vec3  legDir = hit - ro;
    const float elev = (dot(legDir, legDir) > 1e-8) ? clamp(dot(normalize(legDir), up), -1.0, 1.0) : 0.0;
    const float grade = (elev >= 0.0) ? mix(1.0, 1.55, elev) : mix(1.0, 0.30, -elev);
    return col * tr + fog.murkColor * fogLight * grade * (vec3(1.0) - tr);
}
// ── Submerged camera: the two gates every underwater path is behind ──────────
// murkLive() = the water body exists as a medium at all (a density AND a clip
// plane). camUnderwater() = the medium this PIXEL looks out through.
//
// The test point is the near-plane point (gNearPointY), NOT the eye, because the
// thing that decides which medium a pixel sees is where its ray crosses the
// camera's front element — a dome port. Those points span only ±(near-plane
// radius) ≈ 5 cm around the eye, so a camera further than that from the surface
// has every one of them on the same side and this reads exactly as the shared-eye
// test did: the half-and-half frame is confined to the waterline zone BY
// CONSTRUCTION, and no other shot can shift by a pixel. Inside the zone the frame
// splits along the line — sky and topsides above it, murk and keel below — which
// is the whole of the waterline shot.
//
// The gate feeds ONLY medium selection: the sky/env-miss swap, shadeWater's
// from-below branch, and the meniscus. Ray origins, fog legs and view vectors
// stay on gPrimaryOrigin (the eye under a perspective camera) — bending those
// per pixel would fan the primary rays out of a disc instead of a point.
//
// Both are false for every scene that never calls setUnderwaterMurk /
// setFogWaterSurfaceY, which is what keeps the above-water render byte-identical.
bool murkLive()      { return fog.murkDensity > 0.0 && fog.waterSurfaceY < 1e29; }
bool camUnderwater() { return murkLive() && gNearPointY < fog.waterSurfaceY; }

// The split running THROUGH the port: this pixel looks out of the wet half of
// the glass while the eye itself is still in the air. Only reachable inside the
// waterline zone, and the one place the near-point model and the ray the engine
// actually traces disagree — the ray comes down onto the surface from ABOVE and
// hits it from the dry side, while the pixel must show what is under it. Where
// that matters (which side of the surface the reflection belongs on) the medium
// wins, not the eye. Always false for a camera clear of the waterline.
bool camPortWetDryEye() { return camUnderwater() && gPrimaryOrigin.y >= fog.waterSurfaceY; }

// Snell's ratio for a flat air/water interface, as GLSL refract() wants it
// (eta = n_incident / n_transmitted). Used to bend the SUN into the water; the
// water→air direction (shadeWater's Snell window) is its reciprocal, which is
// pm.ior, so that path reads the material instead of this constant.
const float kMurkEtaAirWater = 1.0 / 1.333;
// Shaft phase when no air fog is bound to inherit an anisotropy from. Water is
// strongly forward-scattering; this is the low end of measured ocean g.
const float kMurkShaftG = 0.65;
// Caustic proxy: how hard the surface pattern bites the shafts (0 = flat shafts,
// 1 = full contrast), the height→contrast scale that turns the fine cascade's
// centimetric relief into filaments, and the peak of a focus. Look knobs, not
// physics — a real caustic is a focusing determinant, this is a crest proxy.
const float kMurkCausticBite  = 0.9;
const float kMurkCausticScale = 9.0;
const float kMurkCausticPeak  = 2.6;
// The net on SURFACES is not that proxy: murkSunCaustic, below, works out how the
// water gathers the sun's light.
const float kCausticScale = 0.020;// of the light's way through the water: waves shorter than about four of these have
                                  // focused and spread again before they reach the bed, and are averaged away
const float kCausticFine  = 0.025;// m: ... and the least of that
const float kCausticSun   = 0.14; // the light's own width, and what it leaves of a focus: at most 1 / this
const float kCausticPeak  = 4.0;
const float kRiverNetPeak = 6.0;  // the same for a river, whose rays are counted
const float kCausticFade  = 14.0; // m: scattering along the way washes the net out over this depth
// Shaft gain. NOT a fudge for the single-scatter integral, which is complete:
// applyMurk's ambient in-scatter is keyed on the env MEAN, and that mean already
// contains the sun disc, so the flat murk arrives carrying a share of the very
// light this march resolves into structure. Until the two are split (a murk that
// takes a sunless ambient) the shafts need the head-room to read against it.
// 1.5 is where the two checkpoint views agree: below it the horizontal view has
// no shafts to speak of, above it the near-surface band floods and Snell's
// window loses its edge against the murk.
const float kMurkShaftGain = 1.5;

// ── Underwater env-miss background — the endless blue ────────────────────────
// A submerged camera that misses every surface is NOT looking at the sky: its
// ray runs out through an unbounded water column, and that column's radiance is
// the t→∞ limit of applyMurk — murkColor · fogLight with the transmittance term
// gone. Direction only GRADES that limit, because the geometry above and below
// the camera differ: the column overhead is short and fed by the whole sky
// through the surface, the column underneath is fed by nothing. So a shallow
// up/down ramp plus one broad forward lobe around the REFRACTED sun (which
// sits far higher than the geometric sun — refraction compresses the entire sky
// into Snell's 97° window) is the whole model. The structure comes from
// murkSunScatter, added on top by the caller; this is only what it hangs on.
vec3 applyMurkSky(vec3 dir) {
    const vec3  up = (dot(fog.worldUp, fog.worldUp) > 1e-6) ? normalize(fog.worldUp) : vec3(0.0, 1.0, 0.0);
    const vec3  fogLight = lights.ambient
                         + sampleEnvAirLod(up, float(max(pc.envMipCount, 1u) - 1u));
    const float elev = clamp(dot(dir, up), -1.0, 1.0);
    // ANCHORED AT THE HORIZON, exactly 1.0 there — the same convergence rule
    // applySkyFog follows for air. A murk-saturated distant SURFACE fades to
    // murkColor·fogLight with no grade at all, so a ramp that read 0.87 at the
    // horizon drew a visible step along the far edge of every seabed against the
    // open water behind it. Only the two half-spaces are graded, away from that
    // shared value.
    const float grade = (elev >= 0.0) ? mix(1.0, 1.55, elev) : mix(1.0, 0.30, -elev);
    vec3 col = fog.murkColor * fogLight * grade;
    for (uint i = 0u; i < lights.dirCount; ++i) {
        const vec3 L = normalize(lights.dirLights[i].direction);
        if (dot(L, up) <= 0.02) continue;// sun at/below the horizon: no column to light
        const vec3 sd = refract(-L, up, kMurkEtaAirWater);
        if (dot(sd, sd) < 1e-6) continue;
        const float mu = max(dot(dir, -normalize(sd)), 0.0);
        col += fog.murkColor * lights.dirLights[i].color * (0.18 * pow(mu, 6.0));
    }
    return col;
}

// ── The meniscus — where the waterline crosses the port ──────────────────────
// A real half-and-half shot never has a razor edge: water climbs the glass in a
// wetting band a centimetre or so wide, and that band bends, brightens and
// tints whatever is behind it. Here it is a screen-space overlay keyed on the
// SAME signed distance the medium test uses (near-plane point vs the surface),
// which is what keeps the band welded to the split however the swell moves it.
//
// Not a blur: no neighbour taps, so it cannot smear or pull the two halves into
// each other. A lift, a mild desaturation, and a pull toward the murk's own
// in-scatter colour — the water rolling over the glass carries the colour of the
// water, and that colour is already in the frame right below the line.
//
// Half-width in METRES ON THE PORT. A ~50° lens with a 0.1 m near plane spans
// ~9 cm of port top to bottom, so 12 mm reads as a soft band around a fifth of
// the frame high — wide on paper, subtle on screen because the profile peaks
// only at the line itself.
const float kMeniscusWidth = 0.012;
const float kMeniscusLift  = 1.60;// brightness at the line
const float kMeniscusPull  = 0.35;// max blend toward the murk in-scatter colour
const float kMeniscusDesat = 0.25;// max pull toward luminance

// `tintScale` carries the ADDITIVE half of the band (the murk-colour pull) into
// whatever value domain the caller stores in: pre-exposure at the dispatch-A
// stores, and 0.0 at the dispatch-B accumulate, where the pull has already been
// added once for that pixel and only the multiplicative half may apply again.
vec3 applyMeniscus(vec3 col, float tintScale) {
    if (!murkLive()) return col;
    const float s = abs(gNearPointY - fog.waterSurfaceY);
    // EXACT no-op outside the band, which for a camera further than
    // kMeniscusWidth + the near-plane radius from the surface is every pixel of
    // the frame — the same construction that keeps camUnderwater() inert there.
    if (s >= kMeniscusWidth) return col;
    // SQUARED, so the band hugs the line instead of grading a fifth of the frame:
    // 12 mm is a quarter of a 50 mm half-height port, and a linear falloff over
    // that reads as a haze over the whole lower frame rather than a wet seam.
    const float w0 = 1.0 - smoothstep(0.0, kMeniscusWidth, s);
    const float w  = w0 * w0;
    const vec3  fogLight = lights.ambient
                         + sampleEnvAirLod(vec3(0.0, 1.0, 0.0), float(max(pc.envMipCount, 1u) - 1u));
    const float lum  = dot(col, vec3(0.2126, 0.7152, 0.0722));
    const vec3  band = mix(col, vec3(lum), kMeniscusDesat * w) * mix(1.0, kMeniscusLift, w);
    return mix(band, fog.murkColor * fogLight * tintScale, kMeniscusPull * w);
}

// ── Murk sun in-scatter — the shafts ─────────────────────────────────────────
// Single-scattering march of the sun through the water body, over the
// BELOW-waterSurfaceY portion of [0, tMax] only. Same skeleton as
// volumetricDirScatter (per-pixel jittered start, one RT shadow ray per step,
// HG phase, TAA converges the stratification), deliberately NOT a call into it:
// three things differ, and each of them is the reason the shafts read as water.
//
//  • THE SUN'S LEG IS THE WATER COLUMN, not the view ray. Its transmittance is
//    exp(-σ·depth/|sunDir·up|) with depth measured from the SURFACE, so shafts
//    fade with how deep they are, not with how far they are from the camera —
//    which is what puts the bright band just under the surface.
//  • THE SHADOW RAY FOLLOWS THE REFRACTED DIRECTION. A 48° sun enters the water
//    at 33°; casting the occlusion ray along the air direction puts a hull's
//    shadow the better part of a metre off at 3 m depth, and the shaft edges are
//    exactly where the eye reads that error.
//  • A CAUSTIC PROXY from the FFT fine cascade, sampled at the surface point the
//    step's light actually passed through (walk back up the sun's leg), is what
//    makes the shafts flicker and braid instead of being smooth cones. The
//    cascade evolves every frame, so the animation costs nothing extra. One tap
//    per step: a focusing measure (second differences of the surface) is the
//    physical quantity and five taps too many — crest height correlates well
//    enough with convergence for a proxy that a smoothstep sharpens anyway.
//
// Exact no-op with no murk, no clip plane, or no sun, so this costs a submerged
// scene only and nothing else.
//
// RUNNING WATER has a map of where the sun reaches its surface (river_net.comp), so a
// step's ray only looks for what stands in the water, up to the surface: under a wood
// each of them went through every crown on the sun's side. The map also has the light's
// way in the air as it is, steeper only from the surface down.
float riverSunIn(vec3 onWater, vec3 L);
vec3 murkSunScatter(vec3 ro, vec3 rd, float tMax, ivec2 px) {
    if (!murkLive() || lights.dirCount == 0u) return vec3(0.0);
    // Below-water portion of the leg. rd.y ≈ 0 is the degenerate horizontal ray:
    // it is wholly in or wholly out, decided by the origin.
    const float y0 = ro.y - fog.waterSurfaceY;
    float t0 = 0.0, t1 = min(tMax, 1.0e4);
    if (abs(rd.y) > 1e-6) {
        const float tc = -y0 / rd.y;                 // surface crossing
        if (y0 < 0.0) { if (rd.y > 0.0) t1 = min(t1, tc); }
        else if (rd.y < 0.0) t0 = max(t0, tc);
        else return vec3(0.0);                       // above, heading up
    } else if (y0 >= 0.0) return vec3(0.0);
    // Optical-depth horizon: past ~6/σ the rest of the column contributes < 0.3%.
    t1 = min(t1, t0 + 6.0 / fog.murkDensity);
    if (t1 <= t0) return vec3(0.0);

    const vec3  up  = (dot(fog.worldUp, fog.worldUp) > 1e-6) ? normalize(fog.worldUp) : vec3(0.0, 1.0, 0.0);
    const float hgG = (fog.enabled > 0.5) ? fog.anisotropy : kMurkShaftG;
    const bool  river  = pc.riverNetAddr != uvec2(0u) && pc.oceanFineTileSize <= 0.0;
    // A brook is short to look through: as many steps as the light it can scatter asks for.
    const int   STEPS  = river ? clamp(int(ceil(20.0 * (1.0 - exp(-fog.murkDensity * (t1 - t0))))), 2, 20) : 20;
    uint        seed   = pcgHash(uint(px.x) * 7919u + pcgHash(uint(px.y) * 104729u + pc.frame * 6271u));
    const float jitter = rnd(seed);
    const float dt     = (t1 - t0) / float(STEPS);
    const bool  caustic = pc.oceanFineTileSize > 0.0;
    const float invTile = caustic ? 1.0 / pc.oceanFineTileSize : 0.0;

    vec3 sum = vec3(0.0);
    for (uint li = 0u; li < lights.dirCount; ++li) {
        const vec3 L = normalize(lights.dirLights[li].direction);
        if (dot(L, up) <= 0.02) continue;// grazing/below the horizon: no column
        vec3 sd = refract(-L, up, kMurkEtaAirWater);// the sun's direction INSIDE the water
        if (dot(sd, sd) < 1e-6) continue;
        sd = normalize(sd);
        const float sy    = max(-dot(sd, up), 0.08);// metres of leg per metre of depth
        const float phase = hgPhase(dot(-sd, rd), hgG);
        vec3 acc = vec3(0.0);
        for (int s = 0; s < STEPS; ++s) {
            const float t     = t0 + (float(s) + jitter) * dt;
            const vec3  x     = ro + rd * t;
            // Per channel, like applyMurk; the two cut-offs test the clearest one.
            const vec3  trCam = exp(-fog.murkSigma * (t - t0));
            if (max(max(trCam.r, trCam.g), trCam.b) < 0.003) break;// nothing behind this survives
            const float depth = max(fog.waterSurfaceY - x.y, 0.0);
            const vec3  trSun = exp(-fog.murkSigma * depth / sy);
            if (max(max(trSun.r, trSun.g), trSun.b) < 0.002) continue;// too deep for this sun to reach
            // Hull/keel carve the real shafts. A shadow map holds the sun's straight
            // line, not this refracted leg: near the surface the two agree.
            const float in01 = river ? riverSunIn(x - sd * (depth / sy), L) : -1.0;// under 0: not on the map
            if (in01 == 0.0) continue;
            const float vis = in01 > 0.0 ? in01 * shadowVis(x, -sd, depth / sy) : primarySunVis(0u, x, vec3(0.0), x, -sd, false);
            if (vis <= 0.0) continue;
            float caus = 1.0;
            if (caustic) {
                const vec2  sp = (x.xz - sd.xz * (depth / sy)) * invTile;
                const float h  = textureLod(oceanFineHeight, sp, 0.0).r * kMurkCausticScale;
                caus = mix(1.0, smoothstep(-0.10, 0.55, h) * kMurkCausticPeak, kMurkCausticBite);
            }
            acc += trCam * trSun * vis * caus;
        }
        sum += lights.dirLights[li].color * (phase * fog.murkSigma * dt) * acc;
    }
    // σ_s = σ_t · albedo, with murkColor the single-scattering albedo — the same
    // convention applyMurk's in-scatter term uses, so the shafts and the ambient
    // murk are tinted by one value and cannot drift apart.
    return sum * (fog.murkColor * kMurkShaftGain);
}

// ── The net of light on submerged SURFACES ───────────────────────────────────
// murkSunScatter braids the shafts in the MEDIUM with a crest proxy. This is what
// the waves make of the sun on the things under them: a hull's flank, a propeller
// blade, a seabed.
//
// WHAT IT IS. A wave is a lens. Light that comes in through the surface at x lands on
// the bed at X = x - a grad h(x), with a = (1 - 1/1.333) times its way through the
// water, so a patch of it is drawn together or apart by the determinant of
// I - a H(x), H the surface's second derivatives: the bed there takes 1 / |det| of
// the sun. Two looks back along the light find the water a bed point is lit
// through (x = X + a grad h(x)), and a third takes H there. Where rays cross, the
// look settles on one of them; the web of bright lines, the cells between and how
// both open with depth are those of light counted ray by ray through the same
// waves, and the mean over the bed stays 1 within 2 % (against 4e6 rays a picture,
// slopes of 0.004 and 0.012, 0.6 to 6 m of water).
//
// THE SCALE. Differences are taken over e, and the heights from the mip that holds
// that: a wave much shorter than the one that focuses at this depth has come to its
// focus higher up, crossed over and left an even light. A pixel that spans more
// than that takes its own size for e, so the net goes soft with distance, towards 1,
// and does not crawl.
//
// The cascades hold their heights times the tile size (causticRise divides it out).
//
// THE SPRITES' SUN TERM DOES NOT CALL THIS, and that is a decision rather than
// an omission. A billboard is a slab of MEDIUM seen end-on: its sun term is an
// integral through a volume that is metres deep along the light's own leg, and
// a metre of water averages the dapple to its mean by construction — a mist
// bank under a rippled surface glows evenly, it does not wear a net. Where the
// eye reads the flicker in the medium is the SHAFTS, and murkSunScatter already
// carries it there. Sampling this per sprite would be paying for a pattern that
// integration is about to erase.
//
// PER LIGHT, and the gate is the same one the shafts use: only a directional
// light ABOVE the horizon has a leg that crossed the surface at all. An upwelling
// fill (every murk scene has one) fails dot(L, up) and is returned untouched, so
// the light that stands in for the water's own scatter is never patterned by the
// water's own surface.
//
// EXACT no-op — returns 1.0, and 1.0 multiplies bit-for-bit — with no ocean
// (oceanFineTileSize == 0), no murk, or a point at or above the surface.
//
// RUNNING WATER (River) has no cascade, and its net is laid out ahead of the shade
// (river_net.comp): riverSunCaustic, below, looks it up.
float causticRise(vec2 q, float inv, float lod) { return textureLod(oceanFineHeight, q * inv, lod).r * inv; }

// The size of a pixel at P, along and across the view.
float causticFoot(vec3 P, vec3 up) {
    const vec3  eye = P - cam.viewInverse[3].xyz;
    const float far = max(length(eye), 1e-3);
    const float pix = (cam.camAux.x > 0.5 ? 1.0 : far) * 2.0 * cam.projInverse[1][1] / max(float(pc.height), 1.0);
    return pix / sqrt(max(abs(dot(eye, up)) / far, 0.05));
}

#include "river_net.glsl"
float riverNetAt(RiverNetBuf net, ivec2 a, vec2 f, int k) {
    const int o = (k * kRiverNetSide + a.y) * kRiverNetSide + a.x;
    return mix(mix(float(net.light[o]), float(net.light[o + 1]), f.x),
               mix(float(net.light[o + kRiverNetSide]), float(net.light[o + kRiverNetSide + 1]), f.x), f.y) /
           (kRiverNetOne * float(kRiverNetRays * kRiverNetRays));
}
// How much of the sun reaches the water at a place on it, 0 to 1; -1 off the map.
float riverSunIn(vec3 onWater, vec3 L) {
    RiverNetBuf net = RiverNetBuf(packUint2x32(pc.riverNetAddr));
    if (dot(net.toSun, L) < 0.9999) return -1.0;
    const vec2  u = (onWater.xz - net.from) / net.cell - 0.5;
    const ivec2 a = ivec2(floor(u));
    if (any(lessThan(a, ivec2(0))) || any(greaterThanEqual(a, ivec2(kRiverNetSide - 1)))) return -1.0;
    return riverNetAt(net, a, u - vec2(a), kRiverNetSunIn) * float(kRiverNetRays * kRiverNetRays);
}
float riverSunCaustic(vec3 P, vec3 L) {
    const float depth = fog.waterSurfaceY - P.y;
    if (depth <= 0.0) return 1.0;
    RiverNetBuf net = RiverNetBuf(packUint2x32(pc.riverNetAddr));
    if (dot(net.toSun, L) < 0.9999) return 1.0;// the net is the brightest sun's
    const vec3  sd = refract(-L, vec3(0.0, 1.0, 0.0), kMurkEtaAirWater);
    const float leg = depth / max(-sd.y, 0.08);
    const vec2  u  = (P.xz - sd.xz * leg - net.from) / net.cell - 0.5;
    const float in01 = min(min(u.x, u.y), float(kRiverNetSide - 1) - max(u.x, u.y)) / float(kRiverNetSide);
    if (in01 <= 0.02) return 1.0;
    // Even at the surface, then from depth to depth.
    int k = 0;
    while (k < kRiverNetDepths && kRiverNetDepth[k] < depth) ++k;
    const ivec2 a = ivec2(floor(u));
    const vec2  f = u - vec2(a);
    const float above = k == 0 ? 1.0 : riverNetAt(net, a, f, k - 1);
    float       light = above;
    if (k < kRiverNetDepths) {
        const float d0 = k == 0 ? 0.0 : kRiverNetDepth[k - 1];
        light = mix(above, riverNetAt(net, a, f, k), (depth - d0) / (kRiverNetDepth[k] - d0));
    }
    // Soft towards the map's edge, and where a pixel spans several of its cells.
    const float fade = smoothstep(0.02, 0.10, in01) * (1.0 - smoothstep(1.5, 6.0, causticFoot(P, vec3(0.0, 1.0, 0.0)) / net.cell));
    return mix(1.0, min(light, kRiverNetPeak), fade * exp(-leg / kCausticFade));
}

float murkSunCaustic(vec3 P, vec3 L) {
    if (!murkLive()) return 1.0;
    if (pc.riverNetAddr != uvec2(0u) && pc.oceanFineTileSize <= 0.0) return riverSunCaustic(P, L);
    if (pc.oceanFineTileSize <= 0.0) return 1.0;
    const float depth = fog.waterSurfaceY - P.y;
    if (depth <= 0.01) return 1.0;
    const vec3  up = (dot(fog.worldUp, fog.worldUp) > 1e-6) ? normalize(fog.worldUp) : vec3(0.0, 1.0, 0.0);
    if (dot(L, up) <= 0.02) return 1.0;                 // never came through the surface
    vec3 sd = refract(-L, up, kMurkEtaAirWater);
    if (dot(sd, sd) < 1e-6) return 1.0;
    sd = normalize(sd);
    const float leg = depth / max(-dot(sd, up), 0.08);  // m of water the light has come through
    const float inv = 1.0 / pc.oceanFineTileSize;
    const float e    = max(max(kCausticScale * leg, kCausticFine), 0.75 * causticFoot(P, up));
    const float lod  = max(log2(0.9 * e * inv * float(textureSize(oceanFineHeight, 0).x)), 0.0);
    // The waves here are lower than the open sea's where the shore or the site's climate says so.
    const vec2  in0  = P.xz - sd.xz * leg;
    float a = (1.0 - kMurkEtaAirWater) * leg * gShoreGain.z;
    if ((kOceanClimate & 3u) != 0u) a *= oceanClimate(oceanClimateMap, in0).z;
    vec2 q = in0;
    const float h2e = 0.5 / e;
    for (int i = 0; i < 2; ++i) {
        const vec2 g = vec2(causticRise(q + vec2(e, 0.0), inv, lod) - causticRise(q - vec2(e, 0.0), inv, lod),
                            causticRise(q + vec2(0.0, e), inv, lod) - causticRise(q - vec2(0.0, e), inv, lod)) * h2e;
        q = in0 + a * g;
    }
    const float c  = causticRise(q, inv, lod);
    const float xp = causticRise(q + vec2(e, 0.0), inv, lod), xm = causticRise(q - vec2(e, 0.0), inv, lod);
    const float zp = causticRise(q + vec2(0.0, e), inv, lod), zm = causticRise(q - vec2(0.0, e), inv, lod);
    const float xz = causticRise(q + vec2(e, e), inv, lod) + causticRise(q - vec2(e, e), inv, lod)
                   - causticRise(q + vec2(e, -e), inv, lod) - causticRise(q + vec2(-e, e), inv, lod);
    const float s  = a / (e * e);
    const float det = (1.0 - s * (xp + xm - 2.0 * c)) * (1.0 - s * (zp + zm - 2.0 * c)) - (0.25 * s * xz) * (0.25 * s * xz);
    const float net = min(inversesqrt(det * det + kCausticSun * kCausticSun), kCausticPeak);
    return mix(1.0, net, exp(-leg / kCausticFade));
}
// A directional light as a SUBMERGED point sees it: the leg inside the water.
// Above the surface the sun travels along L; below it the ray that reaches P
// entered the surface at the refracted angle and was absorbed over the in-water
// leg, which is exactly what the shaft march (murkSunScatter) integrates. The
// surface loops evaluated the UNREFRACTED L with no attenuation, so a net wall
// seen from inside a pen faced away from a low sun and got no direct light at
// all, while the shafts around it were lit — and a plate at 8 m read as bright
// as one at the surface. Bends L to the in-water direction and returns the leg
// transmittance; EXACTLY 1.0 with L untouched for no murk, a point at or above
// the surface, or a light below the horizon (the upwelling fill every murk
// scene has, which never crossed the surface). Per channel: the sun that
// reaches a plate 3 m down has lost its red to the same water the view leg
// back up loses it to.
vec3 murkSunLeg(vec3 P, inout vec3 L) {
    if (!murkLive()) return vec3(1.0);
    const float depth = fog.waterSurfaceY - P.y;
    if (depth <= 0.0) return vec3(1.0);
    const vec3 up = (dot(fog.worldUp, fog.worldUp) > 1e-6) ? normalize(fog.worldUp) : vec3(0.0, 1.0, 0.0);
    if (dot(L, up) <= 0.02) return vec3(1.0);
    vec3 sd = refract(-L, up, kMurkEtaAirWater);
    if (dot(sd, sd) < 1e-6) return vec3(1.0);
    sd = normalize(sd);
    const float sy = max(-dot(sd, up), 0.08);
    L = -sd;
    return exp(-fog.murkSigma * depth / sy);
}
// The SKY as a submerged point sees it (setUnderwaterAmbientFalloff). murkSunLeg
// takes the sun down through the water; nothing did the same for the light that
// comes from everywhere, so a plate 3 m down had the sun it should have and the
// whole sky's fill on top, at full strength, at any depth. Seen from the air
// that fill came back up through the water as the plate's own colour, several
// times brighter than the water round it, and the plate read as lying at the
// surface.
//
// Two halves. The sky's light falls off with the column over P, per channel:
// exp(-K * sigma * depth), K = fog.murkAmbientK (1 = the murk's own extinction
// over the vertical distance; a diffuse sky's mean path is a little longer and
// its attenuation a little slower than a beam's, which is what K is for). And
// what the column took does not vanish: it is the light the water scatters, the
// radiance applyMurk fades every submerged leg to. A point deep in the water is
// lit by that, from all round. So the term goes to murkColor * fogLight, graded
// by direction as applyMurkSky grades it (more from above than from below), and
// a white wall far down comes out the colour of the water behind it instead of
// black. `dir` is the direction the term was gathered about; for a diffuse term
// the grade is the cosine-weighted mean of applyMurkSky's ramp over that
// hemisphere (1.37 facing up, 0.53 facing down, 0.97 sideways).
//
// EXACTLY `amb` with K = 0 (the default), with no murk, and at or above the
// surface: every scene that never calls setUnderwaterAmbientFalloff runs the
// arithmetic it ran before.
vec3 murkAmbient(vec3 amb, vec3 P, vec3 dir) {
    if (fog.murkAmbientK <= 0.0 || !murkLive()) return amb;
    const float depth = fog.waterSurfaceY - P.y;
    if (depth <= 0.0) return amb;
    const vec3  tr = exp(-fog.murkSigma * (fog.murkAmbientK * depth));
    const vec3  up = (dot(fog.worldUp, fog.worldUp) > 1e-6) ? normalize(fog.worldUp) : vec3(0.0, 1.0, 0.0);
    const vec3  fogLight = lights.ambient
                         + sampleEnvAirLod(up, float(max(pc.envMipCount, 1u) - 1u));
    const float elev  = clamp(dot(dir, up), -1.0, 1.0);
    const float grade = (elev >= 0.0) ? mix(1.0, 1.37, elev) : mix(1.0, 0.53, -elev);
    return amb * tr + fog.murkColor * fogLight * grade * (vec3(1.0) - tr);
}
// ── Sky aerial perspective (deferred) ────────────────────────────────────────
// The HDR background is infinitely far, so applySceneFog never touches it — a
// foggy scene then shows distant geometry fading to fog colour against a crisp,
// full-bright sky: the fog "wall" never closes and the HDR shines through. Blend
// the sky toward the SAME inscatter colour distant geometry fades to, weighted to
// the HORIZON (where the view ray crosses the most medium) and fading out toward
// the zenith — aerial perspective / a horizon haze band. Density drives overall
// strength so thin fog barely tints the sky and thick fog closes it off. The
// volumetric sun glow is added AFTER this, so it still blooms through the haze.
// Closed-form height-fog optical depth of an INFINITE view ray from height
// `fromY` toward `dir` — the sky's aerial-perspective haze band (the surface
// path's finite heightFogOpticalDepth taken to t→∞). World-Y profile, matching the
// surface path so a distant valley wall and the sky behind it converge to the
// SAME haze at the horizon. The ray geometry itself horizon-weights it (a short
// column at the zenith → clear for thin mist; a long grazing column near the
// horizon → closed). Near-horizontal / downward rays never leave the layer, so
// the elevation is floored (else OD→∞).
float heightFogSkyOpticalDepth(vec3 dir, float fromY) {
    if (clouds.hfDensity <= 0.0) return 0.0;
    const float H    = max(clouds.hfFalloff, 1e-3);
    // Height of the ray's START above the fog base.
    const float hCam = fromY - clouds.hfBaseY;
    const float m    = max(dir.y, 0.02);                     // elevation; floor the horizon
    // ∫₀^∞ σ0·e^(−max(hCam+m·t,0)/H) dt. Above base: a pure decaying column;
    // below base: a constant-σ0 slab (−hCam/m long) precedes the decaying part.
    return (hCam >= 0.0) ? clouds.hfDensity * H / m * exp(-hCam / H)
                         : clouds.hfDensity / m * (H - hCam);
}
// open: how much of the sky lights the haze on this leg (airSkyOpen).
vec3 applySkyFog(vec3 sky, vec3 dir, float fromY, float open) {
    // Phase 2: ONE air medium. Its density is hfDensity when the froxels are
    // active (scene.fog OR setHeightFog both feed it now), else the homogeneous
    // scene-fog σ (a vestigial path — the air medium is always hetero when fog is
    // present). Composing BOTH bands would double the sky haze, so pick one.
    const bool  hetero = clouds.hfDensity > 0.0;
    const float sigma  = hetero ? clouds.hfDensity
                       : ((fog.enabled > 0.5) ? max(dot(fog.sigmaT, vec3(1.0 / 3.0)), 0.0) : 0.0);
    if (sigma <= 0.0) return sky;
    const vec3  up   = (dot(fog.worldUp, fog.worldUp) > 1e-6) ? normalize(fog.worldUp) : vec3(0.0, 1.0, 0.0);
    const float elev = clamp(dot(dir, up), 0.0, 1.0);        // 0 horizon .. 1 zenith
    // Sky transmittance. A LAYERED height fog (finite falloff) uses the closed-
    // form infinite-ray optical depth of its exponential profile — the sky clears
    // above the layer and closes through it (true aerial perspective; preserves
    // the Phase 1 --mist horizon closure). A NEAR-UNIFORM medium (the default
    // scene.fog profile, huge falloff) would give a DIVERGENT OD (a uniform slab
    // to infinity → the horizon column is infinite), so it falls back to the
    // bounded horizon-band heuristic the homogeneous fog used — subtle sky tint
    // while the distant SURFACE haze (applyHeteroSurfaceFog, physical over the
    // finite leg) does the horizon closure, exactly as the homogeneous march did.
    float T;
    if (hetero && clouds.hfFalloff < 4000.0) {
        T = exp(-min(heightFogSkyOpticalDepth(dir, fromY), 80.0));// saturate: no Inf into exp
        // The uniform air under the layer (hfAir): its column to infinity is
        // infinite, so it takes the bounded horizon band a uniform scene fog
        // gets below, and the distant surfaces' closed-form haze closes the
        // horizon as it does there.
        if (clouds.hfAir > 0.0) T *= 1.0 - exp(-elev * 2.5) * (1.0 - exp(-clouds.hfAir * 45.0));
    } else {
        const float band     = exp(-elev * 2.5);            // haze concentrated near the horizon
        const float strength = 1.0 - exp(-sigma * 45.0);    // density → how much sky is obscured
        T = 1.0 - band * strength;
    }
    const vec3 fogLight = (lights.ambient + hazeSkyLight(dir)) * open;
    const vec3 hazeCol  = (fog.enabled > 0.5) ? fog.color : vec3(1.0);
    return mix(sky, hazeCol * fogLight, 1.0 - T);
}
// The eye's own view of the sky. Under a parallel projection the ray starts at
// this pixel's own near-plane point, not at the shared eye — a top-down ortho
// view would otherwise integrate every column from the same altitude.
vec3 applySkyFog(vec3 sky, vec3 dir) {
    if (clouds.hfDensity <= 0.0) return applySkyFog(sky, dir, gPrimaryOrigin.y, 1.0);
    const vec2 fuv = (vec2(gPixelCoord) + 0.5) / vec2(float(pc.width), float(pc.height));
    const vec3 to  = airSkyLegEnd(gPrimaryOrigin, dir);
    return applySkyFog(sky, dir, gPrimaryOrigin.y,
                       airSkyOpenCam(fuv, gPrimaryOrigin, to, heightFogOpticalDepth(gPrimaryOrigin, to)));
}
// A leg that starts anywhere else (a reflection, the way on behind a clear panel):
// hitT metres along dir, or out to the sky (hitT <= 0), whose haze band is taken from
// the height fromY. One lookup of the probes serves both.
vec3 airLegFog(vec3 col, vec3 from, vec3 dir, float hitT, float fromY) {
    const bool  toSky = hitT <= 0.0;
    float od   = 0.0;
    float open = 1.0;
    if (clouds.hfDensity > 0.0) {
        const vec3 to = toSky ? airSkyLegEnd(from, dir) : from + dir * hitT;
        od   = heightFogOpticalDepth(from, to);
        open = airSkyOpen(from, to, od);
    }
    return toSky ? applySkyFog(col, dir, fromY, open) : heteroFog(col, dir, od, open);
}
// Whether P lies under running water (setFogWaterSurfaceY over a river: riverSunCaustic).
bool underRiver(vec3 P) {
    return pc.riverNetAddr != uvec2(0u) && pc.oceanFineTileSize <= 0.0 && P.y < fog.waterSurfaceY;
}
// How a way up through the water goes on in the air, level at the critical angle.
vec3 outOfWater(vec3 dir) {
    return normalize(vec3(dir.x * 1.333, sqrt(max(1.0 - 1.777 * (1.0 - dir.y * dir.y), 1e-3)), dir.z * 1.333));
}
// What a lobe too rough to be traced mirrors from there: the sky, bent and through the air it came through, and past the
// critical angle the water. The caller takes it through the water over P.
vec3 riverSkyLobe(vec3 dir, float lod, vec3 P) {
    const float open = smoothstep(0.50, 0.85, dir.y);
    vec3 col = applyMurkSky(dir);
    if (open > 0.0) {
        const vec3 up  = outOfWater(dir);
        vec3       sky = sampleEnvLod(up, lod);
        if (clouds.heteroActive > 0.5) sky = airLegFog(sky, vec3(P.x, fog.waterSurfaceY, P.z), up, -1.0, fog.waterSurfaceY);
        col = mix(col, sky, open);
    }
    return col;
}
// ── Procedural star field (sky pixels) ───────────────────────────────────────
// Hash-based stars evaluated in DIRECTION space — resolution-independent and
// pixel-crisp at any FOV/zoom. Baked env-texture stars are sub-texel features,
// so bilinear magnification (+ the TAA upscale) rendered every one of them as a
// soft ~14 px blob no matter the env resolution. Cells on the (azimuth,
// elevation) grid; ~2% of cells host a star at a hashed sub-cell position with
// a power-law brightness; a tight gaussian gives ~1 px points that twinkle
// subtly under the TAA jitter (which is what real stars do). Stable across
// frames (no frame term). Applied to the sky the eye sees, past a blend and
// through glass too, not to reflections: points this small are invisible in
// rough ones anyway.
vec3 proceduralStars(vec3 dir) {
    if (pc.starIntensity <= 0.0 || dir.y <= 0.0) return vec3(0.0);
    const float SCALE = 220.0;
    const vec2  sph = vec2(atan(dir.z, dir.x), asin(clamp(dir.y, -1.0, 1.0)));
    const vec2  g   = vec2(sph.x, sph.y) * SCALE;
    vec3 sum = vec3(0.0);
    for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx) {// 3×3 so stars near cell edges don't clip
        const vec2  cell = floor(g) + vec2(float(dx), float(dy));
        const float h    = hash21(cell * 0.193 + 11.71);
        if (h > 0.02) continue;// ~2% of cells → naked-eye star density
        const vec2  sp = cell + vec2(hash21(cell + 31.7), hash21(cell + 57.3));
        const vec2  d  = g - sp;
        const float r2 = dot(d, d);
        const float bright = 0.4 + 2.4 * pow(hash21(cell + 91.1), 8.0);// many dim, few bright
        sum += vec3(1.0, 1.0, 1.06) * (bright * exp(-r2 * 24.0));
    }
    // Horizon fade — stars dissolve into the atmospheric band, no hard pop.
    return sum * (pc.starIntensity * smoothstep(0.0, 0.05, dir.y));
}

// (Only the clustered POINT-light glow lives in froxel_inject/integrate.comp —
// the shade samples its integrated LUT through froxelInscatter above (soft
// omnidirectional glow the old spot-only march never gave them). Both the SPOT
// beams below AND the directional SUN (volumetricDirScatter) stay per-pixel:
// each is a high-frequency shaft the froxel grid cannot resolve — a tight bright
// cone (the lighthouse turns to mush), a thin tree-gap god ray (a cell can't
// resolve a shaft narrower than itself). Per-pixel marching is scale-independent.)

#include "spot_cone.glsl"// spotConeInterval

// Single scattering of the spot lights along the view ray.
//
// The in-scatter falls off as the inverse square of the distance to the lamp
// and is zero outside the cone, so the integrand is a narrow, tall spike
// wherever the ray passes close to a lamp. The march used to spread its 40
// steps evenly over the whole [range sphere] stretch of the ray, up to 400 m:
// metres apart, so whether a step landed in a 10 cm wide beam near the lamp
// was a coin toss per pixel and per frame, and a step that did carried the
// spike's whole weight. That is the grain in a strong beam that no temporal
// resolve settles (the dune buggy's drive beam seen from the cockpit: 64 still
// frames, air noise mean 1.3, p99 7, max 25 levels).
//
// Now the stretch is first clipped to the cone (spotConeInterval), then sampled
// EQUI-ANGULARLY about the lamp (Kulla and Fajardo 2012, "Importance sampling
// techniques for path tracing in participating media"): with tc the ray's
// closest approach to the lamp and h its distance there,
//     t = tc + h·tan(θ),  θ evenly spread (one per-pixel jitter, as before)
//                         over the angle [θa, θb] the stretch subtends,
// whose density h / ((θb − θa)(h² + (t − tc)²)) is the inverse square itself,
// so each step's weight 1/pdf cancels it. h is clamped to 1 m, the same clamp
// the attenuation applies (no firefly core at the lamp): that keeps the weight
// within a factor of 2 of the integrand on a ray through the lamp's own metre
// instead of an unbounded one. Same integrand, same step count, an unbiased
// estimate of the same beam; it only stops guessing where the light is.
vec3 volumetricSpotScatter(vec3 ro, vec3 rd, float tMax, ivec2 px) {
    // Scene fog drives the march when active (σ, HG g, and the medium albedo
    // tint all come from the fog UBO → spotlight god rays appear automatically
    // in any fogged deferred scene); pc.volDensity remains the explicit knob
    // for clear-air beams (the lighthouse).
    const bool  fogDriven = fog.enabled > 0.5;
    float sigma = fogDriven ? max(dot(fog.sigmaT, vec3(1.0 / 3.0)), pc.volDensity)
                            : pc.volDensity;
    float hgG   = fogDriven ? fog.anisotropy : pc.volAniso;
    vec3  medAlbedo = fogDriven ? fog.color : vec3(1.0);
    vec3  sigmaRgb  = vec3(sigma);// the air's is one value; the murk's is per channel
    float tLo = 0.0, tHi = tMax;
    // Submerged camera: the beam lives in the MURK, not the air medium (which
    // is clipped to above the waterline, so an ROV's lamps under water had no
    // medium to scatter in and drew as two bare discs). Same σ, single-scatter
    // albedo and phase the sun-shaft march uses; the leg stops at the surface
    // and at the optical-depth horizon.
    if (murkLive() && ro.y < fog.waterSurfaceY) {
        sigma     = fog.murkDensity;
        sigmaRgb  = fog.murkSigma;
        hgG       = fogDriven ? fog.anisotropy : kMurkShaftG;
        medAlbedo = fog.murkColor;
        if (rd.y > 1e-6) tHi = min(tHi, (fog.waterSurfaceY - ro.y) / rd.y);
        tHi = min(tHi, 6.0 / sigma);
    }
    if (sigma <= 0.0 || lights.spotCount == 0u || tHi <= tLo) return vec3(0.0);
    const int   STEPS = 40;
    uint seed = pcgHash(uint(px.x) * 7919u + pcgHash(uint(px.y) * 104729u + pc.frame * 6271u));
    const float jitter = rnd(seed);
    vec3 sum = vec3(0.0);
    for (uint i = 0u; i < lights.spotCount; ++i) {
        const SpotLight sl = lights.spotLights[i];
        const float range = (sl.range > 0.0) ? sl.range : 200.0;
        const vec3  oc   = ro - sl.position;
        const float b    = dot(oc, rd);
        const float c    = dot(oc, oc) - range * range;
        const float disc = b * b - c;
        if (disc <= 0.0) continue;
        const float sq = sqrt(disc);
        const vec2  cone = spotConeInterval(ro, rd, sl.position, sl.direction, sl.cosAngleOuter);
        const float t0 = max(max(-b - sq, tLo), cone.x);
        const float t1 = min(min(-b + sq, tHi), cone.y);
        if (t1 <= t0) continue;
        // Equi-angular steps about the lamp (see above).
        const float tc  = -b;// dot(sl.position - ro, rd): the closest approach
        const float h   = max(length(oc + rd * tc), 1.0);
        const float thA = atan((t0 - tc) / h);
        const float thB = atan((t1 - tc) / h);
        const float dTh = (thB - thA) / float(STEPS);
        vec3 acc = vec3(0.0);
        for (int s = 0; s < STEPS; ++s) {
            const float t = clamp(tc + h * tan(thA + (float(s) + jitter) * dTh), t0, t1);
            const vec3  x = ro + rd * t;
            vec3  toL = sl.position - x;
            const float dist = length(toL);
            if (dist < 1e-3) continue;
            toL /= dist;
            const float spotCos = dot(-toL, sl.direction);
            const float coneW   = smoothstep(sl.cosAngleOuter, sl.cosAngleInner, spotCos);
            if (coneW <= 0.0) continue;
            // Inverse-square with a 1 m clamp (no firefly core at the lamp) +
            // the same range window the surface path applies.
            float atten = 1.0 / max(dist * dist, 1.0);
            const float tr  = dist / range;
            const float t4  = tr * tr * tr * tr;
            const float wnd = max(1.0 - t4, 0.0);
            atten *= wnd * wnd;
            // HG phase: incoming (light→x) vs outgoing (x→camera = -rd).
            const float mu    = dot(-toL, -rd);
            const float phase = hgPhase(mu, hgG);
            // Transmittance camera→x and light→x (uniform thin haze).
            const vec3 trans = exp(-sigmaRgb * (t + dist));
            // 1/pdf = (θb − θa)·w; the average's (θb − θa)/STEPS is dTh below.
            const float u = t - tc;
            const float w = (h * h + u * u) / h;
            acc += sl.color * (coneW * atten * phase * trans * w);
        }
        // σ_s = σ_t · albedo: the medium's tint scales what gets IN-scattered.
        sum += acc * medAlbedo * (sigmaRgb * dTh);
    }
    return sum;
}

// How far volumetricDirScatter marches a leg of length tMax from ro along rd:
// to its end, or to the nearest of two limits past which nothing is left to
// gather, so a sky pixel's huge tMax doesn't spend its steps there:
//  * the air's optical-depth horizon (~6/σ ⇒ e^-6 ≈ 0.25% left). σ at the ray
//    origin (camera height, small floor) is the near-end density that
//    dominates the leg;
//  * where a rising ray has left the layer: six scale heights over where it
//    starts in it (e^-6 of the density), the displaced top included. Thin haze
//    has its horizon tens of kilometres out, and a ray well over the skyline is
//    above a layer of a few hundred metres long before that: marched to the
//    horizon, one or two of the steps fell in the air, and the sky was grain.
// The uniform air under the layer (hfAir) is NOT marched: it scatters the
// sky's light (applyHeteroSurfaceFog's fogLight, the sky band) and dims the
// layer's shafts (volumetricDirScatter's trCam), but its sun in-scatter is
// already in the environment's sky. Marched, a sky pixel's leg in air that
// never thins reaches optical depth 6 whatever the density, and the sun's glow
// veils the whole sky in the medium's colour.
float airMarchLength(vec3 ro, vec3 rd, float tMax) {
    const float H = max(clouds.hfFalloff, 1e-3);
    float tEnd = min(tMax, 6.0 / max(clouds.hfDensity * exp(-max(ro.y - clouds.hfBaseY, 0.0) / H), 1e-6));
    if (rd.y > 0.0) tEnd = min(tEnd, (max(clouds.hfBaseY + fog.hfTopNoise - ro.y, 0.0) + 6.0 * H) / rd.y);
    return tEnd;
}
// airMarchLength as the half-res march stores it and the upsample matches it
// (fogHalfImage.a, rgba16f: 65504 at most). The sky shares its value with the
// land beside it when that is past the air, where their marches are the same.
float fogHalfLeg(vec3 ro, vec3 rd, float tMax) { return min(airMarchLength(ro, rd, tMax), 6.5e4); }

// ── Directional-light volumetric single scattering (god rays / aerial glow) ───
// Ray-marches the WHOLE camera→surface (or →sky-cap) segment [0, tEnd]; at each
// step an RT shadow ray toward each sun carves real light shafts through
// trees/terrain, and the Henyey-Greenstein phase brightens the haze TOWARD the
// sun (the "volume" a flat extinction haze lacks). This per-pixel march is the
// SOLE owner of the directional-sun in-scatter over the ENTIRE ray — near field
// included. Sun shafts are HIGH-frequency (a thin occluder — a 0.3–2 m tree gap —
// against thin fog integrated over the leg); the froxel grid's depth cells span
// ~12.6% of the distance (~1.3 m at 10 m), so a cell CANNOT resolve a shaft
// narrower than itself: close-range gap god rays averaged into a featureless glow
// with nothing for the phase to shape (ridge-scale fjord shafts spanned many
// cells, which masked this). A per-pixel march is scale-INDEPENDENT — it resolves
// the gap wherever it lands — so the froxel sun loop is DELETED (froxel_inject.comp
// keeps only the clustered POINT-light glow + the medium-extinction LUT) and this
// owns [0, tEnd] outright. The per-pixel jittered step offset relies on TAA to
// average into smooth shafts.
//
// dustAt / dustTr: a ParticleField medium on this leg, as applyParticleFog
// found it (gPdLegAt, gPdLegT): the air's in-scatter from beyond dustAt is
// seen through the dust and takes its transmittance. Added whole, the haze
// BEHIND a plume lay in front of it: a far plume was washed out by kilometres
// of air it should have hidden. (1e30, 1) = no dust: the terms are untouched.
vec3 volumetricDirScatter(vec3 ro, vec3 rd, float tMax, ivec2 px, float dustAt, float dustTr) {
    // WHOLE-RAY sun shafts (Phase 3 unified fog). No 512 m split any more — there
    // is no sun seam by construction. Same height-fog σ PROFILE and HG phase as
    // before; the camera→x transmittance is now the closed-form MEAN height-fog
    // optical depth over the WHOLE leg [0, x] (the far-tail steps always used this
    // closed form — now the near leg does too, so the whole leg is one analytic
    // integral, EXACTLY the extinction applyHeteroSurfaceFog applies to the
    // surface). The noise modulation is intentionally excluded (an extinction
    // wants the smooth mean — the established far-tail precedent). Every step
    // traces an RT shadow ray, so shafts are shadowed end to end; cloud shadow
    // overhead dims each step uniformly. Sky pixels (large tMax) march to the
    // optical-depth horizon the same way.
    if (clouds.heteroActive < 0.5 || clouds.hfDensity <= 0.0 || lights.dirCount == 0u) return vec3(0.0);
    const float hgG       = fog.anisotropy;// medium HG g — set unconditionally by updateFogUbo (matches froxel_inject's hetero g)
    const vec3  medAlbedo = (fog.enabled > 0.5) ? fog.color : vec3(1.0);
    const float H         = max(clouds.hfFalloff, 1e-3);
    // March the whole ray from the camera. The first sample sits at jitter·dt > 0
    // (never exactly at ro), so no epsilon is needed; heightFogOpticalDepth(ro,ro)
    // is 0 (T=1) anyway.
    float tStart = 0.0;
    // The per-step `trCam` break below is the exact cutoff; airMarchLength only
    // sizes dt.
    const float tEnd = airMarchLength(ro, rd, tMax);
    if (tEnd <= tStart) return vec3(0.0);
    // SUBMERGED ORIGIN: the leg from the camera to the surface is WATER, and its
    // extinction is the murk's. The per-step skip below drops the submerged steps
    // and heightFogOpticalDepth clips the AIR to above the waterline, so on a ray
    // that surfaces the steps beyond the crossing were lit at the air's full
    // transmittance — the sun's aerial glow over the swell reached a camera 28 m
    // down as if the water were not there. Seen as a grey band above eye level
    // in every upward-looking underwater frame (a sky pixel marches to the
    // air's horizon; a seabed pixel a few metres, which is why only the env
    // miss showed it).
    // A ray that never surfaces has no air on it at all.
    vec3 trWater = vec3(1.0);
    if (murkLive() && ro.y < fog.waterSurfaceY) {
        if (rd.y <= 1e-6) return vec3(0.0);
        tStart  = (fog.waterSurfaceY - ro.y) / rd.y;// no air before it
        trWater = exp(-fog.murkSigma * tStart);
        if (tStart >= tEnd || max(max(trWater.r, trWater.g), trWater.b) < 0.003) return vec3(0.0);
    }

    // Ray budget (setFogMarchSteps / setFogMarchRtRange; the lights UBO's
    // tail): MAX_STEPS traced steps at most over the first fogMarchRtRange metres
    // (0 = the whole leg), then TAIL_STEPS untraced ones over the rest, lit
    // through the shadow maps where they cover the step and else unshadowed.
    // The near steps then sit metres apart, where the shafts between trunks
    // are; the far haze keeps its brightness but not its per-step shadows.
    // Without kRayBudgetFog (both knobs at their defaults) the march has
    // kFogMarchSteps at most and covers the whole leg, at compile time.
    const bool  budget = (kRayBudget & kRayBudgetFog) != 0u;
    const int   MAX_STEPS = budget ? int(clamp(lights.fogMarchSteps, 1u, 64u)) : int(kFogMarchSteps);
    const float tRt    = budget && lights.fogMarchRtRange > 0.0 ? min(tEnd, tStart + lights.fogMarchRtRange) : tEnd;
    const int   TAIL_STEPS = budget && tRt < tEnd ? 8 : 0;
#ifdef FOG_MARCH_HISTORY
    // fog_march.comp blends the frames itself: each pixel's place in the step goes
    // round by the golden ratio, so few frames already cover the step evenly.
    uint        seed   = pcgHash(uint(px.x) * 7919u + pcgHash(uint(px.y) * 104729u));
    const float jitter = fract(rnd(seed) + float(pc.frame & 4095u) * 0.6180339887);
#else
    uint        seed   = pcgHash(uint(px.x) * 7919u + pcgHash(uint(px.y) * 104729u + pc.frame * 6271u));
    const float jitter = rnd(seed);
#endif

    // The phase depends on the ray alone: once per light, not once per step.
    float phase[8];// lights.dirLights
    float phaseMax = 0.0;
    for (uint i = 0u; i < lights.dirCount; ++i) {
        phase[i] = hgPhase(dot(normalize(lights.dirLights[i].direction), rd), hgG);// forward glow toward the sun
        phaseMax = max(phaseMax, phase[i]);
    }

    // WHERE the traced steps stand. What a step can add is its density times the
    // transmittance back to the camera, w(t). Spread evenly over a sky leg (six
    // optical depths), half the rays stood where that is under 5 %. They are spread
    // evenly over the integral of w instead, w taken as the exponential through its
    // values at the stretch's two ends (exact along level air), so each step stands
    // for about as much light as the next. With u in [0, 1] even and T = tRt - tStart:
    //     t = tStart - T ln(1 - u K) / lam,   K = 1 - exp(-lam),   lam = ln(w(start) / w(end)),
    // and the step weighs 1/pdf = T K / (lam (1 - u K)): the estimate stays unbiased
    // wherever the exponential is off. lam is capped at the six optical depths of
    // the march's end, either way (a camera over a ground mist looks into rising w).
    const vec3  xRt    = ro + rd * tRt;
    const float baseRt = heightFogBaseYAt(xRt);
    const vec3  xStart = ro + rd * tStart;
    const float tauRt  = heightFogLegOpticalDepth(ro, xRt, clouds.hfDensity, clouds.hfFalloff, baseRt,
                                                  clouds.hfAir, fog.waterSurfaceY);
    const float lam    = clamp((max(xRt.y - baseRt, 0.0) - max(xStart.y - heightFogBaseYAt(xStart), 0.0)) / H + tauRt, -6.0, 6.0);
    const bool  even   = abs(lam) < 1e-3;// the limit of the formulas, which divide by lam
    const float K      = 1.0 - exp(-lam);

    // HOW MANY. Each step is a shadow ray, and what its ray can get wrong is the
    // step's share of the leg's glow: the unshadowed in-scatter per unit of sun,
    // (1 - T) times the phase. A wall 20 m off in clear air has next to none of it, a
    // sky by the sun all there is. The count saturates with it: half at 0.02 (for
    // scale, a sunlit grey surface is about 0.1), all of them toward a low sun
    // through mist, one where the haze cannot be seen.
    const float glow   = (1.0 - exp(-tauRt)) * phaseMax;
    const int   STEPS  = clamp(int(ceil(float(max(MAX_STEPS, int(kFogMarchSteps))) * glow / (glow + 0.02))), 1, MAX_STEPS);
    const float dtRt   = (tRt - tStart) / float(STEPS);
    const float dtTail = (tEnd - tRt) / float(max(TAIL_STEPS, 1));
    const uint rayCatWas = rayCatSet(kRayCatFog);

    vec3 sum = vec3(0.0), sumTail = vec3(0.0);
    for (int s = 0; s < STEPS + TAIL_STEPS; ++s) {
        const bool  traced = !budget || s < STEPS;
        float t, w = 1.0;// w: the step's weight over an even one's
        if (!traced) {
            t = tRt + (float(s - STEPS) + jitter) * dtTail;
        } else if (even) {
            t = tStart + (float(s) + jitter) * dtRt;
        } else {
            const float q = 1.0 - K * (float(s) + jitter) / float(STEPS);
            t = tStart - (tRt - tStart) * log(q) / lam;
            w = K / (lam * q);
        }
        const vec3  x = ro + rd * t;
        // Local height-fog σ (smooth analytic mean — the noise modulation is a
        // near-field froxel concern; the march wants the mean). Same profile as
        // heightFogOpticalDepth / mediumExtinction.
        // With a displaced fog top the step's density and the camera → x leg
        // below share the base height at x, so the layer the step scatters in
        // is the one its transmittance was integrated through.
        const float baseX  = heightFogBaseYAt(x);
        const float sigmaX = clouds.hfDensity * exp(-max(x.y - baseX, 0.0) / H);// the layer only (sigmaRef)
        if (sigmaX <= 1e-7) continue;
        // The air medium stops at the waterline (heightFogOpticalDepth is clipped
        // the same way, so trCam below already agrees): a submerged step scatters
        // no air, and murkSunScatter owns that part of the leg. Without the pair
        // the underwater view got the sun's aerial glow through the water column
        // at the air medium's full base density.
        if (fog.waterSurfaceY < 1e29 && x.y < fog.waterSurfaceY) continue;
        const float trCam = exp(-heightFogLegOpticalDepth(ro, x, clouds.hfDensity, clouds.hfFalloff,
                                                          baseX, clouds.hfAir, fog.waterSurfaceY));// closed-form camera → x over the WHOLE leg
        // Remaining contribution negligible. With a displaced top the base
        // height differs per step, trCam is no longer monotone along the ray,
        // and a later step under a lower top can still be visible.
        if (trCam < 0.003) {
            if (fog.hfTopNoise > 0.0) continue;
            break;
        }
        vec3 stepSum = vec3(0.0);
        for (uint i = 0u; i < lights.dirCount; ++i) {
            const vec3  L   = normalize(lights.dirLights[i].direction);
            // setFogShadowOpaqueCutouts (flags bit 29): crowns are opaque blobs to
            // this march; see shadowVisOpaque. Off = every step alpha-tests every
            // card it crosses, as the surface shadows do.
            float vis = 1.0;
            if (traced) vis = primarySunVis(i, x, vec3(0.0), x, L, flagOn(536870912u));// tree/terrain shaft occlusion
            else if (kSM && i == 0u) {
                const float m = smSunVis(x, vec3(0.0), vec2(px));
                vis = m >= 0.0 ? m : 1.0;
            }
            if (vis <= 0.0) continue;
            stepSum += lights.dirLights[i].color * (phase[i] * vis);
        }
        // σ_s = σ_t · albedo (albedo applied once below); cloud shadow overhead
        // dims the shafts exactly like the (now-deleted) froxel sun term did.
        const vec3 add = stepSum * (trCam * sigmaX * cloudShadowSample(x) * (t > dustAt ? dustTr : 1.0));
        if (traced) sum += add * w;
        else sumTail += add;
    }
    rayCatSet(rayCatWas);
    if (!budget) return sum * medAlbedo * (dtRt * trWater);
    return sum * medAlbedo * (dtRt * trWater) + sumTail * medAlbedo * (dtTail * trWater);
}

vec3 volumetricDirScatter(vec3 ro, vec3 rd, float tMax, ivec2 px) {
    return volumetricDirScatter(ro, rd, tMax, px, 1e30, 1.0);
}

// ── The air a bounce ray goes through (giRadiance) ───────────────────────────
// The eye sees the sun and the sky in the air of its own leg (volumetricDirScatter, heteroFog, applySkyFog). The same air
// lights the surfaces: a floor under a roof that is open to a hazy valley gets nearly half its light from the haze (path
// traced), and with bounce rays that went through it as through nothing it stood that much too dark.
bool airOnBounce(vec3 from) {
    return clouds.heteroActive > 0.5 && clouds.hfDensity > 0.0 && !(murkLive() && from.y < fog.waterSurfaceY);
}
// The light the air along from + dir * [0, tEnd] scatters towards `from`, per unit of what the leg scatters and before any
// shadow: from one point x, drawn by where the leg scatters (density times transmittance as the exponential through its
// values at the two ends, as the march spreads its steps), and of one light, the sun or a lamp, drawn by what it brings
// there. It stands towards L, `far` away.
vec3 airBounceLight(vec3 from, vec3 dir, float tEnd, float od, inout uint seed, out vec3 x, out vec3 L, out float far) {
    const float H   = max(clouds.hfFalloff, 1e-3);
    const vec3  to  = from + dir * tEnd;
    const float dH  = max(to.y - heightFogBaseYAt(to), 0.0) - max(from.y - heightFogBaseYAt(from), 0.0);
    const float lam = clamp(od + dH / H, -60.0, 60.0);// fp32 holds e^60
    const float u   = rnd(seed);
    x   = from + dir * (tEnd * (abs(lam) < 1e-3 ? u : -log(1.0 - u * (1.0 - exp(-lam))) / lam));
    L   = dir;
    far = 1e30;
    if (fog.waterSurfaceY < 1e29 && x.y < fog.waterSurfaceY) return vec3(0.0);
    // Every lamp of the scene where the lamp grid has a cell for x. Past it (8 km and more) pickHitLights would weigh the whole
    // buffer for each ray that leaves for the sky: there the lights block's lamps will do, the strongest.
    const bool all  = lampsPastUbo() && lampGridCellOf(x, 0u) != kNoLampCell;// hit_lamps.glsl
    float      w    = 1.0;
    uint       pick = 0xFFFFFFFFu;
    if (all) {
        const HitLights h = pickHitLights(x, vec3(0.0), true, 0, seed);
        if (h.comp[3] > 0.0) { pick = h.idx[3]; w = h.comp[3]; }
    } else {
        pick = pickAnalyticLight(x, seed, w);
    }
    if (pick == 0xFFFFFFFFu) return vec3(0.0);
    vec3 light;
    if (pick < lights.dirCount) {
        // The uniform air under a layer (hfAir) scatters no sun here, as in the march.
        const float layer = clouds.hfDensity * exp(-max(x.y - heightFogBaseYAt(x), 0.0) / H);
        L     = normalize(lights.dirLights[pick].direction);
        light = lights.dirLights[pick].color * (cloudShadowSample(x) * layer / max(layer + clouds.hfAir, 1e-30));// far over a layer both are 0
    } else {// a lamp, as the froxels and the beam march have it: 1/max(d2, 1 m2), and its own leg through the air
        const uint i = pick - lights.dirCount, k = i - min(i, lights.pointCount);
        vec3       pos, axis = vec3(0.0, -1.0, 0.0);
        float      range, outer = -1.1, inner = -1.05;
        if (all) {
            pos = clusterLights[i].position; light = clusterLights[i].color; range = clusterLights[i].range;
            axis = clusterLights[i].direction; outer = clusterLights[i].cosAngleOuter; inner = clusterLights[i].cosAngleInner;
        } else if (i < lights.pointCount) {
            pos = lights.pointLights[i].position; light = lights.pointLights[i].color; range = lights.pointLights[i].range;
        } else {
            pos = lights.spotLights[k].position; light = lights.spotLights[k].color; range = lights.spotLights[k].range;
            axis = lights.spotLights[k].direction; outer = lights.spotLights[k].cosAngleOuter; inner = lights.spotLights[k].cosAngleInner;
        }
        const float d = max(distance(pos, x), 1e-3);
        L   = (pos - x) / d;
        far = d - 1e-2;
        light *= lightRangeWindow(d, range > 0.0 ? range : 200.0) * smoothstep(outer, inner, dot(-L, axis)) / max(d * d, 1.0)
               * exp(-heightFogOpticalDepth(x, pos));
    }
    return light * ((fog.enabled > 0.5) ? fog.color : vec3(1.0)) * (w * hgPhase(dot(L, dir), fog.anisotropy));
}
// On its way to a surface tHit off the ray ends in the air with the chance the leg has of scattering, 1 - T, and `light`
// is then all it brings. Else it brings what the surface sends, undimmed: the chance has taken T. So a bounce costs no
// more rays than without air, one shadow ray where the surface's would have been.
bool airStopsBounce(vec3 from, vec3 dir, float tHit, bool doShadows, inout uint seed, out vec3 light) {
    light = vec3(0.0);
    if (!airOnBounce(from)) return false;
    const vec3  to = from + dir * tHit;
    const float od = heightFogOpticalDepth(from, to);
    if (rnd(seed) >= 1.0 - exp(-od)) return false;
    vec3  x, L;
    float far;
    light = airBounceLight(from, dir, tHit, od, seed, x, L, far);
    if (doShadows && light != vec3(0.0)) light *= shadowVis(x, L, far);
    light += ((fog.enabled > 0.5) ? fog.color : vec3(1.0)) * (lights.ambient + hazeSkyLight(dir)) * airSkyOpen(from, to, od);
    return true;
}
// The sky at the end of a bounce ray, through the air in front of it. What a light gives that air takes a shadow ray, cast
// as often as its share of the light the ray brings.
vec3 airOnSkyBounce(vec3 sky, vec3 from, vec3 dir, bool doShadows, inout uint seed) {
    if (!airOnBounce(from)) return sky;
    sky = applySkyFog(sky, dir, from.y, 1.0);
    return sky + airGlowOnSky(dot(sky, vec3(0.2126, 0.7152, 0.0722)), from, dir, doShadows, seed);
}
// What the haze on that way sends back of the sun and the lamps; `beside`, how bright the rest of the ray's light is.
vec3 airGlowOnSky(float beside, vec3 from, vec3 dir, bool doShadows, inout uint seed) {
    const vec3 LUM = vec3(0.2126, 0.7152, 0.0722);
    const float tEnd = airMarchLength(from, dir, 1e30);
    const float od   = heightFogOpticalDepth(from, from + dir * tEnd);
    if (od < 1e-5) return vec3(0.0);// over the haze
    vec3        x, L;
    float       far;
    const vec3  glow = airBounceLight(from, dir, tEnd, od, seed, x, L, far) * (1.0 - exp(-od));
    const float p    = dot(glow, LUM) / max(dot(glow, LUM) + beside, 1e-6);
    if (rnd(seed) >= p) return vec3(0.0);
    return glow * ((doShadows ? shadowVis(x, L, far) : 1.0) / p);
}

// The sun march for a PRIMARY ray (the camera to this pixel's surface, or the
// sky to the end of the air, airMarchLength). Call it straight after the leg's
// applyParticleFog: it reads that leg's dust (gPdLegAt, gPdLegT). With
// setFogMarchHalfRes (flags bit 30) fog_march.comp has marched it at half
// resolution this frame: the 2x2 half-res taps around the pixel, bilinear, each
// weighted by how close its marched leg (fogHalfLeg) is to this pixel's own, so
// a trunk's in-scatter stays off the sky beside it. A pixel none of whose taps
// marched its leg (the sky in a gap between leaves: a block's march is its
// nearest surface's) marches here, as every pixel does with the half-res off.
// The fast mode's marches here have no shadows. The sky's long leg is hardly in
// any; a surface behind the leaves takes the light of the leg nearest to its
// own, by how much of the layer the two have ahead of them.
float fogLayerShare(vec3 ro, vec3 p) {
    return 1.0 - exp(-heightFogLegOpticalDepth(ro, p, clouds.hfDensity, clouds.hfFalloff, heightFogBaseYAt(p), 0.0, fog.waterSurfaceY));
}
vec3 fogDirPrimary(vec3 ro, vec3 rd, float tMax, ivec2 px) {
    if ((kRayBudget & kRayBudgetFogHalf) != 0u && flagOn(1073741824u)) {
        const ivec2 hsize = paneHalfSize();// the pane's half extent, not textureSize
        const vec2  hp    = (vec2(px) + 0.5) * 0.5 - 0.5;
        const ivec2 b     = ivec2(floor(hp));
        const vec2  f     = hp - vec2(b);
        const float leg   = fogHalfLeg(ro, rd, tMax);
        vec4  sum = vec4(0.0), near = vec4(0.0);
        float off = 1e30;
        for (int k = 0; k < 4; ++k) {
            const ivec2 o  = ivec2(k & 1, k >> 1);
            const vec4  t  = texelFetch(fogHalfTex, clamp(b + o, ivec2(0), hsize - 1), 0);
            const float wb = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
            sum += vec4(t.rgb, 1.0) * (wb * max(0.0, 1.0 - abs(t.a - leg) / (0.05 * leg + 0.5)));
            if (kFast && abs(t.a - leg) < off) {
                off  = abs(t.a - leg);
                near = t;
            }
        }
        if (sum.a > 1e-4) return sum.rgb / sum.a;
        if (kFast && tMax < 1e29)
            return near.rgb * min(fogLayerShare(ro, ro + rd * leg) / max(fogLayerShare(ro, ro + rd * near.a), 1e-5), 16.0);
    }
    return volumetricDirScatter(ro, rd, tMax, px, gPdLegAt, gPdLegT);
}

// Fogged sky/background colour along this pixel's view ray — the term dispatch A
// blends at MSAA complex pixels for the SKY-minority coverage (and the full sky
// path uses the same expression). Volumetric in-scatter is NOT included: that is
// a per-pixel view-ray integral added once, at full weight, by the caller.
vec3 skyBackground(vec2 ndc, vec3 ro) {
    const vec3 dirWS = camRayDir(ndc);
    // Underwater the env miss is the water column, not the sky — the same swap
    // the full sky path makes. A minority that kept the sky here would put a
    // bright sky-coloured rim along every submerged silhouette.
    const vec3 bg = camUnderwater()
                  ? applyMurkSky(dirWS)
                  : applySkyFog(sampleBackground(dirWS) + proceduralStars(dirWS), dirWS);
    // Same dust term the full sky path applies (deferred_shade.comp's skyRad):
    // this is the MSAA sky-minority blend, and a minority that skipped the dust
    // would put an undusted rim along every silhouette inside the cloud.
    return applyParticleFog(bg, ro, dirWS, 1e30);
}
