// The near-field media the froxels sample: heterogeneous height fog (scene.heightFog)
// and the ParticleField density volumes. The cloud deck itself is cloud_layer.glsl.
//
// REQUIRES the `clouds` uniform block in scope (cloud_ubo.glsl).

float cloudHash13(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}
float cloudValueNoise(vec3 p) {
    const vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    const float n000 = cloudHash13(i + vec3(0.0, 0.0, 0.0));
    const float n100 = cloudHash13(i + vec3(1.0, 0.0, 0.0));
    const float n010 = cloudHash13(i + vec3(0.0, 1.0, 0.0));
    const float n110 = cloudHash13(i + vec3(1.0, 1.0, 0.0));
    const float n001 = cloudHash13(i + vec3(0.0, 0.0, 1.0));
    const float n101 = cloudHash13(i + vec3(1.0, 0.0, 1.0));
    const float n011 = cloudHash13(i + vec3(0.0, 1.0, 1.0));
    const float n111 = cloudHash13(i + vec3(1.0, 1.0, 1.0));
    return mix(mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
               mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y), f.z);
}
float cloudValueFbm(vec3 p) {
    float s = 0.0, a = 0.5;
    for (int i = 0; i < 4; ++i) { s += a * cloudValueNoise(p); p *= 2.02; a *= 0.5; }
    return s;
}
// ── Near-field height fog (heterogeneous froxels) ─────────────────────────────
// Exponential height falloff × wind-scrolled 3D-noise modulation → drifting
// ground-mist patches. Returns σ_t (1/m). REQUIRES the height-fog fields on the
// `clouds` block (hfDensity/hfBaseY/hfFalloff/hfNoiseAmount). Zero when off.
// The uniform air under the profile (hfAir) is added unmodulated: the noise
// shapes the mist's patches, not the thin air above them.
float heightFogDensity(vec3 p, float time) {
    if (clouds.hfDensity <= 0.0) return 0.0;
    const float air = max(clouds.hfAir, 0.0);
    const float h = (p.y - clouds.hfBaseY) / max(clouds.hfFalloff, 1e-3);
    if (h > 24.0) return air;// e^-24 ≈ 0 — no mist left this high
    const float base = clouds.hfDensity * exp(-max(h, 0.0));
    const float amt  = clamp(clouds.hfNoiseAmount, 0.0, 1.0);
    // Smooth fog, no churn: mix(1, n·2, 0) is exactly 1 for any finite n, so
    // the fBm below would be built and then thrown away — and it is thrown away
    // on every scene that leaves hfNoiseAmount at its default, which is most of
    // them, once per froxel in BOTH froxel passes. amt is a UBO scalar, so the
    // branch is uniform across the dispatch and costs nothing where it fails.
    if (amt <= 0.0) return max(base, 0.0) + air;
    // Wind-scrolled fBm churns the patches (shares the cloud wind vector).
    const vec3  wind = vec3(clouds.wind.x, 0.0, clouds.wind.z) * time;
    const float n    = cloudValueFbm((p + wind) * 0.02);// ~50 m mist features
    return max(base * mix(1.0, n * 2.0, amt), 0.0) + air;
}

// ParticleField density volumes — particleDensity(p), bindings 67/68. Included
// HERE rather than beside each includer so mediumExtinction's two terms travel
// together and no shader can end up with one and not the other.
#include "particle_density.glsl"

// Near-field extinction σ_t for the heterogeneous froxels: height fog + dust.
// The far cloud march (cloud_march.comp) already integrates the cloud over the
// WHOLE 0→far ray — including in front of near surfaces and when the camera is
// inside the deck — and composites it via compositeClouds(). Folding
// cloudDensity into the froxels too would double-count that cloud in the
// 0–512 m overlap, so the two volumes split cleanly by phenomenon: froxels own
// the near-ground mist, the far march owns the cloud (no 512 m seam because the
// cloud is never split across it).
//
// PLUS the ParticleField density volumes (plan §3.3): dust is a σ_t term like
// any other, so adding it here is the whole of "dust occludes, glows and tints"
// — froxel_inject scatters clustered lights through it, froxel_integrate
// attenuates transmittance through it, and the surface path reads that
// transmittance back out of the LUT. particleDensity() is exactly 0.0 when no
// field has a density representation this frame.
float mediumExtinction(vec3 p, float time) {
    return heightFogDensity(p, time) + particleDensity(p);
}
