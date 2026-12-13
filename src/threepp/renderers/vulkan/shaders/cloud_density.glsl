// Shared analytic cloud DENSITY field (Nubis/HZD-lite, procedural).
//
// The single world-space density function that couples the far-field cloud
// march (cloud_march.comp) with the near-field heterogeneous froxels (Phase C)
// — a fly-through is seamless only because both volumes sample THIS function.
// A Perlin-Worley-style fBm remapped by coverage, shaped by a height gradient
// (puffy base → wispy top) and eroded at the edges by a higher-frequency Worley
// fBm — the classic Decima/Horizon recipe, evaluated ANALYTICALLY (hash value +
// cellular noise) so there are NO baked 3D texture assets (reuse-first repo).
// Wind scrolls the field and evolveSpeed advances an independent phase so the
// clouds churn rather than merely translate.
//
// REQUIRES a `clouds` uniform block in scope (binding 58) with fields
// bottomY/topY/coverage/density/evolveSpeed/wind — declared by every includer
// (deferred_shade.comp, cloud_march.comp).

float cloudHash13(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}
vec3 cloudHash33(vec3 p) {
    p = vec3(dot(p, vec3(127.1, 311.7, 74.7)),
             dot(p, vec3(269.5, 183.3, 246.1)),
             dot(p, vec3(113.5, 271.9, 124.6)));
    return fract(sin(p) * 43758.5453123);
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
// Inverted Worley (cellular) F1 — bright cores, dark cell walls: the classic
// cauliflower erosion shape. The 27 cells are met nearest first, and a row or a
// cell whose nearest face is already farther than the point found is not hashed:
// the same minimum from about a third of the hashes.
float cloudWorley(vec3 p) {
    const vec3 id = floor(p);
    const vec3 fp = fract(p);
    const vec3 side = mix(vec3(1.0), vec3(-1.0), lessThan(fp, vec3(0.5)));// toward the nearer neighbour
    const vec3 nearF = min(fp, 1.0 - fp), farF = max(fp, 1.0 - fp);
    const vec3 near2 = nearF * nearF, far2 = farF * farF;
    float d = 1.0;
    for (int k = 0; k < 3; ++k) {
        const float bz = k == 0 ? 0.0 : (k == 1 ? near2.z : far2.z);
        if (bz >= d) break;
        const float gz = k == 0 ? 0.0 : (k == 1 ? side.z : -side.z);
        for (int j = 0; j < 3; ++j) {
            const float by = bz + (j == 0 ? 0.0 : (j == 1 ? near2.y : far2.y));
            if (by >= d) break;
            const float gy = j == 0 ? 0.0 : (j == 1 ? side.y : -side.y);
            for (int i = 0; i < 3; ++i) {
                const float bx = by + (i == 0 ? 0.0 : (i == 1 ? near2.x : far2.x));
                if (bx >= d) break;
                const vec3 g = vec3(i == 0 ? 0.0 : (i == 1 ? side.x : -side.x), gy, gz);
                const vec3 r = g + cloudHash33(id + g) - fp;
                d = min(d, dot(r, r));
            }
        }
    }
    return 1.0 - clamp(sqrt(d), 0.0, 1.0);
}
float cloudRemap(float v, float a, float b, float c, float d) {
    return c + (clamp(v, a, b) - a) * (d - c) / max(b - a, 1e-5);
}
// What is left of a noise octave whose cells are cellSize metres across when the
// field is read at one point per filterLen metres: all of it while the cells are
// well resolved, none once they are not (the caller takes the octave's mean).
float cloudOctaveShare(float cellSize, float filterLen) {
    return 1.0 - smoothstep(0.5 * cellSize, 1.5 * cellSize, filterLen);
}
// The far end of the cloud layer (m), and how much of a cloud t metres away is
// still seen through the air in front of it. What the air takes away gives way to
// the sky behind, which already holds the light the whole length of air scatters,
// so far clouds sink into the horizon and the layer has no visible end.
const float kCloudFarEnd = 42000.0;
float cloudSeenThroughAir(float t) {
    return exp(-t * 2.2e-5) * (1.0 - smoothstep(0.25 * kCloudFarEnd, kCloudFarEnd, t));
}
// Base and crown heights drift over a couple of kilometres by up to this share of
// the layer's thickness, up and down: at one height for all, a camera level with
// either saw every cloud to the horizon cut off along one ruled line. bottomY and
// topY are the means, so a march spans cloudShellBottom()..cloudShellTop().
const float kCloudHeightDrift = 0.12;
float cloudShellBottom() { return clouds.bottomY - kCloudHeightDrift * max(clouds.topY - clouds.bottomY, 1.0); }
float cloudShellTop()    { return clouds.topY    + kCloudHeightDrift * max(clouds.topY - clouds.bottomY, 1.0); }
// Density at a world point (0 outside the shell). time drives wind + evolution.
// filterLen: the distance (m) one sample stands for; noise octaves finer than that
// are replaced by their mean, where a point sample of them would be a random draw
// (and cost 27 hashes). 0 = every octave.
// gap: how far the base noise is under the coverage threshold (0 = in a cloud, or
// held at 0 by the height profile); the march strides over clear air by it.
float cloudDensityFiltered(vec3 p, float time, float filterLen, out float gap) {
    gap = 0.0;
    const float thick = max(clouds.topY - clouds.bottomY, 1.0);
    const float h01   = (p.y - clouds.bottomY) / thick;
    if (h01 < -kCloudHeightDrift || h01 > 1.0 + kCloudHeightDrift) return 0.0;
    const vec3 wind = vec3(clouds.wind.x, 0.0, clouds.wind.z) * time;
    const vec3 evo  = vec3(0.0, clouds.evolveSpeed * time * 6.0, 0.0);
    // Base shape ~ 1.6 km features: a four-octave fBm. Coverage carves the layer:
    // higher coverage → more of the field survives. The octaves still to come can
    // add no more than `rest`, so clear air is known from the first ones.
    const float threshold = 1.0 - clamp(clouds.coverage, 0.0, 1.0);
    vec3  q    = (p + wind) * 0.00075 + evo * 0.00075;
    float base = 0.0, amp = 0.5, cell = 1.0 / 0.00075, rest = 0.9375;
    for (int i = 0; i < 4; ++i) {
        const float share = cloudOctaveShare(cell, filterLen);
        base += amp * (share > 0.0 ? mix(0.5, cloudValueNoise(q), share) : 0.5);
        rest -= amp;
        if (base + rest <= threshold) {
            gap = threshold - (base + 0.5 * rest);
            return 0.0;
        }
        q *= 2.02; amp *= 0.5; cell /= 2.02;
    }
    // Height profile: rounded, puffy toward the base, tapering to wisps up top.
    const vec2  ground = (p.xz + wind.xz) * 0.00045;
    const vec2  relief = 2.0 * smoothstep(0.2, 0.8, vec2(cloudValueNoise(vec3(ground, 3.5)),
                                                         cloudValueNoise(vec3(ground.yx, 8.5)))) - 1.0;
    const float foot   = kCloudHeightDrift * relief.x;
    const float crown  = 1.0 + kCloudHeightDrift * relief.y;
    const float grad   = smoothstep(foot, foot + 0.12, h01) * (1.0 - smoothstep(crown - 0.45, crown, h01));
    const float shape = cloudRemap(base, threshold, 1.0, 0.0, 1.0) * grad;
    if (shape <= 0.0) return 0.0;
    // Detail erosion at the edges (~120 m features), scrolling faster than base:
    // an inverted-Worley fBm. Every octave adds, so a sum past the shape has
    // already eroded the point away.
    const vec3 d = (p + wind * 2.0) * 0.008 + evo * 0.004;
    const float kWorleyMean = 0.48;
    const vec3  weight = vec3(0.625, 0.25, 0.125), freq = vec3(1.0, 2.03, 4.01);
    float det = 0.0;
    for (int i = 0; i < 3; ++i) {
        const float share = cloudOctaveShare(125.0 / freq[i], filterLen);
        det += weight[i] * (share > 0.0 ? mix(kWorleyMean, cloudWorley(d * freq[i]), share) : kWorleyMean);
        if (shape <= det * 0.45) return 0.0;
    }
    return clamp(cloudRemap(shape, det * 0.45, 1.0, 0.0, 1.0), 0.0, 1.0) * clouds.density;
}
float cloudDensity(vec3 p, float time) {
    float gap;
    return cloudDensityFiltered(p, time, 0.0, gap);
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

// σ per unit cloud density, for the march, the shadow map and the path tracer.
const float kCloudSigmaMul = 0.05;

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
