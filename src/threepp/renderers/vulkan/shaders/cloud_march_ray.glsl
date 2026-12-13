// The cloud layer along one ray (VulkanRenderer::setClouds): shared by the picture's
// half-res march (cloud_march.comp) and the panorama reflections read
// (cloud_sky.comp).
//
// The includer defines PI and declares `clouds` (cloud_ubo.glsl), `lights`
// (lights_ubo.glsl) and envTex, the prefiltered environment.

#ifndef CLOUD_MARCH_RAY_GLSL
#define CLOUD_MARCH_RAY_GLSL

#include "cloud_layer.glsl"

vec3 cloudEnv(vec3 dir, float lod) {
    // scene.environmentRotation (world -> env) and environmentIntensity.
    if ((lights.envKnobFlags & 1u) != 0u) dir = mat3(lights.envRotC0, lights.envRotC1, lights.envRotC2) * dir;
    const float u = 0.5 + atan(dir.z, dir.x) / (2.0 * PI);
    const float v = 0.5 + asin(clamp(dir.y, -1.0, 1.0)) / PI;
    return textureLod(envTex, vec2(u, v), lod).rgb * lights.airEnvIntensity;// clouds are air
}
#include "hg_phase.glsl"

// The far-field cloud march. ro/rd = world ray; tSceneMax caps to the nearest
// opaque surface (depth-aware clipping — a drone above the deck sees clouds
// BETWEEN it and the ground); pixelAngle = metres one ray of the picture spans per
// metre of distance; minStep = the shortest stretch (m); jit = the ray's blue noise.
// Returns vec4(scat, T); outMeanDepth = extinction-weighted mean march
// distance (for temporal reprojection), outEnd = where the ray leaves the shell.
// outMeanDepth = -1 when the ray never enters the shell (geometry fully in front):
// the caller must SKIP temporal reprojection then — a zero depth would reproject the
// CAMERA POSITION through prevVP and inherit whatever stale history lives at that
// garbage UV (the chase-cam ghost trails).
//
// The ray is cut into stretches with one sample each, placed by blue noise. A
// stretch is short inside a cloud, and in clear air as long as the base noise is
// far from making one. Both grow with distance, as a pixel does. Equal steps over
// the whole ray put a near-level one's samples 875 m apart from the first metre:
// a grainy stripe at eye level for a camera inside the layer.
vec4 cloudMarch(vec3 ro, vec3 rd, float maxLod, float jit, float tSceneMax, float pixelAngle, float minStep,
                out float outMeanDepth, out float outEnd) {
    outMeanDepth = -1.0;
    outEnd       = 0.0;
    const float dy = abs(rd.y) < 1e-5 ? 1e-5 : rd.y;
    const float tA = (cloudShellBottom() - ro.y) / dy;
    const float tB = (cloudShellTop() - ro.y) / dy;
    const float t0 = max(min(tA, tB), 0.0);
    outEnd = min(max(tA, tB), kCloudFarEnd);
    const float t1 = min(outEnd, tSceneMax);
    if (t1 <= t0) return vec4(0.0, 0.0, 0.0, 1.0);

    const int   STEPS = 96;// a bound; most rays meet a cloud or the shell's end far sooner

    vec3 sunDir = (lights.dirCount > 0u) ? normalize(lights.dirLights[0].direction)
                                         : normalize(vec3(0.3, 0.85, 0.2));
    vec3 sunCol = (lights.dirCount > 0u) ? lights.dirLights[0].color : vec3(1.6);
    const vec3  ambTop = cloudEnv(vec3(0.0, 1.0, 0.0), max(maxLod - 1.0, 0.0));
    const vec3  ambBot = cloudEnv(vec3(0.0, -0.3, 0.0), maxLod) * 0.6 + lights.ambient;
    const float mu    = dot(rd, sunDir);
    const float phase = mix(hgPhase(mu, 0.80), hgPhase(mu, -0.15), 0.5) * 4.0 * PI;

    vec3  scat  = vec3(0.0);
    float T     = 1.0;// through the cloud alone
    float cover = 0.0;// what the cloud hides of the sky behind it
    float depthSum = 0.0, wSum = 0.0;
    const float time      = clouds.timeSec;
    const float lightStep = 90.0;

    float s = t0, gap = 0.0;
    for (int i = 0; i < STEPS && s < t1; ++i) {
        // The pace that still reaches t1 with the stretches left, each longer than
        // the last by the same factor.
        const float from = max(s, 500.0);
        const float pace = from * (pow(max(t1 / from, 1.0), 1.0 / float(STEPS - i)) - 1.0);
        const float fine = max(minStep * max(1.0, s / 2400.0), pace);
        // 1400 m per unit of noise: the fBm climbs faster than that in under 1 % of places.
        const float dt = min(max(fine, min(gap * 1400.0, 600.0)), t1 - s);
        const float t  = s + fract(jit + float(i) * 0.6180339887) * dt;
        const vec3  p  = ro + rd * t;
        const float filterLen = max(t * pixelAngle, 0.25 * fine);
        const float dens = cloudDensityFiltered(p, time, filterLen, gap);
        s += dt;
        if (dens > 0.001) {
            const float sigma = dens * kCloudSigmaMul;
            float sunDepth = 0.0;
            for (int j = 0; j < 5; ++j) {
                const vec3 lp = p + sunDir * (float(j) + 0.5) * lightStep;
                float unused;
                sunDepth += cloudDensityFiltered(lp, time, max(filterLen, 0.55 * lightStep), unused);
                // Density is non-negative, so this partial sum is a lower bound
                // on the sun optical depth and the taps we skip could only
                // darken sunT further. The cut sits at 12 and not at the usual
                // 8 because what gets dropped is not exp(-τ) but
                // sunCol · exp(-τ) · phase, and phase peaks near 22.8 in the
                // forward-scatter lobe: at 8 that gain lifts the residual back
                // to a percent of a step's radiance, visible as a flat wash on
                // the sun-facing side of a thick core that swims as the cloud
                // churns. At 12 it is ~1e-4 of sunCol, against the ambient term
                // added on the next line that is orders larger.
                if (sunDepth * kCloudSigmaMul * lightStep > 12.0) break;
            }
            const float sunT   = exp(-sunDepth * kCloudSigmaMul * lightStep);
            const float powder = 1.0 - exp(-dens * 3.2);
            const vec3  sunLit = sunCol * (sunT * phase * mix(1.0, powder, 0.6));
            const vec3  amb    = mix(ambBot, ambTop, clamp((p.y - clouds.bottomY) /
                                     max(clouds.topY - clouds.bottomY, 1.0), 0.0, 1.0));
            const vec3  src    = sunLit + amb;
            const float stepT  = exp(-sigma * dt);
            const float w      = T * (1.0 - stepT);
            const float seen   = w * cloudSeenThroughAir(t);
            scat  += src * seen;
            cover += seen;
            depthSum += t * w;
            wSum     += w;
            T    *= stepT;
            if (T < 0.02) break;
        }
    }
    // Empty shell: reproject at MID-shell — a stable far point. NEVER t0 (t0
    // can be ~0 with the camera under the deck → camera-position reprojection).
    outMeanDepth = (wSum > 1e-5) ? depthSum / wSum : 0.5 * (t0 + t1);
    return vec4(scat, 1.0 - cover);
}

#endif// CLOUD_MARCH_RAY_GLSL
