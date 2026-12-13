// The light at a point in the cloud layer, for the frame's march
// (cloud_march_ray.glsl) and the path tracer's (path_trace.comp).
//
// A cloud's droplets absorb next to nothing: light goes on scattering until it
// leaves, and the light that bounced many times is most of what a thick cloud
// shows. A march that follows the first bounce alone gets a quarter of it. These
// forms were fitted to a reference that follows every bounce through this same
// field (Monte Carlo, delta tracking): two views, four suns from 10 to 45 degrees,
// at this thickness and a quarter of it.
//
// One factor is not from there. A clear day's sun brings six or seven times the
// sky's light, and scenes are lit with about two, a sun of 3 over an environment of
// 1: clouds lit to the letter come out as dull as that. The sun on them is taken pi
// times as strong, which restores the proportion.

#ifndef CLOUD_LIGHT_GLSL
#define CLOUD_LIGHT_GLSL

#include "hg_phase.glsl"

// Optical depth from p toward the sun: five samples that reach 940 m, each standing
// for a stretch 1.7 times the last. A low sun crosses that much cloud.
float cloudSunDepth(vec3 p, vec3 sunDir, float time, float filterLen) {
    float depth = 0.0, at = 0.0, len = 50.0, gap;
    for (int j = 0; j < 5; ++j) {
        depth += len * kCloudSigmaMul * cloudDensityFiltered(p + sunDir * (at + 0.5 * len), time, max(filterLen, 0.35 * len), gap);
        // Past 60 the second term below is under e^-7.5 of the sun.
        if (depth > 60.0) break;
        at += len;
        len *= 1.7;
    }
    return depth;
}

float cloudPhase(float mu, float spread) {
    return 0.5 * (hgPhase(mu, 0.80 * spread) + hgPhase(mu, -0.15 * spread));
}
// The sun's light a point sends along the view ray, per unit of the sun's colour (mu
// = the cosine between the two). First the light straight from the sun; then all that
// comes after some bounces, which sinks eight times as deep and has nearly forgotten
// where it came from (Wrenninge's octaves; a third one fits no better).
float cloudSunLight(float depth, float mu) {
    return PI * (exp(-depth) * cloudPhase(mu, 1.0) + 0.9 * exp(-0.125 * depth) * cloudPhase(mu, 0.15));
}
// The sky's light at a height: how far it is from the light below the layer to the
// light above it. Neither end is reached: the droplets mix the two.
float cloudSkyShare(float y) {
    return 0.17 + 0.75 * clamp((y - clouds.bottomY) / max(clouds.topY - clouds.bottomY, 1.0), 0.0, 1.0);
}

#endif// CLOUD_LIGHT_GLSL
