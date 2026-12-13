// Cloud shadow transmittance at a world point (bilinear from the cloud shadow
// map, binding 65), along the sun ray through it. 1.0 (full sun) when clouds or
// shadows are off and above the clouds; the map's outer fifth fades to it.
//
// The deferred shade (deferred_shade_10_lighting_utils.glsl) and
// particle_light.comp include it after declaring what it reads: `clouds`
// (cloud_ubo.glsl), `cam` (camera_ubo.glsl), `lights` (lights_ubo.glsl) and
// cloudShadowTex.

#ifndef CLOUD_SHADOW_SAMPLE_GLSL
#define CLOUD_SHADOW_SAMPLE_GLSL

#include "cloud_shadow_frame.glsl"

float cloudShadowSample(vec3 worldPos) {
    if (clouds.shadowActive < 0.5 || worldPos.y >= cloudShellTop()) return 1.0;
    const vec3  L   = cloudSunDir();
    const vec2  q   = (cloudShadowPlane(worldPos, L) - cloudShadowCentre(L)) / kCloudShadowHalfExt;
    const float rim = max(abs(q.x), abs(q.y));
    if (rim >= 1.0) return 1.0;
    const float T = textureLod(cloudShadowTex, q * 0.5 + 0.5, 0.0).r;
    // The map holds the whole layer's depth; a point inside it has part of it above.
    const float above = min((cloudShellTop() - worldPos.y) / (cloudShellTop() - cloudShellBottom()), 1.0);
    return mix(above < 1.0 ? pow(max(T, 1e-4), above) : T, 1.0, smoothstep(0.8, 1.0, rim));
}

#endif// CLOUD_SHADOW_SAMPLE_GLSL
