// The cloud shadow map's frame, shared by the pass that writes it
// (cloud_shadow.comp) and every reader (cloud_shadow_sample.glsl): a square on the
// layer's underside. A point's place in it is where the sun ray through the point
// meets that plane. With a deck 500 m up and the sun at 45 degrees that is 500 m
// from straight overhead, and several kilometres under a low sun.
//
// The includer declares `clouds` (cloud_ubo.glsl), `cam` (camera_ubo.glsl) and
// `lights` (lights_ubo.glsl).

#ifndef CLOUD_SHADOW_FRAME_GLSL
#define CLOUD_SHADOW_FRAME_GLSL

const float kCloudShadowHalfExt = 4000.0;// metres (8 km square)
const int   kCloudShadowRes     = 512;

// The sun the clouds are lit by and shade from: the first directional light.
vec3 cloudSunDir() {
    return (lights.dirCount > 0u) ? normalize(lights.dirLights[0].direction) : normalize(vec3(0.3, 0.85, 0.2));
}
// A sun lower than this (the sine, 2.9 degrees) shades as from here: its rays run
// ever longer in the layer, and the map is taken no flatter.
const float kCloudShadowLow = 0.05;
vec2 cloudShadowPlane(vec3 P, vec3 L) {
    return P.xz + L.xz * ((cloudShellBottom() - P.y) / max(L.y, kCloudShadowLow));
}
// Centred on the camera's own place, held to whole texels: a centre that slides
// between them samples the field somewhere else every frame, and the shadows crawl.
vec2 cloudShadowCentre(vec3 L) {
    const float texel = 2.0 * kCloudShadowHalfExt / float(kCloudShadowRes);
    return floor(cloudShadowPlane(cam.viewInverse[3].xyz, L) / texel + 0.5) * texel;
}

#endif// CLOUD_SHADOW_FRAME_GLSL
