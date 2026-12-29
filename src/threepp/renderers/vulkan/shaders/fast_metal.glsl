// THE FAST MODE's metals: what their two passes tell one another and the shade (VulkanRenderer::setFastMode). fast_metal.comp
// casts a ray at every pixel of a metal, to where the surface reflects the eye, and fast_metal_even.comp takes the rays of the
// pixels round about and of the frames before together.
//
// A METAL HAS NO DIFFUSE: all it shows is what it reflects. Of any other surface the reflection is a few percent of what is seen,
// and a ray for every four pixels does for it (fast_light.comp). On steel turned in the hand the grain of four pixels is the first
// thing one sees.
//
// THE SKY IN A REFLECTION IS NOT A RAY'S TO BRING. It is looked up at every pixel, where the pixel's own normal looks
// (fastSkyLobe), and the rays tell how much of it is seen. To a ray a sky of bright windows in dark walls is one or the other.
//
// Between the two, in images that hold nothing any more or yet when they run:
//   outImage         xyz what stands where the ray went, the sky left out, w how likely it was to go there, per solid angle; 0 of
//                    a pixel that had none
//   demodColorImage  xy the way it went (octahedral), z how far it got, kMetalSky where it got out to the sky, w how bright the sky
//                    is that way
//   reflAuxImage     what this frame's rays come to for a pixel, its own and those round about: xyz the light, w how much is seen of the
//                    sky that it reflects; 0 of a pixel that none told
// And the outcome, in demodColorImage at last, over the ways, for the shade, which hands it on in reflAuxImage to the next frame:
//   xyz what the surface reflects, but the sky, w how much is seen of the sky it reflects; and in their signs how many frames they
//   are the mean of (metalPack)

#ifndef THREEPP_FAST_METAL_GLSL
#define THREEPP_FAST_METAL_GLSL

// The metals these are: all but the smoothest, whose one mirror ray is the shade's (mirrorShare). By the G-buffer's numbers.
bool fastMetal(float metalness, float roughness) { return metalness > 0.5 && roughness > 0.08; }

const float kMetalSky    = 6.0e4;
const float kMetalFrames = 16.0;// (at the most, what the signs hold)

vec4 metalPack(vec3 light, float seen, float frames) {
    const uint n = uint(clamp(frames, 1.0, kMetalFrames) - 0.5);
    const vec4 v = vec4(clamp(light, vec3(1e-4), vec3(6.0e4)), clamp(seen, 1e-4, 1.0));// (no 0, which has no sign)
    return mix(v, -v, notEqual(uvec4(n) & uvec4(1u, 2u, 4u, 8u), uvec4(0u)));
}
float metalFrames(vec4 packed) { return 1.0 + dot(vec4(lessThan(packed, vec4(0.0))), vec4(1.0, 2.0, 4.0, 8.0)); }

#endif// THREEPP_FAST_METAL_GLSL
