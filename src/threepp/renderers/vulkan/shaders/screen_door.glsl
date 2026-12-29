// The screen-doors of the G-buffer pass: a hash per pixel and frame, and the share of the pixels a mesh fading from one
// level of detail to the next is drawn on. Included after raster_camera_ubo.glsl by gbuffer.frag and gbuffer_vis.frag,
// which must drop the same pixels.

#ifndef SCREEN_DOOR_GLSL
#define SCREEN_DOOR_GLSL

#include "vulkan_shared.h"// kLodFade*

// Per-pixel, per-frame hash in [0,1) for the stochastic alpha-blend screen-
// door. Folds the Halton sub-pixel jitter AND a frame counter (prevJitter.w)
// into the seed so the dither pattern decorrelates over time and the temporal
// accumulator / TAA resolve it toward the true alpha-weighted blend instead of
// a fixed grid. The counter is not redundant with the jitter: the raster
// jitter is ZEROED under gbuf-MSAA without an upscaler (rasterJitterOn), and
// jitter-only seeding froze the dither bit-identical every frame there — a
// permanent static screen-door instead of a converging blend.
// `seed` separates the screen-doors that share this hash: the LOD crossfade
// below uses its own, so a fading BLEND surface keeps alpha x fade coverage
// instead of the two thresholds cutting the same pixels.
uint screenDoorHash(vec2 fragXY, vec2 jitter, float frameSalt, uint seed) {
    uint h = uint(fragXY.x) * 1973u + uint(fragXY.y) * 9277u
           + floatBitsToUint(jitter.x) * 26699u
           + floatBitsToUint(jitter.y) * 53401u
           + uint(frameSalt) * 15731u + seed;
    h ^= h >> 16; h *= 0x7feb352du;
    h ^= h >> 15; h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

float alphaHash(vec2 fragXY, vec2 jitter, float frameSalt) {
    return float(screenDoorHash(fragXY, jitter, frameSalt, 0x9e3779b9u)) / 4294967296.0;
}

// Dithered LOD crossfade (vulkan_shared.h, kLodFade*): whether this pixel is
// one of the share the entry draws this frame. Integer cut against the hash
// scaled to [0, kLodFadeSteps): the two sides of a pair compare the SAME value
// with the same cut, one keeping below it and one at or above it, so their
// union is every pixel and their intersection none, whatever the fade.
bool lodFadeKeeps(uint fadeBits) {
    uint scaled, lowBits;
    umulExtended(screenDoorHash(gl_FragCoord.xy, cam.jitter.xy, cam.prevJitter.w, 0x85ebca6bu),
                 kLodFadeSteps, scaled, lowBits);
    const uint cut = (fadeBits & kLodFadeCutMask) >> kLodFadeCutShift;
    return (fadeBits & kLodFadeComplement) != 0u ? scaled >= cut : scaled < cut;
}

#endif// SCREEN_DOOR_GLSL
