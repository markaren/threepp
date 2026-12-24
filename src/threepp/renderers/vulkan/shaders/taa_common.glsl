// Shared by the two passes of the built-in TAA, taa_change.comp and
// taa_resolve.comp.

#ifndef THREEPP_TAA_COMMON_GLSL
#define THREEPP_TAA_COMMON_GLSL

// A width and a height packed as w | h << 16.
uvec2 unpackDims(uint packed) { return uvec2(packed & 0xFFFFu, packed >> 16u); }

// How the sky moves at `uv`, a place in the picture without the jitter: the way
// back to where it was last frame, in UV (y down). Reprojected at the far plane
// (reversed Z: z = 0), so this is what the camera's turning does to everything.
vec2 taaSkyMotionUv(vec2 uv, mat4 skyReproj) {
    const vec2 ndc  = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    const vec4 clip = skyReproj * vec4(ndc, 0.0, 1.0);
    return abs(clip.w) > 1e-6 ? (clip.xy / clip.w - ndc) * vec2(0.5, -0.5) : vec2(0.0);
}

// The same for the surface a motion G-buffer tap at `uv` shows. The sky draws
// nothing, so its texels keep the clear: zero in all four channels. Geometry
// always has its previous depth in .ba: something that rides along with the
// camera, with no motion at all, is not taken for sky.
vec2 taaMotionUv(vec4 motionTap, vec2 uv, mat4 skyReproj) {
    return all(equal(motionTap, vec4(0.0))) ? taaSkyMotionUv(uv, skyReproj) : motionTap.xy * vec2(0.5, -0.5);
}

// Inside the picture, so there is a last frame to read there.
bool taaOnScreen(vec2 uv) { return all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0))); }

// The variation image counts in frames of a 60 fps picture; dtFrames in 90 fps
// ones (see TaaResolve::recordResolve).
const float kTaaFramesPerStep = 1.5;

// The least history that neighbours moving apart can leave, in frames:
// taa_change.comp stores it as the share kTaaLeastHistory / frames, so that 8 bits
// hold it.
const float kTaaLeastHistory = 2.0;

// Two depths (reversed Z) belong to one surface if the farther is at least this
// share of the nearer: some three percent of the distance. (Of the way to the far
// plane for an orthographic camera, which tells fewer surfaces apart.)
const float kTaaSameDepth = 0.97;

// taa_change.comp follows the light in tiles this wide, in texels of the input:
// its workgroups.
const float kTaaTile = 8.0;

#endif// THREEPP_TAA_COMMON_GLSL
