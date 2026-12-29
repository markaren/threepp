// THE FAST MODE's sun: what its two passes tell one another and the shade (VulkanRenderer::setFastMode). fast_sun.comp casts a
// ray at every pixel, and fast_sun_even.comp takes the rays of the frames and of the pixels round about together.
//
// THE WAY TO THE SUN HAS TWO PARTS. What stands in the far part throws a shadow whose soft edge is wider than a pixel or two,
// for the sun is a disc. All that lies within the width of that edge sees about as much of the sun, whatever surface it is on,
// and so the pixels there share their rays: a blade of grass has too few of its own. The shadow of what is nearer is sharper
// than a pixel can show, and each surface has its own.
//
// Between them, in directUImage (which holds the denoiser's light in the other modes):
//   x   what the near part lets through of the sun, -1 where nobody looked: the far part was shut
//   y   what the far part lets through
//   z   how far off the thing is that stands in the far part, 0 without one
//   w   0 where there is nothing to ask: no surface, or one that faces away. 1 where there is, 2 where what the last ray met
//       moves
// The outcome, in momentsImage (the denoiser's variance), and next frame its history:
//   x   what the two parts let through, twelve bits each
//   y   how many frames each of them is the mean of, five bits each (0: nobody knows), and over these how far off the thing
//       in the far part is, its logarithm in fourteen (0: nothing there)
// as whole numbers under 2^24, which a float holds exactly.
//
// Needs the camera block and the push block.

#ifndef THREEPP_FAST_SUN_GLSL
#define THREEPP_FAST_SUN_GLSL

const float kSunFarEdge = 1.5;// the least half-width, in pixels, of a soft edge from the far part

// The size of a pixel on a surface `dist` in front of the eye.
float sunPixel(float dist) {
    return (cam.camAux.x > 0.5 ? 1.0 : dist) * 2.0 * cam.projInverse[1][1] / max(float(pc.height), 1.0);
}
// Where the far part begins, for a surface `dist` in front of the eye. A sun that is a point has no soft edges, and no far part.
float sunFarFrom(float dist) {
    return pc.sunTanHalfAngle > 0.0 ? kSunFarEdge * sunPixel(dist) / pc.sunTanHalfAngle : 1e30;
}

struct SunSeen {
    float near, nearN;// what the part lets through, and of how many frames that is the mean
    float far, farN;
    float met;
};
const float kSunAll = 16777215.0;// (packed: both let all of it through)

vec2 sunPack(SunSeen s) {
    const uvec2 v = uvec2(clamp(vec2(s.near, s.far), 0.0, 1.0) * 4095.0 + 0.5);
    const uint  t = s.met > 0.0 ? uint(clamp((log2(s.met) + 10.0) * 409.0 + 0.5, 1.0, 16383.0)) : 0u;
    return vec2(float(v.x | v.y << 12u), float(uint(s.nearN + 0.5) | uint(s.farN + 0.5) << 5u | t << 10u));
}
SunSeen sunUnpack(vec2 packed) {
    const uvec2 u = uvec2(packed);
    const uint  t = u.y >> 10u;
    return SunSeen(float(u.x & 4095u) / 4095.0, float(u.y & 31u), float(u.x >> 12u) / 4095.0, float((u.y >> 5u) & 31u),
                   t == 0u ? 0.0 : exp2(float(t) / 409.0 - 10.0));
}
// For the shade: how much of the sun is seen.
float sunShare(float packed) {
    const uint u = uint(packed);
    return float(u & 4095u) * float(u >> 12u) * (1.0 / (4095.0 * 4095.0));
}

#endif// THREEPP_FAST_SUN_GLSL
