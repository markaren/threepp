// Spray (ParticleField::Spray, SpraySolver.hpp): water thrown into the air, as parcels of drops.
//
// The pool is a ring of `capacity` slots, three vec4 each, that only the device reads or writes:
//   [0] xyz where the parcel is (world), w the radius it has spread to (m)
//   [1] xyz its velocity (m/s), w its age (s); below 0: thrown that long ago within this frame, not moved yet
//   [2] x its life (s; 0 = no parcel), y its drops' diameter once they have broken up (mm),
//       z its water, as the area its drops hide from straight on (m^2), w its kind and its own random number (the fraction)
// A frame is: the breaking crests' map (spray_break), the new parcels (spray_spawn), one step of every parcel with
// its water put on the light grid (spray_update), the light through that grid (spray_light), the parcels in order
// from far to near (spray_sort_*) and, in that order, the field's positions and what its sprites are lit by
// (spray_publish). Everything is plain buffers by device address but the sea's textures (spray_sea.glsl).
#ifndef THREEPP_SPRAY_COMMON_GLSL
#define THREEPP_SPRAY_COMMON_GLSL

#extension GL_EXT_scalar_block_layout                    : require
#extension GL_EXT_buffer_reference                       : require
#extension GL_EXT_buffer_reference2                      : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#include "spray_globals.glsl"

layout(push_constant, scalar) uniform SprayPc {
    uint64_t globals;
    uint     mode;
    uint     shift;// the sort's digit
    uint     flip; // the sort's direction: 0 keysA -> keysB
    uint     n;
} pc;

// The ring's words: where the next frame's parcels start, where this one's do, how many its crests throw, parcels alive.
// Then what the shore throws, a word for each of its windows.
const uint kRingHead = 0u, kRingBase = 1u, kRingCrest = 2u, kRingAlive = 3u, kRingShore = 4u;

// The kinds: a handful of drops with the air between them (0), and what a wave thrown up a rock is made of: the milky
// body of it, and the single drops in it and round its edge.
const float kSprayBody = 1.0, kSprayDrops = 2.0;

uvec3 sprayHash3(uvec3 v) {// pcg3d (Jarzynski and Olano 2020)
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
vec3 sprayRnd3(uvec3 v) { return vec3(sprayHash3(v) >> 8u) * (1.0 / 16777216.0); }

// Smooth noise along a line and time, -1..1: what makes a sheet break into jets instead of a fog.
float sprayNoise2(vec2 p, uint stream) {
    const vec2  i = floor(p), f = p - i, u = f * f * (3.0 - 2.0 * f);
    const ivec2 c = ivec2(i);
    const float a = sprayRnd3(uvec3(c, stream)).x, b = sprayRnd3(uvec3(c + ivec2(1, 0), stream)).x;
    const float d = sprayRnd3(uvec3(c + ivec2(0, 1), stream)).x, e = sprayRnd3(uvec3(c + ivec2(1, 1), stream)).x;
    return 2.0 * mix(mix(a, b, u.x), mix(d, e, u.x), u.y) - 1.0;
}

// The fall speed of a drop of diameter d (mm) in still air (m/s): Atlas et al. 1973 over 0.1 mm, Stokes' d^2 under it.
float sprayFallSpeed(float d) {
    return d > 0.12 ? max(9.65 - 10.3 * exp(-0.6 * d), 0.065) : max(30.0 * d * d * 0.15, 0.004);
}

// The light grid, read at a place (voxels), outside it 0.
float spraySigma(SprayGlobals G, vec3 x, vec3 lo) {
    const vec3  g = (x - lo) * G.gridLo.w - 0.5;
    const ivec3 b = ivec3(floor(g)), n = ivec3(G.gridN.xyz);
    if (any(lessThan(b, ivec3(0))) || any(greaterThanEqual(b, n - 1))) return 0.0;
    const vec3  f = g - vec3(b);
    const int   i = b.x + n.x * (b.y + n.y * b.z), dy = n.x, dz = n.x * n.y;
    SprayFloat  s = SprayFloat(G.sigma);
    return mix(mix(mix(s.v[i], s.v[i + 1], f.x), mix(s.v[i + dy], s.v[i + dy + 1], f.x), f.y),
               mix(mix(s.v[i + dz], s.v[i + dz + 1], f.x), mix(s.v[i + dz + dy], s.v[i + dz + dy + 1], f.x), f.y), f.z);
}

#endif
