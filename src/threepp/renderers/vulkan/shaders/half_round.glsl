// A value kept in a half float image and changed by a little every step (a
// decay, a count-down, a flow that turns toward another) has to be rounded
// right on average, or its rate depends on the step. A store that rounds
// toward zero takes up to a whole half-float step more than it was asked to,
// each time; one that rounds to the nearest takes nothing once the change is
// under half of one. halfRound rounds it here instead, up as often as it is
// near the upper of the two half floats round it, so the store has nothing
// left to round, whichever way the device does it.
//
// What a half float holds is left as it is: zero stays zero, and a value that
// is stored again unchanged does not wander. Under 2^-4 the step stays what it
// is there, 2^-14 (6e-5), so a fading value reaches zero in the end and does
// not trail through the subnormals.
#ifndef HALF_ROUND_GLSL
#define HALF_ROUND_GLSL

// Four numbers in [0, 1), the same for the same key (pcg4d, Jarzynski and
// Olano 2020).
vec4 halfRoundNoise(uvec4 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    v ^= v >> 16u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    return vec4(v >> 8u) * (1.0 / 16777216.0);
}

vec4 halfRound(vec4 x, vec4 noise) {
    const uvec4 e    = max((floatBitsToUint(x) >> 23u) & 0xffu, uvec4(123u));// the exponent, at least 2^-4's
    const vec4  unit = uintBitsToFloat((e - 10u) << 23u);                    // the half float's step there
    const vec4  q    = x / unit;
    const vec4  k    = floor(q);
    return (k + vec4(lessThan(noise, q - k))) * unit;
}

vec2 halfRound(vec2 x, vec2 noise) { return halfRound(vec4(x, 0.0, 0.0), vec4(noise, 0.0, 0.0)).xy; }

#endif
