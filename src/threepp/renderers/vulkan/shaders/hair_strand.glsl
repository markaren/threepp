// Hair cards (MaterialDesc.hair > 0): the strand's direction on the G-buffer.
//
// A hair card carries a clump of strands along its v; the strand is the one
// direction the hair shading needs beyond the normal. gbuffer.frag takes it
// from the screen derivatives of the position and the uv (dP/dv, the same
// solve as its normal-map TBN) and stores it as ONE number, its angle in the
// plane of the shading normal, in the uv attachment's .a (the occlusion a hair
// material does not use: a hair pixel's matAo is 1). deferred_shade reads it
// back against the normal it reads from the same G-buffer texel. Both ends
// build the same frame from that normal (Duff et al. 2017's branchless basis;
// an rgba16f normal rounds well inside its one seam, at n.z = 0).
#ifndef HAIR_STRAND_GLSL
#define HAIR_STRAND_GLSL

void hairFrame(vec3 n, out vec3 b1, out vec3 b2) {
    const float s = n.z >= 0.0 ? 1.0 : -1.0;
    const float a = -1.0 / (s + n.z);
    const float b = n.x * n.y * a;
    b1 = vec3(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    b2 = vec3(b, s + n.y * n.y * a, -n.y);
}

// The strand (root to tip, unit, in the plane of n) as a number in [0, 1).
float hairEncodeStrand(vec3 n, vec3 strand) {
    vec3 b1, b2;
    hairFrame(n, b1, b2);
    const float ang = atan(dot(strand, b2), dot(strand, b1));// -pi..pi
    return fract(ang * (1.0 / 6.28318530718) + 1.0);
}

vec3 hairDecodeStrand(vec3 n, float code) {
    vec3 b1, b2;
    hairFrame(n, b1, b2);
    const float ang = code * 6.28318530718;
    return normalize(b1 * cos(ang) + b2 * sin(ang));
}

#endif
