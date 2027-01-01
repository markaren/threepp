// What the layers of the blur hold (dof_setup, dof_down) and how it is read back.
// Radii in half-res px.
#ifndef DOF_RADIUS_GLSL
#define DOF_RADIUS_GLSL

// How much of a pixel the blurred layers take over from the sharp picture, by its
// radius in full-res px. They are made at half the extent, so nothing below half a
// pixel is theirs, and from 2 px on all of it.
float dofShare(float fullRadius) {
    return smoothstep(0.5, 2.0, fullRadius);
}

// Each layer is held twice. Once colour · share and the share; and once what the
// points give each pixel that their discs reach, which is that over the disc's area
// (times kHold², and in exposed light, pc.exposure, so that a half float holds it well). Any mean of texels of the
// latter is exact where all their discs reach: where a dark twig almost in focus
// shares one with the bright sky behind it, the sky, spread over a disc a thousand
// times as large, counts for a thousandth. (`least`, a radius: of what is almost in
// focus there is so little that a smaller one must not decide for the whole texel.)
// How far they reach is the ratio of the two: for the share, and for the light,
// which may have another mean of its own (a lamp before a dark wall). However far
// that is, what the texel gives all pixels together is its colour · share.
const float kHold = 8.0;
const float kLeastNear = 0.35;
const float kLeastFar  = 1.0;
float dofHold(float radius, float least) {
    const float r = max(radius, least);
    return kHold * kHold / (r * r);
}
// What a layer's colour · share and share are multiplied by.
vec4 dofThin(float radius, float least) {
    return vec4(vec3(dofHold(radius, kLeastNear)), dofHold(radius, least));
}
float dofLuma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// The radius squared of the share (x) and of the light (y), 0 where there is none.
vec2 dofRadii2(vec4 whole, vec4 thin) {
    const float l = dofLuma(thin.rgb);
    const float s = thin.a > 0.0 ? kHold * kHold * whole.a / thin.a : 0.0;
    return vec2(s, l > 0.0 ? kHold * kHold * dofLuma(whole.rgb) / l : s);
}

// Where the two differ the texel holds two surfaces, and the brighter says how far
// the light reaches. So it is read as two halves: one with the light, as far as that
// reaches, and a dark one at the radius that then gives the share's (x dark, y light,
// squared). Of one surface both are its own. Read as one, a branch two pixels wide
// before the sky would be there where it fills a texel and gone where it lies
// across two.
vec2 dofTwo2(vec4 whole, vec4 thin, float least) {
    const vec2 r2 = dofRadii2(whole, thin);
    if (r2.x <= 0.0) return vec2(0.0);
    return vec2(1.0 / max(2.0 / r2.x - 1.0 / max(r2.y, least * least), 4.0 / (pc.maxCoc * pc.maxCoc)), r2.y);
}

// Level 0 holds them all, a coarser one those from here on.
float dofLevelFrom(int level) {
    return level == 0 ? 0.0 : 0.6 * exp2(float(level));
}

// The share of a point with this radius that is in the level.
float dofInLevel(float radius, int level) {
    const float from = dofLevelFrom(level);
    return level == 0 ? 1.0 : smoothstep(0.8 * from, 1.2 * from, radius);
}

#endif
