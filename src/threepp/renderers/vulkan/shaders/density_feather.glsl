// The edge feather of a density volume: the weight every march multiplies a
// sample's density by (the deferred shade's, the medium's shadow toward a light,
// the path tracer's), and smoke_glow.comp a cell's, so that a fire's light is of
// the smoke that is drawn.
//
// The outermost 4.5 % at a face fades to zero. A medium that is still dense
// where its box stops DRAWS THE BOX: a hard-edged slab with straight sides and
// a flat top, which is what a plume that drifted against its own volume looked
// like. Real media fall off at their boundary; this is that falloff. A grid
// smoke's SOLID floor (ParticleField::GridSmoke::solidFloor) is not such an
// edge: the smoke rests on it, and a fade there held the smoke above the ground
// by 4.5 % of the box's height.
#ifndef THREEPP_DENSITY_FEATHER_GLSL
#define THREEPP_DENSITY_FEATHER_GLSL

// `tt` is the sample's position in the box, [0, 1]^3.
float pdEdgeFeather(vec3 tt, bool solidFloor) {
    vec3 lo = smoothstep(vec3(0.0), vec3(0.045), tt);
    if (solidFloor) lo.y = 1.0;
    const vec3 fw = lo * smoothstep(vec3(0.0), vec3(0.045), 1.0 - tt);
    return fw.x * fw.y * fw.z;
}

#endif// THREEPP_DENSITY_FEATHER_GLSL
