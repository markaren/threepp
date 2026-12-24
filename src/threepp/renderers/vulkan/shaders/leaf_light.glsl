#ifndef LEAF_LIGHT_GLSL
#define LEAF_LIGHT_GLSL

// The light a leaf (MaterialWithTranslucency) passes on to its other side, as an albedo: a Lambertian lobe on the far
// side of the surface, pi * translucency * albedo * tint, which is the term the deferred shade adds for a card lit from
// behind (translucency * tint * light * cos, with no 1/pi). It is scaled as a whole (not clamped per channel, which
// would shift its hue) until no channel reflects (kd) and transmits more than 98 %. One rule for every ray that meets
// a leaf: the path tracer's, the bounce's and the probes'.
//
// The includer declares PI.
vec3 leafThrough(float translucency, vec3 tint, vec3 albedo, vec3 kd) {
    const vec3 kt   = PI * translucency * albedo * tint;
    const vec3 room = max(vec3(0.98) - kd, vec3(0.0));
    float      sc   = 1.0;
    for (int c = 0; c < 3; ++c)
        if (kt[c] > room[c]) sc = min(sc, room[c] / kt[c]);
    return kt * sc;
}

#endif// LEAF_LIGHT_GLSL
