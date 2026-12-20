// The light the scene's point and spot lights bring to a place in the spray (spray_light.comp, spray_publish.comp).
#ifndef THREEPP_SPRAY_LAMPS_GLSL
#define THREEPP_SPRAY_LAMPS_GLSL

// x a world place; `through`: what spray lies between it and each lamp is looked for on the grid. The light as the sun's
// has it (particlefield_billboard.vert): `once` scattered toward the eye by the two forward lobes and dimmed as a
// shadow, `many` times scattered and dimmed as diffusion is. A lamp seen through a thin veil makes it glow. Nothing but
// spray stands in a lamp's way here: the scene casts no shadow into it. The eye is the main view's.
void sprayLampLight(SprayGlobals G, vec3 x, bool through, out vec3 once, out vec3 many) {
    once = vec3(0.0);
    many = vec3(0.0);
    SprayLamps  L  = SprayLamps(G.sources + uint64_t(kSprayLampsAt));
    const int   n  = int(G.envRow[2].w + 0.5);
    const vec3  rd = normalize(x - G.eye.xyz + vec3(0.0, 1e-6, 0.0));
    const float h  = 1.0 / G.gridLo.w;
    for (int i = 0; i < n; ++i) {
        const SprayLamp l  = L.v[i];
        const vec3      to = l.at.xyz - x;
        const float     d  = max(length(to), 1e-3);
        const vec3      w  = to / d;
        // The shade's own falloff, range and cone (gi_bounce.glsl, deferred_shade).
        float e = 1.0 / max(l.colour.w == 2.0 ? d * d : pow(d, l.colour.w), 0.01);
        if (l.at.w > 0.0) {
            const float q = d / l.at.w, q2 = q * q, k = max(1.0 - q2 * q2, 0.0);
            e *= k * k;
        }
        if (l.toward.w > 0.5) e *= smoothstep(l.cone.x, l.cone.y, dot(-w, l.toward.xyz));
        const vec3 E = l.colour.rgb * e;
        if (!(max(E.r, max(E.g, E.b)) > 1e-5)) continue;
        float tau = 0.0;
        if (through) {
            float t = 0.35 * h, step = 0.7 * h;
            for (int k = 0; k < 10 && t < d; ++k) {
                tau += spraySigma(G, x + w * t, G.gridLo.xyz) * step;
                t += 0.5 * step;
                step *= 1.32;
                t += 0.5 * step;
            }
        }
        const float ct = clamp(dot(rd, w), -1.0, 1.0), g1 = l.cone.z, g2 = 0.3;
        const float p1 = (1.0 - g1 * g1) / pow(max(1.0 + g1 * g1 - 2.0 * g1 * ct, 1e-3), 1.5);
        const float p2 = (1.0 - g2 * g2) / pow(max(1.0 + g2 * g2 - 2.0 * g2 * ct, 1e-3), 1.5);
        // (the sun's shares: sprayOnce, sprayLie in spray_globals.glsl)
        once += E * (sprayOnce(p1, p2) * exp(-tau));
        many += E * (sprayLie(w.y) / (1.0 + 0.45 * tau));
    }
}

#endif
