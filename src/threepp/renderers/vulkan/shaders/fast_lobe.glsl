// THE FAST MODE's rays into a surface's reflection: the ways one may go, and how much two of them count for one another
// (fast_light.comp, fast_metal.comp and their evening passes).

#ifndef THREEPP_FAST_LOBE_GLSL
#define THREEPP_FAST_LOBE_GLSL

// A way the surface sends the ray along V, drawn from its lobe (GGX of alpha a, the normals V sees: Dupuy and Benyoub 2023).
vec3 lobeWay(vec3 V, vec3 N, float a, vec2 xi) {
    const vec3  T = normalize(abs(N.y) < 0.99 ? vec3(N.z, 0.0, -N.x) : vec3(0.0, -N.z, N.y)), B = cross(N, T);
    const vec3  v = normalize(vec3(a * dot(V, T), a * dot(V, B), max(dot(V, N), 1e-3)));
    const float phi = TWO_PI * xi.x, z = (1.0 - xi.y) * (1.0 + v.z) - v.z, r = sqrt(max(1.0 - z * z, 0.0));
    const vec3  h = vec3(r * cos(phi), r * sin(phi), z) + v;
    const vec3  L = reflect(-V, normalize(T * (a * h.x) + B * (a * h.y) + N * max(h.z, 1e-4)));
    return dot(L, N) > 0.0 ? L : reflect(-V, N);
}
// How likely it is to be L, per solid angle.
float lobeChance(vec3 V, vec3 N, float a, vec3 L) {
    const float nv = max(dot(N, V), 1e-3), nh = clamp(dot(N, normalize(V + L)), 0.0, 1.0), a2 = a * a;
    const float d  = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d) * smithG1(nv, a2) / (4.0 * nv);
}
// How much of what a surface reflects one beside it reflects too: what their lobes have in common, by the cosine between their
// normals. The light all round is the same for two that lean this way and that; a reflection turns by twice as much as the normal.
float lobeLike(float facing, float a) { return exp(-2.0 * max(1.0 - facing, 0.0) / (a * a + 2e-3)); }

// How bright the sky is along L.
float skyBright(vec3 L, float lod, float intensity) {
    return lum3(sampleEnvLod(L, lod) * intensity + lights.ambient + hemiAmbient(L));
}

#endif// THREEPP_FAST_LOBE_GLSL
