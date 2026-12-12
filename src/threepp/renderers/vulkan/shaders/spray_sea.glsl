// The sea the spray leaves and falls back on: the surface water_displace.comp draws (cascades 0 and 1: the waves with
// a shape of their own; the finest cascade's ripples are under a parcel's size) and the measure foam_crest.comp breaks
// its crests by. Rest coordinates are the ocean's own xz (the ocean stands unturned: SpraySolver::plan).
#ifndef THREEPP_SPRAY_SEA_GLSL
#define THREEPP_SPRAY_SEA_GLSL

#include "spray_common.glsl"
#include "ocean_cascade.glsl"// oceanC1Domain, oceanC1World, sampleBicubicRG(Lod), OceanHull, hullLocal

layout(set = 0, binding = 0) uniform sampler2D seaHeight0;// .r height, .g dDx/dz
layout(set = 0, binding = 1) uniform sampler2D seaDisp0;  // Dx, Dz
layout(set = 0, binding = 2) uniform sampler2D seaJac0;   // dDx/dx, dDz/dz
layout(set = 0, binding = 3) uniform sampler2D seaHeight1;
layout(set = 0, binding = 4) uniform sampler2D seaDisp1;
layout(set = 0, binding = 5) uniform sampler2D seaJac1;

float seaCwmLimit(float trA, float detA, float lMax) {// water_displace.comp's cwmLimit
    const float c = 1.0 - 0.1;
    float r = 1e30;
    if (abs(detA) < 1e-8) {
        if (trA < 0.0) r = -c / trA;
    } else {
        const float disc = trA * trA - 4.0 * detA * c;
        if (disc >= 0.0) {
            const float q  = -0.5 * (trA + (trA >= 0.0 ? 1.0 : -1.0) * sqrt(disc));
            const float r1 = q / detA, r2 = (q != 0.0) ? c / q : 1e30;
            if (r1 > 0.0) r = min(r, r1);
            if (r2 > 0.0) r = min(r, r2);
        }
    }
    return min(lMax, r);
}

float seaGate(float h, vec2 r, float km, vec2 range) {
    return km > 0.0 ? smoothstep(range.x, range.y, km * sqrt(h * h + dot(r, r))) : 0.0;
}
float seaBound(float h, vec2 r, float km, float gate) {// water_displace.comp's boundHeight
    const float ke = km * (1.0 + 3.0 * gate), a = sqrt(h * h + dot(r, r));
    return 0.5 * ke * min(1.0, 0.44 / max(ke * a, 1e-6)) * (h * h - dot(r, r));
}

// Where the water of rest point q stands: xz its displacement (drawn), y its height over the rest plane.
vec3 seaPoint(SprayGlobals G, vec2 q) {
    vec3  d = vec3(0.0);
    float gate = 0.0, jxx = 0.0, jzz = 0.0, jxz = 0.0;
    const float ws = G.sea0.z;
    if ((G.sea3.x & 1u) != 0u) {
        const float it  = 1.0 / G.sea0.x;
        const vec2  uv  = q * it;
        const vec2  hg  = textureLod(seaHeight0, uv, 0.0).rg * it;
        const vec2  dxz = textureLod(seaDisp0, uv, 0.0).rg * it;
        const vec2  j   = textureLod(seaJac0, uv, 0.0).rg * it;
        const float h   = hg.x * ws, m = G.sea0.w > 0.0 ? seaGate(h, dxz * ws, G.sea1.x, vec2(0.055, 0.11)) : 0.0;
        gate = max(gate, m);
        d += vec3(dxz.x, h + (G.sea1.x > 0.0 ? seaBound(h, dxz * ws, G.sea1.x, m) : 0.0), dxz.y);
        jxx += j.x; jzz += j.y; jxz += hg.y;
    }
    if ((G.sea3.x & 2u) != 0u) {
        const float it  = 1.0 / G.sea0.y;
        const vec2  uv  = oceanC1Domain(q) * it;
        const vec2  hg  = textureLod(seaHeight1, uv, 0.0).rg * it;
        const vec2  dxz = oceanC1World(textureLod(seaDisp1, uv, 0.0).rg) * it;
        const vec2  j   = textureLod(seaJac1, uv, 0.0).rg * it;
        const float h   = hg.x * ws, m = G.sea0.w > 0.0 ? seaGate(h, dxz * ws, G.sea1.y, vec2(0.10, 0.20)) : 0.0;
        const float cs = kOceanCascade1RotCos, sn = kOceanCascade1RotSin;
        gate = max(gate, m);
        d += vec3(dxz.x, h + (G.sea1.y > 0.0 ? seaBound(h, dxz * ws, G.sea1.y, m) : 0.0), dxz.y);
        jxx += cs * cs * j.x + 2.0 * cs * sn * hg.y + sn * sn * j.y;
        jzz += sn * sn * j.x - 2.0 * cs * sn * hg.y + cs * cs * j.y;
        jxz += cs * sn * (j.y - j.x) + (cs * cs - sn * sn) * hg.y;
    }
    const float l = seaCwmLimit(jxx + jzz, jxx * jzz - jxz * jxz, 1.0 + G.sea0.w * gate);
    return vec3(d.x * l, d.y, d.z * l);
}

// The water's height (world) over the world point xz.
float seaHeightAt(SprayGlobals G, vec2 xz) {
    if (G.sea3.z == 0u) return G.seaAt.w;
    const vec2 x = xz - G.seaAt.xz;
    vec2 q = x;
    vec3 p = seaPoint(G, q);
    q = x - p.xz;
    p = seaPoint(G, q);
    q = x - p.xz;
    return G.seaAt.y + seaPoint(G, q).y;
}

// grad D at rest point q, band-limited as the whitecaps' is (foam_crest.comp's gradD).
void seaGradD(SprayGlobals G, vec2 q, out float jxx, out float jzz, out float jxz) {
    jxx = 0.0; jzz = 0.0; jxz = 0.0;
    if ((G.sea3.x & 1u) != 0u) {
        const float it = 1.0 / G.sea0.x;
        const vec2  jd = sampleBicubicRG(seaJac0, q * it) * it;
        jxx += jd.x; jzz += jd.y;
        jxz += sampleBicubicRG(seaHeight0, q * it).g * it;
    }
    if ((G.sea3.x & 2u) != 0u) {
        const float it = 1.0 / G.sea0.y;
        const vec2  uv = oceanC1Domain(q) * it;
        const vec2  jd = sampleBicubicRGLod(seaJac1, uv, G.sea2.x) * it;
        const float o  = sampleBicubicRGLod(seaHeight1, uv, G.sea2.x).g * it;
        const float cs = kOceanCascade1RotCos, sn = kOceanCascade1RotSin;
        jxx += cs * cs * jd.x + 2.0 * cs * sn * o + sn * sn * jd.y;
        jzz += sn * sn * jd.x - 2.0 * cs * sn * o + cs * cs * jd.y;
        jxz += cs * sn * (jd.y - jd.x) + (cs * cs - sn * sn) * o;
    }
}

// How much of a crest's spray is there to see from `dist` metres: all of it near by, half at fifty-five metres, a fifth at a
// hundred, next to nothing at the window's edge. What the wind holds up between the eye and a far crest is the haze's to show.
float sprayFarSeen(SprayGlobals G, float dist) {
    const float over = max(dist - G.window.w, 0.0) / 30.0;
    return (1.0 - smoothstep(0.25 * G.window.z, 0.5 * G.window.z, dist)) / (1.0 + pow(over, 1.5));
}

#endif
