// THE GROUND THE SEA WETS: sand, rock and quay beside the waterline are darker
// and glossier up to where the waves reach, and the bed in the shallows with
// them. Read by gbuffer.frag (what the camera sees) and by the deferred shade's
// traced hits (the bed through the water, the shore in a reflection).
//
// Needs ocean_shore_depth.glsl's extensions (scalar, buffer_reference, int64).
// The shore's windows lie along world x and z, so this holds for a Y-up water
// (the host passes address 0 for any other).

#ifndef THREEPP_OCEAN_SHORE_WET_GLSL
#define THREEPP_OCEAN_SHORE_WET_GLSL

#include "ocean_shore_depth.glsl"

const float kWetRunup  = 0.75;// how high a sea keeps its shores damp before it has been watched, times the long waves' Hs
const float kWetAlbedo = 0.46;// a soaked porous surface's albedo, as a share of its dry one
// The roughness a film of water leaves on ground this rough when dry: it lies flat on smooth stone, and follows the grain of
// soil and gravel (as a mirror on them it read as torn foil).
float oceanWetRough(float dry) { return min(dry, mix(0.16, 0.40, smoothstep(0.35, 0.95, dry))); }

float oceanWetNoise(vec2 p) {
    const ivec2 i = ivec2(floor(p));
    const vec2  f = p - vec2(i);
    const vec2  u = f * f * (3.0 - 2.0 * f);
    float v[4];
    for (int c = 0; c < 4; ++c) {
        const ivec2 q = i + ivec2(c & 1, c >> 1);
        uint h = uint(q.x) * 0x8da6b343u ^ uint(q.y) * 0xd8163841u;
        h ^= h >> 15; h *= 0x2c1b3c6du;
        h ^= h >> 12; h *= 0x297a2d39u;
        h ^= h >> 15;
        v[c] = float(h) * (1.0 / 4294967296.0);
    }
    return mix(mix(v[0], v[1], u.x), mix(v[2], v[3], u.x), u.y);
}

// At a world point p, the water's rest level restY: .x how soaked (0..1), .y
// how much of a film stands on it (0..1). From what the waves have done there
// (oceanShoreWetTops): under the film's top the ground still runs with the last
// wave, and shines; from there to the damp's top it dries, from the top down.
vec2 oceanShoreWet(uint64_t addr, vec3 p, float restY) {
    if (addr == 0ul) return vec2(0.0);
    const float h = p.y - restY;
    OceanShoreDepth b = OceanShoreDepth(addr);
    const float hsL = length(b.hs.xy);
    // (the bed of deeper water is drawn as it is lit; and what always stands under water is soaked, whatever the table says)
    const float bed = smoothstep(-2.0 * hsL - 1.8, -2.0 * hsL - 0.6, h);
    if (hsL < 0.02 || h > 2.2 * hsL + 1.5 || bed <= 0.0) return vec2(0.0);
    if (h < -1.2 * hsL - 0.6) {
        float at;
        oceanShoreFarDepth(addr, p.xz, at);
        return vec2(bed * at, 0.0);
    }
    vec2  wet  = vec2(0.0);
    float left = 1.0;// the near window's over the far one's
    for (uint k = 0u; k < 2u && left > 0.0; ++k) {
        float wgt;
        const vec2 tops = oceanShoreWetTops(addr, k, p.xz, wgt);
        if (wgt <= 0.0) continue;
        const float share = left * wgt;
        left -= share;
        if (h > tops.y) {// (what lies under the rest level is soaked, out in open water too)
            if (h < 0.0) wet.x += share;
            continue;
        }
        // The waves reach unevenly along a shore: the damp's edge is scalloped.
        const float n = 0.65 * oceanWetNoise(p.xz / 2.3) + 0.35 * oceanWetNoise(p.xz / 0.6 + 17.0);
        const float x = (h - tops.x) / max(tops.y - tops.x, 0.06) + 0.5 * n * smoothstep(0.0, 0.1, h - tops.x);
        const float s = 1.0 - smoothstep(0.30, 1.0, x);
        // (the film thins before it goes; damp rock keeps a little of its shine)
        wet += share * vec2(s, max(1.0 - smoothstep(-0.05, 0.05, h - tops.x), 0.35 * s));
    }
    // (no film stands on ground that stays under water: it has no surface of its own to shine)
    wet.x *= bed;
    wet.y *= smoothstep(-1.2 * hsL - 0.15, -0.8 * hsL - 0.05, h);
    return wet;
}

#endif// THREEPP_OCEAN_SHORE_WET_GLSL
