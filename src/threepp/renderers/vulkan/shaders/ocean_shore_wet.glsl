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

const float kWetRunup  = 0.75;// the wet band's top over the rest level, times the long waves' Hs
const float kWetAlbedo = 0.46;// a soaked porous surface's albedo, as a share of its dry one
const float kWetRough  = 0.32;// the roughness a film of water leaves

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
// how much of a film stands on it (0..1: most just above the water, thinning up
// the band; none under it, where there is no surface of its own to shine).
vec2 oceanShoreWet(uint64_t addr, vec3 p, float restY) {
    if (addr == 0ul) return vec2(0.0);
    const float h = p.y - restY;
    OceanShoreDepth b = OceanShoreDepth(addr);
    const float hsL = length(b.hs.xy);
    if (hsL < 0.02) return vec2(0.0);
    const float top = kWetRunup * hsL;
    if (h > 1.5 * top + 0.1) return vec2(0.0);
    float wgt;
    const float d = oceanShoreDepthAt(addr, p.xz, wgt);
    // Only at the shore: not a deck over deep water, nor a hull offshore.
    wgt *= 1.0 - smoothstep(0.6, 1.8, d);
    if (wgt <= 0.0) return vec2(0.0);
    // The waves reach unevenly along a shore: the band's edge is scalloped.
    const float n = 0.65 * oceanWetNoise(p.xz / 2.3) + 0.35 * oceanWetNoise(p.xz / 0.6 + 17.0);
    const float t = top * (0.82 + 0.36 * n) + 0.04;
    // Soaked as far as the waves come now and again; above that it dries from
    // the top down, so the band has no edge of its own.
    const float wet  = wgt * (0.45 * (1.0 - smoothstep(0.30 * t, 0.62 * t, h)) + 0.55 * (1.0 - smoothstep(0.45 * t, t + 0.04, h)));
    // (graded over the whole band: a sharp level would cut every bump of the
    // ground out as an island of dry shine)
    const float film = wet * smoothstep(-0.08, 0.0, h) * (1.0 - smoothstep(0.0, 1.2 * t, h));
    return vec2(wet, film);
}

#endif// THREEPP_OCEAN_SHORE_WET_GLSL
