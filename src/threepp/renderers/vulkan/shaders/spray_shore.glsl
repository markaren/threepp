// Where the sea strikes the shore: what shore_source.comp read off the waves along
// the line where the drawn water meets the rock now (ocean_shore_depth.glsl's
// OceanShoreDriveTable), as spray_break.comp counts it and spray_spawn.comp throws
// it. Both of the shore's windows: the near one at a quarter of a metre, the far
// one, at two, past it.
#ifndef THREEPP_SPRAY_SHORE_GLSL
#define THREEPP_SPRAY_SHORE_GLSL

#include "spray_common.glsl"
#include "ocean_shore_depth.glsl"

// The windows' shares, after the crests' in G.weights: a float for each of 256 x 256 cells, then for 256 blocks.
uint sprayShoreBase(uint k) { return (1u + k) * 65792u; }
// Texels a side of a cell.
uint sprayShoreCell(uint res) { return max(res / 256u, 1u); }

struct SprayStrike {
    float share;// metres of rock struck here, times how hard, thinned by the distance; 0: none
    float drive;// m: how high the water stands that strikes it
    vec2  n;    // into the rock
    float slope;// rad: how steeply it is thrown
    vec3  at;   // where, world
    float far;  // how many times further off than full detail reaches
};
const float kCrestDrops = 8.0;// how many more, and as much smaller, the drops are that a breaking crest tears off (kCrestThrow)
const float kStrikeBand = 2.2;// m: about how wide the water is that is thrown (shore_source.comp)
const SprayStrike kNoStrike = SprayStrike(0.0, 0.0, vec2(0.0), 0.0, vec3(0.0), 1.0);

// Window k's texel t, with a point of its own in it (u, 0..1). Nothing here knows the time: when, where and how
// hard is the wave's alone (shore_source.comp, THE STRIKE).
SprayStrike sprayStrike(SprayGlobals G, uint k, uvec2 t, vec2 u) {
    SprayStrike s = kNoStrike;
    OceanShoreDepth b = OceanShoreDepth(G.shoreSea);
    const uint res = b.res;
    const OceanShoreWindow w = b.win[k];
    if (w.live < 0.5 || t.x >= res || t.y >= res) return s;
    const uint i = oceanShoreWetIndex(oceanShoreWetOrigin(w), ivec2(t), int(res)) + k * res * res;
    const uint d = oceanShoreDriveTable(G.shoreSea, res).v[i];
    if (d == 0u) return s;
    float bearing, level;
    oceanShoreDriveUnpack(d, s.drive, bearing, s.slope, level);
    s.n = vec2(cos(bearing), sin(bearing));
    const vec2 q = vec2(w.originX, w.originZ) + (vec2(t) + u) * w.texel;
    if (k == 1u) {// (the near window has its own)
        const OceanShoreWindow nw = b.win[0];
        const vec2 e = abs((q - vec2(nw.originX, nw.originZ)) / (nw.texel * float(res)) - 0.5);
        if (nw.live > 0.5 && max(e.x, e.y) < 0.5) return s;
    }
    s.at = vec3(q.x + G.seaAt.x, G.seaAt.y + level, q.y + G.seaAt.z);
    s.far = max(length(s.at - G.eye.xyz) / max(G.shore.w, 1.0), 1.0);
    s.share = (w.texel * w.texel / kStrikeBand) * s.drive * s.drive * pow(s.far, -1.3);
    if (s.slope < 0.4) s.share *= kCrestDrops;
    return s;
}

#endif
