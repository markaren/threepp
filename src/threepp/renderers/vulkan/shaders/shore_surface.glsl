// The drawn sea as the shore's passes read it (shore_source.comp, shore_wash.comp): the surface at a rest point
// and the swash's level. Needs the ocean's displace set (height0 .. displace2), ocean_cascade.glsl,
// ocean_shore_depth.glsl and a push block `pc` with tileSize0..2, waveScale, choppiness, cascadeMask, depthAddr.
#ifndef THREEPP_SHORE_SURFACE_GLSL
#define THREEPP_SHORE_SURFACE_GLSL

float sampleBicubicR1(sampler2D tex, vec2 uv) { return sampleBicubicRG(tex, uv).r; }

// The drawn surface's (D.x, eta, D.z) at rest point q: water_displace.comp's
// sampleDisplacement without its per-vertex mip levels (the window's texels are
// finer than any spacing those serve).
// Each cascade scaled by its gain over the bed g (as water_displace.comp
// scales it); `incoming` is the same surface before the depth has taken
// anything from it: the waves as they arrive from deep water, the long
// cascades turned by the bed and spread or gathered by it (the bend: read at
// W, their displacement turned with their crests, times their refraction
// factors), not yet shoaled or held under the limit.
float gChopY = 0.0;// the chop's share of the last surfaceAt's height
vec3 surfaceAt(vec2 q, vec3 g, OceanShoreBend bd, vec3 clim, out vec3 incoming) {
    vec3 c0 = vec3(0.0), c1 = vec3(0.0), c2 = vec3(0.0);
    if ((pc.cascadeMask & 1u) != 0u) {
        const float inv = 1.0 / pc.tileSize0;
        const vec2  uv  = (q + bd.d.xy) * inv;
        c0.y = sampleBicubicR1(height0, uv) * inv;
        c0.xz = oceanShoreTurn(bd.turn.xy, sampleBicubicRG(displace0, uv)) * inv;
    }
    if ((pc.cascadeMask & 2u) != 0u) {
        const float inv = 1.0 / pc.tileSize1;
        const vec2  uv  = oceanC1Domain(q + bd.d.zw) * inv;
        c1.y = sampleBicubicR1(height1, uv) * inv;
        c1.xz = oceanShoreTurn(bd.turn.zw, oceanC1World(sampleBicubicRG(displace1, uv))) * inv;
    }
    if ((pc.cascadeMask & 4u) != 0u) {// (the chop: bent over the near window)
        const float inv = 1.0 / pc.tileSize2;
        const vec2  uv  = (q + bd.d2) * inv;
        c2.y = textureLod(height2, uv, 0.0).r * inv;
        c2.xz = oceanShoreTurn(bd.turn2, textureLod(displace2, uv, 0.0).rg) * inv;
    }
    const vec3 k = vec3(pc.choppiness, pc.waveScale, pc.choppiness);
    incoming = (bd.amp.x * clim.x * c0 + bd.amp.y * clim.y * c1 + bd.amp.z * clim.z * c2) * k;
    gChopY = g.z * c2.y * k.y;
    return (g.x * c0 + g.y * c1 + g.z * c2) * k;
}

// The water's level over the rest at a texel where the depth holds the long waves
// down: the swash, as water_displace.comp draws it (its four taps, `taken` what
// the depth takes of the two long cascades).
float swashAt(vec2 q, OceanShoreBend bd, vec2 taken, vec3 clim, float hsLong, float depthFar) {
    float eta = 0.0;
    const vec3 edge = oceanShoreEdge(pc.depthAddr, q);
    const vec2 at   = q + edge.xy;
    if (any(notEqual(edge.xy, vec2(0.0)))) {// over land: all of it as it is at the water's edge
        bd    = oceanShoreBend(pc.depthAddr, at);
        taken = clim.xy * max(bd.amp.xy - oceanShoreGainWith(pc.depthAddr, at, bd.amp).xy, vec2(0.0));
    }
    const vec2 off[4] = vec2[4](vec2(kSwashSpread, 0.0), vec2(-kSwashSpread, 0.0), vec2(0.0, kSwashSpread), vec2(0.0, -kSwashSpread));
    for (int k = 0; k < 4; ++k) {
        const vec2 p = at + off[k];
        if ((pc.cascadeMask & 1u) != 0u) eta += taken.x * textureLod(height0, (p + bd.d.xy) / pc.tileSize0, 0.0).r / pc.tileSize0;
        if ((pc.cascadeMask & 2u) != 0u) eta += taken.y * textureLod(height1, oceanC1Domain(p + bd.d.zw) / pc.tileSize1, 0.0).r / pc.tileSize1;
    }
    eta = 0.25 * pc.waveScale * eta + oceanSurfRunup(pc.depthAddr, at, bd.amp * clim);
    return oceanSwashLevel(edge.z * eta, hsLong, depthFar);
}

#endif// THREEPP_SHORE_SURFACE_GLSL
