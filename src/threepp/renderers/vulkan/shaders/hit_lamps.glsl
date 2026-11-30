// Every lamp of the scene at a traced hit: the lights a reflection hit, a GI
// hit, a probe ray's hit or a path vertex is lit by when the scene has lamps
// the lights UBO did not take. Included by gi_bounce.glsl after its pick
// weights; the includer declares what that file asks for.
//
// The lights UBO holds the eight strongest point lights and the eight
// strongest spot lights. A hit lit from those lists alone is unlit by the
// ninth lamp on: a street of lamps in wet asphalt, the bounce off the wall
// under any lamp past the first eight, the same wall in a path-traced
// reference. The cluster-light buffer has every lamp of the scene, strongest
// first, so a hit takes its lights from that whenever a lit lamp was left out
// of the UBO (lampsPastUbo).
//
// pickHitLights weighs every light at the hit (the directional lights, then
// the lamps that can reach it) by what it delivers there, unshadowed, and
// hands back a selection: the `exact` heaviest, each to be shaded as it is,
// and one more drawn from all the others by weighted reservoir, to be shaded
// times (the others' weight sum / its own weight). The selection's shades then
// add up to the sum over every light in expectation, and to exactly that sum
// when no more than `exact` lights reach the hit.
//
// Why some are kept exact: one pick out of ten lamps that each give a tenth of
// the light is a tenfold spike nine frames in ten dark, and a mirror shows it
// as it is (nothing filters a near-mirror reflection in space, and its history
// is short). The few heaviest lamps carry most of the light at any one point;
// with those shaded every frame the pick's noise is left on the weak rest.
// A reflection hit keeps kReflHitLampExact, so at most that many + 1 shadow
// rays. A GI hit, a probe ray's hit and a path vertex keep none: what they
// feed is averaged wide and long, one ray.
//
// The weight is lightPickWeight's measure off the cluster record, and where
// the surface is one-sided to light (not a path vertex, whose BSDF may pass
// it) times N.L: a lamp behind the hit's surface weighs nothing, as it shades
// to nothing.
//
// The lamps that can reach a hit: with GI_BOUNCE_LAMP_GRID defined (the
// includer binds the cluster grid, binding 48: the deferred shade) the lamps
// of the hit's lamp-grid cell (cluster_lights.glsl), so a hit weighs the
// lamps about it and its cost does not grow with the scene; in a full cell
// and past the grid, every lit lamp of the buffer. There a lamp also weighs
// nothing past its cullRadius (lampPastReach), where the screen grid gives
// the primary shade none of it, so a surface and its reflection end a lamp at
// the same place; a hit that loops lamps (hitLampsLooped) stops there too, so
// the loop and the selection are estimates of one sum.
// Without the grid (the probe rays, the path tracer) the buffer itself is
// walked and no lamp is cut short. With GI_BOUNCE_LAMP_STRATA defined as well
// (the probe rays, whose store averages over many frames) a buffer of more
// than twice that many lamps is not walked whole: one lamp from each of that
// many equal stretches of it is weighed, standing for its stretch.

#ifndef HIT_LAMPS_GLSL
#define HIT_LAMPS_GLSL

const int kReflHitLampExact = 3;
const int kGiHitLampExact   = 0;

// lights.hitLampInfo (VulkanGpuLayouts.hpp): bit 8 = a lit lamp was left out
// of the UBO's lists; bits 0-1 = the judge switch THREEPP_VK_HIT_LAMPS (0 = the
// selection, 1 = hold every hit to the UBO's lists, 2 = loop every lamp, the
// exact sum the selection is judged against).
bool lampsPastUbo() {
    return (lights.hitLampInfo & 0x100u) != 0u && (lights.hitLampInfo & 3u) != 1u;
}
bool hitLampsLooped() { return (lights.hitLampInfo & 3u) == 2u; }

// Where a lamp ends for a hit of this shader: at its cullRadius where the
// lamp grid is read (as the screen grid ends it for a primary), nowhere
// otherwise.
bool lampPastReach(uint li, float dist) {
#ifdef GI_BOUNCE_LAMP_GRID
    return dist > clusterLights[li].cullRadius;
#else
    return false;
#endif
}

// What cluster lamp li delivers at a point P, as a pick weight (lum = the
// luminance of its colour): lightPickWeight's lamp branch on the cluster
// record (a point light carries the cone sentinel, its cone term is exactly
// 1), times N.L unless twoSided.
float clusterLampPickWeight(uint li, vec3 P, vec3 N, bool twoSided, float lum) {
    vec3        toL = clusterLights[li].position - P;
    const float d2  = dot(toL, toL);
    if (d2 < 1e-8) return 0.0;
    const float dist = sqrt(d2);
    if (lampPastReach(li, dist)) return 0.0;
    toL /= dist;
    float ndl = 1.0;
    if (!twoSided) {
        ndl = dot(N, toL);
        if (ndl <= 0.0) return 0.0;
    }
    const float spotAtten = smoothstep(clusterLights[li].cosAngleOuter, clusterLights[li].cosAngleInner,
                                       dot(-toL, clusterLights[li].direction));
    if (spotAtten <= 0.0) return 0.0;
    return ndl * spotAtten * lampPickWeight(lum, dist, clusterLights[li].range, clusterLights[li].decay);
}

// A hit's lights. idx: a directional light's index, or lights.dirCount + a
// lamp's index in the cluster buffer. comp: what that light's shade is
// multiplied by, 0 for an empty slot. Slots 0..2 are the lights kept exact
// (comp 1), slot 3 the one drawn from the rest.
struct HitLights {
    uint  idx[4];
    float comp[4];
};

HitLights noHitLights() {
    HitLights h;
    for (int k = 0; k < 4; ++k) {
        h.idx[k]  = 0xFFFFFFFFu;
        h.comp[k] = 0.0;
    }
    return h;
}

// comp of global light gi in the selection, 0 when it is not in it.
float hitLightComp(HitLights h, uint gi) {
    for (int k = 0; k < 4; ++k)
        if (h.comp[k] > 0.0 && h.idx[k] == gi) return h.comp[k];
    return 0.0;
}

// One light offered to the selection being built: among the `exact` heaviest
// when it outweighs the lightest of them, which then takes its place in the
// draw over the rest.
void hitLightOffer(uint gi, float w, int exact, inout uint top[3], inout float topW[3],
                   inout uint rest, inout float restSum, inout float restOwn, inout uint seed) {
    if (w <= 1e-8) return;
    const int last = max(exact, 1) - 1;// the lightest kept one's slot (never a negative index, kept or not)
    if (exact > 0 && w > topW[last]) {
        const uint  outI = top[last];
        const float outW = topW[last];
        int k = last;
        for (; k > 0 && topW[k - 1] < w; --k) {
            top[k]  = top[k - 1];
            topW[k] = topW[k - 1];
        }
        top[k]  = gi;
        topW[k] = w;
        if (outW <= 0.0) return;// an empty slot fell out
        gi = outI;
        w  = outW;
    }
    restSum += w;
    if (rnd(seed) * restSum < w) {
        rest    = gi;
        restOwn = w;
    }
}

// The list of lamps that can reach P: a lamp-grid cell's record (its count,
// then its lamps' indices), or kNoLampCell for the buffer itself.
#ifdef GI_BOUNCE_LAMP_GRID
// The record of the cell P stands in, in the finest level that has P;
// kNoLampCell past the coarsest level, and for a FULL cell of a level under
// walkLevels (the caller then weighs the buffer; a full cell of a coarser
// level is returned with its cut list).
uint lampGridCellOf(vec3 P, uint walkLevels) {
    for (uint level = 0u; level < kLampGridLevels; ++level) {
        const uint  h   = kLampGridHeader + level * 4u;
        const vec3  org = vec3(uintBitsToFloat(clusterGrid[h]), uintBitsToFloat(clusterGrid[h + 1u]),
                               uintBitsToFloat(clusterGrid[h + 2u]));
        const vec3  q   = (P - org) / uintBitsToFloat(clusterGrid[h + 3u]);
        if (all(greaterThanEqual(q, vec3(0.0))) && all(lessThan(q, vec3(kLampGridDim)))) {
            const uvec3 c    = uvec3(q);
            const uint  cell = kLampGridCellBase
                             + (level * kLampGridCellsPerLevel + c.x + c.y * kLampGridDim.x + c.z * kLampGridDim.x * kLampGridDim.y)
                                       * kLampGridStride;
            return (level < walkLevels && (clusterGrid[cell] & kLampGridFull) != 0u) ? kNoLampCell : cell;
        }
    }
    return kNoLampCell;
}
// A hit's: exact in the two finest levels (within 128 m of the camera).
uint lampGridCell(vec3 P) { return lampGridCellOf(P, 2u); }
uint lampListCount(uint cell) {
    return cell != kNoLampCell ? min(clusterGrid[cell] & 0xFFu, kLampGridMaxPerCell) : lights.lampCount;
}
uint lampListAt(uint cell, uint k) {
    return cell != kNoLampCell ? min(clusterGrid[cell + 1u + k], lights.lampCount - 1u) : k;
}
#else
uint lampGridCellOf(vec3 P, uint walkLevels) { return kNoLampCell; }
uint lampGridCell(vec3 P) { return kNoLampCell; }
uint lampListCount(uint cell) { return lights.lampCount; }
uint lampListAt(uint cell, uint k) { return k; }
#endif

HitLights pickHitLights(vec3 P, vec3 N, bool twoSided, int exact, inout uint seed) {
    uint  top[3]  = uint[3](0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    float topW[3] = float[3](0.0, 0.0, 0.0);
    uint  rest    = 0xFFFFFFFFu;
    float restSum = 0.0;
    float restOwn = 0.0;
    for (uint i = 0u; i < lights.dirCount; ++i)
        hitLightOffer(i, lightPickWeight(i, P), exact, top, topW, rest, restSum, restOwn, seed);
    const uint cell = lampGridCell(P);
    uint       n    = lampListCount(cell);
    // drawn: the buffer is not walked whole; each lamp weighed stands for
    // `share` lamps, in its weight and then in its shade.
    bool  drawn = false;
    float share = 1.0;
#ifdef GI_BOUNCE_LAMP_STRATA
    if (cell == kNoLampCell && n > 2u * uint(GI_BOUNCE_LAMP_STRATA)) {
        drawn = true;
        share = float(n) / float(GI_BOUNCE_LAMP_STRATA);
        n     = uint(GI_BOUNCE_LAMP_STRATA);
    }
#endif
    for (uint k = 0u; k < n; ++k) {
        uint li = lampListAt(cell, k);
        if (drawn) li = min(uint((float(k) + rnd(seed)) * share), lights.lampCount - 1u);
        const float lum = dot(clusterLights[li].color, vec3(0.2126, 0.7152, 0.0722));
        if (lum <= 0.0) {
            if (cell != kNoLampCell || drawn) continue;
            break;// the buffer is power sorted: every lamp from here on is unlit
        }
        hitLightOffer(lights.dirCount + li, share * clusterLampPickWeight(li, P, N, twoSided, lum), exact, top, topW,
                      rest, restSum, restOwn, seed);
    }
    HitLights h;
    for (int k = 0; k < 3; ++k) {
        h.idx[k]  = top[k];
        h.comp[k] = (k < exact && topW[k] > 0.0) ? 1.0 : 0.0;
    }
    h.idx[3]  = rest;
    h.comp[3] = rest != 0xFFFFFFFFu ? restSum / restOwn : 0.0;
    if (drawn)
        for (int k = 0; k < 4; ++k)
            if (h.comp[k] > 0.0 && h.idx[k] >= lights.dirCount) h.comp[k] *= share;
    return h;
}

#endif// HIT_LAMPS_GLSL
