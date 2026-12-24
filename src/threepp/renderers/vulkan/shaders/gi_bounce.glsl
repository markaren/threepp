// 1-bounce diffuse GI shared by deferred_shade.comp (giRadiance, and the light
// pick in shadeDiffuseDirect) and probe_update.comp (probeRayRadiance): the
// point/spot distance falloff and range window, the analytic-light pick, and
// the direct light at a GI ray's hit. One copy, so the probe grid and the
// per-pixel gather shade a bounce the same way.
//
// The includer declares, BEFORE including this file:
//   lights  — the LightsUbo block
//   clusterLights[] — the cluster-light buffer (ClusterLightsBuf, binding 49,
//           cluster_lights.glsl): hit_lamps.glsl, included below, reads it;
//           and with GI_BOUNCE_LAMP_GRID defined, clusterGrid[] (binding 48)
//   float rnd(inout uint seed)
//   PI and SHADOW_EPS (what a shadow ray starts off its surface)
//   float shadowVis(vec3 origin, vec3 dir, float tMax)
//   vec3  emissiveIrradiance(vec3 P, vec3 N, int samples, bool doShadows, inout uint seed)
//   vec3  giSunLeg(vec3 P, inout vec3 L) — a directional light's leg to P:
//         deferred_shade bends L into the water and returns the in-water
//         transmittance per channel (murkSunLeg); probe_update has no murk and
//         returns 1.0.

// Distance term of the point/spot falloff, d^decay. decay is a per-light uniform
// copied verbatim from the host, so it round-trips through the UBO bit-exact and
// the two values that occur in practice — PointLight's default 1 and the physical
// inverse-square 2 — can be matched with == and evaluated without pow()'s log2/exp2
// pair. Avoiding pow() also removes a source of cross-vendor drift: GLSL specifies
// pow() only to 16 ULP and every driver lowers it differently, while d and d*d are
// exact everywhere. decay 0 (and any authored fractional decay) still takes pow.
float distFalloff(float d, float decay) {
    if (decay == 1.0) return d;
    if (decay == 2.0) return d * d;
    return pow(d, decay);
}

// Range window of a point/spot light, 1 with no range set, 0 from the range on.
// The shade's window: giHitDirect's loops and the pick weight share this one, so
// the two cannot disagree about where a lamp ends.
float lightRangeWindow(float dist, float range) {
    if (range <= 0.0) return 1.0;
    const float t  = dist / range;
    const float t4 = t * t * t * t;
    const float wnd = max(1.0 - t4, 0.0);
    return wnd * wnd;
}

// The distance part of a point/spot pick weight: lum * range window / (1 + d^decay).
// The 1 + bounds the weight next to the lamp, where the shade's own 1/d^decay runs
// to its 0.01 clamp. Past the range: no pow, the shade gives nothing there.
float lampPickWeight(float lum, float dist, float range, float decay) {
    const float wnd = lightRangeWindow(dist, range);
    return wnd > 0.0 ? lum * wnd / (1.0 + distFalloff(dist, decay)) : 0.0;
}

// Pick weight for the single-light estimators (cheapHit / giRadiance / probe
// rays): the light's luminance as the shade delivers it at P, without shadow and
// N·L, which would cost a ray and a normal. ZERO-power lights (e.g. the ocean's
// day-mode moon + lighthouse beam at intensity 0 — uploaded regardless) get ZERO
// pick probability; a uniform pick wasted most samples on them and flickered the
// water reflections dark. The pick pdf w/W is compensated exactly (×W/w) → any
// weight set is unbiased so long as w = 0 lands only where the shade gives 0,
// which is why the range window, the cone and dist < 1e-4 here are the shade's;
// a weight off from what the shade delivers costs variance, not energy.
//
// Until 2026-10-31 this was lum / (1 + d²): no cone, no decay, no range. At night
// in a game's forest (14 lights, so the pick is on) head lamps of decay 0 and .3
// were weighed as inverse-square against a dim sun, which took 82% of the picks at
// 15 m and 95% at 30 m, and a lamp past its cone still took picks that returned
// nothing. The samples that did land on a beam came back 12x the true light at
// 15 m, 39x at 30 m: beam-lit needles as sparks in a car's reflection, at a mean
// that was right all along. By the delivered weight the sun takes 7 to 9% and a
// spark is 1.3x (the table for one reflected hit, not a measure of the frame).
float lightPickWeight(uint gi, vec3 P) {
    const vec3 LUM = vec3(0.2126, 0.7152, 0.0722);
    if (gi < lights.dirCount) {
        return dot(lights.dirLights[gi].color, LUM);
    } else if (gi < lights.dirCount + lights.pointCount) {
        const uint  i    = gi - lights.dirCount;
        const float dist = length(lights.pointLights[i].position - P);
        if (dist < 1e-4) return 0.0;
        return lampPickWeight(dot(lights.pointLights[i].color, LUM), dist,
                              lights.pointLights[i].range, lights.pointLights[i].decay);
    }
    const uint  i    = gi - lights.dirCount - lights.pointCount;
    vec3        toL  = lights.spotLights[i].position - P;
    const float dist = length(toL);
    if (dist < 1e-4) return 0.0;
    toL /= dist;
    const float spotAtten = smoothstep(lights.spotLights[i].cosAngleOuter,
                                       lights.spotLights[i].cosAngleInner,
                                       dot(-toL, lights.spotLights[i].direction));
    if (spotAtten <= 0.0) return 0.0;
    return spotAtten * lampPickWeight(dot(lights.spotLights[i].color, LUM), dist,
                                      lights.spotLights[i].range, lights.spotLights[i].decay);
}

// Delivered-light-proportional single-light pick. Returns the global light index
// (or 0xFFFFFFFF when no light reaches P) and writes the exact compensation
// factor W/w_pick. The weights are held for the second walk: a beam's decay of 0
// or .3 takes pow, a sqrt and a smoothstep per light, and this runs on every
// reflection and GI hit. 24 = LightsUbo's 8 + 8 + 8.
uint pickAnalyticLight(vec3 P, inout uint seed, out float wPick) {
    wPick = 1.0;
    const uint nL = lights.dirCount + lights.pointCount + lights.spotCount;
    if (nL == 0u) return 0xFFFFFFFFu;
    float weights[24];
    float wSum = 0.0;
    for (uint i = 0u; i < nL; ++i) {
        weights[i] = lightPickWeight(i, P);
        wSum += weights[i];
    }
    if (wSum <= 1e-8) return 0xFFFFFFFFu;
    const float xi = rnd(seed) * wSum;
    float acc = 0.0;
    for (uint i = 0u; i < nL; ++i) {
        const float w = weights[i];
        acc += w;
        if (xi <= acc && w > 1e-8) {
            wPick = wSum / w;
            return i;
        }
    }
    return 0xFFFFFFFFu;// numeric edge: treat as no pick
}

// The lights of a hit in a scene with more lamps than the UBO's lists hold.
#include "hit_lamps.glsl"
#include "leaf_light.glsl"

// A LEAF at the end of a ray (`thru`, what it passes on over pi: leafThrough's; 0 on everything else) is lit from both
// sides. A light behind it is weighed by `thru` in place of `diff`, and either way the shadow ray starts on the light's
// side of the leaf, as the primary surface's does (shadowRayOrigin), or it would run into the leaf itself.
vec3 hitLobe(vec3 diff, vec3 thru, float ndl) { return ndl > 0.0 ? diff * ndl : thru * -ndl; }
// The light from all round it (the emitters' samples, the probes) is asked for on one side a ray, drawn by what each
// side passes on: `all` = what the asked side returns of that light, over the chance of the draw. Returns that side's
// normal. No number is drawn for a hit that is no leaf.
vec3 leafSide(vec3 hitN, vec3 thru, inout vec3 all, inout uint seed) {
    const vec3  LUM  = vec3(0.2126, 0.7152, 0.0722);
    const float far  = dot(thru, LUM);
    if (far <= 0.0) return hitN;
    const float p    = clamp(far / (far + dot(all, LUM)), 0.1, 1.0);
    if (rnd(seed) < p) {
        all = thru / p;
        return -hitN;
    }
    all /= max(1.0 - p, 1e-3);
    return hitN;
}

// Direct light leaving a GI ray's hit toward the ray origin: the analytic
// lights and a 2-sample emitter NEE, times the hit's Lambert term
// diff = albedo·(1 − metalness)/π. No emission of the hit itself, no
// specular, no indirect — the callers add what their energy accounting owns.
// shadowOrig = hitP offset along hitN by the caller's shadow epsilon. thru: hitLobe
// above; allN and all: leafSide's, the emitters' samples are taken there.
//
// With MANY lights, sample ONE (×wL compensation, unbiased) — the GI channel
// and the probe EMA both average the selection noise, and this keeps lamp-heavy
// interiors cheap (1 shadow ray vs nLights). But for a SMALL light count that
// 1-of-N pick is pure variance the denoiser only SMEARS — worst for
// concentrated lights like SPOTLIGHTS, whose tight cone makes "is this bounce
// point in the cone?" a high-contrast coin-flip per gather ray. So for
// nLights<=8 loop them ALL (deterministic, ~nLights shadow rays/hit) — mirrors
// the cheapHit reflection path; the 1-pick stays only where looping all would
// be the real cost.
vec3 giHitDirect(vec3 hitP, vec3 hitN, vec3 shadowOrig, vec3 diff, vec3 thru, vec3 allN, vec3 all, bool doShadows, inout uint seed) {
    vec3 lit = vec3(0.0);
    const bool leaf = any(greaterThan(thru, vec3(0.0)));
    const uint nLights = lights.dirCount + lights.pointCount + lights.spotCount;
    // With lamps past the UBO's lists the hit's lights are a selection out of
    // the cluster buffer's, all of them (hit_lamps.glsl).
    const bool allLamps = lampsPastUbo();
    const bool selLamps = allLamps;
    const bool pickOne  = !allLamps && nLights > 8u;
    float wL = 1.0;
    const uint pick = pickOne ? pickAnalyticLight(hitP, seed, wL) : 0xFFFFFFFFu;
    HitLights sel = noHitLights();
    if (selLamps) sel = pickHitLights(hitP, hitN, leaf, kGiHitLampExact, seed);

    for (uint i = 0u; i < lights.dirCount; ++i) {
        if (pickOne && i != pick) continue;
        float wDir = wL;
        if (selLamps) {
            wDir = hitLightComp(sel, i);
            if (wDir <= 0.0) continue;
        }
        vec3        L   = normalize(lights.dirLights[i].direction);
        const vec3  leg = giSunLeg(hitP, L);
        const float ndl = dot(hitN, L);
        if (ndl <= 0.0 && !leaf) continue;
        const float vis = doShadows ? shadowVis(leaf ? hitP + L * SHADOW_EPS : shadowOrig, L, 1e30) : 1.0;
        lit += hitLobe(diff, thru, ndl) * lights.dirLights[i].color * (vis * wDir * leg);
    }
    // The selection's lamps: the spot loop below on the cluster record (a point
    // light's cone term is exactly 1).
    const uint lampCount = selLamps ? 4u : 0u;
    for (uint ci = 0u; ci < lampCount; ++ci) {
        uint  li    = ci;
        float wLamp = 1.0;
        if (selLamps) {
            if (sel.comp[ci] <= 0.0 || sel.idx[ci] < lights.dirCount) continue;
            li    = min(sel.idx[ci] - lights.dirCount, lights.lampCount - 1u);
            wLamp = sel.comp[ci];
        }
        vec3        toL  = clusterLights[li].position - hitP;
        const float dist = length(toL);
        if (dist < 1e-4 || lampPastReach(li, dist)) continue;
        toL /= dist;
        const float ndl = dot(hitN, toL);
        if (ndl <= 0.0 && !leaf) continue;
        const float spotAtten = smoothstep(clusterLights[li].cosAngleOuter, clusterLights[li].cosAngleInner,
                                           dot(-toL, clusterLights[li].direction));
        if (spotAtten <= 0.0) continue;
        float atten = spotAtten / max(distFalloff(dist, clusterLights[li].decay), 0.01);
        atten *= lightRangeWindow(dist, clusterLights[li].range);
        if (atten <= 1e-6) continue;
        const float vis = doShadows ? shadowVis(leaf ? hitP + toL * SHADOW_EPS : shadowOrig, toL, dist - 1e-2) : 1.0;
        lit += hitLobe(diff, thru, ndl) * clusterLights[li].color * (atten * vis * wLamp);
    }
    for (uint i = 0u; !allLamps && i < lights.pointCount; ++i) {
        if (pickOne && (lights.dirCount + i) != pick) continue;
        vec3        toL  = lights.pointLights[i].position - hitP;
        const float dist = length(toL);
        if (dist < 1e-4) continue;
        toL /= dist;
        const float ndl = dot(hitN, toL);
        if (ndl <= 0.0 && !leaf) continue;
        float atten = 1.0 / max(distFalloff(dist, lights.pointLights[i].decay), 0.01);
        atten *= lightRangeWindow(dist, lights.pointLights[i].range);
        if (atten <= 1e-6) continue;
        const float vis = doShadows ? shadowVis(leaf ? hitP + toL * SHADOW_EPS : shadowOrig, toL, dist - 1e-2) : 1.0;
        lit += hitLobe(diff, thru, ndl) * lights.pointLights[i].color * (atten * vis * wL);
    }
    for (uint i = 0u; !allLamps && i < lights.spotCount; ++i) {
        if (pickOne && (lights.dirCount + lights.pointCount + i) != pick) continue;
        vec3        toL  = lights.spotLights[i].position - hitP;
        const float dist = length(toL);
        if (dist < 1e-4) continue;
        toL /= dist;
        const float ndl = dot(hitN, toL);
        if (ndl <= 0.0 && !leaf) continue;
        const float spotCos   = dot(-toL, lights.spotLights[i].direction);
        const float spotAtten = smoothstep(lights.spotLights[i].cosAngleOuter,
                                           lights.spotLights[i].cosAngleInner, spotCos);
        if (spotAtten <= 0.0) continue;
        float atten = spotAtten / max(distFalloff(dist, lights.spotLights[i].decay), 0.01);
        atten *= lightRangeWindow(dist, lights.spotLights[i].range);
        if (atten <= 1e-6) continue;
        const float vis = doShadows ? shadowVis(leaf ? hitP + toL * SHADOW_EPS : shadowOrig, toL, dist - 1e-2) : 1.0;
        lit += hitLobe(diff, thru, ndl) * lights.spotLights[i].color * (atten * vis * wL);
    }
    // Emitter 1-bounce (e.g. enclosed scene lit only by an emissive sphere) —
    // cheap small-sample diffuse NEE so the colour bleed survives the denoiser.
    lit += all * emissiveIrradiance(hitP, allN, 2, doShadows, seed);
    return lit;
}
