// Split from deferred_shade.comp: gatherEnv (diffuse GI/AO gather), exact
// rect-light form factor, analytic-light pick weighting, and
// shadeDiffuseDirect (emissive + direct analytic + diffuse IBL).

#include "sea_bounce.glsl"
// The light on the sea as shadeWater has it, and how much of it reaches the
// sheet at P (seaOpenSky).
vec3 giSeaLight(float maxLod) { return seaSkyLight(sampleEnvBare(vec3(0.0, 1.0, 0.0), maxLod)); }
float giSeaCover(vec3 P, vec2 xi) {
    return seaOpenSky(P, dot(sampleEnvDiffuse(vec3(0.0, 1.0, 0.0)), vec3(0.2126, 0.7152, 0.0722)), xi);
}
// The column under it: the murk where the scene has declared one, else the
// water material's own, as shadeWater picks it. d = the way down.
SeaColumn giSeaColumn(MaterialDesc wm, vec3 V, vec3 d, vec3 light) {
    SeaColumn c = seaColumn(wm, V, light);
    if (murkLive() && fog.murkDensity >= kMurkIsWater) {
        c.body    = applyMurkSky(d);
        c.sigma   = fog.murkSigma;
        c.veil    = fog.murkSigma;
        c.sunWay  = 0.0;// murkSunLeg takes the sun down to the bed
        c.reach   = min(seaReach(fog.murkSigma, 0.0), 1.0e4);
        c.scatter = vec3(0.0);
    }
    return c;
}

// How much history a pixel's GI will have after this frame: what it has (histLen),
// and no more than the motion-scaled cap the accumulation will hold it to. So a fast
// pan, which uncovers nothing but keeps every history short, gets more rays too.
//
// WORLD-MOTION term: a body panel that is SCREEN-static but WORLD-moving
// (car paint under a chase/POV cam) has mv≈0 yet its GI integrand changes
// every frame as the surrounding trees/road/grass sweep past. A screen-only
// cap pins history at 48 and the 1/48 EMA chases a non-stationary signal
// forever (colour boil + lag), AND keeps the pixel in the 1-ray static tier.
// Fold in camera world motion (the chase-cam proxy reflHistCap already
// uses) so these surfaces get a shorter responsive history and drop into the
// 2-ray tier — more samples on a tracking mean = less boil. Collapses to
// `motion` when the camera is still (byte-identical static-settle).
float giEffectiveHistory(float histLen, float motion, vec3 P, vec3 eye) {
    const float giCamNdc = pc.camRot * 1.7 + 1.7 * pc.camDelta / max(length(P - eye), 0.25);
    return min(histLen, mix(48.0, 6.0, smoothstep(0.002, 0.03, max(motion, giCamNdc))));
}
// The rays that go with it. 6/2/1 (was 8/3/1): flattens the motion cost spike — a
// fast pan puts the WHOLE frame in the mid tier, so its ray count dominates frame
// time exactly when input responsiveness matters most. With the checkerboard
// halving, the pan tier now costs ~the static tier; the SVGF variance blur carries
// the slightly higher fresh-pixel noise.
int giRayTier(float effHistory) { return effHistory < 4.0 ? 6 : (effHistory < 16.0 ? 2 : 1); }

// ── The gather at half resolution (gi_gather.comp) ─────────────
// One thread there stands for a 2x2 block and traces for one of its four pixels,
// its anchor: the next of them each frame, so that in four frames every pixel has
// had rays of its own, and nothing thinner than a block goes without for good.
ivec2 giHalfTurn() {
    const uint k = pc.frame & 3u;// (0,0) (1,1) (1,0) (0,1)
    return ivec2(int(k == 1u || k == 2u), int(k == 1u || k == 3u));
}
ivec2 giHalfAnchor(ivec2 block) {
    return min(block * 2 + giHalfTurn(), ivec2(int(pc.width), int(pc.height)) - 1);
}

#ifndef GI_GATHER_PASS
// This pixel's share of those rays: what its own gather would have returned, E, and
// the share that met something moving. False where no block round it has a ray that
// left a surface like this one.
//
// The mean over the nine blocks round the pixel, weighted by distance. A ray's light
// was counted for the surface at its anchor. It counts for this pixel when the anchor
// lies on the pixel's plane, to within four pixels' width, and faces its way: the two
// then see the same surroundings. (Beside a corner the other wall's anchors are near
// the plane too, but none of their rays lands on that wall, which fills half of what
// this pixel sees. With them the two pixels next to a corner of rg_ab's sunroom came
// out 3 and 2 levels of 255 darker than path traced.)
// The light is scaled by the cosine of this pixel's normal to the ray's direction
// over the cosine of the anchor's. Two pixels of one wall tilted apart by a normal
// map thus get different light from the same nine rays. Where no such anchor is near
// (a blade, a wire), those a little off the plane are used.
//
// The mean, not one ray drawn per pixel: each ray is shared by several pixels, and
// noise that neighbours have in common passes the denoiser.
bool giHalfGather(ivec2 px, vec3 P, vec3 N, vec3 Ng, float viewDist, out vec3 E, out float moved) {
    const ivec2 hmax = paneHalfSize() - 1;
    const vec2  pos  = vec2(px - giHalfTurn()) * 0.5;// in blocks, from anchor to anchor
    const ivec2 mid  = ivec2(roundEven(pos));
    const vec2  size = vec2(float(pc.width), float(pc.height));
    // Four pixels' width at this distance.
    const float tol  = 4.0 * (cam.camAux.x > 0.5 ? 1.0 : viewDist) * 2.0 * abs(cam.projInverse[1][1]) / size.y;
    vec4  on = vec4(0.0), off = vec4(0.0);// on the pixel's plane, and near it: light, the moving share
    float wOn = 0.0, wOff = 0.0;
    for (int i = 0; i < 9; ++i) {
        const ivec2 tp = mid + ivec2(i % 3, i / 3) - 1;
        const vec2  t  = 1.0 - abs(vec2(tp) - pos) * (2.0 / 3.0);
        if (t.x <= 1e-3 || t.y <= 1e-3 || any(lessThan(tp, ivec2(0))) || any(greaterThan(tp, hmax))) continue;
        vec4 ray = imageLoad(giHalfImage, tp);
        if (ray.a < 0.0) continue;
        const ivec2 a    = giHalfAnchor(tp);
        const vec2  auv  = (vec2(a) + 0.5) / size;
        const vec2  andc = vec2(auv.x * 2.0 - 1.0, -(auv.y * 2.0 - 1.0)) + cam.jitter.xy;
        const vec3  way  = dnWorldPos(andc, texelFetch(gbufDepthTex, a, 0).x) - P;
        const vec3  Na   = normalize(texelFetch(gbufNormalTex, a, 0).xyz * 2.0 - 1.0);
        const bool  same = abs(dot(way, Ng)) <= tol && dot(Na, Ng) > 0.5;
        if (!same && dot(way, way) > 100.0 * tol * tol) continue;
        const vec4  way4 = imageLoad(giHalfDirImage, tp);
        const vec3  from = way4.a > 0.5 ? -way4.xyz : way4.xyz;// (from the far side of a leaf: by that side's normals)
        const float len2 = dot(from, from);// 1 for one ray, less the more its rays spread
        if (len2 > 1e-6) {
            const vec3  d      = from * inversesqrt(len2);
            ray.rgb *= mix(1.0, min(max(dot(N, d), 0.0) / max(dot(Na, d), 0.1), 3.0), min(len2, 1.0));
        }
        const float w = t.x * t.y;
        if (same) {
            on  += w * ray;
            wOn += w;
        } else {
            off  += w * ray;
            wOff += w;
        }
    }
    const bool any_ = wOn > 0.0 || wOff > 0.0;
    const vec4 mean = wOn > 0.0 ? on / wOn : (wOff > 0.0 ? off / wOff : vec4(0.0));
    E     = mean.rgb;
    moved = mean.a;
    return any_;
}
#endif

// envInt = the shaded surface's MaterialDesc.envMapIntensity. It scales the
// SKY the gather sees -- the rays that miss, and (deterministic path) the
// near-hit env fill -- and nothing else: a ray that lands on geometry brings
// back that geometry's own shade, which this surface's IBL knob has no say in.
// The hemisphere dither under DLSS Ray Reconstruction. blueNoiseDef slides the
// 64×64 tile by fixed steps per frame, ivec2(47, 17)·(salt + 1)·frame: the
// gather's two dimensions repeat every 64 and every 32 frames, and at frame 0
// mod 64 they read the same texel (u1 == u2 at every pixel: the whole frame
// samples its hemispheres along one diagonal). So the quality of a frame's GI
// estimate cycles every 64 frames. SVGF's long accumulation averages that out;
// RR integrates one ray a pixel a frame and showed it as a PULSE at harmonics of
// 60/64 Hz on flat, bounce-lit walls (gltf-research-scenes kitchen and lamp,
// once the final gather put every pixel on the gather: peaks at 2.8, 5.6 and
// 11.25 Hz, gone with the probe tap or with SVGF). Here every frame and every
// dimension take their own hashed toroidal offset of the tile, and the second
// dimension reads it TRANSPOSED: two translations of one tile still lined up on
// the odd frame (offsets 28,28 apart dipped the whole frame once, frames 506 and
// 710 of a still kitchen and lamp alike), a tile and its transpose do not. Blue
// noise in space, no period and no coupling in time. blueNoiseAnim
// (deferred_shade_20_restir_di.glsl) is that lookup; salts 0 and 1 read the
// tile as is and transposed.
float giBlueNoiseRR(uvec2 px, uint frame, uint salt) {
    return blueNoiseAnim(px, frame, salt);
}

// Ng = the GEOMETRIC normal of the surface the rays leave (depth_normal.glsl),
// facing the viewer. The hemisphere is sampled around the shading normal N, but
// the rays start off Ng and a direction under Ng's plane is mirrored back above
// it: N can lean far from the triangle the rays actually leave. A coarse
// mesh keeps smooth vertex normals on its large triangles, so on a
// simplified curved, thin shell (bathroom2's tub at its rim) N points
// a share of the hemisphere straight into the shell, those rays met its own
// inside and came back unlit, and once the gather lit the visible surface
// (the probe final gather) that was a black band along the rim. Normal maps and
// smooth-shaded low-poly meshes lean the same way. Where N and Ng agree the
// mirror never fires. toEye = from P to the eye (giRadiance's orgClear).
#include "leaf_light.glsl"
// A leaf's gather (MaterialWithTranslucency) sends its rays from either side, drawn ray by ray by what each passes on to
// the eye: the light from behind it is then what is there, the next leaves and the sky between them, for no ray more.
// What comes back stays in the front's terms, light still to be multiplied by the diffuse colour: rgb is what the leaf
// passes on over that colour, a the chance of the far side (0: no leaf). Set before gatherEnv, cleared by it.
vec4 gLeafSides = vec4(0.0);
void leafSidesSet(MaterialDesc m, vec3 albedo, float metalness) {
    if (m.translucency <= 0.0 || m.hair > 0.0 || m.skin > 0.0) return;
    const vec3  LUM  = vec3(0.2126, 0.7152, 0.0722);
    const vec3  kd   = albedo * (1.0 - metalness);
    const vec3  kt   = leafThrough(m.translucency, m.translucencyColor, albedo, kd);
    const float back = dot(kt, LUM);
    if (back > 0.0) gLeafSides = vec4(kt / max(kd, vec3(1e-3)), clamp(back / (back + dot(kd, LUM)), 0.1, 0.9));
}
// How much more than its front's light a leaf passes on, as gatherEnv counts it: the light from behind it over that from ahead,
// were the two alike (0: no leaf).
vec3 leafPasses(MaterialDesc m, vec3 albedo, float metalness) {
    if (m.translucency <= 0.0 || m.hair > 0.0 || m.skin > 0.0) return vec3(0.0);
    const vec3 kd = albedo * (1.0 - metalness);
    return leafThrough(m.translucency, m.translucencyColor, albedo, kd) / max(kd, vec3(1e-3));
}
vec3 gatherEnv(vec3 P, vec3 N, vec3 Ng, vec3 toEye, ivec2 px, uint frame, bool doShadows, bool stochastic, int nGI, float envInt, out float openness) {
    const float maxLod  = float(max(pc.envMipCount, 1u) - 1u);
    const vec3 up = abs(N.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    const vec3 T  = normalize(cross(up, N));
    const vec3 B  = cross(N, T);
    const vec3 orig = P + Ng * SHADOW_EPS;
    openness = 1.0;
    const vec4 sides = gLeafSides;
    gLeafSides = vec4(0.0);

    if (stochastic) {
        // Real stochastic 1-bounce GI (accumulated + denoised downstream).
        uint seed = uint(px.x) * 1973u + uint(px.y) * 9277u + frame * 26699u + 0x9e3779b9u;
        const int N_GI = nGI;// adaptive: fresh/disoccluded pixels get more rays so they
                             // converge with SAMPLES (crisp) instead of a wide blur (cloud)
        // BLUE-NOISE DITHERED cosine hemisphere sampling (Heitz & Belcour 2019).
        // The hemisphere (u1,u2) is a per-sample Hammersley base (stratified WITHIN
        // the pixel → clean integration) rotated by a per-pixel/per-frame blue-noise
        // offset (Cranley-Patterson). The result is decorrelated ACROSS neighbouring
        // pixels in a BLUE-NOISE pattern, so the SVGF à-trous averages the 1-spp
        // residual cleanly. Plain white noise (the old rnd(seed)×2) leaves
        // low-frequency clumps the edge-stopping filter can't separate from signal —
        // the AO "speckle". The offset animates with `frame`, so the temporal
        // accumulator still integrates fresh directions every frame.
        // Under RR: the hashed, non-repeating offsets (giBlueNoiseRR above).
#ifdef SHADE_FAST
        const vec2 bnOff = vec2(fastNoise(uvec2(px), frame, 64u), fastNoise(uvec2(px), frame, 65u));
#else
        const vec2 bnOff = kRR ? vec2(giBlueNoiseRR(uvec2(px), frame, 0u),
                                      giBlueNoiseRR(uvec2(px), frame, 1u))
                               : vec2(blueNoiseDef(uvec2(px), frame, 0u),
                                      blueNoiseDef(uvec2(px), frame, 1u));
#endif
        vec3  acc   = vec3(0.0);
        float missN = 0.0;
        float movN  = 0.0;// rays whose 1-bounce hit a MOVING mesh (→ gGiMovFrac dwell cut)
        for (int s = 0; s < N_GI; ++s) {
            const float u1 = fract((float(s) + 0.5) / float(N_GI) + bnOff.x);
            const float u2 = fract(radicalInverse2(uint(s))         + bnOff.y);
            const float r   = sqrt(u1);
            const float phi = TWO_PI * u2;
            const vec3  hemi = vec3(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
            vec3        dir  = normalize(T * hemi.x + B * hemi.y + N * hemi.z);
#ifdef SHADE_FAST
            if (gGiLobe.w >= 0.0) dir = gGiLobe.xyz;
#endif
            const float dg   = dot(dir, Ng);
            if (dg < 0.0) dir -= (2.0 * dg) * Ng;// under the traced surface: mirror above it
            bool missed;
            vec3 from = orig, side = Ng, clear = toEye, share = vec3(1.0);
            if (sides.a > 0.0) {
#ifdef SHADE_FAST
                const bool far = fastNoise(uvec2(px), frame, 66u) < sides.a;
#else
                const bool far = fract((float(s) + 0.5) / float(N_GI) + (kRR ? giBlueNoiseRR(uvec2(px), frame, 2u)
                                                                            : blueNoiseDef(uvec2(px), frame, 2u))) < sides.a;
#endif
                share = far ? sides.rgb / sides.a : vec3(1.0 / (1.0 - sides.a));
#ifdef SHADE_FAST
                gGiRayFar = far;
#endif
                if (far) {// (the way to the eye is on the other side)
                    dir   = -dir;
                    side  = -Ng;
                    from  = P - Ng * SHADOW_EPS;
                    clear = vec3(0.0);
                }
            }
#ifdef SHADE_FAST
            gGiDir = dir;
#endif
            vec3 gi = share * giRadiance(from, side, clear, dir, doShadows, maxLod, seed, missed, envInt);// cheap 1-bounce; cosine pdf cancels
            if (gHairGather) gi *= hairGatherScale(gHairCrossed);// a hair pixel's ray past the cards round it
            if (missed) missN += 1.0;
            // No cap on the ray: giRadiance shades a hit's diffuse lobe only and its
            // emitter samples carry their own clamp, so what comes back is bounded by
            // the scene's own light. A fixed cap of 6 cut that light wherever it is
            // bright rather than rare: a floor in the sun, a sky at 8x through a
            // window. Without it the bounce light of the research scenes' window-lit
            // rooms came up 10 to 15 % toward the path tracer's, at no cost in noise.
            acc += gi;
            if (gGiRayHitMoved) movN += 1.0;
        }
        gGiMovFrac = movN / float(N_GI);// ray-count fraction (dark occlusion hits count fully)
        // PROBE-GI mode: ambient is a sky-fill term, so gate it by the gather's
        // REAL sky visibility (the deterministic path's openness semantics) —
        // an enclosed corridor must not receive scene ambient it can't see; the
        // probe field supplies the light that ACTUALLY reaches it. The 1-spp
        // miss-fraction noise rides diffInd's temporal + SVGF like the rest of
        // the gather. Probes OFF keeps the cosmetic openness = 1 fill (there is
        // nothing to replace the ambient with — enclosures would just go black).
        if (probesEnabled()) openness = missN / float(N_GI);
        return acc / float(N_GI);
    }

    // Deterministic AO + gated far≈sky (denoiser off).
    const int   GI_RAYS = 64;
    const float GA = 2.39996323;
    const float AO_RADIUS = 2.0;
    const float SKY_DIST  = 1000.0;
    vec3  acc  = vec3(0.0);
    float open = 0.0;
    vec3  hitHack = vec3(0.0);
    for (int s = 0; s < GI_RAYS; ++s) {
        const float u1  = (float(s) + 0.5) / float(GI_RAYS);
        const float phi = float(s) * GA;
        const float r   = sqrt(u1);
        const vec3  hemi = vec3(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
        vec3        dir  = normalize(T * hemi.x + B * hemi.y + N * hemi.z);
        const float dg   = dot(dir, Ng);
        if (dg < 0.0) dir -= (2.0 * dg) * Ng;// as above
        vec3  ro   = orig;
        float run  = 0.0;// the way gone under the water
        float hs   = 1.0;
        for (int leg = 0; leg < kSeaLegs; ++leg) {
            rayQueryEXT rq;
            // kRayMaskOpaque: blend decals / glass must not block sky visibility —
            // with 0xFF + force-opaque, a transparent text quad on a hull painted
            // a dark env-occlusion rectangle onto the surface behind it.
            traceIndirect(rq, gl_RayFlagsNoneEXT, kRayMaskOpaque, ro, 1e-3, dir, SKY_DIST);
            if (leg == 0 && gHairGather) hs = hairGatherScale(gHairCrossed);// a hair pixel's ray past the cards round it
            if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
                acc  += sampleEnvDiffuse(dir) * (envInt * hs);
                open += 1.0;
                break;
            }
            const float t  = rayQueryGetIntersectionTEXT(rq, true);
            const int   id = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
            if (seaSheet(id)) {
                const int    prim = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
                const mat4x3 w2o  = rayQueryGetIntersectionWorldToObjectEXT(rq, true);
                vec3 n; vec2 uv;
                fetchHit(id, prim, rayQueryGetIntersectionBarycentricsEXT(rq, true), w2o, n, uv);
                if (!seaFromAir(id, prim, w2o, dir, n)) {// from under it: on into the air
                    run += t + seaStep(t);
                    ro   = orig + dir * run;
                    continue;
                }
                // From the air: the sky it mirrors and its deep colour, no second ray.
                const MaterialDesc wm = entryMat(id);
                const float F = seaMirrorShare(wm.ior, dir, n);
                acc += hs * mix(giSeaColumn(wm, -dir, seaDownDir(dir, n, wm.ior), giSeaLight(maxLod)).body
                                    * giSeaCover(ro + dir * t, vec2(0.5)),
                                sampleEnvDiffuse(seaMirrorDir(dir, n)), F);
                break;
            }
            hitHack += clamp((run + t) / AO_RADIUS, 0.0, 1.0) * sampleEnvDiffuse(dir) * (envInt * hs);
            break;
        }
    }
    openness = open / float(GI_RAYS);
    acc += hitHack * smoothstep(0.0, 0.03, openness);
    return acc / float(GI_RAYS);
}

// Exact diffuse irradiance from a quad area light — Lambert's polygon form factor (the
// identity-transform case of LTC). Smooth + correct (no closest-point hotspots; a
// physically-exact soft area-light falloff), closed-form (no LUT). Returns the Lambertian factor
// Φ so that diffuse_out = diffuseColor · Φ · lightRadiance. Corners c0..c3 in winding
// order; max(.,0) clamps the back/under-horizon result.
float rectFormFactor(vec3 N, vec3 P, vec3 c0, vec3 c1, vec3 c2, vec3 c3) {
    const vec3 v0 = normalize(c0 - P);
    const vec3 v1 = normalize(c1 - P);
    const vec3 v2 = normalize(c2 - P);
    const vec3 v3 = normalize(c3 - P);
    float f = 0.0;
    f += acos(clamp(dot(v0, v1), -1.0, 1.0)) * dot(N, normalize(cross(v0, v1)));
    f += acos(clamp(dot(v1, v2), -1.0, 1.0)) * dot(N, normalize(cross(v1, v2)));
    f += acos(clamp(dot(v2, v3), -1.0, 1.0)) * dot(N, normalize(cross(v2, v3)));
    f += acos(clamp(dot(v3, v0), -1.0, 1.0)) * dot(N, normalize(cross(v3, v0)));
    return max(f * (1.0 / TWO_PI), 0.0);
}

// ── Foliage translucency (MaterialWithTranslucency): a leaf as it is SEEN, by the eye or in a mirror or a pane ──
// Thin leaf cards transmit the light that reaches their BACK face, so a
// backlit canopy GLOWS instead of going flat-dark. Per directional (sun)
// light: a wrapped back-diffuse (peaks with the sun straight behind the leaf)
// plus a view-dependent forward-scatter halo (looking toward the sun THROUGH
// the leaf), gated by the SUN'S OWN shadow — plus a small env fill at -N for
// shaded interiors. The demod shadow split
// (analyticDirectSplit) can't supply this visibility: it only sums the
// FRONT-lit hemisphere (dot(N,L) > 0) and returns visEst = 1 for exactly the
// backlit pixels translucency targets, so a shadowed backlit leaf would glow
// wrongly. One cheap sun shadow ray per translucent pixel is therefore the
// minimal correct cost — and it is paid ONLY where translucency > 0, so every
// opaque material is byte-for-byte unchanged (no new rays, no term).
// What a leaf gives the surfaces round it is the bounce's (gi_bounce.glsl), with no halo.
//
// leaf: not hair or skin, which have the term too, with shadow rays of their own. primary: the pixel's own surface,
// where a shadow map may answer for the sun. fill: the share of the light from all round behind it that is this
// function's to add, what a pixel's gather (gLeafSides) has not.
vec3 leafGlow(vec3 P, vec3 N, vec3 V, vec3 albedo, float translucency, vec3 tint, bool leaf, bool doShadows, bool primary, float fill) {
    const vec3 tCol = albedo * tint;
    vec3       tSum = vec3(0.0);
    for (uint i = 0u; i < lights.dirCount; ++i) {
        vec3        L    = normalize(lights.dirLights[i].direction);
        const vec3  leg  = murkSunLeg(P, L);// submerged: refracted, attenuated
        const float ndl  = dot(N, L);
        const float back = max(-ndl, 0.0);// sun behind the card
        const float fwd  = pow(max(dot(V, -L), 0.0), kTransScatterPower) * kTransScatterWeight;
        const float w    = back + fwd;
        if (w <= 0.0) continue;
        // Offset toward the LIGHT's side of the card, per light: the back-lit
        // term fires exactly when L is on the -N side, and a +N (camera-side)
        // origin re-crosses the card's own plane at t ≈ EPS/|ndl| — where the
        // cutout alpha test re-samples this fragment's own solid texel and
        // commits: vis was identically 0 and the whole wrapped back-light
        // vanished whenever shadows were on (the backlit canopy read flat).
        const vec3 tOrig = P + (leaf ? L : (ndl < 0.0) ? -N : N) * SHADOW_EPS;
        // kSM: the map, with the receiver offset toward the light's side.
        const float smV = (kSM && doShadows && primary && i == 0u)
                ? smSunVis(P, (ndl < 0.0) ? -N : N, vec2(SHADE_THREAD)) : -1.0;
        const float vis = smV >= 0.0 ? smV
                : fastLit() ? 1.0
                : doShadows ? sunShadowVis(tOrig, L, pc.sunTanHalfAngle, /*cheapHit=*/true)
                : 1.0;
        vec3 sun = lights.dirLights[i].color;
        if (fastLit() && smV < 0.0) sun *= fastSunSeen(i);
        tSum += sun * (w * vis * leg);
    }
    // The light from all round behind it, with no ray: a share of the open sky's, or the probes' where that is less, as
    // it is inside a crown. They do not see how the leaves next to one another shade each other, so alone they light a
    // bush flat. Looked up on the side the leaf is seen from: the other may be under the ground (leaf_side.glsl).
    vec3 around = vec3(0.0);
    if (fill > 0.0) {
        around = sampleEnvDiffuse(-N) * kTransAmbient;
        if (leaf && probesEnabled()) {
            float conf;
            const vec3 e = probeIrradianceConf(P, -N, N, conf) * (1.0 / PI);
            around = mix(around, min(around, e * leafThrough(translucency, tint, albedo, albedo) / max(translucency * tCol, vec3(1e-4))),
                         smoothstep(0.0, 0.25, conf));
        }
    }
    return translucency * tCol * (tSum + around * fill);
}

// distFalloff, lightPickWeight, pickAnalyticLight and giHitDirect (the GI
// bounce's direct light), shared with probe_update.comp.
// (and hit_lamps.glsl through it; this shader binds the cluster grid, so a
// hit's lamps are its lamp-grid cell's.)
#define GI_BOUNCE_LAMP_GRID
#include "gi_bounce.glsl"

// Emissive + direct analytic lights (optionally shadowed) + approximate
// diffuse IBL (× ambient occlusion). Shared by the primary surface and the
// reflection hit (so
// reflected geometry is lit + shadowed). Does NOT add the specular lobe — the
// caller adds it (RT reflection for the primary, env IBL for the hit) to avoid
// recursion.

// Set by the PRIMARY demod path only (never at reflection/GI hits): the
// dir/point/spot loops below are skipped because the denoised-shadow channel
// owns them — analyticDirectSplit computes the exact unshadowed sum and the
// denoise recombine adds U × R̃. Rect lights + emissive NEE stay inline.
bool gSkipAnalyticDirect = false;

// The cluster cell (clusterCellBase) of the point being shaded, or
// kNoClusterCell. With a cell, the point and spot lights are the cell's list:
// every lamp of the scene that reaches it, as the primary shade has them.
// Without one they are the lights UBO's eight strongest of each type, or, at
// a traced hit in a scene with lit lamps past those, the lamps of the hit's
// place in the world (gShadingHit below, hit_lamps.glsl).
//
// Set by traceRadiance for the first-leg hits of a trace that runs ALONG THIS
// PIXEL'S VIEW RAY (gTraceAlongView: a thin pane's straight-through leg, the
// blend behind-views). Such a hit stands inside the frustum the grid is built
// over, in this pixel's own column of cells, so the cell at its depth is as
// right for it as the pane's cell is for the pane. A reflected hit can stand
// anywhere, on screen or past the picture's edge, and has no screen cell.
//
// The case: the twin at night from the driver's seat. The scene has far more
// than eight spot lights and the car's own head lamps are not among the eight
// strongest, so the pool they throw on the road was there with the windscreen
// taken out and gone with it in.
const uint kNoClusterCell = 0xFFFFFFFFu;
uint gHitClusterCell = kNoClusterCell;
// The point being shaded is a traced hit (traceRadiance sets it around its
// shade), not a primary surface: with lamps past the UBO's lists and no
// cluster cell, its lamps come from the lamp grid (pickHitLights).
bool gShadingHit = false;
// What of the sun reaches a hit shaded without shadow rays (1: all of it): the rock under a thin sheet of water lies in
// the shadow the sheet lies in (deferred_shade_50_water_glass.glsl).
float gSunThrough = 1.0;

vec3 shadeDiffuseDirect(vec3 P, vec3 N, vec3 V, vec3 albedo, float roughness,
                        float metalness, vec3 emissive, bool doShadows, vec3 diffuseIndirect,
                        vec3 sheenColor, float sheenRoughness,
                        vec3 dielF0,// dielectricF0(ior, specularIntensity, specularColor)
                        float iridescence, float iridescenceIOR, float iridescenceThicknessNm,
                        inout uint seed, bool addEmissive, bool cheapHit) {
    const float NdotV = max(dot(N, V), 1e-4);
    vec3        F0           = mix(dielF0, albedo, metalness);
    // Thin-film iridescence (KHR_materials_iridescence) — shift the Fresnel base
    // before any lobe uses it so the direct analytic lighting matches the path
    // tracer. Skipped when factor == 0 (non-iridescent surfaces pay only the branch).
    if (iridescence > 0.0) {
        const vec3 irid = evalIridescence(1.0, iridescenceIOR, NdotV, iridescenceThicknessNm, F0);
        F0 = mix(F0, irid, iridescence);
    }
    const vec3  diffuseColor = albedo * (1.0 - metalness);
    const vec3  shadowOrig   = P + N * SHADOW_EPS;

    vec3 lit = emissive;

    // REFLECTION-HIT cheap mode (cheapHit): ONE stochastically-picked analytic
    // light (×nL compensation), a 1-ray jittered rect shadow, and a small
    // emitter NEE. The reflection channel rides the ReBLUR temporal
    // accumulation + the roughness-driven spatial blur, which absorb the
    // estimator noise; the PRIMARY path keeps the exhaustive loops.
    uint  pickIdx = 0xFFFFFFFFu;
    float wPick   = 1.0;
    // cheapHit (reflection / denoised hits) normally samples ONE analytic light
    // to keep reflected-hit cost down, leaning on SVGF to average the pick. But
    // with only a handful of analytic lights that stochastic 1-of-N pick is pure
    // variance for no real saving — and in VIEW-DEPENDENT reflections SVGF can't
    // fully average it (the reflection history resets under camera motion), so it
    // shows up as non-deterministic point/spot-light shimmer on metals. (The
    // DIFFUSE/primary path is clean precisely because it always loops every
    // light.) For small light counts, loop them all here too: deterministic,
    // noise-free, at ~nLights shadow rays per reflected hit — no more than the
    // exhaustive eval the primary path already runs. Keep the 1-pick only when
    // there are many lights, where looping all would be the real cost.
    const uint nLights = lights.dirCount + lights.pointCount + lights.spotCount;
    const bool pickUbo = cheapHit && (nLights > 8u);
    // The cell's lights in place of the UBO's point and spot lists (see
    // gHitClusterCell). Never with the one-light pick: that picks in the UBO.
    const bool cellLights = gHitClusterCell != kNoClusterCell && !pickUbo && !gSkipAnalyticDirect;
    // A hit with no cell, in a scene with lamps past the UBO's lists, takes
    // its lights from the cluster buffer, all of them (hit_lamps.glsl). A cheap
    // hit takes a selection of them. A sharp one (what real glass reflects,
    // what shows through water) is shaded as a primary is, every light one by
    // one, and nothing after it averages a sample: it loops the lamps of its
    // lamp-grid cell.
    const bool allLamps  = gShadingHit && !cellLights && lampsPastUbo();
    const bool selLamps  = allLamps && cheapHit;
    const bool gridLamps = allLamps && !cheapHit;
    const bool pickOne   = pickUbo && !allLamps;
    if (pickOne) pickIdx = pickAnalyticLight(P, seed, wPick);
    HitLights sel = noHitLights();
    if (selLamps) sel = pickHitLights(P, N, false, kReflHitLampExact, seed);

    for (uint i = 0u; !gSkipAnalyticDirect && i < lights.dirCount; ++i) {
        if (pickOne && i != pickIdx) continue;
        float wDir = wPick;
        if (selLamps) {
            wDir = hitLightComp(sel, i);
            if (wDir <= 0.0) continue;
        }
        vec3 L = normalize(lights.dirLights[i].direction);
        const float caus = murkSunCaustic(P, L);// walks back along the ORIGINAL L
        const vec3  leg  = murkSunLeg(P, L);     // submerged: refracted, attenuated
        if (dot(N, L) <= 0.0 && !skinReaches(L)) continue;
        // Soft sun shadow: adaptive multi-ray disc visibility (see sunShadowVis;
        // pc.sunTanHalfAngle = 0 → exact hard single-ray shadow). The BRDF
        // response keeps the exact L — only the occlusion test softens.
        // kSM: the shadow map answers the sun at a primary point it covers.
        const float smV = (kSM && doShadows && !cheapHit && i == 0u)
                ? smSunVis(P, N, vec2(SHADE_THREAD)) : -1.0;
        vec3 sun = lights.dirLights[i].color;
        if (fastLit() && smV < 0.0) sun *= fastSunSeen(i);
        float vis = (smV >= 0.0 ? smV
                : fastLit() ? (dot(sun, vec3(1.0)) > 0.0 ? 1.0 : 0.0)
                : doShadows ? sunShadowVis(shadowRayOrigin(P, shadowOrig, L), L, pc.sunTanHalfAngle, cheapHit)
                : i == 0u ? gSunThrough : 1.0) * wDir;
        if (fastLit()) vis *= cloudShadowSample(P) * pdSurfaceLightTransmittance(P, L);// (as analyticDirectSplit has them)
        if (vis <= 0.0) continue;
        // The dapple, on the INLINE path (denoise off, dispatch B, glass/sheen)
        // and at every reflection/GI hit — the same multiplier analyticDirectSplit
        // applies on the demod path, so a submerged plate wears the same net
        // whichever of the two computed it, and so does its reflection. 1.0 with
        // no ocean / no murk / above the surface, which is every scene that has
        // never called setUnderwaterMurk.
        lit += evalLight(N, V, L, NdotV, F0, albedo, roughness, metalness, sheenColor, sheenRoughness)
               * sun * (vis * caus * leg);
    }
    // The UBO's point and spot lamps, then the cell's unified records (a point
    // light there carries the cone sentinel, its spotAtten is exactly 1; the
    // records are a screen cell's, or (allLamps) the lamps of the hit's
    // selection, or a sharp hit's lamp-grid record, kNoLampCell: the buffer
    // itself is walked). One shadow ray for a light that reaches the point,
    // none for one that does not. One loop over all three, so one shadow ray,
    // one shadow-map tap and one lobe in the code: each inline ray-query site
    // costs the driver's compile on its own, and this function is inlined nine
    // times.
    const uint lampCell  = gridLamps ? lampGridCell(P) : kNoLampCell;
    const uint cellCount = selLamps ? 4u
                         : pc.clusterLightCount == 0u ? 0u
                         : cellLights ? lampRecordCount(gHitClusterCell)
                         : gridLamps ? lampListCount(lampCell) : 0u;
    const bool uboLamps = !gSkipAnalyticDirect && !cellLights && !allLamps;
    const uint nPoint   = uboLamps ? lights.pointCount : 0u;
    const uint nSpot    = uboLamps ? lights.spotCount : 0u;
    const uint nLamps   = nPoint + nSpot + cellCount;
    for (uint j = 0u; j < nLamps; ++j) {
        vec3  toL     = vec3(0.0);
        float dist    = 0.0;
        float atten   = 0.0;
        float w       = wPick;
        vec3  color   = vec3(0.0);
        float slot    = 0.0;
        bool  isSpot  = false;
        vec3  lampPos = vec3(0.0);
        if (j < nPoint) {
            const uint i = j;
            if (pickOne && (lights.dirCount + i) != pickIdx) continue;
            toL  = lights.pointLights[i].position - P;
            dist = length(toL);
            if (dist < 1e-4) continue;
            toL /= dist;
            if (dot(N, toL) <= 0.0 && !skinReaches(toL)) continue;
            // Attenuation and the range window BEFORE the shadow ray, as the
            // cell records below and giHitDirect do it: a lamp past its range
            // contributes exactly zero, so its ray is never traced.
            const float decay = lights.pointLights[i].decay;
            atten = 1.0 / max(distFalloff(dist, decay), 0.01);
            const float range = lights.pointLights[i].range;
            if (range > 0.0) {
                const float t  = dist / range;
                const float t4 = t * t * t * t;
                const float wnd = max(1.0 - t4, 0.0);
                atten *= wnd * wnd;
            }
            if (atten <= 0.0) continue;
            slot = lights.pointLights[i].shadowSlot; isSpot = false; lampPos = lights.pointLights[i].position;
            color = lights.pointLights[i].color;
        } else if (j < nPoint + nSpot) {
            const uint i = j - nPoint;
            if (pickOne && (lights.dirCount + lights.pointCount + i) != pickIdx) continue;
            toL  = lights.spotLights[i].position - P;
            dist = length(toL);
            if (dist < 1e-4) continue;
            toL /= dist;
            if (dot(N, toL) <= 0.0 && !skinReaches(toL)) continue;
            const float spotCos   = dot(-toL, lights.spotLights[i].direction);
            const float spotAtten = smoothstep(lights.spotLights[i].cosAngleOuter,
                                               lights.spotLights[i].cosAngleInner, spotCos);
            if (spotAtten <= 0.0) continue;
            const float decay = lights.spotLights[i].decay;
            atten = 1.0 / max(distFalloff(dist, decay), 0.01);
            const float range = lights.spotLights[i].range;
            if (range > 0.0) {
                const float t  = dist / range;
                const float t4 = t * t * t * t;
                const float wnd = max(1.0 - t4, 0.0);
                atten *= wnd * wnd;
            }
            atten *= spotAtten;
            if (atten <= 0.0) continue;// past the range window: no ray for a zero term
            slot = lights.spotLights[i].shadowSlot; isSpot = true; lampPos = lights.spotLights[i].position;
            color = lights.spotLights[i].color;
        } else {
            const uint ci    = j - nPoint - nSpot;
            uint       li    = ci;
            float      wLamp = 1.0;
            if (selLamps) {
                if (sel.comp[ci] <= 0.0 || sel.idx[ci] < lights.dirCount) continue;
                li    = min(sel.idx[ci] - lights.dirCount, pc.clusterLightCount - 1u);
                wLamp = sel.comp[ci];
            } else if (cellLights) {
                li = min(clusterGrid[gHitClusterCell + 1u + ci], pc.clusterLightCount - 1u);
            } else if (gridLamps) {
                li = lampListAt(lampCell, ci);
            }
            toL  = clusterLights[li].position - P;
            dist = length(toL);
            if (dist < 1e-4) continue;
            if (allLamps && lampPastReach(li, dist)) continue;// hit_lamps.glsl: where a lamp ends for a hit
            toL /= dist;
            if (dot(N, toL) <= 0.0 && !skinReaches(toL)) continue;
            const float spotAtten = smoothstep(clusterLights[li].cosAngleOuter, clusterLights[li].cosAngleInner,
                                               dot(-toL, clusterLights[li].direction));
            if (spotAtten <= 0.0) continue;
            atten = spotAtten / max(distFalloff(dist, clusterLights[li].decay), 0.01);
            const float range = clusterLights[li].range;
            if (range > 0.0) {
                const float t  = dist / range;
                const float t4 = t * t * t * t;
                const float wnd = max(1.0 - t4, 0.0);
                atten *= wnd * wnd;
            }
            if (atten <= 0.0) continue;
            slot = clusterLights[li].shadowSlot; isSpot = clusterLights[li].type > 0.5;
            lampPos = clusterLights[li].position;
            color = clusterLights[li].color; w = wLamp;
        }
        const float smV = (kSM && doShadows && !cheapHit)
                ? smLampVis(slot, isSpot, P, N, lampPos, vec2(SHADE_THREAD)) : -1.0;
        if (fastLit() && slot < 0.0) color *= gFastLight.restSeen;
        const float vis = (smV >= 0.0 ? smV
                : fastLit() ? (dot(color, vec3(1.0)) > 0.0 ? 1.0 : 0.0)
                : doShadows ? lampShadowVis(shadowRayOrigin(P, shadowOrig, toL), toL, dist - 1e-2, cheapHit) : 1.0) * w;
        if (vis <= 0.0) continue;
        lit += evalLight(N, V, toL, NdotV, F0, albedo, roughness, metalness, sheenColor, sheenRoughness)
               * color * atten * vis;
    }

    // Rect area lights (analytic, representative-point — Karis 2013): the ones whose quad is
    // hidden (updateLightsUbo; a quad that is drawn is an emitter, and lights as one). These are
    // NOT geometry in the BVH, so reflection rays can't hit them: BOTH the diffuse fill
    // AND the specular highlight must be computed HERE (in shadeDiffuseDirect, so PRIMARY
    // and REFLECTED hits get them — a metal reflecting a rect-lit wall stays correct, and
    // a metal facing the rect shows its highlight). Noise-free (no sampling): the rect is
    // approximated by its closest point to P for diffuse and its closest point to the
    // reflection ray (the most-representative-point) for specular.
    for (uint i = 0u; kSceneBare == 0u && i < lights.rectCount; ++i) {
        RectLight rl = lights.rectLights[i];
        if (fastLit()) rl.color *= gFastLight.restSeen;
        const float uLen = length(rl.halfU);
        const float vLen = length(rl.halfV);
        if (uLen < 1e-6 || vLen < 1e-6) continue;
        const vec3  uN   = rl.halfU / uLen;
        const vec3  vN   = rl.halfV / vLen;
        const float area = 4.0 * uLen * vLen;
        // A flat picture in the shade of a stand-in, by one ray to the light's middle.
        if (gLitPicture && doShadows) {
            const vec3  toM = rl.position - shadowOrig;
            const float mid = max(length(toM), 1e-4);
            if (standInVis(shadowOrig, toM / mid, mid - 1e-2) <= 0.0) continue;
        }

        // DIFFUSE — exact polygon form factor (smooth, physically exact; no hotspots),
        // gated by a SOFT shadow: average visibility over a jittered 4×4 grid of points
        // on the rect (one shadow ray each) → a real penumbra instead of the hard single-
        // ray shaft (the window-frame occlusion was projecting sharp light cones). The
        // per-pixel jitter (stable PCG hash → no flicker) turns the grid's banding into
        // fine high-frequency grain. The smooth form factor carries the falloff.
        {
            const vec3  toC   = rl.position - P;
            const float distC = length(toC);
            if (distC > 1e-4 && dot(toC, rl.normal) < 0.0) {// P in front of the lit face
                const vec3  c0 = rl.position - rl.halfU - rl.halfV;
                const vec3  c1 = rl.position + rl.halfU - rl.halfV;
                const vec3  c2 = rl.position + rl.halfU + rl.halfV;
                const vec3  c3 = rl.position - rl.halfU + rl.halfV;
                const float ff = rectFormFactor(N, P, c0, c1, c2, c3);
                if (ff > 0.0) {
                    float vis = 1.0;
                    if (doShadows && !fastLit()) {
                        // Blue-noise-like jitter via Interleaved Gradient Noise (Jiménez
                        // 2014), replacing the old white-noise PCG hash so the per-pixel
                        // penumbra error is spectrally blue (reads smooth, not clumpy).
                        //
                        // PRIMARY hits (SIDE=4, the clean raster base — NOT temporally
                        // accumulated) keep a STATIC per-pixel pattern: deterministic, no
                        // flicker (the property the static jitter was protecting).
                        // REFLECTION / denoised hits (cheapHit, SIDE=1) are fed through the
                        // reflection SVGF temporal pass, so ANIMATE the pattern per frame:
                        // a static 1-sample shadow is a fixed pattern the temporal denoiser
                        // cannot average — that's what baked in as a static weave + black
                        // speckle on the reflections of distant metals. Per-frame rotation
                        // lets SVGF integrate the single sample into a smooth soft shadow
                        // (it joins the GGX ray + light pick, already animated via reflSeed).
                        // Under DLSS Ray Reconstruction (kRR) the primary takes the
                        // reflection hits' single animated ray too: RR integrates it.
                        const bool  oneRay = cheapHit || kRR;
                        vec2 fpx = vec2(SHADE_THREAD);
                        if (oneRay) fpx += float(pc.frame & 0xFFFFu) * vec2(0.7548776662, 0.5698402910);
                        const float jx  = fract(52.9829189 * fract(dot(fpx,    vec2(0.06711056, 0.00583715))));
                        const float jy  = fract(52.9829189 * fract(dot(fpx.yx, vec2(0.06711056, 0.00583715)) + 0.5));
                        const uint SIDE = oneRay ? 1u : 4u;// 1-ray jittered at reflection hits
                        float vsum = 0.0;
                        for (uint sj = 0u; sj < SIDE; ++sj)
                        for (uint si = 0u; si < SIDE; ++si) {
                            const float fu = (float(si) + jx) / float(SIDE) * 2.0 - 1.0;
                            const float fv = (float(sj) + jy) / float(SIDE) * 2.0 - 1.0;
                            const vec3  sp = rl.position + fu * rl.halfU + fv * rl.halfV;
                            const vec3  sl = sp - shadowOrig; const float sd = length(sl);
                            vsum += (sd > 1e-4) ? shadowVis(shadowOrig, sl / sd, sd - 1e-2) : 1.0;
                        }
                        vis = vsum / float(SIDE * SIDE);
                    }
                    lit += diffuseColor * rl.color * (ff * vis);
                }
            }
        }

        // SPECULAR — most-representative-point: closest point on the rect to the reflection
        // ray, then a GGX lobe WIDENED by the rect's angular size so the highlight spreads
        // to ~the light's apparent size (a glossy/metal surface shows the rect).
        {
            const vec3  R   = reflect(-V, N);
            const float rdn = dot(R, rl.normal);
            vec3 plane = rl.position;
            if (abs(rdn) > 1e-4) {
                const float t = dot(rl.position - P, rl.normal) / rdn;
                if (t > 0.0) plane = P + R * t;
            }
            const vec3 ds  = plane - rl.position;
            const vec3 mrp = rl.position + clamp(dot(ds, uN), -uLen, uLen) * uN
                                         + clamp(dot(ds, vN), -vLen, vLen) * vN;
            vec3 L = mrp - P; const float dist = length(L);
            if (dist > 1e-4) {
                L /= dist;
                const float ndl  = dot(N, L);
                const float cosE = dot(-L, rl.normal);
                if (ndl > 0.0 && cosE > 0.0) {
                    const float vis = doShadows && !fastLit() ? shadowVis(shadowOrig, L, dist - 1e-2) : 1.0;
                    if (vis > 0.0) {
                        const vec3  H     = normalize(V + L);
                        const float NdotH = max(dot(N, H), 0.0);
                        const float angR  = 0.5 * sqrt(area) / dist;               // ~angular radius
                        const float ar    = clamp(roughness + angR, roughness, 1.0);// widen the lobe
                        const float D     = distGGX(NdotH, ar);
                        const float a2    = ggxAlpha2(roughness);
                        const float G     = smithG1(NdotV, a2) * smithG1(ndl, a2);
                        const vec3  F     = fresnelSchlick(max(dot(V, H), 0.0), F0);
                        // Bound the multiplier by the WIDENED lobe's own solid
                        // angle (≈ 4π·α² with α = ar²): D grew as the lobe
                        // narrowed but still swept the light's FULL solid angle,
                        // so a near-mirror surface returned ~8× the light's own
                        // radiance (a mirror cannot out-shine what it reflects —
                        // the ceiling is F·L). The α⁴ cap lands the mirror limit
                        // exactly there and is a no-op on rough surfaces, where
                        // the lobe is already wider than the light.
                        const float solid = min(min(area * cosE / (dist * dist), TWO_PI),
                                                4.0 * PI * ar * ar * ar * ar);
                        lit += (D * G) * F / max(4.0 * NdotV * ndl, 1e-4) * rl.color * (solid * ndl * vis);
                    }
                }
            }
        }
    }

    // Emissive area lights via the coherent emissiveNEE. The CALLER controls when to
    // add it (addEmissive): the PRIMARY surface skips it when ReSTIR DI is on (main()
    // folds its per-pixel RIS pick into the denoised diffuse-indirect channel instead),
    // but REFLECTED hits (traceRadiance) ALWAYS add it — that pick is per screen pixel
    // and does not exist for reflected surfaces, so without this metals reflecting an
    // emissive-lit room lose their reflected lighting (= "metals lost their color").
    // RR (kRR): the reflection hits' small plan at every hit.
    if (addEmissive)
        lit += fastLit() ? fastGlow(N) * diffuseColor
                         : emissiveNEE((cheapHit || kRR) ? 4 : 16, P, N, V, NdotV, F0, albedo, roughness, metalness, seed, doShadows);

    // Diffuse indirect (caller-supplied): visibility-gated env irradiance for
    // the primary surface, crude env IBL for reflected hits. Only modulates the
    // indirect term — direct lights have their own shadows.
    // Env/IBL sheen — grazing-rim fabric glow under image-based light. This is
    // what actually shows on an env-lit fabric (e.g. the satin cushion), where
    // there's no analytic light for the per-light Charlie lobe above. The diffuse
    // base under it gets only what the sheen left (see sheenBaseShare).
    if (dot(sheenColor, sheenColor) > 0.0) {
        const float sheenAlbedo = IBLSheenBRDF(NdotV, sheenRoughness);
        lit += diffuseIndirect * diffuseColor * sheenBaseShare(sheenColor, sheenAlbedo);
        lit += sheenColor * sheenAlbedo * diffuseIndirect;
    } else {
        lit += diffuseIndirect * diffuseColor;
    }
    return lit;
}
