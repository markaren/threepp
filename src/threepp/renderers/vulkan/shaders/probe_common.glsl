// World-space irradiance probe grid — shared sampling logic.
//
// Included by deferred_shade.comp (taps the grid at primary surfaces and at
// GI-ray hit points), particle_light.comp and probe_update.comp (the
// self-feedback tap that makes the cache multi-bounce). Each must declare,
// BEFORE including this file, with matching layouts:
//
//   probeSh[]  — vec4[] storage buffer, kProbeShVecs vec4 per probe (SH-L1 irradiance):
//                  [0] = L00.rgb,  .a = validity (0 = probe inside geometry)
//                  [1] = L1x.rgb,  .a = update count (EMA history length)
//                  [2] = L1y.rgb,  .a = running squared standard error of the
//                        update's mean ray luminance (probe_update's
//                        lighting-change test; no consumer reads it)
//                  [3] = L1z.rgb,  .a = short running mean of the update's
//                        mean ray luminance (same test; no consumer reads it)
//                  [4] = sky openness: SH-L1 (L00, L1x, L1y, L1z) of 1 where a
//                        ray escaped to the sky, 0 where it met something
//   probeDepth[] — uint[] storage buffer, kProbeDepthTexels per probe: an 8×8
//                octahedral map of packHalf2x16(mean, mean²) ray-hit distance,
//                NORMALIZED by probeMaxDistC() (half-safe at any scene scale).
//                0u = texel never updated (fresh grid) → treated as "all
//                clear" so bootstrap can't reject every probe.
//   probeGrid  — the ProbeGridUbo block (probe_grid_ubo.glsl): one scene-fit
//                grid, or camera-centred cascades (finest first). Probe
//                indices below are ABSOLUTE: cascade c's probes occupy
//                [cBase[c].w, cBase[c].w + dims.x·dims.y·dims.z) and a world
//                cell lands in the slot given by probeSlotIndex().
//
// An includer may define PROBE_GRID_OFF to replace the `enabled` test below
// (deferred_shade.comp does, for its specialization probe); without it the
// test is the UBO's, as it always was.
#ifndef PROBE_GRID_OFF
#define PROBE_GRID_OFF (probeGrid.enabled < 0.5)
#endif
//
// ENERGY ACCOUNTING (why nothing double-counts):
//   A probe stores the INCIDENT irradiance from (a) surfaces shaded with
//   direct analytic light + emissive NEE + their own probe-fed indirect —
//   i.e. bounce 1..∞ — and (b) the environment on ray MISSES. It EXCLUDES
//   the emission of emitter surfaces its rays land on and any analytic
//   light arriving at the probe point directly, because every consumer of
//   probeIrradiance(P, N) evaluates those two DIRECT terms at P itself
//   (giRadiance's light loops + emissiveIrradiance; probe_update's copies).
//   So probeIrradiance is exactly "the indirect + sky irradiance at P" and
//   adding  albedo/π · probeIrradiance(P, N)  to a hit's direct shading
//   composes the full outgoing radiance without counting anything twice.
//   The ambient and hemisphere lights are not in it, but for what a sea sends
//   back of them (seaSkyLight; such a ray is not an open one): a consumer adds
//   them itself, times the sky openness of its lookup (probeSkyOpen).

const uint kProbeShVecs = 5u;// must match ProbeGI::kShVecs

// Irradiance from one probe's SH-L1 in direction n (unit surface normal).
// Ramamoorthi & Hanrahan cosine convolution: Â0·Y00 = π·0.282095 = 0.886227,
// Â1·Y1c = (2π/3)·0.488603 = 1.023327. Clamped ≥ 0 (L1 can ring negative).
vec3 probeShIrradiance(uint pIdx, vec3 n) {
    const vec3 c0 = probeSh[pIdx * kProbeShVecs + 0u].rgb;
    const vec3 cx = probeSh[pIdx * kProbeShVecs + 1u].rgb;
    const vec3 cy = probeSh[pIdx * kProbeShVecs + 2u].rgb;
    const vec3 cz = probeSh[pIdx * kProbeShVecs + 3u].rgb;
    return max(c0 * 0.8862269 + (cx * n.x + cy * n.y + cz * n.z) * 1.0233267,
               vec3(0.0));
}

// The share of the cosine-weighted hemisphere round n that is open sky from one
// probe: what the ambient and hemisphere lights, which come from everywhere and
// have no shadow rays, are scaled by at a point the probes light. Measured, not
// the ratio of the probe's light to the environment's: that one says nothing
// where the environment is black, and counts light bounced off the walls as sky.
float probeSkyOpen(uint pIdx, vec3 n) {
    const vec4 o = probeSh[pIdx * kProbeShVecs + 4u];
    return clamp((o.x * 0.8862269 + dot(o.yzw, n) * 1.0233267) * (1.0 / 3.14159265), 0.0, 1.0);
}

// ── Toroidal addressing ──────────────────────────────────────────────────────
// A cascade's window covers world cells cBase .. cBase + dims - 1 per axis,
// and world cell w is stored at slot (w mod dims): the slots a scrolling window
// keeps hold the same world cells before and after the scroll, so their
// history survives. The scene-fit grid is the same thing with cBase = 0, where
// every expression below reduces to the plain index it always was.
ivec3 probePosMod(ivec3 a, ivec3 m) {// a mod m, non-negative (GLSL % is undefined for negative operands)
    return a - m * ivec3(floor(vec3(a) / vec3(m)));
}
ivec3 probeSlotCoord(uint slot) {// linear slot → (x, y, z) in 0..dims-1
    const ivec3 d = probeGrid.dims;
    return ivec3(int(slot) % d.x, (int(slot) / d.x) % d.y, int(slot) / (d.x * d.y));
}
// The world cell stored at slot s of a window whose first probe is world cell
// `base`: the one cell in base .. base + dims - 1 that is ≡ s (mod dims).
ivec3 probeWorldCellOfSlot(int c, ivec3 s, ivec3 base) {
    return base + probePosMod(s - base, probeGrid.dims);
}
// Absolute probe index of world cell w in cascade c.
uint probeSlotIndex(int c, ivec3 w) {
    const ivec3 d = probeGrid.dims;
    const ivec3 s = probePosMod(w, d);
    return uint(probeGrid.cBase[c].w) + uint(s.x + d.x * (s.y + d.y * s.z));
}

// How far the lookup point moves off the surface: biasScale (0.25 by default)
// of the smallest spacing.
float probeBiasLength(vec3 sp) {
    return probeGrid.biasScale * min(sp.x, min(sp.y, sp.z));
}

// ── Probe depth (visibility) — DDGI Chebyshev test (Majercik et al. 2019) ───
// Each probe carries an 8×8 octahedral map of (mean, mean²) ray-hit distance.
// At sample time the point-to-probe distance is tested against the moments in
// that direction: a point statistically BEHIND what the probe saw (r > mean)
// is weighted down by Chebyshev's inequality — this is what stops irradiance
// from leaking through walls that sit between the point and the probe.

const int   kProbeDepthRes       = 8;   // must match ProbeGI::kDepthRes
const int   kProbeDepthTexels    = kProbeDepthRes * kProbeDepthRes;
const float kProbeDepthSharpness = 50.0;// power-cosine blend kernel (paper value)
vec2 probeAtlasTexel() { return vec2(1.0 / 1280.0, probeGrid.atlasInvH); }// 1280 = kProbeTilesPerRow × kProbeTile

// Depth rays saturate here; probes never test points beyond one cell diagonal
// (+ the lookup bias), so 1.5× keeps every real query inside the linear range.
// Per cascade: a coarser cascade's probes see proportionally farther.
float probeMaxDistC(int c) { return 1.5 * length(probeGrid.cSpacing[c].xyz); }

vec2 octEncode(vec3 v) {// unit dir → [-1,1]² octahedral
    v /= (abs(v.x) + abs(v.y) + abs(v.z));
    if (v.z < 0.0) {
        const vec2 s = vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * s;
    }
    return v.xy;
}

vec3 octDecode(vec2 e) {// [-1,1]² octahedral → unit dir
    vec3 v = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        const vec2 s = vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * s;
    }
    return normalize(v);
}

// Texel wrap for the manual bilinear: an octahedral map continues across its
// square edge MIRRORED (the rule DDGI bakes into its 1-texel border gutter —
// we have no gutter, so apply it analytically). Bilinear only ever steps one
// texel out, so single-step handling suffices; both-out = corner → diagonal.
ivec2 octWrapTexel(ivec2 c) {
    const int R = kProbeDepthRes;
    const bool ox = c.x < 0 || c.x >= R;
    const bool oy = c.y < 0 || c.y >= R;
    if (ox && oy) return ivec2((c.x + R) % R, (c.y + R) % R);
    if (ox) return ivec2(clamp(c.x, 0, R - 1), R - 1 - c.y);
    if (oy) return ivec2(R - 1 - c.x, clamp(c.y, 0, R - 1));
    return c;
}

// ── Probe depth atlas: the same maps as a texture, for the hardware to filter ────
// One tile per probe, kProbeTilesPerRow to a row, every cascade's rows below the
// last one's: the 8×8 octahedral texels plus a one-texel border that repeats the
// texels octWrapTexel names, so a bilinear tap needs no wrap and no neighbour.
//   probeDepthAtlas (rg16f)   probeDepth's moments; a texel never updated is 1
// probe_update.comp writes it beside the store. An includer that declares the
// sampler defines PROBE_DEPTH_ATLAS.
const int kProbeTile        = kProbeDepthRes + 2;
const int kProbeTilesPerRow = 128;// must match ProbeGI::kTilesPerRow
ivec2 probeTileOrigin(uint pIdx) {// of the border's corner texel
    return ivec2(int(pIdx) % kProbeTilesPerRow, int(pIdx) / kProbeTilesPerRow) * kProbeTile;
}
// Atlas UV of unit direction d in a tile at the atlas' origin; add probeTileUv.
vec2 probeDirUv(vec3 d) {
    return (octEncode(d) * (0.5 * float(kProbeDepthRes)) + (0.5 * float(kProbeDepthRes) + 1.0)) * probeAtlasTexel();
}
vec2 probeTileUv(uint pIdx) { return vec2(probeTileOrigin(pIdx)) * probeAtlasTexel(); }

// (mean, mean²) of probe pIdx's ray-hit distance around dirFromProbe, still
// NORMALIZED by probeMaxDistC(). Manual 4-tap bilinear with octahedral wrap.
vec2 probeDepthMoments(uint pIdx, vec3 dirFromProbe) {
#ifdef PROBE_DEPTH_ATLAS
    return textureLod(probeDepthAtlas, probeTileUv(pIdx) + probeDirUv(dirFromProbe), 0.0).rg;
#endif
    const vec2  p    = (octEncode(dirFromProbe) * 0.5 + 0.5) * float(kProbeDepthRes) - 0.5;
    const ivec2 base = ivec2(floor(p));
    const vec2  f    = p - vec2(base);
    vec2 m = vec2(0.0);
    for (int i = 0; i < 4; ++i) {
        const ivec2 o    = ivec2(i & 1, i >> 1);
        const ivec2 t    = octWrapTexel(base + o);
        const uint  bits = probeDepth[pIdx * uint(kProbeDepthTexels) + uint(t.y * kProbeDepthRes + t.x)];
        const vec2  d    = (bits == 0u) ? vec2(1.0) : unpackHalf2x16(bits);// 0u = no data → all clear
        const vec2  w2   = mix(1.0 - f, f, vec2(o));
        m += (w2.x * w2.y) * d;
    }
    return m;
}

// Chebyshev visibility weight of probe pIdx for the (biased) point Pb.
// 1 = the probe saw past the point in this direction; → 0 when everything it
// saw stopped well short (a wall in between). Cubed like the paper to crush
// the estimator's long leaky tail. maxDist = probeMaxDistC() of the probe's
// cascade (the stored moments are normalized by it).
float probeChebyshev(uint pIdx, vec3 pPos, vec3 Pb, float maxDist) {
    const vec3  fromProbe = Pb - pPos;
    const float rLen      = length(fromProbe);
    if (rLen <= 1e-4) return 1.0;
    const vec2  mm = probeDepthMoments(pIdx, fromProbe / rLen) * vec2(maxDist, maxDist * maxDist);
    // The stored distances saturate at maxDist — clamp the test distance just
    // under it so an unoccluded probe (mean ≈ maxDist) never self-shadows.
    const float r = min(rLen, 0.95 * maxDist);
    if (r <= mm.x) return 1.0;
    const float v = abs(mm.y - mm.x * mm.x);
    const float d = r - mm.x;
    const float cheb = v / (v + d * d);
    return cheb * cheb * cheb;
}

// The surface a gather ray left, for the lookup at its hit (probeIrradianceAtHit):
// a plane through orgP with geometric normal orgN, the way from orgP that is known
// to be clear (a vector: its whole length is), and how much they count (0 = not
// at all, what every other lookup passes).
struct ProbeSide { vec3 orgP; vec3 orgN; vec3 clear; float w; };
const ProbeSide kProbeNoSide = ProbeSide(vec3(0.0), vec3(0.0), vec3(0.0), 0.0);

// Trilinear-interpolated indirect irradiance at surface point P with normal N
// from ONE cascade's window. Leak handling:
//   • normal-offset bias: the lookup point moves 0.25·min(spacing) off the
//     surface so a wall pixel doesn't straddle the cell boundary into probes
//     behind the wall,
//   • smooth backface weight: probes BEHIND the surface's tangent plane
//     (dot(toProbe, N) < 0) fade out quadratically — they see the wrong side,
//   • Chebyshev visibility (probeChebyshev): probes whose depth map says the
//     point lies BEHIND geometry they can see fade to ~0 — the DDGI depth
//     test, and the primary wall-leak stop. Combined with the backface term
//     through the RTXGI floor + crush curve so barely-visible probes fade
//     smoothly instead of popping at the threshold,
//   • the side of the surface a gather ray left (ProbeSide): beside a concave
//     corner the probes behind that surface are dropped, and the lookup point
//     moves towards where the surface is seen from (probeIrradianceAtHit),
//   • validity: probes whose update rays mostly hit interior backfaces are
//     inside geometry; their stored (black) SH is excluded.
// All-invalid neighbourhoods return vec3(0) — the caller's direct terms stand.
//
// `conf` (out) = valid-weight fraction: the share of the GEOMETRICALLY relevant
// trilinear weight (position × backface × visibility) carried by VALID probes.
// 1 = the full neighbourhood measured something; → 0 where the surrounding
// probes sit inside geometry (thin shells, recessed cavities, models much
// smaller than a grid cell) or none of them can SEE the point (deep crevices)
// and the interpolation would be black not because the point is dark but
// because nothing measured it. Callers that have a cheaper fallback fill (env /
// ambient) should blend by conf instead of trusting a starved neighbourhood.
//
// `edge` (out) = how far inside the window the lookup point sits, in cells,
// clamped to 0..1: 1 a full cell inside the outermost probes, 0 at or beyond
// them (the lookup then clamps to the border probes). The cascade blend uses
// it to hand over to the parent before a window's edge shows.
//
// N is the shading normal, which the SH irradiance is evaluated along. Ng is
// the surface's GEOMETRIC normal, which decides where the lookup point sits
// and which probes are on the visible side. The two part ways on a normal-
// mapped or displaced surface: a displaced wall shaded with its undisplaced up
// normal pushed the lookup point a quarter cell up, into the solid behind the
// wall, no probe could see it, conf collapsed and those pixels fell back to
// the 1-spp gather as dark specks. Callers without a geometric normal pass N
// (the 3-argument probeIrradianceConf).
//
// `open` (out) = the same mean of the probes' sky openness (probeSkyOpen); 1
// where nothing measured it.
vec3 probeIrradianceCascadeConf(int c, vec3 P, vec3 N, vec3 Ng, ProbeSide side, out float conf, out float edge,
                                out float open) {
    conf = 0.0;
    open = 1.0;
    const vec3  sp    = probeGrid.cSpacing[c].xyz;
    vec3 Pb = P + Ng * probeBiasLength(sp);
    if (side.w > 0.0) {// a quarter cell down the clear way, at most half of it
        const float len = length(side.clear);
        if (len > 1e-4) Pb += side.clear * (side.w * min(0.25 * min(sp.x, min(sp.y, sp.z)) / len, 0.5));
    }
    vec3 g = (Pb - probeGrid.cOrigin[c].xyz) / sp;
    const vec3 dm1 = vec3(probeGrid.dims) - 1.0;
    const vec3 ein = min(g, dm1 - g);
    edge = clamp(min(ein.x, min(ein.y, ein.z)), 0.0, 1.0);
    g = clamp(g, vec3(0.0), dm1);
    const ivec3 base = min(ivec3(g), probeGrid.dims - 2);
    const vec3  t    = clamp(g - vec3(base), 0.0, 1.0);
    const float maxDist = probeMaxDistC(c);

    vec3  sum  = vec3(0.0);
    float oSum = 0.0;
    float wSum = 0.0;
    float wGeo = 0.0;// geometric weight ignoring validity — the conf denominator
    for (int i = 0; i < 8; ++i) {
        const ivec3 o    = ivec3(i & 1, (i >> 1) & 1, (i >> 2) & 1);
        const ivec3 pi   = base + o;// window coordinate
        const vec3  w3   = mix(1.0 - t, t, vec3(o));
        const uint  pIdx = probeSlotIndex(c, probeGrid.cBase[c].xyz + pi);
        const vec3  pPos = probeGrid.cOrigin[c].xyz + vec3(pi) * sp;
        vec3 toP = pPos - P;
        const float dLen = length(toP);
        toP = (dLen > 1e-4) ? toP / dLen : Ng;
        const float ndp  = clamp(dot(toP, Ng) * 0.5 + 0.5, 0.0, 1.0);
        // Shading weight = backface × Chebyshev visibility, floored (the
        // least-occluded probe should win over pure black) and crushed below
        // 0.2 (RTXGI curve: w²/0.2² — continuous fade instead of a hard cut).
        float ws = (ndp * ndp) * probeChebyshev(pIdx, pPos, Pb, maxDist);
        // Full weight from a tenth of a cell in front of the ray's origin surface.
        if (side.w > 0.0)
            ws *= mix(1.0, smoothstep(0.0, 0.1 * min(sp.x, min(sp.y, sp.z)), dot(pPos - side.orgP, side.orgN)), side.w);
        ws = max(ws, 1e-4);
        if (ws < 0.2) ws *= ws * ws * (1.0 / (0.2 * 0.2));
        const float wg   = w3.x * w3.y * w3.z * ws;// position × shading weight
        wGeo += wg;
        const float w    = wg * probeSh[pIdx * kProbeShVecs + 0u].a;  // × validity
        if (w <= 1e-5) continue;
        sum  += w * probeShIrradiance(pIdx, N);
        oSum += w * probeSkyOpen(pIdx, N);
        wSum += w;
    }
    // conf gates on BOTH guards: a neighbourhood too occluded to return real
    // irradiance (wSum ≤ 1e-3 → vec3(0) below) must read as unmeasured, not
    // as a trusted black.
    conf = (wSum > 1e-3 && wGeo > 1e-4) ? clamp(wSum / wGeo, 0.0, 1.0) : 0.0;
    // ...and on how much ANY probe could see the point at all. The ratio above is
    // a share: eight probes that all sit behind the surface and behind a wall
    // carry crushed weights, and the division hands them back full confidence. So
    // "none of them can SEE the point" read as conf = 1 whenever those probes were
    // valid, which is exactly what a CLOSED DOUBLE-SIDED mesh produces: a
    // double-sided back is a legitimate shading side, so the probes sealed inside
    // it are never marked invalid (probe_update), they measure black, and the
    // mesh's OUTSIDE read a fully trusted black. The grid is fitted to the scene
    // AABB with its probes inside it, so a scene that is one such object has
    // nothing else: glTF sample XmpMetadataRoundedCube rendered its flat faces
    // grey to black where GL, and a single-sided copy of the same file, were
    // light. Measured on that cube: wGeo < 0.03 across the flat faces, >= 0.3
    // wherever a probe outside the shell could see the surface, 0.1 .. 0.3 in a
    // few healthy spots along the rounded edges. The ramp sits between the two.
    conf *= smoothstep(0.03, 0.1, wGeo);
    if (wSum <= 1e-3) return vec3(0.0);
    open = oSum / wSum;
    return sum / wSum;
}

// Indirect irradiance at P, N from the probe field.
//   scene-fit grid (cascadeCount 1): the one window, exactly as before.
//   cascades: the FINEST window that holds P with a cell to spare, blended
//     with its parent as the point nears that window's edge (edge → 0) and
//     where the fine probes measured nothing (conf → 0: inside a hull, under a
//     deck, a cavity smaller than a fine cell). The parent carries the same
//     light at coarser resolution, so the handover is a resolution change,
//     not a lighting change. Beyond the coarsest window conf → 0 and the
//     caller's fallback (gather / env) stands, as it did outside the scene-fit
//     grid.
// The finest cascade window whose probes surround P (the coarsest when none
// does; 0 for the scene-fit grid).
int probeWindowAt(vec3 P) {
    int c = 0;
    for (; c < probeGrid.cascadeCount - 1; ++c) {
        const vec3 g   = (P - probeGrid.cOrigin[c].xyz) / probeGrid.cSpacing[c].xyz;
        const vec3 ein = min(g, vec3(probeGrid.dims) - 1.0 - g);
        if (min(ein.x, min(ein.y, ein.z)) > 0.0) break;
    }
    return c;
}

vec3 probeIrradianceSideConf(vec3 P, vec3 N, vec3 Ng, ProbeSide side, out float conf, out float open) {
    conf = 0.0;
    open = 1.0;
    if (PROBE_GRID_OFF) return vec3(0.0);
    float edge;
    if (probeGrid.cascadeCount <= 1) return probeIrradianceCascadeConf(0, P, N, Ng, side, conf, edge, open);
    const int c = probeWindowAt(P);
    float confF;
    const vec3 eF = probeIrradianceCascadeConf(c, P, N, Ng, side, confF, edge, open);
    if (c + 1 >= probeGrid.cascadeCount) {
        conf = confF * edge;
        return eF;
    }
    // The parent cascade only matters where the fine one is not fully trusted:
    // inside the fine window (edge == 1) with a confident sample (confF >= 0.5)
    // the mix below returns eF exactly, so the parent's 8-probe fetch is skipped.
    const float wF = edge * smoothstep(0.0, 0.5, confF);
    if (wF >= 1.0) {
        conf = confF;
        return eF;
    }
    float confP, edgeP, openP;
    const vec3  eP = probeIrradianceCascadeConf(c + 1, P, N, Ng, side, confP, edgeP, openP);
    conf = mix(confP * edgeP, confF, wF);
    open = mix(openP, open, wF);
    return mix(eP, eF, wF);
}

vec3 probeIrradianceSideConf(vec3 P, vec3 N, vec3 Ng, ProbeSide side, out float conf) {
    float open;
    return probeIrradianceSideConf(P, N, Ng, side, conf, open);
}

vec3 probeIrradianceConf(vec3 P, vec3 N, vec3 Ng, out float conf) {
    return probeIrradianceSideConf(P, N, Ng, kProbeNoSide, conf);
}

// ... and how much of the ambient light reaches P: the sky openness there, 1
// where the probes measured nothing (as the environment stands in for them there).
vec3 probeIrradianceOpen(vec3 P, vec3 N, vec3 Ng, out float conf, out float ambientVis) {
    float      open;
    const vec3 e = probeIrradianceSideConf(P, N, Ng, kProbeNoSide, conf, open);
    ambientVis   = mix(1.0, open, smoothstep(0.0, 0.1, conf));
    return e;
}

vec3 probeIrradianceConf(vec3 P, vec3 N, out float conf) {
    return probeIrradianceConf(P, N, N, conf);
}

// How far P lies beyond the coarsest window: 0 a full cell inside its outermost
// probes, 1 at or beyond them, the same lookup point and ramp as that window's
// `edge` above (conf fades out over the same cell). Each window holds the finer
// ones, so 1 = outside every window: no probe measured anything there.
float probeBeyondWindows(vec3 P, vec3 N) {
    if (PROBE_GRID_OFF) return 1.0;
    const int   c     = max(probeGrid.cascadeCount, 1) - 1;
    const vec3  sp    = probeGrid.cSpacing[c].xyz;
    const vec3  g     = (P + N * probeBiasLength(sp) - probeGrid.cOrigin[c].xyz) / sp;
    const vec3  ein   = min(g, vec3(probeGrid.dims) - 1.0 - g);
    return 1.0 - clamp(min(ein.x, min(ein.y, ein.z)), 0.0, 1.0);
}

// The share of the sky over P that lights the air there (probeSkyOpen towards up):
// the mean of the probes round P that see it. Air has no normal, so none is asked
// for. 1 where no probe measured it: outside every window (over a cell), or with
// none of the eight updated and in sight. An invalid probe counts a hundredth: a
// shut double-sided room without a lamp has no other (probe_update, SEALED IN), and
// its air is dark. A measured 0.95 counts as open sky: the running mean of a probe
// in the open wavers a per cent or so under 1.
float probeAirOpen(vec3 P, vec3 up) {
    const int   c      = probeWindowAt(P);
    const vec3  sp     = probeGrid.cSpacing[c].xyz;
    const vec3  dm1    = vec3(probeGrid.dims) - 1.0;
    vec3        g      = (P - probeGrid.cOrigin[c].xyz) / sp;
    const vec3  out3   = max(-g, g - dm1);
    const float beyond = max(max(out3.x, max(out3.y, out3.z)), 0.0);// cells past the window
    if (beyond >= 1.0) return 1.0;
    g = clamp(g, vec3(0.0), dm1);
    const ivec3 base    = min(ivec3(g), probeGrid.dims - 2);
    const vec3  t       = clamp(g - vec3(base), 0.0, 1.0);
    const float maxDist = probeMaxDistC(c);
    float oSum = 0.0;
    float wSum = 0.0;
    for (int i = 0; i < 8; ++i) {
        const ivec3 o    = ivec3(i & 1, (i >> 1) & 1, (i >> 2) & 1);
        const vec3  w3   = mix(1.0 - t, t, vec3(o));
        const uint  pIdx = probeSlotIndex(c, probeGrid.cBase[c].xyz + base + o);
        if (probeSh[pIdx * kProbeShVecs + 1u].a < 0.5) continue;// never updated
        float w = w3.x * w3.y * w3.z * max(probeSh[pIdx * kProbeShVecs + 0u].a, 0.01);
        w *= probeChebyshev(pIdx, probeGrid.cOrigin[c].xyz + vec3(base + o) * sp, P, maxDist);
        oSum += w * probeSkyOpen(pIdx, up);
        wSum += w;
    }
    const float open = wSum > 1e-3 ? min(oSum / (0.95 * wSum), 1.0) : 1.0;
    return mix(open, 1.0, beyond);
}

vec3 probeIrradiance(vec3 P, vec3 N) {
    float conf;
    return probeIrradianceConf(P, N, conf);
}

// Whether a hit is so near to where the ray left that the grid does not tell the two apart, 0 to 1.
float probeNearHit(vec3 hitP, float tHit) {
    const vec3  sp   = probeGrid.cSpacing[probeWindowAt(hitP)].xyz;
    const float cell = min(sp.x, min(sp.y, sp.z));
    return 1.0 - smoothstep(0.25 * cell, cell, tHit);
}

// The probe light at the hit of a ray traced from a surface: hitN faces the
// ray, orgP / orgN are where the ray left and that surface's geometric normal
// on the side it left from.
//
// A hit that FACES the surface the ray left, closer to it than the grid
// resolves, sits in a gap the probes cannot see into, and neither lookup is
// right there. The hit's own fades out every probe on the origin's side (behind
// its tangent plane) and keeps the ones beyond the origin's surface, and an
// 8x8 depth map cannot tell a gap of a few centimetres from that surface: the
// Chebyshev test passes them, so the gap gets whatever lies past the surface.
// The origin's lookup sits on the side the ray came from; evaluated along hitN
// it gives the light the room sends at the origin's surface, which an open gap
// gets and a deep one does not. The gap is no brighter than either, so it
// takes the lower of the two.
//
// Cases. The research-scenes classroom: sticky notes curled 2 to 5 cm off a
// corkboard 6 cm in front of a wall, with open sky behind the wall. The hit's
// own lookup lit the notes' undersides with that sky, and Ray Reconstruction,
// which integrates the one gather ray a pixel takes, drew it as a bright rim
// along every note's lifted edges; the origin's lookup is the lower there.
// bathroom2: the closed space behind a wall mirror, and a folded towel's
// layers. Past those surfaces lies nothing lit, the hit's own lookup is the
// lower and the gap stays dark, as a 16k-sample path trace has it (the
// origin's alone lit the wall along the mirror's edge).
//
// Only a facing hit. In a CONCAVE CORNER (hitN along the origin's surface) half
// the hit's own probes are on the origin's side and its lookup stands, without
// the other half: those sit behind the surface the ray left, and the Chebyshev
// test cannot be left to stop them. A probe 10 cm above a roof looks down past
// its edge at a slant; the 8x8 map averages the roof with the open sky there, the
// variance is large and the test passes it. Such a probe stands in the sun, so a
// wall point 3 cm under the ceiling took 69 % of its light through the roof (1 m
// cells; CPU model of a row of rooms), and since a pixel beside the edge sends
// half its rays to such points, every edge of the room drew as a bright seam, 2
// to 3 times the path trace. The ray is proof that the hit is in front of the
// plane it left; the closer the hit, the surer that a probe behind it is not.
// Where THREE surfaces meet, the third is not known to the ray, and the probes
// behind it kept a bright spot in every such corner. What is known is the way to
// the eye: orgClear, from orgP to where it is seen from, crosses nothing, so a
// quarter of a cell down it the lookup point is in the open, off all three.
// Taking the origin's whole lookup in the corner as well moved every room corner
// of the classroom, against the path trace as often away from it as toward it.
//
// Both hand over between a quarter and a whole cell, where the grid starts to
// resolve the distance (the classroom's cells are 0.4 m).
vec3 probeIrradianceAtHit(vec3 hitP, vec3 hitN, vec3 orgP, vec3 orgN, vec3 orgClear, float tHit) {
    if (PROBE_GRID_OFF) return vec3(0.0);
    const float near   = probeNearHit(hitP, tHit);
    const float facing = smoothstep(0.5, 0.85, -dot(hitN, orgN));
    float conf;
    const vec3  eHit = probeIrradianceSideConf(hitP, hitN, hitN, ProbeSide(orgP, orgN, orgClear, near * (1.0 - facing)), conf);
    // 1 = the hit's own lookup alone; below it the gap's lower estimate.
    const float w = max(1.0 - near, 1.0 - facing);
    if (w >= 1.0) return eHit;
    const vec3 eOrg = probeIrradianceConf(orgP, hitN, orgN, conf);
    return mix(min(eHit, eOrg), eHit, w);
}
