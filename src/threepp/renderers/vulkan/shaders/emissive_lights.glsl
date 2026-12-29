// Emitter LIGHT TABLE + the sample PLAN shared by every coherent emitter-NEE loop
// (emissiveNEE, emissiveSpecNEE, the two emissiveIrradiance copies).
//
// WHY. The coherent stratified power-CDF pick is noise-free, but a handful of strata
// cannot RESOLVE several small emitters. The sailboat's port/starboard nav lights are
// ~1-3 % of the emitter power each: at a reflected hit (4 strata) at most ONE stratum
// lands on them, and which light it lands on moves whenever the TOTAL power moves
// (the lighthouse lamp's 5 % glow wobble) — the reflected sail flipped red ↔ green a
// few times a second ("a pulsating light that isn't") and, with other power splits,
// simply lost both lights. The primary surface never showed it: ReSTIR DI samples
// emitters per pixel (RIS over fresh candidates every frame); reflected / GI / probe
// hits have no such pick and rely on this one.
//
// FIX — COVERAGE mode. With ≤ kEmissiveCoverMaxLights emissive instances every light
// gets ≥ 1 sample and the remaining strata go ∝ power among the lights that still need
// AREA sampling. A light that is SMALL from the shading point (bounding radius ≤
// kEmProxyMaxRatio × distance) is shaded as ONE point at its centre with a direction-
// dependent projected area: exact for a sphere (irradiance Le·πr²/d²), A/4 (Cauchy's
// mean) for any closed shell, A·cosθ for a one-sided panel — no triangle pick, so
// nothing can flip and no far-side rejection. Bigger / closer lights keep the
// stratified triangle sampling, confined to that light's own CDF range (a lone big
// panel at 16 strata is bit-identical to before). Many-light scenes (Bistro: hundreds
// of emissive instances) keep the global pick untouched. Deterministic and pixel-
// coherent throughout — still zero temporal noise. Cost: a loop of ≤ max(EM, L)
// samples, so a caller asking for 2 (GI / probe) may trace up to 8.
//
// BUFFER LAYOUT (host: buildAndUploadEmissiveTris):
//   [0, N)        EmTri triangles, running power CDF in v1.w      (N = pc.emissiveCount);
//                 emission.w = the sides it shines from in the low 2 bits (emShownCos)
//                 + 4 * the path tracer's opaque share
//   [N]           header: v0.x = light count L (float-int), v0.y = gateK (the range
//                 gate's exposure term, 0 = gate off), v0.z = the float index of the
//                 packed CDF (float-int); v1.xyz = the corner the light points'
//                 places are counted from and v1.w the step, 0 where the list has
//                 none (emPointsOpen); v2.xyzw, emission.xyzw = the TLAS
//                 instanceCustomIndex of lights 0..7 (float-ints, -1 = none), written
//                 when L <= kEmissiveCoverMaxLights (emLightOfInstance); rest 0
//   [N+1, N+1+L)  EmLight records, written only when L ≤ kEmissiveGateMaxLights (the
//                 coverage mode reads them only when L ≤ kEmissiveCoverMaxLights):
//                   v0.xyz centre, v0.w bounding radius
//                   v1.xyz Σ area·n̂ (world; ≈ 0 for a closed shell; n̂ the back's
//                   for a light that shines from its back; under an emissive map
//                   each area by its part of the mean radiance), v1.w CDF start
//                   v2.x triBegin, v2.y triCount (float-ints; negative: never a
//                   point proxy, and a quarter more: a ball, emIsBall), v2.z area,
//                   v2.w power
//                   emission.rgb Le, emission.w gate = max(Le)·area
//   then          only when kEmissiveCoverMaxLights < L ≤ kEmissiveGateMaxLights:
//                 a second record per light, all that emPickBuild reads of it:
//                   v0 as above, v1.xyz ½·Σ area·n̂ (0 for a double-sided light),
//                   v1.w 0, v2.w luminance of Le
//                   v2.xyz, emission.xyz the matrix M (xx yy zz, xy xz yz): the
//                   light shows |M·w| + v1.xyz·w toward w (host: emitterFacing)
//   then          N floats, each triangle's v1.w again, zero padded to a whole
//                 record (the packed CDF, read through EM_CDF)
//   then          only when an emissive map lights some record (header v0.w is its
//                 float index, else 0): eight floats a triangle, its corners' uv
//                 and its entry (-1: no map), read by the path tracer's NEE. Under
//                 a map a record is a triangle or a piece of one, and its emission
//                 the mean of the texels there (host: EmitterTexture.hpp).
//   then          under such a map, and L ≤ kEmissiveGateMaxLights: two floats a light,
//                 the record at which its few large parts begin and how many it has (0:
//                 none, its triangles are few themselves), padded to a whole record
//   then          those parts, as EmTri triangles (host: EmitterPieces::few), which the
//                 fast mode sums whole (fast_glow.glsl)
//   then          in the fast mode, when L > kEmissiveGateMaxLights: the lights' few large
//                 parts as above, and the lights in groups of groups (host: EmitterGroups.hpp),
//                 a first record of every group and light, then a second one of each. The
//                 header's v2.x is the record they begin at, v2.y how many there are (0: the
//                 list is too long, more than kEmitterGroupsMost). A light's second record says
//                 where its parts are: v1.w the first, emission.w how many (0: none)
// Needs, from the including shader: EmTri emissiveTris[], pc.emissiveCount,
// pc.emissiveTotalPower. EM_CDF_FIRST and EM_CDF are optional (below), and so is
// EM_POINT, for a shader that reads the light points. Callers check
// pc.emissiveCount > 0 before planning.

#define kEmProxyMaxRatio 0.25// bounding radius / distance at or below which a light is a point
// ...and only when the light is TESSELLATED (spheres, cylinders, lamp meshes). The
// proxy's closed-shell term is A/4 (exact for a sphere, ~20 % off for a cylinder, up
// to 50 % off face-on for a box), so a coarse box-like emitter keeps its area strata
// instead: a lone 12-tri emissive cube renders bit-identically to the global pick.
// In a highlight drawn from light points a light is one point only while it is small beside
// the lobe, up to this times its alpha: a globe of 0.3 m, 3 m over a floor of roughness 0.3,
// had a highlight 0.7 times as wide as the path trace's, and hard shadows in it.
#define kEmPointLobe 0.3
// Up to this many of its radii from a light's centre a sample takes all kEmPickPoints of its
// light points.
#define kEmBeside 1.5
// (The radius of a ball just around a ball lamp's corners / its bounding radius, half the
// diagonal of its box)^2: 1/3 and some room.
#define kEmBallRim 0.36
// A light's share of the spare strata, extra * power / areaPower, is an integer
// for a lone area light (extra * P / P) and for lights of equal power (extra / k),
// and the float quotient is that integer or one ulp under it depending on the
// bit pattern of the power. The host sums a moving emitter's power from its
// world-space triangle areas every frame, so the pattern changes with the pose:
// a plain floor() gave a lone rotating torus knot 7 strata instead of 8 on 17
// of 240 frames (the frames where float32 7 * P / P < 7), and every lighting
// point moved for that frame. A share within kEmShareSnap below an integer
// counts as that integer. The shares still sum to at most `extra`:
// kEmissiveCoverMaxLights * kEmShareSnap < 1.
#define kEmShareSnap 0.015625

// WHO DRAWS A LIGHT'S SPECULAR: the strata here, or the reflection ray.
// The coherent strata stand in for a light with n points. Through a lobe that is
// wide against the gaps between them that is a noise-free quadrature; through a
// lobe that is narrow against them it is n separate highlights where the light's
// mirrored image belongs (an emissive torus knot 1.1 m over a roughness-0.22
// floor: three or four blobs). The reflection ray draws that image, and it hits a
// light that fills its lobe on most samples, so it has none of the spike train
// that made the strata the owner of a SMALL lamp's specular (emissiveSpecNEE).
// Per light, from the shaded point, with y = (the light's solid angle) /
// (pi a2), the lobe's solid angle taken as 1 / D(n):
//   spacing  y / n   the solid angle one stratum stands for, against the lobe
//   hit      y       a GGX lobe sample hits the light with chance about y / (4 + y)
//                    (the half-vector cone of a light of half-angle t is t / 2, and
//                    GGX's cdf in it is tan2 / (a2 + tan2))
// The ray's share of light l is smoothstep(spacing) * smoothstep(hit): the strata
// must be too sparse AND the ray must hit. A stochastic lobe draws a bright light
// it misses on 1 sample in 3 as grain the filter does not take out (rg_ab's room:
// its 3 m panel of Le 18 on the roughness-0.25 gold sphere, y = 7.7, when the
// ramp ended at y = 3), so the ramp runs from 75 % of samples hitting to 89 %;
// below it the strata keep the light. (A roughness-0.22 floor under a glowing knot
// is clean from y = 40 up, 8 % misses; a ramp to y = 96 brought its strata
// blobs back on the near floor.) The strata keep the rest
// (emissiveSpecNEE), and the reflection hit scales the emitter it hit by the
// same number (emLightOfInstance, gReflEmitterRayShare), so the two add to one.
// Coverage mode only (L <= kEmissiveCoverMaxLights); elsewhere the share is 0,
// and so is it where the ray cannot hold the image (deferred_shade.comp,
// rayShareScale): in the STOCHASTIC band (roughness 0.25 and up,
// kReflStochastic) the ray is a 1-spp lobe sample; on a MOVING mesh
// (kInstFlagMoving) the reflection history is of other normals; and on a
// CURVED surface (specAaKernelSq) the mirror direction turns from pixel to
// pixel and one ray through the gloss blur is patches. A 3 m panel mirrored
// in a roughness-0.15 metal knot: turning, a jagged patch; at rest, scattered
// patches; the strata draw a smooth band in both. The hand-off is for the
// flat glossy floor under a light, where the strata drew their blobs.
#define kEmRaySpacing0 0.1
#define kEmRaySpacing1 0.5
#define kEmRayHit0     12.0
#define kEmRayHit1     32.0
// Light points leave no gaps, and the ray's image is sharper than the lobe's: a window over
// a road of roughness 0.2 is 4 % off the path trace by them, 12 % by the ray. The ray is the
// better one only for a lamp so large that few of the points fall in the lobe, and the
// firefly clamp cuts those.
#define kEmRayDrawn0   64.0
#define kEmRayDrawn1   256.0
#define kEmNoLight     0xFFFFFFFFu

struct EmPlan {
    int  count;                        // samples to take (loop bound)
    bool cover;                        // coverage mode (else the global stratified pick)
    uint L;                            // lights in the table (coverage mode)
    uint proxyBits;                    // bit l: light l is a point proxy from this P
    uint n[kEmissiveCoverMaxLights];   // strata per light (coverage mode)
    float weighed;                     // > 0: lights drawn by gEmPickW, this their sum (emPlanBuildHit)
};

struct EmSample {
    vec3  lp;      // lighting point (world)
    vec3  L;       // unit direction P → lp
    float dist;    // |lp − P|
    float backoff; // shorten the shadow ray toward lp by this (proxy: the light's radius)
    vec3  Le;      // emission radiance
    float gw;      // geometry ÷ pdf: (area·cosLight)/(pickPdf·dist²), or A_proj/dist² for a proxy
    float w;       // plan weight: 1/strata-of-this-light, or 1/EM in global mode
    uint  light;   // index in the light table (coverage mode), else kEmNoLight
};

// THE SIDES A TRIANGLE SHINES FROM, those its material draws (emission.w & 3; the host
// swaps them for a mirrored instance):
//   1 its front, 2 its back,
//   0 both: a double-sided sheet, or a transmissive surface,
//   3 both, of a double-sided mesh that is no sheet: a box, a tube, a string of bulbs.
//     Seen from outside, its far sides are behind its near ones.
// Returns the cosine at the light, <= 0 where the triangle sends nothing toward the
// point; `c` is the cosine to its front normal. `far`: a 3 shines from both sides, for
// a caller whose shadow ray the lamp's own near side stops. Else from its front alone.
float emShownCos(uint sides, float c, bool far) {
    return sides == 1u ? c : sides == 2u ? -c : (sides == 0u || far) ? abs(c) : c;
}
float emShownCos(in EmTri t, float c, bool far) { return emShownCos(uint(t.emission.w + 0.5) & 3u, c, far); }
// The cosine a light's flat part (its record's v1.xyz) shows, by the sides of its first triangle.
float emShownFlat(in EmTri r, float c) {
    const uint sides = uint(emissiveTris[uint(r.v2.x + 0.5)].emission.w + 0.5) & 3u;
    return sides == 1u || sides == 2u ? max(c, 0.0) : abs(c);
}

// A kernel for a list longer than the light table knows no more than that: all the code for
// fewer lamps goes. It stands in for another list's kernel only until that is compiled, and
// picks by power till then.
uint emLightCount() {
#ifdef EM_POINT
    if (kLightPoints == 2u) return uint(kEmissiveGateMaxLights) + 1u;
#endif
    return uint(emissiveTris[pc.emissiveCount].v0.x + 0.5);
}

// RANGE gate. A lamp that is on costs the frame its sampling at EVERY shaded point,
// lit by it or not: a fishing boat's lanterns and twelve cars' tail lamps were 3 ms
// of a 19 ms daylight frame on a site they light nothing of. Light i can give a
// surface at P at most the irradiance max(Le)·A/d² (d from its bounding sphere), and
// the host knows the exposure: under gateK·gate_i/d² = 1 the light adds less than its
// display threshold (buildAndUploadEmissiveTris) to a white surface that faces it.
// Returns the largest such ratio over the lights; below 1 no emitter is worth a
// sample at P and the caller returns black. No table or the gate off: always above 1.
float emGateBound(vec3 P) {
    const uint  L = emLightCount();
    const float k = emissiveTris[pc.emissiveCount].v0.y;
    if (k <= 0.0 || L == 0u || L > uint(kEmissiveGateMaxLights)) return 1e30;
    float m = 0.0;
    for (uint l = 0u; l < L; ++l) {
        const vec4  cr = emissiveTris[pc.emissiveCount + 1u + l].v0;
        const float d  = max(length(cr.xyz - P) - cr.w, 0.0);
        m = max(m, emissiveTris[pc.emissiveCount + 1u + l].emission.w / max(d * d, 1e-6));
    }
    return m * k;
}

// Whether the light of record r is a ball of one colour that shines outward (host: emitterBall).
bool emIsBall(in EmTri r) { return fract(r.v2.y) > 0.0; }

// Whether the light of record r has light points enough of its own to be drawn from them:
// four in every set.
bool emLightDrawn(in EmTri r) { return r.v2.w * float(kEmSetPoints) >= 4.0 * pc.emissiveTotalPower; }

// `pointRatio`: up to this radius / distance a tessellated light drawn from light points is
// one point instead.
EmPlan emPlanBuild(vec3 P, int EM, float pointRatio) {
    EmPlan pl;
    pl.count = EM; pl.cover = false; pl.L = 0u; pl.proxyBits = 0u; pl.weighed = 0.0;
    for (int i = 0; i < kEmissiveCoverMaxLights; ++i) pl.n[i] = 0u;
    const uint L = emLightCount();
    if (L == 0u || L > uint(kEmissiveCoverMaxLights)) return pl;// global pick
    pl.cover = true; pl.L = L;
    float pw[kEmissiveCoverMaxLights];
    float areaPow = 0.0;// power of the lights that still need AREA sampling
    for (uint l = 0u; l < L; ++l) {
        const EmTri r = emissiveTris[pc.emissiveCount + 1u + l];
        pw[l] = r.v2.w;
        const float d = length(r.v0.xyz - P);
        const bool proxy = (r.v0.w <= (emLightDrawn(r) || emIsBall(r) ? pointRatio : kEmProxyMaxRatio) * d) && (int(r.v2.y) >= kEmProxyMinTris);
        if (proxy) pl.proxyBits |= (1u << l); else areaPow += r.v2.w;
        pl.n[l] = 1u;// every light gets at least one
    }
    const int extra = max(EM - int(L), 0);
    if (extra > 0 && areaPow > 0.0) {
        for (uint l = 0u; l < L; ++l) {
            if ((pl.proxyBits & (1u << l)) != 0u) continue;// a point needs no more strata
            pl.n[l] += uint(floor(float(extra) * pw[l] / areaPow + kEmShareSnap));
        }
    }
    int cnt = 0;
    for (uint l = 0u; l < L; ++l) cnt += int(pl.n[l]);
    pl.count = cnt;
    return pl;
}

// Sample s of the plan. false = contributes nothing (degenerate / grazing / emitter
// facing away from P). `far`: emShownCos's, for the GI irradiance, whose shadow ray
// stops at every opaque surface, the lamp's own included.
//
// `shift` turns the plan's stratified pattern (the stratum position and the R2
// barycentrics), a Cranley-Patterson rotation in [0, 1)^3. kEmCoherent (0.5 in
// every dimension) is the fixed pattern: the same lighting points for every pixel
// and frame, smooth, which suits the 16 samples of a primary. With the 2 samples
// a GI or probe ray's hit takes, a fixed pattern is a two-point quadrature, wrong
// wherever the hit is near a large light: the research scenes' kitchen, lit by
// window-sized panels, came out 22 % brighter than the path tracer on its first
// bounce, and 1 % with 32 samples. Those callers pass a random shift per call,
// which makes the two samples an unbiased estimate the denoiser and the probes'
// averaging integrate.
const vec3 kEmCoherent = vec3(0.5);
// NEAR-FIELD BOUND (EM_MAX_SAMPLE_SOLID_ANGLE, set by the includer; unbounded by
// default). An area sample stands for the solid angle A·cosθ_l / d² of its
// triangle. Within ~sqrt(A / 2π) of the triangle, a sample landing near the foot
// of the point claims more than the hemisphere's 2π: the 1/d² of area sampling.
// That tail is part of an unbiased estimate (a lamp's bulb lighting the inside of
// its shade from a few centimetres), so the per-pixel paths keep it, where one
// sample is one pixel's frame. The probe update bounds it at 2π (see
// probe_update.comp): there one such sample, taken into a probe whole, stayed lit
// for seconds. Sampling the triangle by solid angle would keep the tail without
// the spikes.
#ifndef EM_MAX_SAMPLE_SOLID_ANGLE
#define EM_MAX_SAMPLE_SOLID_ANGLE 1e30
#endif
const float kEmMaxSampleSolidAngle = EM_MAX_SAMPLE_SOLID_ANGLE;
// The running power CDF the binary searches walk. EM_CDF(first, i) is triangle
// i's value and EM_CDF_FIRST the `first` it takes, evaluated once per search.
// The default reads the triangle record's v1.w. An includer that declares a
// float view of the buffer defines both and reads the packed copy.
#ifndef EM_CDF
#define EM_CDF_FIRST 0u
#define EM_CDF(first, i) emissiveTris[i].v1.w
#endif
// THE LIGHT POINTS. Above kEmissiveGateMaxLights there is no table to weigh the lamps
// by, and a point is lit by samples of the whole list: 64 for a highlight, 32 for a hit
// in a mirror. Under Ray Reconstruction every pixel draws its own, and each was a power
// looked up in the CDF and a triangle's 64 bytes, scattered from pixel to pixel: 4 to 5 ms
// of the 22 of a hall under 90 lamps (1080p, RTX 5080), most of it waiting for memory. So
// a pass draws samples for all pixels, new ones every frame, 16 bytes each, into the pixel
// sort's buffer (emitter_points.comp): kEmPointSets sets of kEmSetPoints, a set with one in
// each of kEmSetPoints equal shares of the list's power, as a pixel's strata had. The pixel
// draws the set.
//
// A list of the coverage mode has them too, and a light takes those that lie on it (the
// lights' shares of the power are stretches of the list): from four or eight fixed places a
// lone lamp's highlight was as many blobs, and places of the pixel's own, looked up one by
// one, made the frame of a room lit by a knot of 17 000 triangles 1.6 times as long. A ball
// needs none (emPickBall).
//
// What the points of a frame get wrong of a lamp they get wrong for every pixel it lights,
// and the denoiser takes that for a lamp that flickers. A lamp with n points in all is
// seen by one pixel in kEmPointSets / n, so the pixels' own noise hides it as far as about
// 3 * kEmPointSets of them are averaged: 53 pixels square at 1024 sets. At 64 (14 square)
// a window's highlight on a road flickered and lost up to a fifth of its light among
// street lamps 60 times as bright.
//
// Without Ray Reconstruction all pixels take the same few samples (kEmCoherent) and the
// search costs little; nor are there points for a list between those two, one spread wider
// than their places can be counted in (kEmPointReach), or a frame whose pixels are not sorted.
// kLightPoints says there are, and the frame is asked all the same: a kernel that has the
// code may draw one that has none.
#ifdef EM_POINT
struct EmPoints {
    vec3  corner;// their places are counted from it,
    float unit;  // in these steps; 0: the list has none
};
struct EmPoint {
    vec3 at;   // on one of the list's triangles
    vec3 n;    // the triangle's front normal
    uint sides;// it shines from (emShownCos)
    vec3 hue;  // its radiance at luminance 1. The point stands for the list's whole
               // power, luminance times area, so an area sample's weight is
               // hue * power * cosLight / d^2.
};
EmPoints gEmPoints;
void emPointsFind() {
    const vec4 counted = emissiveTris[pc.emissiveCount].v1;// (the header)
    gEmPoints = EmPoints(counted.xyz, counted.w);
}
bool emPointsOpen() {
    if (kLightPoints == 0u || pc.sortAddr == uvec2(0u)) return false;
    emPointsFind();
    return gEmPoints.unit > 0.0;
}
// Where the point of set `set` in the k-th of `count` equal shares of the power is, `at` of
// the way through that; `set` and `at` in [0, 1).
uint emPointAt(int k, int count, float at, float set) {
    const uint share = uint((float(k) + at) / float(count) * float(kEmSetPoints));
    return min(uint(set * float(kEmPointSets)), uint(kEmPointSets - 1)) * uint(kEmSetPoints) + min(share, uint(kEmSetPoints - 1));
}
// How far into its place among the kEmPointSets * kEmSetPoints of the frame each point is.
float emPointTurn() { return float((pc.frame * 3518319155u) >> 8u) / 16777216.0; }
// The points of set `set` on a stretch of the list's power (from, how much): the first and how
// many. Point k of a set is (k + its place) / kEmSetPoints of the way through the list.
uvec2 emPointsOn(float set, vec2 stretch) {
    const uint  s     = min(uint(set * float(kEmPointSets)), uint(kEmPointSets - 1));
    const float share = float(kEmSetPoints) / pc.emissiveTotalPower;
    const float place = (float(s) + emPointTurn()) / float(kEmPointSets);
    const int   lo    = clamp(int(ceil(stretch.x * share - place)), 0, kEmSetPoints - 1);
    const int   hi    = clamp(int(ceil((stretch.x + stretch.y) * share - place)), lo + 1, kEmSetPoints);
    return uvec2(s * uint(kEmSetPoints) + uint(lo), uint(hi - lo));
}
// The words of a point at `at` on a triangle of normal n (of any length), sides and radiance
// le. The place is counted in 23 bits an axis, the normal's in 12 on the octahedron.
uvec4 emPointPack(vec3 at, vec3 n, uint sides, vec3 le) {
    const uvec3 p = uvec3(clamp((at - gEmPoints.corner) / gEmPoints.unit, 0.0, float(kEmPointSteps)) + 0.5);
    vec2 o = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-30);
    if (n.z < 0.0) o = (1.0 - abs(o.yx)) * vec2(o.x >= 0.0 ? 1.0 : -1.0, o.y >= 0.0 ? 1.0 : -1.0);
    const uvec2 q    = uvec2((0.5 * o + 0.5) * 4094.0 + 0.5);
    const vec3  part = vec3(0.2126, 0.7152, 0.0722) * le;
    return uvec4(p.x | (p.z << 23u), p.y | ((p.z >> 9u) << 23u), q.x | (q.y << 12u) | (sides << 24u) | ((p.z >> 18u) << 26u),
                 packUnorm2x16(part.rb / max(part.r + part.g + part.b, 1e-30)));
}
EmPoint emPointRead(uint i) {
    const uvec4 w = EM_POINT(i);
    EmPoint p;
    p.at = gEmPoints.corner + gEmPoints.unit * vec3(w.x & 0x7FFFFFu, w.y & 0x7FFFFFu,
                                                    (w.x >> 23u) | ((w.y >> 23u) << 9u) | ((w.z >> 26u) << 18u));
    p.n    = vec3(vec2(w.z & 0xFFFu, (w.z >> 12u) & 0xFFFu) / 2047.0 - 1.0, 1.0);
    p.n.z -= abs(p.n.x) + abs(p.n.y);
    const float under = max(-p.n.z, 0.0);
    p.n.xy -= under * vec2(p.n.x >= 0.0 ? 1.0 : -1.0, p.n.y >= 0.0 ? 1.0 : -1.0);
    p.n     = normalize(p.n);
    p.sides = (w.z >> 24u) & 3u;
    const vec2 redBlue = unpackUnorm2x16(w.w);// their shares of the luminance
    p.hue = vec3(redBlue.x, 1.0 - redBlue.x - redBlue.y, redBlue.y) / vec3(0.2126, 0.7152, 0.0722);
    return p;
}
#endif
// The lights' weights at the point (emPickBuild).
float gEmPickW[kEmissiveGateMaxLights];
bool emPlanSample(in EmPlan pl, int s, vec3 P, bool far, vec3 shift, out EmSample es) {
    uint lo, hi;
    float xi, pickDen;// CDF search range, stratum position, pick-pdf normaliser
    es.w = 1.0;
    es.light = kEmNoLight;
    if (pl.weighed > 0.0) {
        const float at = (float(s) + shift.x) / float(pl.count) * pl.weighed;
        uint l = 0u;
        float upTo = gEmPickW[0];
        while (upTo <= at && l + 1u < pl.L) upTo += gEmPickW[++l];
        const float w = gEmPickW[l];
        if (w <= 0.0) return false;
        const EmTri r   = emissiveTris[pc.emissiveCount + 1u + l];
        const vec3  toC = r.v0.xyz - P;
        const float d2  = max(dot(toC, toC), 1e-20);
        const float chance = w / pl.weighed;
        es.w = 1.0 / float(pl.count);
        if (int(r.v2.y) >= kEmProxyMinTris && r.v0.w * r.v0.w <= kEmProxyMaxRatio * kEmProxyMaxRatio * d2) {
            es.dist = sqrt(d2); es.lp = r.v0.xyz; es.L = toC / es.dist; es.backoff = r.v0.w; es.Le = r.emission.rgb;
            const float nLen    = length(r.v1.xyz);
            const float flatCos = nLen > 1e-12 ? dot(r.v1.xyz / nLen, -es.L) : 0.0;
            const float aProj   = nLen * emShownFlat(r, flatCos) + 0.25 * max(r.v2.z - nLen, 0.0);
            es.gw = min(aProj / d2, kEmMaxSampleSolidAngle) / chance;
            return aProj > 0.0;
        }
        lo = uint(r.v2.x + 0.5); hi = lo + max(uint(abs(r.v2.y) + 0.5), 1u) - 1u;
        xi = r.v1.w + clamp((at - (upTo - w)) / w, 0.0, 1.0) * r.v2.w;
        pickDen = r.v2.w / chance;
    } else if (!pl.cover) {
        lo = 0u; hi = pc.emissiveCount - 1u;
        xi = (float(s) + shift.x) / float(pl.count) * pc.emissiveTotalPower;
        pickDen = pc.emissiveTotalPower;
        es.w = 1.0 / float(pl.count);
    } else {
        uint l = 0u; int base = 0;// which light owns stratum s
        for (; l < pl.L; ++l) {
            if (s < base + int(pl.n[l])) break;
            base += int(pl.n[l]);
        }
        if (l >= pl.L) return false;
        es.light = l;
        const EmTri r = emissiveTris[pc.emissiveCount + 1u + l];
        if ((pl.proxyBits & (1u << l)) != 0u) {
            // POINT PROXY: the whole light from its centre, projected area by shape.
            const vec3  toC = r.v0.xyz - P;
            const float d2  = dot(toC, toC);
            const float d   = sqrt(max(d2, 1e-20));
            if (d <= 1e-4) return false;
            es.lp = r.v0.xyz; es.L = toC / d; es.dist = d; es.backoff = r.v0.w; es.Le = r.emission.rgb;
            const float nLen    = length(r.v1.xyz);// |Σ area·n̂| = the one-sided (flat) part
            const float flatCos = nLen > 1e-12 ? dot(r.v1.xyz / nLen, -es.L) : 0.0;
            const float aProj   = nLen * emShownFlat(r, flatCos) + 0.25 * max(r.v2.z - nLen, 0.0);// + the closed part (A/4)
            if (aProj <= 0.0) return false;
            es.gw = min(aProj / d2, kEmMaxSampleSolidAngle); es.w = 1.0;
            return true;
        }
        const uint triBegin = uint(r.v2.x + 0.5), triCount = uint(abs(r.v2.y) + 0.5);
        if (triCount == 0u || r.v2.w <= 0.0) return false;
        lo = triBegin; hi = triBegin + triCount - 1u;
        xi = r.v1.w + (float(s - base) + shift.x) / float(pl.n[l]) * r.v2.w;
        pickDen = r.v2.w;
        es.w = 1.0 / float(pl.n[l]);
    }
    // Coherent stratified power-CDF pick within [lo, hi] (binary search on the running CDF).
    const uint cdfFirst = EM_CDF_FIRST;
    const int iters = findMSB(max(hi - lo, 1u)) + 1;
    for (int it = 0; it < iters; ++it) {
        if (lo >= hi) break;
        const uint mid = (lo + hi) >> 1u;
        if (EM_CDF(cdfFirst, mid) < xi) lo = mid + 1u; else hi = mid;
    }
    const EmTri t = emissiveTris[lo];
    // R2 barycentrics, turned by `shift` (kEmCoherent: the SAME lighting point at every pixel).
    const float su1 = sqrt(fract(shift.y + float(s) * 0.7548776662));
    const float r2  =      fract(shift.z + float(s) * 0.5698402909);
    es.lp = (1.0 - su1) * t.v0.xyz + (su1 * (1.0 - r2)) * t.v1.xyz + (su1 * r2) * t.v2.xyz;
    const vec3  toL   = es.lp - P;
    const float dist2 = dot(toL, toL);
    es.dist = sqrt(max(dist2, 1e-20));
    if (es.dist <= 1e-4) return false;
    es.L = toL / es.dist; es.backoff = 0.0; es.Le = t.emission.rgb;
    const vec3  lnRaw = cross(t.v1.xyz - t.v0.xyz, t.v2.xyz - t.v0.xyz);
    const float lnLen = length(lnRaw);
    if (lnLen < 1e-20 || t.v0.w <= 1e-20 || t.v2.w <= 0.0) return false;
    // Only the sides that shine: a shadow ray to a lamp's far side would pass through
    // the near one → a fake self-occlusion "fence" across lit surfaces. Also rejects
    // grazing → firefly source.
    const float cosLight = emShownCos(t, dot(-es.L, lnRaw / lnLen), far);
    if (cosLight <= 0.05) return false;
    const float pickPdf = t.v2.w / pickDen;
    if (pickPdf <= 1e-20) return false;
    // 1 / p_omega = (A·cosLight / d²) / pickPdf: this sample's solid angle over the pick.
    es.gw = min(t.v0.w * cosLight / dist2, kEmMaxSampleSolidAngle) / pickPdf;
    return true;
}

// Sample s of a coverage plan whose light is a ball (emIsBall) that is not taken as one
// point: a direction even over the disc it is seen as, turned by `shift`. False of any other
// light, whose samples are emPlanSample's. Of a ball's area samples half lie on its far side
// and the others crowd toward its rim, and close to one of many faces a sample stands for
// hundreds of times what the ball gives.
bool emBallSample(in EmPlan pl, int s, vec3 P, vec3 shift, out EmSample es) {
    if (!pl.cover) return false;
    uint l = 0u; int base = 0;
    for (; l + 1u < pl.L && s >= base + int(pl.n[l]); ++l) base += int(pl.n[l]);
    const EmTri lamp = emissiveTris[pc.emissiveCount + 1u + l];
    const vec3  toC  = lamp.v0.xyz - P;
    const float d2   = dot(toC, toC);
    const float s2   = lamp.v2.z / (12.5663706 * max(d2, 1e-20));// the sine of the half angle it is seen under, squared
    if (!emIsBall(lamp) || (pl.proxyBits & (1u << l)) != 0u || s2 > 0.999) return false;
    const float n    = float(pl.n[l]), k = float(s - base);
    const float cap  = s2 / (1.0 + sqrt(1.0 - s2));// 1 - the half angle's cosine
    const vec3  axis = toC * inversesqrt(d2);
    const vec3  t    = normalize(abs(axis.y) < 0.9 ? vec3(-axis.z, 0.0, axis.x) : vec3(0.0, axis.z, -axis.y));
    const float x    = cap * (k + fract(shift.x)) / n;
    const float a    = 6.2831853 * fract(shift.y + k * 0.6180339887);
    es.L  = (1.0 - x) * axis + sqrt(x * (2.0 - x)) * (cos(a) * t + sin(a) * cross(axis, t));
    // The shadow ray ends where it enters a ball just around the lamp's corners, and at once from inside that.
    const float along = dot(toC, es.L);
    es.dist = max(along - sqrt(max(along * along - d2 + kEmBallRim * lamp.v0.w * lamp.v0.w, 0.0)), 1e-3);
    es.lp = P + es.dist * es.L;
    es.backoff = 0.0;
    es.Le = lamp.emission.rgb; es.gw = 6.2831853 * cap; es.w = 1.0 / n; es.light = l;
    return true;
}

// THE PICK FOR A POINT THAT IS SHADED AS IT IS SEEN (emissiveNEE, emissiveSpecNEE: a
// hit in a mirror or behind glass, a rough highlight), whose pattern is the same for
// every pixel. The plan above alone has two faults there; callers that draw a fresh
// pattern per ray (emissiveIrradiance) average the second out and take the weights
// alone (emPlanBuildHit).
//
// More lights than the coverage mode takes: the global pick shares its strata out by
// power alone. With 4 of them in a hall of 40 equal lamps one lamp stands for ten
// wherever the point is: the wall near that lamp was up to six times too bright, a
// white patch behind a clear fence panel, and the rest too dark. So every light of the
// table is weighed at the point by the light it gives there unshadowed (Le * the area
// it shows / d^2, times the lobe: a cosine, or GGX for a highlight), and the strata
// share the running sum of the weights evenly. A stratum carries the unshadowed light
// of all the lights in it and sends one shadow ray, to one of them. The strata then add
// up to a smooth sum where nothing is in the way; carrying the one light alone drew a
// line along every place where the pick changes. Past kEmissiveGateMaxLights there is
// no table, and the strata are those of the whole list, taken from the light points
// where it has them.
//
// A light near the point, and few strata on a light of few faces: one stratum of a box
// lamp is one point on one face, of any point the same, often the face turned away. So
// such a light is evaluated at up to kEmPickPoints points, each by its own geometry,
// and the shadow rays go to some of them. The points cost no rays.
#define kEmPickPoints 8
struct EmPick {
    int   count;  // samples to take; 0 where no light reaches
    vec3  N, V;
    float a2;     // alpha^2 of the lobe, 0 for the diffuse cosine
    float f0;     // the luminance of its F0
    uint  L;      // lights weighed, 0: the plan's strata, or the list's
    float sum;    // of their weights
    uint  at;     // the walk over them: the light it is on, and the sum up to it
    float upTo;
    int   points; // > 0: light points, shared out among the samples (emPointsOpen)
};
// The pick being taken: the coverage mode's plan while gEmPickPlan.cover. Out of the
// struct, as the weights are, which is passed by value: the arrays' copies cost 1.3 ms
// of a 1600x900 frame seen through one pane under 40 lamps.
EmPlan gEmPickPlan;
// The points emPickEval took last: xyz where, w the running sum of what they give. In
// the walk, of which light, and what all of it gives.
vec4   gEmPickAt[kEmPickPoints];
uint   gEmPickAtLight;
vec3   gEmPickAtE;

// What the callers' BRDF gives per radiance and solid angle from L, to a factor that is
// the same for every light.
float emPickLobe(in EmPick pk, vec3 L, float cosN, float a2) {
    if (a2 <= 0.0) return cosN;
    const vec3  H = normalize(pk.V + L);
    const float c = max(dot(pk.N, H), 0.0);
    const float d = c * c * (a2 - 1.0) + 1.0;
    const float f = 1.0 - clamp(dot(pk.V, H), 0.0, 1.0);
    return a2 / max(d * d, 1e-12) * cosN / (cosN + sqrt(pk.a2 + (1.0 - pk.a2) * cosN * cosN)) * (pk.f0 + (1.0 - pk.f0) * f * f * f * f * f);
}

// The area that a light shows toward a point, from its second record; `dir` the way from the point to it.
float emShownArea(in EmTri r, vec3 dir) {
    const vec3 m = r.v2.xyz, o = r.emission.xyz;
    const vec3 shown = vec3(dot(vec3(m.x, o.x, o.y), dir), dot(vec3(o.x, m.y, o.z), dir), dot(vec3(o.y, o.z, m.z), dir));
    return max(length(shown) - dot(r.v1.xyz, dir), 0.0);
}

// The luminance light l gives, from its second record. Its size (spread, the sine of
// the half angle it is seen under) rounds off the horizon and widens the lobe.
float emPickWeight(in EmPick pk, vec3 P, uint l) {
    const EmTri r = emissiveTris[pc.emissiveCount + 1u + pk.L + l];
    const vec3  toC    = r.v0.xyz - P;
    const float d2     = max(dot(toC, toC), 1e-12);
    const float invD   = inversesqrt(d2);
    const vec3  dir    = toC * invD;
    const float spread = clamp(r.v0.w * invD, 1e-4, 1.0);
    float cosN = dot(pk.N, dir);
    if (cosN <= -spread) return 0.0;
    if (cosN < spread) cosN = (cosN + spread) * (cosN + spread) / (4.0 * spread);
    const float aProj = emShownArea(r, dir);
    const float a     = min(sqrt(pk.a2) + 0.5 * spread, 1.0);
    return r.v2.w * min(aProj / max(d2, r.v0.w * r.v0.w), kEmMaxSampleSolidAngle)
         * emPickLobe(pk, dir, cosN, pk.a2 > 0.0 ? a * a : 0.0);
}

// Whether P is in the highlight of a light in the ball c or near it: some of the light
// lies within kEmNearLobe times the lobe's width, where the lobe still has a hundredth of its
// peak.
#define kEmNearLobe 3.0
bool emNearLobeOf(in EmPick pk, vec3 P, vec4 c) {
    const vec3  toC = c.xyz - P;
    const float d   = max(length(toC), 1e-6);
    const vec3  h   = pk.V + toC / d;// twice the half angle's cosine long
    const float len = max(length(h), 1e-3), cosH = max(dot(pk.N, h) / len, 1e-3);
    const float w   = kEmNearLobe * sqrt(pk.a2) + min(c.w / d, 1.0) / len;
    return 1.0 - cosH * cosH <= w * w * cosH * cosH;
}
// The same of one of the first L lights.
bool emNearLobe(in EmPick pk, vec3 P, uint L) {
    for (uint l = 0u; l < L; ++l) {
        if (emNearLobeOf(pk, P, emissiveTris[pc.emissiveCount + 1u + l].v0)) return true;
    }
    return false;
}
#ifdef SHADE_FAST
#include "lobe_bend.glsl"
// THE FAST MODE HAS A LIST LONGER THAN THE TABLE IN GROUPS of groups (EmitterGroups.hpp), with records like a lamp's: a group far off
// is one lamp. It is looked into where it is seen wide, or gives so much that what it is off by would show. In a hall of 66 lamps a
// point looks at 48 of them and their groups, in a town of 900 at 135, and what it gets is a percent off, four at the worst.
#define kEmGroupWide 0.35 // its radius by how far off it is; and
#define kEmGroupFine 0.005// this part of all the light, divided by the square of that
#define kEmInGroups (-1)  // EmPick::points: the pick goes over them,
const int kEmGroupRays = 4;// and light by all of them (a highlight has one) sends so many shadow rays
// Where their first records start, and how many there are (0: none). The second ones lie so many behind.
uvec2 emGroups() { return uvec2(emissiveTris[pc.emissiveCount].v2.xy + 0.5); }
bool  emIsGroup(in EmTri r) { return r.v2.y == 0.0; }// (a lamp has a triangle)
// How far a group or a lamp reaches the way n. (A group has a box: a street of lamps is flat.)
float emReach(in EmTri r, vec3 n) { return emIsGroup(r) ? min(dot(abs(n), r.v1.xyz), r.v0.w) : r.v0.w; }
// What record `at` as one lamp gives for the pick's lobe (emPickWeight), and its radius by how far off it is.
float emGroupWeight(in EmPick pk, vec3 P, in EmTri r, uint at, uint count, out float ratio) {
    const vec3  toC  = r.v0.xyz - P;
    const float d2   = max(dot(toC, toC), 1e-12), invD = inversesqrt(d2);
    const vec3  dir  = toC * invD;
    const float over = clamp(emReach(r, pk.N) * invD, 1e-4, 1.0);
    ratio = r.v0.w * invD;
    float cosN = dot(pk.N, dir);
    if (cosN <= -over) return 0.0;
    if (cosN < over) cosN = (cosN + over) * (cosN + over) / (4.0 * over);
    const EmTri q = emissiveTris[at + count];
    const float a = min(sqrt(pk.a2) + 0.5 * min(ratio, 1.0), 1.0);
    return q.v2.w * min(emShownArea(q, dir) / max(d2, r.v0.w * r.v0.w), kEmMaxSampleSolidAngle)
         * emPickLobe(pk, dir, cosN, pk.a2 > 0.0 ? a * a : 0.0);
}
// A lamp of group `one`, drawn by what they give; `turn` of [0, 1) says which.
uint emLampOfGroup(in EmPick pk, vec3 P, uvec2 groups, uint one, inout float turn) {
    for (;;) {
        const EmTri r = emissiveTris[groups.x + one];
        if (!emIsGroup(r)) return one;
        const uint end = uint(r.v2.x + 0.5);
        float sum = 0.0;
        for (uint i = ++one; i < end;) {// what is right in it
            const EmTri a = emissiveTris[groups.x + i];
            float ratio;
            const float w = emGroupWeight(pk, P, a, groups.x + i, groups.y, ratio);
            sum += w;
            const float chance = w / max(sum, 1e-30);
            if (turn < chance) { one = i; turn /= chance; }
            else turn = (turn - chance) / max(1.0 - chance, 1e-6);
            i = emIsGroup(a) ? uint(a.v2.x + 0.5) : i + 1u;
        }
    }
}
#endif

// Set while what is lit was found along a ray drawn at random under Ray Reconstruction: a
// rough surface's reflection. The next pixel's ray lands elsewhere and draws again.
bool gEmDrawnHit = false;
// The samples of a pick whose light does not depend on their number: they place the shadow
// rays only. Half the strata do, and one of them at a drawn hit.
int emPickRays(int EM) { return gEmDrawnHit ? 1 : max(EM / 2, min(EM, 4)); }

// a2 0: the diffuse cosine. No sample where no light reaches: the range gate
// (emGateBound) is in here, its bound taken times `reach`. It comes before the weights:
// by daylight nearly every point is out of every lamp's range, and weighing a street's 18
// lamps at each of them first took 0.4 to 0.8 ms of a 1080p frame (RTX 5080).
EmPick emPickBuild(vec3 P, vec3 N, vec3 V, float a2, float f0, int EM, float reach) {
    float pointRatio = kEmProxyMaxRatio;
    EmPick pk;
    pk.count = 0; pk.N = N; pk.V = V; pk.a2 = a2; pk.f0 = f0;
    pk.L = 0u; pk.sum = 0.0; pk.at = 0u; pk.upTo = 0.0; pk.points = 0;
    gEmPickPlan.count = 0; gEmPickPlan.cover = false; gEmPickPlan.L = 0u; gEmPickPlan.proxyBits = 0u;
    gEmPickPlan.weighed = 0.0;
    if (emGateBound(P) * reach < 1.0) return pk;
    const uint L = emLightCount();
#ifdef SHADE_FAST
    if (L > uint(kEmissiveGateMaxLights) && emGroups().y > 0u) {
        pk.points = kEmInGroups;
        pk.count  = a2 > 0.0 ? 1 : kEmGroupRays;
        pk.sum    = reach;
        return pk;
    }
#endif
#ifdef EM_POINT
    if (emPointsOpen()) {
        pk.points = EM * kEmPickPoints;
        pk.count  = emPickRays(EM);
        if (L > uint(kEmissiveCoverMaxLights)) return pk;
        // Few lamps, all lit from here: half the points do, and a quarter where a ray hits.
        // Lamps ten times as bright as a shop's window lost a tenth of their highlight to the
        // firefly clamp with half a highlight's points, a fifth with a quarter.
        pk.points /= a2 > 0.0 ? 2 : 4;
        EM = pk.count;
        if (a2 > 0.0) {
            pointRatio = min(pointRatio, kEmPointLobe * sqrt(a2));
            if (!emNearLobe(pk, P, L)) {
                pk.points /= EM;
                EM = 1;
            }
        }
    }
#endif
    if (L <= uint(kEmissiveCoverMaxLights) || L > uint(kEmissiveGateMaxLights)) {
        gEmPickPlan = emPlanBuild(P, EM, pointRatio);
        pk.count = gEmPickPlan.count;
        return pk;
    }
    pk.L = L;
    for (uint l = 0u; l < L; ++l) {
        gEmPickW[l] = emPickWeight(pk, P, l);
        pk.sum += gEmPickW[l];
    }
    pk.upTo  = gEmPickW[0];
    pk.count = pk.sum > 0.0 ? emPickRays(EM) : 0;
    gEmPickAtLight = kEmNoLight;
    return pk;
}

// The plan of a GI or probe ray's hit, for emPlanSample with a random shift. More lights
// than the coverage mode takes are drawn by what each gives at the point (emPickWeight).
// By power alone, two samples of a hall's 40 lamps found the one that lights the ceiling
// over it once in twenty, at a weight the firefly clamp took most of: the light that
// ceiling sends down was a third of the path trace's.
EmPlan emPlanBuildHit(vec3 P, vec3 N, int EM) {
    const uint L = emLightCount();
    if (L <= uint(kEmissiveCoverMaxLights) || L > uint(kEmissiveGateMaxLights)) {
        EmPlan pl = emPlanBuild(P, EM, kEmProxyMaxRatio);
        if (emGateBound(P) < 1.0) pl.count = 0;
        return pl;
    }
    const EmPick pk = emPickBuild(P, N, N, 0.0, 0.0, EM, 1.0);
    EmPlan pl;
    // One sample: whichever light it is, it stands for about the same light.
    pl.count = min(pk.count, 1); pl.cover = false; pl.L = L; pl.proxyBits = 0u; pl.weighed = pk.sum;
    for (int i = 0; i < kEmissiveCoverMaxLights; ++i) pl.n[i] = 0u;
    return pl;
}

// The share [from, from + share) of the power of the triangles lo0..hi0 (of `power`,
// their CDF from `cdf0`), at `points` points spread evenly over it (gEmPickAt). Returns
// what all of the triangles would give if they were like this share.
//
// shift.y turns the points' places in the list. What a place has left over on its triangle,
// as even as the place itself, is the point's position there; shift.z is the other way
// across. With shift.y for the place and the position, each triangle was seen at some
// positions often and at others never, and a shop window's highlight on a wet road
// (roughness 0.3) had stripes from 0.64 to 1.4 times the path trace's. The fixed pattern
// (kEmCoherent) has nothing to average and takes R2 for both ways across.
vec3 emPickEval(in EmPick pk, vec3 P, uint lo0, uint hi0, float cdf0, float power, float from, float share,
                int points, float salt, vec3 shift) {
    const uint  cdfFirst = EM_CDF_FIRST;
    const int   iters    = findMSB(max(hi0 - lo0, 1u)) + 1;
    const float turn     = fract(shift.y + salt * 0.6180339887);
    const bool  drawn    = shift != kEmCoherent;
    vec3  E     = vec3(0.0);
    float total = 0.0;
    for (int i = 0; i < points; ++i) {
        const float x  = (from + (float(i) + turn) / float(points) * share) * power;
        const float at = cdf0 + x;
        uint lo = lo0, hi = hi0;
        for (int it = 0; it < iters; ++it) {
            if (lo >= hi) break;
            const uint mid = (lo + hi) >> 1u;
            if (EM_CDF(cdfFirst, mid) < at) lo = mid + 1u; else hi = mid;
        }
        const EmTri t = emissiveTris[lo];
        const float q   = salt * float(points) + float(i);
        // Counted from cdf0, and wrapped: behind far stronger lamps `at` has no digits left
        // for the parts of a weak one.
        const float left = fract((x - (t.v1.w - cdf0)) / max(t.v2.w, 1e-20));
        const float su1  = sqrt(drawn ? left : fract(shift.y + q * 0.7548776662));
        const float r2   = fract(shift.z + q * 0.5698402909);
        const vec3  lp  = (1.0 - su1) * t.v0.xyz + (su1 * (1.0 - r2)) * t.v1.xyz + (su1 * r2) * t.v2.xyz;
        const vec3  toL   = lp - P;
        const float dist2 = max(dot(toL, toL), 1e-8);
        const vec3  L     = toL * inversesqrt(dist2);
        const vec3  lnRaw = cross(t.v1.xyz - t.v0.xyz, t.v2.xyz - t.v0.xyz);
        const float cosN  = dot(pk.N, L);
        const float cosLight = emShownCos(t, dot(-L, lnRaw) / max(length(lnRaw), 1e-20), false);
        if (cosN > 0.01 && cosLight > 0.0 && t.v2.w > 0.0) {
            float a2 = pk.a2;
#ifdef SHADE_FAST
            // In a highlight a point is the piece of the lamp it stands for, and widens the lobe by its size (emPickWeight): beside a
            // large lamp each point drew a line of its own.
            if (a2 > 0.0) {
                const float piece = t.v0.w * cosLight / dist2 * power / t.v2.w * share / float(points);
                a2  = min(sqrt(a2) + 0.5 * min(sqrt(piece / 3.14159265), 1.0), 1.0);
                a2 *= a2;
            }
#endif
            const vec3 e = t.emission.rgb * (emPickLobe(pk, L, cosN, a2)
                         * min(t.v0.w * cosLight / dist2, kEmMaxSampleSolidAngle) * power / t.v2.w);
            E     += e / float(points);
            total += dot(e, vec3(0.2126, 0.7152, 0.0722));
        }
        gEmPickAt[i] = vec4(lp, total);
    }
    return E;
}

// The one of emPickEval's points that owns position xi of [0, 1) in what they give.
vec3 emPickAim(int points, float xi) {
    const float at = xi * gEmPickAt[points - 1].w;
    int i = 0;
    while (i < points - 1 && gEmPickAt[i].w <= at) ++i;
    return gEmPickAt[i].xyz;
}

#ifdef SHADE_FAST
// The integral of the directions along the edge of a polygon from a to b, unit vectors: half their angle times the normal of
// their plane (angle over sine by Hill and Heitz 2016).
vec3 emEdge(vec3 a, vec3 b) {
    const float x = dot(a, b), y = abs(x);
    const float v = (0.8543985 + (0.4965155 + 0.0145206 * y) * y) / (3.4175940 + (4.1616724 + y) * y);
    return cross(a, b) * (3.14159265 * (x > 0.0 ? v : 0.5 * inversesqrt(max(1.0 - x * x, 1e-7)) - v));
}
// The same of the part of an edge that is over the horizon (ha, hb: its ends' heights). `into`, `out_`: where it crosses it.
vec3 emCut(vec3 a, vec3 b, float ha, float hb, inout vec3 into, inout vec3 out_) {
    if (ha <= 0.0 && hb <= 0.0) return vec3(0.0);
    if (ha <= 0.0) into = a = mix(a, b, ha / (ha - hb));
    else if (hb <= 0.0) out_ = b = mix(a, b, ha / (ha - hb));
    return emEdge(normalize(a), normalize(b));
}

// The few parts of lamp l (buildAndUploadEmissiveTris): the first record and how many. `at`: where their list starts.
uvec2 emParts(uint at, uint l) {
    const EmTri r = emissiveTris[at + (l >> 3u)];
    const vec4  p = (l & 4u) == 0u ? ((l & 2u) == 0u ? r.v0 : r.v1) : ((l & 2u) == 0u ? r.v2 : r.emission);
    return uvec2(((l & 1u) == 0u ? p.xy : p.zw) + 0.5);
}

// The triangles that a lamp is summed over as a whole where it is not one point: its own, or the few large parts of one under a picture.
// None (.y 0) if there are too many. Record i, whose second one lies `other` behind it, of lamp l, or in a group.
const uint kEmWhole = 32u;
uvec2 emWhole(in EmTri r, uint i, uint l, uint other, bool grouped) {
    uvec2 whole = uvec2(vec2(r.v2.x, max(abs(r.v2.y), 1.0)) + 0.5);
    if (whole.y > kEmWhole) {
        const uint pictures = uint(emissiveTris[pc.emissiveCount].v0.w + 0.5);// 0: no lamp is under one
        whole = grouped ? uvec2(vec2(emissiveTris[i + other].v1.w, emissiveTris[i + other].emission.w) + 0.5)
              : pictures != 0u ? emParts((pictures >> 4u) + ((pc.emissiveCount + 1u) >> 1u), l) : uvec2(0u);
    }
    return whole.y <= kEmWhole ? whole : uvec2(0u);
}

// THE LAMPS NEAR A POINT ARE NOTED WHILE ALL ARE GONE THROUGH, and summed as a whole afterwards, a triangle at a time of whichever lamp.
// The way through the groups is another for every point, and a graphics card takes 32 of them in step: with the sums on the way all 32
// waited for the lamps of each (7 ms of a 1920 x 1200 frame in a hall of 65 lamps).
const uint kEmNotes = 8u;// (then these are summed first, and it goes on)
const uint kEmNoteTriangle = 1u << 25u;
uint  gEmNote[kEmNotes];    // a lamp's first triangle and, from bit 25 on, how many it has; or its record, with 0 there: too many (emWhole)
float gEmNotePart[kEmNotes];// how much of it counts
uint  gEmNoted;
void emNote(uvec2 whole, uint record, float part) {
    gEmNote[gEmNoted]       = whole.y > 0u ? whole.x + whole.y * kEmNoteTriangle : record;
    gEmNotePart[gEmNoted++] = part;
}
// The next of their triangles: `next` of `end`, or the first of the lamp of note k. False: there are none left.
bool emNextTriangle(inout uint k, inout uint next, inout uint end, inout float part) {
    while (next == end) {
        if (k == gEmNoted) return false;
        next = gEmNote[k] % kEmNoteTriangle;
        end  = next + gEmNote[k] / kEmNoteTriangle;
        part = gEmNotePart[k++];
    }
    return true;
}

// WHAT A LAMP GIVES FOR THE PICK'S LOBE, ALL OF IT. At a few points of a strip lamp its highlight was a row of dots, or a line on every
// fold of the roof over it. The lobe is a cosine's, bent (lobe_bend.glsl): bent back, the lamp's triangles add up along their edges.
mat3  gEmBend;// from the world to the cosine's frame,
float gEmBendAll;// and what all of the lobe gives without its Fresnel term, as emPickLobe counts, by that of the cosine
void emPickBend(in EmPick pk) {
    const float cosV = dot(pk.N, pk.V), c = clamp(cosV, 0.02, 1.0);
    const vec3  side = pk.V - cosV * pk.N;
    const vec3  x    = dot(side, side) > 1e-8 ? normalize(side) : normalize(abs(pk.N.y) < 0.9 ? vec3(-pk.N.z, 0.0, pk.N.x) : vec3(0.0, pk.N.z, -pk.N.y));
    gEmBend    = transpose(mat3(x, cross(pk.N, x), pk.N));
    gEmBendAll = 1.0;
    if (pk.a2 <= 0.0) return;
    gEmBend    = lobeBend(sqrt(sqrt(pk.a2)), c, gEmBendAll) * gEmBend;
    gEmBendAll *= c + sqrt(pk.a2 + (1.0 - pk.a2) * c * c);
}
// What triangle t gives, and the place that the middle of it comes from.
vec3 emPickTriangle(in EmPick pk, in EmTri t, vec3 P, out vec3 at) {
    at = P;
    const vec3 A = t.v0.xyz - P, B = t.v1.xyz - P, C = t.v2.xyz - P;
    if (emShownCos(t, -dot(cross(B - A, C - A), A), false) <= 0.0) return vec3(0.0);
    const vec3 a = gEmBend * A, b = gEmBend * B, c = gEmBend * C;
    if (max(a.z, max(b.z, c.z)) <= 0.0) return vec3(0.0);
    vec3 way;
    if (min(a.z, min(b.z, c.z)) >= 0.0) {
        const vec3 u = normalize(a), v = normalize(b), w = normalize(c);
        way = emEdge(u, v) + emEdge(v, w) + emEdge(w, u);
    } else {
        vec3 into = a, out_ = a;
        way  = emCut(a, b, a.z, b.z, into, out_) + emCut(b, c, b.z, c.z, into, out_) + emCut(c, a, c.z, a.z, into, out_);
        way += emEdge(normalize(out_), normalize(into));
    }
    // (By which way round it goes, not by where its middle is: that may lie under the horizon and what is over it the other way.)
    const vec3 bc = cross(b, c);
    if (dot(a, bc) < 0.0) way = -way;
    if (!(way.z > 0.0)) return vec3(0.0);
    // Bent or not, a place of the triangle is the same share of its corners.
    const vec3 share = max(vec3(dot(way, bc), dot(way, cross(c, a)), dot(way, cross(a, b))) * sign(dot(a, bc)), vec3(0.0));
    const vec3 to    = (share.x * A + share.y * B + share.z * C) / max(share.x + share.y + share.z, 1e-30);
    at = P + to;
    float all = way.z * gEmBendAll;
    if (pk.a2 > 0.0) {
        // Where the light comes from, not its mean over the lobe: seen low, a rough floor's highlight was 0.4 times as bright by that.
        const float f = 1.0 - clamp(dot(pk.V, normalize(pk.V + to / max(length(to), 1e-20))), 0.0, 1.0);
        all *= pk.f0 + (1.0 - pk.f0) * f * f * f * f * f;
    }
    return t.emission.rgb * all;
}
// One more part of the light, y, and `sum` with it: which of `turn`, each of [0, 1), draw this one. A draw goes on inside the part it
// fell in, stretched to [0, 1) again.
bvec4 emDraw(float y, inout float sum, inout vec4 turn) {
    sum += y;
    const float chance = y / max(sum, 1e-30);
    const bvec4 drawn  = lessThan(turn, vec4(chance));
    turn = mix((turn - chance) / max(1.0 - chance, 1e-6), turn / max(chance, 1e-30), drawn);
    return drawn;
}
// Lamp r, whose record is i, its second one `other` behind (emWhole), and a point of it to send a shadow ray to: `at`, drawn by what they
// give (`turn`), left as it is if none of it is seen.
vec3 emPickLamp(in EmPick pk, vec3 P, in EmTri r, uint i, uint l, uint other, vec3 shift, float turn, inout vec4 at) {
    const uvec2 whole = emWhole(r, i, l, other, false);
    if (whole.y > 0u) {
        vec3  E = vec3(0.0), place;
        float sum = 0.0;
        vec4  turns = vec4(turn);
        for (uint k = whole.x; k < whole.x + whole.y; ++k) {
            const vec3  e = emPickTriangle(pk, emissiveTris[k], P, place);
            const float y = dot(e, vec3(0.2126, 0.7152, 0.0722));
            E += e;
            if (y > 0.0 && emDraw(y, sum, turns).x) at = vec4(place, 0.0);
        }
        return E;
    }
    const uint first = uint(r.v2.x + 0.5), tris = max(uint(abs(r.v2.y) + 0.5), 1u);
    const vec3 e = emPickEval(pk, P, first, first + tris - 1u, r.v1.w, r.v2.w, 0.0, 1.0, kEmPickPoints, 0.0, shift);
    if (gEmPickAt[kEmPickPoints - 1].w > 0.0) at = vec4(emPickAim(kEmPickPoints, turn), 0.0);
    return e;
}
// How far a lamp in `ball` is from being one point, `ratio` its radius by how far off it is. In a highlight its shape is told by less, a
// part of the lobe's width (kEmPointLobe), where it lies in the lobe.
float emPickNear(in EmPick pk, vec3 P, vec4 ball, float ratio) {
    float from = kEmProxyMaxRatio;
    if (pk.a2 > 0.0 && ratio > kEmPointLobe * sqrt(pk.a2) && ratio < 1.5 * from && emNearLobeOf(pk, P, ball)) from = min(from, kEmPointLobe * sqrt(pk.a2));
    return smoothstep(from, 1.5 * from, ratio);
}

// What all the lamps of the groups give for the pick's lobe (gEmPickAtE), and where the shadow rays go: each to one of them drawn by
// that, and ends w before it.
vec4  gEmGroupRay[kEmGroupRays];
float gEmLit = 0.0;// (the brightness of that)
void emPickGroups(in EmPick pk, vec3 P, vec3 shift) {
    const uvec2 groups = emGroups();
    const vec3  bright = vec3(0.2126, 0.7152, 0.0722);
    // Less than this is not seen: the range gate's exposure term. In a highlight a small part (kEmGroupFine) of what is lit there already
    // is not either, by what the lobe is multiplied with.
    const float gate  = emissiveTris[pc.emissiveCount].v0.y, cosV = max(dot(pk.N, pk.V), 0.05);
    const float least = gate > 0.0 ? 1.0 / gate : 0.0;
    const float leastOf = pk.a2 > 0.0 ? max(least, 3.14159265 * gEmLit) * (cosV + sqrt(pk.a2 + (1.0 - pk.a2) * cosV * cosV)) : least;
    vec3  E    = vec3(0.0);
    float sum  = 0.0;
    vec4  turn = (vec4(0.0, 1.0, 2.0, 3.0) + shift.x) / float(pk.count);// (1 and more draw none)
    uvec4 one  = uvec4(kEmNoLight);// the group or lamp drawn as one point
    for (int k = 0; k < kEmGroupRays; ++k) gEmGroupRay[k] = vec4(P, 0.0);
    for (uint i = 0u; i < groups.y;) {
        gEmNoted = 0u;
        for (uint next; i < groups.y && gEmNoted < kEmNotes; i = next) {
            const EmTri r     = emissiveTris[groups.x + i];
            const bool  group = emIsGroup(r);
            const vec3  toC   = r.v0.xyz - P;
            const float off   = max(length(toC) - r.v0.w, 0.0);
            next = group ? uint(r.v2.x + 0.5) : i + 1u;
            if (dot(pk.N, toC) <= -emReach(r, pk.N) || (group && r.emission.w * pk.sum < least * off * off)) continue;
            float ratio;
            float e = emGroupWeight(pk, P, r, groups.x + i, groups.y, ratio);
            if (group && (ratio > kEmGroupWide || ratio * ratio * e > kEmGroupFine * max(sum, leastOf) ||
                          (pk.a2 > 0.0 && ratio * ratio > pk.a2 && emNearLobeOf(pk, P, r.v0)))) {
                next = i + 1u;// into it
                continue;
            }
            float near = group ? 0.0 : emPickNear(pk, P, r.v0, ratio);
            if (pk.a2 > 0.0) near *= smoothstep(0.5 * kEmGroupFine, 2.0 * kEmGroupFine, e / max(sum + e, max(leastOf, 1e-30)));
            if (near > 0.0) emNote(emWhole(r, groups.x + i, 0u, groups.y, true), groups.x + i, near);
            e *= 1.0 - near;
            if (e <= 0.0) continue;
            E  += r.emission.rgb * (e / max(dot(r.emission.rgb, bright), 1e-20));
            one = mix(one, uvec4(i), emDraw(e, sum, turn));
        }
        float part;
        uint  first = 0u, end = 0u;
        for (uint n = 0u; emNextTriangle(n, first, end, part);) {
            vec3 place;
            const vec3 e = emPickTriangle(pk, emissiveTris[first++], P, place) * part;
            if (dot(e, bright) <= 0.0) continue;
            E += e;
            const bvec4 drawn = emDraw(dot(e, bright), sum, turn);
            one = mix(one, uvec4(kEmNoLight), drawn);
            for (int k = 0; k < kEmGroupRays; ++k) if (drawn[k]) gEmGroupRay[k] = vec4(place, 0.0);
        }
        for (uint n = 0u; n < gEmNoted; ++n) {
            if (gEmNote[n] >= kEmNoteTriangle) continue;
            const EmTri r  = emissiveTris[gEmNote[n]];
            const uint  lo = uint(r.v2.x + 0.5), tris = max(uint(abs(r.v2.y) + 0.5), 1u);
            const vec3  e  = emPickEval(pk, P, lo, lo + tris - 1u, r.v1.w, r.v2.w, 0.0, 1.0, kEmPickPoints, 0.0, shift) * gEmNotePart[n];
            if (dot(e, bright) <= 0.0) continue;
            E += e;
            const bvec4 drawn = emDraw(dot(e, bright), sum, turn);
            one = mix(one, uvec4(kEmNoLight), drawn);
            for (int k = 0; k < kEmGroupRays; ++k) if (drawn[k]) gEmGroupRay[k] = vec4(emPickAim(kEmPickPoints, turn[k]), 0.0);
        }
    }
    for (int k = 0; k < pk.count; ++k) {
        if (one[k] != kEmNoLight) gEmGroupRay[k] = emissiveTris[groups.x + emLampOfGroup(pk, P, groups, one[k], turn[k])].v0;
    }
    gEmPickAtE = E / float(pk.count);
}
#endif

#ifdef EM_POINT
// `points` of sample s's light points, stratum k of `strata` on a stretch of the list's power
// (from, how much): what the stretch would give at P if it were like them, and one of them,
// `aim`, drawn by what it gives, `turn` in [0, 1) says which. shift.y draws the set and shift.z
// the point in each share of it.
vec3 emPickPoints(in EmPick pk, vec3 P, int s, int k, int strata, vec2 stretch, int points, vec3 shift, float turn, out vec3 aim) {
    const uvec2 on = emPointsOn(fract(shift.y + float(s) * 0.6180339887), stretch);
    const int   n  = clamp(points, 1, int(on.y));
    vec3  E   = vec3(0.0);
    float sum = 0.0;
    aim = P;
    for (int i = 0; i < n; ++i) {
        const float   at = (float(k * n + i) + shift.z) / float(strata * n);
        const EmPoint p  = emPointRead(on.x + min(uint(at * float(on.y)), on.y - 1u));
        const vec3  toL   = p.at - P;
        const float dist2 = max(dot(toL, toL), 1e-8);
        const vec3  L     = toL * inversesqrt(dist2);
        const float cosN  = dot(pk.N, L);
        const float cosLight = emShownCos(p.sides, dot(-L, p.n), false);
        if (cosN <= 0.01 || cosLight <= 0.0) continue;
        const float e = emPickLobe(pk, L, cosN, pk.a2) * cosLight / dist2;
        E   += p.hue * e;
        sum += e;
        // The draw goes on inside the part `turn` fell in, stretched to [0, 1) again.
        const float chance = e / max(sum, 1e-30);
        if (turn < chance) { aim = p.at; turn /= chance; }
        else turn = (turn - chance) / max(1.0 - chance, 1e-6);
    }
    return E * (stretch.y / float(n));
}

// The same of a lamp that is a ball, its centre at toC from P (d2 its square): stratum k of
// `strata` is a sector of the disc the ball is seen as, with `points` spread evenly over it by the
// golden ratio. Half of a ball's light points are on its far side and the others crowd toward its
// rim: the highlight of a globe on a floor of roughness 0.2 had five times the noise a frame, and
// Ray Reconstruction left it as grain while the camera moved.
vec3 emPickBall(in EmPick pk, vec3 P, in EmTri lamp, vec3 toC, float d2, int k, int strata, int points, vec3 shift, float turn, out vec3 aim) {
    const float s2   = lamp.v2.z / (12.5663706 * d2);// the sine of the half angle it is seen under, squared
    const float cap  = s2 / (1.0 + sqrt(1.0 - s2));  // 1 - its cosine
    const vec3  axis = toC * inversesqrt(d2);
    const vec3  t    = normalize(abs(axis.y) < 0.9 ? vec3(-axis.z, 0.0, axis.x) : vec3(0.0, axis.z, -axis.y));
    const vec3  b    = cross(axis, t);
    float sum = 0.0;
    vec3  L   = axis;
    for (int i = 0; i < points; ++i) {
        const float x = cap * (float(i) + fract(shift.y + float(k) * 0.6180339887)) / float(points);
        const float a = 6.2831853 / float(strata) * (float(k) + fract(shift.z + float(i) * 0.6180339887));
        const vec3  w = (1.0 - x) * axis + sqrt(x * (2.0 - x)) * (cos(a) * t + sin(a) * b);
        const float cosN = dot(pk.N, w);
        if (cosN <= 0.01) continue;
        const float e = emPickLobe(pk, w, cosN, pk.a2);
        sum += e;
        const float chance = e / max(sum, 1e-30);
        if (turn < chance) { L = w; turn /= chance; }
        else turn = (turn - chance) / max(1.0 - chance, 1e-6);
    }
    // The shadow ray ends where it enters a ball just around the lamp's corners.
    const float along = dot(toC, L);
    aim = P + L * (along - sqrt(max(along * along - d2 + kEmBallRim * lamp.v0.w * lamp.v0.w, 0.0)));
    return lamp.emission.rgb * (sum * 6.2831853 * cap / float(points));
}
#endif

// Sample s, taken in order from 0 (the walk only goes forward). As emPlanSample, for
// emitters facing P: es.L and es.lp are the shadow ray's, es.Le what the callers' BRDF
// toward es.L has to be multiplied by for all the light the sample stands for. `shift`
// turns the pattern: y and z the points the light is taken at, x the one of them the shadow
// ray goes to. One number for a point and for the ray would shade a lamp's penumbra wrong.
// The plan's own strata keep kEmCoherent, unless the includer names another (EM_STRATA_SHIFT: fast_light.comp, whose
// frames are averaged).
#ifndef EM_STRATA_SHIFT
#define EM_STRATA_SHIFT kEmCoherent
#endif
bool emPickSample(inout EmPick pk, int s, vec3 P, vec3 shift, out EmSample es) {
    vec3 E = vec3(0.0);
    es.light = kEmNoLight;
    es.w = 1.0; es.gw = 1.0; es.backoff = 0.0; es.lp = P;
    const float turn = fract(shift.x + float(s) * 0.7548776662);
#ifdef SHADE_FAST
    if (s == 0 && (pk.L > 0u || pk.points == kEmInGroups)) emPickBend(pk);
    if (pk.points == kEmInGroups) {
        if (s == 0) emPickGroups(pk, P, shift);
        es.lp = gEmGroupRay[s].xyz; es.backoff = gEmGroupRay[s].w;
        // The middle of a lamp that is partly under the horizon may be so itself: the ray goes just over it.
        const float up = dot(pk.N, es.lp - P), low = 0.02 * length(es.lp - P);
        if (up < low) es.lp += (low - up) * pk.N;
        const vec3 toL = es.lp - P;
        es.dist = length(toL);
        if (es.dist <= 1e-4) return false;
        es.L  = toL / es.dist;
        es.Le = gEmPickAtE / max(emPickLobe(pk, es.L, dot(pk.N, es.L), pk.a2), 1e-20);
        return true;
    }
#endif
    // The sample stands for stratum k of n on a stretch of the list's power: all of the list,
    // or in the coverage mode the light the plan gives the sample to.
    const bool cover = gEmPickPlan.cover;
    vec2  stretch = vec2(0.0, pc.emissiveTotalPower);// from, how much
    int   k = s, n = pk.count, points = pk.points / pk.count;
    bool  proxy = false;
    float d2 = 0.0;// to the light's centre
    EmTri lamp;
    if (cover) {
        uint l = 0u; int base = 0;
        for (; l + 1u < gEmPickPlan.L && s >= base + int(gEmPickPlan.n[l]); ++l) base += int(gEmPickPlan.n[l]);
        lamp     = emissiveTris[pc.emissiveCount + 1u + l];
        proxy    = (gEmPickPlan.proxyBits & (1u << l)) != 0u;
        stretch  = vec2(lamp.v1.w, lamp.v2.w);
        k        = s - base;
        n        = int(gEmPickPlan.n[l]);
        d2       = dot(lamp.v0.xyz - P, lamp.v0.xyz - P);
        es.light = l;
        // Right beside a light a few of its points give most of its light, and the firefly
        // clamp cuts those: the glow on a ceiling around its lamps, seen through a pane, lost
        // up to a quarter of its light at 2 points a ray.
        if (d2 < kEmBeside * kEmBeside * lamp.v0.w * lamp.v0.w) points = max(points, kEmPickPoints);
    }
#ifdef EM_POINT
    const bool ball = cover && emIsBall(lamp) && d2 > 1.1 * kEmBallRim * lamp.v0.w * lamp.v0.w;
    if (pk.points > 0 && (!cover || (!proxy && (ball || emLightDrawn(lamp))))) {
        es.w = 1.0 / float(n);
        E = ball ? emPickBall(pk, P, lamp, lamp.v0.xyz - P, d2, k, n, points, shift, turn, es.lp)
                 : emPickPoints(pk, P, s, k, n, stretch, points, shift, turn, es.lp);
    } else
#endif
    if (pk.L > 0u) {
        const float each = pk.sum / float(pk.count);// a stratum's share of the weights
        const float lo = float(s) * each, hi = lo + each, t = lo + shift.x * each;
        bool aimed = false;
        for (;;) {
            const float w = gEmPickW[pk.at], from = pk.upTo - w;
            const float part = min(pk.upTo, hi) - max(from, lo);
            if (part > 0.0) {
                const EmTri r     = emissiveTris[pc.emissiveCount + 1u + pk.at];
                const vec3  toC   = r.v0.xyz - P;
                const float ratio = r.v0.w * inversesqrt(max(dot(toC, toC), 1e-12));
                // From its centre the weight is the light it gives; near, and where it
                // counts, it is evaluated, once for all the strata it is in.
#ifdef SHADE_FAST
                const float near  = emPickNear(pk, P, r.v0, ratio) * smoothstep(0.015625, 0.03125, w / pk.sum);
#else
                const float near  = smoothstep(kEmProxyMaxRatio, 1.5 * kEmProxyMaxRatio, ratio)
                                  * smoothstep(0.015625, 0.03125, w / pk.sum);
#endif
                vec3 e = r.emission.rgb * (w / max(dot(r.emission.rgb, vec3(0.2126, 0.7152, 0.0722)), 1e-20));
#ifdef SHADE_FAST
                // Its light once for all the strata it is in, and a point of its own for the ray of each.
                const bool here = t >= from && t < pk.upTo;
                vec4 seen = r.v0;
                if (near > 0.0 && (here || !aimed || gEmPickAtLight != pk.at)) {
                    gEmPickAtE     = emPickLamp(pk, P, r, pc.emissiveCount + 1u + pk.at, pk.at, pk.L, shift, clamp((t - from) / w, 0.0, 0.999), seen);
                    gEmPickAtLight = pk.at;
                }
                if (near > 0.0) e = mix(e, gEmPickAtE, near);
                E += e * (part / w);
                if (here || !aimed) {
                    if (dot(pk.N, seen.xyz - P) > 0.0) {
                        es.lp = seen.xyz; es.backoff = seen.w;
                        aimed = true;
                    }
                }
#else
                if (near > 0.0) {
                    if (gEmPickAtLight != pk.at) {
                        const uint first = uint(r.v2.x + 0.5), tris = max(uint(abs(r.v2.y) + 0.5), 1u);
                        gEmPickAtE = emPickEval(pk, P, first, first + tris - 1u, r.v1.w, r.v2.w, 0.0, 1.0,
                                                kEmPickPoints, 0.0, shift);
                        gEmPickAtLight = pk.at;
                    }
                    e = mix(e, gEmPickAtE, near);
                }
                E += e * (part / w);
                const bool here = t >= from && t < pk.upTo;
                if (here || !aimed) {
                    const bool points = near > 0.0 && gEmPickAt[kEmPickPoints - 1].w > 0.0;
                    const vec3 lp = points ? emPickAim(kEmPickPoints, clamp((t - from) / w, 0.0, 1.0)) : r.v0.xyz;
                    if (dot(pk.N, lp - P) > 0.0) {
                        es.lp = lp; es.backoff = points ? 0.0 : r.v0.w;
                        aimed = true;
                    }
                }
#endif
            }
            if (pk.upTo >= hi || pk.at + 1u >= pk.L) break;
            pk.upTo += gEmPickW[++pk.at];
        }
    } else if (cover && (n >= 4 || proxy)) {
        return emPlanSample(gEmPickPlan, s, P, /*far=*/false, EM_STRATA_SHIFT, es);
    } else {
        uint first = 0u, last = pc.emissiveCount - 1u;
        points = kEmPickPoints;
        if (cover) {
            first = uint(lamp.v2.x + 0.5);
            last  = first + max(uint(abs(lamp.v2.y) + 0.5), 1u) - 1u;
            if (lamp.v0.w * lamp.v0.w <= kEmProxyMaxRatio * kEmProxyMaxRatio * d2) points /= 2;
        }
        es.w  = 1.0 / float(n);
        E     = emPickEval(pk, P, first, last, stretch.x, stretch.y, float(k) * es.w, es.w, points, float(s), shift);
        es.lp = emPickAim(points, turn);
    }
    const vec3 toL = es.lp - P;
    es.dist = length(toL);
    es.L    = toL / max(es.dist, 1e-10);
    const float cosN = dot(pk.N, es.L);
    if (es.dist <= 1e-4 || cosN <= 0.01) return false;
    es.Le = E / max(emPickLobe(pk, es.L, cosN, pk.a2), 1e-20);
    return true;
}

// The reflection ray's share of light l's specular at P (see kEmRaySpacing0).
// The solid angle is the point proxy's projected area over d^2: a one-sided
// light by its facing (emShownFlat), a closed shell by A/4.
float emSpecRayShare(in EmPlan pl, uint l, vec3 P, float roughness, bool drawn) {
#ifdef THREEPP_NO_RAY_QUERY
    return 0.0;// no ray hits anything: the strata are the light's only specular
#else
    if (!pl.cover) return 0.0;
    const EmTri r = emissiveTris[pc.emissiveCount + 1u + l];
    const vec3  toC = r.v0.xyz - P;
    const float d2  = max(dot(toC, toC), 1e-8);
    const float nLen    = length(r.v1.xyz);
    const float flatCos = nLen > 1e-12 ? dot(r.v1.xyz / nLen, -toC * inversesqrt(d2)) : 0.0;
    const float aProj   = nLen * emShownFlat(r, flatCos) + 0.25 * max(r.v2.z - nLen, 0.0);
    const float omega   = min(aProj / d2, 6.2831853);
    const float a       = roughness * roughness;
    const float y       = omega / (3.14159265 * max(a * a, 1e-8));
    if (drawn) return smoothstep(kEmRayDrawn0, kEmRayDrawn1, y);
    return smoothstep(kEmRaySpacing0, kEmRaySpacing1, y / float(max(pl.n[l], 1u)))
         * smoothstep(kEmRayHit0, kEmRayHit1, y);
#endif
}

// Every light's share in 8 bits, lights 0..3 in .x and 4..7 in .y: the strata
// and the reflection hit read the same quantised number.
uvec2 emSpecRayShares(in EmPlan pl, vec3 P, float roughness, float scale, bool drawn) {
    uvec2 bits = uvec2(0u);
    if (!pl.cover) return bits;
    for (uint l = 0u; l < pl.L; ++l) {
        const uint q = uint(emSpecRayShare(pl, l, P, roughness, drawn) * scale * 255.0 + 0.5);
        bits[l >> 2u] |= q << (8u * (l & 3u));
    }
    return bits;
}

float emRayShareOf(uvec2 bits, uint l) {
    return float((bits[l >> 2u] >> (8u * (l & 3u))) & 255u) * (1.0 / 255.0);
}

// The light a TLAS instance is, or kEmNoLight (the header's slots).
uint emLightOfInstance(int instanceId) {
    const uint L = emLightCount();
    if (L == 0u || L > uint(kEmissiveCoverMaxLights)) return kEmNoLight;
    const vec4 lo = emissiveTris[pc.emissiveCount].v2;
    const vec4 hi = emissiveTris[pc.emissiveCount].emission;
    for (uint l = 0u; l < L; ++l) {
        const float e = l < 4u ? lo[l] : hi[l - 4u];
        if (e >= 0.0 && int(e + 0.5) == instanceId) return l;
    }
    return kEmNoLight;
}
