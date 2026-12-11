// The ocean's WAKE FIELD as its GLSL consumers read it (wake_field.comp writes
// it, the deferred water shade samples it). See DisplacedMesh::WakeField for
// what it is; vulkan::WakeFieldPipeline mirrors the two structs field for field.
//
// The table lives in one device buffer per ocean whose address is stable: the
// water shade reaches it through the ocean's GeometryDesc::foamAddress (1 = an
// ocean with no wake field, anything larger = this table). It is rewritten in
// the frame's own command stream (vkCmdUpdateBuffer), so a frame still in
// flight reads the origins its own images were written with.

#ifndef THREEPP_OCEAN_WAKE_GLSL
#define THREEPP_OCEAN_WAKE_GLSL

// The producers' patches (DisplacedMesh::kMaxWakePatches), then the shore's
// two (WakeFieldPipeline::kShoreLayers): its near and its far window, which
// follow the camera and hold the foam the sea makes where it meets the land,
// a rock, a pile or a quay (shore_source.comp).
#define OCEAN_WAKE_MAX_PATCHES 10

// One patch: a square window of water, world-anchored, `res` texels a side.
// 76 bytes.
struct WakePatch {
    float originX;      // world min corner, snapped to whole texels
    float originZ;
    float size;         // side (m)
    float texel;        // size / res
    float prevOriginX;  // the origin its images were last written with
    float prevOriginZ;
    float live;         // 0 = off; 1 = on, its images empty until this step; 2 = on, with last step's water
    float eddy;         // size of its large turbulent eddies (m)
    float ripple;       // its ripples: 0 = none; 1 = from still water this step; 2 = running
    float rippleDecay;  // 1/s, every wavenumber's
    float rippleOriginX;// the window its ripples are shown through (world min corner)
    float rippleOriginZ;
    float rippleSize;   // that window's side, and the period of its small sea (m)
    float rippleHeight; // 1 = the ripples' fourth channel holds their height (m), which the geometry takes;
                        // 2 = and a flux forces them (a ship's thickness): their water meets her hull at its height
    float breakSlope0;  // its waves break where their slope passes this (WakeField::rippleBreaking) ...
    float breakSlope1;  // ... fully at this; 0 = they never do
    float breakFoam;    // the film and the bubbles a fully broken crest lays in the field
    float breakAir;
    float shore;        // one of the shore's windows, 1 the near one and 2 the far one: no producer lays
                        // anything in it, and its own flow stirs no turbulence and calms no waves
                        // (shore_source.comp feeds it)
};

// What makes a mark. 72 bytes (= DisplacedMesh::WakeSource).
struct WakeSource {
    vec2  p0;           // where the producer was at the last step (world xz)
    vec2  p1;           // where it is now
    vec2  vel;          // water velocity it imparts (m/s, over the ground)
    float radius;
    float foam;
    float aeration;
    float turbulence;   // m/s
    float lane;
    float push;         // N it bears down on the water with (the ripples' forcing)
    vec2  axis;         // the push is a line that reaches this far to either side of the point
    int   owner;        // the patch whose ripples it forces (the CPU has resolved a -1)
    float taper;        // the line convolved with one of taper x its half length (0 = none)
    float draft;        // m, the push spread over 0..draft: its waves times (1 - e^(-k d)) / (k d) (0 = none)
    float flux;         // m3/s a hull's thickness puts into the water (the ripples' other forcing; < 0 a sink)
};

// 88-byte header, then the patches (the producers' and the shore's), then the
// sources of this step.
layout(buffer_reference, scalar) readonly buffer WakeTable {
    uint  patchCount;
    uint  res;
    float timeSec;
    float dt;
    float foamLife;
    float foamThinning;
    float aerationLife;
    float turbulenceLife;
    float laneLife;
    float velocityLife;
    float eddyTexels;
    float spread;
    uint  rippleRes;        // wavenumbers a side of a patch's ripples; 0 = the field has none
    float rippleViscosity;  // m2/s
    float rippleGain;
    float albedo;           // scales what the film and the bubbles turn back; 1 = as shaded
    float lace;             // the foam level water full of air carries (WakeField::lace); 0 = none
    uvec2 shoreDepth;       // the shore's depth (ocean_shore_depth.glsl's OceanShoreDepth), as two
                            // 32-bit halves (packUint2x32); 0 = none
    vec2  shoreEye;         // the camera the shore's windows were placed round (oceanWakeSample)
    float laneFade;         // what the lane's strength is divided by, 1 + (U/8)^2 for a wind U
                            // (oceanWakeLane)
    WakePatch  patches[OCEAN_WAKE_MAX_PATCHES];
    WakeSource sources[];
};

// How far the short waves are taken away (0..1) where the field reads lane
// `a` and turbulence `turb` (m/s). The lane holds the time it has left as a
// share of laneLife (wake_field.comp), and in a calm its strength is that
// share: it opens linearly over its life, and its sides keep the soft profile
// it was laid with. The wind grows the short waves back and runs the metre
// waves in from the sides, so the strength, churned water's too, is divided by
// laneFade (1 + (U/8)^2, set with the shortened laneLife on the CPU): in a blow
// the lane only thins the short waves and never leaves a mirror.
float oceanWakeLane(uint64_t tableAddr, float a, float turb) {
    const float fade = WakeTable(tableAddr).laneFade;
    return clamp(max(a, smoothstep(0.01, 0.12, turb)) / fade, 0.0, 1.0);
}

#ifdef OCEAN_WAKE_SAMPLER
// Value noise over (x, y, time): (value in -1..1, d/dx, d/dy), quintic fade.
// The surface's boil where the water is turbulent takes its slope from this.
float oceanWakeHash(ivec3 p) {
    uint h = uint(p.x) * 0x8da6b343u ^ uint(p.y) * 0xd8163841u ^ uint(p.z) * 0xcb1ab31fu;
    h ^= h >> 15; h *= 0x2c1b3c6du;
    h ^= h >> 12; h *= 0x297a2d39u;
    h ^= h >> 15;
    return float(h) * (1.0 / 4294967296.0);
}
vec3 oceanWakeNoised(vec3 p) {
    const ivec3 i  = ivec3(floor(p));
    const vec3  f  = p - vec3(i);
    const vec3  u  = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    const vec2  du = 30.0 * f.xy * f.xy * (f.xy * (f.xy - 2.0) + 1.0);
    const float A = mix(oceanWakeHash(i),                  oceanWakeHash(i + ivec3(0, 0, 1)), u.z);
    const float B = mix(oceanWakeHash(i + ivec3(1, 0, 0)), oceanWakeHash(i + ivec3(1, 0, 1)), u.z);
    const float C = mix(oceanWakeHash(i + ivec3(0, 1, 0)), oceanWakeHash(i + ivec3(0, 1, 1)), u.z);
    const float D = mix(oceanWakeHash(i + ivec3(1, 1, 0)), oceanWakeHash(i + ivec3(1, 1, 1)), u.z);
    const float k1 = B - A, k2 = C - A, k4 = A - B - C + D;
    const float v  = A + k1 * u.x + k2 * u.y + k4 * u.x * u.y;
    return vec3(2.0 * v - 1.0, 2.0 * du * vec2(k1 + k4 * u.y, k2 + k4 * u.x));
}

// (foam, aeration, turbulence, lane) at a world XZ: the largest of the patches
// that cover it, each faded out over its outer margin so a patch never ends on
// a line. `footprint` is the pixel's size on the water (m): above a texel the
// read is a box of taps over the footprint, at or under it a B-spline (four
// bilinear taps), whose derivative is continuous where bilinear's is not.
//
// The shore's two windows are one field at two resolutions (the far one is
// the near one's mean inside it), so they are not maxed but blended: the near
// window near the camera, going over to the far one between 5/16 and 7/16 of
// the near window's side from the camera the windows were placed round (80
// and 112 m). The weight follows the camera, not the window's eighth-of-a-side
// steps, so the detail sharpens and softens gradually as the camera moves, and
// the near window (which reaches at least 7/16 of its side from that camera)
// has handed over at its edge.
vec4 oceanWakeBicubic(vec2 uv, float layer, float res) {
    const vec2 st = uv * res - 0.5;
    const vec2 i  = floor(st);
    const vec2 f  = st - i;
    const vec2 f2 = f * f;
    const vec2 f3 = f2 * f;
    const vec2 w0 = (-f3 + 3.0 * f2 - 3.0 * f + 1.0) * (1.0 / 6.0);
    const vec2 w1 = (3.0 * f3 - 6.0 * f2 + 4.0) * (1.0 / 6.0);
    const vec2 w2 = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) * (1.0 / 6.0);
    const vec2 w3 = f3 * (1.0 / 6.0);
    const vec2 g0 = w0 + w1;
    const vec2 g1 = w2 + w3;
    const vec2 c0 = (i - 0.5 + w1 / g0) / res;
    const vec2 c1 = (i + 1.5 + w3 / g1) / res;
    return g0.y * (g0.x * textureLod(OCEAN_WAKE_SAMPLER, vec3(c0.x, c0.y, layer), 0.0) +
                   g1.x * textureLod(OCEAN_WAKE_SAMPLER, vec3(c1.x, c0.y, layer), 0.0)) +
           g1.y * (g0.x * textureLod(OCEAN_WAKE_SAMPLER, vec3(c0.x, c1.y, layer), 0.0) +
                   g1.x * textureLod(OCEAN_WAKE_SAMPLER, vec3(c1.x, c1.y, layer), 0.0));
}

// What the water shade draws from one read of the field, where the two are
// curved functions of it: (the foam level, the share of the deep water the
// bubbles hide before their plumes thin it). The film reads as a level short
// of a closed sheet; and water a propeller or a breaking sea has filled with
// air has foam on it for as long as the bubbles keep coming up, a lace of
// `lace` of the photo's range at most. LOOK constants.
vec2 oceanWakeDrawn(vec4 s, float lace) {
    return vec2(max(clamp((s.r - 0.05) / 0.35, 0.0, 0.9), lace * smoothstep(0.03, 0.30, s.g)),
                1.0 - exp(-2.5 * max(s.g, 0.0)));
}

// `drawn` is oceanWakeDrawn's mean over the footprint: taken at every tap and
// averaged, not taken of the average, so a wake seen from far off keeps the
// white and the blue it has close up.
vec4 oceanWakeSample(uint64_t tableAddr, vec2 xz, float footprint, out vec2 drawn) {
    drawn = vec2(0.0);
    vec2 shoreDN = vec2(0.0), shoreDF = vec2(0.0);
    WakeTable tb = WakeTable(tableAddr);
    vec4 acc = vec4(0.0);
    const uint n = min(tb.patchCount, uint(OCEAN_WAKE_MAX_PATCHES));
    const float res = float(tb.res);
    vec4  shoreN = vec4(0.0), shoreF = vec4(0.0);// the shore's near and far windows
    float wN     = 0.0;                          // the near one's share
    for (uint k = 0u; k < n; ++k) {
        const WakePatch p = tb.patches[k];
        if (p.live < 0.5) continue;
        const vec2 uv = (xz - vec2(p.originX, p.originZ)) / p.size;
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) continue;
        const vec2  e    = min(uv, 1.0 - uv);
        float       edge = smoothstep(0.0, 0.06, min(e.x, e.y));
        const bool  near = p.shore > 0.5 && p.shore < 1.5;
        if (near) {
            // (with no far window on, the near one fades at its edge as a patch does)
            const bool farOn = k + 1u < n && tb.patches[k + 1u].live > 0.5 && tb.patches[k + 1u].shore > 1.5;
            edge = farOn ? 1.0 - smoothstep(0.3125, 0.4375, length(xz - tb.shoreEye) / p.size) : edge;
            if (edge <= 0.0) continue;
        }
        vec4 s;
        vec2 d;
        if (footprint <= p.texel) {
            s = oceanWakeBicubic(uv, float(k), res);
            d = oceanWakeDrawn(near ? s : s * edge, tb.lace);
        } else {
            // n x n bilinear taps over the footprint (a tap spans two texels)
            const int   m    = int(clamp(ceil(0.5 * footprint / p.texel), 1.0, 4.0));
            const float step = footprint / (float(m) * p.size);
            s = vec4(0.0);
            d = vec2(0.0);
            for (int a = 0; a < m; ++a)
                for (int b = 0; b < m; ++b) {
                    const vec4 tap = textureLod(OCEAN_WAKE_SAMPLER,
                                    vec3(uv + (vec2(float(a), float(b)) - 0.5 * float(m - 1)) * step, float(k)), 0.0);
                    s += tap;
                    d += oceanWakeDrawn(near ? tap : tap * edge, tb.lace);
                }
            s /= float(m * m);
            d /= float(m * m);
        }
        if (near) {
            shoreN  = s;
            shoreDN = d;
            wN      = edge;
        } else if (p.shore > 1.5) {
            shoreF  = s * edge;
            shoreDF = d;
        } else {
            acc   = max(acc, s * edge);
            drawn = max(drawn, d);
        }
    }
    drawn = max(drawn, mix(shoreDF, shoreDN, wN));
    return max(acc, mix(shoreF, shoreN, wN));
}
#endif// OCEAN_WAKE_SAMPLER

// A wake wave's slope g as the eye sees it. The mesh holds a wake's waves only
// as far as its cells reach (smoothed up close, not at all from a few hundred
// metres off) while the normal takes their whole slope, so a face that leans
// away from the eye, a near mirror, was drawn as wide as one that leans toward
// it. On the water such a face is hardly seen: a slope that nears the line of
// sight's own hides behind its crest. Drawn at full width the wake was ruled
// with white lines up close at a low view, several times the light its waves
// turn back, and they went out as the camera drew off. So the part of the
// slope that leans away is held under half the line of sight's, smoothly: the
// mean light is then within the flat water's own of what the seen area gives,
// for waves up to Stokes' limit from 10 to 60 degrees over the water (it was
// up to five times it over).
// toEye: the unit direction to the eye on the water; c: the cosine of the line
// of sight to the water's normal.
vec2 oceanWakeSeen(vec2 g, vec2 toEye, float c) {
    const float s = dot(g, toEye);
    if (s <= 0.0) return g;
    const float lim = 0.5 * max(c, 0.02) / sqrt(max(1.0 - c * c, 1e-4));
    return g - toEye * (s * s / (s + lim));
}

#ifdef OCEAN_WAKE_RIPPLE_SAMPLER
// The patches' ripples at a world XZ: (slope x, slope z, the slope variance
// the pixel is too coarse to hold). Each patch's image is a period of its own
// small sea (texel i lies at world i * rippleSize / rippleRes, modulo that side), its
// texels (slope x, slope z, their squares' sum), mipped: the mean of the third
// less the square of the mean of the first two is what the filter took away.
// Patches ADD (each holds only its own producers' waves), each shown through
// its ripples' window and faded over that window's outer margin. `across` and `along` are the pixel's footprint on the water
// (m, world xz): the sampler is anisotropic, so a pixel that is a long strip
// at a grazing view is filtered as one.
vec3 oceanWakeRipples(uint64_t tableAddr, vec2 xz, vec2 across, vec2 along) {
    WakeTable tb = WakeTable(tableAddr);
    if (tb.rippleRes == 0u) return vec3(0.0);
    vec3 acc = vec3(0.0);
    const uint  n    = min(tb.patchCount, uint(OCEAN_WAKE_MAX_PATCHES));
    const float mid  = 0.5 / float(tb.rippleRes);
    for (uint k = 0u; k < n; ++k) {
        const WakePatch p = tb.patches[k];
        if (p.ripple < 0.5) continue;
        const vec2 uv = (xz - vec2(p.rippleOriginX, p.rippleOriginZ)) / p.rippleSize;
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) continue;
        const vec2  e    = min(uv, 1.0 - uv);
        const float edge = smoothstep(0.0, 0.10, min(e.x, e.y));
        const vec4  t    = textureGrad(OCEAN_WAKE_RIPPLE_SAMPLER, vec3(xz / p.rippleSize + mid, float(k)),
                                       across / p.rippleSize, along / p.rippleSize);
        acc.xy += edge * t.xy;
        acc.z  += edge * edge * max(t.z - dot(t.xy, t.xy), 0.0);
    }
    return acc;
}
#endif// OCEAN_WAKE_RIPPLE_SAMPLER

#endif// THREEPP_OCEAN_WAKE_GLSL
