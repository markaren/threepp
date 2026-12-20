// THE SHORE'S DEPTH, and what it does to the waves drawn over it.
//
// One buffer an ocean (WakeFieldPipeline::State::shoreDepth), next to the
// shore's maps: for each of the shore's two windows the water's depth at every
// texel, AS THE WAVES FEEL IT (a steep face does not calm them: shore_jfa.comp,
// modes 2 to 4), laid when that window's map is taken, with
// the window's placement beside it; and the drawn sea's statistics, each
// cascade's significant height and mean wavenumber, measured from the
// cascades themselves every step (shore_source.comp, mode 1). The buffer
// carries its own placement, so whoever reads it (water_displace.comp per
// vertex, the deferred shade per pixel, the shore's own source) reads a depth
// and the window it was laid in together, whenever in the frame it reads.
//
// What the depth does: the waves drawn over shallow water are the deep sea's
// cascades, each scaled at a parcel's rest point (as the wave climate scales
// them, DisplacedMesh::WaveClimate):
//
//   SHOALING. A wave whose length is over about twice the depth feels the bed:
//   its group slows and, its energy flux kept, its height changes by
//   Ks = [tanh(kd) (1 + 2kd / sinh(2kd))]^(-1/2) (linear theory; Green's law,
//   Ks ~ d^(-1/4), in the shallow limit): a dip of about 9 % near kd = 1.3,
//   then a rise. Taken at each cascade's mean wavenumber and UNDERSTATED: half
//   of it, and never more than kShoalMax.
//
//   THE DEPTH LIMIT. No wave stands taller than about 0.78 d (McCowan 1894;
//   Miche 1944 for steep slopes): it breaks. In a sea of many waves the
//   tallest of about a thousand is 1.86 Hs (Rayleigh), so the sea's
//   significant height over a depth d is at most kShoreGamma d = 0.42 d, which
//   puts the tallest drawn wave at 0.78 d and no trough near the bed. The
//   sea's variance over the depth is shared out from the SHORTEST cascade up:
//   the short wind waves a flat keeps, the long ones are what break on it.
//
//   THE BEND AND THE SHELTER (shore_refract.comp). The two long cascades are
//   read through a warp worked out from the depth by the ray method over the
//   shore windows,
//   W(x) = x + w dP(x) (w the sea's heading, dP the departure of the waves'
//   phase from the open sea's plane wave, in metres): their crests turn
//   toward the shore, wrap round points and shoals, shorten and slow over the
//   bed (each wave keeps its frequency; the local wavenumber is the
//   dispersion relation's); where the rays spread they are a little lower
//   and where they gather a little higher (refraction's Kr = sqrt(b0 / b),
//   much UNDERSTATED), and where the sea does not get in (behind a mole,
//   inside a harbour, in the lee of land) lower, by the share of it that
//   arrives and what diffracts in: one factor a cascade, which multiplies the
//   cascade's height before the depth limit takes its share. There the waves
//   spread from the openings. In the open sea W = x and the factor is 1, exactly. Every reader of the cascades reads
//   the warped cascade alike: the position, the displacement turned with the
//   crests (to the local heading J^T w), the slopes by the chain rule (J^T),
//   the crest foam at W, the surf's incoming crest, sampleHeight. The chop
//   (cascade 2, metres and less) is bent alike near the camera only (the
//   near window's own table, OceanShoreChopTable): it feels the bed only in
//   the last metre or two. It has a lee of its own (OceanShoreLeeTable): the
//   local wind remakes it, so it is as high as the open water upwind lets it
//   grow, calm behind a wall or a rock and in a harbour.
//
// Reflection is left out.
//
//   THE SURF (shore_refract.comp's third solve). A beach brings its own waves
//   in, whatever the wind does: a long swell has turned by the time it gets
//   there, so its crests lie along the shore and roll in. S is the optical
//   distance from the beach shorelines out over the water (deep-water metres:
//   |grad S| = n(d)), solved from them alone: a quay's face or a cliff with
//   deep water at its foot is no beach. The surf is then
//
//       eta = H shape(psi),  phi = phase0 + k0 S,  psi = phi + a (cos phi - 1)
//
//   a peaked crest with a steep front, travelling toward falling S, shortening
//   and slowing as the water shoals. Its period is the swell's, or without one
//   the wind sea's peak, so a fjord's short sea laps its beaches in short
//   waves; H comes from the sea's height as it arrives (the cascades'
//   statistics times their factors, so a sheltered beach has little),
//   swelling and falling in sets and along the crest, held under kSurfBreak of
//   the depth; the waves it is made of give way to it. A surf shorter than
//   kSurfShortK0 is solved over the near window (0.5 m cells) and goes with the
//   distance from the camera, as the chop's bend does. oceanSurfAt below;
//   DisplacedMesh::heightAt mirrors it.
// The windows overlap and move (WakeFieldPipeline::setShoreWindows): each
// window's texels lie on the same world lattice wherever it stands, so a
// still bed gives the same depth, texel for texel, after a move; the near
// window's gains go over to the far window's, and the far window's to 1, over
// the outer sixteenth of each side.

#ifndef THREEPP_OCEAN_SHORE_DEPTH_GLSL
#define THREEPP_OCEAN_SHORE_DEPTH_GLSL

// A window's placement (16 bytes), as shore_jfa.comp laid its depth.
struct OceanShoreWindow {
    float originX;// world min corner (the ocean's own frame)
    float originZ;
    float texel;  // m
    float live;   // 1 = its depth is laid
};

// 80 bytes, then the depths, then the bend's table (OceanShoreBendTable).
// Mirrored by WakeFieldPipeline::kShoreDepthHeader.
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer OceanShoreDepth {
    OceanShoreWindow win[2];
    vec4  hs;     // each cascade's drawn significant height (m, 4 sigma), .w the sea's
    vec3  km;     // each cascade's rms wavenumber (rad/m)
    uint  eye;    // the camera past window 0's origin, packHalf2x16 (m; shore_source.comp)
    uint  res;    // texels a side of a window
    uint  bendRes;// cells a side of the bend's table, 0 before the first is published
    float surfPhase;// the surf's phase at S = 0 this step (rad, shore_source.comp mode 1)
    float surfSets; // ... and its sets' (rad)
    float depth[];// window k's texel (i, j) at (k * res + j) * res + i: m under the rest level, 0 on land
};

// The bend's table (shore_refract.comp publishes it, a window at a time,
// each with the placement it was solved on, and the heading): 48 bytes, then
// 4 floats a cell, the phase departures dP of cascades 0 and 1 (m, along the
// heading) and their factors. Mirrored by WakeFieldPipeline::kShoreBendHeader.
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer OceanShoreBendTable {
    OceanShoreWindow win[2];// 0 near, 1 far
    vec2  heading;          // the sea's heading it was solved for (unit)
    uint  res;
    uint  chop;             // 1 once the near window's chop table (below) is laid
    float v[];// window k's cell (i, j) at ((k * res + j) * res + i) * 4: dP0, dP1, A0, A1
};
OceanShoreBendTable oceanShoreBendTable(uint64_t addr, uint depthRes) {
    return OceanShoreBendTable(addr + 80ul + uint64_t(depthRes) * uint64_t(depthRes) * 8ul);
}
// THE CHOP's bend (cascade 2), over the near window only (the chop is seen
// near the camera, and its few metres of wavelength feel the bed only in the
// last metre or two): after both windows' cells, a uint a cell of the near
// window, packHalf2x16(dP2, A2) (half floats: a centimetre at 30 m of
// departure, a hundredth of the chop's wavelength). It goes to the open sea
// to the open sea by the distance from the camera (oceanShoreChopWeight).
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer OceanShoreChopTable {
    uint v[];// the near window's cell (i, j) at j * res + i
};
OceanShoreChopTable oceanShoreChopTable(uint64_t addr, uint depthRes, uint n) {
    return OceanShoreChopTable(addr + 80ul + uint64_t(depthRes) * uint64_t(depthRes) * 8ul + 48ul +
                               uint64_t(n) * uint64_t(n) * 32ul);
}
// THE SURF's table, after the chop's: 16 bytes, then S per cell of each window
// (kSurfNone where no beach is reached; below 0 on land, as far past the water as
// the run-up is carried: oceanSurfLand). Mirrored by WakeFieldPipeline::kShoreSurfHeader.
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer OceanShoreSurfTable {
    float k0;// the surf's deep-water wavenumber (rad/m), 0 before the first is published
    float _p0, _p1, _p2;
    float s[];// window k's cell (i, j) at (k * res + j) * res + i
};
OceanShoreSurfTable oceanShoreSurfTable(uint64_t addr, uint depthRes, uint n) {
    return OceanShoreSurfTable(addr + 80ul + uint64_t(depthRes) * uint64_t(depthRes) * 8ul + 48ul +
                               uint64_t(n) * uint64_t(n) * 36ul);
}
// THE CHOP's SHELTER, after the surf's: the share of the chop's height the
// lee takes (0 in the open sea), a float a cell of the far window.
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer OceanShoreLeeTable {
    float v[];// the far window's cell (i, j) at j * res + i
};
OceanShoreLeeTable oceanShoreLeeTable(uint64_t addr, uint depthRes, uint n) {
    return OceanShoreLeeTable(addr + 80ul + uint64_t(depthRes) * uint64_t(depthRes) * 8ul + 48ul +
                              uint64_t(n) * uint64_t(n) * 44ul + 16ul);
}
// THE WET, after the lee: how high the water has stood of late over each
// window's texels (shore_source.comp writes it every step), in metres over the
// rest level: the film's top, up to which the ground still runs with water, and
// the damp's, up to which it has not dried yet. Then how hard the sea strikes
// the solid there now (OceanShoreDriveTable: the spray's). A texel is kept
// by its place in the WORLD (wrapped round the table), so nothing moves when the
// window does. Mirrored by shoreDepthBytes (WakeFieldPipeline.hpp).
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer OceanShoreWetTable {
    vec2 v[];// window k's at k * res * res + oceanShoreWetIndex(): the film's top, the damp's
};
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer OceanShoreDriveTable {
    uint v[];// window k's at k * res * res + oceanShoreWetIndex(): oceanShoreDrivePack's, 0 where nothing strikes
};
const float kDriveMost = 6.0;// m
const float kDriveHigh = 8.0;// m
const float kCrestThrow = 0.25;// rad: a throw laid down flatter than 0.4 is a breaking crest's, not a rock's (which are steeper)
// How high the water stands that strikes the rock from a texel (m), the way into the rock (rad,
// from x to z), how steeply the water is thrown up from there (rad) and its
// level there (m over the rest level, to 8 either way). 8, 6, 6 and 12 bits.
uint oceanShoreDrivePack(float drive, float bearing, float slope, float level) {
    const uint a = uint(clamp(sqrt(drive / kDriveMost) * 255.0 + 0.5, 0.0, 255.0));
    if (a == 0u) return 0u;
    const uint  b = uint(fract(bearing / 6.28318531) * 64.0 + 0.5) & 63u;
    const uint  c = uint(clamp(slope / 1.57079633, 0.0, 1.0) * 63.0 + 0.5);
    const uint  h = uint(clamp(0.5 + 0.5 * level / kDriveHigh, 0.0, 1.0) * 4095.0 + 0.5);
    return a | (b << 8u) | (c << 14u) | (h << 20u);
}
void oceanShoreDriveUnpack(uint v, out float drive, out float bearing, out float slope, out float level) {
    const float a = float(v & 255u) / 255.0;
    drive   = a * a * kDriveMost;
    bearing = float((v >> 8u) & 63u) * (6.28318531 / 64.0);
    slope   = float((v >> 14u) & 63u) * (1.57079633 / 63.0);
    level   = (float(v >> 20u) / 4095.0 * 2.0 - 1.0) * kDriveHigh;
}
const float kNoGround = -100.0;// both tops where no ground stands in the water
uint64_t oceanShoreWetOffset(uint depthRes) {
    const uint64_t n = uint64_t(depthRes / ((depthRes + 511u) / 512u));// = shoreBendRes()
    return 80ul + uint64_t(depthRes) * uint64_t(depthRes) * 8ul + 48ul + n * n * 48ul + 16ul;
}
OceanShoreWetTable oceanShoreWetTable(uint64_t addr, uint depthRes) {
    return OceanShoreWetTable(addr + oceanShoreWetOffset(depthRes));
}
OceanShoreDriveTable oceanShoreDriveTable(uint64_t addr, uint depthRes) {
    return OceanShoreDriveTable(addr + oceanShoreWetOffset(depthRes) + uint64_t(depthRes) * uint64_t(depthRes) * 16ul);
}
// THE WASH, after the drive: the water within a few metres of the near window's shores, as the shallow-water
// step keeps it (shore_wash.comp). Where it holds (its share) it IS the water there: the surface
// water_displace.comp draws, what wets the ground, the white on it and what the rock throws up are all read off it.
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer OceanShoreWashTable {
    uvec4 v[];// the near window's at oceanShoreWetIndex(): its drawn level (m over the rest level), oceanShoreWashHold(its
              // depth, how white it is, how thick its roller), packHalf2x16(its velocity, m/s), oceanShoreWashMeta(its
              // share, its slope); then, after them all, the clock it was written by (s)
};
// The depth as a half float, the white and the roller (to kRollerMost) in 8 bits each.
const float kRollerMost = 0.7;// m
uint oceanShoreWashHold(float depth, float white, float roller) {
    return (packHalf2x16(vec2(depth, 0.0)) & 0xffffu) | (uint(clamp(white, 0.0, 1.0) * 255.0 + 0.5) << 16u) |
           (uint(clamp(roller / kRollerMost, 0.0, 1.0) * 255.0 + 0.5) << 24u);
}
vec3 oceanShoreWashHoldOf(uint v) {
    return vec3(unpackHalf2x16(v & 0xffffu).x, float((v >> 16u) & 255u) / 255.0, float(v >> 24u) * (kRollerMost / 255.0));
}
// The share in 8 bits (0 only where it is none), the slope (to 2 either way) in 12 and 12.
uint oceanShoreWashMeta(float share, vec2 slope) {
    const uvec2 g = uvec2(clamp(0.5 + 0.25 * slope, vec2(0.0), vec2(1.0)) * 4095.0 + 0.5);
    return share <= 0.0 ? 0u : max(uint(min(share, 1.0) * 255.0 + 0.5), 1u) | (g.x << 8u) | (g.y << 20u);
}
vec3 oceanShoreWashMetaOf(uint v) {
    return v == 0u ? vec3(0.0) : vec3(float(v & 255u) / 255.0, (vec2(float((v >> 8u) & 4095u), float(v >> 20u)) / 4095.0 - 0.5) * 4.0);
}
OceanShoreWashTable oceanShoreWashTable(uint64_t addr, uint depthRes) {
    return OceanShoreWashTable(addr + oceanShoreWetOffset(depthRes) + uint64_t(depthRes) * uint64_t(depthRes) * 24ul);
}
// Where the table keeps the window's texel t (whose window starts `origin` texels from the world's).
uint oceanShoreWetIndex(ivec2 origin, ivec2 t, int res) {
    const ivec2 c = ((origin + t) % res + res) % res;
    return uint(c.y * res + c.x);
}
// ... and t, (t.x + 1, t.y), (t.x, t.y + 1), t + 1 at once (a bilinear read's: one division a side).
uvec4 oceanShoreWetQuad(ivec2 origin, ivec2 t, int res) {
    const ivec2 c = ((origin + t) % res + res) % res;
    const ivec2 d = ivec2(c.x + 1 == res ? 0 : c.x + 1, c.y + 1 == res ? 0 : c.y + 1);
    return uvec4(c.y * res + c.x, c.y * res + d.x, d.y * res + c.x, d.y * res + d.x);
}
ivec2 oceanShoreWetOrigin(OceanShoreWindow w) {
    return ivec2(floor(vec2(w.originX, w.originZ) / w.texel + 0.5));
}
const float kShoreGamma = 0.42;// the sea's significant height over a depth d is at most this times d
const float kShoalShare = 0.5; // the share of linear shoaling drawn
const float kShoalMax   = 1.15;// ... and its most

// Window k's depth at a world xz (bilinear between texel centres) and its
// weight: 1 well inside, falling to 0 over the outer sixteenth of the side, 0
// outside or before the window's depth is laid.
float oceanShoreDepthIn(OceanShoreDepth b, uint k, uint res, vec2 xz, out float wgt) {
    wgt = 0.0;
    const OceanShoreWindow w = b.win[k];
    if (w.live < 0.5 || res < 2u) return 0.0;
    const float n  = float(res);
    const vec2  uv = (xz - vec2(w.originX, w.originZ)) / (w.texel * n);
    const vec2  e  = min(uv, 1.0 - uv);
    wgt = smoothstep(0.0, 1.0 / 16.0, min(e.x, e.y));
    if (wgt <= 0.0) return 0.0;
    const vec2  f  = clamp(uv * n - 0.5, vec2(0.0), vec2(n - 1.0));
    const uvec2 i0 = uvec2(min(floor(f), vec2(n - 2.0)));
    const vec2  t  = f - vec2(i0);
    const uint  a  = (k * res + i0.y) * res + i0.x;
    return mix(mix(b.depth[a], b.depth[a + 1u], t.x), mix(b.depth[a + res], b.depth[a + res + 1u], t.x), t.y);
}

// Window k's film's and damp's tops at a world xz (m over the rest level,
// bilinear; far under it where no ground stands in the water) and their weight: 0
// past the window, or before it is laid.
vec2 oceanShoreWetTops(uint64_t addr, uint k, vec2 xz, out float wgt) {
    wgt = 0.0;
    if (addr == 0ul) return vec2(0.0);
    OceanShoreDepth b = OceanShoreDepth(addr);
    const uint res = b.res;
    const OceanShoreWindow w = b.win[k];
    if (w.live < 0.5 || res < 2u) return vec2(0.0);
    const float n  = float(res);
    const vec2  uv = (xz - vec2(w.originX, w.originZ)) / (w.texel * n);
    const vec2  e  = min(uv, 1.0 - uv);
    wgt = smoothstep(0.0, 1.0 / 16.0, min(e.x, e.y));
    if (wgt <= 0.0) return vec2(0.0);
    const vec2  f  = clamp(uv * n - 0.5, vec2(0.0), vec2(n - 1.0));
    const ivec2 i0 = ivec2(min(floor(f), vec2(n - 2.0)));
    const vec2  t  = f - vec2(i0);
    const uvec4 i = k * res * res + oceanShoreWetQuad(oceanShoreWetOrigin(w), i0, int(res));
    OceanShoreWetTable wt = oceanShoreWetTable(addr, res);
    return mix(mix(wt.v[i.x], wt.v[i.y], t.x), mix(wt.v[i.z], wt.v[i.w], t.x), t.y);
}

// The wash at a world xz (bilinear; share 0 where there is none). By the distance from the camera it goes over into
// the swash, well inside the near window, whose edge steps as it moves.
struct OceanShoreWash {
    float level;// m over the rest level, as it is drawn (under the ground where the ground is dry)
    float share;// how much of the water here it is (0..1)
    float depth;// m
    float white;// 0..1
    vec2  u;    // m/s
    vec2  slope;// of the water's surface
    float roller;// m: how thick the foam lies that a breaking front rolls before it (oceanShoreHeap)
};
const float kWashNear = 72.0;// m
const float kWashFar  = 92.0;// m
const OceanShoreWash kNoWash = OceanShoreWash(0.0, 0.0, 0.0, 0.0, vec2(0.0), vec2(0.0), 0.0);
OceanShoreWash oceanShoreWashAt(uint64_t addr, vec2 xz) {
    OceanShoreWash o = kNoWash;
    if (addr == 0ul) return o;
    OceanShoreDepth b = OceanShoreDepth(addr);
    const int res = int(b.res);
    const OceanShoreWindow w = b.win[0];
    if (res < 2 || w.live < 0.5) return o;
    const vec2  eye  = vec2(w.originX, w.originZ) + unpackHalf2x16(b.eye);
    const float near = 1.0 - smoothstep(kWashNear, kWashFar, length(xz - eye));
    if (near <= 0.0) return o;
    const vec2 f = (xz - vec2(w.originX, w.originZ)) / w.texel - 0.5;
    if (any(lessThan(f, vec2(0.0))) || any(greaterThanEqual(f, vec2(float(res) - 1.0)))) return o;
    const ivec2 i0 = ivec2(floor(f));
    const vec2  t  = f - vec2(i0);
    const uvec4 i = oceanShoreWetQuad(oceanShoreWetOrigin(w), i0, res);
    OceanShoreWashTable wt = oceanShoreWashTable(addr, uint(res));
    const uvec4 a = wt.v[i.x], c = wt.v[i.y], d = wt.v[i.z], e = wt.v[i.w];
    if ((a.w | c.w | d.w | e.w) == 0u) return o;
    const vec4  k  = vec4((1.0 - t.x) * (1.0 - t.y), t.x * (1.0 - t.y), (1.0 - t.x) * t.y, t.x * t.y);
    const vec3  m  = k.x * oceanShoreWashHoldOf(a.y) + k.y * oceanShoreWashHoldOf(c.y) + k.z * oceanShoreWashHoldOf(d.y) + k.w * oceanShoreWashHoldOf(e.y);
    o.level = dot(k, uintBitsToFloat(uvec4(a.x, c.x, d.x, e.x)));
    o.depth = m.x;
    o.white = m.y;
    o.roller = m.z;
    o.u     = k.x * unpackHalf2x16(a.z) + k.y * unpackHalf2x16(c.z) + k.z * unpackHalf2x16(d.z) + k.w * unpackHalf2x16(e.z);
    const vec3 n = k.x * oceanShoreWashMetaOf(a.w) + k.y * oceanShoreWashMetaOf(c.w) + k.z * oceanShoreWashMetaOf(d.w) + k.w * oceanShoreWashMetaOf(e.w);
    o.share = near * n.x;
    o.slope = n.yz;
    return o;
}

// Its level alone, through a quadratic B-spline over the cells: a mesh finer than they are drew their corners.
float oceanShoreWashLevel(uint64_t addr, vec2 xz, float fallback) {
    OceanShoreDepth b = OceanShoreDepth(addr);
    const int res = int(b.res);
    const OceanShoreWindow w = b.win[0];
    const vec2  f = (xz - vec2(w.originX, w.originZ)) / w.texel - 0.5;
    const ivec2 c = ivec2(floor(f + 0.5));
    if (any(lessThan(c, ivec2(1))) || any(greaterThanEqual(c, ivec2(res - 1)))) return fallback;
    const vec2  t  = f - vec2(c);
    const vec3  wx = vec3(0.5 * (0.5 - t.x) * (0.5 - t.x), 0.75 - t.x * t.x, 0.5 * (0.5 + t.x) * (0.5 + t.x));
    const vec3  wz = vec3(0.5 * (0.5 - t.y) * (0.5 - t.y), 0.75 - t.y * t.y, 0.5 * (0.5 + t.y) * (0.5 + t.y));
    const ivec2 at = oceanShoreWetOrigin(w);
    OceanShoreWashTable wt = oceanShoreWashTable(addr, uint(res));
    float s = 0.0;
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 3; ++i) s += wx[i] * wz[j] * uintBitsToFloat(wt.v[oceanShoreWetIndex(at, c + ivec2(i - 1, j - 1), res)].x);
    return s;
}
float oceanShoreWashClock(uint64_t addr) {
    const uint res = OceanShoreDepth(addr).res;
    return uintBitsToFloat(oceanShoreWashTable(addr, res).v[res * res].x);
}

// THE ROLLER. What a wave pushes before it once it has broken is no sheet of water but a heap of foam: domes of every
// size from half a metre down, packed against each other, dark in the folds, tumbling over as they are carried along.
// The heap's height over the water at x, as a share of how thick it lies (.x, 0..1), and its slope (.yz, 1/m).
vec3 oceanShoreDomes(vec2 p, float seed) {
    const ivec2 i = ivec2(floor(p));
    const vec2  f = p - vec2(i);
    vec2  r  = vec2(0.0);
    float d2 = 9.0;
    for (int c = 0; c < 9; ++c) {
        const ivec2 o = ivec2(c % 3 - 1, c / 3 - 1);
        uvec2 h = uvec2(i + o) * uvec2(0x8da6b343u, 0xd8163841u) + uvec2(uint(int(seed)) * 0xcb1ab31fu);
        h = (h.xy ^ (h.yx >> 13u)) * 0x2c1b3c6du;
        h = (h.xy ^ (h.yx >> 15u)) * 0x297a2d39u;
        const vec2  q = vec2(o) + vec2(0.12) + 0.76 * vec2(h >> 8u) * (1.0 / 16777216.0) - f;
        const float e = dot(q, q);
        if (e < d2) {
            d2 = e;
            r  = q;
        }
    }
    const float k = 1.25;
    return d2 * k < 1.0 ? vec3(1.0 - k * d2, 2.0 * k * r) : vec3(0.0);
}
const float kHeapTurn = 0.7;// s: a dome lives about this long
// Where the domes of a spot lie: down a steep face they are laid along the face, not drawn out over it.
vec2 oceanShoreHeapAt(vec2 x, OceanShoreWash w) {
    const float l = length(w.slope);
    return l < 1e-3 ? x : x + w.slope / l * (0.35 * w.level * smoothstep(0.3, 1.2, l));
}
vec3 oceanShoreHeap(vec2 x, vec2 u, float clock, int octaves) {
    const float size[4] = float[4](0.58, 0.25, 0.105, 0.045);
    const float part[4] = float[4](0.50, 0.27, 0.15, 0.08);
    vec3 h = vec3(0.0);
    for (int c = 0; c < 2; ++c) {// (two sets of them, each carried with the water for its life, the one swelling as the other sinks)
        const float t = clock / kHeapTurn + 0.5 * float(c), life = fract(t);
        const float w = smoothstep(0.0, 0.45, 1.0 - abs(2.0 * life - 1.0));
        vec3 s = vec3(0.0);
        const vec2  p = x - u * ((life - 0.5) * kHeapTurn);
        for (int k = 0; k < octaves; ++k) {
            const vec3 d = oceanShoreDomes(p / size[k] + 17.0 * float(k), floor(t) * 3.0 + float(c) + 7.0 * float(k));
            s += w * part[k] * vec3(d.x, d.yz / size[k]);
        }
        if (s.x > h.x) h = s;
    }
    return h;
}

// The cascades' gains over a depth d (m), the sea's statistics hs and km,
// and each cascade's refraction factor amp (1, 1, 1 in the open sea, which
// gives the gains without it exactly): the wave that arrives is amp times the
// deep sea's, then shoals and is held under the limit.
vec3 oceanShoreGainAt(float d, vec4 hs, vec4 km, vec3 amp) {
    if (d >= 60.0) return amp;
    d = max(d, 0.0);
    vec3  g;
    float budget = kShoreGamma * kShoreGamma * d * d;// the sea's Hs^2 the depth holds
    for (int c = 2; c >= 0; --c) {
        float s = 1.0;
        if (km[c] > 0.0) {
            const float kd = clamp(km[c] * d, 1e-4, 10.0);
            const float ks = inversesqrt(tanh(kd) * (1.0 + 2.0 * kd / sinh(2.0 * kd)));
            s = min(mix(1.0, ks, kShoalShare), kShoalMax);
        }
        const float e    = hs[c] * hs[c] * s * s * (amp[c] * amp[c]);
        const float take = min(e, budget);
        budget -= take;
        g[c] = e > 1e-12 ? amp[c] * s * sqrt(take / e) : amp[c] * s;
    }
    return g;
}

// Window k's bend at a world xz (bilinear between cell centres) and its
// weight, smoothstep over `blend` of the side from each edge.
void oceanShoreBendIn(OceanShoreBendTable t, uint k, uint n, vec2 xz, float blend, out vec4 v, out float wgt) {
    v   = vec4(0.0, 0.0, 1.0, 1.0);
    wgt = 0.0;
    const OceanShoreWindow w = t.win[k];
    if (w.live < 0.5) return;
    const float fn = float(n);
    const vec2  uv = (xz - vec2(w.originX, w.originZ)) / (w.texel * fn);
    const vec2  e  = min(uv, 1.0 - uv);
    wgt = smoothstep(0.0, blend, min(e.x, e.y));
    if (wgt <= 0.0) return;
    const vec2  f  = clamp(uv * fn - 0.5, vec2(0.0), vec2(fn - 1.0));
    const uvec2 i0 = uvec2(min(floor(f), vec2(fn - 2.0)));
    const vec2  tt = f - vec2(i0);
    const uint  a  = ((k * n + i0.y) * n + i0.x) * 4u;
    const uint  r  = n * 4u;
    for (uint c = 0u; c < 4u; ++c) {
        const float v00 = t.v[a + c], v10 = t.v[a + 4u + c];
        const float v01 = t.v[a + r + c], v11 = t.v[a + r + 4u + c];
        // (equal corners give that value exactly: the open sea stays W = x)
        v[c] = (v00 == v10 && v01 == v11 && v00 == v01) ? v00 : mix(mix(v00, v10, tt.x), mix(v01, v11, tt.x), tt.y);
    }
}

// The bend at a world xz: the long cascades' phase departures dP (m) and
// their factors A, the far window's over the open sea's (0 and 1, exactly
// where it has nothing); the heading, and the cell (m) of that table. The long
// cascades come from the far window alone: a second, finer solve round the
// camera answered metres of phase differently, and the water jumped as the
// camera moved it. The far window's cells lie on one world lattice, so what it
// holds at a point does not change when it moves. The chop's dP and factor
// (z) are the near window's.
// The chop's (dP2, A2) at a world xz, the near window's weight wN taken
// (its bilinear read of the half floats; (0, 1) exactly where it has none).
vec2 oceanShoreChopIn(OceanShoreBendTable t, uint64_t addr, uint depthRes, uint n, vec2 xz, float wN) {
    if (wN <= 0.0 || t.chop == 0u) return vec2(0.0, 1.0);
    OceanShoreChopTable ct = oceanShoreChopTable(addr, depthRes, n);
    const OceanShoreWindow w = t.win[0];
    const float fn = float(n);
    const vec2  f  = clamp((xz - vec2(w.originX, w.originZ)) / w.texel - 0.5, vec2(0.0), vec2(fn - 1.0));
    const uvec2 i0 = uvec2(min(floor(f), vec2(fn - 2.0)));
    const vec2  tt = f - vec2(i0);
    const uint  a  = i0.y * n + i0.x;
    const uint  u00 = ct.v[a], u10 = ct.v[a + 1u], u01 = ct.v[a + n], u11 = ct.v[a + n + 1u];
    // (equal corners give that value exactly: the open sea stays W = x)
    const vec2 v = (u00 == u10 && u01 == u11 && u00 == u01)
                 ? unpackHalf2x16(u00)
                 : mix(mix(unpackHalf2x16(u00), unpackHalf2x16(u10), tt.x),
                       mix(unpackHalf2x16(u01), unpackHalf2x16(u11), tt.x), tt.y);
    return vec2(wN * v.x, 1.0 + wN * (v.y - 1.0));
}

// How much of the chop's bend is drawn at a world xz, from the near window's
// table w: by the distance from the camera, which goes over smoothly as it moves
// (by the window's edge it stepped each time the window did, and the water at
// the shore jumped with it), and nothing at the table's own edge (it may lag
// the camera while the window is solved again).
const float kChopNear = 40.0;// m: all of it within this of the camera ...
const float kChopFar  = 80.0;// m: ... none beyond this (inside the window's reach)
float oceanShoreNearness(OceanShoreDepth b, vec2 xz) {
    const vec2 eye = vec2(b.win[0].originX, b.win[0].originZ) + unpackHalf2x16(b.eye);
    return 1.0 - smoothstep(kChopNear, kChopFar, length(xz - eye));
}
float oceanShoreChopWeight(OceanShoreDepth b, OceanShoreWindow w, uint n, vec2 xz) {
    if (w.live < 0.5) return 0.0;
    const vec2 uv = (xz - vec2(w.originX, w.originZ)) / (w.texel * float(n));
    const vec2 e  = min(uv, 1.0 - uv);
    return oceanShoreNearness(b, xz) * smoothstep(0.0, 1.0 / 16.0, min(e.x, e.y));
}

// The chop's factor for its lee at a world xz: 1 less the far window's deficit
// (bilinear between cell centres, over the outer sixteenth of its side), 1
// exactly in the open sea.
float oceanShoreLeeAt(uint64_t addr, uint depthRes, uint n, vec2 xz) {
    const OceanShoreWindow w = oceanShoreBendTable(addr, depthRes).win[1];
    if (w.live < 0.5) return 1.0;
    const float fn = float(n);
    const vec2  uv = (xz - vec2(w.originX, w.originZ)) / (w.texel * fn);
    const vec2  e  = min(uv, 1.0 - uv);
    const float ww = smoothstep(0.0, 1.0 / 16.0, min(e.x, e.y));
    if (ww <= 0.0) return 1.0;
    OceanShoreLeeTable t = oceanShoreLeeTable(addr, depthRes, n);
    const vec2  f  = clamp(uv * fn - 0.5, vec2(0.0), vec2(fn - 1.0));
    const uvec2 i0 = uvec2(min(floor(f), vec2(fn - 2.0)));
    const vec2  q  = f - vec2(i0);
    const uint  a  = i0.y * n + i0.x;
    const float d  = mix(mix(t.v[a], t.v[a + 1u], q.x), mix(t.v[a + n], t.v[a + n + 1u], q.x), q.y);
    return 1.0 - ww * d;
}

void oceanShoreBendAt(uint64_t addr, vec2 xz, out vec3 dP, out vec3 A, out vec2 heading, out float cellM) {
    dP      = vec3(0.0);
    A       = vec3(1.0);
    heading = vec2(1.0, 0.0);
    cellM   = 1.0;
    if (addr == 0ul) return;
    OceanShoreDepth b = OceanShoreDepth(addr);
    const uint n = b.bendRes;
    if (n < 2u) return;
    OceanShoreBendTable t = oceanShoreBendTable(addr, b.res);
    vec4  vF;
    float wF;
    oceanShoreBendIn(t, 1u, n, xz, 1.0 / 16.0, vF, wF);
    heading = t.heading;
    dP.xy = wF * vF.xy;
    A.xy  = 1.0 + wF * (vF.zw - 1.0);
    // The chop: its bend the near window's alone (oceanShoreBend reads its
    // slope apart), its lee the far window's.
    const vec2 c2 = oceanShoreChopIn(t, addr, b.res, n, xz, oceanShoreChopWeight(b, t.win[0], n, xz));
    dP.z = c2.x;
    A.z  = c2.y * oceanShoreLeeAt(addr, b.res, n, xz);
    cellM = max(t.win[1].live > 0.5 ? t.win[1].texel : t.win[0].texel, 0.05);
}

struct OceanShoreBend {
    vec4 d;    // departures W - x: cascade 0's .xy, cascade 1's .zw (m)
    vec2 d2;   // ... and the chop's
    mat2 j0;   // dW0 / dx (columns: d / dx, d / dz)
    mat2 j1;
    mat2 j2;
    vec4 turn; // cascade 0's (cos, sin) .xy, cascade 1's .zw
    vec2 turn2;// ... and the chop's
    vec3 amp;  // the three cascades' factors
    float n2;  // the chop's compression |grad P2| (1 in the open sea)
    bool on;   // the long cascades are bent here
    bool on2;  // the chop is
};
vec2 oceanShoreTurnOf(vec2 w, vec2 g) {
    const vec2  n = w + g;// grad P = w + grad dP
    const float l = length(n);
    if (l < 1e-6) return vec2(1.0, 0.0);
    const vec2 u = n / l;
    return vec2(dot(u, w), w.x * u.y - w.y * u.x);
}
// The chop's bend alone (oceanShoreBend's d2, j2, turn2, n2, on2 and amp.z;
// the long cascades' left as the open sea): what the shade's per-pixel fine
// cascade needs, from the near window's half-float table only.
OceanShoreBend oceanShoreChopBend(uint64_t addr, vec2 xz) {
    OceanShoreBend s;
    s.d     = vec4(0.0);
    s.d2    = vec2(0.0);
    s.j0    = mat2(1.0);
    s.j1    = mat2(1.0);
    s.j2    = mat2(1.0);
    s.turn  = vec4(1.0, 0.0, 1.0, 0.0);
    s.turn2 = vec2(1.0, 0.0);
    s.amp   = vec3(1.0);
    s.n2    = 1.0;
    s.on    = false;
    s.on2   = false;
    if (addr == 0ul) return s;
    OceanShoreDepth b = OceanShoreDepth(addr);
    const uint n = b.bendRes;
    if (n < 2u) return s;
    s.amp.z = oceanShoreLeeAt(addr, b.res, n, xz);// (with or without the near window)
    OceanShoreBendTable t = oceanShoreBendTable(addr, b.res);
    if (t.chop == 0u || t.win[0].live < 0.5) return s;
    const OceanShoreWindow nw = t.win[0];
    const float h = max(nw.texel, 0.05);
    const vec2 c  = oceanShoreChopIn(t, addr, b.res, n, xz, oceanShoreChopWeight(b, nw, n, xz));
    const float xp = oceanShoreChopIn(t, addr, b.res, n, xz + vec2(h, 0.0), oceanShoreChopWeight(b, nw, n, xz + vec2(h, 0.0))).x;
    const float xm = oceanShoreChopIn(t, addr, b.res, n, xz - vec2(h, 0.0), oceanShoreChopWeight(b, nw, n, xz - vec2(h, 0.0))).x;
    const float zp = oceanShoreChopIn(t, addr, b.res, n, xz + vec2(0.0, h), oceanShoreChopWeight(b, nw, n, xz + vec2(0.0, h))).x;
    const float zm = oceanShoreChopIn(t, addr, b.res, n, xz - vec2(0.0, h), oceanShoreChopWeight(b, nw, n, xz - vec2(0.0, h))).x;
    s.amp.z *= c.y;
    s.on2   = c.x != 0.0 || xp != 0.0 || xm != 0.0 || zp != 0.0 || zm != 0.0;
    if (!s.on2) return s;
    const vec2 w = t.heading;
    const vec2 g = vec2(xp - xm, zp - zm) / (2.0 * h);
    s.d2    = w * c.x;
    s.j2    = mat2(1.0) + mat2(w * g.x, w * g.y);
    s.turn2 = oceanShoreTurnOf(w, g);
    s.n2    = length(w + g);
    return s;
}

// The share of its height a cascade keeps where it is pressed together n times:
// its significant height at most kBendSteep of the length it has there.
const float kBendSteep = 0.16;
float oceanShoreStands(float n, float hs, float km) {
    return min(1.0, kBendSteep * 6.2831853 / max(n * hs * km, 1e-6));
}

// Everything the sea's readers take of the bend at a world xz: the long
// cascades' from the far window (differences over its cell), the chop's from
// the near one (over its own, finer cell).
OceanShoreBend oceanShoreBend(uint64_t addr, vec2 xz) {
    OceanShoreBend s = oceanShoreChopBend(addr, xz);
    vec3  dP, aT, pXp, pXm, pZp, pZm;
    vec2  w, wT;
    float h, hT;
    const float chopAmp = s.amp.z;
    oceanShoreBendAt(addr, xz, dP, s.amp, w, h);
    s.amp.z = chopAmp;
    oceanShoreBendAt(addr, xz + vec2(h, 0.0), pXp, aT, wT, hT);
    oceanShoreBendAt(addr, xz - vec2(h, 0.0), pXm, aT, wT, hT);
    oceanShoreBendAt(addr, xz + vec2(0.0, h), pZp, aT, wT, hT);
    oceanShoreBendAt(addr, xz - vec2(0.0, h), pZm, aT, wT, hT);
    s.on = any(notEqual(vec4(dP.xy, pXp.xy), vec4(0.0))) || any(notEqual(vec4(pXm.xy, pZp.xy), vec4(0.0))) ||
           any(notEqual(pZm.xy, vec2(0.0)));
    if (s.on) {
        const vec2 gx = (pXp.xy - pXm.xy) / (2.0 * h);// d dP_c / dx
        const vec2 gz = (pZp.xy - pZm.xy) / (2.0 * h);
        s.d    = vec4(w * dP.x, w * dP.y);
        s.j0   = mat2(1.0) + mat2(w * gx.x, w * gz.x);
        s.j1   = mat2(1.0) + mat2(w * gx.y, w * gz.y);
        s.turn = vec4(oceanShoreTurnOf(w, vec2(gx.x, gz.x)), oceanShoreTurnOf(w, vec2(gx.y, gz.y)));
        // A sea pressed together keeps no more height than its new length can stand.
        // (On the two sides of a gap between rocks the same wave is most of a length
        // apart: the water stood there as a block with sheer sides.)
        OceanShoreDepth b = OceanShoreDepth(addr);
        s.amp.x *= oceanShoreStands(length(w + vec2(gx.x, gz.x)), s.amp.x * b.hs.x, b.km.x);
        s.amp.y *= oceanShoreStands(length(w + vec2(gx.y, gz.y)), s.amp.y * b.hs.y, b.km.y);
    }
    return s;
}

// A cascade's vector turned with its crests.
vec2 oceanShoreTurn(vec2 cs, vec2 v) {
    return vec2(cs.x * v.x - cs.y * v.y, cs.y * v.x + cs.x * v.y);
}

// The three cascades' gains at a world xz (1, 1, 1 where no window has a
// depth, and with no buffer: addr 0), with the cascades' refraction factors
// amp (oceanShoreBend's, or oceanShoreBendAt's).
vec3 oceanShoreGainWith(uint64_t addr, vec2 xz, vec3 amp) {
    if (addr == 0ul) return vec3(1.0);
    OceanShoreDepth b = OceanShoreDepth(addr);
    const uint res = b.res;
    const vec3 a3 = amp;
    if (res == 0u) return a3;
    float wN, wF;
    const float dN = oceanShoreDepthIn(b, 0u, res, xz, wN);
    const float dF = oceanShoreDepthIn(b, 1u, res, xz, wF);
    if (wN <= 0.0 && wF <= 0.0) return a3;
    const vec4 hs = b.hs;
    const vec4 km = vec4(b.km, 0.0);
    const vec3 gF = wF > 0.0 ? mix(a3, oceanShoreGainAt(dF, hs, km, a3), wF) : a3;
    return wN > 0.0 ? mix(gF, oceanShoreGainAt(dN, hs, km, a3), wN) : gF;
}

// The water's depth at a world xz, the near window's over the far one's, and
// how much of it holds (0 where neither window has a depth).
float oceanShoreDepthAt(uint64_t addr, vec2 xz, out float wgt) {
    wgt = 0.0;
    if (addr == 0ul) return 0.0;
    OceanShoreDepth b = OceanShoreDepth(addr);
    const uint res = b.res;
    if (res == 0u) return 0.0;
    float wN, wF;
    const float dN = oceanShoreDepthIn(b, 0u, res, xz, wN);
    const float dF = oceanShoreDepthIn(b, 1u, res, xz, wF);
    wgt = max(wN, wF);
    if (wN <= 0.0) return dF;
    return wF > 0.0 ? mix(dF, dN, wN) : dN;
}

// The far window's depth alone at a world xz, and its weight: what the surf and
// the swash read, so the water's edge does not step as the finer near window
// moves with the camera.
float oceanShoreFarDepth(uint64_t addr, vec2 xz, out float wgt) {
    wgt = 0.0;
    if (addr == 0ul) return 0.0;
    OceanShoreDepth b = OceanShoreDepth(addr);
    if (b.res == 0u) return 0.0;
    return oceanShoreDepthIn(b, 1u, b.res, xz, wgt);
}
// THE SWASH, after the wash and its clock: how high the long waves have climbed the shore over each far texel (m over
// the rest level, before oceanShoreChurn), as shore_source.comp works it out every step: the last step's. 0 in open
// water and inland. (bilinear)
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer OceanShoreSwashTable {
    float v[];// the far window's at oceanShoreWetIndex()
};
OceanShoreSwashTable oceanShoreSwashTable(uint64_t addr, uint depthRes) {
    return OceanShoreSwashTable(addr + oceanShoreWetOffset(depthRes) + uint64_t(depthRes) * uint64_t(depthRes) * 40ul + 16ul);
}
float oceanShoreSwash(uint64_t addr, vec2 xz) {
    OceanShoreDepth b = OceanShoreDepth(addr);
    const int res = int(b.res);
    const OceanShoreWindow w = b.win[1];
    const vec2  f  = clamp((xz - vec2(w.originX, w.originZ)) / w.texel - 0.5, vec2(0.0), vec2(float(res) - 1.001));
    const ivec2 i0 = ivec2(f);
    const vec2  t  = f - vec2(i0);
    const uvec4 i  = oceanShoreWetQuad(oceanShoreWetOrigin(w), i0, res);
    OceanShoreSwashTable s = oceanShoreSwashTable(addr, b.res);
    return mix(mix(s.v[i.x], s.v[i.y], t.x), mix(s.v[i.z], s.v[i.w], t.x), t.y);
}

// THE SWASH. The depth limit takes the drawn waves down to nothing at the
// waterline, but a real waterline climbs the shore with each wave that arrives
// and drains back after it. So over the last decimetres of depth, and over the
// land beside them, the long cascades' height the limit took away (amp less
// the gain) is given back as a level: most of a crest runs up, less of a
// trough drains, on a small set-up of the mean level. water_displace.comp draws
// it, DisplacedMesh::sampleHeight mirrors it, shore_source.comp moves the foam
// with it.
const float kSwashUp    = 0.85;// the share of an incoming crest the waterline climbs
const float kSwashDown  = 0.45;// ... and of a trough it drains
const float kSwashSetup = 0.10;// the mean waterline stands this times the long waves' Hs higher
const float kSwashDeep0 = 0.45;// m: all of it over water shallower than this (and so all along a water's edge, where the far
                               // window's two-metre texels read up to that: with less it was lowest just there) ...
const float kSwashDeep1 = 1.00;// ... none over water deeper than this, or in a big sea
const float kSwashDeepHs = 0.6;// ... than this times the long waves' Hs (at most kSwashDeep2): it has further to climb
const float kSwashDeep2 = 2.50;// m
const float kSwashMost  = 1.8; // m: a crest is spent on its way in, so the biggest climb little more than this
float oceanSwashReach(float hsLong) { return clamp(kSwashDeepHs * hsLong, kSwashDeep1, kSwashDeep2); }
// The level is the mean of four taps this far either way: waves a few metres
// long would tilt it more steeply than a beach lies and leave pools up the
// sand, apart from the sea.
const float kSwashSpread = 2.5;// m
// The surf's crest is read a little less far apart (it is a few metres long in
// the last of the water): the mean of four taps too.
const float kSwashSurf = 1.5;// m
// eta: the long cascades' incoming height less what is still drawn of it (m),
// hsLong their significant height as they arrive from deep water.
float oceanSwashLevel(float eta, float hsLong, float depth) {
    const float k = max(0.1 * hsLong, 1e-3);
    const float share = mix(kSwashDown, kSwashUp, smoothstep(-k, k, eta));
    return (1.0 - smoothstep(kSwashDeep0, oceanSwashReach(hsLong), depth)) *
           (share * kSwashMost * tanh(eta / kSwashMost) + kSwashSetup * hsLong);
}

// ── THE SURF ─────────────────────────────────────────────────────────────
const float kSurfOn    = 1.5; // m: a long surf has taken over from here in ...
const float kSurfOff   = 4.5; // m: ... and is nothing over water deeper than this
const float kSurfOnK   = 0.6; // ... a short one's from k0 d = this ...
const float kSurfOffK  = 1.8; // ... and none over k0 d = this
const float kSurfShortK0 = 0.63;// rad/m: a surf shorter than this (10 m) is the near window's
const float kSurfGain  = 1.3; // its height against the long waves' significant height as they arrive (shoaled)
const float kSurfBreak = 0.75;// it breaks at this share of the depth
const float kSurfSkew  = 0.5; // the steep front (a of psi = phi + a (cos phi - 1))
const float kSurfDraw  = 0.45;// the water drawn toward the crest, a share of H
const float kSurfSteep = 0.12;// the steepest a surf stands: its height over its length here (Miche 1944: 0.142)
const float kSurfCalm  = 0.7; // the long cascades give way to the surf by this much
const float kSurfNone   = -1.0e7;// S where no beach is reached
const float kSurfInland = 5.0;   // cells: a surf's run-up is spent this far past the water's edge at rest

// On land the table holds the nearest water's S (the run-up over a low rock or a
// spit rises and falls with the water beside it) and how far inland the cell lies
// (cells, in eighths, to kSurfInland), as one number below 0; where two ways in meet
// (shore_refract.comp) how far the surf is spent instead (0..1, in 22 steps above that).
float oceanSurfLand(float S, float inland) { return -(8192.0 * floor(clamp(8.0 * inland, 1.0, 40.0) + 0.5) + min(S, 8191.0)); }
float oceanSurfSpent(float S, float spent) { return -(8192.0 * floor(41.5 + 22.0 * clamp(spent, 0.0, 1.0)) + min(S, 8191.0)); }
// (S, cells inland, spent) of a cell that has one
vec3 oceanSurfCell(float v) {
    if (v >= 0.0) return vec3(v, 0.0, 0.0);
    const float q = floor(-v / 8192.0);
    return vec3(-v - 8192.0 * q, q < 40.5 ? 0.125 * q : 0.0, q < 40.5 ? 0.0 : (q - 41.0) / 22.0);
}

struct OceanSurf {
    float eta;  // the surf's rise (m), held under the breaking limit
    float raw;  // ... before that: what the wave would stand (breaking)
    vec2  d;    // horizontal displacement (m)
    vec2  slope;// d eta / dx, dz
    float env;  // how far the surf has taken over (0..1)
};

float oceanSurfHash(ivec2 p) {
    uint h = uint(p.x) * 0x8da6b343u ^ uint(p.y) * 0xd8163841u;
    h ^= h >> 15; h *= 0x2c1b3c6du;
    h ^= h >> 12; h *= 0x297a2d39u;
    h ^= h >> 15;
    return float(h >> 8) * (1.0 / 16777216.0);
}
// Value noise over the plane in 0..1.
float oceanSurfNoise(vec2 p) {
    const ivec2 i = ivec2(floor(p));
    const vec2  f = p - vec2(i);
    const vec2  u = f * f * (3.0 - 2.0 * f);
    return mix(mix(oceanSurfHash(i), oceanSurfHash(i + ivec2(1, 0)), u.x),
               mix(oceanSurfHash(i + ivec2(0, 1)), oceanSurfHash(i + ivec2(1, 1)), u.x), u.y);
}

// What runs up a shore is churned water, not a sheet of glass: its level heaves by
// a third, in lumps a metre or so across that come and go with the waves, so its
// edge on a rock is never the ruled line a level surface makes there. A factor on
// the swash (DisplacedMesh::sampleHeight mirrors it).
float oceanShoreChurn(uint64_t addr, vec2 xz) {
    OceanShoreDepth b = OceanShoreDepth(addr);
    const vec2 a = 1.7 * vec2(cos(b.surfPhase), sin(b.surfPhase)), c = 7.0 * vec2(cos(b.surfSets), sin(b.surfSets));
    return 1.0 + 0.62 * (0.62 * oceanSurfNoise(xz / 1.35 + a + c) + 0.38 * oceanSurfNoise(xz / 0.55 - 1.9 * a + c.yx) - 0.5);
}

// S at a world xz and its gradient (bilinear over the cells that have one) in
// window k, with the window's weight (0 outside it or off any beach, and going to
// 0 as the run-up is spent inland).
float oceanSurfSIn(OceanShoreSurfTable t, OceanShoreWindow w, uint k, uint n, vec2 xz, float blend,
                   out vec2 grad, out float wgt) {
    grad = vec2(0.0);
    wgt  = 0.0;
    if (w.live < 0.5) return 0.0;
    const float fn = float(n);
    const vec2  uv = (xz - vec2(w.originX, w.originZ)) / (w.texel * fn);
    const vec2  e  = min(uv, 1.0 - uv);
    const float ww = smoothstep(0.0, blend, min(e.x, e.y));
    if (ww <= 0.0) return 0.0;
    const vec2  f  = clamp(uv * fn - 0.5, vec2(0.0), vec2(fn - 1.0));
    const uvec2 i0 = uvec2(min(floor(f), vec2(fn - 2.0)));
    const vec2  q  = f - vec2(i0);
    const uint  a  = (k * n + i0.y) * n + i0.x;
    vec4 v = vec4(t.s[a], t.s[a + 1u], t.s[a + n], t.s[a + n + 1u]);
    // A cell without one (no beach reached) takes its neighbours' mean.
    const vec4  has = vec4(greaterThan(v, vec4(0.5 * kSurfNone)));
    const float cnt = dot(has, vec4(1.0));
    if (cnt < 0.5) return 0.0;
    vec4 gone = vec4(0.0);// 0 all of it there .. 1 spent
    for (int c = 0; c < 4; ++c) {
        const vec3 s = has[c] > 0.5 ? oceanSurfCell(v[c]) : vec3(0.0, kSurfInland, 0.0);
        v[c]    = s.x;
        gone[c] = max(s.y / kSurfInland, s.z);
    }
    v   = mix(vec4(dot(v, has) / cnt), v, has);
    wgt = ww * (1.0 - smoothstep(0.0, 1.0, mix(mix(gone.x, gone.y, q.x), mix(gone.z, gone.w, q.x), q.y)));
    grad = vec2(mix(v.y - v.x, v.w - v.z, q.y), mix(v.z - v.x, v.w - v.y, q.x)) / w.texel;
    return mix(mix(v.x, v.y, q.x), mix(v.z, v.w, q.x), q.y);
}

// The surf's wave at a world xz over water `depth` deep (m), its height from
// the cascades' statistics and their factors `amp` there: what
// oceanSurfAt draws and oceanSurfFoam breaks, so the two keep step. env is 0
// where no beach is near, over deep water, and in a calm.
struct OceanSurfWave {
    float env;  // how far the surf has taken over (0..1)
    float Hraw; // the height it arrives with (m)
    float k0;   // rad/m, deep water
    float phi;  // its phase (rad): the crest at 0, mod 2 pi, rising with time
    vec2  gradS;// of S, toward the sea
};

OceanSurfWave oceanSurfWave(uint64_t addr, vec2 xz, vec3 amp, float depth) {
    OceanSurfWave o = OceanSurfWave(0.0, 0.0, 0.0, 0.0, vec2(0.0));
    if (addr == 0ul || depth >= kSurfOff) return o;
    OceanShoreDepth b = OceanShoreDepth(addr);
    const uint n = b.bendRes;
    if (n < 2u) return o;
    OceanShoreBendTable bt = oceanShoreBendTable(addr, b.res);
    OceanShoreSurfTable st = oceanShoreSurfTable(addr, b.res, n);
    const float k0 = st.k0;
    if (k0 <= 0.0) return o;
    const float off = min(kSurfOff, kSurfOffK / k0);
    if (depth >= off) return o;
    const float hin = length(b.hs.xyz * amp);
    if (hin < 0.02) return o;
    // A long surf is the far window's (oceanShoreBendAt says why); a short one
    // wants the near window's fine cells, and goes with the camera.
    const bool shortSurf = k0 > kSurfShortK0;
    if (shortSurf && bt.chop == 0u) return o;
    const uint wk = shortSurf ? 0u : 1u;
    vec2  gS;
    float live;
    const float S = oceanSurfSIn(st, bt.win[wk], wk, n, xz, 1.0 / 16.0, gS, live);
    if (shortSurf) live *= oceanShoreNearness(b, xz);
    if (live <= 0.0) return o;

    // (broken up along the crest over a few of its wavelengths)
    const float l0   = 6.2831853 / k0;
    const float n1   = oceanSurfNoise(xz / min(31.0, 2.5 * l0));
    const float n2   = oceanSurfNoise(xz / min(47.0, 4.0 * l0) + 7.3);
    const float sets = 0.8 + 0.2 * sin(b.surfSets + k0 * S / 6.3 + 5.0 * n2);
    o.env   = live * (1.0 - smoothstep(min(kSurfOn, kSurfOnK / k0), off, depth));
    // (and no higher than a wave its length can stand: where two ways in meet, in
    // a gap between rocks, S jumps from cell to cell, and the water stood in blocks)
    o.Hraw  = min(kSurfGain * hin * sets * (0.75 + 0.5 * n1), kSurfSteep * l0 / max(length(gS), 0.1));
    o.k0    = k0;
    o.phi   = b.surfPhase + k0 * S + 4.0 * (n2 - 0.5);
    o.gradS = gS;
    return o;
}

// The surf at a world xz over water `depth` deep (m).
OceanSurf oceanSurfAt(uint64_t addr, vec2 xz, vec3 amp, float depth) {
    OceanSurf o = OceanSurf(0.0, 0.0, vec2(0.0), vec2(0.0), 0.0);
    const OceanSurfWave w = oceanSurfWave(addr, xz, amp, depth);
    if (w.env <= 0.0) return o;
    const float H    = min(w.Hraw, kSurfBreak * depth);
    const float psi  = w.phi + kSurfSkew * (cos(w.phi) - 1.0);
    const float c    = 0.5 + 0.5 * cos(psi);
    const float f    = c * c * c - 0.3125;// (its mean over a wave taken off)
    o.env = w.env;
    o.eta = w.env * H * f;
    o.raw = w.env * w.Hraw * f;
    const float g2 = dot(w.gradS, w.gradS);
    if (g2 > 1e-6) {
        // (|grad S| is at least 1 on any water: where it is less the cell lies
        // between two shores, and pulled whole toward each the surface tore open)
        const vec2 shoreward = -w.gradS * (inversesqrt(g2) * smoothstep(0.3, 1.0, sqrt(g2)));
        o.d     = shoreward * (w.env * H * kSurfDraw * sin(psi));
        o.slope = (w.env * H * (-1.5 * c * c * sin(psi)) * (1.0 - kSurfSkew * sin(w.phi)) * w.k0) * w.gradS;
    }
    return o;
}

// A spot on land: the way to the water's edge nearest it (m), and how much of a
// run-up gets that far (1 at the edge .. 0 where it is spent). The water over land
// is the sea's at its edge, carried on: read from the waves that WOULD stand over the
// spot it rose and fell apart from the sea, and stood in patches up a dry beach.
// (0, 0, 1) over water, and where no beach is known.
vec3 oceanShoreEdge(uint64_t addr, vec2 xz) {
    if (addr == 0ul) return vec3(0.0, 0.0, 1.0);
    OceanShoreDepth b = OceanShoreDepth(addr);
    const uint n = b.bendRes;
    if (n < 2u) return vec3(0.0, 0.0, 1.0);
    const OceanShoreWindow w = oceanShoreBendTable(addr, b.res).win[1];
    OceanShoreSurfTable    t = oceanShoreSurfTable(addr, b.res, n);
    if (w.live < 0.5 || t.k0 <= 0.0) return vec3(0.0, 0.0, 1.0);
    const float fn = float(n);
    const vec2  f0 = (xz - vec2(w.originX, w.originZ)) / w.texel - 0.5;
    if (any(lessThan(f0, vec2(0.0))) || any(greaterThanEqual(f0, vec2(fn - 1.0)))) return vec3(0.0, 0.0, 1.0);
    const uvec2 i0 = uvec2(min(floor(f0), vec2(fn - 2.0)));
    const vec2  q  = f0 - vec2(i0);
    const uint  a  = (n + i0.y) * n + i0.x;
    const vec4  v  = vec4(t.s[a], t.s[a + 1u], t.s[a + n], t.s[a + n + 1u]);
    vec4 d;
    float known = 0.0;
    for (int c = 0; c < 4; ++c) {
        const bool has = v[c] > 0.5 * kSurfNone;
        d[c] = has ? oceanSurfCell(v[c]).y : kSurfInland;
        known += has ? 1.0 : 0.0;
    }
    const float in_ = mix(mix(d.x, d.y, q.x), mix(d.z, d.w, q.x), q.y);
    if (known < 0.5 || in_ <= 0.0) return vec3(0.0, 0.0, 1.0);
    const vec2  g = vec2(mix(d.y - d.x, d.w - d.z, q.y), mix(d.z - d.x, d.w - d.y, q.x));// 1 a cell, up the land
    const float l = length(g);
    return vec3(g * (-in_ * w.texel * smoothstep(0.2, 0.7, l) / max(l, 1e-3)), 1.0 - smoothstep(0.0, kSurfInland, in_));
}

// What of the surf runs up at a world xz (m): its crest as it stands in 0.35 m of
// water, over a step of kSwashSurf either way.
float oceanSurfRunup(uint64_t addr, vec2 xz, vec3 amp) {
    return 0.25 * (oceanSurfAt(addr, xz + vec2(kSwashSurf, 0.0), amp, 0.35).raw + oceanSurfAt(addr, xz - vec2(kSwashSurf, 0.0), amp, 0.35).raw +
                   oceanSurfAt(addr, xz + vec2(0.0, kSwashSurf), amp, 0.35).raw + oceanSurfAt(addr, xz - vec2(0.0, kSwashSurf), amp, 0.35).raw);
}

// How far a spot is a beach the surf takes, wherever the camera is. A short
// surf is drawn near the camera only (oceanSurfWave), but what outlives the
// frame (shore_source.comp's foam) must not follow it: a far beach would be
// stamped like a wall, and show it when the camera arrives. From the far
// window's solve; until there is one, any water shallow enough.
float oceanSurfBeach(uint64_t addr, vec2 xz, float depth) {
    if (addr == 0ul || depth >= kSurfOff) return 0.0;
    OceanShoreDepth b = OceanShoreDepth(addr);
    const uint  n       = b.bendRes;
    const float shallow = 1.0 - smoothstep(kSurfOn, kSurfOff, depth);
    if (n < 2u) return shallow;
    OceanShoreBendTable bt = oceanShoreBendTable(addr, b.res);
    OceanShoreSurfTable st = oceanShoreSurfTable(addr, b.res, n);
    const float k0 = st.k0;
    if (k0 <= 0.0 || bt.win[1].live < 0.5) return shallow;
    vec2  gS;
    float wgt;
    oceanSurfSIn(st, bt.win[1], 1u, n, xz, 1.0 / 16.0, gS, wgt);
    return wgt * (1.0 - smoothstep(min(kSurfOn, kSurfOnK / k0), min(kSurfOff, kSurfOffK / k0), depth));
}

// THE SURF'S FOAM, drawn from the wave itself, so it comes and goes with each
// crest: a ragged bright front where the crest has broken, the wash behind it
// thinning into lace as it ages. `a` is the share
// of a wave's period since the front passed.
struct OceanSurfFoam {
    float cover;// coverage 0..1 (what the foam photo is cut at)
    float fresh;// how new: the breaking front's white
    float env;  // how far the surf has taken over (0..1)
    float lip;  // how much white the waterline's edge gets: less for a small wave
};

const float kFoamFront  = 0.45;// rad: the front runs this far ahead of the crest, down its face
const float kFoamRoller = 0.22;// of a period: the thick white behind the front thins over this ...
const float kFoamLace   = 0.45;// ... and the lace it leaves over this

OceanSurfFoam oceanSurfFoam(uint64_t addr, vec2 xz, vec3 amp, float depth) {
    OceanSurfFoam o = OceanSurfFoam(0.0, 0.0, 0.0, 0.0);
    const OceanSurfWave w = oceanSurfWave(addr, xz, amp, depth);
    if (w.env <= 0.0) return o;
    o.env = w.env;
    o.lip = clamp(w.Hraw / 0.4, 0.3, 1.0);
    // Broken where the crest stands past what the depth holds, and every
    // shallower point after it (the bore runs on).
    const float broke = smoothstep(0.5, 0.75, w.Hraw / (kSurfBreak * max(depth, 0.05)));
    if (broke <= 0.0) return o;
    // A ragged front: the crest line broken up over ten metres, three and one. Never by more than about half of
    // each of those, whatever the wave's length: a front one swell in a hundred metres long came seconds early
    // where the noise was high, and white blobs stood up in clear water ahead of it.
    const float k      = w.k0 * max(length(w.gradS), 0.1);// rad/m, here
    const float ragged = min(1.1, 5.0 * k) * (oceanSurfNoise(xz / 11.0 + 31.7) - 0.5) +
                         min(0.8, 1.4 * k) * (oceanSurfNoise(xz / 3.1 + 5.1) - 0.5) +
                         min(0.45, 0.5 * k) * (oceanSurfNoise(xz / 1.15 + 17.3) - 0.5);
    const float a      = fract((w.phi + kFoamFront + ragged) / 6.2831853);
    const float roller = max(exp(-a / kFoamRoller), smoothstep(0.975, 1.0, a));
    // (the lace left behind lies in patches, not an even net)
    const float lace   = exp(-a / kFoamLace) * (0.25 + 1.25 * oceanSurfNoise(xz / 4.5 + 11.0));
    // (a wavelet makes little white: only its lip at the water's edge)
    const float white  = broke * min(1.0, 1.5 * w.env) * smoothstep(0.05, 0.3, w.Hraw);
    o.cover = white * max(roller, 0.42 * lace);
    o.fresh = white * roller;
    return o;
}

#endif// THREEPP_OCEAN_SHORE_DEPTH_GLSL
