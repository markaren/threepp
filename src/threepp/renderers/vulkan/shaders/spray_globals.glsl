// The spray's per-frame block (SprayGpuGlobals in SpraySolver.hpp, field for field) and the buffers it names: read by
// the solver's passes (spray_common.glsl) and, for the sky's light, by the sprites (particlefield_billboard.vert).
#ifndef THREEPP_SPRAY_GLOBALS_GLSL
#define THREEPP_SPRAY_GLOBALS_GLSL

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer SprayVec4  { vec4  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  buffer SprayUint  { uint  v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  buffer SprayFloat { float v[]; };

// ParticleField::Spray::Source, resolved for one frame (SprayGpuSource in SpraySolver.hpp).
struct SpraySource {
    vec4 a0, a1; // the line's first end a frame ago and now; a0.w its thickness (m), a1.w its first parcel this frame
    vec4 b0, b1; // its other end; b0.w its parcels this frame, b1.w each one's water (m^2)
    vec4 va, vb; // the throw at each end (m/s); va.w its spread (a share of the speed), vb.w a scale on the drops
    vec4 jets;   // x how ragged (0..1), y the jets' width (m), z its stream, w a scale on the life
};
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer SpraySources { SpraySource v[]; };

// ParticleField::Spray::Panel (SprayGpuPanel in SpraySolver.hpp): in the sources' buffer, after the most there can be.
struct SprayPanel { vec4 centre, u, v, velocity; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer SprayPanels { SprayPanel v[]; };
const uint kSprayPanelsAt = 512u * 112u;// kSprayMaxSources * sizeof(SprayGpuSource)

// A point or spot light (SprayGpuLamp in SpraySolver.hpp): in the sources' buffer, after the most panels there can be.
struct SprayLamp {
    vec4 at;    // xyz its place, w its range (m; 0: no end)
    vec4 colour;// rgb its colour times its intensity, w how it falls off (the power of the distance)
    vec4 toward;// xyz a spot's way, w 1 for a spot, 0 for a point
    vec4 cone;  // x, y the cosines of a spot's outer and inner angle, z the spray's forward lobe (BillboardRepr::litPhaseG)
};
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer SprayLamps { SprayLamp v[]; };
const uint kSprayLampsAt = kSprayPanelsAt + 16u * 64u;// kSprayMaxPanels * sizeof(SprayGpuPanel)

const uint kSprayWindow = 256u;// texels a side of the crests' map: 16 x 16 blocks of 16 x 16

// SprayGpuGlobals in SpraySolver.hpp, field for field.
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer SprayGlobals {
    vec4  clock;  // x the step (s), y the time (s, wrapped: the air's), z a scale on the crests' drops, w gravity (m/s^2, down)
    uvec4 pool;   // x slots, y the sources' parcels this frame, z the crests' at most, w the frame's stream
    vec4  wind;   // xyz at 10 m (m/s, world), w the sea's roughness length (m)
    vec4  air;    // x gusts (a share of the wind), y turbulence (a share), z its length (m), w how a dense sheet shelters itself
    vec4  drops;  // x a sheet's lumps (mm), y the drops' median (mm), z their spread (ln), w the break-up's time (s)
    vec4  puff;   // x a parcel's first radius (m), y mist's growth (m/s), z big drops' growth (m/s), w how far fine spray is drawn out
    vec4  life;   // x mean (s), y jitter (a share), z the share of it that fades, w the smallest a sprite is drawn (px)
    vec4  gridLo; // xyz the light grid's lowest corner, w 1 / voxel (1/m)
    vec4  gridWas;// xyz that corner a frame ago, w 1 when the grid held a frame
    uvec4 gridN;  // xyz voxels, w all of them
    vec4  eye;    // xyz, w pixels a radian
    vec4  fwd;    // xyz the view's direction, w ln(far / near) of the depth order
    vec4  sun;    // xyz toward it
    vec4  crest;  // x parcels a second from a m^2 that breaks in full, y each one's water (m^2), z lift (m/s), w the crests' speed (m/s)
    vec4  window; // xy the middle of the crests' map (rest coordinates), z its side (m), w the range of full detail (m)
    vec4  seaAt;  // xyz the ocean's place; w the height of still water where there is no ocean (world)
    vec4  sea0;   // x, y the tiles of cascades 0 and 1 (m), z the wave scale, w the crests' sharpness
    vec4  sea1;   // x, y their bound harmonics' wavenumber, z the J under which a crest breaks, w 1 / its ramp
    vec4  sea2;   // x cascade 1's level for the fold, y the highest water over its rest (m), zw the wind's direction (xz)
    uvec4 sea3;   // x the cascades' mask, y hulls, z 1 = there is an ocean, w panels
    vec4  hull[24];
    vec4  envRow[3];// world -> environment map; .w of the first its intensity, of the second its roughest level, of the third the lamps
    vec4  sky[2]; // written here (spray_light): the sky's mean light from above and from all round
    uint64_t state, sources, weights, density, sigma, light, keysA, keysB, hist, ring, fieldPos, fieldPrev, attrs;
    uint64_t lampGrid; // a voxel's light of the lamps, two sprayPack: once scattered, many times (spray_light). 0: no lamps
    uint64_t lampLight;// a parcel's, as it leaves toward the eye, one sprayPack (spray_publish)
    uint64_t shoreSea; // the ocean's OceanShoreDepth (spray_sea.glsl, spray_shore.glsl). 0: no shore
    vec4     shore;    // x parcels a second from a metre of rock struck by water that stands 1 m, y each one's water (m^2),
                       // z how many times as high as that it is thrown, w the range of full detail (m)
    vec4     shoreMore;// x a scale on its drops, y the parcels a frame each window throws at most, z a parcel's first radius (m)
};

// What a parcel sends on of a light, for the sun (particlefield_billboard.vert) and the lamps (spray_lamps.glsl) alike.
// Once scattered, of two lobes p1 (forward) and p2: a quarter of them is a sphere's worth; with more a thin veil glowed
// the light's own colour where it stands behind the lens, and read as dust.
float sprayOnce(float p1, float p2) { return 0.17 * p1 + 0.09 * p2; }
// Many times scattered, in a dense sheet: as much as the foam on the water beside it gets, whose lumps lie about level,
// of a light that stands `up` (the sine of its height). Given all of a low sun, as a wall that faces it, spray was beige
// beside white foam.
float sprayLie(float up) { return max(0.30 + 0.62 * up, 0.12); }

// A colour as three 9-bit shares of one power of two (the layout of VK_FORMAT_E5B9G9R9_UFLOAT_PACK32).
uint sprayPack(vec3 c) {
    c = clamp(c, vec3(0.0), vec3(65408.0));
    const float most = max(c.r, max(c.g, c.b));
    if (!(most > 1e-7)) return 0u;
    int e = clamp(int(floor(log2(most))), -16, 15) + 16;
    float step = exp2(float(e - 24));
    if (floor(most / step + 0.5) > 511.0) {
        step *= 2.0;
        ++e;
    }
    const uvec3 m = min(uvec3(floor(c / step + 0.5)), uvec3(511u));
    return m.r | (m.g << 9u) | (m.b << 18u) | (uint(min(e, 31)) << 27u);
}
vec3 sprayUnpack(uint v) {
    return vec3(v & 511u, (v >> 9u) & 511u, (v >> 18u) & 511u) * exp2(float(v >> 27u) - 24.0);
}

#endif
