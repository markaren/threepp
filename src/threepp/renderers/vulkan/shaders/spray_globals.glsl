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
    vec4  envRow[3];// world -> environment map; .w of the first its intensity, of the second its roughest level
    vec4  sky[2]; // written here (spray_light): the sky's mean light from above and from all round
    uint64_t state, sources, weights, density, sigma, light, keysA, keysB, hist, ring, fieldPos, fieldPrev, attrs;
};

#endif
