// Shared by every liquid_*.comp: the particle liquid solver behind a
// ParticleField's GridLiquid (include/threepp/objects/ParticleField.hpp,
// src/.../LiquidGrid.cpp).
//
// APIC (Jiang et al. 2015) on a staggered grid. The water is particles, each
// with its velocity and the velocity's gradient across it (one vec3 per
// component); a step carries their momentum to the faces of the grid (P2G),
// adds gravity, makes the faces divergence-free with the cells that hold no
// particle as air at zero pressure, and reads the new velocity and its gradient
// back to the particles (G2P), which then move.
//
// NO DESCRIPTOR SETS: every array is a buffer reached by its device address, all
// of them named by one block of globals (`Globals`, LiquidGpuGlobals in
// LiquidGrid.hpp) whose own address is the one thing the push constants carry
// besides the dispatch's few integers.
//
// THE GRID is gRes cells per axis over [box, box + gRes * h], cubes of side h.
// "Cell coordinates" put cell i's centre at i + 0.5. The velocity lives on the
// faces: texel t of a velocity buffer, (res + 1)^3 of them, holds .x = u on the
// x face at the min side of cell t (cell coordinates (t.x, t.y + 0.5, t.z + 0.5)),
// .y = v on its min y face, .z = w on its min z face, and .w the faces that hold
// a velocity (bit 0 x, 1 y, 2 z; a float with a small integer in it). The six
// sides of the box are walls: the faces on them hold no flow.
//
// THE P2G SUMS are integers (fixed point, kFixed per unit), added with integer
// atomics: their order does not change the total, so the same state always
// makes the same step. Each step sorts the live particles by block of kBin^3
// cells (liquid_bin.comp), and P2G and the surface's splat run a workgroup a
// block: its particles add into the block's sums in shared memory, the block
// into the grid's once, the same integers in fewer global atomics.
//
//   accum     int[8] per face texel: weight x, y, z, the particles in the cell
//             (when the texel is a cell), momentum x, y, z, and the particles'
//             trilinear weight at the cell's centre (its density: 8 at rest)
//   vel0/1    vec4 per face texel (above), a ping-pong pair
//   pressure  float per cell (warm-started from the last step; air is 0)
//   cells     uint per cell: 0 air, 1 water, 2 solid
//   solid     vec4 per cell: xyz the solid's velocity, w 1 where a solid covers it
//   surfAcc   int[4] per cell centre: the surface kernel's weight, and the
//             weight times the particle's offset from the centre (x, y, z)
//   surface   float per cell centre: signed distance to the water, m (< 0 inside)
//
// THE WHITEWATER (liquid_white_*.comp, liquid_scan.comp):
//   whiteState  two vec4 per whitewater slot: position + kind (0 free, 1 spray,
//               2 foam, 3 bubble, 4 new this frame), velocity + life left (s)
//   whiteCount  uint per water particle: how many it makes this frame
//   whiteOffset uint per water particle: where its first one goes, within its block
//   whiteBlocks uint: [0] the ring's next slot, [1] this frame's first slot,
//               [2] this frame's total, then one per block of 1024 water
//               particles: its sum, then (after the scan) its offset
//   fieldPos / fieldPrev  the FIELD's positions and previous positions (ParticleField's
//               own buffers): xyz, w the drawn radius (< 0 a free slot)
//
// THE OCEAN (GridLiquid::Ocean): sides of the box may be OPEN, part of a sea the
// host describes each frame by its surface over the box (oceanHeights: gx x gz
// heights now, then the frame before) and its motion (the dominant wave's
// orbital velocity, decaying with depth, plus a current). Beyond an open side
// lies the sea: its cells are water under its surface at the sea's hydrostatic
// pressure and air above it, so the water flows in or out through an open side
// as its level stands below or above the sea's there (and cannot drift), a
// particle that leaves through one is freed, and in a band
// along each open side the water is drawn toward the sea: its velocity
// relaxed toward the sea's, the water the sea does not have above its surface
// freed, the water it does have below topped up (liquid_ocean_*.comp, with a
// free list made by a prefix sum over the dead slots, so the same frames give
// the same particles in the same slots).
//
// A particle is five vec4: position (w < 0: dead, never seeded or emitted
// into a solid), velocity, and the three rows of its affine velocity (c_x,
// c_y, c_z: the gradient of each velocity component, 1/s).

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

const float kFixed = 65536.0;

struct LCollider {// SmokeGpuCollider: a capsule
    vec4 a;  // xyz end A (world), w radius
    vec4 b;  // xyz end B
    vec4 vel;// xyz surface velocity (m/s)
};
struct LBox {// SmokeGpuBox: an axis-aligned block
    vec4 lo;
    vec4 hi;
    vec4 vel;
};
struct LFill {// water at the start: whole cells of the grid
    ivec4 lo;// xyz first cell, w the first particle it seeds
    ivec4 n; // xyz cells per axis, w the particles it seeds (8 per cell)
    vec4  vel;
};
struct LSource {// a ball that pours water
    vec4 posRadius;
    vec4 vel;
};
struct LVessel {// a solid of revolution about its axis: its profile swept round it, thickened
    vec4 pos; // xyz the foot of its axis (world), w half its wall's thickness
    vec4 vel; // xyz its velocity, w its first profile point (vesselPts)
    vec4 info;// x its profile points, y the widest radius its wall reaches, z w the heights it spans (above its foot)
    vec4 rot; // its turn from upright about its foot, a quaternion (xyz, w)
    vec4 spin;// xyz its angular velocity (rad/s, world, about its foot)
};
struct LBody {// GridLiquid::Body: a closed mesh, and the lattice its distance is built on (liquid_body.comp)
    vec4  lo;  // xyz the lattice's world minimum, w its voxel's side (m)
    ivec4 n;   // xyz voxels per axis (x fastest, then y), w its first voxel in bodyKey, bodyWind and bodyField
    uvec4 mesh;// x its first vertex in bodyNow and bodyWas, y its vertices, z its first triangle in bodyTri, w its triangles
    vec4  vel; // xyz its mean velocity (m/s; posed rigidly, its move's velocity besides its turn), w the band its
               // distance is made out to (m)
    vec4  spin;// xyz its angular velocity (rad/s, world; zero: it does not turn), w 1: posed rigidly (bodyPosed)
    vec4  pivot;// xyz a point on its axis at the frame's time
    vec4  rigid;  // one the water moves (Body::mass): x its mass (0: the host poses it), y the stand-in for the water it
                  // drags, z that water's share of its inertia, w its slot in bodyState
    vec4  inertia;// xyz its moments of inertia along its own axes
    vec4  boxLo;  // xyz its vertices' bounds round its centre of mass, in its own frame
    vec4  boxHi;
    vec4  carry;  // x its carrier's index + 1 (0: none; Body::carrier), y its grip
    vec4  dragged;// one the water moves: x the stand-in mass its carried bodies add, yzw the inertia they add
    vec4  keepLo; // one the water moves: xyz the box (world) it stays in besides the tank (Body::keepWithin)
    vec4  keepHi;
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Globals {
    ivec4    res; // xyz cells per axis
    vec4     box; // xyz world minimum, w the cell size h (m)
    vec4     phys;// xyz gravity (m/s^2), w dt (s)
    vec4     misc;// x speed cap (m/s), y the pressure solve's over-relaxation, z the surface kernel's radius
                  // (cells), w the particle radius the surface keeps (cells)
    vec4     head;// x capsules, y boxes, z fills, w sources
    vec4     corr;// x the share of a cell's excess density the pressure solve pushes out per step, y the share of
                  // each velocity a step keeps (GridLiquid::damping; 1: all of it)
    vec4     white0;// x trapped-air rate (1/s), y crest rate (1/s), z most new per particle a frame, w capacity
    vec4     white1;// x, y the vorticity window (1/s); z, w the curvature window (1/m)
    vec4     white2;// x, y the speed window (m/s); z foam lifetime (s); w this frame's dt (s)
    vec4     white3;// x spray, y foam, z bubble radius (m); w a bubble's buoyancy (times gravity)
    vec4     white4;// x a bubble's drag toward the water (1/s), y the air's drag on spray (1/s), z 1: bubbles in the mesh
    vec4     ocean0;// x the open sides (bits: 1 x-, 2 x+, 4 z-, 8 z+, 16 the bottom), y the band (cells),
                    // z the still water's level (world y), w the dominant wavenumber (rad/m)
    vec4     ocean1;// x, y the dominant wave's direction (x, z); z its angular frequency (rad/s); w the frame's dt
                    // (s), over which the surface rose from the heights before to the heights now
    vec4     ocean2;// xyz a steady current (m/s)
    vec4     ocean3;// x, y the surface's points along x and z (its corners are the box's x-z corners)
    uint64_t particles;
    uint64_t accum;
    uint64_t vel0;
    uint64_t vel1;
    uint64_t pressure;
    uint64_t divergence;
    uint64_t cells;
    uint64_t solid;
    uint64_t surfAcc;
    uint64_t surface;
    uint64_t whiteState;
    uint64_t whiteCount;
    uint64_t whiteOffset;
    uint64_t whiteBlocks;
    uint64_t fieldPos;
    uint64_t fieldPrev;
    uint64_t oceanHeights;
    uint64_t freeList;  // uint per slot: the free slots in order, from the scan of the dead ones
    uint64_t deadBlocks;// that scan's blocks ([2] its total: how many slots are free)
    uint64_t cellNeed;  // uint per cell: the particles the band tops it up with
    uint64_t needOffset;
    uint64_t needBlocks;
    uint64_t bandStats;// uint[4]: [0] this frame's target (8 a cell under the sea's surface, x16), [1] the band's bias
                       // (float bits: particles a cell it tops up with beyond the sea's, from the volume's error)
    uint64_t densityQ;  // float per cell: the density's potential (m^2; liquid_pressure.comp, pc.n 1; 0 off water)
    LCollider col[64]; // kLiquidMaxColliders
    LBox      boxes[128];// kLiquidMaxBoxes
    LFill     fills[16]; // kLiquidMaxFills
    LSource   src[16];   // kLiquidMaxSources
    // The surface as a mesh (liquid_mc_*.comp; zero when the field has none): the triangle table (int[256][16]), the
    // triangles each cube makes and their scan, the mesh's positions and normals (float x 3 a vertex, 3 vertices a
    // triangle) and the host's ring the count goes back through.
    uint64_t mcTri;
    uint64_t mcCount;
    uint64_t mcOffset;
    uint64_t mcBlocks;
    uint64_t meshVtx;
    uint64_t meshNrm;
    uint64_t meshRing;
    uint64_t densityRhs;// float per cell: its source, minus the share of the cell's excess density a step undoes
    uvec4    mesh;// x the mesh's capacity (triangles), y 1 when its slots may hold anything (the first frame into
                  // its buffers, or after one without the mesh), z the ring's slot
    // The live particles sorted by block of kBin^3 cells (liquid_bin.comp), for P2G and the surface's splat; and
    // the water cells of each colour, listed for the pressure's sweeps (liquid_diverge.comp).
    uint64_t binCount; // uint per block: its live particles
    uint64_t binOffset;// their scan within its run of 1024 blocks (liquid_scan.comp)
    uint64_t binBlocks;// the scan's blocks: [2] the live particles, [4 + k] run k's offset
    uint64_t binRank;  // uvec2 per particle slot: its block and its place among the block's (x ~0: not live)
    uint64_t binSorted;// uint per live particle: the particles' slots, block by block
    uint64_t pList;    // two uvec4 per cell: the water cells, the red from 0 and the black from res.x * res.y * res.z,
                       // each its index, its six neighbours' kinds (2 bits each), its air's pressure and weight, then
                       // its six faces' shares open (unorm16 pairs; liquid_diverge.comp, liquid_pressure.comp)
    uint64_t pArgs;    // uint[16]: [0..2] the red sweep's dispatch, [4..6] the black's, [8] red cells, [9] black cells
    uint64_t curvature;// float per cell: the surface's curvature (1/m, liquid_curvature.comp), with surface tension
    uvec4    bins;     // xyz blocks per axis, w all of them
    LVessel  vessels[4];   // kLiquidMaxVessels
    vec4     vesselPts[32];// the vessels' profile points (radius, height), two a row (kLiquidMaxVesselPoints)
    vec4     head2;        // x vessels, y surface tension over the water's density (m^3/s^2; 0: none)
    // THE ACTIVE BLOCKS (liquid_blocks.comp): the grid in blocks of 8 x 4 x 4 cells (faces, cubes), and the ones near
    // the water each step, listed; the grid's passes run one workgroup a listed block (gridThread). A block that
    // leaves the list is put back to air, so a pass that reads past the list's edge reads what the whole grid would
    // hold there.
    uint64_t blockFlags;// uint per block: 1 while it holds the water's state (listed, or not yet put back to air)
    uint64_t blockList; // uint per block: the listed blocks
    uint64_t resetList; // uint per block: the blocks put back to air this step
    uint64_t blockArgs; // uint[8]: [0..2] the listed blocks' dispatch, [3] their count; [4..6], [7] the put-back ones'
    uint64_t surfTmp;   // float per cell: the surface's scratch (its distance's and its smoothing's rounds)
    uint64_t mcPhiCache;// float per cell: the distance the mesh's cubes cut (mcPhiOf at corner c + 1), once a frame
    uint64_t blockAir;  // uint per block: 1 while it may hold air (liquid_grid.comp; 1 for one off the list)
    uint64_t blockBand; // uint per block: where the step's surface is made (liquid_surface_band.comp)
    uvec4    blocks;    // xyz blocks per axis, w 1: the grid's passes run on the list (0: on every block)
    // THE BODIES (GridLiquid::Body, liquid_body.comp): each one's mesh and lattice, their vertices now and the frame
    // before, their triangles, and over the lattices' voxels the nearest triangle, the surface's crossings and the field
    // the solids are read from.
    LBody    bodies[4];// kLiquidMaxBodies
    uint64_t bodyNow;  // vec4 per vertex: where the frame's pose puts it (xyz, world)
    uint64_t bodyWas;  // vec4 per vertex: where the last frame that stepped put it (bodyNow's on a start)
    uint64_t bodyTri;  // uint per corner, three a triangle, into its body's own vertices
    uint64_t bodyKey;  // uint per voxel: the nearest triangle within the band (its distance's 12 bits over its 20)
    uint64_t bodyWind; // int per voxel: the surface's crossings of the voxel's column just above it, out minus in
    uint64_t bodyField;// vec4 per voxel: x the signed distance (m, within the band), yzw the surface's velocity there
                       // (for a body the water moves, built in its own frame: its outward normal there)
    uint64_t bodyState;// 10 vec4 per body the water moves: its centre of mass, its turn (a quaternion), its velocity and
                       // angular velocity, its last acceleration and angular acceleration, the step's push (impulse,
                       // w the step) and its torque (angular impulse)
    uint64_t solidNode;// float per grid node (a cell's min corner, numbered as the faces): the solids' signed
                       // distance there (liquid_solid.comp), each face's share left open from it (faceOpen)
    vec4     head3;    // x bodies, y the frame's dt the bodies move over from bodyWas to bodyNow (s; 0: still)
    vec4     bubbler[2];// Whitewater::Bubbler: xyz its middle, w its radius; x each water particle's bubbles a second in it
};

layout(buffer_reference, std430, buffer_reference_align = 16) buffer Vec4Buf { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer UVec4Buf { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer UVec2Buf { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer IntBuf { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer UintBuf { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer FloatBuf { float v[]; };

layout(push_constant, std430) uniform Pc {
    uint64_t globals;
    uint64_t a0, a1, a2;// a pass's own buffers (a prefix sum: its input, its offsets, its blocks)
    uint     count; // the particle slots in use (a prefix sum: its elements)
    uint     parity;// the velocity buffer read (0 = vel0), the colour of a pressure sweep, a fill's or a source's index
    uint     base;  // the first particle a seed or an emission writes
    uint     n;     // how many it writes
    uint     serial;// the step's serial (an emission's random stream)
    uint     stepT; // float bits: the step's time from the frame's (s, <= 0; the middle of the step): where a moving
                    // vessel stands in it
} pc;

// The globals every pass wants, read once (setup()).
Globals G;
ivec3   gRes;
vec3    gBox;
float   gH;
vec3    gGravity;
float   gDt;
bool    gSolids;
uint    gOpen;// the open sides (ocean0.x)
float   gStepT;// the step's time from the frame's (pc.stepT): where a moving vessel stands in it

void setup() {
    G        = Globals(pc.globals);
    gRes     = G.res.xyz;
    gBox     = G.box.xyz;
    gH       = G.box.w;
    gGravity = G.phys.xyz;
    gDt      = G.phys.w;
    gSolids  = G.head.x + G.head.y + G.head2.x + G.head3.x > 0.5;
    gOpen    = uint(G.ocean0.x + 0.5);
    gStepT   = uintBitsToFloat(pc.stepT);
}

int  cellIdx(ivec3 c) { return c.x + gRes.x * (c.y + gRes.y * c.z); }
const ivec3 kGridBlock = ivec3(8, 4, 4);// cells a side of the grid's blocks (the active blocks)
// The block of cell (or face) c, as the active blocks number them.
uint gridBlockIdx(ivec3 c) {
    const uvec3 b = uvec3(c / kGridBlock);
    return b.x + G.blocks.x * (b.y + G.blocks.y * b.z);
}
// The cell (face, cube) a grid pass's thread takes: its place in the grid, or with the active blocks (G.blocks.w)
// its place in its workgroup's listed block.
ivec3 gridThread() {
    if (G.blocks.w == 0u) return ivec3(gl_GlobalInvocationID);
    // The dispatch is two-dimensional (liquid_blocks.comp pc.n 3); a workgroup past the list's end takes a place
    // outside the grid, which every pass's own bounds turn away.
    const uint i = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    if (i >= UintBuf(G.blockArgs).v[3]) return ivec3(1 << 24);
    const uint  b = UintBuf(G.blockList).v[i];
    const uvec3 n = G.blocks.xyz;
    return ivec3(int(b % n.x), int((b / n.x) % n.y), int(b / (n.x * n.y))) * ivec3(8, 4, 4) + ivec3(gl_LocalInvocationID);
}
int  faceIdx(ivec3 c) { return c.x + (gRes.x + 1) * (c.y + (gRes.y + 1) * c.z); }
bool inCells(ivec3 c) { return all(greaterThanEqual(c, ivec3(0))) && all(lessThan(c, gRes)); }
bool inFaces(ivec3 c) { return all(greaterThanEqual(c, ivec3(0))) && all(lessThanEqual(c, gRes)); }

// Does texel c hold a face on `axis` (0..res along it, 0..res-1 across it)?
bool faceExists(int axis, ivec3 c) {
    ivec3 lim = gRes;
    lim[axis] += 1;
    return all(greaterThanEqual(c, ivec3(0))) && all(lessThan(c, lim));
}

ivec3 unitAxis(int axis) {
    ivec3 e = ivec3(0);
    e[axis] = 1;
    return e;
}

vec3 worldOfCell(ivec3 c) { return gBox + (vec3(c) + 0.5) * gH; }

// Vessel point j (its radius, its height above the vessel's foot).
vec2 vesselPoint(int j) {
    const vec4 r = G.vesselPts[j >> 1];
    return (j & 1) == 0 ? r.xy : r.zw;
}

// Vessel i's wall, at world point w: the signed distance (negative in the wall), or a lower bound of it once that is
// beyond `far` (its bounding cylinder).
// A moving vessel at the step's time (gStepT, back from the frame's pose): its foot moved back by its velocity and its
// turn by its spin, which LiquidGrid sets to take it from the last frame's pose to this one (at the frame's start it
// stands where the last frame left it), so its wall moves through a frame's steps instead of jumping once a frame (a
// carafe tipped at a radian a second moves its base a few cells a frame). World point w in its own frame: upright,
// its foot at the origin.
vec3 quatRotate(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
vec4 quatMul(vec4 a, vec4 b) { return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }
vec3 vesselFoot(LVessel V) { return V.pos.xyz + V.vel.xyz * gStepT; }
vec3 vesselLocal(LVessel V, vec3 w) {
    vec3        q = w - vesselFoot(V);
    const float s = length(V.spin.xyz);
    if (s > 0.0 && gStepT != 0.0) {
        const vec3  k = V.spin.xyz / s;
        const float a = -s * gStepT;// back by the turn since the frame's pose (gStepT <= 0: forward)
        q             = q * cos(a) + cross(k, q) * sin(a) + k * dot(k, q) * (1.0 - cos(a));
    }
    return quatRotate(vec4(-V.rot.xyz, V.rot.w), q);
}
// The velocity of a vessel's wall at world point w: its own and its spin's about its foot.
vec3 vesselVelocity(LVessel V, vec3 w) { return V.vel.xyz + cross(V.spin.xyz, w - vesselFoot(V)); }

float vesselSdf(int i, vec3 w, float far) {
    const LVessel V = G.vessels[i];
    const vec3    q = vesselLocal(V, w);
    const vec2    p = vec2(length(q.xz), q.y);// a solid of revolution: its distance is its profile's, in that plane
    const float   b = max(p.x - V.info.y, max(V.info.z - p.y, p.y - V.info.w));
    if (b > far) return b;
    const int first = int(V.vel.w + 0.5), n = int(V.info.x + 0.5);
    float     d     = n == 1 ? length(p - vesselPoint(first)) : 1e9;
    for (int k = 0; k + 1 < n; ++k) {
        const vec2  a  = vesselPoint(first + k), ab = vesselPoint(first + k + 1) - a;
        const float t  = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
        d              = min(d, length(p - a - ab * t));
    }
    return d - V.pos.w;
}

// Does world point w lie inside vessel i: within the outline its profile and its axis close (below its rim), and
// out of its wall?
bool inVessel(int i, vec3 w) {
    const LVessel V     = G.vessels[i];
    const int     first = int(V.vel.w + 0.5), n = int(V.info.x + 0.5);
    if (n < 2) return false;
    const vec3 q   = vesselLocal(V, w);
    const vec2 p   = vec2(length(q.xz), q.y);
    const vec2 top = vec2(0.0, vesselPoint(first + n - 1).y);// on the axis at the rim's height
    bool       inside = false;
    for (int k = 0; k <= n; ++k) {// the outline: the profile, then to the axis at the rim, then down to the start
        const vec2 a = k < n ? vesselPoint(first + k) : top;
        const vec2 b = k + 1 < n ? vesselPoint(first + k + 1) : (k + 1 == n ? top : vesselPoint(first));
        if ((a.y > p.y) != (b.y > p.y) && p.x < a.x + (b.x - a.x) * (p.y - a.y) / (b.y - a.y)) inside = !inside;
    }
    return inside && vesselSdf(i, w, 1e9) > 0.0;
}

// A body's vertex k (its own numbering) at the step's time: back from the frame's pose to where the last frame that
// stepped left it (gStepT, like a vessel's foot), along the straight line between them. A body that turns goes back
// round its axis by its turn since then, and along the straight line only by what of the last pose that turn leaves
// out (the axis moved, a bend), so the two ends are the poses either way: a propeller turned a third of a turn a
// frame keeps its blades' length through the frame, which straight lines would halve midway.
vec3 bodyTurned(LBody B, vec3 r, float t) {// r turned by the body's spin over time t (Rodrigues; t < 0: back)
    const float s = length(B.spin.xyz), a = s * t;
    const vec3  k = B.spin.xyz / s;
    return r * cos(a) + cross(k, r) * sin(a) + k * (dot(k, r) * (1.0 - cos(a)));
}
// A body the water moves (Body::mass) is where its state puts it (bodyState, liquid_body.comp's pass 4), bodyNow
// holding its vertices in its own frame, round its centre of mass.
bool bodyFree(LBody B) { return B.rigid.x > 0.0; }
uint bodySlot(LBody B) { return 10u * uint(B.rigid.w + 0.5); }
// One the host poses that moved rigidly over the frame (LiquidGrid's plan checks its vertices) is built like one the
// water moves, once a frame in its own frame: its vertices round its pivot as the frame poses them. At the step's time
// it stands turned back round its pivot by its spin and moved back along its velocity (B.vel).
bool bodyPosed(LBody B) { return B.spin.w > 0.5; }
// One carried by a body the water moves (Body::carrier) is posed in that body's frame, and rides where its state puts
// it: its carrier's slot in bodyState.
bool bodyCarried(LBody B) { return B.carry.x > 0.5; }
uint carrierSlot(LBody B) { return 10u * uint(B.carry.x - 0.5); }
vec3 bodyLocalVertex(LBody B, uint k) { return Vec4Buf(G.bodyNow).v[B.mesh.x + k].xyz; }
vec3 bodyVertex(LBody B, uint k) {
    if (bodyFree(B)) {
        Vec4Buf S = Vec4Buf(G.bodyState);
        return S.v[bodySlot(B)].xyz + quatRotate(S.v[bodySlot(B) + 1u], bodyLocalVertex(B, k));
    }
    const uint  i   = B.mesh.x + k;
    const vec3  now = Vec4Buf(G.bodyNow).v[i].xyz;
    const float fdt = G.head3.y;
    if (fdt <= 0.0) return now;
    const vec3 was = Vec4Buf(G.bodyWas).v[i].xyz;
    if (dot(B.spin.xyz, B.spin.xyz) <= 0.0) return now + (now - was) * (gStepT / fdt);
    const vec3 r   = now - B.pivot.xyz;
    const vec3 off = was - B.pivot.xyz - bodyTurned(B, r, -fdt);// what of the last pose the turn leaves out
    return B.pivot.xyz + bodyTurned(B, r, gStepT) - off * (gStepT / fdt);
}
// The part of vertex k's velocity its body's turn gives it (zero for a body that does not turn).
vec3 bodyVertexTurn(LBody B, uint k) {
    if (bodyFree(B)) {
        Vec4Buf S = Vec4Buf(G.bodyState);
        const uint s = bodySlot(B);
        return cross(S.v[s + 3u].xyz, quatRotate(S.v[s + 1u], bodyLocalVertex(B, k)));
    }
    if (G.head3.y <= 0.0 || dot(B.spin.xyz, B.spin.xyz) <= 0.0) return vec3(0.0);
    return cross(B.spin.xyz, bodyTurned(B, Vec4Buf(G.bodyNow).v[B.mesh.x + k].xyz - B.pivot.xyz, gStepT));
}

// Body i's signed distance at world point w, trilinear over its lattice's voxel centres (beyond the lattice, the band
// plus the way to the lattice: a lower bound, as far as any solid's reader looks), and its surface's velocity there.
// One the water moves is looked up in its own frame, where its lattice is built, and its surface moves by its state:
// its velocity, and its turn along the surface's normal there (as a turning body's: liquid_body.comp's pass 2).
// `full` is its surface's whole velocity there, its turn's along the surface too (a rigid one's: one the water moves
// or one posed rigidly; any other's as `vel`), for its grip on the water (liquid_g2p.comp).
float bodySdfFull(int i, vec3 w, out vec3 vel, out vec3 full) {
    const LBody B     = G.bodies[i];
    const bool  free  = bodyFree(B);
    const bool  posed = !free && bodyPosed(B);
    const bool  spins = dot(B.spin.xyz, B.spin.xyz) > 0.0;
    vec3        p     = w, x0 = vec3(0.0), v0 = vec3(0.0), w0 = vec3(0.0);
    vec4        q0    = vec4(0.0, 0.0, 0.0, 1.0);
    // A carried body is looked up in its carrier's frame (`u`, posed there), and rides with it.
    const bool carried = bodyCarried(B);
    vec3       u = w, cx = vec3(0.0), cv = vec3(0.0), cw = vec3(0.0);
    vec4       cq = vec4(0.0, 0.0, 0.0, 1.0);
    if (carried) {
        Vec4Buf    S = Vec4Buf(G.bodyState);
        const uint c = carrierSlot(B);
        cx           = S.v[c].xyz;
        cq           = S.v[c + 1u];
        cv           = S.v[c + 2u].xyz;
        cw           = S.v[c + 3u].xyz;
        u            = quatRotate(vec4(-cq.xyz, cq.w), w - cx);
    }
    if (free) {
        Vec4Buf S    = Vec4Buf(G.bodyState);
        const uint s = bodySlot(B);
        x0           = S.v[s].xyz;
        q0           = S.v[s + 1u];
        v0           = S.v[s + 2u].xyz;
        w0           = S.v[s + 3u].xyz;
        p            = quatRotate(vec4(-q0.xyz, q0.w), w - x0);
    } else if (posed) {
        x0 = B.pivot.xyz + B.vel.xyz * gStepT;
        v0 = B.vel.xyz;
        p  = spins ? bodyTurned(B, u - x0, -gStepT) : u - x0;
    }
    const vec3 hi     = B.lo.xyz + vec3(B.n.xyz) * B.lo.w;
    const vec3 beyond = max(max(B.lo.xyz - p, p - hi), vec3(0.0));
    vel               = free || posed ? v0 : B.vel.xyz;
    full              = vel;
    const vec3 ride   = carried ? cv + cross(cw, w - cx) : vec3(0.0);// the carrier's velocity at w
    if (beyond.x + beyond.y + beyond.z > 0.0) {
        if (carried) full = vel = ride + quatRotate(cq, vel);
        return B.vel.w + length(beyond);
    }
    const vec3  q  = clamp((p - B.lo.xyz) / B.lo.w - 0.5, vec3(0.0), vec3(B.n.xyz - 1));
    const ivec3 b0 = min(ivec3(floor(q)), max(B.n.xyz - 2, ivec3(0)));
    const vec3  f  = q - vec3(b0);
    Vec4Buf     F  = Vec4Buf(G.bodyField);
    vec4        s  = vec4(0.0);
    for (int k = 0; k < 8; ++k) {
        const ivec3 o  = ivec3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        const vec3  wv = mix(1.0 - f, f, vec3(o));
        const ivec3 c  = min(b0 + o, B.n.xyz - 1);
        s += wv.x * wv.y * wv.z * F.v[B.n.w + c.x + B.n.x * (c.y + B.n.y * c.z)];
    }
    if (free) {
        const vec3  n = quatRotate(q0, s.yzw);
        const float l = length(n);
        vel           = v0 + (l > 1e-6 ? dot(cross(w0, w - x0), n / l) * (n / l) : vec3(0.0));
        full          = v0 + cross(w0, w - x0);
    } else if (posed) {
        vel  = v0 + (spins ? bodyTurned(B, s.yzw, gStepT) : s.yzw);
        full = v0 + (spins ? cross(B.spin.xyz, u - x0) : vec3(0.0));
    } else {
        vel  = s.yzw;
        full = vel;
    }
    if (carried) {
        vel  = ride + quatRotate(cq, vel);
        full = ride + quatRotate(cq, full);
    }
    return s.x;
}
float bodySdf(int i, vec3 w, out vec3 vel) {
    vec3 full;
    return bodySdfFull(i, w, vel, full);
}

// Signed distance to the nearest solid (negative inside) and that solid's surface velocity. `grip`: a body's
// (GridLiquid::Body) its surface's whole velocity there and w 1 (bodySdfFull), any other solid's velocity and w 0.
float solidSdfGrip(vec3 w, out vec3 vel, out vec4 grip) {
    float best = 1e9;
    vel        = vec3(0.0);
    grip       = vec4(0.0);
    const int n = int(G.head.x);
    for (int i = 0; i < n; ++i) {
        const vec3  a  = G.col[i].a.xyz;
        const vec3  ab = G.col[i].b.xyz - a;
        const float h  = clamp(dot(w - a, ab) / max(dot(ab, ab), 1e-8), 0.0, 1.0);
        const float d  = length(w - (a + ab * h)) - G.col[i].a.w;
        if (d < best) {
            best = d;
            vel  = G.col[i].vel.xyz;
            grip = vec4(vel, 0.0);
        }
    }
    const int nb = int(G.head.y);
    for (int i = 0; i < nb; ++i) {
        const vec3  c = 0.5 * (G.boxes[i].lo.xyz + G.boxes[i].hi.xyz);
        const vec3  h = 0.5 * (G.boxes[i].hi.xyz - G.boxes[i].lo.xyz);
        const vec3  q = abs(w - c) - h;
        const float d = length(max(q, vec3(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
        if (d < best) {
            best = d;
            vel  = G.boxes[i].vel.xyz;
            grip = vec4(vel, 0.0);
        }
    }
    const int nv = int(G.head2.x);
    for (int i = 0; i < nv; ++i) {
        const float d = vesselSdf(i, w, best);
        if (d < best) {
            best = d;
            vel  = vesselVelocity(G.vessels[i], w);
            grip = vec4(vel, 0.0);
        }
    }
    const int nbo = int(G.head3.x);
    for (int i = 0; i < nbo; ++i) {
        vec3        bv, bf;
        const float d = bodySdfFull(i, w, bv, bf);
        if (d < best) {
            best = d;
            vel  = bv;
            grip = vec4(bf, 1.0);
        }
    }
    return best;
}
float solidSdf(vec3 w, out vec3 vel) {
    vec4 grip;
    return solidSdfGrip(w, vel, grip);
}

// The outward normal of the solids at w, by central differences of their distance.
vec3 solidNormal(vec3 w) {
    const float e = 0.25 * gH;
    vec3        sv;
    const vec3  g = vec3(solidSdf(w + vec3(e, 0, 0), sv) - solidSdf(w - vec3(e, 0, 0), sv),
                         solidSdf(w + vec3(0, e, 0), sv) - solidSdf(w - vec3(0, e, 0), sv),
                         solidSdf(w + vec3(0, 0, e), sv) - solidSdf(w - vec3(0, 0, e), sv));
    const float l = length(g);
    return l > 1e-12 ? g / l : vec3(0.0, 1.0, 0.0);
}

// Does a solid reach the cell (liquid_solid.comp's mask: within half a cell of its centre)? `vel` is what the solid
// does there.
bool solidCell(ivec3 c, out vec3 vel) {
    vel = vec3(0.0);
    if (!gSolids || !inCells(c)) return false;
    const vec4 m = Vec4Buf(G.solid).v[cellIdx(c)];
    vel          = m.xyz;
    return m.w > 0.0;
}

// Is the cell the solid's: one reaches it, no particle is in it (the step's P2G count), and its centre is inside the
// solid or the open cell beside it (the neighbour the solid leaves most room in) has water in it? A cell with water in
// it is the water's, so the water against a solid is always in cells the solve sees (kept out of the solid's cells, it
// piled up beside them and the density correction threw it up the wall: a glass went on boiling after the pour). An
// empty one under the water is the solid's, not air: the particles keep off the wall, and as air at zero pressure
// under the water it drew the water round it in (jets along a glass's base, 30 particles a cell). An empty one with
// air beside it is air: as the solid's, the cells along a glass's wall above the water were solid under a drop in the
// one next to them and held it up the glass. Valid from P2G on, in the step's grid passes.
bool solidEmpty(ivec3 c, out vec3 vel) {
    IntBuf A = IntBuf(G.accum);
    if (!solidCell(c, vel) || A.v[faceIdx(c) * 8 + 3] != 0) return false;
    Vec4Buf M = Vec4Buf(G.solid);
    if (M.v[cellIdx(c)].w > 0.5) return true;
    float best = 2.0;
    ivec3 open = c;
    for (int k = 0; k < 6; ++k) {
        ivec3 q = c;
        q[k >> 1] += (k & 1) == 0 ? 1 : -1;
        if (!inCells(q)) continue;
        const float w = M.v[cellIdx(q)].w;
        if (w < best) {
            best = w;
            open = q;
        }
    }
    return open != c && A.v[faceIdx(open) * 8 + 3] != 0;
}

// The share of cell ci the solids leave open (1 without solids): a cell a wall reaches holds that share of 8
// particles at rest.
float openShare(int ci) { return gSolids ? 1.0 - Vec4Buf(G.solid).v[ci].w : 1.0; }

// Is the cell the solid's in the step's kinds (liquid_grid.comp)? For the passes after the steps (the surface).
bool solidKind(ivec3 c) { return gSolids && inCells(c) && UintBuf(G.cells).v[cellIdx(c)] == 2u; }

// ── the sea round the box (GridLiquid::Ocean) ───────────────────────────────

// Is the box's side across `axis` at its min (maxSide false) or max end open to the sea? The top never is.
bool sideOpen(int axis, bool maxSide) {
    if (axis == 1) return !maxSide && (gOpen & 16u) != 0u;
    const uint bit = axis == 0 ? (maxSide ? 2u : 1u) : (maxSide ? 8u : 4u);
    return (gOpen & bit) != 0u;
}

// The sea's surface (world y) over a world x-z point: bilinear over the host's grid. `before` reads the frame
// before's.
float oceanHeight(vec2 xz, bool before) {
    FloatBuf    H  = FloatBuf(G.oceanHeights);
    const int   gx = int(G.ocean3.x + 0.5), gz = int(G.ocean3.y + 0.5);
    const vec2  q  = clamp((xz - gBox.xz) / (vec2(gRes.xz) * gH) * vec2(gx - 1, gz - 1), vec2(0.0), vec2(gx - 1, gz - 1));
    const ivec2 b  = min(ivec2(floor(q)), ivec2(max(gx - 2, 0), max(gz - 2, 0)));
    const vec2  f  = q - vec2(b);
    const int   o  = before ? gx * gz : 0;
    const int   i  = o + b.x + gx * b.y;
    const int   dx = gx > 1 ? 1 : 0, dz = gz > 1 ? gx : 0;
    return mix(mix(H.v[i], H.v[i + dx], f.x), mix(H.v[i + dz], H.v[i + dx + dz], f.x), f.y);
}

// The sea's water velocity at world point w: the dominant wave's orbit (horizontal in phase with the surface's
// height over the still level, vertical the surface's own rise), decaying as exp(k depth) under the surface, plus
// the current.
vec3 oceanVelocity(vec3 w) {
    const float eta = oceanHeight(w.xz, false);
    const float dt  = G.ocean1.w;
    const float ws  = dt > 0.0 ? (eta - oceanHeight(w.xz, true)) / dt : 0.0;
    const float f   = exp(min(G.ocean0.w * (w.y - eta), 0.0));
    const vec2  uh  = G.ocean1.z * (eta - G.ocean0.z) * G.ocean1.xy;
    return vec3(uh.x * f, ws * f, uh.y * f) + G.ocean2.xyz;
}

// How many cells from the nearest open side world point w lies (1e9 when no side is open).
float bandDistance(vec3 w) {
    const vec3 lo = (w - gBox) / gH, hi = vec3(gRes) - lo;
    float      d  = 1e9;
    if ((gOpen & 1u) != 0u) d = min(d, lo.x);
    if ((gOpen & 2u) != 0u) d = min(d, hi.x);
    if ((gOpen & 4u) != 0u) d = min(d, lo.z);
    if ((gOpen & 8u) != 0u) d = min(d, hi.z);
    if ((gOpen & 16u) != 0u) d = min(d, lo.y);
    return d;
}

// The share of the sea's velocity the water at w is drawn to: 1 at an open side, 0 from the band's inner edge on.
float bandWeight(vec3 w) { return 1.0 - smoothstep(0.0, max(G.ocean0.y, 1e-3), bandDistance(w)); }

// Does world point w lie within one and a half bands of an open SIDE (the bottom not counted)? The water there is
// the sea's more than the box's own: the band's pull on it is no splash, so it makes no whitewater, and the
// whitewater that drifts into it fades (the box's surface is drawn to the sea's there, under the ocean's margin).
bool nearOpenSide(vec3 w) {
    if ((gOpen & 15u) == 0u) return false;
    const vec3 lo = (w - gBox) / gH, hi = vec3(gRes) - lo;
    float      d  = 1e9;
    if ((gOpen & 1u) != 0u) d = min(d, lo.x);
    if ((gOpen & 2u) != 0u) d = min(d, hi.x);
    if ((gOpen & 4u) != 0u) d = min(d, lo.z);
    if ((gOpen & 8u) != 0u) d = min(d, hi.z);
    return d < 1.5 * G.ocean0.y;
}

// The face's centre, in world space.
vec3 worldOfFace(int axis, ivec3 c) {
    vec3 p = vec3(c) + 0.5;
    p[axis] -= 0.5;
    return gBox + p * gH;
}

// Does cell q, outside the grid, lie beyond an open side (the sea) rather than a closed one (a wall)? A cell beyond
// two sides is the sea's only if both are open. Never below the box: an open bottom is the sea's moving floor
// (solidFace), not its pressure.
bool seaCell(ivec3 q) {
    if (gOpen == 0u || q.y < 0) return false;
    for (int a = 0; a < 3; ++a) {
        if (q[a] < 0 && !sideOpen(a, false)) return false;
        if (q[a] >= gRes[a] && !sideOpen(a, true)) return false;
    }
    return true;
}

// The sea's pressure in cell q beyond an open side, in the solve's units (the pressure times dt over the water's
// density): hydrostatic under the sea's surface (over the nearest point of the box's footprint), 0 above it.
float seaPressure(ivec3 q) {
    const vec3  w   = gBox + (vec3(q) + 0.5) * gH;
    const vec2  xz  = clamp(w.xz, gBox.xz, gBox.xz + vec2(gRes.xz) * gH);
    const float eta = oceanHeight(xz, false);
    return max(eta - w.y, 0.0) * gDt * max(-gGravity.y, 0.0);
}

// Is the sea's cell q (beyond an open side) water?
bool seaWater(ivec3 q) {
    const vec3 w  = gBox + (vec3(q) + 0.5) * gH;
    const vec2 xz = clamp(w.xz, gBox.xz, gBox.xz + vec2(gRes.xz) * gH);
    return w.y < oceanHeight(xz, false);
}

// Is face `axis` of texel c a wall's (a closed side of the box) or a solid's (a solid's cell, solidEmpty, on one side
// and the water's or the air's on the other)? `vel` is then the velocity the face holds: 0 on a closed side, the
// solid's along the axis on a solid's. A face between two solid cells is neither (solidInterior): it holds no
// velocity until the extrapolation gives it the water's, so water slides along a solid (a glass's wall) instead of
// dragging on the solid's own velocity in the half cell next to it. A face on an open side is the water's, between the
// box and the sea; an open BOTTOM moves with the sea (its vertical orbital velocity there): in deep water the column
// under the box breathes with the waves over it, which a floor at the sea's hydrostatic pressure (or a wall) would not
// let a shallow box do: its long waves would run slow.
bool solidFace(int axis, ivec3 c, out float vel) {
    vel = 0.0;
    if (c[axis] == 0 || c[axis] == gRes[axis]) {
        if (gOpen != 0u && sideOpen(axis, c[axis] != 0)) {
            if (axis != 1) return false;
            vel = oceanVelocity(worldOfFace(axis, c)).y;
        }
        return true;
    }
    vec3       sa, sb;
    const bool a = solidEmpty(c - unitAxis(axis), sa);
    const bool b = solidEmpty(c, sb);
    if (a == b) return false;
    vel = (a ? sa : sb)[axis];
    return true;
}

// Does face `axis` of texel c lie between two solid cells (solidFace above)?
bool solidInterior(int axis, ivec3 c) {
    vec3 s;
    return c[axis] > 0 && c[axis] < gRes[axis] && solidEmpty(c - unitAxis(axis), s) && solidEmpty(c, s);
}

// THE CUT CELLS (Batty, Bertails and Bridson 2007): the share of face `axis` of texel c the solids leave open, from
// their distance at its four corners (solidNode), bilinear over the face and taken at 4 x 4 points, each shut from an
// eighth of a cell inside the solid to open an eighth outside, so the share moves smoothly as a solid moves through
// the face. 1 with no solid near its corners. A face between two cells the water or the air holds carries the water's
// velocity over its open share and the solid's over the rest (liquid_diverge.comp), and weighs its neighbour in the
// solve by that share (liquid_pressure.comp): a blade moving through cells the water holds pushes it as it goes, not
// a cell at a time. A face against a solid's own cell (solidFace) is shut, as before.
float faceOpen(int axis, ivec3 c) {
    if (!gSolids) return 1.0;
    FloatBuf    N   = FloatBuf(G.solidNode);
    const ivec3 u   = unitAxis(axis == 0 ? 1 : 0), v = unitAxis(axis == 2 ? 1 : 2);
    const float p00 = N.v[faceIdx(c)], p10 = N.v[faceIdx(c + u)], p01 = N.v[faceIdx(c + v)], p11 = N.v[faceIdx(c + u + v)];
    const float q   = 0.25 * gH;// the points' spacing
    if (min(min(p00, p10), min(p01, p11)) >= 0.5 * q) return 1.0;
    if (max(max(p00, p10), max(p01, p11)) <= -0.5 * q) return 0.0;
    float shut = 0.0;
    for (int j = 0; j < 4; ++j) {
        const float t = (float(j) + 0.5) * 0.25, pa = mix(p00, p01, t), pb = mix(p10, p11, t);
        for (int i = 0; i < 4; ++i) shut += clamp(0.5 - mix(pa, pb, (float(i) + 0.5) * 0.25) / q, 0.0, 1.0);
    }
    return 1.0 - shut / 16.0;
}
// The solids' velocity across face `axis` of texel c, its shut share's: the mean of the two cells' beside it (the
// mask's, liquid_solid.comp).
float faceSolid(int axis, ivec3 c) {
    Vec4Buf     M  = Vec4Buf(G.solid);
    const ivec3 b  = c - unitAxis(axis);
    const float vb = inCells(b) ? M.v[cellIdx(b)][axis] : 0.0, vt = inCells(c) ? M.v[cellIdx(c)][axis] : 0.0;
    return 0.5 * (vb + vt);
}

// A stateless random stream: three uniforms in [0, 1) from three integers.
vec3 hash3(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return vec3(v & uvec3(0x00ffffffu)) / float(0x01000000);
}

// Particle i's five vec4.
int pBase(uint i) { return int(i) * 5; }

// ── The particles by block (liquid_bin.comp) ─────────────────────────────────
const int kBin = 4;// cells a block's side

// The cell a particle at world point x counts in (P2G's), and its block.
ivec3 particleCell(vec3 x) { return clamp(ivec3(floor((x - gBox) / gH)), ivec3(0), gRes - 1); }
uint  blockIdx(ivec3 b) { return uint(b.x) + G.bins.x * (uint(b.y) + G.bins.y * uint(b.z)); }
// Where block b's particles start in binSorted.
uint binStart(uint b) { return UintBuf(G.binOffset).v[b] + UintBuf(G.binBlocks).v[4u + b / 1024u]; }

// THE FREE SURFACE BETWEEN CELLS (Enright, Nguyen, Gibou and Fedkiw 2003): how far the surface lies from water cell
// waterCell's centre toward air cell airCell's, a share of the cell, from the step's surface (its distance at the two
// centres, linear between them). The air's pressure holds there, not at the air cell's centre: the pressure solve's
// stencil takes that neighbour by 1 / theta, and the projection the face's gradient over theta cells. Put at the air
// cell's centre, as before, a ripple lower than a cell (every ripple left in a glass of water after a pour) moved no
// pressure, so gravity never pulled it back: the water did not ring and damp out, its particles' bumps drifted, and
// the levelled surface settled like cream. At least kThetaMin (the stencil's weight at most 1 / kThetaMin); a water
// cell its distance calls outside the water is a sliver of it (kThetaMin), an air cell the distance calls inside
// takes the air at its centre (1). Without surface tension there is no surface for the step (it is made only for
// the curvature), and the air is at its cell's centre.
const float kThetaMin = 0.1;
float surfaceTheta(int waterCell, int airCell) {
    if (G.head2.y <= 0.0) return 1.0;
    FloatBuf    S  = FloatBuf(G.surface);
    const float pw = S.v[waterCell], pa = S.v[airCell];
    if (pa <= 0.0) return 1.0;
    if (pw >= 0.0) return kThetaMin;
    return clamp(pw / (pw - pa), kThetaMin, 1.0);
}

// The pressure (the solve's units: times dt over the water's density) an air cell `airCell` stands at beside the water
// cell `waterCell`: the air's zero, or with surface tension sigma times the surface's curvature between them (the
// pressure just inside the surface: a drop's 2 sigma / r), times the share of the cell to the surface (surfaceTheta):
// the solve and the projection take the face's gradient over that share, and the jump's own pull is then sigma kappa
// over a whole cell, the stiffness the capillary step (LiquidGrid::plan) holds stable. Over the share alone, a sliver
// of water at a thin stream's edge (a tenth of a cell) took its curvature's noise ten times over, a step 30 times past
// its stable one, and the stream shed a mist of single particles that ran down the glass's outside and gathered round
// its foot. Still water has no curvature: its settle (the share) is unchanged.
float airPressure(int waterCell, int airCell) {
    if (G.head2.y <= 0.0) return 0.0;
    FloatBuf K = FloatBuf(G.curvature);
    return G.head2.y * gDt * 0.5 * (K.v[waterCell] + K.v[airCell]) * surfaceTheta(waterCell, airCell);
}

// A cell-centred scalar (the surface) anywhere, `xc` in cell coordinates: trilinear over the centres, clamped.
float sampleCells(FloatBuf b, vec3 xc) {
    const vec3  q  = clamp(xc - 0.5, vec3(0.0), vec3(gRes - 1));
    const ivec3 b0 = min(ivec3(floor(q)), max(gRes - 2, ivec3(0)));
    const vec3  f  = q - vec3(b0);
    float       s  = 0.0;
    for (int k = 0; k < 8; ++k) {
        const ivec3 o  = ivec3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        const vec3  wv = mix(1.0 - f, f, vec3(o));
        s += wv.x * wv.y * wv.z * b.v[cellIdx(min(b0 + o, gRes - 1))];
    }
    return s;
}

// The water's velocity anywhere, `xc` in cell coordinates: each component trilinear over its own faces, clamped.
vec3 sampleFaces(Vec4Buf V, vec3 xc) {
    vec3 v = vec3(0.0);
    for (int a = 0; a < 3; ++a) {
        ivec3 lim = gRes;
        lim[a] += 1;
        vec3 q = xc - 0.5;
        q[a] += 0.5;
        q             = clamp(q, vec3(0.0), vec3(lim - 1));
        const ivec3 b = min(ivec3(floor(q)), max(lim - 2, ivec3(0)));
        const vec3  f = q - vec3(b);
        for (int k = 0; k < 8; ++k) {
            const ivec3 o  = ivec3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
            const vec3  wv = mix(1.0 - f, f, vec3(o));
            v[a] += wv.x * wv.y * wv.z * V.v[faceIdx(b + o)][a];
        }
    }
    return v;
}

// ── The surface as a mesh (liquid_mc_*.comp) ─────────────────────────────────
// Marching cubes over the surface's signed distance on the cell centres with a layer of air round the grid, so the
// mesh closes against the walls and the water is inside it. Corner p (0 .. res + 1 a axis) is cell p - 1, or the
// air; cube q (0 .. res) spans corners q and q + 1; a corner is inside where the distance is below zero.

const ivec3 kMcCorner[8] = ivec3[](ivec3(0, 0, 0), ivec3(1, 0, 0), ivec3(1, 1, 0), ivec3(0, 1, 0),
                                   ivec3(0, 0, 1), ivec3(1, 0, 1), ivec3(1, 1, 1), ivec3(0, 1, 1));

// Against a solid the water's mesh is the water's own surface carried across to the solid: within a cell and a half of
// a solid the distance is read a cell and a half out from the solid along its normal, so the water meets the solid at
// the height it has there, smooth. Next to the solid the particles' surface is no guide: they keep a skin off it, their
// surface rounds off short of it, and the cells there are the solid's or the water's by whether a particle is in them
// (read there, or forced wet a cell at a time, the water's edge took the cells' stairs and stood up a glass in beads).
// It is cut a quarter of a cell inside the solid, the way a liquid is modelled to touch its vessel: a renderer that
// knows which medium a ray is in (the path tracer's media) finds the glass's own face between glass and water, and no
// air (cut deeper, the water's side inside the glass caught grazing light in specks). The cut is rounded into the
// surface over three quarters of a cell (a smooth maximum): a sharp one, sampled a cell at a time, met a glass's wall
// in a saw-tooth line. Under the surface (the water read more than half a cell deep) the cut alone is the water's
// side. Water thinner than the reach against a solid is not drawn there.
float mcPhiOf(ivec3 p) {
    const ivec3 c = p - 1;
    if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, gRes))) return G.misc.z * gH;
    FloatBuf S   = FloatBuf(G.surface);
    float    phi = S.v[cellIdx(c)];
    if (gSolids) {
        const vec3  w = worldOfCell(c);
        vec3        sv;
        const float d     = solidSdf(w, sv);
        const float reach = 1.5 * gH;
        if (d < reach) {
            const vec3 q = w + solidNormal(w) * (reach - d);
            float       a = sampleCells(S, (q - gBox) / gH);
            a += 4.0 * min(a + 0.5 * gH, 0.0);
            const float b = -(d + 0.25 * gH);
            const float k = max(0.75 * gH - abs(a - b), 0.0) / (0.75 * gH);
            phi           = max(a, b) + 0.1875 * gH * k * k;
        }
    }
    return phi;
}

// mcPhiOf as liquid_mc_count.comp (pc.n 1) left it at the corner's cell this frame (a cell away from the water,
// put back to air, the far air's distance).
float mcPhi(ivec3 p) {
    const ivec3 c = p - 1;
    if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, gRes))) return G.misc.z * gH;
    return FloatBuf(G.mcPhiCache).v[cellIdx(c)];
}

int mcCubeIdx(ivec3 q) {
    const ivec3 n = gRes + 1;
    return q.x + n.x * (q.y + n.y * q.z);
}

// Corner p's world position.
vec3 mcCornerPos(ivec3 p) { return gBox + (vec3(p) - 0.5) * gH; }

// Vertex `v` of the mesh: its position and normal.
void mcWrite(uint v, vec3 pos, vec3 nrm) {
    FloatBuf P = FloatBuf(G.meshVtx);
    FloatBuf N = FloatBuf(G.meshNrm);
    P.v[3u * v] = pos.x;
    P.v[3u * v + 1u] = pos.y;
    P.v[3u * v + 2u] = pos.z;
    N.v[3u * v] = nrm.x;
    N.v[3u * v + 1u] = nrm.y;
    N.v[3u * v + 2u] = nrm.z;
}
