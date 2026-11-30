// The clustered-light grid as the shaders see it: the ClusterLight record
// (GpuClusterLight in VulkanGpuLayouts.hpp, scalar layout, 68 bytes), the
// grid's shape and its exponential Z ladder, and the cell lookup for a
// screen uv at a view distance. One declaration for cluster_build (which
// fills the grid), the deferred shade, froxel_inject and particle_light
// (which read it), and for probe_update and path_trace, which read the
// records alone; until 2026-10-10 each carried its own copy under a
// "KEEP IN SYNC" plea. The two buffers (bindings 48, 49) stay with each
// shader: the builder writes the grid, the readers declare it readonly.
//
// The Z slices are a FIXED exponential ladder over view-space distance
// [kClusterZMin, kClusterZMax] (camera-independent, no near/far plumbing):
// slice 0 extends to the camera, the last slice absorbs everything beyond
// kClusterZMax. deferred_shade_20_restir_di.glsl has the pixel-indexed
// form of clusterCellBase; this one takes a uv.

#ifndef CLUSTER_LIGHTS_GLSL
#define CLUSTER_LIGHTS_GLSL

struct ClusterLight {
    vec3  position;   float range;         // range 0 = infinite (three.js)
    vec3  color;      float decay;         // color premultiplied by intensity
    vec3  direction;  float cosAngleOuter; // spot cone; points carry the -1.1/-1.05 sentinel (cone test → 1)
    float cosAngleInner;
    float radius;                          // physical source radius (soft shadows)
    float cullRadius;                      // conservative influence radius (range, or the atten<eps solve)
    float type;                            // 0 = point, 1 = spot
    float shadowSlot;                      // layer in the point or spot shadow-map array (by type), -1 = none
};

const uint  kClusterX = 16u, kClusterY = 8u, kClusterZ = 24u;
const uint  kClusterMaxPerCell = 24u;
const float kClusterZMin = 0.1, kClusterZMax = 1024.0;

// ── The lamp grid: the same lamps listed by WORLD cell ─────────────────────
// A reflection or GI hit can stand anywhere, on screen or off, so the screen
// grid above has no cell for it. The lamp grid has: kLampGridLevels nested
// boxes of kLampGridDim cells about the camera, the cells of each level four
// times the size of the level before (4 m to 1024 m: 64 x 32 x 64 m of fine
// cells, 16 x 8 x 16 km in all). A cell's record is a count word and up to
// kLampGridMaxPerCell indices into the cluster-light buffer: the lit lamps
// whose cull sphere touches the cell. A cell that more lamps touch than its
// record holds is marked full (kLampGridFull in the count word) and lists the
// first of them, the strongest. In the two finest levels a hit in a full cell
// weighs the buffer's lamps themselves, which costs more and is exact; in the
// coarser ones (128 m and more from the camera, cells of 64 m and up) it
// takes the cut list. A SCREEN cell is marked full the same way, and a
// primary there reads its world cell here instead: the screen grid's far
// cells are long, and a lit street fills them.
// cluster_build fills the grid in the same dispatch, after the
// screen cells, in the same buffer (binding 48), in the frames a hit will read
// it: first a header of four words per level (the level's origin and its cell
// size, as float bits), then the cells. A reader finds its cell from the
// header, never from its own camera, so a view that shades with a grid built
// for another view's camera still reads the lists of the place it asks about.
const uint  kLampGridLevels        = 5u;
const uvec3 kLampGridDim           = uvec3(16u, 8u, 16u);
const uint  kLampGridCellsPerLevel = 16u * 8u * 16u;
const float kLampGridCell0         = 4.0;// level 0's cell (m)
const uint  kLampGridMaxPerCell    = 47u;
const uint  kLampGridStride        = kLampGridMaxPerCell + 1u;
const uint  kLampGridFull          = 0x100u;
const uint  kNoLampCell            = 0xFFFFFFFFu;// no record: the buffer itself
const uint  kLampGridHeader        = kClusterX * kClusterY * kClusterZ * (kClusterMaxPerCell + 1u);
const uint  kLampGridHeaderWords   = 32u;
const uint  kLampGridCellBase      = kLampGridHeader + kLampGridHeaderWords;

float lampGridCellSize(uint level) { return kLampGridCell0 * float(1u << (2u * level)); }

uint clusterCellBase(vec2 uv, float viewDist) {
    const uint cx = min(uint(uv.x * float(kClusterX)), kClusterX - 1u);
    const uint cy = min(uint(uv.y * float(kClusterY)), kClusterY - 1u);
    const float t = log(max(viewDist, kClusterZMin) / kClusterZMin)
                  / log(kClusterZMax / kClusterZMin);
    const uint cz = min(uint(max(t, 0.0) * float(kClusterZ)), kClusterZ - 1u);
    return (cx + cy * kClusterX + cz * kClusterX * kClusterY) * (kClusterMaxPerCell + 1u);
}

#endif// CLUSTER_LIGHTS_GLSL
