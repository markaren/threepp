// WakeFieldPipeline — the ocean's wake field (DisplacedMesh::WakeField): what
// propellers, jets, paddles and hulls leave on the water, simulated in
// world-anchored patches that do not repeat. Compute pipelines shared by every
// ocean: wake_field.comp (the foam, the bubbles, the turbulence, the lane and
// the water's flow), wake_tiles.comp (which of a producer's tiles its step
// writes) and wake_ripple.comp (the waves the producers make, a spectrum a
// patch, through the ocean's own inverse FFT). Each ocean with a wake field
// owns a State: its patch images, its descriptor sets, the device buffer that
// holds the patch table, the step's sources and each patch's lists of them
// (ocean_wake_lists.glsl), and the buffer of its producers' tiles
// (ocean_wake_tiles.glsl).
//
// A producer's patch is stepped over the 8 x 8 tiles whose water can change
// this step, as wake_tiles.comp lists them, with an indirect dispatch: the
// water a vessel leaves lies along her track, and the rest of her patch is
// still. The tiles left out are zero after a step over the whole patch too,
// so the images are the same (THREEPP_WAKE_DENSE steps every tile).
//
// Where it meets the rest of the renderer:
//   * State::stateView() is what the deferred water shade samples (binding 78)
//     and State::rippleView() the ripples' slopes (binding 79); dummyView()
//     stands in for either when no ocean has one.
//   * State::tableAddress() is stable for the State's life and goes into the
//     ocean's GeometryDesc::foamAddress, which is how the shade finds the
//     patches. The table is rewritten inside the frame's command stream
//     (vkCmdUpdateBuffer), never from the host, so the frame still in flight
//     reads the origins its own images were written with.
//
// THE SHORE. Every ocean also carries, after its producers' patches, two
// windows of the same field that follow the camera (kShoreTexel: a near one at
// a quarter metre a texel and a far one at two), in which the sea lays the
// foam it makes where it meets something solid: the white collar round a
// pile, a rock or a quay that comes with each wave and the lace that drifts
// off it. Each window has a SHORE MAP, a top-down slice of the still scene at
// the water's rest level (shore_capture.comp, ray queries; then the distance
// and direction to the nearest solid by jump flooding, shore_jfa.comp), taken
// again only when the window moves (the camera crosses an eighth of it) or the
// scene's structure changes. Every step, after the field's own, the source
// (shore_source.comp) reads the drawn sea at each texel near a shore and lays
// foam and air where the water drives into the solid; the field then carries,
// tears and ages it as it does a wake's. With the map the window's DEPTH is
// laid (shore_jfa.comp, mode 2) and every step the sea's statistics measured
// (shore_source.comp, mode 1): over shallow water the drawn waves are scaled
// to the depth (ocean_shore_depth.glsl), and where a crest nears the breaking
// limit the source lays the surf's foam and runs it in toward the shore. The
// two windows are ONE field at two resolutions, as a clipmap's levels are: both
// lay what the near window's rules lay (the far one their mean over its
// texel), the far one inside the near one is the near one's mean, set every
// step, and the near one reads what it has not held (a move's new strip, what
// comes in over its edge) from the far one. So the foam at a place does not
// depend on where the camera is or how it got there; the camera decides only
// how finely it is drawn: the shade (ocean_wake.glsl) blends the near window
// into the far one by the distance from the camera. Nothing about it is a
// switch: a scene with nothing solid at its waterline has an empty map, and
// its water is shaded exactly as before. It needs ray queries; without them an
// ocean has the producers' field alone, as before.

#ifndef THREEPP_VULKAN_WAKE_FIELD_PIPELINE_HPP
#define THREEPP_VULKAN_WAKE_FIELD_PIPELINE_HPP

#include "threepp/objects/DisplacedMesh.hpp"
#include "threepp/renderers/vulkan/VulkanResources.hpp"
#include "threepp/renderers/vulkan/water/OceanFFT.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <limits>
#include <memory>

namespace threepp::vulkan {

    class VulkanContext;

    // Mirrors WakePatch in ocean_wake.glsl (scalar layout, 76 bytes).
    struct WakePatchGpu {
        float originX;
        float originZ;
        float size;
        float texel;
        float prevOriginX;
        float prevOriginZ;
        float live;
        float eddy;
        float ripple;
        float rippleDecay;
        float rippleOriginX;
        float rippleOriginZ;
        float rippleSize;
        float rippleHeight;// 1 = the ripple image's alpha holds the waves' height (water_displace adds it);
                           // 2 = and a flux forces them, so their water meets a hull at its height
        // WakeField::rippleBreaking: where its waves' slope passes breakSlope0
        // they break, fully at breakSlope1 (0 = off), laying breakFoam film
        // and breakAir bubbles in the field.
        float breakSlope0;
        float breakSlope1;
        float breakFoam;
        float breakAir;
        float shore;// one of the shore's windows (fed by shore_source.comp, nothing else): 1 the near one, 2 the far one
    };
    static_assert(sizeof(WakePatchGpu) == 76, "WakePatchGpu must match ocean_wake.glsl's WakePatch");

    // The shore's windows, after the producers' patches in every ocean's field.
    constexpr uint32_t kShoreLayers = 2;
    // Their texel (m): the near window's resolves a pile 30 cm across, the far
    // one's the line along a shore seen from a mast or a drone. Each window is
    // the field's resolution of them a side (1024: 256 m and 2 km).
    constexpr float kShoreTexel[kShoreLayers] = {0.25f, 2.0f};
    // The field's resolution for an ocean whose producers asked for none.
    constexpr uint32_t kShoreRes = 1024;
    // The step from which the shore's maps are taken (see recordShore).
    constexpr uint32_t kShoreFirstStep = 4;
    // The shore's depth buffer's header (ocean_shore_depth.glsl's OceanShoreDepth
    // up to its depths): two windows' placements, the sea's statistics, res.
    constexpr uint32_t kShoreDepthHeader = 80;
    // THE BEND (shore_refract.comp): the long cascades' turn and shelter,
    // solved over each shore window on a lattice of at most kShoreBendRes
    // cells a side (a whole number of its texels: 0.5 m and 4 m at the
    // default 1024) and published after the depths in the same buffer, its
    // own header (ocean_shore_depth.glsl's OceanShoreBendTable) then 4 floats
    // a cell of each window. A solve marches kShoreBendRows rows of one sweep
    // a frame, then lays its raw fields kShoreBendRawChunks frames.
    constexpr uint32_t kShoreBendRes       = 512;
    constexpr uint32_t kShoreBendRows      = 256;
    constexpr uint32_t kShoreBendSweeps    = 8;// four directions, twice
    constexpr uint32_t kShoreBendRawChunks = 4;
    constexpr uint32_t kShoreBendHeader    = 48;
    // The far window's fetch is marched this many headings about the sea's own
    // (shore_refract.comp's kDirs).
    constexpr uint32_t kShoreFetchDirs = 9;
    // The surf's distance from the beaches (ocean_shore_depth.glsl's
    // OceanShoreSurfTable), after the chop's table: this header, then a float a
    // cell of each window. After it the chop's shelter (OceanShoreLeeTable), a
    // float a cell of the far window.
    constexpr uint32_t kShoreSurfHeader = 16;
    // The bend's cells a side for a field of `res` texels a side.
    constexpr uint32_t shoreBendRes(uint32_t res) {
        return res / ((res + kShoreBendRes - 1u) / kShoreBendRes);
    }
    // The shore's depth buffer up to what only the GPU reads: the header, each window's depths, the bend's tables.
    constexpr VkDeviceSize shoreSeaBytes(uint32_t res) {
        const VkDeviceSize b = shoreBendRes(res);
        return VkDeviceSize(kShoreDepthHeader) + VkDeviceSize(kShoreLayers) * res * res * sizeof(float) +
               kShoreBendHeader + VkDeviceSize(kShoreLayers) * b * b * 4u * sizeof(float) +
               b * b * sizeof(uint32_t) +// the chop's, the near window's (packHalf2x16)
               kShoreSurfHeader + kShoreLayers * b * b * sizeof(float) +// the surf's
               b * b * sizeof(float);// the chop's shelter
    }
    // ... and whole: each window's wet ground (the film's and the damp's tops) and how hard the sea strikes it
    // (ocean_shore_depth.glsl's OceanShoreWetTable and OceanShoreDriveTable), 24 MB at 1024 a side.
    constexpr VkDeviceSize shoreDepthBytes(uint32_t res) {
        return shoreSeaBytes(res) + VkDeviceSize(res) * res * kShoreLayers * 12u;
    }
    // ... the wash's table after them (OceanShoreWashTable), the near window's: 16 MB; then the swash's, the far one's: 4 MB.
    constexpr VkDeviceSize shoreTableBytes(uint32_t res) {
        return shoreDepthBytes(res) + VkDeviceSize(res) * res * 20u + 16u;// (and the wash's clock)
    }
    // What the wash keeps from step to step (shore_wash.comp's State::wash): its dispatch, three words a tile of 8 x 8
    // cells, 52 bytes a cell (52 MB at 1024 a side).
    constexpr VkDeviceSize shoreWashBytes(uint32_t res) {
        return 16u + VkDeviceSize(res / 8u) * (res / 8u) * 12u + VkDeviceSize(res) * res * 52u;
    }
    // Its longest step: a wave three metres deep crosses a fifth of a cell in it.
    constexpr double   kShoreWashStep  = 1.0 / 120.0;// s
    constexpr uint32_t kShoreWashSteps = 8;          // ... and the most of them in a frame
    // = OCEAN_WAKE_MAX_PATCHES
    constexpr uint32_t kWakeTablePatches = DisplacedMesh::kMaxWakePatches + kShoreLayers;

    // Mirrors WakeTable in ocean_wake.glsl up to (not including) its sources.
    struct WakeTableGpu {
        uint32_t patchCount;
        uint32_t res;
        float    timeSec;
        float    dt;
        float    foamLife;
        float    foamThinning;
        float    aerationLife;
        float    turbulenceLife;
        float    laneLife;
        float    velocityLife;
        float    eddyTexels;
        float    spread;
        uint32_t rippleRes;
        float    rippleViscosity;
        float    rippleGain;
        float    albedo;
        float    lace;
        uint32_t shoreDepth[2];// the shore's depth buffer's address, low half first (0 = none)
        float    shoreEyeX;    // the camera the shore's windows were placed round (the ocean's frame):
        float    shoreEyeZ;    // the shade goes over from the near window to the far one by the distance from it
        float    laneFade;     // what the lane's strength is divided by, 1 + (U/8)^2
        WakePatchGpu patches[kWakeTablePatches];
    };
    static_assert(offsetof(WakeTableGpu, laneFade) == 84 && offsetof(WakeTableGpu, patches) == 88,
                  "WakeTableGpu's header must match ocean_wake.glsl's WakeTable");
    static_assert(sizeof(WakeTableGpu) == 88 + 76 * kWakeTablePatches,
                  "WakeTableGpu must match ocean_wake.glsl's WakeTable");
    static_assert(sizeof(DisplacedMesh::WakeSource) == 72,
                  "DisplacedMesh::WakeSource is memcpy'd after the table; ocean_wake.glsl reads 72-byte sources");

    // Mirrors WakeSourceLists in ocean_wake_lists.glsl up to (not including)
    // its indices: which of the step's sources each patch's loops read, by
    // their index in the table. first and count hold the field's list
    // (wake_field.comp, SETTLE) at a patch's index, the ripples' (wake_ripple.comp,
    // TURN) at kWakeTablePatches + its index. It lies after the table's room
    // for kMaxWakeSources sources.
    struct WakeSourceListsGpu {
        uint32_t first[2 * kWakeTablePatches];
        uint32_t count[2 * kWakeTablePatches];
    };
    // The indices the lists can hold: two lists of every source for each producer's patch.
    constexpr uint32_t kWakeListIndices = 2u * DisplacedMesh::kMaxWakePatches * DisplacedMesh::kMaxWakeSources;

    class WakeFieldPipeline {

    public:
        static constexpr uint32_t kMaxOceans = 16;

        // Must match the `Pc` of wake_field.comp and wake_ripple.comp (32 bytes).
        struct PushConstants {
            VkDeviceAddress tableAddr;
            uint32_t        layer;
            uint32_t        mode;
            // wake_field.comp: the patch's tile list this step, a workgroup a
            // tile (0 = every texel: a shore window). wake_ripple.comp: where
            // SLOPES puts each 8 x 8 cell's steepest slope (0 = nowhere).
            VkDeviceAddress tiles;
            // wake_field.comp: this step's tile flags, which SETTLE marks.
            VkDeviceAddress flags;
        };

        // wake_tiles.comp's (64 bytes).
        struct TilesPush {
            VkDeviceAddress tableAddr;
            VkDeviceAddress argsAddr;// the patch's VkDispatchIndirectCommand
            VkDeviceAddress lastAddr;// last step's flags
            VkDeviceAddress nextAddr;// this step's
            VkDeviceAddress listAddr;
            VkDeviceAddress gridAddr;// the ripples' cells (0 = none)
            uint32_t        layer;
            uint32_t        reach;   // texels round a still texel its step reads
            uint32_t        every;   // 1 = list every tile
            uint32_t        _pad;
        };

        // shore_capture.comp's push block (56 bytes).
        struct ShoreCapturePush {
            VkDeviceAddress geomAddr;
            VkDeviceAddress hullAddr;
            VkDeviceAddress countAddr;
            float    originX, originZ, texel, restY;
            uint32_t res, layer, hullCount, _pad;
        };
        // shore_jfa.comp's (48 bytes).
        struct ShoreJfaPush {
            uint32_t res, layer, mode;
            int32_t  step;
            float    texel;
            float    originX, originZ;// the window's world min corner (mode 2, the depth)
            uint32_t _pad;
            VkDeviceAddress depthAddr;// State::shoreDepth (mode 2)
            VkDeviceAddress landAddr; // State::landMask (mode 2)
        };
        // shore_source.comp's (112 bytes).
        struct ShoreSourcePush {
            float    tileSize0, tileSize1, tileSize2, waveScale, choppiness;
            uint32_t cascadeMask;
            float    originX, originZ, texel;
            uint32_t res, layer, shoreLayer;
            float    dt;
            uint32_t history;
            float    driftX, driftZ;
            float    keepX, keepZ, keepHalf;
            float    timeSec;
            float    gain;
            uint32_t mode;           // 0 a window's foam, 1 the sea's statistics, 2 the far window from the near one's
            // The near window (the far one's foam is laid as the mean of what
            // the near one's rules lay over its texel; mode 2 reads it).
            float    fineX, fineZ, fineTexel;
            uint32_t fineLayer;
            VkDeviceAddress depthAddr;// State::shoreDepth
            float    surfPhase, surfSetPhase;// mode 1: the surf's phase at its beaches now, and its sets'
                                             // (mode 0: State::wetX, wetZ)
        };

        // shore_wash.comp's (88 bytes).
        struct ShoreWashPush {
            float    tileSize0, tileSize1, tileSize2, waveScale, choppiness;
            uint32_t cascadeMask;
            float    originX, originZ, texel;
            uint32_t res;
            float    dt, timeSec;
            uint32_t mode, now;
            float    lastX, lastZ;
            VkDeviceAddress depthAddr;// State::shoreDepth
            VkDeviceAddress washAddr; // State::wash
            VkDeviceAddress nearAddr; // State::countBuf
        };
        static_assert(sizeof(ShoreWashPush) == 88, "ShoreWashPush must match shore_wash.comp's Pc");

        // shore_refract.comp's (88 bytes).
        struct ShoreRefractPush {
            VkDeviceAddress depthAddr;// State::shoreDepth (the depths, km; the bend's table after them)
            VkDeviceAddress workAddr; // State::bendWork (the window's slot)
            VkDeviceAddress tempAddr; // State::bendTemp
            uint32_t mode, window, res, depthRes;
            float    originX, originZ, cell;
            float    windX, windZ;
            uint32_t sweep, row0, rows;
            VkDeviceAddress chopAddr; // State::bendWork's chop region (the near window's)
            uint32_t cascades;        // 2, 3 with the chop
            uint32_t _pad;
            VkDeviceAddress fetchAddr;  // State::bendFetch
            VkDeviceAddress landAddr;   // State::landMask
            float    surfK0;            // the surf's deep-water wavenumber (rad/m)
            float    windSpeed;         // m/s: the chop's lee
        };
        static_assert(sizeof(ShoreRefractPush) == 112, "ShoreRefractPush must match shore_refract.comp's Pc");

        // What the shore's step needs of the frame and of its ocean.
        struct ShoreInputs {
            VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;// the scene's, as the last frame left it
            uint32_t        tlasInstances = 0;              // its instance count: a change is a new scene
            VkDeviceAddress geomAddr      = 0;              // this frame's GeometryDesc array
            VkDeviceAddress hullAddr      = 0;              // the vessels (OceanHullGpu), or 0
            uint32_t        hullCount     = 0;
            float           restY         = 0.f;            // world y of the water's rest level
            VkDescriptorSet displaceSet   = VK_NULL_HANDLE; // the ocean's plain displace set (its cascades)
            VkDescriptorSetLayout displaceLayout = VK_NULL_HANDLE;
            float           tileSize[3]   = {};
            float           waveScale     = 1.f;
            float           choppiness    = 1.f;
            uint32_t        cascadeMask   = 0;
            float           windSpeed     = 0.f;
            float           windTheta     = 0.f;
            float           surfPeriod    = 8.f;            // s: of the waves the beaches bring in
            uint32_t        frame         = 0;              // the frame in flight
        };

        // One ocean's wake field.
        struct State {
            uint32_t res    = 0;
            uint32_t layers = 0;     // every layer: the producers', then the shore's
            uint32_t appLayers = 0;  // the producers' (DisplacedMesh::WakeField::patches; 0 = none)
            bool     shoreOn   = false;// the shore's windows follow (layers appLayers, appLayers + 1)
            // 0 stateA: what the shade samples, and what a step starts from
            // 1 stateB: carried forward (step 0)     2 stateC: corrected (step 1)
            // 3 velA                                  4 velB
            std::array<VkImage, 5>       image{};
            std::array<VmaAllocation, 5> alloc{};
            std::array<VkImageView, 5>   view{};
            std::array<VkDescriptorSet, 3> ds{};
            Buffer table{};// WakeTableGpu + kMaxWakeSources sources, device-local
            // The producers' tiles (ocean_wake_tiles.glsl), device-local: for
            // each producer's patch its dispatch (a VkDispatchIndirectCommand
            // in 16 bytes), then two arrays of its tiles' flags (last step's
            // and this step's, swapped by tileParity), its tile list, and its
            // ripples' cells. A word a tile of 8 x 8 texels, a word a cell of
            // 8 x 8 ripple texels.
            Buffer   tiles{};
            uint32_t tileSide   = 0;// tiles a side, (res + 7) / 8
            uint32_t cellSide   = 0;// ripple cells a side, rippleRes / 8 (0 = no ripples)
            uint32_t tileParity = 0;// the flag array this step's wake_tiles.comp reads as last step's
            double prevTimeSec = -1.0;
            std::array<float, kWakeTablePatches> prevOriginX{};
            std::array<float, kWakeTablePatches> prevOriginZ{};
            std::array<float, kWakeTablePatches> prevSize{};// 0 = the layer holds nothing
            // The last step: whether record() stepped this frame, and its dt.
            bool  stepped  = false;
            float stepDt   = 0.f;
            double stepTime = 0.0;
            uint32_t steps  = 0;// steps taken since the State was made

            // The shore (shoreOn). Its windows' centres and sides for this
            // frame (setShoreWindows), what each map was taken of, and its
            // images: the maps (rgba16f: distance, direction, bed), the
            // flood's seeds (r32ui, two to ping-pong) and each window's
            // parcels at the last step (rgba32f: eta, D), a layer a window.
            std::array<float, kShoreLayers> shoreX{}, shoreZ{}, shoreSize{};
            float eyeX = 0.f, eyeZ = 0.f;// the camera they were placed round
            std::array<bool, kShoreLayers> shoreStepped{};// the window's patch was on in record()'s last step
            std::array<float, kShoreLayers> mapX{}, mapZ{};
            std::array<bool, kShoreLayers>  mapValid{};
            std::array<float, kShoreLayers> lastX{}, lastZ{};// the window lastSurface's parcels are of
            std::array<float, kShoreLayers> wetX{}, wetZ{};  // ... and the one its wet ground was last kept for (NaN: none yet)
            VkAccelerationStructureKHR mapTlas = VK_NULL_HANDLE;
            uint32_t                   mapInstances = 0;
            std::array<VkImage, 4>       shoreImage{};// 0 map, 1 seedsA, 2 seedsB, 3 lastSurface
            std::array<VmaAllocation, 4> shoreAlloc{};
            std::array<VkImageView, 4>   shoreView{};
            std::array<VkDescriptorSet, 2> captureDs{};// one a frame in flight (its TLAS)
            std::array<VkAccelerationStructureKHR, 2> captureTlas{};
            std::array<VkDescriptorSet, 2> jfaDs{};    // A -> B, B -> A
            VkDescriptorSet sourceDs = VK_NULL_HANDLE;
            // The water's depth over each window and the sea's statistics
            // (ocean_shore_depth.glsl's OceanShoreDepth, kShoreDepthHeader
            // bytes, then a float a texel a window): what scales the drawn
            // waves over shallow water, in the geometry (water_displace.comp),
            // the shade and the source.
            Buffer shoreDepth{};
            // The wash (shore_wash.comp), made with the first near window that has a shore.
            Buffer   wash{};
            double   washTime = -1.0;// when it last stepped
            uint32_t washLaid = 0;   // the depthLaid its ground is of
            float    washNear = std::numeric_limits<float>::infinity();// m: how far the nearest waterline was, two frames ago
            uint32_t washNow  = 0;   // bit 0 which depths and speeds are the last ones, bit 1 which white
            float    washX = std::numeric_limits<float>::quiet_NaN();// where its window stood (NaN: nowhere)
            float    washZ = std::numeric_limits<float>::quiet_NaN();
            uint32_t depthLaid = 0;// windows' depths (and bends) laid since the State was made (a version)
            // The bend (shore_refract.comp): the solve's own lattice, a slot a
            // window (a cell's depth, and a cascade the phase's and the ray
            // label's departures from the sea's plane wave) and the raw fields
            // it publishes from. One window is solved at a time, the far one
            // first (the near one's edge is seeded from its table), over
            // kShoreBendSweeps * the rows' chunks + kShoreBendRawChunks frames;
            // what is read meanwhile is the last published table, with its own
            // placement.
            Buffer   bendWork{};// a slot a window
            Buffer   bendTemp{};
            Buffer   bendFetch{};   // the far window's fetch, a float a cell a heading
            Buffer   landMask{};    // a bit a texel of each window: the solid above the water (shore_jfa.comp)
            float    bendSurfPeriod = 0.f;// the surf period (s) the windows were last solved for
            uint32_t bendRes   = 0;
            std::array<bool, kShoreLayers>  bendDirty{};// window k wants solving (its depth was laid again, the sea changed)
            std::array<float, kShoreLayers> bendX{}, bendZ{};// the placement window k's solve is of
            int      bendJob  = -1;// the window being solved, -1 none
            uint32_t bendStep = 0; // its chunks done (the start's in the first)
            // A table was published this step: the incoming sea the source
            // reads changed at once, so the next step's source must not take
            // the change for the water's motion (it would read a surge into
            // every rock at once).
            bool     bendFresh = false;
            float    bendWindTheta = std::numeric_limits<float>::quiet_NaN();
            float    bendWindSpeed = std::numeric_limits<float>::quiet_NaN();
            // Each map's seed count, for the host: a uint a window, a buffer a
            // frame in flight (read back when that frame's slot comes round,
            // its fence waited). A window whose map has no seed holds no
            // shore: it is not stepped, fed or sampled (shoreEmpty), so a
            // scene with nothing at its waterline pays for the maps alone.
            std::array<Buffer, 2>    countBuf{};
            std::array<uint32_t*, 2> countPtr{};
            std::array<int32_t, kShoreLayers>  countSlot{-1, -1};// the slot a map's count is pending in; -1 none
            std::array<uint32_t, kShoreLayers> countCall{};      // the shore call it was taken on
            std::array<bool, kShoreLayers>     shoreEmpty{};     // the last counted map had no seed
            uint32_t shoreCalls = 0;

            // The ripples (rippleRes 0 = this field has none).
            uint32_t rippleRes  = 0;
            uint32_t rippleMips = 1;
            VkImage       ampImage    = VK_NULL_HANDLE;// rgba32f array: a patch's spectrum, and its still dent
            VmaAllocation ampAlloc    = VK_NULL_HANDLE;
            VkImageView   ampView     = VK_NULL_HANDLE;
            VkImage       slopeImage  = VK_NULL_HANDLE;// rgba16f array, mipped: what the shade samples
            VmaAllocation slopeAlloc  = VK_NULL_HANDLE;
            VkImageView   slopeView   = VK_NULL_HANDLE;// every mip
            VkImageView   slopeTarget = VK_NULL_HANDLE;// mip 0, the compute target
            std::array<water::OceanImage, DisplacedMesh::kMaxWakePatches> work{};// rg32f: the FFT's field, a patch
            water::OceanImage scratch{};                                         // rg32f: its ping-pong, shared
            std::array<VkDescriptorSet, DisplacedMesh::kMaxWakePatches> rippleDs{};
            std::unique_ptr<water::IFFT> ifft;
            std::array<bool, DisplacedMesh::kMaxWakePatches>  rippleHeld{};  // the layer's spectrum holds waves
            std::array<float, DisplacedMesh::kMaxWakePatches> rippleQuiet{}; // s since something last pushed on it
            std::array<float, DisplacedMesh::kMaxWakePatches> rippleSpeed{}; // m/s, its fastest pusher of late
            std::array<bool, DisplacedMesh::kMaxWakePatches>  rippleTouch{}; // a flux has forced it since its waves came on
            std::array<float, DisplacedMesh::kMaxWakePatches> rippleSize{};  // m, the period its spectrum is of

            [[nodiscard]] VkImageView     stateView() const { return view[0]; }
            [[nodiscard]] VkImageView     rippleView() const { return slopeView; }// null when it has none
            [[nodiscard]] VkDeviceAddress tableAddress() const { return table.address; }
            // The shore's depth buffer (0 without a shore).
            [[nodiscard]] VkDeviceAddress shoreDepthAddress() const { return shoreOn ? shoreDepth.address : 0u; }
        };

        explicit WakeFieldPipeline(VulkanContext& ctx);
        ~WakeFieldPipeline();
        WakeFieldPipeline(const WakeFieldPipeline&) = delete;
        WakeFieldPipeline& operator=(const WakeFieldPipeline&) = delete;

        [[nodiscard]] VkSampler   sampler() const { return sampler_; }
        // The ripples': trilinear, anisotropic, REPEAT (a patch's ripples are a period of its own sea).
        [[nodiscard]] VkSampler   rippleSampler() const { return rippleSampler_; }
        [[nodiscard]] VkImageView dummyView() const { return dummyView_; }
        // The 1x1 stand-in's layout transition; once, in a one-shot buffer.
        void initDummy(VkCommandBuffer cb);

        // Images, views, descriptor sets and the table buffer for a wake field
        // of `res` texels a side and `layers` patches, with ripples of
        // `rippleRes` wavenumbers a side (0 = none; else rounded down to a
        // power of two in 128..1024). initState() puts the images in GENERAL
        // and zeroes them and the table (a one-shot buffer, before the State's
        // first record()).
        //
        // `shore`: the shore's two windows follow the producers' `layers`
        // (which may then be 0); it needs ray queries (shoreSupported()).
        std::unique_ptr<State> createState(uint32_t res, uint32_t layers, uint32_t rippleRes, bool shore = false);
        void initState(VkCommandBuffer cb, State& st);
        void destroyState(State& st);

        // Whether this device can take a shore (ray queries).
        [[nodiscard]] bool shoreSupported() const;
        // The shore's windows for this frame, round the camera at (x, z) in the
        // ocean's frame: each centred on the multiple of an eighth of its side
        // nearest the camera, so it moves in whole steps and seldom. Before
        // record().
        static void setShoreWindows(State& st, float eyeX, float eyeZ);
        // The shore's part of the step, after record(): each window's map taken
        // again if it has moved or the scene changed (capture and flood), then
        // the source. Nothing when record() did not step this frame.
        void recordShore(VkCommandBuffer cb, State& st, const ShoreInputs& in, double nowSec);

        // The water along the shores near the camera, stepped to this frame (shore_wash.comp): after the ocean's own
        // waves, before its mesh is displaced, which draws it.
        void recordWash(VkCommandBuffer cb, State& st, const ShoreInputs& in, double nowSec);

        // What a step leaves for recordRipples: the patches with ripples (none
        // when record() did not step), those of them that take the height, and
        // the field's push block.
        struct RippleStep {
            uint32_t      rippleMask = 0u;
            uint32_t      heightMask = 0u;
            PushConstants pc{};
        };

        // One step of the field, into the frame's command stream: the table,
        // this frame's sources and each patch's lists of them, each
        // producer's tiles (wake_tiles.comp), then the three dispatches for
        // every patch that is on, a producer's over its listed tiles. A frame at the same time as the last (a still that
        // renders the same instant again) records nothing. Returns the ripples
        // the step leaves, for recordRipples right after it.
        RippleStep record(VkCommandBuffer cb, State& st, const DisplacedMesh& dm, double nowSec);
        // The ripples of every patch that has any, as the step just recorded
        // left them (their slopes, their heights where a patch asks, then the
        // mips); nothing for an empty step. A call of its own so the field and
        // its ripples are timed apart (TP_OceanWake, TP_OceanRipples).
        void recordRipples(VkCommandBuffer cb, State& st, const RippleStep& step);

    private:
        VulkanContext&        ctx_;
        VkDescriptorSetLayout dsLayout_       = VK_NULL_HANDLE;
        VkPipelineLayout      pipelineLayout_ = VK_NULL_HANDLE;
        VkPipeline            pipeline_       = VK_NULL_HANDLE;
        VkDescriptorSetLayout rippleDsLayout_       = VK_NULL_HANDLE;
        VkPipelineLayout      ripplePipelineLayout_ = VK_NULL_HANDLE;
        VkPipeline            ripplePipeline_       = VK_NULL_HANDLE;
        VkPipelineLayout      tilesPipelineLayout_  = VK_NULL_HANDLE;// wake_tiles.comp (push constants only)
        VkPipeline            tilesPipeline_        = VK_NULL_HANDLE;
        VkDescriptorPool      descPool_       = VK_NULL_HANDLE;
        VkSampler             sampler_        = VK_NULL_HANDLE;
        VkSampler             rippleSampler_  = VK_NULL_HANDLE;
        VkImage               dummyImage_     = VK_NULL_HANDLE;
        VmaAllocation         dummyAlloc_     = VK_NULL_HANDLE;
        VkImageView           dummyView_      = VK_NULL_HANDLE;

        // The shore's pipelines: the flood and the source (the source's on its
        // first use, with the displace set's layout), the capture where the
        // device has ray queries.
        VkDescriptorPool      shorePool_          = VK_NULL_HANDLE;
        VkDescriptorSetLayout captureDsLayout_    = VK_NULL_HANDLE;
        VkPipelineLayout      capturePipeLayout_  = VK_NULL_HANDLE;
        VkPipeline            capturePipeline_    = VK_NULL_HANDLE;
        VkDescriptorSetLayout jfaDsLayout_        = VK_NULL_HANDLE;
        VkPipelineLayout      jfaPipeLayout_      = VK_NULL_HANDLE;
        VkPipeline            jfaPipeline_        = VK_NULL_HANDLE;
        VkDescriptorSetLayout sourceDsLayout_     = VK_NULL_HANDLE;
        VkPipelineLayout      sourcePipeLayout_   = VK_NULL_HANDLE;
        VkPipeline            sourcePipeline_     = VK_NULL_HANDLE;
        VkPipeline            washPipeline_       = VK_NULL_HANDLE;// (with the source's layout)
        VkDescriptorSetLayout sourceDisplaceLayout_ = VK_NULL_HANDLE;// the layout sourcePipeline_ was made with
        VkPipelineLayout      refractPipeLayout_  = VK_NULL_HANDLE;// the bend (push constants only)
        VkPipeline            refractPipeline_    = VK_NULL_HANDLE;

        // The bend's part of recordShore: start, advance and publish a solve.
        void recordBend(VkCommandBuffer cb, State& st, const ShoreInputs& in, uint32_t captureMask,
                        const std::array<float, kShoreLayers>& ox, const std::array<float, kShoreLayers>& oz,
                        const std::array<float, kShoreLayers>& texel);

        void createPipeline();
        void createShorePipelines();
        // The source's and the wash's, made with the ocean's displace set's layout on first use.
        void createSourcePipelines(VkDescriptorSetLayout displaceLayout);
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_WAKE_FIELD_PIPELINE_HPP
