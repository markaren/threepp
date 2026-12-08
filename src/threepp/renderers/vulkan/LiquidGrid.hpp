// LiquidGrid — the device-side particle liquid solver behind ParticleField::GridLiquid.
//
// One LiquidGrid is one field's water: its particles (APIC: position, velocity
// and the velocity's gradient), the staggered grid the pressure is solved on,
// the solid mask, the P2G sums, and the surface (a signed distance on the cell
// centres the application meshes). All of it is plain buffers reached by device
// address: no descriptor set, no image, no render-graph resource, so the solver
// records into any compute pass and orders itself with its own barriers.
// LiquidPipelines is the part that does not depend on a field.
//
// A frame is `plan()` (host: the steps owed, the particles each source pours in
// each of them, the globals block, all by value) and `record()` (device: the
// solid mask, the steps, the surface). See shaders/liquid_common.glsl for the
// method and the layouts.

#ifndef THREEPP_VULKAN_LIQUIDGRID_HPP
#define THREEPP_VULKAN_LIQUIDGRID_HPP

#include "VulkanResources.hpp"

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {
    class ParticleField;
}

namespace threepp::vulkan {

    class VulkanContext;

    inline constexpr std::uint32_t kLiquidMaxColliders = 64;
    inline constexpr std::uint32_t kLiquidMaxBoxes     = 128;
    inline constexpr std::uint32_t kLiquidMaxFills     = 16;
    inline constexpr std::uint32_t kLiquidMaxSources   = 16;
    inline constexpr std::uint32_t kLiquidMaxVessels   = 4;
    inline constexpr std::uint32_t kLiquidMaxVesselPoints = 64;// all the vessels' profile points together
    inline constexpr std::uint32_t kLiquidMaxBodies       = 4;
    inline constexpr std::uint32_t kLiquidMaxBodyTriangles = 1u << 20;// a body's: the key's 20 bits (liquid_body.comp)

    // Mirrors `Pc` in shaders/liquid_common.glsl.
    struct LiquidPc {
        std::uint64_t globals;
        std::uint64_t a0, a1, a2;// a pass's own buffers (a prefix sum: its input, offsets and blocks)
        std::uint32_t count, parity, base, n, serial;
        std::uint32_t stepT;// float bits: the step's time from the frame's (s, <= 0), where a moving vessel stands
    };
    static_assert(sizeof(LiquidPc) == 56, "LiquidPc layout drift");

    // The most points of a sea's surface grid (GridLiquid::Ocean): now and before, as floats, in one 64 KB update.
    inline constexpr std::uint32_t kLiquidMaxOceanPoints = 8192;

    // Mirrors `Globals` in shaders/liquid_common.glsl (std430).
    struct LiquidGpuGlobals {
        std::int32_t  res[4];
        float         box[4];
        float         phys[4];
        float         misc[4];
        float         head[4];
        float         corr[4];
        float         white[5][4];
        float         ocean[4][4];
        std::uint64_t particles, accum, vel0, vel1, pressure, divergence, cells, solid, surfAcc, surface;
        std::uint64_t whiteState, whiteCount, whiteOffset, whiteBlocks, fieldPos, fieldPrev;
        std::uint64_t oceanHeights, freeList, deadBlocks, cellNeed, needOffset, needBlocks, bandStats, densityQ;
        struct Collider {
            float a[4], b[4], vel[4];
        } col[kLiquidMaxColliders];
        struct Box {
            float lo[4], hi[4], vel[4];
        } box_[kLiquidMaxBoxes];
        struct Fill {
            std::int32_t lo[4], n[4];
            float        vel[4];
        } fill[kLiquidMaxFills];
        struct Source {
            float posRadius[4], vel[4];
        } src[kLiquidMaxSources];
        // The surface as a mesh (liquid_mc_*.comp).
        std::uint64_t mcTri, mcCount, mcOffset, mcBlocks, meshVtx, meshNrm, meshRing, densityRhs;
        std::uint32_t mesh[4];// capacity (triangles), drawn this frame (triangles), ring slot, unused
        // The particles by block (liquid_bin.comp), the pressure sweeps' lists (liquid_diverge.comp), the surface's
        // curvature (liquid_curvature.comp).
        std::uint64_t binCount, binOffset, binBlocks, binRank, binSorted, pList, pArgs, curvature;
        std::uint32_t bins[4];// blocks per axis, all of them
        // The vessels: the foot of each one's axis and half its wall's thickness; its velocity and its first profile
        // point; its point count, the widest radius its wall reaches and the heights it spans; its turn from upright
        // (a quaternion); its angular velocity. Their profiles' points (radius, height), two a row.
        struct Vessel {
            float pos[4], vel[4], info[4], rot[4], spin[4];
        } vessel[kLiquidMaxVessels];
        float vesselPts[kLiquidMaxVesselPoints / 2][4];
        float head2[4];// x vessels, y surface tension over the water's density (m^3/s^2)
        // The active blocks (liquid_blocks.comp): their flags, the list, the ones put back to air, the two lists'
        // dispatches, the surface's scratch, the mesh's distance at each cell (mcPhi, made once a frame); the
        // blocks per axis and w 1 when the grid's passes run on the list.
        std::uint64_t blockFlags, blockList, resetList, blockArgs, surfTmp, mcPhiCache, blockAir, blockBand;
        std::uint32_t blocks[4];
        // The bodies (liquid_body.comp): each one's lattice (its world minimum and voxel's side; its voxels per axis
        // and its first voxel), its mesh (first vertex, vertices, first triangle, triangles), its mean velocity and the
        // band its distance is made out to, its turn (Body::angularVelocity) and a point on its axis (Body::pivot);
        // for one the water moves (Body::mass) its mass, the stand-in for the water it drags and that water's share of
        // its inertia, its slot in bodyState, its inertia, and its vertices' bounds round its centre of mass. Their
        // vertices now (in its own frame, for one the water moves) and before, their triangles, the lattices' nearest
        // triangles, crossings and fields, the moved ones' state; x the bodies, y the frame's dt they move over.
        struct Body {
            float         lo[4];
            std::int32_t  n[4];
            std::uint32_t mesh[4];
            float         vel[4];
            float         spin[4];   // w 1: posed rigidly, its lattice in its own frame (bodyPosed in liquid_common.glsl)
            float         pivot[4];
            float         rigid[4];  // x mass (0: the host poses it), y the stand-in mass, z the inertia's share, w its slot
            float         inertia[4];// xyz along its own axes
            float         boxLo[4];  // xyz its vertices' bounds round its centre of mass, in its own frame
            float         boxHi[4];
            float         carry[4];  // x its carrier's index + 1 (0: none), y its grip
            float         dragged[4];// one the water moves: x the stand-in mass its carried bodies add, yzw the inertia
            float         keepLo[4], keepHi[4];// one the water moves: the box (world) it stays in besides the tank
        } body[kLiquidMaxBodies];
        std::uint64_t bodyNow, bodyWas, bodyTri, bodyKey, bodyWind, bodyField, bodyState, solidNode;
        float         head3[4];
        float         bubbler[2][4];// Whitewater::Bubbler: xyz its middle, w its radius; x each particle's bubbles a second in it
    };
    static_assert(offsetof(LiquidGpuGlobals, particles) == 240, "LiquidGpuGlobals layout drift");
    static_assert(offsetof(LiquidGpuGlobals, col) == 432, "LiquidGpuGlobals layout drift");
    static_assert(offsetof(LiquidGpuGlobals, mcTri) ==
                          432 + 48 * (kLiquidMaxColliders + kLiquidMaxBoxes + kLiquidMaxFills) + 32 * kLiquidMaxSources,
                  "LiquidGpuGlobals layout drift");
    static_assert(offsetof(LiquidGpuGlobals, binCount) == offsetof(LiquidGpuGlobals, mcTri) + 80, "LiquidGpuGlobals layout drift");
    static_assert(offsetof(LiquidGpuGlobals, vessel) == offsetof(LiquidGpuGlobals, mcTri) + 160, "LiquidGpuGlobals layout drift");
    static_assert(offsetof(LiquidGpuGlobals, body) == offsetof(LiquidGpuGlobals, mcTri) + 160 + 80 * kLiquidMaxVessels +
                                                              8 * kLiquidMaxVesselPoints + 16 + 80,
                  "LiquidGpuGlobals layout drift");
    static_assert(offsetof(LiquidGpuGlobals, body) % 16 == 0, "LiquidGpuGlobals layout drift");
    static_assert(sizeof(LiquidGpuGlobals) == offsetof(LiquidGpuGlobals, body) + 224 * kLiquidMaxBodies + 64 + 16 + 32,
                  "LiquidGpuGlobals layout drift");

    // One frame of one field, resolved on the host so recording reads no field.
    struct LiquidPlan {
        bool          reset  = false;
        bool          sparse = false;// the grid's passes run on the active blocks (not with a sea round the box)
        std::uint32_t steps  = 0;
        std::uint32_t iterations = 60;
        std::uint32_t extrapolation = 3;
        std::uint32_t smoothing     = 2;// rounds of surface smoothing, even (each pair ends back in `surface`)
        // The particles alive at the start of the frame, and after each step's pouring.
        std::uint32_t countBefore = 0;
        struct Pour {
            std::uint32_t step, source, base, n, serial;
        };
        std::vector<Pour> pours;
        std::uint32_t     fills = 0;// on a reset: the fills to seed (their counts are in globals)
        // The whitewater this frame: made, moved and published to the field's positions (when it has a capacity and
        // the field's buffers were given), with its frame's random stream.
        bool              white       = false;
        std::uint32_t     whiteSerial = 0;
        // The sea (GridLiquid::Ocean): open sides, and its surface now and the frame before (2 x gx x gz floats).
        bool               ocean = false;
        std::vector<float> oceanHeights;
        // The surface as a mesh (GridLiquid::surface): its positions and normals by device address (float x 3 a
        // vertex), its capacity (triangles), and the frame's slot of the count's ring. The addresses go into the
        // globals.
        struct Mesh {
            bool          on = false;
            std::uint64_t vertices = 0, normals = 0;
            std::uint32_t capacity = 0, slot = 0;
        } mesh;
        // The bodies (GridLiquid::Body): built this frame (a frame with no step keeps the last one's), their vertices
        // now (4 floats each, all the bodies' in order) for bodyNow, and for bodyWas too on a start (still), their
        // triangles when they changed (else none), and whether any moved since the last frame (each step builds them
        // again where it stands).
        struct Bodies {
            bool                       build = false, still = true, moving = false, rebuild = false;
            int                        target = 0;// the bodyPos_ the vertices now go into
            std::vector<float>         now;
            std::vector<std::uint32_t> triangles;
            std::vector<float>         state;// on a start: every body's state (8 vec4 each), from rest
        } bodies;
        LiquidGpuGlobals  globals{};
    };

    class LiquidPipelines {

    public:
        explicit LiquidPipelines(VulkanContext& ctx);
        ~LiquidPipelines();
        LiquidPipelines(const LiquidPipelines&)            = delete;
        LiquidPipelines& operator=(const LiquidPipelines&) = delete;

        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline solid = VK_NULL_HANDLE, seed = VK_NULL_HANDLE, emit = VK_NULL_HANDLE, p2g = VK_NULL_HANDLE,
                   grid = VK_NULL_HANDLE, diverge = VK_NULL_HANDLE, pressure = VK_NULL_HANDLE, project = VK_NULL_HANDLE,
                   extrapolate = VK_NULL_HANDLE, g2p = VK_NULL_HANDLE, surfaceSplat = VK_NULL_HANDLE,
                   surfaceResolve = VK_NULL_HANDLE, surfaceSmooth = VK_NULL_HANDLE, whiteCount = VK_NULL_HANDLE,
                   scan = VK_NULL_HANDLE, whiteSpawn = VK_NULL_HANDLE, whiteUpdate = VK_NULL_HANDLE,
                   oceanMark = VK_NULL_HANDLE, oceanFree = VK_NULL_HANDLE, oceanNeed = VK_NULL_HANDLE,
                   oceanSpawn = VK_NULL_HANDLE, mcCount = VK_NULL_HANDLE, mcEmit = VK_NULL_HANDLE,
                   mcTail = VK_NULL_HANDLE, mcBubbles = VK_NULL_HANDLE, bin = VK_NULL_HANDLE, pressureArgs = VK_NULL_HANDLE,
                   curvature = VK_NULL_HANDLE, densityProject = VK_NULL_HANDLE, surfaceRedistance = VK_NULL_HANDLE,
                   surfaceLevel = VK_NULL_HANDLE, blocks = VK_NULL_HANDLE, body = VK_NULL_HANDLE, push = VK_NULL_HANDLE,
                   g2pBodies = VK_NULL_HANDLE, surfaceBand = VK_NULL_HANDLE, sort = VK_NULL_HANDLE;
        [[nodiscard]] bool ok() const {
            return oceanSpawn != VK_NULL_HANDLE && mcTail != VK_NULL_HANDLE && mcBubbles != VK_NULL_HANDLE && bin != VK_NULL_HANDLE &&
                   pressureArgs != VK_NULL_HANDLE && curvature != VK_NULL_HANDLE && densityProject != VK_NULL_HANDLE &&
                   surfaceRedistance != VK_NULL_HANDLE && surfaceLevel != VK_NULL_HANDLE && blocks != VK_NULL_HANDLE &&
                   body != VK_NULL_HANDLE && push != VK_NULL_HANDLE && g2pBodies != VK_NULL_HANDLE && sort != VK_NULL_HANDLE;
        }

    private:
        VulkanContext& ctx_;
    };

    class LiquidGrid {

    public:
        // Null when the buffers could not be made. `res` is the cells per axis, `cell` their size (m), `boxMin` the
        // grid's world minimum.
        // `whiteCapacity` is the field's: the whitewater slots, one per field particle.
        static std::unique_ptr<LiquidGrid> create(VulkanContext& ctx, const std::int32_t res[3], float cell,
                                                  const float boxMin[3], std::uint32_t maxParticles,
                                                  std::uint32_t whiteCapacity);
        ~LiquidGrid();
        LiquidGrid(const LiquidGrid&)            = delete;
        LiquidGrid& operator=(const LiquidGrid&) = delete;

        // `fieldPos` / `fieldPrev`: the device addresses of the field's own positions and previous positions, where
        // the whitewater is published (0: no whitewater this frame).
        LiquidPlan plan(const ParticleField& field, std::uint64_t fieldPos, std::uint64_t fieldPrev);
        void       record(VkCommandBuffer cb, const LiquidPipelines& pl, const LiquidPlan& plan);

        [[nodiscard]] bool          ready() const { return ready_; }
        [[nodiscard]] std::uint32_t particleCount() const { return count_; }
        [[nodiscard]] const std::int32_t* resolution() const { return res_; }
        [[nodiscard]] float         cellSize() const { return cell_; }
        [[nodiscard]] const float*  boxMin() const { return box_; }
        // The simulated time the last planned frame advanced (its steps times the step): the interval between the
        // whitewater's previous and current positions.
        [[nodiscard]] float         frameDt() const { return frameDt_; }

        // The surface as a mesh: makes its buffers (the triangle table, the per-cube counts and their scan, the
        // host ring the counts come back through); false when they could not be made.
        bool ensureMesh();
        // The triangles the surface made in the frame that last used ring slot `slot` (read once its fence has
        // been waited: the frame kFramesInFlight back); 0 before any.
        [[nodiscard]] std::uint32_t meshTriangles(std::uint32_t slot) const;
        // Put the surface's mesh in a planned frame: its positions and normals by device address, its capacity (in
        // triangles; the whole of it is drawn, the unmade rest written as NaN), and the frame's ring slot. False
        // (nothing planned) when the mesh's buffers could not be made.
        bool planMesh(LiquidPlan& plan, std::uint64_t vertices, std::uint64_t normals, std::uint32_t capacity,
                      std::uint32_t slot);

        // TEST/AUDIT and the application's surface: the buffers the last recorded frame left. Valid to copy once
        // the device has drained (VulkanRenderer::readGridLiquid).
        struct Buffers {
            VkBuffer particles = VK_NULL_HANDLE;// 5 vec4 per particle slot (sortParticles moves particles between slots)
            VkBuffer velocity  = VK_NULL_HANDLE;// vec4 per face texel, the last step's final velocity
            VkBuffer pressure  = VK_NULL_HANDLE;
            VkBuffer divergence = VK_NULL_HANDLE;// before the projection
            VkBuffer cells     = VK_NULL_HANDLE;
            VkBuffer surface   = VK_NULL_HANDLE;
            // Two vec4 a body (kLiquidMaxBodies), then two for the box's walls and every other solid: the water's impulse
            // on it over the last frame that stepped and that frame's seconds (w), its angular impulse about the body's
            // pivot (the box's middle for the rest). Null before the first frame with a body.
            VkBuffer bodyPush  = VK_NULL_HANDLE;
            // Ten vec4 a body: the pose and motion of one the water moves (liquid_body.comp's pass 4).
            VkBuffer bodyState = VK_NULL_HANDLE;
        };
        [[nodiscard]] Buffers latest() const {
            return {particles_[particlesAt_].handle, vel_[velFinal_].handle, pressure_.handle, divergence_.handle, cells_.handle,
                    surface_.handle, bodyPush_.handle, bodyState_.handle};
        }
        // The bodies the last frame that stepped used (the first of GridLiquid::bodies, in order).
        [[nodiscard]] std::uint32_t bodiesUsed() const { return static_cast<std::uint32_t>(lastHead3_[0]); }

    private:
        explicit LiquidGrid(VulkanContext& ctx) : ctx_(ctx) {}
        void step(VkCommandBuffer cb, const LiquidPipelines& pl, const LiquidPlan& plan, std::uint32_t s,
                  std::uint32_t& count);
        // The band along the open sides (liquid_ocean_*.comp): the sea's water above its surface freed, what is
        // missing below it topped up into the free slots; `everywhere` fills the whole box (the first frame).
        void band(VkCommandBuffer cb, const LiquidPipelines& pl, const LiquidPlan& plan, bool everywhere);
        // Marching cubes over the surface into the plan's mesh (liquid_mc_*.comp); `count` the particles there are.
        void meshSurface(VkCommandBuffer cb, const LiquidPipelines& pl, const LiquidPlan& plan, std::uint32_t count);
        // The live particles among the first `count` slots sorted by block (liquid_bin.comp, liquid_scan.comp), from
        // where they are now, and with the active blocks the blocks near them listed (listBlocks); binCount must have
        // been cleared.
        void binParticles(VkCommandBuffer cb, const LiquidPipelines& pl, std::uint32_t count);
        // The live particles among the first `count` slots moved into the order binParticles has just listed them in,
        // block by block, into the other particle buffer, which every later pass reads (liquid_sort.comp): binSorted
        // then lists their new slots, and the slots past them are dead.
        void sortParticles(VkCommandBuffer cb, const LiquidPipelines& pl, std::uint32_t count);
        // The surface from the particles as they are sorted now (the splat by block, the distance, its smoothing;
        // surfAcc must have been cleared, or with the active blocks the listed blocks' by listBlocks), and with
        // `curvature` its curvature too.
        void makeSurface(VkCommandBuffer cb, const LiquidPipelines& pl, const LiquidPlan& plan, std::uint32_t count,
                         bool curvature);
        // The blocks near the water listed, the ones that left the list put back to air, the listed ones' sums
        // cleared (liquid_blocks.comp), from the particles as binParticles sorted them.
        void listBlocks(VkCommandBuffer cb, const LiquidPipelines& pl);
        // A grid pass: on the listed blocks (sparse_), or on all of them (x, y, z workgroups).
        void gridDispatch(VkCommandBuffer cb, std::uint32_t x, std::uint32_t y, std::uint32_t z) const;
        // The bodies' lattices for time `stepT` from the frame's (liquid_body.comp's three passes, body by body).
        void buildBodies(VkCommandBuffer cb, const LiquidPipelines& pl, const LiquidPlan& plan, float stepT, bool withFree);
        // The step's push on the bodies (summed by liquid_push.comp and liquid_g2p.comp) added to the frame's, and the
        // bodies the water moves moved by it (liquid_body.comp's passes 3 and 4).
        void pushOfWater(VkCommandBuffer cb, const LiquidPipelines& pl, const LiquidPlan& plan);
        // The bodies' buffers for this many vertices, triangles and voxels, made at the first frame that has a body,
        // with room to spare (they are never made again: a frame that needs more drops bodies or coarsens voxels).
        bool ensureBodies(std::size_t vertices, std::size_t triangles, std::size_t voxels);

        VulkanContext& ctx_;
        std::int32_t   res_[3]{};
        float          cell_ = 0.f;
        float          box_[3]{};
        std::uint32_t  maxParticles_ = 0;
        Buffer         globals_{}, particles_[2]{}, accum_{}, vel_[2]{}, pressure_{}, divergence_{}, cells_{}, solid_{}, solidNode_{},
                surfAcc_{}, surface_{}, whiteState_{}, whiteCount_{}, whiteOffset_{}, whiteBlocks_{}, oceanHeights_{},
                freeList_{}, deadBlocks_{}, cellNeed_{}, needOffset_{}, needBlocks_{}, bandStats_{}, mcTri_{},
                mcCount_{}, mcOffset_{}, mcBlocks_{}, meshRing_{}, binCount_{}, binOffset_{}, binBlocks_{}, binRank_{},
                binSorted_{}, pList_{}, pArgs_{}, curvature_{}, densityQ_{}, densityRhs_{}, columns_{}, blockFlags_{},
                blockList_{}, resetList_{}, blockArgs_{}, surfTmp_{}, mcPhi_{}, bodyPos_[2]{}, bodyTri_{}, bodyKey_{},
                bodyWind_{}, bodyField_{}, bodyPush_{}, bodyState_{},
                bodyImpulse_{}, blockAir_{}, blockBand_{};
        int            particlesAt_ = 0;// which of particles_ holds the water: sortParticles moves it to the other
        std::uint32_t  sinceSort_   = 0;// the steps since sortParticles
        // The bodies: the room their buffers were made with, which of bodyPos_ holds the vertices now (the other the
        // last frame's), the triangles bodyTri_ holds, the vertices the last frame that stepped gave (4 floats
        // each), the lattices that frame built (a frame with no step reads them), and whether the buffers failed.
        std::size_t                bodyVertCap_ = 0, bodyTriCap_ = 0, bodyVoxCap_ = 0;
        int                        bodyCur_     = 0;
        std::vector<std::uint32_t> bodyTriUploaded_;
        std::vector<float>         lastBodyPos_;
        std::vector<std::size_t>   lastBodyCounts_;// each body's vertices that frame
        LiquidGpuGlobals::Body     lastBody_[kLiquidMaxBodies]{};
        float                      lastHead3_[4]{};
        bool                       bodiesFailed_ = false, warnedBodies_ = false;
        std::uint32_t  blocks_[4]{};// blocks of 8 x 4 x 4 cells per axis (over the faces), all of them
        bool           sparse_        = false;// this frame's grid passes run on the listed blocks
        bool           meshOnLast_    = false;// the last frame made the mesh
        std::uint64_t  meshVertices_  = 0;    // the buffer it made it in, and its capacity
        std::uint32_t  meshCapacity_  = 0;
        std::uint32_t  bins_[4]{};// blocks of kBin^3 cells per axis, all of them
        std::uint32_t* meshRingPtr_    = nullptr;// meshRing_ mapped
        bool           mcTriUploaded_ = false;
        std::vector<float> lastHeights_;// the sea's surface the last frame was given (the "before" of the next)
        std::vector<float> lastVessels_;// the vessels' poses the last frame that stepped was given: position, quaternion
        std::uint32_t  whiteCapacity_ = 0;
        float          frameDt_       = 0.f;
        std::uint32_t  whiteSerial_   = 0;
        int            velFinal_ = 1;
        bool           ready_    = false;
        // The field's clock, its particle count and its pouring.
        bool           clockStarted_ = false;
        double         lastTime_     = 0.0;
        std::uint64_t  seenResets_   = 0;
        std::uint32_t  count_        = 0;
        std::uint32_t  serial_       = 0;
        std::vector<double> pourOwed_;// particles each source owes, the fraction carried from step to step
        bool           warnedCaps_ = false, warnedFull_ = false, warnedVessels_ = false;
    };

}// namespace threepp::vulkan

#endif
