// ProbeGI — world-space irradiance probe grid (DDGI-lite) for the deferred
// renderer's multi-bounce GI.
//
// Owns 32×16×32 grids of SH-L1 irradiance probes — ONE fitted to the scene
// AABB (cell-centered), or, where the app asked for them (setCascades) and
// the fit would space probes more than kSceneFitMaxSpacing apart, camera-
// centred, toroidally addressed cascades at kCascadeBaseSpacing·4^c (a
// harbour, a fjord: the scene fit put one probe every 2.5 km there, and the
// deferred shade's indirect term had nothing to tap) — and the
// probe_update.comp compute pass that refreshes
// a round-robin window of probes each frame: 64 rays per probe via ray query,
// hits shaded with deferred_shade.comp's giRadiance logic (direct analytic
// lights + emissive NEE) plus a probe-grid feedback tap — the tap makes the
// cache converge to the multi-bounce fixed point over a few grid sweeps.
// deferred_shade.comp samples the same SH buffer at its GI-ray hit points
// (bindings 36/37), which is what lets enclosed interiors (the Sponza
// ground-floor corridors) receive courtyard light instead of rendering
// near-black off the 1-bounce gather. Each probe also carries an 8×8
// octahedral map of ray-hit distance moments (mean/mean²) that the sampler
// Chebyshev-tests per tap (DDGI visibility, Majercik et al. 2019) so probes
// on the far side of a wall can't leak irradiance through it.
//
// Follows the SkinningPipeline / EnvPrefilter house pattern: one class, own
// pipeline + descriptor pool, recordDispatch(cb, ...). Buffers exist from
// construction (the SH store is ~1 MB) so the deferred set can always bind
// them; the grid UBO's `enabled` flag gates all sampling when the feature is
// off (VulkanRenderer::setProbeGI, default ON).

#ifndef THREEPP_VULKAN_PROBE_GI_HPP
#define THREEPP_VULKAN_PROBE_GI_HPP

#include "threepp/renderers/vulkan/RenderGraph.hpp"
#include "threepp/renderers/vulkan/SpirvReflect.hpp"
#include "threepp/renderers/vulkan/VulkanResources.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <functional>
#include <vector>

namespace threepp::vulkan {

    class VulkanContext;

    class ProbeGI {

    public:
        // Grid resolution (probes per axis) — 16384 probes, 64 B each = 1 MB.
        static constexpr uint32_t kDimX = 32, kDimY = 16, kDimZ = 32;
        static constexpr uint32_t kProbeCount = kDimX * kDimY * kDimZ;
        // Rays per probe — must match probe_update.comp's local_size_x.
        static constexpr uint32_t kRaysPerProbe = 64;
        // Chebyshev depth map: kDepthRes² octahedral texels per probe, each
        // packHalf2x16(mean, mean²) ray-hit distance. Must match
        // probe_common.glsl's kProbeDepthRes; texel count must equal
        // kRaysPerProbe (one thread per texel in the update's blend).
        static constexpr uint32_t kDepthRes    = 8;
        static constexpr uint32_t kDepthTexels = kDepthRes * kDepthRes;
        // The atlas the shade samples (probe_common.glsl, "Probe depth atlas"):
        // a bordered tile per probe, kTilesPerRow to a row, 128 rows a window.
        static constexpr uint32_t kTile        = kDepthRes + 2;
        static constexpr uint32_t kTilesPerRow = 128;
        static constexpr uint32_t kAtlasWidth  = kTilesPerRow * kTile;
        static constexpr uint32_t kAtlasHeight = kProbeCount / kTilesPerRow * kTile;// of one window
        // Round-robin budget: the full grid refreshes every
        // kProbeCount / kProbesPerFrame = 8 frames. 2048 × 64 = 131 k rays
        // per frame — well inside the ~1 ms probe budget on an RTX 4070.
        static constexpr uint32_t kProbesPerFrame = 2048;
        // WARM-UP (env THREEPP_VK_PROBE_WARMUP, on by default; =0 restores the
        // flat budget and the shader's flat history cap, and no replace phase):
        // for kWarmupFrames frames after a full clear (a grid fit, invalidateHistory) every frame
        // updates kWarmupBoost × kProbesPerFrame probes with their blend held at
        // 1/4 or more for the first half and 1/8 for the second (probeFlags bits
        // 6 and 5), so the grid fills and its bounce light
        // builds up within about a second, not over the ~10 s a still room
        // visibly kept brightening (probe_update.comp's HISTORY RAMP is the
        // rest). Costs that many times the probe pass for those frames, which
        // come right after a load anyway.
        static constexpr uint32_t kWarmupFrames = 120;
        static constexpr uint32_t kWarmupBoost  = 8;
        // REPLACE PHASE: the frame of a full clear runs kReplaceUpdates updates
        // of the whole grid back to back, each REPLACING a probe's radiance with
        // what its rays measured (update flags bit 4) instead of averaging it in.
        // Each update is one step of the bounce iteration and adds the next
        // bounce outright, so the grid holds its bounce light before the first
        // frame is shaded; the warm-up above then averages the noise of that
        // last update away. The depth moments and the validity measure geometry,
        // which does not climb, and average over the sixteen.
        //
        // The grid used to climb over the warm-up instead, and every
        // screen-space history averaged the frames it was dark in: Ray
        // Reconstruction kept them for seconds (a camera cut at frame 64 lifted
        // the research-scenes bathroom's bounce-lit areas from 0.941 to 0.990 of
        // their settled level at once), so the kitchen read 0.716 of its settled
        // level at frame 1 and 0.958 at frame 128. Now 0.986 at frame 1 and
        // 0.996 from frame 5; the bathroom 0.674 -> 0.979 at frame 1. Spread
        // over the first frames instead, the grid needed a history restart when
        // it was done, and Ray Reconstruction drew that frame visibly smeared.
        // The cost is that one frame: 16 updates of the whole grid, 10-14 ms of
        // probe pass on an RTX 5080 in those rooms against 0.7 ms (a cascade
        // layout pays it per window), on a load, a reset or a grid re-fit, which
        // now swaps the old grid's light for the new one's where it went dark
        // and climbed back for seconds.
        static constexpr uint32_t kReplaceUpdates = 16;
        // Camera-centred cascades (layout Cascades): up to kCascadesMax
        // windows of kProbeCount probes each, finest first, back to back in
        // the SH and depth stores. Spacing kCascadeBaseSpacing·4^c, so 1, 4
        // and 16 m by default: 32×16×32 m around the camera at 1 m, then
        // 128×64×128 m, then 512×256×512 m. A fourth cascade (64 m, a
        // 2048×1024×2048 m window) is there on request. The scene-fit grid is
        // cascade 0 alone, and it is the default for every scene: cascades are
        // opt-in (setCascades), because every window is updated every frame
        // and the shade taps a parent window and gathers beyond the coarsest
        // one (vulkan_ocean, RTX 4060 Laptop, 1600×900, three cascades: probe
        // update 0.36 -> 0.94 ms, shade 6.6 -> 7.8 ms). Env overrides (read
        // once at construction):
        //   THREEPP_VK_PROBE_CASCADES       cascade count 0..4, 0 = scene fit always; when set it wins over setCascades
        //   THREEPP_VK_PROBE_CASCADE_BASE   finest spacing, metres
        //   THREEPP_VK_PROBE_SCENE_FIT_MAX  the scene fit's largest allowed spacing, metres
        // The SH and depth stores hold one window until more are asked for.
        static constexpr uint32_t kCascadesMax         = 4;
        static constexpr uint32_t kCascadesDefault     = 0;
        static constexpr float    kCascadeBaseSpacing  = 1.f;
        static constexpr float    kSceneFitMaxSpacing  = 2.f;
        enum class Layout { SceneFit, Cascades };

        // Wall-artifact levers (2026-11-08, gltf-research-scenes bathroom2: a
        // diamond lattice on flat walls and scalloped fringes along ledges, all
        // from the probe field). ON by default: the shaped scene fit (v = 2) and
        // the final gather; the others are off. Env overrides, read once at
        // construction:
        //   THREEPP_VK_PROBE_FIT_SHAPE=v   scene fit with near-cubic cells: the
        //       kProbeCount budget split by the AABB's proportions instead of a
        //       fixed 32×16×32, no axis below 1/v of its fixed count. 1 = the
        //       fixed grid. bathroom2's room + shell got 1.2 × 2.5 × 2.4 m cells
        //       from the fixed grid, and the probes behind its walls drew their
        //       lattice on them; shaped it is 20×21×39 at ~1.9 m and the walls
        //       are clean. Fully cubic (a large v) took the teapot on its 160 m
        //       floor from 16 vertical layers to 3 and blotched its base; the
        //       floor of half the fixed count keeps 8 and the base as it was.
        //   THREEPP_VK_PROBE_BIAS=k        the lookup point's offset off the
        //       surface, in cells (default 0.25)
        //   THREEPP_VK_PROBE_BIAS_AXIS=1   measure that offset in the cell size
        //       ALONG the surface normal, not the smallest spacing (no change on
        //       cubic cells)
        //   THREEPP_VK_PROBE_RELOCATE=f    DDGI probe relocation: every update
        //       moves its probe (within 0.45 of a cell) out of geometry it sits
        //       inside and to at least f × min spacing from the nearest surface
        //   THREEPP_VK_PROBE_FINAL_GATHER=0  turns OFF the final gather (on by
        //       default): the probe field is no longer the visible surface's
        //       indirect light. Every denoised pixel takes its indirect from its
        //       own GI rays (the per-pixel gather), and the probes light only
        //       where those rays land (the bounces after the first), so the
        //       grid's errors reach the screen averaged over a hemisphere of hits
        //       instead of drawn onto the wall. No grid shape removes those
        //       errors; this keeps them off the screen. bathroom2 lost its
        //       lattice and scallops, in stills and in motion. Cost: the gather
        //       the no-probe path always paid, on pixels the probes used to fill
        //       ray-free (RTX 5080, 1280×720, bathroom2: +0.76 ms GPU with DLSS
        //       Ray Reconstruction, +1.8 ms with the SVGF denoiser).
        static constexpr float kBiasScaleDefault = 0.25f;
        static constexpr float kFitShapeDefault  = 2.f;
        static constexpr bool  kFinalGatherDefault = true;

        // Makes a storage + sampled image and leaves it in GENERAL.
        using MakeImageFn = std::function<Image2D(uint32_t w, uint32_t h, VkFormat format, const char* name)>;

        ProbeGI(VulkanContext& ctx, uint32_t framesInFlight, MakeImageFn makeImage);
        ~ProbeGI();
        ProbeGI(const ProbeGI&) = delete;
        ProbeGI& operator=(const ProbeGI&) = delete;

        // Per-scene inputs — the subset of DeferredShade's set the probe rays
        // need (TLAS + lights + env + material/geometry/emissive buffers).
        // Call whenever rewriteDeferredDescriptors runs (TLAS rebuild, env
        // swap, buffer reallocation); idempotent.
        struct DescriptorWriteInputs {
            const VkBuffer* lightsUbo   = nullptr;// [framesInFlight]
            VkImageView     envView     = VK_NULL_HANDLE;// prefiltered PMREM
            VkSampler       envSampler  = VK_NULL_HANDLE;
            VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
            const VkBuffer* materialBuf = nullptr;// [framesInFlight] MaterialDesc[]
            const VkBuffer* geomDescBuf = nullptr;// [framesInFlight] GeometryDesc[] (ringed for lean patches)
            const VkDescriptorImageInfo* materialTex = nullptr;// bindless array
            uint32_t        materialTexCount = 0;
            const VkBuffer* emissiveTriBuf = nullptr;// [framesInFlight] EmTri[]
            const VkBuffer* clusterLights  = nullptr;// [framesInFlight] GpuClusterLight[]
        };
        // onlyFrame >= 0 rewrites just that frame-in-flight slot's set (kept in
        // lockstep with DeferredShade's per-FIF refresh); < 0 rewrites all slots.
        void rewriteDescriptors(const DescriptorWriteInputs& in, int onlyFrame = -1);

        // Rebind just the emissive-triangle buffer for one frame (the per-frame
        // buffer grows) — mirrors DeferredShade::rewriteEmissive.
        void rewriteEmissive(uint32_t frame, VkBuffer emissiveTriBuf);

        // Fit the grid to the scene's world AABB (probes at cell centers,
        // spacing = extent/dims per axis, min-clamped so a degenerate axis
        // doesn't collapse the grid). Schedules a zero-fill of the SH store
        // on the next recordDispatch — stale radiance from the previous fit
        // must not bleed into the new layout. A scene whose fit would space
        // probes more than kSceneFitMaxSpacing apart switches the layout to
        // camera-centred cascades instead (and back, when it shrinks).
        void setGridBounds(const float aabbMin[3], const float aabbMax[3]);
        [[nodiscard]] Layout   layout() const { return layout_; }
        [[nodiscard]] uint32_t cascadeCount() const { return cascadeCount_; }
        // How many cascades a scene too large for one grid gets: 0 keeps the
        // scene fit for every scene, 1..kCascadesMax asks for that many
        // windows. The grid goes back to unfitted, so the caller re-fits
        // (setGridBounds), which picks the layout for the new count. Returns
        // true when the SH and depth stores were reallocated to hold the
        // count: the device must be idle for the call, and every set that
        // binds shBuffer() / depthBuffer() has to be rewritten after it. The
        // stores never shrink. No-op while THREEPP_VK_PROBE_CASCADES is set.
        bool setCascades(uint32_t count);
        [[nodiscard]] uint32_t cascadesWanted() const { return cascadesWanted_; }
        [[nodiscard]] bool     cascadesPinned() const { return cascadesPinned_; }
        // Cascades follow the primary camera: once per frame, BEFORE
        // updateGridUbo, with the primary camera's world position. A window
        // moves by whole cells when the camera leaves its middle cell; the
        // slots the window keeps hold their world cells and their history, the
        // entering slots are reset by the next recordDispatch (the shader's
        // scroll mode). No-op for the scene-fit layout.
        void recentre(const float camPos[3]);
        // Zero the SH store, validity and history on the next dispatch, exactly
        // as a fresh grid fit does: probes bootstrap with alpha = 1 instead of
        // blending into whatever the store held. Part of the renderer's
        // resetTemporalHistory().
        void invalidateHistory() {
            needsClear_ = true;
            // The update cursor is temporal state as well: it advances by
            // kProbesPerFrame per frame, so its phase encodes how many frames
            // preceded the reset, and two captures that began after different
            // frame counts would update different probe slices on the same
            // window frame.
            probeOffset_ = 0;
            // Same argument for the update counter, and it is the stronger
            // half: it is the shader's `frame`, so it seeds every probe ray and
            // rotates the ray sphere. Left running, a reset grid rebuilt itself
            // from a different set of directions depending on how many frames
            // preceded the reset, and two runs of the same scene in one process
            // could not produce the same grid. setGridBounds already zeroed
            // both; this path zeroed only the cursor.
            updateCounter_ = 0;
            // The clear above already forces a full prev refresh; this keeps
            // the two facts from having to be reasoned about together.
            haveWindow_ = false;
            // Cascades are re-placed on the next recentre; the full clear
            // above supersedes any pending scroll reset.
            cascadesPlaced_ = false;
            scrollPending_  = false;
        }
        [[nodiscard]] bool gridFitted() const { return gridFitted_; }
        // The visible surface gathers with rays of its own and the probes light
        // where those land; false: the probe tap is its indirect.
        [[nodiscard]] bool finalGather() const { return finalGather_; }
        // The fitted grid, or with cascades the FINEST window: the first probe's
        // world position and the step between probes (window coordinate
        // (i, j, k) sits at origin + (i, j, k) · spacing).
        [[nodiscard]] const float* gridOrigin() const { return gridOrigin_; }
        [[nodiscard]] const float* gridSpacing() const { return gridSpacing_; }
        // Probes per axis of the grid gridOrigin/gridSpacing describe: the
        // fixed 32×16×32, or the shaped scene fit (THREEPP_VK_PROBE_FIT_SHAPE).
        void gridDims(int out[3]) const {
            for (int a = 0; a < 3; ++a) out[a] = static_cast<int>(gridDims_[a]);
        }

        // Upload this frame's grid UBO (origin/spacing/dims + the sampling
        // enable). Call every frame BEFORE recording — deferred_shade reads
        // the same UBO at binding 37.
        void updateGridUbo(uint32_t frame, bool enabled);

        // Record the round-robin probe update (kProbesPerFrame workgroups ×
        // kRaysPerProbe rays). The caller provides the AS-build→compute
        // barrier before and the probe-write→shade-read barrier after.
        // fastBlend: the scene's lighting just stepped (a light switched);
        // this update's probes take the fast blend unconditionally.
        // cutoutTest: the probe rays alpha-test cutouts (flags bit 3), the
        // renderer's !indirectOpaqueCutouts; no default here, the renderer's
        // knob is the one place that decides it.
        void recordDispatch(VkCommandBuffer cb, uint32_t frame,
                            uint32_t emissiveCount, float emissiveTotalPower,
                            bool shadows, uint32_t envMipCount, bool fastBlend,
                            bool cutoutTest);

        // For DeferredShade's descriptor write (bindings 36/37/54).
        // Render-graph declaration of recordDispatch: its descriptor set as
        // reflected from probe_update.comp, plus the SH and depth stores and
        // their snapshots, which it also clears and copies (transfer). Its
        // barriers between clear, snapshot and dispatch stay inside it.
        void declare(rg::RenderGraph& graph, rg::PassBuilder& pass, uint32_t frame) const;

        [[nodiscard]] VkBuffer shBuffer() const { return shBuf_.handle; }
        [[nodiscard]] const VkBuffer* gridUbos() const { return gridUboHandles_.data(); }
        [[nodiscard]] VkBuffer depthBuffer() const { return depthBuf_.handle; }
        // For DeferredShade's binding 100, in GENERAL; replaced with the stores.
        [[nodiscard]] VkImageView depthAtlasView() const { return depthAtlas_.view; }

    private:
        VulkanContext& ctx_;
        uint32_t       framesInFlight_;

        // kProbeCount × 4 × vec4 SH-L1 store per cascade, then ONE vec4 per
        // probe slot of the whole store: the probe's relocation offset (xyz,
        // world units from its grid point; 0 unless relocation is on). The
        // offsets ride in this buffer, after every SH record, so the readbacks
        // of the SH region and every existing index stay as they were, and the
        // update's snapshot copies carry them with no binding of their own.
        Buffer                shBuf_{};
        Buffer                depthBuf_{};// kProbeCount × kDepthTexels × uint Chebyshev depth
        // Start-of-dispatch snapshots (recordDispatch copies canonical → prev
        // before every update). The update's feedback tap / EMA history reads
        // go here, its writes to the canonical stores above — race-free, so
        // two same-seed runs produce bit-identical grids. Consumers keep
        // reading the canonical stores; no plumbing outside this class.
        Buffer                prevShBuf_{};
        Buffer                prevDepthBuf_{};
        MakeImageFn           makeImage_;
        Image2D               depthAtlas_{};// rg16f: the depth store, bordered
        std::vector<SpirvBinding> refl_;// probe_update.comp's bindings
        std::vector<Buffer>   gridUbos_;        // [framesInFlight]
        std::vector<VkBuffer> gridUboHandles_;  // handles view for DeferredShade

        VkDescriptorSetLayout dsLayout_   = VK_NULL_HANDLE;
        VkPipelineLayout      pipeLayout_ = VK_NULL_HANDLE;
        VkPipeline            pipe_       = VK_NULL_HANDLE;
        VkDescriptorPool      descPool_   = VK_NULL_HANDLE;
        std::vector<VkDescriptorSet> sets_;// [framesInFlight]

        float    gridOrigin_[3]  = {0.f, 0.f, 0.f};
        float    gridSpacing_[3] = {1.f, 1.f, 1.f};
        bool     gridFitted_     = false;
        // Probes per axis and their product for the current layout. Cascades
        // always use kDim*; the scene fit shapes them within fitShape_ (1 = the
        // fixed grid).
        uint32_t gridDims_[3]    = {kDimX, kDimY, kDimZ};
        uint32_t probeCount_     = kProbeCount;
        float    fitShape_       = kFitShapeDefault;// env THREEPP_VK_PROBE_FIT_SHAPE, 1 = fixed grid
        float    biasScale_      = kBiasScaleDefault;// env THREEPP_VK_PROBE_BIAS
        bool     biasAxis_       = false;           // env THREEPP_VK_PROBE_BIAS_AXIS
        float    relocMinFront_  = 0.f;             // env THREEPP_VK_PROBE_RELOCATE, 0 = off
        bool     finalGather_    = kFinalGatherDefault;// env THREEPP_VK_PROBE_FINAL_GATHER, 0 = the probe tap
        bool     warmup_         = true;            // env THREEPP_VK_PROBE_WARMUP, 0 = flat budget + history cap
        uint32_t warmupLeft_     = 0;               // frames of boosted updates left after the last full clear
        // Layout state. cascadeCount_ is 1 for the scene fit, whose window is
        // cascade 0 with base 0. For cascades: per window, the world position
        // of window coordinate (0,0,0), the spacing, the world cell of (0,0,0)
        // and that cell before the last scroll (== cBase_ once the scroll
        // reset has been recorded).
        Layout   layout_         = Layout::SceneFit;
        uint32_t cascadeCount_   = 1;
        float    cOrigin_[kCascadesMax][3]{};
        float    cSpacing_[kCascadesMax][3]{};
        int32_t  cBase_[kCascadesMax][3]{};
        int32_t  cPrevBase_[kCascadesMax][3]{};
        bool     cascadesPlaced_ = false;// recentre has placed the windows since the layout was chosen
        bool     scrollPending_  = false;// a window moved: the next recordDispatch resets the entering slots
        uint32_t cascadesWanted_ = kCascadesDefault;// setCascades, or env THREEPP_VK_PROBE_CASCADES
        bool     cascadesPinned_ = false;// the env var set the count: setCascades is a no-op
        uint32_t storeCascades_  = 0;    // windows the SH and depth stores hold
        float    cascadeBase_    = kCascadeBaseSpacing;// env THREEPP_VK_PROBE_CASCADE_BASE
        float    sceneFitMax_    = kSceneFitMaxSpacing;// env THREEPP_VK_PROBE_SCENE_FIT_MAX
        bool     needsClear_     = true;// zero the SH store on first dispatch
        uint32_t probeOffset_    = 0;   // round-robin cursor
        uint32_t updateCounter_  = 0;   // rotates the per-probe ray sphere
        // The window the LAST dispatch wrote — the only place the canonical
        // stores can differ from the prev snapshots, and therefore the only
        // part the next dispatch's snapshot has to copy. haveWindow_ false
        // means "prev is not known to match": copy everything.
        uint32_t lastOffset_     = 0;
        uint32_t lastCount_      = 0;
        bool     haveWindow_     = false;

        void createPipeline();
        void createDescriptorPool();
        void createStores(uint32_t cascades);
        void destroyStores();
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_PROBE_GI_HPP
