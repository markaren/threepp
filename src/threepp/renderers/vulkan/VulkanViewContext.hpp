// VulkanViewContext — everything a single camera's render owns: its G-buffer
// and every temporal accumulator hanging off it, the per-frame-in-flight
// buffers that describe the camera to the GPU, and the host-side temporal
// bookkeeping that makes a camera CUT distinguishable from a camera MOVE.
// Split out of VulkanCoreImpl.hpp; each struct is aliased back into
// VulkanRenderer::Impl at its original spot so every reference site — Impl's
// own methods and the VulkanCore*.cpp TUs — is unchanged.
//
// ViewContext embeds RasterGbufImages by value, so that one stays first.

#ifndef THREEPP_VULKAN_VIEW_CONTEXT_HPP
#define THREEPP_VULKAN_VIEW_CONTEXT_HPP

#include "VulkanImplCommon.hpp"
#include "VulkanGpuLayouts.hpp"// DrawInfoGpu (the prep scratch)
#include "VulkanResources.hpp"
#include "VulkanSceneTypes.hpp"// DrawGroup (indirect-skip cache)
#include "BillboardHdrLayer.hpp"
#include "BloomPass.hpp"
#include "DeferredShade.hpp"
#include "OcclusionCull.hpp"// CullMeta (the prep scratch)
#include "ShadowMapPass.hpp"
#include "PostComposite.hpp"
#include "TaaResolve.hpp"
#if defined(THREEPP_WITH_DLSS)
#include "DlssUpscaler.hpp"
#endif

#include "threepp/cameras/Camera.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace threepp {
    class ParticleField;
}

namespace threepp::vulkan::impl {

    // ── Hybrid raster G-buffer prepass ──────────────────────────────────
    // Replaces the old PT primary-ray traversal: raster writes
    // depth/normal/motion/IDs into per-frame attachments; the deferred
    // shade reads them and starts its ray-query work at bounce 1.
    // Eliminates moving-object shake from stochastic primary-ray jitter
    // and makes primary visibility deterministic per pixel. AA happens
    // via TAA on top of raster, not as Monte Carlo on the primary ray.
    // Disabled by default until the integration is validated end-to-end
    // (stage 1).
    struct RasterGbufImages {
        Image2D       normal;       // rgba16f — world-space normal in xyz, .w = linear roughness
        Image2D       motion;       // rgba16f — NDC delta in .rg, .ba reserved
        Image2D       ids;          // rgba32ui — instanceCustomIndex/meshID/flags/reserved
        Image2D       uv;           // rgba16f — material UV in .rg
        Image2D       albedo;       // rgba8 unorm — linear base colour in .rgb, metalness in .a (raster-first deferred input)
        Image2D       indirect;     // rgba16f — demodulated diffuse-indirect irradiance (deferred denoiser scratch; STORAGE, not an attachment)
        Image2D       momentsSq;    // rg32f — .r = temporally-accumulated E[L²] of the indirect luminance (SVGF variance: var = E[L²] - lum(indirect)²; r32 because the square overflows fp16 at lum≈256); .g = GI content-change trend (antilag: stale moving-object contact-darkening/bounce fades at content rate); STORAGE+SAMPLED, ping-ponged like indirect
        Image2D       atrousA;      // rgba16f — SVGF multi-pass à-trous ping-pong (rgb=GI, a=variance); STORAGE scratch
        Image2D       atrousB;      // rgba16f — SVGF multi-pass à-trous ping-pong (the other half)
        Image2D       reflect;      // rgba16f — sharp 1-mirror-ray reflection radiance (.rgb), demodulated; roughness-blurred by the reflection denoise. STORAGE
        Image2D       reflAux;      // rgba16f — reflection-denoiser auxiliary (ping-pong, mirrors `reflect`: STORAGE write + SAMPLED prev-frame read)
        Image2D       shadowVis;    // rgba16f — denoised-shadow channel accumulator (.x=visibility ratio, .y=E[R²], .z=histLen, .w=trend); STORAGE + SAMPLED, ping-ponged like indirect
        Image2D       directU;      // rgba16f — unshadowed analytic direct (dir/point/spot) for the denoise recombine (U × R̃); STORAGE, current frame only
        Image2D       demodColor;   // rgba16f — per-pixel demodulation colour the GI recombine multiplies the filtered diffuse irradiance by (base diffuse, sheen lobe, env-specular share); STORAGE, current frame only
        Image2D       shadowAtrousA;// rg16f — shadow-ratio à-trous ping-pong (x=R, y=variance); STORAGE scratch
        Image2D       shadowAtrousB;// rg16f — shadow-ratio à-trous ping-pong (the other half)
        Image2D       froxelScatter;// rgba16f 3D (128×72×64, FIXED size) — froxel in-scatter accumulator (.a=histLen); STORAGE + SAMPLED, ping-ponged like indirect
        Image2D       froxelLut;    // rgba16f 3D — front-to-back-integrated volumetric LUT; STORAGE (integrate) + SAMPLED (shade, trilinear)
        Image2D       cloudColor;   // rgba16f HALF-res — cloud march result (rgb=in-scatter, a=transmittance); STORAGE (march) + SAMPLED (shade upsample + prev-fif reproject), ping-ponged
        Image2D       cloudAux;     // rg16f HALF-res — cloud mean-depth (.r) + temporal histLen (.g); STORAGE (march) + SAMPLED (prev-fif history), ping-ponged
        Image2D       cloudShadow;  // r8 512² (FIXED) — top-down cloud transmittance over an 8 km camera-centred square; STORAGE (shadow pass) + SAMPLED (surface/froxel/water sun); regenerated per frame
        Image2D       cloudSky;     // rgba16f 520x196 (FIXED) — the cloud layer as a panorama, seven levels (cloud_sky_map.glsl); STORAGE (cloud_sky) + SAMPLED (shade reflections + prev-fif history), ping-ponged
        Image2D       rtao;         // rgba16f HALF-res — RT ambient occlusion (rgb=bentN*0.5+0.5, a=ao); STORAGE (rtao pass) + SAMPLED (shade upsample + prev-fif reproject), ping-ponged
        Image2D       fogHalf;      // rgba16f HALF-res, the sun fog march (setFogMarchHalfRes): rgb in-scatter, a = leg length; STORAGE (fog_march) + SAMPLED (shade upsample + prev-fif history), ping-ponged
        // The half-res GI gather's; 1x1 while this view runs none
        // (VulkanRenderer::Impl::ensureGiHalfImages).
        Image2D       giHalf;       // rgba16f HALF-res, its rays: rgb light, a = see gi_gather.comp, -1 none; in the fast mode what fast_light.comp says; STORAGE, current frame only, one copy for every slot
        Image2D       giHalfDir;    // rgba8 snorm HALF-res, the direction that light came from; STORAGE, current frame only, one copy for every slot
        Image2D       giGuide;      // r16f, 16x16 texels for each 16x16-pixel tile: the light the tile has had from 256 directions, a running mean; STORAGE + SAMPLED (prev-fif), ping-ponged
        Image2D       rtaoAux;      // rgba16f HALF-res — RTAO temporal aux (.r=histLen, .g=E[ao^2], .b=near-field ao, .a=skyVis); STORAGE (rtao pass) + SAMPLED (prev-fif history), ping-ponged
        Image2D       splatDepth;   // r32f — Gaussian-splat expected view distance in world units, 0 where no cloud owns the pixel (SplatPass); FULL-RES only under setSplatDepthAov, 1x1 otherwise. STORAGE + TRANSFER (clear + AOV copy), GENERAL for its whole life
        // DLSS Ray Reconstruction's guides, written by the shade's kRayRecon
        // permutation and read by the DLSSD evaluate in the same frame:
        // diffuse albedo (rgba8), specular albedo (rgba16f), signed normal +
        // linear roughness (rgba16f), specular hit distance (r16f). STORAGE,
        // current frame only, one copy for every slot like demodColor; render
        // extent while RR runs on the primary view, 1x1 otherwise
        // (VulkanRenderer::Impl::ensureRrGuides).
        Image2D       rrDiffuseAlbedo;
        Image2D       rrSpecularAlbedo;
        Image2D       rrNormalRough;
        Image2D       rrHitDist;
        Image2D       depth;        // d32_sfloat — JITTERED projection (matches color attachments above; consumed by the deferred shade + TAA)
        // Hybrid raster overlay's UNJITTERED depth attachment. Filled by
        // an extra depth-only prepass (overlay_depth.vert) right after
        // the main G-buffer pass. The wireframe overlay reads it as a
        // depth attachment so its depth test compares unjittered z
        // against unjittered z and doesn't shimmer between frames. When
        // the only overlay content is ParticleField billboards it is
        // filled from `depth` instead, resampled by one fullscreen
        // triangle (overlay_depth_import.frag): a soft sprite drawn
        // outside TAA does not need the jitter-exact occluder.
        Image2D       unjitDepth;   // d32_sfloat — UNJITTERED projection
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
        uint32_t      width = 0;
        uint32_t      height = 0;

        // ── MSAA raster targets (only allocated when gbufMsaaSamples_ > 1) ──
        // True multisampled siblings of normal/motion/ids/uv/albedo/depth,
        // rasterized at VK_SAMPLE_COUNT_{2,4}_BIT. The single-sample images
        // above stay allocated unchanged and become the RESOLVE TARGETS: every
        // existing consumer (DeferredShade, TaaResolve, the shade's hybrid
        // set, debug blit) keeps reading them, unaware MSAA is involved. gbuf_resolve
        // (GbufResolve.{hpp,cpp}) picks the per-pixel dominant sample (majority
        // instance id, reversed-Z-nearest tie-break) and writes it into the
        // single-sample images; a tiny depth-only fullscreen pass resolves depth
        // (compute can't write a depth-aspect image). See setGbufferMsaa.
        Image2D       normalMS;
        Image2D       motionMS;
        Image2D       idsMS;
        Image2D       uvMS;
        Image2D       albedoMS;
        Image2D       depthMS;
        VkFramebuffer framebufferMS = VK_NULL_HANDLE;// MS render target (rasterGbufRenderPassMS)
    };

    // A visible ParticleField's DrawInfo record, for the particle pipeline's
    // push-constant index (buildIndirectDrawData).
    struct ParticleDrawSlot {
        const ParticleField* field   = nullptr;
        uint32_t             drawIdx = 0;                    // index into the DrawInfo SSBO
        VkCullModeFlags      cull    = VK_CULL_MODE_BACK_BIT;// from the material's Side
    };

    // The pane a view renders. The deferred pipeline renders it region-sized
    // AT THE IMAGE ORIGIN (gbuf/shade/denoise/bloom); only the final TAA write
    // is offset. A secondary's is its whole picture, set with its extents. The
    // primary's is the whole frame, or the scissor rect in split screen
    // (Impl::updatePaneRegion, each frame).
    struct PaneRegion {
        VkExtent2D renderExt{};// in render pixels
        VkExtent2D swapExt{};  // in display pixels (the TAA's output)
        int32_t    dstX = 0;   // where that output is written (image space)
        int32_t    dstY = 0;
    };

    // What one view's frame prep leaves for that view's passes: the draw
    // groups and particle slots of its indirect build, and what its camera
    // UBO upload stashed for passes that have no camera (DoF, intrinsics,
    // FSR/DLSS dispatch, the reflection policy). On the view
    // (ViewContext::prepOut), since every view's passes are built before any
    // is recorded.
    //
    // Some fields are written only on some frames (an orthographic camera
    // leaves tanHalfFovY standing, a frame without FSR the FSR stash): they
    // keep what this view last had there.
    struct ViewPrepOut {
        std::array<DrawGroup, kDrawGroups> indirectGroups{};
        uint32_t                      indirectTotalDraws = 0;
        std::vector<ParticleDrawSlot> particleDrawSlots;
        // The primary's records that draw cluster hierarchies (ClusterRunSpec); empty for every other view.
        std::vector<ClusterRunSpec>   clusterRuns;
        float tanHalfFovY = 0.4142f;              // stashed in updateCameraUbo (45° default)
        float filmHeightM = 0.035f / 1.7777778f;  // the sensor height the DoF CoC assumes
        float projP0 = 1.f, projP5 = 1.f, projP8 = 0.f, projP9 = 0.f;// unjittered pinhole intrinsics
        float fsrJitterX = 0.f, fsrJitterY = 0.f; // FSR dispatch: this frame's sub-pixel offset
        float fsrCamNear = 0.1f, fsrCamFar = 1000.f, fsrCamFovY = 1.0f;
        float dlssJitterX = 0.f, dlssJitterY = 0.f;
        // DLSS Ray Reconstruction dispatch: the camera's view and (unjittered)
        // projection matrices, column-major element arrays as threepp keeps them.
        std::array<float, 16> dlssWorldToView{}, dlssViewToClip{};
        float deferredCamRotAngle = 0.f;          // the camera's rotation since last frame
    };

    // THREEPP_VK_DRAW_STATS=N: what the frame prep walked, summed over N
    // primary frames and printed (Impl::drawStatsTick). Diagnostics only.
    struct DrawStats {
        uint64_t frames = 0, entries = 0, spans = 0, cachedSpans = 0, cachedRows = 0, cachedDrawn = 0,
                 drawCommands = 0, cacheRebuildRows = 0, tlasRows = 0, tlasRewritten = 0, tlasFills = 0,
                 tlasFullFills = 0, cullWalks = 0, cullChunks = 0, cullBlocks = 0, cullRowsTested = 0,
                 cullBoxedRows = 0, spanRecordRows = 0, spanRecordWhole = 0, triangles = 0;
        DrawStats& operator+=(const DrawStats& o) {
            frames += o.frames; entries += o.entries; spans += o.spans; cachedSpans += o.cachedSpans;
            cachedRows += o.cachedRows; cachedDrawn += o.cachedDrawn; drawCommands += o.drawCommands;
            cacheRebuildRows += o.cacheRebuildRows; tlasRows += o.tlasRows; tlasRewritten += o.tlasRewritten;
            tlasFills += o.tlasFills; tlasFullFills += o.tlasFullFills;
            cullWalks += o.cullWalks; cullChunks += o.cullChunks; cullBlocks += o.cullBlocks;
            cullRowsTested += o.cullRowsTested; cullBoxedRows += o.cullBoxedRows;
            spanRecordRows += o.spanRecordRows; spanRecordWhole += o.spanRecordWhole; triangles += o.triangles;
            return *this;
        }
    };

    // A large plain instanced span the indirect build takes through the
    // per-span draw cache (Impl::spanDrawCache_).
    struct SpanDrawPlan {
        uint32_t first, count, span;
    };

    // Per-span draw cache (buildIndirectDrawData): for a large plain
    // instanced span, its rows' world matrices and occlusion records, kept
    // contiguous so a frame whose span did not move builds its draw records
    // from these and a per-span template, without reading the entries.
    // By mesh id (a slot edit that renumbers the entries leaves a pool's
    // instance matrices as they were); valid for the span's count, mesh
    // world matrix and instance-matrix version, and on a version change
    // with the rest equal only the rows meshMovedBits_ names are re-read.
    // The occlusion half is keyed by the geometry box and cull-bit base too.
    // A row's flag word (its LOD fade and the moving bit) and whether that
    // fade draws at all live here as well. Every change to a row is stamped
    // with the scene build that made it (rowStamp, and blockStamp over
    // kSpanStampBlock rows), so that each frame slot's copy of the span's
    // records (SpanRecordSlot) can catch up from whenever it last looked.
    struct SpanDrawCache {
        uint64_t lastUsed = 0;
        uint32_t count = 0;
        unsigned int instMatVersion = ~0u;
        std::array<float, 16> meshWorld{};
        std::vector<std::array<float, 16>> models;
        std::vector<uint32_t> rowWords;// LOD fade | kInstFlagMoving
        std::vector<uint8_t>  drawn;   // 1, or 0 for a row its fade draws with no pixel
        std::vector<uint32_t> rowStamp, blockStamp;
        uint32_t stamp = 0;     // the newest stamp of any row
        uint32_t wholeStamp = 0;// every row changed then, none of rowStamp says so
        bool     occlValid = false;
        uint32_t occlStamp = 0;// occl made anew then
        uint32_t occlCullBase = 0;
        float    occlCenter[3]{}, occlHalf[3]{};
        bool     occlBounds = false;
        std::vector<vulkan::OcclusionCull::CullMeta> occl;
    };
    constexpr uint32_t kSpanStampBlockShift = 9;
    constexpr uint32_t kSpanStampBlock      = 1u << kSpanStampBlockShift;

    // One span's records in one frame slot's DrawInfo buffer, and their
    // occlusion meta at the same index of its meta buffer: they stay at
    // [base, base + count) from frame to frame, addressed by the commands'
    // firstInstance, and a build writes only the rows stamped since this slot
    // last saw the span. count 0: nothing written here yet.
    struct SpanRecordSlot {
        uint32_t base = 0, capacity = 0;
        uint32_t count = 0, first = 0;// as written: first is the rows' entry index
        uint32_t stamp = 0, occlStamp = 0;
        bool     occlValid = false;// the meta is as written too
        uint64_t lastUsed = 0;
        DrawInfoGpu tmpl{};           // the record the rows were written from
    };
    // A frame slot's spans, by mesh id. Laid out from the buffer's start with
    // a bump (a span outgrowing its place takes a new one, and a layout gone
    // mostly to holes starts over); the frame's other records follow `end`.
    struct SpanRecordPool {
        std::unordered_map<unsigned int, SpanRecordSlot> spans;
        uint32_t end = 0, live = 0;// past the last place; rows the places hold
        uint32_t builds = 0;
        // THREEPP_VK_SPAN_RECORDS_CHECK: all that was written, for the check to
        // read (the buffers themselves are write-combined, a frame's reads a
        // second's work).
        std::vector<DrawInfoGpu> checkRecords;
        std::vector<vulkan::OcclusionCull::CullMeta> checkMeta;
    };

    // What one cached span drew this build: its rows' template and its runs
    // of drawn rows (ViewPrepScratch::spanRuns [runBegin, runEnd)).
    struct SpanRun {
        uint32_t row, count;
        uint32_t bucketPos;// its first command, in the bucket
    };
    struct SpanEmit {
        const SpanDrawCache* cache = nullptr;
        SpanRecordSlot*      slot  = nullptr;// placed for the upload
        unsigned int meshId = 0;
        int          bucket = 0;
        uint32_t     first = 0, count = 0, vertexCount = 0, firstVertex = 0;
        uint32_t     runBegin = 0, runEnd = 0;
        DrawInfoGpu  tmpl{};
        // Its rows draw a cluster hierarchy: records as ever, no commands, a ClusterRunSpec per run instead.
        bool         virt = false;
        ClusterRunSpec cluster{};
    };

    // buildShadowDrawData's scratch: every caster once, then one command
    // list per (layer, group); cleared, never reallocated, between frames.
    // One set per chunk of the span walk (CpuPar.hpp): chunk c's draws
    // follow chunk c-1's in the upload, so a command's firstInstance is
    // chunk-local until the merge adds its chunk's base.
    struct ShadowChunk {
        std::vector<DrawInfoGpu>                        draws;
        std::vector<std::vector<VkDrawIndirectCommand>> cmds;// [(layer * 2 + dynamic) * kGroups + group]
        uint8_t staleMask = 0;// cascades a static caster reached while cached
    };

    // The frame prep's per-frame scratch, one set per view so that views
    // can prepare at once: cleared, not reallocated, at the top of each use,
    // so the capacity survives across frames (a few hundred KB of fresh
    // pages a frame at high draw counts otherwise).
    struct ViewPrepScratch {
        // buildIndirectDrawData, per bucket: the records, their commands,
        // the occlusion-cull metadata and each CPU record's bucket position.
        std::array<std::vector<DrawInfoGpu>, kDrawGroups>                     draws;
        std::array<std::vector<VkDrawIndirectCommand>, kDrawGroups>           cmds;
        std::array<std::vector<vulkan::OcclusionCull::CullMeta>, kDrawGroups> occl;
        std::array<std::vector<uint32_t>, kDrawGroups>                        cpuPos;
        std::vector<SpanDrawPlan>                                   spanDrawPlans;
        std::vector<uint32_t>                                       visibleSpans;
        std::vector<SpanEmit>                                       spanEmits;
        std::vector<SpanRun>                                        spanRuns;
        // The shadow maps' caster walk (buildShadowDrawData) and its chunk
        // bounds; the dynamic casters and each entry's span, listed by the
        // static-set hash walk (Impl::shadowStaticHash).
        std::vector<ShadowChunk> shadowChunks;
        std::vector<uint32_t>    shadowChunkBounds;
        std::vector<uint32_t>    shadowDynamicIdx;
        std::vector<uint32_t>    shadowSpanOfEntry;
    };

    // ── ViewContext: everything a single camera's render owns ───────────
    // >>> VIEWCTX_BEGIN (the rename pass that introduced view() skips this
    //     block — these are the DECLARATIONS, not uses.)
    //
    // The deferred pipeline used to be hard-wired to exactly one view: one
    // G-buffer set, one temporal-history chain, one camera-UBO chain, all
    // sitting as plain Impl members. Everything below is what turned out to
    // be genuinely PER-VIEW once that assumption was written down, split
    // into three groups:
    //
    //   1. the G-buffer + every temporal accumulator hanging off it
    //      (rasterGbufs — GI, moments, reflections, shadow ratio, froxels,
    //       clouds, depth: all screen-space, all history-bearing),
    //   2. the per-frame-in-flight buffers/descriptors that describe THIS
    //      camera to the GPU (camera UBOs, raster camera UBO, the culled
    //      draw list and its indirect commands, the raster descriptor sets),
    //   3. the host-side temporal bookkeeping the shaders can't hold
    //      (previous VP, previous jitter, sky reprojection, depth
    //       linearization, previous camera pose).
    //
    // Group 3 is the subtle one: it is exactly the state that makes a
    // camera CUT distinguishable from a camera MOVE. Sharing it between
    // views is what would make view A's cut ghost into view B.
    //
    // What deliberately stays on Impl: anything world-space or scene-wide —
    // TLAS/BLAS, geometry/material descriptor tables, light UBOs, the env
    // map and its PMREM, probe GI (world-space by construction), and
    // `sampleIndex` (a clock, not a history).
    //
    // Whatever follows from the camera belongs here, however briefly it is
    // needed. All views are built before any is recorded, and switching views
    // moves one pointer (Impl::enterView): a camera's value kept on Impl would
    // be the last view's by the time a pass reads it.
    struct ViewContext {
        // Group 0 — identity and geometry of the view itself.
        //
        // `secondary` is the one branch that separates this view from the
        // swapchain-presenting primary. False for views_[0], and every
        // extent/target accessor keys off it so the primary path can be
        // read as untouched.
        bool     secondary = false;
        // A fisheye side view (LensRig.hpp): a secondary whose picture is part
        // of the PRIMARY's frame, so it takes the primary's display stage
        // (sharpening, motion blur) where a measurement camera stays plain.
        bool     lensRigFace = false;
        // The water's mirror view (OceanState::waterMirrorView_): a secondary
        // with a G-buffer and camera UBOs only. No shade, TAA or post of its
        // own, so the secondary-view loops pass it by; the primary's shade
        // reads its G-buffer.
        bool     waterMirror = false;
        uint32_t id        = 0;// stable handle handed to the public API
        // addView / removeView are routinely called from inside the
        // animate callback, i.e. with a frame already open and its command
        // buffer recording. Allocating (or freeing) GPU resources there is
        // exactly the hazard the rest of this class defers around — see
        // pendingRenderScaleRealloc_ / pendingAccumulationReset_. So a view
        // is registered immediately (the caller gets its handle straight
        // away) and its resources are created, or released, at the next
        // frame boundary: post-fence, pre-record, device drained.
        bool pendingCreate  = false;
        bool pendingDestroy = false;
        // setViewPaused: skipped by the frame until resumed.
        bool paused = false;
        // Only meaningful when `secondary`: the primary derives both from
        // the swapchain on every call so it can never go stale on resize.
        // Native-res by scope fence, so these two are equal.
        VkExtent2D renderExt{};
        VkExtent2D outExt{};
        PaneRegion region;
        // The camera this view renders. Held as a raw pointer with a uuid
        // alongside, NEVER as a bare pointer used as a cache key — pointers
        // get recycled in this codebase and a recycled Camera* silently
        // inherits the previous camera's temporal history.
        Camera*     camera = nullptr;
        std::string cameraUuid;
        // Where a secondary's finished frame lands: this view's own colour
        // image, in the swapchain's format so the whole TAA/post tail
        // writes it byte-identically to how it writes the swapchain. It is
        // the single entry of the "swapchain of one" that this view's
        // TaaResolve was built against (imageCount = 1, imageIndex = 0).
        // Read back from HERE, never through the swapchain path — a
        // MAILBOX-mode swapchain read is allowed to be stale.
        Image2D colorTarget{};
        // Host-visible landing buffer for readViewRGBPixels. Allocated
        // eagerly with the rest of the view so a readback never allocates
        // mid-frame.
        Buffer  readbackBuf{};
        // readViewDeferred: two copies of picture and ids in flight, turn about.
        struct DeferredRead {
            VkCommandBuffer cb      = VK_NULL_HANDLE;
            VkFence         fence   = VK_NULL_HANDLE;
            Buffer          staging{};
            std::uint32_t   width = 0, height = 0;
            bool            ids = false, pending = false;
        };
        DeferredRead  deferredReads[2]{};
        std::uint32_t deferredReadNext = 0;
        // Everything this view cost, in bytes, summed as it was allocated.
        // Reported at addView time — a robot rig with eight cameras should
        // find out what it just asked for, not discover it in a VRAM graph.
        VkDeviceSize allocatedBytes = 0;

        // Optional on-screen destination: where this view's finished image
        // is copied into the primary's swapchain image, in top-left pixel
        // coordinates. `displayed` off means the view is a measurement
        // camera only (the default) — it renders and can be read back, but
        // never touches the frame the user sees.
        //
        // This exists so a tool can show a second camera WITHOUT a CPU
        // round trip: the pixels are already on the device, in the
        // swapchain's own format, so putting them on screen is one copy in
        // the frame's existing command buffer rather than a readback, an
        // upload and a texture.
        bool    displayed = false;
        int32_t dispX = 0, dispY = 0;
        // May this view rasterize sensor-only surfaces (meshes on
        // VulkanRenderer::kSensorOnlyLayer)? A DEPTH sensor's view wants them;
        // an RGB camera preview and an editor viewport pane must never show
        // them — they are untextured bake shells standing in front of the
        // splat cloud they approximate. Both are secondary views, so
        // `secondary` cannot be the gate and this flag is. Default off: a view
        // sees them only if it asks AND the scene opted in
        // (Impl::sensorOnlySurfaces_).
        bool    sensorSurfaces = false;
        // Temporal anti-aliasing for this view (VulkanRenderer::setViewTaa).
        // ON by default. OFF means: no sub-pixel raster jitter, and the
        // resolve runs without its history, so the output
        // IS the current frame, a plain centre read of the shade output. A
        // sensor that scores sub-pixel positions against ground truth wants
        // that: under TAA a moving edge lies up to about 0.2 px off the model.
        // The primary honours it only while no upscaler is active, because
        // DLSS and FSR reconstruct from the jitter (Impl::viewTaaOff).
        bool    taaEnabled = true;
        // May this view rasterize SplatClouds (VulkanRenderer::setViewSplats)?
        // Off by default because the splat sort scales with splat count rather
        // than view size, so a second view is a second full sort — an RGB
        // camera sensor pointed at a scan wants that and an editor pane may
        // not. `splatTarget` is the slot this view claimed in SplatPass's
        // target table (kNoTarget = none yet, or the table was full); it is
        // claimed on the first frame the view renders with the flag set and
        // returned when the view is destroyed.
        bool     splats      = false;
        uint32_t splatTarget = 0xFFFFFFFFu;// == SplatPass::kNoTarget
        // The table had no slot for this view's request and said so: once for the request, not per frame.
        bool     splatRefused = false;
        // Zero means "this view's own size" — the copy path is a straight
        // vkCmdCopyImage then, with no filtering to argue about.
        int32_t dispW = 0, dispH = 0;

        // This view's frustum-cull result, one byte per entry of
        // lastVisibleEntries_, written by cullEntriesAgainstFrustum.
        //
        // This used to be a bool ON the shared MeshEntry, which worked
        // exactly as long as there was one camera. With N views the last
        // one to cull would win, and the primary's overlay depth prepass —
        // the other reader — would silently draw the WRONG occluder set: no
        // crash, no validation error, just geometry intermittently missing
        // from the overlay depending on where in the frame the secondaries
        // ran. Correct frame ordering happens to hide it today, which is
        // precisely why it should not be left as an ordering obligation.
        //
        // Indexed in lockstep with lastVisibleEntries_; sized (and
        // default-included) by the cull itself, so a view that has never
        // culled draws everything rather than nothing.
        std::vector<uint8_t> inFrustum;
        // Previous frame's inFrustum + a version counter bumped whenever the
        // cull results change. Feeds the buildIndirectDrawData skip signature:
        // DrawInfo/cmd contents depend on the camera ONLY through these bits,
        // so a static scene under a static (or fully-containing) camera can
        // reuse the per-FIF device buffers verbatim.
        std::vector<uint8_t> prevInFrustum;
        uint32_t cullVersion = 0;
        // Cull-recompute gate: inFrustum is still valid when the VP matrix
        // and the scene draw inputs are unchanged since it was last written
        // (static scene + static camera skips the whole cull walk).
        uint32_t cullValidVersion = 0;// drawInputsVersion_ at last cull; 0 = never
        bool cullGpuSpans = false;     // whether that cull left draw_gen's spans to the GPU
        float prevCullVp[16] = {};
        uint32_t cameraLayers = 1u;// its camera's layer mask at last cull

        // buildIndirectDrawData skip cache: the input signature each FIF slot's
        // DrawInfo/cmd buffers were last built from ({0,0} = never), plus the
        // CPU-side outputs (bucket groups / total / occl flag) the record path
        // reads — restored on a signature match instead of rebuilt.
        std::array<std::array<uint64_t, 2>, kFramesInFlight> indirectBuiltSig{};
        std::array<vulkan::impl::DrawGroup, vulkan::impl::kDrawGroups> cachedIndirectGroups{};
        uint32_t cachedIndirectTotal = 0;
        bool     cachedOcclActive = false;
        std::vector<vulkan::impl::ClusterRunSpec> cachedClusterRuns;
        // The build those outputs are of: a slot whose records are of an earlier one finds a later one's here.
        std::array<uint64_t, 2> cachedIndirectSig{};
        // Triangles in the last build's commands. What is drawn from clusters is not among them (ClusterPass::lastUsage).
        uint64_t commandTriangles = 0;

        // Per-view raster descriptor POOL. The layout is shared (one set
        // shape for every view); the pool is not, because it is sized for
        // exactly kFramesInFlight sets and a second view would exhaust it.
        // A pool per view also means removeView frees its sets by
        // destroying one object instead of returning them individually.
        VkDescriptorPool rasterDescPool = VK_NULL_HANDLE;

        // Group 1 — G-buffer + temporal accumulators.
        std::array<RasterGbufImages, kFramesInFlight> rasterGbufs{};
        // The slot and the frame (frameSerial_) this view's G-buffer was last
        // drawn in, set by addGbufferPasses. A paused view is not drawn every
        // frame, so its newest G-buffer need not be in the slot before the
        // current one (Impl::newestGbufSlot).
        uint32_t gbufSlot   = 0;
        uint64_t gbufSerial = ~uint64_t(0);// never

        // Group 2 — per-frame-in-flight description of this camera.
        //
        // Camera UBO (viewInverse + projInverse + jitter + camAux), std140;
        // the GLSL block is shaders/camera_ubo.glsl.
        std::array<Buffer, kFramesInFlight> cameraUbos{};
        // Raster camera UBO (RasterCameraData: jittered/unjittered VP,
        // prev VP, jitter).
        std::array<Buffer, kFramesInFlight> rasterCameraUbos{};
        std::array<VkDescriptorSet, kFramesInFlight> rasterDescSets{};
        // Per-frame-slot gate for THIS view's raster binding 3 — the
        // 2048-entry bindless material-texture array (1 = current,
        // 0 = needs (re)write; value-inits to 0 so a view's first
        // uploadRasterCameraUbo always writes it). Lives on the view
        // because the SETS are per-view: as a single Impl-wide array the
        // primary consumed the invalidation first and every secondary's
        // binding 3 stayed stale — a view added after the first frames
        // never had it written at all (no textures), and one that
        // outlived a table rebuild kept image views the rebuild had
        // freed (intermittent device-lost, not a visual glitch).
        std::array<int8_t, kFramesInFlight> rasterMatTexValid_{};
        // Per-frame draw info ring. Each entry mirrors the GLSL DrawInfo
        // struct in gbuffer_indirect.vert: model matrix + buffer device
        // addresses + flags. Sized lazily; grows on demand. Per-view
        // because the contents are the FRUSTUM-CULLED draw list, and each
        // camera culls differently (the large spans' rows, kept from frame to
        // frame at the front of the buffer, are there drawn or not).
        std::array<Buffer, kFramesInFlight> drawInfoBuffers{};
        std::array<VkDeviceSize, kFramesInFlight> drawInfoBufferCapacity{};
        // The large spans' records these buffers hold across frames.
        std::array<SpanRecordPool, kFramesInFlight> spanRecords{};
        // Per-frame indirect command ring. Holds a contiguous array of
        // VkDrawIndirectCommand structs partitioned by cull mode (Front,
        // then Back, then Double). Counts + offsets per group recorded in
        // indirectGroupRanges_ during recordRasterGbufPass.
        std::array<Buffer, kFramesInFlight> indirectCmdBuffers{};
        std::array<VkDeviceSize, kFramesInFlight> indirectCmdBufferCapacity{};

        // Group 3 — host-side temporal bookkeeping.
        //
        // Which projection this view shades through. Read by the uploads
        // (parallel-ray packing, jitter placement) and by DoF, which has no
        // meaning without a lens.
        bool orthoFrame_ = false;
        // The deferred shade's temporal histories were just cleared
        // (clearGbufImages: init, reset, env swap), so the PREVIOUS G-buffer
        // slot describes a frame those histories never saw. The next shade
        // must not reproject against it: its disocclusion tests would pass or
        // fail on a frame that is no longer part of the run, and the
        // pass/fail pattern leaks into the trend and hit-distance channels
        // (measured 2026-09-06: settle 1800 vs 1801, 620 px of trend and
        // 5,192 px of reflection hit distance differing at the first frame
        // after the reset, everything else exact). Raised by the clear,
        // consumed by the frame that records the shade (flags bit 13).
        bool shadeHistoryStale = true;
        // Cached unjittered view-projection matrix (column-major,
        // row-of-element-4 layout). Computed once per frame in
        // uploadRasterCameraUbo and read by recordHybridOverlay to build
        // the per-draw mvp = vpUnjit · model push constant.
        std::array<float, 16> currVPunjit_{};
        // Cached unjittered view and reverse-Z projection matrices,
        // mirrored alongside currVPunjit_ each frame. The particle
        // billboard pass needs them SEPARATELY (not the combined VP): the
        // distance-attenuated billboard scale uses view-space depth and
        // proj[1][1] individually, so it pushes
        // modelView = currViewUnjit_ · meshWorld and currProjUnjit_.
        std::array<float, 16> currViewUnjit_{};
        std::array<float, 16> currProjUnjit_{};
        bool  rasterPrevVPValid_ = false;
        float rasterPrevVP_[16]{};
        // prevVPunjit · currVPunjit⁻¹ for the TAA's sky-motion
        // reconstruction (sky rasterizes nothing → zero motion → wrong
        // reproject under camera rotation). Computed in
        // uploadRasterCameraUbo while both VPs are in hand; identity until
        // the first real frame.
        std::array<float, 16> taaSkyReproj_{1.f, 0.f, 0.f, 0.f,
                                            0.f, 1.f, 0.f, 0.f,
                                            0.f, 0.f, 1.f, 0.f,
                                            0.f, 0.f, 0.f, 1.f};
        // Reverse-Z view-depth linearization (A,B,C,D) for the TAA's test for
        // uncovered surfaces: viewZ = (A·d + B)/(C·d + D). Set each frame in
        // uploadRasterCameraUbo from the inverse reverse-Z projection. Zero
        // until the first real frame ⇒ the shader finds none.
        std::array<float, 4> taaDepthLin_{};
        // This frame's Halton jitter in RENDER TEXELS for the TAA resolve: where
        // between the output pixels this frame's samples fell. {0, 0} whenever
        // the raster renders unjittered (MSAA mode, event camera).
        float taaJitterTexels_[2]{};
        float rasterPrevJitter_[2]{};
        bool  rasterPrevJitterValid_ = false;
        // Free-running sub-pixel jitter sequence index for this view's raster
        // TAA. Per VIEW, not per renderer: uploadRasterCameraUbo runs once per
        // camera per GPU frame, so a renderer-wide counter advanced by V+1 each
        // frame and every camera saw only 8/gcd(V+1, 8) of the 8 native Halton
        // phases (one secondary view: 4 phases each, whose biased mean shifted
        // edges by a fixed sub-pixel amount on BOTH cameras). The active period
        // is derived per frame from the upscale ratio (jitterPhaseCount_) and
        // applied as a modulo at the read sites, so the sequence length tracks
        // renderScale (8 at native, more when upscaling). uint32 wrap is harmless.
        uint32_t haltonFrame_ = 0;
        // Camera WORLD motion this frame (translation m, forward-rotation
        // rad) for the deferred reflection history policy: a chase-cam
        // surface (car sunroof with a following camera) is
        // screen-STATIONARY — its motion vectors are ~0 — while its
        // view-dependent reflection content slides with every meter the
        // camera travels. Screen-space motion alone cannot see
        // camera+object co-motion; these can.
        float deferredCamPrevPos_[3]{};
        float deferredCamPrevFwd_[3]{};
        bool  deferredCamPrevValid_ = false;
        float deferredCamDeltaLen_ = 0.f;
        // The cloud panorama's history: frames averaged so far, and the deck
        // (cloudEpoch_) they are of.
        uint32_t cloudSkyFrames = 0;
        int      cloudSkyEpoch  = -1;

        // Group 4 — the passes whose DESCRIPTOR SETS or IMAGES are this
        // view's. Each owns a pipeline it could in principle share with a
        // sibling view; they are per-view anyway because the alternative is
        // rewriting a descriptor set that may still be in flight, and this
        // codebase has already paid for that lesson once (VUID-03047, fixed
        // by going per-frame-in-flight — this is the same fix extended by
        // one dimension).
        //
        //   taa_    owns the temporal history ping-pong. The most
        //           view-specific object in the renderer: sharing it is
        //           exactly how view A's camera cut would ghost view B.
        //   bloom_  owns sceneHdr at the render extent (the deferred
        //           shade's output target) plus the pyramid above it.
        //   post_   owns hdrOut at the display extent.
        //   deferredShade_  owns per-frame-in-flight sets binding this
        //           view's G-buffer and sceneHdr.
        //
        // Deliberately NOT here, and primary-only by scope: occlusion
        // culling + its Hi-Z, the MSAA G-buffer resolve, and the thin-lens
        // DoF. They read per-view images too, but no secondary view is
        // allowed to use them, so they stay single instances on Impl.
        std::unique_ptr<vulkan::TaaResolve>    taa_;
        // A fisheye side view's own DLSS (lensRigFace only; the primary's is
        // Impl::dlss_): its SR feature at this view's extents and, while the
        // primary runs Ray Reconstruction, its own RR feature on this view's
        // guides. Follows the primary's DLSS state (syncSideViewDlss), so the
        // whole fisheye frame is resolved by one kind of upscaler.
        struct SideDlss {
#if defined(THREEPP_WITH_DLSS)
            std::unique_ptr<vulkan::DlssUpscaler> up;
#endif
            bool     active      = false;
            bool     resetNext   = true;
            double   prevTimeSec = -1.0;
            uint32_t healTries   = 0;
        } dlss;
        std::unique_ptr<vulkan::BloomPass>     bloom_;
        std::unique_ptr<vulkan::PostComposite> post_;
        std::unique_ptr<vulkan::DeferredShade> deferredShade_;
        // A SECONDARY view's ParticleField billboard HDR layer (the primary's
        // lives on Impl, as billboardHdrLayerPass_): created on the first frame
        // the view draws field billboards, sized to outExt, composited onto
        // colorTarget in display space after the view's temporal resolve.
        std::unique_ptr<vulkan::BillboardHdrLayer> bbLayer_;
        // What bindings 80-83 of deferredShade_'s set slot f name: 0 = the
        // dummies, else the generation of the view's shadow maps
        // (Impl::syncShadowDescriptors).
        std::array<uint64_t, kFramesInFlight> shadowBoundGen{};
        // The view's shadow maps (ShadowMode::ShadowMaps), created on the first
        // frame that needs them and kept; live = drawn and bound this frame.
        std::unique_ptr<vulkan::ShadowMapPass> shadowMaps_;
        bool shadowLive = false;
        // Binding 3 of the shadow pass's raster set is current for slot f;
        // reset with rasterMatTexValid_ when the texture table changes.
        std::array<int8_t, kFramesInFlight> shadowMatTexValid_{};

        // The frame prep's own scratch (ViewPrepScratch).
        ViewPrepScratch prep;
        // ... and what it leaves for this view's passes.
        ViewPrepOut prepOut;
        // THREEPP_VK_CPU_VIEWS: this view's prep running beside the others.
        // Its draw statistics land in prepDrawStats until the frame thread
        // counts them in view order. prepIdsReadOnly: the stable-id table is
        // only read while views prepare at once, so the ids a new object gets
        // keep the serial loop's order; a build that met an object without one
        // sets prepIdMiss and is built again on the frame thread.
        DrawStats   prepDrawStats;
        bool        prepIdsReadOnly = false;
        bool        prepIdMiss      = false;
    };

    // Per-frame raster camera data. currVPjittered drives gl_Position;
    // currVPunjittered + prevVP drive the motion-vector computation
    // (which must be jitter-free or motion vectors include the jitter
    // and pollute reproject).
    // The GLSL block is shaders/raster_camera_ubo.glsl.
    struct RasterCameraData {
        float currVPjittered[16];
        float currVPunjittered[16];
        float prevVP[16];
        float jitter[4];          // .xy = clip-space sub-texel offset, .zw = 1/resolution
        float prevJitter[4];      // .xy = previous frame's jitter. NOTE: gbuffer.frag's
                                  // motion vec is JITTER-FREE (clean prevNDC − currNDC
                                  // from the unjittered VPs — a (prev−curr) jitter delta
                                  // was tested and rejected there); .xy is kept for the
                                  // deferred shade's hybrid reproject tap correction.
                                  // .z the G-buffer's switches (bit 0: the stochastic
                                  // tiling's exact hash), .w the alpha-hash frame counter.
        uint32_t downwash[4];     // .xy = this frame's DownwashGpu address (lo, hi),
                                  // .z = its source count; all 0 = no downwash
                                  // (gbuffer.frag's rings, MeshStandardMaterial::ripples)
        float eye[4];             // .xyz = the camera's world position (gbuffer.frag: the
                                  // ground's far tint goes by the distance from it)
        float clipPlane[4];       // world plane (n, d): the vertex shaders write
                                  // gl_ClipDistance[0] = dot(n, p) + d, so what lies
                                  // under it is clipped. All zero keeps everything;
                                  // only the water's mirror view sets one.
        uint32_t shore[4];        // .xy = the ocean's shore depth address (lo, hi),
                                  // .z = its rest level (float bits); all 0 = no
                                  // shore (gbuffer.frag: the ground the sea wets)
    };

}// namespace threepp::vulkan::impl

#endif// THREEPP_VULKAN_VIEW_CONTEXT_HPP
