// TaaResolve — temporal anti-aliasing resolve pass.
//
// Reads PostComposite's LDR output (`inputView(frame)` — the post composite
// writes this image when the built-in TAA runs) and gathers its jittered
// samples into a full-size history, along the raster G-buffer's motion
// vectors. Two dispatches: taa_change.comp finds, at the render extent, where
// the history no longer holds; taa_resolve.comp averages, and writes the
// result to the swapchain and to a fresh history slot for the next frame.
//
// Extracted from VulkanRenderer.cpp during the file split. Owns its
// pipeline, descriptor set layout + pool + sets, sampler, input/history
// image ping-pong. External deps (raster G-buffer views, swapchain views)
// are passed in at descriptor-write time.

#ifndef THREEPP_VULKAN_TAA_RESOLVE_HPP
#define THREEPP_VULKAN_TAA_RESOLVE_HPP

#include "threepp/renderers/vulkan/RenderGraph.hpp"
#include "threepp/renderers/vulkan/VulkanResources.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <vector>

namespace threepp::vulkan {

    class VulkanContext;

    class TransientPool;

    class TaaResolve {

    public:
        // Bind this pass's frame-local scratch into `pool` (TransientPool),
        // as view `view`'s. Call before the images are created; null keeps
        // dedicated allocations.
        void setTransientPool(TransientPool* pool, uint32_t view) {
            pool_     = pool;
            poolView_ = view;
        }

        // `cmdPool` is used internally for one-shot image layout transitions
        // (UNDEFINED → GENERAL) at image creation time. Pipeline + layout +
        // sampler + descriptor pool + descriptor sets are allocated here;
        // images are deferred to `createImages` so we don't need the surface
        // size yet.
        TaaResolve(VulkanContext& ctx,
                   VkCommandPool cmdPool,
                   uint32_t imageCount,
                   uint32_t framesInFlight);
        ~TaaResolve();
        TaaResolve(const TaaResolve&) = delete;
        TaaResolve& operator=(const TaaResolve&) = delete;

        // Allocate input images at the render extent and history images at
        // the output (swapchain) extent. When the two extents differ the
        // resolve runs as a temporal upsampler; when equal it is a plain
        // 1:1 TAA resolve. Idempotent — frees existing images first. Resets
        // history-valid to false (the freshly-allocated slots are undefined).
        void createImages(uint32_t inWidth, uint32_t inHeight,
                           uint32_t outWidth, uint32_t outHeight);
        void destroyImages();

        // Rewrite all descriptor sets. Caller supplies the external view
        // sources from the raster G-buffer pass + the swapchain. Must be
        // called after createImages + after the raster G-buffer has been
        // allocated (its views must be valid). Both per-frame arrays are
        // indexed by frame-in-flight slot; swapchain views by swapchain
        // image index.
        struct DescriptorWriteInputs {
            VkSampler          gbufSampler         = VK_NULL_HANDLE;
            const VkImageView* gbufMotionPerFrame  = nullptr;// [framesInFlight]
            const VkImageView* gbufIdsPerFrame     = nullptr;// [framesInFlight]
            const VkImageView* gbufDepthPerFrame   = nullptr;// [framesInFlight]
            const VkImageView* swapchainViews      = nullptr;// [imageCount]
        };
        void rewriteDescriptors(const DescriptorWriteInputs& inputs);

        // Per-frame dispatches: taa_change.comp over the input extent, then
        // taa_resolve.comp over the OUTPUT extent (each thread reconstructs one
        // full-res pixel; the input may be lower-res).
        // `useHistory` false makes the output this frame alone (setViewTaa off:
        // the raster is not jittered then, so at renderScale 1 it is a copy).
        // When `sharpen` is true the temporal resolve skips its swapchain
        // write and a post-resolve RCAS pass (sharpenAmount ~0.2–0.6) reads
        // the resolved frame back from the history slot and writes the
        // sharpened result to the swapchain instead.
        // `mblurShutter` > 0 inserts a motion-blur stage between the resolve
        // and the swapchain (McGuire 2012 tile-max + reconstruction), reading
        // the resolved history slot + the G-buffer motion vectors. The value
        // is the shutter open fraction of the frame interval (0.5 = a 180°
        // shutter). Chain: resolve → motion blur → optional RCAS. Full-frame
        // only — silently skipped for split-screen panes (dstX/dstY or
        // phys != region). History stays UNBLURRED (the blur never feeds
        // back into next frame's temporal accumulation).
        // `dtFrames` = this frame's duration in reference frames (dt · 90 fps,
        // clamped [1, 6] by the caller; 1 at high fps): what taa_change.comp has
        // learned about the jitter fades by it, in wall-clock time, not frames.
        // Split-screen: the pane content is rendered region-sized AT THE IMAGE
        // ORIGIN of the (full-size) input/history textures. inWidth/inHeight and
        // outWidth/outHeight are the PANE (region) sizes; physInW/H and
        // physOutW/H are the full texture sizes (for UV normalisation); dstX/dstY
        // offset the swapchain write to the pane's screen position. Defaults
        // (phys = 0, dst = 0) reproduce the full-frame 1:1 behaviour exactly.
        //
        // `jitterTexX/Y` = this frame's Halton sub-pixel jitter in RENDER
        // TEXELS (the raw jx/jy the raster projection was offset by — NOT
        // clip units), or (0, 0) when the raster is unjittered (MSAA mode,
        // event camera). It says where between the output pixels this frame's
        // samples fell; without it the picture would shift with the jitter.
        void recordResolve(VkCommandBuffer cb,
                           uint32_t frame,
                           uint32_t imageIndex,
                           uint32_t inWidth,
                           uint32_t inHeight,
                           uint32_t outWidth,
                           uint32_t outHeight,
                           bool useHistory,
                           float dtFrames,
                           bool sharpen,
                           float sharpenAmount,
                           const float* skyReproj,
                           uint32_t dstX = 0,
                           uint32_t dstY = 0,
                           uint32_t physInW = 0,
                           uint32_t physInH = 0,
                           uint32_t physOutW = 0,
                           uint32_t physOutH = 0,
                           const float* depthLin = nullptr,// 4 floats: reverse-Z viewZ linearization (A,B,C,D)
                           float mblurShutter = 0.f,
                           float jitterTexX = 0.f,
                           float jitterTexY = 0.f,
                           uint32_t pictureHeight = 0);// MotionBlur's

        // Render-graph declaration of recordResolve for this frame. The caller
        // imports and declares the G-buffer inputs (current and
        // previous motion and depth, current ids) and the output target; this
        // declares the TAA input, both history slots, taa_change.comp's images
        // and the motion-blur scratch.
        void declareResolve(rg::RenderGraph& graph, rg::PassBuilder& pass, uint32_t frame) const;
        // The motion-blur scratch alone, for a recordPostFinalize that blurs.
        void declareMotionBlur(rg::RenderGraph& graph, rg::PassBuilder& pass, uint32_t frame) const;

        // Denoise writes its output here when TAA is active (replaces the
        // direct-to-swapchain write of non-TAA mode).
        [[nodiscard]] VkImageView inputView(uint32_t frame) const {
            return inputImagesPP_[frame].view;
        }
        [[nodiscard]] VkImage inputImage(uint32_t frame) const {
            return inputImagesPP_[frame].image;
        }

        // History images — the caller imports them into the frame graph. The
        // built-in TAA writes one slot and reads the other next frame; on the
        // DLSS / FSR path the upscaler writes its output here and
        // PostComposite's HDR mode reads it.
        [[nodiscard]] VkImage historyImage(uint32_t slot) const {
            return historyImagesPP_[slot].image;
        }
        [[nodiscard]] VkImageView historyView(uint32_t slot) const {
            return historyImagesPP_[slot].view;
        }
        // Whole-struct access (image + extent + format) for the determinism
        // audit's host readback (VulkanRenderer::readTaaDebugImages).
        [[nodiscard]] const Image2D& inputImage2D(uint32_t frame) const {
            return inputImagesPP_[frame];
        }
        [[nodiscard]] const Image2D& historyImage2D(uint32_t slot) const {
            return historyImagesPP_[slot];
        }
        // The history slot THIS frame-in-flight's recordResolve call writes
        // (rewriteDescriptors' writeSlot formula) — a pure function of the
        // frame-in-flight index, so callers can precompute which slot to bind
        // as a downstream reader (PostComposite in HDR mode) without waiting
        // for recordResolve to run first.
        [[nodiscard]] static uint32_t writeSlotFor(uint32_t frame) { return frame & 1u; }

        // First-frame history is undefined. Caller sets this to false on
        // resetAccumulation; the next recordResolves use no history so we don't
        // bleed garbage into it. TWO of them, not one: the history
        // ping-pongs across two images by frame parity, so a single forced
        // resolve rewrites one slot and leaves the other, written before the
        // invalidation, to be read by the resolve after it. The sensor
        // determinism audit measured exactly that: exact on the frame after a
        // reset, then a residue from the third frame on.
        void invalidateHistory() {
            historyInvalidResolves_ = 2;
            settledValid_ = false;
        }

        // ── Temporal average after DLSS Ray Reconstruction (rr_settle.comp),
        // and after Super Resolution in the fast mode.
        // RR writes into a pair of images of its own, slot for slot with the
        // history: it reads its output again on a later frame, so nothing else
        // may write it. recordSettle() makes the history slot the rest of the
        // frame reads from `raw` (that output), averaged over frames along the
        // motion vectors.
        //
        // advanceSettle() is called once a frame while the graph is declared:
        // it makes the images if there are none (at the history slots' extent)
        // and turns the pass's own history pair over. `serial` is the frame's:
        // a gap since the last call, or an invalidateHistory(), sets `restart`.
        struct SettleHistory {
            VkImage     read = VK_NULL_HANDLE, write = VK_NULL_HANDLE;
            VkImageView readView = VK_NULL_HANDLE, writeView = VK_NULL_HANDLE;
            bool        restart = false;
        };
        SettleHistory advanceSettle(uint64_t serial);
        [[nodiscard]] VkImage rrOutputImage(uint32_t slot) const { return rrOut_[slot].image; }
        [[nodiscard]] VkImageView rrOutputView(uint32_t slot) const { return rrOut_[slot].view; }
        // All views are in GENERAL but `motion` and `ids`, the G-buffer's,
        // SHADER_READ_ONLY.
        struct SettleInputs {
            VkImageView raw        = VK_NULL_HANDLE;// rrOutputView of this frame's slot
            VkImageView resolved   = VK_NULL_HANDLE;// historyView of the same
            VkImageView motion     = VK_NULL_HANDLE;
            VkImageView ids        = VK_NULL_HANDLE;
            VkImageView history    = VK_NULL_HANDLE;// SettleHistory::readView
            VkImageView historyOut = VK_NULL_HANDLE;// SettleHistory::writeView
            uint32_t    outWidth = 0, outHeight = 0;
            uint32_t    renderWidth = 0, renderHeight = 0;
            float       floorLum = 0.f;// see rr_settle.comp
            std::array<float, 16> skyReproj{};// prevVP * inverse(currVP), unjittered
            bool        restart = false;
            float       historyCap = 0.f;// ShadePush::historyCap: set while the environment moves
            // What has just come into view (DlssUpscaler::biasMaskView, in
            // SHADER_READ_ONLY) and the picture the upscaler was given (in
            // GENERAL). Both, or neither.
            VkImageView newInView = VK_NULL_HANDLE;
            VkImageView given     = VK_NULL_HANDLE;
        };
        void recordSettle(VkCommandBuffer cb, uint32_t frame, const SettleInputs& in);

        // HDR-mode finalize: reads PostComposite's hdrOut_ (display-extent
        // bgra8 — PostComposite ran the tone map at display res but can't
        // write the swapchain itself, see PostComposite.hpp) and either
        // RCAS-sharpens it into the swapchain (sharpen) or plain-copies it
        // (!sharpen), after the motion blur when `blur` has a shutter: the
        // same stage, on the same tone-mapped picture, as recordResolve's.
        // The blur reads hdrOut_ and never the history slot or an upscaler's
        // output, so nothing temporal sees it. Reuses this pass's existing swapchain-indexed RCAS
        // descriptor infrastructure — the same shape a downstream RCAS
        // already reads the (LDR-mode) history slot through. Call must be
        // preceded by rewritePostFinalizeDescriptors (after PostComposite's
        // resizeHdrOutput) so hdrOutView is valid. `denoised`: the picture is DLSS
        // Ray Reconstruction's or the fast mode's; the sharpen leaves its flat, faint pixel-scale
        // contrast as it is (rcas.comp).
        struct MotionBlur {
            float        shutter   = 0.f;    // recordResolve's mblurShutter; 0 = no blur
            const float* skyReproj = nullptr;// mat4: prevVP * inverse(currVP), unjittered
            const float* depthLin  = nullptr;// recordResolve's
            // The height of the whole picture this one is a part of (a
            // fisheye's side view), which the longest streak is a share of;
            // 0 = this one is all of it.
            uint32_t     pictureHeight = 0;
        };
        void recordPostFinalize(VkCommandBuffer cb, uint32_t frame, uint32_t imageIndex,
                                uint32_t width, uint32_t height,
                                bool sharpen, float sharpenAmount, bool denoised,
                                const MotionBlur& blur);

        // Rewrite the descriptor sets recordPostFinalize uses. `hdrOutPerFrame`
        // / `hdrOutImagePerFrame` are PostComposite::hdrOutView / hdrOutImage
        // per frame-in-flight (the image handles are needed for the plain-
        // copy path's vkCmdCopyImage, which doesn't go through descriptors).
        // Call after PostComposite::resizeHdrOutput (or its own resize) and
        // after rewriteDescriptors (shares this pass's sampler + swapchain
        // views/images).
        void rewritePostFinalizeDescriptors(const VkImageView* hdrOutPerFrame,
                                            const VkImage* hdrOutImagePerFrame,
                                            const VkImageView* swapchainViews,
                                            const VkImage* swapchainImages);

    private:
        TransientPool* pool_     = nullptr;// frame-local scratch (setTransientPool)
        uint32_t       poolView_ = 0;
        VulkanContext& ctx_;
        VkCommandPool  cmdPool_;
        uint32_t       imageCount_;
        uint32_t       framesInFlight_;

        // Input image per frame-in-flight (PostComposite's LDR target) — sized
        // to the deferred RENDER extent. BGRA8_UNORM, the swapchain's channel
        // order.
        std::vector<Image2D> inputImagesPP_;
        // History ping-pong — sized to the OUTPUT (swapchain) extent, so it
        // accumulates the temporal upsampler's reconstructed full-res image.
        // RGBA16F (higher precision than the rgba8 input) so the running
        // mix() doesn't re-quantize to uint8 each frame, which produced
        // visible iso-luminance "lines" on smooth specular surfaces.
        // Alpha: how many frames the pixel's average holds (on the DLSS / FSR
        // path the slots carry the upscaler's output instead).
        std::array<Image2D, 2> historyImagesPP_{};
        // taa_change.comp's, at the render extent: what the jitter makes a
        // sample differ by at each place, and how the light changed (rgba16f, a
        // texel per tile of 8 x 8), both read one slot and write the other, like
        // the history; and what it found this frame (rgba8).
        std::array<Image2D, 2> variation_{};
        std::array<Image2D, 2> light_{};
        std::vector<Image2D>   change_;// [framesInFlight]
        VkSampler sampler_ = VK_NULL_HANDLE;

        VkDescriptorSetLayout dsLayout_       = VK_NULL_HANDLE;
        VkPipelineLayout      pipelineLayout_ = VK_NULL_HANDLE;
        VkPipeline            pipeline_       = VK_NULL_HANDLE;
        VkDescriptorPool      descPool_       = VK_NULL_HANDLE;
        std::vector<VkDescriptorSet> descSets_;

        VkDescriptorSetLayout changeDsLayout_   = VK_NULL_HANDLE;
        VkPipelineLayout      changePipeLayout_ = VK_NULL_HANDLE;
        VkPipeline            changePipe_       = VK_NULL_HANDLE;
        std::vector<VkDescriptorSet> changeSets_;// [frame]

        // Post-resolve RCAS sharpen (folded into this pass). Reads the just-
        // written history slot (the resolved frame) and writes the swapchain.
        VkDescriptorSetLayout rcasDsLayout_   = VK_NULL_HANDLE;
        VkPipelineLayout      rcasPipeLayout_ = VK_NULL_HANDLE;
        VkPipeline            rcasPipe_       = VK_NULL_HANDLE;
        std::vector<VkDescriptorSet> rcasSets_;

        // Post-resolve motion blur (folded into this pass, like RCAS).
        // TileMax finds each tile's dominant velocity; reconstruction
        // gathers the resolved frame along it. When RCAS is also active the
        // blur writes mblurOut_ and RCAS reads that instead of the history
        // slot; otherwise the blur writes the swapchain directly.
        std::vector<Image2D> tileMax_; // [framesInFlight] rg16f, a texel a tile
        std::vector<Image2D> mblurOut_;// [framesInFlight] output extent bgra8
        static constexpr uint32_t kLeastTilePx = 64;
        VkPipelineLayout tilemaxPipeLayout_ = VK_NULL_HANDLE;// reuses rcasDsLayout_ (sampler@0 + storage@1)
        VkPipeline       tilemaxPipe_       = VK_NULL_HANDLE;
        VkDescriptorSetLayout mblurDsLayout_   = VK_NULL_HANDLE;// samplers@0-2 + storage@3
        VkPipelineLayout      mblurPipeLayout_ = VK_NULL_HANDLE;
        VkPipeline            mblurPipe_       = VK_NULL_HANDLE;
        std::vector<VkDescriptorSet> tilemaxSets_;  // [frame]: motion → tileMax
        std::vector<VkDescriptorSet> mblurSwapSets_;// [frame×image]: history+motion+tileMax → swapchain
        std::vector<VkDescriptorSet> mblurOutSets_; // [frame]: history+motion+tileMax → mblurOut
        std::vector<VkDescriptorSet> rcasMbSets_;   // [frame×image]: mblurOut → swapchain

        // HDR-mode finalize (recordPostFinalize): RCAS reads PostComposite's
        // hdrOut_ and writes the swapchain — reuses rcasDsLayout_/rcasPipe_,
        // just a different descriptor-set family (a different sampled
        // source than rcasSets_/rcasMbSets_, which read the history slot).
        // Without either, a plain vkCmdCopyImage — no pipeline needed,
        // hence the raw image handles cached alongside the descriptor sets.
        std::vector<VkDescriptorSet> postFinalizeRcasSets_;// [frame×image]: hdrOut → swapchain
        std::vector<VkDescriptorSet> postFinalizeMblurSwapSets_;// [frame×image]: hdrOut+motion+tileMax → swapchain
        std::vector<VkDescriptorSet> postFinalizeMblurOutSets_; // [frame]: hdrOut+motion+tileMax → mblurOut
        std::vector<VkImage> postFinalizeSrcImage_;// [framesInFlight]
        std::vector<VkImage> postFinalizeDstImage_;// [imageCount]

        // Temporal average after DLSS (recordSettle), made on first use, all
        // rgba16f at the output extent.
        std::array<Image2D, 2> rrOut_{};  // DLSS's output, slot for slot with the history
        std::array<Image2D, 2> settled_{};// rgb: the average, a: frames in it; read one, write the other
        uint32_t settledIndex_ = 0;       // the one written this frame
        uint64_t settledSerial_ = 0;
        bool settledValid_ = false;
        VkDescriptorSetLayout settleDsLayout_   = VK_NULL_HANDLE;// storage@0,1,4 + samplers@2,3,5,6,7
        VkPipelineLayout      settlePipeLayout_ = VK_NULL_HANDLE;
        VkPipeline            settlePipe_       = VK_NULL_HANDLE;
        std::vector<VkDescriptorSet> settleSets_;// [frame], written at each record
        VkSampler gbufSampler_ = VK_NULL_HANDLE;// rewriteDescriptors' (not owned)

        uint32_t historyInvalidResolves_ = 2;// resolves without a history still owed
        uint32_t resolves_               = 0;// since the history began

        // The last recordResolve's jitter, its pane's sizes (w | h << 16), and the
        // sky's motion at the picture's centre and corners (output pixels).
        std::array<float, 2>  prevJitter_{};
        uint32_t              prevInSize_ = 0, prevOutSize_ = 0;
        std::array<float, 10> prevSkyMotion_{};

        // Internal helpers.
        // poolSlots != 0: in pool_ (TransientPhase::Post), for those slots.
        Image2D createStorageSampledImage(uint32_t w, uint32_t h, VkFormat format,
                                          const char* label, uint32_t poolSlots = 0);
        void    transitionFreshImage(VkImage img);
        void    createPipeline();
        void    createDescriptorPool();
        // The motion blur's two dispatches: the tile max, then the gather from
        // the picture `pictureSet` (an mblurDsLayout_ set) reads into the image
        // it writes. The caller makes the picture visible, or leaves it to the
        // barrier between the two when its own dispatch wrote it.
        void    recordMotionBlur(VkCommandBuffer cb, uint32_t frame, VkDescriptorSet pictureSet,
                                 uint32_t width, uint32_t height, const MotionBlur& blur);
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_TAA_RESOLVE_HPP
