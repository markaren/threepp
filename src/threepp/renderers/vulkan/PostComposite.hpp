// PostComposite — the camera/display end of the HDR post stack.
//
// The deferred shade writes the linear-HDR scene into BloomPass::sceneHdr;
// BloomPass (now pyramid-only) optionally builds the blurred bloom buffer
// from it. This pass closes the HDR path in ONE dispatch (post_composite.comp):
//
//   sceneHdr (+ bloom) → exposure → white balance (Bradford CAT, linear)
//     → tone map (incl. AgX) → sRGB encode → grading LUT (encoded domain)
//     → TAA input image
//
// Split out of BloomPass because tone mapping / camera response is not a
// bloom concern (the old layering violation): BloomPass owns the pyramid,
// PostComposite owns everything camera/display. With white balance and the
// grade inactive (the defaults) the dispatch reproduces the old
// composite.comp output byte-exactly.
//
// White balance: setWhiteBalance(temperatureK, tint) — estimates the scene
// illuminant's chromaticity on the Planckian locus (tint offsets
// perpendicular-ish via y), then Bradford-adapts scene-white → D65 in
// linear sRGB. 6500 K / 0 tint = identity (flag off, zero shader cost).
//
// Colour grade: setColorGrade(lift/gamma/gain, saturation, contrast) —
// baked on the CPU into a 33³ rgba16f LUT in the sRGB-ENCODED
// display-referred domain (the conventional space for grade wheels;
// perceptually uniform LUT coordinates) when the grade is set, and copied to
// the image by the next frame's own commands, so a grade may change every
// frame. Defaults = identity (flag off, LUT never sampled).
//
// HDR-MODE INPUT (FSR/DLSS upscaler path): when an external upscaler (FSR 3.1
// / DLSS) REPLACES the TAA resolve, it writes its upscaled linear-HDR output
// into TaaResolve's history write slot; PostComposite's binding 6 reads that
// slot (via the hdrMode push-constant flag), and this pass runs at DISPLAY
// resolution (not the render extent) doing exposure/WB/tonemap/grade/sRGB +
// the bloom add (the upscaler does not fold bloom in). The sky-mask source
// (rasterIdsTex) still lives at RENDER resolution, so `srcWidth`/`srcHeight`
// (recordDispatch) tell the shader how to scale its dispatch-space (display)
// texel index down to the mask's native texel grid.
//
// HDR-MODE OUTPUT: this pass can't write the LDR mode's per-frame-in-flight
// TAA-input image (that image is render-extent BGRA8; HDR mode's dispatch is
// display-extent) and writing the swapchain directly would need swapchain-
// image-indexed descriptor sets (this class is frame-in-flight-indexed only,
// matching every other consumer here). Instead HDR mode writes hdrOut_ — an
// owned per-frame-in-flight display-extent BGRA8 scratch — and the caller
// (VulkanRenderer::Impl) finalizes it into the swapchain via TaaResolve's
// existing swapchain-indexed RCAS/copy machinery (recordPostFinalize),
// exactly the pattern a downstream RCAS already uses on the LDR history
// slot. recordDispatch's hdrMode (a push-constant flag) selects which of the
// two outputs the shader writes;
// resizeHdrOutput must be called (once, at display-extent) before HDR mode
// is used.

#ifndef THREEPP_VULKAN_POST_COMPOSITE_HPP
#define THREEPP_VULKAN_POST_COMPOSITE_HPP

#include "threepp/renderers/vulkan/RenderGraph.hpp"
#include "threepp/renderers/vulkan/VulkanResources.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <vector>

namespace threepp::vulkan {

    class VulkanContext;

    class PostComposite {

    public:
        PostComposite(VulkanContext& ctx, VkCommandPool cmdPool, uint32_t framesInFlight);
        ~PostComposite();
        PostComposite(const PostComposite&) = delete;
        PostComposite& operator=(const PostComposite&) = delete;

        // Rewrite per-frame descriptor sets. One view per frame-in-flight:
        // the linear-HDR scene, the bloom pyramid's level 0, the raster ids
        // attachment (solid-bg sky bypass) and the TAA input (output).
        // hdrScenePerFrame (HDR mode only): TaaResolve's resolved HDR history
        // slot (TaaResolve::historyView(TaaResolve::writeSlotFor(f))) —
        // bound to a SEPARATE combined-image-sampler binding (6) from the
        // LDR-mode sceneHdrPerFrame, since the two are different resolutions
        // (render vs display extent) and the shader picks between them via
        // the hdrMode push-constant flag, not a descriptor rewrite.
        struct DescriptorWriteInputs {
            const VkImageView* sceneHdrPerFrame  = nullptr;// [framesInFlight]
            const VkImageView* bloomPerFrame     = nullptr;// [framesInFlight]
            const VkImageView* rasterIdsPerFrame = nullptr;// [framesInFlight] raster ids (.x = id+1)
            const VkImageView* taaInputPerFrame  = nullptr;// [framesInFlight]
            const VkImageView* hdrScenePerFrame  = nullptr;// [framesInFlight] HDR-mode-only
        };
        void rewriteDescriptors(const DescriptorWriteInputs& in);

        // (Re)allocate the HDR-mode output scratch at the DISPLAY extent (the
        // swapchain size — independent of renderScale). Idempotent; a no-op
        // if the size didn't change. Must run before the first HDR-mode
        // recordDispatch; call from the same resize path that recreates the
        // swapchain-extent images (TaaResolve::createImages et al).
        void resizeHdrOutput(uint32_t width, uint32_t height);
        [[nodiscard]] VkImageView hdrOutView(uint32_t frame) const { return hdrOut_[frame].view; }
        [[nodiscard]] VkImage     hdrOutImage(uint32_t frame) const { return hdrOut_[frame].image; }

        // ── Camera/display knobs (rare, UI-rate writes) ──────────────────────
        // Scene illuminant estimate: temperatureK on the Planckian locus
        // (1667–25000 K, 6500 = neutral), tint shifts green(−)/magenta(+).
        void setWhiteBalance(float temperatureK, float tint);

        struct ColorGrade {
            float lift[3]  = {0.f, 0.f, 0.f};
            float gamma[3] = {1.f, 1.f, 1.f};
            float gain[3]  = {1.f, 1.f, 1.f};
            float saturation = 1.f;
            float contrast   = 1.f;
        };
        // Bakes the LUT when the parameters change; the frame recorded next
        // carries it to the GPU ahead of its composite (recordLutUpload), so a
        // grade that changes every frame waits for nothing.
        void setColorGrade(const ColorGrade& grade);

        // What this composite applies, for overlay passes that must match it
        // (VulkanRenderer::setOverlayColorGrade): the white balance as a
        // row-major linear 3x3, and the grade parameters its LUT was baked from.
        [[nodiscard]] bool whiteBalanceActive() const { return wbActive_; }
        [[nodiscard]] const float* whiteBalanceMatrix() const { return wbMat_; }
        [[nodiscard]] bool colorGradeActive() const { return lutActive_; }
        [[nodiscard]] const ColorGrade& colorGrade() const { return grade_; }

        // Records the composite dispatch (leading sceneHdr write→read
        // barrier included). effBloomIntensity is the level-normalized
        // intensity (<= 0 skips the bloom add); exposureBits = the FULL
        // exposure, preExposureBits = the factor already baked into sceneHdr
        // by the shade/resolve (1.0 in legacy mode). solidBackground = the rgb
        // of a background that is a plain colour, or null; the test for its
        // pixels reads the raster ids attachment (rasterIdsPerFrame).
        // `srcWidth`/`srcHeight` = the RENDER-extent size of the sky-mask
        // source (rasterIdsTex) — needed only when width/height (the
        // dispatch extent) differ from it, i.e. HDR mode at renderScale<1.
        // Default 0 ⇒ assumed equal to width/height (today's LDR behaviour,
        // byte-identical). `hdrMode`: reads hdrScenePerFrame (no bloom re-add
        // — pass effBloomIntensity <= 0) and writes hdrOut_ instead of the
        // LDR-mode TAA-input target.
        void recordDispatch(VkCommandBuffer cb, uint32_t frame,
                            uint32_t width, uint32_t height,
                            uint32_t toneMapping, uint32_t exposureBits,
                            uint32_t preExposureBits,
                            const float* solidBackground, float effBloomIntensity,
                            uint32_t srcWidth = 0, uint32_t srcHeight = 0,
                            bool hdrMode = false, bool spriteLayer = false);

        // HDR mode: the ParticleField billboard HDR layer this frame's
        // dispatch blends into the scene before the tone map (bindings 8 and
        // 9; recordDispatch's `spriteLayer`). Writes this frame slot's set only
        // when the views changed (by serial), and only from the post-fence
        // window of that slot, while the graph is built — the set cannot be in
        // flight then.
        void setSpriteLayer(uint32_t frame, VkImageView overView, VkImageView addView);

        // Render-graph declaration of recordDispatch. The caller imports and
        // declares the frame's inputs (sceneHdr, bloom level 0, ids, the
        // HDR-mode scene) and its output; this adds the grade LUT.
        void declare(rg::RenderGraph& graph, rg::PassBuilder& pass) const;

    private:
        // 8 u32, the 3 vec4 white-balance rows, the HDR-mode source extent (+ padding), the background colour.
        static constexpr uint32_t kPushBytes = 112;

        VulkanContext& ctx_;
        VkCommandPool  cmdPool_;
        uint32_t       framesInFlight_;

        VkSampler sampler_        = VK_NULL_HANDLE;// LINEAR clamp — bloom upsample + LUT
        VkSampler nearestSampler_ = VK_NULL_HANDLE;// raster ids (uint texelFetch)
        Image2D   gradeLut_{};                     // 33³ rgba16f (3D image), GENERAL layout

        VkDescriptorSetLayout dsLayout_   = VK_NULL_HANDLE;
        VkPipelineLayout      pipeLayout_ = VK_NULL_HANDLE;
        VkPipeline            pipe_       = VK_NULL_HANDLE;
        VkDescriptorPool      descPool_   = VK_NULL_HANDLE;
        std::vector<VkDescriptorSet> sets_;// [framesInFlight]
        // Which sprite-layer views each set's bindings 8/9 name: the serials of
        // the alpha-over and additive views combined (see setSpriteLayer); 0 =
        // the placeholder rewriteDescriptors writes.
        std::vector<uint64_t> spriteSerials_;// [framesInFlight]

        // HDR-mode output scratch (display extent, bgra8 — matches the
        // swapchain channel order, same "no format qualifier" convention as
        // taa_resolve.comp's swapchain store). See the header comment above.
        std::vector<Image2D> hdrOut_;// [framesInFlight]
        uint32_t hdrOutW_ = 0, hdrOutH_ = 0;

        // White balance state: row-major 3×3 in linear sRGB (identity when
        // inactive; pushed as 3 vec4 rows).
        bool  wbActive_ = false;
        float wbMat_[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        bool  lutActive_ = false;
        ColorGrade grade_{};// the parameters the LUT holds (identity when inactive)

        static constexpr uint32_t kLutSize = 33;

        // The baked LUT on its way to the image: the texels, and one staging
        // buffer per frame slot (a slot's fence has passed when it records).
        std::vector<uint16_t> lutTexels_;
        std::vector<Buffer>   lutStaging_;// [framesInFlight], created on first use
        bool                  lutPending_ = false;

        void createLutImage();
        void bakeLut(const ColorGrade& grade);
        void recordLutUpload(VkCommandBuffer cb, uint32_t frame);
        void createPipeline();
        void createDescriptorPool();
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_POST_COMPOSITE_HPP
