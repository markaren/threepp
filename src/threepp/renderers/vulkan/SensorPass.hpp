// SensorPass — the camera's final image formation: lens distortion, lateral
// chromatic aberration, rolling shutter, vignetting and sensor noise, applied
// to the FINISHED frame on its way to the swapchain (sensor_image.comp gives
// the order and why).
//
// This runs LAST, after the overlay pass, and the reason is correctness rather
// than convenience (see sensor_image.comp for the full argument):
//
//   * a lens bends everything the camera sees, including the particle
//     billboards, lines and wireframe the overlay pass composites onto the
//     swapchain AFTER the TAA resolve. Warping earlier (in RCAS) distorted the
//     scene but not those, so overlays slid off the geometry they belong to;
//   * TAA and the DLSS/FSR upscalers average successive frames, so noise added
//     before the resolve gets filtered back out.
//
// It also keeps the overlay's depth test valid: that test runs against the
// raster G-buffer's depth in UNDISTORTED screen space, which is where the
// overlay geometry still is when the warp happens afterwards.
//
// MECHANISM. A gather warp cannot run in place, so `record` snapshots the
// finished swapchain image into an owned scratch (one vkCmdCopyImage), then
// dispatches sensor_image.comp to sample that scratch and write the swapchain.
// This costs a display-extent copy per frame — but ONLY while one of those is
// actually configured; `active()` is false otherwise and the caller skips the
// pass entirely, leaving the default path untouched.
//
// Snapshotting the swapchain rather than retargeting the upstream passes is
// deliberate: TaaResolve's RCAS/finalize descriptors are swapchain-image
// indexed, and the overlay pass attaches the swapchain view directly, so
// redirecting them all would have meant threading an alternate render target
// through several passes that have no other reason to know about one.

#ifndef THREEPP_VULKAN_SENSOR_PASS_HPP
#define THREEPP_VULKAN_SENSOR_PASS_HPP

#include "threepp/renderers/vulkan/LensRig.hpp"
#include "threepp/renderers/vulkan/VulkanResources.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <vector>

namespace threepp::vulkan {

    class VulkanContext;

    class TransientPool;

    class SensorPass {

    public:
        // Bind this pass's frame-local scratch into `pool` (TransientPool),
        // as view `view`'s. Call before the images are created; null keeps
        // dedicated allocations.
        void setTransientPool(TransientPool* pool, uint32_t view) {
            pool_     = pool;
            poolView_ = view;
        }

        SensorPass(VulkanContext& ctx, uint32_t framesInFlight);
        ~SensorPass();
        SensorPass(const SensorPass&) = delete;
        SensorPass& operator=(const SensorPass&) = delete;

        // Lens + sensor state for one frame. Filled by the caller from the
        // renderer's lens/noise settings (Impl::buildSensorParams).
        struct Params {
            bool     distortActive = false;
            bool     noiseActive   = false;
            uint32_t lensModel     = 0u;         // threepp::LensModel
            float    radial[4]     = {0, 0, 0, 0};// k1..k4
            float    tangential[2] = {0, 0};      // p1, p2
            // Normalized intrinsics (fx/W, fy/H, cx/W, cy/H) — resolution
            // independent, so render-extent values stay correct here at the
            // display extent.
            float    normK[4]  = {1.f, 1.f, 0.5f, 0.5f};
            float    overscan  = 1.f;
            uint32_t frameSeed = 0u;
            float    fullWell      = 20000.f;
            float    readNoise     = 3.f;
            float    darkElectrons = 0.f;
            float    prnu          = 0.f;
            float    isoGain       = 1.f;

            // The fisheye rig (LensRig.hpp): the frame's face layout, with
            // faceMask holding only the faces whose views rendered this frame,
            // and those views' colour targets (GENERAL layout) by face.
            bool             rigActive = false;
            lensrig::Frame   rig{};
            VkImage          faceImages[lensrig::kFaceCount]{};
            VkImageView      faceViews[lensrig::kFaceCount]{};

            // Vignetting (VulkanRenderer::Vignetting), in linear light.
            bool  vignetteActive = false;
            float vigNatural     = 1.f;
            float vigMechanical  = 0.f;
            float vigRadius      = 0.5f;
            // Lateral chromatic aberration: red / blue magnification minus 1.
            bool  caActive = false;
            float caRed    = 0.f;
            float caBlue   = 0.f;
            // Lens softness: the blur's standard deviation over the image height.
            bool  softActive = false;
            float softSigma  = 0.f;
            // Rolling shutter: the row scan time in frame intervals, and the
            // primary's motion G-buffer this frame (SHADER_READ_ONLY_OPTIMAL)
            // the gather follows.
            bool        rsActive    = false;
            float       rsReadout   = 0.f;
            VkImage     motionImage = VK_NULL_HANDLE;
            VkImageView motionView  = VK_NULL_HANDLE;

            [[nodiscard]] bool active() const {
                return distortActive || noiseActive || vignetteActive || caActive || softActive || rsActive;
            }
        };

        // (Re)allocate the snapshot scratch at the swapchain extent. Idempotent;
        // a no-op when the size is unchanged. Safe to call every frame — the
        // caller does, lazily, so a renderer that never sets a lens or noise
        // never pays the allocation.
        void resize(uint32_t width, uint32_t height);

        // Before the frame graph is built: size the snapshot and point this
        // slot's storage binding at `swapView`. False when there is nothing to
        // record (no lens or noise, or no snapshot at this extent).
        bool prepare(uint32_t frame, VkImageView swapView, uint32_t width, uint32_t height,
                     const Params& p);
        // This slot's snapshot scratch (valid once prepare returned true).
        [[nodiscard]] VkImage snapshotImage(uint32_t frame) const { return snapshot_[frame].image; }

        // The stage as two render-graph passes, which issues the transitions:
        // copy the swapchain (TRANSFER_SRC_OPTIMAL) into the snapshot
        // (TRANSFER_DST_OPTIMAL), then warp/noise the snapshot (SHADER_READ_
        // ONLY_OPTIMAL) back into the swapchain (GENERAL, storage write).
        void recordSnapshot(VkCommandBuffer cb, uint32_t frame, VkImage swapImage,
                            uint32_t width, uint32_t height);
        void recordApply(VkCommandBuffer cb, uint32_t frame, uint32_t width, uint32_t height,
                         const Params& p);

    private:
        TransientPool* pool_     = nullptr;// frame-local scratch (setTransientPool)
        uint32_t       poolView_ = 0;
        VulkanContext& ctx_;
        uint32_t       framesInFlight_;

        VkSampler sampler_ = VK_NULL_HANDLE;// LINEAR clamp — the warp resamples

        VkDescriptorSetLayout dsLayout_   = VK_NULL_HANDLE;
        VkPipelineLayout      pipeLayout_ = VK_NULL_HANDLE;
        VkPipeline            pipe_       = VK_NULL_HANDLE;
        VkDescriptorPool      descPool_   = VK_NULL_HANDLE;
        std::vector<VkDescriptorSet> sets_;// [framesInFlight]

        std::vector<Image2D> snapshot_;// [framesInFlight]
        uint32_t width_ = 0, height_ = 0;
        // The swapchain view each frame slot's descriptor currently points at;
        // the swapchain image index varies per frame, so the destination write
        // is refreshed only when it actually changes.
        std::vector<uint64_t> boundDst_;// imageViewSerial of the swapchain view each set holds
        // The fisheye rig's per-slot face bindings (imageViewSerial; 0 = the
        // snapshot stands in) and its uniform block, host-mapped per slot.
        std::vector<std::array<uint64_t, lensrig::kFaceCount>> boundFaces_;
        // The rolling shutter's motion binding per slot (imageViewSerial; 0 =
        // the snapshot stands in, which the shader never reads then).
        std::vector<uint64_t> boundMotion_;
        std::vector<Buffer> rigUbo_;
        std::vector<void*>  rigUboMapped_;

        void createPipeline();
        void createDescriptorPool();
        void destroySnapshots();
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_SENSOR_PASS_HPP
