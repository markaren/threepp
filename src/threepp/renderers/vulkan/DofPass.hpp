// DofPass — thin-lens depth of field on the linear-HDR scene.
//
// Runs between the shade/denoise (sceneHdr final) and the bloom pyramid /
// PostComposite, so defocused highlights still bloom and tone-map as HDR.
// Consumes the raster G-buffer depth, which the hybrid prepass rasterizes
// for TAA anyway. Under DLSS ray reconstruction, and with DLSS in the fast
// mode, a second instance runs on the upscaled picture instead, after the
// evaluate (VulkanCoreRecord.cpp, addUpscaleAndPostPasses): there the colour is
// at the display extent and the depth at the render extent.
//
// Scatter as gather at half res, by the share of the lens each point fills:
//   1. dof_setup   : every pixel divided between what is out of focus in front
//                    of the focus plane, out of focus behind it, and sharp;
//                    the layers at half res, and the radii of each 8x8 tile
//   2. dof_tile x2 : the largest disc that reaches each tile = how far to look
//   3. dof_sparks x2: bright points taken out of the layers, into a list, the
//                    clearest first and no more than kDiscLayers allows
//   4. dof_down    : the layers' mip chains, what the samples are read from
//   5. dof_gather  : the blurred layer in front with its coverage, the blurred
//                    picture behind, and a guess at what the former hides
//   6. dof_spark   : the bright points drawn as discs
//   7. dof_combine : full res, over the sharp picture in place
// What they compute is described in the shaders, the blur itself in dof_gather.
// The picture to measure against is the path tracer's: it follows the same lens
// (VulkanRenderer::pathTraceToFile).
//
// Limits: a pixel has one depth, so what is seen in a mirror or through glass is
// blurred as the surface is; and what a thing in front hides is not in the
// picture, so its see-through edge shows what is round it instead.
//
// CoC comes from the CAMERA, not a strength slider: aperture = the f-number
// from setCameraExposure, focal length from the camera's vertical FOV on a
// its own sensor, focus plane = setFocusDistance. cocScale =
// f²/(N·(S−f)) · (H/sensorH) · 0.5, H the height in pixels of the colour it
// defocuses, is precomputed CPU-side per frame (VulkanCoreRecord.cpp, addDof).
//
// The scratch images are a SINGLE set (not per frame-in-flight): they are
// written and consumed inside one command buffer, and the render graph orders
// each frame's after the one before. The leading barrier in record() does the
// same for the buffer of bright points, which the graph does not know.

#ifndef THREEPP_VULKAN_DOF_PASS_HPP
#define THREEPP_VULKAN_DOF_PASS_HPP

#include "threepp/renderers/vulkan/RenderGraph.hpp"
#include "threepp/renderers/vulkan/VulkanResources.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <vector>

namespace threepp::vulkan {

    class VulkanContext;

    class TransientPool;

    class DofPass {

    public:
        // Bind this pass's frame-local scratch into `pool` (TransientPool),
        // as view `view`'s. Call before the images are created; null keeps
        // dedicated allocations.
        void setTransientPool(TransientPool* pool, uint32_t view) {
            pool_     = pool;
            poolView_ = view;
        }

        DofPass(VulkanContext& ctx, VkCommandPool cmdPool, uint32_t framesInFlight);
        ~DofPass();
        DofPass(const DofPass&) = delete;
        DofPass& operator=(const DofPass&) = delete;

        // (Re)create the scratch for `width × height` (the extent of
        // the colour it defocuses) if it changed, and (re)write every
        // descriptor set. One view / buffer per frame-in-flight.
        struct ResizeInputs {
            const VkBuffer*    cameraUbos       = nullptr;// [framesInFlight]
            const VkImageView* depthPerFrame    = nullptr;// [framesInFlight] raster D32, read-only layout
            const VkImageView* sceneHdrPerFrame = nullptr;// [framesInFlight] the colour, rgba16f GENERAL
        };
        void resize(uint32_t width, uint32_t height, const ResizeInputs& in);

        // Give the memory back. The device must be idle; resize() brings it back.
        void release();

        [[nodiscard]] bool valid() const { return layers_[0].image != VK_NULL_HANDLE; }

        // Record the dispatches and the barriers between them. width/height
        // = the extent of the colour it defocuses (the region render extent,
        // or the display extent after DLSS ray reconstruction);
        // depthWidth/depthHeight = the depth's extent, when that differs (0:
        // the colour's); depthShiftX/Y = where this frame's sub-pixel jitter
        // moved the depth's content, in depth texels, x right and y down,
        // when the colour has none (the upscaled picture). cocScale/focusDist
        // as documented above, maxCocPx = the largest radius a point is spread
        // over, in the colour's pixels. exposure = what the tone mapping will
        // multiply the colour by: the layers hold exposed light, so a dark
        // scene with a high exposure blurs as a bright one does. The barriers
        // against the colour's producer and consumers are the render graph's,
        // from declare().
        void record(VkCommandBuffer cb, uint32_t frame,
                    uint32_t width, uint32_t height,
                    float cocScale, float focusDist, float maxCocPx, float exposure,
                    uint32_t depthWidth = 0, uint32_t depthHeight = 0,
                    float depthShiftX = 0.f, float depthShiftY = 0.f);

        // Render-graph declaration of record: depth sampled, sceneHdr sampled
        // and read-modify-written, the scratch images read and written. The
        // caller imports depth and sceneHdr.
        void declare(rg::RenderGraph& graph, rg::PassBuilder& pass,
                     rg::ImageHandle depth, rg::ImageHandle sceneHdr) const;

    private:
        TransientPool* pool_     = nullptr;// frame-local scratch (setTransientPool)
        uint32_t       poolView_ = 0;
        VulkanContext& ctx_;
        VkCommandPool  cmdPool_;
        uint32_t       framesInFlight_;
        uint32_t       width_ = 0, height_ = 0;// full-res extent the images fit

        static constexpr uint32_t kLevels = 7;// of the layers' mip chains

        // rgba16f: colour multiplied by the layer's share of the pixel, the share.
        // 0 out of focus in front of the focus plane, 1 out of focus behind it,
        // 2 all but 0; 3 and 4 are 0 and 1 over their discs' area (dof_radius.glsl).
        static constexpr uint32_t kLayers = 5;
        Image2D layers_[kLayers]{};
        Image2D share_{};  // full res: the near and far share of each pixel, rg8
        Image2D nearOut_{};// blurred: colour times coverage, coverage
        Image2D farOut_{}; // blurred, behind the focus plane: colour times weight, weight
        Image2D hidden_{}; // what the layer in front hides
        Image2D discs_[2]{};// of the bright points: in front of the focus plane, behind it
        // Per 8x8 tile, the two dof_tile goes between: the largest near and far
        // and the smallest near and far radius that reach it; the mean brightness
        // round it and the mean of its log2 (rg16f).
        Image2D radii_[2]{};
        Image2D light_[2]{};
        std::array<Image2D*, 15> images_{&layers_[0], &layers_[1], &layers_[2], &layers_[3], &layers_[4], &share_, &nearOut_, &farOut_, &hidden_,
                                         &discs_[0], &discs_[1], &radii_[0], &radii_[1], &light_[0], &light_[1]};
        // The bright points, after their head (dof_sparks.glsl).
        struct SparkHead {
            VkDrawIndirectCommand draw;
            uint32_t              area[48];
        };
        static constexpr uint32_t kDiscLayers = 40;// all discs together cover the picture at most so many times (dof_sparks.glsl's)
        Buffer sparkBuffer_{};
        std::vector<VkImageView> levelViews_;// kLevels of each layer

        VkSampler nearestSampler_ = VK_NULL_HANDLE;// texelFetch users
        VkSampler linearSampler_  = VK_NULL_HANDLE;
        VkSampler mipSampler_     = VK_NULL_HANDLE;// linear within and between levels

        struct Stage {
            VkDescriptorSetLayout        setLayout      = VK_NULL_HANDLE;
            VkPipelineLayout             pipelineLayout = VK_NULL_HANDLE;
            VkPipeline                   pipeline       = VK_NULL_HANDLE;
            std::vector<VkDescriptorSet> sets;
        };
        Stage setup_;  // a set per frame in flight
        Stage tile_;   // along x, along y
        Stage sparks_;
        Stage down_;   // a set per level read
        Stage gather_;
        Stage draw_;   // dof_spark.vert / .frag
        Stage combine_;// a set per frame in flight

        // dof_pc.glsl
        struct Push {
            uint32_t fullW, fullH, halfW, halfH, depthW, depthH;
            float    depthShiftX, depthShiftY, cocScale, focusDist, maxCoc, exposure;
            uint32_t step;
        };

        VkDescriptorPool descPool_ = VK_NULL_HANDLE;

        Image2D createImage(uint32_t w, uint32_t h, uint32_t levels, VkFormat format, const char* label,
                            VkImageUsageFlags moreUsage = 0);
        void    destroyImages();
        void    createPipelines();
        void    createDrawPipeline();
        void    createDescriptorPool();
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_DOF_PASS_HPP
