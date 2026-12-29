// VisibilityPass — which triangle each pixel of the G-buffer shows.
//
// In dense plants a triangle is about as small as a pixel. The G-buffer's
// pixel program, which reads textures and writes five images, then runs several
// times for every pixel of the picture: once for each leaf of a stack that is
// nearer than the ones drawn before it, and for the whole of a 2x2 block of
// pixels where a triangle covers only one of them. Here the triangles are drawn
// first by a program that writes one number for the triangle and nothing else
// (gbuffer_vis.frag), and then one triangle over the whole picture runs the
// G-buffer's program once per pixel, for the triangle that was left
// (gbuffer.frag under VIS_RESOLVE, gbuffer_triangle.glsl).
//
// What it cannot take is drawn after that the ordinary way, against the depth
// that is there: materials with holes, blend decals, particles.
//
// The primary view at one sample a pixel; VulkanRenderer::Impl::
// recordGbufferByTriangle records it.

#ifndef THREEPP_VULKAN_VISIBILITY_PASS_HPP
#define THREEPP_VULKAN_VISIBILITY_PASS_HPP

#include "threepp/renderers/vulkan/VulkanResources.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <future>
#include <vector>

namespace threepp::vulkan {

    class VulkanContext;

    class VisibilityPass {

    public:
        // rasterSets, rasterLayout: the G-buffer pipelines' descriptor set layout and
        // pipeline layout. surfacePass: the G-buffer's render pass that keeps the depth
        // it finds; not owned. The pipelines compile on a thread of their own (ready()).
        VisibilityPass(VulkanContext& ctx, uint32_t framesInFlight, VkDescriptorSetLayout rasterSets,
                       VkPipelineLayout rasterLayout, VkRenderPass surfacePass);
        ~VisibilityPass();
        VisibilityPass(const VisibilityPass&) = delete;
        VisibilityPass& operator=(const VisibilityPass&) = delete;

        // The image, and its framebuffers with the G-buffer's depth images
        // ([framesInFlight]). Does nothing while size and views are the ones it has;
        // a change is only allowed while no frame in flight uses the old ones, as
        // HiZPyramid::resize.
        void resize(VkExtent2D extent, const VkImageView* depthViews);

        // The pipelines are compiled and the images are there. `wait`: for the compile.
        [[nodiscard]] bool ready(bool wait);

        // Begins the render pass the triangles go into: `first` clears the image and the
        // depth, a second one of the same frame adds to them. The caller draws and ends it.
        void beginTriangles(VkCommandBuffer cb, uint32_t frame, bool first) const;
        [[nodiscard]] VkPipeline meshes() const { return meshes_; }
        [[nodiscard]] VkPipeline clusters() const { return clusters_; }

        // Within the surface pass: the G-buffer's five images for every pixel that shows a
        // triangle. rasterSet: the frame's set of the G-buffer pipelines. visibleClusters:
        // ClusterPass::visibleAddress, 0 where none are drawn. drawn: the size of the
        // picture. Binds a pipeline and a layout of its own.
        void recordSurfaces(VkCommandBuffer cb, VkDescriptorSet rasterSet, VkDeviceAddress visibleClusters,
                            VkExtent2D drawn) const;

    private:
        VulkanContext& ctx_;
        uint32_t       framesInFlight_;

        VkRenderPass          passes_[2]     = {};// [0] clears, [1] adds
        VkSampler             sampler_       = VK_NULL_HANDLE;
        VkDescriptorSetLayout dsLayout_      = VK_NULL_HANDLE;
        VkDescriptorPool      descPool_      = VK_NULL_HANDLE;
        VkDescriptorSet       set_           = VK_NULL_HANDLE;
        VkPipelineLayout      surfaceLayout_ = VK_NULL_HANDLE;
        VkPipeline            meshes_        = VK_NULL_HANDLE;
        VkPipeline            clusters_      = VK_NULL_HANDLE;
        VkPipeline            surfaces_      = VK_NULL_HANDLE;
        std::future<void>     compiling_;

        Image2D                    triangles_;// rg32ui, one for every frame in flight: each writes it before it reads it
        std::vector<VkFramebuffer> framebuffers_;
        std::vector<uint64_t>      depthSerials_;// imageViewSerial of the depth views they were made with

        void createRenderPasses();
        void createLayouts(VkDescriptorSetLayout rasterSets);
        void createPipelines(VkPipelineLayout rasterLayout, VkRenderPass surfacePass);
        void destroyImages();
    };

}// namespace threepp::vulkan

#endif// THREEPP_VULKAN_VISIBILITY_PASS_HPP
