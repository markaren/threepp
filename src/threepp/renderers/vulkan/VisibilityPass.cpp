#include "threepp/renderers/vulkan/VisibilityPass.hpp"

#include "threepp/renderers/vulkan/PipelineJobs.hpp"
#include "threepp/renderers/vulkan/VulkanContext.hpp"

#include "threepp/renderers/vulkan/shaders/gbuffer.frag.resolve.spv.h"
#include "threepp/renderers/vulkan/shaders/gbuffer_indirect.vert.vis.spv.h"
#include "threepp/renderers/vulkan/shaders/gbuffer_indirect.vert.vis_cluster.spv.h"
#include "threepp/renderers/vulkan/shaders/gbuffer_vis.frag.cluster.spv.h"
#include "threepp/renderers/vulkan/shaders/gbuffer_vis.frag.spv.h"
#include "threepp/renderers/vulkan/shaders/overlay_fullscreen.vert.spv.h"

#include <algorithm>
#include <array>
#include <chrono>

namespace threepp::vulkan {

    namespace {

        constexpr VkFormat kTriangleFormat = VK_FORMAT_R32G32_UINT;

        // gbuffer_triangle.glsl's ResolvePc.
        struct SurfacePc {
            VkDeviceAddress visibleClusters;
            float           ndcPerPixel[2];
        };
        static_assert(sizeof(SurfacePc) == 16, "gbuffer_triangle.glsl push-constant drift");

    }// namespace

    VisibilityPass::VisibilityPass(VulkanContext& ctx, uint32_t framesInFlight, VkDescriptorSetLayout rasterSets,
                                   VkPipelineLayout rasterLayout, VkRenderPass surfacePass)
        : ctx_(ctx), framesInFlight_(framesInFlight) {
        createRenderPasses();
        createLayouts(rasterSets);
        compiling_ = std::async(kThreadedPipelineBuilds ? std::launch::async : std::launch::deferred,
                                [this, rasterLayout, surfacePass] { createPipelines(rasterLayout, surfacePass); });
    }

    VisibilityPass::~VisibilityPass() {
        if (compiling_.valid()) compiling_.wait();
        VkDevice d = ctx_.device();
        destroyImages();
        for (VkPipeline p : {meshes_, clusters_, surfaces_})
            if (p) vkDestroyPipeline(d, p, nullptr);
        if (surfaceLayout_) vkDestroyPipelineLayout(d, surfaceLayout_, nullptr);
        if (descPool_)      vkDestroyDescriptorPool(d, descPool_, nullptr);
        if (dsLayout_)      vkDestroyDescriptorSetLayout(d, dsLayout_, nullptr);
        if (sampler_)       vkDestroySampler(d, sampler_, nullptr);
        for (VkRenderPass p : passes_)
            if (p) vkDestroyRenderPass(d, p, nullptr);
    }

    void VisibilityPass::createRenderPasses() {
        for (uint32_t k = 0; k < 2; ++k) {
            const bool first = k == 0u;
            VkAttachmentDescription a[2]{};
            a[0].format         = kTriangleFormat;
            a[0].samples        = VK_SAMPLE_COUNT_1_BIT;
            a[0].loadOp         = first ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            a[0].storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
            a[0].stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            a[0].initialLayout  = first ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            a[0].finalLayout    = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            a[1]                = a[0];
            a[1].format         = VK_FORMAT_D32_SFLOAT;
            a[1].initialLayout  = first ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            a[1].finalLayout    = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

            VkAttachmentReference color{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkAttachmentReference depth{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription  subpass{};
            subpass.pipelineBindPoint       = VK_PIPELINE_BIND_POINT_GRAPHICS;
            subpass.colorAttachmentCount    = 1;
            subpass.pColorAttachments       = &color;
            subpass.pDepthStencilAttachment = &depth;

            // The same two for both, as render-pass compatibility counts them. Before: the
            // last frame's surfaces, which read the one image, and between this frame's two
            // the depth pyramid's build. After: the pyramid, the second pass, the surfaces.
            constexpr VkPipelineStageFlags kTests =
                    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            constexpr VkAccessFlags kReadWrite =
                    VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            VkSubpassDependency deps[2]{};
            deps[0].srcSubpass    = VK_SUBPASS_EXTERNAL;
            deps[0].dstSubpass    = 0;
            deps[0].srcStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | kTests |
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            deps[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            deps[0].dstStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | kTests;
            deps[0].dstAccessMask = kReadWrite;
            deps[1].srcSubpass    = 0;
            deps[1].dstSubpass    = VK_SUBPASS_EXTERNAL;
            deps[1].srcStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | kTests;
            deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            deps[1].dstStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | kTests |
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            deps[1].dstAccessMask = kReadWrite | VK_ACCESS_SHADER_READ_BIT;

            VkRenderPassCreateInfo ci{};
            ci.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
            ci.attachmentCount = 2;
            ci.pAttachments    = a;
            ci.subpassCount    = 1;
            ci.pSubpasses      = &subpass;
            ci.dependencyCount = 2;
            ci.pDependencies   = deps;
            check(vkCreateRenderPass(ctx_.device(), &ci, nullptr, &passes_[k]), "vkCreateRenderPass(visibility)");
        }
    }

    void VisibilityPass::createLayouts(VkDescriptorSetLayout rasterSets) {
        VkDevice d = ctx_.device();

        VkSamplerCreateInfo sci{};
        sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter    = VK_FILTER_NEAREST;
        sci.minFilter    = VK_FILTER_NEAREST;
        sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        check(vkCreateSampler(d, &sci, nullptr, &sampler_), "vkCreateSampler(visibility)");

        VkDescriptorSetLayoutBinding b{};
        b.binding         = 0;
        b.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        b.descriptorCount = 1;
        b.stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 1;
        dslci.pBindings    = &b;
        check(vkCreateDescriptorSetLayout(d, &dslci, nullptr, &dsLayout_), "vkCreateDescriptorSetLayout(visibility)");

        VkDescriptorPoolSize       size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes    = &size;
        check(vkCreateDescriptorPool(d, &dpci, nullptr, &descPool_), "vkCreateDescriptorPool(visibility)");
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = descPool_;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts        = &dsLayout_;
        check(vkAllocateDescriptorSets(d, &ai, &set_), "vkAllocateDescriptorSets(visibility)");

        const VkDescriptorSetLayout sets[2] = {rasterSets, dsLayout_};
        VkPushConstantRange         pc{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(SurfacePc)};
        VkPipelineLayoutCreateInfo  plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 2;
        plci.pSetLayouts            = sets;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges    = &pc;
        check(vkCreatePipelineLayout(d, &plci, nullptr, &surfaceLayout_), "vkCreatePipelineLayout(visibility)");
    }

    void VisibilityPass::createPipelines(VkPipelineLayout rasterLayout, VkRenderPass surfacePass) {
        VkDevice d = ctx_.device();

        VkPipelineVertexInputStateCreateInfo vi{};// the vertex shaders read their buffers by address
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{};
        vp.sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1;
        vp.scissorCount  = 1;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode    = VK_CULL_MODE_NONE;// the triangles' is set at each draw
        rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth   = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable  = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp   = VK_COMPARE_OP_GREATER;// reverse-Z, as the G-buffer's own pipelines
        VkPipelineDepthStencilStateCreateInfo dsNone{};
        dsNone.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        std::array<VkPipelineColorBlendAttachmentState, 5> blend{};
        for (auto& a : blend)
            a.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo oneImage{};
        oneImage.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        oneImage.attachmentCount = 1;
        oneImage.pAttachments    = blend.data();
        VkPipelineColorBlendStateCreateInfo fiveImages = oneImage;
        fiveImages.attachmentCount                     = 5;
        const VkDynamicState states[3] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_CULL_MODE};
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = 3;
        dyn.pDynamicStates    = states;
        VkPipelineDynamicStateCreateInfo dynSurface = dyn;
        dynSurface.dynamicStateCount                = 2;

        const auto build = [&](const uint32_t* vert, size_t vertBytes, const uint32_t* frag, size_t fragBytes, bool surface,
                               const char* what) {
            VkPipelineShaderStageCreateInfo stages[2]{};
            stages[0].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = createShaderModule(d, vert, vertBytes, what);
            stages[0].pName  = "main";
            stages[1]        = stages[0];
            stages[1].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = createShaderModule(d, frag, fragBytes, what);

            VkGraphicsPipelineCreateInfo ci{};
            ci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            ci.stageCount          = 2;
            ci.pStages             = stages;
            ci.pVertexInputState   = &vi;
            ci.pInputAssemblyState = &ia;
            ci.pViewportState      = &vp;
            ci.pRasterizationState = &rs;
            ci.pMultisampleState   = &ms;
            ci.pDepthStencilState  = surface ? &dsNone : &ds;
            ci.pColorBlendState    = surface ? &fiveImages : &oneImage;
            ci.pDynamicState       = surface ? &dynSurface : &dyn;
            ci.layout              = surface ? surfaceLayout_ : rasterLayout;
            ci.renderPass          = surface ? surfacePass : passes_[0];
            VkPipeline     out     = VK_NULL_HANDLE;
            const VkResult result  = vkCreateGraphicsPipelines(d, ctx_.pipelineCache(), 1, &ci, nullptr, &out);
            vkDestroyShaderModule(d, stages[0].module, nullptr);
            vkDestroyShaderModule(d, stages[1].module, nullptr);
            check(result, what);
            return out;
        };
        meshes_   = build(kGbufferVisVertSpv, sizeof(kGbufferVisVertSpv), kGbufferVisFragSpv, sizeof(kGbufferVisFragSpv), false,
                          "visibility (meshes)");
        clusters_ = build(kGbufferVisClusterVertSpv, sizeof(kGbufferVisClusterVertSpv), kGbufferVisClusterFragSpv,
                          sizeof(kGbufferVisClusterFragSpv), false, "visibility (clusters)");
        surfaces_ = build(kOverlayFullscreenVertSpv, sizeof(kOverlayFullscreenVertSpv), kGbufferResolveFragSpv,
                          sizeof(kGbufferResolveFragSpv), true, "visibility (surfaces)");
    }

    void VisibilityPass::destroyImages() {
        for (VkFramebuffer f : framebuffers_) vkDestroyFramebuffer(ctx_.device(), f, nullptr);
        framebuffers_.clear();
        depthSerials_.clear();
        destroyImage2D(ctx_.allocator(), ctx_.device(), triangles_);
    }

    void VisibilityPass::resize(VkExtent2D extent, const VkImageView* depthViews) {
        std::vector<uint64_t> serials(framesInFlight_);
        for (uint32_t f = 0; f < framesInFlight_; ++f) serials[f] = imageViewSerial(depthViews[f]);
        if (triangles_.image && triangles_.width == extent.width && triangles_.height == extent.height && serials == depthSerials_)
            return;

        VkDevice d = ctx_.device();
        destroyImages();

        VkImageCreateInfo ici{};
        ici.sType       = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType   = VK_IMAGE_TYPE_2D;
        ici.format      = kTriangleFormat;
        ici.extent      = {extent.width, extent.height, 1};
        ici.mipLevels   = 1;
        ici.arrayLayers = 1;
        ici.samples     = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling      = VK_IMAGE_TILING_OPTIMAL;
        ici.usage       = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO;
        check(vmaCreateImage(ctx_.allocator(), &ici, &aci, &triangles_.image, &triangles_.alloc, nullptr), "vmaCreateImage(visibility)");
        ctx_.setObjectName(triangles_.image, "visibility.triangles");
        triangles_.width  = extent.width;
        triangles_.height = extent.height;
        triangles_.format = kTriangleFormat;

        VkImageViewCreateInfo vci{};
        vci.sType                       = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image                       = triangles_.image;
        vci.viewType                    = VK_IMAGE_VIEW_TYPE_2D;
        vci.format                      = kTriangleFormat;
        vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        vci.subresourceRange.levelCount = 1;
        vci.subresourceRange.layerCount = 1;
        check(vulkan::createImageView(d, &vci, nullptr, &triangles_.view), "vkCreateImageView(visibility)");

        framebuffers_.resize(framesInFlight_);
        for (uint32_t f = 0; f < framesInFlight_; ++f) {
            const VkImageView       views[2] = {triangles_.view, depthViews[f]};
            VkFramebufferCreateInfo fci{};
            fci.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fci.renderPass      = passes_[0];
            fci.attachmentCount = 2;
            fci.pAttachments    = views;
            fci.width           = extent.width;
            fci.height          = extent.height;
            fci.layers          = 1;
            check(vkCreateFramebuffer(d, &fci, nullptr, &framebuffers_[f]), "vkCreateFramebuffer(visibility)");
        }
        depthSerials_ = std::move(serials);

        VkDescriptorImageInfo info{sampler_, triangles_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet  w{};
        w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet          = set_;
        w.descriptorCount = 1;
        w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo      = &info;
        vulkan::updateDescriptorSets(d, 1, &w, 0, nullptr);
    }

    bool VisibilityPass::ready(bool wait) {
        if (framebuffers_.empty()) return false;
        if (compiling_.valid()) {
            if (!wait && kThreadedPipelineBuilds && compiling_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
            compiling_.get();// a compile that failed says so here, on the renderer's thread
        }
        return true;
    }

    void VisibilityPass::beginTriangles(VkCommandBuffer cb, uint32_t frame, bool first) const {
        const VkClearValue    clears[2]{};// no triangle, and reverse-Z's far end
        VkRenderPassBeginInfo bi{};
        bi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        bi.renderPass        = passes_[first ? 0 : 1];
        bi.framebuffer       = framebuffers_[frame];
        bi.renderArea.extent = {triangles_.width, triangles_.height};
        bi.clearValueCount   = first ? 2u : 0u;
        bi.pClearValues      = first ? clears : nullptr;
        vkCmdBeginRenderPass(cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
    }

    void VisibilityPass::recordSurfaces(VkCommandBuffer cb, VkDescriptorSet rasterSet, VkDeviceAddress visibleClusters,
                                        VkExtent2D drawn) const {
        const VkDescriptorSet sets[2] = {rasterSet, set_};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, surfaces_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, surfaceLayout_, 0, 2, sets, 0, nullptr);
        const SurfacePc pc{visibleClusters,
                           {2.f / static_cast<float>(std::max(drawn.width, 1u)), 2.f / static_cast<float>(std::max(drawn.height, 1u))}};
        vkCmdPushConstants(cb, surfaceLayout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
        vkCmdDraw(cb, 3, 1, 0, 0);
    }

}// namespace threepp::vulkan
