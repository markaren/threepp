#include "threepp/renderers/vulkan/WindscreenPass.hpp"

#include "threepp/renderers/vulkan/VulkanContext.hpp"

#include "threepp/renderers/vulkan/shaders/windscreen_drop.frag.spv.h"
#include "threepp/renderers/vulkan/shaders/windscreen_drop.vert.spv.h"
#include "threepp/renderers/vulkan/shaders/windscreen_film.frag.spv.h"
#include "threepp/renderers/vulkan/shaders/windscreen_pane.frag.spv.h"
#include "threepp/renderers/vulkan/shaders/windscreen_pane.vert.spv.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace threepp::vulkan {

    namespace {

        struct WindscreenPush {
            uint32_t pane;
            uint32_t first;
            uint32_t film; // the film's first word in the water buffer
            uint32_t cells;// its columns | rows << 16
        };

        constexpr uint32_t     kPaneVertices = 48u * 24u * 6u;// windscreen_common.glsl kPaneCols x kPaneRows
        constexpr VkDeviceSize kHeaderBytes  = sizeof(WindscreenPass::PaneGpu) * WindscreenPass::kMaxPanes;
        constexpr VkDeviceSize kDropBytes    = 32;

        uint32_t mipCount(uint32_t w, uint32_t h) {
            uint32_t n = 1;
            while ((w | h) > 1u) {
                w = std::max(1u, w / 2u);
                h = std::max(1u, h / 2u);
                ++n;
            }
            return n;
        }

    }// namespace

    WindscreenPass::WindscreenPass(VulkanContext& ctx, uint32_t framesInFlight, RetireImageFn retireImage,
                                   RetireBufferFn retireBuffer)
        : ctx_(ctx), framesInFlight_(framesInFlight), retireImage_(std::move(retireImage)),
          retireBuffer_(std::move(retireBuffer)) {
        water_.resize(framesInFlight_);
        draws_.resize(framesInFlight_);
    }

    WindscreenPass::~WindscreenPass() {
        VkDevice d = ctx_.device();
        if (panePipe_) vkDestroyPipeline(d, panePipe_, nullptr);
        if (filmPipe_) vkDestroyPipeline(d, filmPipe_, nullptr);
        if (dropPipe_) vkDestroyPipeline(d, dropPipe_, nullptr);
        if (paneLayout_) vkDestroyPipelineLayout(d, paneLayout_, nullptr);
        if (dsLayout_) vkDestroyDescriptorSetLayout(d, dsLayout_, nullptr);
        if (pool_) vkDestroyDescriptorPool(d, pool_, nullptr);
        if (linear_) vkDestroySampler(d, linear_, nullptr);
        if (nearest_) vkDestroySampler(d, nearest_, nullptr);
        destroyImage2D(ctx_.allocator(), d, backdrop_);
        for (auto& w : water_) destroyBuffer(ctx_.allocator(), w.buffer);
    }

    void WindscreenPass::createLayouts() {
        VkDevice d = ctx_.device();

        VkSamplerCreateInfo sci{};
        sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter    = VK_FILTER_LINEAR;
        sci.minFilter    = VK_FILTER_LINEAR;
        sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod       = VK_LOD_CLAMP_NONE;
        check(vkCreateSampler(d, &sci, nullptr, &linear_), "vkCreateSampler(windscreen.linear)");
        sci.magFilter  = VK_FILTER_NEAREST;
        sci.minFilter  = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.maxLod     = 0.f;
        check(vkCreateSampler(d, &sci, nullptr, &nearest_), "vkCreateSampler(windscreen.nearest)");

        VkDescriptorSetLayoutBinding b[3]{};
        b[0].binding         = 0;
        b[0].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        b[0].descriptorCount = 1;
        b[0].stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT;
        b[1]                 = b[0];
        b[1].binding         = 1;
        b[2].binding         = 2;
        b[2].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[2].descriptorCount = 1;
        b[2].stageFlags      = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 3;
        dslci.pBindings    = b;
        check(vkCreateDescriptorSetLayout(d, &dslci, nullptr, &dsLayout_), "vkCreateDescriptorSetLayout(windscreen)");

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        pcr.size       = sizeof(WindscreenPush);
        VkPipelineLayoutCreateInfo plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 1;
        plci.pSetLayouts            = &dsLayout_;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges    = &pcr;
        check(vkCreatePipelineLayout(d, &plci, nullptr, &paneLayout_), "vkCreatePipelineLayout(windscreen)");

        VkDescriptorPoolSize ps[2]{};
        ps[0].type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        ps[0].descriptorCount = 2 * framesInFlight_;
        ps[1].type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ps[1].descriptorCount = framesInFlight_;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = framesInFlight_;
        dpci.poolSizeCount = 2;
        dpci.pPoolSizes    = ps;
        check(vkCreateDescriptorPool(d, &dpci, nullptr, &pool_), "vkCreateDescriptorPool(windscreen)");
        std::vector<VkDescriptorSetLayout> layouts(framesInFlight_, dsLayout_);
        sets_.resize(framesInFlight_);
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool     = pool_;
        dsai.descriptorSetCount = framesInFlight_;
        dsai.pSetLayouts        = layouts.data();
        check(vkAllocateDescriptorSets(d, &dsai, sets_.data()), "vkAllocateDescriptorSets(windscreen)");
    }

    void WindscreenPass::ensurePipelines(VkFormat colorFormat, VkSampleCountFlagBits samples) {
        if (dropPipe_ != VK_NULL_HANDLE) return;
        if (dsLayout_ == VK_NULL_HANDLE) createLayouts();
        VkDevice d = ctx_.device();

        VkPipelineVertexInputStateCreateInfo vi{};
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
        rs.cullMode    = VK_CULL_MODE_NONE;
        rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth   = 1.f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = samples;
        // Tested against the overlay's (unjittered, reverse-Z) scene depth, so
        // the dash, the pillars and a mirror in front of the glass hide it.
        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable  = VK_TRUE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp   = VK_COMPARE_OP_GREATER_OR_EQUAL;
        VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynci{};
        dynci.sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynci.dynamicStateCount = 2;
        dynci.pDynamicStates    = dyn;
        VkPipelineRenderingCreateInfo prci{};
        prci.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        prci.colorAttachmentCount    = 1;
        prci.pColorAttachmentFormats = &colorFormat;
        prci.depthAttachmentFormat   = VK_FORMAT_D32_SFLOAT;

        auto build = [&](const uint32_t* vs, size_t vsBytes, const uint32_t* fs, size_t fsBytes,
                         const VkPipelineColorBlendAttachmentState& blend, const char* name) {
            VkShaderModule vm = createShaderModule(d, vs, vsBytes, name);
            VkShaderModule fm = createShaderModule(d, fs, fsBytes, name);
            VkPipelineShaderStageCreateInfo st[2]{};
            st[0].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            st[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
            st[0].module = vm;
            st[0].pName  = "main";
            st[1]        = st[0];
            st[1].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
            st[1].module = fm;
            VkPipelineColorBlendStateCreateInfo cb{};
            cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
            cb.attachmentCount = 1;
            cb.pAttachments    = &blend;
            VkGraphicsPipelineCreateInfo gp{};
            gp.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            gp.pNext               = &prci;
            gp.stageCount          = 2;
            gp.pStages             = st;
            gp.pVertexInputState   = &vi;
            gp.pInputAssemblyState = &ia;
            gp.pViewportState      = &vp;
            gp.pRasterizationState = &rs;
            gp.pMultisampleState   = &ms;
            gp.pDepthStencilState  = &ds;
            gp.pColorBlendState    = &cb;
            gp.pDynamicState       = &dynci;
            gp.layout              = paneLayout_;
            VkPipeline p = VK_NULL_HANDLE;
            check(vkCreateGraphicsPipelines(d, ctx_.pipelineCache(), 1, &gp, nullptr, &p), name);
            vkDestroyShaderModule(d, vm, nullptr);
            vkDestroyShaderModule(d, fm, nullptr);
            return p;
        };

        const VkColorComponentFlags rgba = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        // The glass: dst * src.
        VkPipelineColorBlendAttachmentState mul{};
        mul.blendEnable         = VK_TRUE;
        mul.srcColorBlendFactor = VK_BLEND_FACTOR_ZERO;
        mul.dstColorBlendFactor = VK_BLEND_FACTOR_SRC_COLOR;
        mul.colorBlendOp        = VK_BLEND_OP_ADD;
        mul.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        mul.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        mul.alphaBlendOp        = VK_BLEND_OP_ADD;
        mul.colorWriteMask      = rgba;
        panePipe_ = build(kWindscreenPaneVertSpv, sizeof(kWindscreenPaneVertSpv), kWindscreenPaneFragSpv,
                          sizeof(kWindscreenPaneFragSpv), mul, "vkCreateGraphicsPipelines(windscreen.pane)");
        // The film and the drops: over it, by their coverage.
        VkPipelineColorBlendAttachmentState over{};
        over.blendEnable         = VK_TRUE;
        over.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        over.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        over.colorBlendOp        = VK_BLEND_OP_ADD;
        over.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        over.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        over.alphaBlendOp        = VK_BLEND_OP_ADD;
        over.colorWriteMask      = rgba;
        filmPipe_ = build(kWindscreenPaneVertSpv, sizeof(kWindscreenPaneVertSpv), kWindscreenFilmFragSpv,
                          sizeof(kWindscreenFilmFragSpv), over, "vkCreateGraphicsPipelines(windscreen.film)");
        dropPipe_ = build(kWindscreenDropVertSpv, sizeof(kWindscreenDropVertSpv), kWindscreenDropFragSpv,
                          sizeof(kWindscreenDropFragSpv), over, "vkCreateGraphicsPipelines(windscreen.drop)");
    }

    void WindscreenPass::resize(uint32_t width, uint32_t height) {
        if (width == 0u || height == 0u) return;
        if (backdrop_.image != VK_NULL_HANDLE && backdrop_.width == width && backdrop_.height == height) return;
        if (backdrop_.image != VK_NULL_HANDLE) {
            // A frame in flight may still read it.
            Image2D old = backdrop_;
            backdrop_   = {};
            if (retireImage_) retireImage_(std::move(old));
            else destroyImage2D(ctx_.allocator(), ctx_.device(), old);
        }
        backdrop_.width     = width;
        backdrop_.height    = height;
        backdrop_.mipLevels = mipCount(width, height);
        backdrop_.format    = VK_FORMAT_B8G8R8A8_UNORM;// the swapchain's

        VkImageCreateInfo ici{};
        ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType     = VK_IMAGE_TYPE_2D;
        ici.format        = backdrop_.format;
        ici.extent        = {width, height, 1};
        ici.mipLevels     = backdrop_.mipLevels;
        ici.arrayLayers   = 1;
        ici.samples       = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
        ici.usage         = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        check(vmaCreateImage(ctx_.allocator(), &ici, &aci, &backdrop_.image, &backdrop_.alloc, nullptr),
              "vmaCreateImage(windscreen.backdrop)");
        VkImageViewCreateInfo vci{};
        vci.sType                       = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image                       = backdrop_.image;
        vci.viewType                    = VK_IMAGE_VIEW_TYPE_2D;
        vci.format                      = backdrop_.format;
        vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        vci.subresourceRange.levelCount = backdrop_.mipLevels;
        vci.subresourceRange.layerCount = 1;
        check(vulkan::createImageView(ctx_.device(), &vci, nullptr, &backdrop_.view),
              "vulkan::createImageView(windscreen.backdrop)");
        ctx_.setObjectName(backdrop_.image, "windscreen.backdrop");
        ctx_.setObjectName(backdrop_.view, "windscreen.backdrop");
    }

    void WindscreenPass::ensureWater(uint32_t frame, VkDeviceSize bytes) {
        Water& w = water_[frame];
        if (w.buffer.handle != VK_NULL_HANDLE && w.capacity >= bytes) return;
        if (w.buffer.handle != VK_NULL_HANDLE) {
            Buffer old = w.buffer;
            w.buffer   = {};
            if (retireBuffer_) retireBuffer_(std::move(old));
            else destroyBuffer(ctx_.allocator(), old);
        }
        const VkDeviceSize cap = std::max<VkDeviceSize>(bytes + bytes / 2, kHeaderBytes + 1024 * kDropBytes);
        w.buffer   = createBuffer(ctx_.allocator(), ctx_.device(), cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                  VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,// (every pixel of a film reads it sixteen times)
                                  VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                          VMA_ALLOCATION_CREATE_MAPPED_BIT);
        w.capacity = cap;
        VmaAllocationInfo info{};
        vmaGetAllocationInfo(ctx_.allocator(), w.buffer.alloc, &info);
        w.mapped = info.pMappedData;
        ctx_.setObjectName(w.buffer.handle, "windscreen.water");
    }

    bool WindscreenPass::prepare(uint32_t frame, const std::vector<Pane>& panes, VkImageView gbufDepth) {
        auto& draws = draws_[frame];
        draws.clear();
        if (panes.empty() || !ready() || backdrop_.view == VK_NULL_HANDLE || gbufDepth == VK_NULL_HANDLE)
            return false;

        const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(panes.size()), kMaxPanes);
        std::size_t    dropCount = 0, filmWords = 0;
        for (uint32_t i = 0; i < n; ++i) {
            dropCount += panes[i].drops ? panes[i].drops->size() : 0u;
            filmWords += panes[i].film ? panes[i].film->size() : 0u;
        }
        ensureWater(frame, kHeaderBytes + dropCount * kDropBytes + filmWords * sizeof(uint32_t));
        Water& w = water_[frame];

        auto* base = static_cast<std::uint8_t*>(w.mapped);
        std::memset(base, 0, kHeaderBytes);
        uint32_t first = 0;
        VkDeviceSize filmAt = kHeaderBytes + dropCount * kDropBytes;
        for (uint32_t i = 0; i < n; ++i) {
            std::memcpy(base + i * sizeof(PaneGpu), &panes[i].gpu, sizeof(PaneGpu));
            const auto*    drops = panes[i].drops;
            const uint32_t count = drops ? static_cast<uint32_t>(drops->size()) : 0u;
            if (count > 0u) {
                static_assert(sizeof(Windscreen::Drop) == kDropBytes, "Windscreen::Drop must stay 32 bytes");
                std::memcpy(base + kHeaderBytes + first * kDropBytes, drops->data(), count * kDropBytes);
            }
            Draw draw{i, first, count};
            if (panes[i].film && !panes[i].film->empty()) {
                const VkDeviceSize bytes = panes[i].film->size() * sizeof(uint32_t);
                std::memcpy(base + filmAt, panes[i].film->data(), bytes);
                draw.film    = static_cast<uint32_t>(filmAt / sizeof(uint32_t));
                draw.columns = panes[i].filmColumns;
                draw.rows    = panes[i].filmRows;
                filmAt += bytes;
            }
            draws.push_back(draw);
            first += count;
        }
        vmaFlushAllocation(ctx_.allocator(), w.buffer.alloc, 0, filmAt);

        // Rewrite the set only when what it names changed (compared by serial:
        // a recreated view can keep the old handle's value).
        const uint64_t bSerial = imageViewSerial(backdrop_.view);
        const uint64_t dSerial = imageViewSerial(gbufDepth);
        if (w.backdropSerial != bSerial || w.depthSerial != dSerial || w.boundBuffer != w.buffer.handle) {
            VkDescriptorImageInfo  bi{linear_, backdrop_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo  di{nearest_, gbufDepth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
            VkDescriptorBufferInfo wi{w.buffer.handle, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet   ws[3]{};
            for (auto& x : ws) {
                x.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                x.dstSet          = sets_[frame];
                x.descriptorCount = 1;
            }
            ws[0].dstBinding     = 0;
            ws[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            ws[0].pImageInfo     = &bi;
            ws[1].dstBinding     = 1;
            ws[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            ws[1].pImageInfo     = &di;
            ws[2].dstBinding     = 2;
            ws[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[2].pBufferInfo    = &wi;
            vulkan::updateDescriptorSets(ctx_.device(), 3, ws, 0, nullptr);
            w.backdropSerial = bSerial;
            w.depthSerial    = dSerial;
            w.boundBuffer    = w.buffer.handle;
        }
        return true;
    }

    void WindscreenPass::recordBackdrop(VkCommandBuffer cb, VkImage swapImage, uint32_t width, uint32_t height) {
        const uint32_t levels = backdrop_.mipLevels;
        auto barrier = [&](uint32_t mip, uint32_t count, VkImageLayout from, VkImageLayout to,
                           VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                           VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
            VkImageMemoryBarrier2 b{};
            b.sType                         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            b.srcStageMask                  = srcStage;
            b.srcAccessMask                 = srcAccess;
            b.dstStageMask                  = dstStage;
            b.dstAccessMask                 = dstAccess;
            b.oldLayout                     = from;
            b.newLayout                     = to;
            b.srcQueueFamilyIndex           = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex           = VK_QUEUE_FAMILY_IGNORED;
            b.image                         = backdrop_.image;
            b.subresourceRange.aspectMask   = VK_IMAGE_ASPECT_COLOR_BIT;
            b.subresourceRange.baseMipLevel = mip;
            b.subresourceRange.levelCount   = count;
            b.subresourceRange.layerCount   = 1;
            VkDependencyInfo di{};
            di.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            di.imageMemoryBarrierCount = 1;
            di.pImageMemoryBarriers    = &b;
            vkCmdPipelineBarrier2(cb, &di);
        };
        constexpr auto kXfer = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        // One image for every frame in flight: wait for the last frame's
        // drops to finish reading it (their fragment stage), then discard it.
        barrier(0, levels, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0, kXfer, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkImageCopy region{};
        region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.extent         = {std::min(width, backdrop_.width), std::min(height, backdrop_.height), 1};
        vkCmdCopyImage(cb, swapImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, backdrop_.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        int32_t w = static_cast<int32_t>(backdrop_.width), h = static_cast<int32_t>(backdrop_.height);
        for (uint32_t m = 1; m < levels; ++m) {
            barrier(m - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, kXfer,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT, kXfer, VK_ACCESS_2_TRANSFER_READ_BIT);
            const int32_t nw = std::max(1, w / 2), nh = std::max(1, h / 2);
            VkImageBlit blit{};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, 1};
            blit.srcOffsets[1]  = {w, h, 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
            blit.dstOffsets[1]  = {nw, nh, 1};
            vkCmdBlitImage(cb, backdrop_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, backdrop_.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
            w = nw;
            h = nh;
        }
        constexpr auto kFrag = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        if (levels > 1u) {
            barrier(0, levels - 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    kXfer, VK_ACCESS_2_TRANSFER_READ_BIT, kFrag, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }
        barrier(levels - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kXfer,
                VK_ACCESS_2_TRANSFER_WRITE_BIT, kFrag, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    void WindscreenPass::recordDraw(VkCommandBuffer cb, uint32_t frame) {
        const auto& draws = draws_[frame];
        if (draws.empty() || !ready()) return;
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, paneLayout_, 0, 1, &sets_[frame], 0, nullptr);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, panePipe_);
        for (const auto& dr : draws) {
            const WindscreenPush pc{dr.pane, dr.first, 0u, 0u};
            vkCmdPushConstants(cb, paneLayout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(pc), &pc);
            vkCmdDraw(cb, kPaneVertices, 1, 0, 0);
        }
        if (std::any_of(draws.begin(), draws.end(), [](const Draw& dr) { return dr.columns > 0u; })) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, filmPipe_);
            for (const auto& dr : draws) {
                if (dr.columns == 0u) continue;
                const WindscreenPush pc{dr.pane, dr.first, dr.film, dr.columns | (dr.rows << 16u)};
                vkCmdPushConstants(cb, paneLayout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   sizeof(pc), &pc);
                vkCmdDraw(cb, kPaneVertices, 1, 0, 0);
            }
        }
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, dropPipe_);
        for (const auto& dr : draws) {
            if (dr.count == 0u) continue;
            const WindscreenPush pc{dr.pane, dr.first, 0u, 0u};
            vkCmdPushConstants(cb, paneLayout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(pc), &pc);
            vkCmdDraw(cb, 6, dr.count, 0, 0);
        }
    }

}// namespace threepp::vulkan
