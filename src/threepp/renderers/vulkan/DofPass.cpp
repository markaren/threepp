#include "threepp/renderers/vulkan/DofPass.hpp"
#include "threepp/renderers/vulkan/DescriptorShadow.hpp"
#include "threepp/renderers/vulkan/TransientPool.hpp"

#include "threepp/renderers/vulkan/VulkanContext.hpp"

#include "threepp/renderers/vulkan/shaders/dof_combine.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/dof_down.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/dof_gather.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/dof_setup.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/dof_spark.frag.spv.h"
#include "threepp/renderers/vulkan/shaders/dof_spark.vert.spv.h"
#include "threepp/renderers/vulkan/shaders/dof_sparks.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/dof_tile.comp.spv.h"

#include <algorithm>
#include <cstring>

namespace threepp::vulkan {

    DofPass::DofPass(VulkanContext& ctx, VkCommandPool cmdPool, uint32_t framesInFlight)
        : ctx_(ctx), cmdPool_(cmdPool), framesInFlight_(framesInFlight) {
        createPipelines();
        createDescriptorPool();
    }

    DofPass::~DofPass() {
        VkDevice d = ctx_.device();
        for (Stage* st : {&setup_, &tile_, &sparks_, &down_, &gather_, &draw_, &combine_}) {
            if (st->pipeline)       vkDestroyPipeline(d, st->pipeline, nullptr);
            if (st->pipelineLayout) vkDestroyPipelineLayout(d, st->pipelineLayout, nullptr);
            if (st->setLayout)      vkDestroyDescriptorSetLayout(d, st->setLayout, nullptr);
        }
        if (descPool_)      vkDestroyDescriptorPool(d, descPool_, nullptr);
        if (nearestSampler_) vkDestroySampler(d, nearestSampler_, nullptr);
        if (linearSampler_)  vkDestroySampler(d, linearSampler_, nullptr);
        if (mipSampler_)     vkDestroySampler(d, mipSampler_, nullptr);
        destroyImages();
    }

    void DofPass::release() {
        destroyImages();
        width_ = height_ = 0;
    }

    void DofPass::destroyImages() {
        VkDevice d = ctx_.device();
        for (VkImageView& v : levelViews_) {
            unregisterImageView(v);
            vkDestroyImageView(d, v, nullptr);
        }
        levelViews_.clear();
        for (Image2D* img : images_) destroyImage2D(ctx_.allocator(), d, *img);
        destroyBuffer(ctx_.allocator(), sparkBuffer_);
    }

    Image2D DofPass::createImage(uint32_t w, uint32_t h, uint32_t levels, VkFormat format, const char* label,
                                 VkImageUsageFlags moreUsage) {
        Image2D out{};
        out.width  = w;
        out.height = h;
        out.format = format;
        out.mipLevels = levels;

        VkImageCreateInfo ici{};
        ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType     = VK_IMAGE_TYPE_2D;
        ici.format        = format;
        ici.extent        = {w, h, 1};
        ici.mipLevels     = levels;
        ici.arrayLayers   = 1;
        ici.samples       = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
        ici.usage         = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | moreUsage;
        ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        // One set for every slot, so every slot's frame uses it (the pool's
        // Post group, beside the bloom pyramid and the TAA input).
        check(createImageMaybePooled(ctx_.allocator(), pool_, transientGroup(TransientPhase::Post, poolView_),
                                     kTransientAllSlots, ici, &out.image, &out.alloc),
              label);

        VkImageViewCreateInfo vci{};
        vci.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image    = out.image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format   = format;
        vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        vci.subresourceRange.levelCount = levels;
        vci.subresourceRange.layerCount = 1;
        check(vulkan::createImageView(ctx_.device(), &vci, nullptr, &out.view), label);
        ctx_.setObjectName(out.image, label);

        // UNDEFINED → GENERAL once; the pass keeps everything in GENERAL. A
        // pooled image is discarded at its first use in every frame instead.
        if (out.alloc == VK_NULL_HANDLE) return out;
        submitOneShot(ctx_.device(), ctx_.graphicsQueue(), cmdPool_, "dof", [&](VkCommandBuffer cb) {
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = out.image;
            b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            b.subresourceRange.levelCount = levels;
            b.subresourceRange.layerCount = 1;
            b.srcAccessMask = 0;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b);
        });
        return out;
    }

    void DofPass::createPipelines() {
        VkDevice d = ctx_.device();

        auto makeSampler = [&](VkFilter filter, VkSamplerMipmapMode mips, VkSampler& out) {
            VkSamplerCreateInfo sci{};
            sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            sci.magFilter    = filter;
            sci.minFilter    = filter;
            sci.mipmapMode   = mips;
            sci.maxLod       = VK_LOD_CLAMP_NONE;
            sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            check(vkCreateSampler(d, &sci, nullptr, &out), "vkCreateSampler(dof)");
        };
        makeSampler(VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, nearestSampler_);
        makeSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, linearSampler_);
        makeSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, mipSampler_);

        // One descriptor per type listed, `firstCount` of the first.
        auto makeLayout = [&](std::initializer_list<VkDescriptorType> types, uint32_t firstCount, Stage& st,
                              VkShaderStageFlags stages) {
            std::vector<VkDescriptorSetLayoutBinding> bnd;
            for (VkDescriptorType t : types) {
                VkDescriptorSetLayoutBinding b{};
                b.binding         = static_cast<uint32_t>(bnd.size());
                b.descriptorType  = t;
                b.descriptorCount = bnd.empty() ? firstCount : 1u;
                b.stageFlags      = stages;
                bnd.push_back(b);
            }
            VkDescriptorSetLayoutCreateInfo dlci{};
            dlci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dlci.bindingCount = static_cast<uint32_t>(bnd.size());
            dlci.pBindings    = bnd.data();
            check(vkCreateDescriptorSetLayout(d, &dlci, nullptr, &st.setLayout), "vkCreateDescriptorSetLayout(dof)");
            VkPushConstantRange pc{};
            pc.stageFlags = stages;
            pc.size       = sizeof(Push);
            VkPipelineLayoutCreateInfo plci{};
            plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plci.setLayoutCount         = 1;
            plci.pSetLayouts            = &st.setLayout;
            plci.pushConstantRangeCount = 1;
            plci.pPushConstantRanges    = &pc;
            check(vkCreatePipelineLayout(d, &plci, nullptr, &st.pipelineLayout), "vkCreatePipelineLayout(dof)");
        };
        auto makeStage = [&](std::initializer_list<VkDescriptorType> types, uint32_t firstCount, Stage& st,
                             const uint32_t* spv, size_t spvSize, const char* name) {
            makeLayout(types, firstCount, st, VK_SHADER_STAGE_COMPUTE_BIT);
            queueComputePipeline(ctx_, st.pipeline, st.pipelineLayout, spv, spvSize, name);
        };

        constexpr auto S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        constexpr auto I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        constexpr auto U = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        constexpr auto B = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        // cam, depth, scene -> near, far, back, near and far thin, tile radii, tile light, share
        makeStage({U, S, S, I, I, I, I, I, I, I, I}, 1, setup_, kDofSetupCompSpv, sizeof(kDofSetupCompSpv), "dof_setup");
        // radii, light -> radii, light
        makeStage({S, S, I, I}, 1, tile_, kDofTileCompSpv, sizeof(kDofTileCompSpv), "dof_tile");
        // tile light; near, far, back, near and far thin in place -> sparks
        makeStage({S, I, I, I, I, I, B}, 1, sparks_, kDofSparksCompSpv, sizeof(kDofSparksCompSpv), "dof_sparks");
        // the layers' level -> the next
        makeStage({S, I, I, I, I, I}, kLayers, down_, kDofDownCompSpv, sizeof(kDofDownCompSpv), "dof_down");
        // near, far, back, near and far thin, tile radii -> blurred near, far, hidden
        makeStage({S, S, S, S, S, S, I, I, I}, 1, gather_, kDofGatherCompSpv, sizeof(kDofGatherCompSpv), "dof_gather");
        // share, blurred near, far, hidden, near and far discs -> scene
        makeStage({S, S, S, S, S, S, I}, 1, combine_, kDofCombineCompSpv, sizeof(kDofCombineCompSpv), "dof_combine");

        // sparks, tile radii, near, far, near and far thin -> near and far discs
        makeLayout({B, S, S, S, S, S}, 1, draw_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT);
        createDrawPipeline();
    }

    void DofPass::createDrawPipeline() {
        const VkDevice d = ctx_.device();
        VkShaderModule vert = createShaderModule(d, kDofSparkVertSpv, sizeof(kDofSparkVertSpv), "vkCreateShaderModule(dof_spark.vert)");
        VkShaderModule frag = createShaderModule(d, kDofSparkFragSpv, sizeof(kDofSparkFragSpv), "vkCreateShaderModule(dof_spark.frag)");
        VkPipelineShaderStageCreateInfo stages[2]{};
        for (auto& st : stages) {
            st.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            st.pName = "main";
        }
        stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vert;
        stages[1].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = frag;

        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        VkPipelineViewportStateCreateInfo vp{};
        vp.sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1;
        vp.scissorCount  = 1;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode    = VK_CULL_MODE_NONE;
        rs.lineWidth   = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        // Light adds up. The coverage in .a is the blur's alone.
        VkPipelineColorBlendAttachmentState blend[2]{};
        for (auto& b : blend) {
            b.blendEnable         = VK_TRUE;
            b.srcColorBlendFactor = b.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            b.srcAlphaBlendFactor = b.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            b.colorWriteMask      = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
        }
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 2;
        cb.pAttachments    = blend;
        const VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = 2;
        dyn.pDynamicStates    = dynStates;

        const VkFormat formats[2] = {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT};
        VkPipelineRenderingCreateInfo prci{};
        prci.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        prci.colorAttachmentCount    = 2;
        prci.pColorAttachmentFormats = formats;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext               = &prci;
        gpci.stageCount          = 2;
        gpci.pStages             = stages;
        gpci.pVertexInputState   = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState      = &vp;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState   = &ms;
        gpci.pColorBlendState    = &cb;
        gpci.pDynamicState       = &dyn;
        gpci.layout              = draw_.pipelineLayout;
        check(vkCreateGraphicsPipelines(d, ctx_.pipelineCache(), 1, &gpci, nullptr, &draw_.pipeline),
              "vkCreateGraphicsPipelines(dof_spark)");
        vkDestroyShaderModule(d, vert, nullptr);
        vkDestroyShaderModule(d, frag, nullptr);
    }

    void DofPass::createDescriptorPool() {
        const uint32_t fif = framesInFlight_, down = kLevels - 1;
        VkDescriptorPoolSize sizes[4]{};
        sizes[0].type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        sizes[0].descriptorCount = fif * (2 + 6) + 2 * 2 + 1 + down * kLayers + 6 + 5;
        sizes[1].type            = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        sizes[1].descriptorCount = fif * (8 + 1) + 2 * 2 + 5 + down * kLayers + 3;
        sizes[2].type            = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        sizes[2].descriptorCount = fif;
        sizes[3].type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        sizes[3].descriptorCount = 2;

        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = fif * 2 + 2 + down + 3;
        dpci.poolSizeCount = 4;
        dpci.pPoolSizes    = sizes;
        check(vkCreateDescriptorPool(ctx_.device(), &dpci, nullptr, &descPool_),
              "vkCreateDescriptorPool(dof)");

        auto alloc = [&](Stage& st, uint32_t count) {
            std::vector<VkDescriptorSetLayout> layouts(count, st.setLayout);
            st.sets.resize(count);
            VkDescriptorSetAllocateInfo ai{};
            ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            ai.descriptorPool     = descPool_;
            ai.descriptorSetCount = count;
            ai.pSetLayouts        = layouts.data();
            check(vkAllocateDescriptorSets(ctx_.device(), &ai, st.sets.data()),
                  "vkAllocateDescriptorSets(dof)");
        };
        alloc(setup_, fif);
        alloc(tile_, 2);
        alloc(sparks_, 1);
        alloc(down_, down);
        alloc(gather_, 1);
        alloc(draw_, 1);
        alloc(combine_, fif);
    }

    void DofPass::resize(uint32_t width, uint32_t height, const ResizeInputs& in) {
        if (width == 0 || height == 0) return;
        if (width != width_ || height != height_) {
            destroyImages();
            width_  = width;
            height_ = height;
            // A multiple of the coarsest level's texel, so every level's texels
            // lie exactly over four of the level below.
            constexpr uint32_t kTexel = 1u << (kLevels - 1);
            const uint32_t hw = (width + 1u) / 2u, hh = (height + 1u) / 2u;
            const uint32_t pw = (hw + kTexel - 1u) / kTexel * kTexel, ph = (hh + kTexel - 1u) / kTexel * kTexel;
            const uint32_t tw = (hw + 7u) / 8u, th = (hh + 7u) / 8u;
            constexpr auto kRgba = VK_FORMAT_R16G16B16A16_SFLOAT;
            for (Image2D& img : layers_) img = createImage(pw, ph, kLevels, kRgba, "dof.layer");
            share_   = createImage(width, height, 1, VK_FORMAT_R8G8_UNORM, "dof.share");
            nearOut_ = createImage(hw, hh, 1, kRgba, "dof.nearOut");
            farOut_  = createImage(hw, hh, 1, kRgba, "dof.farOut");
            hidden_  = createImage(hw, hh, 1, kRgba, "dof.hidden");
            for (Image2D& img : discs_) img = createImage(hw, hh, 1, kRgba, "dof.discs", VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
            for (int i = 0; i < 2; ++i) {
                radii_[i] = createImage(tw, th, 1, kRgba, "dof.radii");
                light_[i] = createImage(tw, th, 1, VK_FORMAT_R16G16_SFLOAT, "dof.light");
            }
            // The head, then the sparks (dof_sparks.glsl), whose discs cover
            // kSparkPx pixels each or more.
            const VkDeviceSize sparks = std::max(hw * hh / 64u * kDiscLayers, 64u);
            sparkBuffer_ = createBuffer(ctx_.allocator(), ctx_.device(), sizeof(SparkHead) + VkDeviceSize{32} * sparks,
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                        VMA_MEMORY_USAGE_GPU_ONLY);
            for (const Image2D& img : layers_) {
                for (uint32_t m = 0; m < kLevels; ++m) {
                    VkImageViewCreateInfo vci{};
                    vci.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                    vci.image    = img.image;
                    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                    vci.format   = img.format;
                    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1};
                    VkImageView view = VK_NULL_HANDLE;
                    check(vulkan::createImageView(ctx_.device(), &vci, nullptr, &view), "createImageView(dof level)");
                    levelViews_.push_back(view);
                }
            }
        }
        // The view of one level of a layer.
        auto level = [&](uint32_t layer, uint32_t m) { return levelViews_[layer * kLevels + m]; };

        std::vector<VkWriteDescriptorSet>    writes;
        std::vector<VkDescriptorImageInfo>   imgInfos;
        std::vector<VkDescriptorBufferInfo>  bufInfos;
        imgInfos.reserve(framesInFlight_ * 17u + (kLevels - 1u) * 2u * kLayers + 28u);// pointed into: never grown
        bufInfos.reserve(framesInFlight_ + 2u);
        auto write = [&](VkDescriptorSet ds, uint32_t bind, VkDescriptorType type, uint32_t element = 0) -> VkWriteDescriptorSet& {
            VkWriteDescriptorSet w{};
            w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet          = ds;
            w.dstBinding      = bind;
            w.dstArrayElement = element;
            w.descriptorCount = 1;
            w.descriptorType  = type;
            writes.push_back(w);
            return writes.back();
        };
        auto sampled = [&](VkDescriptorSet ds, uint32_t bind, VkImageView v, VkSampler s,
                           VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL, uint32_t element = 0) {
            imgInfos.push_back({s, v, layout});
            write(ds, bind, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, element).pImageInfo = &imgInfos.back();
        };
        auto storage = [&](VkDescriptorSet ds, uint32_t bind, VkImageView v) {
            imgInfos.push_back({VK_NULL_HANDLE, v, VK_IMAGE_LAYOUT_GENERAL});
            write(ds, bind, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &imgInfos.back();
        };

        auto sparks = [&](VkDescriptorSet ds, uint32_t bind) {
            bufInfos.push_back({sparkBuffer_.handle, 0, VK_WHOLE_SIZE});
            write(ds, bind, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &bufInfos.back();
        };

        for (uint32_t f = 0; f < framesInFlight_; ++f) {
            const VkDescriptorSet ds = setup_.sets[f];
            bufInfos.push_back({in.cameraUbos[f], 0, VK_WHOLE_SIZE});
            write(ds, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER).pBufferInfo = &bufInfos.back();
            sampled(ds, 1, in.depthPerFrame[f], nearestSampler_, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
            sampled(ds, 2, in.sceneHdrPerFrame[f], nearestSampler_);
            for (uint32_t i = 0; i < kLayers; ++i) storage(ds, 3 + i, level(i, 0));
            storage(ds, 8, radii_[0].view);
            storage(ds, 9, light_[0].view);
            storage(ds, 10, share_.view);

            sampled(combine_.sets[f], 0, share_.view, nearestSampler_);
            sampled(combine_.sets[f], 1, nearOut_.view, linearSampler_);
            sampled(combine_.sets[f], 2, farOut_.view, linearSampler_);
            sampled(combine_.sets[f], 3, hidden_.view, linearSampler_);
            sampled(combine_.sets[f], 4, discs_[0].view, linearSampler_);
            sampled(combine_.sets[f], 5, discs_[1].view, linearSampler_);
            storage(combine_.sets[f], 6, in.sceneHdrPerFrame[f]);
        }
        for (uint32_t m = 0; m + 1 < kLevels; ++m) {
            for (uint32_t i = 0; i < kLayers; ++i) {
                sampled(down_.sets[m], 0, level(i, m), nearestSampler_, VK_IMAGE_LAYOUT_GENERAL, i);
                storage(down_.sets[m], 1 + i, level(i, m + 1));
            }
        }
        for (int i = 0; i < 2; ++i) {
            sampled(tile_.sets[i], 0, radii_[i].view, nearestSampler_);
            sampled(tile_.sets[i], 1, light_[i].view, nearestSampler_);
            storage(tile_.sets[i], 2, radii_[1 - i].view);
            storage(tile_.sets[i], 3, light_[1 - i].view);
        }
        sampled(sparks_.sets[0], 0, light_[0].view, linearSampler_);
        for (uint32_t i = 0; i < kLayers; ++i) storage(sparks_.sets[0], 1 + i, level(i, 0));
        sparks(sparks_.sets[0], 1 + kLayers);
        const VkDescriptorSet gs = gather_.sets[0];
        for (uint32_t i = 0; i < kLayers; ++i) sampled(gs, i, layers_[i].view, mipSampler_);
        sampled(gs, 5, radii_[0].view, linearSampler_);
        storage(gs, 6, nearOut_.view);
        storage(gs, 7, farOut_.view);
        storage(gs, 8, hidden_.view);
        sparks(draw_.sets[0], 0);
        sampled(draw_.sets[0], 1, radii_[0].view, linearSampler_);
        sampled(draw_.sets[0], 2, level(0, 0), linearSampler_);
        sampled(draw_.sets[0], 3, level(1, 0), linearSampler_);
        sampled(draw_.sets[0], 4, level(3, 0), linearSampler_);
        sampled(draw_.sets[0], 5, level(4, 0), linearSampler_);

        vulkan::updateDescriptorSets(ctx_.device(), static_cast<uint32_t>(writes.size()),
                                     writes.data(), 0, nullptr);
    }

    void DofPass::declare(rg::RenderGraph& graph, rg::PassBuilder& pass,
                          rg::ImageHandle depth, rg::ImageHandle sceneHdr) const {
        pass.use(depth, rg::sampled(VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL));
        pass.use(sceneHdr, rg::sampled(VK_IMAGE_LAYOUT_GENERAL));
        pass.use(sceneHdr, rg::storageReadWrite());
        for (const Image2D* img : images_) {
            const auto h = graph.importImage("dof.scratch", img->image, VK_IMAGE_ASPECT_COLOR_BIT, img->mipLevels,
                                             VK_IMAGE_LAYOUT_GENERAL);
            pass.use(h, rg::sampled(VK_IMAGE_LAYOUT_GENERAL));
            pass.use(h, rg::storageReadWrite());
        }
    }

    void DofPass::record(VkCommandBuffer cb, uint32_t frame,
                         uint32_t width, uint32_t height,
                         float cocScale, float focusDist, float maxCocPx, float exposure,
                         uint32_t depthWidth, uint32_t depthHeight,
                         float depthShiftX, float depthShiftY) {
        if (depthWidth == 0 || depthHeight == 0) {
            depthWidth  = width;
            depthHeight = height;
        }
        // Global compute→compute barrier between the dispatches. The scratch
        // images are shared, not per-frame-in-flight; the render graph orders
        // this frame's first scratch write after the previous frame's reads.
        // Every consumer reads the previous dispatch's output through a
        // SAMPLER (texelFetch / texture on a sampler2D), which synchronization2
        // counts as SHADER_SAMPLED_READ, not SHADER_STORAGE_READ: both are in
        // the destination scope, or the writes are not made visible to the
        // reads that need them.
        auto barrier = [&](VkPipelineStageFlags2 src = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VkAccessFlags2 srcAccess = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VkPipelineStageFlags2 dst = 0, VkAccessFlags2 dstAccess = 0) {
            VkMemoryBarrier2 mb{};
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask  = src;
            mb.srcAccessMask = srcAccess;
            mb.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | dst;
            mb.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                               VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                               VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | dstAccess;
            VkDependencyInfo di{};
            di.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            di.memoryBarrierCount = 1;
            di.pMemoryBarriers    = &mb;
            vkCmdPipelineBarrier2(cb, &di);
        };

        const uint32_t hw = (width + 1u) / 2u, hh = (height + 1u) / 2u;
        Push pc{width, height, hw, hh, depthWidth, depthHeight, depthShiftX, depthShiftY,
                cocScale, focusDist, maxCocPx, exposure > 0.f ? std::clamp(exposure, 1e-6f, 1e6f) : 1.f, 0};
        auto dispatch = [&](const Stage& st, VkDescriptorSet set, uint32_t w, uint32_t h, uint32_t step = 0) {
            pc.step = step;
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st.pipeline);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st.pipelineLayout, 0, 1, &set, 0, nullptr);
            vkCmdPushConstants(cb, st.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, (w + 7u) / 8u, (h + 7u) / 8u, 1);
        };

        // No sparks yet. The previous frame may still be drawing its own.
        barrier(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, 0,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const SparkHead none{{4, 0, 0, 0}, {}};
        vkCmdUpdateBuffer(cb, sparkBuffer_.handle, 0, sizeof(none), &none);

        dispatch(setup_, setup_.sets[frame], hw, hh);
        const uint32_t tw = (hw + 7u) / 8u, th = (hh + 7u) / 8u;
        for (uint32_t axis = 0; axis < 2; ++axis) {
            barrier();
            dispatch(tile_, tile_.sets[axis], tw, th, axis);
        }
        barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        for (uint32_t take = 0; take < 2; ++take) {
            if (take) barrier();
            dispatch(sparks_, sparks_.sets[0], (hw + 1u) / 2u, (hh + 1u) / 2u, take);
        }
        for (uint32_t m = 0; m + 1 < kLevels; ++m) {
            barrier();
            const uint32_t texel = 2u << m;// of the level written, in half-res pixels
            dispatch(down_, down_.sets[m], (hw + texel - 1u) / texel + 1u, (hh + texel - 1u) / texel + 1u, m);
        }
        barrier();
        dispatch(gather_, gather_.sets[0], hw, hh);

        // The bright points' discs.
        constexpr VkPipelineStageFlags2 kDraw = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        constexpr VkAccessFlags2 kBlend = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                kDraw, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | kBlend);
        VkRenderingAttachmentInfo targets[2]{};
        for (int i = 0; i < 2; ++i) {
            targets[i].sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            targets[i].imageView   = discs_[i].view;
            targets[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            targets[i].loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR;
            targets[i].storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
        }
        VkRenderingInfo ri{};
        ri.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea.extent    = {hw, hh};
        ri.layerCount           = 1;
        ri.colorAttachmentCount = 2;
        ri.pColorAttachments    = targets;
        vkCmdBeginRendering(cb, &ri);
        const VkViewport viewport{0.f, 0.f, static_cast<float>(hw), static_cast<float>(hh), 0.f, 1.f};
        vkCmdSetViewport(cb, 0, 1, &viewport);
        vkCmdSetScissor(cb, 0, 1, &ri.renderArea);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, draw_.pipeline);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, draw_.pipelineLayout, 0, 1, draw_.sets.data(), 0, nullptr);
        vkCmdPushConstants(cb, draw_.pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
        vkCmdDrawIndirect(cb, sparkBuffer_.handle, 0, 1, sizeof(VkDrawIndirectCommand));
        vkCmdEndRendering(cb);

        // The colour, in place. The render graph makes this write visible to the
        // bloom and the composite.
        barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        dispatch(combine_, combine_.sets[frame], width, height);
    }

}// namespace threepp::vulkan
