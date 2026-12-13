#include "threepp/renderers/vulkan/UiPass.hpp"

#include "threepp/renderers/common/BC7Encode.hpp"
#include "threepp/renderers/vulkan/VulkanContext.hpp"
#include "threepp/renderers/vulkan/VulkanLog.hpp"
#include "threepp/textures/Texture.hpp"
#include "threepp/ui/FontFace.hpp"

#include "threepp/renderers/vulkan/shaders/ui.frag.spv.h"
#include "threepp/renderers/vulkan/shaders/ui.vert.spv.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <utility>
#include <variant>

namespace threepp::vulkan {

UiPass::UiPass(VulkanContext& ctx, uint32_t framesInFlight, OverlayPass::SampledImageCreator uploadFn,
               RetireImageFn retireFn, RetireBufferFn retireBufferFn)
    : ctx_(ctx), uploadFn_(std::move(uploadFn)), retireFn_(std::move(retireFn)),
      retireBufferFn_(std::move(retireBufferFn)), slots_(framesInFlight + 1) {}

UiPass::~UiPass() {
    // The renderer is torn down with the device idle.
    VkDevice d = ctx_.device();
    for (auto& s : slots_) {
        if (s.pool) vkDestroyDescriptorPool(d, s.pool, nullptr);
        destroyBuffer(ctx_.allocator(), s.instances);
    }
    for (auto& [key, a] : atlases_) destroyImage2D(ctx_.allocator(), d, a.image);
    for (auto& [key, p] : pictures_) destroyImage2D(ctx_.allocator(), d, p.image);
    if (pipeline_) vkDestroyPipeline(d, pipeline_, nullptr);
    if (pipelineLayout_) vkDestroyPipelineLayout(d, pipelineLayout_, nullptr);
    if (setLayout_) vkDestroyDescriptorSetLayout(d, setLayout_, nullptr);
}

void UiPass::createPipeline() {

    VkDevice d = ctx_.device();

    std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
    for (uint32_t i = 0; i < bindings.size(); ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = static_cast<uint32_t>(bindings.size());
    dslci.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(d, &dslci, nullptr, &setLayout_), "vkCreateDescriptorSetLayout(ui)");

    VkPushConstantRange pc{VK_SHADER_STAGE_VERTEX_BIT, 0, 2 * sizeof(float)};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &setLayout_;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pc;
    check(vkCreatePipelineLayout(d, &plci, nullptr, &pipelineLayout_), "vkCreatePipelineLayout(ui)");

    for (auto& slot : slots_) {
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 * kMaxSets};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = kMaxSets;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &size;
        check(vkCreateDescriptorPool(d, &dpci, nullptr, &slot.pool), "vkCreateDescriptorPool(ui)");
    }

    VkShaderModule vert = createShaderModule(d, kUiVertSpv, sizeof(kUiVertSpv), "vkCreateShaderModule(ui.vert)");
    VkShaderModule frag = createShaderModule(d, kUiFragSpv, sizeof(kUiFragSpv), "vkCreateShaderModule(ui.frag)");
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert;
    stages[0].pName = "main";
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = frag;
    stages[1].pName = "main";

    VkVertexInputBindingDescription vib{0, sizeof(ui::Primitive), VK_VERTEX_INPUT_RATE_INSTANCE};
    std::array<VkVertexInputAttributeDescription, 6> attributes{};
    for (uint32_t i = 0; i < attributes.size(); ++i) {
        attributes[i] = {i, 0, i < 5 ? VK_FORMAT_R32G32B32A32_SFLOAT : VK_FORMAT_R32G32B32A32_UINT, i * 16};
    }
    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &vib;
    vi.vertexAttributeDescriptionCount = static_cast<uint32_t>(attributes.size());
    vi.pVertexAttributeDescriptions = attributes.data();

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;

    // The shader's output is premultiplied.
    VkPipelineColorBlendAttachmentState blend{};
    blend.blendEnable = VK_TRUE;
    blend.srcColorBlendFactor = blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    blend.dstColorBlendFactor = blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.colorBlendOp = blend.alphaBlendOp = VK_BLEND_OP_ADD;
    blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments = &blend;

    const VkDynamicState dynamic[2]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dynamic;

    const VkFormat format = ctx_.swapchainFormat();
    VkPipelineRenderingCreateInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &format;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &rendering;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = pipelineLayout_;
    const VkResult made = vkCreateGraphicsPipelines(d, ctx_.pipelineCache(), 1, &gpci, nullptr, &pipeline_);
    vkDestroyShaderModule(d, vert, nullptr);
    vkDestroyShaderModule(d, frag, nullptr);
    check(made, "vkCreateGraphicsPipelines(ui)");
}

void UiPass::beginFrame(uint32_t frame) {
    Slot& slot = slots_[frame];
    slot.used = 0;
    slot.setsUsed = 0;
    if (slot.pool) check(vkResetDescriptorPool(ctx_.device(), slot.pool, 0), "vkResetDescriptorPool(ui)");
}

const Image2D* UiPass::ensureAtlas(VkCommandBuffer cb, const std::shared_ptr<ui::GlyphAtlas>& atlas) {

    std::erase_if(atlases_, [&](auto& entry) {
        if (!entry.second.alive.expired()) return false;
        retireFn_(std::move(entry.second.image));
        return true;
    });

    Atlas& a = atlases_[atlas.get()];
    if (a.image.image != VK_NULL_HANDLE && a.version == atlas->version() && a.generation == atlas->generation()) return &a.image;
    if (a.image.image != VK_NULL_HANDLE) retireFn_(std::move(a.image));

    const bool empty = atlas->height() == 0;
    std::vector<std::vector<std::uint8_t>> levels;
    levels.push_back(empty ? std::vector<std::uint8_t>(1, 0) : atlas->pixels());
    a.image = uploadFn_(cb, empty ? 1u : static_cast<uint32_t>(atlas->width()), empty ? 1u : static_cast<uint32_t>(atlas->height()),
                        VK_FORMAT_R8_UNORM, levels, VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
                        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, "uiGlyphs");
    a.version = atlas->version();
    a.generation = atlas->generation();
    a.alive = atlas;
    return &a.image;
}

const Image2D* UiPass::ensurePicture(VkCommandBuffer cb, const std::shared_ptr<Texture>& texture) {

    if (!texture || texture->images().empty()) return nullptr;
    auto& image = texture->image();
    const uint32_t w = image.width(), h = image.height();
    if (w == 0 || h == 0) return nullptr;

    if (const auto it = pictures_.find(texture.get()); it != pictures_.end()) {
        Picture& p = it->second;
        if (p.alive.lock() == texture && p.version == texture->version() && p.width == w && p.height == h) return &p.image;
        retireFn_(std::move(p.image));
        pictures_.erase(it);
    }

    const size_t texels = static_cast<size_t>(w) * h;
    std::vector<std::uint8_t> rgba;
    try {
        const auto& src = image.data<unsigned char>();
        if (src.size() == texels * 4) {
            rgba.assign(src.begin(), src.end());
        } else if (src.size() == texels * 3) {
            rgba.resize(texels * 4, 255);
            for (size_t i = 0; i < texels; ++i) std::copy_n(src.data() + i * 3, 3, rgba.data() + i * 4);
        } else {
            return nullptr;
        }
    } catch (const std::bad_variant_access&) {
        return nullptr;
    }

    const bool srgb = texture->colorSpace == ColorSpace::sRGB;
    std::vector<std::vector<std::uint8_t>> levels;
    if (texture->generateMipmaps) {
        levels = bcn::buildMipChainRGBA8Area(rgba.data(), static_cast<int>(w), static_cast<int>(h), srgb);
    }
    levels.insert(levels.begin(), std::move(rgba));

    const VkFilter filter = texture->magFilter == Filter::Nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    Picture p;
    p.image = uploadFn_(cb, w, h, srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, levels, filter, VK_FILTER_LINEAR,
                        VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                        "uiPicture");
    p.version = texture->version();
    p.width = w;
    p.height = h;
    p.alive = texture;
    return &pictures_.emplace(texture.get(), std::move(p)).first->second.image;
}

void UiPass::record(VkCommandBuffer cb, uint32_t frame, uint32_t imageIndex, VkImageLayout layout, const ui::DrawList& list) {

    if (list.primitives.empty() || !list.atlas) return;
    if (pipeline_ == VK_NULL_HANDLE) createPipeline();
    VkDevice d = ctx_.device();
    Slot& slot = slots_[frame];

    // ---- Uploads, outside the rendering scope ----

    std::erase_if(pictures_, [&](auto& entry) {
        if (!entry.second.alive.expired()) return false;
        retireFn_(std::move(entry.second.image));
        return true;
    });
    for (const auto& c : list.commands) ensurePicture(cb, c.image);
    const Image2D* glyphs = ensureAtlas(cb, list.atlas);

    const VkDeviceSize bytes = list.primitives.size() * sizeof(ui::Primitive);
    if (slot.used + bytes > slot.instances.size) {
        // Draws recorded earlier in this frame read the old one.
        if (slot.instances.handle != VK_NULL_HANDLE) retireBufferFn_(std::move(slot.instances));
        slot.instances = createBuffer(ctx_.allocator(), d, std::max<VkDeviceSize>(64 * 1024, 2 * bytes), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                      VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        slot.used = 0;
    }
    const VkDeviceSize offset = slot.used;
    check(vmaCopyMemoryToAllocation(ctx_.allocator(), list.primitives.data(), slot.instances.alloc, offset, bytes), "vmaCopyMemoryToAllocation(ui)");
    slot.used += bytes;

    // ---- Draw ----

    const VkImage image = ctx_.swapchainImages()[imageIndex];
    const auto barrier = [&](bool before) {
        VkImageMemoryBarrier2 b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b.srcStageMask = before ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        b.srcAccessMask = before ? VK_ACCESS_2_MEMORY_WRITE_BIT : VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        b.dstStageMask = before ? VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = before ? VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                                 : VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.oldLayout = before ? layout : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        b.newLayout = before ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : layout;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cb, &dep);
    };
    barrier(true);

    const VkExtent2D extent = ctx_.swapchainExtent();
    VkRenderingAttachmentInfo color{};
    color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    color.imageView = ctx_.swapchainImageViews()[imageIndex];
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea.extent = extent;
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &color;
    vkCmdBeginRendering(cb, &ri);

    const VkViewport viewport{0.f, 0.f, static_cast<float>(extent.width), static_cast<float>(extent.height), 0.f, 1.f};
    const VkRect2D scissor{{0, 0}, extent};
    vkCmdSetViewport(cb, 0, 1, &viewport);
    vkCmdSetScissor(cb, 0, 1, &scissor);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
    const float size[2]{list.width, list.height};
    vkCmdPushConstants(cb, pipelineLayout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(size), size);
    vkCmdBindVertexBuffers(cb, 0, 1, &slot.instances.handle, &offset);

    for (const auto& c : list.commands) {

        if (slot.setsUsed >= kMaxSets) {
            THREEPP_LOG_ONCE(kLogOverlay, Warn) << "ui: more than " << kMaxSets << " runs of different pictures in a frame; the rest is not drawn";
            break;
        }
        ++slot.setsUsed;
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = slot.pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &setLayout_;
        VkDescriptorSet set = VK_NULL_HANDLE;
        check(vkAllocateDescriptorSets(d, &ai, &set), "vkAllocateDescriptorSets(ui)");

        const Image2D* picture = glyphs;// bound where no primitive samples it
        if (c.image) {
            if (const auto it = pictures_.find(c.image.get()); it != pictures_.end()) picture = &it->second.image;
        }
        const VkDescriptorImageInfo infos[2]{
                {glyphs->sampler, glyphs->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {picture->sampler, picture->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
        VkWriteDescriptorSet writes[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[i].pImageInfo = &infos[i];
        }
        vkUpdateDescriptorSets(d, 2, writes, 0, nullptr);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_, 0, 1, &set, 0, nullptr);
        vkCmdDraw(cb, 4, c.count, 0, c.first);
    }

    vkCmdEndRendering(cb);
    barrier(false);
}

}// namespace threepp::vulkan
