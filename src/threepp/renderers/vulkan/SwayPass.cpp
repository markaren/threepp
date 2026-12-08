#include "threepp/renderers/vulkan/SwayPass.hpp"

#include "threepp/renderers/vulkan/DescriptorShadow.hpp"
#include "threepp/renderers/vulkan/SpirvReflect.hpp"
#include "threepp/renderers/vulkan/VulkanContext.hpp"

#include "threepp/renderers/vulkan/shaders/instance_sway.comp.spv.h"

#include <algorithm>
#include <cstring>

namespace threepp::vulkan {

    namespace {
        constexpr uint32_t kBindings    = 4;
        constexpr uint32_t kRowsGrain   = 4096;
        constexpr uint32_t kInstanceWords = 16;
        static_assert(sizeof(VkAccelerationStructureInstanceKHR) == kInstanceWords * 4u,
                      "instance_sway.comp TlasInstance drift");

        void* mappedOf(VulkanContext& ctx, const Buffer& b) {
            VmaAllocationInfo info{};
            vmaGetAllocationInfo(ctx.allocator(), b.alloc, &info);
            return info.pMappedData;
        }

        Buffer hostBuffer(VulkanContext& ctx, VkDeviceSize bytes) {
            return createBuffer(ctx.allocator(), ctx.device(), bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                VMA_MEMORY_USAGE_AUTO,
                                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                        VMA_ALLOCATION_CREATE_MAPPED_BIT);
        }

        // Room for `needed` of what holds `capacity`: half as much again at least.
        uint32_t grown(uint32_t needed, uint32_t capacity) {
            return (std::max(needed, capacity + capacity / 2u) + kRowsGrain - 1u) / kRowsGrain * kRowsGrain;
        }
    }// namespace

    SwayPass::SwayPass(VulkanContext& ctx, uint32_t framesInFlight)
        : ctx_(ctx), framesInFlight_(framesInFlight) {
        globalBufs_.resize(framesInFlight_);
        globalPtrs_.resize(framesInFlight_, nullptr);
        rows_.resize(framesInFlight_);
        rowCapacity_.resize(framesInFlight_, 0u);
        for (uint32_t f = 0; f < framesInFlight_; ++f) {
            globalBufs_[f] = hostBuffer(ctx_, sizeof(sway::Globals));
            globalPtrs_[f] = static_cast<sway::Globals*>(mappedOf(ctx_, globalBufs_[f]));
        }
        dummy_ = hostBuffer(ctx_, sizeof(sway::Row));
        std::memset(mappedOf(ctx_, dummy_), 0, sizeof(sway::Row));
        flushHostWrites(ctx_.allocator(), dummy_.alloc);
        createPipeline();
    }

    SwayPass::~SwayPass() {
        VkDevice d = ctx_.device();
        if (pipe_)       vkDestroyPipeline(d, pipe_, nullptr);
        if (pipeLayout_) vkDestroyPipelineLayout(d, pipeLayout_, nullptr);
        if (dsLayout_)   vkDestroyDescriptorSetLayout(d, dsLayout_, nullptr);
        if (descPool_)   vkDestroyDescriptorPool(d, descPool_, nullptr);
        for (auto& b : globalBufs_) destroyBuffer(ctx_.allocator(), b);
        destroyBuffer(ctx_.allocator(), inputs_);
        for (auto& b : rows_) destroyBuffer(ctx_.allocator(), b);
        destroyBuffer(ctx_.allocator(), dummy_);
    }

    void SwayPass::createPipeline() {
        VkDevice d = ctx_.device();

        VkDescriptorSetLayoutBinding b[kBindings]{};
        for (uint32_t i = 0; i < kBindings; ++i) {
            b[i].binding         = i;
            b[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[i].descriptorCount = 1;
            b[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dlci{};
        dlci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dlci.bindingCount = kBindings;
        dlci.pBindings    = b;
        check(vkCreateDescriptorSetLayout(d, &dlci, nullptr, &dsLayout_), "vkCreateDescriptorSetLayout(instance_sway)");

        VkPushConstantRange pc{};
        pc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pc.size       = sizeof(Pc);
        VkPipelineLayoutCreateInfo plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 1;
        plci.pSetLayouts            = &dsLayout_;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges    = &pc;
        check(vkCreatePipelineLayout(d, &plci, nullptr, &pipeLayout_), "vkCreatePipelineLayout(instance_sway)");

        pipe_ = createComputePipeline(d, ctx_.pipelineCache(), pipeLayout_, kInstanceSwayCompSpv,
                                      sizeof(kInstanceSwayCompSpv), "instance_sway");

        VkDescriptorPoolSize size{};
        size.type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        size.descriptorCount = framesInFlight_ * kBindings;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = framesInFlight_;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes    = &size;
        check(vkCreateDescriptorPool(d, &dpci, nullptr, &descPool_), "vkCreateDescriptorPool(instance_sway)");

        std::vector<VkDescriptorSetLayout> layouts(framesInFlight_, dsLayout_);
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool     = descPool_;
        dsai.descriptorSetCount = static_cast<uint32_t>(layouts.size());
        dsai.pSetLayouts        = layouts.data();
        sets_.resize(framesInFlight_);
        check(vkAllocateDescriptorSets(d, &dsai, sets_.data()), "vkAllocateDescriptorSets(instance_sway)");
    }

    bool SwayPass::ensureInputs(uint32_t entries, Buffer& outgrown) {
        if (entries <= inputCapacity_) return false;
        inputCapacity_ = grown(entries, inputCapacity_);
        outgrown       = inputs_;
        inputs_        = createBuffer(ctx_.allocator(), ctx_.device(),
                                      VkDeviceSize(inputCapacity_) * sizeof(sway::Input),
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        return true;
    }

    bool SwayPass::ensureRows(uint32_t frame, uint32_t entries) {
        if (entries <= rowCapacity_[frame]) return false;
        // This slot's fence has signaled: its last frame no longer reads them.
        rowCapacity_[frame] = grown(entries, rowCapacity_[frame]);
        destroyBuffer(ctx_.allocator(), rows_[frame]);
        rows_[frame] = createBuffer(ctx_.allocator(), ctx_.device(),
                                    VkDeviceSize(rowCapacity_[frame]) * sizeof(sway::Row),
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                    VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        return true;
    }

    void SwayPass::flushGlobals(uint32_t frame) {
        flushHostWrites(ctx_.allocator(), globalBufs_[frame].alloc);
    }

    void SwayPass::prepare(uint32_t frame, VkBuffer instances) {
        // Unconditionally, as TlasGen does: a reallocated buffer can come back
        // with the handle value it had.
        const VkDescriptorBufferInfo bi[kBindings]{{globalBufs_[frame].handle, 0, VK_WHOLE_SIZE},
                                                   {inputs_.handle, 0, VK_WHOLE_SIZE},
                                                   {rows_[frame].handle, 0, VK_WHOLE_SIZE},
                                                   {instances != VK_NULL_HANDLE ? instances : dummy_.handle, 0,
                                                    VK_WHOLE_SIZE}};
        VkWriteDescriptorSet w[kBindings]{};
        for (uint32_t i = 0; i < kBindings; ++i) {
            w[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet          = sets_[frame];
            w[i].dstBinding      = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo     = &bi[i];
        }
        vulkan::updateDescriptorSets(ctx_.device(), kBindings, w, 0, nullptr);
    }

    void SwayPass::record(VkCommandBuffer cb, uint32_t frame, uint32_t entries, uint32_t instances,
                          uint32_t rowCount) {
        if ((entries == 0u && instances == 0u) || pipe_ == VK_NULL_HANDLE) return;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout_, 0, 1, &sets_[frame], 0, nullptr);
        if (entries > 0u) {
            const Pc pc{0u, entries, rowCount};
            vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, (entries + 63u) / 64u, 1, 1);
        }
        if (instances > 0u) {
            if (entries > 0u) {// the patch reads the rows just written
                VkMemoryBarrier2 mb{};
                mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                mb.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                mb.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                VkDependencyInfo dep{};
                dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers    = &mb;
                vkCmdPipelineBarrier2(cb, &dep);
            }
            const Pc pc{1u, instances, rowCount};
            vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, (instances + 63u) / 64u, 1, 1);
        }
    }

    void SwayPass::declare(rg::RenderGraph& g, rg::PassBuilder& pass, uint32_t frame) const {
        static const auto refl =
                reflectSpirvBindings(kInstanceSwayCompSpv, sizeof(kInstanceSwayCompSpv) / sizeof(uint32_t));
        declareDescriptorSet(g, pass, sets_[frame], 0, refl, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    }

}// namespace threepp::vulkan
