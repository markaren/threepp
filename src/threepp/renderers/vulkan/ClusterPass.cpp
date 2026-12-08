#include "threepp/renderers/vulkan/ClusterPass.hpp"

#include "threepp/renderers/vulkan/DescriptorShadow.hpp"
#include "threepp/renderers/vulkan/SpirvReflect.hpp"
#include "threepp/renderers/vulkan/VulkanContext.hpp"
#include "threepp/renderers/vulkan/VulkanLog.hpp"
#include "threepp/utils/Log.hpp"

#include "threepp/renderers/vulkan/shaders/cluster_args.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/cluster_cull.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/cluster_expand.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/cluster_finalize.comp.spv.h"

#include <algorithm>
#include <cstring>

namespace threepp::vulkan {

    namespace {
        constexpr uint32_t kInitialVisible = 1u << 18;
        constexpr uint32_t kInitialTriangles = 1u << 20;
        constexpr uint32_t kMaxVisible = 1u << 23;
        constexpr uint32_t kMaxTriangles = 1u << 25;// per bucket (16 B a triangle: 537 MB), grown to only where a frame asks
        constexpr uint32_t kMinRuns = 64;

        uint32_t nextPow2(uint64_t v) {
            uint64_t p = 1;
            while (p < v) p <<= 1;
            return static_cast<uint32_t>(std::min<uint64_t>(p, 0x80000000ull));
        }

        // A per-frame host-mapped pool, rewritten whole each frame it is used, so a plain destroy on growth is safe:
        // this slot's fence has signaled.
        void* growHostPool(VulkanContext& ctx, Buffer& b, VkDeviceSize bytes, VkDeviceSize minBytes) {
            if (b.size >= bytes && b.handle != VK_NULL_HANDLE) return nullptr;
            destroyBuffer(ctx.allocator(), b);
            b = createBuffer(ctx.allocator(), ctx.device(), std::max(bytes * 2, minBytes),
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
                             VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
            VmaAllocationInfo info{};
            vmaGetAllocationInfo(ctx.allocator(), b.alloc, &info);
            return info.pMappedData;
        }

        void memBarrier(VkCommandBuffer cb, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                        VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
            VkMemoryBarrier2 mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask = srcStage;
            mb.srcAccessMask = srcAccess;
            mb.dstStageMask = dstStage;
            mb.dstAccessMask = dstAccess;
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cb, &dep);
        }

        constexpr VkAccessFlags2 kShaderRW = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    }// namespace

    uint64_t ClusterPass::maxWork() { return 0xFFFFFFFEull; }
    uint64_t ClusterPass::maxRuns() { return 1ull << 22; }

    ClusterPass::ClusterPass(VulkanContext& ctx, uint32_t framesInFlight, RetireBufferFn retire)
        : ctx_(ctx), framesInFlight_(framesInFlight), retire_(std::move(retire)) {
        runBufs_.resize(framesInFlight_);
        runPtrs_.resize(framesInFlight_, nullptr);
        paramBufs_.resize(framesInFlight_);
        paramPtrs_.resize(framesInFlight_, nullptr);
        readback_.resize(framesInFlight_);
        pending_.resize(framesInFlight_);

        createStage(cull_, kClusterCullCompSpv, sizeof(kClusterCullCompSpv), 5, 12, "cluster_cull");
        createStage(args_, kClusterArgsCompSpv, sizeof(kClusterArgsCompSpv), 2, 0, "cluster_args");
        createStage(expand_, kClusterExpandCompSpv, sizeof(kClusterExpandCompSpv), 5, 0, "cluster_expand");
        createStage(finalize_, kClusterFinalizeCompSpv, sizeof(kClusterFinalizeCompSpv), 2, 0, "cluster_finalize");

        VkDescriptorPoolSize size{};
        size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        size.descriptorCount = framesInFlight_ * (5 + 2 + 5 + 2);
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = framesInFlight_ * 4;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &size;
        check(vkCreateDescriptorPool(ctx_.device(), &dpci, nullptr, &pool_), "vkCreateDescriptorPool(cluster)");
        for (Stage* s : {&cull_, &args_, &expand_, &finalize_}) {
            std::vector<VkDescriptorSetLayout> layouts(framesInFlight_, s->dsLayout);
            VkDescriptorSetAllocateInfo dsai{};
            dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool = pool_;
            dsai.descriptorSetCount = framesInFlight_;
            dsai.pSetLayouts = layouts.data();
            s->sets.resize(framesInFlight_);
            check(vkAllocateDescriptorSets(ctx_.device(), &dsai, s->sets.data()), "vkAllocateDescriptorSets(cluster)");
        }

        for (uint32_t f = 0; f < framesInFlight_; ++f) {
            if (void* p = growHostPool(ctx_, paramBufs_[f], sizeof(Params), sizeof(Params))) paramPtrs_[f] = static_cast<Params*>(p);
            readback_[f] = createBuffer(ctx_.allocator(), ctx_.device(), sizeof(Counters), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                        VMA_MEMORY_USAGE_AUTO,
                                        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
        }
        wantVisibleCap_ = kInitialVisible;
        wantTriCap_ = kInitialTriangles;
        allocateScratch();
    }

    ClusterPass::~ClusterPass() {
        VkDevice d = ctx_.device();
        for (Stage* s : {&cull_, &args_, &expand_, &finalize_}) {
            if (s->pipe) vkDestroyPipeline(d, s->pipe, nullptr);
            if (s->layout) vkDestroyPipelineLayout(d, s->layout, nullptr);
            if (s->dsLayout) vkDestroyDescriptorSetLayout(d, s->dsLayout, nullptr);
        }
        if (pool_) vkDestroyDescriptorPool(d, pool_, nullptr);
        for (auto& b : runBufs_) destroyBuffer(ctx_.allocator(), b);
        for (auto& b : paramBufs_) destroyBuffer(ctx_.allocator(), b);
        for (auto& b : readback_) destroyBuffer(ctx_.allocator(), b);
        destroyBuffer(ctx_.allocator(), counters_);
        destroyBuffer(ctx_.allocator(), visible_);
        destroyBuffer(ctx_.allocator(), tris_);
    }

    void ClusterPass::createStage(Stage& s, const uint32_t* spv, size_t spvBytes, uint32_t bindings, uint32_t pushBytes,
                                  const char* name) {
        VkDevice d = ctx_.device();
        std::vector<VkDescriptorSetLayoutBinding> b(bindings);
        for (uint32_t i = 0; i < bindings; ++i) {
            b[i] = {};
            b[i].binding = i;
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dlci{};
        dlci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dlci.bindingCount = bindings;
        dlci.pBindings = b.data();
        check(vkCreateDescriptorSetLayout(d, &dlci, nullptr, &s.dsLayout), "vkCreateDescriptorSetLayout(cluster)");

        VkPushConstantRange pc{};
        pc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pc.size = pushBytes;
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &s.dsLayout;
        plci.pushConstantRangeCount = pushBytes ? 1u : 0u;
        plci.pPushConstantRanges = pushBytes ? &pc : nullptr;
        check(vkCreatePipelineLayout(d, &plci, nullptr, &s.layout), "vkCreatePipelineLayout(cluster)");
        s.pipe = createComputePipeline(d, ctx_.pipelineCache(), s.layout, spv, spvBytes, name);
    }

    void ClusterPass::allocateScratch() {
        VmaAllocator a = ctx_.allocator();
        VkDevice dev = ctx_.device();
        if (counters_.handle == VK_NULL_HANDLE) {
            counters_ = createBuffer(a, dev, sizeof(Counters),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                             VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                     VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        }
        if (visible_.handle == VK_NULL_HANDLE || wantVisibleCap_ != visibleCap_) {
            if (visible_.handle != VK_NULL_HANDLE) retire_(std::move(visible_));
            visibleCap_ = wantVisibleCap_;
            visible_ = createBuffer(a, dev, VkDeviceSize(visibleCap_) * 16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                    VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        }
        const uint32_t slots = std::max(1u, triSlots_);
        const VkDeviceSize triBytes = VkDeviceSize(slots) * triCap_ * 16u;
        if (tris_.handle == VK_NULL_HANDLE || wantTriCap_ != triCap_ || tris_.size < VkDeviceSize(slots) * wantTriCap_ * 16u) {
            if (tris_.handle != VK_NULL_HANDLE) retire_(std::move(tris_));
            triCap_ = wantTriCap_;
            tris_ = createBuffer(a, dev, VkDeviceSize(slots) * triCap_ * 16u,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                 VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
            (void)triBytes;
        }
    }

    uint64_t ClusterPass::scratchBytes() const { return counters_.size + visible_.size + tris_.size; }

    ClusterPass::Usage ClusterPass::collectUsage(uint32_t frame) {
        Usage u = pending_[frame];
        pending_[frame].valid = false;
        if (!u.valid) return {};
        invalidateHostReads(ctx_.allocator(), readback_[frame].alloc, 0, sizeof(Counters));
        VmaAllocationInfo info{};
        vmaGetAllocationInfo(ctx_.allocator(), readback_[frame].alloc, &info);
        Counters c{};
        std::memcpy(&c, info.pMappedData, sizeof(Counters));
        u.visibleClusters = c.visible;
        u.triangles = uint64_t(std::min(c.triCount[0], triCap_)) + std::min(c.triCount[1], triCap_) + std::min(c.triCount[2], triCap_);
        u.overflowClusters = c.overflowClusters;
        u.overflowTriangles = c.overflowTriangles;
        // growth: what the frame asked for beyond the lists, or came within a quarter of
        if (c.overflowClusters > 0 || c.visible > visibleCap_ - visibleCap_ / 4u) {
            const uint64_t need = uint64_t(c.visible) + c.visible / 2u;
            wantVisibleCap_ = std::clamp(nextPow2(std::max<uint64_t>(need, uint64_t(visibleCap_) * 2u)), kInitialVisible, kMaxVisible);
        }
        uint32_t peak = 0;
        for (int b = 0; b < 3; ++b) peak = std::max(peak, c.triCount[b]);
        u.demandTriangles = peak;
        if (c.overflowTriangles > 0 || peak > triCap_ - triCap_ / 4u) {
            const uint64_t need = uint64_t(peak) + peak / 2u;
            wantTriCap_ = std::clamp(nextPow2(std::max<uint64_t>(need, uint64_t(triCap_) * 2u)), kInitialTriangles, kMaxTriangles);
        }
        if (c.overflowClusters > 0 || c.overflowTriangles > 0) overflowSeen_ = true;
        last_ = u;
        return u;
    }

    bool ClusterPass::prepareFrame(uint32_t frame, std::vector<Run>& runs, VkBuffer drawInfo, Params params,
                                   uint64_t needTriangles, uint64_t needClusters) {
        active_ = false;
        bucketRuns_ = 0;
        if (runs.empty() || drawInfo == VK_NULL_HANDLE) return false;

        // The buckets that have runs take consecutive slots of the triangle buffer.
        int slotOf[3] = {-1, -1, -1};
        uint32_t slots = 0;
        for (const Run& r : runs) {
            if (slotOf[r.bucket] < 0) slotOf[r.bucket] = static_cast<int>(slots++);
        }
        uint64_t work = 0;
        for (Run& r : runs) {
            bucketRuns_ |= 1u << r.bucket;
            r.workBase = static_cast<uint32_t>(work);
            work += uint64_t(r.count) * r.clusterCount;
        }
        if (work == 0) return false;
        if (!fits(work, runs.size())) {
            // buildIndirectDrawData keeps such a frame off the cluster path before its records lose their commands
            THREEPP_LOGF(vulkan::kLogGeometry, Error,
                         "virtualized geometry: %llu instance-cluster pairs in %zu runs are past what the cull addresses (%llu, %llu)",
                         static_cast<unsigned long long>(work), runs.size(), static_cast<unsigned long long>(maxWork()),
                         static_cast<unsigned long long>(maxRuns()));
            return false;
        }
        for (int b = 0; b < 3; ++b) bucketSlot_[b] = slotOf[b];
        // the Run's bucket names the slot the shaders write to
        for (Run& r : runs) r.bucket = static_cast<uint32_t>(slotOf[r.bucket]);
        if (slots > triSlots_) {
            triSlots_ = slots;
            if (tris_.handle != VK_NULL_HANDLE) retire_(std::move(tris_));
        }
        // the lists grow to what the frame can need now, not after it has overflowed
        if (needTriangles > triCap_) wantTriCap_ = std::max(wantTriCap_, std::clamp(nextPow2(needTriangles), kInitialTriangles, kMaxTriangles));
        if (needClusters > visibleCap_) wantVisibleCap_ = std::max(wantVisibleCap_, std::clamp(nextPow2(needClusters), kInitialVisible, kMaxVisible));
        allocateScratch();

        runCount_ = static_cast<uint32_t>(runs.size());
        totalWork_ = work;
        const uint64_t groups = (work + 63u) / 64u;
        groupsX_ = static_cast<uint32_t>(std::min<uint64_t>(groups, 32768u));
        groupsY_ = static_cast<uint32_t>((groups + groupsX_ - 1u) / groupsX_);

        if (void* p = growHostPool(ctx_, runBufs_[frame], VkDeviceSize(runs.size()) * sizeof(Run), kMinRuns * sizeof(Run)))
            runPtrs_[frame] = static_cast<Run*>(p);
        std::memcpy(runPtrs_[frame], runs.data(), runs.size() * sizeof(Run));
        flushHostWrites(ctx_.allocator(), runBufs_[frame].alloc, 0, VkDeviceSize(runs.size()) * sizeof(Run));

        params.limits[0] = visibleCap_;
        params.limits[1] = triCap_;
        params.limits[3] = 0;// limits[2] is the caller's: the floor of the tolerance, float bits
        std::memcpy(paramPtrs_[frame], &params, sizeof(Params));
        flushHostWrites(ctx_.allocator(), paramBufs_[frame].alloc, 0, sizeof(Params));

        const VkDescriptorBufferInfo run{runBufs_[frame].handle, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo draws{drawInfo, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo ctr{counters_.handle, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo vis{visible_.handle, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo par{paramBufs_[frame].handle, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo tri{tris_.handle, 0, VK_WHOLE_SIZE};
        std::vector<VkWriteDescriptorSet> w;
        const auto put = [&](VkDescriptorSet set, uint32_t binding, const VkDescriptorBufferInfo* info) {
            VkWriteDescriptorSet x{};
            x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            x.dstSet = set;
            x.dstBinding = binding;
            x.descriptorCount = 1;
            x.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            x.pBufferInfo = info;
            w.push_back(x);
        };
        put(cull_.sets[frame], 0, &run);
        put(cull_.sets[frame], 1, &draws);
        put(cull_.sets[frame], 2, &ctr);
        put(cull_.sets[frame], 3, &vis);
        put(cull_.sets[frame], 4, &par);
        put(args_.sets[frame], 0, &ctr);
        put(args_.sets[frame], 1, &par);
        put(expand_.sets[frame], 0, &run);
        put(expand_.sets[frame], 1, &ctr);
        put(expand_.sets[frame], 2, &vis);
        put(expand_.sets[frame], 3, &tri);
        put(expand_.sets[frame], 4, &par);
        put(finalize_.sets[frame], 0, &ctr);
        put(finalize_.sets[frame], 1, &par);
        vulkan::updateDescriptorSets(ctx_.device(), static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
        active_ = true;
        return true;
    }

    void ClusterPass::record(VkCommandBuffer cb, uint32_t frame) {
        if (!active_) return;
        constexpr auto kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

        vkCmdFillBuffer(cb, counters_.handle, 0, 32, 0);
        memBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, kCompute, kShaderRW);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cull_.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cull_.layout, 0, 1, &cull_.sets[frame], 0, nullptr);
        const uint32_t pc[3] = {runCount_, static_cast<uint32_t>(totalWork_), groupsX_};
        vkCmdPushConstants(cb, cull_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        vkCmdDispatch(cb, groupsX_, groupsY_, 1);
        memBarrier(cb, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute, kShaderRW);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, args_.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, args_.layout, 0, 1, &args_.sets[frame], 0, nullptr);
        vkCmdDispatch(cb, 1, 1, 1);
        memBarrier(cb, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   kCompute | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, kShaderRW | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, expand_.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, expand_.layout, 0, 1, &expand_.sets[frame], 0, nullptr);
        vkCmdDispatchIndirect(cb, counters_.handle, kExpandArgsOffset);
        memBarrier(cb, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute, kShaderRW);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, finalize_.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, finalize_.layout, 0, 1, &finalize_.sets[frame], 0, nullptr);
        vkCmdDispatch(cb, 1, 1, 1);

        // what the frame did, for the next one to use this slot
        memBarrier(cb, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        const VkBufferCopy region{0, 0, sizeof(Counters)};
        vkCmdCopyBuffer(cb, counters_.handle, readback_[frame].handle, 1, &region);
        memBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                   VK_ACCESS_2_HOST_READ_BIT);
        Usage u;
        u.valid = true;
        u.runs = runCount_;
        u.work = totalWork_;
        pending_[frame] = u;
    }

    void ClusterPass::declare(rg::RenderGraph& g, rg::PassBuilder& pass, uint32_t frame) const {
        static const auto cullRefl = reflectSpirvBindings(kClusterCullCompSpv, sizeof(kClusterCullCompSpv) / sizeof(uint32_t));
        static const auto expandRefl = reflectSpirvBindings(kClusterExpandCompSpv, sizeof(kClusterExpandCompSpv) / sizeof(uint32_t));
        declareDescriptorSet(g, pass, cull_.sets[frame], 0, cullRefl, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        declareDescriptorSet(g, pass, expand_.sets[frame], 0, expandRefl, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        // the counters also feed the indirect dispatch, and the usage copy
        pass.use(g.importBuffer("cluster.counters", counters_.handle),
                 rg::Access{VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                                    VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                            kShaderRW | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                            VK_IMAGE_LAYOUT_UNDEFINED, true});
    }

    void ClusterPass::declareDraw(rg::RenderGraph& g, rg::PassBuilder& pass) const {
        pass.use(g.importBuffer("cluster.tris", tris_.handle),
                 rg::Access{VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT, VK_IMAGE_LAYOUT_UNDEFINED, false});
        pass.use(g.importBuffer("cluster.counters", counters_.handle),
                 rg::Access{VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, VK_IMAGE_LAYOUT_UNDEFINED, false});
    }

}// namespace threepp::vulkan
