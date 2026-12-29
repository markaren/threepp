#include "threepp/renderers/vulkan/ClusterPass.hpp"

#include "threepp/renderers/vulkan/DescriptorShadow.hpp"
#include "threepp/renderers/vulkan/SpirvReflect.hpp"
#include "threepp/renderers/vulkan/VulkanContext.hpp"
#include "threepp/renderers/vulkan/VulkanLog.hpp"
#include "threepp/utils/Log.hpp"

#include "threepp/renderers/vulkan/shaders/cluster_args.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/cluster_chunks.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/cluster_cull.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/cluster_expand.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/cluster_recheck.comp.spv.h"

#include <algorithm>
#include <cstring>

namespace threepp::vulkan {

    namespace {
        constexpr uint32_t kInitialVisible = 1u << 18;
        constexpr uint32_t kInitialTriangles = 1u << 20;
        constexpr uint32_t kMaxVisible = 1u << 23;
        constexpr uint32_t kMaxTriangles = 1u << 25;// per bucket, grown to only where a frame asks
        constexpr VkDeviceSize kTriangleBytes = 6;  // three 16-bit indices
        constexpr uint32_t kChunkClusters = 128;    // cluster_lists.glsl
        constexpr uint32_t kCommandBytes = sizeof(VkDrawIndexedIndirectCommand);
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
        // What reads the visible clusters' list: the vertex stage, and the G-buffer's fragment stage in a frame drawn by
        // triangle (VisibilityPass).
        constexpr VkPipelineStageFlags2 kListReads =
                VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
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

        createStage(cull_, kClusterCullCompSpv, sizeof(kClusterCullCompSpv), 6, true, 12, "cluster_cull");
        createStage(recheck_, kClusterRecheckCompSpv, sizeof(kClusterRecheckCompSpv), 6, true, 0, "cluster_recheck");
        createStage(args_, kClusterArgsCompSpv, sizeof(kClusterArgsCompSpv), 2, false, 4, "cluster_args");
        createStage(chunk_, kClusterChunksCompSpv, sizeof(kClusterChunksCompSpv), 5, false, 4, "cluster_chunks");
        createStage(expand_, kClusterExpandCompSpv, sizeof(kClusterExpandCompSpv), 6, false, 4, "cluster_expand");

        const VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, framesInFlight_ * (6 + 6 + 2 + 5 + 6)},
                                               {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, framesInFlight_ * 2}};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = framesInFlight_ * 5;
        dpci.poolSizeCount = 2;
        dpci.pPoolSizes = sizes;
        check(vkCreateDescriptorPool(ctx_.device(), &dpci, nullptr, &pool_), "vkCreateDescriptorPool(cluster)");
        for (Stage* s : {&cull_, &recheck_, &args_, &chunk_, &expand_}) {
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
    }

    ClusterPass::~ClusterPass() {
        VkDevice d = ctx_.device();
        for (Stage* s : {&cull_, &recheck_, &args_, &chunk_, &expand_}) {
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
        destroyBuffer(ctx_.allocator(), aside_);
        destroyBuffer(ctx_.allocator(), tris_);
        destroyBuffer(ctx_.allocator(), chunks_);
        destroyBuffer(ctx_.allocator(), commands_);
    }

    void ClusterPass::createStage(Stage& s, const uint32_t* spv, size_t spvBytes, uint32_t buffers, bool pyramid,
                                  uint32_t pushBytes, const char* name) {
        VkDevice d = ctx_.device();
        const uint32_t bindings = buffers + (pyramid ? 1u : 0u);
        std::vector<VkDescriptorSetLayoutBinding> b(bindings);
        for (uint32_t i = 0; i < bindings; ++i) {
            b[i] = {};
            b[i].binding = i;
            b[i].descriptorType = i < buffers ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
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
            for (Buffer* b : {&visible_, &chunks_, &commands_})
                if (b->handle != VK_NULL_HANDLE) retire_(std::move(*b));
            visibleCap_ = wantVisibleCap_;
            visible_ = createBuffer(a, dev, VkDeviceSize(visibleCap_) * 16u,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                    VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
            const VkDeviceSize chunks = visibleCap_ / kChunkClusters;
            chunks_ = createBuffer(a, dev, chunks * 16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
            commands_ = createBuffer(a, dev, chunks * 6u * kCommandBytes,// for each phase's three buckets
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                     VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        }
        // The clusters set aside: as many as the visible list holds, and a token one until a frame is drawn in two phases.
        // One that does not fit is drawn in the first phase (cluster_cull.comp).
        const uint32_t asideCap = twoPhase_ ? visibleCap_ : 64u;
        if (aside_.handle == VK_NULL_HANDLE || asideCap > asideCap_) {
            if (aside_.handle != VK_NULL_HANDLE) retire_(std::move(aside_));
            asideCap_ = asideCap;
            aside_ = createBuffer(a, dev, VkDeviceSize(asideCap_) * 16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                  VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        }
        if (tris_.handle == VK_NULL_HANDLE || wantTriCap_ != triCap_) {
            if (tris_.handle != VK_NULL_HANDLE) retire_(std::move(tris_));
            triCap_ = wantTriCap_;
            tris_ = createBuffer(a, dev, triangleCapacity() * kTriangleBytes,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                 VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        }
    }

    uint64_t ClusterPass::scratchBytes() const {
        return counters_.size + visible_.size + aside_.size + tris_.size + chunks_.size + commands_.size;
    }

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
        // set aside, less what the second phase drew (the second phase's counts are left by a frame that had one)
        const uint64_t setAside = std::min(c.setAside, asideCap_), back = c.visible - std::min(c.visible, c.visibleFirst);
        u.hiddenClusters = setAside - std::min(setAside, back);
        u.overflowClusters = c.overflowClusters;
        u.overflowTriangles = c.overflowTriangles;
        // growth: what the frame asked for beyond the lists, or came within a quarter of
        if (c.overflowClusters > 0 || c.visible > visibleCap_ - visibleCap_ / 4u) {
            const uint64_t need = uint64_t(c.visible) + c.visible / 2u;
            wantVisibleCap_ = std::clamp(nextPow2(std::max<uint64_t>(need, uint64_t(visibleCap_) * 2u)), kInitialVisible, kMaxVisible);
        }
        for (int b = 0; b < 3; ++b) {
            const uint32_t n = c.triCount[b], cap = triCap_[b];
            if (n == 0 || cap == 0) continue;
            u.triangles += std::min(n, cap);
            u.triangleLoad = std::max(u.triangleLoad, double(n) / double(cap));
            // Three eighths and not a quarter: a list this full holds the error up (ClusterErrorBoost: 0.65), which one that
            // can grow must not do for longer than a frame.
            if (n > cap - cap / 8u * 3u) {
                const uint64_t need = uint64_t(n) + n / 2u;
                wantTriCap_[b] = std::clamp(nextPow2(std::max<uint64_t>(need, uint64_t(cap) * 2u)), kInitialTriangles, kMaxTriangles);
            }
        }
        u.triangles -= std::min<uint64_t>(u.triangles, c.padding);
        if (c.overflowClusters > 0 || c.overflowTriangles > 0) overflowSeen_ = true;
        last_ = u;
        return u;
    }

    bool ClusterPass::prepareFrame(uint32_t frame, std::vector<Run>& runs, VkBuffer drawInfo, Params params,
                                   const Pyramid& pyramid, const std::array<uint64_t, 3>& needTriangles, uint64_t needClusters) {
        active_ = false;
        twoPhase_ = pyramid.twoPhase && pyramid.view != VK_NULL_HANDLE;
        bucketRuns_ = 0;
        if (runs.empty() || drawInfo == VK_NULL_HANDLE) return false;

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
        // the lists grow to what the frame can need now, not after it has overflowed
        for (uint32_t b = 0; b < 3; ++b) {
            if (bucketHasRuns(b) && (triCap_[b] == 0 || needTriangles[b] > triCap_[b]))
                wantTriCap_[b] = std::max(wantTriCap_[b], std::clamp(nextPow2(needTriangles[b]), kInitialTriangles, kMaxTriangles));
        }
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
        params.limits[3] = asideCap_;// limits[1] and [2] are the caller's
        for (uint32_t b = 0, first = 0; b < 3; first += triCap_[b++]) {
            params.triCap[b] = triCap_[b];
            params.triFirst[b] = first;
        }
        params.triCap[3] = params.triFirst[3] = 0;
        params.hiz[0] = pyramid.last;
        params.hiz[1] = pyramid.now;
        if (!twoPhase_) params.hiz[0].depth[3] = params.hiz[1].depth[3] = 0.f;
        const bool readLast = params.hiz[0].depth[3] != 0.f;
        std::memcpy(paramPtrs_[frame], &params, sizeof(Params));
        flushHostWrites(ctx_.allocator(), paramBufs_[frame].alloc, 0, sizeof(Params));

        const VkDescriptorBufferInfo run{runBufs_[frame].handle, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo draws{drawInfo, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo ctr{counters_.handle, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo vis{visible_.handle, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo par{paramBufs_[frame].handle, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo tri{tris_.handle, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo aside{aside_.handle, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo chunk{chunks_.handle, 0, VK_WHOLE_SIZE};
        const VkDescriptorBufferInfo cmd{commands_.handle, 0, VK_WHOLE_SIZE};
        // A pyramid that has not been built yet has no layout, so the stand-in is bound for it.
        const VkDescriptorImageInfo lastHiz{pyramid.sampler, readLast ? pyramid.view : pyramid.standIn, VK_IMAGE_LAYOUT_GENERAL};
        const VkDescriptorImageInfo thisHiz{pyramid.sampler, twoPhase_ ? pyramid.view : pyramid.standIn, VK_IMAGE_LAYOUT_GENERAL};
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
        const auto putImage = [&](VkDescriptorSet set, uint32_t binding, const VkDescriptorImageInfo* info) {
            put(set, binding, nullptr);
            w.back().descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.back().pImageInfo = info;
        };
        for (const Stage* s : {&cull_, &recheck_}) {
            put(s->sets[frame], 5, &aside);
            putImage(s->sets[frame], 6, s == &cull_ ? &lastHiz : &thisHiz);
        }
        put(recheck_.sets[frame], 0, &run);
        put(recheck_.sets[frame], 1, &draws);
        put(recheck_.sets[frame], 2, &ctr);
        put(recheck_.sets[frame], 3, &vis);
        put(recheck_.sets[frame], 4, &par);
        put(cull_.sets[frame], 0, &run);
        put(cull_.sets[frame], 1, &draws);
        put(cull_.sets[frame], 2, &ctr);
        put(cull_.sets[frame], 3, &vis);
        put(cull_.sets[frame], 4, &par);
        put(args_.sets[frame], 0, &ctr);
        put(args_.sets[frame], 1, &par);
        put(chunk_.sets[frame], 0, &ctr);
        put(chunk_.sets[frame], 1, &vis);
        put(chunk_.sets[frame], 2, &chunk);
        put(chunk_.sets[frame], 3, &cmd);
        put(chunk_.sets[frame], 4, &par);
        put(expand_.sets[frame], 0, &ctr);
        put(expand_.sets[frame], 1, &vis);
        put(expand_.sets[frame], 2, &chunk);
        put(expand_.sets[frame], 3, &draws);
        put(expand_.sets[frame], 4, &tri);
        put(expand_.sets[frame], 5, &par);
        vulkan::updateDescriptorSets(ctx_.device(), static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
        active_ = true;
        return true;
    }

    void ClusterPass::record(VkCommandBuffer cb, uint32_t frame) {
        if (!active_) return;
        constexpr auto kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

        vkCmdFillBuffer(cb, counters_.handle, 0, kExpandArgsOffset, 0);
        memBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, kCompute, kShaderRW);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cull_.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cull_.layout, 0, 1, &cull_.sets[frame], 0, nullptr);
        const uint32_t pc[3] = {runCount_, static_cast<uint32_t>(totalWork_), groupsX_};
        vkCmdPushConstants(cb, cull_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        vkCmdDispatch(cb, groupsX_, groupsY_, 1);
        recordDraws(cb, frame, 0);
        if (!twoPhase_) recordReadback(cb, frame);
    }

    void ClusterPass::recordSecond(VkCommandBuffer cb, uint32_t frame) {
        if (!twoPhase()) return;
        constexpr auto kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        constexpr auto kIndirect = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        // the first phase's lists, and its indirect reads of the counters, which this writes
        memBarrier(cb, kCompute | kIndirect, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute | kIndirect,
                   kShaderRW | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, recheck_.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, recheck_.layout, 0, 1, &recheck_.sets[frame], 0, nullptr);
        vkCmdDispatchIndirect(cb, counters_.handle, kRecheckArgsOffset);
        recordDraws(cb, frame, 1);
        recordReadback(cb, frame);
        memBarrier(cb, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   kListReads | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT | kIndirect,
                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    }

    // The visible list's new clusters (all of them in the first phase) become triangles and draw commands.
    void ClusterPass::recordDraws(VkCommandBuffer cb, uint32_t frame, uint32_t phase) {
        constexpr auto kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        const auto bind = [&](const Stage& s) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 0, 1, &s.sets[frame], 0, nullptr);
            vkCmdPushConstants(cb, s.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(phase), &phase);
        };
        memBarrier(cb, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute, kShaderRW);

        bind(args_);
        vkCmdDispatch(cb, 1, 1, 1);
        memBarrier(cb, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   kCompute | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, kShaderRW | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

        bind(chunk_);
        vkCmdDispatchIndirect(cb, counters_.handle, kChunkArgsOffset);
        memBarrier(cb, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute, kShaderRW);

        bind(expand_);
        vkCmdDispatchIndirect(cb, counters_.handle, kExpandArgsOffset);
    }

    void ClusterPass::draw(VkCommandBuffer cb, uint32_t bucket, bool second) const {
        const uint32_t list = (second ? 3u : 0u) + bucket, most = visibleCap_ / kChunkClusters;
        vkCmdBindIndexBuffer(cb, tris_.handle, 0, VK_INDEX_TYPE_UINT16);
        // 65535: the count every device allows, one short of what the largest visible list could fill
        vkCmdDrawIndexedIndirectCount(cb, commands_.handle, VkDeviceSize(list) * most * kCommandBytes, counters_.handle,
                                      kDrawCountOffset + list * 4u, std::min(most, 65535u), kCommandBytes);
    }

    // What the frame did, for the next one to use this slot.
    void ClusterPass::recordReadback(VkCommandBuffer cb, uint32_t frame) {
        constexpr auto kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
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
        static const auto chunkRefl = reflectSpirvBindings(kClusterChunksCompSpv, sizeof(kClusterChunksCompSpv) / sizeof(uint32_t));
        static const auto expandRefl = reflectSpirvBindings(kClusterExpandCompSpv, sizeof(kClusterExpandCompSpv) / sizeof(uint32_t));
        declareDescriptorSet(g, pass, cull_.sets[frame], 0, cullRefl, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        declareDescriptorSet(g, pass, chunk_.sets[frame], 0, chunkRefl, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        declareDescriptorSet(g, pass, expand_.sets[frame], 0, expandRefl, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        // the counters also feed the indirect dispatches, and the usage copy
        pass.use(g.importBuffer("cluster.counters", counters_.handle),
                 rg::Access{VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                                    VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                            kShaderRW | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                            VK_IMAGE_LAYOUT_UNDEFINED, true});
    }

    void ClusterPass::declareDraw(rg::RenderGraph& g, rg::PassBuilder& pass) const {
        constexpr auto kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        constexpr auto kIndirect = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        // the second phase's dispatches run inside the G-buffer pass, between its two draws
        const bool writes = twoPhase();
        const auto use = [&](const char* name, const Buffer& b, VkPipelineStageFlags2 stages, VkAccessFlags2 reads) {
            if (writes) stages |= kCompute, reads |= kShaderRW;
            pass.use(g.importBuffer(name, b.handle), rg::Access{stages, reads, VK_IMAGE_LAYOUT_UNDEFINED, writes});
        };
        use("cluster.tris", tris_, VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT, VK_ACCESS_2_INDEX_READ_BIT);
        use("cluster.visible", visible_, kListReads, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        use("cluster.commands", commands_, kIndirect, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        use("cluster.counters", counters_, writes ? kIndirect | VK_PIPELINE_STAGE_2_TRANSFER_BIT : kIndirect,
            writes ? VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT : VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        if (writes) {
            use("cluster.chunks", chunks_, 0, 0);
            use("cluster.aside", aside_, 0, 0);
        }
    }

}// namespace threepp::vulkan
