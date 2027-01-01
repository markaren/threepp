#include "HairSolver.hpp"

#include "threepp/renderers/vulkan/shaders/hair.comp.spv.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

using namespace threepp;
using namespace threepp::vulkan;

namespace {

    // Mirrors HrGlobals in shaders/hair.comp (scalar layout).
    struct Globals {
        std::uint64_t rest, skin, threads, own, now, was, ball, outPosition, outNormal;
        hair::Frame   frame;
    };
    static_assert(offsetof(Globals, frame) == 72 && offsetof(hair::Frame, dt) == 112 && offsetof(hair::Frame, steps) == 164);

    // Mirrors HrPc there.
    struct Push {
        std::uint64_t globals;
        std::uint32_t strands;
    };

    constexpr VkBufferUsageFlags kUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    // A driver may load a point before the shader has found that it is past the last one
    constexpr std::size_t kMargin = 1024;

    std::size_t aligned(std::size_t n) { return (n + 15u) & ~std::size_t(15u); }

    void barrier(VkCommandBuffer cb, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess) {
        VkMemoryBarrier2 mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask  = srcStage;
        mb.srcAccessMask = srcAccess;
        mb.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo dep{};
        dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers    = &mb;
        vkCmdPipelineBarrier2(cb, &dep);
    }

}// namespace

HairSolver::HairSolver(VkDevice device, VmaAllocator allocator, VkPipelineCache cache): device_(device), allocator_(allocator) {

    VkPushConstantRange range{};
    range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    range.size       = sizeof(Push);
    VkPipelineLayoutCreateInfo plci{};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges    = &range;
    check(vkCreatePipelineLayout(device_, &plci, nullptr, &layout_), "vkCreatePipelineLayout(hair)");
    pass_ = createComputePipeline(device_, cache, layout_, kHairCompSpv, sizeof(kHairCompSpv), "hair", nullptr);
}

HairSolver::~HairSolver() {
    if (pass_) vkDestroyPipeline(device_, pass_, nullptr);
    if (layout_) vkDestroyPipelineLayout(device_, layout_, nullptr);
}

void HairSolver::create(const Hair& hair, HairState& st) {

    st.model     = hair.impl();
    const auto& m = *st.model->model;

    std::vector<std::uint8_t> bytes;
    const auto                pack = [&](const auto& v) {
        const std::size_t at = bytes.size(), size = v.size() * sizeof(v[0]);
        bytes.resize(at + aligned(size));
        std::memcpy(bytes.data() + at, v.data(), size);
        return at;
    };
    const auto rest = pack(m.rest), skin = pack(m.skin), threads = pack(m.threads);
    bytes.resize(bytes.size() + kMargin);
    st.fixed = createBuffer(allocator_, device_, bytes.size(), kUsage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    st.restAt    = st.fixed.address + rest;
    st.skinAt    = st.fixed.address + skin;
    st.threadsAt = st.fixed.address + threads;
    st.first     = createBuffer(allocator_, device_, bytes.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO,
                                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
    uploadHostVisible(allocator_, st.first, bytes.data(), bytes.size());

    st.own = createBuffer(allocator_, device_, m.rest.size() * 9 * sizeof(float) + kMargin, kUsage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    st.model->restart = true;// what it kept elsewhere stays there
}

void HairSolver::destroy(HairState& st) {
    if (st.model) st.model->restart = true;
    for (auto* b : {&st.fixed, &st.own, &st.first}) destroyBuffer(allocator_, *b);
    for (auto& b : st.frame) destroyBuffer(allocator_, b);
}

void HairSolver::takeWork(const Hair& hair, HairState& st) {
    st.model->take(hair);
    st.due = true;
}

void HairSolver::record(VkCommandBuffer cb, const std::vector<HairState*>& hairs) {

    struct Job {
        std::uint64_t globals;
        std::uint32_t strands;
    };
    std::vector<Job> jobs;
    bool             copies = false;
    for (auto* st : hairs) {
        ++st->records;
        if (st->first.handle && st->firstAt != 0u && st->records - st->firstAt >= HairState::kSlots) destroyBuffer(allocator_, st->first);
        if (!st->due) continue;
        st->due  = false;
        st->slot = (st->slot + 1u) % HairState::kSlots;
        if (st->first.handle && st->firstAt == 0u) {
            VkBufferCopy region{};
            region.size = st->first.size;
            vkCmdCopyBuffer(cb, st->first.handle, st->fixed.handle, 1, &region);
            vkCmdFillBuffer(cb, st->own.handle, 0, VK_WHOLE_SIZE, 0u);
            st->firstAt = st->records;
            copies      = true;
        }

        const auto&       m     = *st->model;
        const std::size_t head  = aligned(sizeof(Globals)), size = head + m.rows.size() * sizeof(hair::F4) + sizeof(hair::F4);
        const std::size_t bones = static_cast<std::size_t>(m.model->bones) * 3 * sizeof(hair::F4);
        auto&             host  = st->frame[st->slot];
        if (host.size < size) {
            destroyBuffer(allocator_, host);
            host = createBuffer(allocator_, device_, size, kUsage, VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        }
        Globals g{};
        g.rest        = st->restAt;
        g.skin        = st->skinAt;
        g.threads     = st->threadsAt;
        g.own         = st->own.address;
        g.now         = host.address + head;
        g.was         = g.now + bones;
        g.ball        = g.was + bones;
        g.outPosition = st->outPosition;
        g.outNormal   = st->outNormal;
        g.frame       = m.frame;
        std::vector<std::uint8_t> bytes(size);
        std::memcpy(bytes.data(), &g, sizeof(g));
        std::memcpy(bytes.data() + head, m.rows.data(), m.rows.size() * sizeof(hair::F4));
        uploadHostVisible(allocator_, host, bytes.data(), bytes.size());
        jobs.push_back({host.address, static_cast<std::uint32_t>(m.live)});
    }
    if (jobs.empty()) return;

    // What the points keep is the last frame's, written on the same queue
    barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | (copies ? VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT : 0),
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | (copies ? VK_ACCESS_2_TRANSFER_WRITE_BIT : 0));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass_);
    for (const auto& job : jobs) {
        const Push pc{job.globals, job.strands};
        vkCmdPushConstants(cb, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, (job.strands + 63u) / 64u, 1, 1);// 65535 groups are four million strands
    }
}
