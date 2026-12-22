#include "SoftMeshSolver.hpp"

#include "VulkanContext.hpp"

#include "threepp/renderers/vulkan/shaders/soft_mesh.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/soft_mesh_fit.comp.spv.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <utility>

using namespace threepp;
using namespace threepp::vulkan;

namespace {

    // Mirrors SoftGlobals in shaders/soft_mesh_common.glsl (scalar layout).
    struct Globals {
        std::uint64_t fixed[15];// rest, nodeStart, nodeTets, tets, dmInv, tetVolume, tetFirm, cells, skin, skinNormal, parts,
                                // balls, ballOf, ballStart, nodeBalls
        std::uint64_t own[10];  // x, prev, carry, corr, rot, body, deform, moved, touch, reach
        std::uint64_t info, steps, frames, colliders, muscles, placements;
        std::uint64_t outPos, outNrm;
        std::uint32_t nodes, tets, parts, vertices, balls;
    };
    static_assert(offsetof(Globals, info) == 200 && offsetof(Globals, nodes) == 264 && offsetof(Globals, balls) == 280);

    // Mirrors SoftPc there.
    struct Push {
        std::uint64_t globals;
        std::uint32_t mode, step, substep, flag;
    };
    static_assert(sizeof(Push) == 24);

    enum Mode : std::uint32_t { kPlaceNodes, kPlaceTets, kPredict, kTets, kApply, kCollide, kCommit, kDeform, kSkin, kFit, kBalls, kTouch };

    struct GpuPlacement {
        float         rows[12];
        softmesh::F4  rotation;
        float         part, moved[3];// and how far it came in the substep before
    };
    static_assert(sizeof(GpuPlacement) == 80);

    constexpr VkBufferUsageFlags kUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    constexpr VkAccessFlags2     kRW    = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

    std::size_t aligned(std::size_t n) { return (n + 15u) & ~std::size_t(15u); }

    void barrier(VkCommandBuffer cb, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                 VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
        VkMemoryBarrier2 mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask  = srcStage;
        mb.srcAccessMask = srcAccess;
        mb.dstStageMask  = dstStage;
        mb.dstAccessMask = dstAccess;
        VkDependencyInfo dep{};
        dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers    = &mb;
        vkCmdPipelineBarrier2(cb, &dep);
    }

    // One dispatch of one body.
    struct Op {
        Mode          mode;
        std::uint32_t step, substep, flag, count;
    };

}// namespace

SoftMeshSolver::SoftMeshSolver(VulkanContext& ctx): ctx_(ctx) {

    VkPushConstantRange range{};
    range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    range.size       = sizeof(Push);
    VkPipelineLayoutCreateInfo plci{};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges    = &range;
    check(vkCreatePipelineLayout(ctx.device(), &plci, nullptr, &layout_), "vkCreatePipelineLayout(softMesh)");
    queueComputePipeline(ctx, pass_, layout_, kSoftMeshCompSpv, sizeof(kSoftMeshCompSpv), "softMesh");
    queueComputePipeline(ctx, fit_, layout_, kSoftMeshFitCompSpv, sizeof(kSoftMeshFitCompSpv), "softMeshFit");
}

SoftMeshSolver::~SoftMeshSolver() {
    const VkDevice d = ctx_.device();
    if (pass_) vkDestroyPipeline(d, pass_, nullptr);
    if (fit_) vkDestroyPipeline(d, fit_, nullptr);
    if (layout_) vkDestroyPipelineLayout(d, layout_, nullptr);
}

void SoftMeshSolver::create(SoftMesh& mesh, SoftMeshState& st, std::vector<std::uint8_t>& bytes) {

    const auto& m = mesh.impl();
    st.mesh       = &mesh;
    st.nodes      = static_cast<std::uint32_t>(m.rest.size());
    st.tets       = static_cast<std::uint32_t>(m.tets.size());
    st.parts      = static_cast<std::uint32_t>(m.parts.size());
    st.vertices   = static_cast<std::uint32_t>(m.skin.size());
    st.balls      = static_cast<std::uint32_t>(m.balls.size());

    std::array<std::size_t, 15> at{};
    std::size_t                 k = 0;
    const auto                  pack = [&](const auto& v) {
        const std::size_t size = v.size() * sizeof(v[0]);
        at[k++]                = bytes.size();
        bytes.resize(aligned(bytes.size() + size));
        if (size > 0) std::memcpy(bytes.data() + at[k - 1], v.data(), size);
    };
    bytes.clear();
    pack(m.rest); pack(m.nodeStart); pack(m.nodeTets); pack(m.tets); pack(m.dmInv);
    pack(m.tetVolume); pack(m.tetFirm); pack(m.cells); pack(m.skin); pack(m.skinNormal); pack(m.parts);
    pack(m.balls); pack(m.ballOf); pack(m.ballStart); pack(m.nodeBalls);
    st.fixed = createBuffer(ctx_.allocator(), ctx_.device(), bytes.size(), kUsage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    for (std::size_t i = 0; i < at.size(); ++i) st.fixedAt[i] = st.fixed.address + at[i];

    const std::size_t n = st.nodes, t = st.tets;
    const std::size_t p = st.parts, b = st.balls;
    const std::size_t vec4s[10] = {n, n, n, t * 4, t * 2, p * 3, n * 3, n, b * 3, p * 2};
    std::size_t       size = 0;
    for (const auto v : vec4s) size += v * 16;
    st.own = createBuffer(ctx_.allocator(), ctx_.device(), size, kUsage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    std::uint64_t address = st.own.address;
    for (std::size_t i = 0; i < 10; ++i) {
        st.ownAt[i] = address;
        address += vec4s[i] * 16;
    }
    for (auto& out : st.seen) {
        out = createBuffer(ctx_.allocator(), ctx_.device(), n * 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO,
                         VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
    }
}

void SoftMeshSolver::destroy(SoftMeshState& st) {
    destroyBuffer(ctx_.allocator(), st.fixed);
    destroyBuffer(ctx_.allocator(), st.own);
    for (auto& b : st.frame) destroyBuffer(ctx_.allocator(), b);
    for (auto& b : st.seen) destroyBuffer(ctx_.allocator(), b);
}

void SoftMeshSolver::takeSteps(SoftMesh& mesh, SoftMeshState& st) {
    st.mesh = &mesh;
    for (auto& s : mesh.impl().takeSteps()) st.steps.push_back(std::move(s));
}

void SoftMeshSolver::record(VkCommandBuffer cb, const std::vector<SoftMeshState*>& bodies) {

    struct Work {
        SoftMeshState*  st;
        std::uint64_t   globals;
        std::vector<Op> ops;
    };
    std::vector<Work> work;
    std::size_t       longest = 0;

    for (auto* st : bodies) {
        if (!st->started) {// at rest where the geometry is, before anything the application asked for
            softmesh::Step first;
            first.placements.emplace_back();
            st->steps.insert(st->steps.begin(), std::move(first));
            st->started = true;
        }
        auto& m = st->mesh->impl();

        // The newest positions no frame in flight can still be writing.
        ++st->records;
        int newest = -1;
        for (std::uint32_t i = 0; i < SoftMeshState::kSlots; ++i) {
            if (st->seenAt[i] == 0u || st->records - st->seenAt[i] < SoftMeshState::kSlots) continue;
            if (newest < 0 || st->seenAt[i] > st->seenAt[newest]) newest = static_cast<int>(i);
        }
        if (newest >= 0) {
            const auto& out = st->seen[newest];
            void*       p   = nullptr;
            check(vmaMapMemory(ctx_.allocator(), out.alloc, &p), "vmaMapMemory(softMesh nodes)");
            invalidateHostReads(ctx_.allocator(), out.alloc);
            m.learnNodes(static_cast<const softmesh::F4*>(p));
            vmaUnmapMemory(ctx_.allocator(), out.alloc);
            const auto read = st->seenAt[newest];
            for (auto& at : st->seenAt) {
                if (at <= read) at = 0u;
            }
        }
        if (st->steps.empty()) continue;
        st->slot = (st->slot + 1u) % SoftMeshState::kSlots;

        // What the frame says, one array after the other behind the globals.
        std::vector<softmesh::StepData>     steps;
        std::vector<softmesh::FrameMove>    frames;
        std::vector<softmesh::ColliderData> colliders;
        std::vector<softmesh::MuscleData>   muscles;
        std::vector<GpuPlacement>           placements;
        Work                                w{st, 0, {}};
        for (auto& s : st->steps) {
            const auto index = static_cast<std::uint32_t>(steps.size());
            for (const auto& p : s.placements) {
                GpuPlacement g{};
                std::copy(p.rows.begin(), p.rows.end(), g.rows);
                g.rotation = softmesh::quaternionOf(p.rows);
                g.part     = static_cast<float>(p.part);
                for (int i = 0; i < 3; ++i) g.moved[i] = p.velocity[i] * p.span;
                const auto k = static_cast<std::uint32_t>(placements.size());
                placements.push_back(g);
                w.ops.push_back({kPlaceNodes, 0, 0, k, st->nodes});
                w.ops.push_back({kPlaceTets, 0, 0, k, st->tets});
            }
            if (s.data.substeps == 0u) continue;
            s.data.frameBase    = static_cast<std::uint32_t>(frames.size());
            s.data.colliderBase = static_cast<std::uint32_t>(colliders.size());
            s.data.muscleBase   = static_cast<std::uint32_t>(muscles.size());
            for (std::uint32_t k = 0; k < s.data.substeps; ++k) {
                w.ops.push_back({kFit, index, k, 0, st->parts * 64u});
                w.ops.push_back({kPredict, index, k, 0, st->nodes});
                for (std::uint32_t i = 0; i < s.data.iterations; ++i) {
                    w.ops.push_back({kTets, index, k, i == 0u ? 1u : 0u, st->tets});
                    w.ops.push_back({kApply, index, k, 0, st->nodes});
                }
                if (s.data.partContact != 0u) {
                    w.ops.push_back({kBalls, index, k, 0, st->parts * 64u});
                    w.ops.push_back({kTouch, index, k, 0, st->balls});
                }
                if (s.data.colliders > 0u || s.data.partContact != 0u) {
                    w.ops.push_back({kCollide, index, k, 0, st->nodes});
                    w.ops.push_back({kCommit, index, k, 0, st->nodes});
                }
            }
            steps.push_back(s.data);
            frames.insert(frames.end(), s.frames.begin(), s.frames.end());
            colliders.insert(colliders.end(), s.colliders.begin(), s.colliders.end());
            muscles.insert(muscles.end(), s.muscles.begin(), s.muscles.end());
        }
        st->steps.clear();
        w.ops.push_back({kDeform, 0, 0, 0, st->nodes});
        w.ops.push_back({kSkin, 0, 0, 0, st->vertices});

        std::vector<std::uint8_t> bytes(aligned(sizeof(Globals)));
        const auto pack = [&bytes](const auto& v) {
            const std::size_t at = bytes.size(), size = v.size() * sizeof(v[0]);
            bytes.resize(aligned(at + size));
            if (size > 0) std::memcpy(bytes.data() + at, v.data(), size);
            return at;
        };
        const std::size_t at[6] = {pack(m.info), pack(steps), pack(frames), pack(colliders), pack(muscles), pack(placements)};
        auto& host = st->frame[st->slot];
        if (host.size < bytes.size()) {// no frame in flight reads this slot
            destroyBuffer(ctx_.allocator(), host);
            host = createBuffer(ctx_.allocator(), ctx_.device(), bytes.size() * 2, kUsage, VMA_MEMORY_USAGE_AUTO,
                                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        }
        Globals g{};
        std::copy(st->fixedAt.begin(), st->fixedAt.end(), g.fixed);
        std::copy(st->ownAt.begin(), st->ownAt.end(), g.own);
        g.info       = host.address + at[0];
        g.steps      = host.address + at[1];
        g.frames     = host.address + at[2];
        g.colliders  = host.address + at[3];
        g.muscles    = host.address + at[4];
        g.placements = host.address + at[5];
        g.outPos     = st->outPos;
        g.outNrm     = st->outNrm;
        g.nodes      = st->nodes;
        g.tets       = st->tets;
        g.parts      = st->parts;
        g.vertices   = st->vertices;
        g.balls      = st->balls;
        std::memcpy(bytes.data(), &g, sizeof(g));
        uploadHostVisible(ctx_.allocator(), host, bytes.data(), bytes.size());
        w.globals = host.address;
        longest   = std::max(longest, w.ops.size());
        work.push_back(std::move(w));
    }
    if (work.empty()) return;

    // The state is the last frame's, written on the same queue.
    barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kRW);
    VkPipeline bound = VK_NULL_HANDLE;
    for (std::size_t i = 0; i < longest; ++i) {
        if (i > 0) {
            barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kRW);
        }
        for (const auto& w : work) {
            if (i >= w.ops.size()) continue;
            const Op&  op   = w.ops[i];
            const auto want = op.mode == kFit || op.mode == kBalls ? fit_ : pass_;
            if (want != bound) vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, bound = want);
            const Push pc{w.globals, op.mode, op.step, op.substep, op.flag};
            vkCmdPushConstants(cb, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, (op.count + 63u) / 64u, 1, 1);
        }
    }

    barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT);
    for (const auto& w : work) {
        VkBufferCopy region{};
        region.srcOffset = w.st->ownAt[0] - w.st->own.address;
        region.size      = VkDeviceSize(w.st->nodes) * 16u;
        vkCmdCopyBuffer(cb, w.st->own.handle, w.st->seen[w.st->slot].handle, 1, &region);
        w.st->seenAt[w.st->slot] = w.st->records;
    }
    barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
            VK_ACCESS_2_HOST_READ_BIT);
}
