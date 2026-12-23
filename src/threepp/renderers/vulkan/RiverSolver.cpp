#include "RiverSolver.hpp"

#include "threepp/extras/DataUtils.hpp"
#include "threepp/objects/RiverCpu.hpp"
#include "threepp/renderers/vulkan/shaders/river.comp.spv.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

using namespace threepp;
using namespace threepp::vulkan;

namespace {

    // Mirrors RvGlobals in shaders/river.comp (scalar layout).
    struct Globals {
        std::uint64_t fixed[9];// bed, hide, rough, sinkLevel, start, flags, tiles, vertices, handed
        std::uint64_t own[6];  // water, speed, carried, flux, sheet, level
        std::uint64_t inflows, gates;
        std::uint64_t outPosition, outNormal, outWater, outVelocity, report;
        std::int32_t  nx, cells, tileCount, vertexCount;
        float         x0, z0, dx, dt, gravity, foamLife, foamRate;
    };
    static_assert(offsetof(Globals, inflows) == 120 && offsetof(Globals, nx) == 176 && offsetof(Globals, foamRate) == 216);

    // Mirrors RvPc there.
    struct Push {
        std::uint64_t globals;
        std::uint32_t water, sheet, flag;
    };

    enum Pass : std::uint32_t { kStart, kCarry, kPush, kMove, kFall, kLevel, kVertex, kReport };

    // Cells times passes in one frame: a settle asks for thousands of substeps, and a submission that runs for seconds
    // is taken for a hang. What is over goes into the next frames.
    constexpr double kMostWork = 1.2e9;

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

    void* map(VmaAllocator allocator, const Buffer& b, const char* what) {
        void* p = nullptr;
        check(vmaMapMemory(allocator, b.alloc, &p), what);
        return p;
    }

}// namespace

RiverSolver::RiverSolver(VkDevice device, VmaAllocator allocator, VkPipelineCache cache): device_(device), allocator_(allocator) {

    VkPushConstantRange range{};
    range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    range.size       = sizeof(Push);
    VkPipelineLayoutCreateInfo plci{};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges    = &range;
    check(vkCreatePipelineLayout(device_, &plci, nullptr, &layout_), "vkCreatePipelineLayout(river)");

    const VkSpecializationMapEntry entry{0, 0, sizeof(std::uint32_t)};
    for (std::uint32_t pass = 0; pass < kPasses; ++pass) {
        const VkSpecializationInfo spec{1, &entry, sizeof(pass), &pass};
        passes_[pass] = createComputePipeline(device_, cache, layout_, kRiverCompSpv, sizeof(kRiverCompSpv), "river", &spec);
    }
}

RiverSolver::~RiverSolver() {
    for (auto pass : passes_) {
        if (pass) vkDestroyPipeline(device_, pass, nullptr);
    }
    if (layout_) vkDestroyPipelineLayout(device_, layout_, nullptr);
}

void RiverSolver::create(const River& river, RiverState& st) {

    auto& m     = *river.impl();
    st.model    = river.impl();
    st.cells    = static_cast<std::uint32_t>(m.bed.size());
    st.tiles    = static_cast<std::uint32_t>(m.tiles.size());
    st.vertices = static_cast<std::uint32_t>(m.vertices.size());

    // What the CPU has made of the water so far goes on from there
    std::vector<River::Impl::State> handed;
    if (m.cpu && !m.restart) {
        const auto& cpu = *m.cpu;
        handed.reserve(m.bed.size());
        for (std::size_t c = 0; c < m.bed.size(); ++c) handed.push_back({cpu.h[c], cpu.u[c], cpu.w[c], cpu.foam[c]});
        st.handed = true;
    }

    // Two rows of cells before and behind the arrays: a driver may load a neighbour before the shader has found that it is
    // not to be read, and past the edge of a buffer there can be no memory at all, which loses the device.
    const std::size_t         margin = aligned(static_cast<std::size_t>(m.nx) * 2u * 16u);
    std::vector<std::uint8_t> bytes(margin);
    std::size_t               k = 0;
    std::array<std::size_t, 9> at{};
    const auto                pack = [&](const auto& v) {
        const std::size_t size = v.size() * sizeof(v[0]);
        at[k++]                = bytes.size();
        bytes.resize(aligned(bytes.size() + size));
        if (size > 0) std::memcpy(bytes.data() + at[k - 1], v.data(), size);
    };
    pack(m.bed); pack(m.hide); pack(m.rough); pack(m.sinkLevel); pack(m.start); pack(m.flags); pack(m.tiles); pack(m.vertices); pack(handed);
    bytes.resize(bytes.size() + margin);
    st.fixed = createBuffer(allocator_, device_, bytes.size(), kUsage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    for (std::size_t i = 0; i < at.size(); ++i) st.fixedAt[i] = st.fixed.address + at[i];
    st.first = createBuffer(allocator_, device_, bytes.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO,
                            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
    uploadHostVisible(allocator_, st.first, bytes.data(), bytes.size());

    const std::size_t n         = st.cells;
    const std::size_t floats[6] = {n * 4, n * 2, n * 2, n * 2, n * 8, n};
    std::size_t       size      = 2 * margin;
    for (const auto f : floats) size += aligned(f * 4);
    st.own = createBuffer(allocator_, device_, size, kUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    std::uint64_t address = st.own.address + margin;
    for (std::size_t i = 0; i < 6; ++i) {
        st.ownAt[i] = address;
        address += aligned(floats[i] * 4);
    }

    const VkDeviceSize told = VkDeviceSize(st.cells) * 8u + VkDeviceSize(st.tiles) * sizeof(river::TileFacts);
    st.report = createBuffer(allocator_, device_, told, kUsage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    for (std::size_t i = 0; i < st.seen.size(); ++i) {
        st.seen[i]   = createBuffer(allocator_, device_, told, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO,
                                    VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
        st.seenAs[i] = static_cast<const std::uint32_t*>(map(allocator_, st.seen[i], "vmaMapMemory(river report)"));
    }

    m.fetch();
    if (m.cpu) {// what it knew, until the GPU tells
        for (int c = 0; c < static_cast<int>(m.bed.size()); ++c) {
            if ((m.flags[c] & RV_ACTIVE) == 0) continue;
            const auto s = m.state(c);
            const auto pair = [](float a, float b) {
                return static_cast<std::uint32_t>(DataUtils::toHalfFloat(a)) | static_cast<std::uint32_t>(DataUtils::toHalfFloat(b)) << 16;
            };
            m.seen[2 * c]     = pair(s.h, s.u);
            m.seen[2 * c + 1] = pair(s.w, s.foam);
        }
        m.cpu.reset();
    }
    m.gpu = true;
}

void RiverSolver::destroy(RiverState& st) {
    if (const auto m = st.model.lock()) {
        m->fetch();
        // Another renderer finds it as it was asked for: from its start, settled
        m->gpu      = false;
        m->restart  = true;
        m->settling = m->settled;
    }
    for (std::size_t i = 0; i < st.seen.size(); ++i) {
        if (st.seenAs[i]) vmaUnmapMemory(allocator_, st.seen[i].alloc);
        st.seenAs[i] = nullptr;
    }
    for (auto* b : {&st.fixed, &st.own, &st.first, &st.report}) destroyBuffer(allocator_, *b);
    for (auto& b : st.frame) destroyBuffer(allocator_, b);
    for (auto& b : st.seen) destroyBuffer(allocator_, b);
}

void RiverSolver::takeWork(const River& river, RiverState& st) {
    auto& m      = *river.impl();
    st.river     = &river;
    if (st.due) return;// the last frame was never drawn
    st.work = m.take(static_cast<int>(std::clamp(kMostWork / (3.0 * 64.0 * st.tiles), 8.0, 20000.0)));
    st.due  = st.work.restart || st.work.substeps > 0 || !st.placed;
}

bool RiverSolver::record(VkCommandBuffer cb, const std::vector<RiverState*>& rivers) {

    struct Op {
        Pass          pass;
        std::uint32_t water, sheet, flag, groups;
    };
    struct Job {
        RiverState*     st;
        std::uint64_t   globals;
        std::vector<Op> ops;
    };
    std::vector<Job> jobs;
    std::size_t      longest = 0;

    for (auto* st : rivers) {
        const auto model = st->model.lock();
        if (!model) continue;
        auto& m = *model;

        // The newest report no frame in flight can still be writing
        ++st->records;
        int newest = -1;
        for (std::uint32_t i = 0; i < RiverState::kReports; ++i) {
            if (st->seenAt[i] == 0u || st->records - st->seenAt[i] < RiverState::kSlots) continue;
            if (newest < 0 || st->seenAt[i] > st->seenAt[newest]) newest = static_cast<int>(i);
        }
        if (newest >= 0) {
            invalidateHostReads(allocator_, st->seen[newest].alloc);
            m.learn(st->seenAs[newest]);
            const auto read = st->seenAt[newest];
            for (auto& at : st->seenAt) {
                if (at <= read) at = 0u;
            }
        }
        if (st->first.handle && st->firstAt != 0u && st->records - st->firstAt >= RiverState::kSlots) destroyBuffer(allocator_, st->first);
        if (!st->due) continue;
        st->due  = false;
        st->slot = (st->slot + 1u) % RiverState::kSlots;

        Globals g{};
        std::copy(st->fixedAt.begin(), st->fixedAt.end(), g.fixed);
        std::copy(st->ownAt.begin(), st->ownAt.end(), g.own);
        g.outPosition = st->outPosition;
        g.outNormal   = st->outNormal;
        g.outWater    = st->outWater;
        g.outVelocity = st->outVelocity;
        g.report      = st->report.address;
        g.nx          = m.nx;
        g.cells       = static_cast<std::int32_t>(st->cells);
        g.tileCount   = static_cast<std::int32_t>(st->tiles);
        g.vertexCount = static_cast<std::int32_t>(st->vertices);
        g.x0          = m.x0;
        g.z0          = m.z0;
        g.dx          = m.dx;
        g.dt          = st->work.dt;
        g.gravity     = st->river->gravity;
        g.foamLife    = std::max(st->river->foamLife, 1e-3f);
        g.foamRate    = st->river->foamAmount;
        std::vector<float> said(m.inflows.size() + river::kMaxGates, 0.f);// m/s into each inflow's cells, then the gates
        for (std::size_t i = 0; i < m.inflows.size(); ++i) said[i] = m.inflows[i] * m.inflowShares[i];
        std::copy(m.gates.begin(), m.gates.end(), said.begin() + static_cast<std::ptrdiff_t>(m.inflows.size()));

        const std::size_t head = aligned(sizeof(Globals)), size = head + said.size() * sizeof(float);
        auto&             host = st->frame[st->slot];
        if (host.size < size) {
            destroyBuffer(allocator_, host);
            host = createBuffer(allocator_, device_, size, kUsage, VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        }
        g.inflows = host.address + head;
        g.gates   = g.inflows + m.inflows.size() * sizeof(float);
        std::vector<std::uint8_t> bytes(size);
        std::memcpy(bytes.data(), &g, sizeof(g));
        std::memcpy(bytes.data() + head, said.data(), said.size() * sizeof(float));
        uploadHostVisible(allocator_, host, bytes.data(), bytes.size());

        Job        job{st, host.address, {}};
        const auto add = [&](Pass pass, std::uint32_t groups, std::uint32_t flag = 0u) {
            job.ops.push_back({pass, st->water, st->sheet, flag, groups});
        };
        const std::uint32_t vertexGroups = (st->vertices + 63u) / 64u;
        if (!st->placed || st->work.restart) {
            st->water = st->sheet = 0u;
            add(kStart, (st->cells + 63u) / 64u, st->handed && !st->placed && !st->work.restart ? 1u : 0u);
            st->placed = true;
        }
        for (int s = 0; s < st->work.substeps; ++s) {
            add(kCarry, st->tiles);
            add(kPush, st->tiles);
            add(kMove, st->tiles);
            st->water ^= 1u;
            // A fall takes a cell further each time: after a long settle it stands
            if (s % 32 == 31) {
                add(kFall, st->tiles);
                st->sheet ^= 1u;
            }
        }
        add(kFall, st->tiles);
        st->sheet ^= 1u;
        add(kLevel, vertexGroups);
        add(kVertex, vertexGroups);
        add(kReport, st->tiles);
        st->work.substeps = 0;
        longest           = std::max(longest, job.ops.size());
        jobs.push_back(std::move(job));
    }
    if (jobs.empty()) return false;

    // The state is the last frame's, written on the same queue
    bool copies = false;
    for (const auto& job : jobs) {
        auto& st = *job.st;
        if (!st.first.handle || st.firstAt != 0u) continue;
        VkBufferCopy region{};
        region.size = st.first.size;
        vkCmdCopyBuffer(cb, st.first.handle, st.fixed.handle, 1, &region);
        vkCmdFillBuffer(cb, st.report.handle, 0, VK_WHOLE_SIZE, 0u);// what is outside the tiles is dry
        st.firstAt = st.records;
        copies     = true;
    }
    barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | (copies ? VK_PIPELINE_STAGE_2_CLEAR_BIT : 0),
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | (copies ? VK_ACCESS_2_TRANSFER_WRITE_BIT : 0),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kRW);
    VkPipeline bound = VK_NULL_HANDLE;
    for (std::size_t i = 0; i < longest; ++i) {
        if (i > 0) {
            barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kRW);
        }
        for (const auto& job : jobs) {
            if (i >= job.ops.size()) continue;
            const auto& op = job.ops[i];
            if (passes_[op.pass] != bound) vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, bound = passes_[op.pass]);
            const Push pc{job.globals, op.water, op.sheet, op.flag};
            vkCmdPushConstants(cb, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            // in rows of 32768, as no more than 65535 are allowed in one
            constexpr std::uint32_t kRow = 32768u;
            if (op.groups <= kRow) vkCmdDispatch(cb, op.groups, 1, 1);
            else vkCmdDispatch(cb, kRow, (op.groups + kRow - 1u) / kRow, 1);
        }
    }

    barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT);
    for (const auto& job : jobs) {
        auto& st      = *job.st;
        st.reportSlot = (st.reportSlot + 1u) % RiverState::kReports;
        VkBufferCopy region{};
        region.size = st.report.size;
        vkCmdCopyBuffer(cb, st.report.handle, st.seen[st.reportSlot].handle, 1, &region);
        st.seenAt[st.reportSlot] = st.records;
    }
    barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    return true;
}
