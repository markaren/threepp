#include "SoftMeshSolver.hpp"

#include "VulkanContext.hpp"

#include "threepp/objects/SoftMeshCutter.hpp"

#include "threepp/renderers/vulkan/shaders/soft_mesh.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/soft_mesh_fit.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/soft_mesh_touch.comp.spv.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstring>
#include <numeric>
#include <utility>

using namespace threepp;
using namespace threepp::vulkan;

namespace {

    // Mirrors SoftGlobals in shaders/soft_mesh_common.glsl (scalar layout).
    struct Globals {
        std::uint64_t fixed[16];  // rest, nodeStart, nodeTets, tets, dmInv, tetVolume, tetFirm, cells, skin, skinNormal,
                                  // parts, balls, ballOf, ballStart, nodeBalls, points
        std::uint64_t kept[4];    // x, prev, carry, rot
        std::uint64_t scratch[11];// corr, body, deform, moved, touch, reach, around, heads, links, pairs, sums
        std::uint64_t was[4];     // as kept
        std::uint64_t info, steps, frames, colliders, muscles, placements, blades, nodeWas, cellWas;
        std::uint64_t outPos, outNrm, outPos2, outNrm2, outPrev, outPrev2;
        std::uint32_t nodes, tets, parts, vertices, balls, outer, cells, points, slots, pairRoom;
    };
    static_assert(offsetof(Globals, info) == 280 && offsetof(Globals, outPos) == 352 && offsetof(Globals, nodes) == 400);

    // Mirrors SoftPc there.
    struct Push {
        std::uint64_t globals;
        std::uint32_t mode, step, substep, flag;
    };
    static_assert(sizeof(Push) == 24);

    enum Mode : std::uint32_t { kPlaceNodes, kPlaceTets, kPredict, kTets, kApply, kCollide, kCommit, kDeform, kSkin, kFit, kBalls, kTouch,
                               kCarryNodes, kCarryTets, kBox, kClear, kInsert, kLook, kPoints, kPairs, kSettle };
    constexpr std::uint32_t kLookEvery = 8;// kLookEvery in soft_mesh_touch.comp

    struct GpuPlacement {
        float         rows[12];
        softmesh::F4  rotation;
        float         part, moved[3];// and how far it came in the substep before
    };
    static_assert(sizeof(GpuPlacement) == 80);

    constexpr VkBufferUsageFlags kUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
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
        bool          along = false;// with the one before it: no barrier between the two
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
    queueComputePipeline(ctx, touch_, layout_, kSoftMeshTouchCompSpv, sizeof(kSoftMeshTouchCompSpv), "softMeshTouch");
}

SoftMeshSolver::~SoftMeshSolver() {
    const VkDevice d = ctx_.device();
    if (pass_) vkDestroyPipeline(d, pass_, nullptr);
    if (fit_) vkDestroyPipeline(d, fit_, nullptr);
    if (touch_) vkDestroyPipeline(d, touch_, nullptr);
    if (layout_) vkDestroyPipelineLayout(d, layout_, nullptr);
}

void SoftMeshSolver::create(SoftMesh& mesh, SoftMeshState& st) {
    st.mesh    = &mesh;
    st.version = ~0u;// it has none yet
}

bool SoftMeshSolver::fit(SoftMeshState& st, std::vector<std::uint8_t>& bytes, bool moves) {

    const auto& m = st.mesh->impl();
    st.nodes      = static_cast<std::uint32_t>(m.rest.size());
    st.tets       = static_cast<std::uint32_t>(m.tets.size());
    st.parts      = static_cast<std::uint32_t>(m.parts.size());
    st.vertices   = static_cast<std::uint32_t>(m.skin.size());
    st.balls      = static_cast<std::uint32_t>(m.balls.size());
    st.outer      = m.cutter ? m.outer : st.vertices;
    st.cells      = static_cast<std::uint32_t>(m.cells.size() / 2);
    st.points     = static_cast<std::uint32_t>(m.points.size() / 2);

    std::array<std::size_t, 16> at{};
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
    pack(m.balls); pack(m.ballOf); pack(m.ballStart); pack(m.nodeBalls); pack(m.points);

    // A body that is being cut grows a little every frame: it gets more room than it needs.
    const auto roomy = [&](std::size_t n) { return m.cutter ? n + n / 2 : n; };
    const auto renew = [&](Buffer& b, std::size_t size, VkBufferUsageFlags more) {
        if (b.handle != VK_NULL_HANDLE) st.old.emplace_back(b, st.records);
        b = createBuffer(ctx_.allocator(), ctx_.device(), std::max<std::size_t>(size, 16), kUsage | more, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    };
    if (st.fixed.handle == VK_NULL_HANDLE || st.fixed.size < bytes.size()) renew(st.fixed, roomy(bytes.size()), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    for (std::size_t i = 0; i < at.size(); ++i) st.fixedAt[i] = st.fixed.address + at[i];

    const std::array<std::size_t, 5> need{st.nodes, st.tets, st.parts, st.balls, st.points};
    const bool grows = !std::equal(need.begin(), need.end(), st.room.begin(), [](auto a, auto b) { return a <= b; });
    const auto before = st.room;
    if (grows) {
        for (std::size_t i = 0; i < need.size(); ++i) st.room[i] = std::max(st.room[i], i == 2 && m.cutter ? 2 * need[i] + 62 : roomy(need[i]));
    }
    const std::size_t n = st.room[0], t = st.room[1], p = st.room[2], b = st.room[3], c = t / 5, q = st.room[4];
    moves = moves || before[0] != n || before[1] != t;
    std::uint64_t address = 0;
    if (moves) {// out of this buffer into the other one
        const std::uint32_t to = st.cages == 0 ? 0u : 1u - st.now;
        const std::size_t   sizes[4] = {n, n, n, t * 2}, all = (3 * n + 2 * t) * 16;
        if (st.kept[to].size < all) renew(st.kept[to], all, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        address = st.kept[to].address;
        for (int i = 0; i < 4; ++i) st.keptAt[to][i] = address, address += sizes[i] * 16;
        st.now = to;
    }

    st.slots    = m.cutter ? std::bit_ceil(st.cells * 8u) : 0u;
    st.pairRoom = m.cutter ? static_cast<std::uint32_t>(q * 8) : 0u;
    if (grows) {
        const bool        cut = m.cutter != nullptr;
        const std::size_t sizes[11] = {t * 4 * 16, p * 3 * 16, n * 3 * 16, n * 16, b * 3 * 16, p * 2 * 16,
                                       cut ? c * 2 * 16 : 0, cut ? std::size_t(std::bit_ceil(static_cast<std::uint32_t>(c * 8))) * 4 : 0, cut ? c * 64 * 8 : 0,
                                       cut ? 16 + q * 8 * 8 : 0, cut ? n * 8 * 4 : 0};
        std::size_t       size = 0;
        for (const auto v : sizes) size += aligned(v);
        renew(st.scratch, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        address = st.scratch.address;
        for (int i = 0; i < 11; ++i) st.scratchAt[i] = address, address += aligned(sizes[i]);
        st.blank = true;
    }
    return moves;
}

void SoftMeshSolver::destroy(SoftMeshState& st) {
    for (auto* b : {&st.fixed, &st.scratch, &st.kept[0], &st.kept[1]}) destroyBuffer(ctx_.allocator(), *b);
    for (auto* ring : {&st.frame, &st.cage, &st.seen}) {
        for (auto& b : *ring) destroyBuffer(ctx_.allocator(), b);
    }
    for (auto& [b, at] : st.old) destroyBuffer(ctx_.allocator(), b);
    st.old.clear();
}

void SoftMeshSolver::takeSteps(SoftMesh& mesh, SoftMeshState& st) {
    st.mesh = &mesh;
    for (auto& s : mesh.impl().takeSteps()) st.steps.push_back(std::move(s));
}

void SoftMeshSolver::learn(SoftMeshState& st, std::uint64_t upTo) {

    auto& m = st.mesh->impl();
    for (;;) {
        // One after the other for a body that can be cut (guess() goes by how they follow each other), or the newest.
        int next = -1;
        for (std::uint32_t i = 0; i < SoftMeshState::kSlots; ++i) {
            if (st.seenAt[i] == 0u || st.seenAt[i] > upTo) continue;
            if (next < 0 || (m.cutter ? st.seenAt[i] < st.seenAt[next] : st.seenAt[i] > st.seenAt[next])) next = static_cast<int>(i);
        }
        if (next < 0) return;
        const auto  read = st.seenAt[next], cage = st.seenCage[next];
        const auto& out  = st.seen[next];
        for (auto& at : st.seenAt) {
            if (at <= read) at = 0u;
        }
        const auto behind = st.cages - cage;// how many cages ago
        if (behind > st.nodeWas.size()) continue;
        void* p = nullptr;
        check(vmaMapMemory(ctx_.allocator(), out.alloc, &p), "vmaMapMemory(softMesh nodes)");
        invalidateHostReads(ctx_.allocator(), out.alloc);
        const auto* x = static_cast<const softmesh::F4*>(p);
        if (!m.cutter) {
            m.learnNodes(x);
        } else {
            std::vector<softmesh::F4> now(st.nodes);
            for (std::uint32_t i = 0; i < st.nodes; ++i) {
                std::uint32_t o = i;
                for (std::size_t k = 0; k < behind; ++k) o = st.nodeWas[st.nodeWas.size() - 1 - k][o];
                now[i] = x[o];
            }
            m.learnNodes(now.data());
            st.past.push_back({st.seenTime[next], std::move(now)});
            if (st.past.size() > 3) st.past.erase(st.past.begin());
        }
        vmaUnmapMemory(ctx_.allocator(), out.alloc);
    }
}

// Where the nodes are as this frame's steps begin, into the model's x and prev: what was last read back, and on from
// there the way each was going. What a part picked up of speed it picked up as a whole.
bool SoftMeshSolver::guess(SoftMeshState& st) {

    auto& m = st.mesh->impl();
    if (st.past.empty() || st.past.back().x.size() != m.rest.size()) return false;
    const auto&  a = st.past.back();
    const auto*  b = st.past.size() > 1 ? &st.past[st.past.size() - 2] : nullptr;
    const auto*  c = st.past.size() > 2 ? &st.past[st.past.size() - 3] : nullptr;
    const double on = st.clock - a.time, ab = b ? a.time - b->time : 0., bc = c ? b->time - c->time : 0.;
    const auto   nodes = m.rest.size();
    std::vector<std::array<double, 4>> gain(m.parts.size());// by part: half the acceleration, and the weight
    if (ab > 0. && bc > 0.) {
        for (std::size_t i = 0; i < nodes; ++i) {
            auto&        g = gain[static_cast<std::size_t>(m.rest[i].w)];
            const double w = m.info[i].x;
            const auto   second = [&](float x, float y, float z) { return ((x - y) / ab - (y - z) / bc) / (ab + bc) * w; };
            g[0] += second(a.x[i].x, b->x[i].x, c->x[i].x);
            g[1] += second(a.x[i].y, b->x[i].y, c->x[i].y);
            g[2] += second(a.x[i].z, b->x[i].z, c->x[i].z);
            g[3] += w;
        }
        for (auto& g : gain) {
            for (int k = 0; k < 3; ++k) g[k] /= std::max(g[3], 1e-30);
        }
    }
    const auto&  s = st.steps.front().data;
    const double h = s.h;
    std::vector<float> rests(m.parts.size(), 1.f);// whether something holds it up
    for (std::size_t p = 0; p < gain.size(); ++p) {
        double off = 0., all = 0.;
        for (int k = 0; k < 3; ++k) {
            off += std::pow(2. * gain[p][k] - s.gravity[k], 2.);
            all += s.gravity[k] * s.gravity[k];
        }
        if (ab > 0. && bc > 0. && off < 0.25 * all) rests[p] = 0.f;
    }
    m.x.resize(nodes);
    m.prev.resize(nodes);
    for (std::size_t i = 0; i < nodes; ++i) {
        const auto  part = static_cast<std::size_t>(m.rest[i].w);
        const auto& g    = gain[part];
        const auto  go   = [&](float x, const float* y, int k, float& at, float& before) {
            const double v = y && ab > 0. ? (x - *y) / ab : 0.;
            const double now = x + v * on + g[k] * on * (on + ab);
            at     = static_cast<float>(now);
            before = static_cast<float>(now - (v + g[k] * (2. * on + ab)) * h);
        };
        go(a.x[i].x, b ? &b->x[i].x : nullptr, 0, m.x[i].x, m.prev[i].x);
        go(a.x[i].y, b ? &b->x[i].y : nullptr, 1, m.x[i].y, m.prev[i].y);
        go(a.x[i].z, b ? &b->x[i].z : nullptr, 2, m.x[i].z, m.prev[i].z);
        m.x[i].w    = 0.f;
        m.prev[i].w = rests[part];
    }
    return true;
}

bool SoftMeshSolver::cut(SoftMesh& mesh, SoftMeshState& st, const std::function<void()>& finishFrame) {

    auto& m = mesh.impl();
    if (!m.cutter) return false;
    takeSteps(mesh, st);
    if (!st.started || st.stepsCut == st.steps.size()) return false;
    const auto from = std::exchange(st.stepsCut, st.steps.size());
    const bool blades = std::any_of(st.steps.begin(), st.steps.end(), [](const auto& s) { return !s.blades.empty(); });
    if (!blades && !m.cutter->busy()) return false;
    // By what is known already it may not come near one at all.
    learn(st, st.records >= 2 ? st.records - 2 : 0);
    if (!guess(st)) return false;
    if (std::none_of(st.steps.begin(), st.steps.end(), [&](const auto& s) { return m.cutter->reaches(s.blades, 4.f * m.cellOf(0)); })) return false;
    // Otherwise it is worth a look at the frame before last, which the renderer is about to wait for in any case.
    finishFrame();
    learn(st, st.records >= 1 ? st.records - 1 : 0);
    guess(st);
    const auto version = m.version;
    for (std::size_t i = 0; i < st.steps.size(); ++i) {
        if (i > 0) {
            const float n = static_cast<float>(st.steps[i - 1].data.substeps) * st.steps[i - 1].data.h / std::max(st.steps[0].data.h, 1e-9f);
            for (std::size_t j = 0; j < m.x.size(); ++j) {
                auto &      x = m.x[j], &o = m.prev[j];
                const float dx = x.x - o.x, dy = x.y - o.y, dz = x.z - o.z;
                x.x += dx * n, x.y += dy * n, x.z += dz * n;
                o.x = x.x - dx, o.y = x.y - dy, o.z = x.z - dz;
            }
        }
        if (i >= from) m.cut(st.steps[i]);
    }
    if (m.version == version) return false;
    m.dress(mesh);
    m.learnNodes(m.x.data());// by their new numbers
    return true;
}

void SoftMeshSolver::record(VkCommandBuffer cb, const std::vector<SoftMeshState*>& bodies) {

    struct Work {
        SoftMeshState*  st;
        std::uint64_t   globals;
        std::vector<Op> ops;
        std::size_t     cage = 0;// bytes of a new one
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

        ++st->records;
        // The newest positions no frame in flight can still be writing.
        learn(*st, st->records > SoftMeshState::kSlots ? st->records - SoftMeshState::kSlots : 0);
        std::erase_if(st->old, [&](auto& o) {
            if (st->records - o.second < SoftMeshState::kSlots) return false;
            destroyBuffer(ctx_.allocator(), o.first);
            return true;
        });
        const bool anew = st->cages == 0 || st->version != m.version;
        if (st->steps.empty() && !anew) continue;
        st->slot = (st->slot + 1u) % SoftMeshState::kSlots;
        Work w{st, 0, {}};

        // A new cage.
        std::vector<std::uint32_t> nodeWas, cellWas;
        bool                       carries = false;
        auto&                      staged  = st->cage[st->slot];// no frame in flight reads this slot
        if (anew) {
            std::vector<std::uint8_t> bytes;
            nodeWas.swap(m.nodeWas);
            cellWas.swap(m.cellWas);
            const bool first = st->cages == 0;
            carries          = fit(*st, bytes, first || !nodeWas.empty()) && !first;
            if (carries && nodeWas.empty()) {
                nodeWas.resize(st->nodes);
                cellWas.resize(st->cells);
                std::iota(nodeWas.begin(), nodeWas.end(), 0u);
                std::iota(cellWas.begin(), cellWas.end(), 0u);
            }
            if (staged.size < bytes.size()) {
                destroyBuffer(ctx_.allocator(), staged);
                staged = createBuffer(ctx_.allocator(), ctx_.device(), m.cutter ? bytes.size() * 3 / 2 : bytes.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO,
                                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
            }
            uploadHostVisible(ctx_.allocator(), staged, bytes.data(), bytes.size());
            w.cage      = bytes.size();
            st->version = m.version;
            if (!nodeWas.empty()) {
                ++st->cages;
                for (auto& past : st->past) {
                    std::vector<softmesh::F4> x(st->nodes);
                    for (std::uint32_t i = 0; i < st->nodes; ++i) x[i] = past.x[nodeWas[i]];
                    past.x = std::move(x);
                }
                st->nodeWas.push_back(nodeWas);
                if (st->nodeWas.size() > SoftMeshState::kSlots + 1) st->nodeWas.erase(st->nodeWas.begin());
            } else if (first) {
                st->cages = 1;
            }
            if (carries) {
                w.ops.push_back({kCarryNodes, 0, 0, 0, st->nodes});
                w.ops.push_back({kCarryTets, 0, 0, 0, st->tets, true});
            }
            if (!first && st->outPrev != 0) {// the surface has other vertices: where these were
                w.ops.push_back({kDeform, 0, 0, 0, st->nodes});
                w.ops.push_back({kSkin, 0, 0, 1, st->outPrev2 != 0 ? st->vertices : st->outer});
            }
        } else if (staged.handle != VK_NULL_HANDLE) {
            destroyBuffer(ctx_.allocator(), staged);
        }

        // What the frame says, one array after the other behind the globals.
        std::vector<softmesh::StepData>     steps;
        std::vector<softmesh::FrameMove>    frames;
        std::vector<softmesh::ColliderData> colliders;
        std::vector<softmesh::MuscleData>   muscles;
        std::vector<softmesh::BladeData>    blades;
        std::vector<GpuPlacement>           placements;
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
                st->past.clear();// it did not get there by moving
            }
            if (s.data.substeps == 0u) continue;
            s.data.frameBase    = static_cast<std::uint32_t>(frames.size());
            s.data.colliderBase = static_cast<std::uint32_t>(colliders.size());
            s.data.muscleBase   = static_cast<std::uint32_t>(muscles.size());
            s.data.bladeBase    = static_cast<std::uint32_t>(blades.size());
            const bool surface  = s.data.partContact == softmesh::kSurface, balls = s.data.partContact == softmesh::kBalls;
            for (std::uint32_t k = 0; k < s.data.substeps; ++k) {
                if (surface && k % kLookEvery == 0u) {
                    w.ops.push_back({kDeform, index, k, 0, st->nodes});
                    w.ops.push_back({kBox, index, k, 0, st->cells});
                    w.ops.push_back({kClear, index, k, 0, (st->slots + 15u) / 16u, true});
                    w.ops.push_back({kInsert, index, k, 0, st->cells});
                    w.ops.push_back({kLook, index, k, 0, st->points});
                }
                w.ops.push_back({kFit, index, k, 0, st->parts * 64u});
                w.ops.push_back({kPredict, index, k, 0, st->nodes});
                for (std::uint32_t i = 0; i < s.data.iterations; ++i) {
                    w.ops.push_back({kTets, index, k, i == 0u ? 1u : 0u, st->tets});
                    w.ops.push_back({kApply, index, k, 0, st->nodes});
                }
                if (surface) {
                    w.ops.push_back({kPoints, index, k, 0, st->points});
                    w.ops.push_back({kPairs, index, k, 0, 0, true});
                    w.ops.push_back({kSettle, index, k, 0, st->nodes});
                    continue;
                }
                if (balls) {
                    w.ops.push_back({kBalls, index, k, 0, st->parts * 64u});
                    w.ops.push_back({kTouch, index, k, 0, st->balls});
                }
                if (s.data.colliders > 0u || balls) {
                    w.ops.push_back({kCollide, index, k, 0, st->nodes});
                    w.ops.push_back({kCommit, index, k, 0, st->nodes});
                }
            }
            st->clock += static_cast<double>(s.data.h) * s.data.substeps;
            steps.push_back(s.data);
            frames.insert(frames.end(), s.frames.begin(), s.frames.end());
            colliders.insert(colliders.end(), s.colliders.begin(), s.colliders.end());
            muscles.insert(muscles.end(), s.muscles.begin(), s.muscles.end());
            blades.insert(blades.end(), s.blades.begin(), s.blades.end());
        }
        st->steps.clear();
        st->stepsCut = 0;
        w.ops.push_back({kDeform, 0, 0, 0, st->nodes});
        w.ops.push_back({kSkin, 0, 0, 0, st->outPos2 != 0 ? st->vertices : st->outer});

        std::vector<std::uint8_t> bytes(aligned(sizeof(Globals)));
        const auto pack = [&bytes](const auto& v) {
            const std::size_t at = bytes.size(), size = v.size() * sizeof(v[0]);
            bytes.resize(aligned(at + size));
            if (size > 0) std::memcpy(bytes.data() + at, v.data(), size);
            return at;
        };
        const std::size_t at[9] = {pack(m.info), pack(steps), pack(frames), pack(colliders), pack(muscles), pack(placements), pack(blades), pack(nodeWas), pack(cellWas)};
        auto& host = st->frame[st->slot];
        if (host.size < bytes.size()) {// no frame in flight reads this slot
            destroyBuffer(ctx_.allocator(), host);
            host = createBuffer(ctx_.allocator(), ctx_.device(), bytes.size() * 2, kUsage, VMA_MEMORY_USAGE_AUTO,
                                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        }
        Globals g{};
        std::copy(st->fixedAt.begin(), st->fixedAt.end(), g.fixed);
        std::copy(st->keptAt[st->now].begin(), st->keptAt[st->now].end(), g.kept);
        std::copy(st->keptAt[1u - st->now].begin(), st->keptAt[1u - st->now].end(), g.was);
        std::copy(st->scratchAt.begin(), st->scratchAt.end(), g.scratch);
        g.info       = host.address + at[0];
        g.steps      = host.address + at[1];
        g.frames     = host.address + at[2];
        g.colliders  = host.address + at[3];
        g.muscles    = host.address + at[4];
        g.placements = host.address + at[5];
        g.blades     = host.address + at[6];
        g.nodeWas    = host.address + at[7];
        g.cellWas    = host.address + at[8];
        g.outPos     = st->outPos;
        g.outNrm     = st->outNrm;
        g.outPos2    = st->outPos2;
        g.outNrm2    = st->outNrm2;
        g.outPrev    = st->outPrev;
        g.outPrev2   = st->outPrev2;
        g.nodes      = st->nodes;
        g.tets       = st->tets;
        g.parts      = st->parts;
        g.vertices   = st->vertices;
        g.balls      = st->balls;
        g.outer      = st->outer;
        g.cells      = st->cells;
        g.points     = st->points;
        g.slots      = st->slots;
        g.pairRoom   = st->pairRoom;
        std::memcpy(bytes.data(), &g, sizeof(g));
        uploadHostVisible(ctx_.allocator(), host, bytes.data(), bytes.size());
        w.globals = host.address;
        longest   = std::max(longest, w.ops.size());
        work.push_back(std::move(w));
    }
    if (work.empty()) return;

    // The cages that are new. The last frame's passes may still read the old ones.
    const bool copies = std::any_of(work.begin(), work.end(), [](const Work& w) { return w.cage > 0 || w.st->blank; });
    if (copies) {
        barrier(cb, kCompute, kRW, VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        for (const auto& w : work) {
            if (w.cage > 0) {
                VkBufferCopy region{};
                region.size = w.cage;
                vkCmdCopyBuffer(cb, w.st->cage[w.st->slot].handle, w.st->fixed.handle, 1, &region);
            }
            if (w.st->blank) {// the sums are 0 between two substeps
                const VkDeviceSize from = w.st->scratchAt[10] - w.st->scratch.address;
                if (from < w.st->scratch.size) vkCmdFillBuffer(cb, w.st->scratch.handle, from, VK_WHOLE_SIZE, 0u);
                w.st->blank = false;
            }
        }
    }
    // The state is the last frame's, written on the same queue.
    barrier(cb, kCompute | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT, kCompute, kRW);
    VkPipeline bound = VK_NULL_HANDLE;
    for (std::size_t i = 0; i < longest; ++i) {
        const auto any = [&](std::size_t at, auto&& is) {
            return std::any_of(work.begin(), work.end(), [&](const Work& w) { return at < w.ops.size() && is(w.ops[at]); });
        };
        if (i > 0 && any(i, [](const Op& op) { return !op.along; })) {
            const bool found = any(i - 1, [](const Op& op) { return op.mode == kLook; });// writes what PAIRS is dispatched with
            barrier(cb, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, found ? kCompute | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT : kCompute,
                    found ? kRW | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT : kRW);
        }
        for (const auto& w : work) {
            if (i >= w.ops.size()) continue;
            const Op&  op   = w.ops[i];
            const auto want = op.mode == kFit || op.mode == kBalls ? fit_ : op.mode >= kBox ? touch_ : pass_;
            if (want != bound) vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, bound = want);
            const Push pc{w.globals, op.mode, op.step, op.substep, op.flag};
            vkCmdPushConstants(cb, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            if (op.mode == kPairs) vkCmdDispatchIndirect(cb, w.st->scratch.handle, w.st->scratchAt[9] - w.st->scratch.address);
            else vkCmdDispatch(cb, (op.count + 63u) / 64u, 1, 1);
        }
    }

    barrier(cb, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    for (const auto& w : work) {
        auto&              st   = *w.st;
        auto&              out  = st.seen[st.slot];
        const VkDeviceSize size = VkDeviceSize(st.nodes) * 16u;
        if (out.size < size) {
            destroyBuffer(ctx_.allocator(), out);
            out = createBuffer(ctx_.allocator(), ctx_.device(), VkDeviceSize(st.room[0]) * 16u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO,
                               VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
        }
        VkBufferCopy region{};
        region.size = size;
        vkCmdCopyBuffer(cb, st.kept[st.now].handle, out.handle, 1, &region);// x is the first of them
        st.seenAt[st.slot]   = st.records;
        st.seenCage[st.slot] = st.cages;
        st.seenTime[st.slot] = st.clock;
    }
    barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
            VK_ACCESS_2_HOST_READ_BIT);
}
