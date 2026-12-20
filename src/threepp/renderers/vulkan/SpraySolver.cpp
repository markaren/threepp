#include "SpraySolver.hpp"

#include "VulkanContext.hpp"
#include "threepp/objects/ParticleField.hpp"
#include "threepp/renderers/vulkan/VulkanLog.hpp"

#include "threepp/renderers/vulkan/shaders/spray_break.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/spray_light.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/spray_publish.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/spray_sort_hist.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/spray_sort_scan.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/spray_sort_scatter.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/spray_spawn.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/spray_update.comp.spv.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

using namespace threepp;
using namespace threepp::vulkan;

namespace {

    constexpr std::uint32_t kWindow = 256;// kSprayWindow in spray_globals.glsl
    constexpr float         kFar    = 1500.f;// the depth order's far end (m); its near one is 0.3 (spray_update.comp)

    constexpr VkAccessFlags2 kRW = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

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
    void computeBarrier(VkCommandBuffer cb) {
        barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kRW);
    }

    std::uint32_t groups(std::uint32_t n, std::uint32_t g) { return (n + g - 1u) / g; }

    void set3(float* o, const Vector3& v, float w) {
        o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = w;
    }
    float finite(float v, float fallback) { return std::isfinite(v) ? v : fallback; }

}// namespace

// ── SprayPipelines ───────────────────────────────────────────────────────────

SprayPipelines::SprayPipelines(VulkanContext& ctx) : ctx_(ctx) {

    const VkDevice d = ctx.device();
    std::array<VkDescriptorSetLayoutBinding, 7> b{};
    for (std::uint32_t i = 0; i < b.size(); ++i) {
        b[i].binding         = i;
        b[i].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        b[i].descriptorCount = 1;
        b[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = static_cast<std::uint32_t>(b.size());
    dslci.pBindings    = b.data();
    check(vkCreateDescriptorSetLayout(d, &dslci, nullptr, &setLayout), "vkCreateDescriptorSetLayout(spray)");

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.size       = sizeof(SprayPc);
    VkPipelineLayoutCreateInfo plci{};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount         = 1;
    plci.pSetLayouts            = &setLayout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges    = &pcr;
    check(vkCreatePipelineLayout(d, &plci, nullptr, &layout), "vkCreatePipelineLayout(spray)");

    const auto make = [&](const std::uint32_t* spv, std::size_t bytes, const char* name) {
        return createComputePipeline(d, ctx.pipelineCache(), layout, spv, bytes, name);
    };
    breaks  = make(kSprayBreakCompSpv, sizeof(kSprayBreakCompSpv), "spray_break");
    spawn   = make(kSpraySpawnCompSpv, sizeof(kSpraySpawnCompSpv), "spray_spawn");
    update  = make(kSprayUpdateCompSpv, sizeof(kSprayUpdateCompSpv), "spray_update");
    light   = make(kSprayLightCompSpv, sizeof(kSprayLightCompSpv), "spray_light");
    hist    = make(kSpraySortHistCompSpv, sizeof(kSpraySortHistCompSpv), "spray_sort_hist");
    scan    = make(kSpraySortScanCompSpv, sizeof(kSpraySortScanCompSpv), "spray_sort_scan");
    scatter = make(kSpraySortScatterCompSpv, sizeof(kSpraySortScatterCompSpv), "spray_sort_scatter");
    publish = make(kSprayPublishCompSpv, sizeof(kSprayPublishCompSpv), "spray_publish");
}

bool SprayPipelines::ok() const {
    return layout && breaks && spawn && update && light && hist && scan && scatter && publish;
}

SprayPipelines::~SprayPipelines() {
    const VkDevice d = ctx_.device();
    for (VkPipeline p : {breaks, spawn, update, light, hist, scan, scatter, publish})
        if (p) vkDestroyPipeline(d, p, nullptr);
    if (layout) vkDestroyPipelineLayout(d, layout, nullptr);
    if (setLayout) vkDestroyDescriptorSetLayout(d, setLayout, nullptr);
}

// ── SpraySolver ──────────────────────────────────────────────────────────────

std::unique_ptr<SpraySolver> SpraySolver::create(VulkanContext& ctx, const SprayPipelines& pipes, std::uint32_t capacity,
                                                 const std::uint32_t grid[3]) {

    std::unique_ptr<SpraySolver> s(new SpraySolver(ctx));
    s->capacity_ = capacity;
    for (int a = 0; a < 3; ++a) s->grid_[a] = std::clamp(grid[a], 4u, 256u);
    const VkDeviceSize cells  = VkDeviceSize(s->grid_[0]) * s->grid_[1] * s->grid_[2];
    const std::uint32_t blocks = groups(capacity, 1024);

    constexpr VkBufferUsageFlags kUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                          VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bool       ok = true;
    const auto mk = [&](Buffer& b, VkDeviceSize bytes) {
        b  = createBuffer(ctx.allocator(), ctx.device(), bytes, kUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);
        ok = ok && b.handle != VK_NULL_HANDLE && b.address != 0;
    };
    mk(s->globals_, sizeof(SprayGpuGlobals));
    mk(s->sources_, sizeof(SprayGpuSource) * kSprayMaxSources + sizeof(SprayGpuPanel) * kSprayMaxPanels +
                             sizeof(SprayGpuLamp) * kSprayMaxLamps);
    mk(s->state_, VkDeviceSize(capacity) * 48);
    mk(s->weights_, VkDeviceSize(kWindow * kWindow + 256) * 4 * 3);// the crests', then each of the shore's windows'
    mk(s->density_, cells * 4);
    mk(s->sigma_, cells * 4);
    mk(s->light_, cells * 4);
    mk(s->keys_[0], VkDeviceSize(capacity) * 4);
    mk(s->keys_[1], VkDeviceSize(capacity) * 4);
    mk(s->hist_, VkDeviceSize(blocks) * 16 * 4);
    mk(s->ring_, 24);
    mk(s->attrs_, VkDeviceSize(capacity) * 16);
    // The count back to the host: mapped, one uint a frame slot.
    s->readback_ = createBuffer(ctx.allocator(), ctx.device(), 64, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO,
                                VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    if (s->readback_.handle != VK_NULL_HANDLE) {
        VmaAllocationInfo info{};
        vmaGetAllocationInfo(ctx.allocator(), s->readback_.alloc, &info);
        s->readbackPtr_ = static_cast<std::uint32_t*>(info.pMappedData);
        if (s->readbackPtr_) {
            std::memset(s->readbackPtr_, 0, 64);
            flushHostWrites(ctx.allocator(), s->readback_.alloc, 0, 64);
        }
    }
    if (!ok) return nullptr;// ~SpraySolver frees what was made

    const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 7u * impl::kFramesInFlight};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = impl::kFramesInFlight;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes    = &size;
    check(vkCreateDescriptorPool(ctx.device(), &dpci, nullptr, &s->pool_), "vkCreateDescriptorPool(spray)");
    std::array<VkDescriptorSetLayout, impl::kFramesInFlight> layouts{};
    layouts.fill(pipes.setLayout);
    VkDescriptorSetAllocateInfo ai{};
    ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool     = s->pool_;
    ai.descriptorSetCount = impl::kFramesInFlight;
    ai.pSetLayouts        = layouts.data();
    check(vkAllocateDescriptorSets(ctx.device(), &ai, s->sets_.data()), "vkAllocateDescriptorSets(spray)");
    return s;
}

SpraySolver::~SpraySolver() {
    for (Buffer* b : {&globals_, &sources_, &state_, &weights_, &density_, &sigma_, &light_, &keys_[0], &keys_[1], &hist_,
                      &ring_, &attrs_, &readback_, &lampGrid_, &lampLight_})
        destroyBuffer(ctx_.allocator(), *b);
    if (pool_) vkDestroyDescriptorPool(ctx_.device(), pool_, nullptr);
}

SprayPlan SpraySolver::plan(const ParticleField& field, const SprayView& view, const SpraySea& sea, std::uint64_t fieldPos,
                            std::uint64_t fieldPrev, std::uint32_t frame) {

    const auto& sp = field.spray();
    SprayPlan   out;
    out.frame = frame;
    out.phase = std::clamp(field.billboardRepr().litPhaseG, -0.95f, 0.95f);

    // The count the frame that last used this slot sent back (its fence is behind us).
    if (readbackPtr_) {
        invalidateHostReads(ctx_.allocator(), readback_.alloc, 0, 64);
        alive_ = readbackPtr_[frame];
    }

    // The clock. Backwards, or the first frame: a still step. A long gap (a paused window, a cut) is not caught up.
    if (!started_ || field.sprayResets() != resets_) {
        out.reset = true;
        started_  = true;
        resets_   = field.sprayResets();
        start_    = view.now;
        last_     = -1.0;
        serial_   = 0;
        held_     = false;
        focused_  = false;
        owed_.clear();
    }
    const double was = last_;
    last_            = view.now;
    const float dt   = was >= 0.0 && view.now > was ? static_cast<float>(std::min(view.now - was, 0.05)) : 0.f;
    if (dt > 0.f) dt_ = dt;
    ++serial_;

    SprayGpuGlobals& G = out.globals;
    G.clock[0] = dt;
    G.clock[1] = static_cast<float>(std::fmod(std::max(view.now - start_, 0.0), 3600.0));
    G.clock[3] = std::max(finite(sp.gravity, 9.81f), 0.01f);

    Vector3 wind = sp.wind;
    if (wind.lengthSq() < 1e-8f && sea.on) wind.set(sea.wind[0], sea.wind[1], sea.wind[2]);
    const float U = wind.length();
    set3(G.wind, wind, std::clamp(1.5e-5f * U * U, 2e-4f, 0.02f));// Charnock: the rougher sea of a stronger wind
    G.air[0]   = std::max(sp.gusts, 0.f);
    G.air[1]   = std::max(sp.turbulence, 0.f);
    G.air[2]   = std::max(sp.turbulenceLength, 0.1f);
    G.air[3]   = std::max(sp.shelter, 0.f);
    G.drops[0] = std::max(sp.sheetSize, 0.05f);
    G.drops[1] = std::max(sp.dropSize, 0.02f);
    G.drops[2] = std::max(sp.dropSpread, 0.f);
    G.drops[3] = std::max(sp.breakup, 1e-3f);
    G.puff[0]  = std::max(sp.radius, 1e-3f);
    G.puff[1]  = std::max(sp.mistGrowth, 0.f);
    G.puff[2]  = std::max(sp.dropGrowth, 0.f);
    G.puff[3]  = std::max(sp.drawnOut, 0.f);
    G.life[0]  = std::max(sp.lifetime, 0.05f);
    G.life[1]  = std::clamp(sp.lifetimeJitter, 0.f, 0.95f);
    G.life[2]  = 0.45f;
    G.life[3]  = std::max(sp.minPixels, 0.5f);

    std::memcpy(G.eye, view.eye, 12);
    std::memcpy(G.fwd, view.forward, 12);
    std::memcpy(G.sun, view.sun, 12);
    G.eye[3] = std::max(view.pixelsPerRadian, 1.f);
    G.fwd[3] = std::log(kFar / 0.3f);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) G.envRow[r][c] = view.worldToEnv[r * 3 + c];
    G.envRow[0][3] = view.envIntensity;
    G.envRow[1][3] = static_cast<float>(std::max(view.envMips, 1u));

    // The sources: how many parcels each throws this frame, what it is owed carried over.
    const std::size_t n = std::min<std::size_t>(sp.sources.size(), kSprayMaxSources);
    if (sp.sources.size() > n && serial_ % 600u == 1u)
        THREEPP_LOGF(kLogParticles, Warn, "Spray: %zu sources, the first %zu throw", sp.sources.size(), n);
    owed_.resize(n, 0.f);
    out.sources.reserve(n);
    Vector3       mid;
    float         weight = 0.f;
    std::uint32_t total  = 0;
    const std::uint32_t most = std::max(capacity_ / 4u, 1u);// a frame that asks for more than a quarter of the pool is cut
    for (std::size_t i = 0; i < n; ++i) {
        const auto& s = sp.sources[i];
        const float want = std::max(finite(s.rate, 0.f), 0.f) * dt + owed_[i];
        auto        k    = static_cast<std::uint32_t>(std::min(want, 1e6f));
        owed_[i]         = want - static_cast<float>(k);
        k                = std::min(k, most - std::min(total, most));
        if (k == 0) continue;
        const Vector3 pa = s.prevA.value_or(s.a), pb = s.prevB.value_or(s.b);
        SprayGpuSource g{};
        set3(g.a0, pa, std::max(s.thickness, 0.f));
        set3(g.a1, s.a, static_cast<float>(total));
        set3(g.b0, pb, static_cast<float>(k));
        set3(g.b1, s.b, std::max(s.water, 0.f));
        set3(g.va, s.velocity, std::max(s.spread, 0.f));
        set3(g.vb, s.velocityB, std::max(s.drops, 0.05f));
        g.jets[0] = std::clamp(s.ragged, 0.f, 1.5f);
        g.jets[1] = std::max(s.jetWidth, 0.02f);
        g.jets[2] = static_cast<float>(i);
        g.jets[3] = std::max(s.life, 0.05f);
        out.sources.push_back(g);
        total += k;
        mid.addScaledVector(s.a, 0.5f * static_cast<float>(k)).addScaledVector(s.b, 0.5f * static_cast<float>(k));
        weight += static_cast<float>(k);
    }

    // What stands in the way.
    for (const auto& p : sp.panels) {
        if (out.panels.size() >= kSprayMaxPanels) break;
        Vector3 n;
        if (!(n.crossVectors(p.u, p.v).lengthSq() > 1e-10f)) continue;
        SprayGpuPanel g{};
        set3(g.centre, p.centre, 0.f);
        set3(g.u, p.u, 0.f);
        set3(g.v, p.v, 0.f);
        set3(g.velocity, p.velocity, 0.f);
        out.panels.push_back(g);
    }
    G.sea3[3] = static_cast<std::uint32_t>(out.panels.size());

    // The light grid: cubic voxels, its corner on whole ones so that it moves by them.
    {
        // Seen from afar it covers more, in voxels as much coarser: past it spray has no shade of its own, and is flat.
        const float away = sp.focus ? std::hypot(sp.focus->x - view.eye[0], sp.focus->y - view.eye[1], sp.focus->z - view.eye[2]) : 0.f;
        const float own  = std::max({sp.lightExtent.x, sp.lightExtent.y, sp.lightExtent.z, 1.f});
        const float span = own * std::clamp(away / own, 1.f, 5.f);
        const std::uint32_t side = std::max({grid_[0], grid_[1], grid_[2]});
        const float h = span / static_cast<float>(side);
        Vector3     at(focus_[0], focus_[1], focus_[2]);
        if (sp.focus) {
            at = *sp.focus;
        } else if (weight > 0.f) {
            // Where the water is thrown, followed gently: the throw jumps about, the grid should not.
            mid.multiplyScalar(1.f / weight);
            at = focused_ ? at.lerp(mid, std::min(1.f, 2.f * std::max(dt, 1e-3f))) : mid;
            if (focused_ && at.distanceTo(mid) > 0.5f * span) at = mid;
            focused_ = true;
        } else if (!focused_) {
            const float ahead = 0.4f * span;
            at.set(view.eye[0] + view.forward[0] * ahead, view.eye[1] + view.forward[1] * ahead,
                   view.eye[2] + view.forward[2] * ahead);
        }
        focus_[0] = at.x; focus_[1] = at.y; focus_[2] = at.z;
        const float c[3] = {at.x, at.y, at.z};
        for (int a = 0; a < 3; ++a) {
            G.gridWas[a] = gridLo_[a];
            gridLo_[a]   = h * std::floor(c[a] / h - 0.5f * static_cast<float>(grid_[a]));
            G.gridLo[a]  = gridLo_[a];
            G.gridN[a]   = grid_[a];
        }
        G.gridLo[3]  = 1.f / h;
        G.gridWas[3] = held_ ? 1.f : 0.f;
        G.gridN[3]   = grid_[0] * grid_[1] * grid_[2];
        held_        = true;
    }

    // The sea, and the crests it throws from.
    G.seaAt[3] = sp.waterLevel;
    if (sea.on) {
        std::memcpy(G.seaAt, sea.at, 12);
        G.sea0[0] = sea.tile[0];
        G.sea0[1] = sea.tile[1];
        G.sea0[2] = sea.waveScale;
        G.sea0[3] = sea.sharpness;
        G.sea1[0] = sea.boundKm[0];
        G.sea1[1] = sea.boundKm[1];
        G.sea1[2] = sea.foldJ;
        G.sea1[3] = sea.foldInvRamp;
        G.sea2[0] = sea.foldLevel;
        G.sea2[1] = sea.highest;
        G.sea2[2] = U > 1e-3f ? wind.x / U : 1.f;
        G.sea2[3] = U > 1e-3f ? wind.z / U : 0.f;
        G.sea3[0] = sea.mask;
        G.sea3[1] = sea.hulls;
        G.sea3[2] = 1;
        std::memcpy(G.hull, sea.hull, sizeof(G.hull));
        G.shoreSea = sea.shore;
        // Spume is torn off the crests from about 9 m/s and grows fast: near the cube of what the wind is over that.
        const float gale = std::max(U - 7.f, 0.f) / 13.f;
        const float tear = std::pow(std::min(gale, 2.f), 2.2f);
        if (sp.crests.enabled && sp.crests.rate > 0.f && tear > 1e-3f && dt > 0.f) {
            out.crests    = std::min(sp.crests.maxPerFrame, most);
            G.crest[0]    = sp.crests.rate * tear;
            G.crest[1]    = std::max(sp.crests.water, 0.f);
            G.crest[2]    = std::max(sp.crests.lift, 0.f);
            G.crest[3]    = sea.peakSpeed;
            G.clock[2]    = std::max(sp.crests.drops, 0.01f);
            const float w = std::max(sp.crests.extent, 16.f), texel = w / float(kWindow);
            // Ahead of the view, where most of it is seen, on whole texels of the rest plane.
            const float lead = 0.32f * w;
            const float fl   = std::hypot(view.forward[0], view.forward[2]);
            const float fx = fl > 1e-4f ? view.forward[0] / fl : 0.f, fz = fl > 1e-4f ? view.forward[2] / fl : 0.f;
            const float down = std::clamp(-view.forward[1], 0.f, 1.f);// looking down, right under it
            G.window[0] = texel * std::floor((view.eye[0] + fx * lead * (1.f - down) - sea.at[0]) / texel);
            G.window[1] = texel * std::floor((view.eye[2] + fz * lead * (1.f - down) - sea.at[2]) / texel);
            G.window[2] = w;
            G.window[3] = std::max(sp.crests.detail, 1.f);
        }
        if (sp.shore.enabled && sp.shore.rate > 0.f && sea.shore != 0u && dt > 0.f) {
            out.shore      = std::min(sp.shore.maxPerFrame, capacity_ / 4u);
            G.shore[0]     = sp.shore.rate;
            G.shore[1]     = std::max(sp.shore.water, 0.f);
            G.shore[2]     = std::max(sp.shore.reach, 0.f);
            G.shore[3]     = std::max(sp.shore.detail, 1.f);
            G.shoreMore[0] = std::max(sp.shore.drops, 0.01f);
            G.shoreMore[1] = static_cast<float>(out.shore);
            G.shoreMore[2] = std::max(sp.shore.radius, 1e-3f);
        }
    }
    G.pool[0] = capacity_;
    G.pool[1] = total;
    G.pool[2] = out.crests;
    G.pool[3] = serial_;

    G.state     = state_.address;
    G.sources   = sources_.address;
    G.weights   = weights_.address;
    G.density   = density_.address;
    G.sigma     = sigma_.address;
    G.light     = light_.address;
    G.keysA     = keys_[0].address;
    G.keysB     = keys_[1].address;
    G.hist      = hist_.address;
    G.ring      = ring_.address;
    G.fieldPos  = fieldPos;
    G.fieldPrev = fieldPrev;
    G.attrs     = attrs_.address;
    return out;
}

void SpraySolver::light(SprayPlan& plan, const std::vector<SprayGpuLamp>& lamps) {

    SprayGpuGlobals& G = plan.globals;
    plan.lamps.clear();
    G.envRow[2][3] = 0.f;
    if (lamps.empty()) return;

    // What each brings to the nearest place on the light grid.
    const float                                side = 1.f / G.gridLo[3];
    std::vector<std::pair<float, std::size_t>> by;
    by.reserve(lamps.size());
    for (std::size_t i = 0; i < lamps.size(); ++i) {
        const SprayGpuLamp& l = lamps[i];
        float               d2 = 0.f;
        for (int a = 0; a < 3; ++a) {
            const float lo = G.gridLo[a], hi = lo + side * static_cast<float>(G.gridN[a]);
            const float d  = l.at[a] - std::clamp(l.at[a], lo, hi);
            d2 += d * d;
        }
        const float d = std::sqrt(d2), lum = 0.2126f * l.colour[0] + 0.7152f * l.colour[1] + 0.0722f * l.colour[2];
        if (!(lum > 0.f) || (l.at[3] > 0.f && d >= l.at[3])) continue;
        by.emplace_back(lum / std::max(std::pow(std::max(d, 1.f), l.colour[3]), 1e-6f), i);
    }
    std::stable_sort(by.begin(), by.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (by.size() > kSprayMaxLamps) {
        if (serial_ % 600u == 1u)
            THREEPP_LOGF(kLogParticles, Warn, "Spray: %zu lamps reach it, the strongest %u light it", by.size(), kSprayMaxLamps);
        by.resize(kSprayMaxLamps);
    }
    if (by.empty()) return;

    if (lampGrid_.handle == VK_NULL_HANDLE || lampLight_.handle == VK_NULL_HANDLE) {
        const auto mk = [&](Buffer& b, VkDeviceSize bytes) {
            destroyBuffer(ctx_.allocator(), b);
            b = createBuffer(ctx_.allocator(), ctx_.device(), bytes,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                             VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);
            return b.handle != VK_NULL_HANDLE && b.address != 0;
        };
        if (!mk(lampGrid_, VkDeviceSize(grid_[0]) * grid_[1] * grid_[2] * 8) || !mk(lampLight_, VkDeviceSize(capacity_) * 4)) {
            destroyBuffer(ctx_.allocator(), lampGrid_);
            destroyBuffer(ctx_.allocator(), lampLight_);
            return;
        }
    }
    for (const auto& b : by) {
        plan.lamps.push_back(lamps[b.second]);
        plan.lamps.back().cone[2] = plan.phase;
    }
    G.envRow[2][3] = static_cast<float>(plan.lamps.size());
    G.lampGrid     = lampGrid_.address;
    G.lampLight    = lampLight_.address;
}

void SpraySolver::bind(const SprayPlan& plan, const SprayView& view, const SpraySea& sea) {

    // The sea's six images and the environment map (which stands in for a sea there is not).
    const std::uint32_t frame = plan.frame;
    std::array<VkDescriptorImageInfo, 7> infos{};
    for (std::size_t i = 0; i < 6; ++i)
        infos[i] = sea.on ? VkDescriptorImageInfo{sea.sampler[i / 3], sea.view[i], VK_IMAGE_LAYOUT_GENERAL}
                          : VkDescriptorImageInfo{view.envSampler, view.env, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    infos[6] = {view.envSampler, view.env, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    std::array<VkWriteDescriptorSet, 7> ws{};
    std::uint32_t nw = 0;
    for (std::uint32_t i = 0; i < 7; ++i) {
        const std::uint64_t serial = imageViewSerial(infos[i].imageView) * 2u + (i < 6u && sea.on ? 1u : 0u);
        if (setSerials_[frame][i] == serial) continue;
        setSerials_[frame][i]   = serial;
        ws[nw].sType            = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[nw].dstSet           = sets_[frame];
        ws[nw].dstBinding       = i;
        ws[nw].descriptorCount  = 1;
        ws[nw].descriptorType   = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        ws[nw].pImageInfo       = &infos[i];
        ++nw;
    }
    if (nw > 0) updateDescriptorSets(ctx_.device(), nw, ws.data(), 0, nullptr);
}

void SpraySolver::record(VkCommandBuffer cb, const SprayPipelines& pl, const SprayPlan& plan) {

    // What the host knows, and an empty grid. (The last frame's draws read what is written here: all of it waits.)
    barrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    vkCmdUpdateBuffer(cb, globals_.handle, 0, offsetof(SprayGpuGlobals, sky), &plan.globals);
    vkCmdUpdateBuffer(cb, globals_.handle, offsetof(SprayGpuGlobals, state),
                      sizeof(SprayGpuGlobals) - offsetof(SprayGpuGlobals, state), &plan.globals.state);
    if (!plan.sources.empty())
        vkCmdUpdateBuffer(cb, sources_.handle, 0, plan.sources.size() * sizeof(SprayGpuSource), plan.sources.data());
    if (!plan.panels.empty())
        vkCmdUpdateBuffer(cb, sources_.handle, sizeof(SprayGpuSource) * kSprayMaxSources,
                          plan.panels.size() * sizeof(SprayGpuPanel), plan.panels.data());
    if (!plan.lamps.empty())
        vkCmdUpdateBuffer(cb, sources_.handle, sizeof(SprayGpuSource) * kSprayMaxSources + sizeof(SprayGpuPanel) * kSprayMaxPanels,
                          plan.lamps.size() * sizeof(SprayGpuLamp), plan.lamps.data());
    vkCmdFillBuffer(cb, density_.handle, 0, VK_WHOLE_SIZE, 0u);
    if (plan.reset) {
        vkCmdFillBuffer(cb, state_.handle, 0, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cb, ring_.handle, 0, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cb, sigma_.handle, 0, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cb, attrs_.handle, 0, VK_WHOLE_SIZE, 0u);
    }
    barrier(cb, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            kRW | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl.layout, 0, 1, &sets_[plan.frame], 0, nullptr);
    SprayPc pc{};
    pc.globals     = globals_.address;
    const auto run = [&](VkPipeline p, std::uint32_t mode, std::uint32_t x, std::uint32_t y = 1, std::uint32_t z = 1) {
        pc.mode = mode;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, x, y, z);
    };

    // Where the crests break, and everything this frame throws.
    const bool crests = plan.crests > 0;
    run(pl.light, 2, 1);// the sky's light
    if (crests) {
        run(pl.breaks, 0, 16, 16);
        computeBarrier(cb);
    }
    if (plan.shore > 0) {// the rocks it strikes: counted before the ring moves on
        for (pc.n = 0; pc.n < 2; ++pc.n) run(pl.breaks, 3, 16, 16);
        computeBarrier(cb);
        for (pc.n = 0; pc.n < 2; ++pc.n) run(pl.breaks, 4, 1);
        computeBarrier(cb);
    }
    run(pl.breaks, crests ? 1u : 2u, 1);
    computeBarrier(cb);
    if (!plan.sources.empty()) {
        pc.n = static_cast<std::uint32_t>(plan.sources.size());
        run(pl.spawn, 0, groups(plan.globals.pool[1], 64));
    }
    if (crests) run(pl.spawn, 1, groups(plan.crests, 64));
    if (plan.shore > 0)
        for (pc.n = 0; pc.n < 2; ++pc.n) run(pl.spawn, 2, groups(plan.shore, 64));
    computeBarrier(cb);

    // One step, the water on the grid, the light through it.
    run(pl.update, 0, groups(capacity_, 64));
    computeBarrier(cb);
    const std::uint32_t gx = groups(grid_[0], 4), gy = groups(grid_[1], 4), gz = groups(grid_[2], 4);
    run(pl.light, 0, gx, gy, gz);
    computeBarrier(cb);
    run(pl.light, 1, gx, gy, gz);
    if (!plan.lamps.empty()) run(pl.light, 3, gx, gy, gz);

    // Far to near.
    const std::uint32_t blocks = groups(capacity_, 1024);
    pc.n = blocks;
    for (std::uint32_t pass = 0; pass < 3; ++pass) {
        pc.shift = 20u + 4u * pass;
        pc.flip  = pass & 1u;
        run(pl.hist, 0, blocks);
        computeBarrier(cb);
        run(pl.scan, 0, 1);
        computeBarrier(cb);
        run(pl.scatter, 0, blocks);
        computeBarrier(cb);
    }
    pc.flip = 1;// three passes end in keysB
    run(pl.publish, 0, groups(capacity_, 64));

    // The count, to the host.
    if (readback_.handle != VK_NULL_HANDLE) {
        barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        const VkBufferCopy region{12, VkDeviceSize(plan.frame) * 4, 4};// kRingAlive
        vkCmdCopyBuffer(cb, ring_.handle, readback_.handle, 1, &region);
        barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                VK_ACCESS_2_HOST_READ_BIT);
    }
}
