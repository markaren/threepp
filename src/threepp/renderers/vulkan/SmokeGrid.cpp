#include "SmokeGrid.hpp"

#include "VulkanContext.hpp"
#include "threepp/objects/ParticleField.hpp"
#include "threepp/renderers/vulkan/DescriptorShadow.hpp"
#include "threepp/renderers/vulkan/VulkanLog.hpp"

#include "threepp/renderers/vulkan/shaders/smoke_advect.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/smoke_advect_fix.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/smoke_burn.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/smoke_confine.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/smoke_curl.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/smoke_diverge.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/smoke_forces.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/smoke_glow.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/smoke_jacobi.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/smoke_predict.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/smoke_project.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/smoke_solid.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/smoke_write.comp.spv.h"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace threepp;
using namespace threepp::vulkan;

namespace {

    // Matches particle_density.glsl's kParticleDensityScale (Q20.12).
    constexpr float kFixedScale = 4096.f;

    // TRANSFER_SRC: the state is copied out by VulkanRenderer::readGridSmoke (tests and audits).
    constexpr VkImageUsageFlags kGridUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                             VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    void computeBarrier(VkCommandBuffer cb) {
        VkMemoryBarrier2 mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        mb.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                           VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        VkDependencyInfo dep{};
        dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers    = &mb;
        vkCmdPipelineBarrier2(cb, &dep);
    }

    void memBarrier(VkCommandBuffer cb, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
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

}// namespace

// ── SmokePipelines ───────────────────────────────────────────────────────────

SmokePipelines::SmokePipelines(VulkanContext& ctx, VkDescriptorSetLayout densitySetLayout) : ctx_(ctx) {

    const VkDevice d = ctx.device();

    // Binding order mirrors shaders/smoke_common.glsl; 10 is the temperature volume, which only smoke_write.comp
    // declares.
    const VkDescriptorType types[13] = {
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
    VkDescriptorSetLayoutBinding b[13]{};
    for (std::uint32_t i = 0; i < 13; ++i) {
        b[i].binding         = i;
        b[i].descriptorType  = types[i];
        b[i].descriptorCount = 1;
        b[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dlci{};
    dlci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dlci.bindingCount = 13;
    dlci.pBindings    = b;
    check(vkCreateDescriptorSetLayout(d, &dlci, nullptr, &setLayout), "vkCreateDescriptorSetLayout(smoke)");

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.size       = sizeof(SmokePc);
    VkPipelineLayoutCreateInfo plci{};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount         = 1;
    plci.pSetLayouts            = &setLayout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges    = &pcr;
    check(vkCreatePipelineLayout(d, &plci, nullptr, &layout), "vkCreatePipelineLayout(smoke)");
    const VkDescriptorSetLayout two[2] = {setLayout, densitySetLayout};
    plci.setLayoutCount                = 2;
    plci.pSetLayouts                   = two;
    check(vkCreatePipelineLayout(d, &plci, nullptr, &writeLayout), "vkCreatePipelineLayout(smoke write)");
    // The glow's sums: the solver's set (its scalars and the temperature volume), and its own push block.
    VkPushConstantRange gpcr{};
    gpcr.stageFlags             = VK_SHADER_STAGE_COMPUTE_BIT;
    gpcr.size                   = sizeof(SmokeGlowPc);
    plci.setLayoutCount         = 1;
    plci.pSetLayouts            = &setLayout;
    plci.pPushConstantRanges    = &gpcr;
    check(vkCreatePipelineLayout(d, &plci, nullptr, &glowLayout), "vkCreatePipelineLayout(smoke glow)");

    VkSamplerCreateInfo sci{};
    sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter    = VK_FILTER_LINEAR;
    sci.minFilter    = VK_FILTER_LINEAR;
    sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    // Beyond the box there is no smoke and the air is the wind: density, pressure and the velocity (stored relative
    // to the wind) all read as zero, and so do the fuel and the oxygen used: the air that comes in is fresh.
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    check(vkCreateSampler(d, &sci, nullptr, &samplerBorder), "vkCreateSampler(smoke border)");

    const auto make = [&](VkPipelineLayout l, const std::uint32_t* spv, size_t bytes, const char* name) {
        return createComputePipeline(d, ctx.pipelineCache(), l, spv, bytes, name);
    };
    forces    = make(layout, kSmokeForcesCompSpv, sizeof(kSmokeForcesCompSpv), "smoke_forces");
    curl      = make(layout, kSmokeCurlCompSpv, sizeof(kSmokeCurlCompSpv), "smoke_curl");
    confine   = make(layout, kSmokeConfineCompSpv, sizeof(kSmokeConfineCompSpv), "smoke_confine");
    advect    = make(layout, kSmokeAdvectCompSpv, sizeof(kSmokeAdvectCompSpv), "smoke_advect");
    advectFix = make(layout, kSmokeAdvectFixCompSpv, sizeof(kSmokeAdvectFixCompSpv), "smoke_advect_fix");
    diverge   = make(layout, kSmokeDivergeCompSpv, sizeof(kSmokeDivergeCompSpv), "smoke_diverge");
    jacobi    = make(layout, kSmokeJacobiCompSpv, sizeof(kSmokeJacobiCompSpv), "smoke_jacobi");
    project   = make(layout, kSmokeProjectCompSpv, sizeof(kSmokeProjectCompSpv), "smoke_project");
    write     = make(writeLayout, kSmokeWriteCompSpv, sizeof(kSmokeWriteCompSpv), "smoke_write");
    solid     = make(layout, kSmokeSolidCompSpv, sizeof(kSmokeSolidCompSpv), "smoke_solid");
    glow      = make(glowLayout, kSmokeGlowCompSpv, sizeof(kSmokeGlowCompSpv), "smoke_glow");
    predict   = make(layout, kSmokePredictCompSpv, sizeof(kSmokePredictCompSpv), "smoke_predict");
    burn      = make(layout, kSmokeBurnCompSpv, sizeof(kSmokeBurnCompSpv), "smoke_burn");
}

SmokePipelines::~SmokePipelines() {
    const VkDevice d = ctx_.device();
    for (VkPipeline p : {forces, curl, confine, advect, advectFix, diverge, jacobi, project, write, solid, glow,
                         predict, burn})
        if (p) vkDestroyPipeline(d, p, nullptr);
    if (layout) vkDestroyPipelineLayout(d, layout, nullptr);
    if (writeLayout) vkDestroyPipelineLayout(d, writeLayout, nullptr);
    if (glowLayout) vkDestroyPipelineLayout(d, glowLayout, nullptr);
    if (setLayout) vkDestroyDescriptorSetLayout(d, setLayout, nullptr);
    if (samplerBorder) vkDestroySampler(d, samplerBorder, nullptr);
}

// ── SmokeGrid ────────────────────────────────────────────────────────────────

std::unique_ptr<SmokeGrid> SmokeGrid::create(VulkanContext& ctx, const SmokePipelines& pl,
                                             const CreateImage3DFn& createImage3D, std::uint32_t res) {

    if (!createImage3D) return nullptr;
    std::unique_ptr<SmokeGrid> g(new SmokeGrid(ctx, res));

    const auto mk = [&](Image2D& img, std::uint32_t n, VkFormat fmt, const char* name) {
        img = createImage3D(n, n, n, fmt, kGridUsage, name);
        return img.image != VK_NULL_HANDLE;
    };
    bool ok = true;
    const std::uint32_t flow = g->flowRes_;
    for (int i = 0; i < 2; ++i) {
        // The velocity lives on the faces: flow + 1 of them along each axis (smoke_common.glsl).
        ok = mk(g->vel_[i], flow + 1, VK_FORMAT_R16G16B16A16_SFLOAT, "smokeVelocity") && ok;
        ok = mk(g->sca_[i], res, VK_FORMAT_R16G16B16A16_SFLOAT, "smokeScalars") && ok;
        ok = mk(g->p_[i], flow, VK_FORMAT_R32_SFLOAT, "smokePressure") && ok;
    }
    ok = mk(g->aux_, flow, VK_FORMAT_R16G16B16A16_SFLOAT, "smokeScratch") && ok;
    ok = mk(g->pred_, res, VK_FORMAT_R16G16B16A16_SFLOAT, "smokePredictor") && ok;
    ok = mk(g->solid_, flow, VK_FORMAT_R16G16B16A16_SFLOAT, "smokeSolid") && ok;
    // Kelvin to 1 K at a flame's 2000, and filterable: the shade samples it with hardware trilinear.
    ok = mk(g->temperature_, res, VK_FORMAT_R16_SFLOAT, "smokeTemperature") && ok;
    if (!ok) return nullptr;// ~SmokeGrid frees what was made

    g->params_ = createBuffer(ctx.allocator(), ctx.device(), sizeof(SmokeGpuParams),
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VMA_MEMORY_USAGE_AUTO, 0);
    if (g->params_.handle == VK_NULL_HANDLE) return nullptr;

    // The glow's sums (smoke_glow.comp), reached by address: two vec4 per (z layer, quarter of the x-y plane), and
    // the eight octants' two vec4 per frame in flight, where the host reads them.
    constexpr VkBufferUsageFlags kAddressed = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    g->glowPartials_ = createBuffer(ctx.allocator(), ctx.device(), VkDeviceSize(res) * 4u * 32u, kAddressed,
                                    VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);
    for (std::uint32_t f = 0; f < impl::kFramesInFlight; ++f) {
        g->glowOut_[f] = createBuffer(ctx.allocator(), ctx.device(), sizeof(SmokeGlow), kAddressed, VMA_MEMORY_USAGE_AUTO,
                                      VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
        VmaAllocationInfo info{};
        vmaGetAllocationInfo(ctx.allocator(), g->glowOut_[f].alloc, &info);
        g->glowMapped_[f] = info.pMappedData;
        if (!g->glowMapped_[f]) return nullptr;
    }

    VkDescriptorPoolSize ps[3]{};
    ps[0] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 5 * 8};
    ps[1] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 7 * 8};
    ps[2] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = 8;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes    = ps;
    check(vkCreateDescriptorPool(ctx.device(), &dpci, nullptr, &g->pool_), "vkCreateDescriptorPool(smoke)");
    VkDescriptorSetLayout layouts[8];
    for (auto& l : layouts) l = pl.setLayout;
    VkDescriptorSetAllocateInfo ai{};
    ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool     = g->pool_;
    ai.descriptorSetCount = 8;
    ai.pSetLayouts        = layouts;
    check(vkAllocateDescriptorSets(ctx.device(), &ai, g->sets_), "vkAllocateDescriptorSets(smoke)");

    // One set per parity of (velocity, scalars, pressure): in = [parity], out = [1 - parity].
    for (int idx = 0; idx < 8; ++idx) {
        const int v = idx & 1, s = (idx >> 1) & 1, p = (idx >> 2) & 1;
        VkDescriptorImageInfo ii[8]{};
        const auto cis = [&](int i, VkSampler smp, const Image2D& img) {
            ii[i] = {smp, img.view, VK_IMAGE_LAYOUT_GENERAL};
        };
        const auto sto = [&](int i, const Image2D& img) { ii[i] = {VK_NULL_HANDLE, img.view, VK_IMAGE_LAYOUT_GENERAL}; };
        // Border: beyond the box the stored velocity (relative to the wind) is 0, the air there is the wind.
        cis(0, pl.samplerBorder, g->vel_[v]);
        sto(1, g->vel_[1 - v]);
        cis(2, pl.samplerBorder, g->sca_[s]);
        sto(3, g->sca_[1 - s]);
        cis(4, pl.samplerBorder, g->p_[p]);
        sto(5, g->p_[1 - p]);
        sto(6, g->aux_);
        cis(7, pl.samplerBorder, g->aux_);
        VkDescriptorBufferInfo bi{g->params_.handle, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[13]{};
        for (std::uint32_t i = 0; i < 13; ++i) {
            w[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet          = g->sets_[idx];
            w[i].dstBinding      = i;
            w[i].descriptorCount = 1;
        }
        const VkDescriptorType t[8] = {
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
        for (int i = 0; i < 8; ++i) {
            w[i].descriptorType = t[i];
            w[i].pImageInfo     = &ii[i];
        }
        w[8].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[8].pBufferInfo    = &bi;
        VkDescriptorImageInfo si{VK_NULL_HANDLE, g->solid_.view, VK_IMAGE_LAYOUT_GENERAL};
        w[9].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[9].pImageInfo     = &si;
        VkDescriptorImageInfo ti{VK_NULL_HANDLE, g->temperature_.view, VK_IMAGE_LAYOUT_GENERAL};
        w[10].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[10].pImageInfo     = &ti;
        VkDescriptorImageInfo po{VK_NULL_HANDLE, g->pred_.view, VK_IMAGE_LAYOUT_GENERAL};
        w[11].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[11].pImageInfo     = &po;
        VkDescriptorImageInfo pi{pl.samplerBorder, g->pred_.view, VK_IMAGE_LAYOUT_GENERAL};
        w[12].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[12].pImageInfo     = &pi;
        vulkan::updateDescriptorSets(ctx.device(), 13, w, 0, nullptr);
    }
    return g;
}

SmokeGrid::~SmokeGrid() {
    const VkDevice d = ctx_.device();
    if (pool_) vkDestroyDescriptorPool(d, pool_, nullptr);
    for (auto& i : vel_) destroyImage2D(ctx_.allocator(), d, i);
    for (auto& i : sca_) destroyImage2D(ctx_.allocator(), d, i);
    for (auto& i : p_) destroyImage2D(ctx_.allocator(), d, i);
    destroyImage2D(ctx_.allocator(), d, aux_);
    destroyImage2D(ctx_.allocator(), d, pred_);
    destroyImage2D(ctx_.allocator(), d, solid_);
    destroyImage2D(ctx_.allocator(), d, temperature_);
    destroyBuffer(ctx_.allocator(), params_);
    destroyBuffer(ctx_.allocator(), glowPartials_);
    for (auto& b : glowOut_) destroyBuffer(ctx_.allocator(), b);
}

SmokePlan SmokeGrid::plan(const ParticleField& field, std::uint32_t frame, std::uint64_t serial) {

    const auto& gs = field.gridSmoke();
    const auto& dr = field.densityRepr();
    SmokePlan   out;

    // ── the clock ───────────────────────────────────────────────────────────
    const float dt = std::max(gs.stepDt, 1e-4f);
    if (!std::isfinite(gs.time)) {
        // A clock that is not a number runs no steps (the count below would be a NaN cast to an integer).
    } else if (!clockStarted_ || field.gridSmokeResets() != seenResets_) {
        clockStarted_ = true;
        seenResets_   = field.gridSmokeResets();
        lastTime_     = gs.time;
        out.reset     = true;
    } else {
        const double owed = (gs.time - lastTime_) / static_cast<double>(dt);
        if (owed < 0.0) {// the application's clock went backwards: restart from here
            lastTime_ = gs.time;
            out.reset = true;
        } else if (gs.paused) {// a held solver steps nothing and owes nothing for the time it held
            lastTime_ = gs.time;
        } else {
            const std::uint32_t whole = static_cast<std::uint32_t>(std::min(owed, 1.0e6));
            out.steps                 = std::min(whole, std::max(gs.maxStepsPerFrame, 1u));
            lastTime_ += static_cast<double>(out.steps) * dt;
            // Beyond the cap the plume runs slow: the time it could not run is dropped, not owed.
            if (whole > out.steps) lastTime_ = gs.time;
        }
    }
    out.iterations = std::clamp(gs.pressureIterations, 4u, 200u);

    // ── push constants ──────────────────────────────────────────────────────
    const float hx = std::max(dr.halfExtent.x, 1e-4f), hy = std::max(dr.halfExtent.y, 1e-4f),
                hz = std::max(dr.halfExtent.z, 1e-4f);
    const float n = static_cast<float>(flowRes_);
    SmokePc&    pc = out.pc;
    pc.res[0] = pc.res[1] = pc.res[2] = static_cast<std::int32_t>(flowRes_);
    pc.res[3]                         = static_cast<std::int32_t>(res_);
    pc.invCell[0]                     = n / (2.f * hx);
    pc.invCell[1]                     = n / (2.f * hy);
    pc.invCell[2]                     = n / (2.f * hz);
    pc.invCell[3]                     = dt;
    pc.box[0]                         = dr.center.x - hx;
    pc.box[1]                         = dr.center.y - hy;
    pc.box[2]                         = dr.center.z - hz;
    pc.box[3]                         = gs.solidFloor ? 1.f : 0.f;
    pc.phys0[0]                       = gs.buoyancy;
    pc.phys0[1]                       = gs.weight;
    pc.phys0[2]                       = std::clamp(gs.boundaryFade, 0.f, 0.45f);
    pc.phys0[3]                       = std::max(gs.dissipation, 0.f);
    pc.phys1[0]                       = std::max(gs.cooling, 0.f);
    pc.phys1[1]                       = std::max(gs.vorticity, 0.f);
    pc.phys1[2]                       = std::max(gs.damping, 0.f);
    pc.phys1[3]                       = std::max(gs.sigma, 0.f) * kFixedScale;
    pc.wind[0]                        = gs.wind.x;
    pc.wind[1]                        = gs.wind.y;
    pc.wind[2]                        = gs.wind.z;
    pc.wind[3]                        = std::max(gs.maxSpeed, 0.1f);
    pc.turb[0]                        = std::isfinite(gs.turbulence) ? std::max(gs.turbulence, 0.f) : 0.f;
    pc.turb[1]                        = std::max(gs.turbulenceScale, 0.05f);
    pc.turb[2] = pc.turb[3] = 0.f;

    // ── the sources and colliders ───────────────────────────────────────────
    SmokeGpuParams& P  = out.params;
    const size_t    ns = std::min<size_t>(gs.sources.size(), kSmokeMaxSources), nc = std::min<size_t>(gs.colliders.size(), kSmokeMaxColliders);
    P.head[0]          = static_cast<float>(ns);
    P.head[1]          = static_cast<float>(nc);
    const size_t nb = std::min<size_t>(gs.boxes.size(), kSmokeMaxBoxes);
    P.head[3]       = static_cast<float>(nb);
    if (!warnedCaps_ && (gs.sources.size() > kSmokeMaxSources || gs.colliders.size() > kSmokeMaxColliders ||
                         gs.boxes.size() > kSmokeMaxBoxes)) {
        warnedCaps_ = true;
        THREEPP_LOGF(kLogParticles, Warn, "GridSmoke: %zu sources, %zu colliders and %zu boxes given; only the first %zu, %zu "
                     "and %zu are used",
                     gs.sources.size(), gs.colliders.size(), gs.boxes.size(), size_t(kSmokeMaxSources),
                     size_t(kSmokeMaxColliders), size_t(kSmokeMaxBoxes));
    }
    P.head[2]          = static_cast<float>(std::fmod(gs.time, 1000.0));
    // The fire, clamped to what the burn's arithmetic can take (smoke_burn.comp): nothing it adds may be negative,
    // and oxygenPerFuel divides.
    P.burn[0] = gs.ignitionTemperature;
    P.burn[1] = std::max(gs.burnRate, 0.f);
    P.burn[2] = std::max(gs.heatRelease, 0.f);
    P.burn[3] = std::max(gs.sootYield, 0.f);
    P.burn[4] = std::max(gs.oxygenPerFuel, 1e-3f);
    P.burn[5] = std::max(gs.expansion, 0.f);
    P.burn[6] = std::max(gs.temperatureScale, 0.f);
    P.burn[7] = ParticleField::GridSmoke::kAmbientKelvin;
    for (size_t i = 0; i < ns; ++i) {
        const auto& s = gs.sources[i];
        auto&       g = P.src[i];
        g.posRadius[0] = s.position.x;
        g.posRadius[1] = s.position.y;
        g.posRadius[2] = s.position.z;
        g.posRadius[3] = std::max(s.radius, 1e-3f);
        g.rates[0]     = s.density;
        g.rates[1]     = s.temperature;
        g.rates[2]     = s.velocityBlend;
        g.rates[3]     = std::max(s.fuel, 0.f);
        g.vel[0]       = s.velocity.x;
        g.vel[1]       = s.velocity.y;
        g.vel[2]       = s.velocity.z;
        g.vel[3]       = std::clamp(s.noise, 0.f, 1.f);
        // The push, as the acceleration of the ball's centre: the force over the mass of air the weight spreads it
        // on, kAirDensity times the weight's integral over the ball (1 - smoothstep(d / r): 4 pi r^3 / 15). The
        // faces' sum is that integral to 2 % at two cells of radius, 0.2 % at four, so the momentum the air gets
        // is the force's.
        const float r      = g.posRadius[3];
        const float perAir = 15.f / (ParticleField::GridSmoke::kAirDensity * 4.f * 3.14159265f * r * r * r);
        const auto  push   = [&](float f) { return std::isfinite(f) ? f * perAir : 0.f; };
        g.force[0]         = push(s.force.x);
        g.force[1]         = push(s.force.y);
        g.force[2]         = push(s.force.z);
        g.force[3]         = 0.f;
    }
    for (size_t i = 0; i < nc; ++i) {
        const auto& c = gs.colliders[i];
        auto&       g = P.col[i];
        g.a[0]        = c.a.x;
        g.a[1]        = c.a.y;
        g.a[2]        = c.a.z;
        g.a[3]        = std::max(c.radius, 1e-3f);
        g.b[0]        = c.b.x;
        g.b[1]        = c.b.y;
        g.b[2]        = c.b.z;
        g.vel[0]      = c.velocity.x;
        g.vel[1]      = c.velocity.y;
        g.vel[2]      = c.velocity.z;
    }
    for (size_t i = 0; i < nb; ++i) {
        const auto& b = gs.boxes[i];
        auto&       g = P.box[i];
        g.lo[0]       = b.min.x;
        g.lo[1]       = b.min.y;
        g.lo[2]       = b.min.z;
        g.hi[0]       = b.max.x;
        g.hi[1]       = b.max.y;
        g.hi[2]       = b.max.z;
        g.vel[0]      = b.velocity.x;
        g.vel[1]      = b.velocity.y;
        g.vel[2]      = b.velocity.z;
    }

    // ── THE EMPTY FIELD SLEEPS ──────────────────────────────────────────────
    // A field that holds nothing costs nothing: no steps, no volume written or bound (so no march), no glow. It
    // holds nothing when its state is known to be all zero, which a clear makes it (the first frame, a reset) and
    // which survives a frame whose steps map zero to zero: no source; no eddies (`turbulence` moves still air);
    // the wind within the speed cap (the clamp would leave a remainder); no solid in a wind, nor a moving one
    // (the solver stores the air relative to the wind, so a still solid's faces, the floor's included, hold minus
    // the wind, and the advection carries that into the air beside it: the floor's boundary layer); and every
    // coefficient finite (0 x Inf is NaN). Every pass then leaves both halves of every pair zero, so the steps a
    // sleeping field skips change nothing, and as the clock has run on above, it wakes on the step count it would
    // have run, its state bit for bit what it would have been (VulkanGridSmoke_test, L). A frame with no steps
    // (`paused`, or under one step owed) changes nothing either. Otherwise the field is awake, and stays awake
    // until a reset: smoke that has thinned out is not known to be gone without reading the grid back.
    {
        const auto finite = [](float v) { return std::isfinite(v); };
        const bool coefficients = finite(gs.buoyancy) && finite(gs.weight) && finite(gs.boundaryFade) &&
                                  finite(gs.dissipation) && finite(gs.cooling) && finite(gs.vorticity) &&
                                  finite(gs.damping) && finite(gs.maxSpeed) && finite(gs.wind.x) &&
                                  finite(gs.wind.y) && finite(gs.wind.z);
        const float cap      = pc.wind[3];
        const bool  windHeld = std::abs(gs.wind.x) <= cap && std::abs(gs.wind.y) <= cap && std::abs(gs.wind.z) <= cap;
        const auto  still    = [](const Vector3& v) { return v.x == 0.f && v.y == 0.f && v.z == 0.f; };
        bool solidsStill = true;
        if (gs.solidFloor || nc + nb > 0) {
            solidsStill = still(gs.wind);
            for (size_t i = 0; i < nc; ++i) solidsStill = solidsStill && still(gs.colliders[i].velocity);
            for (size_t i = 0; i < nb; ++i) solidsStill = solidsStill && still(gs.boxes[i].velocity);
        }
        const bool quiet   = ns == 0 && pc.turb[0] == 0.f && coefficients && windHeld && solidsStill;
        const bool keeping = out.steps == 0 || quiet;// this frame leaves an empty state empty
        if (out.reset) knownEmpty_ = true;// the record clears it (or owes the clear, below)
        out.sleep = knownEmpty_ && keeping;
        if (!keeping) knownEmpty_ = false;
        // A reset slept through: its clear is made by the next recorded frame, and nothing reads the stale state
        // before it (ready()).
        if (out.sleep && out.reset && ready_) clearOwed_ = true;
    }

    // ── the fire's light ────────────────────────────────────────────────────
    // Summed only while the field glows and its light is wanted; the sum is per unit of emissiveIntensity (the host
    // applies both factors when it makes the lights), so neither is in the push block.
    const auto positive = [](float v) { return std::isfinite(v) && v > 0.f; };
    out.glow       = positive(dr.emissiveIntensity) && positive(gs.lightScale);
    out.glowSlot   = frame % impl::kFramesInFlight;
    out.glowSerial = serial;
    SmokeGlowPc& gp = out.glowPc;
    // The glow is summed over the smoke grid's cells.
    const float side[3] = {2.f * hx, 2.f * hy, 2.f * hz};
    for (int a = 0; a < 3; ++a) {
        gp.res[a]  = static_cast<std::int32_t>(res_);
        gp.cell[a] = side[a] / static_cast<float>(res_);
        gp.box[a]  = pc.box[a];
    }
    gp.res[3]  = 0;
    gp.cell[3] = pc.phys1[3];
    gp.box[3]  = pc.box[3];// the solid floor, whose face the glow's feather leaves whole as the march's does
    return out;
}

void SmokeGrid::recordGlow(VkCommandBuffer cb, const SmokePipelines& pl, const SmokePlan& plan) {

    if (!plan.glow || pl.glow == VK_NULL_HANDLE) return;
    const std::uint32_t slot = plan.glowSlot;
    SmokeGlowPc         pc   = plan.glowPc;
    pc.partials              = glowPartials_.address;
    pc.octants               = glowOut_[slot].address;

    // The solver's set of this frame's last parity, the one the write pass read: its scalars are the state the
    // volumes were written from. The temperature volume it reads was written before the barrier that follows the
    // write pass (ParticleFieldPass::recordDensityScatter), so nothing has to wait here.
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl.glow);
    const VkDescriptorSet set = sets_[v_ | (s_ << 1) | (p_in_ << 2)];
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl.glowLayout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cb, pl.glowLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, res_, 4u, 1u);// a z layer of a quarter of the x-y plane per workgroup
    computeBarrier(cb);
    pc.res[3] = 1;
    vkCmdPushConstants(cb, pl.glowLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, 1u, 1u, 1u);// the eight octants
    // The octants to the host, which reads them once this frame's fence has signalled (takeGlow).
    memBarrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
               VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    glowSerial_[slot] = plan.glowSerial;
}

bool SmokeGrid::takeGlow(std::uint32_t frame, std::uint64_t serial, SmokeGlow& out) {

    const std::uint32_t slot = frame % impl::kFramesInFlight;
    const std::uint64_t at   = glowSerial_[slot];
    glowSerial_[slot]        = 0;
    // Only the slot's last frame's: a sum left in the slot by an earlier frame (the field stopped burning, or was
    // not drawn, in between) is stale.
    if (at == 0 || at + impl::kFramesInFlight != serial) return false;
    invalidateHostReads(ctx_.allocator(), glowOut_[slot].alloc, 0, VK_WHOLE_SIZE);
    std::memcpy(&out, glowMapped_[slot], sizeof(out));
    return true;
}

void SmokeGrid::step(VkCommandBuffer cb, const SmokePipelines& pl, const SmokePlan& plan) {

    const auto dispatch = [&](VkPipeline pipe, std::uint32_t n) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        const VkDescriptorSet set = sets_[v_ | (s_ << 1) | (p_in_ << 2)];
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl.layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SmokePc), &plan.pc);
        vkCmdDispatch(cb, (n + 7u) / 8u, (n + 3u) / 4u, (n + 3u) / 4u);
        computeBarrier(cb);
    };
    // The velocity grid's passes cover its flowRes + 1 faces per axis (the cell passes skip the extra layer); the
    // smoke grid's its res cells.
    const auto air   = [&](VkPipeline pipe) { dispatch(pipe, flowRes_ + 1u); };
    const auto smoke = [&](VkPipeline pipe) { dispatch(pipe, res_); };

    // Advection first, with the velocity the last projection left: the smoke is only ever carried by air that
    // neither gathers nor spreads, so a sealed box keeps what it holds. The forces come after it and the
    // projection cleans up what they add.
    air(pl.advect);// vel: A -> B (the new velocity)
    smoke(pl.predict);// the scalars' predictor, by the OLD velocity (v_ has not flipped past it)
    smoke(pl.advectFix);// scalars: A -> B, likewise
    v_ ^= 1;
    s_ ^= 1;
    smoke(pl.burn);// scalars: A -> B; sources, walls, the burn, its gas into the predictor volume
    air(pl.forces);// vel: A -> B; buoyancy from the same scalars the burn read, the gas into vel.w
    v_ ^= 1;
    s_ ^= 1;
    air(pl.curl);// aux = curl(vel)
    air(pl.confine);// vel: A -> B
    v_ ^= 1;
    air(pl.diverge);// aux.x = div(vel) - the expansion
    for (std::uint32_t i = 0; i < plan.iterations; ++i) {
        air(pl.jacobi);// pressure: A -> B
        p_in_ ^= 1;
    }
    air(pl.project);// vel: A -> B
    v_ ^= 1;
}

void SmokeGrid::record(VkCommandBuffer cb, const SmokePipelines& pl, const SmokePlan& plan,
                       VkDescriptorSet densitySet) {

    if (!ready_ || plan.reset || clearOwed_) {
        clearOwed_ = false;
        const VkImage all[9] = {vel_[0].image, vel_[1].image, sca_[0].image, sca_[1].image, p_[0].image,
                                p_[1].image,   aux_.image,    pred_.image,   solid_.image};
        if (!ready_) {
            VkImageMemoryBarrier2 ib[9]{};
            for (int i = 0; i < 9; ++i) {
                ib[i].sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                ib[i].srcStageMask     = VK_PIPELINE_STAGE_2_NONE;
                ib[i].dstStageMask     = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                ib[i].dstAccessMask    = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                ib[i].oldLayout        = VK_IMAGE_LAYOUT_UNDEFINED;
                ib[i].newLayout        = VK_IMAGE_LAYOUT_GENERAL;
                ib[i].srcQueueFamilyIndex = ib[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                ib[i].image            = all[i];
                ib[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            }
            VkDependencyInfo dep{};
            dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = 9;
            dep.pImageMemoryBarriers    = ib;
            vkCmdPipelineBarrier2(cb, &dep);
        } else {
            memBarrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        }
        const VkClearColorValue zero{};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        for (VkImage img : all) vkCmdClearColorImage(cb, img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
        v_ = s_ = p_in_ = 0;
        ready_          = true;
    }

    // This frame's sources and colliders. The previous frame's reads of the block are ordered before the
    // write, and the write before this frame's dispatches.
    memBarrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
               VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
               VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    vkCmdUpdateBuffer(cb, params_.handle, 0, sizeof(SmokeGpuParams), &plan.params);
    memBarrier(cb, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    // The colliders, rasterised once for all of this frame's steps (they do not move between them).
    if (plan.steps > 0 && plan.params.head[1] + plan.params.head[3] > 0.5f) {
        const std::uint32_t sx = (flowRes_ + 7u) / 8u, sy = (flowRes_ + 3u) / 4u, sz = (flowRes_ + 3u) / 4u;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl.solid);
        const VkDescriptorSet set = sets_[v_ | (s_ << 1) | (p_in_ << 2)];
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl.layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SmokePc), &plan.pc);
        vkCmdDispatch(cb, sx, sy, sz);
        computeBarrier(cb);
    }

    for (std::uint32_t i = 0; i < plan.steps; ++i) step(cb, pl, plan);

    // The density grid -> the field's sigma_t volume, and the temperature -> kelvin for the glow. The temperature
    // volume's layout and its readers are the render graph's (ParticleFieldPass::declareDensityScatter).
    const std::uint32_t gx = (res_ + 7u) / 8u, gy = (res_ + 3u) / 4u, gz = (res_ + 3u) / 4u;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl.write);
    const VkDescriptorSet both[2] = {sets_[v_ | (s_ << 1) | (p_in_ << 2)], densitySet};
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl.writeLayout, 0, 2, both, 0, nullptr);
    vkCmdPushConstants(cb, pl.writeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SmokePc), &plan.pc);
    vkCmdDispatch(cb, gx, gy, gz);
}
