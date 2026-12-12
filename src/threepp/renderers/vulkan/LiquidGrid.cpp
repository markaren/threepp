#include "LiquidGrid.hpp"

#include "VulkanContext.hpp"
#include "threepp/objects/ParticleField.hpp"
#include "threepp/renderers/vulkan/VulkanLog.hpp"

#include "threepp/renderers/vulkan/shaders/liquid_diverge.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_emit.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_extrapolate.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_g2p.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_grid.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_p2g.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_pressure.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_project.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_seed.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_solid.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_surface_resolve.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_surface_smooth.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_surface_splat.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_surface_band.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_sort.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_scan.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_white_count.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_white_spawn.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_white_update.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_ocean_free.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_ocean_mark.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_ocean_need.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_ocean_spawn.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_mc_count.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_mc_emit.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_blocks.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_mc_bubbles.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_mc_tail.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_bin.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_pressure_args.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_curvature.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_density_project.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_surface_redistance.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_surface_level.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_body.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_g2p.comp.bodies.spv.h"
#include "threepp/renderers/vulkan/shaders/liquid_push.comp.spv.h"

#include "threepp/extras/pointcloud/MarchingCubes.hpp"
#include "threepp/math/MathUtils.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace threepp;
using namespace threepp::vulkan;

namespace {

    constexpr std::uint32_t kParticleGroup = 256;// local_size_x of the particle passes
    constexpr std::int32_t  kBin           = 4;  // cells a block's side (kBin in liquid_common.glsl)
    constexpr VkDeviceSize  kParticleBytes = 5 * 16;
    constexpr std::uint32_t kSortEvery     = 24; // steps between sortings of the particles (LiquidGrid::sortParticles)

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

    constexpr VkAccessFlags2 kRW = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

    void computeBarrier(VkCommandBuffer cb) {
        barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kRW);
    }

    // Compute reads and writes before a transfer write (a fill or an update), and the transfer before the compute.
    void toTransfer(VkCommandBuffer cb) {
        barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                kRW | VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    }
    void fromTransfer(VkCommandBuffer cb) {
        barrier(cb, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kRW);
    }

    std::uint32_t groups(std::uint32_t n, std::uint32_t g) { return (n + g - 1u) / g; }

}// namespace

// ── LiquidPipelines ──────────────────────────────────────────────────────────

LiquidPipelines::LiquidPipelines(VulkanContext& ctx) : ctx_(ctx) {

    const VkDevice      d = ctx.device();
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.size       = sizeof(LiquidPc);
    VkPipelineLayoutCreateInfo plci{};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges    = &pcr;
    check(vkCreatePipelineLayout(d, &plci, nullptr, &layout), "vkCreatePipelineLayout(liquid)");

    const auto make = [&](const std::uint32_t* spv, size_t bytes, const char* name) {
        return createComputePipeline(d, ctx.pipelineCache(), layout, spv, bytes, name);
    };
    solid          = make(kLiquidSolidCompSpv, sizeof(kLiquidSolidCompSpv), "liquid_solid");
    seed           = make(kLiquidSeedCompSpv, sizeof(kLiquidSeedCompSpv), "liquid_seed");
    emit           = make(kLiquidEmitCompSpv, sizeof(kLiquidEmitCompSpv), "liquid_emit");
    p2g            = make(kLiquidP2gCompSpv, sizeof(kLiquidP2gCompSpv), "liquid_p2g");
    grid           = make(kLiquidGridCompSpv, sizeof(kLiquidGridCompSpv), "liquid_grid");
    diverge        = make(kLiquidDivergeCompSpv, sizeof(kLiquidDivergeCompSpv), "liquid_diverge");
    pressure       = make(kLiquidPressureCompSpv, sizeof(kLiquidPressureCompSpv), "liquid_pressure");
    project        = make(kLiquidProjectCompSpv, sizeof(kLiquidProjectCompSpv), "liquid_project");
    extrapolate    = make(kLiquidExtrapolateCompSpv, sizeof(kLiquidExtrapolateCompSpv), "liquid_extrapolate");
    g2p            = make(kLiquidG2pCompSpv, sizeof(kLiquidG2pCompSpv), "liquid_g2p");
    surfaceSplat   = make(kLiquidSurfaceSplatCompSpv, sizeof(kLiquidSurfaceSplatCompSpv), "liquid_surface_splat");
    surfaceBand    = make(kLiquidSurfaceBandCompSpv, sizeof(kLiquidSurfaceBandCompSpv), "liquid_surface_band");
    surfaceResolve = make(kLiquidSurfaceResolveCompSpv, sizeof(kLiquidSurfaceResolveCompSpv), "liquid_surface_resolve");
    surfaceSmooth  = make(kLiquidSurfaceSmoothCompSpv, sizeof(kLiquidSurfaceSmoothCompSpv), "liquid_surface_smooth");
    whiteCount     = make(kLiquidWhiteCountCompSpv, sizeof(kLiquidWhiteCountCompSpv), "liquid_white_count");
    scan           = make(kLiquidScanCompSpv, sizeof(kLiquidScanCompSpv), "liquid_scan");
    whiteSpawn     = make(kLiquidWhiteSpawnCompSpv, sizeof(kLiquidWhiteSpawnCompSpv), "liquid_white_spawn");
    whiteUpdate    = make(kLiquidWhiteUpdateCompSpv, sizeof(kLiquidWhiteUpdateCompSpv), "liquid_white_update");
    oceanMark      = make(kLiquidOceanMarkCompSpv, sizeof(kLiquidOceanMarkCompSpv), "liquid_ocean_mark");
    oceanFree      = make(kLiquidOceanFreeCompSpv, sizeof(kLiquidOceanFreeCompSpv), "liquid_ocean_free");
    oceanNeed      = make(kLiquidOceanNeedCompSpv, sizeof(kLiquidOceanNeedCompSpv), "liquid_ocean_need");
    oceanSpawn     = make(kLiquidOceanSpawnCompSpv, sizeof(kLiquidOceanSpawnCompSpv), "liquid_ocean_spawn");
    mcCount        = make(kLiquidMcCountCompSpv, sizeof(kLiquidMcCountCompSpv), "liquid_mc_count");
    mcEmit         = make(kLiquidMcEmitCompSpv, sizeof(kLiquidMcEmitCompSpv), "liquid_mc_emit");
    mcTail         = make(kLiquidMcTailCompSpv, sizeof(kLiquidMcTailCompSpv), "liquid_mc_tail");
    mcBubbles      = make(kLiquidMcBubblesCompSpv, sizeof(kLiquidMcBubblesCompSpv), "liquid_mc_bubbles");
    blocks         = make(kLiquidBlocksCompSpv, sizeof(kLiquidBlocksCompSpv), "liquid_blocks");
    bin            = make(kLiquidBinCompSpv, sizeof(kLiquidBinCompSpv), "liquid_bin");
    pressureArgs   = make(kLiquidPressureArgsCompSpv, sizeof(kLiquidPressureArgsCompSpv), "liquid_pressure_args");
    curvature      = make(kLiquidCurvatureCompSpv, sizeof(kLiquidCurvatureCompSpv), "liquid_curvature");
    densityProject = make(kLiquidDensityProjectCompSpv, sizeof(kLiquidDensityProjectCompSpv), "liquid_density_project");
    surfaceRedistance =
            make(kLiquidSurfaceRedistanceCompSpv, sizeof(kLiquidSurfaceRedistanceCompSpv), "liquid_surface_redistance");
    surfaceLevel = make(kLiquidSurfaceLevelCompSpv, sizeof(kLiquidSurfaceLevelCompSpv), "liquid_surface_level");
    body         = make(kLiquidBodyCompSpv, sizeof(kLiquidBodyCompSpv), "liquid_body");
    push         = make(kLiquidPushCompSpv, sizeof(kLiquidPushCompSpv), "liquid_push");
    g2pBodies    = make(kLiquidG2pBodiesCompSpv, sizeof(kLiquidG2pBodiesCompSpv), "liquid_g2p_bodies");
    sort         = make(kLiquidSortCompSpv, sizeof(kLiquidSortCompSpv), "liquid_sort");
}

LiquidPipelines::~LiquidPipelines() {
    const VkDevice d = ctx_.device();
    for (VkPipeline p : {solid, seed, emit, p2g, grid, diverge, pressure, project, extrapolate, g2p, surfaceSplat,
                         surfaceResolve, surfaceSmooth, whiteCount, scan, whiteSpawn, whiteUpdate, oceanMark, oceanFree,
                         oceanNeed, oceanSpawn, mcCount, mcEmit, mcTail, mcBubbles, bin, pressureArgs, curvature, densityProject,
                         surfaceRedistance, surfaceLevel, blocks, body, push, g2pBodies, surfaceBand, sort})
        if (p) vkDestroyPipeline(d, p, nullptr);
    if (layout) vkDestroyPipelineLayout(d, layout, nullptr);
}

// ── LiquidGrid ───────────────────────────────────────────────────────────────

std::unique_ptr<LiquidGrid> LiquidGrid::create(VulkanContext& ctx, const std::int32_t res[3], float cell,
                                               const float boxMin[3], std::uint32_t maxParticles,
                                               std::uint32_t whiteCapacity) {

    std::unique_ptr<LiquidGrid> g(new LiquidGrid(ctx));
    for (int a = 0; a < 3; ++a) {
        g->res_[a] = std::max(res[a], 1);
        g->box_[a] = boxMin[a];
    }
    g->cell_          = cell;
    g->maxParticles_  = std::max(maxParticles, 1u);
    g->whiteCapacity_ = std::max(whiteCapacity, 1u);

    const VkDeviceSize cells = VkDeviceSize(g->res_[0]) * g->res_[1] * g->res_[2];
    const VkDeviceSize faces = VkDeviceSize(g->res_[0] + 1) * (g->res_[1] + 1) * (g->res_[2] + 1);
    constexpr VkBufferUsageFlags kUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                          VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bool       ok = true;
    const auto mk = [&](Buffer& b, VkDeviceSize bytes) {
        b = createBuffer(ctx.allocator(), ctx.device(), bytes, kUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);
        ok = ok && b.handle != VK_NULL_HANDLE && b.address != 0;
    };
    mk(g->globals_, sizeof(LiquidGpuGlobals));
    for (Buffer& b : g->particles_) mk(b, VkDeviceSize(g->maxParticles_) * kParticleBytes);// two: sortParticles
    mk(g->accum_, faces * 32);
    mk(g->vel_[0], faces * 16);
    mk(g->vel_[1], faces * 16);
    mk(g->pressure_, cells * 4);
    mk(g->divergence_, cells * 4);
    mk(g->cells_, cells * 4);
    mk(g->solid_, cells * 16);
    mk(g->solidNode_, faces * 4);
    mk(g->surfAcc_, cells * 16);
    mk(g->surface_, cells * 4);
    mk(g->whiteState_, VkDeviceSize(g->whiteCapacity_) * 32);
    mk(g->whiteCount_, VkDeviceSize(g->maxParticles_) * 4);
    mk(g->whiteOffset_, VkDeviceSize(g->maxParticles_) * 4);
    mk(g->whiteBlocks_, (VkDeviceSize(g->maxParticles_) / 1024 + 8) * 4);
    mk(g->oceanHeights_, VkDeviceSize(kLiquidMaxOceanPoints) * 2 * 4);
    mk(g->freeList_, VkDeviceSize(g->maxParticles_) * 4);
    mk(g->deadBlocks_, (VkDeviceSize(g->maxParticles_) / 1024 + 8) * 4);
    mk(g->cellNeed_, cells * 4);
    mk(g->needOffset_, cells * 4);
    mk(g->needBlocks_, (cells / 1024 + 8) * 4);
    mk(g->bandStats_, 16);
    // The particles by block, and the pressure sweeps' lists (a uvec2 a cell, each colour's from its own end) and
    // their dispatches.
    for (int a = 0; a < 3; ++a) g->bins_[a] = std::uint32_t((g->res_[a] + kBin - 1) / kBin);
    g->bins_[3] = g->bins_[0] * g->bins_[1] * g->bins_[2];
    mk(g->binCount_, VkDeviceSize(g->bins_[3]) * 4);
    mk(g->binOffset_, VkDeviceSize(g->bins_[3]) * 4);
    mk(g->binBlocks_, (VkDeviceSize(g->bins_[3]) / 1024 + 8) * 4);
    mk(g->binRank_, VkDeviceSize(g->maxParticles_) * 8);
    mk(g->binSorted_, VkDeviceSize(g->maxParticles_) * 4);
    mk(g->pList_, cells * 2 * 32);
    mk(g->curvature_, cells * 4);
    mk(g->densityQ_, cells * 4);
    mk(g->densityRhs_, cells * 4);
    mk(g->columns_, VkDeviceSize(g->res_[0]) * VkDeviceSize(g->res_[2]) * 16);
    g->pArgs_ = createBuffer(ctx.allocator(), ctx.device(), 64, kUsage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                             VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);
    ok = ok && g->pArgs_.handle != VK_NULL_HANDLE && g->pArgs_.address != 0;
    // The active blocks (liquid_blocks.comp): 8 x 4 x 4 over the faces (the cells' and the cubes' blocks too).
    g->blocks_[0] = std::uint32_t((g->res_[0] + 1 + 7) / 8);
    g->blocks_[1] = std::uint32_t((g->res_[1] + 1 + 3) / 4);
    g->blocks_[2] = std::uint32_t((g->res_[2] + 1 + 3) / 4);
    g->blocks_[3] = g->blocks_[0] * g->blocks_[1] * g->blocks_[2];
    mk(g->blockFlags_, VkDeviceSize(g->blocks_[3]) * 4);
    mk(g->blockList_, VkDeviceSize(g->blocks_[3]) * 4);
    mk(g->resetList_, VkDeviceSize(g->blocks_[3]) * 4);
    mk(g->blockAir_, VkDeviceSize(g->blocks_[3]) * 4);
    mk(g->blockBand_, VkDeviceSize(g->blocks_[3]) * 4);
    mk(g->surfTmp_, cells * 4);
    mk(g->mcPhi_, cells * 4);
    g->blockArgs_ = createBuffer(ctx.allocator(), ctx.device(), 32, kUsage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                 VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);
    ok = ok && g->blockArgs_.handle != VK_NULL_HANDLE && g->blockArgs_.address != 0;
    if (!ok) return nullptr;// ~LiquidGrid frees what was made
    return g;
}

LiquidGrid::~LiquidGrid() {
    for (Buffer* b : {&globals_, &particles_[0], &particles_[1], &accum_, &vel_[0], &vel_[1], &pressure_, &divergence_, &cells_, &solid_, &solidNode_,
                      &surfAcc_, &surface_, &whiteState_, &whiteCount_, &whiteOffset_, &whiteBlocks_, &oceanHeights_,
                      &freeList_, &deadBlocks_, &cellNeed_, &needOffset_, &needBlocks_, &bandStats_, &mcTri_, &mcCount_,
                      &mcOffset_, &mcBlocks_, &meshRing_, &binCount_, &binOffset_, &binBlocks_, &binRank_, &binSorted_,
                      &pList_, &pArgs_, &curvature_, &densityQ_, &densityRhs_, &columns_, &blockFlags_, &blockList_,
                      &resetList_, &blockArgs_, &surfTmp_, &mcPhi_, &bodyPos_[0], &bodyPos_[1], &bodyTri_, &bodyKey_,
                      &bodyWind_, &bodyField_, &bodyPush_, &bodyState_, &bodyImpulse_, &blockAir_, &blockBand_})
        destroyBuffer(ctx_.allocator(), *b);
}

bool LiquidGrid::ensureBodies(std::size_t vertices, std::size_t triangles, std::size_t voxels) {
    if (bodyPos_[0].handle != VK_NULL_HANDLE) return true;
    if (bodiesFailed_) return false;
    bodyVertCap_ = std::max<std::size_t>(vertices * 2, 4096);
    bodyTriCap_  = std::max<std::size_t>(triangles * 2, 8192);
    bodyVoxCap_  = std::clamp<std::size_t>(voxels * 2, std::size_t(1) << 21, std::size_t(1) << 24);
    constexpr VkBufferUsageFlags kUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                          VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bool       ok = true;
    const auto mk = [&](Buffer& b, VkDeviceSize bytes) {
        b  = createBuffer(ctx_.allocator(), ctx_.device(), bytes, kUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);
        ok = ok && b.handle != VK_NULL_HANDLE && b.address != 0;
    };
    mk(bodyPos_[0], VkDeviceSize(bodyVertCap_) * 16);
    mk(bodyPos_[1], VkDeviceSize(bodyVertCap_) * 16);
    mk(bodyTri_, VkDeviceSize(bodyTriCap_) * 12);
    mk(bodyKey_, VkDeviceSize(bodyVoxCap_) * 4);
    mk(bodyWind_, VkDeviceSize(bodyVoxCap_) * 4);
    mk(bodyField_, VkDeviceSize(bodyVoxCap_) * 16);
    bodyPush_ = createBuffer(ctx_.allocator(), ctx_.device(), VkDeviceSize(kLiquidMaxBodies + 1) * 32,
                             kUsage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);
    ok = ok && bodyPush_.handle != VK_NULL_HANDLE && bodyPush_.address != 0;
    mk(bodyImpulse_, VkDeviceSize(kLiquidMaxBodies + 1) * 48);// liquid_impulse.glsl: 6 sums of two words a slot
    bodyState_ = createBuffer(ctx_.allocator(), ctx_.device(), VkDeviceSize(kLiquidMaxBodies) * 160,
                              kUsage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);
    ok = ok && bodyState_.handle != VK_NULL_HANDLE && bodyState_.address != 0;
    if (!ok) {
        for (Buffer* b : {&bodyPos_[0], &bodyPos_[1], &bodyTri_, &bodyKey_, &bodyWind_, &bodyField_, &bodyPush_,
                          &bodyState_, &bodyImpulse_})
            destroyBuffer(ctx_.allocator(), *b);
        bodiesFailed_ = true;
        THREEPP_LOGF(kLogParticles, Warn, "GridLiquid: the bodies' buffers (%zu vertices, %zu triangles, %zu voxels) "
                     "could not be made; the water feels no body", bodyVertCap_, bodyTriCap_, bodyVoxCap_);
        return false;
    }
    return true;
}

bool LiquidGrid::ensureMesh() {
    if (meshRing_.handle != VK_NULL_HANDLE) return true;
    const VkDeviceSize cubes = VkDeviceSize(res_[0] + 1) * (res_[1] + 1) * (res_[2] + 1);
    constexpr VkBufferUsageFlags kUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                          VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bool       ok = true;
    const auto mk = [&](Buffer& b, VkDeviceSize bytes) {
        b  = createBuffer(ctx_.allocator(), ctx_.device(), bytes, kUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);
        ok = ok && b.handle != VK_NULL_HANDLE && b.address != 0;
    };
    mk(mcTri_, 256 * 16 * sizeof(std::int32_t));
    mk(mcCount_, cubes * 4);
    mk(mcOffset_, cubes * 4);
    mk(mcBlocks_, (cubes / 1024 + 8) * 4);
    // The counts back to the host: mapped, one uint a frame slot.
    meshRing_ = createBuffer(ctx_.allocator(), ctx_.device(), 64, kUsage, VMA_MEMORY_USAGE_AUTO,
                             VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    if (meshRing_.handle != VK_NULL_HANDLE) {
        VmaAllocationInfo info{};
        vmaGetAllocationInfo(ctx_.allocator(), meshRing_.alloc, &info);
        meshRingPtr_ = static_cast<std::uint32_t*>(info.pMappedData);
    }
    if (!ok || !meshRingPtr_ || meshRing_.address == 0) {
        for (Buffer* b : {&mcTri_, &mcCount_, &mcOffset_, &mcBlocks_, &meshRing_}) destroyBuffer(ctx_.allocator(), *b);
        meshRingPtr_ = nullptr;
        return false;
    }
    std::memset(meshRingPtr_, 0, 64);
    flushHostWrites(ctx_.allocator(), meshRing_.alloc, 0, 64);
    mcTriUploaded_ = false;
    return true;
}

std::uint32_t LiquidGrid::meshTriangles(std::uint32_t slot) const {
    if (!meshRingPtr_ || slot >= 16) return 0;
    invalidateHostReads(ctx_.allocator(), meshRing_.alloc, 0, 64);
    return meshRingPtr_[slot];
}

bool LiquidGrid::planMesh(LiquidPlan& plan, std::uint64_t vertices, std::uint64_t normals, std::uint32_t capacity,
                          std::uint32_t slot) {
    if (vertices == 0 || normals == 0 || capacity == 0 || slot >= 16 || !ensureMesh()) return false;
    const bool unknown = !meshOnLast_ || vertices != meshVertices_ || capacity != meshCapacity_;
    plan.mesh          = {true, vertices, normals, capacity, slot};
    LiquidGpuGlobals& G = plan.globals;
    G.mcTri    = mcTri_.address;
    G.mcCount  = mcCount_.address;
    G.mcOffset = mcOffset_.address;
    G.mcBlocks = mcBlocks_.address;
    G.meshVtx  = vertices;
    G.meshNrm  = normals;
    G.meshRing = meshRing_.address;
    G.mesh[0]  = capacity;
    G.mesh[1]  = unknown ? 1u : 0u;
    G.mesh[2]  = slot;
    G.mesh[3]  = 0;
    return true;
}

void LiquidGrid::meshSurface(VkCommandBuffer cb, const LiquidPipelines& pl, const LiquidPlan& plan,
                             std::uint32_t count) {

    LiquidPc pc{};
    pc.globals      = globals_.address;
    const auto bind = [&](VkPipeline p) { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p); };
    const auto push = [&] { vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc); };
    const std::uint32_t qx = groups(std::uint32_t(res_[0]) + 1u, 8), qy = groups(std::uint32_t(res_[1]) + 1u, 4),
                        qz = groups(std::uint32_t(res_[2]) + 1u, 4);
    const std::uint32_t cubes = std::uint32_t(res_[0] + 1) * std::uint32_t(res_[1] + 1) * std::uint32_t(res_[2] + 1);
    if (count > 0) {
        // The distance the cubes cut at each cell, once (mcPhi; every cube reads eight corners and their gradients,
        // and near a solid each is the solid's distance and normal); then each cube's triangles, their scan (each
        // cube's first, the total in mcBlocks[2]), the triangles.
        bind(pl.mcCount);
        pc.n = 1;
        push();
        gridDispatch(cb, qx, qy, qz);
        computeBarrier(cb);
        pc.n = 0;
        push();
        gridDispatch(cb, qx, qy, qz);
        computeBarrier(cb);
        LiquidPc sp{};
        sp.globals = globals_.address;
        sp.a0      = mcCount_.address;
        sp.a1      = mcOffset_.address;
        sp.a2      = mcBlocks_.address;
        sp.count   = cubes;
        bind(pl.scan);
        vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
        vkCmdDispatch(cb, groups(cubes, 1024), 1, 1);
        computeBarrier(cb);
        sp.parity = 1;
        vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
        vkCmdDispatch(cb, 1, 1, 1);
        computeBarrier(cb);
        bind(pl.mcEmit);
        push();
        gridDispatch(cb, qx, qy, qz);
        computeBarrier(cb);
        // The whitewater's bubbles as spheres of air in the mesh (Whitewater::bubblesInSurface), after the cubes'.
        if (plan.white && plan.globals.white[4][2] > 0.5f) {
            bind(pl.mcBubbles);
            push();
            vkCmdDispatch(cb, groups(whiteCapacity_, 64), 1, 1);
            computeBarrier(cb);
        }
    } else {
        // No water: no triangles (the last frame's end, the fourth word, is kept for the tail).
        toTransfer(cb);
        vkCmdFillBuffer(cb, mcBlocks_.handle, 0, 12, 0u);
        fromTransfer(cb);
    }
    // What the mesh holds past the made triangles to nothing, the count into the host's ring (thread 0: at least one
    // group runs), and this frame's end kept for the next.
    bind(pl.mcTail);
    push();
    vkCmdDispatch(cb, groups(plan.mesh.capacity, kParticleGroup), 1, 1);
    computeBarrier(cb);
    pc.n = 1;
    push();
    vkCmdDispatch(cb, 1, 1, 1);
    barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
}

void LiquidGrid::sortParticles(VkCommandBuffer cb, const LiquidPipelines& pl, std::uint32_t count) {

    const Buffer& to = particles_[1 - particlesAt_];
    LiquidPc      pc{};
    pc.globals = globals_.address;
    pc.a0      = to.address;
    pc.count   = count;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl.sort);
    vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, bins_[0], bins_[1], bins_[2]);// each block's slots in order
    computeBarrier(cb);
    pc.parity = 1;
    vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, groups(count, kParticleGroup), 1, 1);
    computeBarrier(cb);
    // The water is in the other buffer now: every pass from here on reads that one.
    particlesAt_ = 1 - particlesAt_;
    toTransfer(cb);
    vkCmdUpdateBuffer(cb, globals_.handle, offsetof(LiquidGpuGlobals, particles), sizeof(to.address), &to.address);
    fromTransfer(cb);
}

void LiquidGrid::binParticles(VkCommandBuffer cb, const LiquidPipelines& pl, std::uint32_t count) {

    LiquidPc pc{};
    pc.globals = globals_.address;
    pc.count   = count;
    // Each live particle's place in its block, the blocks' counts scanned into their starts, the slots listed.
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl.bin);
    vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, groups(count, kParticleGroup), 1, 1);
    computeBarrier(cb);
    LiquidPc sp{};
    sp.globals = globals_.address;
    sp.a0      = binCount_.address;
    sp.a1      = binOffset_.address;
    sp.a2      = binBlocks_.address;
    sp.count   = bins_[3];
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl.scan);
    vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
    vkCmdDispatch(cb, groups(bins_[3], 1024), 1, 1);
    computeBarrier(cb);
    sp.parity = 1;
    vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
    vkCmdDispatch(cb, 1, 1, 1);
    computeBarrier(cb);
    pc.parity = 1;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl.bin);
    vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, groups(count, kParticleGroup), 1, 1);
    computeBarrier(cb);
    if (sparse_) listBlocks(cb, pl);
}

void LiquidGrid::listBlocks(VkCommandBuffer cb, const LiquidPipelines& pl) {

    // The two lists' counts start at none (blockArgs [3] and [7]); the listing counts them up, then their dispatches are
    // laid out two-dimensional (at most 32768 workgroups wide: some devices take no more than 65535 in one dimension).
    toTransfer(cb);
    const std::uint32_t args[8] = {0u, 1u, 1u, 0u, 0u, 1u, 1u, 0u};
    vkCmdUpdateBuffer(cb, blockArgs_.handle, 0, sizeof(args), args);
    fromTransfer(cb);
    LiquidPc pc{};
    pc.globals      = globals_.address;
    const auto push = [&] { vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc); };
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl.blocks);
    pc.n = 0;
    push();
    vkCmdDispatch(cb, groups(blocks_[3], 128), 1, 1);
    computeBarrier(cb);
    pc.n = 3;// the counts into the dispatches
    push();
    vkCmdDispatch(cb, 1, 1, 1);
    barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | kRW);
    pc.n = 1;// the ones that left the list, back to air
    push();
    vkCmdDispatchIndirect(cb, blockArgs_.handle, 16);
    computeBarrier(cb);
    pc.n = 2;// the listed ones' sums
    push();
    vkCmdDispatchIndirect(cb, blockArgs_.handle, 0);
    computeBarrier(cb);
}

void LiquidGrid::gridDispatch(VkCommandBuffer cb, std::uint32_t x, std::uint32_t y, std::uint32_t z) const {
    if (sparse_) vkCmdDispatchIndirect(cb, blockArgs_.handle, 0);
    else vkCmdDispatch(cb, x, y, z);
}

void LiquidGrid::buildBodies(VkCommandBuffer cb, const LiquidPipelines& pl, const LiquidPlan& plan, float stepT,
                             bool withFree) {
    const LiquidGpuGlobals& G  = plan.globals;
    const auto              nb = static_cast<std::uint32_t>(G.head3[0]);
    if (nb == 0) return;
    LiquidPc pc{};
    pc.globals = globals_.address;
    std::memcpy(&pc.stepT, &stepT, sizeof(float));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl.body);
    // Workgroups in rows of at most 65535 (liquid_body.comp's flatId and its triangle's index).
    const auto rows = [&](std::uint32_t n) {
        const std::uint32_t x = std::min<std::uint32_t>(n, 65535u);
        vkCmdDispatch(cb, std::max(x, 1u), (n + 65534u) / 65535u, 1);
    };
    // Cleared, then the triangles' band and crossings, then the columns resolved: each pass for every body.
    for (std::uint32_t pass = 0; pass < 3; ++pass) {
        for (std::uint32_t i = 0; i < nb; ++i) {
            const auto& b = G.body[i];
            if (!withFree && (b.rigid[0] > 0.f || b.spin[3] > 0.5f)) continue;// in its own frame: built once a frame
            const std::uint32_t voxels = std::uint32_t(b.n[0]) * std::uint32_t(b.n[1]) * std::uint32_t(b.n[2]);
            const std::uint32_t columns = std::uint32_t(b.n[0]) * std::uint32_t(b.n[2]);
            pc.parity = i;
            pc.n      = pass;
            vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            if (pass == 1) rows(b.mesh[3]);// a workgroup a triangle
            else rows(groups(pass == 0 ? voxels : columns, 64));
        }
        computeBarrier(cb);
    }
}

void LiquidGrid::pushOfWater(VkCommandBuffer cb, const LiquidPipelines& pl, const LiquidPlan& plan) {
    const LiquidGpuGlobals& G  = plan.globals;
    const auto              nb = static_cast<std::uint32_t>(G.head3[0]);
    if (nb == 0 || bodyPush_.handle == VK_NULL_HANDLE) return;
    LiquidPc pc{};
    pc.globals = globals_.address;
    pc.a0      = bodyImpulse_.address;
    pc.a1      = bodyPush_.address;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl.body);
    // The step's sums into the frame's: a body's each, and past them everything else's (the walls and other solids).
    pc.n = 3;
    for (std::uint32_t i = 0; i <= nb; ++i) {
        pc.parity = i < nb ? i : kLiquidMaxBodies;
        vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, 1, 1, 1);
    }
    computeBarrier(cb);
    // The bodies the water moves, moved over the step by their push (pass 4).
    pc.n = 4;
    for (std::uint32_t i = 0; i < nb; ++i) {
        if (!(G.body[i].rigid[0] > 0.f)) continue;
        pc.parity = i;
        vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, 1, 1, 1);
        computeBarrier(cb);
    }
}

void LiquidGrid::makeSurface(VkCommandBuffer cb, const LiquidPipelines& pl, const LiquidPlan& plan, std::uint32_t count,
                             bool curvature) {

    LiquidPc pc{};
    pc.globals          = globals_.address;
    pc.count            = count;
    const auto bind     = [&](VkPipeline p) { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p); };
    const auto push     = [&] { vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc); };
    const std::uint32_t cx = groups(res_[0], 8), cy = groups(res_[1], 4), cz = groups(res_[2], 4);
    // The step's surface (curvature) only near the air, where the solve reads it (liquid_surface_band.comp); the
    // frame's everywhere.
    if (curvature) {
        bind(pl.surfaceBand);
        push();
        vkCmdDispatch(cb, groups(blocks_[3], 64), 1, 1);
        computeBarrier(cb);
    }
    pc.parity = curvature ? 1u : 0u;
    // The cells round a block a particle's kernel reaches: R past its cell's centre, half a cell from its edge.
    pc.n = std::min(static_cast<std::uint32_t>(std::ceil(plan.globals.misc[2] + 0.5f)), 4u);
    bind(pl.surfaceSplat);
    push();
    vkCmdDispatch(cb, bins_[0], bins_[1], bins_[2]);
    computeBarrier(cb);
    pc.n = 0;
    bind(pl.surfaceResolve);
    push();
    gridDispatch(cb, cx, cy, cz);
    computeBarrier(cb);
    pc.parity = 0;
    // Made a distance on both sides (liquid_surface_redistance.comp): surface -> scratch, then three rounds (a layer of
    // cells each, past the band the smoothing touches) ending in the surface.
    const auto redistance = [&] {
        bind(pl.surfaceRedistance);
        for (std::uint32_t i = 0; i < 4; ++i) {
            pc.n      = i == 0 ? 0u : 1u;
            pc.parity = i & 1u ? 0u : 1u;
            push();
            gridDispatch(cb, cx, cy, cz);
            computeBarrier(cb);
        }
        pc.n = 0;
    };
    redistance();
    // The smoothing, in pairs: surface -> scratch -> surface. The step's surface (the solve's free surface and its
    // curvature) takes two rounds: more are for the drawn surface's still water (surfaceSmoothing), and its bumps are
    // the solve's to pull flat. The capillary step (LiquidGrid::plan) counts on the two: they damp the grid's shortest
    // wave, which sets it.
    bind(pl.surfaceSmooth);
    const std::uint32_t rounds = curvature ? std::min(plan.smoothing, 2u) : plan.smoothing;
    for (std::uint32_t i = 0; i < rounds; ++i) {
        pc.parity = i & 1u;
        push();
        gridDispatch(cb, cx, cy, cz);
        computeBarrier(cb);
    }
    // The drawn surface made a distance again: the smoothing closes a pocket of a cell or two the particles leave in
    // the water (fewer of them there for a moment) but leaves the water round it reading shallow, a cell from a surface
    // that is no longer there, and two readers drew that as air. The mesh closes the water against a wall a share of
    // a cell from the wall's cell by its distance, so shallow water stood off the glass and the floor in patches that
    // never cleared; and against a solid the water is read a cell and a half out (mcPhiOf), where shallow water and the
    // solid's cut together rounded up past zero, a pocket of air on a fish's belly. The surface the smoothing left
    // stays where it is (a cell beside it takes its distance to the crossings the smoothing put there); only the water
    // and the air away from it are measured again. The step's surface only feeds the solve at the surface, so it is
    // left as smoothed.
    if (!curvature && rounds > 0) redistance();
    // Still water levelled at the particles' grain (liquid_surface_level.comp), in a box closed to the sea: its
    // columns' heights, the levelled ones, the distance toward them. The frame's surface only: the step's is where the
    // pressure solve puts the free surface (surfaceTheta), and its bumps are for the solve to pull flat, not to be
    // hidden from it.
    if (!plan.ocean && !curvature) {
        const std::uint32_t columns = static_cast<std::uint32_t>(res_[0] * res_[2]);
        pc.a0                       = columns_.address;
        bind(pl.surfaceLevel);
        for (std::uint32_t mode = 0; mode < 3; ++mode) {
            pc.n = mode;
            push();
            if (mode < 2) vkCmdDispatch(cb, groups(columns, 128), 1, 1);
            else gridDispatch(cb, cx, cy, cz);
            computeBarrier(cb);
        }
        pc.n  = 0;
        pc.a0 = 0;
    }
    if (curvature) {
        pc.parity = 0;
        bind(pl.curvature);
        push();
        gridDispatch(cb, cx, cy, cz);
        computeBarrier(cb);
    }
}

LiquidPlan LiquidGrid::plan(const ParticleField& field, std::uint64_t fieldPos, std::uint64_t fieldPrev) {

    const auto& gl = field.gridLiquid();
    LiquidPlan  out;

    // ── the clock (GridSmoke's) ─────────────────────────────────────────────
    // With surface tension the step stays under the capillary waves' limit for these cells, sqrt(rho h^3 / (2 pi
    // sigma)) (Brackbill et al. 1992), rho the water's (no air is solved): at 1.5 mm cells 2.7 ms, at 1.5 cm 85 ms
    // (stepDt rules). The jump's pull is sigma kappa over a whole cell (airPressure), as the limit has it. The limit is
    // the grid's shortest wave's (two cells), and the curvature is the step's surface's after its smoothing rounds
    // (makeSurface): a round takes that wave to two thirds, so its curvature to (2/3)^rounds, its capillary frequency
    // to (2/3)^(rounds / 2), and the step that holds it stable to (3/2)^(rounds / 2) times the limit: 1.5 for the
    // step's two rounds. Stable that far, the glass's pour at 1.5 mm cells (8 steps a frame at 30 fps for 13) read
    // thicker; the step is held to 1.2 times the limit (10 steps a frame).
    const float         sigma      = std::isfinite(gl.surfaceTension) ? std::max(gl.surfaceTension, 0.f) : 0.f;
    const std::uint32_t stepRounds = std::min(2u * ((std::min(gl.surfaceSmoothing, 16u) + 1u) / 2u), 2u);
    float               dt         = std::max(gl.stepDt, 1e-5f);
    if (sigma > 0.f)
        dt = std::min(dt, (stepRounds >= 2u ? 1.2f : 1.f) *
                                  std::sqrt(1000.f * cell_ * cell_ * cell_ / (2.f * math::PI * sigma)));
    // A body that turns (Body::angularVelocity) holds the step to one in which its fastest point, the farthest from its
    // axis, moves a cell: its distance is built where it stands each step, and a blade that went further would pass
    // the water in front of it instead of pushing it.
    for (std::size_t i = 0, used = 0; i < gl.bodies.size() && used < kLiquidMaxBodies; ++i) {
        const auto& b = gl.bodies[i];
        if (b.positions.empty() || b.indices.size() < 3) continue;
        ++used;
        if (b.mass > 0.f) continue;// the water's to move: its turn is the solver's
        const float w = b.angularVelocity.length();
        if (!(w > 0.f) || !std::isfinite(w)) continue;
        const Vector3 ax    = b.angularVelocity.clone().divideScalar(w);
        float         reach = 0.f;
        for (const auto& p : b.positions) {
            const Vector3 r = p - b.pivot;
            reach           = std::max(reach, (r - ax * r.dot(ax)).length());
        }
        if (reach > 0.f) dt = std::min(dt, std::max(cell_ / (w * reach), 1e-5f));
    }
    if (!std::isfinite(gl.time)) {
        // A clock that is not a number runs no steps.
    } else if (!clockStarted_ || field.gridLiquidResets() != seenResets_) {
        clockStarted_ = true;
        seenResets_   = field.gridLiquidResets();
        lastTime_     = gl.time;
        out.reset     = true;
    } else {
        const double owed = (gl.time - lastTime_) / static_cast<double>(dt);
        if (owed < 0.0) {
            lastTime_ = gl.time;
            out.reset = true;
        } else {
            const auto whole = static_cast<std::uint32_t>(std::min(owed, 1.0e6));
            // The cap counts steps of stepDt: the capillary limit's shorter steps fit as many more under it.
            const auto per   = static_cast<std::uint32_t>(std::ceil(std::max(gl.stepDt, dt) / dt - 1e-4f));
            out.steps        = std::min(whole, std::max(gl.maxStepsPerFrame, 1u) * std::max(per, 1u));
            lastTime_ += static_cast<double>(out.steps) * dt;
            if (whole > out.steps) lastTime_ = gl.time;// beyond the cap the water runs slow
        }
    }
    if (!ready_) out.reset = true;
    // The sweeps a step of stepDt takes; a step the capillary limit shortens takes as many in proportion: the solve
    // starts from the last step's pressure, so a shorter step leaves it less to make up (the glass at 1.5 mm cells: 39
    // sweeps a 2.7 ms step for 60; with 27 at 1.9 ms its pour came out the same, its top as level).
    out.iterations = static_cast<std::uint32_t>(
            std::lround(std::clamp(float(gl.pressureIterations) * dt / std::max(gl.stepDt, 1e-5f), 1.f, 1000.f)));
    out.extrapolation = 3;
    out.smoothing     = 2u * ((std::min(gl.surfaceSmoothing, 16u) + 1u) / 2u);

    // ── the globals ─────────────────────────────────────────────────────────
    LiquidGpuGlobals& G = out.globals;
    for (int a = 0; a < 3; ++a) {
        G.res[a] = res_[a];
        G.box[a] = box_[a];
    }
    G.box[3]  = cell_;
    G.phys[0] = gl.gravity.x;
    G.phys[1] = gl.gravity.y;
    G.phys[2] = gl.gravity.z;
    G.phys[3] = dt;
    G.misc[0] = std::max(gl.maxSpeed, 0.1f);
    G.misc[1] = std::clamp(gl.overRelaxation, 0.1f, 1.98f);
    G.misc[2] = std::clamp(gl.surfaceRadius, 0.75f, 3.f);
    G.misc[3] = std::clamp(gl.particleRadius, 0.f, G.misc[2]);
    // densityCorrection is the share of a cell's excess density a step of 1/240 s moves the particles to undo; a
    // shorter step undoes as much a second.
    G.corr[0] = 1.f - std::pow(1.f - std::clamp(gl.densityCorrection, 0.f, 1.f), dt * 240.f);
    // GridLiquid::damping: the share of each velocity a step keeps.
    G.corr[1] = std::isfinite(gl.damping) ? std::exp(-std::max(gl.damping, 0.f) * dt) : 1.f;
    // The whitewater (shaders/liquid_white_*.comp).
    const auto& ww = gl.whitewater;
    const auto  nonneg = [](float v) { return std::isfinite(v) ? std::max(v, 0.f) : 0.f; };
    frameDt_         = static_cast<float>(out.steps) * dt;
    const float w[5][4] = {
            {nonneg(ww.trappedAir), nonneg(ww.waveCrest), static_cast<float>(std::min(ww.maxPerParticle, 64u)),
             static_cast<float>(whiteCapacity_)},
            {nonneg(ww.vorticityMin), nonneg(ww.vorticityMax), nonneg(ww.curvatureMin), nonneg(ww.curvatureMax)},
            {nonneg(ww.speedMin), nonneg(ww.speedMax), std::max(nonneg(ww.foamLifetime), 1e-3f), frameDt_},
            {nonneg(ww.sprayRadius), nonneg(ww.foamRadius), nonneg(ww.bubbleRadius), nonneg(ww.bubbleBuoyancy)},
            {nonneg(ww.bubbleDrag), nonneg(ww.sprayDrag), ww.bubblesInSurface ? 1.f : 0.f, 0.f}};
    std::memcpy(G.white, w, sizeof(w));
    // An air stone: its bubbles a second shared among the water particles in its ball (8 a cell).
    {
        const auto& bb  = ww.bubbler;
        const float br  = std::max(nonneg(bb.radius), 0.25f * cell_);
        const float per = nonneg(bb.rate) * cell_ * cell_ * cell_ / (8.f * (4.f / 3.f) * math::PI * br * br * br);
        const float b[2][4] = {{bb.position.x, bb.position.y, bb.position.z, br}, {per, 0.f, 0.f, 0.f}};
        std::memcpy(G.bubbler, b, sizeof(b));
    }
    G.whiteState  = whiteState_.address;
    G.whiteCount  = whiteCount_.address;
    G.whiteOffset = whiteOffset_.address;
    G.whiteBlocks = whiteBlocks_.address;
    G.fieldPos    = fieldPos;
    G.fieldPrev   = fieldPrev;
    out.white       = ww.enabled && whiteCapacity_ > 1 && fieldPos != 0 && fieldPrev != 0;
    out.whiteSerial = whiteSerial_++;
    G.oceanHeights  = oceanHeights_.address;
    G.freeList      = freeList_.address;
    G.deadBlocks    = deadBlocks_.address;
    G.cellNeed      = cellNeed_.address;
    G.needOffset    = needOffset_.address;
    G.needBlocks    = needBlocks_.address;
    G.bandStats     = bandStats_.address;

    // ── the sea (GridLiquid::Ocean) ─────────────────────────────────────────
    // Open sides need a surface to be the sea's: without a whole grid of heights the box stays a closed tank.
    const auto&       oc     = gl.ocean;
    const std::size_t points = std::size_t(oc.gx) * oc.gz;
    out.ocean = (oc.openSides & 31u) != 0u && oc.gx >= 2 && oc.gz >= 2 && points <= kLiquidMaxOceanPoints &&
                oc.height.size() >= points;
    if (out.ocean) {
        const float dlen = std::sqrt(oc.dirX * oc.dirX + oc.dirZ * oc.dirZ);
        const float o[4][4] = {
                {static_cast<float>(oc.openSides & 31u), std::max(nonneg(oc.band), 1.f), oc.stillLevel, nonneg(oc.wavenumber)},
                {dlen > 1e-6f ? oc.dirX / dlen : 1.f, dlen > 1e-6f ? oc.dirZ / dlen : 0.f, nonneg(oc.omega), frameDt_},
                {oc.current.x, oc.current.y, oc.current.z, 0.f},
                {static_cast<float>(oc.gx), static_cast<float>(oc.gz), 0.f, 0.f}};
        std::memcpy(G.ocean, o, sizeof(o));
        // Now, and the frame before (the same on the first frame, or when the grid changed size).
        out.oceanHeights.resize(points * 2);
        std::copy(oc.height.begin(), oc.height.begin() + static_cast<std::ptrdiff_t>(points), out.oceanHeights.begin());
        const bool before = lastHeights_.size() == points && !out.reset;
        std::copy(before ? lastHeights_.begin() : oc.height.begin(),
                  before ? lastHeights_.end() : oc.height.begin() + static_cast<std::ptrdiff_t>(points),
                  out.oceanHeights.begin() + static_cast<std::ptrdiff_t>(points));
        lastHeights_.assign(oc.height.begin(), oc.height.begin() + static_cast<std::ptrdiff_t>(points));
    }
    G.particles  = particles_[particlesAt_].address;
    G.accum      = accum_.address;
    G.vel0       = vel_[0].address;
    G.vel1       = vel_[1].address;
    G.pressure   = pressure_.address;
    G.divergence = divergence_.address;
    G.cells      = cells_.address;
    G.solid      = solid_.address;
    G.solidNode  = solidNode_.address;
    G.surfAcc    = surfAcc_.address;
    G.surface    = surface_.address;
    G.binCount   = binCount_.address;
    G.binOffset  = binOffset_.address;
    G.binBlocks  = binBlocks_.address;
    G.binRank    = binRank_.address;
    G.binSorted  = binSorted_.address;
    G.pList      = pList_.address;
    G.pArgs      = pArgs_.address;
    G.curvature  = curvature_.address;
    G.densityQ   = densityQ_.address;
    G.densityRhs = densityRhs_.address;
    G.blockFlags = blockFlags_.address;
    G.blockList  = blockList_.address;
    G.resetList  = resetList_.address;
    G.blockArgs  = blockArgs_.address;
    G.surfTmp    = surfTmp_.address;
    G.mcPhiCache = mcPhi_.address;
    G.blockAir   = blockAir_.address;
    G.blockBand  = blockBand_.address;
    // With a sea round the box (open sides) the water fills it, and its band's passes take the whole grid.
    out.sparse  = !out.ocean;
    G.blocks[0] = blocks_[0];
    G.blocks[1] = blocks_[1];
    G.blocks[2] = blocks_[2];
    G.blocks[3] = out.sparse ? 1u : 0u;
    std::memcpy(G.bins, bins_, sizeof(bins_));
    G.head2[1] = sigma / 1000.f;// over the water's density
    // The vessels: their profiles' points packed in order, as many vessels as fit. A vessel moved or turned since the
    // last frame that stepped is carried from that pose to this one through this frame's steps, at the speed and the
    // turn rate that takes (liquid_common.glsl's vesselLocal: each step's pose between the two), and its wall carries
    // the water at that speed. Set back from the end at the end's own rate instead, a frame whose rate had changed
    // began its steps with the wall millimetres from where the last frame's left it, through the water against it.
    std::uint32_t      nv = 0, used = 0;
    std::vector<float> poses;
    for (const auto& v : gl.vessels) {
        const auto n = static_cast<std::uint32_t>(v.profile.size());
        if (nv == kLiquidMaxVessels || n == 0 || used + n > kLiquidMaxVesselPoints) break;
        const float half = std::max(v.thickness, 1e-4f) * 0.5f;
        float       rMax = 0.f, yMin = 1e9f, yMax = -1e9f;
        for (std::uint32_t k = 0; k < n; ++k) {
            const Vector2& q = v.profile[k];
            G.vesselPts[(used + k) / 2][((used + k) & 1u) * 2]     = std::max(q.x, 0.f);
            G.vesselPts[(used + k) / 2][((used + k) & 1u) * 2 + 1] = q.y;
            rMax = std::max(rMax, q.x);
            yMin = std::min(yMin, q.y);
            yMax = std::max(yMax, q.y);
        }
        const float pose[7] = {v.position.x,      v.position.y,      v.position.z,     v.quaternion[0],
                               v.quaternion[1],   v.quaternion[2],   v.quaternion[3]};
        float       move[3] = {0.f, 0.f, 0.f}, turn[3] = {0.f, 0.f, 0.f};
        if (!out.reset && frameDt_ > 0.f && lastVessels_.size() >= 7u * (nv + 1u)) {
            const float* was = &lastVessels_[7u * nv];
            for (int a = 0; a < 3; ++a) move[a] = (pose[a] - was[a]) / frameDt_;
            // The turn since: this pose's quaternion times the last's inverse, as an angle about an axis.
            Quaternion d;
            d.multiplyQuaternions(v.quaternion, Quaternion(was[3], was[4], was[5], was[6]).conjugate());
            const float sg = d[3] < 0.f ? -1.f : 1.f;// the short way round
            const float s  = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            if (s > 1e-9f) {
                const float rate = 2.f * std::atan2(s, sg * d[3]) / frameDt_;
                for (int a = 0; a < 3; ++a) turn[a] = sg * d[a] / s * rate;
            }
        }
        poses.insert(poses.end(), pose, pose + 7);
        auto&       g      = G.vessel[nv];
        const float pos[4] = {pose[0], pose[1], pose[2], half}, vel[4] = {move[0], move[1], move[2], static_cast<float>(used)},
                    info[4] = {static_cast<float>(n), rMax + half, yMin - half, yMax + half},
                    rot[4] = {pose[3], pose[4], pose[5], pose[6]}, spin[4] = {turn[0], turn[1], turn[2], 0.f};
        std::memcpy(g.pos, pos, sizeof(pos));
        std::memcpy(g.vel, vel, sizeof(vel));
        std::memcpy(g.info, info, sizeof(info));
        std::memcpy(g.rot, rot, sizeof(rot));
        std::memcpy(g.spin, spin, sizeof(spin));
        used += n;
        ++nv;
    }
    G.head2[0] = static_cast<float>(nv);
    if (out.reset || out.steps > 0) lastVessels_ = std::move(poses);// a frame with no step leaves its move to the next
    if (!warnedVessels_ && nv < gl.vessels.size()) {
        warnedVessels_ = true;
        THREEPP_LOGF(kLogParticles, Warn, "GridLiquid: only the first %u vessels (%u profile points in all) are used",
                     nv, used);
    }

    // ── the bodies (GridLiquid::Body) ───────────────────────────────────────
    // Built on a frame that steps (and on a reset, for the fills' seeding); a frame with no step keeps the lattices
    // the last one built, and its globals say what they hold. A lattice spans its body over the frame's move, out by
    // the band and a voxel, in voxels half a cell across (coarser when they would not fit), its minimum on a multiple
    // of its voxel from the grid's, so a body standing still has the same distance every frame.
    {
        auto&                                               Bp       = out.bodies;
        const bool                                          stepping = out.reset || out.steps > 0;
        std::vector<const ParticleField::GridLiquid::Body*> use;
        std::size_t                                         verts = 0, tris = 0;
        for (const auto& b : gl.bodies) {
            if (use.size() == kLiquidMaxBodies) break;
            const std::size_t nt = b.indices.size() / 3;
            if (b.positions.empty() || nt == 0 || nt > kLiquidMaxBodyTriangles) continue;
            const auto nVerts = static_cast<std::uint32_t>(b.positions.size());
            if (std::any_of(b.indices.begin(), b.indices.begin() + static_cast<std::ptrdiff_t>(nt * 3),
                            [&](std::uint32_t i) { return i >= nVerts; }))
                continue;
            use.push_back(&b);
            verts += b.positions.size();
            tris += nt;
        }
        // The body each one rides on (Body::carrier): one in the list that the water moves, for one it does not; or -1.
        const auto carriers = [&] {
            std::vector<int> of(use.size(), -1);
            for (std::size_t i = 0; i < use.size(); ++i) {
                const int c = use[i]->carrier;
                if (c < 0 || use[i]->mass > 0.f || static_cast<std::size_t>(c) >= gl.bodies.size()) continue;
                for (std::size_t j = 0; j < use.size(); ++j)
                    if (use[j] == &gl.bodies[static_cast<std::size_t>(c)] && use[j]->mass > 0.f) of[i] = static_cast<int>(j);
            }
            return of;
        };
        std::vector<int> carrierOf = carriers();
        const float band = 3.f * cell_;// the distance's reach: as far as the solids' readers look (the curvature's 3 cells)
        float       vox  = 0.5f * cell_;
        // Each body's bounds over the frame's move (its vertices now and as the last frame that stepped left them).
        std::vector<float>       now;
        std::vector<std::size_t> counts;
        // A body the water moves gives its vertices round its centre of mass (its own frame).
        const auto waterMoves = [](const ParticleField::GridLiquid::Body& b) { return b.mass > 0.f && std::isfinite(b.mass); };
        for (const auto* b : use) {
            counts.push_back(b->positions.size());
            const Vector3 o = waterMoves(*b) ? b->pivot : Vector3();
            for (const auto& p : b->positions) now.insert(now.end(), {p.x - o.x, p.y - o.y, p.z - o.z, 0.f});
        }
        const bool still = out.reset || counts != lastBodyCounts_ || lastBodyPos_.size() != now.size() || frameDt_ <= 0.f;
        struct Span {
            float lo[3], hi[3], mean[3], spin[3];
            bool  moved, posed;
        };
        std::vector<Span> spans(use.size());
        for (std::size_t i = 0, v = 0; i < use.size(); ++i) {
            Span& s = spans[i];
            for (int a = 0; a < 3; ++a) s.lo[a] = 1e30f, s.hi[a] = -1e30f, s.mean[a] = 0.f, s.spin[a] = 0.f;
            s.moved = s.posed = false;
            if (waterMoves(*use[i])) {// its lattice in its own frame, round its vertices there
                for (std::size_t k = 0; k < counts[i]; ++k, ++v)
                    for (int a = 0; a < 3; ++a) {
                        s.lo[a] = std::min(s.lo[a], now[4 * v + a]);
                        s.hi[a] = std::max(s.hi[a], now[4 * v + a]);
                    }
                s.moved = true;
                continue;
            }
            // A body that turns sweeps each vertex along an arc round its axis, shifted over the frame by what the turn
            // leaves out of the last pose (bodyVertex in liquid_common.glsl): within the chord from where the last
            // frame left it to where it is now, out by the arc's height over that chord, or for half a turn a frame
            // or more anywhere on its circle (a block rocking on the water, bounded by its circle, built a lattice
            // the size of a ball round it every step). Its velocity there is the turn's and that shift's.
            const Vector3& spin  = use[i]->angularVelocity;
            const Vector3& o     = use[i]->pivot;
            const float    w     = spin.length();
            const bool     turns = !still && w > 0.f && std::isfinite(w);
            const Vector3  ax    = turns ? spin.clone().divideScalar(w) : Vector3();
            // The turn the two poses show round the axis (least squares, the vertices round their middles), for the
            // test below: the solver's frame is whole steps and the host's clock is not, so its spin times the
            // frame's time misses the poses by up to a step's turn (a propeller's three in a thousand, a tenth of a
            // voxel at its tips), and by more while it speeds up.
            float fitBack = 0.f;
            if (turns) {
                Vector3 mp, mq;
                for (std::size_t k = 0, u = v; k < counts[i]; ++k, ++u) {
                    mp += Vector3(now[4 * u], now[4 * u + 1], now[4 * u + 2]);
                    mq += Vector3(lastBodyPos_[4 * u], lastBodyPos_[4 * u + 1], lastBodyPos_[4 * u + 2]);
                }
                mp.divideScalar(static_cast<float>(counts[i]));
                mq.divideScalar(static_cast<float>(counts[i]));
                double sn = 0.0, cs = 0.0;
                for (std::size_t k = 0, u = v; k < counts[i]; ++k, ++u) {
                    Vector3 pa = Vector3(now[4 * u], now[4 * u + 1], now[4 * u + 2]) - mp;
                    Vector3 qa = Vector3(lastBodyPos_[4 * u], lastBodyPos_[4 * u + 1], lastBodyPos_[4 * u + 2]) - mq;
                    pa -= ax * ax.dot(pa);
                    qa -= ax * ax.dot(qa);
                    sn += double(ax.dot(qa.clone().cross(pa)));
                    cs += double(qa.dot(pa));
                }
                const double spun = double(w) * double(frameDt_), turn = std::atan2(sn, cs);
                fitBack = -static_cast<float>(turn + 2.0 * math::PI * std::round((spun - turn) / (2.0 * math::PI)));
            }
            const float fitC = std::cos(fitBack), fitS = std::sin(fitBack);
            // What of each vertex's move its turn leaves out (all of it for one that does not turn), and the vertices
            // round the pivot as they stand: one moved rigidly leaves out the same for every vertex.
            float offLo[3] = {1e30f, 1e30f, 1e30f}, offHi[3] = {-1e30f, -1e30f, -1e30f}, offSum[3] = {0.f, 0.f, 0.f};
            float ownLo[3] = {1e30f, 1e30f, 1e30f}, ownHi[3] = {-1e30f, -1e30f, -1e30f};
            const auto rigid = [&](const float p[3], const float off[3]) {
                for (int a = 0; a < 3; ++a) {
                    offLo[a] = std::min(offLo[a], off[a]), offHi[a] = std::max(offHi[a], off[a]), offSum[a] += off[a];
                    const float r = p[a] - (a == 0 ? o.x : a == 1 ? o.y : o.z);
                    ownLo[a] = std::min(ownLo[a], r), ownHi[a] = std::max(ownHi[a], r);
                }
            };
            for (std::size_t k = 0; k < counts[i]; ++k, ++v) {
                if (turns) {
                    const Vector3 p(now[4 * v], now[4 * v + 1], now[4 * v + 2]);
                    const Vector3 q(lastBodyPos_[4 * v], lastBodyPos_[4 * v + 1], lastBodyPos_[4 * v + 2]);
                    const Vector3 r = p - o, c = o + ax * r.dot(ax);
                    const float   rho = (p - c).length(), back = -w * frameDt_;
                    const Vector3 was = r * std::cos(back) + ax.clone().cross(r) * std::sin(back) +
                                        ax * (ax.dot(r) * (1.f - std::cos(back)));
                    const Vector3 off   = q - o - was;
                    const Vector3 moved = spin.clone().cross(r) * frameDt_ - off;// its velocity, times frameDt_
                    const float   axv[3] = {ax.x, ax.y, ax.z}, cv[3] = {c.x, c.y, c.z}, ov[3] = {off.x, off.y, off.z},
                                mv[3]  = {moved.x, moved.y, moved.z}, pv[3] = {p.x, p.y, p.z}, qv[3] = {q.x, q.y, q.z};
                    const float   turn = w * frameDt_, height = rho * (1.f - std::cos(0.5f * turn));
                    for (int a = 0; a < 3; ++a) {
                        if (turn < math::PI) {
                            s.lo[a] = std::min(s.lo[a], std::min(pv[a], qv[a]) - height);
                            s.hi[a] = std::max(s.hi[a], std::max(pv[a], qv[a]) + height);
                        } else {
                            const float e = rho * std::sqrt(std::max(0.f, 1.f - axv[a] * axv[a]));
                            s.lo[a]       = std::min(s.lo[a], cv[a] - e + std::min(ov[a], 0.f));
                            s.hi[a]       = std::max(s.hi[a], cv[a] + e + std::max(ov[a], 0.f));
                        }
                        s.mean[a] += mv[a];
                    }
                    const Vector3 fit = q - o - (r * fitC + ax.clone().cross(r) * fitS + ax * (ax.dot(r) * (1.f - fitC)));
                    const float   fv[3] = {fit.x, fit.y, fit.z};
                    rigid(pv, fv);
                    s.moved = true;
                    continue;
                }
                float pv[3], ov[3];
                for (int a = 0; a < 3; ++a) {
                    const float p = now[4 * v + a], q = still ? p : lastBodyPos_[4 * v + a];
                    s.lo[a] = std::min(s.lo[a], std::min(p, q));
                    s.hi[a] = std::max(s.hi[a], std::max(p, q));
                    s.mean[a] += p - q;
                    s.moved |= p != q;
                    pv[a] = p, ov[a] = q - p;
                }
                rigid(pv, ov);
            }
            for (int a = 0; a < 3; ++a) s.mean[a] /= static_cast<float>(counts[i]) * (still ? 1.f : frameDt_);
            // Moved rigidly (what the turn leaves out the same for every vertex within a hundredth of a voxel): built
            // like one the water moves, once a frame in its own frame, its vertices round its pivot as the frame poses
            // them; the steps turn it back by its spin and move it back along what is left, its velocity
            // (bodyPosed in liquid_common.glsl). A propeller built again every step was a fifth of its frame.
            s.posed = !still && counts[i] > 0;
            for (int a = 0; a < 3 && s.posed; ++a) s.posed = offHi[a] - offLo[a] <= 0.01f * vox;
            const float spinNow[3] = {turns ? spin.x : 0.f, turns ? spin.y : 0.f, turns ? spin.z : 0.f},
                        axv3[3]    = {ax.x, ax.y, ax.z};
            // A carried body is always posed so, in its carrier's frame (its positions are given in it).
            if (carrierOf[i] >= 0) {
                s.posed = true;
                for (int a = 0; a < 3; ++a) {
                    s.spin[a] = turns ? -fitBack / frameDt_ * axv3[a] : 0.f;
                    s.lo[a]   = ownLo[a];
                    s.hi[a]   = ownHi[a];
                    s.mean[a] = still ? 0.f : -offSum[a] / (static_cast<float>(counts[i]) * frameDt_);
                }
                continue;
            }
            for (int a = 0; a < 3; ++a) {
                s.spin[a] = s.posed ? -fitBack / frameDt_ * axv3[a] : spinNow[a];
                if (!s.posed) continue;
                s.lo[a]   = ownLo[a];
                s.hi[a]   = ownHi[a];
                s.mean[a] = -offSum[a] / (static_cast<float>(counts[i]) * frameDt_);
            }
        }
        const auto lattice = [&](const Span& s, float v, std::int32_t n[3], float lo[3]) {
            const float margin = band + v;
            for (int a = 0; a < 3; ++a) {
                lo[a] = box_[a] + std::floor((s.lo[a] - margin - box_[a]) / v) * v;
                n[a]  = std::max(2, static_cast<std::int32_t>(std::ceil((s.hi[a] + margin - lo[a]) / v)));
            }
            return std::size_t(n[0]) * std::size_t(n[1]) * std::size_t(n[2]);
        };
        const auto voxelsAt = [&](float v) {
            std::size_t total = 0;
            for (const auto& s : spans) {
                std::int32_t n[3];
                float        lo[3];
                total += lattice(s, v, n, lo);
            }
            return total;
        };
        bool ok = stepping && !use.empty() && ensureBodies(verts, tris, voxelsAt(vox));
        if (ok) {
            // More than the buffers hold: the last bodies go (said once); more voxels: coarser ones.
            while (!use.empty() && (verts > bodyVertCap_ || tris > bodyTriCap_)) {
                verts -= use.back()->positions.size();
                tris -= use.back()->indices.size() / 3;
                now.resize(now.size() - 4 * use.back()->positions.size());
                counts.pop_back();
                spans.pop_back();
                use.pop_back();
            }
            for (int k = 0; k < 16 && voxelsAt(vox) > bodyVoxCap_; ++k)
                vox *= 1.02f * std::cbrt(static_cast<float>(voxelsAt(vox)) / static_cast<float>(bodyVoxCap_));
            ok        = !use.empty();
            carrierOf = carriers();// the carriers among those left
        }
        if (!warnedBodies_ && (use.size() < gl.bodies.size() || vox > 0.5f * cell_)) {
            warnedBodies_ = true;
            THREEPP_LOGF(kLogParticles, Warn, "GridLiquid: %zu of %zu bodies are used (at most %u, each with at most %u "
                         "triangles, every index one of its vertices, within the room the first frame made: %zu "
                         "vertices, %zu triangles), on voxels of %.4g m (%zu at most)",
                         use.size(), gl.bodies.size(), kLiquidMaxBodies, kLiquidMaxBodyTriangles, bodyVertCap_,
                         bodyTriCap_, static_cast<double>(vox), bodyVoxCap_);
        }
        if (ok) {
            std::vector<std::uint32_t> triangles;
            triangles.reserve(tris * 3);
            std::uint32_t firstVertex = 0, firstTriangle = 0, firstVoxel = 0;
            bool          moving = false, rebuild = false;
            for (std::size_t i = 0; i < use.size(); ++i) {
                const auto& b  = *use[i];
                const auto  nt = static_cast<std::uint32_t>(b.indices.size() / 3);
                triangles.insert(triangles.end(), b.indices.begin(), b.indices.begin() + std::ptrdiff_t(nt) * 3);
                auto&        g = G.body[i];
                std::int32_t n[3];
                float        lo[3];
                lattice(spans[i], vox, n, lo);
                const float  glo[4] = {lo[0], lo[1], lo[2], vox};
                const std::int32_t gn[4] = {n[0], n[1], n[2], static_cast<std::int32_t>(firstVoxel)};
                const std::uint32_t gm[4] = {firstVertex, static_cast<std::uint32_t>(counts[i]), firstTriangle, nt};
                const float  gv[4] = {spans[i].mean[0], spans[i].mean[1], spans[i].mean[2], band};
                std::memcpy(g.lo, glo, sizeof(glo));
                std::memcpy(g.n, gn, sizeof(gn));
                std::memcpy(g.mesh, gm, sizeof(gm));
                std::memcpy(g.vel, gv, sizeof(gv));
                const Vector3& w     = b.angularVelocity;
                const bool     turns = std::isfinite(w.x) && std::isfinite(w.y) && std::isfinite(w.z);
                const float    gs[4] = {spans[i].posed ? spans[i].spin[0] : turns ? w.x : 0.f,
                                        spans[i].posed ? spans[i].spin[1] : turns ? w.y : 0.f,
                                        spans[i].posed ? spans[i].spin[2] : turns ? w.z : 0.f, spans[i].posed ? 1.f : 0.f};
                const float    gp[4] = {b.pivot.x, b.pivot.y, b.pivot.z, 0.f};
                std::memcpy(g.spin, gs, sizeof(gs));
                std::memcpy(g.pivot, gp, sizeof(gp));
                // One the water moves: its mass, the stand-in for the water it drags (half the water it could put
                // aside: its volume from its triangles) and that water's share of its inertia, its slot; its inertia
                // (a box's of its bounds if none is given); its bounds in its own frame.
                float rig[4] = {0.f, 0.f, 0.f, static_cast<float>(i)}, ine[4] = {0.f, 0.f, 0.f, 0.f};
                if (waterMoves(b)) {
                    double vol = 0.0;
                    for (std::uint32_t k = 0; k + 2 < nt * 3; k += 3) {
                        const Vector3 a = b.positions[b.indices[k]] - b.pivot, c = b.positions[b.indices[k + 1]] - b.pivot,
                                      d = b.positions[b.indices[k + 2]] - b.pivot;
                        vol += double(a.dot(Vector3(c).cross(d))) / 6.0;
                    }
                    const float ex = spans[i].hi[0] - spans[i].lo[0], ey = spans[i].hi[1] - spans[i].lo[1],
                                ez = spans[i].hi[2] - spans[i].lo[2];
                    if (!(vol > 0.0)) vol = double(ex) * ey * ez;
                    rig[0] = b.mass;
                    rig[1] = static_cast<float>(500.0 * vol);
                    rig[2] = static_cast<float>(500.0 * vol / double(b.mass));
                    const bool given = b.inertia.x > 0.f && b.inertia.y > 0.f && b.inertia.z > 0.f;
                    ine[0] = given ? b.inertia.x : b.mass / 12.f * (ey * ey + ez * ez);
                    ine[1] = given ? b.inertia.y : b.mass / 12.f * (ex * ex + ez * ez);
                    ine[2] = given ? b.inertia.z : b.mass / 12.f * (ex * ex + ey * ey);
                }
                // Its carrier and grip; and for one the water moves, the stand-in its carried bodies add: the water
                // each drags (Body::addedMass), at its vertices' mean distance from each of the carrier's axes.
                const float car[4]  = {static_cast<float>(carrierOf[i] + 1), std::max(b.grip, 0.f), 0.f, 0.f};
                float       drag[4] = {0.f, 0.f, 0.f, 0.f};
                for (std::size_t j = 0; j < use.size(); ++j) {
                    if (carrierOf[j] != static_cast<int>(i)) continue;
                    const float ma = std::max(use[j]->addedMass, 0.f);
                    double      r2[3] = {0.0, 0.0, 0.0};
                    for (const auto& p : use[j]->positions)
                        r2[0] += double(p.y * p.y + p.z * p.z), r2[1] += double(p.x * p.x + p.z * p.z),
                                r2[2] += double(p.x * p.x + p.y * p.y);
                    drag[0] += ma;
                    for (int a = 0; a < 3; ++a) drag[a + 1] += static_cast<float>(ma * r2[a] / double(use[j]->positions.size()));
                }
                const bool  kept    = !b.keepWithin.isEmpty();
                const float klo[4]  = {kept ? b.keepWithin.min().x : -1e30f, kept ? b.keepWithin.min().y : -1e30f,
                                       kept ? b.keepWithin.min().z : -1e30f, 0.f},
                            khi[4]  = {kept ? b.keepWithin.max().x : 1e30f, kept ? b.keepWithin.max().y : 1e30f,
                                       kept ? b.keepWithin.max().z : 1e30f, 0.f};
                std::memcpy(g.keepLo, klo, sizeof(klo));
                std::memcpy(g.keepHi, khi, sizeof(khi));
                std::memcpy(g.carry, car, sizeof(car));
                std::memcpy(g.dragged, drag, sizeof(drag));
                const float blo[4] = {spans[i].lo[0], spans[i].lo[1], spans[i].lo[2], 0.f},
                            bhi[4] = {spans[i].hi[0], spans[i].hi[1], spans[i].hi[2], 0.f};
                std::memcpy(g.rigid, rig, sizeof(rig));
                std::memcpy(g.inertia, ine, sizeof(ine));
                std::memcpy(g.boxLo, blo, sizeof(blo));
                std::memcpy(g.boxHi, bhi, sizeof(bhi));
                firstVertex += static_cast<std::uint32_t>(counts[i]);
                firstTriangle += nt;
                firstVoxel += static_cast<std::uint32_t>(std::size_t(n[0]) * std::size_t(n[1]) * std::size_t(n[2]));
                moving |= (spans[i].moved && !still) || waterMoves(b);
                rebuild |= spans[i].moved && !still && !spans[i].posed && !waterMoves(b);
            }
            // On a start every body's state from rest: its centre of mass at its pivot, unturned.
            Bp.state.clear();
            if (still)
                for (const auto* b : use) {
                    const float st[40] = {b->pivot.x, b->pivot.y, b->pivot.z, 0.f, 0.f, 0.f, 0.f, 1.f};// its x and turn
                    Bp.state.insert(Bp.state.end(), std::begin(st), std::end(st));
                }
            // The vertices now go into the buffer the last frame's do not hold; on a start into both.
            bodyCur_  = still ? bodyCur_ : 1 - bodyCur_;
            Bp.build  = true;
            Bp.still  = still;
            Bp.moving  = moving;
            Bp.rebuild = rebuild;
            Bp.target = bodyCur_;
            Bp.now    = now;
            if (triangles != bodyTriUploaded_) {
                Bp.triangles     = triangles;
                bodyTriUploaded_ = std::move(triangles);
            }
            const float h3[4] = {static_cast<float>(use.size()), still ? 0.f : frameDt_, 0.f, 0.f};
            std::memcpy(G.head3, h3, sizeof(h3));
            std::memcpy(lastBody_, G.body, sizeof(lastBody_));
            std::memcpy(lastHead3_, h3, sizeof(h3));
            lastBodyPos_    = std::move(now);
            lastBodyCounts_ = std::move(counts);
        } else if (!stepping && !use.empty()) {
            // No step: the lattices the last frame that stepped built, as they are.
            std::memcpy(G.body, lastBody_, sizeof(lastBody_));
            std::memcpy(G.head3, lastHead3_, sizeof(lastHead3_));
        } else {
            std::memset(G.head3, 0, sizeof(G.head3));
            if (use.empty()) {
                lastBodyPos_.clear();
                lastBodyCounts_.clear();
                std::memset(lastHead3_, 0, sizeof(lastHead3_));
            }
        }
        G.bodyNow   = bodyPos_[bodyCur_].address;
        G.bodyWas   = bodyPos_[1 - bodyCur_].address;
        G.bodyTri   = bodyTri_.address;
        G.bodyKey   = bodyKey_.address;
        G.bodyWind  = bodyWind_.address;
        G.bodyField = bodyField_.address;
        G.bodyState = bodyState_.address;
    }

    const size_t nc = std::min<size_t>(gl.colliders.size(), kLiquidMaxColliders);
    const size_t nb = std::min<size_t>(gl.boxes.size(), kLiquidMaxBoxes);
    const size_t nf = std::min<size_t>(gl.fills.size(), kLiquidMaxFills);
    const size_t ns = std::min<size_t>(gl.sources.size(), kLiquidMaxSources);
    if (!warnedCaps_ && (gl.colliders.size() > nc || gl.boxes.size() > nb || gl.fills.size() > nf || gl.sources.size() > ns)) {
        warnedCaps_ = true;
        THREEPP_LOGF(kLogParticles, Warn, "GridLiquid: only the first %zu colliders, %zu boxes, %zu fills and %zu sources "
                     "are used", size_t(kLiquidMaxColliders), size_t(kLiquidMaxBoxes), size_t(kLiquidMaxFills),
                     size_t(kLiquidMaxSources));
    }
    G.head[0] = static_cast<float>(nc);
    G.head[1] = static_cast<float>(nb);
    G.head[2] = static_cast<float>(nf);
    G.head[3] = static_cast<float>(ns);
    for (size_t i = 0; i < nc; ++i) {
        const auto& c = gl.colliders[i];
        auto&       g = G.col[i];
        const float a[4] = {c.a.x, c.a.y, c.a.z, std::max(c.radius, 1e-4f)}, b[4] = {c.b.x, c.b.y, c.b.z, 0.f},
                    v[4] = {c.velocity.x, c.velocity.y, c.velocity.z, 0.f};
        std::memcpy(g.a, a, sizeof(a));
        std::memcpy(g.b, b, sizeof(b));
        std::memcpy(g.vel, v, sizeof(v));
    }
    for (size_t i = 0; i < nb; ++i) {
        const auto& b = gl.boxes[i];
        auto&       g = G.box_[i];
        const float lo[4] = {b.min.x, b.min.y, b.min.z, 0.f}, hi[4] = {b.max.x, b.max.y, b.max.z, 0.f},
                    v[4] = {b.velocity.x, b.velocity.y, b.velocity.z, 0.f};
        std::memcpy(g.lo, lo, sizeof(lo));
        std::memcpy(g.hi, hi, sizeof(hi));
        std::memcpy(g.vel, v, sizeof(v));
    }
    for (size_t i = 0; i < ns; ++i) {
        const auto& s = gl.sources[i];
        auto&       g = G.src[i];
        const float p[4] = {s.position.x, s.position.y, s.position.z, std::max(s.radius, 1e-4f)},
                    v[4] = {s.velocity.x, s.velocity.y, s.velocity.z, 0.f};
        std::memcpy(g.posRadius, p, sizeof(p));
        std::memcpy(g.vel, v, sizeof(v));
    }

    // ── the fills, on a reset: whole cells, 8 particles each ────────────────
    // The particle count is the host's: the fills' cells are counted here and every source's pour below, and no
    // particle is ever removed (a dead one keeps its slot), so the device never has to say how many it holds.
    const auto fullWarn = [&] {
        if (warnedFull_) return;
        warnedFull_ = true;
        THREEPP_LOGF(kLogParticles, Warn, "GridLiquid: maxParticles (%u) reached; the water stops growing",
                     maxParticles_);
    };
    if (out.ocean) {
        // A piece of the sea: every slot is in play (a free one is dead), the box fills itself from the sea's
        // surface, and the fills and the sources are not used.
        count_ = maxParticles_;
        if (out.reset) serial_ = 0;
        out.countBefore = count_;
        serial_ += out.steps;
        return out;
    }
    if (out.reset) {
        count_  = 0;
        serial_ = 0;
        pourOwed_.assign(kLiquidMaxSources, 0.0);
        for (size_t i = 0; i < nf; ++i) {
            const auto&   f    = gl.fills[i];
            auto&         g    = G.fill[i];
            const float   fmin[3] = {f.min.x, f.min.y, f.min.z}, fmax[3] = {f.max.x, f.max.y, f.max.z};
            std::int64_t  cellsIn = 1;
            for (int a = 0; a < 3; ++a) {
                // The cells whose centres the fill holds.
                const int c0 = std::max(0, static_cast<int>(std::ceil((fmin[a] - box_[a]) / cell_ - 0.5f)));
                const int c1 = std::min(res_[a] - 1, static_cast<int>(std::floor((fmax[a] - box_[a]) / cell_ - 0.5f)));
                g.lo[a]      = c0;
                g.n[a]       = std::max(0, c1 - c0 + 1);
                cellsIn *= g.n[a];
            }
            const std::int64_t room = std::int64_t(maxParticles_) - count_;
            std::int64_t       n    = cellsIn * 8;
            if (n > room) {
                n = std::max<std::int64_t>(room, 0);
                fullWarn();
            }
            g.lo[3]  = static_cast<std::int32_t>(count_);
            g.n[3]   = static_cast<std::int32_t>(n);
            g.vel[0] = f.velocity.x;
            g.vel[1] = f.velocity.y;
            g.vel[2] = f.velocity.z;
            g.vel[3] = f.vessel >= 0 && static_cast<std::uint32_t>(f.vessel) < nv ? static_cast<float>(f.vessel + 1) : 0.f;
            count_ += static_cast<std::uint32_t>(n);
        }
        out.fills = static_cast<std::uint32_t>(nf);
    }
    out.countBefore = count_;

    // ── the pouring, step by step ───────────────────────────────────────────
    const double perParticle = static_cast<double>(cell_) * cell_ * cell_ / 8.0;// m^3 a particle stands for
    if (pourOwed_.size() < kLiquidMaxSources) pourOwed_.assign(kLiquidMaxSources, 0.0);
    for (std::uint32_t s = 0; s < out.steps; ++s) {
        for (size_t i = 0; i < ns; ++i) {
            const float rate = gl.sources[i].rate;
            if (!(rate > 0.f)) continue;
            const double owed  = pourOwed_[i] + static_cast<double>(rate) * dt / perParticle;
            auto         n     = static_cast<std::uint32_t>(std::floor(owed));
            pourOwed_[i]       = owed - n;
            const std::uint32_t room = maxParticles_ - count_;
            if (n > room) {
                n = room;
                fullWarn();
            }
            if (n == 0) continue;
            out.pours.push_back({s, static_cast<std::uint32_t>(i), count_, n, serial_ + s});
            count_ += n;
        }
    }
    serial_ += out.steps;
    return out;
}

void LiquidGrid::record(VkCommandBuffer cb, const LiquidPipelines& pl, const LiquidPlan& plan) {

    LiquidPc pc{};
    pc.globals       = globals_.address;
    const auto bind  = [&](VkPipeline p) { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p); };
    const auto push  = [&] { vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc); };
    const std::uint32_t cx = groups(res_[0], 8), cy = groups(res_[1], 4), cz = groups(res_[2], 4);
    const std::uint32_t nx = groups(res_[0] + 1, 8), ny = groups(res_[1] + 1, 4), nz = groups(res_[2] + 1, 4);

    // This frame's globals. The last frame's reads of the block (and of everything a reset clears) are ordered
    // before the writes, and the writes before this frame's dispatches.
    toTransfer(cb);
    vkCmdUpdateBuffer(cb, globals_.handle, 0, sizeof(LiquidGpuGlobals), &plan.globals);
    if (plan.mesh.on && !mcTriUploaded_) {
        // The marching-cubes triangle table, once (MarchingCubes.hpp's, -1 terminated rows of 16).
        std::int32_t tri[256 * 16];
        const auto&  t = threepp::detail::mcTriTable();
        for (int c = 0; c < 256; ++c)
            for (int k = 0; k < 16; ++k) tri[c * 16 + k] = t[c][k];
        vkCmdUpdateBuffer(cb, mcTri_.handle, 0, sizeof(tri), tri);
        mcTriUploaded_ = true;
    }
    if (plan.ocean && !plan.oceanHeights.empty())
        vkCmdUpdateBuffer(cb, oceanHeights_.handle, 0, plan.oceanHeights.size() * sizeof(float), plan.oceanHeights.data());
    // The bodies' vertices now (on a start, as the frame before too) and their triangles when they changed, in updates of
    // at most 64 KB.
    if (plan.bodies.build) {
        const auto update = [&](VkBuffer dst, const void* data, VkDeviceSize bytes) {
            const auto* p = static_cast<const std::uint8_t*>(data);
            for (VkDeviceSize at = 0; at < bytes; at += 65536)
                vkCmdUpdateBuffer(cb, dst, at, std::min<VkDeviceSize>(65536, bytes - at), p + at);
        };
        const VkDeviceSize nowBytes = plan.bodies.now.size() * sizeof(float);
        update(bodyPos_[plan.bodies.target].handle, plan.bodies.now.data(), nowBytes);
        if (plan.bodies.still) update(bodyPos_[1 - plan.bodies.target].handle, plan.bodies.now.data(), nowBytes);
        if (!plan.bodies.triangles.empty())
            update(bodyTri_.handle, plan.bodies.triangles.data(), plan.bodies.triangles.size() * sizeof(std::uint32_t));
        if (!plan.bodies.state.empty())
            update(bodyState_.handle, plan.bodies.state.data(), plan.bodies.state.size() * sizeof(float));
    }
    sparse_ = plan.sparse;
    if (plan.reset) {
        sinceSort_ = 0;// the fills seed their particles in order
        for (Buffer* b : {&vel_[0], &vel_[1], &pressure_, &solid_, &cells_, &surface_, &whiteState_, &whiteBlocks_,
                          &accum_, &bandStats_, &densityQ_})
            vkCmdFillBuffer(cb, b->handle, 0, VK_WHOLE_SIZE, 0u);
        // The solids' distance at the nodes far everywhere (1e30f) until they are rasterised: every face open.
        vkCmdFillBuffer(cb, solidNode_.handle, 0, VK_WHOLE_SIZE, 0x7149F2CAu);
        // Every block as if it held the water's state: the first listing puts every block away from the water back
        // to air (liquid_blocks.comp).
        vkCmdFillBuffer(cb, blockFlags_.handle, 0, VK_WHOLE_SIZE, 1u);
        // Every block may hold air until the grid pass says otherwise.
        vkCmdFillBuffer(cb, blockAir_.handle, 0, VK_WHOLE_SIZE, 1u);
        // No blocks listed yet: a step's raster before the first listing dispatches none.
        const std::uint32_t none[8] = {0u, 1u, 1u, 0u, 0u, 1u, 1u, 0u};
        vkCmdUpdateBuffer(cb, blockArgs_.handle, 0, sizeof(none), none);
        // A piece of the sea starts with every slot free: -1 everywhere, so every particle's w says dead.
        if (plan.ocean) vkCmdFillBuffer(cb, particles_[particlesAt_].handle, 0, VK_WHOLE_SIZE, 0xBF800000u);
    }
    // A frame on the whole grid (a sea round the box) leaves water's state in every block: the next listing puts
    // every block it does not list back to air.
    if (!plan.sparse) vkCmdFillBuffer(cb, blockFlags_.handle, 0, VK_WHOLE_SIZE, 1u);
    // The cubes' triangle counts start at none on a frame that makes the mesh after one that did not: with the active
    // blocks only the listed cubes are counted again, and a block put back to air without a mesh kept its counts.
    if (mcCount_.handle != VK_NULL_HANDLE && plan.mesh.on && (plan.reset || !meshOnLast_))
        vkCmdFillBuffer(cb, mcCount_.handle, 0, VK_WHOLE_SIZE, 0u);
    meshOnLast_ = plan.mesh.on;
    if (plan.mesh.on) meshVertices_ = plan.mesh.vertices, meshCapacity_ = plan.mesh.capacity;
    fromTransfer(cb);

    // The solids (capsules, boxes, vessels, bodies), rasterised once for all of this frame's steps: the bodies' lattices
    // first, at the frame's pose.
    if (plan.bodies.build) buildBodies(cb, pl, plan, 0.f, true);
    if (plan.globals.head[0] + plan.globals.head[1] + plan.globals.head2[0] + plan.globals.head3[0] > 0.5f) {
        bind(pl.solid);
        push();
        vkCmdDispatch(cb, nx, ny, nz);// every node as well as every cell (the cut cells' faces)
        computeBarrier(cb);
    }

    // The water at the start.
    if (plan.reset && plan.fills > 0) {
        bind(pl.seed);
        for (std::uint32_t i = 0; i < plan.fills; ++i) {
            const std::uint32_t n = static_cast<std::uint32_t>(plan.globals.fill[i].n[3]);
            if (n == 0) continue;
            pc.parity = i;
            push();
            vkCmdDispatch(cb, groups(n, kParticleGroup), 1, 1);
        }
        computeBarrier(cb);
    }

    // A piece of the sea fills itself below the sea's surface on its first frame.
    if (plan.ocean && plan.reset) band(cb, pl, plan, true);

    std::uint32_t count = plan.countBefore;
    // The water's push on the bodies is summed over this frame's steps (pushOfWater): from nothing (and nothing on a
    // reset, which steps none).
    if ((plan.steps > 0 || plan.reset) && plan.globals.head3[0] > 0.5f && bodyPush_.handle != VK_NULL_HANDLE) {
        toTransfer(cb);
        vkCmdFillBuffer(cb, bodyPush_.handle, 0, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cb, bodyImpulse_.handle, 0, VK_WHOLE_SIZE, 0u);
        fromTransfer(cb);
    }
    for (std::uint32_t s = 0; s < plan.steps; ++s) step(cb, pl, plan, s, count);
    // A moving body's lattices, which the last step built where it stood, back at the frame's pose for the surface and
    // the whitewater (and drawn there).
    if (plan.bodies.rebuild && plan.steps > 0) buildBodies(cb, pl, plan, 0.f, false);

    // The band: the sea's water above its surface freed, what is missing below it topped up.
    if (plan.ocean && plan.steps > 0) band(cb, pl, plan, false);

    // The surface, from where the particles are now.
    if (count > 0) {
        toTransfer(cb);
        if (!sparse_) vkCmdFillBuffer(cb, surfAcc_.handle, 0, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cb, binCount_.handle, 0, VK_WHOLE_SIZE, 0u);
        fromTransfer(cb);
        // Sorted by block again: the last step moved them.
        binParticles(cb, pl, count);
        makeSurface(cb, pl, plan, count, false);
    }

    // The whitewater, from the water and the surface this frame left: made (count, scan, spawn) when the clock moved,
    // then every slot moved and published to the field's positions, which the field's draws read after this pass.
    if (plan.white) {
        pc         = LiquidPc{};
        pc.globals = globals_.address;
        pc.count   = count;
        pc.serial  = plan.whiteSerial;
        if (count > 0 && plan.globals.white[2][3] > 0.f) {
            bind(pl.whiteCount);
            push();
            vkCmdDispatch(cb, groups(count, kParticleGroup), 1, 1);
            computeBarrier(cb);
            bind(pl.scan);
            pc.a0     = whiteCount_.address;
            pc.a1     = whiteOffset_.address;
            pc.a2     = whiteBlocks_.address;
            pc.n      = whiteCapacity_;// the ring
            pc.parity = 0;
            push();
            vkCmdDispatch(cb, groups(count, 1024), 1, 1);
            computeBarrier(cb);
            pc.parity = 1;
            push();
            vkCmdDispatch(cb, 1, 1, 1);
            computeBarrier(cb);
            pc.n = 0;
            bind(pl.whiteSpawn);
            push();
            vkCmdDispatch(cb, groups(count, kParticleGroup), 1, 1);
            computeBarrier(cb);
        }
        bind(pl.whiteUpdate);
        pc.parity = static_cast<std::uint32_t>(velFinal_);
        push();
        vkCmdDispatch(cb, groups(whiteCapacity_, kParticleGroup), 1, 1);
        computeBarrier(cb);
    }

    // The surface as a mesh, from the surface this frame left (and its bubbles, from the whitewater as it moved).
    if (plan.mesh.on) meshSurface(cb, pl, plan, count);
    ready_ = true;
}

void LiquidGrid::band(VkCommandBuffer cb, const LiquidPipelines& pl, const LiquidPlan& plan, bool everywhere) {

    LiquidPc pc{};
    pc.globals      = globals_.address;
    pc.serial       = plan.whiteSerial;
    const auto bind = [&](VkPipeline p) { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p); };
    const auto push = [&] { vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc); };
    const std::uint32_t cx = groups(res_[0], 8), cy = groups(res_[1], 4), cz = groups(res_[2], 4);
    const std::uint32_t cells = std::uint32_t(res_[0]) * std::uint32_t(res_[1]) * std::uint32_t(res_[2]);
    const auto scan = [&](VkDeviceAddress in, VkDeviceAddress off, VkDeviceAddress blocks, std::uint32_t n) {
        LiquidPc sp{};
        sp.globals = globals_.address;
        sp.a0      = in;
        sp.a1      = off;
        sp.a2      = blocks;
        sp.count   = n;
        bind(pl.scan);
        vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
        vkCmdDispatch(cb, groups(n, 1024), 1, 1);
        computeBarrier(cb);
        sp.parity = 1;
        vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
        vkCmdDispatch(cb, 1, 1, 1);
        computeBarrier(cb);
    };

    // The free slots: marked (the sea's water above its surface freed first), ranked, listed. The whitewater's
    // count and offset buffers serve as the flags and their ranks: the whitewater runs after this and rewrites them.
    pc.count = count_;
    pc.a0    = whiteCount_.address;
    bind(pl.oceanMark);
    push();
    vkCmdDispatch(cb, groups(count_, kParticleGroup), 1, 1);
    computeBarrier(cb);
    scan(whiteCount_.address, whiteOffset_.address, deadBlocks_.address, count_);
    pc.a1 = whiteOffset_.address;
    pc.a2 = deadBlocks_.address;
    bind(pl.oceanFree);
    push();
    vkCmdDispatch(cb, groups(count_, kParticleGroup), 1, 1);
    computeBarrier(cb);

    // What each cell of the band is missing, ranked, and written into the free slots in that order.
    pc.parity = everywhere ? 1u : 0u;
    bind(pl.oceanNeed);
    push();
    vkCmdDispatch(cb, cx, cy, cz);
    computeBarrier(cb);
    scan(cellNeed_.address, needOffset_.address, needBlocks_.address, cells);
    pc.a1 = needOffset_.address;
    pc.a2 = needBlocks_.address;
    bind(pl.oceanSpawn);
    push();
    vkCmdDispatch(cb, cx, cy, cz);
    computeBarrier(cb);
}

void LiquidGrid::step(VkCommandBuffer cb, const LiquidPipelines& pl, const LiquidPlan& plan, std::uint32_t s,
                      std::uint32_t& count) {

    LiquidPc pc{};
    pc.globals      = globals_.address;
    const auto bind = [&](VkPipeline p) { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p); };
    const auto push = [&] { vkCmdPushConstants(cb, pl.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc); };
    const std::uint32_t cx = groups(res_[0], 8), cy = groups(res_[1], 4), cz = groups(res_[2], 4);
    const std::uint32_t fx = groups(res_[0] + 1, 8), fy = groups(res_[1] + 1, 4), fz = groups(res_[2] + 1, 4);

    // This step's pouring.
    bool poured = false;
    for (const auto& p : plan.pours) {
        if (p.step != s) continue;
        if (!poured) bind(pl.emit);
        poured    = true;
        pc.parity = p.source;
        pc.base   = p.base;
        pc.n      = p.n;
        pc.serial = p.serial;
        push();
        vkCmdDispatch(cb, groups(p.n, kParticleGroup), 1, 1);
        count = std::max(count, p.base + p.n);
    }
    if (poured) computeBarrier(cb);
    if (count == 0) return;
    pc        = LiquidPc{};
    pc.globals = globals_.address;
    pc.count  = count;
    // The step's time from the frame's (the middle of the step): where the moving vessels and bodies stand in it, their
    // mask rasterised again for it once the particles are listed (only when one moves: a still one's is the frame's).
    const float stepT = (static_cast<float>(s) + 0.5f - static_cast<float>(plan.steps)) * plan.globals.phys[3];
    std::memcpy(&pc.stepT, &stepT, sizeof(float));
    bool moving = plan.bodies.moving;
    for (int i = 0; i < static_cast<int>(plan.globals.head2[0]) && !moving; ++i) {
        const auto& v = plan.globals.vessel[i];
        moving = v.vel[0] != 0.f || v.vel[1] != 0.f || v.vel[2] != 0.f || v.spin[0] != 0.f || v.spin[1] != 0.f ||
                 v.spin[2] != 0.f;
    }
    // A moving body's lattices where it stands in the step, for the step's mask and every solid the step reads.
    if (plan.bodies.rebuild) buildBodies(cb, pl, plan, stepT, false);

    // P2G into cleared sums, by block of kBin^3 cells. The sweeps' list counts are cleared with them. With surface
    // tension the surface (and its curvature) comes first, from where the particles start the step, sorted the same.
    const bool tension = plan.globals.head2[1] > 0.f;
    toTransfer(cb);
    if (!sparse_) vkCmdFillBuffer(cb, accum_.handle, 0, VK_WHOLE_SIZE, 0u);// else the listing clears the listed blocks'
    vkCmdFillBuffer(cb, binCount_.handle, 0, VK_WHOLE_SIZE, 0u);
    vkCmdFillBuffer(cb, pArgs_.handle, 0, VK_WHOLE_SIZE, 0u);
    if (tension && !sparse_) vkCmdFillBuffer(cb, surfAcc_.handle, 0, VK_WHOLE_SIZE, 0u);
    fromTransfer(cb);
    binParticles(cb, pl, count);
    // Stirred water scatters neighbours through the particle buffer, so now and then they are moved back together.
    if (++sinceSort_ == kSortEvery) {
        sortParticles(cb, pl, count);
        sinceSort_ = 0;
    }
    if (moving) {
        bind(pl.solid);
        pc.n = 1;// near the water only: this step's listed blocks (no step reads the rest)
        push();
        gridDispatch(cb, cx, cy, cz);
        computeBarrier(cb);
        pc.n = 0;
    }
    if (tension) makeSurface(cb, pl, plan, count, true);
    bind(pl.p2g);
    push();
    vkCmdDispatch(cb, bins_[0], bins_[1], bins_[2]);
    computeBarrier(cb);

    // The faces' velocity and gravity, the cells' kinds; the divergence.
    bind(pl.grid);
    push();
    gridDispatch(cb, fx, fy, fz);
    computeBarrier(cb);
    bind(pl.diverge);
    push();
    gridDispatch(cb, cx, cy, cz);
    computeBarrier(cb);

    // The pressure: red, black, red, ... over the water cells diverge listed, each colour's dispatch sized on the
    // device from its count.
    // THE DENSITY'S PROJECTION (Kugelstadt et al. 2019) is solved beside it: the potential whose laplacian is the
    // cells' excess density (liquid_diverge.comp), on the same lists (air and the sea at 0, the solids walls), whose
    // gradient is a displacement on the faces that G2P adds to the particles' positions alone. The water keeps its
    // volume without being given the velocity of it. Neither solve reads what the other writes, so a half-sweep of
    // each runs between two barriers: on a small list a half-sweep is mostly its launch and the wait after it.
    const bool          density       = plan.globals.corr[0] > 0.f;
    const std::uint32_t densitySweeps = density ? std::max(plan.iterations / 2u, 10u) : 0u;
    bind(pl.pressureArgs);
    push();
    vkCmdDispatch(cb, 1, 1, 1);
    barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | kRW);
    bind(pl.pressure);
    for (std::uint32_t i = 0; i < std::max(plan.iterations, densitySweeps); ++i) {
        for (std::uint32_t colour = 0; colour < 2; ++colour) {
            pc.parity = colour;
            for (std::uint32_t solve = 0; solve < 2; ++solve) {// 0 the pressure's, 1 the density's
                if (i >= (solve == 0 ? plan.iterations : densitySweeps)) continue;
                pc.n = solve;
                push();
                vkCmdDispatchIndirect(cb, pArgs_.handle, VkDeviceSize(colour) * 16);
            }
            computeBarrier(cb);
        }
    }
    pc.n = 0;

    // The projection (vel0 -> vel1), then the extrapolation into the air, ping-pong.
    bind(pl.project);
    pc.parity = 0;
    push();
    gridDispatch(cb, fx, fy, fz);
    computeBarrier(cb);
    std::uint32_t par = 1;
    bind(pl.extrapolate);
    for (std::uint32_t e = 0; e < plan.extrapolation; ++e) {
        pc.parity = par;
        push();
        gridDispatch(cb, fx, fy, fz);
        computeBarrier(cb);
        par ^= 1u;
    }
    velFinal_ = static_cast<int>(par);
    // What the water gave the solids this step, from the faces beside them (the particles' share in G2P below).
    const bool bodies = plan.globals.head3[0] > 0.5f && bodyImpulse_.handle != VK_NULL_HANDLE;
    if (bodies) {
        bind(pl.push);
        pc.parity = par;
        pc.a0     = bodyImpulse_.address;
        push();
        gridDispatch(cb, fx, fy, fz);
        computeBarrier(cb);
        pc.a0 = 0;
    }

    // The density's potential's gradient, the displacement on the faces, into the velocity buffer the extrapolation
    // left free.
    if (density) {
        pc.a2 = vel_[1 - par].address;
        bind(pl.densityProject);
        push();
        gridDispatch(cb, fx, fy, fz);
        computeBarrier(cb);
        pc.a2 = 0;
    }

    // G2P and the move.
    bind(bodies ? pl.g2pBodies : pl.g2p);
    pc.parity = par;
    pc.a0     = density ? vel_[1 - par].address : 0;
    pc.a1     = bodies ? bodyImpulse_.address : 0;
    push();
    vkCmdDispatch(cb, groups(count, kParticleGroup), 1, 1);
    computeBarrier(cb);

    // The step's push on the bodies into the frame's, and the bodies the water moves moved by it.
    pushOfWater(cb, pl, plan);
}
