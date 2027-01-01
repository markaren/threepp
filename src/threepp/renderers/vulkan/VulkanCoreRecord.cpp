#include "VulkanCoreImpl.hpp"
#include "VulkanCpuPhaseProf.hpp"
#include "threepp/renderers/vulkan/DescriptorShadow.hpp"
#include "threepp/renderers/vulkan/SpirvReflect.hpp"
#include "threepp/renderers/vulkan/shaders/event_shade.comp.spv.h"

namespace threepp {

    namespace rg = vulkan::rg;


void VulkanRenderer::Impl::updatePaneRegion() {
            // ── Split-screen pane region ───────────────────────────────────
            // When there is a pane (the scissor rect, or with the scissor test
            // off a viewport smaller than the frame; CoreState::paneRect),
            // clip the deferred-render pane to it: render region-sized at the
            // image origin (gbuf/shade/denoise/bloom all read the view's
            // region), and offset only the final TAA write to the pane's
            // position. Defaults to the full frame (byte-identical
            // single-scene path) without one.
            {
                const VkExtent2D fullSwap   = ctx->swapchainExtent();
                const VkExtent2D fullRender = renderExtent();
                PaneRegion&      pane = primaryView().region;
                const VkExtent2D was  = pane.renderExt;
                pane = {fullRender, fullSwap, 0, 0};
                if (PaneRect sp; paneRect(fullSwap.width, fullSwap.height, sp) == Pane::Rect) {
                    const int sw = sp.w;
                    const int sh = sp.h;
                    pane.swapExt = {static_cast<uint32_t>(sw), static_cast<uint32_t>(sh)};
                    pane.dstX    = sp.x;
                    // GL scissor y is from the bottom; the swapchain image is
                    // top-left origin → flip. Full-height panes map to 0.
                    pane.dstY    = static_cast<int>(fullSwap.height) - (sp.yBottom + sh);
                    pane.renderExt = {
                            std::max(1u, static_cast<uint32_t>(std::lround(
                                                 static_cast<double>(sw) * fullRender.width / fullSwap.width))),
                            std::max(1u, static_cast<uint32_t>(std::lround(
                                                 static_cast<double>(sh) * fullRender.height / fullSwap.height)))};
                }
                // The fast mode keeps four pictures in the quarters of one image, and
                // where a quarter begins goes by the pane's size: last frame's are
                // not to be found from a pane of another.
                if (fastMode_ && (pane.renderExt.width != was.width || pane.renderExt.height != was.height)) {
                    primaryView().shadeHistoryStale = true;
                }
            }
}

void VulkanRenderer::Impl::addHeadPasses(rg::RenderGraph& g) {
            const uint32_t f = currentFrame;
            // GPU per-instance world matrices (stage 1 of
            // plans/gpu-driven-instances.md): one dispatch whose output only
            // the instanceExpandCheck readback reads.
            if (gpuInstanceExpand_ && instExpand_ && !instExpandSpans_.empty()) {
                auto pass = g.addPass("instExpand", [this, f](VkCommandBuffer c) {
                    THREEPP_CPUPROF("frame.M3_instExpandRec");
                    recordInstanceExpansion(c, f);
                });
                instExpand_->declare(g, pass, f);
            }
            // The G-buffer records of the GPU spans (stage 2): after the
            // expansion it reads, before the G-buffer pass that draws them.
            if (drawGenActive_ && drawGen_) {
                auto pass = g.addPass("drawGen", [this, f](VkCommandBuffer c) { recordDrawGen(c, f); });
                drawGen_->declare(g, pass, f);
            }
            // Virtualized geometry: which clusters of which records the primary view draws, and their triangles
            // (ClusterPass); the G-buffer pass below draws what they leave.
            if (clustersDrawThisFrame_ && clusterPass_ && clusterPass_->active()) {
                auto pass = g.addPass("clusters", [this, f](VkCommandBuffer c) {
                    gpuTimings_->begin(c, TP_ClusterCull, f);
                    clusterPass_->record(c, f);
                    gpuTimings_->end(c, TP_ClusterCull, f);
                });
                clusterPass_->declare(g, pass, f);
            }
            // The GPU spans' TLAS instances (stage 5): before the "tlas" build.
            if (tlasGenActive_ && tlasGen_ && pendingTlasRefit_) {
                auto pass = g.addPass("tlasGen", [this, f](VkCommandBuffer c) { recordTlasGen(c, f); });
                tlasGen_->declare(g, pass, f);
            }
            if (!particleFieldPass_) return;

            // The ParticleField block, once for all views (the positions and
            // the density volumes are world-anchored, plan R9). The emitter
            // first: the counts copy, the density scatter and every view's
            // draws read what it writes.
            const rg::BufferHandle fields = g.importMemory(kParticleFields);
            if (particleFieldPass_->emitActive()) {
                auto pass = g.addPass("fields.emit", [this, f](VkCommandBuffer c) {
                    THREEPP_CPUPROF("frame.M3_instExpandRec");
                    recordParticleFieldEmit(c, f);
                });
                particleFieldPass_->declareEmit(g, pass, fields);
            }
            // The grid liquids' solves (ParticleField::GridLiquid): their own buffers order themselves; what the
            // frame reads after them is the whitewater they publish into the fields' positions.
            if (particleFieldPass_->liquidActive()) {
                auto pass = g.addPass("fields.liquid", [this](VkCommandBuffer c) {
                    THREEPP_CPUPROF("frame.M3_instExpandRec");
                    particleFieldPass_->recordLiquid(c);
                });
                particleFieldPass_->declareLiquid(g, pass, fields);
                // A surface meshed into a scene mesh's own buffers: written here, ahead of that mesh's rebuild
                // (deform.dynGeom) and of every pass that draws or traces it.
                if (particleFieldPass_->liquidWritesGeometry())
                    pass.use(g.importMemory(kSceneGeometry),
                             rg::Access{VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                        VK_IMAGE_LAYOUT_UNDEFINED, true});
            }
            // The interop snapshot and the device-side instanceCount publish.
            {
                auto pass = g.addPass("fields.counts", [this](VkCommandBuffer c) {
                    THREEPP_CPUPROF("frame.M3_instExpandRec");
                    recordParticleFieldCounts(c);
                });
                particleFieldPass_->declareCounts(pass, fields);
            }
            // Clear + splat each dust field into its world-anchored volume,
            // ahead of every view's froxel pass.
            if (particleFieldPass_->densityActive()) {
                auto pass = g.addPass("fields.density", [this, f](VkCommandBuffer c) {
                    THREEPP_CPUPROF("frame.M3_instExpandRec");
                    recordParticleDensityScatter(c, f);
                });
                particleFieldPass_->declareDensityScatter(g, pass, fields);
            }
}

void VulkanRenderer::Impl::useParticleFields(rg::RenderGraph& g, rg::PassBuilder& pass, bool draws) {
            if (!particleFieldPass_) return;
            pass.use(g.importMemory(kParticleFields),
                     draws ? rg::Access{VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                                        VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                        VK_IMAGE_LAYOUT_UNDEFINED, false}
                           : rg::Access{rg::kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                        VK_IMAGE_LAYOUT_UNDEFINED, false});
}

void VulkanRenderer::Impl::addDeformAndTlasPasses(rg::RenderGraph& g) {
            // Cross-frame order for the in-place writes below is the graph's
            // entry barrier: the TLAS, its storage and refit scratch, and every
            // deformer's BLAS and vertex buffers are ONE object shared by both
            // frames in flight, rebuilt in place, and the entry barrier orders
            // this frame's first pass after everything the queue held (the
            // previous frame's ray queries, lidar trace and builds included).
            //
            // Every deformer writes kSceneGeometry: vertex data by copy and by
            // compute, then its BLAS by AS build, with its own barriers between
            // those steps. The TLAS refit and the raster and ray-query passes
            // after it read it.
            const rg::BufferHandle geom = g.importMemory(kSceneGeometry);
            const rg::Access deform{VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                            ctx->asBuildStage2(),
                                    VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                                            VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                            VK_ACCESS_2_SHADER_READ_BIT |
                                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                            ctx->asReadAccess2() |
                                            ctx->asWriteAccess2(),
                                    VK_IMAGE_LAYOUT_UNDEFINED, true};

            // ── Graduated per-frame dynamic plain meshes ───────────────────
            // CPU deformers that rebake their vertices every frame (Flock's
            // merged bird mesh) — staging upload + vertex/normal copies +
            // batched BLAS refit. The drain-based refreshGeomBlasBatch now only
            // serves genuinely occasional edits.
            if (!pendingDynamicGeomRefits_.empty() || !pendingDynamicPrevResyncs_.empty()) {
                g.addPass("deform.dynGeom", [this](VkCommandBuffer c) { recordDynamicGeomRefits(c); })
                        .use(geom, deform);
            }

            // ── Morphed meshes without a skeleton ──────────────────────────
            // The CPU-blended pose: staging copies + one BLAS build each.
            if (!pendingMorphUploads_.empty()) {
                g.addPass("deform.morph", [this](VkCommandBuffer c) { recordMorphUploads(c); })
                        .use(geom, deform);
            }

            // ── Skinned meshes / PhysX soft bodies (tet skinning) ──────────
            if (!pendingSkinnedRebuilds_.empty() && skinning_) {
                g.addPass("deform.skin", [this](VkCommandBuffer c) { recordSkinnedDeforms(c); })
                        .use(geom, deform);
            }
            if (!pendingTetRebuilds_.empty() && tetSkinning_) {
                g.addPass("deform.tet", [this](VkCommandBuffer c) { recordTetDeforms(c); })
                        .use(geom, deform);
            }

            // ── DisplacedMesh (FFT water) update + BLAS rebuild ─────────────
            // recordDisplacedDeform issues the cascade FFT chain, the
            // water_displace + world-foam dispatches, the height-field readback
            // copies (mirrored to the CPU one frame later at stage time) and the
            // in-place BLAS rebuild, with its internal barriers. The deferred
            // shade samples the fine cascade's height and the foam accumulator
            // through its descriptors, so those are declared as images.
            if (!pendingDisplacedDeforms_.empty() && waterDisplace_) {
                auto pass = g.addPass("deform.water", [this](VkCommandBuffer c) {
                    bool timed = true;// TP_Ocean* slots: first displaced mesh only
                    for (auto& [dmPtr, stPtr, tsec] : pendingDisplacedDeforms_) {
                        recordDisplacedDeform(c, *dmPtr, *stPtr, tsec, timed);
                        timed = false;
                    }
                    pendingDisplacedDeforms_.clear();
                });
                pass.use(geom, deform);
                const rg::Access oceanOut{VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                                          VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                                  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                                                  VK_ACCESS_2_TRANSFER_READ_BIT,
                                          VK_IMAGE_LAYOUT_GENERAL, true};
                for (auto& [dmPtr, stPtr, tsec] : pendingDisplacedDeforms_) {
                    const auto& st = *stPtr;
                    for (uint32_t i = 0; i < 3; ++i) {
                        if (!(st.cascadeMask & (1u << i)) || !st.cascades[i].dyn) continue;
                        pass.use(g.importImage("ocean.ht", st.cascades[i].dyn->ht().image,
                                               VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_GENERAL),
                                 oceanOut);
                        pass.use(g.importImage("ocean.displacement", st.cascades[i].dyn->displacement().image,
                                               VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_GENERAL),
                                 oceanOut);
                    }
                    if (st.wake) {
                        for (const VkImage img : st.wake->image) {
                            pass.use(g.importImage("ocean.wake", img, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                                   VK_IMAGE_LAYOUT_GENERAL),
                                     oceanOut);
                        }
                        if (st.wake->rippleRes > 0u) {
                            pass.use(g.importImage("ocean.wake.ripples", st.wake->slopeImage, VK_IMAGE_ASPECT_COLOR_BIT,
                                                   st.wake->rippleMips, VK_IMAGE_LAYOUT_GENERAL),
                                     oceanOut);
                            pass.use(g.importImage("ocean.wake.spectrum", st.wake->ampImage, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                                   VK_IMAGE_LAYOUT_GENERAL),
                                     oceanOut);
                        }
                    }
                }
            }

            // ── Thrown water (ParticleField::Spray) ─────────────────────────
            // After the sea it is thrown from and falls back on: it samples the cascades the deform pass left.
            if (particleFieldPass_ && particleFieldPass_->sprayActive()) {
                auto pass = g.addPass("fields.spray", [this](VkCommandBuffer c) {
                    gpuTimings_->begin(c, vulkan::TP_Spray, currentFrame);
                    std::vector<vulkan::SprayGpuLamp> lamps;
                    lamps.reserve(clusterCollect_.size());
                    for (const GpuClusterLight& l : clusterCollect_) {
                        const bool spot = l.type > 0.5f;
                        lamps.push_back({{l.position[0], l.position[1], l.position[2], l.range},
                                         {l.color[0], l.color[1], l.color[2], l.decay},
                                         {l.direction[0], l.direction[1], l.direction[2], spot ? 1.f : 0.f},
                                         {l.cosAngleOuter, l.cosAngleInner, 0.f, 0.f}});
                    }
                    particleFieldPass_->recordSpray(c, envImage.view, envImage.sampler, envImage.mipLevels, lamps);
                    gpuTimings_->end(c, vulkan::TP_Spray, currentFrame);
                });
                particleFieldPass_->declareSpray(g, pass, g.importMemory(kParticleFields));
                pass.use(geom, rg::Access{VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                          VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                                          VK_IMAGE_LAYOUT_UNDEFINED, false});
            }

            // ── GrassMesh wind deform (GPU) + BLAS refit ────────────────────
            // recordGrassDeform issues the grass_wind dispatch + a compute→AS
            // barrier + the in-place BLAS refit per mesh, ahead of the "tlas"
            // pass. Each deform first copies the pose the field shows into its
            // previous pose (motion vectors); a field the distance gate froze
            // this frame gets that copy alone, once.
            if ((!pendingGrassDeforms_.empty() || grassPrevSettlePending()) && grassWind_) {
                g.addPass("deform.grass", [this](VkCommandBuffer c) {
                     recordGrassPrevSettles(c);
                     for (auto& [gm, st] : pendingGrassDeforms_) recordGrassDeform(c, *gm, *st);
                     pendingGrassDeforms_.clear();
                 }).use(geom, deform);
            }

            // The swaying instances' rows and, for a refit, their transforms
            // (VulkanCoreSway.cpp), after the CPU's fill and tlas_gen.comp.
            if (swayRowDispatch_ > 0u || swayTlasPatch_ > 0u) {
                auto pass = g.addPass("sway", [this](VkCommandBuffer c) { recordSway(c, currentFrame); });
                swayPass_->declare(g, pass, currentFrame);
            }

            // ── Per-frame TLAS refit ────────────────────────────────────────
            // Recorded here (after every deformable BLAS rebuild above) instead
            // of a mid-frame one-shot drain in ensureSceneBuilt — this is what
            // removes the resolution-scaled stall (the old drain blocked on the
            // previous frame's path trace). Its readers — every ray query in a
            // compute shader (shade, rtao, probes, froxels, particle lighting)
            // — declare the TLAS through their descriptor sets.
            if (!ctx->rayQuerySupported()) pendingTlasRefit_ = false;// no TLAS
            if (pendingTlasRefit_) {
                auto pass = g.addPass("tlas", [this](VkCommandBuffer c) {
                    gpuTimings_->begin(c, vulkan::TP_TlasRefit, currentFrame);
                    recordTlasRefit(c, pendingTlasInstances_, pendingTlasFullBuild_);
                    gpuTimings_->end(c, vulkan::TP_TlasRefit, currentFrame);
                    pendingTlasRefit_ = false;
                });
                pass.use(g.importMemory(kSceneGeometry),
                         rg::Access{ctx->asBuildStage2(),
                                    ctx->asReadAccess2(),
                                    VK_IMAGE_LAYOUT_UNDEFINED, false});
                // The instance buffer, when tlas_gen.comp or the sway patch
                // wrote part of it.
                if (tlasGenActive_ || swayTlasPatch_ > 0u) {
                    pass.use(g.importBuffer("tlas.instances", tlasInstancesBuffers[currentFrame].handle),
                             rg::Access{ctx->asBuildStage2(), VK_ACCESS_2_SHADER_READ_BIT | ctx->asReadAccess2(),
                                        VK_IMAGE_LAYOUT_UNDEFINED, false});
                }
                pass.use(g.importBuffer("tlas", tlasBuffer.handle),
                         rg::Access{ctx->asBuildStage2(),
                                    ctx->asReadAccess2() |
                                            ctx->asWriteAccess2(),
                                    VK_IMAGE_LAYOUT_UNDEFINED, true});
            }
}

// ── Skinned-mesh GPU pipeline ───────────────────────────────────────────────
// ensureSceneBuilt populated pendingSkinnedRebuilds_ with the states whose
// bones or morph weights changed this frame and uploaded the new bone matrices
// (and active morph targets) to each state's host-visible ring slot.
// Recorded: prevVertex snapshot → barrier → one skinning dispatch per state
// (morph, then skin) → barrier → one BLAS rebuild per state. The
// BLAS rebuild reads the deformed vertex/normal buffers the dispatch just
// wrote; the graph orders the TLAS refit and the frame's readers after it.
void VulkanRenderer::Impl::recordSkinnedDeforms(VkCommandBuffer cb) {
            // ── Step 1: snapshot current vertex → prevVertex ──────────
            // Before the skinning compute overwrites vertex with frame
            // N's deformed positions, copy what's there (frame N-1's
            // positions) into prevVertex, which the raster G-buffer's motion
            // vectors read (DrawInfo::prevPosAddr).
            for (auto* st : pendingSkinnedRebuilds_) {
                if (st->blas->prevVertex.handle == VK_NULL_HANDLE) continue;
                VkBufferCopy region{};
                region.size = VkDeviceSize(st->vertexCount) * 3u * sizeof(float);
                vkCmdCopyBuffer(cb, st->blas->vertex.handle,
                                st->blas->prevVertex.handle, 1, &region);
            }
            // Transfer write → compute storage write (for vertex, which
            // the skinning dispatch will now overwrite). The ray-tracing
            // stages in the destination served a closest-hit reader of
            // prevVertex that no longer exists; its reader now is the raster
            // G-buffer, which the frame graph orders.
            {
                VkMemoryBarrier2 mb{};
                mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                mb.srcStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
                mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                mb.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                   ctx->rtShaderStage2();
                mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                   VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                VkDependencyInfo dep{};
                dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers    = &mb;
                vkCmdPipelineBarrier2(cb, &dep);
            }

            skinning_->bindPipeline(cb);
            for (auto* st : pendingSkinnedRebuilds_) {
                // The set for the slot refreshSkinnedBlas wrote this frame.
                skinning_->recordDispatch(cb, st->skinDescSet[st->boneSlot],
                                          st->vertexCount, st->morphActiveCount);
            }

            // Compute write → AS build read + vertex attribute read +
            // shader storage read. Single global memory barrier covers
            // every pending mesh.
            {
                VkMemoryBarrier2 mb{};
                mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                mb.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                mb.dstStageMask  = ctx->asBuildStage2() |
                                   VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
                                   ctx->rtShaderStage2();
                // An AS build reads its vertex input as SHADER_READ at the build
                // stage (not AS_READ, which is the structure and scratch); without
                // it sync validation reports the build racing the write.
                mb.dstAccessMask = ctx->asReadAccess2() |
                                   VK_ACCESS_2_SHADER_READ_BIT |
                                   VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                VkDependencyInfo dep{};
                dep.sType               = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dep.memoryBarrierCount  = 1;
                dep.pMemoryBarriers     = &mb;
                vkCmdPipelineBarrier2(cb, &dep);
            }

            // BLAS rebuild per state — refit (MODE_UPDATE) by default,
            // with periodic full rebuild every kBlasFullRebuildInterval
            // frames to keep the BVH balanced under articulated motion.
            // Persistent scratch is sized to buildScratchSize, which is
            // always >= updateScratchSize, so the same buffer serves both.
            for (auto* st : pendingSkinnedRebuilds_) {
                // An update must name the primitive count its source was built
                // with, so a moved draw range is a full build.
                const bool fullRebuild = blasRebuildThisFrame_ ||
                        st->primitiveCount != st->blas->blasBuiltPrims ||
                        st->blasRefitCounter >=
                        SkinnedMeshState::kBlasFullRebuildInterval;
                st->blasRefitCounter = fullRebuild ? 0u
                                                   : (st->blasRefitCounter + 1u);
                st->blas->blasBuiltPrims = st->primitiveCount;
                VkAccelerationStructureGeometryTrianglesDataKHR triData{};
                triData.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                triData.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
                triData.vertexData.deviceAddress = st->blas->vertex.address;
                triData.vertexStride = 3 * sizeof(float);
                triData.maxVertex    = st->vertexCount - 1;
                if (st->indexed) {
                    triData.indexType = VK_INDEX_TYPE_UINT32;
                    triData.indexData.deviceAddress = st->blas->index.address;
                } else {
                    triData.indexType = VK_INDEX_TYPE_NONE_KHR;
                }
                VkAccelerationStructureGeometryKHR blasGeom{};
                blasGeom.sType         = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
                blasGeom.geometryType  = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                blasGeom.geometry.triangles = triData;
                blasGeom.flags         = 0;
                VkAccelerationStructureBuildGeometryInfoKHR blasBuild{};
                blasBuild.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
                blasBuild.type  = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                blasBuild.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                                  VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
                blasBuild.mode  = fullRebuild
                        ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR
                        : VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
                blasBuild.geometryCount = 1;
                blasBuild.pGeometries   = &blasGeom;
                blasBuild.srcAccelerationStructure =
                        fullRebuild ? VK_NULL_HANDLE : st->blas->as;
                blasBuild.dstAccelerationStructure = st->blas->as;
                blasBuild.scratchData.deviceAddress = st->blasScratch.address;
                VkAccelerationStructureBuildRangeInfoKHR range{};
                range.primitiveCount = st->primitiveCount;
                const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;
                if (ctx->rayQuerySupported()) ctx->rt().cmdBuildAccelerationStructures(cb, 1, &blasBuild, &pRange);
            }

            pendingSkinnedRebuilds_.clear();
}

// ── Tet-skinning (PhysX soft bodies) — same structure as the skinned pass:
// prevVertex snapshot → barrier → tet_skinning dispatch → barrier → BLAS refit.
// Separate pipeline + pending list. A SoftMesh, a River and Hair go the same way, with
// their solvers (SoftMeshSolver, RiverSolver, HairSolver) in the dispatch's place.
void VulkanRenderer::Impl::recordTetDeforms(VkCommandBuffer cb) {
            // The surfaces that have other triangles now (stageSoftSurface). The
            // last frame may still draw and trace the old ones.
            if (std::any_of(pendingTetRebuilds_.begin(), pendingTetRebuilds_.end(), [](const auto* st) { return st->surfaceDue; })) {
                VkMemoryBarrier2 mb{};
                mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                mb.srcStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                mb.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
                mb.dstStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
                mb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                VkDependencyInfo dep{};
                dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers    = &mb;
                vkCmdPipelineBarrier2(cb, &dep);
                for (const auto* st : pendingTetRebuilds_) {
                    if (!st->surfaceDue) continue;
                    VkBufferCopy region{};
                    for (const auto* to : {&st->blas->index, &st->blas->uv, &st->blas->color}) {
                        region.size = to->size;
                        if (region.size > 0) vkCmdCopyBuffer(cb, st->surface[st->surfaceSlot].handle, to->handle, 1, &region);
                        region.srcOffset += region.size;
                    }
                }
                mb.srcStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
                mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                mb.dstStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
                vkCmdPipelineBarrier2(cb, &dep);
            }
            for (auto* st : pendingTetRebuilds_) {
                if (st->blas->prevVertex.handle == VK_NULL_HANDLE) continue;
                VkBufferCopy region{};
                // of hair, the strands that are drawn
                const auto vertices = st->hair ? static_cast<uint32_t>(st->hair->model->live * st->hair->model->model->points * 2) : st->vertexCount;
                region.size = VkDeviceSize(vertices) * 3u * sizeof(float);
                vkCmdCopyBuffer(cb, st->blas->vertex.handle,
                                st->blas->prevVertex.handle, 1, &region);
            }
            {
                VkMemoryBarrier2 mb{};
                mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                mb.srcStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
                mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                mb.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                   ctx->rtShaderStage2();
                mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                   VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                VkDependencyInfo dep{};
                dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers    = &mb;
                vkCmdPipelineBarrier2(cb, &dep);
            }

            std::vector<vulkan::SoftMeshState*> soft;
            std::vector<vulkan::RiverState*> rivers;
            std::vector<vulkan::HairState*> hairs;
            for (auto* st : pendingTetRebuilds_) {
                if (!st->soft) continue;
                st->soft->outPos   = st->blas->vertex.address;
                st->soft->outNrm   = st->blas->normal.address;
                st->soft->outPrev  = st->blas->prevVertex.address;
                st->soft->outPos2  = 0;
                st->soft->outNrm2  = 0;
                st->soft->outPrev2 = 0;
            }
            for (auto* st : pendingTetRebuilds_) {
                if (!st->insideOf) continue;
                const auto body = softBodies_.find(st->insideOf);
                if (body == softBodies_.end()) continue;
                body->second->state.outPos2  = st->blas->vertex.address;
                body->second->state.outNrm2  = st->blas->normal.address;
                body->second->state.outPrev2 = st->blas->prevVertex.address;
            }
            for (auto* st : pendingTetRebuilds_) {
                if (st->soft) soft.push_back(st->soft);
                if (st->river) rivers.push_back(st->river.get());
                if (st->hair) hairs.push_back(st->hair.get());
            }
            if (!soft.empty()) softMeshes_->record(cb, soft);
            if (!rivers.empty()) rivers_->record(cb, rivers);
            if (!hairs.empty()) hairs_->record(cb, hairs);
            tetSkinning_->bindPipeline(cb);
            for (auto* st : pendingTetRebuilds_) {
                if (!st->soft && !st->insideOf && !st->river && !st->hair) tetSkinning_->recordDispatch(cb, st->tetDescSet[st->tetPosSlot], st->vertexCount);
            }

            {
                VkMemoryBarrier2 mb{};
                mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                mb.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                mb.dstStageMask  = ctx->asBuildStage2() |
                                   VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
                                   ctx->rtShaderStage2();
                // An AS build reads its vertex input as SHADER_READ at the build
                // stage (not AS_READ, which is the structure and scratch); without
                // it sync validation reports the build racing the write.
                mb.dstAccessMask = ctx->asReadAccess2() |
                                   VK_ACCESS_2_SHADER_READ_BIT |
                                   VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                VkDependencyInfo dep{};
                dep.sType               = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dep.memoryBarrierCount  = 1;
                dep.pMemoryBarriers     = &mb;
                vkCmdPipelineBarrier2(cb, &dep);
            }

            for (auto* st : pendingTetRebuilds_) {
                const bool fullRebuild = blasRebuildThisFrame_ || std::exchange(st->surfaceDue, false) ||
                        st->primitiveCount != st->blas->blasBuiltPrims ||// see the skinned refit
                        st->blasRefitCounter >= TetMeshState::kBlasFullRebuildInterval;
                st->blasRefitCounter = fullRebuild ? 0u : (st->blasRefitCounter + 1u);
                st->blas->blasBuiltPrims = st->primitiveCount;
                VkAccelerationStructureGeometryTrianglesDataKHR triData{};
                triData.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                triData.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
                triData.vertexData.deviceAddress = st->blas->vertex.address;
                triData.vertexStride = 3 * sizeof(float);
                triData.maxVertex    = st->vertexCount - 1;
                if (st->indexed) {
                    triData.indexType = VK_INDEX_TYPE_UINT32;
                    triData.indexData.deviceAddress = st->blas->index.address;
                } else {
                    triData.indexType = VK_INDEX_TYPE_NONE_KHR;
                }
                VkAccelerationStructureGeometryKHR blasGeom{};
                blasGeom.sType         = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
                blasGeom.geometryType  = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                blasGeom.geometry.triangles = triData;
                blasGeom.flags         = 0;
                VkAccelerationStructureBuildGeometryInfoKHR blasBuild{};
                blasBuild.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
                blasBuild.type  = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                blasBuild.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                                  VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
                blasBuild.mode  = fullRebuild
                        ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR
                        : VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
                blasBuild.geometryCount = 1;
                blasBuild.pGeometries   = &blasGeom;
                blasBuild.srcAccelerationStructure =
                        fullRebuild ? VK_NULL_HANDLE : st->blas->as;
                blasBuild.dstAccelerationStructure = st->blas->as;
                blasBuild.scratchData.deviceAddress = st->blasScratch.address;
                VkAccelerationStructureBuildRangeInfoKHR range{};
                range.primitiveCount = st->primitiveCount;
                const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;
                if (ctx->rayQuerySupported()) ctx->rt().cmdBuildAccelerationStructures(cb, 1, &blasBuild, &pRange);
            }

            pendingTetRebuilds_.clear();
}

// ── G-buffer stage, as render-graph passes ──────────────────────────────────
// Runs ahead of any ray-query work so the G-buffer is ready when the deferred
// shade reads primary visibility. Three recorders, each keeping the barriers
// between its own commands; addGbufferPasses declares what each one leaves
// behind so the graph orders them against the rest of the frame. The render
// passes (and the MSAA depth resolve / overlay prepass) transition their
// attachments themselves, so those are declared with layout UNDEFINED and the
// finalLayout they leave the image in.

void VulkanRenderer::Impl::recordGbufferRaster(VkCommandBuffer cb) {
            gpuTimings_->begin(cb, TP_RasterGbuf, currentFrame);
            const bool occlMsaa = gbufMsaaSamples_ > 1 &&
                                  view().rasterGbufs[currentFrame].framebufferMS != VK_NULL_HANDLE;
            const VkRenderPass  occlA  = occlMsaa ? occlRenderPassAMS_ : occlRenderPassA_;
            const VkRenderPass  occlB  = occlMsaa ? occlRenderPassBMS_ : occlRenderPassB_;
            const VkFramebuffer occlFb = occlMsaa ? view().rasterGbufs[currentFrame].framebufferMS
                                                  : view().rasterGbufs[currentFrame].framebuffer;
            // Secondaries always take the plain pass: occlusion culling is
            // primary-only by scope, and occl_/occlHiz_ are single shared
            // instances — a secondary recording them would clobber the
            // primary's phase buffers and HiZ pyramid.
            // Virtualized geometry's clusters take the two phases with or
            // without occlusion culling (clusterPhases); without it the other
            // meshes all draw in pass A.
            const bool clusterPhases = clustersDrawThisFrame_ && clusterPass_ && clusterPass_->twoPhase();
            if (!view().secondary && byTriangleThisFrame_) {
                recordGbufferByTriangle(cb);
            } else if (!view().secondary && (occlActiveThisFrame_ || clusterPhases) && occlA != VK_NULL_HANDLE &&
                occlFb != VK_NULL_HANDLE) {
                // ── Two-phase occlusion culling ────────────────────────
                // Filter to last frame's visible set → pass A → farthest
                // HiZ from its depth (the raw MS attachment under MSAA —
                // its samples reduce at mip 0) → AABB test → pass B draws
                // only the newly visible. rasterGbufMs (this timing
                // scope) covers the whole sequence, so the on/off
                // comparison measures like for like.
                const VkBuffer source = view().indirectCmdBuffers[currentFrame].handle;
                RasterPart first;
                first.commands = source;
                if (occlActiveThisFrame_) {
                    occl_->recordFilter(cb, currentFrame, prepOut().indirectTotalDraws);
                    first.commands = occl_->phase1Buffer();
                }
                recordRasterGbufPassInternal(cb, currentFrame, occlA, occlFb, occlMsaa, first);
                occlHiz_->record(cb, currentFrame);
                vgeoHizBuilt_           = pyramidCamera();
                vgeoHizBuiltGeneration_ = occlHiz_->generation();
                if (occlActiveThisFrame_) {
                    occl_->recordCullTest(cb, currentFrame, prepOut().indirectTotalDraws,
                                          occlHiz_->mips(), renderExtent());
                }
                if (clusterPhases) clusterPass_->recordSecond(cb, currentFrame);
                // The pyramid build sampled pass A's depth; pass B loads and
                // writes the same attachments. Its render pass carries the
                // single pass's subpass dependencies (see
                // createOcclRenderPasses), which know nothing of that compute
                // read, so it is ordered here.
                {
                    VkMemoryBarrier2 mb{};
                    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                    mb.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    mb.srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
                    mb.dstStageMask  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                       VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                    mb.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                    VkDependencyInfo dep{};
                    dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                    dep.memoryBarrierCount = 1;
                    dep.pMemoryBarriers    = &mb;
                    vkCmdPipelineBarrier2(cb, &dep);
                }
                RasterPart second;
                second.clear     = false;
                second.commands  = occlActiveThisFrame_ ? occl_->phase2Buffer() : VK_NULL_HANDLE;
                second.last[0]   = first.commands;
                second.last[1]   = second.commands;
                second.particles = false;
                second.clusters  = clusterPhases ? RasterPart::Second : RasterPart::None;
                recordRasterGbufPassInternal(cb, currentFrame, occlB, occlFb, occlMsaa, second);
            } else {
                recordRasterGbufPass(cb, currentFrame);
            }
            gpuTimings_->end(cb, TP_RasterGbuf, currentFrame);
}

void VulkanRenderer::Impl::recordGbufferMsaaResolve(VkCommandBuffer cb) {
            // ── MSAA dominant-sample resolve ────────────────────────────
            // Only when setGbufferMsaa(2|4) is active. The MSAA render
            // pass's own subpass dependency (createRasterGbufRenderPassMS
            // deps[1]) already makes the MS attachments visible to
            // COMPUTE, so gbuf_resolve.comp can read them with no extra
            // barrier. Its writes then need: compute->compute (the
            // depth-resolve fragment shader reads idsResolved) and
            // compute->{fragment,everyone-else} (the resolved colour
            // images + resolved depth feed every existing G-buffer
            // consumer downstream).
            // !secondary: defense in depth — a secondary never gets a
            // framebufferMS (createRasterGbufImages gates it), and the
            // shared gbufResolve_ sets name the PRIMARY's images, so
            // resolving here for a secondary would read the wrong view.
            if (!view().secondary && gbufMsaaSamples_ > 1 && gbufResolve_ &&
                view().rasterGbufs[currentFrame].framebufferMS != VK_NULL_HANDLE) {
                const VkExtent2D resExt = {view().rasterGbufs[currentFrame].width, view().rasterGbufs[currentFrame].height};
                gpuTimings_->begin(cb, TP_GbufResolve, currentFrame);

                // The 5 resolved colour images rest at SHADER_READ_ONLY_
                // OPTIMAL (every existing consumer's expected layout,
                // same as the msaa=1 render pass's own finalLayout) —
                // gbuf_resolve.comp's imageStore needs GENERAL. Flip to
                // GENERAL for the duration of the compute write, then
                // back below.
                {
                    VkImage resolveImgs[5] = {
                            view().rasterGbufs[currentFrame].normal.image, view().rasterGbufs[currentFrame].motion.image,
                            view().rasterGbufs[currentFrame].ids.image, view().rasterGbufs[currentFrame].uv.image,
                            view().rasterGbufs[currentFrame].albedo.image};
                    VkImageMemoryBarrier2 toGeneral[5]{};
                    for (int i = 0; i < 5; ++i) {
                        toGeneral[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                        toGeneral[i].srcStageMask  = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                                     ctx->rtShaderStage2();
                        toGeneral[i].srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
                        toGeneral[i].dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                        toGeneral[i].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                        toGeneral[i].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        toGeneral[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                        toGeneral[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        toGeneral[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        toGeneral[i].image = resolveImgs[i];
                        toGeneral[i].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                        toGeneral[i].subresourceRange.levelCount = 1;
                        toGeneral[i].subresourceRange.layerCount = 1;
                    }
                    VkDependencyInfo genDep{};
                    genDep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                    genDep.imageMemoryBarrierCount = 5;
                    genDep.pImageMemoryBarriers    = toGeneral;
                    vkCmdPipelineBarrier2(cb, &genDep);
                }

                gbufResolve_->recordComputeResolve(cb, currentFrame, resExt.width, resExt.height, gbufMsaaSamples_);

                // Compute write (resolved normal/motion/ids/uv/albedo) ->
                // fragment read (depth-resolve pass reads idsResolved for
                // the dominant index) + compute/fragment read (every
                // other consumer). Also flips the layout back to
                // SHADER_READ_ONLY_OPTIMAL — every consumer (DeferredShade,
                // TaaResolve, the shade's hybrid set, debug blit) binds these
                // as COMBINED_IMAGE_SAMPLER at that layout, same contract
                // as the msaa=1 render pass's own finalLayout.
                {
                    VkImage resolveImgs[5] = {
                            view().rasterGbufs[currentFrame].normal.image, view().rasterGbufs[currentFrame].motion.image,
                            view().rasterGbufs[currentFrame].ids.image, view().rasterGbufs[currentFrame].uv.image,
                            view().rasterGbufs[currentFrame].albedo.image};
                    VkImageMemoryBarrier2 toRead[5]{};
                    for (int i = 0; i < 5; ++i) {
                        toRead[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                        toRead[i].srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                        toRead[i].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                        toRead[i].dstStageMask  = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                                  ctx->rtShaderStage2();
                        toRead[i].dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
                        toRead[i].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                        toRead[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        toRead[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        toRead[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        toRead[i].image = resolveImgs[i];
                        toRead[i].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                        toRead[i].subresourceRange.levelCount = 1;
                        toRead[i].subresourceRange.layerCount = 1;
                    }
                    VkDependencyInfo resDep{};
                    resDep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                    resDep.imageMemoryBarrierCount = 5;
                    resDep.pImageMemoryBarriers    = toRead;
                    vkCmdPipelineBarrier2(cb, &resDep);
                }

                // Resolved depth image: UNDEFINED/SHADER_READ_ONLY (from
                // last frame) -> DEPTH_ATTACHMENT_OPTIMAL for the
                // fullscreen depth-resolve write.
                VkImageMemoryBarrier2 toDepthAtt{};
                toDepthAtt.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                toDepthAtt.srcStageMask  = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                           ctx->rtShaderStage2();
                toDepthAtt.srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
                toDepthAtt.dstStageMask  = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                           VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                toDepthAtt.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                toDepthAtt.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                toDepthAtt.newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                toDepthAtt.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                toDepthAtt.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                toDepthAtt.image = view().rasterGbufs[currentFrame].depth.image;
                toDepthAtt.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
                toDepthAtt.subresourceRange.levelCount = 1;
                toDepthAtt.subresourceRange.layerCount = 1;
                VkDependencyInfo depDep{};
                depDep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                depDep.imageMemoryBarrierCount = 1;
                depDep.pImageMemoryBarriers    = &toDepthAtt;
                vkCmdPipelineBarrier2(cb, &depDep);

                gbufResolve_->recordDepthResolve(cb, currentFrame, resExt.width, resExt.height,
                                                 view().rasterGbufs[currentFrame].depth.view);

                // DEPTH_ATTACHMENT_OPTIMAL -> DEPTH_STENCIL_READ_ONLY
                // (the layout every existing consumer — DeferredShade,
                // TaaResolve, the shade's hybrid set — expects, matching
                // the 1x render pass's own depth finalLayout).
                VkImageMemoryBarrier2 toRead{};
                toRead.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                toRead.srcStageMask  = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                toRead.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                toRead.dstStageMask  = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                       ctx->rtShaderStage2() |
                                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
                toRead.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
                toRead.oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                toRead.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
                toRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                toRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                toRead.image = view().rasterGbufs[currentFrame].depth.image;
                toRead.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
                toRead.subresourceRange.levelCount = 1;
                toRead.subresourceRange.layerCount = 1;
                VkDependencyInfo readDep{};
                readDep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                readDep.imageMemoryBarrierCount = 1;
                readDep.pImageMemoryBarriers    = &toRead;
                vkCmdPipelineBarrier2(cb, &readDep);

                gpuTimings_->end(cb, TP_GbufResolve, currentFrame);
            }
}

void VulkanRenderer::Impl::recordOverlayDepthPrepass(VkCommandBuffer cb) {
            // ── Overlay depth prepass ──────────────────────────────────
            // Fills the overlay pass's depth attachment with the
            // unjittered VP. Consumed by the post-TAA wireframe overlay
            // pass for occlusion testing. Only runs when an overlay
            // pipeline exists AND the scene actually has overlay
            // candidates this frame (else the prepass is wasted work).
            //
            // TWO FORMS. For overlay meshes, lines and sprites the scene is
            // rasterized a second time, one entry at a time, with the
            // unjittered VP (the hard edges of a wireframe against the
            // ground must not shimmer with the TAA jitter). When the only
            // candidates are ParticleField billboards the attachment is
            // filled by one fullscreen triangle that resamples the
            // G-buffer's depth instead (overlayDepthImportsGbuffer): the
            // full re-rasterization cost a 15k-entry forest 0.9 ms of GPU
            // and 1.2 ms of CPU per frame for a few dozen dust sprites.
            //
            // PRIMARY ONLY. The overlay itself is primary-only by scope,
            // and the prepass touches SHARED state: ensureOverlayMsaaImages
            // below sizes overlayMsColor_/overlayMsDepth_/overlayAaScratch_
            // to THIS view's extent and rewrites overlayInjectSet_ — a
            // single persistent set. A secondary running this re-sized
            // those to its own (smaller) extent and updated a set already
            // bound in the open command buffer, which invalidates the
            // ENTIRE buffer: every later draw silently becomes garbage
            // (corrupted gizmo/overlay, missing markers) and the submit is
            // free to end in VK_ERROR_DEVICE_LOST.
            if (!view().secondary &&
                overlayDepthPrepassPipeline != VK_NULL_HANDLE && sceneHasOverlayContent()) {
                gpuTimings_->begin(cb, TP_OverlayDepth, currentFrame);
                // Swapchain extent — the depth target is full-res so the
                // post-TAA overlay can depth-test the upscaled image.
                const VkExtent2D dext = viewOutExtent();
                // Hardware-MSAA overlay: rasterize the occluders into the
                // multisampled overlayMsDepth_ so the overlay's depth test
                // is correct PER SAMPLE (a 1-sample depth buffer would
                // quantise every overlay edge back to whole pixels and
                // throw the MSAA away). Allocated here because the prepass
                // is the first consumer in the frame; idempotent.
                ensureOverlayMsaaImages(dext);
                const bool   overlayMsaa = overlaySamples() > 1;
                VkImage      depthImg  = overlayMsaa ? overlayMsDepth_.image
                                                     : view().rasterGbufs[currentFrame].unjitDepth.image;
                VkImageView  depthView = overlayMsaa ? overlayMsDepth_.view
                                                     : view().rasterGbufs[currentFrame].unjitDepth.view;

                // UNDEFINED → DEPTH_ATTACHMENT (write). We always clear
                // each frame so the prior contents are irrelevant; the
                // initial layout is ignored under DONT_CARE-style clear.
                VkImageMemoryBarrier2 toDepth{};
                toDepth.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                toDepth.srcStageMask  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
                toDepth.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                         VK_ACCESS_2_SHADER_READ_BIT;
                toDepth.dstStageMask  = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                toDepth.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
                toDepth.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                toDepth.newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                toDepth.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                toDepth.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                toDepth.image = depthImg;
                toDepth.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
                toDepth.subresourceRange.levelCount = 1;
                toDepth.subresourceRange.layerCount = 1;
                VkDependencyInfo depToDepth{};
                depToDepth.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                depToDepth.imageMemoryBarrierCount = 1;
                depToDepth.pImageMemoryBarriers = &toDepth;
                vkCmdPipelineBarrier2(cb, &depToDepth);

                VkRenderingAttachmentInfo dDepthAtt{};
                dDepthAtt.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                dDepthAtt.imageView   = depthView;
                dDepthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                dDepthAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR;
                dDepthAtt.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
                dDepthAtt.clearValue.depthStencil = {0.0f, 0u};// reverse-Z: clear to 0 (far)

                VkRenderingInfo dRi{};
                dRi.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                dRi.renderArea.offset = {0, 0};
                dRi.renderArea.extent = dext;
                dRi.layerCount = 1;
                dRi.colorAttachmentCount = 0;
                dRi.pDepthAttachment = &dDepthAtt;

                // Split-screen: clip the overlay depth prepass to the pane
                // region. unjitDepth is full-res but the deferred-render
                // pane lands at the region's dst (size swapExt) after the
                // TAA write, so the overlay's occluder depth must be laid
                // down at the same place the color pass reads it. Both
                // default to the full frame when scissorTest is off
                // (byte-identical single-scene).
                const VkViewport dvp{float(region().dstX), float(region().dstY),
                                     float(region().swapExt.width), float(region().swapExt.height), 0.f, 1.f};
                const VkRect2D   dsc{{region().dstX, region().dstY}, region().swapExt};

                // The cheap form: the G-buffer's depth, resampled. No entry
                // is touched (and so no CPU cull result is read —
                // drawGenCullsOnGpu stays true).
                const bool     importDepth = overlayDepthImportsGbuffer();
                const size_t   entries     = lastVisibleEntries_.size();
                const unsigned pieces      = importDepth ? 1u : vulkan::par::recordChunksFor(entries);
                if (pieces > 1u) {
                    // THREEPP_VK_CPU_RECORD: the scene form's draws in runs of
                    // entries, each run recorded into its own secondary command
                    // buffer on the pool and executed here in entry order: the
                    // draws the single loop records, in the same order. A
                    // secondary inherits no state, so each sets the viewport,
                    // the scissor, the pipeline and the set again.
                    THREEPP_CPUPROF("frame.N_overlayDepthRec");
                    std::array<VkCommandBuffer, 64> secs{};
                    for (unsigned c = 0; c < pieces; ++c) secs[c] = acquireSecondaryCommandBuffer();
                    VkCommandBufferInheritanceRenderingInfo inr{};
                    inr.sType                 = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
                    inr.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;// the prepass pipeline's
                    inr.rasterizationSamples  = overlaySampleBits();
                    VkCommandBufferInheritanceInfo inh{};
                    inh.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
                    inh.pNext = &inr;
                    VkCommandBufferBeginInfo sbi{};
                    sbi.sType            = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                    sbi.flags            = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT |
                                           VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
                    sbi.pInheritanceInfo = &inh;
                    vulkan::par::runIf(true, pieces, [&](unsigned c) {
                        const VkCommandBuffer sc = secs[c];
                        check(vkBeginCommandBuffer(sc, &sbi), "vkBeginCommandBuffer (overlay depth piece)");
                        vkCmdSetViewport(sc, 0, 1, &dvp);
                        vkCmdSetScissor(sc, 0, 1, &dsc);
                        recordOverlayDepthDraws(sc, entries * c / pieces, entries * (c + 1u) / pieces);
                        check(vkEndCommandBuffer(sc), "vkEndCommandBuffer (overlay depth piece)");
                    });
                    dRi.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
                    vkCmdBeginRendering(cb, &dRi);
                    vkCmdExecuteCommands(cb, pieces, secs.data());
                } else {
                    vkCmdBeginRendering(cb, &dRi);
                    vkCmdSetViewport(cb, 0, 1, &dvp);
                    vkCmdSetScissor(cb, 0, 1, &dsc);
                    if (importDepth) {
                        recordOverlayDepthImport(cb);
                    } else {
                        THREEPP_CPUPROF("frame.N_overlayDepthRec");
                        recordOverlayDepthDraws(cb, 0, entries);
                    }
                }
                vkCmdEndRendering(cb);

                // Transition to DEPTH_STENCIL_READ_ONLY_OPTIMAL for the
                // overlay pass's read-only depth attachment.
                VkImageMemoryBarrier2 toRead{};
                toRead.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                toRead.srcStageMask  = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                toRead.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                toRead.dstStageMask  = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                toRead.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
                toRead.oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                toRead.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
                toRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                toRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                toRead.image = depthImg;
                toRead.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
                toRead.subresourceRange.levelCount = 1;
                toRead.subresourceRange.layerCount = 1;
                VkDependencyInfo depToRead{};
                depToRead.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                depToRead.imageMemoryBarrierCount = 1;
                depToRead.pImageMemoryBarriers = &toRead;
                vkCmdPipelineBarrier2(cb, &depToRead);
                gpuTimings_->end(cb, TP_OverlayDepth, currentFrame);
            }
}

void VulkanRenderer::Impl::recordOverlayDepthDraws(VkCommandBuffer cb, size_t first, size_t last) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, overlayDepthPrepassPipeline);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    rasterPipelineLayout, 0, 1,
                                    &view().rasterDescSets[currentFrame], 0, nullptr);
            // Last-entry memos, the same shape (and for the same
            // reason) as the ones the indirect draw builder keeps: an
            // InstancedMesh expands to one entry per instance, all
            // sharing a single en.mesh, so a whole instanced run
            // collapses to one BLAS resolve and one pair of buffer
            // binds; a scene of distinct meshes simply always misses
            // and pays a pointer compare. Keying on en.mesh is exact —
            // resolveBlasForEntry dispatches on en.mesh's cached type
            // flags and looks up by en.mesh (or by its geometry), and
            // none of the caches it reads are mutated inside this loop.
            // The bind cache is a SEPARATE key because blasCache is
            // keyed by geometry: two distinct meshes sharing one
            // BufferGeometry resolve to the same record and so to the
            // same handles. Both live HERE, inside the render-pass
            // instance, so no bind state is ever assumed to survive
            // into the next frame's command buffer — this loop is the
            // only thing that binds vertex/index buffers in the pass.
            const Mesh*       memoMesh = nullptr;
            const BlasRecord* memoRec  = nullptr;
            VkBuffer          boundVtx = VK_NULL_HANDLE;
            VkBuffer          boundIdx = VK_NULL_HANDLE;
            VkIndexType       boundIdxType = VK_INDEX_TYPE_UINT32;
            for (size_t i = first; i < last; ++i) {
                const auto& en = lastVisibleEntries_[i];
                if (en.isOverlay) continue;// overlay meshes drawn by overlay pass instead
                if (en.sensorOnly) continue;// primary-only pass, and the primary never sees them
                // Frustum cull, same lever as the gbuf prepass — read
                // from THIS view's results. The overlay only ever runs
                // for the primary, and this is the reader that a shared
                // cull bit would have fed the last secondary's answer.
                if (!viewCulled(i)) continue;
                // ParticleField: its BlasRecord is the MeshRepr PROXY,
                // and this fixed-function pass has no per-particle
                // vertex stage — drawing it here would put ONE proxy at
                // the field origin into the overlay depth buffer. Phase
                // 1's answer is that particles do not occlude overlay
                // meshes; the alternative is a second particle pipeline
                // for a depth-only pass, which no consumer has asked for.
                if (en.isParticleField) continue;
                // A LOD crossfade's pair occludes overlays as one level,
                // the one the shadows see (lodFadeCasts).
                if (i < entryLodFade_.size() && !lodFadeCasts(entryLodFade_[i])) continue;
                // Below the skips: the resolve is a pure lookup, so a
                // culled entry has no reason to pay for it. It cannot
                // stale the memo either — the answer depends only on
                // en.mesh, never on which entries came before.
                if (en.mesh != memoMesh) {
                    memoMesh = en.mesh;
                    memoRec  = resolveBlasForEntry(en);
                }
                const BlasRecord* rec = memoRec;
                if (!rec || rec->vertex.handle == VK_NULL_HANDLE) continue;

                struct PC {
                    float    model[16];
                    uint32_t instanceCustomIndex;
                    uint32_t flags;
                    uint32_t _pad0;
                    uint32_t _pad1;
                } pcDepth{};
                std::memcpy(pcDepth.model, en.worldMatrix.data(), 64);
                pcDepth.instanceCustomIndex = static_cast<uint32_t>(i);
                pcDepth.flags = 0u;
                vkCmdPushConstants(cb, rasterPipelineLayout,
                                   VK_SHADER_STAGE_VERTEX_BIT,
                                   0, sizeof(pcDepth), &pcDepth);

                if (rec->vertex.handle != boundVtx) {
                    VkBuffer     vbufs[1] = {rec->vertex.handle};
                    VkDeviceSize voffs[1] = {0};
                    vkCmdBindVertexBuffers(cb, 0, 1, vbufs, voffs);
                    boundVtx = rec->vertex.handle;
                }
                // Element counts come off the record, not off the CPU
                // attribute: the snapshot was taken by buildBlasFor
                // against the very buffers bound above (every state
                // that owns a BlasRecord — skinned, tet, displaced,
                // grass, morphed — gets it from that one funnel), so
                // the count can never describe more elements than the
                // buffer holds. idxAttr->count() can, on a frame where
                // the app grew the array and the BLAS refresh has not
                // run yet. It also drops two by-value shared_ptr
                // returns and a string-keyed attribute lookup per
                // entry, which is the whole point at instance counts.
                if (rec->index.handle != VK_NULL_HANDLE) {
                    // Packed static records store uint16 indices (bit 3).
                    const VkIndexType itype = (rec->packedMask & kPackedIndex16) ? VK_INDEX_TYPE_UINT16
                                                                     : VK_INDEX_TYPE_UINT32;
                    if (rec->index.handle != boundIdx || itype != boundIdxType) {
                        vkCmdBindIndexBuffer(cb, rec->index.handle, 0, itype);
                        boundIdx     = rec->index.handle;
                        boundIdxType = itype;
                    }
                    if (rec->indexCount > 0u) {
                        vkCmdDrawIndexed(cb, rec->indexCount, 1, 0, 0, 0);
                    }
                } else if (rec->vertexCount > 0u) {
                    vkCmdDraw(cb, rec->vertexCount, 1, 0, 0);
                }
            }
}


bool VulkanRenderer::Impl::gbufferMsaaResolveActive() {
            return !view().secondary && gbufMsaaSamples_ > 1 && gbufResolve_ &&
                   view().rasterGbufs[currentFrame].framebufferMS != VK_NULL_HANDLE;
}

bool VulkanRenderer::Impl::overlayDepthPrepassActive() {
            return !view().secondary && overlayDepthPrepassPipeline != VK_NULL_HANDLE &&
                   sceneHasOverlayContent();
}

// ── The prepass's G-buffer depth import ──────────────────────────────────────
// Called while the frame graph is built (the post-fence window of this frame
// slot, before anything is recorded): the set for THIS slot cannot be in
// flight, so rewriting it is safe where a set shared across slots would be
// VUID-vkUpdateDescriptorSets-None-03047 material. Rewritten only when the
// G-buffer depth view actually changed (a resize / render-scale realloc) —
// by serial, since a reallocated view can keep its handle value.
void VulkanRenderer::Impl::prepareOverlayDepthImport() {
            const auto&    gb     = view().rasterGbufs[currentFrame];
            const uint64_t serial = std::max(vulkan::imageViewSerial(gb.depth.view), vulkan::imageViewSerial(gb.ids.view));
            if (overlayDepthImportSerials_[currentFrame] == serial) return;
            const std::array<VkDescriptorImageInfo, 2> ii{{
                    {overlayDepthImportSampler_, gb.depth.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL},
                    {overlayDepthImportSampler_, gb.ids.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}}};
            std::array<VkWriteDescriptorSet, 2> w{};
            for (uint32_t b = 0; b < w.size(); ++b) {
                w[b].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[b].dstSet          = overlayDepthImportSets_[currentFrame];
                w[b].dstBinding      = b;
                w[b].descriptorCount = 1;
                w[b].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                w[b].pImageInfo      = &ii[b];
            }
            vulkan::updateDescriptorSets(ctx->device(), static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
            overlayDepthImportSerials_[currentFrame] = serial;
}

// The entries the overlay pass draws, gathered from the spans of the kind
// (SpanKinds: isOverlay and isParticle are uniform across a span's expansion).
void VulkanRenderer::Impl::overlaySpanEntries(bool particle) {
            overlayEntryScratch_.clear();
            for (const uint32_t s : particle ? spanKinds_.particle : spanKinds_.overlay) {
                const auto& sp = entrySpans_[s];
                if (sp.first >= lastVisibleEntries_.size()) continue;
                const auto& head = lastVisibleEntries_[sp.first];
                // Overlays are the primary's: not one that only another view's camera sees.
                if (!head.mesh || !layersShown(*head.mesh, primaryLayers_)) continue;
                const uint32_t end = std::min<uint32_t>(sp.first + sp.count,
                                                        static_cast<uint32_t>(lastVisibleEntries_.size()));
                for (uint32_t i = sp.first; i < end; ++i) overlayEntryScratch_.push_back(i);
            }
}

// Inside the prepass's render-pass instance, with its viewport and scissor
// already set to the pane: one fullscreen triangle, the depth written through
// gl_FragDepth (overlay_depth_import.frag).
void VulkanRenderer::Impl::recordOverlayDepthImport(VkCommandBuffer cb) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, overlayDepthImportPipeline_);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, overlayDepthImportLayout_, 0, 1,
                                    &overlayDepthImportSets_[currentFrame], 0, nullptr);
            // overlay_depth_import.frag's ImportPush. On a frame that draws virtualized geometry the depth is pushed
            // back by the cut's error and a pixel and a half (the jitter, the resampling), at its distance; else as
            // it is.
            struct ImportPush {
                float depthRow[4];
                float pixWorld;
                float pushPx;
                float pad[2];
            } ip{};
            static_assert(sizeof(ImportPush) == 32, "overlay_depth_import.frag ImportPush drift");
            if (overlayImportsForClusters() && view().camera) {
                const auto& e = reverseZVk(view().camera->projectionMatrix).elements;// column-major
                ip.depthRow[0] = e[10];
                ip.depthRow[1] = e[14];
                ip.depthRow[2] = e[11];
                ip.depthRow[3] = e[15];
                ip.pixWorld    = 2.f / (std::max(std::abs(e[5]), 1e-6f) * float(std::max(renderExtent().height, 1u)));
                ip.pushPx      = vgeoRayLiftPx_ + 1.5f;
            }
            vkCmdPushConstants(cb, overlayDepthImportLayout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ip), &ip);
            vkCmdDraw(cb, 3, 1, 0, 0);
}

void VulkanRenderer::Impl::addGbufferPasses(rg::RenderGraph& g) {
            if (rasterGbufIndirectPipeline == VK_NULL_HANDLE) return;
            const uint32_t f = currentFrame;
            auto& gb = view().rasterGbufs[f];
            view().gbufSlot   = f;
            view().gbufSerial = frameSerial_;
            constexpr auto kColor   = VK_IMAGE_ASPECT_COLOR_BIT;
            constexpr auto kDepth   = VK_IMAGE_ASPECT_DEPTH_BIT;
            constexpr auto kRO      = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            constexpr auto kDepthRO = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            constexpr auto kAtt     = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            constexpr auto kTests   = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;

            // The raster pass clears every attachment (initialLayout
            // UNDEFINED) and leaves colour in SHADER_READ_ONLY, depth in
            // DEPTH_STENCIL_READ_ONLY — also the two-phase occlusion sequence,
            // whose HiZ build and cull test read the depth in between (COMPUTE).
            const bool msFb = gbufMsaaSamples_ > 1 && gb.framebufferMS != VK_NULL_HANDLE;
            const rg::Access colorOut{kAtt | rg::kCompute, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                                      VK_IMAGE_LAYOUT_UNDEFINED, true, kRO};
            const rg::Access depthOut{kTests | rg::kCompute,
                                      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                              VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                                      VK_IMAGE_LAYOUT_UNDEFINED, true, kDepthRO};
            // The stages that read a mesh's records and vertices: the vertex stage, and in a frame drawn by triangle the
            // fragment stage that works a pixel's surface out from the corners (gbuffer_triangle.glsl).
            const VkPipelineStageFlags2 kMeshReads =
                    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                    (!view().secondary && byTriangleThisFrame_ ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VkPipelineStageFlags2{0});
            // Mesh vertex/index data (kSceneGeometry).
            const rg::Access kVertexRead{VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | kMeshReads,
                                         VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT |
                                                 VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                         VK_IMAGE_LAYOUT_UNDEFINED, false};
            // The swaying instances' rows, which the "sway" pass writes and the
            // vertex stage reads (sway_rows.glsl).
            const auto useSwayRows = [&](rg::PassBuilder& pass) {
                if (swaySpans_.empty() || !swayPass_ || swayPass_->rows(f).handle == VK_NULL_HANDLE) return;
                pass.use(g.importBuffer("sway.rows", swayPass_->rows(f).handle),
                         rg::Access{kMeshReads, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                    VK_IMAGE_LAYOUT_UNDEFINED, false});
            };
            // ── Shadow maps (ShadowMode::ShadowMaps) ───────────────────────────
            // Every cascade and lamp map of this view, before the G-buffer.
            // The maps are dead between frames (imported UNDEFINED, cleared by
            // the pass) and leave in DEPTH_ATTACHMENT; the shade, the fog and
            // the particle lighting read them through bindings 80-82 of their
            // set, in DEPTH_STENCIL_READ_ONLY, which the graph transitions to.
            if (view().shadowLive && view().shadowMaps_ && shadowPipeline_ != VK_NULL_HANDLE) {
                const auto& sm   = view().shadowMaps_->slot(f);
                auto        pass = g.addPass("shadowMaps", [this](VkCommandBuffer c) {
                    gpuTimings_->begin(c, TP_ShadowMaps, currentFrame);
                    view().shadowMaps_->record(c, currentFrame, shadowDepthPipeline_, shadowPipeline_,
                                               rasterPipelineLayout);
                    gpuTimings_->end(c, TP_ShadowMaps, currentFrame);
                });
                const rg::Access depthWrite{kTests,
                                            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                                            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, true};
                for (const auto* arr : {&sm.cascades, &sm.spots, &sm.points}) {
                    if (arr->image == VK_NULL_HANDLE) continue;
                    pass.use(g.importImage("shadowMap", arr->image, kDepth, 1, VK_IMAGE_LAYOUT_UNDEFINED), depthWrite);
                }
                // The static caches (cascades, spots, point faces): persistent,
                // GENERAL for their whole life, copied from and to inside the
                // pass (its own barriers).
                const auto& smp = *view().shadowMaps_;
                for (const auto* cache : {&smp.cache, &smp.spotCache, &smp.pointCache}) {
                    if (cache->image == VK_NULL_HANDLE) continue;
                    pass.use(g.importImage("shadowCache", cache->image, kDepth, 1, VK_IMAGE_LAYOUT_GENERAL,
                                           VK_IMAGE_LAYOUT_GENERAL),
                             rg::Access{VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                        VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                        VK_IMAGE_LAYOUT_GENERAL, true});
                }
                pass.use(g.importBuffer("shadowMap.draws", sm.drawInfo.handle),
                         rg::Access{VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                    VK_IMAGE_LAYOUT_UNDEFINED, false});
                pass.use(g.importBuffer("shadowMap.cmds", sm.cmds.handle),
                         rg::Access{VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                                    VK_IMAGE_LAYOUT_UNDEFINED, false});
                pass.use(g.importMemory(kSceneGeometry), kVertexRead);
                useSwayRows(pass);
            }
            {
                auto pass = g.addPass("gbuffer", [this](VkCommandBuffer c) { recordGbufferRaster(c); });
                const Image2D* colors[5] = {msFb ? &gb.normalMS : &gb.normal, msFb ? &gb.motionMS : &gb.motion,
                                            msFb ? &gb.idsMS : &gb.ids, msFb ? &gb.uvMS : &gb.uv,
                                            msFb ? &gb.albedoMS : &gb.albedo};
                for (const Image2D* img : colors) {
                    pass.use(g.importImage("gbuf", img->image, kColor, 1, kRO), colorOut);
                }
                const Image2D& depth = msFb ? gb.depthMS : gb.depth;
                pass.use(g.importImage("gbuf.depth", depth.image, kDepth, 1, kDepthRO), depthOut);
                // The draw records (host-written), and every mesh's vertex/index
                // data — the deformers' output among them — which the vertex
                // stage reads through buffer device addresses.
                pass.use(g.importBuffer("gbuf.drawRecords", view().indirectCmdBuffers[f].handle),
                         rg::Access{VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                                            VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                                            VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                    VK_IMAGE_LAYOUT_UNDEFINED, false});
                pass.use(g.importMemory(kSceneGeometry), kVertexRead);
                // DrawInfo, when draw_gen.comp wrote part of it this frame.
                if (drawGenActive_ && !view().secondary) {
                    pass.use(g.importBuffer("gbuf.drawInfo", view().drawInfoBuffers[f].handle),
                             rg::Access{kMeshReads, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                        VK_IMAGE_LAYOUT_UNDEFINED, false});
                }
                // The ParticleField draws: device-written instance counts and
                // positions pulled by address (recordParticleFieldDraws).
                useParticleFields(g, pass, true);
                useSwayRows(pass);
                // The cluster draws: the triangle lists (vertex stage, by address) and their commands.
                if (clustersDrawThisFrame_ && clusterPass_ && clusterPass_->active() && !view().secondary)
                    clusterPass_->declareDraw(g, pass);
            }

            // ── MSAA dominant-sample resolve (setGbufferMsaa 2|4) ──────────
            // Reads the MS attachments; rewrites the five single-sample colour
            // images (flipped to GENERAL and back inside) and the depth (a
            // fullscreen depth-resolve pass that starts from UNDEFINED).
            if (gbufferMsaaResolveActive()) {
                auto pass = g.addPass("gbufResolve", [this](VkCommandBuffer c) { recordGbufferMsaaResolve(c); });
                for (const Image2D* img : {&gb.normalMS, &gb.motionMS, &gb.idsMS, &gb.uvMS, &gb.albedoMS}) {
                    pass.use(g.importImage("gbuf.ms", img->image, kColor, 1, kRO),
                             rg::sampled(kRO, rg::kCompute | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT));
                }
                pass.use(g.importImage("gbuf.depth.ms", gb.depthMS.image, kDepth, 1, kDepthRO),
                         rg::sampled(kDepthRO, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT));
                const rg::Access resolved{rg::kCompute | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                          VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                                          kRO, true, kRO};
                for (const Image2D* img : {&gb.normal, &gb.motion, &gb.ids, &gb.uv, &gb.albedo}) {
                    pass.use(g.importImage("gbuf", img->image, kColor, 1, kRO), resolved);
                }
                pass.use(g.importImage("gbuf.depth", gb.depth.image, kDepth, 1, kDepthRO),
                         rg::Access{kTests, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                    VK_IMAGE_LAYOUT_UNDEFINED, true, kDepthRO});
            }

            // ── Overlay depth prepass ──────────────────────────────────────
            // The overlay pass's occluder depth (unjittered VP), cleared from
            // UNDEFINED and left in DEPTH_STENCIL_READ_ONLY by the recorder.
            // The MSAA overlay images are allocated here, before the graph
            // imports them (idempotent; the recorder calls it again).
            if (overlayDepthPrepassActive()) {
                ensureOverlayMsaaImages(viewOutExtent());
                const VkImage depthImg = overlaySamples() > 1 ? overlayMsDepth_.image : gb.unjitDepth.image;
                auto pass = g.addPass("overlayDepth", [this](VkCommandBuffer c) { recordOverlayDepthPrepass(c); });
                // Imported in UNDEFINED: its contents are dead between frames
                // (the prepass clears it), and the overlay pass leaves it
                // writable when the splat stamp runs.
                pass.use(g.importImage("overlay.depth", depthImg, kDepth, 1, VK_IMAGE_LAYOUT_UNDEFINED),
                         rg::Access{kTests, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                    VK_IMAGE_LAYOUT_UNDEFINED, true, kDepthRO});
                if (overlayDepthImportsGbuffer()) {
                    // The import form reads the (resolved, single-sample)
                    // G-buffer depth in its fragment stage — after the
                    // G-buffer pass, and after the MSAA resolve when there is
                    // one, both of which the graph orders from this read.
                    prepareOverlayDepthImport();
                    pass.use(g.importImage("gbuf.depth", gb.depth.image, kDepth, 1, kDepthRO),
                             rg::sampled(kDepthRO, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT));
                    pass.use(g.importImage("gbuf.ids", gb.ids.image, kColor, 1, kRO),
                             rg::sampled(kRO, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT));
                } else {
                    pass.use(g.importMemory(kSceneGeometry), kVertexRead);
                    useSwayRows(pass);
                }
            }
}

void VulkanRenderer::Impl::addEventsOnlyClearPass(rg::RenderGraph& g, uint32_t imageIndex) {
            // ── Events-only render mode ─────────────────────────────────────
            // High-rate event-camera path (~500 Hz target): the gbuf prepass
            // wrote everything event_shade needs to produce a clean
            // deterministic luma image. Deferred-shade/denoise/TAA/overlay/
            // upscale are skipped entirely. The swapchain is cleared to black so
            // the sprite overlay (event accumulator) has a known starting
            // canvas; event_shade + event_detect run in the record tail exactly
            // as in the normal render path. The graph carries the swapchain
            // from UNDEFINED (importSwapchain) to GENERAL for the clear and on
            // to whatever the tail and the overlay after the graph need.
            const VkImage swap = ctx->swapchainImages()[imageIndex];
            g.addPass("eventsOnly.clear", [swap](VkCommandBuffer c) {
                 VkClearColorValue cc{};
                 cc.float32[3] = 1.f;
                 VkImageSubresourceRange clrRange{};
                 clrRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                 clrRange.levelCount = 1;
                 clrRange.layerCount = 1;
                 vkCmdClearColorImage(c, swap, VK_IMAGE_LAYOUT_GENERAL, &cc, 1, &clrRange);
             }).use(importSwapchain(g, imageIndex), rg::transferDst(VK_IMAGE_LAYOUT_GENERAL));
}

rg::ImageHandle VulkanRenderer::Impl::importSwapchain(rg::RenderGraph& g, uint32_t imageIndex) {
            // Imported UNDEFINED: the acquired image's contents are dead, and the
            // entry barrier, whose ALL_COMMANDS source chains to the acquire
            // wait, carries it to its first use's layout. Imported ahead of
            // every other pass that names it, so this import's layouts are the
            // ones the graph keeps; the exit barrier leaves it in GENERAL, where
            // the screen-space overlay and endFrame expect it. Its writers are
            // the TAA / denoise compute store, the upscale blit, the overlay,
            // the view composite — or, in the debug and events-only modes,
            // their one pass.
            return g.importImage("swapchain", ctx->swapchainImages()[imageIndex], VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
}

void VulkanRenderer::Impl::addSwapchainPasses(rg::RenderGraph& g, uint32_t imageIndex) {
            const VkImage img = ctx->swapchainImages()[imageIndex];
            const auto swap   = importSwapchain(g, imageIndex);

            // Split-screen: clear the whole frame once so the area outside the
            // deferred-render pane shows a clear colour. Outside a scissor rect,
            // the renderer's clear colour. Outside a viewport (the scissor test
            // off), what GL fills it with: GL's clear is not held to the
            // viewport, so it paints the whole frame in the scene's background
            // colour (the clear colour without one, or behind a texture or
            // Sky) before the scene draws into the viewport. Gated on a pane
            // so the default full-screen path is byte-identical (the TAA write
            // covers the whole frame there anyway).
            if (autoClear_ && (scissorTest || paneActive())) {
                Color cc;
                cc.copy(!scissorTest && bgSolid_ ? bgSolidColor_ : clearColor);
                ColorManagement::workingToColorSpace(cc, SRGBColorSpace);
                VkClearColorValue cv{};
                cv.float32[0] = cc.r;
                cv.float32[1] = cc.g;
                cv.float32[2] = cc.b;
                cv.float32[3] = clearAlpha;
                g.addPass("swapchain.clear", [img, cv](VkCommandBuffer c) {
                     VkImageSubresourceRange clrRange{};
                     clrRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                     clrRange.levelCount = 1;
                     clrRange.layerCount = 1;
                     vkCmdClearColorImage(c, img, VK_IMAGE_LAYOUT_GENERAL, &cv, 1, &clrRange);
                 }).use(swap, rg::transferDst(VK_IMAGE_LAYOUT_GENERAL));
            }
}

void VulkanRenderer::Impl::addSplatPasses(rg::RenderGraph& g) {
            // ── Gaussian splats into the linear-HDR scene ──────────────────────
            // After the shade (so the G-buffer depth it tests against, and the
            // sceneHdr it composites over, are both final) and before the DoF
            // (so bokeh, bloom, tone mapping and TAA all act on splats without
            // any of it being re-derived here). See vulkan/SplatPass.hpp.
            //
            // A secondary view renders splats only if it ASKED (setViewSplats)
            // and got a target slot. The scratch is shared and reused
            // sequentially, exactly as it already is across clouds — see
            // SplatPass::resize.
            if (!splat_) return;
            if (view().secondary) {
                addSecondaryViewSplatPasses(g);
                return;
            }

            // Before the hasClouds() test, not after: the depth AOV
            // describes THIS frame, and a frame that draws no splats has to
            // leave an empty one rather than whatever the previous user of
            // this frame-in-flight slot wrote. Cheap when the AOV is off —
            // the image is one texel then.
            if (splatDepthAovAllocated()) {
                auto clear = g.addPass("splatDepthClear", [this, f = currentFrame](VkCommandBuffer c) {
                    splat_->clearDepthAov(c, f);
                });
                splat_->declareDepthAovClear(g, clear, currentFrame);
            }

            if (!splat_->hasClouds()) return;

            auto p = splatParams_;
            p.depthAov    = splatDepthAovAllocated();
            p.depthMedian = splatDepthMedian();
            {
                Matrix4 projRev;
                std::memcpy(projRev.elements.data(), splatProjRevZ_, 64);
                finishSplatParams(p, view(), renderExtent(), projRev);
            }
            p.checksum       = splatChecksum_;

            p.timings        = gpuTimings_.get();// per-stage split, from inside
            auto pass = g.addPass("splats", [this, p, f = currentFrame](VkCommandBuffer c) {
                gpuTimings_->begin(c, TP_Splat, f);
                splat_->record(c, f, p);
                gpuTimings_->end(c, TP_Splat, f);
            });
            g.importImage("sceneHdr", view().bloom_->sceneHdrImage(currentFrame), VK_IMAGE_ASPECT_COLOR_BIT, 1,
                          VK_IMAGE_LAYOUT_GENERAL);
            splat_->declare(g, pass, currentFrame, p);

}

bool VulkanRenderer::Impl::splatStampPrepare() {
            // ── Splat depth -> the overlay's depth attachment ───────────────────
            // The one write that makes a cloud occlude the post-resolve overlay.
            // Everything the overlay pass draws — wireframe meshes, Lines,
            // world sprites, particle billboards — is rasterized AFTER the
            // splats are composited, and depth-tests against a prepass buffer
            // filled from scene geometry only. The compositor is a compute pass
            // with no depth attachment, so it reads that buffer and never adds
            // to it: a line behind a cloud passed the test and drew over the
            // cloud at full strength. GL has no such gap — it draws the cloud
            // LAST, in the transparent pass, over the lines. See
            // shaders/splat_overlay_depth.frag.
            //
            // This half gates and points the stamp's set at the AOV, called
            // while the frame graph is built; true means the overlay pass must
            // declare and attach its depth WRITABLE and record
            // recordSplatStampDraw at the exempt/occluded boundary of its draw
            // order.
            //
            // Gated exactly like the pass it feeds. The AOV gate is the one
            // that matters: without it the image is one texel, and
            // splatOverlayDepth_ (latched in collectSplatClouds) is what turns
            // it on for scenes that need this.
            if (splatStampPipeline_ == VK_NULL_HANDLE) return false;
            if (view().secondary) return false;// overlay pass is primary-only by scope
            if (!splat_ || !splat_->hasClouds()) return false;
            if (!splatDepthAovAllocated()) return false;
            if (!sceneHasOverlayContent()) return false;
            if (overlayDepthPrepassPipeline == VK_NULL_HANDLE) return false;

            const bool  overlayMsaa = overlaySamples() > 1;
            const VkImage depthImg  = overlayMsaa ? overlayMsDepth_.image
                                                  : view().rasterGbufs[currentFrame].unjitDepth.image;
            const VkImageView depthView = overlayMsaa ? overlayMsDepth_.view
                                                      : view().rasterGbufs[currentFrame].unjitDepth.view;
            if (depthImg == VK_NULL_HANDLE || depthView == VK_NULL_HANDLE) return false;

            const auto& g = view().rasterGbufs[currentFrame];
            if (g.splatDepth.view == VK_NULL_HANDLE) return false;

            // Per-frame-in-flight set, rewritten only when the AOV view
            // actually changed (a resize / render-scale realloc) — by serial,
            // since the reallocated view can keep its value. The set for
            // THIS frame slot cannot be in flight — its fence was waited on
            // before recording began — so the update is safe where a shared set
            // would be VUID-vkCmdBindDescriptorSets-...-03047 material.
            const uint64_t aovSerial = vulkan::imageViewSerial(g.splatDepth.view);
            if (splatStampSetSerials_[currentFrame] != aovSerial) {
                VkDescriptorImageInfo ii{VK_NULL_HANDLE, g.splatDepth.view, VK_IMAGE_LAYOUT_GENERAL};
                VkWriteDescriptorSet w{};
                w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet          = splatStampSets_[currentFrame];
                w.dstBinding      = 0;
                w.descriptorCount = 1;
                w.descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                w.pImageInfo      = &ii;
                vulkan::updateDescriptorSets(ctx->device(), 1, &w, 0, nullptr);
                splatStampSetSerials_[currentFrame] = aovSerial;
            }

            // No timing bracket: TP_OverlayDepth's slot pair is already spent
            // by the prepass this frame, and writing it twice is
            // VUID-vkCmdWriteTimestamp2-None-03864 plus a meaningless number.
            // One fullscreen depth-only draw is not worth its own pass slot;
            // it lands inside TP_Frame like the rest of the unbracketed work.
            //
            // The overlay pass declares the AOV's fragment read and its depth
            // attachment in DEPTH_ATTACHMENT_OPTIMAL (writable), so the graph
            // orders the AOV's compute stores before the stamp and moves the
            // depth out of the read-only layout the prepass left it in.
            return true;
}

void VulkanRenderer::Impl::recordSplatStampDraw(VkCommandBuffer cb, VkPipeline pipe) {
            // The stamp draw itself, recorded INSIDE the hybrid overlay pass —
            // after the overlays that kSplatUnoccludedOverlayLayer exempts,
            // before everything else — so "occluded by a cloud" is a position
            // in the pass's draw order rather than a property of the whole
            // pass. splatStampPrepare gated this frame and issued the
            // barriers; here is only the draw.
            // `pipe`: splatStampPipeline_ in the overlay pass, or its depth-only
            // one-sample sibling in the billboard HDR layer's depth pass.
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              pipe != VK_NULL_HANDLE ? pipe : splatStampPipeline_);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    splatStampPipelineLayout_, 0, 1,
                                    &splatStampSets_[currentFrame], 0, nullptr);
            // Split-screen: the same pane the depth prepass laid its occluders
            // into, and the same one the TAA wrote this view's image to.
            VkViewport vp{float(region().dstX), float(region().dstY),
                          float(region().swapExt.width), float(region().swapExt.height), 0.f, 1.f};
            vkCmdSetViewport(cb, 0, 1, &vp);
            VkRect2D sc{{region().dstX, region().dstY}, region().swapExt};
            vkCmdSetScissor(cb, 0, 1, &sc);

            SplatStampPC pc{};
            const VkExtent2D aov = renderExtent();
            pc.aovScale[0]   = float(aov.width) / float(std::max(region().swapExt.width, 1u));
            pc.aovScale[1]   = float(aov.height) / float(std::max(region().swapExt.height, 1u));
            pc.paneOrigin[0] = float(region().dstX);
            pc.paneOrigin[1] = float(region().dstY);
            pc.aovLimit[0]   = float(aov.width) - 1.f;
            pc.aovLimit[1]   = float(aov.height) - 1.f;
            // The reverse-Z projection the raster depth (and therefore the
            // prepass buffer this stamp competes with) was written with. Only
            // the z row is read, and the TAA jitter lives in the x/y shear —
            // so the jittered and unjittered forms agree here, which is why
            // this can use the splat pass's own matrix.
            pc.projA = splatProjRevZ_[10];
            pc.projB = splatProjRevZ_[14];
            pc.ortho = view().orthoFrame_ ? 1u : 0u;
            vkCmdPushConstants(cb, splatStampPipelineLayout_, VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(pc), &pc);
            vkCmdDraw(cb, 3, 1, 0, 0);
}

void VulkanRenderer::Impl::finishSplatParams(vulkan::SplatPass::RecordParams& p, const ViewContext& v,
                                              VkExtent2D ext, const Matrix4& projRev) const {
            // Same sub-pixel jitter the raster prepass used this frame,
            // reapplied as the same projection shear (uploadRasterCameraUbo):
            // without it the splats sit a fraction of a pixel off the geometry
            // they are depth-tested against, and TAA resolves a cloud that
            // never moved with the frame it is part of.
            const float jClipX = 2.f * v.taaJitterTexels_[0] / static_cast<float>(ext.width);
            const float jClipY = 2.f * v.taaJitterTexels_[1] / static_cast<float>(ext.height);
            if (v.orthoFrame_) {
                p.proj[12] -= jClipX;
                p.proj[13] -= jClipY;
                p.jitterClip[0] = -jClipX;
                p.jitterClip[1] = -jClipY;
            } else {
                p.proj[8] += jClipX;
                p.proj[9] += jClipY;
                p.jitterClip[0] = jClipX;
                p.jitterClip[1] = jClipY;
            }

            // View space -> previous frame's unjittered clip, in one matrix.
            // taaSkyReproj_ is prevVP * inverse(currVPunjittered) and was built
            // in uploadRasterCameraUbo BEFORE rasterPrevVP_ rolled over to this
            // frame, so composing it with this frame's projection is the only
            // way to get the real previous VP here — and it guarantees the
            // splat motion vectors and the raster's come from the same
            // matrices.
            {
                Matrix4 sky, prev;
                std::memcpy(sky.elements.data(), v.taaSkyReproj_.data(), 64);
                prev.multiplyMatrices(sky, projRev);
                std::memcpy(p.prevVPfromView, prev.elements.data(), 64);
            }

            // A medium is active when there is anything to extinguish along the
            // camera->splat leg. Both terms are the ones splat_common.glsl's
            // splatFog actually evaluates; with neither, the fog branch is
            // skipped outright and the frame is bit-identical to a fogless one.
            p.fog = mediumOwnDensityThisFrame_ || murkDensity_ > 0.f;
            // The factor the shade already baked into every sceneHdr store.
            // Getting this wrong is invisible until the physical camera is on,
            // and then the splats are wrong by the whole exposure gain.
            p.preExposure    = preExposure();
            p.bgIsSolidColor = bgSolid_;
}

void VulkanRenderer::Impl::addSecondaryViewSplatPasses(rg::RenderGraph& g) {
            // ── Splats into a secondary view's linear-HDR scene ─────────────────
            // Same slot in the frame as the primary's (after the shade, before
            // the bloom pyramid) and the same pipeline, on this view's own
            // target slot. Opt-in per view: the sort scales with SPLAT COUNT
            // rather than view size, so a second view is a second full sort and
            // that is the caller's call to make.
            //
            // Primary-only here, deliberately: the depth AOV (a secondary's AOV
            // image is 1x1 by construction) and the debug checksum (one readback
            // buffer per frame slot, which a second writer would overwrite).
            ViewContext& v = view();
            if (!v.splats || v.splatTarget == vulkan::SplatPass::kNoTarget) return;
            if (!v.camera || !splat_->hasClouds(v.splatTarget)) return;

            // The cloud list, the model matrices and the per-cloud percentile
            // interval were all built by collectSplatClouds for the PRIMARY
            // camera and are reused verbatim. The percentiles are camera-
            // dependent, and they are a sort-key content interval rather than a
            // clamp — the exact min/max still come from this view's own
            // projection pass, so a splat outside the interval lands in a
            // monotone tail bucket instead of collapsing onto the end. So are
            // the chunks of a cloud with detail levels: record() takes
            // CloudEntry::viewRanges for this target.
            Camera& cam = *v.camera;
            auto p = splatParams_;
            p.target      = v.splatTarget;
            p.depthAov    = false;
            p.depthMedian = false;
            p.checksum    = false;
            p.timings     = nullptr;// suppressed for secondaries, like every other pass
            std::memcpy(p.view, cam.matrixWorldInverse.elements.data(), 64);
            std::memcpy(p.proj, cam.projectionMatrix.elements.data(), 64);
            std::memcpy(p.camWorld, cam.matrixWorld->elements.data(), 64);
            const Matrix4 projRev = reverseZVk(cam.projectionMatrix);
            Matrix4 projInv;
            projInv.copy(projRev).invert();
            std::memcpy(p.projInverse, projInv.elements.data(), 64);
            const auto& cw = cam.matrixWorld->elements;
            p.camPos[0] = cw[12];
            p.camPos[1] = cw[13];
            p.camPos[2] = cw[14];
            p.camFwd[0] = -cw[8];
            p.camFwd[1] = -cw[9];
            p.camFwd[2] = -cw[10];
            p.orthographic = v.orthoFrame_;
            if (auto* pc = dynamic_cast<PerspectiveCamera*>(&cam))       p.nearPlane = pc->nearPlane;
            else if (auto* oc = dynamic_cast<OrthographicCamera*>(&cam)) p.nearPlane = oc->nearPlane;

            // This view's own jitter, and this view's own previous VP: a
            // secondary runs the built-in TAA (VulkanCoreFrame.cpp's tail), so
            // the splats have to be jittered with the raster they are composited
            // over and reprojected with the history they are resolved against.
            finishSplatParams(p, v, v.renderExt, projRev);

            auto pass = g.addPass("splats", [this, p, f = currentFrame](VkCommandBuffer c) {
                splat_->record(c, f, p);
            });
            g.importImage("sceneHdr", v.bloom_->sceneHdrImage(currentFrame), VK_IMAGE_ASPECT_COLOR_BIT, 1,
                          VK_IMAGE_LAYOUT_GENERAL);
            splat_->declare(g, pass, currentFrame, p);
}

void VulkanRenderer::Impl::addUpscaleAndPostPasses(rg::RenderGraph& g, uint32_t imageIndex,
                                                   VkExtent2D ext, VkExtent2D ptExt,
                                                   uint32_t exposureBits, float preExp,
                                                   bool secondary) {
            // This frame's length in reference frames, clamped so that a hitch
            // (a loading stall, alt-tab) does not count for more than a few: what
            // the TAA has learned about its jitter fades by it.
            constexpr float kTaaRefFps = 90.0f;
            float taaDtFrames = 1.0f;
            // A secondary view counts every frame as one: the clock below belongs
            // to the primary (it keeps taaPrevTimeSec_).
            if (!secondary) {
                // frameNowSec, not glfwGetTime: wall time here would make the
                // picture differ from run to run (found by the replay-audit
                // harness).
                const double now = frameNowSec();
                if (taaPrevTimeSec_ >= 0.0) {
                    const double dt = now - taaPrevTimeSec_;
                    if (dt > 0.0) taaDtFrames = std::clamp(static_cast<float>(dt) * kTaaRefFps, 1.0f, 6.0f);
                }
                taaPrevTimeSec_ = now;
            }

            // Intensity normalized by the accumulated level count so the
            // summed pyramid lands at the same overall energy a single-level
            // bloom put out for the same slider value.
            const float effBloomIntensity =
                    bloomIntensity_ / static_cast<float>(std::max(view().bloom_->levels(), 1u));

            // ── The post segment as a render graph ───────────────────────────────
            // DoF → (DLSS | FSR → bloom → post composite → finalize
            //        | bloom → post composite → built-in TAA).
            // Each pass declares what it reads and writes; the graph records the
            // barriers between them (the passes record only their internal ones).
            // Images are imported in the layouts they rest in between frame stages
            // and are handed back in those layouts.
            const uint32_t f  = currentFrame;
            const uint32_t pf = (f + kFramesInFlight - 1u) % kFramesInFlight;
            const auto& gb  = view().rasterGbufs;
            const auto& gbPrev = gb[pf % gb.size()];
            constexpr auto kColor = VK_IMAGE_ASPECT_COLOR_BIT;
            constexpr auto kDepth = VK_IMAGE_ASPECT_DEPTH_BIT;
            constexpr auto kGeneral = VK_IMAGE_LAYOUT_GENERAL;
            constexpr auto kShaderRO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            constexpr auto kDepthRO = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

            const auto sceneHdr  = g.importImage("sceneHdr", view().bloom_->sceneHdrImage(f), kColor, 1, kGeneral);
            const auto depth     = g.importImage("gbuf.depth", gb[f].depth.image, kDepth, 1, kDepthRO);
            const auto motion    = g.importImage("gbuf.motion", gb[f].motion.image, kColor, 1, kShaderRO);
            const auto ids       = g.importImage("gbuf.ids", gb[f].ids.image, kColor, 1, kShaderRO);
            const auto motionPrev = g.importImage("gbuf.motion.prev", gbPrev.motion.image, kColor, 1, kShaderRO);
            const auto depthPrev = g.importImage("gbuf.depth.prev", gbPrev.depth.image, kDepth, 1, kDepthRO);
            // A secondary view's TaaResolve writes its own colour target (its
            // one-image "swapchain"), which lives in GENERAL for good.
            const VkImage outImage = secondary ? view().colorTarget.image : ctx->swapchainImages()[imageIndex];
            const auto swap      = g.importImage("swapchain", outImage, kColor, 1, kGeneral);
            const auto bloom0    = g.importImage("bloom.pyr", view().bloom_->levelImage(f, 0), kColor, 1, kGeneral);

            // ── Thin-lens depth of field (opt-in) ──────────────────────────────
            // Defocus the linear-HDR scene BEFORE bloom/composite/TAA so
            // bright bokeh still blooms and tone-maps as HDR. CoC from the
            // camera: aperture = camAperture_ (setCameraExposure — exposure
            // and DoF consume the triplet independently, so this works with
            // physicalCamera off too), focal length from the camera's FOV on
            // the camera's OWN sensor (filmHeightM_, from PerspectiveCamera's
            // film gauge), focus plane at focusDistance_.
            // Not under a parallel projection: an orthographic camera has no
            // lens, so there is no aperture, no focal length and no circle of
            // confusion — every point projects sharp by construction. The CoC
            // derivation below would read a tan(fov/2) the projection never
            // carried and defocus the frame by an arbitrary amount.
            //
            // A frame DLSS ray reconstruction resolves takes its defocus after
            // the evaluate instead (dofUpscaled_, below): ray reconstruction
            // denoises the raw shade against sharp guides, and a picture
            // defocused before it kept the defocused noise as specks and
            // crawling grain. So does one of the fast mode that DLSS resolves:
            // nothing denoises it either, and the defocus works at half the
            // extent it is given, which in front of the upscaler is a third of
            // the picture's. The other upscalers and the TAA get a denoised
            // picture, which defocuses cleanly here.
            const bool dofOn = !secondary && dofEnabled_ && !view().orthoFrame_;
            // The defocus of `colour` (colourExt) from the render-extent depth:
            // the CoC in the colour's pixels, its clamp the same share of the
            // picture height at either extent (32 px of the render extent).
            // `unjittered`: the colour has no jitter (the upscaler's output)
            // and the depth has this frame's, which moved its content by
            // (-jx, +jy) render pixels, y down (VulkanCoreUploads.cpp: the
            // projection shift lands as -jClip in NDC, NDC y up).
            const auto addDof = [&](vulkan::DofPass& dof, rg::ImageHandle colour, VkExtent2D colourExt,
                                    bool unjittered, const char* name) {
                // (Measured on two film shots: the other three sign pairs left
                // 1.7 to 5 times as many flickering edge pixels as this one.)
                const float shiftX = unjittered ? -view().taaJitterTexels_[0] : 0.f;
                const float shiftY = unjittered ? view().taaJitterTexels_[1] : 0.f;
                const float kSensorH = prepOut().filmHeightM;// sensor height (m)
                const float pxScale  = static_cast<float>(colourExt.height) /
                                      static_cast<float>(std::max(region().renderExt.height, 1u));
                const float maxCocPx = 32.f * pxScale;
                const float fl = (kSensorH * 0.5f) / std::max(prepOut().tanHalfFovY, 1e-3f);
                const float S  = std::max(focusDistance_, fl * 2.f);
                const float cocScale = fl * fl / (std::max(camAperture_, 0.1f) * (S - fl)) *
                                       (static_cast<float>(colourExt.height) / kSensorH) * 0.5f;
                vulkan::DofPass* const dp = &dof;
                auto pass = g.addPass(name, [this, f, dp, colourExt, cocScale, S, maxCocPx, shiftX, shiftY](VkCommandBuffer c) {
                    gpuTimings_->begin(c, TP_Dof, f);
                    dp->record(c, f, colourExt.width, colourExt.height, cocScale, S, maxCocPx,
                               region().renderExt.width, region().renderExt.height, shiftX, shiftY);
                    gpuTimings_->end(c, TP_Dof, f);
                });
                dof.declare(g, pass, depth, colour);
            };
#if defined(THREEPP_WITH_DLSS) || defined(THREEPP_WITH_FSR)
            // External upscalers (DLSS/FSR) run full-frame only — split-screen
            // falls through to the TAA path.
            const bool upscalerFullFrame =
                    region().dstX == 0 && region().dstY == 0 &&
                    region().renderExt.width == ptExt.width &&
                    region().renderExt.height == ptExt.height &&
                    region().swapExt.width == ext.width &&
                    region().swapExt.height == ext.height;
#endif
            // The primary's DLSS resolves this frame (the same verdict as the
            // DLSS path below), with ray reconstruction or in the fast mode.
            bool dofAfterUpscale = false;
#if defined(THREEPP_WITH_DLSS)
            dofAfterUpscale = dofOn && (rrShadeActive() || fastMode_) && useDlss() && dlss_ && dlss_->valid() &&
                              !dlss_->failing() && upscalerFullFrame && dofUpscaled_ && dofUpscaled_->valid();
#endif
            if (dofOn && !dofAfterUpscale && dof_ && dof_->valid()) {
                addDof(*dof_, sceneHdr, region().renderExt, /*unjittered=*/false, "dof");
            }

            const auto addBloom = [&] {
                if (bloomIntensity_ <= 0.0f) return;
                auto pass = g.addPass("bloom", [this, f](VkCommandBuffer c) {
                    view().bloom_->recordPyramid(c, f, region().renderExt.width, region().renderExt.height,
                                                 bloomIntensity_, bloomThreshold_, bloomClamp_);
                });
                view().bloom_->declare(g, pass, f, sceneHdr);
            };

            // The upscaler path's bloom, added after the upscaler: built from
            // the UPSCALED picture, which the source pass writes into sceneHdr
            // (the upscaler has discarded it by then) at render extent, so the
            // pyramid keeps the levels and reach it has on the TAA path.
            const auto addUpscaledBloom = [&](rg::ImageHandle history) {
                if (bloomIntensity_ <= 0.0f) return;
                auto pass = g.addPass("bloom.source", [this, f](VkCommandBuffer c) {
                    view().bloom_->recordSource(c, f, region().swapExt, region().renderExt);
                });
                view().bloom_->declareSource(pass, history, sceneHdr);
                addBloom();
            };

            // Tonemap at DISPLAY res, reading the upscaler output (history slot
            // via PostComposite's HDR-mode binding 6), ADDING bloom, into
            // hdrOut_; then hdrOut_ → swapchain (motion blur, display-referred
            // RCAS, or a copy with neither).
            const auto addHdrPostAndFinalize = [&](rg::ImageHandle history, bool denoised = false) {
                const auto hdrOut = g.importImage("post.hdrOut", view().post_->hdrOutImage(f), kColor, 1, kGeneral);
                // ── The billboard HDR layer, into the scene before the tone map.
                // Consequence: the display sharpening (RCAS) in "finalize" below
                // now runs over the sprites too, which it never did when they
                // were drawn after it. Known, kept as built.
                // The field billboards are drawn HERE, after the upscaler (so
                // still outside the temporal domain) and before this composite,
                // which blends them into the upscaled scene in linear HDR and
                // tone-maps the two together. Their occluders (the overlay
                // depth prepass) were laid down with the G-buffer, long before.
                // The upscaler path is the primary's only (DLSS/FSR never run
                // for a secondary view).
                // (A fisheye side view on its own DLSS composites its own
                // layer after its resolve, addSecondaryFieldBillboardPasses.)
                if (!secondary) {
                    addFieldBillboardFrontPasses(g);
                    bbLayerInPost_ = billboardHdrLayerThisFrame_;
                    if (bbLayerInPost_) {
                        view().post_->setSpriteLayer(f, billboardHdrLayerPass_->overView(f),
                                                     billboardHdrLayerPass_->addView(f));
                    }
                }
                const bool sprites = !secondary && bbLayerInPost_;
                auto post = g.addPass("post", [this, f, exposureBits, effBloomIntensity, sprites](VkCommandBuffer c) {
                    view().post_->recordDispatch(c, f, region().swapExt.width, region().swapExt.height,
                                                 static_cast<uint32_t>(toneMapping_),
                                                 exposureBits, preExpBits_, bgSolid_ ? &bgSolidColor_.r : nullptr,
                                                 effBloomIntensity,
                                                 region().renderExt.width, region().renderExt.height,
                                                 /*hdrMode=*/true, sprites);
                });
                if (sprites) billboardHdrLayerPass_->declareRead(g, post, f, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
                post.use(history, rg::sampled(kGeneral))
                        .use(sceneHdr, rg::sampled(kGeneral))
                        .use(bloom0, rg::sampled(kGeneral))
                        .use(ids, rg::sampled(kShaderRO))
                        .use(hdrOut, rg::storageWrite());
                // The LDR output binding (the TAA input) is unwritten in HDR
                // mode but part of the set the shader statically uses, so it
                // must be in the layout its descriptor names — and it is
                // pooled scratch, whose layout only the graph establishes.
                post.use(g.importImage("taa.input", view().taa_->inputImage(f), kColor, 1, kGeneral),
                         rg::storageWrite());
                view().post_->declare(g, post);

                // Display-stage choices, as on the TAA path below: only the
                // primary and its fisheye side views come here.
                const bool  sharpen = sharpenStrength_ > 0.0f;
                const float mblur   = motionBlurAmount_;
                auto fin = g.addPass("finalize", [this, f, imageIndex, sharpen, denoised, mblur](VkCommandBuffer c) {
                    view().taa_->recordPostFinalize(c, f, imageIndex,
                                                    region().swapExt.width, region().swapExt.height,
                                                    sharpen, sharpenStrength_, denoised,
                                                    {mblur, view().taaSkyReproj_.data(), view().taaDepthLin_.data(),
                                                     view().lensRigFace ? ctx->swapchainExtent().height : 0u});
                });
                if (mblur > 0.f) {
                    fin.use(motion, rg::sampled(kShaderRO));
                    view().taa_->declareMotionBlur(g, fin, f);
                }
                if (sharpen || mblur > 0.f) {
                    fin.use(hdrOut, rg::sampled(kGeneral)).use(swap, rg::storageWrite());
                } else {
                    fin.use(hdrOut, rg::transferSrc(kGeneral)).use(swap, rg::transferDst(kGeneral));
                }
            };

            // An external upscaler borrows its inputs into its own layouts and
            // hands them back: the depth with its contents, the colour with them
            // from DLSS and without from FSR. A layout transition is a write, so
            // to the graph it WRITES the colour and depth it reads. Its own
            // barriers are full ALL_COMMANDS ones.
            const auto declareUpscaler = [&](rg::PassBuilder& pass, rg::ImageHandle history) {
                const rg::Access colourBorrow{VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                              VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, kGeneral, true};
                const rg::Access depthBorrow{VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                             VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, kDepthRO, true};
                pass.use(sceneHdr, colourBorrow)
                        .use(depth, depthBorrow)
                        .use(motion, rg::sampled(kShaderRO))
                        .use(ids, rg::sampled(kShaderRO))
                        .use(history, rg::storageWrite());
            };

            bool resolved = false;
#if defined(THREEPP_WITH_DLSS)
            // ── DLSS SUPER RESOLUTION PATH ─────────────────────────────────────
            // Outranks FSR (useFsr() is false while DLSS runs). Identical seam:
            // linear-HDR sceneHdr (render extent) + reversed-Z depth + NDC-delta
            // motion → upscaled linear HDR into TaaResolve's history WRITE slot
            // (display extent) → the bloom pyramid from it (addUpscaledBloom) →
            // PostComposite adds bloom + tonemaps at display res →
            // recordPostFinalize (RCAS) → swapchain. See DlssUpscaler.{hpp,cpp}.
            // The view's own DLSS: the primary's, or a fisheye side view's
            // (its pixels are the primary's picture, resolved alike).
            vulkan::DlssUpscaler* viewDlss = !secondary ? dlss_.get()
                                           : (viewTakesDlss() ? view().dlss.up.get() : nullptr);
            bool&   viewDlssReset = !secondary ? dlssResetNext_ : view().dlss.resetNext;
            double& viewDlssPrevT = !secondary ? dlssPrevTimeSec_ : view().dlss.prevTimeSec;
            if (!resolved && useDlss() && viewDlss && viewDlss->valid() && !viewDlss->failing() &&
                upscalerFullFrame) {
                resolved = true;

                const uint32_t writeSlot = vulkan::TaaResolve::writeSlotFor(f);
                const auto history = g.importImage("taa.history", view().taa_->historyImage(writeSlot),
                                                   kColor, 1, kGeneral);

                // DLSS frameTimeDelta (ms) — own clock (the TAA dt isn't
                // computed on this path).
                float dlssDtMs = 16.6f;
                {
                    const double now = frameNowSec();
                    if (viewDlssPrevT >= 0.0) {
                        const double dt = now - viewDlssPrevT;
                        if (dt > 0.0) dlssDtMs = static_cast<float>(dt * 1000.0);
                    }
                    viewDlssPrevT = now;
                }

                vulkan::DlssUpscaler::DispatchInputs din{};
                din.colorImage   = view().bloom_->sceneHdrImage(f);
                din.colorView    = view().bloom_->sceneHdrView(f);
                din.colorFormat  = VK_FORMAT_R16G16B16A16_SFLOAT;
                din.colorLayout  = kGeneral;
                din.depthImage   = gb[f].depth.image;
                din.depthView    = gb[f].depth.view;
                din.depthFormat  = VK_FORMAT_D32_SFLOAT;
                din.depthLayout  = kDepthRO;
                din.motionImage  = gb[f].motion.image;
                din.motionView   = gb[f].motion.view;
                din.motionFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
                din.motionLayout = kShaderRO;
                din.outputImage  = view().taa_->historyImage(writeSlot);
                din.outputView   = view().taa_->historyView(writeSlot);
                din.outputFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
                din.renderWidth  = region().renderExt.width;
                din.renderHeight = region().renderExt.height;
                din.displayWidth = region().swapExt.width;
                din.displayHeight = region().swapExt.height;
                din.jitterX      = prepOut().dlssJitterX;
                din.jitterY      = prepOut().dlssJitterY;
                // NDC-delta (GL Y-up) → render-pixel (texture Y-down): {0.5W, -0.5H}.
                din.motionScaleX =  0.5f * static_cast<float>(region().renderExt.width);
                din.motionScaleY = -0.5f * static_cast<float>(region().renderExt.height);
                din.frameTimeDeltaMs = dlssDtMs;
                din.preExposure  = preExp;
                din.reset        = viewDlssReset;
                // Bias-current-color mask from the G-buffer IDs flags (deformer/
                // wind-animated surfaces — grass — favor the current frame; their
                // shader displacement isn't in the motion vectors, so history
                // ghosts at their edges without this). Mirrors the FSR reactive path.
                din.frame         = f;
                din.idsView       = gb[f].ids.view;
                din.reactive      = true;
                din.reactiveValue = 0.6f;
                // In the fast mode it has what has just come into view as well:
                // Super Resolution leaves dots there of what stood before it.
                const bool uncovered = fastMode_;
                if (uncovered) {
                    din.prevDepthView  = gbPrev.depth.view;
                    din.prevMotionView = gbPrev.motion.view;
                    std::copy(view().taaDepthLin_.begin(), view().taaDepthLin_.end(), din.depthLin);
                }
                // Ray Reconstruction (setDlssRayReconstruction): the DLSSD
                // evaluate replaces SR's, with the four guides this frame's
                // shade wrote (its kRayRecon permutation, the same
                // rrShadeActive verdict) and the camera matrices.
                const bool dlssRr = rrShadeActive();
                if (dlssRr) {
                    din.rayReconstruction = true;
                    din.diffuseAlbedo  = {gb[f].rrDiffuseAlbedo.image, gb[f].rrDiffuseAlbedo.view, VK_FORMAT_R8G8B8A8_UNORM};
                    din.specularAlbedo = {gb[f].rrSpecularAlbedo.image, gb[f].rrSpecularAlbedo.view, VK_FORMAT_R16G16B16A16_SFLOAT};
                    din.normalRough    = {gb[f].rrNormalRough.image, gb[f].rrNormalRough.view, VK_FORMAT_R16G16B16A16_SFLOAT};
                    din.hitDistance    = {gb[f].rrHitDist.image, gb[f].rrHitDist.view, VK_FORMAT_R16_SFLOAT};
                    std::copy(prepOut().dlssWorldToView.begin(), prepOut().dlssWorldToView.end(), din.worldToView);
                    std::copy(prepOut().dlssViewToClip.begin(), prepOut().dlssViewToClip.end(), din.viewToClip);
                }
                // RR keeps changing its result from frame to frame, and so does
                // SR where nothing has denoised what it is given (the fast mode).
                // Such a picture is averaged over frames below (rr_settle.comp).
                // It goes to a pair of images nothing else writes, as RR reads
                // its output again on a later frame.
                const bool settles = dlssRr || fastMode_;
                vulkan::TaaResolve::SettleHistory settleHistory{};
                if (settles) {
                    settleHistory = view().taa_->advanceSettle(frameSerial_);
                    din.outputImage = view().taa_->rrOutputImage(writeSlot);
                    din.outputView  = view().taa_->rrOutputView(writeSlot);
                }
                viewDlssReset = false;
                const auto upscaled = settles ? g.importImage("taa.rrOutput", din.outputImage, kColor, 1, kGeneral)
                                              : history;

                auto pass = g.addPass("dlss", [this, din, f, viewDlss](VkCommandBuffer c) mutable {
                    din.cmd = c;
                    gpuTimings_->begin(c, TP_TAA, f);
                    viewDlss->recordDispatch(din);
                    gpuTimings_->end(c, TP_TAA, f);
                });
                declareUpscaler(pass, upscaled);
                if (uncovered) pass.use(depthPrev, rg::sampled(kDepthRO)).use(motionPrev, rg::sampled(kShaderRO));
                if (dlssRr) {
                    // Borrowed from GENERAL and handed back with UNDEFINED as the
                    // old layout: to the graph a discarding read.
                    const rg::Access discard{VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                             VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, kGeneral, true};
                    pass.use(g.importImage("rr.diffuseAlbedo", gb[f].rrDiffuseAlbedo.image, kColor, 1, kGeneral), discard)
                            .use(g.importImage("rr.specularAlbedo", gb[f].rrSpecularAlbedo.image, kColor, 1, kGeneral), discard)
                            .use(g.importImage("rr.normalRough", gb[f].rrNormalRough.image, kColor, 1, kGeneral), discard)
                            .use(g.importImage("rr.hitDist", gb[f].rrHitDist.image, kColor, 1, kGeneral), discard);
                }
                if (settles) {
                    // Along the motion vectors, ahead of the lens, the bloom
                    // and the tone map.
                    vulkan::TaaResolve::SettleInputs settle{};
                    settle.raw          = din.outputView;
                    settle.resolved     = view().taa_->historyView(writeSlot);
                    settle.motion       = gb[f].motion.view;
                    settle.ids          = gb[f].ids.view;
                    settle.history      = settleHistory.readView;
                    settle.historyOut   = settleHistory.writeView;
                    settle.outWidth     = region().swapExt.width;
                    settle.outHeight    = region().swapExt.height;
                    settle.renderWidth  = region().renderExt.width;
                    settle.renderHeight = region().renderExt.height;
                    // 0.05 of display white, in the scene's (pre-exposed) units.
                    settle.floorLum     = 0.05f * preExp / std::max(currentExposure(), 1e-3f);
                    settle.skyReproj    = view().taaSkyReproj_;
                    settle.restart      = din.reset || settleHistory.restart;
                    settle.historyCap   = envHistoryCap_;
                    // What the mask says has just come into view starts anew.
                    const VkImageView newInView = uncovered && !din.reset ? viewDlss->biasMaskView(f) : VK_NULL_HANDLE;
                    if (newInView != VK_NULL_HANDLE) {
                        settle.newInView = newInView;
                        settle.given     = din.colorView;
                    }
                    vulkan::TaaResolve* taa = view().taa_.get();
                    auto average = g.addPass(dlssRr ? "rr.settle" : "dlss.settle", [taa, settle, f](VkCommandBuffer c) {
                        taa->recordSettle(c, f, settle);
                    });
                    average.use(upscaled, rg::storageRead())
                            .use(history, rg::storageWrite())
                            .use(g.importImage("taa.settledPrev", settleHistory.read, kColor, 1, kGeneral),
                                 rg::sampled(kGeneral))
                            .use(g.importImage("taa.settled", settleHistory.write, kColor, 1, kGeneral),
                                 rg::storageWrite())
                            .use(motion, rg::sampled(kShaderRO))
                            .use(ids, rg::sampled(kShaderRO));
                    if (newInView != VK_NULL_HANDLE) average.use(sceneHdr, rg::sampled(kGeneral));
                }
                // The lens on the resolved picture (see dofOn above), before
                // the bloom is built from it. The upscaler hands the depth back
                // intact (DlssUpscaler::restoreInputs).
                if (dofAfterUpscale) {
                    addDof(*dofUpscaled_, history, region().swapExt, /*unjittered=*/true, "dof.upscaled");
                }
                addUpscaledBloom(history);
                addHdrPostAndFinalize(history, settles);
            }
#endif
#if defined(THREEPP_WITH_FSR)
            // ── FSR 3.1 UPSCALER PATH ──────────────────────────────────────────
            // Replaces the TAA temporal resolve when FSR is active. Full-frame
            // only (split-screen falls through to the TAA path). FSR takes the
            // linear-HDR sceneHdr (render extent) + reversed-Z depth + NDC-delta
            // motion and writes the upscaled linear HDR into TaaResolve's history
            // WRITE slot (display extent) — PostComposite's HDR-mode binding 6
            // already reads that slot. The bloom pyramid is built from it
            // (addUpscaledBloom), PostComposite adds bloom + tonemaps at display
            // res, and recordPostFinalize sends hdrOut_ to the swapchain via
            // RCAS/copy. See FsrUpscaler.{hpp,cpp}.
            if (!secondary && !resolved && useFsr() && fsr_ && fsr_->valid() && upscalerFullFrame) {
                resolved = true;

                const uint32_t writeSlot = vulkan::TaaResolve::writeSlotFor(f);
                const auto history = g.importImage("taa.history", view().taa_->historyImage(writeSlot),
                                                   kColor, 1, kGeneral);

                // FSR frameTimeDelta (ms) — own clock (the TAA dt above isn't
                // computed on this path).
                float fsrDtMs = 16.6f;
                {
                    const double now = frameNowSec();
                    if (fsrPrevTimeSec_ >= 0.0) {
                        const double dt = now - fsrPrevTimeSec_;
                        if (dt > 0.0) fsrDtMs = static_cast<float>(dt * 1000.0);
                    }
                    fsrPrevTimeSec_ = now;
                }

                vulkan::FsrUpscaler::DispatchInputs fin{};
                fin.colorImage   = view().bloom_->sceneHdrImage(f);
                fin.colorFormat  = VK_FORMAT_R16G16B16A16_SFLOAT;
                fin.colorLayout  = kGeneral;
                fin.depthImage   = gb[f].depth.image;
                fin.depthFormat  = VK_FORMAT_D32_SFLOAT;
                fin.depthLayout  = kDepthRO;
                fin.motionImage  = gb[f].motion.image;
                fin.motionFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
                fin.motionLayout = kShaderRO;
                fin.outputImage  = view().taa_->historyImage(writeSlot);
                fin.outputFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
                fin.renderWidth  = region().renderExt.width;
                fin.renderHeight = region().renderExt.height;
                fin.displayWidth = region().swapExt.width;
                fin.displayHeight = region().swapExt.height;
                fin.jitterX      = prepOut().fsrJitterX;
                fin.jitterY      = prepOut().fsrJitterY;
                // NDC-delta (GL Y-up) → render-pixel (texture Y-down): {0.5W, -0.5H}.
                fin.motionScaleX =  0.5f * static_cast<float>(region().renderExt.width);
                fin.motionScaleY = -0.5f * static_cast<float>(region().renderExt.height);
                fin.nearPlane    = prepOut().fsrCamNear;
                fin.farPlane     = prepOut().fsrCamFar;
                fin.fovYRadians  = prepOut().fsrCamFovY;
                fin.frameTimeDeltaMs = fsrDtMs;
                fin.preExposure  = preExp;
                fin.reset        = fsrResetNext_;
                fin.sharpen      = false;// the renderer keeps its own display RCAS
                fin.sharpness    = 0.f;
                // Reactive mask: generated inside recordDispatch from the current
                // frame's G-buffer IDs flags (deformer/animated surfaces → less
                // ghosting). idsView is the same attachment PostComposite/TAA read.
                fin.frame         = f;
                fin.idsView       = gb[f].ids.view;
                fin.reactive      = true;
                fin.reactiveValue = 0.6f;
                fsrResetNext_ = false;

                auto pass = g.addPass("fsr", [this, fin, f](VkCommandBuffer c) mutable {
                    fin.cmd = c;
                    gpuTimings_->begin(c, TP_TAA, f);
                    fsr_->recordDispatch(fin);
                    gpuTimings_->end(c, TP_TAA, f);
                });
                declareUpscaler(pass, history);
                addUpscaledBloom(history);
                addHdrPostAndFinalize(history);
            }
#endif
            if (!resolved) {
                // ── POST STACK / TAA ────────────────────────────────────────────
                // Bloom pyramid + post composite (HDR post stack). The shade/
                // resolve wrote linear HDR into bloom_->sceneHdr (the shared
                // set's binding 1). The pyramid glows the bright highlights
                // (skipped when bloomIntensity_ == 0); the post composite then
                // closes the HDR path — exposure, white balance, tone map,
                // grade LUT, sRGB — into the TAA input image (render extent).
                addBloom();
                const auto taaInput = g.importImage("taa.input", view().taa_->inputImage(f), kColor, 1, kGeneral);
                auto post = g.addPass("post", [this, f, exposureBits, effBloomIntensity](VkCommandBuffer c) {
                    view().post_->recordDispatch(c, f, region().renderExt.width, region().renderExt.height,
                                                 static_cast<uint32_t>(toneMapping_),
                                                 exposureBits, preExpBits_, bgSolid_ ? &bgSolidColor_.r : nullptr,
                                                 effBloomIntensity, 0, 0, /*hdrMode=*/false);
                });
                post.use(sceneHdr, rg::sampled(kGeneral))
                        .use(bloom0, rg::sampled(kGeneral))
                        .use(ids, rg::sampled(kShaderRO))
                        .use(taaInput, rg::storageWrite());
                view().post_->declare(g, post);

                // Raster TAA / temporal upsampler. Reads the post composite's
                // output from the TAA input image (render extent), averages it
                // into the reprojected history (rgba16f, swapchain extent),
                // writes the result straight to the swapchain. When renderScale < 1 the
                // input is lower-res than the output, so this pass IS the
                // upscaler — jittered low-res samples accumulate into the
                // full-res history, reconstructing detail (no separate blit).
                // setViewTaa(0, false), no upscaler: the resolve passes the
                // current frame through; the camera uploads already zeroed the
                // jitter.
                const bool useHistory = !viewTaaOff();
                // Sharpening and motion blur are display-stage choices of the
                // primary; a secondary view is a plain temporal resolve,
                // unless it is a fisheye side view, whose pixels are the
                // primary's picture (without the sharpen its water read as a
                // soft band beside the primary's).
                const bool  displayStage = !secondary || view().lensRigFace;
                const bool  sharpen      = displayStage && sharpenStrength_ > 0.0f;
                const float mblur        = displayStage ? motionBlurAmount_ : 0.f;
                auto taa = g.addPass("taa", [this, f, imageIndex, useHistory, taaDtFrames, ext, ptExt, sharpen, mblur](VkCommandBuffer c) {
                    gpuTimings_->begin(c, TP_TAA, f);
                    view().taa_->recordResolve(c, f, imageIndex,
                                               region().renderExt.width, region().renderExt.height,
                                               region().swapExt.width, region().swapExt.height,
                                               useHistory, taaDtFrames,
                                               sharpen, sharpen ? sharpenStrength_ : 0.f,
                                               view().taaSkyReproj_.data(),
                                               static_cast<uint32_t>(region().dstX), static_cast<uint32_t>(region().dstY),
                                               ptExt.width, ptExt.height, ext.width, ext.height,
                                               view().taaDepthLin_.data(), mblur,
                                               view().taaJitterTexels_[0], view().taaJitterTexels_[1],
                                               view().lensRigFace ? ctx->swapchainExtent().height : 0u);
                    gpuTimings_->end(c, TP_TAA, f);
                });
                taa.use(motion, rg::sampled(kShaderRO))
                        .use(ids, rg::sampled(kShaderRO))
                        .use(depth, rg::sampled(kDepthRO))
                        .use(motionPrev, rg::sampled(kShaderRO))
                        .use(depthPrev, rg::sampled(kDepthRO))
                        .use(swap, rg::storageWrite());
                view().taa_->declareResolve(g, taa, f);
            }

            // ── End post stack / TAA ────────────────────────────────────────────
}

// Any visible ParticleField draws quads this frame. Read by
// sceneHasOverlayContent() so the overlay depth prepass runs (and unjitDepth is
// therefore valid) for a scene whose only overlay content is a field.
bool VulkanRenderer::Impl::sceneHasFieldBillboardRepr() const {
            for (const auto& [field, entryIndex] : particleFields_) {
                if (field && field->billboardRepr().enabled) return true;
            }
            return false;
        }

bool VulkanRenderer::Impl::sceneHasFieldBillboards() const {
            for (const auto& [field, entryIndex] : particleFields_) {
                if (field && field->billboardRepr().enabled && field->liveCount() > 0u) return true;
            }
            return false;
        }

// ── ParticleField billboards — one indirect draw per field ──────────────────
//
// Recorded INSIDE a render-pass instance the caller has already begun, which is
// what lets the primary's post-TAA overlay pass and a secondary view's own
// composite share it verbatim. A field is scene content, not a primary-view
// garnish: a CameraSensor looking at a campfire has to see the embers, and the
// same argument the density volume makes about being world-anchored and shared
// across views applies here to the shader.
//
// Per field this issues: one push constant, one (deduplicated) texture
// descriptor bind, and one vkCmdDrawIndirect whose instanceCount was written on
// the device. Nothing is sorted — additive blending commutes, so the frame
// buffer holds the same sum whatever order the fields and their particles
// arrive in, and this phase draws additive only.
void VulkanRenderer::Impl::recordFieldBillboards(VkCommandBuffer cb, VkPipeline pipe,
                                                 bool glowPass, VkPipeline pipeAlpha) {
            if (!particleFieldPass_) return;
            if (pipe == VK_NULL_HANDLE) return;
            const auto& states = particleFieldPass_->drawStates();
            if (states.empty()) return;

            // Unjittered camera: this pass runs AFTER the temporal resolve, so
            // the jitter that the G-buffer rasterized with has already been
            // removed from the image the quads composite onto.
            Matrix4 viewM, projM;
            std::memcpy(viewM.elements.data(), view().currViewUnjit_.data(), 64);
            std::memcpy(projM.elements.data(), view().currProjUnjit_.data(), 64);

            // F4: this view's record — the display transform (which moved out of
            // the push block to make room for this address) plus the fog terms
            // the quads are now attenuated by. A zero address means the block is
            // full; the shader would dereference null, so skip the whole draw.
            const VkDeviceAddress viewAddr = pushBillboardViewRecord(viewM, glowPass);
            if (viewAddr == 0) return;

            VkPipeline boundPipe = VK_NULL_HANDLE;
            const Texture* curTex = nullptr;
            bool curTexBound = false;
            std::unordered_map<const Texture*, VkDescriptorSet> setCache;
            // NOTE: this loop also bound a SET 1 — the field's density volume,
            // for the vertex stage's transmittance marches — until
            // plans/particle-volumetric-sprites R8 moved those marches into
            // recordFieldTransmittance's compute prepass. The image went with
            // them, so the billboard pass is back to the one descriptor it had
            // before that feature: the sprite texture.

            for (const auto& st : states) {
                if (!st.billboard || st.bbIndirect == VK_NULL_HANDLE || !st.field) continue;
                if (!layersShown(*st.field, view().cameraLayers)) continue;
                // The glow leg draws ONLY the fields that asked for one. That is
                // the per-field gate F4 item 1 requires: a 300k rain field never
                // enters this pass, so weather pays nothing at all for a feature
                // it does not use.
                if (glowPass && !st.glow) continue;

                // 4c: blending is PIPELINE state, so a field that composites
                // alpha-over needs its own object. The glow leg passes no alpha
                // pipeline — that target accumulates linear HDR for a bright
                // pass and is additive by definition — so a sprite field's halo
                // is additive there, which is what a halo is.
                VkPipeline want = (st.bbAlphaOver && pipeAlpha != VK_NULL_HANDLE)
                                          ? pipeAlpha
                                          : pipe;
                if (boundPipe != want) {
                    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, want);
                    boundPipe = want;
                }

                // The sprite texture, through the LEGACY path's cache, layout,
                // per-frame pool and 1x1 white default — reuse rather than a
                // second copy of all four. Deduplicated per texture because a
                // scene's fields usually share one (or, by default, none).
                const Texture* tex = st.field->billboardRepr().texture.get();
                if (!curTexBound || tex != curTex) {
                    VkDescriptorSet set = VK_NULL_HANDLE;
                    if (auto it = setCache.find(tex); it != setCache.end()) {
                        set = it->second;
                    } else {
                        const Image2D* texImg = ensureParticleTexture(tex);
                        if (!texImg) texImg = &particleWhiteTex_;
                        VkDescriptorSetAllocateInfo asi{};
                        asi.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                        asi.descriptorPool     = particleDescPools_[currentFrame];
                        asi.descriptorSetCount = 1;
                        asi.pSetLayouts        = &particleDescSetLayout_;
                        if (vkAllocateDescriptorSets(ctx->device(), &asi, &set) != VK_SUCCESS) continue;
                        VkDescriptorImageInfo dii{};
                        dii.imageView   = texImg->view;
                        dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        dii.sampler     = texImg->sampler;
                        VkWriteDescriptorSet w{};
                        w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        w.dstSet          = set;
                        w.dstBinding      = 0;
                        w.descriptorCount = 1;
                        w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                        w.pImageInfo      = &dii;
                        vulkan::updateDescriptorSets(ctx->device(), 1, &w, 0, nullptr);
                        setCache.emplace(tex, set);
                    }
                    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                            fieldBillboardPipelineLayout_, 0, 1, &set, 0, nullptr);
                    curTex      = tex;
                    curTexBound = true;
                }

                Matrix4 modelM, mvM;
                std::memcpy(modelM.elements.data(), st.field->matrixWorld->elements.data(), 64);
                mvM.multiplyMatrices(viewM, modelM);

                FieldBillboardPC pc{};
                std::memcpy(pc.proj, projM.elements.data(), 64);
                // ROWS of the affine view*model. Matrix4 is column-major, so
                // row i is elements[i], [i+4], [i+8], [i+12] — three dot
                // products in the shader and no layout convention to agree on.
                const auto& e = mvM.elements;
                for (int r = 0; r < 3; ++r) {
                    pc.mv[r][0] = static_cast<float>(e[r]);
                    pc.mv[r][1] = static_cast<float>(e[r + 4]);
                    pc.mv[r][2] = static_cast<float>(e[r + 8]);
                    pc.mv[r][3] = static_cast<float>(e[r + 12]);
                }
                pc.paramsAddr = st.bbParamsAddr;
                pc.viewAddr   = viewAddr;
                vkCmdPushConstants(cb, fieldBillboardPipelineLayout_,
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0, sizeof(pc), &pc);

                vkCmdDrawIndirect(cb, st.bbIndirect, 0, 1, sizeof(VkDrawIndirectCommand));
            }
        }

// ── A secondary view's field billboards, as graph passes ────────────────────
// The view's own billboard HDR layer: the fields with this view's camera into
// the layer's linear targets, then the display-space composite onto the view's
// colour target after its temporal resolve. Depth comes
// from this view's G-buffer, which the G-buffer pass left in DEPTH_STENCIL_
// READ_ONLY — it is the JITTERED depth rather than the primary's unjittered
// prepass, which is a sub-pixel disagreement on a soft sprite and not worth a
// second full-screen depth pass per view.
void VulkanRenderer::Impl::addSecondaryFieldBillboardPasses(rg::RenderGraph& g) {
            if (fieldBillboardPipelineLayout_ == VK_NULL_HANDLE || !sceneHasFieldBillboards()) return;
            const uint32_t f = currentFrame;
            ViewContext& v   = view();

            // R8/R9: this view's own transmittance prepass, re-dispatched over
            // the frame's one buffer. T_cam is a property of the EYE, so the
            // primary's answers are wrong for a sensor looking from somewhere
            // else — and the re-dispatch is what makes a shared buffer correct:
            // each view's draws are ordered between its own dispatch and the
            // next view's (the graph orders them: every one of them declares
            // the buffer).
            if (particleFieldPass_ && particleFieldPass_->transmittanceActive()) {
                auto pass = g.addPass("fieldTransmittance", [this](VkCommandBuffer c) { recordFieldTransmittance(c); });
                particleFieldPass_->declareTransmittance(g, pass, f);
                useParticleFields(g, pass, false);
            }

            // BillboardRepr::softDistance, from the depth these quads are tested
            // against below: this view's own G-buffer depth (one sample, jittered
            // by a sub-pixel on a soft ramp), in the layout the G-buffer pass
            // left it.
            const Image2D& gbDepth  = v.rasterGbufs[f].depth;
            const VkBuffer softDepth = addFieldSoftDepthPass(g, gbDepth.image, gbDepth.view, false,
                                                             {v.rasterGbufs[f].width, v.rasterGbufs[f].height});
            const rg::Access fragmentStorageRead{VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                                 VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                                 VK_IMAGE_LAYOUT_UNDEFINED, false};

            // ── The billboard HDR layer, per view ───────────────────────────
            // The primary's layer at this view's extent: the fields into the
            // two linear targets against this view's G-buffer depth, then the
            // display-space composite (the view's colour target is already
            // tone-mapped by its temporal resolve) — the same two draws the
            // primary's built-in TAA path makes in its overlay pass. The
            // targets are made in the prepare window (ensureFieldBillboard-
            // HdrLayer) once a field has a billboard representation; until
            // they match this view's extent there is nothing to draw into.
            {
                if (v.bbLayer_ && v.bbLayer_->extent().width == v.renderExt.width &&
                    v.bbLayer_->extent().height == v.renderExt.height) {
                    auto lp = g.addPass("fieldHdrLayer", [this](VkCommandBuffer c) {
                        ViewContext& vc = view();
                        const VkViewport vp{0.f, 0.f, float(vc.renderExt.width), float(vc.renderExt.height), 0.f, 1.f};
                        const VkRect2D   sc{{0, 0}, vc.renderExt};
                        vc.bbLayer_->beginSprites(c, currentFrame, vc.rasterGbufs[currentFrame].depth.view,
                                                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, vp, sc);
                        recordFieldBillboards(c, vc.bbLayer_->additivePipeline(), /*glowPass=*/false,
                                              vc.bbLayer_->alphaOverPipeline());
                        vkCmdEndRendering(c);
                    });
                    v.bbLayer_->declareSprites(g, lp, f, /*ownDepth=*/false);
                    lp.use(g.importImage("gbuf.depth", v.rasterGbufs[f].depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, 1,
                                         VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                           rg::depthAttachment(VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, false));
                    if (particleFieldPass_) {
                        lp.use(g.importBuffer("particles.transmittance", particleFieldPass_->transmittanceBuffer(f)),
                               rg::Access{VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                          VK_IMAGE_LAYOUT_UNDEFINED, false});
                    }
                    if (softDepth != VK_NULL_HANDLE)
                        lp.use(g.importBuffer("billboard.softDepth", softDepth), fragmentStorageRead);
                    useParticleFields(g, lp, true);

                    auto cp = g.addPass("fieldHdrComposite", [this](VkCommandBuffer c) {
                        ViewContext& vc = view();
                        VkRenderingAttachmentInfo colorAtt{};
                        colorAtt.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                        colorAtt.imageView   = vc.colorTarget.view;
                        colorAtt.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                        colorAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD;
                        colorAtt.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
                        VkRenderingInfo ri{};
                        ri.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
                        ri.renderArea.extent    = vc.outExt;
                        ri.layerCount           = 1;
                        ri.colorAttachmentCount = 1;
                        ri.pColorAttachments    = &colorAtt;
                        vkCmdBeginRendering(c, &ri);
                        const VkViewport vp{0.f, 0.f, float(vc.outExt.width), float(vc.outExt.height), 0.f, 1.f};
                        vkCmdSetViewport(c, 0, 1, &vp);
                        const VkRect2D sc{{0, 0}, vc.outExt};
                        vkCmdSetScissor(c, 0, 1, &sc);
                        vulkan::BillboardHdrLayer::CompositePC lpc{};
                        lpc.exposure    = currentExposure() / preExposure();// the layer is pre-exposed
                        lpc.toneMapMode = static_cast<uint32_t>(toneMapping_);
                        // Layer pixels per target pixel (1 at native size).
                        lpc.layerScale  = float(vc.renderExt.width) / float(vc.outExt.width);
                        const vulkan::OverlayGradeGpu grade = overlayGrade();
                        static_assert(sizeof(grade) == sizeof(lpc.grade));
                        std::memcpy(lpc.grade, &grade, sizeof(grade));
                        vc.bbLayer_->recordComposite(c, currentFrame, lpc);
                        vkCmdEndRendering(c);
                    });
                    cp.use(g.importImage("view.color", v.colorTarget.image, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                         VK_IMAGE_LAYOUT_GENERAL),
                           rg::colorAttachment(VK_IMAGE_LAYOUT_GENERAL));
                    v.bbLayer_->declareRead(g, cp, f, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
                }
            }
}

// ── R8/R9: the transmittance prepass, for the view about to draw ────────────
// Called immediately before a view's billboard draws and OUTSIDE its render-
// pass instance, because a compute dispatch cannot be recorded inside one. The
// PRIMARY calls it once, before the glow pass — the glow leg and the display
// leg are the same camera, so the second reads what the first dispatched. A
// SECONDARY calls it again with its own eye, re-dispatching over the same
// per-frame buffer behind its own barrier (R9): T_cam is a property of the
// view, so a shared buffer is only correct because the views are recorded
// sequentially and each one's draws sit between its dispatch and the next.
//
// The eye is the fourth column of the inverse UNJITTERED view — the same matrix
// recordFieldBillboards builds its push block from, so the position the march
// starts toward and the position the quad is projected onto cannot disagree.
//
// No-op, and not even the inverse, when no visible field marches.
void VulkanRenderer::Impl::recordFieldTransmittance(VkCommandBuffer cb) {
            if (!particleFieldPass_ || !particleFieldPass_->transmittanceActive()) return;
            THREEPP_CPUPROF("frame.O6_transmittanceRec");

            Matrix4 viewInv;
            std::memcpy(viewInv.elements.data(), view().currViewUnjit_.data(), 64);
            viewInv.invert();
            const float camWorld[3] = {static_cast<float>(viewInv.elements[12]),
                                       static_cast<float>(viewInv.elements[13]),
                                       static_cast<float>(viewInv.elements[14])};
            particleFieldPass_->recordTransmittance(cb, camWorld, bbSunDirWorld_);
        }

// ── BillboardRepr::softDistance: the scene's linear depth, for the view about
// to draw ──────────────────────────────────────────────────────────────────────
// One compute pass ahead of the view's billboard passes (a dispatch cannot be
// recorded inside their render-pass instance), turning the depth they are
// tested against into metres. Everything the dispatch needs is frozen here, at
// graph-build time, from THIS view's camera: the linearisation comes from the
// inverse of the unjittered projection the quads are projected with, whose z
// and w rows the G-buffer's xy jitter never reaches, so it serves the
// primary's unjittered prepass and a secondary's jittered G-buffer alike.
//
// Nothing at all — not the object, not a buffer, not a pass — until a visible
// field asks for a soft edge.
VkBuffer VulkanRenderer::Impl::addFieldSoftDepthPass(rg::RenderGraph& g, VkImage depth,
                                                     VkImageView depthView, bool multisampled,
                                                     VkExtent2D ext) {
            if (!particleFieldPass_ || !particleFieldPass_->softActive()) return VK_NULL_HANDLE;
            if (depth == VK_NULL_HANDLE || depthView == VK_NULL_HANDLE) return VK_NULL_HANDLE;
            if (!billboardSoftDepth_) {
                billboardSoftDepth_ = std::make_unique<vulkan::BillboardSoftDepth>(
                        *ctx, kFramesInFlight, [this](Buffer&& b) { retire(std::move(b)); });
            }
            Matrix4 projInv;
            std::memcpy(projInv.elements.data(), view().currProjUnjit_.data(), 64);
            projInv.invert();
            float inv[16];
            for (int i = 0; i < 16; ++i) inv[i] = static_cast<float>(projInv.elements[i]);

            vulkan::BillboardSoftDepth::Dispatch d;
            if (!billboardSoftDepth_->prepare(view().id, currentFrame, frameSerial_, ext, depthView,
                                              multisampled, inv, d)) {
                return VK_NULL_HANDLE;
            }
            auto pass = g.addPass("fieldSoftDepth", [this, d](VkCommandBuffer c) {
                THREEPP_CPUPROF("frame.O7_softDepthRec");
                billboardSoftDepth_->record(c, d);
            });
            billboardSoftDepth_->declare(g, pass, depth, d);
            return d.target.buffer;
        }

// ── F4: the per-VIEW billboard record ───────────────────────────────────────
//
// Two things the quads need that belong to the camera and the frame rather than
// to the field: the display transform, and the fog medium.
//
// FOG. F3 shipped billboards with none — the legacy path's overlay-fog UBO is
// bound at set 1 for particle.frag only, and the field pipeline is deliberately
// descriptor-free — so a distant ember in the fjord's murk read as crisp as a
// near one. The terms here are the SAME snapshot the legacy path takes a few
// hundred lines below; they ride a buffer_reference instead of a set, which is
// what keeps this pass out of the VUID-03047 zone entirely (F3 note 2).
//
// The plan proposed also marching the PARTICLE-DENSITY volumes here, on the
// premise that their addresses are push-constant reachable. They are not: a
// density volume is a 3D IMAGE (r16f, binding 69, hardware trilinear), and an
// image cannot be reached by device address at all — sampling one from this
// shader would mean binding the whole density descriptor array and giving up
// the property the previous paragraph is about. Deferred, deliberately: the
// acceptance test ("distant embers in fjord murk must visibly dim") is the
// height-fog/murk term, which is exactly what this does, and an ember inside a
// smoke plume is a second-order effect against that.
VkDeviceAddress VulkanRenderer::Impl::pushBillboardViewRecord(const Matrix4& viewM,
                                                              bool linearOut) {
            if (!particleFieldPass_) return 0;

            vulkan::BillboardViewGpu rec{};
            // exposure, toneMapMode and grade stay zero: the sprites are
            // written in linear radiance and tone-mapped by the composites.
            rec.flags       = linearOut ? vulkan::kBbViewLinearOut : 0u;
            rec.preExposure = preExposure();

            const bool medium = mediumActiveThisFrame_ || murkDensity_ > 0.f;
            if (medium) {
                rec.flags |= vulkan::kBbViewFogActive;
                if (murkSpriteForeshortening_) rec.flags |= vulkan::kBbViewRefractFlux;
                rec.hfDensity     = mediumActiveThisFrame_ ? mediumDensityThisFrame_ : 0.f;
                rec.hfBaseY       = mediumBaseYThisFrame_;
                rec.hfFalloff     = mediumFalloffThisFrame_;
                rec.hfAir         = mediumActiveThisFrame_ ? mediumAirThisFrame_ : 0.f;
                rec.murkDensity   = murkDensity_;
                rec.murkSigma[0]  = murkSigma_[0];
                rec.murkSigma[1]  = murkSigma_[1];
                rec.murkSigma[2]  = murkSigma_[2];
                rec.waterSurfaceY = fogWaterSurfaceY_;
                // The inverse view supplies the camera height and the world-Y
                // row, which is all the fragment needs to reconstruct a
                // particle's world Y from its view-space position — the same
                // three-float trick the legacy overlay fog uses, and cheaper
                // than carrying a full world position per vertex.
                Matrix4 viewInv = viewM;
                viewInv.invert();
                const auto& iv = viewInv.elements;
                rec.camWorldY       = static_cast<float>(iv[13]);
                rec.viewToWorldY[0] = static_cast<float>(iv[1]);
                rec.viewToWorldY[1] = static_cast<float>(iv[5]);
                rec.viewToWorldY[2] = static_cast<float>(iv[9]);
            }

            // ── 4c: the sun, rotated into VIEW space ────────────────────────
            // BillboardRepr::lit evaluates one HG lobe against it, and the
            // vertex stage has the view-space particle position and no way back
            // to world — so the basis change happens here, once per view per
            // frame, out of the snapshot updateLightsUbo already took of the
            // scene's brightest DirectionalLight.
            //
            // Rotation only: a direction has no translation, so this is the
            // upper-left 3x3 of the view matrix applied to the world vector,
            // which for the column-major Matrix4 is three dot products against
            // its columns... expressed as the rows of the 3x3, i.e. elements
            // 0/4/8 for x. Unconditional: three multiplies for a field that is
            // not lit, against a branch that would have to be taken anyway.
            {
                const auto& ve = viewM.elements;
                const float* s = bbSunDirWorld_;
                rec.sunDir[0] = static_cast<float>(ve[0] * s[0] + ve[4] * s[1] + ve[8] * s[2]);
                rec.sunDir[1] = static_cast<float>(ve[1] * s[0] + ve[5] * s[1] + ve[9] * s[2]);
                rec.sunDir[2] = static_cast<float>(ve[2] * s[0] + ve[6] * s[1] + ve[10] * s[2]);
                for (int i = 0; i < 3; ++i) {
                    rec.sunRadiance[i] = bbSunRadiance_[i];
                    rec.ambient[i]     = bbAmbient_[i];
                    // ...and the WORLD vector as well, unrotated. The density
                    // volume the sprite marches is world-anchored, so the
                    // transmittance legs live in world space while the phase
                    // lobe above lives in view space; both are cheaper to carry
                    // than to reconstruct.
                    rec.sunDirWorld[i] = bbSunDirWorld_[i];
                }
                // The eye, world space: the fourth column of the inverse view.
                // Recomputed rather than taken from the fog block above, which
                // only runs when a medium is active and only keeps its Y.
                Matrix4 vinv = viewM;
                vinv.invert();
                rec.camWorld[0] = static_cast<float>(vinv.elements[12]);
                rec.camWorld[1] = static_cast<float>(vinv.elements[13]);
                rec.camWorld[2] = static_cast<float>(vinv.elements[14]);
            }

            // ── BillboardRepr::softDistance ─────────────────────────────────
            // This view's linear depth, if addFieldSoftDepthPass built one this
            // frame. The glow leg draws the same quads into a target of half the
            // display extent (BillboardGlowPass: width / 2, rounded down), so
            // its fragments read every second texel of the same buffer and the
            // halo fades exactly where the sprite does.
            if (billboardSoftDepth_) {
                const auto t = billboardSoftDepth_->target(view().id, currentFrame, frameSerial_);
                if (t.address != 0) {
                    rec.softDepthAddr   = t.address;
                    rec.softDepthWidth  = t.width;
                    rec.softDepthHeight = t.height;
                    rec.softDepthScale  = linearOut ? 2.f : 1.f;
                }
            }
            return particleFieldPass_->pushViewRecord(currentFrame, rec);
        }

vulkan::OverlayGradeGpu VulkanRenderer::Impl::overlayGrade() const {
            if (!overlayColorGrade_ || !view().post_) return {};
            return gradeOf(*view().post_);
        }

vulkan::OverlayGradeGpu VulkanRenderer::Impl::gradeOf(const vulkan::PostComposite& post) {
            vulkan::OverlayGradeGpu g{};
            if (post.whiteBalanceActive()) {
                const float* m = post.whiteBalanceMatrix();
                for (int c = 0; c < 3; ++c) {
                    g.wbRow0[c] = m[c];
                    g.wbRow1[c] = m[3 + c];
                    g.wbRow2[c] = m[6 + c];
                }
                g.flags |= vulkan::kOverlayGradeWhiteBalance;
            }
            if (post.colorGradeActive()) {
                const auto& cg = post.colorGrade();
                for (int c = 0; c < 3; ++c) {
                    g.lift[c]  = cg.lift[c];
                    g.gamma[c] = cg.gamma[c];
                    g.gain[c]  = cg.gain[c];
                }
                g.saturation = cg.saturation;
                g.contrast   = cg.contrast;
                g.flags |= vulkan::kOverlayGradeLut;
            }
            return g;
        }

// ── F4: the billboard glow source + pyramid ─────────────────────────────────
//
// Recorded between addUpscaleAndPostPasses and recordHybridOverlay: the composite
// that consumes it is a draw INSIDE the overlay render-pass instance, and a
// compute pyramid cannot run inside one. Nothing about the billboard composite
// point moves.
void VulkanRenderer::Impl::recordFieldBillboardGlow(VkCommandBuffer cb) {

            if (!billboardGlowReadyThisFrame_ || !billboardGlow_) return;
            if (fieldBillboardGlowPipeline_ == VK_NULL_HANDLE) return;

            const VkExtent2D gext = billboardGlow_->srcExtent();
            if (gext.width == 0 || gext.height == 0) return;

            // ── Occlusion ───────────────────────────────────────────────────
            // The overlay depth prepass has already laid this frame's occluders
            // into the overlay pass's depth attachment; reduce that buffer to
            // the glow target's half extent so the second draw of the sparks is
            // depth-tested exactly like the sharp one. The predicate below is
            // the prepass's own, verbatim: when it did not run there is no
            // occluder buffer, and recordDepthReduce clears to the far plane
            // instead — the un-occluded behaviour this pass shipped with.
            const bool overlayMsaa = overlaySamples() > 1;
            const bool depthValid  = !view().secondary &&
                                    overlayDepthPrepassPipeline != VK_NULL_HANDLE &&
                                    sceneHasOverlayContent();
            VkImageView srcDepthView = VK_NULL_HANDLE;
            VkImage     srcDepthImg  = VK_NULL_HANDLE;
            VkExtent2D  srcDepthExt{};
            if (depthValid) {
                srcDepthView = overlayMsaa ? overlayMsDepth_.view
                                           : view().rasterGbufs[currentFrame].unjitDepth.view;
                srcDepthImg  = overlayMsaa ? overlayMsDepth_.image
                                           : view().rasterGbufs[currentFrame].unjitDepth.image;
                srcDepthExt  = viewOutExtent();
            }
            // The prepass left the image in DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            // the graph pass declares this sampled read of it
            // (BillboardGlowPass::declare), which orders it after the prepass.
            (void) srcDepthImg;
            billboardGlow_->recordDepthReduce(cb, currentFrame, srcDepthView, overlayMsaa,
                                              srcDepthExt);

            VkRenderingAttachmentInfo colorAtt{};
            colorAtt.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            colorAtt.imageView   = billboardGlow_->srcView(currentFrame);
            colorAtt.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            // CLEAR, not LOAD: the target accumulates one frame's sparks and
            // nothing else, so there is no history to preserve and a clear is
            // cheaper than the read-modify-write a LOAD implies.
            colorAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR;
            colorAtt.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
            colorAtt.clearValue.color = {{0.f, 0.f, 0.f, 0.f}};

            VkRenderingInfo ri{};
            ri.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea.offset    = {0, 0};
            ri.renderArea.extent    = gext;
            ri.layerCount           = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments    = &colorAtt;
            // Read-only: the sparks are additive and must not occlude each
            // other, exactly as in the sharp overlay pass.
            VkRenderingAttachmentInfo glowDepthAtt{};
            glowDepthAtt.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            glowDepthAtt.imageView   = billboardGlow_->depthView(currentFrame);
            glowDepthAtt.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            glowDepthAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD;
            glowDepthAtt.storeOp     = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            ri.pDepthAttachment      = &glowDepthAtt;
            vkCmdBeginRendering(cb, &ri);
            VkViewport vp{0.f, 0.f, float(gext.width), float(gext.height), 0.f, 1.f};
            vkCmdSetViewport(cb, 0, 1, &vp);
            VkRect2D sc{{0, 0}, gext};
            vkCmdSetScissor(cb, 0, 1, &sc);
            recordFieldBillboards(cb, fieldBillboardGlowPipeline_, /*glowPass=*/true);
            vkCmdEndRendering(cb);

            billboardGlow_->recordPyramid(cb, currentFrame,
                                          particleFieldPass_->glowThreshold());
        }

// Lazy creation, in the PREPARE window. A scene with no glow-enabled field
// never gets here, so it allocates no offscreen target, compiles no pipeline
// and records no pass — the "weather pays nothing" half of F4 item 1's gate.
void VulkanRenderer::Impl::ensureFieldBillboardGlow() {

            billboardGlowReadyThisFrame_ = false;
            if (!particleFieldPass_ || !particleFieldPass_->glowActive()) return;
            if (fieldBillboardGlowPipeline_ == VK_NULL_HANDLE) return;// pipelines not built yet

            if (!billboardGlow_) {
                billboardGlow_ = std::make_unique<vulkan::BillboardGlowPass>(
                        *ctx, cmdPool, kFramesInFlight);
                billboardGlow_->setTransientPool(transientPool_.get(), 0);
                createFieldGlowCompositePipeline();
            }
            if (fieldGlowCompositePipeline_ == VK_NULL_HANDLE) return;

            const VkExtent2D ext = ctx->swapchainExtent();
            billboardGlowReadyThisFrame_ =
                    billboardGlow_->ensureImages(ext.width, ext.height);
        }

// ── The billboard HDR layer (BillboardHdrLayer.hpp) ─────────────────────────
//
// Lazy creation, in the PREPARE window, on the first frame a visible field
// draws quads; a scene without one allocates and compiles nothing for it.
void VulkanRenderer::Impl::ensureFieldBillboardHdrLayer() {
            billboardHdrLayerReady_ = false;
            if (!particleFieldPass_ || !bbLayerPipes_ || !sceneHasFieldBillboardRepr()) return;

            // The primary. Its own one-sample depth only where the sprites
            // cannot test against the overlay depth directly: a multisampled
            // overlay, or a scene whose splat clouds stamp that depth (the
            // latch splatStampPrepare follows).
            if (!billboardHdrLayerPass_) {
                billboardHdrLayerPass_ = std::make_unique<vulkan::BillboardHdrLayer>(
                        *ctx, cmdPool, kFramesInFlight, *bbLayerPipes_, /*secondaryView=*/false);
            }
            const VkExtent2D ext = ctx->swapchainExtent();
            billboardHdrLayerReady_ = billboardHdrLayerPass_->ensureImages(
                    ext.width, ext.height, overlaySamples() > 1 || splatOverlayDepth_);

            // Every secondary view: its own targets at its extent, never an own
            // depth (it tests against its one-sample G-buffer depth and has no
            // overlay pass or splat stamp).
            for (std::size_t i = 1; i < views_.size(); ++i) {
                ViewContext* v = views_[i].get();
                if (!v || v->waterMirror) continue;
                if (!v->bbLayer_) {
                    v->bbLayer_ = std::make_unique<vulkan::BillboardHdrLayer>(
                            *ctx, cmdPool, kFramesInFlight, *bbLayerPipes_, /*secondaryView=*/true);
                }
                // At the view's RENDER extent: the sprites test against its
                // G-buffer depth, which is that size (a fisheye side view
                // renders below its output size and upsamples).
                v->bbLayer_->ensureImages(v->renderExt.width, v->renderExt.height, /*ownDepth=*/false);
            }
        }

// The primary's fields, drawn exactly as the overlay pass used to draw them
// (same loop, same per-view record, field order and, within a field, slot
// order) into the layer's two linear targets.
//
// DEPTH. The sprites test against the overlay pass's own depth, from the
// overlay depth prepass. At one sample and without a splat stamp it is attached
// directly, read-only. Otherwise the layer's own one-sample depth is filled
// first: a copy of the overlay's, then the splat stamp into that copy. Under a
// multisampled overlay the copy keeps the FARTHEST sample of each pixel, so on
// a silhouette pixel a bright field behind a thin occluder shows at full
// strength where the old per-sample test gave it partial coverage. Known, kept
// as built. The overlay pass stamps
// its own buffer later, after the overlays the stamp exempts, so the clouds
// must reach the sprites' depth here.
void VulkanRenderer::Impl::recordFieldBillboardHdrLayer(VkCommandBuffer cb, bool ownDepth, bool stamp) {
            if (!billboardHdrLayerPass_) return;
            vulkan::BillboardHdrLayer& layer = *billboardHdrLayerPass_;
            const bool  msaa         = overlaySamples() > 1;
            VkImageView overlayDepth = msaa ? overlayMsDepth_.view
                                            : view().rasterGbufs[currentFrame].unjitDepth.view;
            if (ownDepth) {
                layer.recordDepthCopy(cb, currentFrame, overlayDepth, msaa);
                if (stamp) recordSplatStampDraw(cb, splatStampLayerPipeline_);
                vkCmdEndRendering(cb);
                vulkan::BillboardHdrLayer::depthWritten(cb);
            }
            // The overlay pass's pane (split-screen), which the sprites were
            // always drawn under.
            const VkViewport vp{float(region().dstX), float(region().dstY),
                                float(region().swapExt.width), float(region().swapExt.height), 0.f, 1.f};
            const VkRect2D   sc{{region().dstX, region().dstY}, region().swapExt};
            layer.beginSprites(cb, currentFrame, ownDepth ? layer.ownDepthView(currentFrame) : overlayDepth,
                               ownDepth ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                               vp, sc);
            recordFieldBillboards(cb, layer.additivePipeline(), /*glowPass=*/false, layer.alphaOverPipeline());
            vkCmdEndRendering(cb);
        }

// The primary's billboard passes that must run before anything consumes the
// sprites: the transmittance prepass (shared with the glow leg), the soft-depth
// buffer, and the layer itself. On the upscaler path they are added ahead of
// the post composite, which blends the layer into the scene; on the built-in
// TAA path at the head of the tail. Once per frame (bbFrontAdded_).
void VulkanRenderer::Impl::addFieldBillboardFrontPasses(rg::RenderGraph& g) {
            if (bbFrontAdded_) return;
            bbFrontAdded_ = true;
            const uint32_t f = currentFrame;
            const rg::BufferHandle trans =
                    particleFieldPass_ ? g.importBuffer("particles.transmittance",
                                                        particleFieldPass_->transmittanceBuffer(f))
                                       : rg::BufferHandle{};
            const rg::Access vertexStorageRead{VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                                               VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                               VK_IMAGE_LAYOUT_UNDEFINED, false};
            const rg::Access fragmentStorageRead{VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                                 VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                                 VK_IMAGE_LAYOUT_UNDEFINED, false};

            // ── R8: the transmittance prepass ───────────────────────────────
            // Here rather than inside any billboard pass, because the layer and
            // the glow leg draw the PRIMARY camera's quads (the glow leg is
            // the layer's content a second time), so one dispatch serves both.
            if (particleFieldPass_ && particleFieldPass_->transmittanceActive()) {
                auto pass = g.addPass("fieldTransmittance", [this](VkCommandBuffer c) { recordFieldTransmittance(c); });
                particleFieldPass_->declareTransmittance(g, pass, f);
                useParticleFields(g, pass, false);
            }

            // ── BillboardRepr::softDistance: the occluders, in metres ───────
            // From the overlay depth prepass, the buffer the sprites are
            // depth-tested against, at the DISPLAY extent and unjittered, so
            // the fade ends exactly where the hard line was at any render scale
            // and behind any upscaler. No pass unless a field asks.
            bbFrontSoftDepth_ = VK_NULL_HANDLE;
            if (overlayDepthPrepassActive()) {
                const Image2D& od = overlayDepthImage();
                bbFrontSoftDepth_ = addFieldSoftDepthPass(g, od.image, od.view, overlaySamples() > 1, viewOutExtent());
            }

            // ── The layer ───────────────────────────────────────────────────
            // Needs the overlay depth prepass (the sprites' occluders) and the
            // overlay pass (the glow composite, and on the TAA path the layer's
            // own composite).
            billboardHdrLayerThisFrame_ = billboardHdrLayerReady_ && billboardHdrLayerPass_ &&
                                          overlayDepthPrepassActive() && hybridOverlayActive();
            if (!billboardHdrLayerThisFrame_) return;
            // The own depth exists exactly when one of these needs it
            // (ensureFieldBillboardHdrLayer); without it there is no layer
            // this frame rather than a wrong occlusion.
            const bool hasOwn   = billboardHdrLayerPass_->hasOwnDepth();
            const bool stamp    = hasOwn && splatStampPrepare() && splatStampLayerPipeline_ != VK_NULL_HANDLE;
            const bool ownDepth = stamp || overlaySamples() > 1;
            if (ownDepth && !hasOwn) {
                billboardHdrLayerThisFrame_ = false;
                return;
            }
            auto lp = g.addPass("fieldHdrLayer", [this, ownDepth, stamp](VkCommandBuffer c) {
                gpuTimings_->begin(c, TP_BillboardLayer, currentFrame);
                recordFieldBillboardHdrLayer(c, ownDepth, stamp);
                gpuTimings_->end(c, TP_BillboardLayer, currentFrame);
            });
            billboardHdrLayerPass_->declareSprites(g, lp, f, ownDepth);
            constexpr auto kDepthRO = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            const auto overlayDepthImg = g.importImage("overlay.depth", overlayDepthImage().image,
                                                       VK_IMAGE_ASPECT_DEPTH_BIT, 1, VK_IMAGE_LAYOUT_UNDEFINED);
            if (ownDepth) {
                lp.use(overlayDepthImg, rg::sampled(kDepthRO, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT));
            } else {
                lp.use(overlayDepthImg, rg::depthAttachment(kDepthRO, false));
            }
            if (stamp) {
                lp.use(g.importImage("splat.depthAov", view().rasterGbufs[f].splatDepth.image,
                                     VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_GENERAL),
                       rg::storageRead(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT));
            }
            lp.use(trans, vertexStorageRead);
            if (bbFrontSoftDepth_ != VK_NULL_HANDLE)
                lp.use(g.importBuffer("billboard.softDepth", bbFrontSoftDepth_), fragmentStorageRead);
            useParticleFields(g, lp, true);
        }

bool VulkanRenderer::Impl::prepareWindscreens() {
            windscreensThisFrame_ = false;
            windscreenPanes_.clear();
            if (!windscreenPass_ || view().secondary) return false;

            Matrix4 vp, invVp, viewInv;
            std::memcpy(vp.elements.data(), view().currVPunjit_.data(), 64);
            invVp.copy(vp).invert();
            std::memcpy(viewInv.elements.data(), view().currViewUnjit_.data(), 64);
            viewInv.invert();
            const VkExtent2D ext = ctx->swapchainExtent();
            const auto&      reg = region();

            for (const auto& sp : entrySpans_) {
                if (sp.count == 0u || sp.first >= lastVisibleEntries_.size()) continue;
                const MeshEntry& en = lastVisibleEntries_[sp.first];
                if (!en.isWindscreen || en.hidden || !layersShown(*en.mesh, primaryLayers_)) continue;
                const auto* ws = dynamic_cast<const Windscreen*>(en.mesh);
                if (!ws) continue;
                if (windscreenPanes_.size() >= vulkan::WindscreenPass::kMaxPanes) break;

                vulkan::WindscreenPass::Pane pane{};
                auto& g = pane.gpu;
                Matrix4 model, invModel;
                std::memcpy(model.elements.data(), en.worldMatrix.data(), 64);
                invModel.copy(model).invert();
                std::memcpy(g.model, model.elements.data(), 64);
                std::memcpy(g.invModel, invModel.elements.data(), 64);
                std::memcpy(g.viewProj, vp.elements.data(), 64);
                std::memcpy(g.invViewProj, invVp.elements.data(), 64);
                g.eye[0] = viewInv.elements[12];
                g.eye[1] = viewInv.elements[13];
                g.eye[2] = viewInv.elements[14];
                const auto& sh = ws->shape();
                g.shape[0] = sh.width;
                g.shape[1] = sh.topWidth;
                g.shape[2] = sh.height;
                g.shape[3] = sh.cornerRadius;
                g.bend[0]  = sh.bendRadius > 0.f ? 0.5f / sh.bendRadius : 0.f;
                g.bend[1]  = sh.bendRadiusY > 0.f ? 0.5f / sh.bendRadiusY : 0.f;
                g.bend[2]  = std::clamp(ws->surface.contactAngle, 5.f, 170.f) * 3.14159265f / 180.f;
                g.bend[3]  = std::max(ws->dropBlur, 0.f);
                g.tint[0]  = ws->tint.r;
                g.tint[1]  = ws->tint.g;
                g.tint[2]  = ws->tint.b;
                g.tint[3]  = 1.f;
                g.cabin[0] = ws->cabin.r;
                g.cabin[1] = ws->cabin.g;
                g.cabin[2] = ws->cabin.b;
                g.viewport[0] = static_cast<float>(reg.dstX);
                g.viewport[1] = static_cast<float>(reg.dstY);
                g.viewport[2] = static_cast<float>(reg.swapExt.width);
                g.viewport[3] = static_cast<float>(reg.swapExt.height);
                g.outSize[0]  = static_cast<float>(ext.width);
                g.outSize[1]  = static_cast<float>(ext.height);
                g.outSize[2]  = ext.width ? 1.f / static_cast<float>(ext.width) : 0.f;
                g.outSize[3]  = ext.height ? 1.f / static_cast<float>(ext.height) : 0.f;
                // Focal length in output pixels: proj[1][1] spans half the height.
                g.misc[0] = view().currProjUnjit_[5] * 0.5f * static_cast<float>(reg.swapExt.height);
                // The thin lens of the depth of field (addDof below): the drops
                // draw after it, so they take their own defocus from the aperture.
                if (dofEnabled_ && !view().orthoFrame_) {
                    const float fl = prepOut().filmHeightM * 0.5f / std::max(prepOut().tanHalfFovY, 1e-3f);
                    const float S  = std::max(focusDistance_, fl * 2.f);
                    g.misc[1] = fl / (2.f * std::max(camAperture_, 0.1f)) * S / (S - fl);
                    g.misc[2] = S;
                }
                pane.drops       = &ws->drops();
                pane.film        = &ws->film();
                pane.filmColumns = static_cast<uint32_t>(ws->filmColumns());
                pane.filmRows    = static_cast<uint32_t>(ws->filmRows());
                windscreenPanes_.push_back(pane);
            }
            if (windscreenPanes_.empty()) return false;

            windscreenPass_->ensurePipelines(ctx->swapchainFormat(), overlaySampleBits());
            windscreenPass_->resize(ext.width, ext.height);
            if (!windscreenPass_->prepare(currentFrame, windscreenPanes_,
                                          view().rasterGbufs[currentFrame].depth.view))
                return false;
            windscreensThisFrame_ = true;
            return true;
}

void VulkanRenderer::Impl::recordHybridOverlay(VkCommandBuffer cb, uint32_t imageIndex, bool stampActive) {
            const VkImage img    = ctx->swapchainImages()[imageIndex];
            const VkExtent2D ext = ctx->swapchainExtent();

            // ── Hybrid raster overlay pass ─────────────────────────────────────
            // Wireframe-flagged meshes (any material with wireframe == true)
            // and overlay-layer-tagged meshes drawn on top of the post-TAA
            // image. Depth-tested against the existing raster G-buffer depth
            // so overlays are correctly occluded by the rendered scene's
            // surfaces. No depth writes — the depth attachment stays
            // unchanged for the next frame's ray-query + denoise consumption.
            // Line/LineSegments objects are drawn here too, via their own
            // topology pipelines and the per-Line vertex buffer cache
            // (ensureLineGeometryUploaded).
            //
            // Skip the whole block when not in hybrid (depth attachment isn't
            // built), pipeline failed to create, or the early scan didn't
            // find any overlay candidates this frame.
            if (overlayWireframePipeline != VK_NULL_HANDLE) {
                // Gate on the same current-frame answer the unjittered-depth
                // prepass keyed off, so the prepass that filled + transitioned
                // unjitDepth to DEPTH_STENCIL_READ_ONLY_OPTIMAL ran iff we draw
                // here and read it (see sceneHasOverlayContent()).
                const bool hasOverlay = sceneHasOverlayContent();

                if (hasOverlay) {
                    gpuTimings_->begin(cb, TP_OverlayDraw, currentFrame);
                    // Siblings, stop()ped in turn: the pass setup (inject, the
                    // stamp's descriptor), the overlay item scan + draws, the
                    // particle systems, the field billboards + glow.
                    THREEPP_CPUPROF_NAMED(profOverlay, "frame.O1_overlaySetup");
                    // Idempotent — the depth prepass already made these this
                    // frame; this only matters if the prepass pipeline is
                    // missing. No-op at 1 sample.
                    ensureOverlayMsaaImages(ext);
                    // Hardware MSAA: rasterize the whole overlay into
                    // overlayMsColor_/overlayMsDepth_ at N samples and let
                    // vkCmdEndRendering RESOLVE onto the swapchain — the
                    // mechanism GL gets from its 4x default framebuffer.
                    // Falls back to the original direct-to-swapchain path
                    // (no inject, no scratch copy, no resolve) at 1 sample.
                    //
                    // EXACTLY the predicate the depth prepass keyed off, and
                    // the one createRasterGbufImages used to decide whether to
                    // allocate unjitDepth at all. They must not disagree: in
                    // MSAA mode unjitDepth does not exist, and at 1 sample
                    // overlayMs* do not.
                    const bool overlayMsaa = overlaySamples() > 1;

                    // Splat depth stamp (stampActive, from splatStampPrepare
                    // while the graph was built): the draw sits inside the pass
                    // below, between the overlays kSplatUnoccludedOverlayLayer
                    // exempts and everything else, and the depth attachment is
                    // WRITABLE — the stamp is the pass's one depth write.
                    //
                    // The graph pass (addTailPasses) arrives with the swapchain
                    // in TRANSFER_SRC_OPTIMAL under MSAA (COLOR_ATTACHMENT_
                    // OPTIMAL otherwise), the scratch in TRANSFER_DST_OPTIMAL,
                    // the MS colour in COLOR_ATTACHMENT_OPTIMAL and the depth in
                    // the layout the attachment below names.
                    if (overlayMsaa) {
                        // The swapchain holds the composited scene and becomes
                        // the RESOLVE TARGET, so it can neither be loaded into
                        // the MS target nor sampled by a draw inside the pass.
                        // Copy it to a 1-sample scratch first; the inject draw
                        // then seeds every sample from that.
                        VkImageCopy region{};
                        region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                        region.srcSubresource.layerCount = 1;
                        region.dstSubresource = region.srcSubresource;
                        region.extent = {ext.width, ext.height, 1};
                        vkCmdCopyImage(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       overlayAaScratch_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       1, &region);

                        VkImageMemoryBarrier2 post[2]{};
                        // scratch: transfer write → inject's fragment sample
                        post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                        post[0].srcStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                        post[0].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                        post[0].dstStageMask  = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
                        post[0].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                        post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        post[0].image = overlayAaScratch_.image;
                        // swapchain: transfer read → the pass's resolve target
                        post[1] = post[0];
                        post[1].srcStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                        post[1].srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                        post[1].dstStageMask  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                        post[1].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                        post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        post[1].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                        post[1].image = img;
                        for (auto& b : post) {
                            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                            b.subresourceRange.levelCount = 1;
                            b.subresourceRange.layerCount = 1;
                        }
                        VkDependencyInfo dPost{};
                        dPost.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                        dPost.imageMemoryBarrierCount = 2;
                        dPost.pImageMemoryBarriers = post;
                        vkCmdPipelineBarrier2(cb, &dPost);
                    }
                    // (1 sample: the overlay composites straight onto the
                    // full-resolution swapchain — TAA wrote it directly,
                    // upscaling there if renderScale < 1, so there is no
                    // render-extent target here even in scaled mode.)

                    VkRenderingAttachmentInfo colorAtt{};
                    colorAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                    if (overlayMsaa) {
                        colorAtt.imageView          = overlayMsColor_.view;
                        colorAtt.imageLayout        = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                        // DONT_CARE both ways: the inject draw writes every
                        // pixel, and only the resolve output is kept.
                        colorAtt.loadOp             = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                        colorAtt.storeOp            = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                        colorAtt.resolveMode        = VK_RESOLVE_MODE_AVERAGE_BIT;
                        colorAtt.resolveImageView   = ctx->swapchainImageViews()[imageIndex];
                        colorAtt.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    } else {
                        colorAtt.imageView   = ctx->swapchainImageViews()[imageIndex];
                        colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                        colorAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD;
                        colorAtt.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
                    }

                    // Depth from the overlay depth prepass, LOAD_OP_LOAD both
                    // ways. Read-only when nothing writes it (the overlay
                    // draws never do — STORE_OP_NONE says so). When the splat
                    // stamp draws inside this pass, splatStampPrepare already
                    // transitioned the image to DEPTH_ATTACHMENT_OPTIMAL and
                    // the stamp's write must be kept (STORE) — the next
                    // consumer is the next frame's prepass, which clears from
                    // UNDEFINED, so the writable layout is never handed back.
                    VkRenderingAttachmentInfo depthAtt{};
                    depthAtt.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                    depthAtt.imageView   = overlayMsaa ? overlayMsDepth_.view
                                                       : view().rasterGbufs[currentFrame].unjitDepth.view;
                    depthAtt.imageLayout = stampActive ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL
                                                       : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
                    depthAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD;
                    depthAtt.storeOp     = stampActive ? VK_ATTACHMENT_STORE_OP_STORE
                                                       : VK_ATTACHMENT_STORE_OP_NONE;

                    VkRenderingInfo ri{};
                    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                    ri.renderArea.offset = {0, 0};
                    ri.renderArea.extent = ext;
                    ri.layerCount = 1;
                    ri.colorAttachmentCount = 1;
                    ri.pColorAttachments = &colorAtt;
                    ri.pDepthAttachment = &depthAtt;
                    vkCmdBeginRendering(cb, &ri);

                    if (overlayMsaa) {
                        // Scene inject — FIRST draw, FULL extent (not the
                        // split-screen region): every sample of every pixel
                        // must carry the composited scene so the blends below
                        // composite against the true background and pixels no
                        // overlay touches resolve back bit-identical. Outside
                        // the region this writes the swapchain's own content
                        // straight back, so split-screen needs no special case.
                        VkViewport vpFull{0.f, 0.f, float(ext.width), float(ext.height), 0.f, 1.f};
                        vkCmdSetViewport(cb, 0, 1, &vpFull);
                        VkRect2D scFull{{0, 0}, ext};
                        vkCmdSetScissor(cb, 0, 1, &scFull);
                        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, overlayInjectPipeline_);
                        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                overlayInjectPipelineLayout_, 0, 1,
                                                &overlayInjectSet_, 0, nullptr);
                        vkCmdDraw(cb, 3, 1, 0, 0);
                    }

                    // Pipeline is selected per-draw based on material.wireframe.
                    // Set viewport/scissor once — they're dynamic state shared
                    // across the wireframe + basic pipelines. Split-screen: clip
                    // to the pane region (same as the depth prepass above) so the
                    // scene overlays — live point cloud, wireframes, lines — land
                    // in the deferred-render pane instead of spanning the whole
                    // window.
                    // region().swapExt == full extent when scissorTest is off.
                    VkViewport vpDyn{float(region().dstX), float(region().dstY),
                                     float(region().swapExt.width), float(region().swapExt.height), 0.f, 1.f};
                    vkCmdSetViewport(cb, 0, 1, &vpDyn);
                    VkRect2D scDyn{{region().dstX, region().dstY}, region().swapExt};
                    vkCmdSetScissor(cb, 0, 1, &scDyn);

                    Matrix4 vpUnjitMat;
                    std::memcpy(vpUnjitMat.elements.data(), view().currVPunjit_.data(), 64);

                    // Track currently-bound pipeline so we don't redundantly
                    // re-bind on every draw when the scene's overlay objects
                    // share a mode (most do).
                    VkPipeline curPipeline = VK_NULL_HANDLE;

                    // Blend-pipeline slot from the material, mirroring
                    // GLState::setBlending's gate: no blending only for
                    // (Normal && !transparent) or Blending::None. Additive
                    // gets its own factors; the remaining enums (Subtractive
                    // / Multiply / Custom) have no overlay variant and fall
                    // back to plain alpha when transparent, opaque otherwise.
                    // Returns 0 = opaque, 1 = alpha, 2 = additive.
                    auto overlayBlendMode = [](const Material& m) {
                        if (m.blending == Blending::Additive) return 2;
                        return (m.transparent && m.blending != Blending::None) ? 1 : 0;
                    };

                    auto drawOverlayMesh = [&](const MeshEntry& en) {
                        Color color(1.f, 1.f, 1.f);
                        float opacity = 1.0f;
                        bool wireframe = false;
                        bool depthTest = true;
                        bool vertexColors = false;
                        int blendMode = 0;
                        Side side = Side::Front;
                        if (auto* m = en.mesh->material().get()) {
                            if (auto* mc = dynamic_cast<MaterialWithColor*>(m)) {
                                color = mc->color;
                            }
                            if (auto* mw = dynamic_cast<MaterialWithWireframe*>(m)) {
                                wireframe = mw->wireframe;
                            }
                            opacity      = m->opacity;
                            blendMode    = overlayBlendMode(*m);
                            depthTest    = m->depthTest;
                            side         = m->side;
                            vertexColors = m->vertexColors;
                        }
                        // Per-vertex colours: fetch pos+color via the line-
                        // geometry cache — the BLAS vertex buffer bound below
                        // is position-only. Applies to wireframe too
                        // (HemisphereLightHelper paints its octahedron's
                        // "color" attribute and drew white without this).
                        // Skinned/displaced/morphed meshes keep the flat path
                        // (the cache holds undeformed attribute-array
                        // positions), as does any geometry without a vec3
                        // "color" attribute.
                        const vulkan::LineRec* crec = nullptr;
                        if (vertexColors &&
                            !en.isSkinned && !en.isDisplaced && !en.isMorphed) {
                            if (auto geom = en.mesh->geometry()) {
                                if (const auto* colAttr = geom->getAttribute("color");
                                    colAttr && colAttr->itemSize() == 3) {
                                    crec = ensureLineGeometryUploaded(geom.get());
                                    if (crec && (crec->vertex.handle == VK_NULL_HANDLE ||
                                                 crec->color.handle == VK_NULL_HANDLE))
                                        crec = nullptr;
                                }
                            }
                        }
                        // A wireframe blends as its material says, as on GL:
                        // a transparent one shows its opacity.
                        VkPipeline want;
                        if (wireframe && blendMode > 0)
                            want = overlayWireframeBlendPipelines[crec ? 1 : 0][blendMode - 1];
                        else if (wireframe)      want = crec ? overlayWireframeColoredPipeline
                                                            : overlayWireframePipeline;
                        else if (crec)           want = overlayMeshColoredPipelines[blendMode];
                        else if (blendMode == 2) want = overlayBasicAdditivePipeline;
                        else if (blendMode == 1) want = overlayBasicTransparentPipeline;
                        else                     want = overlayBasicPipeline;
                        if (want != curPipeline) {
                            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, want);
                            curPipeline = want;
                        }
                        // GL parity: material.depthTest == false means "draw
                        // through everything" (TransformControls gizmos and
                        // helpers rely on it). Dynamic state, so it must be set
                        // for every draw in this pass, not just when it changes.
                        vkCmdSetDepthTestEnable(cb, depthTest ? VK_TRUE : VK_FALSE);
                        if (!wireframe) {
                            // Fill pipelines carry cull mode as dynamic state so
                            // material.side is honoured — Side::Double (SVG/UI
                            // layers, often mirrored by negative scale) must not
                            // be back-face culled. Mirrors cacheCullFlags().
                            // A mirrored one turns the winding round.
                            Matrix4 world;
                            std::memcpy(world.elements.data(), en.worldMatrix.data(), 64);
                            const bool back = (side == Side::Front) != (world.determinant() < 0.f);
                            const VkCullModeFlags cull =
                                    side == Side::Double ? VK_CULL_MODE_NONE
                                    : back               ? VK_CULL_MODE_BACK_BIT
                                                         : VK_CULL_MODE_FRONT_BIT;
                            vkCmdSetCullMode(cb, cull);
                        }

                        const BlasRecord* rec = nullptr;
                        if (!crec) {
                            rec = resolveBlasForEntry(en);
                            if (!rec || rec->vertex.handle == VK_NULL_HANDLE) return;
                        }

                        Matrix4 model;
                        std::memcpy(model.elements.data(), en.worldMatrix.data(), 64);
                        Matrix4 mvp;
                        mvp.multiplyMatrices(vpUnjitMat, model);

                        struct OverlayPC {
                            float mvp[16];
                            float color[4];
                        } pc{};
                        std::memcpy(pc.mvp, mvp.elements.data(), 64);
                        pc.color[0] = color.r;
                        pc.color[1] = color.g;
                        pc.color[2] = color.b;
                        pc.color[3] = opacity;
                        vkCmdPushConstants(cb, overlayPipelineLayout,
                                           VK_SHADER_STAGE_VERTEX_BIT |
                                                   VK_SHADER_STAGE_FRAGMENT_BIT,
                                           0, sizeof(pc), &pc);

                        if (crec) {
                            // overlay_color pipeline: pos at binding 0, vec3
                            // colour at binding 1, always-uint32 index. The
                            // fragment result is pc.color × vertex colour with
                            // pc.color.w opacity — three.js modulation.
                            VkBuffer     cvbufs[2] = {crec->vertex.handle, crec->color.handle};
                            VkDeviceSize cvoffs[2] = {0, 0};
                            vkCmdBindVertexBuffers(cb, 0, 2, cvbufs, cvoffs);
                            if (crec->index.handle != VK_NULL_HANDLE) {
                                vkCmdBindIndexBuffer(cb, crec->index.handle, 0, VK_INDEX_TYPE_UINT32);
                                vkCmdDrawIndexed(cb, crec->indexCount, 1, 0, 0, 0);
                            } else {
                                vkCmdDraw(cb, crec->vertexCount, 1, 0, 0);
                            }
                            return;
                        }

                        VkBuffer     vbufs[1] = {rec->vertex.handle};
                        VkDeviceSize voffs[1] = {0};
                        vkCmdBindVertexBuffers(cb, 0, 1, vbufs, voffs);
                        // Counts off the record, as in the depth prepass
                        // (recordOverlayDepthDraws): they describe the buffers
                        // bound here, where the CPU attribute's count can run
                        // past them on a frame where the app grew the array
                        // before the BLAS refresh ran.
                        if (rec->index.handle != VK_NULL_HANDLE) {
                            // Packed static records store uint16 indices (bit 3).
                            vkCmdBindIndexBuffer(cb, rec->index.handle, 0,
                                                 (rec->packedMask & kPackedIndex16) ? VK_INDEX_TYPE_UINT16
                                                                        : VK_INDEX_TYPE_UINT32);
                            if (rec->indexCount > 0u) vkCmdDrawIndexed(cb, rec->indexCount, 1, 0, 0, 0);
                        } else if (rec->vertexCount > 0u) {
                            vkCmdDraw(cb, rec->vertexCount, 1, 0, 0);
                        }
                    };

                    // ── Line / LineSegments / Points draws ─────────────────
                    // For each entry: ensure geom upload, push MVP+color,
                    // switch topology pipeline. When material.vertexColors is
                    // true AND the geometry has a color attribute → bind the
                    // colored pipeline variant + a second vertex binding at
                    // location 1.
                    //
                    // Points entries (isPoints == true) always use the
                    // POINT_LIST pipeline; the push constant's color.w slot
                    // carries PointsMaterial::size instead of opacity, and
                    // params.x the scale that turns a world-space size into
                    // pixels (0 when the size is already pixels). See
                    // overlay_point.vert for the two meanings of `size`.
                    //
                    // Perspective-ness comes off the view-projection rather
                    // than a camera pointer, which this path does not hold:
                    // an ortho VP has w row exactly (0,0,0,1), so non-zero
                    // xyz there is the answer GL's isPerspectiveMatrix gives.
                    const bool vpPerspective = vpUnjitMat.elements[3] != 0.f ||
                                               vpUnjitMat.elements[7] != 0.f ||
                                               vpUnjitMat.elements[11] != 0.f;
                    const float pointAttenScale =
                            vpPerspective ? 0.5f * float(region().swapExt.height) : 0.f;

                    auto drawOverlayLine = [&](const LineEntry& le) {
                        std::shared_ptr<BufferGeometry> geomPtr;
                        std::shared_ptr<Material>       matPtr;
                        if (le.isPoints) {
                            if (!le.points) return;
                            geomPtr = le.points->geometry();
                            matPtr  = le.points->material();
                        } else {
                            if (!le.line) return;
                            geomPtr = le.line->geometry();
                            matPtr  = le.line->material();
                        }
                        if (!geomPtr) return;
                        const vulkan::LineRec* lrec = ensureLineGeometryUploaded(geomPtr.get());
                        if (!lrec || lrec->vertex.handle == VK_NULL_HANDLE) return;
                        // A morphing Points draws its own blend; index and color
                        // still come from the shared LineRec.
                        VkBuffer posBuf = lrec->vertex.handle;
                        if (le.isPoints) {
                            if (const VkBuffer mb = ensureMorphedPointsUploaded(*le.points, *geomPtr);
                                mb != VK_NULL_HANDLE) {
                                posBuf = mb;
                            }
                        }

                        Color color(1.f, 1.f, 1.f);
                        float pcW           = 1.0f;// opacity for lines, point-size for points
                        float pcAtten       = 0.f; // point attenuation scale, 0 = size is px
                        bool useVertexColors = false;
                        if (matPtr) {
                            if (auto* mc = dynamic_cast<MaterialWithColor*>(matPtr.get())) {
                                color = mc->color;
                            }
                            if (le.isPoints) {
                                if (auto* ms = dynamic_cast<MaterialWithSize*>(matPtr.get())) {
                                    // No floor: an attenuated size is in METRES,
                                    // and clamping it to 1 collapsed every
                                    // world-space cloud to 1px specks. The
                                    // shader clamps the resolved PIXEL size.
                                    pcW = ms->size;
                                    if (ms->sizeAttenuation) pcAtten = pointAttenScale;
                                } else {
                                    pcW = 3.0f;// sensible default for sizeless materials
                                }
                            } else {
                                pcW = matPtr->opacity;
                            }
                            useVertexColors = matPtr->vertexColors &&
                                              lrec->color.handle != VK_NULL_HANDLE;
                        }

                        VkPipeline want;
                        if (le.isPoints) {
                            // Geometry without a color attribute draws in the
                            // material color (params.y below); it used to be
                            // skipped outright, so a plain PointsMaterial cloud
                            // never appeared on Vulkan.
                            want = overlayPointListPipeline;
                        } else if (const int blendMode = matPtr ? overlayBlendMode(*matPtr) : 0;
                                   blendMode > 0) {
                            // transparent / Blending::Additive lines take the
                            // blend-enabled variants — the plain pipelines
                            // are blend-off, which rendered a dark additive
                            // streamline as an opaque near-black stroke.
                            want = overlayLineBlendPipelines[useVertexColors ? 1 : 0]
                                                            [le.isSegments ? 0 : 1]
                                                            [blendMode - 1];
                        } else if (useVertexColors) {
                            want = le.isSegments ? overlayLineListColoredPipeline
                                                 : overlayLineStripColoredPipeline;
                        } else {
                            want = le.isSegments ? overlayLineListPipeline
                                                 : overlayLineStripPipeline;
                        }
                        if (want != curPipeline) {
                            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, want);
                            curPipeline = want;
                        }
                        vkCmdSetDepthTestEnable(cb, (matPtr && !matPtr->depthTest) ? VK_FALSE
                                                                                   : VK_TRUE);

                        Matrix4 model;
                        std::memcpy(model.elements.data(), le.worldMatrix.data(), 64);
                        Matrix4 mvpL;
                        mvpL.multiplyMatrices(vpUnjitMat, model);

                        struct OverlayPC {
                            float mvp[16];
                            float color[4];
                            float params[4];// .x = point attenuation scale, .y = points: has vertex colors
                        } pcL{};
                        std::memcpy(pcL.mvp, mvpL.elements.data(), 64);
                        pcL.color[0]  = color.r;
                        pcL.color[1]  = color.g;
                        pcL.color[2]  = color.b;
                        pcL.color[3]  = pcW;
                        pcL.params[0] = pcAtten;
                        pcL.params[1] = lrec->color.handle != VK_NULL_HANDLE ? 1.f : 0.f;
                        vkCmdPushConstants(cb, overlayPipelineLayout,
                                           VK_SHADER_STAGE_VERTEX_BIT |
                                                   VK_SHADER_STAGE_FRAGMENT_BIT,
                                           0, sizeof(pcL), &pcL);

                        const bool twoBindings = le.isPoints || useVertexColors;
                        if (twoBindings) {
                            // Colorless Points bind their positions again as
                            // binding 1: a valid vec3 stream params.y says to ignore.
                            const VkBuffer colBuf = lrec->color.handle != VK_NULL_HANDLE ? lrec->color.handle
                                                                                         : posBuf;
                            VkBuffer     vbufsL[2] = {posBuf, colBuf};
                            VkDeviceSize voffsL[2] = {0, 0};
                            vkCmdBindVertexBuffers(cb, 0, 2, vbufsL, voffsL);
                        } else {
                            VkBuffer     vbufsL[1] = {posBuf};
                            VkDeviceSize voffsL[1] = {0};
                            vkCmdBindVertexBuffers(cb, 0, 1, vbufsL, voffsL);
                        }
                        // Honour BufferGeometry::drawRange — the example
                        // sets it to limit how many of an over-allocated
                        // dynamic vertex buffer are actually rendered.
                        const auto& drawRange = geomPtr->drawRange;
                        if (lrec->index.handle != VK_NULL_HANDLE) {
                            vkCmdBindIndexBuffer(cb, lrec->index.handle, 0, VK_INDEX_TYPE_UINT32);
                            const uint32_t start = static_cast<uint32_t>(std::max(0, drawRange.start));
                            const uint32_t cap   = (lrec->indexCount > start) ? (lrec->indexCount - start) : 0u;
                            const uint32_t cnt   = std::min(cap,
                                    static_cast<uint32_t>(std::max(0, drawRange.count)));
                            if (cnt > 0) vkCmdDrawIndexed(cb, cnt, 1, start, 0, 0);
                        } else {
                            const uint32_t start = static_cast<uint32_t>(std::max(0, drawRange.start));
                            const uint32_t cap   = (lrec->vertexCount > start) ? (lrec->vertexCount - start) : 0u;
                            const uint32_t cnt   = std::min(cap,
                                    static_cast<uint32_t>(std::max(0, drawRange.count)));
                            if (cnt > 0) vkCmdDraw(cb, cnt, 1, start, 0);
                        }
                    };

                    // ── Ordered dispatch (GL parity) ────────────────────────
                    // Nothing here writes depth, so draw order IS composite
                    // order. Mirror GLRenderer: opaque overlays first (in
                    // traversal order), then transparent ones back-to-front by
                    // view-space depth. The sort is STABLE, so exactly-coplanar
                    // transparent meshes — layered SVG fills — keep their scene
                    // traversal order, i.e. SVG paint order. (Previously lines
                    // always drew after meshes, putting grids/gizmos on top of
                    // transparent panes GL sorts behind them.)
                    struct OverlayItem {
                        bool  isLine;
                        size_t idx;
                        bool  transparent;
                        bool  preStamp;// kSplatUnoccludedOverlayLayer: draws before the splat stamp
                        int   renderOrder;
                        float viewZ;// camera-space z (negative in front; smaller = farther)
                    };
                    profOverlay.stop();
                    THREEPP_CPUPROF_NAMED(profOverlayItems, "frame.O2_overlayItems");
                    std::vector<OverlayItem> overlayItems;
                    overlayItems.reserve(lastVisibleLines_.size() + 16);
                    Matrix4 viewUnjitM;
                    std::memcpy(viewUnjitM.elements.data(), view().currViewUnjit_.data(), 64);
                    const auto& ve = viewUnjitM.elements;
                    auto viewZOf = [&](const std::array<float, 16>& world) {
                        return ve[2] * world[12] + ve[6] * world[13] +
                               ve[10] * world[14] + ve[14];
                    };
                    // Per SPAN first, as sceneHasOverlayMeshes: isOverlay is
                    // uniform across a span, so a forest's 15k entries are
                    // skipped a span at a time. The walk used to touch every
                    // entry — 0.3 ms a frame in a scene whose only overlay
                    // content was a dust field, which this loop then found
                    // nothing for.
                    overlaySpanEntries(/*particle=*/false);
                    for (const uint32_t i : overlayEntryScratch_) {
                        const auto& en = lastVisibleEntries_[i];
                        if (!en.mesh || !en.isOverlay) continue;
                        // Particle billboards are isOverlay but drawn by the
                        // dedicated billboard loop below — their un-expanded
                        // quads would render as zero-area triangles here.
                        if (en.isParticle) continue;
                        // Windscreens draw last, from the backdrop (below).
                        if (en.isWindscreen) continue;
                        const Material* m = en.mesh->material().get();
                        overlayItems.push_back({false, i, m && m->transparent,
                                                layerOptIn(*en.mesh, kSplatUnoccludedOverlayLayer),
                                                en.mesh->renderOrder,
                                                viewZOf(en.worldMatrix)});
                    }
                    for (size_t i = 0; i < lastVisibleLines_.size(); ++i) {
                        const auto& le = lastVisibleLines_[i];
                        const Object3D* obj = le.isPoints ? static_cast<const Object3D*>(le.points)
                                                          : static_cast<const Object3D*>(le.line);
                        const Material* m = le.isPoints
                                                    ? (le.points ? le.points->material().get() : nullptr)
                                                    : (le.line ? le.line->material().get() : nullptr);
                        overlayItems.push_back({true, i, m && m->transparent,
                                                obj && layerOptIn(*obj, kSplatUnoccludedOverlayLayer),
                                                obj ? obj->renderOrder : 0,
                                                viewZOf(le.worldMatrix)});
                    }
                    // renderOrder is the primary key inside each group, exactly
                    // as GLRenderer's painter sorts do — TransformControls pins
                    // its gizmo to renderOrder=INT_MAX so it composites over
                    // every other overlay.
                    std::stable_sort(overlayItems.begin(), overlayItems.end(),
                                     [](const OverlayItem& a, const OverlayItem& b) {
                                         if (a.transparent != b.transparent) return !a.transparent;
                                         if (a.renderOrder != b.renderOrder) return a.renderOrder < b.renderOrder;
                                         if (!a.transparent) return false;// opaque: keep traversal order
                                         return a.viewZ < b.viewZ;         // transparent: back-to-front
                                     });
                    // Exempt overlays first — a picture OF a splat surface must
                    // not be occluded BY the splat surface (see
                    // kSplatUnoccludedOverlayLayer) — then the stamp, whose
                    // depth write occludes everything after it that a cloud
                    // stands in front of. Drawn first even when no stamp runs
                    // this frame, so flagging an overlay never changes its
                    // composite position between cloudy and cloudless frames.
                    const auto drawItem = [&](const OverlayItem& it) {
                        if (it.isLine) drawOverlayLine(lastVisibleLines_[it.idx]);
                        else           drawOverlayMesh(lastVisibleEntries_[it.idx]);
                    };
                    for (const auto& it : overlayItems) {
                        if (it.preStamp) drawItem(it);
                    }
                    if (stampActive) {
                        recordSplatStampDraw(cb);
                        // The stamp bound its own pipeline; the cache must not
                        // skip the next draw's re-bind.
                        curPipeline = VK_NULL_HANDLE;
                    }
                    for (const auto& it : overlayItems) {
                        if (!it.preStamp) drawItem(it);
                    }
                    profOverlayItems.stop();
                    THREEPP_CPUPROF_NAMED(profParticleSys, "frame.O3_particleSystems");

                    // ── Particle billboards ────────────────────────────────
                    // ParticleSprites meshes (isParticle) are drawn here, after
                    // the wireframe/line/point overlays, in the same render-pass
                    // instance (reuses the viewport/scissor set above — split-
                    // screen aware). Each is a billboard quad expanded in
                    // particle.vert from per-vertex {size,angle,opacity}; depth-
                    // tested against unjitDepth (Normal) or unconditionally drawn
                    // (Additive). The vertex data lives in particleGeomCache_, the
                    // texture in particleTexCache_ (white default if untextured).
                    // (THIS FRAME-IN-FLIGHT's texture-descriptor pool is reset at
                    // the head of addPrimaryViewPasses — see the comment there.
                    // It used to be reset here, which covered the three
                    // consumers that existed in F3 but not F4's glow pass, which
                    // records earlier in the frame.)

                    if (particlePipelineNormal_ != VK_NULL_HANDLE) {
                        // Per span (isParticle is uniform across one), not per
                        // entry: see the overlay item scan above.
                        overlaySpanEntries(/*particle=*/true);
                        const bool anyParticle = !overlayEntryScratch_.empty();
                        const bool anySprite = !lastVisibleSprites_.empty();
                        if (anyParticle || anySprite) {
                            // (The shared per-frame descriptor pool is reset
                            // above, for every consumer of it in this pass.)
                            // Unjittered camera for both billboard kinds
                            // (particles + world sprites).
                            Matrix4 viewM, projM;
                            std::memcpy(viewM.elements.data(), view().currViewUnjit_.data(), 64);
                            std::memcpy(projM.elements.data(), view().currProjUnjit_.data(), 64);

                            // ── Overlay-fog snapshot (Phase 2b) ────────────────
                            // Fog the world-space billboards (chimney smoke) that
                            // the post-TAA overlay draws — they never saw the
                            // unified air-fog / murk medium. particle.frag reads
                            // this at set 1 and applies the closed-form fog. The
                            // inverse-view supplies the camera height + the world-Y
                            // row so the fragment can reconstruct each particle's
                            // world Y from its view-space position. fogInscatter is
                            // the LINEAR air-fog tint (no env term — the accepted
                            // particle-domain approximation); murkInscatter the
                            // linear murk tint. active==0 or a zero-length fog leg
                            // → the shader bypasses, byte-identical to pre-Phase-2b.
                            {
                                Matrix4 viewInv = viewM;
                                viewInv.invert();
                                const auto& iv = viewInv.elements;
                                GpuOverlayFogUbo of{};
                                const bool medium = mediumActiveThisFrame_ || murkDensity_ > 0.f;
                                of.fogActive     = medium ? 1.f : 0.f;
                                of.hfDensity     = mediumActiveThisFrame_ ? mediumDensityThisFrame_ : 0.f;
                                of.hfBaseY       = mediumBaseYThisFrame_;
                                of.hfFalloff     = mediumFalloffThisFrame_;
                                of.hfAir         = mediumActiveThisFrame_ ? mediumAirThisFrame_ : 0.f;
                                of.murkDensity   = murkDensity_;
                                of.waterSurfaceY = fogWaterSurfaceY_;
                                of.camWorldY     = static_cast<float>(iv[13]);
                                of.viewToWorldY[0] = static_cast<float>(iv[1]);
                                of.viewToWorldY[1] = static_cast<float>(iv[5]);
                                of.viewToWorldY[2] = static_cast<float>(iv[9]);
                                of.fogInscatter[0] = mediumTintThisFrame_[0];
                                of.fogInscatter[1] = mediumTintThisFrame_[1];
                                of.fogInscatter[2] = mediumTintThisFrame_[2];
                                of.murkInscatter[0] = murkColor_[0];
                                of.murkInscatter[1] = murkColor_[1];
                                of.murkInscatter[2] = murkColor_[2];
                                // Lit particles: hand the frag the display
                                // transform (exposure + tone-map mode) so the
                                // HDR-lit path lands in the same domain as the
                                // tonemapped background it blends over.
                                of.litActive   = particleLightCount_ > 0 ? 1.f : 0.f;
                                of.exposure    = currentExposure();
                                of.toneMapMode = static_cast<float>(toneMapping_);
                                uploadHostVisible(ctx->allocator(), overlayFogUbos_[currentFrame],
                                                  &of, sizeof(of));
                                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                        particlePipelineLayout_, 1, 1,
                                                        &overlayFogDescSets_[currentFrame], 0, nullptr);
                            }
                            VkPipeline curParticlePipe = VK_NULL_HANDLE;

                            for (const uint32_t i : overlayEntryScratch_) {
                                const auto& en = lastVisibleEntries_[i];
                                if (!en.isParticle || !en.mesh) continue;
                                auto geomSp = en.mesh->geometry();
                                const ParticleGeomRec* prec = ensureParticleGeom(geomSp);
                                if (!prec) continue;

                                auto matPtr = en.mesh->material();
                                auto* sm = dynamic_cast<ShaderMaterial*>(matPtr.get());
                                if (!sm) continue;
                                const bool additive = (sm->blending != Blending::Normal);
                                const Texture* tex = nullptr;
                                if (auto uit = sm->uniforms.find("tex");
                                    uit != sm->uniforms.end() && uit->second.hasValue()) {
                                    if (auto** t = std::get_if<Texture*>(&uit->second.value())) {
                                        tex = *t;
                                    }
                                }

                                VkPipeline want = additive ? particlePipelineAdditive_
                                                           : particlePipelineNormal_;
                                if (want != curParticlePipe) {
                                    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, want);
                                    curParticlePipe = want;
                                }

                                // Resolve the texture (or white default) into a
                                // per-draw descriptor set from this frame's pool.
                                const Image2D* texImg = ensureParticleTexture(tex);
                                if (!texImg) texImg = &particleWhiteTex_;
                                VkDescriptorSetAllocateInfo asi{};
                                asi.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                                asi.descriptorPool     = particleDescPools_[currentFrame];
                                asi.descriptorSetCount = 1;
                                asi.pSetLayouts        = &particleDescSetLayout_;
                                VkDescriptorSet set = VK_NULL_HANDLE;
                                if (vkAllocateDescriptorSets(ctx->device(), &asi, &set) != VK_SUCCESS) continue;
                                VkDescriptorImageInfo dii{};
                                dii.imageView   = texImg->view;
                                dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                dii.sampler     = texImg->sampler;
                                VkWriteDescriptorSet w{};
                                w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                                w.dstSet          = set;
                                w.dstBinding      = 0;
                                w.descriptorCount = 1;
                                w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                                w.pImageInfo      = &dii;
                                vulkan::updateDescriptorSets(ctx->device(), 1, &w, 0, nullptr);
                                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                        particlePipelineLayout_, 0, 1, &set, 0, nullptr);

                                Matrix4 modelM, mvM;
                                std::memcpy(modelM.elements.data(), en.worldMatrix.data(), 64);
                                mvM.multiplyMatrices(viewM, modelM);
                                struct ParticlePC {
                                    float modelView[16];
                                    float proj[16];
                                } pc{};
                                std::memcpy(pc.modelView, mvM.elements.data(), 64);
                                std::memcpy(pc.proj, projM.elements.data(), 64);
                                vkCmdPushConstants(cb, particlePipelineLayout_,
                                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                                   0, sizeof(pc), &pc);

                                const auto& anim = prec->animFor(currentFrame);
                                VkBuffer vbufs[4] = {anim.position.handle, anim.normal.handle,
                                                     prec->uv.handle, anim.color.handle};
                                VkDeviceSize voffs[4] = {0, 0, 0, 0};
                                vkCmdBindVertexBuffers(cb, 0, 4, vbufs, voffs);
                                vkCmdBindIndexBuffer(cb, prec->index.handle, 0, VK_INDEX_TYPE_UINT32);
                                // firstInstance carries this system's base into
                                // particle_light.comp's results (gl_InstanceIndex
                                // in particle.vert; instanceCount stays 1).
                                // Additive systems are emissive by design and
                                // draws the lighting pass didn't cover fall
                                // back — both via the kUnlitBase sentinel.
                                uint32_t litBase = kUnlitBase;
                                if (!additive && particleLightCount_ > 0) {
                                    if (auto bit = particleLitBase_.find(en.mesh);
                                        bit != particleLitBase_.end()) litBase = bit->second;
                                }
                                vkCmdDrawIndexed(cb, prec->indexCount, 1, 0, 0, litBase);
                            }

                            // ── World-space sprites ────────────────────────
                            // Camera-facing textured billboards positioned in 3D
                            // (TPS impact particles etc.). Shared static quad +
                            // per-sprite push constant (SpritePC). One descriptor
                            // set per unique texture this frame (deduped) since a
                            // burst shares one material/map across many sprites.
                            if (anySprite && spriteWorldPipeline_ != VK_NULL_HANDLE) {
                                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, spriteWorldPipeline_);
                                VkBuffer qv[1] = {spriteQuadVtx_.handle};
                                VkDeviceSize qo[1] = {0};
                                vkCmdBindVertexBuffers(cb, 0, 1, qv, qo);
                                vkCmdBindIndexBuffer(cb, spriteQuadIdx_.handle, 0, VK_INDEX_TYPE_UINT32);

                                std::unordered_map<const Texture*, VkDescriptorSet> setCache;
                                const Texture* curTex = nullptr;
                                bool curTexBound = false;
                                for (const auto& sd : lastVisibleSprites_) {
                                    // Resolve (and cache) the descriptor set for
                                    // this sprite's texture; white default on miss.
                                    if (!curTexBound || sd.tex != curTex) {
                                        VkDescriptorSet set = VK_NULL_HANDLE;
                                        auto cIt = setCache.find(sd.tex);
                                        if (cIt != setCache.end()) {
                                            set = cIt->second;
                                        } else {
                                            const Image2D* texImg = ensureParticleTexture(sd.tex);
                                            if (!texImg) texImg = &particleWhiteTex_;
                                            VkDescriptorSetAllocateInfo asi{};
                                            asi.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                                            asi.descriptorPool     = particleDescPools_[currentFrame];
                                            asi.descriptorSetCount = 1;
                                            asi.pSetLayouts        = &particleDescSetLayout_;
                                            if (vkAllocateDescriptorSets(ctx->device(), &asi, &set) != VK_SUCCESS) continue;
                                            VkDescriptorImageInfo dii{};
                                            dii.imageView   = texImg->view;
                                            dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                            dii.sampler     = texImg->sampler;
                                            VkWriteDescriptorSet w{};
                                            w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                                            w.dstSet          = set;
                                            w.dstBinding      = 0;
                                            w.descriptorCount = 1;
                                            w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                                            w.pImageInfo      = &dii;
                                            vulkan::updateDescriptorSets(ctx->device(), 1, &w, 0, nullptr);
                                            setCache.emplace(sd.tex, set);
                                        }
                                        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                                particlePipelineLayout_, 0, 1, &set, 0, nullptr);
                                        curTex = sd.tex;
                                        curTexBound = true;
                                    }

                                    // modelView = view · spriteWorld; the billboard
                                    // is rebuilt camera-facing in sprite3d.vert from
                                    // the view-space center + world scale.
                                    Matrix4 modelM, mvM;
                                    std::memcpy(modelM.elements.data(), sd.world.data(), 64);
                                    mvM.multiplyMatrices(viewM, modelM);
                                    Vector3 worldScale;
                                    worldScale.setFromMatrixScale(modelM);
                                    Vector3 mvPos;
                                    mvPos.setFromMatrixPosition(mvM);

                                    struct SpritePC {
                                        float projection[16];
                                        float mvPos[4];
                                        float scale[2];
                                        float center[2];
                                        float color[4];
                                        float rotation;
                                        float pad[3];
                                    } pc{};
                                    std::memcpy(pc.projection, projM.elements.data(), 64);
                                    pc.mvPos[0] = static_cast<float>(mvPos.x);
                                    pc.mvPos[1] = static_cast<float>(mvPos.y);
                                    pc.mvPos[2] = static_cast<float>(mvPos.z);
                                    pc.mvPos[3] = 1.f;
                                    pc.scale[0] = static_cast<float>(worldScale.x);
                                    pc.scale[1] = static_cast<float>(worldScale.y);
                                    pc.center[0] = sd.center.x;
                                    pc.center[1] = sd.center.y;
                                    pc.color[0] = sd.color[0];
                                    pc.color[1] = sd.color[1];
                                    pc.color[2] = sd.color[2];
                                    pc.color[3] = sd.color[3];
                                    pc.rotation = sd.rotation;
                                    vkCmdPushConstants(cb, particlePipelineLayout_,
                                                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                                       0, sizeof(pc), &pc);
                                    vkCmdDrawIndexed(cb, 6, 1, 0, 0, 0);
                                }
                            }
                        }
                    }
                    profParticleSys.stop();
                    THREEPP_CPUPROF_NAMED(profFieldBb, "frame.O4_fieldBillboards");

                    // ── ParticleField billboards ───────────────────────────
                    // LAST in the pass: the billboard HDR layer, drawn just
                    // before this pass (addFieldBillboardFrontPasses), is
                    // composited here on the built-in TAA path by two
                    // fullscreen draws, after TAA, so the sprites stay outside
                    // the temporal filter and on top of everything else this
                    // pass draws.
                    //
                    // On the DLSS/FSR path the layer was already blended into
                    // the scene by the post composite, BEFORE this pass. So
                    // there the sprites lie UNDER everything drawn here (lines,
                    // wireframes, overlay meshes, ParticleSprites
                    // billboards, world sprites), where they used to be drawn
                    // last, on top. Known, kept as built pending a decision.
                    if (billboardHdrLayerThisFrame_ && bbLayerInPost_) {
                        // Upscaler path: the post composite already blended the
                        // layer into the scene in linear HDR, before the tone map.
                    } else if (billboardHdrLayerThisFrame_ && billboardHdrLayerPass_) {
                        vulkan::BillboardHdrLayer::CompositePC lpc{};
                        lpc.exposure    = currentExposure() / preExposure();// the layer is pre-exposed
                        lpc.toneMapMode = static_cast<uint32_t>(toneMapping_);
                        const vulkan::OverlayGradeGpu grade = overlayGrade();
                        static_assert(sizeof(grade) == sizeof(lpc.grade));
                        std::memcpy(lpc.grade, &grade, sizeof(grade));
                        billboardHdrLayerPass_->recordComposite(cb, currentFrame, lpc);
                    }

                    // ── F4: the billboard glow ─────────────────────────────
                    // The sparks' own bloom pyramid, computed just before this
                    // pass began (recordFieldBillboardGlow) and folded in here
                    // as one fullscreen additive draw. IN THIS PASS on purpose:
                    // the composite point for field billboards does not move,
                    // so they stay outside TAA/DLSS/FSR (F3 note 1) and gain a
                    // glow anyway. Additive, so its position relative to the
                    // sprite composite above cannot change the sum.
                    if (billboardGlowReadyThisFrame_ && billboardGlow_ &&
                        fieldGlowCompositePipeline_ != VK_NULL_HANDLE) {
                        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                          fieldGlowCompositePipeline_);
                        const VkDescriptorSet gset = billboardGlow_->compositeSet(currentFrame);
                        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                fieldGlowCompositeLayout_, 0, 1, &gset, 0, nullptr);
                        FieldGlowPC gpc{};
                        // Divide by the level count for the same reason
                        // PostComposite does: the upsample walk-back sums every
                        // level into level 0, so without it a deeper chain (a
                        // bigger window) would read brighter for the same knob.
                        gpc.intensity =
                                1.f / static_cast<float>(std::max(billboardGlow_->levels(), 1u));
                        gpc.exposure    = currentExposure();
                        gpc.toneMapMode = static_cast<uint32_t>(toneMapping_);
                        gpc.invDisplay[0] = ext.width  ? 1.f / float(ext.width)  : 0.f;
                        gpc.invDisplay[1] = ext.height ? 1.f / float(ext.height) : 0.f;
                        gpc.grade = overlayGrade();
                        vkCmdPushConstants(cb, fieldGlowCompositeLayout_,
                                           VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(gpc), &gpc);
                        vkCmdDraw(cb, 3, 1, 0, 0);
                    }
                    profFieldBb.stop();

                    // ── Windscreens ────────────────────────────────────────
                    // Last, over everything above: the glass's tint, then each
                    // drop as a lens over the picture as it stood before this
                    // pass (the backdrop, copied by the windscreen.backdrop
                    // pass). Depth-tested like the rest, so the cabin in front
                    // of the glass hides it.
                    if (windscreensThisFrame_) {
                        vkCmdSetViewport(cb, 0, 1, &vpDyn);
                        vkCmdSetScissor(cb, 0, 1, &scDyn);
                        windscreenPass_->recordDraw(cb, currentFrame);
                    }

                    vkCmdEndRendering(cb);
                    // The swapchain is left in COLOR_ATTACHMENT_OPTIMAL; the
                    // graph carries it to its next use (the sensor stage) or
                    // back to GENERAL at the end of the graph.
                    gpuTimings_->end(cb, TP_OverlayDraw, currentFrame);
                }
            }
            // ── End hybrid raster overlay pass ─────────────────────────────────
}

// ── The primary's tail, as graph passes ─────────────────────────────────────
// After the post passes wrote the swapchain: the particle-field transmittance
// prepass, the billboard glow, the hybrid overlay, and the lens/sensor stage.
// Each recorder keeps the barriers between its own commands; the graph orders
// the passes and carries the swapchain through its layouts.
bool VulkanRenderer::Impl::fieldBillboardGlowActive() const {
            if (!billboardGlowReadyThisFrame_ || !billboardGlow_) return false;
            if (fieldBillboardGlowPipeline_ == VK_NULL_HANDLE) return false;
            const VkExtent2D gext = billboardGlow_->srcExtent();
            return gext.width != 0 && gext.height != 0;
}

const Image2D& VulkanRenderer::Impl::overlayDepthImage() {
            return overlaySamples() > 1 ? overlayMsDepth_ : view().rasterGbufs[currentFrame].unjitDepth;
}

void VulkanRenderer::Impl::addTailPasses(rg::RenderGraph& g, uint32_t imageIndex) {
            THREEPP_CPUPROF("frame.O0_tailPassesBuild");
            const uint32_t f = currentFrame;
            constexpr auto kColor   = VK_IMAGE_ASPECT_COLOR_BIT;
            constexpr auto kDepth   = VK_IMAGE_ASPECT_DEPTH_BIT;
            constexpr auto kGeneral = VK_IMAGE_LAYOUT_GENERAL;
            constexpr auto kColorAtt = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            const auto swap = g.importImage("swapchain", ctx->swapchainImages()[imageIndex], kColor, 1, kGeneral);

            // The transmittance prepass, the soft depth and the billboard HDR
            // layer. Already added ahead of the post composite on the upscaler
            // path; here, first in the tail, on the built-in TAA path.
            addFieldBillboardFrontPasses(g);

            // The billboard vertex stage reads the transmittance prepass's output.
            const rg::BufferHandle trans =
                    particleFieldPass_ ? g.importBuffer("particles.transmittance",
                                                        particleFieldPass_->transmittanceBuffer(f))
                                       : rg::BufferHandle{};
            const rg::Access vertexStorageRead{VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                                               VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                               VK_IMAGE_LAYOUT_UNDEFINED, false};
            const VkBuffer softDepth = bbFrontSoftDepth_;
            const rg::Access fragmentStorageRead{VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                                 VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                                 VK_IMAGE_LAYOUT_UNDEFINED, false};

            // ── F4: the billboard-only bloom pyramid ────────────────────────
            // AFTER the upscaler (so the composite point that keeps field
            // billboards clear of TAA/DLSS/FSR is untouched) and BEFORE the
            // overlay pass (because the fullscreen draw that consumes the
            // pyramid lives inside it, and a compute chain cannot be recorded
            // inside a render-pass instance).
            if (fieldBillboardGlowActive()) {
                auto pass = g.addPass("fieldGlow", [this](VkCommandBuffer c) { recordFieldBillboardGlow(c); });
                billboardGlow_->declare(g, pass, f,
                                        overlayDepthPrepassActive() ? overlayDepthImage().image : VK_NULL_HANDLE);
                pass.use(trans, vertexStorageRead);
                if (softDepth != VK_NULL_HANDLE)
                    pass.use(g.importBuffer("billboard.softDepth", softDepth), fragmentStorageRead);
                useParticleFields(g, pass, true);
            }

            // ── Windscreens: the finished picture, with mips, for the drops ──
            // Copied before the overlay pass draws into the swapchain; the
            // drops are drawn at the end of that pass and read it.
            windscreensThisFrame_ = false;
            if (hybridOverlayActive() && prepareWindscreens()) {
                const auto&      bd      = windscreenPass_->backdrop();
                const auto       backImg = g.importImage("windscreen.backdrop", bd.image, kColor, bd.mipLevels,
                                                         VK_IMAGE_LAYOUT_UNDEFINED);
                const VkImage    swapImg = ctx->swapchainImages()[imageIndex];
                const VkExtent2D sext    = ctx->swapchainExtent();
                g.addPass("windscreen.backdrop", [this, swapImg, sext](VkCommandBuffer c) {
                     windscreenPass_->recordBackdrop(c, swapImg, sext.width, sext.height);
                 })
                        .use(swap, rg::transferSrc())
                        .use(backImg, rg::Access{VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                                 VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                                                 VK_IMAGE_LAYOUT_UNDEFINED, true,
                                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
            }

            // ── Post-TAA wireframe / line / particle / sprite overlays ──────
            // The splat depth stamp records INSIDE this pass (recordSplatStampDraw),
            // between the overlays kSplatUnoccludedOverlayLayer exempts and
            // everything else.
            if (hybridOverlayActive()) {
                // Idempotent — the depth prepass already made these this frame;
                // this only matters if the prepass pipeline is missing.
                ensureOverlayMsaaImages(ctx->swapchainExtent());
                const bool stamp = splatStampPrepare();

                auto pass = g.addPass("overlay", [this, imageIndex, stamp](VkCommandBuffer c) {
                    recordHybridOverlay(c, imageIndex, stamp);
                });
                if (overlaySamples() > 1) {
                    // The swapchain is copied into the 1-sample scratch the inject
                    // draw samples, then becomes the resolve target; the MS colour
                    // is discarded (the inject covers every sample).
                    pass.use(swap, rg::Access{VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                                                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                                              VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, true, kColorAtt});
                    pass.use(g.importImage("overlay.scratch", overlayAaScratch_.image, kColor, 1,
                                           VK_IMAGE_LAYOUT_UNDEFINED),
                             rg::Access{VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                        VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, true,
                                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
                    pass.use(g.importImage("overlay.msColor", overlayMsColor_.image, kColor, 1,
                                           VK_IMAGE_LAYOUT_UNDEFINED),
                             rg::colorAttachment(kColorAtt));
                } else {
                    pass.use(swap, rg::colorAttachment(kColorAtt));
                }
                // The prepass's occluders: read-only, or writable for the stamp.
                pass.use(g.importImage("overlay.depth", overlayDepthImage().image, kDepth, 1,
                                       VK_IMAGE_LAYOUT_UNDEFINED),
                         stamp ? rg::depthAttachment(VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, true)
                               : rg::depthAttachment(VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, false));
                if (stamp) {
                    pass.use(g.importImage("splat.depthAov", view().rasterGbufs[f].splatDepth.image, kColor, 1,
                                           kGeneral),
                             rg::storageRead(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT));
                }
                // Overlay-tagged and wireframe meshes (the deformers' output
                // among them), the field billboards' transmittance, the legacy
                // particles' lighting and the glow pyramid.
                pass.use(g.importMemory(kSceneGeometry),
                         rg::Access{VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                                    VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT |
                                            VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                    VK_IMAGE_LAYOUT_UNDEFINED, false});
                pass.use(trans, vertexStorageRead);
                if (softDepth != VK_NULL_HANDLE)
                    pass.use(g.importBuffer("billboard.softDepth", softDepth), fragmentStorageRead);
                useParticleFields(g, pass, true);
                pass.use(g.importBuffer("particle.light", particleLightBufs_[f].handle),
                         rg::Access{VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT, VK_IMAGE_LAYOUT_UNDEFINED, false});
                if (billboardGlowReadyThisFrame_ && billboardGlow_ &&
                    fieldGlowCompositePipeline_ != VK_NULL_HANDLE) {
                    billboardGlow_->declareComposite(g, pass, f);
                }
                // The billboard HDR layer, when this pass composites it (the
                // built-in TAA path; the upscaler path blends it in the post
                // composite instead).
                if (billboardHdrLayerThisFrame_ && !bbLayerInPost_)
                    billboardHdrLayerPass_->declareRead(g, pass, f, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
                // The windscreens' drops: the backdrop, and the G-buffer depth
                // that tells the view out from the cabin.
                if (windscreensThisFrame_) {
                    const auto& bd = windscreenPass_->backdrop();
                    pass.use(g.importImage("windscreen.backdrop", bd.image, kColor, bd.mipLevels,
                                           VK_IMAGE_LAYOUT_UNDEFINED),
                             rg::sampled(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT));
                    pass.use(g.importImage("gbuf.depth", view().rasterGbufs[f].depth.image, kDepth, 1,
                                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                             rg::sampled(VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT));
                }
            }

            // ── Camera image formation: lens distortion + sensor noise ─────────
            // Deliberately LAST of the primary's picture, after the overlay
            // pass above. Built in the record tail, after the secondary views
            // (addSensorPasses): a fisheye resamples the rig's side views,
            // which those passes render.
            sensorStagePending_ = sensorPass_ && sensorStageActive();
}

void VulkanRenderer::Impl::addSensorPasses(rg::RenderGraph& g, uint32_t imageIndex) {
            if (!sensorStagePending_) return;
            sensorStagePending_ = false;
            const uint32_t f      = currentFrame;
            constexpr auto kColor = VK_IMAGE_ASPECT_COLOR_BIT;
            const auto swap = g.importImage("swapchain", ctx->swapchainImages()[imageIndex], kColor, 1,
                                            VK_IMAGE_LAYOUT_GENERAL);

            // The overlay pass composites particle
            // billboards (chimney smoke and friends), lines and wireframe
            // straight onto the swapchain, so a warp applied any earlier bent
            // the scene but not them — overlays visibly slid off the geometry
            // they belong to, worsening toward the frame edge. A real lens
            // bends everything in front of it, and a real sensor noises
            // everything the lens projects, so both belong here. Doing it here
            // also leaves the overlay's depth test in the undistorted space its
            // depth buffer is actually in. ImGui draws after (endFrame) and
            // stays clean, which is right — a HUD is not in front of the lens.
            //
            // No-op (and no allocation) unless a lens or noise is configured.
            {
                const VkExtent2D ext = viewOutExtent();
                // Advances the noise frame counter: built once per frame, here.
                const vulkan::SensorPass::Params params = buildSensorParams();
                if (sensorPass_->prepare(f, ctx->swapchainImageViews()[imageIndex], ext.width, ext.height,
                                         params)) {
                    const VkImage swapImg = ctx->swapchainImages()[imageIndex];
                    const auto snap = g.importImage("sensor.snapshot", sensorPass_->snapshotImage(f), kColor, 1,
                                                    VK_IMAGE_LAYOUT_UNDEFINED);
                    g.addPass("sensor.snapshot", [this, swapImg, ext](VkCommandBuffer c) {
                         gpuTimings_->begin(c, TP_SensorImage, currentFrame);
                         sensorPass_->recordSnapshot(c, currentFrame, swapImg, ext.width, ext.height);
                     })
                            .use(swap, rg::transferSrc())
                            .use(snap, rg::transferDst());
                    auto pass = g.addPass("sensor", [this, ext, params](VkCommandBuffer c) {
                         sensorPass_->recordApply(c, currentFrame, ext.width, ext.height, params);
                         gpuTimings_->end(c, TP_SensorImage, currentFrame);
                     });
                    pass.use(snap, rg::sampled()).use(swap, rg::storageWrite());
                    // The rolling shutter reads the primary's motion G-buffer,
                    // written by the raster pass and resting in
                    // SHADER_READ_ONLY_OPTIMAL between stages. Declared, so the
                    // graph orders this read after that write (and hands the
                    // image back in the layout the next frame expects).
                    if (params.rsActive && params.motionImage != VK_NULL_HANDLE) {
                        pass.use(g.importImage("gbuf.motion", params.motionImage, kColor, 1,
                                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                                 rg::sampled());
                    }
                    // The rig's side views, written by their own TAA resolves
                    // earlier in this graph; they live in GENERAL for good.
                    if (params.rigActive) {
                        for (int face = 0; face < vulkan::lensrig::kFaceCount; ++face) {
                            if ((params.rig.faceMask & (1u << face)) == 0u || !params.faceImages[face]) continue;
                            pass.use(g.importImage("view.color", params.faceImages[face], kColor, 1,
                                                   VK_IMAGE_LAYOUT_GENERAL),
                                     rg::sampled(VK_IMAGE_LAYOUT_GENERAL));
                        }
                    }
                }
            }
}

void VulkanRenderer::Impl::addPrimaryViewPasses(rg::RenderGraph& g, uint32_t imageIndex) {

            sensorStagePending_ = false;// set by addTailPasses, on the full-frame path only

            // The primary view, stage by stage: each stage adds its passes to
            // the frame graph, which records the barriers between them from
            // what each pass declares (the secondary views and the record tail
            // follow in the same graph, beginDeferredFrame). Each stage carries
            // its own full commentary; this function is the table of contents.
            updatePaneRegion();
            // The billboard passes ahead of the consumers (addFieldBillboard-
            // FrontPasses) are added once per frame, by whichever comes first:
            // the upscaler path's post composite or the tail.
            bbFrontAdded_                = false;
            bbLayerInPost_               = false;
            billboardHdrLayerThisFrame_  = false;
            bbFrontSoftDepth_            = VK_NULL_HANDLE;

            // ── The shared billboard texture pool, reset ONCE for the frame ──
            // F3 note 4 is the cautionary tale and this is its second act. That
            // pool is allocated from by FOUR consumers now — the
            // ParticleSprites billboards, world sprites, ParticleField billboards
            // in the overlay, and (F4) the same fields again in the glow pass —
            // and the failure mode of running it dry is a silent `continue` on
            // vkAllocateDescriptorSets that looks exactly like the feature not
            // being implemented. F3 moved the reset to the head of the overlay
            // pass, which covered the three consumers that existed then; the
            // glow pass records BEFORE that point and quietly stopped drawing
            // after 32 frames, which is why its first captures showed a maxD of
            // 7/255 — inside the backend's own noise.
            //
            // Reset here instead: the head of the frame's recording, before any
            // consumer and after this slot's fence, which is the only place
            // that is provably correct for all of them (including the secondary
            // views, which record after the primary and would have been left
            // unreset on the debug-blit and events-only early-outs). One host
            // call per frame; every consumer sees the state it saw before.
            if (particleDescPools_[currentFrame] != VK_NULL_HANDLE)
                vkResetDescriptorPool(ctx->device(), particleDescPools_[currentFrame], 0);
            sweepParticleTextures();

            // The frame's render graph: the head (GPU instance expansion, the
            // ParticleField emitter, counts and density scatter — once for all
            // views), the deformers (dynamic meshes, skinned, tet, displaced
            // water, grass) and the per-frame TLAS refit, then the raster
            // G-buffer (+ occlusion culling, MSAA resolve, overlay depth
            // prepass).
            addHeadPasses(g);
            addDeformAndTlasPasses(g);
            addGbufferPasses(g);
            // The water's mirror view's G-buffer (no ray query), ahead of the
            // shade that marches it.
            addWaterMirrorPasses(g);

            // Hybrid debug view: the chosen G-buffer channel is resolved
            // straight to the swapchain and the primary's frame is finished.
            if (rasterGbufIndirectPipeline != VK_NULL_HANDLE && hybridDebugView_ != HybridDebugView::Off) {
                importSwapchain(g, imageIndex);
                addHybridDebugResolvePass(g, imageIndex, currentFrame);
                return;
            }
            // Events-only mode (~500 Hz event camera): clear the swapchain,
            // skip shade/post entirely.
            if (eventsOnlyMode_ && eventCamEnabled_ && rasterGbufIndirectPipeline != VK_NULL_HANDLE) {
                importSwapchain(g, imageIndex);
                addEventsOnlyClearPass(g, imageIndex);
                return;
            }

            // The acquired swapchain image (UNDEFINED in, GENERAL out) and the
            // optional split-screen clear.
            addSwapchainPasses(g, imageIndex);

            // Extents + exposure are shared by both render modes and by the
            // bloom/TAA tail below, so hoist them out of the mode branch.
            const VkExtent2D ext   = viewOutExtent();
            // Deferred render extent — equals `ext` unless
            // renderScale_ < 1, in which case TAA upsamples to the swapchain.
            const VkExtent2D ptExt = renderExtent();
            const float exposure   = currentExposure();
            uint32_t exposureBits;
            std::memcpy(&exposureBits, &exposure, sizeof(exposureBits));
            // Pre-exposure (physical camera mode; 1.0 otherwise — every
            // consumer's multiply/divide is then an exact no-op). Stash this
            // frame-in-flight's value so the exposure meter can un-bake it
            // (see VulkanRenderer.cpp's readback of preExpHist_[currentFrame]).
            const float preExp     = preExposure();
            preExpHist_[currentFrame] = preExp;
            std::memcpy(&preExpBits_, &preExp, sizeof(preExpBits_));

            // Gather this frame's particle centers + base indices BEFORE the
            // scene dispatch — the hook tail runs particle_light.comp over them
            // (lit billboards; the overlay loop below consumes the bases).
            prepareParticleLighting();

            // ── Shade → splats → post → tail ────────────────────────────────
            // The deferred shade and its inputs (probes, clusters, clouds,
            // froxels, RTAO), the denoise, auto-exposure and particle light;
            // the Gaussian splats composited into sceneHdr while it is still
            // linear HDR, so everything after acts on them too; then DoF,
            // bloom, tonemap and the temporal resolve — exactly one of DLSS /
            // FSR / built-in TAA runs (see addUpscaleAndPostPasses); then the
            // field billboards' transmittance and glow, the hybrid overlay and
            // the lens/sensor stage (addTailPasses).
            addSceneDispatchPasses(g);
            addSplatPasses(g);
            addUpscaleAndPostPasses(g, imageIndex, ext, ptExt, exposureBits, preExp);
            addTailPasses(g, imageIndex);

            // The graph leaves the swapchain image in GENERAL — endFrame
            // handles the ImGui overlay pass + GENERAL → PRESENT_SRC transition,
            // closes the command buffer, and submits.
        }

void VulkanRenderer::Impl::addPrimaryCapturePass(vulkan::rg::RenderGraph& g, uint32_t imageIndex) {
            const VkExtent2D want = primaryCaptureWanted_;
            primaryCaptureWanted_ = {};
            const VkExtent2D ext = ctx->swapchainExtent();
            if (ext.width == 0 || ext.height == 0 || !ctx->swapchainSupportsTransferSrc()) return;
            auto& gbufs = primaryView().rasterGbufs;
            if (gbufs.empty()) return;
            const Image2D& gbufIds = gbufs[currentFrame % gbufs.size()].ids;

            // A free slot, or else the oldest whose frame is done and that was never taken.
            PrimaryCapture* s = nullptr;
            for (auto& c : primaryCaptures_) {
                if (!c.pending) {
                    s = &c;
                    break;
                }
                if (c.serial + vulkan::impl::kFramesInFlight < frameSerial_ && (!s || c.serial < s->serial)) s = &c;
            }
            if (!s) return;

            if (s->width != want.width || s->height != want.height) {
                VkDevice d = ctx->device();
                destroyImage2D(ctx->allocator(), d, s->colour);
                destroyImage2D(ctx->allocator(), d, s->ids);
                destroyBuffer(ctx->allocator(), s->staging);
                const auto image = [&](VkFormat format, const char* label) {
                    Image2D out{};
                    out.width = want.width;
                    out.height = want.height;
                    out.format = format;
                    VkImageCreateInfo ici{};
                    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                    ici.imageType     = VK_IMAGE_TYPE_2D;
                    ici.format        = format;
                    ici.extent        = {want.width, want.height, 1};
                    ici.mipLevels     = 1;
                    ici.arrayLayers   = 1;
                    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
                    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
                    ici.usage         = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
                    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    VmaAllocationCreateInfo aci{};
                    aci.usage = VMA_MEMORY_USAGE_AUTO;
                    check(vmaCreateImage(ctx->allocator(), &ici, &aci, &out.image, &out.alloc, nullptr), label);
                    ctx->setObjectName(out.image, label);
                    return out;
                };
                s->colour = image(VK_FORMAT_B8G8R8A8_UNORM, "primaryCaptureColour");
                s->ids = image(VK_FORMAT_R32G32B32A32_UINT, "primaryCaptureIds");
                const VkDeviceSize pixels = static_cast<VkDeviceSize>(want.width) * want.height;
                s->staging = createBuffer(ctx->allocator(), d, ((pixels * 4 + 15) & ~VkDeviceSize(15)) + pixels * 16,
                                          VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                          VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
                s->width = want.width;
                s->height = want.height;
            }
            s->withIds = primaryCaptureIds_ && gbufIds.image != VK_NULL_HANDLE;
            s->serial = frameSerial_;
            s->pending = true;

            const VkImage img = ctx->swapchainImages()[imageIndex];
            const VkImage colour = s->colour.image, ids = s->ids.image, idSrc = gbufIds.image;
            const VkExtent2D idExt{gbufIds.width, gbufIds.height};
            const VkBuffer out = s->staging.handle;
            const bool withIds = s->withIds;
            const auto swap = g.importImage("swapchain", img, VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_GENERAL);
            const auto small = g.importImage("primaryCaptureColour", colour, VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_UNDEFINED);
            const auto smallIds = g.importImage("primaryCaptureIds", ids, VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_UNDEFINED);
            const auto blit = [](VkCommandBuffer c, VkImage from, VkExtent2D a, VkImage to, VkExtent2D b, VkFilter filter) {
                VkImageBlit r{};
                r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                r.dstSubresource = r.srcSubresource;
                r.srcOffsets[1]  = {static_cast<int32_t>(a.width), static_cast<int32_t>(a.height), 1};
                r.dstOffsets[1]  = {static_cast<int32_t>(b.width), static_cast<int32_t>(b.height), 1};
                vkCmdBlitImage(c, from, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r, filter);
            };
            auto shrink = g.addPass("primaryCaptureBlit", [blit, img, colour, ids, idSrc, idExt, ext, want, withIds](VkCommandBuffer c) {
                blit(c, img, ext, colour, want, VK_FILTER_LINEAR);
                if (withIds) blit(c, idSrc, idExt, ids, want, VK_FILTER_NEAREST);
            });
            shrink.use(swap, rg::transferSrc()).use(small, rg::transferDst()).use(smallIds, rg::transferDst());
            if (withIds) shrink.use(g.importImage("gbufIds", idSrc, VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL), rg::transferSrc());
            g.addPass("primaryCaptureCopy", [colour, ids, out, want, withIds](VkCommandBuffer c) {
                 VkBufferImageCopy region{};
                 region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                 region.imageExtent      = {want.width, want.height, 1};
                 vkCmdCopyImageToBuffer(c, colour, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out, 1, &region);
                 if (withIds) {
                     region.bufferOffset = ((static_cast<VkDeviceSize>(want.width) * want.height * 4) + 15) & ~VkDeviceSize(15);
                     vkCmdCopyImageToBuffer(c, ids, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out, 1, &region);
                 }
             })
                    .use(small, rg::transferSrc())
                    .use(smallIds, rg::transferSrc())
                    .use(g.importBuffer("primaryCaptureStaging", out),
                         rg::Access{VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, true});
        }

void VulkanRenderer::Impl::addSceneCapturePass(rg::RenderGraph& g, uint32_t imageIndex) {
            const VkExtent2D ext = ctx->swapchainExtent();
            if (ext.width == 0 || ext.height == 0) return;
            // Copying out of the swapchain requires it to have been created
            // with TRANSFER_SRC usage. setSceneCaptureEnabled throws when the
            // context already exists; this covers a pre-first-render enable.
            if (!ctx->swapchainSupportsTransferSrc()) {
                THREEPP_LOG_ONCE(vulkan::kLogRenderer, Warn) << "scene capture is skipped: the surface does not "
                                                                "support TRANSFER_SRC swapchain usage";
                return;
            }
            if (sceneCaptureBufW_ != ext.width || sceneCaptureBufH_ != ext.height ||
                sceneCaptureBuf_.handle == VK_NULL_HANDLE) {
                destroyBuffer(ctx->allocator(), sceneCaptureBuf_);
                const VkDeviceSize bytes =
                        static_cast<VkDeviceSize>(ext.width) * ext.height * 4;
                sceneCaptureBuf_ = createBuffer(
                        ctx->allocator(), ctx->device(), bytes,
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                                VMA_ALLOCATION_CREATE_MAPPED_BIT);
                sceneCaptureBufW_ = ext.width;
                sceneCaptureBufH_ = ext.height;
            }

            const VkImage img = ctx->swapchainImages()[imageIndex];
            // The graph carries the swapchain GENERAL -> TRANSFER_SRC for the
            // copy and back to GENERAL at the graph's end (or on to the next
            // pass's layout); the host reads the buffer after the frame fence.
            g.addPass("sceneCapture", [this, img, ext](VkCommandBuffer c) {
                 VkBufferImageCopy region{};
                 region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                 region.imageSubresource.layerCount = 1;
                 region.imageExtent                 = {ext.width, ext.height, 1};
                 vkCmdCopyImageToBuffer(c, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        sceneCaptureBuf_.handle, 1, &region);
             })
                    .use(g.importImage("swapchain", img, VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_GENERAL),
                         rg::transferSrc())
                    .use(g.importBuffer("sceneCapture", sceneCaptureBuf_.handle),
                         rg::Access{VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                    VK_IMAGE_LAYOUT_UNDEFINED, true});
        }

void VulkanRenderer::Impl::createEventShadePipeline() {
            if (eventShadePipeline_ != VK_NULL_HANDLE) return;

            // 8 bindings: gbufNormal, gbufIds, gbufAlbedo (combined image samplers),
            // matDesc (storage buffer: the material table), lightsUbo
            // (uniform), lumaBuf (storage), finalImg (storage image — the
            // acquired swapchain image, read by the Final source; bound every
            // frame, unused under Shaded), geomDescs (storage buffer: an
            // entry's material index).
            std::array<VkDescriptorSetLayoutBinding, 8> b{};
            b[0].binding         = 0;
            b[0].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            b[0].descriptorCount = 1;
            b[0].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
            b[1].binding         = 1;
            b[1].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            b[1].descriptorCount = 1;
            b[1].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
            b[7]                 = b[0];
            b[7].binding         = 7;
            b[2].binding         = 2;
            b[2].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[2].descriptorCount = 1;
            b[2].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
            b[3].binding         = 3;
            b[3].descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            b[3].descriptorCount = 1;
            b[3].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
            b[4].binding         = 4;
            b[4].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[4].descriptorCount = 1;
            b[4].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
            b[5].binding         = 5;
            b[5].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            b[5].descriptorCount = 1;
            b[5].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
            b[6].binding         = 6;
            b[6].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[6].descriptorCount = 1;
            b[6].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;

            VkDescriptorSetLayoutCreateInfo dlci{};
            dlci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dlci.bindingCount = static_cast<uint32_t>(b.size());
            dlci.pBindings    = b.data();
            check(vkCreateDescriptorSetLayout(ctx->device(), &dlci, nullptr, &eventShadeDsLayout_),
                  "vkCreateDescriptorSetLayout(event_shade)");

            struct ShadePC {
                uint32_t width;
                uint32_t height;
                uint32_t srcWidth;
                uint32_t srcHeight;
                uint32_t source;
                float    exposure;
            };
            VkPushConstantRange pcr{};
            pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            pcr.offset     = 0;
            pcr.size       = sizeof(ShadePC);

            VkPipelineLayoutCreateInfo plci{};
            plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plci.setLayoutCount         = 1;
            plci.pSetLayouts            = &eventShadeDsLayout_;
            plci.pushConstantRangeCount = 1;
            plci.pPushConstantRanges    = &pcr;
            check(vkCreatePipelineLayout(ctx->device(), &plci, nullptr, &eventShadePipelineLayout_),
                  "vkCreatePipelineLayout(event_shade)");

            eventShadePipeline_ = vulkan::createComputePipeline(ctx->device(), ctx->pipelineCache(),
                                                                eventShadePipelineLayout_, kEventShadeCompSpv,
                                                                sizeof(kEventShadeCompSpv), "event_shade");

            // One descriptor set per frame-in-flight, each rewritten every
            // frame (gbuf views + material/light buffers are per-frame). A
            // single shared set updated per-frame would be modified while the
            // OTHER in-flight frame still had it bound in a pending cmd buffer
            // (VUID-vkUpdateDescriptorSets-None-03047) — the GPU then reads the
            // racing update's wrong-frame gbuf, which was the event-camera
            // "binary flicker". Pool sizes scale with the set count.
            std::array<VkDescriptorPoolSize, 4> ps{};
            ps[0].type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            ps[0].descriptorCount = 3 * kFramesInFlight;
            ps[1].type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ps[1].descriptorCount = 3 * kFramesInFlight;
            ps[2].type            = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            ps[2].descriptorCount = 1 * kFramesInFlight;
            ps[3].type            = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            ps[3].descriptorCount = 1 * kFramesInFlight;
            VkDescriptorPoolCreateInfo dpci{};
            dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            dpci.maxSets       = kFramesInFlight;
            dpci.poolSizeCount = static_cast<uint32_t>(ps.size());
            dpci.pPoolSizes    = ps.data();
            check(vkCreateDescriptorPool(ctx->device(), &dpci, nullptr, &eventShadeDescPool_),
                  "vkCreateDescriptorPool(event_shade)");
            std::array<VkDescriptorSetLayout, kFramesInFlight> layouts{};
            layouts.fill(eventShadeDsLayout_);
            VkDescriptorSetAllocateInfo dsai{};
            dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool     = eventShadeDescPool_;
            dsai.descriptorSetCount = kFramesInFlight;
            dsai.pSetLayouts        = layouts.data();
            check(vkAllocateDescriptorSets(ctx->device(), &dsai, eventShadeDescSets_.data()),
                  "vkAllocateDescriptorSets(event_shade)");
        }

void VulkanRenderer::Impl::allocateEventLumaBuffer(uint32_t w, uint32_t h) {
            if (eventLumaW_ == w && eventLumaH_ == h && eventLumaBuf_.handle != VK_NULL_HANDLE) return;
            destroyBuffer(ctx->allocator(), eventLumaBuf_);
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(w) * h * 4;
            eventLumaBuf_ = createBuffer(
                    ctx->allocator(), ctx->device(), bytes,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
                    0);
            eventLumaW_ = w;
            eventLumaH_ = h;
        }

void VulkanRenderer::Impl::addEventCameraPasses(rg::RenderGraph& g, uint32_t frame, uint32_t imageIndex) {
            if (!eventCamEnabled_ || !eventCam_ || eventShadePipeline_ == VK_NULL_HANDLE ||
                eventLumaBuf_.handle == VK_NULL_HANDLE) return;

            const EventCameraSource source = effectiveEventCamSource();
            const VkImageView swapView = ctx->swapchainImageViews()[imageIndex];

            // Per-frame descriptor writes, at build time so the pass's
            // declaration (below) reads what the dispatch will bind. Cheap; no
            // descriptor indexing shenanigans needed.
            VkDescriptorImageInfo normalInfo{};
            normalInfo.sampler     = gbufSampler_;
            normalInfo.imageView   = view().rasterGbufs[frame].normal.view;
            normalInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            VkDescriptorImageInfo idsInfo{};
            idsInfo.sampler     = gbufSampler_;
            idsInfo.imageView   = view().rasterGbufs[frame].ids.view;
            idsInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            VkDescriptorImageInfo albedoInfo = normalInfo;
            albedoInfo.imageView = view().rasterGbufs[frame].albedo.view;

            VkDescriptorBufferInfo matInfo{};
            matInfo.buffer = materialDescsBuffers[frame].handle;
            matInfo.offset = 0;
            matInfo.range  = materialDescsBuffers[frame].size
                                     ? materialDescsBuffers[frame].size
                                     : VK_WHOLE_SIZE;

            VkDescriptorBufferInfo geomInfo{};
            geomInfo.buffer = geometryDescsBuffers[frame].handle;
            geomInfo.offset = 0;
            geomInfo.range  = geometryDescsBuffers[frame].size
                                      ? geometryDescsBuffers[frame].size
                                      : VK_WHOLE_SIZE;

            VkDescriptorBufferInfo lightsInfo{};
            lightsInfo.buffer = lightsUbos[frame].handle;
            lightsInfo.offset = 0;
            lightsInfo.range  = lightsUbos[frame].size ? lightsUbos[frame].size : VK_WHOLE_SIZE;

            VkDescriptorBufferInfo lumaInfo{};
            lumaInfo.buffer = eventLumaBuf_.handle;
            lumaInfo.offset = 0;
            lumaInfo.range  = VK_WHOLE_SIZE;

            // The Final source's input: the acquired swapchain image, which
            // holds the presented frame by the time the record tail runs
            // (TAA/upscale/post-composite have written it) and sits in
            // GENERAL. Bound every frame regardless of source — the shader
            // statically references it, so the descriptor must be valid.
            VkDescriptorImageInfo finalInfo{};
            finalInfo.imageView   = swapView;
            finalInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            // The inFlight[frame] fence was waited on at the top of
            // beginDeferredFrame, so this frame's prior use of its own
            // descriptor set has retired — updating it here can't race the
            // other in-flight frame's set.
            VkDescriptorSet ds = eventShadeDescSets_[frame];
            std::array<VkWriteDescriptorSet, 8> w{};
            for (auto& it : w) it.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[0].dstSet = ds;
            w[0].dstBinding = 0;
            w[0].descriptorCount = 1;
            w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w[0].pImageInfo = &normalInfo;
            w[1].dstSet = ds;
            w[1].dstBinding = 1;
            w[1].descriptorCount = 1;
            w[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w[1].pImageInfo = &idsInfo;
            w[7] = w[0];
            w[7].dstBinding = 7;
            w[7].pImageInfo = &albedoInfo;
            w[2].dstSet = ds;
            w[2].dstBinding = 2;
            w[2].descriptorCount = 1;
            w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[2].pBufferInfo = &matInfo;
            w[3].dstSet = ds;
            w[3].dstBinding = 3;
            w[3].descriptorCount = 1;
            w[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            w[3].pBufferInfo = &lightsInfo;
            w[4].dstSet = ds;
            w[4].dstBinding = 4;
            w[4].descriptorCount = 1;
            w[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[4].pBufferInfo = &lumaInfo;
            w[5].dstSet = ds;
            w[5].dstBinding = 5;
            w[5].descriptorCount = 1;
            w[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w[5].pImageInfo = &finalInfo;
            w[6].dstSet = ds;
            w[6].dstBinding = 6;
            w[6].descriptorCount = 1;
            w[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[6].pBufferInfo = &geomInfo;

            vulkan::updateDescriptorSets(ctx->device(),
                                    static_cast<uint32_t>(w.size()), w.data(),
                                    0, nullptr);

            // The Final source's read of the swapchain after the resolve/post
            // chain wrote it, and the detector's read of the luma buffer, are
            // ordered by the graph from these declarations.
            auto shade = g.addPass("eventShade", [this, ds, source](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, eventShadePipeline_);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        eventShadePipelineLayout_, 0, 1, &ds, 0, nullptr);

                struct ShadePC {
                    uint32_t width;       // sensor (output) dims
                    uint32_t height;
                    uint32_t srcWidth;    // source dims: the gbuf (render extent,
                    uint32_t srcHeight;   // ≤ swapchain) for Shaded, the swapchain
                                          // (display extent) for Final
                    uint32_t source;      // 0 = Shaded proxy, 1 = Final frame
                    float    exposure;    // as set, without auto exposure
                } pc{};
                pc.exposure = physicalCamera_                      ? physicalExposure()
                              : toneMapping_ == ToneMapping::None ? 1.f
                                                                  : toneMappingExposure_;
                pc.width  = eventLumaW_;
                pc.height = eventLumaH_;
                if (source == EventCameraSource::Final) {
                    const VkExtent2D sext = ctx->swapchainExtent();
                    pc.srcWidth  = sext.width;
                    pc.srcHeight = sext.height;
                    pc.source    = 1u;
                } else {
                    const VkExtent2D rext = renderExtent();
                    pc.srcWidth  = rext.width;
                    pc.srcHeight = rext.height;
                    pc.source    = 0u;
                }
                vkCmdPushConstants(c, eventShadePipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(pc), &pc);

                const uint32_t gx = (eventLumaW_ + 7u) / 8u;
                const uint32_t gy = (eventLumaH_ + 7u) / 8u;
                vkCmdDispatch(c, gx, gy, 1);
            });
            static const auto shadeRefl = vulkan::reflectSpirvBindings(kEventShadeCompSpv,
                                                               sizeof(kEventShadeCompSpv) / sizeof(uint32_t));
            vulkan::declareDescriptorSet(g, shade, ds, 0, shadeRefl, rg::kCompute);

            // The detector keeps its own barriers between its header update,
            // the dispatch, the host-visible stream and the accumulator copy;
            // its input is the luma buffer the shade just wrote.
            g.addPass("eventDetect", [this](VkCommandBuffer c) {
                 eventCam_->record(c, eventLumaBuf_.handle, eventCamParams_);
             }).use(g.importBuffer("event.luma", eventLumaBuf_.handle), rg::storageRead());
        }

void VulkanRenderer::Impl::recordOverlayAndPresentTransition(VkCommandBuffer cb, uint32_t imageIndex) {
            const VkImage    img = ctx->swapchainImages()[imageIndex];
            const VkExtent2D ext = ctx->swapchainExtent();
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            // What is to lie over the callback's drawing. The pass goes back to the
            // layout it found, with everything after it waiting for it.
            const auto uiLast = [&](VkImageLayout layout) {
                for (const auto& list : std::exchange(uiLast_, {})) uiPass_->record(cb, currentFrame, imageIndex, layout, list);
            };

            if (overlayCallback) {
                VkImageMemoryBarrier2 toColor{};
                toColor.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                // Swapchain was last written by the TAA dispatch (compute).
                // TRANSFER bits defensively cover any transfer-stage write to
                // the image. Cover both.
                toColor.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                       VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                toColor.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                        VK_ACCESS_2_TRANSFER_WRITE_BIT;
                toColor.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                toColor.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                toColor.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                toColor.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                toColor.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                toColor.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                toColor.image = img;
                toColor.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                toColor.subresourceRange.levelCount = 1;
                toColor.subresourceRange.layerCount = 1;
                dep.imageMemoryBarrierCount = 1;
                dep.pImageMemoryBarriers = &toColor;
                vkCmdPipelineBarrier2(cb, &dep);

                VkRenderingAttachmentInfo colorAtt{};
                colorAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                colorAtt.imageView = ctx->swapchainImageViews()[imageIndex];
                colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

                VkRenderingInfo ri{};
                ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                ri.renderArea.offset = {0, 0};
                ri.renderArea.extent = ext;
                ri.layerCount = 1;
                ri.colorAttachmentCount = 1;
                ri.pColorAttachments = &colorAtt;
                vkCmdBeginRendering(cb, &ri);
                overlayCallback(static_cast<void*>(cb));
                vkCmdEndRendering(cb);
                uiLast(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

                VkImageMemoryBarrier2 toPresent{};
                toPresent.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                toPresent.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                toPresent.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                toPresent.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
                toPresent.dstAccessMask = 0;
                toPresent.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                toPresent.newLayout = ctx->presentLayout();
                toPresent.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                toPresent.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                toPresent.image = img;
                toPresent.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                toPresent.subresourceRange.levelCount = 1;
                toPresent.subresourceRange.layerCount = 1;
                ctx->releaseImage(toPresent);
                dep.imageMemoryBarrierCount = 1;
                dep.pImageMemoryBarriers = &toPresent;
                vkCmdPipelineBarrier2(cb, &dep);
            } else {
                uiLast(VK_IMAGE_LAYOUT_GENERAL);
                VkImageMemoryBarrier2 toPresent{};
                toPresent.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                // Swapchain was last written by the TAA dispatch (compute).
                // TRANSFER bits defensively cover any transfer-stage write to
                // the image. Cover both.
                toPresent.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                         VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                toPresent.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                          VK_ACCESS_2_TRANSFER_WRITE_BIT;
                toPresent.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
                toPresent.dstAccessMask = 0;
                toPresent.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                toPresent.newLayout = ctx->presentLayout();
                toPresent.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                toPresent.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                toPresent.image = img;
                toPresent.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                toPresent.subresourceRange.levelCount = 1;
                toPresent.subresourceRange.layerCount = 1;
                ctx->releaseImage(toPresent);
                dep.imageMemoryBarrierCount = 1;
                dep.pImageMemoryBarriers = &toPresent;
                vkCmdPipelineBarrier2(cb, &dep);
            }
        }


void VulkanRenderer::Impl::ensureOverlayMsaaImages(VkExtent2D ext) {
            if (overlaySamples() <= 1) return;
            if (overlayMsColor_.image != VK_NULL_HANDLE &&
                overlayMsColor_.width == ext.width && overlayMsColor_.height == ext.height) return;
            if (overlayMsColor_.image != VK_NULL_HANDLE) retire(std::move(overlayMsColor_));
            if (overlayMsDepth_.image != VK_NULL_HANDLE) retire(std::move(overlayMsDepth_));
            if (overlayAaScratch_.image != VK_NULL_HANDLE) retire(std::move(overlayAaScratch_));

            // The MS colour and the 1-sample scratch live only inside the
            // overlay pass: transient scratch (the pool's Tail group). The MS
            // depth does not: the prepass fills it right after the G-buffer
            // and the overlay reads it at the end of the frame.
            const auto tailGroup = vulkan::transientGroup(vulkan::TransientPhase::Tail, 0);
            overlayMsColor_ = createAttachmentImage2D(
                    ext.width, ext.height, ctx->swapchainFormat(),
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                    "overlayMsColor", overlaySampleBits_, transientPool_.get(), tailGroup);
            // SAMPLED as well as attached: BillboardGlowPass reduces this
            // buffer to its own half extent so the billboard glow source can
            // depth-test (billboard_glow_depth.frag, sampler2DMS variant).
            overlayMsDepth_ = createAttachmentImage2D(
                    ext.width, ext.height, VK_FORMAT_D32_SFLOAT,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    VK_IMAGE_ASPECT_DEPTH_BIT,
                    "overlayMsDepth", overlaySampleBits_);

            // Scratch needs a sampler (the inject shader reads it), which
            // createAttachmentImage2D doesn't make.
            {
                Image2D out{};
                out.width  = ext.width;
                out.height = ext.height;
                out.format = ctx->swapchainFormat();
                VkImageCreateInfo ici{};
                ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                ici.imageType     = VK_IMAGE_TYPE_2D;
                ici.format        = out.format;
                ici.extent        = {ext.width, ext.height, 1};
                ici.mipLevels     = 1;
                ici.arrayLayers   = 1;
                ici.samples       = VK_SAMPLE_COUNT_1_BIT;
                ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
                ici.usage         = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
                ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                check(vulkan::createImageMaybePooled(ctx->allocator(), transientPool_.get(), tailGroup,
                                                     vulkan::kTransientAllSlots, ici, &out.image, &out.alloc),
                      "vmaCreateImage(overlayAaScratch)");
                VkImageViewCreateInfo vci{};
                vci.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                vci.image    = out.image;
                vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                vci.format   = out.format;
                vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                vci.subresourceRange.levelCount = 1;
                vci.subresourceRange.layerCount = 1;
                check(vulkan::createImageView(ctx->device(), &vci, nullptr, &out.view),
                      "vulkan::createImageView(overlayAaScratch)");
                VkSamplerCreateInfo sci{};
                sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
                sci.magFilter    = VK_FILTER_NEAREST;// inject texelFetches 1:1
                sci.minFilter    = VK_FILTER_NEAREST;
                sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                check(vkCreateSampler(ctx->device(), &sci, nullptr, &out.sampler),
                      "vkCreateSampler(overlayAaScratch)");
                ctx->setObjectName(out.image, "overlayAaScratch");
                overlayAaScratch_ = out;
            }

            if (overlayInjectSet_ != VK_NULL_HANDLE) {
                VkDescriptorImageInfo ii{overlayAaScratch_.sampler, overlayAaScratch_.view,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                VkWriteDescriptorSet w{};
                w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet          = overlayInjectSet_;
                w.dstBinding      = 0;
                w.descriptorCount = 1;
                w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                w.pImageInfo      = &ii;
                vulkan::updateDescriptorSets(ctx->device(), 1, &w, 0, nullptr);
            }
        }

void VulkanRenderer::Impl::prepareParticleLighting() {
            particleLightCount_ = 0;
            particleLitBase_.clear();
            ensureParticleIoSets();
            if (particlePipelineNormal_ == VK_NULL_HANDLE ||
                particleIoDescSets_[currentFrame] == VK_NULL_HANDLE ||
                particleCenterBufs_[currentFrame].handle == VK_NULL_HANDLE) return;

            particleCenterScratch_.clear();
            uint32_t base = 0;
            overlaySpanEntries(/*particle=*/true);
            for (const uint32_t i : overlayEntryScratch_) {
                const auto& en = lastVisibleEntries_[i];
                auto geomSp = en.mesh->geometry();
                BufferGeometry* geom = geomSp.get();
                if (!geom) continue;
                auto* posAttr = geom->getAttribute<float>("position");
                if (!posAttr) continue;
                // normal = {size, angle, opacity}: the size spreads the sun's visibility over
                // the sprite, a zero opacity (hidden) skips the particle
                auto* nrmAttr = geom->getAttribute<float>("normal");
                const uint32_t vtx = static_cast<uint32_t>(posAttr->count());
                const uint32_t particles = vtx / 4u;// 4 coincident verts per particle
                if (particles == 0) continue;
                if (base + particles > kMaxLitParticles) continue;// draw falls back unlit

                const auto& w = en.worldMatrix;// column-major world transform
                const auto& p = posAttr->array();
                const float* nrm = (nrmAttr && nrmAttr->count() >= vtx) ? nrmAttr->array().data() : nullptr;
                // The phase's anisotropy rides in .w: the material's "anisotropy" uniform
                // (ParticleSprites sets one) or the fixed forward lean every particle had.
                float g = 0.35f;
                // The material's "selfShadow" uniform (ParticleSprites::setSelfShadowing): the
                // share of the light from one direction a dense puff keeps from itself.
                float selfShadow = 0.f;
                if (auto* sm = dynamic_cast<ShaderMaterial*>(en.mesh->material().get())) {
                    if (auto it = sm->uniforms.find("anisotropy"); it != sm->uniforms.end() && it->second.hasValue()) {
                        if (const auto* v = std::get_if<float>(&it->second.value())) g = std::clamp(*v, -0.9f, 0.9f);
                    }
                    if (auto it = sm->uniforms.find("selfShadow"); it != sm->uniforms.end() && it->second.hasValue()) {
                        if (const auto* v = std::get_if<float>(&it->second.value())) selfShadow = std::clamp(*v, 0.f, 0.95f);
                    }
                }
                // two vec4 per particle: {world centre, g}, {size, opacity, selfShadow, 0}
                particleCenterScratch_.resize(static_cast<size_t>(base + particles) * 8);
                float* dst = particleCenterScratch_.data() + static_cast<size_t>(base) * 8;
                for (uint32_t i = 0; i < particles; ++i) {
                    const float x = p[i * 12u + 0u];// vertex 4i of particle i
                    const float y = p[i * 12u + 1u];
                    const float z = p[i * 12u + 2u];
                    float* d = dst + i * 8u;
                    d[0] = w[0] * x + w[4] * y + w[8] * z + w[12];
                    d[1] = w[1] * x + w[5] * y + w[9] * z + w[13];
                    d[2] = w[2] * x + w[6] * y + w[10] * z + w[14];
                    d[3] = g;
                    d[4] = nrm ? nrm[i * 12u + 0u] : 0.f;// size, world units across
                    d[5] = nrm ? nrm[i * 12u + 2u] : 1.f;// opacity
                    d[6] = selfShadow;
                    d[7] = 0.f;
                }
                particleLitBase_[en.mesh] = base;
                base += particles;
            }
            if (base == 0) return;
            uploadHostVisible(ctx->allocator(), particleCenterBufs_[currentFrame],
                              particleCenterScratch_.data(),
                              particleCenterScratch_.size() * sizeof(float));
            particleLightCount_ = base;
        }

vulkan::SensorPass::Params VulkanRenderer::Impl::buildSensorParams() {
            vulkan::SensorPass::Params p{};
            p.distortActive  = lens_.active();
            p.noiseActive    = sensorNoise_.enabled;
            p.vignetteActive = vignetting_.enabled;
            p.caActive       = chromaticAberration_.enabled;
            p.softActive     = lensSoftness_.enabled;
            p.softSigma      = lensSoftness_.sigma;
            p.rsActive       = rollingShutter_.enabled;

            // (fx/W, fy/H) = 0.5·proj[0], 0.5·proj[5]; (cx/W, cy/H) =
            // 0.5·(1∓skew). Same derivation as cameraIntrinsics(), with the
            // extent divided out. projP0_/projP5_ are the OUTPUT intrinsics —
            // updateCameraUbo stashes them before applying overscan, so the
            // lens is described by the camera the user configured, not by the
            // widened one we rendered. The vignette's ray angle, the
            // aberration's principal point and the rolling shutter's rows are
            // the same camera's, lens or no lens.
            if (p.distortActive || p.vignetteActive || p.caActive || p.rsActive) {
                p.normK[0] = 0.5f * prepOut().projP0;
                p.normK[1] = 0.5f * prepOut().projP5;
                p.normK[2] = 0.5f * (1.f - prepOut().projP8);
                p.normK[3] = 0.5f * (1.f + prepOut().projP9);
            }
            if (p.vignetteActive) {
                p.vigNatural    = vignetting_.natural;
                p.vigMechanical = vignetting_.mechanical;
                p.vigRadius     = vignetting_.radius;
            }
            if (p.caActive) {
                p.caRed  = chromaticAberration_.red;
                p.caBlue = chromaticAberration_.blue;
            }

            if (p.distortActive) {
                p.lensModel     = static_cast<uint32_t>(lens_.model);
                p.radial[0]     = lens_.k1;
                p.radial[1]     = lens_.k2;
                p.radial[2]     = lens_.k3;
                p.radial[3]     = lens_.k4;
                p.tangential[0] = lens_.p1;
                p.tangential[1] = lens_.p2;
                p.overscan = effectiveOverscan();

                // A fisheye resamples the rig: the primary plus whichever side
                // views rendered this frame (updateLensRig laid them out).
                if (lens_.model == LensModel::Fisheye && lensRigWanted_) {
                    p.rigActive = true;
                    p.rig       = lensRigLayout_;
                    for (int i = 0; i < 4; ++i) p.rig.normK[i] = p.normK[i];
                    p.rig.faceMask = 0u;
                    for (int face = 0; face < vulkan::lensrig::kFaceCount; ++face) {
                        if ((lensRigLayout_.faceMask & (1u << face)) == 0u) continue;
                        ViewContext* v = lensRigFaceView(face);
                        if (!v) continue;
                        p.rig.faceMask |= 1u << face;
                        p.faceImages[face] = v->colorTarget.image;
                        p.faceViews[face]  = v->colorTarget.view;
                    }
                }
            }
            lensRigLastActive_ = p.rigActive;
            lensRigLast_       = p.rig;

            // The rolling shutter gathers along the primary's motion G-buffer
            // (this frame's slot, resting in SHADER_READ_ONLY_OPTIMAL between
            // stages; a dedicated image, not transient-pool memory). Not for
            // the fisheye: its side views' motion is not consulted.
            if (p.rsActive) {
                const auto& gb = primaryView().rasterGbufs;
                if (p.rigActive) {
                    THREEPP_LOG_ONCE(vulkan::kLogRenderer, Warn)
                            << "setRollingShutter: not applied to a fisheye lens (LensModel::Fisheye); "
                               "the frame keeps a global shutter";
                    p.rsActive = false;
                } else if (gb.empty() || gb[currentFrame % gb.size()].motion.view == VK_NULL_HANDLE) {
                    p.rsActive = false;
                } else {
                    const auto& m = gb[currentFrame % gb.size()].motion;
                    p.rsReadout   = rollingShutter_.readout;
                    p.motionImage = m.image;
                    p.motionView  = m.view;
                }
            }

            if (p.noiseActive) {
                p.frameSeed      = sensormodel::frameSeed(sensorNoise_.seed, sensorNoiseFrame_);
                p.fullWell       = sensorNoise_.fullWellElectrons;
                p.readNoise      = sensorNoise_.readNoiseElectrons;
                // Dark current is a rate; the exposure time turns it into a
                // count. A long exposure is noisier for the same reason a real
                // long exposure is.
                p.darkElectrons  = sensorNoise_.darkCurrentElectronsPerSec * camShutter_;
                p.prnu           = sensorNoise_.prnuPercent * 0.01f;
                p.isoGain        = camIso_ / 100.f;
                ++sensorNoiseFrame_;
            }
            return p;
        }
}// namespace threepp
