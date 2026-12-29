#include "VulkanCoreImpl.hpp"

#include "CpuPar.hpp"
#include "VulkanCpuPhaseProf.hpp"

#include "threepp/renderers/vulkan/shaders/vulkan_shared.h"// kInstFlag* bit layout

// debug_resolve.comp's embedded SPIR-V array (kDebugResolveCompSpv) is only
// referenced by createDebugResolvePipeline below — moved out of the header
// with the rest of this file's methods.
#include "threepp/renderers/vulkan/shaders/debug_resolve.comp.spv.h"

#include "threepp/renderers/vulkan/DescriptorShadow.hpp"
#include "threepp/renderers/vulkan/SpirvReflect.hpp"

#include <atomic>
#include <bit>

namespace threepp {

    bool VulkanRenderer::Impl::ensureDrawInfoCapacity(uint32_t frame, VkDeviceSize neededBytes) {
        if (neededBytes <= view().drawInfoBufferCapacity[frame]) return false;
        const VkDeviceSize newCap = std::max<VkDeviceSize>(
                neededBytes, view().drawInfoBufferCapacity[frame] * 2u);
        destroyBuffer(ctx->allocator(), view().drawInfoBuffers[frame]);
        view().drawInfoBuffers[frame] = createBuffer(
                ctx->allocator(), ctx->device(),
                newCap,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VMA_MEMORY_USAGE_AUTO,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                        VMA_ALLOCATION_CREATE_MAPPED_BIT);
        view().drawInfoBufferCapacity[frame] = newCap;
        return true;
    }

    bool VulkanRenderer::Impl::ensureIndirectCmdCapacity(uint32_t frame, VkDeviceSize neededBytes) {
        if (neededBytes <= view().indirectCmdBufferCapacity[frame]) return false;
        const VkDeviceSize newCap = std::max<VkDeviceSize>(
                neededBytes, view().indirectCmdBufferCapacity[frame] * 2u);
        destroyBuffer(ctx->allocator(), view().indirectCmdBuffers[frame]);
        view().indirectCmdBuffers[frame] = createBuffer(
                ctx->allocator(), ctx->device(),
                newCap,
                // STORAGE: the occlusion-cull filter compute reads these
                // CPU-built records as an SSBO (occl_cull.comp binding 0).
                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VMA_MEMORY_USAGE_AUTO,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                        VMA_ALLOCATION_CREATE_MAPPED_BIT);
        view().indirectCmdBufferCapacity[frame] = newCap;
        return true;
    }

    // Build the per-frame DrawInfo + indirect-command buffers for the
    // hybrid raster G-buffer pass. Called from renderFrame right after
    // cullEntriesAgainstFrustum (which sets MeshEntry::inFrustum) so we
    // can skip culled draws here. The actual GPU dispatch happens in
    // recordRasterGbufPass via one vkCmdDrawIndirect for each group that
    // has draws (kDrawGroups).
    //
    // Draw partitioning: walk entries once, sort each visible draw
    // into its group (Side::Front/Back/Double, blend decals, and what a
    // frame drawn by triangle keeps apart). Groups are concatenated
    // in the device buffers, and each VkDrawIndirectCommand's firstInstance carries the
    // global DrawInfo index — surfaced to the VS as gl_InstanceIndex
    // so the shader fetches `draws[gl_InstanceIndex]`. This trick
    // sidesteps the gl_DrawIDARB-resets-per-call issue without
    // needing dynamic-offset descriptors or per-call push constants.
    const VulkanRenderer::Impl::BlasRecord* VulkanRenderer::Impl::drawGenEligibleRecord(const EntrySpan& sp) {
        if (!sp.inst || sp.isFree || sp.hidden || sp.count == 0u || !sp.localBoundsValid) return nullptr;
        const MeshEntry& e0 = lastVisibleEntries_[sp.first];
        if (!e0.isInstanced || e0.isOverlay || e0.sensorOnly || e0.isParticleField || e0.isVertexInterop ||
            e0.isSkinned || e0.isDisplaced || e0.isGrass || e0.isMorphed || e0.isTet)
            return nullptr;
        const BlasRecord* rec = resolveBlasForEntry(e0);
        if (!rec || rec->vertex.handle == VK_NULL_HANDLE) return nullptr;
        return rec;
    }

    void VulkanRenderer::Impl::drawStatsTick() {
        static const long long every = vulkan::env::integer("THREEPP_VK_DRAW_STATS").value_or(0);
        if (every <= 0) return;
        auto& s = drawStats_;
        if (++s.frames < static_cast<uint64_t>(every)) return;
        const double n = double(s.frames);
        THREEPP_LOGF(vulkan::kLogDrawStats, Info, "per frame over %llu: entries %.0f spans %.0f | cached spans %.0f rows %.0f drawn %.0f "
                     "rebuilt %.0f | draw commands %.0f | tlas rows %.0f rewritten %.0f fills %.2f full %.2f | "
                     "cull walks %.2f chunks %.0f blocks %.0f rows tested %.0f boxed %.0f | "
                     "span records written %.0f whole spans %.2f | triangles in commands %.0f | geometry drains so far %llu",
                     static_cast<unsigned long long>(s.frames), s.entries / n, s.spans / n, s.cachedSpans / n,
                     s.cachedRows / n, s.cachedDrawn / n, s.cacheRebuildRows / n,
                     s.drawCommands / n, s.tlasRows / n, s.tlasRewritten / n,
                     s.tlasFills / n, s.tlasFullFills / n, s.cullWalks / n, s.cullChunks / n, s.cullBlocks / n,
                     s.cullRowsTested / n, s.cullBoxedRows / n, s.spanRecordRows / n, s.spanRecordWhole / n, s.triangles / n,
                     static_cast<unsigned long long>(dynGeomStats_.drains));
        s = {};
    }

    VulkanRenderer::Impl::DrawFacts VulkanRenderer::Impl::drawFactsOf(const MeshEntry& en, size_t i) {
        DrawFacts f;
        // The geometry once: the record's key, the bounds and the draw range
        // below all read it (each fetch is a virtual call and a shared_ptr
        // copy).
        const auto geom = en.mesh->geometry();
        f.rec = resolveBlasForEntry(en, geom.get());
        // One virtual material() call per mesh (it is an out-of-line override
        // returning shared_ptr by value, so the compiler cannot CSE repeated
        // calls). Held by shared_ptr so the raw pointer cannot dangle on a
        // temporary.
        const auto matSp = en.mesh->material();
        const Material* sm = matSp.get();
        // DOUBLE_SIDED: gbuffer.frag flips N toward the viewer, so on
        // cutout foliage the jittered coverage flips a pixel's normal
        // SIGN frame to frame. The GI temporal reproject + SVGF normal
        // edge-stop must treat ±N as the SAME surface there (flag
        // consumed in deferred_shade.comp / deferred_gi_filter.comp) or
        // the GI history cold-starts every frame — measured as 8× the
        // frame-to-frame flicker on a procedural tree canopy.
        if (sm && sm->side == Side::Double) f.matFlags |= kInstFlagDoubleSided;
        // TEXTURE-ANIMATED (scrolling UVs, video/live textures): the
        // pattern moves with NO geometric motion vectors, so the TAA
        // resolve keeps next to no history of it, which would smear
        // it. TAA-only — the GI history accumulates
        // DEMODULATED irradiance, which a texture animation doesn't
        // change, so bit 6 deliberately does NOT shorten the GI cap.
        if (sm && sm->textureAnimatedHint) f.matFlags |= kInstFlagTexAnim;
        f.vtxColor = sm && sm->vertexColors;
        // polygonOffset → per-mesh clip-z depth bias (decals). Reverse-Z:
        // a +clip-z bias pushes the surface toward NEAR so it renders on
        // top of coplanar geometry (no z-fight). threepp/GL uses NEGATIVE
        // polygonOffsetUnits for "on top", so flip the sign; units==0
        // (bool only) → a small default that clears z-fight without
        // floating. (The slope-scaled `factor` term isn't applied — flat
        // decals don't need it; bias is uniform in NDC.)
        if (sm && sm->polygonOffset) {
            const float uf = sm->polygonOffsetUnits + sm->polygonOffsetFactor;
            f.polyOff = (uf != 0.f) ? (-uf * 1.0e-6f) : 4.0e-6f;
        }
        // The mesh's material decides both (one material table record for
        // all its entries).
        f.wantCull = (i < lastVisibleCullMode_.size()) ? lastVisibleCullMode_[i] : VK_CULL_MODE_BACK_BIT;
        if (i < geomDescsCached_.size()) {
            f.isDecal    = entryMat(i).alphaCutoff == -2.0f;
            f.holes      = !f.isDecal && entryMat(i).alphaCutoff != 0.0f;
            f.clusterMat = clusterMaterial(entryMat(i));
        }
        if (geom) {
            Box3 box;// the record's box: a displacementMap's moved positions
            if (boundsOf(*geom, box)) {
                const Vector3 c = box.getCenter();
                const Vector3 h = box.getSize() * 0.5f;
                f.center[0] = c.x; f.center[1] = c.y; f.center[2] = c.z;
                f.half[0]   = h.x; f.half[1]   = h.y; f.half[2]   = h.z;
                f.boundsValid = true;
            }
            const auto& dr = geom->drawRange;
            f.drawStart = dr.start > 0 ? static_cast<uint32_t>(dr.start) : 0u;
            f.drawCount = dr.count > 0 ? static_cast<uint32_t>(dr.count) : 0u;
        }
        return f;
    }

    void VulkanRenderer::Impl::checkDrawFacts(const DrawFacts& kept, const MeshEntry& en, size_t i) {
        const DrawFacts f = drawFactsOf(en, i);
        const char* field = nullptr;
        if (f.rec != kept.rec) field = "record";
        else if (f.matFlags != kept.matFlags) field = "material flags";
        else if (std::memcmp(&f.polyOff, &kept.polyOff, sizeof(float)) != 0) field = "polygon offset";
        else if (f.vtxColor != kept.vtxColor) field = "vertex colours";
        else if (f.wantCull != kept.wantCull) field = "cull mode";
        else if (f.isDecal != kept.isDecal) field = "decal";
        else if (f.holes != kept.holes) field = "holes";
        else if (f.clusterMat != kept.clusterMat) field = "cluster material";
        else if (f.drawStart != kept.drawStart || f.drawCount != kept.drawCount) field = "draw range";
        else if (f.boundsValid != kept.boundsValid ||
                 (f.boundsValid && (std::memcmp(f.center, kept.center, sizeof(f.center)) != 0 ||
                                    std::memcmp(f.half, kept.half, sizeof(f.half)) != 0)))
            field = "bounds";
        else if (kept.idsKnown && (classIdForObject(*en.mesh) != kept.classId ||
                                   stableIdIfAssigned(*en.mesh) != kept.stableId))
            field = "ids";
        else if (kept.occlBitKnown && occlCullBitFor(en) != kept.occlBit)
            field = "occlusion bit";
        if (!field) return;
        THREEPP_LOGF(vulkan::kLogScene, Error, "draw facts of mesh %u (entry %zu) stale: %s", en.mesh->id, i, field);
        std::abort();
    }

    void VulkanRenderer::Impl::buildIndirectDrawData(uint32_t frame) {
        // SPLIT, not nested: function-scope until now, so its number already
        // included the ~15 MB of memcpy at the bottom of this function and the
        // build could not be told from the copy. stop()ped where the entry walk
        // ends; the concatenate-and-copy region below carries
        // frame.F_uploadDrawInfo, as a sibling. Every early return between here
        // and the stop() still accounts (the destructor is what fires).
        THREEPP_CPUPROF_NAMED(profD, "frame.D_buildIndirect");
        // The view this build is for, and where its outputs go: taken once,
        // as both may be this thread's own (a view preparing on a pool
        // thread, THREEPP_VK_CPU_VIEWS) and the walk below asks per entry.
        ViewContext& vc  = view();
        ViewPrepOut& out = prepOut();
        const auto&  cullBits = vc.inFrustum;
        // viewCulled for this view: out-of-range answers "drawn".
        const auto inView = [&](size_t i) { return i >= cullBits.size() || cullBits[i] != 0; };
        // The primary's build owns the frame's draw_gen dispatch: none unless
        // this build plans one (a skipped build leaves this slot's records,
        // GPU-written ones included, as they are).
        if (!vc.secondary) {
            drawGenActive_ = false;
            drawGenSpans_.clear();
            drawGenWork_ = 0;
            byTriangleThisFrame_ = false;// (nor of a frame that draws nothing: the pass is not resized for one)
        }
        for (auto& g : out.indirectGroups) { g.offset = 0; g.count = 0; }
        out.indirectTotalDraws = 0;
        out.particleDrawSlots.clear();
        out.clusterRuns.clear();

        if (lastVisibleEntries_.empty()) {
            vc.commandTriangles = 0;
            return;
        }

        // A bucket for each of the kDrawGroups, in their order.
        // The view's own scratch (ViewPrepScratch): cleared, not reallocated,
        // so capacity survives across frames.
        auto& draws = vc.prep.draws;
        auto& cmds  = vc.prep.cmds;
        for (auto& v : draws) v.clear();
        for (auto& v : cmds) v.clear();
        // Occlusion-cull metadata rides the same bucketing so its final
        // concatenated order matches the command records 1:1.
        // PRIMARY ONLY, like the two-phase record itself (recordGbufferRaster
        // gates the passes, but the hazard is here): occl_'s per-FIF
        // descriptor set and meta buffer are single shared instances, and a
        // secondary's build runs AFTER the primary's dispatches were recorded
        // but BEFORE the GPU executes them — prepareFrame would re-point the
        // set at the secondary's cmd/camera buffers and flushMeta would
        // replace the meta (with a different draw count), so the primary's
        // filter/cull-test would execute against the secondary's camera and
        // list. That is both "moving the second camera changes the main
        // view" and, when the counts mismatch, garbage compacted into
        // indirect draws — a GPU hang → watchdog → device lost.
        const bool wantOcclMeta = occlusionCullingEnabled_ && occl_ &&
                                  occlHiz_ && occlHiz_->valid() && !paneActive() &&
                                  !vc.secondary;
        // Virtualized geometry (ClusterPass, plans/virtualized-geometry.md): the primary view's records of a mesh whose
        // cluster hierarchy is ready are written as ever but get no command (a plain mesh a zero-vertex one, as a
        // ParticleField's proxy does); the cluster passes draw them from runs of records, handed over in
        // out.clusterRuns. Only on the CPU producer's kept records (the span-record path). With occlusion culling the
        // commands it filters and tests are the other meshes': a virtualized mesh has none (a plain one a zero-vertex
        // one, which draws nothing in either phase), and its clusters have two phases of their own beside them, against the
        // same pyramid (ClusterPass, recordGbufferRaster). With overlays (lines, sprites, overlay meshes)
        // the overlay depth comes from the G-buffer's, pushed back by what the cut may be off
        // (overlayImportsForClusters); without the import pipeline the frame draws the standard way.
        static const bool spanRecordsEnv = vulkan::env::flag("THREEPP_VK_SPAN_RECORDS", true);
        const bool gpuDrawsEarly = !vc.secondary && gpuDrawGen_ && gpuInstanceExpand_ && drawGen_ && instExpand_ && !wantOcclMeta;
        const bool clustersReady = !vc.secondary && vgeoEnabled_ && clusterPass_ && vgeoReady_ > 0u;
        const bool clustersOn = clustersReady && spanRecordsEnv && !gpuDrawsEarly && !gpuDrawGenCheck_ &&
                                (overlayDepthImportPipeline_ != VK_NULL_HANDLE || !overlayDepthNeedsSceneDraw()) &&
                                frameSerial_ >= vgeoStandardUntil_;
        if (clustersReady && !clustersOn) {
            // Hierarchies ready, and the frame draws the ordinary way all the same: counted, and said once, with why.
            ++vgeoStandardFrames_;
            if (!vgeoStandardSaid_) {
                vgeoStandardSaid_ = true;
                THREEPP_LOGF(vulkan::kLogGeometry, Info,
                             "virtualized geometry: a frame drew every mesh the ordinary way (%s); counted in "
                             "virtualized_stats standard_frames",
                             gpuDrawsEarly || gpuDrawGenCheck_ ? "the GPU draw generation is on"
                             : frameSerial_ < vgeoStandardUntil_ ? "the frames after one whose cluster work did not fit"
                             : !spanRecordsEnv ? "THREEPP_VK_SPAN_RECORDS=0"
                                               : "an overlay needs the scene's depth and the import pipeline is missing");
            }
        }
        if (!vc.secondary) clustersDrawThisFrame_ = false;
        // (Where no window shows the frames, a film and a test get the same ones on every run: this one waits for the compile.)
        const bool byTriangle = !vc.secondary && wantsTriangles() && visibility_ && visibility_->ready(!ctx->backgroundShadeCompile());
        if (!vc.secondary) byTriangleThisFrame_ = byTriangle;

        // Skip signature: the DrawInfo/cmd/occl-meta contents are a pure
        // function of (scene draw inputs, this view's cull bits, the occl
        // configuration). When this FIF slot's device buffers were last
        // filled from the exact same inputs, restore the CPU-side outputs
        // and return — a fully static frame reuses ~20 MB of records
        // verbatim instead of rebuilding and re-copying them.
        const std::array<uint64_t, 2> buildSig = {
                (uint64_t(drawInputsVersion_) << 32) | uint64_t(vc.cullVersion),
                // The pyramid's generation, not its view handle: a recreated
                // pyramid can hand back the view value the last one had.
                (wantOcclMeta ? ((1ull << 63) | occlHiz_->generation()) : 0ull) | (clustersOn ? (1ull << 62) : 0ull) |
                        (byTriangle ? (1ull << 61) : 0ull)};
        // The outputs kept beside the records are the last build's, whichever slot it was for: where an input that is no
        // version (the way of drawing) went and came back, they are not this slot's.
        const bool keptIsThis = vc.cachedIndirectSig == buildSig;
        // A scene with a ParticleField never takes the skip path. The DrawInfo
        // contents would restore correctly, but the particle slots (which hold
        // the push-constant index the particle pipeline needs) would not —
        // they are not in the view's skip cache, so a restored build would
        // leave the view reading another build's index. Fields
        // only appear in scenes that are moving anyway, where the signature
        // never matches; this is here so it cannot be wrong in the case it does.
        if (particleFields_.empty() && keptIsThis && vc.indirectBuiltSig[frame] == buildSig) {
            out.indirectGroups     = vc.cachedIndirectGroups;
            out.indirectTotalDraws = vc.cachedIndirectTotal;
            out.clusterRuns        = vc.cachedClusterRuns;
            if (!vc.secondary) vgeoRunsLastFrame_ = out.clusterRuns.size();
            if (!vc.secondary) occlActiveThisFrame_ = vc.cachedOcclActive;
            if (vc.cachedOcclActive && out.indirectTotalDraws > 0u) {
                // Descriptor upkeep only: the records and the meta are the
                // ones this slot already holds (so no meta to make room for).
                vulkan::OcclusionCull::FrameInputs oin{};
                oin.srcCmds    = vc.indirectCmdBuffers[frame].handle;
                oin.rasterCam  = vc.rasterCameraUbos[frame].handle;
                oin.hizView    = occlHiz_->view();
                oin.hizSampler = occlHiz_->sampler();
                occl_->prepareFrame(frame, out.indirectTotalDraws, 0u, occlBitDomain_, oin);
            }
            return;
        }

        auto& occlMeta = vc.prep.occl;
        for (auto& v : occlMeta) v.clear();
        // (kDrawGroups)
        const auto bucketOf = [byTriangle](VkCullModeFlags cm, bool isDecal, bool holes) -> int {
            if (isDecal) return vulkan::impl::kDecalGroup;
            const int first = holes && byTriangle ? vulkan::impl::kHolesGroup : 0;
            if (cm == VK_CULL_MODE_BACK_BIT)  return first;
            if (cm == VK_CULL_MODE_FRONT_BIT) return first + 1;
            return first + 2;
        };

        // Where each visible ParticleField's DrawInfo landed, as (bucket,
        // position-in-bucket) — resolvable to a global index only after the
        // bucket offsets below are known.
        struct PfSlot { const ParticleField* field; int bucket; uint32_t pos; uint32_t cpuIdx; VkCullModeFlags cull; };
        std::vector<PfSlot> pfSlots;

        // Records per bucket so far (the CPU's and the reserved GPU ranges),
        // and each CPU record's position in its bucket.
        std::array<uint32_t, vulkan::impl::kDrawGroups> bucketTotal{};
        auto& cpuPos = vc.prep.cpuPos;
        for (auto& v : cpuPos) v.clear();

        // ── Stage 2: instanced spans whose records draw_gen.comp writes ─────
        // (DrawGen.hpp). The primary view, the expansion on (its world
        // matrices are the input), no occlusion meta this build. Per span the
        // constants the shader stamps onto every record, derived as the loop
        // below derives its per-mesh memo; the loop then reserves the span's
        // records where its first entry would have put them (draw order kept)
        // and skips its entries - or, under setGpuDrawGenerationCheck, still
        // builds them, into drawGenExpected_, as the reference.
        struct GpuSpanPlan {
            uint32_t first = 0, count = 0;
            int      bucket = 0;
            uint32_t bucketPos = 0;
            uint32_t visible = 0;
            size_t   expectedBase = 0;
            vulkan::DrawGen::SpanDesc desc{};
        };
        std::vector<GpuSpanPlan> gpuPlans;
        const bool gpuDraws = !vc.secondary && gpuDrawGen_ && gpuInstanceExpand_ && drawGen_ && instExpand_ &&
                              !wantOcclMeta;
        if (!vc.secondary && gpuDrawGenCheck_) {
            drawGenExpected_.clear();
            drawGenExpectedFrame_ = frame;
        }
        if (gpuDraws) {
            for (const auto& sp : entrySpans_) {
                const BlasRecord* rec = drawGenEligibleRecord(sp);
                if (!rec) continue;
                const MeshEntry& e0 = lastVisibleEntries_[sp.first];
                const auto matSp = e0.mesh->material();
                const Material* sm = matSp.get();
                uint32_t matFlags = 0u;
                if (sm && sm->side == Side::Double) matFlags |= kInstFlagDoubleSided;
                if (sm && sm->textureAnimatedHint) matFlags |= kInstFlagTexAnim;
                const bool vtxColor = sm && sm->vertexColors;
                float polyOff = 0.f;
                if (sm && sm->polygonOffset) {
                    const float uf = sm->polygonOffsetUnits + sm->polygonOffsetFactor;
                    polyOff = (uf != 0.f) ? (-uf * 1.0e-6f) : 4.0e-6f;
                }
                uint32_t drawStart = 0u, drawCount = 0xFFFFFFFFu;
                if (auto geom = e0.mesh->geometry()) {
                    const auto& dr = geom->drawRange;
                    drawStart = dr.start > 0 ? static_cast<uint32_t>(dr.start) : 0u;
                    drawCount = dr.count > 0 ? static_cast<uint32_t>(dr.count) : 0u;
                }
                const bool indexed = rec->index.handle != VK_NULL_HANDLE;
                uint32_t vcount = indexed ? rec->indexCount : rec->vertexCount;
                const uint32_t vfirst = std::min(drawStart, vcount);
                vcount = vulkan::impl::wholeTriangles(std::min(vcount - vfirst, drawCount));
                if (vcount == 0u) continue;// the loop draws nothing of it either
                const VkCullModeFlags wantCull =
                        sp.first < lastVisibleCullMode_.size() ? lastVisibleCullMode_[sp.first] : VK_CULL_MODE_BACK_BIT;
                const float cutoff = sp.first < geomDescsCached_.size() ? entryMat(sp.first).alphaCutoff : 0.0f;
                GpuSpanPlan gp;
                gp.first  = sp.first;
                gp.count  = sp.count;
                gp.bucket = bucketOf(wantCull, cutoff == -2.0f, cutoff != 0.0f);
                auto& d = gp.desc;
                for (uint32_t j = 0; j < sp.count; ++j)
                    if (inView(size_t(sp.first) + j)) ++gp.visible;
                d.posAddr     = rec->vertex.address;
                d.nrmAddr     = rec->normal.address;
                d.uvAddr      = (rec->uv.handle != VK_NULL_HANDLE) ? rec->uv.address : 0ull;
                d.prevPosAddr = (rec->prevVertex.handle != VK_NULL_HANDLE && !rec->interopWorldStatic)
                                        ? rec->prevVertex.address
                                        : rec->vertex.address;
                d.indexAddr   = indexed ? rec->index.address : 0ull;
                d.colorAddr   = (rec->color.handle != VK_NULL_HANDLE && vtxColor) ? rec->color.address : 0ull;
                d.uv2Addr     = (rec->uv2.handle != VK_NULL_HANDLE) ? rec->uv2.address : 0ull;
                d.firstEntry  = sp.first;
                d.count       = sp.count;
                d.flagsBase   = matFlags;// | class id, at the reservation (entry order)
                d.indexed     = vulkan::impl::drawIndexedWord(indexed, vfirst);
                d.packedAttrs = rec->packedMask;
                d.polygonOffset = polyOff;
                d.vertexCount = vcount;
                d.firstVertex = vfirst;
                d.localCenter[0] = sp.localCenter[0];
                d.localCenter[1] = sp.localCenter[1];
                d.localCenter[2] = sp.localCenter[2];
                d.localRadius    = sp.localRadius + sp.swayPad;
                gpuPlans.push_back(gp);
            }
        }
        size_t   gpuNext    = 0;// the next plan, in entry order
        uint32_t gpuSinkEnd = 0;// check mode: entries below this belong to a GPU span
        size_t   gpuSinkPlan = 0;

        uint32_t globalIdx = 0;
        // Last-entry memos. An InstancedMesh expands to one entry per instance,
        // all sharing a single en.mesh, so these collapse a whole instanced run
        // to one derivation. Keying on en.mesh is exact: the BLAS resolve
        // dispatches on en.mesh's type and looks up by en.mesh (or its
        // geometry), and the two id helpers key purely on en.mesh->id. The
        // caches they read are not mutated inside this loop. A scene of
        // distinct meshes misses at every mesh, and there the mesh's facts
        // come from its span (EntrySpan::drawFacts): kept from an earlier build
        // while the entry's fingerprint and drawFactsEpoch_ say nothing they
        // were derived from has changed, else derived (drawFactsOf) and, by the
        // primary's build, kept. Not on MeshEntry: a record they name is only
        // evicted with its geometry (a structural rebuild, a slot edit's prune
        // of a dead one, which the fingerprint's geometry id shows) or swapped
        // by vertex interop, which moves the epoch; the check reads no record.
        // The id pair is filled LAZILY, below the skip-continues: stableIdForObject
        // MUTATES (try_emplace hands out the next auto id), so hoisting it above
        // the BLAS check would assign ids to entries that never previously got
        // one and shift every later object's stable id. Kept facts keep the
        // pair the primary's build met.
        const Object3D*   memoMesh     = nullptr;
        const BlasRecord* memoRec      = nullptr;
        const BlasRecord* memoCluster  = nullptr;// the mesh's record when it draws from clusters this frame
        float             memoSwayPad  = 0.f;    // swayPadOf the mesh
        struct ClusterSlot { const BlasRecord* rec; int bucket; uint32_t cpuIdx; float swayPad; };
        std::vector<ClusterSlot> clusterSlots;
        bool              memoIdsValid = false;
        uint16_t          memoClassId  = 0;
        uint32_t          memoStableId = 0;
        DrawFacts*        memoKept     = nullptr;// the run's kept facts, current
        size_t            factsSpan    = 0;      // the span cursor (spans tile the entries in order)
        const bool        factsOn      = !versionsDisabled();
        static const bool factsCheck   = vulkan::env::flag("THREEPP_VK_DRAW_FACTS_CHECK");
        // A mesh's facts, `i` its first entry here: its span's kept ones, else
        // derived. `kept`: where the span keeps them, null for a mesh that can
        // keep none: what the build reads per frame by design (a deformer's
        // record and a displacement-mapped box move under it, a field draws its
        // proxy, interop records belong to their producer).
        DrawFacts derivedFacts;
        const auto factsOf = [&](const MeshEntry& en, size_t i, EntrySpan* span, DrawFacts*& kept) -> const DrawFacts& {
            kept = nullptr;
            const bool keeps = span && factsOn && !en.isParticleField && !en.isSkinned && !en.isDisplaced && !en.isGrass &&
                               !en.isTet && !en.isMorphed && !en.isVertexInterop && !en.isDisplacementMapped &&
                               i < prevSceneFingerprint.size();
            if (!keeps) return derivedFacts = drawFactsOf(en, i);
            DrawFacts& slot = span->drawFacts;
            const MeshFingerprint& fp = prevSceneFingerprint[i];
            if (slot.epoch == drawFactsEpoch_ && slot.meshId == fp.meshId && slot.geomId == fp.geomId && slot.matId == fp.matId &&
                slot.matVersion == fp.matVersion && slot.geomVersion == fp.geomVersion) {
                if (factsCheck) checkDrawFacts(slot, en, i);
                kept = &slot;
                return slot;
            }
            derivedFacts = drawFactsOf(en, i);
            // Kept by the primary's build alone (the views preparing after it
            // only read), and never without a record: one may be built for the
            // mesh later.
            if (!vc.secondary && derivedFacts.rec) {
                derivedFacts.epoch       = drawFactsEpoch_;
                derivedFacts.meshId      = fp.meshId;
                derivedFacts.geomId      = fp.geomId;
                derivedFacts.matId       = fp.matId;
                derivedFacts.matVersion  = fp.matVersion;
                derivedFacts.geomVersion = fp.geomVersion;
                slot = derivedFacts;
                kept = &slot;
            }
            return derivedFacts;
        };
        // Its class and stable ids, for a mesh with an entry drawn. As the
        // primary's build met them (it hands the auto id out); the views
        // preparing after it only read.
        const auto idsOf = [&](const Mesh& mesh, DrawFacts* kept) {
            if (kept && kept->idsKnown) return std::pair{kept->classId, kept->stableId};
            const std::pair ids{classIdForObject(mesh), stableIdForObject(mesh)};
            if (kept && !vc.secondary) {
                std::tie(kept->classId, kept->stableId) = ids;
                kept->idsKnown = true;
            }
            return ids;
        };
        // Material-derived per-mesh memos.
        uint32_t          memoMatFlags = 0u;// double-sided / tex-anim bits
        bool              memoVtxColor = false;
        float             memoPolyOff  = 0.f;
        // Object-space bounds for the occl-meta Arvo transform.
        bool              memoBoundsValid = false;
        float             memoCenter[3]{}, memoHalf[3]{};
        // BufferGeometry::drawRange, raw (clamped against the record's
        // element total per entry below). Changes are folded into the skip
        // signature by the drawRange compare in ensureSceneBuilt's enqueue
        // loop, which bumps drawInputsVersion_ — new DrawInfo inputs always
        // must (see the EntrySpan work).
        uint32_t          memoDrawStart = 0u;
        uint32_t          memoDrawCount = 0xFFFFFFFFu;
        VkCullModeFlags   memoWantCull  = VK_CULL_MODE_BACK_BIT;
        bool              memoIsDecal   = false;
        bool              memoHoles     = false;

        // ── Large plain instanced spans: the per-span draw cache ────────────
        // (SpanDrawCache). Their records are the per-entry loop's, byte for
        // byte: a per-span template, the row's cached world matrix, its entry
        // index and the per-row flag bits (moving, LOD fade). Check mode keeps
        // the per-entry path, which builds the GPU reference.
        if (!vc.secondary && (++spanDrawCacheFrame_ & 255u) == 0u) {
            // Meshes not drawn for a while (removed, or hidden) let go of theirs.
            for (auto it = spanDrawCache_.begin(); it != spanDrawCache_.end();)
                it = (sceneBuildSerial_ - it->second.lastUsed > 256u) ? spanDrawCache_.erase(it) : std::next(it);
        }
        auto& cachePlans = vc.prep.spanDrawPlans;
        cachePlans.clear();
        // THREEPP_VK_SPAN_DRAW_CACHE=0: every span through the per-entry loop (A/B).
        static const bool spanDrawCacheOn = vulkan::env::flag("THREEPP_VK_SPAN_DRAW_CACHE", true);
        if (!gpuDrawGenCheck_ && spanDrawCacheOn) {
            for (const uint32_t s : spanKinds_.instanced) {
                const EntrySpan& sp = entrySpans_[s];
                if (sp.hidden || sp.count < kSpanDrawCacheMinRows) continue;
                if (gpuDraws && drawGenEligibleRecord(sp)) continue;// draw_gen.comp writes it
                const MeshEntry& e0 = lastVisibleEntries_[sp.first];
                if (!e0.isInstanced || e0.isOverlay || e0.sensorOnly || e0.isParticleField || e0.isVertexInterop ||
                    e0.isSkinned || e0.isDisplaced || e0.isGrass || e0.isMorphed || e0.isTet)
                    continue;
                cachePlans.push_back({sp.first, sp.count, s});
            }
            std::sort(cachePlans.begin(), cachePlans.end(),
                      [](const SpanDrawPlan& a, const SpanDrawPlan& b) { return a.first < b.first; });
        }
        size_t cacheNext = 0;
        // The cached spans' records stay in this slot's DrawInfo buffer from
        // frame to frame (SpanRecordPool): a build writes the rows that changed
        // and only a command and an occlusion record per drawn row, the
        // commands reaching their records through firstInstance. Not beside
        // GPU-written records, which draw_gen.comp keeps at their commands'
        // index. THREEPP_VK_SPAN_RECORDS=0: every record rebuilt (A/B).
        static const bool spanRecordsOn = vulkan::env::flag("THREEPP_VK_SPAN_RECORDS", true);
        const bool spanRecords = spanRecordsOn && !gpuDraws;
        auto& spanEmits = vc.prep.spanEmits;
        auto& spanRuns  = vc.prep.spanRuns;
        spanEmits.clear();
        spanRuns.clear();
        // One span through its cache. False: not cacheable after all (no
        // record), and the per-entry loop takes it.
        // A hierarchy is of the whole geometry and a cut of it is the whole mesh: a geometry that draws a part of itself
        // (BufferGeometry::drawRange, a start or a count short of its elements) is drawn the ordinary way while it does.
        const auto drawsWholeRange = [](const BlasRecord& r, uint32_t start, uint32_t count) {
            const uint32_t elements = r.index.handle != VK_NULL_HANDLE ? r.indexCount : r.vertexCount;
            return start == 0u && count >= elements;
        };
        const auto emitCachedSpan = [&](const SpanDrawPlan& cp) -> bool {
            THREEPP_CPUPROF("frame.D1_cachedSpans");
            EntrySpan& sp = entrySpans_[cp.span];
            const MeshEntry& e0 = lastVisibleEntries_[cp.first];
            DrawFacts* kept = nullptr;
            const DrawFacts& facts = factsOf(e0, cp.first, &sp, kept);
            const BlasRecord* rec = facts.rec;
            if (!rec || rec->vertex.handle == VK_NULL_HANDLE) return false;
            const BlasRecord* vrec = clustersOn ? clusterRecordFor(e0, facts) : nullptr;
            bool virt = vrec != nullptr;
            const bool indexed = rec->index.handle != VK_NULL_HANDLE;
            const bool boundsValid = facts.boundsValid;
            float center[3]{}, half[3]{};
            if (boundsValid) {
                for (int k = 0; k < 3; ++k) {
                    center[k] = facts.center[k];
                    half[k]   = facts.half[k] + sp.swayPad;
                }
            }
            if (virt && !drawsWholeRange(*rec, facts.drawStart, facts.drawCount)) virt = false;
            uint32_t vcount = indexed ? rec->indexCount : rec->vertexCount;
            const uint32_t vfirst = std::min(facts.drawStart, vcount);
            vcount = vulkan::impl::wholeTriangles(std::min(vcount - vfirst, facts.drawCount));
            if (vcount == 0u) return true;// the loop draws none of its rows either
            const int b = bucketOf(facts.wantCull, facts.isDecal, facts.holes);

            // The rows' matrices: the moved ones re-read, all of them on anything else.
            // Only rows moved THIS frame are in meshMovedBits_ (and rows whose
            // flag word changed in drawRowFlagBits_): the per-row path needs
            // the cache brought up to date last frame, and a span not laid out
            // anew this frame. A structural rebuild packs the fades from
            // nothing, so a row drawn with no pixel the frame before and whole
            // now is named by no bit: it stayed away for good (plants that
            // changed level on the frame something else was shown or hidden).
            // The first build this frame brings the cache up to date, under the
            // lock (views can build at once); the rows are read after it, when
            // nothing writes them.
            std::unique_lock cacheLock(spanDrawCacheMutex_);
            SpanDrawCache& c = spanDrawCache_[sp.meshId];
            DrawStats& stats = drawStatsOut();
            const bool firstBuild = c.lastUsed != sceneBuildSerial_;
            const bool lastFrame = !firstBuild || (c.lastUsed + 1u == sceneBuildSerial_ && sp.laidOutSerial != sceneBuildSerial_);
            c.lastUsed = sceneBuildSerial_;
            const auto stamp = static_cast<uint32_t>(sceneBuildSerial_);
            // A row's word as the entries have it now, with whether it draws.
            const auto readRowWord = [&](uint32_t j) {
                const size_t i = size_t(cp.first) + j;
                const uint32_t fade = i < entryLodFade_.size() ? entryLodFade_[i] : 0u;
                const bool moving = i < meshMovedSticky_.size() && meshMovedSticky_[i] > 0u;
                c.rowWords[j] = fade | (moving ? uint32_t(kInstFlagMoving) : 0u);
                c.drawn[j] = lodFadeDrawsNone(fade) || rowPutAway(c.models[j].data()) ? uint8_t{0} : uint8_t{1};
            };
            const auto stampRow = [&](uint32_t j) {
                c.rowStamp[j] = stamp;
                c.blockStamp[j >> kSpanStampBlockShift] = stamp;
                c.stamp = stamp;
            };
            // Rows [j0, j1) whose matrix or flag word changed, read again and
            // stamped (c.stamp is the caller's). The arrays by pointer: a store
            // to c.drawn, a byte, could be to any of them for all the compiler
            // knows, and each row would fetch them anew.
            struct RowsRead {
                uint32_t stamped = 0u, moved = 0u;
            };
            const auto readChangedRows = [&](uint32_t j0, uint32_t j1) {
                RowsRead n;
                const size_t    first     = cp.first;
                const size_t    firstRow  = first + j0;
                const size_t    lastRow   = first + j1 - 1u;
                const uint32_t* movedBits = meshMovedBits_.data();
                const uint32_t* flagBits  = drawRowFlagBits_.data();
                const uint32_t* fades     = entryLodFade_.data();
                const uint32_t* sticky    = meshMovedSticky_.data();
                const size_t    nMoved    = meshMovedBits_.size(), nFlags = drawRowFlagBits_.size();
                const size_t    nFades    = entryLodFade_.size(), nSticky = meshMovedSticky_.size();
                const MeshEntry* from     = lastVisibleEntries_.data();
                auto* const     models    = c.models.data();
                uint32_t* const words     = c.rowWords.data();
                uint8_t* const  drawn     = c.drawn.data();
                uint32_t* const rowStamp  = c.rowStamp.data();
                uint32_t* const blkStamp  = c.blockStamp.data();
                auto* const     boxes     = c.occlValid && c.occlBounds ? c.occl.data() : nullptr;
                for (size_t w = firstRow >> 5; w <= (lastRow >> 5); ++w) {
                    const uint32_t moved = w < nMoved ? movedBits[w] : 0u;
                    uint32_t bits = moved | (w < nFlags ? flagBits[w] : 0u);
                    if (w == (firstRow >> 5)) bits &= ~0u << (firstRow & 31u);
                    if (w == (lastRow >> 5)) bits &= ~0u >> (31u - (lastRow & 31u));
                    for (; bits != 0u; bits &= bits - 1u) {
                        const size_t i = (w << 5) + std::countr_zero(bits);
                        const size_t j = i - first;
                        const uint32_t fade = i < nFades ? fades[i] : 0u;
                        words[j] = fade | (i < nSticky && sticky[i] > 0u ? uint32_t(kInstFlagMoving) : 0u);
                        const bool rowMoved = (moved & (1u << (i & 31u))) != 0u;
                        if (rowMoved) std::memcpy(models[j].data(), from[i].worldMatrix.data(), 64);
                        drawn[j] = lodFadeDrawsNone(fade) || rowPutAway(models[j].data()) ? uint8_t{0} : uint8_t{1};
                        rowStamp[j] = stamp;
                        blkStamp[j >> kSpanStampBlockShift] = stamp;
                        ++n.stamped;
                        if (!rowMoved) continue;
                        ++n.moved;
                        if (boxes) {
                            const float* M = models[j].data();
                            const float* ce = c.occlCenter;
                            const float* ha = c.occlHalf;
                            auto& cm = boxes[j];
                            const float cx = M[0]*ce[0] + M[4]*ce[1] + M[8]*ce[2] + M[12];
                            const float cy = M[1]*ce[0] + M[5]*ce[1] + M[9]*ce[2] + M[13];
                            const float cz = M[2]*ce[0] + M[6]*ce[1] + M[10]*ce[2] + M[14];
                            const float hx = std::abs(M[0])*ha[0] + std::abs(M[4])*ha[1] + std::abs(M[8])*ha[2];
                            const float hy = std::abs(M[1])*ha[0] + std::abs(M[5])*ha[1] + std::abs(M[9])*ha[2];
                            const float hz = std::abs(M[2])*ha[0] + std::abs(M[6])*ha[1] + std::abs(M[10])*ha[2];
                            cm.aabbMin[0] = cx - hx; cm.aabbMin[1] = cy - hy; cm.aabbMin[2] = cz - hz;
                            cm.aabbMax[0] = cx + hx; cm.aabbMax[1] = cy + hy; cm.aabbMax[2] = cz + hz;
                        }
                    }
                }
                return n;
            };
            const bool sameRows = c.count == cp.count && c.meshWorld == sp.meshWorld && c.models.size() == cp.count;
            if (lastFrame && sameRows) {
                if (firstBuild) {
                    c.instMatVersion = sp.instMatVersion;
                    RowsRead n;
                    const unsigned chunks = vulkan::par::chunksFor(movedRowsOf(sp));
                    if (chunks <= 1u) {
                        n = readChangedRows(0u, cp.count);
                    } else {
                        // Cut between stamp blocks (CpuPar.hpp): a chunk writes
                        // its own rows and blocks and nothing else.
                        const uint32_t blocks = (cp.count + kSpanStampBlock - 1u) >> kSpanStampBlockShift;
                        std::atomic<uint32_t> stamped{0u}, moved{0u};
                        vulkan::par::run(chunks, [&](unsigned k) {
                            const auto cutAt = [&](unsigned at) {
                                return std::min(cp.count, static_cast<uint32_t>(uint64_t(blocks) * at / chunks) << kSpanStampBlockShift);
                            };
                            const uint32_t j0 = cutAt(k), j1 = cutAt(k + 1u);
                            if (j0 >= j1) return;
                            const RowsRead r = readChangedRows(j0, j1);
                            stamped.fetch_add(r.stamped, std::memory_order_relaxed);
                            moved.fetch_add(r.moved, std::memory_order_relaxed);
                        });
                        n = {stamped.load(std::memory_order_relaxed), moved.load(std::memory_order_relaxed)};
                    }
                    if (n.stamped != 0u) c.stamp = stamp;
                    stats.cacheRebuildRows += n.moved;
                }
            } else if (!sameRows || c.instMatVersion != sp.instMatVersion) {
                c.count = cp.count;
                c.instMatVersion = sp.instMatVersion;
                c.meshWorld = sp.meshWorld;
                c.models.resize(cp.count);
                c.rowWords.resize(cp.count);
                c.drawn.resize(cp.count);
                c.rowStamp.resize(cp.count);
                c.blockStamp.assign((cp.count + kSpanStampBlock - 1u) >> kSpanStampBlockShift, 0u);
                stats.cacheRebuildRows += cp.count;
                const unsigned chunks = vulkan::par::chunksFor(cp.count);
                vulkan::par::run(chunks, [&](unsigned k) {
                    const auto end = static_cast<uint32_t>(uint64_t(cp.count) * (k + 1u) / chunks);
                    for (auto j = static_cast<uint32_t>(uint64_t(cp.count) * k / chunks); j < end; ++j) {
                        std::memcpy(c.models[j].data(), lastVisibleEntries_[cp.first + j].worldMatrix.data(), 64);
                        readRowWord(j);
                    }
                });
                c.occlValid = false;
                c.wholeStamp = stamp;
                c.stamp = stamp;
            } else if (firstBuild) {
                // Matrices as they were, but not built last frame: the flag
                // words have had nobody watching them.
                for (uint32_t j = 0; j < cp.count; ++j) {
                    const uint32_t was = c.rowWords[j];
                    readRowWord(j);
                    if (c.rowWords[j] != was) stampRow(j);
                }
            }
            if (wantOcclMeta) {
                const uint32_t cullBase = occlCullBitFor(e0) - e0.instanceIndex;
                if (!c.occlValid || c.occlCullBase != cullBase || c.occlBounds != boundsValid ||
                    std::memcmp(c.occlCenter, center, sizeof(center)) != 0 ||
                    std::memcmp(c.occlHalf, half, sizeof(half)) != 0) {
                    c.occl.resize(cp.count);
                    for (uint32_t j = 0; j < cp.count; ++j) {
                        const MeshEntry& en = lastVisibleEntries_[cp.first + j];
                        vulkan::OcclusionCull::CullMeta cm{};
                        cm.cullBit = occlCullBitFor(en);
                        if (boundsValid) {
                            // The loop's Arvo transform of the object-space box.
                            const float* M = c.models[j].data();
                            const float cx = M[0]*center[0] + M[4]*center[1] + M[8]*center[2] + M[12];
                            const float cy = M[1]*center[0] + M[5]*center[1] + M[9]*center[2] + M[13];
                            const float cz = M[2]*center[0] + M[6]*center[1] + M[10]*center[2] + M[14];
                            const float hx = std::abs(M[0])*half[0] + std::abs(M[4])*half[1] + std::abs(M[8])*half[2];
                            const float hy = std::abs(M[1])*half[0] + std::abs(M[5])*half[1] + std::abs(M[9])*half[2];
                            const float hz = std::abs(M[2])*half[0] + std::abs(M[6])*half[1] + std::abs(M[10])*half[2];
                            cm.aabbMin[0] = cx - hx; cm.aabbMin[1] = cy - hy; cm.aabbMin[2] = cz - hz;
                            cm.aabbMax[0] = cx + hx; cm.aabbMax[1] = cy + hy; cm.aabbMax[2] = cz + hz;
                            cm.flags = 0u;
                        } else {
                            cm.flags = 1u;
                        }
                        c.occl[j] = cm;
                    }
                    c.occlValid = true;
                    c.occlStamp = stamp;
                    c.occlCullBase = cullBase;
                    c.occlBounds = boundsValid;
                    std::memcpy(c.occlCenter, center, sizeof(center));
                    std::memcpy(c.occlHalf, half, sizeof(half));
                }
            }

            cacheLock.unlock();

            DrawInfoGpu tmpl{};
            tmpl.posAddr     = rec->vertex.address;
            tmpl.nrmAddr     = rec->normal.address;
            tmpl.uvAddr      = (rec->uv.handle != VK_NULL_HANDLE) ? rec->uv.address : 0ull;
            tmpl.uv2Addr     = (rec->uv2.handle != VK_NULL_HANDLE) ? rec->uv2.address : 0ull;
            tmpl.prevPosAddr = (rec->prevVertex.handle != VK_NULL_HANDLE && !rec->interopWorldStatic)
                                       ? rec->prevVertex.address
                                       : rec->vertex.address;
            tmpl.indexAddr   = indexed ? rec->index.address : 0ull;
            tmpl.colorAddr   = (rec->color.handle != VK_NULL_HANDLE && facts.vtxColor) ? rec->color.address : 0ull;
            tmpl.indexed     = vulkan::impl::drawIndexedWord(indexed, vfirst);
            tmpl.packedAttrs = rec->packedMask;
            tmpl.polygonOffset = facts.polyOff;
            bool idsValid = false;
            if (spanRecords) {
                // The runs of drawn rows, eight bytes of cull and fade answers
                // at a time; the commands and records go out with the upload.
                SpanEmit& e = spanEmits.emplace_back();
                e.cache  = &c;
                e.meshId = sp.meshId;
                e.bucket = b;
                e.first  = cp.first;
                e.count  = cp.count;
                e.vertexCount = vcount;
                e.firstVertex = vfirst;
                e.runBegin = static_cast<uint32_t>(spanRuns.size());
                e.virt = virt;
                if (virt) {
                    e.cluster.clusterAddr = vrec->clusterHeaders.address;
                    e.cluster.indexAddr = vrec->clusterIndices.address;
                    e.cluster.clusterCount = vrec->clusterCount;
                    e.cluster.lod0Triangles = vrec->clusterInputTriangles;
                    e.cluster.lod0Clusters = vrec->clusterLod0;
                    std::memcpy(e.cluster.bounds, vrec->clusterBounds, sizeof(e.cluster.bounds));
                    e.cluster.swayPad = sp.swayPad;
                    e.cluster.bucket = static_cast<uint32_t>(b);
                }
                // A view that never culled draws everything, as inView() says.
                const uint8_t* vis  = cullBits.size() >= size_t(cp.first) + cp.count ? cullBits.data() + cp.first : c.drawn.data();
                const uint8_t* draw = c.drawn.data();
                constexpr uint64_t kAllDrawn = 0x0101010101010101ull;
                uint32_t runStart = ~0u;
                const auto endRun = [&](uint32_t j) {
                    if (runStart == ~0u) return;
                    // A virtualized span's rows take no command, so they take no place among the commands either. The
                    // rest take one for the run, their records being next to each other. Under occlusion culling every
                    // row has its own, to be left out by itself.
                    spanRuns.push_back({runStart, j - runStart, virt ? 0u : bucketTotal[b]});
                    if (!virt) bucketTotal[b] += wantOcclMeta ? j - runStart : 1u;
                    runStart = ~0u;
                };
                for (uint32_t j = 0; j < cp.count;) {
                    if (j + 8u <= cp.count) {
                        uint64_t a, d;
                        std::memcpy(&a, vis + j, 8);
                        std::memcpy(&d, draw + j, 8);
                        const uint64_t both = a & d;
                        if (both == 0u) {
                            endRun(j);
                            j += 8u;
                            continue;
                        }
                        if (both == kAllDrawn) {
                            if (runStart == ~0u) runStart = j;
                            j += 8u;
                            continue;
                        }
                    }
                    if ((vis[j] & draw[j]) != 0u) {
                        if (runStart == ~0u) runStart = j;
                    } else {
                        endRun(j);
                    }
                    ++j;
                }
                endRun(cp.count);
                e.runEnd = static_cast<uint32_t>(spanRuns.size());
                if (e.runEnd != e.runBegin) {
                    // Lazily, at the first drawn row, as the loop assigns them.
                    const auto [classId, stableId] = idsOf(*e0.mesh, kept);
                    tmpl.stableId = stableId;
                    tmpl.flags    = facts.matFlags | ((static_cast<uint32_t>(classId) & 0xFFu) << 8) |
                                    (virt ? uint32_t(kInstFlagClusters) : 0u);// the shade lifts the ray origins of these pixels alone
                    for (uint32_t r = e.runBegin; r < e.runEnd; ++r) stats.cachedDrawn += spanRuns[r].count;
                }
                e.tmpl = tmpl;
                return true;
            }
            const VkDrawIndirectCommand cmd{vcount, 1u, vfirst, 0u};
            for (uint32_t j = 0; j < cp.count; ++j) {
                const size_t i = size_t(cp.first) + j;
                if (!inView(i)) continue;
                const uint32_t fade = i < entryLodFade_.size() ? entryLodFade_[i] : 0u;
                if (lodFadeDrawsNone(fade) || rowPutAway(c.models[j].data())) continue;
                if (!idsValid) {
                    // Lazily, at the first drawn row, as the loop assigns them.
                    const auto [classId, stableId] = idsOf(*e0.mesh, kept);
                    tmpl.stableId = stableId;
                    tmpl.flags    = facts.matFlags | ((static_cast<uint32_t>(classId) & 0xFFu) << 8);
                    idsValid = true;
                }
                ++stats.cachedDrawn;
                DrawInfoGpu& di = draws[b].emplace_back(tmpl);
                std::memcpy(di.model, c.models[j].data(), 64);
                di.instanceCustomIndex = static_cast<uint32_t>(i);
                uint32_t flags = tmpl.flags | fade;
                if (i < meshMovedSticky_.size() && meshMovedSticky_[i] > 0u) flags |= kInstFlagMoving;
                di.flags = flags;
                cpuPos[b].push_back(bucketTotal[b]++);
                cmds[b].push_back(cmd);
                if (wantOcclMeta) occlMeta[b].push_back(c.occl[j]);
                ++globalIdx;
            }
            return true;
        };
        // Ahead of the mesh at work: what the loop reads of the drawn meshes to
        // come, asked for early. It lies in three arrays and a BlasRecord of
        // the geometry's own, a dozen cache lines a mesh, and some thousands of
        // meshes are more than the cache keeps from one frame to the next.
        const std::vector<uint32_t>& spanFirst = spanKinds_.first;
        std::vector<uint32_t>& ahead = vc.prep.visibleSpans;
        ahead.clear();
        for (uint32_t s = 0; s < spanFirst.size(); ++s) {
            const size_t end = s + 1u < spanFirst.size() ? spanFirst[s + 1u] : lastVisibleEntries_.size();
            if (end - spanFirst[s] < kSpanDrawCacheMinRows && inView(spanFirst[s])) ahead.push_back(s);
        }
        size_t aheadNext = 0, aheadMesh = 0, aheadRecord = 0;
        const auto lookAhead = [&](size_t i) {
            while (aheadNext < ahead.size() && spanFirst[ahead[aheadNext]] <= i) ++aheadNext;
            for (const size_t end = std::min(ahead.size(), aheadNext + 16u); aheadMesh < end; ++aheadMesh) {
                const EntrySpan& sp = entrySpans_[ahead[aheadMesh]];
                const size_t first = spanFirst[ahead[aheadMesh]];
                prefetch(&lastVisibleEntries_[first], &lastVisibleEntries_[first] + 1);
                if (first < prevSceneFingerprint.size()) prefetch(&prevSceneFingerprint[first].meshId, &prevSceneFingerprint[first].geomVersion);
                prefetch(&sp.mesh, &sp.count);
                prefetch(&sp.drawFacts, &sp.drawFacts + 1);
            }
            for (const size_t end = std::min(ahead.size(), aheadNext + 8u); aheadRecord < end; ++aheadRecord) {
                const DrawFacts& f = entrySpans_[ahead[aheadRecord]].drawFacts;
                if (f.epoch != drawFactsEpoch_ || !f.rec) continue;
                prefetch(&f.rec->vertex, &f.rec->prevVertex + 1);
                if (clustersOn) prefetch(&f.rec->clusterHeaders, &f.rec->clusterGeomVersion);
            }
        };
        THREEPP_CPUPROF_NAMED(profEntries, "frame.D2_entryLoop");
        for (size_t i = 0; i < lastVisibleEntries_.size(); ++i) {
            if (gpuNext < gpuPlans.size() && i == gpuPlans[gpuNext].first) {
                GpuSpanPlan& gp = gpuPlans[gpuNext];
                gp.bucketPos = bucketTotal[gp.bucket];
                bucketTotal[gp.bucket] += gp.count;
                // The id pair as the loop assigns it: lazily, and only for a
                // mesh with an entry drawn (stableIdForObject hands out the next
                // auto id, so the order must stay the entries').
                Mesh& gm = *lastVisibleEntries_[i].mesh;
                const uint16_t classId = classIdForObject(gm);
                gp.desc.stableId = gp.visible > 0u ? stableIdForObject(gm) : stableIdIfAssigned(gm);
                gp.desc.flagsBase |= (static_cast<uint32_t>(classId) & 0xFFu) << 8;
                if (gpuDrawGenCheck_) {
                    // The loop builds this span's records too, as the reference.
                    gp.expectedBase = drawGenExpected_.size();
                    for (uint32_t j = 0; j < gp.count; ++j) {
                        DrawGenExpected x;
                        x.entry  = gp.first + j;
                        x.culled = !inView(size_t(gp.first) + j) || rowPutAway(lastVisibleEntries_[size_t(gp.first) + j].worldMatrix.data());
                        drawGenExpected_.push_back(x);
                    }
                    gpuSinkEnd  = gp.first + gp.count;
                    gpuSinkPlan = gpuNext;
                    ++gpuNext;
                } else {
                    ++gpuNext;
                    i += gp.count - 1u;
                    continue;
                }
            }
            if (cacheNext < cachePlans.size() && i == cachePlans[cacheNext].first) {
                const SpanDrawPlan cp = cachePlans[cacheNext++];
                if (emitCachedSpan(cp)) {
                    memoMesh = nullptr;
                    i += cp.count - 1u;
                    continue;
                }
            }
            const bool sinkExpected = i < gpuSinkEnd;
            // The cull bit first: in a forest most entries are culled, and the
            // tests below read the entry, a cache line each. Eight of them at
            // once, up to where the next plan's span begins.
            if (!inView(i)) {
                size_t end = std::min(cullBits.size(), lastVisibleEntries_.size());
                if (gpuNext < gpuPlans.size()) end = std::min<size_t>(end, gpuPlans[gpuNext].first);
                if (cacheNext < cachePlans.size()) end = std::min<size_t>(end, cachePlans[cacheNext].first);
                for (; i + 8u < end; i += 8u) {
                    uint64_t eight;
                    std::memcpy(&eight, cullBits.data() + i + 1u, 8);
                    if (eight != 0u) break;
                }
                continue;
            }
            // An instance its LOD fade draws with no pixel at all (a far
            // impostor's near side) gets no record; the GPU-written spans keep
            // theirs, so check mode's reference keeps it too.
            if (!sinkExpected && i < entryLodFade_.size() && lodFadeDrawsNone(entryLodFade_[i])) continue;
            const auto& en = lastVisibleEntries_[i];
            if (en.isOverlay)  continue;
            if (!sinkExpected && en.isInstanced && rowPutAway(en.worldMatrix.data())) continue;
            // Sensor-only surfaces rasterize into the secondary views that ASK
            // (setViewSensorSurfaces — a depth sensor's G-buffer) and never
            // into the primary, whose picture of the same scan is the splat
            // rasterizer's. Per view, because an RGB camera preview and an
            // editor viewport pane are secondary views too and must not show
            // the bake shell. Scene opt-in off ⇒ no view draws it.
            if (en.sensorOnly && !(sensorOnlySurfaces_ && vc.secondary && vc.sensorSurfaces)) continue;
            if (en.mesh != memoMesh) {
                memoMesh     = en.mesh;
                memoIdsValid = false;
                lookAhead(i);
                while (factsSpan + 1u < spanFirst.size() && spanFirst[factsSpan + 1u] <= i) ++factsSpan;
                EntrySpan* span = factsSpan < entrySpans_.size() ? &entrySpans_[factsSpan] : nullptr;
                if (span && (span->mesh != en.mesh || i < span->first || i >= size_t(span->first) + span->count)) span = nullptr;
                const DrawFacts& f = factsOf(en, i, span, memoKept);
                memoRec         = f.rec;
                memoCluster     = clustersOn ? clusterRecordFor(en, f) : nullptr;
                memoMatFlags    = f.matFlags;
                memoVtxColor    = f.vtxColor;
                memoPolyOff     = f.polyOff;
                memoBoundsValid = f.boundsValid;
                std::copy(f.center, f.center + 3, memoCenter);
                std::copy(f.half, f.half + 3, memoHalf);
                // A swaying mesh, always an instanced one, leans past its box
                // (the occlusion cull's boxes) and past its clusters' spheres.
                memoSwayPad = en.isInstanced ? swayPadOf(*en.mesh) : 0.f;
                if (memoSwayPad > 0.f)
                    for (float& h : memoHalf) h += memoSwayPad;
                memoDrawStart   = f.drawStart;
                memoDrawCount   = f.drawCount;
                if (memoCluster && !drawsWholeRange(*memoCluster, memoDrawStart, memoDrawCount)) memoCluster = nullptr;
                memoWantCull    = f.wantCull;
                memoIsDecal     = f.isDecal;
                memoHoles       = f.holes;
            }
            const BlasRecord* rec = memoRec;
            if (!rec || rec->vertex.handle == VK_NULL_HANDLE) continue;

            const bool indexed = rec->index.handle != VK_NULL_HANDLE;
            uint32_t vcount = indexed ? rec->indexCount : rec->vertexCount;
            // BufferGeometry::drawRange, the same clamp shape as the overlay
            // path and GLRenderer: elements are indices when indexed, vertices
            // otherwise.
            const uint32_t vfirst = std::min(memoDrawStart, vcount);
            vcount = vulkan::impl::wholeTriangles(std::min(vcount - vfirst, memoDrawCount));
            if (vcount == 0u) continue;

            const VkCullModeFlags wantCull = memoWantCull;
            // Blend decals (alphaCutoff == -2 sentinel from materialFromMesh)
            // go to bucket [3]: drawn last, with the albedo-blend pipeline.
            // The deferred shade reads the blended albedo attachment.
            const int b = bucketOf(wantCull, memoIsDecal, memoHoles);

            DrawInfoGpu di{};
            std::memcpy(di.model, en.worldMatrix.data(), 64);
            di.posAddr     = rec->vertex.address;
            di.nrmAddr     = rec->normal.address;
            di.uvAddr      = (rec->uv.handle != VK_NULL_HANDLE) ? rec->uv.address : 0ull;
            di.uv2Addr     = (rec->uv2.handle != VK_NULL_HANDLE) ? rec->uv2.address : 0ull;
            // Warp-enabled DisplacedMesh: vertices reflow every frame as the
            // adaptive grid re-centres on the vessel, so prevVertex (indexed
            // by vertex id) can't track a stable world point and would corrupt
            // the motion vectors — point the motion-vector source at the
            // current buffer so the ocean reprojects as world-static (camera
            // parallax only, matching the foam texture). An interop record
            // whose producer declared unstable vertex correspondence
            // (interopWorldStatic — marching-cubes soups) is the same case.
            bool warpReproject = rec->interopWorldStatic;
            if (en.isDisplaced) {
                warpReproject = static_cast<DisplacedMesh*>(en.mesh)->warp.halfRange > 0.0f &&
                                static_cast<DisplacedMesh*>(en.mesh)->lod.slots == 0u;
            }
            di.prevPosAddr = (rec->prevVertex.handle != VK_NULL_HANDLE && !warpReproject)
                                     ? rec->prevVertex.address
                                     : rec->vertex.address;
            di.indexAddr   = indexed ? rec->index.address : 0ull;
            // Per-vertex color: only when the material opts in (vertexColors)
            // and the geometry uploaded a color buffer — matches the
            // GeometryDesc's kGeomFlagVertexColor. gbuffer.frag multiplies albedo
            // by the interpolated value.
            di.colorAddr = (rec->color.handle != VK_NULL_HANDLE && memoVtxColor)
                                   ? rec->color.address
                                   : 0ull;
            di.instanceCustomIndex = static_cast<uint32_t>(i);
            // Per-instance flag word — canonical bit layout in
            // vulkan_shared.h (kInstFlag*); shaders read it back from the
            // gbuffer IDs .z via the instance_flags.glsl accessors. The
            // material-derived bits come from the per-run memo above.
            uint32_t flags = memoMatFlags;
            if (en.isDisplaced) flags |= kInstFlagWater;
            if (en.isSkinned)   flags |= kInstFlagSkinned;
            // PERSISTENT DEFORMER: a PhysX soft body deforms EVERY frame, so
            // the GI temporal cap in deferred_shade.comp must not chase its
            // oscillating per-pixel motion magnitude (visible pumping on the
            // wobble). The shader pins a constant history cap on this bit;
            // the TAA resolve cuts its history by how fast the surface moves.
            if (en.isTet) {
                flags |= kInstFlagDeformer;
                // Not a River's: its ripples run over a surface that stays put.
                const auto matSp = en.mesh->material();
                const auto* st   = dynamic_cast<const MeshStandardMaterial*>(matSp.get());
                if (st && st->flow > 0.f) flags |= kInstFlagTexAnim;
            }
            // MOVED-STICKY mirrored into the flag word (same countdown the
            // GeometryDesc bit-0 stamp reads; that stamp runs earlier in this
            // same frame, so the two views agree). The reproject guards ask
            // "was the surface at the PREV texel moving" — answering that via
            // geoms[prevIds.x - 1] breaks the moment the entry list renumbers
            // (tile streaming removes a parent mid-list every few frames), so
            // the prev texel carries its own moved bit instead, identity-
            // stable like the .y stable id it is compared alongside.
            if (i < meshMovedSticky_.size() && meshMovedSticky_[i] > 0u)
                flags |= kInstFlagMoving;
            // Semantic CLASS id (0..255) packed into bits 8..15 — inert to
            // every flag bit-test (they mask the low byte) and carried
            // through the MSAA resolve. Read back via outIds.z >> 8.
            if (!memoIdsValid) {
                std::tie(memoClassId, memoStableId) = idsOf(*en.mesh, memoKept);
                memoIdsValid = true;
            }
            flags |= (static_cast<uint32_t>(memoClassId) & 0xFFu) << 8;
            if (memoCluster) flags |= kInstFlagClusters;// drawn from the cluster cut: the shade lifts its ray origins
            // LOD crossfade word in the high half (vulkan_shared.h, kLodFade*).
            if (i < entryLodFade_.size()) flags |= entryLodFade_[i];
            di.flags   = flags;
            di.indexed = vulkan::impl::drawIndexedWord(indexed, vfirst);
            // STABLE per-object instance id -> outIds.y (survives visible-set
            // reordering, unlike instanceCustomIndex/.x).
            di.stableId    = memoStableId;
            di.packedAttrs = rec->packedMask | (rec->restUv ? kDrawRestUv : 0u);
            di.polygonOffset = memoPolyOff;// per-mesh, derived once in the memo
            if (sinkExpected) {
                // The reference for a GPU-written record (check mode).
                const GpuSpanPlan& gp = gpuPlans[gpuSinkPlan];
                DrawGenExpected& x = drawGenExpected_[gp.expectedBase + (i - gp.first)];
                x.draw = di;
                x.cmd  = VkDrawIndirectCommand{vcount, 1u, vfirst, 0u};
                continue;
            }
            draws[b].push_back(di);
            cpuPos[b].push_back(bucketTotal[b]++);

            VkDrawIndirectCommand cmd{};
            // A ParticleField's DrawInfo record is real — the particle pipeline
            // reads it through a push-constant index, and it is where the proxy
            // geometry's addresses, the field's world matrix, its material's
            // instanceCustomIndex and its flags live. Its BUCKET draw is not:
            // the field is drawn by recordParticleFieldDraws from its own
            // indirect buffer, whose instanceCount the device writes. A zero
            // vertexCount is what makes the bucket's vkCmdDrawIndirect step
            // over the record for free, WITHOUT perturbing the one-instance
            // contract every other record in this array carries.
            cmd.vertexCount   = (en.isParticleField || memoCluster) ? 0u : vcount;
            cmd.instanceCount = 1u;
            // drawRange start rides through firstVertex: the pull-fetch VS
            // consumes gl_VertexIndex, which vkCmdDrawIndirect offsets by this
            // — indexing further into the index buffer (indexed) or the vertex
            // buffer (soup), exactly GL's drawRange semantics.
            cmd.firstVertex   = vfirst;
            cmd.firstInstance = 0u;// patched below to the final-position index
            cmds[b].push_back(cmd);
            if (memoCluster) clusterSlots.push_back({memoCluster, b, static_cast<uint32_t>(draws[b].size() - 1u), memoSwayPad});
            if (en.isParticleField) {
                pfSlots.push_back({static_cast<const ParticleField*>(en.mesh), b, cpuPos[b].back(),
                                   static_cast<uint32_t>(draws[b].size() - 1u), wantCull});
            }

            if (wantOcclMeta) {
                // Same rules as cullEntriesAgainstFrustum: deformers'
                // cached local AABB is stale per frame → always draw;
                // missing bounds → always draw. Grass is the exception —
                // its swayed extent has a tight provable bound (rest AABB
                // dilated by windStrength; grass_wind.comp keeps
                // bend ≤ 0.85·windStrength), so it does NOT get the always-
                // draw bit and can be occlusion-culled behind terrain like a
                // static mesh, using that same dilated box.
                vulkan::OcclusionCull::CullMeta cm{};
                // Per-INSTANCE visibility bit (per-mesh base + instanceIndex)
                // — NOT di.stableId, which is per-object and made phase 1
                // all-or-nothing for InstancedMesh (see occlCullBitFor). A
                // plain mesh's one bit never changes, and is kept.
                if (memoKept && !en.isInstanced) {
                    if (!memoKept->occlBitKnown) {
                        memoKept->occlBit      = occlCullBitFor(en);
                        memoKept->occlBitKnown = true;
                    }
                    cm.cullBit = memoKept->occlBit;
                } else {
                    cm.cullBit = occlCullBitFor(en);
                }
                // ParticleField: always draw. The occlusion path copies draw
                // records with instanceCount zeroed and never compacts them
                // ("records never move"), and a field's CPU-side world AABB is
                // not merely stale but unknowable — the positions are on the
                // device. Same escape the deformers take.
                // isVertexInterop for the ParticleField reason, one step further:
                // a foreign CUDA producer owns the positions, so the memoized
                // object-space box below describes the host array, which under
                // interop is not a conservative bound on anything. Always draw.
                bool always = en.isSkinned || en.isDisplaced ||
                              en.isMorphed || en.isTet || en.isParticleField ||
                              en.isVertexInterop;
                if (en.isGrass) {
                    Box3 worldAabb;
                    if (!grassSwayWorldAabb(en, worldAabb)) {
                        always = true;
                        cm.flags = 1u;
                    } else {
                        cm.aabbMin[0] = worldAabb.min().x;
                        cm.aabbMin[1] = worldAabb.min().y;
                        cm.aabbMin[2] = worldAabb.min().z;
                        cm.aabbMax[0] = worldAabb.max().x;
                        cm.aabbMax[1] = worldAabb.max().y;
                        cm.aabbMax[2] = worldAabb.max().z;
                    }
                } else if (!always && memoBoundsValid) {
                    // Arvo transform of the memoized object-space box: exactly
                    // the AABB of the 8 transformed corners (world matrices
                    // are affine), without the per-corner perspective divides
                    // Box3::applyMatrix4 pays.
                    const float* M = en.worldMatrix.data();
                    const float cx = M[0]*memoCenter[0] + M[4]*memoCenter[1] + M[8]*memoCenter[2] + M[12];
                    const float cy = M[1]*memoCenter[0] + M[5]*memoCenter[1] + M[9]*memoCenter[2] + M[13];
                    const float cz = M[2]*memoCenter[0] + M[6]*memoCenter[1] + M[10]*memoCenter[2] + M[14];
                    const float hx = std::abs(M[0])*memoHalf[0] + std::abs(M[4])*memoHalf[1] + std::abs(M[8])*memoHalf[2];
                    const float hy = std::abs(M[1])*memoHalf[0] + std::abs(M[5])*memoHalf[1] + std::abs(M[9])*memoHalf[2];
                    const float hz = std::abs(M[2])*memoHalf[0] + std::abs(M[6])*memoHalf[1] + std::abs(M[10])*memoHalf[2];
                    cm.aabbMin[0] = cx - hx; cm.aabbMin[1] = cy - hy; cm.aabbMin[2] = cz - hz;
                    cm.aabbMax[0] = cx + hx; cm.aabbMax[1] = cy + hy; cm.aabbMax[2] = cz + hz;
                } else {
                    always = true;
                }
                cm.flags = always ? 1u : 0u;
                occlMeta[b].push_back(cm);
            }
            ++globalIdx;
        }
        profEntries.stop();
        // A view preparing beside the others met an object the stable-id
        // table has no number for yet (stableIdForObject): this slot's
        // buffers and the skip cache are left as they are, and the frame
        // thread builds the view again, in view order, where the number is
        // handed out.
        if (vc.prepIdMiss) return;
        // Every record, the reserved GPU ranges included.
        globalIdx = 0;
        for (const uint32_t n : bucketTotal) globalIdx += n;

        out.indirectTotalDraws = globalIdx;
        uint64_t vertices = 0;
        for (const auto& group : cmds)
            for (const auto& cmd : group) vertices += cmd.vertexCount;
        for (const SpanEmit& e : spanEmits)
            for (uint32_t r = e.runBegin; !e.virt && r < e.runEnd; ++r) vertices += uint64_t(e.vertexCount) * spanRuns[r].count;
        for (const auto& gp : gpuPlans) vertices += uint64_t(gp.desc.vertexCount) * gp.visible;
        vc.commandTriangles = vertices / 3u;
        // Publish only from the primary's build: a secondary reruns this
        // function later in the same frame (wantOcclMeta forced false above)
        // and must not stomp the flag the primary's frame body branched on.
        const bool occlThisBuild = wantOcclMeta && globalIdx > 0u;
        if (!vc.secondary) occlActiveThisFrame_ = occlThisBuild;
        if (!vc.secondary) {
            drawStats_.entries += lastVisibleEntries_.size();
            drawStats_.spans += entrySpans_.size();
            drawStats_.cachedSpans += cachePlans.size();
            for (const auto& cp : cachePlans) drawStats_.cachedRows += cp.count;
            drawStats_.drawCommands += globalIdx;
            drawStats_.triangles += vc.commandTriangles;
            drawStatsTick();
        }
        // Records that draw cluster hierarchies exist, and must be written, with no command at all.
        bool virtWork = !clusterSlots.empty();
        for (const SpanEmit& e : spanEmits)
            if (e.virt && e.runBegin != e.runEnd) {
                virtWork = true;
                break;
            }
        if (globalIdx == 0u && !virtWork) {
            // Nothing visible: cache the (all-zero) outputs so identical
            // frames skip even the entry walk.
            vc.cachedIndirectGroups = out.indirectGroups;
            vc.cachedIndirectTotal  = 0u;
            vc.cachedOcclActive     = false;
            vc.cachedClusterRuns.clear();
            if (!vc.secondary) vgeoRunsLastFrame_ = 0;
            vc.cachedIndirectSig       = buildSig;
            vc.indirectBuiltSig[frame] = buildSig;
            return;
        }
        // Build done; everything below is bytes-to-the-device (plus the
        // firstInstance patch loop, which is O(draws) CPU work living inside what
        // reads as a pure memcpy region).
        profD.stop();
        THREEPP_CPUPROF("frame.F_uploadDrawInfo");

        // Every cached span a place among the slot's kept records (the spans
        // gone a while first let go of theirs). With the spans at the front,
        // the frame's other records follow them; without any, a record and its
        // command share an index and the whole buffer is rewritten.
        SpanRecordPool& pool = vc.spanRecords[frame];
        if (!spanRecords) {
            if (pool.end != 0u) pool = {};
        } else {
            if ((++pool.builds & 255u) == 0u) {
                for (auto it = pool.spans.begin(); it != pool.spans.end();) {
                    if (sceneBuildSerial_ - it->second.lastUsed > 256u) {
                        pool.live -= it->second.capacity;
                        it = pool.spans.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            if (pool.end > pool.live * 2u + 65536u) {
                pool.spans.clear();
                pool.end = pool.live = 0u;
            }
            for (SpanEmit& e : spanEmits) {
                auto [it, fresh] = pool.spans.try_emplace(e.meshId);
                SpanRecordSlot& s = it->second;
                if (e.count > s.capacity) {
                    const uint32_t cap = fresh ? e.count : e.count + e.count / 2u;
                    pool.live += cap - s.capacity;
                    s.base = pool.end;
                    s.capacity = cap;
                    s.count = 0u;
                    pool.end += cap;
                }
                s.lastUsed = sceneBuildSerial_;
                e.slot = &s;
            }
        }
        const uint32_t cpuBase = spanRecords ? pool.end : 0u;// where the other records start
        uint32_t recordEnd = globalIdx;
        if (spanRecords) {
            recordEnd = cpuBase;
            for (const auto& d : draws) recordEnd += static_cast<uint32_t>(d.size());
        }

        // Concatenate buckets into the per-frame device buffers.
        const VkDeviceSize drawBytes = sizeof(DrawInfoGpu) * recordEnd;
        const VkDeviceSize cmdBytes  = sizeof(VkDrawIndirectCommand) * std::max(globalIdx, 1u);
        const bool drawGrown = ensureDrawInfoCapacity(frame, drawBytes);
        ensureIndirectCmdCapacity(frame, cmdBytes);
        // A new buffer holds nothing yet.
        if (drawGrown) for (auto& [id, s] : pool.spans) s.count = 0u;

        // Occlusion culling: size the phase buffers + rewrite this fif's
        // sets if any input changed (AFTER the capacity calls above so
        // the src handle is final), then get the mapped meta destination.
        vulkan::OcclusionCull::CullMeta* occlMetaDst = nullptr;
        if (occlThisBuild) {
            vulkan::OcclusionCull::FrameInputs oin{};
            oin.srcCmds    = vc.indirectCmdBuffers[frame].handle;
            oin.rasterCam  = vc.rasterCameraUbos[frame].handle;
            oin.hizView    = occlHiz_->view();
            oin.hizSampler = occlHiz_->sampler();
            const bool metaGrown = occl_->prepareFrame(frame, globalIdx, recordEnd, occlBitDomain_, oin);
            occlMetaDst = occl_->metaPtr(frame);
            if (metaGrown) for (auto& [id, s] : pool.spans) s.occlValid = false;
        }

        void* mappedDraws = nullptr;
        check(vmaMapMemory(ctx->allocator(), vc.drawInfoBuffers[frame].alloc, &mappedDraws), "vmaMapMemory(drawInfo)");
        void* mappedCmds = nullptr;
        check(vmaMapMemory(ctx->allocator(), vc.indirectCmdBuffers[frame].alloc, &mappedCmds), "vmaMapMemory(indirectCmds)");

        uint8_t* dDst = static_cast<uint8_t*>(mappedDraws);
        uint8_t* cDst = static_cast<uint8_t*>(mappedCmds);
        uint32_t offset = 0;
        uint32_t cpuRecord = cpuBase;// the next of the other records, with spanRecords
        std::array<uint32_t, vulkan::impl::kDrawGroups> cpuRecordBase{};
        const VkCullModeFlags cullForBucket[vulkan::impl::kDrawGroups] = {
                VK_CULL_MODE_BACK_BIT, VK_CULL_MODE_FRONT_BIT, VK_CULL_MODE_NONE,
                VK_CULL_MODE_NONE,// decals: DecalGeometry wraps edges, don't cull
                VK_CULL_MODE_BACK_BIT, VK_CULL_MODE_FRONT_BIT, VK_CULL_MODE_NONE
        };
        for (int b = 0; b < vulkan::impl::kDrawGroups; ++b) {
            const uint32_t n = static_cast<uint32_t>(draws[b].size());// the CPU's records
            out.indirectGroups[b].cullMode = cullForBucket[b];
            out.indirectGroups[b].offset   = offset;
            out.indirectGroups[b].count    = bucketTotal[b];
            // Patch firstInstance now that we know each draw's final
            // position in the concatenated DrawInfo / indirect arrays.
            // Entry-order assignment up above doesn't match concat
            // order once we partition by cull mode — the VS reads
            // `draws[gl_InstanceIndex]` so the encoded index has to
            // be the FINAL position, not the bucket-order index.
            // Copied in runs: a GPU span's reserved range or a cached span's
            // commands split them (draw_gen.comp fills the first on the
            // device, the loop below the second). With kept spans the records
            // lie apart from their commands, one after the other.
            cpuRecordBase[b] = cpuRecord;
            for (uint32_t k = 0; k < n;) {
                uint32_t e = k + 1u;
                while (e < n && cpuPos[b][e] == cpuPos[b][e - 1u] + 1u) ++e;
                const uint32_t dst = offset + cpuPos[b][k];
                const uint32_t rec = spanRecords ? cpuRecord : dst;
                for (uint32_t q = k; q < e; ++q) cmds[b][q].firstInstance = rec + (q - k);
                std::memcpy(dDst + size_t(rec) * sizeof(DrawInfoGpu), draws[b].data() + k,
                            size_t(e - k) * sizeof(DrawInfoGpu));
                cpuRecord += e - k;
                std::memcpy(cDst + size_t(dst) * sizeof(VkDrawIndirectCommand), cmds[b].data() + k,
                            size_t(e - k) * sizeof(VkDrawIndirectCommand));
                if (occlMetaDst)
                    std::memcpy(occlMetaDst + rec, occlMeta[b].data() + k,
                                size_t(e - k) * sizeof(vulkan::OcclusionCull::CullMeta));
                k = e;
            }
            offset += bucketTotal[b];
        }

        // The kept spans: the rows this slot lacks, record and occlusion meta,
        // then a command per drawn row. A span with no drawn row waits: its ids
        // are only handed out at the first (see emitCachedSpan), and the stamps
        // remember what it missed.
        size_t recordsLo = size_t(cpuBase);
        size_t recordsHi = size_t(recordEnd);
        // THREEPP_VK_SPAN_RECORDS_CHECK: every kept row of a drawn span against
        // what the entries say it should be now, each frame; a stale one ends
        // the process. Reads the pool's copy of what was written.
        static const bool spanRecordsCheck = vulkan::env::flag("THREEPP_VK_SPAN_RECORDS_CHECK");
        if (spanRecordsCheck && spanRecords) {
            pool.checkRecords.resize(pool.end);
            pool.checkMeta.resize(pool.end);
        }
        for (const SpanEmit& e : spanEmits) {
            if (e.runBegin == e.runEnd) continue;
            SpanRecordSlot& s = *e.slot;
            const SpanDrawCache& c = *e.cache;
            auto* records = reinterpret_cast<DrawInfoGpu*>(dDst) + s.base;
            auto* meta    = occlMetaDst ? occlMetaDst + s.base : nullptr;
            const auto writeRow = [&](uint32_t j) {
                DrawInfoGpu r = e.tmpl;// whole, once: `records` is write-combined memory
                std::memcpy(r.model, c.models[j].data(), 64);
                r.instanceCustomIndex = e.first + j;
                r.flags = e.tmpl.flags | c.rowWords[j];
                records[j] = r;
                if (meta) meta[j] = c.occl[j];
                if (spanRecordsCheck) {
                    pool.checkRecords[s.base + j] = r;
                    if (meta) pool.checkMeta[s.base + j] = c.occl[j];
                }
            };
            DrawStats& stats = drawStatsOut();
            uint32_t written = 0u;
            const bool wholeRows = s.count != e.count || s.first != e.first || s.stamp < c.wholeStamp ||
                                   std::memcmp(&s.tmpl, &e.tmpl, sizeof(DrawInfoGpu)) != 0;
            if (wholeRows) {
                for (uint32_t j = 0; j < e.count; ++j) writeRow(j);
                written = e.count;
                ++stats.spanRecordWhole;
                s.tmpl = e.tmpl;
            } else {
                if (s.stamp != c.stamp) {
                    for (uint32_t bk = 0; bk < c.blockStamp.size(); ++bk) {
                        if (c.blockStamp[bk] <= s.stamp) continue;
                        const uint32_t j0 = bk << kSpanStampBlockShift;
                        const uint32_t j1 = std::min(e.count, j0 + kSpanStampBlock);
                        for (uint32_t j = j0; j < j1; ++j) {
                            if (c.rowStamp[j] <= s.stamp) continue;
                            writeRow(j);
                            ++written;
                        }
                    }
                }
                // Occlusion back on, or the boxes or bits made anew.
                if (meta && (!s.occlValid || s.occlStamp != c.occlStamp)) {
                    std::memcpy(meta, c.occl.data(), size_t(e.count) * sizeof(vulkan::OcclusionCull::CullMeta));
                    written = std::max(written, 1u);
                    if (spanRecordsCheck) std::copy(c.occl.begin(), c.occl.end(), pool.checkMeta.begin() + s.base);
                }
            }
            if (written != 0u) {
                stats.spanRecordRows += written;
                recordsLo = std::min(recordsLo, size_t(s.base));
                recordsHi = std::max(recordsHi, size_t(s.base) + e.count);
            }
            s.count = e.count;
            s.first = e.first;
            s.stamp = c.stamp;
            s.occlValid = meta != nullptr;// a build without it left the rows' meta behind
            s.occlStamp = c.occlStamp;
            if (spanRecordsCheck) {
                uint32_t stale = 0u;
                for (uint32_t j = 0; j < e.count; ++j) {
                    const size_t i = size_t(e.first) + j;
                    DrawInfoGpu want = e.tmpl;
                    std::memcpy(want.model, lastVisibleEntries_[i].worldMatrix.data(), 64);
                    want.instanceCustomIndex = static_cast<uint32_t>(i);
                    want.flags |= i < entryLodFade_.size() ? entryLodFade_[i] : 0u;
                    if (i < meshMovedSticky_.size() && meshMovedSticky_[i] > 0u) want.flags |= kInstFlagMoving;
                    if (std::memcmp(&want, &pool.checkRecords[s.base + j], sizeof(DrawInfoGpu)) != 0) ++stale;
                    else if (meta && std::memcmp(&pool.checkMeta[s.base + j], &c.occl[j], sizeof(c.occl[j])) != 0) ++stale;
                }
                if (stale != 0u) {
                    THREEPP_LOGF(vulkan::kLogScene, Error, "mesh %u slot %u: %u of %u rows stale", e.meshId, frame, stale, e.count);
                    std::abort();
                }
            }
            const uint32_t groupBase = out.indirectGroups[e.bucket].offset;
            for (uint32_t r = e.runBegin; r < e.runEnd; ++r) {
                const SpanRun& run = spanRuns[r];
                if (e.virt) {
                    // no command: the cluster passes draw these records
                    vulkan::impl::ClusterRunSpec spec = e.cluster;
                    spec.recordFirst = s.base + run.row;
                    spec.count = run.count;
                    out.clusterRuns.push_back(spec);
                    continue;
                }
                auto* cmd = reinterpret_cast<VkDrawIndirectCommand*>(cDst) + groupBase + run.bucketPos;
                if (!wantOcclMeta) {
                    *cmd = VkDrawIndirectCommand{e.vertexCount, run.count, e.firstVertex, s.base + run.row};
                    continue;
                }
                for (uint32_t q = 0; q < run.count; ++q)
                    cmd[q] = VkDrawIndirectCommand{e.vertexCount, 1u, e.firstVertex, s.base + run.row + q};
            }
        }

        // The GPU spans' record ranges are final too: the dispatch's input.
        if (!gpuPlans.empty()) {
            Matrix4 cvp;
            std::memcpy(cvp.elements.data(), vc.prevCullVp, 64);
            Frustum frustum;
            frustum.setFromProjectionMatrix(cvp);
            const auto& planes = frustum.planes();
            for (int k = 0; k < 6; ++k) {
                drawGenPlanes_[k * 4 + 0] = planes[k].normal.x;
                drawGenPlanes_[k * 4 + 1] = planes[k].normal.y;
                drawGenPlanes_[k * 4 + 2] = planes[k].normal.z;
                drawGenPlanes_[k * 4 + 3] = planes[k].constant;
            }
            uint32_t work = 0;
            for (auto& gp : gpuPlans) {
                gp.desc.recordBase = out.indirectGroups[gp.bucket].offset + gp.bucketPos;
                gp.desc.workBase   = work;
                work += gp.count;
                drawGenSpans_.push_back(gp.desc);
                if (gpuDrawGenCheck_) {
                    for (uint32_t j = 0; j < gp.count; ++j) {
                        DrawGenExpected& x = drawGenExpected_[gp.expectedBase + j];
                        x.record = gp.desc.recordBase + j;
                        // A culled instance the loop skips: its record is the
                        // span's draw with nothing to draw.
                        if (x.culled) x.cmd = VkDrawIndirectCommand{0u, 1u, gp.desc.firstVertex, 0u};
                        x.cmd.firstInstance = x.record;
                    }
                }
            }
            drawGenWork_   = work;
            drawGenActive_ = true;
        }

        // Now that the bucket offsets are final, resolve each field's DrawInfo
        // index. Same reason the firstInstance patch above exists: entry order
        // is not concatenated order.
        for (const auto& s : clusterSlots) {
            const uint32_t rec = cpuRecordBase[s.bucket] + s.cpuIdx;
            const uint64_t headers = s.rec->clusterHeaders.address;
            if (!out.clusterRuns.empty()) {
                vulkan::impl::ClusterRunSpec& last = out.clusterRuns.back();// one run of consecutive records of one hierarchy
                if (last.clusterAddr == headers && last.bucket == static_cast<uint32_t>(s.bucket) &&
                    last.swayPad == s.swayPad && last.recordFirst + last.count == rec) {
                    ++last.count;
                    continue;
                }
            }
            vulkan::impl::ClusterRunSpec spec;
            spec.clusterAddr = headers;
            spec.indexAddr = s.rec->clusterIndices.address;
            spec.recordFirst = rec;
            spec.count = 1u;
            spec.clusterCount = s.rec->clusterCount;
            spec.lod0Triangles = s.rec->clusterInputTriangles;
            spec.lod0Clusters = s.rec->clusterLod0;
            std::memcpy(spec.bounds, s.rec->clusterBounds, sizeof(spec.bounds));
            spec.swayPad = s.swayPad;
            spec.bucket = static_cast<uint32_t>(s.bucket);
            out.clusterRuns.push_back(spec);
        }
        out.particleDrawSlots.reserve(pfSlots.size());
        for (const auto& s : pfSlots) {
            const uint32_t rec = spanRecords ? cpuRecordBase[s.bucket] + s.cpuIdx
                                             : out.indirectGroups[s.bucket].offset + s.pos;
            out.particleDrawSlots.push_back({s.field, rec, s.cull});
        }

        // Bucket-offset writes above land in [0, globalIdx) of the command
        // buffer and in [recordsLo, recordsHi) of the records, the kept spans'
        // unwritten rows left out where they can be; flush exactly that; the
        // occl meta rides its own persistently-mapped buffer, flushed through
        // its owner.
        flushHostWrites(ctx->allocator(), vc.drawInfoBuffers[frame].alloc, sizeof(DrawInfoGpu) * recordsLo,
                        sizeof(DrawInfoGpu) * (recordsHi - recordsLo));
        flushHostWrites(ctx->allocator(), vc.indirectCmdBuffers[frame].alloc, 0, cmdBytes);
        if (occlMetaDst)
            occl_->flushMeta(frame, static_cast<uint32_t>(recordsLo), static_cast<uint32_t>(recordsHi - recordsLo));
        vmaUnmapMemory(ctx->allocator(), vc.indirectCmdBuffers[frame].alloc);
        vmaUnmapMemory(ctx->allocator(), vc.drawInfoBuffers[frame].alloc);

        // Rewrite binding 4 if the DrawInfo buffer handle moved (grow).
        // The indirect cmd buffer is consumed by vkCmdDrawIndirect — no
        // descriptor binding needed for it.
        if (drawGrown) {
            VkDescriptorBufferInfo dbInfo{};
            dbInfo.buffer = vc.drawInfoBuffers[frame].handle;
            dbInfo.offset = 0;
            dbInfo.range  = VK_WHOLE_SIZE;
            VkWriteDescriptorSet w{};
            w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet          = vc.rasterDescSets[frame];
            w.dstBinding      = 4;
            w.descriptorCount = 1;
            w.descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo     = &dbInfo;
            vulkan::updateDescriptorSets(ctx->device(), 1, &w, 0, nullptr);
        }

        // The cull addresses 32 bits of (instance, cluster) pairs and 22 bits of runs (ClusterPass::fits). The records of
        // a frame past either have no command above and no pass that could draw them, so the frame is built again
        // without clusters, and so are the next sixty (a camera at the edge would pay this build twice every frame).
        if (clustersOn && !out.clusterRuns.empty()) {
            uint64_t work = 0;
            for (const auto& r : out.clusterRuns) work += uint64_t(r.count) * r.clusterCount;
            if (!vulkan::ClusterPass::fits(work, out.clusterRuns.size())) {
                ++vgeoCeilingFallbacks_;
                vgeoStandardUntil_ = frameSerial_ + 60u;
                if (!vgeoOverLimit_) {
                    vgeoOverLimit_ = true;
                    THREEPP_LOGF(vulkan::kLogGeometry, Warn,
                                 "virtualized geometry: %llu instance-cluster pairs in %zu runs are past what the cluster cull addresses "
                                 "(%llu pairs, %llu runs): the meshes draw from their own triangles until a frame fits",
                                 static_cast<unsigned long long>(work), out.clusterRuns.size(),
                                 static_cast<unsigned long long>(vulkan::ClusterPass::maxWork()),
                                 static_cast<unsigned long long>(vulkan::ClusterPass::maxRuns()));
                }
                // This pass has written the slot's records and commands the cluster way, so what the slot's last
                // signature stood for is gone: the build below must not take it for what the slot holds and skip
                // (the retry frame after the sixty is such a case). A real signature is never zero, its first word
                // carries drawInputsVersion_, which starts at 1.
                vc.indirectBuiltSig[frame] = {};
                buildIndirectDrawData(frame);// clustersOn is false for it
                return;
            }
            vgeoOverLimit_ = false;
        }

        // Publish the skip cache for this view + FIF slot.
        vc.cachedIndirectGroups = out.indirectGroups;
        vc.cachedIndirectTotal  = out.indirectTotalDraws;
        vc.cachedOcclActive     = occlThisBuild;
        vc.cachedClusterRuns    = out.clusterRuns;
        if (!vc.secondary) vgeoRunsLastFrame_ = out.clusterRuns.size();
        vc.cachedIndirectSig       = buildSig;
        vc.indirectBuiltSig[frame] = buildSig;
    }

    // Begin the raster G-buffer render pass and ship the prebuilt
    // indirect-draw groups, one vkCmdDrawIndirect each (kDrawGroups; the
    // blend decals on the albedo-blend pipeline). Replaces the prior per-mesh draw loop —
    // see buildIndirectDrawData above for how the GPU buffers are
    // populated.
    void VulkanRenderer::Impl::recordRasterGbufPass(VkCommandBuffer cb, uint32_t frame) {
        const auto& g = view().rasterGbufs[frame];
        // MSAA path: rasterize into the MS framebuffer/render pass/
        // pipelines (RasterGbufImages::*MS + rasterGbufRenderPassMS);
        // the single-sample framebuffer/pipelines below stay exactly
        // what they were pre-MSAA — gbuf_resolve.comp (dispatched right
        // after this, see recordGbufferMsaaResolve) fills the single-sample
        // images every downstream consumer keeps reading unchanged.
        const bool useMsaa = gbufMsaaSamples_ > 1 && g.framebufferMS != VK_NULL_HANDLE;
        RasterPart all;
        all.commands = all.last[0] = view().indirectCmdBuffers[frame].handle;
        recordRasterGbufPassInternal(cb, frame,
                                     useMsaa ? rasterGbufRenderPassMS : rasterGbufRenderPass,
                                     useMsaa ? g.framebufferMS : g.framebuffer,
                                     useMsaa, all);
    }

    // Shared body: `renderPass` must be COMPATIBLE with the pipelines'
    // creation pass (the occlusion-culling load/store variants are), and
    // `part`'s buffers supply the VkDrawIndirectCommand records the
    // bucket groups index into (the two-phase path swaps in the compute-
    // written phase buffers; offsets/counts are identical by design).
    void VulkanRenderer::Impl::recordRasterGbufPassInternal(VkCommandBuffer cb, uint32_t frame,
                                      VkRenderPass renderPass, VkFramebuffer fb,
                                      bool useMsaa, const RasterPart& part) {
        const auto& g = view().rasterGbufs[frame];
        if (fb == VK_NULL_HANDLE) return;// not initialized

        VkClearValue clears[6]{};
        clears[0].color = {{0.f, 0.f, 0.f, 0.f}};   // normal — sky/miss as zero
        clears[1].color = {{0.f, 0.f, 0.f, 0.f}};   // motion
        clears[2].color.uint32[0] = 0u;             // instanceID — 0 reserved as sky
        clears[2].color.uint32[1] = 0u;
        clears[2].color.uint32[2] = 0u;
        clears[2].color.uint32[3] = 0u;
        clears[3].color = {{0.f, 0.f, 0.f, 0.f}};   // uv — sky has no UV
        clears[4].color = {{0.f, 0.f, 0.f, 0.f}};   // albedo+metalness — sky as zero
        clears[5].depthStencil = {0.f, 0u};// reverse-Z: clear depth to 0 (far)

        VkRenderPassBeginInfo rpbi{};
        rpbi.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass      = renderPass;
        rpbi.framebuffer     = fb;
        rpbi.renderArea.offset = {0, 0};
        rpbi.renderArea.extent = {g.width, g.height};
        // LOAD-variant passes ignore the clear values but the count must
        // still cover every CLEAR attachment — harmless to always pass.
        rpbi.clearValueCount = part.clear ? 6u : 0u;
        rpbi.pClearValues    = part.clear ? clears : nullptr;
        vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        setGbufferViewport(cb);

        const bool drawClusters = part.clusters != RasterPart::None && clustersDrawThisFrame_ && clusterPass_ &&
                                  clusterPass_->active() && !view().secondary;
        if (prepOut().indirectTotalDraws == 0u && !drawClusters && !part.surfaces) {
            vkCmdEndRenderPass(cb);
            return;
        }
        const bool drawParticleFields = part.particles && !prepOut().particleDrawSlots.empty();

        const VkPipeline indirectPipe = useMsaa ? rasterGbufIndirectPipelineMS : rasterGbufIndirectPipeline;
        const VkPipeline decalPipe    = useMsaa ? rasterGbufDecalPipelineMS : rasterGbufDecalPipeline;

        if (part.surfaces)
            visibility_->recordSurfaces(cb, view().rasterDescSets[frame],
                                        clustersDrawThisFrame_ && clusterPass_ ? clusterPass_->visibleAddress() : 0u,
                                        region().renderExt);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, indirectPipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                rasterPipelineLayout, 0, 1,
                                &view().rasterDescSets[frame], 0, nullptr);

        // One vkCmdDrawIndirect per cull-mode group. Empty groups skip;
        // a typical static scene fires one (BACK_cull); transmissive
        // sets can fire two or three. cullMode flips between calls
        // via the dynamic cullMode state — far cheaper than re-doing
        // it per draw.
        recordDrawGroups(cb, part.commands, 0, vulkan::impl::kDecalGroup);
        // Virtualized geometry: one indirect draw call per cull-mode bucket over the triangle list the cluster passes wrote,
        // on the sibling pipeline whose vertex stage reads their other lists (CLUSTER_MODE). Same render pass, layout, descriptor
        // set and fragment stage as above. Before the decals: they blend over a receiver that is already in the buffers
        // (drawn after them, a decal passed the depth test against an empty buffer and was then overwritten).
        if (drawClusters)
            recordClusterDraws(cb, useMsaa ? rasterGbufClusterPipelineMS : rasterGbufClusterPipeline,
                               part.clusters == RasterPart::Second);

        // Blend decals last: albedo-blend pipeline lerps over the receivers
        // rasterized above (same layout/descriptors, no set rebind needed).
        // Before them the materials with holes of a frame drawn by triangle, on
        // the pipeline that is still bound: that frame drew nothing since.
        for (const VkBuffer c : part.last) recordDrawGroups(cb, c, vulkan::impl::kHolesGroup, vulkan::impl::kDrawGroups);
        if (prepOut().indirectGroups[vulkan::impl::kDecalGroup].count != 0u) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, decalPipe);
            for (const VkBuffer c : part.last) recordDrawGroups(cb, c, vulkan::impl::kDecalGroup, vulkan::impl::kDecalGroup + 1);
        }

        // ParticleFields last, on the sibling pipeline. Same render pass, same
        // descriptor set (already bound above), same fragment stage — only the
        // vertex stage and the source of the indirect record differ.
        if (drawParticleFields) recordParticleFieldDraws(cb, useMsaa);

        vkCmdEndRenderPass(cb);
    }

    void VulkanRenderer::Impl::setGbufferViewport(VkCommandBuffer cb) {
        // Split-screen: draw the pane region-sized at the origin (the render
        // pass still clears the whole gbuf, so outside the pane reads as sky).
        // region().renderExt == full render extent when scissorTest is off.
        const VkExtent2D gbufReg = region().renderExt;
        VkViewport viewport{};
        viewport.width    = float(gbufReg.width);
        viewport.height   = float(gbufReg.height);
        viewport.maxDepth = 1.f;
        vkCmdSetViewport(cb, 0, 1, &viewport);
        const VkRect2D scissor{{0, 0}, gbufReg};
        vkCmdSetScissor(cb, 0, 1, &scissor);
    }

    void VulkanRenderer::Impl::recordDrawGroups(VkCommandBuffer cb, VkBuffer commands, int first, int end) {
        if (commands == VK_NULL_HANDLE) return;
        constexpr VkDeviceSize cmdStride = sizeof(VkDrawIndirectCommand);
        for (int b = first; b < end; ++b) {
            const auto& g = prepOut().indirectGroups[b];
            if (g.count == 0u) continue;
            vkCmdSetCullMode(cb, g.cullMode);
            vkCmdDrawIndirect(cb, commands, static_cast<VkDeviceSize>(g.offset) * cmdStride, g.count,
                              static_cast<uint32_t>(cmdStride));
        }
    }

    bool VulkanRenderer::Impl::wantsTriangles() const {
        return (byTriangleEnv_ ? *byTriangleEnv_ != 0 : denseTriangles_) && ctx->fragmentBarycentricSupported() &&
               gbufMsaaSamples_ <= 1 && !triangleView_ && !paneActive();
    }

    // The triangles first, in one pass or, with the depth pyramid built in the middle, in two (recordGbufferRaster has the
    // ordinary way through the same steps); then, over their depth, the surfaces of the ones that were left and what the
    // visibility pass does not take. The pyramid is built without the materials with holes: they hide little.
    void VulkanRenderer::Impl::recordGbufferByTriangle(VkCommandBuffer cb) {
        const uint32_t frame         = currentFrame;
        const bool     clusters      = clustersDrawThisFrame_ && clusterPass_ && clusterPass_->active();
        const bool     clusterPhases = clusters && clusterPass_->twoPhase();
        VkBuffer       commands[2]   = {view().indirectCmdBuffers[frame].handle, VK_NULL_HANDLE};
        if (occlActiveThisFrame_) {
            occl_->recordFilter(cb, frame, prepOut().indirectTotalDraws);
            commands[0] = occl_->phase1Buffer();
            commands[1] = occl_->phase2Buffer();
        }
        const auto drawTriangles = [&](bool second) {
            visibility_->beginTriangles(cb, frame, !second);
            setGbufferViewport(cb);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, rasterPipelineLayout, 0, 1,
                                    &view().rasterDescSets[frame], 0, nullptr);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, visibility_->meshes());
            recordDrawGroups(cb, commands[second ? 1 : 0], 0, vulkan::impl::kDecalGroup);
            if (clusters && (!second || clusterPhases)) recordClusterDraws(cb, visibility_->clusters(), second);
            vkCmdEndRenderPass(cb);
        };
        drawTriangles(false);
        if (occlActiveThisFrame_ || clusterPhases) {
            occlHiz_->record(cb, frame);
            vgeoHizBuilt_           = pyramidCamera();
            vgeoHizBuiltGeneration_ = occlHiz_->generation();
            if (occlActiveThisFrame_)
                occl_->recordCullTest(cb, frame, prepOut().indirectTotalDraws, occlHiz_->mips(), renderExtent());
            if (clusterPhases) clusterPass_->recordSecond(cb, frame);
            drawTriangles(true);
        }
        RasterPart rest;
        rest.surfaces = true;
        rest.last[0]  = commands[0];
        rest.last[1]  = commands[1];
        rest.clusters = RasterPart::None;
        recordRasterGbufPassInternal(cb, frame, rasterGbufOnDepthPass, view().rasterGbufs[frame].framebuffer, false, rest);
    }

    // One vkCmdDrawIndirect per visible ParticleField. Each is a SINGLE record
    // whose instanceCount was written on the device by
    // recordParticleFieldCounts, so the number of particles never crosses the
    // PCI bus as a CPU-visible value — the entire point of the entity.
    //
    // Recorded inside the caller's render pass, with the raster descriptor set
    // already bound. The per-field push constant carries the DrawInfo index
    // (firstInstance is 0 here, because gl_InstanceIndex is the PARTICLE index)
    // plus the position / prev-position / orientation buffer addresses.
    void VulkanRenderer::Impl::recordParticleFieldDraws(VkCommandBuffer cb, bool useMsaa) {
        if (!particleFieldPass_) return;
        const VkPipeline pipe = useMsaa ? rasterGbufParticlePipelineMS : rasterGbufParticlePipeline;
        if (pipe == VK_NULL_HANDLE) return;
        const auto& states = particleFieldPass_->drawStates();
        if (states.empty()) return;

        // F4 distance LOD: the gate is a camera distance, so this view's world
        // camera position has to reach the vertex stage. The inverse of the
        // unjittered view matrix is the cheapest source of it that is certainly
        // the CURRENT view's (this function is called once per view, inside
        // that view's raster pass).
        float camPos[3]{0.f, 0.f, 0.f};
        {
            Matrix4 viewInv;
            std::memcpy(viewInv.elements.data(), view().currViewUnjit_.data(), 64);
            viewInv.invert();
            camPos[0] = static_cast<float>(viewInv.elements[12]);
            camPos[1] = static_cast<float>(viewInv.elements[13]);
            camPos[2] = static_cast<float>(viewInv.elements[14]);
        }

        bool bound = false;
        VkCullModeFlags curCull = VK_CULL_MODE_FLAG_BITS_MAX_ENUM;
        for (const auto& st : states) {
            if (st.vertexCount == 0u || st.indirect == VK_NULL_HANDLE) continue;
            // Match by identity, not by position: a field whose MeshRepr is off
            // (or whose proxy geometry has not uploaded yet) produces no
            // DrawInfo, so the two lists are not index-parallel. Fields per
            // scene are counted in ones, so the scan is free.
            const ParticleDrawSlot* slot = nullptr;
            for (const auto& s : prepOut().particleDrawSlots) {
                if (s.field == st.field) { slot = &s; break; }
            }
            if (!slot) continue;

            if (!bound) {
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                bound = true;
            }
            if (slot->cull != curCull) {
                vkCmdSetCullMode(cb, slot->cull);
                curCull = slot->cull;
            }

            const auto& cfg = st.field->config();
            ParticleFieldPC pc{};
            pc.posAddr     = st.posAddr;
            pc.prevPosAddr = st.prevPosAddr;
            pc.oriAddr     = st.oriAddr;
            pc.drawIdx     = slot->drawIdx;
            pc.wSemantic   = static_cast<uint32_t>(cfg.wSemantic);
            pc.invUniformRadius =
                    (cfg.uniformRadius > 0.f) ? (1.f / cfg.uniformRadius) : 0.f;
            {
                const auto& mr = st.field->meshRepr();
                pc.lodFar   = std::max(mr.lodFar, 0.f);
                pc.lodFade  = std::max(mr.lodFade, 0.f);
                pc.nearCull = std::max(mr.nearCull, 0.f);
            }
            pc.camPos[0] = camPos[0];
            pc.camPos[1] = camPos[1];
            pc.camPos[2] = camPos[2];
            vkCmdPushConstants(cb, rasterPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT,
                               0, sizeof(pc), &pc);
            vkCmdDrawIndirect(cb, st.indirect, 0, 1, sizeof(VkDrawIndirectCommand));
        }
    }

    // Lazily create the debug_resolve compute pipeline + descriptor set.
    void VulkanRenderer::Impl::createDebugResolvePipeline() {
        if (debugResolvePipeline_ != VK_NULL_HANDLE) return;

        // 6 bindings: normal/motion/ids/albedo (combined image samplers;
        // ids is a usampler) + the swapchain storage image + depth (a
        // depth-aspect combined image sampler, for the depth AOV).
        std::array<VkDescriptorSetLayoutBinding, 6> b{};
        for (uint32_t i = 0; i < 4; ++i) {
            b[i].binding         = i;
            b[i].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            b[i].descriptorCount = 1;
            b[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        b[4].binding         = 4;
        b[4].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        b[4].descriptorCount = 1;
        b[4].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
        b[5].binding         = 5;
        b[5].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        b[5].descriptorCount = 1;
        b[5].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo dlci{};
        dlci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dlci.bindingCount = static_cast<uint32_t>(b.size());
        dlci.pBindings    = b.data();
        check(vkCreateDescriptorSetLayout(ctx->device(), &dlci, nullptr, &debugResolveDsLayout_),
              "vkCreateDescriptorSetLayout(debug_resolve)");

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset     = 0;
        pcr.size       = sizeof(DebugResolvePC);

        VkPipelineLayoutCreateInfo plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 1;
        plci.pSetLayouts            = &debugResolveDsLayout_;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges    = &pcr;
        check(vkCreatePipelineLayout(ctx->device(), &plci, nullptr, &debugResolvePipelineLayout_),
              "vkCreatePipelineLayout(debug_resolve)");

        debugResolvePipeline_ = vulkan::createComputePipeline(ctx->device(), ctx->pipelineCache(),
                                                              debugResolvePipelineLayout_, kDebugResolveCompSpv,
                                                              sizeof(kDebugResolveCompSpv), "debug_resolve");

        // One set per frame-in-flight (see the member comment — a single
        // shared set rewritten per frame is the in-flight-update violation).
        std::array<VkDescriptorPoolSize, 2> ps{};
        ps[0].type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        ps[0].descriptorCount = 5 * kFramesInFlight;// normal/motion/ids/albedo + depth
        ps[1].type            = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        ps[1].descriptorCount = 1 * kFramesInFlight;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = kFramesInFlight;
        dpci.poolSizeCount = static_cast<uint32_t>(ps.size());
        dpci.pPoolSizes    = ps.data();
        check(vkCreateDescriptorPool(ctx->device(), &dpci, nullptr, &debugResolveDescPool_),
              "vkCreateDescriptorPool(debug_resolve)");
        std::array<VkDescriptorSetLayout, kFramesInFlight> layouts{};
        layouts.fill(debugResolveDsLayout_);
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool     = debugResolveDescPool_;
        dsai.descriptorSetCount = kFramesInFlight;
        dsai.pSetLayouts        = layouts.data();
        check(vkAllocateDescriptorSets(ctx->device(), &dsai, debugResolveDescSets_.data()),
              "vkAllocateDescriptorSets(debug_resolve)");
    }

    // Debug visualization: sample one G-buffer channel and write a
    // readable RGB image straight to the swapchain via debug_resolve.comp.
    // Replaces the old raw vkCmdBlitImage, which could only show the
    // world-normal attachment: a blit cannot bias the SIGNED motion vector
    // (it clamped to near-black) and is INVALID from the integer ids
    // attachment (R32G32B32A32_UINT) into the UNORM swapchain (the Vulkan
    // spec forbids integer<->non-integer blits). The gbuf attachments are
    // in SHADER_READ_ONLY_OPTIMAL here (the gbuffer render pass declares a
    // COMPUTE consumer dependency, same as the deferred / event-shade
    // consumers), so no gbuf barrier is needed — we only move the
    // freshly-acquired swapchain image to GENERAL for the storage write
    // and leave it there, the exact exit contract the full deferred path
    // uses so endFrame()'s shared overlay/present finalize is unchanged.
    void VulkanRenderer::Impl::addHybridDebugResolvePass(vulkan::rg::RenderGraph& graph, uint32_t imageIndex,
                                                         uint32_t frame) {
        if (hybridDebugView_ == HybridDebugView::Off) return;
        createDebugResolvePipeline();

        const auto& g = view().rasterGbufs[frame];

        // Map the public view enum to the shader's compact code. Depth is
        // not reachable from setHybridDebugView (1..4) and has no sampled
        // path here, so anything else falls through to the normal view.
        uint32_t viewCode = 1;// Normal
        switch (hybridDebugView_) {
            case HybridDebugView::Motion: viewCode = 2; break;
            case HybridDebugView::Ids:    viewCode = 3; break;
            case HybridDebugView::Albedo: viewCode = 4; break;
            case HybridDebugView::Depth:  viewCode = 5; break;
            default:                      viewCode = 1; break;
        }

        auto img = [&](VkImageView view) {
            VkDescriptorImageInfo info{};
            info.sampler     = gbufSampler_;
            info.imageView   = view;
            info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            return info;
        };
        VkDescriptorImageInfo normalInfo = img(g.normal.view);
        VkDescriptorImageInfo motionInfo = img(g.motion.view);
        VkDescriptorImageInfo idsInfo    = img(g.ids.view);
        VkDescriptorImageInfo albedoInfo = img(g.albedo.view);

        // Depth is a depth-aspect image; it rests in DEPTH_STENCIL_READ_ONLY
        // (the gbuffer render pass's depth finalLayout), not the colour
        // SHADER_READ_ONLY the img() helper uses.
        VkDescriptorImageInfo depthInfo{};
        depthInfo.sampler     = gbufSampler_;
        depthInfo.imageView   = g.depth.view;
        depthInfo.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

        VkDescriptorImageInfo outInfo{};
        outInfo.imageView   = ctx->swapchainImageViews()[imageIndex];
        outInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

        // This frame's own set: its previous use retired with the
        // inFlight[frame] fence wait at the top of the frame, so rewriting it
        // here cannot race the OTHER in-flight frame's pending command buffer
        // (which binds the other slot's set).
        VkDescriptorSet ds = debugResolveDescSets_[frame];
        std::array<VkWriteDescriptorSet, 6> w{};
        for (auto& it : w) it.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        const VkDescriptorImageInfo* imgs[4] = {&normalInfo, &motionInfo, &idsInfo, &albedoInfo};
        for (uint32_t i = 0; i < 4; ++i) {
            w[i].dstSet          = ds;
            w[i].dstBinding      = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w[i].pImageInfo      = imgs[i];
        }
        w[4].dstSet          = ds;
        w[4].dstBinding      = 4;
        w[4].descriptorCount = 1;
        w[4].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[4].pImageInfo      = &outInfo;
        w[5].dstSet          = ds;
        w[5].dstBinding      = 5;
        w[5].descriptorCount = 1;
        w[5].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[5].pImageInfo      = &depthInfo;
        vulkan::updateDescriptorSets(ctx->device(), static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);

        // The freshly-acquired swapchain image (imported UNDEFINED by
        // importSwapchain) is carried to GENERAL for the compute storage
        // write, and the graph leaves it there — the shared overlay/present
        // finalize expects exactly that. The set was written above, so its
        // reflected declaration names this frame's gbuf images.
        const VkExtent2D ext = ctx->swapchainExtent();
        DebugResolvePC pc{};
        pc.view       = viewCode;
        pc.width      = ext.width;
        pc.height     = ext.height;
        pc.gbufWidth  = g.width;
        pc.gbufHeight = g.height;
        pc.motionGain = 20.0f;// signed NDC delta is tiny; scale for visibility

        auto pass = graph.addPass("debugResolve", [this, ds, pc, ext](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, debugResolvePipeline_);
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    debugResolvePipelineLayout_, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(c, debugResolvePipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(pc), &pc);
            vkCmdDispatch(c, (ext.width + 7) / 8, (ext.height + 7) / 8, 1);
        });
        static const auto refl = vulkan::reflectSpirvBindings(kDebugResolveCompSpv,
                                                              sizeof(kDebugResolveCompSpv) / sizeof(uint32_t));
        vulkan::declareDescriptorSet(graph, pass, ds, 0, refl, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    }

}// namespace threepp
