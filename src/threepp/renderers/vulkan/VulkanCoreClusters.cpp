// Virtualized geometry on the Impl side: which geometries get a cluster hierarchy, building and uploading it, and
// handing the primary view's G-buffer pass the runs of records that draw from one. The passes themselves are
// ClusterPass.cpp's, the hierarchy utils/ClusterBuilder.cpp's.
#include "VulkanCoreImpl.hpp"

#include "VulkanCpuPhaseProf.hpp"

#include "threepp/core/AttributeView.hpp"
#include "threepp/utils/ClusterBuilder.hpp"

#include <array>
#include <future>

namespace threepp {

    namespace {
        // A geometry's host arrays as the builder wants them, copied on the render thread (the geometry may change
        // while the worker runs); the worker's lambda owns it.
        struct HierarchySnapshot {
            std::vector<float> pos, nrm, uv, col, detail;
            std::vector<uint32_t> idx;
            size_t colStride = 3;
        };
        constexpr size_t kMaxHierarchyJobs = 2;  // snapshots and builds in flight at once
        constexpr uint32_t kMinClusterTriangles = 256;
        // A geometry edited within this many frames gets no hierarchy yet: a surface rewritten every frame (a
        // marching-cubes liquid, cloth) would build one per edit and throw each away as it landed.
        constexpr uint64_t kSettleFrames = 30;
        // Clusters in view and wanted from which the G-buffer is drawn in two phases (ClusterPass). The depth pyramid and the
        // second pass take 0.05 ms at 1080p, and 1 000 hidden clusters not drawn give back about 0.013 (RTX 5080): below this
        // the frame would have to hide half of them to come out even.
        constexpr uint64_t kTwoPhaseClusters = 8192;
        // Triangles in view for every pixel of the picture from which the G-buffer is drawn by way of the triangle each pixel
        // shows (VisibilityPass). Its second pass costs 0.09 ms at 1286x724 whatever there is to see (RTX 5080). Views of a
        // range with 0.35 to 0.7 triangles a pixel gave back three times that and more, a wood with ten of them 1.6 ms; a sea,
        // where little is drawn over and all of it is one plain surface, came out even at 0.9.
        constexpr double kDenseTriangles = 0.25;
        // A build that went stale doubles the wait, up to 2^5 times.
        constexpr uint8_t kMaxStale = 5;

        // A hierarchy that landed stale, or was dropped because its record went: the geometry was edited while it was
        // built, so the next build waits twice as long as the last did.
        void noteStaleBuild(vulkan::impl::BlasRecord& rec, uint64_t frame) {
            rec.clusterStale = std::min<uint8_t>(static_cast<uint8_t>(rec.clusterStale + 1u), kMaxStale);
            rec.clusterNotBefore = frame + (kSettleFrames << rec.clusterStale);
        }
    }// namespace

    const VulkanRenderer::Impl::BlasRecord* VulkanRenderer::Impl::clusterRecordFor(const MeshEntry& e, const DrawFacts& facts) const {
        if (e.isOverlay || e.isParticle || e.sensorOnly || e.isParticleField || e.isVertexInterop || e.isSkinned ||
            e.isDisplaced || e.isGrass || e.isMorphed || e.isTet || e.isDisplacementMapped || e.camAttached)
            return nullptr;
        const BlasRecord* rec = facts.rec;
        if (rec && rec->clusterState == 2 && rec->clusterGeomVersion != rec->geomVersion) vgeoStaleSeen_ = true;
        if (!rec || rec->clusterState != 2 || rec->clusterGeomVersion != rec->geomVersion ||
            rec->vertex.handle == VK_NULL_HANDLE || rec->clusterHeaders.handle == VK_NULL_HANDLE)
            return nullptr;
        return facts.clusterMat ? rec : nullptr;
    }

    void VulkanRenderer::Impl::uncountHierarchy(BlasRecord& rec) {
        if (rec.clusterState != 2) return;
        vgeoTotals_.hierarchyBytes -= std::min<uint64_t>(vgeoTotals_.hierarchyBytes, rec.clusterBytes);
        vgeoTotals_.trianglesIndexed -= std::min<uint64_t>(vgeoTotals_.trianglesIndexed, rec.clusterInputTriangles);
        if (vgeoReady_ > 0) --vgeoReady_;
        rec.clusterBytes = 0;
        rec.clusterCount = rec.clusterLod0 = rec.clusterTriangles = rec.clusterInputTriangles = 0;
        rec.clusterState = 0;
    }

    void VulkanRenderer::Impl::pumpCacheWrites() {
        using namespace std::chrono_literals;
        if (vgeoWriter_.valid() && vgeoWriter_.wait_for(0s) == std::future_status::ready) {
            try {
                vgeoWriter_.get();
            } catch (...) {
            }
        }
        // the directory in use is trimmed once, when it is first used
        if (!vgeoCacheDir_.empty() && vgeoCacheDir_ != vgeoTrimmedDir_) {
            vgeoTrimmedDir_ = vgeoCacheDir_;
            vgeoWriteQueue_.push_back({vgeoCacheDir_, 0u, nullptr});
        }
        if (!vgeoWriter_.valid() && !vgeoWriteQueue_.empty()) {
            vgeoWriter_ = std::async(std::launch::async, [batch = std::move(vgeoWriteQueue_), limit = vgeoCacheLimitBytes_]() {
                for (const VgeoWrite& w : batch) {
                    try {
                        if (w.h) cluster::store(w.dir, w.key, *w.h);
                        cluster::trimCache(w.dir, limit, w.key);
                    } catch (...) {
                        // a cache that cannot be written is only a cache
                    }
                }
            });
            vgeoWriteQueue_.clear();
        }
    }

    void VulkanRenderer::Impl::pumpVirtualization() {
        if (!vgeoEnabled_ || !ctx || !ctx->drawIndirectCountSupported()) return;
        using namespace std::chrono_literals;

        pumpCacheWrites();
        if (vgeoStaleSeen_) {
            vgeoStaleSeen_ = false;
            vgeoRescan_ = true;
        }

        // 1. hierarchies that finished: upload them (a few a frame at most: an upload is a copy of tens of MB)
        for (size_t i = 0; i < vgeoJobs_.size();) {
            if (vgeoJobs_[i].result.wait_for(0s) != std::future_status::ready) {
                ++i;
                continue;
            }
            VgeoJob job = std::move(vgeoJobs_[i]);
            vgeoJobs_.erase(vgeoJobs_.begin() + static_cast<std::ptrdiff_t>(i));
            try {
                VgeoBuilt built = job.result.get();
                vgeoTotals_.buildSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - job.started).count();
                if (built.fromCache) ++vgeoTotals_.cacheHits;
                landHierarchy(job, std::move(built.h), built.key);
            } catch (const std::exception& ex) {
                THREEPP_LOGF(vulkan::kLogGeometry, Warn, "a cluster hierarchy could not be built: %s", ex.what());
                ++vgeoTotals_.failed;
                auto it = blasCache.find(job.key);
                if (it != blasCache.end() && it->second->serial == job.recSerial) {
                    // landHierarchy can throw once it has marked the record ready (the pass's constructor)
                    BlasRecord& rec = *it->second;
                    uncountHierarchy(rec);
                    retire(std::move(rec.clusterHeaders));
                    retire(std::move(rec.clusterIndices));
                    rec.clusterState = 3;
                }
            }
            vgeoRescan_ = true;
        }

        // 2. geometry that needs one
        const bool retryDue = vgeoRetryFrame_ != 0 && frameSerial_ >= vgeoRetryFrame_;
        if (!vgeoRescan_ && vgeoScanSpansVersion_ == spansVersion_ && !retryDue) return;
        vgeoRescan_ = false;
        vgeoScanSpansVersion_ = spansVersion_;
        vgeoRetryFrame_ = 0;
        if (entrySpans_.empty()) return;
        for (const EntrySpan& sp : entrySpans_) {
            if (sp.isFree || sp.hidden || sp.count == 0u || !sp.mesh || sp.first >= lastVisibleEntries_.size()) continue;
            const MeshEntry& e0 = lastVisibleEntries_[sp.first];
            if (e0.isOverlay || e0.isParticle || e0.sensorOnly || e0.isParticleField || e0.isVertexInterop || e0.isSkinned ||
                e0.isDisplaced || e0.isGrass || e0.isMorphed || e0.isTet || e0.isDisplacementMapped || e0.camAttached)
                continue;
            BlasRecord* rec = const_cast<BlasRecord*>(resolveBlasForEntry(e0));
            if (!rec || rec->vertex.handle == VK_NULL_HANDLE || rec->interop) {
                THREEPP_LOGF(vulkan::kLogGeometry, Debug, "cluster scan: mesh %u has no static record (%p)", e0.mesh->id, static_cast<const void*>(rec));
                continue;
            }
            // a geometry edited since its hierarchy was built: the hierarchy no longer describes it
            if (rec->clusterState == 2 && rec->clusterGeomVersion != rec->geomVersion) {
                uncountHierarchy(*rec);
                retire(std::move(rec->clusterHeaders));
                retire(std::move(rec->clusterIndices));
                ++drawInputsVersion_;
            }
            if (rec->clusterState != 0) continue;
            // No cluster draw takes a mesh with an alpha-tested, blended or transmissive material: a geometry whose
            // meshes all have one gets no hierarchy, and a mesh of it with an opaque material (a span of its own) starts
            // one. Placed after the retire above, which clusterRecordFor's stale mark is there to reach.
            if (sp.first < geomDescsCached_.size() && !clusterMaterial(entryMat(sp.first))) continue;

            const uint64_t triangles = (rec->index.handle != VK_NULL_HANDLE ? rec->indexCount : rec->vertexCount) / 3u;
            if (triangles < kMinClusterTriangles || triangles * std::max<uint64_t>(1u, sp.count) < vgeoMinTriangles_) {
                THREEPP_LOGF(vulkan::kLogGeometry, Debug, "cluster scan: mesh %u too small (%llu triangles x %u)", e0.mesh->id,
                             static_cast<unsigned long long>(triangles), sp.count);
                continue;
            }
            // A geometry that is being edited, or just was, or whose last build went stale, gets no hierarchy yet: it
            // would be out of date before it landed (a mesh rewritten every frame never has one). The scan comes back
            // when it has been quiet for long enough.
            const uint64_t quietAt = std::max<uint64_t>(rec->clusterNotBefore,
                                                        rec->lastDirtyFrame != 0 ? rec->lastDirtyFrame + kSettleFrames : 0);
            if (frameSerial_ < quietAt) {
                if (vgeoRetryFrame_ == 0 || quietAt < vgeoRetryFrame_) vgeoRetryFrame_ = quietAt;
                THREEPP_LOGF(vulkan::kLogGeometry, Debug, "cluster scan: mesh %u was edited, waiting until frame %llu", e0.mesh->id,
                             static_cast<unsigned long long>(quietAt));
                continue;
            }
            if (vgeoJobs_.size() >= kMaxHierarchyJobs) {
                vgeoRescan_ = true;// the rest next frame
                break;
            }

            const auto geom = e0.mesh->geometry();
            if (!geom) continue;
            // the whole geometry, as the standard draw reads it (a drawRange that stops short of the end, or starts
            // after the first element, draws a part)
            const auto& dr = geom->drawRange;
            const uint64_t elements = rec->index.handle != VK_NULL_HANDLE ? rec->indexCount : rec->vertexCount;
            if (dr.start != 0 || dr.count < 0 || static_cast<uint64_t>(dr.count) < elements) {
                rec->clusterState = 3;// a part of the geometry: not worth a hierarchy
                THREEPP_LOGF(vulkan::kLogGeometry, Debug, "cluster scan: mesh %u draws a range (%d + %d)", e0.mesh->id, dr.start, dr.count);
                continue;
            }
            const auto* posAttr = geom->getAttribute<float>("position");
            if (!posAttr || posAttr->count() < 3) {
                rec->clusterState = 3;
                continue;
            }

            auto snap = std::make_shared<HierarchySnapshot>();
            snap->pos.assign(posAttr->array().begin(), posAttr->array().end());
            const size_t V = snap->pos.size() / 3;
            if (FloatAttributeView n{geom->getAttribute("normal")}; n && n.size() == V * 3) snap->nrm.assign(n.data(), n.data() + n.size());
            if (FloatAttributeView t{geom->getAttribute("uv")}; t && t.size() == V * 2) snap->uv.assign(t.data(), t.data() + t.size());
            if (FloatAttributeView c{geom->getAttribute("color")}; c && c.count() == static_cast<int>(V) && (c.size() == V * 3 || c.size() == V * 4)) {
                snap->col.assign(c.data(), c.data() + c.size());
                snap->colStride = c.size() / V;
            }
            if (FloatAttributeView d{geom->getAttribute("detail")}; d && d.size() == V) snap->detail.assign(d.data(), d.data() + d.size());
            if (const auto* idx = geom->getIndex()) snap->idx.assign(idx->array().begin(), idx->array().end());

            const cluster::Params params;// simplified levels (Params::simplify = false, level 0 alone, is the builder's tests')

            VgeoJob job;
            job.key = geom.get();
            job.live = geom;
            job.recSerial = rec->serial;
            job.geomVersion = rec->geomVersion;
            job.cacheDir = vgeoCacheDir_;
            job.started = std::chrono::steady_clock::now();
            job.result = std::async(std::launch::async, [snap, params, dir = vgeoCacheDir_]() {
                cluster::Input in;
                in.positions = snap->pos.data();
                in.vertexCount = snap->pos.size() / 3;
                in.positionStride = 3;
                if (!snap->nrm.empty()) in.normals = snap->nrm.data();
                if (!snap->uv.empty()) in.uvs = snap->uv.data();
                if (!snap->col.empty()) {
                    in.colors = snap->col.data();
                    in.colorStride = snap->colStride;
                }
                if (!snap->detail.empty()) in.detail = snap->detail.data();
                if (!snap->idx.empty()) {
                    in.indices = snap->idx.data();
                    in.indexCount = snap->idx.size();
                }
                VgeoBuilt out;
                uint64_t key = 0;
                if (!dir.empty()) {
                    key = cluster::contentHash(in, params);
                    // a file that does not index this geometry's vertices (the key says it does) is a miss
                    if (cluster::load(dir, key, out.h) && cluster::indicesWithin(out.h, in.vertexCount)) {
                        out.fromCache = true;
                        return out;
                    }
                }
                out.h = cluster::build(in, params);
                out.key = key;// written to the cache once it has landed (landHierarchy): a build that went stale leaves nothing
                return out;
            });
            rec->clusterState = 1;
            THREEPP_LOGF(vulkan::kLogGeometry, Debug, "cluster hierarchy: building %llu triangles x %u instances",
                         static_cast<unsigned long long>(triangles), sp.count);
            vgeoJobs_.push_back(std::move(job));
        }
    }

    void VulkanRenderer::Impl::landHierarchy(VgeoJob& job, cluster::Hierarchy&& h, uint64_t cacheKey) {
        const auto t0 = std::chrono::steady_clock::now();
        auto it = blasCache.find(job.key);
        if (it == blasCache.end() || it->second->serial != job.recSerial || job.live.expired()) {
            // the geometry (or its record) went while the hierarchy was built
            THREEPP_LOGF(vulkan::kLogGeometry, Debug, "cluster hierarchy dropped: %s",
                         it == blasCache.end() ? "no record" : (it->second->serial != job.recSerial ? "another record" : "geometry gone"));
            ++vgeoTotals_.failed;
            // the record that replaced it was made by an edit: its next build waits longer
            if (it != blasCache.end() && !job.live.expired()) noteStaleBuild(*it->second, frameSerial_);
            return;
        }
        BlasRecord& rec = *it->second;
        if (rec.geomVersion != job.geomVersion || h.clusters.empty()) {
            if (rec.geomVersion != job.geomVersion) {
                rec.clusterState = 0;// edited meanwhile: try again, later
                noteStaleBuild(rec, frameSerial_);
            } else {
                rec.clusterState = 3;// empty: never
            }
            ++vgeoTotals_.failed;
            return;
        }
        if (rec.clusterStale > 0) --rec.clusterStale;
        const VkDeviceSize headerBytes = h.clusters.size() * sizeof(cluster::Cluster);
        const VkDeviceSize indexBytes = h.indices.size() * sizeof(uint32_t);
        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        rec.clusterHeaders = createGeomBuffer(headerBytes, usage, /*deviceLocal=*/true);
        rec.clusterIndices = createGeomBuffer(indexBytes, usage, /*deviceLocal=*/true);
        // The staging buffer is written straight from the two arrays: they are tens of MB and this is the render
        // thread, so they do not pass through StagedUploads::data first.
        Buffer staging = createBuffer(ctx->allocator(), ctx->device(), headerBytes + indexBytes,
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO,
                                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        uploadHostVisible(ctx->allocator(), staging, h.clusters.data(), headerBytes);
        uploadHostVisible(ctx->allocator(), staging, h.indices.data(), indexBytes, headerBytes);
        StagedUploads up;
        up.copies = {{rec.clusterHeaders.handle, 0, 0, headerBytes}, {rec.clusterIndices.handle, 0, headerBytes, indexBytes}};
        const VkCommandBuffer cb = beginOneShot();
        recordStagedCopies(up, staging, cb, /*dstUntouched=*/false);
        endAndSubmitOneShot(cb, "cluster hierarchy upload");
        destroyBufferMaybeBatched(staging);
        rec.clusterCount = static_cast<uint32_t>(h.clusters.size());
        rec.clusterLod0 = h.lod0Clusters;
        rec.clusterTriangles = static_cast<uint32_t>(h.triangleCount());
        rec.clusterInputTriangles = h.inputTriangles;
        rec.clusterBytes = headerBytes + indexBytes;
        std::memcpy(rec.clusterBounds, h.center, 12);
        rec.clusterBounds[3] = h.radius;
        rec.clusterGeomVersion = job.geomVersion;
        rec.clusterState = 2;
        ++vgeoReady_;
        ++vgeoTotals_.built;
        THREEPP_LOGF(vulkan::kLogGeometry, Debug, "cluster hierarchy landed: %u triangles, %u clusters, %u levels, %.1f MB",
                     h.inputTriangles, rec.clusterCount, h.levels, double(headerBytes + indexBytes) / 1048576.0);
        vgeoTotals_.hierarchyBytes += headerBytes + indexBytes;
        vgeoTotals_.trianglesIndexed += h.inputTriangles;
        vgeoTotals_.landSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!clusterPass_) {
            clusterPass_ = std::make_unique<vulkan::ClusterPass>(*ctx, kFramesInFlight,
                                                                 [this](Buffer&& b) { retire(std::move(b)); });
        }
        ++drawInputsVersion_;// the draw build now takes this geometry's records another way
        // It is current, so it goes to the cache (one background thread writes what has queued up)
        if (cacheKey != 0 && !job.cacheDir.empty())
            vgeoWriteQueue_.push_back({job.cacheDir, cacheKey, std::make_shared<const cluster::Hierarchy>(std::move(h))});
    }

    void VulkanRenderer::Impl::waitForHierarchies() {
        if (!vgeoEnabled_ || !ctx || !ctx->drawIndirectCountSupported()) return;
        using namespace std::chrono_literals;
        // the scan starts builds a couple at a time; keep going until there is nothing left to start or land, and the
        // cache has what landed
        for (int guard = 0; guard < 1000000; ++guard) {
            pumpVirtualization();
            const bool writing = vgeoWriter_.valid() || !vgeoWriteQueue_.empty();
            if (vgeoJobs_.empty() && !vgeoRescan_ && !writing) break;
            for (auto& j : vgeoJobs_) j.result.wait_for(20ms);
            if (vgeoJobs_.empty() && vgeoWriter_.valid()) vgeoWriter_.wait_for(20ms);
        }
    }

    void VulkanRenderer::Impl::countTriangles() {
        // The clusters' are counted on the device, and known some frames later. Until then it stays as it is.
        if (clustersDrawThisFrame_ && !clusterPass_->lastUsage().valid) return;
        const VkExtent2D ext       = renderExtent();
        const double     pixels    = double(ext.width) * ext.height;
        const double     triangles = double(view().commandTriangles) + (clusterPass_ ? double(clusterPass_->lastUsage().triangles) : 0.0);
        denseTriangles_ = triangles >= (denseTriangles_ ? 0.75 : 1.0) * kDenseTriangles * pixels;
    }

    void VulkanRenderer::Impl::prepareClusterPass(uint32_t frame, Camera& camera) {
        clustersDrawThisFrame_ = false;
        vgeoRayLiftPx_ = 0.f;
        if (!clusterPass_) return;
        // The tolerance of one instance is tau, but not more than relFraction times the radius of its bounding sphere on
        // screen (in pixels) and not less than floorRatio times tau: a pixel is a large share of an object a few pixels
        // across, and at tau a far small object shrinks to what its coarsest levels cover (a sphere to a tetrahedron: a
        // seventh of its silhouette). cluster_cull.comp does the arithmetic.
        constexpr float relFraction = 0.1f;
        constexpr float floorRatio = vulkan::kClusterFloorRatio;
        // The raise of the error while the lists run out is the small objects' tolerance first (the many small instances
        // are what asks for the triangles) until its floor reaches tau, and only then tau itself, and with it the lift of
        // the shade's ray origins; the boost below is the product, so tau itself can still be raised 32 times
        // (ClusterErrorBoost.hpp: how far, and how it comes back down).
        constexpr float stageOne = vulkan::ClusterErrorBoost::kStageOne;

        // what the frame that last used this slot did: grows the lists, and raises the error while they run out
        const auto usage = clusterPass_->collectUsage(frame);
        if (usage.valid) {
            // How full the lists were against their capacity (the counters count what the frame asked for, drawn or not).
            const uint32_t visCap = clusterPass_->visibleCapacity();
            const double load = std::max(usage.triangleLoad, double(usage.visibleClusters) / double(std::max<uint32_t>(visCap, 1u)));
            const bool overflowed = clusterPass_->overflowed();
            if (overflowed) {
                clusterPass_->clearOverflow();
                ++vgeoOverflowFrames_;
            }
            vgeoBoost_.measure(frame, true, load, overflowed, clusterPass_->triangleCapacity() + visCap);
            const uint64_t inView = usage.visibleClusters + usage.hiddenClusters;
            vgeoTwoPhase_ = inView >= (vgeoTwoPhase_ ? kTwoPhaseClusters * 3u / 4u : kTwoPhaseClusters);
        } else {
            vgeoBoost_.measure(frame, false, 0.0, false, 0);
        }
        const auto& specs = prepOut().clusterRuns;
        if (specs.empty()) {
            clusterPass_->skipFrame();
            clusterPass_->clearLastUsage();
            vgeoBoost_.cutDone(frame, false, 0.f);
            return;
        }
        // The error the cut may show: tau, raised while the lists run out. At tau 0 the raise starts from a floor, or
        // it would raise nothing.
        const float boost = vgeoBoost_.cut(frame);
        const float relax = std::min(boost, stageOne);
        const float tauScale = std::max(1.f, boost * floorRatio);
        const float tauNow = vgeoErrorPx_ > 0.f ? vgeoErrorPx_ * tauScale
                                                : (boost > 1.f ? 0.1f * (boost - 1.f) : 0.f);

        std::vector<vulkan::ClusterPass::Run> runs;
        runs.reserve(specs.size());
        std::array<uint64_t, 3> needTris{};// per cull mode
        uint64_t needClusters = 0;
        for (const auto& s : specs) {
            vulkan::ClusterPass::Run r{s.clusterAddr, s.indexAddr, s.recordFirst, s.count, s.clusterCount, 0u, s.bucket, {}};
            std::memcpy(r.bounds, s.bounds, sizeof(r.bounds));
            r.swayPad = s.swayPad;
            runs.push_back(r);
            needTris[s.bucket] += uint64_t(s.count) * (uint64_t(s.lod0Triangles) + s.lod0Clusters);// a cluster may take one over
            needClusters += uint64_t(s.count) * s.lod0Clusters;
        }
        // At tau >= 1 a frame keeps about a triangle a pixel, and dense overlapping content several of them; give it
        // generously more than that. Below that, up to everything.
        const uint64_t pixels = uint64_t(region().renderExt.width) * region().renderExt.height;
        if (tauNow >= 1.0f) {
            for (uint64_t& n : needTris) n = std::min<uint64_t>(n, 8u * pixels);
            needClusters = std::min<uint64_t>(needClusters, pixels / 2u);
        }

        vulkan::ClusterPass::Params p{};
        {
            Matrix4 cvp;
            std::memcpy(cvp.elements.data(), view().prevCullVp, 64);
            Frustum frustum;
            frustum.setFromProjectionMatrix(cvp);
            const auto& planes = frustum.planes();
            for (int k = 0; k < 6; ++k) {
                p.planes[k * 4 + 0] = planes[k].normal.x;
                p.planes[k * 4 + 1] = planes[k].normal.y;
                p.planes[k * 4 + 2] = planes[k].normal.z;
                p.planes[k * 4 + 3] = planes[k].constant;
            }
        }
        {
            Matrix4 viewInv;
            std::memcpy(viewInv.elements.data(), view().currViewUnjit_.data(), 64);
            viewInv.invert();
            p.eyeK[0] = viewInv.elements[12];
            p.eyeK[1] = viewInv.elements[13];
            p.eyeK[2] = viewInv.elements[14];
        }
        // pixels per world unit at distance 1: half the render height times the projection's y scale (the same
        // for an orthographic camera, where it is pixels per unit at any distance)
        const float height = static_cast<float>(region().renderExt.height);
        p.eyeK[3] = 0.5f * height * std::abs(view().currProjUnjit_[5]);
        p.lod[0] = tauNow;
        p.lod[1] = std::max(camera.nearPlane, 1e-4f);
        p.lod[2] = view().orthoFrame_ ? 1.f : 0.f;
        // the shader's floor is a fraction of the tau it is given, which has grown by tauScale while the tolerance's own
        // floor grew by relax; the share of the object's size it may be grows with all of the boost
        p.lod[3] = relFraction * boost;
        p.limits[1] = triangleView_ ? 1u : 0u;
        const float floorOfTau = floorRatio * relax / tauScale;
        std::memcpy(&p.limits[2], &floorOfTau, sizeof(float));
        // What other things hide is left out in two phases (recordGbufferRaster), where there is enough of it or the pyramid is
        // built for occlusion culling anyway. The first one's guess is the depth the last frame left, if the pyramid is still
        // the one it was built in.
        vulkan::ClusterPass::Pyramid hiz{};
        hiz.standIn = occl_->standInPyramid();
        hiz.sampler = occlHiz_->sampler();
        hiz.twoPhase = (vgeoTwoPhase_ || occlActiveThisFrame_) && twoPhaseRasterReady();
        if (hiz.twoPhase) {
            hiz.view = occlHiz_->view();
            hiz.now = pyramidCamera();
            if (vgeoHizBuiltGeneration_ == occlHiz_->generation()) hiz.last = vgeoHizBuilt_;
        }
        clustersDrawThisFrame_ = clusterPass_->prepareFrame(frame, runs, view().drawInfoBuffers[frame].handle, p, hiz, needTris, needClusters);
        vgeoBoost_.cutDone(frame, clustersDrawThisFrame_, boost);
        // what the cut may show (the cut's own tau: a finer cut is looked for over less; cluster_snap.glsl)
        vgeoRayLiftPx_ = clustersDrawThisFrame_ ? tauNow : 0.f;
    }

    bool VulkanRenderer::Impl::twoPhaseRasterReady() const {
        if (view().secondary || paneActive() || !occl_ || !occlHiz_ || !occlHiz_->valid()) return false;
        const auto& g = view().rasterGbufs[currentFrame];
        const bool msaa = gbufMsaaSamples_ > 1 && g.framebufferMS != VK_NULL_HANDLE;
        return (msaa ? g.framebufferMS : g.framebuffer) != VK_NULL_HANDLE &&
               (msaa ? occlRenderPassAMS_ : occlRenderPassA_) != VK_NULL_HANDLE &&
               (msaa ? occlRenderPassBMS_ : occlRenderPassB_) != VK_NULL_HANDLE;
    }

    vulkan::ClusterPass::HizView VulkanRenderer::Impl::pyramidCamera() const {
        vulkan::ClusterPass::HizView h{};
        const auto& v = view();
        const auto& proj = v.currProjUnjit_;
        const VkExtent2D ext = renderExtent();
        // the jitter as uploadRasterCameraUbo shifts the projection by it
        const float jx = 2.f * v.taaJitterTexels_[0] / static_cast<float>(ext.width);
        const float jy = 2.f * v.taaJitterTexels_[1] / static_cast<float>(ext.height);
        std::memcpy(h.view, v.currViewUnjit_.data(), 64);
        h.proj[0] = proj[0];
        h.proj[1] = proj[5];
        // an offset in NDC: a perspective projection's z terms over w = -z, an orthographic one's translation
        h.proj[2] = v.orthoFrame_ ? proj[12] - jx : -(proj[8] + jx);
        h.proj[3] = v.orthoFrame_ ? proj[13] - jy : -(proj[9] + jy);
        h.depth[0] = proj[10];
        h.depth[1] = proj[14];
        h.depth[2] = v.orthoFrame_ ? 1.f : 0.f;
        h.depth[3] = 1.f;
        h.size[0] = static_cast<float>(ext.width);
        h.size[1] = static_cast<float>(ext.height);
        h.size[2] = static_cast<float>(occlHiz_->mips());
        return h;
    }

    void VulkanRenderer::Impl::recordClusterDraws(VkCommandBuffer cb, VkPipeline pipe, bool second) {
        if (!clusterPass_ || !clustersDrawThisFrame_ || !clusterPass_->active() || view().secondary) return;
        if (pipe == VK_NULL_HANDLE) return;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        const VkDeviceAddress visible = clusterPass_->visibleAddress();
        vkCmdPushConstants(cb, rasterPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(visible), &visible);
        constexpr VkCullModeFlags kCull[3] = {VK_CULL_MODE_BACK_BIT, VK_CULL_MODE_FRONT_BIT, VK_CULL_MODE_NONE};
        for (uint32_t b = 0; b < 3; ++b) {
            if (!clusterPass_->bucketHasRuns(b)) continue;
            vkCmdSetCullMode(cb, kCull[b]);
            clusterPass_->draw(cb, b, second);
        }
    }

    // ── public API ─────────────────────────────────────────────────────────────────────────────

    void VulkanRenderer::setVirtualizedGeometry(bool enabled) {
        auto* c = core();
        if (c->vgeoEnabled_ == enabled) return;
        c->vgeoEnabled_ = enabled;
        c->vgeoRescan_ = true;
        ++c->drawInputsVersion_;
    }

    bool VulkanRenderer::virtualizedGeometry() const { return core()->vgeoEnabled_; }

    void VulkanRenderer::setVirtualizedErrorPx(float px) {
        core()->vgeoErrorPx_ = std::isfinite(px) ? std::max(px, 0.f) : 1.f;
    }

    float VulkanRenderer::virtualizedErrorPx() const { return core()->vgeoErrorPx_; }

    void VulkanRenderer::setVirtualizedMinTriangles(std::uint32_t triangles) {
        auto* c = core();
        if (c->vgeoMinTriangles_ == triangles) return;
        c->vgeoMinTriangles_ = triangles;
        c->vgeoRescan_ = true;
    }

    std::uint32_t VulkanRenderer::virtualizedMinTriangles() const { return core()->vgeoMinTriangles_; }

    void VulkanRenderer::setVirtualizedCacheDir(const std::string& dir) { core()->vgeoCacheDir_ = dir; }

    std::string VulkanRenderer::virtualizedCacheDir() const { return core()->vgeoCacheDir_; }

    void VulkanRenderer::setVirtualizedCacheLimitMb(std::uint32_t mb) {
        auto* c = core();
        c->vgeoCacheLimitBytes_ = static_cast<std::uint64_t>(mb) << 20;
        c->vgeoTrimmedDir_.clear();// the directory is trimmed to the new limit at the next pump
    }

    std::uint32_t VulkanRenderer::virtualizedCacheLimitMb() const {
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(core()->vgeoCacheLimitBytes_ >> 20, 0xFFFFFFFFu));
    }

    void VulkanRenderer::waitForVirtualization() { core()->waitForHierarchies(); }

    VulkanRenderer::VirtualizedStats VulkanRenderer::virtualizedStats() const {
        const auto* c = core();
        VirtualizedStats s;
        s.hierarchiesBuilt = c->vgeoTotals_.built;
        s.hierarchiesInFlight = static_cast<std::uint32_t>(c->vgeoJobs_.size());
        s.hierarchiesFailed = c->vgeoTotals_.failed;
        s.cacheHits = c->vgeoTotals_.cacheHits;
        s.hierarchyBytes = c->vgeoTotals_.hierarchyBytes;
        s.buildSeconds = c->vgeoTotals_.buildSeconds;
        s.uploadSeconds = c->vgeoTotals_.landSeconds;
        s.meshesDrawn = static_cast<std::uint32_t>(c->vgeoRunsLastFrame_);
        s.listOverflows = c->vgeoOverflowFrames_;
        s.ceilingFallbacks = c->vgeoCeilingFallbacks_;
        s.standardFrames = c->vgeoStandardFrames_;
        s.visibilityBuffer = c->byTriangleThisFrame_;
        if (c->clusterPass_) {
            const auto& u = c->clusterPass_->lastUsage();
            s.scratchBytes = c->clusterPass_->scratchBytes();
            s.clustersVisible = u.visibleClusters;
            s.clustersHidden = u.hiddenClusters;
            s.trianglesDrawn = u.triangles;
            s.threadsCulled = u.work;
        }
        return s;
    }

}// namespace threepp
