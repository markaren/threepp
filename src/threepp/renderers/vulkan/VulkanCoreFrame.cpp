#include "CpuPar.hpp"
#include "DescriptorShadow.hpp"
#include "DxgiSwapchain.hpp"
#include "VulkanCoreImpl.hpp"
#include "StartupTiming.hpp"

#include "VulkanCpuPhaseProf.hpp"

#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <chrono>
#include <string>
#include <unordered_map>
#include <vector>

namespace threepp {

    namespace rg = vulkan::rg;

    namespace {

        // Counts what this thread has spent waiting in its frames, for the screen
        // and for the graphics card. By every renderer on it: with two windows in
        // one loop, the wait for the one is no work of the other's.
        struct Waiting {
            static thread_local double totalMs;
            std::chrono::steady_clock::time_point from = std::chrono::steady_clock::now();
            ~Waiting() {
                totalMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
            }
        };
        thread_local double Waiting::totalMs = 0.0;

    }// namespace

void VulkanRenderer::Impl::createCommandResources() {
            VkCommandPoolCreateInfo pci{};
            pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            pci.queueFamilyIndex = ctx->queueFamilies().graphics;
            check(vkCreateCommandPool(ctx->device(), &pci, nullptr, &cmdPool),
                  "vkCreateCommandPool");

            VkCommandBufferAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            ai.commandPool = cmdPool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = kFramesInFlight;
            check(vkAllocateCommandBuffers(ctx->device(), &ai, cmdBuffers.data()),
                  "vkAllocateCommandBuffers");

            VkSemaphoreCreateInfo sci{};
            sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
            VkFenceCreateInfo fci{};
            fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            for (uint32_t i = 0; i < kFramesInFlight; ++i) {
                check(vkCreateSemaphore(ctx->device(), &sci, nullptr, &imageAvailable[i]), "vkCreateSemaphore A");
                check(vkCreateFence(ctx->device(), &fci, nullptr, &inFlight[i]), "vkCreateFence");
            }
            createRenderFinishedSemaphores();
        }

VkCommandBuffer VulkanRenderer::Impl::acquireSecondaryCommandBuffer() {
            const uint32_t f    = currentFrame;
            auto&          list = recordApart_[f];
            if (recordApartSerial_[f] != frameSerial_) {
                // This slot's buffers were last recorded kFramesInFlight frames
                // ago, and its fence has been waited since.
                for (size_t i = 0; i < recordApartUsed_[f]; ++i) vkResetCommandPool(ctx->device(), list[i].pool, 0);
                recordApartUsed_[f]   = 0;
                recordApartSerial_[f] = frameSerial_;
            }
            if (recordApartUsed_[f] == list.size()) {
                RecordApartBuffer b;
                VkCommandPoolCreateInfo pci{};
                pci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
                pci.flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
                pci.queueFamilyIndex = ctx->queueFamilies().graphics;
                check(vkCreateCommandPool(ctx->device(), &pci, nullptr, &b.pool), "vkCreateCommandPool (record apart)");
                VkCommandBufferAllocateInfo ai{};
                ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                ai.commandPool        = b.pool;
                ai.level              = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
                ai.commandBufferCount = 1;
                check(vkAllocateCommandBuffers(ctx->device(), &ai, &b.cb), "vkAllocateCommandBuffers (record apart)");
                list.push_back(b);
            }
            return list[recordApartUsed_[f]++].cb;
        }

void VulkanRenderer::Impl::destroyRecordApartBuffers() {
            // The buffers go with their pools.
            for (auto& list : recordApart_) {
                for (auto& b : list) vkDestroyCommandPool(ctx->device(), b.pool, nullptr);
                list.clear();
            }
            recordApartUsed_.fill(0);
        }

void VulkanRenderer::Impl::createRenderFinishedSemaphores() {
            for (auto s : renderFinished)
                if (s) vkDestroySemaphore(ctx->device(), s, nullptr);
            renderFinished.assign(ctx->swapchainImages().size(), VK_NULL_HANDLE);
            VkSemaphoreCreateInfo sci{};
            sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
            for (auto& s : renderFinished)
                check(vkCreateSemaphore(ctx->device(), &sci, nullptr, &s), "vkCreateSemaphore B");
            // New images ⇒ every pinned index is stale. Called from
            // createCommandResources and from every swapchain recreation, which
            // is exactly the set of moments that invalidate them.
            pinnedSwapImage_.fill(UINT32_MAX);
            acquireSemPending_.fill(false);
        }

void VulkanRenderer::Impl::waitForScreen() {
            const Waiting waiting;
            // What the other windows in the loop draw is not in this one's numbers.
            const uint32_t least = vulkan::DxgiSwapchain::windows() > 1 ? 2u : 1u;
            ctx->dxgi()->takeTurn(std::max(presentDepth_.ahead(), least));
            // With three pictures ahead the graphics card may still be on the frame
            // that had this slot. The next one cannot begin before that is done, so
            // the loop is not let on to read its input before it either.
            check(vkWaitForFences(ctx->device(), 1, &inFlight[currentFrame], VK_TRUE, UINT64_MAX),
                  "vkWaitForFences(frame, after present)");
        }

VkResult VulkanRenderer::Impl::acquireOrReuseSwapchainImage(uint32_t& imageIndex) {
            if (ctx->ownImages()) {
                // Our own image ring: image i is slot i's for good, and nothing
                // is acquired, so there is no semaphore to wait on. The inFlight
                // fence orders the slot's reuse of it, and in a window the
                // submit's wait for Direct3D's copy of it (endFrame).
                if (ctx->dxgi()) waitForScreen();
                imageIndex = currentFrame;
                pinnedSwapImage_[currentFrame] = imageIndex;
                return VK_SUCCESS;
            }
            if (ctx->presentSuppressed() && pinnedSwapImage_[currentFrame] != UINT32_MAX) {
                // This slot already owns an image and nothing ever took it back,
                // so there is nothing to acquire and nothing to wait for: the
                // inFlight fence the caller just waited on is what orders this
                // frame's writes after the previous frame that used this slot —
                // and therefore this same image.
                imageIndex = pinnedSwapImage_[currentFrame];
                return VK_SUCCESS;
            }
            if (acquireSemPending_[currentFrame]) {
                // The last frame on this slot acquired an image and threw before
                // its submit. The image is still ours and imageAvailable still
                // carries the acquire's signal, so take the same image again:
                // acquiring with a semaphore that has a pending signal is invalid,
                // and each image left held this way is one the presentation
                // engine can never hand back.
                imageIndex = acquiredSwapImage_[currentFrame];
                return VK_SUCCESS;
            }
            const VkResult r = vkAcquireNextImageKHR(
                    ctx->device(), ctx->swapchain(), UINT64_MAX,
                    imageAvailable[currentFrame], VK_NULL_HANDLE, &imageIndex);
            if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) {
                acquireSemPending_[currentFrame] = true;
                acquiredSwapImage_[currentFrame] = imageIndex;
                if (ctx->presentSuppressed()) pinnedSwapImage_[currentFrame] = imageIndex;
            }
            // Determinism forensics: the acquire order is presentation-engine
            // timing, i.e. wall clock — if any shading input ever depends on
            // imageIndex, this trace is how the leak shows itself (two runs
            // print different sequences at the frame the pixels diverge).
            THREEPP_LOG(vulkan::kLogFrame, Trace) << "acquire frame=" << frameSerial_ << " img=" << imageIndex;
            return r;
        }

VkCommandBuffer VulkanRenderer::Impl::beginOneShot() {
            // Batch mode: every caller records into ONE shared, already-open
            // command buffer; the submit is deferred to flushOneShotBatch.
            if (oneShotBatch_) {
                if (oneShotBatchCb_ != VK_NULL_HANDLE) return oneShotBatchCb_;
            }
            VkCommandBufferAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            ai.commandPool = cmdPool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            VkCommandBuffer cb = VK_NULL_HANDLE;
            check(vkAllocateCommandBuffers(ctx->device(), &ai, &cb), "alloc one-shot cb");

            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            check(vkBeginCommandBuffer(cb, &bi), "begin one-shot cb");
            if (oneShotBatch_) oneShotBatchCb_ = cb;// keep open for later callers
            return cb;
        }

void VulkanRenderer::Impl::endAndSubmitOneShot(VkCommandBuffer cb, const char* label) {
            // Batch mode: leave the shared cb open; flushOneShotBatch submits it
            // once for the whole batch. The caller's transient resources are
            // parked (destroyBufferMaybeBatched) until the flush's wait.
            if (oneShotBatch_ && cb == oneShotBatchCb_) return;
            check(vkEndCommandBuffer(cb), "end one-shot cb");
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            const VkResult sr = vkQueueSubmit(ctx->graphicsQueue(), 1, &si, VK_NULL_HANDLE);
            if (sr != VK_SUCCESS) {
                check(sr, (std::string("submit one-shot (") + label + ")").c_str());
            }
            VkResult wr;
            {
                THREEPP_CPUPROF("frame.Z_oneShotWait");
                wr = vkQueueWaitIdle(ctx->graphicsQueue());
            }
            if (wr != VK_SUCCESS) {
                check(wr, (std::string("wait one-shot (") + label + ")").c_str());
            }
            vkFreeCommandBuffers(ctx->device(), cmdPool, 1, &cb);
        }

void VulkanRenderer::Impl::flushOneShotBatch() {
            // Close the batch window. Any later one-shot returns to immediate
            // submit even if there is nothing to flush here.
            oneShotBatch_ = false;
            if (oneShotBatchCb_ == VK_NULL_HANDLE) {
                // Nothing recorded, but transient garbage may still have been
                // parked (defensive — normally empty when no cb was opened).
                for (auto& b : oneShotBatchGarbage_) destroyBuffer(ctx->allocator(), b);
                oneShotBatchGarbage_.clear();
                blasCompactPending_.clear();
                return;
            }
            VkCommandBuffer cb = oneShotBatchCb_;
            oneShotBatchCb_ = VK_NULL_HANDLE;
            // Static records built into this batch: one barrier and their
            // compacted-size queries, after every build in it.
            std::vector<VkAccelerationStructureKHR> compactAses;
            compactAses.reserve(blasCompactPending_.size());
            for (const BlasRecord* r : blasCompactPending_) compactAses.push_back(r->as);
            recordCompactedSizeQueries(cb, compactAses);
            check(vkEndCommandBuffer(cb), "end one-shot batch cb");
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            const VkResult sr = vkQueueSubmit(ctx->graphicsQueue(), 1, &si, VK_NULL_HANDLE);
            if (sr != VK_SUCCESS) check(sr, "submit one-shot batch");
            const VkResult wr = vkQueueWaitIdle(ctx->graphicsQueue());
            if (wr != VK_SUCCESS) check(wr, "wait one-shot batch");
            vkFreeCommandBuffers(ctx->device(), cmdPool, 1, &cb);
            // The single wait above guarantees the GPU is done with every parked
            // transient (BLAS scratch, image staging) — reclaim them now.
            for (auto& b : oneShotBatchGarbage_) destroyBuffer(ctx->allocator(), b);
            oneShotBatchGarbage_.clear();
            // Compact them, all copies in one more one-shot. Their build-size
            // addresses may already sit in the caller's TLAS instance array, so
            // the replaced pairs are retired, not freed: ensureSceneBuilt
            // remaps the instances and frees them (applyBlasCompactionRemap).
            if (!blasCompactPending_.empty()) {
                std::vector<BlasCompactJob> jobs;
                jobs.reserve(blasCompactPending_.size());
                for (BlasRecord* r : blasCompactPending_) {
                    jobs.push_back({&r->as, &r->storage, &r->address, &r->compacted});
                }
                blasCompactPending_.clear();
                compactBlases(jobs, /*retire=*/true);
            }
        }

void VulkanRenderer::Impl::flushOneShotBatchAsync() {
            oneShotBatch_ = false;
            // The static records built in it: their compacted sizes are queried
            // at its end, in a pool of its own, and read once it has finished
            // (compactAsync), with no wait.
            AsyncCompaction compaction;
            if (blasCompact_ && oneShotBatchCb_ != VK_NULL_HANDLE && !blasCompactPending_.empty()) {
                std::vector<VkAccelerationStructureKHR> ases;
                for (const BlasRecord* r : blasCompactPending_) {
                    const auto g = r->liveCheck.lock();
                    if (r->as == VK_NULL_HANDLE || !g) continue;
                    compaction.records.emplace_back(g.get(), r->as);
                    ases.push_back(r->as);
                }
                if (!ases.empty()) {
                    VkQueryPoolCreateInfo qpci{};
                    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                    qpci.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
                    qpci.queryCount = static_cast<uint32_t>(ases.size());
                    check(vkCreateQueryPool(ctx->device(), &qpci, nullptr, &compaction.pool),
                          "vkCreateQueryPool(async BLAS compaction)");
                    VkCommandBuffer qcb = oneShotBatchCb_;
                    vkCmdResetQueryPool(qcb, compaction.pool, 0, qpci.queryCount);
                    // The size query reads the built structures.
                    VkMemoryBarrier mb{};
                    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                    mb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
                    mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
                    vkCmdPipelineBarrier(qcb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &mb, 0,
                                         nullptr, 0, nullptr);
                    ctx->rt().cmdWriteAccelerationStructuresProperties(
                            qcb, qpci.queryCount, ases.data(),
                            VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, compaction.pool, 0);
                } else {
                    compaction.records.clear();
                }
            }
            blasCompactPending_.clear();
            // Stamped with the serial of the frame about to be recorded, which
            // is submitted after this batch: freed once that frame retired.
            for (auto& b : oneShotBatchGarbage_) retire(std::move(b));
            oneShotBatchGarbage_.clear();
            if (oneShotBatchCb_ == VK_NULL_HANDLE) return;
            VkCommandBuffer cb = oneShotBatchCb_;
            oneShotBatchCb_ = VK_NULL_HANDLE;
            check(vkEndCommandBuffer(cb), "end async one-shot batch cb");
            VkFenceCreateInfo fi{};
            fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            VkFence fence = VK_NULL_HANDLE;
            check(vkCreateFence(ctx->device(), &fi, nullptr, &fence), "create async one-shot fence");
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            check(vkQueueSubmit(ctx->graphicsQueue(), 1, &si, fence), "submit async one-shot batch");
            asyncOneShots_.push_back({cb, fence, std::move(compaction)});
        }

void VulkanRenderer::Impl::reapAsyncOneShots(bool deviceIdle) {
            for (size_t i = 0; i < asyncOneShots_.size();) {
                if (!deviceIdle && vkGetFenceStatus(ctx->device(), asyncOneShots_[i].fence) != VK_SUCCESS) {
                    ++i;
                    continue;
                }
                AsyncOneShot done = std::move(asyncOneShots_[i]);
                asyncOneShots_.erase(asyncOneShots_.begin() + static_cast<std::ptrdiff_t>(i));
                vkFreeCommandBuffers(ctx->device(), cmdPool, 1, &done.cb);
                vkDestroyFence(ctx->device(), done.fence, nullptr);
                if (done.compaction.pool != VK_NULL_HANDLE) {
                    // An idle device is a rebuild or teardown: the records keep
                    // their build size.
                    if (!deviceIdle) compactAsync(done.compaction);
                    vkDestroyQueryPool(ctx->device(), done.compaction.pool, nullptr);
                }
            }
        }

void VulkanRenderer::Impl::compactAsync(const AsyncCompaction& c) {
            const auto n = static_cast<uint32_t>(c.records.size());
            std::vector<VkDeviceSize> sizes(n, 0);
            // The batch has finished: every result is available, no wait.
            if (vkGetQueryPoolResults(ctx->device(), c.pool, 0, n, n * sizeof(VkDeviceSize), sizes.data(),
                                      sizeof(VkDeviceSize), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
                return;
            struct Swap {
                BlasRecord* rec;
                VkAccelerationStructureKHR as;
                Buffer storage;
            };
            std::vector<Swap> swaps;
            VkCommandBuffer cb = VK_NULL_HANDLE;
            for (uint32_t k = 0; k < n; ++k) {
                const auto it = blasCache.find(c.records[k].first);
                if (it == blasCache.end()) continue;
                BlasRecord* rec = it->second.get();
                const VkDeviceSize sz = sizes[k];
                if (rec->as != c.records[k].second || rec->compacted || sz == 0 || sz >= rec->storage.size) continue;
                // Rebuilt since the query, in place and updatable (its geometry
                // was edited: a terrain tile's borders stitched to a neighbour
                // a frame after its admission): the size is the old build's,
                // and a compacting copy needs a build made for it.
                if ((rec->blasBuiltFlags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR) == 0u) continue;
                Swap s{rec, VK_NULL_HANDLE, {}};
                s.storage = createBuffer(ctx->allocator(), ctx->device(), sz,
                                         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                                                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                         VMA_MEMORY_USAGE_AUTO);
                VkAccelerationStructureCreateInfoKHR ci{};
                ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
                ci.buffer = s.storage.handle;
                ci.size = sz;
                ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                check(ctx->rt().createAccelerationStructure(ctx->device(), &ci, nullptr, &s.as),
                      "vkCreateAccelerationStructureKHR(async compacted BLAS)");
                vulkan::registerAccelerationStructure(s.as, ci.buffer);
                if (cb == VK_NULL_HANDLE) {
                    VkCommandBufferAllocateInfo ai{};
                    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                    ai.commandPool = cmdPool;
                    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                    ai.commandBufferCount = 1;
                    check(vkAllocateCommandBuffers(ctx->device(), &ai, &cb), "alloc async compaction cb");
                    VkCommandBufferBeginInfo bi{};
                    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    check(vkBeginCommandBuffer(cb, &bi), "begin async compaction cb");
                }
                VkCopyAccelerationStructureInfoKHR copy{};
                copy.sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR;
                copy.src = rec->as;
                copy.dst = s.as;
                copy.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
                ctx->rt().cmdCopyAccelerationStructure(cb, &copy);
                swaps.push_back(std::move(s));
            }
            if (cb == VK_NULL_HANDLE) return;
            check(vkEndCommandBuffer(cb), "end async compaction cb");
            VkFenceCreateInfo fi{};
            fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            VkFence fence = VK_NULL_HANDLE;
            check(vkCreateFence(ctx->device(), &fi, nullptr, &fence), "create async compaction fence");
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            check(vkQueueSubmit(ctx->graphicsQueue(), 1, &si, fence), "submit async compaction");
            asyncOneShots_.push_back({cb, fence, {}});
            for (Swap& s : swaps) {
                BlasRecord& r = *s.rec;
                retireAS(r.as);
                retire(std::move(r.storage));
                r.as = s.as;
                r.storage = std::move(s.storage);
                VkAccelerationStructureDeviceAddressInfoKHR ai{};
                ai.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
                ai.accelerationStructure = r.as;
                r.address = ctx->rt().getAccelerationStructureDeviceAddress(ctx->device(), &ai);
                r.compacted = true;
                ++tlasStats_.asyncCompactions;
            }
            blasRereferenced_ = true;
        }

void VulkanRenderer::Impl::resetViewSampling() {
            // A view's render extent was (re)made: its sample sequence and the
            // motion history start over. (The tail of the ReSTIR DI reservoir
            // allocation it used to be part of; its callers rely on the reset.)
            sampleIndex = 0;
            seedMotionState(lastVisibleEntries_);// forget motion history (identity next frame)
        }

void VulkanRenderer::Impl::resetAccumulation() {
            sampleIndex = 0;
            seedMotionState(lastVisibleEntries_);// forget motion history (identity next frame)
#if defined(THREEPP_WITH_FSR)
            fsrResetNext_ = true;// FSR treats the next dispatch as a camera cut
#endif
#if defined(THREEPP_WITH_DLSS)
            // Ray Reconstruction takes the same camera cut (InReset). SR's
            // dispatch does not take it here today; giving it one changes the
            // SR frames that follow a reset, which is a look change of its own.
            if (dlssRrEnabled_) {
                dlssResetNext_ = true;
                for (auto& v : views_) v->dlss.resetNext = true;// the fisheye side views' features
            }
#endif
            if (frameState_ != FrameState::Idle) {
                pendingAccumulationReset_ = true;
                return;
            }
            vkDeviceWaitIdle(ctx->device());
            clearGbufImages();
        }

void VulkanRenderer::Impl::scanLidar(const std::vector<LidarBeam>& beams,
                       std::vector<LidarReturn>& outResults,
                       const LidarParams& params,
                       std::vector<LidarReturn>* cleanResults) {
            const int handle = scanLidarBegin(beams, params);
            if (!scanLidarCollect(handle, outResults, cleanResults)) {
                outResults.clear();
                if (cleanResults) cleanResults->clear();
            }
        }

int VulkanRenderer::Impl::scanLidarBegin(const std::vector<LidarBeam>& beams,
                       const LidarParams& params) {
            if (beams.empty()) return vulkan::LidarScanner::kNoSlot;
            if (!ctx->rayTracingEnabled()) {
                throw std::runtime_error("[VulkanRenderer] the lidar sensor needs the ray tracing "
                                         "pipeline, which this device does not expose");
            }

            // Lazy-construct the LIDAR pipeline. Idempotent; if the user
            // never calls scanLidar, the pipeline + SBT cost is never paid.
            if (!lidar_) lidar_ = std::make_unique<vulkan::LidarScanner>(*ctx);

            // NO DEVICE DRAIN. This used to open with vkDeviceWaitIdle so the
            // TLAS and the desc buffers were quiescent; it made a 1.2 ms trace
            // cost ~28 ms, because a drain waits for every frame already queued
            // (measured: two frames in flight at ~14 ms). What the drain bought
            // is bought twice as cheaply now:
            //
            //   TLAS — the dispatch command buffer opens with a barrier whose
            //          first scope is everything submitted earlier on this
            //          queue, so an in-flight frame's build has landed before
            //          the trace reads it (see LidarScanner::dispatch).
            //   descs — read, never written, from the slot the LAST SUBMITTED
            //          frame used. The renderer flushes that slot from the
            //          frame loop under its own fence gate, so it is complete
            //          and nothing here has to write (and race with) it. The
            //          old code force-dirtied slot 0 and re-uploaded, which is
            //          exactly what needed the drain to be safe.
            //
            // render() bumps currentFrame at the end, so the just-used slot is
            // (currentFrame - 1) mod N — the same expression the fog UBO below
            // has always used, now shared by all three. Walk backwards from
            // there to the newest slot whose desc buffers actually exist: they
            // are created on their frame's first flush, so early in a session
            // (or right after a scene swap) only some slots are populated, and
            // reading an empty one would report a scene made of nothing.
            uint32_t lastSlot = (currentFrame + kFramesInFlight - 1) % kFramesInFlight;
            for (uint32_t back = 0; back < kFramesInFlight; ++back) {
                const uint32_t candidate = (currentFrame + kFramesInFlight - 1 - back) % kFramesInFlight;
                if (geometryDescsBuffers[candidate].handle != VK_NULL_HANDLE &&
                    materialDescsBuffers[candidate].handle != VK_NULL_HANDLE) {
                    lastSlot = candidate;
                    break;
                }
            }

            // Push constants encode the LIDAR equation parameters. The
            // shader multiplies the raw `laserPower · f_back · cos θ · η / r²`
            // contribution by `invReferenceIntensity` so that, AT laserPower = 1,
            // a perpendicular 1.0-albedo *Lambertian* surface at `referenceRange`
            // reads as 1.0. The reference is purely geometric (π · refRange²)
            // — it does NOT include laserPower, so raising the power slider
            // scales every return linearly.
            // The π factor absorbs the 1/π in the Lambert BRDF — without it
            // a "100% reflective" Lambertian at the reference range would
            // read as 1/π ≈ 0.318 instead of 1.0.
            vulkan_lidar::LidarPushConstants pc{};
            pc.numBeams = static_cast<uint32_t>(beams.size());
            pc.maxRange = std::max(0.001f, params.maxRange);
            pc.laserPower = std::max(0.f, params.laserPower);
            const float refRange = std::max(0.001f, params.referenceRange);
            constexpr float kPi = 3.14159265358979323846f;
            pc.invReferenceIntensity = kPi * refRange * refRange;
            pc.atmosphericExtinction = std::max(0.f, params.atmosphericExtinction);
            pc.detectorThreshold = std::max(0.f, params.detectorThreshold);
            // Frame-varying seed so the Monte Carlo fog scatter + sub-beam
            // jitter decorrelate across successive scans; sharing the path
            // tracer's accum index gives a stable, monotonically growing
            // stream that resets on accumulation reset.
            pc.rngSeed = sampleIndex;
            pc.maxReturns = std::max(1u, params.maxReturns);
            pc.samplesPerBeam = std::max(1u, params.samplesPerBeam);
            pc.beamDivergenceTan = std::tan(0.5f * std::max(0.f, params.beamDivergenceMrad) * 0.001f);
            pc.mediumSurfaceY   = params.mediumSurfaceY;
            pc.mediumExtinction = std::max(0.f, params.mediumExtinction);
            pc.mediumAlbedo     = std::clamp(params.mediumAlbedo, 0.f, 1.f);
            pc.mediumAnisotropy = std::clamp(params.mediumAnisotropy, -0.95f, 0.95f);
            pc.minRange         = std::max(0.f, params.minRange);
            pc.flags            = (params.pairedCleanTrace ? vulkan_lidar::kLidarFlagPairedClean : 0u) |
                                  (params.opticalMedia ? 0u : vulkan_lidar::kLidarFlagNoOpticalMedia) |
                                  (cutoutRayDistance_ > 0.f ? vulkan_lidar::kLidarFlagEveryTriangle : 0u);

            // ── The ParticleField density medium (parent plan phase 3) ──────
            // Bound from exactly the source the deferred descriptor sets use,
            // so the beam and the picture cannot disagree about where the dust
            // is. Volumes are world-anchored and single-instance (not per
            // frame-in-flight), which is the same staleness contract the TLAS
            // above already has: an in-flight frame may be rewriting them, and
            // the opening barrier in LidarScanner::dispatch orders us after
            // everything already submitted.
            ensureParticleDensityResources();
            std::array<VkImageView, vulkan::kMaxDensityFields> pdViews{};
            {
                uint32_t n = 0;
                if (particleFieldPass_) {
                    for (const auto& v : particleFieldPass_->densityVolumes()) {
                        if (n >= vulkan::kMaxDensityFields) break;
                        pdViews[n++] = v.view;
                    }
                }
                for (uint32_t k = n; k < vulkan::kMaxDensityFields; ++k)
                    pdViews[k] = particleDensityDummy_.view;
            }
            vulkan::LidarScanner::DensityBinding density{};
            density.ubo       = particleDensityUbos_[lastSlot].handle;
            density.uboSize   = particleDensityUbos_[lastSlot].size;
            density.views     = pdViews.data();
            density.viewCount = vulkan::kMaxDensityFields;
            if (particleFieldPass_) {
                density.majorants     = particleFieldPass_->densityMajorants();
                density.majorantsSize = particleFieldPass_->densityMajorantsSize();
            }

            // The textures whose alpha says where a cut-out has holes. There are
            // none before the first frame.
            std::array<VkDescriptorImageInfo, kMaxMaterialTextures> texInfos{};
            vulkan::LidarScanner::TextureBinding textures{};
            if (!materialTextures.empty()) {
                fillMaterialTextureInfos(texInfos);
                textures = {texInfos.data(), static_cast<uint32_t>(texInfos.size())};
            }

            // Pack beams into the shader-side struct (vec3 + pad).
            std::vector<vulkan_lidar::LidarBeam> packed(beams.size());
            for (size_t i = 0; i < beams.size(); ++i) {
                packed[i].origin[0]    = beams[i].origin.x;
                packed[i].origin[1]    = beams[i].origin.y;
                packed[i].origin[2]    = beams[i].origin.z;
                packed[i]._pad0        = 0.f;
                packed[i].direction[0] = beams[i].direction.x;
                packed[i].direction[1] = beams[i].direction.y;
                packed[i].direction[2] = beams[i].direction.z;
                packed[i]._pad1        = 0.f;
            }

            const int handle = lidar_->dispatch(
                    ctx->graphicsQueue(),
                    tlas,
                    geometryDescsBuffers[lastSlot].handle, geometryDescsBuffers[lastSlot].size,
                    materialDescsBuffers[lastSlot].handle, materialDescsBuffers[lastSlot].size,
                    fogUbos[lastSlot].handle, fogUbos[lastSlot].size,
                    density,
                    textures,
                    pc,
                    packed.data(), static_cast<uint32_t>(packed.size()));
            if (handle == vulkan::LidarScanner::kNoSlot) return handle;

            // results[(beam * samplesPerBeam + sample) * maxReturns + slot],
            // and twice that many rows when the trace is paired.
            lidarRaw_[vulkan::LidarScanner::slotIndex(handle)].assign(
                    lidar_->resultSlots(handle), vulkan_lidar::LidarResult{});
            lidarPaired_[vulkan::LidarScanner::slotIndex(handle)] = params.pairedCleanTrace;
            // Freeze the entry->stable-id table this dispatch will be read
            // against. See lidarStableIds_: collect can land frames later.
            lidarStableIds_[vulkan::LidarScanner::slotIndex(handle)] = entryStableIds_;
            return handle;
        }

bool VulkanRenderer::Impl::scanLidarReady(int handle) const {
            return lidar_ && lidar_->ready(handle);
        }

bool VulkanRenderer::Impl::scanLidarOutstanding(int handle) const {
            return lidar_ && handle != vulkan::LidarScanner::kNoSlot && lidar_->outstanding(handle);
        }

bool VulkanRenderer::Impl::scanLidarCollect(int handle, std::vector<LidarReturn>& outResults,
                                            std::vector<LidarReturn>* cleanResults) {
            outResults.clear();
            if (cleanResults) cleanResults->clear();
            if (!lidar_ || handle == vulkan::LidarScanner::kNoSlot) return false;
            // Check the handle BEFORE touching the staging: a reclaimed handle
            // names a slot that now belongs to someone else, and its staging
            // holds their scan.
            if (lidar_->resultSlots(handle) == 0) return false;
            auto& raw = lidarRaw_[vulkan::LidarScanner::slotIndex(handle)];
            if (raw.empty()) return false;

            if (!lidar_->collect(handle, raw.data())) {
                raw.clear();
                return false;
            }

            // Unpack into the public LidarReturn struct. We preserve the
            // fixed-stride layout (numBeams * maxReturns) — caller filters
            // entries with hitInstanceId < 0.
            //
            // A PAIRED dispatch wrote twice that many rows, the clean leg in
            // the second half at the same stride. The degraded leg is always
            // what `outResults` gets, so a caller that ignores pairing sees
            // exactly the result it saw before pairing existed.
            const bool paired = lidarPaired_[vulkan::LidarScanner::slotIndex(handle)];
            const size_t legRows = paired ? raw.size() / 2u : raw.size();
            // The shader reports gl_InstanceCustomIndexEXT — the entry index,
            // which renumbers whenever the entry list churns. The PUBLIC
            // contract is the stable per-object id, the same number the raster
            // Ids AOV writes, so translate here: one table lookup per return,
            // no shader change, and the ray-generation / traversal / range path
            // is untouched. Sentinels (< 0: -1 miss, -2 volume scatter) are
            // passed through unmodified — they are not indices.
            const auto& ids = lidarStableIds_[vulkan::LidarScanner::slotIndex(handle)];
            auto unpack = [&ids](const vulkan_lidar::LidarResult& r, LidarReturn& o) {
                o.position.set(r.position[0], r.position[1], r.position[2]);
                o.normal.set(r.normal[0], r.normal[1], r.normal[2]);
                o.distance      = r.distance;
                o.intensity     = r.intensity;
                o.hitInstanceId = r.instanceId < 0 || size_t(r.instanceId) >= ids.size()
                                          ? r.instanceId
                                          : static_cast<int32_t>(ids[size_t(r.instanceId)]);
                o.returnNo      = r.returnNo;
                o.returnKind    = r.returnKind;
            };
            outResults.resize(legRows);
            for (size_t i = 0; i < legRows; ++i) unpack(raw[i], outResults[i]);
            if (paired && cleanResults) {
                cleanResults->resize(legRows);
                for (size_t i = 0; i < legRows; ++i) unpack(raw[legRows + i], (*cleanResults)[i]);
            }
            raw.clear();
            return true;
        }

void VulkanRenderer::Impl::reallocateRenderExtentResources() {
            // Every caller (setRenderScale, setGbufMsaa, the beginDeferredFrame
            // pending-realloc path, recreateSwapchain) has already device-idled
            // before reaching here, so the whole device is quiescent — reclaim
            // any queued retire-queue resources now rather than let them ride
            // across the realloc (they'd drain in later frames anyway, but a
            // known-idle point is the natural place, and it keeps the queue from
            // growing unbounded if the app spams resizes). Safe: device idle.
            flushRetireQueue();
            // A setRenderScale or a resize before the first frame: the funnel
            // below follows the upscalers, so the ones in use exist first.
            resolveUpscalers();
            // Every image a frame-interop export copies from at this view is
            // about to be freed and rebuilt — a resize, setRenderScale,
            // setGbufferMsaa, a setSplatDepthAov toggle all funnel here. The
            // contract is to disable rather than silently reallocate under a
            // live foreign import.
            invalidateFrameInterop(view().id, "a render-target reallocation");
            resetViewSampling();// a new extent: the sampling starts over
            // Resize hybrid raster attachments BEFORE descriptor rewrites —
            // bindings point at rasterGbufs[f].*.view, so stale views from the
            // old extent need to be replaced before the new descriptor sets
            // capture them.
            ensureHybridResources();
            // Now that every slot exists: zero every per-view history (device
            // idle, see above).
            clearGbufImages();
            // TAA + upscale intermediates live at the render extent too;
            // rebuild before any descriptor write captures their views.
            {
                // TAA input is the render extent; history + output are the
                // swapchain extent. When they differ the resolve pass runs as
                // a temporal upsampler.
                const VkExtent2D inExt  = renderExtent();
                const VkExtent2D outExt = viewOutExtent();
                view().taa_->createImages(inExt.width, inExt.height,
                                   outExt.width, outExt.height);
            }
#if defined(THREEPP_WITH_FSR)
            // FSR stores the display (swapchain) extent at create time; a
            // renderScale change alters only the per-dispatch renderSize, so
            // recreate the context ONLY when the display extent actually changed
            // (this funnel is shared by swapchain-recreate and renderScale/MSAA).
            // The upscale output target — TaaResolve's history slot — was just
            // reallocated above. Runs BEFORE rewriteBloomDescriptors so the
            // widened HDR-plumbing gate (fsrActiveForHdrPlumbing) sees the fresh
            // state. Reset FSR history on any (re)create.
            if (fsr_) {
                const VkExtent2D disp = ctx->swapchainExtent();
                if (!fsrActive_ || fsr_->displayWidth() != disp.width ||
                    fsr_->displayHeight() != disp.height) {
                    fsrActive_    = fsr_->create(disp.width, disp.height);
                    fsrResetNext_ = true;
                }
            }
#endif
#if defined(THREEPP_WITH_DLSS)
            // FSR's display-extent rule, plus the render extent: the DLSS
            // feature takes the range of render extents it was created for
            // (DlssUpscaler::create), and a renderScale outside it needs a new
            // one. With the old feature every evaluate fails until the
            // self-heal in renderFrame recreates it.
            if (dlss_ && !dlssPending_) {
                const VkExtent2D disp   = ctx->swapchainExtent();
                const VkExtent2D render = renderExtent();
                if (!dlssActive_ || !dlss_->matches(disp.width, disp.height, render.width, render.height)) {
                    VkCommandBuffer initCb = beginOneShot();
                    dlssActive_ = dlss_->create(initCb, disp.width, disp.height, render.width, render.height);
                    endAndSubmitOneShot(initCb, "DLSS feature recreate");
                    dlssResetNext_ = true;
                    dlssHealTries_ = 0;// fresh extents → fresh self-heal budget
                }
                // The Ray Reconstruction feature follows: the SR recreate above
                // released it along with the old feature, and a render-extent
                // change leaves one at the old size stale either way (RR is
                // created at the render size). Brought in line here, with the
                // device idle, not left to the next frame's sync: a
                // setRenderScale made while a frame is open (inside the canvas
                // animate loop, after render()) reaches this funnel from
                // beginDeferredFrame AFTER renderFrame's sync ran, and the
                // frame about to record then shaded without RR — one frame on
                // the plain shade variant, which on a fresh build is that
                // variant's two-minute pipeline compile, taken for a freeze
                // (render scale to 1.0, 2026-11-03).
                if (!view().secondary) syncDlssRayReconstruction();
            }
#endif
            view().bloom_->createImages(renderExtent().width, renderExtent().height);
            onAfterBloomCreateImages();
            // TAA descriptor sets are persistent (pool lives inside TaaResolve);
            // just rewrite them to the new image / view handles.
            rewriteTaaDescriptors();
            rewriteBloomDescriptors();// gbuf + TAA-input views changed (also
                                      // covers the FSR/DLSS hdrOut_ plumbing —
                                      // gated on fsrActiveForHdrPlumbing())
            rewriteDeferredDescriptors();// raster gbuf + sceneHdr views changed
        }

void VulkanRenderer::Impl::recreateSwapchainAndDescriptors() {
            // Owed until it is done. A size the device cannot make throws below
            // and leaves no images: the next render() has to come back here,
            // not draw.
            needsResize = true;
            // A minimised window: no swapchain can be made at its 0x0 extent.
            // Keep the old one. render() drops frames until the window is back,
            // and the first one after that comes here again.
            if (swapchainSuspended()) return;
            // Logged because a recreate reallocates the render-extent resources
            // and with them every temporal history: a run that recreates and a
            // run that does not cannot agree on a frame afterwards. A present
            // asks for one on VK_SUBOPTIMAL_KHR as well as on a real resize,
            // and the compositor hands SUBOPTIMAL to a hidden window whenever
            // another process is presenting, so a replay audit has to be able
            // to see it happen (frame index, not wall time).
            THREEPP_LOGF(vulkan::kLogFrame, Debug, "swapchain recreated at frame %llu",
                         static_cast<unsigned long long>(frameSerial_));
            // A headless canvas renders at the size it asks for (offscreen
            // ring or headless surface), so tell the context what that is now.
            ctx->setRequestedExtent({static_cast<uint32_t>(std::max(canvas.size().width(), 1)),
                                     static_cast<uint32_t>(std::max(canvas.size().height(), 1))});
            swapImagesHoldFrame_ = false;// new images, nothing rendered into them
            ctx->recreateSwapchain();// device-idles internally
            // imageCount_ is pinned, not refreshed — see its declaration for why
            // (TaaResolve's set arrays were SIZED from it at construction, so the
            // scalar and the arrays have to move together or not at all). Nothing
            // in the negotiation can change across a recreate on this surface, but
            // "cannot happen" is worth one comparison per resize: a silently
            // changed count means every `frame * imageCount + imageIndex` in
            // TaaResolve addresses a set array that was never resized to match,
            // which is out-of-range reads at best and the wrong swapchain image at
            // worst. Fail loudly instead of rendering through it.
            const auto newImageCount = static_cast<uint32_t>(ctx->swapchainImages().size());
            if (newImageCount != imageCount_) {
                throw std::runtime_error(
                        "[VulkanRenderer] swapchain recreate changed the image count (" +
                        std::to_string(imageCount_) + " -> " + std::to_string(newImageCount) +
                        "); the TAA resolve's descriptor sets are sized for the original "
                        "count and would be indexed out of range. Rebuild the primary "
                        "view's TaaResolve here to support this.");
            }
            createRenderFinishedSemaphores();
            reallocateRenderExtentResources();
            size = WindowSize{static_cast<int>(ctx->swapchainExtent().width),
                              static_cast<int>(ctx->swapchainExtent().height)};
            needsResize = false;
        }

void VulkanRenderer::Impl::applyResize() {
            if (needsResize && frameState_ == FrameState::Idle) recreateSwapchainAndDescriptors();
        }

void VulkanRenderer::Impl::setRenderScale(float scale) {
            const float clamped = scale < 0.25f ? 0.25f
                                : (scale > 1.0f ? 1.0f : scale);
            if (clamped == renderScale_) return;
            renderScale_ = clamped;
            if (frameState_ != FrameState::Idle) {
                pendingRenderScaleRealloc_ = true;
                return;
            }
            vkDeviceWaitIdle(ctx->device());
            reallocateRenderExtentResources();
        }

void VulkanRenderer::Impl::setGbufferMsaa(uint32_t samples) {
            uint32_t clamped = samples >= 4 ? 4u : (samples >= 2 ? 2u : 1u);
            // 2x is the one count the spec doesn't guarantee (lavapipe: 1|4
            // only). Promote to 4x rather than dropping to 1x — the caller
            // asked for MSAA, and 4x is the mandatory multisample count. The
            // clamp must land in the value gbufMsaaSamples_ takes: the
            // resolve/shade dispatches loop over it, so images built at one
            // count with shaders reading another would be silently wrong even
            // where it didn't crash.
            if (clamped == 2 && !gbufMsaaCountSupported(2)) {
                THREEPP_LOG(vulkan::kLogRenderer, Warn) << "gbuffer MSAA 2x is not supported by this device "
                                                           "(only 1x and 4x are guaranteed); using 4x";
                clamped = 4;
            }
            gbufMsaaRequested_ = clamped;
            applyGbufferMsaa();
        }

void VulkanRenderer::Impl::applyGbufferMsaa() {
            if (gbufMsaaRequested_ == gbufMsaaSamples_) return;
            // The primary's shade: only it draws a multisampled G-buffer.
            const auto& shade = primaryView().deferredShade_;
            if (shade && !shade->switchReady({.msaaSamples = gbufMsaaRequested_})) return;
            gbufMsaaSamples_ = gbufMsaaRequested_;
            // The material sampler is 16x aniso regardless of jitter now, so
            // this mark only matters when a setTextureAnisotropy override is
            // active; kept for that path (rebuild is descriptor-cheap).
            markMaterialTextureSetsDirty();
            if (frameState_ != FrameState::Idle) {
                pendingRenderScaleRealloc_ = true;// shares the reallocation gate
                return;
            }
            vkDeviceWaitIdle(ctx->device());
            reallocateRenderExtentResources();
        }

void VulkanRenderer::Impl::setProbeCascades(uint32_t count) {
            // Without ray query the probes are off (VulkanCoreInit): nothing
            // would sample the windows this would allocate. With
            // THREEPP_VK_PROBE_CASCADES set, the environment has the say.
            if (!probeGI_ || !ctx->rayQuerySupported() || probeGI_->cascadesPinned()) return;
            count = std::min(count, vulkan::ProbeGI::kCascadesMax);
            pendingProbeCascades_ = -1;// the last call wins
            if (count == probeGI_->cascadesWanted()) return;
            if (frameState_ != FrameState::Idle) {
                pendingProbeCascades_ = static_cast<int>(count);
                return;
            }
            vkDeviceWaitIdle(ctx->device());
            applyProbeCascades(count);
        }

void VulkanRenderer::Impl::applyProbeCascades(uint32_t count) {
            if (count == probeGI_->cascadesWanted()) return;
            // New stores: the deferred set (36/54) and the probe update's own
            // set are both written by rewriteDeferredDescriptors, per view.
            if (probeGI_->setCascades(count)) forEachLiveView([&] { rewriteDeferredDescriptors(); });
            // The grid is unfitted again; the next probe update re-fits it and
            // picks the layout. The probe term feeds the accumulated GI
            // channel, so its history restarts as it does for setProbeGI.
            probeGridDirty_ = true;
            probeFitStillValid_ = false;
            if (sceneBuilt_) resetAccumulation();
        }

void VulkanRenderer::Impl::setSplatDepthAov(SplatDepthMode mode) {
            if (mode == splatDepthMode_) return;
            const bool wasOn = splatDepthAovAllocated();
            splatDepthMode_ = mode;
            // Only the STATISTIC changed: it rides the per-frame UBO flags, and
            // reallocating the render extent for it would stall the device for
            // a bit that costs nothing to flip.
            if (wasOn == splatDepthAovAllocated()) return;
            // ensureHybridResources only recreates the G-buffer images when the
            // EXTENT changed, and this toggle changes a FORMAT decision at the
            // same extent — so without this the AOV image stays whatever size
            // it was first allocated at (1x1, silently, for the whole run).
            // Same poke, for the same reason, as the MSAA sample-count change.
            // Primary only: a secondary view's AOV image is 1x1 either way,
            // because splats are never drawn into one.
            primaryView().rasterGbufs[0].width = 0;
            // The AOV image is allocated with the render-extent resources
            // (1x1 when off, full-res when on), so the toggle has to go back
            // through the same reallocation the render scale and the G-buffer
            // MSAA toggle use — including the mid-frame deferral, since the
            // images the in-flight command buffer names must not be freed
            // under it.
            if (frameState_ != FrameState::Idle) {
                pendingRenderScaleRealloc_ = true;// shares the reallocation gate
                return;
            }
            vkDeviceWaitIdle(ctx->device());
            reallocateRenderExtentResources();
        }

void VulkanRenderer::Impl::beginCommandRecording(VkCommandBuffer cb) {
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
            gpuTimings_->beginFrame(cb, currentFrame);
            recordRayCountClear(cb);
        }

bool VulkanRenderer::Impl::beginDeferredFrame(Object3D& scene, Camera& camera) {
            // Which projection this frame shades through. Read by the uploads
            // (parallel-ray packing, jitter placement) and by DoF, which has no
            // meaning without a lens. Stamped before the first upload below.
            view().orthoFrame_ = camera.is<OrthographicCamera>();

            VkDevice d = ctx->device();
            // ALONE in its own scope, deliberately: this is the one number that
            // says whether the CPU is the wall or is merely waiting for the GPU,
            // and folding the retire drain or the query readback into it would
            // put CPU work (or, worse, a second GPU wait) under a label that is
            // read as "GPU back-pressure".
            {
                THREEPP_CPUPROF("frame.0_fenceWait");
                // Checked: a lost device returns here at once, and recording
                // on as if the fence had signaled reuses a command buffer and
                // descriptors still pending, so the error surfaces frames
                // later at whatever submit comes next (a lidar trace, say).
                const Waiting waiting;
                check(vkWaitForFences(d, 1, &inFlight[currentFrame], VK_TRUE, UINT64_MAX),
                      "vkWaitForFences(frame)");
            }
            // Fence signaled ⇒ frame (frameSerial_ - kFramesInFlight) is
            // GPU-complete (this slot's previous occupant). Reclaim every
            // resource retired by that frame or earlier before touching this
            // slot's buffers/descriptors. See VulkanRetireQueue.hpp.
            {
                THREEPP_CPUPROF("frame.0a_retireDrain");
                drainRetireQueue();
            }
            // Fence has signaled → the previous render that wrote into this
            // frame's query pool has retired. Read it now, before we reset
            // the pool and re-record. Result is stored in gpuTimings_ for
            // the public getter to read.
            // Its own phase, not part of the fence wait: every pair is fetched
            // with VK_QUERY_RESULT_WAIT_BIT (GpuTimings.cpp), so "returns
            // immediately because the fence already signaled" is an assumption,
            // and a separate key is what makes it checkable.
            {
                THREEPP_CPUPROF("frame.0b_queryReadback");
                gpuTimings_->readBack(currentFrame, pendingCpuEnsureSceneMs_);
                readRayCounts(currentFrame);
            }
            // Same fence, same reasoning, for the DisplacedMesh (FFT water)
            // CPU height mirrors. Each ocean update ensureSceneBuilt queued
            // this frame copies its height field into readback slot
            // currentFrame once recorded below; the slot's PREVIOUS occupant
            // (kFramesInFlight frames ago) is what the fence just retired, so
            // its copy is whole — mirror it now, before this frame's record
            // reuses the slot. Taken at stage time (ensureSceneBuilt, before
            // this wait) the memcpy raced the in-flight frames' copies, and
            // sampleHeight() returned a field whose age and tearing depended
            // on host pacing; this is a fixed kFramesInFlight-frame latency.
            // Nothing in the frame reads the mirrors, and they are megabytes:
            // copied beside the draw build, further down.
            const auto mirrorSeas = [this] {
                THREEPP_CPUPROF("frame.0d_seaMirror");
                for (auto& [dmPtr, stPtr, tsec] : pendingDisplacedDeforms_) {
                    (void)tsec;
                    mirrorDisplacedHeightfields(*dmPtr, *stPtr);
                }
            };

            // Apply any setter requests deferred from mid-frame. setRenderScale
            // / resetAccumulation issue vkDeviceWaitIdle + reallocate descriptor
            // pool / clear images — both unsafe with an open cmd buffer in the
            // prior frame. We're past the fence wait now so the GPU is idle for
            // *this* slot at minimum; vkDeviceWaitIdle below drains the rest.
            // A temporal reset's one-shot BLAS rebuild is latched here, for
            // THIS frame's refit sites (VulkanCoreImpl::blasRebuildThisFrame_).
            blasRebuildThisFrame_ = forceBlasRebuild_;
            forceBlasRebuild_     = false;
            // The water's mirror view: added, re-sized or removed here, so the
            // view change it asks for is applied in the block below.
            updateWaterMirror(camera);
            if (pendingRenderScaleRealloc_ || pendingAccumulationReset_ || pendingViewChanges_ ||
                pendingProbeCascades_ >= 0) {
                vkDeviceWaitIdle(d);
                if (pendingRenderScaleRealloc_) {
                    reallocateRenderExtentResources();// also rewrites deferred descriptors
                    pendingRenderScaleRealloc_ = false;
                }
                if (pendingProbeCascades_ >= 0) {
                    // Ahead of the accumulation reset it asks for, so that
                    // reset is taken here too.
                    const uint32_t count = static_cast<uint32_t>(pendingProbeCascades_);
                    pendingProbeCascades_ = -1;
                    applyProbeCascades(count);
                }
                // Views added / removed since the last frame. Same reasoning as
                // the two above: the caller asked mid-frame, we act here. Ahead
                // of the reset below, so a reset asked in the same gap as an
                // add_view reaches the new view (forEachLiveView skips a view
                // still pending creation).
                if (pendingViewChanges_) applyPendingViewChanges();
                if (pendingAccumulationReset_) {
                    // Every live view: the reset is a per-view act (each view
                    // owns its histories) and the device is idle here.
                    forEachLiveView([&] { clearGbufImages(); });
                    pendingAccumulationReset_ = false;
                }
            }
            // The fisheye side views' DLSS features, after the views exist and
            // the primary's DLSS state is settled for this frame.
            syncSideViewDlss();
            syncGiHalfImages();

            uint32_t imageIndex = 0;
            // Third place the CPU can block on something that is not the CPU:
            // with only kFramesInFlight swapchain images this waits for the
            // presentation engine to release one. Own key, so a compositor stall
            // cannot be read as CPU work — or as fence-wait back-pressure.
            // (Free after the first frame per slot on a suppressed-present
            // swapchain — there is no presentation engine in that picture.)
            VkResult acq;
            {
                THREEPP_CPUPROF("frame.0c_acquire");
                acq = acquireOrReuseSwapchainImage(imageIndex);
            }
            if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
                recreateSwapchainAndDescriptors();
                return false;
            }
            if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
                check(acq, "vkAcquireNextImageKHR");
            }
            frameImageIndex_ = imageIndex;

            {
                THREEPP_CPUPROF("frame.1_uboUpdates");
                updateCameraUbo(currentFrame, camera);
                std::memcpy(probeCamPos_, camera.matrixWorld->elements.data() + 12, sizeof(probeCamPos_));
                // The lights are packed after the environment refresh below:
                // the extracted environment sun is one of them, and it belongs
                // to the environment this frame shades with, not the last one's.
                updateFogUbo(currentFrame, scene, camera);
                updateCloudUbo(currentFrame);
                uploadDownwash(currentFrame);
            }
            // Safe to write motionMatBuffers[currentFrame] now that the
            // inFlight[currentFrame] fence has been signaled — the GPU has
            // finished its previous use of this slot.
            computeAndUploadMotionMatrices(currentFrame, camera, lastVisibleEntries_);
            // Same fence guarantee covers materialDescsBuffers[currentFrame].
            // ensureSceneBuilt staged any material-value change in
            // matTable_ and marked the record ranges it patched; flush this
            // slot's ranges now (the other slot flushes when its frame comes
            // around, which is why the pending set is PER SLOT).
            flushMaterialDescsIfDirty(currentFrame);
            // Swaying instanced meshes (VulkanCoreSway.cpp): ahead of the
            // moved stamp below, which counts a leaning instance as moving
            // while the wind moves, and of the culls, which read their widened
            // bounds; the upload and the TLAS refit it stages come before the
            // frame's descriptor writes and prepareTlasGen.
            syncSway(scene);
            prepareSway(currentFrame);
            // Stamp per-entry MOVED state (meshMovedBits_, finalized in
            // ensureSceneBuilt) into GeometryDesc._pad so the reflection/GI ray-hit
            // handler can tell when it reflects a MOVING object and reset its
            // temporal history, and the reproject guards can reject history
            // inherited from a moving mesh (a moving reflected object can't be
            // temporally integrated — the surface reproject tracks the SURFACE,
            // not the moving content, so it smears into a ghost trail).
            // STICKY: "moved" holds for kMovedStickyFrames after the last actual
            // change. A fixed-substep integrator under variable dt produces render
            // frames with ZERO substeps — the driven car's transform stalls for a
            // frame, the per-frame bit drops, and every _pad-gated guard goes
            // inert for exactly that frame: the car's reflection slips into the
            // vacated road's history and fades out as an intermittent ghost
            // AFTERIMAGE of the car ("blinks" under engine jank, never on a
            // smooth gravity roll). Only re-uploads on a 0↔1 transition (the
            // countdown is host-side), so a settled scene still pays nothing.
            markRepaintedEmissiveMaps();
            {
                THREEPP_CPUPROF("frame.B_movedSticky");
                constexpr uint32_t kMovedStickyFrames = 30;
                if (meshMovedSticky_.size() < geomDescsCached_.size())
                    meshMovedSticky_.resize(geomDescsCached_.size(), 0u);
                // Fast skip: with no moved bits set this frame AND no live
                // countdowns, every sticky value stays 0 and every flag bit
                // stays as-is — the walk is a no-op. Settled scenes (the
                // common case) pay one word-scan instead of O(entries).
                bool anyMoved = swayMoving_ || swayPoseChanged_;
                for (const uint32_t w : meshMovedBits_)
                    if (w != 0u) { anyMoved = true; break; }
                if (anyMoved || stickyActiveCount_ > 0u) {
                    bool changed = false;
                    uint32_t active = 0;
                    // An entry's flag is set while it counts down and clear
                    // otherwise: this walk writes it as the count starts and as
                    // it runs out, and whoever fills or copies a row leaves the
                    // two in step. Only there is a GeometryDesc touched. For the
                    // descs alone a forest of 300k entries with 20k movers paid
                    // ~1 ms, and a range where the wind moves the grass, 199k
                    // entries, 0.6 to 1.3 ms. After the entries were laid out
                    // anew the walk visits them all once.
                    const bool all = stickyWalkSpansVersion_ != spansVersion_;
                    stickyWalkSpansVersion_ = spansVersion_;
                    const size_t n = geomDescsCached_.size();
                    size_t blockEnd = 0;
                    uint32_t blockMoved = 0u;
                    for (size_t i = 0; i < n; ++i) {
                        if (i == blockEnd) {
                            // The next 32, a word of the bit masks: passed over
                            // whole where none moved and none counts down.
                            blockEnd = std::min(n, i + 32u);
                            blockMoved = movedWord(i >> 5u);
                            if (blockMoved == 0u && !all) {
                                uint32_t counting = 0u;
                                for (size_t k = i; k < blockEnd; ++k) counting |= meshMovedSticky_[k];
                                if (counting == 0u) {
                                    i = blockEnd - 1u;
                                    continue;
                                }
                            }
                            // Nor is there anything to do where all have moved and
                            // did so the frame before: what sways in the wind.
                            if (blockMoved == ~0u && !all && blockEnd == i + 32u && placedWord(i >> 5u) == 0u) {
                                uint32_t less = 0u;
                                for (size_t k = i; k < blockEnd; ++k) less |= meshMovedSticky_[k] ^ kMovedStickyFrames;
                                if (less == 0u) {
                                    active += 32u;
                                    i = blockEnd - 1u;
                                    continue;
                                }
                            }
                        }
                        bool movedNow = ((blockMoved >> (i & 31u)) & 1u) != 0u;
                        // A placed row (its slot handed to another object) is
                        // that object's first frame there, not a move: it is
                        // not moving, whatever the slot's last owner was doing.
                        bool placed = false;
                        if (movedNow && entryPlaced(i)) {
                            movedNow = false;
                            placed = true;
                            meshMovedSticky_[i] = 0u;
                        }
                        const bool was = meshMovedSticky_[i] > 0u;
                        if (!movedNow && !was && !all && !placed) continue;
                        if (movedNow) meshMovedSticky_[i] = kMovedStickyFrames;
                        else if (was) --meshMovedSticky_[i];
                        const uint32_t moved = meshMovedSticky_[i] > 0u ? kGeomFlagMoved : 0u;
                        if (moved) ++active;
                        if ((moved != 0u) == was && !all && !placed) continue;
                        // kGeomFlagMoved only: the other bits of GeometryDesc::flags
                        // must survive the stamp.
                        const uint32_t nf = (geomDescsCached_[i].flags & ~kGeomFlagMoved) | moved;
                        if (geomDescsCached_[i].flags != nf) {
                            geomDescsCached_[i].flags = nf;
                            // Range marked at the write, ascending, so a cohort of
                            // grains that all start (or all settle) together is one
                            // range rather than one whole-array resend. A scattered
                            // enough set promotes itself back to whole-array inside
                            // DescDirtyRanges::mark.
                            markGeomDescsDirty(static_cast<uint32_t>(i));
                            markDrawRowFlags(i);
                            changed = true;
                        }
                    }
                    stickyActiveCount_ = active;
                    if (changed) {
                        ++drawInputsVersion_;// kInstFlagMoving transitions reshape DrawInfo
                    }
                }
            }
            // Same fence guarantee covers geometryDescsBuffers[currentFrame]:
            // a lean patch of geomDescsCached_ marked geomDescsDirty_ in
            // ensureSceneBuilt; landing the flush here — post-fence,
            // pre-record — keeps this frame's GeometryDescs consistent with
            // this frame's TLAS without any device stall.
            flushGeometryDescsIfDirty(currentFrame);
            // Hybrid raster prepass: lazy-create resources on first use,
            // refresh attachments on resize. Must run after
            // computeAndUploadMotionMatrices so the descriptor rewrite picks
            // up the populated motionMat buffer for this frame, and before
            // the chains below, which assume the resources exist.
            {
                THREEPP_CPUPROF("frame.2_ensureHybridRes");
                ensureHybridResources();
            }
            // Virtualized geometry: cluster hierarchies that finished building are uploaded and geometry that needs
            // one is sent to the builder, before the draw build below decides which records draw from clusters.
            {
                THREEPP_CPUPROF("frame.2c_virtualGeometry");
                pumpVirtualization();
            }
            // Chains that read the same scene and write disjoint state:
            // the frustum cull (tags every entry with `inFrustum`), the
            // per-frame camera VPs (curr jittered, curr unjittered, prev
            // unjittered) and the DrawInfo + indirect-cmd build the gbuf
            // pass consumes, in that order; and the seas' height mirrors
            // (mirrorSeas, above). They run at once (THREEPP_VK_CPU_TASKS=0:
            // one after the other). The view's shadow maps are fitted further
            // down, after this frame's lights are packed.
            const bool forkMirrors = vulkan::par::tasksOn() && !pendingDisplacedDeforms_.empty();
            const auto drawChain = [&] {
                cullEntriesAgainstFrustum(camera);
                {
                    THREEPP_CPUPROF("frame.2_ensureHybridRes");
                    uploadRasterCameraUbo(currentFrame, camera);
                }
                buildIndirectDrawData(currentFrame);
            };
            vulkan::par::tasks(forkMirrors, drawChain, mirrorSeas);
            // GPU per-instance world matrices — the producer half only; nothing
            // above or below reads its output yet (stage 1 of
            // plans/gpu-driven-instances.md). Placed after ensureHybridResources
            // because that is where instExpand_ is created, and inside the
            // post-fence window because it writes this slot's host-mapped pools
            // and this slot's descriptor set.
            prepareInstanceExpansion(currentFrame);
            // The draw records' dispatch reads the world buffer the expansion
            // just sized and this slot's DrawInfo / command buffers, both final
            // now (buildIndirectDrawData above): its set is written here.
            prepareDrawGen(currentFrame);
            // The cluster passes' runs, the view's numbers and this slot's descriptors: the records they read are
            // final now.
            prepareClusterPass(currentFrame, camera);
            countTriangles();
            prepareTlasGen(currentFrame);
            // ParticleField position rings + FieldDesc SSBO. Same site for the
            // same reason (R6): this writes this slot's host-visible buffers,
            // and phase 1's descriptor write lands here too.
            aimSpray(camera);
            prepareParticleFields(currentFrame);
            // Splat reflection volumes (plans/splat-volume-reflections.md).
            // Beside prepareParticleFields because it is the same kind of work
            // for the same reason (R6): it writes THIS slot's host-visible UBO
            // and can rewrite this slot's descriptor set, and both are legal
            // only inside the post-fence window.
            //
            // The plan names collectSplatClouds' syncClouds call as the site,
            // for the ordering it guarantees — a cloud uploaded this frame is
            // BAKED before the UBO names it. That ordering still holds here
            // (collectSplatClouds runs before renderFrame in the same render()
            // call), and this site adds the guarantee that one cannot give:
            // syncClouds runs BEFORE the inFlight[currentFrame] fence wait, so
            // writing this slot's UBO or descriptor set there would touch
            // resources the GPU may still be reading.
            updateSplatVolumeUbo(currentFrame);
            // F4: the billboard glow chain, which prepareParticleFields has just
            // told us whether any field wants. Created here rather than during
            // recording so the one-off pipeline compile and image allocation
            // land in the prepare window like every other lazy resource.
            ensureFieldBillboardGlow();
            // The billboard HDR layer's targets (BillboardHdrLayer), for the
            // primary and every secondary view, once a visible field has a
            // billboard representation; nothing for a scene without one.
            ensureFieldBillboardHdrLayer();
            {
                THREEPP_CPUPROF("frame.I3_uploadMovedBits");
                uploadMeshMovedBits(currentFrame);
            }
            // Same fence guarantees emissiveTriBuffers[currentFrame] is no
            // longer in use; rebuild the per-frame CDF and rewrite the emissive
            // binding if the buffer grew.
            if (buildAndUploadEmissiveTris(currentFrame, lastVisibleEntries_)) {
                // Keep the deferred pass's emissive binding fresh when the
                // per-frame buffer grows. EVERY view: growth destroyed the old
                // buffer outright, and the secondary views record against
                // this same slot later this frame — a secondary's set left
                // stale names freed memory (an intermittent device-lost once
                // VMA recycles the block, not a visual glitch). Safe to
                // rewrite here: the slot's fence has signaled, and the
                // secondaries ride the same submission.
                THREEPP_CPUPROF("frame.2c_descRefresh");
                forEachLiveView([&] {
                    if (view().deferredShade_) {
                        view().deferredShade_->rewriteEmissive(currentFrame,
                                                        emissiveTriBuffers[currentFrame].handle);
                    }
                });
                if (primaryView().deferredShade_) {
                    probeGI_->rewriteEmissive(currentFrame,
                                              emissiveTriBuffers[currentFrame].handle);
                    if (pathTracer_)
                        pathTracer_->rewriteEmissive(currentFrame,
                                                     emissiveTriBuffers[currentFrame].handle);
                }
            }
            // Same key as above: the registry sums a name across call sites, and
            // both of these are "a descriptor/env refresh landed in this frame".
            // The env branch drains the device and clears the G-buffer, so a
            // single occurrence is one enormous outlier — that is exactly what a
            // windowed mean is for.
            envHistoryCap_ = 0.f;// set below when the environment moves a step
            if (refreshEnvTextureFromScene(scene)) {
                THREEPP_CPUPROF("frame.2c_descRefresh");
                // Env is a primary radiance source — can't reproject, so this
                // path already wipes the temporal histories (a vkDeviceWaitIdle
                // + clearGbufImages) to cold-start next frame.
                // Drain FIRST so the all-slots descriptor rewrite lands while the
                // device is idle (both FIF sets safe to touch), and flush the
                // retire queue (refreshEnvTextureFromScene retired the old env
                // images) now that nothing references them.
                vkDeviceWaitIdle(ctx->device());
                flushRetireQueue();
                // EVERY view. The old env images were just retired and freed;
                // a secondary whose descriptor still names them samples freed
                // memory, which reads as a black sky rather than as a crash.
                forEachLiveView([&] {
                    rewriteDeferredDescriptors();
                    clearGbufImages();
                });
                // The splat sets too: collectSplatClouds ran BEFORE this frame
                // began and wrote them against the env image retired above —
                // on the very first frame that is the default 1x1 env, freed
                // by the flush while this frame's splat dispatch is still to
                // be recorded. setEnvironment's dirty flag only rewrites at
                // the NEXT syncClouds, one frame too late.
                if (splat_)
                    splat_->rewriteEnvironment(envImage.view, envImage.sampler,
                                               envImage.mipLevels);
            } else if (envKnobsSeenValid_ && vulkan::SceneEnvKnobs::fromScene(scene) != envKnobsSeen_) {
                // scene.environmentRotation / environmentIntensity / the
                // background knobs changed. A jump is to every temporal
                // accumulator the same event as a new environment (a primary
                // radiance source moved), so it gets the same drain + history
                // wipe on every view. A step (a fade, a turning sky) keeps them
                // and shortens them instead (envHistoryCap): wiping would stall
                // the device and leave every frame of the animation on one
                // sample. The probe grid takes the fast blend a light step gets
                // either way. (The lights are packed from the scene below, so
                // this compares against its own copy of the knobs.)
                const auto knobs = vulkan::SceneEnvKnobs::fromScene(scene);
                if (knobs.jumpedFrom(envKnobsSeen_)) {
                    THREEPP_CPUPROF("frame.2c_descRefresh");
                    vkDeviceWaitIdle(ctx->device());
                    forEachLiveView([&] { clearGbufImages(); });
                } else {
                    envHistoryCap_ = vulkan::envHistoryCap(knobs.lightingRateFrom(envKnobsSeen_));
                }
                probeFastBlendFrames_ = kProbeFastBlendFrames;
            }
            envKnobsSeen_      = vulkan::SceneEnvKnobs::fromScene(scene);
            envKnobsSeenValid_ = true;

            // The lights UBO, packed now that refreshEnvTextureFromScene has
            // settled the environment: the one-sun policy reads the sun it
            // extracted (or cleared) THIS frame. Packed before the refresh, the
            // first frame after an environment change carried the previous
            // environment's sun, one frame of light from a sky no longer there,
            // which every temporal accumulator then started from.
            {
                THREEPP_CPUPROF("frame.1_uboUpdates");
                updateLightsUbo(currentFrame, scene, camera);
            }
            // The view's shadow maps (ShadowMode::ShadowMaps): the fit, the
            // caster list and the UBO, or the dummies back in its deferred set.
            // Here, and no earlier: they are fitted to the sun and the lamp
            // slots just packed. Fitted to the frame before's, a light that
            // moved had its shadow a frame behind it, and the first frame none.
            prepareShadowMaps(camera);

            // Per-FIF deferred-descriptor refresh: a material texture swapped in
            // place (refreshDirtyMaterialTextures) marked all FIF sets dirty.
            // This slot's fence signaled at the top of the frame, so rewrite ONLY
            // its set now — the other slot refreshes when its frame comes around.
            // No-op if the env path above already did an all-slots rewrite.
            if (cloudsEnabled_) ensureCloudNoise();
            if (deferredDescDirty_[currentFrame]) {
                THREEPP_CPUPROF("frame.2c_descRefresh");
                // Per-view sets, one scene-wide cause: the swapped texture is
                // in the bindless array every view's set points at.
                forEachLiveView([&] {
                    rewriteDeferredDescriptors(static_cast<int>(currentFrame));
                });
            }

            // THREEPP_VK_CPU_VIEWS: the secondary views' prep starts here, on
            // the pool, and runs while this thread begins the command buffer
            // and builds the primary's passes; addSecondaryViewPasses takes
            // its results. Here, and no earlier: their shadow maps fit to this
            // frame's sun and lamp slots (updateLightsUbo, above), and the
            // descriptor refreshes above write their sets. Off, or on a frame
            // whose views cannot prepare at once, the views prepare one after
            // the other in addSecondaryViewPasses, as before.
            {
                THREEPP_CPUPROF("frame.J9s_viewPrepStart");
                secondaryPrepStarted_ = vulkan::par::viewsOn() && startSecondaryViewPrep(camera);
            }

            // Per-frame hook: CPU readbacks (e.g. auto-exposure histogram) that are
            // safe only after the current slot's prior GPU work is retired (fence above).
            {
                THREEPP_CPUPROF("frame.3_onBeginHook");
                const double now = frameNowSec();
                const float  dt  = (lastFrameTime_ > 0.0)
                                   ? static_cast<float>(now - lastFrameTime_) : 0.016f;
                lastFrameTime_ = now;
                onBeginDeferredFrame(currentFrame, dt);
            }
            {
                THREEPP_CPUPROF("frame.3a_cbBegin");
                vkResetCommandBuffer(cmdBuffers[currentFrame], 0);
                beginCommandRecording(cmdBuffers[currentFrame]);
                overlayPass_->beginFrame(currentFrame);
                uiPass_->beginFrame(currentFrame);
                uiLast_.clear();// of a frame that was never finished
                log::setFrame(frameSerial_);
                logShadowModeIfChanged();
                // The Sky's bake, when refreshEnvTextureFromScene marked one:
                // mip 0 and the prefiltered mips of the env image, rewritten
                // in place ahead of every pass of this frame that samples it
                // (the secondaries ride the same submission).
                if (envIsSky && skyBakePending_) {
                    THREEPP_CPUPROF("frame.3b_skyBake");
                    skyBake_->record(cmdBuffers[currentFrame], skyBaked_, envSunExtractionWanted());
                    skyBakePending_ = false;
                }
                // A background colour that faded a step, likewise in place.
                if (envColourPending_) {
                    recordEnvColour(cmdBuffers[currentFrame]);
                    envColourPending_ = false;
                }
                // (2026-09-06: a global ALL_COMMANDS barrier here, ordering
                // each frame after everything the queue held, was tried against
                // the GPU-load frame difference and changed nothing: 0/9 loaded
                // cells either way. The difference is not a cross-frame GPU
                // hazard on this queue. Not kept; it would only cost overlap.)
            }
            // The whole frame is ONE render graph: the primary view (from the
            // frame graph's head passes — instance expansion, the ParticleField
            // emitter, counts and density scatter — on), every secondary view,
            // then the record tail. It is built in full first and recorded
            // once, so the barriers between views, and between the views and
            // the tail, come from the passes' declarations like every other.
            // Each view's passes open with a "view" pass (addViewEnterPass).
            auto& g = frameGraph_;
            g.reset();
            // frame.J_record: the primary's build here, plus the recording of
            // every pass below (executeGraph). INCLUSIVE of
            // frame.M3_instExpandRec (the head passes' recording) and of
            // frame.L_tlasRefitDispatch (and therefore of
            // frame.H_uploadTlasInst inside it), which the frame graph's head
            // and tlas passes reach. Those are reported as detail rows; only ONE
            // of {frame.J_record} / {M3, L, H} belongs in a phase sum.
            {
                THREEPP_CPUPROF("frame.J_record");
                // Detail row: the primary's pass-list build alone (the
                // recording of every pass is frame.J2_execute below).
                THREEPP_CPUPROF("frame.J1_graphBuild");
                addViewEnterPass(g, primaryView());
                waterMirrorSrc_ = &camera;// addWaterMirrorPasses mirrors it
                addPrimaryViewPasses(g, imageIndex);
                waterMirrorSrc_ = nullptr;
            }

            // Every secondary view, into the same graph and therefore the same
            // command buffer and submission. They share this frame's TLAS/BLAS,
            // lights, materials and textures — only the genuinely per-camera
            // work is repeated. After the primary so the shared scene is fully
            // built by the passes before theirs, and before the capture /
            // event-camera / composite tail, all of which are the primary's.
            // frame.J9_secondaryViews is their per-camera CPU work and build;
            // their recording is inside frame.J_record.
            // NOTE, for anyone reading frame.C_frustumCull / frame.D_buildIndirect
            // on a multi-view scene: this re-enters both, so those two keys ALREADY
            // sum primary + every secondary under one name. Single-view scenes
            // return immediately here and are unaffected.
            bool anySecondary = false;
            {
                THREEPP_CPUPROF("frame.J9_secondaryViews");
                anySecondary = addSecondaryViewPasses(g);
            }

            // The record tail after the views: scene capture, frame interop,
            // the event camera and the view composite (a frame that uses none
            // of them adds no pass). It records as the primary.
            // One key for the whole record tail's build (those and the
            // screen-space sprite overlay): individually these are early-outs
            // on a scene that uses none of them, and the point of the key is
            // that the books close, not that each is attributable.
            {
                THREEPP_CPUPROF("frame.4_recordTail");
                if (anySecondary) addViewEnterPass(g, primaryView());
                addPostViewTailPasses(g, imageIndex);
            }
            {
                THREEPP_CPUPROF("frame.J_record");
                THREEPP_CPUPROF("frame.J2_execute");// detail row: the recording alone
                executeGraph(cmdBuffers[currentFrame], g, "frame");
            }
            // The primary for what follows the graph (the overlay below, HUD
            // render() calls, readbacks).
            enterView(primaryView());
            // The same key again: the registry sums a name across call sites.
            THREEPP_CPUPROF("frame.4_recordTail");

            // Screen-space sprite auto-overlay, after the graph: the same
            // self-synchronising recorder as a HUD render() call, from GENERAL
            // back to GENERAL. Takes the main scene's census for
            // Sprites with screenSpace=true and composites them through
            // an internal ortho camera derived from the swapchain extent —
            // no user code beyond setting the flag on the sprite.
            // OverlayPass::record short-circuits when no eligible sprites
            // are found, so the typical no-sprite case pays nothing.
            const VkExtent2D extPT = ctx->swapchainExtent();
            if (!screenSpaceCam_) {
                screenSpaceCam_ = OrthographicCamera::create(
                        0.f, float(extPT.width), float(extPT.height), 0.f,
                        0.1f, 10.f);
                screenSpaceCam_->position.z = 1.f;
            } else {
                screenSpaceCam_->left   = 0.f;
                screenSpaceCam_->right  = float(extPT.width);
                screenSpaceCam_->top    = float(extPT.height);
                screenSpaceCam_->bottom = 0.f;
                screenSpaceCam_->updateProjectionMatrix();
            }
            screenSpaceCam_->layers = camera.layers;// sees what the camera sees
            overlayPass_->record(frameCb(), currentFrame, frameImageIndex_,
                                 scene, sceneCensus(scene).sprites, *screenSpaceCam_, /*screenSpaceOnly=*/true);
            return true;
        }

bool VulkanRenderer::Impl::beginFrameOrthoOnly(Object3D& scene) {
            VkDevice d = ctx->device();
            // DISTINCT names from the deferred path's, even though it is the same
            // fence ring and the same swapchain: the registry keys on the string,
            // so reusing frame.0_fenceWait here would silently merge two code
            // paths into one number.
            {
                THREEPP_CPUPROF("frame.0y_fenceWaitOrtho");
                const Waiting waiting;
                check(vkWaitForFences(d, 1, &inFlight[currentFrame], VK_TRUE, UINT64_MAX),
                      "vkWaitForFences(frame, ortho)");
            }
            // Same retire reclaim as beginDeferredFrame (the ortho-only frame
            // path shares the fence ring). See VulkanRetireQueue.hpp.
            drainRetireQueue();
            gpuTimings_->readBack(currentFrame, pendingCpuEnsureSceneMs_);
            readRayCounts(currentFrame);

            uint32_t imageIndex = 0;
            VkResult acq;
            {
                THREEPP_CPUPROF("frame.0z_acquireOrtho");
                acq = acquireOrReuseSwapchainImage(imageIndex);
            }
            if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
                recreateSwapchainAndDescriptors();
                return false;
            }
            if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
                check(acq, "vkAcquireNextImageKHR");
            }
            frameImageIndex_ = imageIndex;

            vkResetCommandBuffer(cmdBuffers[currentFrame], 0);
            VkCommandBuffer cb = cmdBuffers[currentFrame];
            beginCommandRecording(cb);
            overlayPass_->beginFrame(currentFrame);
            uiPass_->beginFrame(currentFrame);
            uiLast_.clear();
            log::setFrame(frameSerial_);

            // UNDEFINED → TRANSFER_DST, vkCmdClearColorImage, TRANSFER_DST → GENERAL.
            const VkImage img = ctx->swapchainImages()[imageIndex];
            VkImageSubresourceRange range{};
            range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            range.levelCount = 1;
            range.layerCount = 1;
            {
                VkImageMemoryBarrier2 b{};
                b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                b.srcStageMask  = kAcquireWaitStages;// chain to the acquire wait
                b.srcAccessMask = 0;
                b.dstStageMask  = VK_PIPELINE_STAGE_2_CLEAR_BIT;
                b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = img;
                b.subresourceRange = range;
                VkDependencyInfo dep{};
                dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dep.imageMemoryBarrierCount = 1;
                dep.pImageMemoryBarriers = &b;
                vkCmdPipelineBarrier2(cb, &dep);
            }
            // Encode into the swapchain's display (sRGB) space. The swapchain is a
            // plain UNORM image and this clear bypasses the shader's linearToSRGB,
            // so a color-managed (linear) clear color must be encoded here to match
            // shaded pixels. No-op when ColorManagement is disabled (legacy raw).
            // A Scene's background colour replaces the clear colour at alpha 1,
            // as GLBackground does; the deferred path's solid-bg bypass shows
            // the same colour through the same sRGB encode.
            Color cc;
            float ca = clearAlpha;
            cc.copy(clearColor);
            if (auto* sc = dynamic_cast<Scene*>(&scene); sc && sc->background.isColor()) {
                cc.copy(sc->background.color());
                ca = 1.f;
            }
            ColorManagement::workingToColorSpace(cc, SRGBColorSpace);
            VkClearColorValue cv{};
            cv.float32[0] = cc.r;
            cv.float32[1] = cc.g;
            cv.float32[2] = cc.b;
            cv.float32[3] = ca;
            vkCmdClearColorImage(cb, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &cv, 1, &range);
            {
                VkImageMemoryBarrier2 b{};
                b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                b.srcStageMask  = VK_PIPELINE_STAGE_2_CLEAR_BIT;
                b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                b.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                  VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                                  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                b.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                  VK_ACCESS_2_TRANSFER_READ_BIT |
                                  VK_ACCESS_2_TRANSFER_WRITE_BIT |
                                  VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = img;
                b.subresourceRange = range;
                VkDependencyInfo dep{};
                dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dep.imageMemoryBarrierCount = 1;
                dep.pImageMemoryBarriers = &b;
                vkCmdPipelineBarrier2(cb, &dep);
            }
            return true;
        }

void VulkanRenderer::Impl::endFrame() {
            if (frameState_ == FrameState::Idle) return;

            const uint32_t imageIndex = frameImageIndex_;
            VkCommandBuffer cb = frameCb();

            // EVERY frame.K* phase is OUTSIDE cpuFrameMs: endFrame() runs from the
            // Canvas frame-end callback (see the constructor), i.e. after render()
            // has already returned and already stamped cpuFrameMs. And because
            // cpuprof::Registry::endFrame() fires at the tail of render(), these
            // samples land in the NEXT window — fine for a windowed mean, wrong for
            // reconciling one frame.
            {
                THREEPP_CPUPROF("frame.K1_endRecord");
                recordOverlayAndPresentTransition(cb, imageIndex);
                recordRayCountCopy(cb);
                // Closes the whole-command-buffer GPU bracket opened in
                // GpuTimings::beginFrame; must be the last recorded command.
                gpuTimings_->endFrameTotal(cb, currentFrame);
                check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
                gpuTimings_->finishRecord();
            }

            VkSemaphoreSubmitInfo waitInfo{};
            waitInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
            waitInfo.semaphore = imageAvailable[currentFrame];
            // Must cover EVERY stage that first touches the swapchain image. The
            // presentation engine's release is only ordered against the stages
            // named here, and these stage chains are independent of each other —
            // waiting at RAY_TRACING alone (as this used to) ordered nothing,
            // because raygen no longer writes the swapchain: the first touches are
            // the UNDEFINED->GENERAL transition (COMPUTE|TRANSFER dst), the clear /
            // blit paths (TRANSFER, which subsumes CLEAR/COPY/BLIT), the TAA and
            // upscale stores (COMPUTE) and the overlay/ImGui dynamic-rendering
            // passes (COLOR_ATTACHMENT_OUTPUT). Deliberately not ALL_COMMANDS, so
            // the frame's offscreen work still overlaps the acquire. The first
            // barrier on the image must name these same stages as its source
            // (kAcquireWaitStages), or its transition is not behind this wait.
            waitInfo.stageMask = kAcquireWaitStages;

            // Per-IMAGE, not per-frame: safe to re-signal only once this image
            // index has been re-acquired, which is exactly when the prior
            // present's wait on it is guaranteed consumed (see the member note).
            VkSemaphoreSubmitInfo signalInfo{};
            signalInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
            signalInfo.semaphore = renderFinished[imageIndex];
            signalInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

            VkCommandBufferSubmitInfo cbInfo{};
            cbInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
            cbInfo.commandBuffer = cb;

            // Suppressed presents (headless canvas) change BOTH semaphores, and
            // for spec reasons rather than tidiness:
            //  - imageAvailable is a BINARY semaphore signalled by the acquire.
            //    Each acquire signals it once, so only the frame that follows an
            //    acquire may wait on it; a second wait would never be satisfied.
            //    On a pinned slot that is the slot's FIRST frame only.
            //  - renderFinished exists solely for the present to wait on. With no
            //    present nothing ever waits, so signalling it again next frame
            //    would signal an already-signalled binary semaphore
            //    (VUID-vkQueueSubmit2-semaphore-03868). Drop the signal instead.
            // The inFlight fence is unchanged and remains what orders the slot's
            // reuse of the image and of every per-frame buffer.
            const bool suppressPresent = ctx->presentSuppressed();
            // Shown through DXGI, a frame waits for Direct3D's copy of the picture
            // its image held, and Direct3D's copy of this one waits for the frame.
            vulkan::DxgiSwapchain* const dxgi = ctx->dxgi();
            if (dxgi) {
                waitInfo   = dxgi->waitCopied(imageIndex, kAcquireWaitStages);
                signalInfo = dxgi->signalDrawn();
            }
            VkSubmitInfo2 submit{};
            submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
            submit.waitSemaphoreInfoCount = dxgi || acquireSemPending_[currentFrame] ? 1u : 0u;
            submit.pWaitSemaphoreInfos = &waitInfo;
            submit.commandBufferInfoCount = 1;
            submit.pCommandBufferInfos = &cbInfo;
            submit.signalSemaphoreInfoCount = suppressPresent ? 0u : 1u;
            submit.pSignalSemaphoreInfos = &signalInfo;
            // Reset here, right before the submit that signals it, and nowhere
            // earlier: a check() that throws anywhere between the frame-begin
            // wait and this point (Python catches it as a RuntimeError and calls
            // render() again) must leave the fence signalled, or the next
            // frame-begin waits on it with UINT64_MAX for good.
            check(vkResetFences(ctx->device(), 1, &inFlight[currentFrame]), "vkResetFences(frame)");
            // Separate from present, deliberately: a submit that stalls means
            // driver-side command translation, a present that stalls means the
            // compositor. Different diagnoses, so different keys.
            {
                THREEPP_CPUPROF("frame.K2_submit");
                check(vkQueueSubmit2(ctx->graphicsQueue(), 1, &submit, inFlight[currentFrame]),
                      "vkQueueSubmit2");
            }
            acquireSemPending_[currentFrame] = false;// consumed by the submit above
            swapImagesHoldFrame_ = true;

            // Advance serial + slot together, only on a SUBMITTED frame. A
            // failed acquire returns before endFrame(), so serial never runs
            // ahead of slot — keeping the retire queue's serial↔slot fence
            // invariant exact (VulkanRetireQueue.hpp). Here, before the present,
            // not after: a present error that throws must find this frame
            // closed, or the next render() records into and resubmits a command
            // buffer still pending.
            ++frameSerial_;
            // The scene-built dump runs before the first frame records, so the
            // per-frame tables (draw info, indirect commands, motion matrices)
            // do not exist yet: dump once more after a few frames.
            if (frameSerial_ == 8) {
                static const bool memDump = vulkan::env::flag("THREEPP_VK_MEMDUMP");
                if (memDump) dumpMemoryStats("frame-8");
            }
            // Same cadence for the 3D-overlay line cache's lastTouch clock, so
            // its stale sweep has a monotonic reference. It previously sat at 0
            // forever, which made every entry look freshly touched and meant the
            // cache only ever grew.
            ++overlayFrameCounter_;
            sweepLineGeomCache();
            currentFrame  = (currentFrame + 1) % kFramesInFlight;
            frameState_   = FrameState::Idle;

            if (dxgi) {
                using Ms = std::chrono::duration<float, std::milli>;
                const float cpuMs = Ms(std::chrono::steady_clock::now() - frameEnded_).count() - static_cast<float>(Waiting::totalMs - waitedBefore_);
                {
                    THREEPP_CPUPROF("frame.K3_present");
                    dxgi->present(imageIndex);
                }
                revealWindow();
                // A window that has another size by now: its next picture gets it.
                int w = 0, h = 0;
                glfwGetFramebufferSize(static_cast<GLFWwindow*>(canvas.windowPtr()), &w, &h);
                const VkExtent2D shown = ctx->swapchainExtent();
                if (w > 0 && h > 0 && (static_cast<uint32_t>(w) != shown.width || static_cast<uint32_t>(h) != shown.height)) {
                    needsResize = true;
                }
                // Here, and not when the next frame begins: the loop reads its
                // input and its clock after this, so what the next picture shows
                // is as new as it can be. With more windows than one each waits as
                // its frame begins, or every window in the loop would cost it a
                // refresh.
                if (vulkan::DxgiSwapchain::windows() == 1) {
                    THREEPP_CPUPROF("frame.K4_waitForScreen");
                    waitForScreen();
                }
                const auto now = std::chrono::steady_clock::now();
                if (gpuTimings_->supported() && frameEnded_ != std::chrono::steady_clock::time_point{}) {
                    const uint32_t before = presentDepth_.ahead();
                    const uint32_t ahead  = presentDepth_.update({cpuMs, gpuTimings_->frameWorkMs(), Ms(now - frameEnded_).count()},
                                                                 dxgi->refreshMs(), dxgi->oneAheadMs());
                    if (ahead != before) {
                        THREEPP_LOG(vulkan::kLogFrame, Debug) << "pictures ahead of the screen: " << ahead << ", at frame " << frameSerial_;
                    }
                }
                frameEnded_   = now;
                waitedBefore_ = Waiting::totalMs;
            }

            // Suppressed: nothing to present to. The image stays app-owned in
            // PRESENT_SRC (recordOverlayAndPresentTransition left it there,
            // which is what readRGBPixels expects), and this slot re-renders
            // into the same image next time round.
            if (!suppressPresent && !dxgi) {
                VkPresentInfoKHR pi{};
                pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
                pi.waitSemaphoreCount = 1;
                pi.pWaitSemaphores = &renderFinished[imageIndex];
                VkSwapchainKHR sc = ctx->swapchain();
                pi.swapchainCount = 1;
                pi.pSwapchains = &sc;
                pi.pImageIndices = &imageIndex;

                // Brace the present ALONE. With vsync off this should be near
                // zero; if it is not, the present mode is a confound for every
                // fps number measured through this renderer.
                VkResult pr;
                {
                    THREEPP_CPUPROF("frame.K3_present");
                    pr = vkQueuePresentKHR(ctx->presentQueue(), &pi);
                }
                if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR) {
                    needsResize = true;// the surface has changed: the next render() follows it
                } else if (pr != VK_SUCCESS) {
                    check(pr, "vkQueuePresentKHR");
                }
                // The first frame is in the swapchain: the window has pixels.
                revealWindow();
            }

            // Cap to keep `subIdx = sampleIndex * spp + s` (deferred_shade.comp)
            // from overflowing uint32. With spp ≤ 256, cap at 2^24 leaves headroom
            // (16M·256 ≈ 4G, just under uint32 max). The previous 65535 cap froze
            // the blue-noise jitter and Halton sequence after ~18 min at 60 fps,
            // causing the per-pixel FC=4096 running mean to slowly absorb the
            // single deterministic sample — image visibly resets from converged
            // toward biased noise. 16M ≈ 75 hours at 60 fps, no longer reachable.
            if (sampleIndex < (1u << 24)) ++sampleIndex;
        }

bool VulkanRenderer::Impl::dlssAvailableOrPending() {
#if defined(THREEPP_WITH_DLSS)
            if (dlssPending_) return dlss_ && dlss_->available();
            return dlssActive_;
#else
            return false;
#endif
        }

bool VulkanRenderer::Impl::dlssOnOrPending() {
#if defined(THREEPP_WITH_DLSS)
            return dlssEnabled_ && dlssAvailableOrPending();
#else
            return false;
#endif
        }

bool VulkanRenderer::Impl::dlssRrAvailableOrPending() {
#if defined(THREEPP_WITH_DLSS)
            return dlssAvailableOrPending() && dlss_ && dlss_->rayReconstructionAvailable();
#else
            return false;
#endif
        }

void VulkanRenderer::Impl::resolveUpscalers() {
            // Only between frames: what is made here is wired into descriptor
            // sets an open frame has bound.
            if (frameState_ != FrameState::Idle) return;
            bool wantDlss = false;
            bool wantFsr  = false;
#if defined(THREEPP_WITH_DLSS)
            wantDlss = dlssPending_ && dlssEnabled_;
#endif
#if defined(THREEPP_WITH_FSR)
            // FSR is the upscaler to use and has no context yet: DLSS is off,
            // could not be created, or (below) has just failed to be.
            wantFsr = !fsr_ && fsrEnabled_ && !wantDlss && !useDlss();
#endif
            if (!wantDlss && !wantFsr) return;

            // Nothing is in flight before the first frame; a setDlss(true) or
            // setFsr(true) made later gets here with frames still on the GPU.
            vkDeviceWaitIdle(ctx->device());
            // The primary's: a reallocation of a secondary view can be what
            // gets here first.
            ViewScope primary(*this, primaryView());
#if defined(THREEPP_WITH_DLSS)
            if (wantDlss) {
                // DLSS feature at the display extent. NGX feature creation
                // records GPU init work: one-shot submit+wait. On NGX failure
                // (non-RTX GPU / old driver) dlssActive_ stays false and the
                // FSR/TAA fallback runs.
                dlssPending_ = false;
                VkCommandBuffer initCb = beginOneShot();
                dlssActive_ = dlss_->create(initCb,
                                            ctx->swapchainExtent().width,
                                            ctx->swapchainExtent().height,
                                            renderExtent().width,
                                            renderExtent().height);
                endAndSubmitOneShot(initCb, "DLSS feature create");
                dlssResetNext_ = true;
                vulkan::startupMark("dlss feature");
#if defined(THREEPP_WITH_FSR)
                wantFsr = !fsr_ && fsrEnabled_ && !useDlss();
#endif
            }
#endif
#if defined(THREEPP_WITH_FSR)
            if (wantFsr) {
                // FSR upscaler context at the display (swapchain) extent. FSR
                // stores the display extent at create time but takes the
                // render extent per dispatch. An FSR context beside a running
                // DLSS feature could never dispatch (useFsr() requires
                // !useDlss()), which is why it is made only here (~60 MB
                // committed).
                fsr_ = std::make_unique<vulkan::FsrUpscaler>(*ctx, kFramesInFlight);
                fsrActive_ = fsr_->create(ctx->swapchainExtent().width,
                                          ctx->swapchainExtent().height);
                fsrResetNext_ = true;
                vulkan::startupMark("fsr");
            }
#endif
            // The post chain was wired with no upscaler: give it the HDR
            // output either one writes through (allocated once, see
            // rewriteBloomDescriptors).
            if (fsrActiveForHdrPlumbing()) rewriteBloomDescriptors();
            if (view().taa_) view().taa_->invalidateHistory();
            markMaterialTextureSetsDirty();// the jitter gate follows the upscaler in use
        }

void VulkanRenderer::Impl::applyDlssRayReconstruction() {
#if defined(THREEPP_WITH_DLSS)
            const auto& shade = primaryView().deferredShade_;
            // Whether RR would run if the knob said so.
            const bool canRun = denoiseActive() && useDlss() && dlss_ && dlss_->rayReconstructionAvailable();
            if (dlssRrRequested_ && canRun && !dlss_->rayReconstructionValid()) {
                // About to start: DLSS SR draws until the RR shade is compiled.
                if (shade && !shade->switchReady({.rayRecon = true, .giHalf = false, .shadowMaps = shadeReadsMaps(primaryView()), .fast = fastMode_})) {
                    dlssRrEnabled_ = false;
                    return;
                }
            } else if (!dlssRrRequested_ && useDlssRayReconstruction()) {
                // Turned off: RR runs on until the plain shade is compiled.
                if (shade && !shade->switchReady({.rayRecon = false, .giHalf = giHalfWanted(), .shadowMaps = shadeReadsMaps(primaryView()), .fast = fastMode_})) return;
            }
            if (dlssRrEnabled_ == dlssRrRequested_) return;
            dlssRrEnabled_ = dlssRrRequested_;
            dlssResetNext_ = true;
            if (primaryView().taa_) primaryView().taa_->invalidateHistory();
#endif
        }

bool VulkanRenderer::Impl::giHalfWanted() const {
            // Not with the denoiser off (its deterministic gather; the fast mode), nor where the probe
            // tap is the visible surface's indirect light
            // (THREEPP_VK_PROBE_FINAL_GATHER=0).
            return giHalfAllowed_ && denoiseActive() && ctx->rayQuerySupported() &&
                   (!probeGI_ || !probeGIEnabled_ || probeGI_->finalGather());
        }

void VulkanRenderer::Impl::applyGiHalfRes() {
            const bool want = giHalfWanted();
            if (want == giHalfRes_) return;
            // Under Ray Reconstruction the primary's kernel is the same either way.
            const auto& shade = primaryView().deferredShade_;
            if (shade && !useDlssRayReconstruction() && !shade->switchReady({.giHalf = want, .shadowMaps = shadeReadsMaps(primaryView()), .fast = fastMode_})) return;
            giHalfRes_ = want;
        }

void VulkanRenderer::Impl::applyFastMode() {
            // A device without ray query draws without the rays as it is.
            const bool want = fastModeRequested_ && ctx->rayQuerySupported();
            if (want == fastMode_) return;
            fastMode_ = want;// what the other settings come to with it
            const auto& shade = primaryView().deferredShade_;
            const bool rr = dlssRrWanted(), half = giHalfWanted();
            if (shade && !shade->switchReady({.rayRecon = rr, .giHalf = half && !rr,
                                              .shadowMaps = shadeReadsMaps(primaryView()), .fast = want})) {
                fastMode_ = !want;
                return;
            }
            // In the same frame: the kernels are compiled for the two together.
            giHalfRes_ = half;
#if defined(THREEPP_WITH_DLSS)
            dlssResetNext_ = true;
#endif
#if defined(THREEPP_WITH_FSR)
            fsrResetNext_ = true;
#endif
            for (auto& v : views_) {
                cutViewHistory(*v);
#if defined(THREEPP_WITH_DLSS)
                v->dlss.resetNext = true;
#endif
            }
        }

void VulkanRenderer::Impl::syncDlssRayReconstruction() {
#if defined(THREEPP_WITH_DLSS)
            if (!dlss_ || !dlssActive_) return;
            // An RR evaluate failure streak: release the feature so the code
            // below recreates it at the current extents, from the same heal
            // budget SR's self-heal spends; once that is gone RR is given up
            // until the next display resize or preset change, and SR runs.
            if (dlss_->rayReconstructionFailing()) {
                vkDeviceWaitIdle(ctx->device());
                if (dlssHealTries_ < 3) {
                    ++dlssHealTries_;
                    dlss_->destroyRayReconstruction();
                } else {
                    dlss_->giveUpRayReconstruction();
                }
                dlssResetNext_ = true;
                if (view().taa_) view().taa_->invalidateHistory();
            }
            // The DLSSD feature follows the knob, DLSS itself and the render
            // extent (RR is created at the render size; see DlssUpscaler).
            const bool wanted = dlssRrWanted();
            const VkExtent2D render = renderExtent();
            // The shade's guide images follow the same state (ensureRrGuides):
            // render-sized while RR runs, 1x1 otherwise.
            const auto& g0 = view().rasterGbufs[0];
            const VkExtent2D guides = wanted ? render : VkExtent2D{1u, 1u};
            const bool guidesStale = g0.rrDiffuseAlbedo.width != guides.width ||
                                     g0.rrDiffuseAlbedo.height != guides.height;
            const bool featureStale = dlss_->rayReconstructionNeedsSync(wanted, render.width, render.height);
            if (!featureStale && !guidesStale) return;
            vkDeviceWaitIdle(ctx->device());// what is being replaced may still be in flight
            if (guidesStale && ensureRrGuides()) rewriteDeferredDescriptors();
            if (!featureStale) return;
            if (wanted) {
                VkCommandBuffer initCb = beginOneShot();
                dlss_->createRayReconstruction(initCb, render.width, render.height);
                endAndSubmitOneShot(initCb, "DLSS-RR feature create");
            } else {
                dlss_->destroyRayReconstruction();
            }
            dlssResetNext_ = true;
            if (view().taa_) view().taa_->invalidateHistory();
#endif
        }

void VulkanRenderer::Impl::fitDof() {
            if (!dofEnabled_ || (dof_->valid() && (dofUpscaled_->valid() || !dofOnUpscaled()))) return;
            // Turned on with frames still on the GPU.
            vkDeviceWaitIdle(ctx->device());
            ViewScope primary(*this, primaryView());
            rewriteBloomDescriptors();
        }

void VulkanRenderer::Impl::advanceHeadlessClock() {
            if (simTimeSec_ >= 0.0 || !ctx || !ctx->presentSuppressed()) return;
            if (headlessClockSec_ < 0.0) {
                headlessClockSec_ = 0.0;
                THREEPP_LOGF(vulkan::kLogFrame, Info, "headless: no sim_time set, so the renderer clock steps "
                                                      "1/60 s per frame");
            } else {
                headlessClockSec_ += 1.0 / 60.0;
            }
        }

void VulkanRenderer::Impl::renderFrame(Object3D& scene, Camera& camera) {
            // "Ortho" here means "route to the 2D overlay path", not "the camera
            // is an OrthographicCamera". With setOrthographicSceneRendering on,
            // a standalone ortho render is a 3D view and belongs on the deferred
            // path; the HUD pattern's second call (a frame already in flight)
            // is unaffected either way — orthoSceneRender() only answers true
            // from Idle.
            const bool isOrtho = camera.is<OrthographicCamera>() && !orthoSceneRender(camera);

            if (frameState_ == FrameState::Idle) {
                if (!preparingTextures_.empty()) dropUnusedPrepared();
                resolveUpscalers();
                // Switches held back while their shade compiles.
                applyGbufferMsaa();
                applyFastMode();
                applyDlssRayReconstruction();
                applyGiHalfRes();
                if (isOrtho) {
                    if (!beginFrameOrthoOnly(scene)) {
                        if (canvas.isInsideAnimateLoop()) frameClosed_ = FrameClosed::Dropped;
                        return;
                    }
                    frameState_ = FrameState::RecordingOrthoOnly;
                    // Standalone 2D render: draw the ortho overlay (Sprites +
                    // Line/LineSegments) now, so a single render(scene, orthoCam)
                    // call produces output. The HUD pattern (a perspective render
                    // first, then ortho) instead reaches OverlayPass::record via the
                    // frame-already-in-flight path below.
                    overlayPass_->record(cmdBuffers[currentFrame], currentFrame, frameImageIndex_,
                                         scene, sceneCensus(scene).sprites, camera, /*screenSpaceOnly=*/false);
                    // A lit material drawn as a flat fill is never what the
                    // caller asked for: it means the ortho camera was a 3D view
                    // and the flag was not set. The picture gives no hint (the
                    // last mesh added simply wins), so say so, once. Not on the
                    // HUD-over-an-open-frame branch below: the flag cannot
                    // change that one, so the advice would be wrong there.
                    static bool warned = false;
                    if (!warned) {
                        if (const Mesh* lit = overlayPass_->litMeshInLastRecord()) {
                            warned = true;
                            THREEPP_LOG(vulkan::kLogOverlay, Warn) << "render() with an OrthographicCamera drew "
                                         "the scene as a 2D overlay: unlit fills in scene order, no "
                                         "depth test, no background texture. Mesh '"
                                      << (lit->name.empty() ? lit->type() : lit->name)
                                      << "' has a lit material, so this camera is probably a 3D "
                                         "view - call setOrthographicSceneRendering(true) "
                                         "(Python: orthographic_scene_rendering = True).";
                        }
                    }
                } else {
#if defined(THREEPP_WITH_DLSS)
                    // Self-heal a sticky NGX evaluate failure (0xBAD00005 after
                    // an extent transition the resize funnel didn't observe):
                    // do automatically what a manual window resize does —
                    // recreate the feature at the CURRENT extents. Rare path,
                    // so the idle is acceptable; bounded tries so a persistent
                    // failure degrades to the FSR/TAA fallback instead of a
                    // recreate/hitch loop (the resize funnel resets the budget).
                    if (dlss_ && dlssActive_ && dlss_->failing()) {
                        if (dlssHealTries_ < 3) {
                            ++dlssHealTries_;
                            vkDeviceWaitIdle(ctx->device());
                            const VkExtent2D disp = ctx->swapchainExtent();
                            VkCommandBuffer initCb = beginOneShot();
                            dlssActive_ = dlss_->create(initCb, disp.width, disp.height,
                                                        renderExtent().width,
                                                        renderExtent().height);
                            endAndSubmitOneShot(initCb, "DLSS feature self-heal recreate");
                            dlssResetNext_ = true;
                            if (view().taa_) view().taa_->invalidateHistory();
                        } else {
                            dlssActive_ = false;// give up until the resize funnel runs again
                            THREEPP_LOGF(vulkan::kLogUpscale, Warn, "DLSS keeps failing to evaluate; it is off until "
                                                                    "the display size or the render scale changes, and "
                                                                    "FSR or TAA upscales instead");
                        }
                    }
                    // A deferred setRenderScale / setGbufferMsaa is applied in
                    // beginDeferredFrame, after this point; the reallocation
                    // funnel syncs RR itself at the new extent, so a sync here
                    // would only create a feature the funnel releases again.
                    if (!pendingRenderScaleRealloc_) syncDlssRayReconstruction();
#endif
                    fitDof();
                    if (!beginDeferredFrame(scene, camera)) {
                        // Dropped at the acquire (out of date): a HUD or pane
                        // render after this one in the iteration must not open
                        // a frame of its own (see frameClosed_).
                        if (canvas.isInsideAnimateLoop()) frameClosed_ = FrameClosed::Dropped;
                        return;
                    }
                    frameState_ = FrameState::RecordingPostShade;
                }
                return;
            }

            // Frame already in flight from a prior render() call this iteration.
            if (!isOrtho) {
                // Split-screen secondary pane: when there is a pane (a scissor
                // rect, or a viewport smaller than the frame with the scissor
                // test off), a second perspective render() composes THIS scene+camera into
                // that region of the open frame, beside the primary
                // deferred-render pane — without touching the accumulation/TLAS
                // state of that pane. The pane is a LIT PANE (OverlayPass): rect
                // cleared to the scene background, meshes depth-tested and
                // sun+ambient shaded, Points/Lines/Sprites on top. A preview,
                // not the deferred pipeline — the editor's camera dock and
                // multiple_scenes' second view read as the same scene under the
                // same sun, but shadows/GI/fog stay a multi-view feature.
                // Without a pane, fall back to the old behavior (finalize
                // the prior frame, restart for this one).
                const VkExtent2D full = ctx->swapchainExtent();
                if (PaneRect sp; paneRect(full.width, full.height, sp) == Pane::Rect) {
                    const uint32_t rx = static_cast<uint32_t>(sp.x);
                    const uint32_t rw = static_cast<uint32_t>(sp.w);
                    const uint32_t rh = static_cast<uint32_t>(sp.h);
                    const uint32_t ry = static_cast<uint32_t>(static_cast<int>(full.height) - (sp.yBottom + sp.h));
                    // Hand the pane the scene's equirect environment so its sky
                    // matches the deferred primary miss. Only a REAL texture:
                    // a background colour (or no env at all) keeps the pane's
                    // verbatim colour clear — the deferred solid-bg bypass
                    // shows that colour display-referred and tone-mapping it
                    // in the pane would make the two views disagree.
                    overlayPass_->setPaneEnvironment(
                            (!envIsDefault && !envIsBgColor && !bgSolid_) ? envImage.view : VK_NULL_HANDLE,
                            envImage.sampler, currentExposure());
                    // The main view's tone map, and lights in GL's units: a
                    // Lambert surface reflects 1/pi of a light's colour x
                    // intensity (Renderer::useLegacyLights: all of it), as
                    // the deferred shade takes ambient light (ambientScale).
                    overlayPass_->setPaneShading(static_cast<uint32_t>(toneMapping_),
                                                 useLegacyLights_ ? 1.f : 1.f / math::PI);
                    overlayPass_->record(frameCb(), currentFrame, frameImageIndex_,
                                         scene, sceneCensus(scene).sprites, camera, /*screenSpaceOnly=*/false, rx, ry, rw, rh);
                    return;
                }
                // User issued a second full-frame perspective render — finalize
                // the prior frame, then re-enter from Idle for the new one.
                endFrame();
                renderFrame(scene, camera);
                return;
            }
            // HUD-style ortho render: append Sprite draws onto the open
            // cmd buffer's swapchain image. Mesh / Line HUD overlays are
            // a follow-up — the no-op branch falls through to here so the
            // present still completes from endFrame().
            overlayPass_->record(frameCb(), currentFrame, frameImageIndex_,
                                 scene, sceneCensus(scene).sprites, camera, /*screenSpaceOnly=*/false);
        }

// ── Multi-view: lifecycle ───────────────────────────────────────────────────
//
// A view is a persistent object. Everything it needs is allocated once, here,
// behind a device drain; from then on rendering it is just a second pass over
// the frame's already-built scene. Nothing in the per-frame path adds, removes
// or resizes a view — per-frame churn of GPU-visible lists means a rebuild +
// vkDeviceWaitIdle every frame, which persistent views exist to avoid.

VulkanRenderer::Impl::ViewContext* VulkanRenderer::Impl::findView(uint32_t handle) {
            for (auto& v : views_) {
                if (v->id != handle) continue;
                // A view awaiting its deferred free is already GONE as far as
                // the public API is concerned. The caller asked for it to be
                // removed; that its memory is released at the next frame
                // boundary is an implementation detail, and letting a readback
                // through in the meantime would hand back labels for a camera
                // the caller believes no longer exists.
                return v->pendingDestroy ? nullptr : v.get();
            }
            return nullptr;
        }

void VulkanRenderer::Impl::createSecondaryViewResources(ViewContext& v) {
            // Runs with `v` as the current view, so every createXxx / rewriteXxx
            // below — all of which were made view-relative in the ViewContext
            // extraction — allocates into this view without knowing it exists.
            // That is the payoff of the extraction: the setup sequence here is
            // the same one the primary runs in the constructor.
            ViewScope scope(*this, v);

            const VkDeviceSize before = vmaAllocatedBytes();

            // The water's mirror view: camera UBOs and a G-buffer, nothing
            // else (the primary's shade reads it; it shades nothing itself).
            if (v.waterMirror) {
                createCameraUbos();
                resetViewSampling();
                ensureHybridResources();
                clearGbufImages();
                v.allocatedBytes = vmaAllocatedBytes() - before;
                return;
            }

            // Colour target: the "swapchain of one" this view's TaaResolve
            // resolves into. Swapchain FORMAT so the entire post/TAA tail
            // writes it exactly as it writes the real swapchain (the shader
            // does its own sRGB encode into a UNORM image — a _SRGB image here
            // would double-encode). GENERAL layout from creation and forever:
            // TAA imageStores it, the readback copies it, nothing else touches
            // it, so there is no transition to get wrong.
            // COLOR_ATTACHMENT is for the F3 ParticleField billboard composite
            // below: a secondary view runs no overlay pass, so the quads are
            // drawn straight onto this image in a render-pass instance of their
            // own. The image STAYS in GENERAL for that too — GENERAL is a legal
            // colour-attachment layout, so the "one layout forever" property
            // this target was given survives the addition intact.
            v.colorTarget = createStorageImage2D(
                    v.outExt.width, v.outExt.height, ctx->swapchainFormat(),
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                    "viewColorTarget");
            // Host-visible landing buffer, allocated with the view rather than
            // per readback, so reading a camera never allocates mid-frame.
            const VkDeviceSize rbBytes =
                    static_cast<VkDeviceSize>(v.outExt.width) * v.outExt.height * 4u;
            v.readbackBuf = createBuffer(
                    ctx->allocator(), ctx->device(), rbBytes,
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                            VMA_ALLOCATION_CREATE_MAPPED_BIT);

            // Camera UBO ring at this view's render extent; its sampling starts.
            createCameraUbos();
            resetViewSampling();

            // G-buffer, raster camera UBOs, raster descriptor pool + sets — all
            // sized from renderExtent(), which now answers with v.renderExt.
            ensureHybridResources();
            // Zero every history of the new view, now that its G-buffer slots
            // exist. Without it the froxel fog history held
            // recycled memory that passed as history (the drone feed's blobs).
            clearGbufImages();

            // This view's own post chain. TaaResolve gets imageCount = 1: its
            // "swapchain" is v.colorTarget, and recordResolve is always called
            // with imageIndex 0. In and out extents are
            // equal for a public view (a plain 1:1 temporal filter); a fisheye
            // side view renders smaller and this resolve upsamples it, as the
            // primary's does without an upscaler. A fisheye side view also
            // takes DLSS while the primary does (syncSideViewDlss); FSR never.
            v.taa_ = std::make_unique<vulkan::TaaResolve>(*ctx, cmdPool, 1u, kFramesInFlight);
            v.taa_->setTransientPool(transientPool_.get(), v.id);
            v.taa_->createImages(v.renderExt.width, v.renderExt.height,
                                 v.outExt.width, v.outExt.height);
            v.bloom_ = std::make_unique<vulkan::BloomPass>(*ctx, cmdPool, kFramesInFlight);
            v.bloom_->setTransientPool(transientPool_.get(), v.id);
            v.bloom_->createImages(v.renderExt.width, v.renderExt.height);
            v.post_ = std::make_unique<vulkan::PostComposite>(*ctx, cmdPool, kFramesInFlight);
            v.deferredShade_ = std::make_unique<vulkan::DeferredShade>(
                    *ctx, kFramesInFlight, [this](Buffer&& b) { retire(std::move(b)); });

            // Descriptor sets. Per-view objects, so these writes cannot touch
            // anything the primary might have in flight.
            rewriteTaaDescriptors();
            rewriteBloomDescriptors();
            rewriteDeferredDescriptors();

            v.allocatedBytes = vmaAllocatedBytes() - before;
        }

void VulkanRenderer::Impl::destroySecondaryViewResources(ViewContext& v) {
            VkDevice d = ctx->device();
            // Same rule as a reallocation, one step harder: the images go away
            // entirely, so an armed export has to be released first.
            invalidateFrameInterop(v.id, "removing the view");
            // Passes first, while the device is alive — they own pipelines,
            // pools, samplers and images of their own.
            v.taa_.reset();
#if defined(THREEPP_WITH_DLSS)
            v.dlss.up.reset();
#endif
            v.dlss.active = false;
            v.post_.reset();
            v.bloom_.reset();
            v.deferredShade_.reset();
            v.shadowMaps_.reset();
            v.bbLayer_.reset();

            {
                ViewScope scope(*this, v);
                destroyRasterGbufImages();
            }

            for (auto& b : v.cameraUbos)         destroyBuffer(ctx->allocator(), b);
            for (auto& b : v.rasterCameraUbos)   destroyBuffer(ctx->allocator(), b);
            for (auto& b : v.drawInfoBuffers)    destroyBuffer(ctx->allocator(), b);
            for (auto& b : v.indirectCmdBuffers) destroyBuffer(ctx->allocator(), b);
            destroyImage2D(ctx->allocator(), d, v.colorTarget);
            destroyBuffer(ctx->allocator(), v.readbackBuf);
            destroyViewReadbacks(v);
            // One pool destroy frees every set allocated from it.
            if (v.rasterDescPool) vkDestroyDescriptorPool(d, v.rasterDescPool, nullptr);
            v.rasterDescPool = VK_NULL_HANDLE;
            // The splat target names images that were just destroyed; hand the
            // slot back so the next view that asks can have it. Its descriptor
            // sets are per (cloud, target) and are rewritten on the claim.
            if (splat_ && v.splatTarget != vulkan::SplatPass::kNoTarget) {
                splat_->releaseTarget(v.splatTarget);
                v.splatTarget = vulkan::SplatPass::kNoTarget;
            }
        }

void VulkanRenderer::Impl::applyPendingViewChanges() {
            // The shared render pass and pipelines are built during the first
            // render(). A view registered before then simply waits — the flag
            // stays set and this runs again next frame.
            if (rasterGbufRenderPass == VK_NULL_HANDLE) return;

            // Destroys first, so a remove+add in the same gap frees before it
            // allocates rather than peaking at both.
            // A water mirror made or freed changes what the primary's shade
            // set names (bindings 94-98): rewritten below, the device drained.
            bool mirrorChanged = false;
            for (size_t i = views_.size(); i-- > 1;) {
                if (!views_[i]->pendingDestroy) continue;
                mirrorChanged = mirrorChanged || views_[i]->waterMirror;
                // Re-anchor BEFORE destroying: curView_ may still point at the
                // view whose storage is about to go away.
                curView_ = views_[0].get();
                if (!views_[i]->pendingCreate)// never got its resources
                    destroySecondaryViewResources(*views_[i]);
                views_.erase(views_.begin() + static_cast<long>(i));
            }
            for (auto& v : views_) {
                if (!v->pendingCreate) continue;
                v->pendingCreate = false;
                mirrorChanged = mirrorChanged || v->waterMirror;
                createSecondaryViewResources(*v);
                THREEPP_LOGF(vulkan::kLogFrame, Debug, "view %u: %ux%u, %.1f MB",
                             v->id, v->outExt.width, v->outExt.height,
                             static_cast<double>(v->allocatedBytes) / (1024.0 * 1024.0));
            }
            // A view whose splat flag was set after it was created: claim its
            // SplatPass target here, where the device is drained, rather than
            // from the setter (which is routinely called mid-frame).
            for (auto& v : views_) {
                if (!v->secondary || !v->splats || !v->bloom_) continue;
                if (v->splatTarget != vulkan::SplatPass::kNoTarget) continue;
                ViewScope scope(*this, *v);
                ensureSplatTarget();
            }
            curView_ = views_[0].get();
            if (mirrorChanged) rewriteDeferredDescriptors();
            pendingViewChanges_ = false;
        }

uint32_t VulkanRenderer::Impl::addViewImpl(Camera& camera, uint32_t width, uint32_t height,
                                           uint32_t renderWidth, uint32_t renderHeight) {
            if (width == 0u || height == 0u) return 0u;
            if (renderWidth == 0u || renderHeight == 0u || renderWidth > width || renderHeight > height) {
                renderWidth  = width;
                renderHeight = height;
            }

            auto v           = std::make_unique<ViewContext>();
            v->secondary     = true;
            v->id            = nextViewId_++;
            v->renderExt     = {renderWidth, renderHeight};
            v->outExt        = {width, height};
            v->region        = {v->renderExt, v->outExt, 0, 0};
            v->camera        = &camera;
            v->cameraUuid    = camera.uuid;
            v->pendingCreate = true;

            const uint32_t id = v->id;
            views_.push_back(std::move(v));
            pendingViewChanges_ = true;
            return id;
        }

bool VulkanRenderer::Impl::removeViewImpl(uint32_t handle) {
            if (handle == 0u) return false;// 0 is the primary; it is not removable
            for (size_t i = 1; i < views_.size(); ++i) {
                if (views_[i]->id != handle || views_[i]->pendingDestroy) continue;
                views_[i]->pendingDestroy = true;
                pendingViewChanges_       = true;
                return true;
            }
            return false;
        }

bool VulkanRenderer::Impl::setViewPausedImpl(uint32_t handle, bool paused) {
            ViewContext* v = findView(handle);
            if (!v || !v->secondary) return false;
            // What the camera saw before the pause is not this moment: a cut.
            if (v->paused && !paused) cutViewHistory(*v);
            v->paused = paused;
            return true;
        }

void VulkanRenderer::Impl::cutViewHistory(ViewContext& v) {
            v.rasterPrevVPValid_     = false;
            v.rasterPrevJitterValid_ = false;
            v.deferredCamPrevValid_  = false;
            if (v.taa_) v.taa_->invalidateHistory();
            // The shade's own: GI, shadows, reflections, AO, fog, clouds. With
            // no previous camera they would look for each surface at its own
            // pixel of the old G-buffer, and find one often enough.
            v.shadeHistoryStale = true;
            v.cloudSkyFrames    = 0;
        }

bool VulkanRenderer::Impl::setViewCameraImpl(uint32_t handle, Camera& camera) {
            ViewContext* v = findView(handle);
            if (!v || !v->secondary) return false;
            // A different camera is a CUT, not a move: its history describes a
            // viewpoint that no longer exists. Drop it rather than reproject
            // across the discontinuity. Compared by uuid, never by pointer —
            // pointers get recycled here, and a recycled Camera* landing on the
            // same address would inherit the previous camera's history.
            if (v->cameraUuid != camera.uuid) cutViewHistory(*v);
            v->camera     = &camera;
            v->cameraUuid = camera.uuid;
            return true;
        }

// ── The fisheye rig ─────────────────────────────────────────────────────────

void VulkanRenderer::Impl::syncSideViewDlss() {
#if defined(THREEPP_WITH_DLSS)
            for (size_t i = 1; i < views_.size(); ++i) {
                ViewContext& v = *views_[i];
                if (!v.lensRigFace || v.pendingCreate || v.pendingDestroy || !v.taa_) continue;
                ViewScope scope(*this, v);
                auto& s = v.dlss;
                // Follow the primary: the side views upscale exactly when it does.
                const bool want = useDlss() && dlss_ && dlssActive_;
                if (!want) {
                    if (s.up) {
                        vkDeviceWaitIdle(ctx->device());
                        s.up.reset();
                        s.active = false;
                        v.taa_->invalidateHistory();
                    }
                    if (ensureRrGuides()) rewriteDeferredDescriptors();// back to 1x1
                    continue;
                }
                if (!s.up) s.up = std::make_unique<vulkan::DlssUpscaler>(*ctx, kFramesInFlight);
                const VkExtent2D disp = v.outExt, render = v.renderExt;
                bool create = !s.active || !s.up->matches(disp.width, disp.height, render.width, render.height);
                if (s.active && s.up->failing()) {
                    // The primary's self-heal, for this feature: recreate a
                    // few times, then fall back to the TAA for this view
                    // (until the rig lays the view out anew).
                    ++s.healTries;
                    create = true;
                }
                if (s.healTries > 3) {
                    s.active = false;
                    create   = false;
                }
                if (create) {
                    vkDeviceWaitIdle(ctx->device());
                    VkCommandBuffer initCb = beginOneShot();
                    s.active = s.up->create(initCb, disp.width, disp.height, render.width, render.height);
                    endAndSubmitOneShot(initCb, "side view DLSS feature create");
                    s.resetNext   = true;
                    s.prevTimeSec = -1.0;
                    v.taa_->invalidateHistory();
                }
                // Ray Reconstruction, as syncDlssRayReconstruction does for
                // the primary: the feature at this view's render size, and
                // its guides (render-sized while RR runs, 1x1 otherwise).
                if (s.active) {
                    if (s.up->rayReconstructionFailing()) {
                        vkDeviceWaitIdle(ctx->device());
                        s.up->giveUpRayReconstruction();
                        s.resetNext = true;
                        v.taa_->invalidateHistory();
                    }
                    const bool rrWanted = dlssRrWanted();
                    const auto& g0      = v.rasterGbufs[0];
                    const VkExtent2D guides = rrWanted ? render : VkExtent2D{1u, 1u};
                    const bool guidesStale  = g0.rrDiffuseAlbedo.width != guides.width ||
                                             g0.rrDiffuseAlbedo.height != guides.height;
                    const bool featureStale = s.up->rayReconstructionNeedsSync(rrWanted, render.width, render.height);
                    if (guidesStale || featureStale) {
                        vkDeviceWaitIdle(ctx->device());
                        if (guidesStale && ensureRrGuides()) rewriteDeferredDescriptors();
                        if (featureStale) {
                            if (rrWanted) {
                                VkCommandBuffer initCb = beginOneShot();
                                s.up->createRayReconstruction(initCb, render.width, render.height);
                                endAndSubmitOneShot(initCb, "side view DLSS-RR feature create");
                            } else {
                                s.up->destroyRayReconstruction();
                            }
                            s.resetNext = true;
                            v.taa_->invalidateHistory();
                        }
                    }
                } else if (ensureRrGuides()) {
                    rewriteDeferredDescriptors();
                }
            }
#endif
        }

VulkanRenderer::Impl::ViewContext* VulkanRenderer::Impl::lensRigFaceView(int face) {
            const uint32_t h = lensRigViews_[face];
            if (h == 0u) return nullptr;
            ViewContext* v = findView(h);
            if (!v || v->pendingCreate || v->pendingDestroy || !v->taa_ || !v->deferredShade_ ||
                v->colorTarget.image == VK_NULL_HANDLE || v->colorTarget.view == VK_NULL_HANDLE) {
                return nullptr;
            }
            return v;
        }

void VulkanRenderer::Impl::updateLensRig(Camera& camera) {
            namespace lr = vulkan::lensrig;
            const auto& pm   = camera.projectionMatrix.elements;
            const bool  want = lens_.model == LensModel::Fisheye && camera.is<PerspectiveCamera>() &&
                              pm[11] != 0.f && ctx != nullptr;
            const VkExtent2D ext = want ? ctx->swapchainExtent() : VkExtent2D{0, 0};
            lensRigWanted_ = want && ext.width > 0 && ext.height > 0;
            if (!lensRigWanted_) {
                for (int f = 0; f < lr::kFaceCount; ++f) {
                    if (lensRigViews_[f] != 0u) removeViewImpl(lensRigViews_[f]);
                    lensRigViews_[f] = 0u;
                }
                return;
            }

            // The output camera's normalized intrinsics, as buildSensorParams
            // derives them (no overscan: a fisheye never takes one).
            const float normK[4] = {0.5f * pm[0], 0.5f * pm[5], 0.5f * (1.f - pm[8]), 0.5f * (1.f + pm[9])};
            const bool  same     = lensRigLens_ == lens_ && lensRigExt_.width == ext.width &&
                              lensRigExt_.height == ext.height && lensRigNormK_[0] == normK[0] &&
                              lensRigNormK_[1] == normK[1] && lensRigNormK_[2] == normK[2] &&
                              lensRigNormK_[3] == normK[3];
            if (!same) {
                lensRigLayout_ = lr::layout(lens_, normK, ext.width, ext.height);
                lensRigLens_   = lens_;
                lensRigExt_    = ext;
                for (int i = 0; i < 4; ++i) lensRigNormK_[i] = normK[i];
            }

            // The camera's world pose as it stands now, parents included: the
            // side views must look from exactly where the primary does this
            // frame, or a camera riding a moving vessel tears at the seams.
            camera.updateWorldMatrix(true, false);
            // Near and far from the projection itself (2n/(r-l) etc. do not
            // carry them): P10 = -(f+n)/(f-n), P14 = -2fn/(f-n).
            const float nearP = pm[14] / (pm[10] - 1.f);
            const float farP  = pm[14] / (pm[10] + 1.f);
            lensRigNear_      = nearP;
            lensRigFar_       = farP;

            for (int f = 0; f < lr::kFaceCount; ++f) {
                const bool needed = (lensRigLayout_.faceMask & (1u << f)) != 0u;
                const lr::FaceRect& r = lensRigLayout_.faces[f];
                // The side views shade at the primary's render scale and their
                // own TAA resolves upsample them to full size, so a fisheye
                // frame's cost falls with setRenderScale as a pinhole's does.
                // While the primary runs DLSS each side view runs its own
                // (syncSideViewDlss), at these extents.
                const VkExtent2D sw = ctx->swapchainExtent(), pr = primaryRenderExtent();
                const float      sx = sw.width ? float(pr.width) / float(sw.width) : 1.f;
                const float      sy = sw.height ? float(pr.height) / float(sw.height) : 1.f;
                auto renderOf = [&](VkExtent2D out) {
                    return VkExtent2D{std::max(8u, std::min(out.width, uint32_t(float(out.width) * sx + 0.5f))),
                                      std::max(8u, std::min(out.height, uint32_t(float(out.height) * sy + 0.5f)))};
                };
                if (lensRigViews_[f] != 0u) {
                    // Keep a view whose size is still close enough: a field that
                    // creeps (a zoom) re-aims it every frame and only re-creates
                    // it when it is too small, or more than a third too large,
                    // or when the render scale moved.
                    const VkExtent2D have = lensRigViewExt_[f];
                    const VkExtent2D want = renderOf(have);
                    const bool fits = needed && have.width >= r.width && have.height >= r.height &&
                                      have.width * 3u <= r.width * 4u + 8u && have.height * 3u <= r.height * 4u + 8u &&
                                      want.width == lensRigViewRender_[f].width &&
                                      want.height == lensRigViewRender_[f].height;
                    if (!fits) {
                        removeViewImpl(lensRigViews_[f]);
                        lensRigViews_[f] = 0u;
                    }
                }
                if (!needed) continue;

                auto& cam = lensRigCams_[f];
                if (!cam) cam = std::make_unique<PerspectiveCamera>();
                if (lensRigViews_[f] == 0u) {
                    lensRigViewExt_[f]    = {r.width, r.height};
                    lensRigViewRender_[f] = renderOf(lensRigViewExt_[f]);
                    lensRigViews_[f]      = addViewImpl(*cam, r.width, r.height, lensRigViewRender_[f].width,
                                                        lensRigViewRender_[f].height);
                    if (ViewContext* nv = findView(lensRigViews_[f])) nv->lensRigFace = true;
                }

                // Pose: the camera's, turned onto the face's axis. The face's
                // image basis (x right, y down, z forward) maps to a camera
                // frame (x right, y up, looking down -z) by flipping y and z.
                const lr::Basis& b = lr::kBasis[f];
                Matrix4 rot;
                rot.makeBasis(Vector3(b.r[0], -b.r[1], -b.r[2]),
                              Vector3(-b.dn[0], b.dn[1], b.dn[2]),
                              Vector3(-b.f[0], b.f[1], b.f[2]));
                Matrix4 world = *camera.matrixWorld;
                world.multiply(rot);
                world.decompose(cam->position, cam->quaternion, cam->scale);
                cam->layers = camera.layers;// sees what the camera sees
                cam->nearPlane = nearP;
                cam->farPlane  = farP;
                // The off-axis frustum the layout gave this face, in its own
                // tan units (v grows downward, a camera's y upward).
                cam->projectionMatrix.makePerspective(r.u0 * nearP, r.u1 * nearP, -r.v0 * nearP, -r.v1 * nearP,
                                                      nearP, farP);
                cam->projectionMatrixInverse.copy(cam->projectionMatrix).invert();
            }
        }

// ── Multi-view: per-frame recording ─────────────────────────────────────────

void VulkanRenderer::Impl::enterView(ViewContext& v) {
            curView_ = &v;
            gpuTimings_->setSuppressed(v.secondary);
        }

void VulkanRenderer::Impl::addViewEnterPass(rg::RenderGraph& g, ViewContext& v) {
            // The passes from here to the next view pass are tagged with the
            // view's public handle (0 for the primary): FrameTimings::passes
            // reports a row per pass per view under it.
            g.setGroup(v.id);
            g.addPass(v.waterMirror ? "view.waterMirror" : v.secondary ? "view.secondary" : "view.primary",
                      [this, &v](VkCommandBuffer) { enterView(v); });
        }

bool VulkanRenderer::Impl::addSecondaryViewPasses(rg::RenderGraph& g) {
            if (views_.size() < 2u) return false;

            // The views' prep, when it ran on the pool (startSecondaryViewPrep).
            const bool prepped = secondaryPrepStarted_;
            if (prepped) {
                THREEPP_CPUPROF("frame.J9w_viewPrepJoin");
                joinSecondaryViewPrep();
            }

            bool any = false;

            for (size_t i = 1; i < views_.size(); ++i) {
                ViewContext& v = *views_[i];
                // pendingCreate → no resources yet; pendingDestroy → going away
                // at the next frame boundary, so don't spend a frame on it.
                if (v.pendingCreate || v.pendingDestroy || v.paused) continue;
                if (!v.camera || !v.taa_ || !v.deferredShade_) continue;

                enterView(v);
                Camera& cam = *v.camera;

                if (!prepped) {
                    // Per-camera CPU work. Everything world-space — the TLAS/BLAS
                    // build, deformers, lights, materials, motion matrices, the
                    // emissive CDF — was already done once for this frame by the
                    // primary and is deliberately NOT repeated.
                    cam.updateMatrixWorld(true);
                    v.orthoFrame_ = cam.is<OrthographicCamera>();
                    updateCameraUbo(currentFrame, cam);
                    // Sizes/creates this view's G-buffer on the first frame and is
                    // a cheap no-op after (the extent never changes for a view).
                    ensureHybridResources();
                    // The primary's two chains (renderFrame), for this view, at
                    // once (THREEPP_VK_CPU_TASKS=0: one after the other), the
                    // span bounds first as there.
                    const bool forkChains = vulkan::par::tasksOn() && v.shadowMaps_ != nullptr;
                    if (forkChains && cullWouldWalk(cam)) boxSpansForCull();
                    vulkan::par::tasks(
                            forkChains,
                            [&] {
                                cullEntriesAgainstFrustum(cam);
                                uploadRasterCameraUbo(currentFrame, cam);
                                buildIndirectDrawData(currentFrame);
                            },
                            [&] { prepareShadowMaps(cam); });
                }

                addViewEnterPass(g, v);
                any = true;

                // G-buffer passes, first in this view's run of passes. The
                // hybrid debug-view resolve is primary-only
                // (addPrimaryViewPasses).
                addGbufferPasses(g);

                const VkExtent2D ext   = v.outExt;
                const VkExtent2D ptExt = v.renderExt;
                const float exposure   = currentExposure();
                uint32_t exposureBits;
                std::memcpy(&exposureBits, &exposure, sizeof(exposureBits));
                const float preExp = preExposure();

                // Shade → splats → post as one render graph, like the
                // primary's. Splats only if this view asked for them
                // (setViewSplats), on this view's own SplatPass target, at the
                // same place in the frame (sceneHdr still linear HDR, the
                // G-buffer depth it tests against final). Built-in TAA tail
                // only — no DLSS, no FSR, no DoF, no overlay, no lens/sensor
                // stage: all of those are primary-only by scope. imageIndex 0:
                // this view's TaaResolve was built against a one-image
                // "swapchain" that is v.colorTarget.
                addSceneDispatchPasses(g);
                addSplatPasses(g);
                addUpscaleAndPostPasses(g, /*imageIndex=*/0u, ext, ptExt, exposureBits, preExp,
                                        /*secondary=*/true);
                // ── ParticleField billboards, per view ─────────────────────
                // The one piece of the primary's post-TAA overlay a secondary
                // DOES take, and deliberately: embers and rain are scene
                // content, so a CameraSensor pointed at a campfire has to see
                // them, whereas a wireframe gizmo or a HUD sprite genuinely is
                // a primary-view garnish. The rest of that pass (MSAA inject,
                // resolve, the shared overlayMs* images, overlayInjectSet_)
                // stays primary-only for the reason recordOverlayDepthPrepass spells
                // out — it is SHARED state and a secondary resizing it
                // corrupts the open command buffer.
                addSecondaryFieldBillboardPasses(g);
            }

            // Back to the primary for the tail's build (its recording gets the
            // same from the tail's own "view" pass).
            enterView(primaryView());
            return any;
        }

// ── Multi-view: every view's prep at once (THREEPP_VK_CPU_VIEWS) ─────────────
//
// The serial loop above prepares view after view: camera UBOs, the cull, the
// draw records and the shadow maps of view 1, then of view 2, each after the
// primary's whole build. Each of those preps reads the shared scene and
// writes its own view, so they run at once here, on the pool, and beside the
// frame thread's own work up to the graph build of the views (the fence, the
// command buffer, the primary's passes). What they do share is handled where
// it lives: the span bounds are derived before (boxSpansForCull), the span
// draw cache and the shadow static-set generation are taken under their
// locks, the stable ids are only read (a view that meets an object without
// one is built again on the frame thread, in view order), the draw
// statistics are counted per view, and every output the passes read is the
// view's own (ViewContext::prepOut).
//
// Work that creates resources stays on the frame thread: a frame on which a
// view would create its G-buffer or its shadow maps, or whose cameras share a
// subtree (a camera's matrices are rewritten by its own prep), prepares in
// the serial loop instead.
bool VulkanRenderer::Impl::startSecondaryViewPrep(Camera& primaryCamera) {
            if (views_.size() < 2u) return false;
            auto& list = secondaryPrepViews_;
            list.clear();
            for (size_t i = 1; i < views_.size(); ++i) {
                ViewContext& v = *views_[i];
                if (v.pendingCreate || v.pendingDestroy || v.paused) continue;
                if (!v.camera || !v.taa_ || !v.deferredShade_) continue;
                list.push_back(&v);
            }
            if (list.empty()) return false;

            // One camera per view, none inside another's subtree: a view's
            // prep updates its camera's world matrices and its children's.
            const auto within = [](const Object3D* o, const Object3D* root) {
                for (; o != nullptr; o = o->parent)
                    if (o == root) return true;
                return false;
            };
            for (const ViewContext* a : list) {
                if (within(&primaryCamera, a->camera) || within(a->camera, &primaryCamera)) return false;
                for (const ViewContext* b : list)
                    if (a != b && within(b->camera, a->camera)) return false;
            }

            // What would create resources, created now or the frame declined:
            // the G-buffer and camera rings (ensureHybridResources: a no-op
            // once the view has them), the shadow dummies, and maps of the
            // sizes this frame asks for.
            ensureShadowDummies();
            const bool shadowMaps = shadowMapsActive() && rasterDsLayout != VK_NULL_HANDLE;
            const auto sizes      = shadowMapSizes();
            const bool anyMap     = sizes.cascades != 0u || sizes.spots != 0u || sizes.points != 0u;
            bool ready = true;
            bool walk  = false;
            for (ViewContext* v : list) {
                ViewScope scope(*this, *v);
                ensureHybridResources();
                if (shadowMaps && anyMap &&
                    (!v->shadowMaps_ || shadowPipeline_ == VK_NULL_HANDLE || !v->shadowMaps_->ready(currentFrame, sizes)))
                    ready = false;
                // Its world matrices for the cull's frustum, as the serial loop
                // updates them before its prep (the prep does again).
                v->camera->updateMatrixWorld(true);
                walk = walk || cullWouldWalk(*v->camera);
            }
            if (!ready) return false;
            if (walk) boxSpansForCull();

            std::vector<std::function<void()>> jobs;
            jobs.reserve(list.size());
            for (ViewContext* v : list) {
                jobs.emplace_back([this, v] {
                    vulkan::par::ContextScope scope(v);
                    THREEPP_CPUPROF("frame.J9a_viewPrep");
                    v->prepDrawStats   = {};
                    v->prepIdsReadOnly = true;
                    v->prepIdMiss      = false;
                    Camera& cam    = *v->camera;
                    v->orthoFrame_ = cam.is<OrthographicCamera>();
                    updateCameraUbo(currentFrame, cam);
                    vulkan::par::tasks(
                            vulkan::par::tasksOn() && v->shadowMaps_ != nullptr,
                            [&] {
                                cullEntriesAgainstFrustum(cam);
                                uploadRasterCameraUbo(currentFrame, cam);
                                buildIndirectDrawData(currentFrame);
                            },
                            [&] { prepareShadowMaps(cam); });
                });
            }
            secondaryPrep_.start(std::move(jobs));
            return true;
        }

void VulkanRenderer::Impl::joinSecondaryViewPrep() {
            secondaryPrep_.join();
            secondaryPrepStarted_ = false;
            // In view order: a view whose build met an object without a
            // stable id is built again here, where the id is handed out, and
            // its draw statistics are counted.
            for (ViewContext* v : secondaryPrepViews_) {
                v->prepIdsReadOnly = false;
                if (v->prepIdMiss) {
                    THREEPP_CPUPROF("frame.J9r_viewPrepRebuild");
                    v->prepIdMiss    = false;
                    v->prepDrawStats = {};// the rebuild counts into drawStats_ itself
                    vulkan::par::ContextScope scope(v);
                    buildIndirectDrawData(currentFrame);
                }
                drawStats_ += v->prepDrawStats;
            }
        }

bool VulkanRenderer::Impl::setViewSensorSurfacesImpl(uint32_t handle, bool enabled) {
            ViewContext* v = findView(handle);
            // The primary never rasterizes sensor-only geometry, so there is no
            // handle 0 case to grant: refuse rather than pretend.
            if (!v || !v->secondary) return false;
            v->sensorSurfaces = enabled;
            return true;
        }

bool VulkanRenderer::Impl::setViewSplatsImpl(uint32_t handle, bool enabled) {
            ViewContext* v = findView(handle);
            // The primary always draws splats, so there is nothing to grant on
            // handle 0: refuse rather than pretend.
            if (!v || !v->secondary) return false;
            // A call that repeats the value costs nothing: applications set it every frame.
            const bool changed = v->splats != enabled;
            v->splats = enabled;
            if (!changed) return true;
            v->splatRefused = false;
            // Claiming a target slot resizes a shared buffer and writes
            // descriptor sets, so it happens where addView's own resources do —
            // next frame boundary, post-fence, device drained (a device wait,
            // so only asked for when a slot is there to claim).
            if (enabled && v->splatTarget == vulkan::SplatPass::kNoTarget) {
                uint32_t held = 0;
                for (const auto& other : views_)
                    if (other->secondary && other->splatTarget != vulkan::SplatPass::kNoTarget) ++held;
                if (held < vulkan::SplatPass::kMaxTargets - 1u) {
                    pendingViewChanges_ = true;
                } else {
                    v->splatRefused = true;
                    THREEPP_LOG(vulkan::kLogSplat, Warn) << "setViewSplats: no free splat target ("
                                                         << vulkan::SplatPass::kMaxTargets - 1
                                                         << " secondary views already hold one); view "
                                                         << v->id << " renders without splats";
                }
            }
            return true;
        }

bool VulkanRenderer::Impl::setViewDisplayRectImpl(uint32_t handle, int x, int y, int w, int h) {
            ViewContext* v = findView(handle);
            if (!v || !v->secondary) return false;
            v->displayed = w != 0 && h != 0;
            v->dispX = x;
            v->dispY = y;
            v->dispW = w;
            v->dispH = h;
            return true;
        }

// ── Multi-view: putting a view on screen ────────────────────────────────────
//
// A secondary view's image is already on the device, already resolved, and
// already in the swapchain's own format (see createSecondaryViewResources).
// Showing it is therefore one image copy inside the frame's existing command
// buffer — no readback, no upload, no texture, no extra submission. That is the
// whole reason ViewContext::colorTarget was given TRANSFER_SRC usage.
//
// Both images sit in GENERAL for their entire life (the colour target by
// construction; the swapchain from the primary's composite until present), so
// this needs no layout changes at all — only visibility barriers between the
// compute stores that wrote them and the transfer that reads and writes them.
void VulkanRenderer::Impl::addViewCompositePass(rg::RenderGraph& g, uint32_t imageIndex) {
            if (views_.size() < 2u) return;

            const VkExtent2D swap = ctx->swapchainExtent();
            if (swap.width == 0u || swap.height == 0u) return;

            auto& jobs = viewCompositeJobs_;
            jobs.clear();
            for (size_t i = 1; i < views_.size(); ++i) {
                ViewContext& v = *views_[i];
                if (!v.displayed || v.pendingCreate || v.pendingDestroy) continue;
                if (v.colorTarget.image == VK_NULL_HANDLE) continue;

                const int32_t vw = static_cast<int32_t>(v.outExt.width);
                const int32_t vh = static_cast<int32_t>(v.outExt.height);
                const int32_t dw = v.dispW > 0 ? v.dispW : vw;
                const int32_t dh = v.dispH > 0 ? v.dispH : vh;
                // Only the 1:1 case is composited. Anything else would be a
                // filtered blit of a temporally-resolved image, i.e. a second,
                // different resampling of pixels the view already resolved
                // exactly once — and the caller sizing its view to its rect is
                // both free and what makes the result exact-pixel. A mismatch
                // is a caller bug, so it draws nothing rather than something
                // plausible-looking.
                if (dw != vw || dh != vh) continue;

                // Clip to the swapchain. A dock rect can legitimately hang off
                // the edge for a frame during a window resize, and a copy that
                // runs past the destination is undefined behaviour, not a
                // clipped copy.
                int32_t sx = 0, sy = 0;
                int32_t dx = v.dispX, dy = v.dispY;
                int32_t cw = vw, ch = vh;
                if (dx < 0) { sx = -dx; cw -= sx; dx = 0; }
                if (dy < 0) { sy = -dy; ch -= sy; dy = 0; }
                cw = std::min(cw, static_cast<int32_t>(swap.width) - dx);
                ch = std::min(ch, static_cast<int32_t>(swap.height) - dy);
                if (cw <= 0 || ch <= 0) continue;

                jobs.push_back(ViewCompositeJob{v.colorTarget.image,
                                                {sx, sy},
                                                {dx, dy},
                                                {static_cast<uint32_t>(cw), static_cast<uint32_t>(ch)}});
            }
            if (jobs.empty()) return;

            // The secondaries' colour targets live in GENERAL for good; the
            // swapchain enters the tail graph in GENERAL. Both stay there: the
            // graph orders the copies after the views' TAA stores and the
            // scene capture, and the overlay after the graph finds GENERAL.
            const VkImage dst = ctx->swapchainImages()[imageIndex];
            auto pass = g.addPass("viewComposite", [this, dst](VkCommandBuffer c) {
                for (const auto& j : viewCompositeJobs_) {
                    VkImageCopy region{};
                    region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    region.srcSubresource.layerCount = 1;
                    region.srcOffset                 = {j.srcOff.x, j.srcOff.y, 0};
                    region.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    region.dstSubresource.layerCount = 1;
                    region.dstOffset                 = {j.dstOff.x, j.dstOff.y, 0};
                    region.extent                    = {j.ext.width, j.ext.height, 1};
                    vkCmdCopyImage(c, j.src, VK_IMAGE_LAYOUT_GENERAL,
                                   dst, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
                }
            });
            for (const auto& j : jobs) {
                pass.use(g.importImage("view.color", j.src, VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_GENERAL),
                         rg::transferSrc(VK_IMAGE_LAYOUT_GENERAL));
            }
            pass.use(g.importImage("swapchain", dst, VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_GENERAL),
                     rg::transferDst(VK_IMAGE_LAYOUT_GENERAL));
        }

void VulkanRenderer::Impl::addPostViewTailPasses(rg::RenderGraph& g, uint32_t imageIndex) {
            // Imported first, so its GENERAL entry (and exit) layout is the one
            // the graph keeps whichever pass names it.
            (void) g.importImage("swapchain", ctx->swapchainImages()[imageIndex], VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                 VK_IMAGE_LAYOUT_GENERAL);

            // The primary's lens and sensor stage (when addTailPasses asked for
            // it): first in the tail, so everything below sees the image the
            // camera forms, as it did when this stage closed the primary's
            // passes; after the secondary views, so a fisheye can resample the
            // rig's side views this same frame.
            addSensorPasses(g, imageIndex);

            // Scene-only swapchain capture. BEFORE the sprite + ImGui overlays
            // composite — sensor pipelines that consume the renderer's output
            // need a clean image without their own visualisation drawn on top
            // of it, otherwise they'd see their own readout as scene motion and
            // feedback-loop.
            if (sceneCaptureEnabled_) addSceneCapturePass(g, imageIndex);
            if (primaryCaptureWanted_.width != 0) addPrimaryCapturePass(g, imageIndex);

            // Zero-copy frames out (enableFrameInterop). The SAME point in the
            // frame as the scene capture, and for the same reason: the Color
            // channel must be the clean post-TAA picture, without the sprite /
            // ImGui overlays or a picture-in-picture view composite drawn into
            // it. The G-buffer AOVs are equally final by here — every consumer
            // of them (deferred shade, TAA, the secondary views) has already
            // been recorded. Adds nothing when no view is armed.
            addFrameInteropPass(g, imageIndex);

            // GPU event camera detection. event_shade fills eventLumaBuf_ —
            // with deterministic Lambert lighting from the gbuf (Shaded source:
            // no stochastic shading noise as a source of false events) or with
            // a box-average of the final frame now sitting in the swapchain
            // (Final source: everything the picture shows fires) — then the
            // detector dispatches against that buffer.
            addEventCameraPasses(g, currentFrame, imageIndex);

            // Any secondary view the caller asked to see, copied into the
            // frame at its rect. After the scene capture deliberately: a
            // sensor consuming that capture wants the primary camera's image,
            // not a picture-in-picture of some other camera. Before the
            // overlay, so ImGui and screen-space sprites still draw over it.
            addViewCompositePass(g, imageIndex);
        }

std::vector<unsigned char> VulkanRenderer::Impl::readViewPixelsImpl(uint32_t handle) {
            ViewContext* v = findView(handle);
            if (!v || !v->secondary || v->colorTarget.image == VK_NULL_HANDLE) return {};

            const uint32_t w = v->outExt.width, h = v->outExt.height;
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(w) * h * 4u;

            // The view's target is written by the frame's own submission; wait
            // for it rather than racing. Same trade-off readRGBPixels makes.
            vkDeviceWaitIdle(ctx->device());

            VkCommandBuffer cb = beginOneShot();
            // colorTarget lives in GENERAL permanently (see its creation), so
            // the copy needs no layout change — only a visibility barrier from
            // the TAA store.
            VkImageMemoryBarrier2 b{};
            b.sType         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            b.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            b.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            b.dstStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
            b.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            b.oldLayout     = VK_IMAGE_LAYOUT_GENERAL;
            b.newLayout     = VK_IMAGE_LAYOUT_GENERAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image         = v->colorTarget.image;
            b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            b.subresourceRange.levelCount = 1;
            b.subresourceRange.layerCount = 1;
            VkDependencyInfo dep{};
            dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers    = &b;
            vkCmdPipelineBarrier2(cb, &dep);

            VkBufferImageCopy region{};
            region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.imageSubresource.layerCount = 1;
            region.imageExtent                 = {w, h, 1};
            vkCmdCopyImageToBuffer(cb, v->colorTarget.image, VK_IMAGE_LAYOUT_GENERAL,
                                   v->readbackBuf.handle, 1, &region);
            endAndSubmitOneShot(cb, "readViewRGBPixels");

            // BGRA8_UNORM → tightly packed RGB8. NO vertical flip: the Vulkan
            // readback is already top-down, exactly like readRGBPixels.
            void* mapped = nullptr;
            check(vmaMapMemory(ctx->allocator(), v->readbackBuf.alloc, &mapped),
                  "vmaMapMemory(readViewRGBPixels)");
            invalidateHostReads(ctx->allocator(), v->readbackBuf.alloc, 0, bytes);
            auto rgb = vulkan::rgbFromBgra(mapped, w, h);
            vmaUnmapMemory(ctx->allocator(), v->readbackBuf.alloc);
            return rgb;
        }

bool VulkanRenderer::Impl::queuePixelReadback(PixelReadback& r) {
            // No frame since the images were made (before the first render(), or
            // after a resize): they hold nothing, and are not in presentLayout().
            if (!swapImagesHoldFrame_) {
                THREEPP_LOG_ONCE(vulkan::kLogFrame, Warn) << "readRGBPixels: no frame has been rendered into the current "
                                                        "swapchain images (none yet, or a resize since); returning no "
                                                        "pixels. Call render() first.";
                return false;
            }
            const VkExtent2D ext = ctx->swapchainExtent();
            if (ext.width == 0 || ext.height == 0) return false;
            // The copy is only legal when the swapchain was created with
            // TRANSFER_SRC usage (see VulkanContext::createSwapchain). Universally
            // available on desktop; fail loudly rather than issue an invalid copy.
            if (!ctx->swapchainSupportsTransferSrc()) {
                throw std::runtime_error(
                        "VulkanRenderer::readRGBPixels: the surface does not support "
                        "TRANSFER_SRC swapchain usage, so the presented image cannot be "
                        "copied out on this platform");
            }

            VkDevice d = ctx->device();
            if (readbackPool_ == VK_NULL_HANDLE) {
                VkCommandPoolCreateInfo pci{};
                pci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
                pci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
                pci.queueFamilyIndex = ctx->queueFamilies().graphics;
                check(vkCreateCommandPool(d, &pci, nullptr, &readbackPool_), "vkCreateCommandPool(pixel readback)");
            }
            if (r.cb == VK_NULL_HANDLE) {
                VkCommandBufferAllocateInfo ai{};
                ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                ai.commandPool        = readbackPool_;
                ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                ai.commandBufferCount = 1;
                check(vkAllocateCommandBuffers(d, &ai, &r.cb), "vkAllocateCommandBuffers(pixel readback)");
            }
            if (r.fence == VK_NULL_HANDLE) {
                VkFenceCreateInfo fci{};
                fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
                check(vkCreateFence(d, &fci, nullptr, &r.fence), "vkCreateFence(pixel readback)");
            }
            // A copy nobody collected still owns its command buffer and memory.
            if (r.pending) {
                check(vkWaitForFences(d, 1, &r.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences(pixel readback)");
                r.pending = false;
            }
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(ext.width) * ext.height * 4;
            if (r.staging.size != bytes) {
                destroyBuffer(ctx->allocator(), r.staging);
                r.staging = createBuffer(ctx->allocator(), d, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                         VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                                                 VMA_ALLOCATION_CREATE_MAPPED_BIT);
            }
            r.width  = ext.width;
            r.height = ext.height;

            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            check(vkBeginCommandBuffer(r.cb, &bi), "vkBeginCommandBuffer(pixel readback)");

            const VkImage src = ctx->swapchainImages()[frameImageIndex_];
            VkImageMemoryBarrier2 toSrc{};
            toSrc.sType                       = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            toSrc.srcStageMask                = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            toSrc.srcAccessMask               = VK_ACCESS_2_MEMORY_WRITE_BIT;
            toSrc.dstStageMask                = VK_PIPELINE_STAGE_2_COPY_BIT;
            toSrc.dstAccessMask               = VK_ACCESS_2_TRANSFER_READ_BIT;
            toSrc.oldLayout                   = ctx->presentLayout();
            toSrc.newLayout                   = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            toSrc.srcQueueFamilyIndex         = VK_QUEUE_FAMILY_IGNORED;
            toSrc.dstQueueFamilyIndex         = VK_QUEUE_FAMILY_IGNORED;
            toSrc.image                       = src;
            toSrc.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            toSrc.subresourceRange.levelCount = 1;
            toSrc.subresourceRange.layerCount = 1;
            ctx->takeBackImage(toSrc);
            VkDependencyInfo dep{};
            dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers    = &toSrc;
            vkCmdPipelineBarrier2(r.cb, &dep);

            VkBufferImageCopy region{};
            region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.imageSubresource.layerCount = 1;
            region.imageExtent                 = {ext.width, ext.height, 1};
            vkCmdCopyImageToBuffer(r.cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, r.staging.handle, 1, &region);

            // Back to the layout a finished frame's image rests in. The second
            // scope is every stage, so that the next frame on this image, which
            // starts from a barrier at kAcquireWaitStages, comes after the copy.
            // A barrier that gives the image away has no second scope: the memory
            // barrier beside it holds the next frame back then.
            VkImageMemoryBarrier2 toRest = toSrc;
            toRest.srcStageMask          = VK_PIPELINE_STAGE_2_COPY_BIT;
            toRest.srcAccessMask         = 0;
            toRest.dstStageMask          = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            toRest.dstAccessMask         = 0;
            toRest.oldLayout             = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            toRest.newLayout             = ctx->presentLayout();
            toRest.srcQueueFamilyIndex   = VK_QUEUE_FAMILY_IGNORED;
            toRest.dstQueueFamilyIndex   = VK_QUEUE_FAMILY_IGNORED;
            ctx->releaseImage(toRest);
            VkMemoryBarrier2 nextFrame{};
            nextFrame.sType        = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            nextFrame.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            nextFrame.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            VkBufferMemoryBarrier2 toHost{};
            toHost.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
            toHost.srcStageMask        = VK_PIPELINE_STAGE_2_COPY_BIT;
            toHost.srcAccessMask       = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            toHost.dstStageMask        = VK_PIPELINE_STAGE_2_HOST_BIT;
            toHost.dstAccessMask       = VK_ACCESS_2_HOST_READ_BIT;
            toHost.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toHost.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toHost.buffer              = r.staging.handle;
            toHost.size                = VK_WHOLE_SIZE;
            dep.pImageMemoryBarriers     = &toRest;
            dep.bufferMemoryBarrierCount = 1;
            dep.pBufferMemoryBarriers    = &toHost;
            dep.memoryBarrierCount       = 1;
            dep.pMemoryBarriers          = &nextFrame;
            vkCmdPipelineBarrier2(r.cb, &dep);
            check(vkEndCommandBuffer(r.cb), "vkEndCommandBuffer(pixel readback)");

            check(vkResetFences(d, 1, &r.fence), "vkResetFences(pixel readback)");
            VkCommandBufferSubmitInfo cbInfo{};
            cbInfo.sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
            cbInfo.commandBuffer = r.cb;
            VkSemaphoreSubmitInfo copied{};
            VkSubmitInfo2 si{};
            si.sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
            si.commandBufferInfoCount = 1;
            si.pCommandBufferInfos    = &cbInfo;
            if (const auto* dxgi = ctx->dxgi()) {
                // Direct3D may still be copying the picture to the window.
                copied                    = dxgi->waitCopied(frameImageIndex_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
                si.waitSemaphoreInfoCount = 1;
                si.pWaitSemaphoreInfos    = &copied;
            }
            check(vkQueueSubmit2(ctx->graphicsQueue(), 1, &si, r.fence), "vkQueueSubmit2(pixel readback)");
            r.pending = true;
            return true;
        }

VulkanRenderer::Pixels VulkanRenderer::Impl::collectPixelReadback(PixelReadback& r) {
            VulkanRenderer::Pixels out;
            if (!r.pending) return out;
            check(vkWaitForFences(ctx->device(), 1, &r.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences(pixel readback)");
            r.pending = false;
            void* mapped = nullptr;
            check(vmaMapMemory(ctx->allocator(), r.staging.alloc, &mapped), "vmaMapMemory(pixel readback)");
            invalidateHostReads(ctx->allocator(), r.staging.alloc);
            out.rgb    = vulkan::rgbFromBgra(mapped, r.width, r.height);
            out.width  = static_cast<int>(r.width);
            out.height = static_cast<int>(r.height);
            vmaUnmapMemory(ctx->allocator(), r.staging.alloc);
            return out;
        }

bool VulkanRenderer::Impl::queueViewReadback(ViewContext& v, ViewContext::DeferredRead& r, bool ids) {
            if (frameSerial_ == 0 || !sceneBuilt_ || v.colorTarget.image == VK_NULL_HANDLE) return false;
            const auto& idImage = v.rasterGbufs[newestGbufSlot(v)].ids;// of the same frame as colorTarget
            const uint32_t w = v.outExt.width, h = v.outExt.height;
            if (ids && (idImage.image == VK_NULL_HANDLE || idImage.width != w || idImage.height != h)) return false;

            VkDevice d = ctx->device();
            if (readbackPool_ == VK_NULL_HANDLE) {
                VkCommandPoolCreateInfo pci{};
                pci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
                pci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
                pci.queueFamilyIndex = ctx->queueFamilies().graphics;
                check(vkCreateCommandPool(d, &pci, nullptr, &readbackPool_), "vkCreateCommandPool(view readback)");
            }
            if (r.cb == VK_NULL_HANDLE) {
                VkCommandBufferAllocateInfo ai{};
                ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                ai.commandPool        = readbackPool_;
                ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                ai.commandBufferCount = 1;
                check(vkAllocateCommandBuffers(d, &ai, &r.cb), "vkAllocateCommandBuffers(view readback)");
            }
            if (r.fence == VK_NULL_HANDLE) {
                VkFenceCreateInfo fci{};
                fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
                check(vkCreateFence(d, &fci, nullptr, &r.fence), "vkCreateFence(view readback)");
            }
            if (r.pending) {// never collected: its command buffer and memory are still in use
                check(vkWaitForFences(d, 1, &r.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences(view readback)");
                r.pending = false;
            }
            const VkDeviceSize colourBytes = static_cast<VkDeviceSize>(w) * h * 4;
            const VkDeviceSize idBytes     = ids ? static_cast<VkDeviceSize>(w) * h * 16 : 0;
            const VkDeviceSize idOffset    = (colourBytes + 15) & ~VkDeviceSize(15);
            if (r.staging.size < idOffset + idBytes) {
                destroyBuffer(ctx->allocator(), r.staging);
                r.staging = createBuffer(ctx->allocator(), d, idOffset + idBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                         VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                                                 VMA_ALLOCATION_CREATE_MAPPED_BIT);
            }
            r.width  = w;
            r.height = h;
            r.ids    = ids;

            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            check(vkBeginCommandBuffer(r.cb, &bi), "vkBeginCommandBuffer(view readback)");

            VkImageMemoryBarrier2 toCopy[2]{};
            for (auto& b : toCopy) {
                b.sType                       = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                b.srcStageMask                = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                b.srcAccessMask               = VK_ACCESS_2_MEMORY_WRITE_BIT;
                b.dstStageMask                = VK_PIPELINE_STAGE_2_COPY_BIT;
                b.dstAccessMask               = VK_ACCESS_2_TRANSFER_READ_BIT;
                b.srcQueueFamilyIndex         = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex         = VK_QUEUE_FAMILY_IGNORED;
                b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                b.subresourceRange.levelCount = 1;
                b.subresourceRange.layerCount = 1;
            }
            toCopy[0].image     = v.colorTarget.image;// GENERAL for good
            toCopy[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            toCopy[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            toCopy[1].image     = idImage.image;
            toCopy[1].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            toCopy[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            VkDependencyInfo dep{};
            dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = ids ? 2u : 1u;
            dep.pImageMemoryBarriers    = toCopy;
            vkCmdPipelineBarrier2(r.cb, &dep);

            VkBufferImageCopy region{};
            region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.imageSubresource.layerCount = 1;
            region.imageExtent                 = {w, h, 1};
            vkCmdCopyImageToBuffer(r.cb, v.colorTarget.image, VK_IMAGE_LAYOUT_GENERAL, r.staging.handle, 1, &region);
            if (ids) {
                region.bufferOffset = idOffset;
                vkCmdCopyImageToBuffer(r.cb, idImage.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, r.staging.handle, 1, &region);
            }

            // Back, and every later command (the next frame's writes) after the copies.
            VkImageMemoryBarrier2 toRest[2]{toCopy[0], toCopy[1]};
            for (auto& b : toRest) {
                b.srcStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
                b.srcAccessMask = 0;
                b.dstStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                b.dstAccessMask = 0;
            }
            toRest[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            toRest[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkBufferMemoryBarrier2 toHost{};
            toHost.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
            toHost.srcStageMask        = VK_PIPELINE_STAGE_2_COPY_BIT;
            toHost.srcAccessMask       = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            toHost.dstStageMask        = VK_PIPELINE_STAGE_2_HOST_BIT;
            toHost.dstAccessMask       = VK_ACCESS_2_HOST_READ_BIT;
            toHost.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toHost.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toHost.buffer              = r.staging.handle;
            toHost.size                = VK_WHOLE_SIZE;
            dep.pImageMemoryBarriers     = toRest;
            dep.bufferMemoryBarrierCount = 1;
            dep.pBufferMemoryBarriers    = &toHost;
            vkCmdPipelineBarrier2(r.cb, &dep);
            check(vkEndCommandBuffer(r.cb), "vkEndCommandBuffer(view readback)");

            check(vkResetFences(d, 1, &r.fence), "vkResetFences(view readback)");
            VkSubmitInfo si{};
            si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers    = &r.cb;
            check(vkQueueSubmit(ctx->graphicsQueue(), 1, &si, r.fence), "vkQueueSubmit(view readback)");
            r.pending = true;
            return true;
        }

VulkanRenderer::ViewFrame VulkanRenderer::Impl::collectViewReadback(ViewContext::DeferredRead& r) {
            VulkanRenderer::ViewFrame out;
            if (!r.pending) return out;
            check(vkWaitForFences(ctx->device(), 1, &r.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences(view readback)");
            r.pending = false;
            void* mapped = nullptr;
            check(vmaMapMemory(ctx->allocator(), r.staging.alloc, &mapped), "vmaMapMemory(view readback)");
            invalidateHostReads(ctx->allocator(), r.staging.alloc);
            out.rgb    = vulkan::rgbFromBgra(mapped, r.width, r.height);
            out.width  = static_cast<int>(r.width);
            out.height = static_cast<int>(r.height);
            if (r.ids) {
                const size_t pixels = static_cast<size_t>(r.width) * r.height;
                const auto*  from   = static_cast<const unsigned char*>(mapped) + ((pixels * 4 + 15) & ~size_t(15));
                out.ids.resize(pixels * 4);
                std::memcpy(out.ids.data(), from, pixels * 16);
            }
            vmaUnmapMemory(ctx->allocator(), r.staging.alloc);
            return out;
        }

void VulkanRenderer::Impl::destroyViewReadbacks(ViewContext& v) {
            for (auto& r : v.deferredReads) {
                if (r.pending) vkWaitForFences(ctx->device(), 1, &r.fence, VK_TRUE, UINT64_MAX);
                destroyBuffer(ctx->allocator(), r.staging);
                if (r.fence) vkDestroyFence(ctx->device(), r.fence, nullptr);
                if (r.cb && readbackPool_) vkFreeCommandBuffers(ctx->device(), readbackPool_, 1, &r.cb);
                r = {};
            }
        }

bool VulkanRenderer::Impl::armPrimaryCaptureImpl(int width, int height, bool ids) {
            if (width <= 0 || height <= 0 || !ctx || !ctx->swapchainSupportsTransferSrc()) return false;
            primaryCaptureWanted_ = {static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
            primaryCaptureIds_    = ids;
            return true;
        }

VulkanRenderer::ViewFrame VulkanRenderer::Impl::takePrimaryCaptureImpl() {
            VulkanRenderer::ViewFrame out;
            // A frame is done once a later frame of its slot has waited for its
            // fence and been submitted: kFramesInFlight frames after it.
            PrimaryCapture* done = nullptr;
            for (auto& s : primaryCaptures_)
                if (s.pending && s.serial + vulkan::impl::kFramesInFlight < frameSerial_ && (!done || s.serial < done->serial)) done = &s;
            if (!done) return out;
            done->pending = false;
            void* mapped = nullptr;
            check(vmaMapMemory(ctx->allocator(), done->staging.alloc, &mapped), "vmaMapMemory(primary capture)");
            invalidateHostReads(ctx->allocator(), done->staging.alloc);
            const size_t pixels = static_cast<size_t>(done->width) * done->height;
            out.rgb    = vulkan::rgbFromBgra(mapped, done->width, done->height);
            out.width  = static_cast<int>(done->width);
            out.height = static_cast<int>(done->height);
            if (done->withIds) {
                const auto* from = static_cast<const unsigned char*>(mapped) + ((pixels * 4 + 15) & ~size_t(15));
                out.ids.resize(pixels * 4);
                std::memcpy(out.ids.data(), from, pixels * 16);
            }
            vmaUnmapMemory(ctx->allocator(), done->staging.alloc);
            return out;
        }

void VulkanRenderer::Impl::destroyPrimaryCaptures() {
            for (auto& s : primaryCaptures_) {
                destroyImage2D(ctx->allocator(), ctx->device(), s.colour);
                destroyImage2D(ctx->allocator(), ctx->device(), s.ids);
                destroyBuffer(ctx->allocator(), s.staging);
                s = {};
            }
        }

void VulkanRenderer::Impl::destroyPixelReadbacks() {
            destroyPrimaryCaptures();
            for (auto& v : views_) destroyViewReadbacks(*v);// their command buffers are from the pool below
            for (auto* r : {&readbackNow_, &readbackDeferred_[0], &readbackDeferred_[1]}) {
                destroyBuffer(ctx->allocator(), r->staging);
                if (r->fence) vkDestroyFence(ctx->device(), r->fence, nullptr);
                *r = {};
            }
            if (readbackPool_) vkDestroyCommandPool(ctx->device(), readbackPool_, nullptr);// its buffers go with it
            readbackPool_ = VK_NULL_HANDLE;
        }

// ── Frame zero-copy interop (Vulkan → CUDA) ─────────────────────────────────
// The "frames out" direction: exported buffers, filled by copies recorded in
// the frame's own command buffer. The caller-facing contract — sync, single
// buffering, invalidation — is documented on VulkanRenderer::enableFrameInterop.

bool VulkanRenderer::Impl::frameInteropSource(uint32_t viewHandle,
                                              VulkanRenderer::FrameChannel channel,
                                              uint32_t gbufSlot, uint32_t imageIndex,
                                              FrameInteropSource& out) {
            out = FrameInteropSource{};
            ViewContext* v = viewHandle == 0u ? &primaryView() : findView(viewHandle);
            if (!v) return false;

            using FC = VulkanRenderer::FrameChannel;
            if (channel == FC::Color) {
                if (v->secondary) {
                    // A secondary's finished frame lands in its own colour
                    // target, which lives in GENERAL from creation and forever
                    // (see createSecondaryViewResources) — no transition to get
                    // wrong, only a visibility barrier, exactly like
                    // readViewPixelsImpl.
                    if (v->colorTarget.image == VK_NULL_HANDLE) return false;
                    out.image      = v->colorTarget.image;
                    out.restLayout = VK_IMAGE_LAYOUT_GENERAL;
                    out.width      = v->outExt.width;
                    out.height     = v->outExt.height;
                    out.bpp        = 4;
                    out.bgra       = v->colorTarget.format == VK_FORMAT_B8G8R8A8_UNORM;
                    return out.width != 0 && out.height != 0;
                }
                // The primary reads the swapchain image the frame is drawing
                // into, at the scene-capture point: post-TAA, pre-overlay.
                // Copying out of the swapchain needs TRANSFER_SRC usage, which
                // the surface may not offer (the same gate addSceneCapturePass
                // checks) — an unexportable channel is skipped, not fatal.
                if (!ctx->swapchainSupportsTransferSrc()) return false;
                if (imageIndex >= ctx->swapchainImages().size()) return false;
                const VkExtent2D ext = ctx->swapchainExtent();
                if (ext.width == 0 || ext.height == 0) return false;
                out.image      = ctx->swapchainImages()[imageIndex];
                out.restLayout = VK_IMAGE_LAYOUT_GENERAL;
                out.width      = ext.width;
                out.height     = ext.height;
                out.bpp        = 4;
                out.bgra       = ctx->swapchainFormat() == VK_FORMAT_B8G8R8A8_UNORM;
                return true;
            }

            // The G-buffer AOVs. Attachment, aspect and resting layout are
            // readViewGBufferAOVs' table VERBATIM — depth carries the depth
            // aspect and DEPTH_STENCIL_READ_ONLY, the splat-depth AOV lives in
            // GENERAL for its whole life, every other colour AOV rests in
            // SHADER_READ_ONLY (the raster render pass' finalLayout, which the
            // MSAA resolve also leaves the resolved images in).
            if (v->rasterGbufs.empty()) return false;
            const auto& g = v->rasterGbufs[gbufSlot % v->rasterGbufs.size()];
            const vulkan::Image2D* img = nullptr;
            out.aspect     = VK_IMAGE_ASPECT_COLOR_BIT;
            out.restLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            switch (channel) {
                case FC::Depth:
                    img        = &g.depth;
                    out.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
                    out.restLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
                    break;
                case FC::Normal: img = &g.normal; break;
                case FC::Motion: img = &g.motion; break;
                case FC::Ids:    img = &g.ids;    break;
                case FC::Albedo: img = &g.albedo; break;
                case FC::SplatDepth:
                    // Skipped rather than exported as the 1x1 placeholder, for
                    // the reason readViewGBufferAOVs gives: a caller who forgot
                    // setSplatDepthAov would otherwise get a successful
                    // one-pixel read that looks like "no splats in the frame".
                    // ALLOCATED, not "asked for": the overlay-occlusion latch
                    // allocates it full-res on its own, and those frames were
                    // being skipped as if nothing existed. See the same fix in
                    // readViewGBufferAOVs.
                    if (!splatDepthAovAllocated()) return false;
                    img = &g.splatDepth;
                    out.restLayout = VK_IMAGE_LAYOUT_GENERAL;
                    break;
                default: return false;
            }
            if (!img || img->image == VK_NULL_HANDLE || img->width == 0 || img->height == 0) {
                return false;
            }
            out.image  = img->image;
            out.width  = img->width;
            out.height = img->height;
            // RGBA32UI (ids) is 16 bytes; RGBA16F (normal / motion) is 8;
            // D32_SFLOAT (depth, splat depth) and RGBA8_UNORM (albedo) are 4.
            out.bpp = img->format == VK_FORMAT_R32G32B32A32_UINT    ? 16u
                    : img->format == VK_FORMAT_R16G16B16A16_SFLOAT ? 8u
                                                                   : 4u;
            return true;
        }

std::vector<VulkanRenderer::FrameInteropExport>
VulkanRenderer::Impl::enableFrameInterop(uint32_t viewHandle,
                                         const std::vector<VulkanRenderer::FrameChannel>& channels) {
            std::vector<VulkanRenderer::FrameInteropExport> out;
            if (!ctx || channels.empty()) return out;
            if (!ctx->externalMemorySupported()) {
                THREEPP_LOG(vulkan::kLogInterop, Warn) << "enableFrameInterop: this device has no external-memory "
                                                          "extension; use readGBufferAOVs (host readback) instead";
                return out;
            }
            // The same "a real frame's contents are in there" predicate the AOV
            // readback uses: the attachments are allocated with the swapchain,
            // so their handles and extents look valid long before anything has
            // been rendered into them.
            if (frameSerial_ == 0 || !sceneBuilt_) return out;
            ViewContext* v = viewHandle == 0u ? &primaryView() : findView(viewHandle);
            if (!v || v->rasterGbufs.empty() || v->rasterGbufs[0].width == 0) return out;

            // Re-enabling replaces the channel set. Tear the old exports down
            // first (device-idle, because an in-flight frame may still be
            // copying into them) so a re-arm never leaks an allocation.
            disableFrameInterop(viewHandle);

            // Size from the FRESHEST G-buffer slot, the same arithmetic
            // readViewGBufferAOVs uses. Every slot is allocated at one extent,
            // so this only matters for the format lookup, but taking the same
            // slot keeps the two paths reading the same table.
            const uint32_t n    = static_cast<uint32_t>(v->rasterGbufs.size());
            const uint32_t slot = (currentFrame + n - 1u) % n;

            FrameInteropView state;
            state.viewHandle = viewHandle;
            for (const auto ch : channels) {
                bool dup = false;
                for (const auto& c : state.channels) dup = dup || c.channel == ch;
                if (dup) continue;// duplicates collapse to one export

                FrameInteropSource src{};
                if (!frameInteropSource(viewHandle, ch, slot, frameImageIndex_, src)) continue;

                FrameInteropChannel c{};
                c.channel = ch;
                c.width   = src.width;
                c.height  = src.height;
                c.bpp     = src.bpp;
                c.bgra    = src.bgra;
                const VkDeviceSize bytes =
                        static_cast<VkDeviceSize>(src.width) * src.height * src.bpp;
                try {
                    // TRANSFER_DST and nothing else: these are copy
                    // destinations no shader ever binds, and
                    // createExternalBuffer's dedicated allocation carries no
                    // VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT to ask for anyway.
                    c.buf = vulkan::createExternalBuffer(ctx->physicalDevice(), ctx->device(),
                                                         bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
                } catch (const std::exception& e) {
                    THREEPP_LOG(vulkan::kLogInterop, Warn) << "enableFrameInterop: export failed (" << e.what()
                                                              << "); this channel stays on the host readback path";
                    continue;
                }
                state.channels.push_back(std::move(c));
            }
            if (state.channels.empty()) return out;

            // Zeros until a render() copies into them, not whatever the memory
            // held before (an earlier frame's depth reads as a good one).
            {
                VkCommandBuffer cb = beginOneShot();
                for (const auto& c : state.channels) vkCmdFillBuffer(cb, c.buf.handle, 0, VK_WHOLE_SIZE, 0u);
                endAndSubmitOneShot(cb, "frame interop clear");
            }

            out.reserve(state.channels.size());
            VkDeviceSize totalBytes = 0;
            for (auto& c : state.channels) {
                VulkanRenderer::FrameInteropExport e{};
                e.channel       = c.channel;
                e.osHandle      = vulkan::takeOsHandle(ctx->device(), c.buf);
                e.sizeBytes     = static_cast<size_t>(c.buf.size);
                e.width         = c.width;
                e.height        = c.height;
                e.bytesPerPixel = c.bpp;
                e.bgra          = c.bgra;
                out.push_back(e);
                totalBytes += c.buf.size;
            }
            THREEPP_LOGF(vulkan::kLogInterop, Debug, "frame interop armed on view %u: %zu channel(s), "
                         "%.1f MB exported",
                         viewHandle, state.channels.size(),
                         static_cast<double>(totalBytes) / (1024.0 * 1024.0));
            frameInterops_.push_back(std::move(state));
            return out;
        }

void VulkanRenderer::Impl::disableFrameInterop(uint32_t viewHandle) {
            if (!ctx) return;
            for (size_t i = 0; i < frameInterops_.size(); ++i) {
                if (frameInterops_[i].viewHandle != viewHandle) continue;
                // The exports are a transfer DESTINATION for whatever frames
                // are still in flight, and destroying them is a free, not a
                // retire — so drain, exactly as disableVertexInterop does for
                // the same reason. A teardown call, never a per-frame one.
                check(vkDeviceWaitIdle(ctx->device()), "vkDeviceWaitIdle (disableFrameInterop)");
                for (auto& c : frameInterops_[i].channels)
                    vulkan::destroyExternalBuffer(ctx->device(), c.buf);
                frameInterops_.erase(frameInterops_.begin() + static_cast<long>(i));
                return;
            }
        }

void VulkanRenderer::Impl::invalidateFrameInterop(uint32_t viewHandle, const char* why) {
            bool armed = false;
            for (const auto& s : frameInterops_) armed = armed || s.viewHandle == viewHandle;
            if (!armed) return;
            THREEPP_LOG(vulkan::kLogInterop, Warn) << "frame interop disabled on view " << viewHandle << ": "
                                                  << why << " reallocates the source images, and they must not be freed "
                                                            "under a live foreign import. Re-enable and re-import.";
            disableFrameInterop(viewHandle);
        }

void VulkanRenderer::Impl::destroyFrameInterops() {
            if (frameInterops_.empty() || !ctx) return;
            for (auto& s : frameInterops_)
                for (auto& c : s.channels)
                    vulkan::destroyExternalBuffer(ctx->device(), c.buf);
            frameInterops_.clear();
        }

bool VulkanRenderer::Impl::syncFrameInterop() {
            if (!ctx || frameSerial_ == 0) return false;
            // The fence of the LAST SUBMITTED frame — endFrame advances
            // currentFrame after submitting, so that is the slot before this
            // one, the same arithmetic readViewGBufferAOVs uses to find the
            // freshest G-buffer. One fence, not vkDeviceWaitIdle: a single
            // queue signals fences in submission order, so this retires every
            // earlier frame with it. The frame loop waits this same fence again
            // at its next begin, which is harmless.
            const uint32_t n    = kFramesInFlight;
            const uint32_t slot = (currentFrame + n - 1u) % n;
            check(vkWaitForFences(ctx->device(), 1, &inFlight[slot], VK_TRUE, UINT64_MAX),
                  "vkWaitForFences(syncFrameInterop)");
            return true;
        }

void VulkanRenderer::Impl::addFrameInteropPass(rg::RenderGraph& g, uint32_t imageIndex) {
            // The cost gate: a frame with nothing armed adds no pass, and so
            // records not one extra command, not even a barrier.
            if (frameInterops_.empty()) return;

            auto& copies = frameInteropCopies_;
            copies.clear();
            for (const auto& s : frameInterops_) {
                // A secondary not drawn this frame (setViewPaused) has nothing
                // new: its exports keep the last frame it drew.
                const ViewContext* v = s.viewHandle == 0u ? nullptr : findView(s.viewHandle);
                if (v && v->gbufSerial != frameSerial_) continue;
                for (const auto& c : s.channels) {
                    FrameInteropSource src{};
                    // Slot `currentFrame`: this copy is recorded into the frame
                    // that is WRITING that slot, after its passes, so it is the
                    // just-written G-buffer rather than the previous one. (The
                    // one-shot readback runs after endFrame advanced the
                    // counter, which is why its arithmetic differs.)
                    if (!frameInteropSource(s.viewHandle, c.channel, currentFrame, imageIndex, src))
                        continue;
                    // Extent/format drift would write the wrong number of bytes
                    // into a foreign mapping. The invalidation rule means this
                    // cannot happen; skipping rather than trusting it is one
                    // comparison per channel per frame.
                    if (src.width != c.width || src.height != c.height || src.bpp != c.bpp) continue;
                    copies.push_back({src.image, src.aspect, src.restLayout, c.buf.handle, src.width, src.height});
                }
            }
            if (copies.empty()) return;

            auto pass = g.addPass("frameInterop", [this](VkCommandBuffer c) {
                for (const auto& cp : frameInteropCopies_) {
                    VkBufferImageCopy region{};
                    region.bufferOffset                = 0;
                    region.bufferRowLength             = 0;// tightly packed, like the readback
                    region.bufferImageHeight           = 0;
                    region.imageSubresource.aspectMask = cp.aspect;
                    region.imageSubresource.layerCount = 1;
                    region.imageExtent                 = {cp.width, cp.height, 1};
                    vkCmdCopyImageToBuffer(c, cp.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cp.dst, 1, &region);
                }
            });
            // Each source is imported in its resting layout, the graph's entry
            // and exit layout (the overlay tail and the next frame's consumers
            // find it there), and is TRANSFER_SRC for the copy.
            for (const auto& cp : copies) {
                pass.use(g.importImage("interop.src", cp.image, cp.aspect, 1, cp.restLayout), rg::transferSrc());
                pass.use(g.importBuffer("interop.dst", cp.dst),
                         rg::Access{VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                    VK_IMAGE_LAYOUT_UNDEFINED, true});
            }
        }


void VulkanRenderer::Impl::dumpMemoryStats(const char* tag) const {
            if (!ctx || ctx->allocator() == VK_NULL_HANDLE) return;
            const VkPhysicalDeviceMemoryProperties* mp = nullptr;
            vmaGetMemoryProperties(ctx->allocator(), &mp);
            VmaBudget budgets[VK_MAX_MEMORY_HEAPS] = {};
            vmaGetHeapBudgets(ctx->allocator(), budgets);
            VmaTotalStatistics stats{};
            vmaCalculateStatistics(ctx->allocator(), &stats);
            constexpr double MB = 1024.0 * 1024.0;
            THREEPP_LOGF(vulkan::kLogMemory, Info, "%s: reserved %.1f MB in %u blocks, "
                         "live %.1f MB in %u allocations",
                         tag,
                         stats.total.statistics.blockBytes / MB,
                         stats.total.statistics.blockCount,
                         stats.total.statistics.allocationBytes / MB,
                         stats.total.statistics.allocationCount);
            if (const VkDeviceSize building = blasBuildPool_.reservedBytes(ctx->allocator()))
                THREEPP_LOGF(vulkan::kLogMemory, Info, "  BLAS build pool: %.1f MB reserved", building / MB);
            const uint32_t heaps = mp ? mp->memoryHeapCount : 0u;
            for (uint32_t i = 0; i < heaps; ++i) {
                const bool devLocal =
                        (mp->memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
                THREEPP_LOGF(vulkan::kLogMemory, Info, "  heap %u%s: usage %.1f MB / budget %.1f MB",
                             i, devLocal ? " (device-local)" : "",
                             budgets[i].usage / MB, budgets[i].budget / MB);
            }

            // Where the geometry records' buffers landed, per buffer class:
            // device-local only, device-local + host-visible (the BAR window,
            // 256 MiB without resizable BAR), or system memory, which every
            // vertex pull, hit fetch and BLAS input read crosses PCIe for.
            // Groups: static (cached, not deforming), dynamic (graduated to the
            // per-frame refit), interop, deform (the deformer states' records
            // and their inputs). Bytes are the buffers' requested sizes.
            struct PlacementRow {
                std::string name;
                double bytes[3] = {};
                uint32_t count[3] = {};
            };
            std::vector<PlacementRow> rows;
            auto bucketOf = [&](VmaAllocation a) {
                VkMemoryPropertyFlags f = 0;
                vmaGetAllocationMemoryProperties(ctx->allocator(), a, &f);
                return (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0      ? 2
                       : (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 ? 1
                                                                          : 0;
            };
            auto add = [&](const std::string& name, const Buffer& b) {
                if (b.alloc == VK_NULL_HANDLE) return;
                const int k = bucketOf(b.alloc);
                auto it = std::find_if(rows.begin(), rows.end(),
                                       [&](const PlacementRow& r) { return r.name == name; });
                if (it == rows.end()) {
                    rows.push_back({name});
                    it = rows.end() - 1;
                }
                it->bytes[k] += static_cast<double>(b.size);
                ++it->count[k];
            };
            auto addRecord = [&](const std::string& g, const BlasRecord& r) {
                add(g + ".vertex", r.vertex);
                add(g + ".normal", r.normal);
                add(g + ".uv", r.uv);
                add(g + ".uv2", r.uv2);
                add(g + ".color", r.color);
                add(g + ".index", r.index);
                add(g + ".rtIndex", r.rtIndex);
                add(g + ".prevVertex", r.prevVertex);
                add(g + ".blas", r.storage);
                add(g + ".blasScratch", r.blasScratch);
                add(g + ".dynStaging", r.dynStaging);
            };
            for (const auto& [geom, rec] : blasCache) {
                if (!rec) continue;
                addRecord(rec->interop ? "interop" : rec->perFrameDynamic ? "dynamic" : "static", *rec);
            }
            for (const auto& [m, st] : skinnedMeshStates) {
                if (!st) continue;
                if (st->blas) addRecord("deform", *st->blas);
                add("deform.inputs", st->baseVertex);
                add("deform.inputs", st->baseNormal);
                add("deform.inputs", st->skinIndex);
                add("deform.inputs", st->skinWeight);
                add("deform.inputs", st->morphDelta);
            }
            for (const auto& [m, st] : tetMeshStates) {
                if (st && st->blas) addRecord("deform", *st->blas);
            }
            for (const auto& [m, st] : morphedMeshStates) {
                if (st && st->blas) addRecord("deform", *st->blas);
            }
            for (const auto& [m, st] : displacedStates) {
                if (st && st->blas) addRecord("deform", *st->blas);
            }
            for (const auto& [m, st] : grassStates) {
                if (!st) continue;
                if (st->blas) addRecord("deform", *st->blas);
                add("deform.inputs", st->restPos);
                add("deform.inputs", st->heightFrac);
            }
            if (!rows.empty()) {
                THREEPP_LOGF(vulkan::kLogMemory, Info, "  geometry placement, MB / buffers: %-18s %-18s %-18s",
                             "device-local", "BAR (DL+HV)", "host");
                PlacementRow total{"total"};
                for (const auto& r : rows) {
                    THREEPP_LOGF(vulkan::kLogMemory, Info, "    %-30s %9.1f / %-6u %9.1f / %-6u %9.1f / %-6u",
                                 r.name.c_str(),
                                 r.bytes[0] / MB, r.count[0], r.bytes[1] / MB, r.count[1],
                                 r.bytes[2] / MB, r.count[2]);
                    for (int k = 0; k < 3; ++k) {
                        total.bytes[k] += r.bytes[k];
                        total.count[k] += r.count[k];
                    }
                }
                THREEPP_LOGF(vulkan::kLogMemory, Info, "    %-30s %9.1f / %-6u %9.1f / %-6u %9.1f / %-6u",
                             total.name.c_str(),
                             total.bytes[0] / MB, total.count[0], total.bytes[1] / MB, total.count[1],
                             total.bytes[2] / MB, total.count[2]);
            }

            // Every live buffer (the registry createBuffer keeps under
            // THREEPP_VK_MEMDUMP), grouped by the source line that created it:
            // the rows holding any BAR or system-memory bytes, largest first,
            // then the device-local-only remainder and VMA's own per-heap
            // totals (the difference is images and buffers made elsewhere).
            struct SiteRow {
                std::string        site;
                double             bytes[3] = {};
                uint32_t           count[3] = {};
                VkBufferUsageFlags usage = 0;
            };
            std::unordered_map<std::string, SiteRow> sites;
            double siteTotal[3] = {};
            uint32_t siteCount[3] = {};
            vulkan::forEachLiveBuffer([&](VmaAllocation a, const vulkan::LiveBufferSite& s) {
                const int k = bucketOf(a);
                std::string file = s.file ? s.file : "?";
                const auto slash = file.find_last_of("/\\");
                if (slash != std::string::npos) file = file.substr(slash + 1);
                const std::string key = file + ":" + std::to_string(s.line);
                auto& r = sites[key];
                r.site = key;
                r.bytes[k] += static_cast<double>(s.size);
                ++r.count[k];
                r.usage |= s.usage;
                siteTotal[k] += static_cast<double>(s.size);
                ++siteCount[k];
            });
            if (!sites.empty()) {
                std::vector<const SiteRow*> hv;
                for (const auto& [key, r] : sites) {
                    if (r.count[1] + r.count[2] > 0) hv.push_back(&r);
                }
                std::sort(hv.begin(), hv.end(), [](const SiteRow* a, const SiteRow* b) {
                    return a->bytes[1] + a->bytes[2] > b->bytes[1] + b->bytes[2];
                });
                THREEPP_LOGF(vulkan::kLogMemory, Info, "  host-visible buffers by creating line, MB / buffers: "
                             "%-18s %-18s %-18s usage",
                             "device-local", "BAR (DL+HV)", "host");
                for (const SiteRow* r : hv) {
                    THREEPP_LOGF(vulkan::kLogMemory, Info, "    %-36s %9.2f / %-6u %9.2f / %-6u %9.2f / %-6u 0x%x",
                                 r->site.c_str(),
                                 r->bytes[0] / MB, r->count[0], r->bytes[1] / MB, r->count[1],
                                 r->bytes[2] / MB, r->count[2], r->usage);
                }
                THREEPP_LOGF(vulkan::kLogMemory, Info, "    %-36s %9.2f / %-6u %9.2f / %-6u %9.2f / %-6u",
                             "all registered buffers",
                             siteTotal[0] / MB, siteCount[0], siteTotal[1] / MB, siteCount[1],
                             siteTotal[2] / MB, siteCount[2]);
                for (uint32_t i = 0; i < heaps; ++i) {
                    THREEPP_LOGF(vulkan::kLogMemory, Info, "    VMA heap %u: %.1f MB live in %u allocations",
                                 i, stats.memoryHeap[i].statistics.allocationBytes / MB,
                                 stats.memoryHeap[i].statistics.allocationCount);
                }
            }
            std::fflush(stderr);
        }
// ── The water's mirror view (no ray query) ──────────────────────────────────
//
// Without ray query the water's reflection ray has no scene to hit: the shade
// marched it through the primary's own G-buffer (ssrWaterReflect), which holds
// only what the camera sees, so a mast above the frame, the far side of a
// hull or the underside of a quay mirrored as sky. The mirror view is the
// primary camera reflected about the water's rest plane, rasterised into a
// G-buffer of its own at half the primary's render extent, with everything
// under the plane clipped away (RasterCameraData::clipPlane) and the water
// itself left out. Its G-buffer holds exactly what a level water surface
// reflects; the shade marches the water's reflection ray through it
// (mirrorWaterReflect) and lights the hit from it, as the screen march did.
//
// It is a secondary view in views_ (so every scene-wide invalidation reaches
// its raster descriptor sets) with a G-buffer and camera UBOs only: no shade,
// TAA or post, which is what keeps the secondary-view loops passing it by.
// Its passes are built inside the primary's run (addPrimaryViewPasses, after
// the primary's G-buffer), so the primary's shade, later in the same graph,
// reads this frame's mirror.

namespace {
    // How much wider than the camera's the mirror view's field is, each way.
    constexpr float kWaterMirrorOverscan = 1.2f;
}// namespace

void VulkanRenderer::Impl::ensureWaterMirrorUbos() {
            if (waterMirrorUboOff_.handle != VK_NULL_HANDLE) return;
            const auto make = [&] {
                Buffer b = createBuffer(ctx->allocator(), ctx->device(), sizeof(GpuWaterMirrorUbo),
                                        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
                                        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
                const GpuWaterMirrorUbo zero{};// info.x = 0: no mirror
                uploadHostVisible(ctx->allocator(), b, &zero, sizeof(zero));
                return b;
            };
            waterMirrorUboOff_ = make();
            for (auto& b : waterMirrorUbos_) b = make();
        }

void VulkanRenderer::Impl::updateWaterMirror(Camera& camera) {
            // Wanted: a device without ray query, a displaced water mesh in the
            // scene, a perspective camera, and the G-buffer pipeline built.
            // Half the primary's pixel density over a field kWaterMirrorOverscan
            // wider (addWaterMirrorPasses).
            const VkExtent2D pr   = primaryRenderExtent();
            const float      sc   = 0.5f * kWaterMirrorOverscan;
            const VkExtent2D want{std::max(8u, uint32_t(float(pr.width) * sc + 0.5f)),
                                  std::max(8u, uint32_t(float(pr.height) * sc + 0.5f))};
            const bool wanted = !ctx->rayQuerySupported() && oceanPresent_ &&
                                camera.is<PerspectiveCamera>() && rasterGbufIndirectPipeline != VK_NULL_HANDLE &&
                                pr.width > 0u && pr.height > 0u;
            if (waterMirrorView_ != 0u) {
                const bool fits = wanted && waterMirrorExt_.width == want.width &&
                                  waterMirrorExt_.height == want.height;
                if (fits) return;
                removeViewImpl(waterMirrorView_);
                waterMirrorView_ = 0u;
            }
            if (!wanted) return;
            if (!waterMirrorCam_) {
                waterMirrorCam_ = std::make_unique<PerspectiveCamera>();
                waterMirrorCam_->matrixAutoUpdate = false;
            }
            waterMirrorExt_  = want;
            waterMirrorView_ = addViewImpl(*waterMirrorCam_, want.width, want.height, want.width, want.height);
            if (ViewContext* v = findView(waterMirrorView_)) v->waterMirror = true;
        }

void VulkanRenderer::Impl::addWaterMirrorPasses(rg::RenderGraph& g) {
            if (waterMirrorView_ == 0u || waterMirrorSrc_ == nullptr) return;
            ViewContext* mv = findView(waterMirrorView_);
            if (!mv || mv->pendingCreate || mv->pendingDestroy) return;
            Camera& src = *waterMirrorSrc_;
            src.updateMatrixWorld(true);

            // The plane: through the water mesh's origin, normal its +Y.
            const Vector3& n = oceanWaterUp_;
            const float    d = -n.dot(oceanWaterOrigin_);
            waterMirrorPlane_[0] = n.x;
            waterMirrorPlane_[1] = n.y;
            waterMirrorPlane_[2] = n.z;
            waterMirrorPlane_[3] = d;

            // The mirror camera: the reflection R (p' = p - 2 (n.p + d) n)
            // applied to the source camera's world matrix, and the source's
            // projection with clip x negated. R alone has determinant -1 and
            // would turn every triangle's winding; the x flip turns it back,
            // so the shared G-buffer pipelines cull as they do for any view.
            // The picture comes out mirrored left to right, which nothing
            // minds: the shade reaches it through these same matrices.
            PerspectiveCamera& mc = *waterMirrorCam_;
            Matrix4 refl;
            refl.set(1.f - 2.f * n.x * n.x, -2.f * n.x * n.y, -2.f * n.x * n.z, -2.f * d * n.x,
                     -2.f * n.y * n.x, 1.f - 2.f * n.y * n.y, -2.f * n.y * n.z, -2.f * d * n.y,
                     -2.f * n.z * n.x, -2.f * n.z * n.y, 1.f - 2.f * n.z * n.z, -2.f * d * n.z,
                     0.f, 0.f, 0.f, 1.f);
            mc.matrix->multiplyMatrices(refl, *src.matrixWorld);
            mc.matrixWorldNeedsUpdate = true;
            // ...and a field kWaterMirrorOverscan wider each way: a wave tilts a
            // reflection ray off the mirror of its own pixel, and at the frame's
            // edges such a ray left the mirror's picture and fell back to the
            // sky (bright bands down both sides).
            mc.projectionMatrix = src.projectionMatrix;
            for (int c = 0; c < 4; ++c) {
                auto& e = mc.projectionMatrix.elements;
                e[c * 4]     = -e[c * 4] / kWaterMirrorOverscan;
                e[c * 4 + 1] = e[c * 4 + 1] / kWaterMirrorOverscan;
            }
            mc.projectionMatrixInverse.copy(mc.projectionMatrix).invert();
            mc.layers = src.layers;
            if (const auto* sp = src.as<PerspectiveCamera>()) {
                mc.nearPlane = sp->nearPlane;
                mc.farPlane  = sp->farPlane;
            }

            enterView(*mv);
            mv->orthoFrame_ = false;
            // The secondary views' serial prep (addSecondaryViewPasses), less
            // the shadow maps: the mirror's hits are lit by the primary's.
            updateCameraUbo(currentFrame, mc);
            ensureHybridResources();
            cullEntriesAgainstFrustum(mc);
            // The water itself stays out of its own mirror: a crest standing
            // above the plane would hide what it mirrors.
            {
                auto& cull = mv->inFrustum;
                if (cull.size() != lastVisibleEntries_.size()) cull.assign(lastVisibleEntries_.size(), uint8_t{1});
                for (const auto& sp : entrySpans_) {
                    if (lastVisibleEntries_[sp.first].isDisplaced)
                        std::fill_n(cull.begin() + sp.first, sp.count, uint8_t{0});
                }
            }
            uploadRasterCameraUbo(currentFrame, mc);
            buildIndirectDrawData(currentFrame);

            addViewEnterPass(g, *mv);
            addGbufferPasses(g);

            // Back to the primary, whose passes go on.
            addViewEnterPass(g, primaryView());
            enterView(primaryView());
        }

}// namespace threepp
