// VulkanCoreInit — VulkanRenderer::Impl's constructor and destructor.
//
// These two are the renderer's whole lifetime in one place: the ctor brings up
// the context, the per-frame rings, the passes and the primary view; the dtor
// tears the same list down in the reverse order. They lived inline in
// VulkanCoreImpl.hpp, where their 450 lines sat between the member
// declarations and made the header unreadable — and where a resource added to
// one half but not the other is easy to miss. Side by side in one TU, the two
// lists can be read against each other.

#include "VulkanCoreImpl.hpp"
#include "StartupTiming.hpp"

namespace threepp {


VulkanRenderer::Impl::Impl(Canvas& c) : CoreState(c) {
            // A step below that throws leaves this object unconstructed, so
            // ~Impl never runs, and the members' own destructors would take the
            // context (allocator, device) down under every raw handle made
            // before the throw. Release those first, as the destructor does.
            struct Unwind {
                Impl& self;
                bool  armed = true;
                ~Unwind() {
                    if (armed) self.releaseDeviceObjects();
                }
            } unwind{*this};

            // The PRIMARY view. Created before anything else touches a
            // per-view resource, because view() dereferences curView_
            // unconditionally — every createXxx below allocates into it.
            views_.push_back(std::make_unique<ViewContext>());
            curView_ = views_[0].get();
            vulkan::startupMark("begin");

            ctx = std::make_unique<VulkanContext>(
                    static_cast<GLFWwindow*>(canvas.windowPtr()),
                    /*enableRayTracing*/ true,
                    /*vsync*/ canvas.vsync(),
                    /*preferHeadlessSurface*/ canvas.headless(),
                    /*leaveDeviceAtExit*/ canvas.fastExit(),
                    /*requestedExtent*/ VkExtent2D{static_cast<uint32_t>(std::max(canvas.size().width(), 1)),
                                                  static_cast<uint32_t>(std::max(canvas.size().height(), 1))});
            vulkan::startupMark("context");
            // The passes below queue their compute pipelines; they compile side
            // by side and are all here by the end of this constructor.
            ctx->pipelineJobs().begin();

            // Pin `size` to the extent the surface actually granted. The
            // canvas's size is what was asked for; the swapchain's is what
            // exists, and every pixel this renderer hands back (readRGBPixels,
            // writeFramebuffer) is swapchain-shaped. recreateSwapchainAndDescriptors
            // already reconciles the two after a resize — do it at birth too,
            // so a window the platform clamped on creation never gets a frame
            // read back against the size it failed to get.
            if (const VkExtent2D ext = ctx->swapchainExtent(); ext.width > 0 && ext.height > 0) {
                size = WindowSize{static_cast<int>(ext.width), static_cast<int>(ext.height)};
            }

#if defined(THREEPP_WITH_DLSS)
            // DLSS, first of all: constructing the upscaler starts NGX's
            // runtime init on a thread of its own (see DlssUpscaler::ngxInit_:
            // it is most of the renderer's start-up time), and it needs
            // nothing but the device. The feature itself, and the choice
            // between DLSS and FSR that follows from whether it could be
            // created, wait for the first frame that wants them
            // (resolveUpscalers).
            dlss_ = std::make_unique<vulkan::DlssUpscaler>(*ctx, kFramesInFlight);
            dlssPending_ = true;
            vulkan::startupMark("dlss upscaler, ngx init started");
#endif

            // THREEPP_VK_NO_ALIAS=1: every image gets its own allocation, as
            // before the pools existed. For bisecting an aliasing suspect, and
            // for the determinism-audit readbacks of scratch images
            // (debugHashShadeImages' atrousA/B, readTaaDebugImages' input),
            // which later passes overwrite when they share memory.
            if (!vulkan::env::flag("THREEPP_VK_NO_ALIAS")) {
                transientPool_ = std::make_unique<vulkan::TransientPool>(ctx->allocator(), ctx->device(),
                                                                         "transient");
                gbufMsPool_    = std::make_unique<vulkan::TransientPool>(ctx->allocator(), ctx->device(),
                                                                         "gbufferMs");
            }

            // Static BLAS compaction (see blasCompact_): THREEPP_VK_BLAS_COMPACT=0
            // leaves static BLASes at their build size.
            {
                blasCompact_ = vulkan::env::flag("THREEPP_VK_BLAS_COMPACT", true) &&
                               ctx->rt().cmdWriteAccelerationStructuresProperties != nullptr &&
                               ctx->rt().cmdCopyAccelerationStructure != nullptr;
            }

            {
                const char* cache = std::getenv("THREEPP_VULKAN_CLUSTER_CACHE");
                if (cache && *cache) vgeoCacheDir_ = (std::string(cache) == "0") ? std::string() : std::string(cache);
                else vgeoCacheDir_ = cluster::defaultCacheDir();
                // the most the directory keeps, in MB (0 = no limit); 4 GB unless said otherwise
                if (const auto mb = vulkan::env::number("THREEPP_VULKAN_CLUSTER_CACHE_MB"); mb && *mb >= 0.0)
                    vgeoCacheLimitBytes_ = static_cast<uint64_t>(*mb) << 20;
            }

            // The scene-dependent AS build runs lazily on the first render()
            // call. Everything below is scene-independent and safe at ctor time.
            createCommandResources();
            vulkan::startupMark("command resources");
            createCameraUbos();
            createLightsUbos();
            createFogUbos();
            createCloudUbos();
            vulkan::startupMark("ubos");
            // EnvPrefilter owns the PMREM compute pipeline + descriptor pool.
            // Construct before createDefaultEnvImage so the env upload path is
            // ready if scene.environment is set before the first render().
            envPrefilter_ = std::make_unique<vulkan::EnvPrefilter>(*ctx, cmdPool);
            vulkan::startupMark("env prefilter");
            // The Sky's bake mips with that same pipeline (its image comes
            // lazily, with the first Sky).
            skyBake_ = std::make_unique<vulkan::SkyBake>(*ctx, *envPrefilter_);
            vulkan::startupMark("sky bake");
            createDefaultEnvImage();
            vulkan::startupMark("default env image");
            createTextureSampler();
            createDefaultMaterialTexture();
            vulkan::startupMark("sampler, default texture");
            resetViewSampling();
            skinning_ = std::make_unique<vulkan::SkinningPipeline>(*ctx);
            vulkan::startupMark("skinning");
            tetSkinning_ = std::make_unique<vulkan::TetSkinningPipeline>(*ctx);
            vulkan::startupMark("tet skinning");
            waterDisplace_ = std::make_unique<vulkan::WaterDisplacePipeline>(*ctx);
            vulkan::startupMark("water displace");
            wakeField_     = std::make_unique<vulkan::WakeFieldPipeline>(*ctx);
            vulkan::startupMark("wake field");
            grassWind_     = std::make_unique<vulkan::GrassWindPipeline>(*ctx);
            vulkan::startupMark("grass wind");
            // Hybrid raster G-buffer infrastructure. Costs a few hundred MB
            // at 1080p for six attachments × kFramesInFlight.
            ensureHybridResources();
            vulkan::startupMark("hybrid resources");
            // Zero every history, now that the slots exist.
            clearGbufImages();
            vulkan::startupMark("clear gbuf images");
            // TAA pipeline + images. The deferred shade's descriptor binding 1
            // (shade output target) always points at the TAA input view.
            imageCount_ = static_cast<uint32_t>(ctx->swapchainImages().size());
            view().taa_ = std::make_unique<vulkan::TaaResolve>(
                    *ctx, cmdPool, imageCount_, kFramesInFlight);
            view().taa_->setTransientPool(transientPool_.get(), view().id);
            {
                // TAA input is the deferred render extent; history +
                // output are the swapchain extent. When they differ the
                // resolve pass runs as a temporal upsampler.
                const VkExtent2D inExt  = renderExtent();
                const VkExtent2D outExt = viewOutExtent();
                view().taa_->createImages(inExt.width, inExt.height,
                                   outExt.width, outExt.height);
            }
            vulkan::startupMark("taa");
#if !defined(THREEPP_WITH_DLSS) && defined(THREEPP_WITH_FSR)
            // FSR upscaler context at the display (swapchain) extent. FSR stores
            // the display extent at create time but takes the render extent per
            // dispatch, so a renderScale change needs no recreation — only a
            // swapchain/display resize does (handled in reallocateRenderExtentResources).
            // On success FSR replaces the TAA resolve; on failure the TAA path
            // runs unchanged.
            fsr_ = std::make_unique<vulkan::FsrUpscaler>(*ctx, kFramesInFlight);
            fsrActive_ = fsr_->create(ctx->swapchainExtent().width,
                                      ctx->swapchainExtent().height);
            fsrResetNext_ = true;
#endif
            vulkan::startupMark("upscalers");
            // HDR bloom pyramid. sceneHdr lives at the deferred render
            // extent (it is the shared set's binding 1 target); the bloom
            // pyramid levels are half that and below.
            view().bloom_ = std::make_unique<vulkan::BloomPass>(*ctx, cmdPool, kFramesInFlight);
            view().bloom_->setTransientPool(transientPool_.get(), view().id);
            view().bloom_->createImages(renderExtent().width, renderExtent().height);
            onAfterBloomCreateImages();
            vulkan::startupMark("bloom");
            // Exposure/WB/tone-map/grade/sRGB composite → TAA input.
            view().post_ = std::make_unique<vulkan::PostComposite>(*ctx, cmdPool, kFramesInFlight);
            vulkan::startupMark("post composite");
            // Thin-lens DoF (images/descriptors fitted in rewriteBloomDescriptors).
            dof_ = std::make_unique<vulkan::DofPass>(*ctx, cmdPool, kFramesInFlight);
            dof_->setTransientPool(transientPool_.get(), 0);
            dofUpscaled_ = std::make_unique<vulkan::DofPass>(*ctx, cmdPool, kFramesInFlight);
            dofUpscaled_->setTransientPool(transientPool_.get(), 0);
            vulkan::startupMark("dof");
            // Gaussian splats (images/descriptors fitted in rewriteBloomDescriptors,
            // like DoF; buffers only appear once a scene actually has a cloud).
            splat_ = std::make_unique<vulkan::SplatPass>(*ctx, cmdPool, kFramesInFlight);
            vulkan::startupMark("splat");
            // Lens distortion + sensor noise, applied to the FINISHED frame at
            // the very end of recording (after the overlay pass — see
            // SensorPass.hpp). Allocates nothing until a lens or noise is set.
            sensorPass_ = std::make_unique<vulkan::SensorPass>(*ctx, kFramesInFlight);
            sensorPass_->setTransientPool(transientPool_.get(), 0);
            vulkan::startupMark("sensor pass");
            // Raster-first deferred lighting pass. Writes bloom_->sceneHdr, so
            // it must exist after bloom_; its descriptors reference the camera /
            // lights UBOs, the env image, the raster gbuffer and sceneHdr — all
            // created above by this point.
            // Without ray query it runs its no-ray-query shader variants, where
            // every traced ray misses.
            view().deferredShade_ = std::make_unique<vulkan::DeferredShade>(
                    *ctx, kFramesInFlight, [this](Buffer&& b) { retire(std::move(b)); });
            vulkan::startupMark("deferred shade");
            // Probe grid backs the deferred set's bindings 36/37 (dummy-
            // free: real buffers from construction, sampling gated by the
            // grid UBO's enable flag until setProbeGI(true)). Without ray
            // query it holds the buffers only: its update traces, so the
            // probes stay off.
            probeGI_ = std::make_unique<vulkan::ProbeGI>(
                    *ctx, kFramesInFlight, [this](uint32_t w, uint32_t h, VkFormat format, const char* name) {
                        return createStorageImage2D(w, h, format, VK_IMAGE_USAGE_SAMPLED_BIT, name);
                    });
            vulkan::startupMark("probe gi");
            if (!ctx->rayQuerySupported()) probeGIEnabled_ = false;
            // The path-trace feature over the same scene state (nothing
            // without ray query; pathTraceBegin then throws). Its pipelines
            // wait for the first pathTraceBegin.
            pathTracer_ = std::make_unique<vulkan::PathTracer>(*ctx, kFramesInFlight,
                                                               [this](Buffer&& b) { retire(std::move(b)); });
            vulkan::startupMark("path tracer");
            createBlueNoiseImage_();// must run before descriptor writes (binding 27)
            createOceanFineDummy_();// must run before descriptor writes (binding 32)
            createOceanFoamDummy_();// must run before descriptor writes (binding 33)
            createFoamDetailImage_();// must run before descriptor writes (the crest foam pattern's stand-in, deferred 92)
            vulkan::startupMark("noise, ocean dummies, foam detail");
            rewriteTaaDescriptors();// after ensureHybridResources gave us raster gbuf views
            rewriteBloomDescriptors();// bloom composite reads gbuf + writes the TAA input
            rewriteDeferredDescriptors();// raster-first deferred shade inputs
            vulkan::startupMark("descriptor rewrites");
            gpuTimings_ = std::make_unique<vulkan::GpuTimings>(*ctx, kFramesInFlight);
            // The frame graph times every pass it records through it
            // (FrameTimings::passes). gpuTimings_ outlives frameGraph_'s use.
            frameGraph_.setPassTimer(gpuTimings_.get());
            overlayPass_ = std::make_unique<vulkan::OverlayPass>(
                    *ctx, kFramesInFlight,
                    // Atlas uploads are recorded into the frame's own cb (no
                    // one-shot submit + queue drain — that stalled on every
                    // in-flight frame each time a HUD TextSprite re-rasterized).
                    [this](VkCommandBuffer cb, uint32_t w, uint32_t h, VkFormat fmt,
                           const std::vector<std::vector<std::uint8_t>>& levels,
                           VkFilter magFilter, VkFilter minFilter,
                           VkSamplerMipmapMode mipmapMode,
                           VkSamplerAddressMode addrU,
                           VkSamplerAddressMode addrV,
                           const char* name) {
                        return createSampledImageLevelsInFrame(cb, w, h, fmt, levels,
                                                               magFilter, minFilter, mipmapMode,
                                                               addrU, addrV, name);
                    },
                    // Retire stale sprite atlases through the frame-serial queue
                    // (no per-swap vkDeviceWaitIdle). Stamped with the frame
                    // being recorded when OverlayPass::record runs.
                    [this](Image2D&& img) { retire(std::move(img)); },
                    // Same for the overlay's line/sprite geometry buffers, which
                    // are re-uploaded and evicted mid-record while the previous
                    // frames-in-flight may still be drawing from them.
                    [this](Buffer&& b) { retire(std::move(b)); });
            uiPass_ = std::make_unique<vulkan::UiPass>(
                    *ctx, kFramesInFlight,
                    [this](VkCommandBuffer cb, uint32_t w, uint32_t h, VkFormat fmt,
                           const std::vector<std::vector<std::uint8_t>>& levels,
                           VkFilter magFilter, VkFilter minFilter,
                           VkSamplerMipmapMode mipmapMode,
                           VkSamplerAddressMode addrU,
                           VkSamplerAddressMode addrV,
                           const char* name) {
                        return createSampledImageLevelsInFrame(cb, w, h, fmt, levels,
                                                               magFilter, minFilter, mipmapMode,
                                                               addrU, addrV, name);
                    },
                    [this](Image2D&& img) { retire(std::move(img)); },
                    [this](Buffer&& b) { retire(std::move(b)); });
            // threepp::Windscreen: no pipelines or images until a scene shows one.
            windscreenPass_ = std::make_unique<vulkan::WindscreenPass>(
                    *ctx, kFramesInFlight,
                    [this](Image2D&& img) { retire(std::move(img)); },
                    [this](Buffer&& b) { retire(std::move(b)); });
            vulkan::startupMark("timings, overlay pass");
            ctx->pipelineJobs().finish();
            vulkan::startupMark("pipeline jobs");

            // Optional one-shot fixed-footprint dump. Everything constructed above
            // is scene-independent, so this is the renderer's baseline cost — the
            // number to watch as new features add persistent targets. Enable with
            // THREEPP_VK_MEMDUMP=1 (or call dumpMemoryStats() from app code).
            if (vulkan::env::flag("THREEPP_VK_MEMDUMP")) {
                dumpMemoryStats("post-init");
            }
            unwind.armed = false;
        }

namespace {
    // THREEPP_LOG=vulkan.exit:debug: one line per section of the renderer's
    // teardown with the time it took, for finding where a slow exit goes.
    struct ExitTimer {
        bool on;
        std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
        ExitTimer() {
            on = vulkan::kLogExit.enabled(log::Level::Debug);
        }
        void mark(const char* what) {
            if (!on) return;
            const auto now = std::chrono::steady_clock::now();
            THREEPP_LOG(vulkan::kLogExit, Debug) << "renderer: " << what << " "
                                                 << std::chrono::duration<double, std::milli>(now - last).count() << " ms";
            last = now;
        }
    };
}// namespace

VulkanRenderer::Impl::~Impl() {
            releaseDeviceObjects();
        }

void VulkanRenderer::Impl::releaseDeviceObjects() {
            ExitTimer et;

            if (!ctx) return;
            VkDevice d = ctx->device();
            // A start-up that threw can still be compiling: joined before any
            // layout a compile reads goes.
            ctx->pipelineJobs().abandon(d);
            // If a frame was mid-record when the renderer was destroyed (the
            // canvas frame-end callback never got to fire, or the user tore
            // down the renderer from inside the animate lambda), close the
            // open cmd buffer without submitting. The reset-but-unsignaled
            // fence is fine — no queued work depends on it — and the cmd
            // pool destroy below releases the buffer regardless.
            if (frameState_ != FrameState::Idle) {
                vkEndCommandBuffer(frameCb());
                frameState_ = FrameState::Idle;
            }
            vkDeviceWaitIdle(d);
            et.mark("device wait idle");
            // Device idle ⇒ nothing references retired resources. Destroy them
            // now or they leak at device destroy (VUID-vkDestroyDevice-device-
            // 05137 — the class of bug that bit lineGeomCache_ below).
            flushRetireQueue();
            reapAsyncOneShots(/*deviceIdle=*/true);
            et.mark("retire queue");

            // Secondary views that were never removeView()'d. Their resources
            // (rasterGbuf images, colorTarget, readbackBuf, post chain) are
            // otherwise only freed by applyPendingViewChanges after a
            // removeView, so they leak at device destroy (VUID-vkDestroyDevice-
            // device-05137). destroyBuffer/destroyImage2D null their handles,
            // so the per-view loops further down become no-ops for these.
            // Same guard as applyPendingViewChanges: a view still marked
            // pendingCreate never got resources.
            curView_ = views_[0].get();
            for (size_t i = 1; i < views_.size(); ++i) {
                if (!views_[i]->pendingCreate)
                    destroySecondaryViewResources(*views_[i]);
            }

            for (auto s : imageAvailable) if (s) vkDestroySemaphore(d, s, nullptr);
            for (auto s : renderFinished) if (s) vkDestroySemaphore(d, s, nullptr);
            for (auto f : inFlight) if (f) vkDestroyFence(d, f, nullptr);
            if (cmdPool) vkDestroyCommandPool(d, cmdPool, nullptr);
            destroyRecordApartBuffers();
            gpuTimings_.reset();// query pool destruction while device is still valid
            // Explicit, next to gpuTimings_ and for the same reason: the pass
            // frees its per-field position rings through ctx's allocator, and
            // the device is provably idle here (flushRetireQueue above).
            particleFieldPass_.reset();
            particleFields_.clear();
            // The two density handles the renderer (not the pass) owns.
            for (auto& b : particleDensityUbos_) destroyBuffer(ctx->allocator(), b);
            for (auto& b : lodFadeBuffers_) destroyBuffer(ctx->allocator(), b);
            destroyImage2D(ctx->allocator(), d, particleDensityDummy_);
            destroyImage2D(ctx->allocator(), d, particleDensityLinDummy_);
            // The splat reflection table's two renderer-owned handles, beside
            // their density twins and for the same reason (the baked volumes
            // themselves belong to SplatPass and die with their clouds).
            for (auto& b : splatVolumeUbos_) destroyBuffer(ctx->allocator(), b);
            destroyImage2D(ctx->allocator(), d, splatVolumeDummy_);

            if (tlas) ctx->rt().destroyAccelerationStructure(d, tlas, nullptr);
            destroyBuffer(ctx->allocator(), tlasBuffer);
            for (auto& b : tlasInstancesBuffers) destroyBuffer(ctx->allocator(), b);
            destroyBuffer(ctx->allocator(), tlasRefitScratch_);
            for (auto& b : geometryDescsBuffers) destroyBuffer(ctx->allocator(), b);
            for (auto& b : materialDescsBuffers) destroyBuffer(ctx->allocator(), b);
            destroyBuffer(ctx->allocator(), sceneCaptureBuf_);
            destroyPixelReadbacks();
            // Frame-interop exports (enableFrameInterop). Closing the Win32 NT
            // handles here is why teardown must come after the consumer has
            // released its CUDA imports — the documented order.
            destroyFrameInterops();
            et.mark("views, sync, particles, tlas, interop");
            destroyBuffer(ctx->allocator(), eventLumaBuf_);
            if (eventShadePipeline_)       vkDestroyPipeline(d, eventShadePipeline_, nullptr);
            if (eventShadePipelineLayout_) vkDestroyPipelineLayout(d, eventShadePipelineLayout_, nullptr);
            if (eventShadeDescPool_)       vkDestroyDescriptorPool(d, eventShadeDescPool_, nullptr);
            if (eventShadeDsLayout_)       vkDestroyDescriptorSetLayout(d, eventShadeDsLayout_, nullptr);
            if (debugResolvePipeline_)       vkDestroyPipeline(d, debugResolvePipeline_, nullptr);
            if (debugResolvePipelineLayout_) vkDestroyPipelineLayout(d, debugResolvePipelineLayout_, nullptr);
            if (debugResolveDescPool_)       vkDestroyDescriptorPool(d, debugResolveDescPool_, nullptr);
            if (debugResolveDsLayout_)       vkDestroyDescriptorSetLayout(d, debugResolveDsLayout_, nullptr);

            for (auto& [_, rec] : blasCache) {
                destroyBlasRecord(*rec);
            }
            blasCache.clear();
            destroyBlasCompactionResources();
            et.mark("blas cache");

            for (auto& [_, st] : skinnedMeshStates) {
                // Destroy the GPU-skinning input buffers + scratch first;
                // BLAS buffers below.
                destroyBuffer(ctx->allocator(), st->baseVertex);
                destroyBuffer(ctx->allocator(), st->baseNormal);
                destroyBuffer(ctx->allocator(), st->skinIndex);
                destroyBuffer(ctx->allocator(), st->skinWeight);
                destroyBuffer(ctx->allocator(), st->morphDelta);
                for (auto& slot : st->boneMatrices) destroyBuffer(ctx->allocator(), slot);
                for (auto& slot : st->morphActive) destroyBuffer(ctx->allocator(), slot);
                destroyBuffer(ctx->allocator(), st->blasScratch);
                if (st->blas) destroyBlasRecord(*st->blas);
            }
            skinnedMeshStates.clear();

            for (auto& [_, st] : tetMeshStates) {
                destroyBuffer(ctx->allocator(), st->tetIndex);
                destroyBuffer(ctx->allocator(), st->tetWeight);
                destroyBuffer(ctx->allocator(), st->baseNormal);
                destroyBuffer(ctx->allocator(), st->restInv0);
                destroyBuffer(ctx->allocator(), st->restInv1);
                destroyBuffer(ctx->allocator(), st->restInv2);
                for (auto& slot : st->tetPos) destroyBuffer(ctx->allocator(), slot);
                vulkan::destroyExternalBuffer(d, st->tetPosExt);
                for (auto& slot : st->surface) destroyBuffer(ctx->allocator(), slot);
                if (st->river) rivers_->destroy(*st->river);
                if (st->hair) hairs_->destroy(*st->hair);
                destroyBuffer(ctx->allocator(), st->blasScratch);
                if (st->blas) destroyBlasRecord(*st->blas);
            }
            tetMeshStates.clear();
            for (auto& [_, body] : softBodies_) softMeshes_->destroy(body->state);
            softBodies_.clear();

            for (auto& [_, st] : displacedStates) {
                if (st->blas) destroyBlasRecord(*st->blas);
                if (st->scratchA.view  != VK_NULL_HANDLE) vkDestroyImageView(d, st->scratchA.view, nullptr);
                if (st->scratchA.image != VK_NULL_HANDLE) vmaDestroyImage(ctx->allocator(), st->scratchA.image, st->scratchA.alloc);
                destroyImage2D(ctx->allocator(), d, st->climateImage);
                for (auto& ring : st->heightReadback)
                    for (auto& b : ring) destroyBuffer(ctx->allocator(), b);
                for (auto& b : st->shoreReadback) destroyBuffer(ctx->allocator(), b);
                for (auto& ring : st->externalStaging) for (auto& b : ring) destroyBuffer(ctx->allocator(), b);
                for (auto& b : st->vesselBuffer) destroyBuffer(ctx->allocator(), b);
                for (auto& b : st->holeMapBuffer) destroyBuffer(ctx->allocator(), b);
                for (auto& b : st->lodTable) destroyBuffer(ctx->allocator(), b);
                if (st->wake && wakeField_) wakeField_->destroyState(*st->wake);
                // Per-cascade Phillips / DynamicSpectrum / IFFT are RAII; their
                // destructors handle their own VkImage / VkPipeline / DSet cleanup.
            }
            displacedStates.clear();

            sweepGrassPreps(/*all=*/true);
            for (auto& [_, st] : grassStates) {
                if (st->blas) destroyBlasRecord(*st->blas);
                destroyBuffer(ctx->allocator(), st->restPos);
                destroyBuffer(ctx->allocator(), st->heightFrac);
            }
            grassStates.clear();

            for (auto& [_, st] : morphedMeshStates) {
                if (st->blas) destroyBlasRecord(*st->blas);
            }
            morphedMeshStates.clear();

            // Per-view buffers/images: walk EVERY view, not just the current
            // one. Loops here (rather than view().x) so adding a secondary
            // view can never leak by forgetting to extend the destructor.
            for (auto& vp : views_) {
                for (auto& b : vp->cameraUbos)         destroyBuffer(ctx->allocator(), b);
                for (auto& b : vp->rasterCameraUbos)   destroyBuffer(ctx->allocator(), b);
                for (auto& b : vp->drawInfoBuffers)    destroyBuffer(ctx->allocator(), b);
                for (auto& b : vp->indirectCmdBuffers) destroyBuffer(ctx->allocator(), b);
            }
            for (auto& b : waterMirrorUbos_) destroyBuffer(ctx->allocator(), b);
            destroyBuffer(ctx->allocator(), waterMirrorUboOff_);
            for (auto& b : lightsUbos) destroyBuffer(ctx->allocator(), b);
            for (auto& b : rayCountBufs_) destroyBuffer(ctx->allocator(), b);
            for (auto& b : rayCountReadback_) destroyBuffer(ctx->allocator(), b);
            for (auto& b : clusterLightsBuffers) destroyBuffer(ctx->allocator(), b);
            for (auto& b : clusterGridBuffers) destroyBuffer(ctx->allocator(), b);
            for (auto& b : fogUbos) destroyBuffer(ctx->allocator(), b);
            for (auto& b : cloudUbos) destroyBuffer(ctx->allocator(), b);
            for (auto& b : downwashBufs_) destroyBuffer(ctx->allocator(), b);
            for (auto& b : motionMatBuffers) destroyBuffer(ctx->allocator(), b);
            for (auto& b : meshMovedBitsBuffers) destroyBuffer(ctx->allocator(), b);
            for (auto& b : emissiveTriBuffers) destroyBuffer(ctx->allocator(), b);
            if (envIsSky) envImage = {};// the sky bake's own; it goes with the bake below
            destroyImage2D(ctx->allocator(), d, envImage);
            destroyImage2D(ctx->allocator(), d, envKept_.image);
            destroyImage2D(ctx->allocator(), d, blueNoiseImage);
            destroyImage2D(ctx->allocator(), d, cloudShapeNoise_);
            destroyImage2D(ctx->allocator(), d, cloudDetailNoise_);
            // 1x1 stand-ins bound to the MS gbuffer descriptor slots whenever
            // MSAA is off. Created once by ensureGbufDummyMS() (guarded by
            // gbufDummyMSCreated_) and, until now, destroyed nowhere at all —
            // 5 VkImage + 5 VkImageView leaked per device. They are not
            // recreated on resize, so this destructor is their only owner.
            for (auto& img : gbufDummyMS_) destroyImage2D(ctx->allocator(), d, img);
            destroyShadowResources();
            destroyImage2D(ctx->allocator(), d, oceanFineHeightDummy);
            destroyImage2D(ctx->allocator(), d, oceanFoamDummy);
            destroyImage2D(ctx->allocator(), d, foamDetailImage);
            destroyImage2D(ctx->allocator(), d, crestFoamPatternImage);
            for (auto& img : materialTextures) destroyImage2D(ctx->allocator(), d, img);
            et.mark("skinned, water, views, ubos, images");
            materialTextures.clear();
            et.mark("material textures");
            if (textureSampler_) vkDestroySampler(d, textureSampler_, nullptr);
            if (textureSamplerIso_) vkDestroySampler(d, textureSamplerIso_, nullptr);
            if (textureSamplerClamp_) vkDestroySampler(d, textureSamplerClamp_, nullptr);
            if (textureSamplerIsoClamp_) vkDestroySampler(d, textureSamplerIsoClamp_, nullptr);
            if (textureSamplerCustom_) vkDestroySampler(d, textureSamplerCustom_, nullptr);
            if (textureSamplerCustomClamp_) vkDestroySampler(d, textureSamplerCustomClamp_, nullptr);
            for (VkSampler s : parkedSamplers_) vkDestroySampler(d, s, nullptr);
            parkedSamplers_.clear();

            // The sky bake (its image, views, sets, pipeline) before the
            // prefilter it mips with; EnvPrefilter owns its pipeline / layout /
            // pool / sampler.
            skyBake_.reset();
            envPrefilter_.reset();

            // GPU skinning teardown. Per-SkinnedMeshState buffers were already
            // destroyed alongside the BLAS in the skinnedMeshStates clear
            // (above); the shared pipeline + pool live in skinning_.
            skinning_.reset();
            tetSkinning_.reset();
            softMeshes_.reset();
            rivers_.reset();
            hairs_.reset();

            // Water displace pipeline owns its handles + sampler.
            waterDisplace_.reset();
            wakeField_.reset();
            // Grass-wind pipeline; per-mesh buffers freed in the grassStates
            // loop above.
            grassWind_.reset();
            swayPass_.reset();// InstancedMesh::sway's pipeline and buffers
            // Vertex-interop sanitize pipeline (lazy — null unless a mesh armed
            // interop). Its descriptor sets live in BlasRecords, all of which the
            // blasCache/state teardown above has already destroyed, so the pool
            // goes down with no live set left in it.
            vertexSanitize_.reset();
            et.mark("samplers, compute passes");

            // Hybrid raster G-buffer cleanup. Resources are lazy-created on
            // first render(); if render() was never called, all handles stay
            // VK_NULL_HANDLE and these calls become no-ops.
            destroyRasterGbufImages();
            et.mark("raster gbuf images");
            // (rasterCameraUbos / drawInfoBuffers / indirectCmdBuffers are
            //  freed in the per-view loop above, alongside the camera UBOs.)
            visibility_.reset();// first: its pipelines may still be compiling against the raster layout and pass
            if (rasterGbufIndirectPipeline) vkDestroyPipeline(d, rasterGbufIndirectPipeline, nullptr);
            if (rasterGbufParticlePipeline) vkDestroyPipeline(d, rasterGbufParticlePipeline, nullptr);
            if (rasterGbufClusterPipeline)  vkDestroyPipeline(d, rasterGbufClusterPipeline, nullptr);
            if (rasterGbufDecalPipeline)    vkDestroyPipeline(d, rasterGbufDecalPipeline, nullptr);
            if (rasterPipelineLayout)   vkDestroyPipelineLayout(d, rasterPipelineLayout, nullptr);
            if (rasterDsLayout)         vkDestroyDescriptorSetLayout(d, rasterDsLayout, nullptr);
            for (auto& vp : views_)
                if (vp->rasterDescPool) vkDestroyDescriptorPool(d, vp->rasterDescPool, nullptr);
            if (rasterGbufRenderPass)   vkDestroyRenderPass(d, rasterGbufRenderPass, nullptr);
            if (occlRenderPassA_)       vkDestroyRenderPass(d, occlRenderPassA_, nullptr);
            if (occlRenderPassB_)       vkDestroyRenderPass(d, occlRenderPassB_, nullptr);
            if (rasterGbufOnDepthPass)  vkDestroyRenderPass(d, rasterGbufOnDepthPass, nullptr);
            // MSAA render passes + pipelines: the four rasterGbuf*MS handles used
            // to be leaked here (only the occl MS passes were destroyed). Same
            // owner as the runtime MSAA-off path now. Device is idle at this point.
            destroyRasterGbufMsObjects();
            if (overlayWireframePipeline)         vkDestroyPipeline(d, overlayWireframePipeline, nullptr);
            if (overlayBasicPipeline)             vkDestroyPipeline(d, overlayBasicPipeline, nullptr);
            if (overlayBasicTransparentPipeline)  vkDestroyPipeline(d, overlayBasicTransparentPipeline, nullptr);
            if (overlayLineListPipeline)          vkDestroyPipeline(d, overlayLineListPipeline, nullptr);
            if (overlayLineStripPipeline)         vkDestroyPipeline(d, overlayLineStripPipeline, nullptr);
            if (overlayLineListColoredPipeline)   vkDestroyPipeline(d, overlayLineListColoredPipeline, nullptr);
            if (overlayLineStripColoredPipeline)  vkDestroyPipeline(d, overlayLineStripColoredPipeline, nullptr);
            for (auto& byStrip : overlayLineBlendPipelines)
                for (auto& byMode : byStrip)
                    for (VkPipeline p : byMode)
                        if (p) vkDestroyPipeline(d, p, nullptr);
            for (VkPipeline p : overlayMeshColoredPipelines)
                if (p) vkDestroyPipeline(d, p, nullptr);
            if (overlayBasicAdditivePipeline)     vkDestroyPipeline(d, overlayBasicAdditivePipeline, nullptr);
            if (overlayWireframeColoredPipeline)  vkDestroyPipeline(d, overlayWireframeColoredPipeline, nullptr);
            for (auto& byMode : overlayWireframeBlendPipelines)
                for (VkPipeline p : byMode)
                    if (p) vkDestroyPipeline(d, p, nullptr);
            if (overlayPointListPipeline)         vkDestroyPipeline(d, overlayPointListPipeline, nullptr);
            if (overlayDepthPrepassPipeline)      vkDestroyPipeline(d, overlayDepthPrepassPipeline, nullptr);
            // The prepass's G-buffer depth import (created alongside it).
            if (overlayDepthImportPipeline_)      vkDestroyPipeline(d, overlayDepthImportPipeline_, nullptr);
            if (overlayDepthImportLayout_)        vkDestroyPipelineLayout(d, overlayDepthImportLayout_, nullptr);
            if (overlayDepthImportSetLayout_)     vkDestroyDescriptorSetLayout(d, overlayDepthImportSetLayout_, nullptr);
            if (overlayDepthImportPool_)          vkDestroyDescriptorPool(d, overlayDepthImportPool_, nullptr);
            if (overlayDepthImportSampler_)       vkDestroySampler(d, overlayDepthImportSampler_, nullptr);
            if (overlayPipelineLayout)      vkDestroyPipelineLayout(d, overlayPipelineLayout, nullptr);
            // Hardware-MSAA overlay resources.
            if (overlayInjectPipeline_)       vkDestroyPipeline(d, overlayInjectPipeline_, nullptr);
            if (overlayInjectPipelineLayout_) vkDestroyPipelineLayout(d, overlayInjectPipelineLayout_, nullptr);
            if (overlayInjectSetLayout_)      vkDestroyDescriptorSetLayout(d, overlayInjectSetLayout_, nullptr);
            if (overlayInjectPool_)           vkDestroyDescriptorPool(d, overlayInjectPool_, nullptr);
            // Splat depth stamp (created alongside the overlay pipelines).
            if (splatStampPipeline_)          vkDestroyPipeline(d, splatStampPipeline_, nullptr);
            if (splatStampLayerPipeline_)     vkDestroyPipeline(d, splatStampLayerPipeline_, nullptr);
            if (splatStampPipelineLayout_)    vkDestroyPipelineLayout(d, splatStampPipelineLayout_, nullptr);
            if (splatStampSetLayout_)         vkDestroyDescriptorSetLayout(d, splatStampSetLayout_, nullptr);
            if (splatStampPool_)              vkDestroyDescriptorPool(d, splatStampPool_, nullptr);
            if (overlayMsColor_.image != VK_NULL_HANDLE)
                destroyImage2D(ctx->allocator(), d, overlayMsColor_);
            if (overlayMsDepth_.image != VK_NULL_HANDLE)
                destroyImage2D(ctx->allocator(), d, overlayMsDepth_);
            if (overlayAaScratch_.image != VK_NULL_HANDLE)
                destroyImage2D(ctx->allocator(), d, overlayAaScratch_);
            // Particle billboard pass resources.
            if (particlePipelineNormal_)    vkDestroyPipeline(d, particlePipelineNormal_, nullptr);
            if (particlePipelineAdditive_)  vkDestroyPipeline(d, particlePipelineAdditive_, nullptr);
            if (particlePipelineLayout_)    vkDestroyPipelineLayout(d, particlePipelineLayout_, nullptr);
            // ParticleField billboards (F-D): the glow leg's pipeline and the
            // shared layout. The sprites' own pipelines are
            // BillboardHdrLayerPipelines, released below with the layers.
            if (fieldBillboardGlowPipeline_) vkDestroyPipeline(d, fieldBillboardGlowPipeline_, nullptr);
            if (fieldBillboardPipelineLayout_)
                vkDestroyPipelineLayout(d, fieldBillboardPipelineLayout_, nullptr);
            // F4 billboard glow. The pass object owns its own images, pools and
            // compute pipelines; only the composite graphics pipeline lives out
            // here, because it needs the swapchain format the pass knows nothing
            // about.
            if (fieldGlowCompositePipeline_) vkDestroyPipeline(d, fieldGlowCompositePipeline_, nullptr);
            if (fieldGlowCompositeLayout_)
                vkDestroyPipelineLayout(d, fieldGlowCompositeLayout_, nullptr);
            billboardGlow_.reset();
            // The billboard HDR layers own their targets and pools (every
            // view's, before the pipelines they draw with).
            billboardHdrLayerPass_.reset();
            for (auto& vp : views_)
                if (vp) vp->bbLayer_.reset();
            bbLayerPipes_.reset();
            billboardSoftDepth_.reset();// its pipelines, sets and per-view buffers
            et.mark("raster, overlay, particle pipelines");
            if (particleDescSetLayout_)     vkDestroyDescriptorSetLayout(d, particleDescSetLayout_, nullptr);
            for (auto& pool : particleDescPools_) {
                if (pool) vkDestroyDescriptorPool(d, pool, nullptr);
            }
            // Overlay-fog UBO resources (Phase 2b).
            if (overlayFogDescPool_)        vkDestroyDescriptorPool(d, overlayFogDescPool_, nullptr);
            if (overlayFogDescSetLayout_)   vkDestroyDescriptorSetLayout(d, overlayFogDescSetLayout_, nullptr);
            for (auto& b : overlayFogUbos_) destroyBuffer(ctx->allocator(), b);
            // Lit-particle buffers + IO sets (particle_light.comp).
            if (particleIoDescPool_)        vkDestroyDescriptorPool(d, particleIoDescPool_, nullptr);
            for (auto& b : particleCenterBufs_) destroyBuffer(ctx->allocator(), b);
            for (auto& b : particleLightBufs_)  destroyBuffer(ctx->allocator(), b);
            if (spriteWorldPipeline_)       vkDestroyPipeline(d, spriteWorldPipeline_, nullptr);
            destroyBuffer(ctx->allocator(), spriteQuadVtx_);
            destroyBuffer(ctx->allocator(), spriteQuadIdx_);
            if (particleWhiteTex_.view != VK_NULL_HANDLE)
                destroyImage2D(ctx->allocator(), d, particleWhiteTex_);
            for (auto& [t, rec] : particleTexCache_) {
                destroyImage2D(ctx->allocator(), d, rec.image);
            }
            particleTexCache_.clear();
            for (auto& [g, rec] : particleGeomCache_) {
                destroyParticleGeomRec(rec);
            }
            particleGeomCache_.clear();
            // 3D hybrid-overlay line/point geometry cache (GridHelper, AxesHelper,
            // live point clouds). Pre-existing: this Impl-level cache had no
            // teardown, so its vertex/index/color buffers leaked at device
            // destroy (VUID-vkDestroyDevice-device-05137) for any scene with a
            // Line/Points overlay. Mirror OverlayPass's own lineGeomCache_ cleanup.
            for (auto& [g, entry] : lineGeomCache_) {
                for (auto& rec : entry.slots) {
                    if (rec.vertex.handle != VK_NULL_HANDLE) destroyBuffer(ctx->allocator(), rec.vertex);
                    if (rec.index.handle != VK_NULL_HANDLE) destroyBuffer(ctx->allocator(), rec.index);
                    if (rec.color.handle != VK_NULL_HANDLE) destroyBuffer(ctx->allocator(), rec.color);
                }
            }
            lineGeomCache_.clear();
            for (auto& [p, rec] : morphedPointsCache_) {
                for (auto& b : rec.vertex) {
                    if (b.handle != VK_NULL_HANDLE) destroyBuffer(ctx->allocator(), b);
                }
            }
            morphedPointsCache_.clear();
            overlayPass_.reset();// destroy sprite/line pipelines + caches while device is alive
            windscreenPass_.reset();
            uiPass_.reset();
            et.mark("particle and line caches, overlay pass");
            if (gbufSampler_)           vkDestroySampler(d, gbufSampler_, nullptr);

#if defined(THREEPP_WITH_FSR)
            // Destroy the ffx-api context while the Vulkan device is still alive
            // (before taa_/ctx unwind). No-op if FSR never created.
            fsr_.reset();
#endif
#if defined(THREEPP_WITH_DLSS)
            // Release the NGX feature + shut NGX down while the device is alive.
            dlss_.reset();
#endif
            // Per-view passes own pipelines, layouts, samplers, descriptor
            // pools and images, all of which need the device alive — so they
            // are released HERE rather than left to ~ViewContext, which runs
            // when views_ unwinds. Every view, not just the current one.
            for (auto& vp : views_) {
                vp->taa_.reset();
                vp->post_.reset();
                vp->bloom_.reset();
                vp->deferredShade_.reset();
                vp->shadowMaps_.reset();
                vp->bbLayer_.reset();// already released with the layer pipelines; kept explicit
            }
            blasBuildPool_.destroy(ctx->allocator());// every record is gone
            et.mark("upscalers, taa, post, bloom, shade");
        }
}// namespace threepp
