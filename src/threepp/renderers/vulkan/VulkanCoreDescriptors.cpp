#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include "VulkanCoreImpl.hpp"
#include "VulkanCpuPhaseProf.hpp"

namespace threepp {

void VulkanRenderer::Impl::rewriteTaaDescriptors() {
            std::array<VkImageView, kFramesInFlight> motionViews{};
            std::array<VkImageView, kFramesInFlight> idsViews{};
            std::array<VkImageView, kFramesInFlight> depthViews{};
            for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                motionViews[f]   = view().rasterGbufs[f].motion.view;
                idsViews[f]      = view().rasterGbufs[f].ids.view;
                depthViews[f]    = view().rasterGbufs[f].depth.view;
            }
            // Where this view's resolve writes. The primary hands TaaResolve
            // the real swapchain views, one per image. A secondary hands it a
            // SWAPCHAIN OF ONE — its own colour target — which is why its
            // TaaResolve was constructed with imageCount = 1 and is always
            // recorded with imageIndex = 0. TaaResolve itself needed no change
            // for this: it only ever wanted "the images I may be asked to
            // write, indexed by the number you pass recordResolve".
            const auto& swapViews = ctx->swapchainImageViews();
            const VkImageView oneView[1] = {view().colorTarget.view};
            vulkan::TaaResolve::DescriptorWriteInputs in{};
            in.gbufSampler        = gbufSampler_;
            in.gbufMotionPerFrame = motionViews.data();
            in.gbufIdsPerFrame    = idsViews.data();
            in.gbufDepthPerFrame  = depthViews.data();
            in.swapchainViews     = view().secondary ? oneView : swapViews.data();
            view().taa_->rewriteDescriptors(in);
        }

void VulkanRenderer::Impl::rewriteBloomDescriptors() {
            // PostComposite's display-extent HDR output scratch (hdrOut_) is
            // VRAM-costing and only needed when an external upscaler (FSR 3.1 /
            // DLSS) is active — allocate it lazily, here, BEFORE the view-
            // capture loop below reads its views, so a build without a created
            // upscaler never allocates it (mirrors the occlusion-culling
            // farthest-HiZ pyramid: allocated only while its feature is
            // enabled). Once allocated it is left allocated (no churn) — see
            // resizeHdrOutput's own idempotency for why repeat calls here are
            // cheap. FSR/DLSS write their upscaled output into TaaResolve's
            // history write slot, so PostComposite tonemaps it at display res
            // and recordPostFinalize copies hdrOut_ to the swapchain.
            if (fsrActiveForHdrPlumbing()) {
                const VkExtent2D outExt = viewOutExtent();
                view().post_->resizeHdrOutput(outExt.width, outExt.height);
            }
            std::array<VkImageView, kFramesInFlight> sceneViews{};
            std::array<VkImageView, kFramesInFlight> bloomViews{};
            std::array<VkImageView, kFramesInFlight> idsViews{};
            std::array<VkImageView, kFramesInFlight> taaInViews{};
            std::array<VkImageView, kFramesInFlight> hdrSceneViews{};
            for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                sceneViews[f] = view().bloom_->sceneHdrView(f);
                bloomViews[f] = view().bloom_->bloomView(f);
                idsViews[f]   = view().rasterGbufs[f].ids.view;
                taaInViews[f] = view().taa_->inputView(f);
                // HDR-mode (FSR/DLSS upscaler path): PostComposite's binding 6
                // reads whichever history slot THIS frame-in-flight's upscaler
                // dispatch just wrote its upscaled linear-HDR output into (the
                // motion blur comes after the tone map, in recordPostFinalize,
                // so this is always the plain history write slot).
                hdrSceneViews[f] = view().taa_->historyView(vulkan::TaaResolve::writeSlotFor(f));
            }
            // The same views feed the bloom's source pass on that path.
            view().bloom_->rewriteDescriptors(hdrSceneViews.data());
            vulkan::PostComposite::DescriptorWriteInputs in{};
            in.sceneHdrPerFrame  = sceneViews.data();
            in.bloomPerFrame     = bloomViews.data();
            in.rasterIdsPerFrame = idsViews.data();
            in.taaInputPerFrame  = taaInViews.data();
            in.hdrScenePerFrame  = hdrSceneViews.data();
            view().post_->rewriteDescriptors(in);

            // Finalize (HDR-mode PostComposite output → swapchain, via
            // TaaResolve's RCAS/copy — see TaaResolve::recordPostFinalize).
            {
                std::array<VkImageView, kFramesInFlight> hdrOutViews{};
                std::array<VkImage,     kFramesInFlight> hdrOutImages{};
                for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                    hdrOutViews[f]  = view().post_->hdrOutView(f);
                    hdrOutImages[f] = view().post_->hdrOutImage(f);
                }
                // A secondary view's "swapchain" is its one colour target
                // (its TaaResolve was built with imageCount 1); the upscaler
                // path reaches it only for a fisheye side view on its own DLSS.
                const VkImageView targetView  = view().colorTarget.view;
                const VkImage     targetImage = view().colorTarget.image;
                const bool        own         = view().secondary;
                view().taa_->rewritePostFinalizeDescriptors(
                        hdrOutViews.data(), hdrOutImages.data(),
                        own ? &targetView : ctx->swapchainImageViews().data(),
                        own ? &targetImage : ctx->swapchainImages().data());
            }

            // DoF scratch + descriptors track the same lifetimes (sceneHdr /
            // raster depth / render extent), so (re)fit it here too.
            //
            // PRIMARY ONLY. dof_ is a single shared pass (depth of field is a
            // lens effect on the display view; a measurement camera has no
            // lens by scope), so letting a secondary through here would resize
            // the primary's DoF scratch to the secondary's extent and re-point
            // its descriptors at the secondary's G-buffer.
            //
            // Only what the lens uses is made (fitDof makes the rest when it does).
            if (dof_ && !view().secondary && !dofEnabled_) {
                dof_->release();
                dofUpscaled_->release();
            } else if (dof_ && !view().secondary) {
                std::array<VkBuffer, kFramesInFlight>    camBufs{};
                std::array<VkImageView, kFramesInFlight> depthViews{};
                for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                    camBufs[f]    = view().cameraUbos[f].handle;
                    depthViews[f] = view().rasterGbufs[f].depth.view;
                }
                vulkan::DofPass::ResizeInputs din{};
                din.cameraUbos       = camBufs.data();
                din.depthPerFrame    = depthViews.data();
                din.sceneHdrPerFrame = sceneViews.data();
                dof_->resize(renderExtent().width, renderExtent().height, din);
                // The lens after the upscaler (Ray Reconstruction, or DLSS in
                // the fast mode) defocuses the resolved picture: the history
                // slot this frame-in-flight writes, at its own (display) extent.
                if (!dofOnUpscaled()) {
                    dofUpscaled_->release();
                } else {
                    const auto& hist = view().taa_->historyImage2D(vulkan::TaaResolve::writeSlotFor(0));
                    din.sceneHdrPerFrame = hdrSceneViews.data();
                    dofUpscaled_->resize(hist.width, hist.height, din);
                }
            }

            // Splats: this view's own target slot, pointed at this view's
            // images. Not primary-only (unlike DoF above) — see
            // ensureSplatTarget.
            ensureSplatTarget();

        }

// A view's SplatPass target: claim a slot if this view asked for splats and has
// none, then point it at this view's sceneHdr / G-buffer / AOV images.
//
// The primary is slot 0 and always has one. A secondary view claims one only
// when setViewSplats(handle, true) was called on it, and keeps it for its
// lifetime — turning the flag back off stops the recording, it does not return
// the slot, because releasing one resizes the shared tile-range buffer and that
// wants a drained device. Called from rewriteBloomDescriptors (the view's
// images just changed) and from applyPendingViewChanges (the flag just
// changed), both of which run post-fence with the device idle.
void VulkanRenderer::Impl::ensureSplatTarget() {
            if (!splat_ || !view().bloom_) return;
            if (view().secondary && view().splats &&
                view().splatTarget == vulkan::SplatPass::kNoTarget) {
                view().splatTarget = splat_->acquireTarget();
                // Said once for the request, not at every view change and resize that asks again.
                if (view().splatTarget == vulkan::SplatPass::kNoTarget && !view().splatRefused) {
                    view().splatRefused = true;
                    THREEPP_LOG(vulkan::kLogSplat, Warn) << "setViewSplats: no free splat target ("
                                                         << vulkan::SplatPass::kMaxTargets - 1
                                                         << " secondary views already hold one); view "
                                                         << view().id << " renders without splats";
                }
            }
            const uint32_t splatTarget = view().secondary ? view().splatTarget : 0u;
            if (splatTarget == vulkan::SplatPass::kNoTarget) return;

            std::array<VkImageView, kFramesInFlight> sceneViews{};
            std::array<VkImageView, kFramesInFlight> depthViews{};
            std::array<VkImageView, kFramesInFlight> motionViews{};
            std::array<VkImageView, kFramesInFlight> idsViews{};
            std::array<VkImage, kFramesInFlight>     motionImgs{};
            std::array<VkBuffer, kFramesInFlight>    fogBufs{};
            std::array<VkBuffer, kFramesInFlight>    cloudBufs{};
            std::array<VkBuffer, kFramesInFlight>    lightBufs{};
            std::array<VkImageView, kFramesInFlight> splatDepthViews{};
            std::array<VkImage, kFramesInFlight>     splatDepthImgs{};
            for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                sceneViews[f]  = view().bloom_->sceneHdrView(f);
                depthViews[f]  = view().rasterGbufs[f].depth.view;
                motionViews[f] = view().rasterGbufs[f].motion.view;
                motionImgs[f]  = view().rasterGbufs[f].motion.image;
                idsViews[f]    = view().rasterGbufs[f].ids.view;
                splatDepthViews[f] = view().rasterGbufs[f].splatDepth.view;
                splatDepthImgs[f]  = view().rasterGbufs[f].splatDepth.image;
                fogBufs[f]     = fogUbos[f].handle;
                cloudBufs[f]   = cloudUbos[f].handle;
                lightBufs[f]   = lightsUbos[f].handle;
            }
            vulkan::SplatPass::ResizeInputs sin{};
            sin.sceneHdrPerFrame = sceneViews.data();
            sin.depthPerFrame    = depthViews.data();
            sin.motionPerFrame   = motionViews.data();
            sin.motionImages     = motionImgs.data();
            sin.idsPerFrame      = idsViews.data();
            sin.splatDepthPerFrame = splatDepthViews.data();
            sin.splatDepthImages   = splatDepthImgs.data();
            sin.fogUbos          = fogBufs.data();
            sin.cloudUbos        = cloudBufs.data();
            sin.lightsUbos       = lightBufs.data();
            sin.envView          = envImage.view;
            sin.envSampler       = envImage.sampler;
            sin.envMips          = envImage.mipLevels;
            splat_->resize(renderExtent().width, renderExtent().height, sin, splatTarget);
        }

void VulkanRenderer::Impl::rewriteDeferredDescriptors(int onlyFrame) {
            // onlyFrame >= 0: rewrite only that FIF slot's sets (fence-proven
            // idle at frame start — the per-FIF deferred refresh that replaced
            // the material-texture-swap vkDeviceWaitIdle). onlyFrame < 0:
            // rewrite all slots (device-drained call sites: scene build, resize).
            // Needs a built TLAS (binding 8) + material buffer (binding 9). Both
            // come from the scene build; before then there's nothing to bind and
            // the deferred pass can't dispatch anyway. ensureSceneBuilt calls
            // this right after the TLAS build, so the first valid write lands
            // before the first deferred dispatch. (Don't clear the dirty flag on
            // this early-out: the pending refresh still owes a write once the
            // scene builds — the all-slots rewrite there will satisfy it.)
            // Without ray query there is no TLAS; the material buffer, which
            // the same scene build creates, says the scene is bound instead.
            const bool sceneBound = ctx->rayQuerySupported()
                    ? tlas != VK_NULL_HANDLE
                    : materialDescsBuffers[0].handle != VK_NULL_HANDLE;
            if (!view().deferredShade_ || !sceneBound) return;
            // The slot's refresh is done: its callers take every live view. The
            // all-slots form is for one view (created, resized), and what an
            // edit of the scene owes the other views stands: cleared here, their
            // sets went on naming the image, the buffer or the TLAS the edit
            // retired. Where it was called for every view it costs a refresh
            // more.
            if (onlyFrame >= 0) deferredDescDirty_[onlyFrame] = false;
            std::array<VkBuffer, kFramesInFlight>    camBufs{};
            std::array<VkBuffer, kFramesInFlight>    lightBufs{};
            std::array<VkBuffer, kFramesInFlight>    matBufs{};
            std::array<VkBuffer, kFramesInFlight>    emBufs{};
            std::array<VkImageView, kFramesInFlight> normalViews{};
            std::array<VkImageView, kFramesInFlight> depthViews{};
            std::array<VkImageView, kFramesInFlight> idsViews{};
            std::array<VkImageView, kFramesInFlight> albedoViews{};
            std::array<VkImageView, kFramesInFlight> uvViews{};
            std::array<VkImageView, kFramesInFlight> motionViews{};
            std::array<VkImageView, kFramesInFlight> indirectViews{};
            std::array<VkImageView, kFramesInFlight> momentsSqViews{};
            std::array<VkImageView, kFramesInFlight> atrousAViews{};
            std::array<VkImageView, kFramesInFlight> atrousBViews{};
            std::array<VkImageView, kFramesInFlight> reflectViews{};
            std::array<VkImageView, kFramesInFlight> reflAuxViews{};
            std::array<VkImageView, kFramesInFlight> shadowVisViews{};
            std::array<VkImageView, kFramesInFlight> directUViews{};
            std::array<VkImageView, kFramesInFlight> demodColorViews{};
            std::array<VkImageView, kFramesInFlight> shadowAtrousAViews{};
            std::array<VkImageView, kFramesInFlight> shadowAtrousBViews{};
            std::array<VkImageView, kFramesInFlight> froxelScatterViews{};
            std::array<VkImageView, kFramesInFlight> froxelLutViews{};
            std::array<VkImageView, kFramesInFlight> cloudColorViews{};
            std::array<VkImageView, kFramesInFlight> cloudAuxViews{};
            std::array<VkImageView, kFramesInFlight> cloudShadowViews{};
            std::array<VkImageView, kFramesInFlight> cloudSkyViews{};
            std::array<VkImageView, kFramesInFlight> rtaoViews{};
            std::array<VkImageView, kFramesInFlight> rtaoAuxViews{};
            std::array<VkImageView, kFramesInFlight> fogHalfViews{};
            std::array<VkImageView, kFramesInFlight> giHalfViews{};
            std::array<VkImageView, kFramesInFlight> giHalfDirViews{};
            std::array<VkImageView, kFramesInFlight> giGuideViews{};
            std::array<VkImageView, kFramesInFlight> rrDiffuseAlbedoViews{};
            std::array<VkImageView, kFramesInFlight> rrSpecularAlbedoViews{};
            std::array<VkImageView, kFramesInFlight> rrNormalRoughViews{};
            std::array<VkImageView, kFramesInFlight> rrHitDistViews{};
            std::array<VkImageView, kFramesInFlight> sceneHdrViews{};
            std::array<VkBuffer, kFramesInFlight> fogBufs{};
            std::array<VkBuffer, kFramesInFlight> cloudBufs{};
            std::array<VkBuffer, kFramesInFlight> clusterGridBufs{};
            std::array<VkBuffer, kFramesInFlight> clusterLightBufs{};
            // MSAA raw raster attachments (dispatch B). Real views when
            // gbufMsaaSamples_>1 and they exist; the 1x1 dummy MS images
            // otherwise (msaa=1's default path, or the brief window before
            // the first MSAA image realloc completes).
            std::array<VkImageView, kFramesInFlight> normalMSViews{};
            std::array<VkImageView, kFramesInFlight> depthMSViews{};
            std::array<VkImageView, kFramesInFlight> idsMSViews{};
            std::array<VkImageView, kFramesInFlight> albedoMSViews{};
            std::array<VkImageView, kFramesInFlight> uvMSViews{};
            for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                camBufs[f]       = view().cameraUbos[f].handle;
                lightBufs[f]     = lightsUbos[f].handle;
                fogBufs[f]       = fogUbos[f].handle;
                cloudBufs[f]     = cloudUbos[f].handle;
                clusterGridBufs[f]  = clusterGridBuffers[f].handle;
                clusterLightBufs[f] = clusterLightsBuffers[f].handle;
                matBufs[f]       = materialDescsBuffers[f].handle;
                emBufs[f]        = emissiveTriBuffers[f].handle;
                normalViews[f]   = view().rasterGbufs[f].normal.view;
                depthViews[f]    = view().rasterGbufs[f].depth.view;
                idsViews[f]      = view().rasterGbufs[f].ids.view;
                albedoViews[f]   = view().rasterGbufs[f].albedo.view;
                uvViews[f]       = view().rasterGbufs[f].uv.view;
                motionViews[f]   = view().rasterGbufs[f].motion.view;
                indirectViews[f] = view().rasterGbufs[f].indirect.view;
                momentsSqViews[f]= view().rasterGbufs[f].momentsSq.view;
                atrousAViews[f]  = view().rasterGbufs[f].atrousA.view;
                atrousBViews[f]  = view().rasterGbufs[f].atrousB.view;
                reflectViews[f]  = view().rasterGbufs[f].reflect.view;
                reflAuxViews[f]  = view().rasterGbufs[f].reflAux.view;
                shadowVisViews[f]     = view().rasterGbufs[f].shadowVis.view;
                directUViews[f]       = view().rasterGbufs[f].directU.view;
                demodColorViews[f]    = view().rasterGbufs[f].demodColor.view;
                shadowAtrousAViews[f] = view().rasterGbufs[f].shadowAtrousA.view;
                shadowAtrousBViews[f] = view().rasterGbufs[f].shadowAtrousB.view;
                froxelScatterViews[f] = view().rasterGbufs[f].froxelScatter.view;
                froxelLutViews[f]     = view().rasterGbufs[f].froxelLut.view;
                cloudColorViews[f]    = view().rasterGbufs[f].cloudColor.view;
                cloudAuxViews[f]      = view().rasterGbufs[f].cloudAux.view;
                cloudShadowViews[f]   = view().rasterGbufs[f].cloudShadow.view;
                cloudSkyViews[f]      = view().rasterGbufs[f].cloudSky.view;
                rtaoViews[f]          = view().rasterGbufs[f].rtao.view;
                rtaoAuxViews[f]       = view().rasterGbufs[f].rtaoAux.view;
                fogHalfViews[f]       = view().rasterGbufs[f].fogHalf.view;
                giHalfViews[f]        = view().rasterGbufs[f].giHalf.view;
                giHalfDirViews[f]     = view().rasterGbufs[f].giHalfDir.view;
                giGuideViews[f]       = view().rasterGbufs[f].giGuide.view;
                rrDiffuseAlbedoViews[f]  = view().rasterGbufs[f].rrDiffuseAlbedo.view;
                rrSpecularAlbedoViews[f] = view().rasterGbufs[f].rrSpecularAlbedo.view;
                rrNormalRoughViews[f]    = view().rasterGbufs[f].rrNormalRough.view;
                rrHitDistViews[f]        = view().rasterGbufs[f].rrHitDist.view;
                sceneHdrViews[f] = view().bloom_->sceneHdrView(f);
                const bool haveMS = gbufMsaaSamples_ > 1 && view().rasterGbufs[f].normalMS.view != VK_NULL_HANDLE;
                normalMSViews[f] = haveMS ? view().rasterGbufs[f].normalMS.view : gbufDummyMS_[0].view;
                depthMSViews[f]  = haveMS ? view().rasterGbufs[f].depthMS.view  : gbufDummyMS_[1].view;
                idsMSViews[f]    = haveMS ? view().rasterGbufs[f].idsMS.view    : gbufDummyMS_[2].view;
                uvMSViews[f]     = haveMS ? view().rasterGbufs[f].uvMS.view     : gbufDummyMS_[3].view;
                albedoMSViews[f] = haveMS ? view().rasterGbufs[f].albedoMS.view : gbufDummyMS_[4].view;
            }
            // Bindless material-texture array for reflected-hit texturing —
            // same source the RT set's binding 8 uses.
            std::array<VkDescriptorImageInfo, kMaxMaterialTextures> matTexInfos{};
            fillMaterialTextureInfos(matTexInfos);

            vulkan::DeferredShade::DescriptorWriteInputs in{};
            in.cameraUbo        = camBufs.data();
            in.lightsUbo        = lightBufs.data();
            in.envView          = envImage.view;
            in.envSampler       = envImage.sampler;
            in.gbufNormal       = normalViews.data();
            in.gbufDepth        = depthViews.data();
            in.gbufIds          = idsViews.data();
            in.gbufAlbedo       = albedoViews.data();
            in.gbufUv           = uvViews.data();
            in.gbufMotion       = motionViews.data();
            in.indirect         = indirectViews.data();
            in.momentsSq        = momentsSqViews.data();
            in.atrousA          = atrousAViews.data();
            in.atrousB          = atrousBViews.data();
            in.reflect          = reflectViews.data();
            in.reflAux          = reflAuxViews.data();
            in.shadowVis        = shadowVisViews.data();
            in.directU          = directUViews.data();
            in.demodColor       = demodColorViews.data();
            in.shadowAtrousA    = shadowAtrousAViews.data();
            in.shadowAtrousB    = shadowAtrousBViews.data();
            in.clusterGrid      = clusterGridBufs.data();
            in.clusterLights    = clusterLightBufs.data();
            in.froxelScatter    = froxelScatterViews.data();
            in.froxelLut        = froxelLutViews.data();
            in.cloudColor       = cloudColorViews.data();
            in.cloudAux         = cloudAuxViews.data();
            in.cloudShadow      = cloudShadowViews.data();
            in.cloudSky         = cloudSkyViews.data();
            in.rtao             = rtaoViews.data();
            in.rtaoAux          = rtaoAuxViews.data();
            in.fogHalf          = fogHalfViews.data();
            in.giHalf           = giHalfViews.data();
            in.giHalfDir        = giHalfDirViews.data();
            in.giGuide          = giGuideViews.data();
            in.rrDiffuseAlbedo  = rrDiffuseAlbedoViews.data();
            in.rrSpecularAlbedo = rrSpecularAlbedoViews.data();
            in.rrNormalRough    = rrNormalRoughViews.data();
            in.rrHitDist        = rrHitDistViews.data();
            in.sceneHdr         = sceneHdrViews.data();
            in.fogBuf           = fogBufs.data();
            in.fogRange         = sizeof(GpuFogUbo);
            in.cloudUbo         = cloudBufs.data();
            in.cloudRange       = sizeof(GpuCloudUbo);
            in.tlas             = tlas;
            in.materialBuf      = matBufs.data();
            std::array<VkBuffer, kFramesInFlight> geomBufs{};
            for (uint32_t f = 0; f < kFramesInFlight; ++f)
                geomBufs[f] = geometryDescsBuffers[f].handle;
            in.geomDescBuf      = geomBufs.data();
            in.materialTex      = matTexInfos.data();
            in.materialTexCount = kMaxMaterialTextures;
            in.emissiveTriBuf   = emBufs.data();
            // Ocean textures for the thin-shell water branch. These renderer
            // members are the live ocean's FFT-fine view/sampler (or a 1×1
            // dummy + tile size 0 when no DisplacedMesh is present).
            // ensureDisplacedState sets them BEFORE the scene-build descriptor
            // rewrite that calls us, so the deferred set always picks up the
            // current ocean state.
            in.oceanFineView    = oceanFineHeightView;
            in.oceanFineSampler = oceanFineHeightSampler;
            in.oceanMidView     = oceanMidMomentsView;
            in.oceanMidSampler  = oceanMidMomentsSampler;
            // Crest foam: the live ocean's texture or the foam dummy (both
            // GENERAL), and the foam photograph once an ocean has had it uploaded,
            // the foam detail tile standing in until then (both READ_ONLY).
            in.oceanCrestFoamView    = oceanCrestFoamView;
            in.oceanCrestFoamSampler = oceanCrestFoamSampler;
            in.oceanClimateView      = oceanClimateView;
            in.oceanClimateSampler   = oceanClimateSampler;
            in.oceanClimateLayout    = oceanClimateLayout;
            const bool crestPattern  = crestFoamPatternImage.view != VK_NULL_HANDLE;
            in.crestFoamPatternView    = crestPattern ? crestFoamPatternImage.view : foamDetailImage.view;
            in.crestFoamPatternSampler = crestPattern ? crestFoamPatternImage.sampler : foamDetailImage.sampler;
            in.oceanWakeView    = oceanWakeView;
            in.oceanWakeSampler = wakeField_->sampler();
            in.oceanRippleView    = oceanRippleView;
            in.oceanRippleSampler = wakeField_->rippleSampler();
            // Shared blue-noise tile — dithers the deferred GI hemisphere
            // directions so the 1-spp residual denoises cleanly instead of
            // showing as AO speckle.
            in.blueNoise         = blueNoiseImage.view;
            // Probe GI (bindings 36/37/54) — the SH store + per-frame grid UBO
            // + Chebyshev depth store ProbeGI owns. Real buffers even when the
            // feature is off (the grid UBO's enable flag gates sampling).
            in.probeShBuf       = probeGI_->shBuffer();
            in.probeGridUbo     = probeGI_->gridUbos();
            in.probeDepthBuf    = probeGI_->depthBuffer();
            in.probeDepthAtlas  = probeGI_->depthAtlasView();
            // Raster camera UBOs (binding 57) — cloud_march.comp's temporal
            // reprojection reads last frame's view-proj from them.
            std::array<VkBuffer, kFramesInFlight> rasterCamBufs{};
            for (uint32_t f = 0; f < kFramesInFlight; ++f)
                rasterCamBufs[f] = view().rasterCameraUbos[f].handle;
            in.rasterCamUbo     = rasterCamBufs.data();
            in.gbufNormalMS     = normalMSViews.data();
            in.gbufDepthMS      = depthMSViews.data();
            in.gbufIdsMS        = idsMSViews.data();
            in.gbufAlbedoMS     = albedoMSViews.data();
            in.gbufUvMS         = uvMSViews.data();
            // ParticleField density volumes (bindings 67/68). World-anchored
            // and therefore shared by every view: the same handles go into the
            // primary's set and each secondary's (plan R9).
            // Every slot is filled — live volumes first, the 1×1×1 dummy for
            // the rest — so the set is complete on a scene that has no dust and
            // on one that just lost its last field.
            ensureParticleDensityResources();
            std::array<VkImageView, vulkan::kMaxDensityFields> pdViews{};
            std::array<VkImageView, vulkan::kMaxDensityFields> pdLinViews{};
            // A solved volume's temperature (binding 99); every other slot, a
            // particle field's included, takes the r16f dummy, which the
            // shade never samples for it.
            std::array<VkImageView, vulkan::kMaxDensityFields> pdTempViews{};
            {
                uint32_t n = 0;
                if (particleFieldPass_) {
                    for (const auto& v : particleFieldPass_->densityVolumes()) {
                        if (n >= vulkan::kMaxDensityFields) break;
                        pdLinViews[n]  = v.linView;
                        pdTempViews[n] = v.tempView != VK_NULL_HANDLE ? v.tempView : particleDensityLinDummy_.view;
                        pdViews[n++]   = v.view;
                    }
                }
                for (uint32_t i = n; i < vulkan::kMaxDensityFields; ++i) {
                    pdViews[i]     = particleDensityDummy_.view;
                    pdLinViews[i]  = particleDensityLinDummy_.view;
                    pdTempViews[i] = particleDensityLinDummy_.view;
                }
            }
            std::array<VkBuffer, kFramesInFlight> pdUbos{};
            for (uint32_t f = 0; f < kFramesInFlight; ++f)
                pdUbos[f] = particleDensityUbos_[f].handle;
            in.particleDensity      = pdViews.data();
            in.particleDensityLin   = pdLinViews.data();
            in.particleDensityTemp  = pdTempViews.data();
            in.particleDensityCount = vulkan::kMaxDensityFields;
            in.particleDensityUbo   = pdUbos.data();
            // Splat reflection volumes (bindings 70/71) — the pdViews block
            // above, copied. World-anchored like the density volumes and
            // therefore SHARED by every view: the same handles go into the
            // primary's set and each secondary's, which is harmless because
            // what actually turns the march on is the shade's flags bit 12,
            // and that is set for the primary only (addSceneDispatchPasses).
            // Every slot is filled — live volumes first, the 1×1×1 dummy for
            // the rest — so the set is complete on a scene that has no splats
            // and on one that just lost its last cloud.
            std::array<VkImageView, vulkan::kMaxSplatVolumes> svViews{};
            splatVolumeBindViews(svViews);
            std::array<VkBuffer, kFramesInFlight> svUbos{};
            for (uint32_t f = 0; f < kFramesInFlight; ++f)
                svUbos[f] = splatVolumeUbos_[f].handle;
            in.splatVolume      = svViews.data();
            in.splatVolumeCount = vulkan::kMaxSplatVolumes;
            in.splatVolumeUbo   = svUbos.data();
            // Shadow maps (bindings 80-83): the view's live maps or the dummies,
            // per slot, as syncShadowDescriptors keeps them from frame to frame.
            ensureShadowDummies();
            std::array<ShadowBinding, kFramesInFlight> smBind{};
            std::array<VkImageView, kFramesInFlight> smCasc{}, smSpot{}, smPoint{};
            std::array<VkBuffer, kFramesInFlight> smUbo{};
            for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                smBind[f]  = shadowBindingFor(f);
                smCasc[f]  = smBind[f].cascades;
                smSpot[f]  = smBind[f].spots;
                smPoint[f] = smBind[f].points;
                smUbo[f]   = smBind[f].ubo;
            }
            in.shadowCascades = smCasc.data();
            in.shadowSpots    = smSpot.data();
            in.shadowPoints   = smPoint.data();
            in.shadowUbo      = smUbo.data();
            // The water's mirror view (94-98): the primary's shade reads the
            // mirror's camera and G-buffer while one exists; every other view,
            // and the primary without one, reads the all-zero block and its
            // own G-buffer (never sampled: the block says there is no mirror).
            ensureWaterMirrorUbos();
            const ViewContext* mirror = (!view().secondary && waterMirrorView_ != 0u) ? findView(waterMirrorView_) : nullptr;
            if (mirror && (mirror->pendingCreate || mirror->pendingDestroy ||
                           mirror->rasterGbufs[0].depth.view == VK_NULL_HANDLE))
                mirror = nullptr;
            std::array<VkBuffer, kFramesInFlight> mirrorUbo{};
            std::array<VkImageView, kFramesInFlight> mirrorN{}, mirrorD{}, mirrorI{}, mirrorA{};
            for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                const auto& gb = mirror ? mirror->rasterGbufs[f] : view().rasterGbufs[f];
                mirrorUbo[f] = mirror ? waterMirrorUbos_[f].handle : waterMirrorUboOff_.handle;
                mirrorN[f]   = gb.normal.view;
                mirrorD[f]   = gb.depth.view;
                mirrorI[f]   = gb.ids.view;
                mirrorA[f]   = gb.albedo.view;
            }
            in.waterMirrorUbo    = mirrorUbo.data();
            in.waterMirrorNormal = mirrorN.data();
            in.waterMirrorDepth  = mirrorD.data();
            in.waterMirrorIds    = mirrorI.data();
            in.waterMirrorAlbedo = mirrorA.data();
            // The cloud layer's noise, or the density table's cleared 1x1x1 volume
            // until clouds are set (ensureCloudNoise).
            const auto cloudNoise = [&](const Image2D& img) {
                return img.view != VK_NULL_HANDLE
                               ? VkDescriptorImageInfo{img.sampler, img.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
                               : VkDescriptorImageInfo{blueNoiseImage.sampler, particleDensityLinDummy_.view, VK_IMAGE_LAYOUT_GENERAL};
            };
            in.cloudShapeNoise  = cloudNoise(cloudShapeNoise_);
            in.cloudDetailNoise = cloudNoise(cloudDetailNoise_);
            view().deferredShade_->rewriteDescriptors(in, onlyFrame);
            for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                if (onlyFrame < 0 || static_cast<uint32_t>(onlyFrame) == f) view().shadowBoundGen[f] = smBind[f].gen;
            }
            // The set now names the pass's CURRENT volume list; record that so
            // the per-frame check in updateParticleDensityUbo can tell an
            // already-correct set from a stale one. Only in the per-slot form,
            // as with deferredDescDirty_ above.
            if (onlyFrame >= 0)
                particleDensityDescGen_[onlyFrame] = particleFieldPass_ ? particleFieldPass_->densityGeneration() : 0u;
            // Same bookkeeping for the splat volume table — but keyed on the
            // BOUND VIEW LIST, not on the generation alone. See
            // splatVolumeBindKey for why the difference is load-bearing rather
            // than cosmetic.
            if (onlyFrame >= 0) splatVolumeDescKey_[onlyFrame] = splatVolumeBindKey();
            // The probe UPDATE pass consumes the same scene inputs (TLAS,
            // lights, env, material/geometry/emissive buffers) — keep its set
            // in lockstep with the deferred one.
            {
                vulkan::ProbeGI::DescriptorWriteInputs pin{};
                pin.lightsUbo        = lightBufs.data();
                pin.envView          = envImage.view;
                pin.envSampler       = envImage.sampler;
                pin.tlas             = tlas;
                pin.materialBuf      = matBufs.data();
                pin.geomDescBuf      = geomBufs.data();
                pin.materialTex      = matTexInfos.data();
                pin.materialTexCount = kMaxMaterialTextures;
                pin.emissiveTriBuf   = emBufs.data();
                pin.clusterLights    = clusterLightBufs.data();
                probeGI_->rewriteDescriptors(pin, onlyFrame);
            }
            // The path tracer binds the same scene inputs plus the PRIMARY
            // view's camera block (it traces the primary view whichever
            // view's set this rewrite is for).
            if (pathTracer_ && pathTracer_->available()) {
                std::array<VkBuffer, kFramesInFlight> ptCamBufs{};
                for (uint32_t f = 0; f < kFramesInFlight; ++f)
                    ptCamBufs[f] = primaryView().cameraUbos[f].handle;
                vulkan::PathTracer::DescriptorWriteInputs tin{};
                tin.cameraUbo        = ptCamBufs.data();
                tin.lightsUbo        = lightBufs.data();
                tin.envView          = envImage.view;
                tin.envSampler       = envImage.sampler;
                tin.tlas             = tlas;
                tin.materialBuf      = matBufs.data();
                tin.geomDescBuf      = geomBufs.data();
                tin.materialTex      = matTexInfos.data();
                tin.materialTexCount = kMaxMaterialTextures;
                tin.emissiveTriBuf   = emBufs.data();
                tin.clusterLights    = clusterLightBufs.data();
                tin.fogUbo           = fogBufs.data();
                tin.particleDensity     = pdViews.data();
                tin.particleDensityLin  = pdLinViews.data();
                tin.particleDensityTemp = pdTempViews.data();
                tin.particleDensityUbo  = pdUbos.data();
                tin.cloudUbo           = cloudBufs.data();
                tin.cloudRange         = sizeof(GpuCloudUbo);
                tin.cloudShapeNoise    = in.cloudShapeNoise;
                tin.cloudDetailNoise   = in.cloudDetailNoise;
                tin.oceanFineView      = oceanFineHeightView;
                tin.oceanFineSampler   = oceanFineHeightSampler;
                if (wakeField_) {
                    tin.oceanWakeView      = oceanWakeView;
                    tin.oceanWakeSampler   = wakeField_->sampler();
                    tin.oceanRippleView    = oceanRippleView;
                    tin.oceanRippleSampler = wakeField_->rippleSampler();
                }
                pathTracer_->rewriteDescriptors(tin, onlyFrame);
            }
        }

void VulkanRenderer::Impl::fitProbeGridToScene() {
            if (!probeGI_ || lastVisibleEntries_.empty()) return;
            THREEPP_CPUPROF("frame.J1p_probeFit");
            Box3 sceneBox;
            // The same over the spans that stood still since the last layout.
            Box3 stillBox;
            // Per SPAN (all its entries share the mesh, the flags and the
            // hidden state), the union of each kProbeChunk entries cached
            // until its matrices or bounds move (EntrySpan::probeChunks).
            constexpr uint32_t kChunk = EntrySpan::kProbeChunk;
            for (auto& sp : entrySpans_) {
                if (sp.count == 0u) continue;
                const MeshEntry& e0 = lastVisibleEntries_[sp.first];
                if (e0.isOverlay || e0.isParticle) continue;
                if (e0.sensorOnly) continue;// must not move the GI grid the camera sees
                if (sp.hidden) continue;// hidden at run time: not in the scene the camera sees
                const uint32_t nChunks = (sp.count + kChunk - 1u) / kChunk;
                if (sp.probeChunks.size() != nChunks) sp.probeChunks.resize(nChunks);
                if (sp.probeChunksValid < nChunks) {
                    auto geom = sp.mesh->geometry();
                    Box3 localBox;// the record's box: a displacementMap's moved positions
                    const bool haveBox = geom && boundsOf(*geom, localBox) && !localBox.isEmpty();
                    // A box under an affine matrix spans its centre, moved,
                    // give or take |M| times its half size: what its eight
                    // corners span, with far less work. It counts where plants
                    // are placed anew around a camera on the move: all their
                    // rows are measured again at the next fit.
                    const auto& lo = localBox.min();
                    const auto& hi = localBox.max();
                    const float cx = 0.5f * (lo.x + hi.x), cy = 0.5f * (lo.y + hi.y), cz = 0.5f * (lo.z + hi.z);
                    const float ex = 0.5f * (hi.x - lo.x), ey = 0.5f * (hi.y - lo.y), ez = 0.5f * (hi.z - lo.z);
                    for (uint32_t ch = sp.probeChunksValid; ch < nChunks; ++ch) {
                        constexpr float kInf = std::numeric_limits<float>::infinity();
                        auto& c = sp.probeChunks[ch];
                        c = {kInf, kInf, kInf, -kInf, -kInf, -kInf};
                        if (!haveBox) continue;
                        const uint32_t j1 = std::min(sp.count, (ch + 1u) * kChunk);
                        for (uint32_t j = ch * kChunk; j < j1; ++j) {
                            const float* m = lastVisibleEntries_[sp.first + j].worldMatrix.data();
                            if (m[15] == 0.f) continue;// all zeros: a row drawn nowhere
                            for (int a = 0; a < 3; ++a) {
                                const float mid  = m[a] * cx + m[a + 4] * cy + m[a + 8] * cz + m[a + 12];
                                const float half = std::abs(m[a]) * ex + std::abs(m[a + 4]) * ey + std::abs(m[a + 8]) * ez;
                                c[a]     = std::min(c[a], mid - half);
                                c[a + 3] = std::max(c[a + 3], mid + half);
                            }
                        }
                    }
                    sp.probeChunksValid = nChunks;
                }
                for (const auto& c : sp.probeChunks) {
                    if (c[0] > c[3] || c[1] > c[4] || c[2] > c[5]) continue;// empty
                    const Box3 b(Vector3(c[0], c[1], c[2]), Vector3(c[3], c[4], c[5]));
                    sceneBox.union_(b);
                    if (!sp.probeMoved) stillBox.union_(b);
                }
            }
            if (sceneBox.isEmpty()) return;
            const float mn[3] = {sceneBox.min().x, sceneBox.min().y, sceneBox.min().z};
            const float mx[3] = {sceneBox.max().x, sceneBox.max().y, sceneBox.max().z};
            // A re-fit comes after a structural change, wherever the movers
            // happen to be at that moment: tracers past the end of the floor
            // stretch the box, and a grid laid out again clears every probe
            // (16 updates of the whole grid in one frame, some 10 ms). So the
            // question is asked of what stood still since the last layout.
            // Its box the same, to half a cell, the change was not one the
            // grid has to follow (a mesh shown or added inside the scene, an
            // instance count changed, a mover added or removed), and the grid
            // stays. When it moved, the grid is laid out over the whole scene
            // as always, movers included.
            const bool stillEmpty = stillBox.isEmpty();
            const float still[6] = {stillBox.min().x, stillBox.min().y, stillBox.min().z,
                                    stillBox.max().x, stillBox.max().y, stillBox.max().z};
            if (probeGI_->gridFitted() && probeFitStillValid_) {
                const bool wasEmpty = probeFitStill_[0] > probeFitStill_[3];
                bool same = stillEmpty == wasEmpty;
                const float* cell = probeGI_->gridSpacing();
                for (int a = 0; a < 3 && same && !stillEmpty; ++a) {
                    const float tol = 0.5f * cell[a];
                    same = std::abs(still[a] - probeFitStill_[a]) <= tol &&
                           std::abs(still[a + 3] - probeFitStill_[a + 3]) <= tol;
                }
                if (same) {
                    THREEPP_LOGF(vulkan::kLogProbe, Debug, "fit frame=%llu kept: what stands still has the same box",
                                 static_cast<unsigned long long>(frameSerial_));
                    return;
                }
            }
            if (stillEmpty) {
                probeFitStill_[0] = probeFitStill_[1] = probeFitStill_[2] = 1.f;
                probeFitStill_[3] = probeFitStill_[4] = probeFitStill_[5] = -1.f;
            } else {
                std::copy(still, still + 6, probeFitStill_);
            }
            probeFitStillValid_ = true;
            for (auto& sp : entrySpans_) sp.probeMoved = false;
            THREEPP_LOGF(vulkan::kLogProbe, Debug, "fit frame=%llu entries=%zu box=(%.6f %.6f %.6f)-(%.6f %.6f %.6f)",
                         static_cast<unsigned long long>(frameSerial_), lastVisibleEntries_.size(),
                         mn[0], mn[1], mn[2], mx[0], mx[1], mx[2]);
            probeGI_->setGridBounds(mn, mx);
        }

// The ParticleField pass, created on demand. Extracted from
// ensureHybridResources so that enableParticleFieldInterop can bring it up
// BEFORE the first frame: an application must be able to export a field's
// positions and arm its device copy at setup, rather than polling for a frame
// in which the field renders nothing and the renderer complains that no copy
// was registered.
void VulkanRenderer::Impl::ensureParticleFieldPass() {

    if (particleFieldPass_) return;
    particleFieldPass_ = std::make_unique<vulkan::ParticleFieldPass>(
            *ctx, [this](Buffer&& b) { retire(std::move(b)); },
            // The density volume is an IMAGE and is named by every view's
            // descriptor set, so it retires on the same frame-serial rule as
            // everything else.
            [this](Image2D&& i) { retire(std::move(i)); },
            [this](uint32_t w, uint32_t h, uint32_t d, VkFormat fmt,
                   VkImageUsageFlags usage, const char* name) {
                return createImage3D(w, h, d, fmt, usage, name);
            });
    // A grid liquid's surface mesh: the buffers its geometry's record keeps (VulkanCoreGeometry.cpp).
    particleFieldPass_->setSurfaceTarget([this](const BufferGeometry& g, uint64_t& v, uint64_t& n, uint32_t& c) {
        return gpuSurfaceTarget(g, v, n, c);
    });
    // The ocean a spray is thrown from (ParticleField::Spray::ocean), as its whitecaps read it.
    particleFieldPass_->setSpraySea([this](const DisplacedMesh& dm, vulkan::SpraySea& s) { return describeSpraySea(dm, s); });
}

void VulkanRenderer::Impl::ensureGbufDummyMS() {
            if (gbufDummyMSCreated_) return;
            const VkFormat fmts[5] = {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT,
                                      VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R16G16B16A16_SFLOAT,
                                      VK_FORMAT_R8G8B8A8_UNORM};
            const VkImageAspectFlags aspects[5] = {VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
                                                   VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                                                   VK_IMAGE_ASPECT_COLOR_BIT};
            const char* names[5] = {"gbufDummyMS.normal", "gbufDummyMS.depth", "gbufDummyMS.ids",
                                    "gbufDummyMS.uv", "gbufDummyMS.albedo"};
            // Any multisample count satisfies the sampler2DMS binding (the
            // SPIR-V type encodes "multisampled", not a count, and the texels
            // are never meaningfully read) — but the count still has to be one
            // this device can CREATE. 2x is optional in the spec and absent on
            // lavapipe (1|4), where these five creates were the validation CI
            // gate's first real catch; 4x is the mandatory fallback.
            const VkSampleCountFlagBits dummySamples = gbufMsaaCountSupported(2)
                    ? VK_SAMPLE_COUNT_2_BIT
                    : VK_SAMPLE_COUNT_4_BIT;
            for (int i = 0; i < 5; ++i) {
                const VkImageUsageFlags usage = (aspects[i] == VK_IMAGE_ASPECT_DEPTH_BIT)
                        ? (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
                        : (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
                gbufDummyMS_[i] = createAttachmentImage2D(1, 1, fmts[i], usage, aspects[i],
                                                          names[i], dummySamples);
            }
            // Layout-init: SHADER_READ_ONLY (color) / DEPTH_STENCIL_READ_ONLY
            // (depth) — matches what deferred_shade.comp's descriptor binds
            // expect. Contents are never read meaningfully (dispatch B never
            // runs at msaa=1 — pc.shadeMode stays 0), only the layout must be
            // valid to satisfy descriptor/barrier validation.
            VkCommandBuffer initCb = beginOneShot();
            for (int i = 0; i < 5; ++i) {
                VkImageMemoryBarrier b{};
                b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b.newLayout = (aspects[i] == VK_IMAGE_ASPECT_DEPTH_BIT)
                        ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                        : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = gbufDummyMS_[i].image;
                b.subresourceRange.aspectMask = aspects[i];
                b.subresourceRange.levelCount = 1;
                b.subresourceRange.layerCount = 1;
                b.srcAccessMask = 0;
                b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(initCb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                     0, nullptr, 0, nullptr, 1, &b);
            }
            endAndSubmitOneShot(initCb, "gbufDummyMS init layouts");
            gbufDummyMSCreated_ = true;
        }

void VulkanRenderer::Impl::ensureHybridResources() {
            ensureGbufDummyMS();
            if (gbufSampler_ == VK_NULL_HANDLE) {
                VkSamplerCreateInfo sci{};
                sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
                sci.magFilter    = VK_FILTER_NEAREST;
                sci.minFilter    = VK_FILTER_NEAREST;
                sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                sci.unnormalizedCoordinates = VK_FALSE;
                sci.maxLod       = 0.f;
                check(vkCreateSampler(ctx->device(), &sci, nullptr, &gbufSampler_),
                      "vkCreateSampler(gbuf)");
            }
            // Per-view FIRST, and the order matters: this call creates the
            // shared descriptor set LAYOUT (guarded inside) alongside this
            // view's own pool and sets, and createRasterGbufPipeline below
            // builds its pipeline layout FROM that set layout. Creating the
            // pipeline first hands vkCreatePipelineLayout a NULL set layout —
            // which is not a crash at creation, just a stream of
            // VUID-VkPipelineLayoutCreateInfo-06753 and a pipeline that binds
            // nothing.
            //
            // Guarded on the VIEW's own state rather than the shared render
            // pass: a second view arrives long after the pass exists and must
            // still get its own camera ring, or it would silently render
            // through the primary's camera.
            if (view().rasterCameraUbos[0].handle == VK_NULL_HANDLE) {
                createRasterCameraUbos();
                createRasterDsLayoutAndPool();
            }
            // Shared across every view: the render pass and the pipelines built
            // against it. Created once, by whichever view gets here first
            // (always the primary in practice).
            if (rasterGbufRenderPass == VK_NULL_HANDLE) {
                createRasterGbufRenderPass();
                // Two-phase occlusion load/store variants (compatible).
                createOcclRenderPasses(VK_SAMPLE_COUNT_1_BIT, occlRenderPassA_, occlRenderPassB_, &rasterGbufOnDepthPass);
                createRasterGbufPipeline();
            }
            // Occlusion-cull compute (pipeline + visBits + phase buffers are
            // cheap; the farthest pyramid's IMAGE is only allocated when the
            // feature is enabled — see rewriteBloomDescriptors).
            if (!occl_) {
                occl_    = std::make_unique<vulkan::OcclusionCull>(
                        *ctx, cmdPool, kFramesInFlight,
                        // Retire grown-out shared phase/visBits buffers through the
                        // frame-serial queue: they're single (not per-fif) and may
                        // still be read by a sibling in-flight frame when ensureCapacity
                        // grows them mid-record. Stamped with the frame being recorded.
                        [this](Buffer&& b) { retire(std::move(b)); });
                occlHiz_ = std::make_unique<vulkan::HiZPyramid>(*ctx, kFramesInFlight);
            }
            // GPU per-instance world-matrix expansion (stage 1; producer only).
            // Same retire contract as occl_: its output buffer is shared across
            // frames in flight and growing it mid-record must not free a handle
            // a sibling frame still names.
            if (!instExpand_) {
                instExpand_ = std::make_unique<vulkan::InstanceExpand>(
                        *ctx, kFramesInFlight,
                        [this](Buffer&& b) { retire(std::move(b)); });
            }
            // GPU draw records (stage 2): reads the expansion's output.
            if (!drawGen_) drawGen_ = std::make_unique<vulkan::DrawGen>(*ctx, kFramesInFlight);
            // GPU TLAS instances (stage 5): the same input, ray tracing only.
            if (!tlasGen_ && ctx->rayQuerySupported())
                tlasGen_ = std::make_unique<vulkan::TlasGen>(*ctx, kFramesInFlight);
            // ParticleField device state. Same retire contract again: a field
            // that left the scene may still be named by an in-flight frame.
            ensureParticleFieldPass();
            // MSAA render pass + pipelines — only built when opted in, and
            // rebuilt when the sample count changes (2↔4) or MSAA is turned
            // off (torn down; the 1× path above is untouched either way).
            // gbufMsaaBuiltSamples_ tracks what's currently built so a no-op
            // setGbufferMsaa(N) (already N) doesn't thrash pipelines every
            // ensureHybridResources call.
            const auto wantSamples = gbufMsaaSamples_ == 4 ? VK_SAMPLE_COUNT_4_BIT
                                    : gbufMsaaSamples_ == 2 ? VK_SAMPLE_COUNT_2_BIT
                                                             : VK_SAMPLE_COUNT_1_BIT;
            if (wantSamples != gbufMsaaBuiltSamples_) {
                if (wantSamples == VK_SAMPLE_COUNT_1_BIT) {
                    // Turned MSAA off — tear down the MS render passes/pipelines.
                    // The MS *images* are freed by destroyRasterGbufImages,
                    // called unconditionally from createRasterGbufImages below.
                    destroyRasterGbufMsObjects();
                } else {
                    createRasterGbufRenderPassMS(wantSamples);
                    createRasterGbufPipelineMS(wantSamples);
                    if (occlRenderPassAMS_ != VK_NULL_HANDLE)
                        vkDestroyRenderPass(ctx->device(), occlRenderPassAMS_, nullptr);
                    if (occlRenderPassBMS_ != VK_NULL_HANDLE)
                        vkDestroyRenderPass(ctx->device(), occlRenderPassBMS_, nullptr);
                    createOcclRenderPasses(wantSamples, occlRenderPassAMS_, occlRenderPassBMS_, nullptr);
                }
                gbufMsaaBuiltSamples_ = wantSamples;
                // Force the image block below to re-run even if the extent
                // is unchanged — MS attachments/framebuffer must be (re)created
                // (or freed, on the ==1 branch) for the new sample count.
                view().rasterGbufs[0].width = 0;
            }
            if (overlayWireframePipeline == VK_NULL_HANDLE) {
                createOverlayPipeline();
            }
            if (particlePipelineNormal_ == VK_NULL_HANDLE) {
                createParticlePipeline();
            }
            // Raster G-buffer matches the deferred shade's render extent —
            // the shade compute dispatch reads it 1:1 by launch coord, so it
            // must launch at the same resolution the gbuffer rasterized at.
            const VkExtent2D ext = renderExtent();
            const bool gbufImagesRebuilt =
                    view().rasterGbufs[0].width != ext.width || view().rasterGbufs[0].height != ext.height;
            if (gbufImagesRebuilt) {
                createRasterGbufImages(ext.width, ext.height);
            }
            // GbufResolve — lazily constructed the first time MSAA turns on;
            // descriptors rewritten whenever the MS/resolved image views
            // changed (any image rebuild above) so they never point at
            // stale/destroyed views.
            // Primary only: gbufResolve_ is a single shared instance whose
            // descriptors name ONE view's images. A secondary rebuilding its
            // G-buffer under MSAA would re-point the shared sets at its own
            // images — mid-record, while they may be bound — poisoning the
            // primary's resolve. (Secondary + gbuf-MSAA is unsupported; the
            // secondary renders through whichever pass its own framebuffers
            // provide.)
            if (gbufMsaaSamples_ > 1 && !view().secondary) {
                if (!gbufResolve_) {
                    gbufResolve_ = std::make_unique<vulkan::GbufResolve>(*ctx, kFramesInFlight);
                }
                if (gbufImagesRebuilt) {
                    std::array<VkImageView, kFramesInFlight> nMS{}, mMS{}, iMS{}, uMS{}, aMS{}, dMS{};
                    std::array<VkImageView, kFramesInFlight> nR{}, mR{}, iR{}, uR{}, aR{};
                    for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                        nMS[f] = view().rasterGbufs[f].normalMS.view;
                        mMS[f] = view().rasterGbufs[f].motionMS.view;
                        iMS[f] = view().rasterGbufs[f].idsMS.view;
                        uMS[f] = view().rasterGbufs[f].uvMS.view;
                        aMS[f] = view().rasterGbufs[f].albedoMS.view;
                        dMS[f] = view().rasterGbufs[f].depthMS.view;
                        nR[f]  = view().rasterGbufs[f].normal.view;
                        mR[f]  = view().rasterGbufs[f].motion.view;
                        iR[f]  = view().rasterGbufs[f].ids.view;
                        uR[f]  = view().rasterGbufs[f].uv.view;
                        aR[f]  = view().rasterGbufs[f].albedo.view;
                    }
                    vulkan::GbufResolve::DescriptorWriteInputs gin{};
                    gin.normalMS = nMS.data(); gin.motionMS = mMS.data(); gin.idsMS = iMS.data();
                    gin.uvMS = uMS.data(); gin.albedoMS = aMS.data(); gin.depthMS = dMS.data();
                    gin.normalResolved = nR.data(); gin.motionResolved = mR.data();
                    gin.idsResolved = iR.data(); gin.uvResolved = uR.data(); gin.albedoResolved = aR.data();
                    gbufResolve_->rewriteDescriptors(gin);
                }
            }

            // Occlusion culling's farthest pyramid: only allocated while
            // something tests against it, which is occlusion culling or
            // virtualized geometry's clusters (its image is the whole VRAM
            // cost), and kept in step from then on.
            // This runs before every frame's raster and inherits the resize/
            // MSAA-toggle idle waits, so extent + sample-count changes and a
            // mid-run setOcclusionCulling(true) all land here. Under MSAA
            // the mip-0 source is the RAW MS depth attachment (the resolved
            // depth doesn't exist until gbuf_resolve, which runs AFTER the
            // two-phase raster).
            if (!view().secondary && occlHiz_ &&
                (occlusionCullingEnabled_ || vgeoTwoPhase_ || occlHiz_->valid()) &&
                view().rasterGbufs[0].depth.view != VK_NULL_HANDLE) {
                // Primary only — occlHiz_ is shared; resizing it to a
                // secondary's extent (and re-pointing it at that view's depth)
                // would corrupt the primary's culling and dangle on removeView.
                const bool haveMS = gbufMsaaSamples_ > 1 &&
                                    view().rasterGbufs[0].depthMS.view != VK_NULL_HANDLE;
                std::array<VkImageView, kFramesInFlight> dv{};
                std::array<VkImageView, kFramesInFlight> dvMS{};
                for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                    dv[f]   = view().rasterGbufs[f].depth.view;
                    dvMS[f] = haveMS ? view().rasterGbufs[f].depthMS.view : gbufDummyMS_[1].view;
                }
                occlHiz_->resize(renderExtent(), dv.data(), dvMS.data(),
                                 haveMS ? gbufMsaaSamples_ : 1u);
            }
            // The visibility pass, from the first frame that is to be drawn by
            // triangle: its image and framebuffers, in step with the G-buffer
            // as the pyramid.
            if (!view().secondary && wantsTriangles() && view().rasterGbufs[0].depth.view != VK_NULL_HANDLE) {
                if (!visibility_)
                    visibility_ = std::make_unique<vulkan::VisibilityPass>(
                            *ctx, kFramesInFlight, rasterDsLayout, rasterPipelineLayout, rasterGbufOnDepthPass);
                std::array<VkImageView, kFramesInFlight> dv{};
                for (uint32_t f = 0; f < kFramesInFlight; ++f) dv[f] = view().rasterGbufs[f].depth.view;
                visibility_->resize({view().rasterGbufs[0].width, view().rasterGbufs[0].height}, dv.data());
            }
        }


void VulkanRenderer::Impl::ensureParticleIoSets() {
            if (particleIoDescPool_ != VK_NULL_HANDLE || !view().deferredShade_ ||
                particleCenterBufs_[0].handle == VK_NULL_HANDLE) return;
            VkDescriptorSetLayout ioLayout = view().deferredShade_->particleIoLayout();
            if (ioLayout == VK_NULL_HANDLE) return;
            VkDescriptorPoolSize ips{};
            ips.type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ips.descriptorCount = 2 * kFramesInFlight;
            VkDescriptorPoolCreateInfo ipci{};
            ipci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            ipci.maxSets       = kFramesInFlight;
            ipci.poolSizeCount = 1;
            ipci.pPoolSizes    = &ips;
            check(vkCreateDescriptorPool(ctx->device(), &ipci, nullptr, &particleIoDescPool_),
                  "vkCreateDescriptorPool(particleIo)");
            for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                VkDescriptorSetAllocateInfo asi{};
                asi.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                asi.descriptorPool     = particleIoDescPool_;
                asi.descriptorSetCount = 1;
                asi.pSetLayouts        = &ioLayout;
                check(vkAllocateDescriptorSets(ctx->device(), &asi, &particleIoDescSets_[f]),
                      "vkAllocateDescriptorSets(particleIo)");
                VkDescriptorBufferInfo cbi{};
                cbi.buffer = particleCenterBufs_[f].handle;
                cbi.offset = 0;
                cbi.range  = VK_WHOLE_SIZE;
                VkDescriptorBufferInfo obi{};
                obi.buffer = particleLightBufs_[f].handle;
                obi.offset = 0;
                obi.range  = VK_WHOLE_SIZE;
                VkWriteDescriptorSet w[2]{};
                w[0].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[0].dstSet          = particleIoDescSets_[f];
                w[0].dstBinding      = 0;
                w[0].descriptorCount = 1;
                w[0].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w[0].pBufferInfo     = &cbi;
                w[1].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[1].dstSet          = particleIoDescSets_[f];
                w[1].dstBinding      = 1;
                w[1].descriptorCount = 1;
                w[1].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w[1].pBufferInfo     = &obi;
                vulkan::updateDescriptorSets(ctx->device(), 2, w, 0, nullptr);
            }
        }
}// namespace threepp
