// VulkanRenderer — deferred G-buffer renderer.
//
// Translation-unit layout:
//   vulkan/VulkanCoreImpl.hpp  — VulkanRenderer::Impl, the whole pImpl (TLAS/BLAS,
//                                scene fingerprint, raster G-buffer, deferred shade,
//                                TAA/bloom, fog, lights, skinning, ocean/water, LIDAR,
//                                env-PMREM, camera UBOs). Bodies live in the
//                                vulkan/VulkanCore*.cpp TUs (ctor/dtor in
//                                VulkanCoreInit.cpp); Impl's nested types live in
//                                vulkan/Vulkan{ImplCommon,GpuLayouts,GeometryState,
//                                SceneTypes,ViewContext}.hpp, aliased back into Impl.
//   VulkanRenderer.cpp (this)  — Impl::addSceneDispatchPasses (DeferredShade +
//                                auto-exposure) + the public method bodies.
//
// VulkanRenderer (deferred): the raster G-buffer supplies primary visibility;
//   deferred_shade.comp lights it analytically and adds ray-query accents
//   (shadows, reflections, AO/GI), denoised (SVGF) + TAA-resolved.

// VMA's implementation is compiled in vulkan/VmaImpl.cpp — defining
// VMA_IMPLEMENTATION here rebuilt the whole allocator on every edit to the
// public setters below.
#include "vulkan/VulkanCoreImpl.hpp"

#include "vulkan/FiniteOr.hpp"
#include "vulkan/VulkanCpuPhaseProf.hpp"
#include "vulkan/VulkanLog.hpp"

#include "threepp/extras/DataUtils.hpp"

// stb_image_write - implementation is compiled in utils/StbImageWrite.cpp.
#include "stb_image_write.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace threepp {


    // Deferred scene dispatch: the passes between the G-buffer/AS head and
    // the splats + post tail, for the current view. Every pass declares its
    // resources (the DeferredShade stages from their shaders' reflected
    // bindings) and the graph records the barriers between them.
    //
    // The graph's entry barrier also carries the two dependencies on work
    // recorded before it: the per-frame BLAS/TLAS builds (the probe, RTAO and
    // shade rays traverse them via ray query from COMPUTE) and the previous
    // frame-in-flight's writes to the GI/shadow/reflection histories this
    // frame reprojects from.
    bool VulkanRenderer::Impl::viewRunsRayReconstruction() {
        if (!view().secondary) return useDlssRayReconstruction();
#if defined(THREEPP_WITH_DLSS)
        // A fisheye side view, on its own RR feature.
        const auto& s = view().dlss;
        return viewTakesDlss() && useDlssRayReconstruction() && s.up && s.up->rayReconstructionValid() &&
               !s.up->rayReconstructionFailing();
#else
        return false;
#endif
    }

    bool VulkanRenderer::Impl::rrShadeActive() {
        const auto& g0 = view().rasterGbufs[0];
        return viewRunsRayReconstruction() && g0.rrDiffuseAlbedo.width == region().renderExt.width &&
               g0.rrDiffuseAlbedo.height == region().renderExt.height;
    }

    bool VulkanRenderer::Impl::giHalfActive() {
        const auto& rays = view().rasterGbufs[0].giHalf;
        return giHalfRes_ && !rrShadeActive() && rays.width == (region().renderExt.width + 1u) / 2u &&
               rays.height == (region().renderExt.height + 1u) / 2u;
    }

    void VulkanRenderer::Impl::addSceneDispatchPasses(vulkan::rg::RenderGraph& g) {
        namespace rg = vulkan::rg;
        using Stage  = vulkan::DeferredShade::Stage;
        const uint32_t f = currentFrame;
        auto& shade = *view().deferredShade_;

        // sceneHdr rests in GENERAL between stages; imported first so the
        // descriptor-derived imports below don't pick its layout.
        g.importImage("sceneHdr", view().bloom_->sceneHdrImage(f), VK_IMAGE_ASPECT_COLOR_BIT, 1,
                      VK_IMAGE_LAYOUT_GENERAL);

        // ── Probe-GI update (on by default, setProbeGI) ─────────────────
        // Refresh a round-robin window of world-space irradiance probes
        // BEFORE the shade so this frame's gather taps a current grid. The
        // grid UBO is re-uploaded every frame — its `enabled` flag is what the
        // shader-side sampling gates on.
        if (probeGI_) {
            // The UBO write is per view on purpose: it targets the
            // frame-in-flight slot every view of this frame shares, and the
            // content is identical, so it is idempotent — writing it once per
            // view costs a memcpy and keeps this independent of which view
            // records first.
            probeGI_->updateGridUbo(f, probeGIEnabled_);
            // The DISPATCH is once per FRAME, primary only. probe_update.comp
            // binds no camera anything: it is 2048 probes x 64 world-space ray
            // queries plus a snapshot copy, and running it again for a
            // secondary view did not make anything fresher — it advanced the
            // round-robin cursor and the ray seed (the shader's `frame`) once
            // per view, which made the grid at frame N a function of how many
            // cameras were attached. The gate is VulkanMultiView_test's
            // [probe] section. It stays in this segment rather than moving to
            // the frame head because it must follow the TLAS refit (the probe
            // rays traverse it) and precede the primary's shade, and the
            // primary records first.
            //
            // The hybrid debug-view and events-only frames build no shade for
            // the primary (addPrimaryViewPasses returns after the G-buffer), so
            // on those frames the grid is not updated and a secondary view
            // shades against the one the last full frame left.
            if (probeGIEnabled_ && !view().secondary) {
                if (probeGridDirty_) {
                    fitProbeGridToScene();
                    probeGridDirty_ = false;
                }
                // Camera-centred cascades follow the primary camera (a no-op
                // for the scene-fit grid). Grid moved or re-fitted → the UBO
                // written above is stale; rewrite.
                probeGI_->recentre(probeCamPos_);
                probeGI_->updateGridUbo(f, true);
                // A step in the lighting (a light switched, the emissive power
                // jumped) runs the next kProbeFastBlendFrames updates at the
                // fast blend; see probeLightingStepped.
                if (probeLightingStepped()) probeFastBlendFrames_ = kProbeFastBlendFrames;
                const bool fastBlend = probeFastBlendFrames_ > 0;
                if (probeFastBlendFrames_ > 0) --probeFastBlendFrames_;
                // The bracket covers the snapshot copy recordDispatch opens
                // with as well as the probe rays themselves — they are one
                // cost and the copy is the half that was easy to forget.
                auto pass = g.addPass("probeGI", [this, f, fastBlend](VkCommandBuffer c) {
                    gpuTimings_->begin(c, TP_ProbeGI, f);
                    probeGI_->recordDispatch(c, f, emissiveTriCountThisFrame_,
                                             emissiveTotalPowerThisFrame_,
                                             /*shadows=*/true, envImage.mipLevels, fastBlend,
                                             /*cutoutTest=*/!indirectOpaqueCutouts_);
                    gpuTimings_->end(c, TP_ProbeGI, f);
                });
                probeGI_->declare(g, pass, f);
            }
        }

        // ── Path trace of the primary view (pathTraceBegin) ─────────────
        // One dispatch per frame while a session is active, after the TLAS
        // refit (its rays traverse it) and the probe update, in the primary's
        // segment only: it reads the primary camera and writes nothing the
        // frame shows. The accumulator follows the render extent.
        if (pathTracer_ && pathTracer_->active() && !view().secondary) {
            // Photons for the emitters' caustics: a scene with emitters and a
            // transmissive material in use (a dielectric to the paths); and
            // for the sun's through the waves: a scene with an ocean (its fine
            // cascade) and a sun.
            bool photons = false;
            if (emissiveTriCountThisFrame_ > 0) {
                for (size_t s = 1; s < matTable_.size() && s < matTableRefs_.size() && !photons; ++s)
                    photons = matTableRefs_[s] > 0 && matTable_[s].transmission > 0.f;
            }
            // Running water (MeshStandardMaterial::flow) takes them as an ocean does.
            bool openWater = oceanFineTileSize > 0.f;
            for (size_t s = 1; s < matTable_.size() && s < matTableRefs_.size() && !openWater; ++s)
                openWater = matTableRefs_[s] > 0 && matTable_[s].flow > 0.f && matTable_[s].transmission > 0.f;
            const bool sunPhotons = openWater && shadowSun_.valid && shadowSun_.dir[1] > 0.f;
            pathTracer_->prepare(f, region().renderExt, region().swapExt, photons, sunPhotons);
            vulkan::PathTracer::FrameInputs pin;
            pin.sunTanHalfAngle   = std::tan(sunAngularRadiusDeg_ * 0.017453292519943295f);
            pin.sunExtracted      = envSun_.found;
            pin.envSunLastDirLight = envSunInjected_;
            pin.starIntensity     = deferredStarIntensity_;
            pin.volDensity        = deferredVolDensity_;
            pin.volAniso          = deferredVolAniso_;
            // The camera as the frame forms its image: the lens the sensor
            // pass warps with (buildSensorParams' intrinsics, the output
            // camera's), and the thin lens of the DoF pass (its focal length
            // from the output camera's vertical field on its own sensor).
            const auto& po = prepOut();
            if (lens_.active()) {
                pin.lensModel         = static_cast<uint32_t>(lens_.model);
                pin.lensK[0]          = 0.5f * po.projP0;
                pin.lensK[1]          = 0.5f * po.projP5;
                pin.lensK[2]          = 0.5f * (1.f - po.projP8);
                pin.lensK[3]          = 0.5f * (1.f + po.projP9);
                pin.lensRadial[0]     = lens_.k1;
                pin.lensRadial[1]     = lens_.k2;
                pin.lensRadial[2]     = lens_.k3;
                pin.lensRadial[3]     = lens_.k4;
                pin.lensTangential[0] = lens_.p1;
                pin.lensTangential[1] = lens_.p2;
                pin.lensOverscan      = effectiveOverscan();
            }
            if (dofEnabled_ && !view().orthoFrame_ && std::abs(po.projP5) > 1e-6f) {
                const float fl = po.filmHeightM * 0.5f * std::abs(po.projP5);
                const float S  = std::max(focusDistance_, fl * 2.f);
                // f/(2N), widened by S/(S - f): the frame's circle of
                // confusion is the thin lens's on a sensor at the image
                // distance, this one's on the pinhole's at f.
                pin.lensRadius    = fl / (2.f * std::max(camAperture_, 0.1f)) * S / (S - fl);
                pin.focusDistance = S;
            }
            // The photon gather's scale: the view's vertical extent at the
            // emitters' power-weighted distance (every triangle up to 4096 of
            // them, a sample of more), a parallel projection's own extent.
            if (emissiveTriCountThisFrame_ > 0 && std::abs(po.projP5) > 1e-6f &&
                cachedEmissiveData_.size() >= size_t(cachedEmissiveTriCount_) * 16) {
                const float extent = 2.f / std::abs(po.projP5) * effectiveOverscan();
                if (view().orthoFrame_) {
                    pin.photonViewHeight = extent;
                } else {
                    const uint32_t n      = cachedEmissiveTriCount_;
                    const uint32_t stride = std::max(1u, n / 4096u);
                    double         wd = 0.0, ws = 0.0;
                    for (uint32_t t = 0; t < n; t += stride) {
                        const float* e = cachedEmissiveData_.data() + size_t(t) * 16;
                        const double cx = (e[0] + e[4] + e[8]) / 3.0 - probeCamPos_[0];
                        const double cy = (e[1] + e[5] + e[9]) / 3.0 - probeCamPos_[1];
                        const double cz = (e[2] + e[6] + e[10]) / 3.0 - probeCamPos_[2];
                        wd += e[11] * std::sqrt(cx * cx + cy * cy + cz * cz);
                        ws += e[11];
                    }
                    if (ws > 0.0) pin.photonViewHeight = float(extent * (wd / ws));
                }
            }
            auto pass = g.addPass("pathTrace", [this, f, pin](VkCommandBuffer c) {
                auto in               = pin;
                in.emissiveCount      = emissiveTriCountThisFrame_;
                in.emissiveTotalPower = emissiveTotalPowerThisFrame_;
                in.envMipCount        = envImage.mipLevels;
                in.oceanFineTileSize  = oceanFineTileSize;
                in.oceanWaveScale     = oceanWaveScale;
                pathTracer_->recordDispatch(c, f, in);
            });
            pathTracer_->declare(g, pass, f);
        }
        // The sample count THIS view's G-buffer was rastered at, not the
        // renderer-wide setting. A secondary view gets no MS framebuffer
        // (createRasterGbufImages gates it) and rasters through the 1x pass,
        // so under setGbufferMsaa(2|4) it has to shade as 1x. Handed the
        // renderer-wide count, the shade moved its reconstruction ray to an
        // MSAA sample position that the view's centre-sampled depth never
        // came from, which put the shadow-ray origin under every grazing
        // surface: a same-camera secondary's floor rendered half in shadow
        // (VulkanMultiView_test's msaa gate, 10.8 dB against the primary),
        // and the filters read coverage bits the 1x pass never packs.
        const uint32_t viewMsaaSamples =
                (view().rasterGbufs[f].framebufferMS != VK_NULL_HANDLE) ? gbufMsaaSamples_ : 1u;
        // Dispatch A always sees the TRUE sample count: even with
        // dispatch B off it must blend SKY-minority coverage itself
        // (every geometry/sky silhouette — the most visible edges).
        // shadeBActive (flags bit 7) tells it whether to additionally
        // reserve the geometry-minority weight for dispatch B or fold
        // it into the dominant surface.
        // Dispatch B runs whenever the G-buffer is multisampled: under the
        // unjittered MSAA raster (uploadRasterCameraUbo) it does not regress
        // temporal stability (static 23 vs 11 px/frame on the rock harness),
        // and with the coverage accounting (A blends the sky-minority
        // coverage, B fills the geometry-minority weight A reserves) it gives
        // the edge AA the dominant-sample resolve alone lacks.
        const bool shadeBActive = viewMsaaSamples > 1;
        // Clustered light culling: per-cell light lists for the shade's
        // analytic split (all point/spot lights, no 8-per-type cap).
        if (clusterLightCountThisFrame_ > 0) {
            auto pass = g.addPass("clusterBuild", [this, f](VkCommandBuffer c) {
                view().deferredShade_->recordClusterBuild(c, f, clusterLightCountThisFrame_,
                                                          region().renderExt.width, region().renderExt.height, lampGridThisFrame_);
            });
            shade.declare(g, pass, Stage::ClusterBuild, f);
        }
        // Cloud shadow map: top-down cloud transmittance regenerated each
        // frame, sampled by the surface/froxel/water sun terms below (moving
        // cloud shadows on the ground). Only when clouds are on (off = free /
        // image-identical).
        if (cloudsEnabled_) {
            auto pass = g.addPass("cloudShadow", [this, f](VkCommandBuffer c) {
                view().deferredShade_->recordCloudShadow(c, f, sampleIndex);
            });
            shade.declare(g, pass, Stage::CloudShadow, f);
        }
        // Froxel volumetrics: inject (the clustered point lights' glow, no
        // rays; temporal EMA) + integrate (front-to-back LUT), whenever
        // a medium exists this frame. Inject reads the cluster grid; the
        // shade samples the LUT.
        // Phase 2: the froxels run whenever the unified AIR medium exists
        // (scene.fog OR setHeightFog — resolved into mediumActiveThisFrame_ by
        // updateFogUbo) or the explicit clear-air beam density is set.
        // …AND there is at least one clustered light: froxel_inject only ever
        // accumulates inside `if (pc.clusterLightCount > 0u)` (the sun term was
        // deliberately removed — it is owned by deferred_shade's per-pixel
        // volumetricDirScatter), so with a medium but no point/spot lights the
        // two dispatches converge the EMA onto an all-zero LUT. The same bool
        // feeds recordDispatch / recordParticleLight and clears shade flag bit
        // 256, whose froxelInscatter helpers already early-out to vec3(0) —
        // so skipping the passes is image-identical, not just cheap.
        // …and phase 2 adds the third way a medium can exist: a ParticleField
        // with a live density volume. It breaks BOTH halves of the gate above,
        // deliberately:
        //   • it is a medium that neither scene.fog nor setHeightFog declared
        //     (mediumActiveThisFrame_ knows nothing about it), and
        //   • its frames run the passes with zero clustered lights too. (The
        //     surface path once read the dust's transmittance out of the LUT;
        //     applyParticleFog marches it per pixel now.)
        const bool densityActive = particleDensityActiveThisFrame_;
        // With probes the integrate pass alone also runs in a fogged frame without
        // lamps: the LUT's .a says how much of the sky lights the air (froxelAirOpen).
        const bool froxelInject  = ((mediumActiveThisFrame_ || deferredVolDensity_ > 0.f) &&
                                   clusterLightCountThisFrame_ > 0) ||
                                  densityActive;
        const bool froxelsActive = froxelInject || (mediumActiveThisFrame_ && probeGI_ && probeGIEnabled_);
        if (froxelsActive) {
            // Read now: the flag is consumed (cleared) further down this
            // function, before the graph runs the pass.
            const bool historyStale = view().shadeHistoryStale;
            auto pass = g.addPass("froxels", [this, f, historyStale, froxelInject](VkCommandBuffer c) {
                gpuTimings_->begin(c, TP_Froxel, f);
                view().deferredShade_->recordFroxels(c, f, region().renderExt.width, region().renderExt.height,
                                                     deferredVolDensity_, deferredVolAniso_,
                                                     sampleIndex,
                                                     view().deferredCamDeltaLen_, prepOut().deferredCamRotAngle,
                                                     clusterLightCountThisFrame_, historyStale, froxelInject);
                gpuTimings_->end(c, TP_Froxel, f);
            });
            shade.declare(g, pass, Stage::Froxels, f);
        }
        // Half-res volumetric cloud march (cloud_march.comp): raymarch the
        // cloud deck + temporally reproject at half res, off the per-pixel
        // shade critical path. Only when clouds are enabled (off = free /
        // image-identical). The shade's depth-aware upsample reads its
        // cloudColor + cloudAux writes.
        if (cloudsEnabled_) {
            const bool historyStale = view().shadeHistoryStale;// read now, as for the froxels
            auto pass = g.addPass("cloudMarch", [this, f, historyStale](VkCommandBuffer c) {
                view().deferredShade_->recordCloudMarch(c, f, region().renderExt.width, region().renderExt.height,
                                                        envImage.mipLevels, sampleIndex,
                                                        view().deferredCamDeltaLen_, prepOut().deferredCamRotAngle,
                                                        historyStale, envHistoryCap_);
            });
            shade.declare(g, pass, Stage::CloudMarch, f);
            // The layer as reflections and windows see it.
            if (view().cloudSkyEpoch != cloudEpoch_) {
                view().cloudSkyEpoch  = cloudEpoch_;
                view().cloudSkyFrames = 0;
            }
            const uint32_t history = view().cloudSkyFrames++;
            auto sky = g.addPass("cloudSky", [this, f, history](VkCommandBuffer c) {
                view().deferredShade_->recordCloudSky(c, f, envImage.mipLevels, sampleIndex, history);
            });
            shade.declare(g, sky, Stage::CloudSky, f);
        }
        // Half-res RT ambient occlusion + bent normals. After the probe-GI
        // update (shares the TLAS) and before the shade, which bilaterally
        // upsamples rtao for its ambient / specular-occlusion and (Phase B)
        // its bent-normal probe+env diffuse indirect. The shade samples rtao
        // (binding 74, sampler2D) and loads rtaoAux (binding 75, readonly
        // image2D) — both come out of the reflected bindings.
        // RTAO traces; without ray query it is off and the shade's AO is 1.
        // The fast mode's bounce rays say as much, and write its images (fast_light_even.comp).
        const bool rtaoOn = deferredAO_ && ctx->rayQuerySupported();
        if (rtaoOn && !fastMode_) {
            const bool historyStale = view().shadeHistoryStale;// read now, as for the froxels
            auto pass = g.addPass("rtao", [this, f, historyStale](VkCommandBuffer c) {
                gpuTimings_->begin(c, TP_Rtao, f);
                view().deferredShade_->recordRtao(c, f, region().renderExt.width, region().renderExt.height,
                                                  sampleIndex,
                                                  /*cutoutTest=*/!indirectOpaqueCutouts_,
                                                  historyStale, view().deferredCamDeltaLen_,
                                                  view().secondary ? 0.f : vgeoRayLiftPx_);
                gpuTimings_->end(c, TP_Rtao, f);
            });
            shade.declare(g, pass, Stage::Rtao, f);
        }
        vulkan::DeferredShade::DispatchParams shadeParams{};
        shadeParams.width              = region().renderExt.width;
        shadeParams.height             = region().renderExt.height;
        shadeParams.envMipCount        = envImage.mipLevels;
        shadeParams.shadows            = activeShadowMode() != VulkanRenderer::ShadowMode::Off;
        // The fast mode's kernels have the maps' code whether a lamp in view has a map or not: one that comes into view would
        // bring another set of kernels with it.
        shadeParams.shadowMaps         = view().shadowLive || (fastMode_ && shadowMapsActive());
        shadeParams.ao                 = rtaoOn;
        shadeParams.frameCounter       = sampleIndex;
        shadeParams.emissiveCount      = emissiveTriCountThisFrame_;
        shadeParams.emissiveTotalPower = emissiveTotalPowerThisFrame_;
        shadeParams.fireflyClamp       = fireflyClamp_;
        shadeParams.oceanFineTileSize  = oceanFineTileSize;
        shadeParams.oceanChopNormals   = oceanChopNormals;
        shadeParams.oceanFoamTileSize  = oceanFoamTileSize;
        shadeParams.oceanWindTheta     = oceanWindTheta;
        shadeParams.oceanPlume         = oceanPlume;
        shadeParams.oceanCrestFoam     = oceanCrestFoam;
        shadeParams.oceanWaveReflections = oceanWaveReflections;
        shadeParams.oceanClimate       = (oceanChopNormals ? (oceanClimate & 1u) : 0u) |
                                         (oceanCrestFoam && oceanChopNormals ? (oceanClimate & 2u) : 0u);
        shadeParams.sceneBare          = rectLightCountThisFrame_ == 0u && emissiveTriCountThisFrame_ == 0u;
        shadeParams.lightPoints        = emissiveTriCountThisFrame_ > 0u ? emissiveListPoints_ : 0u;
        shadeParams.classes            = shadeClasses_;
        shadeParams.denoise            = denoiseActive();
        shadeParams.restirDI           = restirDIActive();
        shadeParams.fast               = fastMode_;
        shadeParams.sunRays            = shadeParams.shadows && sunByRays() && shadowSun_.valid;
        shadeParams.unlitScatter       = unlitFogScatter_;
        shadeParams.fogShadowOpaqueCutouts = fogShadowOpaqueCutouts_;
        shadeParams.indirectOpaqueCutouts  = indirectOpaqueCutouts_;
        shadeParams.volDensity         = deferredVolDensity_;
        shadeParams.volAniso           = deferredVolAniso_;
        shadeParams.starIntensity      = deferredStarIntensity_;
        shadeParams.camDeltaLen        = view().deferredCamDeltaLen_;
        shadeParams.camRotAngle        = prepOut().deferredCamRotAngle;
        shadeParams.timeSec            = static_cast<float>(frameNowSec());
        shadeParams.sunTanHalfAngle    = std::tan(sunAngularRadiusDeg_ * 0.017453292519943295f);
        shadeParams.gbufMsaaSamples    = viewMsaaSamples;
        shadeParams.shadeMode          = 0u;// dispatch A
        shadeParams.shadeBActive       = shadeBActive;
        shadeParams.clusterLightCount  = clusterLightCountThisFrame_;
        shadeParams.froxelsActive      = froxelsActive;
        shadeParams.historyStale       = view().shadeHistoryStale;
        shadeParams.historyCap         = envHistoryCap_;
        shadeParams.cutoutRayCap       = cutoutRayCap_;
        shadeParams.cutoutRayCapFrom   = cutoutRayCapFrom_;
        shadeParams.lodTolerancePx     = view().secondary ? 0.f : vgeoRayLiftPx_;
        shadeParams.particleDensity    = densityActive;
        // ── Splats in the mirror: PRIMARY VIEW ONLY ──────────────────────────
        // The volume descriptors are world-anchored and shared by every view's
        // set (harmlessly — exactly like the particle density table). This FLAG
        // is what actually turns the svLeg marches on, and it is where the scope
        // wall is enforced: doc/vulkan_splats.md says splats "are invisible to
        // the RT sensors" and that secondary views "skip the pass entirely
        // rather than paint splats into a sensor AOV nobody asked for". A
        // secondary's water reflection is a sensor AOV, so a cloud appearing in
        // it would be a silent scope change and a golden risk. Clearing the flag
        // here leaves every secondary on the pre-change arithmetic textually.
        shadeParams.splatVolume        = splatVolumeActiveThisFrame_ && !view().secondary;
        shadeParams.preExpBits         = preExpBits_;
        shadeParams.bgIsSolidColor     = envIsBgColor;
        shadeParams.probeGi            = probeGI_ && probeGIEnabled_;// what updateGridUbo wrote
        // The net of light under a river that stands in murk (as the sea's: the murk
        // says where the water is), ahead of every pass that shades what lies in it.
        if (murkDensity_ > 0.f && fogWaterSurfaceY_ < 1e29f && oceanFineTileSize <= 0.f && view().deferredShade_->riverNetAvailable()) {
            for (size_t s = 1; s < matTable_.size() && s < matTableRefs_.size() && !shadeParams.riverNet; ++s)
                shadeParams.riverNet = matTableRefs_[s] > 0 && matTable_[s].flow > 0.f && matTable_[s].transmission > 0.f;
        }
        if (shadeParams.riverNet) {
            auto pass = g.addPass("riverNet", [this, f, shadeParams](VkCommandBuffer c) {
                gpuTimings_->begin(c, TP_RiverNet, f);
                view().deferredShade_->recordRiverNet(c, f, shadeParams);
                gpuTimings_->end(c, TP_RiverNet, f);
            });
            shade.declare(g, pass, Stage::RiverNet, f);
            pass.afterAll();
        }
        // setFogMarchHalfRes: the sun's fog march at half res, its own pass and
        // timer, ahead of the shade that upsamples it. Ray traced views only
        // (the shadow-map permutation's march reads the maps), and only while
        // the air medium the march integrates is present. Always in the fast mode,
        // whose shade traces no ray of a march.
        shadeParams.fogHalf = mediumActiveThisFrame_ && view().deferredShade_->fogMarchAvailable() &&
                              (shadeParams.fast ? shadeParams.sunRays : fogMarchHalfRes_ && !shadeParams.shadowMaps);
        if (shadeParams.fogHalf) {
            auto pass = g.addPass("fogMarch", [this, f, shadeParams](VkCommandBuffer c) {
                gpuTimings_->begin(c, TP_FogMarch, f);
                view().deferredShade_->recordFogMarch(c, f, shadeParams);
                gpuTimings_->end(c, TP_FogMarch, f);
            });
            shade.declare(g, pass, Stage::FogMarch, f);
        }
        // The ray-budget knobs that are on pick the shade permutation that
        // compiles their code; at their defaults the kernel has none of it.
        shadeParams.rayBudget = (countRays_ ? kRayBudgetCount : 0u) |
                                (fogMarchSteps_ != kFogMarchSteps || fogMarchRtRange_ > 0.f ? kRayBudgetFog : 0u) |
                                (shadeParams.fogHalf ? kRayBudgetFogHalf : 0u) |
                                (sunSoftDistance_ > 0.f ? kRayBudgetSoftSun : 0u);
        // DLSS Ray Reconstruction denoises this frame (the primary view only,
        // and only once its guide images are the render extent): the shade's
        // kRayRecon permutation stores raw channels and the guides, and the
        // filters below only recombine.
        shadeParams.rayRecon = rrShadeActive();
        shadeParams.lightingViewShown = !view().secondary && lightingView_ != 0u;
        // Without it, the diffuse GI gather at half res, its own pass and timer,
        // ahead of the shade that shares its rays out. With AO off, or the denoiser
        // (until the shade's other kernel is there), the shade asks for none.
        shadeParams.giHalf = giHalfActive();
        if (shadeParams.giHalf && rtaoOn && denoiseActive()) {
            auto pass = g.addPass("giGather", [this, f, shadeParams](VkCommandBuffer c) {
                gpuTimings_->begin(c, TP_GiGather, f);
                view().deferredShade_->recordGiGather(c, f, shadeParams);
                gpuTimings_->end(c, TP_GiGather, f);
            });
            shade.declare(g, pass, Stage::GiGather, f);
            pass.afterAll();// as the shade below: a ray dispatch not to start beside RTAO's
        }
        // The fast mode's light that no shadow map answers, for the shade that shares it out.
        if (shadeParams.fast) {
            auto pass = g.addPass("fastLight", [this, f, shadeParams](VkCommandBuffer c) {
                gpuTimings_->begin(c, TP_FastLight, f);
                view().deferredShade_->recordFastLight(c, f, shadeParams);
                gpuTimings_->end(c, TP_FastLight, f);
            });
            shade.declare(g, pass, Stage::FastLight, f);
            pass.afterAll();
        }

        {
            auto pass = g.addPass("shade", [this, f, shadeParams](VkCommandBuffer c) {
                gpuTimings_->begin(c, TP_DeferredShade, f);
                view().deferredShade_->recordDispatch(c, f, shadeParams);
                gpuTimings_->end(c, TP_DeferredShade, f);// pathTraceMs = deferred SHADE only
            });
            shade.declare(g, pass, Stage::Shade, f);
            // The shade starts on an idle GPU. With the planned barriers alone
            // (compute to compute, on the images RTAO wrote) NVIDIA's driver
            // stops, some seconds into a run and in about two runs of three,
            // letting the RTAO dispatch finish before the shade starts, and a
            // shade that starts beside it runs at little over half its speed
            // from then on: 1.15 -> 2.05 ms at 1072x603 on an RTX 5080 (driver
            // 621.47), the frame 3.26 -> 4.11 ms, board power 35 W down. The
            // RTAO dispatch itself is 0.04 ms, and the half-res fog march
            // between the two changes nothing. One full barrier here and both
            // states cost the same. python/scripts/shade_age.py shows it.
            pass.afterAll();
        }
        // Consumed: this frame's shade started every temporal path fresh
        // (dispatch B below reuses shadeParams, flag included). From the next
        // frame on, the previous G-buffer slot is one the histories have seen.
        view().shadeHistoryStale = false;

        // ── MSAA dispatch B: per-sample shading at complex (edge) pixels ──
        // Only when setGbufferMsaa(2|4) is active. Reads dispatch A's outImage write
        // (imageLoad accumulate) and the raw MS G-buffer.
        if (shadeBActive) {
            // Dispatch B reuses dispatch A's params verbatim — only the mode
            // differs (and shadeBActive is trivially true when B itself runs).
            auto paramsB = shadeParams;
            paramsB.shadeMode    = 1u;
            paramsB.shadeBActive = true;
            auto pass = g.addPass("shadeB", [this, f, paramsB](VkCommandBuffer c) {
                gpuTimings_->begin(c, TP_ShadeB, f);
                view().deferredShade_->recordDispatch(c, f, paramsB);
                gpuTimings_->end(c, TP_ShadeB, f);
            });
            shade.declare(g, pass, Stage::Shade, f);
            pass.afterAll();// as dispatch A: not beside the dispatch ahead of it
        }
        // Filter the demodulated lighting channels (GI SVGF + shadow ratio,
        // reflection gloss reconstruction) and composite them into sceneHdr:
        // the filter reads the indirect 5×5 neighbourhood and read-modify-
        // writes sceneHdr.
        if (denoiseActive()) {
            // Under Ray Reconstruction the lit frame (view 0) takes the chain's
            // unfiltered mode, lighting view 7: one recombine of the raw
            // channels, no a-trous and no history feedback in the GI filter,
            // and the reflections added as they are (the mirror band's
            // pass-through, for every roughness). RR is the denoiser.
            uint32_t lightingView = view().secondary ? 0u : lightingView_;
            if (shadeParams.rayRecon && lightingView == 0u) lightingView = 7u;
            auto pass = g.addPass("denoise", [this, f, viewMsaaSamples, shadeBActive, lightingView](VkCommandBuffer c) {
                gpuTimings_->begin(c, TP_Denoise, f);// denoiseMs = deferred SVGF (4 GI passes + reflection pass)
                view().deferredShade_->recordFilterAndComposite(c, f, region().renderExt.width, region().renderExt.height,
                                                                viewMsaaSamples, shadeBActive, preExpBits_,
                                                                lightingView);
                gpuTimings_->end(c, TP_Denoise, f);
            });
            shade.declare(g, pass, Stage::FilterComposite, f);
        }
        // Auto-exposure: histogram over the final sceneHdr. recordDispatch()
        // clears the bins and orders that clear before its dispatch itself.
        // PRIMARY ONLY: the meter's descriptors name the primary's sceneHdr
        // (onAfterBloomCreateImages) and its histogram drives the display's
        // exposure. Run for a secondary view it cleared the primary's bins and
        // re-metered the primary's image over the secondary's extent, so with
        // a view attached the exposure came from a top-left crop of the frame.
        if (autoExposureEnabled_ && autoExposure_ && !view().secondary) {
            auto pass = g.addPass("autoExposure", [this, f](VkCommandBuffer c) {
                autoExposure_->recordDispatch(c, f, region().renderExt.width, region().renderExt.height,
                                              preExpHist_[f]);// meter un-bakes this
            });
            autoExposure_->declare(g, pass, f);
        }
        // ── Particle billboard lighting (particle_light.comp) ─────────
        // One thread per live overlay particle: the deferred light field
        // at the particle center + the camera→particle fog leg, written
        // to the per-FIF results SSBO the billboard pass reads. The graph's
        // entry barrier orders this frame's write after the PREVIOUS frame's
        // vertex-stage reads of the same slot buffer (WAR), and its exit
        // barrier hands the results to the overlay pass's vertex fetches.
        if (particleLightCount_ > 0) {
            const bool smLive = view().shadowLive;
            auto pass = g.addPass("particleLight", [this, f, froxelsActive, smLive](VkCommandBuffer c) {
                view().deferredShade_->recordParticleLight(c, f, particleIoDescSets_[f],
                                                           particleLightCount_, /*centerBase=*/0u,
                                                           clusterLightCountThisFrame_, froxelsActive,
                                                           envImage.mipLevels, smLive);
            });
            shade.declare(g, pass, Stage::ParticleLight, f, particleIoDescSets_[f]);
        }
    }

    VulkanRenderer::VulkanRenderer(Canvas& canvas) {
        canvas.initWindow(GraphicsAPI::Vulkan);
        pimpl_ = std::make_unique<Impl>(canvas);
        // The user's animate lambda may call render()
        // multiple times in one iteration (e.g. main scene + HUD overlay
        // via threepp::HUD). Each render() opens or extends the in-flight
        // frame; the present is deferred to the canvas frame-end callback
        // so all draws land on the same swapchain image. See
        // Impl::endFrame() for the submit+present body.
        canvas.setFrameEndCallback([this, link = std::weak_ptr<void>(pimpl_->frameEndLink)] {
            // The canvas can go on animating after this renderer is gone, and
            // `this` with it: nothing of it is touched once the link is dead.
            // Not cleared from the canvas instead: a renderer made on the same
            // canvas since has replaced this callback with its own, and its
            // destructor would take that one out.
            if (link.expired() || !pimpl_) return;
            pimpl_->endFrame();
            pimpl_->frameClosed_ = Impl::FrameClosed::No;
            // An iteration of the canvas loop that rendered nothing: the
            // loop is running all the same, so the window is not kept back.
            pimpl_->revealWindow();
        });
        // THREEPP_SHOT: the canvas cannot read a Vulkan frame itself. Called after the
        // animate body and before the frame-end callback, so writeFramebuffer finishes the
        // open frame and reads what was just rendered, overlays included.
        canvas.setShotWriter([this, link = std::weak_ptr<void>(pimpl_->frameEndLink)](const std::filesystem::path& path) {
            if (link.expired() || !pimpl_) throw std::runtime_error("its Vulkan renderer is gone");
            writeFramebuffer(path);
        });

        // The window was created hidden (Canvas::initWindow, Vulkan branch) so
        // the device and pipeline setup does not stand in the taskbar as a
        // blank, unresponsive frame that the user clicks away from: the click
        // that used to leave the first real frame surfacing in the background.
        // It is revealed when the first frame has been presented (endFrame),
        // so its first appearance carries the application's own pixels, and
        // GLFW_FOCUS_ON_SHOW takes the foreground at that moment.
        //
        // The constructor used to push an empty-scene frame through here and
        // reveal the window itself. That frame goes through DLSS like any
        // other, so it waited out NGX's init (see DlssUpscaler::ngxInit_)
        // inside the constructor, with the application's scene still to
        // build after it; and an application that turns DLSS off right after
        // constructing the renderer had the DLSS and Ray Reconstruction
        // features created for that one frame.
    }

    VulkanRenderer::~VulkanRenderer() = default;

    void VulkanRenderer::render(Object3D& scene, Camera& camera) {
        const auto frameStart = std::chrono::high_resolution_clock::now();

        // The graph may have changed since the last render(), and may hold
        // none of the census's nodes any more.
        core()->sceneCensus_.root = nullptr;

        // A minimised window: no swapchain image to draw into until it is
        // restored. Drop the frame instead of waiting for the window, so the
        // caller's own loop (physics, ROS, Python) runs on and a close while
        // minimised reaches the canvas loop's should-close test. The dropped
        // frame still takes about a frame's time, once per canvas iteration
        // (events wake it at once): with no present to pace it, the loop would
        // otherwise spin a core for as long as the window stays minimised.
        if (core()->frameState_ == Impl::FrameState::Idle && core()->swapchainSuspended()) {
            const bool inLoop = core()->canvas.isInsideAnimateLoop();
            if (!inLoop || core()->frameClosed_ != Impl::FrameClosed::Dropped) glfwWaitEventsTimeout(1.0 / 60.0);
            if (inLoop) core()->frameClosed_ = Impl::FrameClosed::Dropped;
            return;
        }

        // This canvas iteration's frame is already over: a readback finished
        // it (see readRGBPixels), or it was dropped. An ortho HUD pass or a
        // split-screen pane only ever extends an open frame; from Idle it would
        // open one of its own, the HUD over a cleared image, presented right
        // after the scene. Drop the pass instead: the frame on screen stays
        // whole, and after a readback the caller is told which two lines to swap.
        // Only from Idle: a scene render() after the readback has opened a new
        // frame, and a pass after that one belongs to it.
        if (core()->frameClosed_ != Impl::FrameClosed::No &&
            core()->frameState_ == Impl::FrameState::Idle &&
            (camera.is<OrthographicCamera>() || core()->paneActive())) {
            if (core()->frameClosed_ == Impl::FrameClosed::ByReadback) {
                THREEPP_LOG_ONCE(vulkan::kLogOverlay, Warn)
                        << "render() of an overlay pass (HUD camera or scissored pane) after a readback "
                           "(pixels, a G-buffer attachment or the shared frame) in the same frame is skipped: "
                           "the readback finished the frame, so there is nothing left to draw onto. "
                           "Render it before the readback.";
            }
            return;
        }

        // A resize is made here, so everything below, the pane and the scene
        // build included, is worked out for the size this frame is drawn at. A
        // frame that is still open keeps its size and holds the resize back
        // until it has ended.
        //
        // The predicate: has the CANVAS changed since we last looked, not
        // does the canvas disagree with the swapchain. The two can disagree
        // permanently — the platform grants the extent, and e.g. Windows
        // enforces a minimum window width on the hidden-window headless
        // fallback, so a 128-wide canvas gets a 232-wide swapchain no matter
        // how often it is recreated. Comparing against core()->size (pinned to
        // the swapchain extent) re-triggered a full swapchain + render-extent
        // recreate every frame in that state.
        const auto cur = core()->canvas.size();
        if (cur != core()->lastCanvasSize) {
            core()->lastCanvasSize = cur;
            core()->needsResize = true;
        }
        core()->applyResize();

        // The upscaler this frame goes through exists before the scene build
        // reads which one it is (it is made at the first frame that wants it,
        // for the size above).
        core()->resolveUpscalers();

        // An empty pane draws nothing, as in GL: an empty scissor rect
        // (multiple_scenes with its slider at the window's edge) or a viewport
        // off the frame. The pane code reads them as "no pane", so they used
        // to draw this scene over the whole frame.
        Impl::PaneRect paneNow;
        const Impl::Pane paneKind = core()->framePane(paneNow);
        if (paneKind == Impl::Pane::Empty) return;

        // ── Viewport crop ───────────────────────────────────────────────────
        // A scissored render() draws into a pane the size of the scissor rect,
        // but the camera maps the VIEWPORT, as in GL: the scissor only cuts a
        // piece out of that picture. When the two differ (multiple_scenes: a
        // whole-window viewport, a half-window scissor at a slider), narrow the
        // projection to the pane's part of the viewport for this render, or the
        // pane shows the whole view squeezed into it. The usual split screen
        // (setViewport and setScissor to one rect, the camera's aspect the
        // pane's) leaves the projection as it is, and so does a viewport pane
        // (the scissor test off) unless it runs off the frame. Before the
        // overscan below, which widens the pane's own frustum, and restored
        // after it. Not for the HUD pass: it is drawn over the frame, not into
        // a pane.
        struct ProjectionRestore {
            Camera* cam = nullptr;
            Matrix4 proj, projInv;
            ~ProjectionRestore() {
                if (!cam) return;
                cam->projectionMatrix        = proj;
                cam->projectionMatrixInverse = projInv;
            }
        } cropRestore;
        if (paneKind == Impl::Pane::Rect && !(camera.is<OrthographicCamera>() && !core()->orthoSceneRender(camera))) {
            const VkExtent2D       ext  = core()->ctx->swapchainExtent();
            const Impl::PaneRect&  pane = paneNow;
            Vector4 vp = core()->viewport;
            if (!(vp.z >= 1.f && vp.w >= 1.f)) {
                vp.set(0.f, 0.f, static_cast<float>(ext.width), static_cast<float>(ext.height));
            }
            // The pane's centre in the viewport's NDC, and its size there.
            const float cx = (static_cast<float>(pane.x) + 0.5f * static_cast<float>(pane.w) - vp.x) / vp.z * 2.f - 1.f;
            const float cy = (static_cast<float>(pane.yBottom) + 0.5f * static_cast<float>(pane.h) - vp.y) / vp.w * 2.f - 1.f;
            const float sx = vp.z / static_cast<float>(pane.w);
            const float sy = vp.w / static_cast<float>(pane.h);
            constexpr float eps = 1e-5f;
            if (std::abs(sx - 1.f) > eps || std::abs(sy - 1.f) > eps || std::abs(cx) > eps || std::abs(cy) > eps) {
                Matrix4 crop;
                crop.set(sx, 0.f, 0.f, -cx * sx,
                         0.f, sy, 0.f, -cy * sy,
                         0.f, 0.f, 1.f, 0.f,
                         0.f, 0.f, 0.f, 1.f);
                cropRestore.cam     = &camera;
                cropRestore.proj    = camera.projectionMatrix;
                cropRestore.projInv = camera.projectionMatrixInverse;
                camera.projectionMatrix.premultiply(crop);
                camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
            }
        }

        // ── Lens overscan ───────────────────────────────────────────────────
        // Widen the frustum for the duration of this render so the lens warp
        // has real geometry to gather into the output corners. Barrel
        // distortion maps scene points inward, so without this the corners can
        // only come from outside the rendered field and clamp to a smeared
        // edge. Scaling proj[0]/proj[5] widens about the centre RAY (which sits
        // at -proj[8]/-proj[9] in NDC regardless of proj[0]), so the principal
        // point does not move and the skew terms stay valid.
        //
        // The camera is restored before returning, so this is invisible to the
        // caller — but it does mean every consumer of the projection this frame
        // (culling, motion vectors, the G-buffer AOVs) sees the SAME widened
        // camera, which is what keeps colour and labels describing one lens.
        // updateCameraUbo divides the factor back out when it stashes the
        // intrinsics, so cameraIntrinsics() still reports the camera the user
        // configured rather than the one we rendered.
        const float overscan = core()->effectiveOverscan();
        const bool  applyOverscan = overscan > 1.0001f && !camera.is<OrthographicCamera>();
        float savedP0 = 0.f, savedP5 = 0.f;
        if (applyOverscan) {
            savedP0 = camera.projectionMatrix.elements[0];
            savedP5 = camera.projectionMatrix.elements[5];
            camera.projectionMatrix.elements[0] = savedP0 / overscan;
            camera.projectionMatrix.elements[5] = savedP5 / overscan;
        }
        struct OverscanRestore {
            Camera* cam;
            bool    active;
            float   p0, p5;
            ~OverscanRestore() {
                if (!active) return;
                cam->projectionMatrix.elements[0] = p0;
                cam->projectionMatrix.elements[5] = p5;
            }
        } overscanRestore{&camera, applyOverscan, savedP0, savedP5};

        // Mirror Renderer-base tone-mapping state into the Impl so renderFrame
        // can push it as a single 16-byte block. Done every render() so users
        // can flip toneMapping / toneMappingExposure freely between frames.
        core()->toneMapping_         = toneMapping;
        core()->toneMappingExposure_ = toneMappingExposure;
        core()->useLegacyLights_     = useLegacyLights;
        core()->autoClear_           = autoClear;
        // A split-screen secondary pane — a second perspective render() into a
        // scissor sub-rect while a frame is already in flight — composes
        // overlay-only (Points / Lines / Sprites) into that region and must NOT
        // run the scene-build pass. renderFrame already routes it to the
        // overlay-only path (its matching condition below), but the open frame's
        // command buffer still has the PRIMARY pane's TLAS + scene-desc buffers
        // bound: ensureSceneBuilt's structural-rebuild branch (a different scene
        // ⇒ snapshot mismatch ⇒ fullRebuild) tears those down mid-frame, which
        // invalidates the recording command buffer and surfaces as a device-lost
        // at the next buildTlas one-shot. OverlayPass::record updates the
        // scene/camera matrices itself, so skipping the build here is matrix-safe.
        const bool secondaryOverlayPane =
                core()->frameState_ != Impl::FrameState::Idle && paneKind == Impl::Pane::Rect;
        // Only the deferred-render-bound (perspective-camera) primary
        // render() call needs the scene-build pass — it populates
        // lastVisibleEntries_, the BLAS cache, motion bits and the per-mesh
        // fingerprint state the deferred shade pipeline reads. The HUD
        // pattern's second call (ortho camera over a separate HUD scene)
        // must not touch any of that, or it clobbers meshMovedBits_ /
        // lastVisibleEntries_ and the next deferred frame
        // cold-starts (visibly drops to ~1-spp quality).
        // The ortho overlay record path walks the HUD scene directly instead.
        // An ortho camera the user has declared a 3D view (see
        // setOrthographicSceneRendering) is deferred-render-bound like any
        // perspective one and DOES need the build — without it the TLAS,
        // material descs and visible-entry list this frame's shade reads would
        // be whatever the last perspective frame left behind.
        const bool orthoSceneView = core()->orthoSceneRender(camera);
        if ((!camera.is<OrthographicCamera>() || orthoSceneView) && !secondaryOverlayPane) {
            // A full-frame render while the PREVIOUS frame is still open (the
            // caller drives render() directly rather than from the canvas
            // frame-end callback, as the renderer tests do). renderFrame() below
            // finalizes it itself — "second full-frame perspective render" —
            // but that is too late to be safe: ensureSceneBuilt's
            // structural-rebuild branch destroys the TLAS/BLAS and their buffers,
            // and the open command buffer still has them BOUND. Destroying a
            // bound object invalidates the buffer, so the next vkCmd* on it and
            // the vkEndCommandBuffer inside endFrame() both fail, and the frame
            // dies as an uncaught throw far from the cause. vkDeviceWaitIdle in
            // the rebuild does not cover this: the buffer is open on the HOST,
            // not in flight, so there is nothing to wait for. Close it first,
            // and the rebuild is then free to destroy anything.
            //
            // Scoped to exactly the case that runs the scene build — the HUD
            // ortho pass and the split-screen secondary pane both skip this
            // block and must keep extending the open frame, not end it.
            if (core()->frameState_ != Impl::FrameState::Idle) {
                core()->endFrame();
                core()->applyResize();// one that frame held back
            }
            // Once per frame: the scene-building render() is the frame's one.
            core()->advanceHeadlessClock();
            const auto sceneStart = std::chrono::high_resolution_clock::now();
            core()->ensureSceneBuilt(scene, camera);
            // The fisheye rig's side views (LensRig.hpp): created, re-aimed
            // at this camera's pose this frame, or removed. Here, after the
            // scene walk updated the world matrices, and only on the frame's
            // primary render: a HUD or pane pass must not tear the rig down.
            core()->updateLensRig(camera);
            // World-space Sprites (screenSpace == false) are drawn by the overlay
            // billboard pass, not the deferred/G-buffer path. Snapshot them each frame
            // with fresh world matrices (ensureSceneBuilt just ran
            // updateMatrixWorld) — independent of the snapshot/lean machinery,
            // since impact sprites move/spawn/expire every frame.
            core()->collectWorldSprites(scene);
            // Gaussian splat clouds, same sidecar treatment and the same
            // reason: a SplatCloud is not a kind the snapshot / BLAS machinery
            // has anything to say about. Also the last point in the frame that
            // still holds a Camera&, so the pass's camera parameters and the
            // per-cloud depth percentiles are stashed here.
            core()->collectSplatClouds(scene, camera);
            core()->pendingCpuEnsureSceneMs_ =
                    std::chrono::duration<float, std::milli>(
                            std::chrono::high_resolution_clock::now() - sceneStart)
                            .count();
        }
        core()->renderFrame(scene, camera);
        core()->gpuTimings_->setCpuFrameMs(
                std::chrono::duration<float, std::milli>(
                        std::chrono::high_resolution_clock::now() - frameStart)
                        .count());
        vulkan::cpuprof::Registry::get().endFrame();
        // Anything compiled this frame is in the cache object now and on disk
        // only at destruction, which a kill by PID never reaches. Cheap when
        // nothing changed; see the note on the method.
        core()->ctx->savePipelineCacheIfChanged();
    }

    WindowSize VulkanRenderer::size() const { return core()->size; }

    WindowSize VulkanRenderer::framebufferSize() const {
        auto* ctx = core()->ctx.get();
        if (!ctx || ctx->swapchainImages().empty()) return core()->size;
        const VkExtent2D ext = ctx->swapchainExtent();
        return {static_cast<int>(ext.width), static_cast<int>(ext.height)};
    }

    void VulkanRenderer::setSize(const std::pair<int, int>& s) {
        core()->size = WindowSize{s.first, s.second};
        core()->needsResize = true;
        core()->viewport.set(0.f, 0.f, 0.f, 0.f);// the whole frame, as GL's setSize resets it
    }

    // Pixel ratio is a GL/canvas concept (logical-pixel → device-pixel scale).
    // The Vulkan swapchain is already sized in native device pixels, so there
    // is no logical domain to scale — the ratio is always 1 and the setter is
    // a warned no-op rather than misleading mutable state. Resolution scaling
    // goes through setRenderScale, the one supported lever.
    float VulkanRenderer::getTargetPixelRatio() const { return 1.f; }
    void VulkanRenderer::setPixelRatio(float) {
        THREEPP_LOG_ONCE(vulkan::kLogRenderer, Warn)
                << "setPixelRatio is ignored: the swapchain is native-pixel; use setRenderScale for resolution scaling";
    }

    // The rect the camera maps. With the scissor test off the picture lands in
    // it, as in GL (the rest of the frame takes the background colour); with
    // the test on it lands in the scissor rect, and a viewport that differs
    // from that rect narrows the projection in render() to the rect's part of it.
    void VulkanRenderer::setViewport(const Vector4& v) { core()->viewport = vulkan::finiteOr(v, core()->viewport, "setViewport"); }
    void VulkanRenderer::setViewport(int x, int y, int w, int h) {
        core()->viewport.set(static_cast<float>(x), static_cast<float>(y),
                             static_cast<float>(w), static_cast<float>(h));
    }

    void VulkanRenderer::setScissor(const Vector4& v) {
        core()->scissor    = vulkan::finiteOr(v, core()->scissor, "setScissor");
        core()->scissorSet = true;
    }
    void VulkanRenderer::setScissor(int x, int y, int w, int h) {
        core()->scissor.set(static_cast<float>(x), static_cast<float>(y),
                            static_cast<float>(w), static_cast<float>(h));
        core()->scissorSet = true;
    }
    void VulkanRenderer::setScissorTest(bool b) { core()->scissorTest = b; }

    void VulkanRenderer::setClearColor(const Color& c, float a) {
        core()->clearColor = vulkan::finiteOr(c, core()->clearColor, "setClearColor");
        core()->clearAlpha = vulkan::finiteOr(a, core()->clearAlpha, "setClearColor");
    }
    void VulkanRenderer::getClearColor(Color& target) const { target = core()->clearColor; }
    float VulkanRenderer::getClearAlpha() const { return core()->clearAlpha; }
    void VulkanRenderer::setClearAlpha(float a) { core()->clearAlpha = vulkan::finiteOr(a, core()->clearAlpha, "setClearAlpha"); }

    void VulkanRenderer::clear(bool, bool, bool) {
        THREEPP_LOG_ONCE(vulkan::kLogRenderer, Warn)
                << "clear() is ignored: the deferred pipeline rewrites every attachment in each render()";
    }

    // nullptr = "rendering to the default framebuffer" in three.js semantics —
    // accurate here, the swapchain is the only target this renderer has.
    RenderTarget* VulkanRenderer::getRenderTarget() { return nullptr; }
    void VulkanRenderer::setRenderTarget(RenderTarget* renderTarget, int, int) {
        if (!renderTarget) return;// null = default framebuffer — already the only mode
        THREEPP_LOG_ONCE(vulkan::kLogRenderer, Warn)
                << "setRenderTarget() is ignored: this renderer has no offscreen render targets; "
                   "use readGBufferAOV or readRGBPixels to capture";
    }

    void VulkanRenderer::writeFramebuffer(const std::filesystem::path& filename) {
        auto ext = filename.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".bmp") {
            throw std::runtime_error("VulkanRenderer::writeFramebuffer: unsupported format " + ext);
        }
        const auto pixels = readRGBPixels();
        if (pixels.empty()) {
            throw std::runtime_error("VulkanRenderer::writeFramebuffer: no readable framebuffer");
        }
        // Size the write from the SWAPCHAIN extent, not size(). readRGBPixels
        // copies the presented swapchain image, so the buffer it returns is
        // framebufferSize()-shaped and nothing else. size() is the canvas's
        // idea of the window, which the platform is free to disagree with: a
        // 1920x1200 window on a 1920x1200 Windows desktop gets its client area
        // clamped to the work area (1920x1181 with a taskbar), and GLFW fires
        // no resize callback for a size it never changed. Sourcing w/h from
        // size() then handed stb a 1200-row stride over an 1181-row buffer —
        // a 19-row over-read straight off the end of the allocation.
        const auto sz = framebufferSize();
        const int  w  = sz.width();
        const int  h  = sz.height();
        // The invariant above is load-bearing (stb reads h*stride bytes with
        // no bound of its own), so check it rather than trust it.
        const auto expected = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3;
        if (w <= 0 || h <= 0 || pixels.size() != expected) {
            throw std::runtime_error(
                    "VulkanRenderer::writeFramebuffer: readback is " +
                    std::to_string(pixels.size()) + " bytes but " + std::to_string(w) + "x" +
                    std::to_string(h) + " RGB needs " + std::to_string(expected) +
                    "; refusing to write past the buffer");
        }
        if (filename.has_parent_path() && !std::filesystem::exists(filename.parent_path())) {
            std::error_code ec;
            std::filesystem::create_directories(filename.parent_path(), ec);
        }
        bool success = false;
        if (ext == ".png") {
            success = stbi_write_png(filename.string().c_str(), w, h, 3, pixels.data(), w * 3);
        } else if (ext == ".jpg" || ext == ".jpeg") {
            success = stbi_write_jpg(filename.string().c_str(), w, h, 3, pixels.data(), 100);
        } else {
            success = stbi_write_bmp(filename.string().c_str(), w, h, 3, pixels.data());
        }
        if (!success) {
            throw std::runtime_error("VulkanRenderer: failed to write framebuffer to " + filename.string());
        }
    }

    namespace {

        // render() only RECORDS a frame. Its submit and present run from the
        // Canvas frame-end callback, after the animate body returns (or from
        // the next render() where no canvas loop drives it), so a readback
        // right after render() finds the frame still open: the image acquired
        // for it still holds what its previous use left there (the picture
        // from three frames ago on a three-image swapchain, from two frames
        // ago with presents suppressed, or nothing at all on a first frame),
        // and a path-trace pass recorded in it has not run, so the
        // accumulator misses it (all of a one-pass session, which then read
        // back the session before it). A device wait does not help, there is
        // nothing in flight to wait for. Finish the frame first, so what is
        // read is what was just rendered.
        //
        // The frame is then over for this canvas iteration, which is what the
        // caller's order asked for (pixels as of this point). An overlay pass
        // that follows cannot join it any more; render() drops such a pass and
        // says so. An ImGui panel drawn after the readback is one frame late in
        // the capture and unaffected on screen.
        //
        // The same holds for the other reads of a rendered frame (a view's
        // pixels, the scene capture, the G-buffer, the shared frame), where the
        // newest submitted frame is the one before, and for a call that frees
        // buffers the open frame has recorded into.
        //
        // A resize that is due does not touch it: the next render() makes that
        // (needsResize), and until then the pixels, and framebufferSize(), which
        // the caller sizes them by, are this frame's.
        template<class Impl>
        void finishOpenFrameForReadback(Impl& impl) {
            if (impl.frameState_ == Impl::FrameState::Idle) return;
            impl.endFrame();
            impl.frameClosed_ = impl.canvas.isInsideAnimateLoop() ? Impl::FrameClosed::ByReadback
                                                                  : Impl::FrameClosed::No;
        }

    }// namespace

    std::vector<unsigned char> VulkanRenderer::readRGBPixels() {
        auto& impl = *core();
        auto* ctx  = impl.ctx.get();
        if (!ctx || ctx->swapchainImages().empty()) return {};

        finishOpenFrameForReadback(impl);

        // Wait so the previously presented swapchain image is fully written
        // and stable. Cheap unless the user is hammering render() — they
        // usually aren't between an interactive render() and a readback.
        vkDeviceWaitIdle(ctx->device());
        impl.queuePixelReadback(impl.readbackNow_);
        return impl.collectPixelReadback(impl.readbackNow_).rgb;
    }

    VulkanRenderer::Pixels VulkanRenderer::readRGBPixelsDeferred() {
        auto& impl = *core();
        auto* ctx  = impl.ctx.get();
        if (!ctx || ctx->swapchainImages().empty()) return {};

        finishOpenFrameForReadback(impl);
        auto& now    = impl.readbackDeferred_[impl.readbackDeferredNext_];
        auto& before = impl.readbackDeferred_[1u - impl.readbackDeferredNext_];
        // A headless canvas's images stay ours between frames, and so do those a
        // window has only a copy of (DXGI). Those of a Vulkan swapchain have gone
        // to the presentation engine, which may hand this one back at the next
        // acquire: there the copy is made while nothing is in flight, as
        // readRGBPixels makes it, and only its delivery is one frame behind.
        const bool ours = ctx->presentSuppressed() || ctx->ownImages();
        if (!ours) vkDeviceWaitIdle(ctx->device());
        if (impl.queuePixelReadback(now)) impl.readbackDeferredNext_ = 1u - impl.readbackDeferredNext_;
        if (!ours) vkDeviceWaitIdle(ctx->device());
        return impl.collectPixelReadback(before);
    }

    VulkanRenderer::Pixels VulkanRenderer::flushDeferredRGBPixels() {
        auto& impl = *core();
        if (!impl.ctx) return {};
        return impl.collectPixelReadback(impl.readbackDeferred_[1u - impl.readbackDeferredNext_]);
    }

    uint32_t VulkanRenderer::addView(Camera& camera, int width, int height) {
        if (width <= 0 || height <= 0) return 0u;
        return core()->addViewImpl(camera,
                                   static_cast<uint32_t>(width),
                                   static_cast<uint32_t>(height));
    }

    bool VulkanRenderer::removeView(uint32_t handle) {
        return core()->removeViewImpl(handle);
    }

    bool VulkanRenderer::setViewPaused(uint32_t handle, bool paused) {
        return core()->setViewPausedImpl(handle, paused);
    }

    bool VulkanRenderer::setViewCamera(uint32_t handle, Camera& camera) {
        return core()->setViewCameraImpl(handle, camera);
    }

    std::vector<unsigned char> VulkanRenderer::readViewRGBPixels(uint32_t handle) {
        if (core()->findView(handle)) finishOpenFrameForReadback(*core());
        return core()->readViewPixelsImpl(handle);
    }

    VulkanRenderer::ViewFrame VulkanRenderer::readViewDeferred(uint32_t handle, bool ids) {
        auto& impl = *core();
        auto* view = impl.findView(handle);
        if (!view || !view->secondary) return {};
        finishOpenFrameForReadback(impl);
        auto& now    = view->deferredReads[view->deferredReadNext];
        auto& before = view->deferredReads[1u - view->deferredReadNext];
        if (impl.queueViewReadback(*view, now, ids)) view->deferredReadNext = 1u - view->deferredReadNext;
        return impl.collectViewReadback(before);
    }

    bool VulkanRenderer::armPrimaryCapture(int width, int height, bool ids) {
        return core()->armPrimaryCaptureImpl(width, height, ids);
    }

    VulkanRenderer::ViewFrame VulkanRenderer::takePrimaryCapture() {
        return core()->takePrimaryCaptureImpl();
    }

    bool VulkanRenderer::setViewDisplayRect(uint32_t handle, int x, int y, int width, int height) {
        return core()->setViewDisplayRectImpl(handle, x, y, width, height);
    }

    bool VulkanRenderer::hideView(uint32_t handle) {
        return core()->setViewDisplayRectImpl(handle, 0, 0, 0, 0);
    }

    bool VulkanRenderer::viewSize(uint32_t handle, int& width, int& height) const {
        auto* v = const_cast<Impl*>(core())->findView(handle);
        if (!v) return false;
        width  = static_cast<int>(v->outExt.width);
        height = static_cast<int>(v->outExt.height);
        return true;
    }

    void VulkanRenderer::setSceneCaptureEnabled(bool enabled) {
        // Scene capture copies the mid-frame swapchain image into a staging
        // buffer (addSceneCapturePass) — same TRANSFER_SRC precondition as
        // readRGBPixels. ctx may not exist yet (pre-first-render enable);
        // addSceneCapturePass re-checks and skips with a warning in that case.
        if (enabled && core()->ctx && !core()->ctx->swapchainSupportsTransferSrc()) {
            throw std::runtime_error(
                    "VulkanRenderer::setSceneCaptureEnabled: the surface does not "
                    "support TRANSFER_SRC swapchain usage, so scene capture is "
                    "unavailable on this platform");
        }
        core()->sceneCaptureEnabled_ = enabled;
    }

    bool VulkanRenderer::sceneCaptureEnabled() const {
        return core()->sceneCaptureEnabled_;
    }

    std::vector<unsigned char> VulkanRenderer::readSceneRGBPixels() {
        auto& impl = *core();
        if (!impl.sceneCaptureEnabled_ || impl.sceneCaptureBuf_.handle == VK_NULL_HANDLE) {
            return {};
        }

        // Wait so the most recent frame's capture is flushed before we
        // memcpy. Same trade-off as readRGBPixels — cheap unless the
        // caller hammers it back-to-back.
        finishOpenFrameForReadback(impl);
        vkDeviceWaitIdle(impl.ctx->device());

        const uint32_t w = impl.sceneCaptureBufW_;
        const uint32_t h = impl.sceneCaptureBufH_;
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(w) * h * 4;
        if (bytes == 0) return {};

        void* mapped = nullptr;
        if (vmaMapMemory(impl.ctx->allocator(), impl.sceneCaptureBuf_.alloc, &mapped) != VK_SUCCESS) {
            return {};
        }
        // AFTER mapping — see readRGBPixels for the ordering rationale.
        vulkan::invalidateHostReads(impl.ctx->allocator(), impl.sceneCaptureBuf_.alloc, 0, bytes);
        auto rgb = vulkan::rgbFromBgra(mapped, w, h);
        vmaUnmapMemory(impl.ctx->allocator(), impl.sceneCaptureBuf_.alloc);
        return rgb;
    }

    namespace {

        // Resample one G-buffer AOV through the active lens, so its pixels
        // line up with the (already warped) colour image. CPU-side because
        // readback is a synchronous, out-of-band call, not a per-frame cost —
        // and because the alternative, a warp pass per AOV format, is a lot of
        // plumbing for a path that already round-trips through host memory.
        //
        // NEAREST, always. Interpolating an instance id produces ids that
        // belong to no object; interpolating reversed-Z depth across a
        // silhouette produces surfaces that exist nowhere in the scene. Both
        // are worse than the sub-pixel error nearest sampling leaves behind,
        // and the colour path (which CAN interpolate, and does) is where
        // smoothness matters.
        //
        // Runs on a copy of the source: the warp is a gather, so writing in
        // place would feed already-warped texels back into later reads.
        // `normK` is (fx/W, fy/H, cx/W, cy/H) — the same normalized intrinsics
        // the shader gets. Normalized rather than in pixels precisely because
        // the AOV is at the render extent while the display warp runs at the
        // display extent, and both must describe the same lens.
        // The fisheye's AOVs, composed from the rig's views exactly as
        // sensor_image.comp composes the colour (lensrig::owner decides which
        // view a pixel reads, nearest texel there). Normal, Ids and Albedo are
        // view-independent and are copied. The geometric ones are re-expressed
        // in the PRIMARY camera's terms, so a label means the same thing
        // wherever in the frame it came from:
        //   Depth   reverse-Z NDC depth of the point along the CAMERA's axis
        //           (the primary's planar depth). A point at or beyond 90
        //           degrees off-axis has no such depth and reads 0 (far).
        //   Motion  the point's move in the primary's NDC (GL convention, as
        //           the G-buffer writes it), prevDepth as Depth; 0 where the
        //           point is at or beyond 90 degrees in either frame.
        //   SplatDepth  the primary's (a range, the same from every view);
        //           0 in a side view's pixels, which draw no splats.
        // `faces[f]` is face f's readback of the same AOV, or null.
        void composeAovForRig(const LensDistortion& lens, const vulkan::lensrig::Frame& rig,
                              VulkanRenderer::GBufferAOV aov, float nearP, float farP,
                              VulkanRenderer::AOVReadback& prim,
                              const std::array<const VulkanRenderer::AOVReadback*, vulkan::lensrig::kFaceCount>& faces) {
            namespace lr = vulkan::lensrig;
            using AOV = VulkanRenderer::GBufferAOV;
            const uint32_t w = static_cast<uint32_t>(prim.width), h = static_cast<uint32_t>(prim.height);
            const uint32_t bpp = static_cast<uint32_t>(prim.bytesPerPixel);
            if (w == 0u || h == 0u || bpp == 0u) return;
            const std::vector<uint8_t> src = prim.data;
            const float* nk = rig.normK;
            if (std::abs(nk[0]) < 1e-8f || std::abs(nk[1]) < 1e-8f) return;

            // reverse-Z NDC depth <-> planar distance (decodeDepthAOV's map).
            const float n = nearP, f = farP;
            auto toDist = [&](float d) { return (n * f) / (n + d * (f - n)); };
            auto toNdc  = [&](float z) { return n * (f - z) / (z * (f - n)); };
            // A camera-image-coordinate direction -> the primary's GL NDC.
            auto primNdc = [&](const float d[3], float& x, float& y) {
                if (d[2] <= 1e-6f) return false;
                x = 2.f * (d[0] / d[2] * nk[0] + nk[2]) - 1.f;
                y = 1.f - 2.f * (d[1] / d[2] * nk[1] + nk[3]);
                return true;
            };
            // A face's tan coordinates -> camera image coordinates (unnormalized).
            auto faceToCam = [&](int face, float u, float v, float out[3]) {
                const lr::Basis& b = lr::kBasis[face];
                for (int i = 0; i < 3; ++i) out[i] = u * b.r[i] + v * b.dn[i] + b.f[i];
            };

            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    const float u  = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
                    const float v  = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
                    float       d[3];
                    lr::fisheyeDirection(lens, (u - nk[2]) / nk[0], (v - nk[3]) / nk[1], d);
                    float       su = 0.f, sv = 0.f;
                    const int   face = lr::owner(rig, d, su, sv);
                    uint8_t*    dst  = prim.data.data() + (static_cast<size_t>(y) * w + x) * bpp;
                    const VulkanRenderer::AOVReadback* fr = face >= 0 ? faces[face] : nullptr;
                    if (face < 0 || !fr || fr->bytesPerPixel != static_cast<int>(bpp)) {
                        if (face >= 0) {// a face this read could not get: nothing to say there
                            std::memset(dst, 0, bpp);
                            continue;
                        }
                        const int sx = std::clamp(static_cast<int>(std::floor(su * static_cast<float>(w))), 0,
                                                  static_cast<int>(w) - 1);
                        const int sy = std::clamp(static_cast<int>(std::floor(sv * static_cast<float>(h))), 0,
                                                  static_cast<int>(h) - 1);
                        std::memcpy(dst, src.data() + (static_cast<size_t>(sy) * w + sx) * bpp, bpp);
                        continue;
                    }
                    const int fw = fr->width, fh = fr->height;
                    const int sx = std::clamp(static_cast<int>(std::floor(su * static_cast<float>(fw))), 0, fw - 1);
                    const int sy = std::clamp(static_cast<int>(std::floor(sv * static_cast<float>(fh))), 0, fh - 1);
                    const uint8_t* fs = fr->data.data() + (static_cast<size_t>(sy) * fw + sx) * bpp;
                    if (aov != AOV::Depth && aov != AOV::Motion) {
                        std::memcpy(dst, fs, bpp);
                        continue;
                    }
                    // The face texel's own ray, at its centre, in the face's tan units.
                    const lr::FaceRect& r = rig.faces[face];
                    const float ftu = r.u0 + (static_cast<float>(sx) + 0.5f) / static_cast<float>(fw) * (r.u1 - r.u0);
                    const float ftv = r.v0 + (static_cast<float>(sy) + 0.5f) / static_cast<float>(fh) * (r.v1 - r.v0);
                    float pc[3];
                    faceToCam(face, ftu, ftv, pc);// the point at face depth 1, in camera coordinates
                    if (aov == AOV::Depth) {
                        float df;
                        std::memcpy(&df, fs, 4);
                        float out = 0.f;
                        if (df > 0.f) {
                            const float z = toDist(df) * pc[2];// planar along the camera's axis
                            if (z > 1e-6f) out = toNdc(z);
                        }
                        std::memcpy(dst, &out, 4);
                        continue;
                    }
                    // Motion: RGBA16F (prevNDC - currNDC in the face's GL NDC, prevDepth, 0).
                    const auto* h16 = reinterpret_cast<const uint16_t*>(fs);
                    const float mx = DataUtils::fromHalfFloat(h16[0]), my = DataUtils::fromHalfFloat(h16[1]), pd = DataUtils::fromHalfFloat(h16[2]);
                    // The face texel in its GL NDC, and where the point was.
                    const float cnx = 2.f * (static_cast<float>(sx) + 0.5f) / static_cast<float>(fw) - 1.f;
                    const float cny = 1.f - 2.f * (static_cast<float>(sy) + 0.5f) / static_cast<float>(fh);
                    const float pnx = cnx + mx, pny = cny + my;
                    const float ptu = r.u0 + 0.5f * (pnx + 1.f) * (r.u1 - r.u0);
                    const float ptv = r.v0 + 0.5f * (1.f - pny) * (r.v1 - r.v0);
                    float pp[3];
                    faceToCam(face, ptu, ptv, pp);// the camera turns with the rig: same rotation
                    float cx0, cy0, px0, py0;
                    uint16_t outH[4] = {0, 0, 0, 0};
                    if (primNdc(pc, cx0, cy0) && primNdc(pp, px0, py0)) {
                        outH[0] = DataUtils::toHalfFloat(px0 - cx0);
                        outH[1] = DataUtils::toHalfFloat(py0 - cy0);
                        if (pd > 0.f) {
                            const float z = toDist(pd) * pp[2];
                            if (z > 1e-6f) outH[2] = DataUtils::toHalfFloat(toNdc(z));
                        }
                    }
                    std::memcpy(dst, outH, 8);
                }
            }
        }

        float finiteOrZero(float v) {
            return std::isfinite(v) ? v : 0.f;
        }

        // The rolling shutter's input: the UNWARPED Motion AOV of the same
        // readback (4x float16 per pixel) and the row scan time.
        struct RollingShutterField {
            const std::vector<uint8_t>* motion = nullptr;
            uint32_t                    w = 0, h = 0;
            float                       readout = 0.f;

            // One tap, as sensor_image.comp's motionTap: nearest, clamped;
            // motion in this grid's pixels (rows down), and the reverse-Z
            // previous depth (larger = nearer).
            void tap(float x, float y, float& mx, float& my, float& depth) const {
                // A non-finite coordinate (a huge or non-finite motion vector,
                // a camera teleport) reads texel 0, and the clamp happens in
                // float, before the cast: casting an out-of-range float to int
                // is undefined. sensor_image.comp's motionTap does the same.
                const float fx = std::clamp(std::floor(finiteOrZero(x)), 0.f, static_cast<float>(w - 1u));
                const float fy = std::clamp(std::floor(finiteOrZero(y)), 0.f, static_cast<float>(h - 1u));
                const int   ix = static_cast<int>(fx);
                const int   iy = static_cast<int>(fy);
                uint16_t hv[4];
                std::memcpy(hv, motion->data() + (static_cast<size_t>(iy) * w + ix) * 8u, 8);
                mx    = DataUtils::fromHalfFloat(hv[0]) * 0.5f * static_cast<float>(w);
                my    = -DataUtils::fromHalfFloat(hv[1]) * 0.5f * static_cast<float>(h);
                depth = DataUtils::fromHalfFloat(hv[2]) + DataUtils::fromHalfFloat(hv[3]);
            }
        };

        // Twin of sensor_image.comp's rollingShutterUv (same taps, same
        // rules): the ideal position (su, sv) in uv, read `tau` frame
        // intervals from the rendered instant, displaced to where its surface
        // was rendered.
        void rollingShutterSource(const RollingShutterField& rs, float tau, float& su, float& sv) {
            if (tau == 0.f) return;
            const float px = su * static_cast<float>(rs.w);
            const float py = sv * static_cast<float>(rs.h);
            float dmx = 0.f, dmy = 0.f, best = 0.f;
            constexpr float kRadii[4] = {2.f, 6.f, 14.f, 32.f};
            constexpr float kDir[8][2] = {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}};
            for (int r = -1; r < 4; ++r) {
                for (int k = 0; k < 8; ++k) {
                    if (r < 0 && k > 0) break;
                    const float rad = r < 0 ? 0.f : kRadii[r];
                    float mx, my, d;
                    rs.tap(px + kDir[k][0] * rad, py + kDir[k][1] * rad, mx, my, d);
                    const float len = mx * mx + my * my;
                    if (len > best) {
                        best = len;
                        dmx  = mx;
                        dmy  = my;
                    }
                }
            }
            float mx, my, d;
            rs.tap(px + dmx * tau, py + dmy * tau, mx, my, d);
            const float xAx = px + mx * tau, xAy = py + my * tau;
            float nAx, nAy, nAz;
            rs.tap(xAx, xAy, nAx, nAy, nAz);
            rs.tap(px, py, mx, my, d);
            const float xBx = px + mx * tau, xBy = py + my * tau;
            float nBx, nBy, nBz;
            rs.tap(xBx, xBy, nBx, nBy, nBz);
            const bool okA = std::hypot(xAx - nAx * tau - px, xAy - nAy * tau - py) < 1.f;
            const bool okB = std::hypot(xBx - nBx * tau - px, xBy - nBy * tau - py) < 1.f;
            bool pickA;
            if (okA && okB) {
                pickA = nAz >= nBz;// both land here: the nearer occludes
            } else if (okA || okB) {
                pickA = okA;
            } else {
                pickA = nAz <= nBz;// a disocclusion: the farther, background
            }
            // The solved position, finite (as the shader's): garbage motion
            // lands on 0 rather than on an undefined conversion below.
            su += (finiteOrZero(pickA ? xAx : xBx) - px) / static_cast<float>(rs.w);
            sv += (finiteOrZero(pickA ? xAy : xBy) - py) / static_cast<float>(rs.h);
        }

        // The sensor pass's geometry on an AOV: the lens mapping (when `lens`
        // is set), then the rolling shutter (when `rs` is), in the shader's
        // order, NEAREST.
        void warpAovForSensor(const LensDistortion* lens, const float normK[4], float overscan,
                              const RollingShutterField* rs,
                              std::vector<uint8_t>& buf,
                              uint32_t w, uint32_t h, uint32_t bpp) {
            if (w == 0u || h == 0u || bpp == 0u) return;
            const std::vector<uint8_t> src = buf;

            const float nkx = normK[0];
            const float nky = normK[1];
            const float nkz = normK[2];
            const float nkw = normK[3];
            if (std::abs(nkx) < 1e-8f || std::abs(nky) < 1e-8f) return;
            // The rolling shutter's field must be this AOV's grid (every AOV
            // of a readback shares the render extent).
            if (rs && (rs->w != w || rs->h != h || !rs->motion)) rs = nullptr;

            const auto fw = static_cast<float>(w);
            const auto fh = static_cast<float>(h);

            for (uint32_t y = 0; y < h; ++y) {
                // The row's read time, as the shader's (its row index over the
                // display height; the same at render scale 1).
                const float tau = rs ? (static_cast<float>(y) / static_cast<float>(std::max(h - 1u, 1u)) - 0.5f) * rs->readout
                                     : 0.f;
                for (uint32_t x = 0; x < w; ++x) {
                    const float u = (static_cast<float>(x) + 0.5f) / fw;
                    const float v = (static_cast<float>(y) + 0.5f) / fh;
                    float su = u, sv = v;
                    if (lens) {
                        // pixel -> normalized distorted -> normalized ideal -> pixel
                        const float xd = (u - nkz) / nkx;
                        const float yd = (v - nkw) / nky;
                        float xi = 0.f, yi = 0.f;
                        lensUndistort(*lens, xd, yd, xi, yi);
                        su = xi * nkx + nkz;
                        sv = yi * nky + nkw;
                        // The AOV was rendered through the same overscanned
                        // frustum as the colour image, so shrink the ideal
                        // offset about the principal point exactly as
                        // sensor_image.comp does — otherwise labels and pixels
                        // describe fields of different widths.
                        if (overscan != 1.f) {
                            su = nkz + (su - nkz) / overscan;
                            sv = nkw + (sv - nkw) / overscan;
                        }
                    }
                    if (rs) rollingShutterSource(*rs, tau, su, sv);

                    // Clamp to edge, matching the sampler the GPU warp uses.
                    // Clamped in float before the cast (a float outside
                    // int's range does not convert); identical for every
                    // finite position.
                    const auto sx = static_cast<int>(std::clamp(std::floor(finiteOrZero(su) * fw), 0.f, fw - 1.f));
                    const auto sy = static_cast<int>(std::clamp(std::floor(finiteOrZero(sv) * fh), 0.f, fh - 1.f));

                    const size_t dstOff = (static_cast<size_t>(y) * w + x) * bpp;
                    const size_t srcOff = (static_cast<size_t>(sy) * w + sx) * bpp;
                    std::memcpy(buf.data() + dstOff, src.data() + srcOff, bpp);
                }
            }
        }

    }// namespace

    void VulkanRenderer::decodeDepthAOV(const float* depth, std::size_t count, const Camera& camera, float* out) {
        const float n = camera.nearPlane, f = camera.farPlane;
        // An orthographic projection is affine (no w from z): reverseZVk makes
        // its depth linear, z = (f - d) / (f - n). A perspective one is
        // hyperbolic, z = n (f - d) / (d (f - n)). The background (z = 0) is f
        // under both.
        if (camera.projectionMatrix.elements[11] == 0.f) {
            for (std::size_t i = 0; i < count; ++i) out[i] = f - depth[i] * (f - n);
            return;
        }
        for (std::size_t i = 0; i < count; ++i) {
            const float z = depth[i];// reverse-Z NDC depth [0,1] (1=near, 0=far)
            out[i] = (z <= 0.f) ? f : (n * f) / (n + z * (f - n));
        }
    }

    bool VulkanRenderer::readGBufferAOV(GBufferAOV aov, std::vector<uint8_t>& out,
                                        int& width, int& height, int& bytesPerPixel) {
        // Handle 0 is the primary — the whole body below is view-agnostic
        // apart from which G-buffer it reads.
        return readViewGBufferAOV(0u, aov, out, width, height, bytesPerPixel);
    }

    bool VulkanRenderer::readViewGBufferAOV(uint32_t viewHandle, GBufferAOV aov,
                                            std::vector<uint8_t>& out,
                                            int& width, int& height, int& bytesPerPixel) {
        // A batch of one — the batched form owns the machinery, so the two
        // entry points cannot drift apart.
        std::vector<AOVReadback> res;
        if (!readViewGBufferAOVs(viewHandle, {aov}, res) || res.empty()) return false;
        out           = std::move(res.front().data);
        width         = res.front().width;
        height        = res.front().height;
        bytesPerPixel = res.front().bytesPerPixel;
        return true;
    }

    bool VulkanRenderer::readGBufferAOVs(const std::vector<GBufferAOV>& aovs,
                                         std::vector<AOVReadback>& out) {
        return readViewGBufferAOVs(0u, aovs, out);
    }

    bool VulkanRenderer::readViewGBufferAOVs(uint32_t viewHandle,
                                             const std::vector<GBufferAOV>& aovs,
                                             std::vector<AOVReadback>& out) {
        out.clear();
        if (aovs.empty()) return false;
        auto& impl = *core();
        auto* ctx  = impl.ctx.get();
        if (!ctx) return false;

        // The frame render() left open is the one asked for: submit it, or the
        // slot read below holds the one before. A handle that names no view
        // reads nothing and ends nothing.
        if (viewHandle == 0u || impl.findView(viewHandle)) finishOpenFrameForReadback(impl);

        // Nothing has ever been rendered into the G-buffer until a frame has been
        // SUBMITTED: the attachments are allocated with the swapchain, so their
        // handles/extents look valid immediately and the checks below would happily
        // copy out uninitialised VRAM — plausible-looking noise labelled as depth /
        // normals / instance ids, the worst failure mode for the sensor pipelines
        // this API feeds. frameSerial_ advances once per submitted frame
        // (VulkanCoreFrame.cpp endFrame), and sceneBuilt_ says the scene walk has
        // produced entries at least once, so both together are the "a real frame's
        // contents are in there" predicate the header promises.
        if (impl.frameSerial_ == 0 || !impl.sceneBuilt_) return false;

        // The primary's just-rendered G-buffer sits in the slot BEFORE the
        // current one: endFrame advances currentFrame after recording
        // (VulkanCoreFrame.cpp). A secondary's is in the slot it was last drawn
        // in, which a pause leaves behind (newestGbufSlot).
        // Which view's G-buffer. 0 = the primary; anything else must name a
        // live secondary, and a stale handle answers false rather than
        // silently falling back to the primary — a segmentation dataset
        // labelled with the wrong camera is worse than a missing frame.
        auto* src = viewHandle == 0u ? &impl.primaryView() : impl.findView(viewHandle);
        if (!src || src->rasterGbufs[0].width == 0) return false;

        const auto& g = src->rasterGbufs[impl.newestGbufSlot(*src)];

        // Select each attachment, its aspect, and the layout it rests in after
        // a frame (the raster render pass' finalLayout; the MSAA resolve leaves
        // the resolved single-sample images in the same layouts). Depth carries
        // the depth aspect + DEPTH_STENCIL_READ_ONLY; every colour AOV is
        // SHADER_READ_ONLY. Unreadable requests are SKIPPED, not failed — the
        // batch delivers what it can and the caller matches entries by `aov`
        // (through the batch-of-one forwarder above, a skip surfaces as the
        // same `false` the single form always returned).
        struct Slot {
            GBufferAOV aov;
            const vulkan::Image2D* img;
            VkImageAspectFlags aspect;
            VkImageLayout restLayout;
            uint32_t bpp;
            VkDeviceSize offset;
        };
        std::vector<Slot> slots;
        slots.reserve(aovs.size());
        VkDeviceSize total = 0;
        for (const GBufferAOV aov : aovs) {
            bool dup = false;
            for (const auto& s : slots) dup = dup || s.aov == aov;
            if (dup) continue;// duplicates collapse to one read

            const vulkan::Image2D* img = nullptr;
            VkImageAspectFlags aspect  = VK_IMAGE_ASPECT_COLOR_BIT;
            VkImageLayout restLayout   = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            switch (aov) {
                case GBufferAOV::Depth:
                    img = &g.depth; aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
                    restLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL; break;
                case GBufferAOV::Normal: img = &g.normal; break;
                case GBufferAOV::Motion: img = &g.motion; break;
                case GBufferAOV::Ids:    img = &g.ids;    break;
                case GBufferAOV::Albedo: img = &g.albedo; break;
                case GBufferAOV::SplatDepth:
                    // Skip rather than hand back the 1x1 placeholder: a caller
                    // who forgot setSplatDepthAov would otherwise get a
                    // successful read of a one-pixel image, which reads as
                    // "the frame had no splats in it" instead of "you never
                    // asked for this AOV".
                    //
                    // ALLOCATED, not "the app asked for it": the renderer turns
                    // the AOV on by itself for overlay occlusion (see the latch
                    // in collectSplatClouds), and that image is full-resolution
                    // and holds the real Median statistic. Gating on
                    // splatDepthAov() skipped exactly those frames, so a caller
                    // watching this read for evidence that the stamp was
                    // running got None from a scene where it WAS running — the
                    // 1x1 case is precisely what splatDepthAovAllocated()==false
                    // means, and it is still skipped.
                    if (!impl.splatDepthAovAllocated()) continue;
                    img = &g.splatDepth; restLayout = VK_IMAGE_LAYOUT_GENERAL; break;
            }
            if (!img || img->image == VK_NULL_HANDLE || img->width == 0 || img->height == 0) {
                continue;// no frame rendered yet
            }
            // Element size of the attachment format: RGBA32UI (ids) = 16,
            // RGBA16F (normal/motion) = 8, D32_SFLOAT (depth) and RGBA8_UNORM
            // (albedo) = 4.
            uint32_t bpp = 4;
            if (img->format == VK_FORMAT_R32G32B32A32_UINT) {
                bpp = 16;
            } else if (img->format == VK_FORMAT_R16G16B16A16_SFLOAT) {
                bpp = 8;
            }
            // Regions pack back to back; offsets align to 16, a multiple of
            // every texel size, which vkCmdCopyImageToBuffer's bufferOffset requires.
            total = (total + 15) & ~VkDeviceSize(15);
            slots.push_back({aov, img, aspect, restLayout, bpp, total});
            total += VkDeviceSize(img->width) * img->height * bpp;
        }
        if (slots.empty()) return false;

        // The rolling shutter displaces every AOV along the UNWARPED Motion
        // AOV of this same readback: read it even when the caller did not ask
        // for it (and hand back only what was asked). Only the primary has a
        // rolling shutter, and not under a fisheye (see setRollingShutter).
        const bool rollingTwin = viewHandle == 0u && impl.rollingShutter_.enabled && !impl.lensRigLastActive_;
        bool motionAdded = false;
        if (rollingTwin) {
            bool have = false;
            for (const auto& s : slots) have = have || s.aov == GBufferAOV::Motion;
            const vulkan::Image2D* img = &g.motion;
            if (!have && img->image != VK_NULL_HANDLE && img->width != 0 && img->height != 0) {
                total = (total + 15) & ~VkDeviceSize(15);
                slots.push_back({GBufferAOV::Motion, img, VK_IMAGE_ASPECT_COLOR_BIT,
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 8u, total});
                total += VkDeviceSize(img->width) * img->height * 8u;
                motionAdded = true;
            }
        }

        // Wait so the last frame's writes to these attachments are complete and
        // no in-flight frame is still sampling them — same trade-off as
        // readRGBPixels, paid ONCE for the whole batch (this wait, not the
        // copies, is what made per-AOV reads expensive).
        vkDeviceWaitIdle(ctx->device());

        vulkan::Buffer staging = vulkan::createBuffer(
                ctx->allocator(), ctx->device(), total,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                        VMA_ALLOCATION_CREATE_MAPPED_BIT);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        cpci.queueFamilyIndex = ctx->queueFamilies().graphics;
        VkCommandPool cpool = VK_NULL_HANDLE;
        vulkan::check(vkCreateCommandPool(ctx->device(), &cpci, nullptr, &cpool),
                      "vkCreateCommandPool(readGBufferAOV)");

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool        = cpool;
        cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        vulkan::check(vkAllocateCommandBuffers(ctx->device(), &cbai, &cb),
                      "vkAllocateCommandBuffers(readGBufferAOV)");

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vulkan::check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer(readGBufferAOV)");

        // restLayout → TRANSFER_SRC for every image in ONE barrier call.
        // srcAccess 0 is safe: the prior vkDeviceWaitIdle already retired every
        // access, so these barriers only perform the layout transitions.
        std::vector<VkImageMemoryBarrier> toSrc(slots.size());
        for (size_t i = 0; i < slots.size(); ++i) {
            auto& b                     = toSrc[i];
            b                           = VkImageMemoryBarrier{};
            b.sType                     = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.oldLayout                 = slots[i].restLayout;
            b.newLayout                 = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            b.srcAccessMask             = 0;
            b.dstAccessMask             = VK_ACCESS_TRANSFER_READ_BIT;
            b.srcQueueFamilyIndex       = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex       = VK_QUEUE_FAMILY_IGNORED;
            b.image                     = slots[i].img->image;
            b.subresourceRange.aspectMask = slots[i].aspect;
            b.subresourceRange.levelCount = 1;
            b.subresourceRange.layerCount = 1;
        }
        vkCmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr,
                             static_cast<uint32_t>(toSrc.size()), toSrc.data());

        for (const auto& s : slots) {
            VkBufferImageCopy region{};
            region.bufferOffset                = s.offset;
            region.imageSubresource.aspectMask = s.aspect;
            region.imageSubresource.layerCount = 1;
            region.imageExtent                 = {s.img->width, s.img->height, 1};
            vkCmdCopyImageToBuffer(cb, s.img->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   staging.handle, 1, &region);
        }

        // Restore the resting layouts so the next frame's consumers (deferred
        // shade / TAA) find the attachments where they expect them.
        std::vector<VkImageMemoryBarrier> toRest = toSrc;
        for (size_t i = 0; i < toRest.size(); ++i) {
            toRest[i].oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            toRest[i].newLayout     = slots[i].restLayout;
            toRest[i].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            toRest[i].dstAccessMask = 0;
        }
        vkCmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 0, nullptr,
                             static_cast<uint32_t>(toRest.size()), toRest.data());

        vulkan::check(vkEndCommandBuffer(cb), "vkEndCommandBuffer(readGBufferAOV)");

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence fence = VK_NULL_HANDLE;
        vulkan::check(vkCreateFence(ctx->device(), &fci, nullptr, &fence),
                      "vkCreateFence(readGBufferAOV)");

        VkSubmitInfo si{};
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers    = &cb;
        vulkan::check(vkQueueSubmit(ctx->graphicsQueue(), 1, &si, fence),
                      "vkQueueSubmit(readGBufferAOV)");
        vulkan::check(vkWaitForFences(ctx->device(), 1, &fence, VK_TRUE, UINT64_MAX),
                      "vkWaitForFences(readGBufferAOV)");

        void* mapped = nullptr;
        vulkan::check(vmaMapMemory(ctx->allocator(), staging.alloc, &mapped),
                      "vmaMapMemory(readGBufferAOV)");
        // AFTER mapping — see readRGBPixels for the ordering rationale.
        vulkan::invalidateHostReads(ctx->allocator(), staging.alloc, 0, total);
        out.reserve(slots.size());
        for (const auto& s : slots) {
            AOVReadback r;
            r.aov              = s.aov;
            r.width            = static_cast<int>(s.img->width);
            r.height           = static_cast<int>(s.img->height);
            r.bytesPerPixel    = static_cast<int>(s.bpp);
            const size_t bytes = static_cast<size_t>(s.img->width) * s.img->height * s.bpp;
            r.data.resize(bytes);
            std::memcpy(r.data.data(), static_cast<const uint8_t*>(mapped) + s.offset, bytes);
            out.push_back(std::move(r));
        }
        vmaUnmapMemory(ctx->allocator(), staging.alloc);

        vkDestroyFence(ctx->device(), fence, nullptr);
        vkDestroyCommandPool(ctx->device(), cpool, nullptr);
        vulkan::destroyBuffer(ctx->allocator(), staging);

        // The G-buffer is rendered through a pinhole; the displayed image is
        // not, once a lens is set (the RCAS stage warps it). Warp every AOV to
        // match, or the dataset ships distorted pixels with undistorted labels
        // — worse than shipping neither.
        // Only the primary has a lens: a secondary view's AOVs are its own
        // pinhole's, like its colour.
        if (viewHandle == 0u && impl.lens_.active() && impl.lensRigLastActive_) {
            // A fisheye frame: the rig's side views hold the labels for the
            // directions the primary's frame does not. Read the same AOVs from
            // each (a side view draws no splats, so not that one).
            const auto rig = impl.lensRigLast_;
            std::vector<GBufferAOV> faceAovs;
            for (const auto& r : out)
                if (r.aov != GBufferAOV::SplatDepth) faceAovs.push_back(r.aov);
            std::array<std::vector<AOVReadback>, vulkan::lensrig::kFaceCount> faceRes;
            for (int face = 0; face < vulkan::lensrig::kFaceCount; ++face) {
                if ((rig.faceMask & (1u << face)) == 0u || faceAovs.empty()) continue;
                if (!readViewGBufferAOVs(impl.lensRigViews_[face], faceAovs, faceRes[face])) faceRes[face].clear();
            }
            for (auto& r : out) {
                std::array<const AOVReadback*, vulkan::lensrig::kFaceCount> faces{};
                for (int face = 0; face < vulkan::lensrig::kFaceCount; ++face)
                    for (const auto& fr : faceRes[face])
                        if (fr.aov == r.aov) faces[face] = &fr;
                composeAovForRig(impl.lens_, rig, r.aov, impl.lensRigNear_, impl.lensRigFar_, r, faces);
            }
        } else if (viewHandle == 0u && (impl.lens_.active() || rollingTwin)) {
            const float normK[4] = {0.5f * impl.primaryView().prepOut.projP0, 0.5f * impl.primaryView().prepOut.projP5,
                                    0.5f * (1.f - impl.primaryView().prepOut.projP8), 0.5f * (1.f + impl.primaryView().prepOut.projP9)};
            // The rolling shutter follows the motion as RENDERED: a copy,
            // taken before the Motion entry itself is warped below.
            std::vector<uint8_t> motionCopy;
            RollingShutterField rs;
            if (rollingTwin) {
                for (const auto& r : out) {
                    if (r.aov != GBufferAOV::Motion) continue;
                    motionCopy = r.data;
                    rs.motion  = &motionCopy;
                    rs.w       = static_cast<uint32_t>(r.width);
                    rs.h       = static_cast<uint32_t>(r.height);
                    rs.readout = impl.rollingShutter_.readout;
                }
            }
            for (auto& r : out) {
                warpAovForSensor(impl.lens_.active() ? &impl.lens_ : nullptr, normK, impl.effectiveOverscan(),
                                 rs.motion ? &rs : nullptr, r.data,
                                 static_cast<uint32_t>(r.width), static_cast<uint32_t>(r.height),
                                 static_cast<uint32_t>(r.bytesPerPixel));
            }
        }
        if (motionAdded) {
            out.erase(std::remove_if(out.begin(), out.end(),
                                     [](const AOVReadback& r) { return r.aov == GBufferAOV::Motion; }),
                      out.end());
        }
        return !out.empty();
    }

    namespace {
        // Copies mip 0 of one layer of a colour image resting in GENERAL to
        // the host, after draining the device (defined below).
        std::vector<uint8_t> copyGeneralImageToHost(vulkan::VulkanContext& ctx, VkImage image,
                                                    uint32_t width, uint32_t height, uint32_t layer,
                                                    uint32_t bytesPerTexel, const char* label,
                                                    uint32_t depth = 1);
    }// namespace

    bool VulkanRenderer::readParticleDensityVolume(const ParticleField& field,
                                                   std::vector<uint32_t>& out,
                                                   uint32_t& resolution) {
        auto& impl = *core();
        auto* ctx  = impl.ctx.get();
        if (!ctx || !impl.particleFieldPass_) return false;

        VkImage  image = VK_NULL_HANDLE;
        uint32_t res   = 0;
        if (!impl.particleFieldPass_->densityVolumeFor(field, image, res) || res == 0) return false;

        // The volume is rewritten by the scatter dispatch of every frame in
        // flight, so a copy that raced one would read a half-splatted cloud and
        // the determinism assertion this exists for would be measuring the race
        // instead of the arithmetic: the helper drains the device first. The
        // volume rests in GENERAL (the scatter leaves it there and every froxel
        // pass samples it there).
        const auto bytes = copyGeneralImageToHost(*ctx, image, res, res, 0u, sizeof(uint32_t),
                                                  "readParticleDensityVolume", res);
        out.resize(static_cast<size_t>(res) * res * res);
        std::memcpy(out.data(), bytes.data(), bytes.size());
        resolution = res;
        return true;
    }

    namespace {

        // A 3D image passes its depth (and layer 0). For the audit and debug
        // readbacks, never per frame.
        std::vector<uint8_t> copyGeneralImageToHost(vulkan::VulkanContext& ctx, VkImage image,
                                                    uint32_t width, uint32_t height, uint32_t layer,
                                                    uint32_t bytesPerTexel, const char* label,
                                                    uint32_t depth) {
            // Drain first: the producers rewrite these images in every frame
            // in flight.
            vkDeviceWaitIdle(ctx.device());

            const VkDeviceSize bytes = VkDeviceSize(width) * height * depth * bytesPerTexel;
            vulkan::Buffer staging = vulkan::createBuffer(
                    ctx.allocator(), ctx.device(), bytes,
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                            VMA_ALLOCATION_CREATE_MAPPED_BIT);

            VkCommandPoolCreateInfo cpci{};
            cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            cpci.flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            cpci.queueFamilyIndex = ctx.queueFamilies().graphics;
            VkCommandPool cpool = VK_NULL_HANDLE;
            vulkan::check(vkCreateCommandPool(ctx.device(), &cpci, nullptr, &cpool), label);
            VkCommandBufferAllocateInfo cbai{};
            cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cbai.commandPool        = cpool;
            cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = 1;
            VkCommandBuffer cb = VK_NULL_HANDLE;
            vulkan::check(vkAllocateCommandBuffers(ctx.device(), &cbai, &cb), label);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vulkan::check(vkBeginCommandBuffer(cb, &bi), label);

            // GENERAL may be read by a copy directly. The drain retired every
            // write (compute, transfer, and the graphics stages that draw into
            // sceneHdr); this barrier makes them visible to the copy.
            VkMemoryBarrier mb{};
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            VkBufferImageCopy region{};
            region.imageSubresource.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
            region.imageSubresource.baseArrayLayer = layer;
            region.imageSubresource.layerCount     = 1;
            region.imageExtent                     = {width, height, depth};
            vkCmdCopyImageToBuffer(cb, image, VK_IMAGE_LAYOUT_GENERAL, staging.handle, 1, &region);
            vulkan::check(vkEndCommandBuffer(cb), label);

            VkFenceCreateInfo fci{};
            fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            VkFence fence = VK_NULL_HANDLE;
            vulkan::check(vkCreateFence(ctx.device(), &fci, nullptr, &fence), label);
            VkSubmitInfo si{};
            si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers    = &cb;
            vulkan::check(vkQueueSubmit(ctx.graphicsQueue(), 1, &si, fence), label);
            vulkan::check(vkWaitForFences(ctx.device(), 1, &fence, VK_TRUE, UINT64_MAX), label);

            std::vector<uint8_t> out(static_cast<size_t>(bytes));
            void* mapped = nullptr;
            vulkan::check(vmaMapMemory(ctx.allocator(), staging.alloc, &mapped), label);
            vulkan::invalidateHostReads(ctx.allocator(), staging.alloc, 0, bytes);
            std::memcpy(out.data(), mapped, out.size());
            vmaUnmapMemory(ctx.allocator(), staging.alloc);

            vkDestroyFence(ctx.device(), fence, nullptr);
            vkDestroyCommandPool(ctx.device(), cpool, nullptr);
            vulkan::destroyBuffer(ctx.allocator(), staging);
            return out;
        }

        // IEEE 754 binary16 to float.
        float halfBitsToFloat(uint16_t h) {
            const uint32_t sign = uint32_t(h >> 15) << 31;
            const uint32_t expo = (h >> 10) & 0x1fu;
            uint32_t mant       = h & 0x3ffu;
            uint32_t bits;
            if (expo == 0) {
                if (mant == 0) {
                    bits = sign;
                } else {// subnormal: shift until the implicit bit appears
                    uint32_t e = 0;
                    while ((mant & 0x400u) == 0) {
                        mant <<= 1;
                        ++e;
                    }
                    bits = sign | ((113u - e) << 23) | ((mant & 0x3ffu) << 13);
                }
            } else if (expo == 31) {
                bits = sign | 0x7f800000u | (mant << 13);
            } else {
                bits = sign | ((expo + 112u) << 23) | (mant << 13);
            }
            float f;
            std::memcpy(&f, &bits, sizeof(f));
            return f;
        }

    }// namespace

    bool VulkanRenderer::readOceanCrestFoam(const DisplacedMesh& mesh, std::vector<float>& out,
                                            uint32_t& resolution, float& tileSize) {
        auto& impl = *core();
        auto* ctx  = impl.ctx.get();
        if (!ctx) return false;
        const auto it = impl.displacedStates.find(&mesh);
        if (it == impl.displacedStates.end() || !it->second || !it->second->crestFoam) return false;
        const auto& cf = *it->second->crestFoam;
        const uint32_t res = cf.resolution();
        // RG16F: the foam in .r (.g is unused).
        const auto bytes = copyGeneralImageToHost(*ctx, cf.image(), res, res, 0u, 4u, "readOceanCrestFoam");
        const size_t texels = static_cast<size_t>(res) * res;
        out.resize(texels);
        for (size_t i = 0; i < texels; ++i) {
            uint16_t h;
            std::memcpy(&h, bytes.data() + i * 4u, sizeof(h));
            out[i] = halfBitsToFloat(h);
        }
        resolution = res;
        tileSize   = mesh.params.tileSize0;
        return true;
    }

    bool VulkanRenderer::readWakeRipples(const DisplacedMesh& mesh, uint32_t patch, std::vector<float>& out,
                                         uint32_t& resolution, float& period) {
        auto& impl = *core();
        auto* ctx  = impl.ctx.get();
        if (!ctx) return false;
        const auto it = impl.displacedStates.find(&mesh);
        if (it == impl.displacedStates.end() || !it->second || !it->second->wake) return false;
        const auto& w = *it->second->wake;
        if (w.slopeImage == VK_NULL_HANDLE || w.rippleRes == 0 || patch >= w.layers) return false;

        // rgba16f: slope x, slope z, the sum of their squares, and alpha
        // (unused on this branch; a ripple height when one is written there).
        const uint32_t n = w.rippleRes;
        const auto bytes = copyGeneralImageToHost(*ctx, w.slopeImage, n, n, patch, 8u, "readWakeRipples");
        const size_t texels = static_cast<size_t>(n) * n;
        out.resize(texels * 4u);
        for (size_t i = 0; i < texels * 4u; ++i) {
            uint16_t h;
            std::memcpy(&h, bytes.data() + i * 2u, sizeof(h));
            out[i] = halfBitsToFloat(h);
        }
        resolution = n;
        period     = w.rippleSize[patch];
        return true;
    }

    bool VulkanRenderer::readWakeField(const DisplacedMesh& mesh, uint32_t layer, std::vector<float>& state,
                                       std::vector<float>& velocity, uint32_t& resolution) {
        auto& impl = *core();
        auto* ctx  = impl.ctx.get();
        if (!ctx) return false;
        const auto it = impl.displacedStates.find(&mesh);
        if (it == impl.displacedStates.end() || !it->second || !it->second->wake) return false;
        const auto& w = *it->second->wake;
        if (layer >= w.layers) return false;

        // stateA (rgba16f) and velA (rg16f): what the step leaves and the shade samples.
        const uint32_t n      = w.res;
        const size_t   texels = static_cast<size_t>(n) * n;
        const auto toFloats = [&](const std::vector<uint8_t>& bytes, size_t channels, std::vector<float>& out) {
            out.resize(texels * channels);
            for (size_t i = 0; i < texels * channels; ++i) {
                uint16_t h;
                std::memcpy(&h, bytes.data() + i * 2u, sizeof(h));
                out[i] = halfBitsToFloat(h);
            }
        };
        toFloats(copyGeneralImageToHost(*ctx, w.image[0], n, n, layer, 8u, "readWakeField(state)"), 4u, state);
        toFloats(copyGeneralImageToHost(*ctx, w.image[3], n, n, layer, 4u, "readWakeField(velocity)"), 2u, velocity);
        resolution = n;
        return true;
    }

    namespace {
        // Copies whole buffers to the host in one submission, after draining the device. For the audit and film
        // readbacks: a frame that calls it waits for the GPU.
        std::vector<std::vector<uint8_t>> copyBuffersToHost(vulkan::VulkanContext& ctx,
                                                            const std::vector<std::pair<VkBuffer, VkDeviceSize>>& what,
                                                            const char* label) {
            vkDeviceWaitIdle(ctx.device());
            VkDeviceSize total = 0;
            for (const auto& w : what) total += w.second;
            std::vector<std::vector<uint8_t>> out(what.size());
            if (total == 0) return out;
            vulkan::Buffer staging = vulkan::createBuffer(
                    ctx.allocator(), ctx.device(), total, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);

            VkCommandPoolCreateInfo cpci{};
            cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            cpci.flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            cpci.queueFamilyIndex = ctx.queueFamilies().graphics;
            VkCommandPool cpool = VK_NULL_HANDLE;
            vulkan::check(vkCreateCommandPool(ctx.device(), &cpci, nullptr, &cpool), label);
            VkCommandBufferAllocateInfo cbai{};
            cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cbai.commandPool        = cpool;
            cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = 1;
            VkCommandBuffer cb = VK_NULL_HANDLE;
            vulkan::check(vkAllocateCommandBuffers(ctx.device(), &cbai, &cb), label);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vulkan::check(vkBeginCommandBuffer(cb, &bi), label);
            VkMemoryBarrier mb{};
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                                 nullptr, 0, nullptr);
            VkDeviceSize at = 0;
            for (const auto& w : what) {
                if (w.second > 0) {
                    const VkBufferCopy region{0, at, w.second};
                    vkCmdCopyBuffer(cb, w.first, staging.handle, 1, &region);
                }
                at += w.second;
            }
            vulkan::check(vkEndCommandBuffer(cb), label);
            VkFenceCreateInfo fci{};
            fci.sType     = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            VkFence fence = VK_NULL_HANDLE;
            vulkan::check(vkCreateFence(ctx.device(), &fci, nullptr, &fence), label);
            VkSubmitInfo si{};
            si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers    = &cb;
            vulkan::check(vkQueueSubmit(ctx.graphicsQueue(), 1, &si, fence), label);
            vulkan::check(vkWaitForFences(ctx.device(), 1, &fence, VK_TRUE, UINT64_MAX), label);

            void* mapped = nullptr;
            vulkan::check(vmaMapMemory(ctx.allocator(), staging.alloc, &mapped), label);
            vulkan::invalidateHostReads(ctx.allocator(), staging.alloc, 0, total);
            at = 0;
            for (size_t i = 0; i < what.size(); ++i) {
                out[i].resize(static_cast<size_t>(what[i].second));
                std::memcpy(out[i].data(), static_cast<const uint8_t*>(mapped) + at, out[i].size());
                at += what[i].second;
            }
            vmaUnmapMemory(ctx.allocator(), staging.alloc);
            vkDestroyFence(ctx.device(), fence, nullptr);
            vkDestroyCommandPool(ctx.device(), cpool, nullptr);
            vulkan::destroyBuffer(ctx.allocator(), staging);
            return out;
        }
    }// namespace

    std::uint32_t VulkanRenderer::sprayParcels(const ParticleField& field) const {
        return pimpl_->particleFieldPass_ ? pimpl_->particleFieldPass_->sprayAlive(field) : 0u;
    }

    bool VulkanRenderer::readGridLiquid(const ParticleField& field, GridLiquidState& out, bool readParticles,
                                        bool readGrid) {
        auto& impl = *core();
        auto* ctx  = impl.ctx.get();
        if (!ctx || !impl.particleFieldPass_) return false;
        // Recording a frame moves the state on to other buffers: after render() in
        // the same iteration, they hold it once that frame has been submitted.
        finishOpenFrameForReadback(impl);
        const vulkan::LiquidGrid* g = impl.particleFieldPass_->liquidGridFor(field);
        if (!g) return false;

        const int32_t*     r     = g->resolution();
        const VkDeviceSize cells = VkDeviceSize(r[0]) * r[1] * r[2];
        const VkDeviceSize faces = VkDeviceSize(r[0] + 1) * (r[1] + 1) * (r[2] + 1);
        const uint32_t     n     = g->particleCount();
        const auto         b     = g->latest();
        std::vector<std::pair<VkBuffer, VkDeviceSize>> what{{b.surface, cells * 4}};
        if (readParticles) what.push_back({b.particles, VkDeviceSize(n) * 80});
        if (readGrid) {
            what.push_back({b.cells, cells * 4});
            what.push_back({b.pressure, cells * 4});
            what.push_back({b.divergence, cells * 4});
            what.push_back({b.velocity, faces * 16});
        }
        if (b.bodyPush) what.push_back({b.bodyPush, VkDeviceSize(vulkan::kLiquidMaxBodies + 1) * 32});
        if (b.bodyState) what.push_back({b.bodyState, VkDeviceSize(vulkan::kLiquidMaxBodies) * 160});
        const auto bytes = copyBuffersToHost(*ctx, what, "readGridLiquid");

        out.resolution = {r[0], r[1], r[2]};
        out.cellSize   = g->cellSize();
        out.boxMin     = Vector3(g->boxMin()[0], g->boxMin()[1], g->boxMin()[2]);
        out.particles  = n;
        const auto asFloats = [](const std::vector<uint8_t>& src, std::vector<float>& dst) {
            dst.resize(src.size() / 4);
            std::memcpy(dst.data(), src.data(), dst.size() * 4);
        };
        size_t at = 0;
        asFloats(bytes[at++], out.surface);
        out.positions.clear();
        out.velocities.clear();
        if (readParticles) {
            const auto& p = bytes[at++];
            out.positions.resize(size_t(n) * 4);
            out.velocities.resize(size_t(n) * 3);
            for (uint32_t i = 0; i < n; ++i) {
                float v[8];
                std::memcpy(v, p.data() + size_t(i) * 80, sizeof(v));
                for (int k = 0; k < 4; ++k) out.positions[size_t(i) * 4 + k] = v[k];
                for (int k = 0; k < 3; ++k) out.velocities[size_t(i) * 3 + k] = v[4 + k];
            }
        }
        if (readGrid) {
            const auto& c = bytes[at++];
            out.cells.resize(c.size() / 4);
            std::memcpy(out.cells.data(), c.data(), out.cells.size() * 4);
            asFloats(bytes[at++], out.pressure);
            asFloats(bytes[at++], out.divergence);
            asFloats(bytes[at++], out.velocity);
        }
        out.bodyForce.clear();
        out.bodyTorque.clear();
        out.wallForce.set(0.f, 0.f, 0.f);
        if (b.bodyPush) {
            // Impulses over the frame's seconds (w): its mean force and torque.
            std::vector<float> push;
            asFloats(bytes[at++], push);
            for (uint32_t i = 0; i < std::min(g->bodiesUsed(), vulkan::kLiquidMaxBodies); ++i) {
                const float* f = push.data() + size_t(i) * 8;
                const float  s = f[3] > 0.f ? 1.f / f[3] : 0.f;
                out.bodyForce.emplace_back(f[0] * s, f[1] * s, f[2] * s);
                out.bodyTorque.emplace_back(f[4] * s, f[5] * s, f[6] * s);
            }
            if (g->bodiesUsed() > 0) {// without one, no step sums it
                const float* f = push.data() + size_t(vulkan::kLiquidMaxBodies) * 8;
                const float  s = f[3] > 0.f ? 1.f / f[3] : 0.f;
                out.wallForce.set(f[0] * s, f[1] * s, f[2] * s);
            }
        }
        out.bodyPosition.clear();
        out.bodyVelocity.clear();
        out.bodyAngularVelocity.clear();
        out.bodyQuaternion.clear();
        if (b.bodyState) {
            // Ten vec4 a body: its centre of mass, its turn, velocity, angular velocity, ...
            std::vector<float> st;
            asFloats(bytes[at++], st);
            for (uint32_t i = 0; i < std::min(g->bodiesUsed(), vulkan::kLiquidMaxBodies); ++i) {
                const float* f = st.data() + size_t(i) * 40;
                out.bodyPosition.emplace_back(f[0], f[1], f[2]);
                out.bodyQuaternion.emplace_back(f[4], f[5], f[6], f[7]);
                out.bodyVelocity.emplace_back(f[8], f[9], f[10]);
                out.bodyAngularVelocity.emplace_back(f[12], f[13], f[14]);
            }
        }
        return true;
    }

    bool VulkanRenderer::readGridSmoke(const ParticleField& field, GridSmokeState& out) {
        auto& impl = *core();
        auto* ctx  = impl.ctx.get();
        if (!ctx || !impl.particleFieldPass_) return false;
        vulkan::SmokeGrid::Images img;
        uint32_t                  n = 0;
        if (!impl.particleFieldPass_->smokeGridFor(field, img, n) || n == 0) return false;

        const uint32_t m         = img.flowResolution;// the velocity grid's cells per axis
        const size_t   cells     = static_cast<size_t>(n) * n * n;
        const size_t   flowCells = static_cast<size_t>(m) * m * m;
        const auto     halfAt    = [](const std::vector<uint8_t>& b, size_t i) {
            uint16_t h;
            std::memcpy(&h, b.data() + i * 2u, sizeof(h));
            return halfBitsToFloat(h);
        };

        const uint32_t nf  = m + 1u;// the velocity is on the faces
        const auto     vel = copyGeneralImageToHost(*ctx, img.velocity, nf, nf, 0u, 8u, "readGridSmoke(velocity)", nf);
        const auto sca = copyGeneralImageToHost(*ctx, img.scalars, n, n, 0u, 8u, "readGridSmoke(scalars)", n);
        const auto prs = copyGeneralImageToHost(*ctx, img.pressure, m, m, 0u, 4u, "readGridSmoke(pressure)", m);
        const auto aux = copyGeneralImageToHost(*ctx, img.scratch, m, m, 0u, 8u, "readGridSmoke(scratch)", m);
        const auto sol = copyGeneralImageToHost(*ctx, img.solid, m, m, 0u, 8u, "readGridSmoke(solid)", m);

        out.resolution     = n;
        out.flowResolution = m;
        // The solver stores the velocity relative to the wind (shaders/smoke_common.glsl); the readback is in m/s.
        const Vector3& wind  = field.gridSmoke().wind;
        const float    w3[3] = {wind.x, wind.y, wind.z};
        const size_t   faces = static_cast<size_t>(nf) * nf * nf;
        out.velocity.resize(faces * 3u);
        for (uint32_t k = 0; k < nf; ++k)
            for (uint32_t j = 0; j < nf; ++j)
                for (uint32_t i = 0; i < nf; ++i) {
                    const size_t   t      = i + size_t(nf) * (j + size_t(nf) * k);
                    const uint32_t ijk[3] = {i, j, k};
                    for (uint32_t a = 0; a < 3; ++a) {
                        // A face exists up to m along its own axis and below m across it.
                        const bool exists = ijk[(a + 1) % 3] < m && ijk[(a + 2) % 3] < m;
                        out.velocity[t * 3u + a] = exists ? halfAt(vel, t * 4u + a) + w3[a] : 0.f;
                    }
                }
        out.density.resize(cells);
        out.temperature.resize(cells);
        out.fuel.resize(cells);
        out.oxygenDeficit.resize(cells);
        out.expansion.resize(flowCells);
        out.pressure.resize(flowCells);
        out.divergence.resize(flowCells);
        out.solid.resize(flowCells);
        out.solidVelocity.resize(flowCells * 3u);
        for (size_t i = 0; i < cells; ++i) {
            out.density[i]       = halfAt(sca, i * 4u);
            out.temperature[i]   = halfAt(sca, i * 4u + 1u);
            out.fuel[i]          = halfAt(sca, i * 4u + 2u);
            out.oxygenDeficit[i] = halfAt(sca, i * 4u + 3u);
        }
        for (size_t i = 0; i < flowCells; ++i) {
            for (size_t a = 0; a < 3; ++a) out.solidVelocity[i * 3u + a] = halfAt(sol, i * 4u + a);
            std::memcpy(&out.pressure[i], prs.data() + i * 4u, sizeof(float));
            out.divergence[i] = halfAt(aux, i * 4u);
            out.solid[i]      = halfAt(sol, i * 4u + 3u);
        }
        // The expansion rides in the w of the cell's own velocity texel (the faces at its min sides).
        for (uint32_t k = 0; k < m; ++k)
            for (uint32_t j = 0; j < m; ++j)
                for (uint32_t i = 0; i < m; ++i)
                    out.expansion[i + size_t(m) * (j + size_t(m) * k)] =
                            halfAt(vel, (i + size_t(nf) * (j + size_t(nf) * k)) * 4u + 3u);
        return true;
    }

    bool VulkanRenderer::readGridSmokeLight(const ParticleField& field, GridSmokeLight& out) const {
        const auto& impl = *core();
        if (!impl.particleFieldPass_) return false;
        vulkan::SmokeGlow glow{};
        uint8_t           lit = 0;
        if (!impl.particleFieldPass_->fireLightFor(field, glow, lit)) return false;
        // The sum is per unit of emissiveIntensity (the lights apply this frame's, and so does this).
        const float emit = std::max(field.densityRepr().emissiveIntensity, 0.f);
        out.lights       = 0;
        for (uint32_t i = 0; i < 8u; ++i) {
            const auto& g = glow.octant[i];
            auto&       o = out.octants[i];
            o.intensity.set(g.intensity[0] * emit, g.intensity[1] * emit, g.intensity[2] * emit);
            o.centroid.set(g.centroid[0], g.centroid[1], g.centroid[2]);
            o.spread = g.spread;
            o.lit    = ((lit >> i) & 1u) != 0u;
            out.lights += o.lit ? 1u : 0u;
        }
        return true;
    }

    void VulkanRenderer::setObjectInstanceId(const Object3D& obj, uint32_t instanceId) {
        core()->instanceIdOverride_[obj.id] = std::min(instanceId, Impl::kMaxStableId);
        // stableId feeds DrawInfoGpu — invalidate the indirect-build skip
        // caches or an otherwise-static scene keeps serving the old id.
        ++core()->drawInputsVersion_;
        ++core()->drawFactsEpoch_;// and the ids the draw facts keep
    }

    void VulkanRenderer::setObjectClassId(const Object3D& obj, uint32_t classId) {
        core()->classIds_[obj.id] = static_cast<uint16_t>(classId > 255u ? 255u : classId);
        ++core()->drawInputsVersion_;// class id rides DrawInfoGpu::flags bits 8..15
        ++core()->drawFactsEpoch_;
    }

    bool VulkanRenderer::readLabels(Object3D& /*scene*/, Camera& /*camera*/, LabelImage& out) {
        out = {};
        std::vector<uint8_t> raw;
        int width = 0, height = 0, bytesPerPixel = 0;
        if (!readGBufferAOV(GBufferAOV::Ids, raw, width, height, bytesPerPixel)) return false;
        out.width  = width;
        out.height = height;
        const auto pixels = static_cast<size_t>(width) * height;
        out.instanceIds.resize(pixels);
        out.classIds.resize(pixels);
        const auto* ids = reinterpret_cast<const uint32_t*>(raw.data());
        for (size_t i = 0; i < pixels; ++i) {
            out.instanceIds[i] = ids[i * 4 + 1];
            out.classIds[i]    = (ids[i * 4 + 2] >> 8) & 0xFFu;
        }
        return true;
    }

    void VulkanRenderer::setEmissiveCastsLight(const Object3D& obj, bool castsLight) {
        core()->setEmissiveCastsLight(obj, castsLight);
    }

    void VulkanRenderer::setEventCameraEnabled(bool enabled) {
        auto& impl = *core();
        if (enabled == impl.eventCamEnabled_) return;
        impl.eventCamEnabled_ = enabled;
        impl.markMaterialTextureSetsDirty();// jitter gate flips → sampler policy flips
        if (enabled) {
            if (!impl.eventCam_) {
                impl.eventCam_ = std::make_unique<vulkan::EventCameraDetector>(*impl.ctx);
            }
            // The stream ring is sized for the per-pixel cap at resize(); a
            // cap set before enabling must reach the detector first.
            impl.eventCam_->setMaxEventsPerPixel(impl.eventCamParams_.maxEventsPerPixel);
            const VkExtent2D ext = impl.ctx->swapchainExtent();
            // Honour any user-pinned sensor resolution; 0 means "track
            // swapchain". Clamp to [16, swapchain] so we never dispatch
            // an empty grid or oversample the gbuf source.
            const uint32_t w = (impl.eventCamUserW_ == 0)
                    ? ext.width
                    : std::clamp(impl.eventCamUserW_, 16u, ext.width);
            const uint32_t h = (impl.eventCamUserH_ == 0)
                    ? ext.height
                    : std::clamp(impl.eventCamUserH_, 16u, ext.height);
            // Wait for any in-flight work that might reference the old
            // images before resize() destroys them.
            vkDeviceWaitIdle(impl.ctx->device());
            impl.eventCam_->resize(w, h);
            // resize() is a no-op at an unchanged size, which would carry the
            // reference + accumulator over from the previous enable (stale
            // reference → a burst on whatever changed while the camera was
            // off). Re-enabling always latches afresh: the documented "first
            // frame after enabling emits nothing".
            impl.eventCam_->resetReference();
            // Set up the source pipeline (event_shade.comp): the deterministic
            // G-buffer proxy or a box-average of the final swapchain frame,
            // per eventCamSource_. Either way the detector reads its output
            // (eventLumaBuf_), not the scene capture buffer, so sceneCapture
            // need not be enabled for the event camera to work.
            impl.createEventShadePipeline();
            impl.allocateEventLumaBuffer(w, h);
        }
    }

    bool VulkanRenderer::eventCameraEnabled() const {
        return core()->eventCamEnabled_;
    }

    void VulkanRenderer::setEventCameraSource(EventCameraSource source) {
        auto& impl = *core();
        if (source == impl.eventCamSource_) return;
        impl.eventCamSource_ = source;
        if (!impl.eventCamEnabled_) return;// takes effect when enabled
        // The jitter gate keys off the EFFECTIVE source (Shaded reads the raw
        // gbuf, Final does not) → the material sampler policy flips with it.
        impl.markMaterialTextureSetsDirty();
        // The proxy and the final frame have different luma; re-latch the
        // per-pixel reference on the next frame so the switch itself is not
        // a whole-frame burst of events.
        if (impl.eventCam_) impl.eventCam_->resetReference();
    }

    VulkanRenderer::EventCameraSource VulkanRenderer::eventCameraSource() const {
        return core()->eventCamSource_;
    }

    void VulkanRenderer::setEventCameraParams(const EventCameraParams& p) {
        auto& impl = *core();
        impl.eventCamParams_.threshold         = vulkan::finiteOr(p.threshold, impl.eventCamParams_.threshold, "setEventCameraParams");
        impl.eventCamParams_.decay             = vulkan::finiteOr(p.decay, impl.eventCamParams_.decay, "setEventCameraParams");
        impl.eventCamParams_.minLuma           = vulkan::finiteOr(p.minLuma, impl.eventCamParams_.minLuma, "setEventCameraParams");
        impl.eventCamParams_.maxEventsPerPixel = p.maxEventsPerPixel;
        impl.eventCamParams_.frameTimeUs       = p.frameTimeUs;
        // A larger per-pixel cap needs a larger stream ring (the ring is
        // sized so a frame can never overflow it). Reallocation destroys
        // buffers a pending submission may still bind, hence the idle wait,
        // taken only when growth is actually needed.
        if (impl.eventCam_) {
            if (impl.eventCam_->needsGrowthFor(p.maxEventsPerPixel)) {
                vkDeviceWaitIdle(impl.ctx->device());
            }
            impl.eventCam_->setMaxEventsPerPixel(p.maxEventsPerPixel);
        }
    }

    VulkanRenderer::EventCameraParams VulkanRenderer::eventCameraParams() const {
        const auto& src = core()->eventCamParams_;
        EventCameraParams p{};
        p.threshold         = src.threshold;
        p.decay             = src.decay;
        p.minLuma           = src.minLuma;
        p.maxEventsPerPixel = src.maxEventsPerPixel;
        p.frameTimeUs       = src.frameTimeUs;
        return p;
    }

    std::vector<unsigned char> VulkanRenderer::readEventCameraVisualisation() const {
        const auto& impl = *core();
        if (!impl.eventCamEnabled_ || !impl.eventCam_) return {};
        return impl.eventCam_->readVisualisation();
    }

    size_t VulkanRenderer::readEventCameraVisualisationInto(unsigned char* dst, size_t cap) const {
        const auto& impl = *core();
        if (!impl.eventCamEnabled_ || !impl.eventCam_) return 0;
        return impl.eventCam_->readVisualisationInto(dst, cap);
    }

    size_t VulkanRenderer::readEventStreamInto(Event* dst, size_t cap,
                                               bool* overflowed) const {
        const auto& impl = *core();
        if (!impl.eventCamEnabled_ || !impl.eventCam_) {
            if (overflowed) *overflowed = false;
            return 0;
        }
        // Public Event and detector Event are layout-identical (both 16B
        // {x, y, polarity, t_us}); reinterpret is safe and avoids any
        // per-event marshalling cost.
        static_assert(sizeof(Event) == sizeof(vulkan::EventCameraDetector::Event),
                      "Public Event must match detector Event byte-for-byte");
        return impl.eventCam_->readEventStreamInto(
                reinterpret_cast<vulkan::EventCameraDetector::Event*>(dst),
                cap, overflowed);
    }

    void VulkanRenderer::setEventsOnlyMode(bool enabled) {
        auto& impl = *core();
        if (enabled == impl.eventsOnlyMode_) return;
        impl.eventsOnlyMode_ = enabled;
        // eventsOnly forces the Shaded source (no final frame exists to read),
        // which can flip the jitter gate and with it the sampler policy; also
        // re-latch the reference so the source change is not an event burst.
        if (impl.eventCamEnabled_ && impl.eventCamSource_ == EventCameraSource::Final) {
            impl.markMaterialTextureSetsDirty();
            if (impl.eventCam_) impl.eventCam_->resetReference();
        }
    }

    bool VulkanRenderer::eventsOnlyMode() const {
        return core()->eventsOnlyMode_;
    }

    void VulkanRenderer::setEventCameraResolution(uint32_t width, uint32_t height) {
        auto& impl = *core();
        impl.eventCamUserW_ = width;
        impl.eventCamUserH_ = height;
        if (!impl.eventCamEnabled_ || !impl.eventCam_) return;

        // Effective sensor dims: zero means "track swapchain"; otherwise
        // clamp to [16, swapchain] so we never request 0-pixel dispatches
        // or values larger than the gbuf can possibly source.
        const VkExtent2D ext = impl.ctx->swapchainExtent();
        uint32_t w = (width  == 0) ? ext.width  : std::clamp(width,  16u, ext.width);
        uint32_t h = (height == 0) ? ext.height : std::clamp(height, 16u, ext.height);

        vkDeviceWaitIdle(impl.ctx->device());
        impl.eventCam_->resize(w, h);
        impl.allocateEventLumaBuffer(w, h);
    }

    std::pair<uint32_t, uint32_t> VulkanRenderer::eventCameraResolution() const {
        const auto& impl = *core();
        if (!impl.eventCam_) return {impl.eventCamUserW_, impl.eventCamUserH_};
        return {impl.eventCam_->width(), impl.eventCam_->height()};
    }

    void VulkanRenderer::dispose() { pimpl_.reset(); }

    void* VulkanRenderer::nativeInstance() const {
        return static_cast<void*>(core()->ctx->instance());
    }
    void* VulkanRenderer::nativePhysicalDevice() const {
        return static_cast<void*>(core()->ctx->physicalDevice());
    }
    void* VulkanRenderer::nativeDevice() const {
        return static_cast<void*>(core()->ctx->device());
    }
    void* VulkanRenderer::nativeGraphicsQueue() const {
        return static_cast<void*>(core()->ctx->graphicsQueue());
    }
    uint32_t VulkanRenderer::graphicsQueueFamily() const {
        return core()->ctx->queueFamilies().graphics;
    }
    uint32_t VulkanRenderer::nativeSwapchainFormat() const {
        return static_cast<uint32_t>(core()->ctx->swapchainFormat());
    }
    uint32_t VulkanRenderer::imageCount() const {
        return static_cast<uint32_t>(core()->ctx->swapchainImages().size());
    }

    void VulkanRenderer::setOverlayCallback(std::function<void(void*)> callback) {
        core()->overlayCallback = std::move(callback);
    }

    void VulkanRenderer::renderUi(const ui::DrawList& list, bool last) {

        auto& impl = *core();
        const bool inLoop = impl.canvas.isInsideAnimateLoop();

        if (impl.frameState_ == Impl::FrameState::Idle && inLoop) {
            if (impl.frameClosed_ != Impl::FrameClosed::No) {
                if (impl.frameClosed_ == Impl::FrameClosed::ByReadback) {
                    THREEPP_LOG_ONCE(vulkan::kLogOverlay, Warn)
                            << "renderUi() after a readback in the same frame is skipped: the readback finished "
                               "the frame. Draw the interface before the readback.";
                }
                return;
            }
            // Nothing was rendered: an interface alone, over the clear colour.
            const auto empty = Scene::create();
            const auto camera = OrthographicCamera::create();
            render(*empty, *camera);
        }

        if (impl.frameState_ != Impl::FrameState::Idle) {
            if (last) {
                if (!list.primitives.empty()) impl.uiLast_.push_back(list);
                return;
            }
            impl.uiPass_->record(impl.frameCb(), impl.currentFrame, impl.frameImageIndex_, VK_IMAGE_LAYOUT_GENERAL, list);
            return;
        }
        if (inLoop || list.primitives.empty()) return;// the frame was dropped

        if (!impl.ctx->presentSuppressed()) {
            THREEPP_LOG_ONCE(vulkan::kLogOverlay, Warn)
                    << "renderUi() outside Canvas::animate: render() has already shown its frame, so the "
                       "interface is not drawn. Call both inside the canvas's loop.";
            return;
        }
        if (!impl.swapImagesHoldFrame_) return;
        vkDeviceWaitIdle(impl.ctx->device());
        const uint32_t slot = impl.uiPass_->outsideSlot();
        impl.uiPass_->beginFrame(slot);
        VkCommandBuffer cb = impl.beginOneShot();
        impl.uiPass_->record(cb, slot, impl.frameImageIndex_, impl.ctx->presentLayout(), list);
        impl.endAndSubmitOneShot(cb, "renderUi");
    }

    void VulkanRenderer::setFogAnisotropy(float g) {
        g = vulkan::finiteOr(g, core()->fogAnisotropy_, "setFogAnisotropy");
        g = std::max(-0.95f, std::min(g, 0.95f));
        if (g != core()->fogAnisotropy_) {
            core()->fogAnisotropy_ = g;
        }
    }

    float VulkanRenderer::getFogAnisotropy() const {
        return core()->fogAnisotropy_;
    }

    void VulkanRenderer::setFogWaterSurfaceY(float y) {
        core()->fogWaterSurfaceY_ = vulkan::finiteOr(y, core()->fogWaterSurfaceY_, "setFogWaterSurfaceY");
    }

    void VulkanRenderer::setUnderwaterMurk(float density, const Color& color) {
        // A density that is not finite leaves the medium as it was (per channel, whichever form set it);
        // the tint is its own setting.
        if (vulkan::finiteOrWarn(density, "setUnderwaterMurk")) {
            core()->murkDensity_  = density < 0.f ? 0.f : density;
            core()->murkSigma_[0] = core()->murkSigma_[1] = core()->murkSigma_[2] = core()->murkDensity_;
        }
        const Color tint = vulkan::finiteOr(color, Color(core()->murkColor_[0], core()->murkColor_[1], core()->murkColor_[2]),
                                            "setUnderwaterMurk");
        core()->murkColor_[0] = tint.r;
        core()->murkColor_[1] = tint.g;
        core()->murkColor_[2] = tint.b;
    }

    void VulkanRenderer::setUnderwaterMurk(const Vector3& extinction, const Color& color) {
        const Vector3 now(core()->murkSigma_[0], core()->murkSigma_[1], core()->murkSigma_[2]);
        const Vector3 e = vulkan::finiteOr(extinction, now, "setUnderwaterMurk");
        const float s[3] = {std::max(e.x, 0.f), std::max(e.y, 0.f), std::max(e.z, 0.f)};
        // The scalar every gate and optical-depth budget reads: the clearest channel.
        core()->murkDensity_ = std::min(s[0], std::min(s[1], s[2]));
        for (int i = 0; i < 3; ++i) core()->murkSigma_[i] = core()->murkDensity_ > 0.f ? s[i] : 0.f;
        const Color tint = vulkan::finiteOr(color, Color(core()->murkColor_[0], core()->murkColor_[1], core()->murkColor_[2]),
                                            "setUnderwaterMurk");
        core()->murkColor_[0] = tint.r;
        core()->murkColor_[1] = tint.g;
        core()->murkColor_[2] = tint.b;
    }

    std::pair<float, Color> VulkanRenderer::underwaterMurk() const {
        return {core()->murkDensity_,
                Color(core()->murkColor_[0], core()->murkColor_[1], core()->murkColor_[2])};
    }

    Vector3 VulkanRenderer::underwaterMurkExtinction() const {
        return {core()->murkSigma_[0], core()->murkSigma_[1], core()->murkSigma_[2]};
    }

    Vector3 VulkanRenderer::murkExtinctionFromColor(float density, const Color& color, float strength) {
        const float d    = density < 0.f ? 0.f : density;
        const float c[3] = {color.r, color.g, color.b};
        const float mx   = std::max(c[0], std::max(c[1], c[2]));
        float s[3] = {d, d, d};
        if (mx > 0.f && strength > 0.f)
            for (int i = 0; i < 3; ++i)
                s[i] = d * std::min(std::pow(mx / std::max(c[i], 1e-6f), strength), 8.f);
        return {s[0], s[1], s[2]};
    }

    void VulkanRenderer::setUnderwaterAmbientFalloff(float falloff) {
        falloff = vulkan::finiteOr(falloff, core()->murkAmbientFalloff_, "setUnderwaterAmbientFalloff");
        core()->murkAmbientFalloff_ = falloff < 0.f ? 0.f : falloff;
    }

    float VulkanRenderer::underwaterAmbientFalloff() const {
        return core()->murkAmbientFalloff_;
    }

    void VulkanRenderer::setUnderwaterSpriteForeshortening(bool on) {
        core()->murkSpriteForeshortening_ = on;
    }

    bool VulkanRenderer::underwaterSpriteForeshortening() const {
        return core()->murkSpriteForeshortening_;
    }

    void VulkanRenderer::setRenderScale(float scale) {
        core()->setRenderScale(vulkan::finiteOr(scale, core()->renderScale_, "setRenderScale"));
    }

    float VulkanRenderer::renderScale() const {
        return core()->renderScale_;
    }

    void VulkanRenderer::setOrthographicSceneRendering(bool enabled) {
        core()->orthoSceneRendering_ = enabled;
    }

    bool VulkanRenderer::orthographicSceneRendering() const {
        return core()->orthoSceneRendering_;
    }

    void VulkanRenderer::setFsr(bool enabled) {
        core()->setFsr(enabled);
    }

    bool VulkanRenderer::fsr() const {
        core()->resolveUpscalers();
        return core()->useFsr();
    }

    bool VulkanRenderer::fsrAvailable() const {
        core()->resolveUpscalers();
        return core()->fsrAvailable();
    }

    bool VulkanRenderer::rayTracingSupported() const {
        return core()->ctx->rayQuerySupported();
    }

    std::size_t VulkanRenderer::prewarmShadePermutations(unsigned maxThreads) {
        auto& shade = core()->primaryView().deferredShade_;
        if (!shade) return 0;
        const std::size_t built = shade->prewarmPermutations(maxThreads);
        // Whatever this renderer compiled so far, not only the permutations:
        // a no-op when the cache has not grown since the last save.
        core()->ctx->savePipelineCacheNow();
        return built;
    }

    void VulkanRenderer::setDlss(bool enabled) {
        core()->setDlss(enabled);
    }

    bool VulkanRenderer::dlss() const {
        return core()->dlssOnOrPending();
    }

    bool VulkanRenderer::dlssAvailable() const {
        return core()->dlssAvailableOrPending();
    }

    void VulkanRenderer::setDlssRayReconstruction(bool enabled) {
        core()->setDlssRayReconstruction(enabled);
    }

    bool VulkanRenderer::dlssRayReconstruction() const {
        return core()->useDlssRayReconstruction();
    }

    bool VulkanRenderer::dlssRayReconstructionAvailable() const {
        return core()->dlssRrAvailableOrPending();
    }

    void VulkanRenderer::prepareTextures(Object3D& object) {
        core()->dropUnusedPrepared();// what an earlier call was for may be gone, with nothing drawn since
        object.traverseType<Mesh>([&](Mesh& m) { core()->queueTextures(m); });
    }

    void VulkanRenderer::setTextureAnisotropy(float aniso) {
        core()->setTextureAnisotropy(vulkan::finiteOr(aniso, core()->textureAnisoOverride_, "setTextureAnisotropy"));
    }

    float VulkanRenderer::textureAnisotropy() const {
        return core()->textureAnisoOverride_;
    }

    bool VulkanRenderer::readTaaDebugImages(std::vector<uint8_t>& input, int& inW, int& inH,
                                            std::vector<uint8_t>& history, int& histW, int& histH) {
        auto& impl = *core();
        auto* ctx  = impl.ctx.get();
        if (!ctx) return false;
        if (impl.frameSerial_ == 0 || !impl.sceneBuilt_) return false;
        auto* taa = impl.primaryView().taa_.get();
        if (!taa) return false;

        // Same slot arithmetic as readViewGBufferAOV: the last completed
        // frame's images live in the slot BEFORE currentFrame.
        const uint32_t slot = (impl.currentFrame + kFramesInFlight - 1u) % kFramesInFlight;
        const auto& in   = taa->inputImage2D(slot);
        const auto& hist = taa->historyImage2D(vulkan::TaaResolve::writeSlotFor(slot));
        if (in.image == VK_NULL_HANDLE || hist.image == VK_NULL_HANDLE) return false;

        // Both images rest in GENERAL for their whole lives (TaaResolve
        // allocates and keeps them there), which is a legal transfer source.
        input   = copyGeneralImageToHost(*ctx, in.image, in.width, in.height, 0u, 4u,// BGRA8
                                         "readTaaDebugImages(input)");
        history = copyGeneralImageToHost(*ctx, hist.image, hist.width, hist.height, 0u, 8u,// RGBA16F
                                         "readTaaDebugImages(history)");

        inW   = static_cast<int>(in.width);
        inH   = static_cast<int>(in.height);
        histW = static_cast<int>(hist.width);
        histH = static_cast<int>(hist.height);
        return true;
    }

    bool VulkanRenderer::readSceneHdrDebug(std::vector<uint8_t>& hdr, int& w, int& h) {
        auto& impl = *core();
        auto* ctx  = impl.ctx.get();
        if (!ctx) return false;
        if (impl.frameSerial_ == 0 || !impl.sceneBuilt_) return false;
        auto* bloom = impl.primaryView().bloom_.get();
        if (!bloom) return false;

        const uint32_t slot = (impl.currentFrame + kFramesInFlight - 1u) % kFramesInFlight;
        const auto& img = bloom->sceneHdrImage2D(slot);
        if (img.image == VK_NULL_HANDLE || img.width == 0) return false;
        // A pooled sceneHdr shares memory with images live outside the shade →
        // post stretch and is dead after the frame's graph (it may never have
        // been written at all, e.g. in the hybrid debug view): there is nothing
        // to read. THREEPP_VK_NO_ALIAS=1 gives it its own allocation.
        if (vulkan::TransientPool::pooled(img.image)) return false;

        hdr = copyGeneralImageToHost(*ctx, img.image, img.width, img.height, 0u, 8u,// RGBA16F
                                     "readSceneHdrDebug");

        w = static_cast<int>(img.width);
        h = static_cast<int>(img.height);
        return true;
    }

    std::vector<std::pair<std::string, uint64_t>> VulkanRenderer::debugHashShadeImages() {
        auto& impl = *core();
        auto* ctx  = impl.ctx.get();
        if (!ctx) return {};
        if (impl.frameSerial_ == 0 || !impl.sceneBuilt_) return {};

        const uint32_t n    = static_cast<uint32_t>(impl.primaryView().rasterGbufs.size());
        const uint32_t slot = (impl.currentFrame + n - 1u) % n;
        auto& g             = impl.primaryView().rasterGbufs[slot];

        // All of these are compute storage images that live in GENERAL for
        // their whole lives; every format here is 8 bytes/px (rgba16f or
        // rg32f). The second row is the state the shade carries but the six
        // classic outputs do not show: the RT AO pair and the GI filter's
        // scratch ping-pong.
        const std::pair<const char*, const vulkan::Image2D*> imgs[] = {
                {"indirect", &g.indirect},   {"momentsSq", &g.momentsSq},
                {"reflect", &g.reflect},     {"reflAux", &g.reflAux},
                {"shadowVis", &g.shadowVis}, {"directU", &g.directU},
                {"rtao", &g.rtao},           {"rtaoAux", &g.rtaoAux},
                {"atrousA", &g.atrousA},     {"atrousB", &g.atrousB},
        };
        constexpr VkDeviceSize kBpp = 8;

        VkDeviceSize total = 0;
        for (const auto& [name, img] : imgs) {
            if (img->image == VK_NULL_HANDLE || img->width == 0) return {};
            total += static_cast<VkDeviceSize>(img->width) * img->height * kBpp;
        }
        // Probe SH store rides along (a buffer, not an image): the row that
        // says whether the probe atlas is the divergence carrier or a victim.
        const VkDeviceSize probeShBytes =
                impl.probeGI_ ? static_cast<VkDeviceSize>(vulkan::ProbeGI::kProbeCount) * vulkan::ProbeGI::kShVecs * 16
                              : 0;
        total += probeShBytes;
        // probeDepth = pure ray GEOMETRY (Chebyshev hit distances). probeSh
        // diverging while probeDepth stays exact means the probe rays hit the
        // same surfaces at the same distances and only the RADIANCE evaluation
        // differs; both diverging means the rays themselves differ.
        const VkDeviceSize probeDepthBytes =
                impl.probeGI_ ? static_cast<VkDeviceSize>(vulkan::ProbeGI::kProbeCount) *
                                        vulkan::ProbeGI::kDepthTexels * 4
                              : 0;
        total += probeDepthBytes;

        vkDeviceWaitIdle(ctx->device());

        vulkan::Buffer staging = vulkan::createBuffer(
                ctx->allocator(), ctx->device(), total,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                        VMA_ALLOCATION_CREATE_MAPPED_BIT);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        cpci.queueFamilyIndex = ctx->queueFamilies().graphics;
        VkCommandPool cpool = VK_NULL_HANDLE;
        vulkan::check(vkCreateCommandPool(ctx->device(), &cpci, nullptr, &cpool),
                      "vkCreateCommandPool(debugHashShadeImages)");
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool        = cpool;
        cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        vulkan::check(vkAllocateCommandBuffers(ctx->device(), &cbai, &cb),
                      "vkAllocateCommandBuffers(debugHashShadeImages)");
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vulkan::check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer(debugHashShadeImages)");

        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);

        VkDeviceSize offset = 0;
        for (const auto& [name, img] : imgs) {
            VkBufferImageCopy region{};
            region.bufferOffset                = offset;
            region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.imageSubresource.layerCount = 1;
            region.imageExtent                 = {img->width, img->height, 1};
            vkCmdCopyImageToBuffer(cb, img->image, VK_IMAGE_LAYOUT_GENERAL,
                                   staging.handle, 1, &region);
            offset += static_cast<VkDeviceSize>(img->width) * img->height * kBpp;
        }
        if (probeShBytes > 0) {
            VkBufferCopy bc{};
            bc.dstOffset = offset;
            bc.size      = probeShBytes;
            vkCmdCopyBuffer(cb, impl.probeGI_->shBuffer(), staging.handle, 1, &bc);
            bc.dstOffset = offset + probeShBytes;
            bc.size      = probeDepthBytes;
            vkCmdCopyBuffer(cb, impl.probeGI_->depthBuffer(), staging.handle, 1, &bc);
        }

        vulkan::check(vkEndCommandBuffer(cb), "vkEndCommandBuffer(debugHashShadeImages)");
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence fence = VK_NULL_HANDLE;
        vulkan::check(vkCreateFence(ctx->device(), &fci, nullptr, &fence),
                      "vkCreateFence(debugHashShadeImages)");
        VkSubmitInfo si{};
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers    = &cb;
        vulkan::check(vkQueueSubmit(ctx->graphicsQueue(), 1, &si, fence),
                      "vkQueueSubmit(debugHashShadeImages)");
        vulkan::check(vkWaitForFences(ctx->device(), 1, &fence, VK_TRUE, UINT64_MAX),
                      "vkWaitForFences(debugHashShadeImages)");

        void* mapped = nullptr;
        vulkan::check(vmaMapMemory(ctx->allocator(), staging.alloc, &mapped),
                      "vmaMapMemory(debugHashShadeImages)");
        vulkan::invalidateHostReads(ctx->allocator(), staging.alloc, 0, total);

        std::vector<std::pair<std::string, uint64_t>> out;
        const auto* base = static_cast<const unsigned char*>(mapped);
        auto fnv = [&](VkDeviceSize off, VkDeviceSize sz) {
            uint64_t hsh = 0xCBF29CE484222325ULL;
            for (VkDeviceSize i = 0; i < sz; ++i) {
                hsh ^= base[off + i];
                hsh *= 0x100000001B3ULL;
            }
            return hsh;
        };
        offset = 0;
        // THREEPP_SHADE_DUMP_DIR=<dir>: also write each image's bytes for the
        // first frames as <name>_f<serial>.raw, so two runs whose hashes differ
        // can be compared pixel by pixel (WHERE a pass differs says what class
        // of input it consumed). Debug only; the hash rows are the contract.
        // THREEPP_SHADE_DUMP_MIN / _MAX bound the window by frame serial
        // (default 0..8), so a reset that happens 1,800 frames into a run can
        // be dumped without dumping the run; THREEPP_SHADE_DUMP_NAMES is a
        // comma-separated substring filter on the image names.
        const char* dumpDir = std::getenv("THREEPP_SHADE_DUMP_DIR");
        const uint64_t dumpMin = static_cast<uint64_t>(vulkan::env::integer("THREEPP_SHADE_DUMP_MIN").value_or(0));
        const uint64_t dumpMax = static_cast<uint64_t>(vulkan::env::integer("THREEPP_SHADE_DUMP_MAX").value_or(8));
        const char* dumpNames  = std::getenv("THREEPP_SHADE_DUMP_NAMES");
        const auto dumpWanted  = [&](const char* name) {
            if (!dumpNames || !*dumpNames) return true;
            std::string list(dumpNames);
            size_t pos = 0;
            while (pos <= list.size()) {
                const size_t comma = list.find(',', pos);
                const std::string tok = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                if (!tok.empty() && std::string(name).find(tok) != std::string::npos) return true;
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            return false;
        };
        for (const auto& [name, img] : imgs) {
            const VkDeviceSize sz = static_cast<VkDeviceSize>(img->width) * img->height * kBpp;
            out.emplace_back(name, fnv(offset, sz));
            if (dumpDir && impl.frameSerial_ >= dumpMin && impl.frameSerial_ <= dumpMax && dumpWanted(name)) {
                const std::string path = std::string(dumpDir) + "/" + name + "_f" +
                                         std::to_string(impl.frameSerial_) + "_" +
                                         std::to_string(img->width) + "x" + std::to_string(img->height) + ".raw";
                if (FILE* fp = std::fopen(path.c_str(), "wb")) {
                    std::fwrite(base + offset, 1, static_cast<size_t>(sz), fp);
                    std::fclose(fp);
                }
            }
            offset += sz;
        }
        if (probeShBytes > 0) {
            out.emplace_back("probeSh", fnv(offset, probeShBytes));
            out.emplace_back("probeDepth", fnv(offset + probeShBytes, probeDepthBytes));
        }
        vmaUnmapMemory(ctx->allocator(), staging.alloc);

        vkDestroyFence(ctx->device(), fence, nullptr);
        vkDestroyCommandPool(ctx->device(), cpool, nullptr);
        vulkan::destroyBuffer(ctx->allocator(), staging);
        return out;
    }

    static_assert(VulkanRenderer::kProbeShVecs == vulkan::ProbeGI::kShVecs);

    bool VulkanRenderer::readProbeShDebug(std::vector<uint8_t>& sh, std::vector<uint8_t>* depth) {
        auto& impl = *core();
        auto* ctx  = impl.ctx.get();
        if (!ctx || !impl.probeGI_) return false;
        if (impl.frameSerial_ == 0) return false;

        const VkDeviceSize shBytes =
                static_cast<VkDeviceSize>(vulkan::ProbeGI::kProbeCount) * vulkan::ProbeGI::kShVecs * 16;
        const VkDeviceSize depthBytes =
                depth ? static_cast<VkDeviceSize>(vulkan::ProbeGI::kProbeCount) *
                                vulkan::ProbeGI::kDepthTexels * 4
                      : 0;
        const VkDeviceSize bytes = shBytes + depthBytes;
        vkDeviceWaitIdle(ctx->device());

        vulkan::Buffer staging = vulkan::createBuffer(
                ctx->allocator(), ctx->device(), bytes,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                        VMA_ALLOCATION_CREATE_MAPPED_BIT);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        cpci.queueFamilyIndex = ctx->queueFamilies().graphics;
        VkCommandPool cpool = VK_NULL_HANDLE;
        vulkan::check(vkCreateCommandPool(ctx->device(), &cpci, nullptr, &cpool),
                      "vkCreateCommandPool(readProbeShDebug)");
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool        = cpool;
        cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        vulkan::check(vkAllocateCommandBuffers(ctx->device(), &cbai, &cb),
                      "vkAllocateCommandBuffers(readProbeShDebug)");
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vulkan::check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer(readProbeShDebug)");

        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        VkBufferCopy bc{};
        bc.size = shBytes;
        vkCmdCopyBuffer(cb, impl.probeGI_->shBuffer(), staging.handle, 1, &bc);
        if (depth) {
            VkBufferCopy dc{};
            dc.dstOffset = shBytes;
            dc.size      = depthBytes;
            vkCmdCopyBuffer(cb, impl.probeGI_->depthBuffer(), staging.handle, 1, &dc);
        }

        vulkan::check(vkEndCommandBuffer(cb), "vkEndCommandBuffer(readProbeShDebug)");
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence fence = VK_NULL_HANDLE;
        vulkan::check(vkCreateFence(ctx->device(), &fci, nullptr, &fence),
                      "vkCreateFence(readProbeShDebug)");
        VkSubmitInfo si{};
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers    = &cb;
        vulkan::check(vkQueueSubmit(ctx->graphicsQueue(), 1, &si, fence),
                      "vkQueueSubmit(readProbeShDebug)");
        vulkan::check(vkWaitForFences(ctx->device(), 1, &fence, VK_TRUE, UINT64_MAX),
                      "vkWaitForFences(readProbeShDebug)");

        sh.resize(static_cast<size_t>(shBytes));
        void* mapped = nullptr;
        vulkan::check(vmaMapMemory(ctx->allocator(), staging.alloc, &mapped),
                      "vmaMapMemory(readProbeShDebug)");
        vulkan::invalidateHostReads(ctx->allocator(), staging.alloc, 0, bytes);
        std::memcpy(sh.data(), mapped, static_cast<size_t>(shBytes));
        if (depth) {
            depth->resize(static_cast<size_t>(depthBytes));
            std::memcpy(depth->data(), static_cast<const uint8_t*>(mapped) + shBytes,
                        static_cast<size_t>(depthBytes));
        }
        vmaUnmapMemory(ctx->allocator(), staging.alloc);

        vkDestroyFence(ctx->device(), fence, nullptr);
        vkDestroyCommandPool(ctx->device(), cpool, nullptr);
        vulkan::destroyBuffer(ctx->allocator(), staging);
        return true;
    }

    void VulkanRenderer::setSimTime(double seconds) {
        core()->simTimeSec_ = vulkan::finiteOr(seconds, core()->simTimeSec_, "setSimTime");
    }

    void VulkanRenderer::resetTemporalHistory() {
        auto& impl = *core();
        // Every live view, the primary included: the camera-swap path only
        // ever reached the secondaries. The flags are the same set a camera
        // change clears; the history clear is deferred to the frame path,
        // which drains the device before touching them.
        impl.forEachLiveView([&] {
            auto& v = impl.view();
            if (v.taa_) v.taa_->invalidateHistory();
            v.rasterPrevVPValid_     = false;
            v.rasterPrevJitterValid_ = false;
            v.deferredCamPrevValid_  = false;
            // The sub-pixel jitter phase is temporal state as well: the raster
            // G-buffer of frame k depends on it, so two captures that began
            // after different numbers of frames would disagree on every AOV.
            v.haltonFrame_          = 0;
        });
        if (impl.probeGI_) impl.probeGI_->invalidateHistory();
        // The lighting-step detector compares against the previous frame, and
        // a boost left running would make the first updates after the reset
        // depend on what preceded it.
        impl.probeLightSigPrev_.valid = false;
        impl.probeFastBlendFrames_    = 0;
        if (impl.occl_) impl.occl_->resetVisibility();
        impl.vgeoHizBuilt_ = {};
        // The sample index seeds every stochastic pass (ReSTIR, the gathers,
        // the soft sun, AO). A structural rebuild that cannot match entries by
        // identity zeroes it, and a scene streaming in does that at
        // run-dependent frames, so two runs reach the same frame with
        // different seeds and every ray-fed image differs from then on, with
        // no history involved. resetAccumulation() restarts the index (and the
        // motion state, and FSR's history) here, so a capture that begins after
        // this call draws the same sequence in every run.
        impl.resetAccumulation();
        impl.pendingAccumulationReset_ = true;
        // The dynamic acceleration structures are temporal state too: a refit
        // chain's structure and its rebuild cadence depend on how many frames
        // preceded this call. Rebuild them once, from this frame's vertices.
        impl.forceBlasRebuild_ = true;
        // The swaying meshes' last frame: none, so no motion from before.
        impl.resetSwayHistory();
    }

    void VulkanRenderer::cameraCut() {
        auto& impl = *core();
        impl.forEachLiveView([&] { impl.cutViewHistory(impl.view()); });
#if defined(THREEPP_WITH_FSR)
        impl.fsrResetNext_ = true;
#endif
#if defined(THREEPP_WITH_DLSS)
        impl.dlssResetNext_ = true;
        for (auto& v : impl.views_) v->dlss.resetNext = true;// a fisheye's side views have their own
#endif
    }

    double VulkanRenderer::simTime() const {
        return core()->simTimeSec_;
    }

    void VulkanRenderer::setDenoise(bool enabled) {
        core()->denoiseEnabled_ = enabled;
    }

    bool VulkanRenderer::denoise() const {
        return core()->denoiseEnabled_;
    }

    void VulkanRenderer::setBloomIntensity(float intensity) {
        intensity = vulkan::finiteOr(intensity, core()->bloomIntensity_, "setBloomIntensity");
        core()->bloomIntensity_ = intensity < 0.f ? 0.f : intensity;
    }

    float VulkanRenderer::bloomIntensity() const {
        return core()->bloomIntensity_;
    }

    void VulkanRenderer::setFogShadowOpaqueCutouts(bool enabled) {
        pimpl_->fogShadowOpaqueCutouts_ = enabled;
    }

    bool VulkanRenderer::fogShadowOpaqueCutouts() const {
        return pimpl_->fogShadowOpaqueCutouts_;
    }

    void VulkanRenderer::setIndirectOpaqueCutouts(bool enabled) {
        pimpl_->indirectOpaqueCutouts_ = enabled;
    }

    bool VulkanRenderer::indirectOpaqueCutouts() const {
        return pimpl_->indirectOpaqueCutouts_;
    }

    void VulkanRenderer::setDownwash(std::shared_ptr<Downwash> downwash) {
        pimpl_->downwash_ = std::move(downwash);
    }

    std::shared_ptr<Downwash> VulkanRenderer::downwash() const {
        return pimpl_->downwash_;
    }

    void VulkanRenderer::setUnlitFogScatter(bool enabled) {
        pimpl_->unlitFogScatter_ = enabled;
    }

    bool VulkanRenderer::unlitFogScatter() const {
        return pimpl_->unlitFogScatter_;
    }

    void VulkanRenderer::setDeferredAO(bool enabled) {
        pimpl_->deferredAO_ = enabled;
    }

    bool VulkanRenderer::deferredAO() const {
        return pimpl_->deferredAO_;
    }

    void VulkanRenderer::setProbeGI(bool enabled) {
        if (enabled && !pimpl_->ctx->rayQuerySupported()) {
            THREEPP_LOG(vulkan::kLogRenderer, Warn) << "setProbeGI(true) is ignored: the probe update traces rays, "
                                                       "and this device has no ray query";
            return;
        }
        if (pimpl_->probeGIEnabled_ == enabled) return;
        pimpl_->probeGIEnabled_ = enabled;
        // Force a re-fit + SH clear on (re-)enable so a scene swap while the
        // feature was off can't leave the grid over stale bounds.
        if (enabled) {
            pimpl_->probeGridDirty_      = true;
            pimpl_->probeFitStillValid_ = false;
        }
        // The probe term feeds the accumulated GI channel — toggling shifts
        // its converged mean, so reset accumulation to make the change land
        // immediately (same pattern as setRestirDIEnabled).
        if (pimpl_->sceneBuilt_) pimpl_->resetAccumulation();
    }

    bool VulkanRenderer::probeGI() const {
        return pimpl_->probeGIEnabled_;
    }

    void VulkanRenderer::setProbeCascades(uint32_t count) {
        pimpl_->setProbeCascades(count);
    }

    uint32_t VulkanRenderer::probeCascades() const {
        return pimpl_->probeGI_ ? pimpl_->probeGI_->cascadesWanted() : 0u;
    }

    void VulkanRenderer::setGbufferMsaa(uint32_t samples) {
        pimpl_->setGbufferMsaa(samples);
    }

    uint32_t VulkanRenderer::gbufferMsaa() const {
        return pimpl_->gbufferMsaa();
    }

    void VulkanRenderer::setSplatDepthAov(SplatDepthMode mode) {
        pimpl_->setSplatDepthAov(mode);
    }

    void VulkanRenderer::setSplatDepthAov(bool enabled) {
        pimpl_->setSplatDepthAov(enabled ? SplatDepthMode::Expected : SplatDepthMode::Off);
    }

    bool VulkanRenderer::splatDepthAov() const {
        return core()->splatDepthAov();
    }

    VulkanRenderer::SplatDepthMode VulkanRenderer::splatDepthAovMode() const {
        return core()->splatDepthAovMode();
    }

    void VulkanRenderer::setSplatDebugChecksum(bool enabled) {
        core()->splatChecksum_ = enabled;
    }

    bool VulkanRenderer::splatDebugChecksum(std::uint64_t out[4]) const {
        out[0] = out[1] = out[2] = out[3] = 0;
        if (!core()->splat_) return false;
        core()->splat_->readDebug(out);
        return out[3] != 0;
    }

    std::size_t VulkanRenderer::splatResidentClouds() const {
        return core()->splat_ ? core()->splat_->residentCount() : 0;
    }

    std::size_t VulkanRenderer::splatScratchSplats() const {
        return core()->splat_ ? core()->splat_->scratchSplats() : 0;
    }

    std::uint64_t VulkanRenderer::splatVolumeBytes() const {
        return core()->splat_ ? core()->splat_->volumeBytes() : 0;
    }

    std::uint64_t VulkanRenderer::gpuAllocatedBytes() const {
        return core()->ctx ? core()->vmaAllocatedBytes() : 0;
    }

    std::uint64_t VulkanRenderer::gpuReservedBytes() const {
        return core()->ctx ? core()->vmaReservedBytes() : 0;
    }

    void VulkanRenderer::dumpMemoryStats(const std::string& tag) const {
        core()->dumpMemoryStats(tag.c_str());
    }

    void VulkanRenderer::transientImageBytes(std::uint64_t& shared, std::uint64_t& unshared) const {
        shared = unshared = 0;
        for (const auto* pool : {core()->transientPool_.get(), core()->gbufMsPool_.get()}) {
            if (!pool) continue;
            shared += pool->reservedBytes();
            unshared += pool->requestedBytes();
        }
    }

    std::uint32_t VulkanRenderer::renderGraphDiagnosticCount() const {
        return core()->rgDiagnosticCount_;
    }

    std::vector<std::string> VulkanRenderer::renderGraphDiagnostics() const {
        return core()->rgDiagnostics_;
    }

    std::uint64_t VulkanRenderer::splatVolumeGeneration() const {
        return core()->splat_ ? core()->splat_->volumeGeneration() : 0;
    }

    void VulkanRenderer::splatVolumeHash(std::uint64_t out[3]) const {
        out[0] = out[1] = out[2] = 0;
        if (core()->splat_) core()->splat_->readVolumeHash(out);
    }

    void VulkanRenderer::setGpuInstanceExpansion(bool enabled) {
        core()->gpuInstanceExpand_ = enabled;
    }

    bool VulkanRenderer::gpuInstanceExpansion() const {
        return core()->gpuInstanceExpand_;
    }

    bool VulkanRenderer::instanceExpandCheck(InstanceExpandCheck& out) {
        out = {};
        return core()->verifyInstanceExpansion(out);
    }

    void VulkanRenderer::setGpuDrawGeneration(bool enabled) {
        if (core()->gpuDrawGen_ == enabled) return;
        core()->gpuDrawGen_ = enabled;
        ++core()->drawInputsVersion_;// no slot's cached records are this mode's
    }

    bool VulkanRenderer::gpuDrawGeneration() const {
        return core()->gpuDrawGen_;
    }

    void VulkanRenderer::setGpuDrawGenerationCheck(bool keep) {
        if (core()->gpuDrawGenCheck_ == keep) return;
        core()->gpuDrawGenCheck_ = keep;
        core()->drawGenExpected_.clear();
        ++core()->drawInputsVersion_;// the next build collects the reference
    }

    bool VulkanRenderer::drawGenCheck(DrawGenCheck& out) {
        out = {};
        return core()->verifyDrawGen(out);
    }

    void VulkanRenderer::setGpuTlasInstances(bool enabled) {
        if (core()->gpuTlasGen_ == enabled) return;
        core()->gpuTlasGen_ = enabled;
        ++core()->drawInputsVersion_;
    }

    bool VulkanRenderer::gpuTlasInstances() const {
        return core()->gpuTlasGen_;
    }

    bool VulkanRenderer::tlasGenCheck(TlasGenCheck& out) {
        out = {};
        return core()->verifyTlasGen(out);
    }

    bool VulkanRenderer::instanceSwayCheck(InstanceSwayCheck& out) {
        out = {};
        return core()->verifyInstanceSway(out);
    }

    void VulkanRenderer::setBloomThreshold(float threshold) {
        threshold = vulkan::finiteOr(threshold, core()->bloomThreshold_, "setBloomThreshold");
        core()->bloomThreshold_ = threshold < 0.f ? 0.f : threshold;
    }

    float VulkanRenderer::bloomThreshold() const {
        return core()->bloomThreshold_;
    }

    void VulkanRenderer::setBloomClamp(float clampMax) {
        clampMax = vulkan::finiteOr(clampMax, core()->bloomClamp_, "setBloomClamp");
        core()->bloomClamp_ = clampMax < 0.f ? 0.f : clampMax;
    }

    float VulkanRenderer::bloomClamp() const {
        return core()->bloomClamp_;
    }

    void VulkanRenderer::setSharpenStrength(float amount) {
        amount = vulkan::finiteOr(amount, core()->sharpenStrength_, "setSharpenStrength");
        core()->sharpenStrength_ = amount < 0.f ? 0.f : amount;
    }

    float VulkanRenderer::sharpenStrength() const {
        return core()->sharpenStrength_;
    }

    void VulkanRenderer::setMotionBlur(float shutterFraction) {
        auto* c = core();
        const float clamped = std::clamp(vulkan::finiteOr(shutterFraction, c->motionBlurAmount_, "setMotionBlur"), 0.f, 4.f);
        if (c->motionBlurAmount_ == clamped) return;
        c->motionBlurAmount_ = clamped;
    }

    float VulkanRenderer::motionBlur() const {
        return core()->motionBlurAmount_;
    }

    void VulkanRenderer::setPhysicalCamera(bool enabled) {
        core()->physicalCamera_ = enabled;
    }

    bool VulkanRenderer::physicalCamera() const {
        return core()->physicalCamera_;
    }

    void VulkanRenderer::setCameraExposure(float aperture, float shutterSeconds, float iso) {
        aperture       = vulkan::finiteOr(aperture, core()->camAperture_, "setCameraExposure");
        shutterSeconds = vulkan::finiteOr(shutterSeconds, core()->camShutter_, "setCameraExposure");
        iso            = vulkan::finiteOr(iso, core()->camIso_, "setCameraExposure");
        core()->camAperture_ = std::max(aperture, 0.1f);
        core()->camShutter_  = std::max(shutterSeconds, 1e-6f);
        core()->camIso_      = std::max(iso, 1.f);
    }

    VulkanRenderer::CameraExposure VulkanRenderer::cameraExposure() const {
        return {core()->camAperture_, core()->camShutter_, core()->camIso_};
    }

    void VulkanRenderer::setExposureCompensation(float ev) {
        core()->camEvComp_ = std::clamp(vulkan::finiteOr(ev, core()->camEvComp_, "setExposureCompensation"), -20.f, 20.f);
    }

    float VulkanRenderer::exposureCompensation() const {
        return core()->camEvComp_;
    }

    VulkanRenderer::CameraIntrinsics VulkanRenderer::cameraIntrinsics() const {
        auto& impl = *core();
        if (!impl.ctx) return {};
        const VkExtent2D ext = impl.renderExtent();
        // The projection -> pixel mapping, with OpenCV's half-pixel (pixel
        // centres on integers), is intrinsicsFromProjection in
        // cameras/SensorModel.hpp, shared with GLRenderer.
        return intrinsicsFromProjection(impl.primaryView().prepOut.projP0, impl.primaryView().prepOut.projP5, impl.primaryView().prepOut.projP8,
                                        impl.primaryView().prepOut.projP9, ext.width, ext.height);
    }

    // The setters' clamping and finite checks are cameras/SensorModel.hpp's,
    // shared with GLRenderer so both sanitise identically; a value that is not
    // finite is ignored and warned about once per setter.
    void VulkanRenderer::setLensDistortion(const LensDistortion& distortion) {
        auto* c = core();
        bool bad = false;
        c->lens_ = sensormodel::sanitized(distortion, c->lens_, bad);
        if (bad) vulkan::finiteOrWarn(NAN, "setLensDistortion");
    }

    LensDistortion VulkanRenderer::lensDistortion() const {
        return core()->lens_;
    }

    void VulkanRenderer::setLensOverscan(float factor) {
        bool bad = false;
        core()->lensOverscan_ = sensormodel::sanitizedOverscan(factor, core()->lensOverscan_, bad);
        if (bad) vulkan::finiteOrWarn(NAN, "setLensOverscan");
    }

    float VulkanRenderer::lensOverscan() const {
        return core()->lensOverscan_;
    }

    void VulkanRenderer::setSensorNoise(const SensorNoise& requested) {
        auto* c = core();
        bool bad = false;
        const SensorNoise noise = sensormodel::sanitized(requested, c->sensorNoise_, bad);
        if (bad) vulkan::finiteOrWarn(NAN, "setSensorNoise");
        if (sensormodel::restartsNoise(noise, c->sensorNoise_)) c->sensorNoiseFrame_ = 0u;
        c->sensorNoise_ = noise;
    }

    VulkanRenderer::SensorNoise VulkanRenderer::sensorNoise() const {
        return core()->sensorNoise_;
    }

    void VulkanRenderer::resetSensorNoise() {
        core()->sensorNoiseFrame_ = 0u;
    }

    void VulkanRenderer::setVignetting(const Vignetting& requested) {
        auto* c = core();
        bool bad = false;
        c->vignetting_ = sensormodel::sanitized(requested, c->vignetting_, bad);
        if (bad) vulkan::finiteOrWarn(NAN, "setVignetting");
    }

    VulkanRenderer::Vignetting VulkanRenderer::vignetting() const {
        return core()->vignetting_;
    }

    void VulkanRenderer::setChromaticAberration(const ChromaticAberration& requested) {
        auto* c = core();
        bool bad = false;
        c->chromaticAberration_ = sensormodel::sanitized(requested, c->chromaticAberration_, bad);
        if (bad) vulkan::finiteOrWarn(NAN, "setChromaticAberration");
    }

    VulkanRenderer::ChromaticAberration VulkanRenderer::chromaticAberration() const {
        return core()->chromaticAberration_;
    }

    void VulkanRenderer::setLensSoftness(const LensSoftness& requested) {
        auto* c = core();
        bool bad = false;
        c->lensSoftness_ = sensormodel::sanitized(requested, c->lensSoftness_, bad);
        if (bad) vulkan::finiteOrWarn(NAN, "setLensSoftness");
    }

    VulkanRenderer::LensSoftness VulkanRenderer::lensSoftness() const {
        return core()->lensSoftness_;
    }

    void VulkanRenderer::setRollingShutter(const RollingShutter& requested) {
        auto* c = core();
        RollingShutter s = requested;
        s.readout = std::clamp(vulkan::finiteOr(s.readout, c->rollingShutter_.readout, "setRollingShutter"), 0.f, 4.f);
        c->rollingShutter_ = s;
    }

    VulkanRenderer::RollingShutter VulkanRenderer::rollingShutter() const {
        return core()->rollingShutter_;
    }

    void VulkanRenderer::setPhysicalLightUnits(bool enabled) {
        core()->physicalLightUnits_ = enabled;
    }

    bool VulkanRenderer::physicalLightUnits() const {
        return core()->physicalLightUnits_;
    }

    void VulkanRenderer::setDepthOfField(bool enabled) {
        core()->dofEnabled_ = enabled;
    }

    bool VulkanRenderer::depthOfField() const {
        return core()->dofEnabled_;
    }

    void VulkanRenderer::setFocusDistance(float meters) {
        meters = vulkan::finiteOr(meters, core()->focusDistance_, "setFocusDistance");
        core()->focusDistance_ = std::max(meters, 0.01f);
    }

    float VulkanRenderer::focusDistance() const {
        return core()->focusDistance_;
    }

    void VulkanRenderer::setOcclusionCulling(bool enabled) {
        auto* c = core();
        if (c->occlusionCullingEnabled_ == enabled) return;
        c->occlusionCullingEnabled_ = enabled;
        c->occlActiveThisFrame_ = false;// next buildIndirectDrawData re-evaluates
        // The farthest pyramid's image is allocated lazily by the next
        // frame's ensureHybridResources (which inherits the resize/MSAA
        // idle-wait guarantees), so enabling mid-run engages one frame later.
    }

    bool VulkanRenderer::occlusionCulling() const {
        return core()->occlusionCullingEnabled_;
    }

    void VulkanRenderer::setWhiteBalance(float temperatureK, float tint) {
        temperatureK = vulkan::finiteOr(temperatureK, core()->wbTemperatureK_, "setWhiteBalance");
        tint         = vulkan::finiteOr(tint, core()->wbTint_, "setWhiteBalance");
        core()->wbTemperatureK_ = temperatureK;
        core()->wbTint_ = tint;
        if (core()->primaryView().post_) core()->primaryView().post_->setWhiteBalance(temperatureK, tint);
    }

    std::pair<float, float> VulkanRenderer::whiteBalance() const {
        return {core()->wbTemperatureK_, core()->wbTint_};
    }

    void VulkanRenderer::setColorGrade(const ColorGrade& grade) {
        if (!core()->primaryView().post_) return;
        // The grade is baked into a lookup table at once and kept nowhere else: a member that is not finite
        // takes its identity value.
        const char* const who = "setColorGrade";
        const Vector3 lift  = vulkan::finiteOr(grade.lift, Vector3(0.f, 0.f, 0.f), who);
        const Vector3 gamma = vulkan::finiteOr(grade.gamma, Vector3(1.f, 1.f, 1.f), who);
        const Vector3 gain  = vulkan::finiteOr(grade.gain, Vector3(1.f, 1.f, 1.f), who);
        vulkan::PostComposite::ColorGrade g;
        g.lift[0]  = lift.x;  g.lift[1]  = lift.y;  g.lift[2]  = lift.z;
        g.gamma[0] = gamma.x; g.gamma[1] = gamma.y; g.gamma[2] = gamma.z;
        g.gain[0]  = gain.x;  g.gain[1]  = gain.y;  g.gain[2]  = gain.z;
        g.saturation = vulkan::finiteOr(grade.saturation, 1.f, who);
        g.contrast   = vulkan::finiteOr(grade.contrast, 1.f, who);
        core()->primaryView().post_->setColorGrade(g);
    }

    void VulkanRenderer::setFireflyClamp(float cap) {
        cap = vulkan::finiteOr(cap, core()->fireflyClamp_, "setFireflyClamp");
        core()->fireflyClamp_ = (cap <= 0.0f) ? 1e30f : cap;
    }

    float VulkanRenderer::fireflyClamp() const {
        const float v = core()->fireflyClamp_;
        return (v > 1e20f) ? 0.0f : v;
    }

    void VulkanRenderer::setSunAngularRadius(float degrees) {
        degrees = vulkan::finiteOr(degrees, core()->sunAngularRadiusDeg_, "setSunAngularRadius");
        core()->sunAngularRadiusDeg_ = std::max(0.f, degrees);
    }

    float VulkanRenderer::sunAngularRadius() const {
        return core()->sunAngularRadiusDeg_;
    }

    VulkanRenderer::SoftBodyInteropHandle
    VulkanRenderer::enableSoftBodyInterop(const Mesh& mesh, std::function<void()> deviceCopy) {
        return core()->enableSoftBodyInterop(mesh, std::move(deviceCopy));
    }

    VulkanRenderer::ParticleFieldInteropHandle
    VulkanRenderer::enableParticleFieldInterop(ParticleField& field,
                                               std::function<void()> deviceCopy) {
        return core()->enableParticleFieldInterop(field, std::move(deviceCopy));
    }

    VulkanRenderer::VertexInteropHandle
    VulkanRenderer::enableVertexInterop(const Mesh& mesh, std::function<void()> deviceCopy,
                                        bool validate, bool stableCorrespondence) {
        return core()->enableVertexInterop(mesh, std::move(deviceCopy), validate,
                                           stableCorrespondence);
    }

    void VulkanRenderer::disableVertexInterop(const Mesh& mesh) {
        core()->disableVertexInterop(mesh);
    }

    void VulkanRenderer::setStableCorrespondence(const Mesh& mesh, bool stable) {
        core()->setStableCorrespondence(mesh, stable);
    }

    std::vector<VulkanRenderer::FrameInteropExport>
    VulkanRenderer::enableFrameInterop(uint32_t viewHandle,
                                       const std::vector<FrameChannel>& channels) {
        // Arming again frees the old buffers (see disableFrameInterop).
        if (core()->frameInteropActive(viewHandle)) finishOpenFrameForReadback(*core());
        return core()->enableFrameInterop(viewHandle, channels);
    }

    void VulkanRenderer::disableFrameInterop(uint32_t viewHandle) {
        // An open frame has recorded copies into the buffers this frees. Freed
        // under it, its command buffer is invalid and the submit loses the device.
        if (core()->frameInteropActive(viewHandle)) finishOpenFrameForReadback(*core());
        core()->disableFrameInterop(viewHandle);
    }

    bool VulkanRenderer::frameInteropActive(uint32_t viewHandle) const {
        return core()->frameInteropActive(viewHandle);
    }

    bool VulkanRenderer::syncFrameInterop() {
        // The copies are in the frame render() recorded: submit it before waiting.
        if (!core()->frameInterops_.empty()) finishOpenFrameForReadback(*core());
        return core()->syncFrameInterop();
    }

    void VulkanRenderer::setDeferredVolumetrics(float density, float anisotropy) {
        density     = vulkan::finiteOr(density, pimpl_->deferredVolDensity_, "setDeferredVolumetrics");
        anisotropy  = vulkan::finiteOr(anisotropy, pimpl_->deferredVolAniso_, "setDeferredVolumetrics");
        pimpl_->deferredVolDensity_ = std::max(density, 0.f);
        pimpl_->deferredVolAniso_   = std::clamp(anisotropy, -0.95f, 0.95f);
    }

    std::pair<float, float> VulkanRenderer::deferredVolumetrics() const {
        return {pimpl_->deferredVolDensity_, pimpl_->deferredVolAniso_};
    }

    void VulkanRenderer::setClouds(const std::optional<CloudSettings>& settings) {
        if (settings) {
            // A member that is not finite keeps the value the clouds have (the defaults before they were set).
            const char* const who = "setClouds";
            const float coverage = std::clamp(vulkan::finiteOr(settings->coverage, pimpl_->cloudCoverage_, who), 0.f, 1.f);
            const float density  = std::max(vulkan::finiteOr(settings->density, pimpl_->cloudDensity_, who), 0.f);
            const float bottomY  = vulkan::finiteOr(settings->bottomY, pimpl_->cloudBottomY_, who);
            const float topY     = std::max(vulkan::finiteOr(settings->topY, pimpl_->cloudTopY_, who), bottomY + 1.f);
            const float evolve   = std::max(vulkan::finiteOr(settings->evolveSpeed, pimpl_->cloudEvolveSpeed_, who), 0.f);
            const Vector3 wind   = vulkan::finiteOr(settings->wind,
                                                   Vector3(pimpl_->cloudWind_[0], pimpl_->cloudWind_[1], pimpl_->cloudWind_[2]), who);
            // History epoch: bump ONLY on enable or a material change — the
            // cloud march drops its temporal history at an epoch boundary
            // (first-enable undefined contents, reconfigured decks must not
            // ghost the old pattern for ~24 frames). Demos re-set identical
            // values every frame; an unconditional bump would permanently
            // kill the temporal accumulation.
            // Wind is NOT an epoch trigger: it only changes the drift RATE —
            // the pattern moves continuously and the motion-shortened EMA
            // tracks it (and demos tie wind to a live slider).
            const bool changed = !pimpl_->cloudsEnabled_
                              || coverage != pimpl_->cloudCoverage_
                              || density  != pimpl_->cloudDensity_
                              || bottomY  != pimpl_->cloudBottomY_
                              || topY     != pimpl_->cloudTopY_
                              || evolve   != pimpl_->cloudEvolveSpeed_;
            if (changed) pimpl_->cloudEpoch_ = (pimpl_->cloudEpoch_ + 1) & 1023;
            pimpl_->cloudsEnabled_    = true;
            pimpl_->cloudCoverage_    = coverage;
            pimpl_->cloudDensity_     = density;
            pimpl_->cloudBottomY_     = bottomY;
            pimpl_->cloudTopY_        = topY;
            pimpl_->cloudEvolveSpeed_ = evolve;
            pimpl_->cloudWind_[0]     = wind.x;
            pimpl_->cloudWind_[1]     = wind.y;
            pimpl_->cloudWind_[2]     = wind.z;
        } else {
            pimpl_->cloudsEnabled_ = false;
        }
    }

    std::optional<VulkanRenderer::CloudSettings> VulkanRenderer::clouds() const {
        if (!pimpl_->cloudsEnabled_) return std::nullopt;
        CloudSettings s;
        s.coverage    = pimpl_->cloudCoverage_;
        s.density     = pimpl_->cloudDensity_;
        s.bottomY     = pimpl_->cloudBottomY_;
        s.topY        = pimpl_->cloudTopY_;
        s.evolveSpeed = pimpl_->cloudEvolveSpeed_;
        s.wind        = Vector3(pimpl_->cloudWind_[0], pimpl_->cloudWind_[1], pimpl_->cloudWind_[2]);
        return s;
    }

    void VulkanRenderer::setHeightFog(const std::optional<HeightFogSettings>& settings) {
        if (settings) {
            // A member that is not finite keeps the value the fog has (the defaults before it was set).
            const char* const who = "setHeightFog";
            pimpl_->heightFogEnabled_     = true;
            pimpl_->heightFogDensity_     = std::max(vulkan::finiteOr(settings->density, pimpl_->heightFogDensity_, who), 0.f);
            pimpl_->heightFogBaseY_       = vulkan::finiteOr(settings->baseY, pimpl_->heightFogBaseY_, who);
            pimpl_->heightFogFalloff_     = std::max(vulkan::finiteOr(settings->falloff, pimpl_->heightFogFalloff_, who), 1.f);
            pimpl_->heightFogNoiseAmount_ = std::clamp(vulkan::finiteOr(settings->noiseAmount, pimpl_->heightFogNoiseAmount_, who), 0.f, 1.f);
            pimpl_->heightFogTopNoise_      = std::max(vulkan::finiteOr(settings->topNoise, pimpl_->heightFogTopNoise_, who), 0.f);
            pimpl_->heightFogTopNoiseScale_ = std::max(vulkan::finiteOr(settings->topNoiseScale, pimpl_->heightFogTopNoiseScale_, who), 1.f);
            pimpl_->heightFogTopNoiseSpeed_ = vulkan::finiteOr(settings->topNoiseSpeed, pimpl_->heightFogTopNoiseSpeed_, who);
        } else {
            pimpl_->heightFogEnabled_ = false;
        }
    }

    std::optional<VulkanRenderer::HeightFogSettings> VulkanRenderer::heightFog() const {
        if (!pimpl_->heightFogEnabled_) return std::nullopt;
        HeightFogSettings s;
        s.density     = pimpl_->heightFogDensity_;
        s.baseY       = pimpl_->heightFogBaseY_;
        s.falloff     = pimpl_->heightFogFalloff_;
        s.noiseAmount = pimpl_->heightFogNoiseAmount_;
        s.topNoise      = pimpl_->heightFogTopNoise_;
        s.topNoiseScale = pimpl_->heightFogTopNoiseScale_;
        s.topNoiseSpeed = pimpl_->heightFogTopNoiseSpeed_;
        return s;
    }

    void VulkanRenderer::setDeferredStarfield(float intensity) {
        intensity = vulkan::finiteOr(intensity, pimpl_->deferredStarIntensity_, "setDeferredStarfield");
        pimpl_->deferredStarIntensity_ = std::max(intensity, 0.f);
    }

    float VulkanRenderer::deferredStarfield() const {
        return pimpl_->deferredStarIntensity_;
    }

    void VulkanRenderer::setShadowMode(ShadowMode mode) {
        if (mode == ShadowMode::RayTraced && !rayTracingSupported()) {
            THREEPP_LOG_ONCE(vulkan::kLogShadow, Warn)
                    << "shadow mode RayTraced needs ray tracing, which this device lacks; shadow maps are used instead";
        }
        pimpl_->shadowModeReq_     = mode;
        pimpl_->shadowModeFromApi_ = true;
    }

    VulkanRenderer::ShadowMode VulkanRenderer::shadowMode() const {
        return pimpl_->shadowModeReq_;
    }

    VulkanRenderer::ShadowMode VulkanRenderer::activeShadowMode() const {
        return pimpl_->activeShadowMode();
    }

    void VulkanRenderer::setFastMode(bool enabled) {
        if (enabled && !rayTracingSupported()) {
            THREEPP_LOG_ONCE(vulkan::kLogRenderer, Info)
                    << "setFastMode(true) changes nothing: this device traces no rays, so its frames have none to save";
        }
        pimpl_->fastModeRequested_ = enabled;// taken up by the next frame (applyFastMode)
    }

    bool VulkanRenderer::fastMode() const {
        return pimpl_->fastModeRequested_;
    }

    bool VulkanRenderer::fastModeActive() const {
        return pimpl_->fastMode_;
    }

    void VulkanRenderer::setShadowDistance(float metres) {
        metres = vulkan::finiteOr(metres, pimpl_->shadowDistance_, "setShadowDistance");
        pimpl_->shadowDistance_ = std::max(metres, 0.f);
    }

    float VulkanRenderer::shadowDistance() const {
        return pimpl_->shadowDistance_;
    }

    void VulkanRenderer::setShadowCascades(uint32_t n) {
        pimpl_->shadowCascades_ = std::clamp(n, 1u, static_cast<uint32_t>(kMaxShadowCascades));
    }

    uint32_t VulkanRenderer::shadowCascades() const {
        return pimpl_->shadowCascades_;
    }

    void VulkanRenderer::setShadowCacheStaleFrames(uint32_t frames) {
        pimpl_->shadowCacheStaleFrames_ = frames;
    }

    uint32_t VulkanRenderer::shadowCacheStaleFrames() const {
        return pimpl_->shadowCacheStaleFrames_;
    }

    void VulkanRenderer::setDisplacementDetail(float pixelEdge, float minEdge) {
        pixelEdge = std::max(vulkan::finiteOr(pixelEdge, pimpl_->dispPixelEdge_, "setDisplacementDetail"), 0.f);
        minEdge   = std::max(vulkan::finiteOr(minEdge, pimpl_->dispMinEdge_, "setDisplacementDetail"), 1e-4f);
        if (pixelEdge == pimpl_->dispPixelEdge_ && minEdge == pimpl_->dispMinEdge_) return;
        pimpl_->dispPixelEdge_ = pixelEdge;
        pimpl_->dispMinEdge_   = minEdge;
        ++pimpl_->dispRefineEpoch_;
        pimpl_->dispEpochPending_ = true;
    }

    float VulkanRenderer::displacementPixelEdge() const {
        return pimpl_->dispPixelEdge_;
    }

    float VulkanRenderer::displacementMinEdge() const {
        return pimpl_->dispMinEdge_;
    }

    void VulkanRenderer::setDisplacementFrustumLimit(bool enabled) {
        if (enabled == pimpl_->dispFrustum_) return;
        pimpl_->dispFrustum_ = enabled;
        ++pimpl_->dispRefineEpoch_;
        pimpl_->dispEpochPending_ = true;
    }

    bool VulkanRenderer::displacementFrustumLimit() const {
        return pimpl_->dispFrustum_;
    }

    void VulkanRenderer::refineDisplacement() {
        pimpl_->dispFocusPending_ = true;
        ++pimpl_->dispRefineEpoch_;
        pimpl_->dispEpochPending_ = true;
    }

    void VulkanRenderer::setShadowedLamps(uint32_t spots, uint32_t points) {
        pimpl_->shadowedSpots_  = std::min(spots, static_cast<uint32_t>(kMaxShadowSpots));
        pimpl_->shadowedPoints_ = std::min(points, static_cast<uint32_t>(kMaxShadowPoints));
    }

    uint32_t VulkanRenderer::shadowedSpots() const {
        return pimpl_->shadowedSpots_;
    }

    uint32_t VulkanRenderer::shadowedPoints() const {
        return pimpl_->shadowedPoints_;
    }

    void VulkanRenderer::setEnvSunPolicy(EnvSunPolicy policy) {
        if (pimpl_->envSunPolicy_ == policy) return;
        const bool wasOff = pimpl_->envSunPolicy_ == EnvSunPolicy::Off;
        const bool isOff  = policy == EnvSunPolicy::Off;
        pimpl_->envSunPolicy_ = policy;
        // Auto↔Always only changes the INJECTION, which updateLightsUbo
        // re-evaluates every frame (its UBO hash change resets accumulation).
        // Off transitions change the PMREM content, so force the env re-upload
        // path (refreshEnvTextureFromScene early-outs on a matching texture id)
        // so the mips are rebuilt with/without the sun.
        if (wasOff != isOff) {
            pimpl_->envTextureIdUploaded = 0xFFFFFFFFu;
            pimpl_->envSun_ = {};
            pimpl_->skyBakedValid_ = false;// a Sky's mips are re-baked with/without its disc
        }
    }

    VulkanRenderer::EnvSunPolicy VulkanRenderer::envSunPolicy() const {
        return pimpl_->envSunPolicy_;
    }

    void VulkanRenderer::setEnvSunExtraction(bool enabled) {
        setEnvSunPolicy(enabled ? EnvSunPolicy::Auto : EnvSunPolicy::Off);
    }

    bool VulkanRenderer::envSunExtraction() const {
        return pimpl_->envSunPolicy_ != EnvSunPolicy::Off;
    }

    bool VulkanRenderer::envSunFound() const {
        return pimpl_->envSun_.found;
    }

    // World space, as lit: turned by scene.environmentRotation and scaled by
    // scene.environmentIntensity (as of the last frame), like GLRenderer's.
    Vector3 VulkanRenderer::envSunDirection() const {
        const auto& s = pimpl_->envSun_;
        const auto& k = pimpl_->envKnobs_;
        float d[3] = {s.dir[0], s.dir[1], s.dir[2]};
        if (k.envRotActive) k.envDirToWorld(s.dir, d);
        return {d[0], d[1], d[2]};
    }

    Vector3 VulkanRenderer::envSunColor() const {
        const auto& s = pimpl_->envSun_;
        const float k = pimpl_->envKnobs_.envIntensity;
        return {s.colorE[0] * k, s.colorE[1] * k, s.colorE[2] * k};
    }

    void VulkanRenderer::setAutoExposure(bool enabled) {
        pimpl_->autoExposureEnabled_ = enabled;
    }

    bool VulkanRenderer::autoExposure() const {
        return pimpl_->autoExposureEnabled_;
    }

    void VulkanRenderer::setAutoExposureSpeed(float evPerSecond) {
        evPerSecond = vulkan::finiteOr(evPerSecond, pimpl_->autoExpSpeed_, "setAutoExposureSpeed");
        pimpl_->autoExpSpeed_ = std::max(evPerSecond, 0.01f);
        if (pimpl_->autoExposure_) pimpl_->autoExposure_->adaptSpeed = pimpl_->autoExpSpeed_;
    }

    float VulkanRenderer::autoExposureSpeed() const {
        return pimpl_->autoExpSpeed_;
    }

    void VulkanRenderer::setAutoExposureRange(float minEV, float maxEV) {
        minEV = vulkan::finiteOr(minEV, pimpl_->autoExpMinEV_, "setAutoExposureRange");
        maxEV = vulkan::finiteOr(maxEV, pimpl_->autoExpMaxEV_, "setAutoExposureRange");
        pimpl_->autoExpMinEV_ = minEV;
        pimpl_->autoExpMaxEV_ = maxEV;
        if (pimpl_->autoExposure_) {
            pimpl_->autoExposure_->minEV = minEV;
            pimpl_->autoExposure_->maxEV = maxEV;
        }
    }

    void VulkanRenderer::disableSoftBodyInterop(const Mesh& mesh) {
        core()->disableSoftBodyInterop(mesh);
    }

    void VulkanRenderer::setRestirDIEnabled(bool enabled) {
        if (core()->restirDIEnabled_ == enabled) return;
        core()->restirDIEnabled_ = enabled;
        // ReSTIR is unbiased, so toggling it changes the convergence rate, not
        // the converged mean — on a settled frame the running-mean accumulator
        // would hide the switch entirely. Reset accumulation so the change is
        // actually visible. Gated on sceneBuilt_: before the first render there
        // is nothing accumulated and the gbuf images aren't allocated
        // yet (clearGbufImages would touch null handles).
        if (core()->sceneBuilt_) core()->resetAccumulation();
    }

    bool VulkanRenderer::restirDIEnabled() const {
        return core()->restirDIEnabled_;
    }

    void VulkanRenderer::setStochasticTilingIntegerHash(bool enabled) {
        core()->stochasticTilingIntegerHash_ = enabled;
    }

    bool VulkanRenderer::stochasticTilingIntegerHash() const {
        return core()->stochasticTilingIntegerHash_;
    }

    void VulkanRenderer::setOverlayColorGrade(bool enabled) {
        core()->overlayColorGrade_ = enabled;
    }

    bool VulkanRenderer::overlayColorGrade() const {
        return core()->overlayColorGrade_;
    }

    void VulkanRenderer::setOverlayDepthFromGbuffer(bool enabled) {
        core()->overlayDepthFromGbuffer_ = enabled;
    }

    bool VulkanRenderer::overlayDepthFromGbuffer() const {
        return core()->overlayDepthFromGbuffer_;
    }

    void VulkanRenderer::setCutoutRayDistance(float metres) {
        metres = vulkan::finiteOr(metres, core()->cutoutRayDistance_, "setCutoutRayDistance");
        core()->cutoutRayDistance_ = std::max(0.f, metres);
    }

    float VulkanRenderer::cutoutRayDistance() const {
        return core()->cutoutRayDistance_;
    }

    void VulkanRenderer::setCutoutRayCap(unsigned int texels, float fromDistance) {
        core()->cutoutRayCap_     = std::min(texels, 15u);
        core()->cutoutRayCapFrom_ = std::clamp(vulkan::finiteOr(fromDistance, core()->cutoutRayCapFrom_, "setCutoutRayCap"),
                                               0.f, 1020.f);
    }

    float VulkanRenderer::cutoutRayCapFrom() const {
        return core()->cutoutRayCapFrom_;
    }

    unsigned int VulkanRenderer::cutoutRayCap() const {
        return core()->cutoutRayCap_;
    }

    void VulkanRenderer::setSunSoftDistance(float metres) {
        metres = vulkan::finiteOr(metres, core()->sunSoftDistance_, "setSunSoftDistance");
        core()->sunSoftDistance_ = std::max(0.f, metres);
    }

    float VulkanRenderer::sunSoftDistance() const {
        return core()->sunSoftDistance_;
    }

    void VulkanRenderer::setFogMarchSteps(unsigned int steps) {
        core()->fogMarchSteps_ = std::clamp(steps, 1u, 64u);
    }

    unsigned int VulkanRenderer::fogMarchSteps() const {
        return core()->fogMarchSteps_;
    }

    void VulkanRenderer::setFogMarchHalfRes(bool on) {
        core()->fogMarchHalfRes_ = on;
    }

    bool VulkanRenderer::fogMarchHalfRes() const {
        return core()->fogMarchHalfRes_;
    }

    void VulkanRenderer::setFogMarchRtRange(float metres) {
        metres = vulkan::finiteOr(metres, core()->fogMarchRtRange_, "setFogMarchRtRange");
        core()->fogMarchRtRange_ = std::max(0.f, metres);
    }

    float VulkanRenderer::fogMarchRtRange() const {
        return core()->fogMarchRtRange_;
    }

    void VulkanRenderer::setCountRays(bool on) {
        core()->countRays_ = on;
    }

    bool VulkanRenderer::countRays() const {
        return core()->countRays_;
    }

    VulkanRenderer::DynamicGeomStats VulkanRenderer::dynamicGeomStats() const {
        return core()->dynGeomStats_;
    }

    VulkanRenderer::TlasStats VulkanRenderer::tlasStats() const {
        auto stats = core()->tlasStats_;
        uint32_t inUse = 0;
        for (const auto& t : core()->materialTextures)
            if (t.view) ++inUse;
        stats.textureSlotsInUse = inUse;
        stats.spriteTextures = static_cast<uint32_t>(core()->particleTexCache_.size());
        stats.screenSpriteAtlases = core()->overlayPass_ ? core()->overlayPass_->spriteAtlasCount() : 0u;
        stats.slotCapacity = core()->slotCapacity_;
        for (const auto& sp : core()->entrySpans_) {
            const auto& e0 = core()->lastVisibleEntries_[sp.first];
            if (!e0.isOverlay && !e0.isParticle) stats.entries += sp.count;
        }
        stats.movingEntries = core()->stickyActiveCount_;
        return stats;
    }

    bool VulkanRenderer::admitted(const Object3D& mesh) const {
        // One span per mesh. A streamer asks about every pending mesh every
        // frame (the pine forest: a hundred or more against ~13k spans), so the
        // spans are indexed by mesh id, the index rebuilt only after the span
        // list was laid out anew; admitPending is read live (the landings
        // between do not move a span).
        auto* c = core();
        if (c->admitIndexVersion_ != c->spansVersion_) {
            c->admitIndex_.clear();
            c->admitIndex_.reserve(c->entrySpans_.size());
            for (uint32_t s = 0; s < c->entrySpans_.size(); ++s) {
                const auto& sp = c->entrySpans_[s];
                if (!sp.isFree) c->admitIndex_.emplace(sp.meshId, s);
            }
            c->admitIndexVersion_ = c->spansVersion_;
        }
        const auto landed = [c](const Object3D& m) {
            const auto it = c->admitIndex_.find(m.id);
            if (it == c->admitIndex_.end() || it->second >= c->entrySpans_.size()) return false;
            const auto& sp = c->entrySpans_[it->second];
            return !sp.isFree && sp.meshId == m.id && !sp.admitPending;
        };
        // A mesh with several materials: every part it is drawn by.
        if (const auto* parts = c->materialParts_.find(mesh))
            return !parts->empty() && std::all_of(parts->begin(), parts->end(), [&](const Object3D* p) { return landed(*p); });
        return landed(mesh);
    }

    void VulkanRenderer::reserveEntrySlots(uint32_t entries) {
        // Taken by the next scene build (the first lays the pool out at it,
        // a slot edit grows it there): never mid-frame. The pool sizes the
        // TLAS, so no more than its instance limit (the spec's floor, 2^24,
        // where the device has no ray tracing to ask).
        uint32_t limit = 1u << 24;
        auto* ctx = core()->ctx.get();
        if (ctx->rayQuerySupported()) {
            VkPhysicalDeviceAccelerationStructurePropertiesKHR as{};
            as.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &as;
            vkGetPhysicalDeviceProperties2(ctx->physicalDevice(), &p2);
            if (as.maxInstanceCount > 0u && as.maxInstanceCount < (1ull << 32))
                limit = static_cast<uint32_t>(as.maxInstanceCount);
        }
        core()->reservedSlots_ = std::max(core()->reservedSlots_, std::min(entries, limit));
    }

    VulkanRenderer::FrameTimings VulkanRenderer::lastFrameTimings() const {
        auto t = core()->gpuTimings_->timings();
        static_assert(std::tuple_size_v<decltype(t.rays)> == kRayCatCount, "FrameTimings::rays drift");
        std::copy_n(core()->lastRayCounts_.begin(), kRayCatCount, t.rays.begin());
        t.shadowAlphaTests = core()->lastRayCounts_[kRayCountAlphaTests];
        return t;
    }

    void VulkanRenderer::scanLidar(const std::vector<LidarBeam>& beams,
                                   std::vector<LidarReturn>& results,
                                   const LidarParams& params,
                                   std::vector<LidarReturn>* cleanResults) {
        core()->scanLidar(beams, results, params, cleanResults);
    }

    int VulkanRenderer::scanLidarBegin(const std::vector<LidarBeam>& beams,
                                       const LidarParams& params) {
        return core()->scanLidarBegin(beams, params);
    }

    bool VulkanRenderer::scanLidarReady(int handle) const {
        return core()->scanLidarReady(handle);
    }

    bool VulkanRenderer::scanLidarOutstanding(int handle) const {
        return core()->scanLidarOutstanding(handle);
    }

    bool VulkanRenderer::scanLidarCollect(int handle, std::vector<LidarReturn>& results,
                                          std::vector<LidarReturn>* cleanResults) {
        return core()->scanLidarCollect(handle, results, cleanResults);
    }

    void VulkanRenderer::pathTraceBegin(const PathTraceParams& params) {
        auto* pt = core()->pathTracer_.get();
        if (!pt || !pt->available())
            throw std::runtime_error("VulkanRenderer::pathTraceBegin: the device has no ray query support");
        vulkan::PathTracer::Params p;
        p.samplesPerFrame = params.samplesPerFrame;
        p.maxBounces      = params.maxBounces;
        // A session keeps no setting to fall back to: a value that is not finite takes the default (off).
        p.fireflyClamp    = vulkan::finiteOr(params.fireflyClamp, 0.f, "pathTraceBegin");
        p.width           = params.width;
        p.height          = params.height;
        p.domePort        = vulkan::finiteOr(params.domePort, 0.f, "pathTraceBegin");
        pt->begin(p);
    }

    void VulkanRenderer::pathTraceStop() {
        if (auto* pt = core()->pathTracer_.get()) pt->stop();
    }

    bool VulkanRenderer::pathTraceActive() const {
        const auto* pt = core()->pathTracer_.get();
        return pt && pt->active();
    }

    uint32_t VulkanRenderer::pathTraceSamples() const {
        const auto* pt = core()->pathTracer_.get();
        return pt ? pt->samples() : 0u;
    }

    double VulkanRenderer::pathTraceProgress() const {
        const auto* pt = core()->pathTracer_.get();
        return pt ? pt->progress() : 0.0;
    }

    bool VulkanRenderer::pathTraceRead(std::vector<float>& rgb, int& w, int& h) {
        w = h = 0;
        auto& impl = *core();
        auto* pt   = impl.pathTracer_.get();
        if (!pt || !pt->available() || !impl.ctx) return false;
        // The frame render() left open holds the last pass: submit it
        // (finishOpenFrameForReadback). Every dispatch that wrote the
        // accumulator is then queued behind frames in flight; the read copies
        // after all of them.
        finishOpenFrameForReadback(impl);
        vkDeviceWaitIdle(impl.ctx->device());
        uint32_t uw = 0, uh = 0;
        if (!pt->read(rgb, uw, uh)) return false;
        w = static_cast<int>(uw);
        h = static_cast<int>(uh);
        return true;
    }

    bool VulkanRenderer::pathTraceReadRGB(std::vector<unsigned char>& rgb, int& w, int& h) {
        w = h = 0;
        auto& impl = *core();
        auto* pt   = impl.pathTracer_.get();
        if (!pt || !pt->available() || !impl.ctx) return false;
        finishOpenFrameForReadback(impl);// the open frame holds the last pass
        vkDeviceWaitIdle(impl.ctx->device());
        // The primary view's white balance and colour grade, as its
        // PostComposite applies them to a frame.
        const auto* post = impl.primaryView().post_.get();
        const vulkan::OverlayGradeGpu grade = post ? impl.gradeOf(*post) : vulkan::OverlayGradeGpu{};
        // The exposure the frame tone-maps with: auto exposure's while it is
        // on, the physical camera's (setCameraExposure) while that is, else
        // toneMappingExposure.
        uint32_t uw = 0, uh = 0;
        if (!pt->readRGB(rgb, uw, uh, static_cast<uint32_t>(toneMapping), impl.currentExposure(), grade)) return false;
        w = static_cast<int>(uw);
        h = static_cast<int>(uh);
        return true;
    }

    namespace {
        // Trace until `samples` per pixel are in, or until a frame adds none.
        void pathTraceRun(VulkanRenderer& r, Object3D& scene, Camera& camera, uint32_t samples,
                          const VulkanRenderer::PathTraceParams& params) {
            r.pathTraceBegin(params);
            samples = std::max(1u, samples);
            while (r.pathTraceSamples() < samples) {
                const double before = r.pathTraceProgress();
                r.render(scene, camera);
                if (r.pathTraceProgress() == before) break;// a debug view, or no ray query
            }
        }
    }// namespace

    void VulkanRenderer::pathTraceBegin() {
        pathTraceBegin(PathTraceParams{});
    }

    bool VulkanRenderer::pathTrace(Object3D& scene, Camera& camera, uint32_t samples,
                                   std::vector<float>& rgb, int& w, int& h) {
        return pathTrace(scene, camera, samples, rgb, w, h, PathTraceParams{});
    }

    bool VulkanRenderer::pathTrace(Object3D& scene, Camera& camera, uint32_t samples,
                                   std::vector<float>& rgb, int& w, int& h,
                                   const PathTraceParams& params) {
        pathTraceRun(*this, scene, camera, samples, params);
        const bool ok = pathTraceRead(rgb, w, h);
        pathTraceStop();
        return ok;
    }

    bool VulkanRenderer::pathTraceToFile(Object3D& scene, Camera& camera, const std::filesystem::path& file,
                                         uint32_t samples) {
        return pathTraceToFile(scene, camera, file, samples, PathTraceParams{});
    }

    bool VulkanRenderer::pathTraceToFile(Object3D& scene, Camera& camera, const std::filesystem::path& file,
                                         uint32_t samples, const PathTraceParams& params) {
        auto ext = file.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".bmp") {
            throw std::runtime_error("VulkanRenderer::pathTraceToFile: unsupported format " + ext);
        }
        pathTraceRun(*this, scene, camera, samples, params);
        std::vector<unsigned char> rgb;
        int w = 0, h = 0;
        const bool ok = pathTraceReadRGB(rgb, w, h);
        pathTraceStop();
        if (!ok) return false;
        if (file.has_parent_path() && !std::filesystem::exists(file.parent_path())) {
            std::error_code ec;
            std::filesystem::create_directories(file.parent_path(), ec);
        }
        bool success = false;
        if (ext == ".png") {
            success = stbi_write_png(file.string().c_str(), w, h, 3, rgb.data(), w * 3);
        } else if (ext == ".jpg" || ext == ".jpeg") {
            success = stbi_write_jpg(file.string().c_str(), w, h, 3, rgb.data(), 100);
        } else {
            success = stbi_write_bmp(file.string().c_str(), w, h, 3, rgb.data());
        }
        if (!success) {
            throw std::runtime_error("VulkanRenderer::pathTraceToFile: failed to write " + file.string());
        }
        return true;
    }

    void VulkanRenderer::setOverlayLayer(int channel) {
        core()->overlayLayer_ = (channel < 0 || channel > 31) ? -1 : channel;
    }

    int VulkanRenderer::overlayLayer() const {
        return core()->overlayLayer_;
    }

    void VulkanRenderer::setSensorOnlySurfaces(bool enabled) {
        if (core()->sensorOnlySurfaces_ == enabled) return;
        core()->sensorOnlySurfaces_ = enabled;
        // The opt-in is carried by TLAS instance masks, which only a full
        // expansion rewrites — the snapshot fast path would keep handing the
        // old ones back.
        core()->sceneBuilt_ = false;
    }

    bool VulkanRenderer::sensorOnlySurfaces() const {
        return core()->sensorOnlySurfaces_;
    }

    bool VulkanRenderer::setViewSensorSurfaces(uint32_t handle, bool enabled) {
        return core()->setViewSensorSurfacesImpl(handle, enabled);
    }

    bool VulkanRenderer::viewSensorSurfaces(uint32_t handle) const {
        auto* v = const_cast<Impl*>(core())->findView(handle);
        return v && v->secondary && v->sensorSurfaces;
    }

    bool VulkanRenderer::setViewTaa(uint32_t handle, bool enabled) {
        auto* v = core()->findView(handle);
        if (!v) return false;
        v->taaEnabled = enabled;
        return true;
    }

    bool VulkanRenderer::viewTaa(uint32_t handle) const {
        auto* v = const_cast<Impl*>(core())->findView(handle);
        return v && v->taaEnabled;
    }

    bool VulkanRenderer::setViewSplats(uint32_t handle, bool enabled) {
        return core()->setViewSplatsImpl(handle, enabled);
    }

    bool VulkanRenderer::viewSplats(uint32_t handle) const {
        auto* v = const_cast<Impl*>(core())->findView(handle);
        return v && v->secondary && v->splats;
    }

    void VulkanRenderer::setHybridDebugView(int view) {
        using V = Impl::HybridDebugView;
        switch (view) {
            case 1:  core()->hybridDebugView_ = V::Normal; break;
            case 2:  core()->hybridDebugView_ = V::Motion; break;
            case 3:  core()->hybridDebugView_ = V::Ids;    break;
            case 4:  core()->hybridDebugView_ = V::Albedo; break;
            case 5:  core()->hybridDebugView_ = V::Depth;  break;
            default: core()->hybridDebugView_ = V::Off;    break;
        }
    }

    void VulkanRenderer::setLightingView(LightingView view) {
        core()->lightingView_ = static_cast<uint32_t>(view);
    }

    VulkanRenderer::LightingView VulkanRenderer::lightingView() const {
        return static_cast<LightingView>(core()->lightingView_);
    }

    bool VulkanRenderer::probeGrid(float origin[3], float spacing[3], int dims[3]) const {
        const auto* probes = core()->probeGI_.get();
        if (!probes || !probes->gridFitted()) return false;
        int d[3];
        probes->gridDims(d);
        for (int a = 0; a < 3; ++a) {
            origin[a]  = probes->gridOrigin()[a];
            spacing[a] = probes->gridSpacing()[a];
            dims[a]    = d[a];
        }
        return true;
    }

    int VulkanRenderer::hybridDebugView() const {
        using V = Impl::HybridDebugView;
        switch (core()->hybridDebugView_) {
            case V::Normal: return 1;
            case V::Motion: return 2;
            case V::Ids:    return 3;
            case V::Albedo: return 4;
            case V::Depth:  return 5;
            default:        return 0;
        }
    }

    void VulkanRenderer::setTriangleView(bool enabled) { core()->triangleView_ = enabled; }

    bool VulkanRenderer::triangleView() const { return core()->triangleView_; }

} // namespace threepp
