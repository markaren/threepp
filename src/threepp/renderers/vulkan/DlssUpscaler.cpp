
#include "threepp/renderers/vulkan/DlssUpscaler.hpp"
#include "threepp/renderers/vulkan/VulkanLog.hpp"
#include "threepp/renderers/vulkan/VulkanContext.hpp"
#include "threepp/renderers/vulkan/StartupTiming.hpp"
#include "threepp/renderers/vulkan/shaders/dlss_bias.comp.spv.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <mutex>
#include <unordered_map>

// NOMINMAX/WIN32_LEAN_AND_MEAN keep <windows.h> (needed for the module-dir
// lookup) from polluting the TU.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_helpers.h>// NGX_DLSS_GET_OPTIMAL_SETTINGS
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_helpers_dlssd_vk.h>

namespace threepp::vulkan {

    // Free-function alias for VulkanContext.cpp (which can't include this
    // class's header — see the declaration there).
    std::vector<const char*> dlssRequiredDeviceExtensions() {
        return DlssUpscaler::requiredDeviceExtensions();
    }

    namespace {

        // NGX is initialised once per device and shut down once: Shutdown1
        // releases every feature on the device, so with more than one
        // DlssUpscaler (the primary and a fisheye's side views each own one)
        // the first instance to go would have taken the others' features with
        // it. Each instance holds a reference instead; the first acquire runs
        // the Init, the last release the Shutdown1.
        std::mutex                          gNgxMutex;
        std::unordered_map<VkDevice, int>   gNgxRefs;

        // Stable project identity for NGX (NVSDK_NGX_ENGINE_TYPE_CUSTOM). Any
        // consistent UUID works for an unregistered application; NGX uses it to
        // key driver-side per-app data (model overrides, logs).
        constexpr const char* kNgxProjectId    = "6e7b4a92-31c5-4f8e-9a0d-8f2b1c6d5e43";
        constexpr const char* kNgxEngineVersion = "1.0";

        // Directory of the module containing this code — the .exe for a C++
        // build, or threepp_py.pyd under the Python bindings. NGX searches the
        // process executable's directory for nvngx_dlss.dll by default, which
        // is wrong for the .pyd case; passing this directory as an explicit
        // search path covers both (same trick as FsrUpscaler's DLL load).
        std::wstring moduleDirW() {
            HMODULE self = nullptr;
            if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                    reinterpret_cast<LPCWSTR>(&moduleDirW), &self) ||
                !self) return L".";
            wchar_t path[MAX_PATH];
            const DWORD n = GetModuleFileNameW(self, path, MAX_PATH);
            if (n == 0 || n >= MAX_PATH) return L".";
            std::wstring p(path, n);
            const auto slash = p.find_last_of(L"\\/");
            return slash == std::wstring::npos ? L"." : p.substr(0, slash);
        }

        NVSDK_NGX_Resource_VK wrapView(VkImageView view, VkImage image, VkFormat format,
                                       uint32_t width, uint32_t height,
                                       VkImageAspectFlags aspect, bool readWrite) {
            VkImageSubresourceRange range{};
            range.aspectMask     = aspect;
            range.baseMipLevel   = 0;
            range.levelCount     = 1;
            range.baseArrayLayer = 0;
            range.layerCount     = 1;
            return NVSDK_NGX_Create_ImageView_Resource_VK(view, image, range, format,
                                                          width, height, readWrite);
        }

        // Jitter signs, PER AXIS: (−jx, +jy) — the IMAGE-CONTENT shift in
        // y-DOWN pixel space, the SAME convention FSR takes on this seam.
        // threepp applies the raw Halton (jx, jy) as m02/m12 += 2j/extent in
        // GL y-UP clip space, which shifts content by (−jx, +jy) pixels: the
        // GL-clip → pixel-space conversion is per-axis, NOT a scalar sign, so
        // the old scalar could never be right. The earlier "un-negated
        // (+,+) is 2.3× more stable than negated (−,−)" measurement compared
        // the only two options a scalar allows — BOTH have exactly one axis
        // wrong; the residual mis-anchor was the 8-phase tremble on the DLSS
        // path ("DLSS shakes like the TAA"). Full 2×2 matrix, measured
        // 2026-07-15 (norway_terrain static phase-correlation, max |global
        // shift| px x/y): (+,+) 0.072/0.019 · (+,−) 0.077/0.050 · (−,−)
        // 0.019/0.061 · (−,+) 0.014/0.019 ← only (−,+) passes the < 0.05 px
        // acceptance on both axes. Same seam as the motion vectors, which
        // already y-flip via motionScaleY = -0.5H.
        constexpr float kJitterSignX = -1.f;
        constexpr float kJitterSignY = 1.f;

    }// namespace

    DlssUpscaler::DlssUpscaler(VulkanContext& ctx, uint32_t framesInFlight)
        : ctx_(ctx), framesInFlight_(framesInFlight) {
        reactive_.resize(framesInFlight_);
        reactiveSets_.resize(framesInFlight_);
        createReactivePipeline();
        // See ngxInit_. The path members are written here, before the thread
        // exists, and only read after that.
        modulePathW_       = moduleDirW();
        modulePathPtrs_[0] = modulePathW_.c_str();
        ngxInit_ = std::async(std::launch::async, [this] { return acquireNgx(); });
    }

    DlssUpscaler::~DlssUpscaler() {
        destroy();
        // An Init nothing waited for (no frame was rendered) still holds its
        // reference on NGX once it lands.
        if (ngxInit_.valid() && NVSDK_NGX_SUCCEED(static_cast<NVSDK_NGX_Result>(ngxInit_.get()))) {
            ngxInited_ = true;
        }
        shutdownNgx();
        VkDevice d = ctx_.device();
        if (reactivePipe_)       vkDestroyPipeline(d, reactivePipe_, nullptr);
        if (reactivePipeLayout_) vkDestroyPipelineLayout(d, reactivePipeLayout_, nullptr);
        if (reactiveDsLayout_)   vkDestroyDescriptorSetLayout(d, reactiveDsLayout_, nullptr);
        if (reactivePool_)       vkDestroyDescriptorPool(d, reactivePool_, nullptr);
        if (idsSampler_)         vkDestroySampler(d, idsSampler_, nullptr);
    }

    std::vector<const char*> DlssUpscaler::requiredDeviceExtensions() {
        unsigned int instCount = 0, devCount = 0;
        const char** instExts = nullptr;
        const char** devExts  = nullptr;
        const NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_RequiredExtensions(
                &instCount, const_cast<const char***>(&instExts),
                &devCount, const_cast<const char***>(&devExts));
        std::vector<const char*> out;
        if (NVSDK_NGX_FAILED(r) || !devExts) return out;
        out.reserve(devCount);
        for (unsigned int i = 0; i < devCount; ++i) out.push_back(devExts[i]);
        return out;// pointers into the NGX lib's static tables — stable
    }

    int DlssUpscaler::acquireNgx() {
        NVSDK_NGX_FeatureCommonInfo fci{};
        fci.PathListInfo.Path   = modulePathPtrs_;
        fci.PathListInfo.Length = 1;
        // THREEPP_DLSS_LOG=1: NGX's own verbose log (vulkan.upscale, Info), each
        // line with the time since the previous one (where a slow NGX init goes).
        if (env::flag("THREEPP_DLSS_LOG")) {
            fci.LoggingInfo.LoggingCallback = [](const char* message, NVSDK_NGX_Logging_Level,
                                                 NVSDK_NGX_Feature) {
                static auto last = std::chrono::steady_clock::now();
                const auto now = std::chrono::steady_clock::now();
                THREEPP_LOGF(kLogUpscale, Info, "ngx +%.1f ms: %s", std::chrono::duration<double, std::milli>(now - last).count(),
                            message);
                last = now;
            };
            fci.LoggingInfo.MinimumLoggingLevel      = NVSDK_NGX_LOGGING_LEVEL_VERBOSE;
            fci.LoggingInfo.DisableOtherLoggingSinks = true;
        }

        // The lock is held across the Init: a second DlssUpscaler on the same
        // device (a fisheye's side view) waits here for the first one's Init
        // and then only takes a reference.
        NVSDK_NGX_Result r = NVSDK_NGX_Result_Success;
        std::lock_guard<std::mutex> lock(gNgxMutex);
        int& refs = gNgxRefs[ctx_.device()];
        if (refs == 0) {
            r = NVSDK_NGX_VULKAN_Init_with_ProjectID(
                    kNgxProjectId, NVSDK_NGX_ENGINE_TYPE_CUSTOM, kNgxEngineVersion,
                    modulePathW_.c_str(),// application data path (NGX logs)
                    ctx_.instance(), ctx_.physicalDevice(), ctx_.device(),
                    vkGetInstanceProcAddr, vkGetDeviceProcAddr,
                    &fci, NVSDK_NGX_Version_API);
        }
        if (NVSDK_NGX_SUCCEED(r)) ++refs;
        else if (refs == 0) gNgxRefs.erase(ctx_.device());
        return static_cast<int>(r);
    }

    bool DlssUpscaler::ensureNgx() {
        // ngxInited_ tracks "NGX is initialised and owes us a Shutdown1", so it is
        // set only AFTER a successful Init and cleared by whoever shuts down. It
        // used to be set here, before the Init call, which made every failure path
        // below wrong: an Init failure left it true (so shutdownNgx() later called
        // Shutdown1 on uninitialised NGX), and the capability / parameter failures
        // shut down inline AND left it true (double shutdown). Both are on the
        // non-RTX fallback path, i.e. the common case for a machine without DLSS.
        if (ngxTried_) return params_ != nullptr;
        ngxTried_ = true;

        startupMark("dlss: begin");
        // The Init the constructor started (see ngxInit_): wait for it here.
        const auto r0 = static_cast<NVSDK_NGX_Result>(ngxInit_.get());
        startupMark("dlss: wait for ngx init");
        if (NVSDK_NGX_FAILED(r0)) {
            THREEPP_LOGF(kLogUpscale, Warn, "DLSS: NGX init failed (0x%08x); FSR or TAA upscales instead",
                         static_cast<unsigned>(r0));
            return false;// nothing to shut down
        }
        ngxInited_ = true;

        // Capability check: driver present + DLSS supported on this GPU. The
        // map is kept: the range query in create() is a callback only this one
        // carries, not the map AllocateParameters gives.
        NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_GetCapabilityParameters(&caps_);
        if (NVSDK_NGX_FAILED(r)) caps_ = nullptr;
        // The same map says whether Ray Reconstruction can run: the driver
        // supports it and NGX found nvngx_dlssd.dll on the search path.
        int available = 0;
        int rrAvailable = 0;
        if (caps_) {
            NVSDK_NGX_Parameter_GetI(caps_, NVSDK_NGX_Parameter_SuperSampling_Available, &available);
            NVSDK_NGX_Parameter_GetI(caps_, NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &rrAvailable);
        }
        rrAvailable_ = available && rrAvailable;
        startupMark("dlss: capabilities");
        if (!available) {
            THREEPP_LOGF(kLogUpscale, Warn, "DLSS is not available on this GPU or driver; FSR or TAA upscales instead");
            shutdownNgx();
            return false;
        }

        r = NVSDK_NGX_VULKAN_AllocateParameters(&params_);
        if (NVSDK_NGX_FAILED(r) || !params_) {
            THREEPP_LOGF(kLogUpscale, Warn, "DLSS: parameter allocation failed (0x%08x); FSR or TAA upscales instead",
                         static_cast<unsigned>(r));
            params_ = nullptr;
            shutdownNgx();
            return false;
        }
        return true;
    }

    void DlssUpscaler::shutdownNgx() {
        if (paramsRR_) {
            NVSDK_NGX_VULKAN_DestroyParameters(paramsRR_);
            paramsRR_ = nullptr;
        }
        if (params_) {
            NVSDK_NGX_VULKAN_DestroyParameters(params_);
            params_ = nullptr;
        }
        if (caps_) {
            NVSDK_NGX_VULKAN_DestroyParameters(caps_);
            caps_ = nullptr;
        }
        releaseNgx();
    }

    void DlssUpscaler::releaseNgx() {
        if (!ngxInited_) return;
        ngxInited_ = false;
        std::lock_guard<std::mutex> lock(gNgxMutex);
        const auto it = gNgxRefs.find(ctx_.device());
        if (it == gNgxRefs.end()) return;
        if (--it->second > 0) return;
        gNgxRefs.erase(it);
        NVSDK_NGX_VULKAN_Shutdown1(ctx_.device());
    }

    int DlssUpscaler::qualityFor(uint32_t renderWidth, uint32_t displayWidth) {
        const float ratio = (renderWidth > 0 && displayWidth > 0)
                                    ? static_cast<float>(renderWidth) / static_cast<float>(displayWidth)
                                    : 1.f;
        if (ratio >= 0.99f) return NVSDK_NGX_PerfQuality_Value_DLAA;
        if (ratio >= 0.62f) return NVSDK_NGX_PerfQuality_Value_MaxQuality;
        if (ratio >= 0.55f) return NVSDK_NGX_PerfQuality_Value_Balanced;
        if (ratio >= 0.45f) return NVSDK_NGX_PerfQuality_Value_MaxPerf;
        return NVSDK_NGX_PerfQuality_Value_UltraPerformance;
    }

    bool DlssUpscaler::create(VkCommandBuffer initCb,
                              uint32_t displayWidth, uint32_t displayHeight,
                              uint32_t renderWidth, uint32_t renderHeight) {
        destroy();
        rrBlocked_ = false;// new extents or preset: Ray Reconstruction may try again
        if (displayWidth == 0 || displayHeight == 0) return false;
        if (!ensureNgx()) return false;

        // The quality preset is keyed to the CURRENT upscale ratio.
        const auto quality = static_cast<NVSDK_NGX_PerfQuality_Value>(qualityFor(renderWidth, displayWidth));

        // NGX refuses to evaluate (0xBAD00005) a render extent outside the
        // range its optimal-settings query reports for the preset (DLSS
        // programming guide, 3.2.2). MaxQuality, Balanced and MaxPerf report
        // half the display size up to all of it, DLAA the last percent: the
        // feature is created at the display size and one serves the range.
        // UltraPerformance reports a third of the display and nothing else, so
        // no range reaches below one half. There the feature is created at the
        // render extent itself, a size every preset takes, and again whenever
        // that changes, as Ray Reconstruction's is.
        VkExtent2D minRender{renderWidth, renderHeight};
        VkExtent2D maxRender = minRender;
        unsigned int optimalW = 0, optimalH = 0, minW = 0, minH = 0, maxW = 0, maxH = 0;
        float sharpness = 0.f;
        const NVSDK_NGX_Result range = NGX_DLSS_GET_OPTIMAL_SETTINGS(
                caps_, displayWidth, displayHeight, quality, &optimalW, &optimalH,
                &maxW, &maxH, &minW, &minH, &sharpness);
        if (NVSDK_NGX_SUCCEED(range) && maxW >= displayWidth && maxH >= displayHeight &&
            renderWidth >= minW && renderHeight >= minH) {
            minRender = {minW, minH};
            maxRender = {displayWidth, displayHeight};
        }

        NVSDK_NGX_DLSS_Create_Params cp{};
        cp.Feature.InWidth            = maxRender.width;
        cp.Feature.InHeight           = maxRender.height;
        cp.Feature.InTargetWidth      = displayWidth;
        cp.Feature.InTargetHeight     = displayHeight;
        cp.Feature.InPerfQualityValue = quality;
        // Linear-HDR colour, render-res unjittered motion, reversed-Z depth,
        // auto-exposure (pre-exposure scalar passed per dispatch) — the exact
        // input contract the FSR path already validated on this seam.
        cp.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR |
                                  NVSDK_NGX_DLSS_Feature_Flags_MVLowRes |
                                  NVSDK_NGX_DLSS_Feature_Flags_DepthInverted |
                                  NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;

        const NVSDK_NGX_Result r = NGX_VULKAN_CREATE_DLSS_EXT1(
                ctx_.device(), initCb, 1u, 1u, &feature_, params_, &cp);
        startupMark("dlss: create feature");
        if (NVSDK_NGX_FAILED(r) || !feature_) {
            THREEPP_LOGF(kLogUpscale, Warn, "DLSS: feature creation failed (0x%08x); FSR or TAA upscales instead",
                         static_cast<unsigned>(r));
            feature_ = nullptr;
            return false;
        }
        displayW_  = displayWidth;
        displayH_  = displayHeight;
        quality_   = static_cast<int>(quality);
        minRender_ = minRender;
        maxRender_ = maxRender;
        evalFails_ = 0;// fresh feature — clear any sticky-failure state
        // Bias-mask scratch at the DISPLAY extent — the compute writes only
        // the render sub-region each frame.
        createReactiveImages(displayWidth, displayHeight);
        startupMark("dlss: reactive images");
        THREEPP_LOGF(kLogUpscale, Info, "DLSS upscaler active (%ux%u display, quality mode %d)",
                     displayWidth, displayHeight, static_cast<int>(quality));
        return true;
    }

    void DlssUpscaler::destroy() {
        destroyRayReconstruction();
        if (feature_) {
            NVSDK_NGX_VULKAN_ReleaseFeature(feature_);
            feature_ = nullptr;
        }
        destroyReactiveImages();
        displayW_ = displayH_ = 0;
        quality_ = -1;
        minRender_ = maxRender_ = {};
    }

    bool DlssUpscaler::matches(uint32_t displayWidth, uint32_t displayHeight,
                               uint32_t renderWidth, uint32_t renderHeight) const {
        return feature_ && displayW_ == displayWidth && displayH_ == displayHeight &&
               quality_ == qualityFor(renderWidth, displayWidth) &&
               renderWidth >= minRender_.width && renderWidth <= maxRender_.width &&
               renderHeight >= minRender_.height && renderHeight <= maxRender_.height;
    }

    void DlssUpscaler::recordDispatch(const DispatchInputs& in) {
        if (!feature_ || !params_) return;

        // ── Bias-current-color mask (opt-in) ─────────────────────────────────
        // Generate an R8 mask from the G-buffer IDs flags and hand it to DLSS so
        // deformer/wind-animated surfaces (grass) favor the current frame —
        // their shader displacement isn't in the motion vectors, so history
        // GHOSTS at their edges without this. What has just come into view does
        // so too under Super Resolution (in.prevDepthView). As FsrUpscaler's
        // reactive mask for the first (and with the same per-fif set update
        // safety: this fif's fence was already waited this frame).
        VkImage     maskImg  = VK_NULL_HANDLE;
        VkImageView maskView = VK_NULL_HANDLE;
        if (in.reactive && reactivePipe_ && in.idsView != VK_NULL_HANDLE &&
            in.frame < reactive_.size() && reactive_[in.frame].view != VK_NULL_HANDLE) {
            maskImg  = reactive_[in.frame].image;
            maskView = reactive_[in.frame].view;

            VkDescriptorImageInfo idsI{};
            idsI.sampler     = idsSampler_;
            idsI.imageView   = in.idsView;
            idsI.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkDescriptorImageInfo reI{};
            reI.imageView    = maskView;
            reI.imageLayout  = VK_IMAGE_LAYOUT_GENERAL;
            // Without last frame's depth and motion this frame's stand in, unread.
            const bool uncovered = in.prevDepthView != VK_NULL_HANDLE && in.prevMotionView != VK_NULL_HANDLE && !in.reset;
            VkDescriptorImageInfo moI{idsSampler_, in.motionView, in.motionLayout};
            VkDescriptorImageInfo deI{idsSampler_, uncovered ? in.prevDepthView : in.depthView, in.depthLayout};
            VkDescriptorImageInfo mpI{idsSampler_, uncovered ? in.prevMotionView : in.motionView, in.motionLayout};
            VkWriteDescriptorSet w[5]{};
            w[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[2].dstSet = reactiveSets_[in.frame]; w[2].dstBinding = 2; w[2].descriptorCount = 1;
            w[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[2].pImageInfo = &moI;
            w[3] = w[4] = w[2];
            w[3].dstBinding = 3; w[3].pImageInfo = &deI;
            w[4].dstBinding = 4; w[4].pImageInfo = &mpI;
            w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[0].dstSet = reactiveSets_[in.frame]; w[0].dstBinding = 0; w[0].descriptorCount = 1;
            w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[0].pImageInfo = &idsI;
            w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[1].dstSet = reactiveSets_[in.frame]; w[1].dstBinding = 1; w[1].descriptorCount = 1;
            w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w[1].pImageInfo = &reI;
            vulkan::updateDescriptorSets(ctx_.device(), 5, w, 0, nullptr);

            // Regenerated in full every frame → UNDEFINED old layout (discard).
            broadTransition(in.cmd, maskImg, VK_IMAGE_LAYOUT_UNDEFINED,
                            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT);
            vkCmdBindPipeline(in.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, reactivePipe_);
            vkCmdBindDescriptorSets(in.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    reactivePipeLayout_, 0, 1, &reactiveSets_[in.frame], 0, nullptr);
            struct { uint32_t w, h; float v; uint32_t uncovered; float depthLin[4]; } pcm{
                    in.renderWidth, in.renderHeight, in.reactiveValue, uncovered ? 1u : 0u,
                    {in.depthLin[0], in.depthLin[1], in.depthLin[2], in.depthLin[3]}};
            vkCmdPushConstants(in.cmd, reactivePipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(pcm), &pcm);
            vkCmdDispatch(in.cmd, (in.renderWidth + 7u) / 8u, (in.renderHeight + 7u) / 8u, 1u);
            // Compute write (GENERAL) → DLSS sampled read.
            broadTransition(in.cmd, maskImg, VK_IMAGE_LAYOUT_GENERAL,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
        }

        // Borrow the inputs into NGX's expected sampled-read layout. The output
        // (TAA history slot) already lives in GENERAL — NGX's UAV layout.
        broadTransition(in.cmd, in.colorImage, in.colorLayout,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
        broadTransition(in.cmd, in.depthImage, in.depthLayout,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);
        if (in.motionLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            broadTransition(in.cmd, in.motionImage, in.motionLayout,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
        }
        // Ray Reconstruction replaces the SR evaluate this frame when the
        // caller asks for it and its feature is live and not failing.
        const DispatchInputs::Guide* const guides[4] = {&in.diffuseAlbedo, &in.specularAlbedo,
                                                        &in.normalRough, &in.hitDistance};
        bool rr = in.rayReconstruction && featureRR_ && paramsRR_ && !rayReconstructionFailing();
        for (const auto* gd : guides) rr = rr && gd->view != VK_NULL_HANDLE;
        // The guides rest in GENERAL (the shade's storage writes): borrowed
        // into the sampled-read layout like the colour, handed back below.
        if (rr) {
            for (const auto* gd : guides) {
                broadTransition(in.cmd, gd->image, VK_IMAGE_LAYOUT_GENERAL,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
            }
        }

        NVSDK_NGX_Resource_VK color = wrapView(in.colorView, in.colorImage, in.colorFormat,
                                               in.renderWidth, in.renderHeight,
                                               VK_IMAGE_ASPECT_COLOR_BIT, false);
        NVSDK_NGX_Resource_VK depth = wrapView(in.depthView, in.depthImage, in.depthFormat,
                                               in.renderWidth, in.renderHeight,
                                               VK_IMAGE_ASPECT_DEPTH_BIT, false);
        NVSDK_NGX_Resource_VK motion = wrapView(in.motionView, in.motionImage, in.motionFormat,
                                                in.renderWidth, in.renderHeight,
                                                VK_IMAGE_ASPECT_COLOR_BIT, false);
        NVSDK_NGX_Resource_VK output = wrapView(in.outputView, in.outputImage, in.outputFormat,
                                                in.displayWidth, in.displayHeight,
                                                VK_IMAGE_ASPECT_COLOR_BIT, true);

        NVSDK_NGX_Resource_VK mask;
        if (maskImg != VK_NULL_HANDLE) {
            mask = wrapView(maskView, maskImg, VK_FORMAT_R8_UNORM,
                            in.renderWidth, in.renderHeight,
                            VK_IMAGE_ASPECT_COLOR_BIT, false);
        }
        if (rr) {
            recordRayReconstruction(in, color, depth, motion, output,
                                    maskImg != VK_NULL_HANDLE ? &mask : nullptr);
            // UNDEFINED old layout: the next frame's shade rewrites them whole.
            for (const auto* gd : guides) {
                broadTransition(in.cmd, gd->image, VK_IMAGE_LAYOUT_UNDEFINED,
                                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT);
            }
            restoreInputs(in);
            return;
        }

        NVSDK_NGX_VK_DLSS_Eval_Params ev{};
        ev.Feature.pInColor  = &color;
        ev.Feature.pInOutput = &output;
        ev.Feature.InSharpness = 0.f;// the renderer keeps its own display RCAS
        ev.pInDepth          = &depth;
        ev.pInMotionVectors  = &motion;
        ev.InJitterOffsetX   = kJitterSignX * in.jitterX;
        ev.InJitterOffsetY   = kJitterSignY * in.jitterY;
        ev.InRenderSubrectDimensions = {in.renderWidth, in.renderHeight};
        // Also after a refusal: NGX's history misses that frame, and any reset
        // it asked for.
        ev.InReset           = in.reset || evalFails_ > 0 ? 1 : 0;
        ev.InMVScaleX        = in.motionScaleX;
        ev.InMVScaleY        = in.motionScaleY;
        ev.InPreExposure     = in.preExposure > 0.f ? in.preExposure : 1.f;
        ev.InFrameTimeDeltaInMsec = in.frameTimeDeltaMs > 0.f ? in.frameTimeDeltaMs : 16.6f;
        if (maskImg != VK_NULL_HANDLE) ev.pInBiasCurrentColorMask = &mask;

        const NVSDK_NGX_Result r = NGX_VULKAN_EVALUATE_DLSS_EXT(in.cmd, feature_, params_, &ev);
        if (NVSDK_NGX_FAILED(r)) {
            // Log the full dimension state on the FIRST failure of a streak —
            // 0xBAD00005 (InvalidParameter) is almost always a size mismatch
            // between the eval inputs and the created feature, and this line is
            // the diagnosis. failing() trips after 3 consecutive failures; the
            // frame loop then falls back to FSR/TAA and recreates the feature.
            if (evalFails_ == 0) {
                THREEPP_LOGF(kLogUpscale, Warn, "DLSS: evaluate failed (0x%08x): render %ux%u, "
                             "display %ux%u, feature %ux%u -> %ux%u; it recreates itself after 3 failures",
                             static_cast<unsigned>(r),
                             in.renderWidth, in.renderHeight,
                             in.displayWidth, in.displayHeight,
                             maxRender_.width, maxRender_.height, displayW_, displayH_);
            }
            ++evalFails_;
            recordPlainUpscale(in);
        } else {
            evalFails_ = 0;
        }
        restoreInputs(in);
    }

    void DlssUpscaler::recordPlainUpscale(const DispatchInputs& in) {
        // NGX has written nothing: the output still holds an older frame or,
        // after a reallocation, whatever that memory held before. Stretch the
        // colour over it, so the frame shown is soft but this one.
        broadTransition(in.cmd, in.colorImage, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
        broadTransition(in.cmd, in.outputImage, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1]  = {static_cast<int32_t>(in.renderWidth), static_cast<int32_t>(in.renderHeight), 1};
        blit.dstSubresource = blit.srcSubresource;
        blit.dstOffsets[1]  = {static_cast<int32_t>(in.displayWidth), static_cast<int32_t>(in.displayHeight), 1};
        vkCmdBlitImage(in.cmd, in.colorImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       in.outputImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
        broadTransition(in.cmd, in.outputImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT);
        broadTransition(in.cmd, in.colorImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    }

    void DlssUpscaler::restoreInputs(const DispatchInputs& in) {
        // Restore the borrowed inputs to their steady-state layouts. UNDEFINED
        // old layout for the motion: its contents aren't needed after the
        // upscale. The colour and the depth keep theirs: the average after the
        // upscale may read the one (rr_settle.comp) and the depth of field the
        // other (VulkanCoreRecord.cpp, dofUpscaled_).
        broadTransition(in.cmd, in.colorImage, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        in.colorLayout, VK_IMAGE_ASPECT_COLOR_BIT);
        broadTransition(in.cmd, in.depthImage, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        in.depthLayout, VK_IMAGE_ASPECT_DEPTH_BIT);
        if (in.motionLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            broadTransition(in.cmd, in.motionImage, VK_IMAGE_LAYOUT_UNDEFINED,
                            in.motionLayout, VK_IMAGE_ASPECT_COLOR_BIT);
        }
        // The output is left in GENERAL with the upscale's writes; the caller
        // barriers it before PostComposite reads it.
    }

    void DlssUpscaler::recordRayReconstruction(const DispatchInputs& in,
                                               NVSDK_NGX_Resource_VK& color,
                                               NVSDK_NGX_Resource_VK& depth,
                                               NVSDK_NGX_Resource_VK& motion,
                                               NVSDK_NGX_Resource_VK& output,
                                               NVSDK_NGX_Resource_VK* mask) {
        // The guides are read at the render extent, as the colour is. The
        // packed roughness mode takes linear roughness from normals.w.
        auto guide = [&](const DispatchInputs::Guide& gd) {
            return wrapView(gd.view, gd.image, gd.format, in.renderWidth, in.renderHeight,
                            VK_IMAGE_ASPECT_COLOR_BIT, false);
        };
        NVSDK_NGX_Resource_VK normals  = guide(in.normalRough);
        NVSDK_NGX_Resource_VK diffuse  = guide(in.diffuseAlbedo);
        NVSDK_NGX_Resource_VK specular = guide(in.specularAlbedo);
        NVSDK_NGX_Resource_VK hitDist  = guide(in.hitDistance);
        // NGX takes the matrices through non-const pointers it only reads.
        float worldToView[16];
        float viewToClip[16];
        std::memcpy(worldToView, in.worldToView, sizeof(worldToView));
        std::memcpy(viewToClip, in.viewToClip, sizeof(viewToClip));

        NVSDK_NGX_VK_DLSSD_Eval_Params ev{};
        ev.pInDiffuseAlbedo  = &diffuse;
        ev.pInSpecularAlbedo = &specular;
        ev.pInNormals        = &normals;
        ev.pInColor          = &color;
        ev.pInOutput         = &output;
        ev.pInDepth          = &depth;
        ev.pInMotionVectors  = &motion;
        ev.InJitterOffsetX   = kJitterSignX * in.jitterX;
        ev.InJitterOffsetY   = kJitterSignY * in.jitterY;
        ev.InRenderSubrectDimensions = {in.renderWidth, in.renderHeight};
        ev.InReset           = in.reset || rrEvalFails_ > 0 ? 1 : 0;// as SR's
        ev.InMVScaleX        = in.motionScaleX;
        ev.InMVScaleY        = in.motionScaleY;
        ev.InPreExposure     = in.preExposure > 0.f ? in.preExposure : 1.f;
        ev.InFrameTimeDeltaInMsec = in.frameTimeDeltaMs > 0.f ? in.frameTimeDeltaMs : 16.6f;
        ev.pInBiasCurrentColorMask = mask;
        ev.pInSpecularHitDistance = &hitDist;
        ev.pInWorldToViewMatrix   = worldToView;
        ev.pInViewToClipMatrix    = viewToClip;

        const NVSDK_NGX_Result r = NGX_VULKAN_EVALUATE_DLSSD_EXT(in.cmd, featureRR_, paramsRR_, &ev);
        if (NVSDK_NGX_FAILED(r)) {
            // Same diagnosis line as SR's, with the RR feature's own render
            // extent (it is created at the render size, not the display's).
            if (rrEvalFails_ == 0) {
                THREEPP_LOGF(kLogUpscale, Warn, "DLSS-RR: evaluate failed (0x%08x): render %ux%u, "
                             "display %ux%u, feature %ux%u -> %ux%u; it recreates itself after 3 failures",
                             static_cast<unsigned>(r),
                             in.renderWidth, in.renderHeight,
                             in.displayWidth, in.displayHeight,
                             rrRenderW_, rrRenderH_, displayW_, displayH_);
            }
            ++rrEvalFails_;
            recordPlainUpscale(in);
        } else {
            rrEvalFails_ = 0;
        }
    }

    bool DlssUpscaler::rayReconstructionNeedsSync(bool wanted,
                                                  uint32_t renderWidth, uint32_t renderHeight) const {
        if (!feature_) return false;
        if (!wanted) return featureRR_ != nullptr;
        if (!rrAvailable_ || rrBlocked_) return false;
        return featureRR_ == nullptr || rrRenderW_ != renderWidth || rrRenderH_ != renderHeight;
    }

    bool DlssUpscaler::createRayReconstruction(VkCommandBuffer initCb,
                                               uint32_t renderWidth, uint32_t renderHeight) {
        destroyRayReconstruction();
        if (!feature_ || !rrAvailable_ || rrBlocked_ || renderWidth == 0 || renderHeight == 0) return false;

        // A parameter map of its own: the evaluate helpers write every input
        // they take into the map they are given, and an SR evaluate after an
        // RR one (or the other way round) must not find the other feature's
        // stale resource pointers in it.
        if (!paramsRR_) {
            const NVSDK_NGX_Result pr = NVSDK_NGX_VULKAN_AllocateParameters(&paramsRR_);
            if (NVSDK_NGX_FAILED(pr) || !paramsRR_) {
                THREEPP_LOGF(kLogUpscale, Warn, "DLSS-RR: parameter allocation failed (0x%08x); DLSS SR runs",
                             static_cast<unsigned>(pr));
                paramsRR_  = nullptr;
                rrBlocked_ = true;
                return false;
            }
        }

        // The RR guide's creation contract: the DLUnified denoise mode (the
        // only one), hardware depth (our reversed-Z D32), roughness packed in
        // normals.w, no render preset pinned (the guide recommends the
        // default). The input and output sizes are the real render and
        // display extents: RR has no dynamic resolution. The feature flags
        // are SR's without AutoExposure, which the RR guide lists as not
        // supported along with the exposure texture.
        NVSDK_NGX_DLSSD_Create_Params cp{};
        cp.InDenoiseMode      = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
        cp.InRoughnessMode    = NVSDK_NGX_DLSS_Roughness_Mode_Packed;
        cp.InUseHWDepth       = NVSDK_NGX_DLSS_Depth_Type_HW;
        cp.InWidth            = renderWidth;
        cp.InHeight           = renderHeight;
        cp.InTargetWidth      = displayW_;
        cp.InTargetHeight     = displayH_;
        cp.InPerfQualityValue = static_cast<NVSDK_NGX_PerfQuality_Value>(quality_);
        cp.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR |
                                  NVSDK_NGX_DLSS_Feature_Flags_MVLowRes |
                                  NVSDK_NGX_DLSS_Feature_Flags_DepthInverted;

        const NVSDK_NGX_Result r = NGX_VULKAN_CREATE_DLSSD_EXT1(
                ctx_.device(), initCb, 1u, 1u, &featureRR_, paramsRR_, &cp);
        if (NVSDK_NGX_FAILED(r) || !featureRR_) {
            THREEPP_LOGF(kLogUpscale, Warn, "DLSS-RR: feature creation failed (0x%08x): render %ux%u, "
                         "display %ux%u, quality mode %d; DLSS SR runs",
                         static_cast<unsigned>(r), renderWidth, renderHeight,
                         displayW_, displayH_, quality_);
            featureRR_ = nullptr;
            rrBlocked_ = true;
            return false;
        }

        rrRenderW_   = renderWidth;
        rrRenderH_   = renderHeight;
        rrEvalFails_ = 0;
        THREEPP_LOGF(kLogUpscale, Info, "DLSS Ray Reconstruction active (%ux%u render, %ux%u display, quality mode %d)",
                     renderWidth, renderHeight, displayW_, displayH_, quality_);
        return true;
    }

    void DlssUpscaler::destroyRayReconstruction() {
        if (featureRR_) {
            NVSDK_NGX_VULKAN_ReleaseFeature(featureRR_);
            featureRR_ = nullptr;
        }
        rrRenderW_ = rrRenderH_ = 0;
        rrEvalFails_ = 0;
    }

    void DlssUpscaler::giveUpRayReconstruction() {
        destroyRayReconstruction();
        rrBlocked_ = true;
        THREEPP_LOGF(kLogUpscale, Warn, "DLSS-RR keeps failing to evaluate; it is off until the next display "
                                        "resize or preset change, and DLSS SR runs");
    }

    void DlssUpscaler::createReactivePipeline() {
        VkDevice d = ctx_.device();

        // NEAREST sampler for the uint IDs (texelFetch ignores filtering, but a
        // combined-image-sampler binding still needs a sampler object).
        VkSamplerCreateInfo sci{};
        sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter    = VK_FILTER_NEAREST;
        sci.minFilter    = VK_FILTER_NEAREST;
        sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        check(vkCreateSampler(d, &sci, nullptr, &idsSampler_), "vkCreateSampler(dlss.mask.ids)");

        // 0: gbuf IDs (usampler2D), 1: mask R8 (storage), 2: motion, 3, 4: last frame's depth and motion.
        VkDescriptorSetLayoutBinding b[5]{};
        b[0].binding = 0; b[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        b[0].descriptorCount = 1; b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        b[1].binding = 1; b[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        b[1].descriptorCount = 1; b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        b[2] = b[3] = b[4] = b[0];
        b[2].binding = 2; b[3].binding = 3; b[4].binding = 4;
        VkDescriptorSetLayoutCreateInfo dlci{};
        dlci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dlci.bindingCount = 5; dlci.pBindings = b;
        check(vkCreateDescriptorSetLayout(d, &dlci, nullptr, &reactiveDsLayout_),
              "vkCreateDescriptorSetLayout(dlss.mask)");

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; pcr.offset = 0; pcr.size = 32;// w,h,value,uncovered,depthLin
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1; plci.pSetLayouts = &reactiveDsLayout_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        check(vkCreatePipelineLayout(d, &plci, nullptr, &reactivePipeLayout_),
              "vkCreatePipelineLayout(dlss.mask)");

        reactivePipe_ = createComputePipeline(d, ctx_.pipelineCache(), reactivePipeLayout_, kDlssBiasCompSpv,
                                              sizeof(kDlssBiasCompSpv), "dlss.mask");

        VkDescriptorPoolSize ps[2]{};
        ps[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; ps[0].descriptorCount = framesInFlight_ * 4;
        ps[1].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;          ps[1].descriptorCount = framesInFlight_;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = framesInFlight_; dpci.poolSizeCount = 2; dpci.pPoolSizes = ps;
        check(vkCreateDescriptorPool(d, &dpci, nullptr, &reactivePool_),
              "vkCreateDescriptorPool(dlss.mask)");
        std::vector<VkDescriptorSetLayout> layouts(framesInFlight_, reactiveDsLayout_);
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = reactivePool_; ai.descriptorSetCount = framesInFlight_;
        ai.pSetLayouts = layouts.data();
        check(vkAllocateDescriptorSets(d, &ai, reactiveSets_.data()),
              "vkAllocateDescriptorSets(dlss.mask)");
    }

    void DlssUpscaler::createReactiveImages(uint32_t width, uint32_t height) {
        destroyReactiveImages();
        VkDevice d = ctx_.device();
        for (auto& img : reactive_) {
            img.width = width; img.height = height; img.format = VK_FORMAT_R8_UNORM;
            VkImageCreateInfo ici{};
            ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType     = VK_IMAGE_TYPE_2D;
            ici.format        = VK_FORMAT_R8_UNORM;
            ici.extent        = {width, height, 1};
            ici.mipLevels     = 1;
            ici.arrayLayers   = 1;
            ici.samples       = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
            ici.usage         = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;// recordDispatch does UNDEFINED→GENERAL
            VmaAllocationCreateInfo aci{};
            aci.usage = VMA_MEMORY_USAGE_AUTO;
            check(vmaCreateImage(ctx_.allocator(), &ici, &aci, &img.image, &img.alloc, nullptr),
                  "vmaCreateImage(dlss.mask)");
            VkImageViewCreateInfo vci{};
            vci.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vci.image    = img.image;
            vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vci.format   = VK_FORMAT_R8_UNORM;
            vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            vci.subresourceRange.levelCount = 1;
            vci.subresourceRange.layerCount = 1;
            check(vulkan::createImageView(d, &vci, nullptr, &img.view), "vulkan::createImageView(dlss.mask)");
            ctx_.setObjectName(img.image, "dlss.reactiveMask");
            ctx_.setObjectName(img.view, "dlss.reactiveMask");
        }
    }

    void DlssUpscaler::destroyReactiveImages() {
        VkDevice d = ctx_.device();
        for (auto& img : reactive_) destroyImage2D(ctx_.allocator(), d, img);
    }

}// namespace threepp::vulkan
