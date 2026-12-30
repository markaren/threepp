#include "threepp/renderers/vulkan/DeferredShade.hpp"
#include "threepp/renderers/vulkan/VulkanLog.hpp"
#include "threepp/renderers/vulkan/DescriptorShadow.hpp"

#include "threepp/renderers/vulkan/VulkanContext.hpp"
#include "threepp/renderers/vulkan/VulkanResources.hpp"
#include "threepp/renderers/vulkan/shaders/vulkan_shared.h"// kMaxMaterialTextures

#include "threepp/renderers/vulkan/EnvKnob.hpp"
#include "threepp/utils/SystemMemory.hpp"

#include "threepp/renderers/vulkan/shaders/deferred_shade.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/deferred_shade.comp.fast_matte.spv.h"
#include "threepp/renderers/vulkan/shaders/deferred_shade.comp.fast_sky.spv.h"
#include "threepp/renderers/vulkan/shaders/deferred_shade.comp.fast_water.spv.h"
#include "threepp/renderers/vulkan/shaders/deferred_shade.comp.glossy.spv.h"
#include "threepp/renderers/vulkan/shaders/deferred_shade.comp.matte.spv.h"
#include "threepp/renderers/vulkan/shaders/deferred_shade.comp.sky.spv.h"
#include "threepp/renderers/vulkan/shaders/deferred_shade.comp.special.spv.h"
#include "threepp/renderers/vulkan/shaders/deferred_shade.comp.water.spv.h"
#include "threepp/renderers/vulkan/shaders/emitter_points.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/shade_sort.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/deferred_gi_filter.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/deferred_refl_filter.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/cluster_build.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/froxel_inject.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/froxel_integrate.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/cloud_march.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/cloud_shadow.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/cloud_sky.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/particle_light.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/rtao.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/fog_march.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/fast_light.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/fast_light_even.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/fast_metal.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/fast_metal_even.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/fast_sun.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/fast_sun_even.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/gi_gather.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/river_net.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/gi_trace.comp.spv.h"
// No-ray-query variants (ray_query_stub.glsl): every ray misses.
#include "threepp/renderers/vulkan/shaders/deferred_shade.comp.nort.spv.h"
#include "threepp/renderers/vulkan/shaders/particle_light.comp.nort.spv.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace threepp::vulkan {

    // Number of descriptor bindings in the deferred set. Binding NUMBERS run
    // 0..99 with 14, 27-30, 34 and 56 retired, so the table has 93 entries (92
    // without ray tracing, which drops the TLAS at 8) and the highest binding
    // number is 99 — they are not the same quantity, which is exactly
    // how the two exact-fit stack arrays below used to drift: adding binding 67
    // to a 66-entry array wrote one element past the end (a silent stack smash
    // that no validation layer can see). Both tables are std::array of this
    // size now, filled through .at(), and the fill count is checked, so the
    // failure mode is a loud throw at init instead.
    constexpr uint32_t kDeferredBindingCount = 104;

    // ParticleField density volumes bound at once (binding 67 is an array of
    // this many). KEEP IN SYNC with kMaxDensityFields in
    // shaders/particle_density.glsl and ParticleFieldPass.hpp.
    constexpr uint32_t kMaxDensityVolumes = 8;

    // Splat reflection volumes bound at once (binding 70 is an array of this
    // many). KEEP IN SYNC with kMaxSplatVolumes in shaders/splat_volume.glsl
    // and SplatPass.hpp. Declared here rather than pulled in from SplatPass.hpp
    // for the same reason kMaxDensityVolumes is: this pass knows the size of an
    // array in its own layout, not the class that fills it.
    constexpr uint32_t kMaxSplatVolumeSlots = 8;

    // The pc.flags bits that every shade pipeline has compile-time: 5-6, the
    // G-buffer MSAA sample count. It is renderer configuration, so this costs
    // one pipeline per sample count in use, and it is worth one: the runtime
    // sample-count code is what holds the single-sample kernel on the high side
    // of its register cliff (deferred_shade.comp, the specialization constants).
    constexpr uint32_t kShadeSpecMsaa = 0x60u;

    // The shade key's parts above the pc.flags bits and the probe gate (see
    // shadeKey).
    constexpr uint64_t kShadeKeyShadowMaps  = 1ull << 40u;
    constexpr uint32_t kShadeKeyRayBudget   = 41u;// its first bit
    constexpr uint64_t kShadeKeyRayRecon    = 1ull << 45u;
    constexpr uint64_t kShadeKeyOceanChop   = 1ull << 46u;
    constexpr uint64_t kShadeKeyCrestFoam   = 1ull << 47u;
    constexpr uint64_t kShadeKeyBare        = 1ull << 48u;// no rect light and no emitter
    constexpr uint64_t kShadeKeyGiHalf      = 1ull << 49u;// the half-res GI gather's rays, none of its own
    constexpr uint32_t kShadeKeyClass       = 50u;// three bits, from here: kShadeClass*, kShadeKernel*
    constexpr uint64_t kShadeKeyClassBits   = 7ull << kShadeKeyClass;
    constexpr uint32_t kShadeKeyPointsAt    = 53u;// two bits, from here: DispatchParams::lightPoints
    constexpr uint64_t kShadeKeyLightPoints = 3ull << kShadeKeyPointsAt;
    constexpr uint64_t kShadeKeyWaveReflect = 1ull << 56u;
    constexpr uint64_t kShadeKeyFast        = 1ull << 57u;// the fast mode: the ray-free module, or kFastMode
    constexpr uint32_t kShadeKeyClimate     = 59u;// two bits, from here

    // The pixel classes every scene has.
    constexpr uint32_t kShadeClassesPlain = 1u << kShadeClassSky | 1u << kShadeClassMatte | 1u << kShadeClassGlossy;

    namespace {

        // The key bits each specialization constant of the shade is made from
        // (createShadeComputePipeline), by its id.
        constexpr std::array<uint64_t, 16> kShadeConstantBits{
                0xFFFFFFFFull, 0ull, 0xFFull << 32u, kShadeKeyShadowMaps, uint64_t{kRayBudgetAll} << kShadeKeyRayBudget,
                kShadeKeyRayRecon, 0ull, kShadeKeyOceanChop, kShadeKeyCrestFoam, kShadeKeyWaveReflect, kShadeKeyBare,
                0ull, 3ull << kShadeKeyClimate, kShadeKeyGiHalf, kShadeKeyLightPoints, kShadeKeyFast};

        constexpr const char* kShadeClassNames[kShadeKernelCount] = {"full", "sky", "matte", "glossy", "water", "special", "bounce ray", "water that rays leave"};
        constexpr const char* shadeFastName(uint64_t key) { return (key & kShadeKeyFast) != 0u ? "fast " : ""; }

        // What the driver's compiler may take for each of those, in MB. For the full
        // kernel that is what it was seen to (NVIDIA 621.14, 2026-12-24), for a class's
        // half as much again (seen: 170 MB for the sky's, 340 matte, 650 glossy, 530
        // water, 1390 special). The bounce ray's, done in a second, was not measured.
        // It grows until the compile is done.
        constexpr uint32_t kShadeCompileMB[kShadeKernelCount] = {5200u, 250u, 500u, 1000u, 800u, 2100u, 250u, 800u};
        // And without ray query, where only the first is built.
        constexpr uint32_t kShadeCompileNoRtMB = 2000u;
        // The memory its compiles leave free.
        constexpr uint32_t kShadeKeepFreeMB = 3000u;

        // A RayKernel's: gi_gather.comp is the size of the bounce ray's.
        constexpr uint32_t kRayKernelCompileMB = 250u;

        constexpr uint32_t shadeClassOf(uint64_t key) {
            return static_cast<uint32_t>((key & kShadeKeyClassBits) >> kShadeKeyClass);
        }

        // Whether class `have`'s kernel can draw class `want`'s pixels: the special one
        // every opaque surface, the glossy one what is matte. The bounce
        // ray's kernel draws nothing, and nothing does its work.
        constexpr bool shadeClassDraws(uint32_t have, uint32_t want) {
            return have == want ||
                   (have == kShadeClassSpecial && (want == kShadeClassMatte || want == kShadeClassGlossy)) ||
                   (have == kShadeClassGlossy && want == kShadeClassMatte);
        }

        // setGbufferMsaa's sample count as pc.flags bits 5-6: 0 = 1x, 1 = 2x,
        // 2 = 4x.
        constexpr uint32_t shadeMsaaFlags(uint32_t samples) {
            return (samples >= 4u ? 2u : (samples >= 2u ? 1u : 0u)) << 5u;
        }

        // What drawing a frame that wants `want` with a kernel built for `have`
        // costs, or nothing when it cannot: first the features the frame goes
        // without until its own kernel arrives, then the ones this one carries
        // unused. `water`: an ocean is in the frame.
        std::optional<std::pair<int, int>> standInCost(uint64_t want, uint64_t have, bool water) {
            // The compile-time pc.flags (the MSAA sample count, diagnostics), the
            // probe gate, Ray Reconstruction, the half-res GI gather and the fast
            // mode change what the pipeline reads and writes: only the same will do.
            // (The fast mode keeps its own light in the images the others' denoiser
            // is fed by.) The ocean's
            // chop normals, crest foam and wave climate change what bindings 13, 91
            // and 93 and the ocean's UVs hold, so with water in the frame a kernel
            // must not read one the frame has not got (without, no pixel reaches
            // that code). Every other bit is a feature a frame can be drawn
            // without, or with idle (without live maps the shadow-map kernel
            // traces, a ray-budget knob's code asks the knob's value, the full
            // kernel finds no rect light).
            constexpr uint64_t kSame = ((1ull << 40u) - 1u) | kShadeKeyRayRecon | kShadeKeyGiHalf | kShadeKeyFast;
            constexpr uint64_t kData = kShadeKeyOceanChop | kShadeKeyCrestFoam | (3ull << kShadeKeyClimate);
            if (((want ^ have) & kSame) != 0u || (water && (have & ~want & kData) != 0u)) return std::nullopt;
            // A lean kernel draws no rect light and no emitter, so it never
            // draws a frame that has one.
            if ((have & ~want & kShadeKeyBare) != 0u) return std::nullopt;
            // Bare is the one bit that takes a feature away.
            const uint64_t w = want ^ kShadeKeyBare, h = have ^ kShadeKeyBare;
            return std::pair{std::popcount(w & ~h), std::popcount(h & ~w)};
        }

        // The create itself, from the key's specialization. It reads only what it
        // is given, so a worker thread may run it.
        VkResult createShadeComputePipeline(VkDevice device, VkShaderModule mod, VkPipelineLayout layout,
                                            uint32_t specMask, uint64_t key, VkPipelineCreateFlags flags,
                                            VkPipelineCache cache, VkPipeline* out) {
            const std::array<uint32_t, 16> values{static_cast<uint32_t>(key & 0xFFFFFFFFu), specMask,
                                                  static_cast<uint32_t>((key >> 32u) & 0xFFu),
                                                  static_cast<uint32_t>((key & kShadeKeyShadowMaps) != 0u),
                                                  static_cast<uint32_t>((key >> kShadeKeyRayBudget) & kRayBudgetAll),
                                                  static_cast<uint32_t>((key & kShadeKeyRayRecon) != 0u),
                                                  0u,// spec constant 6 is retired
                                                  static_cast<uint32_t>((key & kShadeKeyOceanChop) != 0u),
                                                  static_cast<uint32_t>((key & kShadeKeyCrestFoam) != 0u),
                                                  static_cast<uint32_t>((key & kShadeKeyWaveReflect) != 0u),
                                                  static_cast<uint32_t>((key & kShadeKeyBare) != 0u),
                                                  0u,// spec constant 11 is retired
                                                  static_cast<uint32_t>((key >> kShadeKeyClimate) & 3u),
                                                  static_cast<uint32_t>((key & kShadeKeyGiHalf) != 0u),
                                                  static_cast<uint32_t>((key & kShadeKeyLightPoints) >> kShadeKeyPointsAt),
                                                  static_cast<uint32_t>((key & kShadeKeyFast) != 0u)};
            std::array<VkSpecializationMapEntry, 16> entries{};
            // kSpecFlags, kSpecMask, kProbeGi, kShadowMaps, kRayBudget and
            // kRayRecon (0..5) always; kOceanChop (7), kOceanCrestFoam (8),
            // kOceanWaveReflect (9), kSceneBare (10), kOceanClimate (12, two bits),
            // kGiHalf (13), kLightPoints (14) and kFastMode (15) are specialised only for a
            // pipeline that has them on, so every other one passes the six entries it always
            // did (the constants keep their default 0; 6 and 11 are retired).
            uint32_t entryCount = 0;
            uint32_t dataWords  = 0;
            for (uint32_t i = 0; i < values.size(); ++i) {
                if (i >= 6u && values[i] == 0u) continue;
                entries[entryCount].constantID = i;
                entries[entryCount].offset     = i * sizeof(uint32_t);
                entries[entryCount].size       = sizeof(uint32_t);
                ++entryCount;
                dataWords = i + 1u;
            }
            VkSpecializationInfo si{};
            si.mapEntryCount = entryCount;
            si.pMapEntries   = entries.data();
            si.dataSize      = dataWords * sizeof(uint32_t);
            si.pData         = values.data();

            VkComputePipelineCreateInfo cpci{};
            cpci.sType                     = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpci.flags                     = flags;
            cpci.stage.sType               = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cpci.stage.stage               = VK_SHADER_STAGE_COMPUTE_BIT;
            cpci.stage.module              = mod;
            cpci.stage.pName               = "main";
            cpci.stage.pSpecializationInfo = &si;
            cpci.layout                    = layout;
            return vkCreateComputePipelines(device, cache, 1, &cpci, nullptr, out);
        }

        // The key's pipeline from the first of `caches` that serves it, without
        // compiling: VK_NULL_HANDLE when each says a compile is needed.
        VkPipeline servedShadePipeline(VkDevice device, VkShaderModule mod, VkPipelineLayout layout, uint32_t specMask,
                                       uint64_t key, std::initializer_list<VkPipelineCache> caches) {
            for (const VkPipelineCache cache : caches) {
                VkPipeline perm = VK_NULL_HANDLE;
                const VkResult served = createShadeComputePipeline(
                        device, mod, layout, specMask, key, VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT,
                        cache, &perm);
                if (served == VK_SUCCESS) return perm;
                if (served != VK_PIPELINE_COMPILE_REQUIRED) {
                    check(served, "vkCreateComputePipelines(deferred_shade permutation)");
                }
            }
            return VK_NULL_HANDLE;
        }

        // The shade's and the half-res kernels' modules and the layouts, destroyed with the last
        // holder: the pass, or a background compile that reads them.
        struct ShadeHandles {
            VkDevice device              = VK_NULL_HANDLE;
            std::array<std::array<VkShaderModule, kShadeKernelCount>, 2> shade{};
            std::array<VkShaderModule, 7> rays{};
            VkPipelineLayout layout      = VK_NULL_HANDLE;
            VkDescriptorSetLayout set    = VK_NULL_HANDLE;

            ~ShadeHandles() {
                for (const auto& row : shade) {
                    for (VkShaderModule mod : row) {
                        if (mod) vkDestroyShaderModule(device, mod, nullptr);
                    }
                }
                for (VkShaderModule mod : rays) {
                    if (mod) vkDestroyShaderModule(device, mod, nullptr);
                }
                if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
                if (set) vkDestroyDescriptorSetLayout(device, set, nullptr);
            }
        };

    }// namespace

    DeferredShade::DeferredShade(VulkanContext& ctx, uint32_t framesInFlight, RetireBufferFn retire)
        : ctx_(ctx), framesInFlight_(framesInFlight), retire_(std::move(retire)) {
        createPipeline();
        createDescriptorPool();
        // Last: a construction that throws before this leaves them be, as the
        // start-up's queued pipelines read the layout.
        auto handles      = std::make_shared<ShadeHandles>();
        handles->device   = ctx_.device();
        handles->shade    = shadeMods_;
        handles->rays     = {giGather_.mod, fastLight_.mod, fastSun_.mod, fastLightEven_.mod, fastSunEven_.mod, fastMetal_.mod,
                             fastMetalEven_.mod};
        handles->layout   = pipeLayout_;
        handles->set      = dsLayout_;
        shadeHandles_     = std::move(handles);
    }

    DeferredShade::~DeferredShade() {
        VkDevice d = ctx_.device();
        for (auto& [key, perm] : shadePerms_) vkDestroyPipeline(d, perm, nullptr);
        if (sortPipe_) vkDestroyPipeline(d, sortPipe_, nullptr);
        if (lightPointsPipe_) vkDestroyPipeline(d, lightPointsPipe_, nullptr);
        destroyBuffer(ctx_.allocator(), sort_);
        destroyBuffer(ctx_.allocator(), riverNet_);
        // shadeMods_, the half-res kernels' modules, pipeLayout_ and dsLayout_ go with shadeHandles_.
        if (giFilterPipe_)   vkDestroyPipeline(d, giFilterPipe_, nullptr);
        if (reflFilterPipe_) vkDestroyPipeline(d, reflFilterPipe_, nullptr);
        if (clusterPipe_) vkDestroyPipeline(d, clusterPipe_, nullptr);
        if (froxelInjectPipe_)    vkDestroyPipeline(d, froxelInjectPipe_, nullptr);
        if (froxelIntegratePipe_) vkDestroyPipeline(d, froxelIntegratePipe_, nullptr);
        if (cloudMarchPipe_)      vkDestroyPipeline(d, cloudMarchPipe_, nullptr);
        if (cloudShadowPipe_)     vkDestroyPipeline(d, cloudShadowPipe_, nullptr);
        if (cloudSkyPipe_)        vkDestroyPipeline(d, cloudSkyPipe_, nullptr);
        if (rtaoPipe_)            vkDestroyPipeline(d, rtaoPipe_, nullptr);
        if (fogMarchPipe_)        vkDestroyPipeline(d, fogMarchPipe_, nullptr);
        if (riverNetPipe_)        vkDestroyPipeline(d, riverNetPipe_, nullptr);
        for (const RayKernel* k : {&giGather_, &fastLight_, &fastSun_, &fastLightEven_, &fastSunEven_, &fastMetal_, &fastMetalEven_}) {
            if (k->pipe) vkDestroyPipeline(d, k->pipe, nullptr);
        }
        if (particleLightPipe_)   vkDestroyPipeline(d, particleLightPipe_, nullptr);
        if (particlePipeLayout_)  vkDestroyPipelineLayout(d, particlePipeLayout_, nullptr);
        if (particleIoLayout_)    vkDestroyDescriptorSetLayout(d, particleIoLayout_, nullptr);
        if (lutSampler_) vkDestroySampler(d, lutSampler_, nullptr);
        if (shadowSampler_) vkDestroySampler(d, shadowSampler_, nullptr);
        if (descPool_)   vkDestroyDescriptorPool(d, descPool_, nullptr);
        if (gbufSampler_) vkDestroySampler(d, gbufSampler_, nullptr);
    }

    void DeferredShade::createPipeline() {
        VkDevice d = ctx_.device();

        // Nearest sampler for the G-buffer combined-image-sampler bindings. The
        // shader uses texelFetch (sampler ignored), but a valid sampler handle
        // is still required by the descriptor.
        VkSamplerCreateInfo sci{};
        sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter    = VK_FILTER_NEAREST;
        sci.minFilter    = VK_FILTER_NEAREST;
        sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod       = 0.f;
        check(vkCreateSampler(d, &sci, nullptr, &gbufSampler_), "vkCreateSampler(deferred)");

        // LINEAR clamp sampler for the froxel LUT — the trilinear filtering
        // ACROSS froxels is what turns the coarse grid into smooth beams.
        VkSamplerCreateInfo lci = sci;
        lci.magFilter  = VK_FILTER_LINEAR;
        lci.minFilter  = VK_FILTER_LINEAR;
        check(vkCreateSampler(d, &lci, nullptr, &lutSampler_), "vkCreateSampler(froxel LUT)");

        // The shadow maps' compare sampler (bindings 80-82, shadow_maps.glsl):
        // LINEAR makes each tap a hardware 2x2 PCF; GREATER_OR_EQUAL is lit
        // for a receiver at least as near the light as the stored caster
        // (reverse-Z: nearer = larger); the border, depth 0 = the far plane,
        // reads as nothing cast.
        VkSamplerCreateInfo shci = lci;
        shci.addressModeU  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        shci.addressModeV  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        shci.addressModeW  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        shci.borderColor   = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        shci.compareEnable = VK_TRUE;
        shci.compareOp     = VK_COMPARE_OP_GREATER_OR_EQUAL;
        check(vkCreateSampler(d, &shci, nullptr, &shadowSampler_), "vkCreateSampler(shadow maps)");

        // Without ray query the shade, froxel inject and particle lighting run
        // their no-ray-query variants, RTAO does not exist, and the set has no
        // TLAS binding (8).
        const bool rt = ctx_.rayQuerySupported();

        std::array<VkDescriptorSetLayoutBinding, kDeferredBindingCount> b{};
        // Dense cursor: array index and binding number diverge at every
        // retired slot (14, 27-30, 34, 56; binding numbers stay stable for the
        // shaders, the array carries no zero-init gap entries — those are
        // invalid layout bindings, not padding).
        uint32_t nb = 0;
        auto set = [&](uint32_t binding, VkDescriptorType t) {
            auto& e = b.at(nb);// bound-checked: one slot per set() call, exact fit
            e.binding = binding;
            e.descriptorType = t;
            e.descriptorCount = 1;
            e.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            ++nb;
        };
        set(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);          // camera
        set(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);          // lights
        set(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);  // env (PMREM)
        set(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);  // gbuf normal+rough
        set(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);  // gbuf depth
        set(5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);  // gbuf ids
        set(6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);  // gbuf albedo+metal
        set(7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);           // out sceneHdr
        if (rt) set(8, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);// TLAS (shadow + reflection rays)
        set(9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);          // MaterialDesc[] (emissive + reflected material)
        set(10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);         // GeometryDesc[] (reflection-hit normals/UVs)
        set(11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // bindless material textures...
        b[nb - 1].descriptorCount = kMaxMaterialTextures;   // ...fixed-size array (reflection-hit textures)
        set(12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);         // EmTri[] emissive triangles (area-light NEE)
        set(13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // ocean FFT fine-cascade height (water chop)
        set(15, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // gbuf uv (primary emissive-map sample)
        set(16, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // demodulated diffuse-indirect (denoiser scratch)
        set(17, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // PREV indirect (other fif index) = 1-frame GI history
        set(18, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // gbuf motion (GI reproject)
        set(19, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // PREV gbuf normals (geometric GI disocclusion reset)
        set(20, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // momentsSq cur (SVGF E[L²] accumulator; denoise reads for variance)
        set(21, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // PREV momentsSq (other fif index) = 1-frame SVGF moment history
        set(22, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // SVGF à-trous ping-pong A (rgb=GI, a=variance)
        set(23, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // SVGF à-trous ping-pong B
        set(24, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // PREV gbuf depth (geometric GI disocclusion: depth discontinuity)
        set(25, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // reflect (sharp mirror-ray reflection radiance; shade writes, reflection denoise reads)
        set(26, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // PREV reflect (other fif index) = 1-frame reflection/glass history (temporal AA)
        // (27-30 held the ReSTIR DI reservoir ping-pong: retired with the reuse.)
        set(31, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // reflAux CUR (reflection-denoiser auxiliary; mirrors 25)
        set(32, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // PREV reflAux (other fif index) = 1-frame reflection-denoiser history (mirrors 26)
        set(33, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);         // scene fog UBO
        set(35, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // blue-noise tile (GI hemisphere dithering)
        set(36, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);         // probe SH-L1 store (ProbeGI, read)
        set(37, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);         // probe grid UBO (origin/spacing/dims + enable)
        // MSAA raw raster attachments (dispatch B / shadeMode==1 only —
        // always bound, harmlessly unused at msaa=1 via 1x1 dummy views,
        // same convention as the ocean/foam dummy textures above).
        set(38, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // gbuf normal MS
        set(39, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // gbuf depth MS
        set(40, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // gbuf ids MS
        set(41, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // gbuf albedo MS
        set(42, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // gbuf uv MS
        // Denoised direct-shadow channel (ratio estimator).
        set(43, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // shadow-ratio accumulator CUR (shade writes, denoise reads)
        set(44, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // PREV shadow-ratio (other fif index) = 1-frame reproject history
        set(45, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // unshadowed analytic direct U (recombine multiplies by the filtered ratio)
        set(46, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // shadow-ratio à-trous ping-pong A (rg16f)
        set(47, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // shadow-ratio à-trous ping-pong B
        // Clustered lights (cluster_build.comp writes 48, the shade reads both).
        set(48, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);         // per-cell light index grid
        set(49, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);         // GpuClusterLight[] (power-sorted, uncapped)
        // Froxel volumetrics (inject writes 50 / reads 51; integrate 50→52; shade samples 53).
        set(50, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // froxel scatter CUR (3D)
        set(51, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // PREV froxel scatter (other fif) — temporal EMA
        set(52, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // froxel LUT (3D, integrate writes)
        set(53, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // froxel LUT (LINEAR — shade's trilinear sample)
        set(54, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);         // probe Chebyshev depth store
        set(55, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // PREV gbuf ids (other fif) — moving-mesh trailing-edge GI disocclusion
        // (56 retired — it carried a removed hybrid-SSR input.)
        set(57, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);         // raster camera UBO (cloud_march.comp's prevVP temporal reproject)
        set(58, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);         // volumetric cloud-layer UBO (setClouds)
        // Half-res cloud march (cloud_march.comp writes 59/62, reads 60/63 as
        // prev-fif history; the shade reads 61 = cur-fif cloud color, LINEAR).
        set(59, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // cloud color CUR (rgba16f half-res: rgb=in-scatter, a=T)
        set(60, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // PREV cloud color (other fif) — temporal reproject
        set(61, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // cloud color CUR (LINEAR — shade's bilinear upsample)
        set(62, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // cloud aux CUR (rgba16f: r=mean depth, g=histLen, b=scene dist, a=epoch)
        set(63, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // PREV cloud aux (other fif) — temporal history
        // Cloud shadow map (cloud_shadow.comp writes 64; surface/froxel/water sun read 65).
        set(64, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // cloud shadow CUR (r8, storage write)
        set(65, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // cloud shadow (LINEAR — sun visibility sample)
        set(66, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // cloud aux CUR (shade's depth-aware upsample; texelFetch)
        // ParticleField density volumes (plan §3.3): a fixed-size array of
        // world-anchored r32ui 3D images sampled by mediumExtinction, plus the
        // std140 UBO carrying each one's world box. Integer format ⇒ NEAREST
        // only, which is what the manual trilinear in particle_density.glsl is
        // for; the sampler handle is the pass's NEAREST gbufSampler_.
        set(67, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // particle density volumes...
        b[nb - 1].descriptorCount = kMaxDensityVolumes;     // ...fixed-size array
        set(68, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);         // ParticleDensityUbo (boxes + medium albedo)
        // The r16f mirrors of the density volumes, LINEAR-sampled: the shade's
        // per-pixel dust march (applyParticleFog) takes 1 hardware-trilinear
        // fetch per step where the integer volume would force 8 texelFetches.
        set(69, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // particle density r16f mirrors...
        b[nb - 1].descriptorCount = kMaxDensityVolumes;     // ...same fixed-size array
        // Splat reflection volumes (plans/splat-volume-reflections.md): a
        // SECOND, parallel table — array of rgba16f 3D images baked once per
        // cloud by SplatPass, plus the std140 UBO that carries each one's
        // world->UVW matrix and conservative world AABB. rgba16f IS filterable,
        // so unlike the integer dust volumes above these are LINEAR-sampled
        // (lutSampler_) and the march is one hardware tap per step per volume.
        // Same always-bound contract: unused slots get the renderer's 1×1×1
        // dummy, so a scene with no splats is still a complete descriptor set.
        set(70, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // splat reflection volumes...
        b[nb - 1].descriptorCount = kMaxSplatVolumeSlots;   // ...fixed-size array
        set(71, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);         // SplatVolumeUbo (worldToUvw + world AABBs)

        // Half-res RT ambient occlusion + bent normals (rtao.comp). CUR is
        // written as a storage image by the RTAO pass and sampled by the shade's
        // bilateral upsample; PREV is the other FIF's result, sampled for the
        // temporal reprojection. Aux carries histLen / E[ao²] / near-field ao /
        // skyVis.
        set(72, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // rtao CUR (rtao.comp writes)
        set(73, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // rtao PREV (reproject tap)
        set(74, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // rtao CUR sampled (shade upsample)
        set(75, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // rtaoAux CUR (rtao.comp writes)
        set(76, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // rtaoAux PREV (history)
        // Per-pixel demodulation colour for the GI recombine (the shade writes
        // it, deferred_gi_filter multiplies the filtered irradiance by it).
        set(77, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // demodColor (rgba16f, current frame only)
        // The ocean's wake field (WakeFieldPipeline): the patches' state as one
        // 2D array, LINEAR with a zero border. Always bound (a 1x1 dummy when
        // no ocean has one); the water shade reads it only through the patch
        // table the ocean's GeometryDesc::foamAddress names.
        set(78, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // ocean wake field (rgba16f 2D array)
        // Its ripples: the slopes of the waves the producers make, mipped,
        // REPEAT and anisotropic. The same dummy when no ocean has any.
        set(79, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // ocean wake ripples (rgba16f 2D array, mipped)
        // The view's shadow maps (ShadowMapPass, shadow_maps.glsl): the sun's
        // cascades, the spot lamps' maps, the point lamps' cubes, and their
        // UBO. Always bound: 1x1 dummies and a zeroed UBO when the view
        // renders without maps.
        set(80, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // sun cascades (D32 2D array, compare sampler)
        set(81, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // spot maps (D32 2D array)
        set(82, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // point cubes (D32 cube array)
        set(83, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);         // GpuShadowMapsUbo
        // The half-res sun fog march (fog_march.comp, setFogMarchHalfRes): CUR
        // written by the march, PREV its history, CUR sampled by the shade.
        set(84, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // fogHalf CUR
        set(85, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // fogHalf PREV
        set(86, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // fogHalf CUR sampled
        // DLSS Ray Reconstruction's guides, written by the shade's kRayRecon
        // permutation and read by the DLSSD evaluate (1x1 images while off).
        set(87, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // RR diffuse albedo (rgba8)
        set(88, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // RR specular albedo (rgba16f)
        set(89, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // RR normal + roughness (rgba16f)
        set(90, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);          // RR specular hit distance (r16f)
        // Crest foam (DisplacedMesh::Params::crestFoam), read only by the
        // kOceanCrestFoam permutation: the foam texture over the water's rest
        // coordinates and the foam photograph (their stand-ins while off).
        set(91, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // oceanCrestFoam (R16F, mipped)
        set(92, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // oceanCrestFoamPattern (R8, mipped)
        // The wave climate (DisplacedMesh::WaveClimate), read only by the
        // kOceanClimate permutation: its map with the header row, or the foam
        // dummy while off.
        set(93, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // oceanClimate (RGBA32F)
        // The water's mirror view (no ray query; VulkanCoreMirror.cpp): its
        // camera block and its G-buffer, which the water's reflection marches.
        // Always bound: the all-zero block (no mirror) and this view's own
        // G-buffer as stand-ins, and read only by the no-ray-query shade.
        set(94, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);         // GpuWaterMirrorUbo
        set(95, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // mirror gbuf normal+rough
        set(96, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // mirror gbuf depth
        set(97, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // mirror gbuf ids
        set(98, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // mirror gbuf albedo+metal
        // A SOLVED density volume's temperature (ParticleField::GridSmoke),
        // kelvin, r16f, LINEAR: its glow takes the voxel's own temperature
        // where a particle field's takes the height ramp. The r16f dummy in
        // every slot that is not a solved volume.
        set(99, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); // particle density temperatures...
        b[nb - 1].descriptorCount = kMaxDensityVolumes;     // ...the density table's fixed-size array
        set(100, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);// probe depth atlas (ProbeGI, rg16f, LINEAR)
        // The cloud layer's noise volumes (cloud_layer.glsl), read by the cloud
        // march and shadow passes; a 1x1x1 stand-in until clouds are set.
        set(101, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);// cloud shape noise (rg16f 3D, mipped, REPEAT)
        set(102, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);// cloud detail noise (r8 3D, mipped, REPEAT)
        // The cloud panorama (cloud_sky.comp writes 103 with 104 as its history;
        // the shade's reflections and see-through rays read 105).
        set(103, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);         // cloud sky CUR (rgba16f, all levels)
        set(104, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);// PREV cloud sky (other fif)
        set(105, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);// cloud sky CUR (LINEAR)
        // The half-res GI gather's rays (gi_gather.comp): written by
        // it and loaded by the shade's kGiHalf permutation, in the same frame.
        set(106, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);         // giHalf: the light (rgba16f)
        set(107, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);         // giHalfDir: where it came from (rgba8 snorm)
        set(108, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);         // giGuide CUR: the light by direction, per tile (r16f)
        set(109, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);// PREV giGuide (other fif)
        set(110, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);// the ocean's middle cascade, slope moments (rgba16f, mipped)

        // Exact fit is the contract: a new binding must bump
        // kDeferredBindingCount, and rewriteDescriptors must gain the matching
        // write. Under-filling would leave a zero-initialised (invalid) binding
        // in the layout, so this is checked in both directions.
        if (nb != (rt ? b.size() : b.size() - 1)) {
            throw std::runtime_error("[VulkanRenderer] deferred shade binding table "
                                     "does not match kDeferredBindingCount");
        }

        VkDescriptorSetLayoutCreateInfo dlci{};
        dlci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dlci.bindingCount = nb;
        dlci.pBindings = b.data();
        check(vkCreateDescriptorSetLayout(d, &dlci, nullptr, &dsLayout_),
              "vkCreateDescriptorSetLayout(deferred)");

        // Derive the descriptor-pool sizes straight from the bindings above:
        // one entry per distinct type, summing descriptorCount × framesInFlight.
        // The bindless array at b[11] contributes kMaxMaterialTextures on its
        // own. These replaced hand-summed counts, and unlike them can never
        // fall out of step with the table as bindings are added.
        poolSizes_.clear();
        for (uint32_t i = 0; i < dlci.bindingCount; ++i) {
            const VkDescriptorType t = b[i].descriptorType;
            const uint32_t add = b[i].descriptorCount * framesInFlight_;
            auto it = std::find_if(poolSizes_.begin(), poolSizes_.end(),
                                   [t](const VkDescriptorPoolSize& s) { return s.type == t; });
            if (it == poolSizes_.end()) poolSizes_.push_back({t, add});
            else                        it->descriptorCount += add;
        }

        VkPushConstantRange pc{};
        pc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pc.offset = 0;
        pc.size = sizeof(ShadePush);
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsLayout_;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pc;
        check(vkCreatePipelineLayout(d, &plci, nullptr, &pipeLayout_),
              "vkCreatePipelineLayout(deferred)");

        // The two traced stages' SPIR-V: the ray-query blobs, or their
        // no-ray-query variants (froxel_inject traces nothing: one blob).
        struct Spv {
            const uint32_t* words;
            size_t count;
        };
        const auto spv = [](const auto& blob) { return Spv{blob, std::size(blob)}; };
        const Spv shadeSpv    = rt ? spv(kDeferredShadeCompSpv) : spv(kDeferredShadeNoRtCompSpv);
        shadeModuleRt_        = rt;
        const Spv froxelSpv   = spv(kFroxelInjectCompSpv);
        const Spv particleSpv = rt ? spv(kParticleLightCompSpv) : spv(kParticleLightNoRtCompSpv);

        VkShaderModuleCreateInfo smci{};
        smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        // Render-graph declarations (see declare): one reflection per Stage.
        {
            auto merge = [](std::vector<SpirvBinding> a, const std::vector<SpirvBinding>& b) {
                for (const auto& x : b) {
                    bool found = false;
                    for (auto& y : a) {
                        if (y.set == x.set && y.binding == x.binding) {
                            y.read  = y.read || x.read;
                            y.write = y.write || x.write;
                            found   = true;
                        }
                    }
                    if (!found) a.push_back(x);
                }
                return a;
            };
            refl_[static_cast<int>(Stage::Shade)]           = reflectSpirvBindings(shadeSpv.words, shadeSpv.count);
            if (rt) {
                auto& shade = refl_[static_cast<int>(Stage::Shade)];
                shade       = merge(merge(std::move(shade), reflectSpirvBindings(kFastSunCompSpv)), reflectSpirvBindings(kFastSunEvenCompSpv));
                shade       = merge(merge(std::move(shade), reflectSpirvBindings(kFastMetalCompSpv)), reflectSpirvBindings(kFastMetalEvenCompSpv));
            }
            refl_[static_cast<int>(Stage::FilterComposite)] = merge(reflectSpirvBindings(kDeferredGiFilterCompSpv),
                                                                    reflectSpirvBindings(kDeferredReflFilterCompSpv));
            refl_[static_cast<int>(Stage::ClusterBuild)]    = reflectSpirvBindings(kClusterBuildCompSpv);
            refl_[static_cast<int>(Stage::Froxels)]         = merge(reflectSpirvBindings(froxelSpv.words, froxelSpv.count),
                                                                    reflectSpirvBindings(kFroxelIntegrateCompSpv));
            refl_[static_cast<int>(Stage::CloudMarch)]      = reflectSpirvBindings(kCloudMarchCompSpv);
            refl_[static_cast<int>(Stage::CloudShadow)]     = reflectSpirvBindings(kCloudShadowCompSpv);
            refl_[static_cast<int>(Stage::CloudSky)]        = reflectSpirvBindings(kCloudSkyCompSpv);
            if (rt) refl_[static_cast<int>(Stage::Rtao)] = reflectSpirvBindings(kRtaoCompSpv);
            if (rt) refl_[static_cast<int>(Stage::FogMarch)] = reflectSpirvBindings(kFogMarchCompSpv);
            if (rt) refl_[static_cast<int>(Stage::GiGather)] = reflectSpirvBindings(kGiGatherCompSpv);
            if (rt) refl_[static_cast<int>(Stage::FastLight)] = merge(reflectSpirvBindings(kFastLightCompSpv), reflectSpirvBindings(kFastLightEvenCompSpv));
            if (rt) refl_[static_cast<int>(Stage::RiverNet)] = reflectSpirvBindings(kRiverNetCompSpv);
            refl_[static_cast<int>(Stage::ParticleLight)]   = reflectSpirvBindings(particleSpv.words, particleSpv.count);
        }
        // The shade's modules: the one that shades any pixel, and where rays are
        // traced one for each pixel class (recordSorted), and the fast mode's.
        std::array<std::array<Spv, kShadeKernelCount>, 2> shadeSpvs{};
        shadeSpvs[0][kShadeClassAll] = shadeSpv;
        if (rt) {
            shadeSpvs[0][kShadeClassSky]     = spv(kDeferredShadeSkyCompSpv);
            shadeSpvs[0][kShadeClassMatte]   = spv(kDeferredShadeMatteCompSpv);
            shadeSpvs[0][kShadeClassGlossy]  = spv(kDeferredShadeGlossyCompSpv);
            shadeSpvs[0][kShadeClassWater]   = spv(kDeferredShadeWaterCompSpv);
            shadeSpvs[0][kShadeClassSpecial] = spv(kDeferredShadeSpecialCompSpv);
            shadeSpvs[0][kShadeKernelTrace]  = spv(kGiTraceCompSpv);
            shadeSpvs[1][kShadeClassSky]     = spv(kDeferredShadeFastSkyCompSpv);
            shadeSpvs[1][kShadeClassMatte]   = spv(kDeferredShadeFastMatteCompSpv);
            shadeSpvs[1][kShadeClassWater]   = spv(kDeferredShadeFastWaterCompSpv);
            shadeSpvs[1][kShadeKernelWaterHits] = spv(kDeferredShadeWaterCompSpv);
        }
        for (std::size_t row = 0; row < shadeSpvs.size(); ++row) {
            for (std::size_t i = 0; i < kShadeKernelCount; ++i) {
                const Spv& module = shadeSpvs[row][i];
                if (module.words == nullptr) continue;
                smci.codeSize = module.count * sizeof(uint32_t);
                smci.pCode    = module.words;
                check(vkCreateShaderModule(d, &smci, nullptr, &shadeMods_[row][i]), "vkCreateShaderModule(deferred_shade)");
                const uint32_t constants = reflectSpecConstants(module.words, module.count);
                for (std::size_t c = 0; c < kShadeConstantBits.size(); ++c) {
                    if ((constants & (1u << c)) != 0u) shadeKeyBits_[row][i] |= kShadeConstantBits[c];
                }
                if (row == 1u) shadeKeyBits_[row][i] |= kShadeKeyFast;
            }
        }
        shadeKeyBits_[0][kShadeClassAll] = ~0ull;

        // The shade itself is not built here. recordDispatch picks a
        // specialization permutation per (flags & specMask_, probe state) and
        // builds it on first use from the module kept below; specMask_ always
        // holds kShadeSpecMsaa, so with no knob set that is one pipeline per
        // G-buffer sample count in use. Two diagnostics extend it, for what the
        // kernel's size costs in registers and time:
        //   THREEPP_VK_SHADE_SPEC_MASK=<bits> (decimal or 0x hex): more pc.flags
        //     bits made compile-time, so the driver drops the code they turn off.
        //     ORed onto kShadeSpecMsaa; it cannot take the MSAA bits out.
        //   THREEPP_VK_SHADE_SPEC_PROBE=1: the probe GI gate made compile-time.
        specMask_  = kShadeSpecMsaa | static_cast<uint32_t>(env::integer("THREEPP_VK_SHADE_SPEC_MASK", 0).value_or(0));
        specProbe_ = env::flag("THREEPP_VK_SHADE_SPEC_PROBE");

        // The secondary passes on the shade's set and push range: the GI SVGF
        // and reflection gloss filters (formerly the two channels of
        // deferred_denoise), the clustered light culling, the froxel inject +
        // integrate, the half-res cloud march and the cloud shadow map.
        queueComputePipeline(ctx_, giFilterPipe_, pipeLayout_, kDeferredGiFilterCompSpv,
                             sizeof(kDeferredGiFilterCompSpv), "deferred_gi_filter");
        queueComputePipeline(ctx_, reflFilterPipe_, pipeLayout_, kDeferredReflFilterCompSpv,
                             sizeof(kDeferredReflFilterCompSpv), "deferred_refl_filter");
        queueComputePipeline(ctx_, clusterPipe_, pipeLayout_, kClusterBuildCompSpv,
                             sizeof(kClusterBuildCompSpv), "cluster_build");
        queueComputePipeline(ctx_, froxelInjectPipe_, pipeLayout_, froxelSpv.words,
                             froxelSpv.count * sizeof(uint32_t), "froxel_inject");
        queueComputePipeline(ctx_, froxelIntegratePipe_, pipeLayout_, kFroxelIntegrateCompSpv,
                             sizeof(kFroxelIntegrateCompSpv), "froxel_integrate");
        queueComputePipeline(ctx_, cloudMarchPipe_, pipeLayout_, kCloudMarchCompSpv,
                             sizeof(kCloudMarchCompSpv), "cloud_march");
        queueComputePipeline(ctx_, cloudShadowPipe_, pipeLayout_, kCloudShadowCompSpv,
                             sizeof(kCloudShadowCompSpv), "cloud_shadow");
        queueComputePipeline(ctx_, cloudSkyPipe_, pipeLayout_, kCloudSkyCompSpv,
                             sizeof(kCloudSkyCompSpv), "cloud_sky");

        // Half-res ray-traced AO + bent normals (rtao.comp), the pixels' sort
        // (shade_sort.comp), the light points of an emitter list
        // (emitter_points.comp) and the half-res sun fog march, on the same set and
        // push range. Not without ray query: they stay null and are never
        // recorded (the shade's AO term is then 1).
        if (rt) {
            queueComputePipeline(ctx_, rtaoPipe_, pipeLayout_, kRtaoCompSpv, sizeof(kRtaoCompSpv), "rtao");
            queueComputePipeline(ctx_, sortPipe_, pipeLayout_, kShadeSortCompSpv, sizeof(kShadeSortCompSpv), "shade_sort");
            queueComputePipeline(ctx_, lightPointsPipe_, pipeLayout_, kEmitterPointsCompSpv,
                                 sizeof(kEmitterPointsCompSpv), "emitter_points");
            queueComputePipeline(ctx_, fogMarchPipe_, pipeLayout_, kFogMarchCompSpv,
                                 sizeof(kFogMarchCompSpv), "fog_march");
            queueComputePipeline(ctx_, riverNetPipe_, pipeLayout_, kRiverNetCompSpv,
                                 sizeof(kRiverNetCompSpv), "river_net");
            // The half-res GI gather and the fast mode's six are compiled when
            // they are first asked for (rayKernelReady, rayKernelPipeline).
            const auto rayModule = [d](RayKernel& k, const uint32_t* code, std::size_t bytes) {
                VkShaderModuleCreateInfo ci{};
                ci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                ci.codeSize = bytes;
                ci.pCode    = code;
                check(vkCreateShaderModule(d, &ci, nullptr, &k.mod), "vkCreateShaderModule(ray kernel)");
            };
            rayModule(giGather_, kGiGatherCompSpv, sizeof(kGiGatherCompSpv));
            rayModule(fastLight_, kFastLightCompSpv, sizeof(kFastLightCompSpv));
            rayModule(fastLightEven_, kFastLightEvenCompSpv, sizeof(kFastLightEvenCompSpv));
            rayModule(fastSun_, kFastSunCompSpv, sizeof(kFastSunCompSpv));
            rayModule(fastSunEven_, kFastSunEvenCompSpv, sizeof(kFastSunEvenCompSpv));
            rayModule(fastMetal_, kFastMetalCompSpv, sizeof(kFastMetalCompSpv));
            rayModule(fastMetalEven_, kFastMetalEvenCompSpv, sizeof(kFastMetalEvenCompSpv));
        }

        // Particle billboard lighting — set 0 is the shared deferred set; set 1
        // is the caller-owned particle IO pair (centers in, light/fog out), so
        // this one needs its own two-set pipeline layout + small push block.
        {
            VkDescriptorSetLayoutBinding iob[2]{};
            for (uint32_t i = 0; i < 2; ++i) {
                iob[i].binding         = i;
                iob[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                iob[i].descriptorCount = 1;
                iob[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo iolci{};
            iolci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            iolci.bindingCount = 2;
            iolci.pBindings    = iob;
            check(vkCreateDescriptorSetLayout(d, &iolci, nullptr, &particleIoLayout_),
                  "vkCreateDescriptorSetLayout(particleIo)");

            VkPushConstantRange ppc{};
            ppc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            ppc.offset     = 0;
            ppc.size       = 20;// count, centerBase, clusterLightCount, flags, envMipCount
            const VkDescriptorSetLayout pls[2] = {dsLayout_, particleIoLayout_};
            VkPipelineLayoutCreateInfo pplci{};
            pplci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pplci.setLayoutCount         = 2;
            pplci.pSetLayouts            = pls;
            pplci.pushConstantRangeCount = 1;
            pplci.pPushConstantRanges    = &ppc;
            check(vkCreatePipelineLayout(d, &pplci, nullptr, &particlePipeLayout_),
                  "vkCreatePipelineLayout(particle_light)");

            queueComputePipeline(ctx_, particleLightPipe_, particlePipeLayout_, particleSpv.words,
                                 particleSpv.count * sizeof(uint32_t), "particle_light");
        }
    }

    void DeferredShade::createDescriptorPool() {
        // poolSizes_ was derived from the set-layout bindings in createPipeline
        // (which runs first), so it always matches them exactly.
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = framesInFlight_;
        dpci.poolSizeCount = static_cast<uint32_t>(poolSizes_.size());
        dpci.pPoolSizes    = poolSizes_.data();
        check(vkCreateDescriptorPool(ctx_.device(), &dpci, nullptr, &descPool_),
              "vkCreateDescriptorPool(deferred)");

        std::vector<VkDescriptorSetLayout> layouts(framesInFlight_, dsLayout_);
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = descPool_;
        ai.descriptorSetCount = framesInFlight_;
        ai.pSetLayouts        = layouts.data();
        sets_.resize(framesInFlight_);
        check(vkAllocateDescriptorSets(ctx_.device(), &ai, sets_.data()),
              "vkAllocateDescriptorSets(deferred)");
    }

    void DeferredShade::rewriteDescriptors(const DescriptorWriteInputs& in, int onlyFrame) {
        for (uint32_t f = 0; f < framesInFlight_; ++f) {
            // Per-FIF refresh: skip every slot but the requested one. The "prev"
            // bindings below still read the OTHER slot's views (stable image
            // handles) — only THIS slot's descriptor SET is written, which is
            // safe because its fence has signaled.
            if (onlyFrame >= 0 && f != static_cast<uint32_t>(onlyFrame)) continue;
            VkDescriptorBufferInfo camInfo{};
            camInfo.buffer = in.cameraUbo[f];
            camInfo.offset = 0;
            camInfo.range  = VK_WHOLE_SIZE;
            VkDescriptorBufferInfo lightInfo{};
            lightInfo.buffer = in.lightsUbo[f];
            lightInfo.offset = 0;
            lightInfo.range  = VK_WHOLE_SIZE;

            auto sampled = [&](VkImageView v, VkSampler s) {
                VkDescriptorImageInfo i{};
                i.sampler     = s;
                i.imageView   = v;
                i.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                return i;
            };
            VkDescriptorImageInfo envInfo    = sampled(in.envView, in.envSampler);
            VkDescriptorImageInfo normalInfo = sampled(in.gbufNormal[f], gbufSampler_);
            VkDescriptorImageInfo idsInfo    = sampled(in.gbufIds[f], gbufSampler_);
            VkDescriptorImageInfo albInfo    = sampled(in.gbufAlbedo[f], gbufSampler_);
            VkDescriptorImageInfo uvInfo     = sampled(in.gbufUv[f], gbufSampler_);
            // Depth rests in DEPTH_STENCIL_READ_ONLY_OPTIMAL (the G-buffer render
            // pass's finalLayout for the depth attachment), not SHADER_READ_ONLY.
            VkDescriptorImageInfo depthInfo{};
            depthInfo.sampler     = gbufSampler_;
            depthInfo.imageView   = in.gbufDepth[f];
            depthInfo.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

            VkDescriptorImageInfo outInfo{};
            outInfo.imageView   = in.sceneHdr[f];
            outInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorImageInfo indInfo{};
            indInfo.imageView   = in.indirect[f];
            indInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorImageInfo momCurInfo{};// SVGF E[L²] accumulator (this frame) — storage r/w
            momCurInfo.imageView   = in.momentsSq[f];
            momCurInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorImageInfo atrAInfo{};// SVGF à-trous ping-pong A — storage
            atrAInfo.imageView   = in.atrousA[f];
            atrAInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo atrBInfo{};// SVGF à-trous ping-pong B — storage
            atrBInfo.imageView   = in.atrousB[f];
            atrBInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo reflInfo{};// sharp mirror-ray reflection radiance — storage
            reflInfo.imageView   = in.reflect[f];
            reflInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo prevReflInfo{};// PREV reflect (other fif) — sampled in GENERAL for temporal AA
            prevReflInfo.sampler     = gbufSampler_;
            prevReflInfo.imageView   = in.reflect[(f + 1u) % framesInFlight_];
            prevReflInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo reflAuxInfo{};// reflection-denoiser auxiliary — storage (mirrors reflInfo)
            reflAuxInfo.imageView   = in.reflAux[f];
            reflAuxInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo prevReflAuxInfo{};// PREV reflAux (other fif) — sampled in GENERAL (mirrors prevReflInfo)
            prevReflAuxInfo.sampler     = gbufSampler_;
            prevReflAuxInfo.imageView   = in.reflAux[(f + 1u) % framesInFlight_];
            prevReflAuxInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorBufferInfo fogInfo{};// scene fog UBO
            fogInfo.buffer = in.fogBuf[f];
            fogInfo.offset = 0;
            fogInfo.range  = in.fogRange;

            // GI reproject inputs. prevIndirect = the OTHER frame-in-flight's
            // indirect image — holds last frame's accumulated GI (a 1-frame
            // history; the 2 per-frame indirect images alternate as a ping-pong).
            // Sampled in GENERAL (it's a storage image with SAMPLED usage added).
            // motion = this frame's motion vec; normalPrev = the other index's
            // world-space NORMALS (1-frame, for the GEOMETRIC disocclusion reset).
            // NOT prev-IDs: instanceCustomIndex is the per-frame draw-list index,
            // so it shifts whenever objects spawn/despawn (e.g. firing adds a
            // tracer → every ID renumbers → an ID-based disocclusion false-fires
            // globally → GI reset). World normals don't shift on re-sort and are
            // camera-independent (no false reset on camera motion either).
            const uint32_t pf = (f + 1u) % framesInFlight_;
            VkDescriptorImageInfo prevIndInfo{};
            prevIndInfo.sampler     = gbufSampler_;
            prevIndInfo.imageView   = in.indirect[pf];
            prevIndInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo prevMomInfo{};// PREV E[L²] (other fif) — sampled in GENERAL for the SVGF reproject
            prevMomInfo.sampler     = gbufSampler_;
            prevMomInfo.imageView   = in.momentsSq[pf];
            prevMomInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo depthPrevInfo{};// PREV depth (other fif) — depth-discontinuity disocclusion
            depthPrevInfo.sampler     = gbufSampler_;
            depthPrevInfo.imageView   = in.gbufDepth[pf];
            depthPrevInfo.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            VkDescriptorImageInfo motionInfo     = sampled(in.gbufMotion[f], gbufSampler_);
            VkDescriptorImageInfo normalPrevInfo = sampled(in.gbufNormal[pf], gbufSampler_);
            // PREV ids (other fif) — the GI reproject's moving-mesh trailing-edge
            // guard. The ID-based disocclusion the comment above rejects stays
            // rejected: the guard compares the STABLE per-object id (.y) and the
            // prev texel's own moved-sticky bit (.z, kInstFlagMoving), both
            // identity-stable, so a draw-list renumber (topology rebuild, terrain
            // tile streaming) can't false-reset, and a static scene never fires
            // it (no moved bit).
            VkDescriptorImageInfo idsPrevInfo    = sampled(in.gbufIds[pf], gbufSampler_);

            // Ocean textures stay in GENERAL (written by the FFT compute
            // passes, sampled here).
            VkDescriptorImageInfo oceanFineInfo{};
            oceanFineInfo.sampler     = in.oceanFineSampler;
            oceanFineInfo.imageView   = in.oceanFineView;
            oceanFineInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorBufferInfo matInfo{};
            matInfo.buffer = in.materialBuf[f];
            matInfo.offset = 0;
            matInfo.range  = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo geomInfo{};
            geomInfo.buffer = in.geomDescBuf[f];// per-FIF ring (lean patches flush per slot)
            geomInfo.offset = 0;
            geomInfo.range  = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo emInfo{};
            emInfo.buffer = in.emissiveTriBuf[f];// per-frame (can grow → rewriteEmissive)
            emInfo.offset = 0;
            emInfo.range  = VK_WHOLE_SIZE;

            // TLAS for the shadow rays. The handle must outlive vkUpdateDescriptorSets,
            // so copy it locally and point the AS-write extension struct at it.
            VkAccelerationStructureKHR tlasLocal = in.tlas;
            VkWriteDescriptorSetAccelerationStructureKHR asInfo{};
            asInfo.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
            asInfo.accelerationStructureCount = 1;
            asInfo.pAccelerationStructures = &tlasLocal;


            // Blue-noise tile — NEAREST sampler (gbufSampler_): the shader computes
            // exact texel-center UVs, so no filtering is wanted. SHADER_READ_ONLY.
            VkDescriptorImageInfo bnInfo = sampled(in.blueNoise, gbufSampler_);

            // Probe GI (bindings 36/37/54) — SH store + per-frame grid UBO +
            // Chebyshev depth store.
            VkDescriptorBufferInfo probeShInfo{};
            probeShInfo.buffer = in.probeShBuf;
            probeShInfo.offset = 0;
            probeShInfo.range  = VK_WHOLE_SIZE;
            VkDescriptorBufferInfo probeGridInfo{};
            probeGridInfo.buffer = in.probeGridUbo[f];
            probeGridInfo.offset = 0;
            probeGridInfo.range  = VK_WHOLE_SIZE;
            VkDescriptorBufferInfo probeDepthInfo{};
            probeDepthInfo.buffer = in.probeDepthBuf;
            probeDepthInfo.offset = 0;
            probeDepthInfo.range  = VK_WHOLE_SIZE;

            // Raster camera UBO (binding 57) — cloud_march.comp reprojects
            // against last frame's view-proj (rcam.prevVP).
            VkDescriptorBufferInfo rcamInfo{};
            rcamInfo.buffer = in.rasterCamUbo[f];
            rcamInfo.offset = 0;
            rcamInfo.range  = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo cloudInfo{};// volumetric cloud-layer UBO (binding 58)
            cloudInfo.buffer = in.cloudUbo[f];
            cloudInfo.offset = 0;
            cloudInfo.range  = in.cloudRange;

            // Half-res cloud march (bindings 59-63): CUR color/aux (storage
            // write), PREV color/aux (other fif, sampled LINEAR for the
            // reprojection tap), and CUR color again (sampled LINEAR — the
            // shade's bilinear upsample). All GENERAL (storage images).
            VkDescriptorImageInfo cloudColorInfo{};
            cloudColorInfo.imageView   = in.cloudColor[f];
            cloudColorInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo cloudColorPrevInfo{};
            cloudColorPrevInfo.sampler     = lutSampler_;
            cloudColorPrevInfo.imageView   = in.cloudColor[pf];
            cloudColorPrevInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo cloudColorTexInfo{};
            cloudColorTexInfo.sampler     = lutSampler_;
            cloudColorTexInfo.imageView   = in.cloudColor[f];
            cloudColorTexInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo cloudAuxInfo{};
            cloudAuxInfo.imageView   = in.cloudAux[f];
            cloudAuxInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo cloudAuxPrevInfo{};
            cloudAuxPrevInfo.sampler     = lutSampler_;
            cloudAuxPrevInfo.imageView   = in.cloudAux[pf];
            cloudAuxPrevInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo cloudAuxTexInfo{};
            cloudAuxTexInfo.sampler     = lutSampler_;// texelFetch — filter irrelevant
            cloudAuxTexInfo.imageView   = in.cloudAux[f];
            cloudAuxTexInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            // Cloud shadow map (bindings 64/65): storage write (shadow pass) +
            // LINEAR sampled read (surface/froxel/water sun visibility). GENERAL.
            VkDescriptorImageInfo cloudShadowInfo{};
            cloudShadowInfo.imageView   = in.cloudShadow[f];
            cloudShadowInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo cloudShadowTexInfo{};
            cloudShadowTexInfo.sampler     = lutSampler_;
            cloudShadowTexInfo.imageView   = in.cloudShadow[f];
            cloudShadowTexInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            // MSAA raw raster attachments (dispatch B). Bound as plain
            // SHADER_READ_ONLY combined-image-samplers — texelFetch with an
            // explicit sample index needs no special layout beyond what
            // every other sampled G-buffer view already uses.
            VkDescriptorImageInfo normalMsInfo = sampled(in.gbufNormalMS[f], gbufSampler_);
            VkDescriptorImageInfo idsMsInfo    = sampled(in.gbufIdsMS[f],    gbufSampler_);
            VkDescriptorImageInfo albMsInfo    = sampled(in.gbufAlbedoMS[f], gbufSampler_);
            VkDescriptorImageInfo uvMsInfo     = sampled(in.gbufUvMS[f],     gbufSampler_);

            // Denoised direct-shadow channel. shadowVis ping-pongs across the
            // frames-in-flight exactly like indirect: CUR = storage write,
            // PREV = the other index sampled in GENERAL (reproject history).
            VkDescriptorImageInfo shadowVisInfo{};
            shadowVisInfo.imageView   = in.shadowVis[f];
            shadowVisInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo prevShadowVisInfo{};
            prevShadowVisInfo.sampler     = gbufSampler_;
            prevShadowVisInfo.imageView   = in.shadowVis[pf];
            prevShadowVisInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo directUInfo{};
            directUInfo.imageView   = in.directU[f];
            directUInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo demodColorInfo{};
            demodColorInfo.imageView   = in.demodColor[f];
            demodColorInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo shadowAtrAInfo{};
            shadowAtrAInfo.imageView   = in.shadowAtrousA[f];
            shadowAtrAInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo shadowAtrBInfo{};
            shadowAtrBInfo.imageView   = in.shadowAtrousB[f];
            shadowAtrBInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo depthMsInfo{};// depth MS rests DEPTH_STENCIL_READ_ONLY, like the resolved depth
            depthMsInfo.sampler     = gbufSampler_;
            depthMsInfo.imageView   = in.gbufDepthMS[f];
            depthMsInfo.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

            // Clustered lights: per-cell index grid + the uncapped light list.
            VkDescriptorBufferInfo clusterGridInfo{};
            clusterGridInfo.buffer = in.clusterGrid[f];
            clusterGridInfo.offset = 0;
            clusterGridInfo.range  = VK_WHOLE_SIZE;
            VkDescriptorBufferInfo clusterLightsInfo{};
            clusterLightsInfo.buffer = in.clusterLights[f];
            clusterLightsInfo.offset = 0;
            clusterLightsInfo.range  = VK_WHOLE_SIZE;

            // Froxel volumetrics: scatter CUR (storage) + PREV (sampled, other
            // fif — temporal EMA) + LUT (storage write / LINEAR sampled read).
            VkDescriptorImageInfo froxelScatterInfo{};
            froxelScatterInfo.imageView   = in.froxelScatter[f];
            froxelScatterInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo froxelScatterPrevInfo{};
            froxelScatterPrevInfo.sampler     = gbufSampler_;
            froxelScatterPrevInfo.imageView   = in.froxelScatter[pf];
            froxelScatterPrevInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo froxelLutInfo{};
            froxelLutInfo.imageView   = in.froxelLut[f];
            froxelLutInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo froxelLutTexInfo{};
            froxelLutTexInfo.sampler     = lutSampler_;
            froxelLutTexInfo.imageView   = in.froxelLut[f];
            froxelLutTexInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            // One write per layout binding (same exact-fit contract as the
            // layout table in createPipeline); .at() turns an index that ran
            // past the end from a stack smash into a throw.
            std::array<VkWriteDescriptorSet, kDeferredBindingCount> w{};
            auto setw = [&](int n, uint32_t bind, VkDescriptorType t,
                            const VkDescriptorImageInfo* img, const VkDescriptorBufferInfo* buf) {
                auto& e = w.at(static_cast<size_t>(n));
                e.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                e.dstSet = sets_[f];
                e.dstBinding = bind;
                e.descriptorCount = 1;
                e.descriptorType = t;
                e.pImageInfo = img;
                e.pBufferInfo = buf;
            };
            setw(0, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         nullptr, &camInfo);
            setw(1, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         nullptr, &lightInfo);
            setw(2, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &envInfo,    nullptr);
            setw(3, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normalInfo, nullptr);
            setw(4, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo,  nullptr);
            setw(5, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &idsInfo,    nullptr);
            setw(6, 6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &albInfo,    nullptr);
            setw(7, 7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &outInfo,    nullptr);
            setw(8, 8, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nullptr, nullptr);
            w[8].pNext = &asInfo;
            setw(9, 9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,        nullptr, &matInfo);
            setw(10, 10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &geomInfo);
            // Bindless material-texture array — a single array write of the
            // whole array (descriptorCount = materialTexCount == kMaxMaterialTextures).
            w[11].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[11].dstSet          = sets_[f];
            w[11].dstBinding      = 11;
            w[11].dstArrayElement = 0;
            w[11].descriptorCount = in.materialTexCount;
            w[11].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w[11].pImageInfo      = in.materialTex;
            setw(12, 12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &emInfo);
            setw(13, 13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &oceanFineInfo, nullptr);
            setw(14, 15, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &uvInfo, nullptr);
            setw(15, 16, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &indInfo, nullptr);
            setw(16, 17, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &prevIndInfo, nullptr);
            setw(17, 18, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &motionInfo,  nullptr);
            setw(18, 19, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normalPrevInfo, nullptr);
            setw(19, 20, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &momCurInfo,    nullptr);
            setw(20, 21, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &prevMomInfo,   nullptr);
            setw(21, 22, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &atrAInfo,      nullptr);
            setw(22, 23, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &atrBInfo,      nullptr);
            setw(23, 24, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthPrevInfo, nullptr);
            setw(24, 25, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &reflInfo,      nullptr);
            setw(25, 26, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &prevReflInfo,  nullptr);
            setw(26, 31, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &reflAuxInfo,     nullptr);
            setw(27, 32, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &prevReflAuxInfo, nullptr);
            setw(28, 33, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         nullptr,          &fogInfo);
            setw(29, 35, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &bnInfo,          nullptr);
            setw(30, 36, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr,          &probeShInfo);
            setw(31, 37, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         nullptr,          &probeGridInfo);
            setw(32, 38, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normalMsInfo, nullptr);
            setw(33, 39, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthMsInfo,  nullptr);
            setw(34, 40, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &idsMsInfo,    nullptr);
            setw(35, 41, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &albMsInfo,    nullptr);
            setw(36, 42, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &uvMsInfo,     nullptr);
            setw(37, 43, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &shadowVisInfo,     nullptr);
            setw(38, 44, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &prevShadowVisInfo, nullptr);
            setw(39, 45, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &directUInfo,       nullptr);
            setw(40, 46, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &shadowAtrAInfo,    nullptr);
            setw(41, 47, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &shadowAtrBInfo,    nullptr);
            setw(42, 48, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr, &clusterGridInfo);
            setw(43, 49, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr, &clusterLightsInfo);
            setw(44, 50, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &froxelScatterInfo,     nullptr);
            setw(45, 51, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &froxelScatterPrevInfo, nullptr);
            setw(46, 52, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &froxelLutInfo,         nullptr);
            setw(47, 53, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &froxelLutTexInfo,      nullptr);
            setw(48, 54, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr, &probeDepthInfo);
            // (binding 56 retired with the hybrid SSR — write indices stay
            // dense while binding numbers jump to 57; 55 = PREV ids, written
            // at index 65 below.)
            setw(49, 57, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         nullptr, &rcamInfo);
            setw(50, 58, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         nullptr, &cloudInfo);
            setw(51, 59, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &cloudColorInfo,     nullptr);
            setw(52, 60, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cloudColorPrevInfo, nullptr);
            setw(53, 61, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cloudColorTexInfo,  nullptr);
            setw(54, 62, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &cloudAuxInfo,       nullptr);
            setw(55, 63, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cloudAuxPrevInfo,   nullptr);
            setw(56, 64, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &cloudShadowInfo,    nullptr);
            setw(57, 65, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cloudShadowTexInfo, nullptr);
            setw(58, 66, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cloudAuxTexInfo,    nullptr);
            setw(59, 55, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &idsPrevInfo,        nullptr);
            // ParticleField density volumes: the whole fixed-size array in one
            // write (every slot valid — the caller fills unused ones with its
            // 1×1×1 dummy), plus the per-FIF box UBO.
            std::array<VkDescriptorImageInfo, kMaxDensityVolumes> pdInfos{};
            for (uint32_t i = 0; i < kMaxDensityVolumes; ++i) {
                pdInfos[i].sampler     = gbufSampler_;
                pdInfos[i].imageView   = (in.particleDensity && i < in.particleDensityCount)
                                                 ? in.particleDensity[i]
                                                 : VK_NULL_HANDLE;
                pdInfos[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            }
            w[60].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[60].dstSet          = sets_[f];
            w[60].dstBinding      = 67;
            w[60].dstArrayElement = 0;
            w[60].descriptorCount = kMaxDensityVolumes;
            w[60].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w[60].pImageInfo      = pdInfos.data();
            VkDescriptorBufferInfo pdUboInfo{};
            pdUboInfo.buffer = in.particleDensityUbo ? in.particleDensityUbo[f] : VK_NULL_HANDLE;
            pdUboInfo.offset = 0;
            pdUboInfo.range  = VK_WHOLE_SIZE;
            setw(61, 68, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &pdUboInfo);
            // The r16f mirrors — LINEAR (lutSampler_), unlike the integer
            // volumes above, which is the entire reason they exist.
            std::array<VkDescriptorImageInfo, kMaxDensityVolumes> pdLinInfos{};
            for (uint32_t i = 0; i < kMaxDensityVolumes; ++i) {
                pdLinInfos[i].sampler     = lutSampler_;
                pdLinInfos[i].imageView   = (in.particleDensityLin && i < in.particleDensityCount)
                                                    ? in.particleDensityLin[i]
                                                    : VK_NULL_HANDLE;
                pdLinInfos[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            }
            w[62].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[62].dstSet          = sets_[f];
            w[62].dstBinding      = 69;
            w[62].dstArrayElement = 0;
            w[62].descriptorCount = kMaxDensityVolumes;
            w[62].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w[62].pImageInfo      = pdLinInfos.data();
            // Splat reflection volumes: same whole-array-in-one-write shape as
            // the density table, LINEAR (lutSampler_) because the baked volume
            // is rgba16f and svLeg wants one hardware trilinear tap per step.
            // GENERAL for their whole life (SplatPass::Cloud::volume) and the
            // dummy is created in GENERAL too, so one layout covers live and
            // unused slots alike.
            std::array<VkDescriptorImageInfo, kMaxSplatVolumeSlots> svInfos{};
            for (uint32_t i = 0; i < kMaxSplatVolumeSlots; ++i) {
                svInfos[i].sampler     = lutSampler_;
                svInfos[i].imageView   = (in.splatVolume && i < in.splatVolumeCount)
                                                 ? in.splatVolume[i]
                                                 : VK_NULL_HANDLE;
                svInfos[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            }
            w[63].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[63].dstSet          = sets_[f];
            w[63].dstBinding      = 70;
            w[63].dstArrayElement = 0;
            w[63].descriptorCount = kMaxSplatVolumeSlots;
            w[63].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w[63].pImageInfo      = svInfos.data();
            VkDescriptorBufferInfo svUboInfo{};
            svUboInfo.buffer = in.splatVolumeUbo ? in.splatVolumeUbo[f] : VK_NULL_HANDLE;
            svUboInfo.offset = 0;
            svUboInfo.range  = VK_WHOLE_SIZE;
            setw(64, 71, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &svUboInfo);

            // Half-res RTAO (72-76). CUR pair are storage images the rtao pass
            // writes (no sampler). The PREV pair and CUR-sampled are read with
            // texelFetch, so their filter is irrelevant and gbufSampler_ just
            // matches the other gbuf taps. All GENERAL, like the clouds.
            VkDescriptorImageInfo rtaoCurInfo{};
            rtaoCurInfo.imageView   = in.rtao[f];
            rtaoCurInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo rtaoPrevInfo{};
            rtaoPrevInfo.sampler     = gbufSampler_;
            rtaoPrevInfo.imageView   = in.rtao[pf];
            rtaoPrevInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo rtaoCurSampledInfo{};
            rtaoCurSampledInfo.sampler     = gbufSampler_;
            rtaoCurSampledInfo.imageView   = in.rtao[f];
            rtaoCurSampledInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo rtaoAuxCurInfo{};
            rtaoAuxCurInfo.imageView   = in.rtaoAux[f];
            rtaoAuxCurInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo rtaoAuxPrevInfo{};
            rtaoAuxPrevInfo.sampler     = gbufSampler_;
            rtaoAuxPrevInfo.imageView   = in.rtaoAux[pf];
            rtaoAuxPrevInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            setw(65, 72, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &rtaoCurInfo,        nullptr);
            setw(66, 73, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &rtaoPrevInfo,       nullptr);
            setw(67, 74, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &rtaoCurSampledInfo, nullptr);
            setw(68, 75, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &rtaoAuxCurInfo,     nullptr);
            setw(69, 76, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &rtaoAuxPrevInfo,    nullptr);
            setw(70, 77, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &demodColorInfo,     nullptr);
            VkDescriptorImageInfo oceanWakeInfo{};
            oceanWakeInfo.sampler     = in.oceanWakeSampler;
            oceanWakeInfo.imageView   = in.oceanWakeView;
            oceanWakeInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            setw(71, 78, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &oceanWakeInfo,      nullptr);
            VkDescriptorImageInfo oceanRippleInfo{};
            oceanRippleInfo.sampler     = in.oceanRippleSampler;
            oceanRippleInfo.imageView   = in.oceanRippleView;
            oceanRippleInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            setw(72, 79, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &oceanRippleInfo,    nullptr);
            // Shadow maps (80-83): the maps or the dummies, in the layout the
            // shadow pass leaves them in.
            auto depthRO = [&](VkImageView v) {
                VkDescriptorImageInfo i{};
                i.sampler     = shadowSampler_;
                i.imageView   = v;
                i.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
                return i;
            };
            const VkDescriptorImageInfo smCascInfo  = depthRO(in.shadowCascades[f]);
            const VkDescriptorImageInfo smSpotInfo  = depthRO(in.shadowSpots[f]);
            const VkDescriptorImageInfo smPointInfo = depthRO(in.shadowPoints[f]);
            VkDescriptorBufferInfo smUboInfo{};
            smUboInfo.buffer = in.shadowUbo[f];
            smUboInfo.offset = 0;
            smUboInfo.range  = VK_WHOLE_SIZE;
            setw(73, 80, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &smCascInfo,  nullptr);
            setw(74, 81, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &smSpotInfo,  nullptr);
            setw(75, 82, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &smPointInfo, nullptr);
            setw(76, 83, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         nullptr, &smUboInfo);
            // The half-res fog march (84-86), ping-ponged like rtao.
            VkDescriptorImageInfo fogCurInfo{};
            fogCurInfo.imageView   = in.fogHalf[f];
            fogCurInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo fogPrevInfo{};
            fogPrevInfo.sampler     = lutSampler_;
            fogPrevInfo.imageView   = in.fogHalf[pf];
            fogPrevInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo fogCurSampledInfo{};
            fogCurSampledInfo.sampler     = gbufSampler_;
            fogCurSampledInfo.imageView   = in.fogHalf[f];
            fogCurSampledInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            setw(77, 84, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &fogCurInfo,        nullptr);
            setw(78, 85, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &fogPrevInfo,       nullptr);
            setw(79, 86, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &fogCurSampledInfo, nullptr);
            // DLSS Ray Reconstruction's guides (87-90), storage in GENERAL.
            VkDescriptorImageInfo rrInfo[4]{};
            const VkImageView* const rrViews[4] = {in.rrDiffuseAlbedo, in.rrSpecularAlbedo,
                                                   in.rrNormalRough, in.rrHitDist};
            for (uint32_t i = 0; i < 4; ++i) {
                rrInfo[i].imageView   = rrViews[i][f];
                rrInfo[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                setw(80 + static_cast<int>(i), 87u + i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &rrInfo[i], nullptr);
            }
            // Crest foam (91, 92): the foam texture in GENERAL like the other
            // dynamic ocean images, the baked pattern in SHADER_READ_ONLY.
            VkDescriptorImageInfo crestFoamInfo{};
            crestFoamInfo.sampler     = in.oceanCrestFoamSampler;
            crestFoamInfo.imageView   = in.oceanCrestFoamView;
            crestFoamInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorImageInfo crestPatternInfo{};
            crestPatternInfo.sampler     = in.crestFoamPatternSampler;
            crestPatternInfo.imageView   = in.crestFoamPatternView;
            crestPatternInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            setw(84, 91, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &crestFoamInfo,    nullptr);
            setw(85, 92, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &crestPatternInfo, nullptr);
            // The wave climate's map (93), in its own layout.
            VkDescriptorImageInfo climateInfo{};
            climateInfo.sampler     = in.oceanClimateSampler;
            climateInfo.imageView   = in.oceanClimateView;
            climateInfo.imageLayout = in.oceanClimateLayout;
            setw(86, 93, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &climateInfo, nullptr);
            // The water's mirror view (94-98): its camera block and G-buffer,
            // or the all-zero block and this view's own G-buffer.
            VkDescriptorBufferInfo mirrorUboInfo{};
            mirrorUboInfo.buffer = in.waterMirrorUbo[f];
            mirrorUboInfo.offset = 0;
            mirrorUboInfo.range  = VK_WHOLE_SIZE;
            const VkImageView* const mirrorViews[4] = {in.waterMirrorNormal, in.waterMirrorDepth,
                                                       in.waterMirrorIds, in.waterMirrorAlbedo};
            VkDescriptorImageInfo mirrorInfo[4]{};
            for (uint32_t i = 0; i < 4; ++i) {
                mirrorInfo[i].sampler     = gbufSampler_;
                mirrorInfo[i].imageView   = mirrorViews[i][f];
                mirrorInfo[i].imageLayout = i == 1 ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                   : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
            setw(87, 94, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &mirrorUboInfo);
            for (uint32_t i = 0; i < 4; ++i)
                setw(88 + static_cast<int>(i), 95u + i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &mirrorInfo[i], nullptr);
            // The solved volumes' temperatures (99): the density table's shape,
            // LINEAR like the r16f mirrors.
            std::array<VkDescriptorImageInfo, kMaxDensityVolumes> pdTempInfos{};
            for (uint32_t i = 0; i < kMaxDensityVolumes; ++i) {
                pdTempInfos[i].sampler     = lutSampler_;
                pdTempInfos[i].imageView   = (in.particleDensityTemp && i < in.particleDensityCount)
                                                     ? in.particleDensityTemp[i]
                                                     : VK_NULL_HANDLE;
                pdTempInfos[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            }
            w[92].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[92].dstSet          = sets_[f];
            w[92].dstBinding      = 99;
            w[92].dstArrayElement = 0;
            w[92].descriptorCount = kMaxDensityVolumes;
            w[92].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w[92].pImageInfo      = pdTempInfos.data();
            VkDescriptorImageInfo probeDepthAtlasInfo{lutSampler_, in.probeDepthAtlas, VK_IMAGE_LAYOUT_GENERAL};
            setw(93, 100, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &probeDepthAtlasInfo, nullptr);
            setw(94, 101, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &in.cloudShapeNoise, nullptr);
            setw(95, 102, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &in.cloudDetailNoise, nullptr);
            VkDescriptorImageInfo cloudSkyInfo{lutSampler_, in.cloudSky[f], VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo cloudSkyPrevInfo{lutSampler_, in.cloudSky[pf], VK_IMAGE_LAYOUT_GENERAL};
            setw(96, 103, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &cloudSkyInfo,     nullptr);
            setw(97, 104, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cloudSkyPrevInfo, nullptr);
            setw(98, 105, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cloudSkyInfo,     nullptr);
            VkDescriptorImageInfo giHalfInfo{VK_NULL_HANDLE, in.giHalf[f], VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo giHalfDirInfo{VK_NULL_HANDLE, in.giHalfDir[f], VK_IMAGE_LAYOUT_GENERAL};
            setw(99, 106, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &giHalfInfo,       nullptr);
            setw(100, 107, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,         &giHalfDirInfo,    nullptr);
            VkDescriptorImageInfo giGuideInfo{VK_NULL_HANDLE, in.giGuide[f], VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo giGuidePrevInfo{gbufSampler_, in.giGuide[pf], VK_IMAGE_LAYOUT_GENERAL};
            setw(101, 108, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &giGuideInfo,     nullptr);
            setw(102, 109, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &giGuidePrevInfo, nullptr);
            VkDescriptorImageInfo oceanMidInfo{in.oceanMidSampler, in.oceanMidView, VK_IMAGE_LAYOUT_GENERAL};
            setw(103, 110, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &oceanMidInfo, nullptr);
            // Without ray query the layout has no binding 8: drop its write.
            uint32_t writeCount = static_cast<uint32_t>(w.size());
            if (!ctx_.rayQuerySupported()) {
                std::rotate(w.begin() + 8, w.begin() + 9, w.end());
                --writeCount;
            }
            vulkan::updateDescriptorSets(ctx_.device(), writeCount, w.data(), 0, nullptr);
        }
    }

    void DeferredShade::rewriteEmissive(uint32_t frame, VkBuffer emissiveTriBuf) {
        VkDescriptorBufferInfo info{};
        info.buffer = emissiveTriBuf;
        info.offset = 0;
        info.range  = VK_WHOLE_SIZE;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = sets_[frame];
        w.dstBinding = 12;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &info;
        vulkan::updateDescriptorSets(ctx_.device(), 1, &w, 0, nullptr);
    }

    void DeferredShade::rewriteShadowMaps(uint32_t frame, VkImageView cascades, VkImageView spots,
                                          VkImageView points, VkBuffer ubo) {
        VkDescriptorImageInfo img[3]{};
        const VkImageView views[3] = {cascades, spots, points};
        for (int i = 0; i < 3; ++i) {
            img[i].sampler     = shadowSampler_;
            img[i].imageView   = views[i];
            img[i].imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        }
        VkDescriptorBufferInfo buf{};
        buf.buffer = ubo;
        buf.offset = 0;
        buf.range  = VK_WHOLE_SIZE;
        VkWriteDescriptorSet w[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            w[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet          = sets_[frame];
            w[i].dstBinding      = 80u + i;
            w[i].descriptorCount = 1;
            w[i].descriptorType  = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                         : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            w[i].pImageInfo      = i < 3 ? &img[i] : nullptr;
            w[i].pBufferInfo     = i < 3 ? nullptr : &buf;
        }
        vulkan::updateDescriptorSets(ctx_.device(), 4, w, 0, nullptr);
    }

    void DeferredShade::declare(rg::RenderGraph& graph, rg::PassBuilder& pass, Stage stage, uint32_t frame,
                                VkDescriptorSet particleIoSet) const {
        const auto& refl = refl_[static_cast<int>(stage)];
        declareDescriptorSet(graph, pass, sets_[frame], 0, refl, rg::kCompute);
        if (stage == Stage::ParticleLight && particleIoSet != VK_NULL_HANDLE) {
            declareDescriptorSet(graph, pass, particleIoSet, 1, refl, rg::kCompute);
        }
    }

    // The key of the frame's kernel: (flags & mask) | probe state << 32 | shadow
    // maps << 40 | the ray budget features << 41 | Ray Reconstruction << 45 | the
    // ocean's switches, each specialised only for a pipeline that has it on: chop
    // normals << 46 (spec constant 7), crest foam << 47 (8), wave reflections
    // << 56 (9) and the wave climate's two bits << 59 (12); a frame with no
    // rect light and no emitter << 48 (10); the half-res GI gather << 49 (13);
    // the pixel class << 50 (three bits, 0 for the kernel that shades any
    // pixel, see classKey); a list of emitters with light points << 53 (two bits,
    // 14); the fast mode << 57 (15, or a module of its own, see shadeRow); bits
    // 55, 58 and 61 to 63 are the other kernels' (RayKernel::job).
    // Built on first use (see createPipeline). With no knob set the key is the
    // MSAA code and the shadow mode alone, so an app holds one set of kernels per
    // G-buffer sample count and shadow mode its views use, and one more for each
    // set of ray-budget knobs it turns on.
    //
    // A compile takes up to a minute (the full kernel, two). On a canvas that shows
    // its frames a variant first needed mid-run comes from a worker thread, and
    // frames draw with the closest built kernel that can (standInCost) until it is
    // ready; a frame none can draw waits, as a headless canvas always does. The
    // worker does the cache lookups too: under the validation layer every create
    // call takes seconds, whatever serves it.
    uint64_t DeferredShade::shadeKey(uint32_t flags, const DispatchParams& p) const {
        const uint64_t probeState = specProbe_ ? (p.probeGi ? 2u : 1u) : 0u;
        const uint64_t general = static_cast<uint64_t>(flags & specMask_) | (probeState << 32u) |
                                 (p.shadowMaps ? kShadeKeyShadowMaps : 0ull) |
                                 (static_cast<uint64_t>(p.rayBudget & kRayBudgetAll) << kShadeKeyRayBudget) |
                                 (p.rayRecon ? kShadeKeyRayRecon : 0ull) |
                                 (p.oceanChopNormals ? kShadeKeyOceanChop : 0ull) |
                                 (p.oceanCrestFoam ? kShadeKeyCrestFoam : 0ull) |
                                 (p.oceanWaveReflections ? kShadeKeyWaveReflect : 0ull) |
                                 (static_cast<uint64_t>(p.oceanClimate & 3u) << kShadeKeyClimate) |
                                 (p.giHalf ? kShadeKeyGiHalf : 0ull) |
                                 (p.fast ? kShadeKeyFast : 0ull) |
                                 (drawsLightPoints(p) ? uint64_t{p.lightPoints} << kShadeKeyPointsAt : 0ull);
        // The lean kernel only where a variant compiles when it is asked for (a
        // headless canvas). Where frames draw while one compiles, lamps that
        // arrive after the first frame (a model loading in the background)
        // would stay dark until the full one was ready, so a window compiles
        // the full one from the start.
        return p.sceneBare && !ctx_.backgroundShadeCompile() ? general | kShadeKeyBare : general;
    }

    uint32_t DeferredShade::shadeRow(uint64_t key, uint32_t cls) const {
        return (key & kShadeKeyFast) != 0u && shadeMods_[1][cls] != VK_NULL_HANDLE ? 1u : 0u;
    }

    uint64_t DeferredShade::classKey(uint64_t key, uint32_t cls) const {
        return (key & shadeKeyBits_[shadeRow(key, cls)][cls]) | (static_cast<uint64_t>(cls) << kShadeKeyClass);
    }

    VkPipeline DeferredShade::readyShadePipeline(uint64_t key, uint32_t cls) {
        using State = BackgroundPipelines::State;
        const uint64_t want = classKey(key, cls);
        if (const VkPipeline p = findShadePipeline(want)) return p;
        // The full kernel serves a bare frame too: with it built, a lean one is
        // not worth a compile, so a light coming and going costs at most one.
        if ((want & kShadeKeyBare) != 0u) {
            if (const VkPipeline p = findShadePipeline(want & ~kShadeKeyBare)) return p;
        }
        BackgroundPipelines& worker = ctx_.backgroundPipelines();
        auto job = worker.take(ctx_.device(), ctx_.compiledCache(), want);
        if (job.state == State::Failed) reportFailed(want, job.error);
        if (job.state != State::Ready && ctx_.backgroundShadeCompile() && !hasFailed(want)) {
            if (const VkPipeline standIn = standInShadePipeline(key, cls)) {
                if (job.state == State::Compiling || !roomToCompile(want, false) ||
                    compileInBackground(want, "frames draw without what it adds until it is ready")) {
                    return standIn;
                }
            } else if (job.state == State::Compiling) {
                // Nothing built draws this frame: wait for the compile under way
                // rather than start it a second time.
                worker.wait(want);
                job = worker.take(ctx_.device(), ctx_.compiledCache(), want);
                if (job.state == State::Failed) reportFailed(want, job.error);
            }
        }
        if (job.state != State::Ready) return VK_NULL_HANDLE;
        noteShadePipeline(want, job.pipeline, job.ms, true);
        addShadePipeline(want, job.pipeline);
        return job.pipeline;
    }

    VkPipeline DeferredShade::resolveShadePipeline(uint64_t want) {
        if (const VkPipeline p = readyShadePipeline(want, kShadeClassAll)) return p;
        const VkPipeline p = createShadePipeline(want);// from a cache, or compiled here
        addShadePipeline(want, p);
        return p;
    }

    uint32_t DeferredShade::kernelsFor(uint64_t key, uint32_t classes) {
        if ((key & kShadeKeyRayRecon) != 0u) classes |= 1u << kShadeKernelTrace;
        if ((key & kShadeKeyFast) != 0u && (classes & 1u << kShadeClassWater) != 0u) classes |= 1u << kShadeKernelWaterHits;
        return classes;
    }

    std::array<VkPipeline, kShadeKernelCount> DeferredShade::classPipelines(uint64_t key, uint32_t classes) {
        std::array<VkPipeline, kShadeKernelCount> pipes{};
        std::vector<uint64_t> missing;
        uint32_t              mb = 0;
        // The longest compiles first, so that the short ones fill the threads' ends.
        const uint32_t kernels = kernelsFor(key, classes);
        for (const uint32_t c : {kShadeClassSpecial, kShadeClassGlossy, kShadeKernelWaterHits, kShadeClassWater, kShadeClassMatte,
                                 kShadeClassSky, kShadeKernelTrace}) {
            if ((kernels & (1u << c)) == 0u) continue;
            pipes[c] = readyShadePipeline(key, c);
            if (pipes[c] != VK_NULL_HANDLE) continue;
            missing.push_back(classKey(key, c));
            mb = std::max(mb, kShadeCompileMB[c]);
        }
        if (missing.empty()) return pipes;
        // Three at a time: the special one takes as long as the rest together.
        constexpr std::uint64_t kMB = 1ull << 20u;
        buildShadePipelines(missing,
                            utils::threadsForMemory(static_cast<unsigned>(std::min<std::size_t>(missing.size(), 3u)),
                                                    mb * kMB, kShadeKeepFreeMB * kMB, utils::availableMemory()),
                            false);
        for (const uint64_t k : missing) pipes[shadeClassOf(k)] = findShadePipeline(k);
        return pipes;
    }

    void DeferredShade::buildAhead(uint64_t key, uint32_t classes) {
        if (!ctx_.backgroundShadeCompile()) return;
        // The one that takes the longest first, the others beside it.
        const uint32_t may = kernelsFor(key, 1u << kShadeClassSpecial | 1u << kShadeClassWater);
        const uint32_t has = kernelsFor(key, classes);
        for (const uint32_t c : {kShadeClassSpecial, kShadeKernelWaterHits, kShadeClassWater}) {
            const uint64_t want = classKey(key, c);
            if ((may & ~has & (1u << c)) == 0u || findShadePipeline(want) != VK_NULL_HANDLE || hasFailed(want) ||
                ctx_.backgroundPipelines().has(want)) {
                continue;
            }
            if (roomToCompile(want, true)) compileInBackground(want, "for what the scene may still get");
        }
    }

    bool DeferredShade::switchReady(const Switch& to) {
        if (!ctx_.backgroundShadeCompile() || !wantedKey_) return true;
        uint64_t key = *wantedKey_;
        const auto set = [&key](std::optional<bool> on, uint64_t bit) {
            if (on) key = *on ? key | bit : key & ~bit;
        };
        if (to.msaaSamples) key = (key & ~uint64_t{kShadeSpecMsaa}) | shadeMsaaFlags(*to.msaaSamples);
        set(to.rayRecon, kShadeKeyRayRecon);
        // Light points are drawn for sorted pixels under Ray Reconstruction only (drawsLightPoints).
        if ((key & kShadeKeyRayRecon) == 0u || (key & kShadeSpecMsaa) != 0u) key &= ~kShadeKeyLightPoints;
        set(to.giHalf, kShadeKeyGiHalf);
        set(to.shadowMaps, kShadeKeyShadowMaps);
        set(to.fast, kShadeKeyFast);
        // The passes ahead of it have kernels of their own, asked for at once with the shade's.
        bool ready = (key & kShadeKeyGiHalf) == 0u || rayKernelReady(giGather_);
        for (RayKernel* k : fastKernels()) ready = ((key & kShadeKeyFast) == 0u || rayKernelReady(*k)) && ready;
        takeFinished();
        // The kernels those frames draw with, each asked for at once too.
        const bool     sorted  = wantedClasses_ != 0u && (key & kShadeSpecMsaa) == 0u;
        const uint32_t kernels = sorted ? kernelsFor(key, wantedClasses_) : 1u << kShadeClassAll;
        for (uint32_t c = 0; c < kShadeKernelCount; ++c) {
            if ((kernels & (1u << c)) != 0u) ready = kernelReady(key, c) && ready;
        }
        return ready;
    }

    bool DeferredShade::kernelReady(uint64_t key, uint32_t cls) {
        using State = BackgroundPipelines::State;
        // Anything that can draw it, the kernel itself included.
        if (standInShadePipeline(key, cls)) return true;
        const uint64_t want = classKey(key, cls);
        const auto     job  = ctx_.backgroundPipelines().take(ctx_.device(), ctx_.compiledCache(), want);
        if (job.state == State::Compiling) return false;
        if (job.state == State::Ready) {
            noteShadePipeline(want, job.pipeline, job.ms, true);
            addShadePipeline(want, job.pipeline);
            return true;
        }
        if (job.state == State::Failed) reportFailed(want, job.error);
        if (hasFailed(want)) return true;// the render thread compiles it and reports
        if (!roomToCompile(want, false)) return false;
        return !compileInBackground(want, "the switch waits for it");
    }

    VkShaderModule DeferredShade::shadeModule(uint64_t key) const {
        const uint32_t cls = shadeClassOf(key);
        return cls < kShadeKernelCount ? shadeMods_[shadeRow(key, cls)][cls] : VK_NULL_HANDLE;
    }

    VkPipeline DeferredShade::findShadePipeline(uint64_t key) const {
        for (const auto& [k, perm] : shadePerms_) {
            if (k == key) return perm;
        }
        return VK_NULL_HANDLE;
    }

    VkPipeline DeferredShade::standInShadePipeline(uint64_t key, uint32_t cls) const {
        VkPipeline best = VK_NULL_HANDLE;
        // What the frame goes without, then a kernel for more than the class, then
        // what it carries unused.
        std::array<int, 3> bestCost{};
        for (const auto& [k, perm] : shadePerms_) {
            const uint32_t have = shadeClassOf(k);
            if (!shadeClassDraws(have, cls)) continue;
            const auto cost = standInCost(classKey(key, have), k, water_);
            if (!cost) continue;
            const std::array<int, 3> all{cost->first, have != cls ? 1 : 0, cost->second};
            if (best == VK_NULL_HANDLE || all < bestCost) {
                best     = perm;
                bestCost = all;
            }
        }
        return best;
    }

    uint32_t DeferredShade::compileMB(uint64_t key) const {
        return shadeModuleRt_ ? kShadeCompileMB[shadeClassOf(key)] : kShadeCompileNoRtMB;
    }

    bool DeferredShade::roomToCompile(uint64_t key, bool ahead) const {
        const std::uint64_t underWay = ctx_.backgroundPipelines().busyMB();// not all of it taken yet
        if (underWay == 0u && !ahead) return true;
        const auto free = utils::availableMemory();
        return !free || *free >= (kShadeKeepFreeMB + compileMB(key) + underWay) << 20u;
    }

    bool DeferredShade::compileInBackground(uint64_t key, const char* why) {
        const VkDevice         device = ctx_.device();
        const VkShaderModule   mod    = shadeModule(key);
        const VkPipelineLayout layout = pipeLayout_;
        const uint32_t         mask   = specMask_;
        // The worker reads the blob and the second file's cache, which nothing
        // merges into; this run's own compiles it gets as a copy.
        const VkPipelineCache blob   = ctx_.pipelineCache();
        const VkPipelineCache second = ctx_.secondCache();
        if (!ctx_.backgroundPipelines().start(
                    device, key, compileMB(key), shadeHandles_, ctx_.compiledCache(),
                    [device, mod, layout, mask, key, blob, second](VkPipelineCache own) {
                        VkPipeline perm = servedShadePipeline(device, mod, layout, mask, key, {blob, second, own});
                        if (perm == VK_NULL_HANDLE) {
                            check(createShadeComputePipeline(device, mod, layout, mask, key, 0, own, &perm),
                                  "vkCreateComputePipelines(deferred_shade permutation)");
                        }
                        return perm;
                    })) {
            return false;
        }
        pending_.push_back(key);
        THREEPP_LOGF(kLogShade, Info, "building the deferred shade's %s%s kernel, variant 0x%llx, on a worker thread, %s "
                     "(up to %s if no cache holds it)", shadeFastName(key), kShadeClassNames[shadeClassOf(key)],
                     static_cast<unsigned long long>(key), why,
                     shadeClassOf(key) == kShadeClassAll ? "two minutes" : "a minute");
        return true;
    }

    void DeferredShade::takeFinished() {
        std::erase_if(pending_, [this](uint64_t key) {
            const auto job = ctx_.backgroundPipelines().take(ctx_.device(), ctx_.compiledCache(), key);
            if (job.state == BackgroundPipelines::State::Compiling) return false;
            if (job.state == BackgroundPipelines::State::Ready) {
                noteShadePipeline(key, job.pipeline, job.ms, true);
                addShadePipeline(key, job.pipeline);
            } else if (job.state == BackgroundPipelines::State::Failed) {
                reportFailed(key, job.error);
            }
            return true;// None: another view has taken it
        });
    }

    void DeferredShade::addShadePipeline(uint64_t key, VkPipeline perm) {
        shadePerms_.emplace_back(key, perm);
    }

    void DeferredShade::reportFailed(uint64_t key, const std::exception_ptr& error) {
        failed_.push_back(key);
        std::string what = "unknown error";
        try {
            std::rethrow_exception(error);
        } catch (const std::exception& e) {
            what = e.what();
        } catch (...) {
        }
        THREEPP_LOGF(kLogShade, Warn, "the background compile of the deferred shade variant 0x%llx failed: %s",
                     static_cast<unsigned long long>(key), what.c_str());
    }

    bool DeferredShade::hasFailed(uint64_t key) const {
        return std::find(failed_.begin(), failed_.end(), key) != failed_.end();
    }

    VkPipeline DeferredShade::createShadePipeline(uint64_t key) {
        const auto t0 = std::chrono::steady_clock::now();
        VkPipeline perm = buildShadePipeline(key);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        noteShadePipeline(key, perm, ms);
        return perm;
    }

    std::string DeferredShade::shadeCacheSidecar(const char* suffix) const {
        std::string path = ctx_.pipelineCacheFile();
        if (path.empty()) return path;
        const auto dot = path.rfind(".bin");
        return (dot == std::string::npos ? path : path.substr(0, dot)) + suffix;
    }

    void DeferredShade::loadShadeHistory() {
        if (shadeHistoryLoaded_) return;
        shadeHistoryLoaded_ = true;
        const std::string path = shadeCacheSidecar(".shade_history.txt");
        if (path.empty()) return;
        std::FILE* f = std::fopen(path.c_str(), "r");
        if (!f) return;
        // Line by line, skipping one that does not parse: processes append to
        // this file concurrently, and a torn line must not hide the rest.
        char line[128];
        while (std::fgets(line, sizeof(line), f)) {
            char module[8] = {};
            unsigned mask = 0, probe = 0;
            unsigned long long key = 0;
            if (std::sscanf(line, "%7s %x %x %llx", module, &mask, &probe, &key) != 4) continue;
            if (std::strcmp(module, "rt") != 0 && std::strcmp(module, "nort") != 0) continue;
            const ShadeHistoryEntry e{std::strcmp(module, "rt") == 0, mask, probe, key};
            // Two processes can append the same line at once; one copy is kept.
            if (std::find(shadeHistory_.begin(), shadeHistory_.end(), e) == shadeHistory_.end()) shadeHistory_.push_back(e);
        }
        std::fclose(f);
    }

    void DeferredShade::recordShadeHistory(uint64_t key) {
        loadShadeHistory();
        const ShadeHistoryEntry e{shadeModuleRt_, specMask_, specProbe_ ? 1u : 0u, key};
        if (std::find(shadeHistory_.begin(), shadeHistory_.end(), e) != shadeHistory_.end()) return;
        shadeHistory_.push_back(e);
        const std::string path = shadeCacheSidecar(".shade_history.txt");
        if (path.empty()) return;
        if (std::FILE* f = std::fopen(path.c_str(), "a")) {
            std::fprintf(f, "%s %x %x %llx\n", e.rt ? "rt" : "nort", e.mask, e.probe,
                         static_cast<unsigned long long>(e.key));
            std::fclose(f);
        }
    }

    std::size_t DeferredShade::prewarmPermutations(unsigned maxThreads) {
        if (ctx_.pipelineStatsEnabled()) return 0;
        loadShadeHistory();
        const uint32_t probe = specProbe_ ? 1u : 0u;
        std::vector<uint64_t> all;
        for (const auto& e : shadeHistory_) {
            if (e.rt != shadeModuleRt_ || e.mask != specMask_ || e.probe != probe) continue;
            if (shadeModule(e.key) == VK_NULL_HANDLE) continue;// a damaged line
            // At one sample a pixel the classes' kernels draw the frame. A line of
            // the full one's is from an engine that had no others.
            if (shadeModuleRt_ && (e.key & (kShadeKeyClassBits | kShadeSpecMsaa)) == 0u) {
                const uint32_t kernels = kernelsFor(e.key, kShadeClassesPlain | 1u << kShadeClassWater | 1u << kShadeClassSpecial);
                for (uint32_t c = 1; c < kShadeKernelCount; ++c) {
                    if ((kernels & (1u << c)) != 0u) all.push_back(classKey(e.key, c));
                }
            } else {
                all.push_back(e.key);
            }
        }
        const auto known = [](const std::vector<uint64_t>& in, uint64_t key) {
            return std::find(in.begin(), in.end(), key) != in.end();
        };
        std::vector<uint64_t> keys;
        for (const uint64_t key : all) {
            // A lean kernel whose full twin this machine has built too is not
            // worth building: once the twin is here it serves every frame. Nor
            // is one where no frame asks for it (see shadeKey).
            const uint64_t twin = key & ~kShadeKeyBare;
            if (twin != key && (ctx_.backgroundShadeCompile() || known(all, twin))) continue;
            const bool built = findShadePipeline(key) != VK_NULL_HANDLE || ctx_.backgroundPipelines().compiling(key);
            if (!built && !known(keys, key)) keys.push_back(key);
        }
        if (keys.empty()) return 0;

        unsigned threads = maxThreads ? maxThreads : std::max(1u, std::thread::hardware_concurrency() / 2);
        threads          = static_cast<unsigned>(std::min<std::size_t>(threads, keys.size()));
        const auto free  = utils::availableMemory();
        if (maxThreads == 0u) {
            // Half of 22 hardware threads would have needed more than the 32 GB of
            // the laptop this is from.
            uint32_t mb = 0;
            for (const uint64_t k : keys) mb = std::max(mb, compileMB(k));
            constexpr std::uint64_t kMB = 1ull << 20u;
            threads = utils::threadsForMemory(threads, mb * kMB, kShadeKeepFreeMB * kMB, free);
        }
        THREEPP_LOGF(kLogShade, Info, "prewarming %zu deferred shade permutation(s) on %u thread(s), %.1f GB of memory free",
                     keys.size(), threads, static_cast<double>(free.value_or(0)) / static_cast<double>(1ull << 30u));
        std::fflush(stderr);
        const auto t0 = std::chrono::steady_clock::now();
        buildShadePipelines(keys, threads, true);// the caller saves the last
        THREEPP_LOGF(kLogShade, Info, "prewarmed %zu deferred shade permutation(s) in %.0f ms", keys.size(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return keys.size();
    }

    void DeferredShade::buildShadePipelines(const std::vector<uint64_t>& keys, unsigned threads, bool saveEach) {
        // Each worker takes the next key; the results land in their own slots,
        // and everything else a create does happens on this thread afterwards.
        std::vector<VkPipeline> perms(keys.size(), VK_NULL_HANDLE);
        std::vector<double>     ms(keys.size(), 0.0);
        std::atomic<std::size_t> next{0};
        std::mutex               mutex;// of the three below
        std::condition_variable  finished;
        std::size_t              done = 0;
        std::exception_ptr       error;
        const auto               t0 = std::chrono::steady_clock::now();
        {
            const auto worker = [&] {
                for (std::size_t i = next.fetch_add(1); i < keys.size(); i = next.fetch_add(1)) {
                    const auto s = std::chrono::steady_clock::now();
                    std::exception_ptr failed;
                    try {
                        perms[i] = buildShadePipeline(keys[i]);
                    } catch (...) {
                        failed = std::current_exception();
                    }
                    ms[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count();
                    {
                        std::lock_guard lock(mutex);
                        if (failed && !error) error = failed;
                        ++done;
                    }
                    finished.notify_one();
                }
            };
            std::vector<std::thread> pool;
            pool.reserve(threads);
            for (unsigned t = 0; t < threads && (threads > 1u || saveEach); ++t) {
                // A thread that cannot start leaves its share to the others,
                // or to this thread when none started.
                try {
                    pool.emplace_back(worker);
                } catch (const std::system_error&) {
                    break;
                }
            }
            if (pool.empty()) worker();
            // Each compile goes to the cache on disk when it is there, not only
            // when all are: a run that is stopped goes on from there next time.
            for (std::size_t saved = 0; saveEach && saved < keys.size();) {
                {
                    std::unique_lock lock(mutex);
                    finished.wait(lock, [&] { return done > saved; });
                    saved = done;
                }
                if (saved == keys.size()) break;
                ctx_.savePipelineCacheNow();
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (s >= 1.0) THREEPP_LOGF(kLogShade, Info, "prewarmed %zu of %zu after %.0f s", saved, keys.size(), s);
            }
            for (auto& th : pool) th.join();
        }
        if (error) {
            for (VkPipeline p : perms) {
                if (p != VK_NULL_HANDLE) vkDestroyPipeline(ctx_.device(), p, nullptr);
            }
            std::rethrow_exception(error);
        }
        for (std::size_t i = 0; i < keys.size(); ++i) {
            noteShadePipeline(keys[i], perms[i], ms[i]);
            addShadePipeline(keys[i], perms[i]);
        }
    }

    VkPipeline DeferredShade::buildShadePipeline(uint64_t key) const {
        // Diagnostic mode only (THREEPP_VULKAN_PIPELINE_STATS): ask the driver
        // to keep per-executable statistics — register count, spill/scratch
        // bytes, occupancy — so a shader change can be judged on what it did to
        // the hardware rather than on wall-clock alone. The cache is bypassed
        // then, because a cached pipeline has no statistics to report.
        const bool wantStats = ctx_.pipelineStatsEnabled();
        if (!wantStats) {
            if (const VkPipeline served = cachedShadePipeline(key)) return served;
            // Said before it starts: the window is not shown until the first
            // frame, so this line is all there is to see for the duration.
            THREEPP_LOGF(kLogShade, Info, "compiling the deferred shade's %s%s kernel, variant 0x%llx: up to %s on "
                         "the first run, cached afterwards",
                         shadeFastName(key), kShadeClassNames[shadeClassOf(key)], static_cast<unsigned long long>(key),
                         shadeClassOf(key) == kShadeClassAll ? "two minutes" : "a minute");
            std::fflush(stderr);
        }
        // Into the run's own cache, from which the save fills both files.
        VkPipeline perm = VK_NULL_HANDLE;
        check(createShadeComputePipeline(ctx_.device(), shadeModule(key), pipeLayout_, specMask_, key,
                                         wantStats ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0,
                                         wantStats ? VK_NULL_HANDLE : ctx_.compiledCache(), &perm),
              "vkCreateComputePipelines(deferred_shade permutation)");
        return perm;
    }

    VkPipeline DeferredShade::cachedShadePipeline(uint64_t key) const {
        if (ctx_.pipelineStatsEnabled()) return VK_NULL_HANDLE;
        // The blob, the second file, then what this run has compiled (for
        // another view).
        return servedShadePipeline(ctx_.device(), shadeModule(key), pipeLayout_, specMask_, key,
                                   {ctx_.pipelineCache(), ctx_.secondCache(), ctx_.compiledCache()});
    }

    void DeferredShade::noteShadePipeline(uint64_t key, VkPipeline perm, double ms, bool background) {
        recordShadeHistory(key);

        char label[96];
        std::snprintf(label, sizeof(label), "deferred_shade key=0x%llx (%s%s)", static_cast<unsigned long long>(key),
                      shadeFastName(key), kShadeClassNames[shadeClassOf(key)]);
        // A pipeline-cache hit takes about 0.1 ms and is not worth a line; a
        // miss is a compile, seconds to minutes by the kernel, and the line is
        // the only place it shows. Under THREEPP_VULKAN_PIPELINE_STATS every
        // create is reported, with the register count: the default
        // permutation's is the one to watch after a shade edit (the cliff in
        // deferred_shade.comp's constants comment).
        if (ctx_.pipelineStatsEnabled() || ms >= 1000.0) {
            char regs[32] = "";
            if (const int64_t n = ctx_.pipelineStat(perm, "Register Count"); n >= 0) {
                std::snprintf(regs, sizeof(regs), ", %lld registers", static_cast<long long>(n));
            }
            THREEPP_LOGF(kLogShade, Info, "%s flags=0x%x mask=0x%x probe=%u: %.0f ms%s%s", label,
                         static_cast<uint32_t>(key & 0xFFFFFFFFu), specMask_,
                         static_cast<uint32_t>((key >> 32u) & 0xFFu), ms, regs,
                         background ? " on a worker thread" : "");
        } else {
            THREEPP_LOGF(kLogShade, Debug, "%s: %.1f ms%s", label, ms, background ? " on a worker thread" : "");
        }
        ctx_.dumpPipelineStats(perm, label);
    }

    namespace {

        void fullBarrier(VkCommandBuffer cb) {
            VkMemoryBarrier2 mb{};
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
            mb.dstStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            VkDependencyInfo dep{};
            dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers    = &mb;
            vkCmdPipelineBarrier2(cb, &dep);
        }

    }// namespace

    namespace {
        // An evening pass's second round (fast_light_even.comp, fast_metal_even.comp).
        ShadePush again(ShadePush push) {
            push.shadeMode = 1u;
            return push;
        }
    }// namespace

    void DeferredShade::recordDispatch(VkCommandBuffer cb, uint32_t frame, const DispatchParams& p) {
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipeLayout_, 0, 1, &sets_[frame], 0, nullptr);
        const ShadePush push = shadePush(p);
        if (sortsPixels(p)) {
            recordSorted(cb, frame, p, push);
            sunRaysBefore_   = p.sunRays;
            metalRaysBefore_ = p.fast;
            return;
        }
        // (Dispatch B, an edge's second surface, casts its own.)
        if (p.sunRays && p.shadeMode == 0u) {
            for (RayKernel* k : {&fastSun_, &fastSunEven_}) {
                recordFastSun(cb, *k, p, push);
                fullBarrier(cb);
            }
        }
        if (p.fast && p.shadeMode == 0u) {
            for (RayKernel* k : {&fastMetal_, &fastMetalEven_}) {
                recordMetal(cb, *k, p, push);
                fullBarrier(cb);
            }
            recordMetal(cb, fastMetalEven_, p, again(push));
            fullBarrier(cb);
        }
        if (p.shadeMode == 0u) {
            sunRaysBefore_   = p.sunRays;
            metalRaysBefore_ = p.fast;
        }
        // Dispatch B draws with A's kernel: a compile that finishes between the
        // two must not split the frame.
        if (p.shadeMode == 0u || boundShade_ == VK_NULL_HANDLE) {
            water_ = p.oceanFineTileSize > 0.f || p.oceanFoamTileSize > 0.f;
            takeFinished();
            wantedKey_     = shadeKey(push.flags, p);
            // What drew it at one sample a pixel, for a switch to that.
            DispatchParams one  = p;
            one.gbufMsaaSamples = 1u;
            wantedClasses_      = sortsPixels(one) ? p.classes | kShadeClassesPlain : 0u;
            boundShade_         = resolveShadePipeline(*wantedKey_);
        }
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, boundShade_);
        vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cb, (p.width + 7u) / 8u, (p.height + 7u) / 8u, 1);
    }

    bool DeferredShade::sortsPixels(const DispatchParams& p) const {
        return shadeModuleRt_ && p.gbufMsaaSamples <= 1u;
    }

    namespace {
        // How a list of the sort's is drawn (shade_class.glsl's args), and how long it is.
        struct Args {
            uint32_t x, y, z, count;
        };
        static_assert(sizeof(Args) == 16);
    }// namespace

    void DeferredShade::recordSorted(VkCommandBuffer cb, uint32_t frame, const DispatchParams& p, ShadePush push) {
        constexpr VkDeviceSize kHead = sizeof(Args) * kShadeListCount;
        constexpr VkDeviceSize kLightPointBytes = VkDeviceSize{kEmPointSets} * kEmSetPoints * 16u;
        // shade_class.glsl's order: the light points, the lists, the packed pixels, the tiles'
        // classes, and with virtualized geometry what each pixel's own ray met.
        const uint32_t     tilesX = (p.width + 7u) / 8u, tilesY = (p.height + 7u) / 8u;
        const uint32_t     blocksX = (p.width + kShadePackBlock - 1u) / kShadePackBlock;
        const uint32_t     blocksY = (p.height + kShadePackBlock - 1u) / kShadePackBlock;
        const VkDeviceSize tiles = VkDeviceSize(tilesX) * tilesY, blocks = VkDeviceSize(blocksX) * blocksY;
        const VkDeviceSize met  = p.lodTolerancePx > 0.f ? VkDeviceSize(p.width) * p.height : 0u;
        const VkDeviceSize need = kHead + kLightPointBytes +
                                  ((kShadeListCount - 1u) * (tiles + blocks) + blocks * kShadePackGroups * 64u +
                                           tiles * 6u + met) * sizeof(uint32_t);
        if (sort_.size < need) {
            if (sort_.handle != VK_NULL_HANDLE) retire_(std::move(sort_));
            sort_ = createBuffer(ctx_.allocator(), ctx_.device(), need,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
            ctx_.setObjectName(sort_.handle, "shade.sort");
        }
        const uint64_t key     = shadeKey(push.flags, p);
        const uint32_t classes = p.classes | kShadeClassesPlain;
        wantedKey_     = key;
        wantedClasses_ = classes;
        water_         = p.oceanFineTileSize > 0.f || p.oceanFoamTileSize > 0.f;
        takeFinished();
        const auto pipes = classPipelines(key, classes);
        buildAhead(key, classes);

        // The lists.
        std::array<Args, kShadeListCount> none{};
        none.fill({kShadeListColumns, 0u, 1u, 0u});
        fullBarrier(cb);// the frame before may still draw from them
        vkCmdUpdateBuffer(cb, sort_.handle, 0, kHead, none.data());
        fullBarrier(cb);
        push.sortAddr[0] = static_cast<uint32_t>(sort_.address & 0xFFFFFFFFull);
        push.sortAddr[1] = static_cast<uint32_t>(sort_.address >> 32u);
        // The light points, beside the sort's first step, whose barrier is theirs too.
        if (drawsLightPoints(p)) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lightPointsPipe_);
            vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            vkCmdDispatch(cb, kEmPointSets * kEmSetPoints / 64u, 1, 1);
        }
        const auto sort = [&](uint32_t step, uint32_t x, uint32_t y) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sortPipe_);
            push.sortClass = step;
            vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            vkCmdDispatch(cb, x, y, 1);
            fullBarrier(cb);// (the shade starts on an idle GPU: see its pass in VulkanRenderer.cpp)
        };
        sort(0u, tilesX, tilesY);
        // The first step found where each pixel's rays start; the second goes beside them.
        if (p.sunRays) recordFastSun(cb, fastSun_, p, push);
        sort(1u, blocksX, blocksY);
        // What the metals reflect, a ray at each of their pixels.
        const bool metals = p.fast;
        if (metals) recordMetal(cb, fastMetal_, p, push);
        if (p.sunRays) recordFastSun(cb, fastSunEven_, p, push);
        if (metals || p.sunRays) fullBarrier(cb);

        // Draws classes with a kernel, each by its list.
        const auto draw = [&](uint32_t kernel, std::initializer_list<uint32_t> classesDrawn) {
            if (pipes[kernel] == VK_NULL_HANDLE) return;
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[kernel]);
            for (const uint32_t cls : classesDrawn) {
                push.sortClass = cls;
                vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
                vkCmdDispatchIndirect(cb, sort_.handle, VkDeviceSize(cls) * sizeof(Args));
            }
        };
        // Under Ray Reconstruction the plain pixels' bounce rays go first (with RT AO,
        // as in the kernels that take what they bring).
        if ((push.flags & 2u) != 0u && pipes[kShadeKernelTrace] != VK_NULL_HANDLE) {
            draw(kShadeKernelTrace, {kShadeClassGlossy, kShadeClassMatte});
            fullBarrier(cb);
        }
        // The fast mode's water goes ahead of them, and then what it leaves beside them. What the metals' rays come to is worked
        // out beside it.
        const bool twoWaters = pipes[kShadeKernelWaterHits] != VK_NULL_HANDLE;
        if (metals) recordMetal(cb, fastMetalEven_, p, push);
        if (twoWaters) draw(kShadeClassWater, {kShadeClassWater});
        if (metals || twoWaters) fullBarrier(cb);
        if (metals) {
            recordMetal(cb, fastMetalEven_, p, again(push));
            fullBarrier(cb);
        }
        // The classes write different pixels and need no order among themselves. The
        // special one's glass holds the rays that take the longest, so it has the
        // head start, and the lightest kernels fill the GPU at the end.
        draw(kShadeClassSpecial, {kShadeClassSpecial});
        if (twoWaters) draw(kShadeKernelWaterHits, {kShadeClassAll});
        else draw(kShadeClassWater, {kShadeClassWater});
        // The fast mode's metals are on lists of their own.
        draw(kShadeClassGlossy, {kShadeClassGlossy});
        if (p.fast) draw(kShadeClassGlossy, {kShadeListMetalMirror});
        draw(kShadeClassMatte, {kShadeClassMatte});
        if (p.fast) draw(kShadeClassMatte, {kShadeListMetal});
        draw(kShadeClassSky, {kShadeClassSky});
    }

    void DeferredShade::recordFogMarch(VkCommandBuffer cb, uint32_t frame, const DispatchParams& p) {
        if (!fogMarchPipe_) return;
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipeLayout_, 0, 1, &sets_[frame], 0, nullptr);
        const ShadePush push = shadePush(p);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, fogMarchPipe_);
        vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        const uint32_t hw = (p.width + 1u) / 2u, hh = (p.height + 1u) / 2u;
        vkCmdDispatch(cb, (hw + 7u) / 8u, (hh + 7u) / 8u, 1);
    }

    void DeferredShade::recordRiverNet(VkCommandBuffer cb, uint32_t frame, const DispatchParams& p) {
        if (!riverNetPipe_) return;
        constexpr uint32_t     kRiverNetSide = 512u, kRiverNetDepths = 6u;// river_net.glsl's
        constexpr VkDeviceSize kHead = 24u, kBytes = kHead + VkDeviceSize{kRiverNetSide} * kRiverNetSide * (kRiverNetDepths + 1u) * sizeof(uint32_t);// and what of the sun comes in
        if (riverNet_.handle == VK_NULL_HANDLE) {
            riverNet_ = createBuffer(ctx_.allocator(), ctx_.device(), kBytes,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                             VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
            ctx_.setObjectName(riverNet_.handle, "shade.riverNet");
        }
        // The map goes by its address, so the graph does not see it.
        const auto barrier = [cb](VkPipelineStageFlags2 from, VkAccessFlags2 wrote, VkPipelineStageFlags2 to, VkAccessFlags2 then) {
            VkMemoryBarrier2 mb{};
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask  = from;
            mb.srcAccessMask = wrote;
            mb.dstStageMask  = to;
            mb.dstAccessMask = then;
            VkDependencyInfo dep{};
            dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers    = &mb;
            vkCmdPipelineBarrier2(cb, &dep);
        };
        constexpr auto kShader = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        constexpr auto kReadWrite = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        barrier(kShader, kReadWrite, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);// the frame before may still read it
        vkCmdFillBuffer(cb, riverNet_.handle, 0, VK_WHOLE_SIZE, 0u);
        barrier(VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, kShader, kReadWrite);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipeLayout_, 0, 1, &sets_[frame], 0, nullptr);
        const ShadePush push = shadePush(p);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, riverNetPipe_);
        vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cb, kRiverNetSide / 8u, kRiverNetSide / 8u, 1);
        barrier(kShader, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kShader, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    }

    // Such a kernel is the shade's create with its module: the masks and
    // features it names are the runtime ones.
    bool DeferredShade::rayKernelReady(RayKernel& k) {
        using State = BackgroundPipelines::State;
        if (k.pipe != VK_NULL_HANDLE || k.mod == VK_NULL_HANDLE) return true;
        BackgroundPipelines& worker = ctx_.backgroundPipelines();
        const VkDevice       device = ctx_.device();
        const auto           job    = worker.take(device, ctx_.compiledCache(), k.job);
        if (job.state == State::Compiling) return false;
        if (job.state == State::Ready) {
            k.pipe = job.pipeline;
            THREEPP_LOGF(kLogShade, Info, "%s: %.0f ms on a worker thread", k.name, job.ms);
            return true;
        }
        if (job.state == State::Failed) return true;// the render thread compiles it and reports
        return !worker.start(
                device, k.job, kRayKernelCompileMB, shadeHandles_, ctx_.compiledCache(),
                [device, mod = k.mod, layout = pipeLayout_, blob = ctx_.pipelineCache(),
                 second = ctx_.secondCache()](VkPipelineCache own) {
                    VkPipeline built = servedShadePipeline(device, mod, layout, 0u, 0ull, {blob, second, own});
                    if (built == VK_NULL_HANDLE) {
                        check(createShadeComputePipeline(device, mod, layout, 0u, 0ull, 0, own, &built),
                              "vkCreateComputePipelines(ray kernel)");
                    }
                    return built;
                });
    }

    VkPipeline DeferredShade::rayKernelPipeline(RayKernel& k) {
        VkPipeline& pipe = k.pipe;
        if (pipe != VK_NULL_HANDLE) return pipe;
        // Under way on the worker: wait for it rather than start it a second time.
        if (ctx_.backgroundPipelines().has(k.job)) {
            ctx_.backgroundPipelines().wait(k.job);
            if (rayKernelReady(k) && pipe != VK_NULL_HANDLE) return pipe;
        }
        const bool wantStats = ctx_.pipelineStatsEnabled();
        if (!wantStats) {
            pipe = servedShadePipeline(ctx_.device(), k.mod, pipeLayout_, 0u, 0ull,
                                       {ctx_.pipelineCache(), ctx_.secondCache(), ctx_.compiledCache()});
            if (pipe != VK_NULL_HANDLE) return pipe;
        }
        const auto t0 = std::chrono::steady_clock::now();
        check(createShadeComputePipeline(ctx_.device(), k.mod, pipeLayout_, 0u, 0ull,
                                         wantStats ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0,
                                         wantStats ? VK_NULL_HANDLE : ctx_.compiledCache(), &pipe),
              "vkCreateComputePipelines(ray kernel)");
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        char regs[32] = "";
        if (const int64_t n = ctx_.pipelineStat(pipe, "Register Count"); n >= 0) {
            std::snprintf(regs, sizeof(regs), ", %lld registers", static_cast<long long>(n));
        }
        THREEPP_LOGF(kLogShade, Info, "%s: %.0f ms%s", k.name, ms, regs);
        ctx_.dumpPipelineStats(pipe, k.name);
        return pipe;
    }

    void DeferredShade::recordHalfRes(VkCommandBuffer cb, uint32_t frame, RayKernel& k, const DispatchParams& p) {
        if (k.mod == VK_NULL_HANDLE) return;
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipeLayout_, 0, 1, &sets_[frame], 0, nullptr);
        const ShadePush push = shadePush(p);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, rayKernelPipeline(k));
        vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        const uint32_t hw = (p.width + 1u) / 2u, hh = (p.height + 1u) / 2u;
        vkCmdDispatch(cb, (hw + 7u) / 8u, (hh + 7u) / 8u, 1);
    }

    void DeferredShade::recordFastLight(VkCommandBuffer cb, uint32_t frame, const DispatchParams& p) {
        recordHalfRes(cb, frame, fastLight_, p);
        fullBarrier(cb);
        recordHalfRes(cb, frame, fastLightEven_, p);
        fullBarrier(cb);
        DispatchParams again = p;
        again.shadeMode      = 1u;
        recordHalfRes(cb, frame, fastLightEven_, again);
    }

    void DeferredShade::recordFastSun(VkCommandBuffer cb, RayKernel& k, const DispatchParams& p, ShadePush push) {
        if (!sunRaysBefore_) push.flags |= 8192u;// (what its history image holds is older than a frame)
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, rayKernelPipeline(k));
        vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cb, (p.width + 7u) / 8u, (p.height + 7u) / 8u, 1);
    }

    void DeferredShade::recordMetal(VkCommandBuffer cb, RayKernel& k, const DispatchParams& p, ShadePush push) {
        if (!metalRaysBefore_) push.flags |= 8192u;// (as in recordFastSun)
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, rayKernelPipeline(k));
        if (push.sortAddr[0] == 0u && push.sortAddr[1] == 0u) {
            vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            vkCmdDispatch(cb, (p.width + 7u) / 8u, (p.height + 7u) / 8u, 1);
            return;
        }
        // The two lists of metals, and those among the special ones: the other pixels of these leave at once.
        for (const uint32_t list : {kShadeListMetal, kShadeListMetalMirror, kShadeClassSpecial}) {
            push.sortClass = list;
            vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            vkCmdDispatchIndirect(cb, sort_.handle, VkDeviceSize(list) * sizeof(Args));
        }
    }

    ShadePush DeferredShade::shadePush(const DispatchParams& p) const {
        // gbufMsaaSamples packed into flags bits 5-6: 0=1x(default),1=2x,2=4x.
        // Bit 7 = dispatch B will run this frame: dispatch A reserves the
        // geometry-minority coverage weight for it; with bit 7 clear that
        // weight folds back into the dominant surface (no energy loss). Sky
        // minority coverage is ALWAYS blended by dispatch A itself.
        const uint32_t msaaFlags = shadeMsaaFlags(p.gbufMsaaSamples);
        // THREEPP_VK_PROBE_FAR=1: beyond the coarsest probe cascade window the
        // probe path fills with the ray-free sky term instead of its gather.
        static const bool probeFar = env::flag("THREEPP_VK_PROBE_FAR");
        ShadePush push{};
        push.envMipCount        = p.envMipCount;
        push.width              = p.width;
        push.height             = p.height;
        push.flags = (p.shadows ? 1u : 0u) | (p.ao ? 2u : 0u) | (p.denoise ? 4u : 0u)
                   | (p.restirDI ? 8u : 0u) | msaaFlags
                   | (p.lightingViewShown ? 16u : 0u) // bit 4: a lighting view is shown
                   | (p.shadeBActive ? 128u : 0u)
                   | (p.froxelsActive ? 256u : 0u)  // froxel LUT valid this frame
                   | (p.fast ? 512u : 0u)            // bit 9: the fast mode, for the sort
                   | (p.bgIsSolidColor ? 1024u : 0u) // solid bg: sky store NOT pre-exposed
                   | (p.particleDensity ? 2048u : 0u) // bit 11: ParticleField dust live
                   | (p.splatVolume ? 4096u : 0u)     // bit 12: splat reflection volume live
                   | (p.historyStale ? 8192u : 0u)    // bit 13: histories cleared, prev G-buffer stale
                   | (p.sunRays ? 16384u : 0u)        // bit 14: the sun's shadows are fast_sun.comp's
                   | (probeFar ? 32768u : 0u)         // bit 15: far field beyond the probe windows
                   | (p.unlitScatter ? 268435456u : 0u)// bit 28: unlit surfaces take the in-scatter
                   | (p.fogShadowOpaqueCutouts ? 536870912u : 0u)// bit 29: fog shadow rays take cutouts as opaque
                   | (p.fogHalf ? 1073741824u : 0u)   // bit 30: the sun march came at half res (fogDirPrimary)
                   | (p.indirectOpaqueCutouts ? 0u : 2147483648u)// bit 31: the GI bounce and the AO rays alpha-test cutouts
                   | (std::min(p.cutoutRayCap, 15u) << 16u)// bits 16-19: cutout ray cap (0 = off)
                   | (std::min(static_cast<uint32_t>(std::max(p.cutoutRayCapFrom, 0.f) / 4.f + 0.5f), 255u)
                      << 20u);                       // bits 20-27: ...from this distance, in 4 m steps
        push.frame             = p.frameCounter;
        push.emissiveCount      = p.emissiveCount;
        push.emissiveTotalPower = p.emissiveTotalPower;
        push.fireflyClamp       = p.fireflyClamp;
        push.oceanFineTileSize  = p.oceanFineTileSize;
        if (p.riverNet) {
            push.riverNetAddr[0] = static_cast<uint32_t>(riverNet_.address & 0xFFFFFFFFull);
            push.riverNetAddr[1] = static_cast<uint32_t>(riverNet_.address >> 32u);
        }
        push.oceanFoamTileSize  = p.oceanFoamTileSize;
        push.oceanWindTheta     = p.oceanWindTheta;
        push.oceanPlume         = p.oceanPlume;
        push.historyCap         = p.historyCap;
        push.volDensity         = p.volDensity;
        push.volAniso           = p.volAniso;
        push.starIntensity      = p.starIntensity;
        push.camDelta           = p.camDeltaLen;
        push.camRot             = p.camRotAngle;
        push.timeSec            = p.timeSec;
        push.lodTolPx           = p.lodTolerancePx;
        push.sunTanHalfAngle    = p.sunTanHalfAngle;
        push.clusterLightCount  = p.clusterLightCount;
        push.shadeMode          = p.shadeMode;
        push.preExpBits         = p.preExpBits;
        return push;
    }

    void DeferredShade::recordClusterBuild(VkCommandBuffer cb, uint32_t frame,
                                           uint32_t lightCount,
                                           uint32_t width, uint32_t height, bool lampGrid) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, clusterPipe_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipeLayout_, 0, 1, &sets_[frame], 0, nullptr);
        // Shared ShadePush block — the cull consumes width/height (tile
        // footprint) + clusterLightCount only; the rest ride as zeros.
        ShadePush push{};
        push.width             = width;
        push.height            = height;
        push.clusterLightCount = lightCount;
        vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        // One thread per cluster cell (16×8×24 = 3072, local_size_x = 64) and,
        // in a frame whose hits read it, one per cell of the lamp grid after
        // them (5 levels of 16×8×16 = 10240; cluster_lights.glsl's kLampGrid*).
        constexpr uint32_t kScreenCells = 16u * 8u * 24u, kLampCells = 5u * 16u * 8u * 16u;
        vkCmdDispatch(cb, (kScreenCells + (lampGrid ? kLampCells : 0u) + 63u) / 64u, 1, 1);
    }

    void DeferredShade::recordFroxels(VkCommandBuffer cb, uint32_t frame,
                                      uint32_t width, uint32_t height,
                                      float volDensity, float volAniso,
                                      uint32_t frameCounter,
                                      float camDeltaLen, float camRotAngle,
                                      uint32_t clusterLightCount, bool historyStale, bool inject) {
        // Shared ShadePush block — the froxel passes consume width/height
        // (cluster-cell mapping), the stale-history flag, frame, the beam
        // density/anisotropy, the camera-motion history gates and the cluster
        // count.
        ShadePush push{};
        push.width             = width;
        push.height            = height;
        push.flags             = historyStale ? 8192u : 0u;// bit 13, as the shade's
        push.frame             = frameCounter;
        push.volDensity        = volDensity;
        push.volAniso          = volAniso;
        push.camDelta          = camDeltaLen;
        push.camRot            = camRotAngle;
        push.clusterLightCount = clusterLightCount;

        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipeLayout_, 0, 1, &sets_[frame], 0, nullptr);
        if (inject) {
            // Inject: one thread per froxel (128×72×64, local 4×4×4).
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, froxelInjectPipe_);
            vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            vkCmdDispatch(cb, kFroxelGridX / 4u, kFroxelGridY / 4u, kFroxelGridZ / 4u);

            // Inject's scatter writes → integrate's reads.
            VkMemoryBarrier mb{};
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 1, &mb, 0, nullptr, 0, nullptr);
        }

        // Integrate: one workgroup per froxel column (128×72), a thread per slice.
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, froxelIntegratePipe_);
        vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cb, kFroxelGridX, kFroxelGridY, 1);
    }

    void DeferredShade::recordCloudMarch(VkCommandBuffer cb, uint32_t frame,
                                         uint32_t width, uint32_t height, uint32_t envMipCount,
                                         uint32_t frameCounter,
                                         float camDeltaLen, float camRotAngle, bool historyStale,
                                         float historyCap) {
        // Shared ShadePush block — the cloud march consumes envMipCount
        // (ambient LOD), the FULL render extent (it derives half res + the
        // primary rays), frame (blue-noise jitter) and the camera-motion gates
        // (temporal history shortening). The rest ride as zeros.
        ShadePush push{};
        push.envMipCount = envMipCount;
        push.width       = width;
        push.height      = height;
        push.frame       = frameCounter;
        push.camDelta    = camDeltaLen;
        push.camRot      = camRotAngle;
        push.flags       = historyStale ? 8192u : 0u;// bit 13, as the shade's
        push.historyCap  = historyCap;

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cloudMarchPipe_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipeLayout_, 0, 1, &sets_[frame], 0, nullptr);
        vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        // One thread per HALF-res pixel (local 8×8).
        const uint32_t hw = (width + 1u) / 2u, hh = (height + 1u) / 2u;
        vkCmdDispatch(cb, (hw + 7u) / 8u, (hh + 7u) / 8u, 1);
    }

    void DeferredShade::recordCloudShadow(VkCommandBuffer cb, uint32_t frame, uint32_t frameCounter) {
        // Shared ShadePush block — the shadow pass consumes only frame (and
        // reads the cloud shell + sun from the UBOs). The rest ride as zeros.
        ShadePush push{};
        push.frame = frameCounter;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cloudShadowPipe_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipeLayout_, 0, 1, &sets_[frame], 0, nullptr);
        vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        // One thread per texel of the fixed 512² map (local 8×8).
        vkCmdDispatch(cb, 512u / 8u, 512u / 8u, 1);
    }

    void DeferredShade::recordCloudSky(VkCommandBuffer cb, uint32_t frame, uint32_t envMipCount, uint32_t frameCounter,
                                       uint32_t historyFrames) {
        // Shared ShadePush block: the pass reads the env's mip count, the noise
        // index, the level (shadeMode) and the frames of history (flags).
        ShadePush push{};
        push.envMipCount = envMipCount;
        push.frame       = frameCounter;
        push.flags       = historyFrames;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cloudSkyPipe_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout_, 0, 1, &sets_[frame], 0, nullptr);
        // Each level is half the one before, read back from the same image.
        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        for (uint32_t level = 0; level < 7u; ++level) {// kCloudSkyLevels
            if (level > 0u) {
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                     &mb, 0, nullptr, 0, nullptr);
            }
            push.shadeMode = level;
            vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            // The level and its border of one texel (cloud_sky_map.glsl), local 8x8.
            vkCmdDispatch(cb, ((512u >> level) + 2u + 7u) / 8u, ((128u >> level) + 2u + 7u) / 8u, 1);
        }
    }

    void DeferredShade::recordRtao(VkCommandBuffer cb, uint32_t frame,
                                   uint32_t width, uint32_t height,
                                   uint32_t frameCounter, bool cutoutTest, bool historyStale,
                                   float camDeltaLen, float lodTolPx) {
        // Shared ShadePush block — the RTAO pass consumes the FULL render
        // extent (it derives half res), frame (blue-noise jitter) and reads the
        // G-buffer + TLAS from the shared set. The rest ride as zeros. Same
        // field offsets the old raw uint32_t pc[19] used (width=1, height=2,
        // frame=4); ShadePush is that block, named.
        ShadePush push{};
        push.width  = width;
        push.height = height;
        push.frame  = frameCounter;
        push.flags  = (cutoutTest ? 2147483648u : 0u)// bit 31: the AO rays alpha-test cutouts (rtao.comp)
                      | (historyStale ? 8192u : 0u);// bit 13, as the shade's
        push.camDelta = camDeltaLen;// which of last frame's texels hold a surface
        push.lodTolPx = lodTolPx;

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, rtaoPipe_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipeLayout_, 0, 1, &sets_[frame], 0, nullptr);
        vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        // One thread per HALF-res pixel (local 8×8).
        const uint32_t hw = (width + 1u) / 2u, hh = (height + 1u) / 2u;
        vkCmdDispatch(cb, (hw + 7u) / 8u, (hh + 7u) / 8u, 1);
    }

    void DeferredShade::recordParticleLight(VkCommandBuffer cb, uint32_t frame,
                                            VkDescriptorSet ioSet,
                                            uint32_t count, uint32_t centerBase,
                                            uint32_t clusterLightCount,
                                            bool froxelsActive, uint32_t envMipCount,
                                            bool shadowMaps) {
        if (count == 0 || ioSet == VK_NULL_HANDLE) return;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, particleLightPipe_);
        const VkDescriptorSet sets[2] = {sets_[frame], ioSet};
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                particlePipeLayout_, 0, 2, sets, 0, nullptr);
        // flags: bit 0 = the froxel LUT is valid, bit 5 = the shadow maps are live.
        const uint32_t pc[5] = {count, centerBase, clusterLightCount,
                                (froxelsActive ? 1u : 0u) | (shadowMaps ? 32u : 0u), envMipCount};
        vkCmdPushConstants(cb, particlePipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), pc);
        // One thread per live particle (local_size_x = 64).
        vkCmdDispatch(cb, (count + 63u) / 64u, 1, 1);
    }

    void DeferredShade::recordFilterAndComposite(VkCommandBuffer cb, uint32_t frame,
                                                 uint32_t width, uint32_t height,
                                                 uint32_t gbufMsaaSamples, bool shadeBActive,
                                                 uint32_t preExpBits, uint32_t lightingView) {
        // GI SVGF filter + recombine (the four à-trous passes below; the wide
        // ones self-gate per pixel, see deferred_gi_filter.comp).
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, giFilterPipe_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipeLayout_, 0, 1, &sets_[frame], 0, nullptr);
        // SVGF multi-pass à-trous wavelet: each pass is a 5×5 edge-stopping filter
        // at a WIDENING step (1,2,4,8 → reaches ±~30 px) that re-applies the edge
        // stops + re-filters variance, bouncing (rgb=GI, a=variance) between two
        // scratch images. This is what cleans large disoccluded regions (the motion
        // "cloud") + residual noise (patchy shadows) without softening real edges,
        // which a single fixed-width pass cannot. The shared 40-byte PC carries
        // [1]=width [2]=height [3]=step [4]=srcMode [5]=dstMode.
        // srcMode 0=indirect(raw), 1=atrousA, 2=atrousB.  dstMode 0=atrousA,
        // 1=atrousB, 2=recombine→sceneHdr.
        // Slot [8] = msaaInfo: bits 0..2 = G-buffer MSAA sample count, bit 4 =
        // shade dispatch B ran. The RECOMBINE passes (GI dstMode 2 + reflection
        // V) weight their sceneHdr adds by the geometry coverage at complex
        // pixels — the shade pass stored only the coverage-weighted dominant
        // surface there, so a full-weight add was a bright rim on every edge.
        const uint32_t msaaInfo = (gbufMsaaSamples & 0x7u) | (shadeBActive ? 0x10u : 0u);
        // Each pass filters at a widening step (1,2,4,8): four passes cover
        // ±~30 px. The table derives from the count instead of being
        // hand-written: pass 0 always reads the raw indirect (srcMode 0) and
        // the LAST pass recombines into sceneHdr (dstMode 2). No pass writes
        // its output back as temporal history (deferred_gi_filter's NO
        // HISTORY FEEDBACK note: fed back, the filter's one-sided pull
        // compounded into darker GI and shadows).
        //   4:                          {1,0,0} {2,1,1} {4,2,0} {8,1,2}
        //   1 (temporal-only views):    {1,0,2}
        //
        // History (2026-08-19): the pass bench put this chain at 2.09 ms —
        // 37% of the ocean scene's GPU frame — and each dropped pass is
        // worth ~0.42 ms, so the default briefly went to 2. But the wide
        // steps are load-bearing exactly where lighting is a small bright
        // source in the dark (the emissive golden, the night fjord's cabin
        // lamps), so instead of a global cut the wide passes are now
        // SELF-GATING per pixel: deferred_gi_filter.comp skips the 25-tap
        // loop at step ≥ 4 wherever both channels' propagated variance says
        // the filter would be a near-identity, and passes the center
        // through. Sky-lit converged scenes pay ~2 real passes; lamp-lit
        // noise keeps the full ±30 px reach.
        constexpr int kAtrousPasses = 4;
        struct Pass { uint32_t step, srcMode, dstMode; };
        Pass passes[4]{};
        // Lighting views 2, 4 and 7 show terms before spatial filtering: one
        // recombine pass straight from the temporal accumulators.
        const bool temporalOnly = lightingView == 2u || lightingView == 4u || lightingView == 7u;
        const int  passCount    = temporalOnly ? 1 : kAtrousPasses;
        for (int p = 0; p < passCount; ++p) {
            passes[p].step    = 1u << p;
            passes[p].srcMode = (p == 0) ? 0u : ((p & 1) ? 1u : 2u);
            passes[p].dstMode = (p == passCount - 1) ? 2u : ((p & 1) ? 1u : 0u);
        }
        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;// RAW (scratch) + WAR (a pass writes the scratch the one before it read)
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        for (int p = 0; p < passCount; ++p) {
            // Slot [0] = preExpBits: the recombine's sceneHdr adds bake the
            // same pre-exposure the shade pass stored with (1.0 legacy).
            // Slots [6] and [7] are reserved (deferred_filter_common.glsl).
            const uint32_t pc[10] = {preExpBits, width, height, passes[p].step,
                                     passes[p].srcMode, passes[p].dstMode, 0u, 0u, msaaInfo,
                                     lightingView};
            vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            vkCmdDispatch(cb, (width + 7u) / 8u, (height + 7u) / 8u, 1);
            if (p < passCount - 1)// make this pass's scratch write visible to the next pass's read
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                     1, &mb, 0, nullptr, 0, nullptr);
        }

        // ── Reflection gloss reconstruction + recombine ──────────────────────
        // Roughness-guided edge-stopping blur of the sharp 1-mirror-ray reflection
        // (binding 25, written by the shade) + recombine × spec weight into
        // sceneHdr. ONE sharp ray (no discrete GGX samples) blurred by roughness =
        // a smooth glossy reflection with NO ghost copies. SEPARABLE: step 0
        // blurs horizontally into the atrousB scratch (free again — the GI
        // à-trous finished with it), step 1 blurs that vertically + despeckles +
        // recombines. Same Gaussian as the old dense grid at ≤2·25 instead of up
        // to 625 taps/pixel. Barrier 1: the last GI pass wrote sceneHdr (RAW for
        // the V pass's read-modify-write) and read atrousB the H pass overwrites
        // (WAR). Barrier 2: H's scratch write → V's read.
        // Separate pipeline now (was channel 1 of the shared denoise module).
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, reflFilterPipe_);
        // Lighting view 7 (ray reconstruction's input) adds each reflection
        // unblurred: its H pass would only copy, so V alone runs, reading the
        // reflection directly.
        const uint32_t rpcSep[2] = {0u /*H*/, 1u /*V*/};
        for (uint32_t s : rpcSep) {
            if (s == 0u && lightingView == 7u) continue;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 1, &mb, 0, nullptr, 0, nullptr);
            // Slot [7] is the now-reserved channel field (the pipeline choice
            // replaced it); still pushed as 1 for continuity — the shader ignores it.
            const uint32_t rpc[10] = {preExpBits, width, height, s/*0=H,1=V*/, 0u, 0u, 0u, 1u/*reserved (ex-channel)*/, msaaInfo,
                                      lightingView};
            vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), rpc);
            vkCmdDispatch(cb, (width + 7u) / 8u, (height + 7u) / 8u, 1);
        }
    }

}// namespace threepp::vulkan
