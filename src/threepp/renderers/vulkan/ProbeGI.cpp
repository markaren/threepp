#include <cstdio>
#include "threepp/renderers/vulkan/ProbeGI.hpp"
#include "threepp/renderers/vulkan/VulkanLog.hpp"
#include "threepp/renderers/vulkan/DescriptorShadow.hpp"
#include "threepp/renderers/vulkan/EnvKnob.hpp"

#include "threepp/renderers/vulkan/VulkanContext.hpp"
#include "threepp/renderers/vulkan/shaders/vulkan_shared.h"// kMaxMaterialTextures

#include "threepp/renderers/vulkan/shaders/probe_update.comp.spv.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace threepp::vulkan {

    namespace {
        // Host mirror of the shaders' ProbeGridUbo (scalar layout).
        // Mirrors shaders/probe_grid_ubo.glsl (scalar layout).
        struct GridUboData {
            float   origin[3];
            float   enabled;
            float   spacing[3];
            float   atlasInvH;// 1 / height of the probe depth atlas
            int32_t dims[3];
            int32_t cascadeCount;
            float   cOrigin[ProbeGI::kCascadesMax][4];  // xyz; w unused
            float   cSpacing[ProbeGI::kCascadesMax][4]; // xyz; w unused
            int32_t cBase[ProbeGI::kCascadesMax][4];    // xyz world cell of (0,0,0); w first probe index
            int32_t cPrevBase[ProbeGI::kCascadesMax][4];// xyz world cell before this frame's scroll
            float    biasScale;     // lookup offset off the surface, in cells
            int32_t  probeFlags;    // 1 bias along the normal's cell size, 4 relocation
            float    relocMinFront; // relocation: nearest surface at least this × min spacing away
            uint32_t offsetBase;    // vec4 index of the relocation offsets in the SH store
        };
        static_assert(sizeof(GridUboData) == 48 + 4 * 16 * ProbeGI::kCascadesMax + 16, "ProbeGridUbo layout drift");

        // SH store per probe: 4 vec4 of SH-L1 + 1 vec4 relocation offset (the
        // offsets in a region of their own after all the SH records).
        constexpr VkDeviceSize kShStride     = 4 * 16;
        constexpr VkDeviceSize kOffsetStride = 16;

        // Near-cubic probe counts per axis for a scene-fit AABB of extent `ext`:
        // start every axis at its floor `minDims` and keep adding a probe to the
        // axis whose cells are longest while the product stays within `budget`.
        // The floor is what keeps a flat scene's vertical layers: fully cubic,
        // the teapot on its 160 m floor got 3 layers 2 m apart (the fixed grid
        // had 16 at 0.39 m) and its base contact went blotchy.
        void shapedDims(const float ext[3], uint32_t budget, const uint32_t minDims[3], uint32_t out[3]) {
            float e[3];
            for (int a = 0; a < 3; ++a) {
                e[a]   = std::max(ext[a], 1e-3f);
                out[a] = std::max(minDims[a], 2u);
            }
            for (;;) {
                const uint32_t prod = out[0] * out[1] * out[2];
                int   best     = -1;
                float bestCell = 0.f;
                for (int a = 0; a < 3; ++a) {
                    const float cell = e[a] / static_cast<float>(out[a]);
                    if (cell > bestCell && prod / out[a] * (out[a] + 1) <= budget) {
                        best     = a;
                        bestCell = cell;
                    }
                }
                if (best < 0) break;
                ++out[best];
            }
        }

        float envFloat(const char* name, float dflt) {
            const auto v = env::number(name);
            return (v && *v > 0.0) ? static_cast<float>(*v) : dflt;
        }
    }// namespace

    ProbeGI::ProbeGI(VulkanContext& ctx, uint32_t framesInFlight, MakeImageFn makeImage)
        : ctx_(ctx), framesInFlight_(framesInFlight), makeImage_(std::move(makeImage)) {
        if (const auto n = env::integer("THREEPP_VK_PROBE_CASCADES")) {
            cascadesWanted_ = static_cast<uint32_t>(std::clamp<long long>(*n, 0, kCascadesMax));
            cascadesPinned_ = true;
        }
        cascadeBase_ = envFloat("THREEPP_VK_PROBE_CASCADE_BASE", kCascadeBaseSpacing);
        sceneFitMax_ = envFloat("THREEPP_VK_PROBE_SCENE_FIT_MAX", kSceneFitMaxSpacing);
        fitShape_      = envFloat("THREEPP_VK_PROBE_FIT_SHAPE", kFitShapeDefault);
        biasScale_     = envFloat("THREEPP_VK_PROBE_BIAS", kBiasScaleDefault);
        biasAxis_      = env::flag("THREEPP_VK_PROBE_BIAS_AXIS");
        relocMinFront_ = envFloat("THREEPP_VK_PROBE_RELOCATE", 0.f);
        finalGather_   = env::flag("THREEPP_VK_PROBE_FINAL_GATHER", kFinalGatherDefault);
        warmup_        = env::flag("THREEPP_VK_PROBE_WARMUP", true);
        for (uint32_t c = 0; c < kCascadesMax; ++c)
            for (int a = 0; a < 3; ++a) cSpacing_[c][a] = 1.f;
        // The stores hold the cascades asked for (cascadeCount_ never exceeds
        // max(cascadesWanted_, 1)): one window by default, and setCascades
        // grows them.
        createStores(std::max(cascadesWanted_, 1u));
        gridUbos_.resize(framesInFlight_);
        gridUboHandles_.resize(framesInFlight_);
        for (uint32_t f = 0; f < framesInFlight_; ++f) {
            gridUbos_[f] = createBuffer(ctx_.allocator(), ctx_.device(),
                                        sizeof(GridUboData),
                                        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                        VMA_MEMORY_USAGE_AUTO,
                                        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
            gridUboHandles_[f] = gridUbos_[f].handle;
            updateGridUbo(f, false);// valid (disabled) contents before first use
        }
        // The update traces rays: without ray query there is no pipeline and
        // no descriptor set, only the buffers the deferred set binds (36/37).
        if (ctx_.rayQuerySupported()) {
            createPipeline();
            createDescriptorPool();
        }
    }

    void ProbeGI::createStores(uint32_t cascades) {
        storeCascades_ = cascades;
        const VkDeviceSize storeProbes = static_cast<VkDeviceSize>(cascades) * kProbeCount;
        // SH-L1 store: 4 vec4 per probe, then the relocation offsets (1 vec4
        // per probe, see the header). TRANSFER_DST for the zero-fill on
        // (re)fit; STORAGE for the update pass + deferred_shade's reads.
        // TRANSFER_SRC: the determinism audit hashes this buffer per frame
        // (debugHashShadeImages' probeSh row) — pure capability bit.
        shBuf_ = createBuffer(ctx_.allocator(), ctx_.device(),
                              storeProbes * (kShStride + kOffsetStride),
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        // Chebyshev depth store: kDepthTexels × packHalf2x16(mean, mean²) per
        // probe = 4 MB. Cleared alongside the SH on every grid (re)fit — 0u is
        // the "no data yet" sentinel the sampler treats as fully visible.
        depthBuf_ = createBuffer(ctx_.allocator(), ctx_.device(),
                                 storeProbes * kDepthTexels * 4,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT,// audit readback
                                 VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        // Snapshot twins (see the header comment): copy targets, shader reads.
        prevShBuf_ = createBuffer(ctx_.allocator(), ctx_.device(),
                                  storeProbes * (kShStride + kOffsetStride),
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        prevDepthBuf_ = createBuffer(ctx_.allocator(), ctx_.device(),
                                     storeProbes * kDepthTexels * 4,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                             VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        depthAtlas_ = makeImage_(kAtlasWidth, kAtlasHeight * cascades, VK_FORMAT_R16G16_SFLOAT, "probe.depthAtlas");
    }

    void ProbeGI::destroyStores() {
        destroyImage2D(ctx_.allocator(), ctx_.device(), depthAtlas_);
        destroyBuffer(ctx_.allocator(), shBuf_);
        destroyBuffer(ctx_.allocator(), depthBuf_);
        destroyBuffer(ctx_.allocator(), prevShBuf_);
        destroyBuffer(ctx_.allocator(), prevDepthBuf_);
    }

    bool ProbeGI::setCascades(uint32_t count) {
        count = std::min(count, kCascadesMax);
        if (cascadesPinned_ || count == cascadesWanted_) return false;
        cascadesWanted_ = count;
        // Back to an unfitted scene fit, as constructed: the next
        // setGridBounds takes the full fit and picks the layout, and the
        // first dispatch after it zeroes the stores.
        layout_         = Layout::SceneFit;
        cascadeCount_   = 1;
        gridFitted_     = false;
        cascadesPlaced_ = false;
        scrollPending_  = false;
        needsClear_     = true;
        probeOffset_    = 0;
        updateCounter_  = 0;
        haveWindow_     = false;
        std::memcpy(cOrigin_[0],  gridOrigin_,  sizeof(gridOrigin_));
        std::memcpy(cSpacing_[0], gridSpacing_, sizeof(gridSpacing_));
        for (int a = 0; a < 3; ++a) { cBase_[0][a] = 0; cPrevBase_[0][a] = 0; }
        const uint32_t need = std::max(count, 1u);
        if (need <= storeCascades_) return false;
        destroyStores();
        createStores(need);
        return true;
    }

    ProbeGI::~ProbeGI() {
        VkDevice d = ctx_.device();
        if (pipe_)       vkDestroyPipeline(d, pipe_, nullptr);
        if (pipeLayout_) vkDestroyPipelineLayout(d, pipeLayout_, nullptr);
        if (dsLayout_)   vkDestroyDescriptorSetLayout(d, dsLayout_, nullptr);
        if (descPool_)   vkDestroyDescriptorPool(d, descPool_, nullptr);
        for (auto& b : gridUbos_) destroyBuffer(ctx_.allocator(), b);
        destroyStores();
    }

    void ProbeGI::createPipeline() {
        VkDevice d = ctx_.device();

        VkDescriptorSetLayoutBinding b[14]{};
        auto set = [&](uint32_t i, VkDescriptorType t) {
            b[i].binding = i;
            b[i].descriptorType = t;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        };
        set(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);            // ProbeGridUbo
        set(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);            // lights
        set(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);    // env (PMREM)
        set(3, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);// TLAS
        set(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);            // MaterialDesc[]
        set(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);            // GeometryDesc[]
        set(6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);    // bindless material textures...
        b[6].descriptorCount = kMaxMaterialTextures;          // ...fixed-size array
        set(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);            // EmTri[]
        set(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);            // SH probe store (write side)
        set(9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);            // Chebyshev depth store (write side)
        set(10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);           // SH snapshot (read side)
        set(11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);           // depth snapshot (read side)
        set(12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);           // GpuClusterLight[]...
        b[12].binding = 49;                                   // ...at the deferred set's number for it
        set(13, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);            // depth atlas (write side)
        b[13].binding = 12;

        VkDescriptorSetLayoutCreateInfo dlci{};
        dlci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dlci.bindingCount = 14;
        dlci.pBindings = b;
        check(vkCreateDescriptorSetLayout(d, &dlci, nullptr, &dsLayout_),
              "vkCreateDescriptorSetLayout(probeGI)");

        VkPushConstantRange pc{};
        pc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pc.offset = 0;
        pc.size = 32;// 8×u32 (offset, count, frame, flags (bit 0 shadows, bit 1 fast blend, bit 2 scroll, bit 3 cutout test), emCount, emPower, envMips, pad)
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsLayout_;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pc;
        check(vkCreatePipelineLayout(d, &plci, nullptr, &pipeLayout_),
              "vkCreatePipelineLayout(probeGI)");

        refl_ = reflectSpirvBindings(kProbeUpdateCompSpv);
        queueComputePipeline(ctx_, pipe_, pipeLayout_, kProbeUpdateCompSpv,
                             sizeof(kProbeUpdateCompSpv), "probe_update");
    }

    void ProbeGI::createDescriptorPool() {
        VkDescriptorPoolSize sizes[5]{};
        sizes[0].type            = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        sizes[0].descriptorCount = framesInFlight_ * 2;// grid + lights
        sizes[1].type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        sizes[1].descriptorCount = framesInFlight_ * (1 + kMaxMaterialTextures);// env + bindless
        sizes[2].type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        sizes[2].descriptorCount = framesInFlight_ * 8;// materials + geometry + emissive + SH/depth write + SH/depth snapshot + cluster lights
        sizes[3].type            = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        sizes[3].descriptorCount = framesInFlight_ * 1;
        sizes[4].type            = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        sizes[4].descriptorCount = framesInFlight_;// the depth atlas

        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = framesInFlight_;
        dpci.poolSizeCount = 5;
        dpci.pPoolSizes    = sizes;
        check(vkCreateDescriptorPool(ctx_.device(), &dpci, nullptr, &descPool_),
              "vkCreateDescriptorPool(probeGI)");

        std::vector<VkDescriptorSetLayout> layouts(framesInFlight_, dsLayout_);
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = descPool_;
        ai.descriptorSetCount = framesInFlight_;
        ai.pSetLayouts        = layouts.data();
        sets_.resize(framesInFlight_);
        check(vkAllocateDescriptorSets(ctx_.device(), &ai, sets_.data()),
              "vkAllocateDescriptorSets(probeGI)");
    }

    void ProbeGI::rewriteDescriptors(const DescriptorWriteInputs& in, int onlyFrame) {
        if (sets_.empty()) return;// no ray query: no update pass, no set
        for (uint32_t f = 0; f < framesInFlight_; ++f) {
            if (onlyFrame >= 0 && f != static_cast<uint32_t>(onlyFrame)) continue;
            VkDescriptorBufferInfo gridInfo{};
            gridInfo.buffer = gridUbos_[f].handle;
            gridInfo.range  = VK_WHOLE_SIZE;
            VkDescriptorBufferInfo lightInfo{};
            lightInfo.buffer = in.lightsUbo[f];
            lightInfo.range  = VK_WHOLE_SIZE;
            VkDescriptorImageInfo envInfo{};
            envInfo.sampler     = in.envSampler;
            envInfo.imageView   = in.envView;
            envInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkDescriptorBufferInfo matInfo{};
            matInfo.buffer = in.materialBuf[f];
            matInfo.range  = VK_WHOLE_SIZE;
            VkDescriptorBufferInfo geomInfo{};
            geomInfo.buffer = in.geomDescBuf[f];// per-FIF ring (lean patches flush per slot)
            geomInfo.range  = VK_WHOLE_SIZE;
            VkDescriptorBufferInfo emInfo{};
            emInfo.buffer = in.emissiveTriBuf[f];
            emInfo.range  = VK_WHOLE_SIZE;
            VkDescriptorBufferInfo shInfo{};
            shInfo.buffer = shBuf_.handle;
            shInfo.range  = VK_WHOLE_SIZE;
            VkDescriptorBufferInfo depthInfo{};
            depthInfo.buffer = depthBuf_.handle;
            depthInfo.range  = VK_WHOLE_SIZE;
            VkDescriptorBufferInfo shPrevInfo{};
            shPrevInfo.buffer = prevShBuf_.handle;
            shPrevInfo.range  = VK_WHOLE_SIZE;
            VkDescriptorBufferInfo depthPrevInfo{};
            depthPrevInfo.buffer = prevDepthBuf_.handle;
            depthPrevInfo.range  = VK_WHOLE_SIZE;
            VkDescriptorBufferInfo clusterInfo{};
            clusterInfo.buffer = in.clusterLights[f];
            clusterInfo.range  = VK_WHOLE_SIZE;

            VkAccelerationStructureKHR tlasLocal = in.tlas;
            VkWriteDescriptorSetAccelerationStructureKHR asInfo{};
            asInfo.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
            asInfo.accelerationStructureCount = 1;
            asInfo.pAccelerationStructures = &tlasLocal;

            VkWriteDescriptorSet w[14]{};
            auto setw = [&](int n, uint32_t bind, VkDescriptorType t,
                            const VkDescriptorImageInfo* img, const VkDescriptorBufferInfo* buf) {
                w[n].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[n].dstSet = sets_[f];
                w[n].dstBinding = bind;
                w[n].descriptorCount = 1;
                w[n].descriptorType = t;
                w[n].pImageInfo = img;
                w[n].pBufferInfo = buf;
            };
            setw(0, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         nullptr,  &gridInfo);
            setw(1, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         nullptr,  &lightInfo);
            setw(2, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &envInfo, nullptr);
            setw(3, 3, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nullptr, nullptr);
            w[3].pNext = &asInfo;
            setw(4, 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr,  &matInfo);
            setw(5, 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr,  &geomInfo);
            w[6].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[6].dstSet          = sets_[f];
            w[6].dstBinding      = 6;
            w[6].descriptorCount = in.materialTexCount;
            w[6].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w[6].pImageInfo      = in.materialTex;
            setw(7, 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr,  &emInfo);
            setw(8, 8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr,  &shInfo);
            setw(9, 9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr,  &depthInfo);
            setw(10, 10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,       nullptr,  &shPrevInfo);
            setw(11, 11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,       nullptr,  &depthPrevInfo);
            setw(12, 49, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,       nullptr,  &clusterInfo);
            VkDescriptorImageInfo depthAtlasInfo{VK_NULL_HANDLE, depthAtlas_.view, VK_IMAGE_LAYOUT_GENERAL};
            setw(13, 12, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,        &depthAtlasInfo, nullptr);
            vulkan::updateDescriptorSets(ctx_.device(), 14, w, 0, nullptr);
        }
    }

    void ProbeGI::rewriteEmissive(uint32_t frame, VkBuffer emissiveTriBuf) {
        if (sets_.empty()) return;
        VkDescriptorBufferInfo info{};
        info.buffer = emissiveTriBuf;
        info.range  = VK_WHOLE_SIZE;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = sets_[frame];
        w.dstBinding = 7;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &info;
        vulkan::updateDescriptorSets(ctx_.device(), 1, &w, 0, nullptr);
    }

    void ProbeGI::setGridBounds(const float aabbMin[3], const float aabbMax[3]) {
        uint32_t dims[3] = {kDimX, kDimY, kDimZ};
        // Near-cubic cells within the same probe budget (the stores and the
        // update cost are unchanged), no axis below 1/fitShape_ of its
        // fixed-grid count: 1 is the fixed grid, 2 lets an axis give up
        // half its probes, a large value is fully cubic. Only the scene fit
        // uses these; the cascades below keep kDim*.
        float ext[3];
        for (int a = 0; a < 3; ++a) ext[a] = std::max(aabbMax[a] - aabbMin[a], 0.f);
        const uint32_t fixed[3] = {kDimX, kDimY, kDimZ};
        uint32_t       minDims[3];
        for (int a = 0; a < 3; ++a)
            minDims[a] = static_cast<uint32_t>(std::ceil(static_cast<float>(fixed[a]) / std::max(fitShape_, 1.f)));
        shapedDims(ext, kProbeCount, minDims, dims);
        float newSpacing[3], newOrigin[3];
        for (int a = 0; a < 3; ++a) {
            // Cell-centered probes: spacing = extent/dims, first probe half a
            // cell inside the AABB. The 0.05 m floor keeps a flat scene (zero
            // Y extent) from collapsing the trilinear cell to a divide-by-0.
            const float extent = std::max(aabbMax[a] - aabbMin[a], 0.f);
            newSpacing[a] = std::max(extent / static_cast<float>(dims[a]), 0.05f);
            newOrigin[a]  = aabbMin[a] + 0.5f * newSpacing[a];
        }
        // HYSTERESIS — adopting a new grid WIPES the SH cache (needsClear_),
        // and the wipe collapses the measured ambient scene-wide for the ~8+
        // frames the round-robin needs to refill. Every STRUCTURAL scene
        // change re-fits (VulkanCoreImpl probeGridDirty_), and gameplay churns
        // structure constantly (tracers, casings, decals, muzzle flashes) —
        // an unconditional wipe made every sun-occluded mesh visibly strobe
        // (measured: a 1 cm cube toggled every 5 frames pulsed a Sponza
        // corridor's shadowed ambient 0.4→5.2 mean luminance). Keep the
        // current grid while it still represents the scene: origin within
        // half a cell and spacing within −20 %/+25 % per axis. Out-of-grid
        // points clamp in probeIrradiance, so a slightly-outgrown AABB
        // degrades gracefully; a real scene swap trips the thresholds and
        // takes the full wipe.
        const bool log = kLogProbe.enabled(::threepp::log::Level::Debug);
        // Layout: a scene the fit would cover at more than sceneFitMax_ per
        // probe gets the camera-centred cascades. The AABB then only decides
        // the layout; the windows are placed by recentre.
        const float maxSpacing = std::max(newSpacing[0], std::max(newSpacing[1], newSpacing[2]));
        if (cascadesWanted_ > 0 && maxSpacing > sceneFitMax_) {
            if (layout_ == Layout::Cascades) return;// still too large for a fit; the windows follow the camera
            layout_       = Layout::Cascades;
            cascadeCount_ = std::max(cascadesWanted_, 1u);
            gridDims_[0]  = kDimX;
            gridDims_[1]  = kDimY;
            gridDims_[2]  = kDimZ;
            probeCount_   = kProbeCount;
            for (uint32_t c = 0; c < cascadeCount_; ++c) {
                const float sp = cascadeBase_ * std::pow(4.f, static_cast<float>(c));
                for (int a = 0; a < 3; ++a) cSpacing_[c][a] = sp;
            }
            if (log)
                THREEPP_LOGF(kLogProbe, Debug, "grid CASCADES x%u (scene fit would be %.3f m) base=%.3f m",
                             cascadeCount_, maxSpacing, cascadeBase_);
            gridFitted_     = true;
            cascadesPlaced_ = false;// recentre places the windows; until then nothing samples them
            scrollPending_  = false;
            needsClear_     = true;
            probeOffset_    = 0;
            updateCounter_  = 0;
            haveWindow_     = false;
            return;
        }
        if (layout_ == Layout::Cascades) {
            // The scene shrank into one grid's reach: back to the scene fit,
            // through the full re-fit below (no hysteresis against a window).
            layout_       = Layout::SceneFit;
            cascadeCount_ = 1;
            gridFitted_   = false;
        }
        if (gridFitted_) {
            bool keep = true;
            for (int a = 0; a < 3; ++a) {
                if (newSpacing[a] > gridSpacing_[a] * 1.25f ||
                    newSpacing[a] < gridSpacing_[a] * 0.80f ||
                    std::abs(newOrigin[a] - gridOrigin_[a]) > 0.5f * gridSpacing_[a]) {
                    keep = false;
                    break;
                }
            }
            if (keep) return;
        }
        if (log) {
            THREEPP_LOGF(kLogProbe, Debug, "grid %s origin=(%.6f %.6f %.6f) spacing=(%.6f %.6f %.6f) dims=(%u %u %u)",
                         gridFitted_ ? "REFIT" : "fit", newOrigin[0], newOrigin[1], newOrigin[2],
                         newSpacing[0], newSpacing[1], newSpacing[2], dims[0], dims[1], dims[2]);
        }
        std::memcpy(gridDims_, dims, sizeof(dims));
        probeCount_ = dims[0] * dims[1] * dims[2];
        std::memcpy(gridSpacing_, newSpacing, sizeof(newSpacing));
        std::memcpy(gridOrigin_,  newOrigin,  sizeof(newOrigin));
        std::memcpy(cSpacing_[0], newSpacing, sizeof(newSpacing));
        std::memcpy(cOrigin_[0],  newOrigin,  sizeof(newOrigin));
        for (int a = 0; a < 3; ++a) { cBase_[0][a] = 0; cPrevBase_[0][a] = 0; }
        gridFitted_   = true;
        needsClear_   = true;
        probeOffset_  = 0;
        updateCounter_ = 0;
        haveWindow_    = false;// the fill below invalidates the prev snapshots
    }

    void ProbeGI::recentre(const float camPos[3]) {
        if (layout_ != Layout::Cascades) return;
        const int32_t dims[3] = {static_cast<int32_t>(kDimX), static_cast<int32_t>(kDimY), static_cast<int32_t>(kDimZ)};
        bool moved = false;
        for (uint32_t c = 0; c < cascadeCount_; ++c) {
            for (int a = 0; a < 3; ++a) {
                const float sp = cSpacing_[c][a];
                if (!cascadesPlaced_) {
                    // First placement: the camera in the window's middle cell.
                    cBase_[c][a]     = static_cast<int32_t>(std::floor(camPos[a] / sp)) - dims[a] / 2;
                    cPrevBase_[c][a] = cBase_[c][a];
                } else {
                    // Move by whole cells once the camera has left the middle
                    // cell (a half-cell dead zone each way, so a camera parked
                    // on a cell boundary does not flip the window every frame).
                    const float centre = (static_cast<float>(cBase_[c][a] + dims[a] / 2) + 0.5f) * sp;
                    const int32_t delta = static_cast<int32_t>(std::floor((camPos[a] - centre) / sp + 0.5f));
                    if (delta != 0) {
                        cPrevBase_[c][a] = cBase_[c][a];
                        cBase_[c][a] += delta;
                        moved = true;
                    }
                }
                cOrigin_[c][a] = (static_cast<float>(cBase_[c][a]) + 0.5f) * sp;
            }
        }
        if (moved) scrollPending_ = true;
        cascadesPlaced_ = true;
        std::memcpy(gridOrigin_,  cOrigin_[0],  sizeof(gridOrigin_));
        std::memcpy(gridSpacing_, cSpacing_[0], sizeof(gridSpacing_));
    }

    void ProbeGI::updateGridUbo(uint32_t frame, bool enabled) {
        GridUboData d{};
        std::memcpy(d.origin,  gridOrigin_,  sizeof(gridOrigin_));
        std::memcpy(d.spacing, gridSpacing_, sizeof(gridSpacing_));
        d.atlasInvH = 1.f / static_cast<float>(kAtlasHeight * storeCascades_);
        d.dims[0] = static_cast<int32_t>(gridDims_[0]);
        d.dims[1] = static_cast<int32_t>(gridDims_[1]);
        d.dims[2] = static_cast<int32_t>(gridDims_[2]);
        d.biasScale     = biasScale_;
        d.probeFlags    = (biasAxis_ ? 1 : 0) | (relocMinFront_ > 0.f ? 4 : 0) | (finalGather_ ? 8 : 0) |
                          (warmup_ ? 16 : 0) | (warmupLeft_ > 0 ? 32 : 0) |
                          (warmupLeft_ > kWarmupFrames / 2 ? 64 : 0);// the warm-up's first half
        d.relocMinFront = relocMinFront_;
        d.offsetBase    = static_cast<uint32_t>(storeCascades_ * kProbeCount * 4);
        // Cascades that recentre has not placed yet must not be sampled: the
        // UBO says "disabled" until the first placement (same frame as the
        // first update, so nothing visible changes).
        const bool placed = layout_ != Layout::Cascades || cascadesPlaced_;
        d.enabled      = (enabled && placed) ? 1.f : 0.f;
        d.cascadeCount = static_cast<int32_t>(cascadeCount_);
        for (uint32_t c = 0; c < kCascadesMax; ++c) {
            const bool live = c < cascadeCount_;
            for (int a = 0; a < 3; ++a) {
                d.cOrigin[c][a]   = live ? cOrigin_[c][a] : 0.f;
                d.cSpacing[c][a]  = live ? cSpacing_[c][a] : 1.f;
                d.cBase[c][a]     = live ? cBase_[c][a] : 0;
                d.cPrevBase[c][a] = live ? cPrevBase_[c][a] : 0;
            }
            d.cOrigin[c][3]   = 0.f;
            d.cSpacing[c][3]  = 0.f;
            d.cBase[c][3]     = static_cast<int32_t>(c * kProbeCount);
            d.cPrevBase[c][3] = 0;
        }
        void* mapped = nullptr;
        if (vmaMapMemory(ctx_.allocator(), gridUbos_[frame].alloc, &mapped) == VK_SUCCESS) {
            std::memcpy(mapped, &d, sizeof(d));
            flushHostWrites(ctx_.allocator(), gridUbos_[frame].alloc, 0, sizeof(d));
            vmaUnmapMemory(ctx_.allocator(), gridUbos_[frame].alloc);
        }
    }

    void ProbeGI::declare(rg::RenderGraph& graph, rg::PassBuilder& pass, uint32_t frame) const {
        const rg::Access rw{rg::kCompute | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                    VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                            VK_IMAGE_LAYOUT_UNDEFINED, true};
        pass.use(graph.importBuffer("probe.sh", shBuf_.handle), rw);
        pass.use(graph.importBuffer("probe.depth", depthBuf_.handle), rw);
        pass.use(graph.importBuffer("probe.sh.prev", prevShBuf_.handle), rw);
        pass.use(graph.importBuffer("probe.depth.prev", prevDepthBuf_.handle), rw);
        // The atlas: cleared with the stores (transfer), written by the dispatch.
        const rg::Access atlas{rg::kCompute | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                               VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, true};
        pass.use(graph.importImage("probe.depthAtlas", depthAtlas_.image, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                   VK_IMAGE_LAYOUT_GENERAL), atlas);
        declareDescriptorSet(graph, pass, sets_[frame], 0, refl_, rg::kCompute);
    }

    void ProbeGI::recordDispatch(VkCommandBuffer cb, uint32_t frame,
                                 uint32_t emissiveCount, float emissiveTotalPower,
                                 bool shadows, uint32_t envMipCount, bool fastBlend,
                                 bool cutoutTest) {
        // A full prev-store refresh is needed whenever the canonical stores
        // could differ from prev OUTSIDE the last dispatch's window: the first
        // dispatch of all (prev is uninitialised), and any frame the clear
        // below zeroes the canonical stores under prev's feet.
        bool fullCopy = !haveWindow_;
        bool replace  = false;// this frame runs the replace phase (kReplaceUpdates)
        if (needsClear_) {
            // Fresh fit: zero SH + validity + history so probes bootstrap with
            // α = 1 instead of blending into a stale grid. The depth store is
            // zeroed too — 0u is its "no data" sentinel (sampled as fully
            // visible, so bootstrap can't Chebyshev-reject every probe).
            vkCmdFillBuffer(cb, shBuf_.handle, 0, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cb, depthBuf_.handle, 0, VK_WHOLE_SIZE, 0u);
            // The atlas says the same: no data reads as all clear.
            const VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            const VkClearColorValue clear{{1.f, 1.f, 0.f, 0.f}};
            vkCmdClearColorImage(cb, depthAtlas_.image, VK_IMAGE_LAYOUT_GENERAL, &clear, 1, &all);
            VkMemoryBarrier2 bar{};
            bar.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            bar.srcStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            bar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            bar.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            bar.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &bar;
            vkCmdPipelineBarrier2(cb, &dep);
            needsClear_    = false;
            scrollPending_ = false;// the full clear supersedes a scroll reset
            fullCopy       = true;
            if (warmup_) {
                warmupLeft_ = kWarmupFrames;// the fresh grid fills at the boosted rate
                replace     = true;
            }
        } else if (scrollPending_) {
            // A cascade window moved: reset the slots whose world cell changed
            // (probe_update.comp scroll mode, flags bit 2), before the snapshot
            // so the prev stores see the reset too. The whole prev store is
            // refreshed below: the reset lands outside the last window.
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    pipeLayout_, 0, 1, &sets_[frame], 0, nullptr);
            const uint32_t spc[8] = {0u, kProbeCount, updateCounter_, 4u, 0u, 0u, 1u, 0u};
            vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), spc);
            // (probes, cascades): one row of 16384 per cascade, never the
            // 65536 in X four back to back would be, past the 65535 a device
            // has to accept along one dimension (Intel ANV, lavapipe).
            vkCmdDispatch(cb, kProbeCount, cascadeCount_, 1);
            scrollPending_ = false;
            fullCopy       = true;
            for (uint32_t c = 0; c < cascadeCount_; ++c)
                std::memcpy(cPrevBase_[c], cBase_[c], sizeof(cBase_[c]));
        }

        // One update a frame; on the frame of a full clear, the replace phase's
        // kReplaceUpdates back to back, each reading what the one before it
        // wrote (the snapshot below runs before every one of them).
        const uint32_t sweeps = replace ? kReplaceUpdates : 1u;
        for (uint32_t sweep = 0; sweep < sweeps; ++sweep, fullCopy = false) {
            // Snapshot the canonical stores for this update's reads — but only the
            // part that can have changed. The update reads prev ANYWHERE (the
            // feedback tap samples at ray-hit points, which land wherever the
            // geometry does), so prev must equal canonical over the whole grid.
            // After dispatch k, though, the only probes where they differ are
            // dispatch k's own window: nothing else wrote the canonical stores.
            // So copying just that window before dispatch k+1 restores equality by
            // induction, and the snapshot is byte-for-byte what a full copy would
            // have produced. 10 MB of copy per frame becomes ~1.3 MB.
            //
            // Barrier 1:
            // whatever wrote them last (the previous update's compute, or the
            // needsClear_ fill above) must be visible to the transfer; barrier 2:
            // the copies must land before the dispatch reads the snapshots, and
            // the canonical stores' transfer-READ must retire before the dispatch
            // WRITES them (WAR — execution ordering, covered by the same barrier).
            {
                VkMemoryBarrier2 toCopy{};
                toCopy.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                toCopy.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                       VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                toCopy.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                       VK_ACCESS_2_TRANSFER_WRITE_BIT;
                toCopy.dstStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                toCopy.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT |
                                       VK_ACCESS_2_TRANSFER_WRITE_BIT;
                VkDependencyInfo dep{};
                dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers    = &toCopy;
                vkCmdPipelineBarrier2(cb, &dep);

                // Per cascade, [first, first + n) in that cascade's probe indices,
                // wrapped at probeCount_ into at most two regions. The window
                // never wraps as long as kProbesPerFrame divides the probe count
                // (always for 32×16×32, not for a shaped scene fit), and a silent
                // half-copy would be a needle-in-a-haystack bug. A full copy is
                // one region over every live cascade.
                uint32_t spans[2 * kCascadesMax][2]{};
                uint32_t regionCount = 0;
                if (fullCopy) {
                    spans[0][0] = 0u;
                    spans[0][1] = kProbeCount * cascadeCount_;
                    regionCount = 1;
                } else {
                    for (uint32_t c = 0; c < cascadeCount_; ++c) {
                        const uint32_t first = lastOffset_;
                        const uint32_t n     = lastCount_;
                        const uint32_t n0    = std::min(n, probeCount_ - first);
                        spans[regionCount][0] = c * kProbeCount + first;
                        spans[regionCount][1] = n0;
                        ++regionCount;
                        if (n - n0 > 0) {
                            spans[regionCount][0] = c * kProbeCount;
                            spans[regionCount][1] = n - n0;
                            ++regionCount;
                        }
                    }
                }

                const VkDeviceSize kDepthStride = static_cast<VkDeviceSize>(kDepthTexels) * 4;
                // The relocation offsets follow the same windows, in their region
                // after every SH record of the store.
                const VkDeviceSize offsetRegion = static_cast<VkDeviceSize>(storeCascades_) * kProbeCount * kShStride;

                VkBufferCopy shCopy[4 * kCascadesMax]{}, depthCopy[2 * kCascadesMax]{};
                for (uint32_t i = 0; i < regionCount; ++i) {
                    shCopy[i].srcOffset = shCopy[i].dstOffset = spans[i][0] * kShStride;
                    shCopy[i].size                            = spans[i][1] * kShStride;
                    VkBufferCopy& oc = shCopy[regionCount + i];
                    oc.srcOffset = oc.dstOffset = offsetRegion + spans[i][0] * kOffsetStride;
                    oc.size                     = spans[i][1] * kOffsetStride;
                    depthCopy[i].srcOffset = depthCopy[i].dstOffset = spans[i][0] * kDepthStride;
                    depthCopy[i].size                               = spans[i][1] * kDepthStride;
                }
                vkCmdCopyBuffer(cb, shBuf_.handle, prevShBuf_.handle, 2 * regionCount, shCopy);
                vkCmdCopyBuffer(cb, depthBuf_.handle, prevDepthBuf_.handle, regionCount, depthCopy);

                VkMemoryBarrier2 toCompute{};
                toCompute.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                toCompute.srcStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                toCompute.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT |
                                          VK_ACCESS_2_TRANSFER_READ_BIT;
                toCompute.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                toCompute.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                          VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                dep.pMemoryBarriers = &toCompute;
                vkCmdPipelineBarrier2(cb, &dep);
            }

            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    pipeLayout_, 0, 1, &sets_[frame], 0, nullptr);
            // Per cascade: the round-robin budget, or during the warm-up after a
            // full clear kWarmupBoost times it (all 16384 of a window at the default
            // sizes: every probe updates every frame).
            const uint32_t budget = warmupLeft_ > 0 ? kProbesPerFrame * kWarmupBoost : kProbesPerFrame;
            const uint32_t count  = std::min(budget, probeCount_);
            uint32_t emPowerBits;
            std::memcpy(&emPowerBits, &emissiveTotalPower, sizeof(emPowerBits));
            const uint32_t pc[8] = {probeOffset_, count, updateCounter_,
                                    (shadows ? 1u : 0u) | (fastBlend ? 2u : 0u) | (cutoutTest ? 8u : 0u) |
                                        (replace ? 16u : 0u),// bit 4: the update replaces the radiance
                                    emissiveCount, emPowerBits, envMipCount, 0u};
            vkCmdPushConstants(cb, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            // One window of `count` probes per cascade, a row per cascade (the
            // shader takes the cascade from its workgroup's y): the warm-up's
            // 16384 a window would be 65536 in X at four cascades, past the
            // 65535 a device has to accept along one dimension.
            vkCmdDispatch(cb, count, cascadeCount_, 1);

            // The window this dispatch is about to write, so the NEXT dispatch's
            // snapshot knows what to restore. Tracked per dispatch, not per frame.
            lastOffset_ = probeOffset_;
            lastCount_  = count;
            haveWindow_ = true;

            probeOffset_ = (probeOffset_ + count) % probeCount_;
            ++updateCounter_;
        }
        if (warmupLeft_ > 0) --warmupLeft_;
    }

}// namespace threepp::vulkan
