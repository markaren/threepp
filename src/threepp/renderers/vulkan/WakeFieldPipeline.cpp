#include "threepp/renderers/vulkan/WakeFieldPipeline.hpp"

#include "threepp/renderers/vulkan/EnvKnob.hpp"
#include "threepp/renderers/vulkan/SpirvNoContraction.hpp"
#include "threepp/renderers/vulkan/VulkanContext.hpp"

#include "threepp/renderers/vulkan/shaders/shore_capture.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/shore_jfa.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/shore_refract.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/shore_source.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/shore_wash.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/wake_field.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/wake_ripple.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/wake_tiles.comp.spv.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace threepp::vulkan {

    static_assert(sizeof(WakeFieldPipeline::PushConstants) == 32,
                  "WakeFieldPipeline::PushConstants must match the Pc of wake_field.comp and wake_ripple.comp (32 bytes)");
    static_assert(sizeof(WakeFieldPipeline::TilesPush) == 64, "wake_tiles.comp's Pc");
    static_assert(sizeof(WakeFieldPipeline::ShoreCapturePush) == 56, "shore_capture.comp's Pc");
    static_assert(sizeof(WakeFieldPipeline::ShoreJfaPush) == 48, "shore_jfa.comp's Pc");
    static_assert(sizeof(WakeFieldPipeline::ShoreSourcePush) == 120, "shore_source.comp's Pc");

    namespace {

        constexpr VkFormat kStateFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
        constexpr VkFormat kVelFormat   = VK_FORMAT_R16G16_SFLOAT;
        constexpr VkFormat kAmpFormat   = VK_FORMAT_R32G32B32A32_SFLOAT;
        constexpr VkFormat kWorkFormat  = VK_FORMAT_R32G32_SFLOAT;// what the IFFT's shaders declare
        constexpr VkFormat kSlopeFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
        // The shore's images: its maps, its parcels' last surface, the flood's seeds.
        constexpr VkFormat kShoreMapFormat  = VK_FORMAT_R16G16B16A16_SFLOAT;
        constexpr VkFormat kShoreLastFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
        constexpr VkFormat kShoreSeedFormat = VK_FORMAT_R32_UINT;
        // The flood's rounds: k = 32, 16, ..., 1, then 1 again (shore_jfa.comp).
        constexpr int32_t kShoreJfaSteps[7] = {32, 16, 8, 4, 2, 1, 1};
        // ... and of the depth the waves feel (its modes 3 and 4): as far as 127
        // texels, 32 m in the near window.
        constexpr int32_t kShoreSurgeSteps[7] = {64, 32, 16, 8, 4, 2, 1};
        constexpr VkDeviceSize kTableBytes =
                sizeof(WakeTableGpu) + DisplacedMesh::kMaxWakeSources * sizeof(DisplacedMesh::WakeSource);
        // The source lists follow (ocean_wake_lists.glsl's OCEAN_WAKE_LISTS_OFFSET is this offset).
        static_assert(kTableBytes == 88 + 76 * kWakeTablePatches + 72 * 256 && DisplacedMesh::kMaxWakeSources == 256,
                      "ocean_wake_lists.glsl's OCEAN_WAKE_LISTS_OFFSET and OCEAN_WAKE_MAX_SOURCES");
        constexpr VkDeviceSize kListBytes = sizeof(WakeSourceListsGpu) + kWakeListIndices * sizeof(uint32_t);

        // The producers' tiles (State::tiles): a 16-byte dispatch a producer's
        // layer, then two arrays of flags, the lists and the ripples' cells,
        // each a word a tile (a cell) of every producer's layer.
        using State = WakeFieldPipeline::State;
        constexpr VkDeviceSize kTileArgsBytes = 16;
        VkDeviceSize tileCount(const State& st) {
            return VkDeviceSize(st.tileSide) * st.tileSide;
        }
        VkDeviceSize tileArgsOffset(uint32_t layer) {
            return layer * kTileArgsBytes;
        }
        VkDeviceSize tileFlagsOffset(const State& st, uint32_t parity, uint32_t layer) {
            return st.appLayers * kTileArgsBytes + (VkDeviceSize(parity) * st.appLayers + layer) * tileCount(st) * 4u;
        }
        VkDeviceSize tileListOffset(const State& st, uint32_t layer) {
            return st.appLayers * kTileArgsBytes + (2u * VkDeviceSize(st.appLayers) + layer) * tileCount(st) * 4u;
        }
        VkDeviceSize tileCellsOffset(const State& st, uint32_t layer) {
            return st.appLayers * kTileArgsBytes + 3u * VkDeviceSize(st.appLayers) * tileCount(st) * 4u +
                   VkDeviceSize(layer) * st.cellSide * st.cellSide * 4u;
        }
        // A carry of the hull's flow past this many texels in one step lists
        // every tile of the patch (wake_tiles.comp's loop over the last step's
        // flags grows with it).
        constexpr double kTileReachMax = 60.0;
        constexpr double kPi           = 3.14159265358979323846;

        // Whether the field's step (wake_field.comp, SETTLE) can take anything
        // from source `s` at a texel of patch `g`: false only where its loop
        // passes over the source at every texel, so leaving it out of the
        // patch's list changes nothing. That loop passes over one that only
        // forces the ripples, with a push or a flux (the same test in the same
        // order: a NaN fails a comparison there as here), and one whose
        // squared distance from every texel centre exceeds 24 r^2. The patch's
        // square holds its texel centres, so a segment whose box, grown by the
        // reach and a margin above any rounding of the shader's float
        // arithmetic, misses the square is out of reach at every texel.
        // Anything not finite, the source's or the patch's, is kept.
        bool fieldSourceReaches(const DisplacedMesh::WakeSource& s, const WakePatchGpu& g) {
            if ((s.push != 0.0f || s.flux != 0.0f) && s.foam <= 0.0f && s.aeration <= 0.0f && s.turbulence <= 0.0f &&
                s.lane <= 0.0f) {
                return false;
            }
            const float reach = std::sqrt(24.0f) * std::abs(s.radius);
            const float m     = reach * (1.0f + 1e-3f) + g.texel + 0.01f;
            const float lo[2] = {std::min(s.x0, s.x1) - m, std::min(s.z0, s.z1) - m};
            const float hi[2] = {std::max(s.x0, s.x1) + m, std::max(s.z0, s.z1) + m};
            if (!std::isfinite(lo[0]) || !std::isfinite(lo[1]) || !std::isfinite(hi[0]) || !std::isfinite(hi[1]) ||
                !std::isfinite(g.originX) || !std::isfinite(g.originZ) || !std::isfinite(g.size)) {
                return true;
            }
            return hi[0] >= g.originX && lo[0] <= g.originX + g.size && hi[1] >= g.originZ && lo[1] <= g.originZ + g.size;
        }

        constexpr VkImageUsageFlags kUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                             VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

        VkImageView viewOf(VulkanContext& ctx, VkImage image, VkFormat format, VkImageViewType type,
                           uint32_t baseMip, uint32_t mips, uint32_t layers, const char* name) {
            VkImageViewCreateInfo vci{};
            vci.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vci.image            = image;
            vci.viewType         = type;
            vci.format           = format;
            vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, baseMip, mips, 0, layers};
            VkImageView view = VK_NULL_HANDLE;
            check(createImageView(ctx.device(), &vci, nullptr, &view), "createImageView(wakeField)");
            ctx.setObjectName(view, name);
            return view;
        }

        void arrayImage(VulkanContext& ctx, VkFormat format, uint32_t res, uint32_t layers, uint32_t mips,
                        const char* name, VkImage& image, VmaAllocation& alloc, VkImageView& view) {
            VkImageCreateInfo ici{};
            ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType     = VK_IMAGE_TYPE_2D;
            ici.format        = format;
            ici.extent        = {res, res, 1};
            ici.mipLevels     = mips;
            ici.arrayLayers   = layers;
            ici.samples       = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
            ici.usage         = kUsage;
            ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VmaAllocationCreateInfo aci{};
            aci.usage = VMA_MEMORY_USAGE_AUTO;
            check(vmaCreateImage(ctx.allocator(), &ici, &aci, &image, &alloc, nullptr), "vmaCreateImage(wakeField)");
            ctx.setObjectName(image, name);
            view = viewOf(ctx, image, format, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, mips, layers, name);
        }

        // One rg32f plane as the ocean's IFFT takes them.
        water::OceanImage planeImage(VulkanContext& ctx, uint32_t res, const char* name) {
            water::OceanImage img{};
            img.format = kWorkFormat;
            img.width  = res;
            img.height = res;
            VkImageCreateInfo ici{};
            ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType     = VK_IMAGE_TYPE_2D;
            ici.format        = kWorkFormat;
            ici.extent        = {res, res, 1};
            ici.mipLevels     = 1;
            ici.arrayLayers   = 1;
            ici.samples       = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
            ici.usage         = kUsage;
            ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VmaAllocationCreateInfo aci{};
            aci.usage = VMA_MEMORY_USAGE_AUTO;
            check(vmaCreateImage(ctx.allocator(), &ici, &aci, &img.image, &img.alloc, nullptr),
                  "vmaCreateImage(wakeField ripple plane)");
            ctx.setObjectName(img.image, name);
            img.view = viewOf(ctx, img.image, kWorkFormat, VK_IMAGE_VIEW_TYPE_2D, 0, 1, 1, name);
            return img;
        }

        // UNDEFINED -> GENERAL, zeroed (every mip and layer).
        void clearToGeneral(VkCommandBuffer cb, VkImage image) {
            VkImageMemoryBarrier imb{};
            imb.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            imb.oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED;
            imb.newLayout           = VK_IMAGE_LAYOUT_GENERAL;
            imb.srcAccessMask       = 0;
            imb.dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
            imb.image               = image;
            imb.subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
            imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &imb);
            const VkClearColorValue cc{};
            vkCmdClearColorImage(cb, image, VK_IMAGE_LAYOUT_GENERAL, &cc, 1, &imb.subresourceRange);
            imb.oldLayout     = VK_IMAGE_LAYOUT_GENERAL;
            imb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            imb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &imb);
        }

        void memoryBarrier(VkCommandBuffer cb, VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                           VkPipelineStageFlags dstStage, VkAccessFlags dstAccess) {
            VkMemoryBarrier mb{};
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = srcAccess;
            mb.dstAccessMask = dstAccess;
            vkCmdPipelineBarrier(cb, srcStage, dstStage, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }

        // Compute writes of one dispatch -> compute reads and writes of the next.
        void computeBarrier(VkCommandBuffer cb) {
            memoryBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }

        // A pipeline of the field. Its shaders carry their results from one
        // step to the next: the field's state and flow, the ripples' spectra,
        // the shore's maps, depths and bend. A driver may contract a * b + c
        // into an fma or not, per pipeline compile, so two processes can
        // round the same expression differently (vulkan::setNoContraction);
        // in a field that carries its values on, such an ulp grows into a
        // different field. Every float result of these modules is therefore
        // decorated NoContraction whether or not the process-wide option is on
        // (with it on, the backend's own pass finds them decorated and adds
        // nothing).
        template<size_t N>
        void queueFieldPipeline(VulkanContext& ctx, VkPipeline& out, VkPipelineLayout layout,
                                const uint32_t (&spv)[N], const char* what) {
            queueComputePipeline(ctx, out, layout, addNoContraction(spv), what);
        }

    }// namespace

    WakeFieldPipeline::WakeFieldPipeline(VulkanContext& ctx)
        : ctx_(ctx) {
        createPipeline();
    }

    WakeFieldPipeline::~WakeFieldPipeline() {
        VkDevice d = ctx_.device();
        if (dummyView_)            vkDestroyImageView(d, dummyView_, nullptr);
        if (dummyImage_)           vmaDestroyImage(ctx_.allocator(), dummyImage_, dummyAlloc_);
        if (pipeline_)             vkDestroyPipeline(d, pipeline_, nullptr);
        if (pipelineLayout_)       vkDestroyPipelineLayout(d, pipelineLayout_, nullptr);
        if (dsLayout_)             vkDestroyDescriptorSetLayout(d, dsLayout_, nullptr);
        if (ripplePipeline_)       vkDestroyPipeline(d, ripplePipeline_, nullptr);
        if (ripplePipelineLayout_) vkDestroyPipelineLayout(d, ripplePipelineLayout_, nullptr);
        if (tilesPipeline_)        vkDestroyPipeline(d, tilesPipeline_, nullptr);
        if (tilesPipelineLayout_)  vkDestroyPipelineLayout(d, tilesPipelineLayout_, nullptr);
        if (rippleDsLayout_)       vkDestroyDescriptorSetLayout(d, rippleDsLayout_, nullptr);
        if (descPool_)             vkDestroyDescriptorPool(d, descPool_, nullptr);
        if (sampler_)              vkDestroySampler(d, sampler_, nullptr);
        if (rippleSampler_)        vkDestroySampler(d, rippleSampler_, nullptr);
        if (capturePipeline_)      vkDestroyPipeline(d, capturePipeline_, nullptr);
        if (capturePipeLayout_)    vkDestroyPipelineLayout(d, capturePipeLayout_, nullptr);
        if (captureDsLayout_)      vkDestroyDescriptorSetLayout(d, captureDsLayout_, nullptr);
        if (jfaPipeline_)          vkDestroyPipeline(d, jfaPipeline_, nullptr);
        if (jfaPipeLayout_)        vkDestroyPipelineLayout(d, jfaPipeLayout_, nullptr);
        if (jfaDsLayout_)          vkDestroyDescriptorSetLayout(d, jfaDsLayout_, nullptr);
        if (sourcePipeline_)       vkDestroyPipeline(d, sourcePipeline_, nullptr);
        if (washPipeline_)         vkDestroyPipeline(d, washPipeline_, nullptr);
        if (sourcePipeLayout_)     vkDestroyPipelineLayout(d, sourcePipeLayout_, nullptr);
        if (sourceDsLayout_)       vkDestroyDescriptorSetLayout(d, sourceDsLayout_, nullptr);
        if (refractPipeline_)      vkDestroyPipeline(d, refractPipeline_, nullptr);
        if (refractPipeLayout_)    vkDestroyPipelineLayout(d, refractPipeLayout_, nullptr);
        if (shorePool_)            vkDestroyDescriptorPool(d, shorePool_, nullptr);
    }

    void WakeFieldPipeline::createPipeline() {
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset     = 0;
        pcr.size       = sizeof(PushConstants);

        // wake_field.comp. Bindings: 0, 1 = state sources, 2 = velocity source
        // (combined image samplers over the array images); 3 = state target,
        // 4 = velocity target (storage images); 5 = the ripples' slopes (where
        // their waves break), or the 1x1 stand-in.
        {
            std::array<VkDescriptorSetLayoutBinding, 6> bb{};
            for (uint32_t i = 0; i < 6; ++i) {
                bb[i].binding         = i;
                bb[i].descriptorType  = (i < 3 || i == 5) ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                          : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                bb[i].descriptorCount = 1;
                bb[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo dlci{};
            dlci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dlci.bindingCount = static_cast<uint32_t>(bb.size());
            dlci.pBindings    = bb.data();
            check(vkCreateDescriptorSetLayout(ctx_.device(), &dlci, nullptr, &dsLayout_),
                  "vkCreateDescriptorSetLayout(wakeField)");

            VkPipelineLayoutCreateInfo plci{};
            plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plci.setLayoutCount         = 1;
            plci.pSetLayouts            = &dsLayout_;
            plci.pushConstantRangeCount = 1;
            plci.pPushConstantRanges    = &pcr;
            check(vkCreatePipelineLayout(ctx_.device(), &plci, nullptr, &pipelineLayout_),
                  "vkCreatePipelineLayout(wakeField)");
            queueFieldPipeline(ctx_, pipeline_, pipelineLayout_, kWakeFieldCompSpv, "wakeField");
        }

        // wake_ripple.comp. Bindings: 0 = the spectra (array), 1 = the patch's
        // FFT field, 2 = mip 0 of the slopes (array). All storage images.
        {
            std::array<VkDescriptorSetLayoutBinding, 3> bb{};
            for (uint32_t i = 0; i < 3; ++i) {
                bb[i].binding         = i;
                bb[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                bb[i].descriptorCount = 1;
                bb[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo dlci{};
            dlci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dlci.bindingCount = static_cast<uint32_t>(bb.size());
            dlci.pBindings    = bb.data();
            check(vkCreateDescriptorSetLayout(ctx_.device(), &dlci, nullptr, &rippleDsLayout_),
                  "vkCreateDescriptorSetLayout(wakeRipple)");

            VkPipelineLayoutCreateInfo plci{};
            plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plci.setLayoutCount         = 1;
            plci.pSetLayouts            = &rippleDsLayout_;
            plci.pushConstantRangeCount = 1;
            plci.pPushConstantRanges    = &pcr;
            check(vkCreatePipelineLayout(ctx_.device(), &plci, nullptr, &ripplePipelineLayout_),
                  "vkCreatePipelineLayout(wakeRipple)");
            queueFieldPipeline(ctx_, ripplePipeline_, ripplePipelineLayout_, kWakeRippleCompSpv, "wakeRipple");
        }

        // wake_tiles.comp: a producer's tiles, all through buffer addresses.
        {
            VkPushConstantRange tr{};
            tr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            tr.size       = sizeof(TilesPush);
            VkPipelineLayoutCreateInfo plci{};
            plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plci.pushConstantRangeCount = 1;
            plci.pPushConstantRanges    = &tr;
            check(vkCreatePipelineLayout(ctx_.device(), &plci, nullptr, &tilesPipelineLayout_),
                  "vkCreatePipelineLayout(wakeTiles)");
            queueFieldPipeline(ctx_, tilesPipeline_, tilesPipelineLayout_, kWakeTilesCompSpv, "wakeTiles");
        }

        // An ocean: three sets for the field (one per dispatch of a step) and
        // one a patch for its ripples; freed with its State.
        const uint32_t ripSets = DisplacedMesh::kMaxWakePatches * kMaxOceans;
        std::array<VkDescriptorPoolSize, 2> ps{};
        ps[0].type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        ps[0].descriptorCount = 4 * 3 * kMaxOceans;
        ps[1].type            = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        ps[1].descriptorCount = 2 * 3 * kMaxOceans + 3 * ripSets;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dpci.maxSets       = 3 * kMaxOceans + ripSets;
        dpci.poolSizeCount = static_cast<uint32_t>(ps.size());
        dpci.pPoolSizes    = ps.data();
        check(vkCreateDescriptorPool(ctx_.device(), &dpci, nullptr, &descPool_),
              "vkCreateDescriptorPool(wakeField)");

        // LINEAR, and a zero border: water outside a patch is undisturbed, and
        // that is also what a step reads where the patch has just arrived.
        VkSamplerCreateInfo sci{};
        sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter    = VK_FILTER_LINEAR;
        sci.minFilter    = VK_FILTER_LINEAR;
        sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        sci.borderColor  = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
        sci.maxLod       = VK_LOD_CLAMP_NONE;
        check(vkCreateSampler(ctx_.device(), &sci, nullptr, &sampler_), "vkCreateSampler(wakeField)");

        // The ripples': a period of the patch's sea, so REPEAT; trilinear and
        // anisotropic, because a pixel on water seen along the surface is a
        // long strip.
        VkSamplerCreateInfo rci{};
        rci.sType            = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        rci.magFilter        = VK_FILTER_LINEAR;
        rci.minFilter        = VK_FILTER_LINEAR;
        rci.mipmapMode       = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        rci.addressModeU     = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        rci.addressModeV     = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        rci.addressModeW     = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        rci.anisotropyEnable = VK_TRUE;
        rci.maxAnisotropy    = 16.0f;
        rci.maxLod           = VK_LOD_CLAMP_NONE;
        check(vkCreateSampler(ctx_.device(), &rci, nullptr, &rippleSampler_), "vkCreateSampler(wakeRipple)");

        arrayImage(ctx_, kStateFormat, 1, 1, 1, "oceanWakeDummy (1x1, bindings 78 and 79 placeholder)",
                   dummyImage_, dummyAlloc_, dummyView_);

        if (ctx_.rayQuerySupported()) createShorePipelines();
    }

    bool WakeFieldPipeline::shoreSupported() const {
        return capturePipeline_ != VK_NULL_HANDLE;
    }

    void WakeFieldPipeline::createShorePipelines() {
        auto setLayout = [&](std::initializer_list<VkDescriptorType> types, const char* what) {
            std::array<VkDescriptorSetLayoutBinding, 4> bb{};
            uint32_t n = 0;
            for (const VkDescriptorType t : types) {
                bb[n].binding         = n;
                bb[n].descriptorType  = t;
                bb[n].descriptorCount = 1;
                bb[n].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
                ++n;
            }
            VkDescriptorSetLayoutCreateInfo dlci{};
            dlci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dlci.bindingCount = n;
            dlci.pBindings    = bb.data();
            VkDescriptorSetLayout l = VK_NULL_HANDLE;
            check(vkCreateDescriptorSetLayout(ctx_.device(), &dlci, nullptr, &l), what);
            return l;
        };
        auto pipeLayout = [&](const VkDescriptorSetLayout* sets, uint32_t count, uint32_t pushBytes, const char* what) {
            VkPushConstantRange pcr{};
            pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            pcr.size       = pushBytes;
            VkPipelineLayoutCreateInfo plci{};
            plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plci.setLayoutCount         = count;
            plci.pSetLayouts            = sets;
            plci.pushConstantRangeCount = 1;
            plci.pPushConstantRanges    = &pcr;
            VkPipelineLayout l = VK_NULL_HANDLE;
            check(vkCreatePipelineLayout(ctx_.device(), &plci, nullptr, &l), what);
            return l;
        };
        constexpr VkDescriptorType kStorage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;

        // shore_capture.comp: the TLAS, the seeds, the map.
        captureDsLayout_   = setLayout({VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, kStorage, kStorage},
                                       "vkCreateDescriptorSetLayout(shoreCapture)");
        capturePipeLayout_ = pipeLayout(&captureDsLayout_, 1, sizeof(ShoreCapturePush), "vkCreatePipelineLayout(shoreCapture)");
        queueFieldPipeline(ctx_, capturePipeline_, capturePipeLayout_, kShoreCaptureCompSpv, "shoreCapture");
        // shore_jfa.comp: seeds in, seeds out, the map.
        jfaDsLayout_   = setLayout({kStorage, kStorage, kStorage}, "vkCreateDescriptorSetLayout(shoreJfa)");
        jfaPipeLayout_ = pipeLayout(&jfaDsLayout_, 1, sizeof(ShoreJfaPush), "vkCreatePipelineLayout(shoreJfa)");
        queueFieldPipeline(ctx_, jfaPipeline_, jfaPipeLayout_, kShoreJfaCompSpv, "shoreJfa");
        // shore_source.comp's own set (its set 1; set 0 is the ocean's displace
        // set, whose layout it is made with on first use): the map (sampled),
        // the field's state and flow, the parcels' last surface.
        sourceDsLayout_ = setLayout({VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kStorage, kStorage, kStorage},
                                    "vkCreateDescriptorSetLayout(shoreSource)");
        // shore_refract.comp: the bend, everything through buffer addresses.
        refractPipeLayout_ = pipeLayout(nullptr, 0, sizeof(ShoreRefractPush), "vkCreatePipelineLayout(shoreRefract)");
        queueFieldPipeline(ctx_, refractPipeline_, refractPipeLayout_, kShoreRefractCompSpv, "shoreRefract");

        // An ocean: a capture set a frame in flight, two flood sets, a source set.
        std::array<VkDescriptorPoolSize, 3> ps{};
        ps[0].type            = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        ps[0].descriptorCount = 2 * kMaxOceans;
        ps[1].type            = kStorage;
        ps[1].descriptorCount = (2 * 2 + 2 * 3 + 3) * kMaxOceans;
        ps[2].type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        ps[2].descriptorCount = kMaxOceans;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dpci.maxSets       = 5 * kMaxOceans;
        dpci.poolSizeCount = static_cast<uint32_t>(ps.size());
        dpci.pPoolSizes    = ps.data();
        check(vkCreateDescriptorPool(ctx_.device(), &dpci, nullptr, &shorePool_), "vkCreateDescriptorPool(shore)");
    }

    void WakeFieldPipeline::initDummy(VkCommandBuffer cb) {
        clearToGeneral(cb, dummyImage_);
    }

    std::unique_ptr<WakeFieldPipeline::State> WakeFieldPipeline::createState(uint32_t res, uint32_t layers,
                                                                              uint32_t rippleRes, bool shore) {
        auto st = std::make_unique<State>();
        st->res       = std::clamp(res, 64u, 2048u);
        st->shoreOn   = shore && shoreSupported();
        st->appLayers = std::clamp(layers, st->shoreOn ? 0u : 1u, DisplacedMesh::kMaxWakePatches);
        st->layers    = st->appLayers + (st->shoreOn ? kShoreLayers : 0u);
        if (st->appLayers == 0u) rippleRes = 0u;// the ripples are the producers'
        for (uint32_t i = 0; i < kShoreLayers; ++i) st->shoreSize[i] = kShoreTexel[i] * static_cast<float>(st->res);
        static const char* const kNames[5] = {"ocean.wake.stateA", "ocean.wake.stateB", "ocean.wake.stateC",
                                              "ocean.wake.velA", "ocean.wake.velB"};
        for (uint32_t i = 0; i < 5; ++i) {
            arrayImage(ctx_, i < 3 ? kStateFormat : kVelFormat, st->res, st->layers, 1, kNames[i],
                       st->image[i], st->alloc[i], st->view[i]);
        }
        st->table = createBuffer(ctx_.allocator(), ctx_.device(), kTableBytes + kListBytes,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VMA_MEMORY_USAGE_AUTO);
        ctx_.setObjectName(st->table.handle, "ocean.wake.table");

        std::array<VkDescriptorSetLayout, 3> layouts{dsLayout_, dsLayout_, dsLayout_};
        VkDescriptorSetAllocateInfo dai{};
        dai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dai.descriptorPool     = descPool_;
        dai.descriptorSetCount = 3;
        dai.pSetLayouts        = layouts.data();
        check(vkAllocateDescriptorSets(ctx_.device(), &dai, st->ds.data()), "vkAllocateDescriptorSets(wakeField)");

        // image index bound at (state0, state1, vel, stateOut, velOut), per dispatch
        static constexpr uint32_t kBind[3][5] = {
                {0, 0, 3, 1, 4},// advect:  A, velA        -> B, velB
                {0, 1, 3, 2, 4},// correct: A, B, velA     -> C   (velB bound, not written)
                {2, 2, 4, 0, 3},// settle:  C, velB        -> A, velA
        };
        for (uint32_t m = 0; m < 3; ++m) {
            std::array<VkDescriptorImageInfo, 5> ii{};
            std::array<VkWriteDescriptorSet, 5>  ws{};
            for (uint32_t b = 0; b < 5; ++b) {
                ii[b].sampler     = b < 3 ? sampler_ : VK_NULL_HANDLE;
                ii[b].imageView   = st->view[kBind[m][b]];
                ii[b].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                ws[b].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                ws[b].dstSet          = st->ds[m];
                ws[b].dstBinding      = b;
                ws[b].descriptorCount = 1;
                ws[b].descriptorType  = b < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                ws[b].pImageInfo      = &ii[b];
            }
            updateDescriptorSets(ctx_.device(), uint32_t(ws.size()), ws.data(), 0, nullptr);
        }

        if (rippleRes > 0u) {
            uint32_t n = 128u;
            while (n * 2u <= std::min(rippleRes, 1024u)) n *= 2u;
            st->rippleRes = n;
            uint32_t mips = 1u;
            while ((n >> mips) >= 4u) ++mips;// down to 4 texels a side
            st->rippleMips = mips;
            // (the producers' layers only: the shore's windows have no ripples)
            arrayImage(ctx_, kAmpFormat, n, st->appLayers, 1, "ocean.wake.rippleSpectrum",
                       st->ampImage, st->ampAlloc, st->ampView);
            arrayImage(ctx_, kSlopeFormat, n, st->appLayers, mips, "ocean.wake.rippleSlopes",
                       st->slopeImage, st->slopeAlloc, st->slopeView);
            st->slopeTarget = viewOf(ctx_, st->slopeImage, kSlopeFormat, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, 1, st->appLayers,
                                     "ocean.wake.rippleSlopes (mip 0)");
            st->ifft    = std::make_unique<water::IFFT>(ctx_, n, st->appLayers);
            // Only the butterfly path ping-pongs through a scratch plane; the
            // shared-memory one works in place.
            if (st->ifft->path() != water::IFFT::Path::Shared) {
                st->scratch = planeImage(ctx_, n, "ocean.wake.rippleScratch");
            }

            std::array<VkDescriptorSetLayout, DisplacedMesh::kMaxWakePatches> rl{};
            rl.fill(rippleDsLayout_);
            VkDescriptorSetAllocateInfo rai{};
            rai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            rai.descriptorPool     = descPool_;
            rai.descriptorSetCount = st->appLayers;
            rai.pSetLayouts        = rl.data();
            check(vkAllocateDescriptorSets(ctx_.device(), &rai, st->rippleDs.data()),
                  "vkAllocateDescriptorSets(wakeRipple)");
            for (uint32_t i = 0; i < st->appLayers; ++i) {
                st->work[i] = planeImage(ctx_, n, "ocean.wake.rippleField");
                std::array<VkDescriptorImageInfo, 3> ii{};
                std::array<VkWriteDescriptorSet, 3>  ws{};
                const VkImageView views[3] = {st->ampView, st->work[i].view, st->slopeTarget};
                for (uint32_t b = 0; b < 3; ++b) {
                    ii[b].imageView   = views[b];
                    ii[b].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                    ws[b].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    ws[b].dstSet          = st->rippleDs[i];
                    ws[b].dstBinding      = b;
                    ws[b].descriptorCount = 1;
                    ws[b].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                    ws[b].pImageInfo      = &ii[b];
                }
                updateDescriptorSets(ctx_.device(), uint32_t(ws.size()), ws.data(), 0, nullptr);
            }
        }
        // The field's binding 5: the ripples' slopes, or the stand-in.
        for (uint32_t m = 0; m < 3; ++m) {
            VkDescriptorImageInfo ri{};
            ri.sampler     = rippleSampler_;
            ri.imageView   = st->slopeView != VK_NULL_HANDLE ? st->slopeView : dummyView_;
            ri.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkWriteDescriptorSet w{};
            w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet          = st->ds[m];
            w.dstBinding      = 5;
            w.descriptorCount = 1;
            w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo      = &ri;
            updateDescriptorSets(ctx_.device(), 1, &w, 0, nullptr);
        }

        if (st->shoreOn) {
            static const char* const kShoreNames[4] = {"ocean.shore.map", "ocean.shore.seedsA", "ocean.shore.seedsB",
                                                       "ocean.shore.lastSurface"};
            for (uint32_t i = 0; i < 4; ++i) {
                arrayImage(ctx_, i == 0 ? kShoreMapFormat : i == 3 ? kShoreLastFormat : kShoreSeedFormat, st->res, kShoreLayers, 1,
                           kShoreNames[i], st->shoreImage[i], st->shoreAlloc[i], st->shoreView[i]);
            }
            std::array<VkDescriptorSetLayout, 5> sl{captureDsLayout_, captureDsLayout_, jfaDsLayout_, jfaDsLayout_,
                                                    sourceDsLayout_};
            std::array<VkDescriptorSet, 5> sets{};
            VkDescriptorSetAllocateInfo sai{};
            sai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            sai.descriptorPool     = shorePool_;
            sai.descriptorSetCount = 5;
            sai.pSetLayouts        = sl.data();
            check(vkAllocateDescriptorSets(ctx_.device(), &sai, sets.data()), "vkAllocateDescriptorSets(shore)");
            st->captureDs = {sets[0], sets[1]};
            st->jfaDs     = {sets[2], sets[3]};
            st->sourceDs  = sets[4];

            std::vector<VkDescriptorImageInfo> ii;
            std::vector<VkWriteDescriptorSet>  ws;
            ii.reserve(16);
            auto image = [&](VkDescriptorSet set, uint32_t binding, VkImageView view, bool sampled) {
                ii.push_back({sampled ? sampler_ : VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL});
                VkWriteDescriptorSet w{};
                w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet          = set;
                w.dstBinding      = binding;
                w.descriptorCount = 1;
                w.descriptorType  = sampled ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                w.pImageInfo      = &ii.back();
                ws.push_back(w);
            };
            for (uint32_t f = 0; f < 2; ++f) {// (binding 0, the TLAS, when it is first traced)
                image(st->captureDs[f], 1, st->shoreView[1], false);
                image(st->captureDs[f], 2, st->shoreView[0], false);
            }
            image(st->jfaDs[0], 0, st->shoreView[1], false);
            image(st->jfaDs[0], 1, st->shoreView[2], false);
            image(st->jfaDs[0], 2, st->shoreView[0], false);
            image(st->jfaDs[1], 0, st->shoreView[2], false);
            image(st->jfaDs[1], 1, st->shoreView[1], false);
            image(st->jfaDs[1], 2, st->shoreView[0], false);
            image(st->sourceDs, 0, st->shoreView[0], true);
            image(st->sourceDs, 1, st->view[0], false);// stateA: what the step leaves and the shade samples
            image(st->sourceDs, 2, st->view[3], false);// velA
            image(st->sourceDs, 3, st->shoreView[3], false);
            updateDescriptorSets(ctx_.device(), uint32_t(ws.size()), ws.data(), 0, nullptr);

            for (uint32_t f = 0; f < 2; ++f) {
                st->countBuf[f] = createBuffer(ctx_.allocator(), ctx_.device(), (kShoreLayers + 1u) * sizeof(uint32_t),// (the last the wash's: State::washNear)
                                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                               VMA_MEMORY_USAGE_AUTO,
                                               VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
                ctx_.setObjectName(st->countBuf[f].handle, "ocean.shore.seedCount");
                VmaAllocationInfo info{};
                vmaGetAllocationInfo(ctx_.allocator(), st->countBuf[f].alloc, &info);
                st->countPtr[f] = static_cast<uint32_t*>(info.pMappedData);
                if (st->countPtr[f]) st->countPtr[f][kShoreLayers] = 0xffffffffu;
            }
            // The depth: the header, then a float a texel of each window
            // (8 MB at the default 1024 a side), then the bend's table (6
            // floats a cell of each window: 8.4 MB at 512 cells a side).
            st->wetX.fill(std::numeric_limits<float>::quiet_NaN());
            st->wetZ.fill(std::numeric_limits<float>::quiet_NaN());
            st->shoreDepth = createBuffer(ctx_.allocator(), ctx_.device(), shoreTableBytes(st->res),
                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                          VMA_MEMORY_USAGE_AUTO);
            ctx_.setObjectName(st->shoreDepth.handle, "ocean.shore.depth");
            // The bend's solve (a slot a window: 8 floats a cell after the k0
            // it took, 8.4 MB at 512; then the chop's, the near window's: 2
            // floats a cell, 2.1 MB), its raw fields (8 floats a cell of one
            // window, 2 of the chop's and the surf's S: 11.5 MB) and the far
            // window's fetch marches (9.4 MB).
            st->bendRes  = shoreBendRes(st->res);
            const VkDeviceSize cells = VkDeviceSize(st->bendRes) * st->bendRes;
            st->bendWork = createBuffer(ctx_.allocator(), ctx_.device(),
                                        kShoreLayers * (16u + cells * 8u * sizeof(float)) + cells * 2u * sizeof(float),
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                        VMA_MEMORY_USAGE_AUTO);
            ctx_.setObjectName(st->bendWork.handle, "ocean.shore.bendWork");
            st->bendTemp = createBuffer(ctx_.allocator(), ctx_.device(), cells * 11u * sizeof(float),
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                        VMA_MEMORY_USAGE_AUTO);
            ctx_.setObjectName(st->bendTemp.handle, "ocean.shore.bendTemp");
            st->bendFetch = createBuffer(ctx_.allocator(), ctx_.device(), cells * kShoreFetchDirs * sizeof(float),
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                         VMA_MEMORY_USAGE_AUTO);
            ctx_.setObjectName(st->bendFetch.handle, "ocean.shore.bendFetch");
            st->landMask = createBuffer(ctx_.allocator(), ctx_.device(),
                                        kShoreLayers * (VkDeviceSize(st->res) * st->res / 32u) * sizeof(uint32_t),
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                        VMA_MEMORY_USAGE_AUTO);
            ctx_.setObjectName(st->landMask.handle, "ocean.shore.land");
        }

        // The producers' tiles (the shore's windows are stepped whole): 1.3 MB
        // for six producers at 1024 a side with ripples at 512. A patch of
        // more tiles than a dispatch can count workgroups (2048 a side is
        // 65536, and a device may take 65535) is stepped whole.
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(ctx_.physicalDevice(), &props);
        const uint32_t side = (st->res + 7u) / 8u;
        if (st->appLayers > 0u && uint64_t(side) * side <= props.limits.maxComputeWorkGroupCount[0]) {
            st->tileSide = side;
            st->cellSide = st->rippleRes / 8u;
            st->tiles    = createBuffer(ctx_.allocator(), ctx_.device(), tileCellsOffset(*st, st->appLayers),
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                        VMA_MEMORY_USAGE_AUTO);
            ctx_.setObjectName(st->tiles.handle, "ocean.wake.tiles");
        }
        return st;
    }

    void WakeFieldPipeline::initState(VkCommandBuffer cb, State& st) {
        for (uint32_t i = 0; i < 5; ++i) clearToGeneral(cb, st.image[i]);
        for (const VkImage img : st.shoreImage) {
            if (img) clearToGeneral(cb, img);
        }
        vkCmdFillBuffer(cb, st.table.handle, 0, VK_WHOLE_SIZE, 0u);
        // No tile holds water, and the ripples' cells are flat (their images are zero).
        if (st.tiles.handle) vkCmdFillBuffer(cb, st.tiles.handle, 0, VK_WHOLE_SIZE, 0u);
        // No window's depth laid (live 0, res 0): the gains are 1 until one is.
        if (st.shoreDepth.handle) vkCmdFillBuffer(cb, st.shoreDepth.handle, 0, VK_WHOLE_SIZE, 0u);
        if (st.landMask.handle) vkCmdFillBuffer(cb, st.landMask.handle, 0, VK_WHOLE_SIZE, 0u);
        if (st.rippleRes > 0u) {
            clearToGeneral(cb, st.ampImage);
            clearToGeneral(cb, st.slopeImage);
            // The IFFT tracks its planes' layouts itself; these are in GENERAL
            // from here on, which is what it wants to find.
            if (st.scratch.image) {
                clearToGeneral(cb, st.scratch.image);
                st.scratch.currentLayout = VK_IMAGE_LAYOUT_GENERAL;
            }
            for (uint32_t i = 0; i < st.appLayers; ++i) {
                clearToGeneral(cb, st.work[i].image);
                st.work[i].currentLayout = VK_IMAGE_LAYOUT_GENERAL;
            }
        }
    }

    void WakeFieldPipeline::destroyState(State& st) {
        VkDevice d = ctx_.device();
        for (uint32_t i = 0; i < 5; ++i) {
            if (st.view[i])  vkDestroyImageView(d, st.view[i], nullptr);
            if (st.image[i]) vmaDestroyImage(ctx_.allocator(), st.image[i], st.alloc[i]);
            st.view[i]  = VK_NULL_HANDLE;
            st.image[i] = VK_NULL_HANDLE;
        }
        if (st.ds[0]) vkFreeDescriptorSets(d, descPool_, uint32_t(st.ds.size()), st.ds.data());
        st.ds = {};
        destroyBuffer(ctx_.allocator(), st.table);
        destroyBuffer(ctx_.allocator(), st.tiles);
        st.tileSide = st.cellSide = 0;

        if (st.shoreOn) {
            const VkDescriptorSet sets[5] = {st.captureDs[0], st.captureDs[1], st.jfaDs[0], st.jfaDs[1], st.sourceDs};
            if (sets[0]) vkFreeDescriptorSets(d, shorePool_, 5, sets);
            st.captureDs = {};
            st.jfaDs     = {};
            st.sourceDs  = VK_NULL_HANDLE;
            for (auto& b : st.countBuf) destroyBuffer(ctx_.allocator(), b);
            st.countPtr = {};
            destroyBuffer(ctx_.allocator(), st.shoreDepth);
            destroyBuffer(ctx_.allocator(), st.wash);
            destroyBuffer(ctx_.allocator(), st.bendWork);
            destroyBuffer(ctx_.allocator(), st.bendTemp);
            destroyBuffer(ctx_.allocator(), st.bendFetch);
            destroyBuffer(ctx_.allocator(), st.landMask);
            for (uint32_t i = 0; i < 4; ++i) {
                if (st.shoreView[i])  vkDestroyImageView(d, st.shoreView[i], nullptr);
                if (st.shoreImage[i]) vmaDestroyImage(ctx_.allocator(), st.shoreImage[i], st.shoreAlloc[i]);
                st.shoreView[i]  = VK_NULL_HANDLE;
                st.shoreImage[i] = VK_NULL_HANDLE;
            }
            st.shoreOn = false;
        }

        if (st.rippleRes > 0u) {
            st.ifft.reset();
            if (st.rippleDs[0]) vkFreeDescriptorSets(d, descPool_, st.appLayers, st.rippleDs.data());
            st.rippleDs = {};
            auto plane = [&](water::OceanImage& img) {
                if (img.view)  vkDestroyImageView(d, img.view, nullptr);
                if (img.image) vmaDestroyImage(ctx_.allocator(), img.image, img.alloc);
                img = {};
            };
            plane(st.scratch);
            for (auto& w : st.work) plane(w);
            if (st.slopeTarget) vkDestroyImageView(d, st.slopeTarget, nullptr);
            if (st.slopeView)   vkDestroyImageView(d, st.slopeView, nullptr);
            if (st.slopeImage)  vmaDestroyImage(ctx_.allocator(), st.slopeImage, st.slopeAlloc);
            if (st.ampView)     vkDestroyImageView(d, st.ampView, nullptr);
            if (st.ampImage)    vmaDestroyImage(ctx_.allocator(), st.ampImage, st.ampAlloc);
            st.slopeTarget = st.slopeView = st.ampView = VK_NULL_HANDLE;
            st.slopeImage = st.ampImage = VK_NULL_HANDLE;
            st.rippleRes = 0;
        }
    }

    WakeFieldPipeline::RippleStep WakeFieldPipeline::record(VkCommandBuffer cb, State& st, const DisplacedMesh& dm,
                                                            double nowSec) {
        // The first step, and one after the clock went back (a run started
        // over), take no time: they deposit and decay nothing away. Otherwise
        // dt is clamped so a stall cannot throw the field a quarter of a patch
        // away in one step. A frame at the same instant as the last one
        // changes nothing: the table and the images stay as that step left them.
        const double since = nowSec - st.prevTimeSec;
        const bool restart = st.prevTimeSec < 0.0 || since < 0.0;
        const float dt = restart ? 0.0f : std::min(static_cast<float>(since), 0.25f);
        st.stepped = false;
        if (!restart && dt <= 0.0f) return {};
        st.prevTimeSec = nowSec;
        st.stepped  = true;
        st.stepDt   = dt;
        st.stepTime = nowSec;
        ++st.steps;

        const DisplacedMesh::WakeField& wf = dm.wakeField;
        struct Upload {
            WakeTableGpu              table;
            DisplacedMesh::WakeSource sources[DisplacedMesh::kMaxWakeSources];
        };
        static_assert(sizeof(Upload) == kTableBytes, "the table and its sources go up in one piece");
        Upload up{};
        WakeTableGpu& tb = up.table;
        tb.patchCount      = st.layers;
        tb.res             = st.res;
        tb.timeSec         = static_cast<float>(std::fmod(nowSec, 4096.0));
        tb.dt              = dt;
        tb.foamLife        = std::max(wf.foamLife, 1e-3f);
        tb.foamThinning    = std::max(wf.foamThinning, 1.0f);
        tb.aerationLife    = std::max(wf.aerationLife, 1e-3f);
        tb.turbulenceLife  = std::max(wf.turbulenceLife, 1e-3f);
        tb.laneLife        = std::max(wf.laneLife, 1e-3f);
        tb.velocityLife    = std::max(wf.velocityLife, 1e-3f);
        tb.eddyTexels      = std::max(wf.eddyTexels, 3.0f);// (a patch's own eddy size is in its record)
        tb.spread          = std::max(wf.spread, 0.0f);
        tb.rippleRes       = st.rippleRes;
        tb.rippleViscosity = std::max(wf.rippleViscosity, 0.0f);
        tb.rippleGain      = wf.rippleGain;
        tb.albedo          = std::max(wf.albedo, 0.0f);
        tb.lace            = std::clamp(wf.lace, 0.0f, 0.9f);
        {
            const VkDeviceAddress a = st.shoreDepthAddress();
            tb.shoreDepth[0] = static_cast<uint32_t>(a & 0xffffffffu);
            tb.shoreDepth[1] = static_cast<uint32_t>(a >> 32u);
            tb.shoreEyeX     = st.eyeX;
            tb.shoreEyeZ     = st.eyeZ;
        }
        // The lane holds the time it has left (wake_field.comp). It is where the turbulence has taken the short waves away, and
        // the wind grows them back at a rate that rises steeply with its
        // speed; in a rough sea the metre waves also run in from the sides
        // within seconds. So a turbulent wake is a long smooth strip in a
        // light air and is gone in seconds in a blow (a ship's wake is a long
        // dark lane in a radar image at low winds and hardly shows above
        // about 10 m/s). The wind U shortens the lane, laneLife / (1 + (U/5)^2)
        // (behind a 10 m hull: 40 s in a calm, 16 s at 6 m/s, 8 s at 10), and
        // makes it shallower: the reader divides its strength by laneFade =
        // 1 + (U/8)^2, so the most it takes away is 1 / laneFade of the short
        // waves (0.64 at 6 m/s, 0.39 at 10): no mirror on a rough sea. In a
        // calm the strength is the share of life left.
        {
            const float U = std::max(dm.params.windSpeed, 0.0f);
            tb.laneLife   = std::max(wf.laneLife / (1.0f + (U / 5.0f) * (U / 5.0f)), 1e-3f);
            tb.laneFade   = 1.0f + (U / 8.0f) * (U / 8.0f);
        }

        uint32_t liveMask = 0;
        for (uint32_t i = 0; i < st.appLayers; ++i) {
            const DisplacedMesh::WakePatch& p = dm.wakePatches[i];
            WakePatchGpu& g = tb.patches[i];
            if (!(p.size > 0.0f)) {
                st.prevSize[i] = 0.0f;// off: whatever the layer held is forgotten
                continue;
            }
            const float texel = p.size / static_cast<float>(st.res);
            g.originX = std::floor((p.centerX - 0.5f * p.size) / texel) * texel;
            g.originZ = std::floor((p.centerZ - 0.5f * p.size) / texel) * texel;
            g.size    = p.size;
            g.texel   = texel;
            // A patch that was off, or has another size, starts from still water.
            const bool history = st.prevSize[i] == p.size;
            g.prevOriginX = history ? st.prevOriginX[i] : g.originX;
            g.prevOriginZ = history ? st.prevOriginZ[i] : g.originZ;
            g.live        = history ? 2.0f : 1.0f;
            g.eddy        = std::max(p.eddy > 0.0f ? p.eddy : wf.eddyTexels * texel, 3.0f * texel);
            st.prevOriginX[i] = g.originX;
            st.prevOriginZ[i] = g.originZ;
            st.prevSize[i]    = p.size;
            // Its ripples' window: its own, or the one it names.
            const bool own = p.rippleSize > 0.0f;
            g.rippleSize    = own ? p.rippleSize : p.size;
            g.rippleOriginX = own ? p.rippleCenterX - 0.5f * p.rippleSize : g.originX;
            g.rippleOriginZ = own ? p.rippleCenterZ - 0.5f * p.rippleSize : g.originZ;
            liveMask |= 1u << i;
        }
        // The shore's windows (setShoreWindows placed them): patches like the
        // producers', world-anchored and moved by whole texels (here by whole
        // eighths of a side), with eddies about a lace's size (a metre near,
        // three texels far) and no ripples. The two are one field at two
        // resolutions (shore = 1 the near one, 2 the far one): the near one
        // takes what comes in over its edge from the far one (wake_field.comp)
        // and the far one is the near one's mean inside it (shore_source.comp,
        // mode 2).
        for (uint32_t k = 0; st.shoreOn && k < kShoreLayers; ++k) {
            const uint32_t i = st.appLayers + k;
            st.shoreStepped[k] = !st.shoreEmpty[k];
            if (st.shoreEmpty[k]) {// no shore in it: off (and started afresh when one comes into it)
                st.prevSize[i] = 0.0f;
                continue;
            }
            WakePatchGpu& g = tb.patches[i];
            const float size  = st.shoreSize[k];
            const float texel = size / static_cast<float>(st.res);
            g.originX = std::floor((st.shoreX[k] - 0.5f * size) / texel + 0.5f) * texel;
            g.originZ = std::floor((st.shoreZ[k] - 0.5f * size) / texel + 0.5f) * texel;
            g.size    = size;
            g.texel   = texel;
            const bool history = st.prevSize[i] == size;
            g.prevOriginX = history ? st.prevOriginX[i] : g.originX;
            g.prevOriginZ = history ? st.prevOriginZ[i] : g.originZ;
            g.live        = history ? 2.0f : 1.0f;
            g.eddy        = std::max(1.0f, 3.0f * texel);
            g.shore       = static_cast<float>(k + 1u);
            st.prevOriginX[i] = g.originX;
            st.prevOriginZ[i] = g.originZ;
            st.prevSize[i]    = size;
            liveMask |= 1u << i;
        }
        const uint32_t sourceCount = static_cast<uint32_t>(
                std::min<size_t>(dm.wakeSources.size(), DisplacedMesh::kMaxWakeSources));
        if (sourceCount > 0u) {
            std::memcpy(up.sources, dm.wakeSources.data(), sourceCount * sizeof(DisplacedMesh::WakeSource));
        }

        // The ripples: whose patch each source that forces them forces, with a
        // push or a flux (one patch each, because the shade adds the patches'
        // waves), how fast every patch's waves have to die, and which patches
        // hold any waves at all.
        uint32_t rippleMask = 0;
        uint32_t heightMask = 0;// of those, the patches whose waves are taken to real space and back
        if (st.rippleRes > 0u) {
            std::array<float, DisplacedMesh::kMaxWakePatches> fastest{};
            std::array<bool, DisplacedMesh::kMaxWakePatches>  pushed{};
            std::array<bool, DisplacedMesh::kMaxWakePatches>  fluxed{};
            for (uint32_t s = 0; s < sourceCount; ++s) {
                DisplacedMesh::WakeSource& sc = up.sources[s];
                if (sc.push == 0.0f && sc.flux == 0.0f) continue;
                auto holds = [&](uint32_t i) {
                    if (i >= st.appLayers || !(liveMask & (1u << i))) return false;
                    const WakePatchGpu& g = tb.patches[i];
                    const float u = (sc.x1 - g.rippleOriginX) / g.rippleSize;
                    const float v = (sc.z1 - g.rippleOriginZ) / g.rippleSize;
                    return u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f;
                };
                int32_t owner = -1;
                if (sc.patch >= 0) {
                    if (holds(static_cast<uint32_t>(sc.patch))) owner = sc.patch;
                } else {
                    for (uint32_t i = 0; i < st.appLayers && owner < 0; ++i) {
                        if (holds(i)) owner = static_cast<int32_t>(i);
                    }
                }
                if (owner < 0) {// in no patch: its waves would come up a period away
                    sc.push = 0.0f;
                    sc.flux = 0.0f;
                    continue;
                }
                sc.patch      = owner;
                pushed[owner] = true;
                if (sc.flux != 0.0f) fluxed[owner] = true;
                if (dt > 0.0f) {
                    fastest[owner] = std::max(fastest[owner], std::hypot(sc.x1 - sc.x0, sc.z1 - sc.z0) / dt);
                }
            }
            const float slowest = 1.0f / std::max(wf.rippleLife, 0.1f);
            for (uint32_t i = 0; i < st.appLayers; ++i) {
                if (!(liveMask & (1u << i))) {
                    st.rippleHeld[i]  = false;
                    st.rippleQuiet[i] = 0.0f;
                    st.rippleSpeed[i] = 0.0f;
                    st.rippleTouch[i] = false;
                    continue;
                }
                if (fluxed[i]) st.rippleTouch[i] = true;
                WakePatchGpu& g = tb.patches[i];
                // another period is another sea: the spectrum it holds means nothing in it
                if (st.rippleSize[i] != g.rippleSize) st.rippleHeld[i] = false;
                st.rippleSize[i] = g.rippleSize;
                // A wake's oldest waves are the transverse ones, which follow at
                // half the boat's speed: a side astern of her they are
                // 2 side / speed old, and 1.5 speed / side leaves e^-3 of them
                // by then. The periodic sea brings back nothing that shows.
                st.rippleSpeed[i] = std::max(fastest[i], st.rippleSpeed[i] * std::exp(-dt / 10.0f));
                g.rippleDecay     = std::max(slowest, 1.5f * st.rippleSpeed[i] / g.rippleSize);
                if (wf.rippleBreaking) {
                    // Where its waves break (wake_field.comp, SETTLE). The
                    // environment overrides are for judging the look without
                    // a rebuild.
                    static const auto e0 = env::number("THREEPP_WAKE_BREAK_SLOPE0");
                    static const auto e1 = env::number("THREEPP_WAKE_BREAK_SLOPE1");
                    static const auto ef = env::number("THREEPP_WAKE_BREAK_FOAM");
                    static const auto ea = env::number("THREEPP_WAKE_BREAK_AIR");
                    g.breakSlope0 = static_cast<float>(e0.value_or(wf.rippleBreakSlope[0]));
                    g.breakSlope1 = std::max(static_cast<float>(e1.value_or(wf.rippleBreakSlope[1])), g.breakSlope0 + 1e-3f);
                    g.breakFoam   = static_cast<float>(ef.value_or(wf.rippleBreakFoam));
                    g.breakAir    = static_cast<float>(ea.value_or(wf.rippleBreakAir));
                }
                if (wf.rippleHeights) {
                    // The absorbing layer at the window's edge takes up what
                    // would come round (wake_ripple.comp, SPONGE): the waves
                    // keep their own life, and the transverse ones survive.
                    g.rippleDecay  = slowest;
                    // A flux's waves hold the water a ship's thickness raises
                    // round her: it meets her hull (water_displace).
                    g.rippleHeight = st.rippleTouch[i] ? 2.0f : 1.0f;
                }
                st.rippleQuiet[i] = pushed[i] ? 0.0f : st.rippleQuiet[i] + dt;
                const bool on = pushed[i] || (st.rippleHeld[i] && st.rippleQuiet[i] * g.rippleDecay < 7.0f);
                if (!on) {
                    st.rippleHeld[i]  = false;
                    st.rippleTouch[i] = false;
                    continue;
                }
                g.ripple         = st.rippleHeld[i] && g.live > 1.5f ? 2.0f : 1.0f;
                st.rippleHeld[i] = true;
                rippleMask |= 1u << i;
                if (g.rippleHeight > 0.5f) heightMask |= 1u << i;
            }
        }

        // Each patch's sources, by their index in the table and in its order
        // (ocean_wake_lists.glsl): for the field's step the ones that can lay
        // something in the patch or move its water (fieldSourceReaches), for
        // its ripples the ones whose push or flux forces them, owners as
        // resolved above. A step's sources lie round a few vessels, so a patch's lists
        // hold a few of them or none.
        struct ListUpload {
            WakeSourceListsGpu head;
            uint32_t           index[kWakeListIndices];
        };
        static_assert(sizeof(ListUpload) == kListBytes, "the lists go up in one piece");
        ListUpload lists;
        lists.head      = {};
        uint32_t listed = 0;
        for (uint32_t i = 0; i < st.appLayers; ++i) {
            lists.head.first[i] = listed;
            for (uint32_t k = 0; (liveMask & (1u << i)) && k < sourceCount; ++k) {
                if (fieldSourceReaches(up.sources[k], tb.patches[i])) lists.index[listed++] = k;
            }
            lists.head.count[i] = listed - lists.head.first[i];
        }
        for (uint32_t i = 0; i < st.appLayers; ++i) {
            const uint32_t r   = kWakeTablePatches + i;
            lists.head.first[r] = listed;
            for (uint32_t k = 0; (rippleMask & (1u << i)) && k < sourceCount; ++k) {
                const DisplacedMesh::WakeSource& s = up.sources[k];
                if ((s.push != 0.0f || s.flux != 0.0f) && s.patch == static_cast<int32_t>(i)) lists.index[listed++] = k;
            }
            lists.head.count[r] = listed - lists.head.first[r];
        }

        // The producers' tiles (wake_tiles.comp). A patch's `reach` is how far
        // round a texel whose water is still its step reads, in texels:
        // ADVECT's bilinear tap and a texel more for the rounding, then the
        // flow its hull makes (wakeHullFlow) carried over dt. A source panel
        // of strength s = Q / (2 a T), rounded by r, moves the water at most
        // |s| (asinh(a / r) / (2 pi) + atan(a / r) / pi) anywhere (u_t and u_n
        // at their largest, h >= r; their weakening with depth is at most 1),
        // and the flow is the panels' sum. A carry past kTileReachMax texels,
        // or THREEPP_WAKE_DENSE, lists every tile.
        const bool dense = env::flag("THREEPP_WAKE_DENSE");
        std::array<uint32_t, DisplacedMesh::kMaxWakePatches> reach{};
        std::array<uint32_t, DisplacedMesh::kMaxWakePatches> every{};
        for (uint32_t i = 0; i < st.appLayers; ++i) {
            if (!(liveMask & (1u << i))) continue;
            double flow = 0.0;
            for (uint32_t k = 0; k < sourceCount; ++k) {
                const DisplacedMesh::WakeSource& s = up.sources[k];
                if (s.flux == 0.0f || s.patch != static_cast<int32_t>(i)) continue;
                const double a = std::max(std::hypot(double(s.ax), double(s.az)), 0.05);
                const double T = std::max(double(s.draft), 0.1);
                const double r = std::max(double(s.radius), 0.1);
                flow += std::abs(double(s.flux)) / (2.0 * a * T) *
                        (std::asinh(a / r) / (2.0 * kPi) + std::atan(a / r) / kPi);
            }
            const double carry = flow * dt / tb.patches[i].texel;
            const bool   all   = dense || !(carry <= kTileReachMax);
            every[i] = all ? 1u : 0u;
            reach[i] = all ? 0u : 2u + static_cast<uint32_t>(std::ceil(1.01 * carry));
        }

        // The table, in the command stream: last frame's water shade may still
        // be reading the old one, and this frame's must read the new. The
        // tiles' dispatches start empty (wake_tiles.comp counts x), once the
        // last step's indirect reads of them are done.
        std::array<VkBufferMemoryBarrier, 2> bmb{};
        for (VkBufferMemoryBarrier& b : bmb) {
            b.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            b.size                = VK_WHOLE_SIZE;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        }
        bmb[0].buffer        = st.table.handle;
        bmb[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        bmb[0].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bmb[1].buffer        = st.tiles.handle;
        bmb[1].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
        bmb[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        const uint32_t barriers = st.tiles.handle ? 2u : 1u;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, barriers, bmb.data(), 0, nullptr);
        vkCmdUpdateBuffer(cb, st.table.handle, 0,
                          sizeof(WakeTableGpu) + sourceCount * sizeof(DisplacedMesh::WakeSource), &up);
        vkCmdUpdateBuffer(cb, st.table.handle, kTableBytes, sizeof(WakeSourceListsGpu) + listed * sizeof(uint32_t),
                          &lists);
        if (st.tiles.handle) {
            std::array<uint32_t, 4 * DisplacedMesh::kMaxWakePatches> args{};// x, y, z and a word
            for (uint32_t i = 0; i < st.appLayers; ++i) args[4 * i + 1] = args[4 * i + 2] = 1u;
            vkCmdUpdateBuffer(cb, st.tiles.handle, 0, st.appLayers * kTileArgsBytes, args.data());
        }
        // (and to wake_tiles.comp the last step's flags, SETTLE's, and the
        // ripples' cells, SLOPES')
        bmb[0].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bmb[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        bmb[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        bmb[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, barriers, bmb.data(), 0, nullptr);
        if (liveMask == 0u) return {};

        // Each producer's tiles this step, from the last step's flags into
        // this step's (State::tileParity).
        const uint32_t producers = st.tiles.handle ? liveMask & ((1u << st.appLayers) - 1u) : 0u;
        if (producers != 0u) {
            const uint32_t last = st.tileParity, next = st.tileParity ^ 1u;
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, tilesPipeline_);
            for (uint32_t i = 0; i < st.appLayers; ++i) {
                if (!(producers & (1u << i))) continue;
                TilesPush tp{};
                tp.tableAddr = st.table.address;
                tp.argsAddr  = st.tiles.address + tileArgsOffset(i);
                tp.lastAddr  = st.tiles.address + tileFlagsOffset(st, last, i);
                tp.nextAddr  = st.tiles.address + tileFlagsOffset(st, next, i);
                tp.listAddr  = st.tiles.address + tileListOffset(st, i);
                tp.gridAddr  = st.cellSide > 0u ? st.tiles.address + tileCellsOffset(st, i) : 0u;
                tp.layer     = i;
                tp.reach     = reach[i];
                tp.every     = every[i];
                vkCmdPushConstants(cb, tilesPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tp), &tp);
                vkCmdDispatch(cb, static_cast<uint32_t>((tileCount(st) + 63u) / 64u), 1, 1);
            }
            memoryBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            st.tileParity = next;
        }

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        const uint32_t groups = (st.res + 7u) / 8u;
        PushConstants pc{};
        pc.tableAddr = st.table.address;
        for (uint32_t mode = 0; mode < 3; ++mode) {
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout_, 0, 1, &st.ds[mode], 0, nullptr);
            pc.mode = mode;
            for (uint32_t i = 0; i < st.layers; ++i) {
                if (!(liveMask & (1u << i))) continue;
                pc.layer = i;
                // A producer's listed tiles (tileParity names this step's
                // flags now), a shore window whole.
                const bool listed = i < st.appLayers && st.tiles.handle != VK_NULL_HANDLE;
                pc.tiles = listed ? st.tiles.address + tileListOffset(st, i) : 0u;
                pc.flags = listed ? st.tiles.address + tileFlagsOffset(st, st.tileParity, i) : 0u;
                vkCmdPushConstants(cb, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                if (listed) {
                    vkCmdDispatchIndirect(cb, st.tiles.handle, tileArgsOffset(i));
                } else {
                    vkCmdDispatch(cb, groups, groups, 1);
                }
            }
            computeBarrier(cb);
        }
        pc.tiles = pc.flags = 0u;// (recordRipples sets its own)

        return {rippleMask, heightMask, pc};
    }

    void WakeFieldPipeline::recordRipples(VkCommandBuffer cb, State& st, const RippleStep& step) {
        const uint32_t rippleMask = step.rippleMask;
        if (rippleMask == 0u) return;
        uint32_t      heightMask = step.heightMask;
        PushConstants pc         = step.pc;
        const uint32_t groups = (st.rippleRes + 7u) / 8u;
        auto dispatch = [&](uint32_t layer, uint32_t mode) {
            // (bound anew each time: the IFFT in between binds its own)
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ripplePipeline_);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ripplePipelineLayout_, 0, 1,
                                    &st.rippleDs[layer], 0, nullptr);
            pc.layer = layer;
            pc.mode  = mode;
            // SLOPES leaves each cell's steepest slope for the next step's tiles
            pc.tiles = (mode == 2u && st.cellSide > 0u) ? st.tiles.address + tileCellsOffset(st, layer) : 0u;
            pc.flags = 0u;
            vkCmdPushConstants(cb, ripplePipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, groups, groups, 1);
        };
        if (st.ifft->path() == water::IFFT::Path::Shared) {
            // The shared-memory IFFT takes every live patch in one rows and
            // one columns dispatch, so each step runs for all patches before
            // the next. A patch's dispatches touch only its own layer and its
            // own work image, so the order between patches is free.
            for (uint32_t i = 0; i < st.appLayers; ++i) {
                if (rippleMask & (1u << i)) dispatch(i, 0u);
            }
            computeBarrier(cb);
            for (uint32_t i = 0; i < st.appLayers; ++i) {
                if (rippleMask & (1u << i)) dispatch(i, 1u);
            }
            computeBarrier(cb);
            static_assert(DisplacedMesh::kMaxWakePatches <= water::IFFT::kMaxBatch);
            std::array<water::OceanImage*, DisplacedMesh::kMaxWakePatches> work{};
            for (uint32_t i = 0; i < st.appLayers; ++i) work[i] = &st.work[i];
            st.ifft->recordApplyBatch(cb, work.data(), st.appLayers, st.scratch, rippleMask);
            for (uint32_t i = 0; i < st.appLayers; ++i) {
                if (rippleMask & (1u << i)) dispatch(i, 2u);
            }
            heightMask &= rippleMask;
            if (heightMask != 0u) {
                // To real space and back: the height, and the absorbing
                // layer, each transform again one batch for every patch.
                computeBarrier(cb);
                for (uint32_t i = 0; i < st.appLayers; ++i) {
                    if (heightMask & (1u << i)) dispatch(i, 3u);// the free waves' spectrum
                }
                computeBarrier(cb);
                st.ifft->recordApplyBatch(cb, work.data(), st.appLayers, st.scratch, heightMask);
                for (uint32_t i = 0; i < st.appLayers; ++i) {
                    // their height into the layer's alpha; the sponge; set up the forward transform
                    if (heightMask & (1u << i)) dispatch(i, 4u);
                }
                computeBarrier(cb);
                st.ifft->recordApplyBatch(cb, work.data(), st.appLayers, st.scratch, heightMask);
                for (uint32_t i = 0; i < st.appLayers; ++i) {
                    if (heightMask & (1u << i)) dispatch(i, 5u);// back to the spectrum
                }
            }
        } else {
            for (uint32_t i = 0; i < st.appLayers; ++i) {
                if (!(rippleMask & (1u << i))) continue;
                dispatch(i, 0u);// turn the spectrum, and force it
                computeBarrier(cb);
                dispatch(i, 1u);// the slopes' spectrum
                computeBarrier(cb);
                st.ifft->recordApply(cb, st.work[i], st.scratch);
                dispatch(i, 2u);// the slopes, into the patch's layer
                if (!(heightMask & (1u << i))) continue;
                // To real space and back: the height, and the absorbing layer.
                computeBarrier(cb);
                dispatch(i, 3u);// the free waves' spectrum
                computeBarrier(cb);
                st.ifft->recordApply(cb, st.work[i], st.scratch);
                dispatch(i, 4u);// their height into the layer's alpha; the sponge; set up the forward transform
                computeBarrier(cb);
                st.ifft->recordApply(cb, st.work[i], st.scratch);
                dispatch(i, 5u);// back to the spectrum
            }
        }

        // The mips, every layer at once: each a box of the one above, so the
        // third channel stays the mean of the slopes' squares.
        memoryBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        for (uint32_t m = 1; m < st.rippleMips; ++m) {
            VkImageBlit blit{};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 0, st.appLayers};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, st.appLayers};
            const int32_t s = static_cast<int32_t>(std::max(st.rippleRes >> (m - 1u), 1u));
            const int32_t t = static_cast<int32_t>(std::max(st.rippleRes >> m, 1u));
            blit.srcOffsets[1] = {s, s, 1};
            blit.dstOffsets[1] = {t, t, 1};
            vkCmdBlitImage(cb, st.slopeImage, VK_IMAGE_LAYOUT_GENERAL, st.slopeImage, VK_IMAGE_LAYOUT_GENERAL,
                           1, &blit, VK_FILTER_LINEAR);
            memoryBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
        }
        if (st.rippleMips <= 1u) {
            memoryBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_SHADER_READ_BIT);
        }
    }

    void WakeFieldPipeline::setShoreWindows(State& st, float eyeX, float eyeZ) {
        // Each window's centre is the multiple of an eighth of its side
        // nearest the camera: the camera always has three eighths of a side
        // of window round it, and the window (and with it the shore map) moves
        // only when the camera has crossed an eighth.
        for (uint32_t k = 0; k < kShoreLayers; ++k) {
            const float step = 0.125f * st.shoreSize[k];
            st.shoreX[k] = std::round(eyeX / step) * step;
            st.shoreZ[k] = std::round(eyeZ / step) * step;
        }
        st.eyeX = eyeX;
        st.eyeZ = eyeZ;
    }

    void WakeFieldPipeline::createSourcePipelines(VkDescriptorSetLayout displaceLayout) {
        if (sourcePipeline_ != VK_NULL_HANDLE && sourceDisplaceLayout_ == displaceLayout) return;
        if (sourcePipeline_)   vkDestroyPipeline(ctx_.device(), sourcePipeline_, nullptr);
        if (washPipeline_)     vkDestroyPipeline(ctx_.device(), washPipeline_, nullptr);
        if (sourcePipeLayout_) vkDestroyPipelineLayout(ctx_.device(), sourcePipeLayout_, nullptr);
        const VkDescriptorSetLayout sets[2] = {displaceLayout, sourceDsLayout_};
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.size       = sizeof(ShoreSourcePush);
        static_assert(sizeof(ShoreWashPush) <= sizeof(ShoreSourcePush), "the wash shares the source's layout");
        VkPipelineLayoutCreateInfo plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 2;
        plci.pSetLayouts            = sets;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges    = &pcr;
        check(vkCreatePipelineLayout(ctx_.device(), &plci, nullptr, &sourcePipeLayout_),
              "vkCreatePipelineLayout(shoreSource)");
        queueFieldPipeline(ctx_, sourcePipeline_, sourcePipeLayout_, kShoreSourceCompSpv, "shoreSource");
        queueFieldPipeline(ctx_, washPipeline_, sourcePipeLayout_, kShoreWashCompSpv, "shoreWash");
        sourceDisplaceLayout_ = displaceLayout;
    }

    void WakeFieldPipeline::recordWash(VkCommandBuffer cb, State& st, const ShoreInputs& in, double nowSec) {
        // Over the near window's map as it was last taken (recordShore takes the next one after this frame's mesh).
        if (!st.shoreOn || !st.mapValid[0] || in.displaceSet == VK_NULL_HANDLE || st.res % 8u != 0u) return;
        // How far the nearest waterline was when this frame's slot last came round (its fence has been waited).
        const uint32_t f = in.frame % 2u;
        if (st.countPtr[f]) {
            invalidateHostReads(ctx_.allocator(), st.countBuf[f].alloc, 0, (kShoreLayers + 1u) * sizeof(uint32_t));
            const uint32_t mm = st.countPtr[f][kShoreLayers];
            st.washNear = mm == 0xffffffffu ? std::numeric_limits<float>::infinity() : 1e-3f * static_cast<float>(mm);
        }
        if (st.shoreEmpty[0]) {// nothing to run up: what it held is gone by the time there is
            st.washTime = -1.0;
            st.washX = st.washZ = std::numeric_limits<float>::quiet_NaN();
            return;
        }
        const double passed = st.washTime < 0.0 ? 0.0 : nowSec - st.washTime;
        const bool   laid   = st.washLaid == st.depthLaid && st.washTime >= 0.0;
        if (laid && passed <= 0.0) return;// the same instant again
        createSourcePipelines(in.displaceLayout);
        if (st.wash.handle == VK_NULL_HANDLE) {
            st.wash = createBuffer(ctx_.allocator(), ctx_.device(), shoreWashBytes(st.res),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                           VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VMA_MEMORY_USAGE_AUTO);
            ctx_.setObjectName(st.wash.handle, "ocean.shore.wash");
        }

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, washPipeline_);
        const VkDescriptorSet sets[2] = {in.displaceSet, st.sourceDs};
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sourcePipeLayout_, 0, 2, sets, 0, nullptr);
        ShoreWashPush pc{};
        pc.tileSize0   = in.tileSize[0];
        pc.tileSize1   = in.tileSize[1];
        pc.tileSize2   = in.tileSize[2];
        pc.waveScale   = in.waveScale;
        pc.choppiness  = in.choppiness;
        pc.cascadeMask = in.cascadeMask;
        pc.originX     = st.mapX[0];
        pc.originZ     = st.mapZ[0];
        pc.texel       = st.shoreSize[0] / static_cast<float>(st.res);
        pc.res         = st.res;
        pc.timeSec     = static_cast<float>(std::fmod(nowSec, 4096.0));
        pc.now         = st.washNow;
        pc.lastX       = st.washX;
        pc.lastZ       = st.washZ;
        pc.depthAddr   = st.shoreDepth.address;
        pc.washAddr    = st.wash.address;
        pc.nearAddr    = st.countBuf[f].address;
        const auto push = [&](uint32_t mode, float dt) {
            pc.mode = mode;
            pc.dt   = dt;
            vkCmdPushConstants(cb, sourcePipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        };

        // This step's list of tiles starts from none.
        const uint32_t none[4] = {0u, 1u, 1u, 0u};
        vkCmdUpdateBuffer(cb, st.wash.handle, 0, sizeof(none), none);
        vkCmdFillBuffer(cb, st.countBuf[f].handle, kShoreLayers * sizeof(uint32_t), sizeof(uint32_t), 0xffffffffu);
        memoryBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        if (!laid) {// the ground under a window just taken
            push(0u, 0.f);
            vkCmdDispatch(cb, st.res / 8u, st.res / 8u, 1);
            computeBarrier(cb);
            st.washLaid = st.depthLaid;
            st.washX    = pc.originX;
            st.washZ    = pc.originZ;
        }
        push(1u, 0.f);
        vkCmdDispatch(cb, ((st.res / 8u) * (st.res / 8u) + 63u) / 64u, 1, 1);
        memoryBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
        const auto run = [&](uint32_t mode, float dt) {
            push(mode, dt);
            vkCmdDispatchIndirect(cb, st.wash.handle, 0);
            computeBarrier(cb);
        };
        run(2u, 0.f);
        // (a frame longer than the steps there are: the water goes slow rather than wrong)
        const uint32_t steps = passed > 0.0 ? std::clamp(static_cast<uint32_t>(std::ceil(passed / kShoreWashStep - 0.05)), 1u, kShoreWashSteps) : 0u;
        const float    dt    = steps > 0u ? static_cast<float>(std::min(passed / steps, 1.2 * kShoreWashStep)) : 0.f;
        for (uint32_t s = 0; s < steps; ++s) {
            run(3u, dt);
            run(4u, dt);
            pc.now ^= 1u;
        }
        run(5u, std::max(dt * static_cast<float>(steps), 1e-4f));
        pc.now ^= 2u;
        st.washNow  = pc.now;
        st.washTime = nowSec;
    }

    void WakeFieldPipeline::recordShore(VkCommandBuffer cb, State& st, const ShoreInputs& in, double nowSec) {
        if (!st.shoreOn || !st.stepped || st.stepTime != nowSec) return;// the field did not step this frame
        // Nothing until the field has stepped a few frames: a thing that moves
        // carries kGeomFlagMoved from its second frame, and a map taken on the
        // first would hold every buoy and boat as it stood then.
        if (st.steps < kShoreFirstStep) return;
        if (in.tlas == VK_NULL_HANDLE || in.geomAddr == 0u || in.displaceSet == VK_NULL_HANDLE) return;

        createSourcePipelines(in.displaceLayout);

        // The counts of maps taken when this frame's slot last came round:
        // that frame's fence has been waited.
        const uint32_t f = in.frame % 2u;
        ++st.shoreCalls;
        for (uint32_t k = 0; k < kShoreLayers; ++k) {
            if (st.countSlot[k] != static_cast<int32_t>(f) || st.countCall[k] >= st.shoreCalls || !st.countPtr[f]) continue;
            invalidateHostReads(ctx_.allocator(), st.countBuf[f].alloc, 0, (kShoreLayers + 1u) * sizeof(uint32_t));
            st.shoreEmpty[k] = st.countPtr[f][k] == 0u;
            st.countSlot[k]  = -1;
        }

        const uint32_t groups = (st.res + 7u) / 8u;
        std::array<float, kShoreLayers> ox{}, oz{}, texel{};
        for (uint32_t k = 0; k < kShoreLayers; ++k) {// as record() placed them
            texel[k] = st.shoreSize[k] / static_cast<float>(st.res);
            ox[k]    = std::floor((st.shoreX[k] - 0.5f * st.shoreSize[k]) / texel[k] + 0.5f) * texel[k];
            oz[k]    = std::floor((st.shoreZ[k] - 0.5f * st.shoreSize[k]) / texel[k] + 0.5f) * texel[k];
        }

        // â”€â”€ The maps: taken again where a window moved, or of a new scene â”€â”€
        const bool newScene = in.tlas != st.mapTlas || in.tlasInstances != st.mapInstances;
        uint32_t captureMask = 0;
        for (uint32_t k = 0; k < kShoreLayers; ++k) {
            if (newScene || !st.mapValid[k] || st.mapX[k] != ox[k] || st.mapZ[k] != oz[k]) captureMask |= 1u << k;
        }
        if (captureMask != 0u) {
            // The TLAS into this frame's capture set (that set's last frame is
            // done with it: its fence was waited before this one was recorded).
            if (st.captureTlas[f] != in.tlas) {
                VkWriteDescriptorSetAccelerationStructureKHR asInfo{};
                asInfo.sType                      = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
                asInfo.accelerationStructureCount = 1;
                asInfo.pAccelerationStructures    = &in.tlas;
                VkWriteDescriptorSet w{};
                w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.pNext           = &asInfo;
                w.dstSet          = st.captureDs[f];
                w.dstBinding      = 0;
                w.descriptorCount = 1;
                w.descriptorType  = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                updateDescriptorSets(ctx_.device(), 1, &w, 0, nullptr);
                st.captureTlas[f] = in.tlas;
            }
            // (the source's last reads of the map, last frame, are behind the frame's entry barrier)
            // The counts start from nothing.
            for (uint32_t k = 0; k < kShoreLayers; ++k) {
                if (captureMask & (1u << k)) vkCmdFillBuffer(cb, st.countBuf[f].handle, k * sizeof(uint32_t), sizeof(uint32_t), 0u);
            }
            memoryBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, capturePipeline_);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, capturePipeLayout_, 0, 1, &st.captureDs[f], 0,
                                    nullptr);
            for (uint32_t k = 0; k < kShoreLayers; ++k) {
                if (!(captureMask & (1u << k))) continue;
                ShoreCapturePush cp{};
                cp.geomAddr  = in.geomAddr;
                cp.hullAddr  = in.hullCount > 0u ? in.hullAddr : 0u;
                cp.countAddr = st.countBuf[f].address;
                cp.originX   = ox[k];
                cp.originZ   = oz[k];
                cp.texel     = texel[k];
                cp.restY     = in.restY;
                cp.res       = st.res;
                cp.layer     = k;
                cp.hullCount = in.hullCount;
                vkCmdPushConstants(cb, capturePipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cp), &cp);
                vkCmdDispatch(cb, groups, groups, 1);
            }
            computeBarrier(cb);
            // The flood: rounds ping-pong A -> B -> A ..., an odd count, so the
            // last round's seeds are in B and the map is made from there.
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, jfaPipeline_);
            constexpr uint32_t kRounds = sizeof(kShoreJfaSteps) / sizeof(kShoreJfaSteps[0]);
            static_assert(kRounds % 2u == 1u, "the map is made from seeds B");
            for (uint32_t r = 0; r <= kRounds; ++r) {
                const bool map = r == kRounds;
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, jfaPipeLayout_, 0, 1,
                                        &st.jfaDs[map ? 1u : (r % 2u)], 0, nullptr);
                for (uint32_t k = 0; k < kShoreLayers; ++k) {
                    if (!(captureMask & (1u << k))) continue;
                    ShoreJfaPush jp{};
                    jp.res   = st.res;
                    jp.layer = k;
                    jp.mode  = map ? 1u : 0u;
                    jp.step  = map ? 0 : kShoreJfaSteps[r];
                    jp.texel = texel[k];
                    vkCmdPushConstants(cb, jfaPipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(jp), &jp);
                    vkCmdDispatch(cb, groups, groups, 1);
                }
                computeBarrier(cb);
            }
            // The depth over each window taken (mode 2, from the bed the
            // capture left), with its placement: the frame's displace has
            // already read the last depth with its own placement, and the
            // shade and the source read this one. The window's land bits are
            // cleared first (mode 2 sets them; last frame's solve read them).
            const VkDeviceSize landBytes = (VkDeviceSize(st.res) * st.res / 32u) * sizeof(uint32_t);
            memoryBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            for (uint32_t k = 0; k < kShoreLayers; ++k) {
                if (captureMask & (1u << k)) vkCmdFillBuffer(cb, st.landMask.handle, k * landBytes, landBytes, 0u);
            }
            memoryBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            for (uint32_t k = 0; k < kShoreLayers; ++k) {
                if (!(captureMask & (1u << k))) continue;
                ShoreJfaPush jp{};
                jp.res       = st.res;
                jp.layer     = k;
                jp.mode      = 2u;
                jp.texel     = texel[k];
                jp.originX   = ox[k];
                jp.originZ   = oz[k];
                jp.depthAddr = st.shoreDepth.address;
                jp.landAddr  = st.landMask.address;
                // (into seeds A, the map having been made from B; the rounds go A -> B -> A ...)
                vkCmdPushConstants(cb, jfaPipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(jp), &jp);
                vkCmdDispatch(cb, groups, groups, 1);
            }
            computeBarrier(cb);
            for (uint32_t r = 0; r < std::size(kShoreSurgeSteps); ++r) {
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, jfaPipeLayout_, 0, 1, &st.jfaDs[r % 2u], 0, nullptr);
                for (uint32_t k = 0; k < kShoreLayers; ++k) {
                    if (!(captureMask & (1u << k))) continue;
                    ShoreJfaPush jp{};
                    jp.res       = st.res;
                    jp.layer     = k;
                    jp.mode      = r + 1u == std::size(kShoreSurgeSteps) ? 4u : 3u;
                    jp.step      = kShoreSurgeSteps[r];
                    jp.texel     = texel[k];
                    jp.originX   = ox[k];
                    jp.originZ   = oz[k];
                    jp.depthAddr = st.shoreDepth.address;
                    jp.landAddr  = st.landMask.address;
                    vkCmdPushConstants(cb, jfaPipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(jp), &jp);
                    vkCmdDispatch(cb, groups, groups, 1);
                }
                computeBarrier(cb);
            }
            ++st.depthLaid;
            for (uint32_t k = 0; k < kShoreLayers; ++k) {
                if (!(captureMask & (1u << k))) continue;
                st.mapValid[k]  = true;
                st.mapX[k]      = ox[k];
                st.mapZ[k]      = oz[k];
                st.countSlot[k] = static_cast<int32_t>(f);
                st.countCall[k] = st.shoreCalls;
            }
            st.mapTlas      = in.tlas;
            st.mapInstances = in.tlasInstances;
        } else {
            computeBarrier(cb);// the field's step -> the source
        }

        // â”€â”€ The source, into each window the step has just settled â”€â”€â”€â”€â”€â”€â”€â”€â”€
        // Floating foam drifts with the wind at about 3 % of its speed (Wu
        // 1975, "Wind-induced drift currents", J. Fluid Mech. 68(1)).
        const float drift = 0.03f * std::max(in.windSpeed, 0.0f);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sourcePipeline_);
        const VkDescriptorSet sets[2] = {in.displaceSet, st.sourceDs};
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sourcePipeLayout_, 0, 2, sets, 0, nullptr);
        // The sea's statistics first (mode 1, one workgroup): each cascade's
        // significant height and wavenumber, which the gains over the depth
        // take, here and in the next frame's geometry.
        {
            ShoreSourcePush mp{};
            mp.tileSize0   = in.tileSize[0];
            mp.tileSize1   = in.tileSize[1];
            mp.tileSize2   = in.tileSize[2];
            mp.waveScale   = in.waveScale;
            mp.choppiness  = in.choppiness;
            mp.cascadeMask = in.cascadeMask;
            mp.mode        = 1u;
            mp.depthAddr   = st.shoreDepth.address;
            mp.keepX       = st.eyeX;// the camera (mode 1 lays it beside the depth)
            mp.keepZ       = st.eyeZ;
            // The surf's phase at its beaches, taken in double so a long run
            // loses nothing (and its sets', a wave in six or so the biggest).
            const double omega = 6.283185307179586 / std::max(double(in.surfPeriod), 1.0);
            mp.surfPhase    = static_cast<float>(std::fmod(omega * nowSec, 6.283185307179586));
            mp.surfSetPhase = static_cast<float>(std::fmod(omega * nowSec / 6.3, 6.283185307179586));
            vkCmdPushConstants(cb, sourcePipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mp), &mp);
            vkCmdDispatch(cb, 1, 1, 1);
            computeBarrier(cb);
        }
        // A bend published last step changed the incoming sea at once: no
        // window reads that change as the water's motion (see State::bendFresh).
        const bool bendFresh = st.bendFresh;
        st.bendFresh = false;
        // The far window is the near one's mean inside the near one, less its
        // outer sixteenth (whose map does not see the solids just outside it):
        // it lays nothing there, and mode 2 below sets it.
        // (both stepped by record() this step: a window switched on since
        // holds only what it held when it went off)
        const bool  nested   = st.shoreStepped[0] && st.shoreStepped[1] && !st.shoreEmpty[0] && !st.shoreEmpty[1];
        const float nestHalf = 0.5f * st.shoreSize[0] - st.shoreSize[0] / 16.0f;
        for (uint32_t k = 0; k < kShoreLayers; ++k) {
            if (st.shoreEmpty[k]) {// nothing to lay foam on; nothing of its parcels to keep
                st.lastX[k] = st.lastZ[k] = std::numeric_limits<float>::quiet_NaN();
                st.wetX[k] = st.wetZ[k] = std::numeric_limits<float>::quiet_NaN();
                continue;
            }
            ShoreSourcePush sp{};
            sp.tileSize0   = in.tileSize[0];
            sp.tileSize1   = in.tileSize[1];
            sp.tileSize2   = in.tileSize[2];
            sp.waveScale   = in.waveScale;
            sp.choppiness  = in.choppiness;
            sp.cascadeMask = in.cascadeMask;
            sp.originX     = ox[k];
            sp.originZ     = oz[k];
            sp.texel       = texel[k];
            sp.res         = st.res;
            sp.layer       = st.appLayers + k;
            sp.shoreLayer  = k;
            sp.dt          = st.stepDt;
            // The parcels' last surface is this window's when it has not moved
            // and its map is the one it was read against.
            sp.history = (st.lastX[k] == ox[k] && st.lastZ[k] == oz[k] && !(captureMask & (1u << k)) && !bendFresh)
                                 ? 1u : 0u;
            sp.driftX  = drift * std::cos(in.windTheta);
            sp.driftZ  = drift * std::sin(in.windTheta);
            if (k > 0u && nested) {// the far window lays nothing where it is the near one's mean
                sp.keepX    = st.shoreX[0];
                sp.keepZ    = st.shoreZ[0];
                sp.keepHalf = nestHalf;
            }
            // Every window lays what the near one's rules lay, the far one as
            // their mean over its texel (the same foam a metre of shore in
            // both, so the two agree where they meet and the far one carries
            // on from the near one's mean where the near one leaves).
            sp.fineX     = ox[0];
            sp.fineZ     = oz[0];
            sp.fineTexel = texel[0];
            sp.fineLayer = st.appLayers;
            sp.timeSec = static_cast<float>(std::fmod(nowSec, 4096.0));
            sp.gain      = 1.0f;
            sp.mode      = 0u;
            sp.depthAddr = st.shoreDepth.address;
            sp.surfPhase    = st.wetX[k];// where its wet ground's texels were held from
            sp.surfSetPhase = st.wetZ[k];
            st.wetX[k]      = ox[k];
            st.wetZ[k]      = oz[k];
            vkCmdPushConstants(cb, sourcePipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
            vkCmdDispatch(cb, groups, groups, 1);
            st.lastX[k] = ox[k];
            st.lastZ[k] = oz[k];
        }
        computeBarrier(cb);
        // The far window inside the near one: the near one's mean (mode 2,
        // over the far window's texels the near one covers).
        if (nested) {
            ShoreSourcePush rp{};
            rp.originX   = ox[1];
            rp.originZ   = oz[1];
            rp.texel     = texel[1];
            rp.res       = st.res;
            rp.layer     = st.appLayers + 1u;
            rp.shoreLayer = 1u;
            rp.keepX     = st.shoreX[0];
            rp.keepZ     = st.shoreZ[0];
            rp.keepHalf  = nestHalf;
            rp.fineX     = ox[0];
            rp.fineZ     = oz[0];
            rp.fineTexel = texel[0];
            rp.fineLayer = st.appLayers;
            rp.mode      = 2u;
            rp.depthAddr = st.shoreDepth.address;
            vkCmdPushConstants(cb, sourcePipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rp), &rp);
            const uint32_t span = static_cast<uint32_t>(std::ceil(st.shoreSize[0] / texel[1])) + 1u;
            vkCmdDispatch(cb, (span + 7u) / 8u, (span + 7u) / 8u, 1);
            computeBarrier(cb);
        }

        recordBend(cb, st, in, captureMask, ox, oz, texel);
    }

    void WakeFieldPipeline::recordBend(VkCommandBuffer cb, State& st, const ShoreInputs& in, uint32_t captureMask,
                                       const std::array<float, kShoreLayers>& ox, const std::array<float, kShoreLayers>& oz,
                                       const std::array<float, kShoreLayers>& texel) {
        if (refractPipeline_ == VK_NULL_HANDLE || st.bendRes < 2u || st.res % st.bendRes != 0u) return;
        // What wants solving: a window whose depth was laid again (it moved,
        // the scene changed), every window when the sea's wind changed (its
        // heading and its wavenumbers; the sea's statistics, measured this
        // step above, are what a solve's start takes). A solve whose window's
        // depth was laid again since it started starts over.
        if (in.windTheta != st.bendWindTheta || in.windSpeed != st.bendWindSpeed ||
            in.surfPeriod != st.bendSurfPeriod) {
            st.bendWindTheta  = in.windTheta;
            st.bendWindSpeed  = in.windSpeed;
            st.bendSurfPeriod = in.surfPeriod;
            st.bendDirty.fill(true);
        }
        for (uint32_t k = 0; k < kShoreLayers; ++k) {
            if (captureMask & (1u << k)) st.bendDirty[k] = true;
        }
        if (st.bendJob >= 0 && st.bendDirty[uint32_t(st.bendJob)]) st.bendJob = -1;
        if (st.bendJob < 0) {
            // The far window first: the near one's edge is seeded from its table.
            for (const uint32_t k : {1u, 0u}) {
                if (!st.bendDirty[k] || !st.mapValid[k]) continue;
                if (k == 0u && st.bendDirty[1] && st.mapValid[1]) continue;
                st.bendJob      = static_cast<int>(k);
                st.bendStep     = 0;
                st.bendDirty[k] = false;
                st.bendX[k]     = ox[k];
                st.bendZ[k]     = oz[k];
                break;
            }
        }
        if (st.bendJob < 0) return;

        const uint32_t k      = static_cast<uint32_t>(st.bendJob);
        const uint32_t G      = st.bendRes;
        const uint32_t ratio  = st.res / G;
        const uint32_t chunks = (G - 1u + kShoreBendRows - 1u) / kShoreBendRows;// a sweep's
        const uint32_t sweeps = kShoreBendSweeps * chunks;
        // The far window marches its fetch first (a chunk of rows a frame).
        const uint32_t fetch  = k == 1u ? (G + kShoreBendRows - 1u) / kShoreBendRows : 0u;
        const uint32_t total  = fetch + sweeps + kShoreBendRawChunks;
        const float    cwx    = std::cos(st.bendWindTheta);
        const float    cwz    = std::sin(st.bendWindTheta);
        const VkDeviceSize slot = 16u + VkDeviceSize(G) * G * 8u * sizeof(float);

        ShoreRefractPush rp{};
        rp.depthAddr = st.shoreDepth.address;
        rp.workAddr  = st.bendWork.address + k * slot;
        rp.tempAddr  = st.bendTemp.address;
        rp.window    = k;
        rp.res       = G;
        rp.depthRes  = st.res;
        rp.originX   = st.bendX[k];
        rp.originZ   = st.bendZ[k];
        rp.cell      = texel[k] * float(ratio);
        rp.windX     = cwx;
        rp.windZ     = cwz;
        // The chop (cascade 2) is bent over the near window alone.
        rp.chopAddr  = st.bendWork.address + kShoreLayers * slot;
        rp.cascades  = k == 0u ? 3u : 2u;
        rp.fetchAddr   = st.bendFetch.address;
        rp.landAddr    = st.landMask.address;
        const float surfOmega = 6.2831853f / std::max(st.bendSurfPeriod, 1.f);
        rp.surfK0      = surfOmega * surfOmega / 9.81f;// deep water: w^2 = g k
        rp.windSpeed   = st.bendWindSpeed;
        const uint32_t cellGroups = (G * G + 511u) / 512u;
        auto dispatch = [&](uint32_t mode, uint32_t groups) {
            rp.mode = mode;
            vkCmdPushConstants(cb, refractPipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rp), &rp);
            vkCmdDispatch(cb, groups, 1, 1);
            computeBarrier(cb);
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, refractPipeline_);
        if (st.bendStep == 0u) dispatch(0u, cellGroups);// the depth
        if (st.bendStep < fetch) {
            rp.row0 = st.bendStep * kShoreBendRows;
            rp.rows = kShoreBendRows;
            dispatch(4u, kShoreFetchDirs);// a workgroup a heading
            ++st.bendStep;
            return;
        }
        const uint32_t step = st.bendStep - fetch;
        if (step == 0u) dispatch(5u, cellGroups);// the sources
        if (step < sweeps) {
            // The sweeps' order: along the waves first, then across both
            // ways, then against them (0 +x, 1 -x, 2 +z, 3 -z).
            uint32_t order[4];
            if (std::abs(cwx) >= std::abs(cwz)) {
                const uint32_t a = cwx >= 0.f ? 0u : 1u;
                order[0] = a, order[1] = 2u, order[2] = 3u, order[3] = a ^ 1u;
            } else {
                const uint32_t a = cwz >= 0.f ? 2u : 3u;
                order[0] = a, order[1] = 0u, order[2] = 1u, order[3] = a ^ 1u;
            }
            const uint32_t sweep = step / chunks;
            const uint32_t chunk = step % chunks;
            rp.sweep = order[sweep % 4u];
            rp.row0  = 1u + chunk * kShoreBendRows;
            rp.rows  = kShoreBendRows;
            dispatch(1u, rp.cascades + 1u);// a workgroup a cascade, and the surf's
        } else {
            // The raw fields, a chunk of rows a frame (the lee's marches upwind are the cost).
            const uint32_t rows = (G + kShoreBendRawChunks - 1u) / kShoreBendRawChunks;
            rp.row0 = (step - sweeps) * rows;
            rp.rows = rows;
            dispatch(2u, (rows * G + 511u) / 512u);
        }
        ++st.bendStep;
        if (st.bendStep == total) {
            dispatch(3u, cellGroups);
            st.bendJob   = -1;
            st.bendFresh = true;
            ++st.depthLaid;// sampleHeight's mirror copies the table again
            if (k == 1u) st.bendDirty[0] = true;// the near window's edge is seeded from this
        }
    }

}// namespace threepp::vulkan
