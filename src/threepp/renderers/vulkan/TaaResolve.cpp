#include "threepp/renderers/vulkan/TaaResolve.hpp"
#include "threepp/renderers/vulkan/TransientPool.hpp"

#include "threepp/renderers/vulkan/VulkanContext.hpp"

#include "threepp/renderers/vulkan/shaders/taa_change.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/taa_resolve.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/rcas.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/motion_tilemax.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/motion_blur.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/rr_settle.comp.spv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace threepp::vulkan {

    namespace {

        // taa_change.comp's push constants.
        struct ChangePush {
            uint32_t inSize;// this and the next five: w | h << 16
            uint32_t outSize;
            uint32_t physIn;
            uint32_t physOut;
            uint32_t prevInSize;
            uint32_t prevOutSize;
            float    jitter[2];
            float    prevJitter[2];
            float    dtFrames;
            float    cameraJerk;
            float    skyReproj[16];
            float    depthLin[4];
        };
        static_assert(sizeof(ChangePush) == 128);

        // taa_resolve.comp's push constants.
        struct ResolvePush {
            uint32_t outSize[2];
            uint32_t inSize[2];
            uint32_t physOut;
            uint32_t physIn;
            uint32_t dstOffset;
            uint32_t flags;
            float    jitter[2];
            uint32_t prevOutSize;
            uint32_t resolves;
            float    skyReproj[16];
        };
        static_assert(sizeof(ResolvePush) == 112);
        constexpr uint32_t kFlagWriteSwap = 1u;
        constexpr uint32_t kFlagNoHistory = 2u;

        // Their bindings, in order.
        constexpr VkDescriptorType kSampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        constexpr VkDescriptorType kStorage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        constexpr VkDescriptorType kChangeTypes[10] = {kSampled, kSampled, kSampled, kSampled, kSampled,
                                                       kSampled, kStorage, kStorage, kStorage, kSampled};
        constexpr VkDescriptorType kResolveTypes[9] = {kSampled, kSampled, kSampled, kStorage, kStorage,
                                                       kSampled, kSampled, kSampled, kSampled};

        // rr_settle.comp's push constants.
        struct SettlePush {
            std::array<float, 16> skyReproj;
            uint32_t              outSize[2];
            uint32_t              renderSize[2];
            float                 floorLum;
            uint32_t              restart;
            float                 historyCap;
            uint32_t              uncovered;
        };
        static_assert(sizeof(SettlePush) == 96);

        // rr_settle.comp's bindings, in order.
        constexpr VkDescriptorType kSettleTypes[8] = {kStorage, kStorage, kSampled, kSampled,
                                                      kStorage, kSampled, kSampled, kSampled};

        // Between two of this pass's own dispatches, on GENERAL-layout images:
        // the producers write storage images; the consumers read them as storage
        // images or SAMPLE them (the reconstruction and RCAS read the resolved
        // picture through a combined image sampler), so the sampled read is a
        // destination access too.
        void computeBarrier(VkCommandBuffer cb) {
            VkMemoryBarrier2 mb{};
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            mb.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                               VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                               VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            VkDependencyInfo di{};
            di.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            di.memoryBarrierCount = 1;
            di.pMemoryBarriers    = &mb;
            vkCmdPipelineBarrier2(cb, &di);
        }

    }// namespace

    TaaResolve::TaaResolve(VulkanContext& ctx,
                           VkCommandPool cmdPool,
                           uint32_t imageCount,
                           uint32_t framesInFlight)
        : ctx_(ctx), cmdPool_(cmdPool),
          imageCount_(imageCount), framesInFlight_(framesInFlight) {
        inputImagesPP_.resize(framesInFlight_);
        change_.resize(framesInFlight_);
        tileMax_.resize(framesInFlight_);
        mblurOut_.resize(framesInFlight_);
        createPipeline();
        createDescriptorPool();
    }

    TaaResolve::~TaaResolve() {
        VkDevice d = ctx_.device();
        if (pipeline_)       vkDestroyPipeline(d, pipeline_, nullptr);
        if (pipelineLayout_) vkDestroyPipelineLayout(d, pipelineLayout_, nullptr);
        if (dsLayout_)       vkDestroyDescriptorSetLayout(d, dsLayout_, nullptr);
        if (changePipe_)       vkDestroyPipeline(d, changePipe_, nullptr);
        if (changePipeLayout_) vkDestroyPipelineLayout(d, changePipeLayout_, nullptr);
        if (changeDsLayout_)   vkDestroyDescriptorSetLayout(d, changeDsLayout_, nullptr);
        if (rcasPipe_)       vkDestroyPipeline(d, rcasPipe_, nullptr);
        if (rcasPipeLayout_) vkDestroyPipelineLayout(d, rcasPipeLayout_, nullptr);
        if (rcasDsLayout_)   vkDestroyDescriptorSetLayout(d, rcasDsLayout_, nullptr);
        if (tilemaxPipe_)       vkDestroyPipeline(d, tilemaxPipe_, nullptr);
        if (tilemaxPipeLayout_) vkDestroyPipelineLayout(d, tilemaxPipeLayout_, nullptr);
        if (mblurPipe_)         vkDestroyPipeline(d, mblurPipe_, nullptr);
        if (mblurPipeLayout_)   vkDestroyPipelineLayout(d, mblurPipeLayout_, nullptr);
        if (mblurDsLayout_)     vkDestroyDescriptorSetLayout(d, mblurDsLayout_, nullptr);
        if (settlePipe_)        vkDestroyPipeline(d, settlePipe_, nullptr);
        if (settlePipeLayout_)  vkDestroyPipelineLayout(d, settlePipeLayout_, nullptr);
        if (settleDsLayout_)    vkDestroyDescriptorSetLayout(d, settleDsLayout_, nullptr);
        if (descPool_)       vkDestroyDescriptorPool(d, descPool_, nullptr);
        if (sampler_)        vkDestroySampler(d, sampler_, nullptr);
        destroyImages();
    }

    void TaaResolve::destroyImages() {
        VkDevice d = ctx_.device();
        for (auto& img : inputImagesPP_)   destroyImage2D(ctx_.allocator(), d, img);
        for (auto& img : historyImagesPP_) destroyImage2D(ctx_.allocator(), d, img);
        for (auto& img : variation_)       destroyImage2D(ctx_.allocator(), d, img);
        for (auto& img : change_)          destroyImage2D(ctx_.allocator(), d, img);
        for (auto& img : light_)           destroyImage2D(ctx_.allocator(), d, img);
        for (auto& img : tileMax_)         destroyImage2D(ctx_.allocator(), d, img);
        for (auto& img : mblurOut_)        destroyImage2D(ctx_.allocator(), d, img);
        for (auto& img : rrOut_)           destroyImage2D(ctx_.allocator(), d, img);
        for (auto& img : settled_)         destroyImage2D(ctx_.allocator(), d, img);
        historyInvalidResolves_ = 2;
        settledValid_ = false;
    }

    Image2D TaaResolve::createStorageSampledImage(uint32_t w, uint32_t h,
                                                  VkFormat format,
                                                  const char* label, uint32_t poolSlots) {
        Image2D out{};
        out.width  = w;
        out.height = h;
        out.format = format;

        VkImageCreateInfo ici{};
        ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType     = VK_IMAGE_TYPE_2D;
        ici.format        = out.format;
        ici.extent        = {w, h, 1};
        ici.mipLevels     = 1;
        ici.arrayLayers   = 1;
        ici.samples       = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
        // TRANSFER_DST because these are clearable scratch targets, same rule
        // the deferred G-buffer storage images follow. It is not optional for
        // taa.history: that slot is what DLSS/FSR are handed as their output
        // resource, and NGX clears it internally on OUR command buffer — which
        // is a spec violation (VUID-vkCmdClearColorImage-image-00002) unless
        // the usage bit is here, since the clear is issued by the SDK and can't
        // be routed through a render-pass loadOp on our side.
        // TRANSFER_SRC for the determinism audit's host readback
        // (VulkanRenderer::readTaaDebugImages) — a usage bit is free.
        ici.usage         = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        TransientPool* pool = poolSlots ? pool_ : nullptr;
        check(createImageMaybePooled(ctx_.allocator(), pool, transientGroup(TransientPhase::Post, poolView_),
                                     poolSlots, ici, &out.image, &out.alloc),
              label);

        // A pooled image is discarded at its first use in every frame.
        if (out.alloc != VK_NULL_HANDLE) transitionFreshImage(out.image);

        VkImageViewCreateInfo vci{};
        vci.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image    = out.image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format   = out.format;
        vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        vci.subresourceRange.levelCount = 1;
        vci.subresourceRange.layerCount = 1;
        check(vulkan::createImageView(ctx_.device(), &vci, nullptr, &out.view),
              "vulkan::createImageView(taa)");
        ctx_.setObjectName(out.image, label);
        ctx_.setObjectName(out.view,  label);
        return out;
    }

    void TaaResolve::transitionFreshImage(VkImage img) {
        // One-shot UNDEFINED → GENERAL so the first frame's storage + sampled
        // accesses work without further layout management.
        submitOneShot(ctx_.device(), ctx_.graphicsQueue(), cmdPool_, "taa", [&](VkCommandBuffer cb) {
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img;
            b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            b.subresourceRange.levelCount = 1;
            b.subresourceRange.layerCount = 1;
            b.srcAccessMask = 0;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cb,
                                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b);
        });
    }

    void TaaResolve::createImages(uint32_t inWidth, uint32_t inHeight,
                                  uint32_t outWidth, uint32_t outHeight) {
        destroyImages();
        // Input: BGRA8_UNORM at the render extent — matches denoise.comp's
        // rgba8 output and the swapchain channel order.
        // Written by the post composite and read by the resolve in the same
        // frame: transient scratch.
        for (uint32_t f = 0; f < inputImagesPP_.size(); ++f)
            inputImagesPP_[f] = createStorageSampledImage(inWidth, inHeight,
                                                          VK_FORMAT_B8G8R8A8_UNORM,
                                                          "vmaCreateImage(taa.input)", transientSlot(f));
        // History: RGBA16F at the output extent — the running mix() stays
        // sub-quantum precise and the reconstructed full-res image
        // accumulates here when the input is lower-resolution.
        for (auto& img : historyImagesPP_)
            img = createStorageSampledImage(outWidth, outHeight,
                                            VK_FORMAT_R16G16B16A16_SFLOAT,
                                            "vmaCreateImage(taa.history)");
        for (auto& img : variation_)
            img = createStorageSampledImage(inWidth, inHeight,
                                            VK_FORMAT_R16G16B16A16_SFLOAT,
                                            "vmaCreateImage(taa.variation)");
        for (uint32_t f = 0; f < change_.size(); ++f)
            change_[f] = createStorageSampledImage(inWidth, inHeight,
                                                   VK_FORMAT_R8G8B8A8_UNORM,
                                                   "vmaCreateImage(taa.change)", transientSlot(f));
        // A texel per workgroup of taa_change.comp.
        for (auto& img : light_)
            img = createStorageSampledImage((inWidth + 7u) / 8u, (inHeight + 7u) / 8u,
                                            VK_FORMAT_R16G16B16A16_SFLOAT,
                                            "vmaCreateImage(taa.light)");
        // Motion blur: per-tile dominant velocity + (when RCAS is also
        // active) the pre-sharpen blurred frame. Both at the OUTPUT extent —
        // the blur runs on the resolved full-res image.
        // Room for the smallest tiles; larger ones (recordMotionBlur) use a part.
        for (auto& img : tileMax_)
            img = createStorageSampledImage((outWidth + kLeastTilePx - 1u) / kLeastTilePx,
                                            (outHeight + kLeastTilePx - 1u) / kLeastTilePx,
                                            VK_FORMAT_R16G16_SFLOAT,
                                            "vmaCreateImage(taa.mblurTileMax)");
        for (uint32_t f = 0; f < mblurOut_.size(); ++f)
            mblurOut_[f] = createStorageSampledImage(outWidth, outHeight,
                                                     VK_FORMAT_B8G8R8A8_UNORM,
                                                     "vmaCreateImage(taa.mblurOut)", transientSlot(f));
    }

    void TaaResolve::createPipeline() {
        if (sampler_ == VK_NULL_HANDLE) {
            VkSamplerCreateInfo sci{};
            sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            // LINEAR filter — required by the Catmull-Rom 5-tap history
            // read in taa_resolve.comp (each tap fuses 4 texels
            // via the bilinear sampler). A naive single bilinear sample
            // would compound a half-pixel blur every frame on translating
            // close objects — the long-standing "everything smears" bug.
            sci.magFilter    = VK_FILTER_LINEAR;
            sci.minFilter    = VK_FILTER_LINEAR;
            sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.maxLod       = 0.f;
            check(vkCreateSampler(ctx_.device(), &sci, nullptr, &sampler_),
                  "vkCreateSampler(taa)");
        }
        // The two passes of the resolve. Bindings: kChangeTypes / kResolveTypes,
        // in the order the shaders declare them.
        const auto makePass = [&](const VkDescriptorType* types, uint32_t count, uint32_t pushSize,
                                  VkDescriptorSetLayout& setLayout, VkPipelineLayout& layout) {
            std::vector<VkDescriptorSetLayoutBinding> bindings(count);
            for (uint32_t i = 0; i < count; ++i) {
                bindings[i].binding         = i;
                bindings[i].descriptorType  = types[i];
                bindings[i].descriptorCount = 1;
                bindings[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo dlci{};
            dlci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dlci.bindingCount = count;
            dlci.pBindings    = bindings.data();
            check(vkCreateDescriptorSetLayout(ctx_.device(), &dlci, nullptr, &setLayout),
                  "vkCreateDescriptorSetLayout(taa)");

            VkPushConstantRange pcRange{};
            pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            pcRange.size       = pushSize;
            VkPipelineLayoutCreateInfo plci{};
            plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plci.setLayoutCount         = 1;
            plci.pSetLayouts            = &setLayout;
            plci.pushConstantRangeCount = 1;
            plci.pPushConstantRanges    = &pcRange;
            check(vkCreatePipelineLayout(ctx_.device(), &plci, nullptr, &layout),
                  "vkCreatePipelineLayout(taa)");
        };
        makePass(kChangeTypes, 10, sizeof(ChangePush), changeDsLayout_, changePipeLayout_);
        queueComputePipeline(ctx_, changePipe_, changePipeLayout_, kTaaChangeCompSpv,
                             sizeof(kTaaChangeCompSpv), "taa.change");
        makePass(kResolveTypes, 9, sizeof(ResolvePush), dsLayout_, pipelineLayout_);
        queueComputePipeline(ctx_, pipeline_, pipelineLayout_, kTaaResolveCompSpv,
                             sizeof(kTaaResolveCompSpv), "taa");

        // ── RCAS sharpen pipeline: sampled resolved @0, storage swapchain @1;
        //    20-byte PC (width, height, amount, dstOffset, denoised). ──────────
        {
            VkDescriptorSetLayoutBinding rb[2]{};
            rb[0].binding = 0;
            rb[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            rb[0].descriptorCount = 1;
            rb[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            rb[1].binding = 1;
            rb[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            rb[1].descriptorCount = 1;
            rb[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            VkDescriptorSetLayoutCreateInfo rdlci{};
            rdlci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            rdlci.bindingCount = 2;
            rdlci.pBindings    = rb;
            check(vkCreateDescriptorSetLayout(ctx_.device(), &rdlci, nullptr, &rcasDsLayout_),
                  "vkCreateDescriptorSetLayout(rcas)");

            VkPushConstantRange rpc{};
            rpc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            rpc.offset     = 0;
            rpc.size       = 20;
            VkPipelineLayoutCreateInfo rplci{};
            rplci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            rplci.setLayoutCount         = 1;
            rplci.pSetLayouts            = &rcasDsLayout_;
            rplci.pushConstantRangeCount = 1;
            rplci.pPushConstantRanges    = &rpc;
            check(vkCreatePipelineLayout(ctx_.device(), &rplci, nullptr, &rcasPipeLayout_),
                  "vkCreatePipelineLayout(rcas)");

            queueComputePipeline(ctx_, rcasPipe_, rcasPipeLayout_, kRcasCompSpv,
                                 sizeof(kRcasCompSpv), "rcas");
        }

        // ── Motion blur pipelines (McGuire 2012). TileMax shares the RCAS
        //    descriptor shape (sampler @0 + storage @1) but needs a 96-byte
        //    PC (scalars + skyReproj mat4); reconstruction gets its own
        //    4-binding layout + 112-byte PC (adds depthLin). ───────────────
        {
            VkPushConstantRange tpc{};
            tpc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            tpc.offset     = 0;
            tpc.size       = 96;// 8 scalars + mat4 skyReproj @32
            VkPipelineLayoutCreateInfo tplci{};
            tplci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            tplci.setLayoutCount         = 1;
            tplci.pSetLayouts            = &rcasDsLayout_;
            tplci.pushConstantRangeCount = 1;
            tplci.pPushConstantRanges    = &tpc;
            check(vkCreatePipelineLayout(ctx_.device(), &tplci, nullptr, &tilemaxPipeLayout_),
                  "vkCreatePipelineLayout(mblur.tilemax)");

            queueComputePipeline(ctx_, tilemaxPipe_, tilemaxPipeLayout_,
                                 kMotionTilemaxCompSpv, sizeof(kMotionTilemaxCompSpv),
                                 "mblur.tilemax");

            VkDescriptorSetLayoutBinding mb[4]{};
            for (int i = 0; i < 3; ++i) {
                mb[i].binding         = static_cast<uint32_t>(i);
                mb[i].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                mb[i].descriptorCount = 1;
                mb[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            mb[3].binding         = 3;
            mb[3].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            mb[3].descriptorCount = 1;
            mb[3].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
            VkDescriptorSetLayoutCreateInfo mdlci{};
            mdlci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            mdlci.bindingCount = 4;
            mdlci.pBindings    = mb;
            check(vkCreateDescriptorSetLayout(ctx_.device(), &mdlci, nullptr, &mblurDsLayout_),
                  "vkCreateDescriptorSetLayout(mblur)");

            VkPushConstantRange mpc{};
            mpc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            mpc.offset     = 0;
            mpc.size       = 112;// 8 scalars + mat4 skyReproj @32 + vec4 depthLin @96
            VkPipelineLayoutCreateInfo mplci{};
            mplci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            mplci.setLayoutCount         = 1;
            mplci.pSetLayouts            = &mblurDsLayout_;
            mplci.pushConstantRangeCount = 1;
            mplci.pPushConstantRanges    = &mpc;
            check(vkCreatePipelineLayout(ctx_.device(), &mplci, nullptr, &mblurPipeLayout_),
                  "vkCreatePipelineLayout(mblur)");

            queueComputePipeline(ctx_, mblurPipe_, mblurPipeLayout_,
                                 kMotionBlurCompSpv, sizeof(kMotionBlurCompSpv), "mblur");
        }

        // ── Temporal average after Ray Reconstruction: storage @0 (RR's
        //    output), @1 (the average) and @4 (the history slot), samplers @2
        //    (motion), @3 (ids), @5 (last frame's average), @6 (what has just
        //    come into view) and @7 (the upscaler's input); push constants
        //    SettlePush. ────────────────────────────────────────────────────
        {
            VkDescriptorSetLayoutBinding sb[8]{};
            for (int i = 0; i < 8; ++i) {
                sb[i].binding         = static_cast<uint32_t>(i);
                sb[i].descriptorType  = kSettleTypes[i];
                sb[i].descriptorCount = 1;
                sb[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo sdlci{};
            sdlci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            sdlci.bindingCount = 8;
            sdlci.pBindings    = sb;
            check(vkCreateDescriptorSetLayout(ctx_.device(), &sdlci, nullptr, &settleDsLayout_),
                  "vkCreateDescriptorSetLayout(rr.settle)");

            VkPushConstantRange spc{};
            spc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            spc.offset     = 0;
            spc.size       = sizeof(SettlePush);
            VkPipelineLayoutCreateInfo splci{};
            splci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            splci.setLayoutCount         = 1;
            splci.pSetLayouts            = &settleDsLayout_;
            splci.pushConstantRangeCount = 1;
            splci.pPushConstantRanges    = &spc;
            check(vkCreatePipelineLayout(ctx_.device(), &splci, nullptr, &settlePipeLayout_),
                  "vkCreatePipelineLayout(rr.settle)");

            queueComputePipeline(ctx_, settlePipe_, settlePipeLayout_, kRrSettleCompSpv,
                                 sizeof(kRrSettleCompSpv), "rr.settle");
        }
    }

    void TaaResolve::createDescriptorPool() {
        const uint32_t totalSets = imageCount_ * framesInFlight_;
        VkDescriptorPoolSize sizes[2]{};
        // Main resolve set: 7 sampled + 2 storage, and per frame the change
        // pass's 7 + 3. RCAS set: 1 sampled + 1 storage (× 2 families:
        // history-slot RCAS + FSR/DLSS postFinalize RCAS). Motion blur: tilemax (1+1) + mblur→out (3+1) per frame,
        // mblur→swap (3+1) + rcas-from-mblur (1+1) per frame×image; the two
        // mblur families twice, for the upscaler path's picture. The RR
        // temporal average: (5+3) per frame. All families share this pool.
        sizes[0].type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        sizes[0].descriptorCount = totalSets * (7 + 1 + 3 + 3 + 1 + 1) + framesInFlight_ * (7 + 1 + 3 + 3 + 5);
        sizes[1].type            = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        sizes[1].descriptorCount = totalSets * (2 + 1 + 1 + 1 + 1 + 1) + framesInFlight_ * (3 + 1 + 1 + 1 + 3);

        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = totalSets * 6 + framesInFlight_ * 5;// main + rcas + mblurSwap ×2 + rcasMb + postFinalizeRcas + change + tilemax + mblurOut ×2 + rr.settle
        dpci.poolSizeCount = 2;
        dpci.pPoolSizes    = sizes;
        check(vkCreateDescriptorPool(ctx_.device(), &dpci, nullptr, &descPool_),
              "vkCreateDescriptorPool(taa)");

        auto allocSets = [&](VkDescriptorSetLayout layout, uint32_t count,
                             std::vector<VkDescriptorSet>& out, const char* what) {
            std::vector<VkDescriptorSetLayout> layouts(count, layout);
            VkDescriptorSetAllocateInfo ai{};
            ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            ai.descriptorPool     = descPool_;
            ai.descriptorSetCount = count;
            ai.pSetLayouts        = layouts.data();
            out.resize(count);
            check(vkAllocateDescriptorSets(ctx_.device(), &ai, out.data()), what);
        };
        allocSets(dsLayout_,      totalSets,       descSets_,      "vkAllocateDescriptorSets(taa)");
        allocSets(changeDsLayout_, framesInFlight_, changeSets_,   "vkAllocateDescriptorSets(taa.change)");
        allocSets(rcasDsLayout_,  totalSets,       rcasSets_,      "vkAllocateDescriptorSets(rcas)");
        allocSets(rcasDsLayout_,  framesInFlight_, tilemaxSets_,   "vkAllocateDescriptorSets(mblur.tilemax)");
        allocSets(mblurDsLayout_, totalSets,       mblurSwapSets_, "vkAllocateDescriptorSets(mblur.swap)");
        allocSets(mblurDsLayout_, framesInFlight_, mblurOutSets_,  "vkAllocateDescriptorSets(mblur.out)");
        allocSets(rcasDsLayout_,  totalSets,       rcasMbSets_,    "vkAllocateDescriptorSets(rcas.mblur)");
        allocSets(rcasDsLayout_,  totalSets,       postFinalizeRcasSets_, "vkAllocateDescriptorSets(rcas.postFinalize)");
        allocSets(mblurDsLayout_, totalSets,       postFinalizeMblurSwapSets_, "vkAllocateDescriptorSets(mblur.postFinalize.swap)");
        allocSets(mblurDsLayout_, framesInFlight_, postFinalizeMblurOutSets_,  "vkAllocateDescriptorSets(mblur.postFinalize.out)");
        allocSets(settleDsLayout_, framesInFlight_, settleSets_,   "vkAllocateDescriptorSets(rr.settle)");
    }

    TaaResolve::SettleHistory TaaResolve::advanceSettle(uint64_t serial) {
        if (settled_[0].image == VK_NULL_HANDLE) {
            const Image2D& history = historyImagesPP_[0];
            for (auto& img : rrOut_)
                img = createStorageSampledImage(history.width, history.height,
                                                history.format, "vmaCreateImage(taa.rrOutput)");
            for (auto& img : settled_)
                img = createStorageSampledImage(history.width, history.height,
                                                history.format, "vmaCreateImage(taa.settled)");
            settledValid_ = false;
        }
        const bool restart = !settledValid_ || serial != settledSerial_ + 1;
        settledValid_      = true;
        settledSerial_     = serial;
        settledIndex_ ^= 1u;
        const Image2D& write = settled_[settledIndex_];
        const Image2D& read  = settled_[settledIndex_ ^ 1u];
        return {read.image, write.image, read.view, write.view, restart};
    }

    void TaaResolve::recordSettle(VkCommandBuffer cb, uint32_t frame, const SettleInputs& in) {
        // Without the last two, images that are there stand in, unread.
        const bool uncovered = in.newInView != VK_NULL_HANDLE && in.given != VK_NULL_HANDLE;
        // This frame's set only: its last use has completed.
        const VkDescriptorImageInfo info[8] = {
                {VK_NULL_HANDLE, in.raw, VK_IMAGE_LAYOUT_GENERAL},
                {VK_NULL_HANDLE, in.historyOut, VK_IMAGE_LAYOUT_GENERAL},
                {gbufSampler_, in.motion, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {gbufSampler_, in.ids, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {VK_NULL_HANDLE, in.resolved, VK_IMAGE_LAYOUT_GENERAL},
                {sampler_, in.history, VK_IMAGE_LAYOUT_GENERAL},// linear: read between texels
                {gbufSampler_, uncovered ? in.newInView : in.motion, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {sampler_, uncovered ? in.given : in.history, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet writes[8]{};
        for (uint32_t i = 0; i < 8; ++i) {
            writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet          = settleSets_[frame];
            writes[i].dstBinding      = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType  = kSettleTypes[i];
            writes[i].pImageInfo      = &info[i];
        }
        vkUpdateDescriptorSets(ctx_.device(), 8, writes, 0, nullptr);

        const SettlePush pc{in.skyReproj,
                            {in.outWidth, in.outHeight},
                            {in.renderWidth, in.renderHeight},
                            in.floorLum,
                            in.restart ? 1u : 0u,
                            in.historyCap,
                            uncovered ? 1u : 0u};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, settlePipe_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, settlePipeLayout_, 0, 1,
                                &settleSets_[frame], 0, nullptr);
        vkCmdPushConstants(cb, settlePipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, (in.outWidth + 7u) / 8u, (in.outHeight + 7u) / 8u, 1);
    }

    void TaaResolve::rewriteDescriptors(const DescriptorWriteInputs& inputs) {
        gbufSampler_ = inputs.gbufSampler;// recordSettle writes its sets itself
        constexpr VkImageLayout kGeneral  = VK_IMAGE_LAYOUT_GENERAL;
        constexpr VkImageLayout kShaderRO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        constexpr VkImageLayout kDepthRO  = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        const auto writeSet = [&](VkDescriptorSet set, const VkDescriptorType* types,
                                  const VkDescriptorImageInfo* infos, uint32_t count) {
            std::vector<VkWriteDescriptorSet> w(count);
            for (uint32_t b = 0; b < count; ++b) {
                w[b].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[b].dstSet          = set;
                w[b].dstBinding      = b;
                w[b].descriptorCount = 1;
                w[b].descriptorType  = types[b];
                w[b].pImageInfo      = &infos[b];
            }
            vulkan::updateDescriptorSets(ctx_.device(), count, w.data(), 0, nullptr);
        };
        for (uint32_t f = 0; f < framesInFlight_; ++f) {
            // The previous G-buffer is the OTHER frame-in-flight slot.
            const uint32_t prevFrame = (f + (framesInFlight_ - 1u)) % framesInFlight_;
            const uint32_t readSlot  = 1u - (f & 1u);
            const uint32_t writeSlot = (f & 1u);
            {
                const VkDescriptorImageInfo change[10] = {
                        {sampler_, inputImagesPP_[f].view, kGeneral},
                        {sampler_, historyImagesPP_[readSlot].view, kGeneral},
                        {inputs.gbufSampler, inputs.gbufMotionPerFrame[f], kShaderRO},
                        {inputs.gbufSampler, inputs.gbufMotionPerFrame[prevFrame], kShaderRO},
                        {inputs.gbufSampler, inputs.gbufDepthPerFrame[prevFrame], kDepthRO},
                        {sampler_, variation_[readSlot].view, kGeneral},
                        {VK_NULL_HANDLE, variation_[writeSlot].view, kGeneral},
                        {VK_NULL_HANDLE, change_[f].view, kGeneral},
                        {VK_NULL_HANDLE, light_[writeSlot].view, kGeneral},
                        {sampler_, light_[readSlot].view, kGeneral}};
                writeSet(changeSets_[f], kChangeTypes, change, 10);
            }
            for (uint32_t i = 0; i < imageCount_; ++i) {
                const uint32_t idx = f * imageCount_ + i;

                VkDescriptorImageInfo motionI{};
                motionI.sampler     = inputs.gbufSampler;
                motionI.imageView   = inputs.gbufMotionPerFrame[f];
                motionI.imageLayout = kShaderRO;

                VkDescriptorImageInfo swapI{};
                swapI.imageView   = inputs.swapchainViews[i];
                swapI.imageLayout = kGeneral;

                const VkDescriptorImageInfo resolve[9] = {
                        {sampler_, inputImagesPP_[f].view, kGeneral},
                        {sampler_, historyImagesPP_[readSlot].view, kGeneral},
                        motionI,
                        swapI,
                        {VK_NULL_HANDLE, historyImagesPP_[writeSlot].view, kGeneral},
                        {sampler_, change_[f].view, kGeneral},
                        {inputs.gbufSampler, inputs.gbufDepthPerFrame[f], kDepthRO},
                        {inputs.gbufSampler, inputs.gbufIdsPerFrame[f], kShaderRO},
                        {sampler_, light_[writeSlot].view, kGeneral}};
                writeSet(descSets_[idx], kResolveTypes, resolve, 9);

                // RCAS set: this frame's resolved output lives in the history
                // WRITE slot (writeSlot) → sample it, sharpen, write swapchain.
                VkDescriptorImageInfo rcasIn{};
                rcasIn.sampler     = sampler_;
                rcasIn.imageView   = historyImagesPP_[writeSlot].view;
                rcasIn.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                VkDescriptorImageInfo rcasOut{};
                rcasOut.imageView   = inputs.swapchainViews[i];
                rcasOut.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                VkWriteDescriptorSet rw[2]{};
                rw[0].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                rw[0].dstSet          = rcasSets_[idx];
                rw[0].dstBinding      = 0;
                rw[0].descriptorCount = 1;
                rw[0].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                rw[0].pImageInfo      = &rcasIn;
                rw[1].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                rw[1].dstSet          = rcasSets_[idx];
                rw[1].dstBinding      = 1;
                rw[1].descriptorCount = 1;
                rw[1].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                rw[1].pImageInfo      = &rcasOut;
                vulkan::updateDescriptorSets(ctx_.device(), 2, rw, 0, nullptr);

                // Motion-blur reconstruction → swapchain (the sharpen-off
                // chain): resolved history + motion + tileMax in, swapchain
                // out. And the RCAS variant that reads the blurred frame
                // (mblurOut) instead of the history slot (sharpen-on chain).
                VkDescriptorImageInfo mbColorI{};
                mbColorI.sampler     = sampler_;
                mbColorI.imageView   = historyImagesPP_[writeSlot].view;
                mbColorI.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                VkDescriptorImageInfo mbTileI{};
                mbTileI.sampler     = sampler_;
                mbTileI.imageView   = tileMax_[f].view;
                mbTileI.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                VkWriteDescriptorSet mw[4]{};
                for (int b = 0; b < 4; ++b) {
                    mw[b].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    mw[b].dstSet          = mblurSwapSets_[idx];
                    mw[b].dstBinding      = static_cast<uint32_t>(b);
                    mw[b].descriptorCount = 1;
                    mw[b].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                }
                mw[0].pImageInfo     = &mbColorI;
                mw[1].pImageInfo     = &motionI;
                mw[2].pImageInfo     = &mbTileI;
                mw[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                mw[3].pImageInfo     = &swapI;
                vulkan::updateDescriptorSets(ctx_.device(), 4, mw, 0, nullptr);
                // The upscaler path's: the same but for the picture (binding
                // 0), which rewritePostFinalizeDescriptors writes.
                for (auto& w : mw) w.dstSet = postFinalizeMblurSwapSets_[idx];
                vulkan::updateDescriptorSets(ctx_.device(), 3, mw + 1, 0, nullptr);

                VkDescriptorImageInfo mbOutReadI{};
                mbOutReadI.sampler     = sampler_;
                mbOutReadI.imageView   = mblurOut_[f].view;
                mbOutReadI.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                VkWriteDescriptorSet rmw[2]{};
                for (int b = 0; b < 2; ++b) {
                    rmw[b].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    rmw[b].dstSet          = rcasMbSets_[idx];
                    rmw[b].dstBinding      = static_cast<uint32_t>(b);
                    rmw[b].descriptorCount = 1;
                }
                rmw[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                rmw[0].pImageInfo     = &mbOutReadI;
                rmw[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                rmw[1].pImageInfo     = &rcasOut;
                vulkan::updateDescriptorSets(ctx_.device(), 2, rmw, 0, nullptr);
            }

            // Per-frame (swapchain-image-independent) motion-blur sets:
            // TileMax (motion in, tile velocities out) and the reconstruction
            // variant that writes mblurOut for a downstream RCAS.
            {
                const uint32_t writeSlot = (f & 1u);
                VkDescriptorImageInfo motionI{};
                motionI.sampler     = inputs.gbufSampler;
                motionI.imageView   = inputs.gbufMotionPerFrame[f];
                motionI.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                VkDescriptorImageInfo tileWriteI{};
                tileWriteI.imageView   = tileMax_[f].view;
                tileWriteI.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                VkWriteDescriptorSet tw[2]{};
                for (int b = 0; b < 2; ++b) {
                    tw[b].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    tw[b].dstSet          = tilemaxSets_[f];
                    tw[b].dstBinding      = static_cast<uint32_t>(b);
                    tw[b].descriptorCount = 1;
                }
                tw[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                tw[0].pImageInfo     = &motionI;
                tw[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                tw[1].pImageInfo     = &tileWriteI;
                vulkan::updateDescriptorSets(ctx_.device(), 2, tw, 0, nullptr);

                VkDescriptorImageInfo mbColorI{};
                mbColorI.sampler     = sampler_;
                mbColorI.imageView   = historyImagesPP_[writeSlot].view;
                mbColorI.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                VkDescriptorImageInfo mbTileI{};
                mbTileI.sampler     = sampler_;
                mbTileI.imageView   = tileMax_[f].view;
                mbTileI.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                VkDescriptorImageInfo mbOutWriteI{};
                mbOutWriteI.imageView   = mblurOut_[f].view;
                mbOutWriteI.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                VkWriteDescriptorSet mw[4]{};
                for (int b = 0; b < 4; ++b) {
                    mw[b].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    mw[b].dstSet          = mblurOutSets_[f];
                    mw[b].dstBinding      = static_cast<uint32_t>(b);
                    mw[b].descriptorCount = 1;
                    mw[b].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                }
                mw[0].pImageInfo     = &mbColorI;
                mw[1].pImageInfo     = &motionI;
                mw[2].pImageInfo     = &mbTileI;
                mw[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                mw[3].pImageInfo     = &mbOutWriteI;
                vulkan::updateDescriptorSets(ctx_.device(), 4, mw, 0, nullptr);
                for (auto& w : mw) w.dstSet = postFinalizeMblurOutSets_[f];// as above
                vulkan::updateDescriptorSets(ctx_.device(), 3, mw + 1, 0, nullptr);
            }
        }
    }

    void TaaResolve::recordResolve(VkCommandBuffer cb,
                                   uint32_t frame,
                                   uint32_t imageIndex,
                                   uint32_t inWidth,
                                   uint32_t inHeight,
                                   uint32_t outWidth,
                                   uint32_t outHeight,
                                   bool useHistory,
                                   float dtFrames,
                                   bool sharpen,
                                   float sharpenAmount,
                                   const float* skyReproj,
                                   uint32_t dstX,
                                   uint32_t dstY,
                                   uint32_t physInW,
                                   uint32_t physInH,
                                   uint32_t physOutW,
                                   uint32_t physOutH,
                                   const float* depthLin,
                                   float mblurShutter,
                                   float jitterTexX,
                                   float jitterTexY,
                                   uint32_t pictureHeight) {
        // Physical (full texture) sizes default to the region sizes → scale 1.
        if (physInW == 0)  physInW  = inWidth;
        if (physInH == 0)  physInH  = inHeight;
        if (physOutW == 0) physOutW = outWidth;
        if (physOutH == 0) physOutH = outHeight;
        const bool sharpenHere = sharpen;
        // Motion blur is full-frame only: split-screen panes (offset stores /
        // region-sized content in full-size textures) skip it silently.
        const bool mblur = mblurShutter > 0.f &&
                           dstX == 0 && dstY == 0 &&
                           physOutW == outWidth && physOutH == outHeight &&
                           tileMax_[frame].view != VK_NULL_HANDLE;
        // The TAA input, both history slots and the G-buffer inputs are made
        // visible by the render graph (declareResolve + the caller's
        // declarations); the barriers below order this pass's own dispatches.
        const bool     history       = useHistory && historyInvalidResolves_ == 0;
        const uint32_t descIdx       = frame * imageCount_ + imageIndex;
        const uint32_t packedDst     = (dstX & 0xFFFFu) | (dstY << 16);
        const uint32_t packedPhysIn  = (physInW & 0xFFFFu) | (physInH << 16);
        const uint32_t packedPhysOut = (physOutW & 0xFFFFu) | (physOutH << 16);
        const uint32_t packedIn      = (inWidth & 0xFFFFu) | (inHeight << 16);
        const uint32_t packedOut     = (outWidth & 0xFFFFu) | (outHeight << 16);
        // The history has the last frame's pane, which may have been of another
        // size (a slider between two pictures).
        const uint32_t packedPrevIn  = history ? prevInSize_ : packedIn;
        const uint32_t packedPrevOut = history ? prevOutSize_ : packedOut;
        prevInSize_                  = packedIn;
        prevOutSize_                 = packedOut;
        // The raster shifted the picture by (-jx, +jy) texels, y down.
        const std::array<float, 2> jitter{jitterTexX, -jitterTexY};

        // How unevenly the camera turns: the most the sky's motion changed since
        // the last frame, at the picture's centre and corners.
        float cameraJerk = 0.f;
        for (size_t i = 0; i < 5; ++i) {
            static constexpr float kAt[5][2] = {{0.f, 0.f}, {-1.f, -1.f}, {1.f, -1.f}, {-1.f, 1.f}, {1.f, 1.f}};
            const float x = kAt[i][0], y = kAt[i][1];
            const auto  row = [&](int r) { return skyReproj[r] * x + skyReproj[4 + r] * y + skyReproj[12 + r]; };
            const float w  = row(3);
            const float mx = std::abs(w) > 1e-6f ? (row(0) / w - x) * 0.5f * static_cast<float>(outWidth) : 0.f;
            const float my = std::abs(w) > 1e-6f ? (row(1) / w - y) * 0.5f * static_cast<float>(outHeight) : 0.f;
            cameraJerk = std::max(cameraJerk, std::hypot(mx - prevSkyMotion_[2 * i], my - prevSkyMotion_[2 * i + 1]));
            prevSkyMotion_[2 * i]     = mx;
            prevSkyMotion_[2 * i + 1] = my;
        }

        ChangePush cpc{};
        cpc.inSize        = packedIn;
        cpc.outSize       = packedOut;
        cpc.physIn        = packedPhysIn;
        cpc.physOut       = packedPhysOut;
        cpc.prevInSize    = packedPrevIn;
        cpc.prevOutSize   = packedPrevOut;
        cpc.jitter[0]     = jitter[0];
        cpc.jitter[1]     = jitter[1];
        cpc.prevJitter[0] = prevJitter_[0];
        cpc.prevJitter[1] = prevJitter_[1];
        cpc.dtFrames      = history ? dtFrames : 0.f;
        cpc.cameraJerk    = cameraJerk;
        std::memcpy(cpc.skyReproj, skyReproj, 64);
        // Null leaves zeros, which make every distance NaN: nothing is uncovered.
        if (depthLin) std::memcpy(cpc.depthLin, depthLin, 16);
        prevJitter_ = jitter;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, changePipe_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, changePipeLayout_, 0, 1,
                                &changeSets_[frame], 0, nullptr);
        vkCmdPushConstants(cb, changePipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
        vkCmdDispatch(cb, (inWidth + 7u) / 8u, (inHeight + 7u) / 8u, 1);
        computeBarrier(cb);

        ResolvePush pc{};
        pc.outSize[0]  = outWidth;
        pc.outSize[1]  = outHeight;
        pc.inSize[0]   = inWidth;
        pc.inSize[1]   = inHeight;
        pc.physOut     = packedPhysOut;
        pc.physIn      = packedPhysIn;
        pc.dstOffset   = packedDst;
        pc.flags       = (sharpenHere || mblur ? 0u : kFlagWriteSwap) | (history ? 0u : kFlagNoHistory);
        pc.jitter[0]   = jitter[0];
        pc.jitter[1]   = jitter[1];
        pc.prevOutSize = packedPrevOut;
        resolves_      = history ? resolves_ + 1u : 0u;
        pc.resolves    = resolves_;
        std::memcpy(pc.skyReproj, skyReproj, 64);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipelineLayout_, 0, 1,
                                &descSets_[descIdx], 0, nullptr);
        vkCmdPushConstants(cb, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        // Dispatch covers the output extent — one thread per full-res pixel.
        const uint32_t gx = (outWidth  + 7u) / 8u;
        const uint32_t gy = (outHeight + 7u) / 8u;
        vkCmdDispatch(cb, gx, gy, 1);

        if (mblur) {
            // Writes the swapchain, or the pre-sharpen intermediate when RCAS
            // runs after us. No barrier before it: its first dispatch does not
            // read the resolve's output, so the GPU may overlap the two.
            recordMotionBlur(cb, frame, sharpenHere ? mblurOutSets_[frame] : mblurSwapSets_[descIdx],
                             outWidth, outHeight, {mblurShutter, skyReproj, depthLin, pictureHeight});
        }

        if (sharpenHere) {
            // Make the upstream write (resolve's history slot, or the motion
            // blur's intermediate) visible, then RCAS-sharpen it into the
            // swapchain.
            computeBarrier(cb);

            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, rcasPipe_);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    rcasPipeLayout_, 0, 1,
                                    mblur ? &rcasMbSets_[descIdx]
                                          : &rcasSets_[descIdx],
                                    0, nullptr);
            uint32_t amountBits;
            std::memcpy(&amountBits, &sharpenAmount, sizeof(amountBits));
            const uint32_t rpc[5] = {outWidth, outHeight, amountBits, packedDst, 0u};
            vkCmdPushConstants(cb, rcasPipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(rpc), rpc);
            vkCmdDispatch(cb, gx, gy, 1);
        }

        if (historyInvalidResolves_ > 0) --historyInvalidResolves_;
    }

    void TaaResolve::recordMotionBlur(VkCommandBuffer cb, uint32_t frame, VkDescriptorSet pictureSet,
                                      uint32_t width, uint32_t height, const MotionBlur& blur) {
        // A tile is as wide as a streak reaches to either side at most. That is
        // a share of the picture's height, or a frame rendered at twice the size
        // would blur half as far.
        const uint32_t picture = blur.pictureHeight > 0u ? blur.pictureHeight : height;
        const uint32_t tilePx  = kLeastTilePx * std::max(1u, (picture + 540u) / 1080u);
        const uint32_t tilesX  = (width  + tilePx - 1u) / tilePx;
        const uint32_t tilesY  = (height + tilePx - 1u) / tilePx;

        // TileMax: dominant velocity per tile, from the G-buffer motion.
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, tilemaxPipe_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                tilemaxPipeLayout_, 0, 1,
                                &tilemaxSets_[frame], 0, nullptr);
        float tpc[24] = {};
        const uint32_t tdims[4] = {width, height, tilesX, tilesY};
        std::memcpy(&tpc[0], tdims, 16);
        tpc[4] = blur.shutter;
        std::memcpy(&tpc[5], &tilePx, 4);
        std::memcpy(&tpc[8], blur.skyReproj, 64);// mat4 @32
        vkCmdPushConstants(cb, tilemaxPipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(tpc), tpc);
        vkCmdDispatch(cb, tilesX, tilesY, 1);// one workgroup per tile

        // The picture (when a dispatch of this pass wrote it) + tilemax's
        // velocity write → the reconstruction's reads.
        computeBarrier(cb);

        // Reconstruction: gathers the picture along the tile neighborhood's
        // dominant velocity.
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, mblurPipe_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                mblurPipeLayout_, 0, 1, &pictureSet, 0, nullptr);
        float mpc[28] = {};
        std::memcpy(&mpc[0], tdims, 16);
        mpc[4] = blur.shutter;
        std::memcpy(&mpc[5], &tilePx, 4);
        std::memcpy(&mpc[8], blur.skyReproj, 64);// mat4 @32
        if (blur.depthLin) std::memcpy(&mpc[24], blur.depthLin, 16);// vec4 @96
        vkCmdPushConstants(cb, mblurPipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(mpc), mpc);
        vkCmdDispatch(cb, (width + 7u) / 8u, (height + 7u) / 8u, 1);
    }

    void TaaResolve::rewritePostFinalizeDescriptors(const VkImageView* hdrOutPerFrame,
                                                    const VkImage* hdrOutImagePerFrame,
                                                    const VkImageView* swapchainViews,
                                                    const VkImage* swapchainImages) {
        if (!hdrOutPerFrame || !swapchainViews) return;
        if (hdrOutImagePerFrame) {
            postFinalizeSrcImage_.assign(hdrOutImagePerFrame, hdrOutImagePerFrame + framesInFlight_);
        }
        if (swapchainImages) {
            postFinalizeDstImage_.assign(swapchainImages, swapchainImages + imageCount_);
        }
        for (uint32_t f = 0; f < framesInFlight_; ++f) {
            for (uint32_t i = 0; i < imageCount_; ++i) {
                const uint32_t idx = f * imageCount_ + i;
                VkDescriptorImageInfo srcI{};
                srcI.sampler     = sampler_;
                // hdrOutPerFrame[f] is VK_NULL_HANDLE when PostComposite's
                // HDR-mode output scratch hasn't been allocated yet (no FSR/
                // DLSS upscaler active — the common case). Fall back to a TAA
                // history view so the descriptor never holds a genuinely
                // null image view; harmless, since recordPostFinalize (the
                // only reader of this set) is never called without an active
                // upscaler. NOT the swapchain view: this is a SAMPLED binding
                // and the swapchain lacks SAMPLED usage — even an unread
                // descriptor write must reference a usage-compatible view
                // (VUID-VkWriteDescriptorSet-descriptorType-00337).
                srcI.imageView   = hdrOutPerFrame[f] != VK_NULL_HANDLE
                        ? hdrOutPerFrame[f] : historyImagesPP_[0].view;
                srcI.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                VkDescriptorImageInfo dstI{};
                dstI.imageView   = swapchainViews[i];
                dstI.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                VkWriteDescriptorSet w[2]{};
                w[0].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[0].dstSet          = postFinalizeRcasSets_[idx];
                w[0].dstBinding      = 0;
                w[0].descriptorCount = 1;
                w[0].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                w[0].pImageInfo      = &srcI;
                w[1].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[1].dstSet          = postFinalizeRcasSets_[idx];
                w[1].dstBinding      = 1;
                w[1].descriptorCount = 1;
                w[1].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                w[1].pImageInfo      = &dstI;
                vulkan::updateDescriptorSets(ctx_.device(), 2, w, 0, nullptr);
                // The motion blur's picture (rewriteDescriptors writes the
                // other bindings of both sets).
                w[0].dstSet = postFinalizeMblurSwapSets_[idx];
                vulkan::updateDescriptorSets(ctx_.device(), 1, w, 0, nullptr);
                if (i == 0) {
                    w[0].dstSet = postFinalizeMblurOutSets_[f];
                    vulkan::updateDescriptorSets(ctx_.device(), 1, w, 0, nullptr);
                }
            }
        }
    }

    void TaaResolve::declareResolve(rg::RenderGraph& graph, rg::PassBuilder& pass, uint32_t frame) const {
        const auto input = graph.importImage("taa.input", inputImagesPP_[frame].image,
                                             VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_GENERAL);
        pass.use(input, rg::sampled(VK_IMAGE_LAYOUT_GENERAL));
        const auto hRead = graph.importImage("taa.history", historyImagesPP_[1u - writeSlotFor(frame)].image,
                                             VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_GENERAL);
        pass.use(hRead, rg::sampled(VK_IMAGE_LAYOUT_GENERAL));
        // The write slot is written by the resolve and read back by the
        // motion blur / RCAS dispatches of the same pass.
        const auto hWrite = graph.importImage("taa.history", historyImagesPP_[writeSlotFor(frame)].image,
                                              VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_GENERAL);
        pass.use(hWrite, rg::storageReadWrite());
        pass.use(hWrite, rg::sampled(VK_IMAGE_LAYOUT_GENERAL));
        const auto vRead = graph.importImage("taa.variation", variation_[1u - writeSlotFor(frame)].image,
                                             VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_GENERAL);
        pass.use(vRead, rg::sampled(VK_IMAGE_LAYOUT_GENERAL));
        const auto vWrite = graph.importImage("taa.variation", variation_[writeSlotFor(frame)].image,
                                              VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_GENERAL);
        pass.use(vWrite, rg::storageWrite());
        const auto change = graph.importImage("taa.change", change_[frame].image,
                                              VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_GENERAL);
        pass.use(change, rg::storageReadWrite());
        pass.use(change, rg::sampled(VK_IMAGE_LAYOUT_GENERAL));
        const auto lRead = graph.importImage("taa.light", light_[1u - writeSlotFor(frame)].image,
                                             VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_GENERAL);
        pass.use(lRead, rg::sampled(VK_IMAGE_LAYOUT_GENERAL));
        const auto light = graph.importImage("taa.light", light_[writeSlotFor(frame)].image,
                                             VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_LAYOUT_GENERAL);
        pass.use(light, rg::storageReadWrite());
        pass.use(light, rg::sampled(VK_IMAGE_LAYOUT_GENERAL));
        declareMotionBlur(graph, pass, frame);
    }

    void TaaResolve::declareMotionBlur(rg::RenderGraph& graph, rg::PassBuilder& pass, uint32_t frame) const {
        for (const auto* v : {&tileMax_, &mblurOut_}) {
            if (frame >= v->size() || (*v)[frame].image == VK_NULL_HANDLE) continue;
            const auto h = graph.importImage("taa.mblur", (*v)[frame].image, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                             VK_IMAGE_LAYOUT_GENERAL);
            pass.use(h, rg::storageReadWrite());
            pass.use(h, rg::sampled(VK_IMAGE_LAYOUT_GENERAL));
        }
    }

    void TaaResolve::recordPostFinalize(VkCommandBuffer cb, uint32_t frame, uint32_t imageIndex,
                                        uint32_t width, uint32_t height,
                                        bool sharpen, float sharpenAmount, bool denoised,
                                        const MotionBlur& blur) {
        historyInvalidResolves_ = 2;// the history slots hold the upscaler's picture
        const uint32_t descIdx = frame * imageCount_ + imageIndex;
        const bool     mblur   = blur.shutter > 0.f;
        if (mblur) {
            // Into the swapchain, or the intermediate the sharpen reads.
            recordMotionBlur(cb, frame, sharpen ? postFinalizeMblurOutSets_[frame] : postFinalizeMblurSwapSets_[descIdx],
                             width, height, blur);
            if (!sharpen) return;
            computeBarrier(cb);
        }
        if (sharpen) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, rcasPipe_);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    rcasPipeLayout_, 0, 1,
                                    mblur ? &rcasMbSets_[descIdx]
                                          : &postFinalizeRcasSets_[descIdx],
                                    0, nullptr);
            uint32_t amountBits;
            std::memcpy(&amountBits, &sharpenAmount, sizeof(amountBits));
            const uint32_t rpc[5] = {width, height, amountBits, 0u, denoised ? 1u : 0u};
            vkCmdPushConstants(cb, rcasPipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(rpc), rpc);
            vkCmdDispatch(cb, (width + 7u) / 8u, (height + 7u) / 8u, 1);
        } else {
            // Plain copy — both images are BGRA8 at the same (display)
            // extent, so a direct vkCmdCopyImage is exact and cheap (no
            // compute dispatch, no sampling/filtering).
            VkImageCopy region{};
            region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.srcSubresource.layerCount = 1;
            region.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.dstSubresource.layerCount = 1;
            region.extent = {width, height, 1};
            vkCmdCopyImage(cb, postFinalizeSrcImage_[frame], VK_IMAGE_LAYOUT_GENERAL,
                          postFinalizeDstImage_[imageIndex], VK_IMAGE_LAYOUT_GENERAL,
                          1, &region);
        }
    }

}// namespace threepp::vulkan
