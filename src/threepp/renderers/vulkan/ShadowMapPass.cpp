#include "threepp/renderers/vulkan/ShadowMapPass.hpp"

#include "threepp/renderers/vulkan/DescriptorShadow.hpp"
#include "threepp/renderers/vulkan/TransientPool.hpp"
#include "threepp/renderers/vulkan/VulkanContext.hpp"
#include "threepp/renderers/vulkan/shaders/vulkan_shared.h"// kMaxMaterialTextures

#include "VulkanGpuLayouts.hpp"// GpuShadowMapsUbo, DrawInfoGpu

#include <algorithm>
#include <cstring>
#include <string>

namespace threepp::vulkan {

    ShadowDepthArray createShadowDepthArray(VulkanContext& ctx, uint32_t size, uint32_t layers, bool cube,
                                            bool renderable, const char* name, TransientPool* pool,
                                            TransientSpan span, uint32_t slots) {
        ShadowDepthArray a;
        a.size   = size;
        a.layers = layers;
        a.cube   = cube;

        VkImageCreateInfo ici{};
        ici.sType       = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.flags       = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0u;
        ici.imageType   = VK_IMAGE_TYPE_2D;
        ici.format      = VK_FORMAT_D32_SFLOAT;
        ici.extent      = {size, size, 1};
        ici.mipLevels   = 1;
        ici.arrayLayers = layers;
        ici.samples     = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling      = VK_IMAGE_TILING_OPTIMAL;
        // DEPTH_STENCIL_ATTACHMENT either way: the layout the maps are sampled
        // in (DEPTH_STENCIL_READ_ONLY) requires it. TRANSFER both ways: a
        // dummy is cleared, a cascade is copied to and from the static cache.
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        check(createImageMaybePooled(ctx.allocator(), pool, span, slots, ici, &a.image, &a.alloc),
              "vmaCreateImage(shadow map)");

        VkImageViewCreateInfo vci{};
        vci.sType                       = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image                       = a.image;
        vci.viewType                    = cube ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        vci.format                      = VK_FORMAT_D32_SFLOAT;
        vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        vci.subresourceRange.levelCount = 1;
        vci.subresourceRange.layerCount = layers;
        check(createImageView(ctx.device(), &vci, nullptr, &a.view), "createImageView(shadow map)");
        if (renderable) {
            a.layerViews.resize(layers);
            for (uint32_t l = 0; l < layers; ++l) {
                VkImageViewCreateInfo lci            = vci;
                lci.viewType                         = VK_IMAGE_VIEW_TYPE_2D;
                lci.subresourceRange.baseArrayLayer  = l;
                lci.subresourceRange.layerCount      = 1;
                check(createImageView(ctx.device(), &lci, nullptr, &a.layerViews[l]),
                      "createImageView(shadow map layer)");
            }
        }
        if (name) {
            ctx.setObjectName(a.image, name);
            ctx.setObjectName(a.view, name);
        }
        return a;
    }

    void destroyShadowDepthArray(VulkanContext& ctx, ShadowDepthArray& a) {
        for (VkImageView v : a.layerViews) {
            unregisterImageView(v);
            vkDestroyImageView(ctx.device(), v, nullptr);
        }
        if (a.view) {
            unregisterImageView(a.view);
            vkDestroyImageView(ctx.device(), a.view, nullptr);
        }
        if (a.image && !TransientPool::release(a.image)) vmaDestroyImage(ctx.allocator(), a.image, a.alloc);
        a = {};
    }

    ShadowMapPass::ShadowMapPass(VulkanContext& ctx, uint32_t framesInFlight, VkDescriptorSetLayout rasterLayout,
                                 TransientPool* pool, uint32_t view, std::function<void(Image2D&&)> retireImage)
        : ctx_(ctx), transient_(pool), view_(view), retireImage_(std::move(retireImage)), slots_(framesInFlight) {
        // The raster set's shape (VulkanCorePipelines: camera UBO, motion
        // matrices, materials, the bindless albedo maps, DrawInfo, the
        // GeometryDescs, the sway rows); the shadow shaders read 2 to 6.
        VkDescriptorPoolSize sizes[3]{};
        sizes[0].type            = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        sizes[0].descriptorCount = framesInFlight;
        sizes[1].type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        sizes[1].descriptorCount = framesInFlight * 5u;
        sizes[2].type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        sizes[2].descriptorCount = framesInFlight * kMaxMaterialTextures;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = framesInFlight;
        dpci.poolSizeCount = 3;
        dpci.pPoolSizes    = sizes;
        check(vkCreateDescriptorPool(ctx_.device(), &dpci, nullptr, &pool_), "vkCreateDescriptorPool(shadow maps)");
        for (auto& s : slots_) {
            VkDescriptorSetAllocateInfo ai{};
            ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            ai.descriptorPool     = pool_;
            ai.descriptorSetCount = 1;
            ai.pSetLayouts        = &rasterLayout;
            check(vkAllocateDescriptorSets(ctx_.device(), &ai, &s.rasterSet), "vkAllocateDescriptorSets(shadow maps)");
            s.ubo = createBuffer(ctx_.allocator(), ctx_.device(), sizeof(impl::GpuShadowMapsUbo),
                                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
                                 VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                         VMA_ALLOCATION_CREATE_MAPPED_BIT);
            VmaAllocationInfo info{};
            vmaGetAllocationInfo(ctx_.allocator(), s.ubo.alloc, &info);
            s.uboMapped = info.pMappedData;
            std::memset(s.uboMapped, 0, sizeof(impl::GpuShadowMapsUbo));
            flushHostWrites(ctx_.allocator(), s.ubo.alloc);
        }
    }

    ShadowMapPass::~ShadowMapPass() {
        for (auto& s : slots_) {
            freeImages(s);
            destroyBuffer(ctx_.allocator(), s.ubo);
            destroyBuffer(ctx_.allocator(), s.drawInfo);
            destroyBuffer(ctx_.allocator(), s.cmds);
            if (s.rasterSet) forgetDescriptorSet(s.rasterSet);
        }
        destroyShadowDepthArray(ctx_, cache);
        destroyShadowDepthArray(ctx_, spotCache);
        destroyShadowDepthArray(ctx_, pointCache);
        if (pool_) vkDestroyDescriptorPool(ctx_.device(), pool_, nullptr);
    }

    void ShadowMapPass::freeImages(Slot& s) {
        destroyShadowDepthArray(ctx_, s.cascades);
        destroyShadowDepthArray(ctx_, s.spots);
        destroyShadowDepthArray(ctx_, s.points);
        s.sizes = {};
    }

    // A cache has no per-layer views and its own allocation, so it is an
    // Image2D as far as the retire queue's destroy goes.
    void ShadowMapPass::retireCache(ShadowDepthArray& c) {
        Image2D img;
        img.image = c.image;
        img.alloc = c.alloc;
        img.view  = c.view;
        retireImage_(std::move(img));
        c = {};
    }

    void ShadowMapPass::ensure(uint32_t frame, const Sizes& sizes) {
        Slot& s = slots_[frame];
        if (s.gen != 0 && s.sizes == sizes) return;
        freeImages(s);
        const std::string   tag   = "shadowMaps[" + std::to_string(frame) + "]";
        const TransientSpan span  = transientSpan(TransientPhase::Gbuffer, TransientPhase::Filter, view_);
        const uint32_t      slots = transientSlot(frame);
        if (sizes.cascades > 0)
            s.cascades = createShadowDepthArray(ctx_, sizes.cascadeSize, sizes.cascades, false, true,
                                                (tag + ".cascades").c_str(), transient_, span, slots);
        if (sizes.spots > 0)
            s.spots = createShadowDepthArray(ctx_, sizes.spotSize, sizes.spots, false, true, (tag + ".spots").c_str(),
                                             transient_, span, slots);
        if (sizes.points > 0)
            s.points = createShadowDepthArray(ctx_, sizes.pointSize, 6u * sizes.points, true, true,
                                              (tag + ".points").c_str(), transient_, span, slots);
        s.sizes = sizes;
        s.gen   = ++genCounter_;
        // The static cache follows the cascades' size and count; a change
        // drops every frozen box. The caches are shared by the slots, and the
        // fence waited for is this slot's only: the old image is retired.
        if (cache.size != sizes.cascadeSize || cache.layers != sizes.cascades) {
            retireCache(cache);
            cacheReady_ = false;
            invalidateCache();
            if (sizes.cascades > 0) {
                cache = createShadowDepthArray(ctx_, sizes.cascadeSize, sizes.cascades, false, false,
                                               "shadowMaps.cache");
            }
        }
        // The lamps' caches follow their arrays the same way.
        if (spotCache.size != sizes.spotSize || spotCache.layers != sizes.spots) {
            retireCache(spotCache);
            spotCacheReady_ = false;
            spotCacheState.assign(sizes.spots, {});
            if (sizes.spots > 0) {
                spotCache = createShadowDepthArray(ctx_, sizes.spotSize, sizes.spots, false, false,
                                                   "shadowMaps.spotCache");
            }
        }
        if (pointCache.size != sizes.pointSize || pointCache.layers != 6u * sizes.points) {
            retireCache(pointCache);
            pointCacheReady_ = false;
            pointFaceCacheState.assign(6u * sizes.points, {});
            if (sizes.points > 0) {
                pointCache = createShadowDepthArray(ctx_, sizes.pointSize, 6u * sizes.points, false, false,
                                                    "shadowMaps.pointCache");
            }
        }
    }

    bool ShadowMapPass::ensureDrawCapacity(uint32_t frame, uint32_t draws, uint32_t cmds) {
        Slot&              s     = slots_[frame];
        const VkDeviceSize need  = VkDeviceSize(std::max(draws, 1u)) * sizeof(impl::DrawInfoGpu);
        const VkDeviceSize needC = VkDeviceSize(std::max(cmds, 1u)) * sizeof(VkDrawIndirectCommand);
        if (s.cmds.size < needC) {
            destroyBuffer(ctx_.allocator(), s.cmds);
            s.cmds = createBuffer(ctx_.allocator(), ctx_.device(), std::max(needC, s.cmds.size * 2u),
                                  VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
                                  VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                          VMA_ALLOCATION_CREATE_MAPPED_BIT);
        }
        if (s.drawInfo.size >= need) return false;
        destroyBuffer(ctx_.allocator(), s.drawInfo);
        s.drawInfo = createBuffer(ctx_.allocator(), ctx_.device(), std::max(need, s.drawInfo.size * 2u),
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
                                  VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                          VMA_ALLOCATION_CREATE_MAPPED_BIT);
        VkDescriptorBufferInfo info{};
        info.buffer = s.drawInfo.handle;
        info.range  = VK_WHOLE_SIZE;
        VkWriteDescriptorSet w{};
        w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet          = s.rasterSet;
        w.dstBinding      = 4;
        w.descriptorCount = 1;
        w.descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo     = &info;
        updateDescriptorSets(ctx_.device(), 1, &w, 0, nullptr);
        return true;
    }

    void ShadowMapPass::writeRasterMaterials(uint32_t frame, VkBuffer materials, VkBuffer geometryDescs,
                                             VkBuffer swayRows, const VkDescriptorImageInfo* matTex,
                                             uint32_t matTexCount) {
        Slot&                  s = slots_[frame];
        VkDescriptorBufferInfo mats{};
        mats.buffer = materials;
        mats.range  = VK_WHOLE_SIZE;
        VkDescriptorBufferInfo geoms{};
        geoms.buffer = geometryDescs;
        geoms.range  = VK_WHOLE_SIZE;
        VkDescriptorBufferInfo sway{};
        sway.buffer = swayRows;
        sway.range  = VK_WHOLE_SIZE;
        VkWriteDescriptorSet w[4]{};
        w[0].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[0].dstSet          = s.rasterSet;
        w[0].dstBinding      = 2;
        w[0].descriptorCount = 1;
        w[0].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[0].pBufferInfo     = &mats;
        w[1].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[1].dstSet          = s.rasterSet;
        w[1].dstBinding      = 5;
        w[1].descriptorCount = 1;
        w[1].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[1].pBufferInfo     = &geoms;
        w[2].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[2].dstSet          = s.rasterSet;
        w[2].dstBinding      = 6;
        w[2].descriptorCount = 1;
        w[2].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[2].pBufferInfo     = &sway;
        uint32_t n           = 3;
        if (matTex) {
            w[3].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[3].dstSet          = s.rasterSet;
            w[3].dstBinding      = 3;
            w[3].descriptorCount = matTexCount;
            w[3].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w[3].pImageInfo      = matTex;
            n                    = 4;
            s.matTexWritten      = true;
        }
        updateDescriptorSets(ctx_.device(), n, w, 0, nullptr);
    }

    void ShadowMapPass::record(VkCommandBuffer cb, uint32_t frame, VkPipeline depthOnly, VkPipeline alphaTest,
                               VkPipelineLayout layout) {
        const Slot& s = slots_[frame];
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, depthOnly);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &s.rasterSet, 0, nullptr);
        vkCmdSetDepthBias(cb, depthBiasConstant, 0.f, depthBiasSlope);
        constexpr VkCullModeFlags kCull[3] = {VK_CULL_MODE_BACK_BIT, VK_CULL_MODE_FRONT_BIT, VK_CULL_MODE_NONE};
        constexpr VkDeviceSize    kStride  = sizeof(VkDrawIndirectCommand);
        constexpr VkPipelineStageFlags2 kTests =
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        constexpr VkAccessFlags2 kDepthRW =
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        // One layer of a depth array between two layouts, with the stage and
        // access masks of what came before and what follows.
        const auto layerBarrier = [&](VkImage img, uint32_t layer, VkImageLayout from, VkImageLayout to,
                                      VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                                      VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess, uint32_t layers = 1) {
            VkImageMemoryBarrier2 b{};
            b.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            b.srcStageMask                    = srcStage;
            b.srcAccessMask                   = srcAccess;
            b.dstStageMask                    = dstStage;
            b.dstAccessMask                   = dstAccess;
            b.oldLayout                       = from;
            b.newLayout                       = to;
            b.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
            b.image                           = img;
            b.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_DEPTH_BIT;
            b.subresourceRange.levelCount     = 1;
            b.subresourceRange.baseArrayLayer = layer;
            b.subresourceRange.layerCount     = layers;
            VkDependencyInfo dep{};
            dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers    = &b;
            vkCmdPipelineBarrier2(cb, &dep);
        };
        // One square layer, depth aspect, between two arrays of the same size.
        const auto copyLayer = [&](VkImage src, uint32_t srcLayer, VkImageLayout srcLayout, VkImage dst,
                                   uint32_t dstLayer, VkImageLayout dstLayout, uint32_t size) {
            VkImageCopy rg{};
            rg.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, srcLayer, 1};
            rg.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, dstLayer, 1};
            rg.extent         = {size, size, 1};
            vkCmdCopyImage(cb, src, srcLayout, dst, dstLayout, 1, &rg);
        };
        // Each cache's one-time move to GENERAL, where it stays.
        const auto readyCache = [&](const ShadowDepthArray& c, bool& ready) {
            if (c.image == VK_NULL_HANDLE || ready) return;
            layerBarrier(c.image, 0, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                         VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT, c.layers);
            ready = true;
        };
        readyCache(cache, cacheReady_);
        readyCache(spotCache, spotCacheReady_);
        readyCache(pointCache, pointCacheReady_);

        for (size_t li = 0; li < layers.size(); ++li) {
            const Layer&            L   = layers[li];
            const ShadowDepthArray& arr = L.target == Target::Cascade ? s.cascades
                                        : L.target == Target::Spot    ? s.spots
                                                                      : s.points;
            if (L.layer >= arr.layerViews.size()) continue;
            const LayerDraws* ld = li < layerGroups.size() ? &layerGroups[li] : nullptr;
            // The cache this layer's static depth lives in, by target.
            const ShadowDepthArray& cacheArr = L.target == Target::Cascade ? cache
                                             : L.target == Target::Spot    ? spotCache
                                                                           : pointCache;
            Mode mode = L.mode;
            if (mode != Mode::Draw && (cacheArr.image == VK_NULL_HANDLE || L.cacheLayer >= cacheArr.layers))
                mode = Mode::Draw;

            // A point face is drawn without the raster's y flip, so the cube's
            // faces land in the orientation the hardware cube lookup expects;
            // that mirrors the winding too.
            const bool face = L.target == Target::PointFace;
            vkCmdSetFrontFace(cb, face ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);
            struct {
                float    vp[16];
                uint32_t info[4];
            } pc{};
            std::memcpy(pc.vp, L.vp, sizeof(pc.vp));
            pc.info[0] = face ? 1u : 0u;
            vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);

            const auto beginPass = [&](bool clear) {
                VkRenderingAttachmentInfo depth{};
                depth.sType                   = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                depth.imageView               = arr.layerViews[L.layer];
                depth.imageLayout             = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                depth.loadOp                  = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                depth.storeOp                 = VK_ATTACHMENT_STORE_OP_STORE;
                depth.clearValue.depthStencil = {0.f, 0u};// reverse-Z: far
                VkRenderingInfo ri{};
                ri.sType             = VK_STRUCTURE_TYPE_RENDERING_INFO;
                ri.renderArea.extent = {arr.size, arr.size};
                ri.layerCount        = 1;
                ri.pDepthAttachment  = &depth;
                vkCmdBeginRendering(cb, &ri);
                VkViewport vp{};
                vp.width    = float(arr.size);
                vp.height   = float(arr.size);
                vp.maxDepth = 1.f;
                vkCmdSetViewport(cb, 0, 1, &vp);
                VkRect2D sc{};
                sc.extent = {arr.size, arr.size};
                vkCmdSetScissor(cb, 0, 1, &sc);
            };
            // The groups of one list: depth-only ones on the depthOnly
            // pipeline, alpha-tested ones (3-5) on alphaTest; the bound
            // pipeline is tracked across the layer's lists and restored at
            // its end. Both pipelines share the layout and the dynamic state.
            bool       alphaBound = false;
            const auto drawGroups = [&](const std::array<Group, kGroups>& groups) {
                for (uint32_t b = 0; b < kGroups; ++b) {
                    const Group& g = groups[b];
                    if (g.count == 0u) continue;
                    const bool wantAlpha = b >= 3u;
                    if (wantAlpha != alphaBound) {
                        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, wantAlpha ? alphaTest : depthOnly);
                        alphaBound = wantAlpha;
                    }
                    vkCmdSetCullMode(cb, kCull[b % 3u]);
                    vkCmdDrawIndirect(cb, s.cmds.handle, VkDeviceSize(g.offset) * kStride, g.count,
                                      static_cast<uint32_t>(kStride));
                }
            };

            if (L.skip) {
                beginPass(true);
                vkCmdEndRendering(cb);
                continue;
            }
            if (mode == Mode::Draw) {
                beginPass(true);
                if (ld) {
                    drawGroups(ld->stat);
                    drawGroups(ld->dyn);
                }
                vkCmdEndRendering(cb);
            } else if (mode == Mode::Rebuild) {
                // The static casters, kept in the cache; the moving ones on top.
                beginPass(true);
                if (ld) drawGroups(ld->stat);
                vkCmdEndRendering(cb);
                layerBarrier(arr.image, L.layer, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, kTests, kDepthRW, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_ACCESS_2_TRANSFER_READ_BIT);
                copyLayer(arr.image, L.layer, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cacheArr.image, L.cacheLayer,
                          VK_IMAGE_LAYOUT_GENERAL, arr.size);
                layerBarrier(arr.image, L.layer, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_ACCESS_2_TRANSFER_READ_BIT, kTests, kDepthRW);
                beginPass(false);
                if (ld) drawGroups(ld->dyn);
                vkCmdEndRendering(cb);
            } else {
                // Cached: the static casters' depth copied in, the moving ones
                // drawn on top. The graph left the layer in DEPTH_ATTACHMENT.
                layerBarrier(arr.image, L.layer, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, kTests, kDepthRW, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_ACCESS_2_TRANSFER_WRITE_BIT);
                copyLayer(cacheArr.image, L.cacheLayer, VK_IMAGE_LAYOUT_GENERAL, arr.image, L.layer,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, arr.size);
                layerBarrier(arr.image, L.layer, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_ACCESS_2_TRANSFER_WRITE_BIT, kTests, kDepthRW);
                beginPass(false);
                if (ld) drawGroups(ld->dyn);
                vkCmdEndRendering(cb);
            }
            if (alphaBound) vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, depthOnly);
        }
    }

}// namespace threepp::vulkan

