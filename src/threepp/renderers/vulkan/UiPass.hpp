// UiPass — draws a ui::DrawList (threepp/ui) over the finished frame: one
// instanced quad per primitive, the shapes in ui_shapes.glsl.

#ifndef THREEPP_VULKAN_UI_PASS_HPP
#define THREEPP_VULKAN_UI_PASS_HPP

#include "threepp/renderers/vulkan/OverlayPass.hpp"
#include "threepp/renderers/vulkan/VulkanFrameTypes.hpp"
#include "threepp/renderers/vulkan/VulkanResources.hpp"
#include "threepp/ui/DrawList.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace threepp::vulkan {

    class VulkanContext;

    class UiPass {

    public:
        // The callbacks are OverlayPass's: uploads are recorded into the frame,
        // and what a frame in flight may still use goes to the retire queue.
        UiPass(VulkanContext& ctx, uint32_t framesInFlight, OverlayPass::SampledImageCreator uploadFn,
               RetireImageFn retireFn, RetireBufferFn retireBufferFn);
        ~UiPass();
        UiPass(const UiPass&) = delete;
        UiPass& operator=(const UiPass&) = delete;

        // Once per frame, after the slot's fence. The slot after the last frame
        // in flight is for draws outside any frame (the caller waits for those).
        void beginFrame(uint32_t frame);

        // Draws over the whole of swapchain image `imageIndex`, which is in
        // `layout` before and after.
        void record(VkCommandBuffer cb, uint32_t frame, uint32_t imageIndex, VkImageLayout layout,
                    const ui::DrawList& list);

        [[nodiscard]] uint32_t outsideSlot() const { return static_cast<uint32_t>(slots_.size()) - 1; }

    private:
        // Pictures of different textures in one frame; each takes a descriptor set.
        static constexpr uint32_t kMaxSets = 256;

        struct Slot {
            VkDescriptorPool pool = VK_NULL_HANDLE;
            uint32_t setsUsed = 0;
            Buffer instances;
            VkDeviceSize used = 0;
        };

        struct Picture {
            Image2D image{};
            unsigned int version = 0;
            uint32_t width = 0, height = 0;
            std::weak_ptr<Texture> alive;
        };

        VulkanContext& ctx_;
        OverlayPass::SampledImageCreator uploadFn_;
        RetireImageFn retireFn_;
        RetireBufferFn retireBufferFn_;

        VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
        VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
        VkPipeline pipeline_ = VK_NULL_HANDLE;
        std::vector<Slot> slots_;

        // One per interface: a window may carry several.
        struct Atlas {
            Image2D image{};
            unsigned int version = 0, generation = 0;
            std::weak_ptr<ui::GlyphAtlas> alive;
        };
        std::unordered_map<const ui::GlyphAtlas*, Atlas> atlases_;
        std::unordered_map<const Texture*, Picture> pictures_;

        void createPipeline();
        const Image2D* ensureAtlas(VkCommandBuffer cb, const std::shared_ptr<ui::GlyphAtlas>& atlas);
        const Image2D* ensurePicture(VkCommandBuffer cb, const std::shared_ptr<Texture>& texture);
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_UI_PASS_HPP
