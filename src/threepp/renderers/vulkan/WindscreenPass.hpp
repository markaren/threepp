// WindscreenPass: threepp::Windscreen in the Vulkan renderer.
//
// The pane and its drops draw at the END of the post-TAA overlay pass, inside
// its render-pass instance (its sample count, its depth attachment: the
// cabin in front of the glass hides it). Before that pass the finished
// picture is copied into the backdrop and its mips are built; each drop reads
// the backdrop where its bent ray points (shaders/windscreen_drop.frag).
// Nothing behind the glass is traced, so the view out is the primary view's,
// denoised and stable in motion.
//
// The drops and the film come from the CPU simulation (Windscreen::drops(),
// Windscreen::film()), copied each frame into a host-visible buffer per frame
// in flight behind the panes' parameters. Allocates nothing until a scene shows a windscreen.

#ifndef THREEPP_VULKAN_WINDSCREEN_PASS_HPP
#define THREEPP_VULKAN_WINDSCREEN_PASS_HPP

#include "threepp/objects/Windscreen.hpp"
#include "threepp/renderers/vulkan/VulkanResources.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <vector>

namespace threepp::vulkan {

    class VulkanContext;

    class WindscreenPass {
    public:
        static constexpr uint32_t kMaxPanes = 16;// a ship's bridge has a dozen

        // Mirrors windscreen_common.glsl's Pane (std430).
        struct PaneGpu {
            float model[16];
            float invModel[16];
            float viewProj[16];
            float invViewProj[16];
            float eye[4];
            float shape[4];
            float bend[4];
            float tint[4];
            float cabin[4];
            float viewport[4];
            float outSize[4];
            float misc[4];
        };
        static_assert(sizeof(PaneGpu) == 384, "must match windscreen_common.glsl's Pane");

        struct Pane {
            PaneGpu                               gpu{};
            const std::vector<Windscreen::Drop>* drops = nullptr;
            const std::vector<std::uint32_t>*    film  = nullptr;// Windscreen::film()
            uint32_t                             filmColumns = 0, filmRows = 0;
        };

        WindscreenPass(VulkanContext& ctx, uint32_t framesInFlight, RetireImageFn retireImage,
                       RetireBufferFn retireBuffer);
        ~WindscreenPass();
        WindscreenPass(const WindscreenPass&)            = delete;
        WindscreenPass& operator=(const WindscreenPass&) = delete;

        // The pipelines, for the overlay pass's attachments (built once; the
        // overlay's sample count is fixed for the run).
        void ensurePipelines(VkFormat colorFormat, VkSampleCountFlagBits samples);
        [[nodiscard]] bool ready() const { return paneLayout_ != VK_NULL_HANDLE && dropPipe_ != VK_NULL_HANDLE; }

        // The backdrop at the output extent (retired and rebuilt on a resize).
        void resize(uint32_t width, uint32_t height);
        [[nodiscard]] const Image2D& backdrop() const { return backdrop_; }

        // This frame's panes (at most kMaxPanes) into the water buffer, and the
        // descriptors pointed at the backdrop and the G-buffer depth (a view in
        // DEPTH_STENCIL_READ_ONLY_OPTIMAL). False when there is nothing to draw.
        bool prepare(uint32_t frame, const std::vector<Pane>& panes, VkImageView gbufDepth);

        // Outside any render pass, the swapchain in TRANSFER_SRC_OPTIMAL: copy it
        // into the backdrop and build the mips. Leaves the backdrop in
        // SHADER_READ_ONLY_OPTIMAL for the fragment stage.
        void recordBackdrop(VkCommandBuffer cb, VkImage swapImage, uint32_t width, uint32_t height);

        // Inside the overlay pass (viewport and scissor already set): the panes'
        // tint, the film of water on them, then their drops.
        void recordDraw(VkCommandBuffer cb, uint32_t frame);

    private:
        void createLayouts();
        void ensureWater(uint32_t frame, VkDeviceSize bytes);

        VulkanContext& ctx_;
        uint32_t       framesInFlight_;
        RetireImageFn  retireImage_;
        RetireBufferFn retireBuffer_;

        VkSampler             linear_  = VK_NULL_HANDLE;// the backdrop: trilinear, clamped
        VkSampler             nearest_ = VK_NULL_HANDLE;// the G-buffer depth
        VkDescriptorSetLayout dsLayout_   = VK_NULL_HANDLE;
        VkPipelineLayout      paneLayout_ = VK_NULL_HANDLE;
        VkDescriptorPool      pool_       = VK_NULL_HANDLE;
        std::vector<VkDescriptorSet> sets_;
        VkPipeline            panePipe_ = VK_NULL_HANDLE;
        VkPipeline            filmPipe_ = VK_NULL_HANDLE;
        VkPipeline            dropPipe_ = VK_NULL_HANDLE;

        Image2D backdrop_{};

        struct Water {
            Buffer       buffer{};
            void*        mapped   = nullptr;
            VkDeviceSize capacity = 0;
            uint64_t     backdropSerial = 0, depthSerial = 0;
            VkBuffer     boundBuffer = VK_NULL_HANDLE;
        };
        std::vector<Water> water_;

        struct Draw {
            uint32_t pane = 0, first = 0, count = 0;
            uint32_t film = 0, columns = 0, rows = 0;// the film's first word in the water buffer, and its grid
        };
        std::vector<std::vector<Draw>> draws_;// per frame in flight
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_WINDSCREEN_PASS_HPP
