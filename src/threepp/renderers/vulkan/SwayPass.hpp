// SwayPass — the GPU side of InstancedMesh::sway: instance_sway.comp and the
// buffers it reads and writes. The renderer (VulkanCoreSway.cpp) keeps the
// swaying entries' inputs and decides, per frame, what has to be written.
//
// Per frame slot: the wind (Globals), host-written, and the entries' rows,
// written by the compute pass and read by the vertex shaders (sway_rows.glsl)
// and by the pass's TLAS patch. A renderer without a swaying mesh binds
// dummyRows(), one row that sways nothing.
//
// The entries' inputs are one device-local buffer for every slot, filled by
// copies the renderer records ahead of the pass. They change only when meshes
// do, and as host-visible copies they would crowd the 256 MiB window of a
// desktop without resizable BAR, pushing the TLAS instances and the draw
// records written every frame into system memory.
#ifndef THREEPP_VULKAN_SWAY_PASS_HPP
#define THREEPP_VULKAN_SWAY_PASS_HPP

#include "threepp/renderers/vulkan/RenderGraph.hpp"
#include "threepp/renderers/vulkan/SwayMotion.hpp"
#include "threepp/renderers/vulkan/VulkanResources.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <vector>

namespace threepp::vulkan {

    class VulkanContext;

    class SwayPass {
    public:
        struct Pc {
            uint32_t mode;
            uint32_t count;
            uint32_t entries;
        };

        SwayPass(VulkanContext& ctx, uint32_t framesInFlight);
        ~SwayPass();
        SwayPass(const SwayPass&) = delete;
        SwayPass& operator=(const SwayPass&) = delete;

        // The inputs hold at least `entries` of them. True when they were made
        // anew, with nothing in them yet; `outgrown` is then the buffer the
        // frames in flight may still read, for the caller to retire.
        bool ensureInputs(uint32_t entries, Buffer& outgrown);
        [[nodiscard]] const Buffer& inputs() const { return inputs_; }
        // Post-fence: this slot's rows hold at least `entries`. True when they
        // were made anew.
        bool ensureRows(uint32_t frame, uint32_t entries);
        [[nodiscard]] sway::Globals* globals(uint32_t frame) { return globalPtrs_[frame]; }
        void flushGlobals(uint32_t frame);
        // Points this slot's set at its buffers and at `instances`, the frame's
        // TLAS instance buffer (null: there is none to patch).
        void prepare(uint32_t frame, VkBuffer instances);

        [[nodiscard]] const Buffer& rows(uint32_t frame) const { return rows_[frame]; }
        [[nodiscard]] VkBuffer      dummyRows() const { return dummy_.handle; }

        // Writes the first `entries` rows (0: they stand), then patches the first
        // `instances` TLAS instances (0: none).
        void record(VkCommandBuffer cb, uint32_t frame, uint32_t entries, uint32_t instances, uint32_t rowCount);
        void declare(rg::RenderGraph& g, rg::PassBuilder& pass, uint32_t frame) const;

    private:
        VulkanContext& ctx_;
        uint32_t       framesInFlight_;
        std::vector<Buffer>         globalBufs_;
        std::vector<sway::Globals*> globalPtrs_;
        Buffer                      inputs_;
        uint32_t                    inputCapacity_ = 0;
        std::vector<Buffer>         rows_;
        std::vector<uint32_t>       rowCapacity_;
        Buffer                      dummy_;
        VkDescriptorSetLayout dsLayout_   = VK_NULL_HANDLE;
        VkPipelineLayout      pipeLayout_ = VK_NULL_HANDLE;
        VkPipeline            pipe_       = VK_NULL_HANDLE;
        VkDescriptorPool      descPool_   = VK_NULL_HANDLE;
        std::vector<VkDescriptorSet> sets_;

        void createPipeline();
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_SWAY_PASS_HPP
