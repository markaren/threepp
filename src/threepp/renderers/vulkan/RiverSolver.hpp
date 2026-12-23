// RiverSolver — River (objects/River.hpp) solved on the GPU (shaders/river.comp, one pipeline a pass).
//
// It needs a device, an allocator and a command buffer and no more of a renderer, as it runs in two places: inside
// VulkanRenderer's frame (the "deform.tet" pass, ahead of the BLAS refits) and on the compute device GLRenderer shares
// memory with (RiverShare). A RiverState is one river: its site, uploaded by its first record(), its state, which stays on
// the device, and rings of host buffers for what the application says each frame and for what it is told. Everything is
// reached by device address, so there are no descriptor sets.

#ifndef THREEPP_VULKAN_RIVERSOLVER_HPP
#define THREEPP_VULKAN_RIVERSOLVER_HPP

#include "VulkanResources.hpp"

#include "threepp/objects/RiverModel.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace threepp::vulkan {

    struct RiverState {
        // One more than the frames in flight: the slot being written is one no frame in flight still reads. And one more
        // report than that: the application reads the newest where it lies.
        static constexpr std::uint32_t kSlots = 3, kReports = kSlots + 1;

        const River*               river = nullptr;// while the frame is put together
        std::weak_ptr<River::Impl> model;
        river::Work                work;
        bool                       due = false;// work holds something

        Buffer fixed; // the site
        Buffer own;   // the state
        Buffer first; // the site on its way to the device, until the frame that takes it there is through
        std::uint64_t firstAt = 0;
        bool          handed  = false;// the CPU has had the river before
        bool          placed  = false;// the state is something

        std::array<Buffer, kSlots>          frame;
        Buffer                              report;
        std::array<Buffer, kReports>        seen;
        std::array<const std::uint32_t*, kReports> seenAs{};// mapped
        std::array<std::uint64_t, kReports> seenAt{};       // the record() that copied it, 0 = read since
        std::uint64_t                       records = 0;
        std::uint32_t                       slot = 0, reportSlot = 0;

        std::array<std::uint64_t, 9> fixedAt{};// addresses, in river.comp's order
        std::array<std::uint64_t, 6> ownAt{};
        std::uint64_t                outPosition = 0, outNormal = 0, outWater = 0, outVelocity = 0;
        std::uint32_t                cells = 0, tiles = 0, vertices = 0;
        std::uint32_t                water = 0, sheet = 0;// which of the two is the current one
    };

    class RiverSolver {

    public:
        RiverSolver(VkDevice device, VmaAllocator allocator, VkPipelineCache cache);
        ~RiverSolver();
        RiverSolver(const RiverSolver&)            = delete;
        RiverSolver& operator=(const RiverSolver&) = delete;

        // The out* addresses are the caller's to fill in: tightly packed floats, 3, 3, 2 and 2 a vertex.
        void create(const River& river, RiverState& state);
        void destroy(RiverState& state);

        // Moves what the application asked for since the last frame into the state.
        static void takeWork(const River& river, RiverState& state);

        // Everything taken, for every river. The caller orders what it writes, through the out* addresses, against its
        // readers. True if it wrote anything.
        bool record(VkCommandBuffer cb, const std::vector<RiverState*>& rivers);

    private:
        static constexpr std::uint32_t kPasses = 8;

        VkDevice                        device_;
        VmaAllocator                    allocator_;
        VkPipelineLayout                layout_ = VK_NULL_HANDLE;
        std::array<VkPipeline, kPasses> passes_{};
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_RIVERSOLVER_HPP
