// HairSolver — Hair (objects/Hair.hpp) moved and turned to the camera on the GPU (shaders/hair.comp).
//
// One pipeline; a HairState is one head of hair: its strands, uploaded by its first record(), what each point has of its own
// from one frame to the next, which stays on the device, and a ring of host buffers for what a frame says. Everything is
// reached by device address, so there are no descriptor sets. The renderer takes the work while it builds the scene and has
// it recorded in the "deform.tet" pass, ahead of the BLAS refits.

#ifndef THREEPP_VULKAN_HAIRSOLVER_HPP
#define THREEPP_VULKAN_HAIRSOLVER_HPP

#include "VulkanResources.hpp"

#include "threepp/objects/HairModel.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace threepp::vulkan {

    struct HairState {
        // One more than the frames in flight: the slot being written is one no frame in flight still reads.
        static constexpr std::uint32_t kSlots = 3;

        std::shared_ptr<Hair::Impl> model;
        bool                        due = false;// model->frame and ->rows are to be recorded

        Buffer        fixed;// the strands
        Buffer        own;  // what the points keep
        Buffer        first;// the strands on their way to the device, until the frame that takes them there is through
        std::uint64_t firstAt = 0, records = 0;
        std::uint64_t restAt = 0, skinAt = 0, threadsAt = 0;

        std::array<Buffer, kSlots> frame;
        std::uint32_t              slot = 0;
        std::uint64_t              outPosition = 0, outNormal = 0;
    };

    class HairSolver {

    public:
        HairSolver(VkDevice device, VmaAllocator allocator, VkPipelineCache cache);
        ~HairSolver();
        HairSolver(const HairSolver&)            = delete;
        HairSolver& operator=(const HairSolver&) = delete;

        // The out* addresses are the caller's to fill in: tightly packed floats, 3 a vertex.
        void create(const Hair& hair, HairState& state);
        void destroy(HairState& state);

        // Moves what the application asked for since the last frame into the state.
        static void takeWork(const Hair& hair, HairState& state);

        // Everything taken, for every head of hair. The caller orders what it writes, through the out* addresses, against
        // its readers.
        void record(VkCommandBuffer cb, const std::vector<HairState*>& hairs);

    private:
        VkDevice         device_;
        VmaAllocator     allocator_;
        VkPipelineLayout layout_ = VK_NULL_HANDLE;
        VkPipeline       pass_   = VK_NULL_HANDLE;
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_HAIRSOLVER_HPP
