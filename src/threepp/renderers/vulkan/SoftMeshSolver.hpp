// SoftMeshSolver — SoftMesh (objects/SoftMesh.hpp) solved on the GPU, inside the frame.
//
// One SoftMeshSolver is the two pipelines (shaders/soft_mesh.comp, soft_mesh_fit.comp); a SoftMeshState is one body:
// its cage, uploaded once, its state, which stays on the device, and a ring of host buffers for what the application
// says each frame. Everything is reached by device address, so there are no descriptor sets.
//
// The renderer takes a body's queued steps while it builds the scene (takeSteps) and has them all recorded in the
// "deform.tet" pass, ahead of the BLAS refits: record() ends with the surface written into the vertex and normal
// buffers the mesh is drawn from. Bodies are solved side by side, one barrier for all of them between the passes.

#ifndef THREEPP_VULKAN_SOFTMESHSOLVER_HPP
#define THREEPP_VULKAN_SOFTMESHSOLVER_HPP

#include "VulkanResources.hpp"

#include "threepp/objects/SoftMeshModel.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <vector>

namespace threepp::vulkan {

    class VulkanContext;

    struct SoftMeshState {
        // One more than the frames in flight: the slot being written is one no frame in flight still reads.
        static constexpr std::uint32_t kSlots = 3;

        SoftMesh* mesh = nullptr;
        Buffer    fixed;// the cage
        Buffer    own;  // the state
        std::array<Buffer, kSlots>        frame;// SoftGlobals, then what the frame says
        std::array<Buffer, kSlots>        seen; // the nodes' positions, copied out for SoftMesh::nodes()
        std::array<std::uint64_t, kSlots> seenAt{};// the record() that copied them, 0 = read since
        std::uint64_t                     records = 0;
        std::uint32_t                     slot = 0;
        std::array<std::uint64_t, 15>     fixedAt{};// addresses, in SoftGlobals' order
        std::array<std::uint64_t, 10>     ownAt{};
        std::uint64_t                     outPos = 0, outNrm = 0;
        std::uint32_t                     nodes = 0, tets = 0, parts = 0, vertices = 0, balls = 0;
        bool                              started = false;// its state has been put somewhere
        std::vector<softmesh::Step>       steps;          // to record
    };

    class SoftMeshSolver {

    public:
        explicit SoftMeshSolver(VulkanContext& ctx);
        ~SoftMeshSolver();
        SoftMeshSolver(const SoftMeshSolver&)            = delete;
        SoftMeshSolver& operator=(const SoftMeshSolver&) = delete;

        // The cage's arrays packed into `bytes`, for the caller to upload into state.fixed; the state's own buffer is
        // made here. outPos and outNrm are the caller's to fill in.
        void create(SoftMesh& mesh, SoftMeshState& state, std::vector<std::uint8_t>& bytes);
        void destroy(SoftMeshState& state);

        // Moves what the application asked for since the last frame into the state.
        static void takeSteps(SoftMesh& mesh, SoftMeshState& state);

        // Everything taken, for every body. Reads and writes nothing outside the states but outPos and outNrm; the
        // caller orders those against their readers.
        void record(VkCommandBuffer cb, const std::vector<SoftMeshState*>& bodies);

    private:
        VulkanContext&   ctx_;
        VkPipelineLayout layout_ = VK_NULL_HANDLE;
        VkPipeline       pass_ = VK_NULL_HANDLE, fit_ = VK_NULL_HANDLE;
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_SOFTMESHSOLVER_HPP
