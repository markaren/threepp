// SoftMeshSolver — SoftMesh (objects/SoftMesh.hpp) solved on the GPU, inside the frame.
//
// One SoftMeshSolver is the pipelines (shaders/soft_mesh.comp, soft_mesh_fit.comp, soft_mesh_touch.comp); a
// SoftMeshState is one body: its cage, uploaded when it is new, its state, which stays on the device, and a ring of host
// buffers for what the application says each frame. Everything is reached by device address, so there are no descriptor
// sets. When a blade has changed the cage, the new one goes up in the frame's own commands, and each of its nodes and
// tetrahedra takes its state over from the one it was.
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
#include <functional>
#include <utility>
#include <vector>

namespace threepp::vulkan {

    class VulkanContext;

    struct SoftMeshState {
        // One more than the frames in flight: the slot being written is one no frame in flight still reads.
        static constexpr std::uint32_t kSlots = 3;

        SoftMesh* mesh = nullptr;
        Buffer    fixed;              // the cage
        std::array<Buffer, 2> kept;   // the state; the other one is what it was before the cage changed last
        std::uint32_t         now = 0;// which
        Buffer    scratch;            // what the passes of a frame hand to each other
        std::array<Buffer, kSlots>        frame;// SoftGlobals, then what the frame says
        std::array<Buffer, kSlots>        cage; // a changed cage on its way into `fixed`
        std::array<Buffer, kSlots>        seen; // the nodes' positions, copied out for SoftMesh::nodes()
        std::array<std::uint64_t, kSlots> seenAt{};// the record() that copied them, 0 = read since
        std::array<std::uint64_t, kSlots> seenCage{};// and the cage they are of (cages)
        std::uint64_t                     records = 0;
        std::uint32_t                     slot = 0;
        std::array<std::uint64_t, 16>     fixedAt{};// addresses, in SoftGlobals' order
        std::array<std::array<std::uint64_t, 4>, 2> keptAt{};
        std::array<std::uint64_t, 11>     scratchAt{};
        // Where the surface goes. outPos2 is for what a blade laid bare, outPrev where it was a frame ago; 0: not wanted.
        std::uint64_t                     outPos = 0, outNrm = 0, outPos2 = 0, outNrm2 = 0, outPrev = 0, outPrev2 = 0;
        std::uint32_t                     nodes = 0, tets = 0, parts = 0, vertices = 0, balls = 0;
        std::uint32_t                     outer = 0, cells = 0, points = 0, slots = 0, pairRoom = 0;
        std::array<std::size_t, 5>        room{};// nodes, tets, parts, balls, points there is memory for
        std::uint32_t                     version = 0;// the cage it has (SoftMesh::Impl::version)
        std::uint64_t                     cages = 0;  // it has had
        std::vector<std::vector<std::uint32_t>> nodeWas;// the last of them: what each node was in the one before
        std::vector<std::pair<Buffer, std::uint64_t>> old;// buffers outgrown, and when
        // For a body that can be cut: how long it has run, and where its nodes were lately, by the numbers they have now.
        struct Past {
            double                    time;
            std::vector<softmesh::F4> x;
        };
        double                            clock = 0;
        std::array<double, kSlots>        seenTime{};
        std::vector<Past>                 past;
        bool                              blank = true;   // scratch is new
        bool                              started = false;// its state has been put somewhere
        std::vector<softmesh::Step>       steps;          // to record
        std::size_t                       stepsCut = 0;   // of them, those cut() has seen
    };

    class SoftMeshSolver {

    public:
        explicit SoftMeshSolver(VulkanContext& ctx);
        ~SoftMeshSolver();
        SoftMeshSolver(const SoftMeshSolver&)            = delete;
        SoftMeshSolver& operator=(const SoftMeshSolver&) = delete;

        // outPos and the others like it are the caller's to fill in, before every record().
        void create(SoftMesh& mesh, SoftMeshState& state);
        void destroy(SoftMeshState& state);

        // Moves what the application asked for since the last frame into the state.
        static void takeSteps(SoftMesh& mesh, SoftMeshState& state);

        // Takes a body's steps and cuts it where their blades go, before the scene looks at its geometry: that is not the same
        // object afterwards if it has outgrown it. `finishFrame` waits for the frame before last, and is only called when a
        // blade is near. True if it was cut.
        bool cut(SoftMesh& mesh, SoftMeshState& state, const std::function<void()>& finishFrame);

        // Everything taken, for every body. Reads and writes nothing outside the states but outPos and outNrm; the
        // caller orders those against their readers.
        void record(VkCommandBuffer cb, const std::vector<SoftMeshState*>& bodies);

    private:
        VulkanContext&   ctx_;
        VkPipelineLayout layout_ = VK_NULL_HANDLE;
        VkPipeline       pass_ = VK_NULL_HANDLE, fit_ = VK_NULL_HANDLE, touch_ = VK_NULL_HANDLE;

        // Makes room for the cage the mesh has now, and lays it out. Packs it for the upload.
        // `moves`: its nodes have other numbers. True if the state has to be carried over, for that or for want of room.
        bool fit(SoftMeshState& state, std::vector<std::uint8_t>& bytes, bool moves);
        // Takes what record() copied out, up to that one of them.
        void learn(SoftMeshState& state, std::uint64_t upTo);
        static bool guess(SoftMeshState& state);
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_SOFTMESHSOLVER_HPP
