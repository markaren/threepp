// RiverShare — the rivers GLRenderer draws, solved on the same GPU through Vulkan compute (RiverSolver).
//
// It keeps a compute-only device of its own on the GPU the OpenGL context runs on. A river's solver writes its vertices
// into memory OpenGL has imported, and a copy on the GPU takes them into the buffers the mesh is drawn from; nothing goes
// by way of the CPU. examples/vulkan/vulkan_gl_interop.cpp shows the same thing on its own, step by step.

#ifndef THREEPP_VULKAN_RIVERSHARE_HPP
#define THREEPP_VULKAN_RIVERSHARE_HPP

#include <array>
#include <memory>

namespace threepp {
    class River;
}

namespace threepp::vulkan {

    class RiverShare {

    public:
        // Null where the GPU of the current context, or its driver, cannot share memory with Vulkan. Then the log says why,
        // and River::solve() is what is left.
        static std::unique_ptr<RiverShare> create();
        // With the context current that was at create().
        ~RiverShare();
        RiverShare(const RiverShare&)            = delete;
        RiverShare& operator=(const RiverShare&) = delete;

        // Runs what the river's step() asked for since the last call. `buffers`: the OpenGL buffers of its position,
        // normal, uv and uv2, tightly packed floats. OpenGL finds them written in whatever it is told to draw next.
        void solve(const River& river, const std::array<unsigned, 4>& buffers);

    private:
        struct Impl;
        explicit RiverShare(std::unique_ptr<Impl> impl);
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_RIVERSHARE_HPP
