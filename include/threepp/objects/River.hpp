// Running water: a brook, a rapid, a mill pond with its sluice, a fall. It is simulated, not animated: give it a bed and
// let water in, and it finds its own way, backs up behind what is in it, breaks white where it drops and pours over ledges.
//
//   River::Site site;
//   site.x0 = -20, site.z0 = -40, site.width = 40, site.length = 80;      // m, the area it lies in
//   site.bed = [&](float x, float z) { return terrainHeight(x, z); };
//   site.obstacles = {stones.get()};
//   site.inflows = {{.x0 = -1, .z0 = -39, .x1 = 1, .z1 = -38, .rate = 0.4f}};   // m^3/s
//   site.outflows = {{.x0 = -20, .z0 = 38, .x1 = 20, .z1 = 40}};
//   auto river = River::create(site);
//   river->settle(20);                                                     // s: running before it is first seen
//   scene.add(river);
//   ...
//   river->step(dt);                                                       // every frame, before render()
//
// How it works. The shallow-water equations on a grid of cells (renderers/vulkan/shaders/river_kernel.h): a depth in
// every cell and the velocity through its sides, driven by gravity, slowed by the bed. The surface is a mesh with a
// vertex a cell that carries the depth, the velocity and the foam (`uv` = foam, depth; `uv2` = velocity along x and z,
// m/s), and the material's flow mode (MeshStandardMaterial::flow) draws ripples and foam that run with it. Water that
// leaves a ledge is drawn along the parabola it falls in.
//
// Where it runs. On the GPU: VulkanRenderer solves it inside the frame, and GLRenderer on the same GPU through Vulkan
// compute, whose buffers the two share, so nothing is uploaded or read back to be drawn. Without Vulkan (a build without
// it, the web, a driver that cannot share memory) the same equations run on the CPU as the river is drawn.
//
// What the CPU knows. at() and the other questions answer from the last state that came back from the GPU, two or three
// frames late; before the first render they know the water as it was put there. solve() settles it on the CPU, now, for
// an application that has to know the settled water before it draws.
//
// Space. The river lies in the mesh's own frame, y up. Leave the mesh where it is and the site is in world coordinates.

#ifndef THREEPP_RIVER_HPP
#define THREEPP_RIVER_HPP

#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Mesh.hpp"

#include <functional>
#include <memory>
#include <vector>

namespace threepp {

    class MeshPhysicalMaterial;

    class River: public Mesh {

    public:
        // A rectangle of the site, m.
        struct Area {
            float x0 = 0.f, z0 = 0.f, x1 = 0.f, z1 = 0.f;
        };

        // Water let in, spread evenly over the area (over the part of it that starts under water, if any does).
        struct Inflow {
            float x0 = 0.f, z0 = 0.f, x1 = 0.f, z1 = 0.f;
            float rate = 0.f;// m^3/s
        };

        // Water let out: over the area it stands no higher than `level`, and what comes above that is gone.
        struct Outflow {
            float x0 = 0.f, z0 = 0.f, x1 = 0.f, z1 = 0.f;
            float level = -1e9f;// m
        };

        // A sluice: a gate across the line from (x0, z0) to (x1, z1), which runs along x or along z. Water passes under
        // it, `opening` m deep at most.
        struct Gate {
            float x0 = 0.f, z0 = 0.f, x1 = 0.f, z1 = 0.f;
            float opening = 1e9f;
        };

        // Where the river lies. Read once, by create().
        struct Site {
            float x0 = 0.f, z0 = 0.f;       // the corner of the area with the lowest x and z
            float width = 0.f, length = 0.f;// along x and along z
            float cellSize = 0.15f;         // half of the narrowest thing the water should find its way round

            // Height of what the water runs over.
            std::function<float(float x, float z)> bed;
            // What stands in the water, stones and piers: every mesh in and under these raises the bed to its top, as it
            // stands now, in the river's frame. Not what the water passes under.
            std::vector<Object3D*> obstacles;
            // Height of the ground as it is drawn, where the bed is higher: the surface's dry edge hides under it. Empty:
            // the bed without the obstacles.
            std::function<float(float x, float z)> ground;
            // The level the water starts at; where it is under the bed, it starts dry. Empty: dry.
            std::function<float(float x, float z)> level;
            // Where the water may go. Empty: wherever it could run to from where it starts and comes in, with
            // `freeboard` m of depth on the way. Nothing is computed or drawn outside it.
            std::function<bool(float x, float z)> reach;
            float freeboard = 0.5f;
            // Manning's roughness of the bed: 0.03 smooth, 0.045 a stony stream, 0.08 boulders and weed. Empty: 0.045.
            std::function<float(float x, float z)> roughness;

            std::vector<Inflow>  inflows; // 254 at most
            std::vector<Outflow> outflows;
            std::vector<Gate>    gates;   // 8 at most
        };

        float gravity    = 9.81f;
        float foamAmount = 1.f; // how readily the water turns white
        float foamLife   = 1.6f;// s

        // The material is a clear, slightly brown stream (streamMaterial()) unless given. Throws std::invalid_argument
        // for a site without a bed or without extent, or whose water has nowhere to be.
        static std::shared_ptr<River> create(const Site& site, const std::shared_ptr<Material>& material = nullptr);

        River(const Site& site, const std::shared_ptr<Material>& material);
        ~River() override;

        // What create() uses: water that is clear to the bottom, `clarity` m of it before the bed is lost to `tint`.
        static std::shared_ptr<MeshPhysicalMaterial> streamMaterial(const Color& tint = Color(0.42f, 0.36f, 0.22f), float clarity = 1.2f);

        [[nodiscard]] const std::string& type() const override;

        // Asks for `dt` seconds more (0.1 s at most). The renderer runs what was asked for when it next draws the river.
        void step(float dt);
        // Asks for `seconds` more, in one go, before the river is next drawn.
        void settle(float seconds);
        // Runs what was asked for now, on the CPU. After it has been drawn from the GPU the water is the GPU's, and this
        // does nothing there.
        void solve();
        // The water as it was at the start.
        void reset();

        void setInflow(int i, float rate);// m^3/s
        [[nodiscard]] float inflow(int i) const;
        void setGate(int i, float opening);// m
        [[nodiscard]] float gate(int i) const;

        // The water at a point.
        struct Water {
            float   depth = 0.f;  // m, 0 where it is dry
            float   level = 0.f;  // height of the surface; of the bed where it is dry; -1e9 past the edges of the Site
            Vector3 velocity;     // m/s
            float   foam = 0.f;   // 0..1
        };
        [[nodiscard]] Water at(float x, float z) const;
        [[nodiscard]] float volume() const;       // m^3 in the river
        [[nodiscard]] float gateFlow(int i) const;// m^3/s under a gate

        // Where water falls to: what throws up spray.
        struct Landing {
            Vector3 position;// on the surface it falls into
            Vector3 velocity;// of the water that lands, m/s
            float   flow = 0.f;// m^2/s, over a metre of its width
        };
        [[nodiscard]] const std::vector<Landing>& landings() const;

        [[nodiscard]] std::size_t cellCount() const;// that the water can reach

        // Internal: the site and the queued time, as the solvers read them (RiverModel.hpp).
        struct Impl;
        [[nodiscard]] const std::shared_ptr<Impl>& impl() const { return pimpl_; }

    private:
        std::shared_ptr<Impl> pimpl_;
    };

}// namespace threepp

#endif//THREEPP_RIVER_HPP
