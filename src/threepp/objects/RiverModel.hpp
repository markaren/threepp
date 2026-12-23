// What a River is made of, laid out as its solvers read it: RiverCpu.hpp, and renderers/vulkan/RiverSolver, which
// uploads these arrays as they are.

#ifndef THREEPP_RIVERMODEL_HPP
#define THREEPP_RIVERMODEL_HPP

#include "threepp/objects/River.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {

    namespace river {

        constexpr int kTile     = 8;// cells along a tile's side: a workgroup of river.comp
        constexpr int kMaxGates = 8;

        // What the solver is to do before the river is drawn.
        struct Work {
            bool  restart  = false;// the state is the start's
            int   substeps = 0;
            float dt       = 0.f;// s, of each
        };

        // What a solver knows about a tile: how fast its fastest wave runs (m/s), its water (m^3), and what goes under
        // the gate in it (m^3/s) with the gate's number.
        struct TileFacts {
            float         fastest = 0.f, volume = 0.f, gateFlow = 0.f;
            std::uint32_t gate = 0;
        };
        static_assert(sizeof(TileFacts) == 16);

        // A cell whose water falls: the step from it down to its neighbour is a ledge.
        struct Lip {
            std::int32_t cell, step;// step: +-1 or +-nx
        };

        struct Cpu;

    }// namespace river

    struct River::Impl {

        // ---- the grid: row by row along x, a multiple of a tile each way. Nothing within two cells of its edge is active.
        int   nx = 0, nz = 0;
        float dx = 0.f, x0 = 0.f, z0 = 0.f;

        std::vector<float>         bed;
        std::vector<float>         hide;     // where a dry vertex goes
        std::vector<float>         rough;
        std::vector<float>         sinkLevel;
        std::vector<float>         start;    // the depth at the start
        std::vector<std::int32_t>  flags;    // RV_ bits (river_kernel.h)
        std::vector<std::uint32_t> tiles;    // the tiles with an active cell: x | z << 16
        std::vector<std::uint32_t> vertices; // the cell of each of the mesh's vertices
        std::vector<river::Lip>    lips;
        std::size_t                active = 0;

        std::vector<float> inflows;     // m^3/s
        std::vector<float> inflowShares;// 1/m^2
        std::vector<float> gates;       // m

        // ---- what was asked for
        bool   restart  = true;
        float  settling = 0.f, due = 0.f;// s
        float  settled  = 0.f;           // s, of settling asked for since the start

        // ---- what is known of the water
        std::vector<std::uint32_t>    seen; // two a cell: half floats (depth, u), (w, foam)
        std::vector<river::TileFacts> facts;// one a tile
        const std::uint32_t*          fresh = nullptr;// newer ones, still where the GPU wrote them: the cells', then the tiles'
        std::unique_ptr<river::Cpu>   cpu;            // the state, while the CPU has it
        bool                          gpu = false;    // a solver on the GPU has it
        std::vector<River::Landing>   landings;
        bool                          landed = false; // they are up to date

        Impl();
        ~Impl();

        void build(const River::Site& site);

        [[nodiscard]] int cellAt(float x, float z) const;

        // The next work, no more than `most` substeps of it; what is left stays asked for.
        [[nodiscard]] river::Work take(int most);
        // The solver's newest facts, which stay readable until the next learn().
        void learn(const std::uint32_t* newest);
        void fetch();

        struct State {
            float h, u, w, foam;
        };
        [[nodiscard]] State state(int cell) const;
    };

}// namespace threepp

#endif//THREEPP_RIVERMODEL_HPP
