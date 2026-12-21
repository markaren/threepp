// What a SoftMesh is made of, laid out as its two solvers read it: the CPU one (SoftMesh.cpp) and the GPU one
// (renderers/vulkan/SoftMeshSolver, shaders/soft_mesh*.comp), which uploads these arrays as they are.

#ifndef THREEPP_SOFTMESHMODEL_HPP
#define THREEPP_SOFTMESHMODEL_HPP

#include "threepp/objects/SoftMesh.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace threepp {

    namespace softmesh {

        struct F4 {
            float x = 0.f, y = 0.f, z = 0.f, w = 0.f;
        };
        struct U4 {
            std::uint32_t x = 0, y = 0, z = 0, w = 0;
        };

        // The rigid motion a frame makes over one step, as the rows of its two poses.
        struct FrameMove {
            F4 from[3], to[3];
        };
        static_assert(sizeof(FrameMove) == 96);

        // SoftCollider in soft_mesh_common.glsl.
        struct ColliderData {
            float        a[3];
            float        radius;
            float        b[3];
            float        friction;
            std::int32_t shape;
            std::int32_t frame;
            float        pad[2];
        };
        static_assert(sizeof(ColliderData) == 48);

        // SoftStep in soft_mesh_common.glsl (scalar layout): one step(dt).
        struct StepData {
            float         h;         // s, a substep
            float         was;       // h over the substep before this step's: Verlet's displacements are rescaled by it
            float         mu, lambda;// Pa
            float         gamma;     // viscosity / h
            float         damp;      // the share of the motion about the rigid one lost in a substep
            float         drag;      // drag * h
            float         density;
            float         gravity[3];
            std::uint32_t substeps;
            float         wind[3];
            std::uint32_t iterations;
            float         origin[3];
            float         waveNumber;
            float         axis[3];
            float         curvature0;
            float         side[3];
            float         curvature1;
            float         phase0, phase1;
            std::uint32_t frameBase;
            std::uint32_t colliderBase;
            std::uint32_t colliders;
            std::uint32_t partContact;
            float         cell;
            float         pad;
        };
        static_assert(sizeof(StepData) == 144);

        // Where a part is put before a step runs.
        struct Placement {
            int                  part = -1;// all of them
            std::array<float, 12> rows{1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f};
            std::array<float, 3> velocity{};
            float                span = 0.f;// the time Verlet takes the displacement it starts with to have taken
        };

        struct Step {
            StepData                  data{};
            std::vector<FrameMove>    frames;
            std::vector<ColliderData> colliders;
            std::vector<Placement>    placements;// done first
        };

        // A quaternion (xyzw) from a rotation's rows.
        F4 quaternionOf(const std::array<float, 12>& rows);

    }// namespace softmesh

    struct SoftMesh::Impl {

        using F4 = softmesh::F4;
        using U4 = softmesh::U4;

        // ── the cage, fixed at creation ──
        float           cell = 0.f;// a cell's edge (m)
        std::vector<F4> rest;      // nodes: xyz at rest, w the number of the part it belongs to
        std::vector<F4> info;      // nodes: x its share of the filled volume (m^3), y the tetrahedra round it,
                                   //        z how far outside the surface it lies (m; inside: negative), w the frame
                                   //        that holds it, or -1
        std::vector<std::uint32_t> nodeStart;// nodes + 1: where each one's list begins in nodeTets
        std::vector<std::uint32_t> nodeTets; // 4 * tetrahedron + which of its corners the node is
        std::vector<U4>    tets;
        std::vector<F4>    dmInv;     // three a tetrahedron: the columns of Dm^-1; w: its middle at rest, x y z
        std::vector<float> tetVolume; // the filled part of it (m^3)
        std::vector<U4>    cells;     // two a cell: its corners, x fastest
        std::vector<F4>    skin;      // surface vertices: xyz where in its cell (0..1), w the cell (bits)
        std::vector<F4>    skinNormal;// at rest
        std::vector<U4>    parts;     // x its first node, y how many

        // ── what the application asked for ──
        std::vector<Matrix4>            frames, framesBefore;
        std::vector<softmesh::Placement> placements;// before the next step
        std::vector<softmesh::Step>     queue;
        float         lastH          = 0.f;
        float         lastCurvature  = 0.f, lastPhase = 0.f;
        bool          stepped        = false;// a step was asked for
        bool          begun          = false;// step(0) said where the frames start from
        bool          placed         = false;// place() was called

        // ── the state: the CPU solver's, and what is known of the GPU's ──
        std::vector<F4> x, prev, carry, corr, rot, body, deform, moved;
        std::vector<Vector3> nodes;
        bool                 nodesKnown = false;

        // Takes the queued steps (a GPU solver runs them).
        std::vector<softmesh::Step> takeSteps();
        // Positions read back from the GPU, `rest.size()` of them.
        void learnNodes(const F4* positions);
    };

}// namespace threepp

#endif//THREEPP_SOFTMESHMODEL_HPP
