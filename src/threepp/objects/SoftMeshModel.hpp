// What a SoftMesh is made of, laid out as its two solvers read it: the CPU one (SoftMesh.cpp) and the GPU one
// (renderers/vulkan/SoftMeshSolver, shaders/soft_mesh*.comp), which uploads these arrays as they are.

#ifndef THREEPP_SOFTMESHMODEL_HPP
#define THREEPP_SOFTMESHMODEL_HPP

#include "threepp/objects/SoftMesh.hpp"

#include <array>
#include <bit>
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

        // SoftMuscle in soft_mesh_common.glsl: a part's muscle over one step.
        struct MuscleData {
            float origin[3];
            float waveNumber;
            float axis[3];
            float curvature0;
            float side[3];
            float curvature1;
            float phase0, phase1;
            float firm0, firm1;// how much stiffer it makes the flesh, in times its stiffness at rest
        };
        static_assert(sizeof(MuscleData) == 64);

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
            std::uint32_t frameBase;
            std::uint32_t colliderBase;
            std::uint32_t colliders;
            std::uint32_t muscleBase;
            std::uint32_t muscles;// 0: every part is relaxed
            std::uint32_t partContact;
            float         roll;       // the share of its turning a part that touches something loses in a substep
            float         pad;
        };
        static_assert(sizeof(StepData) == 96);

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
            std::vector<MuscleData>   muscles;   // one a part, or none
            std::vector<Placement>    placements;// done first
        };

        // A quaternion (xyzw) from a rotation's rows.
        F4 quaternionOf(const std::array<float, 12>& rows);

    }// namespace softmesh

    struct SoftMesh::Impl {

        using F4 = softmesh::F4;
        using U4 = softmesh::U4;

        // ── the cage, fixed at creation ──
        std::vector<F4> rest;      // nodes: xyz at rest, w the number of the part it belongs to
        std::vector<F4> info;      // nodes: x its share of the filled volume (m^3), y the tetrahedra round it,
                                   //        z how far outside the surface it lies (m; inside: negative), w the frame
                                   //        that holds it, or -1
        std::vector<std::uint32_t> nodeStart;// nodes + 1: where each one's list begins in nodeTets
        std::vector<std::uint32_t> nodeTets; // 4 * tetrahedron + which of its corners the node is
        std::vector<U4>    tets;
        std::vector<F4>    dmInv;     // three a tetrahedron: the columns of Dm^-1; w: its middle at rest, x y z
        std::vector<float> tetVolume; // the filled part of it (m^3)
        std::vector<float> tetFirm;   // how many times stiffer than the rest it is
        std::vector<U4>    cells;     // two a cell: its corners, x fastest
        std::vector<F4>    skin;      // surface vertices: xyz where in its cell (0..1), w the cell (bits)
        std::vector<F4>    skinNormal;// at rest
        std::vector<U4>    parts;     // x its first node, y how many, z the edge of its cells (m; bits), w its first ball
        // What parts touch one another and the colliders with: balls that fill each up to its outer skin, and points on what
        // is too thin for one. A part's are in a row. None for a body in one part that did not ask for partContact.
        std::vector<F4>    balls;     // xyz where in its cell (0..1), w its radius (m)
        std::vector<std::uint32_t> ballOf;   // two a ball: its cell, its part
        std::vector<std::uint32_t> ballStart;// nodes + 1: where each one's list begins in nodeBalls
        std::vector<std::uint32_t> nodeBalls;// 8 * ball + which corner of its cell the node is
        [[nodiscard]] std::uint32_t ballsEnd(std::size_t part) const { return part + 1 < parts.size() ? parts[part + 1].w : static_cast<std::uint32_t>(balls.size()); }
        [[nodiscard]] float cellOf(std::size_t node) const { return std::bit_cast<float>(parts[static_cast<std::size_t>(rest[node].w)].z); }

        // ── what the application asked for ──
        std::vector<Matrix4>            frames, framesBefore;
        std::vector<softmesh::Placement> placements;// before the next step
        std::vector<softmesh::Step>     queue;
        float         lastH          = 0.f;
        std::vector<Muscle> lastMuscles;// as they were at the end of the last step
        bool          stepped        = false;// a step was asked for
        bool          begun          = false;// step(0) said where the frames start from
        bool          placed         = false;// place() was called

        // ── the state: the CPU solver's, and what is known of the GPU's ──
        std::vector<F4> x, prev, carry, corr, rot, body, deform, moved;
        std::vector<F4> touch;// three a ball: where it is, w its radius (held: negative); how far it has to go, w 1 if it
                              // touches anything; how that moves, w its friction
        std::vector<Vector3> nodes;
        bool                 nodesKnown = false;

        // Takes the queued steps (a GPU solver runs them).
        std::vector<softmesh::Step> takeSteps();
        // Positions read back from the GPU, `rest.size()` of them.
        void learnNodes(const F4* positions);
    };

}// namespace threepp

#endif//THREEPP_SOFTMESHMODEL_HPP
