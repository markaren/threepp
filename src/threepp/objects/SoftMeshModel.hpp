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
            std::uint32_t partContact;// Contact
            float         roll;       // the share of its turning a part that touches something loses in a substep
            float         friction;   // between the pieces of a body that was cut
            std::uint32_t bladeBase;
            std::uint32_t blades;
            float         pad[2];
        };
        static_assert(sizeof(StepData) == 112);

        // What a body meets the colliders and its own parts with.
        enum Contact : std::uint32_t { kNodes,   // the corners of its cage, and the colliders only
                                       kBalls,   // Impl::balls
                                       kSurface };// Impl::points

        // SoftBlade in soft_mesh_common.glsl: a blade's way over one step, in the simulation's coordinates.
        struct BladeData {
            float a[3], height;
            float b[3], half;   // half its thickness
            float back[3], slope;// how fast it gets that thick behind the edge
            float a1[3], friction;
            float b1[3], pad0;
            float back1[3], pad1;
        };
        static_assert(sizeof(BladeData) == 96);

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
            std::vector<BladeData>    blades;
            std::vector<Placement>    placements;// done first
        };

        // A quaternion (xyzw) from a rotation's rows.
        F4 quaternionOf(const std::array<float, 12>& rows);

        // How a part moves over a step, as the rigid motion it makes.
        struct Move {
            float at[3], along[3], turn[3];
        };

        // What the blades laid bare: drawn with the inside material, moved by the solver of the body it is a child of.
        class Inside: public Mesh {
        public:
            using Mesh::Mesh;
            const SoftMesh* body = nullptr;

        protected:
            std::shared_ptr<Object3D> createDefault() override { return std::make_shared<Inside>(geometry(), material()); }
        };

        namespace cut {
            class Cutter;
        }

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
        std::uint32_t      outer = 0; // the first so many of them are the body's own, the rest are of what was laid bare
        std::vector<U4>    parts;     // x its first node, y how many, z the edge of its cells (m; bits), w its first ball
        // What parts touch one another and the colliders with: balls that fill each up to its outer skin, and points on what
        // is too thin for one. A part's are in a row. None for a body in one part that did not ask for partContact.
        std::vector<F4>    balls;     // xyz where in its cell (0..1), w its radius (m)
        std::vector<std::uint32_t> ballOf;   // two a ball: its cell, its part
        std::vector<std::uint32_t> ballStart;// nodes + 1: where each one's list begins in nodeBalls
        std::vector<std::uint32_t> nodeBalls;// 8 * ball + which corner of its cell the node is
        // A body that can be cut touches with points of its surface instead, two entries each: xyz where in its cell, w the
        // cell (bits); xyz its normal at rest, w how the blades take it (Side).
        std::vector<F4>    points;
        enum Side { kAnySide  = 0,  // pushed to the side of a blade it is on
                    kFace     = 1,  // +-(1 + blade): on a face that blade is cutting, and on that side of it
                    kNotYet   = 64 };// beside a blade's edge, and not apart yet: let alone
        [[nodiscard]] std::uint32_t ballsEnd(std::size_t part) const { return part + 1 < parts.size() ? parts[part + 1].w : static_cast<std::uint32_t>(balls.size()); }
        [[nodiscard]] float cellOf(std::size_t node) const { return std::bit_cast<float>(parts[static_cast<std::size_t>(rest[node].w)].z); }

        // ── what cuts it ──
        std::unique_ptr<softmesh::cut::Cutter> cutter;// null: it cannot be cut
        std::shared_ptr<softmesh::Inside> inside;     // its child
        std::uint32_t              version = 0;       // counts the changes of everything above but info.w
        // Since a GPU solver last took the cage (it empties them): the node each one was, and the cell. Empty: the same one.
        std::vector<std::uint32_t> nodeWas, cellWas;
        std::vector<SoftMesh::Blade> lastBlades;
        // Cuts what the blades of a step pass. x and prev are where the nodes are as it begins. True if anything changed.
        bool cut(const softmesh::Step& step);
        // Puts the surface the cutter left into the two geometries, or into new ones where it has grown out of them. They
        // have more room than they need: drawRange says how much of it is taken.
        void dress(SoftMesh& body, bool anew = false);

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
        std::vector<F4> reach;             // two a cell: the box round it, w how far it may go; for a body that can be cut,
        std::vector<std::uint32_t> heads, pairs;// as the three after it: a grid to find them by, and who may touch whom
        std::vector<U4> links;
        std::vector<std::int32_t> sums;    // eight a node: what the contacts round it ask for
        bool                 solved = false;// solve() has written the surface
        std::vector<Vector3> nodes;

        // Takes the queued steps (a GPU solver runs them).
        std::vector<softmesh::Step> takeSteps();
        // Positions read back from the GPU, `rest.size()` of them.
        void learnNodes(const F4* positions);

        Impl();
        ~Impl();
        Impl& operator=(Impl&&) noexcept;
    };

}// namespace threepp

#endif//THREEPP_SOFTMESHMODEL_HPP
