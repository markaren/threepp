// A mesh of soft material: flesh, rubber, jelly, a fish. It has a stiffness in pascals and a weight, it can be held in
// places and moved by them, it lands on things and it can flex itself.
//
//   auto fish = SoftMesh::create(geometry, material);     // the geometry is the shape at rest, in metres
//   const int hand = fish->pin([](const Vector3& p) { return p.x < -0.12f; }, tailGrip->matrixWorld);
//   scene.add(fish);
//   ...
//   fish->setFrame(hand, *tailGrip->matrixWorld);         // every frame, before render()
//   fish->step(dt);
//
// How it works. The surface is embedded in a cage of small cubes, each cut into five tetrahedra, and the cage is what
// is simulated: corotational finite elements, two rows a tetrahedron (its shape and its volume), solved with XPBD over
// short substeps. Every tetrahedron is solved from the same positions and each cage node then gathers the corrections of
// the tetrahedra round it, so nothing depends on the order the work is done in: a run repeats exactly.
//
// How stiff it really is. The solve converges on the Young's modulus asked for, and is softer until it has: stiffness
// has to travel from cell to cell, a cell a sweep. What counts is how many cells sound crosses in a substep,
// sqrt(E / density) * maxSubstep / cell. A bar of 1e5 Pa hung by one end, 16 cells long, stretches 1.1 times what it
// should at 0.4 cells with 8 iterations or 0.8 cells with 24, but 3.5 times at 0.8 cells with the default 3. Flesh is
// soft enough not to notice; for something stiff, shorten maxSubstep first, then add iterations.
//
// Where it runs. VulkanRenderer solves it on the GPU inside the frame (SoftMeshSolver) and skins the surface straight
// into the buffers it draws and ray traces, so nothing is uploaded but the frames and the colliders. Every other
// renderer has it solved on the CPU as it draws, with the same equations; solve() does that without a renderer.
//
// Space. The simulation runs in the mesh's own frame. Leave the mesh at identity to simulate in world coordinates,
// which is what gravity, the frames and the colliders are then given in; place() says where the body starts. Moving the
// mesh instead carries the whole simulation along with no sense of having been moved.
//
// Vulkan does not write the geometry's vertices back: nodes() and center() are what the CPU learns of the motion, two
// frames late.

#ifndef THREEPP_SOFTMESH_HPP
#define THREEPP_SOFTMESH_HPP

#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Mesh.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace threepp {

    class SoftMesh: public Mesh {

    public:
        // `cells`, `hollow` and `firmness` make the cage and are read once, by create(). The rest may be changed at any time.
        struct Params {
            int   cells         = 12;     // cage cells along the longest side of the geometry (of every part of it)
            bool  hollow        = false;  // a skin one cell thick with nothing inside: a pouch, a ball, a bag
            // How many times stiffer than youngsModulus the material is at a point at rest: bone in flesh. No muscle
            // pulls there, less the stiffer it is. Empty: 1 everywhere. The mesh does not keep it.
            std::function<float(const Vector3&)> firmness;
            float youngsModulus = 2.5e4f; // Pa: 2e3 a jelly, 2.5e4 a fish, 1e6 soft rubber
            float poissonRatio  = 0.47f;  // 0.5 would be incompressible
            float density       = 1000.f; // kg/m^3 of the cage's filled volume (a skin's: of its one-cell-thick shell)
            float viscosity     = 0.002f; // s: the material's own relaxation time (Kelvin-Voigt); 0.03 takes the wobble out of flesh
            float damping       = 2.f;    // 1/s, of the motion about the body's own rigid motion: a fall is not slowed
            float rolling       = 0.f;    // 1/s, of its turning while it touches something: what is limp does not rock or roll on
            float drag          = 0.f;    // 1/s toward `wind`
            int   iterations    = 3;      // elastic sweeps a substep
            float maxSubstep    = 1.f / 480.f;// s: step(dt) is cut into substeps no longer than this
            // Bodies in one geometry that push on one another (see create()). They meet by balls that fill each up to its
            // skin, and meet the colliders by them too: closer than the cage alone, whose nodes are a cell apart. A body
            // of one part has them only if this is set when it is made.
            bool  partContact   = false;
        };
        Params params;

        Vector3 gravity{0.f, -9.81f, 0.f};
        Vector3 wind;

        // The body bends itself: material on one side of `origin` shortens along `axis` while the other side lengthens,
        // as the muscle down a fish's flanks does. Given in the geometry's own coordinates. The curvature at u metres
        // along the axis is curvature * cos(phase - waveNumber * u), so a phase that grows sends a wave down the body.
        // A muscle that pulls is also hard: what a limp body cannot lift, the same body tense can.
        struct Muscle {
            Vector3 origin;
            Vector3 axis{1.f, 0.f, 0.f};
            Vector3 side{0.f, 0.f, 1.f};
            float   curvature  = 0.f;// 1/m
            float   waveNumber = 0.f;// rad/m
            float   phase      = 0.f;// rad
            float   stiffness  = 0.f;// Pa, on top of params.youngsModulus
        };
        std::vector<Muscle> muscles;// one for each part, made by create()

        // Something the body lands on. `frame` is what it is attached to (addFrame), and `a` and `b` are in that
        // frame's coordinates; -1 is the simulation's own. The body stays outside a sphere, a capsule and a box, and on
        // the side of a plane its normal points to.
        struct Collider {
            enum class Shape { Plane,  // through a, normal b
                               Sphere, // centre a
                               Capsule,// from a to b
                               Box };  // centre a, half extents b, edges rounded by radius
            Shape   shape = Shape::Plane;
            Vector3 a;
            Vector3 b{0.f, 1.f, 0.f};
            float   radius   = 0.f;
            float   friction = 0.4f;
            int     frame    = -1;
        };
        std::vector<Collider> colliders;

        // The geometry is the shape at rest. What its surface encloses is filled (unless params.hollow). A
        // float attribute "part" numbers separate bodies in one geometry (a basket of fish): they share the material
        // and the solve, are not joined, and push on one another when params.partContact is set. They are counted in
        // the order they first appear, from 0: that is their place in `muscles` and what place() knows them by. Throws
        // std::invalid_argument for a geometry without positions or without extent.
        static std::shared_ptr<SoftMesh> create(const std::shared_ptr<BufferGeometry>& geometry,
                                                const std::shared_ptr<Material>& material);
        static std::shared_ptr<SoftMesh> create(const std::shared_ptr<BufferGeometry>& geometry,
                                                const std::shared_ptr<Material>& material,
                                                const Params& params);

        SoftMesh(const std::shared_ptr<BufferGeometry>& geometry, const std::shared_ptr<Material>& material,
                 const Params& params);
        ~SoftMesh() override;

        [[nodiscard]] const std::string& type() const override;

        // A rigid frame for pins and colliders to be attached to; returns its number. No scale.
        int addFrame(const Matrix4& pose = {});
        // Where frame `i` is at the end of the next step(): it gets there evenly over that step.
        void setFrame(int i, const Matrix4& pose);

        // Holds the material where `where` (asked with points at rest) says so, in a new frame at `pose`; a point p at
        // rest is held at pose * p. Whole cage cells are held, so the surface there follows the frame exactly. Returns
        // the frame.
        int pin(const std::function<bool(const Vector3&)>& where, const Matrix4& pose = {});
        // Lets go of what `frame` holds.
        void release(int frame);

        // Puts the whole body unstrained at `pose` (part `part` only, if given), moving at `velocity` (m/s). What starts
        // in or on something that moves needs its velocity: a wall that comes at a body standing still goes through it.
        void place(const Matrix4& pose, int part = -1, const Vector3& velocity = {});

        // Asks for `dt` seconds more of the simulation (0.1 s at most). The renderer runs what was asked for when it
        // next draws the mesh. A step of no time says where everything starts: the frames are taken to stand where they
        // are, and the step after it sweeps them on from there.
        void step(float dt);

        // Runs what step() asked for now, on the CPU, and writes the geometry. The renderers that do not solve on the
        // GPU call it; an application need not.
        void solve();

        // The cage: how large it is, and where its nodes were last known to be (in the mesh's own frame).
        [[nodiscard]] std::size_t nodeCount() const;
        [[nodiscard]] std::size_t tetCount() const;
        [[nodiscard]] int partCount() const;
        [[nodiscard]] const std::vector<Vector3>& nodes() const;
        [[nodiscard]] Vector3 center(int part = -1) const;// of mass; -1: of all of them

        void copy(const Object3D& source, bool recursive = true) override;

        // Internal: the cage and the queued steps, as the solvers read them (SoftMeshModel.hpp).
        struct Impl;
        [[nodiscard]] Impl& impl() const { return *pimpl_; }

    protected:
        std::shared_ptr<Object3D> createDefault() override;

    private:
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp

#endif//THREEPP_SOFTMESH_HPP
