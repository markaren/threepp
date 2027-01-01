// Real hair: a strand of its own for every hair, up to some hundred thousand of them, live. It follows the bones it is given,
// swings behind them, and is drawn as ribbons a hair wide that turn towards the camera.
//
//   Hair::Strands s;
//   s.points    = 16;                                     // on each strand, root first
//   s.positions = ...;                                    // metres, 3 floats a point, in the skeleton's bind pose
//   s.skinIndex = ..., s.skinWeight = ...;                // 4 a point, as a skinned mesh has them
//   auto hair = Hair::create(s);
//   hair->bind(skeleton);
//   scene.add(hair);
//   ...
//   hair->step(dt);                                       // every frame, before render()
//
// How it works. The bones say where every point of a strand would be if it were stiff. What a point has of its own is how
// far off that it is and how fast that changes: a damped spring, tighter at the root than at the tip, that a change in the
// bones' speed leaves behind. So hair that is left alone comes to rest exactly as it was combed, whatever it went through,
// and nothing can blow up. A swing never takes it further into the head than it lies at rest, `balls` keep it out of the
// body, and every strand keeps its length.
//
// How thin. A hair is a tenth of a millimetre, which is less than a pixel from a metre or so. Ribbons thinner than
// `leastPixels` are not drawn thinner but fewer, so that as much is covered as by all of them: no shimmer, and hair that
// is far away costs next to nothing. Which ones go does not show, as the strands are kept in an order of no meaning.
//
// Where it runs. VulkanRenderer moves and turns the strands in a compute pass inside the frame (HairSolver), straight into
// the buffers they are drawn and ray traced from. Every other renderer has it done on the CPU as it draws, with the same
// equations. They face the camera of the frame: a second view of it sees them at a slant. Vulkan does not write the
// geometry's vertices back.
//
// The look is the material's: MaterialWithHair::hair, and the strands' colours. What lies deep in the hair gets less light
// than the renderer knows, so let the colours be darker towards the root and inside the mass. Shadow rays into some hundred
// thousand ribbons cost more than all the rest: give the shadow to a plain surface where there is one
// (Object3D::rayShadowStandIn) and turn it off here (rayCastShadow).

#ifndef THREEPP_HAIR_HPP
#define THREEPP_HAIR_HPP

#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Mesh.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {

    class Camera;
    class MeshPhysicalMaterial;
    class Skeleton;

    class Hair: public Mesh {

    public:
        // Strand after strand, and along each from the root to the tip. All but the positions may be left out.
        struct Strands {
            int                        points = 0;// on each strand, 2 or more
            std::vector<float>         positions; // 3 a point, m
            std::vector<float>         normals;   // 3 a point: the way out of the hair there. Left out: away from the middle of the roots
            std::vector<float>         colors;    // 3 a point
            std::vector<float>         radii;     // 1 a strand, m. Left out: 0.04 mm
            std::vector<std::uint16_t> skinIndex; // 4 a point: bones of the skeleton it is bound to
            std::vector<float>         skinWeight;// 4 a point
        };

        // May be changed at any time.
        struct Params {
            // ---- as it is drawn
            float width       = 1.15f;// times the strand's own
            float leastPixels = 0.7f; // the thinnest a ribbon is drawn
            float spread      = 0.12f;// how differently strands that lie together are turned to the light
            // ---- as it moves. Strands that lie together swing together, and every lock a little in its own way
            float rootStiffness = 50.f;  // 1/s: how fast it comes back, near the root
            float tipStiffness  = 14.f;  // 1/s, at the tip
            float damping       = 4.f;   // 1/s
            float reach         = 0.03f; // m: how far the tip swings from where the bones have it. 0: it does not
            float press         = 0.002f;// m: how much further in than at rest it may be pressed
            float breeze        = 0.5f;  // m/s^2, at the tip
        };
        Params params;

        // What the hair stays outside of: a shoulder, a back. Given in the coordinates of a bone of the skeleton; -1: of the
        // hair itself.
        struct Ball {
            int     bone = -1;
            Vector3 center;
            float   radius = 0.1f;
        };
        std::vector<Ball> balls;

        // Without a material: strandMaterial(). Throws std::invalid_argument for arrays that do not fit one another.
        static std::shared_ptr<Hair> create(const Strands& strands, const std::shared_ptr<Material>& material = nullptr);
        static std::shared_ptr<Hair> create(const Strands& strands, const std::shared_ptr<Material>& material, const Params& params);

        Hair(const Strands& strands, const std::shared_ptr<Material>& material, const Params& params);
        ~Hair() override;

        // Human hair, in the strands' own colours.
        static std::shared_ptr<MeshPhysicalMaterial> strandMaterial();

        [[nodiscard]] const std::string& type() const override;

        // The bones that carry it from now on. A point p of a strand is where bone.matrixWorld * boneInverse * bindMatrix * p
        // is, weighted. Without a skeleton the hair is carried by the object it is added to.
        void bind(const std::shared_ptr<Skeleton>& skeleton, const Matrix4& bindMatrix = {});

        // Asks for `dt` seconds more (0.1 at most), run when it is next drawn. Without it the hair follows its bones and
        // does not swing.
        void step(float dt);
        // Hangs still where the bones have it when it is next drawn. A jump of the bones does the same by itself.
        void reset();

        // Runs what was asked for now, on the CPU, as seen by the camera in a picture `pixels` high, and writes the
        // geometry. The renderers that have no compute call it; an application need not.
        void solve(const Camera& camera, float pixels);

        [[nodiscard]] std::size_t strandCount() const;
        [[nodiscard]] std::size_t drawnCount() const;// of them, in the last picture
        [[nodiscard]] int pointCount() const;        // on each strand

        // Shares the source's strands and skeleton. It starts at rest.
        void copy(const Object3D& source, bool recursive = true) override;

        // Internal: the strands and the queued time, as the solvers read them (HairModel.hpp).
        struct Impl;
        [[nodiscard]] const std::shared_ptr<Impl>& impl() const { return pimpl_; }

    protected:
        std::shared_ptr<Object3D> createDefault() override;

    private:
        explicit Hair(const Hair& source, int);

        std::shared_ptr<Impl> pimpl_;
    };

}// namespace threepp

#endif//THREEPP_HAIR_HPP
