// What Hair is made of, laid out as its solvers read it: Hair.cpp, and renderers/vulkan/HairSolver, which uploads these
// arrays as they are.

#ifndef THREEPP_HAIRMODEL_HPP
#define THREEPP_HAIRMODEL_HPP

#include "threepp/objects/Hair.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {

    namespace hair {

        using F4 = std::array<float, 4>;
        using U4 = std::array<std::uint32_t, 4>;

        // The strands at rest. They do not change, and copies share them.
        struct Model {
            int             points = 0, count = 0;
            std::vector<F4> rest;   // a point: where it is, and the bits of its normal (packNormal)
            std::vector<U4> skin;   // a point: its bones, 16 bits each, and their weights, likewise
            std::vector<F4> threads;// a strand: its radius (m), how it is turned to the light, how stiff it is to others

            // For each bone that carries any of it, a sphere round what it carries, in the bind pose
            struct Patch {
                int   bone = 0;
                float center[3]{}, radius = 0.f;
            };
            std::vector<Patch> patches;
            float              thickest = 0.f;// m, a radius that one strand in fifty exceeds
            int                bones    = 1;  // that the skin indices ask for
        };

        // Two snorm16, octahedral: hrNormal (hair.comp, Hair.cpp) undoes it.
        std::uint32_t packNormal(float x, float y, float z);

        // What is the same for every strand of a frame. Mirrored in shaders/hair.comp (scalar layout). Everything in it is
        // counted from an origin close to the hair, in the world's directions.
        struct Frame {
            F4 eye{};                  // w = 1: where the camera is; 0: the way to it, for an orthographic one
            std::array<F4, 3> local{}; // rows of the matrix from here to the hair's own coordinates
            std::array<F4, 3> across{};// rows of the one that takes a normal there, xyz
            float dt = 0.f, time = 0.f, root = 0.f, tip = 0.f, press = 0.f, reach = 0.f, damping = 0.f, breeze = 0.f;
            float width = 1.f, least = 0.f, spread = 0.f, scale = 1.f;
            float pixel = 0.f;// m, of a pixel a metre away; anywhere, for an orthographic camera
            std::int32_t steps = 0, points = 0, count = 0;
            std::int32_t awake = 0;// the strands that ran in the last step; the ones after them start at rest
            std::int32_t balls = 0;
        };
        static_assert(sizeof(Frame) == 184);

        struct Cpu;

    }// namespace hair

    struct Hair::Impl {

        std::shared_ptr<const hair::Model> model;
        std::shared_ptr<Skeleton>          skeleton;
        Matrix4                            bindMatrix;

        // ---- what was asked for
        float  due = 0.f;// s
        double clock = 0.0;
        bool   restart = true;

        // ---- the view it is drawn for
        std::array<double, 3> eye{};
        bool                  eyeIsPoint = true;
        float                 pixel      = 0.f;
        int                   live       = 0;// the strands to draw
        int                   awake      = 0;// that ran in the last step

        // ---- the bones, a row after another, three a bone: now, and when it was stepped last
        using Row = std::array<double, 4>;
        std::vector<Row> now, was;

        // ---- a frame's work, as a solver takes it
        hair::Frame           frame;
        std::vector<hair::F4> rows;// the bones now, the bones at the last step (only if steps > 0), the balls
        std::unique_ptr<hair::Cpu> cpu;

        Impl();
        ~Impl();

        // Where it is seen from, and so how many strands are to be drawn: sets the geometry's draw range.
        void look(Hair& hair, const Camera& camera, float pixels);
        // Fills `frame` and `rows` with what is to be done before it is drawn.
        void take(const Hair& hair);

    private:
        void readBones(const Hair& hair);
    };

}// namespace threepp

#endif//THREEPP_HAIRMODEL_HPP
