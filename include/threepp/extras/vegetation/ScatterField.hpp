// Many copies of one thing over a stretch of ground, each drawn at the level of detail its distance calls for: fallen leaves,
// tufts, stones. One InstancedMesh to a level, whose rows are handed from one copy to another as the camera moves, so a step of
// the camera changes a few rows and the rest of the scene stands still.

#ifndef THREEPP_EXTRAS_VEGETATION_SCATTERFIELD_HPP
#define THREEPP_EXTRAS_VEGETATION_SCATTERFIELD_HPP

#include "threepp/math/Color.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {

    class BufferGeometry;
    class InstancedMesh;
    class Material;

    namespace vegetation {

        class ScatterField: public Group {

        public:
            struct Level {
                std::shared_ptr<BufferGeometry> geometry;
                float from = 0.f;// the distance it takes over at (m); the first one's is 0
            };
            struct Place {
                Matrix4 at;
                Color color{1.f, 1.f, 1.f};// multiplies the material's, linear
            };

            // `levels` from the nearest on. Beyond `farthest` nothing is drawn.
            ScatterField(const std::vector<Level>& levels, const std::shared_ptr<Material>& material, std::vector<Place> places, float farthest = 1e9f);

            // Once a frame, before it is rendered. It looks again when the camera has moved a twentieth or so of the way to
            // where the first level ends, so a copy changes at most that much nearer than its distance says. `compact` for
            // the GL renderer: it draws a mesh's rows up to its count, so only those in use should count. The Vulkan
            // renderer wants the count to stand still.
            void update(const Vector3& camera, bool compact = false);

            // Puts one copy somewhere else, from the next update() on, camera or no camera. `placed`: it did not go there, it is
            // simply there now, and leaves no trail.
            void move(size_t place, const Matrix4& at, bool placed = false);
            // Its colour, from then on too. Costlier than a move: a renderer looks at the colours of a mesh all at once.
            void paint(size_t place, const Color& color);

            [[nodiscard]] const std::vector<Place>& places() const;
            [[nodiscard]] const std::vector<std::shared_ptr<InstancedMesh>>& meshes() const;// one to a level
            [[nodiscard]] size_t drawn(size_t level) const;                                // copies at that level now

        private:
            struct Held {
                float from = 0.f;
                std::vector<std::uint32_t> of;// which place each row in use holds
                size_t lo = 0, hi = 0;        // the rows this update has given to a copy
                size_t movedLo = 0, movedHi = 0;// those whose copy has moved
            };
            std::vector<Place> places_;
            std::vector<Vector3> foot_;
            std::vector<int> level_;// of each place, -1 none
            std::vector<std::uint32_t> row_;
            std::vector<std::uint32_t> moved_;// since the last update
            std::vector<std::uint8_t> how_;   // of each place: 0 not moved, 1 moved, 2 placed anew
            std::vector<Held> held_;
            std::vector<std::shared_ptr<InstancedMesh>> meshes_;
            float farthest_;
            Matrix4 parked_;
            Vector3 seen_{1e30f, 0.f, 0.f};
            float step_ = 0.f;       // how far from there the camera has to be before it looks again
            std::uint32_t turn_ = 1u;// its own numbers for that

            void write(size_t level, size_t row, const Matrix4& at, const Color& color);
            [[nodiscard]] int levelAt(size_t place, const Vector3& camera) const;
            void leave(size_t place);
            void enter(size_t place, int level);
        };

    }// namespace vegetation

}// namespace threepp

#endif//THREEPP_EXTRAS_VEGETATION_SCATTERFIELD_HPP
