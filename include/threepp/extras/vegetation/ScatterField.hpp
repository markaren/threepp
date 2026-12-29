// Many copies of one thing over a stretch of ground, each drawn at the level of detail its distance calls for: fallen leaves,
// tufts, stones. One InstancedMesh to a level, in which the copies that lie together have rows next to each other. A copy that
// changes level is scaled to nothing where it stands in the one mesh and drawn in the other, on a row that was waiting for it
// there, so a step of the camera changes a few rows, moves none, and the rest of the scene stands still.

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
            // the GL renderer: it draws a mesh's rows up to its count, so the ones in use are kept together at the front and
            // only they count. The Vulkan renderer wants the count, and the rows, to stand still.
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
                size_t drawn = 0;
                size_t lo = 0, hi = 0;          // the rows this update has given to a copy or taken from one
                size_t movedLo = 0, movedHi = 0;// those whose copy has moved
                // The rows go by pages, a tile of places to a page. Where a level has a page for every tile each keeps its
                // own for good; else a tile that comes in range is given the page that has been out of use the longest.
                std::vector<std::uint32_t> page;  // of each tile, or none
                std::vector<std::uint32_t> holder;// of each page: the tile it was last given to
                std::vector<std::uint32_t> busy;  // its rows in use
                std::vector<std::uint32_t> since; // when the last of them went
                // A copy that has gone far from its tile would take a page for itself, wherever it lies now. Such ones share
                // pages, held by no tile. Those pages' free rows:
                std::vector<std::uint32_t> loose;
                // `compact`: which place each row in use holds, the rows in use being the first.
                std::vector<std::uint32_t> of;
            };
            std::vector<Place> places_;
            std::vector<Vector3> foot_;
            std::vector<int> level_;// of each place, -1 none
            std::vector<std::uint32_t> row_;
            std::vector<std::uint32_t> order_;// the places, those that lie together next to each other: 64 in a row are a tile
            std::vector<std::uint32_t> rank_; // where in it each is
            std::vector<Vector3> middle_;     // of each tile as it was laid out,
            float reach_ = 0.f;               // and how far from it the farthest place of any of them was
            std::vector<std::uint32_t> moved_;// since the last update
            std::vector<std::uint8_t> how_;   // of each place: 0 not moved, 1 moved, 2 placed anew
            std::vector<Held> held_;
            std::vector<std::shared_ptr<InstancedMesh>> meshes_;
            float farthest_;
            bool compact_ = false;
            std::uint32_t clock_ = 0u;// of Held::since
            Vector3 seen_{1e30f, 0.f, 0.f};
            float step_ = 0.f;       // how far from there the camera has to be before it looks again
            std::uint32_t turn_ = 1u;// its own numbers for that

            void lay(bool compact);
            void give(size_t level, std::uint32_t page, std::uint32_t tile);
            [[nodiscard]] static std::uint32_t idlePage(const Held& h);
            [[nodiscard]] bool astray(const Held& h, size_t place) const;
            [[nodiscard]] bool room(int level, size_t place) const;
            void write(size_t level, size_t row, const Matrix4& at);
            void color(size_t level, size_t row, const Color& color);
            [[nodiscard]] int levelAt(size_t place, const Vector3& camera) const;
            void leave(size_t place);
            void enter(size_t place, int level);
        };

    }// namespace vegetation

}// namespace threepp

#endif//THREEPP_EXTRAS_VEGETATION_SCATTERFIELD_HPP
