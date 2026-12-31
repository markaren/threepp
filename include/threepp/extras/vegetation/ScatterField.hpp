// Many copies of one thing over a stretch of ground, each drawn at the level of detail its distance calls for: grass, heather,
// fallen leaves, stones. One InstancedMesh to a level, in which the copies that lie together have rows next to each other. A
// copy that changes level is scaled to nothing where it stands in the one mesh and drawn in the other, on a row that was
// waiting for it there, so a step of the camera changes a few rows, moves none, and the rest of the scene stands still.
//
// What update() costs goes by the copies near the camera whose level may change, not by how many there are: a million over a
// square kilometre cost what those within reach do. The ground is parted into tiles of a few copies each, and a tile that is out
// of range, or lies wholly between two changes of level, is passed over whole.
//
// A level can take over at once, or fade in over a stretch while the one before it fades out on the pixels it leaves:
//
//   ScatterField grass({{near, 0.f}, {middle, 2.5f, 3.5f}, {far, 8.f, 11.f}}, material, places, 90.f, 25.f);
//   ...
//   grass.update(camera.position);                       // every frame, before render()
//
// Here the middle level fades in from 2.5 to 3.5 m, the far one from 8 to 11 m, and from 65 to 90 m the grass fades away.

#ifndef THREEPP_EXTRAS_VEGETATION_SCATTERFIELD_HPP
#define THREEPP_EXTRAS_VEGETATION_SCATTERFIELD_HPP

#include "threepp/math/Color.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Sphere.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {

    class BufferGeometry;
    class Frustum;
    class InstancedMesh;
    class Material;

    namespace vegetation {

        class ScatterField: public Group {

        public:
            struct Part {
                std::shared_ptr<BufferGeometry> geometry;
                std::shared_ptr<Material> material;// none: the field's
            };
            struct Level {
                std::shared_ptr<BufferGeometry> geometry;
                // The distance it begins to take over at (m). The first one's is 0, unless something else is drawn nearer.
                float from = 0.f;
                // The distance it has taken over by, at the latest where the next level begins. Not above `from`: at once.
                float full = 0.f;
                std::shared_ptr<Material> material;// none: the field's
                std::vector<Part> with{};          // drawn at the same places as `geometry`: a tree's crown with its trunk
            };
            struct Place {
                Matrix4 at;
                Color color{1.f, 1.f, 1.f};// multiplies the material's, linear
            };

            // `levels` from the nearest on. Beyond `farthest` nothing is drawn, and over the last `thins` metres before it the
            // copies fade away. `ends`, one to a place: where that last distance is taken to, if not to the place itself. For a
            // field that hands over to another in which many of its copies are one: they go together, by where that one stands.
            // `points`, one to a place: where every distance to it is taken to, if not to its foot. Copies with the same point
            // change level together.
            ScatterField(const std::vector<Level>& levels, const std::shared_ptr<Material>& material, std::vector<Place> places,
                         float farthest = 1e9f, float thins = 0.f, std::vector<Vector3> ends = {}, std::vector<Vector3> points = {});

            // Another way to spare the GL renderer what is out of view, for things that are few, costly and cast shadows into
            // view from outside of it, as trees: the rows in use are kept in small groups (InstancedMesh::rowGroups), of which
            // it draws those in each view and each shadow map. Without `compact`.
            void keepGroups();

            // From now on every distance is this share, at most 1, of what it was made with, for a camera that zooms. It has the
            // rows for that: it is made for the farthest zoom.
            void setReach(float share);

            // Once a frame, before it is rendered. It looks again when the camera has moved a twentieth or so of the way to
            // where the first level ends, so a copy that changes level at once does so at most that much nearer than its
            // distance says. `compact` for the GL renderer: it draws a mesh's rows up to its count, so the ones in use are kept
            // together at the front and only they count. The Vulkan renderer wants the count, and the rows, to stand still.
            // `view`, with `compact`: only what is in it has a row, which spares GL the vertices of all the others. What is
            // out of it then casts no shadow into it either.
            void update(const Vector3& camera, bool compact = false, const Frustum* view = nullptr);

            // Puts one copy somewhere else, from the next update() on, camera or no camera. `placed`: it did not go there, it is
            // simply there now, and leaves no trail.
            void move(size_t place, const Matrix4& at, bool placed = false);
            // Its colour, from then on too. Costlier than a move: a renderer looks at the colours of a mesh all at once.
            void paint(size_t place, const Color& color);

            [[nodiscard]] const std::vector<Place>& places() const;
            [[nodiscard]] const std::vector<std::shared_ptr<InstancedMesh>>& meshes() const;// one to a level
            [[nodiscard]] size_t drawn(size_t level) const;                                // copies with a row at that level now
            [[nodiscard]] size_t looked() const;// tiles and copies the last update() went over: what it cost

        private:
            struct Held {
                float from = 0.f, full = 0.f;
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
                // Where levels fade: how much of each row is drawn, and whether it is the one that comes.
                std::vector<float> share;
                std::unique_ptr<bool[]> coming;
                size_t shareLo = 0, shareHi = 0;
                Sphere reach;// round all parts of the level, at a scale of 1
            };
            // A row a place has. While one level fades into the next it has one in both.
            struct Spot {
                std::int32_t level = -1;
                std::uint32_t row = 0u;
            };
            using Levels = std::array<int, 2>;// those a place is to be drawn at, -1 none

            std::vector<Place> places_;
            // The places in an order in which those that lie together are next to each other: tile_ in a row are a tile. All
            // that is kept of each goes by its number in that order, and in here a place is that number.
            std::uint32_t tile_ = 64u;
            std::vector<std::uint32_t> order_;// which of places_ it is
            std::vector<std::uint32_t> rank_; // and back
            std::vector<Vector3> foot_, ends_;// `foot`: the point where one was given
            std::vector<std::array<Spot, 2>> on_;
            std::vector<std::uint8_t> isGone_, how_;// moved out of its tile's reach; since the last update 1 moved, 2 placed anew
            // Of each tile, and of each 64 tiles in a row: the middle as it was laid out, and how far the farthest place was.
            std::vector<Vector3> middle_, wideMiddle_;
            std::vector<float> radius_, wideRadius_;
            float reach_ = 0.f;                // the widest tile's
            std::vector<std::uint32_t> live_;  // of each tile: how many rows its places have
            std::vector<std::int32_t> settled_;// of each tile: the level all of it is drawn at, or kNobody, or kMixed
            std::vector<std::int32_t> still_;  // the same as last seen in fade(), rows that do not show yet left aside
            std::vector<std::uint8_t> inView_;
            std::vector<std::uint32_t> near_;// the tiles in range, or with a row, when it last looked
            std::vector<std::uint32_t> gone_, moved_;
            std::vector<Held> held_;
            std::vector<std::shared_ptr<InstancedMesh>> meshes_;
            std::vector<std::vector<std::shared_ptr<InstancedMesh>>> with_;// of each level: its other parts, row for row the same
            float farthest_, thins_, share_ = 1.f;
            bool fades_ = false, colored_ = false, compact_ = false, viewed_ = false, pointed_ = false, groups_ = false;
            std::uint32_t clock_ = 0u;                            // of Held::since
            Vector3 eye_{1e30f, 0.f, 0.f}, seen_{1e30f, 0.f, 0.f};// the camera, and where it was when the field last looked
            float stride_ = 0.f;                                  // how far the camera may go before it looks again, at most
            float step_ = 0.f;                                    // and this time
            float ahead_ = 0.f;                                   // where levels fade: a copy has its row this much before it shows
            float tall_ = 0.f, largest_ = 0.f;                    // how far a copy at a scale of 1 reaches; the largest scale
            std::uint32_t turn_ = 1u;                             // its own numbers for the steps
            size_t looked_ = 0;

            [[nodiscard]] const Place& placeOf(size_t place) const { return places_[order_[place]]; }
            void lay(bool compact);
            void give(size_t level, std::uint32_t page, std::uint32_t tile);
            [[nodiscard]] static std::uint32_t idlePage(const Held& h);
            [[nodiscard]] bool astray(const Held& h, size_t place) const;
            [[nodiscard]] bool room(int level, size_t place) const;
            [[nodiscard]] Spot* spot(size_t place, int level);
            void write(size_t level, size_t row, const Matrix4& at);
            void color(size_t level, size_t row, const Color& color);
            void show(size_t level, size_t row, float share, bool coming);
            [[nodiscard]] Levels levelsAt(size_t place, const Vector3& camera) const;
            [[nodiscard]] int levelOfAll(size_t tile, const Vector3& camera, float more) const;
            [[nodiscard]] bool visible(const Vector3& at, float radius, const Frustum* view) const;
            void findNear(const Vector3& camera);
            void fade(size_t place, const Vector3& camera);
            void leave(size_t place, Spot& spot);
            void enter(size_t place, int level);
            void send();
            void pace();
            void group(size_t level);
        };

    }// namespace vegetation

}// namespace threepp

#endif//THREEPP_EXTRAS_VEGETATION_SCATTERFIELD_HPP
