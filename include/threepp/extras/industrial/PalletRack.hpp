// A run of selective pallet racking: frames of slotted uprights and bolted bracing, box beams hooked
// between them, and loaded EUR pallets, short side to the aisle.
//
// The run lies along x with its aisle side towards +z. Its origin is on the floor, in the middle of
// its footprint. Everything is drawn instanced, about twenty draws whatever the size of the run.
// The same parameters give the same rack.
//
// What is smaller than a pixel from 12 m on, or 20 m for the uprights, is left out there: each child
// but the feet is an LOD of two instanced meshes with the same instances. It goes by the nearest of
// these. In a copy of the rack, or one from a saved scene, it goes by the rack's origin, and a long
// run changes later. A view added with VulkanRenderer::addView shows what the main camera chose: for a
// robot's camera, set autoUpdate of the LODs to false before the first frame, and all stay detailed.
//
// One rack can also be many runs, each where Params::runs puts it: all of them share their geometries
// and materials, and each has its own draws, so that one out of sight costs none.

#ifndef THREEPP_PALLETRACK_HPP
#define THREEPP_PALLETRACK_HPP

#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace threepp::industrial {

    class PalletRack: public Group {

    public:
        // Where a run stands: its origin on the floor, its turn about y, and its bays.
        struct Run {
            float x = 0.f, z = 0.f;
            float yaw = 0.f;
            int bays = 1;

            bool operator==(const Run&) const = default;
        };

        struct Params {
            int bays = 2;
            std::vector<Run> runs;   // these instead of one run of `bays` at the origin
            int levels = 3;          // pairs of beams above each other
            float bayWidth = 2.7f;   // clear width between uprights: 2.7 m holds three pallets, 1.8 m two
            float depth = 1.1f;      // over the uprights; the pallets reach 50 mm out on both sides
            float levelHeight = 1.6f;// floor to the top of the first beam, and from beam to beam
            float headroom = 0.5f;   // uprights above the last beam
            float clearance = 0.08f; // free height over the goods, up to the next beam

            bool floorPallets = true;// pallets under the first beam too
            bool guards = true;      // column guards on the aisle side
            bool labels = true;      // with bars, on the beams under the pallets
            float fill = 0.88f;      // share of the places that hold a pallet
            std::uint64_t seed = 1;

            Color uprightColor{0x1d4a86};
            Color beamColor{0xe05a10};
            Color guardColor{0xf0b400};

            bool operator==(const Params&) const = default;
        };

        // A place for a pallet, in the rack's frame.
        struct Place {
            int run = 0;
            int bay = 0;   // of the run, from its -x
            int level = 0; // 0 is the floor
            int column = 0;// along the bay, from the run's -x
            bool occupied = false;
            LoadKind load = LoadKind::None;
            Vector3 position;        // under the middle of the pallet
            float yaw = 0.f;         // about y, of a pallet with its length along x
            float loadHeight = 0.f;  // of the goods, without the pallet
            // makeLoadGeometry() and makeLoadPieces() of (load, loadRoom, loadSeed) are the goods that stand here.
            float loadRoom = 0.f;
            std::uint64_t loadSeed = 0;

            // The pallet and its goods in the frame of position and yaw. Empty without a pallet.
            std::vector<ColliderBox> colliders;
        };

        // Which places a child of the rack draws, pallets or goods: instance i of its meshes is at places()[places[i]].
        // To move one, move it in the first mesh, which is the one that is drawn. The second follows. In a copy of the
        // rack, move it in both. A pallet and its goods have the same instance matrix.
        struct Stock {
            std::size_t child = 0;// index into the rack's children
            std::vector<std::size_t> places;
            bool goods = false;// or the pallets under them
        };

        static std::shared_ptr<PalletRack> create();
        static std::shared_ptr<PalletRack> create(const Params& params);

        [[nodiscard]] const Params& params() const { return params_; }
        [[nodiscard]] const std::vector<Place>& places() const { return places_; }
        [[nodiscard]] const std::vector<Stock>& stock() const { return stock_; }

        // Boxes that stand in for the steel, in the rack's frame: uprights, bracing, beams and guards.
        // PalletRackPhysics.hpp makes PhysX bodies of these and of the places' own.
        [[nodiscard]] std::vector<ColliderBox> colliders() const;

        // All of them, also where it is only one.
        [[nodiscard]] const std::vector<Run>& runs() const { return runs_; }

        // Over the uprights; the length is that of the first run.
        [[nodiscard]] float length() const { return lengthOf(runs_.front()); }
        [[nodiscard]] float height() const;

        [[nodiscard]] static int palletsPerBay(float bayWidth);

    protected:
        explicit PalletRack(const Params& params);

    private:
        Params params_;
        std::vector<Run> runs_;
        std::vector<Place> places_;
        std::vector<Stock> stock_;

        [[nodiscard]] float lengthOf(const Run& run) const;
        // Middles along x of a frame and of a bay, in the run's frame.
        [[nodiscard]] float frameX(const Run& run, int frame) const;
        [[nodiscard]] float bayX(const Run& run, int bay) const;

        void buildFrames();
        void buildBeams();
        void buildPallets();
    };

}// namespace threepp::industrial

#endif//THREEPP_PALLETRACK_HPP
