// A run of selective pallet racking: frames of slotted uprights and bolted bracing, box beams hooked
// between them, and loaded EUR pallets, short side to the aisle.
//
// The run lies along x with its aisle side towards +z. Its origin is on the floor, in the middle of
// its footprint. Everything is drawn instanced, about twenty draws whatever the size of the run.
// The same parameters give the same rack.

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
        struct Params {
            int bays = 2;
            int levels = 3;          // pairs of beams above each other
            float bayWidth = 2.7f;   // clear width between uprights: 2.7 m holds three pallets, 1.8 m two
            float depth = 1.1f;      // over the uprights; the pallets reach 50 mm out on both sides
            float levelHeight = 1.6f;// floor to the top of the first beam, and from beam to beam
            float headroom = 0.5f;   // uprights above the last beam

            bool floorPallets = true;// pallets under the first beam too
            bool guards = true;      // column guards on the aisle side
            float fill = 0.88f;      // share of the places that hold a pallet
            std::uint64_t seed = 1;

            Color uprightColor{0x1d4a86};
            Color beamColor{0xe05a10};
            Color guardColor{0xf0b400};

            bool operator==(const Params&) const = default;
        };

        // A place for a pallet, in the rack's frame.
        struct Place {
            int bay = 0;
            int level = 0; // 0 is the floor
            int column = 0;// along the bay, from -x
            bool occupied = false;
            LoadKind load = LoadKind::None;
            Vector3 position;        // under the middle of the pallet
            float yaw = 0.f;         // about y, of a pallet with its length along x
            float loadHeight = 0.f;  // of the goods, without the pallet

            // The pallet and its goods in the frame of position and yaw. Empty without a pallet.
            std::vector<ColliderBox> colliders;
        };

        // Which places an instanced mesh of pallets or goods draws: its instance i is at
        // places()[places[i]]. A pallet and its goods have the same instance matrix.
        struct Stock {
            std::size_t child = 0;// index into the rack's children
            std::vector<std::size_t> places;
        };

        static std::shared_ptr<PalletRack> create();
        static std::shared_ptr<PalletRack> create(const Params& params);

        [[nodiscard]] const Params& params() const { return params_; }
        [[nodiscard]] const std::vector<Place>& places() const { return places_; }
        [[nodiscard]] const std::vector<Stock>& stock() const { return stock_; }

        // Boxes that stand in for the steel, in the rack's frame: uprights, bracing, beams and guards.
        // PalletRackPhysics.hpp makes PhysX bodies of these and of the places' own.
        [[nodiscard]] std::vector<ColliderBox> colliders() const;

        // Over the uprights.
        [[nodiscard]] float length() const;
        [[nodiscard]] float height() const;

        [[nodiscard]] static int palletsPerBay(float bayWidth);

    protected:
        explicit PalletRack(const Params& params);

    private:
        Params params_;
        std::vector<Place> places_;
        std::vector<Stock> stock_;

        // Middles along x of a frame and of a bay.
        [[nodiscard]] float frameX(int frame) const;
        [[nodiscard]] float bayX(int bay) const;

        void buildFrames();
        void buildBeams();
        void buildPallets();
    };

}// namespace threepp::industrial

#endif//THREEPP_PALLETRACK_HPP
