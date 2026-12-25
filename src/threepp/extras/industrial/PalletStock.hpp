// Pallets and the goods on them for a rack or a floor: a few of each kind, drawn instanced wherever they stand.

#ifndef THREEPP_INDUSTRIAL_PALLETSTOCK_HPP
#define THREEPP_INDUSTRIAL_PALLETSTOCK_HPP

#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/extras/industrial/PalletRack.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Rng.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace threepp::industrial::build {

    class PalletStock {

    public:
        // `room` is the most height the goods may take, without the pallet.
        PalletStock(std::uint64_t seed, float room);

        struct Laid {
            LoadKind load = LoadKind::None;
            float height = 0.f;// of the goods
            std::vector<ColliderBox> colliders;
        };
        // A pallet with something on it, often the same as on the last. `place` is its number for whoever asks.
        Laid lay(math::Rng& rng, const Matrix4& where, std::size_t place);

        // Adds the meshes of what was laid since the last call, and says which places they draw. All calls'
        // meshes share their geometries and materials.
        void addTo(Object3D& to, std::vector<PalletRack::Stock>* stock = nullptr);

    private:
        static constexpr int kPallets = 3;

        struct Batch {
            std::vector<Matrix4> where;
            std::vector<float> tones;
            std::vector<std::size_t> places;
        };
        struct Goods {
            bool made = false;
            std::shared_ptr<BufferGeometry> geometry;
            std::vector<ColliderBox> colliders;
            float height = 0.f;
            Batch batch;
        };

        std::uint64_t seed_;
        float room_;
        std::vector<ColliderBox> wooden_;
        std::array<std::shared_ptr<BufferGeometry>, kPallets> pallets_;
        std::array<Batch, kPallets> laid_;
        std::map<std::pair<int, int>, Goods> goods_;// by kind and variant
        std::map<int, std::shared_ptr<Material>> materials_;
        std::optional<std::pair<int, int>> before_;
    };

    // Matte or coloured instances that cast and receive shadows; `tones` scale each one's colour.
    void addInstances(Object3D& to, const char* name, const std::shared_ptr<BufferGeometry>& geometry,
                      const std::shared_ptr<Material>& material, const std::vector<Matrix4>& where, const std::vector<float>& tones = {});

}// namespace threepp::industrial::build

#endif//THREEPP_INDUSTRIAL_PALLETSTOCK_HPP
