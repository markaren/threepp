// Which tree stands where on a piece of land. One set of rules, that every scene can share:
//
// The ground decides. Spruce holds the moist hollows and the shaded side, pine the dry rises and the sunny slopes, birch
// the rims of the glades, the wet and the banks of a stream, and now and then an oak a warm low slope. A kind holds a patch
// of ground, its trees come in groups of about one age, and young ones come up where a glade lets the light in. Hazel grows
// round the glades and grey willow in the wet. Toward the tree line the wood thins out and gets lower, and it ends sooner on
// a ridge than in a hollow. Nothing stands on a road, in a stream, or where Corridors keeps the ground clear.
//
//   const auto plan = vegetation::planForest(land, {.seed = 4});
//   for (const auto species : vegetation::kSpecies) {
//       for (int v = 0; v < vegetation::variantsOf(species); ++v) {
//           const auto model = vegetation::treeOf(species, v);
//           const auto levels = vegetation::buildTreeLevels(model, vegetation::makeTreeSkin(model));
//           scene.add(vegetation::makeStand(levels, plan.places(species, v)));
//       }
//   }
//
// The same land and seed give the same wood with every compiler.

#ifndef THREEPP_EXTRAS_VEGETATION_FORESTPLAN_HPP
#define THREEPP_EXTRAS_VEGETATION_FORESTPLAN_HPP

#include "threepp/extras/terrain/OnLand.hpp"
#include "threepp/extras/vegetation/TreeGenerator.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector3.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace threepp::terrain {
    class Land;
}

namespace threepp::vegetation {

    // Numbered as applyPreset's.
    enum class Species { Oak = 0,
                         Spruce = 1,
                         Birch = 2,
                         Pine = 4,
                         Hazel = 5,
                         GreyWillow = 6 };
    inline constexpr std::array<Species, 6> kSpecies{Species::Oak, Species::Spruce, Species::Birch, Species::Pine, Species::Hazel, Species::GreyWillow};

    [[nodiscard]] bool isBush(Species species);

    // How many models there are of a kind. The pines are not alike: 0 is that of the wood, with a long bare bole, and 1
    // that of the open, with limbs low down.
    [[nodiscard]] int variantsOf(Species species);
    [[nodiscard]] TreeParams treeOf(Species species, int variant);

    struct ForestRules {
        std::uint64_t seed = 1;
        float spacing = 11.f;// metres: how far apart the grown trees stand, about, before their company
        float cover = 0.75f; // how much of the ground is wood
        float steepest = 0.65f;// metres up for each metre on: no tree stands on steeper ground

        // Metres, as heights are. The wood ends there, and is lower for `thins` below it.
        float treeline = std::numeric_limits<float>::infinity();
        float thins = 60.f;
    };

    // What a place is to a wood.
    struct ForestSite {
        float moist = 0;// above 0 a moist hollow, below it a dry rise: -1 to 1
        float edge = 0; // 1 at the rim of a glade and in it, 0 deep in the wood
        float thick = 0;// how close the trees stand: 0 to 1
        float grown = 1;// how tall they get here, 0 above the tree line
        bool glade = false;
    };
    [[nodiscard]] ForestSite forestSite(const terrain::Land& land, const ForestRules& rules, float x, float z);

    struct PlannedTree {
        Species species = Species::Spruce;
        int variant = 0;
        Vector3 foot;
        float scale = 1;       // of its model
        float height = 0;      // metres, about
        float trunk = 0;       // the radius of its stem, metres
        float crown = 0;       // the radius of its crown, metres
        Matrix4 place;         // of its model, along the slope it stands on
    };

    struct ForestPlan {
        std::vector<PlannedTree> trees, bushes;

        // For makeStand().
        [[nodiscard]] std::vector<Matrix4> places(Species species, int variant) const;
        // What one runs into. A bush gives way.
        [[nodiscard]] std::vector<terrain::ColliderPost> trunks() const;
        [[nodiscard]] std::vector<terrain::ColliderPost> trunks(Species species, int variant) const;
    };

    [[nodiscard]] ForestPlan planForest(const terrain::Land& land, const ForestRules& rules = {});

}// namespace threepp::vegetation

#endif//THREEPP_EXTRAS_VEGETATION_FORESTPLAN_HPP
