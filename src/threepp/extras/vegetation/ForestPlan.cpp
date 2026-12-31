#include "threepp/extras/vegetation/ForestPlan.hpp"

#include "threepp/extras/terrain/Land.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Rng.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <unordered_map>

using namespace threepp;
using namespace threepp::vegetation;

namespace {

    // Slow change over the land, about -0.7 to 0.7 and mostly near 0. `field` says which.
    float drift(float x, float z, float size, float field) {
        static const math::ImprovedNoise made;
        return made.noise(x / size, z / size, field);
    }

    // Which stands this seed has. Not a whole number, where the noise is 0 everywhere.
    float fieldOf(const ForestRules& rules) { return 0.37f + 5.13f * static_cast<float>(rules.seed % 1000u); }

    // The presets grow them all about as tall. In a wood the spruce stands well above the birches.
    float sizeOf(Species species) { return species == Species::Spruce ? 1.3f : species == Species::Birch ? 0.85f
                                                                                                        : 1.f; }

    float roomFor(Species species) {
        switch (species) {
            case Species::Oak: return 11.f;
            case Species::Pine: return 5.5f;
            case Species::Birch: return 4.5f;
            default: return 3.8f;
        }
    }

    // What stands already, in squares, so that a wood of any size is asked about its nearest trees only.
    class Taken {

    public:
        [[nodiscard]] bool hasRoom(float x, float z, float radius) const {
            const int i0 = of(x - radius), i1 = of(x + radius), j0 = of(z - radius), j1 = of(z + radius);
            for (int j = j0; j <= j1; ++j) {
                for (int i = i0; i <= i1; ++i) {
                    const auto found = squares_.find(key(i, j));
                    if (found == squares_.end()) continue;
                    for (const auto& [a, b] : found->second) {
                        if ((a - x) * (a - x) + (b - z) * (b - z) < radius * radius) return false;
                    }
                }
            }
            return true;
        }

        void add(float x, float z) { squares_[key(of(x), of(z))].emplace_back(x, z); }

    private:
        static constexpr float kSquare = 6.f;
        std::unordered_map<std::int64_t, std::vector<std::pair<float, float>>> squares_;

        static int of(float v) { return static_cast<int>(std::floor(v / kSquare)); }
        static std::int64_t key(int i, int j) { return static_cast<std::int64_t>(i) * 1000003 + j; }
    };

}// namespace

bool threepp::vegetation::isBush(Species species) { return species == Species::Hazel || species == Species::GreyWillow; }

int threepp::vegetation::variantsOf(Species species) { return species == Species::Oak ? 1 : 2; }

TreeParams threepp::vegetation::treeOf(Species species, int variant) {

    if (variant < 0 || variant >= variantsOf(species)) throw std::invalid_argument("treeOf: there is no such variant");
    TreeParams out;
    applyPreset(static_cast<int>(species), out);
    // Real stands are never of one green. `hue` below 0 is toward yellow, above it toward blue.
    const auto leaves = [&](unsigned int seed, float hue, float lift) {
        out.seed = seed;
        out.leafColor = {std::clamp(out.leafColor[0] * (1.f - hue * 0.55f) + lift, 0.f, 1.f),
                         std::clamp(out.leafColor[1] * (1.f - hue * 0.16f) + lift, 0.f, 1.f),
                         std::clamp(out.leafColor[2] * (1.f + hue * 0.75f) + lift * 0.6f, 0.f, 1.f)};
    };
    const bool first = variant == 0;
    switch (species) {
        case Species::Oak: leaves(101u, 0.f, 0.f); break;
        case Species::Spruce: first ? leaves(303u, 0.f, -0.012f) : leaves(505u, -0.06f, 0.f); break;
        case Species::Birch: first ? leaves(404u, -0.35f, 0.03f) : leaves(606u, -0.10f, 0.f); break;
        case Species::Pine: leaves(first ? 8u : 5u, 0.f, 0.f); break;
        case Species::Hazel: leaves(first ? 1u : 3u, 0.f, 0.f); break;
        case Species::GreyWillow: leaves(first ? 1u : 2u, 0.f, 0.f); break;
    }
    return out;
}

// ── what a place is to a wood ───────────────────────────────────────────────

namespace {

    ForestSite siteOf(const terrain::Site& site, const ForestRules& rules, float x, float z) {

        const float field = fieldOf(rules);
        ForestSite out;
        // An even hillside is neither moist nor dry. High up it is drier, and where the sun bakes it.
        out.moist = std::clamp(1.6f * (site.wet - 0.12f) + 0.5f * (site.low - 0.6f) - 0.15f * site.rise - 0.4f * (site.sun - 1.f) + 0.6f * drift(x, z, 60.f, field + 3.f), -1.f, 1.f);

        // A glade: where the noise is low, and more of them the less cover there is to be.
        const float open = drift(x, z, 52.f, field) + 0.5f * (std::clamp(rules.cover, 0.f, 1.f) - 0.75f);
        out.glade = open < -0.14f;
        out.edge = std::clamp(1.f - (open + 0.14f) / 0.16f, 0.f, 1.f);
        out.thick = std::clamp(0.45f + 2.4f * drift(x, z, 28.f, field + 31.f), 0.04f, 1.f);

        // The wind on a ridge keeps the trees down as so many metres more would. Nor is there soil on its very crest.
        const float crest = std::max(site.crest, 0.f);
        const float line = rules.treeline + 0.12f * rules.thins * drift(x, z, 90.f, field + 41.f) - 5.f * crest;
        out.grown = std::isfinite(rules.treeline) ? std::clamp((line - site.height) / std::max(rules.thins, 1.f), 0.f, 1.f) : 1.f;
        out.grown *= 1.f - std::clamp((site.crest - 4.f) / 5.f, 0.f, 1.f);
        out.thick *= std::min(1.f, 1.6f * out.grown);
        return out;
    }

}// namespace

ForestSite threepp::vegetation::forestSite(const terrain::Land& land, const ForestRules& rules, float x, float z) { return siteOf(land.at(x, z), rules, x, z); }

// ── the wood ────────────────────────────────────────────────────────────────

ForestPlan threepp::vegetation::planForest(const terrain::Land& land, const ForestRules& rules) {

    if (!(rules.spacing > 0.f)) throw std::invalid_argument("planForest: the spacing must be above 0");

    ForestPlan plan;
    Taken taken;
    math::Rng rng(rules.seed * 2654435761u + 17u);
    const auto u01 = [&] { return rng.nextFloat(); };
    const float half = 0.5f * land.size() - 1.f;
    const auto anywhere = [&] { return rng.nextFloat(-half, half); };

    std::map<std::pair<Species, int>, TreeParams> models;
    for (const auto species : kSpecies) {
        for (int v = 0; v < variantsOf(species); ++v) models[{species, v}] = treeOf(species, v);
    }

    // As tall as this one would be on this ground: whether it may stand there, and its place.
    const auto stand = [&](Species species, int variant, float x, float z, float size, const terrain::Site& site) {
        const auto& model = models.at({species, variant});
        PlannedTree tree;
        tree.species = species;
        tree.variant = variant;
        tree.scale = size * sizeOf(species);
        tree.height = tree.scale * (model.trunkHeight + model.crownHeight);
        tree.trunk = tree.scale * model.trunkRadius;
        tree.crown = tree.scale * model.crownRadiusX;
        const float turn = u01() * math::TWO_PI;
        if (land.blocks(x, z, tree.height)) return false;
        Quaternion q;
        q.setFromAxisAngle({0, 1, 0}, turn);
        // It shows its roots, so it stands on the ground and along it.
        tree.foot.set(x, site.height - (species == Species::Oak || isBush(species) ? 0.03f : 0.01f), z);
        tree.place.compose(tree.foot, q, {tree.scale, tree.scale, tree.scale});
        followSlope(tree.place, -site.normal.x / site.normal.y, -site.normal.z / site.normal.y);
        (isBush(species) ? plan.bushes : plan.trees).push_back(tree);
        taken.add(x, z);
        return true;
    };

    const float field = fieldOf(rules), closeness = rules.spacing / 11.f;
    const int wanted = static_cast<int>(std::clamp(rules.cover, 0.f, 1.f) * 4.f * half * half / (rules.spacing * rules.spacing));
    int grown = 0, young = 0;
    // Each try stands for a piece of ground, whatever grows there: where most of it is water, rock and road, the rest is no
    // thicker for that.
    for (int attempt = 0; attempt < wanted * 6; ++attempt) {
        const float x = anywhere(), z = anywhere();
        const float chance = u01(), warmth = u01(), pick = u01(), vary = u01(), other = u01();
        if (land.blocks(x, z, 6.f)) continue;
        const auto site = land.at(x, z);
        const ForestSite wood = siteOf(site, rules, x, z);
        if (wood.glade || site.slope > rules.steepest || chance > wood.thick || wood.grown < 0.12f) continue;
        if (site.water < 0.8f) continue;

        // What holds this patch.
        const float shade = 1.f - site.sun, bank = std::exp(-std::max(site.water, 0.f) / 7.f);
        const float spruce = std::exp(4.5f * (drift(x, z, 55.f, field + 7.f) + 0.35f * wood.moist + 0.25f * shade));
        const float pine = std::exp(4.5f * (drift(x, z, 55.f, field + 13.f) - 0.35f * wood.moist - 0.25f * shade));
        const float birch = std::exp(4.5f * drift(x, z, 35.f, field + 19.f)) *
                            (0.3f + 1.6f * wood.edge + 0.8f * std::max(wood.moist - 0.3f, 0.f) + 2.5f * bank + 2.5f * (1.f - wood.grown));
        const float oak = 0.3f * std::clamp(5.f * (site.sun - 1.04f), 0.f, 1.f) * std::clamp(3.f * (site.low - 0.6f), 0.f, 1.f) * wood.grown;
        Species species = Species::Birch;
        if (warmth < oak) species = Species::Oak;
        else if (pick * (spruce + pine + birch) < spruce) species = Species::Spruce;
        else if (pick * (spruce + pine + birch) < spruce + pine) species = Species::Pine;
        if (!taken.hasRoom(x, z, closeness * roomFor(species))) continue;

        // About one age to a patch; smaller toward the open and on poor rises.
        const float age = std::clamp(0.5f + 1.1f * drift(x, z, 35.f, field + 23.f), 0.f, 1.f);
        float size = (1.2f + 0.85f * age + 0.3f * (vary - 0.5f)) * (1.f - 0.2f * wood.edge) * (0.3f + 0.7f * wood.grown);
        if (species == Species::Pine) size *= 1.f - 0.25f * std::clamp(site.rise / 3.f, 0.f, 1.f);
        // A pine with light round it keeps its low limbs.
        const bool open = wood.edge > 0.3f || site.rise > 1.2f || wood.thick < 0.3f || wood.grown < 0.6f;
        const auto variant = [&](float u) { return species == Species::Oak ? 0 : species == Species::Pine ? (open ? 1 : 0)
                                                                                                         : (u < 0.5f ? 1 : 0); };
        if (!stand(species, variant(other), x, z, size, site)) continue;
        ++grown;
        if (species == Species::Oak) continue;

        const auto beside = [&](float nearest, float farthest, float clear, float scale) {
            const float a = u01() * math::TWO_PI, d = rng.nextFloat(nearest, farthest), u = u01();
            const float bx = x + d * std::cos(a), bz = z + d * std::sin(a);
            if (!land.covers(bx, bz) || !taken.hasRoom(bx, bz, clear)) return false;
            const auto there = land.at(bx, bz);
            if (there.slope > rules.steepest || there.water < 0.8f) return false;
            return stand(species, variant(u), bx, bz, size * scale, there);
        };
        // Company: birches in clumps of stems, the conifers in groups.
        const float together = u01(), both = u01();
        if (together < 0.45f) {
            const bool birches = species == Species::Birch;
            for (int i = both < 0.35f ? 2 : 1; i > 0; --i) {
                const float scale = 0.7f + 0.25f * u01();
                beside(birches ? 1.3f : 2.5f, birches ? 2.6f : 5.f, birches ? 1.2f : 2.2f, scale);
            }
        }
        // Young growth where a glade lets the light in.
        const float light = u01(), many = u01();
        if (wood.edge > 0.25f && young < grown / 5 && light < 0.6f) {
            for (int i = 2 + static_cast<int>(3.f * many); i > 0; --i) {
                const float scale = 0.2f + 0.2f * u01();
                if (beside(2.f, 7.f, 1.2f, scale)) ++young;
            }
        }
    }

    // Bushes in thickets, round the glades, in the wet and along the streams.
    const int tries = static_cast<int>(4.f * half * half / 60.f);
    for (int attempt = 0; attempt < tries; ++attempt) {
        const float x = anywhere(), z = anywhere(), chance = u01(), many = u01();
        if (land.blocks(x, z, 2.f)) continue;
        const auto site = land.at(x, z);
        const ForestSite wood = siteOf(site, rules, x, z);
        const bool rim = wood.edge > 0.3f && !(wood.glade && wood.edge >= 1.f && chance > 0.25f), bank = site.water < 9.f;
        if (site.slope > rules.steepest || wood.grown < 0.3f || !(rim || bank || wood.moist > 0.45f)) continue;
        if (chance > (bank ? 0.6f : 0.12f)) continue;
        const auto species = bank || wood.moist > 0.35f || !rim ? Species::GreyWillow : Species::Hazel;
        for (int i = 3 + static_cast<int>(5.f * many); i > 0; --i) {
            const float bx = x + rng.nextFloatSpread(9.f), bz = z + rng.nextFloatSpread(9.f);
            const float size = 0.6f + 0.55f * u01(), kind = u01();
            if (!land.covers(bx, bz) || !taken.hasRoom(bx, bz, 1.5f * size)) continue;
            const auto there = land.at(bx, bz);
            if (there.slope > rules.steepest || there.water < 0.3f) continue;
            stand(species, kind < 0.5f ? 0 : 1, bx, bz, size, there);
        }
    }
    return plan;
}

std::vector<Matrix4> ForestPlan::places(Species species, int variant) const {

    std::vector<Matrix4> out;
    for (const auto& t : isBush(species) ? bushes : trees) {
        if (t.species == species && t.variant == variant) out.push_back(t.place);
    }
    return out;
}

std::vector<terrain::ColliderPost> ForestPlan::trunks() const {

    std::vector<terrain::ColliderPost> out;
    for (const auto& t : trees) out.push_back({t.foot, t.trunk, 0.6f * t.height});
    return out;
}

std::vector<terrain::ColliderPost> ForestPlan::trunks(Species species, int variant) const {

    std::vector<terrain::ColliderPost> out;
    for (const auto& t : trees) {
        if (t.species == species && t.variant == variant) out.push_back({t.foot, t.trunk, 0.6f * t.height});
    }
    return out;
}
