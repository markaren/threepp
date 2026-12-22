// CANOPY FOREST — plant instanced trees where a canopy height model says forest
// stands, at the height it measured.
//
// A lidar surface model minus the terrain model (DOM - DTM) is a canopy height
// model (CHM): metres of vegetation above the ground, per cell. That is not a
// hint about where forest *could* grow — it is a measurement of where forest IS,
// and how tall it is. Scattering trees by slope/elevation rules invents a forest;
// reading the CHM reproduces the one that was flown.
//
// Three steps, each usable on its own:
//
//   detectTreeSites()      CHM local maxima (a crown is a bump) → (x, z, height),
//                          thinned so crowns of the found heights can coexist.
//   makeForestTreeVariant()  one prototype: trunk + leaf geometry, bark + leaf
//                          materials, and the prototype's own height so an
//                          instance can be scaled to the measured canopy value.
//   buildCanopyForest()    sites × species rules × variants → InstancedMesh pairs
//                          (trunks, leaves) under a parent, two LOD tiers.
//
// The height function passed to the builder MUST be the same one the terrain
// tiles bake from (the provider's `height`), not the raw DEM: a provider that
// adds cliff relief or trenches roads moves the surface the trees have to stand
// on, and a base sampled from the raw grid then floats or sinks by that delta.
//
// No terrain dependency beyond terrain::HeightGrid (read-only), so this header
// works with any float grid: a DEM pack, a procedural field, or a synthetic test
// grid.

#ifndef THREEPP_CANOPYFOREST_HPP
#define THREEPP_CANOPYFOREST_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/extras/terrain/TerrainTiles.hpp"
#include "threepp/extras/vegetation/TreeGenerator.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/extras/vegetation/TreeTextures.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/Mesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <unordered_map>
#include <vector>

namespace threepp::vegetation {

    // ── Sites ───────────────────────────────────────────────────────────────

    struct TreeSite {
        float x = 0.f, z = 0.f;    // world position (the grid's own frame)
        float canopyHeight = 0.f;  // metres of vegetation at this cell (CHM value)
        // Mean canopy over the 8 neighbours: how tall the STAND around this
        // crown is. A 16 m tree alone in a garden and a 16 m tree in a
        // plantation are different species, and only this tells them apart.
        float standHeight = 0.f;
    };

    struct CanopySiteOptions {
        // A cell is a crown apex when it is the maximum of a (2·windowRadius+1)²
        // window. 5×5 on a 1 m grid ⇒ crowns no closer than ~2 m before thinning.
        int windowRadius = 2;
        float minHeight = 2.5f;// below this the CHM is scrub, noise, or a wall edge

        // Crown radius as a fraction of tree height, and how much of the summed
        // radii two neighbours may overlap. Spruce crowns run ~0.2·H wide; letting
        // them overlap 30% keeps a closed canopy without stacking trunks.
        float crownRadiusFactor = 0.2f;
        float spacingFactor = 0.7f;

        // DOM - DTM on a near-vertical face is largely REGISTRATION NOISE: the two
        // models disagree by metres horizontally, and on a 70° wall a 1 m
        // horizontal shift reads as 3 m of "canopy". Gate on the DEM's own slope.
        float maxSlopeDeg = 65.f;
        float slopeEpsilon = 3.f;// metres, central-difference arm for the slope

        // ── Treeline ─────────────────────────────────────────────────────
        // A CHM does not know what a tree is; it knows DOM - DTM. Above the real
        // treeline that difference is registration noise on rock, and this pack
        // shows it plainly (share of land cells with canopy >= 2.5 m, geiranger):
        //
        //   600-700 m  57.1%   isolated 0.9%     700-800 m  40.1%   2.8%
        //   800-900 m  15.2%   isolated 5.9%     900-1000 m  1.5%  13.8%
        //   1000-1100  0.6%    isolated 17.5%    1200+       0.1%  19-36%
        //
        // The forest ends at ~850 m; everything above is single cells on 45-100°
        // rock. Without an elevation term the detector plants them, and the shot
        // grows spruce on the plateau.
        //
        // <= 0 ⇒ measure it from the grids: the lowest elevation band above the
        // canopy peak whose canopy fraction drops under `treelineFraction`.
        float treelineElevation = 0.f;
        // The line is not a contour: it dips into gullies and rides ridges.
        // World-anchored value noise, so it does not swim when the ROI moves.
        float treelineFeather = 60.f;// metres, ±
        float treelineFraction = 0.10f;
        float treelineBand = 50.f;// metres per histogram bucket
        // Inside the feather the stand goes to krummholz: canopy heights are
        // pulled toward this so the species rule picks scrub, not spruce.
        float treelineScrubHeight = 5.f;

        // Neighbourhood support: a real crown sits in a stand. A peak needs at
        // least this many of its 8 neighbours carrying canopy >= supportHeight.
        // A registration spike on a cliff has none, at ANY elevation.
        int minNeighborSupport = 5;
        float supportHeight = 2.f;

        // Above `highSlopeElevation` the CHM noise floor rises with the terrain
        // (45-100% of the "canopy" cells up there sit on slopes > 45°), so the
        // slope gate tightens.
        float highSlopeElevation = 600.f;
        float highMaxSlopeDeg = 40.f;

        // Ground gate: the sea sheet and any carved bathymetry sit at/below this.
        float seaLevel = 0.f;
        float minGroundHeight = 0.5f;// metres above seaLevel

        // A CHM is DOM − DTM: EVERY tall thing the lidar saw is "canopy". On a
        // fjord that is trees; over a town it is also roofs, cranes, ship
        // superstructure, church spires and moored masts. The height cap kills
        // the tall end of that list outright (the Ålesund pack: p99 of the peaks
        // is 22 m, the max is 43 m and it is a crane).
        //
        // Off by default. Shipped at 28 m it was a global rule, and a global
        // rule about harbour cranes is wrong on a fjord: it dropped 14 126 cells
        // on geiranger, where a 30 m spruce is just a spruce. The CALLER knows
        // whether its pack has a harbour in it (the demo turns it on for packs
        // with buildings), and no gate at all is the right default for a
        // vegetation header.
        float maxCanopyHeight = 1e9f;

        // ...and the rest needs geometry the CHM does not carry: footprints,
        // pavement, pier decks, parking lots. The caller composes those into ONE
        // predicate — `true` rejects the site. Called after the cheap grid gates
        // (support / ground / treeline / slope), so it runs on a few per cent of
        // the cells, and it must be pure: the site pass may be reused.
        std::function<bool(float x, float z)> reject;

        // Region of interest (world units). A 4 km pack is 16 M cells; a shot only
        // ever looks at part of it, and the instance budget is spent there.
        float centerX = 0.f, centerZ = 0.f;
        float halfExtent = 1e9f;
    };

    // What the gates did — so a demo can print the treeline it measured and the
    // highest tree it actually planted instead of asserting the forest stopped.
    struct CanopySiteReport {
        int peaks = 0;             // CHM local maxima over the ROI
        int rejectedSupport = 0;   // isolated spikes (no stand around them)
        int rejectedTreeline = 0;  // above the feathered treeline
        int rejectedHighSlope = 0; // steep AND high
        int rejectedSlope = 0;     // the plain slope gate
        int rejectedGround = 0;    // sea / bathymetry
        int rejectedTall = 0;      // CELLS over maxCanopyHeight (cranes, spires,
                                   // ships) — counted before the peak test, so
                                   // this is a cell count, not a peak count
        int rejectedMasked = 0;    // the caller's predicate (roofs, roads, quays)
        float treelineElevation = 0.f;// measured or supplied
        float highestSite = 0.f;      // ground elevation of the top planted site
    };

    namespace detail {

        // World-anchored value noise, ~`wavelength` metres. Anchored so the
        // treeline does not swim when the region of interest moves with the
        // camera: the same (x, z) always gets the same offset.
        inline float valueNoise2D(float x, float z, float wavelength) {
            const auto hash = [](int a, int b) {
                std::uint32_t h = static_cast<std::uint32_t>(a) * 374761393u +
                                  static_cast<std::uint32_t>(b) * 668265263u;
                h = (h ^ (h >> 13)) * 1274126177u;
                return static_cast<float>((h ^ (h >> 16)) & 0xffffffu) / 16777215.f;
            };
            const float gx = x / wavelength, gz = z / wavelength;
            const int ix = static_cast<int>(std::floor(gx)), iz = static_cast<int>(std::floor(gz));
            const float fx = gx - static_cast<float>(ix), fz = gz - static_cast<float>(iz);
            const float sx = fx * fx * (3.f - 2.f * fx), sz = fz * fz * (3.f - 2.f * fz);
            const float a = hash(ix, iz) + (hash(ix + 1, iz) - hash(ix, iz)) * sx;
            const float b = hash(ix, iz + 1) + (hash(ix + 1, iz + 1) - hash(ix, iz + 1)) * sx;
            return (a + (b - a) * sz) * 2.f - 1.f;// [-1, 1]
        }

    }// namespace detail

    // Local maxima of `canopy`, gated by `dem` slope/height, thinned by crown size.
    // Both grids must share the same frame (a pack's CHM and DEM do by
    // construction). Pure: neither grid is modified.
    inline std::vector<TreeSite> detectTreeSites(const terrain::HeightGrid& canopy,
                                                 const terrain::HeightGrid& dem,
                                                 const CanopySiteOptions& o,
                                                 CanopySiteReport* report = nullptr) {
        std::vector<TreeSite> out;
        if (!canopy.valid() || !dem.valid()) return out;

        const int dim = canopy.dim();
        const float world = canopy.worldSize();
        const float step = world / static_cast<float>(dim - 1);
        const float half = world * 0.5f;
        // Pack grids are centred on the pack origin (GeoTerrainPack contract), and
        // HeightGrid does not expose its centre; the caller's world frame is that
        // frame, so index → world is the plain centred mapping.
        const auto gx = [&](int ix) { return -half + static_cast<float>(ix) * step; };
        const auto gz = [&](int iz) { return -half + static_cast<float>(iz) * step; };

        const auto& c = canopy.data();
        const auto at = [&](int ix, int iz) { return c[static_cast<size_t>(iz) * dim + ix]; };

        // Restrict the scan to the region of interest, in index space.
        const int r = std::max(1, o.windowRadius);
        const auto clampIx = [&](float v) {
            return std::clamp(static_cast<int>(std::floor((v + half) / step)), r, dim - 1 - r);
        };
        const int ix0 = clampIx(o.centerX - o.halfExtent), ix1 = clampIx(o.centerX + o.halfExtent);
        const int iz0 = clampIx(o.centerZ - o.halfExtent), iz1 = clampIx(o.centerZ + o.halfExtent);

        const float cosMax = std::cos(o.maxSlopeDeg * math::DEG2RAD);
        const float cosHigh = std::cos(o.highMaxSlopeDeg * math::DEG2RAD);

        // ── Treeline, measured from the pack ─────────────────────────────
        // Canopy fraction per elevation band over the ROI: walk up from the band
        // that holds the most forest and take the first band whose fraction falls
        // under `treelineFraction`. That is the elevation where "canopy" stops
        // being a stand and starts being noise, and it is a property of THIS
        // terrain — a coastal pack and an inland one do not share a treeline.
        float treeline = o.treelineElevation;
        if (treeline <= 0.f) {
            const float band = std::max(10.f, o.treelineBand);
            std::vector<int> land, wood;
            land.reserve(64);
            wood.reserve(64);
            for (int iz = iz0; iz <= iz1; iz += 2) {
                for (int ix = ix0; ix <= ix1; ix += 2) {
                    const float g = dem.sampleBilinear(gx(ix), gz(iz));
                    if (g < o.seaLevel + o.minGroundHeight) continue;
                    const auto b = static_cast<size_t>(std::max(0.f, g) / band);
                    if (b >= land.size()) {
                        land.resize(b + 1, 0);
                        wood.resize(b + 1, 0);
                    }
                    ++land[b];
                    if (at(ix, iz) >= o.minHeight) ++wood[b];
                }
            }
            // Start above the band with the most forest (a band with 5 land cells
            // and 1 tree is 20% and means nothing, so require a real sample).
            size_t peakBand = 0;
            float best = 0.f;
            for (size_t b = 0; b < land.size(); ++b) {
                if (land[b] < 200) continue;
                const float f = static_cast<float>(wood[b]) / static_cast<float>(land[b]);
                if (f > best) {
                    best = f;
                    peakBand = b;
                }
            }
            // A treeline only means something when there IS a stand to end. If
            // even the best band is under the threshold (a synthetic grid, a
            // pack with a handful of trees, a single flat elevation), the gate
            // stays inert rather than cutting the forest at its own elevation —
            // which is what a naive "first band under the threshold" walk does
            // when the whole grid sits in ONE band.
            treeline = 1e9f;
            if (best >= o.treelineFraction) {
                for (size_t b = peakBand + 1; b < land.size(); ++b) {
                    if (land[b] < 200) continue;
                    const float f = static_cast<float>(wood[b]) / static_cast<float>(land[b]);
                    if (f < o.treelineFraction) {
                        treeline = static_cast<float>(b) * band;
                        break;
                    }
                }
            }
        }
        if (report) report->treelineElevation = treeline;

        std::vector<TreeSite> peaks;
        peaks.reserve(4096);
        for (int iz = iz0; iz <= iz1; ++iz) {
            for (int ix = ix0; ix <= ix1; ++ix) {
                const float h = at(ix, iz);
                if (h < o.minHeight) continue;
                // Height cap FIRST (before the window scan): a cell over the cap
                // is not a site, and skipping it early is also the cheap path.
                // Its value still takes part in its NEIGHBOURS' maximum tests
                // through at(), so a cell beside a crane is not promoted to a
                // peak by the crane's removal.
                if (o.maxCanopyHeight > 0.f && h > o.maxCanopyHeight) {
                    if (report) ++report->rejectedTall;// CELLS, not peaks
                    continue;
                }
                // Strict on the already-visited half of the window, non-strict on
                // the rest: a flat plateau of equal values then yields exactly one
                // peak (its first cell) instead of one per cell.
                bool isMax = true;
                for (int dz = -r; dz <= r && isMax; ++dz)
                    for (int dx = -r; dx <= r; ++dx) {
                        if (dx == 0 && dz == 0) continue;
                        const float n = at(ix + dx, iz + dz);
                        const bool earlier = dz < 0 || (dz == 0 && dx < 0);
                        if (earlier ? n >= h : n > h) {
                            isMax = false;
                            break;
                        }
                    }
                if (!isMax) continue;
                if (report) ++report->peaks;

                // Neighbourhood support. A crown 5 m across covers most of a 3×3
                // window on a 1 m grid; a DOM/DTM misregistration on a cliff edge
                // is one cell wide. This is the cheapest separator there is, and
                // unlike the elevation gate it is true everywhere.
                if (o.minNeighborSupport > 0) {
                    int sup = 0;
                    for (int dz = -1; dz <= 1; ++dz)
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dz == 0) continue;
                            if (at(ix + dx, iz + dz) >= o.supportHeight) ++sup;
                        }
                    if (sup < o.minNeighborSupport) {
                        if (report) ++report->rejectedSupport;
                        continue;
                    }
                }

                const float x = gx(ix), z = gz(iz);
                const float g = dem.sampleBilinear(x, z);
                if (g < o.seaLevel + o.minGroundHeight) {
                    if (report) ++report->rejectedGround;
                    continue;
                }

                // Treeline, feathered. Above the top of the feather nothing grows;
                // inside it the stand thins to krummholz (the height pull below).
                const float line = treeline + o.treelineFeather *
                                                      detail::valueNoise2D(x, z, 140.f);
                if (g > line) {
                    if (report) ++report->rejectedTreeline;
                    continue;
                }

                const float ny = dem.slopeNy(x, z, o.slopeEpsilon);
                if (ny < cosMax) {// too steep to trust the CHM at all
                    if (report) ++report->rejectedSlope;
                    continue;
                }
                if (g > o.highSlopeElevation && ny < cosHigh) {
                    if (report) ++report->rejectedHighSlope;
                    continue;
                }

                // The caller's geometry gates last: a footprint/pavement/deck
                // lookup is a raster fetch each, and the grid gates above have
                // already thrown away ~90% of the cells.
                if (o.reject && o.reject(x, z)) {
                    if (report) ++report->rejectedMasked;
                    continue;
                }

                // Krummholz: the last 2·feather metres under the line grade the
                // canopy height down to scrub, so the species rule (which keys on
                // height) picks the low bright thicket, not a 15 m spruce.
                float hh = h;
                const float toLine = line - g;
                if (o.treelineFeather > 0.f && toLine < 2.f * o.treelineFeather) {
                    const float t = std::clamp(toLine / (2.f * o.treelineFeather), 0.f, 1.f);
                    hh = std::min(h, o.treelineScrubHeight +
                                             t * std::max(0.f, h - o.treelineScrubHeight));
                }
                // Stand height: mean canopy over the 8 neighbours. Free here —
                // the window is already in cache from the maximum test.
                float sum = 0.f;
                for (int dz = -1; dz <= 1; ++dz)
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dz == 0) continue;
                        sum += at(ix + dx, iz + dz);
                    }
                peaks.push_back({x, z, hh, sum / 8.f});
            }
        }
        if (peaks.empty()) return out;

        // Thin tallest-first: a big crown wins the space, and a small tree under it
        // is what the CHM would have registered as one crown anyway.
        std::sort(peaks.begin(), peaks.end(),
                  [](const TreeSite& a, const TreeSite& b) { return a.canopyHeight > b.canopyHeight; });

        float maxH = peaks.front().canopyHeight;
        const float cell = std::max(4.f, o.spacingFactor * 2.f * o.crownRadiusFactor * maxH);
        // With cell ≥ the largest possible spacing, a 3×3 neighbourhood of the hash
        // is a complete rejection test.
        std::unordered_map<std::int64_t, std::vector<int>> bins;
        bins.reserve(peaks.size());
        const auto key = [](int bx, int bz) {
            return (static_cast<std::int64_t>(bx) << 32) ^ static_cast<std::uint32_t>(bz);
        };

        out.reserve(peaks.size());
        for (const auto& p : peaks) {
            const int bx = static_cast<int>(std::floor(p.x / cell));
            const int bz = static_cast<int>(std::floor(p.z / cell));
            bool ok = true;
            for (int dz = -1; dz <= 1 && ok; ++dz)
                for (int dx = -1; dx <= 1 && ok; ++dx) {
                    auto it = bins.find(key(bx + dx, bz + dz));
                    if (it == bins.end()) continue;
                    for (int idx : it->second) {
                        const TreeSite& q = out[static_cast<size_t>(idx)];
                        const float need = o.spacingFactor * o.crownRadiusFactor *
                                           (p.canopyHeight + q.canopyHeight);
                        const float ddx = p.x - q.x, ddz = p.z - q.z;
                        if (ddx * ddx + ddz * ddz < need * need) {
                            ok = false;
                            break;
                        }
                    }
                }
            if (!ok) continue;
            bins[key(bx, bz)].push_back(static_cast<int>(out.size()));
            out.push_back(p);
        }
        if (report) {
            for (const auto& s : out)
                report->highestSite = std::max(report->highestSite,
                                               dem.sampleBilinear(s.x, s.z));
        }
        return out;
    }

    // ── Prototypes ──────────────────────────────────────────────────────────

    enum class TreeSpecies {
        ScrubBirch = 0,// low bright thicket on benches and the shoreline
        Birch = 1,     // broadleaf, bright green, low ground
        Spruce = 2,    // conifer, dark, higher ground
    };

    // The species rule, in ONE place: the near tier, the LOD tier and the L2
    // canopy surface all have to agree or a tree changes species at a handoff.
    //
    // Height alone is a fjord rule. It says "tall = spruce", which is true on a
    // valley wall and false in a town: a 16 m lime in a churchyard is not a
    // Norway spruce, and planting one there is the single loudest wrong note in
    // the Ålesund frame. Two extra terms fix it without touching the fjord —
    // both default to 0, which makes the condition vacuously true and restores
    // the old rule exactly:
    //   spruceMinElevation    spruce needs height above sea (Aksla's plantation
    //                         is up the hill; the gardens are at 5-40 m)
    //   spruceMinStandHeight  spruce needs a STAND around it, not one big crown
    // Fail either and the tree falls back to broadleaf, which is what a town
    // tree is.
    inline int pickTreeSpecies(float canopyHeight, float ground, float standHeight,
                               float scrubMaxHeight, float birchMaxHeight,
                               float birchMaxElevation, float spruceMinElevation,
                               float spruceMinStandHeight) {
        if (canopyHeight < scrubMaxHeight) return 0;// ScrubBirch
        if (canopyHeight < birchMaxHeight && ground < birchMaxElevation) return 1;// Birch
        if (ground >= spruceMinElevation && standHeight >= spruceMinStandHeight) return 2;
        return 1;
    }

    struct TreeVariant {
        std::shared_ptr<BufferGeometry> trunkGeo;
        std::shared_ptr<BufferGeometry> leafGeo;
        std::shared_ptr<MeshStandardMaterial> barkMat;
        std::shared_ptr<MeshStandardMaterial> leafMat;
        // Where the foliage is geometry (spruce, birch), the meshes drawn close by:
        // the two above are its stand form. Empty for a tree of cards.
        std::shared_ptr<BufferGeometry> closeTrunkGeo, closeLeafGeo;
        // Prototype height in metres, measured from the geometry — the divisor
        // that turns a measured canopy height into an instance scale.
        float height = 10.f;
    };

    namespace detail {

        inline float geometryTopY(const std::shared_ptr<BufferGeometry>& g) {
            if (!g) return 0.f;
            g->computeBoundingBox();
            return g->boundingBox ? g->boundingBox->max().y : 0.f;
        }

        // The mean colour of a map, linear: of all its texels, or by their alpha
        // where the clear ones are cut away. White without a map.
        inline Color meanOfMap(const std::shared_ptr<Texture>& texture, bool cutOut) {
            const TexelReader map(texture);
            if (!map.data) return {1.f, 1.f, 1.f};
            std::array<double, 3> sum{};
            double cover = 0.;
            const size_t texels = static_cast<size_t>(map.width) * static_cast<size_t>(map.height);
            for (size_t i = 0; i < texels; ++i) {
                const unsigned char* p = map.data + i * static_cast<size_t>(map.channels);
                const double share = cutOut && map.channels > 3 ? p[3] / 255. : 1.;
                for (size_t k = 0; k < 3; ++k) sum[k] += share * map.linear[p[k]];
                cover += share;
            }
            if (cover <= 0.) return {1.f, 1.f, 1.f};
            return {static_cast<float>(sum[0] / cover), static_cast<float>(sum[1] / cover), static_cast<float>(sum[2] / cover)};
        }

        // The mean colour of a tree's foliage as it is drawn, linear: the
        // material's, times its map's, times the mean of the vertices' where the
        // material shows them.
        inline Color foliageColour(const TreeVariant& v) {
            Color colour = v.leafMat->color;
            colour.multiply(meanOfMap(v.leafMat->map, true));
            if (v.leafMat->vertexColors && v.leafGeo && v.leafGeo->hasAttribute("color")) {
                const auto& c = v.leafGeo->getAttribute<float>("color")->array();
                std::array<double, 3> sum{};
                for (size_t i = 0; i + 2 < c.size(); i += 3)
                    for (size_t k = 0; k < 3; ++k) sum[k] += c[i + k];
                if (const double n = static_cast<double>(c.size() / 3); n > 0.) {
                    colour.r *= static_cast<float>(sum[0] / n);
                    colour.g *= static_cast<float>(sum[1] / n);
                    colour.b *= static_cast<float>(sum[2] / n);
                }
            }
            return colour;
        }

    }// namespace detail

    // One prototype. The near one is the species' reduced tree: it is drawn out to
    // hundreds of metres, where the full tree's separate leaves would cost a
    // forest its frame. `far` is the same tree as its far impostor (TreeLod.hpp),
    // about a hundred triangles that carry its own picture, so the two tiers
    // agree in outline and colour without being matched to each other.
    inline TreeVariant makeForestTreeVariant(TreeSpecies sp, unsigned int seed, bool far = false) {
        TreeParams tp;
        applyPreset(sp == TreeSpecies::Spruce ? 1 : 2, tp);// 1 = Norway spruce, 2 = birch
        tp.seed = seed;
        if (sp == TreeSpecies::Spruce) {
            // A forest-grown tree, slimmer than one in the open: about 12.8 m high and 5 m wide.
            tp.trunkHeight = 1.8f;
            tp.trunkRadius = 0.18f;
            tp.crownRadiusX = tp.crownRadiusZ = 2.4f;
            tp.crownHeight = 11.f;
        } else {
            tp.barkColor = {0.72f, 0.71f, 0.67f};// mute the preset's pure white
        }
        if (sp == TreeSpecies::ScrubBirch) {
            // Shoreline/bench thicket: the bright yellow-green band the reference
            // has under the darker conifer wall. Short and wide, so the 0.35-2.2
            // instance scale lands its 2.5-6 m CHM values near 1.
            tp.trunkHeight = 1.0f;
            tp.trunkRadius = 0.05f;
            tp.crownRadiusX = tp.crownRadiusZ = 1.6f;
            tp.crownHeight = 3.0f;
            tp.crownClumps = 16;
            tp.attractorCount = 900;
            tp.killDistance = 0.20f;// closer than the tall birch's open crown
            tp.segmentLength = 0.12f;
            tp.sideShoots = 10.f;
            tp.pendantLength = 0.35f;
            tp.footHeight = 0.f;// too young for a dark foot
            tp.leafColor = {0.32f, 0.42f, 0.19f};
        }

        TreeGenerator gen(seed);
        gen.buildSkeleton(tp);
        const TreeSkin skin = makeTreeSkin(tp);
        const TreeLodOptions lod;

        TreeVariant v;
        v.barkMat = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(Color::white).roughness(0.92f).metalness(0.f));
        v.barkMat->map = skin.bark;
        v.barkMat->normalMap = skin.barkNormal;
        v.barkMat->vertexColors = true;// twig darkening, baked per-vertex

        auto leaf = MeshPhysicalMaterial::create();
        leaf->roughness = skin.roughness;
        leaf->metalness = 0.f;
        leaf->specularIntensity = skin.specular;
        // Backlit canopies glow through instead of going flat-dark (deferred).
        leaf->translucency = skin.translucency;
        leaf->translucencyColor = skin.translucencyColor;
        leaf->side = Side::Double;
        v.leafMat = leaf;

        // The far picture of a tree whose foliage is geometry is drawn from its
        // reduced mesh, whose wider pieces survive the picture's texels
        // (buildTreeLevels).
        const TreeDetail nearDetail = standDetail(tp, lod);
        const TreeDetail farSource = foliageIsGeometry(tp) ? lod.reduced : TreeDetail{};
        const auto trunk = gen.makeTrunkGeometry(tp, far ? farSource : nearDetail);
        const auto foliage = gen.makeLeafGeometry(tp, far ? farSource : nearDetail);
        v.height = std::max(1.f, std::max(detail::geometryTopY(trunk), detail::geometryTopY(foliage)));
        if (far) {
            const auto impostor = bakeTreeImpostor(*trunk, *foliage, skin, lod.farClusters, lod.farCellSize, tp.trunkRadius, seed);
            v.trunkGeo = gen.makeTrunkGeometry(tp, TreeDetail{tp.trunkRadius * 0.45f, 1.f, 0.2f, 0.35f});
            v.leafGeo = impostor.cards;
            v.leafMat->map = impostor.map;
            v.leafMat->normalMap = impostor.normalMap;
            // Drawn from hundreds of metres to kilometres out, where a card is a
            // few pixels: a low threshold keeps the crown whole all the way.
            v.leafMat->alphaTest = 0.12f;
        } else {
            v.trunkGeo = trunk;
            v.leafGeo = foliage;
            v.leafMat->map = skin.leaf;
            v.leafMat->alphaTest = foliageAlphaTest(tp);// no impostor until hundreds of metres out
            v.leafMat->vertexColors = true;
            if (foliageIsGeometry(tp)) {
                v.closeTrunkGeo = gen.makeTrunkGeometry(tp, closeDetail(tp, lod));
                v.closeLeafGeo = gen.makeLeafGeometry(tp, closeDetail(tp, lod));
            }
        }
        return v;
    }

    namespace detail {
        inline TreeLevel standForm(const TreeVariant& v) { return {v.trunkGeo, v.leafGeo, v.barkMat, v.leafMat, kStandFormFrom}; }
        inline TreeLevel closeForm(const TreeVariant& v) { return {v.closeTrunkGeo, v.closeLeafGeo, v.barkMat, v.leafMat, 0.f}; }
        inline int meshesIn(Object3D& object) {
            int n = 0;
            object.traverseType<InstancedMesh>([&](InstancedMesh&) { ++n; });
            return n;
        }
    }// namespace detail

    // ── Builder ─────────────────────────────────────────────────────────────

    struct SpeciesVariants {
        std::vector<TreeVariant> near;// leafy crowns
        std::vector<TreeVariant> far; // impostors
    };

    struct ForestOptions {
        Vector3 cameraPos;             // tier split is measured from here
        float nearDistance = 380.f;    // beyond this, impostors

        // Species rule (this pack): scrub below `scrubMaxHeight`, birch below
        // `birchMaxHeight` AND below `birchMaxElevation`, spruce otherwise.
        float scrubMaxHeight = 6.f;
        float birchMaxHeight = 14.f;
        float birchMaxElevation = 350.f;
        // Town terms — see pickTreeSpecies. 0 / 0 = the old height-only rule.
        float spruceMinElevation = 0.f;
        float spruceMinStandHeight = 0.f;

        // The CHM measures the canopy TOP; the instance is scaled so the
        // prototype's own height matches it. Clamped: a 0.1× tree is a bush with
        // 12 m of detail in it, and a 4× tree is a redwood on a fjord bench.
        float minScale = 0.35f, maxScale = 2.2f;

        // Sink the base so the downhill half of a trunk flare does not float off a
        // slope (the base is a point sample of a surface that keeps dropping).
        float sink = 0.4f;

        int cap = 40000;// instance budget; sites are shuffled before the trim
        unsigned int seed = 20260904u;
    };

    struct ForestStats {
        int sites = 0;    // sites offered
        int planted = 0;  // instances actually emitted
        int nearTier = 0; // of which leafy crowns
        int farTier = 0;  // of which impostors
        int meshes = 0;   // InstancedMesh objects added (2 per non-empty bucket)
    };

    // Emits one InstancedMesh pair (trunks, leaves) per (species, tier, variant)
    // bucket under `parent`. `heightFn` must be the terrain provider's height.
    inline ForestStats buildCanopyForest(Object3D& parent,
                                         const std::vector<TreeSite>& sites,
                                         const std::array<SpeciesVariants, 3>& species,
                                         const std::function<float(float, float)>& heightFn,
                                         const ForestOptions& o) {
        ForestStats st;
        st.sites = static_cast<int>(sites.size());
        if (sites.empty() || !heightFn) return st;

        std::mt19937 rng(o.seed);
        std::uniform_real_distribution<float> u01(0.f, 1.f);

        std::vector<int> order(sites.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
        if (static_cast<int>(order.size()) > o.cap) {
            // Shuffle then trim: a scan-order cap spends the whole budget on the
            // first rows of the grid and leaves the rest of the wall bare.
            std::shuffle(order.begin(), order.end(), rng);
            order.resize(static_cast<size_t>(o.cap));
        }

        // [species][tier][variant] → transforms
        std::array<std::array<std::vector<std::vector<Matrix4>>, 2>, 3> buckets;
        for (int s = 0; s < 3; ++s) {
            buckets[s][0].resize(species[s].near.size());
            buckets[s][1].resize(species[s].far.size());
        }

        Quaternion q;
        const Vector3 up{0.f, 1.f, 0.f};
        for (int idx : order) {
            const TreeSite& p = sites[static_cast<size_t>(idx)];
            const float y = heightFn(p.x, p.z);

            const int s = pickTreeSpecies(p.canopyHeight, y, p.standHeight, o.scrubMaxHeight,
                                          o.birchMaxHeight, o.birchMaxElevation,
                                          o.spruceMinElevation, o.spruceMinStandHeight);

            const float dx = p.x - o.cameraPos.x, dy = y - o.cameraPos.y, dz = p.z - o.cameraPos.z;
            const bool far = (dx * dx + dy * dy + dz * dz) > o.nearDistance * o.nearDistance;
            int tier = far ? 1 : 0;
            const auto& vars = tier == 0 ? species[s].near : species[s].far;
            if (vars.empty()) {// fall back to whichever tier this species has
                tier = 1 - tier;
                if ((tier == 0 ? species[s].near : species[s].far).empty()) continue;
            }
            const auto& use = tier == 0 ? species[s].near : species[s].far;

            const size_t vi = static_cast<size_t>(u01(rng) * static_cast<float>(use.size())) % use.size();
            const float scale = std::clamp(p.canopyHeight / use[vi].height, o.minScale, o.maxScale);
            // Trunks stay VERTICAL. Trees grow against gravity, not normal to the
            // slope: a leaned trunk on a steep bank is the one thing that reads as
            // "scattered props" from a kilometre out.
            q.setFromAxisAngle(up, u01(rng) * math::TWO_PI);
            Matrix4 m;
            m.compose(Vector3(p.x, y - o.sink, p.z), q, Vector3(scale, scale, scale));
            buckets[s][tier][vi].push_back(m);
            ++st.planted;
            if (tier == 0) ++st.nearTier;
            else
                ++st.farTier;
        }

        for (int s = 0; s < 3; ++s)
            for (int t = 0; t < 2; ++t) {
                const auto& vars = t == 0 ? species[s].near : species[s].far;
                for (size_t vi = 0; vi < buckets[s][t].size(); ++vi) {
                    const auto& xf = buckets[s][t][vi];
                    if (xf.empty()) continue;
                    if (vars[vi].closeLeafGeo) {// foliage of geometry: by distance
                        auto stand = makeStand({detail::closeForm(vars[vi]), detail::standForm(vars[vi])}, xf);
                        st.meshes += detail::meshesIn(*stand);
                        parent.add(stand);
                        continue;
                    }
                    auto trunks = InstancedMesh::create(vars[vi].trunkGeo, vars[vi].barkMat, xf.size());
                    auto leaves = InstancedMesh::create(vars[vi].leafGeo, vars[vi].leafMat, xf.size());
                    for (size_t i = 0; i < xf.size(); ++i) {
                        trunks->setMatrixAt(i, xf[i]);
                        leaves->setMatrixAt(i, xf[i]);
                    }
                    trunks->instanceMatrix()->needsUpdate();
                    leaves->instanceMatrix()->needsUpdate();
                    for (const auto& mesh : {trunks, leaves}) {
                        mesh->castShadow = true;
                        mesh->receiveShadow = true;
                    }
                    parent.add(trunks);
                    parent.add(leaves);
                    st.meshes += 2;
                }
            }
        return st;
    }

    // ── Camera-following cell LOD ───────────────────────────────────────────
    //
    // `buildCanopyForest` above splits the tiers ONCE, against the camera the
    // scene was built with. That is a still-frame optimisation: move the camera
    // and every near tree stays a full crown at 2 km while every far tree stays an
    // impostor at 40 m. It also submits one InstancedMesh spanning the whole region,
    // so nothing is ever skipped.
    //
    // The fix is spatial: cut the sites into cells and give each cell its own
    // `threepp::LOD` node, whose level is chosen per frame from the camera. Three
    // levels, because the interesting range spans two orders of magnitude:
    //
    //   L0  0-300 m    leafy crowns — the only range where a leaf is a pixel
    //   L1  300-800 m  baked impostors (~100 tris) — the same tree's picture
    //   L2  > 800 m    ONE canopy surface mesh per cell, built from the CHM
    //
    // L2 is the level that makes the whole thing affordable, and it is not an
    // approximation of the trees — it is the same measurement the trees came
    // from. A canopy height model already IS a surface: ground + CHM, sampled on
    // a few-metre lattice, keeps the crown bumps that give a forest its texture
    // at a kilometre, for a few thousand triangles per 128 m cell instead of a
    // few hundred million. What it must not do is end in mid-air, so every
    // boundary edge of the valid region gets a skirt down toward the ground: seen
    // side-on from across a fjord, a forest edge is a WALL of foliage, and a
    // floating sheet reads instantly as a hack.
    //
    // Hidden levels are `visible = false`, so the renderer's traverseVisible walk
    // never reaches them: no draws, no TLAS instances, no BLAS residency churn.

    struct CanopyMeshOptions {
        float step = 3.f;      // lattice spacing (world units)
        float minCanopy = 2.f; // below this the cell is not forest
        float maxSlopeDeg = 65.f;// same gate the SITES use, or L2 grows forest
        float slopeEpsilon = 3.f;// that L1 does not have and the handoff pops
        float seaLevel = 0.f;
        float minGroundHeight = 0.5f;
        // The CHM's local max is the crown APEX; the surface through the apexes
        // sits a little above the canopy an observer sees between them.
        float topFraction = 0.92f;
        // Metres of foliage wall at a forest edge. Kept SHORT: on a benched wall
        // the 65° gate below already cuts the valid region into tread-wide
        // strips, and a deep skirt under every strip turns the stand into a
        // ladder of bright rungs over dark risers (measured by looking at the
        // 2 km shot with 9 m).
        float skirtDepth = 7.f;
        float uvPeriod = 4.5f;// world metres per leaf-atlas tile
        // Species rule (pickTreeSpecies). buildCanopyForestLod puts its own here,
        // or L2 would recolour the forest at the handoff.
        float scrubMaxHeight = 6.f, birchMaxHeight = 14.f, birchMaxElevation = 350.f;
        float spruceMinElevation = 0.f, spruceMinStandHeight = 0.f;
        // Vertex AO: a vertex this far below its 3×3 neighbourhood maximum is
        // fully buried. Canopy gaps are where a forest gets its value structure.
        float aoDepth = 6.f, aoStrength = 0.45f;
        // The leaf atlas is used as a GRAIN map (neutral, near-white), so the
        // species colour can live in the vertex colour, which buildCanopyForestLod
        // brightens by as much as the map's mean darkens it. This gain is on top.
        float texGain = 0.85f;
    };

    // One canopy surface for the world-XZ rectangle [x0,x1) × [z0,z1), with all
    // vertices expressed relative to `origin` (the LOD node's own position).
    // Returns nullptr when the rectangle holds no forest.
    inline std::shared_ptr<BufferGeometry> buildCanopySurface(
            const terrain::HeightGrid& canopy, const terrain::HeightGrid& dem,
            const std::function<float(float, float)>& heightFn,
            const std::array<Color, 3>& speciesColor,
            float x0, float z0, float x1, float z1,
            const Vector3& origin, const CanopyMeshOptions& o) {

        const float s = std::max(0.5f, o.step);
        // Quad indices on a GLOBAL lattice, half-open so a quad belongs to exactly
        // one cell: neighbouring cells share their boundary node positions, hence
        // sample the same CHM there, hence meet without a crack or an overlap.
        const int qi0 = static_cast<int>(std::floor(x0 / s));
        const int qi1 = static_cast<int>(std::floor(x1 / s));
        const int qj0 = static_cast<int>(std::floor(z0 / s));
        const int qj1 = static_cast<int>(std::floor(z1 / s));
        const int nx = qi1 - qi0 + 1, nz = qj1 - qj0 + 1;// nodes
        if (nx < 2 || nz < 2) return nullptr;

        const float cosMax = std::cos(o.maxSlopeDeg * math::DEG2RAD);
        const float cell = canopy.worldSize() / static_cast<float>(std::max(canopy.dim() - 1, 1));
        const size_t nn = static_cast<size_t>(nx) * static_cast<size_t>(nz);
        std::vector<float> hCan(nn, 0.f), hGnd(nn, 0.f), hStand(nn, 0.f);
        std::vector<unsigned char> ok(nn, 0u);

        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nx; ++i) {
                const float x = static_cast<float>(qi0 + i) * s;
                const float z = static_cast<float>(qj0 + j) * s;
                // MAX over the lattice cell, not a point sample: the CHM is 1 m
                // and the crowns ARE its local maxima, so averaging (or picking
                // one texel in nine) throws away exactly the bumps that make the
                // surface read as canopy rather than as a tarpaulin.
                float hc = 0.f, topX = x, topZ = z;
                for (int dz = -1; dz <= 1; ++dz)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const float px = x + static_cast<float>(dx) * s / 3.f, pz = z + static_cast<float>(dz) * s / 3.f;
                        const float h = canopy.sampleBilinear(px, pz);
                        if (h <= hc) continue;
                        hc = h;
                        topX = px;
                        topZ = pz;
                    }
                // How tall the stand around that crown is, as detectTreeSites
                // measures it: the mean of the 8 CHM cells about it.
                if (o.spruceMinStandHeight > 0.f) {
                    float sum = 0.f;
                    for (int dz = -1; dz <= 1; ++dz)
                        for (int dx = -1; dx <= 1; ++dx)
                            if (dx || dz) sum += canopy.sampleBilinear(topX + static_cast<float>(dx) * cell, topZ + static_cast<float>(dz) * cell);
                    hStand[static_cast<size_t>(j) * nx + i] = sum / 8.f;
                }
                const float g = heightFn ? heightFn(x, z) : dem.sampleBilinear(x, z);
                hCan[static_cast<size_t>(j) * nx + i] = hc;
                hGnd[static_cast<size_t>(j) * nx + i] = g;
                ok[static_cast<size_t>(j) * nx + i] =
                        (hc >= o.minCanopy && g > o.seaLevel + o.minGroundHeight &&
                         dem.slopeNy(x, z, o.slopeEpsilon) >= cosMax)
                                ? 1u
                                : 0u;
            }

        std::vector<float> positions, normals, uvs, colors;
        std::vector<unsigned int> indices;
        std::vector<int> vidx(nn, -1);// node → emitted vertex, -1 = not emitted

        const auto topY = [&](size_t k) { return hGnd[k] + hCan[k] * o.topFraction; };
        const auto colourAt = [&](size_t k) -> const Color& {
            return speciesColor[static_cast<size_t>(pickTreeSpecies(hCan[k], hGnd[k], hStand[k], o.scrubMaxHeight, o.birchMaxHeight,
                                                                    o.birchMaxElevation, o.spruceMinElevation, o.spruceMinStandHeight))];
        };
        const auto emitTop = [&](int i, int j) {
            const size_t k = static_cast<size_t>(j) * nx + i;
            if (vidx[k] >= 0) return vidx[k];
            const float x = static_cast<float>(qi0 + i) * s;
            const float z = static_cast<float>(qj0 + j) * s;
            const float y = topY(k);
            // Burial AO from the 3×3 neighbourhood: a crown that sits well below
            // its neighbours is in their shade.
            float localMax = hCan[k];
            for (int dj = -1; dj <= 1; ++dj)
                for (int di = -1; di <= 1; ++di) {
                    const int ii = i + di, jj = j + dj;
                    if (ii < 0 || jj < 0 || ii >= nx || jj >= nz) continue;
                    localMax = std::max(localMax, hCan[static_cast<size_t>(jj) * nx + ii]);
                }
            const float ao = 1.f - o.aoStrength * std::clamp((localMax - hCan[k]) / o.aoDepth, 0.f, 1.f);
            const Color& c = colourAt(k);
            positions.push_back(x - origin.x);
            positions.push_back(y - origin.y);
            positions.push_back(z - origin.z);
            normals.push_back(0.f);
            normals.push_back(1.f);
            normals.push_back(0.f);
            uvs.push_back(x / o.uvPeriod);
            uvs.push_back(z / o.uvPeriod);
            colors.push_back(c.r * ao * o.texGain);
            colors.push_back(c.g * ao * o.texGain);
            colors.push_back(c.b * ao * o.texGain);
            vidx[k] = static_cast<int>(positions.size() / 3) - 1;
            return vidx[k];
        };

        const int qw = nx - 1, qh = nz - 1;
        std::vector<unsigned char> quad(static_cast<size_t>(qw) * static_cast<size_t>(qh), 0u);
        for (int j = 0; j < qh; ++j)
            for (int i = 0; i < qw; ++i) {
                const size_t k = static_cast<size_t>(j) * nx + i;
                if (ok[k] && ok[k + 1] && ok[k + nx] && ok[k + nx + 1])
                    quad[static_cast<size_t>(j) * qw + i] = 1u;
            }
        // Drop ISOLATED and single-file quads. The 65° gate slices a benched
        // wall into tread-wide slivers, and a lone 3 m quad with a skirt under it
        // is a floating shelf — stack a slope's worth of them and the ridge line
        // becomes a staircase of green trays against the sky (looked at, 2 km
        // shot). A quad needs two orthogonal neighbours to be part of a STAND.
        {
            std::vector<unsigned char> keep(quad.size(), 0u);
            for (int j = 0; j < qh; ++j)
                for (int i = 0; i < qw; ++i) {
                    if (!quad[static_cast<size_t>(j) * qw + i]) continue;
                    int n = 0;
                    if (i > 0) n += quad[static_cast<size_t>(j) * qw + i - 1];
                    if (i + 1 < qw) n += quad[static_cast<size_t>(j) * qw + i + 1];
                    if (j > 0) n += quad[static_cast<size_t>(j - 1) * qw + i];
                    if (j + 1 < qh) n += quad[static_cast<size_t>(j + 1) * qw + i];
                    keep[static_cast<size_t>(j) * qw + i] = n >= 2 ? 1u : 0u;
                }
            quad.swap(keep);
        }
        for (int j = 0; j < qh; ++j)
            for (int i = 0; i < qw; ++i) {
                if (!quad[static_cast<size_t>(j) * qw + i]) continue;
                const unsigned int a = static_cast<unsigned int>(emitTop(i, j));
                const unsigned int b = static_cast<unsigned int>(emitTop(i + 1, j));
                const unsigned int c = static_cast<unsigned int>(emitTop(i + 1, j + 1));
                const unsigned int d = static_cast<unsigned int>(emitTop(i, j + 1));
                indices.push_back(a);
                indices.push_back(d);
                indices.push_back(c);
                indices.push_back(a);
                indices.push_back(c);
                indices.push_back(b);
            }
        if (indices.empty()) return nullptr;

        // ── Edge skirt ──────────────────────────────────────────────────────
        // A lattice edge with a quad on exactly one side is the forest boundary.
        // Hang a curtain from it: the canopy top down to (canopy top − skirtDepth)
        // clamped to the ground, so a stand seen from the side is a wall of
        // foliage and not a sheet with daylight under it.
        const auto quadAt = [&](int i, int j) {
            if (i < 0 || j < 0 || i >= qw || j >= qh) return 0;
            return static_cast<int>(quad[static_cast<size_t>(j) * qw + i]);
        };
        const auto emitSkirt = [&](int i0, int j0, int i1, int j1) {
            const size_t ka = static_cast<size_t>(j0) * nx + i0;
            const size_t kb = static_cast<size_t>(j1) * nx + i1;
            const float xa = static_cast<float>(qi0 + i0) * s, za = static_cast<float>(qj0 + j0) * s;
            const float xb = static_cast<float>(qi0 + i1) * s, zb = static_cast<float>(qj0 + j1) * s;
            const float ya = topY(ka), yb = topY(kb);
            const float la = std::max(hGnd[ka], ya - o.skirtDepth);
            const float lb = std::max(hGnd[kb], yb - o.skirtDepth);
            const unsigned int base = static_cast<unsigned int>(positions.size() / 3);
            const float px[4] = {xa, xb, xb, xa};
            const float py[4] = {ya, yb, lb, la};
            const float pz[4] = {za, zb, zb, za};
            // Colour from the taller end, dimmed: a canopy wall is shaded by the
            // crowns above it, and the darker band is what reads as depth.
            const Color& c = colourAt(hCan[ka] >= hCan[kb] ? ka : kb);
            for (int v = 0; v < 4; ++v) {
                const float dim = (v < 2) ? 1.f : 1.f - o.aoStrength;
                positions.push_back(px[v] - origin.x);
                positions.push_back(py[v] - origin.y);
                positions.push_back(pz[v] - origin.z);
                normals.push_back(0.f);
                normals.push_back(1.f);
                normals.push_back(0.f);// replaced by computeVertexNormals
                // Vertical faces get a (horizontal, height) parametrisation —
                // world-XZ UVs on a wall are the vertical smear this whole demo
                // has been fighting since phase 1b.
                uvs.push_back((px[v] + pz[v]) / o.uvPeriod);
                uvs.push_back(py[v] / o.uvPeriod);
                colors.push_back(c.r * dim * o.texGain);
                colors.push_back(c.g * dim * o.texGain);
                colors.push_back(c.b * dim * o.texGain);
            }
            indices.push_back(base);
            indices.push_back(base + 1);
            indices.push_back(base + 2);
            indices.push_back(base);
            indices.push_back(base + 2);
            indices.push_back(base + 3);
        };
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nx - 1; ++i)// edge along +x, between quads (i,j-1) and (i,j)
                if (quadAt(i, j - 1) + quadAt(i, j) == 1) emitSkirt(i, j, i + 1, j);
        for (int j = 0; j < nz - 1; ++j)
            for (int i = 0; i < nx; ++i)// edge along +z, between quads (i-1,j) and (i,j)
                if (quadAt(i - 1, j) + quadAt(i, j) == 1) emitSkirt(i, j, i, j + 1);

        auto geo = std::make_shared<BufferGeometry>();
        geo->setIndex(indices);
        geo->setAttribute("position", FloatBufferAttribute::create(positions, 3));
        geo->setAttribute("normal", FloatBufferAttribute::create(normals, 3));
        geo->setAttribute("uv", FloatBufferAttribute::create(uvs, 2));
        geo->setAttribute("color", FloatBufferAttribute::create(colors, 3));
        geo->computeVertexNormals();
        geo->computeBoundingBox();
        geo->computeBoundingSphere();
        return geo;
    }

    // One tree of a cell's far tier, as ForestLodOptions::farImpostors gets it:
    // its position relative to the cell's LOD node, its yaw, its species slot,
    // the far (lite) variant the cell draws for that species, and the scale that
    // variant is drawn at (so a far card matches the tree it replaces).
    struct FarTree {
        Vector3 position;
        float yaw = 0.f;
        int species = 0;
        int variant = 0;
        float scale = 1.f;
    };

    struct ForestLodOptions {
        float cellSize = 128.f;// world metres per LOD cell
        float l0Distance = 300.f;
        float l1Distance = 800.f;

        // ── far cells are COARSER ──────────────────────────────────────────
        // The cell is the unit of OBJECT count: every non-empty (cell, species,
        // level) bucket is an InstancedMesh, and on a 2.5 km urban ROI that is
        // ~1500 cells and several thousand draws before a single triangle is
        // considered. Measured on the Ålesund pack, the frame is spent on the
        // object count and not on the near tier: dropping l0Distance from 300 m
        // to 60 m moved nothing, while capping the instances moved everything.
        //
        // Beyond `farCellDistance` from the ROI centre, sites are binned on a
        // `farCellSize` grid instead: 3× the cell edge is 9× fewer cells out
        // there, for trees that are 2-4 px wide. The near ring keeps its fine
        // cells, so nothing the camera can walk up to gets coarser culling.
        // 0 disables (fjord packs: their ROI is inside the near ring anyway).
        float centerX = 0.f, centerZ = 0.f;
        float farCellDistance = 0.f;
        float farCellSize = 384.f;
        // ...and when the CALLER already knows this batch is the far band —
        // a distance-streamed coarse cell, whose sites are by construction all
        // beyond the near ring — the ROI-centre test is meaningless. Bin
        // everything on `farCellSize` and use the far prototypes.
        bool coarseOnly = false;
        // Same site → same species/scale/yaw at every level, so a handoff moves
        // no tree. Shared with ForestOptions.
        float scrubMaxHeight = 6.f, birchMaxHeight = 14.f, birchMaxElevation = 350.f;
        float spruceMinElevation = 0.f, spruceMinStandHeight = 0.f;// see pickTreeSpecies
        // A scene whose sites do not come from a lidar CHM (a procedural valley,
        // say) knows each tree's species when it places it; this replaces the
        // CHM rule above. Returns the slot 0..2 in `species`; ground = heightFn.
        std::function<int(const TreeSite& site, float ground)> speciesFn;
        float minScale = 0.35f, maxScale = 2.2f;
        float sink = 0.4f;
        int cap = 40000;
        unsigned int seed = 20260904u;

        // L2 = THINNED L1, not a surface. `buildCanopySurface` above is the
        // prettier idea and it works where the ground is gentle, but on a benched
        // cliff the slope gate cuts the valid region into tread-wide strips and a
        // lit horizontal sheet on each tread reads as a STAIRCASE OF GREEN TRAYS
        // against the sky (looked at: aaa_caps/geiranger_lod_2km_crop_ridge.png,
        // and it survives an isolated-quad filter because the strips really are
        // connected). Blobs on the same treads read as trees because they have a
        // silhouette in three dimensions. So beyond `l1Distance` keep the blobs
        // and drop 3 in 4, widening the survivors to hold the canopy MASS — the
        // thing the user said "did wonders for the look".
        //
        // ...and then measured: dropping 3 in 4 IS a density pop at `l1Distance`,
        // and the widening does not hide it. On this pack the whole L2 tier buys
        // 113 fps against 89 with it off — both far above the 55 fps floor — so
        // for one phase the default was 1, no third level at all.
        //
        // Reverted: 21% of the frame, EVERY frame, buys a tier the user never
        // sees pop. The 1-in-4 boundary sits at 800 m, where a crown is 2-4 px
        // and the pop the user actually reported was the COLOUR jump, not the
        // density (see the calibration in `makeForestTreeVariant`). Pay the 21%
        // only where a scene needs the density: `NT_FOREST_L2KEEP=1` /
        // `NT_FOREST_L1` are the knobs (keep=2 is the middle setting, 85 fps
        // against 65 at a 2 km fly-out).
        int l2Keep = 4;          // keep 1 instance in l2Keep; 1 = no L2 level
        float l2ScaleBoost = 1.4f;// survivors widen to close the gaps
        // ── far tier as ONE object per cell ───────────────────────────────
        // The renderer pays per INSTANCE on the CPU (draw list, cull, ray
        // tracing descriptor), so instances cannot carry a forest to the
        // horizon, and thinning them (l2Keep) or cutting them off makes trees
        // visibly vanish. When this is set, every tree of a cell beyond
        // l1Distance (all of them: no thinning, no cut-off) is handed to the
        // callback, which returns what the cell draws there: typically ONE
        // merged mesh of crossed impostor cards, so the far forest costs one
        // object per cell however many trees it holds. Supersedes l2Keep.
        std::function<std::shared_ptr<Object3D>(const std::vector<FarTree>& trees)> farImpostors;
        bool buildCanopyMesh = false;
        // Where the canopy surface (buildCanopyMesh) takes over, in metres.
        // 0 = l1Distance, unless farImpostors is set too: the impostors hold
        // l1Distance themselves and the surface, the coarser and cheaper of
        // the two, starts at twice that. A value at or below l1Distance beside
        // farImpostors hides the impostors for good (LOD::addLevel puts an
        // equal distance after the level already there, and the LOD draws
        // the last level passed).
        float canopyDistance = 0.f;
        CanopyMeshOptions mesh;
    };

    struct ForestLodStats {
        int sites = 0, planted = 0, cells = 0;
        int coarseCells = 0;// of `cells`, the ones binned on farCellSize
        int l0Meshes = 0, l1Meshes = 0, l2Meshes = 0;
        int canopyTris = 0;
        int l1ProtoTris = 0;// triangles in ONE L1 prototype (trunk + leaves)
    };

    // One LOD node per non-empty cell under `parent`.
    inline ForestLodStats buildCanopyForestLod(
            Object3D& parent, const std::vector<TreeSite>& sites,
            const std::array<SpeciesVariants, 3>& species,
            const std::shared_ptr<MeshStandardMaterial>& canopyMat,
            const terrain::HeightGrid& canopy, const terrain::HeightGrid& dem,
            const std::function<float(float, float)>& heightFn,
            const ForestLodOptions& o) {

        ForestLodStats st;
        st.sites = static_cast<int>(sites.size());
        if (sites.empty() || !heightFn) return st;

        std::mt19937 rng(o.seed);
        std::uniform_real_distribution<float> u01(0.f, 1.f);
        std::vector<int> order(sites.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
        if (static_cast<int>(order.size()) > o.cap) {
            std::shuffle(order.begin(), order.end(), rng);
            order.resize(static_cast<size_t>(o.cap));
        }

        const float cs = std::max(16.f, o.cellSize);
        const float fcs = std::max(cs, o.farCellSize);
        const bool coarsen = o.farCellDistance > 0.f && fcs > cs * 1.01f;
        struct Cell {
            int cx = 0, cz = 0;
            float cs = 128.f;
            std::array<std::vector<Matrix4>, 3> xf;// per species, WORLD transforms
            Vector3 sum;
            int n = 0;
        };
        std::unordered_map<std::int64_t, Cell> cells;
        // The tier is part of the key: a fine (3, -7) and a coarse (3, -7) are
        // different cells and must not collide. 24 bits per axis covers a
        // ±8000 m pack at the 16 m floor with room to spare.
        const auto key = [](int bx, int bz, int tier) {
            return (static_cast<std::int64_t>(tier) << 48) |
                   ((static_cast<std::int64_t>(bx) & 0xffffff) << 24) |
                   (static_cast<std::int64_t>(bz) & 0xffffff);
        };

        Quaternion q;
        const Vector3 up{0.f, 1.f, 0.f};
        for (int idx : order) {
            const TreeSite& p = sites[static_cast<size_t>(idx)];
            const float y = heightFn(p.x, p.z);
            const int s = o.speciesFn
                                  ? std::clamp(o.speciesFn(p, y), 0, 2)
                                  : pickTreeSpecies(p.canopyHeight, y, p.standHeight, o.scrubMaxHeight,
                                                    o.birchMaxHeight, o.birchMaxElevation,
                                                    o.spruceMinElevation, o.spruceMinStandHeight);
            // The scale divisor is the L0 prototype's height; L1/L0 prototypes are
            // measured separately below and re-scaled per level, so a tree keeps
            // its metre height across the handoff.
            const float ddx = p.x - o.centerX, ddz = p.z - o.centerZ;
            const bool far = o.coarseOnly ||
                             (coarsen &&
                              (ddx * ddx + ddz * ddz) > o.farCellDistance * o.farCellDistance);
            const float gs = far ? fcs : cs;
            const int cx = static_cast<int>(std::floor(p.x / gs));
            const int cz = static_cast<int>(std::floor(p.z / gs));
            auto& cell = cells[key(cx, cz, far ? 1 : 0)];
            cell.cx = cx;
            cell.cz = cz;
            cell.cs = gs;
            q.setFromAxisAngle(up, u01(rng) * math::TWO_PI);
            Matrix4 m;
            // Scale field carries the site's CANOPY HEIGHT, not a ratio: each level
            // divides by its own prototype height when it writes its matrices.
            m.compose(Vector3(p.x, y - o.sink, p.z), q, Vector3(p.canopyHeight, p.canopyHeight, p.canopyHeight));
            cell.xf[static_cast<size_t>(s)].push_back(m);
            cell.sum.add(Vector3(p.x, y, p.z));
            ++cell.n;
            ++st.planted;
        }
        st.cells = static_cast<int>(cells.size());

        // Prototype triangle count, for the budget line the demo prints.
        const auto triCount = [](const TreeVariant& v) {
            int t = 0;
            for (const auto& g : {v.trunkGeo, v.leafGeo}) {
                if (!g) continue;
                if (auto* ix = g->getIndex()) t += static_cast<int>(ix->count()) / 3;
                else if (auto* pa = g->getAttribute<float>("position"))
                    t += static_cast<int>(pa->count()) / 3;
            }
            return t;
        };
        if (!species[2].far.empty()) st.l1ProtoTris = triCount(species[2].far.front());

        // The canopy surface goes by the trees' own species rule, in the colours
        // of the far trees it takes over from. Its map is only a grain and takes
        // no light away: the map's mean, dark gaps and all, is divided out.
        CanopyMeshOptions surface = o.mesh;
        surface.scrubMaxHeight = o.scrubMaxHeight;
        surface.birchMaxHeight = o.birchMaxHeight;
        surface.birchMaxElevation = o.birchMaxElevation;
        surface.spruceMinElevation = o.spruceMinElevation;
        surface.spruceMinStandHeight = o.spruceMinStandHeight;
        std::array<Color, 3> surfaceColour;
        surfaceColour.fill(Color(0.2f, 0.35f, 0.12f));
        if (o.buildCanopyMesh && canopyMat) {
            const Color grain = detail::meanOfMap(canopyMat->map, canopyMat->alphaTest > 0.f);
            for (size_t s = 0; s < 3; ++s) {
                if (species[s].far.empty()) continue;
                const Color leaves = detail::foliageColour(species[s].far.front());
                surfaceColour[s] = Color(leaves.r / std::max(grain.r, 0.01f), leaves.g / std::max(grain.g, 0.01f), leaves.b / std::max(grain.b, 0.01f));
            }
        }

        for (auto& [k, cell] : cells) {
            const Vector3 origin(cell.sum.x / static_cast<float>(cell.n),
                                 cell.sum.y / static_cast<float>(cell.n),
                                 cell.sum.z / static_cast<float>(cell.n));
            auto lod = LOD::create();
            lod->name = "forest_cell";
            lod->position.copy(origin);

            // One variant per (species, level) per CELL, not per tree: variety
            // still comes from the cell mosaic, but the mesh (and entry) count
            // stays at 2 per species per level instead of 2 per variant.
            auto levelGroup = [&](bool nearTier, int keep, float boost) {
                auto g = Group::create();
                int meshes = 0;
                for (int s = 0; s < 3; ++s) {
                    const auto& xf = cell.xf[static_cast<size_t>(s)];
                    if (xf.empty()) continue;
                    const auto& vars = nearTier ? species[s].near : species[s].far;
                    if (vars.empty()) continue;
                    const size_t vi = static_cast<size_t>(
                            (cell.cx * 31 + cell.cz * 17 + s * 7) & 0x7fffffff) % vars.size();
                    // Thinning is a stride over a list that was already shuffled by
                    // the cap pass, so the survivors are spread over the cell
                    // rather than being its first rows.
                    const size_t n = keep <= 1 ? xf.size()
                                               : (xf.size() + static_cast<size_t>(keep) - 1) /
                                                         static_cast<size_t>(keep);
                    if (n == 0) continue;
                    std::vector<Matrix4> placed(n);
                    for (size_t oi = 0, i = 0; oi < n; ++oi, i += static_cast<size_t>(std::max(1, keep))) {
                        // Re-derive the instance from the stored (position, yaw,
                        // canopy height) so each level divides by ITS prototype's
                        // measured height: the two prototypes are not the same
                        // number of metres tall, and reusing one matrix would make
                        // every tree jump in size at the handoff.
                        Vector3 p, sc;
                        Quaternion rq;
                        xf[i].decompose(p, rq, sc);
                        const float scale = boost * std::clamp(sc.x / vars[vi].height,
                                                               o.minScale, o.maxScale);
                        placed[oi].compose(Vector3(p.x - origin.x, p.y - origin.y, p.z - origin.z), rq,
                                           Vector3(scale, scale, scale));
                    }
                    std::shared_ptr<Object3D> trees = detail::instanceLevel(detail::standForm(vars[vi]), placed);
                    if (vars[vi].closeLeafGeo) {
                        // Foliage of geometry. Cells this wide are too coarse to switch by,
                        // so a cell the camera is near is cut into a finer stand;
                        // further off it stays one pair of meshes.
                        auto byDistance = LOD::create();
                        byDistance->addLevel(makeStand({detail::closeForm(vars[vi]), detail::standForm(vars[vi])}, placed), 0.f);
                        byDistance->addLevel(trees, 0.75f * cell.cs + kStandFormFrom, kLodHysteresis);
                        trees = byDistance;
                    }
                    meshes += detail::meshesIn(*trees);
                    g->add(trees);
                }
                return std::pair{g, meshes};
            };

            // A coarse cell is by construction outside the near ring, so its
            // level 0 is the FAR prototype: no near-tier meshes are built for
            // it at all. (If the camera flies out there it sees the far tree it
            // would have seen from the ROI edge, which is the honest answer for
            // a cell that is 384 m across.)
            const bool cellFar = cell.cs > cs * 1.01f;
            if (cellFar) ++st.coarseCells;
            auto [g0, m0] = levelGroup(!cellFar, 1, 1.f);
            auto [g1, m1] = levelGroup(false, 1, 1.f);
            st.l0Meshes += m0;
            st.l1Meshes += m1;
            lod->addLevel(g0, 0.f);
            lod->addLevel(g1, o.l0Distance, kLodHysteresis);

            if (o.farImpostors) {
                std::vector<FarTree> far;
                for (int s = 0; s < 3; ++s) {
                    const auto& xf = cell.xf[static_cast<size_t>(s)];
                    const auto& vars = species[s].far;
                    if (xf.empty() || vars.empty()) continue;
                    // The variant the far instanced level draws, so the hand-off
                    // from it to the impostor keeps the same tree.
                    const size_t vi = static_cast<size_t>(
                            (cell.cx * 31 + cell.cz * 17 + s * 7) & 0x7fffffff) % vars.size();
                    for (const auto& m : xf) {
                        Vector3 p, sc;
                        Quaternion rq;
                        m.decompose(p, rq, sc);
                        FarTree ft;
                        ft.position.set(p.x - origin.x, p.y - origin.y, p.z - origin.z);
                        ft.yaw = 2.f * std::atan2(rq.y, rq.w);
                        ft.species = s;
                        ft.variant = static_cast<int>(vi);
                        ft.scale = std::clamp(sc.x / vars[vi].height, o.minScale, o.maxScale);
                        far.push_back(ft);
                    }
                }
                if (auto obj = far.empty() ? nullptr : o.farImpostors(far)) {
                    lod->addLevel(obj, o.l1Distance, kLodHysteresis);
                    ++st.l2Meshes;
                }
            } else if (!o.buildCanopyMesh && o.l2Keep > 1) {
                auto [g2, m2] = levelGroup(false, o.l2Keep, o.l2ScaleBoost);
                st.l2Meshes += m2;
                lod->addLevel(g2, o.l1Distance, kLodHysteresis);
            }
            if (o.buildCanopyMesh && canopyMat) {
                auto geo = buildCanopySurface(canopy, dem, heightFn, surfaceColour,
                                              static_cast<float>(cell.cx) * cell.cs,
                                              static_cast<float>(cell.cz) * cell.cs,
                                              static_cast<float>(cell.cx + 1) * cell.cs,
                                              static_cast<float>(cell.cz + 1) * cell.cs,
                                              origin, surface);
                if (geo) {
                    if (auto* ix = geo->getIndex()) st.canopyTris += static_cast<int>(ix->count()) / 3;
                    auto m = Mesh::create(geo, canopyMat);
                    m->name = "canopy_surface";
                    // Its own distance past the impostor tier (see
                    // ForestLodOptions::canopyDistance): at the impostors'
                    // l1Distance the surface, added after them, would be the
                    // level the LOD keeps, and the impostors would never show.
                    const float canopyDist = o.canopyDistance > 0.f
                                                     ? o.canopyDistance
                                                     : (o.farImpostors ? 2.f * o.l1Distance : o.l1Distance);
                    lod->addLevel(m, canopyDist, kLodHysteresis);
                    ++st.l2Meshes;
                }
            }
            parent.add(lod);
        }
        return st;
    }

    // ── Bush tier ───────────────────────────────────────────────────────────
    //
    // Between the lawn and the tree crowns a town has a whole metre-scale layer:
    // garden shrubs, hedges, the scrub along a wall, the mass under a birch. The
    // CHM records it — 1.0-2.5 m is exactly that band, and on this pack it is
    // 42 000 3×3 peaks — but the FOREST cannot use them: at 1.5 m the tree
    // prototypes are below their own minScale and a card canopy is 12 m of
    // detail nobody sees.
    //
    // So: a separate, deliberately dumb prototype (a few blob puffs on a stub),
    // one InstancedMesh per cell, and a hard cull distance. A bush is 1.5 m; at
    // 600 m it is under a pixel, and the whole point of the tier is the 40-150 m
    // band where a bare garden reads as mown grass between paper houses.

    // A dome of small overlapping puffs on a 0.22 m stub. Height ≈ 1.6 m.
    //
    // The second pass, and the first one was wrong in a way worth recording: at
    // 3×6 segments with 2 puffs per node and a leaf colour of (0.13, 0.24, 0.08)
    // sRGB the near bush rendered as a FACETED DARK POLYHEDRON — the user's
    // words were "piles of coal", and they were right twice over. The geometry
    // was a 3×6 sphere, which is 18 quads, and at 1.6 m across in a 20 m frame
    // every one of those facets is 15 px of flat shading. And the colour was
    // (0.015, 0.047, 0.007) LINEAR, which is DARKER THAN ASPHALT: a sunlit hedge
    // that reads darker than the road beside it is not a hedge.
    //
    // So: 4×7 segments (the noise deformation in emitBlob does the rest of the
    // silhouette work), three puffs per node instead of two at a smaller radius
    // so they overlap into a mass rather than stacking as spheres, and a leaf
    // colour a stop and a half lighter and distinctly greener than the spruce
    // blob. Measured on the suburb crop, the hedge means G 0.19 against the
    // asphalt's 0.061 — the hedge is now the brighter thing, as it is outdoors.
    inline TreeVariant makeBushVariant(unsigned int seed, const Color& leaf = Color(0.32f, 0.50f, 0.16f)) {
        TreeParams tp;
        tp.seed = seed;
        tp.radiusExponent = 2.f;
        tp.minBranchRadius = 0.004f;
        tp.twigShade = 0.3f;
        tp.pendantLength = 1.5f;// a skirt of low shoots, short of the ground
        tp.pendantDensity = 0.75f;
        tp.branchingMode = BranchingMode::Colonise;
        tp.crownShape = CrownShape::Hemisphere;
        tp.trunkHeight = 0.22f;
        tp.trunkRadius = 0.035f;
        // Wider than tall: a shrub is a dome, and the first pass (0.75 × 1.30,
        // 2 big puffs on 40 attractors) rendered as a faceted dark BOX with a
        // pale branch poking out of it — looked at, phaseB_suburb.png at 20 m.
        tp.crownRadiusX = tp.crownRadiusZ = 0.85f;
        tp.crownHeight = 1.05f;
        tp.influenceDistance = 0.9f;
        tp.killDistance = 0.26f;
        tp.segmentLength = 0.16f;
        tp.maxIterations = 90;
        tp.attractorCount = 80;
        tp.radialSegments = 4;
        tp.tropism = -0.02f;
        tp.leafStyle = LeafStyle::Blob;
        // Many SMALL puffs, or the dome is four spheres and reads as a prop.
        tp.leavesPerCluster = 3;
        tp.leafSize = 0.32f;
        tp.leafSpread = 0.22f;// offsets inside a cluster: overlap, not a stack
        tp.leafDensity = 1.0f;
        tp.blobLatSegs = 4;
        tp.blobLonSegs = 7;
        // Near-black bark: a shrub's stems are inside its own shade, and a
        // mid-grey stick reaching out of the foliage is the whole silhouette.
        tp.barkColor = {0.12f, 0.10f, 0.08f};
        tp.leafColor = {leaf.r, leaf.g, leaf.b};

        TreeGenerator gen(seed);
        gen.buildSkeleton(tp);
        TreeVariant v;
        v.trunkGeo = gen.makeTrunkGeometry(tp);
        v.leafGeo = gen.makeLeafGeometry(tp);
        v.height = std::max(0.5f, std::max(detail::geometryTopY(v.trunkGeo),
                                           detail::geometryTopY(v.leafGeo)));
        v.barkMat = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(Color(0.12f, 0.10f, 0.08f)).roughness(0.95f).metalness(0.f));
        v.barkMat->vertexColors = true;
        v.leafMat = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(Color::white).roughness(0.88f).metalness(0.f));
        v.leafMat->vertexColors = true;
        // A puff is a SOLID sphere, not a thin leaf: translucency on it washes
        // every sun-facing hemisphere with the term's own colour, which is the
        // same mistake the far-tree tier already learned (see makeForestTreeVariant).
        v.leafMat->translucency = 0.f;
        // leafColor is an sRGB hint, material->color is linear working space —
        // the same conversion the blob tier does, and skipping it is what makes
        // untuned foliage read "always lit".
        const Color lin = Color(leaf.r, leaf.g, leaf.b).convertSRGBToLinear();
        v.leafMat->color = lin;
        return v;
    }

    struct BushOptions {
        float cellSize = 128.f;
        // Past this the LOD node shows an empty group. 400 m, not 600: a 1.6 m
        // shrub at 400 m is 2 px on a 1280-wide 55° frame, and every bush cell
        // inside the radius is 2 more InstancedMesh objects in the walk.
        float cullDistance = 400.f;
        float minScale = 0.55f, maxScale = 1.7f;
        float sink = 0.15f;
        int cap = 20000;
        unsigned int seed = 20260905u;
    };

    struct BushStats {
        int sites = 0, planted = 0, cells = 0, meshes = 0;
    };

    // Sites → instanced bushes, one LOD node per cell. `sites` carry the CHM
    // height in `canopyHeight`; the instance is scaled so the prototype reaches
    // it, clamped (a 0.4 m twig and a 4 m "bush" are both the CHM being wrong).
    inline BushStats buildBushField(Object3D& parent, const std::vector<TreeSite>& sites,
                                    const std::vector<TreeVariant>& variants,
                                    const std::function<float(float, float)>& heightFn,
                                    const BushOptions& o) {
        BushStats st;
        st.sites = static_cast<int>(sites.size());
        if (sites.empty() || variants.empty() || !heightFn) return st;

        std::mt19937 rng(o.seed);
        std::uniform_real_distribution<float> u01(0.f, 1.f);
        std::vector<int> order(sites.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
        if (static_cast<int>(order.size()) > o.cap) {
            std::shuffle(order.begin(), order.end(), rng);
            order.resize(static_cast<size_t>(o.cap));
        }

        const float cs = std::max(16.f, o.cellSize);
        struct Cell {
            int cx = 0, cz = 0;
            std::vector<Matrix4> xf;
            Vector3 sum;
            int n = 0;
        };
        std::unordered_map<std::int64_t, Cell> cells;
        const auto key = [](int bx, int bz) {
            return (static_cast<std::int64_t>(bx) << 32) ^ static_cast<std::uint32_t>(bz);
        };

        Quaternion q;
        const Vector3 up{0.f, 1.f, 0.f};
        for (int idx : order) {
            const TreeSite& p = sites[static_cast<size_t>(idx)];
            const float y = heightFn(p.x, p.z);
            const int cx = static_cast<int>(std::floor(p.x / cs));
            const int cz = static_cast<int>(std::floor(p.z / cs));
            auto& cell = cells[key(cx, cz)];
            cell.cx = cx;
            cell.cz = cz;
            q.setFromAxisAngle(up, u01(rng) * math::TWO_PI);
            Matrix4 m;
            // Scale field carries the CHM height; the level divides by its own
            // prototype height when it writes the matrix (same contract as the
            // forest LOD, so a future far tier needs no new bookkeeping).
            m.compose(Vector3(p.x, y - o.sink, p.z), q,
                      Vector3(p.canopyHeight, p.canopyHeight, p.canopyHeight));
            cell.xf.push_back(m);
            cell.sum.add(Vector3(p.x, y, p.z));
            ++cell.n;
            ++st.planted;
        }
        st.cells = static_cast<int>(cells.size());

        Matrix4 local;
        for (auto& [k, cell] : cells) {
            const Vector3 origin(cell.sum.x / static_cast<float>(cell.n),
                                 cell.sum.y / static_cast<float>(cell.n),
                                 cell.sum.z / static_cast<float>(cell.n));
            auto lod = LOD::create();
            lod->name = "bush_cell";
            lod->position.copy(origin);
            auto g = Group::create();
            const size_t vi = static_cast<size_t>((cell.cx * 31 + cell.cz * 17) & 0x7fffffff) %
                              variants.size();
            const auto& var = variants[vi];
            auto stems = InstancedMesh::create(var.trunkGeo, var.barkMat, cell.xf.size());
            auto leaves = InstancedMesh::create(var.leafGeo, var.leafMat, cell.xf.size());
            for (size_t i = 0; i < cell.xf.size(); ++i) {
                Vector3 p, sc;
                Quaternion rq;
                cell.xf[i].decompose(p, rq, sc);
                const float scale = std::clamp(sc.x / var.height, o.minScale, o.maxScale);
                local.compose(Vector3(p.x - origin.x, p.y - origin.y, p.z - origin.z), rq,
                              Vector3(scale, scale, scale));
                stems->setMatrixAt(i, local);
                leaves->setMatrixAt(i, local);
            }
            stems->instanceMatrix()->needsUpdate();
            leaves->instanceMatrix()->needsUpdate();
            g->add(stems);
            g->add(leaves);
            st.meshes += 2;
            lod->addLevel(g, 0.f);
            // An EMPTY group past the cull distance: LOD hides the other levels,
            // so nothing is drawn, no TLAS instance, no BLAS residency.
            lod->addLevel(Group::create(), o.cullDistance, kLodHysteresis);
            parent.add(lod);
        }
        return st;
    }

}// namespace threepp::vegetation

#endif// THREEPP_CANOPYFOREST_HPP
