// A generated tree at every distance.
//
// buildTreeLevels() grows ONE skeleton and makes four forms of it:
//
//   0  full       every leaf or needle spray the species has
//   1  reduced    the same branches without the thin twigs, and a share of the
//                 same leaves, grown to cover for the ones left out
//   2  impostor   the crown cut into a few dozen clusters, each on two crossed
//                 cards that carry that cluster's own picture (colour, normals
//                 and outline), round a plain trunk: a few hundred triangles
//   3  far        the same again, with fewer clusters and coarse pictures: about
//                 a hundred triangles
//
// Level 3 is there for the pictures and not for the triangles. A cutout drawn
// for 60 m averages away at 300 m and the tree thins out; pictures as coarse as
// the tree is small keep it standing.
//
// A birch, a spruce, a pine and a bush have no pictures: their leaves and
// needles are geometry in every level, fewer and larger ones the farther off
// (foliageIsGeometry).
//
// The pictures are drawn here, on the CPU, from level 0 itself, so whatever
// species, seed or textures a tree has, its far form shows that tree. Cards per
// cluster and not per tree are what let one form serve from the ground and from
// the air: they stand where the foliage is, so the outline is right from every
// side and the near clusters move against the far ones.
//
// makeTree() puts the levels under a LOD node. For a forest, makeStand(): every
// tree of a kind shares them.

#ifndef THREEPP_EXTRAS_VEGETATION_TREELOD_HPP
#define THREEPP_EXTRAS_VEGETATION_TREELOD_HPP

#include "threepp/extras/vegetation/BarkRelief.hpp"
#include "threepp/extras/vegetation/TreeGenerator.hpp"
#include "threepp/extras/vegetation/TreeTextures.hpp"
#include "threepp/loaders/TextureLoader.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace threepp::vegetation {

    // Whether a tree's leaves or needles are meshes and not pictures on cards.
    // Such a tree has too many triangles for one mesh to serve every distance: a
    // stand of it is drawn from two, closeDetail near by and standDetail beyond
    // kStandFormFrom.
    inline bool foliageIsGeometry(const TreeParams& params) {
        return params.leafStyle == LeafStyle::Needle || params.leafStyle == LeafStyle::Leaf;
    }

    // A tree of needles grown into a crown (the pine): thinned, its brushes are
    // slivers, and it is geometry at every distance as a tree of leaves is.
    inline bool foliageIsSlivers(const TreeParams& params) {
        return params.leafStyle == LeafStyle::Needle && params.branchingMode == BranchingMode::Colonise;
    }

    // ── What a tree is dressed in ────────────────────────────────────────
    struct TreeSkin {
        std::shared_ptr<Texture> bark, barkNormal;// repeat (kBarkRepeatU, kBarkRepeatV)
        std::shared_ptr<Texture> leaf, leafNormal;// TreeParams::leafAtlasCells cells a side; the normals are optional
        float alphaTest = 0.f;                    // 0 for leaves whose outline is their geometry
        float roughness = 0.75f;
        // Leaves are weak mirrors, and deep in a crown they mirror other
        // leaves. At full strength the sky's reflection is as bright as the
        // leaf itself and the crown turns chalky.
        float specular = 0.4f;
        float translucency = 0.3f;// light through the leaf (Vulkan)
        Color translucencyColor{0.90f, 1.00f, 0.42f};
    };

    // Drawn in code from the species' parameters: no files needed.
    // barkSize: texels a side, for half a metre round the trunk by a metre up it.
    inline TreeSkin makeTreeSkin(const TreeParams& params, unsigned int barkSize = 512) {
        TreeSkin skin;
        const auto bark = makeBarkTextures(barkSize, params.seed, params.barkColor, params.barkStyle);
        for (const auto& t : {bark.first, bark.second}) t->repeat.set(kBarkRepeatU, kBarkRepeatV);
        skin.bark = bark.first;
        skin.barkNormal = bark.second;
        skin.leaf = makeFoliageTexture(params, 512);
        skin.alphaTest = foliageAlphaTest(params);
        // Crisper than a tree without levels can be: these hand over to the
        // impostor before their mips fade. Fitted to the sky a tree hides when
        // drawn at four times the pixels: higher, and a pine stands bare at
        // 25 m in a 720p window, its needles averaged away.
        if (params.leafStyle == LeafStyle::Frond || params.leafStyle == LeafStyle::Blade) {
            const bool brushes = params.leafStyle == LeafStyle::Frond && params.sprayWidth < 0.6f;
            skin.alphaTest = skin.alphaTest > 0.f ? (brushes ? 0.27f : 0.34f) : 0.f;
        }
        if (params.leafStyle == LeafStyle::Frond) skin.specular = 0.2f;
        if (params.leafStyle == LeafStyle::Leaf) {
            skin.roughness = 0.62f;
            skin.specular = 0.30f;
            skin.translucency = 0.55f;
            skin.translucencyColor.setRGB(0.85f, 1.00f, 0.40f);
        }
        if (params.leafStyle == LeafStyle::Needle) {
            // Needles are drawn one by one and carry their colour themselves:
            // no map.
            skin.roughness = 0.7f;
            // They are smooth, and light comes through a crown of them: a soft
            // sheen. It comes from the strength and not from a lower roughness:
            // below 0.7 the Vulkan renderer traces reflections, one for every
            // needle, and the crown turns grey. More strength, and a wood's sunny
            // edge turns chalky; a spruce's flat sprays do so sooner.
            skin.specular = foliageIsSlivers(params) ? 0.50f : 0.30f;
            skin.translucency = 0.45f;
            skin.translucencyColor.setRGB(0.60f, 0.75f, 0.45f);
        } else if (params.leafColor[0] > params.leafColor[1]) {
            // Turned leaves have no green left to colour the light by, and are thin: against the sun they glow.
            skin.translucency = 0.60f;
            skin.translucencyColor.setRGB(1.00f, 0.80f, 0.34f);
        }
        return skin;
    }

    // From image files: <folder>/<name>_bark.png, _bark_n.png, _leaf.png and
    // _leaf_n.png, scans or photographs cut and laid out as the painted ones are
    // (scripts/trees/bake_tree_skins.py). What is missing is drawn in code.
    inline TreeSkin loadTreeSkin(const std::filesystem::path& folder, const std::string& name, const TreeParams& params) {
        TreeSkin skin = makeTreeSkin(params);
        TextureLoader loader;
        auto load = [&](const char* suffix, ColorSpace space) -> std::shared_ptr<Texture> {
            const auto file = folder / (name + suffix);
            if (!std::filesystem::exists(file)) return nullptr;
            auto t = loader.load(file, space);
            if (t) t->anisotropy = 8;
            return t;
        };
        if (auto bark = load("_bark.png", ColorSpace::sRGB)) {
            skin.bark = bark;
            skin.barkNormal = load("_bark_n.png", ColorSpace::Linear);
            for (const auto& t : {skin.bark, skin.barkNormal}) {
                if (!t) continue;
                t->wrapS = t->wrapT = TextureWrapping::Repeat;
                t->repeat.set(kBarkRepeatU, kBarkRepeatV);
            }
        }
        if (params.leafStyle == LeafStyle::Needle || params.leafStyle == LeafStyle::Leaf) return skin;// no map: the colour is in the vertices
        if (auto leaf = load("_leaf.png", ColorSpace::sRGB)) {
            skin.leaf = leaf;
            skin.leafNormal = load("_leaf_n.png", ColorSpace::Linear);
        }
        return skin;
    }

    struct TreeLevel {
        std::shared_ptr<BufferGeometry> trunk, foliage;
        std::shared_ptr<MeshStandardMaterial> trunkMaterial, foliageMaterial;
        float distance = 0.f;// from which it is drawn (m)

        [[nodiscard]] size_t triangles() const {
            size_t n = 0;
            for (const auto& g : {trunk, foliage}) {
                if (g && g->getIndex()) n += static_cast<size_t>(g->getIndex()->count()) / 3;
            }
            return n;
        }
    };

    struct TreeLodOptions {
        // Where the levels hand over, in tree heights. A tree at 5 heights is
        // about a fifth of the frame tall.
        float reducedFrom = 2.f;
        float impostorFrom = 5.5f;
        float farFrom = 12.f;
        TreeDetail reduced{0.006f, 0.35f, 0.6f, 0.22f};
        int clusters = 72;         // the crown's clusters in the impostor (two cards each)
        unsigned int cellSize = 80;// pixels a side of one card's picture
        int farClusters = 16;
        unsigned int farCellSize = 24;
        float farPieces = 1900.f;  // leaves a birch has in its far level (a spruce as many twigs, a pine twice as many slivers); four times that one level nearer
        // Over 0: one more level before the others, for a tree within so many metres of the camera. Its bole has the bark's
        // ridges and furrows in the mesh (BarkRelief) up to three metres: some hundred thousand triangles, a million on an old oak.
        float closeBark = 0.f;
        float barkCell = 0.007f;// of that mesh (m)
    };

    // The detail of a tree that a whole stand is instanced from, drawn at every
    // distance: the reduced mesh, or for a tree of needles the light one, every
    // twig a sliver (its reduced mesh is still some sixty thousand triangles).
    inline TreeDetail standDetail(const TreeParams& params, const TreeLodOptions& options = {}) {
        if (foliageIsSlivers(params)) return {0.018f, 0.013f, 0.35f, 0.40f};// a hundredth of its needles
        if (params.leafStyle == LeafStyle::Leaf) return {0.010f, 0.11f, 0.35f, 0.40f};
        return params.leafStyle == LeafStyle::Needle ? TreeDetail{0.018f, 0.125f, 0.35f, 0.5f} : options.reduced;
    }

    // The detail of the mesh a stand draws close by: a tree of needles keeps less
    // of the wood its foliage hides than a broadleaf does.
    inline TreeDetail closeDetail(const TreeParams& params, const TreeLodOptions& options = {}) {
        if (foliageIsSlivers(params)) return {0.005f, 0.08f, 0.5f, 0.25f};
        // Half of its leaves, each a little larger. A bush is seen from nearer by.
        if (params.leafStyle == LeafStyle::Leaf) return {0.003f, params.branchingMode == BranchingMode::Bush ? 0.70f : 0.50f, 0.6f, 0.22f};
        return params.leafStyle == LeafStyle::Needle ? TreeDetail{0.01f, 0.6f, 0.45f, 0.3f} : options.reduced;
    }

    namespace detail {

        // Linear colour and coverage of a texture at a uv, nearest texel.
        struct TexelReader {
            const unsigned char* data = nullptr;
            std::array<float, 4> missing{0.5f, 0.5f, 0.5f, 1.f};// what a mesh without a map reads
            int width = 0, height = 0, channels = 4;
            std::array<float, 256> linear{};// of a stored byte

            explicit TexelReader(const std::shared_ptr<Texture>& t) {
                if (!t || t->images().empty()) return;
                const auto& img = t->image();
                width = static_cast<int>(img.width());
                height = static_cast<int>(img.height());
                const auto& bytes = img.data<unsigned char>();
                if (width <= 0 || height <= 0) return;
                channels = static_cast<int>(bytes.size() / (static_cast<size_t>(width) * static_cast<size_t>(height)));
                if (channels < 3) return;
                const bool srgb = t->colorSpace == ColorSpace::sRGB;
                for (size_t i = 0; i < linear.size(); ++i) {
                    const float s = static_cast<float>(i) / 255.f;
                    linear[i] = !srgb ? s : s <= 0.04045f ? s / 12.92f : std::pow((s + 0.055f) / 1.055f, 2.4f);
                }
                data = bytes.data();
            }

            [[nodiscard]] std::array<float, 4> at(float u, float v) const {
                if (!data) return missing;
                const int x = std::min(width - 1, static_cast<int>(noise::wrap01(u) * static_cast<float>(width)));
                const int y = std::min(height - 1, static_cast<int>(noise::wrap01(v) * static_cast<float>(height)));
                const unsigned char* p = data + (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) *
                                                        static_cast<size_t>(channels);
                std::array<float, 4> c{0.f, 0.f, 0.f, channels > 3 ? static_cast<float>(p[3]) / 255.f : 1.f};
                for (size_t k = 0; k < 3; ++k) c[k] = linear[p[k]];
                return c;
            }
        };

        inline float toSrgb(float l) {
            l = std::clamp(l, 0.f, 1.f);
            return l <= 0.0031308f ? l * 12.92f : 1.055f * std::pow(l, 1.f / 2.4f) - 0.055f;
        }

        // One picture being drawn: a cluster seen along `facing`.
        struct ImpostorCard {
            Vector3 centre, right, up, facing;
            float halfW = 0.f, halfH = 0.f;
            std::vector<float> depth;
            std::vector<std::array<float, 3>> colour, normal;
        };

    }// namespace detail

    // The far form of a crown, drawn from its own full mesh.
    struct TreeImpostor {
        std::shared_ptr<BufferGeometry> cards;
        std::shared_ptr<DataTexture> map, normalMap;
        static constexpr float alphaTest = 0.35f;
    };

    inline TreeImpostor bakeTreeImpostor(const BufferGeometry& wood, const BufferGeometry& foliage,
                                         const TreeSkin& skin, int clusters, unsigned int cellSize,
                                         float trunkRadius, unsigned int seed = 1u) {
        // The attributes are read per vertex of every triangle of every card, so
        // they are looked up by name once.
        struct Source {
            const std::vector<float>*position, *normal, *uv, *colour;
            const std::vector<unsigned int>* index;
            detail::TexelReader map;
            bool bark;
        };
        auto source = [](const BufferGeometry& g, const std::shared_ptr<Texture>& map, bool bark) {
            auto array = [&](const char* name) -> const std::vector<float>* {
                return g.hasAttribute(name) ? &g.getAttribute<float>(name)->array() : nullptr;
            };
            Source s{array("position"), array("normal"), array("uv"), array("color"), &g.getIndex()->array(),
                     detail::TexelReader(map), bark};
            // Foliage without a map (needles) has its whole colour in the vertices.
            if (!bark && !map) s.map.missing = {1.f, 1.f, 1.f, 1.f};
            return s;
        };
        if (!foliage.getIndex() || foliage.getIndex()->count() < 3 || !wood.getIndex()) return {};
        const std::array<Source, 2> sources{source(foliage, skin.leaf, false), source(wood, skin.bark, true)};
        auto corner = [](const std::vector<float>& a, unsigned int i) {
            const size_t k = static_cast<size_t>(i) * 3;
            return Vector3{a[k], a[k + 1], a[k + 2]};
        };

        // ── Clusters: k-means over the leaves ────────────────────────────
        const auto& leafIndex = *sources[0].index;
        const size_t leaves = leafIndex.size() / 3;
        const int K = std::max(1, std::min<int>(clusters, static_cast<int>(leaves / 4)));
        std::vector<Vector3> points;
        const size_t stride = std::max<size_t>(1, leaves / 6000);
        for (size_t t = 0; t < leaves; t += stride) {
            points.push_back(corner(*sources[0].position, leafIndex[t * 3]));
        }
        math::Rng rng(seed ? seed : 1u);
        std::vector<Vector3> centres;
        centres.push_back(points[static_cast<size_t>(rng.nextFloat() * 0.999f * static_cast<float>(points.size()))]);
        std::vector<float> nearest(points.size(), std::numeric_limits<float>::max());
        while (static_cast<int>(centres.size()) < K) {// each new one in the emptiest place
            size_t far = 0;
            for (size_t i = 0; i < points.size(); ++i) {
                nearest[i] = std::min(nearest[i], points[i].distanceToSquared(centres.back()));
                if (nearest[i] > nearest[far]) far = i;
            }
            centres.push_back(points[far]);
        }
        auto closest = [&](const Vector3& p) {
            size_t best = 0;
            float d = std::numeric_limits<float>::max();
            for (size_t c = 0; c < centres.size(); ++c) {
                const float q = p.distanceToSquared(centres[c]);
                if (q < d) {
                    d = q;
                    best = c;
                }
            }
            return best;
        };
        Vector3 crown;
        for (int pass = 0; pass < 8; ++pass) {
            std::vector<Vector3> sum(centres.size());
            std::vector<int> count(centres.size(), 0);
            for (const auto& p : points) {
                const size_t c = closest(p);
                sum[c].add(p);
                ++count[c];
            }
            for (size_t c = 0; c < centres.size(); ++c) {
                if (count[c] > 0) centres[c].copy(sum[c]).divideScalar(static_cast<float>(count[c]));
            }
        }
        for (const auto& p : points) crown.add(p);
        crown.divideScalar(static_cast<float>(points.size()));

        // ── Two cards a cluster ──────────────────────────────────────────
        // One faces out of the crown, so the clusters on top lie flat and serve
        // the view from above; the other stands across it. On a slim crown
        // there is little to see from above, and the clusters up its axis are the
        // spire of a spruce: those get two standing cards, or they would be gone
        // from every side the one is edge-on.
        Box3 extent;
        for (const auto& p : points) extent.expandByPoint(p);
        Vector3 crownSize;
        extent.getSize(crownSize);
        const bool slim = crownSize.y > 1.7f * std::max(crownSize.x, crownSize.z);
        std::vector<detail::ImpostorCard> cards(centres.size() * 2);
        for (size_t c = 0; c < centres.size(); ++c) {
            Vector3 out, right, up;
            out.subVectors(centres[c], crown);
            out.y *= 0.8f;
            if (slim && out.y * out.y > out.x * out.x + out.z * out.z) out.y = 0.f;
            if (out.lengthSq() < 1e-6f) out.set(1.f, 0.f, 0.f);
            out.normalize();
            right.crossVectors(std::abs(out.y) > 0.95f ? Vector3(0.f, 0.f, -1.f) : Vector3(0.f, 1.f, 0.f), out).normalize();
            up.crossVectors(out, right).normalize();
            auto& a = cards[c * 2];
            a.facing = out;
            a.right = right;
            a.up = up;
            auto& b = cards[c * 2 + 1];
            b.facing = right;
            b.right.copy(out).multiplyScalar(-1.f);
            b.up = up;
        }

        // Which cluster every triangle belongs to. The trunk keeps its own mesh,
        // so its wood stays out of the pictures: all of it below the leaves, and
        // what is close about the axis in the lower crown.
        float lowest = std::numeric_limits<float>::max();
        for (const auto& p : points) lowest = std::min(lowest, p.y);
        std::vector<std::array<unsigned int, 3>> triangle;
        std::vector<unsigned char> owner;
        std::vector<std::vector<unsigned int>> members(centres.size());
        for (unsigned char s = 0; s < 2; ++s) {
            const auto& index = *sources[s].index;
            const auto& position = *sources[s].position;
            for (size_t t = 0; t + 2 < index.size(); t += 3) {
                const std::array<unsigned int, 3> tri{index[t], index[t + 1], index[t + 2]};
                Vector3 m = corner(position, tri[0]);
                m.add(corner(position, tri[1])).add(corner(position, tri[2])).divideScalar(3.f);
                if (s == 1 && (m.y < lowest ||
                               (m.y < crown.y && m.x * m.x + m.z * m.z < 4.f * trunkRadius * trunkRadius))) continue;
                members[closest(m)].push_back(static_cast<unsigned int>(triangle.size()));
                triangle.push_back(tri);
                owner.push_back(s);
            }
        }

        // ── Draw ─────────────────────────────────────────────────────────
        constexpr int SS = 3;// samples a pixel, per axis
        const int cell = static_cast<int>(std::max(16u, cellSize));
        constexpr int gutter = 2;
        const int inner = cell - 2 * gutter, res = inner * SS;
        for (size_t c = 0; c < cards.size(); ++c) {
            auto& card = cards[c];
            const auto& list = members[c / 2];
            float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f, z = 0.f;
            size_t seen = 0;
            for (const unsigned int t : list) {
                for (const unsigned int i : triangle[t]) {
                    const Vector3 p = corner(*sources[owner[t]].position, i);
                    const float x = p.dot(card.right), y = p.dot(card.up);
                    x0 = std::min(x0, x);
                    x1 = std::max(x1, x);
                    y0 = std::min(y0, y);
                    y1 = std::max(y1, y);
                    if (owner[t] == 0) {
                        z += p.dot(card.facing);
                        ++seen;
                    }
                }
            }
            if (seen == 0) continue;
            z /= static_cast<float>(seen);
            card.halfW = std::max((x1 - x0) * 0.5f, 1e-3f);
            card.halfH = std::max((y1 - y0) * 0.5f, 1e-3f);
            card.centre.copy(card.right).multiplyScalar((x0 + x1) * 0.5f)
                    .addScaledVector(card.up, (y0 + y1) * 0.5f)
                    .addScaledVector(card.facing, z);
            const size_t n = static_cast<size_t>(res) * static_cast<size_t>(res);
            card.depth.assign(n, -std::numeric_limits<float>::max());
            card.colour.assign(n, {});
            card.normal.assign(n, {});

            for (const unsigned int t : list) {
                const auto& src = sources[owner[t]];
                std::array<Vector3, 3> P, N, C;
                std::array<std::array<float, 2>, 3> T{};
                for (size_t k = 0; k < 3; ++k) {
                    const unsigned int i = triangle[t][k];
                    const Vector3 p = corner(*src.position, i);
                    P[k].set((p.dot(card.right) - x0) / (2.f * card.halfW) * static_cast<float>(res),
                             (p.dot(card.up) - y0) / (2.f * card.halfH) * static_cast<float>(res), p.dot(card.facing));
                    N[k] = corner(*src.normal, i);
                    if (src.uv) T[k] = {(*src.uv)[static_cast<size_t>(i) * 2], (*src.uv)[static_cast<size_t>(i) * 2 + 1]};
                    C[k] = corner(*src.colour, i);
                }
                const float area = (P[1].x - P[0].x) * (P[2].y - P[0].y) - (P[2].x - P[0].x) * (P[1].y - P[0].y);
                if (std::abs(area) < 1e-6f) continue;
                const int bx0 = std::max(0, static_cast<int>(std::floor(std::min({P[0].x, P[1].x, P[2].x}))));
                const int by0 = std::max(0, static_cast<int>(std::floor(std::min({P[0].y, P[1].y, P[2].y}))));
                const int bx1 = std::min(res - 1, static_cast<int>(std::ceil(std::max({P[0].x, P[1].x, P[2].x}))));
                const int by1 = std::min(res - 1, static_cast<int>(std::ceil(std::max({P[0].y, P[1].y, P[2].y}))));
                for (int y = by0; y <= by1; ++y) {
                    for (int x = bx0; x <= bx1; ++x) {
                        const float px = static_cast<float>(x) + 0.5f, py = static_cast<float>(y) + 0.5f;
                        const float b1 = ((px - P[0].x) * (P[2].y - P[0].y) - (P[2].x - P[0].x) * (py - P[0].y)) / area;
                        const float b2 = ((P[1].x - P[0].x) * (py - P[0].y) - (px - P[0].x) * (P[1].y - P[0].y)) / area;
                        const float b0 = 1.f - b1 - b2;
                        if (b0 < 0.f || b1 < 0.f || b2 < 0.f) continue;
                        const size_t i = static_cast<size_t>(y) * static_cast<size_t>(res) + static_cast<size_t>(x);
                        const float depth = P[0].z * b0 + P[1].z * b1 + P[2].z * b2;
                        if (depth <= card.depth[i]) continue;
                        const float u = T[0][0] * b0 + T[1][0] * b1 + T[2][0] * b2, v = T[0][1] * b0 + T[1][1] * b1 + T[2][1] * b2;
                        const auto texel = src.bark ? src.map.at(u * kBarkRepeatU, v * kBarkRepeatV) : src.map.at(u, v);
                        if (!src.bark && skin.alphaTest > 0.f && texel[3] < skin.alphaTest) continue;
                        card.depth[i] = depth;
                        Vector3 nrm;
                        nrm.addScaledVector(N[0], b0).addScaledVector(N[1], b1).addScaledVector(N[2], b2);
                        if (nrm.dot(card.facing) < 0.f) nrm.multiplyScalar(-1.f);// the side that is seen
                        card.normal[i] = {nrm.dot(card.right), nrm.dot(card.up), nrm.dot(card.facing)};
                        card.colour[i] = {texel[0] * (C[0].x * b0 + C[1].x * b1 + C[2].x * b2),
                                          texel[1] * (C[0].y * b0 + C[1].y * b1 + C[2].y * b2),
                                          texel[2] * (C[0].z * b0 + C[1].z * b1 + C[2].z * b2)};
                    }
                }
            }
        }

        // ── Atlas ────────────────────────────────────────────────────────
        const int columns = static_cast<int>(std::ceil(std::sqrt(static_cast<float>(cards.size()))));
        unsigned int size = 1;
        while (size < static_cast<unsigned int>(columns * cell)) size *= 2;// a power of two, for the mips
        const int perRow = static_cast<int>(size) / cell;
        std::vector<float> rgb(static_cast<size_t>(size) * size * 3, 0.f), bump(static_cast<size_t>(size) * size * 3, 0.f);
        std::vector<float> alpha(static_cast<size_t>(size) * size, 0.f);
        std::vector<char> filled(static_cast<size_t>(size) * size, 0);
        std::vector<float> positions, normals, uvs;
        std::vector<unsigned int> indices;
        for (size_t c = 0; c < cards.size(); ++c) {
            const auto& card = cards[c];
            if (card.depth.empty()) continue;
            const int ox = static_cast<int>(c) % perRow * cell + gutter, oy = static_cast<int>(c) / perRow * cell + gutter;
            for (int y = 0; y < inner; ++y) {
                for (int x = 0; x < inner; ++x) {
                    std::array<float, 3> sum{}, dir{};
                    int hits = 0;
                    for (int sy = 0; sy < SS; ++sy) {
                        for (int sx = 0; sx < SS; ++sx) {
                            const size_t i = static_cast<size_t>(y * SS + sy) * static_cast<size_t>(res) + static_cast<size_t>(x * SS + sx);
                            if (card.depth[i] <= -std::numeric_limits<float>::max()) continue;
                            ++hits;
                            for (size_t k = 0; k < 3; ++k) {
                                sum[k] += card.colour[i][k];
                                dir[k] += card.normal[i][k];
                            }
                        }
                    }
                    if (hits == 0) continue;
                    const size_t p = static_cast<size_t>(oy + y) * size + static_cast<size_t>(ox + x);
                    const float l = std::max(std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]), 1e-5f);
                    for (size_t k = 0; k < 3; ++k) {
                        rgb[p * 3 + k] = sum[k] / static_cast<float>(hits);
                        bump[p * 3 + k] = dir[k] / l;
                    }
                    alpha[p] = static_cast<float>(hits) / static_cast<float>(SS * SS);
                    filled[p] = 1;
                }
            }

            // The cutout. From afar a texel is an average over many leaves and
            // gaps, and one threshold turns a dense card solid and empties a
            // sparse one: a spruce loses its top. So find the threshold that
            // leaves standing the share of THIS card its picture covers, on
            // blocks of 4 x 4 texels (what it shows at about the distance it
            // takes over), and scale its alpha to bring that to the common one.
            std::vector<float> blocks;
            float covered = 0.f;
            for (int y = 0; y + 4 <= inner; y += 4) {
                for (int x = 0; x + 4 <= inner; x += 4) {
                    float a = 0.f;
                    for (int k = 0; k < 16; ++k) a += alpha[static_cast<size_t>(oy + y + k / 4) * size + static_cast<size_t>(ox + x + k % 4)];
                    if (a <= 0.f) continue;
                    blocks.push_back(a / 16.f);
                    covered += a / 16.f;
                }
            }
            if (!blocks.empty()) {
                const auto keep = std::min(blocks.size() - 1, static_cast<size_t>(covered));
                std::nth_element(blocks.begin(), blocks.begin() + static_cast<std::ptrdiff_t>(keep), blocks.end(), std::greater<>());
                const float scale = TreeImpostor::alphaTest / std::clamp(blocks[keep], 0.08f, 0.7f);
                for (int y = 0; y < inner; ++y) {
                    for (int x = 0; x < inner; ++x) {
                        auto& a = alpha[static_cast<size_t>(oy + y) * size + static_cast<size_t>(ox + x)];
                        a = std::min(a * scale, 1.f);
                    }
                }
            }

            const auto base = static_cast<unsigned int>(positions.size() / 3);
            const auto S = static_cast<float>(size);
            for (const auto& [sx, sy] : {std::pair{-1.f, -1.f}, std::pair{1.f, -1.f}, std::pair{1.f, 1.f}, std::pair{-1.f, 1.f}}) {
                Vector3 p = card.centre;
                p.addScaledVector(card.right, sx * card.halfW).addScaledVector(card.up, sy * card.halfH);
                positions.insert(positions.end(), {p.x, p.y, p.z});
                normals.insert(normals.end(), {card.facing.x, card.facing.y, card.facing.z});
                uvs.push_back((static_cast<float>(ox) + (sx > 0.f ? static_cast<float>(inner) : 0.f)) / S);
                uvs.push_back((static_cast<float>(oy) + (sy > 0.f ? static_cast<float>(inner) : 0.f)) / S);
            }
            indices.insert(indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
        }
        std::vector<char> filledNormals = filled;
        detail::dilateRGB(rgb, filled, size, 8);
        detail::dilateRGB(bump, filledNormals, size, 8);

        TreeImpostor result;
        result.map = DataTexture::create(4, size, size);
        result.normalMap = DataTexture::create(4, size, size);
        auto& m = result.map->image().data<unsigned char>();
        auto& b = result.normalMap->image().data<unsigned char>();
        for (size_t p = 0; p < alpha.size(); ++p) {
            for (size_t k = 0; k < 3; ++k) {
                m[p * 4 + k] = detail::toByte(detail::toSrgb(rgb[p * 3 + k]));
                b[p * 4 + k] = filledNormals[p] ? detail::toByte(bump[p * 3 + k] * 0.5f + 0.5f) : (k == 2 ? 255 : 128);
            }
            m[p * 4 + 3] = detail::toByte(alpha[p]);
            b[p * 4 + 3] = 255;
        }
        texgen::finishTexture(result.map, true, false);
        texgen::finishTexture(result.normalMap, false, false);

        result.cards = std::make_shared<BufferGeometry>();
        result.cards->setIndex(indices);
        result.cards->setAttribute("position", FloatBufferAttribute::create(positions, 3));
        result.cards->setAttribute("normal", FloatBufferAttribute::create(normals, 3));
        result.cards->setAttribute("uv", FloatBufferAttribute::create(uvs, 2));
        result.cards->computeBoundingBox();
        result.cards->computeBoundingSphere();
        return result;
    }

    namespace detail {
        // The nearest of the levels, again, with its bark carved.
        inline TreeLevel carvedLevel(const TreeGenerator& generator, const TreeLevel& near, const TreeParams& params, const TreeLodOptions& options) {
            const float cell = options.barkCell * std::clamp(params.trunkRadius / 0.25f, 1.f, 1.6f);// an old tree's ridges are wide
            const BarkRelief relief(params.seed, params.barkStyle, cell);
            TreeLevel level = near;
            constexpr float top = 3.f, step = 0.1f;
            const auto trunk = generator.makeTrunkGeometry(params, TreeDetail{0.f, 1.f, 1.f, 0.07f, top});
            const float R = std::max(params.trunkRadius, 0.01f);
            // The bole's middle and radius, every tenth of a metre up.
            std::vector<std::array<float, 3>> bole;
            for (const auto& node : generator.nodes()) {
                if (!node.trunk && node.parent >= 0) continue;
                while (static_cast<float>(bole.size()) * step <= std::min(node.position.y, top + 1.f)) bole.push_back({node.position.x, node.position.z, node.radius});
            }
            if (bole.empty()) bole.push_back({0.f, 0.f, R});
            // Less of it on a thin stem, and on the roots as they thin out; none on the branches, whose bark is as thin as they are.
            level.trunk = relief.carve(*trunk, cell, top, {kBarkRepeatU, kBarkRepeatV}, [&](const Vector3& p) {
                const auto& [x, z, r] = bole[std::min(static_cast<size_t>(std::max(p.y, 0.f) / step), bole.size() - 1)];
                const float d = std::hypot(p.x - x, p.z - z), low = std::clamp(1.f - p.y / std::max(4.f * R, 0.3f), 0.f, 1.f);
                const float reach = 1.45f * r + 5.f * R * low * low, out = std::clamp((d / R - 1.6f) / 2.2f, 0.f, 1.f);
                return std::clamp(R / 0.30f, 0.25f, 1.f) * (1.f - 0.7f * out) * std::clamp((1.2f * reach - d) / (0.2f * reach), 0.f, 1.f);
            });
            auto bark = near.trunkMaterial->clone<MeshStandardMaterial>();
            bark->normalScale.set(0.9f, 0.9f);// the grain and the pits, too fine for the mesh
            level.trunkMaterial = bark;
            level.distance = 0.f;
            return level;
        }

        // The four that stand in for each other from a few metres on.
        inline std::vector<TreeLevel> fartherLevels(const TreeGenerator& generator, const TreeParams& params, const TreeSkin& skin,
                                                    const TreeLodOptions& options) {
            auto bark = MeshStandardMaterial::create();
            bark->map = skin.bark;
            bark->normalMap = skin.barkNormal;
            bark->roughness = 0.92f;
            bark->metalness = 0.f;
            bark->vertexColors = true;// twig darkening

            auto leafMaterial = [&](const std::shared_ptr<Texture>& map, const std::shared_ptr<Texture>& normals, float alphaTest) {
                auto leaf = MeshPhysicalMaterial::create();
                leaf->map = map;
                leaf->normalMap = normals;
                leaf->roughness = skin.roughness;
                leaf->metalness = 0.f;
                leaf->specularIntensity = skin.specular;
                leaf->translucency = skin.translucency;
                leaf->translucencyColor = skin.translucencyColor;
                leaf->alphaTest = alphaTest;
                leaf->side = Side::Double;
                return leaf;
            };
            auto leaf = leafMaterial(skin.leaf, skin.leafNormal, skin.alphaTest);
            leaf->vertexColors = true;// canopy occlusion, and each leaf its own shade

            // The reduced level is drawn farther out, where a cutout's mips have
            // averaged toward its coverage: the threshold of the full level would
            // take a pine's needles off at 70 m.
            const bool brushes = params.leafStyle == LeafStyle::Frond && params.sprayWidth < 0.6f;
            auto leafFarther = leafMaterial(skin.leaf, skin.leafNormal, skin.alphaTest * (brushes ? 0.74f : 0.80f));
            leafFarther->vertexColors = true;
            TreeDetail reduced = closeDetail(params, options);
            TreeParams farther = params;
            if (brushes) {
                // A pine's shoots close up as their needles blur together: fewer do,
                // and smaller ones.
                reduced.foliage *= 0.6f;
                farther.leafSize *= 0.74f;
            }

            std::vector<TreeLevel> levels(4);
            levels[0].trunk = generator.makeTrunkGeometry(params);
            levels[0].foliage = generator.makeLeafGeometry(params);
            levels[1].trunk = generator.makeTrunkGeometry(params, reduced);
            levels[1].foliage = generator.makeLeafGeometry(farther, reduced);
            for (int i : {0, 1}) {
                levels[static_cast<size_t>(i)].trunkMaterial = bark;
                levels[static_cast<size_t>(i)].foliageMaterial = i == 0 ? leaf : leafFarther;
            }

            // A tree without leaves is as high as its wood.
            const auto& top = levels[0].foliage->boundingBox ? levels[0].foliage->boundingBox : levels[0].trunk->boundingBox;
            const float height = top ? std::max(top->max().y, 1.f) : 1.f;
            levels[1].distance = height * options.reducedFrom;
            levels[2].distance = height * options.impostorFrom;
            levels[3].distance = height * options.farFrom;
            if (params.leafStyle == LeafStyle::Leaf || foliageIsSlivers(params)) {
                // Leaves, or a pine's needles, all the way out, fewer and larger: thin pieces with sky
                // between them hold the crown's grain and outline where a picture
                // on a card averages away. The first hand-over goes by the size of
                // a leaf (a dozen pixels off, its outline is gone), and half of the
                // leaves stay. The far ones go by the size of the tree in the frame,
                // so they have a number of pieces and not a share of the leaves: an
                // old tree of a quarter of a million leaves costs what a young one does.
                const auto* index = levels[0].foliage->getIndex();
                const auto triangles = index ? index->count() / 3 : 0;
                // A needle is one triangle and so is a sliver, and a thinned leaf is two.
                const bool slivers = foliageIsSlivers(params);
                const float leaves = static_cast<float>(triangles) / static_cast<float>(slivers ? 1 : TreeGenerator::leafTriangles(params.leafShape));
                auto pieces = [&](float n) { return std::min(0.5f, (slivers ? 2.f : 1.f) * n / std::max(leaves, 1.f)); };
                const float wood = std::max(height, 5.f);// a bush's is no finer than a small tree's
                const std::array<TreeDetail, 3> thinner{closeDetail(params, options),
                                                        TreeDetail{wood * 0.0009f, pieces(options.farPieces * 4.f), 0.35f, 0.40f},
                                                        TreeDetail{wood * 0.0016f, pieces(options.farPieces), 0.25f, 0.60f}};
                // A bush's leaves are large for its height, so it hands over later.
                const bool bush = params.branchingMode == BranchingMode::Bush;
                levels[1].distance = std::min(levels[1].distance * (bush ? 1.4f : 1.f), 250.f * params.leafSize);
                levels[2].distance *= bush ? 1.3f : 0.73f;
                levels[3].distance *= bush ? 1.5f : 0.83f;
                for (size_t i = 1; i < 4; ++i) {
                    levels[i].trunk = generator.makeTrunkGeometry(params, thinner[i - 1]);
                    levels[i].foliage = generator.makeLeafGeometry(params, thinner[i - 1]);
                    levels[i].trunkMaterial = bark;
                    levels[i].foliageMaterial = leaf;
                }
                return levels;
            }
            if (params.leafStyle == LeafStyle::Needle) {
                // A spruce too: its fine tips are what a picture loses first, and
                // they are its outline. Every twig a sliver, then a share of them;
                // on an old tree a number of them, as above.
                TreeDetail every = standDetail(params, options);
                levels[2].foliage = generator.makeLeafGeometry(params, every);
                const auto* index = levels[2].foliage->getIndex();
                const float twigs = std::max(index ? static_cast<float>(index->count() / 3) : 0.f, 1.f);
                const float all = every.foliage;
                if (twigs > options.farPieces * 4.f) {
                    every.foliage = all * options.farPieces * 4.f / twigs;
                    levels[2].foliage = generator.makeLeafGeometry(params, every);
                }
                every.minRadius = std::max(every.minRadius, height * 0.0018f);
                const TreeDetail some{height * 0.0025f, all * std::min(0.5f, options.farPieces / twigs), 0.25f, 0.60f};
                levels[2].trunk = generator.makeTrunkGeometry(params, every);
                levels[3].trunk = generator.makeTrunkGeometry(params, some);
                levels[3].foliage = generator.makeLeafGeometry(params, some);
                for (const size_t i : {2, 3}) {
                    levels[i].trunkMaterial = bark;
                    levels[i].foliageMaterial = leafFarther;
                }
                return levels;
            }
            const std::array<std::pair<int, unsigned int>, 2> pictures{std::pair{options.clusters, options.cellSize},
                                                                       std::pair{options.farClusters, options.farCellSize}};
            // (Pictures of the crown: the roots stay geometry and are left out.)
            TreeParams rootless = params;
            rootless.surfaceRoots = 0;
            const auto wood = params.surfaceRoots > 0 ? generator.makeTrunkGeometry(rootless) : levels[0].trunk;
            for (size_t i = 0; i < pictures.size(); ++i) {
                const auto& picture = pictures[i];
                const auto impostor = bakeTreeImpostor(*wood, *levels[0].foliage, skin, picture.first,
                                                       picture.second, params.trunkRadius, params.seed);
                auto& level = levels[2 + i];
                level.trunk = generator.makeTrunkGeometry(params, TreeDetail{params.trunkRadius * 0.45f, 1.f, i == 0 ? 0.45f : 0.2f, 0.35f});
                level.trunkMaterial = bark;
                level.foliage = impostor.cards;
                // Drawn a little under the threshold the pictures were fitted to: each
                // level is seen out to twice the distance it takes over at, deeper in
                // the mips, where that one would wear the crown away.
                level.foliageMaterial = leafMaterial(impostor.map, impostor.normalMap, impostor.alphaTest * 0.77f);
            }

            return levels;
        }
    }// namespace detail

    // Every level of one tree, nearest first: four, or five with options.closeBark.
    inline std::vector<TreeLevel> buildTreeLevels(const TreeParams& params, const TreeSkin& skin,
                                                  const TreeLodOptions& options = {}) {
        TreeGenerator generator(params.seed);
        generator.buildSkeleton(params);
        auto levels = detail::fartherLevels(generator, params, skin, options);
        if (options.closeBark > 0.f) {
            levels.front().distance = options.closeBark;
            for (size_t i = 1; i < levels.size(); ++i) levels[i].distance = std::max(levels[i].distance, options.closeBark * (1.f + 0.5f * static_cast<float>(i)));
            levels.insert(levels.begin(), detail::carvedLevel(generator, levels.front(), params, options));
        }
        return levels;
    }

    // ── A stand by distance ──────────────────────────────────────────────
    // From how far off a tree of needles may be drawn as its stand form, every
    // twig one sliver (m). Nearer, the slivers show as slivers.
    inline constexpr float kStandFormFrom = 50.f;
    // The hysteresis of every LOD here and in the forest built on this (see
    // LOD::addLevel), so a camera lingering on a switching distance does not flip
    // the trees back and forth.
    inline constexpr float kLodHysteresis = 0.05f;

    namespace detail {
        // One level's meshes at these places, each moved by -origin.
        inline std::shared_ptr<Group> instanceLevel(const TreeLevel& level, const std::vector<Matrix4>& places,
                                                    const Vector3& origin = {}) {
            auto group = Group::create();
            for (const auto& [geometry, material] : {std::pair{level.trunk, level.trunkMaterial},
                                                     std::pair{level.foliage, level.foliageMaterial}}) {
                if (!geometry || !material) continue;
                auto mesh = InstancedMesh::create(geometry, material, places.size());
                mesh->castShadow = true;
                mesh->receiveShadow = true;
                Vector3 p;
                for (size_t i = 0; i < places.size(); ++i) {
                    Matrix4 local = places[i];
                    p.setFromMatrixPosition(places[i]);
                    local.setPosition(p.sub(origin));
                    mesh->setMatrixAt(i, local);
                }
                mesh->instanceMatrix()->needsUpdate();
                group->add(mesh);
            }
            return group;
        }
    }// namespace detail

    // Lays a tree on sloping ground, where the ground rises by `riseX` and `riseZ`
    // for each metre along x and z. The trunk stays upright and everything off
    // its axis moves up or down with the ground under it: the roots follow the
    // hill, and the crown leans along it a little. A slope steeper than `most`
    // is followed only that far. Give the matrix as it goes to the mesh: taken
    // apart into position, turn and scale, it loses the slope.
    inline void followSlope(Matrix4& place, float riseX, float riseZ, float most = 0.45f) {
        const float steep = std::hypot(riseX, riseZ);
        const float share = steep > most ? most / steep : 1.f;
        for (size_t column = 0; column < 3; ++column) {
            float* c = place.elements.data() + 4 * column;
            c[1] += share * (riseX * c[0] + riseZ * c[2]);
        }
    }

    class ScatterField;

    // Many trees of one kind, each drawn by how far off it is, at one level and
    // never two. However many there are, a stand is a handful of objects, one
    // mesh to a level's wood and one to its foliage, and a frame costs what the
    // trees near the camera do (ScatterField).
    //
    // It is a LOD without levels of its own: the renderers call update() before
    // they draw it, and nobody else has to.
    class Stand: public LOD {

    public:
        Stand() = default;
        // The places (Y up) go by cells of a grid, and the trees of a cell change
        // level together, by the camera's distance to its middle: a tree is off
        // the level's distance by at most half the cell's diagonal. `middle` is
        // the point of a tree, in its own metres, that the distance is taken to:
        // its foot, or the middle of its crown where a level is meant for a few
        // metres from the leaves and the tree is taller than that. `colors`, one to
        // a place if any: each multiplies the materials' (linear).
        Stand(std::vector<TreeLevel> levels, std::vector<Matrix4> places, float cellSize, const Vector3& middle, std::vector<Color> colors = {});

        void update(Camera& camera) override;

        [[nodiscard]] const std::vector<TreeLevel>& forms() const { return forms_; }
        [[nodiscard]] const std::vector<Matrix4>& places() const { return places_; }
        [[nodiscard]] const std::vector<Color>& colors() const { return colors_; }
        // The meshes; null where no tree stands. They are others after plant(),
        // and at times while a camera zooms in.
        [[nodiscard]] const std::shared_ptr<ScatterField>& field() const { return field_; }

        [[nodiscard]] float cellSize() const { return cellSize_; }
        [[nodiscard]] const Vector3& middle() const { return middle_; }

        // Trees at these places, in these colors if any, in place of the ones there are.
        void plant(std::vector<Matrix4> places, std::vector<Color> colors = {});

        // Shadows, layers and sway as another stand's field() has them, mesh by mesh.
        void dressAs(const Object3D& field);

        void copy(const Object3D& source, bool recursive = false) override;
        [[nodiscard]] bool isOwnPart(const Object3D& child) const override;

    protected:
        std::shared_ptr<Object3D> createDefault() override;

    private:
        std::vector<TreeLevel> forms_;// nearest first
        std::vector<Matrix4> places_;
        std::vector<Color> colors_;
        float cellSize_ = 20.f;
        Vector3 middle_;
        float zoom_ = 1.f;// the most, of the camera's over the stand's own scale, that the field is made for
        std::shared_ptr<ScatterField> field_;

        void build();
    };

    inline std::shared_ptr<Stand> makeStand(const std::vector<TreeLevel>& levels, const std::vector<Matrix4>& places,
                                            float cellSize = 20.f, const Vector3& middle = {}, const std::vector<Color>& colors = {}) {
        return std::make_shared<Stand>(levels, places, cellSize, middle, colors);
    }

    // One tree: a LOD node over the levels' meshes. Trees of the same kind share
    // the levels, so build those once and call this for each.
    inline std::shared_ptr<LOD> makeTree(const std::vector<TreeLevel>& levels) {
        auto tree = LOD::create();
        for (const auto& level : levels) {
            auto node = Group::create();
            for (const auto& [geometry, material] : {std::pair{level.trunk, level.trunkMaterial},
                                                     std::pair{level.foliage, level.foliageMaterial}}) {
                if (!geometry) continue;
                auto mesh = Mesh::create(geometry, material);
                mesh->castShadow = true;
                mesh->receiveShadow = true;
                node->add(mesh);
            }
            tree->addLevel(node, level.distance, kLodHysteresis);
        }
        return tree;
    }

}// namespace threepp::vegetation

#endif// THREEPP_EXTRAS_VEGETATION_TREELOD_HPP
