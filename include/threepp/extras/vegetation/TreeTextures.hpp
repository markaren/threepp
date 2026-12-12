// Procedural textures for the vegetation system.
//
// Everything here is generated in-engine as DataTextures — no external image
// files.  Two generators are provided:
//
//   makeLeafClusterTexture()  — an RGBA alpha-cutout atlas of a small cluster
//                               of leaves, for use as `map` on leaf cards
//                               (sampled with alphaTest to punch out the leaf
//                               silhouette).
//   makeBarkTextures()        — a tiling bark albedo + matching tangent-space
//                               normal map for the trunk/branch tubes.
//
// All output is deterministic for a given seed.

#ifndef THREEPP_EXTRAS_VEGETATION_TREETEXTURES_HPP
#define THREEPP_EXTRAS_VEGETATION_TREETEXTURES_HPP

#include "threepp/extras/core/NoiseUtils.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace threepp::vegetation {

    namespace detail {

        // These lived here first and were re-extracted verbatim into the shared
        // threepp::noise helpers (extras/core/NoiseUtils.hpp) — same bits, so
        // every generated texture is unchanged.
        using noise::hash2;
        using noise::smooth;
        using noise::toByte;

        // sin(PI*x)^e — the standard "widest in the middle, zero at both ends"
        // blade/taper profile.
        //
        // MUST go through here rather than pow(sin(PI*x), e) written inline.
        // PI in float is 3.14159274f, i.e. slightly ABOVE pi, so sin(PI*1.0f)
        // evaluates to -8.7e-8 — negative. A fractional exponent on a negative
        // base is NaN, and x lands exactly on 1.0 whenever the caller clamps
        // with min(..., 1.f). The NaN then propagates into a blade length or
        // half-width, where it is far worse than a bad pixel: every subsequent
        // `if (v > limit) continue` bounds check silently fails (all comparisons
        // against NaN are false), so the shape escapes its own extent and paints
        // NaN — which quantises to BLACK — across the rest of the tile.
        inline float lobe(float x, float e) {
            return std::pow(std::max(std::sin(3.14159265358979f * std::clamp(x, 0.f, 1.f)), 0.f), e);
        }

        // ── Alpha-edge RGB dilation ──────────────────────────────────────
        //
        // Cutout foliage is drawn onto a ZERO-initialised (transparent BLACK)
        // buffer, so every texel outside a leaf holds RGB 0. Bilinear filtering
        // and mip generation both blend colour ACROSS the alpha edge, which
        // drags that black into the outermost leaf texels — a dark fringe that
        // survives alphaTest and reads as grime around every leaf, and gets
        // worse with distance as coarser mips mix in more empty texels.
        //
        // Fix: push opaque colour outward into the transparent region before
        // upload, so the RGB channel is continuous across the silhouette and
        // there is no dark colour left to bleed in. Alpha is untouched — the
        // cutout shape is unchanged, only the colour under it.
        // `rgb` is size*size*3 colour, `filled` a parallel size*size mask that is
        // true wherever the colour is meaningful (i.e. inside the cutout). Each
        // pass grows the filled region by one texel, averaging the already-filled
        // neighbours. Alpha lives elsewhere and is never touched.
        inline void dilateRGB(std::vector<float>& rgb, std::vector<char>& filled,
                              unsigned int size, int passes) {
            const auto S = static_cast<int>(size);
            auto around = [S](int px, auto&& visit) {
                const int x = px % S, y = px / S;
                for (int ny = std::max(0, y - 1); ny <= std::min(S - 1, y + 1); ++ny) {
                    for (int nx = std::max(0, x - 1); nx <= std::min(S - 1, x + 1); ++nx) visit(ny * S + nx);
                }
            };
            // Only texels beside the ones filled last can be filled next, so
            // each pass visits that rim and not the whole tile.
            std::vector<int> rim, next;
            std::vector<char> queued(filled.size(), 0);
            for (int px = 0; px < S * S; ++px) {
                if (filled[static_cast<size_t>(px)]) continue;
                bool beside = false;
                around(px, [&](int q) { beside |= filled[static_cast<size_t>(q)] != 0; });
                if (!beside) continue;
                rim.push_back(px);
                queued[static_cast<size_t>(px)] = 1;
            }
            std::vector<std::array<float, 3>> colours;
            for (int p = 0; p < passes && !rim.empty(); ++p) {
                colours.clear();
                for (const int px : rim) {
                    std::array<float, 3> sum{};
                    float w = 0.f;
                    around(px, [&](int q) {
                        if (!filled[static_cast<size_t>(q)]) return;
                        for (size_t k = 0; k < 3; ++k) sum[k] += rgb[static_cast<size_t>(q) * 3 + k];
                        w += 1.f;
                    });
                    for (auto& c : sum) c /= w;
                    colours.push_back(sum);
                }
                // The whole rim at once: a texel must not feed its neighbour in the same pass.
                for (size_t i = 0; i < rim.size(); ++i) {
                    const auto px = static_cast<size_t>(rim[i]);
                    for (size_t k = 0; k < 3; ++k) rgb[px * 3 + k] = colours[i][k];
                    filled[px] = 1;
                }
                next.clear();
                for (const int px : rim) {
                    around(px, [&](int q) {
                        if (filled[static_cast<size_t>(q)] || queued[static_cast<size_t>(q)]) return;
                        queued[static_cast<size_t>(q)] = 1;
                        next.push_back(q);
                    });
                }
                rim.swap(next);
            }
        }

        using noise::valueNoise;

        // ── Variant atlas ────────────────────────────────────────────────
        //
        // Tile N×N INDEPENDENTLY SEEDED copies of a cutout tile into one
        // texture, each cell rendered at the full requested resolution (the
        // atlas is size·N square — a 2×2 grid of 256² sprigs costs 1 MB).
        //
        // Foliage cards all sample the same map with the same UVs, so with one
        // tile every card in a forest is the same image: at any distance where
        // a card resolves, the canopy reads as one square stamp repeated. Tint
        // and size jitter do not hide that, because what repeats is the
        // SILHOUETTE. The geometry side picks a cell per card
        // (TreeParams::leafAtlasCells) and must agree on N.
        template<typename MakeTile>
        std::shared_ptr<DataTexture> tileVariants(unsigned int size, unsigned int seed,
                                                  int variants, MakeTile&& makeTile) {
            const int n = std::clamp(variants, 1, 4);
            if (n == 1) return makeTile(size, seed);

            const unsigned int N = static_cast<unsigned int>(n);
            const unsigned int W = size * N;
            auto atlas = DataTexture::create(4, W, W);
            auto& dst = atlas->image().data<unsigned char>();
            for (unsigned int cy = 0; cy < N; ++cy) {
                for (unsigned int cx = 0; cx < N; ++cx) {
                    // Decorrelate the cells: neighbouring seeds in a plain
                    // counter produce visibly related sprigs with this Rng.
                    const unsigned int s = seed * 2654435761u + (cy * N + cx) * 40503u + 1u;
                    const std::shared_ptr<DataTexture> tile = makeTile(size, s ? s : 1u);
                    const auto& src = tile->image().data<unsigned char>();
                    for (unsigned int y = 0; y < size; ++y) {
                        const unsigned char* sp = src.data() + static_cast<size_t>(y) * size * 4;
                        unsigned char* dp = dst.data() +
                                (static_cast<size_t>(cy * size + y) * W + cx * size) * 4;
                        std::copy(sp, sp + static_cast<size_t>(size) * 4, dp);
                    }
                }
            }
            texgen::finishTexture(atlas, true, false);
            return atlas;
        }

        // ── Cutout canvas ────────────────────────────────────────────────
        //
        // A tile the foliage painters draw shapes onto, back to front: the last
        // shape to cover a texel sets its colour, and alpha keeps the largest
        // coverage. Each shape visits only its own bounding box, so a tile of a
        // thousand needles costs about what its needles cover.
        struct CutoutCanvas {

            unsigned int size;
            std::vector<float> rgb, alpha;
            std::vector<char> filled;

            explicit CutoutCanvas(unsigned int size)
                : size(size), rgb(static_cast<size_t>(size) * size * 3, 0.f),
                  alpha(static_cast<size_t>(size) * size, 0.f),
                  filled(static_cast<size_t>(size) * size, 0) {}

            // The antialiased margin of a shape, in uv units (~1 texel).
            [[nodiscard]] float margin() const { return 1.2f / static_cast<float>(size); }

            // `shade(u, v, colour)` returns the coverage of a texel and writes its colour.
            template<class Shade>
            void paint(float u0, float v0, float u1, float v1, Shade&& shade) {
                const auto S = static_cast<float>(size);
                const int last = static_cast<int>(size) - 1;
                const int x0 = std::max(0, static_cast<int>(std::floor(std::min(u0, u1) * S)) - 1);
                const int y0 = std::max(0, static_cast<int>(std::floor(std::min(v0, v1) * S)) - 1);
                const int x1 = std::min(last, static_cast<int>(std::ceil(std::max(u0, u1) * S)) + 1);
                const int y1 = std::min(last, static_cast<int>(std::ceil(std::max(v0, v1) * S)) + 1);
                for (int y = y0; y <= y1; ++y) {
                    for (int x = x0; x <= x1; ++x) {
                        std::array<float, 3> c{};
                        const float cov = shade((static_cast<float>(x) + 0.5f) / S,
                                                (static_cast<float>(y) + 0.5f) / S, c);
                        if (cov <= 0.f) continue;
                        const auto pi = static_cast<size_t>(y) * size + static_cast<size_t>(x);
                        for (size_t k = 0; k < 3; ++k) rgb[pi * 3 + k] = c[k];
                        alpha[pi] = std::max(alpha[pi], std::min(cov, 1.f));
                        filled[pi] = 1;
                    }
                }
            }

            // A tapered line from a (half width ha) to b (half width hb): twigs and needles.
            void stroke(float ax, float ay, float bx, float by, float ha, float hb,
                        const std::array<float, 3>& colour) {
                const float ex = bx - ax, ey = by - ay;
                const float len2 = ex * ex + ey * ey;
                if (len2 < 1e-9f) return;
                const float aa = margin(), pad = std::max(ha, hb) + aa;
                paint(std::min(ax, bx) - pad, std::min(ay, by) - pad,
                      std::max(ax, bx) + pad, std::max(ay, by) + pad,
                      [&](float u, float v, std::array<float, 3>& c) {
                          const float t = std::clamp(((u - ax) * ex + (v - ay) * ey) / len2, 0.f, 1.f);
                          const float dx = u - (ax + ex * t), dy = v - (ay + ey * t);
                          c = colour;
                          return std::clamp((ha + (hb - ha) * t - std::sqrt(dx * dx + dy * dy)) / aa + 0.5f, 0.f, 1.f);
                      });
            }

            [[nodiscard]] std::shared_ptr<DataTexture> finish() {
                dilateRGB(rgb, filled, size, 6);
                auto tex = DataTexture::create(4, size, size);
                auto& px = tex->image().data<unsigned char>();
                for (size_t pi = 0; pi < alpha.size(); ++pi) {
                    for (size_t k = 0; k < 3; ++k) px[pi * 4 + k] = toByte(rgb[pi * 3 + k]);
                    px[pi * 4 + 3] = toByte(alpha[pi]);
                }
                texgen::finishTexture(tex, true, false);
                return tex;
            }
        };

        // ── Tiling noise with its own period per axis ────────────────────
        //
        // noise::valueNoise wraps both axes at one period, so a field stretched
        // along the trunk (few cells in v, many in u) does not tile in v. Here
        // x runs over [0, px) and y over [0, py).
        inline int wrapCell(int v, int period) { return ((v % period) + period) % period; }

        inline float tileNoise(float x, float y, int px, int py, unsigned int seed) {
            const int xi = static_cast<int>(std::floor(x)), yi = static_cast<int>(std::floor(y));
            const float fx = smooth(x - static_cast<float>(xi)), fy = smooth(y - static_cast<float>(yi));
            auto at = [&](int dx, int dy) { return hash2(wrapCell(xi + dx, px), wrapCell(yi + dy, py), seed); };
            return noise::lerp(noise::lerp(at(0, 0), at(1, 0), fx), noise::lerp(at(0, 1), at(1, 1), fx), fy);
        }

        // Cellular noise: the distance between the nearest and the second
        // nearest feature point (0 on a crack, growing toward a plate's middle),
        // and a random number of the plate's own.
        inline float tileCracks(float x, float y, int px, int py, unsigned int seed, float& plate) {
            const int xi = static_cast<int>(std::floor(x)), yi = static_cast<int>(std::floor(y));
            float d1 = 9.f, d2 = 9.f;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int cx = wrapCell(xi + dx, px), cy = wrapCell(yi + dy, py);
                    const float ox = static_cast<float>(xi + dx) + hash2(cx, cy, seed) - x;
                    const float oy = static_cast<float>(yi + dy) + hash2(cx, cy, seed + 1u) - y;
                    const float d = std::sqrt(ox * ox + oy * oy);
                    if (d < d1) {
                        d2 = d1;
                        d1 = d;
                        plate = hash2(cx, cy, seed + 2u);
                    } else if (d < d2) {
                        d2 = d;
                    }
                }
            }
            return d2 - d1;
        }

    }// namespace detail

    // ── Bark tile scale ──────────────────────────────────────────────────
    //
    // A bark tile stands for kBarkTileWidth x kBarkTileHeight metres of trunk.
    // TreeGenerator lays its uvs out so that a texture repeat of
    // (kBarkRepeatU, kBarkRepeatV) draws the tile at that size on every trunk
    // and limb; set that repeat on both textures of makeBarkTextures.
    constexpr float kBarkTileWidth = 0.5f;
    constexpr float kBarkTileHeight = 1.0f;
    constexpr float kBarkRepeatU = 3.0f;
    constexpr float kBarkRepeatV = 0.5f;

    // ── Leaf blade outline, per species ──────────────────────────────────
    // ── Bark surface character, per species ──────────────────────────────
    enum class BarkStyle {
        Furrowed = 0,// deep vertical ridges — oak, most broadleaves
        Plated = 1,  // irregular scale plates split by fissures — pine, spruce
        Papery = 2,  // smooth pale bark with horizontal lenticels — birch
    };

    enum class LeafShape {
        Ovate = 0,     // broad, rounded, pointed tip — the generic broadleaf
        Lobed = 1,     // deeply scalloped margin — oak
        Serrate = 2,   // fine-toothed margin, small blade — birch
        Lanceolate = 3,// long and narrow — willow
    };

    namespace detail {
        // Half-width of a leaf blade along its length (s = 0 petiole .. 1 tip),
        // 0..1. `s^0.85` skews the widest point below halfway and draws the tip
        // out to a point: a symmetric sin() lobe reads as an almond, not a leaf.
        inline float bladeProfile(LeafShape shape, float s) {
            constexpr float PI = 3.14159265358979f;
            s = std::clamp(s, 0.f, 1.f);
            const float ovate = lobe(std::pow(s, 0.85f), 0.70f);
            switch (shape) {
                case LeafShape::Lobed:
                    // Rounded lobes down both margins, widest past the middle
                    // and narrowing to the stalk: oak.
                    return lobe(std::pow(s, 1.35f), 0.60f) * (0.80f + 0.20f * std::cos(8.f * PI * s - 0.5f));
                case LeafShape::Serrate:
                    // Fine marginal teeth — birch.
                    return ovate * (0.90f + 0.10f * std::sin(26.f * s));
                case LeafShape::Lanceolate:
                    // Long, narrow, drawn out to a point — willow.
                    return lobe(std::pow(s, 0.72f), 1.00f);
                case LeafShape::Ovate:
                default:
                    return ovate;
            }
        }
    }// namespace detail

    // ── Cutout threshold for the foliage atlases ─────────────────────────
    //
    // Pair this with makeLeafClusterTexture / makeNeedleFrondTexture, and note
    // that it MUST sit BELOW the atlas's own coverage fraction (a sprig tile is
    // ~22% opaque).
    //
    // Mip generation averages alpha, so a texel at mip N holds the local
    // COVERAGE of the sprig, not an alpha. Once a card is a handful of pixels
    // across, every one of its texels reads ~0.22 — a 0.4 cutoff then discards
    // the ENTIRE canopy in one step, while the trunk and branch tubes are
    // opaque geometry and survive: mid-distance broadleaves turn into bare
    // white skeletons, which on a birch is unmissable. Below the coverage
    // fraction the far mips pass instead, so a card that is 2 px across
    // resolves to solid leaf colour — which is what a tree at that range
    // should look like.
    //
    // The textbook fix is a coverage-preserving mip chain (rescale alpha per
    // level so the passing fraction stays constant). That needs the renderer to
    // upload a supplied chain rather than box-filtering its own, on both
    // backends; this constant is what works with the chain they build today.
    constexpr float kLeafAlphaTest = 0.18f;

    // ── Leaf-sprig alpha cutout ──────────────────────────────────────────
    //
    // ONE foliage card = one SPRIG: a petiole running up the tile with a dozen
    // small leaflets alternating down both sides, thinning toward the tip.
    //
    // This is the difference between foliage that reads as a tree and foliage
    // that reads as a pile of green shapes. A card is ~0.5-0.8 world units
    // across; if the texture holds three or four leaf silhouettes then each
    // painted leaf is ~25cm and the canopy looks like cabbage. A real broadleaf
    // is 5-10cm, so the card has to carry 10-16 of them — the density has to
    // come from the TEXTURE, not from stacking more quads (which costs
    // triangles, overdraw and depth-fighting for the same visual result).
    //
    // The sprig is oriented with the petiole along +v so it lines up with the
    // card's growth axis (makeLeafGeometry spans v along the branch/up axis),
    // i.e. the leaflets fan out sideways exactly as they would on a real twig.
    //
    // Use on a material as:
    //   mat.map = tex;  mat.alphaTest = 0.4f;  mat.side = Side::Double;
    namespace detail {
    inline std::shared_ptr<DataTexture> makeLeafClusterTile(
            unsigned int size,
            unsigned int seed,
            const std::array<float, 3>& baseColor,
            LeafShape shape,
            int leafletsPerTwig) {

        math::Rng rng(seed);
        auto u01 = [](math::Rng& r) { return r.nextFloat(); };

        constexpr float PI = 3.14159265358979f;

        struct Twig {
            float bx, by;// base (uv)
            float dx, dy;// unit axis
            float length;
            float curve; // lateral bow, uv units at the tip
        };
        struct Leaflet {
            float bx, by;   // base on its twig (uv)
            float dx, dy;   // unit axis, petiole → tip
            float length;   // uv units
            float halfWidth;// uv units at the widest point
            float tint;     // brightness multiplier
            float hue;      // <0 yellower (new growth) .. >0 cooler/darker
        };

        // Species blade proportions. `lenScale` is deliberately small: a leaflet
        // must be SHORTER than the gap between successive leaflets on the same
        // side of a twig, or neighbouring blades merge into one solid lens and
        // the sprig reads as a single fern frond instead of a spray of leaves.
        // halfWidth = length * widthRatio, so widthRatio 0.35 gives a 1 : 0.7
        // blade — leaf-shaped. Much above that and the leaflets render as peas.
        float lenScale = 1.f, widthRatio = 0.35f;
        switch (shape) {
            case LeafShape::Lobed: lenScale = 1.12f; widthRatio = 0.40f; break;
            case LeafShape::Serrate: lenScale = 0.88f; widthRatio = 0.37f; break;
            case LeafShape::Lanceolate: lenScale = 1.05f; widthRatio = 0.13f; break;
            case LeafShape::Ovate: break;
        }

        // The card is a BRANCHLET, not a single sprig: a short stem near the
        // bottom that forks into a fan of twigs. One narrow sprig up the middle
        // would leave most of the tile empty (a thin card = a sparse canopy);
        // fanning several twigs fills the tile while keeping every individual
        // leaf small — which is the whole point.
        // WHAT VARIES BETWEEN SEEDS HAS TO BE THE SHAPE, NOT THE DETAIL.
        //
        // With the fan pinned at 4 twigs over a fixed 1.45 rad and only the
        // leaflet angles jittered, two seeds produce the same branchlet with
        // different freckles: side by side in an atlas the cells are
        // indistinguishable, and a canopy built from them repeats exactly as
        // hard as one built from a single tile. Twig COUNT, fan WIDTH, the
        // whole-sprig TILT and where the fan is rooted are what make one card
        // read as a different piece of twig from the next.
        const int twigCount = 3 + static_cast<int>(u01(rng) * 3.f);// 3..5
        const float fanWidth = 1.05f + 0.85f * u01(rng);           // radians, tip to tip
        const float fanTilt = (u01(rng) - 0.5f) * 0.55f;           // whole sprig leans
        const float stemTop = 0.10f + 0.07f * u01(rng);
        std::vector<Twig> twigs;
        twigs.reserve(static_cast<size_t>(twigCount));
        // A willow's shoots do not fan, they hang side by side: long strands,
        // rooted across the tile and nearly parallel.
        const bool strands = shape == LeafShape::Lanceolate;
        for (int i = 0; i < twigCount; ++i) {
            const float f = (twigCount == 1) ? 0.5f
                                             : static_cast<float>(i) / static_cast<float>(twigCount - 1);
            if (strands) {
                const float spread = (u01(rng) - 0.5f) * 0.22f;
                Twig tw;
                tw.bx = 0.16f + 0.68f * f + (u01(rng) - 0.5f) * 0.08f;
                tw.by = 0.01f + 0.05f * u01(rng);
                tw.dx = std::sin(spread);
                tw.dy = std::cos(spread);
                tw.length = 0.66f + 0.28f * u01(rng);
                tw.curve = (u01(rng) - 0.5f) * 0.10f;
                twigs.push_back(tw);
                continue;
            }
            const float spread = (f - 0.5f) * fanWidth + fanTilt +
                                 (u01(rng) - 0.5f) * 0.28f;// radians off +v
            Twig tw;
            tw.bx = 0.5f + (f - 0.5f) * 0.05f;
            tw.by = stemTop;
            tw.dx = std::sin(spread);
            tw.dy = std::cos(spread);
            // Ragged lengths: a fan of equal-length twigs gives the card a
            // manicured circular outline, and a canopy of those reads as topiary.
            tw.length = (0.52f + 0.40f * u01(rng)) * (1.f - 0.12f * std::abs(f - 0.5f) * 2.f);
            tw.curve = (u01(rng) - 0.5f) * 0.18f;
            // Keep the twig and its leaflets on the tile: one that runs off it
            // is cut along the card's straight edge, and the canopy shows it.
            constexpr float lo = 0.09f, hi = 0.91f;
            if (tw.dx > 1e-3f) tw.length = std::min(tw.length, (hi - tw.bx) / tw.dx);
            if (tw.dx < -1e-3f) tw.length = std::min(tw.length, (lo - tw.bx) / tw.dx);
            if (tw.dy > 1e-3f) tw.length = std::min(tw.length, (0.89f - tw.by) / tw.dy);
            twigs.push_back(tw);
        }

        const int perTwig = std::max(3, leafletsPerTwig) * (strands ? 2 : 1);
        std::vector<Leaflet> leaflets;
        leaflets.reserve(static_cast<size_t>(twigCount) * (static_cast<size_t>(perTwig) + 1));

        // Point on a twig at parameter t (0 base .. 1 tip), including its bow.
        auto twigPoint = [](const Twig& tw, float t, float& ox, float& oy) {
            const float px = -tw.dy, py = tw.dx;// left normal
            const float bow = tw.curve * std::sin(t * PI);
            ox = tw.bx + tw.dx * tw.length * t + px * bow;
            oy = tw.by + tw.dy * tw.length * t + py * bow;
        };

        for (const auto& tw : twigs) {
            for (int i = 0; i < perTwig; ++i) {
                const float t = (static_cast<float>(i) + 0.6f) / static_cast<float>(perTwig);
                Leaflet lf;
                twigPoint(tw, t, lf.bx, lf.by);
                // Alternate sides; angle up-and-out from the twig. The angle
                // opens toward the base (older, more spread leaflets).
                const float side = (i & 1) ? 1.f : -1.f;
                const float a = strands ? 0.42f + (u01(rng) - 0.5f) * 0.30f
                                        : (0.78f + 0.30f * (1.f - t)) + (u01(rng) - 0.5f) * 0.26f;
                const float ca = std::cos(a), sa = std::sin(a);
                // Rotate the twig axis by ±a to get the leaflet axis.
                lf.dx = tw.dx * ca - side * tw.dy * sa;
                lf.dy = tw.dy * ca + side * tw.dx * sa;
                // Largest around the lower-middle of the twig, shrinking to the tip.
                const float prof = 0.55f + 0.45f * detail::lobe(t * 1.10f, 0.6f);
                lf.length = 0.150f * lenScale * prof * (0.80f + 0.40f * u01(rng));
                lf.halfWidth = lf.length * widthRatio * (0.88f + 0.24f * u01(rng));
                lf.tint = 0.84f + 0.32f * u01(rng);
                // New growth at the twig tips runs yellower; shaded basal
                // leaflets run cooler and darker. This within-card hue spread is
                // what stops a canopy reading as one flat sheet of the same green.
                lf.hue = (0.55f - t) * 1.3f + (u01(rng) - 0.5f) * 0.5f;
                leaflets.push_back(lf);
            }
            {// terminal leaflet, on the twig axis
                Leaflet lf;
                twigPoint(tw, 1.f, lf.bx, lf.by);
                lf.dx = tw.dx;
                lf.dy = tw.dy;
                lf.length = 0.13f * lenScale * (0.9f + 0.2f * u01(rng));
                lf.halfWidth = lf.length * widthRatio;
                lf.tint = 1.00f + 0.16f * u01(rng);
                lf.hue = -0.6f;
                leaflets.push_back(lf);
            }
        }

        CutoutCanvas canvas(size);

        // Woody structure first, so the leaflets paint over it: the stem plus
        // every twig. Bare twig visible through the canopy gaps is a strong
        // realism cue; a card of pure leaves with no wood in it reads as moss
        // draped over the branches.
        constexpr std::array<float, 3> wood{0.25f, 0.18f, 0.11f};
        if (!strands) canvas.stroke(0.5f, 0.f, twigs[0].bx, stemTop, 0.014f, 0.011f, wood);
        const float twigWidth = strands ? 0.006f : 0.010f;
        for (const auto& tw : twigs) {
            float px0 = tw.bx, py0 = tw.by;
            constexpr int steps = 6;
            for (int s = 1; s <= steps; ++s) {
                const float t = static_cast<float>(s) / static_cast<float>(steps);
                float px1, py1;
                twigPoint(tw, t, px1, py1);
                canvas.stroke(px0, py0, px1, py1, twigWidth * (1.f - 0.8f * (t - 1.f / steps)),
                              twigWidth * (1.f - 0.8f * t), wood);
                px0 = px1;
                py0 = py1;
            }
        }

        const float aa = canvas.margin();
        for (const auto& lf : leaflets) {
            // Hue: negative = new growth (yellow-green), positive = older shade
            // leaf (deeper, bluer).
            std::array<float, 3> base{};
            for (size_t k = 0; k < 3; ++k) base[k] = baseColor[k] * lf.tint;
            if (lf.hue < 0.f) {
                base[0] += -lf.hue * 0.070f;
                base[1] += -lf.hue * 0.055f;
                base[2] -= -lf.hue * 0.012f;
            } else {
                base[0] -= lf.hue * 0.035f;
                base[1] -= lf.hue * 0.025f;
                base[2] += lf.hue * 0.018f;
            }

            const float tx = lf.bx + lf.dx * lf.length, ty = lf.by + lf.dy * lf.length;
            const float pad = lf.halfWidth + aa;
            canvas.paint(std::min(lf.bx, tx) - pad, std::min(lf.by, ty) - pad,
                         std::max(lf.bx, tx) + pad, std::max(lf.by, ty) + pad,
                         [&](float u, float v, std::array<float, 3>& c) {
                const float ddx = u - lf.bx, ddy = v - lf.by;
                const float along = ddx * lf.dx + ddy * lf.dy;
                if (along < 0.f || along > lf.length) return 0.f;
                const float s = along / lf.length;
                const float hw = lf.halfWidth * bladeProfile(shape, s);
                const float ap = std::abs(-ddx * lf.dy + ddy * lf.dx);
                if (hw <= 0.f || ap > hw + aa) return 0.f;

                // Blade shading: darker toward the margin and the petiole, a
                // lighter midrib, and faint lateral veins angled to the tip.
                const float edge = ap / std::max(hw, 1e-4f);
                float shade = (1.f - 0.20f * edge * edge) * (0.86f + 0.14f * s);
                const float midrib = std::exp(-(ap * ap) / (0.00004f + hw * hw * 0.006f));
                const float lateral = 0.5f + 0.5f * std::sin((s * 26.f) + ap * 40.f);
                shade *= (0.94f + 0.06f * lateral);
                c = {base[0] * shade + midrib * 0.045f,
                     base[1] * shade + midrib * 0.050f,
                     base[2] * shade + midrib * 0.025f};
                return std::clamp((hw - ap) / aa + 0.5f, 0.f, 1.f);
            });
        }

        return canvas.finish();
    }
    }// namespace detail

    // `variants` is the atlas grid side — see detail::tileVariants. It must
    // match TreeParams::leafAtlasCells, which defaults to the same 2.
    inline std::shared_ptr<DataTexture> makeLeafClusterTexture(
            unsigned int size = 256,
            unsigned int seed = 1337,
            const std::array<float, 3>& baseColor = {0.26f, 0.45f, 0.14f},
            LeafShape shape = LeafShape::Ovate,
            int leafletsPerTwig = 8,
            int variants = 2) {
        return detail::tileVariants(size, seed, variants,
                [&](unsigned int s, unsigned int sd) {
                    return detail::makeLeafClusterTile(s, sd, baseColor, shape, leafletsPerTwig);
                });
    }

    // ── Single leaves ────────────────────────────────────────────────────
    //
    // For LeafStyle::Blade, where every leaf is its own small mesh: each cell is
    // one leaf, filling it from the stalk (low v) to the tip. The outline of most
    // leaves is the blade's geometry, so their cells are opaque to the edge; a
    // lobed leaf has its outline in the alpha.
    namespace detail {
    inline std::shared_ptr<DataTexture> makeBladeTile(unsigned int size, unsigned int seed,
                                                      const std::array<float, 3>& baseColor, LeafShape shape) {
        math::Rng rng(seed);
        CutoutCanvas canvas(size);
        const bool lobed = shape == LeafShape::Lobed;
        const float tint = 0.82f + 0.36f * rng.nextFloat(), hue = rng.nextFloat(-0.5f, 0.5f);
        const float veins = 11.f + 4.f * rng.nextFloat(), bend = 0.05f * rng.nextFloat(-1.f, 1.f);
        canvas.paint(0.f, 0.f, 1.f, 1.f, [&](float u, float v, std::array<float, 3>& c) {
            const float axis = 0.5f + bend * std::sin(3.14159265f * v), across = u - axis, d = std::abs(across);
            // Side veins leave the midrib upward; a paler line each, the blade
            // between them slightly raised and darker toward the margin.
            const float phase = (v - 0.75f * d) * veins;
            const float vein = std::exp(-std::pow((phase - std::round(phase)) / 0.10f, 2.f)) * std::clamp(1.2f - 2.f * d, 0.f, 1.f);
            const float midrib = std::exp(-std::pow(d / 0.014f, 2.f));
            const float mottle = tileNoise(u * 9.f, v * 9.f, 9, 9, seed) - 0.5f;
            const float shade = tint * (0.92f + 0.16f * mottle - 0.35f * d * d + 0.06f * vein);
            c = {baseColor[0] * shade + 0.030f * hue + 0.085f * midrib + 0.018f * vein,
                 baseColor[1] * shade + 0.018f * hue + 0.085f * midrib + 0.018f * vein,
                 baseColor[2] * shade - 0.010f * hue + 0.045f * midrib + 0.008f * vein};
            if (!lobed) return 1.f;
            const float s = (v - 0.04f) / 0.94f;
            if (s < 0.f) return d < 0.012f ? 1.f : 0.f;// the stalk
            if (s > 1.f) return 0.f;
            return std::clamp((0.36f * bladeProfile(shape, s) - d) / canvas.margin() + 0.5f, 0.f, 1.f);
        });
        return canvas.finish();
    }
    }// namespace detail

    // `variants` is the atlas grid side and must match TreeParams::leafAtlasCells.
    inline std::shared_ptr<DataTexture> makeBladeTexture(
            unsigned int size = 128,
            unsigned int seed = 1337,
            const std::array<float, 3>& baseColor = {0.26f, 0.38f, 0.14f},
            LeafShape shape = LeafShape::Serrate,
            int variants = 4) {
        return detail::tileVariants(size, seed, variants,
                [&](unsigned int s, unsigned int sd) { return detail::makeBladeTile(s, sd, baseColor, shape); });
    }

    // ── Leaf tufts ───────────────────────────────────────────────────────
    //
    // For LeafStyle::Tuft: one short shoot up the cell with its leaves
    // alternating off it, each turned its own way. The leaves are small in the
    // cell and stand apart; a handful fanned from one point melt, a few metres
    // off, into the outline of a single lobed leaf.
    namespace detail {
    inline std::shared_ptr<DataTexture> makeTuftTile(unsigned int size, unsigned int seed,
                                                     const std::array<float, 3>& baseColor, LeafShape shape) {
        math::Rng rng(seed);
        CutoutCanvas canvas(size);
        const int leaves = 7 + static_cast<int>(rng.nextFloat() * 2.99f);
        const float ratio = shape == LeafShape::Lanceolate ? 0.14f : shape == LeafShape::Serrate ? 0.42f : 0.36f;
        const float bow = rng.nextFloat(-0.10f, 0.10f);
        auto shootU = [&](float t) { return 0.5f + bow * std::sin(2.6f * t); };
        for (int i = 0; i < 6; ++i) {
            const float t0 = static_cast<float>(i) / 6.f, t1 = static_cast<float>(i + 1) / 6.f;
            canvas.stroke(shootU(t0), 0.80f * t0, shootU(t1), 0.80f * t1, 0.0065f - 0.003f * t0, 0.0065f - 0.003f * t1, {0.23f, 0.17f, 0.10f});
        }
        for (int i = 0; i < leaves; ++i) {
            const float t = (static_cast<float>(i) + rng.nextFloat(0.1f, 0.9f)) / static_cast<float>(leaves);
            const float lean = (i == leaves - 1 ? 0.2f : (i & 1) ? 1.f : -1.f) * rng.nextFloat(0.45f, 1.25f);
            const float dx = std::sin(lean), dy = std::cos(lean);
            const float stalk = rng.nextFloat(0.05f, 0.10f), length = rng.nextFloat(0.26f, 0.35f);
            const float turned = rng.nextFloat(0.45f, 1.f);// seen from the side, narrower
            const float half = length * ratio * turned, tint = rng.nextFloat(0.70f, 1.22f), hue = rng.nextFloat(-0.4f, 0.4f);
            const float fx = shootU(t), fy = 0.80f * t;
            const float bx = fx + dx * stalk, by = std::min(fy + dy * stalk, 0.97f - dy * length);
            canvas.stroke(fx, fy, bx, by, 0.005f, 0.004f, {baseColor[0] * 0.8f, baseColor[1] * 0.7f, baseColor[2] * 0.7f});
            const float tx = bx + dx * length, ty = by + dy * length, pad = half + 0.02f;
            canvas.paint(std::min(bx, tx) - pad, std::min(by, ty) - pad, std::max(bx, tx) + pad, std::max(by, ty) + pad,
                         [&](float u, float v, std::array<float, 3>& c) {
                const float along = (u - bx) * dx + (v - by) * dy, across = -(u - bx) * dy + (v - by) * dx;
                const float s = along / length;
                if (s < 0.f || s > 1.f) return 0.f;
                const float hw = half * bladeProfile(shape, s), d = std::abs(across);
                if (d > hw + canvas.margin()) return 0.f;
                const float midrib = std::exp(-std::pow(across / 0.004f, 2.f));
                const float shade = tint * (0.80f + 0.25f * s + (across > 0.f ? 0.07f : -0.07f));// two halves, two lights
                c = {baseColor[0] * shade + 0.03f * hue + 0.05f * midrib, baseColor[1] * shade + 0.02f * hue + 0.05f * midrib,
                     baseColor[2] * shade - 0.01f * hue + 0.02f * midrib};
                return std::clamp((hw - d) / canvas.margin() + 0.5f, 0.f, 1.f);
            });
        }
        return canvas.finish();
    }
    }// namespace detail

    // `variants` is the atlas grid side and must match TreeParams::leafAtlasCells.
    inline std::shared_ptr<DataTexture> makeTuftTexture(
            unsigned int size = 256,
            unsigned int seed = 1337,
            const std::array<float, 3>& baseColor = {0.34f, 0.44f, 0.16f},
            LeafShape shape = LeafShape::Serrate,
            int variants = 4) {
        return detail::tileVariants(size, seed, variants,
                [&](unsigned int s, unsigned int sd) { return detail::makeTuftTile(s, sd, baseColor, shape); });
    }

    // ── Needle spray alpha cutout (conifers) ─────────────────────────────
    //
    // One card is a BRANCHLET, as it is for the broadleaves: an axis up the
    // tile (v, the branch direction) with side shoots angling forward off both
    // sides, shorter toward the tip, and every shoot clad in its own short
    // needles. Drawn instead as one axis with needles as long as the card is
    // wide, a half-metre card has 15 cm needles, and the tree reads as a stack
    // of palm fronds however the branches are arranged.
    //
    // The outline is a flat triangle, widest near the base. TreeGenerator folds
    // the card along the axis (LeafStyle::Frond), so u = 0.5 is the fold.
    namespace detail {
    inline std::shared_ptr<DataTexture> makeNeedleFrondTile(
            unsigned int size,
            unsigned int seed,
            const std::array<float, 3>& baseColor) {

        math::Rng rng(seed);
        auto u01 = [](math::Rng& r) { return r.nextFloat(); };
        CutoutCanvas canvas(size);

        constexpr std::array<float, 3> wood{0.30f, 0.20f, 0.12f};
        const float bow = (u01(rng) - 0.5f) * 0.05f;
        const float width = 0.46f + 0.08f * u01(rng);
        const float rake = 0.80f + 0.18f * u01(rng);// side shoots off the axis
        auto axisU = [&](float t) { return 0.5f + bow * std::sin(t * 3.14159265f); };

        // Needles down both sides of one shoot, root to tip. The tip is this
        // year's growth: shorter needles, a lighter and yellower green.
        auto clothe = [&](float bx, float by, float dx, float dy, float length, float bend, float tint) {
            const int n = std::max(3, static_cast<int>(length / 0.0095f));
            for (int i = 0; i <= n; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(n);
                const float b = bend * t * t;
                const float px = bx + dx * length * t - dy * b, py = by + dy * length * t + dx * b;
                for (const float side : {-1.f, 1.f}) {
                    const float a = (0.95f - 0.45f * t) * (0.85f + 0.3f * u01(rng)) * side;
                    const float ca = std::cos(a), sa = std::sin(a);
                    const float nx = dx * ca - dy * sa, ny = dx * sa + dy * ca;
                    const float l = 0.044f * (1.f - 0.30f * t) * (0.75f + 0.5f * u01(rng));
                    const float shade = tint * (0.74f + 0.46f * u01(rng));
                    const float young = t * t * 0.045f;
                    canvas.stroke(px, py, px + nx * l, py + ny * l, 0.0036f, 0.0016f,
                                  {baseColor[0] * shade + young, baseColor[1] * shade + young * 1.1f,
                                   baseColor[2] * shade});
                }
            }
        };

        constexpr int pairs = 12;
        for (int i = 0; i < pairs; ++i) {
            for (const float side : {-1.f, 1.f}) {
                const float t = (static_cast<float>(i) + 0.25f + 0.5f * u01(rng)) / static_cast<float>(pairs);
                const float by = 0.02f + 0.90f * t;
                const float a = rake * (0.88f + 0.24f * u01(rng)) * side;
                // The shoots at the very base are old and half bare, so the
                // widest pair sits a little way up.
                const float profile = std::pow(1.f - t, 0.80f) * std::min(1.f, 0.62f + t * 3.2f);
                const float length = std::max(0.05f, width * profile * (0.80f + 0.35f * u01(rng)));
                const float dx = std::sin(a), dy = std::cos(a);
                const float tint = 0.80f + 0.34f * u01(rng);
                canvas.stroke(axisU(t), by, axisU(t) + dx * length, by + dy * length, 0.0035f, 0.0012f, wood);
                clothe(axisU(t), by, dx, dy, length, side * 0.03f * u01(rng), tint);
            }
        }
        for (int i = 0; i < 8; ++i) {
            const float t0 = static_cast<float>(i) / 8.f, t1 = static_cast<float>(i + 1) / 8.f;
            canvas.stroke(axisU(t0), 0.94f * t0, axisU(t1), 0.94f * t1,
                          0.0075f * (1.f - 0.75f * t0), 0.0075f * (1.f - 0.75f * t1), wood);
        }
        clothe(axisU(0.f), 0.01f, 0.f, 1.f, 0.95f, 0.f, 1.f);

        return canvas.finish();
    }
    }// namespace detail

    // `variants` as in makeLeafClusterTexture — must match
    // TreeParams::leafAtlasCells.
    inline std::shared_ptr<DataTexture> makeNeedleFrondTexture(
            unsigned int size = 256,
            unsigned int seed = 1337,
            const std::array<float, 3>& baseColor = {0.11f, 0.29f, 0.10f},
            int variants = 2) {
        return detail::tileVariants(size, seed, variants,
                [&](unsigned int s, unsigned int sd) {
                    return detail::makeNeedleFrondTile(s, sd, baseColor);
                });
    }

    // ── Needle brushes ───────────────────────────────────────────────────
    //
    // For a pine (TreeParams::sprayWidth about a half): each cell is one shoot,
    // a thin stem with long needles off it all the way up, every one leaning
    // forward. They stand round the stem, so most are seen foreshortened and
    // the brush is dense along its middle and ragged at its sides. That is also
    // what keeps it a stroke, not a leaf, once the mips have averaged it.
    namespace detail {
    inline std::shared_ptr<DataTexture> makeNeedleBrushTile(unsigned int size, unsigned int seed,
                                                            const std::array<float, 3>& baseColor) {
        math::Rng rng(seed);
        CutoutCanvas canvas(size);
        constexpr float width = 0.42f;// the card's width over its length
        canvas.stroke(0.5f, 0.f, 0.5f, 0.74f, 0.020f, 0.010f, {baseColor[0] * 0.9f, baseColor[1] * 0.55f, baseColor[2] * 0.5f});
        constexpr int needles = 54;
        for (int i = 0; i < needles; ++i) {
            const float root = 0.72f * (static_cast<float>(i) + rng.nextFloat()) / static_cast<float>(needles);
            const float lean = rng.nextFloat(0.18f, 0.62f), reach = rng.nextFloat(0.26f, 0.37f);
            const float across = reach * std::sin(lean) * std::sin(rng.nextFloat(0.f, 6.2831853f)) / width;
            const float ahead = std::min(reach * std::cos(lean), 0.99f - root), bow = rng.nextFloat(-0.15f, 0.35f);
            const float tint = rng.nextFloat(0.62f, 1.28f), dry = rng.nextFloat() < 0.05f ? 1.f : 0.f;
            constexpr int steps = 3;
            for (int s = 0; s < steps; ++s) {
                const float t0 = static_cast<float>(s) / steps, t1 = static_cast<float>(s + 1) / steps;
                auto u = [&](float t) { return 0.5f + across * t * (1.f + bow * (1.f - t)); };
                const float shade = tint * (0.70f + 0.45f * t0);
                canvas.stroke(u(t0), root + ahead * t0, u(t1), root + ahead * t1,
                              0.0125f * (1.f - 0.5f * t0), 0.0125f * (1.f - 0.5f * t1),
                              {baseColor[0] * shade + 0.22f * dry, baseColor[1] * shade + 0.07f * dry, baseColor[2] * shade});
            }
        }
        return canvas.finish();
    }
    }// namespace detail

    inline std::shared_ptr<DataTexture> makeNeedleBrushTexture(
            unsigned int size = 256,
            unsigned int seed = 1337,
            const std::array<float, 3>& baseColor = {0.26f, 0.32f, 0.20f},
            int variants = 4) {
        return detail::tileVariants(size, seed, variants,
                [&](unsigned int s, unsigned int sd) { return detail::makeNeedleBrushTile(s, sd, baseColor); });
    }

    // ── Bark albedo + normal map (tiling) ────────────────────────────────
    //
    // Returns {albedo, normal}, one tile standing for kBarkTileWidth x
    // kBarkTileHeight metres (v runs up the trunk). Both tile seamlessly; set
    // the same `repeat` on each (kBarkRepeatU, kBarkRepeatV).
    inline std::pair<std::shared_ptr<DataTexture>, std::shared_ptr<DataTexture>>
    makeBarkTextures(unsigned int size = 256,
                     unsigned int seed = 1337,
                     const std::array<float, 3>& baseColor = {0.34f, 0.24f, 0.16f},
                     BarkStyle style = BarkStyle::Furrowed) {

        auto albedo = DataTexture::create(4, size, size);
        auto normal = DataTexture::create(4, size, size);
        auto& ca = albedo->image().data<unsigned char>();

        const auto S = static_cast<float>(size);
        const size_t texels = static_cast<size_t>(size) * size;

        // Every style fills a height field (0 = bottom of a crack, 1 = top of a
        // ridge) and a tint (a plate's own lightness). The normal map comes
        // from the same heights as the colour.
        std::vector<float> height(texels), tint(texels, 1.f), scar(texels, 0.f);

        auto grain = [&](float u, float v) {
            return 0.6f * detail::tileNoise(u * 24.f, v * 24.f, 24, 24, seed + 11u) +
                   0.4f * detail::tileNoise(u * 60.f, v * 60.f, 60, 60, seed + 29u);
        };

        for (unsigned int y = 0; y < size; ++y) {
            for (unsigned int x = 0; x < size; ++x) {
                const float u = (static_cast<float>(x) + 0.5f) / S, v = (static_cast<float>(y) + 0.5f) / S;
                const size_t i = static_cast<size_t>(y) * size + x;
                switch (style) {
                    case BarkStyle::Plated: {
                        // Small thin scales, taller than wide, each with its own
                        // lightness, split by narrow cracks: spruce and pine.
                        const float wu = u + 0.045f * (detail::tileNoise(u * 14.f, v * 14.f, 14, 14, seed + 3u) - 0.5f);
                        const float wv = v + 0.070f * (detail::tileNoise(u * 14.f, v * 14.f, 14, 14, seed + 5u) - 0.5f);
                        float plate = 0.5f;
                        const float crack = detail::tileCracks(wu * 14.f, wv * 15.f, 14, 15, seed + 17u, plate);
                        // Cracks open and close along their length.
                        const float open = 1.6f + 5.f * detail::tileNoise(u * 6.f, v * 8.f, 6, 8, seed + 21u);
                        const float edge = detail::smooth(std::clamp(crack * open, 0.f, 1.f));
                        height[i] = 0.30f + edge * (0.18f + 0.22f * plate) + 0.34f * grain(u, v);
                        tint[i] = 0.90f + 0.20f * detail::tileNoise(u * 4.f, v * 6.f, 4, 6, seed + 23u);
                        break;
                    }
                    case BarkStyle::Papery: {
                        // Nearly flat, with faint bands round the trunk where
                        // the paper peels.
                        const float band = detail::tileNoise(u * 2.f, v * 22.f, 2, 22, seed + 7u);
                        height[i] = 0.55f + band * 0.25f + grain(u, v) * 0.20f;
                        tint[i] = 0.90f + 0.10f * detail::tileNoise(u * 3.f, v * 6.f, 3, 6, seed + 9u);
                        break;
                    }
                    case BarkStyle::Furrowed:
                    default: {
                        // Long ridges that run together and part again, broken
                        // across by short cracks: oak and most old broadleaves.
                        const float wu = u + 0.10f * (detail::tileNoise(u * 3.f, v * 5.f, 3, 5, seed + 3u) - 0.5f) +
                                         0.04f * (detail::tileNoise(u * 9.f, v * 14.f, 9, 14, seed + 5u) - 0.5f);
                        auto ridged = [&](int nu, int nv, unsigned int s0) {
                            const float n = detail::tileNoise(wu * static_cast<float>(nu), v * static_cast<float>(nv),
                                                              nu, nv, s0);
                            return std::clamp(std::abs(2.f * n - 1.f) * 2.6f, 0.f, 1.f);
                        };
                        const float ridge = detail::smooth(ridged(8, 3, seed)) *
                                            (0.45f + 0.55f * detail::smooth(ridged(15, 7, seed + 13u)));
                        float plate = 0.5f;
                        const float crack = detail::tileCracks(wu * 9.f, v * 9.f, 9, 9, seed + 17u, plate);
                        const float broken = detail::smooth(std::clamp(crack * 6.f, 0.f, 1.f));
                        height[i] = 0.12f + ridge * (0.50f + 0.14f * broken) + 0.30f * grain(u, v);
                        tint[i] = 0.92f + 0.16f * detail::tileNoise(u * 4.f, v * 4.f, 4, 4, seed + 23u);
                        break;
                    }
                }
            }
        }

        // Birch: lenticels, short dark dashes lying round the trunk, and a few
        // ragged black scars where a twig was shed. Placed one by one, because
        // dashes drawn on a grid of rows read as a punched tape.
        if (style == BarkStyle::Papery) {
            math::Rng rng(seed ? seed : 1u);
            auto blot = [&](float cu, float cv, float halfU, float halfV, float strength, float ragged) {
                const int rx = static_cast<int>(halfU * S * 1.4f) + 2, ry = static_cast<int>(halfV * S * 1.4f) + 2;
                const int cx = static_cast<int>(cu * S), cy = static_cast<int>(cv * S);
                for (int dy = -ry; dy <= ry; ++dy) {
                    for (int dx = -rx; dx <= rx; ++dx) {
                        const int px = detail::wrapCell(cx + dx, static_cast<int>(size));
                        const int py = detail::wrapCell(cy + dy, static_cast<int>(size));
                        const float u = static_cast<float>(px) / S, v = static_cast<float>(py) / S;
                        const float rough = ragged * (detail::tileNoise(u * 26.f, v * 40.f, 26, 40, seed + 31u) - 0.5f);
                        const float du = (static_cast<float>(dx) / S) / halfU, dv = (static_cast<float>(dy) / S) / halfV;
                        const float d = std::sqrt(du * du + dv * dv) + rough;
                        const float a = strength * std::clamp((1.f - d) * 2.5f, 0.f, 1.f);
                        auto& dst = scar[static_cast<size_t>(py) * size + static_cast<size_t>(px)];
                        dst = std::max(dst, a);
                    }
                }
            };
            for (int i = 0; i < 110; ++i) {
                const float w = rng.nextFloat();
                blot(rng.nextFloat(), rng.nextFloat(), 0.012f + 0.075f * w * w,
                     0.0030f + 0.0028f * rng.nextFloat(), 0.45f + 0.5f * rng.nextFloat(), 0.5f);
            }
            for (int i = 0; i < 3; ++i) {
                blot(rng.nextFloat(), rng.nextFloat(), 0.05f + 0.06f * rng.nextFloat(),
                     0.018f + 0.022f * rng.nextFloat(), 0.95f, 1.3f);
            }
        }

        for (size_t i = 0; i < texels; ++i) {
            const float h = std::clamp(height[i], 0.f, 1.f);
            // Cracks sit in shade and ridges weather toward grey. Papery bark
            // barely varies with height: its character is the scars.
            const bool papery = style == BarkStyle::Papery;
            const float t = (papery ? 0.84f + 0.16f * h : 0.30f + 0.85f * h) * tint[i];
            std::array<float, 3> c{baseColor[0] * t, baseColor[1] * t, baseColor[2] * t};
            const float grey = (c[0] + c[1] + c[2]) / 3.f;
            const float weathered = papery ? 0.f : h * 0.35f;
            constexpr std::array<float, 3> scarColour{0.13f, 0.11f, 0.10f};
            for (size_t k = 0; k < 3; ++k) {
                c[k] += (grey - c[k]) * weathered;
                c[k] += (scarColour[k] - c[k]) * scar[i];
                ca[i * 4 + k] = detail::toByte(c[k]);
            }
            ca[i * 4 + 3] = 255;
            height[i] = h - 0.35f * scar[i];
        }

        const auto heightAt = [&](float u, float v) {
            const auto x = static_cast<size_t>(u * S) % size, y = static_cast<size_t>(v * S) % size;
            return height[y * size + x];
        };
        texgen::writeNormalFromHeight(normal, size, style == BarkStyle::Papery ? 0.8f : 2.2f, heightAt, true);
        texgen::finishTexture(albedo, true, true, 8);
        texgen::finishTexture(normal, false, true, 8);

        return {albedo, normal};
    }

    // ── Wildflower alpha cutout ──────────────────────────────────────────
    //
    // A single bloom (petals + centre disc) on a short green stem, on a
    // transparent background. Use on a card material with alphaTest. The petal
    // colour is chosen from a small palette by `seed`, so passing different
    // seeds yields different-coloured flowers.
    inline std::shared_ptr<DataTexture> makeFlowerTexture(
            unsigned int size = 128,
            unsigned int seed = 1337) {

        auto tex = DataTexture::create(4, size, size);
        auto& px = tex->image().data<unsigned char>();// zero → transparent

        static const std::array<std::array<float, 3>, 5> palette = {{
                {0.96f, 0.96f, 0.94f},// white
                {0.97f, 0.85f, 0.25f},// yellow
                {0.93f, 0.42f, 0.62f},// pink
                {0.62f, 0.42f, 0.88f},// violet
                {0.88f, 0.30f, 0.26f},// red
        }};
        const auto& petal = palette[seed % palette.size()];
        const std::array<float, 3> centre = {0.98f, 0.80f, 0.20f};
        const std::array<float, 3> stem = {0.20f, 0.40f, 0.13f};

        const auto S = static_cast<float>(size);
        const float cx = 0.5f, cy = 0.64f;// bloom centre in uv space (v up)
        const float bloomR = 0.30f;
        const int nPetals = 6;
        const float centreR = 0.085f;
        const float stemHalf = 0.022f;

        std::vector<float> rgb(static_cast<size_t>(size) * size * 3, 0.f);
        std::vector<float> alpha(static_cast<size_t>(size) * size, 0.f);
        std::vector<char> filled(static_cast<size_t>(size) * size, 0);

        for (unsigned int y = 0; y < size; ++y) {
            for (unsigned int x = 0; x < size; ++x) {
                const float u = (static_cast<float>(x) + 0.5f) / S;
                const float v = (static_cast<float>(y) + 0.5f) / S;// 0 at base, 1 at top
                float r = 0.f, g = 0.f, b = 0.f, a = 0.f;

                // Stem.
                if (v < 0.6f && std::abs(u - 0.5f) < stemHalf) {
                    r = stem[0]; g = stem[1]; b = stem[2]; a = 1.f;
                }
                // Petals: rose-curve radius gives a flower outline.
                const float dx = u - cx, dy = v - cy;
                const float rr = std::sqrt(dx * dx + dy * dy);
                const float theta = std::atan2(dy, dx);
                const float petalEdge = bloomR * (0.55f + 0.45f * std::cos(static_cast<float>(nPetals) * theta));
                if (rr < petalEdge) {
                    const float shade = 0.8f + 0.2f * (1.f - rr / std::max(petalEdge, 1e-3f));
                    r = petal[0] * shade; g = petal[1] * shade; b = petal[2] * shade; a = 1.f;
                }
                if (rr < centreR) {
                    r = centre[0]; g = centre[1]; b = centre[2]; a = 1.f;
                }

                const auto pi = static_cast<size_t>(y) * size + x;
                if (a <= 0.f) continue;
                rgb[pi * 3 + 0] = r;
                rgb[pi * 3 + 1] = g;
                rgb[pi * 3 + 2] = b;
                alpha[pi] = a;
                filled[pi] = 1;
            }
        }

        // Petals are small and bright against a transparent BLACK background;
        // without dilation the mip chain drags that black into every bloom and
        // a meadow of white flowers turns to grey specks with distance.
        detail::dilateRGB(rgb, filled, size, 5);

        for (size_t pi = 0; pi < alpha.size(); ++pi) {
            px[pi * 4 + 0] = detail::toByte(rgb[pi * 3 + 0]);
            px[pi * 4 + 1] = detail::toByte(rgb[pi * 3 + 1]);
            px[pi * 4 + 2] = detail::toByte(rgb[pi * 3 + 2]);
            px[pi * 4 + 3] = detail::toByte(alpha[pi]);
        }

        texgen::finishTexture(tex, true, false);
        return tex;
    }

}// namespace threepp::vegetation

#endif// THREEPP_EXTRAS_VEGETATION_TREETEXTURES_HPP
