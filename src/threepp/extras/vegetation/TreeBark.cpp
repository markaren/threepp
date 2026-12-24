// The bark TreeGenerator's trunks wear when no scan is given: a height field for
// each BarkStyle, and the colour and the normals that follow from it.

#include "threepp/extras/vegetation/BarkRelief.hpp"
#include "threepp/extras/vegetation/TreeTextures.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

using namespace threepp;
using namespace threepp::vegetation;
using namespace threepp::vegetation::detail;

namespace {

    float mix(float a, float b, float t) { return a + (b - a) * t; }

    // 0 below a, 1 above b.
    float ramp(float a, float b, float x) { return smooth(std::clamp((x - a) / (b - a), 0.f, 1.f)); }

    // Noise of several octaves over the tile, nu x nv cells at the first; 0..1.
    float layers(float u, float v, int nu, int nv, unsigned int seed, int octaves, float gain = 0.5f) {
        float sum = 0.f, amp = 1.f, norm = 0.f;
        for (int o = 0; o < octaves; ++o, nu *= 2, nv *= 2, amp *= gain) {
            sum += amp * tileNoise(u * static_cast<float>(nu), v * static_cast<float>(nv), nu, nv, seed + 101u * static_cast<unsigned int>(o));
            norm += amp;
        }
        return sum / norm;
    }

    // The same, folded: sharp crests with rounded hollows between them.
    float crags(float u, float v, int nu, int nv, unsigned int seed, int octaves, float gain = 0.5f) {
        float sum = 0.f, amp = 1.f, norm = 0.f;
        for (int o = 0; o < octaves; ++o, nu *= 2, nv *= 2, amp *= gain) {
            sum += amp * (1.f - std::abs(2.f * tileNoise(u * static_cast<float>(nu), v * static_cast<float>(nv), nu, nv, seed + 101u * static_cast<unsigned int>(o)) - 1.f));
            norm += amp;
        }
        return sum / norm;
    }

    struct Cell {
        float edge;       // to the nearest border, in cells
        float own, second;// random numbers of its own
        float x, y;       // from its middle, in cells
    };

    // The cell a point is in, of nu x nv round the tile. Every column of cells is
    // shifted by itself, so they do not all end at one height.
    Cell cellAt(float u, float v, int nu, int nv, unsigned int seed) {
        const float x = u * static_cast<float>(nu), y = v * static_cast<float>(nv);
        const int xi = static_cast<int>(std::floor(x)), yi = static_cast<int>(std::floor(y));
        std::array<std::array<float, 2>, 20> middles;
        size_t n = 0, nearest = 0;
        float least = 1e9f;
        Cell c{};
        for (int dx = -2; dx <= 2; ++dx) {
            const int cx = wrapCell(xi + dx, nu);
            const float shift = hash2(cx, 0, seed + 4u);
            for (int dy = -2; dy <= 1; ++dy) {
                const int cy = wrapCell(yi + dy, nv);
                const float ox = static_cast<float>(xi + dx) + 0.08f + 0.84f * hash2(cx, cy, seed) - x;
                const float oy = static_cast<float>(yi + dy) + shift + 0.08f + 0.84f * hash2(cx, cy, seed + 1u) - y;
                const float d = ox * ox + oy * oy;
                if (d < least) {
                    least = d;
                    nearest = n;
                    c.own = hash2(cx, cy, seed + 2u);
                    c.second = hash2(cx, cy, seed + 3u);
                }
                middles[n++] = {ox, oy};
            }
        }
        const auto [ax, ay] = middles[nearest];
        c.x = -ax;
        c.y = -ay;
        // The border with a neighbour is half way between the two middles.
        c.edge = 1e9f;
        for (size_t i = 0; i < n; ++i) {
            if (i == nearest) continue;
            const auto [bx, by] = middles[i];
            const float lx = bx - ax, ly = by - ay;
            c.edge = std::min(c.edge, 0.5f * (bx * bx + by * by - least) / std::max(std::sqrt(lx * lx + ly * ly), 1e-4f));
        }
        return c;
    }

    struct Texel {
        float height = 0.f;               // 0 at the bottom of a crack, 1 at the top of a ridge
        float light = 1.f;                // of the colour
        std::array<float, 3> tint{1.f, 1.f, 1.f};
    };

    // Oak, willow, most old broadleaves: long ridges that run together and part
    // again round deep furrows, and are cracked across.
    Texel furrowed(float u, float v, unsigned int seed) {
        // Ragged at every size, or the furrows are drawn lines.
        const float wu = u + 0.060f * (layers(u, v, 4, 3, seed + 3u, 2) - 0.5f) + 0.045f * (layers(u, v, 15, 13, seed + 5u, 4, 0.62f) - 0.5f);
        const float wv = v + 0.090f * (layers(u, v, 7, 4, seed + 7u, 4, 0.6f) - 0.5f);
        const Cell ridge = cellAt(wu, wv, 9, 4, seed + 17u);
        const float width = 0.17f + 0.26f * layers(u, v, 5, 5, seed + 19u, 2);
        const float side = ramp(0.f, 1.f, 0.10f + 0.90f * ridge.edge / width);// steep, with a floor

        // Short cracks across the ridges, bent and broken off.
        const float cross = crags(wu, wv + 0.05f * ridge.own, 9, 26, seed + 23u, 2, 0.35f);
        const float crack = ramp(0.80f, 0.95f, cross) * ramp(0.42f, 0.62f, layers(u, v, 9, 12, seed + 31u, 3)) * side;

        // The grain runs up the trunk; the surface is rough and pitted.
        const float grain = crags(wu, wv, 34, 8, seed + 37u, 3, 0.6f);
        const float rough = layers(u, v, 44, 40, seed + 41u, 4, 0.72f);
        Texel t;
        t.height = side * (0.56f + 0.10f * ridge.own) + (0.10f + 0.22f * side) * (grain - 0.5f) + (0.16f + 0.22f * side) * (rough - 0.5f) - 0.20f * crack;
        t.light = mix(0.50f, 0.90f + 0.12f * ridge.own, side) + 0.55f * (rough - 0.5f) + 0.25f * (grain - 0.5f) + 0.22f * (layers(u, v, 5, 5, seed + 45u, 3) - 0.5f);
        // Grey where the weather gets at it and brown in the furrows, with a thin
        // film of algae here and lichen there.
        const float top = side * (1.f - crack);
        const float algae = ramp(0.46f, 0.80f, layers(u, v, 3, 3, seed + 43u, 5, 0.66f) + 0.25f * (rough - 0.5f));
        const float lichen = ramp(0.60f, 0.70f, layers(u, v, 9, 11, seed + 47u, 5, 0.70f)) * ramp(0.4f, 0.9f, top);
        t.tint = {mix(1.08f, 1.f, top) * mix(1.f, 0.90f, algae) * mix(1.f, 1.24f, lichen),
                  mix(0.97f, 1.f, top) * mix(1.f, 0.99f, algae) * mix(1.f, 1.32f, lichen),
                  mix(0.86f, 1.f, top) * mix(1.f, 0.76f, algae) * mix(1.f, 1.34f, lichen)};
        return t;
    }

    // Spruce and pine: thin flakes lying over each other, loose at the lower edge,
    // with shallow cracks up the trunk between groups of them.
    Texel plated(float u, float v, unsigned int seed) {
        const float wu = u + 0.050f * (layers(u, v, 9, 7, seed + 3u, 5, 0.66f) - 0.5f);
        const float wv = v + 0.060f * (layers(u, v, 9, 7, seed + 7u, 5, 0.66f) - 0.5f);
        const Cell plate = cellAt(wu, wv, 11, 6, seed + 17u);
        const float crack = ramp(0.16f, 0.f, plate.edge) * ramp(0.36f, 0.62f, layers(u, v, 7, 7, seed + 19u, 3));

        // Each flake is a slab, tipped so that its lower edge stands off.
        const Cell large = cellAt(wu, wv, 19, 22, seed + 23u), small = cellAt(wu + 0.31f, wv + 0.17f, 37, 46, seed + 29u);
        const float slab = 0.60f * large.own - 0.34f * large.y, chip = 0.60f * small.own - 0.34f * small.y;
        const float rough = layers(u, v, 52, 56, seed + 31u, 4, 0.72f);

        Texel t;
        t.height = 0.24f + 0.24f * slab + 0.20f * chip + 0.30f * (rough - 0.5f) + 0.05f * plate.own - 0.22f * crack;
        t.light = 0.90f + 0.10f * large.own + 0.08f * small.own + 0.50f * (rough - 0.5f) + 0.16f * (layers(u, v, 3, 3, seed + 37u, 4) - 0.5f) - 0.10f * crack;
        // Where a flake has just fallen the bark is redder; where one is old, grey.
        const float fresh = ramp(0.84f, 0.94f, small.second) * ramp(0.45f, 0.62f, layers(u, v, 6, 6, seed + 41u, 2));
        const float old = ramp(0.45f, 0.95f, large.second);
        t.tint = {1.f + 0.13f * fresh - 0.05f * old, 1.f - 0.01f * fresh, 1.f - 0.10f * fresh + 0.06f * old};
        return t;
    }

    // Birch: paper that peels in bands round the trunk, with lenticels in it, and
    // rough black bark where a limb was shed or the paper has split.
    struct Papery {
        struct Pore {
            float u, v, half, thick, dark;
        };
        struct Scar {
            float u, v, halfU, halfV, brow;
        };
        std::vector<Pore> pores;
        std::vector<Scar> scars;
        std::array<std::vector<int>, 32> rows;// the pores near each band of the tile
        unsigned int seed;

        explicit Papery(unsigned int seed): seed(seed) {
            math::Rng rng(seed ? seed : 1u);
            // One by one: dashes drawn on a grid of rows read as a punched tape.
            for (int i = 0; i < 170; ++i) {
                const float w = rng.nextFloat();
                pores.push_back({rng.nextFloat(), rng.nextFloat(), 0.010f + 0.085f * w * w * w, 0.0022f + 0.0022f * rng.nextFloat(), 0.45f + 0.55f * rng.nextFloat()});
            }
            for (int i = 0; i < 4; ++i) {
                const float size = i == 0 ? 1.f : 0.25f + 0.45f * rng.nextFloat();
                scars.push_back({rng.nextFloat(), (static_cast<float>(i) + 0.6f * rng.nextFloat()) / 4.f, 0.165f * size, 0.062f * size, rng.nextFloat(0.2f, 0.6f)});
            }
            for (size_t i = 0; i < pores.size(); ++i) {
                const int at = static_cast<int>(pores[i].v * 32.f);
                for (int d = -1; d <= 1; ++d) rows[static_cast<size_t>(wrapCell(at + d, 32))].push_back(static_cast<int>(i));
            }
        }

        static float apart(float a, float b) {
            const float d = a - b;
            return d - std::round(d);
        }

        [[nodiscard]] Texel at(float u, float v) const {
            const float wv = v + 0.012f * (layers(u, v, 3, 5, seed + 3u, 3) - 0.5f);
            const float fine = layers(u + 0.01f * (wv - v), v, 40, 90, seed + 5u, 4, 0.75f);
            // The bands: sheets a few centimetres high, each with a torn upper edge.
            const float torn = wv * 17.f + 1.6f * (layers(u, v, 4, 6, seed + 7u, 4, 0.6f) - 0.5f);
            const float in = torn - std::floor(torn);
            const float sheet = hash2(wrapCell(static_cast<int>(std::floor(torn)), 17), 0, seed + 9u);
            const float peels = ramp(0.50f, 0.66f, layers(u, v, 5, 17, seed + 11u, 3));
            const float lip = peels * std::exp(-in * 16.f), shadow = peels * std::exp(-(1.f - in) * 22.f);
            const float bent = wv + 0.020f * (layers(u, v, 7, 9, seed + 17u, 3) - 0.5f);
            const float streak = layers(u, bent, 5, 44, seed + 13u, 4, 0.7f);// along the bands

            Texel t;
            t.height = 0.60f + 0.12f * (streak - 0.5f) + 0.12f * lip - 0.05f * shadow + 0.07f * (fine - 0.5f);
            t.light = 1.08f + 0.12f * (streak - 0.5f) + 0.05f * (sheet - 0.5f) + 0.07f * (fine - 0.5f) + 0.05f * lip - 0.30f * shadow;
            // Cream and pink where a sheet has come away, grey where it is old.
            const float under = ramp(0.55f, 0.75f, layers(u, wv, 2, 8, seed + 15u, 4, 0.6f));
            const float dirt = ramp(0.52f, 0.80f, layers(u, v, 4, 4, seed + 19u, 4, 0.6f));
            t.light *= 1.f - 0.16f * dirt;
            t.tint = {1.f, 1.f - 0.050f * under, 1.f - 0.110f * under - 0.03f * dirt};

            float dark = 0.f;
            for (const int i : rows[static_cast<size_t>(std::min(static_cast<int>(v * 32.f), 31))]) {
                const Pore& p = pores[static_cast<size_t>(i)];
                const float du = std::abs(apart(u, p.u)) / p.half;
                if (du > 1.3f) continue;
                const float ragged = 0.55f + 0.9f * tileNoise(u * 90.f, p.v * 64.f, 90, 64, seed + 21u);
                const float dv = std::abs(apart(wv, p.v)) / (p.thick * ragged * std::sqrt(std::max(1.f - du * du, 0.04f)));
                const float slit = ramp(1.5f, 0.6f, dv) * ramp(1.15f, 0.85f, du);
                dark = std::max(dark, slit * p.dark);
                t.height += 0.07f * std::exp(-(dv - 1.7f) * (dv - 1.7f)) * ramp(1.2f, 0.8f, du);// its raised lips
            }

            // How far into the black bark a point is: round a scar, and thinning out
            // to both sides of it.
            const float ragged = layers(u, v, 9, 17, seed + 23u, 5, 0.70f) - 0.5f;
            float black = -9.f;
            for (const auto& s : scars) {
                const float du = std::abs(apart(u, s.u) / s.halfU), dv = apart(v, s.v) / s.halfV + s.brow * du * du;
                if (du > 2.4f || std::abs(dv) > 5.f) continue;
                black = std::max(black, 1.f - std::sqrt(du * du * 0.55f + dv * dv * (1.f + 1.4f * du)));
            }
            const float rugged = ramp(0.f, 0.22f, black + 3.4f * ragged - 0.1f);
            if (rugged > 0.f) {
                // Corky, split up and down and flaking.
                const float cork = crags(u + 0.03f * ragged, v + 0.03f * ragged, 24, 26, seed + 27u, 4, 0.66f);
                const float worn = ramp(0.45f, 0.75f, layers(u, v, 22, 40, seed + 33u, 4, 0.68f));
                t.height = mix(t.height, 0.12f + 0.62f * cork + 0.16f * worn, rugged);
                t.light = mix(t.light, 0.13f + 0.24f * cork * cork + 0.42f * worn * cork, rugged);
                t.tint = {t.tint[0], mix(t.tint[1], 0.96f, rugged), mix(t.tint[2], 0.84f, rugged)};
            }
            const float pore = dark * (1.f - rugged);
            t.height -= 0.12f * pore;
            t.light = mix(t.light, 0.30f, pore);
            t.tint[1] = mix(t.tint[1], 0.90f, pore);
            t.tint[2] = mix(t.tint[2], 0.80f, pore);
            return t;
        }
    };

    // The mean of a field over a square round every texel; the tile wraps.
    std::vector<float> blurred(const std::vector<float>& in, int S, int radius) {
        std::vector<float> a(in.size()), b(in.size());
        const float share = 1.f / static_cast<float>(2 * radius + 1);
        const auto pass = [&](const std::vector<float>& from, std::vector<float>& to) {// along x, and turned over
            ThreadPool::shared().parallelFor(0, S, [&](int y) {
                const float* row = from.data() + static_cast<size_t>(y) * static_cast<size_t>(S);
                float sum = 0.f;
                for (int d = -radius; d <= radius; ++d) sum += row[wrapCell(d, S)];
                for (int x = 0; x < S; ++x) {
                    to[static_cast<size_t>(x) * static_cast<size_t>(S) + static_cast<size_t>(y)] = sum * share;
                    sum += row[wrapCell(x + radius + 1, S)] - row[wrapCell(x - radius, S)];
                }
            });
        };
        pass(in, a);
        pass(a, b);
        return b;
    }

}// namespace

std::pair<std::shared_ptr<DataTexture>, std::shared_ptr<DataTexture>>
vegetation::makeBarkTextures(unsigned int size, unsigned int seed, const std::array<float, 3>& baseColor, BarkStyle style) {

    auto albedo = DataTexture::create(4, size, size);
    auto normal = DataTexture::create(4, size, size);
    const int S = static_cast<int>(size);
    const size_t texels = static_cast<size_t>(size) * size;
    const bool papery = style == BarkStyle::Papery;

    std::vector<Texel> bark(texels);
    std::vector<float> height(texels);
    const Papery paper(seed);
    ThreadPool::shared().parallelFor(0, S, [&](int y) {
        for (int x = 0; x < S; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(S), v = (static_cast<float>(y) + 0.5f) / static_cast<float>(S);
            const size_t i = static_cast<size_t>(y) * size + static_cast<size_t>(x);
            bark[i] = papery ? paper.at(u, v) : style == BarkStyle::Plated ? plated(u, v, seed) : furrowed(u, v, seed);
            height[i] = bark[i].height;
        }
    });

    // What lies deeper than its surroundings is in their shade, near and wide.
    const auto close = blurred(height, S, std::max(1, S / 170)), wide = blurred(height, S, std::max(2, S / 40));
    std::vector<std::array<float, 3>> colour(texels);
    std::array<double, 3> mean{};
    for (size_t i = 0; i < texels; ++i) {
        const float hollow = (height[i] - close[i]) * (papery ? 0.9f : 2.2f) + (height[i] - wide[i]) * (papery ? 0.3f : 1.35f);
        const float light = std::max(bark[i].light * std::clamp(1.f + hollow, papery ? 0.75f : 0.24f, papery ? 1.10f : 1.45f), 0.02f);
        for (size_t k = 0; k < 3; ++k) {
            colour[i][k] = baseColor[k] * light * bark[i].tint[k];
            mean[k] += colour[i][k] / static_cast<double>(texels);
        }
    }
    // baseColor is the bark's in the open: with its cracks the tile is darker. A
    // birch's is that of its paper.
    std::array<float, 3> gain{1.f, 1.f, 1.f};
    for (size_t k = 0; k < 3 && !papery; ++k) gain[k] = mean[k] > 1e-4 ? static_cast<float>(0.85 * baseColor[k] / mean[k]) : 1.f;
    auto& out = albedo->image().data<unsigned char>();
    for (size_t i = 0; i < texels; ++i) {
        for (size_t k = 0; k < 3; ++k) out[i * 4 + k] = toByte(colour[i][k] * gain[k]);
        out[i * 4 + 3] = 255;
    }

    // As steep on a fine tile as on a coarse one.
    const float relief = (papery ? 2.2f : 4.2f) * static_cast<float>(size) / 512.f;
    texgen::writeNormalFromHeight(normal, size, relief, [&](float u, float v) {
        const auto x = static_cast<size_t>(u * static_cast<float>(size) + 0.5f) % size, y = static_cast<size_t>(v * static_cast<float>(size) + 0.5f) % size;
        return height[y * size + x];
    }, true);
    texgen::finishTexture(albedo, true, true, 8);
    texgen::finishTexture(normal, false, true, 8);
    return {albedo, normal};
}

// ---- as relief --------------------------------------------------------------------------------------------------------------

namespace {

    // A number to a key, 0 until it is given one. Room for `most` keys; flat, as there are millions of look-ups.
    class Known {

    public:
        explicit Known(size_t most) {
            size_t size = 64;
            while (size < 2 * most) size *= 2;
            keys_.assign(size, ~0ull);
            values_.assign(size, 0u);
        }

        unsigned int& of(std::uint64_t key) {
            size_t i = static_cast<size_t>((key ^ key >> 29) * 0x9e3779b97f4a7c15ull >> 20) & (keys_.size() - 1);
            while (keys_[i] != key && keys_[i] != ~0ull) i = (i + 1) & (keys_.size() - 1);
            if (keys_[i] != key && ++used_ > keys_.size() / 2) {
                grow();
                return of(key);
            }
            keys_[i] = key;
            return values_[i];
        }
        [[nodiscard]] unsigned int find(std::uint64_t key) const {
            size_t i = static_cast<size_t>((key ^ key >> 29) * 0x9e3779b97f4a7c15ull >> 20) & (keys_.size() - 1);
            while (keys_[i] != key && keys_[i] != ~0ull) i = (i + 1) & (keys_.size() - 1);
            return keys_[i] == key ? values_[i] : 0u;
        }

    private:
        std::vector<std::uint64_t> keys_;
        std::vector<unsigned int> values_;
        size_t used_ = 0;

        void grow() {
            const auto keys = std::move(keys_);
            const auto values = std::move(values_);
            keys_.assign(2 * keys.size(), ~0ull);
            values_.assign(2 * keys.size(), 0u);
            used_ = 0;
            for (size_t i = 0; i < keys.size(); ++i) {
                if (keys[i] != ~0ull) of(keys[i]) = values[i];
            }
        }
    };

}// namespace

BarkRelief::BarkRelief(unsigned int seed, BarkStyle style, float cell)
    : nu_(256), nv_(512), depth_(style == BarkStyle::Papery ? 0.006f : style == BarkStyle::Plated ? 0.012f : 0.034f), height_(static_cast<size_t>(nu_) * nv_) {

    const Papery paper(seed);
    ThreadPool::shared().parallelFor(0, nv_, [&](int y) {
        for (int x = 0; x < nu_; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(nu_), v = (static_cast<float>(y) + 0.5f) / static_cast<float>(nv_);
            height_[static_cast<size_t>(y) * nu_ + x] = (style == BarkStyle::Papery ? paper.at(u, v) : style == BarkStyle::Plated ? plated(u, v, seed) : furrowed(u, v, seed)).height;
        }
    });
    // Two passes of a box each way, half a cell to a side: what a mesh of such cells can hold.
    const auto pass = [&](int along, int across, bool turned, int radius) {
        std::vector<float> line(static_cast<size_t>(along));
        for (int j = 0; j < across; ++j) {
            const auto at = [&](int i) -> float& { return turned ? height_[static_cast<size_t>(i) * nu_ + j] : height_[static_cast<size_t>(j) * nu_ + i]; };
            for (int i = 0; i < along; ++i) {
                float sum = 0.f;
                for (int d = -radius; d <= radius; ++d) sum += at(wrapCell(i + d, along));
                line[static_cast<size_t>(i)] = sum / static_cast<float>(2 * radius + 1);
            }
            for (int i = 0; i < along; ++i) at(i) = line[static_cast<size_t>(i)];
        }
    };
    const int ru = std::clamp(static_cast<int>(std::lround(0.4f * cell / kBarkTileWidth * static_cast<float>(nu_))), 0, 24), rv = std::clamp(static_cast<int>(std::lround(0.4f * cell / kBarkTileHeight * static_cast<float>(nv_))), 0, 24);
    for (int k = 0; k < 2; ++k) {
        if (ru > 0) pass(nu_, nv_, false, ru);
        if (rv > 0) pass(nv_, nu_, true, rv);
    }
    // In metres about its mean. The scale leaves out the hundredth at either end.
    std::vector<float> sorted = height_;
    std::sort(sorted.begin(), sorted.end());
    const float low = sorted[sorted.size() / 100], high = sorted[sorted.size() - 1 - sorted.size() / 100];
    double mean = 0.;
    for (const float h : height_) mean += static_cast<double>(h) / static_cast<double>(height_.size());
    for (float& h : height_) h = depth_ * (std::clamp(h, low, high) - static_cast<float>(mean)) / std::max(high - low, 1e-4f);
}

float BarkRelief::at(float u, float v) const {

    const float x = (u - std::floor(u)) * static_cast<float>(nu_) - 0.5f, y = (v - std::floor(v)) * static_cast<float>(nv_) - 0.5f;
    const int i = static_cast<int>(std::floor(x)), j = static_cast<int>(std::floor(y));
    const float a = x - static_cast<float>(i), b = y - static_cast<float>(j);
    const auto h = [&](int p, int q) { return height_[static_cast<size_t>(wrapCell(j + q, nv_)) * nu_ + static_cast<size_t>(wrapCell(i + p, nu_))]; };
    return mix(mix(h(0, 0), h(1, 0), a), mix(h(0, 1), h(1, 1), a), b);
}

std::shared_ptr<BufferGeometry> BarkRelief::carve(const BufferGeometry& wood, float cell, float top, const Vector2& repeat, const std::function<float(const Vector3&)>& share) const {

    struct Point {
        Vector3 at, normal;
        std::array<float, 3> color;
        Vector2 uv;
    };
    std::vector<Point> points;
    const auto* position = wood.getAttribute<float>("position");
    const auto* normal = wood.getAttribute<float>("normal");
    const auto* color = wood.hasAttribute("color") ? wood.getAttribute<float>("color") : nullptr;
    const auto* uv = wood.getAttribute<float>("uv");
    for (int i = 0; i < position->count(); ++i) {
        points.push_back({{position->getX(i), position->getY(i), position->getZ(i)}, {normal->getX(i), normal->getY(i), normal->getZ(i)},
                          color ? std::array<float, 3>{color->getX(i), color->getY(i), color->getZ(i)} : std::array<float, 3>{1.f, 1.f, 1.f}, {uv->getX(i), uv->getY(i)}});
    }
    const auto& given = wood.getIndex()->array();
    std::vector<unsigned int> index(given.begin(), given.end());

    // The vertices at one place, on either side of a seam of the maps, share its number. A twentieth of a millimetre apart is one
    // place; 21 bits each way are a hundred metres.
    const auto placeOf = [](const Vector3& p) {
        const auto cellOf = [](float x) { return static_cast<std::uint64_t>(std::llround(x * 20000.) + (1LL << 20)) & 0x1fffffu; };
        return cellOf(p.x) << 42 | cellOf(p.y) << 21 | cellOf(p.z);
    };
    std::vector<unsigned int> place;
    {
        Known places(points.size());
        unsigned int count = 0;
        for (const Point& p : points) {
            unsigned int& known = places.of(placeOf(p.at));
            if (known == 0u) known = ++count;
            place.push_back(known);
        }
    }
    unsigned int placeCount = 0;
    for (const unsigned int k : place) placeCount = std::max(placeCount, k);

    const auto tooLong = [&](unsigned int a, unsigned int b) {
        const Vector3 &p = points[a].at, &q = points[b].at;
        const float length = (p - q).lengthSq();
        if (length <= cell * cell) return false;
        const float over = std::max({0.f, std::min(p.y, q.y) - top, -0.04f - std::max(p.y, q.y)}), bare = share ? ramp(0.10f, 0.f, share((p + q) * 0.5f)) : 0.f;
        const float most = cell * (1.f + 30.f * over + 60.f * bare);
        return length > most * most;
    };
    const auto edge = [&](unsigned int a, unsigned int b) {
        const std::uint64_t i = place[a], j = place[b];
        return i < j ? i << 32 | j : j << 32 | i;
    };
    // While an edge is longer than the cell there it is halved, in every triangle only together with the longest one: a narrow
    // triangle grows shorter by that and never narrower. Both sides of an edge are told by its places, so no gap opens.
    for (int round = 0; round < 60; ++round) {
        const size_t before = points.size(), corners = index.size();
        Known cuts(corners);
        std::vector<unsigned char> longest(corners / 3);
        bool any = false;
        for (size_t t = 0; t < corners; t += 3) {
            std::array<std::pair<float, std::uint64_t>, 3> edges;
            for (size_t k = 0; k < 3; ++k) {
                const unsigned int i = index[t + k], j = index[t + (k + 1) % 3];
                edges[k] = {(points[i].at - points[j].at).lengthSq(), edge(i, j)};
            }
            const size_t k = static_cast<size_t>(std::max_element(edges.begin(), edges.end()) - edges.begin());
            longest[t / 3] = static_cast<unsigned char>(k);
            if (tooLong(index[t + k], index[t + (k + 1) % 3])) {
                cuts.of(edges[k].second) = 1u;
                any = true;
            }
        }
        if (!any) break;
        for (bool more = true; more;) {
            more = false;
            for (size_t t = 0; t < corners; t += 3) {
                const size_t k = longest[t / 3];
                unsigned int& own = cuts.of(edge(index[t + k], index[t + (k + 1) % 3]));
                if (own != 0u) continue;
                if (cuts.find(edge(index[t + (k + 1) % 3], index[t + (k + 2) % 3])) != 0u || cuts.find(edge(index[t + (k + 2) % 3], index[t + k])) != 0u) {
                    own = 1u;
                    more = true;
                }
            }
        }
        // From here on the cut edges know the number of their middle's place, and its vertices are made, one to a side of a seam.
        Known halves(corners);
        const auto half = [&](unsigned int a, unsigned int b) -> unsigned int {
            if (cuts.find(edge(a, b)) == 0u) return 0u;
            if (a > b) std::swap(a, b);
            unsigned int& known = halves.of(static_cast<std::uint64_t>(a) << 32 | b);
            if (known == 0u) {
                known = static_cast<unsigned int>(points.size());// never 0: the wood's own come first
                Point p = points[a], q = points[b];
                if (place[a] > place[b]) std::swap(p, q);// the same sum on both sides
                Point m;
                // Half way along the arc that the two normals say the surface is between them: a round trunk stays round.
                m.at = (p.at + q.at) * 0.5f;
                const Vector3 onP = m.at - p.normal * (m.at - p.at).dot(p.normal), onQ = m.at - q.normal * (m.at - q.at).dot(q.normal);
                m.at = m.at * 0.5f + (onP + onQ) * 0.25f;
                m.normal = p.normal + q.normal;
                if (m.normal.lengthSq() < 1e-8f) m.normal = p.normal;
                m.normal.normalize();
                for (size_t k = 0; k < 3; ++k) m.color[k] = 0.5f * (p.color[k] + q.color[k]);
                m.uv.set(0.5f * (p.uv.x + q.uv.x), 0.5f * (p.uv.y + q.uv.y));
                points.push_back(m);
                unsigned int& number = cuts.of(edge(a, b));
                if (number == 1u) number = ++placeCount + 1u;
                place.push_back(number - 1u);
            }
            return known;
        };
        std::vector<unsigned int> next;
        next.reserve(2 * corners);
        const auto put = [&](unsigned int a, unsigned int b, unsigned int c) { next.insert(next.end(), {a, b, c}); };
        for (size_t t = 0; t < corners; t += 3) {
            const size_t k = longest[t / 3];
            const unsigned int a = index[t + k], b = index[t + (k + 1) % 3], c = index[t + (k + 2) % 3];
            const unsigned int ab = half(a, b), bc = half(b, c), ca = half(c, a);
            if (ab == 0u) {
                put(a, b, c);
                continue;
            }
            // First from the middle of the longest edge to the corner across.
            if (bc != 0u) {
                put(ab, b, bc);
                put(ab, bc, c);
            } else {
                put(ab, b, c);
            }
            if (ca != 0u) {
                put(a, ab, ca);
                put(ab, c, ca);
            } else {
                put(a, ab, c);
            }
        }
        index.swap(next);
        if (points.size() == before) break;
    }

    // Out and in, less and less toward the top.
    std::vector<bool> moved(points.size(), false);
    for (size_t i = 0; i < points.size(); ++i) {
        Point& p = points[i];
        const float much = ramp(top, top - std::min(0.7f, 0.4f * top), p.at.y) * (share ? std::clamp(share(p.at), 0.f, 1.f) : 1.f);
        if (much <= 0.f) continue;
        p.at += p.normal * (much * at(p.uv.x * repeat.x, p.uv.y * repeat.y));
        moved[i] = true;
    }

    // The normals of the new surface, one to a place: along a seam two vertices share it.
    std::vector<Vector3> facing(placeCount + 1u);
    for (size_t t = 0; t + 2 < index.size(); t += 3) {
        const Vector3 &a = points[index[t]].at, &b = points[index[t + 1]].at, &c = points[index[t + 2]].at;
        const Vector3 n = Vector3().crossVectors(b - a, c - a);
        for (int k = 0; k < 3; ++k) {
            facing[place[index[t + static_cast<size_t>(k)]]] += n;
        }
    }
    std::vector<float> outP, outN, outC, outT;
    for (size_t i = 0; i < points.size(); ++i) {
        Point& p = points[i];
        if (moved[i]) {
            if (Vector3 n = facing[place[i]]; n.lengthSq() > 1e-24f) {
                n.normalize();
                if (n.dot(p.normal) > 0.f) p.normal = n;// a fold keeps what it had
            }
        }
        outP.insert(outP.end(), {p.at.x, p.at.y, p.at.z});
        outN.insert(outN.end(), {p.normal.x, p.normal.y, p.normal.z});
        outC.insert(outC.end(), {p.color[0], p.color[1], p.color[2]});
        outT.insert(outT.end(), {p.uv.x, p.uv.y});
    }
    auto out = BufferGeometry::create();
    out->setIndex(index);
    out->setAttribute("position", FloatBufferAttribute::create(outP, 3));
    out->setAttribute("normal", FloatBufferAttribute::create(outN, 3));
    out->setAttribute("color", FloatBufferAttribute::create(outC, 3));
    out->setAttribute("uv", FloatBufferAttribute::create(outT, 2));
    out->computeBoundingBox();
    out->computeBoundingSphere();
    return out;
}
