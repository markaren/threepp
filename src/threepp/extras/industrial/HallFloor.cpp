#include "HallFloor.hpp"

#include "SolidBuilder.hpp"

#include "threepp/extras/core/NoiseUtils.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>

using namespace threepp;
using namespace threepp::industrial;
using namespace threepp::industrial::build;

namespace {

    float ramp(float a, float b, float x) {

        const float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }

    unsigned char srgb(float linear) {

        const float c = std::clamp(linear, 0.f, 1.f);
        return noise::toByte(c <= 0.0031308f ? 12.92f * c : 1.055f * std::pow(c, 1.f / 2.4f) - 0.055f);
    }

    // The edges of a run of cells: the given lines, and more between them so that none is over `most`.
    std::vector<float> divided(std::vector<float> lines, float most) {

        std::sort(lines.begin(), lines.end());
        std::vector<float> out;
        for (const float line : lines) {
            if (out.empty()) {
                out.push_back(line);
                continue;
            }
            const float from = out.back(), gap = line - from;
            if (gap < 1e-4f) continue;
            const int pieces = std::max(1, static_cast<int>(std::ceil(gap / most - 1e-3f)));
            for (int k = 1; k < pieces; ++k) out.push_back(from + gap * static_cast<float>(k) / static_cast<float>(pieces));
            out.push_back(line);
        }
        return out;
    }

    // What one square of concrete looks like, sampled with u and v in 0..1 over `size` metres.
    struct Concrete {
        unsigned int seed = 1;
        float size = 6.f;
        bool cut = true;

        struct Texel {
            float albedo = 0.f, roughness = 0.f, height = 0.f;
            float warmth = 0.f;
        };

        // The rings a power trowel leaves: overlapping discs, one or two to a cell of a lattice.
        [[nodiscard]] float trowel(float u, float v) const {

            const int cells = std::max(2, static_cast<int>(size / 0.9f));
            const float x = u * static_cast<float>(cells), y = v * static_cast<float>(cells);
            const int cx = static_cast<int>(std::floor(x)), cy = static_cast<int>(std::floor(y));
            float sum = 0.f, weight = 1e-3f;
            for (int j = cy - 1; j <= cy + 1; ++j) {
                for (int i = cx - 1; i <= cx + 1; ++i) {
                    const int a = (i % cells + cells) % cells, b = (j % cells + cells) % cells;
                    const float px = static_cast<float>(i) + noise::hash2(a, b, seed + 11), py = static_cast<float>(j) + noise::hash2(a, b, seed + 12);
                    const float r = std::hypot(x - px, y - py);
                    const float w = 1.f - ramp(0.55f, 1.f, r);
                    const float pitch = 34.f + 16.f * noise::hash2(a, b, seed + 13);
                    sum += w * std::cos(r * pitch + 6.28f * noise::hash2(a, b, seed + 14));
                    weight += w;
                }
            }
            return sum / weight;
        }

        [[nodiscard]] Texel at(float u, float v) const {

            const auto cloud = [&](float metres, unsigned int k, int octaves) {
                const int period = std::max(1, static_cast<int>(std::lround(size / metres)));
                return noise::fbm(u * static_cast<float>(period), v * static_cast<float>(period), period, seed + k * 977u, octaves);
            };
            const float patches = cloud(1.6f, 1, 4) - 0.5f, mottle = cloud(0.22f, 2, 4) - 0.5f;
            const float grain = cloud(0.018f, 3, 2) - 0.5f;
            const float rings = trowel(u, v);
            const float stain = ramp(0.6f, 0.74f, cloud(0.75f, 4, 5));
            const float polish = cloud(0.9f, 5, 3);

            Texel t;
            t.albedo = 0.33f * (1.f + 0.42f * patches + 0.3f * mottle + 0.24f * grain + 0.022f * rings);
            t.warmth = 0.5f + 0.9f * patches;
            t.roughness = 0.5f - 0.3f * (polish - 0.5f) + 0.22f * mottle + 0.12f * grain + 0.02f * rings;
            t.albedo *= 1.f - 0.15f * stain;
            t.roughness -= 0.07f * stain;
            // Specks of sand and stone at the surface.
            const float speck = noise::valueNoise(u * size * 170.f, v * size * 170.f, static_cast<int>(size * 170.f), seed + 91u);
            t.albedo *= 1.f - 0.3f * ramp(0.9f, 0.99f, speck);
            t.height = 0.25f * mottle + 0.12f * grain;

            if (cut) {
                // Metres from the nearest edge; two slabs share a cut, half each.
                const float edge = std::min({u, v, 1.f - u, 1.f - v}) * size;
                const float along = std::min(u, 1.f - u) < std::min(v, 1.f - v) ? v : u;
                const float chipped = noise::fbm(along * 128.f, 0.37f, 128, seed + 57u, 3);
                const float half = 0.0028f + 0.007f * ramp(0.66f, 0.8f, chipped);
                const float groove = 1.f - ramp(half * 0.75f, half * 1.25f + 0.0015f, edge);
                const float rubbed = 1.f - ramp(0.f, 0.05f, edge);
                t.albedo *= (1.f - 0.12f * rubbed) * (1.f - 0.86f * groove);
                t.roughness += 0.12f * rubbed + 0.3f * groove;
                t.height -= 1.4f * groove;
            }
            t.roughness = std::clamp(t.roughness, 0.2f, 0.95f);
            return t;
        }
    };

    struct Baked {
        std::shared_ptr<Texture> colour, normal, roughness, paint, paintRoughness;
    };

    Baked bake(const Concrete& concrete, int dim, bool repeat, const Color* paint) {

        const auto n = static_cast<std::size_t>(dim);
        std::vector<Concrete::Texel> texels(n * n);
        ThreadPool::shared().parallelFor(0, dim, [&](int j) {
            for (int i = 0; i < dim; ++i) {
                texels[static_cast<std::size_t>(j) * n + static_cast<std::size_t>(i)] =
                        concrete.at((static_cast<float>(i) + 0.5f) / static_cast<float>(dim), (static_cast<float>(j) + 0.5f) / static_cast<float>(dim));
            }
        });

        std::vector<unsigned char> colour(n * n * 4, 255), normal(n * n * 4, 255), rough(n * n * 4, 255);
        std::vector<unsigned char> painted(paint ? n * n * 4 : 0, 255), paintedRough(paint ? n * n * 4 : 0, 255);
        ThreadPool::shared().parallelFor(0, dim, [&](int j) {
            const auto near = [&](int i, int k) {
                if (repeat) return (k + dim) % dim * dim + (i + dim) % dim;
                return std::clamp(k, 0, dim - 1) * dim + std::clamp(i, 0, dim - 1);
            };
            for (int i = 0; i < dim; ++i) {
                const std::size_t k = static_cast<std::size_t>(j) * n + static_cast<std::size_t>(i);
                const auto& t = texels[k];
                const float warm = 0.03f * std::clamp(t.warmth, 0.f, 1.f);
                const float r = t.albedo * (1.f + warm), g = t.albedo, b = t.albedo * (0.965f - 1.6f * warm);
                colour[4 * k] = srgb(r);
                colour[4 * k + 1] = srgb(g);
                colour[4 * k + 2] = srgb(b);
                rough[4 * k + 1] = noise::toByte(t.roughness);
                rough[4 * k + 2] = 0;

                const float dx = texels[static_cast<std::size_t>(near(i + 1, j))].height - texels[static_cast<std::size_t>(near(i - 1, j))].height;
                const float dy = texels[static_cast<std::size_t>(near(i, j + 1))].height - texels[static_cast<std::size_t>(near(i, j - 1))].height;
                const float nx = -0.5f * dx, ny = -0.5f * dy, inv = 1.f / std::sqrt(nx * nx + ny * ny + 1.f);
                normal[4 * k] = noise::toByte(nx * inv * 0.5f + 0.5f);
                normal[4 * k + 1] = noise::toByte(ny * inv * 0.5f + 0.5f);
                normal[4 * k + 2] = noise::toByte(inv * 0.5f + 0.5f);

                if (!paint) continue;
                const float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(dim), v = (static_cast<float>(j) + 0.5f) / static_cast<float>(dim);
                const auto wear = [&](float metres, unsigned int seed, int octaves) {
                    const int period = static_cast<int>(std::lround(concrete.size / metres));
                    return noise::fbm(u * static_cast<float>(period), v * static_cast<float>(period), period, concrete.seed + seed, octaves);
                };
                // Chips and scuffs where traffic has been, and the saw cut stays open.
                const float traffic = wear(1.1f, 301, 3), chips = wear(0.05f, 302, 4);
                const float bare = std::max(ramp(0.94f, 1.02f, 0.62f * chips + 0.9f * traffic), t.height < -0.8f ? 1.f : 0.f);
                const float thin = 0.72f + 0.7f * t.albedo + 0.12f * (chips - 0.5f);
                const auto mix = [&](float under, float over) { return srgb(over * thin + (under - over * thin) * bare); };
                painted[4 * k] = mix(r, paint->r);
                painted[4 * k + 1] = mix(g, paint->g);
                painted[4 * k + 2] = mix(b, paint->b);
                paintedRough[4 * k + 1] = noise::toByte(t.roughness + (1.f - bare) * (0.46f - t.roughness) * 0.7f);
                paintedRough[4 * k + 2] = 0;
            }
        });

        const auto finish = [&](std::vector<unsigned char>& px, bool colourData) -> std::shared_ptr<Texture> {
            if (px.empty()) return nullptr;
            auto t = DataTexture::create(ImageData{std::move(px)}, static_cast<unsigned int>(dim), static_cast<unsigned int>(dim));
            texgen::finishTexture(t, colourData, repeat, 8);
            if (!colourData) t->colorSpace = ColorSpace::Linear;
            return t;
        };
        return {finish(colour, true), finish(normal, false), finish(rough, false), finish(painted, true), finish(paintedRough, false)};
    }

    std::shared_ptr<MeshStandardMaterial> material(const char* name, const std::shared_ptr<Texture>& map,
                                                   const std::shared_ptr<Texture>& normal, const std::shared_ptr<Texture>& roughness) {

        auto m = MeshStandardMaterial::create();
        m->name = name;
        m->map = map;
        m->normalMap = normal;
        m->roughnessMap = roughness;
        m->roughness = 1.f;
        m->metalness = 0.f;
        m->vertexColors = true;
        return m;
    }

}// namespace

ConcreteMaterials build::makeConcrete(const Color& paint, std::uint64_t seed) {

    const auto base = static_cast<unsigned int>(seed * 7919u + 13u);
    const auto slab = bake({base, 6.f, true}, 2048, false, &paint);
    const auto cast = bake({base + 5u, 2.f, false}, 512, true, nullptr);
    return {material("concrete floor", slab.colour, slab.normal, slab.roughness),
            material("floor paint", slab.paint, slab.normal, slab.paintRoughness),
            material("cast concrete", cast.colour, cast.normal, cast.roughness)};
}

FloorMeshes build::makeHallFloor(const FloorLayout& layout) {

    const math::Rng seeds(layout.seed);
    const auto seed = static_cast<unsigned int>(layout.seed * 131u + 7u);
    const Vector3 up(0, 1, 0);

    // The saw cuts with the area's edges, and which slab lies between them.
    const auto slabs = [](std::vector<float> cuts, float from, float to) {
        cuts.push_back(from);
        cuts.push_back(to);
        std::sort(cuts.begin(), cuts.end());
        return cuts;
    };
    const auto slabX = slabs(layout.cutsX, layout.area.x0, layout.area.x1), slabZ = slabs(layout.cutsZ, layout.area.z0, layout.area.z1);
    const auto within = [](const std::vector<float>& cuts, float at) {
        const auto i = std::upper_bound(cuts.begin(), cuts.end(), at) - cuts.begin() - 1;
        return std::clamp<std::ptrdiff_t>(i, 0, static_cast<std::ptrdiff_t>(cuts.size()) - 2);
    };

    SolidBuilder concrete, paint;
    const auto tone = [&](float x, float z) {
        const float a = noise::fbm(x / 7.f + 100.f, z / 7.f + 100.f, 4096, seed, 3), b = noise::fbm(x / 1.7f + 300.f, z / 1.7f + 300.f, 4096, seed + 9u, 2);
        return 1.f + 0.34f * (a - 0.5f) + 0.16f * (b - 0.5f);
    };
    // Those of the pieces that a row of cells meets.
    const auto along = [](const std::vector<FloorRect>& pieces, float z) {
        std::vector<FloorRect> out;
        std::copy_if(pieces.begin(), pieces.end(), std::back_inserter(out), [z](const FloorRect& r) { return z > r.z0 && z < r.z1; });
        return out;
    };
    const auto lay = [&](const std::vector<float>& xs, const std::vector<float>& zs) {
        for (std::size_t j = 0; j + 1 < zs.size(); ++j) {
            const float mz = (zs[j] + zs[j + 1]) * 0.5f;
            const auto marks = along(layout.paint, mz), holes = along(layout.holes, mz);
            for (std::size_t i = 0; i + 1 < xs.size(); ++i) {
                const float mx = (xs[i] + xs[i + 1]) * 0.5f;
                const auto in = [mx](const FloorRect& r) { return mx > r.x0 && mx < r.x1; };
                if (std::any_of(holes.begin(), holes.end(), in)) continue;
                auto& b = std::any_of(marks.begin(), marks.end(), in) ? paint : concrete;

                const auto sx = within(slabX, mx), sz = within(slabZ, mz);
                auto rng = seeds.fork(static_cast<std::uint64_t>(sx * 4096 + sz));
                const bool flipU = rng.nextFloat() < 0.5f, flipV = rng.nextFloat() < 0.5f;
                const float cast = rng.nextFloat(0.94f, 1.05f);
                const auto put = [&](float x, float z) {
                    const float x0 = slabX[static_cast<std::size_t>(sx)], x1 = slabX[static_cast<std::size_t>(sx) + 1];
                    const float z0 = slabZ[static_cast<std::size_t>(sz)], z1 = slabZ[static_cast<std::size_t>(sz) + 1];
                    // Past the area the texture turns back, so that no saw cut is drawn out into a band.
                    const auto turned = [](float t) { return t > 1.f ? 2.f - t : std::abs(t); };
                    const float u = turned((x - x0) / (x1 - x0)), v = turned((z - z0) / (z1 - z0));
                    const float shade = std::min(1.f, tone(x, z) * cast * 0.86f);
                    b.colour.setRGB(shade, shade, shade);
                    return b.vertex({x, 0, z}, up, flipU ? 1.f - u : u, flipV ? 1.f - v : v);
                };
                b.quad(put(xs[i], zs[j]), put(xs[i + 1], zs[j]), put(xs[i + 1], zs[j + 1]), put(xs[i], zs[j + 1]));
            }
        }
    };

    std::vector<float> xs = slabX, zs = slabZ;
    for (const auto* pieces : {&layout.paint, &layout.holes}) {
        for (const auto& p : *pieces) {
            for (const float x : {p.x0, p.x1}) xs.push_back(std::clamp(x, layout.area.x0, layout.area.x1));
            for (const float z : {p.z0, p.z1}) zs.push_back(std::clamp(z, layout.area.z0, layout.area.z1));
        }
    }
    const auto gridX = divided(xs, 1.f), gridZ = divided(zs, 1.f);
    lay(gridX, gridZ);
    // On the area's own grid, so that the edges they share are divided alike.
    const auto between = [](const std::vector<float>& grid, float from, float to) {
        std::vector<float> out{from};
        for (const float g : grid) {
            if (g > from + 1e-4f && g < to - 1e-4f) out.push_back(g);
        }
        out.push_back(to);
        return out;
    };
    for (const auto& r : layout.outside) lay(between(gridX, r.x0, r.x1), between(gridZ, r.z0, r.z1));

    return {concrete.build(), paint.empty() ? nullptr : paint.build()};
}
