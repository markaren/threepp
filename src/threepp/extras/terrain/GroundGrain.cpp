#include "threepp/extras/terrain/GroundGrain.hpp"

#include "RockRelief.hpp"

#include "threepp/core/Shader.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/extras/terrain/DetailTexture.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/utils/NumberText.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    constexpr int kSize = 1024;
    constexpr float kRockSide = 3.6f, kSpraySide = 1.3f, kCastSide = 1.6f;// metres

    struct Look {
        float repeat;  // to the metre
        float contrast;// how far its lights and darks are from neutral, as a standard deviation
        float relief;
    };

    Look lookOf(Grain grain) {
        switch (grain) {
            case Grain::Turf: return {0.5f, 0.17f, 1.6f};
            case Grain::Stones: return {1.f, 0.16f, 5.f};
            case Grain::StoneDust: return {1.25f, 0.09f, 1.6f};
            case Grain::Rock: return {1.f / kRockSide, 0.13f, kSize / kRockSide};
            case Grain::SprayedConcrete: return {1.f / kSpraySide, 0.10f, kSize / kSpraySide};
            case Grain::Concrete: return {1.f / kCastSide, 0.055f, kSize / kCastSide};
            default: return {1.f, 0.10f, 2.2f};
        }
    }

    // The ground is seen from above; these stand every way.
    bool isWall(Grain grain) { return grain == Grain::Rock || grain == Grain::SprayedConcrete || grain == Grain::Concrete; }

    struct Field {
        std::vector<float> height = std::vector<float>(kSize * kSize, 0.f);// from 0 to 1, or in metres for a wall
        std::vector<std::array<float, 3>> colour = std::vector<std::array<float, 3>>(kSize * kSize);
    };

    // Blade upon blade, each a little higher and lighter than those it lies on.
    Field turf() {
        Field f;
        std::fill(f.colour.begin(), f.colour.end(), std::array<float, 3>{0.2f, 0.19f, 0.15f});
        math::Rng rng(91);
        constexpr int kBlades = 52000;
        for (int i = 0; i < kBlades; ++i) {
            float x = rng.nextFloat() * kSize, y = rng.nextFloat() * kSize, way = rng.nextFloat(0.f, math::TWO_PI);
            const float length = rng.nextFloat(14.f, 52.f), bend = rng.nextFloat(-0.025f, 0.025f), wide = rng.nextFloat(0.8f, 2.1f);
            const float up = 0.25f + 0.6f * static_cast<float>(i) / kBlades;
            const float tone = (0.45f + 0.65f * up) * rng.nextFloat(0.7f, 1.25f), dry = rng.nextFloat() < 0.16f ? 1.f : 0.25f * rng.nextFloat();
            for (float t = 0.f; t < length; t += 0.7f) {
                way += 0.7f * bend;
                x += 0.7f * std::cos(way);
                y += 0.7f * std::sin(way);
                const float half = wide * (1.f - t / length) + 0.3f;
                for (float a = -half; a <= half; a += 0.7f) {
                    const int px = static_cast<int>(std::floor(x - std::sin(way) * a)) & (kSize - 1), py = static_cast<int>(std::floor(y + std::cos(way) * a)) & (kSize - 1);
                    const std::size_t at = static_cast<std::size_t>(py) * kSize + px;
                    const float round = 1.f - 0.25f * std::abs(a) / half, light = tone * round * (0.8f + 0.3f * t / length);
                    f.height[at] = up * round;
                    f.colour[at] = {light * (0.96f + 0.24f * dry), light * (1.03f + 0.05f * dry), light * (0.95f - 0.1f * dry)};
                }
            }
        }
        return f;
    }

    // Stones of two sizes, the smaller filling in between the larger.
    Field stones(int large, int small, float share, float sunk) {
        Field f;
        math::Rng rng(41);
        const int bumps = 2 * small;
        const auto one = texgen::noiseLattice(rng, bumps), two = texgen::noiseLattice(rng, bumps);
        ThreadPool::shared().parallelFor(0, kSize, [&](int y) {
            for (int x = 0; x < kSize; ++x) {
                float u = (static_cast<float>(x) + 0.5f) / kSize, v = (static_cast<float>(y) + 0.5f) / kSize;
                // Their outlines uneven, as broken stone is.
                const float du = texgen::sampleLattice(one, bumps, u, v) - 0.5f, dv = texgen::sampleLattice(two, bumps, u, v) - 0.5f;
                u += 0.7f * du / static_cast<float>(small);
                v += 0.7f * dv / static_cast<float>(small);
                const auto a = banddetail::voronoi(u, v, large, 17u);
                const bool top = a.id < share;
                const auto s = top ? a : banddetail::voronoi(u, v, small, 29u);
                const float dome = math::smoothstep(0.f, 0.3f, s.f2 - s.f1) * (1.f - 0.45f * s.f1 * s.f1);
                const float id = std::fmod(s.id * 57.31f, 1.f), other = std::fmod(s.id * 911.7f, 1.f);
                const float speck = banddetail::bandHash(x, y, 5u);
                const float light = (0.3f + 0.7f * dome) * (top ? 0.55f + 0.6f * id : sunk * (0.55f + 0.6f * id)) * (0.9f + 0.2f * speck);
                const std::size_t at = static_cast<std::size_t>(y) * kSize + x;
                f.height[at] = (top ? 0.45f + 0.5f * dome * (0.6f + 0.4f * id) : 0.4f * dome);
                f.colour[at] = {light * (1.f + 0.05f * (other - 0.5f)), light, light * (1.f - 0.07f * (other - 0.5f))};
            }
        });
        return f;
    }

    // A square of so many metres. `row` is given a height, what reads a noise along it, and what goes through its texels.
    template<class Fn>
    Field walled(float side, Fn&& row) {
        Field f;
        constexpr float half = 0.5f;
        const float texel = side / kSize;
        ThreadPool::shared().parallelFor(0, kSize, [&](int j) {
            const float y = (static_cast<float>(j) + half) * texel;
            row(y, [&](const RepeatingNoise& of) { return of.row(y, half * texel, texel, kSize); }, [&](const auto& paint) {
                for (int i = 0; i < kSize; ++i) {
                    const std::size_t at = static_cast<std::size_t>(j) * kSize + i;
                    paint(i, at, (static_cast<float>(i) + half) * texel, f.height[at], f.colour[at]);
                }
            });
        });
        return f;
    }

    // Faces upon faces, the cracks between them, and the grain of the stone.
    Field rock() {
        constexpr float s = kRockSide;
        const Facets slabs(511, s, s, {0.60f, 0.12f, 0.012f}), blocks(512, s, s, {0.21f, 0.18f, 0.0055f}), chips(513, s, s, {0.070f, 0.22f, 0.0018f});
        const RepeatingNoise broad(514, s, s, 0.36f, 0.30f, 4), bentX(515, s, s, 0.2f, 0.2f, 2), bentY(519, s, s, 0.2f, 0.2f, 2), sand(516, s, s, 0.018f, 0.014f), layers(517, s, s, 0.55f, 0.07f, 3), specks(518, s, s, 0.022f, 0.011f);
        return walled(s, [&](float y, const auto& along, const auto& each) {
            const auto uneven = along(broad), bx = along(bentX), by = along(bentY), grit = along(sand), layered = along(layers), flecks = along(specks);
            Facets::Reader slab(slabs), block(blocks), chip(chips);
            each([&](int i, std::size_t, float x, float& h, std::array<float, 3>& colour) {
                const float w = 0.02f * bx[i], v = 0.02f * by[i], g = grit[i];
                const auto p = slab(x + w, y + v), q = block(x + w, y + v), r = chip(x + 0.5f * w, y + 0.5f * v);
                h = 0.0035f * uneven[i] + 0.0009f * g - p.height - q.height - r.height;
                const float light = std::clamp(1.f + 0.035f * p.tone + 0.035f * q.tone + 0.03f * r.tone + 0.09f * std::tanh(layered[i]) + 0.06f * uneven[i] + 0.05f * g + 0.09f * std::tanh(1.5f * flecks[i]), 0.4f, 1.7f);
                colour = {light * (1.f + 0.003f * q.tone), light, light * (1.f - 0.004f * q.tone)};
            });
        });
    }

    // Lumps as large as a thumb and grains of 4 to 14 mm on them, as they came to lie: round, with creases between.
    Field sprayedConcrete() {
        constexpr float s = kSpraySide, texel = s / kSize;
        std::vector<float> heap(static_cast<std::size_t>(kSize) * kSize, -1.f), grains(heap.size(), 0.f);
        math::Rng rng(4);
        const auto strew = [&](std::vector<float>& on, int count, float radius, float spread, float rise, float up) {
            for (int k = 0; k < count; ++k) {
                const float x = rng.nextFloat() * kSize, y = rng.nextFloat() * kSize, r = radius * std::exp(spread * rng.nextGaussian()) / texel, base = up * rng.nextGaussian();
                const float squeeze = rng.nextFloat(0.75f, 1.3f);
                const int reach = static_cast<int>(1.3f * r) + 2, ix = static_cast<int>(x), iy = static_cast<int>(y);
                for (int j = -reach; j <= reach; ++j) {
                    for (int i = -reach; i <= reach; ++i) {
                        const float d = (static_cast<float>(i * i) * squeeze + static_cast<float>(j * j) / squeeze) / (r * r);
                        if (d >= 1.f) continue;
                        float& h = on[static_cast<std::size_t>((iy + j) & (kSize - 1)) * kSize + ((ix + i) & (kSize - 1))];
                        h = std::max(h, base + rise * r * texel * (std::sqrt(1.f - d) - 0.4f));
                    }
                }
            }
        };
        strew(heap, 5200, 0.019f, 0.32f, 0.40f, 0.0022f);
        strew(grains, 26000, 0.0048f, 0.30f, 0.75f, 0.0006f);
        const RepeatingNoise broad(5, s, s, 0.13f, 0.13f), sand(7, s, s, 0.0076f, 0.0076f), pits(8, s, s, 0.024f, 0.024f), clouds(9, s, s, 0.16f, 0.16f, 3);
        return walled(s, [&](float, const auto& along, const auto& each) {
            const auto lumps = along(broad), fine = along(sand), holes = along(pits), cloud = along(clouds);
            each([&](int i, std::size_t at, float, float& h, std::array<float, 3>& colour) {
                const float lump = std::max(heap[at], -0.004f), g = grains[at], hole = std::clamp(holes[i] - 1.8f, 0.f, 1.f);
                h = lump + g + 0.0025f * lumps[i] + 0.0002f * fine[i] - 0.007f * hole;
                const float light = std::max(1.f + 0.07f * cloud[i] + 24.f * lump + 30.f * g + 0.03f * fine[i] - 0.45f * hole, 0.2f);
                colour = {light * 1.01f, light, light * 0.985f};
            });
        });
    }

    // A skin of cement, sanded by the weather, with the holes that air left against the form.
    Field castConcrete() {
        constexpr float s = kCastSide;
        std::vector<float> holes(static_cast<std::size_t>(kSize) * kSize, 0.f);
        math::Rng rng(14);
        for (int k = 0; k < 900; ++k) {
            const float r = std::min(std::exp(0.25f + 0.55f * rng.nextGaussian()), 5.f), flat = rng.nextFloat(0.7f, 1.f);
            const int ix = rng.nextInt(0, kSize - 1), iy = rng.nextInt(0, kSize - 1), reach = static_cast<int>(r) + 2;
            for (int j = -reach; j <= reach; ++j) {
                for (int i = -reach; i <= reach; ++i) {
                    const float d = std::sqrt(static_cast<float>(i * i) + static_cast<float>(j * j) / (flat * flat));
                    float& h = holes[static_cast<std::size_t>((iy + j) & (kSize - 1)) * kSize + ((ix + i) & (kSize - 1))];
                    h = std::max(h, std::clamp(r + 0.5f - d, 0.f, 1.f));
                }
            }
        }
        const RepeatingNoise sand(15, s, s, 0.006f, 0.006f), clouds(16, s, s, 0.20f, 0.20f, 4), broad(17, s, s, 0.09f, 0.09f, 3);
        return walled(s, [&](float, const auto& along, const auto& each) {
            const auto fine = along(sand), cloud = along(clouds), uneven = along(broad);
            each([&](int i, std::size_t at, float, float& h, std::array<float, 3>& colour) {
                h = 0.00022f * fine[i] + 0.0007f * uneven[i] - 0.0022f * holes[at];
                const float light = std::max(1.f + 0.10f * cloud[i] + 0.05f * fine[i] - 0.55f * holes[at], 0.2f);
                colour = {light * 1.005f, light, light * 0.99f};
            });
        });
    }

    Field fieldOf(Grain grain) {
        switch (grain) {
            case Grain::Turf: return turf();
            case Grain::Stones: return stones(36, 92, 0.4f, 0.8f);
            case Grain::StoneDust: return stones(130, 300, 0.22f, 0.9f);
            case Grain::Rock: return rock();
            case Grain::SprayedConcrete: return sprayedConcrete();
            case Grain::Concrete: return castConcrete();
            default: return stones(104, 230, 0.6f, 0.6f);
        }
    }

    struct Maps {
        std::shared_ptr<Texture> colour, relief;
    };

    Maps bake(Grain grain) {
        Look look = lookOf(grain);
        Field f = fieldOf(grain);
        const std::size_t n = f.height.size();
        if (isWall(grain)) {
            double middle = 0, square = 0;
            for (const float h : f.height) middle += h / static_cast<double>(n);
            for (const float h : f.height) square += (h - middle) * (h - middle) / static_cast<double>(n);
            const auto scale = static_cast<float>(0.13 / std::sqrt(square));
            for (float& h : f.height) h = std::clamp(0.5f + scale * (h - static_cast<float>(middle)), 0.f, 1.f);
            look.relief /= scale;
        }

        // Its mean neutral in each channel, its contrast as asked for.
        std::array<double, 3> mean{};
        for (const auto& c : f.colour) {
            for (int k = 0; k < 3; ++k) mean[k] += c[k] / static_cast<double>(n);
        }
        double spread = 0;
        for (const auto& c : f.colour) spread += (c[1] - mean[1]) * (c[1] - mean[1]) / static_cast<double>(n);
        const auto gain = static_cast<float>(look.contrast / std::sqrt(spread) * mean[1]);

        std::vector<unsigned char> colour(n * 4), relief(n * 4);
        const auto byte = [](float v) { return static_cast<unsigned char>(std::clamp(v, 0.f, 1.f) * 255.f + 0.5f); };
        ThreadPool::shared().parallelFor(0, kSize, [&](int y) {
            const auto h = [&](int i, int j) { return f.height[static_cast<std::size_t>(j & (kSize - 1)) * kSize + (i & (kSize - 1))]; };
            for (int x = 0; x < kSize; ++x) {
                const std::size_t at = static_cast<std::size_t>(y) * kSize + x;
                for (int k = 0; k < 3; ++k) colour[4 * at + k] = byte(0.5f + gain * (f.colour[at][k] / static_cast<float>(mean[k]) - 1.f));
                colour[4 * at + 3] = byte(f.height[at]);
                const float dx = look.relief * 0.5f * (h(x - 1, y) - h(x + 1, y)), dy = look.relief * 0.5f * (h(x, y - 1) - h(x, y + 1));
                const float l = 1.f / std::sqrt(dx * dx + dy * dy + 1.f);
                relief[4 * at] = byte(0.5f + 0.5f * dx * l);
                relief[4 * at + 1] = byte(0.5f + 0.5f * dy * l);
                relief[4 * at + 2] = byte(0.5f + 0.5f * l);
                relief[4 * at + 3] = byte(0.56f - 0.12f * f.height[at]);
            }
        });
        Maps out{texgen::makeLinearRepeatTexture(std::move(colour), kSize), texgen::makeLinearRepeatTexture(std::move(relief), kSize)};
        out.colour->anisotropy = out.relief->anisotropy = 8;
        return out;
    }

    // One of each kind for all the materials that have it.
    Maps mapsOf(Grain grain) {
        static std::mutex mutex;
        static std::array<std::pair<std::weak_ptr<Texture>, std::weak_ptr<Texture>>, 6> made;
        const std::lock_guard lock(mutex);
        auto& [colour, relief] = made[static_cast<std::size_t>(grain)];
        Maps maps{colour.lock(), relief.lock()};
        if (!maps.colour || !maps.relief) {
            maps = bake(grain);
            colour = maps.colour;
            relief = maps.relief;
        }
        return maps;
    }

    void replace(std::string& in, const std::string& what, const std::string& with) {
        if (const auto at = in.find(what); at != std::string::npos) in.replace(at, what.size(), with);
    }

    // For GLRenderer: the same maps, each laid two ways, now the one and now the other, which hides that they repeat.
    struct GrainHook {
        std::function<void(Shader&)> before;// the material's own, and the key it had
        std::string beforeKey;
        std::string declare, gather;
        bool isWall = false;
        std::vector<std::shared_ptr<Texture>> maps;// customUniforms only points at them

        void operator()(Shader& s) const {
            if (before) before(s);
            if (isWall) return onWall(s);
            replace(s.vertexShader, "#include <common>", "#include <common>\nvarying vec3 vGrainAt;");
            replace(s.vertexShader, "#include <begin_vertex>", "#include <begin_vertex>\nvGrainAt = (modelMatrix * vec4(transformed, 1.0)).xyz;");
            replace(s.fragmentShader, "#include <common>", "#include <common>\nvarying vec3 vGrainAt;\n" + declare + R"(
struct GrainHere { vec3 colour; float height; vec2 slope; };
GrainHere grainHere(sampler2D colour, sampler2D relief, float times) {
    const mat2 turn = mat2(0.7547, -0.6561, 0.6561, 0.7547);
    vec2 at = vGrainAt.xz * times, turned = turn * at + vec2(0.37, 0.19);
    float k = smoothstep(0.38, 0.58, texture2D(colour, at * 0.043).a);
    vec4 here = mix(texture2D(colour, at), texture2D(colour, turned), k);
    vec2 slope = mix(texture2D(relief, at).xy - 0.5, (texture2D(relief, turned).xy - 0.5) * turn, k);
    return GrainHere(here.rgb, here.a, 2.0 * slope);
}
)");
            replace(s.fragmentShader, "#include <map_fragment>", "#include <map_fragment>\nvec3 grainColour = vec3(0.5);\nvec2 grainSlope = vec2(0.0);\n{\n" + gather + R"(
    float fade = 1.0 - smoothstep(30.0, 110.0, distance(cameraPosition, vGrainAt));
    diffuseColor.rgb *= mix(vec3(1.0), 2.0 * grainColour, fade);
    grainSlope *= fade;
}
)");
            replace(s.fragmentShader, "#include <normal_fragment_maps>", R"(#include <normal_fragment_maps>
{
    vec3 east = (viewMatrix * vec4(1.0, 0.0, 0.0, 0.0)).xyz, south = (viewMatrix * vec4(0.0, 0.0, 1.0, 0.0)).xyz;
    east -= normal * dot(normal, east);
    south -= normal * dot(normal, south);
    east /= max(length(east), 1e-3);
    south /= max(length(south), 1e-3);
    normal = normalize(east * grainSlope.x + south * grainSlope.y + normal * sqrt(max(1e-4, 1.0 - dot(grainSlope, grainSlope))));
}
)");
        }

        // From the three sides, each as much as the surface faces it.
        void onWall(Shader& s) const {
            replace(s.vertexShader, "#include <common>", "#include <common>\nvarying vec3 vGrainAt;\nvarying vec3 vGrainFacing;");
            replace(s.vertexShader, "#include <begin_vertex>", "#include <begin_vertex>\nvGrainAt = (modelMatrix * vec4(transformed, 1.0)).xyz;\nvGrainFacing = mat3(modelMatrix) * objectNormal;");
            replace(s.fragmentShader, "#include <common>", "#include <common>\nvarying vec3 vGrainAt;\nvarying vec3 vGrainFacing;\n" + declare + R"(
struct GrainHere { vec3 colour; float height; vec3 slope; };
GrainHere grainHere(sampler2D colour, sampler2D relief, float times) {
    vec3 at = vGrainAt * times, w = pow(abs(normalize(vGrainFacing)), vec3(6.0));
    w /= w.x + w.y + w.z;
    vec4 here = w.x * texture2D(colour, at.zy) + w.y * texture2D(colour, at.xz) + w.z * texture2D(colour, at.xy);
    vec2 a = texture2D(relief, at.zy).xy - 0.5, b = texture2D(relief, at.xz).xy - 0.5, c = texture2D(relief, at.xy).xy - 0.5;
    return GrainHere(here.rgb, here.a, 2.0 * (w.x * vec3(0.0, a.y, a.x) + w.y * vec3(b.x, 0.0, b.y) + w.z * vec3(c.x, c.y, 0.0)));
}
)");
            replace(s.fragmentShader, "#include <map_fragment>", "#include <map_fragment>\nvec3 grainColour = vec3(0.5);\nvec3 grainSlope = vec3(0.0);\n{\n" + gather + R"(
    float fade = 1.0 - smoothstep(30.0, 110.0, distance(cameraPosition, vGrainAt));
    diffuseColor.rgb *= mix(vec3(1.0), 2.0 * grainColour, fade);
    grainSlope *= fade;
}
)");
            replace(s.fragmentShader, "#include <normal_fragment_maps>", R"(#include <normal_fragment_maps>
{
    vec3 tilt = (viewMatrix * vec4(grainSlope, 0.0)).xyz;
    tilt -= normal * dot(normal, tilt);
    normal = normalize(tilt + normal * sqrt(max(1e-4, 1.0 - dot(tilt, tilt))));
}
)");
        }
    };

    // Given anew, the grain takes the place of the one before.
    void hook(MeshStandardMaterial& material, const std::string& key, const std::string& declare, const std::string& gather, bool wall,
              std::vector<std::shared_ptr<Texture>> maps) {
        GrainHook grain{material.onBeforeCompile, material.customProgramCacheKey, declare, gather, wall, std::move(maps)};
        if (const auto* earlier = material.onBeforeCompile.target<GrainHook>()) {
            grain.before = earlier->before;
            grain.beforeKey = earlier->beforeKey;
        }
        // A hook without a key has a program of its own, and keeps it.
        std::string own = grain.beforeKey;
        if (grain.before && own.empty()) own = material.uuid();
        material.customProgramCacheKey = (own.empty() ? "" : own + "+") + "threepp.grain:" + (wall ? "wall," : "") + key;// VulkanCoreScene.cpp knows it by this
        material.onBeforeCompile = std::move(grain);
        material.needsUpdate();
    }

    std::string number(float v) { return utils::writeNumber(v); }

}// namespace

void threepp::terrain::addGrain(MeshStandardMaterial& material, Grain grain) {

    const Maps maps = mapsOf(grain);
    const float repeat = lookOf(grain).repeat;
    material.detailMap = maps.colour;
    material.detailNormalMap = maps.relief;
    material.detailRepeat = repeat;
    material.detailStrength = 1.f;
    material.detailNormalScale = 1.f;

    material.customUniforms["uGrain"] = Uniform(maps.colour.get());
    material.customUniforms["uGrainRelief"] = Uniform(maps.relief.get());
    hook(material, number(repeat), "uniform sampler2D uGrain;\nuniform sampler2D uGrainRelief;",
         "    GrainHere here = grainHere(uGrain, uGrainRelief, " + number(repeat) + ");\n    grainColour = here.colour;\n    grainSlope = here.slope;",
         isWall(grain), {maps.colour, maps.relief});
}

void threepp::terrain::addGrain(MeshStandardMaterial& material, Grain first, Grain second, const std::shared_ptr<Texture>& shares) {

    const std::array<Maps, 2> maps{mapsOf(first), mapsOf(second)};
    const std::array<float, 2> repeat{lookOf(first).repeat, lookOf(second).repeat};
    material.terrainWeightMap = shares;
    for (int k = 0; k < 2; ++k) {
        material.terrainBandAlbedo[k] = maps[k].colour;
        material.terrainBandNormalRough[k] = maps[k].relief;
        material.terrainBandRepeat[k] = repeat[k];
        material.terrainBandRoughness[k] = material.roughness;
    }
    material.terrainBandStrength = 1.f;
    material.terrainBandNormalScale = 1.f;

    material.customUniforms["uGrain"] = Uniform(maps[0].colour.get());
    material.customUniforms["uGrainRelief"] = Uniform(maps[0].relief.get());
    material.customUniforms["uGrainOther"] = Uniform(maps[1].colour.get());
    material.customUniforms["uGrainOtherRelief"] = Uniform(maps[1].relief.get());
    material.customUniforms["uGrainShares"] = Uniform(shares.get());
    // What stands higher comes through first where they meet.
    hook(material, number(repeat[0]) + "," + number(repeat[1]),
         "uniform sampler2D uGrain;\nuniform sampler2D uGrainRelief;\nuniform sampler2D uGrainOther;\nuniform sampler2D uGrainOtherRelief;\nuniform sampler2D uGrainShares;",
         "    GrainHere one = grainHere(uGrain, uGrainRelief, " + number(repeat[0]) + ");\n    GrainHere other = grainHere(uGrainOther, uGrainOtherRelief, " + number(repeat[1]) + R"();
    vec2 share = texture2D(uGrainShares, vUv).rg * exp(6.0 * (vec2(one.height, other.height) - 0.5));
    float k = share.y / max(share.x + share.y, 1e-4);
    grainColour = mix(one.colour, other.colour, k);
    grainSlope = mix(one.slope, other.slope, k);)",
         isWall(first) || isWall(second),
         {maps[0].colour, maps[0].relief, maps[1].colour, maps[1].relief, shares});
}
