#include "threepp/extras/terrain/GroundGrain.hpp"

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

    struct Look {
        float repeat;  // to the metre
        float contrast;// how far its lights and darks are from neutral, as a standard deviation
        float relief;
    };

    Look lookOf(Grain grain) {
        switch (grain) {
            case Grain::Turf: return {0.5f, 0.17f, 1.6f};
            case Grain::Stones: return {1.f, 0.16f, 5.f};
            default: return {1.f, 0.10f, 2.2f};
        }
    }

    struct Field {
        std::vector<float> height = std::vector<float>(kSize * kSize, 0.f);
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

    struct Maps {
        std::shared_ptr<Texture> colour, relief;
    };

    Maps bake(Grain grain) {
        const Look look = lookOf(grain);
        const Field f = grain == Grain::Turf ? turf() : grain == Grain::Stones ? stones(36, 92, 0.4f, 0.8f) : stones(104, 230, 0.6f, 0.6f);
        const std::size_t n = f.height.size();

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
        static std::array<std::pair<std::weak_ptr<Texture>, std::weak_ptr<Texture>>, 3> made;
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
        std::vector<std::shared_ptr<Texture>> maps;// customUniforms only points at them

        void operator()(Shader& s) const {
            if (before) before(s);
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
    };

    // Given anew, the grain takes the place of the one before.
    void hook(MeshStandardMaterial& material, const std::string& key, const std::string& declare, const std::string& gather,
              std::vector<std::shared_ptr<Texture>> maps) {
        GrainHook grain{material.onBeforeCompile, material.customProgramCacheKey, declare, gather, std::move(maps)};
        if (const auto* earlier = material.onBeforeCompile.target<GrainHook>()) {
            grain.before = earlier->before;
            grain.beforeKey = earlier->beforeKey;
        }
        // A hook without a key has a program of its own, and keeps it.
        std::string own = grain.beforeKey;
        if (grain.before && own.empty()) own = material.uuid();
        material.customProgramCacheKey = (own.empty() ? "" : own + "+") + "threepp.grain:" + key;// VulkanCoreScene.cpp knows it by this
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
         {maps.colour, maps.relief});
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
         {maps[0].colour, maps[0].relief, maps[1].colour, maps[1].relief, shares});
}
