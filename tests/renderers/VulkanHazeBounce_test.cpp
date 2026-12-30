// VulkanHazeBounce_test: the light the haze itself gives (scene.fog, setHeightFog), on what no other light reaches.
//
// A floor under a roof, with a wall behind it, open to one side. The sun is behind the wall and the sky is black, so all
// that lights the floor is the sun in the air outside. In clear air it is black; in haze it is as the path tracer has it:
// [1] with nothing outside but the haze, [2] with a dark cliff out there, so that every ray ends on a surface, [3] in a
// haze that lies in a layer, [4] with a lamp out there instead of the sun, [5] with more lamps than the lights block
// lists.
// [6] High over a thin layer of haze, the sky lights the ground as it does without the haze.
//
// Plain exit-code program. Exits 42 (CTest "Skipped") without a Vulkan GPU that traces rays.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/PointLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/scenes/FogExp2.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <cmath>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

using namespace threepp;
using vktest::check;

namespace {

    constexpr int kW = 320, kH = 240;

    enum class Air { Clear,
                     Even,
                     Layer };

    // The middle of the picture, in linear light.
    template<class Read>
    double middle(const Read& read) {
        double sum = 0;
        for (int y = kH / 2 - 40; y < kH / 2 + 40; ++y)
            for (int x = kW / 2 - 60; x < kW / 2 + 60; ++x) sum += read((static_cast<std::size_t>(y) * kW + x) * 3 + 1);
        return sum / (80 * 120);
    }

    std::shared_ptr<Mesh> block(float w, float h, float d, float x, float y, float z, float grey) {
        auto m = MeshStandardMaterial::create();
        m->color = Color(grey, grey, grey);
        m->roughness = 1.f;
        auto mesh = Mesh::create(BoxGeometry::create(w, h, d), m);
        mesh->position.set(x, y, z);
        return mesh;
    }

    enum class Lit { Sun,
                     Lamp,
                     Lamps };

    void floorLitBy(VulkanRenderer& renderer, Air air, bool cliff, const char* name, Lit by = Lit::Sun) {
        std::printf("\n%s\n", name);
        Scene scene;
        auto black = vktest::constantEnv(0.f);
        scene.environment = black;
        scene.background = black;
        if (by == Lit::Sun) {
            auto sun = DirectionalLight::create(Color(1.f, 1.f, 1.f), 12.f);
            sun->position.set(0.f, 0.5f, 1.f);
            scene.add(sun);
        }
        // Lamps out there that reach neither the floor nor the air over it. The path tracer knows the lights block's lamps
        // only, so those past it are next to nothing.
        for (int i = 0; i < (by == Lit::Lamp ? 1 : by == Lit::Lamps ? 12 : 0); ++i) {
            const float strength = by == Lit::Lamp ? 40000.f : i < 4 ? 10000.f : 0.01f;
            auto lamp = PointLight::create(Color(1.f, 1.f, 1.f), strength, 10.f, 2.f);
            lamp->position.set(by == Lit::Lamp ? 0.f : 2.f * static_cast<float>(i % 4) - 3.f, 3.f, -14.f);
            scene.add(lamp);
        }
        scene.add(block(8.f, 0.2f, 6.f, 0.f, -0.1f, 0.f, 0.8f));// the floor, open towards -z
        scene.add(block(8.f, 0.2f, 6.f, 0.f, 2.6f, 0.f, 0.1f));
        scene.add(block(8.f, 2.8f, 0.2f, 0.f, 1.2f, 3.1f, 0.1f));
        if (cliff) scene.add(block(4000.f, 4000.f, 10.f, 0.f, 0.f, -120.f, 0.f));
        if (air != Air::Clear) scene.fog = FogExp2(Color(1.f, 1.f, 1.f), air == Air::Even ? 0.01f : 1e-7f);
        std::optional<VulkanRenderer::HeightFogSettings> layer;
        if (air == Air::Layer) {
            layer.emplace();
            layer->density = 0.02f;
            layer->baseY = 0.f;
            layer->falloff = 30.f;
            layer->noiseAmount = 0.f;
        }
        renderer.setHeightFog(layer);

        PerspectiveCamera camera(50.f, static_cast<float>(kW) / kH, 0.05f, 5000.f);
        camera.position.set(0.f, 1.2f, 1.6f);
        camera.lookAt({0.f, 0.f, 0.f});
        for (int i = 0; i < 128; ++i) renderer.render(scene, camera);
        const auto seen = renderer.readRGBPixels();
        const double live = middle([&](std::size_t i) { return vktest::srgbByteToLinear(seen[i]); });

        VulkanRenderer::PathTraceParams p;
        p.samplesPerFrame = 8;
        p.maxBounces = 8;
        std::vector<float> px;
        int w = 0, h = 0;
        check(renderer.pathTrace(scene, camera, 256, px, w, h, p) && w == kW && h == kH, "path traced");
        const double truth = middle([&](std::size_t i) { return px[i]; });
        std::printf("  live %.4f, path traced %.4f\n", live, truth);
        if (air == Air::Clear) {
            check(live < 0.002 && truth < 0.002, "nothing lights it in clear air");
        } else {
            check(truth > 0.02, "the haze lights it");
            check(live > 0.8 * truth && live < 1.25 * truth, "as much in the frame (" + std::to_string(live / truth) + ")");
        }
    }

    // A floor 600 m over a mist of 2 m, under an even sky and a weak sun: where the mist has thinned to nothing, nothing of
    // it is left to add.
    void highOver(VulkanRenderer& renderer, const char* name) {
        std::printf("\n%s\n", name);
        double seen[2]{};
        for (const bool mist : {false, true}) {
            Scene scene;
            auto sky = vktest::constantEnv(0.4f);
            scene.environment = sky;
            scene.background = sky;
            auto sun = DirectionalLight::create(Color(1.f, 1.f, 1.f), 0.05f);
            sun->position.set(0.3f, 1.f, 0.2f);
            scene.add(sun);
            scene.add(block(40.f, 0.2f, 40.f, 0.f, 599.9f, 0.f, 0.8f));
            scene.add(block(1.f, 1.f, 1.f, 2.f, 600.5f, 0.f, 0.8f));
            std::optional<VulkanRenderer::HeightFogSettings> layer;
            if (mist) {
                layer.emplace();
                layer->density = 0.02f;
                layer->baseY = 0.f;
                layer->falloff = 2.f;
                layer->noiseAmount = 0.f;
            }
            renderer.setHeightFog(layer);
            PerspectiveCamera camera(50.f, static_cast<float>(kW) / kH, 0.05f, 5000.f);
            camera.position.set(0.f, 604.f, 5.f);
            camera.lookAt({0.f, 600.f, 0.f});
            for (int i = 0; i < 64; ++i) renderer.render(scene, camera);
            const auto px = renderer.readRGBPixels();
            seen[mist] = middle([&](std::size_t i) { return vktest::srgbByteToLinear(px[i]); });
        }
        renderer.setHeightFog(std::nullopt);
        std::printf("  without the mist %.4f, with it %.4f\n", seen[0], seen[1]);
        check(seen[0] > 0.05, "the sky lights the floor");
        check(std::abs(seen[1] - seen[0]) < 0.03 * seen[0], "as much with a mist far below");
    }

}// namespace

int main() {

    vktest::setEnv("THREEPP_SUPPRESS_AUDIT", "1");
    auto vulkan = vktest::openHeadlessVulkan("VulkanHazeBounce_test", kW, kH);
    if (!vulkan) return vktest::kSkipCode;
    auto& renderer = *vulkan.renderer;
    if (!renderer.rayTracingSupported()) {
        std::printf("[skip] this device traces no rays\n");
        return vktest::kSkipCode;
    }
    vktest::pinNativeOutput(renderer);
    renderer.setBloomIntensity(0.f);
    renderer.toneMapping = ToneMapping::None;
    renderer.toneMappingExposure = 1.f;

    floorLitBy(renderer, Air::Clear, false, "clear air");
    floorLitBy(renderer, Air::Even, false, "[1] haze, and nothing beyond it");
    floorLitBy(renderer, Air::Even, true, "[2] haze before a dark cliff");
    floorLitBy(renderer, Air::Layer, false, "[3] a layer of haze");
    floorLitBy(renderer, Air::Even, false, "[4] a lamp in the haze", Lit::Lamp);
    floorLitBy(renderer, Air::Even, true, "[4] a lamp in the haze before a dark cliff", Lit::Lamp);
    floorLitBy(renderer, Air::Even, false, "[5] twelve lamps", Lit::Lamps);
    highOver(renderer, "[6] high over a mist");
    renderer.setFastMode(true);
    highOver(renderer, "[6] high over a mist, in the fast mode");
    renderer.setFastMode(false);
    renderer.setDlssRayReconstruction(false);
    floorLitBy(renderer, Air::Even, false, "[1] without Ray Reconstruction");
    floorLitBy(renderer, Air::Even, true, "[2] without Ray Reconstruction");

    highOver(renderer, "[6] without Ray Reconstruction");

    std::printf("\n%s (%d failed)\n", vktest::failures == 0 ? "PASSED" : "FAILED", vktest::failures);
    return vktest::failures == 0 ? 0 : 1;
}
