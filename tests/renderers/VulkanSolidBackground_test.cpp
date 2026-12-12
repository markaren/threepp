// VulkanSolidBackground_test: light in front of a plain background colour goes
// up the tone curve like any other light.
//
// A background colour is shown as authored, past the tone curve. What was in
// front of it went past the curve with it: a white-hot flame clipped channel by
// channel and stood yellow above the horizon, with a hard edge where the ground
// began. Here a glowing medium covers the edge of a dark wall before a
// background as dark as the wall: the two halves have to look the same, and the
// background beside them has to be the authored colour still.
//
// Plain exit-code program like VulkanGolden_test; exits 42 (CTest "Skipped")
// without a Vulkan GPU.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/ParticleField.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace threepp;
using vktest::check;

namespace {

    constexpr int kW = 320, kH = 240;

}// namespace

int main() {

    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto gpu = vktest::openHeadlessVulkan("VulkanSolidBackground_test", kW, kH);
    if (!gpu) return vktest::kSkipCode;
    Canvas& canvas = *gpu.canvas;
    VulkanRenderer& renderer = *gpu.renderer;

    vktest::pinNativeOutput(renderer);
    renderer.setBloomIntensity(0.f);
    renderer.setAutoExposure(false);
    renderer.toneMapping = ToneMapping::ACESFilmic;
    renderer.toneMappingExposure = 1.0f;

    Scene scene;
    const Color night(0.010f, 0.013f, 0.022f);
    scene.background = night;

    PerspectiveCamera camera(40.f, static_cast<float>(kW) / kH, 0.1f, 100.f);
    camera.position.set(0, 0, 6);
    camera.updateMatrixWorld();

    // A dark wall behind the left half.
    auto dark = MeshBasicMaterial::create();
    dark->color = Color(0.004f, 0.005f, 0.008f);
    auto wall = Mesh::create(PlaneGeometry::create(20.f, 20.f), dark);
    wall->position.set(-10.f, 0.f, -2.f);
    scene.add(wall);

    // An even, glowing box of soot: white-hot at the bottom, red at the top.
    constexpr int n = 16;
    std::vector<ParticlePos> particles;
    for (int i = 0; i < n * n * n; ++i) {
        const auto at = [](int k) { return (static_cast<float>(k) + 0.5f) * 2.f / n - 1.f; };
        particles.push_back({at(i % n), at(i / n % n), at(i / (n * n)), 1.f});
    }
    ParticleField::Config config;
    config.capacity = static_cast<std::uint32_t>(particles.size());
    auto soot = ParticleField::create(config);
    soot->setDensityRepr({0, 0, 0}, {1, 1, 1}, 0.8f, n);
    auto& look = soot->densityRepr();
    look.albedo = Color(0, 0, 0);
    look.emissiveIntensity = 16.f;
    look.tempBottomK = 2000.f;
    look.tempTopK = 1000.f;
    soot->submit(particles.data(), config.capacity);
    scene.add(soot);

    for (int i = 0; i < 60; ++i) canvas.animateOnce([&] { renderer.render(scene, camera); });
    const auto rgb = renderer.readRGBPixels();
    const int width = renderer.size().width(), height = renderer.size().height();

    // The mean of a 7x7 patch, rows from the bottom of the frame.
    const auto patch = [&](double u, double v) {
        std::array<double, 3> sum{};
        for (int dy = -3; dy <= 3; ++dy) {
            for (int dx = -3; dx <= 3; ++dx) {
                const auto i = (static_cast<std::size_t>(v * height) + dy) * width + static_cast<std::size_t>(u * width) + dx;
                for (int c = 0; c < 3; ++c) sum[c] += rgb[i * 3 + c] / 49.0;
            }
        }
        return sum;
    };
    const auto shown = [](const std::array<double, 3>& c) {
        return std::to_string(static_cast<int>(c[0])) + " " + std::to_string(static_cast<int>(c[1])) + " " + std::to_string(static_cast<int>(c[2]));
    };

    for (const double v : {0.36, 0.44, 0.56, 0.64}) {
        const auto left = patch(0.46, v), right = patch(0.54, v);
        double worst = 0;
        for (int c = 0; c < 3; ++c) worst = std::max(worst, std::abs(left[c] - right[c]));
        check(worst < 8.0, "at height " + std::to_string(v) + " the glow before the wall (" + shown(left) +
                                   ") looks as it does before the background (" + shown(right) + ")");
    }

    const auto bare = patch(0.95, 0.5);
    const float authored[3]{night.r, night.g, night.b};
    for (int c = 0; c < 3; ++c) {
        check(std::abs(vktest::srgbByteToLinear(bare[c]) - authored[c]) < 0.001, "the background beside it is as authored (" + shown(bare) + ")");
    }

    std::printf("%s\n", vktest::failures ? "FAILED" : "ok");
    return vktest::failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
