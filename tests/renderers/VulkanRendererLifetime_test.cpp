// VulkanRendererLifetime_test: a canvas can go on animating after its renderer
// is gone, and a renderer made on it afterwards works.
//
// The renderer hands the canvas a frame-end callback (the present of the frame
// its render() calls opened), and the callback names the renderer. The canvas
// keeps it for its own life and calls it from every animateOnce(), so after the
// renderer's destruction it called through a freed renderer. Rounds:
//
//   1. a frame drawn, the renderer destroyed, five iterations of the canvas
//      loop: nothing may happen (the callback is gone, or does nothing);
//   2. a second renderer on the same canvas draws a frame, and the iterations
//      after it present: its callback is its own, not the dead one's;
//   3. a renderer disposed (VulkanRenderer::dispose) is as gone as a destroyed
//      one, until it is destroyed: the iterations go on.
//
// CTest runs it with the validation layer (it sets the variable itself, like
// VulkanFreedMesh_test): a frame left open or presented twice shows there.
//
// Plain exit-code program, like the other Vulkan tests here. Exits 42 (CTest
// "Skipped") when no Vulkan GPU is available. Headless: no window opens.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <cstdio>
#include <memory>
#include <string>

using namespace threepp;
using vktest::check;
using vktest::failures;
using vktest::kSkipCode;

namespace {

    constexpr int kW = 160, kH = 120;

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    vktest::setEnv("THREEPP_VULKAN_VALIDATION", "1");

    auto vk = vktest::openHeadlessVulkan("VulkanRendererLifetime_test", kW, kH);
    if (!vk) return kSkipCode;
    Canvas& canvas = *vk.canvas;

    Scene scene;
    scene.background = Color(0.05f, 0.06f, 0.08f);
    auto light = DirectionalLight::create(Color(1.f, 1.f, 1.f), 2.f);
    light->position.set(2.f, 5.f, 3.f);
    scene.add(light);
    auto ball = Mesh::create(SphereGeometry::create(1.f, 32, 24), MeshStandardMaterial::create());
    scene.add(ball);

    PerspectiveCamera camera(50.f, float(kW) / float(kH), 0.1f, 100.f);
    camera.position.set(0.f, 0.f, 4.f);
    camera.lookAt(Vector3(0.f, 0.f, 0.f));

    const auto settle = [](VulkanRenderer& r) {
        r.setDlss(false);
        r.setFsr(false);
    };
    const auto draw = [&](VulkanRenderer& r) { canvas.animateOnce([&] { r.render(scene, camera); }); };
    const auto drawn = [](VulkanRenderer& r) {
        const auto px = r.readRGBPixels();
        unsigned maxV = 0;
        for (const unsigned char v : px) maxV = v > maxV ? v : maxV;
        return !px.empty() && maxV > 60u;
    };

    const std::uint32_t errorsBefore = vulkan::validationErrorCount();

    std::printf("round 1: the renderer destroyed, the canvas animating\n");
    settle(*vk.renderer);
    for (int i = 0; i < 3; ++i) draw(*vk.renderer);
    check(drawn(*vk.renderer), "the first renderer draws");
    vk.renderer.reset();
    int iterations = 0, kept = 0;
    for (int i = 0; i < 5; ++i) {
        if (canvas.animateOnce([&] { ++iterations; })) ++kept;
    }
    check(iterations == 5 && kept == 5, "the canvas loop runs on with no renderer");

    std::printf("round 2: a second renderer on the same canvas\n");
    vk.renderer = std::make_unique<VulkanRenderer>(canvas);
    settle(*vk.renderer);
    for (int i = 0; i < 4; ++i) draw(*vk.renderer);
    check(drawn(*vk.renderer), "the second renderer draws");
    for (int i = 0; i < 3; ++i) check(canvas.animateOnce([] {}), "the loop goes on after a frame of the second renderer");

    std::printf("round 3: a disposed renderer\n");
    vk.renderer->dispose();
    iterations = 0;
    for (int i = 0; i < 5; ++i) canvas.animateOnce([&] { ++iterations; });
    check(iterations == 5, "the canvas loop runs on after dispose()");
    vk.renderer.reset();
    for (int i = 0; i < 3; ++i) canvas.animateOnce([&] { ++iterations; });
    check(iterations == 8, "and after the disposed renderer is destroyed");

    const std::uint32_t errors = vulkan::validationErrorCount() - errorsBefore;
    check(errors == 0, "no validation errors (" + std::to_string(errors) + ")");

    if (failures) {
        std::printf("FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
