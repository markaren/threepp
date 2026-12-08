// VulkanConstructFailure_test: a VulkanRenderer whose construction fails throws,
// releases what it had made, and leaves the process able to make one that works.
//
// The renderer's context is made in steps (instance, debug messenger, surface,
// device, pipeline cache, allocator, swapchain). A step that throws leaves the
// object unconstructed, so its destructor never runs; the steps before it have
// to be undone on the way out, or a caller that catches the error and falls
// back to something else keeps an instance and a device alive for good. The
// failure used here is one the code already rejects: a headless canvas larger
// than the device's largest storage image, which the context's last step (the
// offscreen image ring) refuses after every other step has run. Rounds:
//
//   1. three such canvases: each renderer construction throws that error;
//   2. a renderer on an ordinary headless canvas then draws;
//   3. no validation error over the whole run (an undo in the wrong order, a
//      device destroyed with children alive, shows there).
//
// Where the device takes the size (a headless surface clamps it instead of
// refusing it) there is no failure to test: the program says so and skips.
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
#include <exception>
#include <memory>
#include <string>

using namespace threepp;
using vktest::check;
using vktest::failures;
using vktest::kSkipCode;

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    vktest::setEnv("THREEPP_VULKAN_VALIDATION", "1");

    const std::uint32_t errorsBefore = vulkan::validationErrorCount();

    std::printf("round 1: a headless canvas no storage image can hold\n");
    for (int attempt = 0; attempt < 3; ++attempt) {
        std::string what;
        bool made = false;
        try {
            Canvas canvas(Canvas::Parameters().title("VulkanConstructFailure_test").size(100000, 16).vsync(false).headless(true));
            VulkanRenderer renderer(canvas);
            made = true;
        } catch (const std::exception& e) {
            what = e.what();
        }
        if (made) {
            std::printf("[skip] this device takes a 100000x16 headless canvas: no construction failure to test\n");
            return kSkipCode;
        }
        if (what.find("headless canvas") == std::string::npos) {
            std::printf("[skip] construction failed before the size was checked (no Vulkan GPU?): %s\n",
                        what.c_str());
            return kSkipCode;
        }
        check(true, "construction " + std::to_string(attempt + 1) + " throws: " + what);
    }

    std::printf("round 2: an ordinary headless canvas\n");
    auto vk = vktest::openHeadlessVulkan("VulkanConstructFailure_test", 160, 120);
    check(static_cast<bool>(vk), "a renderer is made after the failed ones");
    if (vk) {
        VulkanRenderer& r = *vk.renderer;
        r.setDlss(false);
        r.setFsr(false);

        Scene scene;
        scene.background = Color(0.05f, 0.06f, 0.08f);
        auto light = DirectionalLight::create(Color(1.f, 1.f, 1.f), 2.f);
        light->position.set(2.f, 5.f, 3.f);
        scene.add(light);
        scene.add(Mesh::create(SphereGeometry::create(1.f, 32, 24), MeshStandardMaterial::create()));

        PerspectiveCamera camera(50.f, 160.f / 120.f, 0.1f, 100.f);
        camera.position.set(0.f, 0.f, 4.f);
        camera.lookAt(Vector3(0.f, 0.f, 0.f));

        for (int i = 0; i < 4; ++i) vk.canvas->animateOnce([&] { r.render(scene, camera); });
        const auto px = r.readRGBPixels();
        unsigned maxV = 0;
        for (const unsigned char v : px) maxV = v > maxV ? v : maxV;
        check(!px.empty() && maxV > 60u, "it draws (brightest channel " + std::to_string(maxV) + ")");
    }

    std::printf("round 3: validation\n");
    const std::uint32_t errors = vulkan::validationErrorCount() - errorsBefore;
    check(errors == 0, "no validation errors (" + std::to_string(errors) + ")");

    if (failures) {
        std::printf("FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
