// VulkanFastSwitch_test: setFastMode while a window draws, without Ray Reconstruction and with it. The frames go on in the old mode
// until the kernels of the new one are compiled on worker threads, and then no frame is left to compile one itself: the
// kernels asked for ahead are the ones the first frame of the new mode draws with. With a pipeline cache of its own, empty:
// from a full one a program has every kernel at its start, and no switch has anything to wait for.
//
// Plain exit-code program. Exits 42 (CTest "Skipped") without a Vulkan GPU that traces rays.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/utils/Log.hpp"
#include "vulkan_test_util.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <thread>

using namespace threepp;
using vktest::check;

int main() {

    std::setvbuf(stdout, nullptr, _IONBF, 0);
    vktest::setEnv("THREEPP_VK_SHADE_BACKGROUND", "1");// as with a window
    const auto cache = std::filesystem::temp_directory_path() /
                       ("threepp_fast_switch_" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()));
    vktest::setEnv("THREEPP_VK_PIPELINE_CACHE_DIR", cache.string().c_str());
    log::setLevel("vulkan.shade", log::Level::Debug);
    std::atomic<int> here{0};// kernels a frame made itself, from the cache or not
    log::setSink([&](const log::Record& r) {
        if (!r.message.starts_with("deferred_shade key=") || r.message.find(" on a worker thread") != std::string_view::npos) return;
        ++here;
        std::printf("    %.*s\n", static_cast<int>(r.message.size()), r.message.data());
    });

    auto vulkan = vktest::openHeadlessVulkan("VulkanFastSwitch_test", 320, 240);
    if (!vulkan) return vktest::kSkipCode;
    auto& renderer = *vulkan.renderer;
    if (!renderer.rayTracingSupported()) {
        std::printf("[skip] this device traces no rays\n");
        return vktest::kSkipCode;
    }
    Scene scene;
    auto sky = vktest::constantEnv(0.4f);
    scene.environment = sky;
    scene.background = sky;
    auto sun = DirectionalLight::create(Color(1.f, 1.f, 1.f), 2.f);
    sun->position.set(1.f, 2.f, 1.f);
    scene.add(sun);
    for (int i = 0; i < 2; ++i) {
        auto m = MeshStandardMaterial::create();
        m->roughness = i == 0 ? 0.9f : 0.2f;// a matte one and a glossy one
        m->metalness = i == 0 ? 0.f : 1.f;
        auto mesh = Mesh::create(BoxGeometry::create(1.f, 1.f, 1.f), m);
        mesh->position.x = 1.5f * static_cast<float>(i) - 0.75f;
        scene.add(mesh);
    }
    PerspectiveCamera camera(50.f, 4.f / 3.f, 0.1f, 100.f);
    camera.position.set(0.f, 1.f, 4.f);
    camera.lookAt({0.f, 0.f, 0.f});

    // Frames until the mode is the one asked for, five minutes at most, and some after.
    const auto frames = [&](int n) {
        for (int i = 0; i < n; ++i) renderer.render(scene, camera);
    };
    const auto until = [&](const auto& there) {// the frames drawn before it was so
        const auto t0 = std::chrono::steady_clock::now();
        int        waited = 0;
        do {
            frames(1);
            if (there()) break;
            ++waited;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        } while (std::chrono::steady_clock::now() - t0 < std::chrono::minutes(5));
        return waited;
    };
    const auto to = [&](bool fast, const char* name) {
        std::printf("\n%s\n", name);
        renderer.setFastMode(fast);
        here = 0;
        const int waited = until([&] { return renderer.fastModeActive() == fast; });
        frames(20);
        std::printf("  %d frames in the old mode\n", waited);
        check(renderer.fastModeActive() == fast, "the mode is taken up");
        check(here == 0, "no frame made a kernel itself (" + std::to_string(here.load()) + ")");
    };
    for (const bool rr : {true, false}) {// (without DLSS both are the same)
        renderer.setFastMode(false);
        renderer.setDlssRayReconstruction(rr);
        std::printf("\n=== %s Ray Reconstruction\n", rr ? "with" : "without");
        frames(20);
        const bool runs = rr && renderer.dlssRayReconstructionAvailable();
        const int waited = until([&] { return !renderer.fastModeActive() && renderer.dlssRayReconstruction() == runs; });
        std::printf("  %d frames until it is so\n", waited);
        check(!renderer.fastModeActive() && renderer.dlssRayReconstruction() == runs,
              std::string("begins in the default mode, Ray Reconstruction ") + (runs ? "on" : "off"));
        to(true, "into the fast mode");
        to(false, "out of it");
        to(true, "and in again");
    }
    (void) renderer.readRGBPixels();
    log::setSink({});
    vulkan.renderer.reset();// saves its cache as it goes
    vulkan.canvas.reset();
    std::error_code ec;
    std::filesystem::remove_all(cache, ec);

    std::printf("\n%s (%d failed)\n", vktest::failures == 0 ? "PASSED" : "FAILED", vktest::failures);
    return vktest::failures == 0 ? 0 : 1;
}
