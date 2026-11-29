// VulkanViewSplatsRepeat_test: setViewSplats(view, true) asked again and again
// costs nothing, and a view refused a splat target says so once.
//
// A secondary view claims one of the splat pass's target slots (three of them)
// at the next frame boundary, behind a vkDeviceWaitIdle. The setter used to ask
// for that boundary work on every call made while the view held no target, so
// an application that sets the flag every frame (it is cheap to say, and many
// do) paid a device wait at every frame begin and, with the slots all taken,
// a warning at every frame too. Rounds:
//
//   1. three views take the three slots and draw the cloud;
//   2. a fourth asks, every frame for thirty frames: one warning in all (the
//      warnings are counted through the log sink; the device waits have no
//      counter to read), it has no splats meanwhile;
//   3. one of the three is removed: the fourth, still asking, takes the freed
//      slot and draws the cloud;
//   4. no validation errors.
//
// Plain exit-code program, like the other Vulkan tests here. Exits 42 (CTest
// "Skipped") when no Vulkan GPU is available. Headless: no window opens.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/objects/SplatCloud.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/splats/SplatData.hpp"
#include "threepp/utils/Log.hpp"

#include "vulkan_test_util.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    using vktest::check;
    using vktest::failures;

    std::vector<std::string> gLines;

    int linesAbout(const std::string& what) {
        int n = 0;
        for (const auto& l : gLines)
            if (l.find(what) != std::string::npos) ++n;
        return n;
    }

    // Pixels materially brighter than the dark background and orange-ish: the cloud.
    long coverage(const std::vector<unsigned char>& img) {
        long n = 0;
        for (size_t i = 0; i + 2 < img.size(); i += 3)
            if (img[i] > 70 && img[i] > img[i + 2] + 25) ++n;
        return n;
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    vktest::setEnv("THREEPP_VULKAN_VALIDATION", "1");

    constexpr int kW = 160, kH = 120;
    auto vk = vktest::openHeadlessVulkan("VulkanViewSplatsRepeat_test", kW, kH);
    if (!vk) return vktest::kSkipCode;
    Canvas& canvas    = *vk.canvas;
    VulkanRenderer& r = *vk.renderer;

    log::setSink([](const log::Record& rec) {
        gLines.emplace_back(rec.message);
        std::fprintf(stderr, "[%.*s] %.*s\n", int(rec.category.size()), rec.category.data(),
                     int(rec.message.size()), rec.message.data());
    });

    Scene scene;
    scene.background = Color(0.02f, 0.02f, 0.03f);

    SplatGenerator::Options o;
    o.count      = 20000;
    o.seed       = 4242u;
    o.shDegree   = 0;
    o.extent.set(1.2f, 0.8f, 1.2f);
    o.minScale   = 0.05f;
    o.maxScale   = 0.10f;
    o.minOpacity = 0.6f;
    o.maxOpacity = 0.95f;
    auto data = SplatGenerator::generate(o);
    for (size_t i = 0; i < data.count(); ++i) data.setDcColor(i, Vector3{0.95f, 0.35f, 0.10f});
    scene.add(SplatCloud::create(data));

    PerspectiveCamera camera(50.f, static_cast<float>(kW) / kH, 0.1f, 100.f);
    camera.position.set(0.f, 0.f, 5.f);
    camera.lookAt(Vector3());
    PerspectiveCamera viewCam(50.f, 4.f / 3.f, 0.1f, 100.f);
    viewCam.position.set(0.f, 0.f, 5.f);
    viewCam.lookAt(Vector3());

    const auto frames = [&](int n) {
        for (int i = 0; i < n; ++i) canvas.animateOnce([&] { r.render(scene, camera); });
    };
    const std::uint32_t errorsBefore = vulkan::validationErrorCount();

    frames(10);

    std::printf("round 1: three views take the three slots\n");
    uint32_t views[3];
    for (auto& v : views) {
        v = r.addView(viewCam, 160, 120);
        check(v != 0, "addView returned a handle");
        check(r.setViewSplats(v, true), "setViewSplats");
    }
    frames(10);
    for (const auto v : views) {
        const long c = coverage(r.readViewRGBPixels(v));
        check(c > 200, "view " + std::to_string(v) + " draws the cloud (" + std::to_string(c) + " px)");
    }
    check(linesAbout("no free splat target") == 0, "and nothing was said about a slot");

    std::printf("round 2: a fourth view asks every frame\n");
    const uint32_t fourth = r.addView(viewCam, 160, 120);
    check(fourth != 0, "addView returned a handle");
    bool accepted = true;
    for (int i = 0; i < 30; ++i) {
        accepted = r.setViewSplats(fourth, true) && accepted;
        frames(1);
    }
    check(accepted, "setViewSplats accepts every ask");
    check(r.viewSplats(fourth), "the flag stays set");
    check(linesAbout("no free splat target") == 1,
          "thirty asks, one warning (" + std::to_string(linesAbout("no free splat target")) + ")");
    check(coverage(r.readViewRGBPixels(fourth)) < 50, "and it draws no splats meanwhile");

    std::printf("round 3: a slot is freed\n");
    check(r.removeView(views[0]), "removeView");
    for (int i = 0; i < 3; ++i) {
        (void) r.setViewSplats(fourth, true);
        frames(2);
    }
    const long took = coverage(r.readViewRGBPixels(fourth));
    check(took > 200, "the fourth takes the freed slot and draws the cloud (" + std::to_string(took) + " px)");
    check(linesAbout("no free splat target") == 1, "with no further warning");

    const std::uint32_t errors = vulkan::validationErrorCount() - errorsBefore;
    check(errors == 0, "no validation errors (" + std::to_string(errors) + ")");

    log::setSink({});
    std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
