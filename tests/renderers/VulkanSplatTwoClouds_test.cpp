// VulkanSplatTwoClouds_test: a splat cloud that does not fit the tile-expansion
// budget gets the budget grown, also when another cloud is drawn after it.
//
// Every cloud is expanded into (splat, tile) pairs in one shared scratch, whose
// budget grows when a frame reports pairs that did not fit. The report has to
// cover every cloud the frame drew: when it was the last cloud's alone, a small
// cloud drawn after an over-budget one reported a shortfall of 0, the budget
// never grew, and the big cloud stayed truncated (splats missing from tiles)
// with nothing logged. Rounds:
//
//   1. a big cloud (orange, more pairs than its splat count buys) and a small
//      one (blue) after it in the scene: the big cloud's coverage after a few
//      dozen frames;
//   2. the small cloud removed: the big cloud is the last one drawn, so its
//      shortfall is seen either way; its coverage there is the reference, and
//      round 1 has to reach it.
//
// Plain exit-code program, like the other Vulkan tests here. Exits 42 (CTest
// "Skipped") when no Vulkan GPU is available. Headless: no window opens.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/objects/SplatCloud.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/splats/SplatData.hpp"

#include "vulkan_test_util.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    using vktest::check;
    using vktest::failures;

    // Pixels materially brighter than the dark background and orange-ish: the big cloud.
    long coverage(const std::vector<unsigned char>& img) {
        long n = 0;
        for (size_t i = 0; i + 2 < img.size(); i += 3)
            if (img[i] > 70 && img[i] > img[i + 2] + 25) ++n;
        return n;
    }

    std::shared_ptr<SplatCloud> makeCloud(size_t count, unsigned seed, const Vector3& extent,
                                          float minScale, float maxScale, const Vector3& color) {
        SplatGenerator::Options o;
        o.count      = count;
        o.seed       = seed;
        o.shDegree   = 0;
        o.extent     = extent;
        o.minScale   = minScale;
        o.maxScale   = maxScale;
        o.anisotropy = 1.5f;
        o.minOpacity = 0.7f;
        o.maxOpacity = 0.95f;
        auto data = SplatGenerator::generate(o);
        for (size_t i = 0; i < data.count(); ++i) data.setDcColor(i, color);
        return SplatCloud::create(data);
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    constexpr int kW = 160, kH = 120;
    auto vk = vktest::openHeadlessVulkan("VulkanSplatTwoClouds_test", kW, kH);
    if (!vk) return vktest::kSkipCode;
    Canvas& canvas    = *vk.canvas;
    VulkanRenderer& r = *vk.renderer;

    Scene scene;
    scene.background = Color(0.02f, 0.02f, 0.03f);

    // Big splats: each covers many 16 px tiles, several times the pairs per
    // splat the budget starts from.
    auto big = makeCloud(300, 4242u, Vector3{2.4f, 1.6f, 0.4f}, 0.15f, 0.25f, Vector3{0.95f, 0.35f, 0.10f});
    scene.add(big);
    // Few, tiny splats off to the side: well inside the budget, and fewer
    // splats than the big cloud, so they do not raise it either.
    auto small = makeCloud(40, 77u, Vector3{0.3f, 0.3f, 0.3f}, 0.01f, 0.02f, Vector3{0.10f, 0.30f, 0.95f});
    small->position.set(2.5f, 1.5f, 0.f);
    scene.add(small);

    PerspectiveCamera camera(50.f, static_cast<float>(kW) / kH, 0.1f, 100.f);
    camera.position.set(0.f, 0.f, 5.f);
    camera.lookAt(Vector3());

    const auto frames = [&](int n) {
        for (int i = 0; i < n; ++i) canvas.animateOnce([&] { r.render(scene, camera); });
    };

    std::printf("round 1: the big cloud, then the small one\n");
    frames(40);
    const long both = coverage(r.readRGBPixels());

    std::printf("round 2: the big cloud alone\n");
    scene.remove(*small);
    frames(40);
    const long alone = coverage(r.readRGBPixels());

    check(alone > 1000, "the big cloud alone draws (" + std::to_string(alone) + " px)");
    check(both * 10 >= alone * 9, "with a small cloud drawn after it, the big cloud is whole (" +
                                          std::to_string(both) + " px of " + std::to_string(alone) + ")");

    std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
