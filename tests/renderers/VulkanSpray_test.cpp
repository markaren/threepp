// VulkanSpray_test: thrown water (ParticleField::Spray), measured by the count the renderer reads back and in the picture.
//
//   a line that throws fills the air at its rate, above it and not beside it;
//   what it threw falls back on the water and is gone, and the picture is then the empty one again;
//   a run on a pinned clock is the same every time;
//   what is thrown at a panel stays on the side it came from, and without the panel goes on.
//
// CTest runs it under strict validation (tests/renderers/CMakeLists.txt): the solver is a dozen passes over device
// addresses, and the barriers between them are what the layer can see.
//
// Plain exit-code program, like the other Vulkan tests here. Exits 42 (CTest "Skipped") when no Vulkan GPU is available.
// Headless: no window opens.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/objects/ParticleField.hpp"
#include "threepp/scenes/Scene.hpp"

#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kW = 256, kH = 192;

    using vktest::check;
    using vktest::failures;

    // The mean brightness (0..255) of a part of the picture given in shares of it.
    double mean(const std::vector<unsigned char>& im, double x0, double x1, double y0, double y1) {
        if (im.size() < std::size_t(kW) * kH * 3) return -1;
        double sum = 0;
        int    n   = 0;
        for (int y = int(y0 * kH); y < int(y1 * kH); ++y)
            for (int x = int(x0 * kW); x < int(x1 * kW); ++x) {
                const std::size_t i = (std::size_t(y) * kW + x) * 3;
                sum += (im[i] + im[i + 1] + im[i + 2]) / 3.;
                ++n;
            }
        return sum / std::max(n, 1);
    }

    std::string num(double v) {
        char b[32];
        std::snprintf(b, sizeof(b), "%.1f", v);
        return b;
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto vk = vktest::openHeadlessVulkan("VulkanSpray_test", kW, kH);
    if (!vk) return vktest::kSkipCode;
    Canvas&         canvas = *vk.canvas;
    VulkanRenderer& r      = *vk.renderer;
    vktest::pinNativeOutput(r);

    Scene scene;
    scene.background  = Color(0.f, 0.f, 0.f);
    scene.environment = vktest::constantEnv(0.6f);
    PerspectiveCamera camera(50.f, float(kW) / kH, 0.1f, 100.f);
    camera.position.set(0.f, 2.f, 8.f);
    camera.lookAt(Vector3(0.f, 2.f, 0.f));

    auto field = ParticleField::createSpray(60'000);
    scene.add(field);
    auto& spray         = field->spray();
    spray.waterLevel    = 0.f;
    spray.turbulence    = 0.f;
    spray.gusts         = 0.f;
    spray.focus         = Vector3(0.f, 2.f, 0.f);
    spray.lightExtent.set(8.f, 8.f, 8.f);

    double     now   = 0.;
    const auto frame = [&] {
        r.setSimTime(now);
        canvas.animateOnce([&] { r.render(scene, camera); });
        now += 1. / 60.;
    };
    const auto frames = [&](int n) { for (int i = 0; i < n; ++i) frame(); };

    frames(6);
    const auto empty = r.readRGBPixels();
    check(r.sprayParcels(*field) == 0, "a spray that nothing throws has no parcels");

    // A fountain: a hand's breadth of line throwing straight up at 6 m/s.
    std::printf("a line that throws upward\n");
    ParticleField::Spray::Source up;
    up.a.set(-0.1f, 0.05f, 0.f);
    up.b.set(0.1f, 0.05f, 0.f);
    up.velocity.set(0.f, 6.f, 0.f);
    up.velocityB = up.velocity;
    up.rate      = 12'000.f;
    up.water     = 0.004f;
    spray.sources = {up};
    frames(38);// 0.6 s: its first are still in the air
    const auto thrown = r.sprayParcels(*field);
    const auto jet    = r.readRGBPixels();
    check(thrown > 5'500 && thrown < 7'700, "after 0.6 s about 0.6 x 12'000 parcels are up: " + std::to_string(thrown));
    const double mid = mean(jet, 0.46, 0.54, 0.35, 0.70), side = mean(jet, 0.05, 0.25, 0.10, 0.70);
    check(mid > 60. && side < 2., "bright over the line (" + num(mid) + "), dark beside it (" + num(side) + ")");

    std::printf("the same run again\n");
    field->resetSpray();
    spray.sources.clear();
    frames(6);
    check(r.sprayParcels(*field) == 0, "a reset leaves nothing in the air");
    const auto again = [&] {
        field->resetSpray();
        now = 100.;
        spray.sources = {up};
        frames(30);
        return r.readRGBPixels();
    };
    const auto one   = again();
    const auto count = r.sprayParcels(*field);
    const auto two   = again();
    int        worst = 0;
    for (std::size_t i = 0; i < one.size() && i < two.size(); ++i) worst = std::max(worst, std::abs(int(one[i]) - int(two[i])));
    check(count == r.sprayParcels(*field) && count > 0, "as many parcels: " + std::to_string(count) + " and " + std::to_string(r.sprayParcels(*field)));
    check(worst <= 2, "and the same picture (worst difference " + std::to_string(worst) + " of 255)");

    std::printf("it falls back\n");
    spray.sources.clear();
    frames(300);// 5 s: past the longest life
    check(r.sprayParcels(*field) == 0, "nothing is left in the air: " + std::to_string(r.sprayParcels(*field)));
    const auto after = r.readRGBPixels();
    worst            = 0;
    for (std::size_t i = 0; i < empty.size() && i < after.size(); ++i) worst = std::max(worst, std::abs(int(empty[i]) - int(after[i])));
    check(worst <= 1, "and the picture is the empty one (worst difference " + std::to_string(worst) + ")");

    // Thrown level to the right at 9 m/s, from 3 m up, with and without a wall a metre off the middle.
    std::printf("a wall in its way\n");
    ParticleField::Spray::Source across = up;
    across.a.set(-2.5f, 3.0f, -0.1f);
    across.b.set(-2.5f, 3.0f, 0.1f);
    across.velocity.set(9.f, 0.f, 0.f);
    across.velocityB = across.velocity;
    ParticleField::Spray::Panel wall;
    wall.centre.set(1.f, 2.f, 0.f);
    wall.u.set(0.f, 3.f, 0.f);
    wall.v.set(0.f, 0.f, 3.f);
    const auto past = [&](bool walled) {
        field->resetSpray();
        spray.panels.clear();
        if (walled) spray.panels = {wall};
        spray.sources = {across};
        frames(40);
        const auto im = r.readRGBPixels();
        spray.sources.clear();
        return std::pair{mean(im, 0.25, 0.55, 0.20, 0.60), mean(im, 0.70, 0.95, 0.15, 0.85)};
    };
    const auto [openNear, openFar] = past(false);
    const auto [wallNear, wallFar] = past(true);
    check(openFar > 4., "without it there is spray to the right of where it would stand (" + num(openFar) + ")");
    check(wallFar < 0.3, "with it there is none (" + num(wallFar) + ")");
    check(wallNear > 0.7 * openNear && wallNear > 4., "and as much before it as there was (" + num(openNear) + ", " + num(wallNear) + ")");

    std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
