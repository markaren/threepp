// VulkanCloudLayer_test: the cloud layer (setClouds) beyond its own pixels.
//
//   1. Its shadows lie where the sun puts them. The shadow map is read along the
//      sun ray through a point; read straight overhead, a deck 3 km up under a
//      sun at 45 degrees shaded the ground 3 km away from its clouds. The raster
//      picture of a plain is held against the path tracer, which follows the sun
//      ray itself.
//   2. A mirror shows the clouds it faces, as bright as they look directly.
//   3. A pane of glass shows the clouds behind it.
//   4. A closed deck hides the ground under it, with the denoiser on as with it
//      off. The denoised light is put on the picture after the clouds are, and
//      it was put on whole: the ground shone through the deck.
//
// The environment is nearly black, so what light 2 and 3 read is the clouds'.
//
// Twice: ray traced where the GPU can, and in the no-ray-tracing mode, where
// there is no path tracer for 1.
//
// Plain exit-code program like VulkanGolden_test; exits 42 (CTest "Skipped")
// without a Vulkan GPU.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace threepp;
using vktest::check;

namespace {

    constexpr int kW = 384, kH = 240;
    constexpr int kCell = 24;// a picture is compared as means over cells of this many pixels
    constexpr int kCols = kW / kCell, kRows = kH / kCell;

    double luminance(double r, double g, double b) { return 0.2126 * r + 0.7152 * g + 0.0722 * b; }

    // Linear luminance, the mean of each cell.
    template<class Pixel>
    std::vector<double> cells(Pixel&& pixel) {
        std::vector<double> out(static_cast<size_t>(kCols) * kRows, 0.0);
        for (int y = 0; y < kRows * kCell; ++y)
            for (int x = 0; x < kW; ++x)
                out[static_cast<size_t>(y / kCell) * kCols + x / kCell] += pixel(x, y) / (kCell * kCell);
        return out;
    }

    double correlation(const std::vector<double>& a, const std::vector<double>& b) {
        double ma = 0, mb = 0;
        for (size_t i = 0; i < a.size(); ++i) { ma += a[i]; mb += b[i]; }
        ma /= static_cast<double>(a.size());
        mb /= static_cast<double>(b.size());
        double ab = 0, aa = 0, bb = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            ab += (a[i] - ma) * (b[i] - mb);
            aa += (a[i] - ma) * (a[i] - ma);
            bb += (b[i] - mb) * (b[i] - mb);
        }
        return ab / std::sqrt(std::max(aa * bb, 1e-30));
    }

}// namespace

int main() {

    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto gpu = vktest::openHeadlessVulkan("VulkanCloudLayer_test", kW, kH);
    if (!gpu) return vktest::kSkipCode;
    Canvas& canvas = *gpu.canvas;
    VulkanRenderer& renderer = *gpu.renderer;
    vktest::pinNativeOutput(renderer);
    renderer.setBloomIntensity(0.f);
    renderer.toneMapping = ToneMapping::None;

    Scene scene;
    scene.environment = vktest::constantEnv(0.01f);
    scene.background = scene.environment;
    auto sun = DirectionalLight::create(0xffffff, 2.f);
    sun->position.set(1.f, std::sqrt(2.f), 1.f);// 45 degrees up
    scene.add(sun);

    PerspectiveCamera camera(60.f, static_cast<float>(kW) / kH, 0.5f, 60000.f);

    VulkanRenderer::CloudSettings deck;
    deck.wind = Vector3(0.f, 0.f, 0.f);
    deck.evolveSpeed = 0.f;

    const auto picture = [&] {
        for (int i = 0; i < 60; ++i) canvas.animateOnce([&] { renderer.render(scene, camera); });
        const auto rgb = renderer.readRGBPixels();
        return cells([&](int x, int y) {
            const size_t i = (static_cast<size_t>(y) * kW + x) * 3;
            return luminance(vktest::srgbByteToLinear(rgb[i]), vktest::srgbByteToLinear(rgb[i + 1]),
                             vktest::srgbByteToLinear(rgb[i + 2]));
        });
    };
    // The mean over the middle of the frame, 6 x 4 cells.
    const auto middle = [](const std::vector<double>& c) {
        double s = 0;
        for (int y = kRows / 2 - 2; y < kRows / 2 + 2; ++y)
            for (int x = kCols / 2 - 3; x < kCols / 2 + 3; ++x) s += c[static_cast<size_t>(y) * kCols + x];
        return s / 24.0;
    };
    char line[160];

    // 1. A plain under a broken deck 3 km up, from just below the deck.
    {
        const auto ground = MeshStandardMaterial::create();
        ground->color = Color(0.5f, 0.5f, 0.5f);
        ground->roughness = 1.f;
        auto plain = Mesh::create(PlaneGeometry::create(12000.f, 12000.f), ground);
        plain->rotation.x = -math::PI / 2;
        scene.add(plain);
        deck.coverage = 0.55f;
        deck.bottomY = 3000.f;
        deck.topY = 3800.f;
        renderer.setClouds(deck);
        camera.position.set(0.f, 2500.f, 0.f);
        camera.up.set(0.f, 0.f, -1.f);
        camera.lookAt(Vector3(0.f, 0.f, 0.f));
        const auto raster = picture();
        std::vector<float> traced;
        int w = 0, h = 0;
        if (renderer.rayTracingSupported() && renderer.pathTrace(scene, camera, 64, traced, w, h) && w == kW && h == kH) {
            const auto truth = cells([&](int x, int y) {
                const size_t i = (static_cast<size_t>(y) * kW + x) * 3;
                return luminance(traced[i], traced[i + 1], traced[i + 2]);
            });
            const double r = correlation(raster, truth);
            std::snprintf(line, sizeof line, "cloud shadows lie where the path tracer puts them: correlation %.3f (> 0.9)", r);
            check(r > 0.9, line);
        } else {
            std::printf("no path tracer here: shadow placement not checked\n");
        }
        scene.remove(*plain);
        camera.up.set(0.f, 1.f, 0.f);
    }

    // A bright, nearly closed deck under the same sky, 20 times the sun.
    deck.coverage = 0.8f;
    deck.bottomY = 600.f;
    deck.topY = 1400.f;
    sun->intensity = 40.f;
    double bare = 0.0;// the sky's own luminance, clouds off

    // 2. A mirror leaning back 22.5 degrees turns a level view 45 degrees up, behind the camera.
    {
        const auto mirror = MeshStandardMaterial::create();
        mirror->color = Color(1.f, 1.f, 1.f);
        mirror->roughness = 0.f;
        mirror->metalness = 1.f;
        auto glassless = Mesh::create(PlaneGeometry::create(20.f, 20.f), mirror);
        glassless->position.set(0.f, 2.f, -5.f);
        glassless->rotation.x = -math::PI / 8;
        scene.add(glassless);
        camera.position.set(0.f, 2.f, 0.f);
        camera.lookAt(Vector3(0.f, 2.f, -5.f));
        renderer.setClouds(std::nullopt);
        bare = middle(picture());
        renderer.setClouds(deck);
        const double seen = middle(picture());
        scene.remove(*glassless);
        camera.lookAt(Vector3(0.f, 7.f, 5.f));
        const double direct = middle(picture());
        std::snprintf(line, sizeof line, "a mirror shows the clouds: %.4f, seen directly %.4f, the sky without them %.4f", seen, direct, bare);
        check(std::abs(seen / direct - 1.0) < 0.25 && direct > 3.0 * bare, line);
    }

    // 3. A clear pane in front of the same sky.
    {
        camera.lookAt(Vector3(0.f, 5.f, -5.f));
        const double open = middle(picture());
        const auto glass = MeshPhysicalMaterial::create();
        glass->color = Color(1.f, 1.f, 1.f);
        glass->roughness = 0.f;
        glass->transmission = 1.f;
        glass->transparent = true;
        auto pane = Mesh::create(PlaneGeometry::create(6.f, 5.f), glass);
        pane->position.set(0.f, 5.f, -5.f);
        pane->lookAt(camera.position);
        scene.add(pane);
        const double through = middle(picture());
        std::snprintf(line, sizeof line, "a pane of glass shows the clouds behind it: %.4f, without the pane %.4f", through, open);
        check(std::abs(through / open - 1.0) < 0.25 && open > 3.0 * bare, line);
    }

    // 4. Red ground under a closed deck, from over it. Ambient light alone: no cloud shadow in play.
    {
        scene.remove(*sun);
        auto ambient = AmbientLight::create(0xffffff, 0.5f);
        scene.add(ambient);
        const auto red = MeshStandardMaterial::create();
        red->color = Color(1.f, 0.f, 0.f);
        red->roughness = 1.f;
        auto ground = Mesh::create(PlaneGeometry::create(60000.f, 60000.f), red);
        ground->rotation.x = -math::PI / 2;
        scene.add(ground);
        camera.position.set(0.f, 3000.f, 0.f);
        camera.up.set(0.f, 0.f, -1.f);
        camera.lookAt(Vector3(0.f, 0.f, 0.f));
        deck.coverage = 1.f;
        deck.density = 2.f;
        // Red less green: the ground's light alone, the cloud's is grey.
        const auto groundLight = [&] {
            for (int i = 0; i < 60; ++i) canvas.animateOnce([&] { renderer.render(scene, camera); });
            const auto rgb = renderer.readRGBPixels();
            double s = 0.0;
            int n = 0;
            for (int y = kH / 3; y < kH * 2 / 3; ++y)
                for (int x = kW / 3; x < kW * 2 / 3; ++x, ++n) {
                    const size_t i = (static_cast<size_t>(y) * kW + x) * 3;
                    s += vktest::srgbByteToLinear(rgb[i]) - vktest::srgbByteToLinear(rgb[i + 1]);
                }
            return s / n;
        };
        for (const bool denoise : {true, false}) {
            renderer.setDenoise(denoise);
            renderer.setClouds(std::nullopt);
            const double open = groundLight();
            renderer.setClouds(deck);
            const double through = groundLight();
            std::snprintf(line, sizeof line, "a closed deck hides the ground, denoiser %s: %.4f of %.4f comes through",
                          denoise ? "on" : "off", through, open);
            check(open > 0.05 && through < 0.15 * open, line);
        }
    }

    std::exit(vktest::failures == 0 ? 0 : 1);
}
