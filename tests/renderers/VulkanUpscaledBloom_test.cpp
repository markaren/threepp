// VulkanUpscaledBloom_test: on an upscaler path the bloom holds still when the
// camera does, because it is built from the upscaled picture.
//
// It used to be built from the render-resolution frame before the upscaler. That
// frame is jittered, so a small highlight covers more pixels on some jitter
// phases than on others, and its glow came and went on a fixed rhythm over a
// picture that the upscaler held steady.
//
// Small bright squares on black, at render scale 0.5, through each upscaler the
// build and the GPU have: three and a half render pixels across, so every
// upscaler keeps them, and three or four of the jittered pixels along each side
// from one frame to the next. Read: the light in a ring round each square (its
// glow, not the square), frame by frame, with the bloom on and off. The bloom
// must light the rings and must not set them flickering.
//
// Plain exit-code program like VulkanGolden_test; exits 42 (CTest "Skipped")
// without a Vulkan GPU, or with neither DLSS nor FSR.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace threepp;
using vktest::check;

namespace {

    constexpr int kW = 640, kH = 400;
    constexpr float kScale = 0.5f;
    constexpr int kSettleFrames = 96, kReadFrames = 48;
    constexpr float kFov = 40.f, kDistance = 10.f;
    constexpr float kSquare = 3.5f;             // a square's side, in render pixels
    constexpr int kRingFrom = 9, kRingTo = 22;  // display pixels from a square's centre

    struct Ring {
        double mean = 0.0; // linear luminance, over the rings and the frames
        double swing = 0.0;// standard deviation over the frames, averaged over the rings
    };

}// namespace

int main() {

    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto gpu = vktest::openHeadlessVulkan("VulkanUpscaledBloom_test", kW, kH);
    if (!gpu) return vktest::kSkipCode;
    Canvas& canvas = *gpu.canvas;
    VulkanRenderer& renderer = *gpu.renderer;

    // The upscaler paths to read. FSR's context is only made once DLSS steps aside.
    const bool haveDlss = renderer.dlssAvailable();
    const bool haveRr = haveDlss && renderer.dlssRayReconstructionAvailable();
    renderer.setDlss(false);
    const bool haveFsr = renderer.fsrAvailable();
    if (!haveDlss && !haveFsr) {
        std::printf("[skip] neither DLSS nor FSR: no upscaler path to test\n");
        return vktest::kSkipCode;
    }
    const struct {
        const char* name;
        bool available, dlss, rr;
    } paths[] = {{"DLSS with ray reconstruction", haveRr, true, true},
                 {"DLSS super resolution", haveDlss, true, false},
                 {"FSR", haveFsr, false, false}};

    renderer.setRenderScale(kScale);
    renderer.setAutoExposure(false);
    renderer.toneMapping = ToneMapping::None;
    renderer.toneMappingExposure = 1.0f;
    renderer.setBloomThreshold(1.0f);
    renderer.setBloomClamp(0.f);

    Scene scene;
    scene.background = Color(0.f, 0.f, 0.f);

    PerspectiveCamera camera(kFov, static_cast<float>(kW) / kH, 0.1f, 100.f);
    camera.position.set(0, 0, kDistance);
    camera.lookAt(Vector3{0, 0, 0});
    camera.updateMatrixWorld();

    // One render pixel's width at the squares.
    const float px = 2.f * kDistance * std::tan(math::degToRad(kFov) * 0.5f) / (kH * kScale);
    const auto glow = MeshStandardMaterial::create();
    glow->color = Color(0.f, 0.f, 0.f);
    glow->roughness = 1.f;
    glow->emissive = Color(1.f, 1.f, 1.f);
    glow->emissiveIntensity = 40.f;
    const auto geometry = PlaneGeometry::create(kSquare * px, kSquare * px);
    std::vector<std::shared_ptr<Mesh>> squares;
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 5; ++i) {
            auto m = Mesh::create(geometry, glow);
            // Each at its own place within the pixel grid.
            const float k = static_cast<float>(j * 5 + i);
            m->position.set((i - 2) * 1.25f + px * std::fmod(0.37f * k, 1.f),
                            (j - 1) * 1.55f + px * std::fmod(0.61f * k, 1.f), 0.f);
            scene.add(m);
            renderer.setEmissiveCastsLight(*m, false);
            squares.push_back(m);
        }
    }

    int frame = 0;
    const auto render = [&] {
        renderer.setSimTime(frame++ / 60.0);
        canvas.animateOnce([&] { renderer.render(scene, camera); });
    };

    const auto read = [&](float bloom) {
        renderer.setBloomIntensity(bloom);
        renderer.resetTemporalHistory();
        for (int i = 0; i < kSettleFrames; ++i) render();
        std::vector<std::vector<double>> series(squares.size());
        for (int f = 0; f < kReadFrames; ++f) {
            render();
            const auto rgb = renderer.readRGBPixels();
            for (size_t s = 0; s < squares.size(); ++s) {
                Vector3 p = squares[s]->position;
                p.project(camera);
                const int cx = static_cast<int>((p.x + 1.f) * 0.5f * kW);
                const int cy = static_cast<int>((1.f - p.y) * 0.5f * kH);
                double sum = 0.0;
                int n = 0;
                for (int y = cy - kRingTo; y <= cy + kRingTo; ++y) {
                    for (int x = cx - kRingTo; x <= cx + kRingTo; ++x) {
                        const int d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
                        if (d2 < kRingFrom * kRingFrom || d2 > kRingTo * kRingTo || x < 0 || y < 0 || x >= kW || y >= kH) continue;
                        const size_t i = (static_cast<size_t>(y) * kW + x) * 3;
                        sum += 0.2126 * vktest::srgbByteToLinear(rgb[i]) + 0.7152 * vktest::srgbByteToLinear(rgb[i + 1]) +
                               0.0722 * vktest::srgbByteToLinear(rgb[i + 2]);
                        ++n;
                    }
                }
                series[s].push_back(sum / n);
            }
        }
        Ring out;
        for (const auto& s : series) {
            double mean = 0.0, var = 0.0;
            for (double v : s) mean += v / s.size();
            for (double v : s) var += (v - mean) * (v - mean) / s.size();
            out.mean += mean / series.size();
            out.swing += std::sqrt(var) / series.size();
        }
        return out;
    };

    const std::uint32_t errorsBefore = vulkan::validationErrorCount();
    char line[256];
    for (const auto& path : paths) {
        if (!path.available) {
            std::printf("[note] %s is not available: its path is not checked\n", path.name);
            continue;
        }
        renderer.setDlss(path.dlss);
        renderer.setFsr(!path.dlss);
        renderer.setDlssRayReconstruction(path.rr);
        const Ring off = read(0.f);
        const Ring on = read(1.0f);
        const bool took = path.dlss ? renderer.dlss() && renderer.dlssRayReconstruction() == path.rr : renderer.fsr();
        std::snprintf(line, sizeof line, "%s drew the frames", path.name);
        check(took, line);
        const double lit = on.mean - off.mean;
        const double added = on.swing - off.swing;
        std::printf("[info] %s: ring %.5f without bloom (swing %.6f), %.5f with it (swing %.6f)\n", path.name, off.mean,
                    off.swing, on.mean, on.swing);
        std::snprintf(line, sizeof line, "%s: the bloom lights the rings (adds %.5f)", path.name, lit);
        check(lit > 0.02, line);
        std::snprintf(line, sizeof line, "%s: what the bloom adds holds still (swing %.1f %% of it)", path.name,
                      lit > 0.0 ? 100.0 * added / lit : 0.0);
        check(added < 0.05 * lit, line);
    }

    if (!vulkan::validationActive()) {
        std::printf("[note] no validation layer (THREEPP_VULKAN_VALIDATION=1 asks for it): the zero-error\n"
                    "       assertion is skipped\n");
    } else {
        check(vulkan::validationErrorCount() == errorsBefore, "no validation errors");
    }
    for (const auto& m : renderer.renderGraphDiagnostics()) std::printf("  [graph] %s\n", m.c_str());
    check(renderer.renderGraphDiagnosticCount() == 0, "no render-graph diagnostics");

    std::printf("%s (%d failure%s)\n", vktest::failures == 0 ? "PASS" : "FAIL", vktest::failures,
                vktest::failures == 1 ? "" : "s");
    return vktest::failures == 0 ? 0 : 1;
}
