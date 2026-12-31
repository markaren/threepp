// White-furnace IBL energy-conservation check for the deferred VulkanRenderer
// (env-only).
//
// A diffuse-white sphere (albedo=1, metalness=0, roughness=1) sits alone in a
// constant-radiance environment (scene.environment = (1,1,1) everywhere). For
// a Lambertian surface with albedo 1 lit by uniform Le=1 over the hemisphere:
//
//     L_o = (ρ/π) · ∫ L_i cos θ dω = (1/π) · Le · π = Le = 1.0
//
// So every pixel covering the sphere must read exactly 1.0. Any deviation is an
// energy gain or loss in the renderer's IBL / diffuse-integration path. The
// white furnace is the canonical energy-conservation check.
//
// Tonemap=None + outputColorSpace=Linear → readback bytes are raw linear, so
// 1.0 ↔ 255. Readback uses the renderer's scene-capture buffer
// (setSceneCaptureEnabled / readSceneRGBPixels): the post-TAA, *pre-overlay*
// swapchain image, so the measurement is never contaminated by the UI.
//
// Notes on the deferred VulkanRenderer:
//   • No `frameCount()` accessor — we track accumulated frames ourselves
//     (reset on camera move / material change; the renderer resets its own GI
//     accumulation internally on the same events).
//   • Clean readback via scene capture instead of an offscreen RenderTarget +
//     fullscreen preview quad.
//   • Runtime material edits propagate via Material::needsUpdate() (the
//     renderer re-uploads on a material->version() bump) — Vulkan has no
//     markDirty() and needs none.

#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/textures/Texture.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    template<class... Args>
    std::string format(const char* fmt, Args... args) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), fmt, args...);
        return buf;
    }

    // Green within 1 %, yellow within 5 %, red beyond.
    std::string deviationColor(float devPct) {
        return std::abs(devPct) < 1.f ? "#66ff66" : std::abs(devPct) < 5.f ? "#ffff66" : "#ff6666";
    }

    // Tiny equirect HDR texture with every texel = (1,1,1,1). scene.environment
    // feeds the IBL sampling path at full strength, so final L_env = 1.0.
    std::shared_ptr<Texture> makeConstantEnv() {
        constexpr int W = 8, H = 4;// 2:1 equirect aspect
        std::vector<float> data(static_cast<size_t>(W) * H * 4, 1.f);
        Image img{std::move(data), static_cast<unsigned>(W), static_cast<unsigned>(H), 0};
        auto tex = Texture::create(img);
        tex->format = Format::RGBA;
        tex->type = Type::Float;
        tex->colorSpace = ColorSpace::Linear;
        tex->mapping = Mapping::EquirectangularReflection;
        tex->needsUpdate();
        return tex;
    }

    struct Stats {
        float meanR = 0.f, meanG = 0.f, meanB = 0.f;
        float mean = 0.f;
        float stddev = 0.f;
        int samples = 0;
        // Center-crop stats: pixels within 15% of min(w,h) radius from image
        // center. That circle is always inside the sphere's projection, so it's
        // uncontaminated by the background env pixels around the perimeter.
        float cropMean = 0.f;
        float cropStddev = 0.f;
        int cropSamples = 0;
        // Single center pixel luminance — the purest single-point measurement.
        float centerLum = -1.f;
    };

    // px is tightly-packed RGB (3 bytes/pixel). All pixels with luminance >
    // bgThreshold feed the (background-contaminated) all-pixel mean; the
    // center-crop circle feeds the clean sphere-only mean.
    Stats computeStats(const std::vector<unsigned char>& px, int w, int h, float bgThreshold = 0.01f) {
        Stats s{};
        if (px.empty() || w <= 0 || h <= 0) return s;
        if (px.size() < static_cast<size_t>(w) * h * 3) return s;

        const float cropR = 0.15f * static_cast<float>(std::min(w, h));
        const float cropR2 = cropR * cropR;
        const float cx = (w - 1) * 0.5f;
        const float cy = (h - 1) * 0.5f;

        // Center pixel.
        {
            const int px_x = w / 2;
            const int px_y = h / 2;
            const size_t idx = (static_cast<size_t>(px_y) * w + px_x) * 3;
            if (idx + 2 < px.size()) {
                const double r = px[idx + 0] / 255.0;
                const double g = px[idx + 1] / 255.0;
                const double b = px[idx + 2] / 255.0;
                s.centerLum = static_cast<float>(0.2126 * r + 0.7152 * g + 0.0722 * b);
            }
        }

        double sr = 0, sg = 0, sb = 0, sl = 0, sl2 = 0;
        size_t kept = 0;
        double csl = 0, csl2 = 0;
        size_t ckept = 0;

        const size_t n = px.size() / 3;
        for (size_t i = 0; i < n; ++i) {
            const double r = px[3 * i + 0] / 255.0;
            const double g = px[3 * i + 1] / 255.0;
            const double b = px[3 * i + 2] / 255.0;
            const double l = 0.2126 * r + 0.7152 * g + 0.0722 * b;

            if (l >= bgThreshold) {
                sr += r; sg += g; sb += b; sl += l; sl2 += l * l;
                ++kept;
            }

            const float px_x = static_cast<float>(i % w);
            const float px_y = static_cast<float>(i / w);
            const float dx = px_x - cx;
            const float dy = px_y - cy;
            if (dx * dx + dy * dy <= cropR2) {
                csl += l; csl2 += l * l;
                ++ckept;
            }
        }

        if (kept > 0) {
            s.meanR = static_cast<float>(sr / kept);
            s.meanG = static_cast<float>(sg / kept);
            s.meanB = static_cast<float>(sb / kept);
            s.mean = static_cast<float>(sl / kept);
            const double var = sl2 / kept - (sl / kept) * (sl / kept);
            s.stddev = static_cast<float>(std::sqrt(std::max(0.0, var)));
            s.samples = static_cast<int>(kept);
        }
        if (ckept > 0) {
            s.cropMean = static_cast<float>(csl / ckept);
            const double cvar = csl2 / ckept - (csl / ckept) * (csl / ckept);
            s.cropStddev = static_cast<float>(std::sqrt(std::max(0.0, cvar)));
            s.cropSamples = static_cast<int>(ckept);
        }
        return s;
    }

}// namespace

int main() {
    Canvas canvas("VulkanRenderer - White Furnace (Env-only)", {{"vsync", false}});

    VulkanRenderer renderer(canvas);
    // Raw linear readback: 1.0 ↔ 255, no tone curve, no sRGB encode.
    renderer.outputColorSpace = ColorSpace::Linear;
    renderer.toneMapping = ToneMapping::None;
    renderer.toneMappingExposure = 1.0f;

    // Measurement config: denoiser OFF (it biases/blurs the per-pixel mean),
    // firefly clamp OFF (a furnace must not clamp anything), env-only so a few
    // bounces are plenty.
    renderer.setDenoise(false);
    renderer.setRestirDIEnabled(true);
    renderer.setFireflyClamp(0.f);// 0 → 1e30 sentinel: no cap during validation

    // Clean, overlay-free readback of the post-TAA scene image.
    renderer.setSceneCaptureEnabled(true);

    // ── Scene: constant-(1,1,1) env + white diffuse sphere ──
    Scene scene;
    auto envTex = makeConstantEnv();
    scene.environment = envTex;
    scene.background = envTex;// show env as backdrop so "1.0" everywhere is obvious

    auto sphereMat = MeshStandardMaterial::create(MeshStandardMaterial::Params{}
                                                           .color(Color(1.f, 1.f, 1.f))
                                                           .roughness(1.f)
                                                           .metalness(0.f));
    auto sphere = Mesh::create(SphereGeometry::create(1.f, 64, 64), sphereMat);
    scene.add(sphere);

    PerspectiveCamera camera(45.f, canvas.aspect(), 0.01f, 100.f);
    camera.position.set(0.f, 0.f, 3.f);
    OrbitControls controls{camera, canvas};
    controls.target.set(0.f, 0.f, 0.f);
    controls.update();

    // ── UI / measurement state ──
    bool denoiserOn = renderer.denoise();
    bool restirOn = renderer.restirDIEnabled();
    int measureEveryN = 32;
    float roughness = 1.0f;
    float metalness = 0.0f;
    int presetIdx = 0;// 0 rough dielectric, 1 mirror metal, 2 rough metal, 3 glossy dielectric

    // We track our own accumulated-frame counter because VulkanRenderer has no
    // frameCount(); it advances each rendered frame and resets whenever the
    // image must re-converge (camera move, material edit, config toggle).
    int accumFrames = 0;
    Stats stats{};
    int statsFrame = -1;
    bool fresh = true;
    std::vector<unsigned char> pixels;

    auto resetMeasurement = [&] {
        accumFrames = 0;
        stats = Stats{};
        statsFrame = -1;
        fresh = true;
    };
    auto requestReset = [&] {
        resetMeasurement();
    };
    auto applyMaterial = [&] {
        sphereMat->roughness = roughness;
        sphereMat->metalness = metalness;
        sphereMat->needsUpdate();// renderer re-uploads on the version bump
        requestReset();
    };

    // The Denoiser/ReSTIR toggles stay here (not the panel's copies) because
    // they must requestReset() the measurement; the generic renderer settings
    // ride along in the shared collapsed panel below them.
    constexpr float tgt = 1.0f;
    const auto deviation = [&](float value) { return 100.f * (value - tgt) / tgt; };

    ui::Document ui(canvas);
    auto& panel = ui.add<ui::Panel>("White Furnace - Env-Only");
    panel.body().add<ui::Label>([&] { return format("Frames accumulated: %d", accumFrames); });
    auto& measuredAt = panel.body().add<ui::Label>([&] { return format("(measured @ frame %d, fg pixels=%d)", statsFrame, stats.samples); });
    panel.separator();

    panel.label("Target: every sphere pixel = 1.000");
    auto& accumulating = panel.body().add<ui::Label>([&] { return format("(accumulating... stats update every %d frames)", measureEveryN); });
    accumulating.addClass("muted");

    auto& measured = panel.body().add<ui::Fields>("div");
    measured.setStyle("gap: 6px");

    // ── Center pixel (single unambiguous sphere sample) ──
    auto& center = measured.add<ui::Fields>("div");
    center.setStyle("gap: 6px");
    center.add<ui::Label>([&] { return format("Center pixel lum: %.4f", stats.centerLum); });
    auto& centerDev = center.add<ui::Label>([&] { return format("  Deviation: %+.2f%%", deviation(stats.centerLum)); });

    measured.separator();

    // ── Center-crop (15% radius, sphere-only, uncontaminated) ──
    measured.add<ui::Label>([&] { return format("Center-crop mean (sphere-only, n=%d):", stats.cropSamples); });
    auto& crop = measured.add<ui::Fields>("div");
    crop.setStyle("gap: 6px");
    crop.add<ui::Label>([&] { return format("  Lum %.4f  stddev %.4f", stats.cropMean, stats.cropStddev); });
    auto& cropDev = crop.add<ui::Label>([&] { return format("  Deviation: %+.2f%%", deviation(stats.cropMean)); });

    measured.separator();

    // ── All-pixel mean (contaminated by bg env at 1.0; reference only) ──
    measured.add<ui::Label>([&] {
        return format("All-pixel mean (bg-contaminated, n=%d): %.4f  (%+.2f%%)", stats.samples, stats.mean, deviation(stats.mean));
    }).addClass("muted");
    measured.add<ui::Label>([&] { return format("Mean RGB: (%.4f, %.4f, %.4f)", stats.meanR, stats.meanG, stats.meanB); }).addClass("muted");
    measured.add<ui::Label>([&] { return format("Stddev: %.4f", stats.stddev); }).addClass("muted");

    // Which readouts show, and their colours, follow the measurement: called every frame.
    const auto showMeasurement = [&] {
        measuredAt.setVisible(!fresh);
        accumulating.setVisible(fresh);
        measured.setVisible(!fresh);
        center.setVisible(stats.centerLum >= 0.f);
        centerDev.setStyle("color", deviationColor(deviation(stats.centerLum)));
        crop.setVisible(stats.cropSamples > 0);
        cropDev.setStyle("color", deviationColor(deviation(stats.cropMean)));
    };
    showMeasurement();
    panel.separator();

    // ── Render-path toggles (energy conservation should hold for all) ──
    panel.checkbox("Denoiser", denoiserOn).onChange([&](bool) {
        renderer.setDenoise(denoiserOn);
        requestReset();
    });
    panel.checkbox("ReSTIR DI", restirOn).onChange([&](bool) {
        renderer.setRestirDIEnabled(restirOn);
        requestReset();
    });

    panel.separator();
    panel.label("Material preset");
    panel.select("", presetIdx, {"rough dielectric (1.0 / 0.0)",
                                 "mirror metal (0.02 / 1.0)",
                                 "rough metal (1.0 / 1.0)",
                                 "glossy dielectric (0.1 / 0.0)"})
            .onChange([&](int) {
                switch (presetIdx) {
                    case 0: roughness = 1.0f;  metalness = 0.0f; break;
                    case 1: roughness = 0.02f; metalness = 1.0f; break;
                    case 2: roughness = 1.0f;  metalness = 1.0f; break;
                    case 3: roughness = 0.1f;  metalness = 0.0f; break;
                }
                applyMaterial();
            });
    panel.slider("roughness", roughness, 0.0f, 1.0f);
    panel.slider("metalness", metalness, 0.0f, 1.0f);
    panel.button("Apply material", applyMaterial);

    panel.separator();
    panel.slider("Measure every N frames", measureEveryN, 1, 256);
    panel.button("Reset accumulation", requestReset);

    panel.separator();
    for (const char* line : {"Method",
                             "  Env = constant (1,1,1) equirect",
                             "  Sphere: albedo=1, rough=1, metal=0",
                             "  Tonemap=None, Encoding=Linear, clamp off",
                             "Interpretation",
                             "  mean != 1.0 -> BRDF/throughput bug",
                             "  (one-bounce; metals/glossy stress other lobes)"}) {
        panel.label(line).addClass("muted");
    }
    panel.body().add<ui::RendererSettings>(renderer, scene);

    canvas.onWindowResize([&](const WindowSize& ns) {
        renderer.setSize(ns);
        camera.aspect = canvas.aspect();
        camera.updateProjectionMatrix();
        resetMeasurement();
    });

    Vector3 lastCamPos = camera.position;
    Vector3 lastCamTgt = controls.target;

    canvas.animate([&] {
        controls.update();

        // Camera motion resets the renderer's own accumulation; keep our frame
        // counter and stats in sync so we never measure a half-converged frame.
        if (!camera.position.equals(lastCamPos) || !controls.target.equals(lastCamTgt)) {
            lastCamPos = camera.position;
            lastCamTgt = controls.target;
            resetMeasurement();
        }

        renderer.render(scene, camera);
        ++accumFrames;
        // Before the readback, which finishes the frame: an interface drawn after it is
        // skipped. What is read back is the scene without it.
        showMeasurement();
        ui.render(renderer);

        // Clean (overlay-free) scene readback; measure periodically.
        pixels = renderer.readSceneRGBPixels();
        const auto sz = canvas.size();
        const int w = sz.width();
        const int h = sz.height();
        // The scene-capture buffer is at the swapchain extent, which equals
        // canvas.size() at the default pixel ratio. If they ever diverge (HiDPI
        // scaling), skip the measurement rather than read with a wrong stride.
        const bool sizeMatches = pixels.size() == static_cast<size_t>(w) * h * 3;
        if (sizeMatches && accumFrames >= measureEveryN &&
            (accumFrames % measureEveryN == 0) && accumFrames != statsFrame) {
            stats = computeStats(pixels, w, h);
            statsFrame = accumFrames;
            fresh = false;
        }
    });

    return 0;
}
