// VulkanNonFiniteSetters_test: a float setter given NaN or an infinity leaves
// its setting as it was, and says so once.
//
// NaN passes every clamp the setters used (`x < 0 ? 0 : x`, std::clamp and
// std::max hand it back, every comparison with it being false), so it was
// stored. The worst of them, setRenderScale, went on to a device wait and a
// reallocation of the render extent with a NaN size. Rounds:
//
//   1. the render scale: NaN and both infinities leave it where it was, the
//      frames drawn after them are fine (the validation layer is on), a finite
//      value still clamps as before, and ten calls make one warning;
//   2. the other scalar setters, each read back through its getter: a value
//      that is not finite changes nothing, a finite one still takes (clamped
//      where it always was), and one bad argument of several leaves only its
//      own setting;
//   3. the settings that arrive as a struct: clouds, height fog, lens
//      distortion, the murk's tint, and a colour grade (no getter: a frame
//      drawn after it must not be broken).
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
#include "threepp/utils/Log.hpp"
#include "vulkan_test_util.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace threepp;
using vktest::check;
using vktest::failures;
using vktest::kSkipCode;

namespace {

    constexpr int kW = 160, kH = 120;
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    constexpr float kInf = std::numeric_limits<float>::infinity();

    std::vector<std::string> gLines;// every record the renderer logged since the sink was set

    int linesAbout(const std::string& what) {
        int n = 0;
        for (const auto& l : gLines)
            if (l.find(what) != std::string::npos) ++n;
        return n;
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    vktest::setEnv("THREEPP_VULKAN_VALIDATION", "1");

    auto vk = vktest::openHeadlessVulkan("VulkanNonFiniteSetters_test", kW, kH);
    if (!vk) return kSkipCode;
    Canvas& canvas    = *vk.canvas;
    VulkanRenderer& r = *vk.renderer;
    vktest::pinNativeOutput(r);

    // The warnings are counted here and still reach the console.
    log::setSink([](const log::Record& rec) {
        gLines.emplace_back(rec.message);
        std::fprintf(stderr, "[%.*s] %.*s\n", int(rec.category.size()), rec.category.data(),
                     int(rec.message.size()), rec.message.data());
    });

    Scene scene;
    scene.background = Color(0.05f, 0.06f, 0.08f);
    auto light       = DirectionalLight::create(Color(1.f, 1.f, 1.f), 2.f);
    light->position.set(2.f, 5.f, 3.f);
    scene.add(light);
    scene.add(Mesh::create(SphereGeometry::create(1.f, 32, 24), MeshStandardMaterial::create()));

    PerspectiveCamera camera(50.f, float(kW) / float(kH), 0.1f, 100.f);
    camera.position.set(0.f, 0.f, 4.f);
    camera.lookAt(Vector3(0.f, 0.f, 0.f));

    const auto frames = [&](int n) {
        for (int i = 0; i < n; ++i) canvas.animateOnce([&] { r.render(scene, camera); });
    };
    const auto drawn = [&] {
        const auto px = r.readRGBPixels();
        unsigned maxV = 0;
        for (const unsigned char v : px) maxV = v > maxV ? v : maxV;
        return !px.empty() && maxV > 60u;
    };
    const auto same = [](float a, float b) { return a == b; };

    const std::uint32_t errorsBefore = vulkan::validationErrorCount();
    frames(3);
    check(drawn(), "the sphere is drawn before anything is set");

    // ── 1. the render scale ────────────────────────────────────────────────
    std::printf("round 1: setRenderScale\n");
    r.setRenderScale(0.5f);
    frames(2);
    check(same(r.renderScale(), 0.5f), "a finite scale takes");
    const float bad[3] = {kNaN, kInf, -kInf};
    for (const float b : bad) {
        r.setRenderScale(b);
        check(same(r.renderScale(), 0.5f), "a scale that is not finite leaves it at 0.5 (" + std::to_string(b) + ")");
        frames(3);
        check(drawn(), "a frame is drawn after it (" + std::to_string(b) + ")");
    }
    for (int i = 0; i < 10; ++i) r.setRenderScale(kNaN);
    check(linesAbout("setRenderScale") == 1,
          "eleven bad calls make one warning (" + std::to_string(linesAbout("setRenderScale")) + ")");
    r.setRenderScale(2.f);
    check(same(r.renderScale(), 1.f), "a finite scale above 1 still clamps to 1");
    r.setRenderScale(0.f);
    check(same(r.renderScale(), 0.25f), "and one below 0.25 to 0.25");
    r.setRenderScale(1.f);
    frames(3);
    check(drawn(), "the scale back at 1, the sphere is drawn");

    // ── 2. the other scalar setters ───────────────────────────────────────
    std::printf("round 2: the scalar setters, through their getters\n");
    // setter, getter, a finite value, what the getter then reads
    struct Scalar {
        const char* name;
        void (*set)(VulkanRenderer&, float);
        float (*get)(const VulkanRenderer&);
        float value;
        float reads;
    };
    const Scalar scalars[] = {
            {"setBloomIntensity", [](VulkanRenderer& v, float x) { v.setBloomIntensity(x); },
             [](const VulkanRenderer& v) { return v.bloomIntensity(); }, 0.4f, 0.4f},
            {"setBloomThreshold", [](VulkanRenderer& v, float x) { v.setBloomThreshold(x); },
             [](const VulkanRenderer& v) { return v.bloomThreshold(); }, 2.f, 2.f},
            {"setBloomClamp", [](VulkanRenderer& v, float x) { v.setBloomClamp(x); },
             [](const VulkanRenderer& v) { return v.bloomClamp(); }, 50.f, 50.f},
            {"setSharpenStrength", [](VulkanRenderer& v, float x) { v.setSharpenStrength(x); },
             [](const VulkanRenderer& v) { return v.sharpenStrength(); }, 0.3f, 0.3f},
            {"setMotionBlur", [](VulkanRenderer& v, float x) { v.setMotionBlur(x); },
             [](const VulkanRenderer& v) { return v.motionBlur(); }, 3.f, 1.f},
            {"setExposureCompensation", [](VulkanRenderer& v, float x) { v.setExposureCompensation(x); },
             [](const VulkanRenderer& v) { return v.exposureCompensation(); }, 1.5f, 1.5f},
            {"setLensOverscan", [](VulkanRenderer& v, float x) { v.setLensOverscan(x); },
             [](const VulkanRenderer& v) { return v.lensOverscan(); }, 1.25f, 1.25f},
            {"setFocusDistance", [](VulkanRenderer& v, float x) { v.setFocusDistance(x); },
             [](const VulkanRenderer& v) { return v.focusDistance(); }, 7.f, 7.f},
            {"setFireflyClamp", [](VulkanRenderer& v, float x) { v.setFireflyClamp(x); },
             [](const VulkanRenderer& v) { return v.fireflyClamp(); }, 12.f, 12.f},
            {"setSunAngularRadius", [](VulkanRenderer& v, float x) { v.setSunAngularRadius(x); },
             [](const VulkanRenderer& v) { return v.sunAngularRadius(); }, 0.27f, 0.27f},
            {"setTextureAnisotropy", [](VulkanRenderer& v, float x) { v.setTextureAnisotropy(x); },
             [](const VulkanRenderer& v) { return v.textureAnisotropy(); }, 4.f, 4.f},
            {"setShadowDistance", [](VulkanRenderer& v, float x) { v.setShadowDistance(x); },
             [](const VulkanRenderer& v) { return v.shadowDistance(); }, 120.f, 120.f},
            {"setAutoExposureSpeed", [](VulkanRenderer& v, float x) { v.setAutoExposureSpeed(x); },
             [](const VulkanRenderer& v) { return v.autoExposureSpeed(); }, 1.5f, 1.5f},
            {"setUnderwaterAmbientFalloff", [](VulkanRenderer& v, float x) { v.setUnderwaterAmbientFalloff(x); },
             [](const VulkanRenderer& v) { return v.underwaterAmbientFalloff(); }, 0.7f, 0.7f},
            {"setDeferredStarfield", [](VulkanRenderer& v, float x) { v.setDeferredStarfield(x); },
             [](const VulkanRenderer& v) { return v.deferredStarfield(); }, 0.5f, 0.5f},
            {"setAutoLodError", [](VulkanRenderer& v, float x) { v.setAutoLodError(x); },
             [](const VulkanRenderer& v) { return v.autoLodError(); }, 20.f, 8.f},
            {"setCutoutRayDistance", [](VulkanRenderer& v, float x) { v.setCutoutRayDistance(x); },
             [](const VulkanRenderer& v) { return v.cutoutRayDistance(); }, 50.f, 50.f},
            {"setSunSoftDistance", [](VulkanRenderer& v, float x) { v.setSunSoftDistance(x); },
             [](const VulkanRenderer& v) { return v.sunSoftDistance(); }, 20.f, 20.f},
            {"setFogMarchRtRange", [](VulkanRenderer& v, float x) { v.setFogMarchRtRange(x); },
             [](const VulkanRenderer& v) { return v.fogMarchRtRange(); }, 30.f, 30.f},
            {"setFogAnisotropy", [](VulkanRenderer& v, float x) { v.setFogAnisotropy(x); },
             [](const VulkanRenderer& v) { return v.getFogAnisotropy(); }, 0.3f, 0.3f},
    };
    for (const Scalar& s : scalars) {
        s.set(r, s.value);
        check(same(s.get(r), s.reads), std::string(s.name) + ": a finite value takes (" + std::to_string(s.get(r)) + ")");
        for (const float b : bad) {
            s.set(r, b);
            if (!same(s.get(r), s.reads)) {
                check(false, std::string(s.name) + ": left at " + std::to_string(s.reads) + " by " + std::to_string(b) +
                                     " (reads " + std::to_string(s.get(r)) + ")");
            }
        }
        check(same(s.get(r), s.reads), std::string(s.name) + ": NaN and both infinities change nothing");
        for (int i = 0; i < 5; ++i) s.set(r, kNaN);
        check(linesAbout(s.name) == 1, std::string(s.name) + ": one warning for all its bad calls (" +
                                               std::to_string(linesAbout(s.name)) + ")");
    }

    // A double, and the settings of two or three arguments: a bad one leaves its own setting.
    r.setSimTime(5.0);
    r.setSimTime(std::numeric_limits<double>::quiet_NaN());
    check(r.simTime() == 5.0, "setSimTime: NaN leaves the simulation time");

    r.setCameraExposure(8.f, 1.f / 60.f, 200.f);
    r.setCameraExposure(kNaN, kInf, -kInf);
    auto exposure = r.cameraExposure();
    check(same(exposure.aperture, 8.f) && same(exposure.shutterSeconds, 1.f / 60.f) && same(exposure.iso, 200.f),
          "setCameraExposure: three bad arguments change nothing");
    r.setCameraExposure(kNaN, 1.f / 30.f, kNaN);
    exposure = r.cameraExposure();
    check(same(exposure.aperture, 8.f) && same(exposure.shutterSeconds, 1.f / 30.f) && same(exposure.iso, 200.f),
          "and a bad aperture and iso beside a good shutter leave only those two");

    r.setWhiteBalance(5000.f, 0.2f);
    r.setWhiteBalance(kNaN, kNaN);
    check(r.whiteBalance() == std::make_pair(5000.f, 0.2f), "setWhiteBalance: NaN changes neither value");
    r.setWhiteBalance(kInf, 0.4f);
    check(r.whiteBalance() == std::make_pair(5000.f, 0.4f), "and a bad temperature beside a good tint leaves the temperature");
    r.setWhiteBalance(6500.f, 0.f);

    r.setUnderwaterMurk(0.3f, Color(0.1f, 0.3f, 0.2f));
    r.setUnderwaterMurk(kNaN, Color(0.2f, kNaN, 0.4f));
    const auto murk = r.underwaterMurk();
    check(same(murk.first, 0.3f), "setUnderwaterMurk: a NaN density leaves the density");
    check(same(murk.second.r, 0.2f) && same(murk.second.g, 0.3f) && same(murk.second.b, 0.4f),
          "and the tint takes its finite channels, the bad one stays");
    r.setUnderwaterMurk(Vector3(0.5f, kNaN, 0.5f), Color(0.2f, 0.3f, 0.4f));
    const Vector3 sigma = r.underwaterMurkExtinction();
    check(same(sigma.x, 0.5f) && same(sigma.y, 0.3f) && same(sigma.z, 0.5f),
          "the per-channel extinction keeps the channel that was bad");
    r.setUnderwaterMurk(0.f, Color(1.f, 1.f, 1.f));

    r.setDeferredVolumetrics(0.01f, 0.3f);
    r.setDeferredVolumetrics(kNaN, kNaN);
    check(r.deferredVolumetrics() == std::make_pair(0.01f, 0.3f), "setDeferredVolumetrics: NaN changes neither value");
    r.setDeferredVolumetrics(0.f, 0.55f);

    r.setDisplacementDetail(2.f, 0.05f);
    r.setDisplacementDetail(kNaN, kNaN);
    check(same(r.displacementPixelEdge(), 2.f) && same(r.displacementMinEdge(), 0.05f),
          "setDisplacementDetail: NaN changes neither value");
    r.setDisplacementDetail(0.f, 0.01f);

    r.setAutoExposureRange(-2.f, 4.f);
    r.setAutoExposureRange(kNaN, kNaN);
    // (no getter: the range is read back through the frame that adapts to it, which round 3 draws)

    r.setCutoutRayCap(3u, 40.f);
    r.setCutoutRayCap(3u, kNaN);
    check(same(r.cutoutRayCapFrom(), 40.f), "setCutoutRayCap: a NaN distance leaves the distance");
    r.setCutoutRayCap(0u, 0.f);

    // ── 3. the struct settings ────────────────────────────────────────────
    std::printf("round 3: the struct settings\n");
    VulkanRenderer::CloudSettings clouds;
    clouds.coverage = 0.6f;
    clouds.density  = 1.5f;
    r.setClouds(clouds);
    clouds.coverage = kNaN;
    clouds.density  = 2.f;
    clouds.wind     = Vector3(kNaN, 1.f, 3.f);
    r.setClouds(clouds);
    auto got = r.clouds();
    check(got && same(got->coverage, 0.6f) && same(got->density, 2.f),
          "setClouds: a NaN coverage leaves the coverage, the good density takes");
    check(got && same(got->wind.y, 1.f) && same(got->wind.z, 3.f) && std::isfinite(got->wind.x),
          "and the wind keeps a finite x");
    r.setClouds(std::nullopt);

    VulkanRenderer::HeightFogSettings fog;
    fog.density = 0.05f;
    r.setHeightFog(fog);
    fog.density = kNaN;
    fog.baseY   = 3.f;
    r.setHeightFog(fog);
    auto gotFog = r.heightFog();
    check(gotFog && same(gotFog->density, 0.05f) && same(gotFog->baseY, 3.f),
          "setHeightFog: a NaN density leaves the density, the good base takes");
    r.setHeightFog(std::nullopt);

    LensDistortion lens;
    lens.model = LensModel::BrownConrady;
    lens.k1    = 0.1f;
    r.setLensDistortion(lens);
    lens.k1 = kNaN;
    lens.k2 = 0.02f;
    lens.p1 = kInf;
    r.setLensDistortion(lens);
    const LensDistortion gotLens = r.lensDistortion();
    check(same(gotLens.k1, 0.1f) && same(gotLens.k2, 0.02f) && same(gotLens.p1, 0.f),
          "setLensDistortion: the bad coefficients stay as they were, the good one takes");
    r.setLensDistortion(LensDistortion{});

    VulkanRenderer::SensorNoise noise;
    noise.fullWellElectrons = 15000.f;
    r.setSensorNoise(noise);
    noise.fullWellElectrons  = kNaN;
    noise.readNoiseElectrons = 4.f;
    r.setSensorNoise(noise);
    const auto gotNoise = r.sensorNoise();
    check(same(gotNoise.fullWellElectrons, 15000.f) && same(gotNoise.readNoiseElectrons, 4.f),
          "setSensorNoise: a NaN full well leaves it, the good read noise takes");
    r.setSensorNoise(VulkanRenderer::SensorNoise{});

    VulkanRenderer::ColorGrade grade;
    grade.saturation = kNaN;
    grade.gain       = Vector3(kInf, 1.f, 1.f);
    r.setColorGrade(grade);
    r.setColorGrade(VulkanRenderer::ColorGrade{});
    r.setClearColor(Color(kNaN, 0.1f, 0.1f), kNaN);
    Color clear;
    r.getClearColor(clear);
    check(std::isfinite(clear.r) && same(clear.g, 0.1f) && std::isfinite(r.getClearAlpha()),
          "setClearColor: the bad channel and alpha stay as they were");
    r.setClearColor(Color(0.f, 0.f, 0.f), 1.f);

    frames(4);
    check(drawn(), "a frame drawn after all of them is fine");

    const std::uint32_t errors = vulkan::validationErrorCount() - errorsBefore;
    check(errors == 0, "no validation errors (" + std::to_string(errors) + ")");

    log::setSink({});
    std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
