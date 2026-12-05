// VulkanBillboardFog_test: BillboardRepr::fog, the share of the camera leg's
// fog that dims a ParticleField's billboards.
//
// Found on a film (2026-12-05): additive glow sprites lighting a storm's cloud
// base 1 to 6 km away vanished under a light haze. Every sprite is dimmed by
// exp(-optical depth) of its camera leg, and the scene's air (scene.fog exp2
// 0.0021 under an explicit setHeightFog, which keeps it as uniform air) has an
// optical depth of about 4 over 2 km, so a sprite there kept about 2 % of its
// light, while the sky behind it is fogged as a sky (a horizon band), not by its
// distance. There was no way out short of moving the sprites toward the eye.
//
// Three sprites 2 km out, 10 degrees up, under the film's air, read against the
// same frame without them (linear light, a patch at each centre):
//
//   1. fog 1 (the default) keeps under 5 % of fog 0's light (exp(-tau));
//   2. fog 0.1 keeps exp(-tau / 10), between 40 and 90 % of it;
//   3. with no fog in the scene the knob changes no byte.
//
// That fog 1 is the frame drawn before the knob existed holds by construction
// (the optical depth times 1.0 is exact in IEEE); rg_ab compares builds.
//
// Plain exit-code program, like the other renderer tests here. Exits 42 (CTest
// "Skipped") when no Vulkan GPU is available.

#include "threepp/threepp.hpp"

#include "threepp/objects/ParticleField.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/scenes/FogExp2.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>
#include <vector>

using namespace threepp;
using vktest::kSkipCode;

namespace {

    constexpr int kW = 320, kH = 180;
    constexpr int kFrames = 12;

    // Mean linear luma of a (2r+1)^2 patch.
    double patchLuma(const std::vector<unsigned char>& px, int cx, int cy, int r) {
        double sum = 0.0;
        int n = 0;
        for (int y = cy - r; y <= cy + r; ++y) {
            for (int x = cx - r; x <= cx + r; ++x) {
                if (x < 0 || y < 0 || x >= kW || y >= kH) continue;
                const unsigned char* p = &px[(static_cast<size_t>(y) * kW + x) * 3];
                sum += 0.2126 * vktest::srgbByteToLinear(p[0]) + 0.7152 * vktest::srgbByteToLinear(p[1]) +
                       0.0722 * vktest::srgbByteToLinear(p[2]);
                ++n;
            }
        }
        return n ? sum / n : 0.0;
    }

}// namespace

int main() {

    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto gpu = vktest::openHeadlessVulkan("VulkanBillboardFog_test", kW, kH);
    if (!gpu) return kSkipCode;
    Canvas& canvas = *gpu.canvas;
    VulkanRenderer& renderer = *gpu.renderer;
    vktest::pinNativeOutput(renderer);
    renderer.setBloomIntensity(0.f);
    renderer.toneMapping = ToneMapping::None;
    renderer.toneMappingExposure = 1.f;

    Scene scene;
    const auto sky = vktest::constantEnv(0.02f);
    scene.background = sky;
    scene.environment = sky;

    PerspectiveCamera camera(50.f, static_cast<float>(kW) / kH, 0.1f, 6000.f);
    camera.position.set(0, 0, 0);
    camera.lookAt(Vector3{0, 0.2f, -1.f});
    camera.updateMatrixWorld();

    // Three sprites 2 km out, about 10 degrees up and spread across the frame; 40 m in radius (~12 px).
    constexpr int kSprites = 3;
    const float dist = 2000.f, el = 10.f * 3.14159265f / 180.f;
    std::vector<Vector3> at;
    std::vector<float> pos;
    for (int i = 0; i < kSprites; ++i) {
        const float az = (static_cast<float>(i) - 1.f) * 0.25f;
        const Vector3 p(dist * std::cos(el) * std::sin(az), dist * std::sin(el), -dist * std::cos(el) * std::cos(az));
        at.push_back(p);
        pos.insert(pos.end(), {p.x, p.y, p.z, 40.f});
    }
    ParticleField::Config cfg;
    cfg.capacity = kSprites;
    cfg.ownership = ParticleField::Ownership::HostRing;
    cfg.wSemantic = ParticleField::WSemantic::Radius;
    cfg.uniformRadius = 1.f;
    auto field = ParticleField::create(cfg);
    field->frustumCulled = false;
    field->submit(pos.data(), kSprites);
    field->setBillboardRepr(Color(1.f, 0.9f, 0.8f), Color(1.f, 0.9f, 0.8f), 0.5f);
    auto& bb = field->billboardRepr();
    bb.brightJitter = 0.f;
    bb.softness = 0.f;
    scene.add(field);

    VulkanRenderer::HeightFogSettings hf;
    hf.density = 0.0026f;
    hf.baseY = -5.f;
    hf.falloff = 22.f;
    hf.noiseAmount = 0.45f;
    const auto setFog = [&](bool on) {
        if (on) scene.fog = FogExp2(Color(0.24f, 0.25f, 0.28f), 0.0021f);
        else scene.fog.reset();
        renderer.setHeightFog(on ? std::optional(hf) : std::nullopt);
    };
    const auto shot = [&](bool sprites, float fog) {
        bb.enabled = sprites;
        bb.fog = fog;
        for (int i = 0; i < kFrames; ++i) canvas.animateOnce([&] { renderer.render(scene, camera); });
        return renderer.readRGBPixels();
    };
    // The sprites' added light over the frame without them, summed over the three centres.
    const auto added = [&](const std::vector<unsigned char>& with, const std::vector<unsigned char>& without) {
        double sum = 0.0;
        for (const Vector3& p : at) {
            Vector3 n = p;
            n.project(camera);
            const int x = static_cast<int>(std::lround((n.x * 0.5f + 0.5f) * kW));
            const int y = static_cast<int>(std::lround((0.5f - n.y * 0.5f) * kH));
            sum += patchLuma(with, x, y, 2) - patchLuma(without, x, y, 2);
        }
        return sum / kSprites;
    };

    int failures = 0;
    const auto check = [&](const char* what, bool ok) {
        std::printf("  %s %s\n", ok ? "[ ok ]" : "[FAIL]", what);
        if (!ok) ++failures;
    };

    setFog(true);
    const auto none = shot(false, 1.f);
    const double clear = added(shot(true, 0.f), none);
    const double tenth = added(shot(true, 0.1f), none);
    const double full = added(shot(true, 1.f), none);
    std::printf("the film's air, sprites 2 km out, light added (linear luma): fog 0 %.4f, fog 0.1 %.4f, fog 1 %.5f\n",
                clear, tenth, full);
    const double keptTenth = tenth / std::max(clear, 1e-9), keptFull = full / std::max(clear, 1e-9);
    std::printf("  kept against fog 0: fog 0.1 %.3f, fog 1 %.4f (an optical depth of %.2f)\n", keptTenth, keptFull,
                -std::log(std::max(keptFull, 1e-9)));
    check("unfogged (fog 0), the sprites show", clear > 0.05);
    check("fogged (fog 1, the default), they keep under 5 % of that", full < 0.05 * clear);
    check("fog 0.1 keeps between 40 % and 90 % of it", tenth > 0.4 * clear && tenth < 0.9 * clear);

    setFog(false);
    const auto noFog0 = shot(true, 0.f);
    const auto noFog1 = shot(true, 1.f);
    check("with no fog in the scene the knob changes no byte", noFog0 == noFog1);

    std::printf("billboard fog: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
