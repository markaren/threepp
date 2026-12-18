// VulkanEnvAnimation_test: an environment that changes a little each frame (a
// fade, a turning sky, an animated background colour) keeps the temporal
// histories; a jump still restarts them, once.
//
//   [1] environmentIntensity and environmentRotation over 30 small steps: no
//       history reset;
//   [2] environmentIntensity jumps: exactly one;
//   [3] with no environment map, scene.background (a colour) over 30 small
//       steps: no reset, and one on a jump;
//   [4] what the animation leaves on screen is what a frame whose histories were
//       restarted at the final value shows.
//
// It also prints how far a frame in the middle of the fade is from a settled
// one at the same value, beside the difference between two settled frames.
// With the argument `rr`, DLSS Ray Reconstruction stays on (the default where
// the GPU has it) and the pictures are only printed, not judged.
// Exit 42 (SKIP) without a Vulkan device.

#include "threepp/threepp.hpp"

#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"

#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kW = 240, kH = 180;
    constexpr int kRamp = 30;// frames of an animation

    using vktest::check;
    using vktest::failures;

    // Grey 0.3 everywhere, warm 6.0 within 20 deg of a direction up and to +X,
    // so that the diffuse and glossy gathers have something to find.
    std::shared_ptr<Texture> patchEnv() {
        constexpr int W = 256, H = 128;
        std::vector<float> data(static_cast<size_t>(W) * H * 4, 1.f);
        const Vector3 sun = Vector3(1.f, 0.8f, 0.3f).normalize();
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const double phi = (x + 0.5) / W * 2 * math::PI - math::PI;
                const double lat = (y + 0.5) / H * math::PI - math::PI / 2;
                const Vector3 d(static_cast<float>(std::cos(lat) * std::cos(phi)),
                                static_cast<float>(std::sin(lat)),
                                static_cast<float>(std::cos(lat) * std::sin(phi)));
                const bool bright = d.dot(sun) > std::cos(20.0 * math::PI / 180.0);
                float* p = &data[(static_cast<size_t>(y) * W + x) * 4];
                p[0] = bright ? 6.f : 0.3f;
                p[1] = bright ? 4.f : 0.3f;
                p[2] = bright ? 2.f : 0.3f;
            }
        }
        auto tex = Texture::create(Image{std::move(data), static_cast<unsigned>(W), static_cast<unsigned>(H), 0});
        tex->format = Format::RGBA;
        tex->type = Type::Float;
        tex->colorSpace = ColorSpace::Linear;
        tex->mapping = Mapping::EquirectangularReflection;
        tex->needsUpdate();
        return tex;
    }

    std::shared_ptr<Mesh> mesh(const std::shared_ptr<BufferGeometry>& g, float r, float gr, float b,
                               float roughness, float metalness, const Vector3& at) {
        auto m = MeshStandardMaterial::create();
        m->color = Color(r, gr, b);
        m->roughness = roughness;
        m->metalness = metalness;
        auto out = Mesh::create(g, m);
        out->position.copy(at);
        return out;
    }

    std::vector<float> linear(const std::vector<unsigned char>& px) {
        std::vector<float> out(px.size());
        for (size_t i = 0; i < px.size(); ++i) out[i] = static_cast<float>(vktest::srgbByteToLinear(px[i]));
        return out;
    }

    double mean(const std::vector<float>& v) {
        double s = 0;
        for (float f : v) s += f;
        return s / static_cast<double>(v.size());
    }

    double rmse(const std::vector<float>& a, const std::vector<float>& b) {
        double s = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = a[i] - b[i];
            s += d * d;
        }
        return std::sqrt(s / static_cast<double>(a.size()));
    }

}// namespace

int main(int argc, char** argv) {
    const bool rr = argc > 1 && std::string(argv[1]) == "rr";
    auto vk = vktest::openHeadlessVulkan("VulkanEnvAnimation_test", kW, kH);
    if (!vk) return vktest::kSkipCode;
    VulkanRenderer& renderer = *vk.renderer;

    if (rr) {
        renderer.setRenderScale(1.f);
        renderer.setAutoExposure(false);
    } else {
        vktest::pinNativeOutput(renderer);
    }
    renderer.setBloomIntensity(0.f);
    renderer.setSharpenStrength(0.f);
    renderer.setEnvSunPolicy(Renderer::EnvSunPolicy::Off);
    renderer.toneMapping = ToneMapping::None;
    renderer.toneMappingExposure = 1.0f;

    Scene scene;
    const auto env = patchEnv();
    scene.environment = env;
    scene.background = env;
    scene.add(mesh(BoxGeometry::create(12.f, 0.2f, 12.f), 0.6f, 0.6f, 0.6f, 0.9f, 0.f, {0.f, -0.1f, 0.f}));
    scene.add(mesh(BoxGeometry::create(1.f, 1.f, 1.f), 0.8f, 0.3f, 0.2f, 0.8f, 0.f, {-1.4f, 0.5f, 0.f}));
    scene.add(mesh(BoxGeometry::create(0.8f, 1.8f, 0.8f), 0.3f, 0.6f, 0.8f, 0.7f, 0.f, {0.2f, 0.9f, -1.2f}));
    scene.add(mesh(SphereGeometry::create(0.7f, 64, 48), 0.9f, 0.9f, 0.9f, 0.25f, 1.f, {1.3f, 0.7f, 0.3f}));

    PerspectiveCamera camera(40.f, static_cast<float>(kW) / kH, 0.1f, 100.f);
    camera.position.set(0.f, 3.f, 6.f);
    camera.lookAt(Vector3{0.f, 0.5f, 0.f});
    camera.updateMatrixWorld();

    const auto render = [&](int frames) {
        for (int i = 0; i < frames; ++i) renderer.render(scene, camera);
    };
    const auto frame = [&] { return linear(renderer.readRGBPixels()); };
    const auto resets = [&] { return renderer.tlasStats().historyResets; };
    const auto settled = [&] {
        renderer.resetTemporalHistory();
        render(64);
        return frame();
    };
    const auto fade = [&](int i) {
        const float k = static_cast<float>(i + 1) / kRamp;
        scene.environmentIntensity = 1.f - 0.6f * k;
        scene.environmentRotation.set(0.f, 0.5f * k, 0.f);// 0.95 deg a frame
    };

    render(40);

    // [1] + [4]
    std::printf("[fade] environmentIntensity 1 -> 0.4, rotation 29 deg over %d frames\n", kRamp);
    auto before = resets();
    std::vector<float> mid, prev = frame();
    double flicker = 0;// mean frame-to-frame difference, the fade included
    for (int i = 0; i < kRamp; ++i) {
        fade(i);
        render(1);
        auto cur = frame();
        flicker += rmse(cur, prev) / kRamp;
        if (i == kRamp / 2) mid = cur;
        prev = std::move(cur);
    }
    const auto last = prev;
    check(resets() == before, "history resets during the fade: " + std::to_string(resets() - before) + " (want 0)");
    render(30);
    const auto after = frame();
    const auto refEnd = settled();
    render(1);
    const double noise = rmse(frame(), refEnd);
    fade(kRamp / 2);
    const auto refMid = settled();
    char line[256];
    std::snprintf(line, sizeof line, "30 still frames after the fade: mean %.4f vs restarted %.4f, rmse %.4f",
                  mean(after), mean(refEnd), rmse(after, refEnd));
    if (rr) std::printf("  %s\n", line);
    else check(std::abs(mean(after) - mean(refEnd)) < 0.02 * mean(refEnd) && rmse(after, refEnd) < 0.02, line);
    std::printf("  two settled frames differ by rmse %.4f\n", noise);
    std::printf("  mid fade vs settled: rmse %.4f, mean %+.1f %%\n", rmse(mid, refMid),
                100.0 * (mean(mid) / mean(refMid) - 1.0));
    std::printf("  last fade frame vs settled: rmse %.4f, mean %+.1f %%\n", rmse(last, refEnd),
                100.0 * (mean(last) / mean(refEnd) - 1.0));
    std::printf("  frame to frame during the fade: rmse %.4f\n", flicker);

    // [1b] A sky turning slowly, the case a day cycle is.
    std::printf("[slow turn] environmentRotation 0.1 deg a frame over %d frames\n", kRamp);
    scene.environmentIntensity = 1.f;
    scene.environmentRotation.set(0.f, 0.f, 0.f);
    renderer.resetTemporalHistory();
    render(40);
    before = resets();
    prev = frame();
    double slowFlicker = 0;
    for (int i = 0; i < kRamp; ++i) {
        scene.environmentRotation.set(0.f, static_cast<float>((i + 1) * 0.1 * math::PI / 180.0), 0.f);
        render(1);
        auto cur = frame();
        slowFlicker += rmse(cur, prev) / kRamp;
        prev = std::move(cur);
    }
    check(resets() == before, "history resets during the slow turn: " + std::to_string(resets() - before) + " (want 0)");
    const auto refSlow = settled();
    std::printf("  frame to frame rmse %.4f; last frame vs settled: rmse %.4f, mean %+.1f %%\n", slowFlicker,
                rmse(prev, refSlow), 100.0 * (mean(prev) / mean(refSlow) - 1.0));

    // [2]
    fade(kRamp - 1);
    render(10);
    before = resets();
    scene.environmentIntensity = 2.f;
    render(5);
    check(resets() == before + 1, "history resets on a jump to intensity 2: " + std::to_string(resets() - before) +
                                          " (want 1)");

    // [3]
    scene.environment = nullptr;
    scene.environmentIntensity = 1.f;
    scene.environmentRotation.set(0.f, 0.f, 0.f);
    scene.background = Color(0.6f, 0.7f, 0.9f);
    render(40);
    before = resets();
    for (int i = 0; i < kRamp; ++i) {
        const float k = static_cast<float>(i + 1) / kRamp;
        scene.background = Color(0.6f - 0.3f * k, 0.7f - 0.35f * k, 0.9f - 0.45f * k);
        render(1);
    }
    check(resets() == before,
          "history resets while the background colour fades: " + std::to_string(resets() - before) + " (want 0)");
    render(30);
    const auto colourAfter = frame();
    const auto colourRef = settled();
    std::snprintf(line, sizeof line, "30 still frames after the colour fade: mean %.4f vs restarted %.4f, rmse %.4f",
                  mean(colourAfter), mean(colourRef), rmse(colourAfter, colourRef));
    if (rr) std::printf("  %s\n", line);
    else
        check(std::abs(mean(colourAfter) - mean(colourRef)) < 0.02 * mean(colourRef) && rmse(colourAfter, colourRef) < 0.02,
              line);
    render(10);
    before = resets();
    scene.background = Color(0.9f, 0.2f, 0.2f);
    render(5);
    check(resets() == before + 1,
          "history resets on a jump in the background colour: " + std::to_string(resets() - before) + " (want 1)");

    // [5] A cloud deck lit by the environment follows a fade too.
    std::printf("[clouds] environmentIntensity 1 -> 0.4 under a deck over %d frames\n", kRamp);
    scene.environment = env;
    scene.background = env;
    scene.environmentIntensity = 1.f;
    VulkanRenderer::CloudSettings deck;
    deck.wind = Vector3(0.f, 0.f, 0.f);
    deck.evolveSpeed = 0.f;
    deck.coverage = 0.6f;
    renderer.setClouds(deck);
    camera.lookAt(Vector3{0.f, 12.f, 0.f});
    camera.updateMatrixWorld();
    render(60);
    const auto cloudStart = frame();
    before = resets();
    std::vector<float> cloudMid;
    for (int i = 0; i < kRamp; ++i) {
        scene.environmentIntensity = 1.f - 0.6f * static_cast<float>(i + 1) / kRamp;
        render(1);
        if (i == kRamp / 2) cloudMid = frame();
    }
    check(resets() == before, "history resets during the fade under clouds: " + std::to_string(resets() - before) +
                                      " (want 0)");
    const auto cloudLast = frame();
    const auto cloudRefEnd = settled();
    scene.environmentIntensity = 1.f - 0.6f * static_cast<float>(kRamp / 2 + 1) / kRamp;
    const auto cloudRefMid = settled();
    std::printf("  settled at 0.4 vs at 1: mean %+.1f %%\n", 100.0 * (mean(cloudRefEnd) / mean(cloudStart) - 1.0));
    std::printf("  mid fade vs settled: mean %+.1f %%; last fade frame: mean %+.1f %%\n",
                100.0 * (mean(cloudMid) / mean(cloudRefMid) - 1.0), 100.0 * (mean(cloudLast) / mean(cloudRefEnd) - 1.0));

    std::printf("env animation: %d failed\n", failures);
    return failures ? 1 : 0;
}
