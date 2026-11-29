// VulkanGltfNormalMap_test - a glTF normal map on VulkanRenderer leans the
// surface the way the map says, with and without a TANGENT attribute, and
// Texture::flipY does not change what Vulkan draws.
//
// The G-buffer builds a normal map's frame from screen-space derivatives with
// the bitangent cross(N, T), which points up the picture for either row order,
// so it reads a glTF map correctly as it is. Texture::flipY is for GLRenderer,
// whose derivative frame runs along +v instead (GLGltfNormalMap_test); Vulkan
// must not read it. The fixture is gltf_relief_quad.hpp: a quad whose normal
// map leans it up the picture (world +Y), lit once from above and once from
// below.
//
//   1. No TANGENT: brighter lit from above.
//   2. TANGENT: the same.
//   3. The map's flipY set the other way: the same frame.
//   4. No validation errors.
//
// ctest runs it twice: as is (ray traced where the GPU can) and with
// THREEPP_VULKAN_NO_RT=1. Plain exit-code program, like the other renderer
// tests here. Exits 42 (CTest "Skipped") when no Vulkan GPU is available.

#include "threepp/threepp.hpp"

#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"

#include "gltf_relief_quad.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kW = 160, kH = 160;

    using vktest::check;
    using vktest::failures;
    using vktest::srgbByteToLinear;

    // The frame once the histories have settled on this setup.
    std::vector<unsigned char> settle(VulkanRenderer& r, Scene& scene, Camera& cam) {
        for (int i = 0; i < 4; ++i) r.render(scene, cam);
        r.resetTemporalHistory();
        for (int i = 0; i < 40; ++i) r.render(scene, cam);
        return r.readRGBPixels();
    }

    // Mean linear luminance of the middle of the frame, all of it the quad.
    double middle(const std::vector<unsigned char>& px) {
        if (px.size() != std::size_t(kW) * kH * 3) return -1.0;
        double s = 0;
        int n = 0;
        for (int y = kH / 4; y < 3 * kH / 4; ++y)
            for (int x = kW / 4; x < 3 * kW / 4; ++x) {
                const unsigned char* p = &px[(std::size_t(y) * kW + x) * 3];
                s += 0.2126 * srgbByteToLinear(p[0]) + 0.7152 * srgbByteToLinear(p[1]) + 0.0722 * srgbByteToLinear(p[2]);
                ++n;
            }
        return s / n;
    }

    struct Lit {
        double above = 0, below = 0;
        std::vector<unsigned char> aboveFrame;
    };

    Lit litBothWays(VulkanRenderer& r, Scene& scene, Camera& cam, DirectionalLight& light) {
        Lit lit;
        light.position.copy(reliefquad::lightAbove(false)).multiplyScalar(5.f);
        lit.aboveFrame = settle(r, scene, cam);
        lit.above = middle(lit.aboveFrame);
        light.position.copy(reliefquad::lightBelow(false)).multiplyScalar(5.f);
        lit.below = middle(settle(r, scene, cam));
        return lit;
    }

}// namespace

int main() {
    std::printf("VulkanGltfNormalMap_test\n");

    auto vk = vktest::openHeadlessVulkan("VulkanGltfNormalMap_test", kW, kH);
    if (!vk) return vktest::kSkipCode;
    VulkanRenderer& renderer = *vk.renderer;
    const std::uint32_t errorsBefore = vulkan::validationErrorCount();
    std::printf("mode: %s\n", renderer.rayTracingSupported() ? "ray traced" : "no ray tracing");

    vktest::pinNativeOutput(renderer);
    renderer.setBloomIntensity(0.f);
    renderer.toneMapping = ToneMapping::None;
    renderer.toneMappingExposure = 1.0f;

    Scene scene;
    scene.environment = vktest::constantEnv(0.f);
    auto sun = DirectionalLight::create(Color(1, 1, 1), 2.f);
    scene.add(sun);

    // The 2 m quad at 4 m under 30 degrees: it fills the middle half measured.
    auto camera = PerspectiveCamera::create(30, 1.f, 0.1f, 100.f);
    camera->position.set(0, 0, 4);
    camera->lookAt(Vector3{0, 0, 0});

    std::shared_ptr<Mesh> quad;
    const auto show = [&](const std::shared_ptr<Mesh>& mesh) {
        if (quad) scene.remove(*quad);
        quad = mesh;
        scene.add(quad);
    };

    // ── 1. No TANGENT ───────────────────────────────────────────────────────
    std::printf("\n[1] no TANGENT\n");
    auto plain = reliefquad::load({});
    check(plain != nullptr, "the quad loads");
    if (!plain) return 1;
    show(plain);
    const Lit noTangent = litBothWays(renderer, scene, *camera, *sun);
    std::printf("  lit from above %.4f, from below %.4f\n", noTangent.above, noTangent.below);
    check(noTangent.above > 0.05, "the light reaches the quad");
    check(noTangent.above > 2.0 * noTangent.below, "the surface leans up the picture");

    // ── 2. TANGENT ──────────────────────────────────────────────────────────
    std::printf("\n[2] TANGENT\n");
    auto tangent = reliefquad::load({.tangents = true});
    check(tangent != nullptr && tangent->geometry()->hasAttribute("tangent"), "the quad loads with its tangents");
    if (!tangent) return 1;
    show(tangent);
    const Lit withTangent = litBothWays(renderer, scene, *camera, *sun);
    std::printf("  lit from above %.4f, from below %.4f\n", withTangent.above, withTangent.below);
    check(withTangent.above > 2.0 * withTangent.below, "the surface leans up the picture");

    // ── 3. flipY the other way ──────────────────────────────────────────────
    std::printf("\n[3] the normal map's flipY set the other way\n");
    {
        show(plain);
        auto* material = plain->materialAs<MeshStandardMaterial>();
        check(material && material->normalMap && !material->normalMap->flipY, "the glTF map is marked top-down");
        if (material && material->normalMap) {
            material->normalMap->flipY = true;
            material->needsUpdate();
        }
        const Lit flipped = litBothWays(renderer, scene, *camera, *sun);
        int worst = 0;
        if (flipped.aboveFrame.size() == noTangent.aboveFrame.size()) {
            for (std::size_t i = 0; i < flipped.aboveFrame.size(); ++i)
                worst = std::max(worst, std::abs(int(flipped.aboveFrame[i]) - int(noTangent.aboveFrame[i])));
        } else {
            worst = 255;
        }
        std::printf("  lit from above %.4f, from below %.4f; largest byte difference from [1]: %d\n",
                    flipped.above, flipped.below, worst);
        check(std::abs(flipped.above - noTangent.above) <= 0.002 * noTangent.above &&
                      std::abs(flipped.below - noTangent.below) <= 0.002 * std::max(noTangent.below, 0.01),
              "Vulkan does not read the flag");
        check(worst <= 2, "the frame lit from above is the same frame");
    }

    // ── 4. Validation ───────────────────────────────────────────────────────
    if (!vulkan::validationActive()) {
        std::printf("\n[note] no validation layer (THREEPP_VULKAN_VALIDATION=1 asks for it): the zero-error\n"
                    "       check is skipped.\n");
    } else {
        const std::uint32_t errs = vulkan::validationErrorCount() - errorsBefore;
        std::printf("\n[info] validation errors: %u\n", errs);
        check(errs == 0, "the normal-map path provokes no validation errors");
    }

    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "PASS" : "FAIL", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
