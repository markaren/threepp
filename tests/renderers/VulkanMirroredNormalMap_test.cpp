// VulkanMirroredNormalMap_test - a normal map leans the surface the way its
// picture says on VulkanRenderer, whichever way the UVs run.
//
// The G-buffer and the path tracer used to take cross(N, T) for the picture's
// upward axis, which is right only where the picture is not mirrored: on a
// model that lays both its sides on one half of the texture, every dent of one
// side was a bump. The plates are mirrored_relief_plates.hpp's, and
// GLMirroredNormalMap_test holds GL to the same numbers.
//
//   1. The G-buffer drawn straight.
//   2. The path tracer (skipped without ray query).
//   3. A map marked the other way up (Texture::flipY) while it is on screen.
//   4. The G-buffer drawn as a visibility buffer, whose derivatives are
//      worked out from the triangle.
//
// ctest runs it twice: as is (ray traced where the GPU can) and with
// THREEPP_VULKAN_NO_RT=1. Plain exit-code program, like the other renderer
// tests here. Exits 42 (CTest "Skipped") when no Vulkan GPU is available.

#include "threepp/threepp.hpp"

#include "threepp/renderers/VulkanRenderer.hpp"

#include "mirrored_relief_plates.hpp"
#include "vulkan_test_util.hpp"

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kSize = 256;

    using vktest::check;
    using vktest::failures;

    // A picture's brightness, top row first.
    using Picture = std::function<double(int, int)>;

    Picture frame(VulkanRenderer& renderer, Scene& scene, Camera& camera) {
        renderer.resetTemporalHistory();
        for (int i = 0; i < 24; ++i) renderer.render(scene, camera);
        return [px = renderer.readRGBPixels()](int x, int y) {
            const std::size_t i = 3 * static_cast<std::size_t>(y * kSize + x);
            return i < px.size() ? vktest::srgbByteToLinear(px[i]) : 0.;
        };
    }

    reliefplates::Seen lookAt(DirectionalLight& light, const std::function<Picture()>& picture) {
        reliefplates::Seen seen;
        for (int which = 0; which < 4; ++which) {
            light.position.copy(reliefplates::towardsLight(which)).multiplyScalar(5.f);
            const auto of = picture();
            for (int plate = 0; plate < 16; ++plate) seen.lit[plate][which] = reliefplates::middle(plate, kSize, of);
        }
        return seen;
    }

    // `turned`: the maps are marked the other way up, so the picture's top lies the other way.
    void compare(const reliefplates::Seen& seen, bool turned = false) {
        for (int i = 0; i < 16; ++i) {
            const reliefplates::Plate plate(i);
            const double right = plate.right() * reliefplates::kLeanRight, up = (turned ? -1. : 1.) * plate.up() * reliefplates::kLeanUp;
            char text[200];
            std::snprintf(text, sizeof text, "%-58s leans right %+.3f (%+.3f), up %+.3f (%+.3f)", plate.name().c_str(),
                          seen.leansRight(i), right, seen.leansUp(i), up);
            check(std::abs(seen.leansRight(i) - right) < 0.03 && std::abs(seen.leansUp(i) - up) < 0.03, text);
        }
    }

}// namespace

int main() {
    std::printf("VulkanMirroredNormalMap_test\n");

    bool rayTraced = false;
    for (const bool visibilityBuffer : {false, true}) {
        vktest::setEnv("THREEPP_VK_VISIBILITY_BUFFER", visibilityBuffer ? "1" : "0");
        auto vk = vktest::openHeadlessVulkan("VulkanMirroredNormalMap_test", kSize, kSize);
        vktest::setEnv("THREEPP_VK_VISIBILITY_BUFFER", "");
        if (!vk) return vktest::kSkipCode;
        VulkanRenderer& renderer = *vk.renderer;
        rayTraced = renderer.rayTracingSupported();
        vktest::pinNativeOutput(renderer);
        renderer.setBloomIntensity(0.f);
        renderer.toneMapping = ToneMapping::None;
        renderer.toneMappingExposure = 1.f;

        Scene scene;
        scene.environment = vktest::constantEnv(0.f);
        reliefplates::addTo(scene);
        auto light = DirectionalLight::create(Color(1, 1, 1), 2.f);
        scene.add(light);
        // From far off, so that every plate is seen straight on; the grid fills the picture.
        auto camera = PerspectiveCamera::create(2.f * 180.f / 3.14159265f * std::atan(1.f / 20.f), 1.f, 0.1f, 100.f);
        camera->position.set(0, 0, 20);
        camera->lookAt(Vector3{0, 0, 0});

        std::printf("\n[%d] the G-buffer %s (%s)\n", visibilityBuffer ? 4 : 1, visibilityBuffer ? "as a visibility buffer" : "drawn straight",
                    rayTraced ? "ray traced" : "no ray tracing");
        compare(lookAt(*light, [&] { return frame(renderer, scene, *camera); }));
        if (visibilityBuffer) continue;

        if (rayTraced) {
            std::printf("\n[2] the path tracer\n");
            VulkanRenderer::PathTraceParams params;
            params.maxBounces = 1;
            compare(lookAt(*light, [&]() -> Picture {
                std::vector<float> rgb;
                int w = 0, h = 0;
                const bool ok = renderer.pathTrace(scene, *camera, 32, rgb, w, h, params) && w == kSize && h == kSize;
                return [ok, rgb](int x, int y) { return ok ? static_cast<double>(rgb[3 * static_cast<std::size_t>(y * kSize + x)]) : 0.; };
            }));
        }

        std::printf("\n[3] the maps marked the other way up\n");
        scene.traverseType<Mesh>([](Mesh& mesh) {
            auto* material = mesh.materialAs<MeshStandardMaterial>();
            const int index = static_cast<int>(std::lround((mesh.position.x + 1.f) * reliefplates::kSide / 2.f - 0.5f)) +
                              reliefplates::kSide * static_cast<int>(std::lround((1.f - mesh.position.y) * reliefplates::kSide / 2.f - 0.5f));
            material->normalMap->flipY = reliefplates::Plate(index).topDown;
            material->needsUpdate();
        });
        compare(lookAt(*light, [&] { return frame(renderer, scene, *camera); }), true);
    }

    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "PASS" : "FAIL", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
