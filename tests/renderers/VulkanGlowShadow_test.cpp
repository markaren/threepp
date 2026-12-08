// VulkanGlowShadow_test: a surface that glows casts a ray-traced shadow like
// any other.
//
// The deferred shade and the probe pass used to pass every shadow ray through a
// surface whose emissive times intensity reached 1. A glowing box cast no
// shadow, not the sun's either, and the same went for the dark texels of a glow
// map at the usual factor of 1. A lamp that sits inside its own glowing housing
// says so on the housing instead (Object3D::setRayCastShadow(false)).
//
// Every reading is taken with the light under test on and off, so what the box
// itself sheds on the floor cancels and what is left is that light's share.
//   1. Sun, a box over a floor: no sun under it, glow or no glow.
//   2. A point lamp inside a closed glowing box: nothing of it reaches the
//      floor, unless the box casts no ray shadow, and then it does.
//
// Twice: ray traced where the GPU can, and in the no-ray-tracing mode, where
// the shadow maps follow the same rules.
//
// Plain exit-code program like VulkanGolden_test; exits 42 (CTest "Skipped")
// without a Vulkan GPU.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/PointLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <cstdio>
#include <utility>
#include <vector>

using namespace threepp;
using vktest::check;

namespace {

    constexpr int kW = 384, kH = 240;
    constexpr int kSettleFrames = 90;

}// namespace

int main() {

    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto gpu = vktest::openHeadlessVulkan("VulkanGlowShadow_test", kW, kH);
    if (!gpu) return vktest::kSkipCode;
    Canvas& canvas = *gpu.canvas;
    VulkanRenderer& renderer = *gpu.renderer;

    renderer.setDenoise(true);
    vktest::pinNativeOutput(renderer);
    renderer.setBloomIntensity(0.f);
    renderer.toneMapping = ToneMapping::None;
    renderer.toneMappingExposure = 1.0f;

    Scene scene;
    scene.background = Color(0.f, 0.f, 0.f);

    PerspectiveCamera camera(40.f, static_cast<float>(kW) / kH, 0.1f, 100.f);
    camera.position.set(0, 5, 6);
    camera.lookAt(Vector3{0, 0.3f, 0});
    camera.updateMatrixWorld();

    const auto floorMat = MeshStandardMaterial::create();
    floorMat->color = Color(0.5f, 0.5f, 0.5f);
    floorMat->roughness = 1.f;
    auto floor = Mesh::create(PlaneGeometry::create(30.f, 30.f), floorMat);
    floor->rotation.x = -math::PI / 2;
    scene.add(floor);

    const auto glow = MeshStandardMaterial::create();
    glow->color = Color(0.25f, 0.1f, 0.08f);
    glow->emissive = Color(1.f, 1.f, 1.f);
    auto box = Mesh::create(BoxGeometry::create(1.2f, 0.5f, 1.2f), glow);
    box->position.set(0, 1.2f, 0);
    scene.add(box);
    // Closed, around the lamp of case 2.
    auto lantern = Mesh::create(BoxGeometry::create(0.5f, 0.5f, 0.5f), glow);
    lantern->position.copy(box->position);
    // Neither is sampled as a light: less noise under the readings.
    renderer.setEmissiveCastsLight(*box, false);
    renderer.setEmissiveCastsLight(*lantern, false);

    // castShadow: what gives a light its map without ray tracing.
    auto sun = DirectionalLight::create(0xffffff, 2.f);
    sun->position.set(6.f, 6.f, 1.f);
    sun->castShadow = true;
    scene.add(sun);
    auto lamp = PointLight::create(0xffffff, 8.f, 0.f, 2.f);
    lamp->position.copy(box->position);
    lamp->castShadow = true;

    std::vector<unsigned char> black(4 * 4 * 4, 0);
    const auto blackMap = Texture::create(Image{black, 4, 4});
    blackMap->needsUpdate();

    const auto settle = [&] {
        for (int i = 0; i < kSettleFrames; ++i) {
            canvas.animateOnce([&] { renderer.render(scene, camera); });
        }
        return renderer.readRGBPixels();
    };
    // Linear luminance of a 9x9 patch of the frame around a point of the floor.
    const auto at = [&](const std::vector<unsigned char>& rgb, float x, float z) {
        Vector3 p(x, 0.f, z);
        p.project(camera);
        const int cx = static_cast<int>((p.x + 1.f) * 0.5f * kW);
        const int cy = static_cast<int>((1.f - p.y) * 0.5f * kH);
        double sum = 0.0;
        for (int y = cy - 4; y <= cy + 4; ++y) {
            for (int u = cx - 4; u <= cx + 4; ++u) {
                const size_t i = (static_cast<size_t>(y) * kW + u) * 3;
                sum += 0.2126 * vktest::srgbByteToLinear(rgb[i]) + 0.7152 * vktest::srgbByteToLinear(rgb[i + 1]) +
                       0.0722 * vktest::srgbByteToLinear(rgb[i + 2]);
            }
        }
        return sum / 81.0;
    };
    // What `light` adds to two floor points.
    const auto share = [&](Light& light, float x0, float x1) {
        const float full = light.intensity;
        const auto on = settle();
        light.intensity = 0.f;
        const auto off = settle();
        light.intensity = full;
        return std::pair{at(on, x0, -0.2f) - at(off, x0, -0.2f), at(on, x1, -0.2f) - at(off, x1, -0.2f)};
    };

    char line[256];
    const struct {
        const char* name;
        float intensity;
        bool mapped;
    } suns[] = {{"no glow", 0.f, false}, {"glow 1", 1.f, false}, {"glow 1, black map", 1.f, true}};
    for (const auto& c : suns) {
        glow->emissiveIntensity = c.intensity;
        glow->emissiveMap = c.mapped ? blackMap : nullptr;
        glow->needsUpdate();
        const auto [under, beside] = share(*sun, -1.2f, 1.8f);
        std::snprintf(line, sizeof line, "sun, %s: under the box %.4f, beside it %.4f", c.name, under, beside);
        check(beside > 0.1 && under < 0.1 * beside, line);
    }

    glow->emissiveIntensity = 1.5f;
    glow->emissiveMap = nullptr;
    glow->needsUpdate();
    scene.remove(*box);
    scene.remove(*sun);
    scene.add(lantern);
    scene.add(lamp);
    const auto closed = share(*lamp, -1.8f, 1.8f);
    lantern->setRayCastShadow(false);
    const auto open = share(*lamp, -1.8f, 1.8f);
    std::snprintf(line, sizeof line, "lamp in a housing that casts no ray shadow: floor %.4f and %.4f",
                  open.first, open.second);
    check(open.first > 0.03 && open.second > 0.03, line);
    std::snprintf(line, sizeof line, "lamp in a housing that casts: floor %.4f and %.4f", closed.first, closed.second);
    check(closed.first < 0.1 * open.first && closed.second < 0.1 * open.second, line);

    std::printf("glow shadow: %d failed\n", vktest::failures);
    return vktest::failures == 0 ? 0 : 1;
}
