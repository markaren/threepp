// VulkanCompressedPositionEdit_test: a geometry whose normals were narrowed by
// compressAttributes() takes a position edit like any other.
//
// The in-place refresh only knew float normals: an edit of such a geometry
// was dropped after its device drain, every frame, and the picture and the
// acceleration structure kept the old positions until something rebuilt the
// scene (GL drew the edit). Now its positions are uploaded and the normals
// left as they are; an edit of the narrowed normals themselves takes the
// structural rebuild, which reads them through the widening upload.
//
// A 1 m box, its normals and uvs narrowed. Lidar beams down -z find the box's
// +z face (2.5 m from the beam origin) where the edits put it.
//
// Plain exit-code program, like the other Vulkan tests here. Exits 42 (CTest
// "Skipped") when no Vulkan GPU is available. Headless: no window opens.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/core/BufferAttribute.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/helpers/LidarTypes.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"
#include "vulkan_test_util.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace threepp;
using vktest::check;
using vktest::failures;
using vktest::kSkipCode;

namespace {

    constexpr int kW = 160, kH = 120;
    constexpr float kTol = 2e-3f;

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    vktest::setEnv("THREEPP_VULKAN_VALIDATION", "1");

    auto vk = vktest::openHeadlessVulkan("VulkanCompressedPositionEdit_test", kW, kH);
    if (!vk) return kSkipCode;
    Canvas& canvas           = *vk.canvas;
    VulkanRenderer& renderer = *vk.renderer;
    vktest::pinNativeOutput(renderer);

    Scene scene;
    scene.background = Color(0.05f, 0.06f, 0.08f);
    auto sun         = DirectionalLight::create(Color(1.f, 1.f, 1.f), 2.f);
    sun->position.set(3.f, 6.f, 4.f);
    scene.add(sun);

    auto geom = BoxGeometry::create(1.f, 1.f, 1.f, 2, 2, 2);
    compressAttributes(*geom);
    check(geom->hasAttribute("normal") && geom->getAttribute<float>("normal") == nullptr,
          "the normals are narrowed");
    scene.add(Mesh::create(geom, MeshStandardMaterial::create()));

    PerspectiveCamera camera(40.f, float(kW) / float(kH), 0.1f, 100.f);
    camera.position.set(0.f, 0.f, 8.f);
    camera.lookAt(Vector3(0.f, 0.f, 0.f));

    double t         = 0.0;
    const auto frames = [&](int n) {
        for (int i = 0; i < n; ++i) {
            t += 1.0 / 60.0;
            renderer.setSimTime(t);
            canvas.animateOnce([&] { renderer.render(scene, camera); });
        }
    };
    const auto hitAt = [&](float x) {
        const std::vector<LidarBeam> beams{{Vector3(x, 0.f, 3.f), Vector3(0.f, 0.f, -1.f)}};
        std::vector<LidarReturn> rets;
        renderer.scanLidar(beams, rets);
        return (rets.size() == 1 && rets[0].returnNo > 0) ? rets[0].distance : 0.f;
    };
    auto& pos = geom->getAttribute<float>("position")->array();
    const std::vector<float> rest = pos;

    const std::uint32_t errorsBefore = vulkan::validationErrorCount();

    frames(4);
    std::printf("  [info] at rest: x=0.8 %.4f (want 0, a miss)\n", hitAt(0.8f));
    check(hitAt(0.8f) == 0.f, "at rest: the 1 m box does not reach x = 0.8");

    // Positions only: x stretched threefold.
    for (size_t i = 0; i < pos.size(); i += 3) pos[i] = rest[i] * 3.f;
    geom->getAttribute<float>("position")->needsUpdate();
    frames(3);
    std::printf("  [info] stretched: x=0.8 %.4f (want 2.5)\n", hitAt(0.8f));
    check(std::abs(hitAt(0.8f) - 2.5f) < kTol, "a position edit is traced");

    // Positions and the narrowed normals together: x moved 2 m along +x.
    for (size_t i = 0; i < pos.size(); i += 3) pos[i] = rest[i] + 2.f;
    geom->getAttribute<float>("position")->needsUpdate();
    geom->getAttribute("normal")->needsUpdate();
    frames(3);
    std::printf("  [info] moved with its normals: x=0 %.4f (want 0), x=2 %.4f (want 2.5)\n", hitAt(0.f), hitAt(2.f));
    check(hitAt(0.f) == 0.f && std::abs(hitAt(2.f) - 2.5f) < kTol,
          "a position edit with a normal edit is traced");

    const std::uint32_t errors = vulkan::validationErrorCount() - errorsBefore;
    check(errors == 0, "no validation errors (" + std::to_string(errors) + ")");

    if (failures) {
        std::printf("FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
