// VulkanSkinnedNoSkeleton_test: a SkinnedMesh with no skeleton is in the ray
// tracer's TLAS on every frame, not on the first alone.
//
// A SkinnedMesh with bones has a TLAS instance of its own, built from its posed
// BLAS. One without a skeleton (or with a skeleton of no bones) is plain
// geometry to the TLAS: the structural build gave it an instance of its
// geometry's record, but the lean fill that follows every frame on which only
// something moved skipped every skinned entry for want of a skeleton, so the
// first refit found one instance fewer than the TLAS was built with (a warning
// and a promoted full build) and from then on no ray hit the mesh: no traced
// shadow, reflection, GI bounce or lidar return. Both now ask the same question.
//
// A lidar beam aimed at the mesh reads the TLAS directly. A box that moves every
// frame keeps the scene on the lean path (no structural rebuild), and the beam is
// fired on the frame that built the scene and on several lean ones.
//
// Plain exit-code program, like the other Vulkan tests here. Exits 42 (CTest
// "Skipped") when no Vulkan GPU is available. Headless: no window opens.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/helpers/LidarTypes.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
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
using vktest::failures;
using vktest::kSkipCode;

namespace {

    constexpr int kW = 192, kH = 128;

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    vktest::setEnv("THREEPP_VULKAN_VALIDATION", "1");

    auto vk = vktest::openHeadlessVulkan("VulkanSkinnedNoSkeleton_test", kW, kH);
    if (!vk) return kSkipCode;
    Canvas& canvas           = *vk.canvas;
    VulkanRenderer& renderer = *vk.renderer;
    vktest::pinNativeOutput(renderer);

    Scene scene;
    scene.background = Color(0.05f, 0.06f, 0.08f);
    auto sun         = DirectionalLight::create(Color(1.f, 1.f, 1.f), 2.f);
    sun->position.set(3.f, 6.f, 4.f);
    scene.add(sun);
    auto floor = Mesh::create(PlaneGeometry::create(20.f, 20.f), MeshStandardMaterial::create());
    floor->rotateX(-math::PI / 2.f);
    scene.add(floor);

    // No bind(): the mesh has no skeleton.
    constexpr float kRadius = 0.5f;
    auto skinned = SkinnedMesh::create(SphereGeometry::create(kRadius, 32, 24), MeshStandardMaterial::create());
    skinned->position.set(-1.2f, 1.f, 0.f);
    scene.add(skinned);
    // The mover that keeps every later frame on the lean path.
    auto mover = Mesh::create(BoxGeometry::create(0.4f, 0.4f, 0.4f), MeshStandardMaterial::create());
    mover->position.set(1.f, 0.5f, 0.f);
    scene.add(mover);

    PerspectiveCamera camera(50.f, float(kW) / float(kH), 0.1f, 100.f);
    camera.position.set(0.f, 1.5f, 6.f);
    camera.lookAt(Vector3(0.f, 0.8f, 0.f));

    double t         = 0.0;
    int frames       = 0;
    const auto frame = [&] {
        t += 1.0 / 60.0;
        ++frames;
        mover->position.x = 1.f + 0.05f * float(frames % 9);
        renderer.setSimTime(t);
        canvas.animateOnce([&] { renderer.render(scene, camera); });
    };

    // From in front of the mesh straight at it, and from above straight down
    // at the floor (the control: the TLAS answers at all).
    const Vector3 eye(-1.2f, 1.f, 5.f);
    const std::vector<LidarBeam> beams{{eye, Vector3(0.f, 0.f, -1.f)},
                                       {Vector3(0.f, 3.f, 3.f), Vector3(0.f, -1.f, 0.f)}};
    const auto beamHits = [&] {
        std::vector<LidarReturn> rets;
        renderer.scanLidar(beams, rets);
        struct Hits {
            bool skinned = false, floor = false;
        } h;
        if (rets.size() == 2) {
            h.skinned = rets[0].returnNo > 0 && std::abs(rets[0].distance - (5.f - kRadius)) < 0.05f;
            h.floor   = rets[1].returnNo > 0 && std::abs(rets[1].distance - 3.f) < 0.05f;
        }
        return h;
    };

    const std::uint32_t errorsBefore = vulkan::validationErrorCount();

    frame();
    auto h = beamHits();
    check(h.floor, "the lidar sees the floor on the frame that built the scene");
    check(h.skinned, "the lidar sees the mesh without a skeleton on the frame that built the scene");
    const auto rebuilds = renderer.tlasStats().structuralRebuilds;

    for (int round = 0; round < 4; ++round) {
        for (int i = 0; i < 3; ++i) frame();
        h = beamHits();
        check(h.floor, "lean frames " + std::to_string(round + 1) + ": the lidar sees the floor");
        check(h.skinned, "lean frames " + std::to_string(round + 1) + ": the lidar sees the mesh without a skeleton");
    }
    check(renderer.tlasStats().structuralRebuilds == rebuilds, "the frames after the first were lean (no structural rebuild)");

    // Not asserted: whether the raster draws the mesh is another question. The
    // brightest pixel where it stands, against the sky at the same height.
    {
        const auto px = renderer.readRGBPixels();
        const auto fb = renderer.framebufferSize();
        const auto at = [&](float wx, float wy, float wz) {
            Vector3 p(wx, wy, wz);
            p.project(camera);
            const int cx = int((p.x * 0.5f + 0.5f) * float(fb.width()));
            const int cy = int((1.f - (p.y * 0.5f + 0.5f)) * float(fb.height()));
            unsigned best = 0;
            for (int y = cy - 2; y <= cy + 2; ++y)
                for (int x = cx - 2; x <= cx + 2; ++x) {
                    if (x < 0 || y < 0 || x >= fb.width() || y >= fb.height()) continue;
                    const std::size_t o = (std::size_t(y) * std::size_t(fb.width()) + std::size_t(x)) * 3u;
                    if (o + 2 < px.size())
                        for (int c = 0; c < 3; ++c) best = px[o + std::size_t(c)] > best ? px[o + std::size_t(c)] : best;
                }
            return best;
        };
        std::printf("  [info] brightest pixel at the mesh %u, at the sky above it %u\n", at(-1.2f, 1.f, 0.f),
                    at(-1.2f, 3.5f, -8.f));
    }

    const std::uint32_t errors = vulkan::validationErrorCount() - errorsBefore;
    check(errors == 0, "no validation errors (" + std::to_string(errors) + ")");

    if (failures) {
        std::printf("FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
