// VulkanSkinnedStillPose_test: a SkinnedMesh posed before its first frame and
// then held still is where the ray tracer looks for it, not where its bind pose
// stood.
//
// The first frame's TLAS is built before that frame skins the mesh, so it
// cached the BLAS's box in the bind pose, and a pose that never changed again
// never refit it: rays that missed the bind pose's box missed the character
// (a posed character's traced shadows, reflections and GI came from the bind
// pose's place). A 1 m box with one bone, the bone moved 2 m along +x before
// the first frame, then left alone: lidar beams must find the box there, at
// the first frames and after many, and find nothing where it stood at bind.
// A second box that moves on later frames is the control (its pose changes,
// so every one of its frames refits).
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
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;
using vktest::check;
using vktest::failures;
using vktest::kSkipCode;

namespace {

    constexpr int kW = 160, kH = 120;
    constexpr float kTol = 2e-3f;

    struct Rig {
        std::shared_ptr<SkinnedMesh> mesh;
        std::shared_ptr<Bone> bone;
    };

    // A 1 m box centred at `at`, one bone at its centre that every vertex
    // follows fully, bound the way GLTFLoader binds (identity bindMatrix,
    // inverse-bind = the inverse of the bone's world matrix at bind).
    Rig makeRig(Scene& scene, const Vector3& at) {
        auto geom = BoxGeometry::create(1.f, 1.f, 1.f);
        geom->translate(at.x, at.y, at.z);
        const auto count = geom->getAttribute<float>("position")->count();
        std::vector<float> indices(count * 4, 0.f);
        std::vector<float> weights(count * 4, 0.f);
        for (unsigned i = 0; i < count; ++i) weights[i * 4] = 1.f;
        geom->setAttribute("skinIndex", FloatBufferAttribute::create(std::move(indices), 4));
        geom->setAttribute("skinWeight", FloatBufferAttribute::create(std::move(weights), 4));

        auto mesh = SkinnedMesh::create(geom, MeshStandardMaterial::create());
        scene.add(mesh);
        auto bone = Bone::create();
        bone->position.copy(at);
        scene.add(bone);
        scene.updateMatrixWorld(true);
        Matrix4 boneInverse(*bone->matrixWorld);
        boneInverse.invert();
        mesh->bind(Skeleton::create({bone}, {boneInverse}), Matrix4());
        return {mesh, bone};
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    vktest::setEnv("THREEPP_VULKAN_VALIDATION", "1");

    auto vk = vktest::openHeadlessVulkan("VulkanSkinnedStillPose_test", kW, kH);
    if (!vk) return kSkipCode;
    Canvas& canvas           = *vk.canvas;
    VulkanRenderer& renderer = *vk.renderer;
    vktest::pinNativeOutput(renderer);

    Scene scene;
    scene.background = Color(0.05f, 0.06f, 0.08f);
    auto sun         = DirectionalLight::create(Color(1.f, 1.f, 1.f), 2.f);
    sun->position.set(3.f, 6.f, 4.f);
    scene.add(sun);

    // Both bound at x = 0; the still one posed 2 m along +x before any frame.
    const Rig still = makeRig(scene, Vector3(0.f, 1.f, 0.f));
    const Rig moved = makeRig(scene, Vector3(0.f, 4.f, 0.f));
    still.bone->position.x = 2.f;
    scene.updateMatrixWorld(true);

    PerspectiveCamera camera(40.f, float(kW) / float(kH), 0.1f, 100.f);
    camera.position.set(1.f, 2.5f, 8.f);
    camera.lookAt(Vector3(1.f, 2.5f, 0.f));

    double t         = 0.0;
    const auto frame = [&] {
        t += 1.0 / 60.0;
        renderer.setSimTime(t);
        canvas.animateOnce([&] { renderer.render(scene, camera); });
    };

    // Down the -z axis through (x, y): the distance from z = 3 to the box's
    // +z face (2.5 when the box stands there), 0 on a miss.
    const auto hitAt = [&](float x, float y) {
        const std::vector<LidarBeam> beams{{Vector3(x, y, 3.f), Vector3(0.f, 0.f, -1.f)}};
        std::vector<LidarReturn> rets;
        renderer.scanLidar(beams, rets);
        return (rets.size() == 1 && rets[0].returnNo > 0) ? rets[0].distance : 0.f;
    };
    const auto expectAt = [&](const std::string& what, float x, float y) {
        const float there = hitAt(x, y), bind = hitAt(0.f, y);
        std::printf("  [info] %s: at x=%.1f %.4f (want 2.5), at its bind place %.4f (want 0, a miss)\n",
                    what.c_str(), x, there, bind);
        check(std::abs(there - 2.5f) < kTol, what + ": the box is where its pose puts it");
        check(bind == 0.f, what + ": nothing where the bind pose stood");
    };

    const std::uint32_t errorsBefore = vulkan::validationErrorCount();

    for (int i = 0; i < 3; ++i) frame();
    expectAt("posed before the first frame, 3 frames", 2.f, 1.f);
    for (int i = 0; i < 30; ++i) frame();
    expectAt("posed before the first frame, 33 frames", 2.f, 1.f);

    // The control: a pose that changes on a later frame and then holds.
    moved.bone->position.x = 2.f;
    for (int i = 0; i < 3; ++i) frame();
    expectAt("moved on frame 34", 2.f, 4.f);
    expectAt("posed before the first frame, still", 2.f, 1.f);

    const std::uint32_t errors = vulkan::validationErrorCount() - errorsBefore;
    check(errors == 0, "no validation errors (" + std::to_string(errors) + ")");

    if (failures) {
        std::printf("FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
