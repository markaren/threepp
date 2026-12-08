// VulkanDeformerGeometrySwap_test: a deforming mesh handed another geometry,
// while the old one stays alive elsewhere, draws and traces the new one.
//
// The per-mesh deform states (morphed, skinned) are kept by the mesh's address
// and were returned as they were built: after setGeometry the morph refresh
// copied the new geometry's vertices into the old, smaller buffers and built
// the acceleration structure with the new counts, and a skinned mesh traced
// its old geometry for good. So did a skinned mesh bound to a skeleton with
// more bones than its state's bone ring holds.
//
// Each case: a small box (0.5 m) at the origin rendered a few frames, then the
// mesh gets a larger box (2 m, more vertices) with the small one held by the
// test, and lidar beams down -z must meet the large box's face where the small
// box never reached. Validation stays clean throughout.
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
#include "threepp/objects/Mesh.hpp"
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

    // A box of side `size` centred at `at`, `seg` segments a side.
    std::shared_ptr<BufferGeometry> box(float size, unsigned seg, const Vector3& at) {
        auto g = BoxGeometry::create(size, size, size, seg, seg, seg);
        g->translate(at.x, at.y, at.z);
        return g;
    }

    // One relative morph target that moves nothing (the blend is the rest
    // shape at any weight), so the mesh takes the morphed path.
    std::shared_ptr<BufferGeometry> morphed(std::shared_ptr<BufferGeometry> g) {
        const auto count = g->getAttribute<float>("position")->count();
        g->getOrCreateMorphAttribute("position")->emplace_back(
                FloatBufferAttribute::create(std::vector<float>(count * 3, 0.f), 3));
        g->morphTargetsRelative = true;
        return g;
    }

    // Skin attributes: every vertex follows bone `bone` fully.
    std::shared_ptr<BufferGeometry> skinned(std::shared_ptr<BufferGeometry> g, float bone) {
        const auto count = g->getAttribute<float>("position")->count();
        std::vector<float> indices(count * 4, 0.f), weights(count * 4, 0.f);
        for (unsigned i = 0; i < count; ++i) {
            indices[i * 4] = bone;
            weights[i * 4] = 1.f;
        }
        g->setAttribute("skinIndex", FloatBufferAttribute::create(std::move(indices), 4));
        g->setAttribute("skinWeight", FloatBufferAttribute::create(std::move(weights), 4));
        return g;
    }

    // A skeleton of `n` bones at the origin, bound the way GLTFLoader binds.
    std::shared_ptr<Skeleton> skeleton(Scene& scene, size_t n, std::vector<std::shared_ptr<Bone>>& keep) {
        std::vector<std::shared_ptr<Bone>> bones;
        std::vector<Matrix4> inverses;
        for (size_t i = 0; i < n; ++i) {
            auto b = Bone::create();
            scene.add(b);
            bones.push_back(b);
            keep.push_back(b);
        }
        scene.updateMatrixWorld(true);
        for (const auto& b : bones) {
            Matrix4 inv(*b->matrixWorld);
            inv.invert();
            inverses.push_back(inv);
        }
        return Skeleton::create(bones, inverses);
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    vktest::setEnv("THREEPP_VULKAN_VALIDATION", "1");

    auto vk = vktest::openHeadlessVulkan("VulkanDeformerGeometrySwap_test", kW, kH);
    if (!vk) return kSkipCode;
    Canvas& canvas           = *vk.canvas;
    VulkanRenderer& renderer = *vk.renderer;
    vktest::pinNativeOutput(renderer);

    Scene scene;
    scene.background = Color(0.05f, 0.06f, 0.08f);
    auto sun         = DirectionalLight::create(Color(1.f, 1.f, 1.f), 2.f);
    sun->position.set(3.f, 6.f, 4.f);
    scene.add(sun);

    PerspectiveCamera camera(40.f, float(kW) / float(kH), 0.1f, 100.f);
    camera.position.set(0.f, 3.f, 12.f);
    camera.lookAt(Vector3(0.f, 3.f, 0.f));

    double t         = 0.0;
    const auto frame = [&] {
        t += 1.0 / 60.0;
        renderer.setSimTime(t);
        canvas.animateOnce([&] { renderer.render(scene, camera); });
    };
    const auto frames = [&](int n) {
        for (int i = 0; i < n; ++i) frame();
    };

    // Down the -z axis through (x, y) from z = 3: the distance to the first
    // face met, 0 on a miss.
    const auto hitAt = [&](float x, float y) {
        const std::vector<LidarBeam> beams{{Vector3(x, y, 3.f), Vector3(0.f, 0.f, -1.f)}};
        std::vector<LidarReturn> rets;
        renderer.scanLidar(beams, rets);
        return (rets.size() == 1 && rets[0].returnNo > 0) ? rets[0].distance : 0.f;
    };
    // The large box (side 2 at height y) is met 2 m down the beam at 0.8 m
    // off its centre, where the small one (side 0.5) never reached.
    const auto expectLarge = [&](const std::string& what, float y) {
        const float d = hitAt(0.8f, y);
        std::printf("  [info] %s: 0.8 m off centre %.4f (want 2.0)\n", what.c_str(), d);
        check(std::abs(d - 2.f) < kTol, what + ": the new, larger geometry is traced");
    };
    const auto expectSmall = [&](const std::string& what, float y) {
        const float in = hitAt(0.f, y), out = hitAt(0.8f, y);
        std::printf("  [info] %s: centre %.4f (want 2.75), 0.8 m off %.4f (want 0)\n", what.c_str(), in, out);
        check(std::abs(in - 2.75f) < kTol && out == 0.f, what + ": the small geometry is traced first");
    };

    const std::uint32_t errorsBefore = vulkan::validationErrorCount();

    // ── a morphed mesh ──
    const Vector3 morphAt(0.f, 1.f, 0.f);
    auto smallMorph = morphed(box(0.5f, 1, morphAt));
    auto morphMat   = MeshStandardMaterial::create();
    morphMat->morphTargets = true;
    auto morphMesh = Mesh::create(smallMorph, morphMat);
    morphMesh->morphTargetInfluences().assign(1, 0.f);
    scene.add(morphMesh);

    // ── a skinned mesh, one bone ──
    std::vector<std::shared_ptr<Bone>> bones;
    const Vector3 skinAt(0.f, 5.f, 0.f);
    auto smallSkin = skinned(box(0.5f, 1, skinAt), 0.f);
    auto skinMesh  = SkinnedMesh::create(smallSkin, MeshStandardMaterial::create());
    scene.add(skinMesh);
    skinMesh->bind(skeleton(scene, 1, bones), Matrix4());

    frames(4);
    expectSmall("morphed, before the swap", morphAt.y);
    expectSmall("skinned, before the swap", skinAt.y);

    // The swap, with the small geometries held here.
    auto largeMorph = morphed(box(2.f, 6, morphAt));
    morphMesh->setGeometry(largeMorph);
    auto largeSkin = skinned(box(2.f, 6, skinAt), 0.f);
    skinMesh->setGeometry(largeSkin);
    frames(3);
    // A weight change: the morph refresh writes the blended vertices.
    morphMesh->morphTargetInfluences()[0] = 1.f;
    frames(3);
    expectLarge("morphed, after setGeometry", morphAt.y);
    expectLarge("skinned, after setGeometry", skinAt.y);

    // ── the swapped skinned mesh, bound to a larger skeleton with it ──
    // A geometry whose vertices follow bone 7, given with an 8-bone skeleton:
    // the state is sized again for eight bones.
    auto rebound = skinned(box(2.f, 6, skinAt), 7.f);
    skinMesh->setGeometry(rebound);
    skinMesh->bind(skeleton(scene, 8, bones), Matrix4());
    frames(3);
    bones.back()->position.x = 0.5f;// bone 7 moves the box 0.5 m along +x
    scene.updateMatrixWorld(true);
    frames(4);
    {
        const float d = hitAt(1.3f, skinAt.y);// inside the moved box only
        std::printf("  [info] skinned, 8 bones: 1.3 m off centre %.4f (want 2.0)\n", d);
        check(std::abs(d - 2.f) < kTol, "skinned, swapped with a larger skeleton: its last bone poses it");
    }

    // ── a swap and a weight change before the same frame ──
    // The weight change marks the morph dirty on the frame the geometry
    // changes; the frame renders, and the next one traces the new geometry.
    auto largestMorph = morphed(box(3.f, 8, morphAt));
    morphMesh->setGeometry(largestMorph);
    morphMesh->morphTargetInfluences()[0] = 0.5f;
    frame();
    frame();
    {
        const float d = hitAt(1.2f, morphAt.y);// inside the 3 m box only
        std::printf("  [info] morphed, swapped with a weight change: 1.2 m off centre %.4f (want 1.5)\n", d);
        check(std::abs(d - 1.5f) < kTol, "morphed, swapped in the frame its weight changed: the new geometry is traced");
    }

    check(smallMorph.use_count() > 0 && smallSkin.use_count() > 0 && largeMorph.use_count() > 0,
          "the old geometries stayed alive");
    const std::uint32_t errors = vulkan::validationErrorCount() - errorsBefore;
    check(errors == 0, "no validation errors (" + std::to_string(errors) + ")");

    if (failures) {
        std::printf("FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
