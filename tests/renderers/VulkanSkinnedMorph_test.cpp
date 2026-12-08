// VulkanSkinnedMorph_test: a SkinnedMesh's morph targets move its vertices,
// blended in bind space before the skin (three.js's order, and the GL
// renderer's), in the ray tracer's BLAS and in the raster alike.
//
// A 1 m box with one bone and one morph target that pushes the box's +z end
// out by kPush. The bone turns the box a quarter turn about +y, which carries
// that end to +x: morph-then-skin puts the pushed face at x = 0.5 + w * kPush
// from the box's centre, and the -x face of the bind pose comes round to +z,
// unmoved. A morph applied after the skin would push the +z face instead; one
// not applied at all (the old Vulkan behaviour: a warning and the bind shape)
// pushes nothing. Lidar beams measure the BLAS, the Depth AOV the raster.
//
// The weight changes while the bone holds still (a face that talks while the
// body stands) and the bone turns while the weight holds still, all on lean
// frames (no structural rebuild). A second box carries its target as absolute
// positions (morphTargetsRelative false); a third has no morph target at all
// (its skinning sets name a placeholder buffer) and must still just turn.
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
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;
using vktest::check;
using vktest::failures;
using vktest::kSkipCode;

namespace {

    constexpr int kW = 160, kH = 120;
    constexpr float kHalf = 0.5f;// the box's half size
    constexpr float kPush = 0.3f;// how far the target moves the +z end
    constexpr float kTol  = 2e-3f;

    struct Rig {
        std::shared_ptr<SkinnedMesh> mesh;
        std::shared_ptr<Bone> bone;
        Vector3 at;
    };

    // A 1 m box centred at `at`, one bone at its centre that every vertex
    // follows fully, and (unless `morph` is false) one morph target that moves
    // the vertices of the +z end by kPush along +z. Bound the way GLTFLoader binds (identity bindMatrix,
    // inverse-bind = the inverse of the bone's world matrix at bind), so the
    // geometry's raw positions are world positions at rest.
    Rig makeRig(Scene& scene, const Vector3& at, bool relative, bool morph = true) {
        auto geom = BoxGeometry::create(1.f, 1.f, 1.f);
        geom->translate(at.x, at.y, at.z);
        const auto& p     = geom->getAttribute<float>("position")->array();
        const auto count  = geom->getAttribute<float>("position")->count();
        std::vector<float> target(p.size());
        for (unsigned i = 0; i < count; ++i) {
            const float dz = p[i * 3 + 2] > at.z ? kPush : 0.f;
            target[i * 3 + 0] = relative ? 0.f : p[i * 3 + 0];
            target[i * 3 + 1] = relative ? 0.f : p[i * 3 + 1];
            target[i * 3 + 2] = relative ? dz : p[i * 3 + 2] + dz;
        }
        if (morph) {
            geom->getOrCreateMorphAttribute("position")->emplace_back(FloatBufferAttribute::create(std::move(target), 3));
            geom->morphTargetsRelative = relative;
        }

        std::vector<float> indices(count * 4, 0.f);
        std::vector<float> weights(count * 4, 0.f);
        for (unsigned i = 0; i < count; ++i) weights[i * 4] = 1.f;
        geom->setAttribute("skinIndex", FloatBufferAttribute::create(std::move(indices), 4));
        geom->setAttribute("skinWeight", FloatBufferAttribute::create(std::move(weights), 4));

        auto material          = MeshStandardMaterial::create();
        material->morphTargets = true;
        auto mesh              = SkinnedMesh::create(geom, material);
        if (morph) mesh->morphTargetInfluences().assign(1, 0.f);
        scene.add(mesh);

        auto bone = Bone::create();
        bone->position.copy(at);
        scene.add(bone);
        scene.updateMatrixWorld(true);

        Matrix4 boneInverse(*bone->matrixWorld);
        boneInverse.invert();
        mesh->bind(Skeleton::create({bone}, {boneInverse}), Matrix4());
        return {mesh, bone, at};
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    vktest::setEnv("THREEPP_VULKAN_VALIDATION", "1");

    auto vk = vktest::openHeadlessVulkan("VulkanSkinnedMorph_test", kW, kH);
    if (!vk) return kSkipCode;
    Canvas& canvas           = *vk.canvas;
    VulkanRenderer& renderer = *vk.renderer;
    vktest::pinNativeOutput(renderer);

    Scene scene;
    scene.background = Color(0.05f, 0.06f, 0.08f);
    auto sun         = DirectionalLight::create(Color(1.f, 1.f, 1.f), 2.f);
    sun->position.set(3.f, 6.f, 4.f);
    scene.add(sun);

    // The relative box at the camera's height, the other two above the frame.
    const Rig rel   = makeRig(scene, Vector3(0.f, 1.f, 0.f), /*relative=*/true);
    const Rig abs   = makeRig(scene, Vector3(0.f, 3.f, 0.f), /*relative=*/false);
    const Rig plain = makeRig(scene, Vector3(0.f, 5.f, 0.f), /*relative=*/true, /*morph=*/false);

    // Straight at the relative box's +x face.
    PerspectiveCamera camera(30.f, float(kW) / float(kH), 0.1f, 100.f);
    camera.position.set(4.f, 1.f, 0.f);
    camera.lookAt(Vector3(0.f, 1.f, 0.f));

    double t         = 0.0;
    const auto frame = [&] {
        t += 1.0 / 60.0;
        renderer.setSimTime(t);
        canvas.animateOnce([&] { renderer.render(scene, camera); });
    };
    const auto settle = [&] {
        for (int i = 0; i < 3; ++i) frame();
    };

    // The +x and +z faces of a rig, from 3 m out (0 on a miss).
    const auto faces = [&](const Rig& r) {
        constexpr float kFrom = 3.f;
        const std::vector<LidarBeam> beams{{Vector3(r.at.x + kFrom, r.at.y, r.at.z), Vector3(-1.f, 0.f, 0.f)},
                                           {Vector3(r.at.x, r.at.y, r.at.z + kFrom), Vector3(0.f, 0.f, -1.f)}};
        std::vector<LidarReturn> rets;
        renderer.scanLidar(beams, rets);
        struct Faces {
            float px = 0.f, pz = 0.f;
        } f;
        if (rets.size() == 2) {
            if (rets[0].returnNo > 0) f.px = kFrom - rets[0].distance;
            if (rets[1].returnNo > 0) f.pz = kFrom - rets[1].distance;
        }
        return f;
    };

    // The raster's +x face of the relative box: the planar depth of the
    // frame's centre pixels (the face is square to the view axis, so every
    // pixel on it has the same planar depth), as an x coordinate.
    const auto rasterFaceX = [&]() -> float {
        std::vector<uint8_t> raw;
        int w = 0, h = 0, bpp = 0;
        if (!renderer.readGBufferAOV(VulkanRenderer::GBufferAOV::Depth, raw, w, h, bpp) || bpp != 4 ||
            raw.size() < size_t(w) * size_t(h) * 4u) {
            return 0.f;
        }
        std::vector<float> depth(size_t(w) * size_t(h));
        std::memcpy(depth.data(), raw.data(), depth.size() * sizeof(float));
        VulkanRenderer::decodeDepthAOV(depth.data(), depth.size(), camera, depth.data());
        std::vector<float> centre;
        for (int y = h / 2 - 2; y <= h / 2 + 2; ++y)
            for (int x = w / 2 - 2; x <= w / 2 + 2; ++x) centre.push_back(depth[size_t(y) * size_t(w) + size_t(x)]);
        std::nth_element(centre.begin(), centre.begin() + centre.size() / 2, centre.end());
        return camera.position.x - centre[centre.size() / 2];
    };

    const auto near = [](float a, float b) { return std::abs(a - b) < kTol; };
    const auto expect = [&](const std::string& what, float weight, bool turned) {
        const float pushed = kHalf + weight * kPush;
        const float px     = turned ? pushed : kHalf;
        const float pz     = turned ? kHalf : pushed;
        for (const Rig* r : {&rel, &abs}) {
            const auto f          = faces(*r);
            const std::string tag = what + (r == &rel ? " (relative target)" : " (absolute target)");
            std::printf("  [info] %s: +x face %.4f (want %.4f), +z face %.4f (want %.4f)\n", tag.c_str(), f.px, px,
                        f.pz, pz);
            check(near(f.px, px) && near(f.pz, pz), tag + ": the traced faces stand where morph-then-skin puts them");
        }
        {
            const auto f = faces(plain);
            std::printf("  [info] %s (no target): +x face %.4f, +z face %.4f (want %.4f both)\n", what.c_str(), f.px,
                        f.pz, kHalf);
            check(near(f.px, kHalf) && near(f.pz, kHalf), what + " (no target): the box without a target just turns");
        }
        const float rx = rasterFaceX();
        std::printf("  [info] %s: raster +x face %.4f (want %.4f)\n", what.c_str(), rx, px);
        check(near(rx, px), what + ": the raster's +x face stands there too");
    };

    const std::uint32_t errorsBefore = vulkan::validationErrorCount();

    // A quarter turn, no weight: the bind shape, turned.
    for (const Rig* r : {&rel, &abs, &plain}) r->bone->rotation.y = math::PI / 2.f;
    settle();
    expect("turned, weight 0", 0.f, true);
    const auto rebuilds = renderer.tlasStats().structuralRebuilds;

    // The weight alone changes (the bone holds still).
    for (const Rig* r : {&rel, &abs}) r->mesh->morphTargetInfluences()[0] = 1.f;
    settle();
    expect("turned, weight 1", 1.f, true);

    for (const Rig* r : {&rel, &abs}) r->mesh->morphTargetInfluences()[0] = 0.5f;
    settle();
    expect("turned, weight 0.5", 0.5f, true);

    // The bone alone changes (the weight holds still): back to the bind pose,
    // where the pushed end is +z again.
    for (const Rig* r : {&rel, &abs, &plain}) r->bone->rotation.y = 0.f;
    settle();
    expect("bind pose, weight 0.5", 0.5f, false);

    // Both at once.
    for (const Rig* r : {&rel, &abs}) {
        r->bone->rotation.y                  = math::PI / 2.f;
        r->mesh->morphTargetInfluences()[0] = 1.f;
    }
    plain.bone->rotation.y = math::PI / 2.f;
    settle();
    expect("turned again, weight 1", 1.f, true);

    check(renderer.tlasStats().structuralRebuilds == rebuilds,
          "every change after the first frames was lean (no structural rebuild)");

    const std::uint32_t errors = vulkan::validationErrorCount() - errorsBefore;
    check(errors == 0, "no validation errors (" + std::to_string(errors) + ")");

    if (failures) {
        std::printf("FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
