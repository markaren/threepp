// VulkanMorphPose_test: a plain (unskinned) morphed Mesh is drawn and traced at
// the pose its weights say, in the very frame that changed them.
//
// A 1 m box with one morph target that moves its +x end out by kPush. The
// camera looks straight at that face, so the Depth AOV measures the raster and
// a lidar beam down -x measures the BLAS. A second beam crosses only the space
// the box gains, so it hits only if the TLAS bounds followed too.
//
// The weight changes on lean frames, on every frame for longer than the frames
// in flight, together with a change that rebuilds the whole scene (the pose is
// queued first and must be up before the rebuild builds its TLAS), and on a
// morphed mesh that joins with its weight already set.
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
    constexpr float kPush = 0.3f;// how far the target moves the +x end
    constexpr float kTol  = 2e-3f;

    std::shared_ptr<Mesh> makeMorphBox(const Vector3& at) {
        auto geom = BoxGeometry::create(1.f, 1.f, 1.f);
        geom->translate(at.x, at.y, at.z);
        const auto& p    = geom->getAttribute<float>("position")->array();
        const auto count = geom->getAttribute<float>("position")->count();
        std::vector<float> target(p.size(), 0.f);
        for (unsigned i = 0; i < count; ++i) {
            if (p[i * 3 + 0] > at.x) target[i * 3 + 0] = kPush;
        }
        geom->getOrCreateMorphAttribute("position")->emplace_back(FloatBufferAttribute::create(std::move(target), 3));
        geom->morphTargetsRelative = true;

        auto material          = MeshStandardMaterial::create();
        material->morphTargets = true;
        auto mesh              = Mesh::create(geom, material);
        mesh->morphTargetInfluences().assign(1, 0.f);
        return mesh;
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    vktest::setEnv("THREEPP_VULKAN_VALIDATION", "1");

    auto vk = vktest::openHeadlessVulkan("VulkanMorphPose_test", kW, kH);
    if (!vk) return kSkipCode;
    Canvas& canvas           = *vk.canvas;
    VulkanRenderer& renderer = *vk.renderer;
    vktest::pinNativeOutput(renderer);

    Scene scene;
    scene.background = Color(0.05f, 0.06f, 0.08f);
    auto sun         = DirectionalLight::create(Color(1.f, 1.f, 1.f), 2.f);
    sun->position.set(3.f, 6.f, 4.f);
    scene.add(sun);

    const Vector3 at(0.f, 1.f, 0.f);
    auto box = makeMorphBox(at);
    scene.add(box);

    // Out of frame; an edit of its geometry forces a rebuild.
    auto bystander = Mesh::create(BoxGeometry::create(0.2f, 0.2f, 0.2f), MeshStandardMaterial::create());
    bystander->position.set(0.f, 6.f, 0.f);
    scene.add(bystander);

    PerspectiveCamera camera(30.f, float(kW) / float(kH), 0.1f, 100.f);
    camera.position.set(4.f, 1.f, 0.f);
    camera.lookAt(at);

    double t         = 0.0;
    const auto frame = [&] {
        t += 1.0 / 60.0;
        renderer.setSimTime(t);
        canvas.animateOnce([&] { renderer.render(scene, camera); });
    };

    // Distance-free readings of the box at `where`: its +x face (0 on a miss),
    // and whether the beam through x = 0.65, which only a pushed box reaches,
    // hits its +z face.
    struct Traced {
        float face    = 0.f;
        float outside = 0.f;
    };
    const auto traced = [&](const Vector3& where) {
        constexpr float kFrom = 3.f;
        const std::vector<LidarBeam> beams{
                {Vector3(where.x + kFrom, where.y, where.z), Vector3(-1.f, 0.f, 0.f)},
                {Vector3(where.x + 0.65f, where.y, where.z + kFrom), Vector3(0.f, 0.f, -1.f)}};
        std::vector<LidarReturn> rets;
        renderer.scanLidar(beams, rets);
        Traced out;
        if (rets.size() == 2) {
            if (rets[0].returnNo > 0) out.face = kFrom - rets[0].distance;
            if (rets[1].returnNo > 0) out.outside = kFrom - rets[1].distance;
        }
        return out;
    };

    // The raster's +x face of the box the camera looks at.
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
    const auto expect = [&](const std::string& what, float weight) {
        const float face    = kHalf + weight * kPush;
        const float outside = face > 0.65f ? kHalf : 0.f;
        const auto f        = traced(at);
        const float rx      = rasterFaceX();
        std::printf("  [info] %s: traced +x %.4f, raster +x %.4f (want %.4f); beyond the box %.4f (want %.4f)\n",
                    what.c_str(), f.face, rx, face, f.outside, outside);
        check(near(f.face, face), what + ": the traced face stands where the weight puts it");
        check(near(rx, face), what + ": the raster's face stands there too");
        check(near(f.outside, outside), what + ": the TLAS bounds followed");
    };

    const std::uint32_t errorsBefore = vulkan::validationErrorCount();

    for (int i = 0; i < 3; ++i) frame();
    expect("weight 0", 0.f);
    const auto rebuilds = renderer.tlasStats().structuralRebuilds;

    // One frame each: the frame that changes the weight shows it.
    box->morphTargetInfluences()[0] = 1.f;
    frame();
    expect("weight 1, one frame", 1.f);

    box->morphTargetInfluences()[0] = 0.25f;
    frame();
    expect("weight 0.25, one frame", 0.25f);

    // A new weight every frame, well past the frames in flight.
    for (int i = 1; i <= 12; ++i) {
        box->morphTargetInfluences()[0] = float(i % 5) / 5.f;
        frame();
    }
    expect("after 12 changing frames", float(12 % 5) / 5.f);
    check(renderer.tlasStats().structuralRebuilds == rebuilds, "weight changes alone rebuild nothing");

    box->morphTargetInfluences()[0] = 0.9f;
    {
        // A packed attribute edited out of its packed range: found after the
        // morph pose has been queued, and the scene is rebuilt over it.
        auto* uv       = bystander->geometry()->getAttribute<float>("uv");
        uv->array()[0] = 7.f;
        uv->needsUpdate();
    }
    frame();
    expect("weight 0.9 with a scene rebuild", 0.9f);
    check(renderer.tlasStats().structuralRebuilds > rebuilds, "the edit did rebuild the scene");

    // A morphed mesh that joins already posed.
    const Vector3 late(0.f, 3.f, 0.f);
    auto second = makeMorphBox(late);
    second->morphTargetInfluences()[0] = 1.f;
    scene.add(second);
    frame();
    {
        const auto f = traced(late);
        std::printf("  [info] added posed: traced +x %.4f (want %.4f)\n", f.face, kHalf + kPush);
        check(near(f.face, kHalf + kPush), "a mesh added with a weight set is traced posed");
    }

    box->morphTargetInfluences()[0] = 0.6f;
    frame();
    expect("weight 0.6 after the rebuilds", 0.6f);

    const std::uint32_t errors = vulkan::validationErrorCount() - errorsBefore;
    check(errors == 0, "no validation errors (" + std::to_string(errors) + ")");

    if (failures) {
        std::printf("FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
