// VulkanReservedMemory_test: loading meshes leaves little device memory reserved
// and unused.
//
// The allocator takes memory from the driver in blocks. Two things used to leave
// some 500 MB of it unused in a large scene: the last block of 256 MB was mostly
// empty, and each static mesh's build-size acceleration structure, freed once it
// was compacted, left a hole between the buffers and textures around it.
//
//   at once    60 meshes of 20 000 to 58 000 triangles in the first scene build,
//              each its own geometry;
//   streamed   60 more, one a frame, on the path that does not wait for the
//              device;
//   passing    20 more, each taken out on the frame after it came: before its
//              structure is compacted;
//   shutdown   the renderer goes, its device too, right after 10 more came.
// After the first two the memory reserved beyond what is allocated is bounded.
// The build-size structures have blocks of their own, which the memory report
// lists while meshes stream in and no longer once the renderer has settled.
//
// Plain exit-code program, like the other renderer tests here. Exits 42 (CTest
// "Skipped") when no Vulkan GPU is available.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/core/BufferAttribute.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/utils/Log.hpp"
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

namespace {

    constexpr int kW = 320, kH = 200;
    constexpr int kMeshes = 60;
    // Block steps of 64 MB leave at most about one block open in each kind of
    // memory; the rest is room for the gaps any allocator has.
    constexpr double kSlackMB = 100.0;

    std::shared_ptr<Mesh> bumpyPanel(int i) {
        const int cells = 100 + (i * 37) % 71;// a size of its own, so that a hole rarely fits the next
        auto geom = PlaneGeometry::create(0.5f, 0.5f, cells, cells);
        auto* pos = geom->getAttribute<float>("position");
        for (int v = 0; v < pos->count(); ++v)
            pos->setZ(v, 0.02f * std::sin(40.f * pos->getX(v) + float(i)) * std::cos(37.f * pos->getY(v)));
        auto mesh = Mesh::create(geom, MeshStandardMaterial::create());
        mesh->position.set(-2.7f + 0.6f * float(i % 10), -1.5f + 0.6f * float(i / 10 % 6), -float(i / 60));
        return mesh;
    }

    // Whether the memory report lists blocks for structures being built.
    bool buildPoolListed(const VulkanRenderer& r) {
        bool listed = false;
        log::setLevel("vulkan.memory", log::Level::Info);
        log::setSink([&](const log::Record& rec) {
            listed = listed || std::string(rec.message).find("BLAS build pool") != std::string::npos;
        });
        r.dumpMemoryStats("test");
        log::setSink({});
        return listed;
    }

}// namespace

int main() {
    std::printf("VulkanReservedMemory_test\n");

    // fastExit(false): the shutdown destroys the allocator and the device.
    auto vk = vktest::openHeadlessVulkan(
            Canvas::Parameters().title("VulkanReservedMemory_test").size(kW, kH).fastExit(false));
    if (!vk) return vktest::kSkipCode;
    VulkanRenderer& renderer = *vk.renderer;
    vktest::pinNativeOutput(renderer);
    renderer.setVirtualizedGeometry(false);// its hierarchies arrive when their threads finish
    const std::uint32_t errorsBefore = vulkan::validationErrorCount();

    Scene scene;
    auto sun = DirectionalLight::create(0xffffff, 2.f);
    sun->position.set(1.f, 2.f, 3.f);
    scene.add(sun);
    PerspectiveCamera camera(50.f, float(kW) / float(kH), 0.1f, 100.f);
    camera.position.z = 5.f;

    const auto frames = [&](int n) {
        for (int k = 0; k < n; ++k) renderer.render(scene, camera);
    };
    const auto slack = [&](const char* step) {
        constexpr double MB = 1024.0 * 1024.0;
        const double reserved = double(renderer.gpuReservedBytes()) / MB, used = double(renderer.gpuAllocatedBytes()) / MB;
        std::printf("  %-9s allocated %7.1f MB, reserved %7.1f MB, unused %6.1f MB\n", step, used, reserved, reserved - used);
        return reserved - used;
    };
    const std::string bound = " (at most " + std::to_string(int(kSlackMB)) + " MB)";

    std::vector<std::shared_ptr<Mesh>> meshes;
    for (int i = 0; i < kMeshes; ++i) scene.add(meshes.emplace_back(bumpyPanel(i)));
    frames(10);
    check(slack("at once") <= kSlackMB, "little unused after loading at once" + bound);

    check(!buildPoolListed(renderer), "the structures' blocks are given back after loading at once");

    const bool rt = renderer.rayTracingSupported();
    const auto before = renderer.tlasStats().asyncCompactions;
    bool listed = false;
    for (int i = kMeshes; i < 2 * kMeshes; ++i) {
        scene.add(meshes.emplace_back(bumpyPanel(i)));
        frames(1);
        if (i % 10 == 5) listed = buildPoolListed(renderer) || listed;
    }
    frames(80);// the last build's memory goes back once 60 frames have needed none
    check(slack("streamed") <= kSlackMB, "little unused after loading while running" + bound);
    const auto compacted = renderer.tlasStats().asyncCompactions - before;
    check(listed == rt, rt ? "structures under construction have blocks of their own" : "no structures, no blocks for them");
    check(!buildPoolListed(renderer), "those are given back after loading while running");
    if (rt)
        check(compacted >= std::uint64_t(kMeshes) / 2,
              "meshes that arrive while running are compacted without a wait (" + std::to_string(compacted) + ")");

    for (int i = 0; i < 20; ++i) {
        auto m = bumpyPanel(i);
        scene.add(m);
        frames(1);
        scene.remove(*m);
        m.reset();
        frames(i % 3);// 0: the next one comes on the frame this one goes
    }
    frames(80);
    slack("passing");
    check(!buildPoolListed(renderer), "and after meshes that went before their structure was compacted");

    for (int i = 0; i < 10; ++i) scene.add(meshes.emplace_back(bumpyPanel(i)));
    frames(1);
    if (rt) check(buildPoolListed(renderer), "structures are under construction as the renderer goes");
    const bool validated = vulkan::validationActive();
    vk.renderer.reset();

    if (validated) {
        const std::uint32_t errs = vulkan::validationErrorCount() - errorsBefore;
        check(errs == 0, "no validation errors (" + std::to_string(errs) + ")");
    } else {
        std::printf("\n[note] no validation layer (THREEPP_VULKAN_VALIDATION=1 asks for it): not checked.\n");
    }

    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "PASS" : "FAIL", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
