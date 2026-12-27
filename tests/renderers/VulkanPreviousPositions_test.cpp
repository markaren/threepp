// VulkanPreviousPositions_test: a mesh that is never edited keeps no second
// copy of its positions, and one that is edited says where it was.
//
// The motion vectors read each vertex's previous position from a buffer of its
// own (BlasRecord::prevVertex). Every static mesh used to have one from the
// start, its positions a second time: 85 MB in a scene of 3400 meshes. A mesh
// now gets it with its first edit, and the frame of that edit has to fill it
// before it draws.
//
// Panels facing the camera, each its own geometry and each edited alone on a
// frame of its own, so that nothing else rebuilds the draw records:
//   still      never edited;
//   once       moved 6 cm along x once;
//   run        moved 1 cm on each of 8 frames in a row (it graduates to the
//              per-frame path);
//   narrow     moved once, its normals narrowed by compressAttributes: the
//              route that waits for the device;
//   broken     its first edit holds a NaN: the edit is refused, the panel
//              stays where it is and reports no motion (the structure its
//              edit moved it to was never built, and the next trace lost the
//              device);
//   instanced  80 instances of one small geometry, moved once: draw records
//              kept per mesh from frame to frame;
//   dense      32768 triangles, drawn from clusters until it is moved once.
// On the frame of an edit the panel's motion vector is the edit's, and from the
// next frame on it is zero. The renderer's memory report counts the copies.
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
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"
#include "threepp/utils/Log.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace threepp;
using vktest::check;
using vktest::failures;

namespace {

    constexpr int kW = 640, kH = 400;
    constexpr float kDepth = 5.f;// camera to panels
    constexpr float kStep = 0.06f, kRunStep = 0.01f;

    float half(std::uint16_t v) {
        const int e = (v >> 10) & 0x1F, m = v & 0x3FF;
        if (e == 31) return std::numeric_limits<float>::quiet_NaN();
        const float f = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m | 0x400), e - 25);
        return v & 0x8000 ? -f : f;
    }

    void shiftX(BufferGeometry& g, float dx) {
        auto* pos = g.getAttribute<float>("position");
        for (int i = 0; i < pos->count(); ++i) pos->setX(i, pos->getX(i) + dx);
        pos->needsUpdate();
    }

    // How many previous-position buffers the memory report lists, per class.
    struct Copies {
        int still = 0, dynamic = 0;
        bool reported = false;// the report was read at all
    };

    Copies countCopies(const VulkanRenderer& r) {
        std::vector<std::string> lines;
        log::setLevel("vulkan.memory", log::Level::Info);
        log::setSink([&](const log::Record& rec) { lines.emplace_back(rec.message); });
        r.dumpMemoryStats("test");
        log::setSink({});
        Copies c;
        for (const auto& line : lines) {
            std::istringstream in(line);
            std::string name, slash;
            in >> name;
            double mb;
            int n, sum = 0;
            for (int k = 0; k < 3 && in >> mb >> slash >> n; ++k) sum += n;
            if (name == "static.vertex") c.reported = sum > 0;
            if (name == "static.prevVertex") c.still = sum;
            if (name == "dynamic.prevVertex") c.dynamic = sum;
        }
        return c;
    }

}// namespace

int main() {
    std::printf("VulkanPreviousPositions_test\n");

    auto vk = vktest::openHeadlessVulkan("VulkanPreviousPositions_test", kW, kH);
    if (!vk) return vktest::kSkipCode;
    VulkanRenderer& renderer = *vk.renderer;
    vktest::pinNativeOutput(renderer);
    renderer.setVirtualizedCacheDir("");
    const std::uint32_t errorsBefore = vulkan::validationErrorCount();

    Scene scene;
    scene.background = Color(0.3f, 0.3f, 0.3f);
    auto sun = DirectionalLight::create(0xffffff, 2.f);
    sun->position.set(1.f, 2.f, 3.f);
    scene.add(sun);
    PerspectiveCamera camera(40.f, float(kW) / float(kH), 0.1f, 100.f);
    camera.position.z = kDepth;

    enum { Still, Once, Run, Narrow, Broken, Instanced, Dense, kPanels };
    const std::array<const char*, kPanels> names{"still", "once", "run", "narrow", "broken", "instanced", "dense"};
    std::array<std::shared_ptr<Mesh>, kPanels> panels;
    std::array<Vector3, kPanels> at;
    for (int i = 0; i < kPanels; ++i) {
        at[i].set(-1.8f + 1.2f * float(i % 4), i < 4 ? 0.7f : -0.7f, 0.f);
        const int cells = i == Dense ? 128 : 16;
        std::shared_ptr<BufferGeometry> geom =
                i == Instanced ? PlaneGeometry::create(0.1f, 0.1f) : PlaneGeometry::create(0.8f, 0.8f, cells, cells);
        if (i == Narrow) {
            AttributeCompression what;
            what.uv = what.color = what.tangent = false;
            compressAttributes(*geom, what);
        }
        auto mat = MeshStandardMaterial::create();
        mat->color = Color(0.8f, 0.8f, 0.8f);
        if (i == Instanced) {
            auto mesh = InstancedMesh::create(geom, mat, 80);
            for (int k = 0; k < 80; ++k) {
                Matrix4 m;
                m.setPosition(at[i].x + 0.1f * float(k % 9 - 4), at[i].y + 0.1f * float(k / 9 - 4), 0.f);
                mesh->setMatrixAt(k, m);
            }
            mesh->instanceMatrix()->needsUpdate();
            panels[i] = mesh;
        } else {
            panels[i] = Mesh::create(geom, mat);
            panels[i]->position.copy(at[i]);
        }
        scene.add(panels[i]);
    }

    const auto frame = [&] { vk.canvas->animateOnce([&] { renderer.render(scene, camera); }); };

    // Panel i's motion along x and y in pixels, where it was minus where it is:
    // the largest found in a patch around its middle. NaN when it isn't there.
    camera.updateMatrixWorld();
    const float p00 = camera.projectionMatrix.elements[0], p11 = camera.projectionMatrix.elements[5];
    const auto motionOf = [&](int i) {
        std::array<double, 2> worst{0.0, 0.0};
        std::vector<std::uint8_t> motion, depth;
        int w = 0, h = 0, bpp = 0, dbpp = 0;
        if (!renderer.readGBufferAOV(VulkanRenderer::GBufferAOV::Motion, motion, w, h, bpp) || bpp != 8 ||
            !renderer.readGBufferAOV(VulkanRenderer::GBufferAOV::Depth, depth, w, h, dbpp) || dbpp != 4)
            return std::array<double, 2>{NAN, NAN};
        const int cx = int((0.5f + 0.5f * at[i].x * p00 / kDepth) * float(w));
        const int cy = int((0.5f - 0.5f * at[i].y * p11 / kDepth) * float(h));
        const auto* m = reinterpret_cast<const std::uint16_t*>(motion.data());
        const auto* d = reinterpret_cast<const float*>(depth.data());
        for (int y = cy - 6; y <= cy + 6; ++y) {
            for (int x = cx - 6; x <= cx + 6; ++x) {
                const std::size_t k = std::size_t(y) * std::size_t(w) + std::size_t(x);
                if (d[k] <= 0.f) return std::array<double, 2>{NAN, NAN};
                const double mx = half(m[k * 4]) * 0.5 * w, my = half(m[k * 4 + 1]) * 0.5 * h;
                if (!(std::abs(mx) <= std::abs(worst[0]))) worst[0] = mx;
                if (!(std::abs(my) <= std::abs(worst[1]))) worst[1] = my;
            }
        }
        return worst;
    };
    const auto pixels = [&](float metres) { return double(metres) * p00 / kDepth * 0.5 * kW; };
    const auto expectMotion = [&](int i, double want, const std::string& what) {
        const auto got = motionOf(i);
        std::printf("  %-9s motion (%.3f, %.3f) px, expected (%.3f, 0)\n", names[i], got[0], got[1], want);
        check(std::abs(got[0] - want) < 0.05 && std::abs(got[1]) < 0.05, std::string(names[i]) + ": " + what);
    };

    frame();
    renderer.waitForVirtualization();
    for (int k = 0; k < 24; ++k) frame();

    std::printf("\nnothing edited\n");
    const auto drawn = renderer.virtualizedStats();
    check(drawn.meshesDrawn == 1, "the dense panel is drawn from clusters");
    Copies c = countCopies(renderer);
    check(c.reported, "the memory report lists the static meshes");
    check(c.still == 0 && c.dynamic == 0, "no mesh keeps a copy of its positions (" + std::to_string(c.still) + ")");
    for (int i = 0; i < kPanels; ++i) expectMotion(i, 0.0, "still");

    std::printf("\none edit each\n");
    int edited = 0;
    for (const int i : {Once, Narrow, Broken, Instanced, Dense}) {
        if (i == Broken) {
            auto* pos = panels[i]->geometry()->getAttribute<float>("position");
            pos->setX(0, std::numeric_limits<float>::quiet_NaN());
            pos->needsUpdate();
        } else {
            shiftX(*panels[i]->geometry(), kStep);
        }
        frame();
        expectMotion(i, i == Broken ? 0.0 : -pixels(kStep), i == Broken ? "the refused edit reports no motion" : "the edit's motion");
        expectMotion(Still, 0.0, "still");
        ++edited;
        c = countCopies(renderer);
        check(c.still == edited, "a copy for each mesh edited so far (" + std::to_string(c.still) + " of " + std::to_string(edited) + ")");
        frame();
        expectMotion(i, 0.0, "no motion on the frame after");
        if (i == Broken) {// mended, so that later frames have nothing pending
            panels[i]->geometry()->getAttribute<float>("position")->setX(0, -0.4f);
            panels[i]->geometry()->getAttribute<float>("position")->needsUpdate();
        }
        for (int k = 0; k < 6; ++k) frame();
        expectMotion(i, 0.0, "no motion later");
    }

    std::printf("\nedited on every frame\n");
    for (int k = 0; k < 8; ++k) {
        shiftX(*panels[Run]->geometry(), kRunStep);
        frame();
        if (k == 0 || k == 7) expectMotion(Run, -pixels(kRunStep), k == 0 ? "the first edit's motion" : "the last edit's motion");
    }
    frame();
    expectMotion(Run, 0.0, "no motion on the frame after");
    c = countCopies(renderer);
    check(c.dynamic == 1 && c.still == edited, "one more copy, the per-frame mesh's");

    if (vulkan::validationActive()) {
        const std::uint32_t errs = vulkan::validationErrorCount() - errorsBefore;
        check(errs == 0, "no validation errors (" + std::to_string(errs) + ")");
    } else {
        std::printf("\n[note] no validation layer (THREEPP_VULKAN_VALIDATION=1 asks for it): not checked.\n");
    }

    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "PASS" : "FAIL", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
