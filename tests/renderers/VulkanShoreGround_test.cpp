// VulkanShoreGround_test: what the sea takes for ground (shore_capture.comp).
//
// The shore is a slice of the scene at the water's level, and whether a point of
// it lies in the ground is read off the surfaces over and under it. Meshes are
// not closed: a road and the lines painted on it lie on a bridge as sheets with
// no underside, a scanned boulder is open where it was not seen. Here, read back
// as the depth the waves feel (DisplacedMesh::shoreDepthAt: nothing on land, and
// falling away from deep water by no more than 1.5 m a metre, so ground in the
// sea reads shallower than the sea, and a hole in the land deeper than the land):
//   * under a bridge with paint on it, under a plain sheet, low and high, the sea
//     is as deep as beside them, with a bed under it and with none;
//   * under a hill of one open sheet it is land, over a sea floor and over
//     nothing, also where a house stands down in it;
//   * boulders with no top in the ground make no holes in it.
//
// Plain exit-code program, the same shape as the other Vulkan tests here.
// Exits 42 (CTest "Skipped") without a Vulkan GPU that traces rays.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/ConeGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Ocean.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <cmath>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace threepp;
using vktest::check;

namespace {

    constexpr int kW = 64, kH = 64;

    using Things = std::vector<std::shared_ptr<Mesh>>;
    using Points = std::vector<std::pair<float, float>>;

    std::shared_ptr<Mesh> mesh(const std::shared_ptr<BufferGeometry>& g, float x, float y, float z) {
        auto m = Mesh::create(g, MeshStandardMaterial::create());
        m->position.set(x, y, z);
        return m;
    }

    // Seen from above alone.
    std::shared_ptr<Mesh> sheet(float w, float d, float y, float x = 0.f, float z = 0.f) {
        auto m = mesh(PlaneGeometry::create(w, d), x, y, z);
        m->rotation.x = -math::PI / 2.f;
        return m;
    }

    std::shared_ptr<Mesh> box(float w, float h, float d, float x, float y, float z) {
        return mesh(BoxGeometry::create(w, h, d), x, y, z);
    }

    // A hill of one sheet, its foot 4 m under the sea.
    std::shared_ptr<Mesh> hill(float r, float h) {
        return mesh(ConeGeometry::create(r, h, 48, 1, true), 0.f, h / 2.f - 4.f, 0.f);
    }

    // The slab, what lies on it, and its piers.
    Things bridge() {
        Things t{box(12, 1, 160, 0, 8, 0), sheet(11, 160, 8.51f), sheet(0.6f, 160, 8.52f, 2.f), sheet(3, 160, 8.53f, -3.f)};
        for (const float z : {-50.f, 0.f, 50.f}) t.push_back(box(1.5f, 14, 1.5f, 0, 1, z));
        return t;
    }

    // Boulders sunk in the hill over the height of the sea, the lower half of each
    // alone: gone in at and never out of. (Well inland: the open sea's depth is felt
    // some 40 m up a shore.)
    Things boulders() {
        Things t;
        for (int i = 0; i < 12; ++i) {
            const float a = 0.2f + float(i) * math::TWO_PI / 12.f;
            t.push_back(mesh(SphereGeometry::create(1.5f, 16, 12, 0.f, math::TWO_PI, math::PI / 2.f, math::PI / 2.f),
                             60.f * std::cos(a), 2.f, 60.f * std::sin(a)));
        }
        return t;
    }

    Things operator+(Things a, const Things& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    }

}// namespace

int main() {

    std::setvbuf(stdout, nullptr, _IONBF, 0);
    auto gpu = vktest::openHeadlessVulkan("VulkanShoreGround_test", kW, kH);
    if (!gpu) return vktest::kSkipCode;
    if (!gpu.renderer->rayTracingSupported()) {
        std::printf("[skip] this device traces no rays: the shore is not taken\n");
        return vktest::kSkipCode;
    }
    vktest::pinNativeOutput(*gpu.renderer);

    std::vector<std::shared_ptr<Ocean>> keep;// (alive to the end: the renderer keys its state by the mesh)
    const auto run = [&](const std::string& what, const Things& things, float depth, const Points& water, const Points& land) {
        Scene scene;
        for (const auto& t : things) scene.add(t);
        PerspectiveCamera camera(50.f, float(kW) / kH, 0.5f, 3000.f);
        camera.position.set(60.f, 40.f, 60.f);
        camera.lookAt(Vector3{0.f, 0.f, 0.f});
        Ocean::Options opt;
        opt.windSpeed = 2.f;
        auto ocean = Ocean::create(opt);
        scene.add(ocean);
        keep.push_back(ocean);
        for (int i = 0; i < 24; ++i) {
            gpu.renderer->setSimTime(10.0 + i / 30.0);
            (void) ocean->sampleHeight(0.f, 0.f);// (asks for the read back)
            gpu.canvas->animateOnce([&] { gpu.renderer->render(scene, camera); });
        }
        const auto list = [&](const Points& at, float want, const char* name) {
            if (at.empty()) return;
            bool        ok = true;
            std::string got;
            char        buf[32];
            for (const auto& [x, z] : at) {
                const float d = ocean->shoreDepthAt(x, z);
                ok = ok && std::abs(d - want) < 0.3f;
                std::snprintf(buf, sizeof(buf), " %.2f", d);
                got += buf;
            }
            std::snprintf(buf, sizeof(buf), "%s of %.0f m:", name, want);
            check(ok, what + ", " + buf + got);
        };
        list(water, depth, "water");
        list(land, 0.f, "land, a depth");
        scene.remove(*ocean);
    };

    try {
        const Points under{{-3.f, 20.f}, {2.f, 20.f}, {4.5f, -20.f}, {-3.f, -20.f}};
        const Points inland{{0.f, 0.f}, {40.f, 30.f}, {-60.f, 10.f}, {88.f, 0.f}, {0.f, -90.f}};
        const Things bed12{sheet(3000, 3000, -12)}, bed30{sheet(3000, 3000, -30)};
        constexpr float kNoBed = 60.f;// (shore_capture.comp's kDeep)

        run("a bridge with paint on it", bridge() + bed12, 12.f, under, {});
        run("the same over no bed", bridge(), kNoBed, under, {});
        run("a sheet 3 m up", Things{sheet(12, 160, 3)} + bed12, 12.f, under, {});
        run("a sheet 9 m up", Things{sheet(12, 160, 9)} + bed12, 12.f, under, {});
        run("a hill over a sea floor", Things{hill(120, 60)} + bed30, 30.f, {{200.f, 0.f}}, inland);
        run("a hill over nothing", {hill(120, 60)}, kNoBed, {{200.f, 0.f}}, inland);
        run("a house in a hill over a sea floor", Things{hill(120, 60), box(10, 30, 8, 40, 20, 0), sheet(9, 7, 22, 40)} + bed30,
            30.f, {{200.f, 0.f}}, {{40.f, 0.f}, {42.f, 2.f}, {30.f, 0.f}, {60.f, 0.f}});
        Points bank;// the boulders' middles, and 5 m farther in
        for (int i = 0; i < 12; ++i) {
            const float a = 0.2f + float(i) * math::TWO_PI / 12.f;
            for (const float r : {60.f, 55.f}) bank.emplace_back(r * std::cos(a), r * std::sin(a));
        }
        run("boulders with no top in a hill", Things{hill(120, 60)} + boulders(), kNoBed, {{200.f, 0.f}}, bank);
    } catch (const std::exception& e) {
        check(false, std::string("the renderer threw: ") + e.what());
    }

    std::printf("shore ground: %d failure(s)\n", vktest::failures);
    return vktest::failures == 0 ? 0 : 1;
}
