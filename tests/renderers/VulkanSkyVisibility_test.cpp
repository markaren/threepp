// The sky's share of the light stays on the surface it was measured on.
//
// rtao.comp traces a few rays a pixel and averages them over the frames. It took
// over last frame's value wherever the depth was within 10 % of the view
// distance, so a surface coming out from behind another wore that one's dark for
// half a second: smudges trailing off everything under a moving camera. And it
// read last frame's image a quarter of a texel off, every frame anew, so even a
// still picture's occlusion lay down and to the right of what cast it.
//
// Plain exit-code program. Exits 42 (CTest "Skipped") without a Vulkan GPU.

#include "threepp/threepp.hpp"

#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/IcosahedronGeometry.hpp"
#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/materials/MeshLambertMaterial.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kSize = 512;

    struct View {

        vktest::HeadlessVulkan& gpu;
        Scene scene;
        PerspectiveCamera camera{30.f, 1.f, 0.1f, 1000.f};

        explicit View(vktest::HeadlessVulkan& g): gpu(g) {
            scene.background = Color(0x000000);
            scene.add(HemisphereLight::create(0xffffff, 0xffffff, 1.5f));
        }

        void frames(int n) {
            for (int i = 0; i < n; ++i) gpu.canvas->animateOnce([&] { gpu.renderer->render(scene, camera); });
        }

        // The green channel.
        std::vector<int> picture() {
            const auto rgb = gpu.renderer->readRGBPixels();
            std::vector<int> g(rgb.size() / 3);
            for (size_t i = 0; i < g.size(); ++i) g[i] = rgb[i * 3 + 1];
            return g;
        }
    };

    // A box on a floor, from straight above: the dark round it is the same on
    // every side.
    void stillBox(vktest::HeadlessVulkan& gpu) {
        View v(gpu);
        auto white = MeshLambertMaterial::create();
        auto floor = Mesh::create(BoxGeometry::create(40, 1, 40), white);
        floor->position.y = -0.5f;
        auto box = Mesh::create(BoxGeometry::create(2, 2, 2), white);
        box->position.y = 1.f;
        v.scene.add(floor);
        v.scene.add(box);
        v.camera.position.set(0.f, 24.f, 0.0001f);
        v.camera.lookAt(0, 0, 0);
        v.frames(200);
        const auto p = v.picture();
        // The mean over a strip beside the box, d pixels from the middle.
        const auto strip = [&](int dx, int dy) {
            double sum = 0;
            int n = 0;
            for (int d = 46; d < 54; ++d)
                for (int s = -20; s < 20; ++s, ++n) {
                    const int x = dx ? (dx > 0 ? kSize / 2 + d : kSize / 2 - 1 - d) : kSize / 2 + s;
                    const int y = dy ? (dy > 0 ? kSize / 2 + d : kSize / 2 - 1 - d) : kSize / 2 + s;
                    sum += p[size_t(y) * kSize + x];
                }
            return sum / n;
        };
        const double left = strip(-1, 0), right = strip(1, 0), top = strip(0, -1), bottom = strip(0, 1);
        char line[200];
        std::snprintf(line, sizeof line, "a still box shades the floor alike: left %.1f right %.1f, top %.1f bottom %.1f",
                      left, right, top, bottom);
        vktest::check(std::abs(left - right) < 2.5 && std::abs(top - bottom) < 2.5, line);
        const double open = p[size_t(30) * kSize + 30];
        std::snprintf(line, sizeof line, "and it does shade it: %.1f beside the box, %.1f in the open", left, open);
        vktest::check(left < open - 15, line);
    }

    // Spheres in a lattice, the camera going round them: none wears the dark of
    // the one it was behind. As instances, and as the triangles of one mesh.
    void lattice(vktest::HeadlessVulkan& gpu, bool instanced) {
        View v(gpu);
        v.camera.fov = 45.f;
        v.camera.updateProjectionMatrix();
        constexpr int n = 8;
        constexpr float off = (n - 1) / 2.f;
        auto sphere = IcosahedronGeometry::create(0.5f, 2);
        auto white = MeshLambertMaterial::create();
        const auto at = [&](int i) { return Vector3(off - float(i / (n * n)), off - float(i / n % n), off - float(i % n)); };
        if (instanced) {
            auto im = InstancedMesh::create(sphere, white, n * n * n);
            for (int i = 0; i < n * n * n; ++i) im->setMatrixAt(i, Matrix4().setPosition(at(i)));
            v.scene.add(im);
        } else {
            const auto& p = sphere->getAttribute<float>("position")->array();
            const auto& q = sphere->getAttribute<float>("normal")->array();
            std::vector<float> pos, nrm;
            for (int i = 0; i < n * n * n; ++i) {
                const Vector3 c = at(i);
                for (size_t k = 0; k < p.size(); k += 3) pos.insert(pos.end(), {p[k] + c.x, p[k + 1] + c.y, p[k + 2] + c.z});
                nrm.insert(nrm.end(), q.begin(), q.end());
            }
            auto one = BufferGeometry::create();
            one->setAttribute("position", FloatBufferAttribute::create(pos, 3));
            one->setAttribute("normal", FloatBufferAttribute::create(nrm, 3));
            v.scene.add(Mesh::create(one, white));
        }
        float a = 0.6f;
        const auto look = [&] {
            v.camera.position.set(13.f * std::cos(a), 7.f, 13.f * std::sin(a));
            v.camera.lookAt(0, 0, 0);
        };
        look();
        v.frames(40);
        for (int f = 0; f < 45; ++f) {
            a += 0.02f;
            look();
            v.frames(1);
        }
        const auto moving = v.picture();
        v.frames(150);
        const auto still = v.picture();
        int lit = 0, dark = 0;
        for (size_t i = 0; i < still.size(); ++i) {
            if (still[i] < 110) continue;
            ++lit;
            dark += still[i] - moving[i] > 24;
        }
        char line[200];
        const double share = 100.0 * dark / std::max(lit, 1);
        std::snprintf(line, sizeof line, "no smudges behind moving edges, %s: %.3f %% of %d lit pixels darker than at rest",
                      instanced ? "instances" : "one mesh", share, lit);
        // What is left, about half a percent, is the one-pixel line round each
        // sphere, softer in motion. The smudges were 3 %.
        vktest::check(lit > 20000 && share < 1.0, line);
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    auto gpu = vktest::openHeadlessVulkan("VulkanSkyVisibility_test", kSize, kSize);
    if (!gpu) return vktest::kSkipCode;
    vktest::pinNativeOutput(*gpu.renderer);
    stillBox(gpu);
    lattice(gpu, true);
    lattice(gpu, false);
    std::printf("%s (%d)\n", vktest::failures ? "FAIL" : "PASS", vktest::failures);
    return vktest::failures ? 1 : 0;
}
