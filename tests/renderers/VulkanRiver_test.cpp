// VulkanRiver_test: River as the renderer solves it on the GPU, held to the CPU solver of the same site.
//
//   a stream over a ledge, round a stone and out of a pool stands as it does on the CPU;
//   a gate lets through what it does there;
//   water that is not stepped stands as it was, and goes on when it is;
//   what the CPU has settled goes on on the GPU without a jump;
//   a run repeats to the bit;
//   a river can be removed and another take its place.
//
// CTest runs it under strict validation (tests/renderers/CMakeLists.txt).
//
// Plain exit-code program, like the other Vulkan tests here. Exits 42 (CTest "Skipped") when no Vulkan GPU is available.
// Headless: no window opens.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/River.hpp"
#include "threepp/scenes/Scene.hpp"

#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    constexpr int   kW = 256, kH = 192;
    constexpr float kLip = 4.f, kDrop = 0.8f;

    using vktest::check;

    // 2 m wide and 11 m long along z: a run, a ledge, a stone below it and a pool
    River::Site site(Object3D* stone) {
        River::Site s;
        s.x0 = -1.5f, s.z0 = -0.5f;
        s.width = 3.f, s.length = 12.f;
        s.cellSize = 0.1f;
        s.bed      = [](float x, float z) {
            if (std::abs(x) > 1.f || z < 0.f || z > 11.f) return 3.f;
            return z < kLip ? 0.1f * x * x - 0.02f * z : -kDrop - 0.03f * (z - kLip);
        };
        s.level   = [](float, float z) { return z < kLip ? -9.f : -kDrop + 0.1f; };
        s.inflows = {{-1.f, 0.f, 1.f, 0.4f, 0.35f}};
        s.outflows = {{-1.f, 10.5f, 1.f, 11.f, -kDrop + 0.1f}};
        s.obstacles = {stone};
        return s;
    }

    std::shared_ptr<Mesh> makeStone() {
        auto stone = Mesh::create(BoxGeometry::create(0.5f, 1.f, 0.5f), MeshStandardMaterial::create());
        stone->position.set(0.2f, -kDrop, 7.5f);
        return stone;
    }

    struct Off {
        float depth = 0.f, speed = 0.f, most = 0.f;
    };

    // How far apart two rivers are, over every point of a grid
    Off off(const River& a, const River& b) {
        Off o;
        int n = 0;
        for (float z = 0.25f; z < 10.3f; z += 0.1f) {
            for (float x = -0.95f; x < 1.f; x += 0.1f, ++n) {
                const auto p = a.at(x, z), q = b.at(x, z);
                const float d = std::abs(p.depth - q.depth);
                o.depth += d, o.most = std::max(o.most, d);
                o.speed += p.velocity.distanceTo(q.velocity);
            }
        }
        o.depth /= float(n), o.speed /= float(n);
        return o;
    }

    std::string mm(float metres) {
        char b[32];
        std::snprintf(b, sizeof(b), "%.2f mm", metres * 1000.f);
        return b;
    }

    std::string number(float v) {
        char b[32];
        std::snprintf(b, sizeof(b), "%.4f", v);
        return b;
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto vk = vktest::openHeadlessVulkan("VulkanRiver_test", kW, kH);
    if (!vk) return vktest::kSkipCode;
    Canvas&         canvas = *vk.canvas;
    VulkanRenderer& r      = *vk.renderer;
    vktest::pinNativeOutput(r);

    Scene scene;
    scene.background  = Color(0.f, 0.f, 0.f);
    scene.environment = vktest::constantEnv(0.8f);
    PerspectiveCamera camera(50.f, float(kW) / kH, 0.1f, 100.f);
    camera.position.set(3.f, 3.f, 12.f);
    camera.lookAt({0.f, -0.5f, 5.f});
    const auto draw = [&] { canvas.animateOnce([&] { r.render(scene, camera); }); };
    const auto stone = makeStone();
    scene.add(stone);

    const auto onGpu = [&](River& m, int frames) {
        for (int i = 0; i < frames; ++i) {
            m.step(1.f / 60.f);
            draw();
        }
        for (int i = 0; i < 4; ++i) draw();// what it did reaches the CPU
    };

    std::printf("the GPU's water and the CPU's\n");
    auto gpu = River::create(site(stone.get())), cpu = River::create(site(stone.get()));
    scene.add(gpu);
    gpu->settle(40.f);
    cpu->settle(40.f);
    onGpu(*gpu, 60);
    cpu->settle(1.f);
    cpu->solve();
    check(cpu->volume() > 0.5f, "there is water, " + number(cpu->volume()) + " m3");
    check(std::abs(gpu->volume() / cpu->volume() - 1.f) < 0.01f, "as much on the GPU, " + number(gpu->volume()) + " m3");
    {
        const auto o = off(*gpu, *cpu);
        check(o.depth < 2e-3f && o.most < 0.04f, "their depths are " + mm(o.depth) + " apart, " + mm(o.most) + " at most");
        check(o.speed < 0.05f, "their velocities are " + number(o.speed) + " m/s apart");
    }
    {
        float a = 0.f, b = 0.f;
        for (const auto& l : gpu->landings()) a += 0.1f * l.flow;
        for (const auto& l : cpu->landings()) b += 0.1f * l.flow;
        check(a > 0.2f && std::abs(a - b) < 0.05f, "over the ledge fall " + number(a) + " m3/s, " + number(b) + " on the CPU");
    }

    std::printf("again, as another river\n");
    std::vector<River::Water> first;
    for (float z = 0.25f; z < 10.3f; z += 0.1f) first.push_back(gpu->at(0.05f, z));
    scene.remove(*gpu);
    gpu.reset();
    draw();
    gpu = River::create(site(stone.get()));
    scene.add(gpu);
    gpu->settle(40.f);
    onGpu(*gpu, 60);
    {
        bool        same = true;
        std::size_t k    = 0;
        for (float z = 0.25f; z < 10.3f; z += 0.1f, ++k) {
            const auto w = gpu->at(0.05f, z);
            same         = same && w.depth == first[k].depth && w.velocity.z == first[k].velocity.z && w.foam == first[k].foam;
        }
        check(same, "the same run is the same to the bit");
    }
    scene.remove(*gpu);
    gpu.reset();
    draw();

    std::printf("a pond that the CPU filled, and its gate\n");
    {
        River::Site s;
        s.x0 = -1.5f, s.z0 = -0.5f;
        s.width = 3.f, s.length = 12.f;
        s.cellSize = 0.1f;
        s.bed      = [](float x, float z) { return std::abs(x) > 1.f || z < 0.f || z > 11.f ? 3.f : 0.f; };
        s.level    = [](float, float z) { return z < 5.f ? 0.8f : 0.05f; };
        s.gates    = {{-1.f, 5.f, 1.f, 5.f, 0.f}};
        s.outflows = {{-1.f, 10.f, 1.f, 11.f, 0.05f}};
        auto a = River::create(s), b = River::create(s);
        for (auto* m : {a.get(), b.get()}) {
            m->setGate(0, 0.08f);
            m->settle(2.f);
            m->solve();
            m->setGate(0, 0.f);
        }
        const float before = a->at(0.f, 3.f).depth;
        scene.add(a);
        onGpu(*a, 30);
        for (int i = 0; i < 30; ++i) b->step(1.f / 60.f), b->solve();
        const auto o = off(*a, *b);
        check(before < 0.78f && std::abs(a->volume() - b->volume()) < 0.02f, "from a pond that has sunk to " + number(before) + " m it goes on, " + number(a->volume()) + " m3, " + number(b->volume()) + " on the CPU");
        check(o.depth < 4e-3f, "their depths are " + mm(o.depth) + " apart");
        check(a->gateFlow(0) == 0.f, "nothing passes the shut gate");
        const float still = a->volume();
        for (int i = 0; i < 12; ++i) draw();
        check(a->volume() == still, "not asked to run it stands, " + number(a->volume()) + " m3");
        for (auto* m : {a.get(), b.get()}) m->setGate(0, 0.06f);
        onGpu(*a, 30);
        for (int i = 0; i < 30; ++i) b->step(1.f / 60.f), b->solve();
        check(a->gateFlow(0) > 0.2f && std::abs(a->gateFlow(0) / b->gateFlow(0) - 1.f) < 0.03f,
              "under the open one pass " + number(a->gateFlow(0)) + " m3/s, " + number(b->gateFlow(0)) + " on the CPU");
        scene.remove(*a);
    }

    (void) r.readRGBPixels();// nothing left in flight
    return vktest::failures == 0 ? 0 : 1;
}
