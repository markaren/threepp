// VulkanHair_test: Hair as the renderer moves it on the GPU, held to the same hair solved on the CPU.
//
//   combed and left alone, swinging, seen from elsewhere and from far away it is where the CPU has it, and turned as there;
//   in its own colours it is as bright in front of a light as the same ribbons in a plain mesh;
//   hair can be removed and other hair take its place, and two heads of hair do not mind one another.
//
// CTest runs it under strict validation (tests/renderers/CMakeLists.txt).
//
// Plain exit-code program, like the other Vulkan tests here. Exits 42 (CTest "Skipped") when no Vulkan GPU is available.
// Headless: no window opens.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/Hair.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/scenes/Scene.hpp"

#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kSize = 384, kPoints = 14;

    using vktest::check;
    using Aov = VulkanRenderer::GBufferAOV;

    // Two bones, one above the other, and hair from a 30 cm wide square that hangs from the one to the other
    Hair::Strands tuft(int count, float radius) {
        std::mt19937                          rng(5);
        std::uniform_real_distribution<float> at(-0.15f, 0.15f), any(0.f, 1.f);
        Hair::Strands                         s;
        s.points = kPoints;
        for (int i = 0; i < count; ++i) {
            const float x = at(rng), z = at(rng), red = any(rng);
            for (int k = 0; k < kPoints; ++k) {
                const float e = float(k) / (kPoints - 1);
                s.positions.insert(s.positions.end(), {x + 0.05f * std::sin(6.f * e + 20.f * x), 1.4f - 0.4f * e, z + 0.04f * e});
                s.normals.insert(s.normals.end(), {x, 0.02f, z + 0.1f});
                s.colors.insert(s.colors.end(), {0.3f + 0.6f * red, 0.3f, 0.2f});
                s.skinIndex.insert(s.skinIndex.end(), {0, 1, 0, 0});
                s.skinWeight.insert(s.skinWeight.end(), {1.f - 0.5f * e, 0.5f * e, 0.f, 0.f});
            }
            s.radii.push_back(radius);
        }
        return s;
    }

    struct Head {
        std::shared_ptr<Bone>     top = Bone::create(), low = Bone::create();
        std::shared_ptr<Skeleton> skeleton;
        std::shared_ptr<Hair>     hair;

        Head(int count, float radius) {
            top->position.y = 1.4f;
            low->position.y = -0.4f;
            top->add(low);
            top->updateMatrixWorld(true);
            skeleton = Skeleton::create({top, low});
            hair     = Hair::create(tuft(count, radius));
            hair->bind(skeleton);
            hair->balls.push_back({0, {0.f, -0.45f, 0.16f}, 0.08f});
        }
        void pose(float x, float turn, float bend) const {
            top->position.x = x;
            top->rotation.y = turn;
            low->rotation.x = bend;
            top->updateMatrixWorld(true);
        }
    };

    struct View {
        std::vector<float> depth;// m, from the camera
        std::vector<float> nx, ny, nz;
    };

    float half(std::uint16_t h) {
        const int   e = (h >> 10) & 31, m = h & 1023;
        const float v = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m + 1024), e - 25);
        return h & 0x8000 ? -v : v;
    }

    View read(VulkanRenderer& r, const Camera& camera) {
        View                 v;
        std::vector<uint8_t> bytes;
        int                  w = 0, h = 0, per = 0;
        if (!r.readGBufferAOV(Aov::Depth, bytes, w, h, per)) return v;
        v.depth.resize(std::size_t(w) * h);
        VulkanRenderer::decodeDepthAOV(reinterpret_cast<const float*>(bytes.data()), v.depth.size(), camera, v.depth.data());
        if (!r.readGBufferAOV(Aov::Normal, bytes, w, h, per)) return v;
        for (std::size_t i = 0; i < v.depth.size(); ++i) {
            std::uint16_t n[3];
            std::memcpy(n, bytes.data() + i * per, sizeof(n));
            v.nx.push_back(half(n[0]) * 2.f - 1.f), v.ny.push_back(half(n[1]) * 2.f - 1.f), v.nz.push_back(half(n[2]) * 2.f - 1.f);
        }
        return v;
    }

    std::string number(double v) {
        char b[32];
        std::snprintf(b, sizeof(b), "%.4g", v);
        return b;
    }

    // Both pictures show the same hair in the same places
    void same(const View& a, const View& b, const std::string& what) {
        int   hair = 0, one = 0, off = 0, turned = 0;
        for (std::size_t i = 0; i < a.depth.size(); ++i) {
            const bool p = a.depth[i] < 50.f, q = b.depth[i] < 50.f;
            hair += p && q;
            one += p != q;
            if (!p || !q) continue;
            if (std::abs(a.depth[i] - b.depth[i]) > 2e-4f * b.depth[i] + 1e-4f) {
                ++off;
            } else if (a.nx[i] * b.nx[i] + a.ny[i] * b.ny[i] + a.nz[i] * b.nz[i] < 0.995f) {
                ++turned;
            }
        }
        check(hair > 300 && one <= hair / 100 && off <= hair / 100 && turned <= hair / 100,
              what + ": " + std::to_string(hair) + " pixels of it, " + std::to_string(one) + " in only one, " + std::to_string(off) + " at another depth, " + std::to_string(turned) + " turned otherwise");
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto vk = vktest::openHeadlessVulkan("VulkanHair_test", kSize, kSize);
    if (!vk) return vktest::kSkipCode;
    Canvas&         canvas = *vk.canvas;
    VulkanRenderer& r      = *vk.renderer;
    vktest::pinNativeOutput(r);
    r.setEventCameraEnabled(true);// its frames are all taken through the same points: a strand is narrower than a pixel

    Scene scene;
    scene.background  = Color(0.f, 0.f, 0.f);
    scene.environment = vktest::constantEnv(0.6f);
    auto sun          = DirectionalLight::create(0xffffff, 2.f);
    sun->position.set(1.f, 2.f, 3.f);
    scene.add(sun);
    PerspectiveCamera camera(40.f, 1.f, 0.05f, 100.f);
    const auto        stand = [&](float x, float y, float z) {
        camera.position.set(x, y, z);
        camera.lookAt({0.f, 1.2f, 0.f});
        camera.updateMatrixWorld(true);
    };
    const auto draw = [&] { canvas.animateOnce([&] { r.render(scene, camera); }); };

    Head gpu(3000, 4e-4f), cpu(3000, 4e-4f);
    scene.add(gpu.hair);
    auto plain = Mesh::create(cpu.hair->geometry(), cpu.hair->material());
    plain->frustumCulled = false;

    // The GPU's hair, and then the CPU's as a mesh like any other
    const auto compare = [&](const std::string& what) {
        const auto a = read(r, camera);
        const auto x = r.readRGBPixels();
        scene.remove(*gpu.hair);
        scene.add(plain);
        draw();
        draw();
        const auto b = read(r, camera);
        const auto y = r.readRGBPixels();
        same(a, b, what);
        scene.remove(*plain);
        scene.add(gpu.hair);
        double p = 0., q = 0.;
        for (std::size_t i = 0; i < std::min(x.size(), y.size()); ++i) p += x[i], q += y[i];
        check(q > 0. && std::abs(p / q - 1.) < 0.02, "  as bright: " + number(p / double(x.size())) + " and " + number(q / double(y.size())));
    };
    const auto frame = [&](float dt) {
        for (const auto* h : {&gpu, &cpu}) h->hair->step(dt);
        draw();
        cpu.hair->solve(camera, float(kSize));
    };

    stand(0.f, 1.3f, 1.2f);
    std::printf("the GPU's hair and the CPU's\n");
    for (int i = 0; i < 3; ++i) frame(1.f / 60.f);
    compare("as it was combed");

    for (int i = 0; i < 25; ++i) {
        for (const auto* h : {&gpu, &cpu}) h->pose(0.01f * float(i), 0.05f * float(i), 0.02f * float(i));
        frame(i % 3 ? 1.f / 60.f : 1.f / 35.f);
    }
    compare("on the move");

    for (const auto* h : {&gpu, &cpu}) h->pose(0.1f, 0.4f, 0.f);
    for (int i = 0; i < 6; ++i) frame(1.f / 60.f);
    stand(1.5f, 2.f, 2.f);
    frame(1.f / 60.f);
    compare("just come to a stop, from elsewhere");

    stand(0.f, 1.3f, 5.f);
    frame(1.f / 60.f);
    check(gpu.hair->drawnCount() == cpu.hair->drawnCount() && gpu.hair->drawnCount() < 3000, "from far away " + std::to_string(gpu.hair->drawnCount()) + " of 3000 strands are drawn");
    compare("  and they");

    stand(0.f, 1.3f, 1.2f);
    for (int i = 0; i < 20; ++i) frame(1.f / 60.f);
    compare("close again");

    std::printf("other hair\n");
    {
        Head a(800, 8e-4f), b(900, 8e-4f);
        b.top->position.x = 0.3f;
        scene.remove(*gpu.hair);
        gpu.hair.reset();
        draw();
        scene.add(a.hair);
        scene.add(b.hair);
        for (int i = 0; i < 8; ++i) {
            a.pose(-0.2f, 0.02f * float(i), 0.f);
            b.pose(0.2f, 0.f, 0.02f * float(i));
            a.hair->step(1.f / 60.f);
            b.hair->step(1.f / 60.f);
            draw();
        }
        const auto two  = read(r, camera);
        const auto side = [&](bool left) {
            int n = 0;
            for (std::size_t i = 0; i < two.depth.size(); ++i) n += two.depth[i] < 50.f && (i % kSize < kSize / 2) == left;
            return n;
        };
        check(side(true) > 2000 && side(false) > 2000, "two heads of hair, " + std::to_string(side(true)) + " and " + std::to_string(side(false)) + " pixels");
        scene.remove(*a.hair);
        scene.remove(*b.hair);
        draw();
    }

    (void) r.readRGBPixels();// nothing left in flight
    return vktest::failures == 0 ? 0 : 1;
}
