// VulkanEmitterVideo_test: the emitter list takes over the records of every
// instance whose inputs are unchanged, so a playing emissive screen redoes only
// itself, and what it uploads is word for word what a walk from nothing makes
// (THREEPP_VULKAN_EMITTER_CHECK=1, which this test sets).
//
//   [1] a screen redrawn each frame among static, instanced, mirrored and
//       mapped emitters: one instance redone a frame;
//   [2] one box moves: that box alone;
//   [3] the instanced emitters' material changes: those instances;
//   [4] emitters removed, added, hidden and shown: the records still match.
//
// Exit 42 (SKIP) without a Vulkan device.

#include "threepp/threepp.hpp"

#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"

#include "vulkan_test_util.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kW = 200, kH = 150;
    constexpr int kMap = 64;
    constexpr int kBoxes = 6, kInstances = 16;

    using vktest::check;
    using vktest::failures;

    std::shared_ptr<Texture> map() {
        std::vector<unsigned char> data(kMap * kMap * 4, 0);
        for (size_t i = 3; i < data.size(); i += 4) data[i] = 255;
        Image img{ImageData(std::move(data)), unsigned(kMap), unsigned(kMap)};
        auto tex = Texture::create(img);
        tex->format = Format::RGBA;
        tex->colorSpace = ColorSpace::sRGB;
        tex->needsUpdate();
        return tex;
    }

    // Bright squares that move with `frame`, so the lit pieces come and go.
    void paint(Texture& tex, int frame) {
        auto& data = tex.image().data();
        for (int y = 0; y < kMap; ++y)
            for (int x = 0; x < kMap; ++x) {
                const bool on = ((x + 3 * frame) % 32) < 10 && ((y + 2 * frame) % 48) < 24;
                unsigned char* p = &data[(y * kMap + x) * 4];
                p[0] = p[1] = p[2] = on ? 255 : 0;
            }
        tex.needsUpdate();
    }

    std::shared_ptr<MeshStandardMaterial> lamp(float r, float g, float b, float intensity) {
        auto m = MeshStandardMaterial::create();
        m->color = Color(0.f, 0.f, 0.f);
        m->emissive = Color(r, g, b);
        m->emissiveIntensity = intensity;
        return m;
    }

}// namespace

int main() {
    vktest::setEnv("THREEPP_VULKAN_EMITTER_CHECK", "1");

    auto vk = vktest::openHeadlessVulkan("VulkanEmitterVideo_test", kW, kH);
    if (!vk) return vktest::kSkipCode;
    VulkanRenderer& renderer = *vk.renderer;
    vktest::pinNativeOutput(renderer);

    Scene scene;
    auto floorMat = MeshStandardMaterial::create();
    floorMat->color = Color(0.8f, 0.8f, 0.8f);
    auto floor = Mesh::create(BoxGeometry::create(20.f, 0.2f, 20.f), floorMat);
    floor->position.y = -0.1f;
    scene.add(floor);

    const auto box = BoxGeometry::create(0.4f, 0.4f, 0.4f);
    std::vector<std::shared_ptr<Mesh>> boxes;
    for (int i = 0; i < kBoxes; ++i) {
        auto b = Mesh::create(box, lamp(1.f, 0.6f, 0.3f, 2.f));
        b->position.set(static_cast<float>(i) - 2.5f, 0.3f, -2.f);
        boxes.push_back(b);
        scene.add(b);
    }
    // Half of them mirrored: their faces' fronts are found the other way.
    const auto instancedLamp = lamp(0.3f, 0.6f, 1.f, 1.5f);
    auto instanced = InstancedMesh::create(SphereGeometry::create(0.15f, 16, 12), instancedLamp, kInstances);
    for (int i = 0; i < kInstances; ++i) {
        Matrix4 m;
        m.makeScale(i % 2 ? -1.f : 1.f, 1.f, 1.f);
        m.setPosition(static_cast<float>(i % 8) * 0.6f - 2.1f, 0.2f, static_cast<float>(i / 8) * 0.8f - 0.4f);
        instanced->setMatrixAt(i, m);
    }
    instanced->instanceMatrix()->needsUpdate();
    scene.add(instanced);

    const auto stillMap = map();
    paint(*stillMap, 5);
    auto stillMat = lamp(1.f, 1.f, 1.f, 3.f);
    stillMat->emissiveMap = stillMap;
    auto still = Mesh::create(PlaneGeometry::create(1.2f, 1.f), stillMat);
    still->position.set(-2.f, 1.2f, -3.f);
    scene.add(still);

    const auto video = map();
    auto videoMat = lamp(1.f, 1.f, 1.f, 4.f);
    videoMat->emissiveMap = video;
    auto screen = Mesh::create(PlaneGeometry::create(2.4f, 1.4f), videoMat);
    screen->position.set(1.f, 1.4f, -3.f);
    scene.add(screen);

    PerspectiveCamera camera(45.f, static_cast<float>(kW) / kH, 0.1f, 100.f);
    camera.position.set(0.f, 3.f, 5.f);
    camera.lookAt(Vector3{0.f, 0.5f, -1.f});
    camera.updateMatrixWorld();

    int frame = 0;
    const auto play = [&](int frames) {
        for (int i = 0; i < frames; ++i) {
            paint(*video, ++frame);
            renderer.render(scene, camera);
        }
    };
    const auto hold = [&](int frames) {
        for (int i = 0; i < frames; ++i) renderer.render(scene, camera);
    };
    const auto built = [&] { return renderer.tlasStats().emitterInstancesBuilt; };
    const auto mismatches = [&] { return renderer.tlasStats().emitterCheckMismatches; };

    play(1);
    hold(8);

    // [1]
    auto before = built();
    play(20);
    hold(2);
    check(built() - before == 20,
          "a screen playing 20 frames redid " + std::to_string(built() - before) + " instances (want 20)");
    check(mismatches() == 0, "walks that differ while it plays: " + std::to_string(mismatches()));

    // [2]
    hold(4);
    before = built();
    boxes[2]->position.y = 0.8f;
    hold(4);
    check(built() - before == 1, "one box moved: " + std::to_string(built() - before) + " instances redone (want 1)");

    // [3]
    before = built();
    instancedLamp->emissiveIntensity = 0.7f;
    instancedLamp->needsUpdate();
    hold(4);
    check(built() - before == kInstances, "the instanced lamps dimmed: " + std::to_string(built() - before) +
                                                  " instances redone (want " + std::to_string(kInstances) + ")");

    // [4]
    scene.remove(*boxes[0]);
    play(4);
    auto extra = Mesh::create(box, lamp(0.2f, 1.f, 0.2f, 2.f));
    extra->position.set(3.2f, 0.3f, -1.f);
    scene.add(extra);
    play(4);
    boxes[3]->visible = false;
    play(4);
    boxes[3]->visible = true;
    play(4);
    still->scale.set(1.5f, 1.f, 1.f);
    play(4);
    check(mismatches() == 0, "walks that differ after removes, adds, hides and shows: " + std::to_string(mismatches()));
    check(renderer.tlasStats().emitterInstancesBuilt > 0, "the walk ran");

    std::printf("emitter video: %d failed\n", failures);
    return failures ? 1 : 0;
}
