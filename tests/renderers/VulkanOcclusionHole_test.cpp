// VulkanOcclusionHole_test: a wall that shows only through a hole in something
// near is drawn, whatever the size of the picture.
//
// The culling test lays a box on the level of the depth pyramid where the box
// spans one texel, and reads the texels under its corners. A box as wide as the
// picture needs the level of one texel, which the pyramid did not have: its last
// was two or three wide, and of three the middle one was never read. Halved
// sizes end in three from 768 to 1023, from 1536 to 2047 (2560 drawn at two
// thirds) and so on.
//
// Plain exit-code program. Exits 42 (CTest "Skipped") without a Vulkan GPU.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <cstdio>
#include <string>

using namespace threepp;

namespace {

    // Red in the middle: the wall. Anything else: what lies behind it.
    bool wallIsSeen(int w, int h, bool culling) {
        auto gpu = vktest::openHeadlessVulkan("VulkanOcclusionHole_test", w, h);
        if (!gpu) std::exit(vktest::kSkipCode);
        VulkanRenderer& renderer = *gpu.renderer;
        vktest::pinNativeOutput(renderer);
        renderer.setBloomIntensity(0.f);
        renderer.toneMapping = ToneMapping::None;
        renderer.setOcclusionCulling(culling);

        Scene scene;
        const auto box = [&](float x, float y, float z, float wide, float high, int color) {
            auto material = MeshBasicMaterial::create();
            material->color = Color(color);
            auto mesh = Mesh::create(BoxGeometry::create(wide, high, 0.02f), material);
            mesh->position.set(x, y, z);
            scene.add(mesh);
        };
        constexpr float hole = 0.05f, plate = 4.f, side = hole + plate / 2;
        box(-side, 0, -1, plate, 2 * plate, 0x202020);
        box(side, 0, -1, plate, 2 * plate, 0x202020);
        box(0, -side, -1, 2 * hole, plate, 0x202020);
        box(0, side, -1, 2 * hole, plate, 0x202020);
        box(0, 0, -20, 90, 90, 0xff0000);
        box(0, 0, -40, 300, 300, 0x0000ff);

        PerspectiveCamera camera(45.f, static_cast<float>(w) / h, 0.1f, 200.f);
        for (int i = 0; i < 8; ++i) gpu.canvas->animateOnce([&] { renderer.render(scene, camera); });
        const auto picture = renderer.readRGBPixels();
        const size_t at = (static_cast<size_t>(h / 2) * w + w / 2) * 3;
        return picture.size() > at + 2 && picture[at] > 150 && picture[at + 2] < 60;
    }

}// namespace

int main() {

    std::setvbuf(stdout, nullptr, _IONBF, 0);
    for (const auto& [w, h] : {std::pair{640, 360}, {800, 450}, {450, 800}, {1000, 1000}}) {
        const std::string size = std::to_string(w) + " x " + std::to_string(h);
        vktest::check(wallIsSeen(w, h, false), size + ", nothing culled");
        vktest::check(wallIsSeen(w, h, true), size + ", culled");
    }
    std::printf("%s: %d failure(s)\n", vktest::failures == 0 ? "PASS" : "FAIL", vktest::failures);
    return vktest::failures == 0 ? 0 : 1;
}
