// VulkanPrepareTextures_test: a scene whose textures were given to the worker
// threads ahead of its first frame (prepareTextures) draws the same picture as
// one that was not, and what was changed on a texture in between is kept.
//
// Plain exit-code program. Exits 42 (CTest "Skipped") without a Vulkan GPU.

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "vulkan_test_util.hpp"

#include <cstdio>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kSide = 5;// tiles

    enum class How { Unprepared,
                     Prepared,
                     EditedAfter };

    std::shared_ptr<DataTexture> tile(int k) {
        const unsigned int n = 64u + 16u * static_cast<unsigned int>(k % 5);// some sizes are no power of two
        std::vector<unsigned char> px(static_cast<size_t>(n) * n * 4);
        for (size_t i = 0; i < px.size(); ++i)
            px[i] = i % 4 == 3 ? 255 : static_cast<unsigned char>((i / 4 / 8 + static_cast<size_t>(k) * 37 * (i % 4 + 1)) % 256);
        auto t = DataTexture::create(px, n, n);
        t->needsUpdate();
        return t;
    }

    std::vector<unsigned char> picture(How how) {
        auto gpu = vktest::openHeadlessVulkan("VulkanPrepareTextures_test", 320, 320);
        if (!gpu) std::exit(vktest::kSkipCode);
        VulkanRenderer& renderer = *gpu.renderer;
        vktest::pinNativeOutput(renderer);
        renderer.setBloomIntensity(0.f);
        renderer.toneMapping = ToneMapping::None;

        Scene scene;
        std::vector<std::shared_ptr<DataTexture>> tiles;
        for (int k = 0; k < kSide * kSide; ++k) {
            auto material = MeshBasicMaterial::create();
            tiles.push_back(tile(k));
            if (how != How::EditedAfter) tiles.back()->colorSpace = ColorSpace::sRGB;
            material->map = tiles.back();
            auto mesh = Mesh::create(PlaneGeometry::create(0.95f, 0.95f), material);
            mesh->position.set(static_cast<float>(k % kSide) - 2.f, static_cast<float>(k / kSide) - 2.f, 0.f);
            scene.add(mesh);
        }
        if (how != How::Unprepared) renderer.prepareTextures(scene);
        if (how == How::EditedAfter)
            for (auto& t : tiles) t->colorSpace = ColorSpace::sRGB;

        OrthographicCamera camera(-2.5f, 2.5f, 2.5f, -2.5f, 0.1f, 10.f);
        camera.position.z = 5;
        for (int i = 0; i < 4; ++i) gpu.canvas->animateOnce([&] { renderer.render(scene, camera); });
        return renderer.readRGBPixels();
    }

}// namespace

int main() {

    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const auto plain = picture(How::Unprepared);
    size_t lit = 0;
    for (const auto v : plain) lit += v > 40;
    vktest::check(lit > plain.size() / 4, "the tiles are seen");
    vktest::check(picture(How::Prepared) == plain, "prepared ahead: the same picture");
    vktest::check(picture(How::EditedAfter) == plain, "a colour space set after it was prepared is kept");
    std::printf("%s: %d failure(s)\n", vktest::failures == 0 ? "PASS" : "FAIL", vktest::failures);
    return vktest::failures == 0 ? 0 : 1;
}
