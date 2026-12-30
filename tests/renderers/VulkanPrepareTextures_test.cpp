// VulkanPrepareTextures_test: a scene whose textures were given to the worker
// threads ahead of its first frame (prepareTextures) draws the same picture as
// one that was not, and what was changed on a texture in between is kept. One
// prepared for a scene that is dropped before a frame draws it is let go.
//
// Plain exit-code program. Exits 42 (CTest "Skipped") without a Vulkan GPU.

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <thread>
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

    // flat: an orthographic camera, whose frames are 2D ones and build no scene.
    std::vector<unsigned char> picture(How how, bool flat) {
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
        PerspectiveCamera eye(53.f, 1.f, 0.1f, 10.f);
        camera.position.z = 5;
        eye.position.z = 5;
        for (int i = 0; i < 4; ++i) gpu.canvas->animateOnce([&] { flat ? renderer.render(scene, camera) : renderer.render(scene, eye); });
        return renderer.readRGBPixels();
    }

    enum class Then { Draw3D,
                      Draw2D,
                      PrepareMore };

    // Whether the textures of a scene that was prepared and then dropped undrawn are freed, while the program goes on
    // with another one. (As soon as the worker threads are done with them: ten seconds at most.)
    bool droppedAreFreed(Then then) {
        auto gpu = vktest::openHeadlessVulkan("VulkanPrepareTextures_test", 64, 64);
        if (!gpu) std::exit(vktest::kSkipCode);
        std::vector<std::weak_ptr<Texture>> dropped;
        {
            Scene level;
            for (int k = 0; k < 4; ++k) {
                auto material = MeshBasicMaterial::create();
                material->map = tile(k);
                dropped.push_back(material->map);
                level.add(Mesh::create(PlaneGeometry::create(1.f, 1.f), material));
            }
            gpu.renderer->prepareTextures(level);
        }
        Scene scene;
        scene.add(Mesh::create(PlaneGeometry::create(1.f, 1.f), MeshBasicMaterial::create()));
        OrthographicCamera flat(-2.5f, 2.5f, 2.5f, -2.5f, 0.1f, 10.f);
        PerspectiveCamera eye(53.f, 1.f, 0.1f, 10.f);
        flat.position.z = 5;
        eye.position.z = 5;
        const auto left = [&] { return std::any_of(dropped.begin(), dropped.end(), [](const auto& t) { return !t.expired(); }); };
        for (int i = 0; i < 1000 && left(); ++i) {
            if (then == Then::PrepareMore) gpu.renderer->prepareTextures(scene);
            else gpu.canvas->animateOnce([&] { then == Then::Draw2D ? gpu.renderer->render(scene, flat) : gpu.renderer->render(scene, eye); });
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (then != Then::PrepareMore) (void) gpu.renderer->readRGBPixels();
        return !left();
    }

}// namespace

int main() {

    std::setvbuf(stdout, nullptr, _IONBF, 0);
    for (const bool flat : {false, true}) {
        std::printf("%s\n", flat ? "a 2D frame" : "a 3D frame");
        const auto plain = picture(How::Unprepared, flat);
        size_t lit = 0;
        for (const auto v : plain) lit += v > 40;
        vktest::check(lit > plain.size() / 4, "the tiles are seen");
        vktest::check(picture(How::Prepared, flat) == plain, "prepared ahead: the same picture");
        vktest::check(picture(How::EditedAfter, flat) == plain, "a colour space set after it was prepared is kept");
    }
    std::printf("a scene prepared, and dropped undrawn\n");
    vktest::check(droppedAreFreed(Then::Draw3D), "its textures are freed while another is drawn");
    vktest::check(droppedAreFreed(Then::Draw2D), "and with 2D frames");
    vktest::check(droppedAreFreed(Then::PrepareMore), "and with nothing drawn, when the next is prepared");
    std::printf("%s: %d failure(s)\n", vktest::failures == 0 ? "PASS" : "FAIL", vktest::failures);
    return vktest::failures == 0 ? 0 : 1;
}
