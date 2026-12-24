// VulkanResize_test: the first render() after a resize draws its frame at the new
// size, and what it drew can be read back.
//
// render() used to note that a resize was due and draw at the old size, and the
// end of that frame made the resize: the new images held nothing, and the picture
// just drawn had gone with the old ones. A resize is now made by render(), before
// its frame, and never at a frame's end.
//
// A white square fills the top left quarter of the frame at every size, so a
// picture is judged by its size and by the middle of its four quarters.
//
// Plain exit-code program, like the other Vulkan tests here. Exits 42 (CTest
// "Skipped") when no Vulkan GPU is available. Headless: no window opens. It turns
// the validation layer on itself, like VulkanRendererLifetime_test: a resize
// frees what the frames before it used.

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;
using vktest::check;
using vktest::failures;

namespace {

    const WindowSize kSmall{96, 64}, kBig{160, 112}, kOdd{121, 83};

    std::string str(const WindowSize& s) {
        return std::to_string(s.width()) + "x" + std::to_string(s.height());
    }

    // 'W' where the middle of a quarter is bright and '.' where it is dark: top
    // left, top right, bottom left, bottom right. The size when that is wrong.
    std::string quarters(const std::vector<unsigned char>& rgb, const WindowSize& s) {
        const auto w = static_cast<std::size_t>(s.width()), h = static_cast<std::size_t>(s.height());
        if (rgb.size() != w * h * 3) {
            return std::to_string(rgb.size()) + " bytes, not " + std::to_string(w * h * 3);
        }
        std::string out;
        for (const std::size_t y : {h / 4, 3 * h / 4}) {
            for (const std::size_t x : {w / 4, 3 * w / 4}) out += rgb[(y * w + x) * 3 + 1] > 128 ? 'W' : '.';
        }
        return out;
    }

    void checkPicture(const std::string& what, const std::vector<unsigned char>& rgb, const WindowSize& s,
                      const std::string& want = "W...") {
        const std::string got = quarters(rgb, s);
        check(got == want, what + ": " + str(s) + (got == want ? "" : ", got " + got + ", wanted " + want));
    }

    // A unit square in a view of [-1, 1] x [-1, 1].
    std::shared_ptr<Scene> squareAt(float x, float y) {
        auto material   = MeshBasicMaterial::create();
        material->color = Color(0xffffff);
        auto square     = Mesh::create(PlaneGeometry::create(1.f, 1.f), material);
        square->position.set(x, y, 0.f);
        auto scene = Scene::create();
        scene->add(square);
        return scene;
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    vktest::setEnv("THREEPP_VULKAN_VALIDATION", "1");

    auto vk = vktest::openHeadlessVulkan("VulkanResize_test", kSmall.width(), kSmall.height());
    if (!vk) return vktest::kSkipCode;
    Canvas& canvas           = *vk.canvas;
    VulkanRenderer& renderer = *vk.renderer;
    vktest::pinNativeOutput(renderer);
    renderer.setSceneCaptureEnabled(true);
    const std::uint32_t errorsBefore = vulkan::validationErrorCount();

    auto scene        = squareAt(-0.5f, 0.5f);
    scene->background = Color(0x101010);
    const auto hud    = squareAt(0.5f, -0.5f);

    // Both see [-1, 1] x [-1, 1] at the square, whatever the shape of the frame.
    PerspectiveCamera persp(2.f * std::atan(0.25f) * math::RAD2DEG, 1.f, 0.1f, 100.f);
    OrthographicCamera ortho(-1.f, 1.f, 1.f, -1.f, 0.1f, 100.f);
    persp.position.z = ortho.position.z = 4.f;

    // As an application asks for a size: the canvas, and the renderer from its
    // onWindowResize handler.
    const auto resize = [&](const WindowSize& s) {
        canvas.setSize(s);
        renderer.setSize(s);
    };
    const auto frame = [&](Camera& camera) { canvas.animateOnce([&] { renderer.render(*scene, camera); }); };
    const auto settle = [&](const WindowSize& s) {
        resize(s);
        for (int i = 0; i < 3; ++i) frame(persp);
    };

    std::printf("the first frame, resized before anything was drawn\n");
    resize(kBig);
    frame(persp);
    checkPicture("perspective", renderer.readRGBPixels(), kBig);

    // A canvas loop ends the frame before the read, a bare render() leaves it
    // open and the read ends it.
    struct View {
        const char* name;
        Camera& camera;
        bool scene3d;
    };
    for (const View& view : {View{"perspective", persp, true}, View{"orthographic scene", ortho, true},
                             View{"orthographic overlay", ortho, false}}) {
        std::printf("%s\n", view.name);
        renderer.setOrthographicSceneRendering(view.scene3d);
        for (const WindowSize& s : {kSmall, kBig, kOdd}) {
            resize(s);
            frame(view.camera);
            checkPicture("in the canvas's loop", renderer.readRGBPixels(), s);
        }
        for (const WindowSize& s : {kSmall, kBig, kOdd}) {
            resize(s);
            renderer.render(*scene, view.camera);
            checkPicture("a bare render()", renderer.readRGBPixels(), s);
        }
        canvas.setSize(kSmall);
        frame(view.camera);
        checkPicture("only the canvas resized", renderer.readRGBPixels(), kSmall);
        renderer.setSize(kBig);
        frame(view.camera);
        checkPicture("only the renderer resized", renderer.readRGBPixels(), kSmall);
    }
    renderer.setOrthographicSceneRendering(true);

    std::printf("the other readbacks\n");
    {
        resize(kBig);
        frame(persp);
        checkPicture("the scene capture", renderer.readSceneRGBPixels(), kBig);

        settle(kSmall);
        resize(kOdd);
        frame(persp);
        std::vector<std::uint8_t> raw;
        int w = 0, h = 0, bytes = 0;
        const bool read = renderer.readGBufferAOV(VulkanRenderer::GBufferAOV::Depth, raw, w, h, bytes);
        std::vector<unsigned char> mask;// reversed depth: 0 is the background
        for (std::size_t i = 0; read && i + sizeof(float) <= raw.size(); i += sizeof(float)) {
            float depth;
            std::memcpy(&depth, raw.data() + i, sizeof(float));
            mask.insert(mask.end(), 3, depth > 0.f ? 255 : 0);
        }
        checkPicture("the depth", mask, kOdd);

        settle(kSmall);
        resize(kBig);
        frame(persp);
        const auto file = std::filesystem::temp_directory_path() / "threepp_VulkanResize_test.bmp";
        std::string error;
        try {
            renderer.writeFramebuffer(file);
        } catch (const std::exception& e) {
            error = e.what();
        }
        check(error.empty(), "writeFramebuffer" + (error.empty() ? "" : ": " + error));
        std::error_code ignored;
        std::filesystem::remove(file, ignored);

        // One frame behind: every frame arrives, each at its own size.
        settle(kSmall);
        (void) renderer.readRGBPixelsDeferred();
        (void) renderer.flushDeferredRGBPixels();
        const WindowSize sizes[] = {kSmall, kBig, kBig, kOdd, kSmall};
        for (std::size_t i = 0; i <= std::size(sizes); ++i) {
            VulkanRenderer::Pixels px;
            if (i < std::size(sizes)) {
                resize(sizes[i]);
                frame(persp);
                px = renderer.readRGBPixelsDeferred();
            } else {
                px = renderer.flushDeferredRGBPixels();
            }
            if (i == 0) continue;
            check(px.width == sizes[i - 1].width() && px.height == sizes[i - 1].height(),
                  "a deferred read comes at the size of its frame");
            checkPicture("a deferred read", px.rgb, sizes[i - 1]);
        }
    }

    std::printf("a resize around the frames of one iteration\n");
    {
        std::vector<unsigned char> inside;
        settle(kSmall);
        canvas.animateOnce([&] {
            resize(kBig);
            renderer.render(*scene, persp);
            inside = renderer.readRGBPixels();
        });
        checkPicture("before render(), read inside", inside, kBig);

        // After render(): the frame is whole and at its own size until the next one.
        canvas.animateOnce([&] {
            renderer.render(*scene, persp);
            resize(kSmall);
        });
        check(renderer.framebufferSize() == kBig, "after render(): framebufferSize() is still that frame's");
        checkPicture("after render()", renderer.readRGBPixels(), kBig);
        frame(persp);
        checkPicture("and the next frame", renderer.readRGBPixels(), kSmall);

        canvas.animateOnce([&] {
            resize(kOdd);
            renderer.render(*scene, persp);
            renderer.render(*hud, ortho);
        });
        checkPicture("a HUD over the first frame", renderer.readRGBPixels(), kOdd, "W..W");

        canvas.animateOnce([&] {
            renderer.render(*scene, persp);
            resize(kBig);
            renderer.render(*hud, ortho);
        });
        checkPicture("between the scene and its HUD", renderer.readRGBPixels(), kOdd, "W..W");

        // The readback has ended the frame, the HUD after it is dropped, and
        // the resize does not take the finished picture.
        canvas.animateOnce([&] {
            renderer.render(*scene, persp);
            (void) renderer.readRGBPixels();
            resize(kSmall);
            renderer.render(*hud, ortho);
        });
        checkPicture("before a HUD that comes too late", renderer.readRGBPixels(), kBig);

        canvas.animateOnce([&] {
            renderer.render(*scene, persp);
            resize(kOdd);
            renderer.render(*scene, persp);
        });
        checkPicture("between two whole frames", renderer.readRGBPixels(), kOdd);
    }

    std::printf("a viewport that lies outside the old frame\n");
    {
        settle(kSmall);
        resize(kBig);
        const int w = kBig.width(), h = kBig.height();
        renderer.setViewport(static_cast<float>(w - 60), 0.f, 60.f, 40.f);// bottom right, off kSmall
        frame(persp);
        const auto px = renderer.readRGBPixels();
        const auto at = [&](int x, int y) { return px[(static_cast<std::size_t>(y) * w + x) * 3 + 1]; };
        check(px.size() == static_cast<std::size_t>(w) * h * 3 && at(w - 45, h - 30) > 128 && at(w - 15, h - 30) < 128 &&
                      at(w / 4, h / 4) < 128,
              "the picture is in it");
        renderer.setViewport(0.f, 0.f, 0.f, 0.f);
    }

    std::printf("sizes at the edges\n");
    {
        // One pixel where the images are our own. A headless surface goes by its
        // hidden window, which now counts as minimised: the last frame stays.
        const auto last = renderer.readRGBPixels().size();
        resize({0, 0});
        frame(persp);
        const auto none = renderer.readRGBPixels().size();
        check(none == 3 || none == last, "a canvas of no size draws one pixel, or keeps the last frame");
        resize(kBig);
        frame(persp);
        checkPicture("and a frame again", renderer.readRGBPixels(), kBig);

        // Wider than any device's images. Each render() says so, for as long as
        // the canvas asks for it (a headless surface clamps the size instead).
        const WindowSize huge{70000, 16};
        resize(huge);
        int refused = 0;
        for (int i = 0; i < 3; ++i) {
            try {
                frame(persp);
            } catch (const std::exception& e) {
                if (refused++ == 0) std::printf("  %s\n", e.what());
            }
        }
        check(refused == 3 || (refused == 0 && renderer.framebufferSize().width() < huge.width()),
              "a size the device cannot make is refused by every render(), or clamped");
        check(refused == 0 || renderer.readRGBPixels().empty(), "and leaves nothing to read");
        resize(kSmall);
        frame(persp);
        checkPicture("and a frame again", renderer.readRGBPixels(), kSmall);
    }

    check(vulkan::validationErrorCount() == errorsBefore, "the validation layer has nothing to say");

    std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
