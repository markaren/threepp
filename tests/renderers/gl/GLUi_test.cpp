// The interface (threepp/ui) as GLRenderer draws it: the same pixels the CPU
// rasterizer makes of the list, and the renderer's state left as it was.

#include "gl_test_helpers.hpp"

#include "../../ui/ui_parity.hpp"

#include <algorithm>

namespace {

    std::vector<unsigned char> topDown(std::vector<unsigned char> rgb, int width, int height) {
        const auto row = static_cast<std::ptrdiff_t>(width) * 3;
        for (int y = 0; y < height / 2; ++y) {
            std::swap_ranges(rgb.begin() + row * y, rgb.begin() + row * (y + 1), rgb.begin() + row * (height - 1 - y));
        }
        return rgb;
    }

    // As numbers in the target: a render target's clear colour is not encoded
    // for display, as the screen's is.
    Color background() {
        Color c;
        c.r = ui_parity::kBackground[0] / 255.f;
        c.g = ui_parity::kBackground[1] / 255.f;
        c.b = ui_parity::kBackground[2] / 255.f;
        return c;
    }

}// namespace

TEST_CASE("GL: the interface is drawn as the CPU rasterizer draws it") {

    GLRenderer renderer(glCanvas());
    renderer.setClearColor(background());
    auto target = RenderTarget::create(ui_parity::kWidth, ui_parity::kHeight, RenderTarget::Options{});
    renderer.setRenderTarget(target.get());
    auto scene = Scene::create();
    auto camera = PerspectiveCamera::create(60, 1.f, 0.1f, 10);

    const auto doc = ui_parity::everything();
    for (int frame = 0; frame < 2; ++frame) {// the second with everything uploaded
        renderer.render(*scene, *camera);
        renderer.renderUi(doc->update(0.f));
        const auto d = ui_parity::compare(doc->update(0.f), topDown(renderer.readRGBPixels(), ui_parity::kWidth, ui_parity::kHeight));
        CAPTURE(frame, d.worst, d.beyond);
        CHECK(d.worst <= 3);
        CHECK(d.beyond < 40);
    }
    renderer.setRenderTarget(nullptr);
    renderer.dispose();
}

TEST_CASE("GL: the interface follows the size of the window") {

    auto& canvas = glCanvas();
    const auto before = canvas.size();
    GLRenderer renderer(canvas);
    renderer.setClearColor(background());
    // The canvas is every test's, and keeps its listeners.
    static GLRenderer* current = nullptr;
    current = &renderer;
    canvas.onWindowResize([](WindowSize size) {
        if (current) current->setSize(size);
    });
    const auto resize = [&](int width, int height) {
        canvas.setSize({width, height});
        // Some window systems say so a little later.
        for (int i = 0; i < 50 && (canvas.size().width() != width || canvas.size().height() != height); ++i) canvas.animateOnce([] {});
    };
    auto scene = Scene::create();
    auto camera = PerspectiveCamera::create(60, 1.f, 0.1f, 10);

    ui::Document doc(canvas);
    doc.setScale(1.f);
    ui_parity::addCornerMark(doc);
    for (const auto& [width, height] : {std::pair{500, 400}, std::pair{260, 200}}) {
        resize(width, height);
        renderer.render(*scene, *camera);
        doc.render(renderer, 0.f);
        CAPTURE(width, height, doc.size().w, doc.size().h);
        CHECK(doc.size().w == static_cast<float>(width));
        CHECK(doc.size().h == static_cast<float>(height));
        CHECK(ui_parity::markInCorner(topDown(renderer.readRGBPixels(), width, height), width, height));
    }
    resize(before.width(), before.height());
    current = nullptr;
    renderer.dispose();
}

TEST_CASE("GL: a scene looks the same after an interface has been drawn") {

    GLRenderer renderer(glCanvas());
    auto target = RenderTarget::create(RT_WIDTH, RT_HEIGHT, RenderTarget::Options{});
    renderer.setRenderTarget(target.get());

    auto scene = Scene::create();
    scene->add(HemisphereLight::create(0xffffff, 0x404040, 1.f));
    auto texture = Texture::create(Image(std::vector<unsigned char>{255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255}, 2, 2));
    texture->needsUpdate();
    auto textured = MeshPhongMaterial::create();
    textured->map = texture;
    scene->add(Mesh::create(BoxGeometry::create(), textured));
    auto glass = MeshBasicMaterial::create();
    glass->color = Color(0x00ffff);
    glass->transparent = true;
    glass->opacity = 0.5f;
    auto sphere = Mesh::create(SphereGeometry::create(0.5f), glass);
    sphere->position.set(0.5f, 0.2f, 1.f);
    scene->add(sphere);
    auto camera = PerspectiveCamera::create(60, 1.f, 0.1f, 10);
    camera->position.z = 3;

    renderer.render(*scene, *camera);
    const auto before = renderer.readRGBPixels();
    const auto doc = ui_parity::everything();
    renderer.renderUi(doc->update(0.f));
    CHECK(renderer.readRGBPixels() != before);
    renderer.render(*scene, *camera);
    CHECK(renderer.readRGBPixels() == before);

    renderer.setRenderTarget(nullptr);
    renderer.dispose();
}
