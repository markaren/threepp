// Each scene is lit by its own lights, however the renders interleave.
//
// Every material of a built-in type reads its uniforms from one map the shader
// library keeps, the light state among them. A material was wired to its
// scene's lights when its program was resolved, and left alone while that
// scene's light state did not change. A second scene drawn in between wired
// the same map to its own lights, and the first scene went on with those.

#include "gl_test_helpers.hpp"

using namespace gltest;

namespace {

    // A white square filling the view, lit straight on by one light.
    struct LitScene {

        std::shared_ptr<Scene> scene = Scene::create();
        std::shared_ptr<Mesh> square;
        std::shared_ptr<DirectionalLight> light;

        LitScene(const std::shared_ptr<Material>& material, const Color& color, bool shadow = false) {

            square = Mesh::create(PlaneGeometry::create(2, 2), material);
            square->receiveShadow = shadow;
            scene->add(square);

            light = DirectionalLight::create(color, 3.f);
            light->position.set(0, 0, 1);
            light->castShadow = shadow;
            scene->add(light);
        }
    };

    std::shared_ptr<OrthographicCamera> frontCamera() {

        auto camera = OrthographicCamera::create(-1, 1, 1, -1, 0.1f, 10);
        camera->position.z = 5;
        return camera;
    }

    void checkRed(const std::vector<unsigned char>& pixels) {
        const auto c = centerPixel(pixels, RT_WIDTH, RT_HEIGHT);
        INFO("centre " << c.r << ", " << c.g << ", " << c.b);
        CHECK(c.r > 60);
        CHECK(c.g < 20);
    }

    void checkGreen(const std::vector<unsigned char>& pixels) {
        const auto c = centerPixel(pixels, RT_WIDTH, RT_HEIGHT);
        INFO("centre " << c.r << ", " << c.g << ", " << c.b);
        CHECK(c.g > 60);
        CHECK(c.r < 20);
    }

}// namespace

TEST_CASE("GL: two lit scenes drawn in turn keep their own lights") {

    GLRenderer renderer(glCanvas());
    const auto camera = frontCamera();

    const auto run = [&](const std::shared_ptr<Material>& a, const std::shared_ptr<Material>& b) {
        LitScene red(a, Color(1.f, 0.f, 0.f));
        LitScene green(b, Color(0.f, 1.f, 0.f));
        for (int frame = 0; frame < 3; ++frame) {
            INFO(a->type() << ", frame " << frame);
            renderer.render(*red.scene, *camera);
            checkRed(renderer.readRGBPixels());
            renderer.render(*green.scene, *camera);
            checkGreen(renderer.readRGBPixels());
        }
    };

    run(MeshStandardMaterial::create(), MeshStandardMaterial::create());
    run(MeshPhongMaterial::create(), MeshPhongMaterial::create());
    run(MeshLambertMaterial::create(), MeshLambertMaterial::create());

    // one material in both scenes
    auto shared = MeshStandardMaterial::create();
    run(shared, shared);
}

TEST_CASE("GL: a scene goes on rendering after another one and its shadow light are gone") {

    GLRenderer renderer(glCanvas());
    renderer.shadowMap().enabled = true;
    const auto camera = frontCamera();

    LitScene red(MeshStandardMaterial::create(), Color(1.f, 0.f, 0.f), true);
    renderer.render(*red.scene, *camera);
    {
        LitScene green(MeshStandardMaterial::create(), Color(0.f, 1.f, 0.f), true);
        renderer.render(*green.scene, *camera);
        checkGreen(renderer.readRGBPixels());
    }
    for (int frame = 0; frame < 2; ++frame) {
        renderer.render(*red.scene, *camera);
        checkRed(renderer.readRGBPixels());
    }
}

TEST_CASE("GL: a render nested inside a frame does not relight what is drawn after it") {

    GLRenderer renderer(glCanvas());
    const auto camera = frontCamera();

    LitScene red(MeshStandardMaterial::create(), Color(1.f, 0.f, 0.f));
    LitScene green(MeshStandardMaterial::create(), Color(0.f, 1.f, 0.f));
    auto target = RenderTarget::create(RT_WIDTH, RT_HEIGHT, RenderTarget::Options{});

    // Drawn first, and renders the other scene before it is, as a mirror does.
    auto mirror = Mesh::create(PlaneGeometry::create(0.1f, 0.1f), MeshBasicMaterial::create());
    mirror->position.set(-0.9f, -0.9f, 1.f);
    mirror->renderOrder = -1;
    mirror->onBeforeRender = RenderCallback([&](void*, Object3D*, Camera*, BufferGeometry*, Material*, std::optional<GeometryGroup>) {
        renderer.setRenderTarget(target.get());
        renderer.render(*green.scene, *camera);
        renderer.setRenderTarget(nullptr);
    });
    red.scene->add(mirror);

    for (int frame = 0; frame < 3; ++frame) {
        INFO("frame " << frame);
        renderer.render(*red.scene, *camera);
        checkRed(renderer.readRGBPixels());
    }
}
