// The Reflector draws its mirror image with a camera of its own per viewing
// camera: a clone of it, made the first time that camera looks at the mirror
// (three.js' getReflectionCamera). So the mirror shows what the viewer could
// see, layers included, and a scene that wants something kept out of the
// mirror takes it off the clone's layers instead of hiding it around every
// render.

#include "gl_test_helpers.hpp"

#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Reflector.hpp"
#include "threepp/objects/Water.hpp"

#include <functional>
#include <stdexcept>

namespace {

    constexpr unsigned int kPlateLayer = 3;

    struct MirrorScene {

        std::shared_ptr<Scene> scene = Scene::create();
        std::shared_ptr<Reflector> mirror;
        PerspectiveCamera camera{50, 1, 0.1f, 100};

        // A grey plate behind the camera on kPlateLayer, which the camera looks
        // at, and a neutral mirror in front of it.
        MirrorScene() {

            scene->background = Color(0, 0, 0);

            auto plateMaterial = MeshBasicMaterial::create();
            plateMaterial->color = Color(0.5f, 0.5f, 0.5f);
            plateMaterial->side = Side::Double;
            auto plate = Mesh::create(PlaneGeometry::create(80, 80), plateMaterial);
            plate->position.z = 5;
            plate->layers.set(kPlateLayer);
            scene->add(plate);

            Reflector::Options options;
            options.color = Color(0.5f, 0.5f, 0.5f);// blendOverlay with 0.5 is the identity
            options.textureWidth = RT_WIDTH;
            options.textureHeight = RT_HEIGHT;
            mirror = Reflector::create(PlaneGeometry::create(60, 60), options);
            mirror->position.z = -5;
            scene->add(mirror);

            camera.layers.enable(kPlateLayer);
            camera.lookAt(Vector3(0, 0, -1));
        }

        AvgColor mirrorCentre(GLRenderer& renderer) {

            renderer.render(*scene, camera);
            renderer.render(*scene, camera);
            return centerPixel(renderer.readRGBPixels(), RT_WIDTH, RT_HEIGHT);
        }
    };

    bool isBlack(const AvgColor& px) { return px.r < 3 && px.g < 3 && px.b < 3; }
    bool isGrey(const AvgColor& px) { return px.r > 100 && px.g > 100 && px.b > 100; }// 0.5 linear is ~188 sRGB

}// namespace

TEST_CASE("Reflector: the mirror shows what the viewing camera can see", "[objects][layers]") {

    MirrorScene s;
    GLRenderer renderer(glCanvas());
    renderer.setClearColor(Color(0, 0, 0));

    // Without a word to the Reflector, the plate on the viewer's extra layer is in the mirror.
    const auto inherited = s.mirrorCentre(renderer);
    INFO("inherited " << inherited.r << "," << inherited.g << "," << inherited.b);
    CHECK(isGrey(inherited));

    // The reflection camera is the viewer's own: taking the layer off it empties the
    // mirror while the viewer still sees the plate directly.
    auto& reflectionCamera = s.mirror->getReflectionCamera(s.camera);
    CHECK(&reflectionCamera == &s.mirror->getReflectionCamera(s.camera));
    CHECK(&reflectionCamera != static_cast<Camera*>(&s.camera));
    reflectionCamera.layers.disable(kPlateLayer);

    const auto hidden = s.mirrorCentre(renderer);
    INFO("hidden " << hidden.r << "," << hidden.g << "," << hidden.b);
    CHECK(isBlack(hidden));

    s.camera.lookAt(Vector3(0, 0, 1));
    renderer.render(*s.scene, s.camera);
    const auto direct = centerPixel(renderer.readRGBPixels(), RT_WIDTH, RT_HEIGHT);
    INFO("direct " << direct.r << "," << direct.g << "," << direct.b);
    CHECK(isGrey(direct));
}

TEST_CASE("Reflector: a second viewing camera gets a reflection camera of its own", "[objects][layers]") {

    MirrorScene s;
    GLRenderer renderer(glCanvas());
    renderer.setClearColor(Color(0, 0, 0));

    // A viewer that does not look at the plate's layer: its mirror image has no plate,
    // and the first viewer's mirror image keeps it.
    PerspectiveCamera other(50, 1, 0.1f, 100);
    other.lookAt(Vector3(0, 0, -1));
    renderer.render(*s.scene, other);
    renderer.render(*s.scene, other);
    const auto otherSees = centerPixel(renderer.readRGBPixels(), RT_WIDTH, RT_HEIGHT);
    INFO("other viewer " << otherSees.r << "," << otherSees.g << "," << otherSees.b);
    CHECK(isBlack(otherSees));

    const auto firstSees = s.mirrorCentre(renderer);
    INFO("first viewer " << firstSees.r << "," << firstSees.g << "," << firstSees.b);
    CHECK(isGrey(firstSees));
    CHECK(&s.mirror->getReflectionCamera(other) != &s.mirror->getReflectionCamera(s.camera));
}

namespace {

    // A red 8 px screen-space sprite centred a quarter of the way in from the left.
    std::shared_ptr<Sprite> addHud(Scene& scene) {

        auto material = SpriteMaterial::create();
        material->color = Color(0xff0000);
        auto hud = Sprite::create(material);
        hud->screenSpace = true;
        hud->screenAnchor.set(0.25f, 0.5f);
        hud->scale.set(8.f, 8.f, 1.f);
        scene.add(hud);
        return hud;
    }

    bool isRedAt(const std::vector<unsigned char>& pixels, int x, int y) {

        const int i = (y * RT_WIDTH + x) * 3;
        return pixels[i] > 200 && pixels[i + 1] < 50 && pixels[i + 2] < 50;
    }

    // Where the HUD is drawn, and where the mirror would show it if it were drawn into
    // the mirror's target: the mirror facing the camera swaps left and right.
    constexpr int kHudX = RT_WIDTH / 4, kGhostX = RT_WIDTH * 3 / 4, kHudY = RT_HEIGHT / 2;

}// namespace

TEST_CASE("Reflector: a screen-space sprite is drawn on the screen and not into the mirror", "[objects][sprite]") {

    MirrorScene s;
    s.camera.layers.disable(kPlateLayer);// the mirror shows nothing but the black background
    addHud(*s.scene);

    GLRenderer renderer(glCanvas());
    renderer.setClearColor(Color(0, 0, 0));
    renderer.render(*s.scene, s.camera);

    const auto pixels = renderer.readRGBPixels();
    REQUIRE(pixels.size() == DATA_SIZE);
    CHECK(isRedAt(pixels, kHudX, kHudY));
    CHECK_FALSE(isRedAt(pixels, kGhostX, kHudY));
}

TEST_CASE("Reflector: a throw from inside the mirror's render leaves the next frame whole", "[objects][sprite]") {

    MirrorScene s;
    addHud(*s.scene);

    // The plate fails as the mirror's render draws it: only the reflection camera is not the viewer.
    auto* plate = s.scene->children.front();
    bool armed = true;
    plate->onBeforeRender = RenderCallback([&](void*, Object3D*, Camera* camera, BufferGeometry*, Material*, std::optional<GeometryGroup>) {
        if (armed && camera != &s.camera) {
            armed = false;
            throw std::runtime_error("onBeforeRender failed");
        }
    });

    GLRenderer renderer(glCanvas());
    renderer.setClearColor(Color(0, 0, 0));
    CHECK_THROWS(renderer.render(*s.scene, s.camera));
    CHECK_FALSE(armed);

    // What the mirror set aside for its render is back.
    CHECK(s.mirror->visible);
    CHECK(renderer.getRenderTarget() == nullptr);
    CHECK(renderer.shadowMap().autoUpdate);

    // The next frame is whole: the mirror shows the plate, and the HUD, which only an
    // outermost render draws, is there, so the renderer is back at the top level.
    const auto mirrorCentre = s.mirrorCentre(renderer);
    INFO("mirror " << mirrorCentre.r << "," << mirrorCentre.g << "," << mirrorCentre.b);
    CHECK(isGrey(mirrorCentre));
    CHECK(isRedAt(renderer.readRGBPixels(), kHudX, kHudY));
}

TEST_CASE("Water: a throw from inside its mirror's render puts back what it set aside", "[objects]") {

    auto scene = Scene::create();
    PerspectiveCamera camera{50, 1, 0.1f, 100};
    camera.lookAt(Vector3(0, 0, -1));

    Water::Options options;
    options.waterNormals = makeUniformTexture(128, 128, 255);
    options.textureWidth = RT_WIDTH;
    options.textureHeight = RT_HEIGHT;
    auto water = Water::create(PlaneGeometry::create(60, 60), options);
    water->position.z = -5;
    scene->add(water);

    // Behind the viewer and in the water's mirror: it fails as the mirror's render draws it.
    auto plate = Mesh::create(PlaneGeometry::create(80, 80), MeshBasicMaterial::create());
    plate->position.z = 5;
    bool armed = true;
    plate->onBeforeRender = RenderCallback([&](void*, Object3D*, Camera* viewer, BufferGeometry*, Material*, std::optional<GeometryGroup>) {
        if (armed && viewer != &camera) {
            armed = false;
            throw std::runtime_error("onBeforeRender failed");
        }
    });
    scene->add(plate);

    GLRenderer renderer(glCanvas());
    CHECK_THROWS(renderer.render(*scene, camera));
    CHECK_FALSE(armed);

    CHECK(water->visible);
    CHECK(renderer.getRenderTarget() == nullptr);
    CHECK(renderer.shadowMap().autoUpdate);
    CHECK_NOTHROW(renderer.render(*scene, camera));
}

TEST_CASE("Reflector: a clone draws a mirror of its own, with the source gone", "[objects]") {

    MirrorScene s;
    GLRenderer renderer(glCanvas());
    renderer.setClearColor(Color(0, 0, 0));
    REQUIRE(isGrey(s.mirrorCentre(renderer)));

    const auto clone = s.mirror->clone<Reflector>();
    REQUIRE(clone);
    s.scene->remove(*s.mirror);
    s.mirror = clone;// the source dies here
    s.scene->add(clone);

    // Red now, so a picture left over from the source's mirror would not pass.
    s.scene->children.front()->materialAs<MeshBasicMaterial>()->color = Color(1, 0, 0);

    const auto px = s.mirrorCentre(renderer);
    INFO("clone " << px.r << "," << px.g << "," << px.b);
    CHECK(px.r > 200);
    CHECK(px.g < 50);
    CHECK(px.b < 50);
}

TEST_CASE("Water: a clone draws the same picture, with the source gone", "[objects]") {

    auto scene = Scene::create();
    PerspectiveCamera camera{50, 1, 0.1f, 100};
    camera.lookAt(Vector3(0, 0, -1));

    Water::Options options;
    options.waterNormals = makeUniformTexture(128, 128, 255);
    options.textureWidth = RT_WIDTH;
    options.textureHeight = RT_HEIGHT;
    auto water = Water::create(PlaneGeometry::create(60, 60), options);
    water->position.z = -5;
    scene->add(water);

    // Behind the viewer, so it reaches the screen through the mirror only.
    auto plateMaterial = MeshBasicMaterial::create();
    plateMaterial->color = Color(1, 0, 0);
    plateMaterial->side = Side::Double;
    auto plate = Mesh::create(PlaneGeometry::create(80, 80), plateMaterial);
    plate->position.z = 5;
    scene->add(plate);

    GLRenderer renderer(glCanvas());
    const auto render = [&] {
        renderer.render(*scene, camera);
        renderer.render(*scene, camera);
        return renderer.readRGBPixels();
    };
    const auto expected = render();

    const auto clone = water->clone<Water>();
    REQUIRE(clone);
    scene->remove(*water);
    water.reset();
    scene->add(clone);

    CHECK(render() == expected);

    // And its mirror is live: the plate turning green shows through it.
    plateMaterial->color = Color(0, 1, 0);
    CHECK(render() != expected);
}
