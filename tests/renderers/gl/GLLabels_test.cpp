// GLRenderer::readLabels: the instance and class ids of what each pixel shows,
// on the same pixels as the picture.

#include "gl_test_helpers.hpp"

#include "threepp/cameras/LensDistortion.hpp"
#include "threepp/materials/RawShaderMaterial.hpp"
#include "threepp/objects/ParticleField.hpp"
#include "threepp/objects/Sky.hpp"
#include "threepp/objects/Sprite.hpp"

#include <algorithm>
#include <cstdint>
#include <set>

using namespace gltest;

namespace {

    Canvas& labelCanvas() {
        // No MSAA: the labels are held against the picture, and llvmpipe (CI) returns one sample of a multisampled
        // window from readRGBPixels. A row of pixels whose centre an object covers, and that sample not, is dark there.
        static Canvas c(Canvas::Parameters().size(RT_WIDTH, RT_HEIGHT).headless(true).antialiasing(0));
        return c;
    }

    // One world unit is 16 pixels; the origin is the middle.
    OrthographicCamera frontCamera() {

        OrthographicCamera camera(-2, 2, 2, -2, 0.1f, 100);
        camera.position.z = 10;
        return camera;
    }

    std::shared_ptr<Mesh> card(const std::shared_ptr<Material>& material, float x, float y, float z = 0.f, float size = 1.f) {

        auto mesh = Mesh::create(PlaneGeometry::create(size, size), material);
        mesh->position.set(x, y, z);
        return mesh;
    }

    std::shared_ptr<MeshBasicMaterial> paint(const Color& color = Color(1, 1, 1)) {

        auto material = MeshBasicMaterial::create();
        material->color = color;
        return material;
    }

    struct Label {
        std::uint32_t instance, kind;
        bool operator==(const Label&) const = default;
    };

    // At a place in the world, on the front camera's plane.
    Label at(const Renderer::LabelImage& labels, float x, float y) {

        const auto col = static_cast<std::size_t>((x + 2.f) / 4.f * static_cast<float>(labels.width));
        const auto row = static_cast<std::size_t>((2.f - y) / 4.f * static_cast<float>(labels.height));
        const auto i = row * static_cast<std::size_t>(labels.width) + col;
        return {labels.instanceIds[i], labels.classIds[i]};
    }

    // White where the left half of the texture is, nothing on the right.
    std::shared_ptr<Texture> leftHalf(unsigned char left = 255) {

        std::vector<unsigned char> texels;
        for (int y = 0; y < 8; ++y) {
            for (int x = 0; x < 8; ++x) texels.insert(texels.end(), {255, 255, 255, static_cast<unsigned char>(x < 4 ? left : 0)});
        }
        auto texture = DataTexture::create(texels, 8, 8);
        texture->format = Format::RGBA;
        texture->needsUpdate();
        return texture;
    }

}// namespace

TEST_CASE("labels say which object a pixel shows, and of what class") {

    GLRenderer renderer(labelCanvas());
    auto camera = frontCamera();

    Scene scene;
    scene.background = Color(1, 0, 0);
    auto left = card(paint(), -1, 0), right = card(paint(), 1, 0), before = card(paint(), 1.25f, 0, 1, 0.5f);
    for (const auto& mesh : {left, right, before}) scene.add(mesh);
    renderer.setObjectInstanceId(*left, 0x7FFFFFFFu);
    renderer.setObjectClassId(*left, 3);
    renderer.setObjectClassId(*before, 900);// past the last class

    Renderer::LabelImage labels;
    REQUIRE(renderer.readLabels(scene, camera, labels));
    CHECK(labels.width == RT_WIDTH);
    CHECK(labels.height == RT_HEIGHT);
    CHECK(at(labels, -1, 0) == Label{0x7FFFFFFFu, 3});
    CHECK(at(labels, 0, 0) == Label{0, 0});
    const auto own = at(labels, 0.7f, 0);
    const auto front = at(labels, 1.25f, 0);
    CHECK(own.instance != 0);
    CHECK(own.kind == 0);
    CHECK(front.instance != own.instance);
    CHECK(front.kind == 255);
    CHECK(std::set<std::uint32_t>(labels.instanceIds.begin(), labels.instanceIds.end()).size() == 4);

    // The top row is the first one.
    left->position.y = 1.5f;
    REQUIRE(renderer.readLabels(scene, camera, labels));
    CHECK(labels.instanceIds[static_cast<std::size_t>(RT_WIDTH) * 4 + 16] == 0x7FFFFFFFu);

    // An id stays with its object, whatever else is in view and in which order.
    camera.position.z = -10;
    camera.lookAt({0, 0, 0});
    for (const auto& mesh : {left, right, before}) mesh->material()->side = Side::Double;
    scene.remove(*left);
    REQUIRE(renderer.readLabels(scene, camera, labels));
    CHECK(at(labels, -0.7f, 0).instance == own.instance);
    CHECK(at(labels, -1.25f, 0).instance == own.instance);// from behind it is the nearer

    // At a size of its own.
    REQUIRE(renderer.readLabels(scene, camera, 30, 20, labels));
    CHECK(labels.width == 30);
    CHECK(labels.height == 20);
    CHECK(labels.instanceIds.size() == 600);
    CHECK(at(labels, -0.7f, 0).instance == own.instance);
    CHECK_FALSE(renderer.readLabels(scene, camera, 0, 20, labels));
}

TEST_CASE("an id of an object's own is none that was given to another") {

    GLRenderer renderer(labelCanvas());
    auto camera = frontCamera();

    Scene scene;
    scene.background = Color(0, 0, 0);
    auto floor = card(paint(), 0, 0, 0, 3.f);
    auto parts = {card(paint(), -1, 0, 1, 0.5f), card(paint(), 0, 0, 1, 0.5f), card(paint(), 1, 0, 1, 0.5f)};
    scene.add(floor);
    std::uint32_t next = 1;
    for (const auto& part : parts) {
        scene.add(part);
        renderer.setObjectInstanceId(*part, next++);
    }

    Renderer::LabelImage labels;
    REQUIRE(renderer.readLabels(scene, camera, labels));
    CHECK(at(labels, -1, 0).instance == 1);
    CHECK(at(labels, 0, 0).instance == 2);
    CHECK(at(labels, 1, 0).instance == 3);
    CHECK(at(labels, 0, 1).instance > 3);
    // The four and the background.
    CHECK(std::set<std::uint32_t>(labels.instanceIds.begin(), labels.instanceIds.end()).size() == 5);
}

TEST_CASE("labels follow the materials' own shaders") {

    GLRenderer renderer(labelCanvas());
    auto camera = frontCamera();
    Scene scene;
    Renderer::LabelImage labels;

    auto back = card(paint(), 0, 0, -2, 4);
    scene.add(back);
    renderer.setObjectInstanceId(*back, 1);
    const auto put = [&](const std::shared_ptr<Object3D>& object) {
        scene.add(object);
        renderer.setObjectInstanceId(*object, 2);
        REQUIRE(renderer.readLabels(scene, camera, labels));
    };

    SECTION("a cutout") {
        auto material = paint();
        material->map = leftHalf();
        material->alphaTest = 0.5f;
        put(card(material, 0, 0, 0, 2));
        CHECK(at(labels, -0.5f, 0).instance == 2);
        CHECK(at(labels, 0.5f, 0).instance == 1);
    }
    SECTION("a blended card: where its texture covers it, however thin its glass") {
        auto material = paint();
        material->map = leftHalf();
        material->transparent = true;
        material->opacity = 0.1f;
        put(card(material, 0, 0, 0, 2));
        CHECK(at(labels, -0.5f, 0).instance == 2);
        CHECK(at(labels, 0.5f, 0).instance == 1);
        material->map = leftHalf(100);// less than half
        material->needsUpdate();
        REQUIRE(renderer.readLabels(scene, camera, labels));
        CHECK(at(labels, -0.5f, 0).instance == 1);
    }
    SECTION("a decal leaves its surface's") {
        auto material = paint();
        material->transparent = true;
        material->depthWrite = false;
        material->polygonOffset = true;
        put(card(material, 0, 0, 0, 2));
        CHECK(at(labels, 0, 0).instance == 1);
    }
    SECTION("instances") {
        auto mesh = InstancedMesh::create(PlaneGeometry::create(0.5f, 0.5f), paint(), 2);
        mesh->setMatrixAt(0, Matrix4().setPosition(-1, 0, 0));
        mesh->setMatrixAt(1, Matrix4().setPosition(1, 0, 0));
        put(mesh);
        CHECK(at(labels, -1, 0).instance == 2);
        CHECK(at(labels, 1, 0).instance == 2);
        CHECK(at(labels, 0, 0).instance == 1);
    }
    SECTION("a shader that moves its vertices and cuts itself") {
        auto material = ShaderMaterial::create();
        material->vertexShader = R"(
            varying vec2 vAt;
            void main() {
                vAt = position.xy;
                gl_Position = projectionMatrix * modelViewMatrix * vec4(position + vec3(1.0, 0.0, 0.0), 1.0);
            })";
        material->fragmentShader = R"(
            varying vec2 vAt;
            void main() {
                if (vAt.y > 0.0) discard;
                gl_FragColor = vec4(0.2, 0.4, 0.6, 1.0);
            })";
        put(card(material, 0, 0));
        CHECK(at(labels, 1, -0.25f).instance == 2);
        CHECK(at(labels, 1, 0.25f).instance == 1);
        CHECK(at(labels, -0.25f, -0.25f).instance == 1);
    }
    SECTION("a raw shader, by its bare geometry") {
        auto material = RawShaderMaterial::create();
        material->vertexShader = "#version 330 core\nin vec3 position;\nvoid main() { gl_Position = vec4(position, 1.0); }";
        material->fragmentShader = "#version 330 core\nout vec4 colour;\nvoid main() { colour = vec4(1.0); }";
        put(card(material, -1, 0));
        CHECK(at(labels, -1, 0).instance == 2);
        CHECK(at(labels, 1, 0).instance == 1);
    }
    SECTION("a clipping plane") {
        renderer.clippingPlanes.emplace_back(Vector3(-1, 0, 0), 0.f);// keeps x < 0
        put(card(paint(), 0, 0, 0, 2));
        CHECK(at(labels, -0.5f, 0).instance == 2);
        CHECK(at(labels, 0.5f, 0).instance == 0);
    }
    SECTION("no label: hidden, a sprite, particles, a sky") {
        auto hidden = card(paint(), 0, 0);
        hidden->visible = false;
        put(hidden);
        auto sprite = Sprite::create(SpriteMaterial::create());
        put(sprite);
        ParticleField::Config config;
        config.capacity = 1;
        config.ownership = ParticleField::Ownership::Renderer;
        auto field = ParticleField::create(config);
        field->setBillboardRepr(Color(1, 1, 1), Color(1, 1, 1));
        put(field);
        auto sky = Sky::create();
        sky->scale.setScalar(50);
        put(sky);
        CHECK(std::ranges::all_of(labels.instanceIds, [](auto id) { return id == 1; }));
    }
}

TEST_CASE("reading labels leaves the picture and the renderer as they were") {

    GLRenderer renderer(labelCanvas());
    renderer.shadowMap().enabled = true;
    auto camera = frontCamera();

    Scene scene;
    scene.background = Color(0.1f, 0.2f, 0.3f);
    auto sun = DirectionalLight::create();
    sun->position.set(1, 1, 3);
    sun->castShadow = true;
    scene.add(sun);
    auto lit = MeshStandardMaterial::create();
    lit->color = Color(0.8f, 0.3f, 0.1f);
    auto ball = Mesh::create(SphereGeometry::create(0.7f), lit);
    ball->castShadow = true;
    scene.add(ball);
    scene.add(card(MeshStandardMaterial::create(), 0, 0, -1, 4));

    renderer.render(scene, camera);
    const auto picture = renderer.readRGBPixels();
    const auto calls = renderer.info().render.calls;

    Renderer::LabelImage labels;
    REQUIRE(renderer.readLabels(scene, camera, labels));
    CHECK(renderer.getRenderTarget() == nullptr);
    CHECK(renderer.readRGBPixels() == picture);
    CHECK(renderer.info().render.calls == calls);
    renderer.render(scene, camera);
    CHECK(renderer.readRGBPixels() == picture);

    // What changed between the two is in the next of either.
    ball->geometry()->getAttribute<float>("position")->needsUpdate();
    ball->geometry()->scale(0.2f, 0.2f, 0.2f);
    const auto own = at(labels, 0.6f, 0).instance;
    REQUIRE(renderer.readLabels(scene, camera, labels));
    CHECK(at(labels, 0, 0).instance == own);
    CHECK(at(labels, 0.6f, 0).instance != own);
}

TEST_CASE("labels go through the lens with the picture") {

    GLRenderer renderer(labelCanvas());
    PerspectiveCamera camera(60, 1, 0.1f, 100);
    camera.position.z = 3;

    Scene scene;
    scene.background = Color(0, 0, 0);
    for (int i = 0; i < 4; ++i) scene.add(card(paint(), i & 1 ? 1.1f : -1.1f, i & 2 ? 1.1f : -1.1f, 0, 0.8f));

    LensDistortion lens;
    SECTION("none") {}
    SECTION("barrel, with overscan") {
        lens.model = LensModel::BrownConrady;
        lens.k1 = -0.3f;
        renderer.setLensOverscan(1.2f);
    }
    SECTION("fisheye") {
        lens.model = LensModel::Fisheye;
        lens.k1 = 0.05f;
    }
    renderer.setLensDistortion(lens);
    renderer.render(scene, camera);
    const auto picture = renderer.readRGBPixels();
    Renderer::LabelImage labels;
    REQUIRE(renderer.readLabels(scene, camera, labels));

    int covered = 0, wrong = 0;
    for (int row = 0; row < RT_HEIGHT; ++row) {
        for (int col = 0; col < RT_WIDTH; ++col) {
            const int bright = picture[(static_cast<std::size_t>(RT_HEIGHT - 1 - row) * RT_WIDTH + col) * 3];
            const bool labelled = labels.instanceIds[static_cast<std::size_t>(row) * RT_WIDTH + col] != 0;
            covered += labelled;
            // The lens blends the edges in the picture, and either is right there.
            wrong += (bright > 250 && !labelled) || (bright < 5 && labelled);
        }
    }
    CHECK(covered > 300);
    CHECK(wrong == 0);
}
