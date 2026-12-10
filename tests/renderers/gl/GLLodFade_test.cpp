// GLRenderer's LOD fade (Mesh::setFade, InstancedMesh::setFadeAt): a fixed
// screen-door that a crossfading pair splits between them, and shadows cast
// whole by one side of the pair, as on Vulkan.

#include "gl_test_helpers.hpp"

#include "threepp/objects/InstancedMesh.hpp"

#include <catch2/catch_approx.hpp>

#include <array>

using namespace gltest;

namespace {

    // Which pixels of a black view are lit.
    std::vector<bool> lit(GLRenderer& renderer, Scene& scene, Camera& camera) {

        renderer.render(scene, camera);
        const auto pixels = renderer.readRGBPixels();
        std::vector<bool> out(PIXEL_COUNT);
        for (int i = 0; i < PIXEL_COUNT; ++i) out[i] = pixels[static_cast<size_t>(i) * 3] > 128;
        return out;
    }

    // The share of the lit pixels in the columns [from, to).
    double share(const std::vector<bool>& pixels, int from = 0, int to = RT_WIDTH) {

        int count = 0;
        for (int row = 0; row < RT_HEIGHT; ++row) {
            for (int column = from; column < to; ++column) count += pixels[static_cast<size_t>(row) * RT_WIDTH + column];
        }
        return static_cast<double>(count) / (RT_HEIGHT * (to - from));
    }

    struct View {

        std::shared_ptr<Scene> scene = Scene::create();
        OrthographicCamera camera{-1, 1, 1, -1, 0.1f, 10};

        View() {

            scene->background = Color(0, 0, 0);
            camera.position.z = 1;
        }
    };

}// namespace

TEST_CASE("a crossfading pair splits the pixels on GL") {

    GLRenderer renderer(glCanvas());
    View view;
    auto quad = Mesh::create(PlaneGeometry::create(2, 2), MeshBasicMaterial::create());
    view.scene->add(quad);

    for (const float fade : {0.f, 0.25f, 0.5f, 0.8f, 1.f}) {
        INFO("fade " << fade);
        quad->setFade(fade);
        const auto plain = lit(renderer, *view.scene, view.camera);
        quad->setFade(1.f - fade, true);
        const auto complement = lit(renderer, *view.scene, view.camera);

        CHECK(share(plain) == Catch::Approx(fade).margin(0.02));
        int notOnce = 0;
        for (int i = 0; i < PIXEL_COUNT; ++i) notOnce += plain[i] == complement[i];
        CHECK(notOnce == 0);
    }
}

TEST_CASE("each instance fades by its own on GL") {

    GLRenderer renderer(glCanvas());
    View view;
    auto mesh = InstancedMesh::create(PlaneGeometry::create(0.5f, 2), MeshBasicMaterial::create(), 4);
    for (int i = 0; i < 4; ++i) {
        Matrix4 matrix;
        matrix.setPosition(-0.75f + 0.5f * static_cast<float>(i), 0, 0);
        mesh->setMatrixAt(i, matrix);
    }
    view.scene->add(mesh);
    const int column = RT_WIDTH / 4;
    const auto shares = [&] {
        const auto pixels = lit(renderer, *view.scene, view.camera);
        return std::array<double, 4>{share(pixels, 0, column), share(pixels, column, 2 * column),
                                     share(pixels, 2 * column, 3 * column), share(pixels, 3 * column, 4 * column)};
    };

    const auto whole = shares();
    CHECK(whole == std::array<double, 4>{1, 1, 1, 1});

    // The mesh's own fade holds for every instance until one is given.
    mesh->setFade(0.25f);
    for (const double s : shares()) CHECK(s == Catch::Approx(0.25).margin(0.04));

    mesh->setFadeAt(0, 0.f);
    const auto first = shares();
    CHECK(first[0] == 0);
    CHECK(first[1] == 1);

    const std::array<float, 4> fades{0.f, 0.5f, 1.f, 0.75f};
    const std::array<bool, 4> complement{false, false, false, true};
    mesh->setFades(0, 4, fades.data(), complement.data());
    const auto each = shares();
    CHECK(each[0] == 0);
    CHECK(each[1] == Catch::Approx(0.5).margin(0.04));
    CHECK(each[2] == 1);
    CHECK(each[3] == Catch::Approx(0.75).margin(0.04));
}

TEST_CASE("one side of a pair casts a whole shadow on GL") {

    GLRenderer renderer(glCanvas());
    renderer.shadowMap().enabled = true;

    // Straight down on the ground; the sun at 45 degrees from +x throws the
    // plate a metre up to the ground a metre toward -x. The plate is not drawn.
    OrthographicCamera camera{-2, 2, 2, -2, 0.1f, 100};
    camera.position.set(-1, 10, 0);
    camera.up.set(0, 0, -1);
    camera.lookAt(-1, 0, 0);

    auto scene = Scene::create();
    auto sun = DirectionalLight::create(Color(1, 1, 1), 2.f);
    sun->position.set(5, 5, 0);
    sun->castShadow = true;
    scene->add(sun);
    auto ground = Mesh::create(PlaneGeometry::create(20, 20), MeshLambertMaterial::create());
    ground->rotation.x = -math::PI / 2;
    ground->receiveShadow = true;
    scene->add(ground);

    auto unseen = MeshBasicMaterial::create();
    unseen->colorWrite = false;
    unseen->depthWrite = false;
    unseen->side = Side::Double;
    auto plate = PlaneGeometry::create(1, 1);
    plate->rotateX(-math::PI / 2);
    plate->translate(0, 1, 0);

    const auto shadowed = [&] {
        renderer.render(*scene, camera);
        const auto pixels = renderer.readRGBPixels();
        int dark = 0;
        for (int i = 0; i < PIXEL_COUNT; ++i) dark += pixels[static_cast<size_t>(i) * 3] < 40;
        return dark;
    };

    const auto check = [&](Mesh& caster, const std::function<void(float, bool)>& fade) {
        fade(1.f, false);
        const int whole = shadowed();
        REQUIRE(whole > 100);
        fade(0.6f, false);
        CHECK(shadowed() == whole);
        fade(0.4f, false);
        CHECK(shadowed() == 0);
        fade(0.6f, true);
        CHECK(shadowed() == whole);
        fade(0.4f, true);
        CHECK(shadowed() == 0);
    };

    SECTION("of a mesh") {
        auto mesh = Mesh::create(plate, unseen);
        mesh->castShadow = true;
        scene->add(mesh);
        check(*mesh, [&](float f, bool complement) { mesh->setFade(f, complement); });
    }

    SECTION("of an instance") {
        auto mesh = InstancedMesh::create(plate, unseen, 1);
        mesh->castShadow = true;
        scene->add(mesh);
        check(*mesh, [&](float f, bool complement) { mesh->setFadeAt(0, f, complement); });
    }
}
