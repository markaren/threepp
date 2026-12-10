// Wind on GLRenderer: InstancedMesh::sway with Scene::wind, and GrassMesh, in
// the picture and in the shadows. What is drawn is measured against the CPU
// reference of the motion Vulkan shares (threepp/objects/SwayMotion.hpp).

#include "gl_test_helpers.hpp"

#include "threepp/objects/GrassMesh.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/SwayMotion.hpp"

#include <catch2/catch_approx.hpp>

#include <array>
#include <cmath>

using namespace gltest;

namespace {

    constexpr float kRod = 2.f;// the casters' height, m

    InstanceSway rodSway() {

        InstanceSway s;
        s.lean = 0.6f;
        s.flutter = 0.05f;
        return s;
    }

    SceneWind windToward(float x) {

        SceneWind wind;
        wind.toward.set(x, 0.f);
        wind.strength = 1.f;
        wind.time = 7.f;
        return wind;
    }

    // The x shear (m per m of height) of rodSway's instance with its foot at
    // `inMesh` in the mesh's frame and `inWorld` in the world.
    float expectedShear(const SceneWind& wind, const Vector3& inMesh, const Vector3& inWorld) {

        float waves[4][4], own[4];
        sway::waves(wind, waves);
        sway::ownOf(rodSway(), inMesh, own);
        return sway::shearAt(sway::instantAt(wind), waves, inWorld.x, inWorld.z, own)[0];
    }

    std::shared_ptr<BufferGeometry> rodGeometry() {

        auto geometry = BoxGeometry::create(0.25f, kRod, 0.25f);
        geometry->translate(0, kRod / 2, 0);// the foot at the origin
        return geometry;
    }

    // A strip standing on the origin, with the height fraction GrassMesh bends by.
    std::shared_ptr<GrassMesh> grassStrip(const std::shared_ptr<Material>& material) {

        auto geometry = PlaneGeometry::create(0.25f, kRod, 1, 16);
        geometry->translate(0, kRod / 2, 0);
        const auto position = geometry->getAttribute<float>("position");
        std::vector<float> heights;
        for (int i = 0; i < position->count(); ++i) heights.push_back(position->getY(i) / kRod);
        geometry->setAttribute("heightFrac", FloatBufferAttribute::create(std::move(heights), 1));

        auto grass = GrassMesh::create(geometry, material);
        grass->params.windStrength = 0.6f;
        grass->params.windDir.set(1.f, 0.f);
        grass->params.time = 1.25f;
        return grass;
    }

    // grass_wind.comp at the top of the strip's middle, height fraction hf.
    float expectedBend(const GrassMesh& grass, float hf) {

        const float phase = grass.params.time * 1.6f;
        const float gust = std::sin(phase) * 0.6f + std::sin(phase * 2.3f + 1.7f) * 0.25f;
        return gust * grass.params.windStrength * hf * hf;
    }

    // Seen from the front, 4 m wide: 16 pixels a metre, y from -0.5 up.
    struct Front {

        OrthographicCamera camera{-2, 2, 3.5f, -0.5f, 0.1f, 100};

        Front() { camera.position.set(0, 0, 10); }

        // Mean world x of the lit pixels with world y in [low, high).
        static double centreX(const std::vector<unsigned char>& pixels, double low, double high) {

            double sum = 0;
            int count = 0;
            for (int row = 0; row < RT_HEIGHT; ++row) {
                const double y = -0.5 + (row + 0.5) * 4.0 / RT_HEIGHT;// rows run bottom up
                if (y < low || y >= high) continue;
                for (int column = 0; column < RT_WIDTH; ++column) {
                    if (pixels[(static_cast<size_t>(row) * RT_WIDTH + column) * 3] > 128) {
                        sum += -2.0 + (column + 0.5) * 4.0 / RT_WIDTH;
                        ++count;
                    }
                }
            }
            REQUIRE(count > 0);
            return sum / count;
        }
    };

    constexpr double kPixel = 4.0 / RT_WIDTH;

}// namespace

TEST_CASE("instances sway with the scene's wind on GL, as the shared motion says") {

    GLRenderer renderer(glCanvas());
    Front view;
    auto scene = Scene::create();
    auto mesh = InstancedMesh::create(rodGeometry(), MeshBasicMaterial::create(), 1);
    // The foot at -1 in the mesh's frame and -0.5 in the world: each is read.
    Matrix4 matrix;
    matrix.setPosition(-1, 0, 0);
    mesh->setMatrixAt(0, matrix);
    mesh->position.x = 0.5f;
    mesh->sway = rodSway();
    scene->add(mesh);

    const auto frame = [&] {
        renderer.render(*scene, view.camera);
        return renderer.readRGBPixels();
    };

    const auto calm = frame();
    scene->wind = windToward(1.f);
    const auto blown = frame();

    const double shear = expectedShear(scene->wind, {-1, 0, 0}, {-0.5f, 0, 0});
    REQUIRE(std::abs(shear) > 0.1);
    const auto moved = [&](double low, double high) {
        return Front::centreX(blown, low, high) - Front::centreX(calm, low, high);
    };
    CHECK(moved(1.75, 2.0) == Catch::Approx(shear * 1.875).margin(kPixel));
    CHECK(moved(0.0, 0.25) == Catch::Approx(shear * 0.125).margin(kPixel));

    // A sway taken away leaves the plant standing, wind or no wind.
    mesh->sway.reset();
    CHECK(frame() == calm);
}

TEST_CASE("a GrassMesh bends with its wind on GL") {

    GLRenderer renderer(glCanvas());
    Front view;
    auto scene = Scene::create();
    auto material = MeshBasicMaterial::create();
    material->side = Side::Double;
    auto grass = grassStrip(material);
    scene->add(grass);

    const auto frame = [&] {
        renderer.render(*scene, view.camera);
        return renderer.readRGBPixels();
    };

    const auto blown = frame();
    const float strength = grass->params.windStrength;
    grass->params.windStrength = 0.f;
    const auto calm = frame();

    grass->params.windStrength = strength;
    const double top = expectedBend(*grass, 0.9375f);
    REQUIRE(top > 0.15);
    CHECK(Front::centreX(blown, 1.75, 2.0) - Front::centreX(calm, 1.75, 2.0) == Catch::Approx(top).margin(kPixel));
    CHECK(Front::centreX(blown, 0.0, 0.25) - Front::centreX(calm, 0.0, 0.25) == Catch::Approx(0.0).margin(kPixel));
}

TEST_CASE("shadows move with the wind on GL") {

    GLRenderer renderer(glCanvas());
    renderer.shadowMap().enabled = true;

    // Looking straight down; the sun at 45 degrees from +x lays a point h up
    // h metres toward -x. The casters themselves are not drawn.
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

    // World x of the shadow's far end: the leftmost dark pixel.
    const auto tip = [&] {
        renderer.render(*scene, camera);
        const auto pixels = renderer.readRGBPixels();
        int leftmost = RT_WIDTH;
        for (int row = 0; row < RT_HEIGHT; ++row) {
            for (int column = 0; column < leftmost; ++column) {
                if (pixels[(static_cast<size_t>(row) * RT_WIDTH + column) * 3] < 40) leftmost = column;
            }
        }
        REQUIRE(leftmost < RT_WIDTH);
        return -3.0 + leftmost * 4.0 / RT_WIDTH;
    };

    SECTION("of swaying instances") {
        auto mesh = InstancedMesh::create(rodGeometry(), unseen, 1);
        mesh->sway = rodSway();
        mesh->castShadow = true;
        scene->add(mesh);

        const double calm = tip();
        scene->wind = windToward(-1.f);
        const double shear = expectedShear(scene->wind, {}, {});
        REQUIRE(shear < -0.1);
        // The tip's far corner moves by the shear at the top.
        CHECK(tip() - calm == Catch::Approx(shear * kRod).margin(2 * kPixel));
    }

    SECTION("of a GrassMesh") {
        auto grass = grassStrip(unseen);
        grass->geometry()->rotateY(math::PI / 2);// broadside to the sun
        grass->params.windDir.set(-1.f, 0.f);
        grass->castShadow = true;
        scene->add(grass);

        const float strength = grass->params.windStrength;
        grass->params.windStrength = 0.f;
        const double calm = tip();
        grass->params.windStrength = strength;
        CHECK(tip() - calm == Catch::Approx(-expectedBend(*grass, 1.f)).margin(2 * kPixel));
    }
}

TEST_CASE("each instance's own wind follows its matrix") {

    auto mesh = InstancedMesh::create(rodGeometry(), MeshBasicMaterial::create(), 4);
    CHECK(mesh->updateSwayDraws() == nullptr);
    mesh->sway = rodSway();

    const auto own = [&](size_t row) {
        const auto& all = mesh->updateSwayDraws()->array();
        return std::array<float, 4>{all[row * 4], all[row * 4 + 1], all[row * 4 + 2], all[row * 4 + 3]};
    };
    const auto at = [](float x, float z) {
        std::array<float, 4> drawn{};
        float values[4];
        sway::ownOf(rodSway(), {x, 0, z}, values);
        std::copy_n(values, 4, drawn.begin());
        return drawn;
    };

    CHECK(own(2) == at(0, 0));

    Matrix4 matrix;
    matrix.setPosition(3, 0, 1);
    mesh->setMatrixAt(2, matrix);
    mesh->instanceMatrix()->needsUpdate();
    CHECK(own(2) == at(3, 1));

    // An edit of named rows redraws and uploads those alone.
    matrix.setPosition(-4, 0, 2);
    mesh->setMatrices(1, 1, matrix.elements.data());
    CHECK(own(1) == at(-4, 2));
    CHECK(mesh->swayDraws()->updateRange.offset == 4);
    CHECK(mesh->swayDraws()->updateRange.count == 4);
}
