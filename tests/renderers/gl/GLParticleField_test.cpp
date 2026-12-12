// GLRenderer draws the sprites of a ParticleField with a device emitter
// (gl/GLParticleField): each slot where the closed form of EmitterParams puts
// it at the field's own time.

#include "gl_test_helpers.hpp"

#include "threepp/objects/ParticleField.hpp"

#include <cmath>
#include <cstdint>
#include <optional>

using namespace gltest;

namespace {

    // The emitter's hash (particle_hash.glsl, particle_emit.comp): the slot's
    // own number in [0,1) for a stream.
    float rnd01(std::uint32_t slot, std::uint32_t stream, std::uint32_t seed) {

        std::uint32_t x = slot * 0x9e3779b9u + stream * 0x85ebca6bu + seed;
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return static_cast<float>(x >> 8) / 16777216.f;
    }

    // Round, steady, white sprites, born at the field's origin.
    std::shared_ptr<ParticleField> emitter(std::uint32_t count, float radius, ParticleField::EmitterParams params) {

        ParticleField::Config config;
        config.capacity = count;
        config.ownership = ParticleField::Ownership::Renderer;
        config.wSemantic = ParticleField::WSemantic::Radius;
        auto field = ParticleField::create(config);
        field->setBillboardRepr(Color(1, 1, 1), Color(1, 1, 1));
        auto& look = field->billboardRepr();
        look.fadePower = 0.f;
        look.brightJitter = 0.f;
        look.sizeTaper = 0.f;
        params.size = radius;
        params.spawnHalfExtent.set(0, 0, 0);
        field->setEmitter(params);
        return field;
    }

    struct Centre {
        double x, y;
    };

    // The middle of the light in the picture, in pixels from the lower left.
    std::optional<Centre> centreOfLight(const std::vector<unsigned char>& pixels) {

        double sum = 0, x = 0, y = 0;
        for (int row = 0; row < RT_HEIGHT; ++row) {
            for (int col = 0; col < RT_WIDTH; ++col) {
                const double v = pixels[(static_cast<size_t>(row) * RT_WIDTH + col) * 3];
                sum += v;
                x += v * (col + 0.5);
                y += v * (row + 0.5);
            }
        }
        if (sum <= 0) return std::nullopt;
        return Centre{x / sum, y / sum};
    }

    // One world unit is 16 pixels; the origin is the middle.
    OrthographicCamera frontCamera() {

        OrthographicCamera camera(-2, 2, 2, -2, 0.1f, 100);
        camera.position.z = 10;
        return camera;
    }

    ParticleField::EmitterParams still() {

        ParticleField::EmitterParams params;
        params.velocity.set(0, 0, 0);
        params.lifetime = 1000.f;
        return params;
    }

    int centrePixel(const std::vector<unsigned char>& pixels) {

        return pixels[(static_cast<size_t>(RT_HEIGHT / 2) * RT_WIDTH + RT_WIDTH / 2) * 3];
    }

}// namespace

TEST_CASE("GL draws an emitter's particle where its closed form puts it") {

    GLRenderer renderer(glCanvas());
    auto camera = frontCamera();

    ParticleField::EmitterParams params;
    params.velocity.set(0.5f, 0.f, 0.f);
    params.wind.set(0.f, 0.f, 0.f);
    params.accel.set(0.f, 0.2f, 0.f);
    params.lifetime = 3.f;
    params.dutyCycle = 0.8f;
    // A seed past the signed range reaches the shader whole.
    params.seed = 4000000007u;
    auto field = emitter(1, 0.12f, params);
    // The field's own place: its particles move with it.
    field->position.set(-0.5f, -0.25f, 0.f);

    Scene scene;
    scene.add(field);

    const float birth = rnd01(0, 0, params.seed);
    int alive = 0, dead = 0;
    for (int i = 0; i < 12; ++i) {
        const float t = 0.31f * static_cast<float>(i);
        field->setEmitterTime(t, 1.f / 60.f);
        renderer.render(scene, camera);
        const auto seen = centreOfLight(renderer.readRGBPixels());

        const float u = t / params.lifetime + birth;
        const float age = (u - std::floor(u)) * params.lifetime;
        INFO("t = " << t << ", age = " << age);
        if (age >= params.lifetime * params.dutyCycle) {
            ++dead;
            CHECK_FALSE(seen.has_value());
            continue;
        }
        ++alive;
        REQUIRE(seen.has_value());
        const double x = -0.5 + 0.5 * age;
        const double y = -0.25 + 0.5 * 0.2 * age * age;
        CHECK(std::abs(seen->x - (32 + 16 * x)) < 0.6);
        CHECK(std::abs(seen->y - (32 + 16 * y)) < 0.6);
    }
    CHECK(alive > 0);
    CHECK(dead > 0);
}

TEST_CASE("a particle streaks along its way on GL") {

    GLRenderer renderer(glCanvas());
    auto camera = frontCamera();

    auto params = still();
    // Hardly any way in the life, but a fast one over the frame.
    params.velocity.set(0.f, 2.f, 0.f);
    params.lifetime = 0.5f;
    auto field = emitter(1, 0.1f, params);
    field->position.y = -0.5f;

    Scene scene;
    scene.add(field);

    const auto extent = [&] {
        renderer.render(scene, camera);
        const auto pixels = renderer.readRGBPixels();
        int x0 = RT_WIDTH, x1 = -1, y0 = RT_HEIGHT, y1 = -1;
        for (int row = 0; row < RT_HEIGHT; ++row) {
            for (int col = 0; col < RT_WIDTH; ++col) {
                if (pixels[(static_cast<size_t>(row) * RT_WIDTH + col) * 3] < 8) continue;
                x0 = std::min(x0, col), x1 = std::max(x1, col);
                y0 = std::min(y0, row), y1 = std::max(y1, row);
            }
        }
        return std::pair{x1 - x0 + 1, y1 - y0 + 1};
    };

    // Half way through the life, whatever the birth phase is.
    const float birth = rnd01(0, 0, params.seed);
    field->setEmitterTime((1.5f - birth) * params.lifetime, 1.f / 60.f);
    const auto [roundWidth, roundHeight] = extent();
    CHECK(std::abs(roundWidth - roundHeight) <= 1);

    field->billboardRepr().stretchSeconds = 0.2f;
    const auto [width, height] = extent();
    CHECK(width <= roundWidth);
    CHECK(height > 3 * width);
}

TEST_CASE("sprites of a ParticleField keep to the depth of the scene on GL") {

    GLRenderer renderer(glCanvas());
    auto camera = frontCamera();

    auto field = emitter(1, 0.5f, still());
    Scene scene;
    scene.add(field);
    auto wall = Mesh::create(PlaneGeometry::create(4, 4), MeshBasicMaterial::create({{"color", Color::black}}));
    scene.add(wall);

    wall->position.z = -1;
    renderer.render(scene, camera);
    CHECK(centrePixel(renderer.readRGBPixels()) > 200);

    wall->position.z = 1;
    renderer.render(scene, camera);
    CHECK(countNonBlack(renderer.readRGBPixels()) == 0);

    // Glass drawn behind them does not cover them, though its middle is the nearer.
    wall->position.z = -1;
    wall->material()->transparent = true;
    auto near = Mesh::create(BoxGeometry::create(0.1f, 0.1f, 1), wall->material());
    near->position.set(1.8f, 1.8f, 5);
    scene.add(near);
    renderer.render(scene, camera);
    CHECK(centrePixel(renderer.readRGBPixels()) > 200);
}

TEST_CASE("additive sprites add and alpha-over sprites cover on GL") {

    GLRenderer renderer(glCanvas());
    auto camera = frontCamera();

    auto field = emitter(1, 1.f, still());
    Scene scene;
    scene.background = Color(0.2f, 0.2f, 0.2f);
    scene.add(field);
    auto& look = field->billboardRepr();

    const auto middle = [&] {
        renderer.render(scene, camera);
        return centrePixel(renderer.readRGBPixels());
    };

    field->visible = false;
    const int bare = middle();
    field->visible = true;

    look.intensity = 0.05f;
    CHECK(middle() > bare);
    look.intensity = 0.f;
    CHECK(middle() == bare);

    look.alphaOver = true;
    CHECK(middle() < 5);
    look.opacity = 0.5f;
    const int half = middle();
    CHECK(half > 5);
    CHECK(half < bare);

    // Lit by nothing but its floor, then by a sun as well.
    look.opacity = 1.f;
    look.intensity = 0.2f;
    look.lit = true;
    look.litAmbient = 0.1f;
    const int shade = middle();
    CHECK(shade > 5);
    scene.add(DirectionalLight::create(Color(1, 1, 1), 2.f));
    CHECK(middle() > shade + 20);
}

TEST_CASE("a scene's ambient light reaches GL's lit sprites as radiance") {

    GLRenderer renderer(glCanvas());
    auto camera = frontCamera();
    auto field = emitter(1, 1.f, still());
    field->setEmitterTime(1.f, 0.f);
    auto& look = field->billboardRepr();
    look.alphaOver = true;
    look.lit = true;
    Scene scene;
    scene.add(field);

    const auto middle = [&] {
        renderer.render(scene, camera);
        return centrePixel(renderer.readRGBPixels());
    };

    // An AmbientLight's colour times its intensity is irradiance, pi times the
    // radiance; a HemisphereLight's is the mean of its two.
    look.litAmbient = 0.9f / math::PI;
    const int floor = middle();
    CHECK(floor > 100);
    look.litAmbient = 0.f;
    auto ambient = AmbientLight::create(Color(1, 1, 1), 0.9f);
    scene.add(ambient);
    CHECK(std::abs(middle() - floor) <= 1);
    scene.remove(*ambient);
    scene.add(HemisphereLight::create(Color(1.2f, 1.2f, 1.2f), Color(0.6f, 0.6f, 0.6f), 1.f));
    CHECK(std::abs(middle() - floor) <= 1);
}

TEST_CASE("GL leaves alone what it does not draw of a ParticleField") {

    GLRenderer renderer(glCanvas());
    auto camera = frontCamera();
    Scene scene;

    SECTION("a host field") {
        auto field = ParticleField::create({1});
        field->setBillboardRepr(Color(1, 1, 1), Color(1, 1, 1));
        const ParticlePos particle{0, 0, 0, 1};
        field->submit(&particle, 1);
        scene.add(field);
    }
    SECTION("an emitter without sprites") {
        auto field = emitter(1, 1.f, still());
        field->billboardRepr().enabled = false;
        scene.add(field);
    }
    SECTION("a parked emitter") {
        auto field = emitter(1, 1.f, still());
        field->setLiveCount(0);
        scene.add(field);
    }
    SECTION("sprites under an override material") {
        scene.add(emitter(1, 1.f, still()));
        scene.overrideMaterial = MeshNormalMaterial::create();
    }

    renderer.render(scene, camera);
    CHECK(countNonBlack(renderer.readRGBPixels()) == 0);
}
