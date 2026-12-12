// GLRenderer marches the density of a ParticleField whose positions the CPU
// submits (gl/GLParticleVolumes): what a medium takes from the light behind it
// and what it sends itself, against the closed forms.

#include "gl_test_helpers.hpp"

#include "threepp/objects/ParticleField.hpp"

#include <cmath>
#include <memory>
#include <vector>

using namespace gltest;

namespace {

    constexpr int voxels = 16;

    // A box of even extinction, two units wide: a particle at every voxel's middle.
    struct Box {

        std::shared_ptr<ParticleField> field;
        std::vector<ParticlePos> particles;

        explicit Box(float sigma, const Color& albedo = Color(0, 0, 0)) {

            for (int z = 0; z < voxels; ++z) {
                for (int y = 0; y < voxels; ++y) {
                    for (int x = 0; x < voxels; ++x) {
                        const auto at = [](int i) { return (static_cast<float>(i) + 0.5f) * 2.f / voxels - 1.f; };
                        particles.push_back({at(x), at(y), at(z), 1.f});
                    }
                }
            }
            ParticleField::Config config;
            config.capacity = static_cast<std::uint32_t>(particles.size());
            field = ParticleField::create(config);
            field->setDensityRepr({0, 0, 0}, {1, 1, 1}, sigma, voxels);
            field->densityRepr().albedo = albedo;
            submit();
        }

        void submit() const { field->submit(particles.data(), static_cast<std::uint32_t>(particles.size())); }
    };

    // Optical depth of the box along a ray through its middle, from `from` to
    // its far face, per unit of extinction: the grid's blur lets a quarter of
    // the outer voxel out, and the faces fade over 4.5 % of the box.
    double depthAcross(double from = -1.0) {

        double sum = 0;
        constexpr int n = 20000;
        const double dx = (1.0 - from) / n;
        for (int i = 0; i < n; ++i) {
            const double at = (from + (i + 0.5) * dx + 1.0) * 0.5;
            const auto smooth = [](double t) { t = std::clamp(t, 0.0, 1.0); return t * t * (3 - 2 * t); };
            const double feather = smooth(at / 0.045) * smooth((1 - at) / 0.045);
            const double g = std::clamp(at * voxels - 0.5, 0.0, voxels - 1.0);
            const double edge = std::min(g, voxels - 1.0 - g);
            sum += feather * (edge < 1 ? 0.75 + 0.25 * edge : 1.0) * dx;
        }
        return sum;
    }

    // One world unit is 16 pixels; the origin is the middle.
    OrthographicCamera frontCamera() {

        OrthographicCamera camera(-2, 2, 2, -2, 0.1f, 100);
        camera.position.z = 10;
        return camera;
    }

    std::shared_ptr<Mesh> wall(const Color& color, float z, float size = 10.f) {

        auto material = MeshBasicMaterial::create();
        material->color = color;
        auto mesh = Mesh::create(PlaneGeometry::create(size, size), material);
        mesh->position.z = z;
        return mesh;
    }

    // The light in a pixel of a linear render, to 1/255; x and y from the lower left.
    Vector3 lightAt(GLRenderer& renderer, Scene& scene, Camera& camera, int x = RT_WIDTH / 2, int y = RT_HEIGHT / 2) {

        auto target = RenderTarget::create(RT_WIDTH, RT_HEIGHT, RenderTarget::Options());
        renderer.setRenderTarget(target.get());
        renderer.render(scene, camera);
        const auto pixels = renderer.readRGBPixels();
        renderer.setRenderTarget(nullptr);
        const auto i = (static_cast<std::size_t>(y) * RT_WIDTH + x) * 3;
        return {pixels[i] / 255.f, pixels[i + 1] / 255.f, pixels[i + 2] / 255.f};
    }

    // Behind the media and lighting them: nothing.
    void dark(Scene& scene) { scene.background = Color(0, 0, 0); }

}// namespace

TEST_CASE("a medium dims what is behind it on GL, up to what stands in it") {

    GLRenderer renderer(glCanvas());
    auto camera = frontCamera();

    Scene scene;
    dark(scene);
    const float sigma = 0.6f;
    Box box(sigma);
    scene.add(box.field);
    auto behind = wall(Color(0.8f, 0.4f, 0.2f), -3.f);
    scene.add(behind);

    const double whole = std::exp(-sigma * depthAcross());
    auto seen = lightAt(renderer, scene, camera);
    CHECK(std::abs(seen.x - 0.8 * whole) < 0.01);
    CHECK(std::abs(seen.y - 0.4 * whole) < 0.01);
    CHECK(std::abs(seen.z - 0.2 * whole) < 0.01);

    // Beside the box nothing is taken.
    CHECK(std::abs(lightAt(renderer, scene, camera, 4, 4).x - 0.8) < 0.004);

    // A wall through its middle: half the medium is behind it.
    behind->position.z = 0.f;
    CHECK(std::abs(lightAt(renderer, scene, camera).x - 0.8 * std::exp(-sigma * depthAcross(0.0))) < 0.01);

    // One before it: all of it.
    behind->position.z = 2.f;
    CHECK(std::abs(lightAt(renderer, scene, camera).x - 0.8) < 0.004);
}

TEST_CASE("a medium glows and scatters on GL") {

    GLRenderer renderer(glCanvas());
    auto camera = frontCamera();
    const float sigma = 0.6f;
    const double scattered = 1.0 - std::exp(-sigma * depthAcross());

    SECTION("its own light") {

        Scene scene;
        dark(scene);
        Box box(sigma);
        auto& look = box.field->densityRepr();
        look.emissiveIntensity = 1.2f;
        look.tempBottomK = look.tempTopK = 2000.f;
        scene.add(box.field);

        // A black body of 2000 K is 1 in the red there, by definition.
        const auto seen = lightAt(renderer, scene, camera);
        CHECK(std::abs(seen.x - 1.2 * scattered) < 0.01);
        CHECK(std::abs(seen.y - 1.2 * scattered * (0.22394 * 2.0 - 0.18818)) < 0.01);
        CHECK(seen.z < 0.01);
    }

    SECTION("the sky's and the ambient light") {

        Scene scene;
        scene.background = Color(0.1f, 0.2f, 0.4f);
        auto ambient = AmbientLight::create(Color(1, 1, 1), 0.5f);
        scene.add(ambient);
        Box box(sigma, Color(0.5f, 0.5f, 0.5f));
        scene.add(box.field);
        scene.add(wall(Color(0, 0, 0), -3.f));

        // Ambient light is irradiance, a background's colour radiance.
        const auto seen = lightAt(renderer, scene, camera);
        CHECK(std::abs(seen.x - 0.5 * scattered * (0.5 / math::PI + 0.1)) < 0.006);
        CHECK(std::abs(seen.z - 0.5 * scattered * (0.5 / math::PI + 0.4)) < 0.006);
    }

    SECTION("the sun, and what stands between") {

        Scene scene;
        dark(scene);
        // Thin, so that it hardly shades itself.
        const float thin = 0.02f;
        Box box(thin, Color(0.5f, 0.5f, 0.5f));
        scene.add(box.field);
        auto sun = DirectionalLight::create(Color(1, 1, 1), 400.f);
        sun->position.set(0, 8, 0);
        sun->castShadow = true;
        scene.add(sun);
        renderer.shadowMap().enabled = true;

        const double once = 0.5 * 400.0 * (1.0 - std::exp(-thin * depthAcross())) / (4.0 * math::PI);
        const double lit = lightAt(renderer, scene, camera).x;
        CHECK(std::abs(lit - once) < 0.06 * once);

        auto roof = Mesh::create(BoxGeometry::create(4, 0.1f, 4), MeshBasicMaterial::create());
        roof->position.y = 3.f;
        roof->castShadow = true;
        scene.add(roof);
        CHECK(lightAt(renderer, scene, camera).x < 0.02 * lit);
    }
}

TEST_CASE("a picture on GL shows a medium as its light would") {

    // Straight to the screen the light behind is tone-mapped and encoded before
    // the medium is laid over it.
    GLRenderer renderer(glCanvas());
    auto camera = frontCamera();
    const float sigma = 0.6f;
    const double through = std::exp(-sigma * depthAcross());

    const auto encoded = [](double v) {
        v = std::clamp(v, 0.0, 1.0);
        return 255.0 * (v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1 / 2.4) - 0.055);
    };

    for (const float bright : {0.05f, 0.3f, 0.9f}) {

        Scene scene;
        dark(scene);
        scene.add(wall(Color(bright, bright, bright), -3.f));
        Box box(sigma);
        box.field->densityRepr().emissiveIntensity = 0.2f;
        box.field->densityRepr().tempBottomK = box.field->densityRepr().tempTopK = 2000.f;
        scene.add(box.field);
        renderer.render(scene, camera);
        const auto pixels = renderer.readRGBPixels();
        const int red = pixels[(static_cast<std::size_t>(RT_HEIGHT / 2) * RT_WIDTH + RT_WIDTH / 2) * 3];
        INFO("a wall of " << bright);
        CHECK(std::abs(red - encoded(bright * through + 0.2 * (1 - through))) < 3.0);
    }
}

TEST_CASE("a medium on GL follows what is submitted") {

    GLRenderer renderer(glCanvas());
    auto camera = frontCamera();

    Scene scene;
    dark(scene);
    Box box(0.6f);
    scene.add(box.field);
    scene.add(wall(Color(1, 1, 1), -3.f));

    const double before = lightAt(renderer, scene, camera).x;
    CHECK(before < 0.5);

    // Dead particles weigh nothing.
    for (auto& p : box.particles) p.w = -1.f;
    box.submit();
    CHECK(lightAt(renderer, scene, camera).x > 0.999);

    for (auto& p : box.particles) p.w = 1.f;
    box.submit();
    CHECK(std::abs(lightAt(renderer, scene, camera).x - before) < 1e-4);

    // Parked.
    box.field->setLiveCount(0);
    CHECK(lightAt(renderer, scene, camera).x > 0.999);
    box.submit();

    // A pass that draws the scene in one material has no media in it.
    scene.overrideMaterial = MeshNormalMaterial::create();
    const auto with = lightAt(renderer, scene, camera);
    box.field->visible = false;
    const auto without = lightAt(renderer, scene, camera);
    CHECK(with.x == without.x);
    CHECK(with.y == without.y);
    CHECK(with.z == without.z);
}

TEST_CASE("media of several fields lie in each other on GL") {

    GLRenderer renderer(glCanvas());
    auto camera = frontCamera();

    Scene scene;
    dark(scene);
    Box a(0.25f), b(0.35f);
    scene.add(a.field);
    scene.add(b.field);
    scene.add(wall(Color(1, 1, 1), -3.f));
    CHECK(std::abs(lightAt(renderer, scene, camera).x - std::exp(-0.6 * depthAcross())) < 0.01);

    // More of them rebuild the shaders; the result is the sum all the same.
    Box c(0.1f), d(0.1f), e(0.1f);
    for (const auto* more : {&c, &d, &e}) scene.add(more->field);
    CHECK(std::abs(lightAt(renderer, scene, camera).x - std::exp(-0.9 * depthAcross())) < 0.01);
}
