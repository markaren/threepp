// Scene::heightFog on GLRenderer, against the integral of its density along the line of
// sight: extinction(y) = air + density * e^(-max(y - baseY, 0) / falloff), y the world's.
// To what is solid the lines of sight here stay on one side of baseY: across it the form
// both renderers draw with (height_fog.glsl) is thinner than the integral.

#include "gl_test_helpers.hpp"

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/LineBasicMaterial.hpp"
#include "threepp/materials/MeshMatcapMaterial.hpp"
#include "threepp/materials/PointsMaterial.hpp"
#include "threepp/materials/SpriteMaterial.hpp"
#include "threepp/objects/Line.hpp"
#include "threepp/objects/ParticleField.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/objects/Sprite.hpp"
#include "threepp/postprocessing/postprocessing.hpp"

#include <catch2/matchers/catch_matchers_floating_point.hpp>

using Catch::Matchers::WithinAbs;

namespace {

    double extinction(const Scene& scene, double y) {

        const double even = scene.fog ? std::get<FogExp2>(*scene.fog).density : 0.0;
        if (!scene.heightFog) return even;
        const auto& layer = *scene.heightFog;
        const double profile = std::exp(-std::max(y - layer.baseY, 0.0) / layer.falloff);
        return layer.density > 0 ? even + layer.density * profile : even * profile;
    }

    // How bright white fog in a light of 1 makes what is black, 0 to 255.
    double fogOver(const Scene& scene, const Vector3& a, const Vector3& b) {

        constexpr int n = 4000;
        const double length = a.distanceTo(b);
        double depth = 0;
        for (int i = 0; i < n; ++i) depth += extinction(scene, a.y + (b.y - a.y) * (i + 0.5) / n) * length / n;
        return 255.0 * (1.0 - std::exp(-depth));
    }

    // Black things in white air, lit evenly; the pixels are the light itself.
    struct Rig {
        std::shared_ptr<Scene> scene = Scene::create();
        GLRenderer renderer{glCanvas()};

        // `alpha` 0: nothing is behind the scene, and so no haze on it.
        explicit Rig(float alpha = 0.f) {
            renderer.outputColorSpace = ColorSpace::NoColorSpace;
            renderer.setClearColor(Color(0, 0, 0), alpha);
            scene->add(AmbientLight::create(0xffffff, math::PI));
        }

        std::vector<unsigned char> shot(Camera& camera) {
            renderer.render(*scene, camera);
            return renderer.readRGBPixels();
        }

        void wall(float z) {
            auto black = MeshBasicMaterial::create();
            black->color = Color(0, 0, 0);
            auto mesh = Mesh::create(PlaneGeometry::create(2000.f, 2000.f), black);
            mesh->position.z = z;
            scene->add(mesh);
        }
    };

    // Every eighth pixel of a wall at z against the integral.
    void checkWall(Rig& rig, Camera& camera, float z) {

        const auto px = rig.shot(camera);
        camera.updateMatrixWorld();
        const bool parallel = camera.is<OrthographicCamera>();
        double least = 255, most = 0;
        for (int row = 4; row < RT_HEIGHT; row += 8) {
            for (int col = 4; col < RT_WIDTH; col += 8) {
                const float x = 2.f * (static_cast<float>(col) + 0.5f) / RT_WIDTH - 1.f, y = 2.f * (static_cast<float>(row) + 0.5f) / RT_HEIGHT - 1.f;
                Vector3 from(x, y, -1.f), through(x, y, 0.5f);
                from.unproject(camera);
                through.unproject(camera);
                Vector3 dir = Vector3(through).sub(from).normalize();
                if (parallel) from.sub(Vector3(dir).multiplyScalar(camera.nearPlane));
                else from.setFromMatrixPosition(*camera.matrixWorld);
                const Vector3 hit = Vector3(dir).multiplyScalar((z - from.z) / dir.z).add(from);
                const double want = fogOver(*rig.scene, from, hit), got = px[(row * RT_WIDTH + col) * 3];
                INFO("row " << row << ", column " << col << ": " << got << ", expected " << want);
                CHECK(std::min(from.y, hit.y) > rig.scene->heightFog->baseY);
                CHECK_THAT(got, WithinAbs(want, 2.5));
                least = std::min(least, got);
                most = std::max(most, got);
            }
        }
        CHECK(most - least > 60.0);// or the picture says nothing of the height
    }

    HeightFog layerOf(float density, float baseY, float falloff) {
        HeightFog layer;
        layer.density = density;
        layer.baseY = baseY;
        layer.falloff = falloff;
        return layer;
    }

}// namespace

TEST_CASE("height fog takes from a line of sight what its density adds up to") {

    Rig rig;
    rig.wall(-100.f);

    SECTION("a layer of its own") {
        rig.scene->heightFog = layerOf(0.05f, -60.f, 25.f);
    }
    SECTION("over the even air of the scene's fog") {
        rig.scene->heightFog = layerOf(0.05f, -60.f, 25.f);
        rig.scene->fog = FogExp2(Color(0xffffff), 0.003f);
    }
    SECTION("as the shape of the scene's fog") {
        rig.scene->heightFog = layerOf(0.f, -60.f, 25.f);
        rig.scene->fog = FogExp2(Color(0xffffff), 0.05f);
    }

    const auto camera = PerspectiveCamera::create(50, 1.f, 0.1f, 1000.f);
    for (const float height : {2.f, 30.f}) {
        INFO("camera at " << height << " m");
        camera->position.set(0, height, 0);
        camera->lookAt(Vector3{40.f, 15.f, -100.f});
        checkWall(rig, *camera, -100.f);
    }
    const auto parallel = OrthographicCamera::create(-40, 40, 40, -40, 0.1f, 1000.f);
    parallel->position.set(0, 30, 0);
    parallel->lookAt(Vector3{40.f, 15.f, -100.f});
    checkWall(rig, *parallel, -100.f);
}

TEST_CASE("height fog comes, changes and goes with the scene's") {

    Rig rig;
    rig.wall(-60.f);
    const auto camera = PerspectiveCamera::create(30, 1.f, 0.1f, 1000.f);
    const auto level = [&] { return avgBrightness(rig.shot(*camera)); };

    CHECK(level() < 1.0);
    rig.scene->heightFog = layerOf(0.05f, 100.f, 10.f);
    CHECK(level() > 230.0);
    rig.scene->heightFog->baseY = -100.f;
    CHECK(level() < 1.0);
    rig.scene->fog = FogExp2(Color(0xffffff), 0.05f);// even air
    CHECK(level() > 230.0);
    rig.scene->heightFog->density = 0.f;// and now all of it in the layer, far below
    CHECK(level() < 1.0);
    rig.scene->heightFog.reset();
    CHECK(level() > 230.0);
    rig.scene->fog.reset();
    CHECK(level() < 1.0);

    // a colour without a density of its own is still the layer's
    rig.scene->fog = FogExp2(Color(1.f, 0.f, 0.f), 1e-6f);
    rig.scene->heightFog = layerOf(0.05f, 100.f, 10.f);
    const auto px = rig.shot(*camera);
    CHECK(px[0] > 230);
    CHECK(px[1] < 3);
}

TEST_CASE("height fog lies at the same height for every material") {

    const Color black(0, 0, 0);
    std::vector<std::pair<const char*, std::shared_ptr<Object3D>>> things;
    const auto square = [&](const char* name, const auto& material) {
        material->color = black;
        things.emplace_back(name, Mesh::create(PlaneGeometry::create(2.f, 2.f), material));
    };
    square("basic", MeshBasicMaterial::create());
    square("lambert", MeshLambertMaterial::create());
    square("phong", MeshPhongMaterial::create());
    square("toon", MeshToonMaterial::create());
    square("standard", MeshStandardMaterial::create());
    square("matcap", MeshMatcapMaterial::create());

    auto dots = PointsMaterial::create();
    dots->color = black;
    dots->size = 8.f;
    dots->sizeAttenuation = false;
    auto dot = BufferGeometry::create();
    dot->setAttribute("position", FloatBufferAttribute::create(std::vector<float>{0, 0, 0}, 3));
    things.emplace_back("points", Points::create(dot, dots));

    auto stroke = LineBasicMaterial::create();
    stroke->color = black;
    auto line = BufferGeometry::create();
    line->setAttribute("position", FloatBufferAttribute::create(std::vector<float>{-1, -1, 0, 1, 1, 0}, 3));
    things.emplace_back("line", Line::create(line, stroke));

    auto picture = SpriteMaterial::create();
    picture->color = black;
    auto sprite = Sprite::create(picture);
    sprite->scale.set(2, 2, 1);
    things.emplace_back("sprite", sprite);

    Rig rig;
    rig.scene->heightFog = layerOf(0.02f, 0.f, 40.f);
    const auto camera = PerspectiveCamera::create(5, 1.f, 0.1f, 1000.f);
    for (const auto& [name, thing] : things) {
        INFO(name);
        rig.scene->add(thing);
        for (const float height : {-20.f, 30.f, 600.f}) {
            INFO("at " << height << " m");
            thing->position.y = height;
            camera->position.set(0, height, 60);
            const double want = fogOver(*rig.scene, camera->position, thing->position);
            CHECK_THAT(maxPixelBrightness(rig.shot(*camera)) / 3.0, WithinAbs(want, 4.0));
        }
        rig.scene->remove(*thing);
    }
}

TEST_CASE("height fog dims particles by the way to them") {

    // One big white sprite of additive light
    Rig rig;
    ParticleField::Config config;
    config.capacity = 1;
    config.ownership = ParticleField::Ownership::Renderer;
    config.wSemantic = ParticleField::WSemantic::Radius;
    auto field = ParticleField::create(config);
    field->setBillboardRepr(Color(1, 1, 1), Color(1, 1, 1));
    auto& look = field->billboardRepr();
    look.fadePower = 0.f;
    look.brightJitter = 0.f;
    look.sizeTaper = 0.f;
    look.intensity = 0.5f;
    ParticleField::EmitterParams params;
    params.lifetime = 1000.f;
    params.size = 10.f;
    params.spawnHalfExtent.set(0, 0, 0);
    params.velocity.set(0, 0, 0);
    field->setEmitter(params);
    field->setEmitterTime(1.f, 0.f);
    rig.scene->add(field);
    const auto camera = PerspectiveCamera::create(50, 1.f, 0.1f, 1000.f);

    const auto level = [&](float height) {
        field->position.y = height;
        camera->position.set(0, height, 40);
        const auto px = rig.shot(*camera);
        return static_cast<double>(px[(RT_HEIGHT / 2 * RT_WIDTH + RT_WIDTH / 2) * 3]);
    };
    const double clear = level(0.f);
    REQUIRE(clear > 60.0);
    REQUIRE(clear < 250.0);
    rig.scene->heightFog = layerOf(0.02f, 0.f, 4.f);
    CHECK_THAT(level(0.f), WithinAbs(clear * std::exp(-0.8), 4.0));
    CHECK_THAT(level(60.f), WithinAbs(clear, 2.0));
}

TEST_CASE("the noisy top of height fog moves with the renderer's time") {

    Rig rig;
    rig.wall(-300.f);
    const auto camera = PerspectiveCamera::create(50, 1.f, 0.1f, 1000.f);
    camera->position.set(0, 60, 0);

    const auto at = [&](double seconds) {
        rig.renderer.setSimTime(seconds);
        return rig.shot(*camera);
    };
    const auto change = [](const auto& a, const auto& b) {
        double sum = 0;
        for (std::size_t i = 0; i < a.size(); ++i) sum += std::abs(static_cast<int>(a[i]) - b[i]);
        return sum / static_cast<double>(a.size());
    };

    rig.scene->heightFog = layerOf(0.02f, 40.f, 15.f);
    const auto level = at(0);
    CHECK(change(level, at(40)) == 0.0);

    rig.scene->heightFog->topNoise = 14.f;
    rig.scene->heightFog->topNoiseScale = 120.f;
    const auto noisy = at(0);
    CHECK(change(level, noisy) > 4.0);
    CHECK(change(noisy, at(0)) == 0.0);
    CHECK(change(noisy, at(40)) > 2.0);

    // a level layer has the same all along a row, a noisy one has not
    const auto spread = [](const auto& px) {
        int least = 255, most = 0;
        for (int x = 0; x < RT_WIDTH; ++x) {
            const int v = px[(RT_HEIGHT / 2 * RT_WIDTH + x) * 3];
            least = std::min(least, v), most = std::max(most, v);
        }
        return most - least;
    };
    CHECK(spread(noisy) > spread(level) + 15);
}

TEST_CASE("height fog hazes the sky as far as the view ray stays in it") {

    Rig rig(1.f);
    rig.scene->background = Color(0, 0, 0);
    rig.scene->heightFog = layerOf(0.01f, 0.f, 20.f);
    const auto camera = PerspectiveCamera::create(60, 1.f, 0.1f, 1000.f);
    for (const float height : {-10.f, 15.f, 200.f}) {
        INFO("camera at " << height << " m");
        camera->position.set(0, height, 0);
        camera->lookAt(Vector3{0.f, height + 58.f, -100.f});// 0 to 60 degrees up
        const auto px = rig.shot(*camera);
        for (int row = 8; row < RT_HEIGHT; row += 8) {
            Vector3 to(1.f / RT_WIDTH, 2.f * (static_cast<float>(row) + 0.5f) / RT_HEIGHT - 1.f, 0.5f);
            const Vector3 dir = to.unproject(*camera).sub(camera->position).normalize();
            const Vector3 far = Vector3(dir).multiplyScalar(5000.f).add(camera->position);
            const double want = fogOver(*rig.scene, camera->position, far), got = px[(row * RT_WIDTH + RT_WIDTH / 2) * 3];
            INFO("row " << row << ": " << got << ", expected " << want);
            CHECK_THAT(got, WithinAbs(want, 3.0));
        }
    }
}

TEST_CASE("GodRaysPass takes the sun out of height fog where it does not shine") {

    // The sun from the left. A wall there shades the lower half of the air that is seen.
    Rig rig(1.f);
    rig.renderer.shadowMap().enabled = true;
    rig.scene->background = Color(0, 0, 0);
    rig.scene->clear();
    rig.scene->heightFog = layerOf(0.05f, 100.f, 10.f);
    rig.scene->fog = FogExp2(Color(1.f, 1.f, 1.f), 0.002f);
    auto black = MeshBasicMaterial::create();
    black->color = Color(0, 0, 0);
    auto wall = Mesh::create(BoxGeometry::create(0.5f, 20.f, 40.f), black);
    wall->position.set(-15.f, -10.f, -10.f);
    wall->castShadow = true;
    rig.scene->add(wall);
    auto back = Mesh::create(PlaneGeometry::create(60.f, 60.f), black);
    back->position.z = -20.f;
    rig.scene->add(back);
    auto sun = DirectionalLight::create(0xffffff, 8.f);
    sun->position.set(-30.f, 0.f, -10.f);
    auto target = Object3D::create();
    target->position.set(0.f, 0.f, -10.f);
    rig.scene->add(target);
    sun->setTarget(*target);
    auto* box = sun->shadow->camera->as<OrthographicCamera>();
    box->left = box->bottom = -25.f;
    box->right = box->top = 25.f;
    box->farPlane = 80.f;
    rig.scene->add(sun);
    const auto camera = PerspectiveCamera::create(50, 1.f, 0.1f, 100.f);

    // The mean of the upper and of the lower half
    const auto halves = [&](bool withRays) {
        EffectComposer composer(rig.renderer);
        composer.addPass(std::make_shared<RenderPass>(*rig.scene, *camera));
        auto rays = std::make_shared<GodRaysPass>(*rig.scene, *camera, *sun);
        rays->maxDistance = 100.f;
        rays->anisotropy = 0.f;
        rays->enabled = withRays;
        composer.addPass(rays);
        composer.addPass(std::make_shared<OutputPass>());
        composer.render();
        const auto px = rig.renderer.readRGBPixels();
        double low = 0, high = 0;
        for (int i = 0; i < DATA_SIZE; ++i) (i < DATA_SIZE / 2 ? low : high) += px[i];
        return std::pair{high / (DATA_SIZE / 2), low / (DATA_SIZE / 2)};
    };

    // in the open it is the light the fog has already
    const auto [high, low] = halves(false);
    REQUIRE(high > 60.0);
    const auto [highOpen, lowOpen] = halves(true);
    CHECK_THAT(highOpen, WithinAbs(high, 1.5));
    CHECK_THAT(lowOpen, WithinAbs(low, 1.5));

    sun->castShadow = true;
    const auto [highShaded, lowShaded] = halves(true);
    INFO("upper " << highShaded << ", lower " << lowShaded);
    CHECK_THAT(highShaded, WithinAbs(high, 4.0));
    CHECK(lowShaded < 0.4 * low);
}

TEST_CASE("GodRaysPass takes no more from the sky than its haze has of the sun") {

    // All of the air in shadow: what is left is the sky as it is without the sun.
    Rig rig(1.f);
    rig.renderer.shadowMap().enabled = true;
    rig.scene->background = Color(0.5f, 0.5f, 0.5f);
    auto roof = Mesh::create(BoxGeometry::create(4000.f, 1.f, 4000.f), MeshBasicMaterial::create());
    roof->position.y = 1500.f;// out of sight
    roof->castShadow = true;
    rig.scene->add(roof);
    auto sun = DirectionalLight::create(0xffffff, 8.f);
    sun->position.set(0.f, 1600.f, 0.f);
    sun->castShadow = true;
    auto* box = sun->shadow->camera->as<OrthographicCamera>();
    box->left = box->bottom = -2000.f;
    box->right = box->top = 2000.f;
    box->farPlane = 5000.f;
    rig.scene->add(sun);
    // no land: the lower half is the sky under the horizon
    const auto camera = PerspectiveCamera::create(30, 1.f, 0.1f, 3000.f);
    camera->position.y = 85.f;

    SECTION("over a layer") {
        rig.scene->heightFog = layerOf(0.025f, 12.f, 11.f);
    }
    SECTION("over a layer in even air") {
        rig.scene->heightFog = layerOf(0.025f, 12.f, 11.f);
        rig.scene->fog = FogExp2(Color(1.f, 1.f, 1.f), 0.002f);
    }
    SECTION("in a layer as good as even") {
        rig.scene->heightFog = layerOf(0.002f, 0.f, 1e6f);
    }

    const auto rows = [&](float intensity) {
        sun->intensity = intensity;
        EffectComposer composer(rig.renderer);
        composer.addPass(std::make_shared<RenderPass>(*rig.scene, *camera));
        auto rays = std::make_shared<GodRaysPass>(*rig.scene, *camera, *sun);
        rays->maxDistance = 1500.f;
        rays->anisotropy = 0.f;
        composer.addPass(rays);
        composer.addPass(std::make_shared<OutputPass>());
        composer.render();
        const auto px = rig.renderer.readRGBPixels();
        std::vector<double> mean(RT_HEIGHT);
        for (int i = 0; i < DATA_SIZE; ++i) mean[i / (RT_WIDTH * 3)] += px[i] / (RT_WIDTH * 3.0);
        return mean;
    };
    const auto without = rows(0.f), shaded = rows(8.f);
    for (int row = 0; row < RT_HEIGHT; row += 4) {
        INFO("row " << row << " from below");
        CHECK_THAT(shaded[row], WithinAbs(without[row], 2.0));
    }
}
