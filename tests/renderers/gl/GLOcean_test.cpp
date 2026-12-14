// GLRenderer draws a threepp::Water in an Ocean's place (gl/GLOcean): the sea
// the ocean's params describe, over the ocean's extent, with sampleHeight
// following what is drawn.

#include "gl_test_helpers.hpp"

#include "threepp/objects/Ocean.hpp"
#include "threepp/scenes/Weather.hpp"

#include <catch2/catch_approx.hpp>

#include <algorithm>
#include <cmath>

using namespace gltest;

namespace {

    struct Sea {

        std::shared_ptr<Scene> scene = Scene::create();
        std::shared_ptr<Ocean> ocean;
        PerspectiveCamera camera{50, 1, 0.1f, 1000};

        explicit Sea(const Ocean::Options& options) {

            scene->background = Color(1, 0, 0);
            auto sun = DirectionalLight::create(Color(1, 1, 1), 3.f);
            sun->position.set(1, 1, 1);
            scene->add(sun);
            ocean = Ocean::create(options);
            scene->add(ocean);
            camera.position.set(0, 8, 20);
            camera.lookAt(0, 0, 0);
        }
    };

    // Four standard deviations of the height over a spread of points.
    double drawnWaveHeight(const Ocean& ocean) {

        constexpr int side = 32;
        std::vector<float> x, z;
        for (int i = 0; i < side; ++i) {
            for (int j = 0; j < side; ++j) {
                x.push_back(static_cast<float>(i) * 37.3f);
                z.push_back(static_cast<float>(j) * 41.7f);
            }
        }
        std::vector<float> h(x.size());
        ocean.sampleHeights(x.data(), z.data(), h.data(), h.size());

        double sum = 0, squares = 0;
        for (const double v : h) {
            sum += v;
            squares += v * v;
        }
        const double mean = sum / static_cast<double>(h.size());
        return 4 * std::sqrt(squares / static_cast<double>(h.size()) - mean * mean);
    }

}// namespace

TEST_CASE("GL raises the sea a Weather describes under an Ocean") {

    Weather weather;
    double tolerance = 0.3;

    SECTION("a fully developed wind sea") {
        weather.windSpeed = 10.f;
    }
    SECTION("a young sea at a short fetch") {
        weather.windSpeed = 12.f;
        weather.fetch = 8000.f;
    }
    SECTION("a swell under a light wind") {
        weather.windSpeed = 3.f;
        weather.swellHeight = 1.5f;
        weather.swellPeriod = 10.f;
        // A narrow swell is few waves: the height of any one patch scatters.
        tolerance = 0.4;
    }

    GLRenderer renderer(glCanvas());
    Ocean::Options options;
    options.horizon = true;
    Sea sea(options);
    sea.ocean->setWeather(weather);

    renderer.setSimTime(2.0);
    renderer.render(*sea.scene, sea.camera);

    CHECK(drawnWaveHeight(*sea.ocean) == Catch::Approx(weather.significantWaveHeight()).epsilon(tolerance));
}

TEST_CASE("a bounded Ocean ends at its extent on GL") {

    GLRenderer renderer(glCanvas());
    Ocean::Options options;
    options.size = 20.f;
    options.windSpeed = 3.f;
    Sea sea(options);
    // Straight down from 60 m: the water fills the middle third of the view.
    sea.camera.position.set(0, 60, 0.01f);
    sea.camera.lookAt(0, 0, 0);

    renderer.setSimTime(1.0);
    renderer.render(*sea.scene, sea.camera);
    const auto pixels = renderer.readRGBPixels();

    const auto redAt = [&](int x, int y) {
        const size_t i = (static_cast<size_t>(y) * RT_WIDTH + x) * 3;
        return pixels[i] > 200 && pixels[i + 1] < 40 && pixels[i + 2] < 40;
    };
    CHECK_FALSE(redAt(RT_WIDTH / 2, RT_HEIGHT / 2));
    CHECK(redAt(2, 2));
    CHECK(redAt(RT_WIDTH - 3, RT_HEIGHT - 3));
    CHECK(redAt(RT_WIDTH / 2, 2));
    CHECK(redAt(2, RT_HEIGHT / 2));
}

TEST_CASE("an Ocean's waves run by the renderer's sim time on GL") {

    GLRenderer renderer(glCanvas());
    Ocean::Options options;
    options.horizon = true;
    options.windSpeed = 10.f;
    Sea sea(options);

    const auto frameAt = [&](double time) {
        renderer.setSimTime(time);
        renderer.render(*sea.scene, sea.camera);
        return renderer.readRGBPixels();
    };

    const auto first = frameAt(1.0);
    const float height = sea.ocean->sampleHeight(5.f, 5.f);
    const auto later = frameAt(2.5);
    CHECK(sea.ocean->sampleHeight(5.f, 5.f) != height);
    CHECK(later != first);
    CHECK(frameAt(1.0) == first);
    CHECK(sea.ocean->sampleHeight(5.f, 5.f) == height);
}

TEST_CASE("an Ocean's whitecaps and a vessel's wash are white on GL") {

    GLRenderer renderer(glCanvas());
    Ocean::Options options;
    options.horizon = true;
    options.windSpeed = 16.f;

    // Straight down from 60 m, how many pixels are near white.
    const auto white = [&](Sea& sea) {
        sea.camera.position.set(0, 60, 0.01f);
        sea.camera.lookAt(0, 0, 0);
        renderer.render(*sea.scene, sea.camera);
        const auto pixels = renderer.readRGBPixels();
        int count = 0;
        for (size_t i = 0; i < pixels.size(); i += 3) count += std::min({pixels[i], pixels[i + 1], pixels[i + 2]}) > 130;
        return count;
    };

    SECTION("a gale breaks, and foamAmount takes its foam away") {
        renderer.setSimTime(10.0);
        Sea sea(options);
        const int breaking = white(sea);
        sea.ocean->params.foamAmount = 0.f;
        renderer.setSimTime(10.1);
        CHECK(breaking > white(sea) + 20);
    }
    SECTION("a source of foam leaves it on a calm sea") {
        options.windSpeed = 1.f;
        Sea sea(options);
        auto& field = sea.ocean->wakeField;
        field.resolution = 256;
        sea.ocean->wakePatches[0].size = 60.f;
        DisplacedMesh::WakeSource source;
        source.radius = 6.f;
        source.foam = 1.f;
        source.x0 = source.x1 = 5.f;
        for (int i = 0; i < 20; ++i) {
            sea.ocean->clearWakeSources();
            sea.ocean->addWakeSource(source);
            renderer.setSimTime(1.0 + i / 30.0);
            renderer.render(*sea.scene, sea.camera);
        }
        CHECK(white(sea) > 30);
        // It dies out when nothing feeds it.
        sea.ocean->clearWakeSources();
        for (int i = 0; i < 80; ++i) {
            renderer.setSimTime(2.0 + i / 4.0);
            renderer.render(*sea.scene, sea.camera);
        }
        CHECK(white(sea) == 0);
    }
}
