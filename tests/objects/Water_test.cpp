
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/objects/Water.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

using namespace threepp;

// sampleHeight() is the CPU side of the waves: it needs no GL context.

TEST_CASE("a Water with no wind is flat, at its own level") {

    Water::Options options;
    options.windSpeed = 0.f;
    auto water = Water::create(PlaneGeometry::create(), options);
    water->position.y = 2.5f;

    CHECK(water->sampleHeight(3.f, -7.f) == Catch::Approx(2.5f));
}

TEST_CASE("a Water raises the sea its wind should") {

    Water::Options options;
    options.windSpeed = 10.f;
    auto water = Water::create(PlaneGeometry::create(), options);

    double sum = 0, squares = 0;
    constexpr int side = 24;
    for (int i = 0; i < side; ++i) {
        for (int j = 0; j < side; ++j) {
            const double h = water->sampleHeight(static_cast<float>(i) * 37.3f, static_cast<float>(j) * 41.7f);
            sum += h;
            squares += h * h;
        }
    }
    const double mean = sum / (side * side);
    const double deviation = std::sqrt(squares / (side * side) - mean * mean);

    // Pierson and Moskowitz: significant height, four deviations, 0.21 U^2 / g.
    CHECK(4 * deviation == Catch::Approx(0.21 * 10 * 10 / 9.81).epsilon(0.3));

    // The same sea at the same time, and another one later.
    auto& time = water->materialAs<ShaderMaterial>()->uniforms.at("time");
    const float first = water->sampleHeight(5.f, 5.f);
    CHECK(water->sampleHeight(5.f, 5.f) == first);
    time.setValue(3.f);
    CHECK(water->sampleHeight(5.f, 5.f) != first);
}
