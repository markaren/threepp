// A normal map leans the surface the way its picture says on GLRenderer,
// whichever way the UVs run: right and up the picture, on plates whose picture
// stands mirrored too. The plates are mirrored_relief_plates.hpp's;
// VulkanMirroredNormalMap_test holds Vulkan to the same numbers.

#include "gl_test_helpers.hpp"

#include "../mirrored_relief_plates.hpp"

#include "threepp/cameras/OrthographicCamera.hpp"

#include <catch2/matchers/catch_matchers_floating_point.hpp>

TEST_CASE("A normal map on mirrored UVs leans the surface as its picture says on GL") {

    Scene scene;
    reliefplates::addTo(scene);
    auto light = DirectionalLight::create(Color(1, 1, 1), 2.f);
    scene.add(light);
    auto camera = OrthographicCamera::create(-1, 1, 1, -1, 0.1f, 10.f);
    camera->position.set(0, 0, 3);
    camera->lookAt(Vector3());

    GLRenderer renderer(glCanvas());
    renderer.outputColorSpace = ColorSpace::Linear;
    renderer.setClearColor(Color(0, 0, 0));

    reliefplates::Seen seen;
    for (int which = 0; which < 4; ++which) {
        light->position.copy(reliefplates::towardsLight(which)).multiplyScalar(5.f);
        renderer.render(scene, *camera);
        const auto px = renderer.readRGBPixels();// bottom row first
        REQUIRE(px.size() == static_cast<size_t>(DATA_SIZE));
        for (int plate = 0; plate < 16; ++plate)
            seen.lit[plate][which] = reliefplates::middle(plate, RT_WIDTH, [&](int x, int y) {
                return static_cast<double>(px[3 * static_cast<size_t>((RT_HEIGHT - 1 - y) * RT_WIDTH + x)]);
            });
    }

    for (int i = 0; i < 16; ++i) {
        const reliefplates::Plate plate(i);
        INFO(plate.name() << ": leans right " << seen.leansRight(i) << ", up " << seen.leansUp(i));
        CHECK_THAT(seen.leansRight(i), Catch::Matchers::WithinAbs(plate.right() * reliefplates::kLeanRight, 0.03));
        CHECK_THAT(seen.leansUp(i), Catch::Matchers::WithinAbs(plate.up() * reliefplates::kLeanUp, 0.03));
    }
}
