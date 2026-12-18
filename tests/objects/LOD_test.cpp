
#include <catch2/catch_test_macros.hpp>

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/LOD.hpp"

using namespace threepp;

namespace {

    // The level shown with the camera `distance` from the LOD, one update after the last.
    size_t levelAt(LOD& lod, Camera& camera, float distance) {
        camera.position.z = distance;
        camera.updateMatrixWorld();
        lod.updateMatrixWorld();
        lod.update(camera);
        return lod.getCurrentLevel();
    }

}// namespace

TEST_CASE("a LOD without hysteresis switches at the level's distance both ways") {

    auto lod = LOD::create();
    lod->addLevel(Group::create(), 0).addLevel(Group::create(), 50);
    auto camera = PerspectiveCamera::create();

    CHECK(levelAt(*lod, *camera, 10) == 0);
    CHECK(levelAt(*lod, *camera, 49.5f) == 0);
    CHECK(levelAt(*lod, *camera, 50) == 1);
    CHECK(levelAt(*lod, *camera, 49.5f) == 0);
}

TEST_CASE("a LOD level with hysteresis is held until the camera is that much nearer") {

    auto lod = LOD::create();
    auto near = Group::create();
    auto far = Group::create();
    lod->addLevel(near, 0).addLevel(far, 50, 0.1f);
    auto camera = PerspectiveCamera::create();

    CHECK(levelAt(*lod, *camera, 10) == 0);
    CHECK(levelAt(*lod, *camera, 49.5f) == 0);// going out, the distance itself decides
    CHECK(levelAt(*lod, *camera, 50) == 1);
    CHECK(levelAt(*lod, *camera, 47) == 1);
    CHECK(levelAt(*lod, *camera, 45.5f) == 1);
    CHECK_FALSE(near->visible);
    CHECK(far->visible);
    CHECK(levelAt(*lod, *camera, 44.5f) == 0);
    CHECK(near->visible);
    CHECK_FALSE(far->visible);
    CHECK(levelAt(*lod, *camera, 47) == 0);// and it does not come back before 50
}

TEST_CASE("each LOD level is held by its own hysteresis") {

    auto lod = LOD::create();
    lod->addLevel(Group::create(), 0)
            .addLevel(Group::create(), 10, 0.2f)
            .addLevel(Group::create(), 50, 0.1f);
    auto camera = PerspectiveCamera::create();

    CHECK(levelAt(*lod, *camera, 5) == 0);
    CHECK(levelAt(*lod, *camera, 60) == 2);
    CHECK(levelAt(*lod, *camera, 45.5f) == 2);
    CHECK(levelAt(*lod, *camera, 44.5f) == 1);
    CHECK(levelAt(*lod, *camera, 8.5f) == 1);
    CHECK(levelAt(*lod, *camera, 7.5f) == 0);
    CHECK(levelAt(*lod, *camera, 9.5f) == 0);
    CHECK(levelAt(*lod, *camera, 60) == 2);
    CHECK(levelAt(*lod, *camera, 5) == 0);// a jump passes every level

    const auto clone = lod->clone<LOD>();
    REQUIRE(clone->getLevels().size() == 3);
    CHECK(clone->getLevels()[1].hysteresis == 0.2f);
    CHECK(clone->getLevels()[2].hysteresis == 0.1f);
}

TEST_CASE("the first update already holds a level, as three.js does") {

    // A level's object is visible until an update says otherwise.
    auto lod = LOD::create();
    lod->addLevel(Group::create(), 0).addLevel(Group::create(), 50, 0.1f);
    auto camera = PerspectiveCamera::create();

    CHECK(levelAt(*lod, *camera, 47) == 1);
}
