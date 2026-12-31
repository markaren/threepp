// The land as a PhysX world meets it.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/terrain/LandPhysics.hpp"
#include "threepp/extras/vegetation/ForestPlan.hpp"
#include "threepp/objects/Group.hpp"

#include <cmath>
#include <memory>
#include <vector>

using namespace threepp;
using namespace threepp::terrain;
using Catch::Matchers::WithinAbs;

namespace {

    float hill(float x, float z) { return 0.05f * x + 6.f * std::sin(x * 0.03f) * std::cos(z * 0.025f) - 0.02f * z; }

    Land landOf() {
        const int n = 201;
        std::vector<float> h(n * n);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) h[j * n + i] = hill(2.f * static_cast<float>(i) - 200.f, 2.f * static_cast<float>(j) - 200.f);
        }
        return {std::move(h), 400.f};
    }

    // How far a ray goes, or -1.
    float reach(PhysxWorld& world, const Vector3& from, const Vector3& way, float most = 200.f) {
        ::physx::PxRaycastBuffer hit;
        return world.scene().raycast(toPxVec3(from), toPxVec3(way), most, hit) && hit.hasBlock ? hit.block.distance : -1.f;
    }

}// namespace

TEST_CASE("Bodies meet the ground, the road and the trees where they are seen", "[land][physx]") {

    Land land = landOf();
    auto ways = std::make_shared<Corridors>(hill, 1.f);
    ways->addStream({{120, 0, -180}, {60, 0, 0}, {30, 0, 180}}, {.width = 2.f});
    ways->addRoad({{-199, 0, 20}, {0, 0, -20}, {199, 0, 30}});
    ways->addPoleLine({{-150, 0, 90}, {150, 0, 100}});
    land.lay(ways);
    const auto built = ways->build();
    for (const auto& thing : ways->things(built)) land.place(thing);
    const auto wood = vegetation::planForest(land);
    REQUIRE(wood.trees.size() > 200);
    land.place(Group::create(), LandClass::Tree, {.posts = wood.trunks()});

    PhysxWorld world;
    const auto bodies = addLand(world, land);
    REQUIRE(bodies.ground);
    REQUIRE_FALSE(bodies.things.empty());

    // The ground, asymmetric as it is: a turned or mirrored one would show.
    int asked = 0;
    float worst = 0;
    for (float x = -180.f; x <= 180.f; x += 23.f) {
        for (float z = -180.f; z <= 180.f; z += 19.f) {
            if (land.roadDistance(x, z) < 12.f || land.waterDistance(x, z) < 6.f) continue;
            bool isFree = true;
            for (const auto& t : wood.trees) isFree &= std::hypot(t.foot.x - x, t.foot.z - z) > 1.f;
            for (const auto& p : ways->poles(0)) isFree &= std::hypot(p.x - x, p.z - z) > 1.f;
            if (!isFree) continue;
            const float d = reach(world, {x, 100.f, z}, {0, -1, 0});
            REQUIRE(d > 0.f);
            worst = std::max(worst, std::abs(100.f - d - land.heightAt(x, z)));
            ++asked;
        }
    }
    CHECK(asked > 100);
    CHECK(worst < 0.05f);

    // The road is what a wheel stands on, not the bed under it.
    const auto line = ways->centreline(0);
    for (std::size_t i = 20; i + 20 < line.size(); i += 30) {
        const float d = reach(world, {line[i].x, line[i].y + 3.f, line[i].z}, {0, -1, 0});
        CHECK_THAT(d, WithinAbs(3.f, 0.06f));
    }

    // A trunk stops what comes at it, at its bark, and upright: some way up too.
    int stopped = 0, tried = 0;
    for (std::size_t i = 0; i < wood.trees.size(); i += 25) {
        const auto& t = wood.trees[i];
        if (t.height < 6.f) continue;
        for (const float up : {1.f, 3.f}) {
            const float d = reach(world, t.foot + Vector3(1.f, up, 0.f), {-1, 0, 0}, 1.f);
            ++tried;
            stopped += std::abs(d - (1.f - t.trunk)) < 0.02f;
        }
    }
    REQUIRE(tried > 10);
    CHECK(stopped >= tried * 9 / 10);// a neighbour or the hillside may be in the way of a few

    // And a ball comes to rest on it.
    auto* ball = world.addDynamic(::physx::PxSphereGeometry(0.4f), ::physx::PxTransform(toPxVec3({line[60].x, line[60].y + 2.f, line[60].z})), 500.f);
    for (int i = 0; i < 90; ++i) world.step(1.f / 60.f);
    const auto p = ball->getGlobalPose().p;
    CHECK(p.y > land.heightAt(p.x, p.z) + 0.3f);
}
