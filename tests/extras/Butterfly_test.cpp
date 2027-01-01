#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/fauna/Butterflies.hpp"
#include "threepp/extras/vegetation/WildPlants.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace threepp;
using namespace threepp::fauna;
using Catch::Matchers::WithinAbs;

namespace {

    const std::vector<float>& floats(const BufferGeometry& g, const char* name) { return g.getAttribute<float>(name)->array(); }

    // A ring of flowers a hand over the ground.
    std::vector<ButterflyFlower> ring(int n, float radius) {
        std::vector<ButterflyFlower> flowers;
        for (int i = 0; i < n; ++i) {
            const float a = 6.2831853f * static_cast<float>(i) / static_cast<float>(n);
            flowers.push_back({{radius * std::cos(a), 0.3f, radius * std::sin(a)}});
        }
        return flowers;
    }

    void fly(Butterflies& b, float seconds) {
        for (int i = 0; i < static_cast<int>(seconds * 60.f); ++i) b.update(1.f / 60.f);
    }

}// namespace

TEST_CASE("Every species is whole, and about as wide as it says") {

    for (const auto species : butterflySpecies) {
        const auto body = butterflyBody(species);
        const auto& traits = butterflyTraits(species);
        INFO(traits.name);
        float wide = 0.f;
        ButterflyPose flat;
        const auto at = body->place(flat);
        for (int p = 0; p < ButterflyBody::count; ++p) {
            const auto& g = *body->geometry[p];
            const auto &position = floats(g, "position"), &normal = floats(g, "normal");
            size_t bad = 0;
            for (const float f : position) bad += !std::isfinite(f);
            for (size_t i = 0; i + 2 < normal.size(); i += 3) bad += std::abs(Vector3(normal[i], normal[i + 1], normal[i + 2]).length() - 1.f) > 1e-2f;
            for (const auto k : g.getIndex()->array()) bad += k >= position.size() / 3;
            CHECK(bad == 0);
            if (p == ButterflyBody::ForeLeft || p == ButterflyBody::ForeRight) {
                for (size_t i = 0; i < position.size(); i += 3) {
                    wide = std::max(wide, std::abs(Vector3(position[i], position[i + 1], position[i + 2]).applyMatrix4(at[p]).x));
                }
            }
        }
        CHECK_THAT(2.f * wide, WithinAbs(traits.span, 0.08f * traits.span));
        CHECK(body->stand > 0.f);
    }
}

TEST_CASE("A beat takes the wings from over the back to under the flat") {

    for (const auto species : butterflySpecies) {
        const auto top = butterflyBeat(species, 0.f), bottom = butterflyBeat(species, 0.5f), glide = butterflyBeat(species, 0.3f, 1.f);
        CHECK(top.raise > 1.2f);
        CHECK(bottom.raise < -0.5f);
        CHECK(glide.raise > 0.f);
        CHECK(glide.raise < 0.5f);
        CHECK(top.legs < 0.5f);
    }
}

TEST_CASE("The same seed flies the same, another seed does not") {

    ButterfliesParams p;
    p.count = 14;
    Butterflies a(p), b(p);
    p.seed = 9;
    Butterflies c(p);
    for (auto* each : {&a, &b, &c}) {
        each->setFlowers(ring(20, 2.f));
        fly(*each, 6.f);
    }
    int apart = 0;
    for (int i = 0; i < a.count(); ++i) {
        CHECK(a.flier(i).position.x == b.flier(i).position.x);
        CHECK(a.flier(i).position.y == b.flier(i).position.y);
        CHECK(a.flier(i).position.z == b.flier(i).position.z);
        apart += a.flier(i).position.distanceTo(c.flier(i).position) > 0.05f;
    }
    CHECK(apart > 10);
}

TEST_CASE("They keep to their meadow, over the ground, and find the flowers") {

    ButterfliesParams p;
    p.count = 40;
    p.radius = 4.f;
    p.center = {10.f, 2.f, -5.f};
    Butterflies b(p);
    const auto ground = [](float x, float) { return 2.f + 0.1f * (x - 10.f); };
    b.setGround(ground);
    auto flowers = ring(30, 2.5f);
    for (auto& f : flowers) f.position += Vector3(10.f, 2.f, -5.f), f.position.y = ground(f.position.x, f.position.z) + 0.3f;
    b.setFlowers(flowers);

    int sat = 0, danced = 0;
    float farthest = 0.f, lowest = 1e9f, highest = -1e9f;
    for (int step = 0; step < 60 * 60; ++step) {
        b.update(1.f / 60.f);
        for (int i = 0; i < b.count(); ++i) {
            const auto& f = b.flier(i);
            REQUIRE(std::isfinite(f.position.x + f.position.y + f.position.z + f.rotation.w));
            farthest = std::max(farthest, std::hypot(f.position.x - p.center.x, f.position.z - p.center.z));
            lowest = std::min(lowest, f.position.y - ground(f.position.x, f.position.z));
            highest = std::max(highest, f.position.y - ground(f.position.x, f.position.z));
            sat += f.state == ButterflyState::Settled;
            danced += f.state == ButterflyState::Dancing;
        }
    }
    CHECK(farthest < 1.6f * p.radius);
    CHECK(lowest > 0.f);
    CHECK(highest < p.height + 1.2f);
    CHECK(sat > 2000);// some minutes of sitting between them
    CHECK(danced > 0);

    // One flower holds one.
    std::vector<int> on(flowers.size(), 0);
    for (int i = 0; i < b.count(); ++i) {
        if (const int f = b.flier(i).flower; f >= 0) ++on[static_cast<size_t>(f)];
    }
    CHECK(*std::max_element(on.begin(), on.end()) <= 1);
}

TEST_CASE("One put on a flower sits there until it is startled") {

    ButterfliesParams p;
    p.count = 7;
    Butterflies b(p);
    const auto flowers = ring(5, 1.f);
    b.setFlowers(flowers);
    b.settle(0, 2);
    CHECK(b.flier(0).state == ButterflyState::Settled);
    CHECK(b.flier(0).flower == 2);
    const float stand = butterflyBody(b.flier(0).species)->stand * b.flier(0).size;
    CHECK_THAT(b.flier(0).position.distanceTo(flowers[2].position), WithinAbs(stand, 0.002f));
    fly(b, 2.f);
    CHECK(b.flier(0).state == ButterflyState::Settled);

    b.startle(flowers[2].position, 0.5f);
    fly(b, 1.f);
    CHECK(b.flier(0).state != ButterflyState::Settled);
    CHECK(b.flier(0).position.distanceTo(flowers[2].position) > 0.3f);
}

TEST_CASE("They are drawn as one instanced mesh to a piece and species") {

    ButterfliesParams p;
    p.count = 9;
    p.species = {ButterflySpecies::Peacock, ButterflySpecies::Brimstone};
    Butterflies b(p);
    size_t meshes = 0, rows = 0;
    for (const auto* child : b.children) {
        const auto* mesh = dynamic_cast<const InstancedMesh*>(child);
        REQUIRE(mesh);
        ++meshes;
        rows += mesh->count();
    }
    CHECK(meshes == 2 * ButterflyBody::count);
    CHECK(rows == 9 * ButterflyBody::count);
}

TEST_CASE("The meadow's plants tell where their flowers are") {

    using vegetation::WildPlant;
    for (const auto plant : {WildPlant::Daisy, WildPlant::Buttercup, WildPlant::Clover, WildPlant::Cranesbill, WildPlant::CowParsley, WildPlant::Fireweed}) {
        const auto flowers = vegetation::wildPlantFlowers(plant, 2);
        REQUIRE_FALSE(flowers.empty());
        const auto geometry = vegetation::makeWildPlant(plant, 2, 0);
        const auto& at = floats(*geometry, "position");
        for (const auto& flower : flowers) {
            CHECK_THAT(flower.normal.length(), WithinAbs(1.f, 0.01f));
            // Right by some of the plant's own surface.
            float near = 1e9f;
            for (size_t i = 0; i < at.size(); i += 3) near = std::min(near, flower.position.distanceTo({at[i], at[i + 1], at[i + 2]}));
            CHECK(near < 0.012f);
        }
    }
    CHECK(vegetation::wildPlantFlowers(WildPlant::Grass, 1).empty());
}
