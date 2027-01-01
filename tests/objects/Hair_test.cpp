// Hair, solved on the CPU: renderers/vulkan/shaders/hair_kernel.h, which HairSolver runs on the GPU (VulkanHair_test).

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/Hair.hpp"
#include "threepp/objects/Skeleton.hpp"

#include <algorithm>
#include <cmath>
#include <random>

using namespace threepp;

namespace {

    constexpr int   kPoints = 12;
    constexpr float kLength = 0.3f, kRadius = 4e-5f;

    // Hanging from a square of 10 cm, straight down, all carried by bone 0
    Hair::Strands tuft(int count, bool skinned = true) {
        std::mt19937                          rng(1);
        std::uniform_real_distribution<float> at(-0.05f, 0.05f);
        Hair::Strands                         s;
        s.points = kPoints;
        for (int i = 0; i < count; ++i) {
            const float x = at(rng), z = at(rng);
            for (int k = 0; k < kPoints; ++k) {
                s.positions.insert(s.positions.end(), {x, -kLength * float(k) / (kPoints - 1), z});
                s.normals.insert(s.normals.end(), {0.f, 0.f, 1.f});
                if (!skinned) continue;
                s.skinIndex.insert(s.skinIndex.end(), {0, 0, 0, 0});
                s.skinWeight.insert(s.skinWeight.end(), {1.f, 0.f, 0.f, 0.f});
            }
            s.radii.push_back(kRadius);
        }
        return s;
    }

    struct Scene1 {
        std::shared_ptr<Bone>     bone = Bone::create();
        std::shared_ptr<Skeleton> skeleton;
        std::shared_ptr<Hair>     hair;
        PerspectiveCamera         camera{30.f, 1.f, 0.01f, 100.f};

        explicit Scene1(int count = 500) {
            bone->updateMatrixWorld(true);
            skeleton = Skeleton::create({bone});
            hair     = Hair::create(tuft(count));
            hair->bind(skeleton);
            hair->params.breeze = 0.f;
            look(0.5f);
        }
        void look(float distance) {
            camera.position.set(0.f, -0.15f, distance);
            camera.lookAt(Vector3{0.f, -0.15f, 0.f});
            camera.updateMatrixWorld(true);
        }
        void frame(float dt, float pixels = 20000.f) {// so many that every strand is drawn
            bone->updateMatrixWorld(true);
            if (dt > 0.f) hair->step(dt);
            hair->solve(camera, pixels);
        }
        // the middle of the ribbon at a point, and how wide it is
        [[nodiscard]] Vector3 vertex(int i, int k, int side) const {
            const auto& p = hair->geometry()->getAttribute<float>("position")->array();
            const auto  v = static_cast<std::size_t>(2 * (i * kPoints + k) + side) * 3;
            return {p[v], p[v + 1], p[v + 2]};
        }
        [[nodiscard]] Vector3 middle(int i, int k) const { return (vertex(i, k, 0) + vertex(i, k, 1)) * 0.5f; }
        [[nodiscard]] float   width(int i, int k) const { return vertex(i, k, 0).distanceTo(vertex(i, k, 1)); }
    };

}// namespace

TEST_CASE("Hair lies where its bones have it", "[hair]") {

    Scene1 s;
    s.bone->position.set(1.f, 2.f, 3.f);
    s.bone->rotation.y = math::PI / 2;
    s.camera.position.set(1.f, 2.f, 4.f);
    s.camera.updateMatrixWorld(true);
    s.frame(0.f);
    for (int i = 0; i < 500; ++i) {
        const auto root = s.middle(i, 0), tip = s.middle(i, kPoints - 1);
        REQUIRE(root.y == Catch::Approx(2.f).margin(1e-5));
        REQUIRE(tip.y == Catch::Approx(2.f - kLength).margin(1e-5));
        REQUIRE(std::abs(root.x - 1.f) < 0.0501f);
        REQUIRE(std::abs(root.z - 3.f) < 0.0501f);
    }
}

TEST_CASE("Hair stays behind its bones, keeps its length, and comes to rest as it was", "[hair]") {

    Scene1 s;
    s.frame(1.f / 60);
    const auto before = s.middle(7, kPoints - 1);

    float most = 0.f;
    for (int f = 0; f < 30; ++f) {
        s.bone->position.x += 0.02f;// 1.2 m/s, at once
        s.frame(1.f / 60);
        const float behind = before.x + s.bone->position.x - s.middle(7, kPoints - 1).x;
        most               = std::max(most, behind);
        for (int i = 0; i < 500; i += 50) {
            float length = 0.f;
            for (int k = 1; k < kPoints; ++k) length += s.middle(i, k).distanceTo(s.middle(i, k - 1));
            REQUIRE(length == Catch::Approx(kLength).epsilon(0.001));
        }
    }
    CHECK(most > 0.005f);
    CHECK(most < s.hair->params.reach + 1e-3f);

    for (int f = 0; f < 240; ++f) s.frame(1.f / 60);
    CHECK(s.middle(7, kPoints - 1).x == Catch::Approx(before.x + s.bone->position.x).margin(1e-4));

    SECTION("a jump of the bones does not make it swing") {
        s.bone->position.x += 50.f;
        s.frame(1.f / 60);
        CHECK(s.middle(7, kPoints - 1).x == Catch::Approx(before.x + s.bone->position.x).margin(1e-4));
    }
}

TEST_CASE("Hair moves alike at any frame rate", "[hair]") {

    const auto run = [](int rate) {
        Scene1 s;
        s.frame(1.f / rate);
        for (int f = 0; f < rate / 4; ++f) {
            s.bone->position.x += 1.f / rate;
            s.frame(1.f / rate);
        }
        return s.bone->position.x - s.middle(3, kPoints - 1).x;
    };
    CHECK(run(120) == Catch::Approx(run(60)).margin(0.003));
    CHECK(run(120) == Catch::Approx(run(40)).margin(0.004));
}

TEST_CASE("Hair that is far away is drawn with fewer strands that cover as much", "[hair]") {

    Scene1     s(4000);
    const auto covered = [&] {// the width of all of them together, at their middle
        float sum = 0.f;
        for (int i = 0; i < static_cast<int>(s.hair->drawnCount()); ++i) sum += s.width(i, kPoints / 2);
        return sum;
    };
    s.look(0.3f);
    s.frame(0.f, 4000.f);
    const float all = covered();
    CHECK(s.hair->drawnCount() == 4000);
    CHECK(all == Catch::Approx(4000 * 2 * kRadius * s.hair->params.width).epsilon(0.01));

    std::size_t last = 4000;
    for (const float distance : {2.f, 5.f, 12.f}) {
        s.look(distance);
        s.frame(0.f, 1000.f);
        CHECK(s.hair->drawnCount() < last);
        CHECK(covered() == Catch::Approx(all).epsilon(0.02));
        CHECK(s.hair->geometry()->drawRange.count == static_cast<int>(s.hair->drawnCount()) * (kPoints - 1) * 6);
        last = s.hair->drawnCount();
    }
}

TEST_CASE("Hair stays out of a ball", "[hair]") {

    Scene1 s;
    s.hair->balls.push_back({0, {0.f, -0.3f, 0.f}, 0.08f});
    for (int f = 0; f < 10; ++f) s.frame(1.f / 60);
    for (int i = 0; i < 500; ++i) {
        // pushed out, and then drawn at its own length from the point above: a little of the push is lost
        REQUIRE(s.middle(i, kPoints - 1).distanceTo({0.f, -0.3f, 0.f}) > 0.06f);
    }
}

TEST_CASE("Hair hangs from its bones wherever its object is", "[hair]") {

    Scene1 a, b;
    b.hair->position.set(0.4f, -3.f, 1.f);
    b.hair->rotation.set(0.5f, 1.f, 0.2f);
    b.hair->scale.set(2.f, 2.f, 2.f);
    b.hair->updateMatrixWorld(true);
    for (int f = 0; f < 5; ++f) {
        for (auto* s : {&a, &b}) {
            s->bone->position.x += 0.02f;
            s->frame(1.f / 60);
        }
    }
    for (int i = 0; i < 500; i += 20) {
        for (const int k : {0, kPoints / 2, kPoints - 1}) {
            const auto p = a.vertex(i, k, 1), q = b.vertex(i, k, 1).applyMatrix4(*b.hair->matrixWorld);
            REQUIRE(p.distanceTo(q) < 1e-5f);
        }
    }
}

TEST_CASE("Hair without a skeleton goes with its object, and a copy is its own", "[hair]") {

    PerspectiveCamera camera(30.f, 1.f, 0.01f, 100.f);
    camera.position.z = 1.f;
    camera.updateMatrixWorld(true);
    auto hair = Hair::create(tuft(200, false));
    hair->position.set(0.f, 5.f, 0.f);
    hair->updateMatrixWorld(true);
    hair->step(1.f / 60);
    hair->solve(camera, 1000.f);
    const auto& p = hair->geometry()->getAttribute<float>("position")->array();
    CHECK(p[1] == Catch::Approx(0.f).margin(1e-5));// in its own coordinates

    const auto copy = hair->clone<Hair>();
    REQUIRE(copy);
    CHECK(copy->strandCount() == 200);
    CHECK(copy->geometry() != hair->geometry());
    CHECK(copy->type() == "Hair");
}

TEST_CASE("Hair turns down arrays that do not fit", "[hair]") {

    auto s = tuft(10);
    s.radii.pop_back();
    CHECK_THROWS_AS(Hair::create(s), std::invalid_argument);
    s = tuft(10);
    s.points = 7;
    CHECK_THROWS_AS(Hair::create(s), std::invalid_argument);
    s = tuft(10);
    s.skinIndex[0] = 3;
    const auto hair = Hair::create(s);
    CHECK_THROWS_AS(hair->bind(Skeleton::create({Bone::create()})), std::invalid_argument);
}
