#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/fauna/Flock.hpp"
#include "threepp/extras/fauna/Gull.hpp"
#include "threepp/objects/LOD.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace threepp;
using namespace threepp::fauna;
using Catch::Matchers::WithinAbs;

namespace {

    BirdPose gliding() {

        BirdPose p;
        p.flapWeight = 0.f;
        return p;
    }

    BirdPose standing() {

        BirdPose p = gliding();
        p.perchFold = 1.f;
        p.legExtend = 1.f;
        return p;
    }

    std::vector<BufferGeometry*> parts(const GullBody::Level& level) {

        std::vector<BufferGeometry*> out{level.plumage.get()};
        if (level.bare) out.push_back(level.bare.get());
        return out;
    }

    size_t triangles(const GullBody::Level& level) {

        size_t n = 0;
        for (auto* g : parts(level)) n += static_cast<size_t>(g->getIndex()->count()) / 3;
        return n;
    }

    // The skin of a level in a pose, as the renderers make it.
    std::vector<Vector3> skinned(const GullBody& body, const GullBody::Level& level, const BirdPose& pose) {

        const auto bones = poseGull(body.rig, pose, gullKinematics());
        std::vector<Vector3> out;
        for (auto* g : parts(level)) {
            const auto& at = g->getAttribute<float>("position")->array();
            const auto& bone = g->getAttribute<float>("skinIndex")->array();
            const auto& weight = g->getAttribute<float>("skinWeight")->array();
            for (size_t v = 0; v < at.size() / 3; ++v) {
                const Vector3 p(at[3 * v], at[3 * v + 1], at[3 * v + 2]);
                Vector3 q;
                for (size_t k = 4 * v; k < 4 * v + 4; ++k) {
                    if (weight[k] <= 0.f) continue;
                    const auto b = static_cast<size_t>(bone[k]);
                    q += (p - body.rig.rest[b]).applyMatrix4(bones[b]) * weight[k];
                }
                out.push_back(q);
            }
        }
        return out;
    }

    Box3 box(const std::vector<Vector3>& points) {

        Box3 b;
        for (const auto& p : points) b.expandByPoint(p);
        return b;
    }

    // What a renderer does with the LODs it meets.
    void look(Object3D& from, Camera& camera) {

        from.traverseVisible([&](Object3D& o) {
            if (auto* lod = dynamic_cast<LOD*>(&o)) lod->update(camera);
        });
    }

    int bodiesShown(const Flock& flock) {

        int n = 0;
        for (const Object3D* c : flock.children) n += c->visible && dynamic_cast<const Gull*>(c) ? 1 : 0;
        return n;
    }

}// namespace

TEST_CASE("Every gull shares one body, thinned at both levels") {

    const auto body = gullBody();
    CHECK(body == gullBody());
    for (const auto& level : body->levels) CHECK(triangles(level) < level.made * 4 / 5);
    CHECK(triangles(body->levels[1]) * 4 < triangles(body->levels[0]));
}

TEST_CASE("The skin is held by bones the rig has, with weights that sum to one") {

    const auto body = gullBody();
    for (const auto& level : body->levels) {
        for (auto* g : parts(level)) {
            const auto& bone = g->getAttribute<float>("skinIndex")->array();
            const auto& weight = g->getAttribute<float>("skinWeight")->array();
            REQUIRE(bone.size() == weight.size());
            float off = 0.f, least = 0.f, most = 0.f;
            for (size_t v = 0; v < weight.size(); v += 4) {
                off = std::max(off, std::abs(weight[v] + weight[v + 1] + weight[v + 2] + weight[v + 3] - 1.f));
                for (size_t k = v; k < v + 4; ++k) least = std::min(least, bone[k]), most = std::max(most, bone[k]);
            }
            CHECK(off < 1e-4f);
            CHECK(least >= 0.f);
            CHECK(most < static_cast<float>(GullRig::count));
        }
    }
}

TEST_CASE("The levels take up the same room, spread and folded, inside the bounds they are culled by") {

    const auto body = gullBody();
    std::vector<Vector3> spans;
    for (const auto& pose : {gliding(), standing()}) {
        const auto fine = skinned(*body, body->levels[0], pose), coarse = skinned(*body, body->levels[1], pose);
        const Box3 a = box(fine), b = box(coarse);
        CHECK(a.min().distanceTo(b.min()) < 0.012f);
        CHECK(a.max().distanceTo(b.max()) < 0.012f);
        float farthest = 0.f;
        for (const auto& p : fine) farthest = std::max(farthest, p.length());
        CHECK(farthest < body->levels[0].plumage->boundingSphere->radius);
        spans.push_back(a.max() - a.min());
    }
    CHECK_THAT(spans[0].x, WithinAbs(1.40f, 0.10f));// a herring gull's span
    CHECK(spans[1].x < 0.20f);                      // and its breadth with the wings on its flanks
}

TEST_CASE("A long lens keeps the fine level from farther off, and nothing changes nearer than four metres") {

    const auto gull = Gull::create();
    gull->pose(gliding());
    gull->updateMatrixWorld(true);
    const auto level = [&](float distance, float fov) {
        PerspectiveCamera camera(fov, 1.5f, 0.1f, 500.f);
        camera.position.z = distance;
        camera.updateMatrixWorld(true);
        look(*gull, camera);
        return gull->level();
    };
    CHECK(level(1.f, 60.f) == 0);
    CHECK(level(4.f, 60.f) == 0);
    CHECK(level(20.f, 60.f) == 1);
    CHECK(level(20.f, 10.f) == 0);
    CHECK(level(4.f, 60.f) == 0);
}

TEST_CASE("Only the gulls that look near have bodies of their own") {

    auto params = Flock::Params::herringGull();
    params.birdCount = 6;
    params.perching = false;
    params.home.set(0.f, 15.f, 0.f);
    params.roamRadius = 15.f;
    const auto gulls = Flock::create(params);

    PerspectiveCamera camera(60.f, 1.5f, 0.1f, 2000.f);
    const auto shownFrom = [&](float distance) {
        camera.position.set(0.f, 15.f, distance);
        camera.updateMatrixWorld(true);
        for (int i = 0; i < 4; ++i) {
            look(*gulls, camera);
            gulls->update(1.f / 60.f);
        }
        return bodiesShown(*gulls);
    };
    CHECK(shownFrom(5.f) == 6);
    CHECK(shownFrom(400.f) == 0);
    CHECK(shownFrom(5.f) == 6);

    CHECK(Flock::create()->children.empty());// songbirds have none
}
