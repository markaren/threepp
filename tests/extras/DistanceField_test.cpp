// How far it is to the nearest surface. The exact answer is held against formulas
// and against trying every point, and the sampled one against the exact one.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/geometry/DistanceField.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/geometries/TorusGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinAbs;

namespace {

    std::mt19937 rng(5);

    Vector3 anywhere(float reach) {
        const auto one = [&] { return reach * (static_cast<float>(rng() % 200001) / 100000.f - 1.f); };
        const float x = one(), y = one(), z = one();
        return {x, y, z};
    }

    // A box about the origin: below zero inside.
    float toBox(const Vector3& p, const Vector3& size) {
        const Vector3 q(std::abs(p.x) - size.x / 2, std::abs(p.y) - size.y / 2, std::abs(p.z) - size.z / 2);
        const Vector3 out(std::max(q.x, 0.f), std::max(q.y, 0.f), std::max(q.z, 0.f));
        return out.length() + std::min(std::max({q.x, q.y, q.z}), 0.f);
    }

    float toTorus(const Vector3& p, float radius, float tube) {
        return std::hypot(std::hypot(p.x, p.y) - radius, p.z) - tube;
    }

}// namespace

TEST_CASE("A closed mesh is a solid, however it is turned and whichever way it is wound") {

    const Vector3 size(.5f, .3f, .8f);
    const auto geometry = BoxGeometry::create(size.x, size.y, size.z);

    Matrix4 placed;
    placed.makeRotationFromQuaternion(Quaternion(.2f, -.5f, .3f, .7f).normalize());
    placed.setPosition(.3f, -.2f, .1f);

    for (const auto& transform : {Matrix4(), placed, Matrix4().makeScale(-1.f, 1.f, 1.f)}) {
        SurfaceSet set;
        set.addGeometry(*geometry, transform);
        auto back = transform;
        back.invert();
        for (int i = 0; i < 3000; ++i) {
            const auto p = anywhere(.8f);
            REQUIRE_THAT(set.distance(p), WithinAbs(toBox(Vector3(p).applyMatrix4(back), size), 2e-6));
        }
    }

    // Unless it is asked not to be.
    SurfaceSet shell;
    shell.addGeometry(*geometry, {}, false);
    CHECK_THAT(shell.distance({0.f, 0.f, 0.f}), WithinAbs(.15f, 1e-6));
}

TEST_CASE("A seam that rounding left open does not let the outside in") {

    // Round its two circles the torus ends at sin(2 pi), and that is not sin(0).
    SurfaceSet torus;
    torus.addGeometry(*TorusGeometry::create(.3f, .1f, 64, 128));
    for (int i = 0; i < 5000; ++i) {
        const auto p = anywhere(.5f);
        REQUIRE_THAT(torus.distance(p), WithinAbs(toTorus(p, .3f, .1f), 5e-4));// the facets
    }

    SurfaceSet ball;
    ball.addGeometry(*SphereGeometry::create(.2f, 64, 48));
    CHECK_THAT(ball.distance({0.f, 0.f, 0.f}), WithinAbs(-.2f, 1e-3));
}

TEST_CASE("Solids that overlap make one, and a sheet has no inside") {

    // As two meshes, where what is nearest to a point inside the one may well be a
    // face of the other, which it is outside of.
    const Vector3 a(.6f, .2f, .2f), b(.2f, .6f, .2f);
    SurfaceSet cross;
    cross.addGeometry(*BoxGeometry::create(a.x, a.y, a.z));
    cross.addGeometry(*BoxGeometry::create(b.x, b.y, b.z));
    for (int i = 0; i < 3000; ++i) {
        const auto p = anywhere(.5f);
        REQUIRE_THAT(cross.distance(p), WithinAbs(std::min(toBox(p, a), toBox(p, b)), 1e-6));
    }

    SurfaceSet sheet;
    sheet.addGeometry(*PlaneGeometry::create(1.f, 1.f));
    CHECK_THAT(sheet.distance({.1f, .2f, .3f}), WithinAbs(.3f, 1e-6));
    CHECK_THAT(sheet.distance({.1f, .2f, -.3f}), WithinAbs(.3f, 1e-6));
    CHECK_THAT(sheet.distance({.8f, 0.f, .4f}), WithinAbs(.5f, 1e-6));
}

TEST_CASE("Points are balls, and none is missed") {

    std::vector<Vector3> points;
    for (int i = 0; i < 2000; ++i) points.push_back(anywhere(1.f));
    SurfaceSet set;
    set.addPoints(points, .02f);
    for (int i = 0; i < 500; ++i) {
        const auto p = anywhere(1.3f);
        float nearest = std::numeric_limits<float>::infinity();
        for (const auto& q : points) nearest = std::min(nearest, p.distanceTo(q));
        REQUIRE_THAT(set.distance(p), WithinAbs(nearest - .02f, 1e-5));
    }

    // Within a distance, when that is all that is wanted.
    CHECK(set.distance({50.f, 0.f, 0.f}, 3.f) == 3.f);
}

TEST_CASE("Objects are taken where they are in the world, the hidden ones not") {

    const auto material = MeshBasicMaterial::create();
    const auto geometry = BoxGeometry::create(.2f, .2f, .2f);
    auto group = Group::create();
    group->position.set(1.f, 0.f, 0.f);
    group->scale.set(2.f, 2.f, 2.f);

    auto mesh = Mesh::create(geometry, material);
    mesh->position.set(0.f, 1.f, 0.f);
    group->add(mesh);

    auto hidden = Mesh::create(geometry, material);
    hidden->visible = false;
    group->add(hidden);

    auto many = InstancedMesh::create(geometry, material, 2);
    many->setMatrixAt(0, Matrix4().setPosition(0.f, 0.f, 2.f));
    many->setMatrixAt(1, Matrix4().setPosition(0.f, 0.f, 3.f));
    group->add(many);

    SurfaceSet set;
    set.addObject(*group);
    CHECK_THAT(set.distance({1.f, 2.f, 0.f}), WithinAbs(-.2f, 1e-5));
    CHECK_THAT(set.distance({1.f, 0.f, 4.f}), WithinAbs(-.2f, 1e-5));
    CHECK_THAT(set.distance({1.f, 0.f, 6.f}), WithinAbs(-.2f, 1e-5));
    CHECK(set.distance({1.f, 0.f, 0.f}) > 1.f);
}

TEST_CASE("A field is the exact distance to within a share of a cell") {

    SurfaceSet set;
    set.addGeometry(*TorusGeometry::create(.3f, .1f, 48, 96));
    set.addGeometry(*BoxGeometry::create(.2f, .2f, .2f), Matrix4().setPosition(.6f, 0.f, 0.f));

    const float cell = .01f;
    const DistanceField field(set, cell, .2f);
    REQUIRE_FALSE(field.empty());
    CHECK(field.bounds().containsBox(set.bounds()));

    std::vector<float> off;
    int turned = 0;
    for (int i = 0; i < 20000; ++i) {
        const auto p = anywhere(.6f);
        if (!field.bounds().containsPoint(p)) continue;
        const float d = field.distance(p), exact = set.distance(p);
        off.push_back(std::abs(d - exact));
        if (std::abs(exact) > cell) CHECK((d < 0.f) == (exact < 0.f));

        // Where it is clear which surface is nearest, going up the gradient gets away
        // from it, as fast as one goes.
        const auto up = field.gradient(p);
        if (std::abs(up.length() - 1.f) > .02f || std::abs(exact) < 2.f * cell) continue;
        const auto on = p + Vector3(up).multiplyScalar(cell);
        if (field.bounds().containsPoint(on)) turned += set.distance(on) - exact < .8f * cell;
    }
    std::ranges::sort(off);
    INFO("median " << off[off.size() / 2] / cell << ", worst " << off.back() / cell << " cells");
    CHECK(off[off.size() / 2] < .02f * cell);
    CHECK(off[off.size() * 99 / 100] < .2f * cell);
    CHECK(off.back() < .9f * cell);
    CHECK(turned < static_cast<int>(off.size() / 50));
}

TEST_CASE("Outside its grid a field promises no more than it knows") {

    const Vector3 size(.4f, .4f, .4f);
    SurfaceSet set;
    set.addGeometry(*BoxGeometry::create(size.x, size.y, size.z));
    const DistanceField field(set, .02f, .1f);
    for (int i = 0; i < 2000; ++i) {
        const auto p = anywhere(3.f);
        if (field.bounds().containsPoint(p)) continue;
        const float d = field.distance(p);
        REQUIRE(d > 0.f);
        REQUIRE(d < toBox(p, size) + 1e-4f);
        REQUIRE(field.gradient(p).dot(p) > 0.f);
    }

    const DistanceField nothing;
    CHECK(nothing.empty());
    CHECK(nothing.distance({1.f, 2.f, 3.f}) == std::numeric_limits<float>::infinity());
}

TEST_CASE("A field can be made of distances from elsewhere, and is made into surfaces") {

    SurfaceSet set;
    set.addGeometry(*SphereGeometry::create(.2f, 64, 48));
    const DistanceField field(set, .02f, .2f);

    const DistanceField again(field.values());
    CHECK(again.distance({.31f, .02f, -.1f}) == field.distance({.31f, .02f, -.1f}));

    const auto offset = marchingCubes(field.values(), .1f);
    REQUIRE_FALSE(offset.empty());
    for (const auto& p : offset.positions) REQUIRE_THAT(p.length(), WithinAbs(.3f, 2e-3));

    auto torn = field.values();
    torn.data.pop_back();
    CHECK_THROWS_AS(DistanceField(torn), std::invalid_argument);
    CHECK_THROWS_AS(DistanceField(SurfaceSet(), .01f), std::invalid_argument);
    CHECK_THROWS_AS(DistanceField(set, 0.f), std::invalid_argument);
    CHECK_THROWS_AS(DistanceField(set, 1e-5f), std::length_error);
}
