
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/math/Box3.hpp"
#include "threepp/math/Line3.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Plane.hpp"
#include "threepp/math/Sphere.hpp"

#include <cmath>

using namespace threepp;
using Catch::Matchers::WithinAbs;

namespace {

    constexpr float eps = 1e-5f;

    void checkVector(const Vector3& v, float x, float y, float z) {
        CHECK_THAT(v.x, WithinAbs(x, eps));
        CHECK_THAT(v.y, WithinAbs(y, eps));
        CHECK_THAT(v.z, WithinAbs(z, eps));
    }

}// namespace

TEST_CASE("normalize scales the constant with the normal") {

    Plane a(Vector3(2, 0, 0), 2);
    a.normalize();

    CHECK_THAT(a.normal.length(), WithinAbs(1.f, eps));
    CHECK_THAT(a.constant, WithinAbs(1.f, eps));
}

TEST_CASE("distanceToPoint is signed, and negate flips it") {

    Plane a(Vector3(0, 1, 0), -2);// y = 2

    CHECK_THAT(a.distanceToPoint({5, 3, 5}), WithinAbs(1.f, eps));
    CHECK_THAT(a.distanceToPoint({5, 0, 5}), WithinAbs(-2.f, eps));
    CHECK_THAT(a.distanceToSphere(Sphere({0, 5, 0}, 1)), WithinAbs(2.f, eps));

    a.negate();
    CHECK_THAT(a.distanceToPoint({5, 3, 5}), WithinAbs(-1.f, eps));
}

TEST_CASE("projectPoint lands on the plane") {

    Vector3 p;

    // the cases of three.js' Plane.tests.js
    Plane(Vector3(1, 0, 0), 0).projectPoint({10, 0, 0}, p);
    checkVector(p, 0, 0, 0);

    Plane(Vector3(0, 1, 0), -1).projectPoint({0, 0, 0}, p);
    checkVector(p, 0, 1, 0);

    // either side of an oblique plane, and a point already on it
    const Plane tilted(Vector3(1, 2, -2).divideScalar(3), 0.75f);
    for (const Vector3& point : {Vector3(4, -3, 7), Vector3(-9, 2, 1), Vector3(0, 0, 0)}) {

        tilted.projectPoint(point, p);
        CHECK_THAT(tilted.distanceToPoint(p), WithinAbs(0.f, eps));
        // it moved along the normal, by its distance to the plane
        CHECK_THAT(p.distanceTo(point), WithinAbs(std::abs(tilted.distanceToPoint(point)), eps));

        Vector3 again;
        tilted.projectPoint(p, again);
        CHECK_THAT(again.distanceTo(p), WithinAbs(0.f, eps));
    }

    // the target may be the point itself
    Vector3 inPlace(3, 8, 3);
    Plane(Vector3(0, 1, 0), -2).projectPoint(inPlace, inPlace);
    checkVector(inPlace, 3, 2, 3);
}

TEST_CASE("intersectLine") {

    const Line3 line(Vector3(-10, 0, 0), Vector3(10, 0, 0));
    Vector3 p;

    Plane(Vector3(1, 0, 0), 0).intersectLine(line, p);
    checkVector(p, 0, 0, 0);

    Plane(Vector3(1, 0, 0), -3).intersectLine(line, p);
    checkVector(p, 3, 0, 0);

    // a line in the plane answers with its start
    Plane(Vector3(0, 1, 0), 0).intersectLine(line, p);
    checkVector(p, -10, 0, 0);

    // past the end of the segment: the target is left alone
    p.set(7, 7, 7);
    Plane(Vector3(1, 0, 0), -11).intersectLine(line, p);
    checkVector(p, 7, 7, 7);

    CHECK(Plane(Vector3(1, 0, 0), -3).intersectsLine(line));
    CHECK_FALSE(Plane(Vector3(1, 0, 0), -11).intersectsLine(line));
}

TEST_CASE("setFromCoplanarPoints and coplanarPoint") {

    Plane a;
    a.setFromCoplanarPoints({2, 0.5f, 0.25f}, {2, -0.5f, 1.25f}, {2, -3.5f, 2.2f});
    checkVector(a.normal, 1, 0, 0);
    CHECK_THAT(a.constant, WithinAbs(-2.f, eps));

    Vector3 p;
    a.coplanarPoint(p);
    CHECK_THAT(a.distanceToPoint(p), WithinAbs(0.f, eps));
}

TEST_CASE("applyMatrix4 and translate move the plane with its points") {

    Plane a(Vector3(1, 0, 0), 0);
    a.applyMatrix4(Matrix4().makeRotationZ(0.5f * 3.14159265f));
    checkVector(a.normal, 0, 1, 0);
    CHECK_THAT(a.constant, WithinAbs(0.f, eps));

    Plane b(Vector3(0, 1, 0), -1);
    b.translate({0, 4, 0});
    CHECK_THAT(b.distanceToPoint({0, 5, 0}), WithinAbs(0.f, eps));
}
