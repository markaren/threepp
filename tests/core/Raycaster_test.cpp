
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/core/Raycaster.hpp"
#include "threepp/geometries/CylinderGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/geometries/TorusKnotGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Line.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/objects/Sprite.hpp"

#include <cmath>
#include <limits>
#include <random>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinAbs;

namespace {

    auto getSphere() {

        return Mesh::create(SphereGeometry::create(1, 100, 100));
    }

    auto getObjectsToCheck() {
        std::vector<std::shared_ptr<Object3D>> objects;

        auto sphere1 = getSphere();
        sphere1->position.set(0, 0, -10);
        sphere1->name = "1";
        objects.emplace_back(sphere1);

        auto sphere11 = getSphere();
        sphere11->position.set(0, 0, 1);
        sphere11->name = "11";
        sphere1->add(sphere11);

        auto sphere12 = getSphere();
        sphere12->position.set(0, 0, -1);
        sphere12->name = "12";
        sphere1->add(sphere12);

        auto sphere2 = getSphere();
        sphere2->position.set(-5, 0, -5);
        sphere2->name = "2";
        objects.emplace_back(sphere2);

        for (auto& o : objects) {

            o->updateMatrixWorld();
        }

        return objects;
    }

    Raycaster getRaycaster() {

        return Raycaster(
                Vector3(0, 0, 0),
                Vector3(0, 0, -1),
                1,
                100);
    }

    bool isRayDirectionAgainstReferenceVector(const Vector3& rayDirection, const Vector3& refVector) {

        const auto tolerance = std::numeric_limits<float>::epsilon();
        return std::abs(refVector.x - rayDirection.x) <= tolerance && std::abs(refVector.y - rayDirection.y) <= tolerance && std::abs(refVector.z - rayDirection.z) <= tolerance;
    }

    // One triangle in the z = -5 plane, in front of a ray down -Z from the origin.
    std::shared_ptr<BufferGeometry> triangleAhead() {

        auto geometry = BufferGeometry::create();
        geometry->setAttribute("position", FloatBufferAttribute::create(std::vector<float>{-1, -1, -5, 1, -1, -5, 0, 1, -5}, 3));

        return geometry;
    }

    std::shared_ptr<Material> doubleSided() {

        auto material = MeshBasicMaterial::create();
        material->side = Side::Double;

        return material;
    }
}// namespace


TEST_CASE("set") {
    Vector3 origin(0, 0, 0);
    Vector3 direction(0, 0, -1);
    Raycaster a(origin.clone(), direction.clone());

    CHECK(a.ray.origin == origin);
    CHECK(a.ray.direction == direction);

    origin.set(1, 1, 1);
    direction.set(-1, 0, 0);
    a.set(origin, direction);

    CHECK(a.ray.origin == origin);
    CHECK(a.ray.direction == direction);
}

TEST_CASE("setFromCamera (Perspective)") {
    Raycaster raycaster;
    const auto& rayDirection = raycaster.ray.direction;
    PerspectiveCamera camera(90, 1, 1, 1000);

    raycaster.setFromCamera({0,
                             0},
                            camera);
    CHECK_THAT(rayDirection.x, Catch::Matchers::WithinRel(0.));
    CHECK_THAT(rayDirection.y, Catch::Matchers::WithinRel(0.));
    CHECK_THAT(rayDirection.z, Catch::Matchers::WithinRel(-1.));

    const float step = 0.1;

    for (float x = -1; x <= 1; x += step) {

        for (float y = -1; y <= 1; y += step) {

            raycaster.setFromCamera({x,
                                     y},
                                    camera);

            auto refVector = Vector3(x, y, -1).normalize();

            CHECK(isRayDirectionAgainstReferenceVector(rayDirection, refVector));
        }
    }
}

TEST_CASE("intersectObject") {
    auto raycaster = getRaycaster();
    auto objectsToCheck = getObjectsToCheck();

    CHECK(raycaster.intersectObject(*objectsToCheck[0], false).size() == 1);

    CHECK(raycaster.intersectObject(*objectsToCheck[0], true).size() == 3);

    auto intersections = raycaster.intersectObject(*objectsToCheck[0]);
    for (auto i = 0; i < intersections.size() - 1; i++) {

        CHECK(intersections[i].distance <= intersections[i + 1].distance);
    }
}

TEST_CASE("intersectObjects") {
    auto raycaster = getRaycaster();
    auto objectsToCheck = getObjectsToCheck();

    std::vector<Object3D*> refVector;
    for (auto& o : objectsToCheck) {
        refVector.emplace_back(o.get());
    }

    CHECK(raycaster.intersectObjects(refVector, false).size() == 1);

    CHECK(raycaster.intersectObjects(refVector, true).size() == 3);

    auto intersections = raycaster.intersectObjects(refVector);
    for (auto i = 0; i < intersections.size() - 1; i++) {

        CHECK(intersections[i].distance <= intersections[i + 1].distance);
    }
}

TEST_CASE("setFromCamera (Orthographic)") {
    Raycaster raycaster;
    const auto& rayOrigin = raycaster.ray.origin;
    const auto& rayDirection = raycaster.ray.direction;
    OrthographicCamera camera(-1, 1, 1, -1, 0, 1000);
    Vector3 expectedOrigin(0, 0, 0);
    Vector3 expectedDirection(0, 0, -1);

    raycaster.setFromCamera({0,
                             0},
                            camera);
    CHECK(rayOrigin == expectedOrigin);
    CHECK(rayDirection == expectedDirection);
}

TEST_CASE("Line intersection threshold") {
    auto raycaster = getRaycaster();
    std::vector points{Vector3(-2, -10, -5), Vector3(-2, 10, -5)};
    auto geometry = BufferGeometry::create();
    geometry->setFromPoints(points);
    auto line = Line::create(geometry, nullptr);

    raycaster.params.lineThreshold = 1.999f;
    CHECK(raycaster.intersectObject(*line).empty());

    raycaster.params.lineThreshold = 2.001f;
    CHECK(raycaster.intersectObject(*line).size() == 1);
}

TEST_CASE("Points intersection threshold") {
    auto raycaster = getRaycaster();
    std::vector coordinates{Vector3(-2, 0, -5)};
    auto geometry = BufferGeometry::create();
    geometry->setFromPoints(coordinates);
    auto points = Points::create(geometry, nullptr);

    raycaster.params.pointsThreshold = 1.999f;
    CHECK(raycaster.intersectObject(*points).empty());

    raycaster.params.pointsThreshold = 2.001f;
    CHECK(raycaster.intersectObject(*points).size() == 1);
}

TEST_CASE("Points intersection reports the closest point on the ray in world space") {
    auto raycaster = getRaycaster();
    std::vector coordinates{Vector3(-1, 0, -3)};
    auto geometry = BufferGeometry::create();
    geometry->setFromPoints(coordinates);
    auto points = Points::create(geometry, nullptr);
    points->position.set(0.5f, 0, -2);// the point is at (-0.5, 0, -5) in the world
    points->updateMatrixWorld();

    raycaster.params.pointsThreshold = 1.f;
    const auto hits = raycaster.intersectObject(*points);

    REQUIRE(hits.size() == 1);
    CHECK(hits[0].object == points.get());
    CHECK(hits[0].index == 0);
    // not the point itself, and not the origin: where the ray passes closest to it
    CHECK_THAT(hits[0].point.x, WithinAbs(0.f, 1e-5f));
    CHECK_THAT(hits[0].point.y, WithinAbs(0.f, 1e-5f));
    CHECK_THAT(hits[0].point.z, WithinAbs(-5.f, 1e-5f));
    CHECK_THAT(hits[0].distance, WithinAbs(5.f, 1e-5f));
}

TEST_CASE("a sprite is skipped when the raycaster has no camera") {
    auto scene = Object3D::create();

    auto sprite = Sprite::create();
    sprite->position.set(0, 0, -3);
    scene->add(sprite);

    auto sphere = getSphere();
    sphere->position.set(0, 0, -10);
    scene->add(sphere);

    scene->updateMatrixWorld();

    // a ray from an origin and a direction has no camera
    auto raycaster = getRaycaster();
    REQUIRE(raycaster.camera == nullptr);

    std::vector<Intersection> hits;
    REQUIRE_NOTHROW(hits = raycaster.intersectObject(*scene, true));

    // the sprite is left out; the rest of the scene is still picked
    REQUIRE(hits.size() == 1);
    CHECK(hits[0].object == sphere.get());
}

TEST_CASE("a sprite is picked when the raycaster has a camera") {
    PerspectiveCamera camera(90, 1, 0.1f, 100);
    camera.updateMatrixWorld();

    auto sprite = Sprite::create();
    sprite->position.set(0, 0, -3);
    sprite->updateMatrixWorld();

    Raycaster raycaster;
    raycaster.setFromCamera({0, 0}, camera);

    const auto hits = raycaster.intersectObject(*sprite);

    REQUIRE(hits.size() == 1);
    CHECK(hits[0].object == sprite.get());
    CHECK_THAT(hits[0].distance, WithinAbs(3.f, 1e-3f));
}

TEST_CASE("a draw range that ends inside a triangle leaves that triangle out") {
    // the same triangle twice; [0, 4) holds the first and one entry of the second
    auto geometry = triangleAhead();
    geometry->setIndex(std::vector<unsigned int>{0, 1, 2, 0, 1, 2});
    geometry->setDrawRange(0, 4);

    auto mesh = Mesh::create(geometry, doubleSided());
    mesh->updateMatrixWorld();

    auto raycaster = getRaycaster();
    const auto hits = raycaster.intersectObject(*mesh);

    REQUIRE(hits.size() == 1);
    CHECK(hits[0].faceIndex == 0);
}

TEST_CASE("an index count that is not a multiple of three leaves the stray entry out") {
    auto geometry = triangleAhead();
    geometry->setIndex(std::vector<unsigned int>{0, 1, 2, 0});

    auto mesh = Mesh::create(geometry, doubleSided());
    mesh->updateMatrixWorld();

    auto raycaster = getRaycaster();
    const auto hits = raycaster.intersectObject(*mesh);

    REQUIRE(hits.size() == 1);
    CHECK(hits[0].faceIndex == 0);
}

TEST_CASE("a vertex count that is not a multiple of three leaves the stray vertices out") {
    // one triangle and two more vertices
    auto geometry = BufferGeometry::create();
    geometry->setAttribute("position", FloatBufferAttribute::create(std::vector<float>{-1, -1, -5, 1, -1, -5, 0, 1, -5, 2, 2, -5, 3, 3, -5}, 3));

    auto mesh = Mesh::create(geometry, doubleSided());
    mesh->updateMatrixWorld();

    auto raycaster = getRaycaster();
    const auto hits = raycaster.intersectObject(*mesh);

    REQUIRE(hits.size() == 1);
    CHECK(hits[0].faceIndex == 0);
}

TEST_CASE("a group that runs past the index is cut at the index") {
    auto geometry = triangleAhead();
    geometry->setIndex(std::vector<unsigned int>{0, 1, 2});
    geometry->addGroup(0, 300, 1);

    auto mesh = Mesh::create(geometry, std::vector<std::shared_ptr<Material>>{doubleSided(), doubleSided()});
    mesh->updateMatrixWorld();

    auto raycaster = getRaycaster();
    const auto hits = raycaster.intersectObject(*mesh);

    REQUIRE(hits.size() == 1);
    CHECK(hits[0].faceIndex == 0);
    CHECK(hits[0].face->materialIndex == 1u);
}

TEST_CASE("a group without a material is not hit") {

    // Three groups, side, top and bottom, and materials for two of them. The
    // renderer leaves the bottom out.
    std::shared_ptr<BufferGeometry> geometry = CylinderGeometry::create(1.f, 1.f, 2.f, 16);
    SECTION("indexed") {}
    SECTION("not indexed") { geometry = geometry->toNonIndexed(); }
    REQUIRE(geometry->groups.size() == 3);

    const auto side = MeshBasicMaterial::create();
    const auto top = MeshBasicMaterial::create();
    const std::vector<std::vector<std::shared_ptr<Material>>> lists{{side, top}, {side, top, nullptr}};

    for (const auto& materials : lists) {

        INFO(materials.size() << " places in the list");
        const auto mesh = Mesh::create(geometry, materials);
        mesh->updateMatrixWorld();

        Raycaster below({0.3f, -5.f, 0.2f}, {0.f, 1.f, 0.f});
        CHECK(below.intersectObject(*mesh).empty());

        Raycaster above({0.3f, 5.f, 0.2f}, {0.f, -1.f, 0.f});
        const auto hits = above.intersectObject(*mesh);
        REQUIRE(hits.size() == 1);
        CHECK(hits.front().face->materialIndex == 1u);
    }
}

TEST_CASE("an indexed mesh without a position attribute is skipped") {
    auto geometry = BufferGeometry::create();
    geometry->setIndex(std::vector<unsigned int>{0, 1, 2});

    auto mesh = Mesh::create(geometry, doubleSided());
    mesh->updateMatrixWorld();

    // a geometry with no positions has an empty bounding sphere, which does not
    // turn this ray away
    auto raycaster = getRaycaster();
    std::vector<Intersection> hits;
    REQUIRE_NOTHROW(hits = raycaster.intersectObject(*mesh));
    CHECK(hits.empty());
}

TEST_CASE("a mesh is hit where testing every triangle says it is") {
    // raycast() turns most triangles away by a quicker test, which must not cost a
    // hit: not at a corner or on an edge, where rounding decides, nor from afar.
    std::mt19937 random{7};
    std::uniform_real_distribution<float> within{-1.f, 1.f};
    const auto anywhere = [&] { return Vector3{within(random), within(random), within(random)}; };

    const auto indexed = TorusKnotGeometry::create(0.7f, 0.25f, 48, 8);

    size_t total = 0;
    for (const auto& geometry : {std::shared_ptr<BufferGeometry>(indexed), indexed->toNonIndexed()}) {

        const auto* position = geometry->getAttribute<float>("position");
        const auto* index = geometry->getIndex();
        const int entries = index ? index->count() : position->count();
        const int half = entries / 6 * 3;
        geometry->addGroup(0, half, 0);// for the pair of materials
        geometry->addGroup(half, entries - half, 1);

        const auto corner = [&](int entry) {
            Vector3 v;
            position->setFromBufferAttribute(v, index ? index->getX(entry) : entry);
            return v;
        };

        for (const auto& sides : std::vector<std::vector<Side>>{{Side::Front}, {Side::Back}, {Side::Double}, {Side::Front, Side::Back}}) {

            std::vector<std::shared_ptr<Material>> materials;
            for (const auto side : sides) {
                materials.emplace_back(MeshBasicMaterial::create());
                materials.back()->side = side;
            }
            auto mesh = Mesh::create(geometry, materials);
            mesh->rotation.set(0.4f, 1.1f, -0.3f);
            mesh->scale.set(1.f, 2.f, 0.5f);
            mesh->updateMatrixWorld();
            const Matrix4 toLocal = Matrix4().copy(*mesh->matrixWorld).invert();

            for (int i = 0; i < 300; ++i) {

                // at a corner, at the middle of an edge, or anywhere
                const int entry = static_cast<int>(random() % static_cast<unsigned>(entries / 3)) * 3;
                Vector3 target = i % 3 == 0 ? anywhere() : corner(entry);
                if (i % 3 == 2) target.add(corner(entry + 1)).multiplyScalar(0.5f);
                target.applyMatrix4(*mesh->matrixWorld);
                const Vector3 origin = target + anywhere().normalize() * (i % 2 == 0 ? 3.f : 3000.f);

                Raycaster raycaster(origin, (target - origin).normalize());
                Ray ray;
                ray.copy(raycaster.ray).applyMatrix4(toLocal);

                std::vector<int> expected;
                for (int face = 0; face < entries / 3; ++face) {
                    const auto a = corner(face * 3), b = corner(face * 3 + 1), c = corner(face * 3 + 2);
                    const auto side = sides.size() > 1 && face * 3 >= half ? sides[1] : sides[0];
                    Vector3 point;
                    const bool hit = (side == Side::Back ? ray.intersectTriangle(c, b, a, true, point)
                                                         : ray.intersectTriangle(a, b, c, side == Side::Front, point))
                                             .has_value();
                    if (hit) expected.emplace_back(face);
                }

                std::vector<Intersection> hits;
                mesh->raycast(raycaster, hits);
                std::vector<int> found;
                for (const auto& hit : hits) found.emplace_back(hit.faceIndex.value());

                REQUIRE(found == expected);
                total += found.size();
            }
        }
    }
    CHECK(total > 2000);// the rays did meet something
}
