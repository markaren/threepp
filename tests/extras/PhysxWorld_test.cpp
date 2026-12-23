// PhysxWorld's Mesh-based add* overloads: pose from the FULL ancestor chain,
// bounds from the WORLD scale. Regression tests for the parented-mesh bugs
// where a stale parent matrixWorld placed the body at local coordinates, and
// where add()/addStatic() dropped the decomposed scale from inferred
// primitives entirely.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/physx/Joint.hpp"
#include "threepp/extras/physx/PhysxWorld.hpp"

#include "threepp/core/BufferAttribute.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/CylinderGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinAbs;

namespace {

    // The bug's natural habitat: build the graph, add the body, never render.
    // No scene.updateMatrixWorld() anywhere — the add* overloads must refresh
    // the ancestor chain themselves.
    struct ParentedMesh {
        Scene scene;
        std::shared_ptr<Group> parent;
        std::shared_ptr<Mesh> mesh;
    };

    ParentedMesh makeParented(const std::shared_ptr<BufferGeometry>& geometry,
                              const Vector3& parentScale = Vector3(1.f, 1.f, 1.f)) {

        ParentedMesh out;
        out.parent = Group::create();
        out.parent->position.set(5.f, 0.f, 3.f);
        out.parent->scale.copy(parentScale);
        out.scene.add(out.parent);

        out.mesh = Mesh::create(geometry, MeshBasicMaterial::create());
        out.mesh->position.set(0.f, 4.f, 0.f);
        out.parent->add(out.mesh);
        return out;
    }

    Vector3 sizeOf(const ::physx::PxBounds3& b) {
        return {b.maximum.x - b.minimum.x, b.maximum.y - b.minimum.y, b.maximum.z - b.minimum.z};
    }

}// namespace


TEST_CASE("add() places the body from the full ancestor chain", "[physx]") {

    auto s = makeParented(BoxGeometry::create(1.f, 1.f, 1.f));

    PhysxWorld world;
    auto* body = world.add(*s.mesh, 1.f);
    REQUIRE(body);

    const auto pose = body->getGlobalPose();
    CHECK_THAT(pose.p.x, WithinAbs(5.f, 1e-3));
    CHECK_THAT(pose.p.y, WithinAbs(4.f, 1e-3));
    CHECK_THAT(pose.p.z, WithinAbs(3.f, 1e-3));
}

TEST_CASE("add() applies the world scale to an inferred primitive", "[physx]") {

    auto s = makeParented(BoxGeometry::create(1.f, 1.f, 1.f), Vector3(2.f, 2.f, 2.f));

    PhysxWorld world;
    auto* body = world.add(*s.mesh, 1.f);
    REQUIRE(body);

    // getWorldBounds inflates by 1.01 by default; 0.1 absolute tolerance
    // comfortably covers that while still catching an unscaled 1 m box.
    const auto size = sizeOf(body->getWorldBounds());
    CHECK_THAT(size.x, WithinAbs(2.f, 0.1f));
    CHECK_THAT(size.y, WithinAbs(2.f, 0.1f));
    CHECK_THAT(size.z, WithinAbs(2.f, 0.1f));
}

TEST_CASE("addDynamicConvex under a transformed parent", "[physx]") {

    // Not a Box/Sphere/Capsule: the convex-hull path a complex mesh takes.
    auto s = makeParented(CylinderGeometry::create(0.5f, 0.5f, 1.f), Vector3(2.f, 2.f, 2.f));

    PhysxWorld world;
    auto* body = world.addDynamicConvex(*s.mesh, 1000.f);
    REQUIRE(body);

    // The 2x parent scale also scales the child's local (0,4,0) offset.
    const auto pose = body->getGlobalPose();
    CHECK_THAT(pose.p.x, WithinAbs(5.f, 1e-3));
    CHECK_THAT(pose.p.y, WithinAbs(8.f, 1e-3));
    CHECK_THAT(pose.p.z, WithinAbs(3.f, 1e-3));

    const auto size = sizeOf(body->getWorldBounds());
    CHECK_THAT(size.y, WithinAbs(2.f, 0.1f));
}

namespace {

    // The largest distance from a vertex of the body's hulls to the nearest vertex
    // that is drawn: 0 when the object is shown where its collider is.
    float distanceToShown(::physx::PxRigidActor& body, Object3D& shown) {

        std::vector<Vector3> drawn;
        shown.updateWorldMatrix(true, true);
        shown.traverseType<Mesh>([&](Mesh& mesh) {
            const auto* positions = mesh.geometry()->getAttribute<float>("position");
            for (unsigned i = 0; i < positions->count(); ++i) {
                drawn.emplace_back(positions->getX(i), positions->getY(i), positions->getZ(i)).applyMatrix4(*mesh.matrixWorld);
            }
        });

        float largest = 0.f;
        std::vector<::physx::PxShape*> shapes(body.getNbShapes());
        body.getShapes(shapes.data(), body.getNbShapes());
        for (const auto* shape : shapes) {
            const auto& hull = static_cast<const ::physx::PxConvexMeshGeometry&>(shape->getGeometry());
            const auto pose = body.getGlobalPose() * shape->getLocalPose();
            for (unsigned i = 0; i < hull.convexMesh->getNbVertices(); ++i) {
                const auto v = pose.transform(hull.scale.transform(hull.convexMesh->getVertices()[i]));
                float nearest = 1e9f;
                for (const auto& d : drawn) nearest = std::min(nearest, d.distanceTo(Vector3(v.x, v.y, v.z)));
                largest = std::max(largest, nearest);
            }
        }
        return largest;
    }

    // A tapered cylinder away from its origin: no mirror image or half turn of it
    // looks like another.
    std::shared_ptr<Mesh> lopsided() {

        auto geometry = CylinderGeometry::create(0.1f, 0.4f, 0.9f, 7);
        geometry->translate(0.3f, 0.2f, 0.1f);
        return Mesh::create(geometry, MeshBasicMaterial::create());
    }

}// namespace

TEST_CASE("A mirrored hull has a mass, and is shown where its body is", "[physx]") {

    const bool onParent = GENERATE(false, true);
    const int signs = GENERATE(range(0, 8));
    CAPTURE(onParent, signs);

    Scene scene;
    auto parent = Group::create();
    auto mesh = lopsided();
    scene.add(parent);
    parent->add(mesh);
    mesh->rotation.set(0.3f, 0.5f, 0.2f);
    mesh->position.y = 1.5f;
    (onParent ? static_cast<Object3D&>(*parent) : *mesh)
            .scale.set(signs & 1 ? -1.f : 1.f, signs & 2 ? -1.f : 1.f, signs & 4 ? -1.f : 1.f);
    if (onParent && signs & 2) mesh->position.y = -1.5f;

    PhysxWorld world;
    auto floor = Mesh::create(BoxGeometry::create(20.f, 1.f, 20.f), MeshBasicMaterial::create());
    floor->position.y = -0.5f;
    world.addStatic(*floor);

    auto* body = world.addDynamicConvex(*mesh, 1000.f);
    REQUIRE(body);
    // Without one the first contact writes into foreign memory.
    REQUIRE(body->getMass() > 100.f);
    CHECK(distanceToShown(*body, *mesh) < 1e-3f);

    for (int i = 0; i < 180; ++i) world.step(1.f / 60.f);
    CHECK(distanceToShown(*body, *mesh) < 1e-3f);
    const auto lowest = body->getWorldBounds(1.f).minimum.y;
    CHECK_THAT(lowest, WithinAbs(0.f, 0.15f));
}

TEST_CASE("A compound takes mirrored parts", "[physx]") {

    PhysxWorld world;
    auto mesh = lopsided();
    const auto* positions = mesh->geometry()->getAttribute<float>("position");
    auto* hull = world.cookConvexHull(positions->array().data(), positions->count());
    REQUIRE(hull);

    const auto massOf = [&](const Vector3& scale) {
        auto* body = world.addCompound(::physx::PxTransform(::physx::PxIdentity),
                                       {{hull, ::physx::PxTransform(::physx::PxIdentity), scale}}, true, 1000.f);
        return body ? static_cast<::physx::PxRigidDynamic*>(body)->getMass() : 0.f;
    };
    const float mass = massOf({2.f, 1.f, 1.f});
    CHECK(mass > 100.f);
    CHECK_THAT(massOf({1.f, -2.f, 1.f}), WithinAbs(mass, mass * 1e-3f));
    CHECK_THAT(massOf({-1.f, -1.f, -2.f}), WithinAbs(mass, mass * 1e-3f));
    hull->release();

    // Flat, a mesh has no rotation for a body to start from.
    mesh->scale.y = 0.f;
    CHECK(world.addDynamicConvex(*mesh, 1000.f) == nullptr);
}

TEST_CASE("A hinge drive turns the way the joint reads", "[physx][joint]") {

    const bool swapped = GENERATE(false, true);
    CAPTURE(swapped);

    PhysxWorld::Settings settings;
    settings.gravity.set(0.f, 0.f, 0.f);
    PhysxWorld world(settings);
    auto wheel = Mesh::create(BoxGeometry::create(1.f, 1.f, 1.f), MeshBasicMaterial::create());
    auto* body = world.add(*wheel, 1.f);
    REQUIRE(body);

    Joint::Params params;
    params.type = Joint::Type::Revolute;
    params.damping = 100.f;
    params.velocity = 0.5f;
    Joint joint(world, swapped ? body : nullptr, swapped ? nullptr : body, ::physx::PxTransform(::physx::PxIdentity), params);

    for (int i = 0; i < 60; ++i) world.step(1.f / 60.f);
    CHECK_THAT(joint.velocity(), WithinAbs(0.5f, 0.02f));
    CHECK_THAT(joint.position(), WithinAbs(0.5f, 0.05f));

    joint.setDriveVelocity(-0.5f);
    for (int i = 0; i < 120; ++i) world.step(1.f / 60.f);
    CHECK_THAT(joint.velocity(), WithinAbs(-0.5f, 0.02f));
    CHECK(joint.position() < -0.3f);
}

TEST_CASE("The limit of a joint drive is a force at every timestep", "[physx][joint]") {

    const float timestep = GENERATE(1.f / 60.f, 1.f / 240.f);
    CAPTURE(timestep);

    PhysxWorld::Settings settings;
    settings.gravity.set(0.f, 0.f, 0.f);
    settings.fixedTimestep = timestep;
    settings.maxSubSteps = 8;
    PhysxWorld world(settings);
    auto box = Mesh::create(BoxGeometry::create(1.f, 1.f, 1.f), MeshBasicMaterial::create());
    auto* body = world.add(*box, 2.f);
    REQUIRE(body);

    // It asks for far more than it may give: 10 N on 2 kg is 5 m/s after a second.
    Joint::Params params;
    params.type = Joint::Type::Prismatic;
    params.damping = 1e5f;
    params.velocity = 100.f;
    params.maxForce = 10.f;
    Joint joint(world, nullptr, body, ::physx::PxTransform(::physx::PxIdentity), params);

    for (int i = 0; i < 60; ++i) world.step(1.f / 60.f);
    CHECK_THAT(joint.velocity(), WithinAbs(5.f, 0.25f));
}

TEST_CASE("addStaticTrimesh under a transformed parent", "[physx]") {

    auto s = makeParented(BoxGeometry::create(1.f, 1.f, 1.f), Vector3(2.f, 2.f, 2.f));

    PhysxWorld world;
    auto* body = world.addStaticTrimesh(*s.mesh);
    REQUIRE(body);

    // The 2x parent scale also scales the child's local (0,4,0) offset.
    const auto pose = body->getGlobalPose();
    CHECK_THAT(pose.p.x, WithinAbs(5.f, 1e-3));
    CHECK_THAT(pose.p.y, WithinAbs(8.f, 1e-3));
    CHECK_THAT(pose.p.z, WithinAbs(3.f, 1e-3));

    const auto size = sizeOf(body->getWorldBounds());
    CHECK_THAT(size.x, WithinAbs(2.f, 0.1f));
}

TEST_CASE("instances under a moved parent are simulated, and drawn, where they stand", "[physx]") {

    Scene scene;
    auto group = Group::create();
    group->position.set(10.f, 2.f, -4.f);
    group->rotation.y = 0.6f;
    scene.add(group);
    auto mesh = InstancedMesh::create(BoxGeometry::create(1.f, 1.f, 1.f), MeshBasicMaterial::create(), 2);
    mesh->setMatrixAt(0, Matrix4().makeScale(1.f, 2.f, 1.f));
    mesh->setMatrixAt(1, Matrix4().setPosition(3.f, 0.f, 0.f));
    group->add(mesh);

    PhysxWorld::Settings settings;
    settings.gravity = {0.f, 0.f, 0.f};
    PhysxWorld world(settings);
    const auto bodies = world.add(*mesh, 1.f);
    REQUIRE(bodies.size() == 2);
    const auto drawn = [&](std::size_t i) {
        Matrix4 m;
        mesh->getMatrixAt(i, m);
        return Vector3(m[12], m[13], m[14]).applyMatrix4(*mesh->matrixWorld);
    };
    const auto body = [&](std::size_t i) { return fromPxVec3(bodies[i]->getGlobalPose().p); };
    CHECK(body(0).distanceTo({10.f, 2.f, -4.f}) < 1e-4f);
    CHECK(body(1).distanceTo({10.f + 3.f * std::cos(0.6f), 2.f, -4.f - 3.f * std::sin(0.6f)}) < 1e-4f);

    static_cast<::physx::PxRigidDynamic*>(bodies[1])->setLinearVelocity({0.f, 0.f, 2.f});
    for (int i = 0; i < 60; ++i) world.step(1.f / 60.f);
    CHECK(body(1).z > -4.f);
    for (std::size_t i = 0; i < 2; ++i) CHECK(drawn(i).distanceTo(body(i)) < 1e-3f);
    Matrix4 m;
    Vector3 position, scale;
    Quaternion rotation;
    mesh->getMatrixAt(0, m);
    m.decompose(position, rotation, scale);
    CHECK(scale.distanceTo({1.f, 2.f, 1.f}) < 1e-3f);
}

TEST_CASE("add(InstancedMesh) carries per-instance scale into the collider", "[physx]") {

    auto mesh = InstancedMesh::create(BoxGeometry::create(1.f, 1.f, 1.f),
                                      MeshBasicMaterial::create(), 2);
    Matrix4 m;
    m.compose(Vector3(0.f, 1.f, 0.f), Quaternion(), Vector3(1.f, 1.f, 1.f));
    mesh->setMatrixAt(0, m);
    m.compose(Vector3(4.f, 1.f, 0.f), Quaternion(), Vector3(3.f, 3.f, 3.f));
    mesh->setMatrixAt(1, m);

    PhysxWorld world;
    const auto actors = world.add(*mesh, 1.f);
    REQUIRE(actors.size() == 2);

    CHECK_THAT(sizeOf(actors[0]->getWorldBounds()).x, WithinAbs(1.f, 0.1f));
    CHECK_THAT(sizeOf(actors[1]->getWorldBounds()).x, WithinAbs(3.f, 0.1f));
}


// -- addStaticHeightField ----------------------------------------------------
//
// The height field is a Z-UP contract laid over a shape PhysX defines Y-up, with
// a handedness flip in the middle of it (see PhysxWorld.hpp). A comment cannot
// prove that mapping; an ASYMMETRIC analytic surface can. These tests build
//
//     z = 0.1*x + 0.3*sin(y)   over x in [-2, 2], y in [-1, 1] at 10 cm
//
// which is monotone in x, odd in y, and equal at no two probe points, so a
// transposed grid, a mirrored row order or a swapped axis each move at least one
// probe by far more than the tolerance.

namespace {

    constexpr int kHfNx = 41;// x samples: -2.0 .. 2.0
    constexpr int kHfNy = 21;// y samples: -1.0 .. 1.0
    constexpr float kHfCell = 0.1f;
    constexpr float kHfX0 = -2.f;
    constexpr float kHfY0 = -1.f;

    float rampZ(float x, float y) {
        return 0.1f * x + 0.3f * std::sin(y);
    }

    std::vector<float> rampField() {
        std::vector<float> h(static_cast<std::size_t>(kHfNx) * kHfNy);
        for (int iy = 0; iy < kHfNy; ++iy) {
            for (int ix = 0; ix < kHfNx; ++ix) {
                h[static_cast<std::size_t>(iy) * kHfNx + ix] =
                        rampZ(kHfX0 + ix * kHfCell, kHfY0 + iy * kHfCell);
            }
        }
        return h;
    }

    // The same surface as a regular-grid triangle soup: the Phase 1 collider, and
    // the control the height field is measured against.
    std::shared_ptr<BufferGeometry> rampTrimesh(const std::vector<float>& h) {
        std::vector<float> pos;
        pos.reserve(static_cast<std::size_t>(kHfNx - 1) * (kHfNy - 1) * 18);
        auto push = [&](int ix, int iy) {
            pos.push_back(kHfX0 + ix * kHfCell);
            pos.push_back(kHfY0 + iy * kHfCell);
            pos.push_back(h[static_cast<std::size_t>(iy) * kHfNx + ix]);
        };
        for (int iy = 0; iy + 1 < kHfNy; ++iy) {
            for (int ix = 0; ix + 1 < kHfNx; ++ix) {
                push(ix, iy);
                push(ix + 1, iy);
                push(ix + 1, iy + 1);
                push(ix, iy);
                push(ix + 1, iy + 1);
                push(ix, iy + 1);
            }
        }
        auto g = BufferGeometry::create();
        g->setAttribute("position", FloatBufferAttribute::create(pos, 3));
        return g;
    }

    struct Probe {
        float x, y;
        const char* what;
    };

    // Four corners (a flipped axis moves those the most), the centre, and seven
    // asymmetric points, most of them off the sample lattice.
    const Probe kProbes[] = {
            {-2.00f, -1.00f, "corner -x -y"},
            {2.00f, -1.00f, "corner +x -y"},
            {-2.00f, 1.00f, "corner -x +y"},
            {2.00f, 1.00f, "corner +x +y"},
            {0.00f, 0.00f, "centre"},
            {1.50f, -0.70f, "asym +x -y"},
            {-1.50f, 0.70f, "asym -x +y"},
            {0.35f, -0.45f, "off-lattice"},
            {-0.85f, 0.25f, "off-lattice"},
            {1.15f, 0.95f, "near +y edge"},
            {-1.95f, -0.05f, "near -x edge"},
            {1.85f, 0.85f, "asym near corner"},
    };

    // A plumb bob: a small sphere with x/y translation and all rotation locked, so
    // it measures the surface height under a known (x, y) instead of rolling off a
    // 17-degree slope (a free ball on this ramp rolls to the -y edge).
    ::physx::PxRigidDynamic* dropProbe(PhysxWorld& w, float x, float y, float z,
                                       float radius, float vz, ::physx::PxMaterial* mat) {
        using namespace ::physx;
        auto* body = w.addDynamic(PxSphereGeometry(radius), PxTransform(PxVec3(x, y, z)), 500.f, mat);
        body->setRigidDynamicLockFlags(
                PxRigidDynamicLockFlag::eLOCK_LINEAR_X | PxRigidDynamicLockFlag::eLOCK_LINEAR_Y |
                PxRigidDynamicLockFlag::eLOCK_ANGULAR_X | PxRigidDynamicLockFlag::eLOCK_ANGULAR_Y |
                PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z);
        body->setLinearVelocity(PxVec3(0.f, 0.f, vz));
        return body;
    }

    PhysxWorld::Settings zUpSettings() {
        PhysxWorld::Settings s;
        s.gravity = Vector3(0.f, 0.f, -9.81f);// the Spot convention
        return s;
    }

}// namespace


TEST_CASE("addStaticHeightField puts H[iy][ix] at world (x0+ix*c, y0+iy*c)", "[physx]") {

    const auto field = rampField();

    PhysxWorld world(zUpSettings());
    auto* mat = world.physics().createMaterial(0.8f, 0.8f, 0.f);

    auto* body = world.addStaticHeightField(field, kHfNx, kHfNy, kHfCell,
                                            Vector3(kHfX0, kHfY0, 0.f), 0.5f);
    REQUIRE(body);

    // The shape's bounds are the first, cheapest witness that nothing is transposed:
    // 4 m of x, 2 m of y. A transpose swaps them.
    const auto size = sizeOf(body->getWorldBounds());
    CHECK_THAT(size.x, WithinAbs(4.f, 0.05f));
    CHECK_THAT(size.y, WithinAbs(2.f, 0.05f));

    constexpr float kR = 0.05f;
    std::vector<::physx::PxRigidDynamic*> probes;
    for (const auto& p : kProbes) {
        probes.push_back(dropProbe(world, p.x, p.y, rampZ(p.x, p.y) + 0.5f, kR, 0.f, mat));
    }

    for (int i = 0; i < 240; ++i) world.step(1.f / 60.f);

    std::printf("\n  height-field probes (rest z - radius vs analytic 0.1x + 0.3 sin y)\n");
    for (std::size_t i = 0; i < probes.size(); ++i) {
        const auto& p = kProbes[i];
        const float want = rampZ(p.x, p.y);
        const float got = probes[i]->getGlobalPose().p.z - kR;
        std::printf("   (%+5.2f,%+5.2f) %-18s want %+7.4f  got %+7.4f  err %+7.4f\n",
                    p.x, p.y, p.what, want, got, got - want);
        INFO("probe " << p.what << " at (" << p.x << ", " << p.y << ")");
        CHECK_THAT(got, WithinAbs(want, 0.02f));
    }
}

TEST_CASE("addStaticHeightField at 6 m/s: the limit is the substep, not the shape", "[physx]") {

    // The premise this test was written to check -- "a height field is solid below
    // the surface, so a fast foot cannot tunnel" -- is a PhysX 3 fact. PhysX 5.5
    // has no PxHeightFieldDesc::thickness at all, and the numbers below say the
    // height field is a SURFACE: at 6 m/s a small probe goes through it exactly as
    // it goes through the same surface cooked as triangles. What survives is the
    // ordinary discrete-collision rule -- nothing tunnels while the probe's
    // diameter exceeds its per-substep travel -- and that is what is asserted.

    const auto field = rampField();

    // 12 probes thrown DOWN at 6 m/s from 0.5 m up: impact ~6.8 m/s, 0.113 m of
    // travel per 1/60 s substep, no CCD anywhere in PhysxWorld.
    auto run = [&](bool heightField, float radius, std::vector<float>& out) {
        PhysxWorld world(zUpSettings());
        auto* mat = world.physics().createMaterial(0.8f, 0.8f, 0.f);
        std::shared_ptr<BufferGeometry> geom;// kept alive across the cook
        if (heightField) {
            REQUIRE(world.addStaticHeightField(field, kHfNx, kHfNy, kHfCell,
                                               Vector3(kHfX0, kHfY0, 0.f), 0.5f));
        } else {
            geom = rampTrimesh(field);
            REQUIRE(world.addStaticTrimesh(*geom));
        }
        std::vector<::physx::PxRigidDynamic*> probes;
        for (const auto& p : kProbes) {
            probes.push_back(dropProbe(world, p.x, p.y, rampZ(p.x, p.y) + 0.5f, radius, -6.f, mat));
        }
        for (int i = 0; i < 240; ++i) world.step(1.f / 60.f);
        out.clear();
        for (auto* b : probes) out.push_back(b->getGlobalPose().p.z - radius);
    };

    auto through = [&](const std::vector<float>& rest) {
        int n = 0;
        for (std::size_t i = 0; i < rest.size(); ++i) {
            if (rest[i] < rampZ(kProbes[i].x, kProbes[i].y) - 0.02f) ++n;
        }
        return n;
    };

    // -- a 16 cm ball: diameter 0.16 m > 0.113 m of substep travel. Must hold.
    constexpr float kBig = 0.08f;
    std::vector<float> hfBig;
    run(true, kBig, hfBig);
    std::printf("\n  6 m/s onto the height field, 16 cm ball (diameter > substep travel)\n");
    for (std::size_t i = 0; i < hfBig.size(); ++i) {
        const auto& p = kProbes[i];
        const float want = rampZ(p.x, p.y);
        std::printf("   (%+5.2f,%+5.2f) %-18s want %+7.4f  got %+7.4f  err %+7.4f\n",
                    p.x, p.y, p.what, want, hfBig[i], hfBig[i] - want);
        INFO("probe " << p.what);
        CHECK_THAT(hfBig[i], WithinAbs(want, 0.02f));
    }
    CHECK(through(hfBig) == 0);

    // -- a 4 cm ball: 5x its own diameter per substep. Height field vs the same
    // surface as a trimesh, which is the control.
    constexpr float kSmall = 0.02f;
    std::vector<float> hfSmall, triSmall;
    run(true, kSmall, hfSmall);
    run(false, kSmall, triSmall);

    std::printf("\n  6 m/s, 4 cm ball: height field vs the same surface as a trimesh\n");
    for (std::size_t i = 0; i < hfSmall.size(); ++i) {
        const auto& p = kProbes[i];
        std::printf("   (%+5.2f,%+5.2f) want %+7.4f   hf %+9.4f   trimesh %+9.4f\n",
                    p.x, p.y, rampZ(p.x, p.y), hfSmall[i], triSmall[i]);
    }
    std::printf("   through: height field %d / %d, trimesh %d / %d\n",
                through(hfSmall), static_cast<int>(hfSmall.size()),
                through(triSmall), static_cast<int>(triSmall.size()));

    // The contract is comparative, and it is the honest one: whatever a sheet of
    // triangles catches at this speed, the height field catches too. If PhysX ever
    // regrows a solid volume under a height field, this goes green the other way
    // and the message above is what needs rewriting.
    CHECK(through(hfSmall) <= through(triSmall));
}

TEST_CASE("addStaticHeightField rejects a degenerate field", "[physx]") {

    PhysxWorld world(zUpSettings());
    const std::vector<float> flat(4, 0.f);

    CHECK(world.addStaticHeightField(flat, 1, 4, 0.1f, Vector3(), 0.5f) == nullptr);
    CHECK(world.addStaticHeightField(flat, 2, 2, 0.f, Vector3(), 0.5f) == nullptr);
    CHECK(world.addStaticHeightField(flat, 2, 2, 0.1f, Vector3(), 0.f) == nullptr);
    CHECK_THROWS(world.addStaticHeightField(flat, 3, 3, 0.1f, Vector3(), 0.5f));

    // A perfectly flat field still has to cook: its height range is zero, and the
    // scale falls back to its floor rather than dividing by it.
    CHECK(world.addStaticHeightField(flat, 2, 2, 0.1f, Vector3(), 0.5f) != nullptr);
}

// -- HeightFieldUp::Y -------------------------------------------------------
//
// The same asymmetric ramp laid in a Y-UP world (the default PhysxWorld, and
// PhysxVehicle's convention): rows run along world z, heights along +y,
//
//     y = 0.1*x + 0.3*sin(z)   over x in [-2, 2], z in [-1, 1] at 10 cm
//
// so a transposed grid, a mirrored row order or a swapped axis again moves at
// least one probe by far more than the tolerance.

namespace {

    // The Y-up plumb bob: free along y only.
    ::physx::PxRigidDynamic* dropProbeYUp(PhysxWorld& w, float x, float y, float z,
                                          float radius, ::physx::PxMaterial* mat) {
        using namespace ::physx;
        auto* body = w.addDynamic(PxSphereGeometry(radius), PxTransform(PxVec3(x, y, z)), 500.f, mat);
        body->setRigidDynamicLockFlags(
                PxRigidDynamicLockFlag::eLOCK_LINEAR_X | PxRigidDynamicLockFlag::eLOCK_LINEAR_Z |
                PxRigidDynamicLockFlag::eLOCK_ANGULAR_X | PxRigidDynamicLockFlag::eLOCK_ANGULAR_Y |
                PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z);
        return body;
    }

}// namespace

TEST_CASE("addStaticHeightField(HeightFieldUp::Y) puts H[iz][ix] at world (x0+ix*c, z0+iz*c)", "[physx]") {

    // rampField() fills h[row * nx + ix] = rampZ(x, row coordinate): here the row
    // coordinate is z and the value is the surface y.
    const auto field = rampField();

    PhysxWorld world;// gravity -y
    auto* mat = world.physics().createMaterial(0.8f, 0.8f, 0.f);

    auto* body = world.addStaticHeightField(field, kHfNx, kHfNy, kHfCell,
                                            Vector3(kHfX0, 0.f, kHfY0), 0.5f, nullptr,
                                            PhysxWorld::HeightFieldUp::Y);
    REQUIRE(body);

    // 4 m of x, 2 m of z, and only the ramp's own rise in y.
    const auto size = sizeOf(body->getWorldBounds());
    CHECK_THAT(size.x, WithinAbs(4.f, 0.05f));
    CHECK_THAT(size.z, WithinAbs(2.f, 0.05f));
    CHECK(size.y < 1.f);

    constexpr float kR = 0.05f;
    std::vector<::physx::PxRigidDynamic*> probes;
    for (const auto& p : kProbes) {
        probes.push_back(dropProbeYUp(world, p.x, rampZ(p.x, p.y) + 0.5f, p.y, kR, mat));
    }

    for (int i = 0; i < 240; ++i) world.step(1.f / 60.f);

    std::printf("\n  Y-up height-field probes (rest y - radius vs analytic 0.1x + 0.3 sin z)\n");
    for (std::size_t i = 0; i < probes.size(); ++i) {
        const auto& p = kProbes[i];
        const float want = rampZ(p.x, p.y);
        const float got = probes[i]->getGlobalPose().p.y - kR;
        std::printf("   (%+5.2f,%+5.2f) %-18s want %+7.4f  got %+7.4f  err %+7.4f\n",
                    p.x, p.y, p.what, want, got, got - want);
        INFO("probe " << p.what << " at (x " << p.x << ", z " << p.y << ")");
        CHECK_THAT(got, WithinAbs(want, 0.02f));
    }
}


// -- Callbacks that change the list they were called from ---------------------
//
// A substep hook that removed itself destroyed the std::function it was running
// in and cost the hook after it its turn; one that registered another could
// reallocate the list under itself. A contact or trigger watch had the same two
// hazards. Each of these says what a hook may do and what it must not cost.

namespace {

    constexpr float kTick = 1.f / 240.f;

    // One substep per step(): the hook counts below are per substep.
    PhysxWorld::Settings oneSubstep() {
        PhysxWorld::Settings s;
        s.fixedTimestep = kTick;
        s.maxSubSteps = 1;
        return s;
    }

}// namespace

TEST_CASE("A substep hook that removes itself runs once, and the hooks after it still run", "[physx]") {

    const bool pre = GENERATE(true, false);
    CAPTURE(pre);

    PhysxWorld world(oneSubstep());
    const auto hook = [&](std::function<void(float)> fn) {
        return pre ? world.onPreSubstep(std::move(fn)) : world.onPostSubstep(std::move(fn));
    };

    int a = 0, b = 0, c = 0;
    PhysxWorld::SubstepHandle ha = 0;
    ha = hook([&](float) {
        ++a;
        world.removeSubstepCallback(ha);
    });
    hook([&](float) { ++b; });
    hook([&](float) { ++c; });

    world.step(kTick);
    CHECK(a == 1);
    CHECK(b == 1);
    CHECK(c == 1);

    world.step(kTick);
    CHECK(a == 1);
    CHECK(b == 2);
    CHECK(c == 2);
}

TEST_CASE("A substep hook that removes a later one keeps it from running in that very pass", "[physx]") {

    const bool pre = GENERATE(true, false);
    CAPTURE(pre);

    PhysxWorld world(oneSubstep());
    const auto hook = [&](std::function<void(float)> fn) {
        return pre ? world.onPreSubstep(std::move(fn)) : world.onPostSubstep(std::move(fn));
    };

    int a = 0, b = 0;
    PhysxWorld::SubstepHandle hb = 0;
    hook([&](float) {
        ++a;
        world.removeSubstepCallback(hb);
    });
    hb = hook([&](float) { ++b; });

    world.step(kTick);
    CHECK(a == 1);
    CHECK(b == 0);// gone before its turn in the very pass that removed it

    world.step(kTick);
    CHECK(a == 2);
    CHECK(b == 0);
}

TEST_CASE("A substep hook that registers hooks keeps running, and they run from the next substep", "[physx]") {

    const bool pre = GENERATE(true, false);
    CAPTURE(pre);

    PhysxWorld world(oneSubstep());
    const auto hook = [&](std::function<void(float)> fn) {
        return pre ? world.onPreSubstep(std::move(fn)) : world.onPostSubstep(std::move(fn));
    };

    // Enough of them to move the list. `hits` is what the running hook holds
    // and uses after registering: it has to be the hook's own, still.
    auto hits = std::make_shared<int>(0);
    int late = 0;
    bool grown = false;
    hook([&, hits](float) {
        if (!grown) {
            grown = true;
            for (int i = 0; i < 64; ++i) hook([&late](float) { ++late; });
        }
        ++*hits;
    });

    world.step(kTick);
    CHECK(*hits == 1);
    CHECK(late == 0);

    world.step(kTick);
    CHECK(*hits == 2);
    CHECK(late == 64);
}

TEST_CASE("A hook removed outside a step is not called", "[physx]") {

    PhysxWorld world(oneSubstep());
    int a = 0;
    const auto h = world.onPreSubstep([&](float) { ++a; });
    world.step(kTick);
    REQUIRE(a == 1);

    world.removeSubstepCallback(h);
    world.removeSubstepCallback(h);// stale handle: nothing
    world.step(kTick);
    CHECK(a == 1);
}

TEST_CASE("A contact watch may remove itself, or add watches to the dispatcher, from its own callback", "[physx]") {

    using namespace ::physx;

    PhysxWorld world(oneSubstep());
    world.addStatic(PxBoxGeometry(5.f, 0.5f, 5.f), PxTransform(PxVec3(0.f, -0.5f, 0.f)));
    // 5 cm over the ground: it lands within a few substeps and then keeps touching.
    auto* box = world.addDynamic(PxBoxGeometry(0.5f, 0.5f, 0.5f), PxTransform(PxVec3(0.f, 0.55f, 0.f)), 1000.f);

    int first = 0, second = 0, third = 0, added = 0;
    PhysxWorld::ContactHandle h1 = 0;
    h1 = world.watchContacts(box, [&](const ContactEvent&) {
        ++first;
        world.unwatchContacts(h1);
    });
    world.watchContacts(box, [&](const ContactEvent&) { ++second; });
    bool grown = false;
    world.watchContacts(box, [&](const ContactEvent&) {
        ++third;
        if (grown) return;
        grown = true;
        // The dispatcher's own add(): the box's reports are on already, and
        // watchContacts would ask PhysX to re-filter in the middle of fetchResults.
        for (int i = 0; i < 64; ++i) world.contactDispatcher().add(box, [&](const ContactEvent&) { ++added; });
    });

    for (int i = 0; i < 240; ++i) world.step(kTick);

    INFO("deliveries to the second watch: " << second);
    REQUIRE(second > 1);   // the touch, and the contact that goes on
    CHECK(first == 1);     // it removed itself on its first delivery, and heard nothing after
    CHECK(third == second);// the one after the remover lost nothing
    CHECK(added == 64 * (second - 1));
}

TEST_CASE("A trigger watch may remove itself, or add watches, from its own callback", "[physx]") {

    using namespace ::physx;

    PhysxWorld world(oneSubstep());
    // A trigger volume, and a ball that falls through it and out of its far side.
    auto* volume = world.addStatic(PxBoxGeometry(2.f, 2.f, 2.f), PxTransform(PxVec3(0.f, 0.f, 0.f)));
    REQUIRE(PhysxWorld::setTriggerShapes(*volume, true));
    world.addDynamic(PxSphereGeometry(0.25f), PxTransform(PxVec3(0.f, 3.f, 0.f)), 1000.f);

    int first = 0, second = 0, third = 0, added = 0;
    PhysxWorld::TriggerHandle h1 = 0;
    h1 = world.watchTriggers(volume, [&](const TriggerEvent&) {
        ++first;
        world.unwatchTriggers(h1);
    });
    world.watchTriggers(volume, [&](const TriggerEvent&) { ++second; });
    bool grown = false;
    world.watchTriggers(volume, [&](const TriggerEvent&) {
        ++third;
        if (grown) return;
        grown = true;
        for (int i = 0; i < 64; ++i) world.watchTriggers(volume, [&](const TriggerEvent&) { ++added; });
    });

    for (int i = 0; i < 480; ++i) world.step(kTick);// 2 s: in at about 0.45 s, out at about 1.1 s

    REQUIRE(second == 2);// in, then out
    CHECK(first == 1);
    CHECK(third == second);
    CHECK(added == 64);
}

// -- A sensor and its world do not need to die in order ------------------------
//
// PhysxWorld::substep ticks every registered sensor, so a sensor that was
// destroyed while registered would be ticked after it was freed; and a sensor
// that outlives its world must not call into it from its destructor.

namespace {

    // The least a Sensor can be: it counts what it is asked.
    class CountingSensor: public Sensor {

    public:
        using Sensor::Sensor;

        int samples = 0;
        int registered = 0;
        int unregistered = 0;

        void sample(double, double) override { ++samples; }
        void onRegister(PhysxWorld&) override { ++registered; }
        void onUnregister() override { ++unregistered; }
    };

}// namespace

TEST_CASE("A caller in step with the physics is shown the bodies where they are", "[physx]") {

    // timestep, dt: a substep a call, several, and two that do not divide
    // evenly in float, whose rounding must not add up
    const auto [timestep, dt] = GENERATE(std::pair{1.f / 60.f, 1.f / 60.f}, std::pair{1.f / 120.f, 1.f / 30.f},
                                         std::pair{0.01f, 0.05f}, std::pair{0.002f, 0.014f});
    CAPTURE(timestep, dt);

    PhysxWorld::Settings settings;
    settings.fixedTimestep = timestep;
    settings.maxSubSteps = 10;
    PhysxWorld world(settings);

    Scene scene;
    auto mesh = Mesh::create(BoxGeometry::create(1, 1, 1), MeshBasicMaterial::create());
    mesh->position.y = 1000.f;
    scene.add(mesh);
    auto* body = world.add(*mesh, 1.f);
    REQUIRE(body);
    auto instanced = InstancedMesh::create(BoxGeometry::create(1, 1, 1), MeshBasicMaterial::create(), 1);
    instanced->setMatrixAt(0, Matrix4().setPosition(5.f, 1000.f, 0.f));
    scene.add(instanced);
    world.add(*instanced, 1.f);

    float worst = 0.f, worstInstance = 0.f;
    for (int i = 0; i < 400; ++i) {
        body->setLinearVelocity({0.f, -20.f, 0.f});// a constant 20 m/s or so: a step late is easy to see
        world.step(dt);
        worst = std::max(worst, std::abs(mesh->position.y - body->getGlobalPose().p.y));
        Matrix4 m;
        instanced->getMatrixAt(0, m);
        Matrix4 before = m;
        world.step(0.f);// nothing happens, and nothing moves
        instanced->getMatrixAt(0, m);
        worstInstance = std::max(worstInstance, std::abs(m.elements[13] - before.elements[13]));
        worst = std::max(worst, std::abs(mesh->position.y - body->getGlobalPose().p.y));
    }
    CHECK(worst < 1e-3f);
    CHECK(worstInstance < 1e-3f);
}

TEST_CASE("A caller between substeps is shown the bodies moving evenly", "[physx]") {

    PhysxWorld::Settings settings;
    settings.fixedTimestep = 1.f / 60.f;
    settings.gravity = {0.f, 0.f, 0.f};
    PhysxWorld world(settings);

    Scene scene;
    auto mesh = Mesh::create(BoxGeometry::create(1, 1, 1), MeshBasicMaterial::create());
    scene.add(mesh);
    auto* body = world.add(*mesh, 1.f);
    REQUIRE(body);
    body->setLinearDamping(0.f);
    body->setLinearVelocity({6.f, 0.f, 0.f});

    // Half a timestep is on a substep every other call; the rest are a
    // display's frame times, near the timestep and never on it.
    const auto dts = GENERATE(std::vector<float>{1.f / 120.f, 1.f / 120.f}, std::vector<float>{0.0166f, 0.0168f, 0.01665f},
                              std::vector<float>{0.007f, 0.011f, 0.009f});
    for (int i = 0; i < 4; ++i) world.step(dts[i % dts.size()]);
    float x = mesh->position.x;
    for (int i = 4; i < 300; ++i) {
        const float dt = dts[i % dts.size()];
        world.step(dt);
        CAPTURE(i, dt);
        REQUIRE_THAT(mesh->position.x - x, WithinAbs(6.f * dt, 1e-3));
        x = mesh->position.x;
    }
}

TEST_CASE("A sensor destroyed while registered is not ticked again", "[physx][sensor]") {

    PhysxWorld world(oneSubstep());
    auto node = Object3D::create();

    CountingSensor keeper(*node);
    world.registerSensor(&keeper);
    {
        CountingSensor doomed(*node);
        world.registerSensor(&doomed);
        world.step(kTick);
        CHECK(doomed.samples == 1);
        CHECK(keeper.samples == 1);
    }

    world.step(kTick);
    world.step(kTick);
    CHECK(keeper.samples == 3);

    // The survivor is still the world's, and goes through the world as before.
    world.unregisterSensor(&keeper);
    CHECK(keeper.unregistered == 1);
    world.step(kTick);
    CHECK(keeper.samples == 3);
}

TEST_CASE("A sensor registered again after its world was destroyed is the new world's", "[physx][sensor]") {

    auto node = Object3D::create();
    CountingSensor sensor(*node);

    for (int run = 1; run <= 2; ++run) {
        CAPTURE(run);
        {
            PhysxWorld world(oneSubstep());
            world.registerSensor(&sensor);
            world.step(kTick);
            CHECK(sensor.samples == run);
        }
        // Let go by the world that died with it registered, as unregisterSensor does.
        CHECK(sensor.unregistered == run);
    }
}

TEST_CASE("A sensor unregistered and then destroyed leaves nothing behind", "[physx][sensor]") {

    PhysxWorld world(oneSubstep());
    auto node = Object3D::create();
    CountingSensor keeper(*node);
    world.registerSensor(&keeper);
    {
        CountingSensor gone(*node);
        world.registerSensor(&gone);
        world.unregisterSensor(&gone);
        CHECK(gone.unregistered == 1);
    }
    world.step(kTick);
    CHECK(keeper.samples == 1);
}
