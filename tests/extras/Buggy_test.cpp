// The buggy: that its model holds together at every position of its wheels, and how it drives over meshes.
// No renderer.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/core/Shader.hpp"
#include "threepp/extras/vehicle/BuggyDrive.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Ray.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <tuple>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinAbs;
using vehicle::Buggy;
using vehicle::BuggyDrive;
using vehicle::BuggyInput;

namespace {

    constexpr float kFrame = 1.f / 60.f;

    std::shared_ptr<Mesh> slab(float width, float length, const Vector3& at = {}, float slope = 0.f) {

        auto mesh = Mesh::create(BoxGeometry::create(width, 1.f, length), MeshBasicMaterial::create());
        mesh->rotation.x = -slope;
        mesh->position.set(at.x, at.y - 0.5f, at.z);
        return mesh;
    }

    // A car on level ground, and the way it goes.
    struct Course {

        std::shared_ptr<Scene> scene = Scene::create();
        std::shared_ptr<Buggy> car = Buggy::create();
        BuggyDrive drive{*car};

        explicit Course(float grip = 1.f) {
            scene->add(car);
            add(slab(400.f, 2000.f), grip);
            drive.place({});
        }
        void add(const std::shared_ptr<Object3D>& object, float grip = 1.f) {
            scene->add(object);
            drive.addCollider(*object, grip);
        }
        void run(float seconds, const std::function<BuggyInput()>& hands, const std::function<void()>& look = {}) {
            for (int i = 0; i < static_cast<int>(std::round(seconds / kFrame)); ++i) {
                drive.input = hands();
                drive.update(kFrame);
                if (look) look();
            }
        }
        void run(float seconds, const BuggyInput& input, const std::function<void()>& look = {}) {
            run(seconds, [&] { return input; }, look);
        }
        // Straight on, at this speed.
        void go(float seconds, float speed) {
            run(seconds, [&] { return BuggyInput{std::clamp((speed - drive.dynamics().speed()) * 0.8f, -1.f, 1.f)}; });
        }
        [[nodiscard]] Vector3 axis(float x, float y, float z) const {
            return Vector3(x, y, z).applyQuaternion(car->quaternion);
        }
        [[nodiscard]] float speed() const { return drive.dynamics().speed(); }
        // Radians that its nose points to the right of the way it goes, all round.
        [[nodiscard]] float beside() const {
            const auto& v = drive.dynamics().body.velocity;
            return std::atan2(v.dot(axis(1.f, 0.f, 0.f)), v.dot(axis(0.f, 0.f, 1.f)));
        }
    };

    // Triangles of what `object` draws, in the world.
    void eachTriangle(Object3D& object, const std::function<void(const std::array<Vector3, 3>&)>& take) {

        object.updateWorldMatrix(true, true);
        object.traverseType<Mesh>([&](Mesh& mesh) {
            const auto* position = mesh.geometry()->getAttribute<float>("position");
            const auto* index = mesh.geometry()->getIndex();
            const int n = static_cast<int>(index ? index->count() : position->count());
            for (int i = 0; i + 2 < n; i += 3) {
                std::array<Vector3, 3> t;
                for (int k = 0; k < 3; ++k) {
                    const auto v = index ? index->getX(i + k) : static_cast<unsigned int>(i + k);
                    t[k].set(position->getX(v), position->getY(v), position->getZ(v));
                    t[k].applyMatrix4(*mesh.matrixWorld);
                }
                take(t);
            }
        });
    }

    // Where a ray first meets one of the triangles, if it does.
    std::optional<Vector3> firstHit(const std::vector<std::array<Vector3, 3>>& triangles, const Vector3& from, const Vector3& way) {

        const Ray ray(from, way);
        std::optional<Vector3> out;
        float nearest = 1e9f;
        for (const auto& t : triangles) {
            Vector3 p;
            if (!ray.intersectTriangle(t[0], t[1], t[2], false, p)) continue;
            if (const float d = p.distanceTo(from); d < nearest) {
                nearest = d;
                out = p;
            }
        }
        return out;
    }

}// namespace

TEST_CASE("The buggy's parts are closed: no holes at their seams") {

    const auto car = Buggy::create();
    using Point = std::tuple<long, long, long>;
    const auto name = [](const Vector3& p) { return Point{std::lround(p.x * 1e4f), std::lround(p.y * 1e4f), std::lround(p.z * 1e4f)}; };

    std::map<std::pair<Point, Point>, int> edges;// how much oftener one way than the other
    float all = 0.f;
    eachTriangle(*car->getObjectByName("body"), [&](const auto& t) {
        for (int k = 0; k < 3; ++k) {
            const auto a = name(t[k]), b = name(t[(k + 1) % 3]);
            if (a == b) continue;
            all += t[k].distanceTo(t[(k + 1) % 3]);
            edges[std::minmax(a, b)] += a < b ? 1 : -1;
        }
    });
    float open = 0.f;
    for (const auto& [edge, runs] : edges) {
        if (!runs) continue;
        const auto& [a, b] = edge;
        open += 1e-4f * std::hypot(static_cast<float>(std::get<0>(a) - std::get<0>(b)), static_cast<float>(std::get<1>(a) - std::get<1>(b)), static_cast<float>(std::get<2>(a) - std::get<2>(b)));
    }
    CAPTURE(all, open);
    CHECK(all > 1000.f);
    CHECK(open < 0.01f);
}

TEST_CASE("No light comes in between the buggy's bonnet and its dash") {

    const auto car = Buggy::create();
    std::vector<std::array<Vector3, 3>> front;
    eachTriangle(*car->getObjectByName("body"), [&](const auto& t) {
        if (std::max({t[0].z, t[1].z, t[2].z}) > 0.45f && std::max({t[0].y, t[1].y, t[2].y}) > 0.9f && std::min({t[0].y, t[1].y, t[2].y}) < 1.25f) front.push_back(t);
    });
    int through = 0;
    for (const auto& eye : {Vector3(0.36f, 1.5f, -0.17f), Vector3(0.26f, 1.4f, -0.17f), Vector3(0.46f, 1.6f, -0.10f), Vector3(-0.36f, 1.5f, -0.17f), Vector3(0.f, 1.45f, 0.f)}) {
        for (float x = -0.65f; x < 0.651f; x += 0.01f) {
            // over the seam, from the dash up onto the bonnet, among what lies in that direction
            const Vector3 seam(x, 0.f, 0.80f);
            std::vector<std::array<Vector3, 3>> ahead;
            for (const auto& t : front) {
                const auto side = [&](const Vector3& p) { return (p.x - eye.x) * (seam.z - eye.z) > (p.z - eye.z) * (seam.x - eye.x); };
                if (side(t[0]) != side(t[1]) || side(t[0]) != side(t[2])) ahead.push_back(t);
            }
            for (float y = 1.05f; y < 1.135f; y += 0.0015f) {
                const auto hit = firstHit(ahead, eye, (Vector3(x, y, seam.z) - eye).normalize());
                if (!hit || hit->y < 0.86f) ++through;
            }
        }
    }
    CHECK(through == 0);
}

TEST_CASE("The rings of the buggy's vents stand on its dash all the way round") {

    const auto car = Buggy::create();
    std::vector<std::array<Vector3, 3>> dash, rings;
    const auto near = [](const Vector3& p) { return p.y > 0.90f && p.y < 1.08f && p.z > 0.44f && p.z < 0.64f; };
    eachTriangle(*car->getObjectByName("body"), [&](const auto& t) {
        if (near(t[0])) dash.push_back(t);
    });
    eachTriangle(*car->getObjectByName("body_ring"), [&](const auto& t) {
        if (!near(t[0]) || std::abs(t[0].x - Buggy::cockpit().steeringWheel.x) < 0.13f) return;// the dials
        if (Vector3(t[1] - t[0]).cross(t[2] - t[0]).normalize().z < -0.8f) rings.push_back(t);
    });
    REQUIRE(rings.size() > 4 * 20);
    int hidden = 0;
    for (const auto& t : rings) {
        const Vector3 p = (t[0] + t[1] + t[2]) / 3.f;
        const auto hit = firstHit(dash, p - Vector3(0.f, 0.f, 0.05f), {0.f, 0.f, 1.f});
        if (!hit || hit->distanceTo(p) > 1e-3f) ++hidden;
    }
    CHECK(hidden == 0);
}

TEST_CASE("The buggy stands on the ground, and its wheels go where its pose says") {

    const auto car = Buggy::create();
    const std::array<std::string, 4> names{"front_left_wheel", "front_right_wheel", "rear_left_wheel", "rear_right_wheel"};

    for (const float lift : {0.f, -Buggy::droop, Buggy::bump}) {
        for (const float steer : {0.f, 0.5f, -0.5f}) {
            Buggy::Pose pose;
            for (int i = 0; i < 4; ++i) pose.wheels[i] = {lift, i < 2 ? steer : 0.f, 0.3f * static_cast<float>(i)};
            car->pose(pose);
            for (int i = 0; i < 4; ++i) {
                CAPTURE(lift, steer, i);
                Box3 box;
                eachTriangle(*car->getObjectByName(names[i]), [&](const auto& t) {
                    for (const auto& p : t) box.expandByPoint(p);
                });
                Vector3 middle;
                box.getCenter(middle);
                const auto hub = car->hub(static_cast<Buggy::Corner>(i));
                CHECK(middle.distanceTo(hub) < 0.03f);
                CHECK_THAT(hub.y, WithinAbs(Buggy::hubHeight + lift, steer == 0.f ? 1e-3f : 5e-3f));// its axis leans
                CHECK((hub.x > 0.f) == (i % 2 == 0));
                CHECK((hub.z > 0.f) == (i < 2));
                CHECK_THAT(box.min().y, WithinAbs(lift + Buggy::hubHeight - Buggy::wheelRadius, 0.01f));
            }
        }
    }
    // no further than its arches have room for
    Buggy::Pose far;
    far.wheels[0] = {1.f, 0.f, 0.f};
    car->pose(far);
    CHECK_THAT(car->hub(Buggy::FrontLeft).y, WithinAbs(Buggy::hubHeight + Buggy::bump, 1e-3f));
}

TEST_CASE("The steering wheel turns the way the front wheels do") {

    const auto car = Buggy::create();
    Buggy::Pose left;
    left.wheels[0].steer = left.wheels[1].steer = 0.3f;
    car->pose(left);
    CHECK(car->steeringWheelAngle() > 0.8f);
    // the left front wheel's face looks back then, and its axle points to the rear
    Vector3 axle(1.f, 0.f, 0.f);
    car->updateMatrixWorld(true);
    Quaternion q;
    car->getObjectByName("front_left_wheel")->getWorldQuaternion(q);
    axle.applyQuaternion(q);
    CHECK(axle.z < -0.2f);
}

TEST_CASE("The ground knows where the buggy hides the sky") {

    const auto scene = Scene::create();
    const auto ground = MeshStandardMaterial::create();
    auto car = Buggy::create(), other = Buggy::create();
    scene->add(car);
    scene->add(other);
    car->shade(ground);
    car->shade(ground);// once is enough
    other->shade(ground);

    Shader shader;
    shader.vertexShader = "#include <common>\n#include <begin_vertex>\n";
    shader.fragmentShader = "#include <common>\n#include <aomap_fragment>\n";
    ground->onBeforeCompile(shader);
    const auto times = [&](const std::string& what) {
        int n = 0;
        for (auto at = shader.fragmentShader.find(what); at != std::string::npos; at = shader.fragmentShader.find(what, at + 1)) ++n;
        return n;
    };
    CHECK(times("indirectDiffuse *=") == 2);
    CHECK(times("buggyLight(vBuggy0") == 1);
    CHECK(times("buggyLight(vBuggy1") == 1);

    // where a place in the world is for the ground, in the car's frame
    const auto copy = ground->clone();// a copy knows it as well
    const auto seen = [&](const char* name, const Vector3& p) { return Vector3(p).applyMatrix4(*copy->customUniforms.at(name).value<Matrix4*>()); };
    car->position.set(3.f, 1.f, -4.f);
    car->rotation.y = 0.5f;
    Buggy::Pose pose;
    pose.wheels[0] = {0.1f, 0.3f, 0.f};
    car->pose(pose);
    scene->updateMatrixWorld();
    CHECK(seen("uBuggy0", car->position).length() < 1e-4f);
    CHECK(seen("uBuggy1", {}).length() < 1e-4f);
    const auto& feet = *ground->customUniforms.at("uBuggyTyres0").value<Matrix4*>();
    CHECK_THAT(feet[0], WithinAbs(car->hub(Buggy::FrontLeft).x, 1e-5f));
    CHECK_THAT(feet[1], WithinAbs(0.1f, 2e-3f));
    CHECK_THAT(feet[3], WithinAbs(0.3f, 1e-5f));

    // gone, it hides nothing
    scene->remove(*car);
    CHECK(seen("uBuggy0", car->position).length() > 1e5f);
    scene->remove(*other);
    scene->add(other);
    scene->updateMatrixWorld();
    CHECK(seen("uBuggy1", {}).length() < 1e-4f);
    scene->remove(*other);
    other.reset();
    CHECK(seen("uBuggy1", {}).length() > 1e5f);
}

TEST_CASE("The buggy settles on its springs and stays where it is") {

    Course course;
    const auto rest = course.car->position;
    CHECK_THAT(rest.y, WithinAbs(0.f, 0.006f));
    // with its lugs in the ground
    for (const char* name : {"front_left_wheel", "front_right_wheel", "rear_left_wheel", "rear_right_wheel"}) {
        float lowest = 1.f;
        eachTriangle(*course.car->getObjectByName(name), [&](const auto& t) {
            for (const auto& p : t) lowest = std::min(lowest, p.y);
        });
        CHECK_THAT(lowest, WithinAbs(Buggy::hubHeight - Buggy::wheelRadius, 0.012f));
    }

    course.drive.dynamics().place({0.f, 0.35f, 0.f}, 0.f);// let fall
    float lowest = 1.f;
    course.run(1.5f, [] { return BuggyInput{}; }, [&] { lowest = std::min(lowest, course.car->position.y); });
    CHECK(lowest < rest.y - 0.08f);// it is soft
    course.run(3.f, BuggyInput{});
    CHECK_THAT(course.car->position.y, WithinAbs(rest.y, 0.004f));
    CHECK(course.axis(0.f, 1.f, 0.f).y > 0.9999f);
    CHECK(course.drive.dynamics().wheelsOnGround() == 4);
}

TEST_CASE("The buggy comes down from a jump and stays down") {

    const float high = GENERATE(0.4f, 1.f, 2.f);
    Course course;
    const float rest = course.car->position.y;
    course.drive.dynamics().place({0.f, high, 0.f}, 0.f);
    bool landed = false;
    float before = high, back = -1.f;// how far it comes up again
    course.run(3.f, [] { return BuggyInput{}; }, [&] {
        const float y = course.car->position.y - rest;
        landed = landed || y > before;
        if (landed) back = std::max(back, y);
        before = y; });
    CAPTURE(high, back);
    CHECK(landed);
    CHECK(back < 0.05f * high);
}

TEST_CASE("With the gas and a steering key held down the buggy goes round, and does not run wide") {

    const float speed = GENERATE(8.f, 16.f);
    Course course;
    course.go(3.f + speed * 0.4f, speed);
    float out = 0.f;
    course.run(4.f, [] { return BuggyInput{1.f, 1.f}; }, [&] {
        out = std::max(out, std::abs(course.beside())); });
    const float radius = course.speed() / course.drive.dynamics().body.spin.y;
    CAPTURE(speed, course.speed(), radius, out);
    CHECK(radius > 0.f);
    CHECK(radius < 22.f);
    CHECK(out < 0.25f);// its tail stays behind it
}

TEST_CASE("The steering wheel goes where the driver turns it and nowhere else") {

    const float speed = GENERATE(8.f, 16.f, 24.f);
    Course course;
    course.go(3.f + speed * 0.5f, speed);
    const auto wheel = [&] { return course.drive.dynamics().wheels()[Buggy::FrontLeft].steer; };

    // turned and held, with the handbrake on for a while: it does not turn back
    float before = 0.f, back = 0.f;
    int frame = 0;
    course.run(1.5f, [&] { return BuggyInput{1.f, 1.f, frame >= 20 && frame < 50}; }, [&] {
        back = std::max(back, before - wheel());
        before = wheel();
        if (++frame > 12) CHECK(wheel() > 0.05f); });
    CHECK(back < 0.02f);

    // and let go of in a slide it stands straight
    course.go(3.f, speed);
    course.drive.dynamics().body.spin.y = 2.5f;
    course.run(1.f, BuggyInput{0.5f}, [&] { CHECK(std::abs(wheel()) < 0.01f); });
    CHECK(std::abs(course.beside()) < 0.1f);// the car has caught itself
}

TEST_CASE("The handbrake brings the buggy's tail out, but not round") {

    // speed, to which side, with how much gas, for how long
    const auto [speed, side, gas, held] = GENERATE(table<float, float, float, float>({{12.f, 1.f, 0.f, 0.7f}, {12.f, -1.f, 1.f, 1.5f}, {18.f, -1.f, 0.f, 1.5f}, {18.f, 1.f, 1.f, 3.f}, {25.f, 1.f, 1.f, 0.7f}, {25.f, -1.f, 0.f, 1.5f}}));
    Course course;
    course.go(3.f + speed * 0.5f, speed);
    float out = 0.f;
    const auto look = [&, side = side] { if (course.drive.dynamics().body.velocity.length() > 2.f) out = std::max(out, -side * course.beside()); };
    course.run(held, BuggyInput{gas, side, true}, look);
    CAPTURE(speed, side, gas, held, out);
    CHECK(out > 0.4f);
    course.run(1.2f, BuggyInput{1.f}, look);
    CHECK(out < 1.f);
    CHECK(std::abs(course.beside()) < 0.1f);// straight again
    CHECK(course.speed() > 3.f);            // and on its way
}

TEST_CASE("The gas drives the buggy on, the brake stops it, and then it backs away") {

    Course course;
    float hardest = 0.f, before = 0.f;
    course.run(5.f, [] { return BuggyInput{1.f}; }, [&] {
        hardest = std::max(hardest, (course.speed() - before) / kFrame);
        before = course.speed(); });
    CHECK(course.speed() > 15.f);
    CHECK(hardest < 1.1f * vehicle::BuggyDynamics::Settings{}.pull);// it gathers speed, it does not leap
    CHECK(course.car->position.z > 30.f);
    CHECK_THAT(course.car->position.x, WithinAbs(0.f, 0.05f));

    float dive = 0.f;
    course.run(2.f, [] { return BuggyInput{-1.f}; }, [&] { dive = std::min(dive, course.axis(0.f, 0.f, 1.f).y); });
    CHECK(dive < -0.02f);// its nose goes down
    course.run(4.f, BuggyInput{-1.f});
    CHECK(course.speed() < -3.f);
    CHECK(course.car->pose().reverse);
}

TEST_CASE("Braking as hard as it can the buggy still goes where it is steered") {

    const float speed = GENERATE(10.f, 20.f, 30.f);
    Course course;
    course.go(3.f + speed * 0.4f, speed);
    const float before = course.drive.heading();
    float slowest = 1.f;// a tread, as a share of what the car goes
    course.run(1.f, [] { return BuggyInput{-1.f, 0.7f}; }, [&] {
        if (course.speed() < 4.f) return;
        for (const auto& w : course.drive.dynamics().wheels()) slowest = std::min(slowest, w.speed * vehicle::BuggyDynamics::rollingRadius / course.speed());
    });
    CAPTURE(speed, slowest, course.speed(), course.drive.heading() - before);
    CHECK(slowest > 0.6f);
    CHECK(course.speed() < speed - 5.f);
    CHECK(course.drive.heading() - before > 2.2f / speed);
}

TEST_CASE("The buggy turns left for a steer to the left, and leans out") {

    Course course;
    course.go(3.f, 9.f);
    const float before = course.drive.heading();
    course.run(1.2f, [&] { return BuggyInput{0.3f, 0.7f}; });
    CHECK(course.drive.heading() - before > 0.4f);
    CHECK(course.car->position.x > 0.5f);
    CHECK(course.axis(1.f, 0.f, 0.f).y > 0.02f);// the left side up
    CHECK(course.car->steeringWheelAngle() > 0.3f);
}

TEST_CASE("A buggy thrown from side to side at speed does not spin") {

    const float speed = GENERATE(12.f, 20.f, 28.f);
    Course course;
    course.go(3.f + speed * 0.4f, speed);
    float t = 0.f, most = 0.f;
    course.run(8.f, [&] {
        t += kFrame;
        return BuggyInput{0.5f, std::sin(t * 3.f) > 0.f ? 1.f : -1.f}; }, [&] {
        const auto& v = course.drive.dynamics().body.velocity;
        most = std::max(most, std::abs(std::atan2(v.dot(course.axis(1.f, 0.f, 0.f)), v.dot(course.axis(0.f, 0.f, 1.f))))); });
    CAPTURE(speed, most);
    CHECK(most < 1.1f);
    CHECK(course.speed() > 8.f);
}

TEST_CASE("Left alone on a slope the buggy stays, and it climbs one") {

    const float slope = GENERATE(0.3f, 0.6f);
    const auto scene = Scene::create();
    const auto car = Buggy::create();
    scene->add(car);
    const auto hill = slab(20.f, 200.f, {}, slope);
    scene->add(hill);
    BuggyDrive drive(*car);
    drive.addCollider(*hill);
    drive.place({});
    const Vector3 there = car->position;
    CHECK_THAT(std::asin(Vector3(0.f, 0.f, 1.f).applyQuaternion(car->quaternion).y), WithinAbs(slope, 0.05f));
    for (int i = 0; i < 300; ++i) drive.update(kFrame);
    CHECK(car->position.distanceTo(there) < 0.01f);

    drive.input = {1.f};
    for (int i = 0; i < 240; ++i) drive.update(kFrame);
    CHECK(car->position.y > there.y + 3.f);
}

TEST_CASE("The buggy climbs a step that is most of a wheel high") {

    Course course;
    course.add(Mesh::create(BoxGeometry::create(20.f, 0.3f, 10.f), MeshBasicMaterial::create()));
    course.scene->children.back()->position.set(0.f, 0.15f, 9.f);
    course.drive.addCollider(*course.scene->children.back());
    float highest = 0.f;
    course.run(9.f, [&] { return BuggyInput{std::clamp((1.5f - course.speed()) * 1.2f, 0.f, 1.f)}; }, [&] { highest = std::max(highest, course.car->position.y); });
    CHECK(highest > 0.27f);
    CHECK(course.car->position.z > 6.f);
    CHECK(course.axis(0.f, 1.f, 0.f).y > 0.99f);
}

TEST_CASE("The buggy lands a jump on its wheels") {

    Course course;
    auto ramp = slab(6.f, 8.f, {0.f, 0.86f, 90.f}, 0.22f);
    course.add(ramp);
    course.go(7.f, 15.f);
    float aloft = 0.f, high = 0.f;
    course.run(6.f, [&] { return BuggyInput{std::clamp((15.f - course.speed()) * 0.8f, -1.f, 1.f)}; }, [&] {
        if (!course.drive.dynamics().wheelsOnGround()) aloft += kFrame;
        high = std::max(high, course.car->position.y); });
    CHECK(aloft > 0.4f);
    CHECK(high > 1.5f);
    CHECK(course.axis(0.f, 1.f, 0.f).y > 0.98f);
    CHECK(course.speed() > 12.f);
}

TEST_CASE("In the air the gas lifts the buggy's nose, and the brake drops it") {

    // how far up it points, half a second after it was lifted off the ground at 15 m/s
    const auto nose = [](float throttle) {
        Course course;
        course.go(6.f, 15.f);
        auto& dynamics = course.drive.dynamics();
        dynamics.settings.help = 0.f;
        dynamics.body.position.y += 4.f;
        course.run(0.5f, BuggyInput{throttle});
        CHECK(dynamics.wheelsOnGround() == 0);
        return course.axis(0.f, 0.f, 1.f).y;
    };
    const float rolling = nose(0.f);
    CHECK(nose(1.f) > rolling + 0.02f);
    CHECK(nose(-1.f) < rolling - 0.04f);
}

TEST_CASE("A wall stops the buggy") {

    Course course;
    auto wall = Mesh::create(BoxGeometry::create(30.f, 4.f, 1.f), MeshBasicMaterial::create());
    wall->position.set(0.f, 2.f, 60.f);
    course.add(wall);
    course.run(8.f, BuggyInput{1.f});
    // its nose is 1.86 m before its middle
    CHECK(course.car->position.z < 59.5f - 1.6f);
    CHECK(course.car->position.z > 55.f);
}

TEST_CASE("The buggy does not drive up a wall") {

    Course course;
    auto wall = Mesh::create(BoxGeometry::create(20.f, 12.f, 1.f), MeshBasicMaterial::create());
    wall->position.set(0.f, 6.f, 10.5f);
    course.add(wall);
    // its rear wheels on the ground and its nose and front wheels against the wall already
    auto& body = course.drive.dynamics().body;
    body.rotation.setFromAxisAngle({1.f, 0.f, 0.f}, -0.5f);
    const Vector3 rear = Vector3(0.f, Buggy::hubHeight, -0.5f * Buggy::wheelbase).applyQuaternion(body.rotation);
    const Vector3 front = Vector3(0.f, Buggy::hubHeight, 0.5f * Buggy::wheelbase).applyQuaternion(body.rotation);
    body.position.set(0.f, Buggy::wheelRadius - rear.y, 10.f - Buggy::wheelRadius - front.z);
    const float high = body.position.y;
    course.run(6.f, BuggyInput{1.f});
    CHECK(course.axis(0.f, 0.f, 1.f).y < std::sin(0.5f) - 0.05f);
    CHECK(course.car->position.y < high - 0.1f);
    course.run(2.f, BuggyInput{-1.f});
    CHECK(course.axis(0.f, 1.f, 0.f).y > 0.99f);
    CHECK(course.car->position.y < 0.05f);
}

TEST_CASE("A buggy on its roof says so, and gets back on its wheels") {

    Course course;
    auto& body = course.drive.dynamics().body;
    body.position.y = 1.9f;
    body.rotation.setFromAxisAngle({0.f, 0.f, 1.f}, math::PI);
    course.run(4.f, BuggyInput{});
    CHECK(course.drive.overturned());
    CHECK(course.car->position.y > 1.f);// it lies on its cage, not in the ground
    course.drive.recover();
    CHECK_FALSE(course.drive.overturned());
    CHECK(course.axis(0.f, 1.f, 0.f).y > 0.999f);
}

TEST_CASE("On ice the buggy gets away and stops slower") {

    Course soil, ice(0.15f);
    soil.run(3.f, BuggyInput{1.f});
    ice.run(3.f, BuggyInput{1.f});
    CHECK(ice.speed() > 2.f);
    CHECK(ice.speed() < 0.4f * soil.speed());
}

TEST_CASE("A scene that has the buggy in it can be its ground") {

    const auto scene = Scene::create();
    const auto car = Buggy::create();
    scene->add(slab(40.f, 40.f));
    scene->add(car);
    BuggyDrive drive(*car);
    drive.addCollider(*scene);
    drive.place({1.f, 0.f, 2.f}, 0.5f);
    CHECK_THAT(car->position.y, WithinAbs(0.f, 0.03f));// not on itself
    CHECK_THAT(drive.heading(), WithinAbs(0.5f, 1e-3f));

    drive.removeCollider(*scene);
    for (int i = 0; i < 60; ++i) drive.update(kFrame);
    CHECK(car->position.y < -2.f);
}
