// The control step: motion toward goals inside limits.
//
// The limits are checked from outside, on the joint values the controller hands
// back, and the clearance on the vertices of the robot's own collision meshes as
// Robot's scene graph puts them. Neither check shares any code with what it checks.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/geometry/DistanceField.hpp"
#include "threepp/extras/kinematics/IkController.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/TorusGeometry.hpp"
#include "threepp/loaders/URDFLoader.hpp"
#include "threepp/math/Euler.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Robot.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinAbs;

namespace {

    const std::vector<float> kFrankaHome{0.f, -0.785f, 0.f, -2.356f, 0.f, 1.571f, 0.785f, 0.02f, 0.02f};
    const std::vector<float> kSpotStance{.1f, .9f, -1.5f, -.1f, .9f, -1.5f, .1f, 1.1f, -1.5f, -.1f, 1.1f, -1.5f};

    // A robot out of the data folder in a posture, loaded once; null when it is not
    // there.
    std::shared_ptr<Robot> dataRobot(const std::string& file, const std::vector<float>& posture) {
        static std::map<std::string, std::shared_ptr<Robot>> loaded;
        const auto path = std::filesystem::path(DATA_FOLDER) / "urdf" / file;
        if (!std::filesystem::exists(path)) {
            WARN(path.string() << " is not present, skipping");
            return nullptr;
        }
        auto& robot = loaded[file];
        if (!robot) robot = URDFLoader().load(path);
        REQUIRE(robot);
        robot->setJointValues(posture);
        robot->updateMatrix();
        return robot;
    }

    Vector3 positionOf(const Matrix4& m) {
        return {m.elements[12], m.elements[13], m.elements[14]};
    }

    Matrix4 at(float x, float y, float z) {
        return Matrix4().setPosition(x, y, z);
    }

    Matrix4 moved(Matrix4 m, float x, float y, float z) {
        m.elements[12] += x;
        m.elements[13] += y;
        m.elements[14] += z;
        return m;
    }

    // Steps a controller and holds what comes out against the robot's limits.
    class Referee {

    public:
        Referee(Robot& robot, IkController& controller, float dt)
            : robot_(robot), controller_(controller), dt_(dt), q_(controller.jointValues()),
              v_(q_.size(), 0.0), ranges_(robot.getJointRanges()) {}

        IkStep step() {
            const auto r = controller_.step(dt_);
            const auto q = controller_.jointValues();
            // Differences of floats: what their rounding alone comes to.
            const double speedSlack = 1e-6 / dt_, accelerationSlack = 2e-6 / (dt_ * dt_);
            for (size_t i = 0; i < q.size(); ++i) {
                const double v = (static_cast<double>(q[i]) - q_[i]) / dt_;
                inRange = inRange && q[i] >= ranges_[i].min && q[i] <= ranges_[i].max;
                if (const auto top = robot_.getJointSpeedLimit(i)) inSpeed = inSpeed && std::abs(v) <= *top + speedSlack;
                inAcceleration = inAcceleration && std::abs(v - v_[i]) / dt_ <=
                                                           controller_.options().maxJointAcceleration + accelerationSlack;
                v_[i] = v;
            }
            q_ = q;
            return r;
        }

        // The least of `distance` over every vertex of the collision meshes.
        double nearest(const std::function<double(const Vector3&)>& distance) const {
            robot_.setJointValues(q_);
            robot_.updateMatrixWorld(true);
            double least = std::numeric_limits<double>::infinity();
            robot_.traverse([&](Object3D& o) {
                if (!o.userData.contains("collider")) return;
                o.traverseType<Mesh>([&](Mesh& m) {
                    const auto position = m.geometry()->getAttribute<float>("position");
                    for (int i = 0; i < static_cast<int>(position->count()); ++i) {
                        Vector3 p(position->getX(i), position->getY(i), position->getZ(i));
                        least = std::min(least, distance(p.applyMatrix4(*m.matrixWorld)));
                    }
                });
            });
            return least;
        }

        bool inRange = true, inSpeed = true, inAcceleration = true;

    private:
        Robot& robot_;
        IkController& controller_;
        float dt_;
        std::vector<float> q_;
        std::vector<double> v_;
        std::vector<Robot::JointRange> ranges_;
    };

    double toBox(const Vector3& p, const Vector3& centre, const Vector3& size) {
        double d = 0.0;
        for (unsigned k = 0; k < 3; ++k) {
            const double out = std::max(0.0, std::abs(static_cast<double>(p[k]) - centre[k]) - size[k] / 2.0);
            d += out * out;
        }
        return std::sqrt(d);
    }

}// namespace

#define CHECK_LIMITS(referee)        \
    CHECK((referee).inRange);        \
    CHECK((referee).inSpeed);        \
    CHECK((referee).inAcceleration)

TEST_CASE("A goal starts out as where the link is, and the robot stays there") {

    const auto robot = dataRobot("franka/fr3.urdf", kFrankaHome);
    if (!robot) return;

    IkController arm(*robot);
    const auto& hand = arm.addGoal("fr3_hand_tcp");
    for (int i = 0; i < 100; ++i) CHECK(arm.step(0.01f).reached);
    CHECK(hand.positionError < 1e-6f);
    const auto q = arm.jointValues();
    REQUIRE(q.size() == 9);
    for (size_t i = 0; i < q.size(); ++i) CHECK_THAT(q[i], WithinAbs(kFrankaHome[i], 1e-5));

    CHECK_THROWS_AS(arm.addGoal("fr3_nose"), std::invalid_argument);
    CHECK_THROWS_AS(arm.step(0.f), std::invalid_argument);
}

TEST_CASE("A target that is not finite is refused, and the arm goes on from where it was") {

    const auto robot = dataRobot("franka/fr3.urdf", kFrankaHome);
    if (!robot) return;
    const float nan = std::numeric_limits<float>::quiet_NaN();

    IkController arm(*robot);
    auto& hand = arm.addGoal("fr3_hand_tcp");
    const auto start = hand.target;
    const auto q = arm.jointValues();
    for (const int element : {0, 5, 12}) {
        hand.target = start;
        hand.target.elements[element] = nan;
        CHECK_THROWS_AS(arm.step(0.01f), std::invalid_argument);
    }
    CHECK(arm.jointValues() == q);
    hand.target = start;
    CHECK(arm.step(0.01f).reached);

    // What a goal does not read may be anything.
    IkController pointer(*robot);
    auto& tip = pointer.addGoal("fr3_hand_tcp", IkTask::Position);
    tip.target.elements[0] = nan;
    CHECK(pointer.step(0.01f).reached);
}

TEST_CASE("A far target is reached along a straight line, inside every limit, without overshoot") {

    const auto robot = dataRobot("franka/fr3.urdf", kFrankaHome);
    if (!robot) return;

    for (const float dt : {1.f / 60.f, 0.001f}) {
        IkController arm(*robot);
        auto& hand = arm.addGoal("fr3_hand_tcp");
        const auto from = positionOf(hand.target);
        const Vector3 way(0.05f, 0.5f, -0.25f);
        const auto along = Vector3(way).normalize();
        hand.target = moved(hand.target, way.x, way.y, way.z);

        Referee referee(*robot, arm, dt);
        float off = 0.f, past = 0.f, time = 0.f;
        IkStep step;
        for (; time < 4.f && !step.reached; time += dt) {
            step = referee.step();
            const auto p = positionOf(robot->computeEndEffectorTransform(arm.jointValues())).sub(from);
            const float way1 = p.dot(along);
            off = std::max(off, Vector3(p).addScaledVector(along, -way1).length());
            past = std::max(past, way1 - way.length());
        }
        INFO("dt " << dt << ": " << time << " s, " << off << " m off the line, " << past << " m past the target");
        CHECK(step.reached);
        CHECK(time < 1.5f);
        CHECK(off < 0.004f);
        CHECK(past < 2e-4f);
        CHECK_LIMITS(referee);
    }
}

TEST_CASE("A moving target is followed without lag") {

    const auto robot = dataRobot("franka/fr3.urdf", kFrankaHome);
    if (!robot) return;

    IkController arm(*robot);
    auto& hand = arm.addGoal("fr3_hand_tcp");
    const auto start = hand.target;

    Referee referee(*robot, arm, 0.01f);
    float worst = 0.f;
    for (int i = 1; i <= 400; ++i) {
        const float t = 0.01f * static_cast<float>(i);
        const float turn = 2.5f * (t < 0.4f ? t * t / 0.8f : t - 0.2f);// 25 cm/s round a 10 cm circle
        hand.target = moved(start, 0.1f * (1.f - std::cos(turn)), 0.1f * std::sin(turn), 0.f);
        referee.step();
        if (t > 1.f) worst = std::max(worst, hand.positionError);
    }
    INFO("at worst " << worst << " m behind");
    CHECK(worst < 1e-5f);
    CHECK_LIMITS(referee);
}

TEST_CASE("The hand is turned all the way round without leaving its place") {

    // It passes close to the forearm on the way, which is a reason to go slower and
    // not to go anywhere else.
    const auto robot = dataRobot("franka/fr3.urdf", kFrankaHome);
    if (!robot) return;

    IkController arm(*robot);
    auto& hand = arm.addGoal("fr3_hand_tcp");
    auto turned = kFrankaHome;
    turned[6] -= math::PI;
    hand.target = robot->computeEndEffectorTransform(turned);
    const auto place = positionOf(hand.target);

    Referee referee(*robot, arm, 0.004f);
    float wandered = 0.f;
    IkStep step;
    for (int i = 0; i < 750 && !step.reached; ++i) {
        step = referee.step();
        wandered = std::max(wandered, positionOf(robot->computeEndEffectorTransform(arm.jointValues())).distanceTo(place));
    }
    INFO("wandered " << wandered << " m, " << hand.orientationError << " rad left");
    CHECK(step.reached);
    CHECK(wandered < 0.005f);
    CHECK_LIMITS(referee);
}

TEST_CASE("Out of reach, the arm settles, and comes back when the target does") {

    // An error no motion can close used to make it rock to and fro, and fold it up.
    const auto robot = dataRobot("franka/fr3.urdf", kFrankaHome);
    if (!robot) return;

    IkController arm(*robot);
    auto& hand = arm.addGoal("fr3_hand_tcp");
    const auto home = hand.target;

    Referee referee(*robot, arm, 0.002f);
    for (int i = 0; i < 3500; ++i) {
        hand.target = moved(home, 0.5f * 0.001f * static_cast<float>(std::max(0, std::min(i, 3000 - i))), 0.f, 0.f);
        referee.step();
        if (i == 1500) CHECK(hand.positionError > 0.1f);
    }
    CHECK(hand.positionError < 1e-4f);
    CHECK(hand.orientationError < 1e-3f);
    CHECK_LIMITS(referee);
}

TEST_CASE("The elbow gets out of the way and the hand stays put") {

    const auto robot = dataRobot("franka/fr3.urdf", kFrankaHome);
    if (!robot) return;

    IkController arm(*robot);
    const auto& hand = arm.addGoal("fr3_hand_tcp");
    constexpr float radius = 0.08f;
    Vector3 ball(0.02f, -0.6f, 0.72f);
    const auto obstacle = arm.addObstacle(ConvexShape::sphere(radius), at(ball.x, ball.y, ball.z));

    Referee referee(*robot, arm, 0.004f);
    float pushed = 0.f, moving = 0.f;
    double nearest = 1.0;
    for (int i = 0; i < 1500; ++i) {
        ball.y += 0.2f * 0.004f;
        arm.moveObstacle(obstacle, at(ball.x, ball.y, ball.z));
        referee.step();
        pushed = std::max(pushed, hand.positionError);
        for (const float v : arm.jointSpeeds()) moving = std::max(moving, std::abs(v));
        if (i % 25 == 0) nearest = std::min(nearest, referee.nearest([&](const Vector3& p) {
                             return static_cast<double>(p.distanceTo(ball)) - radius;
                         }));
    }
    INFO("nearest " << nearest << " m, hand pushed " << pushed << " m, joints up to " << moving << " rad/s");
    CHECK(moving > 0.3f);// or the ball was never in the way
    CHECK(nearest > 0.019);
    CHECK(pushed < 0.005f);
    CHECK_LIMITS(referee);
}

TEST_CASE("At full speed toward a wall, the arm stops in front of it") {

    const auto robot = dataRobot("franka/fr3.urdf", kFrankaHome);
    if (!robot) return;

    for (const float dt : {1.f / 60.f, 0.002f}) {
        robot->setJointValues(kFrankaHome);
        IkController arm(*robot);
        auto& hand = arm.addGoal("fr3_hand_tcp", IkTask::Position);
        hand.target.setPosition(0.45f, -0.45f, 0.4f);
        for (int i = 0; i < 500; ++i) arm.step(0.01f);
        REQUIRE(hand.positionError < 1e-4f);

        const Vector3 size(0.5f, 0.04f, 0.5f), centre(0.55f, 0.12f, 0.4f);
        const auto wall = arm.addObstacle(ConvexShape::box(size), at(centre.x, centre.y, centre.z));
        hand.target.setPosition(0.45f, 0.45f, 0.4f);

        Referee referee(*robot, arm, dt);
        float fastest = 0.f;
        double nearest = 1.0;
        auto last = positionOf(robot->computeEndEffectorTransform(arm.jointValues()));
        for (int i = 0; i < static_cast<int>(3.f / dt); ++i) {
            referee.step();
            const auto p = positionOf(robot->computeEndEffectorTransform(arm.jointValues()));
            fastest = std::max(fastest, p.distanceTo(last) / dt);
            last = p;
            if (i % 10 == 0) nearest = std::min(nearest, referee.nearest([&](const Vector3& v) { return toBox(v, centre, size); }));
        }
        INFO("dt " << dt << ": up to " << fastest << " m/s, nearest " << nearest << " m");
        CHECK(fastest > 1.2f);
        CHECK(nearest > 0.019);
        CHECK_LIMITS(referee);

        // It finds the best place to lean, and is then at rest, not trembling.
        for (int i = 0; i < 1500; ++i) arm.step(0.004f);
        for (const float v : arm.jointSpeeds()) CHECK(std::abs(v) < 0.01f);

        arm.removeObstacle(wall);
        for (int i = 0; i < 400; ++i) arm.step(0.01f);
        CHECK(hand.positionError < 1e-3f);
    }
}

TEST_CASE("The arm does not run into itself") {

    // Targets all round its own body, so that it folds up on the way to most.
    const auto robot = dataRobot("franka/fr3.urdf", kFrankaHome);
    if (!robot) return;

    IkController arm(*robot);
    auto& hand = arm.addGoal("fr3_hand_tcp", IkTask::Position);
    Referee referee(*robot, arm, 0.004f);

    std::mt19937 rng(2);
    const auto next = [&] { return static_cast<float>(rng() % 2001) / 1000.f - 1.f; };
    float nearest = 1.f;
    int close = 0;
    for (int k = 0; k < 40; ++k) {
        const float x = next(), y = next(), z = next();
        hand.target.setPosition(.35f * x, .35f * y, .35f + .35f * z);
        for (int i = 0; i < 300; ++i) {
            const auto step = referee.step();
            nearest = std::min(nearest, step.clearance);
            close += step.clearance < 0.025f;
        }
    }
    INFO("nearest " << nearest << " m, " << close << " steps near it");
    CHECK(close > 100);
    CHECK(nearest > 0.015f);// of the 0.02 asked for; the shapes are a little larger than the links
    CHECK_LIMITS(referee);
}

TEST_CASE("A closed gripper leaves the arm where it is, and in reach of its targets") {

    // The hulls of the two fingers overlap at zero, and every joint of the arm carries both.
    std::mt19937 rng(7);
    const auto next = [&] { return static_cast<float>(rng() % 2001) / 1000.f - 1.f; };
    float drift = 0.f, worst = 0.f;
    for (int k = 0; k < 40; ++k) {
        auto posture = kFrankaHome;
        for (int j = 0; j < 7; ++j) posture[j] += .5f * next();
        posture[7] = posture[8] = 0.f;
        const auto robot = dataRobot("franka/fr3.urdf", posture);
        if (!robot) return;

        IkController arm(*robot);
        auto& hand = arm.addGoal("fr3_hand_tcp", IkTask::Pose);
        Referee referee(*robot, arm, 0.004f);
        const auto before = arm.jointValues();
        for (int i = 0; i < 250; ++i) referee.step();
        const auto after = arm.jointValues();
        for (size_t i = 0; i < after.size(); ++i) drift = std::max(drift, std::abs(after[i] - before[i]));

        const float x = next(), y = next(), z = next();
        hand.target = moved(hand.target, .05f * x, .05f * y, .05f * z);
        for (int i = 0; i < 750; ++i) referee.step();
        worst = std::max(worst, hand.positionError);
        CHECK_LIMITS(referee);
    }
    INFO("a joint turned " << drift << " rad with nothing to do, and the hand stopped " << worst << " m short");
    CHECK(drift < 1e-4f);
    CHECK(worst < 1e-3f);
}

TEST_CASE("Spot moves its body over feet that stay where they are") {

    const auto robot = dataRobot("spot/model.urdf", kSpotStance);
    if (!robot) return;
    robot->position.set(0.f, 0.f, 0.5f);
    robot->updateMatrix();

    IkControllerOptions options;
    options.freeBase = true;
    options.maxJointAcceleration = 40.f;
    IkController spot(*robot, options);
    spot.allowContact("hl.hip", "hr.hip");
    spot.allowContact("fl.hip", "fr.hip");

    std::vector<IkGoal*> feet;
    for (const auto* leg : {"fl", "fr", "hl", "hr"}) {
        feet.push_back(&spot.addGoal(std::string(leg) + ".lleg", IkTask::Position, 1e4f, at(0.f, 0.f, -0.32f)));
    }
    auto& body = spot.addGoal("base");
    CHECK_THAT(body.target.elements[14], WithinAbs(0.5, 1e-6));

    Referee referee(*robot, spot, 0.005f);
    float slipped = 0.f, behind = 0.f;
    for (int i = 1; i <= 1000; ++i) {
        const float t = 0.005f * static_cast<float>(i), grow = std::min(1.f, t);
        body.target.makeRotationFromEuler(Euler(.15f * grow * std::sin(2.f * t), .2f * grow * std::sin(1.5f * t),
                                                .2f * grow * std::sin(t)));
        body.target.setPosition(.05f * grow * std::sin(1.3f * t), .04f * grow * std::sin(1.7f * t),
                                .5f - .07f * grow * (1.f - std::cos(t)));
        referee.step();
        for (const auto* foot : feet) slipped = std::max(slipped, foot->positionError);
        behind = std::max(behind, body.positionError);
    }
    INFO("feet slipped " << slipped << " m, body behind by " << behind << " m");
    CHECK(slipped < 1e-4f);
    CHECK(behind < 0.01f);
    CHECK_LIMITS(referee);

    // Where the controller says the base is, the robot's own kinematics puts the
    // feet where they were.
    const auto base = spot.basePose();
    const auto q = spot.jointValues();
    base.decompose(robot->position, robot->quaternion, robot->scale);
    robot->updateMatrix();
    robot->setEndEffector("hr.lleg");
    auto foot = robot->computeEndEffectorTransform(q);
    foot.multiply(at(0.f, 0.f, -0.32f));
    CHECK(positionOf(foot).distanceTo(positionOf(feet[3]->target)) < 1e-4f);
    robot->setEndEffector("");
    robot->rotation.set(0.f, 0.f, 0.f);
    robot->scale.set(1.f, 1.f, 1.f);
}

TEST_CASE("A posture is taken up with what the goals leave over") {

    const auto robot = dataRobot("franka/fr3.urdf", kFrankaHome);
    if (!robot) return;

    // Swing the elbow out, then let it drift back while the hand holds still.
    IkControllerOptions options;
    auto out = kFrankaHome;
    out[0] = 0.5f;
    out[2] = -0.6f;
    out[4] = 0.4f;
    robot->setJointValues(out);
    options.restPose = kFrankaHome;
    options.lockedDofs = {7};
    IkController arm(*robot, options);
    const auto& hand = arm.addGoal("fr3_hand_tcp", IkTask::Position);
    arm.setJointValue(8, 0.01f);

    const auto away = [&] {
        const auto q = arm.jointValues();
        float s = 0.f;
        for (size_t i = 0; i < 7; ++i) s += (q[i] - kFrankaHome[i]) * (q[i] - kFrankaHome[i]);
        return std::sqrt(s);
    };
    const float before = away();
    Referee referee(*robot, arm, 0.004f);
    float pushed = 0.f;
    for (int i = 0; i < 1500; ++i) {
        referee.step();
        pushed = std::max(pushed, hand.positionError);
    }
    INFO(before << " rad from the posture, then " << away() << ", hand moved " << pushed << " m");
    CHECK(away() < 0.7f * before);
    CHECK(pushed < 1e-4f);
    CHECK_LIMITS(referee);

    CHECK(arm.jointValues()[7] == 0.02f);
    CHECK(arm.jointValues()[8] == 0.01f);
}

TEST_CASE("A hand goes through a ring that is a field, and not through its hull") {

    const auto robot = dataRobot("franka/fr3.urdf", kFrankaHome);
    if (!robot) return;

    // Standing on edge across the arm's way, with a hole the hand has room to pass.
    const auto ring = TorusGeometry::create(0.24f, 0.03f, 24, 64);
    Matrix4 place;
    place.makeRotationY(math::PI / 2);
    place.setPosition(0.5f, 0.f, 0.5f);

    auto surfaces = SurfaceSet();
    surfaces.addGeometry(*ring);
    const auto field = std::make_shared<DistanceField>(surfaces, 0.01f);

    for (const bool asField : {false, true}) {
        robot->setJointValues(kFrankaHome);
        IkController arm(*robot);
        auto& hand = arm.addGoal("fr3_hand_tcp", IkTask::AxisAlign);
        hand.targetAxis.set(1.f, 0.f, 0.f);// pointing forward
        hand.target.setPosition(0.33f, 0.f, 0.5f);
        for (int i = 0; i < 600; ++i) arm.step(0.01f);
        REQUIRE(hand.positionError < 1e-3f);

        if (asField) {
            arm.addObstacle(field, place);
        } else {
            arm.addObstacle(ConvexShape::hull(*ring), place);
        }
        hand.target.setPosition(0.62f, 0.f, 0.5f);

        Referee referee(*robot, arm, 0.004f);
        auto out = place;
        out.invert();
        double nearest = 1.0;
        for (int i = 0; i < 1000; ++i) {
            referee.step();
            if (i % 25 == 0) nearest = std::min(nearest, referee.nearest([&](const Vector3& p) {
                                 return static_cast<double>(surfaces.distance(Vector3(p).applyMatrix4(out), 0.5f));
                             }));
        }
        INFO((asField ? "field" : "hull") << ": " << hand.positionError << " m from the target, nearest " << nearest << " m");
        CHECK_LIMITS(referee);
        CHECK(nearest > 0.015);
        if (asField) {
            CHECK(hand.positionError < 1e-3f);
        } else {
            CHECK(hand.positionError > 0.1f);
        }
    }

    IkController arm(*robot);
    CHECK_THROWS_AS(arm.addObstacle(std::make_shared<DistanceField>()), std::invalid_argument);
}

TEST_CASE("A field that moves is kept clear of too") {

    // A wall with a window, pushed toward the arm. It has to get out of the way.
    const auto robot = dataRobot("franka/fr3.urdf", kFrankaHome);
    if (!robot) return;

    SurfaceSet surfaces;
    for (const float side : {-1.f, 1.f}) {
        surfaces.addGeometry(*BoxGeometry::create(0.04f, 0.3f, 0.9f), at(0.f, side * 0.3f, 0.f));
        surfaces.addGeometry(*BoxGeometry::create(0.04f, 0.9f, 0.3f), at(0.f, 0.f, side * 0.3f));
    }
    const auto wall = std::make_shared<DistanceField>(surfaces, 0.01f);

    IkController arm(*robot);
    const auto& hand = arm.addGoal("fr3_hand_tcp", IkTask::Position);
    const auto start = positionOf(hand.target);
    const auto id = arm.addObstacle(wall, at(0.9f, 0.f, 0.7f));
    Referee referee(*robot, arm, 0.004f);
    double nearest = 1.0;
    for (int i = 0; i < 1500; ++i) {
        const float x = 0.9f - 0.1f * std::min(4.f, 0.004f * static_cast<float>(i));
        arm.moveObstacle(id, at(x, 0.f, 0.7f));
        referee.step();
        if (i % 25 == 0) nearest = std::min(nearest, referee.nearest([&](const Vector3& p) {
                             return static_cast<double>(surfaces.distance(Vector3(p) - Vector3(x, 0.f, 0.7f), 0.5f));
                         }));
    }
    const auto now = positionOf(robot->computeEndEffectorTransform(arm.jointValues()));
    INFO("nearest " << nearest << " m, hand moved " << now.distanceTo(start) << " m");
    CHECK(nearest > 0.015);
    CHECK_LIMITS(referee);
}
