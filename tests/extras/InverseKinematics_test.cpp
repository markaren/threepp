// Inverse kinematics over a Robot.
//
// Reachability is the awkward part of testing an IK solver: a target picked by
// hand is either trivially close or quietly outside the workspace, and either
// way the test says nothing. So most of these pick a joint vector, run FORWARD
// kinematics to get a target, and require the solver to find its way back from
// somewhere else. The target is then reachable by construction, and the only
// thing under test is the solve.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/kinematics/InverseKinematics.hpp"
#include "threepp/loaders/URDFLoader.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Robot.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinAbs;

namespace {

    std::shared_ptr<Robot> parseUrdf(const std::string& urdf) {
        URDFLoader loader;
        auto robot = loader.parse(std::filesystem::temp_directory_path(), urdf);
        if (robot) robot->updateMatrix();
        return robot;
    }

    std::string revolute(const std::string& name, const std::string& parent,
                         const std::string& child, const std::string& xyz,
                         const std::string& limits = "-3.0\" upper=\"3.0") {
        return R"(<joint name=")" + name + R"(" type="revolute">
                    <parent link=")" + parent + R"("/><child link=")" + child + R"("/>
                    <origin xyz=")" + xyz + R"(" rpy="0 0 0"/><axis xyz="0 0 1"/>
                    <limit lower=")" + limits + R"(" effort="1" velocity="1"/>
                  </joint>)";
    }

    std::string link(const std::string& name) {
        return R"(<link name=")" + name + R"("><visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual></link>)";
    }

    // Three revolute joints, all about Z, links running along +Y. Planar, and
    // redundant for a planar POSITION task — three joints for two constraints,
    // which is what gives the null-space term something to do.
    std::shared_ptr<Robot> planarArm(const std::string& limits = "-3.0\" upper=\"3.0") {
        const std::string urdf =
                R"(<robot name="planar">)" + link("base") + link("l1") + link("l2") + link("l3") +
                revolute("j1", "base", "l1", "0 0 0", limits) +
                revolute("j2", "l1", "l2", "0 1 0", limits) +
                revolute("j3", "l2", "l3", "0 1 0", limits) +
                R"(</robot>)";
        return parseUrdf(urdf);
    }

    // The same arm with a two-finger hand hanging off the tool link.
    std::shared_ptr<Robot> armWithHand() {
        const std::string urdf =
                R"(<robot name="handed">)" + link("base") + link("l1") + link("l2") + link("palm") +
                link("finger_left") + link("finger_right") +
                revolute("j1", "base", "l1", "0 0 0") +
                revolute("j2", "l1", "l2", "0 1 0") +
                revolute("j3", "l2", "palm", "0 1 0") +
                R"(<joint name="finger_l" type="prismatic">
                     <parent link="palm"/><child link="finger_left"/>
                     <origin xyz="0 0.1 0" rpy="0 0 0"/><axis xyz="1 0 0"/>
                     <limit lower="0" upper="0.04" effort="1" velocity="1"/>
                   </joint>
                   <joint name="finger_r" type="prismatic">
                     <parent link="palm"/><child link="finger_right"/>
                     <origin xyz="0 0.1 0" rpy="0 0 0"/><axis xyz="-1 0 0"/>
                     <limit lower="0" upper="0.04" effort="1" velocity="1"/>
                   </joint>)" +
                R"(</robot>)";
        auto robot = parseUrdf(urdf);
        if (robot) robot->setEndEffector("palm");
        return robot;
    }

    Vector3 positionOf(const Matrix4& m) {
        Vector3 p, s;
        Quaternion q;
        m.decompose(p, q, s);
        return p;
    }

    // A robot out of the data folder, loaded once; null when it is not there.
    std::shared_ptr<Robot> dataRobot(const std::string& file) {
        static std::map<std::string, std::shared_ptr<Robot>> loaded;
        const auto path = std::filesystem::path(DATA_FOLDER) / "urdf" / file;
        if (!std::filesystem::exists(path)) {
            WARN(path.string() << " is not present, skipping");
            return nullptr;
        }
        auto& robot = loaded[file];
        if (!robot) {
            robot = URDFLoader().load(path);
            REQUIRE(robot);
            robot->updateMatrix();
        }
        return robot;
    }

    // The arm's ready posture, and the two fingers.
    const std::vector<float> kFrankaHome{0.f, -0.785f, 0.f, -2.356f, 0.f, 1.571f, 0.785f, 0.02f, 0.02f};

}// namespace


TEST_CASE("Position IK finds its way back to a pose the arm can strike") {

    auto robot = planarArm();
    REQUIRE(robot);
    REQUIRE(robot->numDOF() == 3);

    IkOptions opts;
    opts.task = IkTask::Position;
    opts.maxIterations = 200;
    const IkSolver solver(*robot, opts);

    const Vector3 target = positionOf(solver.toolTransform({0.4f, -0.6f, 0.3f}));

    std::vector<float> q{0.f, 0.f, 0.f};
    const IkResult r = solver.solve(q, target);

    INFO("target (" << target.x << ", " << target.y << ", " << target.z << ") after "
                    << r.iterations << " iterations, error " << r.positionError);
    CHECK(r.converged);
    CHECK_THAT(r.positionError, WithinAbs(0.f, 1e-4));
}

TEST_CASE("A tool offset is what the solver actually drives") {

    // The TCP, not the flange. With a 0.5 m tool the flange must end up half a
    // metre short of the target along the tool's own axis — if the offset were
    // ignored the flange would sit ON the target and the error would still read
    // as zero, which is the failure this catches.
    auto robot = planarArm();
    REQUIRE(robot);

    IkOptions opts;
    opts.task = IkTask::Position;
    opts.maxIterations = 200;
    opts.toolOffset.setPosition(0.f, 0.5f, 0.f);
    const IkSolver solver(*robot, opts);

    const Vector3 target{0.7f, 1.2f, 0.f};
    std::vector<float> q{0.2f, 0.2f, 0.2f};
    const IkResult r = solver.solve(q, target);

    const Vector3 flange = positionOf(robot->computeEndEffectorTransform(q));
    const Vector3 tcp = positionOf(solver.toolTransform(q));

    INFO("q = (" << q[0] << ", " << q[1] << ", " << q[2] << ") after " << r.iterations
                 << " iters, pos err " << r.positionError << ", ori err " << r.orientationError
                 << ", flange (" << flange.x << ", " << flange.y << ", " << flange.z
                 << "), tcp (" << tcp.x << ", " << tcp.y << ", " << tcp.z << ")");
    REQUIRE(r.converged);

    INFO("flange (" << flange.x << ", " << flange.y << ") tcp (" << tcp.x << ", " << tcp.y << ")");
    CHECK_THAT(tcp.distanceTo(target), WithinAbs(0.f, 1e-4));
    CHECK_THAT(flange.distanceTo(tcp), WithinAbs(0.5f, 1e-4));
}

TEST_CASE("AxisAlign aims the tool while it reaches") {

    auto robot = planarArm();
    REQUIRE(robot);

    // Steer the tool's +Y (the direction the links run) onto world +X.
    IkOptions opts;
    opts.task = IkTask::AxisAlign;
    opts.toolAxis.set(0.f, 1.f, 0.f);
    opts.targetAxis.set(1.f, 0.f, 0.f);
    opts.orientationWeight = 1.f;
    opts.maxIterations = 400;
    const IkSolver solver(*robot, opts);

    const Vector3 target = positionOf(solver.toolTransform({-0.3f, 0.5f, 0.4f}));

    std::vector<float> q{0.f, 0.2f, 0.2f};
    const IkResult r = solver.solve(q, target);

    INFO("pos err " << r.positionError << ", ori err " << r.orientationError
                    << " after " << r.iterations);
    CHECK_THAT(r.positionError, WithinAbs(0.f, 1e-3));

    // The residual is sin(angle) between the axes, so a small residual is a
    // small angle. Check the direction directly rather than trusting the number.
    Vector3 p, s;
    Quaternion rot;
    solver.toolTransform(q).decompose(p, rot, s);
    Vector3 axis{0.f, 1.f, 0.f};
    axis.applyQuaternion(rot).normalize();
    INFO("tool axis (" << axis.x << ", " << axis.y << ", " << axis.z << ")");
    CHECK_THAT(axis.x, WithinAbs(1.f, 1e-2));
}

TEST_CASE("Pose IK reproduces a full target transform") {

    auto robot = planarArm();
    REQUIRE(robot);

    IkOptions opts;
    opts.task = IkTask::Pose;
    opts.orientationWeight = 1.f;
    opts.maxIterations = 400;
    const IkSolver solver(*robot, opts);

    const Matrix4 target = solver.toolTransform({0.5f, 0.4f, -0.7f});

    std::vector<float> q{0.f, 0.f, 0.f};
    const IkResult r = solver.solve(q, target);

    INFO("pos err " << r.positionError << ", ori err " << r.orientationError
                    << " after " << r.iterations);
    CHECK(r.converged);
    CHECK_THAT(r.positionError, WithinAbs(0.f, 1e-3));
    CHECK_THAT(r.orientationError, WithinAbs(0.f, 1e-2));
}

TEST_CASE("IK never moves the gripper's finger joints") {

    // The reason Robot grew a tip link at all. The fingers are DOFs of the same
    // robot and sit in the same joint vector, but they are not on the path to
    // the tool, so no amount of reaching may disturb them.
    auto robot = armWithHand();
    REQUIRE(robot);
    REQUIRE(robot->numDOF() == 5);

    IkOptions opts;
    opts.task = IkTask::Position;
    opts.maxIterations = 200;
    const IkSolver solver(*robot, opts);

    REQUIRE(solver.solvedDofs().size() == 3);

    const Vector3 target = positionOf(solver.toolTransform({0.3f, 0.5f, -0.4f, 0.f, 0.f}));

    std::vector<float> q{0.f, 0.f, 0.f, 0.021f, 0.033f};
    const IkResult r = solver.solve(q, target);

    INFO("pos err " << r.positionError);
    CHECK(r.converged);
    CHECK_THAT(q[3], WithinAbs(0.021f, 1e-9));
    CHECK_THAT(q[4], WithinAbs(0.033f, 1e-9));
}

TEST_CASE("IK stays inside the joint limits") {

    auto robot = planarArm("-0.35\" upper=\"0.35");
    REQUIRE(robot);

    IkOptions opts;
    opts.task = IkTask::Position;
    opts.maxIterations = 200;
    const IkSolver solver(*robot, opts);

    // Deliberately out of reach for a hobbled arm, so the solve pushes hard
    // against the stops for every one of its iterations.
    const Vector3 target{2.5f, 0.2f, 0.f};
    std::vector<float> q{0.f, 0.f, 0.f};
    solver.solve(q, target);

    for (size_t i = 0; i < q.size(); ++i) {
        INFO("joint " << i << " = " << q[i]);
        CHECK(q[i] <= 0.35f + 1e-6f);
        CHECK(q[i] >= -0.35f - 1e-6f);
    }
}

TEST_CASE("A joint that reaches a limit is not stuck there") {

    // A joint standing on its stop is left out of the steps that would push it
    // further. It has to be back in for the first one that does not, or the arm
    // that pushed into a stop once would never leave it — the whole solve stops
    // working from that moment on, not just the joint.
    auto robot = planarArm("-0.35\" upper=\"0.35");
    REQUIRE(robot);

    IkOptions opts;
    opts.task = IkTask::Position;
    opts.maxIterations = 200;
    const IkSolver solver(*robot, opts);

    for (const float side : {1.f, -1.f}) {

        // Well out of reach: the joints end up against the stops, and the ones
        // on the target's side. The links run along +Y, so leaning toward +X is
        // turning the negative way about Z.
        std::vector<float> q{0.f, 0.f, 0.f};
        solver.solve(q, {side * 2.5f, 0.2f, 0.f});
        INFO("pushed to [" << q[0] << ", " << q[1] << ", " << q[2] << "]");
        REQUIRE_THAT(q[0], WithinAbs(side * -0.35f, 1e-4));
        REQUIRE_THAT(q[1], WithinAbs(side * -0.35f, 1e-4));

        // Now ask for a pose the arm can strike from well inside its range.
        const std::vector<float> goal{side * 0.2f, side * -0.15f, side * 0.1f};
        const Vector3 target = positionOf(solver.toolTransform(goal));

        const auto result = solver.solve(q, target);
        INFO("left at [" << q[0] << ", " << q[1] << ", " << q[2] << "]");
        CHECK(result.converged);
        CHECK(result.restarts == 0);
        CHECK(positionOf(solver.toolTransform(q)).distanceTo(target) < 1e-3f);
    }
}

TEST_CASE("The speed cap bounds what one call may move") {

    auto robot = planarArm();
    REQUIRE(robot);

    IkOptions opts;
    opts.task = IkTask::Position;
    opts.maxIterations = 200;
    opts.maxJointSpeed = 1.f;// rad/s
    const IkSolver solver(*robot, opts);

    const Vector3 target = positionOf(solver.toolTransform({1.2f, -1.1f, 0.9f}));

    const std::vector<float> q0{0.f, 0.f, 0.f};
    std::vector<float> q = q0;
    const float dt = 0.01f;
    solver.solve(q, target, dt);

    for (size_t i = 0; i < q.size(); ++i) {
        INFO("joint " << i << " moved " << (q[i] - q0[i]) << " in " << dt << "s");
        CHECK(std::abs(q[i] - q0[i]) <= 1.f * dt + 1e-6f);
    }
}

TEST_CASE("The rest-posture pull does not cost reach") {

    // Three joints for a two-constraint planar task leaves one redundant DOF.
    // The null-space term is supposed to spend exactly that DOF and nothing
    // else, so switching it on must not degrade the position error.
    auto robot = planarArm();
    REQUIRE(robot);

    const Vector3 target{0.9f, 1.1f, 0.f};

    IkOptions plain;
    plain.task = IkTask::Position;
    plain.maxIterations = 200;
    std::vector<float> qPlain{0.1f, 0.1f, 0.1f};
    const IkResult rPlain = IkSolver(*robot, plain).solve(qPlain, target);

    IkOptions biased = plain;
    biased.restPoseGain = 0.05f;
    biased.restPose = {0.f, 0.6f, 0.6f};
    std::vector<float> qBiased{0.1f, 0.1f, 0.1f};
    const IkResult rBiased = IkSolver(*robot, biased).solve(qBiased, target);

    INFO("plain err " << rPlain.positionError << ", biased err " << rBiased.positionError);
    REQUIRE(rPlain.converged);
    CHECK(rBiased.converged);
    CHECK_THAT(rBiased.positionError, WithinAbs(0.f, 1e-3));

    // And it actually went somewhere else — otherwise the term did nothing and
    // the test above would pass for the wrong reason.
    float moved = 0.f;
    for (size_t i = 0; i < qPlain.size(); ++i) moved += std::abs(qBiased[i] - qPlain[i]);
    INFO("total joint difference " << moved);
    CHECK(moved > 1e-3f);
}

TEST_CASE("A locked DOF stays where it is while the others reach") {

    // The planar arm is redundant for a position task, so with its base joint
    // locked the two remaining joints can still strike a pose the arm reached
    // with the base held at the same angle.
    auto robot = planarArm();
    REQUIRE(robot);

    IkOptions opts;
    opts.task = IkTask::Position;
    opts.maxIterations = 200;
    opts.lockedDofs = {0};
    const IkSolver solver(*robot, opts);
    REQUIRE(solver.solvedDofs().size() == 2);

    const float base = 0.25f;
    const Vector3 target = positionOf(solver.toolTransform({base, -0.5f, 0.4f}));

    std::vector<float> q{base, 0.1f, 0.1f};
    const IkResult r = solver.solve(q, target);

    CHECK(r.converged);
    CHECK(q[0] == base);
    CHECK_THAT(r.positionError, WithinAbs(0.f, 1e-4));
}

TEST_CASE("A joint vector that does not reach the chain's DOFs is an error") {

    // The solver reads and writes q at every DOF it solves. A shorter vector
    // used to be written past its end.
    auto robot = planarArm();
    REQUIRE(robot);

    IkOptions opts;
    opts.task = IkTask::Position;
    opts.maxIterations = 200;
    const IkSolver solver(*robot, opts);

    const Vector3 target = positionOf(solver.toolTransform({0.4f, -0.6f, 0.3f}));

    std::vector<float> none;
    std::vector<float> two{0.f, 0.f};
    CHECK_THROWS_AS(solver.solve(none, target), std::invalid_argument);
    CHECK_THROWS_AS(solver.solve(two, target), std::invalid_argument);
    CHECK(two.size() == 2);// and it was not grown to fit

    std::vector<float> three{0.f, 0.f, 0.f};
    CHECK(solver.solve(three, target).converged);
}

TEST_CASE("The leading arm DOFs are all a gripper robot's vector needs") {

    // Robot reads a joint value past the end of a vector as zero, and the
    // fingers are not on the path to the tool, so the arm's three are enough.
    auto robot = armWithHand();
    REQUIRE(robot);

    IkOptions opts;
    opts.task = IkTask::Position;
    opts.maxIterations = 200;
    const IkSolver solver(*robot, opts);
    REQUIRE(solver.solvedDofs().size() == 3);

    const Vector3 target = positionOf(solver.toolTransform({0.3f, 0.5f, -0.4f}));

    std::vector<float> q{0.f, 0.f, 0.f};
    CHECK(solver.solve(q, target).converged);
    CHECK(q.size() == 3);

    std::vector<float> short2{0.f, 0.f};
    CHECK_THROWS_AS(solver.solve(short2, target), std::invalid_argument);
}

// ---------------------------------------------------------------- real robots
//
// The planar arm has no orientation worth the name and no joint limits that get
// in the way. What follows needs both, so it runs on the arms and the leg in the
// data folder.

TEST_CASE("The solver sees the tool where the robot has it") {

    // It evaluates the chain itself. That has to be the same chain, on a robot
    // that stands somewhere, turned, with a joint asked past its limit.
    const auto robot = dataRobot("franka/fr3.urdf");
    if (!robot) return;
    robot->position.set(3.f, -2.f, 1.f);
    robot->rotation.set(-math::PI / 2, 0.3f, 0.2f);
    robot->updateMatrix();

    const IkSolver solver(*robot);
    for (const auto& q : {kFrankaHome, std::vector<float>{1.2f, 0.7f, -2.f, -0.4f, 9.f, 2.2f, -1.f, 0.04f, 0.f}}) {
        const auto mine = solver.toolTransform(q);
        const auto theirs = robot->computeEndEffectorTransform(q);
        for (size_t i = 0; i < 16; ++i) {
            INFO("element " << i);
            CHECK_THAT(mine.elements[i], WithinAbs(theirs.elements[i], 2e-6));
        }
    }
    robot->position.set(0.f, 0.f, 0.f);
    robot->rotation.set(0.f, 0.f, 0.f);
    robot->updateMatrix();
}

TEST_CASE("Almost every reachable pose is found from the middle of the joint ranges") {

    // The standard benchmark for a numerical solver: poses struck by random
    // joint values, each solved from the one posture midway between the limits.
    // One descent gets about nine in ten; the rest is what restarts are for.
    for (const auto* file : {"franka/fr3.urdf", "lbr_iiwa_14_r820.urdf"}) {
        const auto robot = dataRobot(file);
        if (!robot) return;

        IkOptions opts;
        opts.task = IkTask::Pose;
        const IkSolver solver(*robot, opts);
        const auto ranges = robot->getJointRanges();

        std::mt19937 rng(7);
        int found = 0;
        constexpr int poses = 1000;
        for (int i = 0; i < poses; ++i) {
            std::vector<float> goal, q;
            for (const auto& r : ranges) {
                goal.push_back(r.min + static_cast<float>(rng() % 10001) / 10000.f * (r.max - r.min));
                q.push_back(r.mid());
            }
            const auto target = solver.toolTransform(goal);
            if (solver.solve(q, target).converged) {
                ++found;
                // Not on the solver's word alone.
                CHECK(positionOf(robot->computeEndEffectorTransform(q)).distanceTo(positionOf(target)) < 2e-5f);
            }
            for (const size_t d : solver.solvedDofs()) {
                CHECK(q[d] >= ranges[d].min);
                CHECK(q[d] <= ranges[d].max);
            }
        }
        INFO(file << ": " << found << " of " << poses);
        CHECK(found >= 990);
    }
}

TEST_CASE("A hand can be turned all the way round") {

    // At exactly half a turn both ways round are equally short. The rotation
    // vector flips between them there, and a Jacobian differenced across the
    // flip was so steep that no step was ever taken.
    const auto robot = dataRobot("franka/fr3.urdf");
    if (!robot) return;

    IkOptions opts;
    opts.task = IkTask::Pose;
    const IkSolver solver(*robot, opts);

    for (const float turn : {math::PI, -math::PI, 3.13f}) {
        auto goal = kFrankaHome;
        goal[6] -= turn;
        if (std::abs(goal[6]) > 3.f) goal[6] += 2 * math::PI;// the same pose, inside the joint's range
        const auto target = solver.toolTransform(goal);

        auto q = kFrankaHome;
        const auto once = solver.solve(q, target);
        INFO("turn " << turn << ", left " << once.orientationError);
        CHECK(once.converged);

        // And as a control loop, a step at a time.
        q = kFrankaHome;
        IkResult step;
        for (int i = 0; i < 180 && !step.converged; ++i) step = solver.solve(q, target, 1.f / 60.f);
        CHECK(step.converged);
    }
}

TEST_CASE("A slow target is followed smoothly") {

    // 5 mm/s at 1 kHz moves the target by half the tolerance per tick. A solver
    // that calls that close enough stands still, then jumps, then stands still.
    const auto robot = dataRobot("franka/fr3.urdf");
    if (!robot) return;

    IkOptions opts;
    opts.task = IkTask::Pose;
    const IkSolver solver(*robot, opts);
    const auto home = solver.toolTransform(kFrankaHome);

    auto q = kFrankaHome;
    float slowest = 1.f, fastest = 0.f;
    for (int i = 1; i <= 500; ++i) {
        auto target = home;
        target.elements[13] += 5e-6f * static_cast<float>(i);
        const auto before = q;
        REQUIRE(solver.solve(q, target, 1e-3f).converged);
        if (i < 10) continue;
        const float moved = std::abs(q[0] - before[0]);// the base joint, which does most of it
        slowest = std::min(slowest, moved);
        fastest = std::max(fastest, moved);
    }
    INFO("base joint moved between " << slowest << " and " << fastest << " rad per tick");
    CHECK(slowest > 0.8f * fastest);
}

TEST_CASE("A control step keeps to the speed limits in the URDF, and to its path") {

    const auto robot = dataRobot("franka/fr3.urdf");
    if (!robot) return;
    REQUIRE(robot->getJointSpeedLimit(0).has_value());

    IkOptions opts;
    opts.task = IkTask::Pose;
    const IkSolver solver(*robot, opts);

    // A straight line across the front of the arm at 1.5 m/s, which is more than
    // the base joint can turn for.
    auto target = solver.toolTransform(kFrankaHome);
    target.elements[12] = 0.35f;
    target.elements[13] = -0.35f;
    target.elements[14] = 0.35f;
    auto q = kFrankaHome;
    REQUIRE(solver.solve(q, target).converged);

    constexpr float dt = 1.f / 100.f;
    float offLine = 0.f, behind = 0.f;
    for (int i = 0; i < 46; ++i) {
        target.elements[13] += 1.5f * dt;
        const auto before = q;
        const auto r = solver.solve(q, target, dt);
        CHECK(r.restarts == 0);
        for (const size_t d : solver.solvedDofs()) {
            INFO("joint " << d << " at " << std::abs(q[d] - before[d]) / dt << " rad/s");
            CHECK(std::abs(q[d] - before[d]) <= *robot->getJointSpeedLimit(d) * dt * 1.001f);
        }
        const auto p = positionOf(solver.toolTransform(q));
        offLine = std::max(offLine, std::hypot(p.x - 0.35f, p.z - 0.35f));
        behind = std::max(behind, target.elements[13] - p.y);
    }
    INFO("off the line " << offLine << " m, behind " << behind << " m");
    CHECK(behind > 0.01f);// or the limits never came into it
    CHECK(offLine < 5e-4f);

    // A cap above a joint's own limit does not lift it.
    opts.maxJointSpeed = 100.f;
    const IkSolver hurried(*robot, opts);
    q = kFrankaHome;
    target.elements[13] = -0.35f;
    hurried.solve(q, target, dt);
    for (const size_t d : hurried.solvedDofs()) {
        CHECK(std::abs(q[d] - kFrankaHome[d]) <= *robot->getJointSpeedLimit(d) * dt * 1.001f);
    }
}

TEST_CASE("Four legs of one robot each solve for their own foot") {

    const auto robot = dataRobot("spot/model.urdf");
    if (!robot) return;

    const std::vector<float> stance{.1f, .9f, -1.5f, -.1f, .9f, -1.5f, .1f, 1.1f, -1.5f, -.1f, 1.1f, -1.5f};
    auto q = stance;

    // All four are made before any is used.
    std::vector<IkSolver> legs;
    for (const auto* name : {"fl", "fr", "hl", "hr"}) {
        IkOptions opts;
        opts.toolLink = std::string(name) + ".lleg";
        opts.toolOffset.setPosition(0.f, 0.f, -0.32f);
        legs.emplace_back(*robot, opts);
    }

    std::vector<Vector3> targets;
    for (size_t i = 0; i < legs.size(); ++i) {
        CHECK(legs[i].solvedDofs() == std::vector<size_t>{3 * i, 3 * i + 1, 3 * i + 2});
        targets.push_back(positionOf(legs[i].toolTransform(stance)).add({0.03f, 0.01f, 0.04f}));
        CHECK(legs[i].solve(q, targets.back()).converged);
    }

    // Each foot is where it was sent, after all the others have moved too, and
    // the robot's own idea of its end effector has not changed.
    for (size_t i = 0; i < legs.size(); ++i) {
        CHECK(positionOf(legs[i].toolTransform(q)).distanceTo(targets[i]) < 2e-5f);
    }
    CHECK(robot->endEffectorLink() == "fl.lleg");

    IkOptions wrong;
    wrong.toolLink = "fl.foot";
    CHECK_THROWS_AS(IkSolver(*robot, wrong), std::invalid_argument);
}

TEST_CASE("Out of reach, the answer is the one found from where the arm is") {

    // Restarts are for finding an answer. When there is none, an arm that is
    // asked again every frame must not be thrown from posture to posture.
    const auto robot = dataRobot("franka/fr3.urdf");
    if (!robot) return;

    IkOptions opts;
    opts.task = IkTask::Pose;
    const IkSolver solver(*robot, opts);
    opts.restarts = 0;
    const IkSolver once(*robot, opts);

    auto target = solver.toolTransform(kFrankaHome);
    target.elements[12] = 2.f;

    auto a = kFrankaHome, b = kFrankaHome;
    const auto r = solver.solve(a, target);
    CHECK_FALSE(r.converged);
    CHECK(r.restarts == 20);
    once.solve(b, target);
    CHECK(a == b);
}
