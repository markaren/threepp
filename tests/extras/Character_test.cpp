// The character: HumanoidRig's reading of skeletons, the steps HumanoidAnimator takes, the
// controller's collisions, ladders, fences, walls and moving along the ground, and the built-in model in a saved scene.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/character/CharacterController.hpp"
#include "threepp/extras/character/HumanoidAnimator.hpp"
#include "threepp/extras/character/HumanoidGesture.hpp"
#include "threepp/extras/character/HumanoidModel.hpp"
#include "threepp/extras/character/HumanoidRig.hpp"
#include "threepp/extras/industrial/Ladder.hpp"

#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/loaders/AssetSource.hpp"
#include "threepp/loaders/GLTFLoader.hpp"
#include "threepp/loaders/ObjectExporter.hpp"
#include "threepp/loaders/ObjectLoader.hpp"
#include "threepp/materials/interfaces.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <random>
#include <utility>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinAbs;

namespace {

    constexpr float dt = 1.f / 60.f;

    // A box with its bottom at y, as part of a level.
    void box(Object3D& level, float x, float y, float z, float w, float h, float d, float pitch = 0.f) {

        auto mesh = Mesh::create(BoxGeometry::create(w, h, d));
        mesh->position.set(x, y + 0.5f * h, z);
        mesh->rotation.x = pitch;
        level.add(mesh);
    }

    std::shared_ptr<Group> floorOnly() {

        auto level = Group::create();
        box(*level, 0, -0.5f, 0, 80, 0.5f, 80);
        return level;
    }

    constexpr float kRise = 0.165f, kTread = 0.3f;

    std::shared_ptr<Group> stairs() {

        auto level = floorOnly();
        for (int i = 0; i < 8; ++i) {
            box(*level, 0, 0, 3.15f + kTread * static_cast<float>(i), 3, kRise * static_cast<float>(i + 1), kTread);
        }
        box(*level, 0, 0, 8.4f, 3, 8 * kRise, 6);
        return level;
    }

    Vector3 worldOf(const HumanoidAnimator& animator, HumanoidRig::Joint joint) {

        Vector3 p;
        animator.rig().node(joint)->getWorldPosition(p);
        return p;
    }

    struct Walker {

        std::shared_ptr<Group> model = HumanoidModel::create();
        std::unique_ptr<HumanoidAnimator> animator = HumanoidAnimator::create(*model);
        CharacterController controller;

        explicit Walker(Object3D& level, const Vector3& at = {}, float yaw = 0.f) {
            controller.addCollider(level);
            animator->setGround(controller.groundProbe());
            controller.teleport(at, yaw);
            controller.place(*model);
            animator->reset(controller.motion());
        }

        void step(const CharacterController::Input& input) {
            controller.update(dt, input);
            controller.place(*model);
            animator->update(dt, controller.motion());
        }

        template<class F>
        void run(float seconds, const CharacterController::Input& input, F&& each) {
            for (int i = 0; i < static_cast<int>(seconds / dt); ++i) {
                step(input);
                each();
            }
        }

        void run(float seconds, const CharacterController::Input& input) {
            run(seconds, input, [] {});
        }
    };

    CharacterController::Input forward(bool fast = false) {

        CharacterController::Input input;
        input.forward = 1.f;
        input.run = fast;
        return input;
    }

}// namespace

TEST_CASE("the built-in model is a humanoid of a person's size") {

    const auto model = HumanoidModel::create();
    std::string problem;
    const auto rig = HumanoidRig::find(*model, &problem);
    INFO(problem);
    REQUIRE(rig);
    for (int j = 0; j < HumanoidRig::JointCount; ++j) CHECK(rig->node(static_cast<HumanoidRig::Joint>(j)) != nullptr);
    CHECK_THAT(rig->legLength(), WithinAbs(0.855, 0.02));
    CHECK(rig->restPosition(HumanoidRig::HandL).x > 0.3f);// its left is +X
    CHECK(rig->restPosition(HumanoidRig::ToeL).z > rig->restPosition(HumanoidRig::FootL).z);
}

TEST_CASE("a Mixamo skeleton is recognised by its names") {

    auto soldier = GLTFLoader().load(std::string(DATA_FOLDER) + "/models/gltf/Soldier.glb");
    REQUIRE(soldier);
    std::string problem;
    auto animator = HumanoidAnimator::create(*soldier->scene, &problem);
    INFO(problem);
    REQUIRE(animator);
    CHECK(animator->rig().node(HumanoidRig::UpperArmL)->name.find("LeftArm") != std::string::npos);
    CHECK(animator->rig().node(HumanoidRig::CalfR)->name.find("RightLeg") != std::string::npos);
    CHECK(animator->rig().node(HumanoidRig::Spine3) != nullptr);

    // It faces -Z. Walked towards +Z it goes there face first, with its left arm on its left.
    const auto level = floorOnly();
    CharacterController controller;
    controller.addCollider(*level);
    controller.teleport({0.f, 0.f, 0.f});
    animator->setGround(controller.groundProbe());
    CharacterController::Input input;
    input.forward = 1.f;
    for (int i = 0; i < 90; ++i) {
        controller.update(dt, input);
        controller.place(*soldier->scene);
        animator->update(dt, controller.motion());
        if (i < 20) continue;
        const auto at = [&](HumanoidRig::Joint joint) { return worldOf(*animator, joint); };
        CHECK(at(HumanoidRig::HandL).x > at(HumanoidRig::HandR).x + 0.3f);
        for (const int o : {0, HumanoidRig::ThighR - HumanoidRig::ThighL}) {
            const auto joint = [&](HumanoidRig::Joint j) { return at(static_cast<HumanoidRig::Joint>(j + o)); };
            // the knee is in front of the line from the hip to the ankle
            const Vector3 hip = joint(HumanoidRig::ThighL), knee = joint(HumanoidRig::CalfL), ankle = joint(HumanoidRig::FootL);
            const float share = (hip.y - knee.y) / (hip.y - ankle.y);
            CHECK(knee.z > hip.z + (ankle.z - hip.z) * share - 0.005f);
        }
        if (const auto foot = animator->foot(true); foot.planted && foot.pitch > -0.5f) CHECK(at(HumanoidRig::ToeL).z > at(HumanoidRig::FootL).z);
    }
}

TEST_CASE("the rest pose is the skin's, not the one the model is in") {

    const auto level = floorOnly();
    const auto walk = [&](const std::shared_ptr<Group>& model) {
        model->position.set(0, 0, 0);
        model->quaternion.identity();
        auto animator = HumanoidAnimator::create(*model);
        HumanoidAnimator::Motion motion;
        motion.velocity.z = 1.4f;
        for (int i = 0; i < 100; ++i) {
            motion.position.z += 1.4f * dt;
            model->position.copy(motion.position);
            animator->update(dt, motion);
        }
        return worldOf(*animator, HumanoidRig::HandL);
    };
    const auto model = HumanoidModel::create();
    const Vector3 first = walk(model), second = walk(model);// the second starts from a stride
    CHECK(first.distanceTo(second) < 1e-3f);
}

TEST_CASE("a model without a skeleton is turned down with a reason") {

    auto group = Group::create();
    box(*group, 0, 0, 0, 1, 1, 1);
    std::string problem;
    CHECK(HumanoidAnimator::create(*group, &problem) == nullptr);
    CHECK_FALSE(problem.empty());
}

TEST_CASE("a planted foot stays where it was put down") {

    const auto level = floorOnly();
    for (const bool fast : {false, true}) {
        Walker w(*level, {0, 0, -20});
        Vector3 last[2];
        bool was[2] = {false, false};
        float worst = 0.f;
        int steps = 0;
        w.animator->onFootstep([&](bool, const Vector3&, float) { ++steps; });
        w.run(6.f, forward(fast), [&] {
            for (const bool left : {true, false}) {
                const auto foot = w.animator->foot(left);
                const int i = left ? 0 : 1;
                // the ball is what carries the weight from landing to push-off
                const Vector3 ball = worldOf(*w.animator, left ? HumanoidRig::ToeL : HumanoidRig::ToeR);
                if (foot.planted && was[i] && foot.pitch <= 0.f) worst = std::max(worst, std::hypot(ball.x - last[i].x, ball.z - last[i].z));
                last[i] = ball;
                was[i] = foot.planted && foot.pitch <= 0.f;
            }
        });
        INFO("fast " << fast << " slip " << worst << " steps " << steps);
        CHECK(worst < (fast ? 0.016f : 0.008f));// per frame, at the moment the toes leave
        CHECK(steps > (fast ? 12 : 9));
    }
}

TEST_CASE("changing direction, feet land where the body goes") {

    // How far footholds are from the path the body then takes over them, in metres: the mean over the
    // steps after the change. `ahead` off is a driver that does not say where it is going.
    const auto level = floorOnly();
    const auto missAt = [&](int change, bool fast, const CharacterController::Input& then, bool ahead) {
        Walker w(*level);
        struct Step {
            Vector3 foot;
            std::size_t at;
        };
        std::vector<Step> steps;
        std::vector<Vector3> path;
        w.animator->onFootstep([&](bool, const Vector3& p, float) { steps.push_back({p, path.size()}); });
        for (int i = 0; i < change + 130; ++i) {
            w.controller.update(dt, i < change ? forward(fast) : then);
            w.controller.place(*w.model);
            auto motion = w.controller.motion();
            if (!ahead) motion.ahead.clear();
            path.push_back(motion.position);
            w.animator->update(dt, motion);
        }
        float sum = 0.f;
        int n = 0;
        for (const auto& s : steps) {
            if (s.at < static_cast<std::size_t>(change) || s.at > static_cast<std::size_t>(change) + 90) continue;
            float nearest = 1e9f;
            for (std::size_t i = s.at; i < std::min(s.at + 30, path.size()); ++i) nearest = std::min(nearest, s.foot.distanceTo(path[i]));
            sum += nearest;
            ++n;
        }
        REQUIRE(n >= 2);
        return sum / static_cast<float>(n);
    };
    // the change can come at any moment of a stride
    const auto miss = [&](bool fast, const CharacterController::Input& then, bool ahead) {
        float sum = 0.f;
        for (int k = 0; k < 8; ++k) sum += missAt(110 + 8 * k, fast, then, ahead);
        return sum / 8.f;
    };
    for (const bool fast : {false, true}) {
        auto left = forward(fast), back = forward(fast);
        left.forward = 0.f;
        left.strafe = 1.f;
        back.forward = -1.f;
        for (const auto& then : {left, back}) {
            const float with = miss(fast, then, true), without = miss(fast, then, false);
            INFO((fast ? "run" : "walk") << (then.strafe > 0.f ? " left" : " back") << ": " << with << " m, not knowing the path " << without << " m");
            CHECK(with < 0.16f);
            CHECK(with < without + 0.01f);
        }
    }
}

TEST_CASE("a change of direction holds up at any moment of the stride") {

    const auto level = floorOnly();
    struct Change {
        const char* name;
        bool fast, view;
        float forward, strafe;
    };
    for (const auto& change : {Change{"left", true, false, 0, 1}, Change{"back", true, false, -1, 0}, Change{"back and left", true, false, -1, 1},
                               Change{"to a sidestep", true, true, 0, 1}, Change{"back", false, false, -1, 0}}) {
        float lowest = 1e9f, slip = 0.f;
        for (int at = 100; at < 145; at += 5) {
            Walker w(*level);
            w.controller.settings.facing = change.view ? CharacterController::Facing::View : CharacterController::Facing::Movement;
            auto then = forward(change.fast);
            then.forward = change.forward;
            then.strafe = change.strafe;
            Vector3 last[2];
            bool was[2] = {false, false};
            for (int i = 0; i < at + 70; ++i) {
                w.step(i < at ? forward(change.fast) : then);
                for (const int f : {0, 1}) {
                    const auto foot = w.animator->foot(f == 0);
                    const Vector3 ball = worldOf(*w.animator, f == 0 ? HumanoidRig::ToeL : HumanoidRig::ToeR);
                    const bool stands = foot.planted && foot.pitch <= 0.f;
                    if (i > at && stands && was[f]) slip = std::max(slip, std::hypot(ball.x - last[f].x, ball.z - last[f].z));
                    last[f] = ball;
                    was[f] = stands;
                }
                if (i > at) lowest = std::min(lowest, worldOf(*w.animator, HumanoidRig::Pelvis).y);
            }
        }
        INFO((change.fast ? "run, then " : "walk, then ") << change.name << ": hips down to " << lowest << " m, slip " << slip << " m per frame");
        CHECK(lowest > 0.80f);// standing they are at 0.97
        CHECK(slip < 0.05f);
    }
}

TEST_CASE("in a bend the legs pass each other without crossing") {

    const auto level = floorOnly();
    // the smallest distance between the two shins' centre lines
    const auto gap = [](const Walker& w) {
        const Vector3 kneeL = worldOf(*w.animator, HumanoidRig::CalfL), ankleL = worldOf(*w.animator, HumanoidRig::FootL);
        const Vector3 kneeR = worldOf(*w.animator, HumanoidRig::CalfR), ankleR = worldOf(*w.animator, HumanoidRig::FootR);
        float closest = 1e9f;
        for (int i = 0; i <= 10; ++i) {
            for (int k = 0; k <= 10; ++k) {
                const Vector3 l = kneeL + (ankleL - kneeL) * (0.1f * static_cast<float>(i));
                const Vector3 r = kneeR + (ankleR - kneeR) * (0.1f * static_cast<float>(k));
                closest = std::min(closest, l.distanceTo(r));
            }
        }
        return closest;
    };
    for (const bool fast : {false, true}) {
        for (const bool slalom : {false, true}) {
            Walker w(*level, {0.f, 0.f, -8.f});
            float closest = 1e9f;
            for (int i = 0; i < 480; ++i) {
                const float t = static_cast<float>(i) * dt - 1.f;
                auto input = forward(fast);
                if (t > 0.f) input.viewYaw = slalom ? std::sin(2.6f * t) : 1.2f * t;
                w.step(input);
                if (i > 30) closest = std::min(closest, gap(w));
            }
            INFO((fast ? "run" : "walk") << (slalom ? " slalom" : " circle") << ": shins " << closest << " m apart");
            CHECK(closest > (slalom ? 0.055f : 0.09f));
        }
    }
}

TEST_CASE("running, the trunk leans into it") {

    const auto level = floorOnly();
    box(*level, 4.f, 0.f, 0.f, 0.5f, 3.f, 70.f);
    // degrees from upright: forward, and to the left
    const auto lean = [](const Walker& w) {
        const Vector3 up = worldOf(*w.animator, HumanoidRig::Neck) - worldOf(*w.animator, HumanoidRig::Pelvis);
        const float yaw = w.controller.yaw(), s = std::sin(yaw), c = std::cos(yaw);
        return std::pair{std::atan2(up.x * s + up.z * c, up.y) * math::RAD2DEG, std::atan2(up.x * c - up.z * s, up.y) * math::RAD2DEG};
    };
    const auto mean = [&](Walker& w, float seconds, const CharacterController::Input& input) {
        float ahead = 0.f, left = 0.f, n = 0.f;
        w.run(seconds, input, [&] {
            const auto [a, l] = lean(w);
            ahead += a;
            left += l;
            n += 1.f;
        });
        return std::pair{ahead / n, left / n};
    };
    {
        Walker w(*level, {0.f, 0.f, -20.f});
        w.run(1.f, forward());
        CHECK(std::abs(mean(w, 2.f, forward()).first) < 3.f);
    }
    Walker w(*level, {0.f, 0.f, -20.f});
    w.run(0.4f, forward(true));
    CHECK(lean(w).first > 8.f);// from the first step
    w.run(1.f, forward(true));
    const auto straight = mean(w, 2.f, forward(true));
    CHECK(straight.first > 11.f);
    CHECK(straight.first < 20.f);
    CHECK(std::abs(straight.second) < 2.f);
    {// along a wall the path ahead ends at every moment, but the run does not
        Walker along(*level, {3.4f, 0.f, -20.f});
        auto into = forward(true);
        into.strafe = 0.6f;
        along.run(1.5f, into);
        CHECK(mean(along, 2.f, into).first > 7.f);
    }
    {// and into a bend
        Walker bend(*level, {-6.f, 0.f, -10.f});
        bend.run(1.5f, forward(true));
        float left = 0.f;
        for (int i = 0; i < 90; ++i) {
            auto input = forward(true);
            input.viewYaw = 1.5f * static_cast<float>(i) * dt;
            bend.step(input);
            if (i > 30) left += lean(bend).second / 59.f;
        }
        CHECK(left > 5.f);
    }
}

TEST_CASE("gestures go there and back as an arm does") {

    const auto level = floorOnly();
    CHECK(HumanoidGesture::names().size() == 20);
    CHECK_FALSE(HumanoidGesture::named("fly"));

    const auto idle = [&] {
        Walker w(*level);
        w.run(1.f, {});
        return std::array{worldOf(*w.animator, HumanoidRig::HandL), worldOf(*w.animator, HumanoidRig::HandR)};
    }();
    for (const auto& name : HumanoidGesture::names()) {
        Walker w(*level);
        w.run(0.2f, {});
        const auto gesture = HumanoidGesture::named(name);
        REQUIRE(gesture);
        CHECK(gesture->name == name);
        w.animator->play(*gesture);
        CHECK(w.animator->playing() == name);

        Vector3 before[2][2];
        float fastest = 0.f, moved = 0.f, under = 0.f;
        bool finite = true;
        const int frames = static_cast<int>((gesture->length > 0.f ? gesture->length + 0.3f : 4.f) / dt);
        for (int i = 0; i < frames; ++i) {
            if (gesture->length == 0.f && i == static_cast<int>(2.6f / dt)) w.animator->stop();
            w.step({});
            for (const int side : {0, 1}) {
                const int o = side * (HumanoidRig::ClavicleR - HumanoidRig::ClavicleL);
                const auto at = [&](HumanoidRig::Joint j) { return worldOf(*w.animator, static_cast<HumanoidRig::Joint>(j + o)); };
                const Vector3 shoulder = at(HumanoidRig::UpperArmL), elbow = at(HumanoidRig::LowerArmL), hand = at(HumanoidRig::HandL);
                finite = finite && std::isfinite(hand.x + hand.y + hand.z);
                if (i > 1) fastest = std::max(fastest, (hand - before[0][side] * 2.f + before[1][side]).length() / (dt * dt));
                before[1][side] = before[0][side];
                before[0][side] = hand;
                moved = std::max(moved, hand.distanceTo(idle[side]));
                // The hand leads: the forearm does not hang from an elbow that is up already.
                if (elbow.y > shoulder.y - 0.10f && hand.y < elbow.y - 0.06f) under += dt;
            }
        }
        INFO(name << ": moves the hands " << moved << " m, at most " << fastest << " m/s2, forearm under a raised elbow for " << under << " s");
        CHECK(finite);
        CHECK(fastest < 200.f);
        if (name != "pick up") CHECK(under < 0.06f);// bent down, the arms hang
        if (name != "nod" && name != "shake head") CHECK(moved > 0.15f);
        // over, and as before
        CHECK(w.animator->playing().empty());
        w.run(0.6f, {});
        CHECK(worldOf(*w.animator, HumanoidRig::HandL).distanceTo(idle[0]) < 0.03f);
        CHECK(worldOf(*w.animator, HumanoidRig::HandR).distanceTo(idle[1]) < 0.03f);
    }
}

TEST_CASE("gestures reach what they are about") {

    const auto level = floorOnly();
    {// the palms meet, and the hands do not pass through each other
        Walker w(*level);
        w.animator->play(HumanoidGesture::clap());
        float closest = 1.f, widest = 0.f;
        w.run(0.5f, {});
        w.run(1.2f, {}, [&] {
            const float gap = worldOf(*w.animator, HumanoidRig::HandL).distanceTo(worldOf(*w.animator, HumanoidRig::HandR));
            closest = std::min(closest, gap);
            widest = std::max(widest, gap);
        });
        CHECK(closest > 0.045f);
        CHECK(closest < 0.075f);
        CHECK(widest > 0.18f);
    }
    for (const Vector3 target : {Vector3(3.f, 0.3f, 2.f), Vector3(-2.f, 3.f, 1.f), Vector3(-0.5f, 1.4f, 5.f)}) {// the arm points at it
        Walker w(*level);
        w.animator->play(HumanoidGesture::point(target));
        w.run(1.f, {});
        const bool left = target.x > 1.f;
        const Vector3 shoulder = worldOf(*w.animator, left ? HumanoidRig::UpperArmL : HumanoidRig::UpperArmR);
        const Vector3 hand = worldOf(*w.animator, left ? HumanoidRig::HandL : HumanoidRig::HandR);
        Vector3 arm = hand - shoulder, way = target - shoulder;
        CHECK(arm.angleTo(way) * math::RAD2DEG < 3.f);
        CHECK(arm.length() > 0.5f);
    }
    for (const float seat : {0.40f, 0.52f}) {// it sits on the bench there is, and gets up to walk
        const auto room = floorOnly();
        box(*room, 0.f, 0.f, -0.52f, 1.5f, seat, 0.45f);
        Walker w(*room);
        const auto hips = [&] { return worldOf(*w.animator, HumanoidRig::ThighL); };
        const float standing = hips().y;
        w.animator->play(HumanoidGesture::sit());
        w.run(1.6f, {});
        INFO("seat " << seat << ", hips at " << hips().y << ", " << hips().z);
        CHECK_THAT(hips().y - seat, WithinAbs(0.116f, 0.02f));
        CHECK(hips().z < -0.35f);
        for (const bool left : {true, false}) CHECK_THAT(w.animator->foot(left).position.y, WithinAbs(0.f, 1e-3f));
        w.run(1.f, forward());
        CHECK(w.animator->playing().empty());
        CHECK(hips().y > standing - 0.08f);
    }
    {// one that leaves the legs alone goes on at a run
        Walker w(*level, {0.f, 0.f, -10.f}), other(*level, {0.f, 0.f, -10.f});
        w.run(1.f, forward(true));
        other.run(1.f, forward(true));
        w.animator->play(HumanoidGesture::wave());
        for (int i = 0; i < 90; ++i) {
            w.step(forward(true));
            other.step(forward(true));
            CHECK(w.animator->foot(true).position.distanceTo(other.animator->foot(true).position) < 1e-5f);
        }
        CHECK(w.animator->playing() == "wave");
        CHECK(worldOf(*w.animator, HumanoidRig::HandR).y > worldOf(*w.animator, HumanoidRig::UpperArmR).y + 0.1f);
        // and a new one takes its place
        w.animator->play(HumanoidGesture::crossArms());
        CHECK(w.animator->playing() == "cross arms");
        w.animator->reset(w.controller.motion());
        CHECK(w.animator->playing().empty());
    }
}

TEST_CASE("feet land on the treads of a stair, and the body climbs with them") {

    const auto level = stairs();
    Walker w(*level);
    float worst = 0.f;
    int onTreads = 0;
    w.animator->onFootstep([&](bool, const Vector3& p, float) {
        const int step = p.z < 3.f ? 0 : std::min(8, static_cast<int>((p.z - 3.f) / kTread) + 1);
        worst = std::max(worst, std::abs(p.y - kRise * static_cast<float>(step)));
        if (step > 0 && step < 8) ++onTreads;
    });
    w.run(6.5f, forward());
    INFO("off by " << worst << ", steps on treads " << onTreads);
    CHECK(worst < 0.002f);
    CHECK(onTreads >= 4);
    CHECK_THAT(w.controller.position().y, WithinAbs(8 * kRise, 1e-3));
    CHECK(worldOf(*w.animator, HumanoidRig::Pelvis).y > 8 * kRise + 0.85f);
}

TEST_CASE("running down the stairs, feet land on treads too") {

    const auto level = stairs();
    Walker w(*level, {0, 8 * kRise, 9.f}, math::PI);
    float worst = 0.f;
    int onTreads = 0;
    w.animator->onFootstep([&](bool, const Vector3& p, float) {
        const int step = p.z < 3.f ? 0 : std::min(8, static_cast<int>((p.z - 3.f) / kTread) + 1);
        worst = std::max(worst, std::abs(p.y - kRise * static_cast<float>(step)));
        if (step > 0 && step < 8) ++onTreads;
    });
    auto input = forward(true);
    input.viewYaw = math::PI;
    float was = 0.f, fastest = 0.f;
    w.run(4.f, input, [&] {// the hips go down with the stair, 2.1 m/s at this speed, not in a plunge
        const float y = worldOf(*w.animator, HumanoidRig::Pelvis).y;
        if (was > 0.f) fastest = std::max(fastest, (was - y) / dt);
        was = y;
    });
    INFO("off by " << worst << ", steps on treads " << onTreads << ", hips fall at up to " << fastest << " m/s");
    CHECK(fastest < 4.f);
    CHECK(worst < 0.002f);
    CHECK(onTreads >= 1);// a running step spans more than half the stair
    CHECK(w.controller.position().y < 0.01f);
}

TEST_CASE("a ledge as high as the controller steps is stepped down, not fallen off") {

    const float ledge = CharacterController::Settings{}.stepHeight;
    const auto level = floorOnly();
    box(*level, 0, 0, -12, 4, ledge, 30);// ends at z = 3
    for (const bool fast : {false, true}) {
        Walker w(*level, {0, ledge, 0});
        w.run(0.5f, forward(fast));
        Vector3 before[2];
        const auto ankles = [&](Vector3 (&at)[2]) {
            w.model->updateMatrixWorld(true);
            at[0] = worldOf(*w.animator, HumanoidRig::FootL);
            at[1] = worldOf(*w.animator, HumanoidRig::FootR);
            return worldOf(*w.animator, HumanoidRig::Pelvis).y;
        };
        float hips = ankles(before), quickest = 0.f, fall = 0.f;
        bool flew = false;
        w.run(fast ? 2.5f : 4.f, forward(fast), [&] {
            Vector3 now[2];
            const float y = ankles(now);
            for (int i = 0; i < 2; ++i) {
                quickest = std::max(quickest, now[i].distanceTo(before[i]) / dt);
                before[i] = now[i];
            }
            fall = std::max(fall, (hips - y) / dt);
            hips = y;
            flew = flew || !w.controller.grounded();
        });
        INFO((fast ? "running" : "walking") << ": a foot moves at up to " << quickest << " m/s, the hips fall at " << fall << " m/s");
        CHECK(w.controller.position().z > 4.f);
        CHECK_FALSE(flew);
        CHECK(quickest < (fast ? 12.f : 10.f));
        CHECK(fall < (fast ? 1.8f : 1.5f));
    }
}

TEST_CASE("a steep flight is climbed and descended tread by tread") {

    constexpr float rise = 0.30f, tread = 0.34f;
    constexpr int steps = 6;
    for (const bool up : {true, false}) {
        const auto level = floorOnly();
        for (int i = 0; i < steps; ++i) {
            box(*level, 0, 0, 3.f + tread * (static_cast<float>(i) + 0.5f), 4, rise * static_cast<float>(up ? i + 1 : steps - 1 - i) + 0.001f, tread);
        }
        if (up) {
            box(*level, 0, 0, 3.f + tread * steps + 10.f, 4, rise * steps, 20);
        } else {
            box(*level, 0, 0, -12, 4, rise * steps, 30);
        }
        Walker w(*level, {0, up ? 0.f : rise * steps, 0});
        const HumanoidRig::Joint joints[2] = {HumanoidRig::FootL, HumanoidRig::FootR};
        w.model->updateMatrixWorld(true);
        Vector3 before[2] = {worldOf(*w.animator, joints[0]), worldOf(*w.animator, joints[1])};
        float quickest = 0.f, widest = 0.f;
        w.run(5.5f, forward(), [&] {
            w.model->updateMatrixWorld(true);
            for (int i = 0; i < 2; ++i) {
                const auto now = worldOf(*w.animator, joints[i]);
                quickest = std::max(quickest, now.distanceTo(before[i]) / dt);
                before[i] = now;
            }
            const auto l = w.animator->foot(true), r = w.animator->foot(false);
            if (l.planted && r.planted) widest = std::max(widest, std::abs(l.position.y - r.position.y));
        });
        INFO((up ? "up" : "down") << ": a foot moves at up to " << quickest << " m/s, the feet stand up to " << widest << " m apart in height");
        CHECK(std::abs(w.controller.position().y - (up ? rise * steps : 0.f)) < 0.02f);
        CHECK(widest < 1.5f * rise);// no tread is skipped
        CHECK(quickest < 10.f);
    }
}

TEST_CASE("down an ordinary stair he takes one tread at a time, the first one too") {

    constexpr float rise = 0.17f, tread = 0.30f;
    constexpr int steps = 9;
    const float speed = GENERATE(1.2f, 1.45f, 1.6f);
    const auto level = floorOnly();
    for (int i = 0; i < steps; ++i) box(*level, 0, 0, 3.f + tread * (static_cast<float>(i) + 0.5f), 4, rise * static_cast<float>(steps - 1 - i) + 0.001f, tread);
    box(*level, 0, 0, 1.5f, 4, rise * steps, 3);
    for (const float from : {0.4f, 0.6f, 0.8f, 1.f}) {
        Walker w(*level, {0, rise * steps, from});
        w.controller.settings.walkSpeed = speed;
        float widest = 0.f;
        w.run(6.5f, forward(), [&] {
            const auto l = w.animator->foot(true), r = w.animator->foot(false);
            if (l.planted && r.planted) widest = std::max(widest, std::abs(l.position.y - r.position.y));
        });
        INFO("at " << speed << " m/s from " << from << ": the feet stand up to " << widest << " m apart in height");
        CHECK(w.controller.position().y < 0.01f);
        CHECK(widest < 1.5f * rise);
    }
}

TEST_CASE("up an ordinary stair he takes one tread at a time and stays over his feet") {

    constexpr float rise = 0.165f, tread = 0.30f;
    constexpr int steps = 9;
    const float speed = GENERATE(1.2f, 1.45f);
    const auto level = floorOnly();
    for (int i = 0; i < steps; ++i) box(*level, 0, 0, 3.f + tread * (static_cast<float>(i) + 0.5f), 4, rise * static_cast<float>(i + 1), tread);
    box(*level, 0, 0, 3.f + tread * steps + 3.f, 4, rise * steps, 6);
    for (const float from : {0.f, 0.2f, 0.4f, 0.6f}) {
        Walker w(*level, {0, 0, from});
        w.controller.settings.walkSpeed = speed;
        float widest = 0.f, reaches = 0.f;
        int lands = 0;
        bool was[2] = {true, true};
        w.run(7.5f, forward(), [&] {
            const HumanoidAnimator::Foot feet[2] = {w.animator->foot(true), w.animator->foot(false)};
            const float z = w.controller.position().z;
            if (feet[0].planted && feet[1].planted) widest = std::max(widest, std::abs(feet[0].position.y - feet[1].position.y));
            for (int i = 0; i < 2; ++i) {
                if (feet[i].planted && !was[i] && z > 3.f + tread && z < 3.f + tread * (steps - 1)) {
                    reaches += feet[i].position.z - z;
                    ++lands;
                }
                was[i] = feet[i].planted;
            }
        });
        INFO("at " << speed << " m/s from " << from << ": the feet stand up to " << widest << " m apart in height and land " << reaches / static_cast<float>(lands) << " m ahead");
        CHECK(w.controller.position().y > rise * steps - 0.01f);
        CHECK(widest < 1.5f * rise);
        CHECK(reaches / static_cast<float>(lands) < 0.32f);
    }
}

TEST_CASE("walking, the leg that carries is nearly straight") {

    const auto level = floorOnly();
    Walker w(*level);
    w.run(2.f, forward());
    std::vector<float> bends;
    w.run(3.f, forward(), [&] {
        w.model->updateMatrixWorld(true);
        for (const bool left : {true, false}) {
            if (!w.animator->foot(left).planted) continue;
            const auto hip = worldOf(*w.animator, left ? HumanoidRig::ThighL : HumanoidRig::ThighR);
            const auto knee = worldOf(*w.animator, left ? HumanoidRig::CalfL : HumanoidRig::CalfR);
            const auto ankle = worldOf(*w.animator, left ? HumanoidRig::FootL : HumanoidRig::FootR);
            bends.push_back((knee - hip).angleTo(ankle - knee) * math::RAD2DEG);
        }
    });
    REQUIRE(!bends.empty());
    std::nth_element(bends.begin(), bends.begin() + static_cast<long>(bends.size() / 2), bends.end());
    const float median = bends[bends.size() / 2];
    INFO("the knee is bent by " << median << " degrees");
    CHECK(median < 16.f);
}

TEST_CASE("he walks with a person's steps, knees and feet") {

    // Against what is measured on people: longer and quicker steps with the speed, a foot on the ground
    // for a little under two thirds of the stride, a knee that is nearly straight as the heel lands,
    // gives as it takes the weight and folds to some 60 degrees in the air, and a foot that swings at
    // about four times the walking speed and no more.
    struct Person {
        float speed, steps, length;// m/s, a minute, m
    };
    const auto level = floorOnly();
    for (const auto& person : {Person{0.9f, 87.f, 0.62f}, Person{1.2f, 102.f, 0.71f}, Person{1.45f, 113.f, 0.77f}, Person{1.7f, 124.f, 0.82f}}) {
        Walker w(*level, {0, 0, -20});
        w.controller.settings.walkSpeed = person.speed;
        w.run(3.f, forward());
        const HumanoidRig::Joint thigh[] = {HumanoidRig::ThighL, HumanoidRig::ThighR}, calf[] = {HumanoidRig::CalfL, HumanoidRig::CalfR}, foot[] = {HumanoidRig::FootL, HumanoidRig::FootR};
        int steps = 0, planted = 0, frames = 0;
        float contact = 0.f, straight = 1e9f, folded = 0.f, gives = 0.f, swings = 0.f, apart = 0.f, lowest = 1e9f, highest = 0.f;
        Vector3 before[2];
        bool was[2] = {true, true};
        float since[2] = {9.f, 9.f};
        const float from = w.controller.position().z;
        w.run(10.f, forward(), [&] {
            w.model->updateMatrixWorld(true);
            for (int i = 0; i < 2; ++i) {
                const Vector3 ankle = worldOf(*w.animator, foot[i]);
                const Vector3 bend = worldOf(*w.animator, calf[i]);
                const float knee = (bend - worldOf(*w.animator, thigh[i])).angleTo(ankle - bend) * math::RAD2DEG;
                const bool on = w.animator->foot(i == 0).planted;
                since[i] = on ? since[i] + dt : 0.f;
                if (on && !was[i]) {
                    ++steps;
                    contact = std::max(contact, knee);
                    apart += std::abs(ankle.x - worldOf(*w.animator, foot[1 - i]).x);
                }
                if (on && since[i] > 0.05f && since[i] < 0.25f) gives = std::max(gives, knee);
                straight = std::min(straight, knee);
                folded = std::max(folded, knee);
                if (frames > 0) swings = std::max(swings, ankle.distanceTo(before[i]) / dt);
                before[i] = ankle;
                was[i] = on;
                planted += on;
            }
            const float hips = worldOf(*w.animator, HumanoidRig::Pelvis).y;
            lowest = std::min(lowest, hips);
            highest = std::max(highest, hips);
            ++frames;
        });
        const float speed = (w.controller.position().z - from) / 10.f, perMinute = static_cast<float>(steps) * 6.f;
        const float stance = static_cast<float>(planted) / static_cast<float>(2 * frames);
        INFO(speed << " m/s: " << perMinute << " steps a minute, " << speed * 60.f / perMinute << " m long, on the ground " << stance << ", ankles " << apart / static_cast<float>(steps)
                   << " m apart, knee " << contact << " at the landing, " << gives << " under the weight, " << straight << " to " << folded << ", ankle up to " << swings << " m/s, hips move by "
                   << highest - lowest);
        CHECK_THAT(speed, WithinAbs(person.speed, 0.03));
        CHECK_THAT(perMinute, WithinAbs(person.steps, 7.));
        CHECK_THAT(speed * 60.f / perMinute, WithinAbs(person.length, 0.05));
        CHECK(stance > 0.57f);
        CHECK(stance < 0.68f);
        CHECK(apart / static_cast<float>(steps) > 0.08f);
        CHECK(apart / static_cast<float>(steps) < 0.14f);
        CHECK(contact < 17.f);// the model's knee is some 5 degrees bent at rest
        CHECK(straight > 0.5f);
        CHECK(gives > contact + 3.f);
        CHECK(gives < 26.f);
        CHECK(folded > 50.f);
        CHECK(folded < 73.f);
        CHECK(swings > 3.2f * speed);
        CHECK(swings < 4.8f * speed);
        CHECK(highest - lowest > 0.015f);
        CHECK(highest - lowest < 0.05f);
    }
}

TEST_CASE("stopped at any moment of a stride, he brings his feet together") {

    const auto level = floorOnly();
    const auto rests = [](const Walker& w) {
        const auto l = w.animator->foot(true), r = w.animator->foot(false);
        CHECK(l.planted);
        CHECK(r.planted);
        CHECK(std::abs(l.position.z - r.position.z) < 0.14f);
        for (const auto& f : {l, r}) CHECK(std::abs(f.position.z - w.controller.position().z) < 0.14f);
    };
    for (const float speed : {1.f, 0.55f}) {
        for (int k = 0; k < 20; ++k) {
            INFO("speed " << speed << ", after " << 60 + 3 * k << " frames");
            Walker w(*level);
            auto input = forward();
            input.forward = speed;
            w.run(static_cast<float>(60 + 3 * k) * dt, input);
            w.run(1.6f, {});
            rests(w);
            // and again when he goes on for a moment only, in the middle of coming to rest
            w.run(static_cast<float>(12 + 2 * k) * dt, input);
            w.run(static_cast<float>(4 + k) * dt, {});
            w.run(static_cast<float>(10 + 3 * k) * dt, input);
            w.run(1.6f, {});
            rests(w);
        }
    }
}

TEST_CASE("the path ahead goes on up a steep flight") {

    const auto [rise, tread] = GENERATE(std::pair{0.30f, 0.34f}, std::pair{0.20f, 0.25f}, std::pair{0.30f, 0.30f}, std::pair{0.17f, 0.29f});
    const auto level = floorOnly();
    for (int i = 0; i < 6; ++i) box(*level, 0, 0, 3.f + tread * (static_cast<float>(i) + 0.5f), 4, rise * static_cast<float>(i + 1), tread);
    box(*level, 0, 0, 3.f + tread * 6.f + 1.f, 4, rise * 6.f, 2);
    box(*level, 0, 0, 3.f + tread * 6.f + 2.5f, 4, 6.f, 1);// a wall at the end of it
    Walker w(*level, {0, 0, 1.f});
    w.run(7.f, forward(), [&] {
        const auto motion = w.controller.motion();
        REQUIRE_FALSE(motion.ahead.empty());
        const float end = motion.ahead.back().position.z;
        const float wall = 3.f + tread * 6.f + 2.f, at = w.controller.position().z;
        if (at < wall - 1.5f) CHECK(end > at + 0.6f);// a second on: no riser stops it
        CHECK(end < wall);
    });
    CHECK(w.controller.position().y > 6.f * rise - 0.02f);
}

TEST_CASE("on stairs of any steepness no leg leaps, and no foot stands in a step") {

    struct Flight {
        float rise, tread, speed;
    };
    for (const auto& flight : {Flight{0.17f, 0.29f, 1.45f}, Flight{0.25f, 0.29f, 1.45f}, Flight{0.25f, 0.28f, 1.8f}, Flight{0.30f, 0.30f, 1.6f}, Flight{0.30f, 0.30f, 2.f}, Flight{0.30f, 0.36f, 1.46f}}) {
        const auto level = floorOnly();
        constexpr int n = 6;
        const float run = flight.tread * n, top = flight.rise * n;
        for (int i = 0; i < n; ++i) {
            box(*level, 0, 0, 1.f + flight.tread * (static_cast<float>(i) + 0.5f), 6, flight.rise * static_cast<float>(i + 1), flight.tread);
            box(*level, 0, 0, 3.f + run + flight.tread * (static_cast<float>(i) + 0.5f), 6, flight.rise * static_cast<float>(n - i), flight.tread);
        }
        box(*level, 0, 0, 2.f + run, 6, top, 2);
        const auto height = [&](float z) {
            const float up = (z - 1.f) / flight.tread, down = (z - 3.f - run) / flight.tread;
            if (up < 0.f || down >= n) return 0.f;
            if (up < n) return flight.rise * (std::floor(up) + 1.f);
            return down < 0.f ? top : flight.rise * (n - std::floor(down));
        };
        Walker w(*level, {0, 0, -0.5f});
        w.controller.settings.walkSpeed = flight.speed;
        w.run(0.5f, forward());
        const HumanoidRig::Joint thigh[] = {HumanoidRig::ThighL, HumanoidRig::ThighR}, calf[] = {HumanoidRig::CalfL, HumanoidRig::CalfR}, foot[] = {HumanoidRig::FootL, HumanoidRig::FootR};
        Vector3 before[2], was[2];
        float leaps = 0.f, turns = 0.f, off = 0.f, inside = 0.f, behind = 0.f, longest = 0.f, stands[2] = {};
        bool first = true;
        w.run((7.f + 2.f * run) / flight.speed, forward(), [&] {
            w.model->updateMatrixWorld(true);
            for (int i = 0; i < 2; ++i) {
                const Vector3 hip = worldOf(*w.animator, thigh[i]), way = (worldOf(*w.animator, calf[i]) - hip).normalize();
                if (!first) turns = std::max(turns, way.angleTo(before[i]) * math::RAD2DEG);
                before[i] = way;
                const Vector3 ankle = worldOf(*w.animator, foot[i]);
                if (!first) leaps = std::max(leaps, ankle.distanceTo(was[i]));
                was[i] = ankle;
                const auto f = w.animator->foot(i == 0);
                stands[i] = f.planted ? stands[i] + dt : 0.f;
                if (f.planted) {
                    if (stands[i] > 0.08f) off = std::max(off, std::abs(f.position.y - height(f.position.z)));// where the plan changes late it is still coming down
                    const float ball = f.position.z + 0.12f;// where the ball of the foot is
                    inside = std::max(inside, height(ball) - height(f.position.z));
                }
            }
            first = false;
            // the legs keep up with the body, on the way down too
            const float body = w.controller.position().z;
            behind = std::max(w.animator->foot(true).position.z, w.animator->foot(false).position.z) < body - 0.06f ? behind + dt : 0.f;
            longest = std::max(longest, behind);
        });
        INFO(flight.rise << " x " << flight.tread << " at " << flight.speed << " m/s: a thigh turns " << turns << " degrees and an ankle moves " << leaps << " m in a frame, a foot stands "
                         << off << " m off its tread and " << inside << " m under the next, both are behind the body for " << longest << " s");
        CHECK(longest < 0.25f);
        CHECK(turns < 32.f);
        CHECK(leaps < 0.25f);
        CHECK(off < 0.03f);
        CHECK(inside < 0.01f);
        CHECK(w.controller.position().y < 0.02f);
    }
}

TEST_CASE("down a flight steeper than any stair he does not stand on air") {

    constexpr float rise = 0.35f, tread = 0.30f;
    constexpr int n = 6;
    const auto level = floorOnly();
    box(*level, 0, 0, -1.f, 4, rise * n, 2);
    for (int i = 0; i < n - 1; ++i) box(*level, 0, 0, tread * (static_cast<float>(i) + 0.5f), 4, rise * static_cast<float>(n - 1 - i), tread);
    for (const float speed : {1.f, 1.45f, 1.6f}) {
        for (const float from : {-1.9f, -1.7f, -1.5f}) {
            Walker w(*level, {0, rise * n, from});
            w.controller.settings.walkSpeed = speed;
            float off = 0.f, since[2] = {};
            w.run(5.f, forward(), [&] {
                for (int i = 0; i < 2; ++i) {
                    const auto f = w.animator->foot(i == 0);
                    since[i] = f.planted ? since[i] + dt : 0.f;
                    const float down = f.position.z / tread;
                    const float ground = down < 0.f ? rise * n : rise * std::max(n - 1 - std::floor(down), 0.f);
                    if (since[i] > 0.12f) off = std::max(off, std::abs(f.position.y - ground));// where the plan changes late it is still coming down
                }
            });
            INFO("at " << speed << " m/s from " << from << ": a foot stands " << off << " m off the ground");
            CHECK(off < 0.03f);
            CHECK(w.controller.position().y < 0.02f);
        }
    }
}

TEST_CASE("walking in a tight circle no limb turns over") {

    const auto level = floorOnly();
    for (const float speed : {0.9f, 1.45f}) {
        for (const float turns : {-4.f, 2.5f, 4.f}) {
            Walker w(*level);
            w.controller.settings.walkSpeed = speed;
            const HumanoidRig::Joint from[] = {HumanoidRig::ThighL, HumanoidRig::ThighR, HumanoidRig::Pelvis, HumanoidRig::Pelvis}, to[] = {HumanoidRig::FootL, HumanoidRig::FootR, HumanoidRig::HandL, HumanoidRig::HandR};
            Vector3 before[4];
            float leaps = 0.f, yaws = 0.f, was[2] = {};
            auto input = forward();
            int frame = 0;
            w.run(6.f, input, [] {});// up to speed, straight on
            for (; frame < 360; ++frame) {
                input.viewYaw += turns * dt;
                w.step(input);
                w.model->updateMatrixWorld(true);
                for (int i = 0; i < 4; ++i) {
                    const Vector3 at = worldOf(*w.animator, to[i]) - worldOf(*w.animator, from[i]);
                    if (frame > 0) leaps = std::max(leaps, at.distanceTo(before[i]));
                    before[i] = at;
                }
                for (int i = 0; i < 2; ++i) {
                    Vector3 toes(0, 0, 1);
                    Quaternion q;
                    w.animator->rig().node(i == 0 ? HumanoidRig::CalfL : HumanoidRig::CalfR)->getWorldQuaternion(q);
                    toes.set(1, 0, 0).applyQuaternion(q);
                    const float yaw = std::atan2(toes.x, toes.z);
                    if (frame > 0) yaws = std::max(yaws, std::abs(std::remainder(yaw - was[i], math::TWO_PI)));
                    was[i] = yaw;
                }
            }
            INFO(speed << " m/s, " << turns << " rad/s: a hand or a foot moves " << leaps << " m in a frame, a shin turns " << yaws * math::RAD2DEG << " degrees");
            CHECK(leaps < 0.20f);
            CHECK(yaws * math::RAD2DEG < 60.f);
        }
    }
}

TEST_CASE("round a bend he leans inwards and his feet point the way he goes") {

    const auto level = floorOnly();
    for (const float turns : {0.6f, -0.6f}) {
        Walker w(*level);
        auto input = forward();
        w.run(2.f, input);
        const float inner = turns > 0.f ? 1.f : -1.f;// to the left
        float leans = 0.f, points[2] = {};
        int n = 0, on[2] = {};
        for (int i = 0; i < 480; ++i) {
            input.viewYaw += turns * dt;
            w.step(input);
            if (i < 60) continue;
            w.model->updateMatrixWorld(true);
            const Vector3 v = w.controller.velocity();
            const Vector3 left = Vector3(v.z, 0, -v.x).normalize();
            const Vector3 feet = (worldOf(*w.animator, HumanoidRig::FootL) + worldOf(*w.animator, HumanoidRig::FootR)) * 0.5f, head = worldOf(*w.animator, HumanoidRig::Head);
            leans += std::atan2((head - feet).dot(left) * inner, head.y) * math::RAD2DEG;
            ++n;
            for (int k = 0; k < 2; ++k) {
                const auto f = w.animator->foot(k == 0);
                if (!f.planted) continue;
                const Vector3 toes = worldOf(*w.animator, k == 0 ? HumanoidRig::ToeL : HumanoidRig::ToeR) - worldOf(*w.animator, k == 0 ? HumanoidRig::FootL : HumanoidRig::FootR);
                points[k] += std::atan2(toes.dot(left) * (k == 0 ? 1.f : -1.f), toes.dot(Vector3(v.x, 0, v.z).normalize())) * math::RAD2DEG;
                ++on[k];
            }
        }
        const float out[] = {points[0] / static_cast<float>(on[0]), points[1] / static_cast<float>(on[1])};
        INFO(turns << " rad/s: he leans in by " << leans / static_cast<float>(n) << " degrees, the feet point out by " << out[0] << " and " << out[1]);
        CHECK(leans / static_cast<float>(n) > 1.8f);// 5 would hold him
        CHECK(leans / static_cast<float>(n) < 6.f);
        for (const float o : out) {
            CHECK(o > -2.f);
            CHECK(o < 19.f);
        }
    }
}

TEST_CASE("walking into a wall, the feet stay in front of it") {

    const auto level = floorOnly();
    box(*level, 0, 0, 3.5f, 10, 2.5f, 1);
    for (int k = 0; k < 16; ++k) {
        Walker w(*level, {0, 0, -0.1f * static_cast<float>(k / 2)});
        w.controller.settings.walkSpeed = k % 2 ? 1.6f : 1.45f;
        float in = 0.f;
        w.run(4.f, forward(), [&] {
            w.model->updateMatrixWorld(true);
            for (const auto toe : {HumanoidRig::ToeL, HumanoidRig::ToeR}) in = std::max(in, worldOf(*w.animator, toe).z - 3.f);
        });
        INFO("from " << -0.1f * static_cast<float>(k / 2) << " at " << w.controller.settings.walkSpeed << " m/s: the ball of a foot goes " << in << " m into the wall");
        CHECK(in < 0.06f);
    }
}

TEST_CASE("turning round on the spot, the feet step round with the body") {

    const auto level = floorOnly();
    Walker w(*level);
    w.run(0.5f, {});
    CharacterController::Input input;
    w.controller.settings.facing = CharacterController::Facing::View;
    input.viewYaw = 3.1f;
    w.model->updateMatrixWorld(true);
    Vector3 before[2] = {worldOf(*w.animator, HumanoidRig::FootL), worldOf(*w.animator, HumanoidRig::FootR)};
    float quickest = 0.f;
    w.run(2.f, input, [&] {
        w.model->updateMatrixWorld(true);
        const Vector3 now[2] = {worldOf(*w.animator, HumanoidRig::FootL), worldOf(*w.animator, HumanoidRig::FootR)};
        for (int i = 0; i < 2; ++i) {
            quickest = std::max(quickest, now[i].distanceTo(before[i]) / dt);
            before[i] = now[i];
        }
    });
    INFO("a foot moves at up to " << quickest << " m/s");
    CHECK(quickest < 4.f);
    CHECK(std::abs(std::remainder(w.controller.yaw() - 3.1f, math::TWO_PI)) < 0.05f);
}

namespace {

    // The shortest way between two lines from a to b.
    float between(const Vector3& a0, const Vector3& a1, const Vector3& b0, const Vector3& b1) {

        const Vector3 u = a1 - a0, v = b1 - b0, w = a0 - b0;
        const float a = u.dot(u), b = u.dot(v), c = v.dot(v), d = u.dot(w), e = v.dot(w), n = a * c - b * b;
        float s = n > 1e-9f ? std::clamp((b * e - c * d) / n, 0.f, 1.f) : 0.f, t = (b * s + e) / c;
        if (t < 0.f) {
            t = 0.f;
            s = std::clamp(-d / a, 0.f, 1.f);
        } else if (t > 1.f) {
            t = 1.f;
            s = std::clamp((b - d) / a, 0.f, 1.f);
        }
        return (w + u * s - v * t).length();
    }

    float betweenFeet(const HumanoidAnimator& animator) {

        const auto at = [&](HumanoidRig::Joint j) { return worldOf(animator, j); };
        const Vector3 l = at(HumanoidRig::FootL), r = at(HumanoidRig::FootR);// and on past the ball, to the toes
        return between(l, l + (at(HumanoidRig::ToeL) - l) * 1.3f, r, r + (at(HumanoidRig::ToeR) - r) * 1.3f);
    }

    float betweenShins(const HumanoidAnimator& animator) {

        const auto at = [&](HumanoidRig::Joint j) { return worldOf(animator, j); };
        return between(at(HumanoidRig::CalfL), at(HumanoidRig::FootL), at(HumanoidRig::CalfR), at(HumanoidRig::FootR));
    }

}// namespace

TEST_CASE("turning round he slows down, steps round and keeps his feet off each other") {

    const auto level = floorOnly();
    const int pace = GENERATE(0, 1, 2, 3);// standing, walking, running, crouched
    const float side = GENERATE(1.f, -1.f);
    INFO("pace " << pace << ", side " << side);

    for (int moment = 0; moment < 12; ++moment) {

        INFO("moment " << moment);
        Walker walker(*level);
        auto input = forward(pace == 2);
        input.crouch = pace == 3;
        if (pace == 0) input.forward = 0.f;
        walker.run(2.f + 0.05f * static_cast<float>(moment), input);

        const float aim = side * (math::PI - 0.02f);
        input.forward = std::cos(aim);
        input.strafe = std::sin(aim);

        float yaw = walker.controller.yaw(), slowest = 1e9f, fastest = 0.f, feet = 1e9f, shins = 1e9f, done = -1.f, slid = 0.f;
        int steps = 0;
        bool down[2] = {true, true};
        Vector3 ball[2];
        for (int k = 0; k < 110; ++k) {
            walker.step(input);
            walker.model->updateMatrixWorld(true);
            const auto& animator = *walker.animator;
            fastest = std::max(fastest, std::abs(std::remainder(walker.controller.yaw() - yaw, math::TWO_PI)) / dt);
            yaw = walker.controller.yaw();
            const auto v = walker.controller.velocity();
            const float speed = std::hypot(v.x, v.z);
            slowest = std::min(slowest, speed);
            feet = std::min(feet, betweenFeet(animator));
            shins = std::min(shins, betweenShins(animator));
            if (done < 0.f && std::abs(std::remainder(yaw - math::PI, math::TWO_PI)) < 0.2f && speed > (pace == 3 ? 0.8f : 1.25f)) done = static_cast<float>(k) * dt;
            for (int i = 0; i < 2; ++i) {
                const bool on = animator.foot(i == 0).planted;
                const Vector3 at = worldOf(animator, i == 0 ? HumanoidRig::ToeL : HumanoidRig::ToeR);
                if (on && !down[i]) ++steps;
                if (on && down[i] && k > 0) slid = std::max(slid, std::hypot(at.x - ball[i].x, at.z - ball[i].z) / dt);
                down[i] = on;
                ball[i] = at;
            }
        }
        CHECK(fastest < 4.6f);// no turntable
        CHECK(slowest < (pace == 2 ? 0.6f : 0.15f));
        CHECK(done > 0.5f);
        CHECK(done < (pace == 2 ? 1.5f : 1.1f));// and it does not take him for ever
        CHECK(steps >= 3);
        CHECK(steps <= 7);
        CHECK(feet > 0.08f);
        CHECK(shins > 0.085f);
        CHECK(slid < 1.6f);// what the ball moves as the foot rolls over it
    }
}

TEST_CASE("without a path ahead the feet follow the bend all the same") {

    // Somebody else moves the body and tells no more than where it is and how fast it goes.
    for (int moment = 0; moment < 12; ++moment) {

        INFO("moment " << moment);
        const auto model = HumanoidModel::create();
        const auto animator = HumanoidAnimator::create(*model);
        HumanoidAnimator::Motion motion;
        animator->reset(motion);
        const float speed = 1.4f, rate = 3.2f;
        const int begins = 120 + 3 * moment, turns = static_cast<int>(math::PI / rate / dt);
        float lowest = 1e9f, crossed = 0.f;
        for (int k = 0; k < begins + turns + 60; ++k) {
            if (k >= begins && k < begins + turns) motion.yaw += rate * dt;
            motion.velocity.set(speed * std::sin(motion.yaw), 0.f, speed * std::cos(motion.yaw));
            motion.position += motion.velocity * dt;
            model->position.copy(motion.position);
            animator->update(dt, motion);
            if (k < begins) continue;
            model->updateMatrixWorld(true);
            lowest = std::min(lowest, worldOf(*animator, HumanoidRig::Pelvis).y);
            const Vector3 left = worldOf(*animator, HumanoidRig::ThighL) - worldOf(*animator, HumanoidRig::ThighR);
            const Vector3 apart = worldOf(*animator, HumanoidRig::FootL) - worldOf(*animator, HumanoidRig::FootR);
            crossed = std::max(crossed, -(apart.x * left.x + apart.z * left.z) / std::hypot(left.x, left.z));
        }
        CHECK(lowest > 0.885f);// they used to land straight ahead, too far out to reach from up there
        CHECK(crossed < 0.14f);
    }
}

TEST_CASE("the body does not fall through the gaps between planks") {

    // Treads of two planks with a gap between them and nothing under them but a slope close below, as a
    // stair up a rock has.
    constexpr float rise = 0.178f, tread = 0.265f, gap = 0.009f, thick = 0.045f;
    constexpr int steps = 20;
    auto level = floorOnly();
    for (int i = 0; i < steps; ++i) {
        for (const float at : {0.f, 0.5f * tread}) {
            box(*level, 0, rise * static_cast<float>(i + 1) - thick, 3.f + tread * static_cast<float>(i) + at + 0.25f * tread,
                1.05f, thick, 0.5f * tread - gap);
        }
    }
    box(*level, 0, rise * steps - thick, 3.f + tread * steps + 5.f, 4, thick, 10);
    const float length = std::hypot(rise, tread) * steps, slope = std::atan2(rise, tread);
    auto rock = Mesh::create(BoxGeometry::create(6, 0.1f, length));
    rock->position.set(0, 0.5f * rise * steps - 0.30f, 3.f + 0.5f * tread * steps);
    rock->rotation.x = -slope;
    level->add(rock);

    for (const bool fast : {false, true}) {
        Walker walker(*level, {0, 0, 0.5f});
        float y = 0.f, slowest = 10.f, drop = 0.f;
        walker.run(9.f, forward(fast), [&] {
            const Vector3 p = walker.controller.position();
            if (p.z < 5.f + tread * steps) drop = std::max(drop, y - p.y);// (then the top ends)
            y = p.y;
            if (p.z > 3.6f && p.z < 3.f + tread * steps) slowest = std::min(slowest, walker.controller.velocity().length());
        });
        INFO((fast ? "running" : "walking"));
        CHECK(walker.controller.position().z > 3.f + tread * steps);
        CHECK(drop < 0.01f);
        CHECK(slowest > (fast ? 1.7f : 0.7f));
    }
}

TEST_CASE("at an edge the foot is not stretched down to the ground far below") {

    const auto level = floorOnly();
    box(*level, 0, 0, 0, 4, 2.5f, 4);
    for (const float z : {1.80f, 1.95f, 2.05f}) {
        Walker w(*level, {0, 2.5f, z});
        w.run(1.f, {});
        INFO("standing at " << z);
        CHECK(worldOf(*w.animator, HumanoidRig::Pelvis).y > 2.5f + 0.9f);
        for (const bool left : {true, false}) CHECK_THAT(w.animator->foot(left).position.y, WithinAbs(2.5, 0.01));
    }
}

TEST_CASE("feet follow a slope") {

    const auto level = floorOnly();
    const float a = 20.f * math::DEG2RAD;
    box(*level, 0, -0.05f - 3.f * std::sin(a) + 3.f * std::sin(a) * 2.f, 3.f + 3.f * std::cos(a), 4, 0.1f, 6, -a);
    Walker w(*level, {0, 0, 0.5f});
    w.run(4.f, forward());
    const auto ground = w.controller.groundProbe();
    for (const bool left : {true, false}) {
        const auto foot = w.animator->foot(left);
        if (!foot.planted) continue;
        const auto hit = ground(foot.position + Vector3(0, 0.3f, 0), 1.f);
        REQUIRE(hit);
        CHECK_THAT(foot.position.y, WithinAbs(hit->point.y, 2e-3));
        CHECK(hit->normal.z < -0.2f);
    }
}

TEST_CASE("running, the heel comes up behind and the thigh as far ahead as a runner's") {

    struct Leg {
        float thigh = 0.f, knee = 0.f, flick = 0.f;// the most: degrees ahead, degrees bent, metres sideways in a frame
    };
    const auto watch = [](Walker& w, float seconds) {
        Leg most;
        std::optional<float> last[2];
        w.run(seconds, forward(true), [&] {
            for (const bool left : {true, false}) {
                const Vector3 hip = worldOf(*w.animator, left ? HumanoidRig::ThighL : HumanoidRig::ThighR);
                const Vector3 knee = worldOf(*w.animator, left ? HumanoidRig::CalfL : HumanoidRig::CalfR);
                const Vector3 ankle = worldOf(*w.animator, left ? HumanoidRig::FootL : HumanoidRig::FootR);
                const Vector3 thigh = knee - hip, calf = ankle - knee;
                most.thigh = std::max(most.thigh, std::atan2(thigh.z, -thigh.y) * math::RAD2DEG);
                most.knee = std::max(most.knee, thigh.angleTo(calf) * math::RAD2DEG);
                const float out = knee.x - 0.5f * (hip.x + ankle.x);
                auto& before = last[left ? 0 : 1];
                if (before) most.flick = std::max(most.flick, std::abs(out - *before));
                before = out;
            }
        });
        return most;
    };
    {
        const auto level = floorOnly();
        Walker w(*level, {0.f, 0.f, -20.f});
        w.run(1.5f, forward(true));
        const auto [thigh, knee, flick] = watch(w, 2.f);
        INFO("level: thigh " << thigh << ", knee " << knee << ", sideways " << flick);
        CHECK(thigh > 42.f);
        CHECK(thigh < 60.f);
        CHECK(knee > 98.f);
        CHECK(knee < 122.f);
        CHECK(flick < 0.02f);
    }
    {// downhill the foot behind hangs past the vertical: the knee still points ahead
        const float a = 15.f * math::DEG2RAD, length = 18.f;
        const auto level = floorOnly();
        box(*level, 0.f, 0.5f * length * std::sin(a) - 0.05f, 0.f, 4.f, 0.1f, length, a);
        Walker w(*level, {0.f, (length - 1.f) * std::sin(a) + 0.02f, (1.f - 0.5f * length) * std::cos(a)});
        w.run(1.2f, forward(true));
        const auto [thigh, knee, flick] = watch(w, 2.4f);
        INFO("downhill: thigh " << thigh << ", knee " << knee << ", sideways " << flick << ", at " << w.controller.position().y);
        CHECK(w.controller.position().y > 0.3f);
        CHECK(thigh < 66.f);
        CHECK(flick < 0.03f);
    }
}

TEST_CASE("nothing an input does makes the pose fall apart") {

    const auto level = stairs();
    Walker w(*level, {0, 0, 1});
    std::mt19937 random(3);
    std::uniform_real_distribution<float> one(0.f, 1.f);
    CharacterController::Input input;
    float lowest = 1e9f, longest = 0.f;
    for (int i = 0; i < 60 * 60; ++i) {
        if (i % 20 == 0) {
            input = {std::round(2.f * one(random) - 1.f), std::round(2.f * one(random) - 1.f), one(random) > 0.5f, one(random) > 0.8f,
                     one(random) > 0.8f, math::TWO_PI * one(random)};
            w.controller.settings.facing = one(random) > 0.5f ? CharacterController::Facing::View : CharacterController::Facing::Movement;
        }
        w.step(input);
        const Vector3 pelvis = worldOf(*w.animator, HumanoidRig::Pelvis), head = worldOf(*w.animator, HumanoidRig::Head);
        REQUIRE(std::isfinite(pelvis.x + pelvis.y + pelvis.z + head.x + head.y + head.z));
        lowest = std::min(lowest, pelvis.y - w.controller.position().y);
        for (const auto& [hip, ankle] : {std::pair{HumanoidRig::ThighL, HumanoidRig::FootL}, std::pair{HumanoidRig::ThighR, HumanoidRig::FootR}}) {
            longest = std::max(longest, worldOf(*w.animator, hip).distanceTo(worldOf(*w.animator, ankle)));
        }
    }
    INFO("lowest pelvis " << lowest << ", longest leg " << longest);
    CHECK(lowest > 0.25f);
    CHECK(longest < w.animator->rig().legLength() + 1e-3f);
}

namespace {

    // A platform with a ladder up its front, which is at z = 0; he comes from +z.
    struct Tower {

        std::shared_ptr<Group> level = floorOnly();
        std::shared_ptr<industrial::Ladder> ladder;
        float height;

        explicit Tower(industrial::Ladder::Params params = {}): height(params.height) {
            ladder = industrial::Ladder::create(params);
            const float back = height * std::tan(params.lean * math::DEG2RAD) + std::max(params.standoff, 0.03f);
            ladder->position.z = back;
            box(*level, 0, 0, -2.f, 3, height, 4);
            level->add(ladder);
        }

        // How far a point is from the nearest rung's axis.
        [[nodiscard]] float toRung(const Vector3& p) const {
            float least = 1e9f;
            for (const auto& r : ladder->rungs()) least = std::min(least, std::hypot(p.y - r.y, p.z - r.z - ladder->position.z));
            return least;
        }
    };

    // In front of it, facing it, or on the platform on the way to its edge.
    struct Climber: Walker {

        explicit Climber(const Tower& t, bool below = true)
            : Walker(*t.level, below ? Vector3(0.05f, 0, t.ladder->position.z + 1.4f) : Vector3(-0.05f, t.height, -1.5f), below ? math::PI : 0.f) {
            REQUIRE(controller.addLadder(*t.ladder));
        }
    };

    CharacterController::Input towards(float yaw, float forward = 1.f, bool fast = false) {

        CharacterController::Input input;
        input.forward = forward;
        input.viewYaw = yaw;
        input.run = fast;
        return input;
    }

    // Watches what holds on while he climbs.
    struct Climb {

        const Tower& tower;
        Walker& w;
        std::array<Vector3, 2> ball{};
        std::array<bool, 2> held{};
        float slip = 0.f, off = 0.f, knees = -1e9f, reach = 0.f;
        int frames = 0, both = 0, steps = 0;

        void look() {
            if (!w.controller.climbing()) {
                held = {false, false};
                return;
            }
            const bool settled = ++frames > 24;// a foot may still come down from the walk
            const std::array balls{worldOf(*w.animator, HumanoidRig::ToeL), worldOf(*w.animator, HumanoidRig::ToeR)};
            for (int i = 0; i < 2; ++i) {
                const bool holds = w.animator->foot(i == 0).planted;
                if (holds && held[i] && settled) slip = std::max(slip, balls[i].distanceTo(ball[i]));
                if (holds && !held[i]) ++steps;
                const float y = balls[i].y;
                if (holds && settled && y > 0.1f && y < tower.height - 0.1f) off = std::max(off, tower.toRung(balls[i]));
                held[i] = holds;
                ball[i] = balls[i];
            }
            if (w.animator->foot(true).planted && w.animator->foot(false).planted) ++both;
            const auto& rungs = tower.ladder->rungs();
            const float slope = (rungs.back().z - rungs.front().z) / (rungs.back().y - rungs.front().y);
            for (const auto j : {HumanoidRig::CalfL, HumanoidRig::CalfR}) {
                const Vector3 k = worldOf(*w.animator, j);
                if (k.y < tower.height - 0.15f) knees = std::max(knees, tower.ladder->position.z + slope * k.y - k.z);
            }
        }
    };

}// namespace

TEST_CASE("he climbs a ladder rung by rung, up and down") {

    std::vector<industrial::Ladder::Params> all(5);
    all[1].height = 2.1f;
    all[2].pitch = 0.25f;
    all[3].lean = 12.f;
    all[4].height = 4.2f;
    all[4].cage = true;
    for (const auto& params : all) {
        for (const bool up : {true, false}) {
            for (const bool fast : {false, true}) {
                INFO("height " << params.height << " pitch " << params.pitch << " lean " << params.lean << (up ? " up" : " down") << (fast ? " fast" : ""));
                const Tower tower(params);
                Climber w(tower, up);
                Climb climb{tower, w};
                // down, he walks to the edge and turns round there
                int after = 0;
                for (int i = 0; i < 60 * 20 && after < 75; ++i) {
                    w.step(towards(up ? math::PI : 0.f, 1.f, fast));
                    climb.look();
                    if (climb.frames > 0 && !w.controller.climbing()) ++after;
                }
                CHECK_FALSE(w.controller.climbing());
                CHECK(w.controller.grounded());
                CHECK_THAT(w.controller.position().y, WithinAbs(up ? params.height : 0.f, 0.01));
                CHECK((up ? w.controller.position().z < -0.5f : w.controller.position().z > tower.ladder->position.z + 1.f));
                // every rung gets a foot
                CHECK(climb.steps >= static_cast<int>(tower.ladder->rungs().size()));
                CHECK(climb.slip < 0.006f);
                CHECK(climb.off < 0.06f);
                CHECK(climb.knees < -0.02f);
            }
        }
    }
}

TEST_CASE("on a ladder he stops where hands and feet hold on, and goes both ways") {

    const Tower tower;
    Climber w(tower);
    w.run(4.5f, towards(math::PI));
    REQUIRE(w.controller.climbing());
    CHECK(w.controller.grounded());
    const float before = w.controller.position().y;
    CHECK(before > 0.7f);
    w.run(1.2f, towards(math::PI, 0.f));
    REQUIRE(w.controller.climbing());
    CHECK(w.controller.velocity().length() < 1e-3f);
    CHECK(w.animator->foot(true).planted);
    CHECK(w.animator->foot(false).planted);
    const float at = w.controller.position().y;
    CHECK(at > before - 0.05f);
    for (const auto j : {HumanoidRig::HandL, HumanoidRig::HandR}) CHECK(tower.toRung(worldOf(*w.animator, j)) < 0.11f);
    const Vector3 hand = worldOf(*w.animator, HumanoidRig::HandL);
    w.run(1.f, towards(math::PI, 0.f));
    CHECK(worldOf(*w.animator, HumanoidRig::HandL).distanceTo(hand) < 0.005f);// he breathes

    w.run(1.5f, towards(math::PI, -1.f));
    CHECK(w.controller.position().y < at - 0.4f);
    w.run(1.5f, towards(0.4f, 1.f));// whichever way the view is, forward is up
    CHECK(w.controller.position().y > at - 0.2f);
    w.run(6.f, towards(math::PI, -1.f));
    CHECK_FALSE(w.controller.climbing());
    CHECK_THAT(w.controller.position().y, WithinAbs(0., 1e-3));
}

TEST_CASE("he lets go of a ladder with a jump, and passes by one he does not walk to") {

    const Tower tower;
    {
        Climber w(tower);
        w.run(5.f, towards(math::PI));
        REQUIRE(w.controller.climbing());
        auto input = towards(math::PI, 0.f);
        input.jump = true;
        w.step(input);
        CHECK_FALSE(w.controller.climbing());
        CHECK_FALSE(w.controller.grounded());
        w.run(1.5f, input);
        CHECK(w.controller.grounded());
        CHECK_THAT(w.controller.position().y, WithinAbs(0., 1e-3));
        CHECK(w.controller.position().z > tower.ladder->position.z + 0.5f);
    }
    {
        Climber w(tower);
        w.run(1.3f, towards(math::PI / 2));// along the wall
        w.controller.teleport({-1.2f, 0.f, tower.ladder->position.z + 0.45f}, math::PI / 2);
        bool on = false;
        w.run(2.f, towards(math::PI / 2), [&] { on |= w.controller.climbing(); });
        CHECK_FALSE(on);
        CHECK(w.controller.position().x > 1.f);
    }
    {
        Climber w(tower);
        w.controller.removeLadder(*tower.ladder);
        w.run(3.f, towards(math::PI));
        CHECK_FALSE(w.controller.climbing());
    }
}

TEST_CASE("a ladder without handrails leads up and down again; one with too few rungs is none") {

    const Tower tower(industrial::Ladder::Params::leaning(3.4f));
    Climber w(tower);
    w.run(12.f, towards(math::PI));
    CHECK(w.controller.climbing());
    CHECK(w.controller.velocity().length() < 1e-3f);
    const auto& rungs = tower.ladder->rungs();
    const Vector3 l = worldOf(*w.animator, HumanoidRig::HandL), r = worldOf(*w.animator, HumanoidRig::HandR);
    CHECK_THAT(std::max(l.y, r.y), WithinAbs(rungs.back().y, 0.10));
    w.run(12.f, towards(math::PI, -1.f));
    CHECK_FALSE(w.controller.climbing());
    CHECK(w.controller.grounded());

    const auto low = industrial::Ladder::create(industrial::Ladder::Params::leaning(1.2f));
    CHECK_FALSE(CharacterController().addLadder(*low));
    CHECK_FALSE(CharacterController().addLadder(CharacterController::Climbable{}));
}

TEST_CASE("a ladder that is turned, scaled or described by hand is climbed as well") {

    const auto climbs = [](CharacterController& c, const Vector3& from, float yaw, float height) {
        auto model = HumanoidModel::create();
        auto animator = HumanoidAnimator::create(*model);
        animator->setGround(c.groundProbe());
        c.teleport(from, yaw);
        c.place(*model);
        animator->reset(c.motion());
        float top = 0.f;
        for (int i = 0; i < 60 * 14; ++i) {
            c.update(dt, towards(yaw));
            c.place(*model);
            animator->update(dt, c.motion());
            if (c.climbing()) top = std::max(top, c.position().y);
        }
        CHECK(top > height - 0.05f);
    };
    const auto level = floorOnly();
    {
        auto turned = Group::create();
        turned->rotation.y = 0.7f;
        turned->position.set(3.f, 0.f, -2.f);
        auto ladder = industrial::Ladder::create();
        ladder->scale.set(0.9f, 0.9f, 0.9f);
        turned->add(ladder);
        level->add(turned);
        box(*level, 0, 0, 0, 0.01f, 0.01f, 0.01f);
        CharacterController c;
        c.addCollider(*level);
        REQUIRE(c.addLadder(*ladder));
        const Vector3 out(std::sin(0.7f), 0.f, std::cos(0.7f));
        climbs(c, turned->position + out * 1.4f, 0.7f + math::PI, 0.9f * 3.6f);
    }
    {
        CharacterController::Climbable ladder;
        ladder.foot.set(-6.f, 0.f, 0.f);
        ladder.rungs = 10;
        ladder.first = 0.35f;
        ladder.landing.emplace();
        CharacterController c;
        const auto open = floorOnly();
        c.addCollider(*open);
        REQUIRE(c.addLadder(ladder));
        climbs(c, {-6.f, 0.f, -1.4f}, 0.f, 0.35f + 9 * 0.3f);
    }
}

TEST_CASE("nothing an input does on a ladder makes the pose fall apart") {

    std::vector<industrial::Ladder::Params> all(4);
    all[1].lean = 12.f;
    all[2].cage = true;
    all[3] = industrial::Ladder::Params::leaning(3.4f);
    for (std::size_t k = 0; k < all.size(); ++k) {
        const Tower tower(all[k]);
        Climber w(tower);
        std::mt19937 random(5 + static_cast<unsigned int>(k));
        std::uniform_real_distribution<float> one(0.f, 1.f);
        CharacterController::Input input;
        float longest = 0.f, sideways = 0.f, beyond = 0.f, sunk = 0.f;
        int on = 0, off = 0, jumps = 0;
        bool was = false;
        Vector3 before;
        for (int i = 0; i < 60 * 120; ++i) {
            const int at = i % 600;
            if (at == 0) {
                const bool low = one(random) > 0.4f || !all[k].rails;
                w.controller.teleport(low ? Vector3(0.f, 0.f, tower.ladder->position.z + 1.2f) : Vector3(0.f, tower.height, -1.f), low ? math::PI : 0.f);
                input = towards(low ? math::PI : 0.f, 1.f, one(random) > 0.5f);
            } else if (at > 90 && i % 25 == 0) {
                input.forward = std::round(3.f * one(random) - 1.3f);
                input.run = one(random) > 0.5f;
                input.jump = one(random) > 0.9f;
                if (one(random) > 0.9f) input.viewYaw = math::TWO_PI * one(random);
            }
            w.step(input);
            const bool now = w.controller.climbing();
            if (now != was) (was ? off : on)++;
            if (was && !now && !w.controller.grounded()) ++jumps;
            was = now;
            const Vector3 pelvis = worldOf(*w.animator, HumanoidRig::Pelvis), hand = worldOf(*w.animator, HumanoidRig::HandL);
            REQUIRE(std::isfinite(pelvis.x + pelvis.y + pelvis.z + hand.x + hand.y + hand.z));
            // At once where it was put; from there on no faster than a run, and than a fall from the top.
            const Vector3 place = w.controller.position();
            if (at == 0) sunk = std::max(sunk, std::hypot(pelvis.x - place.x, pelvis.z - place.z));
            else {
                const Vector3 v = (pelvis - before) * (1.f / dt);
                sideways = std::max(sideways, std::hypot(v.x, v.z));
                beyond = std::max(beyond, std::abs(v.y) - std::sqrt(2.f * w.controller.settings.gravity * std::max(0.f, tower.height + 0.9f - place.y)));
            }
            before = pelvis;
            for (const auto& [hip, ankle] : {std::pair{HumanoidRig::ThighL, HumanoidRig::FootL}, std::pair{HumanoidRig::ThighR, HumanoidRig::FootR}}) {
                longest = std::max(longest, worldOf(*w.animator, hip).distanceTo(worldOf(*w.animator, ankle)));
            }
        }
        INFO("ladder " << k << ": on " << on << ", off " << off << ", jumps " << jumps << ", longest leg " << longest << ", sideways " << sideways
                       << ", beyond a fall " << beyond << ", from where it was put " << sunk);
        CHECK(on > 6);
        CHECK(off > 5);
        CHECK(jumps > 1);
        CHECK(longest < w.animator->rig().legLength() + 1e-3f);
        CHECK(sideways < 6.5f);// a wall's push at the edge of the landing
        CHECK(beyond < 2.f);
        CHECK(sunk < 0.35f);
    }
}

namespace {

    // The largest a joint moves in a frame, the longest leg and the lowest point of the limbs: what falls apart first.
    struct Watch {

        std::vector<Vector3> was;
        std::string state;// what it does where a joint is lowest
        float jump = 0.f, leg = 0.f, lowest = 1e9f;
        int looks = 0, when = 0, lowWhen = 0;// the frames with these
        std::size_t which = 0, lowWhich = 0; // the joints, by their place in the list below

        void look(const Walker& w) {
            using R = HumanoidRig;
            constexpr std::array joints{R::Pelvis, R::Head, R::HandL, R::HandR, R::LowerArmL, R::LowerArmR, R::CalfL, R::CalfR, R::FootL, R::FootR, R::ToeL, R::ToeR};
            std::vector<Vector3> now;
            for (const auto j : joints) {
                now.push_back(worldOf(*w.animator, j));
                REQUIRE(std::isfinite(now.back().x + now.back().y + now.back().z));
                if (now.back().y < lowest) {
                    lowest = now.back().y, lowWhen = looks + 1, lowWhich = now.size() - 1;
                    const auto& c = w.controller;
                    state = std::to_string(c.position().x) + " " + std::to_string(c.position().y) + " " + std::to_string(c.position().z) + (c.vaulting() ? " over" : c.scrambling() ? " up" : c.tumbling() ? " rolling" : c.lying() ? " lying" : c.crawling() ? " crawling" : c.grounded() ? " on its feet" : " in the air");
                }
            }
            ++looks;
            for (std::size_t i = 0; i < was.size(); ++i) {
                if (const float far = now[i].distanceTo(was[i]); far > jump) jump = far, when = looks, which = i;
            }
            was = std::move(now);
            for (const auto& [hip, ankle] : {std::pair{R::ThighL, R::FootL}, std::pair{R::ThighR, R::FootR}}) {
                leg = std::max(leg, worldOf(*w.animator, hip).distanceTo(worldOf(*w.animator, ankle)));
            }
        }

        void check(const Walker& w) const {
            INFO("joint " << which << " goes " << jump << " m in frame " << when << ", a leg is " << leg << " m long, joint " << lowWhich << " is at " << lowest << " m in frame " << lowWhen << ", at " << state);
            CHECK(jump < 0.40f);
            CHECK(leg < w.animator->rig().legLength() + 1e-3f);
            CHECK(lowest > -0.06f);
        }
    };

    bool toesUp(const Walker& w) {
        return worldOf(*w.animator, HumanoidRig::ToeL).y > worldOf(*w.animator, HumanoidRig::FootL).y;
    }

}// namespace

TEST_CASE("he goes over a fence with one hand on it") {

    const auto [height, fast] = GENERATE(std::pair{0.7f, false}, std::pair{1.f, false}, std::pair{1.f, true}, std::pair{1.2f, true});
    INFO("a fence of " << height << " m, " << (fast ? "running" : "walking"));
    const auto level = floorOnly();
    box(*level, 0, 0, 0, 4, height, 0.05f);
    Walker w(*level, {0, 0, -4});
    Watch watch;
    std::array<int, 2> on{};
    float least = 1e9f;
    bool vaulted = false;
    auto input = forward(fast);
    w.run(4.5f, input, [&] {
        watch.look(w);
        if (w.controller.vaulting()) {
            vaulted = true;
            for (int i = 0; i < 2; ++i) {
                const Vector3 hand = worldOf(*w.animator, i == 0 ? HumanoidRig::HandL : HumanoidRig::HandR);
                if (std::abs(hand.z) < 0.16f && std::abs(hand.y - height - 0.04f) < 0.06f) ++on[i];
            }
            for (const auto j : {HumanoidRig::Pelvis, HumanoidRig::CalfL, HumanoidRig::CalfR, HumanoidRig::FootL, HumanoidRig::FootR, HumanoidRig::ToeL, HumanoidRig::ToeR}) {
                const Vector3 p = worldOf(*w.animator, j);
                if (std::abs(p.z) < 0.03f) least = std::min(least, p.y - height);
            }
        }
        input.jump = w.controller.position().z > (fast ? -2.2f : -1.6f);
    });
    CHECK(vaulted);
    CHECK(w.controller.position().z > 1.f);
    CHECK_THAT(w.controller.position().y, WithinAbs(0., 1e-3));
    INFO("frames with a hand on it " << on[0] << " and " << on[1] << ", the closest a joint gets " << least << " m");
    CHECK(std::max(on[0], on[1]) >= 5);
    CHECK(least > 0.f);
    watch.check(w);
}

TEST_CASE("he goes over a fence that he meets aslant") {

    const float aslant = GENERATE(-15.f, 15.f, 30.f, 45.f) * math::DEG2RAD;
    const bool fast = GENERATE(false, true);
    INFO(aslant * math::RAD2DEG << " degrees, " << (fast ? "running" : "walking"));
    const auto level = floorOnly();
    box(*level, 0, 0, 0, 12, 1.f, 0.05f);
    Walker w(*level, {0, 0, -3});
    w.controller.teleport({-3.f * std::tan(aslant), 0, -3}, aslant);
    bool vaulted = false;
    int on = 0;
    auto input = forward(fast);
    input.viewYaw = aslant;
    w.run(4.5f, input, [&] {
        vaulted = vaulted || w.controller.vaulting();
        for (const auto j : {HumanoidRig::HandL, HumanoidRig::HandR}) {
            const Vector3 hand = worldOf(*w.animator, j);
            if (w.controller.vaulting() && std::abs(hand.z) < 0.16f && std::abs(hand.y - 1.04f) < 0.06f) ++on;
        }
        input.jump = w.controller.position().z > (fast ? -1.8f : -1.2f);
    });
    CHECK(vaulted);
    CHECK(on > 8);
    CHECK(w.controller.position().z > 0.5f);
}

TEST_CASE("he climbs onto what is too high to jump on, and not onto what is too high to reach") {

    const float height = GENERATE(0.8f, 1.f, 1.4f, 2.f, 2.3f, 2.8f);
    INFO("a block of " << height << " m");
    const auto level = floorOnly();
    box(*level, 0, 0, 2, 4, height, 4);
    Walker w(*level, {0, 0, -1.6f});
    Watch watch;
    int both = 0;
    auto input = forward();
    for (int i = 0; i < 60 * 6; ++i) {
        input.jump = w.controller.position().z > -0.8f;
        input.forward = w.controller.position().y > 0.5f * height ? 0.f : 1.f;
        w.step(input);
        watch.look(w);
        const Vector3 l = worldOf(*w.animator, HumanoidRig::HandL), r = worldOf(*w.animator, HumanoidRig::HandR);
        if (w.controller.scrambling() && std::abs(l.y - height) < 0.09f && std::abs(r.y - height) < 0.09f) ++both;
    }
    if (height > 2.35f) {
        CHECK(both == 0);
        CHECK_THAT(w.controller.position().y, WithinAbs(0., 0.9));
        return;
    }
    CHECK_THAT(w.controller.position().y, WithinAbs(height, 0.01));
    CHECK(both > 12);
    watch.check(w);
}

TEST_CASE("on hands and knees he gets under what he cannot walk under, and stands up after it") {

    const auto level = floorOnly();
    box(*level, 0, 0.82f, 2.f, 3, 0.1f, 1.6f);
    Walker w(*level, {0, 0, -0.2f});
    Watch watch;
    auto input = forward();
    input.crawl = true;
    float highest = 0.f;
    bool stayed = true;
    for (int i = 0; i < 60 * 12; ++i) {
        input.crawl = w.controller.position().z < 2.f;// let go of in the middle of it
        w.step(input);
        watch.look(w);
        const float z = w.controller.position().z;
        if (z > 1.2f && z < 2.8f) {
            highest = std::max(highest, worldOf(*w.animator, HumanoidRig::Head).y);
            stayed = stayed && w.controller.crawling();
        }
    }
    INFO("his head at " << highest << " m");
    CHECK(stayed);
    CHECK(highest < 0.80f);
    CHECK_FALSE(w.controller.crawling());
    CHECK(w.controller.position().z > 3.f);
    CHECK(worldOf(*w.animator, HumanoidRig::Head).y > 1.45f);
    watch.check(w);
}

TEST_CASE("he lies down, rolls over sideways and gets up again") {

    const auto level = floorOnly();
    box(*level, -1.4f, 0, 0, 0.2f, 1, 6);// to his right
    Walker w(*level);
    Watch watch;
    CharacterController::Input input;
    input.lie = true;
    const auto look = [&] { watch.look(w); };
    w.run(3.f, input, look);
    CHECK(w.controller.lying());
    CHECK(worldOf(*w.animator, HumanoidRig::Pelvis).y < 0.2f);
    CHECK(worldOf(*w.animator, HumanoidRig::Head).y < 0.4f);
    CHECK_FALSE(toesUp(w));

    SECTION("to his left, onto his back, and on") {
        input.strafe = 1.f;
        w.run(0.6f, input, look);
        input.strafe = 0.f;
        w.run(1.5f, input, look);
        CHECK(toesUp(w));
        CHECK(w.controller.position().x > 0.3f);
        const float half = w.controller.position().x;
        input.strafe = 1.f;
        w.run(2.f, input, look);
        CHECK(w.controller.position().x > half + 0.6f);
    }
    SECTION("to his right, against a wall") {
        input.strafe = -1.f;
        w.run(4.f, input, look);
        CHECK(w.controller.position().x < -0.2f);
        CHECK(w.controller.position().x > -1.2f);
        const Vector3 was = w.controller.position();
        w.run(0.5f, input, look);
        CHECK(was.distanceTo(w.controller.position()) < 1e-3f);// it does not go on trying
    }
    w.run(6.f, {}, look);
    CHECK_FALSE(w.controller.lying());
    CHECK_FALSE(w.controller.crawling());
    CHECK(worldOf(*w.animator, HumanoidRig::Head).y > 1.5f);
    watch.check(w);
}

TEST_CASE("he stays where he lies down on a slope") {

    const float steep = GENERATE(-15.f, -8.f, 8.f, 15.f) * math::DEG2RAD;
    const float yaw = GENERATE(0.f, math::PI / 2);
    INFO(steep * math::RAD2DEG << " degrees, facing " << yaw);
    const auto level = Group::create();
    auto ramp = Mesh::create(BoxGeometry::create(12, 0.4f, 12), MeshBasicMaterial::create());
    ramp->rotation.x = steep;
    level->add(ramp);
    Walker w(*level, {0, 0.25f, 0});
    w.controller.teleport({0, 0.25f, 0}, yaw);
    CharacterController::Input input;
    input.viewYaw = yaw;
    w.run(0.5f, input);
    input.lie = true;
    w.run(3.5f, input);
    CHECK(w.controller.lying());
    const Vector3 there = w.controller.position();
    w.run(3.f, input);
    CHECK(there.distanceTo(w.controller.position()) < 0.02f);
}

TEST_CASE("he rolls over a shoulder and comes up on his feet") {

    const float speed = GENERATE(0.f, 1.f, 2.f);// standing, walking, running
    INFO("speed " << speed);
    const auto level = floorOnly();
    Walker w(*level, {0, 0, -8});
    Watch watch;
    auto input = forward(speed > 1.f);
    input.forward = std::min(speed, 1.f);
    w.run(1.5f, input, [&] { watch.look(w); });
    const float from = w.controller.position().z;
    input.roll = true;
    float low = 1e9f;
    bool over = false;
    int rolls = 0;
    w.run(2.5f, input, [&] {// held: once
        watch.look(w);
        const Vector3 pelvis = worldOf(*w.animator, HumanoidRig::Pelvis), head = worldOf(*w.animator, HumanoidRig::Head);
        if (w.controller.tumbling()) {
            if (rolls == 0) rolls = 1;
            low = std::min(low, head.y);
            over = over || pelvis.y > head.y + 0.25f;
        } else if (rolls == 1) {
            rolls = 2;
        }
        if (rolls == 2) CHECK_FALSE(w.controller.tumbling());
    });
    CHECK(rolls == 2);
    CHECK(over);
    CHECK(low > 0.05f);// the base of the skull, on his shoulders
    CHECK(w.controller.position().z > from + 1.f);
    CHECK(worldOf(*w.animator, HumanoidRig::Head).y > 1.4f);
    watch.check(w);
}

TEST_CASE("he lands on his feet and not through the ground, crouched or not") {

    const float height = GENERATE(1.f, 1.8f, 2.5f);
    const bool crouched = GENERATE(false, true);
    INFO("from " << height << " m" << (crouched ? ", crouched" : ""));
    const auto level = floorOnly();
    Walker w(*level, {0, height, 0});
    CharacterController::Input input;
    input.crouch = crouched;
    float lowest = 1e9f;
    w.run(2.f, input, [&] {
        for (const auto j : {HumanoidRig::ToeL, HumanoidRig::ToeR}) lowest = std::min(lowest, worldOf(*w.animator, j).y);
    });
    CHECK(lowest > 0.f);
}

TEST_CASE("he does not roll where there is no room for it") {

    const auto level = floorOnly();
    box(*level, 0, 0, 1.2f, 4, 1.f, 0.3f);
    Walker w(*level);
    CharacterController::Input input;
    input.roll = true;
    w.run(0.3f, input);
    CHECK_FALSE(w.controller.tumbling());

    auto pier = Group::create();
    box(*pier, 0, 2, 0, 2, 0.3f, 2);
    Walker edge(*pier, {0, 2.3f, 0.4f});
    edge.run(0.3f, input);
    CHECK_FALSE(edge.controller.tumbling());
}

TEST_CASE("nothing an input does with fences, blocks and the ground makes the pose fall apart") {

    const auto level = floorOnly();
    box(*level, 0, 0, 2, 5, 1.f, 0.05f);
    box(*level, 0, 0, -2, 5, 0.75f, 0.10f);
    box(*level, 4, 0, 0, 2, 1.5f, 4);
    box(*level, -4, 0, 0, 2, 2.1f, 4);
    box(*level, 0, 0.82f, 0, 1.6f, 0.1f, 1.2f);
    const unsigned seed = GENERATE(1u, 2u, 3u, 4u);
    INFO("seed " << seed);
    Walker w(*level, {0, 0, 1.2f});
    Watch watch;
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> one(0.f, 1.f);
    CharacterController::Input input;
    std::array<int, 5> seen{};
    float down = 0.f;
    for (int i = 0; i < 60 * 60; ++i) {
        if (i % 20 == 0) {
            input = {std::round(2.f * one(random) - 1.f), std::round(2.f * one(random) - 1.f), one(random) > 0.5f, one(random) > 0.6f,
                     one(random) > 0.9f, math::TWO_PI * one(random)};
            input.roll = one(random) > 0.8f;
        }
        if (i % 300 == 0) down = one(random);
        input.crawl = down > 0.75f && i % 300 < 160;
        input.lie = down > 0.50f && down < 0.75f && i % 300 < 160;
        w.step(input);
        watch.look(w);
        const std::array now{w.controller.vaulting(), w.controller.scrambling(), w.controller.crawling(), w.controller.lying(), w.controller.tumbling()};
        for (int k = 0; k < 5; ++k) seen[k] += now[k];
        if (std::hypot(w.controller.position().x, w.controller.position().z) > 7.f) {
            w.controller.teleport({0, 0, 1.2f});
            w.controller.place(*w.model);
            w.animator->reset(w.controller.motion());
            watch.was.clear();
        }
    }
    INFO("frames over " << seen[0] << ", up " << seen[1] << ", crawling " << seen[2] << ", lying " << seen[3] << ", rolling " << seen[4]);
    CHECK(seen[2] + seen[3] > 0);
    CHECK(seen[0] + seen[1] + seen[4] > 0);
    watch.check(w);
}

TEST_CASE("the same inputs give the same pose") {

    const auto level = stairs();
    Walker a(*level), b(*level);
    a.run(3.f, forward(true));
    b.run(3.f, forward(true));
    CHECK(worldOf(*a.animator, HumanoidRig::HandL) == worldOf(*b.animator, HumanoidRig::HandL));
    CHECK(worldOf(*a.animator, HumanoidRig::FootR) == worldOf(*b.animator, HumanoidRig::FootR));
}

TEST_CASE("the controller: walls, low ceilings, steep slopes and jumps") {

    const auto level = floorOnly();

    SECTION("a wall stops it") {
        box(*level, 0, 0, 3, 6, 3, 0.2f);
        Walker w(*level);
        w.run(4.f, forward(true));
        CHECK(w.controller.position().z < 2.9f - 0.9f * w.controller.settings.radius);
        CHECK(w.controller.velocity().length() < 0.1f);
    }
    SECTION("it goes under a low ceiling only crouched, and stays down there") {
        box(*level, 0, 1.5f, 5, 4, 0.2f, 4);
        Walker upright(*level);
        upright.run(5.f, forward());
        CHECK(upright.controller.position().z < 3.f);

        Walker w(*level);
        auto input = forward();
        input.crouch = true;
        w.run(5.f, input);
        CHECK(w.controller.position().z > 3.5f);
        w.run(0.3f, {});
        CHECK(w.controller.crouched());
        w.run(5.f, forward());
        CHECK_FALSE(w.controller.crouched());
    }
    SECTION("55 degrees is too steep") {
        const float a = 55.f * math::DEG2RAD;
        box(*level, 0, 1.0f, 4.f, 4, 0.1f, 4, -a);
        Walker w(*level);
        w.run(4.f, forward(true));
        CHECK(w.controller.position().y < 0.3f);
    }
    SECTION("a jump reaches the height it is set to, once per press") {
        Walker w(*level);
        CharacterController::Input input;
        input.jump = true;
        float top = 0.f;
        int launches = 0;
        bool grounded = true;
        w.run(3.f, input, [&] {
            top = std::max(top, w.controller.position().y);
            if (grounded && !w.controller.grounded()) ++launches;
            grounded = w.controller.grounded();
        });
        CHECK_THAT(top, WithinAbs(w.controller.settings.jumpHeight, 0.06));
        CHECK(launches == 1);
        CHECK(grounded);
    }
}

TEST_CASE("momentum: a run takes steps to stop, and none at zero") {

    const auto level = floorOnly();
    const auto distance = [&](float momentum) {
        CharacterController c;
        c.settings.momentum = momentum;
        c.addCollider(*level);
        c.teleport({0, 0, -10});
        for (int i = 0; i < 240; ++i) c.update(dt, forward(true));
        CHECK_THAT(c.velocity().length(), WithinAbs(c.settings.runSpeed, 0.05));
        const float z = c.position().z;
        for (int i = 0; i < 180; ++i) c.update(dt, {});
        CHECK(c.velocity().length() == 0.f);
        return c.position().z - z;
    };
    const float heavy = distance(1.f), light = distance(0.f);
    INFO("stops in " << heavy << " m, without momentum " << light << " m");
    CHECK(heavy > 1.f);
    CHECK(heavy < 2.f);
    CHECK(light < 0.7f);
}

TEST_CASE("a scene stores the built-in model as a link and keeps what was done to it") {

    auto scene = Scene::create();
    auto model = HumanoidModel::create();
    model->name = "Hero";
    model->position.set(1, 2, 3);
    model->traverseType<Mesh>([](Mesh& mesh) {
        if (mesh.material()->name == "shell") mesh.material()->as<MaterialWithColor>()->color = Color(0x3366ff);
    });
    scene->add(model);

    const auto find = [](Object3D& root, const std::string& name) { return root.getObjectByName(name); };

    SECTION("untouched below the root: a short link") {
        const auto text = ObjectExporter().toJson(*scene);
        INFO(text.size() << " bytes");
        CHECK(text.size() < 200'000);

        ObjectLoader loader;
        const auto back = loader.parse(text);
        REQUIRE(back);
        auto* hero = find(*back, "Hero");
        REQUIRE(hero);
        CHECK(hero->uuid == model->uuid);
        CHECK(hero->position == model->position);
        CHECK(isBuiltinAsset(assetSource(*hero)));
        CHECK(HumanoidAnimator::create(*hero) != nullptr);
        bool blue = false;
        hero->traverseType<Mesh>([&](Mesh& mesh) {
            if (mesh.material()->name == "shell") blue = mesh.material()->as<MaterialWithColor>()->color == Color(0x3366ff);
        });
        CHECK(blue);
    }
    SECTION("with a tool in its hand: written out, tool and all") {
        auto tool = Mesh::create(BoxGeometry::create(0.1f, 0.1f, 0.4f));
        tool->name = "Tool";
        find(*model, "hand_l")->add(tool);

        const auto back = ObjectLoader().parse(ObjectExporter().toJson(*scene));
        REQUIRE(back);
        auto* again = find(*back, "Tool");
        REQUIRE(again);
        CHECK(again->parent->name == "hand_l");
        CHECK(HumanoidAnimator::create(*find(*back, "Hero")) != nullptr);
    }
}
