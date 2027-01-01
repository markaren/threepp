// Garment_test — the contracts Garment.hpp states: a garment stays within its
// reach of the skinned pose and outside the moving body, is the same at any
// frame rate and bit-identical in a replay, holds far from the world's origin
// and after a jump, takes a body split at its seams, fits by wearIn and
// letOut, and GarmentSkin carries a finer mesh on it.

#include <catch2/catch_test_macros.hpp>

#include "threepp/extras/cloth/Garment.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Bone.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

using namespace threepp;

namespace {

    constexpr float kDt = 1.f / 60.f;
    constexpr float kArm = 0.05f, kSleeve = 0.062f, kLong = 0.5f;
    constexpr int kAround = 24, kAlong = 20;

    struct Tube {
        std::vector<Vector3> points;
        std::vector<Vector3> normals;
        std::vector<unsigned int> triangles;
        std::vector<int> bones;
        std::vector<float> weights;
    };

    // A tube along x from 0 to kLong, its outer side counter-clockwise, bent by
    // two bones at the middle. `split` gives its seam two rows of points, as a
    // texture does.
    Tube makeTube(float radius, bool split = false) {
        Tube t;
        const int columns = kAround + (split ? 1 : 0);
        for (int j = 0; j <= kAlong; ++j) {
            const float x = kLong * static_cast<float>(j) / kAlong;
            const float far = std::clamp((x - 0.5f * kLong) / 0.08f + 0.5f, 0.f, 1.f);
            for (int i = 0; i < columns; ++i) {
                const float a = math::TWO_PI * static_cast<float>(i % kAround) / kAround;
                t.points.emplace_back(x, radius * std::cos(a), radius * std::sin(a));
                t.normals.emplace_back(0.f, std::cos(a), std::sin(a));
                t.bones.insert(t.bones.end(), {0, 1, 0, 0});
                t.weights.insert(t.weights.end(), {1.f - far, far, 0.f, 0.f});
            }
        }
        for (int j = 0; j < kAlong; ++j) {
            for (int i = 0; i < kAround; ++i) {
                const auto at = [&](int row, int column) { return static_cast<unsigned int>(row * columns + (split ? column : column % kAround)); };
                const unsigned int a = at(j, i), b = at(j, i + 1), c = at(j + 1, i), d = at(j + 1, i + 1);
                t.triangles.insert(t.triangles.end(), {a, b, c, b, d, c});
            }
        }
        return t;
    }

    // The arm at a time: the whole of it swings, and its elbow bends by up to
    // 70 degrees.
    std::vector<Matrix4> poseAt(float time, const Vector3& at = {}) {
        Matrix4 upper, elbow, there, back;
        upper.makeRotationY(0.6f * std::sin(2.f * time)).setPosition(at);
        there.makeTranslation(0.5f * kLong, 0.f, 0.f);
        elbow.makeRotationY(-0.61f * (1.f - std::cos(3.f * time)));
        back.makeTranslation(-0.5f * kLong, 0.f, 0.f);
        Matrix4 lower;
        lower.multiplyMatrices(upper, there).multiply(elbow).multiply(back);
        return {upper, lower};
    }

    // A sleeve on an arm, sewn on at the shoulder, free by `reach` elsewhere.
    Garment makeSleeve(float reach = 0.1f, bool splitBody = false, const Garment::Params& params = {}) {
        const Tube sleeve = makeTube(kSleeve), arm = makeTube(kArm, splitBody);
        Garment g(sleeve.points, sleeve.triangles, params);
        g.setSkin(sleeve.bones, sleeve.weights);
        g.setBody(arm.points, arm.triangles, arm.bones, arm.weights);
        std::vector<float> free(sleeve.points.size(), reach);
        std::fill_n(free.begin(), kAround, 0.f);
        g.setReach(free);
        return g;
    }

    Vector3 skinned(const Tube& t, size_t i, const std::vector<Matrix4>& bones) {
        Vector3 out;
        for (int k = 0; k < 2; ++k) {
            Vector3 p = t.points[i];
            p.applyMatrix4(bones[static_cast<size_t>(t.bones[4 * i + k])]);
            out.addScaledVector(p, t.weights[4 * i + k]);
        }
        return out;
    }

    std::vector<Vector3> placesOf(const Garment& g) {
        std::vector<Vector3> out;
        for (size_t i = 0; i < g.particleCount(); ++i) out.push_back(g.position(i));
        return out;
    }

    bool allFinite(const Garment& g) {
        for (const auto& p : placesOf(g)) {
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return false;
        }
        return true;
    }

    float farthest(const std::vector<Vector3>& a, const std::vector<Vector3>& b, const Vector3& shift = {}) {
        float worst = 0.f;
        for (size_t i = 0; i < a.size(); ++i) {
            Vector3 p = a[i];
            worst = std::max(worst, p.sub(shift).distanceTo(b[i]));
        }
        return worst;
    }

    // How deep the garment is inside the arm as it is posed, at worst: along
    // each of its two halves the arm is a cylinder, and the elbow is left out.
    float deepest(const Garment& g, const std::vector<Matrix4>& bones) {
        const Tube t = makeTube(kSleeve);
        float worst = 0.f;
        for (size_t i = 0; i < g.particleCount(); ++i) {
            const float x = t.points[i].x;
            if (std::abs(x - 0.5f * kLong) < 0.1f) continue;
            Matrix4 in(bones[x < 0.5f * kLong ? 0 : 1]);
            Vector3 p = g.position(i);
            p.applyMatrix4(in.invert());
            if (p.x < 0.f || p.x > kLong) continue;
            worst = std::max(worst, kArm * std::cos(math::PI / kAround) - std::hypot(p.y, p.z));
        }
        return worst;
    }

    void swing(Garment& g, float seconds, float dt = kDt, const Vector3& at = {}) {
        const int n = static_cast<int>(std::lround(seconds / dt));
        for (int i = 1; i <= n; ++i) g.step(dt, poseAt(static_cast<float>(i) * dt, at));
    }

}// namespace

TEST_CASE("Garment: a particle without reach stays where skinning puts it") {
    Garment g = makeSleeve(0.f);
    const Tube t = makeTube(kSleeve);
    swing(g, 0.7f);
    const auto bones = poseAt(0.7f);
    for (size_t i = 0; i < g.particleCount(); ++i) CHECK(g.position(i).distanceTo(skinned(t, i, bones)) < 1e-5f);
}

TEST_CASE("Garment: the sleeve stays near its pose, off the arm, and hangs") {
    Garment g = makeSleeve(0.02f);
    const Tube t = makeTube(kSleeve);
    float off = 0.f, deep = 0.f, moved = 0.f;
    for (int i = 1; i <= 240; ++i) {
        const auto bones = poseAt(static_cast<float>(i) * kDt);
        g.step(kDt, bones);
        deep = std::max(deep, deepest(g, bones));
        for (size_t k = 0; k < g.particleCount(); ++k) {
            const float d = g.position(k).distanceTo(skinned(t, k, bones));
            off = std::max(off, d);
            moved += d / static_cast<float>(g.particleCount() * 240);
        }
    }
    REQUIRE(allFinite(g));
    CHECK(off < 0.02f + 0.006f);// drawn back over a few substeps, not snapped
    CHECK(deep < 0.001f);
    CHECK(moved > 0.002f);// it is cloth: it does not sit still on the skinned pose
}

TEST_CASE("Garment: the cloth is the same at any frame rate") {
    // at rest, where the frames' own sampling of a movement does not enter
    std::vector<std::vector<Vector3>> at;
    for (const float rate : {30.f, 60.f, 240.f}) {
        Garment g = makeSleeve();
        for (int i = 0; i < static_cast<int>(3.f * rate); ++i) g.step(1.f / rate, poseAt(0.f));
        at.push_back(placesOf(g));
    }
    CHECK(farthest(at[0], at[1]) < 0.004f);
    CHECK(farthest(at[2], at[1]) < 0.004f);
}

TEST_CASE("Garment: a replay is bit-identical") {
    Garment a = makeSleeve(), b = makeSleeve();
    swing(a, 1.5f);
    swing(b, 1.5f);
    for (size_t i = 0; i < a.particleCount(); ++i) {
        const auto &p = a.positions()[i], &q = b.positions()[i];
        REQUIRE((p.x == q.x && p.y == q.y && p.z == q.z));
    }
}

TEST_CASE("Garment: it holds a kilometre from the origin, and after a jump") {
    Garment here = makeSleeve(), there = makeSleeve();
    const Vector3 away(1000.f, 20.f, -800.f);
    swing(here, 1.f);
    swing(there, 1.f, kDt, away);
    CHECK(farthest(placesOf(there), placesOf(here), away) < 0.01f);

    // set down somewhere else: laid on afresh, not dragged across the world
    const auto bones = poseAt(0.f, {-300.f, 0.f, 40.f});
    here.step(kDt, bones);
    REQUIRE(allFinite(here));
    const Tube t = makeTube(kSleeve);
    for (size_t i = 0; i < here.particleCount(); ++i) CHECK(here.position(i).distanceTo(skinned(t, i, bones)) < 0.02f);
}

TEST_CASE("Garment: a body split at its texture's seam is the same body") {
    Garment whole = makeSleeve(0.1f, false), split = makeSleeve(0.1f, true);
    CHECK(split.bodyPositions().size() == whole.bodyPositions().size());
    swing(whole, 1.f);
    swing(split, 1.f);
    CHECK(farthest(placesOf(split), placesOf(whole)) == 0.f);
}

TEST_CASE("Garment: a part of the body it has no region in common with does not touch it") {
    const Tube sleeve = makeTube(kSleeve), arm = makeTube(0.08f);// an arm too thick for it
    const auto nearest = [&](std::uint32_t mask) {
        Garment g(sleeve.points, sleeve.triangles);
        g.setSkin(sleeve.bones, sleeve.weights);
        g.setBody(arm.points, arm.triangles, arm.bones, arm.weights, std::vector<std::uint32_t>(arm.points.size(), 1u));
        g.setRegions(std::vector<std::uint32_t>(sleeve.points.size(), mask));
        for (int i = 0; i < 60; ++i) g.step(kDt, poseAt(0.f));
        float least = 1.f;
        for (const auto& p : placesOf(g)) least = std::min(least, std::hypot(p.y, p.z));
        return least;
    };
    CHECK(nearest(2u) < 0.062f);// hangs through it
    CHECK(nearest(1u) > 0.079f);// stretched over it
}

TEST_CASE("Garment: two parts of one sheet keep a layer apart") {
    // one sheet over another, let down on it: two flaps of one garment
    std::vector<Vector3> p;
    std::vector<unsigned int> idx;
    constexpr int n = 12;
    for (int s = 0; s < 2; ++s) {
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) p.emplace_back(0.01f * static_cast<float>(i), 0.04f * static_cast<float>(s), 0.01f * static_cast<float>(j));
        const unsigned int o = s * (n + 1) * (n + 1);
        for (unsigned int j = 0; j < n; ++j)
            for (unsigned int i = 0; i < n; ++i) {
                const unsigned int a = o + j * (n + 1) + i, b = a + 1, c = a + n + 1, d = c + 1;
                idx.insert(idx.end(), {a, c, b, b, c, d});
            }
    }
    const size_t half = p.size() / 2;
    const auto fallen = [&](bool same) {
        Garment g(p, idx);
        std::vector<float> reach(p.size(), 0.1f);
        std::fill_n(reach.begin(), half, 0.f);
        g.setReach(reach);
        if (same) g.setLayers(std::vector<std::uint32_t>(p.size(), 1u));
        for (int i = 0; i < 90; ++i) g.step(kDt, {Matrix4()});
        return g;
    };
    const Garment apart = fallen(false);
    float least = 1.f;
    for (size_t i = half; i < p.size(); ++i) {
        CHECK(apart.position(i).y > 0.f);
        for (size_t k = 0; k < half; ++k) least = std::min(least, apart.position(i).distanceTo(apart.position(k)));
    }
    CHECK(least > 0.85f * Garment::Params{}.layer);

    // told that they may lie in each other, the upper one falls through
    const Garment through = fallen(true);
    for (size_t i = half; i < p.size(); ++i) CHECK(through.position(i).y < 0.f);
}

TEST_CASE("Garment: wearing in takes up slack, letting out gives room") {
    const Tube sleeve = makeTube(kSleeve), thin = makeTube(0.04f), thick = makeTube(0.07f);
    const auto girth = [](const Garment& g) {
        float sum = 0.f;
        for (int i = 0; i < kAround; ++i) sum += g.position(5 * kAround + i).distanceTo(g.position(5 * kAround + (i + 1) % kAround));
        return sum;
    };
    // how long the ring's threads are once nothing pulls them: its arm taken away
    const auto after = [&](const Tube& arm, const auto& fit) {
        Garment g(sleeve.points, sleeve.triangles);
        g.setSkin(sleeve.bones, sleeve.weights);
        g.setBody(arm.points, arm.triangles, arm.bones, arm.weights);
        for (int i = 0; i < 60; ++i) g.step(kDt, poseAt(0.f));
        fit(g);
        g.setBody({}, {}, {}, {});
        g.params.gravity.set(0.f, 0.f, 0.f);
        for (int i = 0; i < 60; ++i) g.step(kDt, poseAt(0.f));
        return girth(g);
    };
    const float cut = after(thick, [](Garment&) {});
    const float out = after(thick, [](Garment& g) { g.letOut(0.1f); });
    const float little = after(thick, [](Garment& g) { g.letOut(0.01f); });
    CHECK(out > 1.05f * cut);
    CHECK(out < 1.11f * cut);
    CHECK(little < 1.02f * cut);

    const float loose = after(thin, [](Garment&) {});
    const float worn = after(thin, [](Garment& g) { g.wearIn(1.f, 0.1f); });
    CHECK(worn < 1.001f * loose);
    CHECK(worn > 0.89f * loose);
}

TEST_CASE("Garment: a skeleton gives the same step as its matrices") {
    const auto upper = Bone::create(), lower = Bone::create();
    upper->add(lower);
    lower->position.x = 0.5f * kLong;
    upper->updateMatrixWorld(true);
    const auto skeleton = Skeleton::create({upper, lower});

    Garment a = makeSleeve(), b = makeSleeve();
    for (int i = 1; i <= 40; ++i) {
        const float time = static_cast<float>(i) * kDt;
        upper->rotation.y = 0.6f * std::sin(2.f * time);
        lower->rotation.y = -0.61f * (1.f - std::cos(3.f * time));
        upper->updateMatrixWorld(true);
        a.step(kDt, *skeleton);
        b.step(kDt, poseAt(time));
    }
    CHECK(farthest(placesOf(a), placesOf(b)) < 1e-3f);
}

TEST_CASE("Garment: what cannot be a garment is refused") {
    const Tube t = makeTube(kSleeve);
    CHECK_THROWS_AS(Garment({}, {}), std::invalid_argument);
    CHECK_THROWS_AS(Garment(t.points, {0, 1}), std::invalid_argument);
    CHECK_THROWS_AS(Garment(t.points, {0, 1, 99999}), std::invalid_argument);
    const Tube split = makeTube(kSleeve, true);
    CHECK_THROWS_AS(Garment(split.points, split.triangles), std::invalid_argument);// it would come apart at the seam
    auto lost = t.points;
    lost[7].y = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_AS(Garment(lost, t.triangles), std::invalid_argument);

    Garment g = makeSleeve();
    CHECK_THROWS_AS(g.setSkin({0, 0, 0}, {1.f, 0.f, 0.f}), std::invalid_argument);
    CHECK_THROWS_AS(g.setReach({0.1f}), std::invalid_argument);
    CHECK_THROWS_AS(g.setRegions({1u}), std::invalid_argument);
    CHECK_THROWS_AS(g.setBody(t.points, t.triangles, {}, {}), std::invalid_argument);

    swing(g, 0.2f);
    const auto before = placesOf(g);
    CHECK_THROWS_AS(g.step(kDt, {Matrix4()}), std::invalid_argument);// the second bone is missing
    auto bones = poseAt(0.2f);
    bones[1].elements[12] = std::numeric_limits<float>::infinity();
    CHECK_THROWS_AS(g.step(kDt, bones), std::invalid_argument);
    CHECK(farthest(placesOf(g), before) == 0.f);// and nothing moved
}

TEST_CASE("GarmentSkin: a finer mesh goes where the sheet goes") {
    // the sleeve's outside, 3 mm off the sheet, as a mesh split at its seam
    const Tube outside = makeTube(kSleeve + 0.003f, true);
    Garment g = makeSleeve(0.f);
    const GarmentSkin skin(g, outside.points, outside.normals);
    REQUIRE(skin.size() == outside.points.size());

    BufferGeometry geometry;
    const std::vector<float> none(3 * outside.points.size());
    geometry.setAttribute("position", FloatBufferAttribute::create(none, 3));
    geometry.setAttribute("normal", FloatBufferAttribute::create(none, 3));

    // turned and moved as a whole: every vertex where the turn takes it
    Matrix4 turn;
    turn.makeRotationY(0.8f).setPosition(40.f, 1.f, -3.f);
    const Vector3 stands(40.f, 0.f, 0.f);
    g.step(kDt, {turn, turn});
    skin.write(g, geometry, stands);
    const auto& x = geometry.getAttribute<float>("position")->array();
    const auto& n = geometry.getAttribute<float>("normal")->array();
    for (size_t i = 0; i < outside.points.size(); ++i) {
        Vector3 p = outside.points[i], m = outside.normals[i];
        p.applyMatrix4(turn).sub(stands);
        m.transformDirection(turn);
        CHECK(p.distanceTo({x[3 * i], x[3 * i + 1], x[3 * i + 2]}) < 2e-5f);
        CHECK(m.distanceTo({n[3 * i], n[3 * i + 1], n[3 * i + 2]}) < 1e-3f);
    }
    REQUIRE(geometry.boundingSphere.has_value());
    CHECK(geometry.boundingSphere->radius < 0.4f);

    geometry.setAttribute("position", FloatBufferAttribute::create(std::vector<float>(30), 3));
    CHECK_THROWS_AS(skin.write(g, geometry), std::invalid_argument);
    const Garment other({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {0, 1, 2});
    std::vector<float> to(3 * skin.size());
    CHECK_THROWS_AS(skin.write(other, to.data(), to.data()), std::invalid_argument);
}
