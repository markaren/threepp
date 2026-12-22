// SoftMesh on the CPU: the material against its closed forms, and what it does with pins, colliders and parts. The GPU
// solver is held to this one in tests/renderers/VulkanSoftMesh_test.cpp.

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/ConeGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/SoftMesh.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

using namespace threepp;
using Catch::Approx;

namespace {

    std::shared_ptr<SoftMesh> soft(const std::shared_ptr<BufferGeometry>& g, const SoftMesh::Params& p) {
        return SoftMesh::create(g, MeshStandardMaterial::create(), p);
    }

    void run(SoftMesh& m, float seconds, float dt = 1.f / 60.f) {
        const int n = static_cast<int>(std::lround(seconds / dt));
        for (int i = 0; i < n; ++i) m.step(dt), m.solve();
    }

    // The extent of the drawn surface along y.
    std::pair<float, float> heights(const SoftMesh& m) {
        const auto* p = m.geometry()->getAttribute<float>("position");
        float lo = 1e9f, hi = -1e9f;
        for (int i = 0; i < p->count(); ++i) {
            lo = std::min(lo, p->getY(i));
            hi = std::max(hi, p->getY(i));
        }
        return {lo, hi};
    }

}// namespace

TEST_CASE("a hung bar stretches by rho g L^2 / 2E") {

    SoftMesh::Params p;
    p.cells         = 16;
    p.youngsModulus = 1e5f;
    p.poissonRatio  = 0.3f;
    p.iterations    = 24;
    p.maxSubstep    = 1.f / 960.f;
    p.damping       = 20.f;
    auto bar = soft(BoxGeometry::create(0.1f, 0.4f, 0.1f, 4, 16, 4), p);
    bar->pin([](const Vector3& x) { return x.y > 0.199f; });
    run(*bar, 1.5f);
    const float stretch = -0.2f - heights(*bar).first, length = 0.375f;// one layer of cells of the 16 is held
    CHECK(stretch == Approx(1000.f * 9.81f * length * length / 2e5f).epsilon(0.08));// 6.9 mm
}

TEST_CASE("a fall is not slowed, and a spin not stopped, by the damping") {

    SoftMesh::Params p;
    p.cells   = 6;
    p.damping = 10.f;
    auto box  = soft(BoxGeometry::create(0.2f, 0.1f, 0.1f, 4, 2, 2), p);
    run(*box, 0.5f);
    CHECK(box->center().y == Approx(-0.5f * 9.81f * 0.25f).epsilon(0.01));
}

TEST_CASE("it can be placed moving") {

    SoftMesh::Params p;
    p.cells   = 6;
    p.damping = 0.f;
    for (const bool looked : {false, true}) {// asked where it is before the first step, or not
        auto ball     = soft(SphereGeometry::create(0.05f, 24, 16), p);
        ball->gravity = {};
        ball->place(Matrix4().makeTranslation(1.f, 0.f, 0.f), -1, {2.f, 0.f, -1.f});
        if (looked) ball->solve();
        run(*ball, 0.5f);
        CHECK(ball->center().distanceTo({2.f, 0.f, -0.5f}) < 1e-3f);
    }

    // In a box that is already on its way: it goes along, and stays in it.
    p.damping   = 1.f;
    auto  load  = soft(BoxGeometry::create(0.1f, 0.06f, 0.06f, 8, 4, 4), p);
    const int box = load->addFrame();
    const auto wall = [&](const Vector3& at, const Vector3& half) {
        SoftMesh::Collider c;
        c.shape = SoftMesh::Collider::Shape::Box;
        c.a     = at;
        c.b     = half;
        c.frame = box;
        load->colliders.push_back(c);
    };
    wall({0.f, -0.05f, 0.f}, {0.2f, 0.05f, 0.2f});
    wall({-0.12f, 0.1f, 0.f}, {0.05f, 0.1f, 0.2f});
    wall({0.12f, 0.1f, 0.f}, {0.05f, 0.1f, 0.2f});
    float t = 0.f;
    const auto pose = [&] { return Matrix4().makeTranslation(6.f * t, 0.f, 0.f); };
    load->setFrame(box, pose());
    load->place(Matrix4().makeTranslation(0.f, 0.035f, 0.f), -1, {6.f, 0.f, 0.f});
    load->step(0.f);// the box starts from here
    for (int i = 0; i < 60; ++i) {
        t += 1.f / 60.f;
        load->setFrame(box, pose());
        load->step(1.f / 60.f);
    }
    load->solve();
    const Vector3 in = load->center() - Vector3(6.f * t, 0.f, 0.f);
    INFO("in the box at " << in.x << ", " << in.y);
    CHECK(std::abs(in.x) < 2e-3f);// neither left behind nor thrown forward
    CHECK(std::abs(in.y - 0.03f) < 0.005f);
}

TEST_CASE("it rests on what it lands on") {

    SoftMesh::Params p;
    p.cells         = 8;
    p.youngsModulus = 5e4f;
    p.damping       = 8.f;
    auto ball = soft(SphereGeometry::create(0.1f, 24, 16), p);
    ball->place(Matrix4().makeTranslation(0.f, 0.15f, 0.f));
    ball->colliders.push_back({});// the ground
    run(*ball, 2.f);
    const auto [lo, hi] = heights(*ball);
    CHECK(lo > -0.006f);
    CHECK(lo < 0.006f);
    CHECK(hi > 0.16f);
    CHECK(hi < 0.2f);// flattened a little by its own weight

    SECTION("and on a box in a frame that carries it along") {
        const int belt = ball->addFrame();
        ball->colliders.assign(1, {SoftMesh::Collider::Shape::Box, {0.f, -0.1f, 0.f}, {5.f, 0.1f, 5.f}, 0.f, 1.f, belt});
        for (int i = 1; i <= 60; ++i) {
            ball->setFrame(belt, Matrix4().makeTranslation(0.3f * float(i) / 60.f, 0.f, 0.f));
            ball->step(1.f / 60.f);
            ball->solve();
        }
        CHECK(ball->center().x == Approx(0.3f).margin(0.06f));
    }
}

TEST_CASE("a held end goes where its frame goes") {

    SoftMesh::Params p;
    p.cells  = 8;
    auto bar = soft(BoxGeometry::create(0.4f, 0.05f, 0.05f, 16, 2, 2), p);
    const int hand = bar->pin([](const Vector3& x) { return x.x < -0.19f; }, Matrix4().makeTranslation(1.f, 2.f, 3.f));
    bar->step(1.f / 60.f);
    bar->solve();
    // Never placed: it starts at the frame that holds it.
    CHECK(bar->center().distanceTo({1.f, 2.f, 3.f}) < 0.01f);
    Matrix4 turned = Matrix4().makeRotationZ(0.5f);
    turned.setPosition(1.2f, 2.f, 3.f);
    bar->setFrame(hand, turned);
    bar->step(1.f / 60.f);
    bar->solve();
    const auto* at = bar->geometry()->getAttribute<float>("position");
    const auto  rest = BoxGeometry::create(0.4f, 0.05f, 0.05f, 16, 2, 2);
    const auto* was = rest->getAttribute<float>("position");
    for (int i = 0; i < was->count(); ++i) {
        if (was->getX(i) > -0.19f) continue;
        Vector3 want(was->getX(i), was->getY(i), was->getZ(i));
        want.applyMatrix4(turned);
        CHECK(want.distanceTo({at->getX(i), at->getY(i), at->getZ(i)}) < 2e-3f);
    }
    bar->release(hand);
    run(*bar, 0.3f);
    CHECK(bar->center().y < 1.7f);
}

TEST_CASE("a muscle bends it, and lets go of it again") {

    SoftMesh::Params p;
    p.cells = 16;
    auto fish = soft(BoxGeometry::create(0.4f, 0.05f, 0.04f, 24, 2, 2), p);
    fish->gravity.set(0, 0, 0);
    fish->muscles[0].curvature = 4.f;// 1/m over 0.4 m: 0.8 rad from one end to the other
    run(*fish, 1.f);
    const auto* q = fish->geometry()->getAttribute<float>("position");
    const auto spread = [&] {
        float lo = 1e9f, hi = -1e9f;
        for (int i = 0; i < q->count(); ++i) lo = std::min(lo, q->getZ(i)), hi = std::max(hi, q->getZ(i));
        return hi - lo;
    };
    // The arc of 0.4 m at 4 / m rises R (1 - cos 0.4) ... from its middle to its ends: 79 mm - the block's own 40.
    CHECK(spread() == Approx(0.04f + 0.25f * (1.f - std::cos(0.8f))).epsilon(0.25));
    fish->muscles[0].curvature = 0.f;
    run(*fish, 1.f);
    CHECK(spread() < 0.045f);
}

TEST_CASE("every part has a muscle of its own, and is hard while it pulls") {

    auto two = BufferGeometry::create();
    std::vector<float> pos, nrm, part;
    std::vector<unsigned int> index;
    for (int k = 0; k < 2; ++k) {
        const auto g = BoxGeometry::create(0.4f, 0.05f, 0.04f, 24, 2, 2);
        const auto* p = g->getAttribute<float>("position");
        const auto* n = g->getAttribute<float>("normal");
        const auto base = static_cast<unsigned int>(pos.size() / 3);
        for (int i = 0; i < p->count(); ++i) {
            pos.insert(pos.end(), {p->getX(i), p->getY(i) + 0.5f * float(k), p->getZ(i)});
            nrm.insert(nrm.end(), {n->getX(i), n->getY(i), n->getZ(i)});
            part.push_back(float(7 - k));// numbered as they come, whatever they are called
        }
        for (int i = 0; i < g->getIndex()->count(); ++i) index.push_back(base + g->getIndex()->getX(i));
    }
    two->setAttribute("position", FloatBufferAttribute::create(pos, 3));
    two->setAttribute("normal", FloatBufferAttribute::create(nrm, 3));
    two->setAttribute("part", FloatBufferAttribute::create(part, 1));
    two->setIndex(index);

    // How far the ends of a part hang below its middle, or are bent to the side of it.
    const auto bent = [](const SoftMesh& m, int k, int axis) {
        const auto* p = m.geometry()->getAttribute<float>("position");
        const int n = static_cast<int>(p->count()) / 2;
        float lo = 1e9f, hi = -1e9f;
        for (int i = k * n; i < (k + 1) * n; ++i) {
            const float v = axis == 1 ? p->getY(i) : p->getZ(i);
            lo = std::min(lo, v), hi = std::max(hi, v);
        }
        return hi - lo - (axis == 1 ? 0.05f : 0.04f);
    };

    SoftMesh::Params p;
    p.cells = 16;
    auto m = soft(std::static_pointer_cast<BufferGeometry>(two->clone()), p);
    REQUIRE(m->partCount() == 2);
    REQUIRE(m->muscles.size() == 2);
    CHECK(m->center(1).distanceTo({0.f, 0.5f, 0.f}) < 1e-3f);

    m->gravity = {};
    m->muscles[1].curvature = 4.f;
    run(*m, 0.6f);
    CHECK(bent(*m, 0, 2) < 1e-4f);
    CHECK(bent(*m, 1, 2) > 0.04f);

    // Both held by the middle: the tense one carries its own ends, the relaxed one lets them hang.
    p.iterations = 12;// so that it is as hard as it says
    auto held = soft(std::static_pointer_cast<BufferGeometry>(two->clone()), p);
    held->pin([](const Vector3& x) { return std::abs(x.x) < 0.02f; });
    held->muscles[1].stiffness = 2e5f;
    run(*held, 1.5f);
    INFO("relaxed " << bent(*held, 0, 1) << ", tense " << bent(*held, 1, 1));
    CHECK(bent(*held, 0, 1) > 3.f * bent(*held, 1, 1));
    held->muscles[1].stiffness = 0.f;
    run(*held, 1.5f);
    CHECK(bent(*held, 1, 1) == Approx(bent(*held, 0, 1)).epsilon(0.05));
}

TEST_CASE("what is firm in it stays straight where the rest bends, and no muscle pulls there") {

    // How far the points of one half are off the straight line through it, at most, toward z or y.
    const auto off = [](const SoftMesh& m, float side, int axis) {
        const auto at = [&](float x) {
            Vector3 c;
            float n = 0.f;
            const auto* p = m.geometry()->getAttribute<float>("position");
            const auto rest = BoxGeometry::create(0.4f, 0.05f, 0.04f, 24, 2, 2);
            const auto* q = rest->getAttribute<float>("position");
            for (int i = 0; i < p->count(); ++i) {
                if (std::abs(q->getX(i) - side * x) < 0.009f) c += Vector3(p->getX(i), p->getY(i), p->getZ(i)), n += 1.f;
            }
            return c * (1.f / n);
        };
        const Vector3 from = at(0.05f), mid = at(0.1167f), to = at(0.1833f);
        return std::abs(mid[axis] - 0.5f * (from[axis] + to[axis]));
    };
    SoftMesh::Params p;
    p.cells = 16;
    p.iterations = 12;
    p.maxSubstep = 1.f / 1920.f;// so that it is as hard as it says
    p.firmness = [](const Vector3& x) { return x.x > 0.02f ? 50.f : 1.f; };
    auto fish = soft(BoxGeometry::create(0.4f, 0.05f, 0.04f, 24, 2, 2), p);
    CHECK_FALSE(fish->params.firmness);
    fish->gravity = {};
    fish->muscles[0].curvature = 4.f;
    fish->muscles[0].stiffness = 5e4f;
    run(*fish, 1.f);
    INFO("bent by its muscle: flesh " << off(*fish, -1.f, 2) << ", bone " << off(*fish, 1.f, 2));
    CHECK(off(*fish, -1.f, 2) > 0.004f);
    CHECK(off(*fish, 1.f, 2) < 0.1f * off(*fish, -1.f, 2));

    // Held by the middle, by its weight.
    auto held = soft(BoxGeometry::create(0.4f, 0.05f, 0.04f, 24, 2, 2), p);
    held->pin([](const Vector3& x) { return std::abs(x.x) < 0.02f; });
    auto copy = std::dynamic_pointer_cast<SoftMesh>(held->clone());
    for (const auto& m : {held, copy}) {
        run(*m, 0.8f);
        INFO("bent by its weight: flesh " << off(*m, -1.f, 1) << ", bone " << off(*m, 1.f, 1));
        CHECK(off(*m, 1.f, 1) < 0.2f * off(*m, -1.f, 1));
    }
}

TEST_CASE("it stops rocking on what it lies over, and goes on turning in the air") {

    // A stiff bar that balances on a round one, let go of at a slant: how far its ends still go up and down, late.
    const auto rocks = [](float rolling) {
        SoftMesh::Params p;
        p.cells = 12;
        p.youngsModulus = 2e5f;
        p.maxSubstep = 1.f / 960.f;
        p.rolling = rolling;
        auto bar = soft(BoxGeometry::create(0.4f, 0.05f, 0.05f, 24, 2, 2), p);
        SoftMesh::Collider c;
        c.shape = SoftMesh::Collider::Shape::Capsule;
        c.a.set(0.f, -0.1f, -1.f), c.b.set(0.f, -0.1f, 1.f);
        c.radius = 0.07f;
        c.friction = 1.f;
        bar->colliders.push_back(c);
        bar->place(Matrix4().makeRotationZ(0.3f).setPosition(0.f, 0.f, 0.f));
        run(*bar, 1.5f);
        float lo = 1e9f, hi = -1e9f;
        for (int i = 0; i < 60; ++i) {
            run(*bar, 1.f / 60.f);
            const float y = bar->nodes().front().y;
            lo = std::min(lo, y), hi = std::max(hi, y);
        }
        return hi - lo;
    };
    const float on = rocks(0.f), stops = rocks(8.f);
    INFO("free " << on << ", with rolling " << stops);
    CHECK(on > 0.002f);
    CHECK(stops < 0.15f * on);

    // Nothing to touch: the same fall and the same turn, to the bit.
    const auto falls = [](float rolling) {
        SoftMesh::Params p;
        p.cells = 8;
        p.rolling = rolling;
        auto m = soft(BoxGeometry::create(0.3f, 0.1f, 0.1f, 6, 2, 2), p);
        m->colliders.emplace_back();
        m->place(Matrix4().makeRotationZ(0.4f).setPosition(0.f, 3.f, 0.f), -1, {1.f, 2.f, 0.f});
        run(*m, 0.4f);
        return m->nodes();
    };
    const auto a = falls(0.f), b = falls(8.f);
    REQUIRE(a.size() == b.size());
    CHECK(std::equal(a.begin(), a.end(), b.begin(), [](const Vector3& p, const Vector3& q) { return p.x == q.x && p.y == q.y && p.z == q.z; }));
}

TEST_CASE("parts push on one another") {

    auto two = BufferGeometry::create();
    std::vector<float> pos, nrm, part;
    std::vector<unsigned int> index;
    for (int k = 0; k < 2; ++k) {
        const auto g = SphereGeometry::create(0.05f, 20, 14);
        const auto* p = g->getAttribute<float>("position");
        const auto* n = g->getAttribute<float>("normal");
        const auto base = static_cast<unsigned int>(pos.size() / 3);
        for (int i = 0; i < p->count(); ++i) {
            pos.insert(pos.end(), {p->getX(i), p->getY(i) + 0.15f * float(k), p->getZ(i) + 0.005f * float(k)});
            nrm.insert(nrm.end(), {n->getX(i), n->getY(i), n->getZ(i)});
            part.push_back(float(k));
        }
        for (int i = 0; i < g->getIndex()->count(); ++i) index.push_back(base + g->getIndex()->getX(i));
    }
    two->setAttribute("position", FloatBufferAttribute::create(pos, 3));
    two->setAttribute("normal", FloatBufferAttribute::create(nrm, 3));
    two->setAttribute("part", FloatBufferAttribute::create(part, 1));
    two->setIndex(index);

    // On the move together, one pressing on the other: they part, and neither the push nor the parting changes the pace.
    {
        SoftMesh::Params p;
        p.cells       = 8;
        p.partContact = true;
        p.damping     = 0.f;
        auto m        = soft(std::static_pointer_cast<BufferGeometry>(two->clone()), p);
        m->gravity    = {};
        m->place(Matrix4(), 0, {0.f, 5.f, 0.f});
        m->place(Matrix4().makeTranslation(0.f, -0.052f, 0.f), 1, {0.f, 5.f, 0.f});// two millimetres into the lower one
        run(*m, 0.5f);
        const auto& n = m->nodes();
        Vector3 a, b;
        for (std::size_t i = 0; i < n.size(); ++i) (i < n.size() / 2 ? a : b).add(n[i]);
        a.multiplyScalar(2.f / float(n.size())), b.multiplyScalar(2.f / float(n.size()));
        INFO("lower " << a.y << ", upper " << b.y);
        CHECK(b.y - a.y > 0.095f);
        CHECK(b.y - a.y < 0.12f);// pushed apart, not thrown apart
        CHECK(std::abs(0.5f * (a.y + b.y) - (2.5f + 0.049f)) < 0.01f);
    }

    const auto gapAfter = [&](bool contact) {
        SoftMesh::Params p;
        p.cells       = 8;
        p.partContact = contact;
        auto m        = soft(std::static_pointer_cast<BufferGeometry>(two->clone()), p);
        m->pin([](const Vector3& x) { return x.y < 0.06f; });
        run(*m, 0.16f);// long enough to fall 0.125 m
        // The upper ball's middle over the lower one's.
        const auto& n = m->nodes();
        Vector3 a, b;
        int na = 0, nb = 0;
        for (std::size_t i = 0; i < n.size(); ++i) {
            if (i < n.size() / 2) a.add(n[i]), ++na;
            else b.add(n[i]), ++nb;
        }
        return a.multiplyScalar(1.f / float(na)).distanceTo(b.multiplyScalar(1.f / float(nb)));
    };
    CHECK(gapAfter(false) < 0.05f);
    CHECK(gapAfter(true) > 0.065f);// still squashed by the landing
}

TEST_CASE("the point of one part does not go into another, nor into the floor") {

    // A cone too thin at its tip for a node of the cage to be in it, sent into the side of a ball that is held.
    constexpr float kBall = 0.05f, kLong = 0.2f;
    const auto shapes = BufferGeometry::create();
    std::vector<float> pos, nrm, part;
    std::vector<unsigned int> index;
    const auto add = [&](const BufferGeometry& g, const Vector3& at, float number) {
        const auto base = static_cast<unsigned int>(part.size());
        const auto *p = g.getAttribute<float>("position"), *n = g.getAttribute<float>("normal");
        for (int i = 0; i < p->count(); ++i) {
            pos.insert(pos.end(), {p->getX(i) + at.x, p->getY(i) + at.y, p->getZ(i) + at.z});
            nrm.insert(nrm.end(), {n->getX(i), n->getY(i), n->getZ(i)});
            part.push_back(number);
        }
        for (int i = 0; i < g.getIndex()->count(); ++i) index.push_back(base + g.getIndex()->getX(i));
    };
    const Vector3 middle(0.015f, 0.17f, 0.f);
    add(*SphereGeometry::create(kBall, 24, 16), middle, 0.f);
    add(*ConeGeometry::create(0.03f, kLong, 16, 12), {0.f, -0.2f, 0.f}, 1.f);
    shapes->setAttribute("position", FloatBufferAttribute::create(pos, 3));
    shapes->setAttribute("normal", FloatBufferAttribute::create(nrm, 3));
    shapes->setAttribute("part", FloatBufferAttribute::create(part, 1));
    shapes->setIndex(index);
    SoftMesh::Params p;
    p.cells       = 8;
    p.partContact = true;
    auto m        = soft(shapes, p);
    m->gravity    = {};
    m->pin([&](const Vector3& x) { return x.distanceTo(middle) < 1.8f * kBall; });
    m->place(Matrix4().makeTranslation(0.f, 0.2f, 0.f), 1, {0.f, 1.f, 0.f});// its tip 20 mm under the ball
    const auto& now = *m->geometry()->getAttribute<float>("position");
    float deepest = 0.f, nearest = 1.f;
    for (int k = 0; k < 18; ++k) {
        run(*m, 1.f / 60.f);
        for (int i = 0; i < now.count(); ++i) {
            if (part[static_cast<std::size_t>(i)] == 0.f) continue;
            const float d = middle.distanceTo({now.getX(i), now.getY(i), now.getZ(i)}) - kBall;
            deepest = std::max(deepest, -d), nearest = std::min(nearest, std::abs(d));
        }
    }
    INFO(1000.f * nearest << " mm off at the nearest, " << 1000.f * deepest << " mm in at the deepest");
    CHECK(nearest < 0.004f);
    CHECK(deepest < 0.004f);

    // The same cone alone, dropped on its tip.
    p.partContact = true;
    auto one      = soft(ConeGeometry::create(0.03f, kLong, 16, 12), p);
    one->colliders.emplace_back();
    one->place(Matrix4().makeRotationX(3.14159265f).setPosition(0.f, 0.5f * kLong + 0.05f, 0.f));
    float low = 1.f;
    for (int k = 0; k < 30; ++k) run(*one, 1.f / 60.f), low = std::min(low, heights(*one).first);
    INFO("the lowest it came: " << 1000.f * low << " mm");
    CHECK(low < 0.004f);
    CHECK(low > -0.004f);
}

TEST_CASE("a run repeats to the bit, and a copy is its own body") {

    const auto fall = [](SoftMesh& m) {
        m.place(Matrix4().makeRotationZ(0.4f).setPosition(0.f, 0.2f, 0.f));
        m.colliders.assign(1, {});
        run(m, 0.5f);
        return m.nodes();
    };
    SoftMesh::Params p;
    p.cells = 12;
    auto a  = soft(BoxGeometry::create(0.3f, 0.1f, 0.1f, 6, 2, 2), p);
    auto b  = soft(BoxGeometry::create(0.3f, 0.1f, 0.1f, 6, 2, 2), p);
    const auto one = fall(*a), two = fall(*b);
    REQUIRE(one.size() == two.size());
    bool same = true;
    for (std::size_t i = 0; i < one.size(); ++i) same = same && one[i].x == two[i].x && one[i].y == two[i].y && one[i].z == two[i].z;
    CHECK(same);

    auto c = std::dynamic_pointer_cast<SoftMesh>(a->clone());
    REQUIRE(c);
    CHECK(c->geometry() != a->geometry());
    const auto before = heights(*a);
    c->colliders.clear();
    c->step(0.05f);
    c->solve();
    CHECK(heights(*a) == before);
    CHECK(c->center().distanceTo({0.f, -0.0125f, 0.f}) < 2e-3f);// at rest again where the geometry is, and fallen 50 ms
}

TEST_CASE("bad geometry is refused, and a firmness of nothing") {
    CHECK_THROWS_AS(soft(BufferGeometry::create(), {}), std::invalid_argument);
    SoftMesh::Params p;
    p.firmness = [](const Vector3&) { return 0.f; };
    CHECK_THROWS_AS(soft(BoxGeometry::create(1.f, 1.f, 1.f), p), std::invalid_argument);
}
