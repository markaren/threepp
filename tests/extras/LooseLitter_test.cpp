#include <catch2/catch_test_macros.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/vegetation/LooseLitter.hpp"
#include "threepp/extras/vegetation/ScatterField.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace threepp;
using namespace threepp::vegetation;

namespace {

    // Leaves of two kinds, some layers deep, on ground that rolls a little.
    struct Pile {
        static float ground(float x, float z) { return 0.02f * std::sin(5.f * x) * std::cos(4.f * z); }

        LitterBed bed{{-0.8f, -0.8f}, {0.8f, 0.8f}, ground};
        std::vector<std::shared_ptr<ScatterField>> fields;
        std::vector<Litter> kinds;
        std::vector<Matrix4> before;
        LooseLitter loose{bed, 5u};

        explicit Pile(int count = 1400) {
            math::Rng dice(11u);
            std::vector<std::vector<ScatterField::Place>> places(4);
            for (int i = 0; i < count; ++i) {
                const auto k = static_cast<size_t>(i % 4);
                const Litter kind = k < 2 ? Litter::OakLeaf : Litter::BirchLeaf;
                LitterBed::Piece p;
                p.x = dice.nextFloat(-0.75f, 0.75f), p.z = dice.nextFloat(-0.75f, 0.75f), p.yaw = dice.nextFloat(0.f, 6.28f);
                p.scale = dice.nextFloat(0.8f, 1.15f), p.size = litterSize(kind), p.loft = k < 2 ? 0.0050f : 0.0032f;
                if (const auto at = bed.drop(p)) places[k].push_back({*at, Color(1.f, 1.f, 1.f)});
            }
            for (size_t k = 0; k < 4; ++k) {
                const Litter kind = k < 2 ? Litter::OakLeaf : Litter::BirchLeaf;
                kinds.push_back(kind);
                fields.push_back(std::make_shared<ScatterField>(std::vector<ScatterField::Level>{{makeLitter(kind, static_cast<int>(k) + 1, 1), 0.f}, {makeLitter(kind, static_cast<int>(k) + 1, 2), 4.f}},
                                                                makeLitterMaterial(kind), places[k], 20.f));
                loose.add(fields.back(), kind);
            }
            before = now();
        }

        [[nodiscard]] std::vector<Matrix4> now() const {
            std::vector<Matrix4> all;
            for (const auto& f : fields) {
                for (const auto& p : f->places()) all.push_back(p.at);
            }
            return all;
        }

        void update(float dt) {
            loose.update(dt);
            for (const auto& f : fields) f->update({0.f, 0.6f, 1.2f});
        }

        // Its middle and its highest and lowest corner, over the ground alone.
        struct Lie {
            Vector3 middle;
            float lowest = 1e9f;
        };
        [[nodiscard]] std::vector<Lie> lies() const {
            std::vector<Lie> all;
            for (const auto& f : fields) {
                const auto& v = f->meshes().front()->geometry()->getAttribute<float>("position")->array();
                for (const auto& p : f->places()) {
                    Lie l;
                    for (size_t i = 0; i + 2 < v.size(); i += 3) {
                        Vector3 q{v[i], v[i + 1], v[i + 2]};
                        q.applyMatrix4(p.at);
                        l.middle += q;
                        l.lowest = std::min(l.lowest, q.y - ground(q.x, q.z));
                    }
                    l.middle /= static_cast<float>(v.size() / 3);
                    all.push_back(l);
                }
            }
            return all;
        }
    };

    float apart(const Matrix4& a, const Matrix4& b) { return std::hypot(a.elements[12] - b.elements[12], a.elements[13] - b.elements[13], a.elements[14] - b.elements[14]); }

    // From one side to the other in a second and a half, half sunk in the leaves.
    template<class F>
    void roll(Pile& pile, int frames, float dt, F&& each) {
        const auto at = [&](int i) {
            const float x = -0.9f + 1.2f * static_cast<float>(i) * dt;
            return Vector3{x, Pile::ground(x, 0.05f) + 0.055f, 0.05f};
        };
        for (int i = 0; i < frames; ++i) {
            if (at(i + 1).x < 0.9f) pile.loose.push(at(i), at(i + 1), 0.05f);
            pile.update(dt);
            each(i);
        }
    }

}// namespace

TEST_CASE("leaves lie still until something moves among them") {

    Pile pile;
    REQUIRE(pile.loose.size() > 1200);
    for (int i = 0; i < 60; ++i) pile.update(1.f / 60.f);
    CHECK(pile.loose.moving() == 0);
    // Something that stands there does not count.
    for (int i = 0; i < 60; ++i) {
        pile.loose.push({0.f, 0.03f, 0.f}, {0.f, 0.03f, 0.f}, 0.05f);
        pile.update(1.f / 60.f);
    }
    CHECK(pile.loose.moving() == 0);
    const auto after = pile.now();
    REQUIRE(std::equal(after.begin(), after.end(), pile.before.begin(), [](const Matrix4& a, const Matrix4& b) { return a.elements == b.elements; }));
}

TEST_CASE("a ball that rolls through a pile throws leaves aside, and they come to rest on it") {

    Pile pile;
    const auto lay = pile.lies();
    size_t most = 0, last = 0;
    float farthest = 0.f, sudden = 0.f;
    auto was = pile.now();
    int restless = 0;
    roll(pile, 480, 1.f / 60.f, [&](int i) {
        const auto now = pile.now();
        most = std::max(most, pile.loose.moving());
        last = pile.loose.moving();
        for (size_t k = 0; k < now.size(); ++k) {
            const float d = apart(now[k], was[k]);
            sudden = std::max(sudden, d);
            if (i > 420 && d > 0.f) ++restless;
        }
        was = now;
    });
    INFO("most at once " << most << ", still moving " << last << ", longest way in a frame " << sudden << ", moves in the last second " << restless);
    CHECK(most > 25);
    CHECK(most < 400);
    CHECK(last == 0);
    CHECK(restless == 0);
    CHECK(sudden < 0.06f);// 3.6 m/s

    const auto after = pile.now();
    const auto lies = pile.lies();
    int moved = 0, turned = 0, far = 0, under = 0, high = 0;
    float deepest = 0.f, deepestBefore = 0.f;
    for (const auto& l : lay) deepestBefore = std::min(deepestBefore, l.lowest);
    for (size_t k = 0; k < after.size(); ++k) {
        const float d = apart(after[k], pile.before[k]);
        if (d == 0.f) continue;
        ++moved;
        farthest = std::max(farthest, d);
        if (std::abs(pile.before[k].elements[14] - 0.05f) > 0.25f) ++far;
        if (after[k].elements[5] * pile.before[k].elements[5] < 0.f) ++turned;
        if (lies[k].lowest < -0.004f) ++under;
        deepest = std::min(deepest, lies[k].lowest);
        const float x = lies[k].middle.x, z = lies[k].middle.z;
        if (std::abs(x) < 0.75f && std::abs(z) < 0.75f && lies[k].middle.y > pile.bed.height(x, z) + 0.02f) ++high;
    }
    INFO("moved " << moved << ", turned over " << turned << ", farthest " << farthest << ", from far " << far << ", in the ground " << under << ", in the air " << high << ", deepest " << deepest << ", before " << deepestBefore);
    CHECK(moved > 60);
    CHECK(moved < 700);
    CHECK(far == 0);
    CHECK(under == 0);
    CHECK(high == 0);
    CHECK(farthest < 1.f);
}

TEST_CASE("the same push gives the same pile") {

    Pile a, b;
    roll(a, 200, 1.f / 60.f, [](int) {});
    roll(b, 200, 1.f / 60.f, [](int) {});
    const auto one = a.now(), two = b.now();
    CHECK(std::equal(one.begin(), one.end(), two.begin(), [](const Matrix4& p, const Matrix4& q) { return p.elements == q.elements; }));
}

TEST_CASE("a leaf falls as a leaf does, and lies on the pile") {

    Pile pile;
    REQUIRE(pile.loose.fall({0.1f, 2.f, 0.1f}));
    CHECK(pile.loose.moving() == 1);
    const auto start = pile.now();
    size_t which = 0;
    for (size_t k = 0; k < start.size(); ++k) {
        if (start[k].elements[13] > 1.8f) which = k;
    }
    float seconds = 0.f;
    while (pile.loose.moving() && seconds < 20.f) {
        pile.update(1.f / 60.f);
        seconds += 1.f / 60.f;
    }
    const auto end = pile.now()[which];
    INFO("down in " << seconds << " s, " << std::hypot(end.elements[12] - 0.1f, end.elements[14] - 0.1f) << " m off");
    CHECK(seconds > 1.2f);
    CHECK(seconds < 6.f);
    CHECK(end.elements[13] < 0.12f);
}

TEST_CASE("wind takes the loosest leaves, and only where it blows") {

    Pile pile;
    pile.loose.air([](const Vector3& p) { return p.x < 0.f ? Vector3{0.f, 0.f, 2.6f} : Vector3{0.f, 0.f, 0.4f}; });
    for (int i = 0; i < 60; ++i) pile.update(1.f / 60.f);
    pile.loose.air({});
    for (int i = 0; i < 400; ++i) pile.update(1.f / 60.f);
    const auto after = pile.now();
    int left = 0, right = 0, turned = 0;
    for (size_t k = 0; k < after.size(); ++k) {
        if (apart(after[k], pile.before[k]) > 0.f) ++(pile.before[k].elements[12] < 0.05f ? left : right);
        if (after[k].elements[5] * pile.before[k].elements[5] < 0.f) ++turned;
    }
    INFO(left << " where it blows, " << right << " beside it, turned over " << turned);
    CHECK(turned > 20);
    CHECK(left > 10);
    CHECK(left < 500);
    CHECK(right == 0);
    CHECK(pile.loose.moving() == 0);
}

TEST_CASE("a bed sinks where a piece is taken and rises where one is laid") {

    LitterBed bed({-0.3f, -0.3f}, {0.3f, 0.3f}, [](float, float) { return 0.f; });
    LitterBed::Piece p;
    p.size = {0.1f, 0.06f}, p.loft = 0.005f;
    const auto at = bed.drop(p);
    REQUIRE(at);
    const float up = bed.height(0.f, 0.f);
    CHECK(up > 0.003f);
    bed.take(*at, p.size, p.loft);
    CHECK(std::abs(bed.height(0.f, 0.f)) < 1e-4f);
    bed.lay(*at, p.size, p.loft);
    CHECK(std::abs(bed.height(0.f, 0.f) - up) < 1e-4f);
    CHECK(bed.height(2.f, 2.f) == 0.f);
}
