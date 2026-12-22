// Safety fences and guard rails as document content: their configs, the line they stand on, their
// generated meshes, saving and loading. What they do at Play is GuardingPhysics_test's.

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/editor/GuardingConfig.hpp"
#include "threepp/extras/editor/ObjectFactory.hpp"
#include "threepp/extras/editor/SceneDocument.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::editor;
using Catch::Matchers::WithinAbs;
using industrial::GuardRail;
using industrial::SafetyFence;

namespace {

    // Where an opening's middle is.
    template<class Config>
    Vector2 spot(const Config& c, std::size_t i) {

        const auto& o = c.openings.at(i);
        const auto side = static_cast<std::size_t>(o.side);
        REQUIRE(side < c.sideCount());
        const auto &a = c.path[side], &b = c.path[(side + 1) % c.path.size()];
        const float t = o.at / c.sideLength(side);
        return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t};
    }

    template<class Config>
    Config cell() {

        Config c;
        c.path = {{-3.f, 2.f}, {3.f, 2.f}, {3.f, -2.f}, {-3.f, -2.f}};
        c.closed = true;
        for (int side = 0; side < 4; ++side) {
            typename Config::Opening o;
            o.side = side;
            o.at = 1.2f;
            c.openings.push_back(o);
        }
        return c;
    }

    std::vector<std::string> names(const Object3D& group) {

        std::vector<std::string> out;
        for (const auto* child : group.children) out.push_back(child->name);
        return out;
    }

}// namespace

TEST_CASE("SafetyFenceConfig: userData round trip preserves every field") {

    using Kind = SafetyFence::Opening::Kind;
    SafetyFenceConfig config;
    config.path = {{-1.25f, 0.5f}, {4.f, 0.5f}, {4.f, -3.1f}};
    config.closed = true;
    config.height = 1.8f;
    config.panelWidth = 1.1f;
    config.openings = {{Kind::Door, 0, 2.f, 0.9f, 0.f, 0.25f, true}, {Kind::DoubleDoor, 1, 1.5f, 1.6f}, {Kind::SlidingDoor, 2, 2.2f, 1.4f, 0.f, 1.f}, {Kind::Gap, 2, 0.6f, 0.8f, 1.1f}};
    config.postColor = Color(0x2050a0);
    config.panelColor = Color(0x101112);
    config.sheetColor = Color(0x884422);
    config.colliders = false;
    config.friction = 0.35f;

    auto node = Group::create();
    REQUIRE_FALSE(SafetyFenceConfig::is(*node));
    config.write(*node);
    REQUIRE(SafetyFenceConfig::is(*node));
    CHECK_FALSE(GuardRailConfig::is(*node));
    CHECK(SafetyFenceConfig::read(*node) == config);
    SafetyFenceConfig::erase(*node);
    CHECK_FALSE(SafetyFenceConfig::is(*node));

    for (const auto infill : {SafetyFence::Infill::Mesh, SafetyFence::Infill::Clear, SafetyFence::Infill::Sheet}) {
        config.infill = infill;
        CHECK(SafetyFenceConfig::decode(config.encode()) == config);
    }

    // Unknown keys and unreadable values leave the defaults.
    SafetyFenceConfig expected;
    expected.height = 3.f;
    CHECK(SafetyFenceConfig::decode("height=3;bays=9;postColor=yellow;infill=glass;path=1:2;openings=door") == expected);
    expected.path = {{0.f, 0.f}, {5.f, 1.f}};
    CHECK(SafetyFenceConfig::decode("height=3;path=0:0,x:1,nan:2,5:1").value() == expected);
}

TEST_CASE("GuardRailConfig: userData round trip preserves every field") {

    GuardRailConfig config;
    config.kind = GuardRail::Kind::Barrier;
    config.path = {{0.f, 0.f}, {0.f, 4.5f}, {2.f, 6.f}, {7.f, 6.f}};
    config.height = 0.45f;
    config.spacing = 2.f;
    config.toeBoard = false;
    config.openings = {{0, 2.f, 1.1f}, {2, 3.f, 0.8f, true, 0.4f, true}};
    config.color = Color(0xf0b400);
    config.painted = true;
    config.colliders = false;
    config.friction = 0.2f;

    auto node = Group::create();
    config.write(*node);
    CHECK(GuardRailConfig::is(*node));
    CHECK_FALSE(SafetyFenceConfig::is(*node));
    CHECK(GuardRailConfig::read(*node) == config);
    config.kind = GuardRail::Kind::Handrail;
    config.closed = true;
    CHECK(GuardRailConfig::decode(config.encode()) == config);

    GuardRailConfig expected;
    expected.spacing = 1.f;
    CHECK(GuardRailConfig::decode("spacing=1;kind=rope;path=;openings=,,;color=1") == expected);
}

TEST_CASE("Guarding configs: the defaults are the generators', and a document cannot ask for too much") {

    CHECK(SafetyFenceConfig{}.params() == SafetyFence::Params{});
    CHECK(GuardRailConfig{}.params() == GuardRail::Params{});
    CHECK(SafetyFenceConfig::decode("") == SafetyFenceConfig{});

    std::string path, openings;
    for (int i = 0; i < 100; ++i) {
        path += (i ? "," : "") + std::string(i % 2 ? "1e8:-1e8" : "-1e8:1e8");
        openings += (i ? ",0:" : "0:") + std::to_string(i * 9);
    }
    const auto fence = SafetyFenceConfig::decode("path=" + path + ";panelWidth=0;height=1e9").value();
    CHECK(fence.path.size() == SafetyFenceConfig::maxCorners);
    CHECK(fence.params().height == 4.f);
    CHECK(SafetyFence::colliders(fence.params()).size() < 10000);
    const auto rail = GuardRailConfig::decode("path=" + path + ";spacing=-3;openings=" + openings).value();
    CHECK(rail.openings.size() == GuardRailConfig::maxOpenings);
    CHECK(GuardRail::colliders(rail.params()).size() < 20000);
}

TEMPLATE_TEST_CASE("Guarding configs: corners come and go under the openings", "", SafetyFenceConfig, GuardRailConfig) {

    const auto was = cell<TestType>();
    REQUIRE(was.sideCount() == 4);

    // A side in two: nothing moves.
    for (std::size_t side = 0; side < 4; ++side) {
        auto split = was;
        split.openings[side].at = 0.7f * split.sideLength(side);
        const auto before = split;
        split.splitSide(side);
        REQUIRE(split.path.size() == 5);
        for (std::size_t i = 0; i < 4; ++i) CHECK(spot(split, i).distanceTo(spot(before, i)) < 1e-4f);
        // and back
        split.removeCorner(side + 1);
        CHECK(split.path == was.path);
        for (std::size_t i = 0; i < 4; ++i) CHECK(spot(split, i).distanceTo(spot(before, i)) < 1e-4f);
    }

    // A corner of a ring: the openings on its two sides go to the one that is left.
    for (std::size_t corner = 0; corner < 4; ++corner) {
        auto less = was;
        less.removeCorner(corner);
        CHECK(less.closed);
        REQUIRE(less.path.size() == 3);
        for (std::size_t i = 0; i < 4; ++i) {
            const bool near = i == corner || i == (corner + 3) % 4;
            if (!near) CHECK(spot(less, i).distanceTo(spot(was, i)) < 1e-4f);
            else CHECK(less.openings[i].at < less.sideLength(static_cast<std::size_t>(less.openings[i].side)));
        }
    }

    // Along its side, a corner leaves the openings where they are.
    auto longer = was;
    longer.moveCorner(1, {5.f, 2.f});
    longer.moveCorner(0, {-4.f, 2.f});
    CHECK(spot(longer, 0).distanceTo(spot(was, 0)) < 1e-4f);
    longer.moveCorner(0, {1e9f, 0.f});
    CHECK(longer.path[0].x == TestType::farthest);

    // The ends of an open line take their sides with them.
    auto open = was;
    open.closed = false;
    open.openings.pop_back();
    auto shorter = open;
    shorter.removeCorner(0);
    REQUIRE(shorter.openings.size() == 2);
    CHECK(spot(shorter, 0).distanceTo(spot(open, 1)) < 1e-4f);
    shorter.removeCorner(2);
    REQUIRE(shorter.openings.size() == 1);
    shorter.removeCorner(0);
    CHECK(shorter.path.size() == 2);// a line has two
}

TEMPLATE_TEST_CASE("Guarding configs: a line turned round has its front on the other side", "", SafetyFenceConfig, GuardRailConfig) {

    for (const bool closed : {true, false}) {
        auto was = cell<TestType>();
        was.closed = closed;
        if (!closed) was.openings.pop_back();
        auto turned = was;
        turned.turnRound();
        CHECK(turned.path.front() == was.path.back());
        for (std::size_t i = 0; i < was.openings.size(); ++i) {
            CHECK(spot(turned, i).distanceTo(spot(was, i)) < 1e-4f);
            CHECK(turned.openings[i].flipped);
        }
        turned.turnRound();
        CHECK(turned.path == was.path);
        for (std::size_t i = 0; i < was.openings.size(); ++i) {
            CHECK(spot(turned, i).distanceTo(spot(was, i)) < 1e-4f);
            CHECK(turned.openings[i].side == was.openings[i].side);
            CHECK_FALSE(turned.openings[i].flipped);
        }
    }
}

TEMPLATE_TEST_CASE("Guarding configs: corners added one by one go round a cell, and a rectangle has a size", "", SafetyFenceConfig, GuardRailConfig) {

    TestType c;
    c.path = {{0.f, 0.f}, {2.f, 0.f}};
    CHECK_FALSE(c.rectangle());
    c.addCorner();
    c.addCorner();
    REQUIRE(c.path.size() == 4);
    CHECK(c.path[2].distanceTo({2.f, -2.f}) < 1e-5f);// behind it
    CHECK(c.path[3].distanceTo({0.f, -2.f}) < 1e-5f);
    c.closed = true;
    REQUIRE(c.rectangle());
    CHECK(c.rectangle()->distanceTo({2.f, 2.f}) < 1e-5f);

    typename TestType::Opening o;
    o.side = 1;
    o.at = 1.f;
    c.openings = {o};
    c.resizeRectangle({6.f, 5.f});
    CHECK(c.rectangle()->distanceTo({6.f, 5.f}) < 1e-5f);
    CHECK(c.path[0].distanceTo({-2.f, 1.5f}) < 1e-5f);
    CHECK_THAT(c.openings[0].at, WithinAbs(2.5, 1e-5));

    c.addCorner();
    CHECK(c.path.size() == 5);
    CHECK_FALSE(c.rectangle());
    c.path[4].x += 0.5f;
    c.makeRectangle();
    CHECK(c.rectangle()->distanceTo({6.f, 5.f}) < 1e-5f);

    TestType line;
    line.makeRectangle();
    REQUIRE(line.rectangle());
    CHECK(line.rectangle()->y == 3.f);
    CHECK(line.path[0].y == 0.f);// the line was its front

    while (line.path.size() < TestType::maxCorners) line.addCorner();
    line.addCorner();
    CHECK(line.path.size() == TestType::maxCorners);
}

TEMPLATE_TEST_CASE("Guarding configs: the generated group follows the config and stays the same node", "", SafetyFenceConfig, GuardRailConfig) {

    constexpr bool fence = std::is_same_v<TestType, SafetyFenceConfig>;
    Scene scene;
    auto owner = fence ? ObjectFactory::createSafetyFence(scene) : ObjectFactory::createGuardRail(scene);
    scene.add(owner);
    CHECK(owner->name == (fence ? "Safety Fence" : "Guard Rail"));
    auto* group = TestType::derivedGroup(*owner);
    REQUIRE(group);
    REQUIRE_FALSE(group->children.empty());

    auto helper = Object3D::create();
    owner->add(helper);
    CHECK(TestType::ownerOf(*owner) == owner.get());
    CHECK(TestType::ownerOf(*group->children.front()) == owner.get());
    CHECK(TestType::ownerOf(*helper) == nullptr);

    const auto box = [&] {
        scene.updateMatrixWorld(true);
        return Box3().setFromObject(*group);
    };
    auto config = TestType::read(*owner).value();
    CHECK_THAT(box().max().y, WithinAbs(config.height, 0.03));

    config.height = 1.4f;
    config.path = {{0.f, 0.f}, {0.f, 5.f}};
    config.closed = false;
    config.openings.clear();
    config.syncDerived(*owner);
    CHECK(TestType::derivedGroup(*owner) == group);
    CHECK_THAT(box().max().y, WithinAbs(1.4, 0.03));
    CHECK_THAT(box().max().z, WithinAbs(5., 0.1));
    CHECK(box().max().x < 0.2f);
    CHECK(owner->children.size() == 2);
}

TEMPLATE_TEST_CASE("Guarding configs: a saved one loads with its meshes", "", SafetyFenceConfig, GuardRailConfig) {

    constexpr bool fence = std::is_same_v<TestType, SafetyFenceConfig>;
    SceneDocument authoring;
    auto owner = fence ? ObjectFactory::createSafetyFence(authoring.scene()) : ObjectFactory::createGuardRail(authoring.scene());
    authoring.scene().add(owner);
    const auto config = TestType::read(*owner).value();

    std::string error;
    const auto json = authoring.toJson(false, &error);
    REQUIRE(error.empty());
    SceneDocument loaded;
    REQUIRE(loaded.openJson(json, &error));
    const Object3D* found = nullptr;
    loaded.scene().traverse([&](Object3D& o) {
        if (TestType::is(o)) found = &o;
    });
    REQUIRE(found);
    CHECK(TestType::read(*found) == config);
    REQUIRE(TestType::derivedGroup(*found));
    CHECK(names(*TestType::derivedGroup(*found)) == names(*TestType::derivedGroup(*owner)));

    std::size_t nets = 0;
    TestType::derivedGroup(*found)->children.front()->parent->traverseType<LOD>([&](LOD& lod) {
        ++nets;
        CHECK(lod.getLevels().size() == 2);
    });
    CHECK((nets > 0) == fence);
}
