// Safety fences, guard rails and garden fences as document content: their configs, the line they stand on,
// their generated meshes, saving and loading. What they do at Play is GuardingPhysics_test's.

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/editor/GuardingConfig.hpp"
#include "threepp/extras/editor/ObjectFactory.hpp"
#include "threepp/extras/editor/SceneDocument.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/Texture.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::editor;
using Catch::Matchers::WithinAbs;
using industrial::GuardRail;
using industrial::SafetyFence;
using terrain::Fence;

namespace {

    // Where an opening's middle is.
    template<class Config>
    Vector2 spot(const Config& c, std::size_t i) {

        const auto& o = openingsOf(c).at(i);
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
            openingsOf(c).push_back(o);
        }
        return c;
    }

    // From the editor's menu.
    template<class Config>
    std::shared_ptr<Group> added(const Object3D& root) {

        if constexpr (std::is_same_v<Config, SafetyFenceConfig>) return ObjectFactory::createSafetyFence(root);
        else if constexpr (std::is_same_v<Config, GuardRailConfig>) return ObjectFactory::createGuardRail(root);
        else return ObjectFactory::createFence(root);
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

TEST_CASE("FenceConfig: userData round trip preserves every field") {

    using Style = Fence::Style;
    FenceConfig config;
    config.path = {{-1.25f, 0.5f}, {4.f, 0.5f}, {4.f, -3.1f}};
    config.closed = true;
    config.height = 1.35f;
    config.postSpacing = 2.1f;
    config.gates = {{0, 2.f, 0.9f, false, 0.25f, true}, {2, 3.f, 2.8f, true, 1.f}};
    config.painted = false;
    config.color = Color(0x8b2f1e);
    config.weathering = 0.65f;
    config.seed = ~std::uint64_t{0};
    config.colliders = false;
    config.friction = 0.35f;

    auto node = Group::create();
    config.write(*node);
    CHECK(FenceConfig::is(*node));
    CHECK_FALSE(SafetyFenceConfig::is(*node));
    CHECK(FenceConfig::read(*node) == config);

    for (const auto style : {Style::Picket, Style::Board, Style::Ranch, Style::Roundpole, Style::Iron, Style::ChainLink}) {
        config.style = style;
        for (const auto top : {Fence::Top::Pointed, Fence::Top::Round, Fence::Top::Flat}) {
            config.top = top;
            CHECK(FenceConfig::decode(config.encode()) == config);
        }
    }

    FenceConfig expected;
    expected.weathering = 0.5f;
    CHECK(FenceConfig::decode("weathering=0.5;style=hedge;top=;seed=-4;gates=,3;height=nan;color=white") == expected);
}

TEST_CASE("FenceConfig: another style or finish comes as it usually is, on the same line") {

    using Style = Fence::Style;
    auto config = cell<FenceConfig>();
    config.seed = 7;
    config.top = Fence::Top::Round;
    config.friction = 0.2f;
    const auto was = config;
    for (const auto style : {Style::ChainLink, Style::Board, Style::Ranch, Style::Roundpole, Style::Iron, Style::Picket}) {
        config.restyle(style);
        auto expected = Fence::Params::of(style);
        expected.path = was.path;
        expected.closed = was.closed;
        expected.gates = was.gates;
        expected.top = was.top;
        expected.seed = was.seed;
        CHECK(config.params() == expected);
        CHECK(config.friction == was.friction);
        // the other finish and back
        config.refinish(!expected.painted);
        CHECK(config.painted != expected.painted);
        CHECK(config.color != expected.color);
        config.refinish(expected.painted);
        CHECK(config.params() == expected);
    }
    CHECK(config == was);
}

TEST_CASE("FenceConfig: a fence ends after a kilometre") {

    FenceConfig config;
    config.path = {{-100.f, -100.f}, {100.f, -100.f}, {100.f, 100.f}, {-100.f, 100.f}, {-100.f, -95.f}, {100.f, -40.f}};
    config.gates = {{.side = 1, .at = 5.f}, {.side = 4, .at = 5.f}};
    auto p = config.params();
    CHECK(p.path == std::vector(config.path.begin(), config.path.end() - 1));
    CHECK(config.built().size() == 1);
    // What is left out does not change the rest.
    config.postSpacing = 0.7f;
    CHECK(config.params().postSpacing == 0.7f);

    // round a square of 200 m, and one more side
    config.path.resize(4);
    config.closed = true;
    p = config.params();
    CHECK(p.path == config.path);
    CHECK(p.closed);
    config.path = {{-100.f, -100.f}, {100.f, -100.f}, {-100.f, 0.f}, {100.f, 0.f}, {-100.f, 100.f}, {100.f, 100.f}};
    p = config.params();
    CHECK(p.path.size() == 5);
    CHECK_FALSE(p.closed);
}

TEST_CASE("FenceConfig: a fence that is made again keeps its textures") {

    auto node = Group::create();
    const auto map = [&] {
        std::shared_ptr<Texture> out;
        node->traverseType<Mesh>([&](Mesh& mesh) {
            const auto* material = mesh.material()->as<MeshStandardMaterial>();
            if (material && material->map) out = material->map;
        });
        return out;
    };
    FenceConfig config;
    config.syncDerived(*node);
    const std::weak_ptr<Texture> was = map();
    REQUIRE_FALSE(was.expired());
    config.height = 1.4f;
    config.syncDerived(*node);
    CHECK_FALSE(was.expired());
    CHECK(map() == was.lock());
}

TEST_CASE("FenceConfig: gates there is no room for are not among those built") {

    FenceConfig config;// 8 m long
    config.gates = {{0, 2.f, 1.f}, {0, 5.f, 12.f}, {3, 1.f, 1.f}, {0, 7.f, 0.1f}};
    const auto built = config.built();
    REQUIRE(built.size() == 2);
    CHECK_THAT(built[1].width, WithinAbs(FenceConfig::narrowest(config.gates[3]), 1e-5));
}

TEST_CASE("Guarding configs: the defaults are the generators', and a document cannot ask for too much") {

    CHECK(SafetyFenceConfig{}.params() == SafetyFence::Params{});
    CHECK(GuardRailConfig{}.params() == GuardRail::Params{});
    CHECK(FenceConfig{}.params() == Fence::Params{});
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
    const auto garden = FenceConfig::decode("style=ranch;path=" + path + ";postSpacing=0;height=9;gates=" + openings).value();
    CHECK(garden.gates.size() == FenceConfig::maxOpenings);
    CHECK(garden.params().height == 3.f);
    CHECK(Fence::colliders(garden.params()).size() < 10000);
}

TEMPLATE_TEST_CASE("Guarding configs: corners come and go under the openings", "", SafetyFenceConfig, GuardRailConfig, FenceConfig) {

    const auto was = cell<TestType>();
    REQUIRE(was.sideCount() == 4);

    // A side in two: nothing moves.
    for (std::size_t side = 0; side < 4; ++side) {
        auto split = was;
        openingsOf(split)[side].at = 0.7f * split.sideLength(side);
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
            else CHECK(openingsOf(less)[i].at < less.sideLength(static_cast<std::size_t>(openingsOf(less)[i].side)));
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
    openingsOf(open).pop_back();
    auto shorter = open;
    shorter.removeCorner(0);
    REQUIRE(openingsOf(shorter).size() == 2);
    CHECK(spot(shorter, 0).distanceTo(spot(open, 1)) < 1e-4f);
    shorter.removeCorner(2);
    REQUIRE(openingsOf(shorter).size() == 1);
    shorter.removeCorner(0);
    CHECK(shorter.path.size() == 2);// a line has two
}

TEMPLATE_TEST_CASE("Guarding configs: a line turned round has its front on the other side", "", SafetyFenceConfig, GuardRailConfig, FenceConfig) {

    for (const bool closed : {true, false}) {
        auto was = cell<TestType>();
        was.closed = closed;
        if (!closed) openingsOf(was).pop_back();
        auto turned = was;
        turned.turnRound();
        CHECK(turned.path.front() == was.path.back());
        for (std::size_t i = 0; i < openingsOf(was).size(); ++i) {
            CHECK(spot(turned, i).distanceTo(spot(was, i)) < 1e-4f);
            CHECK(openingsOf(turned)[i].flipped);
        }
        turned.turnRound();
        CHECK(turned.path == was.path);
        for (std::size_t i = 0; i < openingsOf(was).size(); ++i) {
            CHECK(spot(turned, i).distanceTo(spot(was, i)) < 1e-4f);
            CHECK(openingsOf(turned)[i].side == openingsOf(was)[i].side);
            CHECK_FALSE(openingsOf(turned)[i].flipped);
        }
    }
}

TEMPLATE_TEST_CASE("Guarding configs: corners added one by one go round a cell, and a rectangle has a size", "", SafetyFenceConfig, GuardRailConfig, FenceConfig) {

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
    openingsOf(c) = {o};
    c.resizeRectangle({6.f, 5.f});
    CHECK(c.rectangle()->distanceTo({6.f, 5.f}) < 1e-5f);
    CHECK(c.path[0].distanceTo({-2.f, 1.5f}) < 1e-5f);
    CHECK_THAT(openingsOf(c)[0].at, WithinAbs(2.5, 1e-5));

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

TEMPLATE_TEST_CASE("Guarding configs: the generated group follows the config and stays the same node", "", SafetyFenceConfig, GuardRailConfig, FenceConfig) {

    constexpr bool garden = std::is_same_v<TestType, FenceConfig>;
    constexpr double over = garden ? 0.09 : 0.03;// a garden fence's posts are higher
    Scene scene;
    auto owner = added<TestType>(scene);
    scene.add(owner);
    CHECK(owner->name == (garden ? "Fence" : std::is_same_v<TestType, SafetyFenceConfig> ? "Safety Fence" : "Guard Rail"));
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
    CHECK_THAT(box().max().y, WithinAbs(config.height, over));

    config.height = 1.4f;
    config.path = {{0.f, 0.f}, {0.f, 5.f}};
    config.closed = false;
    openingsOf(config).clear();
    config.syncDerived(*owner);
    CHECK(TestType::derivedGroup(*owner) == group);
    CHECK_THAT(box().max().y, WithinAbs(1.4, over));
    CHECK_THAT(box().max().z, WithinAbs(5., 0.1));
    CHECK(box().max().x < 0.2f);
    CHECK(owner->children.size() == 2);
}

TEMPLATE_TEST_CASE("Guarding configs: a saved one loads with its meshes", "", SafetyFenceConfig, GuardRailConfig, FenceConfig) {

    SceneDocument authoring;
    auto owner = added<TestType>(authoring.scene());
    authoring.scene().add(owner);
    auto config = TestType::read(*owner).value();
    if constexpr (std::is_same_v<TestType, FenceConfig>) {
        config.restyle(Fence::Style::ChainLink);
        config.write(*owner);
        config.syncDerived(*owner);
    }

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
    Object3D* group = TestType::derivedGroup(*found);
    REQUIRE(group);
    CHECK(names(*group) == names(*TestType::derivedGroup(*owner)));

    std::size_t nets = 0;
    group->traverseType<LOD>([&](LOD& lod) {
        ++nets;
        CHECK(lod.getLevels().size() == 2);
    });
    CHECK((nets == 0) == std::is_same_v<TestType, GuardRailConfig>);
}
