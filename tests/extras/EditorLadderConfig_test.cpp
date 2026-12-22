// The ladder as document content: its config, its generated meshes, saving and loading. What it does at
// Play is EditorLadderPlay_test's.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/editor/LadderConfig.hpp"
#include "threepp/extras/editor/ObjectFactory.hpp"
#include "threepp/extras/editor/SceneDocument.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include <string>

using namespace threepp;
using namespace threepp::editor;
using Catch::Matchers::WithinAbs;
using Kind = industrial::Ladder::Kind;

TEST_CASE("LadderConfig: userData round trip preserves every field") {

    LadderConfig config;
    config.kind = Kind::Timber;
    config.height = 5.25f;
    config.width = 0.38f;
    config.pitch = 0.27f;
    config.lean = 11.f;
    config.standoff = 0.f;
    config.rails = false;
    config.cage = true;
    config.color = Color(0xf0b400);
    config.painted = true;
    config.seed = 99;
    config.colliders = false;
    config.friction = 0.35f;

    auto node = Group::create();
    REQUIRE_FALSE(LadderConfig::isLadder(*node));
    config.write(*node);
    REQUIRE(LadderConfig::isLadder(*node));
    CHECK(LadderConfig::read(*node) == config);
    LadderConfig::erase(*node);
    CHECK_FALSE(LadderConfig::isLadder(*node));

    for (const auto kind : {Kind::Steel, Kind::Aluminium, Kind::Timber}) {
        config.kind = kind;
        CHECK(LadderConfig::decode(config.encode()) == config);
    }

    // Unknown keys and unreadable values leave the defaults.
    const auto odd = LadderConfig::decode("height=3;bays=9;color=orange;kind=rope;width=wide");
    LadderConfig expected;
    expected.height = 3.f;
    CHECK(odd == expected);
}

TEST_CASE("LadderConfig: the defaults are the generator's, and a document cannot ask for too much") {

    const LadderConfig config;
    CHECK(config.build()->params() == industrial::Ladder::Params{});

    const auto wild = LadderConfig::decode("height=1e8;width=-4;pitch=0;lean=400;standoff=99;seed=-3").value().build();
    CHECK(wild->params().height == 40.f);
    CHECK(wild->rungs().size() < 1000);
}

TEST_CASE("LadderConfig: the generated group follows the config and stays the same node") {

    Scene scene;
    auto ladder = ObjectFactory::createLadder(scene);
    scene.add(ladder);
    CHECK(ladder->name == "Ladder");
    auto* group = LadderConfig::derivedGroup(*ladder);
    REQUIRE(group);
    REQUIRE_FALSE(group->children.empty());

    auto helper = Object3D::create();
    ladder->add(helper);
    CHECK(LadderConfig::ladderOf(*ladder) == ladder.get());
    CHECK(LadderConfig::ladderOf(*group->children.front()) == ladder.get());
    CHECK(LadderConfig::ladderOf(*helper) == nullptr);

    const auto high = [&] {
        scene.updateMatrixWorld(true);
        return Box3().setFromObject(*group).max().y;
    };
    const float railed = 3.6f + industrial::Ladder::railHeight;
    CHECK_THAT(high(), WithinAbs(railed, 0.05));

    auto config = LadderConfig::read(*ladder).value();
    config.kind = Kind::Aluminium;
    config.rails = false;
    config.height = 2.5f;
    config.syncDerived(*ladder);
    CHECK(LadderConfig::derivedGroup(*ladder) == group);
    CHECK_THAT(high(), WithinAbs(2.5, 0.05));
    CHECK(group->getObjectByName("rubber"));
    CHECK(ladder->children.size() == 2);
}

TEST_CASE("LadderConfig: a saved ladder loads with its meshes") {

    SceneDocument authoring;
    auto ladder = ObjectFactory::createLadder(authoring.scene());
    authoring.scene().add(ladder);
    auto config = LadderConfig::read(*ladder).value();
    config.kind = Kind::Timber;
    config.write(*ladder);
    config.syncDerived(*ladder);

    std::string error;
    const auto json = authoring.toJson(false, &error);
    REQUIRE(error.empty());

    SceneDocument loaded;
    REQUIRE(loaded.openJson(json, &error));
    const Object3D* found = nullptr;
    loaded.scene().traverse([&](Object3D& o) {
        if (LadderConfig::isLadder(o)) found = &o;
    });
    REQUIRE(found);
    CHECK(LadderConfig::read(*found) == config);
    const auto& before = LadderConfig::derivedGroup(*ladder)->children;
    REQUIRE(LadderConfig::derivedGroup(*found));
    const auto& after = LadderConfig::derivedGroup(*found)->children;
    REQUIRE(after.size() == before.size());
    for (std::size_t i = 0; i < before.size(); ++i) {
        const auto* b = dynamic_cast<const Mesh*>(after[i]);
        REQUIRE(b);
        CHECK(b->name == before[i]->name);
        CHECK(b->geometry()->getAttribute<float>("position")->count() == before[i]->geometry()->getAttribute<float>("position")->count());
    }
}
