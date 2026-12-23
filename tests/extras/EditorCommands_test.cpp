
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/editor/EditorCommands.hpp"
#include "threepp/extras/editor/GroupTransform.hpp"
#include "threepp/extras/editor/ObjectFactory.hpp"
#include "threepp/extras/editor/Selection.hpp"

#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/SplatCloud.hpp"
#include "threepp/scenes/Scene.hpp"

using namespace threepp;
using namespace threepp::editor;

namespace {

    std::shared_ptr<Object3D> named(const std::string& name) {

        auto object = Object3D::create();
        object->name = name;
        return object;
    }

    // Enough splats to be worth weighing (~6 MB at SH degree 0) and few enough
    // that a test builds several without noticing. The budget tests set their
    // limit from the measured weight rather than a hardcoded number, so the
    // count here is free to change.
    constexpr std::size_t kTestSplats = 50'000;

    std::shared_ptr<SplatCloud> splatScan(std::size_t splats) {

        SplatData data;
        data.resize(splats, 0);
        return SplatCloud::create(std::move(data));
    }

    std::string childNames(const Object3D& parent) {

        std::string out;
        for (const auto* child : parent.children) out += (out.empty() ? "" : " ") + child->name;
        return out;
    }

    Matrix4 worldOf(Object3D& object) {

        object.updateWorldMatrix(true, false);
        return *object.matrixWorld;
    }

    float furthest(const Matrix4& a, const Matrix4& b) {

        float most = 0;
        for (int i = 0; i < 16; ++i) most = std::max(most, std::abs(a.elements[i] - b.elements[i]));
        return most;
    }

}// namespace


TEST_CASE("CommandStack applies, undoes and redoes", "[editor]") {

    auto object = named("a");
    CommandStack stack;

    REQUIRE_FALSE(stack.canUndo());
    REQUIRE_FALSE(stack.canRedo());

    auto* raw = object.get();
    stack.execute(makeProperty<std::string>(
            *raw, "Rename", {}, [raw](const std::string& v) { raw->name = v; }, "a", "b"));

    CHECK(object->name == "b");
    CHECK(stack.canUndo());
    CHECK(stack.undoName() == "Rename");

    REQUIRE(stack.undo());
    CHECK(object->name == "a");
    CHECK(stack.canRedo());

    REQUIRE(stack.redo());
    CHECK(object->name == "b");
}

TEST_CASE("a new command clears the redo branch", "[editor]") {

    auto object = named("a");
    auto* raw = object.get();
    CommandStack stack;

    stack.execute(makeProperty<std::string>(
            *raw, "Rename", {}, [raw](const std::string& v) { raw->name = v; }, "a", "b"));
    REQUIRE(stack.undo());
    REQUIRE(stack.canRedo());

    stack.execute(makeProperty<std::string>(
            *raw, "Rename", {}, [raw](const std::string& v) { raw->name = v; }, "a", "c"));

    CHECK_FALSE(stack.canRedo());
    CHECK(object->name == "c");
}

TEST_CASE("a transaction coalesces a drag into one undo step", "[editor]") {

    auto object = named("dragged");
    const auto start = SetTransformCommand::read(*object);

    CommandStack stack;
    stack.beginTransaction();
    for (int i = 1; i <= 10; ++i) {
        auto after = start;
        after.position.set(static_cast<float>(i), 0, 0);
        stack.execute(std::make_unique<SetTransformCommand>(*object, SetTransformCommand::read(*object), after, "Move"));
    }
    stack.endTransaction();

    CHECK(object->position.x == 10.f);
    // Ten frames of dragging, one entry.
    CHECK(stack.undoCount() == 1);

    REQUIRE(stack.undo());
    CHECK(object->position.x == 0.f);
    CHECK_FALSE(stack.canUndo());
}

TEST_CASE("commands outside a transaction are not merged", "[editor]") {

    auto object = named("stepped");
    CommandStack stack;

    for (int i = 1; i <= 3; ++i) {
        auto after = SetTransformCommand::read(*object);
        after.position.set(static_cast<float>(i), 0, 0);
        stack.execute(std::make_unique<SetTransformCommand>(*object, SetTransformCommand::read(*object), after, "Move"));
    }

    CHECK(stack.undoCount() == 3);
    REQUIRE(stack.undo());
    CHECK(object->position.x == 2.f);
}

TEST_CASE("commands for different objects never merge", "[editor]") {

    auto first = named("first");
    auto second = named("second");

    CommandStack stack;
    stack.beginTransaction();

    auto afterFirst = SetTransformCommand::read(*first);
    afterFirst.position.x = 5.f;
    stack.execute(std::make_unique<SetTransformCommand>(*first, SetTransformCommand::read(*first), afterFirst, "Move"));

    auto afterSecond = SetTransformCommand::read(*second);
    afterSecond.position.y = 7.f;
    stack.execute(std::make_unique<SetTransformCommand>(*second, SetTransformCommand::read(*second), afterSecond, "Move"));

    stack.endTransaction();

    CHECK(stack.undoCount() == 2);
    CHECK(first->position.x == 5.f);
    CHECK(second->position.y == 7.f);
}

TEST_CASE("AddObjectCommand adds and removes", "[editor]") {

    auto scene = Scene::create();
    auto object = named("added");

    CommandStack stack;
    stack.execute(std::make_unique<AddObjectCommand>(*scene, object, "Add"));

    REQUIRE(scene->children.size() == 1);
    CHECK(scene->children[0] == object.get());

    REQUIRE(stack.undo());
    CHECK(scene->children.empty());
    // The command keeps the object alive so redo has something to add back.
    CHECK(object.use_count() >= 1);

    REQUIRE(stack.redo());
    REQUIRE(scene->children.size() == 1);
    CHECK(scene->children[0]->name == "added");
}

TEST_CASE("RemoveObjectCommand is valid before execution", "[editor]") {

    // The editor consults valid() BEFORE executing; it must mean "this object
    // can be removed", not "the removal already happened". Regression: it once
    // tested the ownership handle that only redo() populates, which vetoed
    // every delete in the app.
    auto scene = Scene::create();
    auto parented = named("parented");
    scene->add(parented);
    CHECK(RemoveObjectCommand(*parented, "Delete").valid());

    auto orphan = named("orphan");
    CHECK_FALSE(RemoveObjectCommand(*orphan, "Delete").valid());
}

TEST_CASE("RemoveObjectCommand restores parent and child index", "[editor]") {

    auto scene = Scene::create();
    auto a = named("a");
    auto b = named("b");
    auto c = named("c");
    scene->add(a);
    scene->add(b);
    scene->add(c);

    CommandStack stack;
    auto remove = std::make_unique<RemoveObjectCommand>(*b, "Delete");
    REQUIRE(remove->valid());
    stack.execute(std::move(remove));

    REQUIRE(scene->children.size() == 2);
    CHECK(scene->children[0]->name == "a");
    CHECK(scene->children[1]->name == "c");

    REQUIRE(stack.undo());

    REQUIRE(scene->children.size() == 3);
    CHECK(scene->children[0]->name == "a");
    // Back in the middle, not appended at the end.
    CHECK(scene->children[1]->name == "b");
    CHECK(scene->children[1] == b.get());
    CHECK(scene->children[2]->name == "c");
    CHECK(b->parent == scene.get());
}

TEST_CASE("removing a nested subtree keeps its children", "[editor]") {

    auto scene = Scene::create();
    auto group = Group::create();
    group->name = "group";
    auto child = named("child");
    group->add(child);
    scene->add(group);

    CommandStack stack;
    stack.execute(std::make_unique<RemoveObjectCommand>(*group, "Delete"));
    CHECK(scene->children.empty());

    REQUIRE(stack.undo());
    REQUIRE(scene->children.size() == 1);
    REQUIRE(scene->children[0]->children.size() == 1);
    CHECK(scene->children[0]->children[0]->name == "child");
}

TEST_CASE("ReparentCommand preserves the world transform", "[editor]") {

    auto scene = Scene::create();
    auto group = Group::create();
    group->name = "group";
    group->position.set(10, 0, 0);
    scene->add(group);

    auto object = named("object");
    object->position.set(1, 2, 3);
    scene->add(object);

    scene->updateMatrixWorld(true);

    CommandStack stack;
    auto command = std::make_unique<ReparentCommand>(*object, *group, "Reparent");
    REQUIRE(command->valid());
    stack.execute(std::move(command));

    CHECK(object->parent == group.get());
    // World position unchanged: local x is now 1 - 10.
    using Catch::Matchers::WithinAbs;
    CHECK_THAT(object->position.x, WithinAbs(-9.f, 1e-4));

    REQUIRE(stack.undo());
    CHECK(object->parent == scene.get());
    CHECK_THAT(object->position.x, WithinAbs(1.f, 1e-4));
    CHECK(scene->children.size() == 2);
}

TEST_CASE("reparenting under a descendant is rejected", "[editor]") {

    auto scene = Scene::create();
    auto group = Group::create();
    auto child = Group::create();
    group->add(child);
    scene->add(group);

    ReparentCommand command(*group, *child, "Reparent");
    CHECK_FALSE(command.valid());
}

TEST_CASE("insertChildAt keeps referenced children referenced", "[editor]") {

    auto scene = Scene::create();
    auto owned = named("owned");
    auto overlay = named("overlay");// attached by reference, like editor helpers

    scene->add(owned);
    scene->addRef(*overlay);

    auto inserted = named("inserted");
    insertChildAt(*scene, inserted, 0);

    REQUIRE(scene->children.size() == 3);
    CHECK(scene->children[0]->name == "inserted");
    CHECK(scene->children[1]->name == "owned");
    CHECK(scene->children[2]->name == "overlay");
    // The referenced child is still owned by us alone.
    CHECK(overlay.use_count() == 1);
}

// ---------------------------------------------------------------- byte budget
//
// The count cap says nothing about size, and the editor's heavyweight is the
// Gaussian-splat scan: one deleted 6M-splat cloud held for undo is 1.8 GB of
// host memory. These pin the budget that bounds it — and, just as much, the two
// places it deliberately refuses to bite.

TEST_CASE("retainedSubtreeBytes weighs splat clouds and nothing else", "[editor]") {

    auto plain = Group::create();
    plain->add(named("child"));
    CHECK(retainedSubtreeBytes(*plain) == 0);

    auto scan = splatScan(kTestSplats);
    const auto weight = retainedSubtreeBytes(*scan);

    // The splat arrays plus the one per-instance attribute a cloud keeps live:
    // the sorted draw order, 4 bytes a splat, which cannot be lazy because the
    // renderer binds it before onBeforeRender runs. No GL copy in the total:
    // nothing has rendered this cloud (that is what makes a Vulkan-only scan
    // cheaper to hold than a drawn one).
    const auto floorBytes = scan->data().byteSize() + scan->splatCount() * sizeof(float);
    CHECK(weight >= floorBytes);
    CHECK(weight < 2 * floorBytes);
    CHECK_FALSE(scan->glResourcesBuilt());

    // This floor used to include 16 floats a splat of identity instanceMatrix,
    // back when SplatCloud derived from InstancedMesh. Everything above the
    // floor now is counting-sort scratch, and asserting it stays SMALLER than
    // those matrices would have been is what stops the rebase reverting by
    // accident — a SplatCloud that goes back to InstancedMesh fails here.
    CHECK(weight - floorBytes < scan->splatCount() * 16 * sizeof(float));

    // Found through a subtree, not just at the root.
    auto wrapper = Group::create();
    wrapper->add(scan);
    CHECK(retainedSubtreeBytes(*wrapper) == weight);
}

TEST_CASE("the budget charges the history only for detached subtrees", "[editor]") {

    auto scene = Scene::create();
    auto scan = splatScan(kTestSplats);
    const auto weight = retainedSubtreeBytes(*scan);
    REQUIRE(weight > 0);

    CommandStack stack;
    stack.execute(std::make_unique<AddObjectCommand>(*scene, scan, "Import"));

    // In the scene: co-owned, so the history is not what keeps it alive.
    CHECK(stack.retainedBytes() == 0);

    REQUIRE(stack.undo());
    CHECK(stack.retainedBytes() == weight);

    REQUIRE(stack.redo());
    CHECK(stack.retainedBytes() == 0);
}

TEST_CASE("one subtree held by two commands is counted once", "[editor]") {

    auto scene = Scene::create();
    auto scan = splatScan(kTestSplats);
    const auto weight = retainedSubtreeBytes(*scan);

    CommandStack stack;
    stack.execute(std::make_unique<AddObjectCommand>(*scene, scan, "Import"));
    stack.execute(std::make_unique<RemoveObjectCommand>(*scan, "Delete"));

    // Both commands hold the same detached cloud now. Summing per command would
    // report double the memory that dropping either would free.
    CHECK(stack.retainedBytes() == weight);
}

TEST_CASE("the byte budget evicts the oldest deletion that no longer fits", "[editor]") {

    auto scene = Scene::create();
    auto first = splatScan(kTestSplats);
    auto second = splatScan(kTestSplats);
    scene->add(first);
    scene->add(second);

    const auto weight = retainedSubtreeBytes(*first);
    CommandStack stack(CommandStack::defaultLimit, weight + weight / 2);

    std::vector<std::string> prunedNames;
    std::size_t prunedBytes = 0;
    stack.onPrune([&](const std::vector<std::string>& dropped, std::size_t bytes) {
        prunedNames.insert(prunedNames.end(), dropped.begin(), dropped.end());
        prunedBytes += bytes;
    });

    stack.execute(std::make_unique<RemoveObjectCommand>(*first, "Delete First"));
    REQUIRE(stack.retainedBytes() == weight);
    REQUIRE(prunedNames.empty());

    stack.execute(std::make_unique<RemoveObjectCommand>(*second, "Delete Second"));

    CHECK(stack.undoCount() == 1);
    CHECK(stack.undoName() == "Delete Second");
    CHECK(stack.retainedBytes() == weight);
    // Named, not counted: the user has to be told which undo left.
    CHECK(prunedNames == std::vector<std::string>{"Delete First"});
    CHECK(prunedBytes == weight);
    // Really let go: this test's own pointer is the last owner of the first scan.
    CHECK(first.use_count() == 1);
}

TEST_CASE("the newest undo entry survives a budget it cannot fit", "[editor]") {

    auto scene = Scene::create();
    auto scan = splatScan(kTestSplats);
    scene->add(scan);

    CommandStack stack(CommandStack::defaultLimit, 1);
    stack.execute(std::make_unique<RemoveObjectCommand>(*scan, "Delete"));

    // Over budget by design: a deletion the budget cannot hold is still a
    // deletion the user must be able to take back.
    CHECK(stack.undoCount() == 1);
    CHECK(stack.retainedBytes() == retainedSubtreeBytes(*scan));

    REQUIRE(stack.undo());
    CHECK(scan->parent == scene.get());
    CHECK(stack.retainedBytes() == 0);
}

TEST_CASE("a held deletion survives unrelated edits pushed after it", "[editor]") {

    // Protecting only the NEWEST entry would keep this promise for exactly one
    // push: move a box after deleting a scan the budget cannot hold, and the
    // deletion becomes the second-newest entry and therefore droppable — the undo
    // would vanish while the user was looking somewhere else. What is protected is
    // the newest entry still HOLDING something, and everything newer than it.
    auto scene = Scene::create();
    auto scan = splatScan(kTestSplats);
    auto box = named("box");
    scene->add(scan);
    scene->add(box);
    auto* raw = box.get();

    CommandStack stack(CommandStack::defaultLimit, 1);
    stack.execute(std::make_unique<RemoveObjectCommand>(*scan, "Delete Scan"));
    REQUIRE(stack.undoCount() == 1);

    for (int i = 0; i < 5; ++i) {
        stack.execute(makeProperty<std::string>(
                *raw, "Rename", {}, [raw](const std::string& v) { raw->name = v; }, "box", "renamed"));
    }

    CHECK(stack.undoCount() == 6);
    CHECK(stack.retainedBytes() > stack.byteLimit());// exceeded, not truncated

    // And the deletion is genuinely still there to undo.
    for (int i = 0; i < 5; ++i) REQUIRE(stack.undo());
    CHECK(stack.undoName() == "Delete Scan");
    REQUIRE(stack.undo());
    CHECK(scan->parent == scene.get());
}

TEST_CASE("the count cap reports a dropped entry that was holding memory", "[editor]") {

    // The byte budget is not the only thing that can drop a held scan — a session
    // long enough to hit the 200-command cap does it too, and owes the same
    // notice rather than silently losing a multi-gigabyte undo.
    auto scene = Scene::create();
    auto scan = splatScan(kTestSplats);
    scene->add(scan);
    auto box = named("box");
    scene->add(box);
    auto* raw = box.get();

    CommandStack stack(/*limit*/ 2);
    std::vector<std::string> prunedNames;
    std::size_t prunedBytes = 0;
    stack.onPrune([&](const std::vector<std::string>& dropped, std::size_t bytes) {
        prunedNames.insert(prunedNames.end(), dropped.begin(), dropped.end());
        prunedBytes += bytes;
    });

    stack.execute(std::make_unique<RemoveObjectCommand>(*scan, "Delete Scan"));
    const auto weight = stack.retainedBytes();
    REQUIRE(weight > 0);

    // Two more edits: the cap is 2, so the deletion falls off the bottom.
    for (int i = 0; i < 2; ++i) {
        stack.execute(makeProperty<std::string>(
                *raw, "Rename", {}, [raw](const std::string& v) { raw->name = v; }, "box", "renamed"));
    }

    CHECK(stack.undoCount() == 2);
    CHECK(prunedNames == std::vector<std::string>{"Delete Scan"});
    CHECK(prunedBytes == weight);
    CHECK(stack.retainedBytes() == 0);
    CHECK(scan.use_count() == 1);
}

TEST_CASE("the redo branch is relieved before the undo history", "[editor]") {

    auto scene = Scene::create();
    auto kept = splatScan(kTestSplats);
    auto added = splatScan(kTestSplats);
    scene->add(kept);

    const auto weight = retainedSubtreeBytes(*kept);
    CommandStack stack(CommandStack::defaultLimit, weight + weight / 2);

    // An applied deletion below, an undone import above: the one arrangement
    // where both stacks hold a detached scan at the same time.
    stack.execute(std::make_unique<RemoveObjectCommand>(*kept, "Delete Kept"));
    stack.execute(std::make_unique<AddObjectCommand>(*scene, added, "Import"));
    REQUIRE(stack.undoCount() == 2);

    REQUIRE(stack.undo());

    // Two scans do not fit. The speculative future pays, not the history.
    CHECK(stack.undoCount() == 1);
    CHECK(stack.undoName() == "Delete Kept");
    CHECK_FALSE(stack.canRedo());
    CHECK(stack.retainedBytes() == weight);
    CHECK(added.use_count() == 1);
}

TEST_CASE("lowering the byte limit prunes on the spot", "[editor]") {

    auto scene = Scene::create();
    auto first = splatScan(kTestSplats);
    auto second = splatScan(kTestSplats);
    scene->add(first);
    scene->add(second);

    CommandStack stack;
    stack.execute(std::make_unique<RemoveObjectCommand>(*first, "Delete First"));
    stack.execute(std::make_unique<RemoveObjectCommand>(*second, "Delete Second"));
    REQUIRE(stack.undoCount() == 2);

    const auto weight = retainedSubtreeBytes(*second);
    stack.setByteLimit(weight + weight / 2);

    CHECK(stack.undoCount() == 1);
    CHECK(first.use_count() == 1);
}

TEST_CASE("the bytes a command owns count against the budget", "[editor]") {

    // A command holding copies the scene no longer has (a terrain edit keeps
    // both generations of its heights and albedo) is charged for them.
    struct OwnedCopy: Command {
        explicit OwnedCopy(std::size_t bytes): bytes(bytes) {}
        void redo() override {}
        void undo() override {}
        [[nodiscard]] std::string name() const override { return "Copy " + std::to_string(bytes); }
        bool mergeWith(const Command&) override { return false; }
        [[nodiscard]] std::size_t ownedBytes() const override { return bytes; }
        std::size_t bytes;
    };

    CommandStack stack(CommandStack::defaultLimit, 250);
    std::vector<std::string> prunedNames;
    std::size_t prunedBytes = 0;
    stack.onPrune([&](const std::vector<std::string>& dropped, std::size_t bytes) {
        prunedNames.insert(prunedNames.end(), dropped.begin(), dropped.end());
        prunedBytes += bytes;
    });

    stack.execute(std::make_unique<OwnedCopy>(100));
    stack.execute(std::make_unique<OwnedCopy>(101));
    CHECK(stack.retainedBytes() == 201);

    stack.execute(std::make_unique<OwnedCopy>(102));
    CHECK(prunedNames == std::vector<std::string>{"Copy 100"});
    CHECK(prunedBytes == 100);
    CHECK(stack.undoCount() == 2);
    CHECK(stack.retainedBytes() == 203);
}

TEST_CASE("an ordinary editing session retains nothing", "[editor]") {

    auto scene = Scene::create();
    auto object = named("a");
    scene->add(object);
    auto* raw = object.get();

    CommandStack stack;
    for (int i = 0; i < 50; ++i) {
        stack.execute(makeProperty<std::string>(
                *raw, "Rename", {}, [raw](const std::string& v) { raw->name = v; }, "a", "b"));
    }

    CHECK(stack.retainedBytes() == 0);
    CHECK(stack.undoCount() == 50);
}

TEST_CASE("Selection notifies only on change", "[editor]") {

    auto a = named("a");
    auto b = named("b");

    Selection selection;
    int notifications = 0;
    selection.onChange([&](Object3D*) { ++notifications; });

    selection.set(a.get());
    selection.set(a.get());
    CHECK(notifications == 1);
    CHECK(selection.uuid() == a->uuid);

    selection.set(b.get());
    CHECK(notifications == 2);

    selection.clear();
    CHECK(notifications == 3);
    CHECK(selection.empty());
    CHECK(selection.uuid().empty());
}

TEST_CASE("Selection holds several, the last one in front", "[editor]") {

    auto a = named("a");
    auto b = named("b");
    auto c = named("c");

    Selection selection;
    std::vector<Object3D*> told;
    selection.onChange([&](Object3D* primary) { told.push_back(primary); });

    selection.setAll({a.get(), b.get()});
    CHECK(selection.get() == b.get());
    CHECK(selection.uuid() == b->uuid);
    CHECK(selection.uuids() == std::vector{a->uuid, b->uuid});
    CHECK(selection.contains(a.get()));
    CHECK_FALSE(selection.contains(c.get()));

    // The same again is no change. Another order is: another one is in front.
    selection.setAll({a.get(), b.get()});
    CHECK(told.size() == 1);
    selection.setAll({b.get(), a.get()});
    CHECK(told == std::vector<Object3D*>{b.get(), a.get()});

    // Of one that is there twice the last place counts, and nullptr is nothing.
    selection.setAll({a.get(), nullptr, c.get(), a.get()});
    CHECK(selection.all() == std::vector<Object3D*>{c.get(), a.get()});

    selection.set(c.get());
    CHECK(selection.size() == 1);
    CHECK(selection.get() == c.get());

    selection.set(nullptr);
    CHECK(selection.empty());
    CHECK(selection.get() == nullptr);
    CHECK(selection.uuids().empty());
}

TEST_CASE("an edit of a selection is of what is not inside another of it", "[editor]") {

    auto scene = Scene::create();
    auto group = named("group");
    auto inside = named("inside");
    auto deeper = named("deeper");
    auto beside = named("beside");
    auto elsewhere = named("elsewhere");
    inside->add(deeper);
    group->add(inside);
    scene->add(group);
    scene->add(beside);

    // In the order of the scene, whatever they were chosen in.
    CHECK(topLevel(*scene, {beside.get(), deeper.get(), group.get()}) ==
          std::vector<Object3D*>{group.get(), beside.get()});
    CHECK(topLevel(*scene, {deeper.get(), beside.get()}) ==
          std::vector<Object3D*>{deeper.get(), beside.get()});
    CHECK(topLevel(*scene, {elsewhere.get()}).empty());
    CHECK(topLevel(*scene, {}).empty());
}

TEST_CASE("several commands are one step", "[editor]") {

    auto scene = Scene::create();
    for (const auto* name : {"a", "b", "c", "d"}) scene->add(named(name));
    const auto at = [&](const std::string& name) { return scene->getObjectByName(name); };

    CommandStack stack;

    SECTION("siblings deleted together come back in their places") {
        std::vector<std::unique_ptr<Command>> parts;
        for (const auto* name : {"b", "a", "d"}) parts.push_back(std::make_unique<RemoveObjectCommand>(*at(name)));
        stack.execute(combine(std::move(parts), "Delete 3 Objects"));
        CHECK(childNames(*scene) == "c");
        CHECK(stack.undoCount() == 1);
        CHECK(stack.undoName() == "Delete 3 Objects");

        for (int i = 0; i < 2; ++i) {
            REQUIRE(stack.undo());
            CHECK(childNames(*scene) == "a b c d");
            REQUIRE(stack.redo());
            CHECK(childNames(*scene) == "c");
        }
    }

    SECTION("and so do siblings moved to another parent together") {
        auto group = named("group");
        scene->add(group);
        std::vector<std::unique_ptr<Command>> parts;
        for (const auto* name : {"b", "c"}) parts.push_back(std::make_unique<ReparentCommand>(*at(name), *group));
        stack.execute(combine(std::move(parts), "Reparent 2 Objects"));
        CHECK(childNames(*scene) == "a d group");
        CHECK(childNames(*group) == "b c");

        for (int i = 0; i < 2; ++i) {
            REQUIRE(stack.undo());
            CHECK(childNames(*scene) == "a b c d group");
            REQUIRE(stack.redo());
            CHECK(childNames(*group) == "b c");
        }
    }

    SECTION("one alone stays what it is, and none is nothing") {
        std::vector<std::unique_ptr<Command>> one;
        one.push_back(std::make_unique<RemoveObjectCommand>(*at("a"), "Delete a"));
        stack.execute(combine(std::move(one), "Delete 1 Objects"));
        CHECK(stack.undoName() == "Delete a");
        CHECK(combine({}, "Nothing") == nullptr);
    }

    SECTION("it follows its targets into another scene, or goes as a whole") {
        std::vector<std::unique_ptr<Command>> moves;
        for (const auto* name : {"a", "b"}) {
            auto& object = *at(name);
            auto after = SetTransformCommand::read(object);
            after.position.x = 5;
            moves.push_back(std::make_unique<SetTransformCommand>(object, SetTransformCommand::read(object), after));
        }
        stack.execute(combine(std::move(moves), "Move 2 Objects"));

        auto copy = Scene::create();
        for (const auto* name : {"a", "b"}) {
            auto twin = named(name);
            twin->uuid = at(name)->uuid;
            twin->position.x = 5;
            copy->add(twin);
        }
        stack.rebind(*copy);
        REQUIRE(stack.undoCount() == 1);
        REQUIRE(stack.undo());
        CHECK(copy->getObjectByName("a")->position.x == 0.f);
        CHECK(copy->getObjectByName("b")->position.x == 0.f);

        copy->getObjectByName("b")->uuid = "another";
        stack.rebind(*copy);
        CHECK(stack.redoCount() == 0);
    }

    SECTION("what its parts keep alive counts") {
        auto cloud = splatScan(kTestSplats);
        const auto weight = retainedSubtreeBytes(*cloud);
        scene->add(cloud);
        std::vector<std::unique_ptr<Command>> parts;
        parts.push_back(std::make_unique<RemoveObjectCommand>(*cloud));
        parts.push_back(std::make_unique<RemoveObjectCommand>(*at("a")));
        stack.execute(combine(std::move(parts), "Delete 2 Objects"));
        CHECK(weight > 0);
        CHECK(stack.retainedBytes() == weight);
    }
}

TEST_CASE("objects follow the one a gizmo moves", "[editor]") {

    using Catch::Matchers::WithinAbs;

    auto scene = Scene::create();
    auto pivot = named("pivot");
    auto other = named("other");
    pivot->position.set(1, 0, 0);
    other->position.set(3, 0.1f, 0);
    scene->add(pivot);
    scene->add(other);
    const auto before = SetTransformCommand::read(*other);

    CommandStack stack;
    GroupTransform group;
    group.begin(*pivot, {other.get(), pivot.get()});
    REQUIRE(group.active());

    SECTION("a move") {
        pivot->position.set(1, 2, 0);
        group.follow();
        CHECK(other->position.y == 2.1f);
        CHECK(other->position.x == 3.f);

        auto step = group.end("Move 2 Objects");
        REQUIRE(step);
        CHECK_FALSE(group.active());
        stack.push(std::move(step));
        CHECK(stack.undoCount() == 1);
        REQUIRE(stack.undo());
        CHECK(pivot->position.y == 0.f);
        CHECK(other->position.y == before.position.y);
        REQUIRE(stack.redo());
        CHECK(other->position.y == 2.1f);
    }

    SECTION("a rotation is about the pivot's origin") {
        pivot->quaternion.setFromAxisAngle({0, 1, 0}, math::PI / 2);
        group.follow();
        CHECK_THAT(other->position.x, WithinAbs(1, 1e-5));
        CHECK_THAT(other->position.z, WithinAbs(-2, 1e-5));
        CHECK_THAT(other->quaternion.angleTo(pivot->quaternion), WithinAbs(0, 1e-3));
    }

    SECTION("a scaling takes the distances with it") {
        pivot->scale.set(2, 2, 2);
        group.follow();
        CHECK_THAT(other->position.x, WithinAbs(5, 1e-5));
        CHECK_THAT(other->scale.y, WithinAbs(2, 1e-5));
    }

    SECTION("nothing adds up over a long drag, and back is back") {
        for (int i = 0; i < 1000; ++i) {
            pivot->quaternion.setFromAxisAngle({0, 1, 0}, static_cast<float>(i) * 0.01f);
            pivot->position.x = static_cast<float>(i) * 0.1f;
            group.follow();
        }
        pivot->position.set(1, 0, 0);
        pivot->quaternion.identity();
        group.follow();
        CHECK(other->position.x == before.position.x);
        CHECK(other->position.y == before.position.y);
        CHECK(other->quaternion.w == 1.f);
        // And so it is no step.
        CHECK(group.end("Move") == nullptr);
    }
}

TEST_CASE("objects with other parents follow in the world", "[editor]") {

    auto scene = Scene::create();
    const auto parented = [&](const Vector3& position, const Vector3& axis, float angle, const Vector3& scale) {
        auto parent = named("parent");
        parent->position.copy(position);
        parent->quaternion.setFromAxisAngle(Vector3(axis).normalize(), angle);
        parent->scale.copy(scale);
        auto object = named("object");
        object->position.set(0.5f, -1, 2);
        object->quaternion.setFromAxisAngle(Vector3(1, 2, 3).normalize(), 0.7f);
        object->scale.set(1, 2, 0.5f);
        parent->add(object);
        scene->add(parent);
        return object;
    };

    auto pivot = parented({1, 2, 3}, {0, 1, 1}, 0.8f, {2, 2, 2});
    auto loose = named("loose");
    loose->position.set(-4, 1, 0);
    scene->add(loose);
    const std::vector<std::shared_ptr<Object3D>> others{
            loose,
            parented({-2, 0, 1}, {1, 0, 1}, -1.3f, {0.5f, 0.5f, 0.5f}),
            parented({0, 5, 0}, {1, 1, 0}, 2.1f, {-1, 1, 1}),// a mirrored one
    };

    std::vector<Object3D*> all{pivot.get()};
    std::vector<Matrix4> before;
    for (const auto& other : others) {
        all.push_back(other.get());
        before.push_back(worldOf(*other));
    }
    const auto pivotBefore = worldOf(*pivot);

    GroupTransform group;
    group.begin(*pivot, all);

    pivot->position.set(3, 0, -1);
    pivot->quaternion.premultiply(Quaternion().setFromAxisAngle(Vector3(1, 0.3f, 0).normalize(), 1.1f));
    SECTION("moved and turned") {}
    SECTION("and scaled evenly") { pivot->scale.multiplyScalar(1.5f); }
    group.follow();

    // What has happened to the pivot in the world has happened to all of them.
    Matrix4 change, unbefore;
    unbefore.copy(pivotBefore).invert();
    change.multiplyMatrices(worldOf(*pivot), unbefore);
    for (std::size_t i = 0; i < others.size(); ++i) {
        Matrix4 expected;
        expected.multiplyMatrices(change, before[i]);
        CHECK(furthest(worldOf(*others[i]), expected) < 1e-4f);
    }
}

TEST_CASE("ObjectFactory names are unique within the scene", "[editor]") {

    auto scene = Scene::create();

    auto first = ObjectFactory::createPrimitive(Primitive::Box, *scene);
    CHECK(first->name == "Box");
    scene->add(first);

    auto second = ObjectFactory::createPrimitive(Primitive::Box, *scene);
    CHECK(second->name == "Box 2");
    scene->add(second);

    auto third = ObjectFactory::createPrimitive(Primitive::Box, *scene);
    CHECK(third->name == "Box 3");

    // A different type starts its own sequence.
    auto sphere = ObjectFactory::createPrimitive(Primitive::Sphere, *scene);
    CHECK(sphere->name == "Sphere");

    auto light = ObjectFactory::createLight(LightKind::Point, *scene);
    CHECK(light->name == "Point Light");

    auto group = ObjectFactory::createGroup(*scene);
    CHECK(group->name == "Group");
}

TEST_CASE("ObjectFactory primitives are usable meshes", "[editor]") {

    auto scene = Scene::create();

    for (const auto type : ObjectFactory::primitives) {
        auto mesh = ObjectFactory::createPrimitive(type, *scene);
        REQUIRE(mesh);
        REQUIRE(mesh->geometry());
        CHECK(mesh->material());
        CHECK(mesh->geometry()->getAttribute<float>("position") != nullptr);
    }
}

TEST_CASE("undo passes over what was destroyed outside the history", "[editor]") {

    // As a generator does with its parts when its settings change.
    Scene scene;
    auto kept = named("kept");
    auto part = named("part");
    auto child = named("child");
    auto material = MeshStandardMaterial::create();
    scene.add(kept);
    scene.add(part);
    part->add(child);

    const auto was = SetTransformCommand::read(*kept);
    auto moved = was;
    moved.position.x = 3.f;

    int calls = 0;
    const auto count = [&calls](const int&) { ++calls; };

    CommandStack stack;
    stack.execute(std::make_unique<SetTransformCommand>(*kept, was, moved, "Move kept"));
    stack.execute(std::make_unique<SetTransformCommand>(*part, was, moved, "Move part"));
    stack.execute(makeProperty<int>(*part, "Edit part", {}, count, 0, 1));
    stack.execute(makeProperty<int>(material, "Edit material", {}, count, 0, 1));
    stack.execute(std::make_unique<SetMaterialMapCommand>(
            material, "map", [&calls](const std::shared_ptr<Texture>&) { ++calls; }, nullptr, nullptr));
    stack.execute(std::make_unique<AddObjectCommand>(*part, named("added"), "Add to part"));
    stack.execute(std::make_unique<RemoveObjectCommand>(*child, "Delete from part"));
    CHECK(stack.undoName() == "Delete from part");
    const int before = calls;

    scene.remove(*part);
    part.reset();
    material.reset();

    CHECK(stack.undoName() == "Move kept");
    CHECK(stack.undo());
    CHECK(kept->position.x == 0.f);
    CHECK(calls == before);
    CHECK_FALSE(stack.canUndo());
    CHECK_FALSE(stack.undo());
    CHECK(stack.redo());
    CHECK(kept->position.x == 3.f);
}

TEST_CASE("a step on several objects is undone for those that are left", "[editor]") {

    Scene scene;
    auto kept = named("kept");
    auto part = named("part");
    scene.add(kept);
    scene.add(part);

    const auto was = SetTransformCommand::read(*kept);
    auto moved = was;
    moved.position.x = 3.f;

    std::vector<std::unique_ptr<Command>> parts;
    parts.push_back(std::make_unique<SetTransformCommand>(*kept, was, moved));
    parts.push_back(std::make_unique<SetTransformCommand>(*part, was, moved));
    CommandStack stack;
    stack.execute(combine(std::move(parts), "Move 2 Objects"));

    scene.remove(*part);
    part.reset();
    CHECK(stack.undo());
    CHECK(kept->position.x == 0.f);

    scene.remove(*kept);
    kept.reset();
    CHECK_FALSE(stack.canRedo());
}

TEST_CASE("an object comes back from a parent that was destroyed", "[editor]") {

    Scene scene;
    auto part = named("part");
    scene.add(part);
    Object3D* object = nullptr;
    {
        auto owned = named("object");
        object = owned.get();
        scene.add(owned);
    }

    CommandStack stack;
    stack.execute(std::make_unique<ReparentCommand>(*object, *part));
    REQUIRE(object->parent == part.get());

    scene.remove(*part);
    part.reset();
    REQUIRE(stack.undo());
    CHECK(object->parent == &scene);
    CHECK(childNames(scene) == "object");
    CHECK_FALSE(object->weak_from_this().expired());
    // And there is nowhere to move it to again.
    CHECK_FALSE(stack.canRedo());
}
