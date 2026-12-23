
#include "../EditorApp.hpp"

#include "threepp/extras/imgui/ImguiContext.hpp"

#include "threepp/cameras/Camera.hpp"
#include "threepp/lights/Light.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/ui/FontFace.hpp"
#include "threepp/ui/ui.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace threepp;
using namespace threepp::editor;

namespace {

    // The hierarchy indents by less than a tree usually does, because it is the
    // one panel whose nesting has no bound: a robot import is a dozen levels of
    // joint/link before the first mesh, and a wider step has pushed the name
    // column off the panel by level seven.
    constexpr float kIndent = 10.f;

    // A hint in front of the name, enough to tell a light from a mesh from a
    // group while scanning.
    std::shared_ptr<ui::Svg> kindIcon(const Object3D& object) {

        const auto icon = [](const char* color, const char* shape) {
            return ui::Svg::parse(std::string(R"(<svg viewBox="0 0 14 14" fill="none" stroke=")") + color +
                                  R"(" stroke-width="1.2" stroke-linejoin="round" stroke-linecap="round">)" + shape + "</svg>");
        };
        static const auto light = icon("#e3b341", R"(<circle cx="7" cy="7" r="2.6"/><path d="M7 1v1.4M7 11.6V13M1 7h1.4M11.6 7H13M2.8 2.8l1 1M10.2 10.2l1 1M2.8 11.2l1-1M10.2 3.8l1-1"/>)");
        static const auto camera = icon("#8fb8de", R"(<path d="M1 4h7.5v6H1zM8.5 6.5L13 4.5v5l-4.5-2z"/>)");
        static const auto mesh = icon("currentColor", R"(<path d="M7 1l5.5 3v6L7 13 1.5 10V4zM1.5 4L7 7l5.5-3M7 7v6"/>)");
        static const auto group = icon("currentColor", R"(<path d="M1 3.5h4l1.5 1.5H13v7H1z"/>)");
        static const auto other = icon("currentColor", R"(<circle cx="7" cy="7" r="1.4"/>)");
        if (object.is<Light>()) return light;
        if (object.is<Camera>()) return camera;
        if (object.is<Mesh>()) return mesh;
        return object.children.empty() ? other : group;
    }

    std::string displayName(const Object3D& object) {

        return object.name.empty() ? "(" + object.type() + ")" : object.name;
    }

}// namespace

void EditorApp::buildHierarchy() {

    using Id = ui::Tree::Id;
    using Type = ui::InputEvent::Type;

    hierarchyPanel_ = &native_->add<ui::Panel>("Hierarchy");
    hierarchyPanel_->setId("hierarchy");
    // The editor's layout puts it where it goes: it is not a window of its own.
    hierarchyPanel_->setMovable(false).setCollapsible(false);
    hierarchyTree_ = &hierarchyPanel_->body().add<ui::Tree>();
    auto& tree = *hierarchyTree_;
    tree.setIndent(kIndent);
    tree.setRowHeight(20.f);
    tree.setOpenLevels(1000);
    tree.setMultiple(true);

    // An id is the object's address. Between two frames an object may go, so what
    // an event says is looked up in the scene before it is believed.
    const auto objectOf = [this](Id id) -> Object3D* {
        Object3D* found = nullptr;
        document_.scene().traverse([&](Object3D& o) {
            if (ui::Tree::idOf(&o) == id) found = &o;
        });
        return found;
    };

    tree.setChildren([this](Id id) {
        // The scene is the one row on the outside: the drop target for "move to
        // top level" and the anchor for Add.
        if (id == 0) return std::vector{ui::Tree::idOf(&document_.scene())};
        std::vector<Id> ids;
        for (const auto* child : reinterpret_cast<const Object3D*>(static_cast<std::uintptr_t>(id))->children) {
            if (child && !document_.isEditorOnly(*child)) ids.push_back(ui::Tree::idOf(child));
        }
        return ids;
    });
    tree.setRow([this](Id id, ui::Tree::Row& row) {
        const auto& object = *reinterpret_cast<const Object3D*>(static_cast<std::uintptr_t>(id));
        if (&object == &document_.scene()) {
            row.text = object.name.empty() ? "Scene" : object.name;
            return;
        }
        row.text = displayName(object);
        row.icon = kindIcon(object);
        if (!object.visible) row.className = "hidden";

        // A deep tree indents past any width the panel can have. A name that is
        // cut off there is shown whole when the pointer rests on it.
        int depth = 0;
        for (const auto* up = object.parent; up; up = up->parent) ++depth;
        constexpr float kAround = 60.f;// the arrow, the icon and the space about them
        const float room = hierarchyPx() * toNative() - kAround - kIndent * static_cast<float>(depth);
        if (ui::FontFace::defaultRegular()->width(row.text, 13.f) > room) row.tooltip = row.text;
    });

    tree.onSelection([this](const std::vector<Id>& ids) {
        std::unordered_map<Id, Object3D*> found;
        for (const Id id : ids) found.emplace(id, nullptr);
        document_.scene().traverse([&](Object3D& o) {
            if (const auto it = found.find(ui::Tree::idOf(&o)); it != found.end()) it->second = &o;
        });
        std::vector<Object3D*> objects;
        for (const Id id : ids) objects.push_back(found[id]);
        selectObjects(std::move(objects));
    });
    tree.on(Type::PointerDown, [this, &tree](ui::InputEvent& event) {
        // Empty space below the tree deselects — the same gesture as clicking
        // empty space in the viewport. Not with a key that adds to the selection.
        constexpr int kAdds = ui::InputEvent::Shift | ui::InputEvent::Control | ui::InputEvent::Super;
        if (event.button == 0 && !(event.mods & kAdds) && tree.underPointer() == 0) selectObject(nullptr);
    });
    tree.on(Type::PointerUp, [this, &tree, objectOf](ui::InputEvent& event) {
        if (event.button != 1) return;
        // Of the scene itself there is only what can be added to it.
        auto* object = objectOf(tree.underPointer());
        openObjectMenu(object == &document_.scene() ? nullptr : object, native_->pointer());
    });

    // Play runs on a copy of the scene Stop discards, so the tree is a viewer
    // then, not an editor: selection and expansion stay, everything that changes
    // the graph is refused. EditorApp::rejectWhilePlaying() is the actual gate.
    tree.onActivate([this, objectOf](Id id) {
        auto* object = objectOf(id);
        if (object && object != &document_.scene() && !isPlaying()) renaming_ = object;
    });
    tree.onRename([this, objectOf](Id id, const std::string& after) {
        auto* target = objectOf(id);
        if (!target || isPlaying() || target->name == after) return;
        commands_.execute(makeProperty<std::string>(
                *target, "Rename", {}, [target](const std::string& value) { target->name = value; }, target->name, after));
        document_.setDirty(true);
    });
    tree.setMovable(
            [this, objectOf](Id what, Id onto) {
                auto* dragged = objectOf(what);
                auto* target = objectOf(onto);
                if (dragged && target) deferred_ = [this, dragged, target] { reparent(*dragged, *target); };
            },
            [this](Id what, Id onto) { return onto && what != ui::Tree::idOf(&document_.scene()) && !isPlaying(); }, "object");
}

void EditorApp::updateHierarchy() {

    const float height = static_cast<float>(canvas_.size().height()) - menuHeight_ - statusHeight_ - bottomBandPx();
    placeNative(*hierarchyPanel_, 0.f, menuHeight_, hierarchyPx(), std::max(height, 40.f * contentScale_));

    auto& tree = *hierarchyTree_;
    std::vector<ui::Tree::Id> selected;
    selected.reserve(selection_.size());
    for (const auto* object : selection_.all()) selected.push_back(ui::Tree::idOf(object));
    tree.setSelection(selected);
    if (auto* object = std::exchange(scrollTo_, nullptr)) tree.reveal(ui::Tree::idOf(object));
    if (auto* object = std::exchange(renaming_, nullptr); object && !isPlaying()) tree.rename(ui::Tree::idOf(object));

    // What is played is steered with the arrows, which would walk the tree.
    tree.setFocusable(!isPlaying());
    if (isPlaying() && native_->focused()) native_->focus(nullptr);
}

void EditorApp::drawHierarchy() {

    // updateHierarchy() has placed the panel already, in the same place.
    const auto* viewport = ImGui::GetMainViewport();
    const float width = hierarchyPx();
    const float top = menuHeight_;
    const float height = std::max(viewport->Size.y - top - statusHeight_ - bottomBandPx(), 40.f * contentScale_);
    hostNative("Hierarchy", 0.f, top, width, height);

    drawSplitter("##hierarchySplit", viewport->Pos.x + width, viewport->Pos.y + top,
                 height, settings_.hierarchyWidth, 1.f);
}
