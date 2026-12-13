
#include "../EditorApp.hpp"
#include "../EditorTheme.hpp"
#include "../PanelLayout.hpp"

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


void EditorApp::drawAddMenu(Object3D& parent) {

    Object3D* target = &parent;

    if (ImGui::BeginMenu("Mesh")) {
        for (const auto type : ObjectFactory::primitives) {
            if (ImGui::MenuItem(ObjectFactory::label(type))) {
                deferred_ = [this, type, target] {
                    addObject(ObjectFactory::createPrimitive(type, document_.scene()), *target,
                              std::string("Add ") + ObjectFactory::label(type));
                };
            }
        }
        ImGui::EndMenu();
    }

    if (ImGui::BeginMenu("Light")) {
        for (const auto kind : ObjectFactory::lights) {
            if (ImGui::MenuItem(ObjectFactory::label(kind))) {
                deferred_ = [this, kind, target] {
                    addObject(ObjectFactory::createLight(kind, document_.scene()), *target,
                              std::string("Add ") + ObjectFactory::label(kind));
                };
            }
        }
        ImGui::EndMenu();
    }

    if (ImGui::MenuItem("Group")) {
        deferred_ = [this, target] {
            addObject(ObjectFactory::createGroup(document_.scene()), *target, "Add Group");
        };
    }
    if (ImGui::MenuItem("Camera")) {
        deferred_ = [this, target] {
            addObject(ObjectFactory::createCamera(document_.scene()), *target, "Add Camera");
        };
    }
    if (ImGui::MenuItem("Text")) {
        deferred_ = [this, target] {
            addObject(ObjectFactory::createText(document_.scene()), *target, "Add Text");
        };
    }
    if (ImGui::MenuItem("Tree")) {
        deferred_ = [this, target] {
            addObject(ObjectFactory::createTree(document_.scene()), *target, "Add Tree");
        };
    }
    if (ImGui::MenuItem("Terrain")) {
        deferred_ = [this, target] {
            addObject(ObjectFactory::createTerrain(document_.scene()), *target, "Add Terrain");
        };
    }
    if (ImGui::MenuItem("Flock")) {
        deferred_ = [this, target] {
            addObject(ObjectFactory::createFlock(document_.scene()), *target, "Add Flock");
        };
    }
    if (ImGui::MenuItem("Sound")) {
        deferred_ = [this, target] {
            addObject(ObjectFactory::createSound(document_.scene()), *target, "Add Sound");
        };
    }
    if (ImGui::MenuItem("Joint")) {
        deferred_ = [this, target] {
            addObject(ObjectFactory::createJoint(document_.scene()), *target, "Add Joint");
        };
    }
    if (ImGui::MenuItem("Spline")) {
        deferred_ = [this, target] {
            addObject(ObjectFactory::createSpline(document_.scene()), *target, "Add Spline");
        };
    }
    if (ImGui::MenuItem("Conveyor")) {
        deferred_ = [this, target] {
            addObject(ObjectFactory::createConveyor(document_.scene()), *target, "Add Conveyor");
        };
    }
    // Neither of these is gated on a build option: authoring is a userData
    // entry and works everywhere. Only what they DO degrades — a particle field
    // is its sprites alone on OpenGL, granular grains need a CUDA PhysX world —
    // and both say so in the inspector.
    if (ImGui::MenuItem("Particle Field")) {
        deferred_ = [this, target] {
            addObject(ObjectFactory::createParticleField(document_.scene()), *target,
                      "Add Particle Field");
        };
    }
    if (ImGui::MenuItem("Granular Particles")) {
        deferred_ = [this, target] {
            addObject(ObjectFactory::createGranular(document_.scene()), *target,
                      "Add Granular Particles");
        };
    }

    // Below the separator because everything above builds something from
    // nothing and this one brings a saved subtree back. No `deferred_`: opening
    // a dialog is not a structural edit, so it is safe inside the tree walk this
    // menu is drawn from, and the instantiation happens frames later anyway.
    ImGui::Separator();
    if (ImGui::MenuItem("Prefab...")) {
        beginAddPrefab(*target);
    }
}

// ------------------------------------------------------- the panel and its tree

void EditorApp::buildNativeUi() {

    using Id = ui::Tree::Id;
    using Type = ui::InputEvent::Type;

    native_ = std::make_unique<ui::Document>(canvas_);
    native_->addStyleSheet(theme::nativeStyle());

    hierarchyPanel_ = &native_->add<ui::Panel>("Hierarchy");
    hierarchyPanel_->setId("hierarchy");
    hierarchyTree_ = &hierarchyPanel_->body().add<ui::Tree>();
    auto& tree = *hierarchyTree_;
    tree.setIndent(kIndent);
    tree.setRowHeight(20.f);
    tree.setOpenLevels(1000);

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
        const float room = hierarchyPx() / native_->scale() - kAround - kIndent * static_cast<float>(depth);
        if (ui::FontFace::defaultRegular()->width(row.text, 13.f) > room) row.tooltip = row.text;
    });

    tree.onSelect([this, objectOf](Id id) { selectObject(objectOf(id)); });
    tree.on(Type::PointerDown, [this, &tree](ui::InputEvent& event) {
        // Empty space below the tree deselects — the same gesture as clicking
        // empty space in the viewport.
        if (event.button == 0 && tree.underPointer() == 0) selectObject(nullptr);
    });
    tree.on(Type::PointerUp, [this, &tree, objectOf](ui::InputEvent& event) {
        if (event.button != 1) return;
        // Of the scene itself there is only what can be added to it.
        auto* object = objectOf(tree.underPointer());
        viewportCtx_ = object == &document_.scene() ? nullptr : object;
        objectMenuWanted_ = true;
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
                "Rename", {}, [target](const std::string& value) { target->name = value; }, target->name, after));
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

void EditorApp::renderNativeUi() {

    // Before the first ImGui frame there is no layout to stand in.
    if (menuHeight_ <= 0.f) return;

    const auto size = canvas_.size();
    const float scale = native_->scale();
    const auto place = [scale](ui::Element& element, float x, float y, float w, float h) {
        const auto px = [scale](float v) { return std::to_string(v / scale) + "px"; };
        element.setStyle("left", px(x));
        element.setStyle("top", px(y));
        element.setStyle("width", px(w));
        element.setStyle("height", px(h));
    };
    place(*hierarchyPanel_, 0.f, menuHeight_, hierarchyPx(),
          std::max(static_cast<float>(size.height()) - menuHeight_ - statusHeight_ - bottomBandPx(), 40.f * contentScale_));

    auto& tree = *hierarchyTree_;
    tree.setSelected(ui::Tree::idOf(selection_.get()));
    if (auto* object = std::exchange(scrollTo_, nullptr)) tree.reveal(ui::Tree::idOf(object));
    if (auto* object = std::exchange(renaming_, nullptr); object && !isPlaying()) tree.rename(ui::Tree::idOf(object));

    // What is played is steered with the arrows, which would walk the tree.
    tree.setFocusable(!isPlaying());
    if (isPlaying() && native_->focused()) native_->focus(nullptr);

    native_->render(*renderer_);
}

bool EditorApp::nativeOwnsMouse() const {

    // Not wantsPointer(): a menu of ImGui's that has come up over a row since is in
    // front of it.
    if (native_->holdsPointer()) return true;
    const auto& mouse = canvas_.mousePosition();
    const auto box = hierarchyPanel_->bounds();
    const float scale = native_->scale();
    return hierarchyHovered_ && box.contains({mouse.x / scale, mouse.y / scale});
}

void EditorApp::drawHierarchy() {

    const auto* viewport = ImGui::GetMainViewport();
    const float s = contentScale_;

    const float width = hierarchyPx();
    const float top = menuHeight_;
    const float bottom = statusHeight_ + bottomBandPx();
    const float height = std::max(viewport->Size.y - top - bottom, 40.f * s);

    ImGui::SetNextWindowPos({viewport->Pos.x, viewport->Pos.y + top});
    // A window shrunk below the chrome would otherwise ask for a negative size.
    ImGui::SetNextWindowSize({width, height});

    // Nothing but a place: renderNativeUi() has drawn the panel already.
    if (ImGui::Begin("Hierarchy", nullptr, layout::barFlags | ImGuiWindowFlags_NoBackground)) {
        hierarchyHovered_ = ImGui::IsWindowHovered();
    } else {
        hierarchyHovered_ = false;
    }
    ImGui::End();
    // Something of ImGui's has come over it, or the pointer has gone: no row is
    // under the pointer any more, whether that moves or not.
    if (!hierarchyHovered_ && !native_->holdsPointer()) native_->pointerLeave();

    // A press on one of ImGui's panels takes the keyboard from this one, as it
    // would from another of its own. (One in the viewport the document sees.)
    if (native_->focused() && !hierarchyHovered_ && !native_->holdsPointer() && ImGui::IsAnyMouseDown()) {
        native_->focus(nullptr);
    }

    drawSplitter("##hierarchySplit", viewport->Pos.x + width, viewport->Pos.y + top,
                 height, settings_.hierarchyWidth, 1.f);
}
