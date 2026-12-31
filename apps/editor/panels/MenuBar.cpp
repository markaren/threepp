// The menus: the bar along the top, and what a right click opens in the viewport
// and in the hierarchy. A menu is filled each time it opens, so it says what is so
// at that moment.

#include "../EditorApp.hpp"
#include "../EditorTheme.hpp"
#include "../ExampleScenes.hpp"
#include "../ImportFormats.hpp"

#include "threepp/extras/imgui/ImguiContext.hpp"
#include "threepp/extras/imgui/RendererSettings.hpp"

#include "threepp/loaders/AssetSource.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/ui/ui.hpp"
#include "threepp/utils/PathText.hpp"

#include <filesystem>
#include <functional>
#include <string>
#include <utility>

using namespace threepp;
using namespace threepp::editor;

namespace {

    // The renderer-settings panel is the one piece of editor UI that already
    // existed in threepp — reused wholesale rather than reimplemented. Whether
    // it is open is static on purpose: it stays open across a backend restart.
    bool showRendererSettings = false;
    bool showShortcuts = false;

}// namespace

void EditorApp::buildMenuBar() {

    menuBar_ = &native_->add<ui::MenuBar>();
    menuBar_->menu("File", [this](ui::Menu& m) { fillFileMenu(m); });
    menuBar_->menu("Edit", [this](ui::Menu& m) { fillEditMenu(m); });
    addMenu_ = &menuBar_->menu("Add", [this](ui::Menu& m) { fillAddMenu(m, document_.scene()); });
    menuBar_->menu("View", [this](ui::Menu& m) { fillViewMenu(m); });
    menuBar_->menu("Help", [](ui::Menu& m) { m.check("Keyboard Shortcuts", showShortcuts); });

    // The document's name on the right — the same information as the window
    // title, for users running the editor maximised with no title bar in view.
    titleLabel_ = &menuBar_->add<ui::Label>("").addClass("document");
}

void EditorApp::updateMenuBar() {

    placeNative(*menuBar_, 0.f, 0.f, static_cast<float>(canvas_.size().width()), menuHeight_);
    addMenu_->setDisabled(isPlaying());
    titleLabel_->setText(document_.title());

    if (menuObject_ && !objectMenu_.expired() && selection_.get() != menuObject_) native_->closePopup();
}

std::function<void()> EditorApp::atFrameEnd(std::function<void()> what) {

    return [this, what = std::move(what)] { deferred_ = what; };
}

// Play runs on a copy of the scene that Stop throws away, so nothing that edits or
// writes the document is offered while it does — see EditorApp::rejectWhilePlaying(),
// which is what actually enforces it. The items are grey so that the reason is
// visible before the click.

void EditorApp::fillFileMenu(ui::Menu& m) {

    const bool editable = !isPlaying();

    m.item("New", atFrameEnd([this] { pendingAction_ = PendingAction::New; }), "Ctrl+N").setDisabled(!editable);
    m.item("Open...", atFrameEnd([this] { pendingAction_ = PendingAction::Open; }), "Ctrl+O").setDisabled(!editable);

    m.submenu("Open Recent", [this](ui::Menu& m) {
         for (const auto& recent : settings_.recentFiles()) {
             m.item(toUtf8(std::filesystem::path(recent)), atFrameEnd([this, recent] {
                 if (document_.dirty()) {
                     pendingAction_ = PendingAction::OpenPath;
                     pendingPath_ = recent;
                 } else {
                     openScene(recent);
                 }
             }));
         }
         m.separator();
         m.item("Clear", atFrameEnd([this] { settings_.clearRecentFiles(); }));
     }).setDisabled(!editable || settings_.recentFiles().empty());

    // The scenes that ship inside the binary. Through the same
    // unsaved-changes guard as Open, and to an UNTITLED document — an
    // example is a starting point, not a file you can save over.
    m.submenu("Open Example", [this](ui::Menu& m) {
         for (const auto& example : examples::all()) {
             m.item(std::string(example.label), atFrameEnd([this, slug = std::string(example.slug)] {
                  if (document_.dirty()) {
                      pendingAction_ = PendingAction::OpenExample;
                      pendingExample_ = slug;
                  } else {
                      openExample(slug);
                  }
              })).setTooltip(std::string(example.summary));
         }
     }).setDisabled(!editable);

    m.separator();

    m.item("Save", atFrameEnd([this] { saveScene(); }), "Ctrl+S").setDisabled(!editable);
    m.item("Save As...", atFrameEnd([this] {
         pendingDialog_ = PendingDialog::SaveAs;
         // A document keeps its container: one opened from a .json
         // proposes .json first, an untitled one the archive.
         fileBrowser_.open("Save Scene As", FileBrowser::Mode::Save,
                           settings_.sceneDir, formats::scenesFor(document_.path()),
                           document_.hasPath() ? toUtf8(document_.path().filename())
                                               : untitledSceneFileName());
     })).setDisabled(!editable);

    m.submenu("Export", [this](ui::Menu& m) {
         // The loose three.js document, for diffing or for three.js
         // itself. Not a save: the document keeps its path and its
         // unsaved-changes mark.
         m.item("three.js JSON...", atFrameEnd([this] {
             pendingDialog_ = PendingDialog::ExportJson;
             const auto stem = document_.hasPath() ? toUtf8(document_.path().stem())
                                                   : std::string("scene");
             fileBrowser_.open("Export three.js JSON", FileBrowser::Mode::Save,
                               settings_.sceneDir, {".json"}, stem + ".json");
         }));
     }).setDisabled(!editable);

    // A prefab is written by the same exporter into the same format —
    // the only difference is which node is the root — so it belongs
    // beside Save As rather than in a category of its own. The scene
    // root is excluded because saving THAT is Save As.
    const auto* selected = selection_.get();
    m.item("Save Selection as Prefab...", atFrameEnd([this] {
         if (auto* object = selection_.get()) beginSavePrefab(*object);
     })).setDisabled(!editable || selection_.size() != 1 || selected == &document_.scene());

    // What Save actually writes. Embedding is the safe default — one
    // file you can hand to anyone — but on a scene with real imported
    // models it is also the reason saving and opening take as long as
    // they do, so the choice is here rather than assumed.
    m.submenu("Save Contents", [this](ui::Menu& m) {
        const auto images = [&](const char* label, ImageStorage storage) -> ui::MenuItem& {
            return m.item(label, atFrameEnd([this, storage] { setImageStorage(storage); })).setTicked(document_.imageStorage() == storage);
        };
        images("Embed textures", ImageStorage::Embed);
        images("Reference textures", ImageStorage::Reference)
                .setTooltip("Write the path to each texture file instead of a base64 copy. "
                            "Textures with no file of their own (procedural, or packed "
                            "inside a .glb) are still embedded.");
        m.separator();
        const auto models = [&](const char* label, ModelStorage storage) -> ui::MenuItem& {
            return m.item(label, atFrameEnd([this, storage] { setModelStorage(storage); })).setTicked(document_.modelStorage() == storage);
        };
        models("Embed models", ModelStorage::Embed);
        models("Reference models", ModelStorage::Reference)
                .setTooltip("Write imported subtrees as a path to the source file plus "
                            "your per-node edits, instead of every vertex. Much smaller "
                            "and much faster, but material edits inside an imported "
                            "subtree are not kept - unlink it first (Edit menu).");
    });

    m.separator();

    m.item("Import Model or Robot...", atFrameEnd([this] {
        pendingDialog_ = PendingDialog::ImportModel;
        fileBrowser_.open("Import", FileBrowser::Mode::Open,
                          settings_.modelDir, formats::importable());
    }));

    m.separator();

    m.check("Also set as background", environmentAsBackground_);
    m.item("Set Environment...", atFrameEnd([this] {
         pendingDialog_ = PendingDialog::Environment;
         fileBrowser_.open("Set Environment", FileBrowser::Mode::Open,
                           settings_.environmentDir, formats::environments());
     })).setDisabled(!editable);
    m.item("Clear Environment", atFrameEnd([this] { clearEnvironment(); }))
            .setDisabled(!editable || !document_.scene().environment);

    m.separator();

    m.item("Quit", atFrameEnd([this] { pendingAction_ = PendingAction::Quit; }));
}

void EditorApp::fillEditMenu(ui::Menu& m) {

    const bool editable = !isPlaying();

    m.item(commands_.canUndo() ? "Undo " + commands_.undoName() : "Undo", atFrameEnd([this] { undo(); }), "Ctrl+Z")
            .setDisabled(!editable || !commands_.canUndo());
    m.item(commands_.canRedo() ? "Redo " + commands_.redoName() : "Redo", atFrameEnd([this] { redo(); }), "Ctrl+Y")
            .setDisabled(!editable || !commands_.canRedo());

    m.separator();

    // Breaking the link makes the subtree ordinary scene content, so a
    // save writes it out in full. That is what you want before editing
    // its materials, or when the source file is about to go away.
    const auto* selected = selection_.get();
    const auto source = selected ? assetSource(*selected) : std::filesystem::path();
    auto& unlink = m.item("Unlink Imported Asset", atFrameEnd([this] { unlinkSelectedAsset(); }));
    unlink.setDisabled(!editable || source.empty());
    if (!source.empty()) unlink.setTooltip("Linked to " + utils::pathToUtf8(source.filename()));

    m.separator();

    m.item(forSelection("Duplicate"), atFrameEnd([this] { duplicateSelected(); }), "Ctrl+D").setDisabled(!editable || selection_.empty());
    m.item(forSelection("Delete"), atFrameEnd([this] { deleteSelected(); }), "Del").setDisabled(!editable || selection_.empty());
    // Deselect stays: selection is editor state, not document state.
    m.item("Deselect", atFrameEnd([this] { selectObject(nullptr); }), "Esc").setDisabled(selection_.empty());
}

void EditorApp::fillViewMenu(ui::Menu& m) {

    m.item("Frame Selection", atFrameEnd([this] { focusSelected(); }), "F").setDisabled(selection_.empty());
    // Frame Selection, but every frame. Enabled with nothing selected:
    // it is armed then, and the next click starts the chase.
    m.item("Follow Selection", atFrameEnd([this] { setFollowSelection(!followSelection()); }), "Shift+F")
            .setTicked(followSelection())
            .setTooltip("Keep the selection in view: the orbit target tracks it and the "
                        "camera rides along, so your angle and distance are kept and you "
                        "can still orbit and zoom. Works while playing - that is the point.");
    m.separator();

    m.submenu("Viewpoint", [this](ui::Menu& m) {
        // The numpad layout every 3D editor shares. Picking one of the
        // six switches to the orthographic projection, which is what an
        // axis view is for; the toggle below is how to come back.
        static constexpr struct {
            ViewPreset preset;
            const char* shortcut;
        } viewpoints[] = {
                {ViewPreset::Front, "Num1 / Alt+1"},
                {ViewPreset::Back, "Ctrl+Num1"},
                {ViewPreset::Right, "Num3 / Alt+3"},
                {ViewPreset::Left, "Ctrl+Num3"},
                {ViewPreset::Top, "Num7 / Alt+7"},
                {ViewPreset::Bottom, "Ctrl+Num7"},
        };
        for (const auto& entry : viewpoints) {
            m.item(viewPresetLabel(entry.preset), atFrameEnd([this, preset = entry.preset] {
                 setOrthographic(true);
                 setViewPreset(preset);
             }), entry.shortcut).setTicked(viewPreset() == entry.preset && orthographic());
        }
        m.separator();
        m.item("Orthographic", atFrameEnd([this] { setOrthographic(!orthographic()); }), "Num5 / Alt+5").setTicked(orthographic());
    });

    m.separator();

    if (grid_) m.check("Grid", grid_->visible);
    if (axes_) m.check("Origin Axes", axes_->visible);
    // Only draws anything while playing — the colliders and joints do
    // not exist before that — but the toggle is a preference, not a
    // play state.
    m.check("Physics Debug", physicsDebug_);
    // On by default, unlike the colliders: a sensor's cloud IS the
    // sensor as far as the viewport is concerned, and a feature nobody
    // switches on is a feature nobody knows works. Costs nothing in a
    // scene with no sensors authored.
    m.check("Sensor Point Cloud", sensorCloudVisible_);
    m.check("Bottom Panel", bottomPanelOpen_);

    m.separator();

    m.check("Renderer Settings", showRendererSettings);
    // A backend is chosen once, by the window and renderer the editor is
    // built around, so picking the other one restarts the editor: the
    // unsaved-changes guard runs, then the document comes back from its
    // file with the camera and the window where they were.
    m.submenu("Backend", [this](ui::Menu& m) {
        const auto backend = [&](const char* label, bool vulkan) -> ui::MenuItem& {
            const bool current = usingVulkan() == vulkan;
            auto& item = m.item(label, atFrameEnd([this, vulkan, current] {
                                    if (current) return;
                                    pendingRestartVulkan_ = vulkan;
                                    pendingAction_ = PendingAction::Restart;
                                }), current ? "" : "restarts");
            item.setTicked(current).setDisabled(isPlaying());
            return item;
        };
        backend("OpenGL", false);
#ifdef THREEPP_WITH_VULKAN
        backend("Vulkan", true);
#else
        m.item("Vulkan", {}).setDisabled(true).setTooltip("This build has no Vulkan backend (THREEPP_WITH_VULKAN is off).");
#endif
    });
}

void EditorApp::fillAddMenu(ui::Menu& m, Object3D& parent) {

    Object3D* target = &parent;

    // Makes the object when the frame is at its end, not before: naming it looks
    // through the scene as it is then.
    const auto add = [this, target](ui::Menu& m, const std::string& label, auto create) {
        m.item(label, atFrameEnd([this, target, label, create] {
            addObject(create(document_.scene()), *target, "Add " + label);
        }));
    };

    m.submenu("Mesh", [add](ui::Menu& m) {
        for (const auto type : ObjectFactory::primitives) {
            add(m, ObjectFactory::label(type), [type](const Object3D& root) { return ObjectFactory::createPrimitive(type, root); });
        }
    });
    m.submenu("Light", [add](ui::Menu& m) {
        for (const auto kind : ObjectFactory::lights) {
            add(m, ObjectFactory::label(kind), [kind](const Object3D& root) { return ObjectFactory::createLight(kind, root); });
        }
    });

    add(m, "Group", &ObjectFactory::createGroup);
    add(m, "Camera", &ObjectFactory::createCamera);
    add(m, "Text", &ObjectFactory::createText);
    add(m, "Character", &ObjectFactory::createCharacter);
    add(m, "Tree", &ObjectFactory::createTree);
    add(m, "Terrain", &ObjectFactory::createTerrain);
    add(m, "Rock", &ObjectFactory::createRock);
    add(m, "Fence", &ObjectFactory::createFence);
    add(m, "Flock", &ObjectFactory::createFlock);
    add(m, "Sound", &ObjectFactory::createSound);
    add(m, "Joint", &ObjectFactory::createJoint);
    add(m, "Spline", &ObjectFactory::createSpline);
    add(m, "Conveyor", &ObjectFactory::createConveyor);
    add(m, "Pallet Rack", &ObjectFactory::createPalletRack);
    add(m, "Factory Hall", [this](const Object3D& root) { return ObjectFactory::createFactoryHall(root, hallLightsHere()); });
    add(m, "Ladder", &ObjectFactory::createLadder);
    add(m, "Safety Fence", &ObjectFactory::createSafetyFence);
    add(m, "Guard Rail", &ObjectFactory::createGuardRail);
    // Neither of these is gated on a build option: authoring is a userData
    // entry and works everywhere. Only what they DO degrades — a particle field
    // is its sprites alone on OpenGL, granular grains need a CUDA PhysX world —
    // and both say so in the inspector.
    add(m, "Particle Field", &ObjectFactory::createParticleField);
    add(m, "Granular Particles", &ObjectFactory::createGranular);

    // Below the separator because everything above builds something from
    // nothing and this one brings a saved subtree back.
    m.separator();
    m.item("Prefab...", atFrameEnd([this, target] { beginAddPrefab(*target); }));
}

void EditorApp::openObjectMenu(Object3D* object, const Vector2& at) {

    const bool editable = !isPlaying();
    const auto fill = [&](ui::Menu& m) {
        if (!object) {
            // Empty space: the click has nothing to act on, so the menu is about
            // what could be here instead.
            m.submenu("Add", [this](ui::Menu& m) { fillAddMenu(m, document_.scene()); }).setDisabled(!editable);
            return;
        }
        m.submenu("Add", [this, object](ui::Menu& m) { fillAddMenu(m, *object); }).setDisabled(!editable);
        m.separator();
        // The field for the name is in the hierarchy's row, which it brings on
        // screen.
        m.item("Rename", atFrameEnd([this, object] { renaming_ = object; })).setDisabled(!editable);
        m.item("Copy Name", [this, name = object->name] { native_->setClipboard(name); }).setDisabled(object->name.empty());
        m.item("Save as Prefab...", atFrameEnd([this, object] { beginSavePrefab(*object); })).setDisabled(!editable);
        // These are about all that is selected; what is above, about this one.
        m.item(forSelection("Duplicate"), atFrameEnd([this] { duplicateSelected(); }), "Ctrl+D").setDisabled(!editable);
        m.item("Focus", atFrameEnd([this] { focusSelected(); }), "F");
        m.item(forSelection(object->visible ? "Hide" : "Show"), atFrameEnd([this, visible = !object->visible] {
             setSelectedVisible(visible);
         })).setDisabled(!editable);
        m.separator();
        m.item(forSelection("Delete"), atFrameEnd([this] { deleteSelected(); }), "Del").setDisabled(!editable);
    };
    menuObject_ = object;
    objectMenu_ = native_->openMenu(fill, at).weak_from_this();
}

void EditorApp::drawMenuBar() {

    menuHeight_ = ImGui::GetFrameHeight();
    hostNative("##menuBar", 0.f, 0.f, ImGui::GetMainViewport()->Size.x, menuHeight_);

    if (showRendererSettings) {
        // Free-floating (the only such window): it is a transient inspection
        // tool, not part of the fixed layout.
        if (!rendererSettings_) rendererSettings_ = std::make_shared<RendererSettings>(*renderer_);
        rendererSettings_->setScene(&document_.scene());
        ImGui::SetNextWindowSize({360 * contentScale_, 0}, ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowPos({ImGui::GetMainViewport()->Size.x - 380 * contentScale_,
                                 menuHeight_ + 20 * contentScale_},
                                ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Renderer Settings", &showRendererSettings)) {
            rendererSettings_->drawContent();
        }
        ImGui::End();
    }

    if (showShortcuts) {
        ImGui::SetNextWindowSize({420 * contentScale_, 0}, ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Keyboard Shortcuts", &showShortcuts,
                         ImGuiWindowFlags_AlwaysAutoResize)) {
            static constexpr const char* rows[][2] = {
                    {"W / E / R", "Translate / rotate / scale gizmo"},
                    {"Q", "Toggle local / world space"},
                    {"Shift (hold)", "Snap while dragging"},
                    {"Ctrl+click", "Add to the selection, or take out of it"},
                    {"Shift+click / Up / Down", "Select a range in the hierarchy"},
                    {"F", "Frame selection"},
                    {"Shift+F", "Follow selection (chase camera, works while playing)"},
                    {"Num1 / 3 / 7", "Front / right / top orthographic view"},
                    {"Ctrl+Num1 / 3 / 7", "Back / left / bottom"},
                    {"Num5", "Toggle orthographic / perspective"},
                    {"Alt+1 / 3 / 5 / 7", "The same, without a numpad"},
                    {"Del", "Delete selection"},
                    {"Esc", "Deselect"},
                    {"Ctrl+D", "Duplicate"},
                    {"Ctrl+Z", "Undo"},
                    {"Ctrl+Y / Ctrl+Shift+Z", "Redo"},
                    {"Ctrl+N / O / S", "New / open / save scene"},
            };
            if (ImGui::BeginTable("shortcuts", 2, ImGuiTableFlags_SizingStretchProp)) {
                for (const auto& row : rows) {
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TextColored(theme::accent(), "%s", row[0]);
                    ImGui::TableNextColumn();
                    ImGui::TextUnformatted(row[1]);
                }
                ImGui::EndTable();
            }
        }
        ImGui::End();
    }
}
