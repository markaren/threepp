// What an editor is made of, in threepp::ui: a menu bar, the scene as a tree, an
// inspector whose every edit can be undone, a table of all there is, a log, a page for a
// script, and a dialog.
//
// Drag things in the tree into each other, or a colour from the bottom onto a thing in
// the tree. Drag a number sideways. Right click in the tree. Drag the panels by their
// titles and tabs: the next time they are where you left them.
//
//   ui_editor [--api gl|vulkan] [--shot file.png]

#include "renderer_factory.hpp"

#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <algorithm>
#include <any>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace threepp;

namespace {

    const char* kStyle = R"css(
        .fill { flex: 1 }
        .swatches { display: flex; gap: 8px; padding: 8px 0 }
        .swatch { width: 44px; height: 44px; border-radius: 6px; border: 1px solid var(--line); cursor: grab }
        entry.hidden { opacity: 0.45 }
        .state { margin-left: auto; padding-right: 8px; color: var(--muted) }
        .mono { font-family: monospace; font-size: 12px }
    )css";

    const char* kMesh = R"(<svg viewBox="0 0 14 14" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"><path d="M7 1l5.5 3v6L7 13 1.5 10V4zM1.5 4L7 7l5.5-3M7 7v6"/></svg>)";
    const char* kGroup = R"(<svg viewBox="0 0 14 14" fill="none" stroke="currentColor" stroke-width="1.2"><path d="M1 3.5h4l1.5 1.5H13v7H1z"/></svg>)";
    const char* kLight = R"(<svg viewBox="0 0 14 14" fill="none" stroke="#e3b341" stroke-width="1.2" stroke-linecap="round"><circle cx="7" cy="7" r="2.6"/><path d="M7 1v1.4M7 11.6V13M1 7h1.4M11.6 7H13M2.8 2.8l1 1M10.2 10.2l1 1M2.8 11.2l1-1M10.2 3.8l1-1"/></svg>)";

    // What can be changed of a thing, before or after an edit.
    struct State {
        std::string name;
        Vector3 position, rotation, scale;
        bool visible;
        std::optional<Color> color;
    };

    MeshStandardMaterial* materialOf(Object3D& object) {
        auto* mesh = object.as<Mesh>();
        return mesh && mesh->material() ? mesh->material()->as<MeshStandardMaterial>() : nullptr;
    }

    State stateOf(Object3D& o) {
        auto* m = materialOf(o);
        return {o.name, o.position, {o.rotation.x, o.rotation.y, o.rotation.z}, o.scale, o.visible, m ? std::optional(m->color) : std::nullopt};
    }

    void setState(Object3D& o, const State& s) {
        o.name = s.name;
        o.position.copy(s.position);
        o.rotation.set(s.rotation.x, s.rotation.y, s.rotation.z);
        o.scale.copy(s.scale);
        o.visible = s.visible;
        if (auto* m = materialOf(o); m && s.color) {
            m->color = *s.color;
            m->needsUpdate();
        }
    }

    // Steps that know how to be taken back.
    struct History {

        struct Step {
            std::string what;
            std::function<void()> undo, redo;
        };
        std::vector<Step> steps;
        size_t done{0};

        void add(Step step) {
            steps.resize(done);
            steps.push_back(std::move(step));
            ++done;
        }
        void run(Step step) {
            step.redo();
            add(std::move(step));
        }
        std::string undo() {
            if (done == 0) return "";
            steps[--done].undo();
            return "Undo: " + steps[done].what;
        }
        std::string redo() {
            if (done == steps.size()) return "";
            steps[done].redo();
            return "Redo: " + steps[done++].what;
        }
    };

}// namespace

int main(int argc, char** argv) {

    std::string shot;
    std::optional<GraphicsAPI> api;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--shot") shot = argv[++i];
        else if (a == "--api") api = std::string(argv[++i]) == "vulkan" ? GraphicsAPI::Vulkan : GraphicsAPI::OpenGL;
    }

    Canvas canvas(Canvas::Parameters().title("threepp::ui editor").size({1500, 900}).antialiasing(4).headless(!shot.empty()));
    auto renderer = createRenderer(canvas, api);
    renderer->shadowMap().enabled = true;
    renderer->toneMapping = ToneMapping::ACESFilmic;

    // ---- The scene ----

    auto scene = Scene::create();
    scene->background = Color(0x2a2d33);
    auto camera = PerspectiveCamera::create(45, canvas.aspect(), 0.1f, 100);
    camera->position.set(4, 3, 6);
    OrbitControls controls(*camera, canvas);

    auto world = Group::create();// what the tree shows
    scene->add(world);
    const auto mesh = [](const std::string& name, const std::shared_ptr<BufferGeometry>& geometry, int color) {
        auto material = MeshStandardMaterial::create();
        material->color = Color(color);
        material->roughness = 0.6f;
        auto m = Mesh::create(geometry, material);
        m->name = name;
        m->castShadow = m->receiveShadow = true;
        return m;
    };
    auto floor = mesh("Floor", BoxGeometry::create(8, 0.1f, 8), 0x868b94);
    floor->position.y = -0.05f;
    auto table = Group::create();
    table->name = "Table";
    auto top = mesh("Top", BoxGeometry::create(2, 0.1f, 1.2f), 0x9a6a3f);
    top->position.y = 0.9f;
    table->add(top);
    for (int i = 0; i < 4; ++i) {
        auto leg = mesh("Leg " + std::to_string(i + 1), CylinderGeometry::create(0.05f, 0.05f, 0.9f, 20), 0x6d4a2c);
        leg->position.set(i % 2 ? 0.9f : -0.9f, 0.43f, i < 2 ? 0.5f : -0.5f);
        table->add(leg);
    }
    auto ball = mesh("Ball", SphereGeometry::create(0.3f, 40, 24), 0xd9632a);
    ball->position.set(0.3f, 1.25f, 0);
    auto sun = DirectionalLight::create(0xffffff, 2.4f);
    sun->name = "Sun";
    sun->position.set(3, 5, 2);
    sun->castShadow = true;
    scene->add(HemisphereLight::create(0xdfe8f2, 0x4a4540, 1.f));
    world->add(floor);
    world->add(table);
    world->add(ball);
    world->add(sun);

    // ---- The document ----

    History history, attic;
    std::vector<std::shared_ptr<Object3D>> old;
    std::vector<std::string> log{"Ready."};
    const auto say = [&](const std::string& line) {
        if (!line.empty()) log.push_back(line);
    };
    Object3D* selected = ball.get();
    bool grid = true;
    std::string script = "class Spin:\n    speed = 1.0\n\n    def update(self, dt):\n        self.obj.rotation.y += dt * self.speed\n";

    const std::function<std::shared_ptr<Object3D>(Object3D&, const Object3D*)> holderOf = [&](Object3D& in, const Object3D* what) -> std::shared_ptr<Object3D> {
        for (auto* c : in.children) {
            if (c == what) return c->shared_from_this();
            if (auto found = holderOf(*c, what)) return found;
        }
        return nullptr;
    };
    const auto held = [&](const Object3D* what) { return holderOf(*world, what); };

    const auto move = [&](Object3D* what, Object3D* onto, const std::string& name) {
        const auto thing = held(what);
        const auto before = what->parent ? what->parent->shared_from_this() : nullptr;
        const auto after = onto ? onto->shared_from_this() : nullptr;
        history.run({name, [thing, before] {
                         if (thing->parent) thing->parent->remove(*thing);
                         if (before) before->add(thing);
                     },
                     [thing, after] {
                         if (thing->parent) thing->parent->remove(*thing);
                         if (after) after->add(thing);
                     }});
        say(name);
    };
    const auto addTo = [&](Object3D* parent, const std::shared_ptr<Object3D>& thing) {
        const auto to = parent->shared_from_this();
        history.run({"Add " + thing->name, [thing, to] { to->remove(*thing); }, [thing, to] { to->add(thing); }});
        say("Add " + thing->name);
        selected = thing.get();
    };
    const auto remove = [&](Object3D* what) {
        if (!what) return;
        const std::string name = "Delete " + what->name;
        if (selected == what) selected = nullptr;
        move(what, nullptr, name);
    };
    const auto paint = [&](Object3D* what, const Color& color) {
        auto* m = what ? materialOf(*what) : nullptr;
        if (!m) return;
        const auto thing = held(what);
        const State before = stateOf(*what);
        State after = before;
        after.color = color;
        history.run({"Paint " + what->name, [thing, before] { setState(*thing, before); }, [thing, after] { setState(*thing, after); }});
        say("Paint " + what->name);
    };

    // ---- The interface ----

    ui::Document ui(canvas);
    ui.addStyleSheet(kStyle);
    const auto meshIcon = ui::Svg::parse(kMesh), groupIcon = ui::Svg::parse(kGroup), lightIcon = ui::Svg::parse(kLight);

    const auto addMenu = [&](ui::Menu& m, Object3D* parent) {
        m.item("Box", [&, parent] { addTo(parent, mesh("Box", BoxGeometry::create(0.5f, 0.5f, 0.5f), 0x4a90e2)); }).setIcon(meshIcon);
        m.item("Sphere", [&, parent] { addTo(parent, mesh("Sphere", SphereGeometry::create(0.3f, 32, 20), 0x46b26b)); }).setIcon(meshIcon);
        m.separator();
        m.item("Group", [&, parent] {
             auto g = Group::create();
             g->name = "Group";
             addTo(parent, g);
         }).setIcon(groupIcon);
    };

    std::function<void()> resetLayout;

    auto& bar = ui.add<ui::MenuBar>();
    bar.menu("File", [&](ui::Menu& m) {
        m.item("New scene", [&] {
            auto& d = ui.openDialog("New scene");
            d.label("What is in this scene will be gone, and cannot be brought back.");
            d.action("Clear it", [&] {
                selected = nullptr;
                // The inspector is at them until the next frame.
                for (auto* c : world->children) old.push_back(c->shared_from_this());
                attic = std::exchange(history, {});
                world->clear();
                say("New scene");
            }, true);
            d.action("Cancel");
        });
        m.submenu("Examples", [&](ui::Menu& more) {
            for (const char* name : {"Hover Arena", "Timber Yard"}) more.item(name, [&, name] { say(std::string(name) + " is in the real editor."); });
        });
        m.separator();
        m.item("Quit", [&] { canvas.close(); });
    });
    bar.menu("Edit", [&](ui::Menu& m) {
        m.item("Undo", [&] { say(history.undo()); }, "Ctrl+Z").setDisabled(history.done == 0);
        m.item("Redo", [&] { say(history.redo()); }, "Ctrl+Y").setDisabled(history.done == history.steps.size());
        m.separator();
        m.item("Delete", [&] { remove(selected); }, "Del").setDisabled(!selected);
    });
    bar.menu("Add", [&](ui::Menu& m) { addMenu(m, world.get()); });
    bar.menu("View", [&](ui::Menu& m) {
        m.check("Grid", grid);
        m.item("Look at the selection", [&] {
            if (selected) selected->getWorldPosition(controls.target);
        }).setDisabled(!selected);
        m.separator();
        m.item("Reset the layout", [&] { resetLayout(); });
    });
    bar.add<ui::Label>([&] { return std::to_string(history.done) + (history.done == 1 ? " step" : " steps") + " to undo"; }).addClass("state");

    auto& dock = ui.add<ui::Dock>();
    dock.setSideSize(ui::Dock::Side::Bottom, 220);

    auto& tree = dock.addPanel("Scene", ui::Dock::Side::Left).body().add<ui::Tree>();
    const auto thingOf = [&](ui::Tree::Id id) { return id ? reinterpret_cast<Object3D*>(static_cast<std::uintptr_t>(id)) : static_cast<Object3D*>(world.get()); };
    tree.setOpenLevels(2);
    tree.setChildren([&](ui::Tree::Id id) {
        std::vector<ui::Tree::Id> ids;
        for (const auto* c : thingOf(id)->children) ids.push_back(ui::Tree::idOf(c));
        return ids;
    });
    tree.setRow([&](ui::Tree::Id id, ui::Tree::Row& row) {
        auto& o = *thingOf(id);
        row.text = o.name.empty() ? "(" + o.type() + ")" : o.name;
        row.icon = o.is<Light>() ? lightIcon : o.is<Mesh>() ? meshIcon
                                                            : groupIcon;
        if (!o.visible) row.className = "hidden";
    });
    tree.onSelect([&](ui::Tree::Id id) { selected = thingOf(id); });
    const auto rename = [&](Object3D& o, const std::string& name) {
        if (name == o.name) return;
        const auto thing = held(&o);
        history.run({"Rename " + o.name, [thing, before = o.name] { thing->name = before; }, [thing, name] { thing->name = name; }});
        say("Renamed to " + name);
    };
    tree.onRename([&](ui::Tree::Id id, const std::string& name) { rename(*thingOf(id), name); });
    tree.setMovable([&](ui::Tree::Id what, ui::Tree::Id onto) { move(thingOf(what), thingOf(onto), "Move " + thingOf(what)->name + " to " + (onto ? thingOf(onto)->name : "the scene")); });
    tree.onDrop(
            "colour", [&](const ui::DragData& d) { paint(thingOf(tree.underPointer()), std::any_cast<Color>(d.value)); },
            [&](const ui::DragData&) { return materialOf(*thingOf(tree.underPointer())) != nullptr; });
    tree.setMenu([&](ui::Tree::Id id, ui::Menu& m) {
        auto* o = thingOf(id);
        m.submenu("Add", [&, o](ui::Menu& more) { addMenu(more, o); });
        if (!id) return;
        m.separator();
        m.item("Rename", [&, id] { tree.rename(id); }, "F2");
        m.item("Delete", [&, o] { remove(o); }, "Del");
    });

    auto& inspector = dock.addPanel("Inspector", ui::Dock::Side::Right);
    // One place for all the fields there are and will be: what an edit changed is one step.
    State before;
    std::shared_ptr<Object3D> edited;
    inspector.body().onEdit(
            [&] {
                edited = selected ? held(selected) : nullptr;
                if (edited) before = stateOf(*edited);
            },
            [&] {
                if (!edited) return;
                const auto thing = std::exchange(edited, nullptr);
                const State was = before, is = stateOf(*thing);
                history.add({"Change " + is.name, [thing, was] { setState(*thing, was); }, [thing, is] { setState(*thing, is); }});
                say("Changed " + is.name);
            });
    const Object3D* inspected = nullptr;
    const auto inspect = [&] {
        inspected = selected;
        inspector.body().clear();
        if (!selected) {
            inspector.label("Nothing is selected.").addClass("muted");
            return;
        }
        auto& o = *selected;
        inspector.textField("Name", o.name);
        inspector.checkbox("Visible", o.visible);
        auto& transform = inspector.section("Transform");
        transform.vector("Position", o.position, 0.02);
        transform.vector("Rotation", {[&o] { return Vector3(o.rotation.x, o.rotation.y, o.rotation.z) * math::RAD2DEG; },
                                      [&o](const Vector3& v) { o.rotation.set(v.x * math::DEG2RAD, v.y * math::DEG2RAD, v.z * math::DEG2RAD); }},
                         1);
        transform.vector("Scale", o.scale, 0.02);
        if (auto* m = materialOf(o)) {
            auto& material = inspector.section("Material");
            material.body().on(ui::InputEvent::Type::Change, [m](ui::InputEvent&) { m->needsUpdate(); });
            material.color("Colour", m->color);
            material.slider("Roughness", m->roughness, 0, 1);
            material.slider("Metalness", m->metalness, 0, 1);
        }
        if (auto* light = o.as<Light>()) inspector.section("Light").slider("Intensity", light->intensity, 0, 10);
    };

    // Four panels in one place. The table has a row for every mesh, and a field that finds some.
    std::vector<Mesh*> meshes;
    std::string wanted;
    auto& logPanel = dock.addPanel("Log", ui::Dock::Side::Bottom);
    auto& meshPanel = dock.addPanel("Meshes", logPanel);
    auto& find = meshPanel.textField("Find", wanted);
    auto& meshTable = meshPanel.body().add<ui::Table>();
    meshTable.addColumn("Name", [&](size_t i) { return meshes[i]->name; });
    meshTable.addColumn("In", [&](size_t i) { return meshes[i]->parent == world.get() ? std::string() : meshes[i]->parent->name; });
    meshTable.addColumn("Triangles", [&](size_t i) {
        const auto geometry = meshes[i]->geometry();
        const auto* index = geometry->getIndex();
        return (index ? index->count() : geometry->getAttribute("position")->count()) / 3;
    });
    meshTable.addColumn("X", [&](size_t i) { return meshes[i]->position.x; }, 2);
    meshTable.addColumn("Y", [&](size_t i) { return meshes[i]->position.y; }, 2);
    meshTable.addColumn("Z", [&](size_t i) { return meshes[i]->position.z; }, 2);
    meshTable.addColumn("Roughness", [&](size_t i) { return materialOf(*meshes[i])->roughness; }, 2);
    meshTable.onSelect([&](size_t i) { selected = meshes[i]; });
    meshTable.setFilter([&](size_t i) { return meshes[i]->name.find(wanted) != std::string::npos; });
    find.onChange([&](const std::string&) { meshTable.refresh(); });
    auto& lines = logPanel.body().add<ui::List>(0, [&](size_t i, ui::Element& row) { row.add<ui::Label>(log[i]).addClass("mono"); });
    lines.setRowHeight(20);
    lines.setFollowing(true);
    lines.addClass("fill");
    dock.addPanel("spin.py", logPanel).body().add<ui::TextArea>().bind(script).setCode().addClass("fill");
    auto& swatches = dock.addPanel("Colours", logPanel).body().add<ui::Element>().addClass("swatches");
    for (const int hex : {0xe5534b, 0xd9632a, 0xe3b341, 0x57ab5a, 0x539bf5, 0x986ee2, 0xf0f2f5}) {
        const Color color(hex);
        auto& swatch = swatches.add<ui::Element>().addClass("swatch");
        char css[8];
        std::snprintf(css, sizeof(css), "#%06x", static_cast<unsigned int>(hex));
        swatch.setStyle("background", css);
        swatch.setDraggable([color] { return ui::DragData{"colour", color, "Paint"}; });
    }

    resetLayout = [&dock, original = dock.layout()] { dock.setLayout(original); };
    if (shot.empty()) dock.rememberIn(std::filesystem::temp_directory_path() / "threepp_ui_editor.json");

    auto lattice = GridHelper::create(16, 16, 0x555a63, 0x3a3e46);
    scene->add(lattice);

    // The keys that no field wanted.
    canvas.onKeyPressed([&](KeyEvent e) {
        const bool control = e.mods & 2;
        if (control && e.key == Key::Z) say(history.undo());
        else if (control && e.key == Key::Y) say(history.redo());
        else if (e.key == Key::DEL) remove(selected);
    });
    canvas.onWindowResize([&](WindowSize size) { renderer->setSize(size); });

    const auto frame = [&] {
        // A thing that was undone out of the scene is not selected any more.
        if (selected && !held(selected)) selected = nullptr;
        tree.setSelected(ui::Tree::idOf(selected));
        std::vector<Mesh*> now;
        world->traverse([&](Object3D& o) {
            if (auto* m = o.as<Mesh>(); m && materialOf(o)) now.push_back(m);
        });
        if (now != meshes) {
            meshes = std::move(now);
            meshTable.setCount(meshes.size());
            meshTable.refresh();
        }
        const auto at = std::ranges::find(meshes, selected);
        meshTable.setSelected(at == meshes.end() ? std::nullopt : std::optional(static_cast<size_t>(at - meshes.begin())));
        if (inspected != selected || (!selected && inspector.body().children().empty())) inspect();
        attic = {};
        old.clear();
        lines.setCount(log.size());
        lattice->visible = grid;
        controls.update();

        const auto view = dock.center().bounds();
        const auto all = ui.size();
        if (view.w > 0 && view.h > 0) {
            camera->aspect = view.w / view.h;
            camera->setViewOffset(view.w, view.h, -view.x, -view.y, all.w, all.h);
        }
        renderer->render(*scene, *camera);
        ui.render(*renderer);
    };

    if (!shot.empty()) {
        for (int i = 0; i < 40; ++i) {
            canvas.animateOnce([&] {
                frame();
                if (i == 39) renderer->writeFramebuffer(shot);
            });
        }
        std::cout << "wrote " << shot << std::endl;
        return 0;
    }
    canvas.animate(frame);
}
