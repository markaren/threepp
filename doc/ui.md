# The user interface

`threepp::ui` draws the interface of an application: panels, controls, readouts, labels that follow
things in the scene, and panels that stand in it. Where a three.js page lays HTML over its canvas,
a threepp program lays a `ui::Document` over its window. The elements are styled with CSS and
arranged with flexbox and grid, so what you know from the web holds here.

It is part of the library, needs no dependency and no font file, and looks the same on
`GLRenderer` and `VulkanRenderer`.

```cpp
#include <threepp/ui/ui.hpp>

Canvas canvas("Vehicle");
GLRenderer renderer(canvas);                  // or VulkanRenderer
OrbitControls controls(*camera, canvas);

ui::Document ui(canvas);
auto& panel = ui.add<ui::Panel>("Vehicle");
panel.slider("Speed", speed, 0, 10);          // float& speed
panel.checkbox("Lights", lights);             // bool& lights
panel.button("Stop", [&] { speed = 0; });

canvas.onWindowResize([&](WindowSize size) {
    camera->aspect = size.aspect();
    camera->updateProjectionMatrix();
    renderer.setSize(size);                   // the interface is as large as this
});
canvas.animate([&] {
    renderer.render(*scene, *camera);
    ui.render(renderer);                      // after the scene, every frame
});
```

In Python it is `tp.ui`, and a control is bound to an attribute:

```python
ui = tp.ui.Document(canvas)
panel = ui.add(tp.ui.Panel("Vehicle"))
panel.slider("Speed", vehicle, "speed", 0, 10)
panel.button("Stop", vehicle.stop)

def resize(width, height):
    camera.aspect = width / max(height, 1)
    camera.update_projection_matrix()
    renderer.set_size(width, height)
canvas.on_window_resize(resize)

def animate():
    renderer.render(scene, camera)
    ui.render(renderer)
canvas.animate(animate)
```

An attribute that holds an int gets ints for whole numbers. [In Python](#in-python) has the calls that differ from
the C++ ones below.

What the pointer does over the interface stays there. `OrbitControls` and your own listeners on
the canvas do not hear of it, nor of the keys while a text field is being typed in, and a drag that
began on the scene goes on undisturbed when it crosses a panel.

`examples/ui/ui_robot.cpp` is an operator's screen, `examples/ui/ui_editor.cpp` a small scene editor,
`examples/objects/plot.cpp` two live plots with the sliders of what they show, and `python/examples/ui_panel.py` a
single panel.

## Which one do I want?

| | |
|---|---|
| `TextOverlay` | A line of text in a corner, added to the scene like an object |
| `ui::Panel` | Controls for what you are working on, a line of code each |
| `ui::Dock` | The frame of an application: panels at the sides that the user resizes, moves and stacks as tabs |
| `ui::Document` with elements and CSS | An interface of your own design |
| `ui::Surface` | The same, on an object in the scene |
| `ImguiContext` | Deprecated, and goes in a later release. For Dear ImGui code meanwhile; both can be open at once |

## Coming from Dear ImGui

In ImGui the interface is code that runs every frame. Here it is made once and stays, and a control is given the
variable it is for.

```cpp
// Dear ImGui                                              // threepp::ui
ImguiFunctionalContext gui(canvas, renderer, [&] {         ui::Document ui(canvas);
    ImGui::Begin("Vehicle");                               auto& panel = ui.add<ui::Panel>("Vehicle");
    ImGui::SliderFloat("Speed", &speed, 0, 10);            panel.slider("Speed", speed, 0, 10);
    ImGui::Checkbox("Lights", &lights);                    panel.checkbox("Lights", lights);
    if (ImGui::Button("Stop")) speed = 0;                  panel.button("Stop", [&] { speed = 0; });
    ImGui::Text("%.1f fps", fps);                          panel.value("Rate", [&] { return ui::format(fps, 1) + " fps"; });
    if (docked) ImGui::Text("Docked");                     auto& note = panel.label("Docked");
    ImGui::End();
});
IOCapture capture;                                         // the pointer is kept from the scene already
capture.preventMouseEvent = [] { return ImGui::GetIO().WantCaptureMouse; };
canvas.setIOCapture(&capture);

gui.render();               // every frame                 note.setVisible(docked);    // every frame
                                                           ui.render(renderer);
```

What comes and goes with `if` in ImGui is an element that is shown and hidden here, and a list that changes is
filled again when it does (`clear()`, then `add`). For a debug window that is rewritten as you go, ImGui's way is
shorter. For an interface that has to look designed, follow things in the scene, stand in it, or be laid out for
any window, this one has the styles and the layout.

### In Python

ImGui is given a value and hands back a new one. Here a control is given the object and the name of the attribute, or a dict
and the key, and changes it itself. With `s` for the object:

| `tp.imgui`, every frame | `tp.ui`, once |
|---|---|
| `_, s.speed = slider_float("Speed", s.speed, 0, 10)` | `panel.slider("Speed", s, "speed", 0, 10)` |
| `_, s.gain = drag_float("Gain", s.gain, 0.1)` | `panel.number("Gain", s, "gain", 0.1)` |
| `_, s.lights = checkbox("Lights", s.lights)` | `panel.checkbox("Lights", s, "lights")` |
| `_, s.mode = combo("Mode", s.mode, ["Idle", "Follow"])` | `panel.select("Mode", s, "mode", ["Idle", "Follow"])` |
| `_, s.paint = color_edit3("Paint", s.paint)` | `panel.color("Paint", s, "paint")` |
| `if button("Stop"): s.stop()` | `panel.button("Stop", s.stop)` |
| `text(f"{fps:.1f} fps")` | `panel.value("Rate", lambda: f"{fps():.1f} fps")` |
| `if collapsing_header("View"):` | `view = panel.section("View")`, then `view.slider(...)` |

There are also `panel.text_field("Name", s, "name")` and `panel.vector("Position", mesh, "position")`.

`panel.checkbox("Lights", s.lights)` is allowed too, but it is another thing: a control with a first value and no variable. It
changes nothing of yours. Read its `value`, or give it `on_change`.

The names are those of the C++ with underscores. Where C++ has a chain of setters or an enum, Python has arguments and
words:

```python
panel = ui.add(tp.ui.Panel("Vehicle", movable=True, resizable=True, collapsible=True))
panel.slider("Speed", vehicle, "speed", 0, 10, on_change=lambda v: print(v))

dock = ui.add(tp.ui.Dock())
joints = dock.add_panel("Joints")                          # "left"; also "right", "bottom", or None to float
errors = dock.add_panel("Tracking error", "bottom")
errors.plot(y_label="error [mm]", window=10).set_style("flex: 1")
log = dock.add_panel("Log", onto=errors)                   # a tab behind it
dock.set_side_size("bottom", 240)
dock.remember_in("layout.json")
```

## Panels

`Panel` and `Section` have a method per kind of row. Each returns the control.

```cpp
auto& view = panel.section("View");                        // folds
view.color("Paint", material->color);
view.select("Mode", mode, {"Idle", "Follow", "Dock"});     // int& mode
view.number("Gain", gain, 0.01);
view.value("Frame", [&] { return ui::format(ms, 1) + " ms"; });   // asked every frame
panel.setResizable();                                      // by its edges
```

A panel with a title that floats on the root is moved by its title and folded by the arrow in it, or by a double
click on the title, as a window is. `setMovable(false)` and `setCollapsible(false)` keep it where and as it is; in
Python, `tp.ui.Panel("Title", movable=False, collapsible=False)`. Panels in a dock are the dock's to move and fold.

A control given a variable shows it as it is every frame and writes what the user chooses. The
variable has to outlive the control. To go through functions instead, give the control a pair:

```cpp
auto joint = std::make_shared<ui::Slider>(-170.f, 170.f, 0.f);
joint->bind({[&] { return robot->getJointValue(0, true); },
             [&](float v) { robot->setJointValue(0, v, true); }});
panel.row("Axis 1", joint);
```

`onChange` hears what the user does and never what the program sets.

A variable that is beyond the range of its slider or number is shown as it is, with the thumb at that end. It is left alone
until the user chooses something, which is in the range. In Python a slider goes from 0 to 1 unless it is given a range.

An `int&` gives a slider that moves in whole steps. A slider can also take a `Binding<float>`, which is how a value of another
type, or one behind a setter, gets one:

```cpp
panel.slider("Count", count, 1, 64);                       // int& count
panel.slider("Segments", {[&] { return float(segments); },
                          [&](float v) { segments = unsigned(v); }}, 1, 64, 1);
panel.slider("Density", density, 0.0001f, 0.1f).setLogarithmic();   // or logarithmic=True in Python
```

A logarithmic slider gives each tenfold of the range the same length. One that starts at 0 begins its scale at a
thousandth of the range.

The number of a slider, and a `NumberField`, read as they are formatted, printf's way or by a function that may give a
word. Typed in, it is the number alone, and "2.5 m/s" typed is 2.5. `ui::format(v, "%.1f m/s")` is the same for a
`value` row. A progress bar carries words the same way and is then tall enough for them:

```cpp
panel.slider("Speed", speed, 0, 20).setFormat("%.1f m/s");
panel.slider("Hold level", level, 0, 3).setFormat([](double v) { return v == 0 ? std::string("by distance") : ui::format(v, 0); });
auto bar = std::make_shared<ui::Progress>();
bar->bind([&] { return u / 12.f; }).bindText([&] { return ui::format(u, "%+.1f V"); });
panel.row("Voltage", bar);
```

```python
panel.slider("Speed", car, "speed", 0, 20, format="%.1f m/s")
panel.row("Voltage", tp.ui.Progress().bind(lambda: u / 12).bind_text(lambda: f"{u:+.1f} V"))
```

A name too long for its row ends in "…", as a dropdown's choice does, and shows all of itself when the pointer rests
on it.

### The renderer's settings

`ui::RendererSettings` is a section with the frame time over it and every setting of the renderer inside: tone mapping and
exposure, and on Vulkan also the fast mode, resolution and upscaling, lighting, the physical camera, effects, timings
and debug views. It sees which renderer it was given. With the scene, its height fog (`Scene::heightFog`) is there too.

```cpp
panel.body().add<ui::RendererSettings>(renderer, *scene);  // folded; (renderer, *scene, "Title", true) opens it
```

```python
panel.body.add(tp.ui.RendererSettings(renderer, scene=scene))
```

### Plots

For charts of every kind, with zoom, readout and files, put a figure into the panel: `panel.body().add<plot::View>(fig)`,
see [plot.md](plot.md). What follows is the plain line plot.

`ui::Plot` is threepp's `Plot` in a panel: the same options and series, laid out for the size the element
gets, in the font and colours of the interface.

```cpp
auto& plot = panel.plot({.yLabel = "speed [m/s]", .window = 10});
const auto wanted = plot.addSeries("wanted"), measured = plot.addSeries("measured");
measured->add(time, speed);                                // every sample
plot.plot()->setYLimits(0, 12);
```

In Python: `panel.plot(y_label="speed [m/s]", window=10)`, `plot.add_series("wanted")`. It is as large as its
options say until its style gives it a size, and `flex: 1` has it fill the panel. A `Plot` that stands in the scene or
in a `PlotOverlay` can be shown here as well: `ui.add<ui::Plot>(plot)`.

Where there is room for the shape of a signal and nothing else, `panel.sparkline("Load").push(load)` draws its
last values as a bare line.

## Undo

Every way to change something with a control is an *edit*: one drag, one text typed, one key held down. An element
hears of those of everything in it, so one handler on an inspector is enough for all the fields it will ever have:

```cpp
State before;
inspector.onEdit([&] { before = stateOf(object); },        // nothing has been written yet
                 [&] { history.push(before, stateOf(object)); });
```

Text fields have undo of their own while they are being typed in, and Escape takes back what was typed.

A number is dragged sideways (with Shift ten times as fast, with Alt a tenth), clicked to type it, or stepped with the arrow
keys. One typed beyond its range becomes the end of it. `panel.vector("Position", mesh->position)` is three of them.

## Menus and dialogs

```cpp
auto& bar = ui.add<ui::MenuBar>();
bar.menu("File", [&](ui::Menu& m) {
    m.item("Open...", [&] { open(); }, "Ctrl+O");
    m.submenu("Open recent", [&](ui::Menu& m) {
        for (const auto& f : recent) m.item(f, [&, f] { open(f); });
    });
    m.separator();
    m.item("Save", [&] { save(); }, "Ctrl+S").setDisabled(!changed);
    m.check("Show grid", grid);                            // bool& grid
});
element.setContextMenu([&](ui::Menu& m) { ... });          // the right mouse button
ui.openMenu([&](ui::Menu& m) { ... });                     // where the pointer is: for a click in the scene
```

A menu is filled each time it opens, so it says what is so at that moment. The shortcut is only shown: the keys are the
application's, and its key listeners hear those that the interface has no use for.

A dialog keeps everything else from being used until it is answered. It is a panel, and can be filled as any:

```cpp
auto& d = ui.openDialog("Unsaved changes");
d.label("Save the changes to scene.json?");
d.action("Save", [&] { save(); }, true);                   // what Enter does
d.action("Discard", [&] { discard(); });
d.action("Cancel");                                        // and Escape
```

### Choosing a file

`FileDialog` is a dialog of folders and files, to open one or to save one:

```cpp
ui::FileDialog::open(ui, "Load preset", {.extensions = {".json"}},
                     [&](const std::filesystem::path& file) { load(file); });
ui::FileDialog::open(ui, "Save preset", {.mode = ui::FileDialog::Mode::Save, .extensions = {".json"}, .name = "alpine"},
                     [&](const std::filesystem::path& file) { save(file); });
```

```python
ui.open_file_dialog("Load preset", load, extensions=[".json"])            # load(path): a pathlib.Path
ui.open_file_dialog("Save preset", save, save=True, extensions=[".json"], name="alpine")
```

The folders of the path are buttons along the top, after the drive on Windows. The files are in a table that sorts
by name, size or date, folders first until it is sorted. A double click or Enter goes into a folder or takes a file;
Backspace goes up. A name or a path typed below does the same, and "alpine" finds alpine.json. Saving adds the first
extension to a name without one and asks before it replaces a file. The list beside the name shows every file when
asked. It begins in `.folder`, else where the last one was left, else the working directory; given a file, it begins
in its folder with the file chosen. `FileDialog::list(folder, extensions, hidden, error)` is the listing on its own.

In a browser the files listed are the page's own, in its memory, and gone when the page closes. Opening there has
"Upload from your computer...", which copies the visitor's files into the folder shown; a single file of the kind
asked for is opened at once, and of several (a .gltf with its .bin) the first that fits is chosen. A file that the
function given to a Save dialog writes before it returns is then downloaded to the visitor. A program that writes it
later hands it over with `threepp::web::offerDownload(file)` (`threepp/utils/WebDownload.hpp`).

### Over Dear ImGui

ImGui draws last, so a menu that opens over one of its windows would end up beneath it. Ask for what lies over everything
(menus, the lists of dropdowns, dialogs, tooltips, what is being dragged) to be drawn apart, and draw that after ImGui:

```cpp
ui.setPopupsApart(true);

canvas.animate([&] {
    renderer.render(scene, camera);
    ui.render(renderer);
    imgui.render();
    ui.renderPopups(renderer);
});
```

This is only the drawing. Both hear every press, so while `ui.popup()` is open, put an ImGui window without content over
all of it: `apps/editor/NativeUi.cpp` does.

## Trees, lists and pages of text

Of a list and a tree only the rows that are seen exist, however many there are.

```cpp
auto& tree = panel.body().add<ui::Tree>();
tree.setChildren([&](ui::Tree::Id id) { return childrenOf(id); });        // 0: the outermost
tree.setRow([&](ui::Tree::Id id, ui::Tree::Row& row) { row.text = nameOf(id); row.icon = iconOf(id); });
tree.onSelect([&](ui::Tree::Id id) { select(id); });
tree.onRename([&](ui::Tree::Id id, const std::string& name) { rename(id, name); });   // F2
tree.setMovable([&](ui::Tree::Id what, ui::Tree::Id onto) { move(what, onto); });     // by dragging
tree.setMenu([&](ui::Tree::Id id, ui::Menu& m) { ... });

auto& log = panel.body().add<ui::List>(0, [&](size_t i, ui::Element& row) { row.add<ui::Label>(lines[i]); });
log.setFollowing(true);                                    // stays at the end
log.setCount(lines.size());                                // when there are more
```

The tree keeps no copy of what it shows: it asks for the children of what is open, every frame, so it is never behind. An
`Id` is any number that tells one thing from another, `Tree::idOf(pointer)` for an address. In Python the nodes are your
objects: `tp.ui.Tree(children, row)`.

`tree.setMultiple(true)` lets several be selected: Control and a press adds one or takes it away, Shift with a press or the
arrows takes a range. `onSelection()` then gives them all, the one chosen last at the end, which is also `selected()` and has the
class `ui-current`. (C++ only.)

`TextArea` is for text of many lines, and `setCode()` makes it one for a program: a font of one width (`font-family:
monospace`, JetBrains Mono), line numbers, and Tab to indent. Give all of these a height, or `flex: 1`.

## Tables

```cpp
auto& table = panel.body().add<ui::Table>();
table.addColumn("Sensor", [&](size_t i) { return sensors[i].name; });
table.addColumn("Rate [Hz]", [&](size_t i) { return sensors[i].rate; }, 1);       // a number, with one decimal
table.addColumn("State", [&](size_t i) { return sensors[i].state; }).setClass([&](size_t i) { return sensors[i].late ? "late" : ""; });
table.setCount(sensors.size());                            // when there are more
table.onSelect([&](size_t i) { show(sensors[i]); });
```

A press on the name of a column sorts by it, the next one the other way, and the third goes back to the order of the
program. Numbers in a text count as numbers, so `Axis 2` comes before `Axis 10`. The border behind a name is dragged to make
the column wider, and a double click there fits it to what is in it. Columns that are wider than the table together are
scrolled sideways, with Shift and the wheel too. Control+C copies the rows that are selected, as a spreadsheet takes them.

A row goes by its number in your data, wherever it is shown. The columns are asked every frame for the rows that are
seen, so values that change are up to date, but the rows do not change places under the pointer: `refresh()` sorts and
filters anew. `setFilter(...)` shows some of the rows, for a search field say. `setMultiple(true)` lets several be selected.

A column is as wide as its first rows need, unless it has a `setWidth()`. The room that is left goes to those with a
`setGrow()`, or to the first one of text. `setContent(...)` puts something of your own into a cell, a button or a progress:

```cpp
table.addColumn("", [](size_t) { return ""; }).setContent([&](size_t i, ui::Element& cell) {
    cell.add<ui::Button>("Restart").onClick([&, i] { sensors[i].restart(); });
});
```

For the stylesheet a table is a `head` of `heading`s and an `entry` for each row with `cell`s in it, as in
`table > entry > cell.late { color: var(--danger) }`. `setRowClass(...)` gives classes to a row, and every other one
has `ui-odd`.

In Python the rows are the items of a list, and a column is the name of an attribute, or a function of an item:

```python
table = panel.body.add(tp.ui.Table(sensors))               # follows the list as it changes
table.add_column("Sensor", "name")
table.add_column("Rate [Hz]", "rate", decimals=1)
table.add_column("State", lambda s: s.state.upper(), class_name=lambda s: "late" if s.late else "")
table.on_select(show)                                      # show(sensor)
```

## Dragging things

```cpp
thumbnail.setDraggable([&] { return ui::DragData{"texture", path, name}; });
slot.onDrop("texture", [&](const ui::DragData& d) { use(std::any_cast<std::string>(d.value)); });
ui.onDropInScene([&](const ui::DragData& d) { ... });      // at ui.pointer()
canvas.onDrop([&](const std::vector<std::string>& files) { ui.drop({"texture", files[0], ""}); });   // from the desktop
```

A tree's things can be dropped elsewhere too, as the kind that `setMovable` was given.

## Docked panels

```cpp
auto& dock = ui.add<ui::Dock>();                           // fills what it is in
auto& joints = dock.addPanel("Joints");                    // at the left
auto& errors = dock.addPanel("Tracking error", ui::Dock::Side::Bottom);
errors.plot({.yLabel = "error [mm]", .window = 10}).setStyle("flex: 1");
auto& log = dock.addPanel("Log", errors);                  // a tab behind "Tracking error"
dock.setSideSize(ui::Dock::Side::Bottom, 240);
dock.rememberIn("layout.json");                            // as the user left it, the next time too
...
const auto view = dock.center().bounds();                  // what the panels leave
```

The user drags the border between two panels, or between a side and the view, and a double click on it goes back
to the size it had. A panel is dragged by its title to another place, another side, or into the open, where it
floats and is resized by its edges. A double click on the title folds it. A side with no panel in it takes no room.
From the program, `dock.dock(panel, side, index)` and `dock.undock(panel, {x, y})` do the same.
In a smaller window the sides give way to the view, down to their `min-width`, and a floating panel stays in reach.

Dropped on the middle of another panel, or on its title, a panel shares the place of that one, and each has a tab.
One that floats takes others by its title only. A tab is dragged along the bar to change the order, and off it to
take the panel out; the empty part of the bar moves all of them. `dock.dock(panel, onto)` does it from the program,
`dock.select(panel)` brings one to the front, and `dock.sharing(panel)` are those in its place. What is hidden with
`setVisible(false)` has no tab meanwhile. What a panel has in its title besides the text is not seen in a tab.

`rememberIn(file)` arranges the panels as they were when the program last ran, and writes the file when the user has
changed something. Call it when the panels are there. To keep the layout elsewhere, or to have several:

```cpp
const auto original = dock.layout();                       // text, before rememberIn()
dock.rememberIn(settingsFolder / "layout.json");
menu.item("Reset the layout", [&] { dock.setLayout(original); });
```

It has the side, the order, the tabs, the sizes, what floats where and what is folded; not which panels are hidden.
A panel goes by its `id()`, or by its title if it has none: give it an id if the title changes, or if two have the same.
One that the file does not know, after an update say, stays where the program put it.

The border is an element of its own. In any row or column, `ui::Divider` between two elements lets the user resize
them: the one that does not grow if there is one, else both. It stops at their `min-width` or `min-height`.

## Elements and CSS

Everything is an `Element`: a box with a style, text or children, and handlers.

```cpp
ui.addStyleSheet(R"(
    .bar { display: flex; align-items: center; gap: 12px; height: 44px; padding: 0 14px; background: var(--background) }
    .bar > .state { margin-left: auto; color: var(--ok) }
    .bar.alarm > .state { color: var(--danger) }
)");
auto& bar = ui.add<ui::Element>();
bar.addClass("bar");
bar.add<ui::Label>("Cell 4");
bar.add<ui::Label>("Running").addClass("state");
...
bar.setClass("alarm", fault);
```

The root fills the window and is a column, so a fixed frame is bars of a set height and a middle with
`flex: 1`. `element.bounds()` is where an element came to lie, which is how the 3D
picture can be centred in the space a frame leaves it (`camera.setViewOffset`, see `ui_robot`).

Or write it as HTML, and find the elements by their id:

```cpp
ui.load(R"(
    <style> #hud { position: absolute; left: 24px; bottom: 24px; gap: 8px } </style>
    <div id="hud">
        <h2 id="speed">0 km/h</h2>
        <input id="gain" type="range" min="0" max="2" value="1">
        <button id="brake" class="danger">Brake</button>
    </div>)");
ui.find("brake")->onClick([&] { vehicle.brake(); });
ui.find<ui::Slider>("gain")->bind(gain);
```

`Markup.hpp` lists the elements and attributes it knows.

### What the stylesheets understand

- **Selectors**: type, `.class`, `#id`, `*`, `:hover`, `:active`, `:focus`, `:focus-visible`,
  `:disabled`, `:checked`, `:first-child`, `:last-child`, `:root`; descendant (`a b`), child
  (`a > b`) and lists (`a, b`). Specificity and order decide as in CSS.
- **Variables**: `--name: value` on any rule, inherited, read with `var(--name)` or
  `var(--name, fallback)`.
- Rules that begin with `@` are left out, with all that is in them.
- **Units**: `px` (or none), `%`, `em`, `rem`, `vw`, `vh`, `auto`.
- **Colours**: `#rgb` to `#rrggbbaa`, `rgb()`, `rgba()`, `hsl()`, `color-mix(in srgb, var(--accent) 35%, transparent)`,
  `transparent`, `currentColor`, the names of CSS.

| | Properties |
|---|---|
| Layout | `display` (`block` `flex` `grid` `none`), `flex-direction`, `flex-wrap`, `justify-content`, `align-items`, `align-self`, `flex`, `flex-grow`, `flex-shrink`, `flex-basis`, `gap`, `row-gap`, `column-gap`, `grid-template-columns`, `grid-column: span n` |
| Box | `width`, `height`, `min-` and `max-` of both, `margin`, `padding`, `border`, `border-width`, `border-color` and each side of them (`border-left`, `border-left-color`), `position` (`absolute`, `sticky` with a `top`, or neither), `top` `right` `bottom` `left` `inset`, `overflow` (`hidden`; `auto` scrolls up and down), `overflow-x` (`auto` scrolls sideways too), `z-index` |
| Text | `color`, `font-size`, `font-weight` (regular or bold), `font-family`, `line-height`, `letter-spacing`, `text-align`, `text-transform: uppercase`, `white-space: nowrap`, `text-overflow: ellipsis` |
| Looks | `background` (a colour or a `linear-gradient` of two, from one end to the other), `border-radius`, `box-shadow` (one), `opacity`, `translate`, `transition` (a time), `cursor`, `pointer-events` |

A property or value it does not know is reported in the log, once.

Where it differs from a browser:

- Every size is a border-box size.
- `display: block` is a flex column: `gap`, `align-items` and `justify-content` work in it. An
  element in it that has a height of its own, or hides or scrolls what is too much, shrinks when the
  block is given less height than it needs, unless it has `flex-shrink: 0` or the block scrolls. Between auto margins an element has the size of its content, or its `max-width`.
- An absolutely placed element is placed in its parent, whatever the parent's `position`. It is drawn
  in its turn among the parent's children, unless a `z-index` lifts it, and stays where it is when
  the parent is scrolled.
- `position: sticky` keeps an element at its `top` while its parent is scrolled down, and only its parent.
- A border without a colour has the colour of the text.
- Only a row wraps: `flex-wrap` does nothing in a column. Its lines share the height it has, as with
  `align-content: stretch`.
- `opacity` fades each thing in an element by itself, so one shows through another in front of it.
- Of two stylesheets the one added later wins, whatever the specificity; within one it decides.
- A box that only arranges others lets the pointer through to the scene. An element stops it when it
  can be seen or has a handler for it; `pointer-events: all` and `none` overrule that.
- `transition` takes one time, for colours, opacity, shadow and `translate`.

### The theme

The default look is dark and is made of variables on `:root`, which you can set for the document or
for a part of it:

```cpp
ui.setVariable("--accent", "#e2702a");
ui.addStyleSheet(ui::lightTheme());
```

`--background` (docked frames), `--surface` (floating panels), `--raised` (menus), `--control` with
`-hover` and `-active`, `--field`, `--line`, `--text`, `--muted`, `--accent` with `-hover` and
`-text`, `--danger`, `--warning`, `--ok`, `--radius`, `--shadow`.

A control is an element named after it (`slider`, `checkbox`, `select`, `input`, `panel`, `tabs`, ...) and is restyled
as any other. The parts it is made of have classes that begin with `ui-`, `slider > .ui-thumb` or `panel > .ui-title` say,
so a plain name is always yours. `primary`, `danger` and `flat` are there for a button, `muted` and `caption` for text.

Text is Roboto. `ui.addFont("Inter", *FontLoader().load("Inter.ttf"))` names another for
`font-family`, which takes the first of its list that there is: `font-family: Inter, monospace`.

## Labels that follow the scene

```cpp
auto& tag = ui.add<ui::Label>("Pump 2");
tag.setStyle("padding: 4px 8px; background: var(--surface); translate: -50% -100%");
ui.anchor(tag, pump, *camera, {0, 0.4f, 0});
```

The element's centre goes to the object, to a point, or to where a function says; `translate` moves
it from there. It goes behind the panels of the interface, unless a `z-index` lifts it. It is hidden
behind the camera, and not behind other objects.

## Panels in the scene

```cpp
ui::Surface screen(320, 240);                 // UI units
screen.ui().add<ui::Button>("Start").onClick([&] { start(); });
screen.mesh()->scale.setScalar(0.4f);         // it is 1 wide
cabinet->add(screen.mesh());
screen.usePointer(canvas, *camera, {robot.get()});   // the robot can be in the way

canvas.animate([&] {
    screen.update(dt);
    ...
});
```

It is drawn on the CPU into an ordinary texture, when something in it has changed, so the path
tracer, mirrors and a `CameraSensor` see it too. `screen.texture()` goes on any material.
`VulkanRenderer` tone-maps it with the rest of the scene, so under ACES its colours come out with more
contrast than `GLRenderer` shows them with.

## Pictures and icons

`ImageView` shows a texture or an SVG, and `<img src="...">` a file of either kind. An SVG is drawn at the size it is
shown, on the CPU, so that an icon is sharp at 16 pixels and at 160.

```cpp
const auto save = ui::Svg::load("icons/save.svg");         // or Svg::parse("<svg ...>")
auto& button = panel.button("", [&] { store(); });
button.add<ui::ImageView>(save).setStyle("width: 18px");
button.add<ui::Label>("Save");
```

In markup it can be written out: `<button><svg viewBox="0 0 24 24" width="18">...</svg>Save</button>`. In Python it is
`tp.ui.ImageView(tp.ui.Svg.load("icons/save.svg"))`.

What the file draws in `currentColor`, and what it gives no colour at all, has the colour of the text (in a browser the
latter is black), so an icon follows the theme, `:hover` and `:disabled` with the label next to it. Other colours stay.

Paths, basic shapes, strokes, groups, transforms, `<use>`, `<style>` and opacity are drawn. A gradient is drawn in its
average colour. Text, pictures, clipping, masks, filters, patterns and dashes are left out. The log says when a file has
gradients, text, pictures, masks or filters. `svg->texture(512, 512)` gives the picture for a material.

## Widgets of your own

`Drawing` takes a function that draws. For more, derive from `Element`:

```cpp
class Gauge: public ui::Element {
public:
    Gauge(): Element("gauge") {}               // `gauge { ... }` in a stylesheet
    void set(float v) {
        value_ = v;
        markForPaint();
    }
    ui::Size measure(float) override { return {80, 80}; }
    void paint(ui::Painter& p, const ui::Rect& r) override {
        p.arc(r.center(), r.w / 2, 6, 2.36f, 7.07f, ui::Rgba::hex(0x3a3f48));
        p.arc(r.center(), r.w / 2, 6, 2.36f, 2.36f + 4.71f * value_, style().looks.color);
    }
private:
    float value_{0};
};
```

`handle(InputEvent&)` sees the pointer and the keys; `takesText()` says that the keys are typing.

## Good to know

- **Cost.** An interface at rest is not laid out or painted again; its last list is drawn as it is.
  `ui.stats()` says what the last second took.
- **Sizes** are in UI units. One is a pixel, or 1.5 on a display that Windows scales by 150 %.
  `setScale(1)` pins it, and a headless canvas always has 1.
- **Vulkan** draws the interface into the frame `render()` left open, so both calls go inside
  `canvas.animate`, and before a `readRGBPixels()` that is to show it. On a headless canvas they also
  work outside it.
- **Keys.** A button last used with the pointer does not answer to the space bar, which may well be
  the scene's. Tab moves between controls once one of them has the keyboard, and Escape gives it back.
  While a field, a menu or a dialog has the keyboard, `canvas.isKeyDown()` says no key is down, so WASD
  typed into a panel does not drive the scene; `isKeyHeld()` is the key itself, for an input layer.
- **Films.** `ui.render(renderer, dt)` runs transitions at the pace of the film.
- **Tests.** `ui::Document(width, height)` needs no window: give it `pointerMove`, `pointerDown`,
  `key` and `text`, and look at the elements, or at `update(0).rasterize(...)`.

Not there: text in several styles on one line, rich text and text to select outside a field,
right-to-left scripts, kerning, `@media` and keyframe animations.
