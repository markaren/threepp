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

def animate():
    renderer.render(scene, camera)
    ui.render(renderer)
canvas.animate(animate)
```

What the pointer does over the interface stays there. `OrbitControls` and your own listeners on
the canvas do not hear of it, nor of the keys while a text field is being typed in, and a drag that
began on the scene goes on undisturbed when it crosses a panel.

`examples/ui/ui_robot.cpp` is a whole operator's screen; `python/examples/ui_panel.py` a small one.

## Which one do I want?

| | |
|---|---|
| `TextOverlay` | A line of text in a corner, added to the scene like an object |
| `ui::Panel` | Controls for what you are working on, a line of code each |
| `ui::Document` with elements and CSS | The interface of an application |
| `ui::Surface` | The same, on an object in the scene |
| `ImguiContext` | You have Dear ImGui code, or want its immediate mode. Both can be open at once |

## Panels

`Panel` and `Section` have a method per kind of row. Each returns the control.

```cpp
auto& view = panel.section("View");                        // folds
view.color("Paint", material->color);
view.select("Mode", mode, {"Idle", "Follow", "Dock"});     // int& mode
view.number("Gain", gain, 0.01);
view.value("Frame", [&] { return ui::format(ms, 1) + " ms"; });   // asked every frame
auto& plot = view.plot("Depth");
plot.push(depth);                                          // every frame
panel.setMovable().setCollapsible();
```

A control given a variable shows it as it is every frame and writes what the user chooses. The
variable has to outlive the control. To go through functions instead, give the control a pair:

```cpp
auto joint = std::make_shared<ui::Slider>(-170.f, 170.f, 0.f);
joint->bind({[&] { return robot->getJointValue(0, true); },
             [&](float v) { robot->setJointValue(0, v, true); }});
panel.row("Axis 1", joint);
```

`onChange` hears what the user does and never what the program sets.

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

The root fills the window and is a column, so a docked application frame is bars of fixed height
and a middle with `flex: 1`. `element.bounds()` is where an element came to lie, which is how the 3D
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
- **Units**: `px` (or none), `%`, `em`, `rem`, `vw`, `vh`, `auto`.
- **Colours**: `#rgb` to `#rrggbbaa`, `rgb()`, `rgba()`, `hsl()`, `transparent`, the common names.

| | Properties |
|---|---|
| Layout | `display` (`block` `flex` `grid` `none`), `flex-direction`, `flex-wrap`, `justify-content`, `align-items`, `align-self`, `flex`, `flex-grow`, `flex-shrink`, `flex-basis`, `gap`, `row-gap`, `column-gap`, `grid-template-columns`, `grid-column: span n` |
| Box | `width`, `height`, `min-` and `max-` of both, `margin`, `padding`, `border`, `border-width`, `border-color` and each side of them, `position` (`absolute` or not), `top` `right` `bottom` `left` `inset`, `overflow` (`hidden`; `auto` scrolls up and down), `z-index` |
| Text | `color`, `font-size`, `font-weight` (regular or bold), `font-family`, `line-height`, `letter-spacing`, `text-align`, `text-transform: uppercase`, `white-space: nowrap`, `text-overflow: ellipsis` |
| Looks | `background` (a colour or a `linear-gradient` of two), `border-radius`, `box-shadow` (one), `opacity`, `translate`, `transition` (a time), `cursor`, `pointer-events` |

A property or value it does not know is reported in the log, once.

Where it differs from a browser:

- Every size is a border-box size.
- An absolutely placed element is placed in its parent, whatever the parent's `position`.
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

Text is Roboto. `ui.addFont("Inter", *FontLoader().load("Inter.ttf"))` names another for
`font-family`.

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
- **Films.** `ui.render(renderer, dt)` runs transitions at the pace of the film.
- **Tests.** `ui::Document(width, height)` needs no window: give it `pointerMove`, `pointerDown`,
  `key` and `text`, and look at the elements, or at `update(0).rasterize(...)`.

Not there: text in several styles on one line, rich text and text to select outside a field,
right-to-left scripts, kerning, `@media`, keyframe animations, and scrolling sideways.
