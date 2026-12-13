"""threepp.ui, the native user interface. Most of it needs no window: a Document made
with a size is given its input by hand and draws on the CPU."""
import gc
import sys
import weakref

import numpy as np
import pytest

import threepp as tp


class Vehicle:
    def __init__(self):
        self.speed = 2.0
        self.lights = False
        self.mode = 0
        self.name = "Otter"
        self.paint = tp.Color(0xff0000)


def center(element):
    x, y, w, h = element.bounds
    return x + w / 2, y + h / 2


def test_bound_to_attributes_and_dict_entries():
    ui = tp.ui.Document(400, 600)
    v, settings = Vehicle(), {"gain": 0.5}
    panel = ui.add(tp.ui.Panel("Vehicle"))
    heard = []
    speed = panel.slider("Speed", v, "speed", 0, 10, step=0.5, on_change=heard.append)
    lights = panel.checkbox("Lights", v, "lights")
    mode = panel.select("Mode", v, "mode", options=["Idle", "Dock"])
    name = panel.text_field("Name", v, "name")
    paint = panel.color("Paint", v, "paint")
    gain = panel.number("Gain", settings, "gain", step=0.1)
    ui.update()
    assert (speed.value, lights.value, mode.index, name.text, gain.value) == (2.0, False, 0, "Otter", 0.5)

    x, y, w, h = speed.bounds
    ui.click(x + w - 1, y + h / 2)
    assert v.speed == 10.0 and heard == [10.0]
    ui.click(*center(lights.children[0]))
    assert v.lights is True

    v.speed, v.mode, v.paint = 3.0, 1, tp.Color(0x00ff00)
    ui.update()
    assert speed.value == 3.0 and mode.index == 1 and mode.text == "Dock"
    assert paint.value.get_hex() == 0x00ff00
    assert heard == [10.0]  # what the program sets is not a change by the user

    name.focus()
    assert ui.wants_keyboard
    name.select_all()
    assert ui.type_text("Måne") and v.name == "Måne"
    gain.focus()
    ui.press_key("UP")
    assert settings["gain"] == pytest.approx(0.6)


def test_a_value_with_a_handler():
    ui = tp.ui.Document(400, 300)
    heard = []
    box = ui.add(tp.ui.Fields()).checkbox("On", True, on_change=heard.append)
    ui.update()
    ui.click(*center(box.children[0]))
    assert heard == [False] and box.value is False


def test_events_bubble_and_can_be_stopped():
    ui = tp.ui.Document(400, 300)
    outer = ui.add(tp.ui.Element()).set_style("padding: 20px; background: black")
    inner = outer.add(tp.ui.Element()).set_style("height: 40px; background: white")
    seen = []
    outer.on("click", lambda e: seen.append(("outer", e.target is inner, e.position)))
    stop = inner.on("click", lambda e: (seen.append("inner"), e.stop_propagation()))
    ui.update()
    ui.click(30, 30)
    inner.off(stop)
    ui.click(30, 30)
    assert seen == ["inner", ("outer", True, (30.0, 30.0))]
    with pytest.raises(ValueError, match="pointerdown"):
        inner.on("tap", lambda e: None)


def test_elements_keep_their_python_identity():
    ui = tp.ui.Document(400, 300)
    button = ui.add(tp.ui.Button("Go"))
    button.id = "go"
    assert ui.find("go") is button and isinstance(ui.find("go"), tp.ui.Button)
    ui.load('<div id="hud"><input id="gain" type="range" max="2" value="1.5"><p>text</p></div>')
    assert isinstance(ui.find("gain"), tp.ui.Slider) and ui.find("gain").value == 1.5
    assert ui.find("nothing") is None
    button.remove()
    assert button.parent is None and ui.find("go") is None


def test_an_error_in_a_handler_is_reported_and_goes_no_further(monkeypatch):
    reported = []
    monkeypatch.setattr(sys, "unraisablehook", lambda u: reported.append(u.exc_type))
    ui = tp.ui.Document(400, 300)

    def fail(*_):
        raise KeyError("oops")

    button = ui.add(tp.ui.Button("Go", fail))
    ui.add(tp.ui.Label(fail))
    ui.add(tp.ui.Drawing(fail)).set_style("height: 20px")
    ui.update()
    assert reported == [KeyError, KeyError]
    ui.click(*center(button))
    assert reported == [KeyError] * 3


def test_picture_and_style():
    ui = tp.ui.Document(100, 60, scale=2)
    assert ui.size == (100, 60)
    ui.set_variable("--accent", "#00ff00")
    ui.add_style_sheet(".mark { background: var(--accent); width: 50px; height: 60px }")
    ui.add(tp.ui.Element()).add_class("mark")
    picture = ui.picture(background="#0000ff")
    assert picture.shape == (120, 200, 4) and picture.dtype == np.uint8
    assert tuple(picture[60, 50]) == (0, 255, 0, 255)
    assert tuple(picture[60, 150]) == (0, 0, 255, 255)


def test_a_drawing_draws_and_its_painter_ends_with_it():
    ui = tp.ui.Document(100, 100)
    kept = []

    def draw(painter, rect):
        x, y, w, h = rect
        painter.fill(rect, 0xff0000)
        painter.line((x, y), (x + w, y + h), 4, "white")
        assert painter.text("12", (x + 4, y + h - 4), 14, (0, 1, 0)) > x + 4
        kept.append(painter)

    ui.add(tp.ui.Drawing(draw)).set_style("height: 100px")
    picture = ui.picture()
    assert tuple(picture[10, 80][:3]) == (255, 0, 0) and tuple(picture[50, 50][:3]) == (255, 255, 255)
    with pytest.raises(RuntimeError, match="only inside"):
        kept[0].fill((0, 0, 1, 1), 0)


def test_anchored_to_an_object():
    ui = tp.ui.Document(400, 200)
    camera = tp.PerspectiveCamera(90, 2.0, 0.1, 100)
    camera.position.z = 10
    camera.update_matrix_world()
    node = tp.Group()
    node.position.x = 5
    tag = ui.add(tp.ui.Element()).set_style("width: 40px; height: 20px; background: black")
    ui.anchor(tag, node, camera)
    ui.update()
    assert center(tag) == pytest.approx((250, 100), abs=1)
    where = [tp.Vector3(0, 5, 0)]
    ui.anchor(tag, lambda: where[0], camera)
    ui.update()
    assert center(tag) == pytest.approx((200, 50), abs=1)
    where[0] = None
    ui.update()
    assert ui.element_at(200, 50) is None


def test_a_plot_is_the_plot_of_threepp():
    ui = tp.ui.Document(400, 300)
    plot = ui.add(tp.ui.Panel()).plot("Speed", y_label="mm/s", window=5)
    series = plot.add_series("tool", color=0xff0000)
    assert isinstance(plot, tp.ui.Plot) and isinstance(plot.plot, tp.Plot) and isinstance(series, tp.Plot.Series)
    before = ui.picture()
    for i in range(50):
        series.add(i * 0.1, i)
    after = ui.picture()
    red = (after[..., 0] > 200) & (after[..., 1] < 60)
    assert red.sum() > 100 and (before != after).any()
    assert plot.plot.y_limits()[1] >= 49
    # The same samples in two places.
    assert len(tp.ui.Plot(plot.plot).plot.series) == 1
    with pytest.raises(TypeError):
        tp.ui.Plot(None)


def test_an_svg_has_the_colour_of_the_text(tmp_path):
    text = '<svg viewBox="0 0 2 1"><rect width="1" height="1"/><rect x="1" width="1" height="1" fill="#0000ff"/></svg>'
    (tmp_path / "mark.SVG").write_text(text)
    svg = tp.ui.Svg.load(tmp_path / "mark.SVG")
    assert (svg.width, svg.height, svg.in_text_color) == (2, 1, False)
    ui = tp.ui.Document(100, 100)
    ui.add_style_sheet("root { color: #ff0000 }")
    ui.add(tp.ui.ImageView(svg)).set_style("width: 100px")
    ui.load(f'<img src="{(tmp_path / "mark.SVG").as_posix()}" style="width: 100px">')
    picture = ui.picture()
    for y in (25, 75):
        assert tuple(picture[y, 25]) == (255, 0, 0, 255) and tuple(picture[y, 75]) == (0, 0, 255, 255)
    assert isinstance(svg.texture(64, 32, "#00ff00"), tp.Texture)
    assert tp.ui.Svg.parse("nothing") is None


def test_panels_dock_and_float():
    ui = tp.ui.Document(1000, 600)
    dock = ui.add(tp.ui.Dock())
    joints, tool = dock.add_panel("Joints"), dock.add_panel("Tool", "right")
    ui.update()
    ui.update()
    assert dock.center.bounds == (300, 0, 400, 600)
    assert dock.side_of(tool) == "right" and dock.panels("left") == [joints]

    x, y, _, _ = joints.bounds
    ui.pointer_move(x + 40, y + 15)
    ui.pointer_down()
    ui.pointer_move(500, 300)
    ui.pointer_up()
    ui.update()
    assert dock.side_of(joints) is None and dock.panels(None) == [joints]
    dock.dock(joints, "right", 0)
    assert dock.panels("right") == [joints, tool]
    dock.set_side_size("right", 250)
    ui.update()
    ui.update()
    assert dock.center.bounds == (0, 0, 750, 600)
    with pytest.raises(ValueError, match="'top'"):
        dock.add_panel("x", "top")


def test_a_divider_and_a_resizable_panel():
    ui = tp.ui.Document(400, 200)
    row = ui.add(tp.ui.Element()).set_style("display: flex; flex: 1")
    side = row.add(tp.ui.Element()).set_style("flex: 0 0 100px")
    divider = row.add(tp.ui.Divider())
    row.add(tp.ui.Element()).set_style("flex: 1")
    panel = ui.add(tp.ui.Panel("P", resizable=True)).set_style("left: 250px; top: 20px; width: 145px")
    ui.update()
    ui.update()

    def drag(x, y, dx, dy):
        ui.pointer_move(x, y)
        ui.pointer_down()
        ui.pointer_move(x + dx, y + dy)
        ui.pointer_up()
        ui.update()

    drag(*center(divider), 50, 0)
    assert side.bounds[2] == pytest.approx(150)
    drag(251, 35, -40, 0)
    assert panel.bounds[0] == pytest.approx(210) and panel.bounds[2] == pytest.approx(185)


def settle(ui, n=4):
    for _ in range(n):
        ui.update(0.0)


def menu_item(ui, text):
    return next(c for c in ui.popup.children if c.text == text)


def test_menus_are_filled_when_they_open():
    ui = tp.ui.Document(600, 400)
    v, chosen = Vehicle(), []
    bar = ui.add(tp.ui.MenuBar())

    def fill(menu):
        menu.item("Open", lambda: chosen.append("open"), "Ctrl+O")
        menu.separator()
        menu.check("Lights", v, "lights")
        menu.submenu("More", lambda more: more.item("Deep", lambda: chosen.append("deep")))
        menu.item("Not now", disabled=True)

    title = bar.menu("File", fill)
    settle(ui)
    ui.click(*center(title))
    settle(ui)
    assert isinstance(ui.popup, tp.ui.Menu) and ui.wants_keyboard
    ui.click(*center(menu_item(ui, "Lights")))
    assert v.lights is True and ui.popup is None
    ui.click(*center(title))
    settle(ui)
    ui.click(*center(menu_item(ui, "More")))
    settle(ui)
    ui.click(*center(menu_item(ui, "Deep")))
    assert chosen == ["deep"] and ui.popup is None

    ui.open_menu(lambda menu: menu.item("Here", lambda: chosen.append("here")), at=(300, 200))
    settle(ui)
    assert ui.popup.bounds[:2] == (300, 200)
    ui.close_popup()
    box = ui.add(tp.ui.Element()).set_style("height: 100px; background: black")
    box.set_context_menu(lambda menu: menu.item("Of the box"))
    settle(ui)
    ui.pointer_move(*center(box))
    ui.pointer_down(1)
    ui.pointer_up(1)
    assert [c.text for c in ui.popup.children] == ["Of the box"]


def test_a_dialog_is_answered():
    ui = tp.ui.Document(600, 400)
    answers = []
    d = ui.open_dialog("Save as")
    name = d.text_field("Name", "scene")
    d.action("Save", lambda: answers.append(name.text), primary=True)
    d.on_cancel(lambda: answers.append(None))
    settle(ui)
    assert ui.dialog is d and name.focused
    name.select_all()
    ui.type_text("other")
    ui.press_key("ENTER")
    assert answers == ["other"] and ui.dialog is None
    ui.open_dialog("Again").on_cancel(lambda: answers.append(None))
    settle(ui)
    ui.press_key("ESCAPE")
    assert answers == ["other", None]


def test_an_edit_has_a_beginning_and_an_end():
    ui = tp.ui.Document(400, 600)
    mesh = tp.Group()
    mesh.position.set(1, 2, 3)
    panel = ui.add(tp.ui.Panel("Inspector"))
    steps = []
    panel.on_edit(lambda: steps.append(("begin", mesh.position.x)), lambda: steps.append(("end", mesh.position.x)))
    field = panel.vector("Position", mesh, "position", step=1)
    turn = panel.vector("Rotation", mesh, "rotation", degrees=True)
    settle(ui)
    x, y = center(field.field(0))
    ui.pointer_move(x, y)
    ui.pointer_down()
    for i in range(1, 25):
        ui.pointer_move(x + i, y)
    ui.pointer_up()
    settle(ui)
    assert len(steps) == 2 and steps[0] == ("begin", 1.0) and steps[1][1] == mesh.position.x > 5
    ui.click(*center(turn.field(1)))
    ui.type_text("90")
    assert mesh.rotation.y == pytest.approx(np.pi / 2)
    assert (mesh.position.y, mesh.position.z) == (2, 3)


class Node:
    def __init__(self, name, *children):
        self.name, self.children = name, list(children)


def test_a_tree_of_python_objects():
    ui = tp.ui.Document(300, 400)
    arm = Node("arm", Node("hand"))
    roots = [Node("robot", Node("base"), arm), Node("floor")]
    tree = ui.add(tp.ui.Tree(lambda n: roots if n is None else n.children, lambda n: {"text": n.name, "note": str(len(n.children))}))
    tree.set_style("height: 400px")
    heard = []
    tree.on_select(lambda n: heard.append(n.name))
    tree.on_rename(lambda n, name: setattr(n, "name", name))

    def move(node, onto):
        for holder in (roots, *(n.children for n in (roots[0], arm, *roots))):
            if node in holder:
                holder.remove(node)
        (roots if onto is None else onto.children).append(node)

    tree.set_movable(move)
    tree.set_open_levels(3)
    settle(ui)
    names = lambda: [tree.row(i).children[-2].text for i in range(tree.count)]
    assert names() == ["robot", "base", "arm", "hand", "floor"]
    ui.click(*center(tree.row(2)))
    assert tree.selected is arm and heard == ["arm"]
    ui.press_key("F2")
    settle(ui)
    ui.type_text("limb")
    ui.press_key("ENTER")
    settle(ui)
    assert arm.name == "limb" and names()[2] == "limb"

    floor = roots[1]
    ui.pointer_move(*center(tree.row(4)))
    ui.pointer_down()
    ui.pointer_move(100, 60)
    ui.pointer_move(*center(tree.row(2)))
    ui.update()
    assert ui.dragging
    ui.pointer_up()
    settle(ui)
    assert arm.children[-1] is floor and len(roots) == 1

    slot = ui.add(tp.ui.Element()).set_style("position: absolute; left: 0; top: 0; width: 50px; height: 20px; background: black")
    got = []
    slot.on_drop("node", got.append)
    settle(ui)
    ui.pointer_move(*center(tree.row(4)))
    ui.pointer_down()
    ui.pointer_move(100, 30)
    ui.pointer_move(20, 10)
    ui.pointer_up()
    assert got == [floor]
    tree.selected = None
    assert tree.selected is None

    # What is gone from the tree is let go of.
    gone = weakref.ref(roots[0].children[0])
    del roots[0].children[0]
    got.clear()
    settle(ui, 8)
    gc.collect()
    assert gone() is None


def test_a_list_and_a_page_of_text():
    ui = tp.ui.Document(400, 300)
    lines = [f"line {i}" for i in range(10000)]
    made = []

    def fill(i, row):
        made.append(i)
        row.add(tp.ui.Label(lines[i]))

    rows = ui.add(tp.ui.List(len(lines), fill)).set_style("height: 120px")
    page = ui.add(tp.ui.TextArea("def f():", code=True)).set_style("height: 120px")
    settle(ui)
    assert len(made) < 40
    rows.scroll_to_row(9999)
    settle(ui)
    assert rows.row(9999).children[0].text == "line 9999" and len(made) < 80

    page.focus()
    ui.press_key("END")
    ui.press_key("ENTER")
    ui.type_text("return 1")
    assert page.text == "def f():\n    return 1" and (page.line, page.column) == (1, 12)
    page.undo()
    assert page.text != "def f():\n    return 1"


def test_dragged_from_one_to_another():
    ui = tp.ui.Document(400, 100)
    source = ui.add(tp.ui.Label("wood")).set_style("position: absolute; left: 0; top: 0; width: 80px; height: 20px")
    source.set_draggable(lambda: ("image", {"file": "wood.png"}, "wood"))
    target = ui.add(tp.ui.Element()).set_style("position: absolute; left: 200px; top: 0; width: 80px; height: 80px")
    got, scene = [], []
    target.on_drop("image", got.append, accepts=lambda v: v["file"].endswith(".png"))
    ui.on_drop_in_scene(lambda kind, value: scene.append(kind))
    settle(ui)
    for to in ((240, 40), (240, 95)):
        ui.pointer_move(10, 10)
        ui.pointer_down()
        ui.pointer_move(40, 10)
        ui.pointer_move(*to)
        ui.pointer_up()
    assert got == [{"file": "wood.png"}] and scene == ["image"]
    ui.pointer_move(240, 40)
    assert ui.drop("image", {"file": "b.png"}) and not ui.drop("image", {"file": "b.obj"})


def test_a_surface_has_its_texture_drawn():
    screen = tp.ui.Surface(100, 50, density=1)
    screen.set_background("#102030")
    label = screen.ui.add(tp.ui.Label("0"))
    assert screen.update(0.0) and not screen.update(0.0)
    label.text = "1"
    assert screen.update(0.0)
    assert isinstance(screen.mesh, tp.Mesh)


def test_rendered_over_the_scene(renderer):
    scene = tp.Scene()
    camera = tp.PerspectiveCamera(60, 200 / 150, 0.1, 100)
    ui = tp.ui.Document(200, 150)
    ui.add(tp.ui.Element()).set_style("width: 50%; height: 100%; background: #ff0000")
    renderer.render(scene, camera)
    ui.render(renderer, dt=0.0)
    picture = renderer.read_pixels()
    assert tuple(picture[75, 50]) == (255, 0, 0)
    assert tuple(picture[75, 150]) == (0x20, 0x28, 0x30)


def test_a_document_is_freed_with_its_handlers():
    class Owner:
        pass

    owner = Owner()
    alive = weakref.ref(owner)
    ui = tp.ui.Document(100, 100)
    ui.add(tp.ui.Button("x", lambda o=owner: None))
    del owner, ui
    gc.collect()
    assert alive() is None
