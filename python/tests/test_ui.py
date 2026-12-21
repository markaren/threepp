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


def test_options_come_in_order_or_by_name():
    v = Vehicle()
    v.mode = 1
    panel = tp.ui.Document(400, 300).add(tp.ui.Panel("Vehicle"))
    in_order = panel.select("Mode", v, "mode", ["Idle", "Dock"])
    by_name = panel.select("Mode", v, "mode", options=["Idle", "Dock"])
    alone = panel.select("Mode", 0, options=["Idle", "Dock"])
    assert (in_order.text, by_name.text, alone.text) == ("Dock", "Dock", "Idle")


@pytest.mark.parametrize("add, says", [
    # as with Dear ImGui: the value where the object belongs
    (lambda p, v: p.slider("Speed", v.speed, 0, 10), r"slider 'Speed' was given 2\.0 and 0\. .*slider\('Speed', car, 'speed', 0, 10\)"),
    (lambda p, v: p.number("Speed", v.speed, 1), r"number 'Speed' was given 2\.0 and 1\."),
    (lambda p, v: p.vector("At", tp.Vector3(), 0.1), r"vector 'At' was given .* and 0\.1\."),
    (lambda p, v: p.select("Mode", v.mode, ["Idle", "Dock"]), r"select 'Mode' was given 0 and \['Idle', 'Dock'\]\."),
    (lambda p, v: p.select("Mode", v, "mode"), "select 'Mode' was given no options"),
    (lambda p, v: p.slider("Speed", v), "slider 'Speed' was given .*Vehicle.*takes an object and the name"),
    (lambda p, v: p.slider("Speed", v, "name"), "slider 'Speed': 'name' is 'Otter', and not a number"),
    (lambda p, v: p.select("Mode", v, "name", ["Otter"]), "'name' is 'Otter', and not the index of an option"),
    (lambda p, v: p.color("Paint", v, "speed"), r"'speed' is 2\.0, and not a Color"),
])
def test_a_control_added_the_wrong_way_says_what_is_right(add, says):
    panel = tp.ui.Document(400, 300).add(tp.ui.Panel("Vehicle"))
    with pytest.raises(TypeError, match=says):
        add(panel, Vehicle())


def test_a_slider_shows_a_variable_beyond_its_range_and_limits_a_value_alone(capfd):
    v = Vehicle()
    ui = tp.ui.Document(400, 300)
    panel = ui.add(tp.ui.Panel("Vehicle"))
    speed = panel.slider("Speed", v, "speed")  # 0 to 1
    ui.update()
    assert speed.value == 2.0 and v.speed == 2.0
    assert [c.text for c in speed.parent.children if isinstance(c, tp.ui.NumberField)] == ["2.00"]
    x, y, w, h = speed.bounds
    ui.click(x + w - 1, y + h / 2)
    assert v.speed == 1.0

    assert panel.slider("Backwards", 2, min=10, max=0).value == 2.0
    assert "range" not in capfd.readouterr().err
    assert panel.slider("Alone", 2).value == 1.0
    assert "slider 'Alone': 2.0 is outside its range, 0.0 to 1.0, and becomes 1.0" in capfd.readouterr().err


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


class Sensor:
    def __init__(self, name, rate, late=False):
        self.name, self.rate, self.late = name, rate, late


def shown_names(table):
    """The first column from top to bottom."""
    rows = [table.row(i) for i in range(table.count)]
    return [r.children[0].text for r in sorted((r for r in rows if r), key=lambda r: r.bounds[1])]


def test_a_table_follows_a_list():
    sensors = [Sensor("Lidar 10", 20), Sensor("Camera", 30, late=True), Sensor("Lidar 2", np.float32(10)), Sensor("GPS", None)]
    ui = tp.ui.Document(500, 300)
    table = ui.add(tp.ui.Table(sensors))
    table.set_style("width: 500px; height: 300px")
    heard = []
    table.add_column("Sensor", "name").add_column("Rate [Hz]", "rate", decimals=1)
    table.add_column("State", lambda s: "late" if s.late else "ok", class_name=lambda s: "late" if s.late else "")
    table.on_select(heard.append)
    for _ in range(3):
        ui.update()
    assert shown_names(table) == ["Lidar 10", "Camera", "Lidar 2", "GPS"]
    assert [table.row(i).children[1].text for i in range(4)] == ["20.0", "30.0", "10.0", ""]
    assert table.row(1).children[2].has_class("late")

    table.sort_by("Rate [Hz]", descending=True)
    ui.update()
    ui.update()
    assert shown_names(table) == ["Camera", "Lidar 10", "Lidar 2", "GPS"]
    assert (table.sorted_by, table.descending) == ("Rate [Hz]", True)
    ui.click(*center(table.row(2).children[0]))
    assert heard == [sensors[2]] and table.selected is sensors[2] and table.selected_index == 2
    assert table.selected_text == "Lidar 2\t10.0\tok\n"

    table.unsort()
    table.set_filter(lambda s: not s.late)
    sensors.append(Sensor("Sonar", 5))
    ui.update()
    ui.update()
    assert shown_names(table) == ["Lidar 10", "Lidar 2", "GPS", "Sonar"]
    assert (table.count, table.shown_count) == (5, 4)
    # A row taken out of the list before the table has heard of it is not selected any more.
    table.selected = sensors[-1]
    assert table.selected is sensors[-1]
    sensors.pop()
    assert table.selected is None and table.selection == []
    del sensors[:]
    ui.update()
    assert table.count == 0 and table.selected is None


def test_a_table_of_dicts_or_numbers_and_what_is_wrong():
    ui = tp.ui.Document(400, 200)
    table = ui.add(tp.ui.Table([{"id": 7, "ok": True}]))
    table.add_column("Id", "id").add_column("Fine", "ok")
    squares = ui.add(tp.ui.Table(range(1000000)))
    pressed = []
    squares.add_column("n", lambda n: n).add_column("", lambda n: "", content=lambda n, cell: cell.add(tp.ui.Button("Go", lambda: pressed.append(n))))
    for _ in range(3):
        ui.update()
    assert [c.text for c in table.row(0).children] == ["7", "True"]
    ui.click(*center(squares.row(1).children[1].children[0]))
    assert pressed == [1]

    with pytest.raises(AttributeError):
        squares.add_column("Wrong", "no_such_thing")
    with pytest.raises(KeyError):
        table.add_column("Wrong", "no_such_key")
    with pytest.raises(TypeError, match=r"column 'Rate' was given 5\. It takes the name"):
        table.add_column("Rate", 5)
    with pytest.raises(TypeError, match=r"range\(n\), and not 5"):
        tp.ui.Table(5)
    with pytest.raises(KeyError):
        table.sort_by("No such column")
    assert table.count == 1


def test_panels_share_a_place_and_the_layout_is_kept(tmp_path):
    def build():
        ui = tp.ui.Document(800, 600)
        dock = ui.add(tp.ui.Dock())
        joints = dock.add_panel("Joints")
        errors = dock.add_panel("Errors", onto=joints)
        log = dock.add_panel("Log", "bottom")
        for panel in (joints, errors, log):
            panel.label("text")
        ui.update()
        ui.update()
        return ui, dock, joints, errors, log

    ui, dock, joints, errors, log = build()
    assert dock.sharing(joints) == [joints, errors]
    assert dock.is_selected(joints) and not dock.is_selected(errors)
    dock.select(errors)
    assert dock.is_selected(errors)
    original = dock.layout()

    file = tmp_path / "layout.json"
    dock.remember_in(file)
    dock.dock(joints, log, index=0)
    assert dock.side_of(joints) == "bottom" and dock.sharing(log) == [joints, log]
    for _ in range(4):
        ui.update(0.2)
    assert file.exists()

    _, again, joints, errors, log = build()
    again.remember_in(str(file))
    assert again.sharing(log) == [joints, log] and again.panels("left") == [errors]
    assert again.set_layout(original)
    assert again.panels("left") == [joints, errors] and again.is_selected(errors)
    assert not again.set_layout("no layout")
    with pytest.raises(TypeError):
        again.dock(joints, 3)


def test_a_file_dialog_opens_and_saves(tmp_path):
    (tmp_path / "models").mkdir()
    for name in ("scene 2.json", "scene 10.json", "notes.txt"):
        (tmp_path / name).write_text("{}")
    ui = tp.ui.Document(1000, 700)
    got = []

    dialog = ui.open_file_dialog("Open", got.append, folder=tmp_path, extensions=[".json"])
    ui.update()
    assert dialog.names == ["models", "scene 2.json", "scene 10.json"]
    assert ui.dialog is dialog
    dialog.name_field.text = "scene 2"
    dialog.accept()
    assert len(got) == 1 and got[0].samefile(tmp_path / "scene 2.json") and ui.dialog is None

    dialog = ui.open_file_dialog("Save", got.append, save=True, extensions=[".json"], name="new")
    assert dialog.folder.samefile(tmp_path)  # where the last one was left
    dialog.accept()
    assert got[-1].name == "new.json" and got[-1].parent.samefile(tmp_path)


def test_numbers_read_as_formatted_and_bars_carry_words():
    ui = tp.ui.Document(400, 300)
    panel = ui.add(tp.ui.Panel())
    car = Vehicle()
    slider = panel.slider("Speed", car, "speed", 0, 20, format="%.1f m/s")
    level = panel.slider("Hold level", 0, min=0, max=3, step=1, format=lambda v: "by distance" if v == 0 else str(int(v)))
    bar = tp.ui.Progress(0.5, text="+5.0 V")
    panel.row("Voltage", bar)
    live = tp.ui.Progress().bind(lambda: car.speed / 20).bind_text(lambda: f"{car.speed:.0f} m/s")
    panel.row("Live", live)
    ui.update()
    ui.update()
    assert slider.parent.children[1].text == f"{car.speed:.1f} m/s"
    assert level.parent.children[1].text == "by distance"
    assert bar.text == "+5.0 V"
    assert live.text == f"{car.speed:.0f} m/s"
    car.speed = 12
    ui.update()
    assert live.text == "12 m/s" and abs(live.value - 0.6) < 1e-6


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
