"""
The native user interface: panels, controls and labels over the picture, styled with CSS.

    ui = tp.ui.Document(canvas)
    panel = ui.add(tp.ui.Panel('Vehicle'))
    panel.slider('Speed', vehicle, 'speed', 0, 10)

    def animate():
        renderer.render(scene, camera)
        ui.render(renderer)
"""
from __future__ import annotations
import collections.abc
import pathlib
import numpy
import numpy.typing
import os
import typing
from . import Camera as _Camera, Canvas as _Canvas, Color as _Color, Font as _Font, Mesh as _Mesh, Plot as _Plot, Texture as _Texture, Vector3 as _Vector3
__all__: list[str] = ['Button', 'Checkbox', 'ColorField', 'Dialog', 'Divider', 'Dock', 'Document', 'Drawing', 'Element', 'Event', 'Fields', 'FileDialog', 'ImageView', 'Label', 'List', 'Menu', 'MenuBar', 'MenuItem', 'NumberField', 'Painter', 'Panel', 'Plot', 'Progress', 'RendererSettings', 'Section', 'Select', 'Slider', 'Sparkline', 'Surface', 'Svg', 'Switch', 'Table', 'Tabs', 'TextArea', 'TextField', 'TextInput', 'Tree', 'VectorField', 'light_theme']
class Button(Element):
    def __init__(self, text: str = '', on_click: typing.Any = None) -> None:
        ...
class Checkbox(Element):
    value: bool
    def __init__(self, text: str = '', value: bool = False) -> None:
        ...
    def on_change(self, handler: collections.abc.Callable) -> Checkbox:
        """
        Calls handler(value) when the user changes it. Returns self.
        """
class ColorField(Element):
    value: _Color
    def __init__(self, color: _Color = 0xffffff) -> None:
        ...
    def on_change(self, handler: collections.abc.Callable) -> ColorField:
        """
        Calls handler(color) when the user changes it. Returns self.
        """
class Dialog(Panel):
    """
    A window that keeps everything else from being used until it is answered. Made by Document.open_dialog().
    """
    def action(self, text: str, on_click: typing.Any = None, primary: bool = False) -> Button:
        """
        A button at the foot, which closes the dialog and then calls. Enter presses the primary one.
        """
    def close(self) -> None:
        ...
    def on_cancel(self, handler: collections.abc.Callable) -> Dialog:
        """
        Called when Escape closes it.
        """
class FileDialog(Dialog):
    """
    Folders and files to choose one from, to open or to save. Made by Document.open_file_dialog().
    """
    def accept(self) -> None:
        """
        What Enter and the Open or Save button do: into the folder named or chosen, or done with the file.
        """
    def show(self, folder: os.PathLike | str) -> None:
        """
        Shows what is in another folder.
        """
    @property
    def folder(self) -> pathlib.Path:
        ...
    @property
    def name_field(self) -> TextField:
        """
        Where the name is typed.
        """
    @property
    def names(self) -> list[str]:
        """
        What is shown: the folders, then the files.
        """
class Divider(Element):
    """
    The border between the elements before and after it in a row or a column, which the user drags to make one larger and the other smaller. A double click goes back to the sizes they had at first.
    """
    def __init__(self) -> None:
        ...
class Dock(Element):
    """
    The frame of an application: panels at the sides of a view, resized by the borders between them and dragged by their titles to another side, into the open, or onto another panel, to share its place with a tab for each. A side is 'left', 'right', 'bottom', or None for floating.
    """
    def __init__(self) -> None:
        ...
    @typing.overload
    def add_panel(self, title: str, side: str | None = 'left') -> Panel:
        """
        A new panel, after those already at that side.
        """
    @typing.overload
    def add_panel(self, title: str, onto: Panel) -> Panel:
        """
        A new panel in the place of another, as the last tab there and not in front.
        """
    @typing.overload
    def dock(self, panel: Panel, side: str, index: typing.SupportsInt | typing.SupportsIndex = -1) -> None:
        """
        Puts a panel at a side, as number `index` there (below 0: last). Panels that share a place count as one.
        """
    @typing.overload
    def dock(self, panel: Panel, onto: Panel, index: typing.SupportsInt | typing.SupportsIndex = -1) -> None:
        """
        Puts a panel in the place of another, docked or floating, as tab number `index` (below 0: last), and in front.
        """
    def is_selected(self, panel: Panel) -> bool:
        """
        Whether it is in front of those that share its place. Alone it is.
        """
    def layout(self) -> str:
        """
        Where every panel is and how large, as text to keep: which side, the order, the tabs, the sizes, what floats where, what is folded. A panel goes by its id, or by its title if it has none.
        """
    def panels(self, side: str | None) -> list[Panel]:
        """
        Those at a side, in order.
        """
    def remember_in(self, file: os.PathLike | str | bytes) -> None:
        """
        Arranges the panels as they were when the program last ran, and keeps the file up to date from now on. Call it when the panels are there.
        """
    def select(self, panel: Panel) -> None:
        """
        Brings a panel to the front, of those that share its place and of what floats.
        """
    def set_layout(self, text: str) -> bool:
        """
        Arranges the panels as that text says. What it names and is not there is skipped, and a panel it does not name stays where it is. False, and nothing changed, if it cannot be read.
        """
    def set_side_size(self, side: str, size: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        The width of the left or right side, the height of the bottom one.
        """
    def sharing(self, panel: Panel) -> list[Panel]:
        """
        The panels that share its place, itself among them, in the order of the tabs.
        """
    def side_of(self, panel: Panel) -> str | None:
        ...
    def undock(self, panel: Panel, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Lets a panel float, its upper left corner there, counted from that of the dock.
        """
    @property
    def center(self) -> Element:
        """
        What the panels leave; its bounds are where the scene shows.
        """
class Document:
    """
    The interface of a window, laid over what the renderer drew. What the pointer does over it stays there: OrbitControls and the canvas's callbacks do not hear of it, nor of the keys while a text field has the keyboard.
    """
    @typing.overload
    def __init__(self, canvas: _Canvas) -> None:
        ...
    @typing.overload
    def __init__(self, width: typing.SupportsFloat | typing.SupportsIndex, height: typing.SupportsFloat | typing.SupportsIndex, scale: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        """
        On its own, without a window: for picture(), and for tests that give it input with pointer_move() and the like.
        """
    def add(self, child: Element) -> Element:
        """
        Appends an element to the root and returns it.
        """
    def add_font(self, family: str, regular: _Font, bold: _Font | None = None) -> None:
        """
        Names a font for font-family.
        """
    def add_style_sheet(self, css: str) -> None:
        """
        CSS rules over the default look.
        """
    def anchor(self, element: Element, target: typing.Any, camera: _Camera, offset: _Vector3 = ...) -> None:
        """
        Keeps an element at an Object3D, a Vector3, or where a function says (None hides it), as the camera sees it. Its centre goes there; 'translate: -50% -100%' in its style stands it on the point. It goes behind the rest of the interface, unless a z-index lifts it, and is hidden behind the camera.
        """
    def clear_style_sheets(self) -> None:
        """
        Back to the default look.
        """
    def click(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex) -> bool:
        """
        A move, a press and a release.
        """
    def close_popup(self) -> None:
        ...
    def drop(self, kind: str, value: typing.Any) -> bool:
        """
        Gives something to what the pointer is over, as if it had been dragged there: a file from the desktop, say.
        """
    def element_at(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex) -> Element:
        ...
    def find(self, id: str) -> Element:
        """
        The element with that id, or None.
        """
    def load(self, html: str) -> None:
        """
        Adds elements written as HTML, and the rules of any <style> in it.
        """
    def on_drop_in_scene(self, handler: collections.abc.Callable) -> None:
        """
        Calls handler(kind, value) with what is let go of outside the interface.
        """
    def open_dialog(self, title: str) -> Dialog:
        """
        A window in the middle that keeps the rest from being used. Fill it as any panel.
        """
    def open_file_dialog(self, title: str, on_chosen: collections.abc.Callable[[pathlib.Path], typing.Any], save: bool = False, folder: os.PathLike | str | None = None, extensions: collections.abc.Sequence[str] = [], name: str = '', hidden: bool = False) -> FileDialog:
        """
        Folders and files to choose one from; on_chosen(path) with a pathlib.Path. save: the name is typed, a file that is there is asked about, and the first of extensions ('.json') is added to a name without one. folder: where it starts; None: where the last one was left. hidden: also what begins with a dot.
        """
    def open_menu(self, fill: collections.abc.Callable, at: tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex] | None = None) -> None:
        """
        A menu filled by fill(menu), where the pointer is: for a right click in the scene.
        """
    def picture(self, background: typing.Any = None) -> numpy.typing.NDArray[numpy.uint8]:
        """
        The interface drawn on the CPU, as (H, W, 4) uint8.
        """
    def pointer_down(self, button: typing.SupportsInt | typing.SupportsIndex = 0, shift: bool = False) -> bool:
        ...
    def pointer_move(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex) -> bool:
        """
        Input by hand, in UI units. Returns whether the interface used it.
        """
    def pointer_up(self, button: typing.SupportsInt | typing.SupportsIndex = 0) -> bool:
        ...
    def press_key(self, key: str, shift: bool = False, control: bool = False, alt: bool = False) -> bool:
        ...
    def render(self, renderer: typing.Any, dt: typing.SupportsFloat | typing.SupportsIndex | None = None) -> None:
        """
        Draws the interface over what the renderer drew last: after renderer.render(), and before a read_pixels() that is to show it. dt: the time since the last frame, for a film made at its own pace; None takes the time that has passed.
        """
    def render_popups(self, renderer: typing.Any) -> None:
        ...
    def set_popups_apart(self, apart: bool) -> None:
        """
        With True, render() leaves out what is to lie over everything (menus, dialogs, tooltips, what is being dragged), and render_popups() draws it: in a window that ImGui draws in as well, after the ImGui context's render().
        """
    def set_scale(self, scale: typing.SupportsFloat | typing.SupportsIndex | None) -> None:
        """
        Pixels per UI unit; None follows the display's scaling.
        """
    def set_size(self, width: typing.SupportsFloat | typing.SupportsIndex, height: typing.SupportsFloat | typing.SupportsIndex, scale: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        """
        For a document without a window: pixels, and pixels per UI unit.
        """
    def set_variable(self, name: str, value: str) -> None:
        """
        A variable of the theme, ('--accent', '#e2702a') say.
        """
    def type_text(self, text: str) -> bool:
        ...
    def unanchor(self, element: Element) -> None:
        ...
    def update(self, dt: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        What render() does, short of drawing.
        """
    def wheel(self, notches: typing.SupportsFloat | typing.SupportsIndex, shift: bool = False) -> bool:
        ...
    @property
    def dialog(self) -> Dialog:
        ...
    @property
    def dragging(self) -> bool:
        ...
    @property
    def focused(self) -> Element:
        ...
    @property
    def pointer(self) -> tuple[float, float]:
        ...
    @property
    def popup(self) -> Element:
        """
        The menu that was opened last, or None.
        """
    @property
    def root(self) -> Element:
        """
        Fills the window and lets the pointer through. A column.
        """
    @property
    def scale(self) -> float:
        ...
    @property
    def size(self) -> tuple[float, float]:
        """
        (width, height) in UI units.
        """
    @property
    def stats(self) -> dict:
        """
        What the last whole second of frames cost: elements styled, layouts and repaints.
        """
    @property
    def wants_keyboard(self) -> bool:
        """
        True while a text field has the keyboard.
        """
    @property
    def wants_pointer(self) -> bool:
        """
        True while the pointer is over the interface, or was pressed on it.
        """
class Drawing(Element):
    """
    Whatever draw(painter, rect) draws: gauges, maps, crosshairs. mark_for_paint() draws it again.
    """
    def __init__(self, draw: collections.abc.Callable) -> None:
        ...
class Element:
    """
    A box with a style, text or children, and handlers. `type` is what a stylesheet's type selector matches.
    """
    focusable: bool
    id: str
    text: str
    tooltip: str
    visible: bool
    def __init__(self, type: str = 'div') -> None:
        ...
    def add(self, child: Element) -> Element:
        """
        Appends a child and returns it.
        """
    def add_class(self, names: str) -> Element:
        """
        One class or several, separated by spaces. Returns self.
        """
    def blur(self) -> None:
        ...
    def clear(self) -> None:
        """
        Removes all children.
        """
    def find(self, id: str) -> Element:
        """
        The first descendant with that id, or None.
        """
    def focus(self) -> None:
        ...
    def has_class(self, name: str) -> bool:
        ...
    def insert(self, index: typing.SupportsInt | typing.SupportsIndex, child: Element) -> None:
        ...
    def mark_for_paint(self) -> None:
        """
        Draws the element again: for a Drawing whose content has changed.
        """
    def off(self, id: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def on(self, type: str, handler: collections.abc.Callable) -> int:
        """
        Calls handler(event) on 'click', 'dblclick', 'pointerdown', 'pointerup', 'pointermove', 'pointerenter', 'pointerleave', 'wheel', 'keydown', 'keyup', 'text', 'focus', 'blur', 'change', 'editbegin' or 'editend', of this element and of those in it. Returns an id for off().
        """
    def on_click(self, handler: collections.abc.Callable) -> Element:
        """
        Calls handler() on a click. Returns self.
        """
    def on_drop(self, kind: str, handler: collections.abc.Callable, accepts: typing.Any = None) -> Element:
        """
        Calls handler(value) with what is dropped on it, if it is of that kind and accepts(value). Returns self.
        """
    def on_edit(self, begin: typing.Any, end: typing.Any) -> Element:
        """
        Calls begin() before the first and end() after the last change of an edit by the user, of this element or of any in it: what an undo step is made of. A whole drag is one edit. Returns self.
        """
    def remove(self) -> None:
        """
        Takes the element out of its parent.
        """
    def remove_class(self, names: str) -> Element:
        ...
    def scroll_into_view(self) -> None:
        ...
    def scroll_to(self, offset: typing.SupportsFloat | typing.SupportsIndex, smooth: bool = False) -> None:
        ...
    def set_class(self, name: str, on: bool) -> Element:
        ...
    def set_context_menu(self, fill: typing.Any) -> Element:
        """
        fill(menu) is called each time the right mouse button opens it. Returns self.
        """
    def set_draggable(self, data: collections.abc.Callable) -> Element:
        """
        data() returns what is dragged, (kind, value, label), or None for nothing now. Returns self.
        """
    def set_style(self, css: str) -> Element:
        """
        Declarations of its own ('padding: 8px; width: 200px'), over every stylesheet. Those given before stay unless named again; an empty value takes one away. Returns self.
        """
    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """
        (x, y, width, height) in the document, as of the last frame.
        """
    @property
    def children(self) -> list[Element]:
        ...
    @property
    def disabled(self) -> bool:
        """
        True for itself or an ancestor.
        """
    @disabled.setter
    def disabled(self, arg1: bool) -> None:
        ...
    @property
    def focused(self) -> bool:
        ...
    @property
    def hovered(self) -> bool:
        ...
    @property
    def parent(self) -> Element:
        ...
    @property
    def type(self) -> str:
        ...
class Event:
    """
    What a handler given to Element.on gets.
    """
    def stop_propagation(self) -> None:
        """
        Keeps the event from the element's ancestors.
        """
    @property
    def alt(self) -> bool:
        ...
    @property
    def button(self) -> int:
        """
        0 left, 1 right, 2 middle.
        """
    @property
    def character(self) -> str:
        """
        text: what was typed.
        """
    @property
    def control(self) -> bool:
        ...
    @property
    def delta(self) -> tuple[float, float]:
        """
        pointermove: since the last one. wheel: notches.
        """
    @property
    def handled(self) -> bool:
        """
        wheel, keydown: set it to keep the event from the scene.
        """
    @handled.setter
    def handled(self, arg0: bool) -> None:
        ...
    @property
    def key(self) -> str:
        """
        As Canvas.on_key_pressed names it.
        """
    @property
    def position(self) -> tuple[float, float]:
        """
        Of the pointer, (x, y) in the document.
        """
    @property
    def shift(self) -> bool:
        ...
    @property
    def target(self) -> ...:
        ...
    @property
    def type(self) -> str:
        ...
class Fields(Element):
    """
    Adds whole rows: a name on the left, a control on the right.
    """
    def __init__(self, type: str = 'fields') -> None:
        ...
    def button(self, name: str, on_click: typing.Any = None) -> Button:
        ...
    def checkbox(self, name: str, target: typing.Any = False, attribute: typing.Any = None, on_change: typing.Any = None) -> Checkbox:
        """
        On or off. Bound: target is an object (or a dict) and attribute the name in it, which the control shows every frame and writes when used. Otherwise target is the first value, and attribute is left out.
        """
    def color(self, name: str, target: typing.Any, attribute: typing.Any = None, on_change: typing.Any = None) -> ColorField:
        """
        A colour with a picker, e.g. color('Paint', material, 'color'). Bound: target is an object (or a dict) and attribute the name in it, which the control shows every frame and writes when used. Otherwise target is the first value, and attribute is left out.
        """
    def label(self, text: str) -> Label:
        ...
    def number(self, name: str, target: typing.Any, attribute: typing.Any = None, step: typing.SupportsFloat | typing.SupportsIndex = 0.1, on_change: typing.Any = None, format: str | collections.abc.Callable[[float], str] | None = None) -> NumberField:
        """
        A number to type in. format: how it reads, '%.1f m/s', or format(value) -> str. Bound: target is an object (or a dict) and attribute the name in it, which the control shows every frame and writes when used. Otherwise target is the first value, and attribute is left out.
        """
    def plot(self, title: str = '', x_label: str = '', y_label: str = '', window: typing.SupportsFloat | typing.SupportsIndex = 0.0, legend_values: bool = False, x_tick_labels: bool = True, line_width: typing.SupportsFloat | typing.SupportsIndex = 2.0) -> Plot:
        """
        window > 0 shows the last `window` units of x and drops older samples. legend_values puts each series' newest y beside its name.
        """
    def row(self, name: str, control: Element) -> Element:
        """
        A row with a control of your own, which it returns.
        """
    def section(self, title: str, open: bool = True) -> Section:
        """
        Rows under a heading that folds them away.
        """
    def select(self, name: str, target: typing.Any, attribute: typing.Any = None, options: collections.abc.Sequence[str] | None = None, on_change: typing.Any = None) -> Select:
        """
        One of `options`, by its index. Bound: target is an object (or a dict) and attribute the name in it, which the control shows every frame and writes when used. Otherwise target is the first value, and attribute is left out.
        """
    def separator(self) -> Element:
        ...
    def slider(self, name: str, target: typing.Any, attribute: typing.Any = None, min: typing.SupportsFloat | typing.SupportsIndex = 0.0, max: typing.SupportsFloat | typing.SupportsIndex = 1.0, step: typing.SupportsFloat | typing.SupportsIndex = 0.0, on_change: typing.Any = None, logarithmic: bool = False, format: str | collections.abc.Callable[[float], str] | None = None) -> Slider:
        """
        A slider with its number next to it. logarithmic: equal steps are equal factors, for what spans orders of magnitude. format: how the number reads, '%.1f m/s', or format(value) -> str. Bound: target is an object (or a dict) and attribute the name in it, which the control shows every frame and writes when used. Otherwise target is the first value, and attribute is left out.
        """
    def sparkline(self, name: str = '', capacity: typing.SupportsInt | typing.SupportsIndex = 120) -> Sparkline:
        ...
    def text_field(self, name: str, target: typing.Any = '', attribute: typing.Any = None, on_change: typing.Any = None) -> TextField:
        """
        Text to type in. Bound: target is an object (or a dict) and attribute the name in it, which the control shows every frame and writes when used. Otherwise target is the first value, and attribute is left out.
        """
    def value(self, name: str, text: collections.abc.Callable) -> Label:
        """
        A readout: shows what text() returns, every frame.
        """
    def vector(self, name: str, target: typing.Any, attribute: typing.Any = None, step: typing.SupportsFloat | typing.SupportsIndex = 0.1, degrees: bool = False, on_change: typing.Any = None) -> VectorField:
        """
        X, Y and Z of something that has them, written in place: vector('Position', mesh, 'position'), or with degrees vector('Rotation', mesh, 'rotation', degrees=True).
        """
    @property
    def body(self) -> Element:
        """
        Where the rows go.
        """
class ImageView(Element):
    """
    A texture or an Svg, at its own size unless the style gives it another.
    """
    @typing.overload
    def __init__(self, texture: _Texture = None) -> None:
        ...
    @typing.overload
    def __init__(self, svg: Svg) -> None:
        ...
    def set_svg(self, svg: Svg) -> None:
        ...
    def set_texture(self, texture: _Texture) -> None:
        ...
class Label(Element):
    """
    Text. Given a function, it shows what that returns, every frame.
    """
    def __init__(self, text: typing.Any = '') -> None:
        ...
class List(Element):
    """
    Rows by the thousand, of which only those that are seen exist.
    """
    def __init__(self: list, count: typing.SupportsInt | typing.SupportsIndex, fill: collections.abc.Callable) -> None:
        """
        fill(index, row) puts a row's content into an Element.
        """
    def refresh(self: list) -> None:
        """
        Fills the rows that are seen anew.
        """
    def row(self: list, index: typing.SupportsInt | typing.SupportsIndex) -> Element:
        """
        The element of a row, or None if it is not one that is seen.
        """
    def scroll_to_row(self: list, index: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def set_following(self: list, following: bool = True) -> None:
        """
        Stays at the end as rows are added, until the user scrolls away from it.
        """
    @property
    def count(self) -> int:
        ...
    @count.setter
    def count(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def row_height(self) -> float:
        ...
    @row_height.setter
    def row_height(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Menu(Element):
    """
    Filled by a function each time it opens.
    """
    def check(self, text: str, target: typing.Any, attribute: typing.Any = None, on_change: typing.Any = None, shortcut: str = '') -> MenuItem:
        """
        With a tick, turned on and off by a click. Bound: target is an object (or a dict) and attribute the name in it, which the control shows every frame and writes when used. Otherwise target is the first value, and attribute is left out.
        """
    def item(self, text: str, on_click: typing.Any = None, shortcut: str = '', icon: Svg = None, disabled: bool = False) -> MenuItem:
        """
        The shortcut is only shown.
        """
    def separator(self) -> None:
        ...
    def submenu(self, text: str, fill: collections.abc.Callable) -> MenuItem:
        ...
class MenuBar(Element):
    """
    The menus at the top of a window. Whatever else is added stands after them.
    """
    def __init__(self) -> None:
        ...
    def menu(self, title: str, fill: collections.abc.Callable) -> Element:
        """
        fill(menu) is called each time it opens.
        """
class MenuItem(Element):
    def set_icon(self, icon: Svg) -> MenuItem:
        ...
    def set_ticked(self, ticked: bool = True) -> MenuItem:
        ...
class NumberField(TextField):
    def __init__(self, value: typing.SupportsFloat | typing.SupportsIndex = 0.0, step: typing.SupportsFloat | typing.SupportsIndex = 1.0, decimals: typing.SupportsInt | typing.SupportsIndex = -1) -> None:
        ...
    def on_change(self, handler: collections.abc.Callable) -> NumberField:
        """
        Calls handler(value) when the user changes it. Returns self.
        """
    def set_format(self, format: str | collections.abc.Callable[[float], str]) -> NumberField:
        """
        How it reads while it is not typed in: '%.1f m/s', or format(value) -> str, which may give a word. Returns self.
        """
    def set_range(self, min: typing.SupportsFloat | typing.SupportsIndex, max: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def value(self) -> float:
        ...
    @value.setter
    def value(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Painter:
    """
    Draws in a Drawing. Lengths are UI units, colours '#rrggbb', 'rgba(..)', 0xrrggbb or (r, g, b[, a]).
    """
    @staticmethod
    def text_width(text: str, size: typing.SupportsFloat | typing.SupportsIndex, bold: bool = False) -> float:
        ...
    def arc(self, center: tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex], radius: typing.SupportsFloat | typing.SupportsIndex, thickness: typing.SupportsFloat | typing.SupportsIndex, start: typing.SupportsFloat | typing.SupportsIndex, end: typing.SupportsFloat | typing.SupportsIndex, color: typing.Any) -> None:
        """
        Angles in radians, clockwise from the right.
        """
    def fill(self, rect: tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex], color: typing.Any, radius: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        A box (x, y, width, height).
        """
    def line(self, start: tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex], end: tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex], thickness: typing.SupportsFloat | typing.SupportsIndex, color: typing.Any) -> None:
        ...
    def polyline(self, points: collections.abc.Sequence[tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]], thickness: typing.SupportsFloat | typing.SupportsIndex, color: typing.Any) -> None:
        ...
    def text(self, text: str, baseline: tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex], size: typing.SupportsFloat | typing.SupportsIndex, color: typing.Any, bold: bool = False) -> float:
        """
        From the start of its baseline. Returns the x where it ends.
        """
    def triangle(self, a: tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex], b: tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex], c: tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex], color: typing.Any) -> None:
        ...
class Panel(Fields):
    """
    A box with a title and rows. On the root it floats at the top left until its style says otherwise, and with a title it is then moved by it and folded by the arrow in it.
    """
    collapsed: bool
    def __init__(self, title: str = '', movable: bool | None = None, collapsible: bool | None = None, resizable: bool = False) -> None:
        """
        movable: dragged by its title. collapsible: folded by a double click on it, and on the root by its arrow. Left as None, both are what a panel floating on the root with a title is: True.
        """
    @property
    def collapsible(self) -> bool:
        """
        As it was told, or as it floats.
        """
    @property
    def movable(self) -> bool:
        """
        As it was told, or as it floats.
        """
class Plot(Element):
    """
    threepp.Plot as part of an interface: axes, ticks, a legend and any number of series, laid out for whatever size the element gets, in the colours and the font of its style.
    """
    @typing.overload
    def __init__(self, title: str = '', x_label: str = '', y_label: str = '', window: typing.SupportsFloat | typing.SupportsIndex = 0.0, legend_values: bool = False, x_tick_labels: bool = True, line_width: typing.SupportsFloat | typing.SupportsIndex = 2.0) -> None:
        """
        window > 0 shows the last `window` units of x and drops older samples. legend_values puts each series' newest y beside its name.
        """
    @typing.overload
    def __init__(self, plot: _Plot) -> None:
        """
        Shows a threepp.Plot there is already, one in a PlotOverlay say, here as well.
        """
    def add_series(self, name: str = '', color: _Color | None = None) -> _Plot.Series:
        """
        A new line, to add(x, y) to.
        """
    @property
    def plot(self) -> _Plot:
        """
        The threepp.Plot, for its limits and the rest.
        """
class Progress(Element):
    """
    How far along, 0 to 1.
    """
    def __init__(self, value: typing.SupportsFloat | typing.SupportsIndex = 0.0, text: str = '') -> None:
        """
        text: words on the bar, which is then tall enough for them: '+3.2 V'.
        """
    def bind(self, value: collections.abc.Callable[[], float]) -> Progress:
        """
        Asks value() for how far along every frame. Returns self.
        """
    def bind_text(self, text: collections.abc.Callable[[], str]) -> Progress:
        """
        Asks text() for the words on the bar every frame. Returns self.
        """
    @property
    def value(self) -> float:
        ...
    @value.setter
    def value(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class RendererSettings(Fields):
    """
    What a renderer can be set to while the program runs: a line with the frame rate, and a folded section with the tone map, the exposure and, for a VulkanRenderer, the upscaler, the lighting, the camera, the effects and the timings. Put it into a panel: panel.body.add(tp.ui.RendererSettings(renderer)).
    """
    def __init__(self, renderer: typing.Any, title: str = 'Renderer settings', open: bool = False) -> None:
        ...
    @property
    def section(self) -> Section:
        """
        Where the settings are, to add rows of your own to.
        """
class Section(Fields):
    """
    Rows under a heading that folds them away.
    """
    open: bool
    def __init__(self, title: str, open: bool = True) -> None:
        ...
class Select(Element):
    def __init__(self, options: collections.abc.Sequence[str], index: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    def on_change(self, handler: collections.abc.Callable) -> Select:
        """
        Calls handler(index) when the user chooses. Returns self.
        """
    @property
    def index(self) -> int:
        ...
    @index.setter
    def index(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def options(self) -> list[str]:
        ...
    @options.setter
    def options(self, arg1: collections.abc.Sequence[str]) -> None:
        ...
class Slider(Element):
    def __init__(self, min: typing.SupportsFloat | typing.SupportsIndex, max: typing.SupportsFloat | typing.SupportsIndex, value: typing.SupportsFloat | typing.SupportsIndex, step: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    def on_change(self, handler: collections.abc.Callable) -> Slider:
        """
        Calls handler(value) when the user changes it. Returns self.
        """
    def set_format(self, format: str | collections.abc.Callable[[float], str]) -> Slider:
        """
        How the number beside it reads: '%.1f m/s', or format(value) -> str, which may give a word. Returns self.
        """
    def set_range(self, min: typing.SupportsFloat | typing.SupportsIndex, max: typing.SupportsFloat | typing.SupportsIndex, step: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    @property
    def max(self) -> float:
        ...
    @property
    def min(self) -> float:
        ...
    @property
    def value(self) -> float:
        ...
    @value.setter
    def value(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Sparkline(Element):
    """
    The last values of a signal as a bare line: its shape, where there is no room for a Plot.
    """
    def __init__(self, capacity: typing.SupportsInt | typing.SupportsIndex = 120) -> None:
        ...
    def push(self, value: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_range(self, min: typing.SupportsFloat | typing.SupportsIndex, max: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Without one it fits itself to its values.
        """
    def set_values(self, values: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
class Surface:
    """
    An interface that stands in the scene: a panel on a machine, a screen in a cockpit. Add elements to its `ui`, its `mesh` to the scene (or its `texture` to a material), and call update() every frame. Every renderer shows it, the path tracer too.
    """
    def __init__(self, width: typing.SupportsFloat | typing.SupportsIndex, height: typing.SupportsFloat | typing.SupportsIndex, density: typing.SupportsFloat | typing.SupportsIndex = 2.0) -> None:
        """
        width and height in UI units, density texels to each.
        """
    def set_background(self, color: typing.Any) -> None:
        ...
    def update(self, dt: typing.SupportsFloat | typing.SupportsIndex) -> bool:
        """
        Draws the texture again if anything has changed; returns whether it did.
        """
    def use_pointer(self, canvas: _Canvas, camera: _Camera, occluders: collections.abc.Sequence[typing.Any] = []) -> None:
        """
        The window's pointer works the panel where its ray from the camera meets the mesh, unless an object in occluders is nearer.
        """
    @property
    def mesh(self) -> _Mesh:
        """
        A plane 1 wide, showing the texture as it is.
        """
    @property
    def texture(self) -> _Texture:
        ...
    @property
    def ui(self) -> Document:
        ...
class Svg:
    """
    An SVG picture for an interface: an icon, a logo, a diagram. Drawn at the size it is shown. What the file gives no colour, and what it gives currentColor, has the colour of the text.
    """
    @staticmethod
    def load(path: os.PathLike | str | bytes) -> Svg:
        """
        None, and a line in the log, if it cannot be read.
        """
    @staticmethod
    def parse(text: str) -> Svg:
        """
        From '<svg ...>...</svg>'.
        """
    def texture(self, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex, color: typing.Any = 'white') -> _Texture:
        """
        The picture that many pixels large, also for a material.
        """
    @property
    def height(self) -> float:
        ...
    @property
    def in_text_color(self) -> bool:
        """
        Nothing in it has a colour of its own.
        """
    @property
    def width(self) -> float:
        ...
class Switch(Checkbox):
    """
    A Checkbox that looks like a sliding switch.
    """
    def __init__(self, text: str = '', value: bool = False) -> None:
        ...
class Table(Element):
    """
    Things in rows, with a column for each of what there is to say about them. rows is a list, or any sequence, of objects or dicts; it may change, and is looked at every frame, for what is seen. range(n) is for rows that are only a number. A press on the name of a column sorts by it, the border behind the name makes it wider, and Control+C copies the rows that are selected.
    """
    def __init__(self, rows: typing.Any) -> None:
        ...
    def add_column(self, name: str, value: typing.Any, *, width: typing.SupportsFloat | typing.SupportsIndex | None = None, decimals: typing.SupportsInt | typing.SupportsIndex = -1, align: str | None = None, grow: typing.SupportsFloat | typing.SupportsIndex = 0.0, sortable: bool = True, class_name: typing.Any = None, content: typing.Any = None, tooltip: str = '') -> Table:
        """
        value is the name of an attribute (or a key) of the rows, or a function of a row; what it gives may be a number, shown with that many decimals, or a text. class_name(row) gives classes for the stylesheet, and content(row, cell) puts something else than the text into the cell. The room that is left goes to the columns that grow, or to the first one of text. Returns self.
        """
    def clear_columns(self) -> None:
        ...
    def column_width(self, column: typing.Any) -> float:
        """
        Of a column by its name or number.
        """
    def on_activate(self, handler: collections.abc.Callable) -> Table:
        """
        A double click or Enter. Returns self.
        """
    def on_select(self, handler: collections.abc.Callable) -> Table:
        """
        Calls handler(row) when the user selects one. Returns self.
        """
    def on_selection(self, handler: collections.abc.Callable) -> Table:
        """
        Calls handler(rows) with all that are selected. Returns self.
        """
    def refresh(self) -> None:
        """
        Sorts, filters and fills anew: what the order hangs on has changed.
        """
    def row(self, index: typing.SupportsInt | typing.SupportsIndex) -> Element:
        """
        The element of a row, or None if it is not one that is seen.
        """
    def scroll_to_row(self, index: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def set_column_width(self, column: typing.Any, width: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_filter(self, filter: typing.Any) -> None:
        """
        Shows only the rows for which filter(row) is true; None: all. Asked again at refresh().
        """
    def set_live(self, live: bool) -> None:
        """
        False: asks only after refresh(), and not every frame.
        """
    def set_menu(self, fill: collections.abc.Callable) -> Table:
        """
        fill(row, menu) for the right mouse button; row is None for the space under the rows. Returns self.
        """
    def set_multiple(self, multiple: bool = True) -> None:
        """
        Several rows can be selected, with Control and Shift.
        """
    def set_row_class(self, class_name: typing.Any) -> None:
        """
        class_name(row) gives classes for the stylesheet.
        """
    def sort_by(self, column: typing.Any, descending: bool = False) -> None:
        """
        By a column, its name or number.
        """
    def unsort(self) -> None:
        """
        In the order of the rows again.
        """
    @property
    def count(self) -> int:
        ...
    @property
    def descending(self) -> bool:
        ...
    @property
    def rows(self) -> typing.Any:
        ...
    @rows.setter
    def rows(self, arg1: typing.Any) -> None:
        ...
    @property
    def selected(self) -> typing.Any:
        """
        The row chosen last, or None. It is kept by its place in the rows: after one is put in or taken out before it, set it again.
        """
    @selected.setter
    def selected(self, arg1: typing.Any) -> None:
        ...
    @property
    def selected_index(self) -> int | None:
        ...
    @selected_index.setter
    def selected_index(self, arg1: typing.SupportsInt | typing.SupportsIndex | None) -> None:
        ...
    @property
    def selected_text(self) -> str:
        """
        What Control+C copies: a line for each row, with a tab between the columns.
        """
    @property
    def selection(self) -> list:
        ...
    @property
    def shown_count(self) -> int:
        """
        Those that the filter lets through.
        """
    @property
    def sorted_by(self) -> str | None:
        """
        The name of a column, or None.
        """
class Tabs(Element):
    def __init__(self) -> None:
        ...
    def add_page(self, name: str, on_close: typing.Any = None) -> Fields:
        """
        Adds a page and returns it to be filled. With on_close() it has a cross, and stays if that returns False.
        """
    def on_change(self, handler: collections.abc.Callable) -> Tabs:
        ...
    def remove_page(self, page: Element) -> None:
        ...
    def set_page_name(self, page: Element, name: str) -> None:
        ...
    @property
    def count(self) -> int:
        ...
    @property
    def selected(self) -> int:
        ...
    @selected.setter
    def selected(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class TextArea(TextInput):
    """
    Text of many lines to type in; its text is `text`.
    """
    def __init__(self, text: str = '', placeholder: str = '', code: bool = False) -> None:
        """
        code: a font of one width, numbered lines that are not broken, and Tab to indent.
        """
    def go_to_line(self, line: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def on_change(self, handler: collections.abc.Callable) -> TextArea:
        """
        Calls handler(text) at every edit. Returns self.
        """
    def set_marked_line(self, line: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Where an error is, say; below 0: none.
        """
    @property
    def column(self) -> int:
        ...
    @property
    def line(self) -> int:
        """
        Where the caret is, from 0.
        """
class TextField(TextInput):
    """
    One line to type in; its text is `text`.
    """
    def __init__(self, text: str = '', placeholder: str = '') -> None:
        ...
    def on_change(self, handler: collections.abc.Callable) -> TextField:
        """
        Calls handler(text) at every edit. Returns self.
        """
    def on_submit(self, handler: collections.abc.Callable) -> TextField:
        """
        Calls handler(text) at Enter. Returns self.
        """
class TextInput(Element):
    """
    What a TextField and a TextArea have in common.
    """
    def insert_text(self, text: str) -> None:
        """
        In place of the selection, as if it had been typed.
        """
    def redo(self) -> bool:
        ...
    def select_all(self) -> None:
        ...
    def set_read_only(self, read_only: bool = True) -> None:
        ...
    def undo(self) -> bool:
        """
        Returns whether there was something.
        """
    @property
    def selected_text(self) -> str:
        ...
class Tree(Element):
    """
    Things in things. children(node) gives what is in a node, and for None the outermost ones; a node is any object that can be a key of a dict. row(node) gives its name, or a dict with text, icon (an Svg), note, tooltip, class_name and selected. It asks every frame, for what is open.
    """
    selected: typing.Any
    def __init__(self, children: collections.abc.Callable, row: typing.Any = None) -> None:
        ...
    def is_open(self, node: typing.Any) -> bool:
        ...
    def on_activate(self, handler: collections.abc.Callable) -> Tree:
        """
        A double click or Enter. Returns self.
        """
    def on_rename(self, handler: collections.abc.Callable) -> Tree:
        """
        Lets a name be typed in its place, with F2 or rename(); calls handler(node, name). Returns self.
        """
    def on_select(self, handler: collections.abc.Callable) -> Tree:
        """
        Calls handler(node) when the user selects one. Returns self.
        """
    def refresh(self) -> None:
        ...
    def rename(self, node: typing.Any) -> None:
        ...
    def reveal(self, node: typing.Any) -> bool:
        """
        Opens what it is in and scrolls to it.
        """
    def row(self, index: typing.SupportsInt | typing.SupportsIndex) -> Element:
        ...
    def set_live(self, live: bool) -> None:
        """
        False: asks only after refresh().
        """
    def set_menu(self, fill: collections.abc.Callable) -> Tree:
        """
        fill(node, menu) for the right mouse button; node is None for the space under the rows. Returns self.
        """
    def set_movable(self, move: collections.abc.Callable, accepts: typing.Any = None, kind: str = 'node') -> Tree:
        """
        Nodes can be dragged into each other: calls move(node, onto), onto None for the outside, if accepts(node, onto). Elsewhere they can be dropped as `kind`. Returns self.
        """
    def set_open(self, node: typing.Any, open: bool = True) -> None:
        ...
    def set_open_levels(self, levels: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        How many levels are open from the start.
        """
    @property
    def count(self) -> int:
        """
        Rows, seen or not.
        """
    @property
    def under_pointer(self) -> typing.Any:
        ...
class VectorField(Element):
    """
    Three numbers next to each other.
    """
    value: _Vector3
    def __init__(self, value: _Vector3 = ..., step: typing.SupportsFloat | typing.SupportsIndex = 0.1) -> None:
        ...
    def field(self, axis: typing.SupportsInt | typing.SupportsIndex) -> NumberField:
        """
        The NumberField of an axis, 0 to 2.
        """
    def on_change(self, handler: collections.abc.Callable) -> VectorField:
        ...
def light_theme() -> str:
    """
    The light theme's variables, as CSS for add_style_sheet.
    """
