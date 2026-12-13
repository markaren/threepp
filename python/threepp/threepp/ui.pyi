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
import numpy
import numpy.typing
import os
import typing
from . import Camera as _Camera, Canvas as _Canvas, Color as _Color, Font as _Font, Mesh as _Mesh, Plot as _Plot, Texture as _Texture, Vector3 as _Vector3
__all__: list[str] = ['Button', 'Checkbox', 'ColorField', 'Divider', 'Dock', 'Document', 'Drawing', 'Element', 'Event', 'Fields', 'ImageView', 'Label', 'NumberField', 'Painter', 'Panel', 'Plot', 'Progress', 'Section', 'Select', 'Slider', 'Sparkline', 'Surface', 'Svg', 'Switch', 'Tabs', 'TextField', 'light_theme']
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
class Divider(Element):
    """
    The border between the elements before and after it in a row or a column, which the user drags to make one larger and the other smaller. A double click goes back to the sizes they had at first.
    """
    def __init__(self) -> None:
        ...
class Dock(Element):
    """
    The frame of an application: panels at the sides of a view, resized by the borders between them and dragged by their titles to another side, or into the open. A side is 'left', 'right', 'bottom', or None for floating.
    """
    def __init__(self) -> None:
        ...
    def add_panel(self, title: str, side: str | None = 'left') -> Panel:
        """
        A new panel, after those already at that side.
        """
    def dock(self, panel: Panel, side: str, index: typing.SupportsInt | typing.SupportsIndex = -1) -> None:
        """
        Puts a panel at a side, as number `index` there (below 0: last).
        """
    def panels(self, side: str | None) -> list[Panel]:
        """
        Those at a side, in order.
        """
    def set_side_size(self, side: str, size: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        The width of the left or right side, the height of the bottom one.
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
    def wheel(self, notches: typing.SupportsFloat | typing.SupportsIndex) -> bool:
        ...
    @property
    def focused(self) -> Element:
        ...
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
        Calls handler(event) on 'click', 'dblclick', 'pointerdown', 'pointerup', 'pointermove', 'pointerenter', 'pointerleave', 'wheel', 'keydown', 'keyup', 'text', 'focus', 'blur' or 'change', of this element and of those in it. Returns an id for off().
        """
    def on_click(self, handler: collections.abc.Callable) -> Element:
        """
        Calls handler() on a click. Returns self.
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
    def number(self, name: str, target: typing.Any, attribute: typing.Any = None, step: typing.SupportsFloat | typing.SupportsIndex = 0.1, on_change: typing.Any = None) -> NumberField:
        """
        A number to type in. Bound: target is an object (or a dict) and attribute the name in it, which the control shows every frame and writes when used. Otherwise target is the first value, and attribute is left out.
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
    def select(self, name: str, target: typing.Any, attribute: typing.Any = None, *, options: collections.abc.Sequence[str], on_change: typing.Any = None) -> Select:
        """
        One of `options`, by its index. Bound: target is an object (or a dict) and attribute the name in it, which the control shows every frame and writes when used. Otherwise target is the first value, and attribute is left out.
        """
    def separator(self) -> Element:
        ...
    def slider(self, name: str, target: typing.Any, attribute: typing.Any = None, min: typing.SupportsFloat | typing.SupportsIndex = 0.0, max: typing.SupportsFloat | typing.SupportsIndex = 1.0, step: typing.SupportsFloat | typing.SupportsIndex = 0.0, on_change: typing.Any = None) -> Slider:
        """
        A slider with its number next to it. Bound: target is an object (or a dict) and attribute the name in it, which the control shows every frame and writes when used. Otherwise target is the first value, and attribute is left out.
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
class NumberField(TextField):
    def __init__(self, value: typing.SupportsFloat | typing.SupportsIndex = 0.0, step: typing.SupportsFloat | typing.SupportsIndex = 1.0, decimals: typing.SupportsInt | typing.SupportsIndex = -1) -> None:
        ...
    def on_change(self, handler: collections.abc.Callable) -> NumberField:
        """
        Calls handler(value) when the user changes it. Returns self.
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
class Panel(Fields):
    """
    A box with a title and rows. On the root it floats at the top left until its style says otherwise.
    """
    collapsed: bool
    def __init__(self, title: str = '', movable: bool = False, collapsible: bool = False, resizable: bool = False) -> None:
        """
        movable: dragged by its title. collapsible: folded by a double click on it. resizable: pulled by its edges.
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
    def __init__(self, value: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    @property
    def value(self) -> float:
        ...
    @value.setter
    def value(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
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
class Tabs(Element):
    def __init__(self) -> None:
        ...
    def add_page(self, name: str) -> Fields:
        """
        Adds a page and returns it to be filled.
        """
    def on_change(self, handler: collections.abc.Callable) -> Tabs:
        ...
    @property
    def selected(self) -> int:
        ...
    @selected.setter
    def selected(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class TextField(Element):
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
    def select_all(self) -> None:
        ...
def light_theme() -> str:
    """
    The light theme's variables, as CSS for add_style_sheet.
    """
