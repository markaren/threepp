"""
Figures: charts in two and three dimensions, in files, windows and interfaces.
"""
from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import os
import threepp.threepp.ui
import typing
import typing_extensions
from . import Canvas as _Canvas, Object3D as _Object3D, ui as _ui
__all__: list[str] = ['Axes', 'Colormap', 'Drawing', 'Field', 'Figure', 'Frames', 'Groups', 'Mark', 'Picture', 'Series', 'Series3', 'Stack', 'Streamlines', 'Surface', 'Theme', 'View', 'Window', 'set_theme']
class Axes:
    """
    One plot of a Figure, from fig[row, col].
    """
    def arrows(self, x: typing.Any, y: typing.Any, u: typing.Any, v: typing.Any, *, label: str = '', color: typing.Any = None, map: typing.Any = None, range: typing.Any = None, scale: typing.SupportsFloat | typing.SupportsIndex = 0.0, width: typing.SupportsFloat | typing.SupportsIndex = 1.5) -> Drawing:
        """
        An arrow (u, v) at each (x, y); map colours them by length.
        """
    def arrows3(self, x: typing.Any, y: typing.Any, z: typing.Any, u: typing.Any, v: typing.Any, w: typing.Any, *, label: str = '', color: typing.Any = None, map: typing.Any = None, range: typing.Any = None, scale: typing.SupportsFloat | typing.SupportsIndex = 0.0, width: typing.SupportsFloat | typing.SupportsIndex = 2.5) -> Drawing:
        """
        An arrow (u, v, w) from each (x, y, z): velocities, forces, normals. map colours them by length; scale is how many units of the axes one of theirs is, if it should not be what fits.
        """
    def auto_limits(self) -> typing_extensions.Self:
        ...
    def band(self, x: typing.Any, low: typing.Any, high: typing.Any, *, label: str = '', color: typing.Any = None, opacity: typing.SupportsFloat | typing.SupportsIndex = 0.22, edge: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> Drawing:
        """
        Between two lines: a tolerance, a confidence interval.
        """
    def bare(self, on: bool = True) -> typing_extensions.Self:
        """
        Without axes, ticks and grid.
        """
    def bars(self, names: typing.Any, heights: typing.Any = None, *, label: str = '', color: typing.Any = None, horizontal: bool = False, stacked: bool = False, from_: typing.Any = None, errors: typing.Any = None, numbers: bool = False, colors: typing.Any = None, width: typing.SupportsFloat | typing.SupportsIndex = 0.72, opacity: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> Series:
        """
        Bars: bars({'a': 3, 'b': 5}), bars(names, heights) or bars(x, heights). Call it again for a second set beside the first, or stacked=True on top of it; bars of one name stand together. from_ is where each starts, if not at zero: a range, a step of a plan. In polar axes they stand around the middle: a wind rose.
        """
    def bars3(self, heights: typing.Any, x: typing.Any = None, y: typing.Any = None, *, label: str = '', color: typing.Any = None, map: typing.Any = None, range: typing.Any = None, width: typing.SupportsFloat | typing.SupportsIndex = 0.7, bar: bool = False) -> Field:
        """
        heights[row, column] as bars that stand on a floor.
        """
    def box(self, groups: typing.Any, *, names: typing.Any = None, label: str = '', color: typing.Any = None, colors: typing.Any = None, horizontal: bool = False, points: bool = False, width: typing.SupportsFloat | typing.SupportsIndex = 0.6, opacity: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> Groups:
        """
        Median, quartiles and reach of each group: box({'PID': samples, 'MPC': samples}). points=True draws the samples too.
        """
    def circle(self, x: typing.Any, y: typing.Any, radius: typing.Any, *, label: str = '', color: typing.Any = None, opacity: typing.SupportsFloat | typing.SupportsIndex = 0.22, edge: typing.SupportsFloat | typing.SupportsIndex = 1.5, dash: typing.Any = None) -> Drawing:
        """
        A circle, or one for each number, in units of the axes. Turns equal() on.
        """
    def clear(self) -> None:
        ...
    def contour(self, z: typing.Any, x: typing.Any = None, y: typing.Any = None, *, label: str = '', map: typing.Any = None, range: typing.Any = None, levels: typing.Any = 10, fill: bool = True, lines: bool = True, numbers: bool = False, color: typing.Any = None, width: typing.SupportsFloat | typing.SupportsIndex = 1.2, bar: bool = True, opacity: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> Field:
        """
        Lines of equal z[row, column] with the colours between them. levels is about how many, or the levels themselves, with nothing filled past them; numbers writes them on the lines.
        """
    def ellipse(self, x: typing.Any, y: typing.Any, a: typing.Any, b: typing.Any, angle: typing.Any = 0.0, *, label: str = '', color: typing.Any = None, opacity: typing.SupportsFloat | typing.SupportsIndex = 0.22, edge: typing.SupportsFloat | typing.SupportsIndex = 1.5, dash: typing.Any = None) -> Drawing:
        """
        An ellipse, or one for each number: its middle, its two radii, and its angle in radians, anticlockwise.
        """
    def equal(self, on: bool = True) -> typing_extensions.Self:
        """
        One unit of x as long as one of y, and of z in three dimensions.
        """
    def error_bars(self, x: typing.Any, y: typing.Any, errors: typing.Any, *, low: typing.Any = None, label: str = '', color: typing.Any = None, width: typing.SupportsFloat | typing.SupportsIndex = 1.5, cap: typing.SupportsFloat | typing.SupportsIndex = 5.0, marker: typing.Any = 'o', size: typing.SupportsFloat | typing.SupportsIndex = 7.0) -> Series:
        """
        Points with how far each may be off; low for another length downwards.
        """
    def frames(self, poses: typing.Any, *, size: typing.SupportsFloat | typing.SupportsIndex = 0.0, width: typing.SupportsFloat | typing.SupportsIndex = 3.0, names: typing.Any = None) -> Frames:
        """
        Coordinate frames from their matrices, [4, 4] or [n, 4, 4]: x in red, y in green, z in blue, each `size` units of the plot long.
        """
    def function(self, f: typing.Any, start: typing.SupportsFloat | typing.SupportsIndex, stop: typing.SupportsFloat | typing.SupportsIndex, *, label: str = '', color: typing.Any = None, width: typing.SupportsFloat | typing.SupportsIndex = 2.0, dash: typing.Any = None, fill: typing.SupportsFloat | typing.SupportsIndex = 0.0, opacity: typing.SupportsFloat | typing.SupportsIndex = 1.0, count: typing.SupportsInt | typing.SupportsIndex = 600) -> Series:
        """
        y = f(x), of an array or of one number at a time.
        """
    def grid(self, on: bool) -> typing_extensions.Self:
        ...
    def heatmap(self, z: typing.Any, x: typing.Any = None, y: typing.Any = None, *, label: str = '', map: typing.Any = None, range: typing.Any = None, smooth: bool = False, bar: bool = True, opacity: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> Field:
        """
        z[row, column] as colours, the first row at the lowest y. x and y are its coordinates, or (low, high). In polar axes they are the angle and the distance: what a sonar or a radar sees.
        """
    def hexbin(self, x: typing.Any, y: typing.Any, *, label: str = 'count', map: typing.Any = None, across: typing.SupportsInt | typing.SupportsIndex = 40, log: bool = False, bar: bool = True) -> Drawing:
        """
        Where many points are: counts in hexagons, so many of them across.
        """
    def histogram(self, samples: typing.Any, *, label: str = '', color: typing.Any = None, bins: typing.SupportsInt | typing.SupportsIndex = 0, range: typing.Any = None, density: bool = False, curve: bool = False, opacity: typing.SupportsFloat | typing.SupportsIndex = 0.75) -> Drawing:
        """
        How samples are distributed. Without bins there are as many as the data asks for; curve draws a smooth estimate over them.
        """
    def hline(self, y: typing.Any, label: str = '', *, color: typing.Any = None, width: typing.SupportsFloat | typing.SupportsIndex = 1.5, dash: typing.Any = '--') -> Drawing:
        """
        A line across, with its name at its end: a limit, a target.
        """
    def hspan(self, low: typing.Any, high: typing.Any, label: str = '', *, color: typing.Any = None, opacity: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> Drawing:
        """
        Shades a range of y.
        """
    def image(self, picture: typing.Any, x: typing.Any = None, y: typing.Any = None) -> Picture:
        """
        A picture as a camera gives it, [row, column, channel] from the top: bytes, numbers from 0 to 1, or a mask.
        """
    def legend(self, where: typing.Any) -> typing_extensions.Self:
        """
        'top', 'ends' (each name where its line ends), 'right', 'inside' or None.
        """
    def line(self, x: typing.Any = None, y: typing.Any = None, *, label: str = '', color: typing.Any = None, width: typing.SupportsFloat | typing.SupportsIndex = 2.0, dash: typing.Any = None, fill: typing.SupportsFloat | typing.SupportsIndex = 0.0, marker: typing.Any = None, size: typing.SupportsFloat | typing.SupportsIndex = 7.0, step: typing.Any = None, values: typing.Any = None, map: typing.Any = None, range: typing.Any = None, color_label: str = '', glow: typing.SupportsFloat | typing.SupportsIndex | None = None, opacity: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> Series:
        """
        A line: line(x, y), line(y), or line() to add(x, y) to.
        
        dash is '-', '--', ':' or '-.'; fill the opacity of the area down to zero; marker 'o', 's', 'D', '^', 'v', '+', 'x', '*' or 'h'; step 'after', 'before' or 'middle'. values, one for each point, colour it by map.
        """
    def line3(self, x: typing.Any = None, y: typing.Any = None, z: typing.Any = None, *, label: str = '', color: typing.Any = None, width: typing.SupportsFloat | typing.SupportsIndex = 3.0, values: typing.Any = None, map: typing.Any = None, range: typing.Any = None, color_label: str = '', shadow: bool = True, opacity: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> Series3:
        """
        A line through space, or nothing yet to add(x, y, z) to: a trajectory, with its shadow on the floor.
        """
    def note(self, x: typing.Any, y: typing.Any, text: str, *, color: typing.Any = None, dx: typing.SupportsFloat | typing.SupportsIndex = 28.0, dy: typing.SupportsFloat | typing.SupportsIndex = -28.0, arrow: bool = True) -> Drawing:
        """
        Text beside a point, at the side where there is room.
        """
    def note3(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex, text: str, *, color: typing.Any = None, dx: typing.SupportsFloat | typing.SupportsIndex = 28.0, dy: typing.SupportsFloat | typing.SupportsIndex = -28.0, arrow: bool = True) -> Drawing:
        """
        Text beside a point in space.
        """
    def object(self) -> _Object3D:
        """
        What is in axes of three dimensions as meshes for a scene, where they are lit, cast shadows and can be path traced. The floor is 1 wide, y is up.
        """
    def pie(self, parts: typing.Any, *, names: typing.Any = None, colors: typing.Any = None, hole: typing.SupportsFloat | typing.SupportsIndex = 0.62, shares: bool = True, middle: str = '') -> Drawing:
        """
        Parts of a whole: pie({'a': 3, 'b': 5}). hole=0 has none; middle is said in it.
        """
    def polar(self, compass: bool = False) -> typing_extensions.Self:
        """
        x is an angle in radians and y the distance from the middle. With compass, zero is up and angles go clockwise. x_limits() leaves a sector of it: the fan of a sonar.
        """
    def polygon(self, x: typing.Any, y: typing.Any, *, label: str = '', color: typing.Any = None, opacity: typing.SupportsFloat | typing.SupportsIndex = 0.22, edge: typing.SupportsFloat | typing.SupportsIndex = 1.5, dash: typing.Any = None) -> Drawing:
        """
        The outline of an area: a zone, a room, a harbour. A NaN parts one from the next. opacity is of what is inside, edge the width of the line around it.
        """
    def proportions(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> typing_extensions.Self:
        """
        The sides of the box of three dimensions, where equal() does not say them.
        """
    def rectangle(self, x: typing.Any, y: typing.Any, length: typing.Any, width: typing.Any, angle: typing.Any = 0.0, *, label: str = '', color: typing.Any = None, opacity: typing.SupportsFloat | typing.SupportsIndex = 0.22, edge: typing.SupportsFloat | typing.SupportsIndex = 1.5, dash: typing.Any = None) -> Drawing:
        """
        A rectangle, or one for each number: its middle, its length along x and width along y before it is turned, and its angle in radians, anticlockwise. A vehicle at its heading.
        """
    def remove(self, mark: Mark) -> None:
        ...
    def scatter(self, x: typing.Any = None, y: typing.Any = None, *, label: str = '', color: typing.Any = None, size: typing.SupportsFloat | typing.SupportsIndex = 7.0, marker: typing.Any = None, sizes: typing.Any = None, values: typing.Any = None, map: typing.Any = None, range: typing.Any = None, color_label: str = '', opacity: typing.SupportsFloat | typing.SupportsIndex = 0.85, trend: bool = False) -> Series:
        """
        Points. sizes makes each one's area follow a number, values its colour; trend draws the least-squares line.
        """
    def scatter3(self, x: typing.Any = None, y: typing.Any = None, z: typing.Any = None, *, label: str = '', color: typing.Any = None, size: typing.SupportsFloat | typing.SupportsIndex = 9.0, sizes: typing.Any = None, values: typing.Any = None, map: typing.Any = None, range: typing.Any = None, color_label: str = '', drop: bool = False, opacity: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> Series3:
        """
        Balls in space, or nothing yet to add(x, y, z) to; drop hangs each on a line from the floor.
        """
    def spectrogram(self, signal: typing.Any, rate: typing.SupportsFloat | typing.SupportsIndex, *, label: str = 'dB', map: typing.Any = None, range: typing.Any = None, bar: bool = True) -> Field:
        """
        Power against frequency and time.
        """
    def spectrum(self, signal: typing.Any, rate: typing.SupportsFloat | typing.SupportsIndex, *, label: str = '', color: typing.Any = None, width: typing.SupportsFloat | typing.SupportsIndex = 1.5, fill: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> Series:
        """
        Power against frequency (Welch), in dB. rate is in samples per second.
        """
    def stack(self, x: typing.Any, ys: typing.Any, *, labels: typing.Any = None, colors: typing.Any = None, share: bool = False, opacity: typing.SupportsFloat | typing.SupportsIndex = 0.9) -> Stack:
        """
        Areas on top of each other, and downwards what is below zero: {'hydro': y, 'wind': y}, or a list of them and labels.
        """
    def stem(self, x: typing.Any, y: typing.Any = None, *, label: str = '', color: typing.Any = None, width: typing.SupportsFloat | typing.SupportsIndex = 2.0, size: typing.SupportsFloat | typing.SupportsIndex = 7.0) -> Series:
        """
        A line from zero to each point.
        """
    def streamlines(self, u: typing.Any, v: typing.Any, x: typing.Any = None, y: typing.Any = None, *, label: str = '', color: typing.Any = None, map: typing.Any = None, range: typing.Any = None, density: typing.SupportsFloat | typing.SupportsIndex = 1.0, width: typing.SupportsFloat | typing.SupportsIndex = 1.5) -> Streamlines:
        """
        Lines along the field (u, v)[row, column]; map colours them by speed.
        """
    def surface(self, z: typing.Any, x: typing.Any = None, y: typing.Any = None, *, label: str = '', map: typing.Any = None, range: typing.Any = None, color: typing.Any = None, values: typing.Any = None, lines: typing.SupportsInt | typing.SupportsIndex = 20, contours: typing.SupportsInt | typing.SupportsIndex = 0, floor: bool = False, solid: bool = False, bar: bool = True, opacity: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> Surface:
        """
        z[row, column] as a lit surface. x and y are its coordinates or (low, high); as two-dimensional arrays they give it any shape. values colours it by another quantity, contours draws lines of equal height on it, floor the same as a map under it, and solid gives it sides down to the floor: a block of land, a body of water.
        """
    def table(self, cells: typing.Any, rows: collections.abc.Sequence[str], columns: collections.abc.Sequence[str], *, label: str = '', map: typing.Any = None, range: typing.Any = None, numbers: bool = True, decimals: typing.SupportsInt | typing.SupportsIndex = 2, bar: bool = False) -> Field:
        """
        A table as colours: a confusion matrix, correlations. Its first row is at the top.
        """
    def text(self, x: typing.Any, y: typing.Any, text: str, *, color: typing.Any = None) -> Drawing:
        """
        Text with its middle at a point.
        """
    def text3(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex, text: str, *, color: typing.Any = None) -> Drawing:
        """
        Text with its middle at a point in space.
        """
    def title(self, text: str) -> typing_extensions.Self:
        ...
    def uncertainty(self, x: typing.Any, y: typing.Any, covariance: typing.Any, *, deviations: typing.SupportsFloat | typing.SupportsIndex = 2.0, label: str = '', color: typing.Any = None, opacity: typing.SupportsFloat | typing.SupportsIndex = 0.22, edge: typing.SupportsFloat | typing.SupportsIndex = 1.5, dash: typing.Any = None) -> Drawing:
        """
        How far a position may be off: the ellipse of its covariance, [2, 2] or [n, 2, 2], so many standard deviations out.
        """
    def view(self, azimuth: typing.SupportsFloat | typing.SupportsIndex, elevation: typing.SupportsFloat | typing.SupportsIndex, zoom: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> typing_extensions.Self:
        """
        Where three dimensions are seen from, in degrees.
        """
    def violin(self, groups: typing.Any, *, names: typing.Any = None, label: str = '', color: typing.Any = None, colors: typing.Any = None, horizontal: bool = False, points: bool = False, width: typing.SupportsFloat | typing.SupportsIndex = 0.6, opacity: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> Groups:
        """
        The shape of each group's distribution, with its quartiles: violin({'PID': samples, 'MPC': samples}).
        """
    def vline(self, x: typing.Any, label: str = '', *, color: typing.Any = None, width: typing.SupportsFloat | typing.SupportsIndex = 1.5, dash: typing.Any = '--') -> Drawing:
        """
        The same upright: when something happened.
        """
    def vspan(self, low: typing.Any, high: typing.Any, label: str = '', *, color: typing.Any = None, opacity: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> Drawing:
        """
        Shades a range of x.
        """
    def window(self, units: typing.SupportsFloat | typing.SupportsIndex) -> typing_extensions.Self:
        """
        Show the last `units` of x and let go of what is older: a live plot.
        """
    def x_format(self, format: typing.Any) -> typing_extensions.Self:
        """
        How numbers are written: '%.1f s', or a function that gives the text of one.
        """
    def x_label(self, text: str) -> typing_extensions.Self:
        """
        Text may have x^{2} and x_{i} in it.
        """
    def x_limits(self, start: typing.Any, stop: typing.Any) -> typing_extensions.Self:
        """
        Without them they follow the data.
        """
    def x_log(self, on: bool = True) -> typing_extensions.Self:
        ...
    def x_ticks(self, ticks: collections.abc.Sequence[tuple[typing.SupportsFloat | typing.SupportsIndex, str]]) -> typing_extensions.Self:
        """
        [(where, text), ...]
        """
    def x_time(self, on: bool = True) -> typing_extensions.Self:
        """
        x is in seconds since 1970 (UTC). Dates do this by themselves.
        """
    def y_format(self, format: typing.Any) -> typing_extensions.Self:
        ...
    def y_label(self, text: str) -> typing_extensions.Self:
        ...
    def y_limits(self, start: typing.Any, stop: typing.Any) -> typing_extensions.Self:
        """
        High before low turns the axis round.
        """
    def y_log(self, on: bool = True) -> typing_extensions.Self:
        ...
    def y_ticks(self, ticks: collections.abc.Sequence[tuple[typing.SupportsFloat | typing.SupportsIndex, str]]) -> typing_extensions.Self:
        ...
    def y_time(self, on: bool = True) -> typing_extensions.Self:
        ...
    def z_format(self, format: typing.Any) -> typing_extensions.Self:
        ...
    def z_label(self, text: str) -> typing_extensions.Self:
        ...
    def z_limits(self, start: typing.SupportsFloat | typing.SupportsIndex, stop: typing.SupportsFloat | typing.SupportsIndex) -> typing_extensions.Self:
        ...
    @property
    def marks(self) -> list[Mark]:
        ...
    @property
    def x_range(self) -> tuple[float, float]:
        """
        The limits of x as last drawn.
        """
    @property
    def y_range(self) -> tuple[float, float]:
        """
        The limits of y as last drawn.
        """
class Colormap:
    """
    Numbers to colours: a name ('viridis', 'magma', 'ice', 'ember', 'blues', 'balance', 'compass', 'terrain', ...; '_r' turns it round) or a list of colours.
    """
    @staticmethod
    def names() -> list[str]:
        ...
    def __call__(self, t: typing.SupportsFloat | typing.SupportsIndex) -> tuple[float, float, float, float]:
        """
        (r, g, b, a) at t, from 0 to 1.
        """
    def __init__(self, colors: typing.Any = 'viridis') -> None:
        ...
    def reversed(self) -> Colormap:
        ...
class Drawing(Mark):
    """
    A mark made of a few numbers or lists of them: a band, a histogram, arrows, a limit, a note, a circle.
    """
    def set(self, *args) -> None:
        """
        Replace what it is made of. It takes what the method that made it took, in that order: band = fig.band(x, low, high), and then band.set(x, lower, higher). Of a shape, what is left out at the end stays as it was: circle.set(x, y).
        """
class Field(Mark):
    """
    A mark on a grid, which can change.
    """
    def set(self, z: typing.Any, x: typing.Any = None, y: typing.Any = None) -> None:
        """
        Replace the values [row, column], over the same x and y if they are left out.
        """
class Figure(Axes):
    """
    A figure. It is a grid of axes, fig[row, col], which grows as you ask for them, and is itself the first of them:
    
        fig = plt.Figure('Step response', x_label='time [s]')
        fig.line(t, y, label='measured')
        fig[0, 1].histogram(errors)
        fig.save('step.png')    # or .svg, .pdf
        fig.show()              # a window to zoom, pan and read values in
    
    In a notebook, a figure at the end of a cell shows itself.
    """
    def __getitem__(self, arg0: typing.Any) -> Axes:
        ...
    def __init__(self, title: str = '', *, subtitle: str = '', caption: str = '', size: tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex] = (800.0, 500.0), theme: typing.Any = None, x_label: str = '', y_label: str = '') -> None:
        ...
    def _repr_mimebundle_(self, **kwargs) -> tuple[dict, dict]:
        ...
    def caption(self, text: str) -> typing_extensions.Self:
        """
        Small, at the bottom: where the data is from.
        """
    def columns(self, shares: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> typing_extensions.Self:
        """
        How the columns share the width: [2, 1] is two thirds and one.
        """
    def link_x(self, on: bool = True) -> typing_extensions.Self:
        """
        All axes have one range of x, zoomed and panned together.
        """
    def link_y(self, on: bool = True) -> typing_extensions.Self:
        ...
    def pdf(self) -> bytes:
        ...
    def pixels(self, scale: typing.SupportsFloat | typing.SupportsIndex = 2.0) -> numpy.typing.NDArray[numpy.uint8]:
        """
        RGBA [row, column, 4].
        """
    def png(self, scale: typing.SupportsFloat | typing.SupportsIndex = 2.0) -> bytes:
        ...
    def rows(self, shares: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> typing_extensions.Self:
        ...
    def save(self, path: os.PathLike | str | bytes, scale: typing.SupportsFloat | typing.SupportsIndex = 2.0) -> None:
        """
        Write a .png with `scale` pixels to a unit, or an .svg or .pdf, which are sharp at any size.
        """
    def show(self) -> None:
        """
        Open a window with it, until that is closed. Window is one that stays open while your program goes on.
        """
    def size(self, width: typing.SupportsFloat | typing.SupportsIndex, height: typing.SupportsFloat | typing.SupportsIndex) -> typing_extensions.Self:
        ...
    def subtitle(self, text: str) -> typing_extensions.Self:
        ...
    def svg(self) -> str:
        ...
    def theme(self, theme: typing.Any) -> typing_extensions.Self:
        """
        'dark', 'light', 'paper', 'neon' or a Theme.
        """
    def title(self, text: str) -> typing_extensions.Self:
        ...
    @property
    def height(self) -> float:
        ...
    @property
    def width(self) -> float:
        ...
class Frames(Mark):
    """
    Coordinate frames, which can move.
    """
    def set(self, poses: typing.Any) -> None:
        """
        Matrices, [4, 4] or [n, 4, 4].
        """
class Groups(Mark):
    """
    Boxes or violins, which can change.
    """
    def set(self, groups: typing.Any, *, names: typing.Any = None) -> None:
        """
        Replace the samples: {'PID': samples, 'MPC': samples}, or a list of them and names.
        """
class Mark:
    """
    Something drawn in axes.
    """
    label: str
    visible: bool
    def set_color(self, color: typing.Any) -> None:
        """
        None gives it back the theme's.
        """
class Picture(Mark):
    """
    A picture, which can change.
    """
    def set(self, picture: typing.Any) -> None:
        """
        Replace it, over the same x and y.
        """
class Series(Mark):
    """
    A mark with samples, which can change.
    """
    def __len__(self) -> int:
        ...
    @typing.overload
    def add(self, x: float, y: float, value: typing.SupportsFloat | typing.SupportsIndex | None = None) -> None:
        ...
    @typing.overload
    def add(self, x: typing.Any, y: typing.Any, value: typing.Any = None) -> None:
        """
        Append a sample, or as many as there are in two arrays. A NaN leaves a gap. value is its colour along the map.
        """
    def clear(self) -> None:
        ...
    def set(self, x: typing.Any, y: typing.Any = None, *, values: typing.Any = None, sizes: typing.Any = None, errors: typing.Any = None, low: typing.Any = None, from_: typing.Any = None) -> None:
        """
        Replace the samples: set(x, y), or set(y) against 0, 1, 2, ... What goes with them (values, sizes, errors, low, from_) stays as it was if it is left out, and there have to be as many.
        """
    @property
    def values(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Empty if it is not coloured by any.
        """
    @property
    def x(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def y(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
class Series3(Mark):
    """
    A path or points in three dimensions, which can change.
    """
    def __len__(self) -> int:
        ...
    @typing.overload
    def add(self, x: float, y: float, z: float, value: typing.SupportsFloat | typing.SupportsIndex | None = None) -> None:
        ...
    @typing.overload
    def add(self, x: typing.Any, y: typing.Any, z: typing.Any, value: typing.Any = None) -> None:
        """
        Append a sample, or as many as there are in three arrays. A NaN leaves a gap. value is its colour along the map.
        """
    def clear(self) -> None:
        ...
    def keep(self, samples: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Only the last so many stay, as a trail behind what moves; 0: all of them.
        """
    def set(self, x: typing.Any, y: typing.Any, z: typing.Any, *, values: typing.Any = None, sizes: typing.Any = None) -> None:
        """
        Replace the samples. The values and the sizes stay as they were if they are left out, and there have to be as many.
        """
    @property
    def values(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def x(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def y(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def z(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
class Stack(Mark):
    """
    Areas on top of each other, which can change.
    """
    def set(self, x: typing.Any, ys: typing.Any) -> None:
        ...
class Streamlines(Mark):
    """
    Lines along a field, which can change.
    """
    def set(self, u: typing.Any, v: typing.Any, x: typing.Any = None, y: typing.Any = None) -> None:
        ...
class Surface(Field):
    """
    A surface, which can change.
    """
    def set(self, z: typing.Any, x: typing.Any = None, y: typing.Any = None, *, values: typing.Any = None) -> None:
        """
        Replace the heights [row, column], over the same x and y if they are left out, and the values that colour it.
        """
class Theme:
    """
    The colours and sizes that do not belong to the data.
    """
    def __init__(self, name: str = 'dark') -> None:
        """
        'dark', 'light', 'paper' or 'neon'.
        """
    @property
    def axis(self) -> tuple[float, float, float, float]:
        ...
    @axis.setter
    def axis(self, arg1: typing.Any) -> None:
        ...
    @property
    def background(self) -> tuple[float, float, float, float]:
        ...
    @background.setter
    def background(self, arg1: typing.Any) -> None:
        ...
    @property
    def font_size(self) -> float:
        ...
    @font_size.setter
    def font_size(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def glow(self) -> float:
        ...
    @glow.setter
    def glow(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def grid(self) -> tuple[float, float, float, float]:
        ...
    @grid.setter
    def grid(self, arg1: typing.Any) -> None:
        ...
    @property
    def muted(self) -> tuple[float, float, float, float]:
        ...
    @muted.setter
    def muted(self, arg1: typing.Any) -> None:
        ...
    @property
    def series(self) -> list[tuple[float, float, float, float]]:
        """
        The colours marks take, in this order.
        """
    @series.setter
    def series(self, arg1: typing.Any) -> None:
        ...
    @property
    def text(self) -> tuple[float, float, float, float]:
        ...
    @text.setter
    def text(self, arg1: typing.Any) -> None:
        ...
    @property
    def title_size(self) -> float:
        ...
    @title_size.setter
    def title_size(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class View(_ui.Element):
    """
    A figure as part of an interface: ui.add(plt.View(fig)). The wheel zooms (over an axis, along it alone), a drag moves or turns, a drag with Shift zooms to a box, a double click goes back; a name in the legend hides what it names, and the right mouse button saves. A figure without a theme takes the colours of the interface.
    """
    def __init__(self, figure: Figure) -> None:
        ...
    @property
    def figure(self) -> Figure:
        ...
class Window:
    """
    A window with a figure in it, for a program that goes on meanwhile:
    
        window = plt.Window(fig)
        while window.update():
            line.add(t, measure())
    """
    def __init__(self, figure: Figure, title: str = '') -> None:
        ...
    def update(self) -> bool:
        """
        Draw a frame. False once it is closed.
        """
    @property
    def canvas(self) -> _Canvas:
        ...
    @property
    def ui(self) -> _ui.Document:
        """
        Its interface, to add buttons and sliders to.
        """
def set_theme(theme: typing.Any) -> None:
    """
    The theme of figures that are given none: 'dark' (at first), 'light', 'paper', 'neon' or a Theme.
    """
