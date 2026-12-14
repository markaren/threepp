# Plotting

`threepp::plot` draws charts in two and three dimensions. The same figure can be a file, a window, a panel in your
application, a cell in a notebook, or an object in a 3D scene.

![Terrain with a flight path, a sonar beam, streamlines, a position error, a spectrogram and a histogram in one figure](screenshots/plot_showcase.jpg)

*One figure from [plot_showcase.py](../python/examples/plot_showcase.py), terrain included.*

It is part of the library and needs no dependency and no font file. Pictures are drawn on the CPU, so saving one needs
neither a window nor a GPU, and it looks the same as on the screen with `GLRenderer` or `VulkanRenderer`.

## The first figure

```python
import numpy as np
import threepp.plot as plt

t = np.linspace(0, 10, 400)

fig = plt.Figure("Step response", x_label="time [s]", y_label="speed [m/s]")
fig.line(t, np.ones_like(t), label="wanted", dash="--")
fig.line(t, 1 - np.exp(-t) * np.cos(3 * t), label="measured", fill=0.15)

fig.save("step.png")     # or .svg, .pdf
fig.show()               # a window, until you close it
```

```cpp
#include <threepp/plot/plot.hpp>
using namespace threepp::plot;

const auto t = Values::linspace(0, 10, 400);

Figure fig({.title = "Step response"});
fig.line(t, t.map([](double) { return 1; }), {.label = "wanted", .dash = Dash::Dashed});
fig.line(t, t.map([](double v) { return 1 - std::exp(-v) * std::cos(3 * v); }), {.label = "measured", .fill = 0.15f});
fig.xLabel("time [s]").yLabel("speed [m/s]");

fig.save("step.png");
fig.show();
```

The two are one API. Names are `snake_case` in Python and `camelCase` in C++, and what is a keyword in Python is a
field of the style in C++. Numbers can be in any container: numpy arrays, lists, `std::vector<float>`, `std::array<int, 5>`,
`{1, 2, 3}`. A NaN leaves a gap in a line, and so do a masked value and a date that is none (`NaT`).

## Which chart do I want?

| To show | Call |
|---|---|
| Something over time, y against x | `line(x, y)`, `line(y)`, `function(f, 0, 10)` |
| Points, with size and colour as two more quantities | `scatter(x, y, sizes=, values=)` |
| A value for each name | `bars({"a": 3, "b": 5})` |
| Values with how far they may be off | `error_bars(x, y, errors)`, `band(x, low, high)`, `bars(..., errors=)` |
| Parts of a whole, over time | `stack(x, {"hydro": y1, "wind": y2})` |
| Parts of a whole, once | `pie({"a": 3, "b": 5})`, or bars if the parts are to be compared |
| How samples are distributed | `histogram(samples)` |
| The same for several groups | `box({"PID": s1, "MPC": s2})`, `violin(...)` |
| Where many points are | `hexbin(x, y)` |
| A quantity over x and y | `heatmap(z, x, y)`, `contour(z, x, y)`, `surface(z, x, y)` |
| A table of numbers, a confusion matrix | `table(cells, rows, columns)` |
| A camera image | `image(picture)` |
| A vector field | `arrows(x, y, u, v)`, `streamlines(u, v, x, y)` |
| What a signal consists of | `spectrum(signal, rate)`, `spectrogram(signal, rate)` |
| A beam pattern, a wind rose, what a sonar sees | `polar()`, then `line(angle, radius)`, `bars({"N": 3, ...})`, `heatmap(z, angles, ranges)` |
| Obstacles, zones, a vehicle on a map | `polygon(x, y)`, `circle(x, y, radius)`, `ellipse(...)`, `rectangle(x, y, length, width, angle)` |
| How far a position may be off | `uncertainty(x, y, covariance)` |
| Points, paths and bars in space | `scatter3(x, y, z)`, `line3(x, y, z)`, `bars3(heights)` |
| Velocities, forces, poses in space | `arrows3(x, y, z, u, v, w)`, `frames(poses)` |
| A limit, an event, a remark | `hline(1.5, "limit")`, `vline(7, "start")`, `hspan`, `vspan`, `note(x, y, "peak")`, `text`; `note3`, `text3` in space |

![Figures of every kind](screenshots/plot_gallery.jpg)

*[plot_gallery.cpp](../examples/plot/plot_gallery.cpp) has the code of each: `plot_gallery` shows them in a window with a
list to switch between them, `plot_gallery fields` opens it at that one, `plot_gallery --save out` writes them all.*

Call a method again to add to the same plot: two histograms, a line over bars, a path over a surface. Bars called twice
stand beside each other, and with `stacked=True` on top. They are matched by name, in whatever order each call has them,
and so are boxes and violins.

```python
fig.bars(["fjord", "harbour"], [2.1, 1.7], label="shadows")
fig.bars(["fjord", "harbour"], [3.4, 2.8], label="lighting", stacked=True)
```

In C++, `heatmap`, `contour`, `surface` and `bars3` take a `Grid`: numbers with the range they lie over, or a function.

```cpp
fig.contour(Grid([](double x, double y) { return std::sin(x) * y; }, {-3, 3}, {-1, 1}), {.numbers = true});
fig.heatmap(Grid(cols, rows, values, Range{0, 10}, Range{0, 5}), {.label = "depth [m]"});
```

The first row of a grid is at the lowest y. The first row of a `table` or an `image` is at the top. A picture is bytes,
numbers from 0 to 1, or a mask; numbers of any other range are a `heatmap`.

`levels=` of a contour is about how many there are, or the levels themselves. Past levels of your own nothing is filled,
and one alone is a line: `fig.contour(distance, levels=[0])`.

## Axes

The limits follow the data, the ticks are round, and labels that would collide are broken, turned or thinned out. To
decide yourself:

```python
fig.y_limits(0, 100)               # high before low turns the axis round
fig.x_log().y_log()                # limits at or below zero are those of the data
fig.equal()                        # one unit of x as long as one of y, and of z
fig.polar(compass=True)            # x is an angle in radians; zero is up, clockwise
fig.x_ticks([(0, "start"), (7, "turn")])
fig.y_format("%.1f kW")            # or a function that writes a number
fig.legend("ends")                 # 'top', 'ends', 'right', 'inside' or None
fig.grid(False)
fig.bare()                         # nothing but the data
```

Each gives back what it was called on, so they can be chained. Text may have `x^{2}` and `x_{i}` in it, Greek letters and
the usual signs.

**Dates.** `numpy.datetime64`, `datetime` or a pandas index make the axis they are along one of time, x or y, also under a
heat map and in three dimensions. A plan is bars from one date to another: `bars(steps, ends, from_=starts,
horizontal=True)`. In C++ give seconds since 1970 and call `xTime()` or `yTime()`.

**Polar axes.** `x_limits()` leaves a sector of the circle, as large as fits. That and a heat map is the picture of a sonar:

```python
fig.polar(compass=True).x_limits(-0.8, 0.8)
fig.heatmap(echo, angles, ranges, map="ember", smooth=True)    # echo[range, angle]
fig.hline(40, "range gate")                                    # a ring; vline is a bearing
```

`bars({"N": 3, "NE": 4, ...})` stand around the middle, the first of them up with `compass=True`, and can be stacked. Lines,
points, bands, histograms, contours, limits and shapes go in polar axes as well. Boxes, stacked areas, tables and pictures
do not, and say so.

## Shapes

Circles, ellipses and rectangles take one number or one for each of them, in units of the axes. Angles are in radians,
anticlockwise.

```python
fig.polygon(quay_x, quay_y, label="quay")             # a NaN parts one from the next
fig.circle([20, 41], [1, -5], [3, 4.5], label="rocks", color="tomato")
fig.uncertainty(x, y, covariances)                    # [n, 2, 2], two deviations out
fig.rectangle(x, y, 5, 2, heading, label="boat")
fig.equal()                                           # circle() does this by itself
```

`opacity=` is that of what is inside, and `edge=` the width of the line around it. Two deviations of a position in two
dimensions hold 86 % of where it may be; `deviations=2.45` holds 95 %.

## Several plots

A figure is a grid of axes, and is itself the first of them. `fig[row, col]` is any other, `fig(row, col)` in C++. There
is nothing to set up: the grid grows as you ask for them.

```python
fig = plt.Figure("Trial 12", size=(1200, 760))
fig.line(t, speed)
fig[0, 1].title("Error").histogram(errors)
fig[1, 0:2].line(t, power)         # over two columns; fig.cell(1, 0, 1, 2) in C++

fig.columns([2, 1])                # the first twice as wide
fig.link_x()                       # one range of x, zoomed and panned together
```

Plots in a column start on one line, whatever their labels take.

## In a window

`fig.show()` opens a window and returns when it is closed.

| | |
|---|---|
| Move the pointer | Read the values there |
| Wheel | Zoom about the pointer; over an axis, along it alone; with Shift, along x |
| Drag | Move the view; turn it, in three dimensions |
| Shift and drag | Zoom to a box |
| Double click | Back to everything |
| Point at a name in the legend | Bring that one forward |
| Click it | Hide it, or show it again |
| Right click | Save as PNG, SVG or PDF; copy the data to paste in a spreadsheet |

## Live data

Whatever draws gives back its mark. Keep it and add to it:

```python
fig = plt.Figure("Live", x_label="time [s]")
fig.window(10)                     # the last ten units of x; older samples are let go of
speed = fig.line(label="speed")

window = plt.Window(fig)
while window.update():             # False once it is closed
    speed.add(time(), measure())
```

`add` takes one sample or arrays of them. A line or points coloured by `values=` take the value of each as well:
`speed.add(t, v, temperature)`.

Everything can change, and by one rule: `set` takes what the method that made the mark took.

```python
heat = fig.heatmap(z)
heat.set(z)                        # over the same x and y

zone = fig.band(x, low, high)
zone.set(x, lower, higher)

boat = fig.rectangle(x, y, 5, 2, heading)
boat.set(x, y, 5, 2, heading)      # what is left out at the end stays: boat.set(x, y)

camera = fig[0, 1].image(picture)
camera.set(picture)

path = fig[0, 2].line3(label="drone")
path.keep(500)                     # a trail: only the last 500 samples stay
path.add(x, y, z)
```

In C++ it is the same, with the numbers of bands, shapes, limits and notes in braces: `boat->set({x, y, 5, 2, heading})`.
`mark.visible` and `mark.label` do what they say.

A plot is drawn again only when something about it changes. Three lines of 5000 samples that grow every frame cost about
0.7 ms a frame on a desktop PC, a path of 500 samples in three dimensions 0.6 ms and a sonar picture of 300 by 128
3.5 ms, and a plot at rest next to nothing. Of a long line only what can be told apart is drawn,
its extremes included: one of a million samples takes about 25 ms each time it changes.

## In your application

`plot::View` is a figure as an element of the [user interface](ui.md), with the mouse as above. A figure that was given no
theme takes the colours of the interface.

```cpp
ui::Document ui(canvas);
Figure fig;
fig.window(10);
auto speed = fig.line({.label = "speed"});
ui.add<View>(fig).setStyle("position: absolute; right: 12px; top: 12px; width: 420px; height: 260px");

canvas.animate([&] {
    speed->add(time, vehicle.speed());
    renderer.render(*scene, *camera);
    ui.render(renderer);
});
```

```python
view = ui.add(plt.View(fig))
view.set_style("position: absolute; right: 12px; top: 12px; width: 420px; height: 260px")
```

In a panel or a dock, `flex: 1` has it fill what there is. On a `ui::Surface` it is a screen that stands in the scene.

Figures, axes and marks are handles: a copy is the same figure, so you can keep one and give another to the view.

## Three dimensions

```python
fig.surface(z, x, y, label="height [m]", floor=True)
fig.line3(px, py, pz, values=speed, map="plasma")
fig.x_label("east [m]").z_label("height [m]")
fig.view(azimuth=-60, elevation=35).proportions(1, 1, 0.4)
```

The sides of the box are what `proportions()` says. With `equal()`, a metre is as long along z as along x and y.

```python
fig.line3(*joints.T, width=8)
fig.frames(poses, size=0.16)                          # [n, 4, 4]: x in red, y in green, z in blue
fig.arrows3([x], [y], [z], [0], [0], [-0.45], scale=1, label="load")
fig.note3(x, y, z, "45 N")
fig.equal()
```

Arrows start at their points. Without `scale=` the longest is as long as there is room for; with `scale=1` an arrow is as
long as it says, in units of the axes.

Marks of two and of three dimensions do not mix in one plot: the second kind throws. Give it a plot of its own.

Surfaces are lit, shade themselves and darken in their hollows. On a `surface`, `contours=10` draws lines of equal height,
`floor=True` a map of them under it, `values=` colours it by another quantity, and `solid=True` gives it sides down to the
floor. A block of land with the sea over its bed is two of them:

```python
fig.surface(terrain, x, y, map="terrain", range=(-1500, 1500), lines=0, solid=True)
fig.surface(np.zeros((2, 2)), (0, 8), (0, 8), color="#3f9fe0", opacity=0.45, lines=0, solid=True)
```

With x, y and z all two-dimensional, a surface can have any shape: a sphere, a hull. `x_limits`, `y_limits` and
`z_limits` cut off what lies past them, and `equal()` holds for x and y.

### As an object in a scene

`object()` gives what is in the axes as meshes. Any renderer draws them, with the scene's lights, shadows and reflections,
and the path tracer does too.

```python
plot = fig.object()                # its floor is 1 wide, y is up
plot.position.set(0, 0.75, 0)
scene.add(plot)
```

Axes, ticks and text are not part of it. Arrows and coordinate frames are.

## Files

| | |
|---|---|
| `.png` | `fig.save("a.png", scale=2)`: two pixels to a unit of the figure |
| `.svg`, `.pdf` | Sharp at any size. Fields and surfaces are pictures within them, of three pixels to a unit and at most 8190 across |

For a paper, take the theme `"paper"` and the size it will have in print. One unit is 0.75 points, so a column of 88 mm is
333 units wide:

```python
fig = plt.Figure(theme="paper", size=(333, 220), x_label="time [s]", y_label="error [m]")
fig.save("error.pdf")
```

Letters are outlines in both, so no font has to be embedded, and the text cannot be searched. `fig.pixels()` gives the
picture as an array, for a video or a test.

**Notebooks.** A figure at the end of a cell shows itself. That works without a display, on Colab as well.

## Colours

`"dark"` is the theme unless you say otherwise: `"light"`, `"paper"`, `"neon"`, or a `Theme` of your own.

```python
plt.set_theme("light")             # every figure after this
fig.theme("neon")                  # this one

mine = plt.Theme("dark")
mine.background = "#102030"
mine.series = ["#ffb020", "#22d3ee", "#ff4d9d"]
fig.theme(mine)
```

Marks take the theme's eight colours in an order in which neighbours can be told apart with the common kinds of colour
blindness. A ninth takes the first again: by then, more plots say more than more colours. `color=` takes `"tomato"`,
`"#ff8800"`, `0xff8800`, `(1, 0.5, 0)` or a `Color`.

Numbers become colours by a map, `map=`:

| | |
|---|---|
| For a quantity from low to high | `viridis` (if you say nothing), `magma`, `inferno`, `plasma`, `cividis`, `ice`, `ember`, `gray`, `blues` |
| For one with a middle: errors, correlations | `balance`, `tidal`. The middle is zero, and goes back into the background |
| For angles | `compass`, whose ends are alike |
| For heights | `terrain`, with the sea below the middle: give it a range that is even about zero |
| For depth images | `rainbow` |

`"viridis_r"` is the same turned round, and a list of colours is a map of your own: `map=["navy", "white", "crimson"]`.

## Coming from matplotlib

| matplotlib | threepp.plot |
|---|---|
| `fig, ax = plt.subplots()` | `fig = plt.Figure()` |
| `fig, axs = plt.subplots(2, 2)`, `axs[0, 1]` | `fig[0, 1]` |
| `ax.plot(x, y, "--", lw=2, label="a")`, `ax.legend()` | `fig.line(x, y, dash="--", width=2, label="a")` |
| `ax.fill_between(x, lo, hi)` | `fig.band(x, lo, hi)` |
| `ax.imshow(a)`, `ax.pcolormesh(x, y, z)`, `fig.colorbar(...)` | `fig.image(a)`, `fig.heatmap(z, x, y, label="...")` |
| `ax.contourf(X, Y, Z)` and `ax.contour(X, Y, Z)` | `fig.contour(z, x, y)` |
| `ax.quiver(X, Y, U, V)` | `fig.arrows(x, y, u, v)`, `fig.arrows3(x, y, z, u, v, w)` in three dimensions |
| `ax.add_patch(Circle((x, y), r))`, `Polygon`, `Rectangle`, `Ellipse` | `fig.circle(x, y, r)`, `polygon`, `rectangle`, `ellipse` |
| `line.set_data(x, y)`, `im.set_data(a)` | `mark.set(x, y)`, `mark.set(a)` |
| `fig.add_subplot(projection="3d").plot_surface(X, Y, Z)` | `fig.surface(z, x, y)` |
| `ax.set_xlabel("a")`, `ax.set_xlim(0, 1)`, `ax.set_xscale("log")` | `fig.x_label("a")`, `fig.x_limits(0, 1)`, `fig.x_log()` |
| `plt.tight_layout()` | Nothing: it is laid out to fit |
| `plt.savefig("a.pdf")` | `fig.save("a.pdf")` |

## What it does not do

* Two y axes in one plot. Two scales in one picture suggest a relation that is the choice of the scales: put one plot over
  the other and `link_x()` them.
* Maps of the world, trees and networks.
* Text in other fonts than its own, and TeX beyond sub- and superscripts.

`Plot` and `PlotOverlay` in `objects/Plot.hpp` are the older line plots, made of meshes and sprites.

## Where things are

| | |
|---|---|
| Everything | `#include <threepp/plot/plot.hpp>`, `import threepp.plot` |
| Marks, axes, figures | [Figure.hpp](../include/threepp/plot/Figure.hpp): every style and what its fields mean |
| View and Window | [View.hpp](../include/threepp/plot/View.hpp) |
| Examples | [plot_gallery.cpp](../examples/plot/plot_gallery.cpp), [plot_demo.py](../python/examples/plot_demo.py), [plot_showcase.py](../python/examples/plot_showcase.py) |
