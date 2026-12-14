"""Figures: charts in two and three dimensions, in files, windows, notebooks and interfaces.

    import threepp.plot as plt

    fig = plt.Figure("Step response", x_label="time [s]", y_label="speed [m/s]")
    fig.line(t, wanted, label="wanted", dash="--")
    fig.line(t, speed, label="measured", fill=0.15)
    fig.save("step.png")          # or .svg, .pdf: no window, no GPU
    fig.show()                    # a window to zoom, pan and read values in

A figure is a grid of axes, `fig[row, col]`, which grows as you ask for them, and is itself
the first of them. Whatever draws gives back its mark, for data that changes, whose set()
takes what made it:

    speed = fig.window(10).line(label="speed")
    window = plt.Window(fig)
    while window.update():
        speed.add(time(), measure())

doc/plot.md is the guide, python/examples/plot_demo.py has one of most things.
"""
from .threepp.plot import (  # noqa: F401
    Axes,
    Colormap,
    Drawing,
    Field,
    Figure,
    Frames,
    Groups,
    Mark,
    Picture,
    Series,
    Series3,
    Stack,
    Streamlines,
    Surface,
    Theme,
    View,
    Window,
    set_theme,
)

__all__ = [
    "Axes",
    "Colormap",
    "Drawing",
    "Field",
    "Figure",
    "Frames",
    "Groups",
    "Mark",
    "Picture",
    "Series",
    "Series3",
    "Stack",
    "Streamlines",
    "Surface",
    "Theme",
    "View",
    "Window",
    "set_theme",
]
