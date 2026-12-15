"""One of most things threepp.plot draws, and a plot that is fed while you look at it.

    python plot_demo.py                 # every figure in a window, one after the other
    python plot_demo.py surface live    # these
    python plot_demo.py --save out      # as pictures, without a window or a GPU

All data here is made up.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

# Make the built `threepp` module (in the parent python/ dir) importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import threepp.plot as plt

rng = np.random.default_rng(3)


def lines():
    t = np.linspace(0, 12, 400)
    wanted = np.where(t < 1, 0.0, np.where(t < 7, 4.0, 2.0))
    speed = np.zeros_like(t)
    for i in range(1, len(t)):
        speed[i] = speed[i - 1] + (wanted[i] - speed[i - 1]) * 0.045
    measured = speed + rng.normal(0, 0.07, t.size)

    fig = plt.Figure("Speed controller", x_label="time [s]", y_label="speed [m/s]")
    fig.band(t, speed - 0.2, speed + 0.2, label="tolerance", color="gray")
    fig.line(t, wanted, label="wanted", dash="--")
    fig.line(t, measured, label="measured", width=1.5)
    fig.vline(7, "new set point")
    return fig


def dashboard():
    fig = plt.Figure("A night of fishing", subtitle="Catch of four boats, simulated", size=(1200, 760))
    boats = {"Havørn": rng.gamma(6, 12, 160), "Skarv": rng.gamma(9, 10, 160), "Teist": rng.gamma(4, 14, 160), "Lomvi": rng.gamma(12, 6, 160)}

    fig.bars({name: round(c.sum() / 1000, 1) for name, c in boats.items()}, numbers=True)
    fig.y_label("tonnes")
    fig[0, 1].violin(boats)
    fig[0, 1].y_label("kg per haul")

    when = np.arange("2026-12-01T18:00", "2026-12-02T06:00", np.timedelta64(5, "m"), dtype="datetime64[m]")
    hours = np.arange(len(when))
    fig[1, 0:2].stack(when, {name: 40 + 30 * np.sin(hours / 22 + k) + 8 * np.sin(hours / 5 + 2 * k) for k, name in enumerate(boats)})
    fig[1, 0].y_label("kg per minute")
    return fig


def fields():
    x = np.linspace(-3, 3, 80)
    X, Y = np.meshgrid(x, x)
    z = 3 * (1 - X) ** 2 * np.exp(-X**2 - (Y + 1) ** 2) - 10 * (X / 5 - X**3 - Y**5) * np.exp(-X**2 - Y**2) - np.exp(-((X + 1) ** 2) - Y**2) / 3

    fig = plt.Figure(size=(1200, 420))
    fig[0, 0].title("Heat map").heatmap(z, x, x, map="magma", smooth=True)
    fig[0, 1].title("Contours").contour(z, x, x, levels=12, numbers=True)
    dy, dx = np.gradient(z)
    fig[0, 2].title("Streamlines").streamlines(-dx, -dy, x, x, map="ice")
    return fig


def surface():
    x = np.linspace(-9, 9, 160)
    X, Y = np.meshgrid(x, x)
    r = np.hypot(X, Y) + 1e-9
    fig = plt.Figure("A drop in still water", size=(1000, 680))
    fig.surface(np.sin(1.6 * r) / r, x, x, label="height [cm]", map="ice", floor=True)
    fig.x_label("x [cm]").y_label("y [cm]").z_label("z [cm]").z_limits(-1.2, 1.6)
    return fig


def trajectory():
    t = np.linspace(0, 40, 1600)
    climb = 12 * (1 - np.exp(-t / 14))
    r = 10 + 2 * np.sin(t * 0.7)
    x, y, z = r * np.cos(t * 0.8), r * np.sin(t * 0.8), climb + 0.5 * np.sin(t * 3)
    fig = plt.Figure("Survey flight", size=(1000, 680))
    fig.line3(x, y, z, width=4, values=np.gradient(z, t), map="tidal", color_label="climb [m/s]")
    fig.scatter3(x[::200], y[::200], z[::200], size=13, drop=True, color="white")
    fig.x_label("east [m]").y_label("north [m]").z_label("height [m]").proportions(1, 1, 0.7)
    return fig


def live(seconds=60.0):
    """A window that stays open while the program goes on."""
    fig = plt.Figure("Live", theme="neon")
    fig.window(10).x_label("time [s]")
    position, velocity = fig.line(label="position"), fig.line(label="velocity")
    window = plt.Window(fig)
    start = now = time.perf_counter()
    x, v = 1.0, 0.0
    while window.update() and now - start < seconds:
        dt, now = time.perf_counter() - now, time.perf_counter()
        v += (-6 * x - 0.15 * v + 3 * np.cos(0.7 * (now - start))) * dt
        x += v * dt
        position.add(now - start, x)
        velocity.add(now - start, v)


FIGURES = [lines, dashboard, fields, surface, trajectory]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help=", ".join([f.__name__ for f in FIGURES] + ["live"]))
    parser.add_argument("--save", type=Path, help="folder to write pictures to")
    parser.add_argument("--type", default="png", help="png, svg or pdf")
    args = parser.parse_args()

    for make in FIGURES:
        if args.names and make.__name__ not in args.names:
            continue
        figure = make()
        if args.save:
            figure.save(args.save / f"{make.__name__}.{args.type}")
        else:
            figure.show()
    if "live" in args.names:
        live()
