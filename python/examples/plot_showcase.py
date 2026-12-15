"""The figure in the README: one survey of a fjord that does not exist, in six plots.

    python plot_showcase.py                     # in a window: turn the terrain, read the values
    python plot_showcase.py --save showcase.png

Everything is computed here, terrain included, and drawn on the CPU.
"""
import argparse
import os
import sys

import numpy as np

# Make the built `threepp` module (in the parent python/ dir) importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import threepp.plot as plt

rng = np.random.default_rng(11)


def noise(n, scale, seed):
    """Smooth noise of 0 to 1 on an n by n grid, `scale` bumps across."""
    g = np.random.default_rng(seed).random((scale + 3, scale + 3))
    t = np.linspace(0, scale, n)
    i, f = t.astype(int), t % 1
    f = f * f * f * (f * (f * 6 - 15) + 10)
    rows = g[i][:, i] * (1 - f[:, None]) + g[i + 1][:, i] * f[:, None]
    right = g[i][:, i + 1] * (1 - f[:, None]) + g[i + 1][:, i + 1] * f[:, None]
    return rows * (1 - f[None, :]) + right * f[None, :]


def fjord(n=420):
    """Heights in metres of 8 by 8 km: ridges, cut by a fjord that bends."""
    axis = np.linspace(0, 8, n)
    x, y = np.meshgrid(axis, axis)
    height, size, weight = np.zeros((n, n)), 1.0, 1.0
    for octave in range(7):
        ridge = 1 - np.abs(2 * noise(n, 3 * 2**octave, 20 + octave) - 1)
        height += size * ridge**2 * weight
        weight = np.clip(ridge**2 * 1.6, 0, 1)  # roughest on the ridges, as rain leaves it
        size *= 0.48
    middle = 4.2 + 1.25 * np.sin(x * 0.75 + 0.4) + 0.5 * (noise(n, 4, 90) - 0.5)
    away = np.abs(y - middle)
    arm = np.hypot((x - 5.6) * 0.9, 0) + 4 * np.clip(middle - y - 2.4, 0, None) + 4 * np.clip(y - middle, 0, None)
    valley = 1 / (1 + np.exp(-(np.minimum(away, arm + 0.12) - 0.72) / 0.15))
    land = 260 + 1150 * (height - 0.35)
    return axis, np.where(valley > 0, valley * land - (1 - valley) * (330 - 90 * np.cos(x)), 0)


def survey():
    fig = plt.Figure("One survey, one figure",
                     subtitle="A fjord that does not exist: its terrain, the flight over it, and what was measured on the way",
                     size=(1280, 900))
    fig.columns([1, 1, 0.92]).rows([1, 1, 0.82])

    # The land, the sea over its bed, and the way that was flown.
    axis, z = fjord()
    ax = fig[0:2, 0:2]
    ax.surface(z, axis, axis, map="terrain", range=(-1500, 1500), lines=0, bar=False, solid=True)
    ax.surface(np.zeros((2, 2)), (0, 8), (0, 8), color="#3f9fe0", opacity=0.45, lines=0, solid=True)
    t = np.linspace(0, 1, 900)
    px = 0.7 + 6.3 * t
    py = 4.2 + 1.25 * np.sin(px * 0.75 + 0.4) + 0.5 * np.sin(t * 41)
    ax.line3(px, py, 620 + 260 * np.sin(t * 9) + 120 * t, color="#ff4d9d", width=4)
    ax.x_label("east [km]").y_label("north [km]").z_label("height [m]").proportions(1, 1, 0.3).view(-62, 34, 1.08).z_limits(-500, 1500)

    # How the sonar hears.
    beam = fig[0, 2].title("Sonar beam [dB]").polar(compass=True).y_limits(-40, 0)

    def pattern(a, n=10):
        psi = np.pi * np.sin(a) * 0.95
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.abs(np.where(np.abs(np.sin(psi / 2)) < 1e-9, 1, np.sin(n * psi / 2) / (n * np.sin(psi / 2))))
        return np.clip(20 * np.log10(v * (0.06 + 0.94 * np.cos(a / 2) ** 2) + 1e-9), -40, 0)

    beam.function(pattern, 0, 2 * np.pi, fill=0.25, count=1400)

    # The current round an islet.
    u = np.linspace(-3, 3, 140)
    x, y = np.meshgrid(u, u * 0.62)
    r2 = x**2 + y**2
    inside = r2 < 0.5
    e = np.where(inside, np.nan, 0.42 * (1 - 0.5 * (x**2 - y**2) / r2**2))
    n = np.where(inside, np.nan, 0.42 * (-x * y / r2**2) + 0.07 * np.sin(1.4 * x))
    fig[1, 2].title("Current round an islet").streamlines(e, n, u, u * 0.62, map="ice", label="m/s", density=0.9)
    fig[1, 2].text(0, 0, "islet", color="gray")

    # Where it was, against where it thought it was.
    s = np.linspace(0, 42, 520)
    drift = 0.35 + 0.22 * np.sin(s / 5) + 0.02 * s
    wander = np.convolve(rng.normal(0, 1, s.size + 40), np.hanning(41) / 4.2, "valid")
    error = np.abs(drift * (0.62 + 0.3 * wander) + rng.normal(0, 0.035, s.size))
    track = fig[2, 0].title("Position error [m]")
    track.band(s, 0 * s, drift + 0.16, label="expected")
    track.line(s, error, label="measured", width=1.6, color="#e76624")
    track.hline(1.5, "limit")
    track.x_label("time [min]").y_limits(0, 1.8)

    # What the hydrophone picked up.
    rate = 4000
    c = np.arange(rate * 3) / rate
    whistle = np.sin(2 * np.pi * np.cumsum(700 + 420 * np.sin(2 * np.pi * 0.9 * c) + 180 * c) / rate) * np.exp(-((c - 1.5) / 0.8) ** 4)
    engine = sum(np.sin(2 * np.pi * 95 * k * c) / k for k in (1, 2, 3, 4))
    fig[2, 1].title("Hydrophone").spectrogram(whistle + 0.14 * engine + rng.normal(0, 0.05, c.size), rate, bar=False)

    # And how deep, over all the soundings.
    depth = -z[z < 0]
    fig[2, 2].title("Soundings by depth [m]").histogram(depth, curve=True, bins=36, color="#00a888")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save", help=".png, .svg or .pdf")
    parser.add_argument("--scale", type=float, default=2)
    args = parser.parse_args()
    figure = survey()
    figure.save(args.save, args.scale) if args.save else figure.show()
