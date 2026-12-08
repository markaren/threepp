"""Plot and PlotOverlay: line plots made of flat meshes and text.

Building a plot needs no GPU, so nothing here renders.
"""
import numpy as np
import pytest
import threepp as tp


def test_series_from_arrays():
    plot = tp.Plot(title="signal", x_label="t", y_label="v")
    line = plot.add_series("sin", color=0x338ced)
    x = np.linspace(0, 10, 500, dtype=np.float32)
    line.set(x, np.sin(x))
    plot.update()

    assert isinstance(plot, tp.Object3D)
    assert len(line) == 500
    assert line.name == "sin"
    assert plot.x_limits() == pytest.approx((0, 10))
    low, high = plot.y_limits()
    assert low <= -1 and high >= 1

    line.set([1.0, 2.0, 3.0])  # against 0, 1, 2
    plot.update()
    assert plot.x_limits() == pytest.approx((0, 2))

    with pytest.raises(ValueError):
        line.set([1, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        tp.Plot(theme="sepia")


def test_window_scrolls():
    plot = tp.Plot(window=5, legend_values=True)
    line = plot.add_series("s")
    for i in range(101):
        line.add(i * 0.1, i)
    plot.update()
    assert plot.x_limits() == pytest.approx((5, 10))
    assert len(line) < 60


def test_overlay_owns_its_plots():
    plots = tp.PlotOverlay(scale=2.0)
    plot = plots.add(corner=tp.PlotCorner.BottomLeft, width=300, height=200)
    assert plots.scale == 2.0
    assert (plot.width, plot.height) == (600, 400)
    plots.remove(plot)
