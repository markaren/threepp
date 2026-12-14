"""threepp.plot: figures. They are drawn on the CPU, so nothing here needs a GPU or a window."""
import datetime as dt

import numpy as np
import pytest

import threepp as tp
import threepp.plot as plt

X = np.linspace(0, 10, 50)


def test_the_module_is_reachable_both_ways():
    assert tp.plot.Figure is plt.Figure
    assert set(plt.__all__) <= set(dir(plt))


def test_lines_take_what_numpy_takes():
    fig = plt.Figure("t", x_label="x", y_label="y")
    line = fig.line(X, np.sin(X).astype(np.float32), label="sine", dash="--", marker="s", step="after")
    assert len(line) == 50
    assert line.label == "sine"
    np.testing.assert_allclose(line.y, np.sin(X), atol=1e-6)
    assert len(fig.line([3, 1, 2])) == 3
    assert list(fig.line([3, 1, 2]).x) == [0, 1, 2]
    assert len(fig.marks) == 3

    live = fig.line(label="live")
    live.add(1, 2)
    live.set([1, 2, 3], [4, 5, 6])
    assert len(live) == 3
    live.clear()
    assert len(live) == 0

    with pytest.raises(ValueError):
        fig.line([1, 2], [1, 2, 3])
    with pytest.raises(ValueError, match="dash"):
        fig.line(X, dash="wavy")
    with pytest.raises(TypeError, match="text"):
        fig.line(["a", "b"], [1, 2])
    with pytest.raises(ValueError):
        fig.line(X, color="no colour")
    with pytest.raises(ValueError, match="viridis"):
        plt.Colormap("jet")


def test_settings_give_back_what_they_were_called_on():
    fig = plt.Figure()
    assert fig.x_label("a").y_log().legend("ends").title("b") is fig
    ax = fig[0, 1]
    assert ax.title("c").x_limits(0, 1) is ax
    assert not isinstance(ax, plt.Figure)
    with pytest.raises(ValueError):
        fig.legend("under the table")
    with pytest.raises(ValueError):
        fig.x_format("%s")


def test_cells_are_indices_and_slices():
    fig = plt.Figure(size=(300, 200))
    fig[0, 0].line(X)
    fig[1, 0:2].line(X)
    fig[0, 1].line(X)
    fig[0, -1].line(X)
    assert len(fig[0, 1].marks) == 2
    with pytest.raises(IndexError):
        fig[0, 0, 0]
    with pytest.raises(IndexError):
        fig[0, 2:1]
    assert fig.pixels(1).shape == (200, 300, 4)


@pytest.mark.parametrize("when", [
    np.arange("2026-12-01", "2026-12-03", np.timedelta64(1, "h"), dtype="datetime64[h]"),
    [dt.datetime(2026, 12, 1) + dt.timedelta(hours=i) for i in range(48)],
    [dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc) + dt.timedelta(hours=i) for i in range(48)],
])
def test_dates_are_seconds_since_1970(when):
    fig = plt.Figure()
    line = fig.line(when, np.arange(48))
    start = dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc).timestamp()
    assert line.x[0] == start
    assert line.x[1] == start + 3600
    fig.vline(when[5], "here")
    fig.pixels(1)
    assert fig.x_range[0] == start


def test_every_method_draws():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(12, 16))
    draw = {
        "function": lambda f: f.function(np.sin, 0, 6),
        "function of one number": lambda f: f.function(lambda v: 1.0 if v > 2 else 0.0, 0, 6),
        "scatter": lambda f: f.scatter(X, X, sizes=X, values=X, map="ember", trend=True),
        "stem": lambda f: f.stem(np.sin(X)),
        "error_bars": lambda f: f.error_bars(X, X, X / 5),
        "band": lambda f: f.band(X, X - 1, X + 1),
        "stack": lambda f: f.stack(X, {"a": X, "b": X}),
        "stack of a list": lambda f: f.stack(X, [X, X], labels=["a", "b"]),
        "bars": lambda f: f.bars({"a": 1, "b": 2}, numbers=True),
        "bars by name": lambda f: f.bars(["a"], [1]),
        "bars at places": lambda f: f.bars(X, X),
        "ranges": lambda f: f.bars(["a", "b"], [3, 5], from_=[1, 2], horizontal=True),
        "pie": lambda f: f.pie({"a": 1, "b": 2}, middle="3"),
        "histogram": lambda f: f.histogram(z, bins=9, curve=True),
        "box": lambda f: f.box({"a": z, "b": X}),
        "violin": lambda f: f.violin([z, X], names=["a", "b"]),
        "hexbin": lambda f: f.hexbin(rng.normal(size=900), rng.normal(size=900)),
        "heatmap": lambda f: f.heatmap(z, np.arange(16), (0, 5), map=["navy", "white", "crimson"]),
        "contour": lambda f: f.contour(z, levels=[-1, 0, 1], numbers=True),
        "table": lambda f: f.table([[1, 2], [3, 4]], ["a", "b"], ["c", "d"]),
        "image": lambda f: f.image(rng.random((20, 30, 3))),
        "gray image": lambda f: f.image(np.arange(200, dtype=np.uint8).reshape(10, 20)),
        "arrows": lambda f: f.arrows(X, X, X, -X, map="plasma"),
        "streamlines": lambda f: f.streamlines(np.ones((9, 9)), np.zeros((9, 9))),
        "spectrum": lambda f: f.spectrum(rng.normal(size=2000), 100),
        "spectrogram": lambda f: f.spectrogram(rng.normal(size=2000), 100),
        "notes": lambda f: (f.line(X), f.hline(1, "a"), f.vline(2, "b"), f.hspan(1, 2), f.vspan(3, 4), f.text(5, 5, "c"), f.note(6, 6, "d")),
        "surface": lambda f: f.surface(z, contours=5, floor=True, solid=True),
        "shape": lambda f: f.surface(*[a for a in (np.ones((5, 5)) * np.arange(5), *np.meshgrid(np.arange(5.0), np.arange(5.0)))], values=np.eye(5)),
        "scatter3": lambda f: f.scatter3(X, X, X, values=X, drop=True),
        "line3": lambda f: f.line3(X, X, X, values=X),
        "bars3": lambda f: f.bars3(np.abs(z)),
    }
    for name, put in draw.items():
        fig = plt.Figure(size=(320, 220))
        assert put(fig) is not None, name
        drawn = fig.pixels(1)
        assert (np.abs(drawn.astype(int) - plt.Figure(size=(320, 220)).pixels(1)) > 20).any(axis=2).sum() > 200, name


def test_files_and_notebooks(tmp_path):
    fig = plt.Figure("Saved", size=(200, 120), theme="paper")
    fig.line(X)
    for ending, begins in {"png": b"\x89PNG", "svg": b"<svg", "pdf": b"%PDF"}.items():
        fig.save(tmp_path / f"f.{ending}")
        assert (tmp_path / f"f.{ending}").read_bytes().startswith(begins)
    with pytest.raises(RuntimeError):
        fig.save(tmp_path / "f.bmp")
    data, meta = fig._repr_mimebundle_(include=None, exclude=None)
    assert data["image/png"].startswith(b"\x89PNG")
    assert meta["image/png"] == {"width": 200, "height": 120}


def test_themes():
    theme = plt.Theme("light")
    theme.background = "#102030"
    theme.series = ["red", (0.0, 1.0, 0.0)]
    fig = plt.Figure(size=(100, 80), theme=theme)
    assert tuple(fig.pixels(1)[0, 0]) == (16, 32, 48, 255)
    with pytest.raises(ValueError):
        plt.set_theme("sepia")


def test_in_an_interface_and_in_a_scene():
    doc = tp.ui.Document(400, 300)
    fig = plt.Figure()
    fig.surface(np.eye(8), solid=True)
    view = doc.add(plt.View(fig))
    assert isinstance(view, tp.ui.Element)
    assert view.figure.width == fig.width

    group = fig.object()
    assert isinstance(group, tp.Object3D)
    assert len(group.children) == 2  # the surface and its sides
    with pytest.raises(ValueError):
        plt.Figure().object()
