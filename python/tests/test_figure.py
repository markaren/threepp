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
        "fan": lambda f: f.polar(compass=True).x_limits(-0.6, 0.6).heatmap(z, (-0.6, 0.6), (0, 30), smooth=True),
        "rose": lambda f: f.polar(compass=True).bars({"N": 1, "E": 2, "S": 3, "W": 2}),
        "polygon": lambda f: f.polygon([0, 1, 1, np.nan, 2, 3, 3], [0, 0, 1, 0, 0, 0, 1]),
        "circle": lambda f: f.circle([0, 3], 1, [1, 2]),
        "ellipse": lambda f: f.ellipse(0, 0, 3, 1, 0.5, dash="--"),
        "rectangle": lambda f: f.rectangle(X, X, 1, 0.5, X),
        "uncertainty": lambda f: f.uncertainty([0, 1], [0, 1], np.stack([np.eye(2), 2 * np.eye(2)])),
        "spectrum": lambda f: f.spectrum(rng.normal(size=2000), 100),
        "spectrogram": lambda f: f.spectrogram(rng.normal(size=2000), 100),
        "notes": lambda f: (f.line(X), f.hline(1, "a"), f.vline(2, "b"), f.hspan(1, 2), f.vspan(3, 4), f.text(5, 5, "c"), f.note(6, 6, "d")),
        "surface": lambda f: f.surface(z, contours=5, floor=True, solid=True),
        "shape": lambda f: f.surface(*[a for a in (np.ones((5, 5)) * np.arange(5), *np.meshgrid(np.arange(5.0), np.arange(5.0)))], values=np.eye(5)),
        "scatter3": lambda f: f.scatter3(X, X, X, values=X, drop=True),
        "line3": lambda f: f.line3(X, X, X, values=X),
        "bars3": lambda f: f.bars3(np.abs(z)),
        "arrows3": lambda f: f.arrows3(X, X, X, -X, X, X, map="plasma"),
        "frames": lambda f: f.frames(np.stack([np.eye(4), np.eye(4)]), names=["a", "b"]),
        "notes in space": lambda f: (f.line3(X, X, X), f.text3(1, 1, 1, "a"), f.note3(5, 5, 5, "b")),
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


def test_set_takes_what_made_it():
    z = np.arange(12.0).reshape(3, 4)
    pose = np.eye(4)
    pose[:3, 3] = 1, 2, 3
    for make, data in [
        (lambda f: f.line(X, X), (X, -X)),
        (lambda f: f.bars({"a": 1, "b": 2}), ({"a": 3, "b": 4},)),
        (lambda f: f.bars(["a", "b"], [1, 2]), (["a", "b"], [3, 4])),
        (lambda f: f.band(X, X, X + 1), (X, X, X + 2)),
        (lambda f: f.pie({"a": 1, "b": 2}), ({"a": 2, "b": 1},)),
        (lambda f: f.histogram(X), (z,)),
        (lambda f: f.box({"a": X}), ({"a": X, "b": -X},)),
        (lambda f: f.stack(X, {"a": X, "b": X}), (X, [X, -X])),
        (lambda f: f.table(z, list("abc"), list("defg")), (z + 1,)),
        (lambda f: f.image(z), (z[:2],)),
        (lambda f: f.arrows(X, X, X, X), (X, X, X, -X)),
        (lambda f: f.streamlines(z, z), (z, -z)),
        (lambda f: f.circle(1, 2, 3), (4, 5)),
        (lambda f: f.hline(1), (2,)),
        (lambda f: f.surface(z, values=z), (z * 2,)),
        (lambda f: f.line3(X, X, X), (X, X, -X)),
        (lambda f: f.arrows3([1], [1], [1], [1], [1], [1]), ([1], [1], [1], [1], [1], [2])),
        (lambda f: f.frames(pose), (np.stack([np.eye(4), pose]),)),
        (lambda f: f.note3(1, 1, 1, "n"), (2, 2, 2)),
    ]:
        fig = plt.Figure(size=(300, 200))
        mark = make(fig)
        before = fig.pixels(1)
        mark.set(*data)
        assert (fig.pixels(1) != before).any(), type(mark).__name__
    fig = plt.Figure()
    with pytest.raises(ValueError, match="band"):
        fig.band(X, X, X).set(X, X)
    with pytest.raises(ValueError, match="400"):
        fig.line(X, X, values=X).set(np.zeros(400), np.zeros(400))


def test_samples_one_by_one_and_many_at_once():
    fig = plt.Figure()
    line = fig.line(map="plasma")
    line.add(0, 1)
    line.add(1, 2, 5.0)
    line.add(X + 2, X, X)
    assert len(line) == 52
    assert np.isnan(line.values[0]) and line.values[1] == 5
    line.add(np.datetime64("2026-12-14"), 1)
    assert line.x[-1] == dt.datetime(2026, 12, 14, tzinfo=dt.timezone.utc).timestamp()

    path = fig[0, 1].line3()
    path.keep(10)
    path.add(X, X, X)
    path.add(11, 11, 11)
    assert len(path) == 10
    assert path.z[-1] == 11


def test_what_is_masked_or_no_date_is_a_gap():
    fig = plt.Figure()
    line = fig.line(X, np.ma.masked_greater(X, 5))
    np.testing.assert_array_equal(np.isnan(line.y), X > 5)
    whole = fig.line(np.arange(4), np.ma.masked_equal(np.arange(4), 2))
    assert np.isnan(whole.y[2])
    days = np.array(["2026-01-01", "NaT", "2026-01-03"], "datetime64[D]")
    assert np.isnan(fig[0, 1].line(days, [1, 2, 3]).x[1])


def test_dates_turn_the_axis_they_are_along():
    days = np.arange("2026-01-01", "2026-03-01", dtype="datetime64[D]")
    start = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc).timestamp()
    z = np.zeros((5, len(days)))
    # Seconds would be written at the side in full, and take room from the plot.
    for put in (lambda f: f.line(np.arange(len(days)), days), lambda f: f.heatmap(z.T, (0, 4), days), lambda f: f.bars(days, days.astype(float), horizontal=True)):
        told, untold = plt.Figure(size=(400, 300)), plt.Figure(size=(400, 300))
        put(told)
        put(untold)
        untold.y_time(False)
        assert (told.pixels(1) != untold.pixels(1)).any()
    fig = plt.Figure()
    fig.heatmap(z, days, (0, 4))
    fig.pixels(1)
    assert fig.x_range[0] == pytest.approx(start - 43200)
    plan = plt.Figure()
    plan.bars(["a", "b"], days[[20, 40]], from_=days[[0, 21]], horizontal=True)
    plan.pixels(1)
    assert plan.x_range[0] < start < plan.x_range[1]


def test_a_field_stays_where_it_was():
    fig = plt.Figure(size=(200, 150))
    given = fig.heatmap(np.zeros((4, 5)), (10, 20), (0, 1), smooth=True)
    given.set(np.zeros((8, 9)))
    fig.pixels(1)
    assert fig.x_range == (10, 20)
    counted = fig[0, 1].heatmap(np.zeros((4, 5)), smooth=True)
    counted.set(np.zeros((8, 9)))
    fig.pixels(1)
    assert fig[0, 1].x_range == (0, 8)


def test_two_dimensions_have_no_place_in_three():
    fig = plt.Figure()
    fig.line3(X, X, X)
    with pytest.raises(ValueError, match="text3"):
        fig.text(1, 1, "a")
    with pytest.raises(ValueError, match="two dimensions"):
        flat = plt.Figure()
        flat.line(X)
        flat.line3(X, X, X)


def test_numbers_are_written_by_a_function():
    fig = plt.Figure(size=(200, 150)).y_format(lambda v: f"<{v:.0f}>")
    fig.line(X)
    plain = plt.Figure(size=(200, 150))
    plain.line(X)
    assert (fig.pixels(1) != plain.pixels(1)).any()


def test_poses_are_matrices():
    fig = plt.Figure()
    fig.frames(np.eye(4))
    fig.frames([tp.Matrix4(), tp.Matrix4()], size=2)
    with pytest.raises(ValueError, match="4, 4"):
        fig.frames(np.eye(3))
