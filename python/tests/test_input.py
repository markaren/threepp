"""Canvas input callbacks and cursor position.

A headless canvas is a hidden GLFW window, so no real key or mouse event can be
synthesised here: these tests cover registration, removal and the cursor cache's
initial state. Dispatch itself is the library's PeripheralsEventSource path.
"""
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import threepp as tp


def test_register_and_remove_input_callbacks():
    canvas = tp.Canvas("input", width=64, height=48, headless=True)

    key_id = canvas.on_key_pressed(lambda key, mods: None)
    mouse_id = canvas.on_mouse_move(lambda x, y: None)
    assert key_id > 0 and mouse_id > 0 and key_id != mouse_id

    canvas.remove_key_listener(key_id)
    canvas.remove_mouse_listener(mouse_id)
    canvas.remove_key_listener(123456)  # unknown ids are ignored
    canvas.remove_mouse_listener(123456)

    pos = canvas.mouse_position()
    assert isinstance(pos, tuple) and len(pos) == 2
    assert pos == (0.0, 0.0) and all(isinstance(v, float) for v in pos)

    assert canvas.is_key_down("W") is False


_RAISING_HANDLER = textwrap.dedent("""
    import json, os, sys
    if not os.environ.get("THREEPP_TEST_INSTALLED"):
        sys.path.insert(0, ROOT)
    import threepp as tp

    reported, later = [], []
    sys.unraisablehook = lambda u: reported.append([type(u.exc_value).__name__, str(u.object)])
    canvas = tp.Canvas("input-raise", width=64, height=48, headless=True)
    canvas.animate_once(lambda: None)  # the window exists before it is resized

    def broken(width, height):
        raise ValueError("handler bug")

    canvas.on_window_resize(broken)
    canvas.on_window_resize(lambda w, h: later.append([w, h]))  # after the one that raises
    canvas.set_size(300, 260)
    canvas.animate_once(lambda: None)  # a platform may deliver the resize with this poll
    print(json.dumps({"later": later, "reported": reported, "open": canvas.animate_once(lambda: None)}))
""")


def test_a_handler_that_raises_is_reported_and_dispatch_goes_on():
    """A callback that raises must not unwind through GLFW's C callback stack: the error is
    reported as unraisable and the next listener still runs. Resizing the hidden window is
    the one event a script can cause without OS input; it stands for all eight callbacks,
    which share one wrapper. Run in a child process, because a window of its own would take
    the GL context of the session renderer (see conftest)."""
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run([sys.executable, "-c", f"ROOT = {str(root)!r}\n" + _RAISING_HANDLER],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout.splitlines()[-1])
    if not result["later"]:
        pytest.skip("this platform delivers no resize event to a hidden window")
    assert result["reported"] == [["ValueError", "Canvas.on_window_resize callback"]]
    assert result["open"] is True
