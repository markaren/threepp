"""threepp.torch_frames.FrameTensors made again over an earlier one for the same view,
against a stand-in renderer and stand-in CUDA imports (no GPU, no torch)."""
import sys
import types

import pytest

import threepp.torch_frames as tf


class Import:
    """A CUDA import: live from its making to its close()."""
    live = set()

    def __init__(self, handle, size, shape, typestr):
        self.handle, self.shape, self.tensor = handle, shape, object()
        Import.live.add(handle)

    def close(self):
        Import.live.discard(self.handle)


class Renderer:
    """The renderer's rules: enabling a view frees what it exported before, and so does
    disabling it, whoever asks."""

    def __init__(self):
        self.armed, self.made, self.freed_under_an_import = {}, 0, []

    def enable_frame_interop(self, view, channels):
        self.disable_frame_interop(view)
        self.made += 1
        self.armed[view] = (id(self), self.made)
        return [dict(channel=c, handle=self.armed[view], size_bytes=16, width=2, height=2, bgra=True)
                for c in channels]

    def disable_frame_interop(self, view):
        handle = self.armed.pop(view, None)
        if handle in Import.live:
            self.freed_under_an_import.append(handle)

    def frame_interop_active(self, view):
        return view in self.armed


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch):
    cuda = types.SimpleNamespace(is_available=lambda: True, init=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda, empty=lambda *a, **k: None))
    monkeypatch.setattr(tf, "VkInteropTensor", Import)
    Import.live.clear()


@pytest.mark.parametrize("resized", [True, False])
def test_rebuilt_over_the_old_one(resized):
    r = Renderer()
    frames = tf.FrameTensors(r, channels=("depth",))
    for _ in range(3):
        if resized:
            Import.live.clear()              # what the renderer keeps alive for the import is not under test
            r.disable_frame_interop(0)       # a resize: the renderer disables interop by itself
            assert frames.stale
        frames = tf.FrameTensors(r, channels=("depth",))
        assert not frames.stale
    assert r.freed_under_an_import == []
    frames.close()
    assert not r.armed and not Import.live


def test_the_old_one_is_closed_and_leaves_the_new_one_alone():
    r = Renderer()
    old = tf.FrameTensors(r, channels=("depth",))
    other_view = tf.FrameTensors(r, view=1, channels=("depth",))
    other_renderer = tf.FrameTensors(Renderer(), channels=("depth",))
    new = tf.FrameTensors(r, channels=("color",))
    assert old.stale and old.channels == ()
    old.close()
    del old
    assert not new.stale and new.channels == ("color",)
    assert not other_view.stale and not other_renderer.stale
