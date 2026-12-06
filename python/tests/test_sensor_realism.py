"""The sensor pass's camera realism from Python: set_vignetting,
set_chromatic_aberration and set_rolling_shutter, and their dict properties.

Every test here needs the Vulkan backend and a GPU (the dict round trips go
through a renderer too), and skips without them, as test_vulkan.py does. The analytic
checks (cos^4, magnification, row lean) live in the C++
VulkanSensorRealism_test; here each effect only has to change the frame and
switching it off has to restore it byte for byte.
"""
import numpy as np
import pytest

import threepp as tp

W, H = 160, 120


def _renderer():
    if not tp.HAS_VULKAN:
        pytest.skip("built without the Vulkan backend")
    canvas = tp.Canvas("sensor-realism-test", width=W, height=H, headless=True, vsync=False)
    try:
        r = tp.VulkanRenderer(canvas)
    except Exception as e:  # no Vulkan GPU
        pytest.skip(f"no Vulkan renderer: {e}")
    # The unjittered raster at native scale and fixed exposure: the same
    # frame twice is the same bytes.
    r.starfield = 0.0
    r.render_scale = 1.0
    r.dlss = False
    r.fsr = False
    r.auto_exposure = False
    r.gbuffer_msaa = 2
    # One frame per render(): the rolling shutter reads the motion of the
    # frame it forms, and repeated frames of a still scene carry none.
    r.set_flush_frames(1)
    return canvas, r


def test_dict_round_trips():
    canvas, r = _renderer()
    assert r.vignetting == {"enabled": False, "natural": 1.0, "mechanical": 0.0, "radius": 0.5}
    assert r.chromatic_aberration == {"enabled": False, "red": 0.0, "blue": 0.0}
    assert r.rolling_shutter == {"enabled": False, "readout": 1.0}

    r.set_vignetting(natural=0.5, mechanical=0.25, radius=0.75)
    v = r.vignetting
    assert v["enabled"] is True
    assert v["natural"] == pytest.approx(0.5)
    assert v["mechanical"] == pytest.approx(0.25)
    assert v["radius"] == pytest.approx(0.75)

    r.set_chromatic_aberration(red=0.002, blue=-0.003)
    a = r.chromatic_aberration
    assert a["enabled"] is True
    assert a["red"] == pytest.approx(0.002)
    assert a["blue"] == pytest.approx(-0.003)

    r.set_rolling_shutter(readout=0.6)
    s = r.rolling_shutter
    assert s["enabled"] is True and s["readout"] == pytest.approx(0.6)

    # Out-of-range fractions clamp rather than describe an impossible lens.
    r.set_vignetting(natural=2.0, mechanical=-1.0, radius=0.5)
    assert r.vignetting["natural"] == pytest.approx(1.0)
    assert r.vignetting["mechanical"] == pytest.approx(0.0)

    r.set_vignetting(False)
    r.set_chromatic_aberration(False)
    r.set_rolling_shutter(False)
    assert not r.vignetting["enabled"]
    assert not r.chromatic_aberration["enabled"]
    assert not r.rolling_shutter["enabled"]


def _emissive(level):
    m = tp.MeshStandardMaterial()
    m.color = tp.Color(0, 0, 0)  # black albedo + emissive = flat
    m.emissive = tp.Color(level, level, level)
    m.emissive_intensity = 1.0
    return m


def test_each_effect_changes_the_frame_and_off_restores_it():
    canvas, r = _renderer()
    scene = tp.Scene()
    scene.background = tp.Color(0.4, 0.4, 0.4)
    cam = tp.PerspectiveCamera(60, W / H, 0.1, 100)
    bar = tp.Mesh(tp.BoxGeometry(0.3, 6.0, 0.02), _emissive(0.9))
    scene.add(bar)
    ball = tp.Mesh(tp.SphereGeometry(0.25, 24, 12), _emissive(0.9))
    ball.position.set(1.2, 0.6, -4.0)
    scene.add(ball)

    def grab(frames=8):
        # The bar moves 0.08 world units a frame (motion vectors for the
        # rolling shutter); the last frame starts a fresh temporal history.
        for i in range(frames):
            bar.position.set(-1.0 + 0.08 * i, 0.0, -4.0)
            if i == frames - 1:
                r.reset_temporal_history()
            r.render(scene, cam)
            px = r.read_pixels()
        return np.array(px, copy=True)

    base = grab()
    assert base.shape[0] == H and base.shape[1] == W
    assert np.array_equal(grab(), base), "the pinned pipeline is not frame-invariant"

    for name, on, off in (
            ("vignetting", lambda: r.set_vignetting(natural=1.0, mechanical=0.3), lambda: r.set_vignetting(False)),
            ("chromatic aberration", lambda: r.set_chromatic_aberration(red=0.02, blue=-0.02),
             lambda: r.set_chromatic_aberration(False)),
            ("rolling shutter", lambda: r.set_rolling_shutter(readout=1.0), lambda: r.set_rolling_shutter(False)),
    ):
        on()
        changed = grab()
        assert changed.shape == base.shape and changed.dtype == base.dtype
        frac = np.mean(changed != base)
        assert frac > 0.0, f"{name} changed nothing"
        off()
        assert np.array_equal(grab(), base), f"switching {name} off did not restore the frame"

    # Chromatic aberration leaves green alone, bit for bit.
    r.set_chromatic_aberration(red=0.02, blue=-0.02)
    ca = grab()
    r.set_chromatic_aberration(False)
    assert np.array_equal(ca[..., 1], base[..., 1])
    assert not np.array_equal(ca[..., 0], base[..., 0])
