"""The sensor pass's camera realism from Python: set_vignetting, set_chromatic_aberration,
set_lens_softness and set_rolling_shutter, and their dict properties.

Needs the Vulkan backend and a GPU (the dict round trips go through a renderer), and
skips without them, as test_vulkan.py does. The analytic checks (cos^4, magnification,
row lean) live in the C++ VulkanSensorRealism_test.
"""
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
    assert r.lens_softness == {"enabled": False, "sigma": pytest.approx(0.001)}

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

    r.set_lens_softness(sigma=0.002)
    assert r.lens_softness == {"enabled": True, "sigma": pytest.approx(0.002)}
    r.set_lens_softness(sigma=1.0)
    assert r.lens_softness["sigma"] == pytest.approx(0.003)
    r.set_lens_softness(False)
    assert not r.lens_softness["enabled"]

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
