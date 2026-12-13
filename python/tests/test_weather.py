"""The shared scene weather (tp.Weather, tp.RainCell): one description that the
ocean and the marine radar both read. No renderer: constructing a MarineRadar
traces nothing until update(renderer) is called.
"""

import pytest

import threepp as tp


def test_fields_round_trip():
    w = tp.Weather()
    w.wind_speed = 7.5
    w.wind_theta = 1.25
    w.fetch = 12000.0
    w.swell_height = 0.75
    w.swell_period = 9.0
    w.swell_theta = -0.5
    w.rain = [tp.RainCell(100.0, -200.0, radius=150.0, top=1400.0, rain_rate=16.0, vx=2.0, vz=-3.0)]
    assert w.wind_speed == pytest.approx(7.5)
    assert w.wind_theta == pytest.approx(1.25)
    assert w.fetch == pytest.approx(12000.0)
    assert w.swell_height == pytest.approx(0.75)
    assert w.swell_period == pytest.approx(9.0)
    assert w.swell_theta == pytest.approx(-0.5)
    assert len(w.rain) == 1
    cell = w.rain[0]
    assert (cell.centre.x, cell.centre.z) == pytest.approx((100.0, -200.0))
    assert (cell.velocity.x, cell.velocity.z) == pytest.approx((2.0, -3.0))
    assert cell.radius == pytest.approx(150.0)
    assert cell.top == pytest.approx(1400.0)
    assert cell.rain_rate == pytest.approx(16.0)
    # The rain rate at a moving cell's centre, where its velocity has carried it.
    assert w.rain_rate_at(100.0 + 2.0 * 10.0, -200.0 - 3.0 * 10.0, 10.0) == pytest.approx(16.0)


@pytest.mark.skipif(not getattr(tp, "HAS_VULKAN", False), reason="MarineRadar needs the Vulkan build")
def test_radar_shares_the_weather_object():
    radar = tp.MarineRadar()
    w = tp.Weather()
    radar.weather = w
    w.wind_speed = 3.25
    assert radar.weather.wind_speed == pytest.approx(3.25)
    radar.weather.fetch = 4000.0
    assert w.fetch == pytest.approx(4000.0)
