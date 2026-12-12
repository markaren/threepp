"""ParticleField (weather fields) + the float/HDR texture that carries a sky.

The field class exists on every build. The render assertions here are the Vulkan
backend's, so they skip on a GL-only build (or without a Vulkan GPU) the same way
test_vulkan.py does; what GL draws of a field is tests/renderers/gl/GLParticleField_test.
"""
import math

import numpy as np
import pytest

import threepp as tp

W, H = 256, 160


def rain_field(capacity=4096):
    cfg = tp.ParticleField.Config()
    cfg.capacity = capacity
    cfg.ownership = tp.ParticleField.Ownership.Renderer
    cfg.w_semantic = tp.ParticleField.WSemantic.Radius
    cfg.uniform_radius = 0.013
    field = tp.ParticleField.create(cfg)

    e = tp.ParticleField.EmitterParams()
    e.spawn_center = tp.Vector3(0, 6, 0)
    e.spawn_half_extent = tp.Vector3(8, 0.3, 8)
    e.velocity = tp.Vector3(0, -9, 0)
    e.speed_spread = 0.35
    e.lifetime = 1.9
    e.size = 0.013
    field.set_emitter(e)
    field.set_emitter_time(1.0, 1.0 / 60.0)
    field.set_billboard_repr(0xb8c9e6, 0x99abc7, 0.07, 0.30)
    field.billboard_repr.stretch_seconds = 0.024
    return field


def test_renderer_field_emitter_and_live_count():
    """A Renderer field is live at capacity, and its half of the API is the
    emitter half — submit() on it raises rather than silently doing nothing."""
    field = rain_field()
    assert field.capacity == 4096 and field.live_count == 4096
    assert field.emitter.velocity.y == pytest.approx(-9.0)
    with pytest.raises(ValueError):
        field.submit(np.zeros((4, 4), dtype=np.float32))


def test_billboard_soft_distance_defaults_off_and_round_trips():
    """BillboardRepr.soft_distance: 0 (off) until asked for, then metres."""
    field = rain_field()
    assert field.billboard_repr.soft_distance == 0.0
    field.billboard_repr.soft_distance = 0.8
    assert field.billboard_repr.soft_distance == pytest.approx(0.8)


def test_billboard_fog_defaults_to_all_of_it_and_round_trips():
    """BillboardRepr.fog: the share of the camera leg's fog on the sprites, 1 (physical) until set."""
    field = rain_field()
    assert field.billboard_repr.fog == 1.0
    field.billboard_repr.fog = 0.1
    assert field.billboard_repr.fog == pytest.approx(0.1)


def test_grid_smoke_paused_defaults_off_and_round_trips():
    """GridSmoke.paused: the solver steps until it is held."""
    field = tp.ParticleField.create_grid_smoke(tp.Vector3(0, 1, 0), tp.Vector3(1, 1, 1), 32)
    assert field.grid_smoke.paused is False
    field.grid_smoke.paused = True
    assert field.grid_smoke.paused is True


def test_float_texture_roundtrip():
    sky = np.full((16, 32, 3), 0.25, dtype=np.float32)
    tex = tp.float_texture(sky)
    tex.update_float(np.full((16, 32, 4), 0.4, dtype=np.float32))
    assert tex.color_space == tp.ColorSpace.Linear


def test_grid_smoke_settings_live_on_the_field_and_lists_are_copies():
    """GridSmoke from Python: grid_smoke is the field's own settings (a reference),
    the wind's eddies are off until asked for, and sources, colliders and boxes come
    back as copies, so a change sticks only when the whole list is assigned."""
    with pytest.raises(ValueError):
        tp.ParticleField.create_grid_smoke(tp.Vector3(0, 2, 0), tp.Vector3(3, 0, 3))
    field = tp.ParticleField.create_grid_smoke(tp.Vector3(0, 2, 0), tp.Vector3(3, 2, 3), 64)
    gs = field.grid_smoke
    assert gs.enabled and gs.turbulence == 0.0
    gs.wind = tp.Vector3(6, 0, 0)
    gs.turbulence, gs.turbulence_scale = 0.6, 1.2
    assert field.grid_smoke.turbulence == pytest.approx(0.6)
    assert field.grid_smoke.turbulence_scale == pytest.approx(1.2)
    assert field.grid_smoke.wind.x == pytest.approx(6.0)

    s = tp.ParticleField.GridSmoke.Source()
    s.position, s.radius = tp.Vector3(0, 0.5, 0), 0.25
    s.velocity = tp.Vector3(6, 2, 0)  # the air it pulls toward: the wind plus its own jet
    gs.sources = [s]
    gs.sources[0].radius = 9.0  # changes a copy
    assert len(gs.sources) == 1 and gs.sources[0].radius == pytest.approx(0.25)
    assert gs.sources[0].velocity.x == pytest.approx(6.0)

    floor = tp.ParticleField.GridSmoke.Box()
    floor.min, floor.max = tp.Vector3(-3, 0, -3), tp.Vector3(3, 0.2, 3)
    pole = tp.ParticleField.GridSmoke.Collider()
    pole.a, pole.b, pole.radius = tp.Vector3(1, 0, 0), tp.Vector3(1, 3, 0), 0.3
    gs.boxes, gs.colliders = [floor], [pole]
    assert gs.boxes[0].max.y == pytest.approx(0.2)
    assert gs.colliders[0].b.y == pytest.approx(3.0)
    field.reset_grid_smoke()


def test_grid_smoke_fire_settings_default_to_an_open_flame_and_round_trip():
    """GridSmoke's fire: a source carries no fuel until asked (so every smoke plume
    stays smoke), the burn's settings default to an open hydrocarbon flame (a cell
    of fresh air burns 0.4 of fuel, which heats it about 1800 K), and each one is
    the field's own, live."""
    field = tp.ParticleField.create_grid_smoke(tp.Vector3(0, 1, 0), tp.Vector3(1, 1, 1), 64)
    gs = field.grid_smoke
    assert tp.ParticleField.GridSmoke.Source().fuel == 0.0
    assert gs.ignition_temperature == pytest.approx(0.5)
    assert gs.burn_rate == pytest.approx(8.0)
    assert gs.heat_release == pytest.approx(7.5)
    assert gs.soot_yield == pytest.approx(1.0)
    assert gs.oxygen_per_fuel == pytest.approx(2.5)
    assert gs.expansion == pytest.approx(12.0)
    assert gs.temperature_scale == pytest.approx(600.0)
    assert tp.ParticleField.GridSmoke.AMBIENT_KELVIN == pytest.approx(293.0)
    flame_k = gs.heat_release / gs.oxygen_per_fuel * gs.temperature_scale
    assert 1500.0 < flame_k < 2100.0  # what fresh air burnt through gains: a real flame's rise

    s = tp.ParticleField.GridSmoke.Source()
    s.position, s.radius, s.fuel, s.temperature = tp.Vector3(0, 0.15, 0), 0.25, 4.0, 0.0
    spark = tp.ParticleField.GridSmoke.Source()
    spark.position, spark.radius, spark.temperature = tp.Vector3(0, 0.1, 0), 0.07, 40.0
    gs.sources = [s, spark]
    assert gs.sources[0].fuel == pytest.approx(4.0) and gs.sources[1].fuel == 0.0

    gs.ignition_temperature, gs.burn_rate, gs.heat_release = 0.8, 12.0, 9.0
    gs.soot_yield, gs.oxygen_per_fuel, gs.expansion, gs.temperature_scale = 0.4, 3.0, 0.0, 450.0
    again = field.grid_smoke
    assert (again.ignition_temperature, again.burn_rate, again.heat_release) == pytest.approx((0.8, 12.0, 9.0))
    assert (again.soot_yield, again.oxygen_per_fuel, again.expansion, again.temperature_scale) == pytest.approx(
        (0.4, 3.0, 0.0, 450.0))


def test_grid_smoke_source_force_pushes_nothing_until_asked_and_round_trips():
    """A GridSmoke source's force (newtons on the air in its ball, a fan or a rotor) is
    zero until asked, so every plume and pull stays as it was; it is the source's
    own and goes into the field's list as given."""
    s = tp.ParticleField.GridSmoke.Source()
    assert (s.force.x, s.force.y, s.force.z) == (0.0, 0.0, 0.0)
    assert tp.ParticleField.GridSmoke.AIR_DENSITY == pytest.approx(1.2)
    s.position, s.radius, s.velocity_blend = tp.Vector3(0, 2, 0), 0.27, 0.0
    s.force = tp.Vector3(0.0, -17.9, 0.0)  # one M350 rotor's hover thrust, on its air
    field = tp.ParticleField.create_grid_smoke(tp.Vector3(0, 1, 0), tp.Vector3(1, 1, 1), 64)
    field.grid_smoke.sources = [s]
    got = field.grid_smoke.sources[0].force
    assert (got.x, got.y, got.z) == pytest.approx((0.0, -17.9, 0.0))


def test_grid_smoke_fire_lights_its_surroundings_by_default():
    """GridSmoke's light: a glowing field lights what is round it by itself, at the
    physical strength of its glow (light_scale 1) and with shadows, until asked
    otherwise; both settings are the field's own, live."""
    field = tp.ParticleField.create_grid_smoke(tp.Vector3(0, 1, 0), tp.Vector3(1, 1, 1), 64)
    gs = field.grid_smoke
    assert gs.light_scale == pytest.approx(1.0)
    assert gs.light_cast_shadow is True
    gs.light_scale, gs.light_cast_shadow = 0.35, False
    again = field.grid_smoke
    assert again.light_scale == pytest.approx(0.35) and again.light_cast_shadow is False
    gs.light_scale = 0.0  # a fire that lights nothing
    assert field.grid_smoke.light_scale == 0.0


@pytest.mark.skipif(not tp.HAS_VULKAN, reason="built without the Vulkan backend")
def test_headless_render_with_rain_under_a_float_sky():
    canvas = tp.Canvas("particles-test", width=W, height=H, headless=True, vsync=False)
    renderer = tp.VulkanRenderer(canvas)
    renderer.starfield = 0.0

    scene = tp.Scene()
    scene.environment = tp.float_texture(np.full((32, 64, 3), 0.3, dtype=np.float32))
    scene.add(rain_field())
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 100)
    cam.position.set(0, 1.5, 6)
    cam.look_at(0, 1.5, 0)

    renderer.render(scene, cam)
    img = renderer.read_pixels()
    # Canvas size is a REQUEST — the swapchain may hand back a wider surface
    # (Windows enforces a minimum window width), so the height and the channel
    # count are what is actually promised here.
    assert img.ndim == 3 and img.shape[0] == H and img.shape[2] == 3
    assert str(img.dtype) == "uint8"


@pytest.mark.skipif(not tp.HAS_VULKAN, reason="built without the Vulkan backend")
def test_headless_soft_billboard_fades_into_the_ground():
    """One big puff centred on a ground plane: with soft_distance off the depth
    test cuts it along a line, with it on the rows just above that line lose
    most of the sprite."""
    canvas = tp.Canvas("particles-soft", width=W, height=H, headless=True, vsync=False)
    renderer = tp.VulkanRenderer(canvas)
    renderer.starfield = 0.0
    renderer.auto_exposure = False

    scene = tp.Scene()
    sun = tp.DirectionalLight(tp.Color(1, 1, 1), 2.0)
    sun.position.set(3, 8, 5)
    scene.add(sun)
    ground_mat = tp.MeshStandardMaterial()
    ground_mat.color = tp.Color(0.06, 0.06, 0.06)
    ground = tp.Mesh(tp.PlaneGeometry(400, 400), ground_mat)
    ground.rotate_x(-math.pi / 2)
    scene.add(ground)

    cfg = tp.ParticleField.Config()
    cfg.capacity = 1
    cfg.ownership = tp.ParticleField.Ownership.HostRing
    cfg.w_semantic = tp.ParticleField.WSemantic.Radius
    field = tp.ParticleField.create(cfg)
    field.frustum_culled = False
    field.submit(np.array([[0.0, 0.0, 0.0, 1.2]], dtype=np.float32))
    field.set_billboard_repr(tp.Color(1, 0.9, 0.75), tp.Color(1, 0.9, 0.75), 1.0, 1.0)
    b = field.billboard_repr
    b.alpha_over = True
    b.opacity = 0.8
    b.bright_jitter = 0.0
    scene.add(field)

    cam = tp.PerspectiveCamera(50, W / H, 0.1, 300)
    cam.position.set(0, 1.0, 6)
    cam.look_at(0, 0.5, 0)

    def frame(n=10):
        for _ in range(n):
            renderer.render(scene, cam)
        return renderer.read_pixels().astype(np.float32).mean(axis=2)

    b.enabled = False
    none = frame()
    b.enabled = True
    off = frame()
    # Long enough that the rows next to the line (each ~4 cm of sprite at this
    # frame size) are well inside the ramp.
    b.soft_distance = 4.0
    on = frame()

    # The line is where the OFF sprite's contribution, down the centre column,
    # drops away; just above it the ON frame keeps little of the sprite.
    w = off.shape[1]
    col = slice(w // 2 - 2, w // 2 + 3)
    d_off = np.abs(off[:, col] - none[:, col]).mean(axis=1)
    d_on = np.abs(on[:, col] - none[:, col]).mean(axis=1)
    top = int(np.argmax(d_off > 0.5 * d_off.max()))
    line = top + int(np.argmax(d_off[top:] < 0.25 * d_off.max()))
    assert line > top + 5, "the OFF frame cuts the sprite along a line"
    assert d_off[line - 3:line - 1].mean() > 0.5 * d_off.max()
    assert d_on[line - 3:line - 1].mean() < 0.3 * d_off[line - 3:line - 1].mean()
