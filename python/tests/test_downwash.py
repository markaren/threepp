"""The rotor downwash (tp.Downwash, renderer.downwash): the API, the CPU warp, and
particles: a Renderer-owned emitter's cloud is blown out of a hollow under the jet (its
pixels leave the disc under the axis).

The API and the CPU warp run on every build; the render check needs the Vulkan backend
and a GPU, and skips without them, as test_vulkan.py does. What the jet does to water
and grass is tests/renderers/VulkanDownwash_test.cpp's.
"""
import math

import numpy as np
import pytest

import threepp as tp

W, H = 320, 240


# ── API and the CPU profile ──────────────────────────────────────────────────

def test_momentum_theory_share():
    """v_i = sqrt(T / (2 rho pi R^2)); the reference rotor (an M350: 90 N through a 1 m
    disc) is share 1, and quadrupling the thrust doubles the share."""
    v = tp.Downwash.induced_velocity(90.0, 0.5)
    assert v == pytest.approx(math.sqrt(90.0 / (2 * 1.225 * math.pi * 0.25)), rel=1e-5)
    dw = tp.Downwash()
    jet = dw.add_jet(tp.Vector3(0, 2, 0))
    assert tp.Downwash.jet_share(jet) == pytest.approx(1.0, rel=1e-5)
    jet.thrust = 360.0
    assert tp.Downwash.jet_share(jet) == pytest.approx(2.0, rel=1e-5)
    jet.strength = 0.5
    assert tp.Downwash.jet_share(jet) == pytest.approx(0.5)


def test_sources_are_live_references_and_capped_at_eight():
    dw = tp.Downwash()
    jet = dw.add_jet(tp.Vector3(1, 2, 3), thrust=60.0, radius=0.4)
    rings = dw.add_rings(tp.Vector3(4, 0, 5), start_time=1.5, speed=0.5, count=3)
    assert len(dw) == 2
    assert dw[0].kind == tp.Downwash.Kind.Jet and dw[1].kind == tp.Downwash.Kind.Rings
    jet.center = tp.Vector3(7, 8, 9)
    assert dw[0].center.x == pytest.approx(7.0)
    assert rings.start_time == pytest.approx(1.5) and rings.count == 3
    for _ in range(6):
        dw.add_jet(tp.Vector3(0, 1, 0))
    with pytest.raises(Exception):
        dw.add_jet(tp.Vector3(0, 1, 0))
    dw.remove(0)
    assert len(dw) == 7 and dw[0].kind == tp.Downwash.Kind.Rings
    dw.clear()
    assert len(dw) == 0


def test_cpu_warp_blows_a_hollow_and_leaves_the_far_cloud():
    """displace() is the particle warp for host-owned positions: points under the jet
    leave a disc about hollow_radius wide, points far out stay where they were, and
    points above the rotor plane are not touched. The rim is a thinning band (each point
    takes its own share of the hollow), not a hard circle."""
    dw = tp.Downwash()
    jet = dw.add_jet(tp.Vector3(0, 1.5, 0))
    jet.surface_y = 0.0
    rng = np.random.default_rng(3)
    pts = np.zeros((4000, 4), np.float32)
    pts[:, 0] = rng.uniform(-8, 8, 4000)
    pts[:, 1] = rng.uniform(0.0, 1.0, 4000)
    pts[:, 2] = rng.uniform(-8, 8, 4000)
    before = pts.copy()
    dw.displace(pts)
    r0 = np.hypot(before[:, 0], before[:, 2])
    r1 = np.hypot(pts[:, 0], pts[:, 2])
    assert np.all(r1 >= r0 - 1e-5), "the jet never pulls a point inward"
    assert (r1 < 1.1).sum() == 0, "the disc under the jet is empty"
    # the rim thins out over 0.45..1 of the hollow (each point's own share), no hard cut
    assert 0 < (r1 < 2.0).sum() < 0.45 * (r0 < 2.0).sum()
    far = r0 > 12.0
    assert np.allclose(pts[far], before[far]), "the far cloud is untouched"
    assert np.allclose(pts[:, 3], before[:, 3]), "w is not touched"
    high = np.array([[0.2, 3.0, 0.1]], np.float32)
    dw.displace(high)
    assert np.allclose(high, [[0.2, 3.0, 0.1]]), "nothing above the rotor plane moves"
    with pytest.raises(TypeError):
        dw.displace(np.zeros((4, 3), np.float64))


def test_material_ripples_round_trip():
    m = tp.MeshStandardMaterial()
    assert m.ripples == 0.0
    m.ripples = 1.0
    assert m.ripples == 1.0


# ── Render checks ────────────────────────────────────────────────────────────

def _renderer():
    if not tp.HAS_VULKAN:
        pytest.skip("built without the Vulkan backend")
    canvas = tp.Canvas("downwash-test", width=W, height=H, headless=True, vsync=False)
    try:
        r = tp.VulkanRenderer(canvas)
    except Exception as e:  # no Vulkan GPU
        pytest.skip(f"no Vulkan renderer: {e}")
    r.render_scale = 1.0
    r.starfield = 0.0
    return canvas, r


def _top_camera(height=6.0, fov=60):
    cam = tp.PerspectiveCamera(fov, W / H, 0.1, 100)
    cam.position.set(0, height, 0.001)
    cam.look_at(0, 0, 0)
    return cam


def _step(r, scene, cam, t, frames=3):
    for i in range(frames):
        r.sim_time = t + i / 60.0
        r.render(scene, cam)


def test_particles_are_blown_out_of_a_hollow():
    canvas, r = _renderer()
    scene = tp.Scene()
    scene.add(tp.DirectionalLight(tp.Color(1, 1, 1), 2.0))
    cfg = tp.ParticleField.Config()
    cfg.capacity = 6000
    cfg.ownership = tp.ParticleField.Ownership.Renderer
    cfg.w_semantic = tp.ParticleField.WSemantic.Radius
    cfg.uniform_radius = 0.03
    field = tp.ParticleField.create(cfg)
    e = tp.ParticleField.EmitterParams()
    e.spawn_center = tp.Vector3(0, 0.3, 0)
    e.spawn_half_extent = tp.Vector3(5, 0.25, 5)
    e.velocity = tp.Vector3(0, 0, 0)
    e.lifetime = 10.0
    e.size = 0.03
    field.set_emitter(e)
    pm = tp.MeshStandardMaterial()
    field.set_mesh_repr(tp.BoxGeometry(0.06, 0.06, 0.06), pm)
    field.frustum_culled = False
    scene.add(field)
    cam = _top_camera(7.0, fov=60)

    def disc_share():
        field.set_emitter_time(2.0, 1.0 / 60.0)
        _step(r, scene, cam, 2.0)
        ids = r.read_instance_ids(scene, cam)
        ys, xs = np.mgrid[0:ids.shape[0], 0:ids.shape[1]]
        rr = np.hypot(xs - ids.shape[1] / 2, ys - ids.shape[0] / 2)
        disc = rr < 0.12 * ids.shape[0]
        return float((ids[disc] != 0).mean()), int((ids != 0).sum())

    calm, n0 = disc_share()
    dw = tp.Downwash()
    jet = dw.add_jet(tp.Vector3(0, 1.5, 0))
    jet.surface_y = 0.0
    r.downwash = dw
    blown, n1 = disc_share()
    assert n0 > 2000 and n1 > 2000
    assert calm > 0.05, f"the cloud covers the disc before ({calm:.3f})"
    assert blown < 0.2 * calm, f"the jet empties it ({calm:.3f} -> {blown:.3f})"
