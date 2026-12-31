"""The path-trace feature of the Vulkan renderer (path_trace_begin / path_trace_read /
path_trace) and the capture module's path_trace helper.

The capture helper's encoding, a picture of its own extent, and the frame against the
trace: the sun's glow in thin haze, and a room lit by half-resolution GI; and glass: a
table right under it, and a mesh modelled far from its origin (the furnace
and the session API are the C++ VulkanPathTrace_test's). Skipped without the Vulkan
backend or without ray tracing (THREEPP_VULKAN_NO_RT=1).
"""

import numpy as np
import pytest

import threepp as tp

pytestmark = pytest.mark.skipif(not tp.HAS_VULKAN, reason="built without the Vulkan backend")

W, H = 320, 240


@pytest.fixture(scope="module")
def vk_canvas():
    return tp.Canvas("vk-path-trace", width=W, height=H, headless=True, vsync=False)


@pytest.fixture(scope="module")
def vk_renderer(vk_canvas):
    r = tp.VulkanRenderer(vk_canvas)
    r.render_scale = 1.0
    r.auto_exposure = False
    r.tone_mapping = tp.ToneMapping.NoToneMapping
    r.tone_mapping_exposure = 1.0
    return r


def constant_env(r, g, b, w=64, h=32):
    data = np.ones((h, w, 3), dtype=np.float32)
    data[..., 0] = r
    data[..., 1] = g
    data[..., 2] = b
    tex = tp.float_texture(data)
    tex.mapping = tp.Mapping.EquirectangularReflection
    return tex


def furnace_scene():
    scene = tp.Scene()
    env = constant_env(1.0, 1.0, 1.0)
    scene.environment = env
    scene.background = env
    mat = tp.MeshStandardMaterial()
    mat.color = tp.Color(0.5, 0.5, 0.5)
    mat.roughness = 1.0
    mat.metalness = 0.0
    scene.add(tp.Mesh(tp.SphereGeometry(1.0, 48, 32), mat))
    cam = tp.PerspectiveCamera(50, W / H, 0.1, 100)
    cam.position.set(0, 0, 4)
    cam.look_at(0, 0, 0)
    return scene, cam


def skip_without_ray_tracing(renderer):
    if not renderer.ray_tracing:
        pytest.skip("needs ray tracing (ray query + acceleration structures)")


def test_capture_path_trace(vk_renderer):
    skip_without_ray_tracing(vk_renderer)
    from threepp import capture

    scene, cam = furnace_scene()
    frame = capture.path_trace(scene, cam, samples=16, samples_per_frame=8, backend=vk_renderer)
    assert frame.image.shape == (H, W, 3) and frame.image.dtype == np.uint8
    assert frame.hdr.shape == (H, W, 3)
    assert frame.frames >= 1
    # sRGB of linear 1.0 is 255; of ~0.5 is ~188
    assert int(frame.image[4, 4, 0]) == 255
    assert 170 < int(frame.image[H // 2, W // 2, 0]) < 205


def test_path_trace_covers_the_canvas_at_a_lower_render_scale(vk_renderer):
    """The render scale is the frame's: the picture keeps the canvas's size and framing, traced in bands."""
    skip_without_ray_tracing(vk_renderer)
    from threepp import capture

    scene, cam = furnace_scene()
    full = capture.path_trace(scene, cam, samples=64, samples_per_frame=8, backend=vk_renderer)
    vk_renderer.render_scale = 0.67
    try:
        scaled = capture.path_trace(scene, cam, samples=64, samples_per_frame=8, backend=vk_renderer)
    finally:
        vk_renderer.render_scale = 1.0
    assert scaled.image.shape == full.image.shape == (H, W, 3)
    # the white surround against the grey sphere: the same silhouette, to a pixel along its edge
    assert ((scaled.hdr[..., 0] > 0.8) != (full.hdr[..., 0] > 0.8)).mean() < 0.005


def test_path_trace_own_extent(vk_renderer):
    """A picture of its own extent, larger than the canvas: traced band by band, counted in whole passes."""
    skip_without_ray_tracing(vk_renderer)
    from threepp import capture

    scene, cam = furnace_scene()
    frame = capture.path_trace(scene, cam, samples=16, samples_per_frame=8, backend=vk_renderer,
                               trace_size=(2 * W, 2 * H))
    assert frame.image.shape == (2 * H, 2 * W, 3)
    assert frame.hdr.shape == (2 * H, 2 * W, 3)
    # The sphere at its albedo (0.5 + the 4% lobe), as at the canvas's extent.
    assert 0.46 < float(frame.hdr[H, W].mean()) < 0.62


def test_a_flat_picture_is_traced_past_the_model_it_stands_for(vk_renderer):
    """A model that its fade has taken out goes on casting (Object3D.ray_shadow_stand_in), on the flat pictures round it
    and not on the one drawn in its place, which lies inside it."""
    skip_without_ray_tracing(vk_renderer)
    from threepp import capture

    scene = tp.Scene()
    scene.background = 0x000000
    sun = tp.DirectionalLight(0xffffff, 3.0)
    sun.position.set(-4.0, 4.0, 0.0)
    scene.add(sun)
    mat = tp.MeshStandardMaterial()
    mat.map = tp.data_texture(np.full((4, 4, 4), 255, np.uint8), srgb=True)
    mat.transparent = True
    mat.side = tp.Side.Double
    picture = tp.Mesh(tp.PlaneGeometry(1.5, 4.0), mat)
    picture.rotation.y = -np.pi / 2
    scene.add(picture)
    cam = tp.PerspectiveCamera(40, W / H, 0.1, 200)
    cam.position.set(-9.0, 1.0, 3.0)
    cam.look_at(0.0, 0.0, 0.0)

    def on_picture():
        frame = capture.path_trace(scene, cam, samples=32, samples_per_frame=8, backend=vk_renderer)
        return float(frame.hdr[H // 2 - 2:H // 2 + 3, W // 2 - 2:W // 2 + 3].mean())

    def add_hidden_model(x, y):
        box = tp.Mesh(tp.BoxGeometry(1.5, 4.0, 1.5), tp.MeshStandardMaterial())
        box.position.set(x, y, 0.0)
        box.set_fade(0.0)
        box.ray_shadow_stand_in = True
        scene.add(box)

    alone = on_picture()
    add_hidden_model(0.0, 0.0)
    assert alone > 0.1 and on_picture() == pytest.approx(alone, rel=0.02)
    add_hidden_model(-5.0, 5.0)                          # on the way to the sun
    assert on_picture() < 0.1 * alone


def test_thin_haze_glows_alike_in_the_frame_a_mirror_and_the_trace(vk_renderer):
    """The sun's glow in the air before the sky, where the haze is thin enough to
    carry light for tens of kilometres: the sky the frame draws, that sky in a
    mirror floor, and both path traced are one brightness. Only the sky's leg has
    no end, so each of them has to take it to the air's horizon by itself."""
    skip_without_ray_tracing(vk_renderer)
    r = vk_renderer
    scene = tp.Scene()
    scene.background = 0x000000                          # the haze is all the light there is
    sun = tp.DirectionalLight(0xffffff, 1.0)
    sun.position.set(0.0, 400.0, -900.0)
    scene.add(sun)
    mirror = tp.MeshStandardMaterial()
    mirror.color = 0xffffff
    mirror.roughness = 0.02
    mirror.metalness = 1.0
    floor = tp.Mesh(tp.PlaneGeometry(60000, 60000), mirror)
    floor.rotation.x = -np.pi / 2
    scene.add(floor)
    cam = tp.PerspectiveCamera(50, W / H, 0.1, 100000)
    cam.position.set(0.0, 3.4, 0.0)
    cam.look_at(0.0, 3.4, -20.0)                         # level: the horizon is the middle row

    def luma(image, elevation):
        """Mean linear brightness about a direction `elevation` degrees over the horizon."""
        row = int(H / 2 * (1.0 - np.tan(np.radians(elevation)) / np.tan(np.radians(25.0))))
        return float(image[row - 4:row + 4, W // 2 + 30:W // 2 + 90].mean())

    def linear(rgb):
        v = rgb[..., :3].astype(np.float64) / 255.0
        return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)

    anisotropy = r.fog_anisotropy
    try:
        r.fog_anisotropy = 0.6
        for density, falloff in ((1.5e-4, 400.0), (3e-3, 60.0)):  # the air carries light 40 km, then 2 km
            scene.height_fog = tp.HeightFog(density=density, falloff=falloff, noise_amount=0.0)
            r.reset_temporal_history()
            frame = np.zeros((H, W, 3))
            for i in range(48):
                r.render(scene, cam)
                if i >= 16:
                    frame += linear(r.read_pixels()) / 32
            traced = r.path_trace(scene, cam, samples=128, samples_per_frame=16)
            for elevation in (4.0, 12.0):
                sky = luma(frame, elevation)
                assert 0.02 < sky < 0.8, f"the glow is out of range: {sky}"
                seen = {"mirrored": luma(frame, -elevation), "traced": luma(traced, elevation),
                        "traced, mirrored": luma(traced, -elevation)}
                for name, value in seen.items():
                    assert value == pytest.approx(sky, rel=0.08), (density, elevation, name, sky, seen)
    finally:
        r.fog_anisotropy = anisotropy


def test_fog_draws_no_line_along_the_horizon(vk_renderer):
    """The sky under the horizon, which is seen where the land ends short of it, in the
    light of a sun. Over a layer of fog it is the sky above the horizon again: a ray that
    goes down into the layer does not bring its light back to a sky the layer has not
    closed. In thin haze over a sea both sides of the horizon are the haze."""
    skip_without_ray_tracing(vk_renderer)
    r = vk_renderer
    f = H / 2 / np.tan(np.radians(25.0))

    def rows(land, eye, layer, sky):
        """The frame and the trace, linear, as a mean per row; the horizon is under row H // 2."""
        scene = tp.Scene()
        scene.background = sky
        sun = tp.DirectionalLight(0xffffff, 3.0)
        sun.position.set(-600.0, 150.0, -250.0)
        scene.add(sun)
        black = tp.MeshStandardMaterial()
        black.color = 0x000000
        black.roughness = 1.0
        ground = tp.Mesh(tp.PlaneGeometry(land, land), black)
        ground.rotation.x = -np.pi / 2
        scene.add(ground)
        scene.height_fog = layer
        cam = tp.PerspectiveCamera(50, W / H, 0.5, 200000)
        cam.position.set(0.0, eye, 0.0)
        cam.look_at(0.0, eye, -20.0)
        r.reset_temporal_history()
        frame = np.zeros(H)
        for i in range(32):
            r.render(scene, cam)
            if i >= 16:
                v = r.read_pixels()[..., :3].astype(np.float64) / 255.0
                frame += np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).mean((1, 2)) / 16
        return {"frame": frame, "trace": r.path_trace(scene, cam, samples=64, samples_per_frame=16)[..., :3].mean((1, 2))}

    end = int(f * 85.0 / 800.0) - 3                      # rows of sky under the horizon, before the land
    assert end > 12
    over = rows(1600.0, 85.0, tp.HeightFog(density=0.025, base_y=12.0, falloff=11.0, noise_amount=0.0),
                tp.Color(0.1, 0.1, 0.1))
    for name, row in over.items():
        above = row[H // 2 - 30:H // 2 - 10].mean()
        assert 0.05 < above < 0.2, (name, above)
        assert row[H // 2 - 10:H // 2 + end] == pytest.approx(above, rel=0.25), name

    haze = rows(200000.0, 40.0, tp.HeightFog(density=5e-4, falloff=80.0, noise_amount=0.0), tp.Color(0.0, 0.0, 0.0))
    for name, row in haze.items():
        sky, sea = row[H // 2 - 3:H // 2 - 1].mean(), row[H // 2 + 1:H // 2 + 3].mean()
        assert sea > 0.05, (name, sea)
        assert sky == pytest.approx(sea, rel=0.12), name


def test_half_res_gi_lights_a_room_as_the_trace_does(vk_renderer):
    """The half-resolution GI gather, which the SVGF denoiser is given, in the case
    that is hardest on it: a closed white room with one small window, where the sun
    makes a bright patch on the floor and the rest is lit by what the patch sends
    back. Few of a surface's rays find the patch, and those few carry nearly all its
    light; rays that several pixels share lose it to the denoiser unless they are sent
    where the light is (gi_gather.comp's guide). Ray Reconstruction gathers at every
    pixel instead."""
    skip_without_ray_tracing(vk_renderer)
    r = vk_renderer
    scene = tp.Scene()
    scene.background = 0x000000

    def slab(w, h, d, x, y, z, color=0xd8d8d8):
        mat = tp.MeshStandardMaterial()
        mat.color = color
        mat.roughness = 1.0
        mesh = tp.Mesh(tp.BoxGeometry(w, h, d), mat)
        mesh.position.set(x, y, z)
        scene.add(mesh)

    # 6 x 3 x 8 m inside, the window 0.7 x 0.7 m in the right-hand wall.
    slab(6.4, 0.2, 8.4, 0.0, -0.1, 0.0)
    slab(6.4, 0.2, 8.4, 0.0, 3.1, 0.0)
    slab(0.2, 3.0, 8.4, -3.1, 1.5, 0.0, 0xc87050)
    slab(6.0, 3.0, 0.2, 0.0, 1.5, 4.1)
    slab(6.0, 3.0, 0.2, 0.0, 1.5, -4.1)
    slab(0.2, 1.5, 8.4, 3.1, 0.75, 0.0)
    slab(0.2, 0.8, 8.4, 3.1, 2.6, 0.0)
    slab(0.2, 0.7, 3.2, 3.1, 1.85, -2.6)
    slab(0.2, 0.7, 4.5, 3.1, 1.85, 1.95)
    sun = tp.DirectionalLight(0xffffff, 100.0)
    sun.position.set(8.0, 6.0, -1.0)
    scene.add(sun)
    cam = tp.PerspectiveCamera(60, W / H, 0.1, 100)
    cam.position.set(-2.2, 1.6, 3.4)
    cam.look_at(0.5, 1.0, -3.0)
    project = cam.projection_matrix.to_numpy() @ cam.matrix_world_inverse.to_numpy()

    def patch(*corners):
        """The pixels of the box about these points in the picture."""
        at = [project @ np.array([*c, 1.0]) for c in corners]
        u = [(c[0] / c[3] * 0.5 + 0.5) * W for c in at]
        v = [(0.5 - c[1] / c[3] * 0.5) * H for c in at]
        assert 0 <= min(u) < max(u) - 16 <= W and 0 <= min(v) < max(v) - 16 <= H, (u, v)
        return slice(int(min(v)), int(max(v))), slice(int(min(u)), int(max(u)))

    patches = {"ceiling": patch((-1.0, 3.0, -1.5), (1.5, 3.0, -1.5), (0.0, 3.0, -3.5)),
               "back wall": patch((-2.5, 1.2, -4.0), (2.5, 2.6, -4.0)),
               "left wall": patch((-3.0, 0.6, -0.5), (-3.0, 2.2, -3.5)),
               "right wall": patch((3.0, 0.8, -3.6), (3.0, 2.5, -2.0))}
    was = {k: getattr(r, k) for k in ("dlss", "dlss_ray_reconstruction", "fsr")}
    try:
        r.fsr = False
        r.dlss = r.dlss_ray_reconstruction = False
        r.reset_temporal_history()
        frame = np.zeros((H, W, 3))
        for i in range(96):
            r.render(scene, cam)
            if i >= 64:
                v = r.read_pixels()[..., :3].astype(np.float64) / 255.0
                frame += np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4) / 32
        assert r.frame_timings["gi_gather_ms"] > 0.0
        traced = r.path_trace(scene, cam, samples=1024, samples_per_frame=16)
        light = {name: (float(frame[p].mean()), float(traced[p].mean())) for name, p in patches.items()}
        for name, (seen, truth) in light.items():
            assert 0.02 < truth < 0.8, f"the light is out of range: {light}"
            assert 0.78 * truth < seen < 1.1 * truth, (name, light)
        if r.dlss_ray_reconstruction_available:
            r.dlss = r.dlss_ray_reconstruction = True
            for _ in range(4):
                r.render(scene, cam)
            assert r.dlss_ray_reconstruction and r.frame_timings["gi_gather_ms"] == 0.0
    finally:
        for k, v in was.items():
            setattr(r, k, v)


def test_a_table_right_under_glass_is_not_passed(vk_renderer):
    """A path leaving glass goes on from a few micrometres past it. It went on from 50, so
    where glass stood nearer the table than that the path began inside the table: black."""
    r = vk_renderer
    skip_without_ray_tracing(r)
    cam = tp.PerspectiveCamera(30, W / H, 0.01, 20)
    cam.position.set(0.0, 0.35, 0.2)
    cam.look_at(0.0, 0.0, 0.0)

    def table_under(gap):
        scene = tp.Scene()
        env = constant_env(1.0, 1.0, 1.0)
        scene.environment = env
        scene.background = env
        wood = tp.MeshStandardMaterial()
        wood.color = 0xb08b63
        wood.roughness = 1.0
        table = tp.Mesh(tp.BoxGeometry(2.0, 0.04, 2.0), wood)
        table.position.y = -0.02
        scene.add(table)
        water = tp.MeshPhysicalMaterial()
        water.color = 0xffffff
        water.roughness = 0.0
        water.transmission = 1.0
        water.ior = 1.333
        water.thickness = 6e-3
        slab = tp.Mesh(tp.BoxGeometry(0.4, 6e-3, 0.4), water)
        slab.position.y = gap + 3e-3
        scene.add(slab)
        r.path_trace_begin(samples_per_frame=8, max_bounces=16)
        for _ in range(12):
            r.render(scene, cam)
        img = r.path_trace_read()
        r.path_trace_stop()
        return float(img[90:150, 110:210].mean())

    clear = table_under(4e-3)
    assert clear > 0.05, clear
    seen = table_under(2e-5)
    # (0.13 of it when passed. Not yet 1.0 but 0.7: the table's own bounce still starts 1 mm up, inside the glass.)
    assert seen > 0.5 * clear, (seen, clear)


def test_glass_modelled_far_from_its_origin_is_the_same_glass(vk_renderer):
    """The hair a ray goes on past a glass surface has to cover the hit's rounding, which is
    that of the mesh's own coordinates too. With a step made for the world's alone, glass
    modelled 500 m from its origin met its own face again: speckle, in a pane, in a ball seen
    through it, and in the trace of a tinted ball (a medium counted twice dims on outside)."""
    r = vk_renderer
    skip_without_ray_tracing(r)
    sky = tp.float_texture(np.linspace(0.2, 1.0, 32, dtype=np.float32)[:, None, None] * np.ones((32, 64, 3), np.float32))
    cam = tp.PerspectiveCamera(40, W / H, 0.05, 100)
    cam.position.set(0.0, 0.8, 2.6)
    cam.look_at(0.0, 0.5, 0.0)

    def pictures(*offsets):  # of the pane, the ball behind it, the tinted ball
        scene = tp.Scene()
        scene.environment = scene.background = sky
        wood = tp.MeshStandardMaterial()
        wood.color = 0xb08b63
        table = tp.Mesh(tp.BoxGeometry(6.0, 0.1, 6.0), wood)
        table.position.y = -0.05
        scene.add(table)
        for i, (geometry, x, z) in enumerate(((tp.BoxGeometry(1.0, 1.1, 0.1), -0.4, 0.6),
                                              (tp.SphereGeometry(0.5, 64, 32), -0.6, -0.9),
                                              (tp.SphereGeometry(0.35, 64, 32), 0.5, 0.6))):
            glass = tp.MeshPhysicalMaterial()
            glass.color = 0xcfeef5
            glass.roughness = 0.0
            glass.transmission = 1.0
            glass.ior = 1.5
            glass.thickness = 0.5
            if i == 2:
                glass.attenuation_color = 0x3080a0
                glass.attenuation_distance = 0.5
            off = offsets[i]
            geometry.translate(off, 0.37 * off, -0.7 * off)
            mesh = tp.Mesh(geometry, glass)
            mesh.position.set(x - off, 0.6 - 0.37 * off, z + 0.7 * off)
            scene.add(mesh)
        for _ in range(48):
            r.render(scene, cam)
        frame = r.read_pixels()[..., :3].astype(int)
        r.path_trace_begin(samples_per_frame=8, max_bounces=8)
        for _ in range(48):
            r.render(scene, cam)
        trace = r.path_trace_read_rgb().astype(int)
        r.path_trace_stop()
        return frame, trace

    near = pictures(0.0, 0.0, 0.0)
    for case in ((500.0, 0.0, 0.0), (0.0, 500.0, 0.0), (0.0, 0.0, 500.0)):
        moved = [(np.abs(a - b).max(2) > 40).mean() for a, b in zip(near, pictures(*case))]
        assert max(moved) < 2e-4, (case, "frame, trace", moved)
